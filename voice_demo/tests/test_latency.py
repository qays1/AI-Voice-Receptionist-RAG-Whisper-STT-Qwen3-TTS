"""Coverage of local decisions, controller checks, phrase boundaries and timing."""
import json
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from voice_demo.dialogue import apply_turn, normalize_speech, profile, spoken_time, today
from voice_demo.quick_turns import quick_plan
from voice_demo.speech import Speech
from voice_demo.stt import Transcript
from voice_demo.vad import TurnDetector


def waiting():
    p = profile("ليان")
    p["draft"] = dict(name="ليان", date=(today()+timedelta(days=1)).isoformat(),
                      guests=4, time="20:30")
    p["awaiting"] = True
    return p


class QuickTests(unittest.TestCase):
    def test_readback_correction_confirmation(self):
        p = profile("قيس")
        for text in ["بدي أحجز طاولة", "لبكرا", "الساعة تسعة إلا ربع المسا",
                     "ثنين وعشرين", "باسمي", "لحظة، sorry، خليهم ستة"]:
            plan = quick_plan(p, text)
            self.assertIsNotNone(plan, text)
            p, reply = apply_turn(p, text, plan)
            self.assertIsNone(p["booking"])
        self.assertIn("طاولة وحدة", reply)
        self.assertIn("تسعة إلا ربع", reply)
        self.assertTrue(p["awaiting"])
        p, reply = apply_turn(p, "تمام أكدي الحجز", quick_plan(p, "تمام أكدي الحجز"))
        self.assertEqual(p["booking"], dict(name="قيس", date=(today()+timedelta(days=1)).isoformat(),
                                            time="20:45", guests=6))
        self.assertNotIn("باسم", reply)

    def test_ambiguous_turns_fall_through(self):
        for slot, text in [("time", "ثمانية"), ("time", "8:30"), ("time", "وحدة بالليل"), ("time","ثمانية ورص"),
                           ("guests", "ثلاثة أو أربعة"), ("guests", "عشرين زائد ثنين"),
                           ("guests", "-5"), ("name", "باسم عمر"), ("date", "مش بكرا"),
                           ("date", "بكرا على الثمانية ونص المسا"), ("date", "بكرا؟")]:
            p = profile("ليان")
            p["asked_slot"] = slot
            self.assertIsNone(quick_plan(p, text), text)
        for text in ["لا تثبتي", "تمام؟", "ما تلغي الحجز", "تمام، بس غيري الساعة", "خمسة"]:
            self.assertIsNone(quick_plan(waiting(), text), text)
        self.assertIsNone(quick_plan(profile("ليان"), "تمام"))

    def test_correcting_unfinished_summary_repeats_all_details(self):
        p = waiting()
        text = "لحظة، خليهم ستة"
        p, reply = apply_turn(p, text, quick_plan(p, text), full_readback=True)
        for detail in ["ليان", "بكرا", "ثمانية ونص المسا", "ست أشخاص"]:
            self.assertIn(detail, reply)
        self.assertIsNone(p["booking"])
        self.assertTrue(p["awaiting"])

    def test_clock_forms(self):
        p = dict(profile("قيس"), asked_slot="time")
        for text, value in [("٢٠:٣٠", "20:30"), ("عالسبعة ونص المسا", "19:30"),
                            ("الساعة ٨:٣٠ مساءً", "20:30"), ("8:30PM", "20:30"),
                            ("ثمانية و ربع الصبح", "08:15"), ("eight pm", "20:00")]:
            self.assertEqual(quick_plan(p, text)["patch"]["time"], value)
        self.assertIn("إلا ربع", spoken_time("20:45"))
        self.assertIn("بالليل", spoken_time("23:45"))

    def test_tomorrow_spellings(self):
        for day in ["لبكرا", "لبكرة", "لبكره"]:
            plan = quick_plan(profile("قيس"), "بدي أحجز طاولة " + day)
            self.assertEqual(plan["patch"]["date"], (today()+timedelta(days=1)).isoformat())

    def test_capacity_limit_still_applies(self):
        p = waiting()
        p, reply = apply_turn(p, "خليهم ٤١", quick_plan(p, "خليهم ٤١"))
        self.assertIn("أربعين", reply)
        self.assertEqual(p["draft"]["guests"], 4)
        self.assertFalse(p["awaiting"])

    def test_natural_phrase_boundaries(self):
        from voice_demo import main
        text = "تمام، هيك الحجز باسم ليان خليل، بكرا الساعة ثمانية ونص المسا، لأربع أشخاص، منثبّته؟"
        parts = list(main.phrases(text))
        self.assertGreater(len(parts), 1)
        self.assertEqual(" ".join(parts), normalize_speech(text))
        self.assertTrue(parts[0].endswith("خليل،"))
        self.assertTrue(any("ثمانية ونص المسا" in part for part in parts))
        self.assertEqual(list(main.phrases("تمام، لأي يوم الحجز؟")), ["تمام، لأي يوم الحجز؟"])

    def test_vad_keeps_actual_quiet_duration_before_trimming(self):
        detector = TurnDetector(mock=True)
        for _ in range(20):
            detector.feed(b"\x00\x20"*320)
        for _ in range(detector.end_frames):
            event, pcm = detector.feed(bytes(640))
        self.assertEqual(event, "end")
        self.assertEqual(detector.tail_ms, 20 * detector.end_frames)
        self.assertEqual(len(pcm)//32, 520)
        detector.reset()
        self.assertEqual(detector.tail_ms, 0)


class PlannerTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_reuse_and_release(self):
        def answer(request):
            delta = json.dumps({"choices":[{"delta":{"content":'{"action":"none","reply":"هلا"}'}}]})
            return httpx.Response(200, text="data: "+delta+"\n\ndata: [DONE]\n")
        client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        speech = Speech()
        token = AsyncMock()
        with patch.dict(os.environ, OPENROUTER_API_KEY="test"), \
                patch("voice_demo.speech.httpx.AsyncClient", return_value=client) as factory:
            for _ in range(2):
                result = await speech.plan(profile("ليان"), "مرحبا", token)
                self.assertEqual(result["reply"], "هلا")
            self.assertEqual(token.await_count, 2)
            self.assertEqual(factory.call_count, 1)
        await speech.close_http()
        self.assertTrue(client.is_closed)


class LiveTurnTests(unittest.TestCase):
    def test_websocket_skips_network_and_requires_readback(self):
        from voice_demo import main
        # Exercise the real call controller with simulated audio/models only.
        speech = Speech(mock=True)
        speech.plan = AsyncMock(side_effect=AssertionError("Unexpected remote planner"))
        speech.transcribe_result = lambda pcm: Transcript("بدي أحجز لبكرا")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, DEMO_STORE=str(Path(tmp)/"test.json"),
                           OPENROUTER_API_KEY="test", QUICK_TURNS="1"), \
                patch.object(main, "MOCK", False), patch.object(main, "Speech", return_value=speech), \
                patch.object(main, "TurnDetector", side_effect=lambda *a: TurnDetector(mock=True)), \
                TestClient(main.app) as client:
            client.post("/api/login", json={"name":"ليان"})
            with client.websocket_connect("/ws") as ws:
                def reply(complete=True):
                    result = {}
                    for _ in range(70):
                        msg = ws.receive()
                        if not msg.get("text"):
                            continue
                        event = json.loads(msg["text"])
                        self.assertNotEqual(event["type"], "error")
                        result[event["type"]] = event
                        if event["type"] == "audio_end":
                            if complete:
                                ws.send_json(dict(type="playback_done", turn=event["turn"]))
                            return result
                    self.fail("No response audio")
                reply()
                for _ in range(25):
                    ws.send_bytes(b"\x00\x20"*320)
                for _ in range(40):
                    ws.send_bytes(bytes(640))
                events = reply()
                values = events["metrics"]["values"]
                self.assertEqual(values["route"], "local")
                self.assertNotIn("llm_ms", values)
                self.assertIn("tts_first_ms", values)
                self.assertEqual(values["vad_tail_ms"], events["endpoint"]["tail_ms"])
                for text in ["ثمانية ونص المسا", "أربعة", "باسمي"]:
                    ws.send_json(dict(type="text", text=text))
                    events = reply(complete=text!="باسمي")
                self.assertTrue(events["profile"]["profile"]["awaiting"])
                ws.send_json(dict(type="interrupt"))
                ws.send_json(dict(type="text", text="لحظة، خليهم ستة"))
                events = reply(complete=False)
                self.assertIn("باسم ليان", events["assistant"]["text"])
                self.assertEqual(events["profile"]["profile"]["draft"]["guests"], 6)
                ws.send_json(dict(type="interrupt"))
                ws.send_json(dict(type="text", text="تمام"))
                events = reply()
                self.assertEqual(events["metrics"]["values"]["route"], "recheck")
                self.assertIsNone(events["profile"]["profile"]["booking"])
                ws.send_json(dict(type="text", text="تمام أكّدي الحجز"))
                events = reply()
                self.assertEqual(events["profile"]["profile"]["booking"]["guests"], 6)
            speech.plan.assert_not_awaited()
