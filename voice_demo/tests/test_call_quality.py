import contextlib
import csv
import os
import sys
import tempfile
import unittest
import wave
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from voice_demo.benchmark import rescore, score, summarize, write_csv
from voice_demo.dialogue import apply_turn, greeting, normalize_speech, profile, seating, today
from voice_demo.jo_numbers import number_text, party_count
from voice_demo.optional_asr import Cohere, Lemura
from voice_demo.slot_eval import COLUMNS, evaluate, record
from voice_demo.stt import STTEngine, Transcript, repetitive
from voice_demo.vad import TurnDetector

TOMORROW = (today()+timedelta(days=1)).isoformat()
BASE = dict(name="ليان", time="20:30", date=TOMORROW, guests=4)


def turn(p, text, action="none", **changes):
    return apply_turn(p, text, {"action": action, "patch": changes})


class BookingTests(unittest.TestCase):
    def test_seven_turn_booking_and_reopen(self):
        p = profile("ليان", "female")
        p, _ = turn(p, "بدي أحجز لبكرا", "reserve", date=TOMORROW)
        p, _ = turn(p, "ثمانية ونص المسا", "reserve", time="20:30")
        p, reply = turn(p, "ثنين وعشرين")
        self.assertIn("طاولتين", reply)
        self.assertEqual(p["draft"]["guests"], 22)
        p, _ = turn(p, "باسمي", "reserve", name="ليان")
        self.assertTrue(p["awaiting"])
        p, reply = turn(p, "قديش أكبر طاولة عندكو بتسع؟", "modify", guests=20)
        self.assertIn("عشرين", reply)
        self.assertFalse(p["awaiting"])
        self.assertEqual(p["draft"]["guests"], 22)
        p, reply = turn(p, "تمام", "confirm")
        self.assertIn("طاولتين جنب بعض", reply)
        self.assertIsNone(p["booking"])
        p, _ = turn(p, "تمام أكّدي الحجز", "confirm")
        self.assertEqual(p["booking"], dict(BASE, guests=22))
        self.assertEqual(p["turns"], 7)
        self.assertIn("طاولتين جنب بعض", greeting(p, True))

    def test_correction_preserves_confirmed_until_consent(self):
        p = profile("ليان", "female")
        p["booking"] = BASE.copy()
        p, reply = turn(p, "الحجز لثنين و عشرين شخص", "modify", guests=2)
        self.assertEqual(p["draft"]["guests"], 22)
        self.assertIn("طاولتين", reply)
        p, _ = turn(p, "لا", "confirm")
        self.assertFalse(p["awaiting"])
        p, reply = turn(p, "خلّيهم ١٨ شخص", "modify", guests=18)
        self.assertNotIn("طاولتين", reply)
        self.assertEqual(p["booking"], BASE)
        p, _ = turn(p, "تمام ثبتي الحجز", "confirm")
        self.assertEqual(p["booking"]["guests"], 18)

    def test_invalid_change_rejects_stale_consent(self):
        for raw in ["صفر", "41", "واحد وأربعين"]:
            p = profile("ليان")
            p["draft"], p["awaiting"] = BASE.copy(), True
            p, reply = turn(p, "عددنا "+raw+" شخص", "modify", guests=20)
            self.assertIn("أربعين", reply)
            self.assertEqual(p["draft"], BASE)
            self.assertFalse(p["awaiting"])
            p, _ = turn(p, "تمام", "confirm")
            self.assertIsNone(p["booking"])

    def test_dont_mutate_on_questions_or_unclear_number(self):
        p = profile("ليان")
        p["booking"] = BASE.copy()
        for text, action in [("إذا بدي ألغي الحجز شو بعمل؟", "cancel"),
                             ("ألغي الحجز؟", "cancel"), ("لا تلغي الحجز", "cancel"),
                             ("بتسع الطاولة ٢٢ شخص؟", "modify"), ("شو الطقس؟", "none"),
                             ("ما سمعتيني منيح", "reserve")]:
            p, _ = turn(p, text, action, guests=22)
            self.assertEqual(p["booking"], BASE)
            self.assertEqual(p["draft"], {})

    def test_multiple_slots_and_boundaries(self):
        p, _ = turn(profile("زيد"), "بدي أحجز الساعة ثمانية وست أشخاص", "reserve",
                    time="20:00", guests=8)
        self.assertEqual(p["draft"], dict(time="20:00", guests=6))
        for n in (1, 20, 21, 40):
            p, _ = turn(profile("زيد"), f"عددنا {n} شخص", "reserve")
            self.assertEqual(p["draft"]["guests"], n)
            self.assertEqual("طاولتين" in seating(p["draft"]), n > 20)

    def test_no_spurious_bare_count_or_arithmetic(self):
        self.assertIsNone(party_count("الساعة سبعة ونص", True))
        self.assertIsNone(party_count("عشرين زائد ثنين قديش", True))
        self.assertIsNone(party_count("خمسة بدل ستة أشخاص"))
        self.assertIsNone(party_count("تنين وعشرين"))
        self.assertEqual(party_count("table for twenty two"), 22)
        self.assertEqual(party_count("لثنين وعشرين شخص"), 22)
        self.assertEqual(party_count("بدنا ٢٢ شخص على الساعة ستة"), 22)

    def test_clock_value_is_not_a_party_size(self):
        p, _ = turn(profile("زيد"), "الساعة ثمانية المسا", "reserve", guests=8, time="20:00")
        self.assertEqual(p["draft"], {"time":"20:00"})

    def test_number_spellings_and_currency(self):
        for word in ("٢٢", "۲۲", "ثنين وعشرين", "تنين و عشرين", "اثنان وعشرون", "twenty-two"):
            self.assertEqual(number_text(word), "22")
        self.assertEqual(number_text("لـ ٢٢ شخص"), number_text("لثنين وعشرين شخص"))
        self.assertEqual(normalize_speech("١٠.٥٠ JOD"), "عشرة ليرات ونص")


class ScoringTests(unittest.TestCase):
    def test_loop_is_scored_and_legitimate_repetition_preserved(self):
        self.assertFalse(repetitive("لحظة لحظة ثنين وعشرين ثنين وعشرين"))
        self.assertTrue(repetitive("بدي حجز، " * 5))
        a = score(dict(audio_id="1", reference="تنين و عشرين", prediction="٢٢"))
        b = score(dict(audio_id="2", reference="22 22", prediction="22"))
        c = score(dict(audio_id="3", reference="هلا", prediction="أوه، " * 75))
        s = summarize("test", [a, b, c])
        self.assertEqual(s["number_matches"], 1)
        self.assertEqual(s["number_clips"], 2)
        self.assertEqual(s["repetition_flags"], 1)
        self.assertGreater(s["wer_pct"], 100)
        self.assertEqual(a["number_word_errors"], 0)
        self.assertNotIn("wer_pct", summarize("test", [a, {"error": "failed"}]))

    def test_rescore_requires_matching_labels_and_ids(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"per_clip.csv"
            a = dict(model="a", audio_id="1", reference="ثنين و عشرين", prediction="22")
            b = dict(a, model="b")
            write_csv(path, [a, b], a.keys())
            sums, details = rescore([path])
            self.assertEqual(len(details), 2)
            self.assertEqual(sums[0]["number_exact_pct"], 100)
            for other in [a, dict(b, audio_id="2"), dict(b, reference="عشرين")]:
                write_csv(path, [a, other], a.keys())
                with self.assertRaises(ValueError):
                    rescore([path])

    def test_slot_metrics_require_manual_labels(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"slots.csv"
            p = profile("ليان")
            p["draft"] = dict(BASE, guests=22)
            record("1", p, "mock", "energy", "silence", root=td)
            with self.assertRaises(ValueError):
                evaluate(path)
            with path.open() as f:
                row = next(csv.DictReader(f))
            row.update(expected_guests="22", expected_time="20:00", expected_name="ليان",
                       expected_date=TOMORROW, expected_status="draft", human_verified="yes")
            write_csv(path, [row], COLUMNS)
            stats = {r["field"]: r["correct"] for r in evaluate(path)}
            self.assertEqual((stats["guests"], stats["time"], stats["all_fields"]), (1, 0, 0))


class AdapterTests(unittest.TestCase):
    def test_replay_reports_missing_and_multiple_segments(self):
        from voice_demo.vad_replay import replay
        d = TurnDetector(mock=True)
        silence = bytes(640 * (d.end_frames + 5))
        speech = np.full(320*24, 2500, dtype="<i2").tobytes()
        self.assertEqual(replay(d, silence)["segments"], 0)
        self.assertEqual(replay(d, speech+silence+speech)["segments"], 2)
        self.assertEqual(replay(d, speech)["duration_ms"], 480)

    def test_silero_keeps_all_samples_and_resets(self):
        windows = []
        class Model:
            def reset_states(self):
                self.resets = getattr(self, "resets", 0) + 1

            def __call__(self, data, rate):
                assert rate == 16000 and len(data) == 512
                windows.append(data.copy())
                return np.float32(.9)

        model = Model()
        fake = SimpleNamespace(inference_mode=contextlib.nullcontext, from_numpy=lambda x: x)
        with patch.dict(sys.modules, torch=fake, silero_vad=SimpleNamespace(load_silero_vad=lambda: model)):
            detector = TurnDetector(backend="silero")
            samples = np.arange(320*8, dtype="<i2")
            for frame in np.split(samples, 8):
                detector.feed(frame.tobytes())
            np.testing.assert_array_equal(np.concatenate(windows), samples/32768)
            detector.feed(bytes(640))
            self.assertEqual(len(detector.vad.pending), 640)
            resets = model.resets
            detector.reset()
            self.assertEqual(model.resets, resets+1)
            self.assertFalse(detector.vad.pending)
            self.assertEqual(detector.vad.probability, 0)

    def test_cohere_interface_and_input_scaling(self):
        class Batch(dict):
            def to(self, device, dtype):
                assert device == "cpu"
                return self
        eng = STTEngine("cohere")
        adapter = eng.model = Cohere.__new__(Cohere)
        adapter.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        adapter.processor = Mock(return_value=Batch(features=[1], audio_chunk_index=[0]))
        adapter.processor.decode.return_value = ["مرحبا"]
        adapter.model = Mock(device="cpu", dtype="float32")
        self.assertEqual(eng.transcribe(b"\x00\x40"*16000).text, "مرحبا")
        args, kw = adapter.processor.call_args
        self.assertEqual((args[0][0], kw["language"], kw["sampling_rate"]), (.5, "ar", 16000))
        self.assertNotIn("audio_chunk_index", adapter.model.generate.call_args.kwargs)
        self.assertEqual(adapter.processor.decode.call_args.kwargs["audio_chunk_index"], [0])

    def test_nemo_input_cleanup(self):
        eng = STTEngine("lemura")
        adapter = eng.model = Lemura.__new__(Lemura)
        seen = []
        def decode(paths, **kw):
            seen.append(Path(paths[0]))
            with wave.open(paths[0], "rb") as w:
                self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()), (16000, 1, 2))
            return [SimpleNamespace(text="أهلين")]
        adapter.model = SimpleNamespace(transcribe=decode)
        self.assertEqual(eng.transcribe(bytes(32000)).text, "أهلين")
        self.assertFalse(seen[0].exists())


class CallGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_bad_audio_never_reaches_planner_or_store(self):
        with patch.dict(os.environ, MOCK_MODE="1"):
            from voice_demo.main import Call, app
        for text, endpoint, reason in [("أوه " * 75, "silence", "repetition"),
                                       ("تمام", "max_duration", "max_duration"),
                                       ("أكدي", "stream_gap", "stream_gap"),
                                       ("", "silence", "empty")]:
            speech = SimpleNamespace(transcribe_result=lambda pcm: Transcript(text), plan=AsyncMock())
            store = Mock()
            ws = SimpleNamespace(send_json=AsyncMock())
            with patch.object(app, "state", SimpleNamespace(store=store, speech=speech)):
                call = Call(ws, "demo", profile("ليان", "female"), TurnDetector(mock=True))
                call.safe_speak = AsyncMock()
                await call.process(0, pcm=bytes(32000), endpoint=endpoint)
            speech.plan.assert_not_awaited()
            store.put.assert_not_called()
            call.safe_speak.assert_awaited_once()
            self.assertEqual(ws.send_json.await_args.args[0]["guard"], reason)
            self.assertEqual(call.p["turns"], 0)


class SocketBookingTests(unittest.TestCase):
    def test_spoken_draft_correction_confirmation_and_return(self):
        import json
        from fastapi.testclient import TestClient
        from voice_demo import main
        from voice_demo.speech import Speech

        turns = [
            ("بدي أحجز لبكرا", "reserve", {"date": TOMORROW}),
            ("ثمانية ونص المسا", "reserve", {"time": "20:30"}),
            ("ثنين وعشرين", "reserve", {}),
            ("باسم ليان", "reserve", {"name": "ليان"}),
            ("لحظة sorry خليهم تمنتعش شخص", "modify", {"guests": 18}),
            ("تمام أكدي الحجز", "confirm", {}),
        ]
        plans = [{"action": a, "patch": changes} for _, a, changes in turns]
        transcripts = [Transcript(t) for t, _, _ in turns]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DEMO_STORE=str(Path(tmp)/"test.json")), \
                patch.object(main, "MOCK", True), patch.object(Speech, "transcribe_result", side_effect=transcripts), \
                patch.object(Speech, "plan", new=AsyncMock(side_effect=plans)), TestClient(main.app) as client:
            self.assertEqual(client.get("/api/health").json()["vad"], "energy")
            client.post("/api/login", json={"name": "ليان", "gender": "female"})
            with client.websocket_connect("/ws") as ws:
                def read_reply():
                    events = []
                    for _ in range(60):
                        msg = ws.receive()
                        if msg.get("text"):
                            evt = json.loads(msg["text"])
                            events.append(evt)
                            self.assertNotEqual(evt["type"], "error")
                            if evt["type"] == "audio_end":
                                ws.send_json({"type": "playback_done", "turn": evt["turn"]})
                                return events
                    self.fail("No audio_end")
                read_reply()
                for index, (spoken, _, _) in enumerate(turns):
                    for _ in range(25):
                        ws.send_bytes(np.full(320, 3000, dtype="<i2").tobytes())
                    for _ in range(40):
                        ws.send_bytes(bytes(640))
                    events = {evt["type"]: evt for evt in read_reply()}
                    self.assertEqual(events["endpoint"]["reason"], "silence")
                    self.assertEqual(events["asr_diagnostic"]["raw"], spoken)
                    public = events["profile"]["profile"]
                    if index == 3:
                        self.assertEqual(public["seating"], "طاولتين جنب بعض")
                    if index == 4:
                        self.assertEqual(public["seating"], "طاولة وحدة")
                        self.assertIsNone(public["booking"])
            client.post("/api/logout")
            p = client.post("/api/login", json={"name": "ليان"}).json()
            self.assertEqual(p["booking"], dict(BASE, guests=18))
            self.assertEqual(p["turns"], 6)
