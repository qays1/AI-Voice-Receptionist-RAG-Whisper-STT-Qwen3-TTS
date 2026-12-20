"""Reservation follow-ups and timing. These tests need no API or model weights."""
import io
import json
import os
import struct
import unittest
from contextlib import redirect_stdout
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from voice_demo.dialogue import apply_turn, explicit_confirmation, profile, today
from voice_demo.quick_turns import quick_plan
from voice_demo.vad import TurnDetector


def draft():
    p = profile("قيس")
    p["draft"] = dict(date=(today()+timedelta(days=1)).isoformat(),
                      time="20:30", guests=4, name="قيس")
    p["awaiting"] = True
    return p


class FollowUpTests(unittest.TestCase):
    def local(self, p, text, **options):
        plan = quick_plan(p, text)
        self.assertIsNotNone(plan, text)
        return apply_turn(p, text, plan, **options)

    def test_booking_correction_and_return_from_a_side_question(self):
        p = profile("قيس")
        for text in ["مرحبا، بدي أحجز table لبكرا", "على الثمانية ونص المسا",
                     "ثنين وعشرين", "باسم قيس", "لحظة، sorry، خليهم ستة بدل ثنين وعشرين"]:
            p, _ = self.local(p, text)
            self.assertIsNone(p["booking"])
        self.assertEqual(p["draft"], dict(draft()["draft"], guests=6))
        p, _ = apply_turn(p, "شو نتيجة المباراة؟", {"action":"none", "reply":"بقدر أساعدك بالحجز."})
        self.assertFalse(p["awaiting"])
        p, response = self.local(p, "طيب شو صار على حجزي؟")
        self.assertIn("ما ثبّتنا", response)
        self.assertIn("ست أشخاص", response)
        self.assertTrue(p["awaiting"])
        self.assertIsNone(p["booking"])
        p, _ = self.local(p, "ثبّتيه")
        self.assertEqual(p["booking"]["guests"], 6)
        p, response = self.local(p, "شو تفاصيل الحجز؟")
        self.assertIn("حجزك مؤكّد", response)
        self.assertIn("ثمانية ونص", response)
        self.assertFalse(p["awaiting"])

    def test_short_consent_is_narrow_and_contextual(self):
        for text in ["أكدي", "ثبتي", "ثبّتيه", "أكديلي الحجز"]:
            self.assertIsNone(quick_plan(profile("قيس"), text))
            p, _ = self.local(draft(), text, uncertain=True)
            self.assertIsNone(p["booking"])
            p, _ = self.local(p, text)
            self.assertEqual(p["booking"], draft()["draft"])
        for text in ["لا تثبتيه", "أكدي؟", "ثبتي بس غيري العدد", "أكدي إذا في مجال"]:
            self.assertFalse(explicit_confirmation(text))
            self.assertIsNone(quick_plan(draft(), text))
            p, _ = apply_turn(draft(), text, {"action":"confirm"})
            self.assertIsNone(p["booking"])

    def test_correction_conflicts_and_questions_use_full_planner(self):
        for text in ["خليهم ستة بدل سبعة", "خليهم ستة؟", "خليهم ستة أو سبعة",
                     "ما تخليهم ستة", "شو صار على حجزي وغيري الساعة؟", "ستة"]:
            self.assertIsNone(quick_plan(draft(), text), text)
        p, _ = self.local(draft(), "لا، خلّيهم ستة بدل أربعة")
        self.assertEqual(p["draft"]["guests"], 6)
        self.assertIsNone(p["booking"])

    def test_pending_change_and_original_booking_do_not_merge(self):
        p = draft()
        p["booking"] = dict(p["draft"], guests=9)
        p, reply = self.local(p, "شو وضع حجزي؟")
        self.assertIn("الأصلي", reply)
        self.assertIn("أربع أشخاص", reply)
        self.assertEqual(p["booking"]["guests"], 9)
        p, _ = self.local(p, "لا")
        p, _ = self.local(p, "خليهم خمسة")
        self.assertEqual(p["draft"]["guests"], 5)
        self.assertEqual(p["booking"]["guests"], 9)

    def test_unknown_and_partial_bookings(self):
        p, reply = self.local(profile("قيس"), "عندي حجز؟")
        self.assertIn("ما عندك", reply)
        p, _ = self.local(p, "بدي أحجز لبكرا")
        p, _ = self.local(p, "شو صار بحجزي؟")
        self.assertEqual(p["asked_slot"], "time")
        self.assertFalse(p["awaiting"])
        p, _ = self.local(p, "الساعة الثامنة والنصف مساءً")
        self.assertEqual(p["draft"]["time"], "20:30")
        p, _ = self.local(p, "أربعة", uncertain=True)
        self.assertEqual(p["asked_slot"], "guests")
        self.assertNotIn("guests", p["draft"])

    def test_stale_summary_needs_new_date(self):
        p = draft()
        p["draft"]["date"] = (today()-timedelta(days=1)).isoformat()
        p, _ = self.local(p, "أكدي")
        self.assertIsNone(p["booking"])
        self.assertEqual(p["asked_slot"], "date")
        p, _ = self.local(p, "لبكرا")
        self.assertTrue(p["awaiting"])
        self.assertIsNone(p["booking"])


class CallTimingTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_phrase_reuse_keeps_turn_ids_and_call_isolation(self):
        with patch.dict(os.environ, MOCK_MODE="1"):
            from voice_demo.main import Call, app
        ws = SimpleNamespace(send_json=AsyncMock(), send_bytes=AsyncMock())
        synth = Mock(side_effect=[bytes([v])*48 for v in (1, 2, 3)])
        speech = SimpleNamespace(synthesize=synth)
        state = SimpleNamespace(store=Mock(), speech=speech)
        with patch.object(app, "state", state), redirect_stdout(io.StringIO()) as out:
            call = Call(ws, "demo", draft(), TurnDetector(mock=True))
            for i, text in enumerate(["الحجز باسم قيس.", "الحجز باسم قيس.", "الحجز باسم سارة."], 1):
                call.seq = i
                metrics = {"route":"local"}
                await call.speak(i, text, 0, metrics)
                self.assertEqual(metrics["repeat"], int(i == 2))
                self.assertEqual(metrics["tts_cached"], int(i == 2))
                packet = ws.send_bytes.await_args.args[0]
                self.assertEqual(struct.unpack("<I", packet[:4])[0], i)
                self.assertEqual(packet[4], 1 if i < 3 else 2)
            second = Call(ws, "demo2", profile("سارة"), TurnDetector(mock=True))
            await second.speak(0, "الحجز باسم سارة.", 0, {"route":"local"})
            self.assertEqual(synth.call_count, 3)
        self.assertNotIn("قيس", out.getvalue())
        self.assertNotIn("سارة", out.getvalue())

    async def test_summary_uses_one_ack_per_measured_turn(self):
        with patch.dict(os.environ, MOCK_MODE="1"):
            from voice_demo.main import Call, app
        ws = SimpleNamespace(send_json=AsyncMock(), receive=AsyncMock())
        state = SimpleNamespace(store=Mock(), speech=SimpleNamespace(mock=True, asr_info=dict))
        with patch.object(app, "state", state), redirect_stdout(io.StringIO()) as out:
            call = Call(ws, "demo", profile("ليان"), TurnDetector(mock=True))
            call.greeting = AsyncMock()
            def frames():
                for turn, route, wait in [(1, "greeting", 900), (2, "local", 1200),
                                          (3, "llm", 2700), (4, "local", 1000), (5, "llm", None)]:
                    call.seq, call.current_route, call.phase = turn, route, "awaiting_playback"
                    for _ in range(2):
                        yield {"type":"websocket.receive", "text":json.dumps({
                            "type":"playback_started", "turn":turn, "estimated_wait_ms":wait})}
                yield {"type":"websocket.disconnect"}
            ws.receive.side_effect = frames()
            await call.run()
            await call.task
            call.log_summary()
        log = out.getvalue()
        for value in ["measured_turns=3", "avg_estimated_wait_ms=1633", "local_turns=2",
                      "local_avg_ms=1100", "llm_turns=1", "llm_avg_ms=2700"]:
            self.assertIn(value, log)
        self.assertNotIn("ليان", log)
