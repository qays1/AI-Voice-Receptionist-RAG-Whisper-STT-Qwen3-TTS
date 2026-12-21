"""Regression tests for recalling, editing and confirming a saved reservation."""
import os
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from voice_demo.dialogue import apply_turn, profile, today
from voice_demo.quick_turns import quick_plan
from voice_demo.stt import Transcript
from voice_demo.vad import TurnDetector


def previous_request(confirmed=False):
    p = profile("محمد")
    p["booking" if confirmed else "draft"] = {
        "date": (today()+timedelta(days=1)).isoformat(),
        "name": p["name"], "guests": 6, "time": "20:30",
    }
    return p


class FollowupSafetyTests(unittest.TestCase):
    def test_cancellation_requires_a_clear_immediate_answer(self):
        original = previous_request(confirmed=True)
        plan = {"action":"cancel"}
        pending, prompt = apply_turn(original, "بدي ألغي الحاجز بعد اذني", plan)
        self.assertTrue(pending["awaiting_cancel"])
        self.assertEqual(pending["booking"], original["booking"])
        for answer in ("اه", "آه", "نعم", "أيوه", "yes"):
            done, reply = apply_turn(pending, answer, {"action":"confirm"})
            self.assertNotEqual(prompt, reply)
            self.assertIsNone(done["booking"])
            self.assertNotIn("awaiting_cancel", done)
        for answer in ("لا", "ما تلغي الحجز", "آه؟", "تمام", "ثبتي الحجز", "شو كان الحجز؟"):
            kept, _ = apply_turn(pending, answer, plan)
            kept, _ = apply_turn(kept, "اه", plan)
            self.assertEqual(kept["booking"], original["booking"], answer)
        uncertain, _ = apply_turn(pending, "آه", plan, uncertain=True)
        self.assertEqual(uncertain["booking"], original["booking"])
        self.assertNotIn("awaiting_cancel", uncertain)

    def test_llm_cannot_arm_cancellation_from_a_question_or_negative(self):
        original = previous_request(confirmed=True)
        for text in ("إذا بدي ألغي الحجز شو بعمل؟", "ألغي الحجز؟", "ما بدي ألغي الحجز",
                     "لا تلغي الحجز", "شو وضع الحاجز", "آه"):
            p, _ = apply_turn(original, text, {"action":"cancel"})
            self.assertNotIn("awaiting_cancel", p)
            p, _ = apply_turn(p, "آه", {"action":"cancel"})
            self.assertEqual(p["booking"], original["booking"], text)

    def test_short_cancel_command_needs_a_target(self):
        p = previous_request(confirmed=True)
        for text in ("الغيه", "cancel", "بدي ألغي الحاجز"):
            asked, _ = apply_turn(p, text, {"action":"cancel"})
            self.assertTrue(asked["awaiting_cancel"])
            self.assertEqual(asked["booking"], p["booking"])
        empty, _ = apply_turn(profile("ليان"), "بدي ألغي الحجز بعد إذنك", {"action":"cancel"})
        self.assertNotIn("awaiting_cancel", empty)

    def test_confirmed_booking_is_preserved_until_approval(self):
        p = previous_request(confirmed=True)
        original = p["booking"].copy()
        text = "طب بدنا نخليهم ٨ أشخاص والساعة ١٩:٣٠"
        p, _ = apply_turn(p, text, quick_plan(p, text))
        self.assertEqual(p["booking"], original)
        self.assertEqual(p["draft"], dict(original, time="19:30", guests=8))
        self.assertTrue(p["awaiting"])
        text = "طيب شو كان الحجز؟"
        p, reply = apply_turn(p, text, quick_plan(p, text))
        self.assertIn("ثمانية ونص", reply)
        self.assertIn("تعديل", reply)
        self.assertFalse(p["awaiting"])
        self.assertEqual(p["booking"], original)
        self.assertEqual(p["draft"]["guests"], 8)

    def test_count_and_time_are_independent(self):
        p = previous_request()
        for text, count, clock in [
            ("خليهم ستة الساعة السابعة المسا", 6, "19:00"),
            ("خليهم شخصين الساعة تنين المسا", 2, "14:00"),
            ("طب بدنا نخليهم ثمانية عالسبعة ونص المسا", 8, "19:30"),
            ("بدي أخليهم ثنين وعشرين شخص على الساعة تسعة إلا ربع المسا", 22, "20:45"),
            ("خليهم four people الساعة eight pm", 4, "20:00"),
        ]:
            with self.subTest(text=text):
                plan = quick_plan(p, text)
                self.assertIsNotNone(plan)
                updated, _ = apply_turn(p, text, plan)
                self.assertEqual(updated["draft"], dict(p["draft"], time=clock, guests=count))
                self.assertTrue(updated["awaiting"])
                self.assertIsNone(updated["booking"])

    def test_incomplete_or_unrelated_edits_fall_through_as_a_whole(self):
        for text in ["طب بدنا نخليهم ثمان أشخاص الساعة سبعة",
                     "خليهم ثمانية الساعة سبعة المسا أو تسعة",
                     "ما بدنا نخليهم ثمان أشخاص الساعة سبعة المسا",
                     "خليهم الساعة سبعة المسا", "خليهم ٨ أشخاص الساعة ١٩:٠٠؟",
                     "خليهم أربعة الساعة ٧:٣٠", "خليهم ستة الساعة سبعة المسا وغيري الاسم",
                     "شو كان الحجز وكم صار العدد؟", "باي بس غيري الوقت", "شو يعني باي؟"]:
            self.assertIsNone(quick_plan(previous_request(), text), text)

    def test_capacity_failure_does_not_edit_time(self):
        p = previous_request()
        text = "طب بدنا نخليهم واحد وأربعين شخص الساعة سبعة المساء"
        updated, reply = apply_turn(p, text, quick_plan(p, text))
        self.assertEqual(updated["draft"], p["draft"])
        self.assertFalse(updated["awaiting"])
        self.assertEqual(updated["asked_slot"], "guests")
        self.assertIn("أربعين", reply)

    def test_farewell_does_not_approve_or_cancel(self):
        p = previous_request()
        p["awaiting"] = True
        for text in ["يلا باي باي", "تمام، يلا باي", "مع السلامة", "شكراً bye bye"]:
            new, reply = apply_turn(p, text, quick_plan(p, text))
            self.assertIn("مع السلامة", reply)
            self.assertFalse(new["awaiting"])
            self.assertIsNone(new["booking"])
            self.assertEqual(new["draft"], p["draft"])
        p, reply = apply_turn(p, "يلا باي باي", {"action":"cancel"})
        self.assertIn("ما ثبّتنا", reply)
        self.assertTrue(p["draft"])


class ControllerReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_permission_is_call_local_and_expires(self):
        with patch.dict(os.environ, MOCK_MODE="1"):
            from voice_demo import main
        from voice_demo.storage import Store
        store = Store(memory=True)
        token, _ = store.login("أحمد", "unknown")
        speech = SimpleNamespace(plan=AsyncMock(return_value={"action":"cancel"}),
                                 transcribe_result=Mock(return_value=Transcript("اه")))
        def connect():
            key, p = store.get(token)
            call = main.Call(SimpleNamespace(send_json=AsyncMock()), key, p, TurnDetector(mock=True),
                             guest_store=store, speech=speech)
            call.safe_speak = AsyncMock()
            return call

        for case in ("new call", "expired", "interrupted", "skipped turn", "typed"):
            with self.subTest(case=case):
                call = connect()
                call.seq = 2
                await call.process(2, text="بدي ألغي الحاجز بعد اذني")
                self.assertNotIn("awaiting_cancel", store.get(token)[1])
                if case == "new call":
                    call = connect()
                if case == "expired":
                    call.cancel_question = (2, 0)
                call.seq = 4 if case == "skipped turn" else 3
                if case == "interrupted":
                    await call.process(call.seq, pcm=bytes(16000))
                else:
                    await call.process(call.seq, text="اه")
                self.assertEqual(store.get(token)[1]["booking"] is None, case == "typed")

    async def test_four_transcripts_end_in_confirmed_booking_without_remote_calls(self):
        with patch.dict(os.environ, MOCK_MODE="1"):
            from voice_demo import main
        utterances = ["شو كان الحجز", "طب بدنا نخليهم ثمان أشخاص الساعة سبعة المساء",
                      "تمام", "يلا باي باي"]
        speech = SimpleNamespace(
            plan=AsyncMock(side_effect=AssertionError("Unexpected remote request")),
            transcribe_result=Mock(side_effect=[Transcript(text) for text in utterances]))
        state = SimpleNamespace(store=Mock(), speech=speech)
        ws = SimpleNamespace(send_json=AsyncMock())
        with patch.object(main.app, "state", state), patch.object(main, "MOCK", False), \
                patch.dict(os.environ, QUICK_TURNS="1"):
            call = main.Call(ws, "demo", previous_request(), TurnDetector(mock=True))
            call.safe_speak = AsyncMock()
            stages = [("draft","draft"), ("draft","confirm"), ("confirm","booked"), ("booked","booked")]
            for i, (before, after) in enumerate(stages, 2):
                call.seq = i
                await call.process(i, pcm=bytes(16000), endpoint="silence", tail_ms=640)
                args = call.safe_speak.await_args.args
                self.assertEqual(args[0], i)
                self.assertEqual(args[3]["route"], "local")
                self.assertEqual((args[3]["before"],args[3]["after"]), (before,after))
                if i == 2:
                    self.assertIn("ثمانية ونص المسا", args[1])
                    self.assertIn("ما ثبّتناه", args[1])
                if i == 3:
                    self.assertIsNone(call.p["booking"])
                    self.assertIn("ثمان أشخاص", args[1])
                if i == 5:
                    self.assertIn("مع السلامة", args[1])
            self.assertEqual(call.p["booking"], dict(previous_request()["draft"], guests=8, time="19:00"))
            self.assertFalse(call.p["draft"])
            speech.plan.assert_not_awaited()
