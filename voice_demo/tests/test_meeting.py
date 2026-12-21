"""Exercise guest access over HTTPS and WSS without opening a public tunnel."""
import asyncio
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voice_demo import live

ORIGIN = "https://demo.example"
HEADERS = {"origin": ORIGIN}


class GuestTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, MOCK_MODE="1"):
            from voice_demo import main, meeting
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.host = Path(ctx.enter_context(tempfile.TemporaryDirectory()))/"profiles.json"
        self.host.write_text("host file must not be read")
        ctx.enter_context(patch.dict(os.environ, DEMO_STORE=str(self.host)))
        ctx.enter_context(patch.object(main, "MOCK", True))
        self.room = meeting.Meeting()
        self.room.open(ORIGIN)
        self.app = meeting.guest_app(self.room, main.voice_runtime)
        self.client = ctx.enter_context(TestClient(self.app, base_url=ORIGIN, headers=HEADERS))
        self.cookie = meeting.COOKIE

    def join(self):
        response = self.client.post("/api/join", json={"invite":self.room.invite})
        self.assertEqual(response.status_code, 200)
        return self.client.cookies[self.cookie]

    def login(self):
        response = self.client.post("/api/login", json={"name":"أحمد"})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_private_routes_and_expiration(self):
        page = self.client.get("/")
        self.assertIn('data-meeting="true"', page.text)
        self.assertNotIn(self.room.invite, page.text)
        self.assertIn("no-store", page.headers["cache-control"])
        for path in ("/docs", "/openapi.json", "/data/profiles.json"):
            self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.get("/api/profile").status_code, 401)
        self.assertEqual(self.client.post("/api/login", json={"name":"أحمد"}).status_code, 401)
        self.assertEqual(self.client.post("/api/join", json={"invite":"wrong"}).status_code, 403)
        self.assertEqual(self.client.post("/api/join", json={"invite":self.room.invite},
                                          headers={"origin":"https://other.example"}).status_code,403)
        r = self.client.post("/api/join", json={"invite":self.room.invite})
        for attribute in ("Secure", "HttpOnly", "SameSite=strict"):
            self.assertIn(attribute, r.headers["set-cookie"])
        self.login()
        self.assertEqual(self.client.post("/api/join", json={}).status_code, 200)
        self.room.deadline=0
        self.assertEqual(self.client.get("/api/profile").status_code, 410)
        with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect("wss://demo.example/ws"):
            pass

    def test_per_browser_memory_and_same_name(self):
        first = self.join()
        self.login()
        visitor = self.room.visitors[first]
        key, profile = visitor.store.get(visitor.token)
        profile["booking"]["guests"] = 12
        visitor.store.put(key, profile)
        self.client.post("/api/logout")
        self.assertEqual(self.login()["booking"]["guests"], 12)
        self.client.cookies.clear()
        other = self.join()
        self.assertNotEqual(first, other)
        self.assertEqual(self.login()["booking"]["guests"], 4)
        self.assertEqual(self.host.read_text(), "host file must not be read")

    def test_guest_cancellation_voice_then_text(self):
        from voice_demo.stt import Transcript

        def read_reply(ws):
            events = {}
            for _ in range(60):
                packet = ws.receive()
                if not packet.get("text"):
                    continue
                event = json.loads(packet["text"])
                events[event["type"]] = event
                if event["type"] == "audio_end":
                    ws.send_json({"type":"playback_done","turn":event["turn"]})
                    return events
            self.fail("No complete audio reply")

        def say(ws):
            for _ in range(30):
                ws.send_bytes(b"\xb8\x0b"*320)
            ws.send_json({"type":"end_utterance"})
            return read_reply(ws)

        self.join()
        self.login()
        speech = self.app.state.speech
        with patch.object(speech, "plan") as planner, patch.object(
                speech, "transcribe_result", side_effect=[Transcript("بدي ألغي الحاجز بعد اذني"), Transcript("آه")]), \
                self.client.websocket_connect("wss://demo.example/ws") as ws:
            read_reply(ws)
            prompt = say(ws)
            self.assertEqual(prompt["metrics"]["values"]["after"], "cancel_confirm")
            self.assertEqual(prompt["profile"]["profile"]["booking"]["guests"], 4)
            ws.send_json({"type":"text","text":"لا"})
            kept = read_reply(ws)
            self.assertEqual(kept["profile"]["profile"]["booking"]["guests"], 4)
            self.assertNotEqual(kept["assistant"]["text"], prompt["assistant"]["text"])
            ws.send_json({"type":"text","text":"بدي ألغي الحجز بعد إذنك"})
            self.assertEqual(read_reply(ws)["metrics"]["values"]["after"], "cancel_confirm")
            reply = say(ws)
            self.assertEqual(reply["metrics"]["values"]["route"], "local")
            self.assertIsNone(reply["profile"]["profile"]["booking"])
            self.assertIn("لغيت",reply["assistant"]["text"])
            planner.assert_not_awaited()
        self.assertIsNone(self.client.get("/api/profile").json()["booking"])

    def test_ws_call_busy_and_audio_capture_disabled(self):
        url = "wss://demo.example/ws"
        with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect(url):
            pass
        self.join()
        self.login()
        with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect(url,headers={"origin":"https://other.example"}):
            pass
        with self.client.websocket_connect(url) as ws:
            self.assertEqual(ws.receive_json()["type"], "connected")
            self.assertTrue(self.client.get("/api/health").json()["busy"])
            with self.client.websocket_connect(url) as busy:
                self.assertEqual(busy.receive()["code"], 1013)
            ws.send_json({"type":"capture_opt_in","enabled":True})
            got_audio = got_capture = False
            for _ in range(30):
                msg=ws.receive()
                if msg.get("bytes"):
                    got_audio=True
                if msg.get("text"):
                    event=json.loads(msg["text"])
                    if event["type"]=="capture_state":
                        self.assertFalse(event["enabled"])
                        got_capture=True
                if got_audio and got_capture:break
            self.assertTrue(got_audio and got_capture)
        self.assertFalse(self.client.get("/api/health").json()["busy"])

    def test_capture_cannot_be_enabled_on_real_path(self):
        from voice_demo import main
        from unittest.mock import AsyncMock, Mock
        from types import SimpleNamespace
        frames=[{"type":"websocket.receive","text":json.dumps({"type":"capture_opt_in","enabled":True})},
                {"type":"websocket.disconnect"}]
        ws=SimpleNamespace(receive=AsyncMock(side_effect=frames),send_json=AsyncMock())
        self.join()
        self.login()
        guest=next(iter(self.room.visitors.values()))
        key, p = guest.store.get(guest.token)
        with patch.object(main,"MOCK",False):
            call=main.Call(ws,key,p,main.TurnDetector(mock=True),guest_store=guest.store,speech=main.Speech(mock=True))
            call.greeting=AsyncMock()
            asyncio.run(call.run())
            self.assertFalse(call.capture)

    def test_launch_share_does_not_start_persistent_app(self):
        with patch.dict(os.environ,{}), patch.object(live.shutil,"which",return_value="cloudflared"), \
                patch.object(live,"setup",return_value="/mock/python"), patch("voice_demo.meeting.serve") as start:
            live.main(["cohere","--device","mps","--share"])
            start.assert_called_once_with()
            self.assertEqual(os.environ["STT_DEVICE"],"mps")
            self.assertEqual(os.environ["MOCK_MODE"],"0")


class TunnelTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_accept_quick_tunnel_url(self):
        from voice_demo.meeting import find_url
        reader=asyncio.StreamReader()
        reader.feed_data(b"see https://developers.cloudflare.com\n| https://first-second-123.trycloudflare.com |\n")
        reader.feed_eof()
        self.assertEqual(await find_url(reader),"https://first-second-123.trycloudflare.com")
        with self.assertRaises(RuntimeError):
            await find_url(reader)
