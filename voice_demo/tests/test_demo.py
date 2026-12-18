import os
import tempfile
import unittest
import struct
from datetime import timedelta
from pathlib import Path
import numpy as np
from voice_demo.dialogue import apply_turn,profile,today,normalize_speech,greeting
from voice_demo.storage import Store
from voice_demo.vad import TurnDetector

DATE=(today()+timedelta(days=1)).isoformat()
BOOK={"name":"قيس","date":DATE,"time":"19:30","guests":4}
def plan(action="none",patch=None,reply="أهلين"):
    return {"action":action,"patch":patch or {},"reply":reply}

class StateTests(unittest.TestCase):
    def test_booking_correction_confirmation(self):
        p=profile("قيس")
        p,r=apply_turn(p,"بدي حجز",plan("reserve",{"date":DATE}))
        self.assertIn("ساعة",r)
        p,r=apply_turn(p,"سبعة ونص",plan("reserve",{"time":"19:30"}))
        p,r=apply_turn(p,"أربعة باسمي",plan("reserve",{"guests":4,"name":"قيس"}))
        self.assertTrue(p["awaiting"]);self.assertIsNone(p["booking"])
        p,r=apply_turn(p,"sorry خلّيها ستة والساعة ثمانية",plan("modify",{"guests":6,"time":"20:00"}))
        self.assertEqual(p["draft"]["name"],"قيس");self.assertEqual(p["draft"]["date"],DATE)
        self.assertIn("ثمانية",r);self.assertIn("ست أشخاص",r)
        # A change even if misclassified as confirmation cannot book immediately.
        p,r=apply_turn(p,"خلّيها خمسة",plan("confirm",{"guests":5}))
        self.assertIsNone(p["booking"]);self.assertTrue(p["awaiting"])
        p,r=apply_turn(p,"تمام أكد",plan("confirm"))
        self.assertEqual(p["booking"]["guests"],5);self.assertFalse(p["awaiting"])
        self.assertEqual(p["turns"],6)
        self.assertEqual(len(p["history"]),12)

    def test_modify_confirmed_does_not_destroy_original(self):
        p=profile("قيس");p["booking"]=BOOK.copy()
        p,r=apply_turn(p,"غيرها للساعة ثمانية",plan("modify",{"time":"20:00"}))
        self.assertEqual(p["booking"]["time"],"19:30")
        self.assertEqual(p["draft"]["time"],"20:00")
        p,r=apply_turn(p,"أيوه",plan("confirm"))
        self.assertEqual(p["booking"]["time"],"20:00")

    def test_offtopic_and_invalid_values(self):
        p=profile("ليان")
        p["draft"]={"name":"ليان"}
        p,r=apply_turn(p,"شو الطقس؟",plan(reply="ما عندي معلومات عن الطقس، بس بقدر أساعد بالحجز."))
        self.assertEqual(p["draft"],{"name":"ليان"})
        p,r=apply_turn(p,"معلومات غلط",plan("reserve",{"guests":500,"date":"2020-01-01","time":"33:90"}))
        self.assertEqual(p["draft"],{"name":"ليان"});self.assertFalse(p["awaiting"])

    def test_number_and_date(self):
        out=normalize_speech("الحجز "+DATE+" الساعة ١٩:٣٠ لأربع أشخاص، okay")
        self.assertIn("بكرا",out);self.assertIn("سبعة ونص المسا",out);self.assertNotRegex(out,r"[0-9٠-٩]")
        self.assertIn("أوكي",out)

    def test_reopen_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"profiles.json"
            s=Store(path);token,p=s.login("قيس","male")
            key,_=s.get(token);p["booking"]=BOOK.copy();p["visits"]=1;s.put(key,p)
            s.logout(token)
            s2=Store(path);token,p=s2.login("قيس","unknown")
            self.assertEqual(p["booking"],BOOK);self.assertEqual(p["gender"],"male")
            self.assertIn("عندك حجز",greeting(p,True))
            _,new=s2.login("شخص جديد","unknown");self.assertIsNone(new["booking"])

    def test_vad_endpoint(self):
        d=TurnDetector(mock=True)
        loud=np.full(320,3000,dtype="<i2").tobytes();quiet=bytes(640)
        events=[d.feed(loud)[0] for _ in range(25)]
        self.assertIn("start",events)
        output=[d.feed(quiet) for _ in range(d.end_frames)]
        self.assertEqual(output[-1][0],"end");self.assertGreater(len(output[-1][1]),640*20)

    def test_vad_quiet_even_if_classifier_is_stuck_true(self):
        class AlwaysSpeech:
            def is_speech(self, frame, rate):return True
        d=TurnDetector(mock=True)
        d.mock=False;d.vad=AlwaysSpeech()
        voice=np.tile([3000,-3000],160).astype("<i2").tobytes()
        low_noise=np.tile([40,-40],160).astype("<i2").tobytes()
        self.assertIn("start",[d.feed(voice)[0] for _ in range(25)])
        events=[d.feed(low_noise)[0] for _ in range(d.end_frames)]
        self.assertEqual(events[-1],"end")
        self.assertEqual(d.reason,"silence")

    def test_vad_barge_in_requires_sustained_loud_audio(self):
        d=TurnDetector(mock=True)
        quiet=np.full(320,300,dtype="<i2").tobytes()
        loud=np.full(320,3000,dtype="<i2").tobytes()
        self.assertNotIn("start",[d.feed(quiet,barge=True)[0] for _ in range(100)])
        self.assertNotIn("start",[d.feed(loud,barge=True)[0] for _ in range(8)])
        self.assertIn("start",[d.feed(loud,barge=True)[0] for _ in range(10)])
        event,pcm=d.finish("manual")
        self.assertEqual(event,"end");self.assertTrue(pcm);self.assertFalse(d.active)

    def test_vad_maximum_duration_with_continuous_noise(self):
        d=TurnDetector(mock=True);d.max_frames=40
        loud=np.full(320,3000,dtype="<i2").tobytes()
        events=[d.feed(loud)[0] for _ in range(40)]
        self.assertIn("end",events)
        self.assertEqual(d.reason,"max_duration")

class SocketTests(unittest.TestCase):
    def test_greeting_protected_until_playback_and_real_barge_in(self):
        import json
        import time
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        os.environ["MOCK_MODE"]="1"
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DEMO_STORE"]=str(Path(tmp)/"store.json")
            from voice_demo.main import app
            from voice_demo.speech import Speech
            original=Speech.synthesize
            def slow_synthesize(obj,text):
                time.sleep(.15)
                return original(obj,text)
            with patch.object(Speech,"synthesize",slow_synthesize), TestClient(app) as client:
                client.post("/api/login",json={"name":"اختبار"})
                with client.websocket_connect("/ws") as ws:
                    self.assertEqual(ws.receive_json()["type"],"connected")
                    loud=np.full(320,3000,dtype="<i2").tobytes()
                    # These frames previously cancelled the greeting before TTS returned.
                    for _ in range(30):ws.send_bytes(loud)
                    for _ in range(30):
                        item=ws.receive()
                        if item.get("bytes"):
                            self.assertEqual(struct.unpack("<I",item["bytes"][:4])[0],1)
                            break
                        evt=json.loads(item["text"])
                        self.assertNotEqual(evt["type"],"interrupt")
                    else:self.fail("Greeting audio never arrived")
                    ws.send_json({"type":"playback_started","turn":1})
                    time.sleep(.45)
                    for _ in range(25):ws.send_bytes(loud)
                    for _ in range(40):
                        item=ws.receive()
                        if item.get("text"):
                            evt=json.loads(item["text"])
                            if evt["type"]=="interrupt":
                                self.assertEqual(evt["turn"],2);break
                    else:self.fail("Real barge-in was not triggered")
                    ws.send_json({"type":"end_utterance"})
                    for _ in range(30):
                        item=ws.receive()
                        if item.get("text") and json.loads(item["text"]).get("state")=="transcribing":break
                    else:self.fail("Manual endpoint did not trigger transcription")
    
    def test_audio_stream_interrupt_and_persistence(self):
        from fastapi.testclient import TestClient
        # Integration test uses explicit transport mock; no API key or weights.
        os.environ["MOCK_MODE"]="1"
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DEMO_STORE"]=str(Path(tmp)/"store.json")
            from voice_demo.main import app
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/profile").status_code,401)
                self.assertEqual(client.post("/api/login",json={"name":"أحمد","gender":"male"}).status_code,200)
                with client.websocket_connect("/ws") as ws:
                    self.assertEqual(ws.receive_json()["type"],"connected")
                    greeting_seen=False
                    for _ in range(30):
                        item=ws.receive()
                        if item.get("bytes"):
                            self.assertEqual(struct.unpack("<I",item["bytes"][:4])[0],1);greeting_seen=True
                        elif item.get("text") and '"audio_end"' in item["text"]:break
                    self.assertTrue(greeting_seen)
                    ws.send_json({"type":"text","text":"مرحبا"})
                    while True:
                        item=ws.receive_json()
                        if item["type"]=="interrupt":
                            self.assertEqual(item["turn"],2);break
                    while True:
                        item=ws.receive()
                        if item.get("bytes"):
                            self.assertEqual(struct.unpack("<I",item["bytes"][:4])[0],2);break
                    ws.send_json({"type":"interrupt"})
                    while True:
                        item=ws.receive()
                        if item.get("text") and '"interrupt"' in item["text"]:break
                    # Simulate a microphone turn (20ms samples, then endpoint silence).
                    loud=np.full(320,3000,dtype="<i2").tobytes()
                    for _ in range(25):ws.send_bytes(loud)
                    for _ in range(40):ws.send_bytes(bytes(640))
                    captured=False;transcribed=False
                    for _ in range(35):
                        item=ws.receive()
                        if item.get("bytes"):break
                        if item.get("text"):
                            import json
                            evt=json.loads(item["text"])
                            if evt.get("state")=="capturing":captured=True
                            if evt.get("state")=="transcribing":transcribed=True
                    self.assertTrue(captured);self.assertTrue(transcribed)
                p=client.get("/api/profile").json();self.assertGreater(p["turns"],0);self.assertIsNotNone(p["booking"])
                client.post("/api/logout");client.post("/api/login",json={"name":"أحمد"})
                self.assertEqual(client.get("/api/profile").json()["booking"],p["booking"])

if __name__=="__main__":unittest.main()
