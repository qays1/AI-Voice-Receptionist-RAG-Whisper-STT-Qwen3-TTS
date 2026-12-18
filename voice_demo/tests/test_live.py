"""Exercise the actual process boundary without fetching any model or using a key."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from voice_demo import live
from voice_demo.asr_worker import IsolatedASR, WorkerError
from voice_demo.speech import Speech
from voice_demo.stt import STTEngine
from voice_demo.optional_asr import COHERE

# Inject only the heavyweight decoder. The child uses the normal protocol, NumPy
# audio conversion, warm-up, request loop and process cleanup.
CHILD = """
import os, runpy, sys
from voice_demo import stt
assert 'OPENROUTER_API_KEY' not in os.environ
class FakeCohere:
    def __init__(self, name, device):
        assert name == stt.COHERE and device == 'cpu'
        self.calls = 0
    def decode(self, x):
        self.calls += 1
        if self.calls == 1:
            assert len(x) == 16000 and not x.any()
            return ''
        if x[0] < 0:
            raise ValueError('bad recording')
        assert x[0] == .5
        return 'حجز ' + str(self.calls)
stt.Cohere = FakeCohere
runpy.run_module('voice_demo.asr_worker', run_name='__main__')
"""
SPAWN = subprocess.Popen


def fake_model(command, **kwargs):
    return SPAWN([sys.executable, "-u", "-c", CHILD, *command[4:]], **kwargs)


class LiveTests(unittest.TestCase):
    def test_cached_environment_installs_only_on_change(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(live, "ROOT", Path(tmp)):
            req = Path(tmp)/"requirements-cohere.txt"
            req.write_text("fake-package")
            def run(cmd, **kwargs):
                if cmd[1:3] == ["-m", "venv"]:
                    python = Path(cmd[-1])/"bin"/"python"
                    python.parent.mkdir(parents=True, exist_ok=True)
                    python.touch()
            with patch.object(live.subprocess, "run", side_effect=run) as execute:
                first = live.setup("cohere")
                self.assertEqual(first, live.setup("cohere"))
                installs = [c.args[0] for c in execute.call_args_list if "install" in c.args[0]]
                self.assertEqual(len(installs), 1)
                self.assertNotEqual(first, sys.executable)
                self.assertEqual(installs[0][0], first)
                req.write_text("fake-package==2")
                live.setup("cohere")
                self.assertEqual(sum("install" in c.args[0] for c in execute.call_args_list), 2)

    def test_launcher_sets_explicit_environment(self):
        with patch.dict(os.environ, MOCK_MODE="1", STT_BACKEND="mlx", VAD_BACKEND="silero"), \
                patch.object(live, "setup", return_value="/isolated/bin/python") as setup, \
                patch("uvicorn.run") as run:
            live.main(["cohere"])
            setup.assert_called_once_with("cohere")
            run.assert_called_once_with("voice_demo.main:app", host="127.0.0.1", port=8001)
            self.assertEqual(os.environ["STT_BACKEND"], "cohere")
            self.assertEqual(os.environ["VAD_BACKEND"], "webrtc")
            self.assertEqual(os.environ["MOCK_MODE"], "0")
            self.assertEqual(os.environ["ASR_WORKER_PYTHON"], "/isolated/bin/python")

    def test_rollback_uses_no_worker_or_setup(self):
        with patch.dict(os.environ, ASR_WORKER_PYTHON="/old/bin/python"), \
                patch.object(live, "setup") as setup, patch("uvicorn.run"):
            live.main(["mlx"])
            setup.assert_not_called()
            self.assertEqual(os.environ["ASR_WORKER_PYTHON"], "")
            self.assertEqual(os.environ["STT_BACKEND"], "mlx")

    def test_benchmark_runs_in_isolated_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(live, "setup", return_value="/worker"), \
                patch("os.execv", side_effect=SystemExit(0)) as execute:
            path = Path(tmp)/"verified.csv"
            path.touch()
            with self.assertRaises(SystemExit):
                live.main(["cohere", "--benchmark", "--manifest", str(path)])
            python, cmd = execute.call_args.args
            self.assertEqual(python, "/worker")
            self.assertIn("voice_demo.benchmark", cmd)
            self.assertIn(str(path), cmd)
            self.assertTrue(cmd[-1].endswith("cohere_run"))

    def test_worker_roundtrip_recovery_and_cleanup(self):
        with patch.dict(os.environ, STT_BACKEND="cohere", STT_DEVICE="cpu",
                        OPENROUTER_API_KEY="not-a-real-key", ASR_WORKER_PYTHON=sys.executable), \
                patch("voice_demo.asr_worker.subprocess.Popen", side_effect=fake_model) as spawn:
            speech = Speech()
            try:
                speech.load_stt()
                worker = speech.stt
                child = worker.process
                self.assertTrue(speech.asr_info()["ready"])
                self.assertEqual(speech.asr_info()["stt_model"], COHERE)
                self.assertEqual(speech.transcribe(b"\x00\x40"*320), "حجز 2")
                with self.assertRaises(WorkerError):
                    speech.transcribe(b"\x00\x80"*320)
                self.assertEqual(speech.transcribe(b"\x00\x40"*320), "حجز 4")
                self.assertEqual(spawn.call_count, 1)
            finally:
                speech.close()
            self.assertEqual(child.poll(), 0)
            self.assertFalse(speech.asr_info()["ready"])
            self.assertIsNone(speech.asr_info()["stt_model"])
            speech.close()

    def test_unexpected_exit_does_not_advertise_success(self):
        worker = IsolatedASR(sys.executable, STTEngine("cohere", device="cpu"))
        with patch("voice_demo.asr_worker.subprocess.Popen", side_effect=fake_model):
            worker.load()
        try:
            worker.process.terminate()
            worker.process.wait(timeout=4)
            self.assertFalse(worker.running)
            with self.assertRaises(WorkerError):
                worker.transcribe(bytes(640))
        finally:
            worker.close()

    def test_bad_startup_is_fatal(self):
        def broken(command, **kwargs):
            return SPAWN([sys.executable, "-c", "raise SystemExit(1)"], **kwargs)
        worker = IsolatedASR(sys.executable, STTEngine("cohere"))
        with patch("voice_demo.asr_worker.subprocess.Popen", side_effect=broken):
            with self.assertRaises(WorkerError):
                worker.load()
        self.assertFalse(worker.running)

    def test_health_and_call_follow_loaded_worker_despite_env_change(self):
        from fastapi.testclient import TestClient
        from voice_demo import main
        from voice_demo.vad import TurnDetector
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, STT_BACKEND="cohere", STT_DEVICE="cpu", OPENROUTER_API_KEY="test",
                           ASR_WORKER_PYTHON=sys.executable, DEMO_STORE=str(Path(tmp)/"demo.json")), \
                patch.object(main, "MOCK", False), \
                patch.object(main, "TurnDetector", side_effect=lambda *args: TurnDetector(mock=True)), \
                patch.object(Speech, "load_tts"), patch.object(Speech, "synthesize", return_value=bytes(4800)), \
                patch("voice_demo.asr_worker.subprocess.Popen", side_effect=fake_model), \
                TestClient(main.app) as client:
            os.environ["STT_BACKEND"] = "whisper"
            info = client.get("/api/health").json()
            self.assertEqual(info["stt_backend"], "cohere")
            self.assertEqual(info["stt_model"], COHERE)
            self.assertTrue(info["isolated"])
            client.post("/api/login", json={"name": "test"})
            with client.websocket_connect("/ws") as socket:
                self.assertEqual(socket.receive_json()["info"], info)
            main.app.state.speech.close()
            self.assertFalse(client.get("/api/health").json()["ready"])

    def test_mock_never_claims_a_model(self):
        with patch.dict(os.environ, STT_BACKEND="cohere"):
            info = Speech(mock=True).asr_info()
        self.assertEqual(info["stt_backend"], "mock")
        self.assertIsNone(info["stt_model"])
