"""A long-lived ASR process in a separate Python environment on macOS/Linux."""
import json
import os
import socket
import subprocess
import sys
from multiprocessing.connection import Connection
from pathlib import Path

from .stt import STTEngine, Transcript

ROOT = Path(__file__).resolve().parents[1]
MAX_PCM = 32000 * 60


class WorkerError(RuntimeError):
    """The selected model could not load or complete a request."""


def send_json(channel, data):
    channel.send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def serve(channel, engine):
    """Accept only 16 kHz mono PCM16. Never deserialize executable objects."""
    try:
        engine.load()
        engine.warmup()
        send_json(channel, {"backend": engine.backend, "model": engine.model_name,
                            "device": engine.device, "ready": True})
        while True:
            pcm = channel.recv_bytes(MAX_PCM)
            if not pcm:
                return
            try:
                result = engine.transcribe(pcm)
                send_json(channel, {"text": result.text})
            except Exception as exc:
                # Do not echo paths, model input or credentials in the HTTP response.
                print("[ASR] Inference failed:", type(exc).__name__, file=sys.stderr)
                send_json(channel, {"error": type(exc).__name__})
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return


class IsolatedASR:
    """Single caller at a time, serialized by Speech.stt_lock."""
    def __init__(self, python, engine):
        self.python = str(python)
        self.backend = engine.backend
        self.model_name = engine.model_name
        self.device = engine.device
        self.label = engine.label
        self.process = None
        self.channel = None

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None and self.channel is not None

    def load(self):
        if self.backend not in ("cohere", "lemura"):
            raise ValueError("Isolated ASR supports cohere or lemura")
        # Inherit the Hub cache but keep application secrets out of the child.
        env = os.environ.copy()
        for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PYTHONNOUSERSITE"] = "1"
        if self.device == "mps":
            env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            parent, child = socket.socketpair()
            with parent, child:
                self.channel = Connection(parent.detach())
                fd = child.fileno()
                self.process = subprocess.Popen(
                    [self.python, "-u", "-m", "voice_demo.asr_worker", str(fd),
                     self.backend, self.model_name, self.device],
                    cwd=ROOT, env=env, pass_fds=(fd,), stdin=subprocess.DEVNULL)
            ready = self._read(3600)
            if ready != {"backend": self.backend, "model": self.model_name,
                         "device": self.device, "ready": True}:
                raise WorkerError("ASR startup did not confirm the requested model and device")
        except BaseException:
            self.close()
            raise

    def _read(self, seconds):
        try:
            if not self.channel.poll(seconds):
                raise TimeoutError("ASR timeout")
            response = json.loads(self.channel.recv_bytes(256 * 1024))
            if not isinstance(response, dict):
                raise ValueError("Invalid ASR response")
            return response
        except (OSError, EOFError, ValueError) as exc:
            self.close()
            raise WorkerError(f"{self.label} disconnected or timed out. Check the terminal and restart.") from exc

    def transcribe(self, pcm):
        if not self.running:
            raise WorkerError("ASR is offline. Restart the demo.")
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_PCM:
            raise ValueError("Expected 16 kHz mono PCM16, up to 60 seconds")
        try:
            self.channel.send_bytes(pcm)
        except OSError as exc:
            self.close()
            raise WorkerError("Could not reach ASR. Restart the demo.") from exc
        reply = self._read(120)
        if not isinstance(reply.get("text"), str) or "error" in reply:
            raise WorkerError("ASR failed to decode the clip. Check the terminal.")
        return Transcript(reply["text"])

    def close(self):
        channel, process = self.channel, self.process
        self.channel = self.process = None
        if channel is not None:
            channel.close()
        if process is not None:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    _, fd, backend, model, device = sys.argv
    with Connection(int(fd)) as connection:
        serve(connection, STTEngine(backend, model, device))
