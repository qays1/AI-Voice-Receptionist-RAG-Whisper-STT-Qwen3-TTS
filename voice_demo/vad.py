"""20 ms 16 kHz PCM endpointing, energy gate and conservative acoustic barge-in."""
import collections
import os
import numpy as np

FRAME_BYTES = 640

def backend_name(mock=False):
    return "energy" if mock else os.getenv("VAD_BACKEND", "webrtc").strip().lower()


class SileroStream:
    """One recurrent state per call. Bridge 20 ms transport to contiguous 32 ms windows."""
    def __init__(self, threshold):
        if not 0 < threshold < 1:
            raise ValueError("SILERO_THRESHOLD must be between 0 and 1")
        try:
            import torch
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise RuntimeError("Install voice_demo/requirements-silero.txt or use VAD_BACKEND=webrtc") from exc
        self.torch = torch
        self.threshold = threshold
        self.model = load_silero_vad()
        self.reset()

    def reset(self):
        self.model.reset_states()
        self.pending = bytearray()
        self.probability = 0.0

    def is_speech(self, frame, rate):
        if rate != 16000:
            raise ValueError("Expected 16 kHz")
        self.pending.extend(frame)
        while len(self.pending) >= 1024:
            samples = np.frombuffer(self.pending[:1024], dtype="<i2").astype(np.float32)/32768.0
            del self.pending[:1024]
            with self.torch.inference_mode():
                self.probability = float(self.model(self.torch.from_numpy(samples), rate).item())
        # Reuse only the last decision until a whole new window is available.
        return self.probability >= self.threshold


class TurnDetector:
    def __init__(self, mock=False, backend=None):
        self.mock = mock
        self.end_frames = max(15, int(os.getenv("VAD_END_MS", "650")) // 20)
        self.max_frames = max(self.end_frames + 20, int(float(os.getenv("VAD_MAX_SECONDS", "12")) * 50))
        self.min_rms = max(40.0, float(os.getenv("VAD_MIN_RMS", "220")))
        self.barge_rms = max(self.min_rms, float(os.getenv("VAD_BARGE_RMS", "550")))
        self.backend = "energy" if mock else backend or backend_name()
        if self.backend == "webrtc":
            import webrtcvad
            self.vad = webrtcvad.Vad(int(os.getenv("VAD_MODE", "2")))
        elif self.backend == "silero":
            self.vad = SileroStream(float(os.getenv("SILERO_THRESHOLD", "0.5")))
        elif not mock:
            raise ValueError("VAD_BACKEND must be webrtc or silero")
        self.noise = self.min_rms / 3
        self.reset()

    def reset(self):
        if self.backend == "silero":
            self.vad.reset()
        self.preroll = collections.deque(maxlen=20)
        self.flags = collections.deque(maxlen=18)
        self.active = False
        self.frames = []
        self.quiet = self.voiced = 0
        self.peak = 0.0
        self.last_rms = 0.0
        self.reason = ""
        self.tail_ms = 0

    def finish(self, reason="manual"):
        if not self.active:
            self.reset()
            return None, None
        # Leave a short tail for the final consonant.
        tail_ms = 20 * self.quiet
        trim = max(0, self.quiet - 6)
        pcm = b"".join(self.frames[:-trim] if trim else self.frames)
        event = "end" if self.voiced >= 8 else "short"
        self.reset()
        self.reason = reason
        self.tail_ms = tail_ms
        return event, pcm

    def feed(self, frame, barge=False):
        if len(frame) != FRAME_BYTES:
            return None, None
        a = np.frombuffer(frame, dtype="<i2").astype(np.float32)
        a -= a.mean()  # DC bias is not speech energy.
        rms = float(np.sqrt(np.mean(a*a)))
        # Constant synthetic test frames are used by the explicit transport mock.
        if self.mock:
            a = np.frombuffer(frame, dtype="<i2").astype(np.float32)
            rms = float(np.sqrt(np.mean(a*a)))
        self.last_rms = rms
        self.peak = max(rms, self.peak * .97)
        classified = True if self.mock else self.vad.is_speech(frame, 16000)
        if self.active:
            threshold = max(self.min_rms * .64, self.noise * 1.9, self.peak * .045)
        else:
            threshold = max(self.barge_rms if barge else self.min_rms,
                            self.noise * (4.0 if barge else 2.5))
        speech = classified and rms >= threshold

        if not self.active:
            # Track ordinary room noise only when not listening to assistant playback.
            if not barge and not speech:
                self.noise = .96 * self.noise + .04 * min(rms, self.min_rms * 3)
            self.preroll.append(frame)
            self.flags.append(speech)
            window = 18 if barge else 7
            required = 14 if barge else 5
            recent = list(self.flags)[-window:]
            if len(recent) >= required and sum(recent) >= required:
                self.active = True
                self.frames = list(self.preroll)
                self.voiced = sum(recent)
                self.quiet = 0
                return "start", None
            return None, None

        self.frames.append(frame)
        if speech:
            self.quiet = 0
            self.voiced += 1
        else:
            self.quiet += 1
        if self.quiet >= self.end_frames:
            return self.finish("silence")
        if len(self.frames) >= self.max_frames:
            return self.finish("max_duration")
        return None, None
