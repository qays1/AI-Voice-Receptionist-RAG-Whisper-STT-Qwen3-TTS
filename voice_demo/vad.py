"""20 ms 16 kHz PCM endpointing, energy gate and conservative acoustic barge-in."""
import collections
import os
import numpy as np

FRAME_BYTES = 640

class TurnDetector:
    def __init__(self, mock=False):
        self.mock = mock
        self.end_frames = max(15, int(os.getenv("VAD_END_MS", "650")) // 20)
        self.max_frames = max(self.end_frames + 20, int(float(os.getenv("VAD_MAX_SECONDS", "12")) * 50))
        self.min_rms = max(40.0, float(os.getenv("VAD_MIN_RMS", "220")))
        self.barge_rms = max(self.min_rms, float(os.getenv("VAD_BARGE_RMS", "550")))
        if not mock:
            import webrtcvad
            self.vad = webrtcvad.Vad(int(os.getenv("VAD_MODE", "2")))
        self.noise = self.min_rms / 3
        self.reset()

    def reset(self):
        self.preroll = collections.deque(maxlen=20)
        self.flags = collections.deque(maxlen=18)
        self.active = False
        self.frames = []
        self.quiet = self.voiced = 0
        self.peak = 0.0
        self.last_rms = 0.0
        self.reason = ""

    def finish(self, reason="manual"):
        if not self.active:
            self.reset()
            return None, None
        # Leave a short tail for the final consonant.
        trim = max(0, self.quiet - 6)
        pcm = b"".join(self.frames[:-trim] if trim else self.frames)
        event = "end" if self.voiced >= 8 else "short"
        self.reset()
        self.reason = reason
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
