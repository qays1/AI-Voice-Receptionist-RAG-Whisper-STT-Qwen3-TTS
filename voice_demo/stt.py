"""Shared local ASR adapter for the live call and reproducible benchmark."""
import os
from dataclasses import dataclass
import numpy as np
from .jo_numbers import normalize
from .optional_asr import LEMURA, COHERE, Lemura, Cohere

MLX_TURBO = "mlx-community/whisper-large-v3-turbo"

def repetitive(text):
    """Flag verbatim loops, not normal hesitation or a twice-spoken number."""
    tokens = normalize(text).split()
    for width in range(1, 6):
        repeats = 6 if width == 1 else 4
        span = width * repeats
        for start in range(len(tokens) - span + 1):
            if tokens[start:start+span] == tokens[start:start+width] * repeats:
                return True
    return False


@dataclass
class Transcript:
    text: str
    avg_logprob: float | None = None
    max_no_speech: float | None = None

    @property
    def uncertain(self):
        # Heuristic, not calibrated confidence or a probability of correctness.
        return ((self.avg_logprob is not None and self.avg_logprob < -1.0) or
                (self.max_no_speech is not None and self.max_no_speech > .65))

class STTEngine:
    def __init__(self, backend=None, model=None, device=None):
        self.backend = backend or os.getenv("STT_BACKEND", "whisper")
        defaults = {"whisper": os.getenv("WHISPER_MODEL", "medium"),
                    "mlx": os.getenv("MLX_MODEL", MLX_TURBO),
                    "lemura": LEMURA, "cohere": COHERE}
        if self.backend not in defaults:
            raise ValueError("Unknown ASR backend: " + self.backend)
        self.model_name = model or defaults[self.backend]
        self.device = device or os.getenv("STT_DEVICE", "cpu")

    @property
    def label(self):
        if self.backend == "cohere" and self.model_name == COHERE:
            return "Cohere Jordanian"
        if self.backend == "lemura" and self.model_name == LEMURA:
            return "Lemura Arabic Lite"
        prefix = {"mlx": "MLX", "whisper": "Whisper", "cohere": "Cohere", "lemura": "Lemura"}
        return prefix[self.backend] + " " + self.model_name.split("/")[-1]

    def load(self):
        if self.backend in ("lemura", "cohere"):
            adapter = Lemura if self.backend == "lemura" else Cohere
            self.model = adapter(self.model_name, self.device)
        elif self.backend == "mlx":
            import mlx_whisper
            self.mlx = mlx_whisper
        else:
            import whisper
            self.model = whisper.load_model(self.model_name, device=self.device)

    def transcribe(self, pcm):
        if self.backend == "lemura":
            return Transcript(self.model.decode(pcm))
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768.0
        if self.backend == "cohere":
            return Transcript(self.model.decode(x))
        options = dict(language="ar", task="transcribe", temperature=0.0,
                       condition_on_previous_text=False, initial_prompt=None,
                       compression_ratio_threshold=2.4, no_speech_threshold=0.6)
        if self.backend == "mlx":
            result = self.mlx.transcribe(x, path_or_hf_repo=self.model_name, verbose=None, **options)
        else:
            result = self.model.transcribe(x, fp16=self.device.startswith("cuda"), **options)
        segments = [s for s in result.get("segments", []) if str(s.get("text", "")).strip()]
        probs = [float(s["avg_logprob"]) for s in segments if s.get("avg_logprob") is not None]
        silence = [float(s["no_speech_prob"]) for s in segments if s.get("no_speech_prob") is not None]
        return Transcript(str(result.get("text", "")).strip(), sum(probs)/len(probs) if probs else None, max(silence) if silence else None)

    def warmup(self):
        # One silent input loads lazy MLX weights before a timed recording.
        self.transcribe(bytes(16000*2))
