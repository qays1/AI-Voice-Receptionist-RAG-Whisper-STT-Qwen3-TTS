"""Optional live and benchmark adapters. Install each model in its own environment."""
import tempfile
import wave
from pathlib import Path

LEMURA = "lemuralabs/lemura-arabic-asr-lite"
COHERE = "Rlamas/Cohere-Jordanian-Dialect"


class Lemura:
    def __init__(self, name, device):
        from nemo.collections.asr.models import ASRModel

        if name.endswith(".nemo"):
            self.model = ASRModel.restore_from(str(Path(name).expanduser()), map_location=device)
        else:
            self.model = ASRModel.from_pretrained(model_name=name, map_location=device)
        self.model.eval()

    def decode(self, pcm):
        # The model card uses a WAV input. The temporary file is included in timing.
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "utterance.wav")
            with wave.open(path, "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                f.writeframes(pcm)
            result = self.model.transcribe([path], batch_size=1, num_workers=0, verbose=False)
        if isinstance(result, tuple):
            result = result[0]
        value = getattr(result[0], "text", result[0])
        if not isinstance(value, str):
            raise TypeError("Unexpected NeMo transcription type")
        return value.strip()


class Cohere:
    def __init__(self, name, device):
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable. Relaunch with --device cpu")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = CohereAsrForConditionalGeneration.from_pretrained(name).to(device).eval()

    def decode(self, samples):
        with self.torch.inference_mode():
            inputs = self.processor(samples, sampling_rate=16000, return_tensors="pt", language="ar")
            inputs.to(self.model.device, dtype=self.model.dtype)
            indices = inputs.pop("audio_chunk_index", None)
            tokens = self.model.generate(**inputs, max_new_tokens=256)
            kw = {} if indices is None else {"audio_chunk_index": indices, "language": "ar"}
            text = self.processor.decode(tokens, skip_special_tokens=True, **kw)
        if isinstance(text, list) and all(isinstance(t, str) for t in text):
            text = " ".join(text)
        if not isinstance(text, str):
            raise TypeError("Unexpected Cohere transcription type")
        return text.strip()
