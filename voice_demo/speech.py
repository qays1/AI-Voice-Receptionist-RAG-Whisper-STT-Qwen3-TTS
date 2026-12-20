"""Model adapters. Keep models warm; never block the ASGI event loop."""
import asyncio
import json
import os
import sys
import threading
from pathlib import Path
import numpy as np
import httpx
from .dialogue import messages
from .stt import STTEngine, Transcript
from .asr_worker import IsolatedASR

class Speech:
    def __init__(self,mock=False):
        self.mock=mock
        self.http=None
        self.stt_lock=threading.Lock()
        self.tts_lock=threading.Lock()

    def load(self):
        if self.mock:return
        self.load_stt()
        self.load_tts()

    def load_stt(self):
        engine = STTEngine()
        python = os.getenv("ASR_WORKER_PYTHON")
        print(f"[voice] Loading {engine.label}", flush=True)
        if python:
            self.stt = IsolatedASR(python, engine)
            self.stt.load()  # Child must acknowledge both load and warm-up.
        else:
            self.stt = engine
            engine.load()
            if engine.backend in ("mlx", "cohere", "lemura"):
                engine.warmup()
        print(f"[voice] ASR ready: {self.stt.label} · {self.asr_info()['stt_device']}", flush=True)

    def asr_info(self):
        if self.mock:
            return dict(ready=True, stt="Mock", stt_backend="mock", stt_device="test",
                        stt_model=None, isolated=False)
        engine = self.stt
        isolated = isinstance(engine, IsolatedASR)
        ready = not isolated or engine.running
        return dict(ready=ready, stt=engine.label if ready else "Offline", stt_backend=engine.backend,
                    stt_device="MLX" if engine.backend == "mlx" else engine.device,
                    stt_model=engine.model_name if ready else None, isolated=isolated)

    def close(self):
        engine = getattr(self, "stt", None)
        if isinstance(engine, IsolatedASR):
            engine.close()

    async def close_http(self):
        if self.http is not None:
            await self.http.aclose()
            self.http=None

    def load_tts(self):
        import torch
        from huggingface_hub import snapshot_download
        from kokoro import KModel
        from misaki import espeak
        model_dir=os.getenv("SOFELIA_DIR") or snapshot_download(
            repo_id=os.getenv("SOFELIA_REPO","hamdallah/Sofelia-TTS-82M"),
            revision=os.getenv("SOFELIA_REVISION","main"),
            allow_patterns=["config.json","kokoro_sofelia_82M.pth","voices/eliaa.pt","sofelia_frontend.py","ar_lexicon.json"])
        root=Path(model_dir).resolve()
        # Import the upstream dialect frontend (also reads its sibling lexicon).
        sys.path.insert(0,str(root))
        try:
            from sofelia_frontend import text_to_phonemes
        finally:sys.path.pop(0)
        self.phonemes=text_to_phonemes
        self.torch=torch
        self.tts_device=os.getenv("TTS_DEVICE","cpu")
        self.tts_speed=float(os.getenv("TTS_SPEED","1.0"))
        if not 0.7 <= self.tts_speed <= 1.3:raise ValueError("TTS_SPEED must be between 0.7 and 1.3")
        self.model=KModel(repo_id="hexgrad/Kokoro-82M",config=str(root/"config.json"),model=str(root/"kokoro_sofelia_82M.pth")).to(self.tts_device).eval()
        self.voice=torch.load(root/"voices/eliaa.pt",map_location="cpu",weights_only=True)
        self.g2p=espeak.EspeakG2P(language="ar")

    def transcribe_result(self, pcm):
        if self.mock:return Transcript("مرحبا")
        with self.stt_lock:
            return self.stt.transcribe(pcm)

    def transcribe(self, pcm):
        return self.transcribe_result(pcm).text

    def synthesize(self,text):
        if self.mock:
            # Explicit diagnostic tone, never presented as actual generated speech.
            t=np.arange(4800)/24000
            return (np.sin(t*2*np.pi*440)*1600).astype("<i2").tobytes()
        with self.tts_lock:
            ps=self.phonemes(text,self.g2p)
            if not ps:raise RuntimeError("Sofelia generated no phonemes")
            if len(ps)>510:raise RuntimeError("Phrase exceeds model context; split further")
            with self.torch.inference_mode():
                audio=self.model(ps,self.voice[len(ps)-1].to(self.tts_device),self.tts_speed,return_output=False)
            x=np.asarray(audio.detach().cpu().numpy(),dtype=np.float32).reshape(-1)
            if not x.size or not np.isfinite(x).all():raise RuntimeError("Invalid Sofelia output")
            return (np.clip(x,-1,1)*32767).astype("<i2").tobytes()

    async def plan(self,p,text,on_token):
        if self.mock:
            # The mock route is for transport/state tests only.
            await on_token()
            return {"action":"none","patch":{},"reply":"أهلين! هاي نسخة اختبار للاتصال."}
        key=os.getenv("OPENROUTER_API_KEY","").strip()
        if not key:raise RuntimeError("Set OPENROUTER_API_KEY in voice_demo/.env")
        body={"model":os.getenv("OPENROUTER_MODEL","openai/gpt-4.1-mini"),"messages":messages(p,text),"temperature":0.2,"max_tokens":350,"response_format":{"type":"json_object"},"stream":True}
        chunks=[]
        if self.http is None:
            self.http=httpx.AsyncClient(timeout=httpx.Timeout(20,connect=6),
                                        limits=httpx.Limits(keepalive_expiry=60))
        async with self.http.stream("POST","https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":"Bearer "+key},json=body) as res:
            res.raise_for_status()
            async for line in res.aiter_lines():
                if not line.startswith("data:"):continue
                content=line[5:].strip()
                if content=="[DONE]":break
                evt=json.loads(content)
                if evt.get("error"):raise RuntimeError("LLM provider stream error")
                choices=evt.get("choices") or []
                if not choices:continue
                delta=choices[0].get("delta",{}).get("content")
                if delta:
                    if not chunks:await on_token()
                    chunks.append(delta)
        raw="".join(chunks).strip()
        parsed=json.loads(raw)
        if not isinstance(parsed,dict):raise ValueError("LLM response was not a JSON object")
        return parsed
