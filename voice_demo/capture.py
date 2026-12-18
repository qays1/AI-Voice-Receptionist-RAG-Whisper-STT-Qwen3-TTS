"""Opt-in local evaluation recordings; no upload, no inferred reference."""
import csv
import os
import uuid
import wave
from pathlib import Path

def save_clip(pcm, raw, root=None):
    root=Path(root or Path(__file__).resolve().parent/"data"/"benchmark_capture")
    root.mkdir(parents=True,exist_ok=True)
    audio=root/"audio";audio.mkdir(exist_ok=True)
    clip=uuid.uuid4().hex[:12]
    path=audio/(clip+".wav")
    with wave.open(str(path),"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(pcm)
    os.chmod(path,0o600)
    manifest=root/"manifest.csv"
    new=not manifest.exists()
    with manifest.open("a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["audio_id","audio_path","reference_transcript","raw_stt","human_verified"])
        if new:writer.writeheader()
        writer.writerow({"audio_id":clip,"audio_path":f"audio/{clip}.wav","reference_transcript":"","raw_stt":raw,"human_verified":"no"})
    os.chmod(manifest,0o600)
    return clip
