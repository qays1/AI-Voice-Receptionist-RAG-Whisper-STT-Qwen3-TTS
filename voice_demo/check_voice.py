"""Run independently of STT/LLM to audition the actual Sofelia voice."""
from pathlib import Path
import argparse
import wave
from dotenv import load_dotenv
from .speech import Speech
from .dialogue import normalize_speech

def main():
    root=Path(__file__).resolve().parent
    load_dotenv(root/".env")
    parser=argparse.ArgumentParser()
    parser.add_argument("--text",default="يعطيك العافية، أهلين وسهلين بدار عمّان! كيف بقدر أساعدك؟")
    parser.add_argument("--output",default=str(root/"data"/"voice_check.wav"))
    args=parser.parse_args()
    speech=Speech();speech.load_tts()
    from .main import phrases
    pcm=b"".join(speech.synthesize(p) for p in phrases(normalize_speech(args.text)))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(out),"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(pcm)
    print(f"Saved {out} — {len(pcm)/48000:.2f} seconds")
if __name__=="__main__":main()
