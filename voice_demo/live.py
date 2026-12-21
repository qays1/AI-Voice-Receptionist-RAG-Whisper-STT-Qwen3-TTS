"""Launch Noor with one named ASR backend. Run from the repository root."""
import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TERMS = "https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026"


def setup(backend):
    """Cache an isolated worker environment. Never pip install into the TTS interpreter."""
    requirements = ROOT / f"requirements-{backend}.txt"
    folder = ROOT / ".venv" / f"{backend}-{sys.version_info.major}.{sys.version_info.minor}"
    python = folder / "bin" / "python"
    stamp = folder / ".installed"
    signature = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(folder)], check=True)
        stamp.unlink(missing_ok=True)
    if not stamp.exists() or stamp.read_text() != signature:
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirements)], check=True)
        subprocess.run([str(python), "-m", "pip", "check"], check=True)
        stamp.write_text(signature)
    if backend == "cohere":
        print(f"[Noor] Review the base model terms at {TERMS}", flush=True)
        # Use the official interactive prompt. A token never appears in a command argument.
        subprocess.run([str(python), "-c",
                        "from huggingface_hub import get_token, login\n"
                        "if not get_token(): login(add_to_git_credential=False)"], check=True)
    return str(python)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("backend", choices=["cohere", "lemura", "mlx", "whisper"])
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu",
                    help="PyTorch ASR device. MLX uses its native runtime.")
    ap.add_argument("--vad", choices=["webrtc", "silero"], default="webrtc")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--share", action="store_true",
                    help="Start an isolated two-hour guest demo through a Cloudflare Quick Tunnel")
    ap.add_argument("--benchmark", action="store_true", help="Use the verified manifest instead of a live call")
    ap.add_argument("--manifest", default="voice_demo/data/benchmark_capture/manifest.csv")
    args = ap.parse_args(argv)
    if args.share:
        if args.benchmark:
            ap.error("--share is only available for live calls")
        if not shutil.which("cloudflared"):
            ap.error("Install the tunnel client first: brew install cloudflared")
    if args.device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if args.benchmark and not Path(args.manifest).expanduser().is_file():
        ap.error("No verified manifest. Use --manifest PATH or omit --benchmark for a live call.")
    if not args.benchmark:
        if importlib.util.find_spec("uvicorn") is None:
            ap.error("Run with .venv-voice-demo/bin/python from the demo folder.")
        if args.vad == "silero" and importlib.util.find_spec("silero_vad") is None:
            ap.error("Install the optional VAD with: .venv-voice-demo/bin/python -m pip install -r voice_demo/requirements-silero.txt")
    isolated = args.backend in ("cohere", "lemura")
    worker = setup(args.backend) if isolated else sys.executable
    if args.benchmark:
        specs = {"mlx": "mlx:mlx-community/whisper-large-v3-turbo", "whisper": "whisper:medium"}
        cmd = [worker, "-m", "voice_demo.benchmark", "--manifest", args.manifest,
               "--models", specs.get(args.backend, args.backend), "--device", args.device,
               "--output", str(ROOT/"data"/(args.backend+"_run"))]
        os.execv(worker, cmd)
    # Explicit choices take precedence over any previous .env settings, including mock mode.
    os.environ.update(STT_BACKEND=args.backend, STT_DEVICE=args.device, VAD_BACKEND=args.vad,
                      ASR_WORKER_PYTHON=worker if isolated else "", MOCK_MODE="0")
    print(f"[Noor] Requested ASR={args.backend} VAD={args.vad}. Waiting for model warm-up.", flush=True)
    if args.share:
        from .meeting import serve
        return serve()
    import uvicorn
    uvicorn.run("voice_demo.main:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
