"""Replay the same labeled audio into each VAD. This cannot recover pre-capture audio."""
import argparse
import json
from pathlib import Path

from .benchmark import prepare_manifest, write_csv
from .vad import FRAME_BYTES, TurnDetector


def replay(detector, pcm):
    # Pad the last transport frame and append silence so normal endpoints can fire.
    stream = pcm + bytes((-len(pcm)) % FRAME_BYTES + (detector.end_frames + 5)*FRAME_BYTES)
    starts, ends, short, cutoffs = [], [], 0, 0
    for pos in range(0, len(stream), FRAME_BYTES):
        event, _ = detector.feed(stream[pos:pos+FRAME_BYTES])
        ms = (pos+FRAME_BYTES)//32
        if event == "start":
            starts.append(ms)
        elif event == "end":
            ends.append(ms)
            cutoffs += int(detector.reason == "max_duration")
        elif event == "short":
            short += 1
    return dict(segments=len(ends), short=short, cutoffs=cutoffs,
                first_trigger_ms=starts[0] if starts else "",
                last_endpoint_ms=ends[-1] if ends else "",
                duration_ms=round(len(pcm)/32, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="voice_demo/data/benchmark_capture/manifest.csv")
    parser.add_argument("--backends", nargs="+", choices=["webrtc", "silero"], default=["webrtc"])
    parser.add_argument("--output", default="voice_demo/data/vad_replay")
    args = parser.parse_args()
    entries = prepare_manifest(args.manifest)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for backend in args.backends:
        # Avoid carrying recurrent state or a learned noise floor across recordings.
        rows = []
        silero = TurnDetector(backend="silero") if backend == "silero" else None
        for row in entries:
            detector = silero or TurnDetector(backend=backend)
            if silero:
                detector.reset()
                detector.noise = detector.min_rms / 3
            rows.append(dict(audio_id=row["id"], **replay(detector, row["pcm"])))
        write_csv(out/(backend+".csv"), rows, rows[0].keys())
        print(json.dumps(dict(backend=backend, clips=len(rows),
                              no_segment=sum(r["segments"] == 0 for r in rows),
                              multiple_segments=sum(r["segments"] > 1 for r in rows),
                              cutoffs=sum(r["cutoffs"] for r in rows))))


if __name__ == "__main__":
    main()
