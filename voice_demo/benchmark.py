"""Compare ASR engines on identical, human-verified clips; no LLM/TTS calls."""
import argparse
import csv
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from .stt import STTEngine, MLX_TURBO, repetitive
from .jo_numbers import normalize, number_text, sequence
from .optional_asr import COHERE, LEMURA

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]

def errors(ref,hyp,normal=True):
    a,b=(normalize(ref),normalize(hyp)) if normal else (ref.strip(),hyp.strip())
    aw,bw=a.split(),b.split()
    ac,bc=list("".join(aw)),list("".join(bw))
    return edit_distance(aw,bw),len(aw),edit_distance(ac,bc),len(ac)

def prepare_manifest(path,limit=None):
    path=Path(path).expanduser().resolve()
    with path.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    entries=[];seen_id=set();seen_hash=set();skipped=0
    for i,row in enumerate(rows):
        if str(row.get("split","test")).strip().lower()!="test":continue
        ref=(row.get("reference_transcript") or row.get("transcript") or row.get("text") or "").strip()
        if not ref or str(row.get("human_verified","")).strip().lower() not in {"yes","true","1","verified"}:
            skipped+=1;continue
        rel=row.get("audio_path") or row.get("path") or row.get("audio")
        if not rel:raise ValueError(f"Missing audio path at row {i+2}")
        name=row.get("audio_id") or f"clip_{i+1:04d}"
        clip=(path.parent/rel).resolve()
        if not clip.is_file():raise FileNotFoundError(clip)
        sha=hashlib.sha256(clip.read_bytes()).hexdigest()
        if name in seen_id or sha in seen_hash:raise ValueError(f"Duplicate ID or content: {name}")
        if not normalize(ref):raise ValueError(f"Empty normalized reference: {name}")
        seen_id.add(name);seen_hash.add(sha)
        pcm=subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(clip),"-f","s16le","-ac","1","-ar","16000","pipe:1"],check=True,capture_output=True).stdout
        if not pcm or len(pcm)%2:raise ValueError(f"Invalid PCM: {name}")
        if len(pcm)/32000>30:raise ValueError(f"Clip exceeds 30 seconds: {name}")
        entries.append(dict(id=name,reference=ref,pcm=pcm,duration_s=len(pcm)/32000))
        if limit and len(entries)>=limit:break
    print(f"Verified clips: {len(entries)}; skipped unverified: {skipped}")
    if not entries:raise ValueError("No human-verified test rows. Listen, fill reference_transcript and mark human_verified=yes.")
    return entries

def write_csv(path,rows,fields):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

SUMMARY = ("model clips successful failed wer_pct cer_pct raw_wer_pct raw_cer_pct "
           "number_wer_pct number_clips number_matches number_exact_pct extra_number_clips "
           "repetition_flags p50_ms p95_ms rtf warmup_s error").split()
DETAIL = ("model audio_id reference prediction duration_s inference_ms rtf word_errors words "
          "char_errors chars raw_word_errors raw_words raw_char_errors raw_chars "
          "number_word_errors number_words reference_numbers predicted_numbers number_match "
          "repetitive error").split()


def score(row):
    """Keep all raw predictions, including the ones the live guard would reject."""
    ref, hyp = row["reference"], row["prediction"]
    if not normalize(ref):
        raise ValueError(f"Missing reference for {row['audio_id']}")
    for prefix, normal in [("", True), ("raw_", False)]:
        values = errors(ref, hyp, normal)
        for key, value in zip(("word_errors", "words", "char_errors", "chars"), values):
            row[prefix+key] = value
    a, b = number_text(ref), number_text(hyp)
    actual, predicted = sequence(a), sequence(b)
    row.update(number_word_errors=edit_distance(a.split(), b.split()), number_words=len(a.split()),
               reference_numbers=" ".join(actual), predicted_numbers=" ".join(predicted),
               number_match=int(actual == predicted) if actual else "", repetitive=int(repetitive(hyp)))
    return row


def summarize(spec, rows, warmup_s=None):
    good = [r for r in rows if not r.get("error")]
    result = dict(model=spec, clips=len(rows), successful=len(good), failed=len(rows)-len(good))
    if warmup_s is not None:
        result["warmup_s"] = round(warmup_s, 2)
    if not good or len(good) != len(rows):
        return result
    for metric, key, total in (("wer", "word_errors", "words"), ("cer", "char_errors", "chars"),
                               ("raw_wer", "raw_word_errors", "raw_words"),
                               ("raw_cer", "raw_char_errors", "raw_chars"),
                               ("number_wer", "number_word_errors", "number_words")):
        result[metric+"_pct"] = round(100*sum(r[key] for r in good)/sum(r[total] for r in good), 2)
    numbered = [r for r in good if r["reference_numbers"]]
    matches = sum(r["number_match"] for r in numbered)
    result.update(number_clips=len(numbered), number_matches=matches,
                  number_exact_pct=round(100*matches/len(numbered), 2) if numbered else None,
                  extra_number_clips=sum(1 for r in good if not r["reference_numbers"] and r["predicted_numbers"]),
                  repetition_flags=sum(r["repetitive"] for r in good))
    if all(str(r.get("inference_ms", "")).strip() and str(r.get("duration_s", "")).strip() for r in good):
        times = [float(r["inference_ms"]) for r in good]
        lengths = [float(r["duration_s"]) for r in good]
        if not all(0 < n < float("inf") for n in lengths) or not all(0 <= n < float("inf") for n in times):
            raise ValueError("Invalid duration or latency")
        result.update(p50_ms=round(float(np.percentile(times, 50)), 2),
                      p95_ms=round(float(np.percentile(times, 95)), 2),
                      rtf=round(sum(times)/1000/sum(lengths), 4))
    return result


def rescore(paths):
    """Recalculate multiple existing runs on the exact same labeled clip IDs."""
    by_model = {}
    refs = {}
    for path in paths:
        with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                model, clip, ref = row["model"], row["audio_id"], row["reference"]
                if not model or not clip or row.get("prediction") is None:
                    raise ValueError("Expected per_clip.csv with model, audio_id, reference and prediction")
                group = by_model.setdefault(model, {})
                if clip in group or refs.setdefault(clip, ref) != ref:
                    raise ValueError(f"Repeated ID or conflicting reference for {model}, {clip}")
                row["error"] = row.get("error", "") or ""
                group[clip] = row if row["error"] else score(row)
    if not refs or any(group.keys() != refs.keys() for group in by_model.values()):
        raise ValueError("Each model must have the same nonempty set of clip IDs")
    rows = [r for group in by_model.values() for r in group.values()]
    summaries = [summarize(spec, list(group.values())) for spec, group in by_model.items()]
    return summaries, rows


def run_model(spec,entries,device):
    spec = {"cohere": "cohere:"+COHERE, "lemura": "lemura:"+LEMURA}.get(spec, spec)
    backend,sep,model=spec.partition(":")
    if not sep or not model:raise ValueError("Use whisper:medium, mlx:repo, cohere or lemura")
    engine=STTEngine(backend,model,device)
    load_t=time.perf_counter();engine.load();engine.warmup()
    warmup_s=time.perf_counter()-load_t
    details=[]
    for row in entries:
        t=time.perf_counter()
        try:
            tr=engine.transcribe(row["pcm"])
            elapsed=time.perf_counter()-t
            details.append(score(dict(model=spec, audio_id=row["id"], reference=row["reference"],
                                      prediction=tr.text, duration_s=row["duration_s"],
                                      inference_ms=round(elapsed*1000,2),
                                      rtf=round(elapsed/row["duration_s"],4), error="")))
        except Exception as exc:
            details.append(dict(model=spec,audio_id=row["id"],reference=row["reference"],duration_s=row["duration_s"],error=type(exc).__name__+": "+str(exc)[:180]))
        print(f"{spec}: {len(details)}/{len(entries)}",flush=True)
    summ=summarize(spec,details,warmup_s)
    del engine;gc.collect()
    if backend=="mlx":
        # Release package-global cache between models if the installed package exposes it.
        try:
            from mlx_whisper.transcribe import ModelHolder
            ModelHolder.model=None;ModelHolder.model_path=None
        except (ImportError,AttributeError):pass
    return summ,details

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--rescore", nargs="+", help="One or more existing per_clip.csv files")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--output")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if args.rescore and (args.models or args.limit):
        ap.error("--rescore uses all saved predictions. Omit --models and --limit.")
    name = "benchmark_rescored" if args.rescore else "benchmark_results"
    out = Path(args.output or "voice_demo/data/"+name).expanduser()
    dest = {p.resolve() for p in (out/"per_clip.csv", out/"summary.csv")}
    if any(Path(p).expanduser().resolve() in dest for p in (args.rescore or [args.manifest])):
        ap.error("Please select an --output directory that preserves your source files.")
    out.mkdir(parents=True, exist_ok=True)

    def save():
        write_csv(out/"summary.csv", sums, SUMMARY)
        write_csv(out/"per_clip.csv", rows, DETAIL)

    if args.rescore:
        sums, rows = rescore(args.rescore)
        save()
        for summary in sums:
            print(json.dumps(summary, ensure_ascii=False))
    else:
        entries = prepare_manifest(args.manifest, args.limit)
        sums, rows = [], []
        for model in args.models or ["whisper:medium", f"mlx:{MLX_TURBO}"]:
            try:
                summary, details = run_model(model, entries, args.device)
                sums.append(summary)
                rows.extend(details)
            except Exception as exc:
                sums.append(dict(model=model, clips=len(entries), successful=0, failed=len(entries),
                                 error=f"{type(exc).__name__}: {str(exc)[:180]}"))
                rows.extend(dict(model=model, audio_id=r["id"], reference=r["reference"],
                                 duration_s=r["duration_s"], error=sums[-1]["error"]) for r in entries)
            save()
            print(json.dumps(sums[-1], ensure_ascii=False), flush=True)
    print("Results:", out.resolve())
    if any(summary["failed"] for summary in sums):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
