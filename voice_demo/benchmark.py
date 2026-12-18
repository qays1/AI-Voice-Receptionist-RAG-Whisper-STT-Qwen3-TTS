"""Compare ASR engines on identical, human-verified clips; no LLM/TTS calls."""
import argparse
import csv
import gc
import hashlib
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path
import numpy as np
from .stt import STTEngine, MLX_TURBO

def normalize(text):
    text=unicodedata.normalize("NFKC", str(text)).lower()
    text=re.sub(r"[\u064b-\u065f\u0670\u0640]", "",text)
    text=re.sub(r"[أإآٱ]","ا",text).replace("ى","ي")
    text=text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹","01234567890123456789"))
    text="".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())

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

def run_model(spec,entries,device):
    backend,sep,model=spec.partition(":")
    if not sep:raise ValueError("Model syntax: whisper:medium or mlx:repo")
    engine=STTEngine(backend,model,device)
    load_t=time.perf_counter();engine.load();engine.warmup()
    warmup_s=time.perf_counter()-load_t
    details=[]
    for row in entries:
        t=time.perf_counter()
        try:
            tr=engine.transcribe(row["pcm"])
            elapsed=time.perf_counter()-t
            we,wn,ce,cn=errors(row["reference"],tr.text)
            rwe,rwn,rce,rcn=errors(row["reference"],tr.text,False)
            details.append(dict(model=spec,audio_id=row["id"],reference=row["reference"],prediction=tr.text,
                duration_s=row["duration_s"],inference_ms=round(elapsed*1000,2),rtf=round(elapsed/row["duration_s"],4),
                word_errors=we,words=wn,char_errors=ce,chars=cn,raw_word_errors=rwe,raw_words=rwn,
                raw_char_errors=rce,raw_chars=rcn,error=""))
        except Exception as exc:
            details.append(dict(model=spec,audio_id=row["id"],reference=row["reference"],duration_s=row["duration_s"],error=type(exc).__name__+": "+str(exc)[:180]))
        print(f"{spec}: {len(details)}/{len(entries)}",flush=True)
    good=[r for r in details if not r["error"]]
    summ=dict(model=spec,clips=len(entries),successful=len(good),failed=len(entries)-len(good),warmup_s=round(warmup_s,2))
    # Report incomplete results as such; do not rank models by a subset.
    if good and len(good)==len(entries):
        summ.update(wer_pct=round(100*sum(r["word_errors"] for r in good)/sum(r["words"] for r in good),2),
                    cer_pct=round(100*sum(r["char_errors"] for r in good)/sum(r["chars"] for r in good),2),
                    raw_wer_pct=round(100*sum(r["raw_word_errors"] for r in good)/sum(r["raw_words"] for r in good),2),
                    raw_cer_pct=round(100*sum(r["raw_char_errors"] for r in good)/sum(r["raw_chars"] for r in good),2),
                    p50_ms=round(float(np.percentile([r["inference_ms"] for r in good],50)),2),
                    p95_ms=round(float(np.percentile([r["inference_ms"] for r in good],95)),2),
                    rtf=round(sum(r["inference_ms"] for r in good)/1000/sum(r["duration_s"] for r in good),4))
    del engine;gc.collect()
    if backend=="mlx":
        # Release package-global cache between models if the installed package exposes it.
        try:
            from mlx_whisper.transcribe import ModelHolder
            ModelHolder.model=None;ModelHolder.model_path=None
        except (ImportError,AttributeError):pass
    return summ,details

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--models",nargs="+",default=["whisper:medium",f"mlx:{MLX_TURBO}"])
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--limit",type=int)
    ap.add_argument("--output",default="voice_demo/data/benchmark_results")
    args=ap.parse_args()
    if args.limit is not None and args.limit<1:ap.error("--limit must be positive")
    entries=prepare_manifest(args.manifest,args.limit)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    sums=[];rows=[]
    for model in args.models:
        try:
            summary,details=run_model(model,entries,args.device)
            sums.append(summary);rows.extend(details)
        except Exception as e:
            sums.append(dict(model=model,clips=len(entries),successful=0,failed=len(entries),error=f"{type(e).__name__}: {str(e)[:180]}"))
        # Save after every model; subsequent model failures do not erase completed work.
        write_csv(out/"summary.csv",sums,["model","clips","successful","failed","wer_pct","cer_pct","raw_wer_pct","raw_cer_pct","p50_ms","p95_ms","rtf","warmup_s","error"])
        write_csv(out/"per_clip.csv",rows,["model","audio_id","reference","prediction","duration_s","inference_ms","rtf","word_errors","words","char_errors","chars","raw_word_errors","raw_words","raw_char_errors","raw_chars","error"])
        print(json.dumps(sums[-1],ensure_ascii=False),flush=True)
    print("Results:",out.resolve())

if __name__=="__main__":main()
