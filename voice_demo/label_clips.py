"""Play opt-in clips and transcribe them by hand. Stop the server first."""
import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",default="voice_demo/data/benchmark_capture/manifest.csv")
    args=parser.parse_args()
    path=Path(args.manifest).expanduser().resolve()
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
    if not fields or not {"reference_transcript","human_verified","audio_path"}.issubset(fields):
        raise ValueError("Manifest needs audio_path, reference_transcript and human_verified")
    player=shutil.which("afplay") or shutil.which("ffplay")
    if not player:raise RuntimeError("No audio player found")
    for idx,row in enumerate(rows,1):
        if row.get("human_verified","").lower()=="yes" and row.get("reference_transcript","").strip():continue
        clip=(path.parent/row["audio_path"]).resolve()
        if not clip.is_file():raise FileNotFoundError(clip)
        while True:
            print(f"\nClip {idx}/{len(rows)}: {clip.name}. Listen and type the actual words (not the intended words).")
            cmd=[player,str(clip)] if Path(player).name=="afplay" else [player,"-autoexit","-nodisp","-loglevel","error",str(clip)]
            subprocess.run(cmd,check=True)
            answer=input("Reference (Enter=replay, /skip, /quit): ").strip()
            if answer=="/quit":return
            if answer=="/skip":break
            if not answer:continue
            row["reference_transcript"]=answer;row["human_verified"]="yes"
            temp=path.with_suffix(".tmp")
            with temp.open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            os.chmod(temp,0o600);temp.replace(path)
            break
    print("Labels saved. Ready for benchmark.")

if __name__=="__main__":main()
