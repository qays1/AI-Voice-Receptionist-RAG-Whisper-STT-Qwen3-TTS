"""Opt-in scoring of the actual reservation state after each live turn."""
import argparse
import csv
import json
import os
from pathlib import Path

from .dialogue import SLOTS
from .jo_numbers import normalize

FIELDS = (*SLOTS, "status")
COLUMNS = ["audio_id", "model", "vad", "endpoint", "guard"]
COLUMNS += ["actual_"+field for field in FIELDS] + ["expected_"+field for field in FIELDS]
COLUMNS.append("human_verified")


def record(clip, profile, model, vad, endpoint, guard="", root=None):
    root = Path(root or Path(__file__).resolve().parent / "data" / "benchmark_capture")
    root.mkdir(exist_ok=True, parents=True)
    path = root / "slots.csv"
    slots = profile["draft"] or profile["booking"] or {}
    status = ("awaiting" if profile["awaiting"] else "draft" if profile["draft"]
              else "confirmed" if profile["booking"] else "empty")
    row = dict(audio_id=clip, model=model, vad=vad, endpoint=endpoint, guard=guard,
               actual_status=status, human_verified="no")
    row.update({"actual_"+field: slots.get(field, "") for field in SLOTS})
    with path.open("a", encoding="utf-8", newline="") as f:
        os.chmod(path, 0o600)
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)


def evaluate(path):
    """Blanks are unlabelled. A single '-' marks an explicitly empty slot."""
    groups = {}
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["human_verified"].strip().lower() != "yes":
                continue
            if not row["audio_id"] or row["audio_id"] in seen:
                raise ValueError("Missing or duplicate audio_id")
            seen.add(row["audio_id"])
            key = (row["model"], row["vad"])
            stats = groups.setdefault(key, {k: [] for k in (*FIELDS, "all_fields")})
            checks = []
            for field in FIELDS:
                expected = row["expected_"+field].strip()
                if not expected:
                    continue
                actual = row["actual_"+field].strip()
                if expected == "-":
                    match = not actual
                elif field == "name":
                    match = bool(normalize(expected)) and normalize(actual) == normalize(expected)
                else:
                    match = actual == expected
                stats[field].append(match)
                checks.append(match)
            if not checks:
                raise ValueError("No expected fields for "+row["audio_id"])
            if len(checks) == len(FIELDS):
                stats["all_fields"].append(all(checks))
    if not groups:
        raise ValueError("Fill expected_* columns and mark those rows human_verified=yes")
    return [dict(model=k[0], vad=k[1], field=field, correct=sum(items), labeled=len(items),
                 accuracy_pct=round(100*sum(items)/len(items), 2))
            for k, stats in groups.items() for field, items in stats.items() if items]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="voice_demo/data/benchmark_capture/slots.csv")
    for item in evaluate(parser.parse_args().csv):
        print(json.dumps(item, ensure_ascii=False))
