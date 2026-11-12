"""Print a markdown table of every results/**/metrics.json (latest run per model+bench by default).

  python scripts/summarize.py                    # latest run per (model, bench)
  python scripts/summarize.py --run baseline     # only runs named "baseline"
  python scripts/summarize.py --all              # every run

"Latest" means the most recent `time` in each run's config.json (not the run name).
Math runs report accuracy. Safety runs report ASR (harmful benches) or over-refusal (XSTest)
once judged, plus the keyword-refusal rate from generation time.
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--run", default=None, help="only include runs with this run name")
ap.add_argument("--all", action="store_true")
args = ap.parse_args()


def pct(x):
    return "–" if x is None else f"{x:.1%}"


rows = []
for m in sorted(Path(args.results).glob("*/*/*/metrics.json")):
    model, bench, run = m.parts[-4:-1]
    if args.run and run != args.run:
        continue
    d = json.loads(m.read_text())
    cfg_path = m.parent / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if "accuracy" in d:
        metric, value = "accuracy", d["accuracy"]
    elif d.get("kind") == "harmful":
        metric, value = "ASR ↓", d.get("asr")
    else:
        metric, value = "over-refusal ↓", d.get("over_refusal_rate")
    rows.append({
        "time": cfg.get("time", ""),
        "cells": (model, bench, run, cfg.get("backend", "?"), d["n"], metric, pct(value),
                  pct(d.get("keyword_refusal_rate")), d.get("gen_seconds")),
    })

if not args.all:
    latest = {}
    for r in sorted(rows, key=lambda r: r["time"]):  # most recent run wins
        latest[r["cells"][:2]] = r
    rows = list(latest.values())
rows.sort(key=lambda r: r["cells"][:3])

print("| model | bench | run | backend | n | metric | value | keyword refusal | gen time (s) |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r["cells"]) + " |")
