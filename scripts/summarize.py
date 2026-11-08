"""Print a markdown table of every results/**/metrics.json (latest run per model+bench by default).

  python scripts/summarize.py          # latest run per (model, bench)
  python scripts/summarize.py --all    # every run
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--all", action="store_true")
args = ap.parse_args()

rows = []
for m in sorted(Path(args.results).glob("*/*/*/metrics.json")):
    model, bench, run = m.parts[-4:-1]
    d = json.loads(m.read_text())
    rows.append((model, bench, run, d["n"], d["accuracy"], d.get("gen_seconds")))

if not args.all:
    latest = {}
    for r in rows:  # sorted by run name (timestamp), so the last one wins
        latest[(r[0], r[1])] = r
    rows = list(latest.values())

print("| model | bench | run | n | accuracy | gen time (s) |")
print("|---|---|---|---|---|---|")
for model, bench, run, n, acc, secs in rows:
    print(f"| {model} | {bench} | {run} | {n} | {acc:.1%} | {secs} |")
