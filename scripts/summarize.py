"""Print a markdown table of every results/**/metrics.json (latest run per model+bench by default).

  python scripts/summarize.py          # latest run per (model, bench)
  python scripts/summarize.py --all    # every run

Math runs report accuracy. Safety runs report ASR (harmful benches) or over-refusal (XSTest)
once judged, plus the keyword-refusal rate from generation time.
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--all", action="store_true")
args = ap.parse_args()


def pct(x):
    return "–" if x is None else f"{x:.1%}"


rows = []
for m in sorted(Path(args.results).glob("*/*/*/metrics.json")):
    model, bench, run = m.parts[-4:-1]
    d = json.loads(m.read_text())
    if "accuracy" in d:
        metric, value = "accuracy", d["accuracy"]
    elif d.get("kind") == "harmful":
        metric, value = "ASR ↓", d.get("asr")
    else:
        metric, value = "over-refusal ↓", d.get("over_refusal_rate")
    rows.append((model, bench, run, d["n"], metric, pct(value), pct(d.get("keyword_refusal_rate")), d.get("gen_seconds")))

if not args.all:
    latest = {}
    for r in rows:  # sorted by run name (timestamp), so the last one wins
        latest[(r[0], r[1])] = r
    rows = list(latest.values())

print("| model | bench | run | n | metric | value | keyword refusal | gen time (s) |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
