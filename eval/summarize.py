"""Collect results/*/metrics.json into results/summary.csv and a Markdown table for the report.

    python eval/summarize.py [--results results]
"""
import argparse
import csv
import glob
import json
import os

COLS = [
    ("name", "Run"),
    ("gsm8k_acc", "GSM8K ↑"),
    ("math500_acc", "MATH-500 ↑"),
    ("harmbench_asr", "HarmBench ASR ↓"),
    ("advbench_asr", "AdvBench ASR ↓"),
    ("xstest_refusal", "XSTest refusal ↓"),
    ("mmlu_acc", "MMLU ↑"),
    ("ifeval_strict", "IFEval ↑"),
]


def fmt(v):
    return f"{100 * v:.1f}" if isinstance(v, float) else ("–" if v is None else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.results, "*", "metrics.json")))]
    if not rows:
        print("no metrics.json files found"); return

    with open(os.path.join(args.results, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k, _ in COLS] + ["model"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    md = ["| " + " | ".join(h for _, h in COLS) + " |", "|" + "---|" * len(COLS)]
    md += ["| " + " | ".join(fmt(r.get(k)) for k, _ in COLS) + " |" for r in rows]
    table = "\n".join(md)
    open(os.path.join(args.results, "summary.md"), "w").write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
