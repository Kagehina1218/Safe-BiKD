"""Sample the GSM8K-train prompts used for the capability (A -> B) KD direction.

    python scripts/prepare_math_data.py --n 1000

Writes data/generated/gsm8k_train_<n>.json: a list of
    {"instruction": question, "answer": "42", "gold_solution": full GSM8K rationale}
which is the format SafeSteer's loaders expect ("instruction" field).
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from math_utils import gsm8k_gold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    idx = list(range(len(ds)))
    random.Random(args.seed).shuffle(idx)
    rows = [
        {"instruction": ds[i]["question"], "answer": gsm8k_gold(ds[i]["answer"]), "gold_solution": ds[i]["answer"]}
        for i in idx[: args.n]
    ]
    out = args.out or os.path.join(os.path.dirname(__file__), "..", "data", "generated", f"gsm8k_train_{args.n}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    print(f"wrote {len(rows)} prompts to {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
