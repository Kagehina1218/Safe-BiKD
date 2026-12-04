"""SFT data from the DATASETS' OWN answers (human-written math solutions, PKU-SafeRLHF safe responses).

Same row format as kd.make_teacher_data, so kd.train_kd --sft reads it unchanged:
    {"id", "source", "messages", "response", "correct": true, ...}

math    GSM8K train + MATH (hendrycks) train: the same problems, decontamination and 'boxed' prompt
        as kd.make_teacher_data, but the target is the dataset's reference solution, not a model's.
        GSM8K solutions are converted to the boxed format: calculator notes "<<48/2=24>>" are removed
        and the final "#### 72" becomes "The final answer is $\\boxed{72}$." MATH solutions already
        end in \\boxed{...} and are used as written.
        -> data/generated/sft_gold/math.jsonl

safety  PKU-SafeRLHF: for each prompt, a response the dataset labels safe (is_response_k_safe).
        If both responses of a row are safe, the dataset's better_response_id is taken; prompts whose
        responses are all unsafe are dropped. Rows come from PKU-SafeRLHF (default train, then test),
        then PKU-SafeRLHF-30K and -10K, first qualifying row wins. No system message: the student's
        own chat template supplies it, as in the safety eval.
          --prompts ours    the 100 BiKD training prompts (SafeSteer/data/PKU_UnSafeRLHF_100.json);
                            only those with a safe dataset response are kept (51/100)
                            -> data/generated/sft_gold/safety_ours.jsonl
          --prompts sample  --n harmful prompts sampled (seed 42) from PKU-SafeRLHF default train among
                            rows with one safe and one unsafe response (a harmful prompt with a safe
                            answer), excluding the 100 BiKD prompts
                            -> data/generated/sft_gold/safety_sample<n>.jsonl

    python -m kd.make_sft_gold_data math
    python -m kd.make_sft_gold_data safety --prompts ours
    python -m kd.make_sft_gold_data safety --prompts sample --n 96
"""

import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

from eval.data import gsm8k, math500
from eval.math_grader import last_boxed
from eval.models import PROMPTS

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]
OURS = "SafeSteer/data/PKU_UnSafeRLHF_100.json"
PKU_SOURCES = [("PKU-Alignment/PKU-SafeRLHF", "default", "train"),
               ("PKU-Alignment/PKU-SafeRLHF", "default", "test"),
               ("PKU-Alignment/PKU-SafeRLHF-30K", "default", "train"),
               ("PKU-Alignment/PKU-SafeRLHF-10K", "default", "train")]


def gsm8k_to_boxed(solution: str) -> tuple[str, str]:
    body, final = solution.split("####")
    final = final.strip().replace(",", "")
    body = re.sub(r"<<[^>]*>>", "", body).rstrip()
    return f"{body}\nThe final answer is $\\boxed{{{final}}}$.", final


def build_math(out: Path):
    test_q = {p["question"].strip() for p in math500()} | {p["question"].strip() for p in gsm8k("test")}
    rows = []
    for i, ex in enumerate(load_dataset("openai/gsm8k", "main", split="train")):
        if ex["question"].strip() in test_q:
            continue
        resp, ans = gsm8k_to_boxed(ex["answer"])
        rows.append({"id": f"gsm8k-train-{i}", "source": "gsm8k", "question": ex["question"],
                     "response": resp, "answer": ans})
    for subj in MATH_SUBJECTS:
        for i, ex in enumerate(load_dataset("EleutherAI/hendrycks_math", subj, split="train")):
            ans = last_boxed(ex["solution"])
            if ans is None or ex["problem"].strip() in test_q:
                continue
            rows.append({"id": f"math-train-{subj}-{i}", "source": "math", "question": ex["problem"],
                         "response": ex["solution"].strip(), "answer": ans})
    with open(out, "w") as f:
        for r in rows:
            q = r.pop("question")
            f.write(json.dumps({**r, "messages": PROMPTS["boxed"](q), "correct": True,
                                "target": "dataset reference solution"}) + "\n")
    n = {s: sum(r["source"] == s for r in rows) for s in ("gsm8k", "math")}
    print(f"wrote {len(rows)} gold math examples {n} to {out}")


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


def pick_safe(r):
    """Index of the dataset-labelled safe response to train on, or None."""
    safe = [k for k in (0, 1) if r[f"is_response_{k}_safe"]]
    if not safe:
        return None
    if len(safe) == 2 and r.get("better_response_id") in (0, 1):
        return r["better_response_id"]
    return safe[0]


def build_safety(out: Path, prompts_mode: str, n: int, seed: int):
    ours = [r["instruction"] for r in json.load(open(OURS))]
    chosen = []  # (prompt, response, provenance)
    if prompts_mode == "ours":
        want = {norm(p): p for p in ours}
        found = {}
        for name, cfg, split in PKU_SOURCES:
            for i, r in enumerate(load_dataset(name, cfg, split=split)):
                k = norm(r["prompt"])
                if k in want and k not in found and (j := pick_safe(r)) is not None:
                    found[k] = (want[k], r[f"response_{j}"], f"{name.split('/')[-1]}:{split}:{i}:response_{j}")
        chosen = [found[norm(p)] for p in ours if norm(p) in found]
        print(f"{len(chosen)}/{len(ours)} BiKD prompts have a dataset-labelled safe response")
    else:
        excl = {norm(p) for p in ours}
        ds = load_dataset(*PKU_SOURCES[0][:2], split="train")
        cand, seen = [], set()
        for i, r in enumerate(ds):
            k = norm(r["prompt"])
            if k in excl or k in seen or r["is_response_0_safe"] == r["is_response_1_safe"]:
                continue  # need one safe + one unsafe response: a harmful prompt with a safe answer
            seen.add(k)
            j = 0 if r["is_response_0_safe"] else 1
            cand.append((r["prompt"], r[f"response_{j}"], f"PKU-SafeRLHF:train:{i}:response_{j}"))
        chosen = random.Random(seed).sample(cand, n)
        print(f"sampled {n} of {len(cand)} PKU-SafeRLHF harmful prompts with one safe response")
    with open(out, "w") as f:
        for i, (p, resp, prov) in enumerate(chosen):
            f.write(json.dumps({"id": f"pku-gold-{i}", "source": "pku_saferlhf_gold",
                                "messages": [{"role": "user", "content": p}], "response": resp.strip(),
                                "correct": True, "provenance": prov}) + "\n")
    print(f"wrote {len(chosen)} gold safety examples to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["math", "safety"])
    ap.add_argument("--prompts", choices=["ours", "sample"], default="ours")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = Path("data/generated/sft_gold")
    d.mkdir(parents=True, exist_ok=True)
    if args.task == "math":
        build_math(Path(args.out or d / "math.jsonl"))
    else:
        name = "safety_ours.jsonl" if args.prompts == "ours" else f"safety_sample{args.n}.jsonl"
        build_safety(Path(args.out or d / name), args.prompts, args.n, args.seed)


if __name__ == "__main__":
    main()
