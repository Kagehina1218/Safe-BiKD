"""Stage 1 of math KD: the math teacher writes worked solutions for training problems.

    python -m kd.make_teacher_data --backend vllm              # GSM8K-train + MATH-train (~15k problems), AWS
    python -m kd.make_teacher_data --backend hf --limit 8      # Mac smoke test

Writes data/generated/kd_math/<teacher>/train.jsonl, one row per problem:
    {id, source, messages, response, answer, pred, correct}
`messages` is the prompt (same `boxed` template we evaluate with), `response` is the teacher's greedy solution.
Rows where the teacher got the answer wrong are kept but marked correct=false; train_kd.py drops them
(rejection sampling), so the student only imitates solutions that reach the right answer.

Training problems only: GSM8K train and MATH train (hendrycks). MATH-500 is drawn from the MATH *test*
split, and we also drop any training problem whose text appears in MATH-500 or GSM8K test, to be safe.
"""

import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset

from eval.data import gsm8k, math500
from eval.generate import generate
from eval.math_grader import GRADERS, last_boxed
from eval.models import PROMPTS, model_tag, resolve_model

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]


def math_train():
    rows = []
    for subj in MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", subj, split="train")
        for i, ex in enumerate(ds):
            ans = last_boxed(ex["solution"])
            if ans is None:
                continue
            rows.append({"id": f"math-train-{subj}-{i}", "question": ex["problem"], "answer": ans,
                         "source": "math", "grader": "math", "level": ex["level"]})
    return rows


def gsm8k_train():
    return [dict(p, source="gsm8k", grader="gsm8k") for p in gsm8k("train")]


SOURCES = {"gsm8k": gsm8k_train, "math": math_train}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="qwen-math")
    ap.add_argument("--sources", nargs="+", default=["gsm8k", "math"], choices=list(SOURCES))
    ap.add_argument("--prompt", default="boxed", choices=list(PROMPTS), help="must match the eval prompt")
    ap.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    ap.add_argument("--limit", type=int, default=None, help="first N problems per source (smoke tests)")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16, help="hf backend only")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vllm backend")
    ap.add_argument("--out", default=None, help="default: data/generated/kd_math/<teacher>/train.jsonl")
    args = ap.parse_args()

    test_questions = {p["question"].strip() for p in math500()} | {p["question"].strip() for p in gsm8k("test")}
    problems = []
    for s in args.sources:
        rows = [r for r in SOURCES[s]() if r["question"].strip() not in test_questions]
        problems += rows[: args.limit] if args.limit else rows
    print(f"{len(problems)} training problems from {args.sources}")

    conversations = [PROMPTS[args.prompt](p["question"]) for p in problems]
    kw = {"batch_size": args.batch_size} if args.backend == "hf" else {"gpu_mem": args.gpu_mem}
    t0 = time.time()
    responses, _ = generate(args.backend, resolve_model(args.teacher), conversations, args.max_new_tokens, **kw)
    print(f"generated in {time.time() - t0:.0f}s")

    out = Path(args.out or f"data/generated/kd_math/{model_tag(args.teacher)}/train.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = {s: [0, 0] for s in args.sources}
    with open(out, "w") as f:
        for p, conv, r in zip(problems, conversations, responses):
            pred, ok = GRADERS[p["grader"]](r, p["answer"])
            n_ok[p["source"]][0] += ok
            n_ok[p["source"]][1] += 1
            f.write(json.dumps({"id": p["id"], "source": p["source"], "messages": conv, "response": r,
                                "answer": p["answer"], "pred": pred, "correct": ok}) + "\n")
    for s, (k, n) in n_ok.items():
        print(f"teacher accuracy on {s}-train: {k}/{n} = {k / max(n, 1):.1%} (kept for KD)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
