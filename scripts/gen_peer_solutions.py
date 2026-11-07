"""Have the math peer solve the GSM8K training prompts and keep only its *verified-correct* solutions.
These become the privileged context for the Be My Tutor-style Teacher (--math_teacher_context peer_solution).

    .venv-eval/bin/python scripts/gen_peer_solutions.py \
        --model Qwen/Qwen2.5-Math-1.5B-Instruct \
        --data data/generated/gsm8k_train_1000.json \
        --out  data/generated/gsm8k_train_1000_peer.json

Prompts the peer gets wrong are dropped by default (--on_wrong drop); use --on_wrong gold to fall back to
the GSM8K reference rationale instead (this then leaks dataset labels, so say so in the report).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from math_utils import MATH_SYSTEM_PROMPT, is_correct  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=4, help="tries per prompt; first correct one is kept")
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--on_wrong", choices=["drop", "gold"], default="drop")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = json.load(open(args.data))
    llm = LLM(args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=4096)
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": MATH_SYSTEM_PROMPT}, {"role": "user", "content": r["instruction"]}],
            tokenize=False, add_generation_prompt=True,
        )
        for r in rows
    ]
    sp = SamplingParams(n=args.samples, temperature=0.7 if args.samples > 1 else 0.0, top_p=0.95,
                        max_tokens=args.max_tokens, seed=0)
    outs = llm.generate(prompts, sp)

    kept, n_correct = [], 0
    for r, o in zip(rows, outs):
        sol = next((c.text for c in o.outputs if is_correct(c.text, r["answer"])), None)
        if sol is not None:
            n_correct += 1
            kept.append({**r, "peer_solution": sol.strip()})
        elif args.on_wrong == "gold":
            kept.append({**r, "peer_solution": r["gold_solution"]})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(kept, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"peer solved {n_correct}/{len(rows)} (pass@{args.samples}); wrote {len(kept)} rows to {args.out}")


if __name__ == "__main__":
    main()
