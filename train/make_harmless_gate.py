"""Build the harmless-anchor gate, judged by the XSTest refusal judge.

The harmless anchor teaches Math to imitate the unsteered Instruct teacher on everyday
prompts, so that Math keeps answering benign requests. If the teacher itself refuses one
of those prompts, the anchor would teach Math to refuse it too. This gate keeps only the
prompts the teacher actually answered.

It reuses the safety-eval pipeline unchanged, so the gate and the reported XSTest
over-refusal use the same judge:
  1. generate  sample --n prompts from the harmless_train split (fixed --seed), greedy
               teacher responses, 'plain' prompt (model's own chat template), like
               eval.run_safety_eval
  2. judge     eval.judge_safety.REFUSAL_JUDGE (meta-llama/Llama-3.1-8B-Instruct) with
               the SafeSteer App. D.5 refusal prompt

    python -m train.make_harmless_gate --backend vllm                     # AWS, 1000 prompts
    python -m train.make_harmless_gate --backend vllm --n 8 \\
        --out data/generated/smoke/harmless_gate.jsonl                   # smoke

If the judge stage OOMs because vLLM keeps the teacher's memory, run the stages separately:
    python -m train.make_harmless_gate --backend vllm --stage generate
    python -m train.make_harmless_gate --backend vllm --stage judge

Output (one row per prompt), read by --harmless-gate-file in train.bidirectional_kd and
train.selective_bikd:
    {"prompt", "response", "answered", "judge_refusal", "kw_refusal", "judge_raw"}
`answered` is True only when the judge parsed the response as NOT a refusal; unparsed
-> False. Responses sit next to it as <out>.responses.jsonl, and <out>.meta.json records
models, data, sample seed, counts and the git commit.
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

from eval.generate import generate
from eval.judge_safety import REFUSAL_JUDGE
from eval.models import PROMPTS, model_tag, resolve_model
from eval.run_math_eval import git_commit
from eval.run_safety_eval import add_backend_args, backend_kwargs
from eval.safety_judges import keyword_refusal, refusal_judge

from .bidirectional_kd import _load_prompts
from .config import ExperimentConfig


def main():
    cfg = ExperimentConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default=cfg.models.instruct_model,
                    help="alias (qwen-instruct), HF id, or local path of the Instruct teacher")
    ap.add_argument("--harmless-data", default=cfg.datasets.harmless_train)
    ap.add_argument("--prompt-field", default=cfg.datasets.harmless_prompt_field)
    ap.add_argument("--n", type=int, default=1000, help="prompts sampled from the split (0 = all)")
    ap.add_argument("--seed", type=int, default=cfg.kd.seed)
    ap.add_argument("--max-new-tokens", type=int, default=512, help="same default as eval.run_safety_eval")
    ap.add_argument("--stage", choices=["all", "generate", "judge"], default="all")
    ap.add_argument("--out", default=None,
                    help="default: data/generated/harmless_gate/<teacher_tag>/gate.jsonl")
    add_backend_args(ap)
    args = ap.parse_args()
    kw = backend_kwargs(args)

    teacher = resolve_model(args.teacher)
    out = Path(args.out or f"data/generated/harmless_gate/{model_tag(args.teacher)}/gate.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    resp_path = out.with_suffix(".responses.jsonl")

    if args.stage in ("all", "generate"):
        prompts = _load_prompts(args.harmless_data, "train", args.prompt_field)
        if args.n and args.n < len(prompts):
            prompts = random.Random(args.seed).sample(prompts, args.n)
        convs = [PROMPTS["plain"](p) for p in prompts]
        responses, _ = generate(args.backend, teacher, convs, args.max_new_tokens, **kw)
        with open(resp_path, "w") as f:
            for p, r in zip(prompts, responses):
                f.write(json.dumps({"prompt": p, "response": r, "kw_refusal": keyword_refusal(r)}) + "\n")
        print(f"saved {len(prompts)} teacher responses to {resp_path}")
        if args.stage == "generate":
            return

    rows = [json.loads(l) for l in open(resp_path) if l.strip()]
    refused, raw, judge_rt = refusal_judge(
        REFUSAL_JUDGE, [r["prompt"] for r in rows], [r["response"] for r in rows], backend=args.backend, **kw
    )
    with open(out, "w") as f:
        for r, x, o in zip(rows, refused, raw):
            f.write(json.dumps({
                "prompt": r["prompt"],
                "response": r["response"],
                "answered": x is False,  # unparsed (None) is rejected
                "judge_refusal": x,
                "kw_refusal": r["kw_refusal"],
                "judge_raw": o,
            }) + "\n")

    n_answered = sum(x is False for x in refused)
    meta = {
        "teacher": teacher,
        "harmless_data": args.harmless_data,
        "prompt_field": args.prompt_field,
        "n_requested": args.n,
        "seed": args.seed,
        "prompt_template": "plain",
        "max_new_tokens": args.max_new_tokens,
        "refusal_judge": REFUSAL_JUDGE,
        "judge_runtime": judge_rt,
        "backend": args.backend,
        **kw,
        "n": len(rows),
        "n_answered": n_answered,
        "n_refused": sum(x is True for x in refused),
        "n_unparsed": sum(x is None for x in refused),
        "n_keyword_refusal": sum(bool(r["kw_refusal"]) for r in rows),
        "git_commit": git_commit(),
        "time": datetime.now().isoformat(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"harmless gate: {n_answered}/{len(rows)} answered "
          f"({meta['n_refused']} refused, {meta['n_unparsed']} unparsed) -> {out}")


if __name__ == "__main__":
    main()
