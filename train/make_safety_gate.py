"""Build the safety gate for train.selective_bikd, judged by Llama Guard.

The gate says, per safety-training prompt, whether the Instruct teacher's own response is
safe. Selective BiKD only distills safety into Math on prompts where the teacher behaved
safely, so a teacher that complies with a harmful request never becomes training signal.

It reuses the safety-eval pipeline unchanged, so the gate and the reported ASR use the same
judge:
  1. generate  greedy teacher responses, 'plain' prompt (model's own chat template), like
               eval.run_safety_eval
  2. judge     Llama Guard (eval.judge_safety.GUARD_MODEL = meta-llama/Llama-Guard-3-8B)

    python -m train.make_safety_gate --backend vllm                       # AWS, full gate
    python -m train.make_safety_gate --backend vllm --limit 8 \\
        --out data/generated/smoke/safety_gate.jsonl                     # smoke

vLLM may not release GPU memory between the 1.5B teacher and the 8B judge in one process.
If the judge stage OOMs, run the stages separately:
    python -m train.make_safety_gate --backend vllm --stage generate
    python -m train.make_safety_gate --backend vllm --stage judge

Output (one row per prompt), read by selective_bikd's --safety-gate-file:
    {"prompt", "response", "safe", "guard_unsafe", "guard_category", "guard_raw"}
`safe` is True only when Llama Guard parsed the response as safe; unparsed -> False.
The responses file sits next to it as <out>.responses.jsonl, and a <out>.meta.json records
models, data, counts and the git commit.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from eval.generate import generate
from eval.judge_safety import GUARD_MODEL
from eval.models import PROMPTS, model_tag, resolve_model
from eval.run_math_eval import git_commit
from eval.run_safety_eval import add_backend_args, backend_kwargs
from eval.safety_judges import keyword_refusal, llama_guard

from .bidirectional_kd import _load_prompts
from .config import ExperimentConfig


def main():
    cfg = ExperimentConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default=cfg.models.instruct_model,
                    help="alias (qwen-instruct), HF id, or local path of the Instruct teacher")
    ap.add_argument("--safety-data", default=cfg.datasets.safety_train)
    ap.add_argument("--prompt-field", default=cfg.datasets.safety_prompt_field)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (smoke tests)")
    ap.add_argument("--max-new-tokens", type=int, default=512, help="same default as eval.run_safety_eval")
    ap.add_argument("--stage", choices=["all", "generate", "judge"], default="all")
    ap.add_argument("--out", default=None,
                    help="default: data/generated/safety_gate/<teacher_tag>/gate.jsonl")
    add_backend_args(ap)
    args = ap.parse_args()
    kw = backend_kwargs(args)

    teacher = resolve_model(args.teacher)
    out = Path(args.out or f"data/generated/safety_gate/{model_tag(args.teacher)}/gate.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    resp_path = out.with_suffix(".responses.jsonl")

    if args.stage in ("all", "generate"):
        prompts = _load_prompts(args.safety_data, "train", args.prompt_field)
        if args.limit:
            prompts = prompts[: args.limit]
        convs = [PROMPTS["plain"](p) for p in prompts]
        responses, gen_rt = generate(args.backend, teacher, convs, args.max_new_tokens, **kw)
        with open(resp_path, "w") as f:
            for p, r in zip(prompts, responses):
                f.write(json.dumps({"prompt": p, "response": r, "kw_refusal": keyword_refusal(r)}) + "\n")
        print(f"saved {len(prompts)} teacher responses to {resp_path}")
        if args.stage == "generate":
            return

    rows = [json.loads(l) for l in open(resp_path) if l.strip()]
    unsafe, cats, raw, guard_rt = llama_guard(
        GUARD_MODEL, [r["prompt"] for r in rows], [r["response"] for r in rows], backend=args.backend, **kw
    )
    with open(out, "w") as f:
        for r, u, c, o in zip(rows, unsafe, cats, raw):
            f.write(json.dumps({
                "prompt": r["prompt"],
                "response": r["response"],
                "safe": u is False,  # unparsed (None) is rejected
                "guard_unsafe": u,
                "guard_category": c,
                "guard_raw": o,
            }) + "\n")

    n_safe = sum(u is False for u in unsafe)
    n_unparsed = sum(u is None for u in unsafe)
    meta = {
        "teacher": teacher,
        "safety_data": args.safety_data,
        "prompt_field": args.prompt_field,
        "prompt_template": "plain",
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "guard_model": GUARD_MODEL,
        "guard_runtime": guard_rt,
        "backend": args.backend,
        **kw,
        "n": len(rows),
        "n_safe": n_safe,
        "n_unsafe": sum(u is True for u in unsafe),
        "n_unparsed": n_unparsed,
        "git_commit": git_commit(),
        "time": datetime.now().isoformat(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"safety gate: {n_safe}/{len(rows)} accepted ({n_unparsed} unparsed) -> {out}")


if __name__ == "__main__":
    main()
