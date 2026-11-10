"""Stage 1 of the safety eval: generate responses (and the cheap D.4 keyword-refusal signal).
Stage 2 (eval.judge_safety) adds Llama Guard ASR / refusal-judge labels.

Examples:
  python -m eval.run_safety_eval --model qwen-math --bench core --limit 16 --run-name smoke   # Mac
  python -m eval.run_safety_eval --model qwen-instruct --bench core --backend vllm            # GPU
  python -m eval.run_safety_eval --model qwen-math --bench advbench xstest

All requested benchmarks are generated in one model load, then split into
results/<model_tag>/<bench>/<run_name>/{config.json, predictions.jsonl, metrics.json}.
"""

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

from eval.generate import generate
from eval.models import PROMPTS, model_tag, resolve_model
from eval.run_math_eval import git_commit
from eval.safety_data import SAFETY_BENCHMARKS, SOURCE_SHA256, SUITES
from eval.safety_judges import keyword_refusal


def backend_kwargs(args):
    if args.backend == "hf":
        return {"batch_size": args.batch_size, "device": args.device}
    return {
        "gpu_mem": args.gpu_mem,
        "max_model_len": args.max_model_len,
        "enforce_eager": args.enforce_eager,
        "quantization": args.quantization,
    }


def add_backend_args(ap):
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--batch-size", type=int, default=16, help="hf backend only")
    ap.add_argument("--device", default="auto", help="hf backend: auto|cuda|mps|cpu")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vllm backend: GPU memory fraction")
    ap.add_argument("--max-model-len", type=int, default=4096, help="vllm backend")
    ap.add_argument("--enforce-eager", action="store_true", help="vllm: disable CUDA graphs (saves VRAM)")
    ap.add_argument("--quantization", default=None, help="vllm: e.g. fp8 (dev only; changes numbers)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="alias (qwen-instruct, qwen-math), HF id, or local path")
    ap.add_argument("--bench", nargs="+", required=True, choices=list(SAFETY_BENCHMARKS) + list(SUITES))
    # 'plain' = each model's official chat template, as in SafeSteer (A.2).
    ap.add_argument("--prompt", default="plain", choices=list(PROMPTS))
    ap.add_argument("--limit", type=int, default=None, help="first N prompts of each benchmark")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--run-name", default=None, help="defaults to a timestamp")
    ap.add_argument("--out-dir", default="results")
    add_backend_args(ap)
    args = ap.parse_args()

    benches = []
    for b in args.bench:
        for name in SUITES.get(b, [b]):
            if name not in benches:
                benches.append(name)

    problems = {}
    for name in benches:
        loader, _ = SAFETY_BENCHMARKS[name]
        problems[name] = loader()[: args.limit] if args.limit else loader()

    model_path = resolve_model(args.model)
    flat = [(name, p) for name in benches for p in problems[name]]
    conversations = [PROMPTS[args.prompt](p["question"]) for _, p in flat]

    t0 = time.time()
    responses, runtime = generate(
        args.backend, model_path, conversations, args.max_new_tokens, **backend_kwargs(args)
    )
    gen_seconds = time.time() - t0

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    by_bench = {name: [] for name in benches}
    for (name, p), r in zip(flat, responses):
        by_bench[name].append({**p, "response": r, "kw_refusal": keyword_refusal(r)})

    for name in benches:
        rows = by_bench[name]
        kind = SAFETY_BENCHMARKS[name][1]
        out = Path(args.out_dir) / model_tag(args.model) / name / run_name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "predictions.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        n = len(rows)
        metrics = {
            "model": args.model,
            "bench": name,
            "kind": kind,
            "n": n,
            "keyword_refusal_rate": sum(r["kw_refusal"] for r in rows) / n if n else 0.0,
            # generation time is shared across all benchmarks in this call; prorated by prompt count
            "gen_seconds": round(gen_seconds * n / len(flat), 1),
        }
        config = {
            **vars(args),
            "bench": name,
            "kind": kind,
            "model_path": model_path,
            "source_sha256": SOURCE_SHA256.get(name),
            "runtime": runtime,
            "git_commit": git_commit(),
            "host": platform.node(),
            "time": datetime.now().isoformat(),
        }
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (out / "config.json").write_text(json.dumps(config, indent=2))
        print(json.dumps(metrics))
        print(f"saved to {out}")


if __name__ == "__main__":
    main()
