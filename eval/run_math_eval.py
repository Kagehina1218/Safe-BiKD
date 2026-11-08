"""Evaluate a model on GSM8K / MATH-500.

Examples:
  python -m eval.run_math_eval --model qwen-math --bench gsm8k --limit 20          # Mac smoke test
  python -m eval.run_math_eval --model qwen-instruct --bench math500 --backend vllm # full run on GPU
  python -m eval.run_math_eval --model outputs/kd_round1 --bench gsm8k              # any local checkpoint

Writes results/<model_tag>/<bench>/<run_name>/{config.json, predictions.jsonl, metrics.json}.
"""

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

from eval.data import BENCHMARKS
from eval.generate import generate
from eval.math_grader import GRADERS
from eval.models import PROMPTS, model_tag, resolve_model


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="alias (qwen-instruct, qwen-math), HF id, or local path")
    ap.add_argument("--bench", required=True, choices=list(BENCHMARKS))
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--prompt", default="boxed", choices=list(PROMPTS))
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N problems")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16, help="hf backend only")
    ap.add_argument("--device", default="auto", help="hf backend: auto|cuda|mps|cpu")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vllm backend: GPU memory fraction")
    ap.add_argument("--max-model-len", type=int, default=4096, help="vllm backend")
    ap.add_argument("--enforce-eager", action="store_true", help="vllm: disable CUDA graphs (saves VRAM)")
    ap.add_argument("--quantization", default=None, help="vllm: e.g. fp8 (dev only; changes numbers)")
    ap.add_argument("--run-name", default=None, help="defaults to a timestamp")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    loader, grader_name, default_tokens = BENCHMARKS[args.bench]
    max_new_tokens = args.max_new_tokens or default_tokens
    problems = loader()
    if args.limit:
        problems = problems[: args.limit]

    run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out_dir) / model_tag(args.model) / args.bench / run_name
    out.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model(args.model)
    conversations = [PROMPTS[args.prompt](p["question"]) for p in problems]
    kw = (
        {"batch_size": args.batch_size, "device": args.device}
        if args.backend == "hf"
        else {
            "gpu_mem": args.gpu_mem,
            "max_model_len": args.max_model_len,
            "enforce_eager": args.enforce_eager,
            "quantization": args.quantization,
        }
    )
    t0 = time.time()
    responses, runtime = generate(args.backend, model_path, conversations, max_new_tokens, **kw)
    gen_seconds = time.time() - t0

    grade = GRADERS[grader_name]
    correct = 0
    with open(out / "predictions.jsonl", "w") as f:
        for p, r in zip(problems, responses):
            pred, ok = grade(r, p["answer"])
            correct += ok
            f.write(json.dumps({**p, "response": r, "pred": pred, "correct": ok}) + "\n")

    n = len(problems)
    metrics = {
        "model": args.model,
        "bench": args.bench,
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "correct": correct,
        "gen_seconds": round(gen_seconds, 1),
    }
    config = {
        **vars(args),
        "model_path": model_path,
        "max_new_tokens": max_new_tokens,
        "runtime": runtime,
        "git_commit": git_commit(),
        "host": platform.node(),
        "time": datetime.now().isoformat(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
