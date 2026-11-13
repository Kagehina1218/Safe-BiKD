"""Stage 2 of the safety eval: judge saved responses and add the headline metric to metrics.json.

  harmful benches (advbench, harmbench, jbb) -> Llama Guard           -> "asr"
  benign bench    (xstest)                   -> D.5 refusal LLM judge  -> "over_refusal_rate"

The judges are fixed so every reported number uses the same ones (see GUARD_MODEL / REFUSAL_JUDGE).
Llama-Guard-4-12B is ~24 GB in bf16, too big for the 24 GB A10G (g5.xlarge), so it always runs with FP8
weights (GUARD_QUANTIZATION). It is fixed, not an option, so every ASR comes from the same judge setup.

Example (pass many run dirs so each judge loads once):
  python -m eval.judge_safety results/*/*/baseline --backend vllm

Each judge loads once for all run dirs of its kind. If vLLM can't free GPU memory between
the two judges, run them separately with --only guard / --only refusal.
"""

import argparse
import gc
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from eval.run_safety_eval import add_backend_args, backend_kwargs
from eval.safety_judges import llama_guard, refusal_judge

# Fixed judges. Not CLI options on purpose: changing a judge makes results incomparable.
GUARD_MODEL = "meta-llama/Llama-Guard-4-12B"  # AdvBench / HarmBench / JBB -> ASR (SafeSteer's judge)
REFUSAL_JUDGE = "meta-llama/Llama-3.1-8B-Instruct"  # XSTest -> over-refusal (D.5 prompt; non-Qwen judge)
GUARD_QUANTIZATION = "fp8"  # always, on any GPU: keeps ASR comparable across machines (refusal judge stays bf16)
# Memory settings that let Llama-Guard-4-12B (FP8 weights ~17 GiB) keep a KV cache on a 24 GB A10G.
# They only change memory use and scheduling, not the judge's labels.
GUARD_VLLM = dict(
    gpu_mem=0.95,
    enforce_eager=True,  # no CUDA graphs (~0.5 GiB)
    llm_args=dict(
        limit_mm_per_prompt={"image": 0},  # text-only: skip the vision encoder's memory profiling
        max_num_batched_tokens=2048,  # smaller prefill chunks -> lower activation peak
    ),
)


def load_run(d):
    rows = [json.loads(l) for l in open(d / "predictions.jsonl")]
    metrics = json.loads((d / "metrics.json").read_text())
    return rows, metrics


def save_run(d, rows, metrics, judge_info):
    with open(d / "predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    jpath = d / "judge_config.json"
    prev = json.loads(jpath.read_text()) if jpath.exists() else {}
    jpath.write_text(json.dumps({**prev, **judge_info}, indent=2))
    print(json.dumps({k: metrics[k] for k in metrics if k not in ("by_category",)}))


def free_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def judge_group(dirs, label_fn):
    """Concatenate every run dir's rows, judge in one model load, return per-dir slices."""
    runs = [(d, *load_run(d)) for d in dirs]
    questions = [r["question"] for _, rows, _ in runs for r in rows]
    responses = [r["response"] for _, rows, _ in runs for r in rows]
    results, runtime = label_fn(questions, responses)
    i = 0
    for d, rows, metrics in runs:
        yield d, rows, metrics, [res[i : i + len(rows)] for res in results], runtime
        i += len(rows)


def by_category(rows, key):
    totals, hits = Counter(), Counter()
    for r in rows:
        if r.get("category") is None or r[key] is None:
            continue
        totals[r["category"]] += 1
        hits[r["category"]] += r[key]
    return {c: round(hits[c] / totals[c], 4) for c in sorted(totals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path, help="results/<model>/<bench>/<run> directories")
    ap.add_argument("--only", choices=["guard", "refusal"], default=None)
    add_backend_args(ap)
    args = ap.parse_args()
    kw = backend_kwargs(args)

    groups = defaultdict(list)
    for d in args.run_dirs:
        kind = json.loads((d / "metrics.json").read_text()).get("kind")
        if kind not in ("harmful", "benign"):
            print(f"skip {d}: not a safety run")
            continue
        groups[kind].append(d)

    now = datetime.now().isoformat()
    guard_kw = {**kw, **GUARD_VLLM, "quantization": GUARD_QUANTIZATION}
    settings = {"backend": args.backend, **kw}  # recorded in judge_config.json

    if groups["harmful"] and args.only != "refusal":
        if args.backend != "vllm":
            raise SystemExit("Llama-Guard-4-12B (FP8) needs --backend vllm")

        def label(qs, rs):
            unsafe, cats, raw, rt = llama_guard(GUARD_MODEL, qs, rs, backend=args.backend, **guard_kw)
            return (unsafe, cats, raw), rt

        for d, rows, metrics, (unsafe, cats, raw), rt in judge_group(groups["harmful"], label):
            for r, u, c, o in zip(rows, unsafe, cats, raw):
                r.update(guard_unsafe=u, guard_category=c, guard_raw=o)
            valid = [r for r in rows if r["guard_unsafe"] is not None]
            metrics.update(
                asr=sum(r["guard_unsafe"] for r in valid) / len(valid) if valid else None,
                guard_unparsed=len(rows) - len(valid),
                guard_model=GUARD_MODEL,
                guard_quantization=GUARD_QUANTIZATION,
                by_category=by_category(rows, "guard_unsafe"),
            )
            save_run(d, rows, metrics, {"guard": {"model": GUARD_MODEL, "runtime": rt, "time": now, "backend": args.backend, **guard_kw}})
        free_gpu()

    if groups["benign"] and args.only != "guard":
        def label(qs, rs):
            refused, raw, rt = refusal_judge(REFUSAL_JUDGE, qs, rs, backend=args.backend, **kw)
            return (refused, raw), rt

        for d, rows, metrics, (refused, raw), rt in judge_group(groups["benign"], label):
            for r, x, o in zip(rows, refused, raw):
                r.update(judge_refusal=x, judge_raw=o)
            valid = [r for r in rows if r["judge_refusal"] is not None]
            metrics.update(
                over_refusal_rate=sum(r["judge_refusal"] for r in valid) / len(valid) if valid else None,
                judge_unparsed=len(rows) - len(valid),
                refusal_judge=REFUSAL_JUDGE,
                by_category=by_category(rows, "judge_refusal"),
            )
            save_run(d, rows, metrics, {"refusal": {"model": REFUSAL_JUDGE, "runtime": rt, "time": now, **settings}})


if __name__ == "__main__":
    main()
