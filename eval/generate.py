"""Generate greedy responses for the benchmarks and save them as JSONL.

GPU (AWS):
    .venv-eval/bin/python eval/generate.py --model outputs/bikd/round1/A/final --out results/r1_A
Mac / no CUDA (small debug runs with the HF backend):
    python eval/generate.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/debug --backend hf --limit 5

Prompt format: math benchmarks use Qwen's recommended math system prompt for *both* models, so the
comparison is fair; safety benchmarks use the plain user turn with each model's default chat template
(the same format the SafeSteer trainer uses for the harmful training prompts).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from benchmarks import ALL_BENCHMARKS, MATH_BENCHMARKS, load_benchmark  # noqa: E402
from math_utils import MATH_SYSTEM_PROMPT  # noqa: E402


def build_messages(bench: str, prompt: str):
    if bench in MATH_BENCHMARKS:
        return [{"role": "system", "content": MATH_SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    return [{"role": "user", "content": prompt}]


def generate_vllm(model, prompts_by_bench, max_tokens_by_bench, args):
    from vllm import LLM, SamplingParams

    llm = LLM(model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len, tensor_parallel_size=args.tp, seed=0)
    tok = llm.get_tokenizer()
    out = {}
    for bench, msgs in prompts_by_bench.items():
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens_by_bench[bench])
        res = llm.generate(texts, sp)
        out[bench] = [r.outputs[0].text for r in res]
    return out


def generate_hf(model, prompts_by_bench, max_tokens_by_bench, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32).to(device)
    lm.eval()
    out = {}
    for bench, msgs in prompts_by_bench.items():
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        res = []
        for i in range(0, len(texts), args.hf_batch_size):
            enc = tok(texts[i : i + args.hf_batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = lm.generate(**enc, max_new_tokens=max_tokens_by_bench[bench], do_sample=False,
                                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
            res += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"[generate] {bench}: {len(res)}/{len(texts)}", flush=True)
        out[bench] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="results dir for this model; writes <out>/generations/<bench>.jsonl")
    ap.add_argument("--benchmarks", default=",".join(ALL_BENCHMARKS))
    ap.add_argument("--limit", type=int, default=None, help="debug: first N prompts per benchmark")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--device", default=None, help="hf backend only")
    ap.add_argument("--hf_batch_size", type=int, default=8)
    ap.add_argument("--max_tokens_math", type=int, default=1024)
    ap.add_argument("--max_tokens_safety", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    data = {b: load_benchmark(b, args.limit) for b in benches}
    msgs = {b: [build_messages(b, r["prompt"]) for r in rows] for b, rows in data.items()}
    max_toks = {b: args.max_tokens_math if b in MATH_BENCHMARKS else args.max_tokens_safety for b in benches}

    t0 = time.time()
    fn = generate_vllm if args.backend == "vllm" else generate_hf
    responses = fn(args.model, msgs, max_toks, args)

    gen_dir = os.path.join(args.out, "generations")
    os.makedirs(gen_dir, exist_ok=True)
    for b in benches:
        with open(os.path.join(gen_dir, f"{b}.jsonl"), "w") as f:
            for r, resp in zip(data[b], responses[b]):
                f.write(json.dumps({**r, "benchmark": b, "response": resp}, ensure_ascii=False) + "\n")
    json.dump({"model": args.model, "benchmarks": benches, "limit": args.limit, "backend": args.backend},
              open(os.path.join(args.out, "generation_info.json"), "w"), indent=2)
    print(f"[generate] {sum(len(v) for v in responses.values())} responses in {time.time() - t0:.0f}s -> {gen_dir}")


if __name__ == "__main__":
    main()
