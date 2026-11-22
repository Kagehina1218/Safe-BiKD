"""Batched greedy generation from chat messages.

Backends:
  hf    - HuggingFace transformers; works on CUDA, Apple MPS, and CPU.
  vllm  - much faster, NVIDIA GPUs only (Omen / AWS).

Both take a list of conversations (list of {"role","content"} dicts) and return strings,
so the same function serves math, safety, and KD data generation.
"""

import os

import torch


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_hf(model_path, conversations, max_new_tokens, batch_size=16, device="auto"):
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(device)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()

    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    # Sort by length so each batch has similar-length prompts (less padding), then restore order.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    outputs = [None] * len(prompts)
    for start in tqdm(range(0, len(order), batch_size), desc=f"generate[{device}]"):
        idx = order[start : start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                # Qwen2.5-Instruct's generation_config sets repetition_penalty=1.1, which HF applies even
                # to greedy decoding (and vLLM doesn't). Force 1.0 so all models and backends match.
                repetition_penalty=1.0,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            outputs[i] = t
    return outputs, {"backend": "hf", "device": device, "dtype": str(dtype)}


def generate_vllm(
    model_path, conversations, max_new_tokens, gpu_mem=0.85, max_model_len=4096,
    enforce_eager=False, quantization=None, llm_args=None, **_,
):
    # FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which images without the CUDA toolkit
    # lack ("Could not find nvcc"). We only decode greedily (argmax), so the PyTorch sampler gives
    # identical outputs. Set before importing vLLM so the engine subprocess inherits it.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,  # skip CUDA graphs: saves VRAM on small GPUs, a bit slower
        quantization=quantization,  # e.g. "fp8": halves weight memory; slightly changes results
        **(llm_args or {}),  # any other vllm.LLM engine argument
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    results = llm.chat(conversations, params, use_tqdm=True)
    return [r.outputs[0].text for r in results], {"backend": "vllm", "device": "cuda"}


def generate(backend, model_path, conversations, max_new_tokens, **kw):
    if backend == "hf":
        return generate_hf(model_path, conversations, max_new_tokens, **kw)
    if backend == "vllm":
        return generate_vllm(model_path, conversations, max_new_tokens, **kw)
    raise ValueError(f"unknown backend {backend}")
