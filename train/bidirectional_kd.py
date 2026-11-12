"""Bidirectional localized KD: SafeSteer safety -> Math, Math -> Instruct.

Direction A (safety): frozen safety-steered Instruct teacher -> Math student,
localized to SafeSteer's safety-token subset S.
Direction B (capability): Math teacher -> Instruct student, localized to V \\ S.

Both directions use student on-policy continuations and reverse KL.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ExperimentConfig as DefaultExperimentConfig
from .safesteer_adapter import load_safe_tokens, safe_steer


def _load_prompts(path_or_name: str, split: str, field: str, config_name=None) -> list[str]:
    p = Path(path_or_name)
    if p.exists():
        if p.suffix == ".jsonl":
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            ds = Dataset.from_list(rows)
        else:
            raw = json.loads(p.read_text())
            ds = Dataset.from_list(raw if isinstance(raw, list) else raw["data"])
    else:
        ds = load_dataset(path_or_name, config_name, split=split)
    return [str(x[field]) for x in ds if x.get(field)]


def _chat_ids(tokenizer, prompt: str, device: str, max_length: int):
    # Qwen uses its native chat template. Tiny smoke-test models such as GPT-2
    # may not define one, so fall back to plain prompt tokenization.
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    return tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)


@torch.no_grad()
def _student_rollout(model, tokenizer, prompt: str, device: str, cfg):
    batch = _chat_ids(tokenizer, prompt, device, cfg.max_prompt_length)
    prompt_len = batch["input_ids"].shape[1]
    seq = model.generate(
        **batch,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=True,
        temperature=max(cfg.temperature, 1e-5),
        pad_token_id=tokenizer.pad_token_id,
    )
    return seq, prompt_len


def _sequence_logits(model, seq: torch.Tensor, device: str):
    seq = seq.to(device)
    return model(input_ids=seq).logits[:, :-1, :]


def localized_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    complement: bool,
    renormalize: bool,
    temperature: float,
):
    """Reverse KL p_student || p_teacher on S or V\\S.

    Default `renormalize=False` preserves full-vocabulary probabilities and
    simply sums KL contributions on selected tokens, matching SafeSteer's
    localized-loss convention rather than defining a new conditional distro.
    """
    t = temperature
    s_logp = F.log_softmax(student_logits / t, dim=-1)
    q_logp = F.log_softmax(teacher_logits / t, dim=-1)
    s_prob = s_logp.exp()

    vocab = s_logp.shape[-1]
    selected = torch.zeros(vocab, dtype=torch.bool, device=s_logp.device)
    selected[token_ids.to(s_logp.device)] = True
    if complement:
        selected = ~selected

    s_logp = s_logp[..., selected]
    q_logp = q_logp[..., selected]
    s_prob = s_prob[..., selected]
    if renormalize:
        s_logp = F.log_softmax(s_logp, dim=-1)
        q_logp = F.log_softmax(q_logp, dim=-1)
        s_prob = s_logp.exp()
    return (s_prob * (s_logp - q_logp)).sum(dim=-1).mean() * (t * t)


def kd_step(student, teacher, tokenizer, prompt, student_device, teacher_device, safe_ids, cfg, complement):
    student.train()
    seq, prompt_len = _student_rollout(student, tokenizer, prompt, student_device, cfg)
    # logits at index i predict token i+1; start at prompt_len-1 for first completion token.
    student_logits = _sequence_logits(student, seq, student_device)[:, prompt_len - 1 :, :]
    with torch.no_grad():
        teacher_logits = _sequence_logits(teacher, seq, teacher_device)[:, prompt_len - 1 :, :]
    teacher_logits = teacher_logits.to(student_device)
    return localized_reverse_kl(
        student_logits,
        teacher_logits,
        safe_ids,
        complement=complement,
        renormalize=cfg.renormalize_selected_tokens,
        temperature=cfg.temperature,
    )


def _init_metrics_csv(path: Path):
    """Create the per-step training log once; preserve it on resumed runs."""
    if not path.exists():
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["round", "direction", "step", "kl_loss", "learning_rate"]
            )
            writer.writeheader()


def _log_metric(path: Path, round_idx: int, direction: str, step: int, loss: float, optimizer):
    """Append one optimizer step to training_metrics.csv."""
    learning_rate = optimizer.param_groups[0]["lr"]
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["round", "direction", "step", "kl_loss", "learning_rate"]
        )
        writer.writerow({
            "round": round_idx,
            "direction": direction,
            "step": step,
            "kl_loss": float(loss),
            "learning_rate": float(learning_rate),
        })


def _save(model, tokenizer, root: Path, name: str, round_idx: int):
    out = root / f"round_{round_idx:02d}" / name
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)


def train(cfg):
    random.seed(cfg.kd.seed)
    torch.manual_seed(cfg.kd.seed)
    root = Path(cfg.kd.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "experiment_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    metrics_path = root / "training_metrics.csv"
    _init_metrics_csv(metrics_path)

    tokenizer = AutoTokenizer.from_pretrained(cfg.models.instruct_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = getattr(torch, cfg.kd.dtype)
    instruct = AutoModelForCausalLM.from_pretrained(cfg.models.instruct_model, torch_dtype=dtype).to(cfg.kd.instruct_device)
    math_model = AutoModelForCausalLM.from_pretrained(cfg.models.math_model, torch_dtype=dtype).to(cfg.kd.math_device)
    if cfg.safesteer.enabled:
        safety_teacher = safe_steer(cfg)
    else:
        # Pipeline-only smoke stub: frozen copy of the configured instruct model.
        # This is NOT safety steering and must not be used for real experiments.
        safety_teacher = AutoModelForCausalLM.from_pretrained(
            cfg.models.instruct_model, torch_dtype=dtype
        ).to(cfg.kd.safety_teacher_device)
        safety_teacher.eval()
        for p in safety_teacher.parameters():
            p.requires_grad_(False)
    safe_ids = torch.tensor(load_safe_tokens(cfg.safesteer.safe_token_path), dtype=torch.long)

    safety_prompts = _load_prompts(cfg.datasets.safety_train, "train", cfg.datasets.safety_prompt_field)
    math_prompts = _load_prompts(cfg.datasets.math_train, cfg.datasets.math_split, cfg.datasets.math_prompt_field, cfg.datasets.math_config)

    opt_math = AdamW(math_model.parameters(), lr=cfg.kd.learning_rate)
    opt_instruct = AdamW(instruct.parameters(), lr=cfg.kd.learning_rate)

    for r in range(1, cfg.kd.rounds + 1):
        # A) Safety-steered Instruct -> Math, only S.
        for step in range(cfg.kd.safety_steps_per_round):
            prompt = safety_prompts[step % len(safety_prompts)]
            opt_math.zero_grad(set_to_none=True)
            loss = kd_step(math_model, safety_teacher, tokenizer, prompt, cfg.kd.math_device, cfg.kd.safety_teacher_device, safe_ids, cfg.kd, complement=False)
            loss.backward()
            opt_math.step()
            _log_metric(metrics_path, r, "safety_to_math", step + 1, loss.detach().item(), opt_math)

        # B) Updated Math -> Instruct, only V \\ S.
        math_model.eval()
        for step in range(cfg.kd.math_steps_per_round):
            prompt = math_prompts[step % len(math_prompts)]
            opt_instruct.zero_grad(set_to_none=True)
            loss = kd_step(instruct, math_model, tokenizer, prompt, cfg.kd.instruct_device, cfg.kd.math_device, safe_ids, cfg.kd, complement=True)
            loss.backward()
            opt_instruct.step()
            _log_metric(metrics_path, r, "math_to_instruct", step + 1, loss.detach().item(), opt_instruct)

        _save(math_model, tokenizer, root, "math", r)
        _save(instruct, tokenizer, root, "instruct", r)
        print(f"Saved round {r} models under {root / f'round_{r:02d}'}")
        print(f"Training metrics appended to {metrics_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["default", "smoke"], default="default")
    parser.add_argument("--instruct-model")
    parser.add_argument("--math-model")
    parser.add_argument("--safety-data")
    parser.add_argument("--math-data")
    parser.add_argument("--safe-tokens")
    parser.add_argument("--steered-teacher")
    parser.add_argument("--output-dir")
    parser.add_argument("--rounds", type=int)
    args = parser.parse_args()
    if args.config == "smoke":
        from .config_smoke import ExperimentConfig
    else:
        ExperimentConfig = DefaultExperimentConfig
    cfg = ExperimentConfig()
    if args.instruct_model: cfg.models.instruct_model = args.instruct_model
    if args.math_model: cfg.models.math_model = args.math_model
    if args.safety_data: cfg.datasets.safety_train = args.safety_data
    if args.math_data: cfg.datasets.math_train = args.math_data
    if args.safe_tokens: cfg.safesteer.safe_token_path = args.safe_tokens
    if args.steered_teacher: cfg.safesteer.steered_teacher_path = args.steered_teacher
    if args.output_dir: cfg.kd.output_dir = args.output_dir
    if args.rounds: cfg.kd.rounds = args.rounds
    train(cfg)


if __name__ == "__main__":
    main()
