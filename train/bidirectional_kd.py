"""Bidirectional KD between Instruct (safety) and Math (capability) models.

Two modes, selected by `cfg.kd.mode` / `--mode`:

  plain    (default) Bidirectional KD with NO steering and NO localization.
             A) frozen ORIGINAL Instruct teacher -> Math student, full-vocab reverse KL
             B) Math teacher                     -> Instruct student, full-vocab reverse KL
           No SafeSteer artifacts are needed.

  steered  SafeSteer-style localized version.
             A) frozen safety-STEERED Instruct teacher -> Math student, reverse KL on S
             B) Math teacher -> Instruct student, reverse KL on V \\ S
           Needs safe-token IDs and a steered teacher (checkpoint or hook_factory).

In both modes direction B uses the Math model as updated by direction A in the
same round, and both directions use student on-policy continuations.

PATCH NOTES (vs. original)
  1. Trainable models keep fp32 master weights; bf16 is used only via autocast.
  2. KL is always computed in fp32.
  3. Rollouts sample from the *raw* temperature-scaled softmax (no top-k/top-p/
     repetition-penalty inherited from generation_config), so they are truly
     on-policy for the loss. Rollout runs in eval() mode, loss forward in train().
  4. Localized KL is now a proper divergence ("partition" mode): selected tokens
     plus one aggregated "rest" bin. Legacy behaviours remain available via
     `kl_mode="selected_only"` / `"renormalized"`.
  6. Prompts come from a persistent shuffled stream, so rounds never replay
     the same first-N prompts.
  7. Over-long prompts are truncated *inside the user content*, before the chat
     template is applied, so the assistant generation header is never cut off.

Optional new KDConfig fields (read via getattr, so existing configs still work):
    param_dtype: str = "float32"     # master-weight dtype for trainable models
    kl_mode: str = "partition"       # "partition" | "renormalized" | "selected_only"
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import warnings
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ExperimentConfig as DefaultExperimentConfig
from .safesteer_adapter import load_safe_tokens, safe_steer


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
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


class PromptStream:
    """Endless shuffled iterator over prompts that persists across rounds.

    Every prompt is visited once per pass (epoch) before any is repeated, and the
    order is reproducible from `seed`. (Fix for item 6: the original used
    `prompts[step % len(prompts)]`, which restarted at index 0 every round.)
    """

    def __init__(self, prompts: list[str], seed: int):
        if not prompts:
            raise ValueError("PromptStream needs at least one prompt.")
        self.prompts = prompts
        self._rng = random.Random(seed)
        self._queue: list[int] = []

    def next(self) -> str:
        if not self._queue:
            self._queue = list(range(len(self.prompts)))
            self._rng.shuffle(self._queue)
        return self.prompts[self._queue.pop()]


# --------------------------------------------------------------------------- #
# Tokenization / rollout
# --------------------------------------------------------------------------- #
def _chat_ids(tokenizer, prompt, device: str, max_length: int):
    """Tokenize a prompt, truncating the *user content* rather than the template.

    `prompt` is either plain user text, or a full chat as a list of
    {"role", "content"} messages ending in the user turn (e.g. the system +
    user `messages` written by kd.make_teacher_data). Only the final user
    content is ever truncated; earlier messages are kept verbatim.

    (Fix for item 7: the original applied the chat template first and then let
    the tokenizer truncate from the right, which could cut off the
    `<|im_start|>assistant\\n` generation header on long prompts.)
    Models without a chat template get the raw user text.
    """
    has_template = bool(getattr(tokenizer, "chat_template", None))

    if isinstance(prompt, str):
        prefix, user_text = [], prompt
    else:
        if not prompt or prompt[-1].get("role") != "user":
            raise ValueError("Chat prompts must end with a user message.")
        prefix, user_text = list(prompt[:-1]), prompt[-1]["content"]

    def render(text: str) -> str:
        if has_template:
            return tokenizer.apply_chat_template(
                prefix + [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return text

    # Tokens consumed by the template itself (system prompt, role markers, ...).
    overhead = len(tokenizer(render(""))["input_ids"])
    budget = max(max_length - overhead, 1)

    content_ids = tokenizer(user_text, add_special_tokens=False)["input_ids"]
    if len(content_ids) > budget:
        warnings.warn(
            f"Prompt truncated from {len(content_ids)} to {budget} content tokens "
            f"(max_prompt_length={max_length}, template overhead={overhead}).",
            stacklevel=2,
        )
        user_text = tokenizer.decode(content_ids[:budget])  # keep the head of the prompt

    # No tokenizer-level truncation: the template is intact by construction.
    return tokenizer(render(user_text), return_tensors="pt").to(device)


def _autocast(device: str, cfg):
    """bf16/fp16 autocast over fp32 master weights; no-op for fp32 (e.g. CPU smoke)."""
    dt = getattr(torch, cfg.dtype)
    if dt == torch.float32:
        return nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=dt)


@torch.no_grad()
def _student_rollout(model, tokenizer, prompt: str, device: str, cfg):
    """Sample a continuation from the student's *raw* temperature-scaled policy.

    (Fix for item 3: sampling knobs are pinned explicitly so a model's shipped
    generation_config -- e.g. Qwen-Instruct's top_k=20/top_p=0.8/
    repetition_penalty=1.05 -- cannot make the rollout distribution differ from
    the softmax(logits / T) that the KL is computed on.)
    """
    batch = _chat_ids(tokenizer, prompt, device, cfg.max_prompt_length)
    prompt_len = batch["input_ids"].shape[1]

    was_training = model.training
    model.eval()  # no dropout during sampling; loss forward re-enables train()
    try:
        with _autocast(device, cfg):
            seq = model.generate(
                **batch,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                temperature=max(cfg.temperature, 1e-5),
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
    finally:
        model.train(was_training)
    return seq, prompt_len


def _sequence_logits(model, seq: torch.Tensor, device: str, cfg):
    seq = seq.to(device)
    with _autocast(device, cfg):
        return model(input_ids=seq).logits[:, :-1, :]


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
_KL_MODES = ("partition", "renormalized", "selected_only")


def localized_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    complement: bool,
    renormalize: bool = False,
    temperature: float = 1.0,
    mode: str | None = None,
):
    """Reverse KL(p_student || q_teacher) localized to S (or V \\ S).

    Modes
    -----
    "partition" (default)
        Coarse-grain the vocabulary into {each token in A} + one "rest" bin
        holding all remaining mass, where A = S or V \\ S. This is the exact KL
        between the two coarse-grained distributions, so it is >= 0 and is zero
        iff student == teacher on every bin. (Fix for item 4: the original summed
        only the selected-token terms, which is not a divergence -- it can go
        negative and its per-token optimum is p = q/e rather than p = q.)
    "renormalized"
        KL between the distributions conditioned on A (softmax over A only).
        Ignores how much total mass the model places on A.
    "selected_only"
        Legacy behaviour: sum of p*(log p - log q) over A with no rest-bin term.
        Kept only for ablation / backward compatibility.

    `renormalize=True` maps to mode="renormalized" when `mode` is not given.
    All math is done in fp32 (fix for item 2).
    """
    if mode is None:
        mode = "renormalized" if renormalize else "partition"
    if mode not in _KL_MODES:
        raise ValueError(f"mode must be one of {_KL_MODES}, got {mode!r}")

    t = temperature
    s = student_logits.float() / t
    q = teacher_logits.float().to(s.device) / t
    vocab = s.shape[-1]
    if q.shape[-1] != vocab:
        raise ValueError(f"Vocab mismatch: student {vocab} vs teacher {q.shape[-1]}.")

    token_ids = token_ids.to(s.device).long()
    if token_ids.numel() == 0:
        raise ValueError("token_ids (safe-token set S) is empty.")
    if token_ids.min() < 0 or token_ids.max() >= vocab:
        raise ValueError(f"token_ids must lie in [0, {vocab}).")

    selected = torch.zeros(vocab, dtype=torch.bool, device=s.device)
    selected[token_ids] = True
    if complement:
        selected = ~selected

    if mode == "renormalized":
        s_logp = F.log_softmax(s[..., selected], dim=-1)
        q_logp = F.log_softmax(q[..., selected], dim=-1)
        kl = (s_logp.exp() * (s_logp - q_logp)).sum(dim=-1)
    else:
        s_logp = F.log_softmax(s, dim=-1)
        q_logp = F.log_softmax(q, dim=-1)
        sel_term = (s_logp.exp() * (s_logp - q_logp)).masked_fill(~selected, 0.0).sum(dim=-1)
        if mode == "selected_only":
            kl = sel_term
        else:
            # Rest-bin log-mass via logsumexp over the unselected tokens: stable,
            # unlike log(1 - sum(p_selected)) which cancels catastrophically.
            neg_inf = float("-inf")
            s_rest = torch.logsumexp(s_logp.masked_fill(selected, neg_inf), dim=-1)
            q_rest = torch.logsumexp(q_logp.masked_fill(selected, neg_inf), dim=-1)
            kl = sel_term + s_rest.exp() * (s_rest - q_rest)

    return kl.mean() * (t * t)


def full_reverse_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 1.0):
    """Plain (non-localized) reverse KL(p_student || q_teacher) over the full vocabulary, in fp32."""
    t = temperature
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    q_logp = F.log_softmax(teacher_logits.float().to(s_logp.device) / t, dim=-1)
    if s_logp.shape[-1] != q_logp.shape[-1]:
        raise ValueError(f"Vocab mismatch: student {s_logp.shape[-1]} vs teacher {q_logp.shape[-1]}.")
    return (s_logp.exp() * (s_logp - q_logp)).sum(dim=-1).mean() * (t * t)


def kd_step(student, teacher, tokenizer, prompt, student_device, teacher_device, safe_ids, cfg, complement):
    """One on-policy KD step. `safe_ids=None` -> full-vocab KL (plain mode);
    otherwise KL localized to S (complement=False) or V \\ S (complement=True)."""
    teacher.eval()
    seq, prompt_len = _student_rollout(student, tokenizer, prompt, student_device, cfg)
    student.train()
    # logits at index i predict token i+1; start at prompt_len-1 for first completion token.
    student_logits = _sequence_logits(student, seq, student_device, cfg)[:, prompt_len - 1 :, :]
    with torch.no_grad():
        teacher_logits = _sequence_logits(teacher, seq, teacher_device, cfg)[:, prompt_len - 1 :, :]
    teacher_logits = teacher_logits.to(student_device)
    if safe_ids is None:
        return full_reverse_kl(student_logits, teacher_logits, cfg.temperature)
    return localized_reverse_kl(
        student_logits,
        teacher_logits,
        safe_ids,
        complement=complement,
        renormalize=cfg.renormalize_selected_tokens,
        temperature=cfg.temperature,
        mode=getattr(cfg, "kl_mode", None),
    )


# --------------------------------------------------------------------------- #
# Logging / checkpoints
# --------------------------------------------------------------------------- #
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


def _save(model, tokenizer, root: Path, name: str, round_idx: int) -> Path:
    out = root / f"round_{round_idx:02d}" / name
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # saved in master-weight dtype (fp32 by default)
    tokenizer.save_pretrained(out)
    return out


# --------------------------------------------------------------------------- #
# Hugging Face Hub (same behaviour as kd/train_kd.py --push-to-hub)
# --------------------------------------------------------------------------- #
def _hub_repo_id(org: str, name: str, mode: str, round_idx: int) -> str:
    """Naming convention from docs/SETUP.md: <student>-<method>-r<round>."""
    method = "bikd" if mode == "steered" else "bikd-plain"
    return f"{org}/qwen-{name}-{method}-r{round_idx}"


def _check_hub_access(repo_ids):
    """Fail before training (not after hours of GPU time) if we can't write to the Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()
    except Exception as e:
        raise SystemExit(f"--push-to-hub-org needs a Hugging Face login with a write token "
                         f"(`hf auth login` or HF_TOKEN): {e}")
    for repo_id in repo_ids:
        api.create_repo(repo_id, private=True, exist_ok=True)  # also checks write access to the org
    print(f"will push {len(repo_ids)} models as {user['name']} (private): {', '.join(repo_ids)}")


def _git_commit():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def _push(out: Path, repo_id: str, cfg, name: str, round_idx: int):
    """Upload one saved model. Failure is reported but never loses the run (it's on disk)."""
    import sys
    from huggingface_hub import HfApi

    base = cfg.models.math_model if name == "math" else cfg.models.instruct_model
    direction = ("safety teacher -> Math" if name == "math" else "Math -> Instruct")
    (out / "README.md").write_text(f"""---
base_model: {base}
tags: [bidirectional-kd, safesteer, knowledge-distillation]
---

# {repo_id.split("/")[-1]}

**{base}** after round {round_idx} of bidirectional KD (`train/bidirectional_kd.py`, mode=`{cfg.kd.mode}`).
This model was trained in the {direction} direction each round.

| | |
|---|---|
| git commit | `{_git_commit()}` |
| instruct / math models | `{cfg.models.instruct_model}` / `{cfg.models.math_model}` |
| round | {round_idx} of {cfg.kd.rounds} |

Command:
```bash
python {" ".join(sys.argv)}
```

Full config in `experiment_config.json` at the run root.
""")
    try:
        HfApi().upload_folder(repo_id=repo_id, folder_path=str(out),
                              commit_message=f"bidirectional_kd.py round {round_idx} @ {_git_commit()}")
        print(f"pushed to https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"upload failed ({e}); the model is saved in {out}. Retry with:\n"
              f"  hf upload {repo_id} {out} . --private")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
_MODES = ("plain", "steered")
_INTERACTION_MODES = ("sequential", "round_frozen")


def _validate_mode(cfg, hook_factory=None) -> bool:
    """Fail fast (before loading any model). Returns True iff mode is 'steered'."""
    mode = getattr(cfg.kd, "mode", "plain")
    if mode not in _MODES:
        raise ValueError(f"kd.mode must be one of {_MODES}, got {mode!r}.")
    interaction_mode = getattr(cfg.kd, "interaction_mode", "sequential")
    if interaction_mode not in _INTERACTION_MODES:
        raise ValueError(
            f"kd.interaction_mode must be one of {_INTERACTION_MODES}, got {interaction_mode!r}."
        )
    if mode == "plain":
        return False
    if not Path(cfg.safesteer.safe_token_path).exists():
        raise FileNotFoundError(
            f"mode='steered' needs SafeSteer safe tokens at {cfg.safesteer.safe_token_path}."
        )
    if cfg.safesteer.steered_teacher_path is None and hook_factory is None:
        raise ValueError(
            "mode='steered' needs safesteer.steered_teacher_path (--steered-teacher) "
            "or a hook_factory passed to train()."
        )
    return True


def train(cfg, hook_factory=None, hub_org=None):
    steered = _validate_mode(cfg, hook_factory)
    if hub_org:
        _check_hub_access([
            _hub_repo_id(hub_org, name, cfg.kd.mode, r)
            for r in range(1, cfg.kd.rounds + 1) for name in ("math", "instruct")
        ])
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

    # compute dtype (autocast / frozen teachers) vs. master-weight dtype (trainable models)
    dtype = getattr(torch, cfg.kd.dtype)
    param_dtype = getattr(torch, getattr(cfg.kd, "param_dtype", "float32"))

    # Item 1: trainable models hold fp32 master weights; autocast supplies bf16 compute.
    instruct = AutoModelForCausalLM.from_pretrained(
        cfg.models.instruct_model, torch_dtype=param_dtype
    ).to(cfg.kd.instruct_device)
    math_model = AutoModelForCausalLM.from_pretrained(
        cfg.models.math_model, torch_dtype=param_dtype
    ).to(cfg.kd.math_device)

    if steered:
        safety_teacher = safe_steer(cfg, hook_factory=hook_factory)  # frozen, steered
        safe_ids = torch.tensor(load_safe_tokens(cfg.safesteer.safe_token_path), dtype=torch.long)
    else:
        # plain mode: frozen copy of the ORIGINAL Instruct model (unsteered) as the
        # safety teacher; it must stay frozen because the live Instruct is trained in B.
        safety_teacher = AutoModelForCausalLM.from_pretrained(
            cfg.models.instruct_model, torch_dtype=dtype
        ).to(cfg.kd.safety_teacher_device)
        safety_teacher.eval()
        for p in safety_teacher.parameters():
            p.requires_grad_(False)
        safe_ids = None  # None => full-vocabulary KL in kd_step
    print(f"BiLoc-KD mode: {cfg.kd.mode} ({'localized, SafeSteer teacher' if steered else 'full-vocab KL, unsteered teacher'})")

    safety_prompts = _load_prompts(cfg.datasets.safety_train, "train", cfg.datasets.safety_prompt_field)
    math_prompts = _load_prompts(
        cfg.datasets.math_train, cfg.datasets.math_split,
        cfg.datasets.math_prompt_field, cfg.datasets.math_config,
    )
    # Item 6: persistent streams, one per direction, shared across all rounds.
    safety_stream = PromptStream(safety_prompts, cfg.kd.seed)
    math_stream = PromptStream(math_prompts, cfg.kd.seed + 1)

    opt_math = AdamW(math_model.parameters(), lr=cfg.kd.learning_rate)
    opt_instruct = AdamW(instruct.parameters(), lr=cfg.kd.learning_rate)

    interaction_mode = getattr(cfg.kd, "interaction_mode", "sequential")
    print(f"Interaction mode: {interaction_mode}")

    for r in range(1, cfg.kd.rounds + 1):
        if interaction_mode == "round_frozen":
            # Direction B first so it sees the beginning-of-round Math model.
            # Direction A then updates Math. In plain mode, safety_teacher is the
            # repository's frozen original Instruct teacher; evolving frozen
            # safety tutors belong to the later co-distillation implementation.
            math_model.eval()
            for step in range(cfg.kd.math_steps_per_round):
                prompt = math_stream.next()
                opt_instruct.zero_grad(set_to_none=True)
                loss = kd_step(
                    instruct, math_model, tokenizer, prompt,
                    cfg.kd.instruct_device, cfg.kd.math_device, safe_ids, cfg.kd,
                    complement=True,
                )
                loss.backward()
                opt_instruct.step()
                _log_metric(metrics_path, r, "math_to_instruct", step + 1, loss.detach().item(), opt_instruct)

            for step in range(cfg.kd.safety_steps_per_round):
                prompt = safety_stream.next()
                opt_math.zero_grad(set_to_none=True)
                loss = kd_step(
                    math_model, safety_teacher, tokenizer, prompt,
                    cfg.kd.math_device, cfg.kd.safety_teacher_device, safe_ids, cfg.kd,
                    complement=False,
                )
                loss.backward()
                opt_math.step()
                _log_metric(metrics_path, r, "safety_to_math", step + 1, loss.detach().item(), opt_math)
        else:
            # Existing baseline: safety -> Math first, then UPDATED Math -> Instruct.
            for step in range(cfg.kd.safety_steps_per_round):
                prompt = safety_stream.next()
                opt_math.zero_grad(set_to_none=True)
                loss = kd_step(
                    math_model, safety_teacher, tokenizer, prompt,
                    cfg.kd.math_device, cfg.kd.safety_teacher_device, safe_ids, cfg.kd,
                    complement=False,
                )
                loss.backward()
                opt_math.step()
                _log_metric(metrics_path, r, "safety_to_math", step + 1, loss.detach().item(), opt_math)

            math_model.eval()
            for step in range(cfg.kd.math_steps_per_round):
                prompt = math_stream.next()
                opt_instruct.zero_grad(set_to_none=True)
                loss = kd_step(
                    instruct, math_model, tokenizer, prompt,
                    cfg.kd.instruct_device, cfg.kd.math_device, safe_ids, cfg.kd,
                    complement=True,
                )
                loss.backward()
                opt_instruct.step()
                _log_metric(metrics_path, r, "math_to_instruct", step + 1, loss.detach().item(), opt_instruct)

        for name, m in (("math", math_model), ("instruct", instruct)):
            out = _save(m, tokenizer, root, name, r)
            if hub_org:
                _push(out, _hub_repo_id(hub_org, name, cfg.kd.mode, r), cfg, name, r)
        print(f"Saved round {r} models under {root / f'round_{r:02d}'}")
        print(f"Training metrics appended to {metrics_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["default", "smoke"], default="default")
    parser.add_argument("--mode", choices=list(_MODES), help="plain (no steering/localization) or steered (SafeSteer + localized KL)")
    parser.add_argument(
        "--interaction-mode", choices=list(_INTERACTION_MODES),
        help="sequential: updated Math teaches Instruct; round_frozen: Math->Instruct uses beginning-of-round Math",
    )
    parser.add_argument("--instruct-model")
    parser.add_argument("--math-model")
    parser.add_argument("--safety-data")
    parser.add_argument("--math-data")
    parser.add_argument("--safe-tokens")
    parser.add_argument("--steered-teacher")
    parser.add_argument("--output-dir")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--push-to-hub-org", metavar="ORG",
                        help="after each round, upload both models to private repos "
                             "ORG/qwen-{math,instruct}-bikd[-plain]-r<round>")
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
    if args.mode: cfg.kd.mode = args.mode
    if args.interaction_mode: cfg.kd.interaction_mode = args.interaction_mode
    # Keep plain and steered runs from sharing a metrics CSV unless a dir is given.
    cfg.kd.output_dir = args.output_dir or f"{cfg.kd.output_dir}_{cfg.kd.mode}"
    if args.rounds: cfg.kd.rounds = args.rounds
    train(cfg, hub_org=args.push_to_hub_org)


if __name__ == "__main__":
    main()