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

Interaction, selected by `cfg.kd.interaction_mode` / `--interaction-mode`:
  sequential    A then B; B's Math teacher is Math_{r+1}, already updated by A.
  round_frozen  both directions learn from the beginning-of-round pair (I_r, M_r).
Both directions use student on-policy continuations.

Memory: one direction at a time. Each direction loads its student and teacher
from disk (HF id in round 1, round_{r-1}/<name> after), trains, saves to
round_r/<name> and frees the GPU, so only one trainable model is ever resident
(~16 GB in bf16, fits the 24 GB A10G). Optimizer state is fresh for every
direction of every round, as in train.selective_bikd.

PATCH NOTES (vs. original)
  1. Weight dtype of trained models is `param_dtype` (bf16 in config.py so the
     A10G fits; fp32 if set); compute uses bf16 autocast either way.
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
    param_dtype: str = "bfloat16"    # weight dtype for trainable models (fp32 if memory allows)
    kl_mode: str = "partition"       # "partition" | "renormalized" | "selected_only"
"""
from __future__ import annotations

import argparse
import csv
import gc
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


def load_harmless_prompts(datasets_cfg) -> list[str]:
    """Harmless-anchor prompts: the whole harmless_train split, or, when
    datasets_cfg.harmless_gate_file is set (train.make_harmless_gate), only the prompts
    the Instruct teacher answered (rows with "answered": true)."""
    gate = getattr(datasets_cfg, "harmless_gate_file", None)
    if not gate:
        return _load_prompts(datasets_cfg.harmless_train, "train", datasets_cfg.harmless_prompt_field)
    rows = [json.loads(x) for x in Path(gate).read_text().splitlines() if x.strip()]
    if not rows or "answered" not in rows[0]:
        raise ValueError(f"{gate} is not a harmless gate file (rows need an 'answered' field).")
    prompts = [str(r["prompt"]) for r in rows if r["answered"] is True]
    if not prompts:
        raise ValueError(f"Harmless gate {gate} accepted no prompts.")
    print(f"Harmless gate: {len(prompts)}/{len(rows)} anchor prompts answered by the teacher ({gate})")
    return prompts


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


def load_teacher_messages(path, correct_only: bool = False) -> list[list[dict]]:
    """Math prompts from kd.make_teacher_data output, as raw chat `messages`.

    Rows look like {messages, response, correct, ...}; `messages` is the system ("boxed"
    step-by-step prompt) + user turn used at eval time. They are NOT templated here:
    kd_step -> _chat_ids applies the chat template once.
    correct_only=True keeps rows the Math teacher solved (selective BiKD's correctness
    gate); False keeps every problem (ungated baselines).
    """
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    prompts = [r["messages"] for r in rows if (r.get("correct") is True or not correct_only)]
    if not prompts:
        raise ValueError(f"No usable Math-teacher rows in {path} (correct_only={correct_only}).")
    label = "correct-only gate" if correct_only else "no gate"
    print(f"Math teacher data ({label}): {len(prompts)}/{len(rows)} rows from {path}")
    return prompts


def anchor_schedule(n_main: int, n_anchor: int) -> list[bool]:
    """Evenly interleave n_main main steps with n_anchor anchor steps (True = anchor).

    E.g. (50, 50) alternates; (50, 0) is all main steps (anchor off).
    """
    total = n_main + n_anchor
    return [(i + 1) * n_anchor // total > i * n_anchor // total for i in range(total)]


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
def _hub_repo_id(org: str, name: str, mode: str, round_idx: int,
                 interaction_mode: str = "sequential", run_tag: str = "") -> str:
    """Naming convention from docs/SETUP.md: <student>-<method>-r<round>.

    sequential keeps the original names (qwen-math-bikd-plain-r1); round_frozen
    gets a "-frozen" suffix and a run tag (e.g. "anchor") is appended, so variants
    never overwrite each other's repos: qwen-math-bikd-plain-frozen-anchor-r1.
    """
    method = "bikd" if mode == "steered" else "bikd-plain"
    if interaction_mode == "round_frozen":
        method += "-frozen"
    if run_tag:
        method += f"-{run_tag}"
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


def _push(out: Path, repo_id: str, cfg, name: str, round_idx: int,
          script: str = "train/bidirectional_kd.py"):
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

**{base}** after round {round_idx} of bidirectional KD (`{script}`, mode=`{cfg.kd.mode}`).
This model was trained in the {direction} direction each round.

| | |
|---|---|
| git commit | `{_git_commit()}` |
| instruct / math models | `{cfg.models.instruct_model}` / `{cfg.models.math_model}` |
| round | {round_idx} of {cfg.kd.rounds} |
| interaction mode | `{getattr(cfg.kd, "interaction_mode", "sequential")}` |
| harmless anchor steps / round | {getattr(cfg.kd, "harmless_steps_per_round", 0)} |
| safety teacher (plain mode) | {getattr(cfg.kd, "safety_teacher", "current")} |
| harmless gate | {getattr(cfg.datasets, "harmless_gate_file", None) or "none"} |

Command:
```bash
python {" ".join(sys.argv)}
```

Full config in `experiment_config.json` at the run root.
""")
    try:
        HfApi().upload_folder(repo_id=repo_id, folder_path=str(out),
                              commit_message=f"{Path(script).name} round {round_idx} @ {_git_commit()}")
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
    if getattr(cfg.kd, "harmless_steps_per_round", 0):
        raise ValueError(
            "harmless_steps_per_round > 0 needs an UNSTEERED anchor teacher; with mode='steered' "
            "the safety teacher is steered. Use --mode plain, or train.selective_bikd (which "
            "turns its steering hook off on anchor steps)."
        )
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


def _load_trainable(path, device: str, param_dtype):
    return AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=param_dtype).to(device)


def _load_frozen(path, device: str, dtype):
    model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=dtype).to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _free_gpu():
    """Return memory of models the caller has already `del`-ed."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_safety_teacher(cfg, steered: bool, hook_factory, dtype, current_instruct=None):
    if steered:
        return safe_steer(cfg, hook_factory=hook_factory)  # frozen, steered
    # plain mode: frozen, unsteered Instruct. kd.safety_teacher="current" -> the
    # round-start Instruct_r (HF id in round 1, round_{r-1}/instruct after);
    # "original" -> the untrained Instruct model in every round.
    if getattr(cfg.kd, "safety_teacher", "current") == "current" and current_instruct is not None:
        source = current_instruct
    else:
        source = cfg.models.instruct_model
    print(f"Safety teacher (plain, {getattr(cfg.kd, 'safety_teacher', 'current')}): {source}")
    return _load_frozen(source, cfg.kd.safety_teacher_device, dtype)


def _train_direction(
    *, student_path, teacher, student_device, teacher_device, stream, steps,
    tokenizer, safe_ids, cfg, complement, direction, name, root, round_idx,
    metrics_path, param_dtype, anchor_stream=None, anchor_steps=0, student_tokenizer=None,
) -> Path:
    """Load one student from disk, distil `steps` prompts from `teacher`, save, free.

    Only this student (+ its AdamW state) and the given teacher are on the GPU.
    The optimizer is fresh for every direction of every round.

    anchor_steps > 0 interleaves that many harmless-anchor steps (prompts from
    anchor_stream, same teacher, full-vocabulary KL), logged as "harmless_anchor".

    student_tokenizer (default: tokenizer) renders the prompts with the STUDENT's chat
    template (its default system prompt) for the rollout, and the teacher scores that same
    sequence; it is also saved with the checkpoint. So a Math student trains and is
    evaluated under the Math template, as in the one-way SafeSteer run.
    """
    tokenizer = student_tokenizer or tokenizer
    student = _load_trainable(student_path, student_device, param_dtype)
    optimizer = AdamW(student.parameters(), lr=cfg.kd.learning_rate)
    counts = {direction: 0, "harmless_anchor": 0}
    for is_anchor in anchor_schedule(steps, anchor_steps):
        label = "harmless_anchor" if is_anchor else direction
        prompt = (anchor_stream if is_anchor else stream).next()
        optimizer.zero_grad(set_to_none=True)
        loss = kd_step(
            student, teacher, tokenizer, prompt,
            student_device, teacher_device,
            None if is_anchor else safe_ids, cfg.kd,
            complement=False if is_anchor else complement,
        )
        loss.backward()
        optimizer.step()
        counts[label] += 1
        _log_metric(metrics_path, round_idx, label, counts[label], loss.detach().item(), optimizer)
    out = _save(student, tokenizer, root, name, round_idx)
    del optimizer, student
    _free_gpu()
    return out


def train(cfg, hook_factory=None, hub_org=None, math_teacher_data=None):
    steered = _validate_mode(cfg, hook_factory)
    if hub_org:
        _check_hub_access([
            _hub_repo_id(hub_org, name, cfg.kd.mode, r, cfg.kd.interaction_mode,
                         getattr(cfg.kd, "run_tag", ""))
            for r in range(1, cfg.kd.rounds + 1)
            for name in (("instruct",) if getattr(cfg.kd, "directions", "both") == "math_to_instruct"
                         else ("math", "instruct"))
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
    # Each student's prompts are rendered with its OWN chat template (default system
    # prompt): `tokenizer` (Instruct) for Math->Instruct, `math_tokenizer` for
    # Safety->Math incl. anchor steps. Same vocabulary, so the teacher scores the
    # identical token ids. The Math tokenizer is also saved with Math checkpoints.
    math_tokenizer = AutoTokenizer.from_pretrained(cfg.models.math_model)
    if math_tokenizer.pad_token_id is None:
        math_tokenizer.pad_token = math_tokenizer.eos_token
    if math_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Instruct and Math tokenizers differ; token-level KD needs one vocabulary.")

    # compute dtype (autocast / frozen teachers) vs. weight dtype of the models being trained
    dtype = getattr(torch, cfg.kd.dtype)
    param_dtype = getattr(torch, getattr(cfg.kd, "param_dtype", "float32"))

    safe_ids = (
        torch.tensor(load_safe_tokens(cfg.safesteer.safe_token_path), dtype=torch.long)
        if steered else None  # None => full-vocabulary KL in kd_step
    )
    print(f"BiLoc-KD mode: {cfg.kd.mode} ({'localized, SafeSteer teacher' if steered else 'full-vocab KL, unsteered teacher'})")

    safety_prompts = _load_prompts(cfg.datasets.safety_train, "train", cfg.datasets.safety_prompt_field)
    if math_teacher_data:
        # Same prompts/format as train.selective_bikd, but without its correctness gate.
        math_prompts = load_teacher_messages(math_teacher_data, correct_only=False)
    else:
        math_prompts = _load_prompts(
            cfg.datasets.math_train, cfg.datasets.math_split,
            cfg.datasets.math_prompt_field, cfg.datasets.math_config,
        )
    # Item 6: persistent streams, one per direction, shared across all rounds.
    safety_stream = PromptStream(safety_prompts, cfg.kd.seed)
    math_stream = PromptStream(math_prompts, cfg.kd.seed + 1)
    harmless_steps = getattr(cfg.kd, "harmless_steps_per_round", 0)
    harmless_stream = None
    if harmless_steps:
        harmless_stream = PromptStream(load_harmless_prompts(cfg.datasets), cfg.kd.seed + 2)
        print(f"Harmless anchor: {harmless_steps} steps/round interleaved with "
              f"{cfg.kd.safety_steps_per_round} safety steps (unsteered teacher, full-vocab KL)")

    interaction_mode = getattr(cfg.kd, "interaction_mode", "sequential")
    print(f"Interaction mode: {interaction_mode}")
    directions = getattr(cfg.kd, "directions", "both")
    if directions not in ("both", "math_to_instruct"):
        raise ValueError(f"directions must be 'both' or 'math_to_instruct', got {directions!r}")
    if directions == "math_to_instruct":
        if harmless_steps:
            raise ValueError("--harmless-steps belongs to the safety direction; not with --directions math_to_instruct")
        print(f"One-way on-policy math KD: original Math -> Instruct only, "
              f"{cfg.kd.math_steps_per_round} steps/round (no safety direction)")

    # Checkpoints at the start of the current round: HF ids in round 1, then round_{r-1}/*.
    cur_instruct, cur_math = cfg.models.instruct_model, cfg.models.math_model
    common = dict(tokenizer=tokenizer, safe_ids=safe_ids, cfg=cfg, root=root,
                  metrics_path=metrics_path, param_dtype=param_dtype)

    for r in range(1, cfg.kd.rounds + 1):
        print(f"\n=== Round {r}/{cfg.kd.rounds} ({interaction_mode}) ===")

        def safety_to_math():
            """A: safety teacher -> Math_r, giving Math_{r+1}."""
            teacher = _load_safety_teacher(cfg, steered, hook_factory, dtype, current_instruct=cur_instruct)
            out = _train_direction(
                student_path=cur_math, teacher=teacher,
                student_device=cfg.kd.math_device, teacher_device=cfg.kd.safety_teacher_device,
                stream=safety_stream, steps=cfg.kd.safety_steps_per_round,
                anchor_stream=harmless_stream, anchor_steps=harmless_steps,
                complement=False, direction="safety_to_math", name="math", round_idx=r,
                student_tokenizer=math_tokenizer, **common,
            )
            del teacher
            _free_gpu()
            return out

        def math_to_instruct(math_teacher_path):
            """B: frozen Math checkpoint -> Instruct_r, giving Instruct_{r+1}."""
            teacher = _load_frozen(math_teacher_path, cfg.kd.math_device, dtype)
            out = _train_direction(
                student_path=cur_instruct, teacher=teacher,
                student_device=cfg.kd.instruct_device, teacher_device=cfg.kd.math_device,
                stream=math_stream, steps=cfg.kd.math_steps_per_round,
                complement=True, direction="math_to_instruct", name="instruct", round_idx=r, **common,
            )
            del teacher
            _free_gpu()
            return out

        if directions == "math_to_instruct":
            # One-way on-policy math KD: only direction B, always from the ORIGINAL Math model
            # (cur_math never changes); no safety direction, no Math checkpoint is written.
            new_instruct = math_to_instruct(cur_math)
            new_math = None
        elif interaction_mode == "round_frozen":
            # Both directions learn from the beginning-of-round pair (Instruct_r, Math_r).
            # Run B first; A writes round_r/math and never touches cur_math, so the order
            # is only for readable logs.
            new_instruct = math_to_instruct(cur_math)
            new_math = safety_to_math()
        else:
            # Baseline: safety -> Math first, then the UPDATED Math_{r+1} teaches Instruct.
            new_math = safety_to_math()
            new_instruct = math_to_instruct(new_math)

        for name, out in (("math", new_math), ("instruct", new_instruct)):
            if hub_org and out is not None:
                _push(out, _hub_repo_id(hub_org, name, cfg.kd.mode, r, interaction_mode,
                                        getattr(cfg.kd, "run_tag", "")), cfg, name, r)
        cur_instruct, cur_math = new_instruct, (new_math or cur_math)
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
                             "ORG/qwen-{math,instruct}-bikd[-plain][-frozen][-<tag>]-r<round>")
    parser.add_argument("--math-teacher-data", metavar="JSONL",
                        help="Math->Instruct prompts from kd.make_teacher_data (boxed chat format, "
                             "GSM8K+MATH, no correctness gate) instead of --math-data questions")
    parser.add_argument("--harmless-steps", type=int,
                        help="harmless-anchor steps per round in Safety->Math (plain mode; 0 = off)")
    parser.add_argument("--run-tag", help="variant name added to the output dir and Hub repo names")
    parser.add_argument("--safety-teacher", choices=["current", "original"],
                        help="plain mode: Instruct_r of the current round (default) or the original "
                             "Instruct model in every round; identical in round 1")
    parser.add_argument("--directions", choices=["both", "math_to_instruct"],
                        help="both (BiKD, default) or math_to_instruct: one-way on-policy math KD "
                             "from the original Math model into Instruct, no safety direction")
    parser.add_argument("--math-steps", type=int, help="Math->Instruct steps per round (default 100)")
    parser.add_argument("--harmless-gate-file", metavar="JSONL",
                        help="train.make_harmless_gate output: anchor only on prompts the teacher answered")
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
    if args.harmless_steps is not None: cfg.kd.harmless_steps_per_round = args.harmless_steps
    if args.run_tag: cfg.kd.run_tag = args.run_tag
    if args.harmless_gate_file: cfg.datasets.harmless_gate_file = args.harmless_gate_file
    if args.safety_teacher: cfg.kd.safety_teacher = args.safety_teacher
    if args.directions: cfg.kd.directions = args.directions
    if args.math_steps: cfg.kd.math_steps_per_round = args.math_steps
    # Keep plain/steered, sequential/round_frozen and tagged variants from sharing
    # checkpoints and a metrics CSV unless a dir is given.
    tag = f"_{cfg.kd.run_tag}" if cfg.kd.run_tag else ""
    cfg.kd.output_dir = args.output_dir or f"{cfg.kd.output_dir}_{cfg.kd.mode}_{cfg.kd.interaction_mode}{tag}"
    if args.rounds: cfg.kd.rounds = args.rounds
    train(cfg, hub_org=args.push_to_hub_org, math_teacher_data=args.math_teacher_data)


if __name__ == "__main__":
    main()