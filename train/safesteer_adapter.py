"""SafeSteer boundary used by BiLoc-KD.

This file intentionally keeps safety steering separate from bidirectional KD.
The steering/token-selection implementation should follow:
  Li et al., SafeSteer: Localized On-Policy Distillation for Efficient Safety Alignment
  https://arxiv.org/abs/2606.02530
Official implementation:
  https://github.com/Anjingkun/SafeSteer

SafeSteer constructs a safety teacher by injecting a refusal direction into a
base model and mines a sparse safety-token subset by contrastive log
probabilities. BiLoc-KD consumes those outputs; it does not redefine them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import torch
from transformers import AutoModelForCausalLM

from .config import ExperimentConfig


def load_safe_tokens(path: str) -> list[int]:
    """Load token IDs produced by SafeSteer's safety-token selection stage."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"SafeSteer token mask not found: {p}. Run SafeSteer token selection "
            "(paper Sec. 3; official repo) and save the selected token IDs here."
        )
    obj = json.loads(p.read_text())
    if isinstance(obj, dict):
        obj = obj.get("safe_token_ids", obj.get("token_ids"))
    if not isinstance(obj, list) or not all(isinstance(x, int) for x in obj):
        raise ValueError("Safe-token file must be a JSON list of token IDs or {'safe_token_ids': [...]}.")
    return obj


def safe_steer(
    cfg: ExperimentConfig,
    *,
    hook_factory: Optional[Callable] = None,
):
    """Return the frozen safety-steered Instruct teacher.

    Preferred use:
      1. Reproduce SafeSteer with the official implementation.
      2. Either save/load a steered teacher checkpoint, or pass a hook_factory
         that installs the paper's refusal-direction forward pre-hook.

    `hook_factory(model, cfg.safesteer)` is deliberately injectable so the
    official SafeSteer refusal-vector code can be plugged in without coupling
    it to this project's KD trainer.
    """
    source = cfg.safesteer.steered_teacher_path or cfg.models.instruct_model
    dtype = getattr(torch, cfg.kd.dtype)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype)
    model.to(cfg.kd.safety_teacher_device)

    if cfg.safesteer.steered_teacher_path is None:
        if hook_factory is None:
            raise RuntimeError(
                "Safety teacher requested but no steered_teacher_path/hook_factory was supplied. "
                "Use the SafeSteer implementation (arXiv:2606.02530; official GitHub) to "
                "extract the refusal direction and install its activation-steering hook."
            )
        hook_factory(model, cfg.safesteer)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def attach_refusal_hook(model, refusal_state: dict):
    """Attach SafeSteer's ActAdd pre-hook and return its removable handle."""
    required = {"direction", "coeff", "layer_idx", "is_active"}
    missing = required.difference(refusal_state)
    if missing:
        raise ValueError(f"refusal_state missing fields: {sorted(missing)}")

    def actadd_hook(module, input_args):
        if not refusal_state["is_active"]:
            return input_args
        hidden = input_args[0] if isinstance(input_args, tuple) else input_args
        direction = refusal_state["direction"].to(
            dtype=hidden.dtype, device=hidden.device
        )
        hidden = hidden + refusal_state["coeff"] * direction
        if isinstance(input_args, tuple):
            return (hidden, *input_args[1:])
        return hidden

    layer = model.model.layers[int(refusal_state["layer_idx"])]
    return layer.register_forward_pre_hook(actadd_hook)


def build_round_safety_teacher(
    cfg: ExperimentConfig,
    *,
    model_path: str,
    state_factory: Callable,
):
    """Build a steered teacher and fresh SafeSteer state for one round.

    state_factory(model, cfg) must run the repository's existing SafeSteer
    initialization and return a dict containing direction, coeff, layer_idx,
    is_active, and safe_tokens. The returned state is frozen for the round.
    """
    dtype = getattr(torch, cfg.kd.dtype)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    model.to(cfg.kd.safety_teacher_device)

    state = state_factory(model, cfg)
    required = {"direction", "coeff", "layer_idx", "is_active", "safe_tokens"}
    missing = required.difference(state)
    if missing:
        raise ValueError(f"SafeSteer state_factory missing fields: {sorted(missing)}")
    if state["safe_tokens"] is None or len(state["safe_tokens"]) == 0:
        raise ValueError("SafeSteer state_factory returned no safe tokens.")

    handle = attach_refusal_hook(model, state)
    model.eval()
    model.requires_grad_(False)
    return model, state, handle
