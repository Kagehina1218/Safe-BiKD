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
