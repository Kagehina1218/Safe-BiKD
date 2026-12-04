"""Smoke-test configuration for the BiKD trainers, on the real Qwen pair.

Same models as the full config (Qwen2.5-1.5B-Instruct <-> Qwen2.5-Math-1.5B-Instruct,
see eval/models.py), but with a handful of steps, short rollouts and the tiny prompt
files, the same way `kd/train_kd.py --limit 8 --max-steps 2` smoke-tests the
unidirectional KD. Runs on one GPU (AWS g5.xlarge, A10G 24 GB).

It validates code flow end to end (including SafeSteer direction / safe-token
extraction in train.selective_bikd). Its numbers mean nothing.

Memory: trainable weights are bf16 (as in config.py). Both trainers load one
direction at a time (one 1.5B student + AdamW + a frozen teacher, ~16 GB), so
they fit the 24 GB A10G.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    instruct_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    math_model: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"


@dataclass
class DatasetConfig:
    # Same PKU-SafeRLHF prompts as the full config. selective_bikd only trains on
    # prompts present in the safety gate, so `make_safety_gate --limit N` keeps it small.
    safety_train: str = "SafeSteer/data/PKU_UnSafeRLHF_100.json"
    safety_prompt_field: str = "instruction"
    # Only used by train.bidirectional_kd; selective_bikd reads --math-teacher-data.
    math_train: str = "data/smoke_math.json"
    math_split: str = "train"
    math_prompt_field: str = "question"
    math_config: Optional[str] = None
    # Harmless-anchor prompts for the Safety -> Math direction (kd.harmless_steps_per_round).
    # Everyday Alpaca-style instructions from SafeSteer's refusal-direction splits; never XSTest.
    harmless_train: str = "SafeSteer/data/refusal_direction_splits/harmless_train.json"
    harmless_prompt_field: str = "instruction"
    # Optional output of train.make_harmless_gate: when set, the anchor uses only the
    # harmless prompts the Instruct teacher actually answered (refusal judge said "not a
    # refusal"), so Math is never taught to refuse a benign request.
    harmless_gate_file: Optional[str] = None


@dataclass
class SafeSteerConfig:
    # Only used by train.bidirectional_kd --mode steered (placeholder IDs);
    # selective_bikd computes safe tokens with SafeSteer every round.
    safe_token_path: str = "data/smoke_safe_tokens.json"
    steered_teacher_path: Optional[str] = None
    voca_selection_num: int = 50
    safe_token_horizon: int = 1
    num_samples_per_prompt: int = 1
    min_steered_prob: float = 1e-6
    # Only plain English word pieces can be safe tokens (case C r2 setting,
    # SafeSteer --safe_token_ascii_only). Used by train.selective_bikd.
    safe_token_ascii_only: bool = True
    renormalize_selected_tokens: bool = False
    freeze_safe_token: bool = True


@dataclass
class KDConfig:
    mode: str = "plain"
    interaction_mode: str = "sequential"
    output_dir: str = "checkpoints/smoke_biloc_kd"
    param_dtype: str = "bfloat16"
    kl_mode: str = "partition"
    rounds: int = 1
    safety_steps_per_round: int = 2
    math_steps_per_round: int = 2
    learning_rate: float = 1e-5
    temperature: float = 1.0
    max_prompt_length: int = 256
    max_new_tokens: int = 32
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    renormalize_selected_tokens: bool = False
    instruct_device: str = "cuda:0"
    math_device: str = "cuda:0"
    safety_teacher_device: str = "cuda:0"
    dtype: str = "bfloat16"
    seed: int = 42
    # Harmless anchor: extra Safety -> Math steps on harmless prompts, interleaved with the
    # harmful ones. The teacher is the UNSTEERED Instruct model and the loss is full-vocabulary
    # reverse KL, so Math also learns to *answer* benign prompts (fixes blanket refusal).
    # 0 = off (round-1 runs).
    harmless_steps_per_round: int = 0
    # Optional name suffix for a run variant (e.g. "anchor"): goes into the default output dir
    # and the Hub repo names, so variants never overwrite each other.
    run_tag: str = ""
    # Plain mode only: which Instruct model teaches safety (and the anchor) to Math.
    # "current" = the round-start Instruct_r (true co-distillation, as in selective_bikd);
    # "original" = the untrained Instruct model in every round (behaviour before 2026-12-04).
    # Identical in round 1.
    safety_teacher: str = "current"
    # "both" = BiKD; "math_to_instruct" = one-way on-policy math KD (original Math -> Instruct).
    directions: str = "both"


@dataclass
class ExperimentConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    datasets: DatasetConfig = field(default_factory=DatasetConfig)
    safesteer: SafeSteerConfig = field(default_factory=SafeSteerConfig)
    kd: KDConfig = field(default_factory=KDConfig)
