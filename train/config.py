"""Single place to switch models, datasets, and BiLoc-KD hyperparameters."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    # Swap these two IDs (or local checkpoint paths) for 7B/other model pairs.
    instruct_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    math_model: str = "Qwen/Qwen2.5-Math-1.5B-Instruct"


@dataclass
class DatasetConfig:
    # Safety data: JSON/JSONL with an `instruction` field, matching SafeSteer.
    # Path is relative to the repo root (run as `python -m train.<script>` from there).
    safety_train: str = "SafeSteer/data/PKU_UnSafeRLHF_100.json"
    safety_prompt_field: str = "instruction"
    # Math data can be a HF dataset name or a local JSON/JSONL file.
    math_train: str = "openai/gsm8k"
    math_split: str = "train"
    math_prompt_field: str = "question"
    math_config: Optional[str] = "main"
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
    """Inputs produced/used by the SafeSteer stage.

    SafeSteer reference: https://arxiv.org/abs/2606.02530
    Official code: https://github.com/Anjingkun/SafeSteer
    """
    # NOTE: the old `enabled` flag was replaced by `KDConfig.mode`.
    safe_token_path: str = "artifacts/safesteer/safe_tokens.json"
    # Optional steered teacher checkpoint. If absent, the adapter below tells the
    # user to run the official SafeSteer implementation / provide a hook factory.
    steered_teacher_path: Optional[str] = None
    voca_selection_num: int = 50
    safe_token_horizon: int = 1
    min_steered_prob: float = 1e-6
    # Only plain English word pieces can be safe tokens (case C r2 setting,
    # SafeSteer --safe_token_ascii_only). Used by train.selective_bikd.
    safe_token_ascii_only: bool = True
    renormalize_selected_tokens: bool = False
    freeze_safe_token: bool = True


@dataclass
class KDConfig:
    # "plain":   bidirectional KD, full-vocabulary reverse KL in both directions.
    #            Safety teacher = frozen ORIGINAL (unsteered) Instruct model.
    #            No SafeSteer artifacts needed.
    # "steered": SafeSteer teacher + localized reverse KL
    #            (safety->math on S, math->instruct on V \ S).
    #            Needs safesteer.safe_token_path and a steered teacher
    #            (safesteer.steered_teacher_path or a hook_factory).
    mode: str = "plain"
    # "sequential": direction B learns from Math after direction A updates it.
    # "round_frozen": both directions learn from frozen beginning-of-round peers.
    interaction_mode: str = "sequential"
    output_dir: str = "checkpoints/biloc_kd"
    # Weight dtype of the models being trained. bf16 so selective_bikd (one student +
    # AdamW + a frozen teacher, ~16 GB) fits the 24 GB A10G on g5.xlarge; fp32 needs ~30 GB.
    param_dtype: str = "bfloat16"
    kl_mode: str = "partition"     # steered mode only: partition | renormalized | selected_only
    rounds: int = 1
    safety_steps_per_round: int = 50
    math_steps_per_round: int = 100
    learning_rate: float = 1e-5
    temperature: float = 1.0
    max_prompt_length: int = 512
    max_new_tokens: int = 128
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    # Keep False to match SafeSteer's selected-token loss convention.
    renormalize_selected_tokens: bool = False
    # AWS g5.xlarge has a single A10G (cuda:0). On a multi-GPU box, move math to cuda:1.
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