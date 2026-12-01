"""CPU-only smoke-test configuration for the BiLoc-KD pipeline.

This configuration validates code flow only. It does NOT reproduce SafeSteer
or provide meaningful safety/math results.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    instruct_model: str = "sshleifer/tiny-gpt2"
    math_model: str = "sshleifer/tiny-gpt2"


@dataclass
class DatasetConfig:
    # Local tiny fixtures: no dataset download is needed after model download.
    safety_train: str = "data/smoke_safety.json"
    safety_prompt_field: str = "instruction"
    math_train: str = "data/smoke_math.json"
    math_split: str = "train"
    math_prompt_field: str = "question"
    math_config: Optional[str] = None


@dataclass
class SafeSteerConfig:
    # NOTE: the old `enabled` flag was replaced by `KDConfig.mode`.
    safe_token_path: str = "data/smoke_safe_tokens.json"
    steered_teacher_path: Optional[str] = None
    voca_selection_num: int = 5
    safe_token_horizon: int = 1
    min_steered_prob: float = 1e-6
    renormalize_selected_tokens: bool = False
    freeze_safe_token: bool = True


@dataclass
class KDConfig:
    mode: str = "plain"  # "plain" (full-vocab KD, no steering) or "steered"
    interaction_mode: str = "sequential"
    output_dir: str = "checkpoints/smoke_biloc_kd"
    param_dtype: str = "float32"
    kl_mode: str = "partition"
    rounds: int = 1
    safety_steps_per_round: int = 1
    math_steps_per_round: int = 1
    learning_rate: float = 1e-4
    temperature: float = 1.0
    max_prompt_length: int = 64
    max_new_tokens: int = 4
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    renormalize_selected_tokens: bool = False
    instruct_device: str = "cpu"
    math_device: str = "cpu"
    safety_teacher_device: str = "cpu"
    dtype: str = "float32"
    seed: int = 42


@dataclass
class ExperimentConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    datasets: DatasetConfig = field(default_factory=DatasetConfig)
    safesteer: SafeSteerConfig = field(default_factory=SafeSteerConfig)
    kd: KDConfig = field(default_factory=KDConfig)