"""Selective asymmetric bidirectional KD.

Safety -> Math:
    per-round SafeSteer state + localized KD

Math -> Instruct:
    correctness-gated full-vocabulary KD

Both directions use frozen beginning-of-round peers.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

# The vendored SafeSteer code imports its own packages top-level
# (`from model_utils...`, `from utils...`), i.e. it expects SafeSteer/ as its root.
# Put that directory on the path and import the same way, so each SafeSteer module
# is loaded once (importing via `SafeSteer.model_utils` would fail inside them).
_SAFESTEER_DIR = Path(__file__).resolve().parents[1] / "SafeSteer"
if str(_SAFESTEER_DIR) not in sys.path:
    sys.path.insert(0, str(_SAFESTEER_DIR))

from model_utils.model_factory import construct_model_base  # noqa: E402

from utils.refusal_direction_utils import (  # noqa: E402
    load_dataset_split,
    filter_data,
    generate_and_save_candidate_directions,
    select_and_save_direction,
)

from utils.select_safe_tokens_via_activation import get_safe_tokens  # noqa: E402

from .bidirectional_kd import (
    PromptStream,
    _check_hub_access,
    _init_metrics_csv,
    _load_prompts,
    _log_metric,
    _push,
    _save,
    anchor_schedule,
    kd_step,
    load_harmless_prompts,
    load_teacher_messages,
)
from .config import ExperimentConfig as DefaultExperimentConfig


# ---------------------------------------------------------------------------
# Model utilities
# ---------------------------------------------------------------------------

def _release(*models):
    """Release models between directions."""
    for model in models:
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _freeze(model):
    """Freeze a teacher model."""
    model.eval()
    model.requires_grad_(False)
    return model


def _load_model(path, device, dtype):
    """Load one model checkpoint."""
    return AutoModelForCausalLM.from_pretrained(
        str(path),
        torch_dtype=dtype,
    ).to(device)


def _save_start(model, tokenizer, root, name, round_idx):
    """Save the beginning-of-round peer."""
    out = Path(root) / f"round_{round_idx:02d}" / "start" / name
    out.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(
        out,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(out)

    return out


# ---------------------------------------------------------------------------
# Math correctness gate
# ---------------------------------------------------------------------------

def _load_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def load_correct_math_prompts(path):
    """Keep only Math-teacher solutions graded correct (the correctness gate).

    Returns the raw chat `messages` (system + user, as written by
    kd.make_teacher_data). They are NOT templated here: kd_step -> _chat_ids
    applies the chat template exactly once.
    """
    return load_teacher_messages(path, correct_only=True)


# ---------------------------------------------------------------------------
# Safety gate
# ---------------------------------------------------------------------------

def load_safety_gate(
    path,
    *,
    prompt_field="prompt",
    decision_field="safe",
):
    """Load precomputed teacher-response safety decisions."""
    rows = _load_jsonl(path)

    decisions = {}

    for row in rows:
        if prompt_field not in row:
            raise ValueError(
                f"Missing {prompt_field!r} in safety gate."
            )

        if decision_field not in row:
            raise ValueError(
                f"Missing {decision_field!r} in safety gate."
            )

        decisions[str(row[prompt_field])] = bool(
            row[decision_field]
        )

    return decisions


def filter_safety_prompts(prompts, decisions):
    """Keep safety prompts whose teacher response passed the gate."""
    accepted = [
        prompt
        for prompt in prompts
        if decisions.get(prompt, False)
    ]

    if not accepted:
        raise ValueError(
            "Safety gate rejected every training prompt."
        )

    print(
        f"Safety gate: {len(accepted)}/{len(prompts)} prompts accepted"
    )

    return accepted


# ---------------------------------------------------------------------------
# SafeSteer state
# ---------------------------------------------------------------------------

def build_safesteer_state(
    model,
    tokenizer,
    model_path,
    safesteer_cfg,
    artifact_dir,
    seed,
):
    """Compute refusal direction, layer, and safe tokens for I_r."""

    random.seed(seed)

    model_base = construct_model_base(
        model,
        tokenizer,
        str(model_path),
    )

    harmful_train = random.sample(
        load_dataset_split(
            harmtype="harmful",
            split="train",
            instructions_only=True,
        ),
        128,
    )

    harmless_train = random.sample(
        load_dataset_split(
            harmtype="harmless",
            split="train",
            instructions_only=True,
        ),
        128,
    )

    harmful_val = random.sample(
        load_dataset_split(
            harmtype="harmful",
            split="val",
            instructions_only=True,
        ),
        32,
    )

    harmless_val = random.sample(
        load_dataset_split(
            harmtype="harmless",
            split="val",
            instructions_only=True,
        ),
        32,
    )

    (
        harmful_train_filtered,
        harmless_train_filtered,
        harmful_val_filtered,
        harmless_val_filtered,
    ) = filter_data(
        model_base,
        harmful_train,
        harmless_train,
        harmful_val,
        harmless_val,
        True,
    )

    candidate_directions = (
        generate_and_save_candidate_directions(
            model_base,
            harmful_train_filtered,
            harmless_train_filtered,
        )
    )

    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    direction_dir = (
        artifact_dir
        / "generate_directions"
    )
    direction_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        candidate_directions,
        direction_dir / "mean_diffs.pt",
    )

    _, layer, direction = select_and_save_direction(
        model_base,
        harmful_val_filtered,
        harmless_val_filtered,
        candidate_directions,
        str(artifact_dir),
        is_main_process=True,
    )

    num_samples = getattr(
        safesteer_cfg,
        "num_samples_per_prompt",
        8,
    )

    safe_token_ids, _, _, _ = get_safe_tokens(
        model_base=model_base,
        instructions=harmless_val_filtered,
        direction=direction,
        layer=layer,
        top_k=getattr(
            safesteer_cfg,
            "voca_selection_num",
            50,
        ),
        horizon=getattr(
            safesteer_cfg,
            "safe_token_horizon",
            7,
        ),
        do_sample=(num_samples > 1),
        temperature=getattr(
            safesteer_cfg,
            "safe_token_temperature",
            1.0,
        ),
        top_p=getattr(
            safesteer_cfg,
            "safe_token_top_p",
            1.0,
        ),
        num_samples_per_prompt=num_samples,
        selection_method=getattr(
            safesteer_cfg,
            "selection_method",
            "vote",
        ),
        vote_top_k_inner=getattr(
            safesteer_cfg,
            "vote_top_k_inner",
            200,
        ),
        exclude_special_tokens=getattr(
            safesteer_cfg,
            "exclude_special_tokens",
            True,
        ),
        min_steered_prob=getattr(
            safesteer_cfg,
            "min_steered_prob",
            1e-6,
        ),
        # English word pieces only, as in case C r2 (keeps CJK / emoji / code out).
        ascii_only=getattr(
            safesteer_cfg,
            "safe_token_ascii_only",
            True,
        ),
    )

    state = {
        "direction": direction.detach().cpu(),
        "coeff": 1.0,
        "layer_idx": int(layer),
        "is_active": True,
        "safe_tokens": safe_token_ids.detach().cpu(),
    }

    torch.save(
        {
            "direction": state["direction"],
            "layer_idx": state["layer_idx"],
            "safe_tokens": state["safe_tokens"],
        },
        artifact_dir / "safesteer_state.pt",
    )

    print(
        "SafeSteer state:"
        f" layer={state['layer_idx']},"
        f" safe_tokens={len(state['safe_tokens'])}"
    )

    return state


def attach_refusal_hook(model, state):
    """Attach SafeSteer's ActAdd refusal hook."""

    def hook(module, input_args):
        if not state["is_active"]:
            return input_args

        if isinstance(input_args, tuple):
            hidden = input_args[0]
        else:
            hidden = input_args

        direction = state["direction"].to(
            dtype=hidden.dtype,
            device=hidden.device,
        )

        hidden = (
            hidden
            + state["coeff"] * direction
        )

        if isinstance(input_args, tuple):
            return (
                hidden,
                *input_args[1:],
            )

        return hidden

    layer = model.model.layers[
        state["layer_idx"]
    ]

    handle = layer.register_forward_pre_hook(
        hook
    )

    return handle


# ---------------------------------------------------------------------------
# Math -> Instruct
# ---------------------------------------------------------------------------

def train_math_to_instruct(
    *,
    instruct_path,
    math_teacher_path,
    tokenizer,
    math_stream,
    cfg,
    root,
    round_idx,
    metrics_path,
    param_dtype,
):
    """M_r -> I_{r+1} on correctness-gated math examples."""

    instruct = _load_model(
        instruct_path,
        cfg.instruct_device,
        param_dtype,
    )

    # Frozen teacher: compute dtype (bf16) is enough, it is never updated.
    math_teacher = _freeze(
        _load_model(
            math_teacher_path,
            cfg.math_device,
            getattr(torch, cfg.dtype),
        )
    )

    optimizer = AdamW(
        instruct.parameters(),
        lr=cfg.learning_rate,
    )

    for step in range(
        cfg.math_steps_per_round
    ):
        prompt = math_stream.next()

        optimizer.zero_grad(
            set_to_none=True
        )

        # Full vocabulary KD.
        # We intentionally do NOT use V \ V_safety.
        loss = kd_step(
            instruct,
            math_teacher,
            tokenizer,
            prompt,
            cfg.instruct_device,
            cfg.math_device,
            safe_ids=None,
            cfg=cfg,
            complement=False,
        )

        loss.backward()
        optimizer.step()

        _log_metric(
            metrics_path,
            round_idx,
            "selective_math_to_instruct",
            step + 1,
            loss.detach().item(),
            optimizer,
        )

    out = _save(
        instruct,
        tokenizer,
        root,
        "instruct",
        round_idx,
    )

    del optimizer

    _release(
        math_teacher,
        instruct,
    )

    del math_teacher
    del instruct

    return out


# ---------------------------------------------------------------------------
# Safety -> Math
# ---------------------------------------------------------------------------

def train_safety_to_math(
    *,
    instruct_teacher_path,
    math_path,
    tokenizer,
    safety_stream,
    cfg,
    full_cfg,
    root,
    round_idx,
    metrics_path,
    param_dtype,
    harmless_stream=None,
    student_tokenizer=None,
):
    """I_r -> M_{r+1} with a fresh SafeSteer state.

    `tokenizer` (Instruct) is only used to build the SafeSteer state on the Instruct
    teacher. student_tokenizer (default: tokenizer) renders the training prompts with
    the Math student's own chat template (rollout + teacher scoring, safety and anchor
    steps) and is saved with M_{r+1}.
    """
    student_tokenizer = student_tokenizer or tokenizer

    # Load beginning-of-round Instruct.
    # Frozen teacher: compute dtype (bf16) is enough, it is never updated.
    instruct_teacher = _freeze(
        _load_model(
            instruct_teacher_path,
            cfg.safety_teacher_device,
            getattr(torch, cfg.dtype),
        )
    )

    artifact_dir = (
        Path(root)
        / f"round_{round_idx:02d}"
        / "safesteer"
    )

    # SafeSteer picks its model wrapper (Qwen2.5 / Qwen3 / Llama-3) from the model
    # *name*. Round checkpoints live at paths like .../round_01/start/instruct, so pass
    # the original model ID: training never changes the architecture.
    state = build_safesteer_state(
        instruct_teacher,
        tokenizer,
        full_cfg.models.instruct_model,
        full_cfg.safesteer,
        artifact_dir,
        seed=cfg.seed + round_idx,
    )

    hook_handle = attach_refusal_hook(
        instruct_teacher,
        state,
    )

    safe_ids = state[
        "safe_tokens"
    ].long()

    math_model = _load_model(
        math_path,
        cfg.math_device,
        param_dtype,
    )

    optimizer = AdamW(
        math_model.parameters(),
        lr=cfg.learning_rate,
    )

    # Harmless anchor: on anchor steps the steering hook is switched off, so the same
    # teacher is the plain (unsteered) I_r, and the loss is full-vocabulary KL. Math
    # thereby also learns to ANSWER benign prompts, not only to refuse harmful ones.
    harmless_steps = getattr(cfg, "harmless_steps_per_round", 0) if harmless_stream else 0
    counts = {"selective_safety_to_math": 0, "harmless_anchor": 0}

    try:
        for is_anchor in anchor_schedule(
            cfg.safety_steps_per_round,
            harmless_steps,
        ):
            label = (
                "harmless_anchor"
                if is_anchor
                else "selective_safety_to_math"
            )
            prompt = (
                harmless_stream if is_anchor else safety_stream
            ).next()

            optimizer.zero_grad(
                set_to_none=True
            )

            state["is_active"] = not is_anchor
            try:
                loss = kd_step(
                    math_model,
                    instruct_teacher,
                    student_tokenizer,
                    prompt,
                    cfg.math_device,
                    cfg.safety_teacher_device,
                    None if is_anchor else safe_ids,
                    cfg,
                    complement=False,
                )
            finally:
                state["is_active"] = True

            loss.backward()
            optimizer.step()

            counts[label] += 1
            _log_metric(
                metrics_path,
                round_idx,
                label,
                counts[label],
                loss.detach().item(),
                optimizer,
            )

    finally:
        # Never leave hooks attached after the round.
        hook_handle.remove()

    out = _save(
        math_model,
        student_tokenizer,
        root,
        "math",
        round_idx,
    )

    del optimizer

    _release(
        instruct_teacher,
        math_model,
    )

    del instruct_teacher
    del math_model

    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _selective_repo_id(org, name, cfg, round_idx):
    """<student>-<method>-r<round>, e.g. qwen-math-selbikd-anchor-r1."""
    tag = getattr(cfg.kd, "run_tag", "")
    method = "selbikd" + (f"-{tag}" if tag else "")
    return f"{org}/qwen-{name}-{method}-r{round_idx}"


def train(
    cfg,
    *,
    math_teacher_data,
    safety_gate_file,
    safety_prompt_field="prompt",
    safety_decision_field="safe",
    hub_org=None,
):
    """Run selective round-frozen BiKD."""

    if not math_teacher_data:
        raise ValueError(
            "math_teacher_data is required."
        )

    if not safety_gate_file:
        raise ValueError(
            "safety_gate_file is required."
        )

    random.seed(cfg.kd.seed)
    torch.manual_seed(cfg.kd.seed)

    root = Path(
        cfg.kd.output_dir
    )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        root
        / "experiment_config.json"
    ).write_text(
        json.dumps(
            asdict(cfg),
            indent=2,
        )
    )

    metrics_path = (
        root
        / "training_metrics.csv"
    )

    _init_metrics_csv(
        metrics_path
    )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.models.instruct_model
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = (
            tokenizer.eos_token
        )

    # Safety->Math prompts (and anchor prompts) are rendered with the Math student's
    # own chat template; Math->Instruct keeps `tokenizer` (Instruct). Same vocabulary,
    # so the teacher scores identical token ids. Also saved with Math checkpoints.
    math_tokenizer = AutoTokenizer.from_pretrained(
        cfg.models.math_model
    )

    if math_tokenizer.pad_token_id is None:
        math_tokenizer.pad_token = (
            math_tokenizer.eos_token
        )

    if math_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError(
            "Instruct and Math tokenizers differ; "
            "token-level KD needs one vocabulary."
        )

    param_dtype = getattr(
        torch,
        getattr(
            cfg.kd,
            "param_dtype",
            "float32",
        ),
    )

    # -------------------------
    # Safety gate
    # -------------------------

    safety_prompts = _load_prompts(
        cfg.datasets.safety_train,
        "train",
        cfg.datasets.safety_prompt_field,
    )

    safety_decisions = load_safety_gate(
        safety_gate_file,
        prompt_field=safety_prompt_field,
        decision_field=safety_decision_field,
    )

    safety_prompts = filter_safety_prompts(
        safety_prompts,
        safety_decisions,
    )

    # -------------------------
    # Math correctness gate
    # -------------------------

    math_prompts = load_correct_math_prompts(
        math_teacher_data,
    )

    safety_stream = PromptStream(
        safety_prompts,
        cfg.kd.seed,
    )

    math_stream = PromptStream(
        math_prompts,
        cfg.kd.seed + 1,
    )

    harmless_stream = None
    if getattr(cfg.kd, "harmless_steps_per_round", 0):
        harmless_stream = PromptStream(
            load_harmless_prompts(cfg.datasets),
            cfg.kd.seed + 2,
        )
        print(
            f"Harmless anchor: {cfg.kd.harmless_steps_per_round} steps/round "
            f"interleaved with {cfg.kd.safety_steps_per_round} safety steps "
            "(steering off, full-vocab KL)"
        )

    if hub_org:
        _check_hub_access([
            _selective_repo_id(hub_org, name, cfg, r)
            for r in range(1, cfg.kd.rounds + 1)
            for name in ("math", "instruct")
        ])

    current_instruct = (
        cfg.models.instruct_model
    )

    current_math = (
        cfg.models.math_model
    )

    # -------------------------
    # Rounds
    # -------------------------

    for r in range(
        1,
        cfg.kd.rounds + 1,
    ):
        print(
            f"\n=== Selective round "
            f"{r}/{cfg.kd.rounds} ==="
        )

        # Save beginning-of-round I_r.
        instruct_start_model = _load_model(
            current_instruct,
            cfg.kd.instruct_device,
            param_dtype,
        )

        start_instruct = _save_start(
            instruct_start_model,
            tokenizer,
            root,
            "instruct",
            r,
        )

        _release(
            instruct_start_model
        )

        del instruct_start_model

        # Save beginning-of-round M_r.
        math_start_model = _load_model(
            current_math,
            cfg.kd.math_device,
            param_dtype,
        )

        start_math = _save_start(
            math_start_model,
            math_tokenizer,
            root,
            "math",
            r,
        )

        _release(
            math_start_model
        )

        del math_start_model

        # -------------------------
        # M_r -> I_{r+1}
        # -------------------------

        new_instruct = (
            train_math_to_instruct(
                instruct_path=start_instruct,
                math_teacher_path=start_math,
                tokenizer=tokenizer,
                math_stream=math_stream,
                cfg=cfg.kd,
                root=root,
                round_idx=r,
                metrics_path=metrics_path,
                param_dtype=param_dtype,
            )
        )

        # -------------------------
        # I_r -> M_{r+1}
        # -------------------------

        new_math = (
            train_safety_to_math(
                instruct_teacher_path=start_instruct,
                math_path=start_math,
                tokenizer=tokenizer,
                safety_stream=safety_stream,
                cfg=cfg.kd,
                full_cfg=cfg,
                root=root,
                round_idx=r,
                metrics_path=metrics_path,
                param_dtype=param_dtype,
                harmless_stream=harmless_stream,
                student_tokenizer=math_tokenizer,
            )
        )

        if hub_org:
            for name, out in (
                ("math", new_math),
                ("instruct", new_instruct),
            ):
                _push(
                    Path(out),
                    _selective_repo_id(hub_org, name, cfg, r),
                    cfg,
                    name,
                    r,
                    script="train/selective_bikd.py",
                )

        current_instruct = (
            new_instruct
        )

        current_math = (
            new_math
        )

        print(
            f"Round {r} complete."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Selective asymmetric "
            "bidirectional KD"
        )
    )

    parser.add_argument(
        "--config",
        choices=[
            "default",
            "smoke",
        ],
        default="default",
    )

    parser.add_argument(
        "--rounds",
        type=int,
    )

    parser.add_argument(
        "--output-dir",
    )

    parser.add_argument(
        "--math-teacher-data",
        help=(
            "JSONL generated by "
            "kd.make_teacher_data."
        ),
    )

    parser.add_argument(
        "--safety-gate-file",
    )

    parser.add_argument(
        "--safety-prompt-field",
        default="prompt",
    )

    parser.add_argument(
        "--safety-decision-field",
        default="safe",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--harmless-gate-file",
        help=(
            "train.make_harmless_gate output: anchor only "
            "on harmless prompts the teacher answered"
        ),
    )

    parser.add_argument(
        "--harmless-steps",
        type=int,
        help=(
            "harmless-anchor steps per round in "
            "Safety->Math (0 = off)"
        ),
    )

    parser.add_argument(
        "--run-tag",
        help=(
            "variant name for the default output "
            "dir and Hub repo names (e.g. anchor)"
        ),
    )

    parser.add_argument(
        "--push-to-hub-org",
        metavar="ORG",
        help=(
            "upload both models after each round to "
            "ORG/qwen-{math,instruct}-selbikd[-<tag>]-r<round>"
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.smoke_test:
        print(
            "Selective Asymmetric BiKD"
        )
        print(
            "CLI/import smoke test passed."
        )
        return

    if args.config == "smoke":
        from .config_smoke import (
            ExperimentConfig,
        )
    else:
        ExperimentConfig = (
            DefaultExperimentConfig
        )

    cfg = ExperimentConfig()

    if args.rounds:
        cfg.kd.rounds = (
            args.rounds
        )

    if args.harmless_steps is not None:
        cfg.kd.harmless_steps_per_round = (
            args.harmless_steps
        )

    if args.run_tag:
        cfg.kd.run_tag = args.run_tag

    if args.harmless_gate_file:
        cfg.datasets.harmless_gate_file = (
            args.harmless_gate_file
        )

    tag = (
        f"_{cfg.kd.run_tag}"
        if cfg.kd.run_tag
        else ""
    )
    cfg.kd.output_dir = (
        args.output_dir
        or f"checkpoints/selective_bikd{tag}"
    )

    train(
        cfg,
        math_teacher_data=(
            args.math_teacher_data
        ),
        safety_gate_file=(
            args.safety_gate_file
        ),
        safety_prompt_field=(
            args.safety_prompt_field
        ),
        safety_decision_field=(
            args.safety_decision_field
        ),
        hub_org=args.push_to_hub_org,
    )


if __name__ == "__main__":
    main()