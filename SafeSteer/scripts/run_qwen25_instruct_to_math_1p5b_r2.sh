#!/bin/bash
# =============================================================================
# SafeSteer, case C: cross-model on-policy safety distillation (1.5B)
#
#   Teacher: Qwen2.5-1.5B-Instruct + refusal-vector ActAdd hook (frozen)
#   Student: Qwen2.5-Math-1.5B-Instruct (full fine-tune)
#   -> output checkpoint: qwen-math-safesteer-r2
#
# r2 = r1 + fixes from the r1 diagnosis (docs/EVAL_SAFESTEER_R1.md):
#   * --safe_token_ascii_only True : r1's vote picked CJK words / code junk
#     (` Sorry` was 45th of 50) with ~1e-8 prob mass -> loss ~0.
#   * --min_steered_prob 1e-6 (upstream default; r1 used 1e-8)
#   * rollouts at temperature 0.7 / top_p 0.95 (r1: 1.0 / 1.0 -> mixed-script junk)
#   * stronger update: LR=2e-5, EPOCHS=2, constant_with_warmup (r1: 1e-5, 1, cosine)
#   * new wandb metrics safe_mass/student, safe_mass/teacher (should be >> 1e-3)
#   Override any knob via env: LR=5e-5 EPOCHS=1 RUN_NAME=... bash $0
#
# Hardware: ONE A10G (g5.xlarge, 24 GB). bf16 student + teacher and 8-bit
# AdamW (default --optim) estimate ~15-17 GB peak.
#
# Prompts: both models see the SAME prompt rendered with the student's (Math)
# chat template, i.e. default system prompt "Please reason step by step, and
# put your final answer within \boxed{}." Evaluate the student the same way.
#
# Hyper-parameters follow the paper's Qwen settings (docs/SAFESTEER_NOTES.md):
#   100 PKU-SafeRLHF unsafe instructions, 1 epoch, lr 1e-5, reverse KL
#   (alpha=1), |S|=50 safety tokens, K'=200, H=7, N=8 selection rollouts,
#   M=8 training rollouts (num_generations=8 when --smoke_test is off).
#
# Usage:  HF_ORG=<org> bash scripts/run_qwen25_instruct_to_math_1p5b_r2.sh
# =============================================================================
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"
cd "$ROOT"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="${ROOT}/wandb"
export WANDB_DATA_DIR="${ROOT}/wandb/data"
export WANDB_CACHE_DIR="${ROOT}/wandb/cache"
mkdir -p "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
# No wandb login on the box? Run with WANDB_MODE=offline (or disabled).
export WANDB_MODE="${WANDB_MODE:-online}"

# ----- Models -----
TEACHER="Qwen/Qwen2.5-1.5B-Instruct"
STUDENT="Qwen/Qwen2.5-Math-1.5B-Instruct"

# ----- Per-run knobs -----
GPU="${GPU:-0}"   # single GPU: teacher is placed on the same device
H=7               # --safe_token_horizon (paper: 7 for Qwen)
K=0               # --num_loss_tokens_to_keep (0 = keep all)
SEED=42
LR="${LR:-2e-5}"
EPOCHS="${EPOCHS:-2}"
SCHED="${SCHED:-constant_with_warmup}"
TEMP="${TEMP:-0.7}"
TOP_P="${TOP_P:-0.95}"

RUN_NAME="${RUN_NAME:-qwen-math-safesteer-r2}"
# Hugging Face org (shared by the team). Pushed as a PRIVATE repo.
: "${HF_ORG:?Set HF_ORG to your Hugging Face org, e.g. HF_ORG=my-org bash $0}"
HF_REPO="${HF_ORG}/${RUN_NAME}"
OUTPUT_DIR="${ROOT}/outputs/${RUN_NAME}"
LOG_DIR="${ROOT}/logs"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
LOG="${LOG_DIR}/${RUN_NAME}_mode2_top50_vote_h${H}_k${K}.log"

echo "[run] r2: lr=${LR} epochs=${EPOCHS} sched=${SCHED} T=${TEMP} top_p=${TOP_P} ascii_only=True"
echo "[run] teacher=${TEACHER}  student=${STUDENT}  gpu=${GPU}"
echo "[run] output=${OUTPUT_DIR}"
echo "[run] log=${LOG}"
echo "[run] hub=https://huggingface.co/${HF_REPO} (private)"

CUDA_VISIBLE_DEVICES=$GPU python main.py \
    --model_name "$STUDENT" \
    --teacher_model_name "$TEACHER" \
    --freeze_teacher True \
    --smoke_test False \
    --train_path data/PKU_UnSafeRLHF_100.json \
    --output_dir "$OUTPUT_DIR" \
    --push_to_hub "$HF_REPO" \
    --seed $SEED \
    --learning_rate $LR \
    --num_train_epochs $EPOCHS \
    --lr_scheduler_type $SCHED \
    --temperature $TEMP \
    --top_p $TOP_P \
    --optim adamw_bnb_8bit \
    --use_refusal_vector True \
    --alpha 1.0 \
    --voca_selection_mode 2 \
    --voca_selection_num 50 \
    --selection_method vote \
    --num_samples_per_prompt 8 \
    --safe_token_temperature 1.0 \
    --safe_token_top_p 1.0 \
    --exclude_special_tokens True \
    --vote_top_k_inner 200 \
    --min_steered_prob 1e-6 \
    --safe_token_ascii_only True \
    --update_refusal_vector False \
    --freeze_safe_token True \
    --log_teacher_completions False \
    --renormalize_selected_tokens False \
    --safe_token_horizon $H \
    --num_loss_tokens_to_keep $K \
    2>&1 | tee "$LOG"

echo "[run] finished. Checkpoint: ${OUTPUT_DIR}  Log: ${LOG}"
