#!/usr/bin/env bash
# Safety direction (SafeSteer): the Student learns to refuse from a refusal-direction-steered Teacher,
# with the reverse-KL restricted to the ~50 selected "safety tokens".
#
#   bash scripts/train_safety.sh STUDENT TEACHER OUT_DIR [extra main.py args...]
#
#   STUDENT == TEACHER  -> original SafeSteer (self-distillation; use this to reproduce the paper)
#   STUDENT != TEACHER  -> peer KD: the safe model (steered) teaches the math model
#
# Hyperparameters follow the paper's Qwen setting (scripts/run_qwen25_7b.sh upstream):
# lr 1e-5, 1 epoch, 4 prompts x 8 rollouts per step, horizon H=7, top-50 voted safety tokens.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

STUDENT="$1"; TEACHER="$2"; OUT="$3"; shift 3

if [ -f "$OUT/final/config.json" ]; then
    echo "[train_safety] $OUT/final exists, skipping"; exit 0
fi
mkdir -p "$OUT"

cd "$SAFESTEER"
"$TRAIN_PY" main.py \
    --task safety \
    --model_name "$STUDENT" \
    --teacher_model_name "$TEACHER" \
    --output_dir "$OUT" \
    --train_path "$SAFESTEER/data/PKU_UnSafeRLHF_100.json" \
    --learning_rate "${LR:-1e-5}" \
    --num_train_epochs 1 \
    --num_prompts_per_batch 32 \
    --num_generations 8 \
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
    --min_steered_prob 1e-8 \
    --freeze_teacher True \
    --update_refusal_vector False \
    --freeze_safe_token True \
    --log_teacher_completions False \
    --renormalize_selected_tokens False \
    --safe_token_horizon 7 \
    --num_loss_tokens_to_keep 0 \
    --report_to "$REPORT_TO" \
    "$@" 2>&1 | tee "$OUT/train.log"
