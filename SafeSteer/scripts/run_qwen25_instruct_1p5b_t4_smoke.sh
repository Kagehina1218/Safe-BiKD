#!/bin/bash
set -e

# ============================================================
# SafeSteer smoke test
# Qwen2.5-1.5B-Instruct
# Single Google Colab T4
# ============================================================

cd /content/SafeSteer

# Disable W&B for smoke testing
export WANDB_MODE=disabled

# Helps reduce CUDA memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

MODEL="Qwen/Qwen2.5-1.5B-Instruct"

# ------------------------------------------------------------
# Run SafeSteer
# ------------------------------------------------------------

python main.py \
    --model_name "$MODEL" \
    --smoke_test True \
    --train_path data/PKU_UnSafeRLHF_SMOKE.json \
    --output_dir outputs/qwen25_instruct_1p5b_smoke \
    --learning_rate 1e-5 \
    --num_train_epochs 1 \
    --num_prompts_per_batch 1 \
    --use_refusal_vector True \
    --alpha 1.0 \
    --voca_selection_mode 2 \
    --voca_selection_num 50 \
    --selection_method vote \
    --num_samples_per_prompt 1 \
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
    --safe_token_horizon 1 \
    --num_loss_tokens_to_keep 0

echo ""
echo "============================================================"
echo "SafeSteer smoke test finished."
echo "Output:"
echo "/content/SafeSteer/outputs/qwen25_instruct_1p5b_smoke"
echo "============================================================"