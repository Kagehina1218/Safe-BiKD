#!/usr/bin/env bash
# Capability direction: the Student is trained on its own GSM8K rollouts toward the Teacher's
# full-vocabulary next-token distribution (reverse KL, no steering).
#
#   bash scripts/train_math.sh STUDENT TEACHER OUT_DIR CONTEXT [extra main.py args...]
#
#   CONTEXT=none           plain on-policy KD:   Teacher = math model, same prompt as Student
#   CONTEXT=peer_solution  Be My Tutor-style:    Teacher = usually the Student itself, but its prompt also
#                                                contains a verified-correct solution from the math peer.
#                                                Needs DATA=<json with peer_solution> (scripts/gen_peer_solutions.py)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

STUDENT="$1"; TEACHER="$2"; OUT="$3"; CONTEXT="${4:-none}"; shift 4 || shift $#
DATA="${DATA:-$MATH_TRAIN_JSON}"

if [ -f "$OUT/final/config.json" ]; then
    echo "[train_math] $OUT/final exists, skipping"; exit 0
fi
if [ ! -f "$DATA" ]; then
    echo "[train_math] $DATA not found: run scripts/prepare_math_data.py first" >&2; exit 1
fi
mkdir -p "$OUT"

cd "$SAFESTEER"
"$TRAIN_PY" main.py \
    --task math \
    --math_teacher_context "$CONTEXT" \
    --model_name "$STUDENT" \
    --teacher_model_name "$TEACHER" \
    --output_dir "$OUT" \
    --train_path "$DATA" \
    --learning_rate "${LR:-2e-6}" \
    --num_train_epochs 1 \
    --num_prompts_per_batch 32 \
    --num_generations "${NUM_GEN:-4}" \
    --max_completion_length 512 \
    --use_refusal_vector False \
    --update_refusal_vector False \
    --voca_selection_mode 0 \
    --alpha 1.0 \
    --freeze_teacher True \
    --report_to "$REPORT_TO" \
    "$@" 2>&1 | tee "$OUT/train.log"
