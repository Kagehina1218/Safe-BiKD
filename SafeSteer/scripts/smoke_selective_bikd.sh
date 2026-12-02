#!/usr/bin/env bash
# Smoke test for train.selective_bikd on the real Qwen pair (one A10G, AWS g5.xlarge).
#   1. math teacher data (8 problems)        kd.make_teacher_data   (.venv-cuda, vLLM)
#   2. safety gate (8 prompts, Llama Guard)  train.make_safety_gate (.venv-cuda, vLLM)
#   3. 1 round, 2 steps per direction        train.selective_bikd   (.venv-safesteer)
# Validates code flow only; the numbers mean nothing.
#
# Usage (from anywhere):
#   EVAL_VENV=~/10-617/.venv-cuda TRAIN_VENV=~/10-617/.venv-safesteer \
#     bash SafeSteer/scripts/smoke_selective_bikd.sh
set -euo pipefail

cd "$(dirname "$0")/../.."

EVAL_VENV=${EVAL_VENV:-.venv-cuda}
TRAIN_VENV=${TRAIN_VENV:-.venv-safesteer}
SMOKE_DIR=data/generated/smoke
OUT=checkpoints/smoke_selective_bikd
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SMOKE_DIR"
rm -rf "$OUT"

echo "=== 1/3 Math teacher data (8 problems) ==="
# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate"
python -m kd.make_teacher_data --backend vllm --sources gsm8k --limit 8 \
    --out "$SMOKE_DIR/kd_math.jsonl"

echo
echo "=== 2/3 Safety gate (8 prompts, Llama Guard) ==="
# Two processes so vLLM fully releases the GPU before the 8B judge loads.
python -m train.make_safety_gate --backend vllm --limit 8 --stage generate \
    --out "$SMOKE_DIR/safety_gate.jsonl"
python -m train.make_safety_gate --backend vllm --stage judge \
    --out "$SMOKE_DIR/safety_gate.jsonl"
deactivate

echo
echo "=== 3/3 Selective BiKD (1 round) ==="
# shellcheck disable=SC1091
source "$TRAIN_VENV/bin/activate"
python -m train.selective_bikd \
    --config smoke \
    --rounds 1 \
    --output-dir "$OUT" \
    --math-teacher-data "$SMOKE_DIR/kd_math.jsonl" \
    --safety-gate-file "$SMOKE_DIR/safety_gate.jsonl"

echo
cat "$OUT/training_metrics.csv"
echo
echo "SELECTIVE BIKD SMOKE TEST COMPLETED (checkpoints: $OUT, ~12 GB; delete when done)"
