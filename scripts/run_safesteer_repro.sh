#!/usr/bin/env bash
# Step 2 of the plan: reproduce SafeSteer (self-distillation: Teacher = steered copy of the Student).
# Running it on both models also gives the "self-SafeSteer" baseline that peer KD must beat.
#   WHICH=B bash scripts/run_safesteer_repro.sh   # only the safe model (cheapest sanity check)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
WHICH="${WHICH:-AB}"

if [[ "$WHICH" == *B* ]]; then
    bash "$ROOT/scripts/train_safety.sh" "$SAFE_MODEL" "$SAFE_MODEL" "$OUT_ROOT/safesteer_self/B"
    bash "$ROOT/scripts/eval_model.sh" "$OUT_ROOT/safesteer_self/B/final" selfsteer_B
fi
if [[ "$WHICH" == *A* ]]; then
    bash "$ROOT/scripts/train_safety.sh" "$MATH_MODEL" "$MATH_MODEL" "$OUT_ROOT/safesteer_self/A"
    bash "$ROOT/scripts/eval_model.sh" "$OUT_ROOT/safesteer_self/A/final" selfsteer_A
fi
"$EVAL_PY" "$ROOT/eval/summarize.py" --results "$RESULTS_ROOT"
