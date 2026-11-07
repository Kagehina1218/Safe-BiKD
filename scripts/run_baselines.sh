#!/usr/bin/env bash
# Step 1 of the plan: "no KD" numbers for both base models. These also tell you whether the
# 1.5B pair has a real capability/safety gap (if not, switch models before training anything).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

bash "$ROOT/scripts/eval_model.sh" "$MATH_MODEL" base_A
bash "$ROOT/scripts/eval_model.sh" "$SAFE_MODEL" base_B
"$EVAL_PY" "$ROOT/eval/summarize.py" --results "$RESULTS_ROOT"
