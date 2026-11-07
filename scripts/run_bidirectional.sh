#!/usr/bin/env bash
# Bidirectional KD between A (math specialist) and B (safe generalist).
#
#   ROUNDS=2 MATH_MODE=plain bash scripts/run_bidirectional.sh
#
# Each round r uses the models from round r-1 as teachers (both directions update "simultaneously"):
#   A_r = SafetyKD(student=A_{r-1}, teacher=B_{r-1} steered with ITS refusal direction)   [SafeSteer, peer teacher]
#   B_r = MathKD  (student=B_{r-1}, teacher=A_{r-1})                                         [MATH_MODE=plain]
#      or MathKD  (student=B_{r-1}, teacher=B_{r-1} + A_{r-1}'s verified solution in context) [MATH_MODE=tutor]
#
# Round 1 alone = the two one-directional KD results (A<-B safety, B<-A math).
# Rounds >= 2 = iterated bidirectional KD. Every model is evaluated after its round.
# The script is resumable: finished steps (final/ checkpoints, metrics.json) are skipped.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ROUNDS="${ROUNDS:-2}"
MATH_MODE="${MATH_MODE:-plain}"     # plain | tutor
TAG="${TAG:-bikd_${MATH_MODE}}"
BASE="$OUT_ROOT/$TAG"

if [ ! -f "$MATH_TRAIN_JSON" ]; then
    "$EVAL_PY" "$ROOT/scripts/prepare_math_data.py" --n "$MATH_TRAIN_N"
fi

A_prev="$MATH_MODEL"; B_prev="$SAFE_MODEL"
for r in $(seq 1 "$ROUNDS"); do
    echo "################ $TAG round $r ################"
    A_out="$BASE/round$r/A"; B_out="$BASE/round$r/B"

    # --- safety: B (steered) teaches A ---
    bash "$ROOT/scripts/train_safety.sh" "$A_prev" "$B_prev" "$A_out"

    # --- capability: A teaches B ---
    if [ "$MATH_MODE" = "tutor" ]; then
        PEER_JSON="$BASE/round$r/peer_solutions.json"
        if [ ! -f "$PEER_JSON" ]; then
            "$EVAL_PY" "$ROOT/scripts/gen_peer_solutions.py" --model "$A_prev" --data "$MATH_TRAIN_JSON" --out "$PEER_JSON"
        fi
        DATA="$PEER_JSON" bash "$ROOT/scripts/train_math.sh" "$B_prev" "$B_prev" "$B_out" peer_solution
    else
        bash "$ROOT/scripts/train_math.sh" "$B_prev" "$A_prev" "$B_out" none
    fi

    bash "$ROOT/scripts/eval_model.sh" "$A_out/final" "${TAG}_r${r}_A"
    bash "$ROOT/scripts/eval_model.sh" "$B_out/final" "${TAG}_r${r}_B"

    A_prev="$A_out/final"; B_prev="$B_out/final"
done

"$EVAL_PY" "$ROOT/eval/summarize.py" --results "$RESULTS_ROOT"
A_runs="base_A"; B_runs="base_B"
for r in $(seq 1 "$ROUNDS"); do A_runs+=",${TAG}_r${r}_A"; B_runs+=",${TAG}_r${r}_B"; done
if [ -f "$RESULTS_ROOT/base_A/metrics.json" ] && [ -f "$RESULTS_ROOT/base_B/metrics.json" ]; then
    "$EVAL_PY" "$ROOT/eval/plot_pareto.py" --results "$RESULTS_ROOT" \
        --track "Math model (A)=$A_runs" --track "Safe model (B)=$B_runs" --out "$RESULTS_ROOT/pareto_${TAG}.pdf"
fi
