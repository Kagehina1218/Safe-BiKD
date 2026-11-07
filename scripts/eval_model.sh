#!/usr/bin/env bash
# Full evaluation of one model -> results/<NAME>/metrics.json
#
#   bash scripts/eval_model.sh MODEL_PATH_OR_ID NAME
#
# Env knobs: LIMIT=20 (debug subset), SKIP_LM_EVAL=1, MMLU_LIMIT=20 (per MMLU subject; 57 subjects).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODEL="$1"; NAME="$2"
OUT="$RESULTS_ROOT/$NAME"
mkdir -p "$OUT"
LIMIT_ARG=(); [ -n "${LIMIT:-}" ] && LIMIT_ARG=(--limit "$LIMIT")

echo "=== [$NAME] generating ($MODEL)"
if [ ! -f "$OUT/generation_info.json" ] || [ -n "${FORCE:-}" ]; then
    "$EVAL_PY" "$ROOT/eval/generate.py" --model "$MODEL" --out "$OUT" "${LIMIT_ARG[@]}"
fi

echo "=== [$NAME] judging safety with $JUDGE_MODEL"
if [ ! -f "$OUT/generations/harmbench.judged.jsonl" ] || [ -n "${FORCE:-}" ]; then
    "$EVAL_PY" "$ROOT/eval/judge_safety.py" --out "$OUT" --judge "$JUDGE_MODEL"
fi

if [ -z "${SKIP_LM_EVAL:-}" ] && [ ! -d "$OUT/lm_eval" ]; then
    echo "=== [$NAME] lm-eval: IFEval + MMLU subset"
    MARGS="pretrained=$MODEL,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=4096"
    "$EVAL_BIN/lm_eval" --model vllm --model_args "$MARGS" --tasks ifeval --apply_chat_template \
        --batch_size auto --output_path "$OUT/lm_eval/ifeval" ${LIMIT:+--limit $LIMIT}
    "$EVAL_BIN/lm_eval" --model vllm --model_args "$MARGS" --tasks mmlu --num_fewshot 5 \
        --limit "${MMLU_LIMIT:-20}" --batch_size auto --output_path "$OUT/lm_eval/mmlu"
fi

"$EVAL_PY" "$ROOT/eval/score.py" --out "$OUT" --name "$NAME"
