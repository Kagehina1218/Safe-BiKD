#!/usr/bin/env bash
# Run the math benchmarks (GSM8K, MATH-500) locally on a Mac (Apple Silicon, MPS) with the HF backend.
#
#   bash scripts/eval_math_mac.sh                                  # Qwen2.5-1.5B-Instruct (model B), GSM8K, all 1,319
#   LIMIT=100 bash scripts/eval_math_mac.sh                        # quick subset first (recommended)
#   MODEL=Qwen/Qwen2.5-Math-1.5B-Instruct NAME=mac_A bash scripts/eval_math_mac.sh   # model A
#   BENCHMARKS=gsm8k,math500 bash scripts/eval_math_mac.sh
#
# Env knobs: MODEL, NAME, BENCHMARKS (default gsm8k), LIMIT, BATCH (default 16), MAX_TOKENS (default 1024)
# Output: results/<NAME>/generations/*.jsonl and results/<NAME>/metrics.json
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
NAME="${NAME:-mac_$(basename "$MODEL")}"
BENCHMARKS="${BENCHMARKS:-gsm8k}"
BATCH="${BATCH:-16}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
VENV="$ROOT/.venv-mac"

if [ ! -x "$VENV/bin/python" ]; then
    echo "[mac] creating $VENV"
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch transformers accelerate datasets "math-verify[antlr4_13_2]"
fi
"$VENV/bin/python" -c "import torch; print('[mac] torch', torch.__version__, '| MPS available:', torch.backends.mps.is_available())"

OUT="results/$NAME"
LIMIT_ARG=(); [ -n "${LIMIT:-}" ] && LIMIT_ARG=(--limit "$LIMIT")
echo "[mac] generating: $MODEL on $BENCHMARKS -> $OUT"
PYTORCH_ENABLE_MPS_FALLBACK=1 "$VENV/bin/python" eval/generate.py --model "$MODEL" --out "$OUT" \
    --backend hf --benchmarks "$BENCHMARKS" --hf_batch_size "$BATCH" --max_tokens_math "$MAX_TOKENS" "${LIMIT_ARG[@]}"
"$VENV/bin/python" eval/score.py --out "$OUT" --name "$NAME"
