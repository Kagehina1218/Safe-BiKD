# Shared settings, sourced by the other scripts. Override any of these from the environment, e.g.
#   SAFE_MODEL=Qwen/Qwen2.5-3B-Instruct MATH_MODEL=Qwen/Qwen2.5-Math-7B-Instruct bash scripts/run_bidirectional.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAFESTEER="$ROOT/third_party/SafeSteer"
TRAIN_PY="$ROOT/.venv-train/bin/python"
EVAL_PY="$ROOT/.venv-eval/bin/python"
EVAL_BIN="$ROOT/.venv-eval/bin"

# "B" = the safe generalist, "A" = the capable math specialist.
SAFE_MODEL="${SAFE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
MATH_MODEL="${MATH_MODEL:-Qwen/Qwen2.5-Math-1.5B-Instruct}"

# Safety judge (gated on Hugging Face: request access, then `hf auth login`).
# Llama-Guard-3-1B is a cheaper fallback if the 8B does not fit next to anything else.
JUDGE_MODEL="${JUDGE_MODEL:-meta-llama/Llama-Guard-3-8B}"

REPORT_TO="${REPORT_TO:-wandb}"   # or "none"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs}"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/results}"
DATA_GEN="$ROOT/data/generated"

# GSM8K training subset for the capability (A -> B) direction.
MATH_TRAIN_N="${MATH_TRAIN_N:-1000}"
MATH_TRAIN_JSON="$DATA_GEN/gsm8k_train_${MATH_TRAIN_N}.json"

mkdir -p "$OUT_ROOT" "$RESULTS_ROOT" "$DATA_GEN" "$ROOT/logs"
export WANDB_DIR="$ROOT/wandb" WANDB_PROJECT="${WANDB_PROJECT:-10617-bikd}"
mkdir -p "$WANDB_DIR"
