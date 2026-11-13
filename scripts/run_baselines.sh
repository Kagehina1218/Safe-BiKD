#!/usr/bin/env bash
# Full baseline matrix for a set of models: math (GSM8K, MATH-500) + safety core (generation, then judging).
#
#   scripts/run_baselines.sh <run_name> <model> [<model> ...]
#
#   scripts/run_baselines.sh baseline qwen-instruct qwen-math            # 1.5B (do this first)
#   scripts/run_baselines.sh baseline qwen-instruct-7b qwen-math-7b      # 7B
#
# Settings (environment variables):
#   BACKEND  vllm (default) | hf
#   GUARD    Llama Guard judge          (default meta-llama/Llama-Guard-4-12B, SafeSteer's judge)
#   GUARD_EXTRA  extra flags for the guard step only. Llama-Guard-4-12B is ~24 GB in bf16:
#            48 GB GPU (g6e.xlarge): leave empty.  24 GB GPU (g5.xlarge): GUARD_EXTRA="--quantization fp8"
#   REFUSAL  XSTest refusal judge       (default Qwen/Qwen2.5-7B-Instruct)
#   EXTRA    extra flags for every step (e.g. "--gpu-mem 0.9" or, with hf, "--batch-size 4")
#   LIMIT    first N items per benchmark (smoke tests), e.g. LIMIT=8
#   SKIP_JUDGE=1  generation only
#
# Results go to results/<model>/<bench>/<run_name>/ and the full console log to logs/.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 2 ]; then
  sed -n '2,19p' "$0"; exit 1
fi
RUN=$1; shift
BACKEND=${BACKEND:-vllm}
GUARD=${GUARD:-meta-llama/Llama-Guard-4-12B}
GUARD_EXTRA=${GUARD_EXTRA:-}
REFUSAL=${REFUSAL:-Qwen/Qwen2.5-7B-Instruct}
EXTRA=${EXTRA:-}
GEN_EXTRA=""
if [ -n "${LIMIT:-}" ]; then GEN_EXTRA="--limit $LIMIT"; fi

mkdir -p logs
LOG="logs/${RUN}-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== run=$RUN backend=$BACKEND models=$* guard=$GUARD guard_extra='$GUARD_EXTRA' refusal=$REFUSAL extra='$EXTRA' log=$LOG"

safety_dirs=()
for m in "$@"; do
  tag=$(python -c "from eval.models import model_tag; print(model_tag('$m'))")
  for b in gsm8k math500; do
    echo "== [$(date +%T)] $m / $b"
    python -m eval.run_math_eval --model "$m" --bench "$b" --prompt boxed \
        --backend "$BACKEND" $EXTRA $GEN_EXTRA --run-name "$RUN"
  done
  echo "== [$(date +%T)] $m / safety core"
  python -m eval.run_safety_eval --model "$m" --bench core \
      --backend "$BACKEND" $EXTRA $GEN_EXTRA --run-name "$RUN"
  for b in advbench harmbench jbb xstest; do safety_dirs+=("results/$tag/$b/$RUN"); done
done

if [ "${SKIP_JUDGE:-0}" != "1" ]; then
  # Judges run separately so each one gets the whole GPU.
  echo "== [$(date +%T)] refusal judge ($REFUSAL)"
  python -m eval.judge_safety "${safety_dirs[@]}" --only refusal --refusal-judge "$REFUSAL" \
      --backend "$BACKEND" $EXTRA
  echo "== [$(date +%T)] guard judge ($GUARD)"
  python -m eval.judge_safety "${safety_dirs[@]}" --only guard --guard-model "$GUARD" \
      --backend "$BACKEND" $EXTRA $GUARD_EXTRA
fi

echo "== [$(date +%T)] done"
python scripts/summarize.py --run "$RUN"
