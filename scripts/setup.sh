#!/usr/bin/env bash
# =============================================================================
# One-time setup on a Linux GPU box (e.g. AWS g5.xlarge / g6.xlarge, Ubuntu 22.04+, Python >= 3.10).
#
#   bash scripts/setup.sh            # everything
#   bash scripts/setup.sh train      # only the training env
#   bash scripts/setup.sh eval       # only the evaluation env
#
# Creates two virtualenvs because vLLM and SafeSteer pin different library versions:
#   .venv-train : SafeSteer trainer (TRL 0.24 / transformers 4.57, from upstream requirements.txt)
#   .venv-eval  : vLLM + lm-evaluation-harness + math-verify
# and clones SafeSteer at a pinned commit into third_party/SafeSteer, then applies
# patches/safesteer.patch (our bidirectional-KD changes).
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"
PY="${PYTHON:-python3}"

SAFESTEER_URL="https://github.com/Anjingkun/SafeSteer.git"
SAFESTEER_COMMIT="d9f7822d2adeddc042a8607817bacd81f877a806"

# ---------------- 1. SafeSteer (pinned) + our patch ----------------
if [ ! -d third_party/SafeSteer/.git ]; then
    echo "[setup] cloning SafeSteer @ ${SAFESTEER_COMMIT:0:7}"
    mkdir -p third_party
    git clone -q "$SAFESTEER_URL" third_party/SafeSteer
    git -C third_party/SafeSteer checkout -q "$SAFESTEER_COMMIT"
fi
if git -C third_party/SafeSteer apply --check "$ROOT/patches/safesteer.patch" 2>/dev/null; then
    git -C third_party/SafeSteer apply "$ROOT/patches/safesteer.patch"
    echo "[setup] applied patches/safesteer.patch"
elif git -C third_party/SafeSteer apply --reverse --check "$ROOT/patches/safesteer.patch" 2>/dev/null; then
    echo "[setup] patch already applied"
else
    echo "[setup] ERROR: patches/safesteer.patch does not apply cleanly to third_party/SafeSteer." >&2
    echo "        If you edited files there, regenerate the patch with scripts/make_patch.sh" >&2
    exit 1
fi

# ---------------- 2. Training env ----------------
if [[ "$WHAT" == "all" || "$WHAT" == "train" ]]; then
    echo "[setup] creating .venv-train"
    $PY -m venv .venv-train
    .venv-train/bin/pip install -q --upgrade pip
    # SafeSteer assumes torch is pre-installed; 2.8 matches transformers 4.57 / TRL 0.24.
    .venv-train/bin/pip install -q "torch==2.8.0"
    .venv-train/bin/pip install -q -r third_party/SafeSteer/requirements.txt
    # einops is imported by SafeSteer but missing from its requirements.txt
    .venv-train/bin/pip install -q einops
    .venv-train/bin/python -c "import torch, trl, transformers; print('[setup] train env OK: torch', torch.__version__, 'trl', trl.__version__, 'cuda', torch.cuda.is_available())"
fi

# ---------------- 3. Eval env ----------------
if [[ "$WHAT" == "all" || "$WHAT" == "eval" ]]; then
    echo "[setup] creating .venv-eval"
    $PY -m venv .venv-eval
    .venv-eval/bin/pip install -q --upgrade pip
    # Versions known to work together in late 2025; bump if pip cannot resolve them.
    .venv-eval/bin/pip install -q "vllm==0.11.0" "lm_eval[ifeval]==0.4.9" "math-verify[antlr4_13_2]" \
        datasets pandas matplotlib
    .venv-eval/bin/python -c "import vllm, lm_eval; print('[setup] eval env OK: vllm', vllm.__version__)"
fi

cat <<'EOF'

[setup] done. Next:
  1. hf auth login  (or: huggingface-cli login)  # needed for Llama-Guard (gated: request access on its HF page first)
  2. wandb login               # optional; or pass REPORT_TO=none to the train scripts
  3. bash scripts/run_baselines.sh   # no-KD numbers for both models
EOF
