#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$REPO_ROOT"

echo "Repo root: $REPO_ROOT"
echo "Python: $(which python)"

echo "=== Smoke: sequential ==="

python -m train.bidirectional_kd \
  --config smoke \
  --mode plain \
  --interaction-mode sequential \
  --rounds 1 \
  --output-dir checkpoints/smoke_bikd_sequential

echo
echo "=== Smoke: round-frozen ==="

python -m train.bidirectional_kd \
  --config smoke \
  --mode plain \
  --interaction-mode round_frozen \
  --rounds 1 \
  --output-dir checkpoints/smoke_bikd_round_frozen
echo
echo "=== BIDIRECTIONAL INTERACTION SMOKE TESTS COMPLETED ==="
