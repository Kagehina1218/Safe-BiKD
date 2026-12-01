#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

rm -rf checkpoints/smoke_bikd_sequential checkpoints/smoke_bikd_round_frozen

echo "=== Smoke: sequential ==="
python -m train.bidirectional_kd \
  --config smoke \
  --mode plain \
  --interaction-mode sequential \
  --rounds 1 \
  --output-dir checkpoints/smoke_bikd_sequential

echo
echo "=== Smoke: round_frozen ==="
python -m train.bidirectional_kd \
  --config smoke \
  --mode plain \
  --interaction-mode round_frozen \
  --rounds 1 \
  --output-dir checkpoints/smoke_bikd_round_frozen

echo
echo "=== Sequential metrics ==="
cat checkpoints/smoke_bikd_sequential/training_metrics.csv

echo
echo "=== Round-frozen metrics ==="
cat checkpoints/smoke_bikd_round_frozen/training_metrics.csv

echo
echo "BIDIRECTIONAL INTERACTION SMOKE TESTS COMPLETED"
