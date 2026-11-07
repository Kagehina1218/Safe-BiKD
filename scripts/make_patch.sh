#!/usr/bin/env bash
# After editing files in third_party/SafeSteer, run this to save your changes into
# patches/safesteer.patch (the only part of SafeSteer we commit).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
git -C "$ROOT/third_party/SafeSteer" diff > "$ROOT/patches/safesteer.patch"
echo "wrote patches/safesteer.patch ($(wc -l < "$ROOT/patches/safesteer.patch") lines)"
