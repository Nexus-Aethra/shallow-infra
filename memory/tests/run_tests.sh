#!/usr/bin/env bash
# CPU-only tests for shallow-infra-memory (no GPU, no lock required).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INC="$DIR/../include"
OUT="${TMPDIR:-/tmp}/si-memory-tests"
mkdir -p "$OUT"
CXX="${CXX:-g++}"
for t in test_vram_manager test_vram_residency; do
  "$CXX" -std=c++17 -O2 -Wall -Wextra -I"$INC" -I"$DIR" \
    "$DIR/../src/vram_manager.cpp" "$DIR/$t.cpp" -o "$OUT/$t"
  "$OUT/$t"
done
