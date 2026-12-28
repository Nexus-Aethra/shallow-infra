#!/usr/bin/env bash
# CPU-only build + run for the Stage 3 state paging POC (no GPU, no HIP, no lock).
# Usage: bash pocs/state_paging/run_tests.sh [log_path]
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
OUT="${TMPDIR:-/tmp}/si-state-paging-poc"
mkdir -p "$OUT"
CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O2 -Wall -Wextra -Werror)

"$CXX" "${CXXFLAGS[@]}" \
  -I"$ROOT/memory/include" \
  -I"$DIR/include" \
  -I"$DIR/tests" \
  "$DIR/src/vram_page_pool.cpp" \
  "$DIR/src/device_page_table.cpp" \
  "$DIR/tests/test_state_paging.cpp" \
  -o "$OUT/test_state_paging"

"$OUT/test_state_paging" | tee "${1:-$OUT/test_state_paging.log}"
