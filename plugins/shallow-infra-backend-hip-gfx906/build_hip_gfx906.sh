#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
OUT_DIR="${1:-$ROOT/build/hip-gfx906}"
mkdir -p "$OUT_DIR"
export HIPCC="${HIPCC:-hipcc}"
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch=gfx906 \
  -o "$OUT_DIR/libshallow_infra_hip_gfx906.so" \
  "$ROOT/cpp/gfx906_hip.cpp" \
  "$ROOT/cpp/gfx906_kernels.cpp" \
  "$ROOT/cpp/gfx906_executor.cpp"
ls -lh "$OUT_DIR/libshallow_infra_hip_gfx906.so"