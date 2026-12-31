#!/usr/bin/env bash
# Build the gfx906 HIP kernel helper library (hardware/operator executor; only
# pure interface headers such as backend.hpp may be included -- NEVER link or
# embed shallow-infra-memory implementation/src, never create MemoryInstance).
# Compiles every cpp/gfx906_*.cpp source (one file per kernel family: hip probe,
# quant gemm/gemv, gdn, vec, qsa indexer, qsa attention, executor, ...).
# Do not pile new kernels into an existing file: add a new gfx906_<topic>.cpp.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
REPO="$(cd "$ROOT/../.." && pwd)"
OUT_DIR="${1:-$ROOT/build/hip-gfx906}"
mkdir -p "$OUT_DIR"
export HIPCC="${HIPCC:-hipcc}"
mapfile -t SRCS < <(find "$ROOT/cpp" -type f -name 'gfx906_*.cpp' | sort)
if [[ ${#SRCS[@]} -eq 0 ]]; then
  echo "no cpp/gfx906_*.cpp sources found under $ROOT" >&2
  exit 1
fi
"$HIPCC" -O3 -std=c++17 -fPIC -shared --offload-arch=gfx906 -I"$ROOT/cpp" -I"$REPO/memory/include" -I"$REPO/engine" \
  -o "$OUT_DIR/libshallow_infra_hip_gfx906.so" \
  "${SRCS[@]}" \
  -Wl,--wrap=hipLaunchKernel -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipMemsetAsync
ls -lh "$OUT_DIR/libshallow_infra_hip_gfx906.so"
