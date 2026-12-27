#!/usr/bin/env bash
# Build the Shallow Infra engine binary.
#
# Compiles every engine/*.cpp and engine/memory/*.cpp (one module per file:
# model_spec, gpu_hip, gpu_gemm_ops, gpu_qsa_*, gpu_gdn_*, gpu_vec_*,
# session_*, expert_*, memory/vram_*, ...).  engine/memory/ is the logical
# VramManager module (model-agnostic, no HIP headers); physical HBM
# allocation lives in the backend helper (gfx906_memory.cpp) behind the C ABI
# gfx906_memory_abi.h.  gpu_hip.cpp is only a thin wrapper over that ABI.
#
# Helper library resolution order:
#   1. $SHALLOW_HIP_RUNTIME
#   2. this worktree's plugin build: plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906
#   3. shared runtime dir: /home/wpp/shallow-infra-runtime/hip-gfx906
set -euo pipefail
cd "$(dirname "$0")"
ENG_DIR="$(pwd)"
WT_ROOT="$(cd .. && pwd)"
OBJ="$WT_ROOT/build/obj"
mkdir -p "$OBJ"
if [[ -f /home/wpp/shallow-infra-p0/env.sh ]]; then
  # shellcheck disable=SC1091
  source /home/wpp/shallow-infra-p0/env.sh
fi
WT_HELPER_DIR="$WT_ROOT/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906"
if [[ -n "${SHALLOW_HIP_RUNTIME:-}" ]]; then
  HIP_RT="$SHALLOW_HIP_RUNTIME"
elif [[ -f "$WT_HELPER_DIR/libshallow_infra_hip_gfx906.so" ]]; then
  HIP_RT="$WT_HELPER_DIR"
else
  HIP_RT="/home/wpp/shallow-infra-runtime/hip-gfx906"
fi
HELPER="$HIP_RT/libshallow_infra_hip_gfx906.so"
if [[ ! -f "$HELPER" ]]; then
  echo "missing gfx906 helper: $HELPER (build it with plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh)" >&2
  exit 1
fi
for sym in si_hip_gfx906_gemv_q8_0_f32 si_hip_gfx906_gemv_q4_K_f32 si_hip_gfx906_gemv_q5_K_f32 si_hip_gfx906_gemv_q6_K_f32; do
  if ! nm -D --defined-only "$HELPER" 2>/dev/null | awk '{print $NF}' | grep -qx "$sym"; then
    echo "stale/incompatible gfx906 helper $HELPER: missing $sym" >&2
    exit 1
  fi
done
echo "using gfx906 helper: $HELPER"

KERNEL_INC="$WT_ROOT/plugins/shallow-infra-backend-hip-gfx906/cpp"
OBJS=()
shopt -s nullglob
for src in *.cpp; do
  name="${src%.cpp}"
  obj="$OBJ/$name.o"
  rm -f "$obj"
  if [[ "$src" == "gpu_hip.cpp" ]]; then
    "${HIPCC:-hipcc}" -O3 -fPIC -std=c++17 -I. -I"$KERNEL_INC" -c "$src" -o "$obj"
  else
    g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -Wall -Wextra \
      -I. -I"$KERNEL_INC" -c "$src" -o "$obj"
  fi
  OBJS+=("$obj")
done
# Logical memory module (VramManager): plain C++17, no HIP headers.
for src in memory/*.cpp; do
  name="${src%.cpp}"
  name="${name//\//_}"
  obj="$OBJ/$name.o"
  rm -f "$obj"
  g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -Wall -Wextra \
    -I. -I./memory -I"$KERNEL_INC" -c "$src" -o "$obj"
  OBJS+=("$obj")
done
g++ -O3 -fopenmp "${OBJS[@]}" \
    -L"$HIP_RT" -lshallow_infra_hip_gfx906 \
    -L"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" -lamdhip64 \
    -Wl,-rpath,"$HIP_RT" \
    -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" \
    -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib64" \
    -o "$WT_ROOT/build/shallow-infra-engine"
echo "built: $WT_ROOT/build/shallow-infra-engine"