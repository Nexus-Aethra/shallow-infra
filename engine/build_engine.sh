#!/usr/bin/env bash
# Build the Shallow Infra engine binary.
#
# Compiles every engine/*.cpp (one module per file: model_spec, gpu_hip,
# gpu_gemm_ops, gpu_qsa_*, gpu_gdn_*, gpu_vec_*, session_*, expert_*, ...) and
# links the unique shared library build/memory/libshallow_infra_memory.so.0
# (P0-1 cross-DSO singleton; new consumers use its si_* C ABI).  Legacy engine
# code still uses the deprecated VramManager C++ compatibility boundary; only
# memory/src/vram_manager.cpp and memory/src/nexusdb_adapter.cpp are compiled as compat objects (never the old
# libshallow_infra_memory.a / MemoryInstance registry).  Physical HBM allocation lives in the backend
# helper (gfx906_memory.cpp) behind gfx906_memory_abi.h; gpu_hip.cpp is only a
# thin wrapper over that ABI.
#
# Helper library resolution order:
#   1. $SHALLOW_HIP_RUNTIME
#   2. this worktree's plugin build: plugins/shallow-infra-backend-mi50/build/hip-gfx906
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
WT_HELPER_DIR="$WT_ROOT/plugins/shallow-infra-backend-mi50/build/hip-gfx906"
if [[ -n "${SHALLOW_HIP_RUNTIME:-}" ]]; then
  HIP_RT="$SHALLOW_HIP_RUNTIME"
elif [[ -f "$WT_HELPER_DIR/libshallow_infra_hip_gfx906.so" ]]; then
  HIP_RT="$WT_HELPER_DIR"
else
  HIP_RT="/home/wpp/shallow-infra-runtime/hip-gfx906"
fi
HELPER="$HIP_RT/libshallow_infra_hip_gfx906.so"
if [[ ! -f "$HELPER" ]]; then
  echo "missing gfx906 helper: $HELPER (build it with plugins/shallow-infra-backend-mi50/build_hip_gfx906.sh)" >&2
  exit 1
fi
HELPER_SYMS="$(nm -D --defined-only "$HELPER" 2>/dev/null | awk '{print $NF}')"
for sym in si_hip_gfx906_gemv_q8_0_f32 si_hip_gfx906_gemv_q4_K_f32 si_hip_gfx906_gemv_q5_K_f32 si_hip_gfx906_gemv_q6_K_f32; do
  if ! grep -qx "$sym" <<<"$HELPER_SYMS"; then
    echo "stale/incompatible gfx906 helper $HELPER: missing $sym" >&2
    exit 1
  fi
done
echo "using gfx906 helper: $HELPER"

KERNEL_INC="$WT_ROOT/plugins/shallow-infra-backend-mi50/cpp"
MODEL_SRC="$WT_ROOT/plugins/shallow-infra-model-qwen4/cpp/model"
MEM_INC="$WT_ROOT/memory/include"
# Build the unique shared shallow-infra-memory library (P0-1; no .a).
bash "$WT_ROOT/memory/build_memory.sh" "$WT_ROOT/build/memory"
MEM_LIB_DIR="$WT_ROOT/build/memory"
# Legacy C++ VramManager / VramBackendAdapter compatibility objects (deprecated; no MemoryInstance/C ABI).
g++ -O3 -fPIC -std=c++17 -I"$WT_ROOT/memory/include" \
  -c "$WT_ROOT/memory/src/vram_manager.cpp" -o "$OBJ/mem_legacy_vram_manager.o"
g++ -O3 -fPIC -std=c++17 -I"$WT_ROOT/memory/include" \
  -c "$WT_ROOT/memory/src/nexusdb_adapter.cpp" -o "$OBJ/mem_vram_adapter.o"
OBJS=()
while IFS= read -r src; do
  name="$(basename "${src%.cpp}")"
  obj="$OBJ/$name.o"
  rm -f "$obj"
  if [[ "$name" == "gpu_hip" ]]; then
    "${HIPCC:-hipcc}" -O3 -fPIC -std=c++17 -I. -I"$MODEL_SRC" -I"$MEM_INC" -I"$KERNEL_INC" -c "$src" -o "$obj"
  else
    g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -Wall -Wextra \
      -I. -I"$MODEL_SRC" -I"$MEM_INC" -I"$KERNEL_INC" -c "$src" -o "$obj"
  fi
  OBJS+=("$obj")
done < <(find "$ENG_DIR" -mindepth 2 -type f -name '*.cpp' ! -path "$ENG_DIR/tests/*" | sort)
while IFS= read -r src; do
  name="$(basename "${src%.cpp}")"
  obj="$OBJ/$name.o"
  rm -f "$obj"
  g++ -O3 -march=native -funroll-loops -fopenmp -std=c++17 -Wall -Wextra \
    -I. -I"$MODEL_SRC" -I"$MEM_INC" -I"$KERNEL_INC" -c "$src" -o "$obj"
  OBJS+=("$obj")
done < <(find "$MODEL_SRC" -type f -name 'qwen4*.cpp' | sort)
g++ -O3 -fopenmp "${OBJS[@]}" "$OBJ/mem_legacy_vram_manager.o" "$OBJ/mem_vram_adapter.o" \
    -Wl,--no-as-needed -L"$MEM_LIB_DIR" -lshallow_infra_memory \
    -L"$HIP_RT" -lshallow_infra_hip_gfx906 \
    -L"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" -lamdhip64 \
    -Wl,-rpath,"$MEM_LIB_DIR" \
    -Wl,-rpath,"$HIP_RT" \
    -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" \
    -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib64" \
    -o "$WT_ROOT/build/shallow-infra-engine"
echo "built: $WT_ROOT/build/shallow-infra-engine"