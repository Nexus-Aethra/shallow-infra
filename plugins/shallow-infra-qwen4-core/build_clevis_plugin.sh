#!/usr/bin/env bash
# Build the pure-C++17 shallow-infra-qwen4-core Clevis plugin.
#
# Unlike the backend plugin (which only dlopen()s the HIP helper), this plugin
# statically embeds the self-developed Qwen4 engine objects (qwen4.cpp +
# gpu_hip.cpp) and links the HIP helper + amdhip64 directly.  No ggml/llama.cpp,
# no Rust toolchain is required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ROOT/../.." && pwd)"
ENGINE="$REPO/engine"
OUT_DIR="${1:-$ROOT/build/clevis-plugin}"
OBJ_DIR="$OUT_DIR/obj"
mkdir -p "$OBJ_DIR"

# --- ROCm / HIP environment -------------------------------------------------
if ! command -v hipcc >/dev/null 2>&1 && [[ -f /home/wpp/shallow-infra-p0/env.sh ]]; then
  # shellcheck disable=SC1091
  source /home/wpp/shallow-infra-p0/env.sh
fi
ROCM_PATH="${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}"
WT_HELPER="$REPO/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906"
if [[ ! -f "$WT_HELPER/libshallow_infra_hip_gfx906.so" ]]; then
  bash "$REPO/plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh" "$WT_HELPER"
fi
HIP_RT="${SHALLOW_INFRA_HIP_RT_DIR:-$WT_HELPER}"
HIPCC="${HIPCC:-hipcc}"
CXX="${CXX:-g++}"

# --- Regenerate the C++ SDK header when a Clevis CLI is available ----------
CLEVIS_CLI="${CLEVIS_CLI:-}"
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(command -v clevis || true)"
fi
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(find "${CLEVIS_REPO:-/home/wpp/nexus/clevis}" -path '*/target/release/clevis' -type f -perm -u+x 2>/dev/null | head -1 || true)"
fi
if [[ -n "$CLEVIS_CLI" && -x "$CLEVIS_CLI" ]]; then
  TMP_SDK="$(mktemp -d)"
  trap 'rm -rf "$TMP_SDK"' EXIT
  "$CLEVIS_CLI" sdk generate "$ROOT" --lang cpp --mode server --out "$TMP_SDK" >/dev/null
  cp "$TMP_SDK/include/shallow_infra_qwen4_core.hpp" "$ROOT/generated/cpp/"
  echo "regenerated SDK header via $CLEVIS_CLI"
else
  echo "note: no Clevis CLI found; using checked-in SDK header" >&2
fi

KERNEL_INC="$REPO/plugins/shallow-infra-backend-hip-gfx906/cpp"
MEMORY_LIB="$REPO/memory"
CPPFLAGS_COMMON=(-std=c++17 -O3 -fPIC -fvisibility=hidden -fopenmp -I"$ENGINE" -I"$MEMORY_LIB/include" -I"$KERNEL_INC" -I"$ROCM_PATH/include")

# --- shallow-infra-memory (P0-1 cross-DSO singleton) ------------------------
# Architecture: this is the ONE engine plugin that embeds the engine
# composition root; the engine/host is the only memory-service owner.  Model
# sub-plugins and backend/operator plugins are executors and MUST NEVER embed a
# memory library, instantiate MemoryInstance/VramManager or call create/destroy.
# NEVER embed libshallow_infra_memory.a / MemoryInstance / C ABI registry here:
# build and dynamic-link the unique shared library
# build/memory/libshallow_infra_memory.so.0; its si_* C ABI / injected handles
# are the cross-DSO surface.  Legacy EngineRuntime still uses the deprecated
# C++ VramManager compatibility boundary, so only memory/src/vram_manager.cpp
# is compiled as a hidden compat object (no instance.cpp / c_api_*.cpp /
# adapters); full conversion to si_* C ABI is stage 4.
MEM_OBJS=()
echo "[1/3] building unique shared memory lib + legacy VramManager compat object"
bash "$REPO/memory/build_memory.sh" "$REPO/build/memory"
MEM_SO_DIR="$REPO/build/memory"
"$CXX" -std=c++17 -O3 -fPIC -fvisibility=hidden -fopenmp -Wall -Wextra \
  -I"$MEMORY_LIB/include" \
  -c "$MEMORY_LIB/src/vram_manager.cpp" -o "$OBJ_DIR/mem_legacy_vram_manager.o"
MEM_OBJS+=("$OBJ_DIR/mem_legacy_vram_manager.o")

# --- Engine objects (PIC, hidden visibility so they are not exported) -------
# Compile the same engine translation units as the standalone binary except
# main.cpp.  EngineRuntime is the shared composition root; W1-W4 modules are
# linked into the plugin so it owns one VramManager handle.
echo "[2/3] compiling engine/*.cpp (except main.cpp)"
ENGINE_OBJS=()
shopt -s nullglob
for src in "$ENGINE"/*.cpp; do
  base="$(basename "$src" .cpp)"
  if [[ "$base" == "main" ]]; then
    continue
  fi
  obj="$OBJ_DIR/eng_${base}.o"
  "$CXX" "${CPPFLAGS_COMMON[@]}" -march=native -funroll-loops -Wall -Wextra -Wno-error \
    -c "$src" -o "$obj"
  ENGINE_OBJS+=("$obj")
done

# --- Plugin entry + link ----------------------------------------------------
echo "[3/3] compiling entry and linking plugin .so"
"$CXX" -O2 -std=c++17 -Wall -Wextra -Wno-error -fPIC -fvisibility=hidden -fopenmp \
  -D__HIP_PLATFORM_AMD__ \
  -I"$ROOT/generated/cpp" -I"$ENGINE" -I"$MEMORY_LIB/include" -I"$KERNEL_INC" \
  -I"$ROCM_PATH/include" \
  -c "$ROOT/cpp/clevis_plugin_entry.cpp" -o "$OBJ_DIR/entry.o"

"$CXX" -shared -fPIC -fvisibility=hidden \
  "$OBJ_DIR/entry.o" "${ENGINE_OBJS[@]}" "${MEM_OBJS[@]}" \
  -fopenmp -ldl \
  -Wl,--no-as-needed -L"$MEM_SO_DIR" -lshallow_infra_memory \
  -L"$HIP_RT" -lshallow_infra_hip_gfx906 \
  -L"$ROCM_PATH/lib" -lamdhip64 \
  -Wl,-rpath,"$MEM_SO_DIR" \
  -Wl,-rpath,"$HIP_RT" \
  -Wl,-rpath,"$ROCM_PATH/lib" \
  -Wl,-rpath,"$ROCM_PATH/lib64" \
  -o "$OUT_DIR/libclevis_shallow_infra_qwen4_core.so"

echo "----"
ls -lh "$OUT_DIR/libclevis_shallow_infra_qwen4_core.so"
echo "exported symbols (should be only the two C entry points):"
nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_qwen4_core.so" | grep -E ' T ' || true
echo "NEEDED:"
readelf -d "$OUT_DIR/libclevis_shallow_infra_qwen4_core.so" | grep NEEDED || true
