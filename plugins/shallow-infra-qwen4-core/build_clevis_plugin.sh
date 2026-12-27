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
HIP_RT="${SHALLOW_INFRA_HIP_RT_DIR:-/home/wpp/shallow-infra-runtime/hip-gfx906}"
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

# --- shallow-infra-memory (model-agnostic, backend-agnostic VramManager) ----
# Every model plugin / standalone engine links the SAME memory library; here it
# is compiled statically into the .so (PIC, hidden visibility).  EngineRuntime
# (cpp/clevis_plugin_entry.cpp) owns the VramManager instance; physical HBM
# allocation comes from the backend helper's IMemoryBackend implementation.
MEM_OBJS=()
echo "[1/3] compiling memory/src/*.cpp (shallow-infra-memory)"
for src in "$MEMORY_LIB"/src/*.cpp; do
  base="$(basename "$src" .cpp)"
  "$CXX" -std=c++17 -O3 -fPIC -fvisibility=hidden -fopenmp -Wall -Wextra \
    -I"$MEMORY_LIB/include" \
    -c "$src" -o "$OBJ_DIR/mem_${base}.o"
  MEM_OBJS+=("$OBJ_DIR/mem_${base}.o")
done

# --- Engine objects (PIC, hidden visibility so they are not exported) -------
echo "[1/3] compiling qwen4.cpp"
"$CXX" "${CPPFLAGS_COMMON[@]}" -march=native -funroll-loops -Wall -Wextra \
  -c "$ENGINE/qwen4.cpp" -o "$OBJ_DIR/qwen4.o"

echo "[2/3] compiling gpu_hip.cpp (thin C ABI + si::memory wrapper)"
"$CXX" "${CPPFLAGS_COMMON[@]}" -Wall -Wextra \
  -c "$ENGINE/gpu_hip.cpp" -o "$OBJ_DIR/gpu_hip.o"

# --- Plugin entry + link ----------------------------------------------------
echo "[3/3] compiling entry and linking plugin .so"
"$CXX" -O2 -std=c++17 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -fopenmp \
  -D__HIP_PLATFORM_AMD__ \
  -I"$ROOT/generated/cpp" -I"$ENGINE" -I"$ROCM_PATH/include" \
  -c "$ROOT/cpp/clevis_plugin_entry.cpp" -o "$OBJ_DIR/entry.o"

"$CXX" -shared -fPIC -fvisibility=hidden \
  "$OBJ_DIR/entry.o" "$OBJ_DIR/qwen4.o" "$OBJ_DIR/gpu_hip.o" "${MEM_OBJS[@]}" \
  -fopenmp -ldl \
  -L"$HIP_RT" -lshallow_infra_hip_gfx906 \
  -L"$ROCM_PATH/lib" -lamdhip64 \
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
