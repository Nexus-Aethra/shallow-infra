#!/usr/bin/env bash
# ============================================================================
# W2 QSA indexer + paged attention — MI50/gfx906 oracle test runner.
#
# What it does:
#   1. builds the gfx906 HIP helper .so (all cpp/gfx906_*.cpp, incl. QSA);
#   2. compiles engine/gpu/gpu_hip.cpp with hipcc into gpu_hip.o (frozen W1 file,
#      only compiled, never modified);
#   3. compiles the two W2 g++ test binaries (-Wall -Wextra) against the
#      engine wrappers + model_spec.cpp + helper .so + libamdhip64;
#   4. runs both binaries under the shared GPU flock (serial with other
#      packages), from engine/ so ../configs/*.json resolve;
#   5. confirms post-run cleanup: no KFD PIDs, no shallow-infra-engine, 8080 free.
#
# VRAM budget is the physical 16GB MI50 (rocm-smi --showmeminfo vram total =
# 17163091968 B = 15.984 GiB; ~15.49 GiB free).  Production allocation goes
# through the frozen si::VramManager (only vram_manager_hip.cpp calls
# hipMalloc/hipFree/hipMemGetInfo); W2 code and tests never call those.
# The "MI50 32GB" string in --showproductname is an ROCm SKU label misreport
# and is deliberately never used as a budget.
#
# Env knobs:
#   SKIP_HELPER=1  reuse the existing helper .so (skip hipcc helper rebuild)
#   SKIP_RUN=1     only compile, do not take the GPU lock / run tests
#
# Test binaries/objects go to <worktree>/build/w2-test/ (gitignored).
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # engine/tests
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WT_DIR="$(cd "$ENGINE_DIR/.." && pwd)"
PLUGIN_DIR="$WT_DIR/plugins/shallow-infra-backend-mi50"
HELPER_DIR="$PLUGIN_DIR/build/hip-gfx906"
HELPER_LIB="$HELPER_DIR/libshallow_infra_hip_gfx906.so"
BUILD_DIR="$WT_DIR/build/w2-test"
LOCK="/home/wpp/si-wt/.gpu_test.lock"

P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
: "${ROCM_PATH:?ROCM_PATH is not set; source $P0_ENV first}"
mkdir -p "$BUILD_DIR"

echo "== [env] ROCM_PATH=$ROCM_PATH"
if command -v rocm-smi >/dev/null 2>&1; then
  echo "== [env] VRAM (authoritative, bytes; 16GB-class MI50):"
  rocm-smi --showmeminfo vram 2>/dev/null | grep -E "VRAM" || true
fi

# ---------------------------------------------------------------------------
# 1) helper .so (gfx906_*.cpp glob includes gfx906_qsa_*.cpp)
# ---------------------------------------------------------------------------
if [[ "${SKIP_HELPER:-0}" != "1" ]]; then
  echo "== [build] HIP helper .so"
  bash "$PLUGIN_DIR/build_hip_gfx906.sh"
fi
if [[ ! -f "$HELPER_LIB" ]]; then
  echo "ERROR: missing helper library: $HELPER_LIB" >&2
  exit 1
fi

cd "$ENGINE_DIR"

# ---------------------------------------------------------------------------
# 1b) VramManager sources + include dir (forward-compat with W1/main branch).
# The physical HBM/stream/event/copy backend lives in the helper
# gfx906_memory.cpp behind gfx906_memory_abi.h (already in the helper .so);
# only the logical manager differs by layout:
#   * 4adb349 (latest): TOP-LEVEL standalone, model/backend-agnostic lib
#       <wt>/memory/src/vram_manager.cpp, headers <wt>/memory/include
#       (namespace si::memory; optionally `bash memory/build_memory.sh` and
#        link libshallow_infra_memory.a instead of compiling the src);
#   * 553e04e: engine/memory/vram_manager.cpp + vram_platform_helper.cpp;
#   * 33fa4bc: engine/vram_manager.cpp + vram_manager_hip.cpp.
# The W2 baseline (8422c38) has none -> VM_OBJS/VM_INCLUDES empty (no-op);
# after merge/cherry-pick the matching layout is picked up automatically.
# ---------------------------------------------------------------------------
VM_OBJS=()
VM_INCLUDES=()
VM_SRCS=()
VM_CXX="hipcc"
if [[ -f "$WT_DIR/memory/src/vram_manager.cpp" ]]; then
  VM_INCLUDES=(-I"$WT_DIR/memory/include")
  VM_SRCS=("$WT_DIR/memory/src/vram_manager.cpp")
  VM_CXX="g++"   # backend-agnostic plain C++ (depends on abstract IMemoryBackend)
elif [[ -f "$ENGINE_DIR/memory/vram_manager.cpp" ]]; then
  VM_INCLUDES=(-I"$ENGINE_DIR/memory")
  VM_SRCS=("$ENGINE_DIR/memory/vram_manager.cpp"
           "$ENGINE_DIR/memory/vram_platform_helper.cpp")
  VM_CXX="hipcc"
elif [[ -f "$ENGINE_DIR/vram_manager.cpp" ]]; then
  VM_INCLUDES=(-I"$ENGINE_DIR")
  VM_SRCS=("$ENGINE_DIR/vram_manager.cpp" "$ENGINE_DIR/vram_manager_hip.cpp")
  VM_CXX="hipcc"
fi
for src in "${VM_SRCS[@]+"${VM_SRCS[@]}"}"; do
  obj="$BUILD_DIR/$(basename "${src%.cpp}").o"
  echo "== [build] VramManager $(basename "$src") ($VM_CXX)"
  if [[ "$VM_CXX" == "g++" ]]; then
    g++ -O2 -fPIC -std=c++17 "${VM_INCLUDES[@]+"${VM_INCLUDES[@]}"}" \
      -I"$PLUGIN_DIR/cpp" -c "$src" -o "$obj"
  else
    hipcc -O3 -fPIC -std=c++17 "${VM_INCLUDES[@]+"${VM_INCLUDES[@]}"}" \
      -I"$PLUGIN_DIR/cpp" -c "$src" -o "$obj"
  fi
  VM_OBJS+=("$obj")
done

# ---------------------------------------------------------------------------
# 2) gpu_hip.o with hipcc (frozen W1 backend; compile only).  The memory
#    include is added because post-merge gpu_hip.cpp is a thin C ABI wrapper
#    over si::memory::VramManager.
# ---------------------------------------------------------------------------
echo "== [build] gpu_hip.o"
hipcc -O3 -fPIC -std=c++17 \
  -I. -I"$PLUGIN_DIR/cpp" "${VM_INCLUDES[@]+"${VM_INCLUDES[@]}"}" \
  -c gpu/gpu_hip.cpp -o "$BUILD_DIR/gpu_hip.o"
g++ -O2 -std=c++17 -Wall -Wextra \
  -I. -I"$PLUGIN_DIR/cpp" "${VM_INCLUDES[@]+"${VM_INCLUDES[@]}"}" \
  -c tests/gpu_test_vram_lane.cpp -o "$BUILD_DIR/gpu_test_vram_lane.o"

# ---------------------------------------------------------------------------
# 3) W2 test binaries with g++.  Test code uses only the frozen si::gpu_*
#    API (no direct HIP runtime calls); the ROCm include/macro are retained
#    for ABI/link consistency with gpu_hip.o and the helper .so.
# ---------------------------------------------------------------------------
CXXFLAGS=(
  -O2 -std=c++17 -Wall -Wextra
  -I. -I"$PLUGIN_DIR/cpp" -I"$ROCM_PATH/include"
  -D__HIP_PLATFORM_AMD__
  "${VM_INCLUDES[@]+"${VM_INCLUDES[@]}"}"
)
ENGINE_OBJS=(
  "$BUILD_DIR/gpu_hip.o"
  "$BUILD_DIR/gpu_test_vram_lane.o"
  ${VM_OBJS[@]+"${VM_OBJS[@]}"}
  gpu/gpu_qsa_indexer.cpp
  gpu/gpu_qsa_attention.cpp
  gpu/gpu_matmul_ops.cpp
  model/model_spec.cpp
)
LINKFLAGS=(
  -L"$HELPER_DIR" -lshallow_infra_hip_gfx906
  -L"$ROCM_PATH/lib" -lamdhip64
  -Wl,-rpath,"$HELPER_DIR"
  -Wl,-rpath,"$ROCM_PATH/lib"
)

for t in test_gpu_qsa_indexer test_gpu_qsa_attention; do
  echo "== [build] $t"
  g++ "${CXXFLAGS[@]}" "tests/$t.cpp" "${ENGINE_OBJS[@]}" "${LINKFLAGS[@]}" \
    -o "$BUILD_DIR/$t"
done

if [[ "${SKIP_RUN:-0}" == "1" ]]; then
  echo "== [build] OK (SKIP_RUN=1); binaries in $BUILD_DIR"
  exit 0
fi

# ---------------------------------------------------------------------------
# 4) Run under the shared GPU lock (serial with every other GPU package).
# ---------------------------------------------------------------------------
mkdir -p "$(dirname "$LOCK")"
echo "== [run] flock -w 3600 $LOCK"
set +e
# Run both binaries even if the first fails, so one run reports every module.
flock -w 3600 "$LOCK" bash -c "cd '$ENGINE_DIR'; '$BUILD_DIR/test_gpu_qsa_indexer'; rc1=\$?; '$BUILD_DIR/test_gpu_qsa_attention'; rc2=\$?; echo \"[run] indexer_rc=\$rc1 attention_rc=\$rc2\"; if [ \$rc1 -ne 0 ] || [ \$rc2 -ne 0 ]; then exit 1; fi"
TEST_RC=$?
set -e

# ---------------------------------------------------------------------------
# 5) Post-run cleanup confirmation (read-only; never touch other agents).
# ---------------------------------------------------------------------------
sleep 1
echo "== [cleanup] rocm-smi --showpids:"
rocm-smi --showpids 2>/dev/null | sed -n '/KFD Processes/,/End of ROCm/p' || true

echo "== [cleanup] engine / W2 test processes (expect none):"
# Convention check (comm is truncated to 15 chars, so also use -f on the full
# command line for the long binary names). Read-only; never kill other agents.
if pgrep -a -x shallow-infra-engine 2>/dev/null || \
   pgrep -af 'shallow-infra-engine|build/w2-test/test_gpu_qsa' | grep -v pgrep; then
  echo "WARNING: residual process found (not killed by this script)"
else
  echo "  none"
fi

echo "== [cleanup] ss :8080 (expect no listener):"
if ss -ltnp 2>/dev/null | grep ':8080'; then
  echo "WARNING: something is listening on 8080 (not started by W2)"
else
  echo "  free"
fi

if [[ $TEST_RC -eq 0 ]]; then
  echo "== W2 TESTS PASSED"
else
  echo "== W2 TESTS FAILED (rc=$TEST_RC)" >&2
fi
exit "$TEST_RC"
