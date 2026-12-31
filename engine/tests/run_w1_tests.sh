#!/usr/bin/env bash
# W1 device backend test runner (MI50 / gfx906).
#
# 1. Builds the gfx906 helper .so (all cpp/gfx906_*.cpp, globbed by the plugin
#    build script), including the physical gfx906_memory C ABI and the
#    si::memory::IMemoryBackend adapter + si_hip_gfx906_memory_backend factory.
# 2. Builds the standalone shallow-infra-memory static library (top-level
#    memory/, libshallow_infra_memory.a) and the W1 engine objects (gpu_hip.cpp
#    is a g++-compiled thin wrapper with NO HIP headers; matmul dispatcher and
#    model_spec are g++ too).
# 3. Builds and runs, under the shared exclusive GPU flock:
#      memory/tests/test_vram_manager   (CPU, 59 checks, fake backend)
#      memory/tests/test_vram_residency (CPU, 55 checks, fake backend)
#      test_device_backend  (streams/events/workspace/stats + VramManager lease)
#      test_gemm_ops         (Q8/Q4_K/Q5_K/Q6_K + F32/F16/BF16, m=1..32)
#      test_gemm_ops bench   (m=1 and m=16/32 2048^2 microbenchmarks)
#      test_moe_grouped      (slot-pool grouped MoE correctness)
#      test_moe_grouped bench
# 4. Prints post-run GPU / port / process hygiene checks.
#
# Usage: bash engine/tests/run_w1_tests.sh [--skip-build]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$ENGINE_DIR/.." && pwd)"
PLUGIN_DIR="$ROOT/plugins/shallow-infra-backend-mi50"
MEM_DIR="$ROOT/memory"
BUILD_DIR="$ROOT/build/w1"
LOG_DIR="$BUILD_DIR/logs"
LOCK="${W1_GPU_LOCK:-/home/wpp/si-wt/.gpu_test.lock}"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"

SKIP_BUILD=0
[[ "${1:-}" == "--skip-build" ]] && SKIP_BUILD=1

if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
: "${ROCM_PATH:?ROCM_PATH missing after sourcing $P0_ENV}"
export PATH="$ROCM_PATH/bin:$PATH"

mkdir -p "$BUILD_DIR" "$LOG_DIR"
cd "$ENGINE_DIR"

SO="$PLUGIN_DIR/build/hip-gfx906/libshallow_infra_hip_gfx906.so"
MEM_LIB="$BUILD_DIR/memory/libshallow_infra_memory.a"
INC="-I. -I$PLUGIN_DIR/cpp -I$MEM_DIR/include"
LINK="-L$PLUGIN_DIR/build/hip-gfx906 -lshallow_infra_hip_gfx906 -L$ROCM_PATH/lib -lamdhip64 \
      -Wl,-rpath,$PLUGIN_DIR/build/hip-gfx906 -Wl,-rpath,$ROCM_PATH/lib"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "== [1/4] helper .so (gfx906_memory C ABI + IMemoryBackend factory) =="
  bash "$PLUGIN_DIR/build_hip_gfx906.sh" "$PLUGIN_DIR/build/hip-gfx906" 2>&1 | tee "$LOG_DIR/helper_build.log"
  echo "-- exported memory symbols --"
  nm -D --defined-only "$SO" 2>/dev/null | grep -E 'si_hip_gfx906_mem_|si_hip_gfx906_memory_backend' \
    | tee "$LOG_DIR/helper_memory_exports.txt" || true
  if ! nm -D --defined-only "$SO" 2>/dev/null | grep -q 'si_hip_gfx906_mem_alloc'; then
    echo "helper .so missing si_hip_gfx906_mem_alloc export (gfx906_memory.cpp not built?)" >&2
    exit 2
  fi
  if ! nm -D --defined-only "$SO" 2>/dev/null | grep -q 'si_hip_gfx906_memory_backend'; then
    echo "helper .so missing si_hip_gfx906_memory_backend factory export" >&2
    exit 2
  fi

  echo "== [2/4] shallow-infra-memory static library + engine objects =="
  bash "$MEM_DIR/build_memory.sh" "$BUILD_DIR/memory" 2>&1 | tee "$LOG_DIR/memory_build.log"

  # gpu_hip.cpp is a host-side thin wrapper over the gfx906_memory C ABI and the
  # si::memory ledger (no HIP headers), so plain g++ is sufficient and proves
  # there is no HIP runtime dependency in this TU.
  g++ -O2 -std=c++17 -Wall -Wextra $INC -c gpu/gpu_hip.cpp -o "$BUILD_DIR/gpu_hip.o" \
    2>&1 | tee "$LOG_DIR/gpu_hip_build.log"
  g++ -O2 -std=c++17 -Wall -Wextra $INC -c tests/gpu_test_vram_lane.cpp \
    -o "$BUILD_DIR/gpu_test_vram_lane.o" 2>&1 | tee "$LOG_DIR/gpu_test_vram_lane_build.log"
  g++ -O2 -std=c++17 -Wall -Wextra $INC -c gpu/gpu_matmul_ops.cpp -o "$BUILD_DIR/gpu_matmul_ops.o" \
    2>&1 | tee "$LOG_DIR/gpu_matmul_ops_build.log"
  g++ -O2 -std=c++17 -Wall -Wextra -I. -c model/model_spec.cpp -o "$BUILD_DIR/model_spec.o" \
    2>&1 | tee "$LOG_DIR/model_spec_build.log"
fi

[[ -f "$SO" ]] || { echo "missing $SO (run without --skip-build)" >&2; exit 2; }
[[ -f "$MEM_LIB" ]] || { echo "missing $MEM_LIB (run without --skip-build)" >&2; exit 2; }

build_test() {
  local name="$1"
  echo "== build $name =="
  g++ -O2 -std=c++17 -Wall -Wextra $INC \
    "tests/${name}.cpp" "$BUILD_DIR/gpu_hip.o" "$BUILD_DIR/gpu_test_vram_lane.o" \
    "$BUILD_DIR/gpu_matmul_ops.o" "$BUILD_DIR/model_spec.o" \
    "$MEM_LIB" $LINK -o "$BUILD_DIR/${name}" 2>&1 | tee "$LOG_DIR/${name}_build.log"
}

build_cpu_test() {
  local name="$1"
  echo "== build $name (CPU, memory/tests) =="
  g++ -O2 -std=c++17 -Wall -Wextra -I"$MEM_DIR/include" -I"$MEM_DIR/tests" \
    "$MEM_DIR/tests/${name}.cpp" "$MEM_LIB" \
    -o "$BUILD_DIR/${name}" 2>&1 | tee "$LOG_DIR/${name}_build.log"
}

echo "== [3/4] test binaries =="
build_test test_device_backend
build_test test_gemm_ops
build_test test_moe_grouped
build_cpu_test test_vram_manager
build_cpu_test test_vram_residency

echo "== build test_timeline_trace (CPU only) =="
g++ -O2 -std=c++17 -Wall -Wextra -rdynamic -I. \
  tests/test_timeline_trace.cpp runtime/timeline_trace.cpp -ldl -pthread -o "$BUILD_DIR/test_timeline_trace" \
  2>&1 | tee "$LOG_DIR/test_timeline_trace_build.log"

echo "== [4/4] run under flock: $LOCK =="
export W1_BUILD_DIR="$BUILD_DIR" W1_ENGINE_DIR="$ENGINE_DIR" W1_ROOT="$ROOT"
RUN_RC=0
flock -w 3600 "$LOCK" bash -c '
  set -euo pipefail
  cd "$W1_ENGINE_DIR"
  export W1_CONFIG_DIR="$W1_ROOT/configs"
  echo "---- test_vram_manager (CPU, 59 checks) ----"
  "$W1_BUILD_DIR/test_vram_manager" 2>&1 | tee "$W1_BUILD_DIR/logs/test_vram_manager.log"
  echo "---- test_vram_residency (CPU, 55 checks) ----"
  "$W1_BUILD_DIR/test_vram_residency" 2>&1 | tee "$W1_BUILD_DIR/logs/test_vram_residency.log"
  echo "---- test_timeline_trace (CPU) ----"
  "$W1_BUILD_DIR/test_timeline_trace" 2>&1 | tee "$W1_BUILD_DIR/logs/test_timeline_trace.log"
  echo "---- test_device_backend ----"
  "$W1_BUILD_DIR/test_device_backend" 2>&1 | tee "$W1_BUILD_DIR/logs/test_device_backend.log"
  echo "---- test_gemm_ops ----"
  "$W1_BUILD_DIR/test_gemm_ops" 2>&1 | tee "$W1_BUILD_DIR/logs/test_gemm_ops.log"
  echo "---- test_gemm_ops bench ----"
  "$W1_BUILD_DIR/test_gemm_ops" bench 2>&1 | tee "$W1_BUILD_DIR/logs/test_gemm_bench.log"
  echo "---- test_moe_grouped ----"
  "$W1_BUILD_DIR/test_moe_grouped" 2>&1 | tee "$W1_BUILD_DIR/logs/test_moe_grouped.log"
  echo "---- test_moe_grouped bench ----"
  "$W1_BUILD_DIR/test_moe_grouped" bench 2>&1 | tee "$W1_BUILD_DIR/logs/test_moe_bench.log"
' 2>&1 | tee "$LOG_DIR/all_runs.log" || RUN_RC=$?

echo
echo "== hygiene =="
echo "-- rocm-smi --showpids (expect: No KFD PIDs) --"
rocm-smi --showpids 2>&1 | tee "$LOG_DIR/rocm_pids_after.log" || true
echo "-- port 8080 (expect empty) --"
ss -ltnp 2>/dev/null | grep ':8080' || echo "8080 not listening"
echo "-- shallow-infra-engine processes (expect none) --"
pgrep -af '[s]hallow-infra-engine' || echo "no shallow-infra-engine process"

if [[ "$RUN_RC" -ne 0 ]]; then
  echo "W1 test runner: TEST FAILURE (rc=$RUN_RC)" >&2
  exit "$RUN_RC"
fi
if ! rocm-smi --showpids 2>/dev/null | grep -q 'No KFD PIDs'; then
  echo "WARNING: rocm-smi reports KFD PIDs or failed to query after run" >&2
  exit 3
fi
echo "W1 test runner: ALL GREEN"
