#!/usr/bin/env bash
# W7-01 unified sync pipeline unit test runner (MI50 / gfx906).
#
# Builds the standalone test against gpu_hip.cpp + gpu_sync_pipeline.cpp (g++
# thin wrappers over the frozen gfx906_memory C ABI), links the test-only Vram
# lane and the memory static lib, then runs under the shared exclusive GPU
# flock.  Reuses the helper .so / memory lib produced by the W5 engine build
# when present; builds them otherwise.
#
# Usage: bash engine/tests/run_w7_sync_pipeline.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$ENGINE_DIR/.." && pwd)"
PLUGIN_DIR="$ROOT/plugins/shallow-infra-backend-mi50"
MEM_DIR="$ROOT/memory"
BUILD_DIR="$ROOT/build/w7"
LOG_DIR="$BUILD_DIR/logs"
LOCK="${W7_GPU_LOCK:-/home/wpp/si-wt/.gpu_test.lock}"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"

if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
: "${ROCM_PATH:?ROCM_PATH missing after sourcing $P0_ENV}"
export PATH="$ROCM_PATH/bin:$PATH"

mkdir -p "$BUILD_DIR" "$LOG_DIR"
cd "$ENGINE_DIR"

SO="$PLUGIN_DIR/build/hip-gfx906/libshallow_infra_hip_gfx906.so"
MEM_LIB="$ROOT/build/memory/libshallow_infra_memory.a"
INC="-I. -I$PLUGIN_DIR/cpp -I$MEM_DIR/include"
LINK="-L$PLUGIN_DIR/build/hip-gfx906 -lshallow_infra_hip_gfx906 -L$ROCM_PATH/lib -lamdhip64 \
      -Wl,-rpath,$PLUGIN_DIR/build/hip-gfx906 -Wl,-rpath,$ROCM_PATH/lib"

if [[ ! -f "$SO" ]]; then
  echo "== helper .so missing; building =="
  bash "$PLUGIN_DIR/build_hip_gfx906.sh" "$PLUGIN_DIR/build/hip-gfx906" 2>&1 | tee "$LOG_DIR/helper_build.log"
fi
if [[ ! -f "$MEM_LIB" ]]; then
  echo "== memory static lib missing; building =="
  bash "$MEM_DIR/build_memory.sh" "$ROOT/build/memory" 2>&1 | tee "$LOG_DIR/memory_build.log"
fi

CXXFLAGS="-O2 -std=c++17 -Wall -Wextra $INC"
echo "== compile engine objects =="
g++ $CXXFLAGS -c gpu/gpu_hip.cpp            -o "$BUILD_DIR/gpu_hip.o"            2>&1 | tee "$LOG_DIR/gpu_hip.log"
g++ $CXXFLAGS -c gpu/gpu_sync_pipeline.cpp -o "$BUILD_DIR/gpu_sync_pipeline.o" 2>&1 | tee "$LOG_DIR/gpu_sync_pipeline.log"
g++ $CXXFLAGS -c gpu/gpu_matmul_ops.cpp     -o "$BUILD_DIR/gpu_matmul_ops.o"     2>&1 | tee "$LOG_DIR/gpu_matmul_ops.log"
g++ $CXXFLAGS -c model/model_spec.cpp         -o "$BUILD_DIR/model_spec.o"         2>&1 | tee "$LOG_DIR/model_spec.log"
g++ $CXXFLAGS -c tests/gpu_test_vram_lane.cpp -o "$BUILD_DIR/gpu_test_vram_lane.o" 2>&1 | tee "$LOG_DIR/lane.log"

echo "== link test_w7_sync_pipeline =="
g++ -O2 -std=c++17 -Wall -Wextra $INC \
  tests/test_w7_sync_pipeline.cpp \
  "$BUILD_DIR/gpu_hip.o" "$BUILD_DIR/gpu_sync_pipeline.o" \
  "$BUILD_DIR/gpu_test_vram_lane.o" "$BUILD_DIR/gpu_matmul_ops.o" \
  "$BUILD_DIR/model_spec.o" "$MEM_LIB" $LINK \
  -o "$BUILD_DIR/test_w7_sync_pipeline" 2>&1 | tee "$LOG_DIR/link.log"

echo "== run under flock: $LOCK =="
RUN_RC=0
flock -w 3600 "$LOCK" bash -c '
  set -euo pipefail
  cd "'"$ENGINE_DIR"'"
  "'"$BUILD_DIR"'/test_w7_sync_pipeline" 2>&1 | tee "'"$LOG_DIR"'/test_w7_sync_pipeline.log"
' || RUN_RC=$?

echo
echo "== hygiene =="
rocm-smi --showpids 2>&1 | tee "$LOG_DIR/rocm_pids_after.log" || true
ss -ltnp 2>/dev/null | grep ':8080' || echo "8080 not listening"
pgrep -af '[s]hallow-infra-engine' || echo "no shallow-infra-engine process"

if [[ "$RUN_RC" -ne 0 ]]; then
  echo "W7 sync pipeline test: FAILURE (rc=$RUN_RC)" >&2
  exit "$RUN_RC"
fi
if ! rocm-smi --showpids 2>/dev/null | grep -q 'No KFD PIDs'; then
  echo "WARNING: rocm-smi reports KFD PIDs or query failed" >&2
  exit 3
fi
echo "W7 sync pipeline test: ALL GREEN"
