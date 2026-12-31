#!/usr/bin/env bash
# Build and run all W3 GPU oracle tests under the shared MI50 lock.
# No llama-server or full-model engine is started by this script.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$ENGINE_DIR/.." && pwd)"
PLUGIN_DIR="$ROOT_DIR/plugins/shallow-infra-backend-mi50"
HIP_DIR="$PLUGIN_DIR/build/hip-gfx906"
LOCK_FILE="/home/wpp/si-wt/.gpu_test.lock"
BUILD_DIR="$(mktemp -d /tmp/w3-build.XXXXXX)"
trap 'rm -rf "$BUILD_DIR"' EXIT

P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi

echo "==> Building gfx906 helper library"
bash "$PLUGIN_DIR/build_hip_gfx906.sh" "$HIP_DIR"

echo "==> Compiling frozen gpu_hip.cpp object (thin C ABI + si::memory wrapper)"
g++ -O3 -fPIC -std=c++17 \
  -I"$ENGINE_DIR" -I"$PLUGIN_DIR/cpp" -I"$ROOT_DIR/memory/include" \
  -c "$ENGINE_DIR/gpu/gpu_hip.cpp" -o "$BUILD_DIR/gpu_hip.o"
g++ -O2 -fPIC -std=c++17 \
  -I"$ENGINE_DIR" -I"$PLUGIN_DIR/cpp" -I"$ROOT_DIR/memory/include" \
  -c "$ENGINE_DIR/tests/gpu_test_vram_lane.cpp" -o "$BUILD_DIR/gpu_test_vram_lane.o"

ENGINE_SRCS=(
  "$ENGINE_DIR/gpu/gpu_vec.cpp"
  "$ENGINE_DIR/gpu/gpu_gdn.cpp"
  "$ENGINE_DIR/gpu/gpu_moe_ops.cpp"
  "$ENGINE_DIR/gpu/gpu_ple.cpp"
  "$ENGINE_DIR/gpu/gpu_matmul_ops.cpp"
  "$ENGINE_DIR/model/model_spec.cpp"
  "$ROOT_DIR/memory/src/vram_manager.cpp"
)

TESTS=(test_gpu_vec test_gpu_gdn test_gpu_moe test_gpu_ple)
BINARIES=()

for test_name in "${TESTS[@]}"; do
  echo "==> Linking $test_name"
  g++ -O2 -std=c++17 -Wall -Wextra \
    -I"$ENGINE_DIR" -I"$PLUGIN_DIR/cpp" -I"$ROOT_DIR/memory/include" \
    "$ENGINE_DIR/tests/$test_name.cpp" \
    "${ENGINE_SRCS[@]}" "$BUILD_DIR/gpu_hip.o" "$BUILD_DIR/gpu_test_vram_lane.o" \
    -L"$HIP_DIR" -lshallow_infra_hip_gfx906 \
    -L"${ROCM_PATH:-/opt/rocm}/lib" -lamdhip64 \
    -Wl,-rpath,"$HIP_DIR" -Wl,-rpath,"${ROCM_PATH:-/opt/rocm}/lib" \
    -o "$BUILD_DIR/$test_name"
  BINARIES+=("$BUILD_DIR/$test_name")
done

mkdir -p "$(dirname "$LOCK_FILE")"
LOG_FILE="$(mktemp /tmp/w3-tests.XXXXXX.log)"
echo "==> Running GPU tests under flock: $LOCK_FILE"
echo "    log: $LOG_FILE"

set +e
flock -w 3600 "$LOCK_FILE" bash -c '
  status=0
  for bin in "$@"; do
    echo "===== $(basename "$bin") ====="
    if ! "$bin"; then
      status=1
      echo "FAILED: $(basename "$bin")"
    fi
  done
  exit "$status"
' _ "${BINARIES[@]}" 2>&1 | tee "$LOG_FILE"
TEST_STATUS=${PIPESTATUS[0]}
set -e

echo "==> Post-test GPU/process/port checks"
rocm-smi --showpids || true
if pgrep -af 'shallow-infra-engine' | grep -v pgrep; then
  echo "WARNING: shallow-infra-engine process still present" >&2
  TEST_STATUS=1
else
  echo "OK: no shallow-infra-engine process"
fi
if ss -ltn 2>/dev/null | grep -q ':8080[[:space:]]'; then
  echo "WARNING: TCP port 8080 is listening" >&2
  TEST_STATUS=1
else
  echo "OK: port 8080 not listening"
fi

if [[ "$TEST_STATUS" -ne 0 ]]; then
  echo "W3 TESTS FAILED (status=$TEST_STATUS); log=$LOG_FILE" >&2
  exit "$TEST_STATUS"
fi
echo "W3 TESTS PASSED; log=$LOG_FILE"
