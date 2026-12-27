#!/usr/bin/env bash
# W4 session/expert/predictor infrastructure test runner.
#
# CPU suite (default): builds the four W4 unit-test binaries with the mock
# copy backend and runs them against configs/ (tiny-synth + qwen4 preset).
#
#   ./tests/run_w4_tests.sh            # CPU only, no GPU lock
#   ./tests/run_w4_tests.sh --gpu      # additionally run the real-MI50 smoke
#                                      # test under the shared GPU flock
#
# The GPU smoke test only allocates a few KiB/MB and never starts
# llama-server; afterwards we assert no KFD process / engine / :8080 linger.
set -euo pipefail

ENG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WT_ROOT="$(cd "$ENG_DIR/.." && pwd)"
cd "$ENG_DIR"

if [[ -f /home/wpp/shallow-infra-p0/env.sh ]]; then
  # shellcheck disable=SC1091
  source /home/wpp/shallow-infra-p0/env.sh
fi
ROCM_LIB="${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib"
KERNEL_INC="$WT_ROOT/plugins/shallow-infra-backend-hip-gfx906/cpp"
HELPER_DIR="$WT_ROOT/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906"
HELPER="$HELPER_DIR/libshallow_infra_hip_gfx906.so"
GPU_OBJ="$WT_ROOT/build/w4/gpu_hip.o"
MEM_LIB="$WT_ROOT/memory/build/libshallow_infra_memory.a"
BIN_DIR="$WT_ROOT/build/w4/bin"
mkdir -p "$WT_ROOT/build/w4" "$BIN_DIR"

if [[ ! -f "$MEM_LIB" ]]; then
  echo "==> building shallow-infra-memory static library"
  bash "$WT_ROOT/memory/build_memory.sh"
fi

if [[ ! -f "$HELPER" ]]; then
  echo "==> building gfx906 helper library"
  bash "$WT_ROOT/plugins/shallow-infra-backend-hip-gfx906/build_hip_gfx906.sh"
fi

echo "==> compiling gpu_hip.cpp (thin C ABI + si::memory wrapper, g++)"
g++ -O3 -fPIC -std=c++17 -I. -I"$WT_ROOT/memory/include" -I"$KERNEL_INC" \
  -c gpu_hip.cpp -o "$GPU_OBJ"

W4_SRCS=(
  kv_page_store.cpp
  page_manager.cpp
  page_manager_tentative.cpp
  session_state.cpp
  session_state_layout.cpp
  session_state_alloc.cpp
  session_state_tentative.cpp
  expert_cache.cpp
  expert_slot_pool.cpp
  predictor_bridge.cpp
  predictor_sources.cpp
  model_spec.cpp
  vram_lease.cpp
  vram_plan_builder.cpp
  vram_host_backing.cpp
  gpu_matmul_ops.cpp
)

# test_vram_w4_integration drives the real si::memory::VramManager state
# machine against memory/tests/fake_backend.hpp (host IMemoryBackend).
TESTS=(test_session_state test_page_manager test_expert_cache test_predictor_bridge test_vram_w4_integration)
FAIL=0

for t in "${TESTS[@]}"; do
  echo "==> build $t"
  g++ -O2 -std=c++17 -Wall -Wextra -I. -I"$KERNEL_INC" \
    -I"$WT_ROOT/memory/include" -I"$WT_ROOT/memory/tests" \
    "tests/${t}.cpp" "${W4_SRCS[@]}" "$GPU_OBJ" "$MEM_LIB" \
    -L"$HELPER_DIR" -lshallow_infra_hip_gfx906 \
    -L"$ROCM_LIB" -lamdhip64 \
    -Wl,-rpath,"$HELPER_DIR" -Wl,-rpath,"$ROCM_LIB" \
    -o "$BIN_DIR/$t"
  echo "==> run $t (CPU)"
  if ! "$BIN_DIR/$t" ../configs; then
    echo "!! $t FAILED"
    FAIL=1
  fi
done

if [[ "${1:-}" == "--gpu" ]]; then
  echo "==> GPU smoke under flock /home/wpp/si-wt/.gpu_test.lock"
  flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c \
    "W4_GPU_TEST=1 '$BIN_DIR/test_expert_cache' ../configs"
  echo "==> GPU cleanup check"
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showpids || true
  fi
  if pgrep -a -x shallow-infra-engine; then
    echo "!! leftover shallow-infra-engine process"
    FAIL=1
  else
    echo "OK: no shallow-infra-engine process"
  fi
  if ss -ltnp 2>/dev/null | grep -q ':8080'; then
    echo "!! port 8080 is listening (llama-server must stay off)"
    FAIL=1
  else
    echo "OK: :8080 not listening"
  fi
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showmeminfo vram || true
  fi
fi

if [[ "$FAIL" -ne 0 ]]; then
  echo "W4_TESTS: FAILURES"
  exit 1
fi
echo "W4_TESTS: ALL PASSED"
