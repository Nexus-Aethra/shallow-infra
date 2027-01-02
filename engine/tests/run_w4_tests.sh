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
KERNEL_INC="$WT_ROOT/plugins/shallow-infra-backend-mi50/cpp"
HELPER_DIR="$WT_ROOT/plugins/shallow-infra-backend-mi50/build/hip-gfx906"
HELPER="$HELPER_DIR/libshallow_infra_hip_gfx906.so"
GPU_OBJ="$WT_ROOT/build/w4/gpu_hip.o"
MEM_LIB="$WT_ROOT/memory/build/libshallow_infra_memory.a"
BIN_DIR="$WT_ROOT/build/w4/bin"
mkdir -p "$WT_ROOT/build/w4" "$BIN_DIR"

if [[ ! -f "$MEM_LIB" ]]; then
  echo "==> building shallow-infra-memory static library (legacy test lane)"
  SI_MEMORY_BUILD_LEGACY_STATIC=1 bash "$WT_ROOT/memory/build_memory.sh"
fi

HELPER_SYMS="$WT_ROOT/build/w4/helper_syms.txt"
if [[ ! -f "$HELPER" ]] ||
   ! nm -D "$HELPER" 2>/dev/null > "$HELPER_SYMS" ||
   ! grep -q "si_hip_gfx906_memory_backend" "$HELPER_SYMS"; then
  echo "==> building gfx906 helper library (missing or stale: memory ABI symbol absent)"
  bash "$WT_ROOT/plugins/shallow-infra-backend-mi50/build_hip_gfx906.sh"
fi

echo "==> compiling gpu_hip.cpp (thin C ABI + si::memory wrapper, g++)"
g++ -O3 -fPIC -std=c++17 -I. -I"$WT_ROOT/memory/include" -I"$KERNEL_INC" \
  -c gpu/gpu_hip.cpp -o "$GPU_OBJ"

W4_SRCS=(
  session/kv_page_store.cpp
  session/page_manager.cpp
  session/page_manager_branch.cpp
  session/page_manager_tentative.cpp
  session/session_state.cpp
  session/session_state_layout.cpp
  session/session_state_alloc.cpp
  session/session_state_tentative.cpp
  expert/expert_cache.cpp
  expert/expert_mode_a.cpp
  expert/gpu_h2d_workers.cpp
  expert/expert_slot_pool.cpp
  expert/expert_slot_pool_load.cpp
  expert/expert_checkpoint.cpp
  expert/expert_slot_map.cpp
  expert/expert_assignment.cpp
  expert/expert_slot_stats.cpp
  predictor/predictor_bridge.cpp
  runtime/timeline_trace.cpp
  predictor/predictor_sources.cpp
  model/model_spec.cpp
  session/vram_lease.cpp
  session/vram_plan_builder.cpp
  session/vram_host_backing.cpp
  gpu/gpu_matmul_ops.cpp
  gpu/gpu_vec.cpp
)

# test_vram_w4_integration drives the real si::memory::VramManager state
# machine against memory/tests/fake_backend.hpp (host IMemoryBackend).
TESTS=(test_session_state test_page_manager test_expert_cache test_predictor_bridge test_vram_w4_integration test_w7_expert_sync test_moe_slotmap_opt)
FAIL=0

for t in "${TESTS[@]}"; do
  echo "==> build $t"
  g++ -O2 -std=c++17 -Wall -Wextra -I. -I"$KERNEL_INC" \
    -I"$WT_ROOT/memory/include" -I"$WT_ROOT/memory/tests" \
    "tests/${t}.cpp" "${W4_SRCS[@]}" "$GPU_OBJ" "$MEM_LIB" -ldl \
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
  # Capture the smoke rc explicitly: under `set -e` a non-zero smoke must not
  # skip the mandatory hygiene checks below.
  GPU_RC=0
  set +e
  flock -w 3600 /home/wpp/si-wt/.gpu_test.lock bash -c \
    "W4_GPU_TEST=1 '$BIN_DIR/test_expert_cache' ../configs"
  GPU_RC=$?
  set -e
  echo "==> GPU smoke rc=${GPU_RC}"
  if [[ "$GPU_RC" -ne 0 ]]; then
    echo "!! W4 GPU smoke FAILED (rc=${GPU_RC})"
    FAIL=1
  else
    echo "OK: W4 GPU smoke passed"
  fi

  # ---- Mandatory hygiene: ALWAYS run, even after a smoke failure ----------
  HYGIENE_FAIL=0
  echo "==> GPU hygiene check"

  if command -v rocm-smi >/dev/null 2>&1; then
    PID_OUT="$(rocm-smi --showpids 2>&1 || true)"
    echo "${PID_OUT}"
    # Clean idle host prints "No KFD PIDs"; a data row starts with a numeric PID.
    if echo "${PID_OUT}" | grep -Eq '^[[:space:]]*[0-9]+[[:space:]]+'; then
      echo "!! KFD PIDs still present after smoke"
      HYGIENE_FAIL=1
    else
      echo "OK: No KFD PIDs"
    fi

    VRAM_OUT="$(rocm-smi --showmeminfo vram 2>&1 || true)"
    echo "${VRAM_OUT}"
    USED_B="$(echo "${VRAM_OUT}" | awk '/Used Memory/ {print $NF; exit}' | tr -dc '0-9')"
    if [[ -n "${USED_B}" ]]; then
      echo "VRAM used=${USED_B} B (idle baseline ~97353728 B)"
      # Tolerate driver/desktop noise up to 256 MiB above the measured baseline.
      if (( USED_B > 97353728 + 268435456 )); then
        echo "!! VRAM used did not return to baseline (leaked allocations?)"
        HYGIENE_FAIL=1
      else
        echo "OK: VRAM usage at baseline"
      fi
    else
      echo "!! could not parse rocm-smi VRAM used bytes"
      HYGIENE_FAIL=1
    fi
  else
    echo "!! rocm-smi not found; cannot verify KFD PIDs / VRAM"
    HYGIENE_FAIL=1
  fi

  # Bracket pattern avoids matching this pgrep / the runner shell itself.
  if pgrep -af '[s]hallow-infra-engine'; then
    echo "!! leftover shallow-infra-engine process"
    HYGIENE_FAIL=1
  else
    echo "OK: no shallow-infra-engine process"
  fi

  if ss -ltnp 2>/dev/null | grep -q ':8080'; then
    echo "!! port 8080 is listening (llama-server must stay off)"
    HYGIENE_FAIL=1
  else
    echo "OK: :8080 not listening"
  fi

  if [[ "$HYGIENE_FAIL" -ne 0 ]]; then
    echo "!! GPU hygiene FAILED"
    FAIL=1
  else
    echo "OK: GPU hygiene clean"
  fi
fi

if [[ "$FAIL" -ne 0 ]]; then
  echo "W4_TESTS: FAILURES"
  exit 1
fi
echo "W4_TESTS: ALL PASSED"
