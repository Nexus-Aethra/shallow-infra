#!/usr/bin/env bash
# W5 EngineRuntime / GPU execution-chain integration runner.
#
# It builds the standalone engine and the model-agnostic tiny-synth runtime
# test, then serially holds the shared MI50 GPU flock for:
#   1. W1 F32 matmul + W3 RMSNorm + W4 session/page COW on real gfx906;
#   2. optional Qwen4-35B-A3B 16-token GPU baseline comparison;
#   3. optional Qwen4 MTP GPU verify smoke.
#
# llama-server is never started.  Set SI_W5_SKIP_QWEN=1 for the lightweight
# synthetic-only run.  SI_W5_SKIP_MTP=1 skips the MTP model smoke.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$ENGINE_DIR/.." && pwd)"
PLUGIN_DIR="$ROOT/plugins/shallow-infra-backend-mi50"
HELPER_DIR="$PLUGIN_DIR/build/hip-gfx906"
HELPER="$HELPER_DIR/libshallow_infra_hip_gfx906.so"
QWEN_PLUGIN_DIR="$ROOT/plugins/shallow-infra-engine"
QWEN_PLUGIN_SO="$QWEN_PLUGIN_DIR/build/clevis-plugin/libclevis_shallow_infra_engine.so"
BUILD_DIR="$ROOT/build/w5"
BIN_DIR="$BUILD_DIR/bin"
LOG_DIR="$ROOT/build/w5-logs"
LOCK="/home/wpp/si-wt/.gpu_test.lock"
QWEN_MODEL="${SI_W5_QWEN_MODEL:-/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL}"
BASELINE_OUT="${SI_W5_BASELINE_OUT:-/home/wpp/si-wt/baseline/cpu_base16.out}"
EXPECTED_IDS="11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338"

P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1091
  source "$P0_ENV"
fi
: "${ROCM_PATH:?ROCM_PATH missing after sourcing $P0_ENV}"
export PATH="$ROCM_PATH/bin:$PATH"

mkdir -p "$BIN_DIR" "$LOG_DIR" "$(dirname "$LOCK")"
cd "$ROOT"

echo "== [static] W6 final-audit guards =="
if grep -nE 'poll_reap\(nullptr\)' engine/gpu/gpu_hip.cpp; then
  echo "FAIL: gpu_hip.cpp must not bypass fences with poll_reap(nullptr)"
  exit 30
fi
if grep -RInE 'Purpose::TestScratch' "$ENGINE_DIR" \
     --include='*.cpp' --include='*.hpp' --include='*.h' --exclude-dir=tests 2>/dev/null || \
   grep -RInE 'Purpose::TestScratch' "$QWEN_PLUGIN_DIR/cpp" "$QWEN_PLUGIN_DIR/tests" \
     --include='*.cpp' --include='*.hpp' --include='*.h' 2>/dev/null; then
  echo "FAIL: production engine/plugin code must not use Purpose::TestScratch"
  exit 31
fi
MODEL_SRC="$ROOT/plugins/shallow-infra-model-qwen4/cpp/model"
LEGACY_INCLUDES="$(find "$MODEL_SRC" -type f -name 'qwen4_*.cpp' -print0 | xargs -0 grep -Il 'gpu_legacy_compat.hpp' | sort || true)"
if printf '%s\n' "$LEGACY_INCLUDES" | grep -vE 'qwen4_legacy_(matvec|expert)\.cpp$' | grep -q .; then
  echo "FAIL: gpu_legacy_compat.hpp is only allowed in legacy compatibility TUs"
  printf '%s\n' "$LEGACY_INCLUDES"
  exit 32
fi
echo "OK: fence, TestScratch and legacy-header isolation guards"

echo "== [build] memory + helper + engine =="
bash "$ROOT/memory/build_memory.sh" "$ROOT/build/memory" >/dev/null
needs_helper_rebuild() {
  [[ ! -f "$HELPER" ]] && return 0
  find "$PLUGIN_DIR/cpp" -type f \
       \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.cuh' \) \
       -newer "$HELPER" -print -quit | grep -q . && return 0
  [[ "$PLUGIN_DIR/build_hip_gfx906.sh" -nt "$HELPER" ]] && return 0
  find "$ROOT/memory/include" -type f \( -name '*.h' -o -name '*.hpp' \) \
       -newer "$HELPER" -print -quit | grep -q . && return 0
  find "$ENGINE_DIR" -type f \( -name '*.h' -o -name '*.hpp' \) \
       ! -path "$ENGINE_DIR/tests/*" -newer "$HELPER" -print -quit | grep -q . && return 0
  return 1
}
if needs_helper_rebuild; then
  bash "$PLUGIN_DIR/build_hip_gfx906.sh" "$HELPER_DIR"
fi
bash "$ENGINE_DIR/build_engine.sh" 2>&1 | tee "$LOG_DIR/engine_build.log"

echo "== [build] test_w5_engine_runtime =="
ENGINE_SRCS=()
while IFS= read -r src; do
  ENGINE_SRCS+=("$src")
done < <(find "$ENGINE_DIR" -mindepth 2 -type f -name '*.cpp' ! -path "$ENGINE_DIR/tests/*" ! -path "$ENGINE_DIR/app/main.cpp" | sort)
g++ -O2 -std=c++17 -Wall -Wextra \
  -I"$ENGINE_DIR" -I"$PLUGIN_DIR/cpp" -I"$ROOT/memory/include" \
  "$ENGINE_DIR/tests/test_w5_engine_runtime.cpp" "${ENGINE_SRCS[@]}" \
  "$ROOT/memory/src/vram_manager.cpp" "$ROOT/memory/src/nexusdb_adapter.cpp" \
  -Wl,--no-as-needed -L"$ROOT/build/memory" -lshallow_infra_memory \
  -L"$HELPER_DIR" -lshallow_infra_hip_gfx906 \
  -L"$ROCM_PATH/lib" -lamdhip64 \
  -Wl,-rpath,"$ROOT/build/memory" -Wl,-rpath,"$HELPER_DIR" -Wl,-rpath,"$ROCM_PATH/lib" \
  -o "$BIN_DIR/test_w5_engine_runtime" 2>&1 | tee "$LOG_DIR/runtime_test_build.log"

echo "== [build] Clevis engine plugin and host-free ABI harness =="
bash "$QWEN_PLUGIN_DIR/build_clevis_plugin.sh" 2>&1 | tee "$LOG_DIR/plugin_build.log"
PLUGIN_EXPORTS="$(nm -D --defined-only "$QWEN_PLUGIN_SO" | awk '{print $NF}' | sort)"
if ! grep -qx 'clevis_plugin_descriptor' <<<"$PLUGIN_EXPORTS" || \
   ! grep -qx 'clevis_plugin_entry' <<<"$PLUGIN_EXPORTS"; then
  echo "FAIL: engine plugin missing Clevis entry exports"
  exit 33
fi
g++ -O2 -std=c++17 -Wall -Wextra \
  -I"$ROOT/plugins/common/cpp" \
  "$QWEN_PLUGIN_DIR/tests/plugin_path_harness.cpp" -ldl \
  -o "$BIN_DIR/plugin_path_harness" 2>&1 | tee "$LOG_DIR/plugin_harness_build.log"

RUN_RC=0
export ROOT LOG_DIR BIN_DIR QWEN_MODEL QWEN_PLUGIN_SO BASELINE_OUT EXPECTED_IDS
flock -w 3600 "$LOCK" bash -c '
set -euo pipefail
cd "$ROOT"
echo "== [gpu] pre-run VRAM =="
rocm-smi --showmeminfo vram | tee "$LOG_DIR/rocm_before.txt"

echo "== [gpu] tiny-synth EngineRuntime/W1/W3/W4 integration =="
"$BIN_DIR/test_w5_engine_runtime" "$ROOT/configs" 2>&1 | tee "$LOG_DIR/runtime_test.log"

if [[ "${SI_W5_SKIP_QWEN:-0}" != "1" ]]; then
  if [[ ! -d "$QWEN_MODEL" ]]; then
    echo "SKIP: Qwen4 model not found at $QWEN_MODEL"
  else
    echo "== [gpu] Qwen4 16-token baseline =="
    ./build/shallow-infra-engine \
      --model-dir "$QWEN_MODEL" \
      --prompt "The capital of France is" \
      --max-tokens 16 --gpu --verbose \
      --stats-out "$LOG_DIR/qwen_gpu_stats.json" \
      >"$LOG_DIR/qwen_gpu.out" 2>"$LOG_DIR/qwen_gpu.err"
    cp "$LOG_DIR/qwen_gpu.out" "$LOG_DIR/qwen_gpu.out.copy"
    if [[ -f "$BASELINE_OUT" ]]; then
      if diff -u "$BASELINE_OUT" "$LOG_DIR/qwen_gpu.out" >"$LOG_DIR/qwen_baseline.diff"; then
        echo "PASS: Qwen4 generated text matches $BASELINE_OUT"
      else
        echo "FAIL: Qwen4 generated text differs from baseline"
        cat "$LOG_DIR/qwen_baseline.diff"
        exit 20
      fi
    fi
    if ! grep -qF "generated ids: $EXPECTED_IDS" "$LOG_DIR/qwen_gpu.err"; then
      echo "FAIL: expected ids not found: $EXPECTED_IDS"
      grep -E "generated ids|prompt_ids" "$LOG_DIR/qwen_gpu.err" || true
      exit 21
    fi
    echo "PASS: Qwen4 generated ids match baseline"
    python3 "$ROOT/engine/tests/check_w5_stats.py" "$LOG_DIR/qwen_gpu_stats.json"

    echo "== [gpu] F-FINAL-01 host-free Clevis plugin path =="
    "$BIN_DIR/plugin_path_harness" "$QWEN_PLUGIN_SO" "$QWEN_MODEL" \
      2>&1 | tee "$LOG_DIR/plugin_path_harness.log"

    if [[ "${SI_W5_SKIP_MTP:-0}" != "1" ]]; then
      echo "== [gpu] Qwen4 MTP smoke =="
      ./build/shallow-infra-engine \
        --model-dir "$QWEN_MODEL" \
        --prompt "The capital of France is" \
        --max-tokens 16 --gpu --mtp --mtp-gpu --verbose \
        --stats-out "$LOG_DIR/qwen_mtp_stats.json" \
        --mtp-stats-out "$LOG_DIR/qwen_mtp_stats_out.json" \
        >"$LOG_DIR/qwen_mtp.out" 2>"$LOG_DIR/qwen_mtp.err"
      echo "PASS: MTP process exited 0"
      if [[ -f "$BASELINE_OUT" ]]; then
        diff -u "$BASELINE_OUT" "$LOG_DIR/qwen_mtp.out" >"$LOG_DIR/qwen_mtp_baseline.diff"
      fi
      if ! grep -qF "generated ids: $EXPECTED_IDS" "$LOG_DIR/qwen_mtp.err" && \
         ! grep -qF "[mtp] ids: $EXPECTED_IDS" "$LOG_DIR/qwen_mtp.err"; then
        echo "FAIL: MTP expected ids not found: $EXPECTED_IDS"
        grep -E "\[mtp\] ids:" "$LOG_DIR/qwen_mtp.err" || true
        exit 22
      fi
      SI_W5_EXPECT_MTP_GPU=1 python3 "$ROOT/engine/tests/check_w5_stats.py" \
        "$LOG_DIR/qwen_gpu_stats.json" "$LOG_DIR/qwen_mtp_stats_out.json" "$EXPECTED_IDS"
      grep -E "\[mtp\] ids:|drafts_|acceptance" "$LOG_DIR/qwen_mtp.err" | tail -20 || true
    fi
  fi
fi

echo "== [gpu] post-run VRAM =="
rocm-smi --showmeminfo vram | tee "$LOG_DIR/rocm_after.txt"
' 2>&1 | tee "$LOG_DIR/all_runs.log" || RUN_RC=$?

echo "== hygiene =="
source "$P0_ENV" 2>/dev/null || true
USED_AFTER="$(awk '/VRAM Total Used Memory/{print $NF; exit}' "$LOG_DIR/rocm_after.txt" 2>/dev/null || true)"
echo "post-run VRAM used bytes: ${USED_AFTER:-unknown} (baseline 88506368, tolerance +256MiB)"
if [[ -n "$USED_AFTER" ]] && ! awk -v u="$USED_AFTER" 'BEGIN{exit !(u <= 88506368 + 268435456)}'; then
  echo "WARNING: VRAM did not return near baseline"
  RUN_RC=1
fi
rocm-smi --showpids 2>&1 | tee "$LOG_DIR/rocm_pids_after.log" || true
# Match executed processes owned by this worktree.  A compiler command line or
# a parallel /home/wpp/si-wt/perf-act test process must not be mistaken for a
# residual w5 process; other worktrees are outside this task's control.
residual_found=0
while IFS= read -r pid; do
  [[ -z "$pid" ]] && continue
  cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
  exe="$(readlink "/proc/$pid/exe" 2>/dev/null || true)"
  if [[ "$cwd" == "$ROOT" || "$exe" == "$ROOT"/* ]]; then
    ps -p "$pid" -o pid=,args= || true
    residual_found=1
  fi
done < <(ps -eo pid=,args= | awk '$2 ~ /(^|\/)(shallow-infra-engine|test_w5_engine_runtime)$/ {print $1}')
if [[ "$residual_found" -ne 0 ]]; then
  echo "WARNING: residual W5 process in $ROOT"
  RUN_RC=1
else
  echo "OK: no W5 engine/test process in $ROOT"
fi
if ss -ltnp 2>/dev/null | grep -q ':8080'; then
  echo "WARNING: :8080 listening (llama-server must stay off)"
  RUN_RC=1
else
  echo "OK: :8080 not listening"
fi
kfd_text="$(rocm-smi --showpids 2>/dev/null || true)"
kfd_pids="$(printf '%s\n' "$kfd_text" | awk '/^[[:space:]]*[0-9]+[[:space:]]/ {print $1}')"
if [[ -z "$kfd_pids" ]]; then
  echo "OK: No KFD PIDs currently running"
else
  own_kfd=0
  foreign_kfd=""
  for pid in $kfd_pids; do
    cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
    exe="$(readlink "/proc/$pid/exe" 2>/dev/null || true)"
    if [[ "$cwd" == "$ROOT" || "$exe" == "$ROOT"/* ]]; then
      echo "WARNING: KFD PID $pid belongs to $ROOT"
      own_kfd=1
    else
      foreign_kfd+="$pid "
    fi
  done
  if [[ "$own_kfd" -ne 0 ]]; then
    RUN_RC=1
  else
    echo "INFO: foreign KFD PID(s) from other worktree(s), not touched: ${foreign_kfd:-unknown}"
  fi
fi

if [[ "$RUN_RC" -ne 0 ]]; then
  echo "W5_TESTS: FAILURES (rc=$RUN_RC)"
  exit "$RUN_RC"
fi
echo "W5_TESTS: ALL PASSED"
