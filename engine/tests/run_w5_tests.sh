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
PLUGIN_DIR="$ROOT/plugins/shallow-infra-backend-hip-gfx906"
HELPER_DIR="$PLUGIN_DIR/build/hip-gfx906"
HELPER="$HELPER_DIR/libshallow_infra_hip_gfx906.so"
MEM_LIB="$ROOT/build/memory/libshallow_infra_memory.a"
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

echo "== [build] memory + helper + engine =="
bash "$ROOT/memory/build_memory.sh" "$ROOT/build/memory" >/dev/null
if [[ ! -f "$HELPER" ]]; then
  bash "$PLUGIN_DIR/build_hip_gfx906.sh" "$HELPER_DIR"
fi
bash "$ENGINE_DIR/build_engine.sh" 2>&1 | tee "$LOG_DIR/engine_build.log"

echo "== [build] test_w5_engine_runtime =="
ENGINE_SRCS=()
for src in "$ENGINE_DIR"/*.cpp; do
  base="$(basename "$src" .cpp)"
  [[ "$base" == "main" ]] && continue
  ENGINE_SRCS+=("$src")
done
g++ -O2 -std=c++17 -Wall -Wextra \
  -I"$ENGINE_DIR" -I"$PLUGIN_DIR/cpp" -I"$ROOT/memory/include" \
  "$ENGINE_DIR/tests/test_w5_engine_runtime.cpp" "${ENGINE_SRCS[@]}" "$MEM_LIB" \
  -L"$HELPER_DIR" -lshallow_infra_hip_gfx906 \
  -L"$ROCM_PATH/lib" -lamdhip64 \
  -Wl,-rpath,"$HELPER_DIR" -Wl,-rpath,"$ROCM_PATH/lib" \
  -o "$BIN_DIR/test_w5_engine_runtime" 2>&1 | tee "$LOG_DIR/runtime_test_build.log"

RUN_RC=0
export ROOT LOG_DIR BIN_DIR QWEN_MODEL BASELINE_OUT EXPECTED_IDS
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

    if [[ "${SI_W5_SKIP_MTP:-0}" != "1" ]]; then
      echo "== [gpu] Qwen4 MTP smoke =="
      ./build/shallow-infra-engine \
        --model-dir "$QWEN_MODEL" \
        --prompt "The capital of France is" \
        --max-tokens 16 --gpu --mtp --verbose \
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
      python3 "$ROOT/engine/tests/check_w5_stats.py" \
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
if pgrep -af '[s]hallow-infra-engine|[t]est_w5_engine_runtime'; then
  echo "WARNING: residual W5 process"
  RUN_RC=1
else
  echo "OK: no W5 engine/test process"
fi
if ss -ltnp 2>/dev/null | grep -q ':8080'; then
  echo "WARNING: :8080 listening (llama-server must stay off)"
  RUN_RC=1
else
  echo "OK: :8080 not listening"
fi
if ! rocm-smi --showpids 2>/dev/null | grep -q 'No KFD PIDs'; then
  echo "WARNING: KFD PIDs remain"
  RUN_RC=1
fi

if [[ "$RUN_RC" -ne 0 ]]; then
  echo "W5_TESTS: FAILURES (rc=$RUN_RC)"
  exit "$RUN_RC"
fi
echo "W5_TESTS: ALL PASSED"
