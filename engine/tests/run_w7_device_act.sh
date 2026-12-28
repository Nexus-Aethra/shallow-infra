#!/usr/bin/env bash
# W7-01 Stage-3 P2 regression gate: SI_W7_DEVICE_ACT=1 device-resident HC chain.
#
# Runs the SAME 16-token Qwen4 GPU inference twice under the shared exclusive
# GPU flock -- once default (flag off, legacy host-boundary path) and once with
# SI_W7_DEVICE_ACT=1 -- then check_w7_device_act.py asserts id/text parity,
# expert-scheduling parity, strict host-sync/boundary reduction and sync
# pipeline hygiene.  Also checks VRAM / :8080 / leftover processes.
#
# Usage: bash engine/tests/run_w7_device_act.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$ENGINE_DIR/.." && pwd)"
PLUGIN_DIR="$ROOT/plugins/shallow-infra-backend-hip-gfx906"
BUILD_DIR="$ROOT/build/w7-device-act"
LOG_DIR="$BUILD_DIR/logs"
LOCK="${W7_GPU_LOCK:-/home/wpp/si-wt/.gpu_test.lock}"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
QWEN_MODEL="${QWEN_MODEL:-/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL}"
EXPECTED_IDS="11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338"
ENGINE_BIN="$ROOT/build/shallow-infra-engine"

if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
: "${ROCM_PATH:?ROCM_PATH missing after sourcing $P0_ENV}"
export PATH="$ROCM_PATH/bin:$PATH"
# This worktree's own HIP helper matches its engine sources; the shared
# runtime helper under /home/wpp/shallow-infra-runtime can be newer/drifted.
export SHALLOW_HIP_RUNTIME="$PLUGIN_DIR/build/hip-gfx906"

mkdir -p "$LOG_DIR"

if [[ ! -d "$QWEN_MODEL" ]]; then
  echo "SKIP: Qwen4 model not found at $QWEN_MODEL"
  exit 3
fi

echo "== build engine (incremental) =="
( cd "$ENGINE_DIR" && bash build_engine.sh ) 2>&1 | tee "$LOG_DIR/build_engine.log"
[[ -x "$ENGINE_BIN" ]] || { echo "FAIL: engine binary missing: $ENGINE_BIN" >&2; exit 4; }

echo "== pre-run VRAM =="
rocm-smi --showmeminfo vram 2>&1 | tee "$LOG_DIR/rocm_before.txt" || true
BEFORE_USED="$(awk '/VRAM Total Used Memory/{print $NF; exit}' "$LOG_DIR/rocm_before.txt" 2>/dev/null || true)"
echo "pre-run VRAM used bytes: ${BEFORE_USED:-unknown}"

echo "== run default + DEVICE_ACT under flock: $LOCK =="
RUN_RC=0
flock -w 3600 "$LOCK" bash -c '
  set -euo pipefail
  cd "'"$ROOT"'"
  COMMON=(--model-dir "'"$QWEN_MODEL"'" --prompt "The capital of France is" \
          --max-tokens 16 --gpu --verbose)

  echo "---- default (SI_W7_DEVICE_ACT=0) ----"
  SI_W7_DEVICE_ACT=0 ./build/shallow-infra-engine "${COMMON[@]}" \
    --stats-out "'"$LOG_DIR"'/def_stats.json" \
    >"'"$LOG_DIR"'/def.out" 2>"'"$LOG_DIR"'/def.err"

  echo "---- SI_W7_DEVICE_ACT=1 ----"
  SI_W7_DEVICE_ACT=1 ./build/shallow-infra-engine "${COMMON[@]}" \
    --stats-out "'"$LOG_DIR"'/dev_stats.json" \
    >"'"$LOG_DIR"'/dev.out" 2>"'"$LOG_DIR"'/dev.err"
' || RUN_RC=$?

if [[ "$RUN_RC" -ne 0 ]]; then
  echo "FAIL: one of the engine runs exited $RUN_RC" >&2
  exit "$RUN_RC"
fi

echo "== parity / reduction checks =="
python3 "$SCRIPT_DIR/check_w7_device_act.py" \
  "$LOG_DIR/def_stats.json" "$LOG_DIR/dev_stats.json" \
  "$LOG_DIR/def.err" "$LOG_DIR/dev.err" \
  "$LOG_DIR/def.out" "$LOG_DIR/dev.out" "$EXPECTED_IDS" \
  | tee "$LOG_DIR/check.log"

echo
echo "== hygiene (poll up to ~40s for driver VRAM release) =="
rocm-smi --showpids 2>&1 | tee "$LOG_DIR/rocm_pids_after.log" || true
ss -ltnp 2>/dev/null | grep ':8080' || echo "8080 not listening"
pgrep -af '[s]hallow-infra-engine' || echo "no shallow-infra-engine process"

# rocm-smi can briefly return non-zero / stale-high VRAM right after process
# exit while the KFD release is still in flight; poll until within tolerance.
USED_NOW=""
for _ in $(seq 1 10); do
  USED_NOW="$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{print $NF; exit}' || true)"
  if [[ -n "$USED_NOW" ]] && awk -v u="$USED_NOW" 'BEGIN{exit !(u <= 88506368 + 268435456)}'; then
    break
  fi
  sleep 4
done
echo "VRAM before=${BEFORE_USED:-unknown} after=${USED_NOW:-query-failed} (tolerance +256MiB over 88506368)"
if [[ -z "$USED_NOW" ]]; then
  echo "FAIL: could not query post-run VRAM" >&2
  exit 5
fi
if ! awk -v u="$USED_NOW" 'BEGIN{exit !(u <= 88506368 + 268435456)}'; then
  echo "FAIL: post-run VRAM above tolerance after settle" >&2
  exit 5
fi
KFD_OK=0
for _ in $(seq 1 5); do
  if rocm-smi --showpids 2>/dev/null | grep -q 'No KFD PIDs'; then KFD_OK=1; break; fi
  sleep 3
done
if [[ "$KFD_OK" -ne 1 ]]; then
  echo "FAIL: KFD PIDs still present after settle" >&2
  exit 6
fi
echo "DEVICE_ACT_RUNNER_OK"
