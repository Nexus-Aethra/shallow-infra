#!/usr/bin/env bash
# Targeted tests for the MTP draft GPU adapter (engine/qwen4_mtp_gpu.*).
#
#  1. A/B shadow alignment: SI_MTP_GPU=ab runs the GPU draft step shadowed
#     against the CPU reference for identical inputs; check_mtp_gpu_alignment.py
#     asserts cosine / max-abs / argmax agreement from the JSONL dump.
#  2. Strict GPU run (SI_MTP_GPU=1, canonical bare `--mtp` D=1): generated ids
#     must equal the greedy reference, gpu_forwards>0, and the W4 tentative
#     COW begin/rollback evidence must be intact (semantics unchanged).
#  3. CPU opt-out run (SI_MTP_GPU=0): baseline behaviour, gpu_enabled=0.
#
# Every GPU command is serialized with the shared MI50 flock.  llama-server is
# never started.  This script is additive: it does NOT modify run_w5_tests.sh.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$ENGINE_DIR/.." && pwd)"
LOCK="/home/wpp/si-wt/.gpu_test.lock"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
QWEN_MODEL="${SI_W5_QWEN_MODEL:-/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL}"
EXPECTED_IDS="11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338"
PROMPT="The capital of France is"
LOG_DIR="$ROOT/build/mtp-gpu-tests"
BIN="$ROOT/build/shallow-infra-engine"
CHECKER="$SCRIPT_DIR/check_mtp_gpu_alignment.py"
BASELINE_VRAM=88506368
VRAM_TOL=268435456   # +256 MiB

if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1091
  source "$P0_ENV"
fi

# ---- Build (CPU compile, no GPU lock needed), then re-enter under flock ----
if [[ "${MTP_GPU_TEST_LOCKED:-0}" != "1" ]]; then
  echo "== [build] engine (incremental) =="
  bash "$ENGINE_DIR/build_engine.sh" || { echo "BUILD FAILED"; exit 1; }
  mkdir -p "$(dirname "$LOCK")" "$LOG_DIR"
  exec flock -w 3600 "$LOCK" env MTP_GPU_TEST_LOCKED=1 \
    bash "$0" "$@"
fi

mkdir -p "$LOG_DIR"
cd "$ROOT"
RUN_RC=0

vram_used() {
  rocm-smi --showmeminfo vram 2>/dev/null \
    | awk '/VRAM Total Used Memory/{print $NF; exit}'
}

echo "== [gpu] pre-run VRAM =="
BEFORE="$(vram_used)"
echo "used_bytes=${BEFORE:-unknown} baseline=$BASELINE_VRAM"

run_engine() { # name env-prefix mtp-args extra-env...
  local name="$1"; shift
  local envprefix="$1"; shift
  local mtpargs="$1"; shift
  echo "== [run] $name ($envprefix $mtpargs) =="
  # shellcheck disable=SC2086
  env $envprefix "$BIN" \
    --model-dir "$QWEN_MODEL" --prompt "$PROMPT" \
    --max-tokens 16 --gpu $mtpargs --verbose \
    --mtp-stats-out "$LOG_DIR/${name}.json" \
    "$@" >"$LOG_DIR/${name}.out" 2>"$LOG_DIR/${name}.err"
  local rc=$?
  echo "  exit=$rc"
  grep -F "[mtp] ids:" "$LOG_DIR/${name}.err" | tail -1 || true
  grep -F "[mtp-gpu] ready" "$LOG_DIR/${name}.err" | tail -1 || true
  return $rc
}

# ---- 1. A/B shadow alignment (GPU shadow + authoritative CPU) ----
AB_DIR="$LOG_DIR/ab_dump"
rm -rf "$AB_DIR"; mkdir -p "$AB_DIR"
if [[ ! -d "$QWEN_MODEL" ]]; then
  echo "SKIP: Qwen4 model not found at $QWEN_MODEL"
  RUN_RC=1
else
  if run_engine ab "SI_MTP_GPU=ab SI_MTP_GPU_DUMP_DIR=$AB_DIR" "--mtp 2"; then
    python3 "$CHECKER" align "$AB_DIR" || RUN_RC=1
  else
    echo "FAIL: AB engine run exited non-zero"
    RUN_RC=1
  fi

  # ---- 2. Strict GPU, canonical bare --mtp (D=1): W5 smoke parity ----
  if run_engine gpu_d1 "SI_MTP_GPU=1" "--mtp"; then
    python3 "$CHECKER" strict "$LOG_DIR/gpu_d1.json" "$EXPECTED_IDS" \
      --expect-enabled 1 --min-gpu-forwards 1 || RUN_RC=1
  else
    echo "FAIL: strict GPU D=1 run exited non-zero"
    RUN_RC=1
  fi

  # ---- 2b. Strict GPU D=2 (draft chain + rejection/reseed coverage) ----
  if run_engine gpu_d2 "SI_MTP_GPU=1" "--mtp 2"; then
    python3 "$CHECKER" strict "$LOG_DIR/gpu_d2.json" "$EXPECTED_IDS" \
      --expect-enabled 1 --min-gpu-forwards 1 || RUN_RC=1
  else
    echo "FAIL: strict GPU D=2 run exited non-zero"
    RUN_RC=1
  fi

  # ---- 3. CPU opt-out reference (baseline behaviour) ----
  if run_engine cpu_d2 "SI_MTP_GPU=0" "--mtp 2"; then
    python3 "$CHECKER" strict "$LOG_DIR/cpu_d2.json" "$EXPECTED_IDS" \
      --expect-enabled 0 --min-gpu-forwards 0 || RUN_RC=1
  else
    echo "FAIL: CPU opt-out run exited non-zero"
    RUN_RC=1
  fi

  echo "== [perf] MTP draft timing (ms, engine-internal) =="
  python3 - "$LOG_DIR" <<'PY' || true
import json, sys, os
d = sys.argv[1]
print(f"{'run':8s} {'gpu':>3s} {'fwd':>4s} {'rate':>6s} {'mtp_ms':>9s} "
      f"{'tgt_ms':>9s} {'total_ms':>9s} {'beg/rb':>9s}")
for name in ("gpu_d1", "gpu_d2", "cpu_d2", "ab"):
    p = os.path.join(d, name + ".json")
    if not os.path.exists(p):
        continue
    j = json.load(open(p)); m = j.get("mtp", {})
    pc = j.get("runtime", {}).get("page_cache", {})
    print(f"{name:8s} {m.get('gpu_enabled',0):3d} {m.get('gpu_forwards',0):4d} "
          f"{m.get('acceptance_rate',0):6.3f} {m.get('mtp_ms',0):9.1f} "
          f"{m.get('target_ms',0):9.1f} {m.get('total_ms',0):9.1f} "
          f"{str(pc.get('tentative_begins',0))+'/'+str(pc.get('tentative_rollbacks',0)):>9s}")
PY
fi

# ---- hygiene (scoped to this worktree; parallel lines use other paths) ----
echo "== [gpu] post-run VRAM =="
AFTER="$(vram_used)"
echo "used_bytes=${AFTER:-unknown} (baseline $BASELINE_VRAM, tol +$VRAM_TOL)"
if [[ -n "${AFTER:-}" ]] && \
   ! awk -v u="$AFTER" -v b="$BASELINE_VRAM" -v t="$VRAM_TOL" \
         'BEGIN{exit !(u <= b + t)}'; then
  echo "WARNING: VRAM did not return near baseline"
  RUN_RC=1
fi
if pgrep -af "$ROOT/build/shallow-infra-engine" | grep -v grep; then
  echo "WARNING: residual mtp-gpu engine process"
  RUN_RC=1
else
  echo "OK: no residual mtp-gpu engine process"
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
  echo "MTP_GPU_TESTS: FAILURES (rc=$RUN_RC); logs in $LOG_DIR"
  exit "$RUN_RC"
fi
echo "MTP_GPU_TESTS: ALL PASSED"
