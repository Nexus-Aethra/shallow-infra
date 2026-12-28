#!/usr/bin/env bash
# Targeted tests for the MTP draft GPU adapter (engine/qwen4_mtp_gpu.*).
#
# Coverage (W8 audit follow-up):
#  1. A/B shadow alignment: SI_MTP_GPU=ab runs the GPU draft step shadowed
#     against the CPU reference for identical inputs; check_mtp_gpu_alignment.py
#     asserts cosine / max-abs / argmax agreement from the JSONL dump.
#  2. Strict GPU runs D=1..4 (SI_MTP_GPU=1): generated ids equal the greedy
#     reference, committed GPU forwards >0, private EC/PM telemetry present, and
#     the W4 tentative COW begin/rollback evidence on the TRUNK PageManager is
#     intact (semantics unchanged).
#  3. CPU control runs D=1..4 (SI_MTP_GPU=0, still --gpu so the only delta is the
#     MTP adapter): ids match and cleanup.gpu.events_live has no positive leak
#     delta vs the matched GPU run (W8-04); events_live is flat across D.
#  4. Auto-mode fallback under injected faults (SI_MTP_GPU_FAULT=init|session|
#     step): the dispatcher replays recorded inputs on CPU and still emits the
#     reference ids with gpu_enabled=0 (W8-02/W8-07).
#  5. --mtp-reset-check: two generations separated by engine.reset() +
#     SessionManager::resetSession() reproduce identical ids with the adapter
#     still session-valid (W8-02 supported reset path).
#
# GPU MTP is an explicit opt-in (default SI_MTP_GPU=cpu); the canonical
# run_w5_tests.sh smoke passes --mtp-gpu to retain GPU coverage.
#
# Every GPU command is serialized with the shared MI50 flock.  llama-server is
# never started.  This script is additive: it does NOT modify run_w5_tests.sh
# except the explicit --mtp-gpu opt-in there.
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
EVENTS_TOL="${SI_MTP_EVENTS_TOL:-16}"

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

# /proc-scoped residual scan: matches the engine exe by basename and only this
# worktree's cwd, so the bash wrapper argv (which may contain the binary path)
# can never self-match the way `pgrep -af <path>` does.
residual_engine() {
  local found=0 p pid exe cwd
  for p in /proc/[0-9]*; do
    pid="${p#/proc/}"
    exe="$(readlink "$p/exe" 2>/dev/null || true)"
    case "$exe" in
      *shallow-infra-engine)
        cwd="$(readlink "$p/cwd" 2>/dev/null || true)"
        if [[ "$cwd" == "$ROOT" ]]; then
          echo "  residual pid=$pid exe=$exe cwd=$cwd"
          found=1
        fi
        ;;
    esac
  done
  # Return 0 (success) when a residual WAS found so `if residual_engine` warns.
  if [[ "$found" -ne 0 ]]; then return 0; fi
  return 1
}

residual_llama() {
  local found=0 p exe
  for p in /proc/[0-9]*; do
    exe="$(readlink "$p/exe" 2>/dev/null || true)"
    case "$exe" in *llama-server) echo "  residual llama-server ${p#/proc/}"; found=1;; esac
  done
  if [[ "$found" -ne 0 ]]; then return 0; fi
  return 1
}

echo "== [gpu] pre-run VRAM =="
BEFORE="$(vram_used)"
echo "used_bytes=${BEFORE:-unknown} baseline=$BASELINE_VRAM"

run_engine() { # name env-prefix mtp-args [extra engine args...]
  local name="$1"; shift
  local envprefix="$1"; shift
  local mtpargs="$1"; shift
  echo "== [run] $name ($envprefix $mtpargs $*) =="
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

check_strict() { # name expect_enabled [extra checker args...]
  local name="$1" expect="$2"; shift 2
  python3 "$CHECKER" strict "$LOG_DIR/${name}.json" "$EXPECTED_IDS" \
    --expect-enabled "$expect" --min-gpu-forwards 1 "$@" || RUN_RC=1
}

if [[ ! -d "$QWEN_MODEL" ]]; then
  echo "SKIP: Qwen4 model not found at $QWEN_MODEL"
  RUN_RC=1
else
  # ---- 1. A/B shadow alignment (GPU shadow + authoritative CPU) ----
  AB_DIR="$LOG_DIR/ab_dump"
  rm -rf "$AB_DIR"; mkdir -p "$AB_DIR"
  if run_engine ab "SI_MTP_GPU=ab SI_MTP_GPU_DUMP_DIR=$AB_DIR" "--mtp 2"; then
    python3 "$CHECKER" align "$AB_DIR" || RUN_RC=1
  else
    echo "FAIL: AB engine run exited non-zero"; RUN_RC=1
  fi

  # ---- 2. Strict GPU D=1..4 ----
  if run_engine gpu_d1 "SI_MTP_GPU=1" "--mtp"; then
    check_strict gpu_d1 1
  else echo "FAIL: strict GPU D=1 run exited non-zero"; RUN_RC=1; fi

  for d in 2 3 4; do
    if run_engine "gpu_d${d}" "SI_MTP_GPU=1" "--mtp ${d}"; then
      check_strict "gpu_d${d}" 1
    else echo "FAIL: strict GPU D=${d} run exited non-zero"; RUN_RC=1; fi
  done

  # ---- 3. CPU controls D=1..4 (same --gpu trunk, MTP draft on CPU) ----
  for d in 1 2 3 4; do
    if run_engine "cpu_d${d}" "SI_MTP_GPU=0" "--mtp ${d}"; then
      check_strict "cpu_d${d}" 0 --min-gpu-forwards 0
    else echo "FAIL: CPU D=${d} run exited non-zero"; RUN_RC=1; fi
  done

  # ---- 4. Auto-mode fault injection -> CPU replay fallback (W8-02/07) ----
  if run_engine fault_init "SI_MTP_GPU=auto SI_MTP_GPU_FAULT=init" "--mtp 2"; then
    check_strict fault_init 0 --min-gpu-forwards 0
  else echo "FAIL: fault_init run exited non-zero"; RUN_RC=1; fi

  if run_engine fault_session "SI_MTP_GPU=auto SI_MTP_GPU_FAULT=session" "--mtp 2"; then
    check_strict fault_session 0 --min-gpu-forwards 0
    grep -q "session invalidated" "$LOG_DIR/fault_session.err" \
      || { echo "FAIL: fault_session did not hit session-invalidation path"; RUN_RC=1; }
  else echo "FAIL: fault_session run exited non-zero"; RUN_RC=1; fi

  if run_engine fault_step \
       "SI_MTP_GPU=auto SI_MTP_GPU_FAULT=step SI_MTP_GPU_FAULT_AFTER=2" "--mtp 2"; then
    check_strict fault_step 0 --min-gpu-forwards 0
    grep -q "disabling GPU MTP" "$LOG_DIR/fault_step.err" \
      || { echo "FAIL: fault_step did not trigger replay fallback"; RUN_RC=1; }
  else echo "FAIL: fault_step run exited non-zero"; RUN_RC=1; fi

  # ---- 5. reset / multi-generation session lifecycle (W8-02) ----
  if run_engine reset_check "SI_MTP_GPU=1" "--mtp 2" --mtp-reset-check; then
    check_strict reset_check 1 --require-session-valid
    if grep -qF "[mtp-reset-check] PASS" "$LOG_DIR/reset_check.err"; then
      echo "  reset-check marker PASS"
    else
      echo "FAIL: missing [mtp-reset-check] PASS marker"
      grep -F "[mtp-reset-check]" "$LOG_DIR/reset_check.err" || true
      RUN_RC=1
    fi
  else echo "FAIL: reset_check run exited non-zero"; RUN_RC=1; fi

  # ---- 6. W8-04 private EC/PM event lifecycle: gpu-vs-cpu delta + D slope ----
  for d in 1 2 3 4; do
    if [[ -f "$LOG_DIR/gpu_d${d}.json" && -f "$LOG_DIR/cpu_d${d}.json" ]]; then
      python3 "$CHECKER" events "$LOG_DIR/gpu_d${d}.json" "$LOG_DIR/cpu_d${d}.json" \
        --tol "$EVENTS_TOL" || RUN_RC=1
    fi
  done
  python3 "$CHECKER" slope \
    "$LOG_DIR/gpu_d1.json" "$LOG_DIR/gpu_d2.json" \
    "$LOG_DIR/gpu_d3.json" "$LOG_DIR/gpu_d4.json" \
    --tol "$EVENTS_TOL" || RUN_RC=1

  # ---- 7. Performance / accounting table (W8-01) ----
  echo "== [perf] MTP accounting (engine-internal ms; wall incl. setup) =="
  python3 - "$LOG_DIR" <<'PY' | tee "$LOG_DIR/perf_table.txt"
import csv, json, os, sys
d = sys.argv[1]
names = ["gpu_d1","gpu_d2","gpu_d3","gpu_d4","cpu_d1","cpu_d2","cpu_d3","cpu_d4",
         "fault_init","fault_session","fault_step","reset_check","ab"]
rows = []
print(f"{'run':13s} {'gpu':>3s} {'sh/cm':>9s} {'D':>2s} {'rate':>6s} "
      f"{'tgtF':>4s} {'mtpF':>4s} {'mtp_ms':>9s} {'wall_ms':>9s} "
      f"{'beg/rb':>9s} {'evCln':>6s} {'ecUp':>5s}")
for name in names:
    p = os.path.join(d, name + ".json")
    if not os.path.exists(p):
        continue
    j = json.load(open(p)); m = j.get("mtp", {})
    pc = j.get("runtime", {}).get("page_cache", {})
    cl = j.get("cleanup", {}).get("gpu", {}).get("events_live", "")
    mg = j.get("mtp_gpu") or {}
    ecup = (mg.get("ec") or {}).get("assignment_uploads", "")
    sh = m.get("gpu_shadow_forwards", 0); cm = m.get("gpu_committed_forwards", 0)
    beg = pc.get("tentative_begins", 0); rb = pc.get("tentative_rollbacks", 0)
    print(f"{name:13s} {m.get('gpu_enabled',0):3d} {str(sh)+'/'+str(cm):>9s} "
          f"{m.get('D',0):2d} {m.get('acceptance_rate',0):6.3f} "
          f"{m.get('target_forwards',0):4d} {m.get('mtp_forwards',0):4d} "
          f"{m.get('mtp_ms',0):9.1f} {m.get('wall_ms',0):9.1f} "
          f"{str(beg)+'/'+str(rb):>9s} {str(cl):>6s} {str(ecup):>5s}")
    rows.append({k: m.get(k) for k in (
        "enabled","D","rounds","drafts_proposed","drafts_accepted","acceptance_rate",
        "mtp_forwards","target_forwards","seed_forwards","mtp_ms","target_ms",
        "total_ms","wall_ms","final_pos","gpu_enabled","gpu_forwards",
        "gpu_shadow_forwards","gpu_committed_forwards")})
    rows[-1]["run"] = name
    rows[-1]["cleanup_events_live"] = cl
    rows[-1]["ec_assignment_uploads"] = ecup
with open(os.path.join(d, "perf_table.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"\nwrote {d}/perf_table.csv")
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
if residual_engine; then
  echo "WARNING: residual mtp-gpu engine process"
  RUN_RC=1
else
  echo "OK: no residual mtp-gpu engine process"
fi
if residual_llama; then
  echo "WARNING: residual llama-server"
  RUN_RC=1
else
  echo "OK: no llama-server"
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
