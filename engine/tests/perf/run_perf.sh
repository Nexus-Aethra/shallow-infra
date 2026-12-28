#!/usr/bin/env bash
# =============================================================================
# run_perf.sh — repeatable W5/W6 GPU performance regression & profiling driver
#
# Runs the shallow-infra engine binary (default: this worktree's dae0f85
# build) on the 16GB MI50 with a fixed greedy prompt, collecting:
#   * per-forward / prefill / decode TPS breakdown (stderr timing lines)
#   * host_syncs, H2D/D2H bytes, copy/compute ops (stats.json runtime.gpu)
#   * expert demand/prefetch hit rates, loads, evictions, expert H2D bytes
#   * predictor feedback counters (hits/compared; 0 = feedback not wired)
#   * VRAM pool accounting, lease/event residue after cleanup
#   * generated token ids for deterministic correctness comparison
#
# Every GPU run is serialized with flock /home/wpp/si-wt/.gpu_test.lock.
# The script only executes binaries and writes under OUT_ROOT; it never edits
# engine sources and never touches other worktrees.
#
# Usage:
#   bash engine/tests/perf/run_perf.sh --quick
#   bash engine/tests/perf/run_perf.sh --full [--reps 3] [--check REF.json]
#   bash engine/tests/perf/run_perf.sh --capacity-gate [--capacity-check REF.json]
#                                     [--check OLD_REF.json] [--probe-n 36]
#   bash engine/tests/perf/run_perf.sh --capacity-gate --async-gate \
#                                     [--async-baseline REF.json] [--async-repo PATH]
#   bash engine/tests/perf/run_perf.sh --mtp 1 --mtp-sweep 1,2,3,4 [--no-once]
#   bash engine/tests/perf/run_perf.sh --legacy-w6 /home/wpp/si-wt/reviews/logs/W6_FINAL_20261227_2345
#
# Modes:
#   --mtp [D]            run canonical reps through the engine MTP path (D=1 default)
#   --mtp-sweep "1,2,3,4" one t16 run per draft depth D (labels mtp_d<D>_t16)
#   --capacity-gate      3 canonical + cap_n1/8/20/32/36 slope series + once +
#                        1Hz physical VRAM probe at n36; emits both gates
#                        (override N list with --cap-ns 1,8,20,32,36,40)
#   --check REF.json     legacy w6 threshold gate (DEFAULT_THRESHOLDS, unchanged)
#   --capacity-check R   capacity-aware gate vs same-capacity reference aggregate
#   --async-gate         Stage 3 true-async gate: runs check_async_blocking.py
#                        on --async-repo (default this worktree), parses the
#                        async contract, and emits gate_async.{json,md,exit}.
#                        Old w6 / capacity / async gates stay independent and
#                        their thresholds are never modified by this flag.
#   --async-baseline R   a7c2 before baseline for TPS/H2D regression rows
#   --async-static-json  reuse a precomputed checker JSON instead of scanning
#
# Env overrides:
#   ENGINE_BIN, MODEL_DIR, SPEC_JSON, PROMPT_IDS, LOCK_FILE, OUT_ROOT,
#   SI_ENV_SH (default /home/wpp/shallow-infra-p0/env.sh), TIMEOUT_S,
#   SI_W5_POSITIONS (unset = engine default 64; set e.g. 256 for longer context)
# =============================================================================
set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PY="$(command -v python3 || echo python3)"

LOCK_FILE="${LOCK_FILE:-/home/wpp/si-wt/.gpu_test.lock}"
SI_ENV_SH="${SI_ENV_SH:-/home/wpp/shallow-infra-p0/env.sh}"
ENGINE_BIN="${ENGINE_BIN:-$ROOT/build/shallow-infra-engine}"
MODEL_DIR="${MODEL_DIR:-/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL}"
SPEC_JSON="${SPEC_JSON:-$ROOT/configs/qwen4-35b-a3b.json}"
PROMPT_IDS="${PROMPT_IDS:-760,6511,314,9338,369}"   # "The capital of France is"
PROMPT_N="${PROMPT_N:-5}"
MAX_TOKENS="${MAX_TOKENS:-16}"
TIMEOUT_S="${TIMEOUT_S:-900}"
REPS=3
SWEEP_NS="1,8,16,32"
DO_SWEEP=1
DO_ONCE=1
SAVE_BASELINE=0
CHECK_REF=""
LEGACY_DIR=""
MODE="full"
MTP_D=0
MTP_SWEEP=""
CAP_GATE=0
CAP_SWEEP_NS="1,8,20,32,36"
DO_PROBE=0
PROBE_N=36
CAP_CHECK_REF=""
EXPECTED_IDS="11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338"
EXPECTED_TEXT="Paris. The capital of France is not London"
ASYNC_GATE=0
ASYNC_REPO="$ROOT"
ASYNC_REF="$SCRIPT_DIR/baselines/a7c2f36_stage3_async_baseline.json"
ASYNC_STATIC=""
ASYNC_ALLOWLIST="$SCRIPT_DIR/baselines/async_allowlist.json"
ENGINE_FAIL=0

log() { printf '[perf] %s\n' "$*" >&2; }
die() { printf '[perf] ERROR: %s\n' "$*" >&2; exit 2; }

usage() { sed -n '2,40p' "$0"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE="quick"; REPS=1; DO_SWEEP=0; DO_ONCE=0; shift ;;
    --full) MODE="full"; shift ;;
    --reps) REPS="$2"; shift 2 ;;
    --no-sweep) DO_SWEEP=0; shift ;;
    --no-once) DO_ONCE=0; shift ;;
    --save-baseline) SAVE_BASELINE=1; shift ;;
    --check) CHECK_REF="$2"; shift 2 ;;
    --capacity-check) CAP_CHECK_REF="$2"; shift 2 ;;
    --capacity-gate)
      CAP_GATE=1; MODE="capacity-gate"; DO_SWEEP=0; DO_ONCE=1; DO_PROBE=1; shift ;;
    --probe) DO_PROBE=1; shift ;;
    --no-probe) DO_PROBE=0; shift ;;
    --probe-n) PROBE_N="$2"; shift 2 ;;
    --sweep-ns) SWEEP_NS="$2"; shift 2 ;;
    --cap-ns) CAP_SWEEP_NS="$2"; shift 2 ;;
    --mtp)
      # Accept bare `--mtp` (D=1) or `--mtp D`.
      if [ $# -ge 2 ] && [[ "$2" =~ ^[0-9]+$ ]]; then MTP_D="$2"; shift 2; else MTP_D=1; shift; fi ;;
    --mtp-sweep) MTP_SWEEP="$2"; shift 2 ;;
    --expected-ids) EXPECTED_IDS="$2"; shift 2 ;;
    --no-expected-ids) EXPECTED_IDS=""; shift ;;
    --expected-text) EXPECTED_TEXT="$2"; shift 2 ;;
    --no-expected-text) EXPECTED_TEXT=""; shift ;;
    --async-gate) ASYNC_GATE=1; shift ;;
    --async-repo) ASYNC_REPO="$2"; shift 2 ;;
    --async-baseline) ASYNC_REF="$2"; shift 2 ;;
    --async-static-json) ASYNC_STATIC="$2"; shift 2 ;;
    --async-allowlist) ASYNC_ALLOWLIST="$2"; shift 2 ;;
    --legacy-w6) LEGACY_DIR="$2"; shift 2 ;;
    --lock) LOCK_FILE="$2"; shift 2 ;;
    --out) OUT_ROOT_ARG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown arg: $1" ;;
  esac
done

# Explicit --mtp D mode is incompatible with the engine's --once prefill-only
# branch (the MTP branch has no --once path).  A pure --mtp-sweep invocation
# also skips the normal once run; when combined with --capacity-gate the
# normal once run is still part of the gate suite and is kept.
if [ "$MTP_D" -gt 0 ] || [ -n "$MTP_SWEEP" ]; then
  # MTP-focused runs do not need the legacy normal-TPS sweep; the MTP sweep
  # itself supplies the D series.  (Capacity gate disables it too.)
  DO_SWEEP=0
fi
if [ "$MTP_D" -gt 0 ] || { [ -n "$MTP_SWEEP" ] && [ "$CAP_GATE" != "1" ]; }; then
  DO_ONCE=0
fi
# Report meta mode must reflect the actual invocation (capacity-gate keeps
# priority when combined with an MTP sweep).
if [ "$CAP_GATE" != "1" ]; then
  if [ -n "$MTP_SWEEP" ]; then MODE="mtp-sweep";
  elif [ "$MTP_D" -gt 0 ]; then MODE="mtp"; fi
fi

# ---------------------------------------------------------------------------
# Legacy mode: parse an existing W6 audit directory, no GPU needed.
# ---------------------------------------------------------------------------
if [ -n "$LEGACY_DIR" ]; then
  OUT_ROOT="${OUT_ROOT_ARG:-$ROOT/docs/reports/perf_runs/legacy_w6_$(date +%Y%m%d_%H%M%S)}"
  mkdir -p "$OUT_ROOT"
  "$PY" "$SCRIPT_DIR/perf_metrics.py" --legacy-w6 "$LEGACY_DIR" \
    --prompt-n "$PROMPT_N" --max-tokens "$MAX_TOKENS" \
    --out-json "$OUT_ROOT/metrics.json" --out-md "$OUT_ROOT/report.md"
  log "legacy report: $OUT_ROOT/report.md"
  exit $?
fi

# ---------------------------------------------------------------------------
# Serialize the whole GPU section with flock on fd 9.  If the caller already
# wraps this script in `flock ... bash run_perf.sh`, export PERF_LOCK_HELD=1
# to avoid a second, self-conflicting open-file-description lock.
# ---------------------------------------------------------------------------
if [ "${PERF_LOCK_HELD:-0}" != "1" ] && [ "${PERF_NO_LOCK:-0}" != "1" ]; then
  LOCK_WAIT="${PERF_LOCK_WAIT:-1800}"
  mkdir -p "$(dirname "$LOCK_FILE")"
  log "acquiring flock $LOCK_FILE (wait up to ${LOCK_WAIT}s) ..."
  exec 9>>"$LOCK_FILE"
  flock -w "$LOCK_WAIT" 9 || die "failed to acquire flock $LOCK_FILE"
  log "lock acquired"
fi

# ---------------------------------------------------------------------------
# Environment & preflight
# ---------------------------------------------------------------------------
[ -x "$ENGINE_BIN" ] || die "engine binary not found/executable: $ENGINE_BIN (run engine/build_engine.sh first)"
[ -d "$MODEL_DIR" ] || die "model dir missing: $MODEL_DIR"
[ -f "$SPEC_JSON" ] || die "spec missing: $SPEC_JSON"
[ -f "$SI_ENV_SH" ] && source "$SI_ENV_SH"

# Ensure the worktree-built HIP helper is found even without rpath.
HELPER_DIR="$ROOT/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906"
[ -d "$HELPER_DIR" ] && export LD_LIBRARY_PATH="$HELPER_DIR:$ROOT/build/memory:${LD_LIBRARY_PATH:-}"
export SI_W5_SPEC="$SPEC_JSON"
# SI_W5_POSITIONS intentionally inherited if set by caller; engine default 64.

GIT_COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
HOST="$(hostname)"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT="${OUT_ROOT_ARG:-$ROOT/docs/reports/perf_runs/${TS}_${GIT_COMMIT:0:8}_${MODE}}"
mkdir -p "$OUT_ROOT"
log "output: $OUT_ROOT"
log "commit=$GIT_COMMIT dirty_files=$GIT_DIRTY host=$HOST"

vram_used_bytes() {
  # rocm-smi lines look like:
  #   GPU[0] : VRAM Total Used Memory (B): 88506368
  # There are two colons, so take the LAST integer on the "Used Memory" line
  # (the GPU index in "GPU[0]" is an earlier integer).
  rocm-smi --showmeminfo vram 2>/dev/null \
    | grep -E "Used Memory \(B\)" \
    | grep -oE '[0-9]+' | tail -1 || true
}

residual_pids() {
  # PID-only match (never -a, which would dump other agents' env/cmdline).
  # pgrep -f can match a wrapping `bash -c` whose argv contains the pattern,
  # so additionally require /proc/<pid>/comm to be the engine binary
  # (kernel truncates comm to 15 chars: "shallow-infra-e").  Other lanes'
  # residuals are reported but never killed.
  for p in $(pgrep -f "shallow-infra-engine" 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    [ "$p" = "$PPID" ] && continue
    local comm
    comm="$(cat "/proc/$p/comm" 2>/dev/null || true)"
    case "$comm" in
      shallow-infra*) echo "$p" ;;
    esac
  done | tr '\n' ' ' || true
}

GPU_USED_BEFORE=""
if command -v rocm-smi >/dev/null 2>&1; then
  GPU_USED_BEFORE="$(vram_used_bytes)"
  log "VRAM used before suite: ${GPU_USED_BEFORE} B"
  rocm-smi --showmeminfo vram 2>/dev/null | grep -E "Total Memory|Used Memory" > "$OUT_ROOT/vram_before.txt" || true
  rocm-smi --showpids 2>/dev/null > "$OUT_ROOT/kfd_pids_before.txt" || true
fi

CHILD_PID=""
cleanup_trap() {
  if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
    log "killing leftover child $CHILD_PID"
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    sleep 2
    kill -KILL "$CHILD_PID" 2>/dev/null || true
  fi
}
trap cleanup_trap EXIT INT TERM

# ---------------------------------------------------------------------------
# One engine run
# ---------------------------------------------------------------------------
run_one() {
  local label="$1"; local n="$2"; local extra="${3:-}"
  local rd="$OUT_ROOT/$label"
  mkdir -p "$rd"
  local mtp_d="${CUR_MTP_D:-0}"
  local do_once="${CUR_ONCE:-0}"
  local args=(--model-dir "$MODEL_DIR" --ids "$PROMPT_IDS" --max-tokens "$n"
              --temp 0 --verbose --gpu)
  if [ "$mtp_d" -gt 0 ]; then
    # MTP branch writes its JSON to --mtp-stats-out (and appends cleanup there).
    args+=(--mtp "$mtp_d" --mtp-stats-out "$rd/stats.json")
  else
    args+=(--stats-out "$rd/stats.json")
  fi
  if [ "$do_once" = "1" ] || [ "$extra" = "once" ]; then args+=(--once); fi

  local cmd="$ENGINE_BIN ${args[*]}"
  log "=== $label (max_tokens=$n${extra:+ $extra}${mtp_d:+ mtpD=$mtp_d}) ==="
  local t0; t0=$(date +%s.%N)
  set +e
  timeout --signal=TERM --kill-after=15s "${TIMEOUT_S}s" \
    "$ENGINE_BIN" "${args[@]}" >"$rd/stdout.log" 2>"$rd/stderr.log" &
  CHILD_PID=$!
  wait "$CHILD_PID"; local rc=$?
  CHILD_PID=""
  set -e
  local t1; t1=$(date +%s.%N)
  local wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", (b-a)*1000}')
  echo "$rc" > "$rd/exit_code"

  local vram_after=""
  if command -v rocm-smi >/dev/null 2>&1; then
    vram_after="$(vram_used_bytes)"
  fi
  local residual
  residual="$(residual_pids)"

  if ! python3 - "$rd/manifest.json" <<PY
import json, os, sys
def opt_int(v):
    try: return int(v) if v else None
    except ValueError: return None
man = {
  "label": "$label", "timestamp": "$(date -Iseconds)",
  "git_commit": "$GIT_COMMIT", "git_dirty": int("$GIT_DIRTY"),
  "binary": "$ENGINE_BIN", "model_dir": "$MODEL_DIR", "spec": "$SPEC_JSON",
  "command": "$cmd", "prompt_n": int("$PROMPT_N"), "max_tokens": int("$n"),
  "mode": "${extra:-generate}", "exit_code": int("$rc"),
  "mtp_d": int("$mtp_d"), "once": bool("$do_once" == "1" or "$extra" == "once"),
  "wall_shell_ms": float("$wall"),
  "vram_before_bytes": opt_int("$GPU_USED_BEFORE"),
  "vram_after_bytes": opt_int("$vram_after"),
  "residual_pids": [int(x) for x in "$residual".split() if x.isdigit()],
  "env": {k: os.environ.get(k) for k in
          ["SI_W5_SPEC","SI_W5_POSITIONS","SI_W5_COMPAT_MB","SI_W5_KV_PAGES",
           "SI_W5_EXPERT_SLOTS","SI_W5_CHAIN_DEBUG","LD_LIBRARY_PATH"]
          if os.environ.get(k) is not None},
}
json.dump(man, open(sys.argv[1],"w"), ensure_ascii=False, indent=2)
PY
  then
    log "WARNING: manifest write failed for $label (run artifacts preserved)"
  fi

  if [ "$rc" -ne 0 ]; then
    log "WARNING: $label exited rc=$rc (see $rd/stderr.log)"
    ENGINE_FAIL=$((ENGINE_FAIL + 1))
  else
    log "done $label wall=${wall}ms vram_after=${vram_after}B residual=[${residual}]"
  fi
  # Small settle so ROCm releases allocations between processes.
  sleep 2
}

# Run one call with per-call MTP/once overrides.
run_with() {
  local mtp="$1" once="$2"; shift 2
  CUR_MTP_D="$mtp" CUR_ONCE="$once" run_one "$@"
  CUR_MTP_D=0; CUR_ONCE=0
}

set -e
# Canonical repeated runs: normal greedy, or MTP at explicit --mtp D.
# A pure --mtp-sweep invocation skips the normal canonical block (the sweep
# itself supplies mtp_dN_t16 runs); otherwise it would add REPS redundant runs.
if [ "$MTP_D" -gt 0 ]; then
  for i in $(seq 1 "$REPS"); do
    run_with "$MTP_D" 0 "mtp_d${MTP_D}_canonical_t16_r${i}" "$MAX_TOKENS"
  done
elif [ -z "$MTP_SWEEP" ] || [ "$CAP_GATE" = "1" ]; then
  # Normal canonical reps are required by the capacity gate even when an MTP
  # sweep is appended to the same invocation.
  for i in $(seq 1 "$REPS"); do
    run_with 0 0 "canonical_t16_r${i}" "$MAX_TOKENS"
  done
fi

# Capacity-aware N sweep: fixed pool sizing, varying generation length.
if [ "$CAP_GATE" = "1" ]; then
  IFS=',' read -ra CNS <<< "$CAP_SWEEP_NS"
  for n in "${CNS[@]}"; do
    run_with 0 0 "cap_n${n}" "$n"
  done
fi

# Legacy TPS sweep (single rep per N) for slope / breakdown.
if [ "$DO_SWEEP" = "1" ]; then
  IFS=',' read -ra NS <<< "$SWEEP_NS"
  for n in "${NS[@]}"; do
    [ "$n" = "$MAX_TOKENS" ] && continue
    run_with 0 0 "sweep_n${n}" "$n"
  done
fi

# MTP draft-depth sweep (one t16 run per D).
if [ -n "$MTP_SWEEP" ]; then
  IFS=',' read -ra DS <<< "$MTP_SWEEP"
  for d in "${DS[@]}"; do
    run_with "$d" 0 "mtp_d${d}_t16" "$MAX_TOKENS"
  done
fi

# Prefill-only run (normal mode only; MTP branch has no --once path).
if [ "$DO_ONCE" = "1" ]; then
  run_with 0 1 "once_prefill" "$MAX_TOKENS" once
fi

# ---------------------------------------------------------------------------
# Hygiene: no residual engine process; VRAM returned near baseline.
# ---------------------------------------------------------------------------
sleep 3
RESIDUAL="$(residual_pids)"
if [ -n "$RESIDUAL" ]; then
  log "WARNING: residual engine processes after suite: $RESIDUAL (reported, not killed)"
  echo "$RESIDUAL" > "$OUT_ROOT/residual_pids.txt"
else
  log "no residual engine process"
fi
VRAM_DELTA_BYTES=""
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showmeminfo vram 2>/dev/null | grep -E "Total Memory|Used Memory" > "$OUT_ROOT/vram_after_preprobe.txt" || true
  VRAM_NOW="$(vram_used_bytes)"
  log "VRAM used after runs: ${VRAM_NOW} B (before ${GPU_USED_BEFORE} B)"
  if [ -n "$GPU_USED_BEFORE" ] && [ -n "$VRAM_NOW" ]; then
    VRAM_DELTA_BYTES=$((VRAM_NOW - GPU_USED_BEFORE))
    python3 - "$GPU_USED_BEFORE" "$VRAM_NOW" <<'PY' || true
import sys
before, after = int(sys.argv[1]), int(sys.argv[2])
delta = after - before
print(f"[perf] VRAM delta after runs: {delta} B ({delta/2**20:.1f} MiB)")
if delta > 256 * 2**20:
    print("[perf] WARN: VRAM did not return to baseline (+>256 MiB); inspect residual/KFD pids")
PY
  fi
fi

# ---------------------------------------------------------------------------
# Optional 1Hz physical VRAM peak probe (separate engine process, same lock).
# ---------------------------------------------------------------------------
if [ "$DO_PROBE" = "1" ]; then
  log "physical VRAM peak probe (n=$PROBE_N, 1Hz) ..."
  PROBE_CONSOLE="$OUT_ROOT/vram_probe_console.log"
  set +e
  PERF_LOCK_HELD=1 LOCK_FILE="$LOCK_FILE" \
    bash "$SCRIPT_DIR/vram_peak_probe.sh" "$PROBE_N" >"$PROBE_CONSOLE" 2>&1
  PROBE_RC=$?
  set -e
  log "probe rc=$PROBE_RC (see $PROBE_CONSOLE)"
  PROBE_DIR="$(grep -oE '/[^ ]*vram_probe_[0-9]{8}_[0-9]{6}' "$PROBE_CONSOLE" | tail -1 || true)"
  mkdir -p "$OUT_ROOT/vram_probe"
  if [ -n "$PROBE_DIR" ] && [ -f "$PROBE_DIR/vram_summary.json" ]; then
    cp "$PROBE_DIR/vram_summary.json" "$PROBE_DIR/vram_samples.csv" "$OUT_ROOT/vram_probe/" 2>/dev/null || true
  fi
  sleep 3
  if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi --showmeminfo vram 2>/dev/null | grep -E "Total Memory|Used Memory" > "$OUT_ROOT/vram_after.txt" || true
    VRAM_NOW2="$(vram_used_bytes)"
    if [ -n "$GPU_USED_BEFORE" ] && [ -n "$VRAM_NOW2" ]; then
      VRAM_DELTA_BYTES=$((VRAM_NOW2 - GPU_USED_BEFORE))
      log "VRAM delta after probe: ${VRAM_DELTA_BYTES} B"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Aggregate + report (legacy w6 gate and capacity-aware gate are independent)
# ---------------------------------------------------------------------------
# Stage 3 async gate: static blocking-pattern scan of the candidate tree.
# The checker exits 0 even when verdict=BLOCKED; the parser gate decides FAIL.
STATIC_USED=""
if [ "$ASYNC_GATE" = "1" ]; then
  if [ -n "$ASYNC_STATIC" ] && [ -f "$ASYNC_STATIC" ]; then
    STATIC_USED="$ASYNC_STATIC"
    log "async static scan reused: $STATIC_USED"
  else
    STATIC_USED="$OUT_ROOT/async_static.json"
    STATIC_MD="$OUT_ROOT/async_static.md"
    AL_ARGS=()
    [ -f "$ASYNC_ALLOWLIST" ] && AL_ARGS=(--allowlist "$ASYNC_ALLOWLIST")
    log "async static scan: $ASYNC_REPO (allowlist=${ASYNC_ALLOWLIST})"
    set +e
    "$PY" "$SCRIPT_DIR/check_async_blocking.py" --repo "$ASYNC_REPO" \
      "${AL_ARGS[@]}" --json-out "$STATIC_USED" --md-out "$STATIC_MD"
    STATIC_RC=$?
    set -e
    log "async static scan rc=$STATIC_RC (verdict in async_static.json)"
  fi
fi

META="$(python3 -c "import json;print(json.dumps({'host':'$HOST','commit':'$GIT_COMMIT','dirty_files':'$GIT_DIRTY','model':'$MODEL_DIR','spec':'$SPEC_JSON','prompt_ids':'$PROMPT_IDS','mode':'$MODE','mtp_d':'$MTP_D','mtp_sweep':'$MTP_SWEEP','capacity_gate':'$CAP_GATE','async_gate':'$ASYNC_GATE','async_repo':'$ASYNC_REPO','lock':'$LOCK_FILE'},ensure_ascii=False))")"
PARSER_ARGS=("$OUT_ROOT" --prompt-n "$PROMPT_N" --max-tokens "$MAX_TOKENS"
             --meta "$META"
             --out-json "$OUT_ROOT/metrics.json" --out-md "$OUT_ROOT/report.md")
[ -n "$CHECK_REF" ] && PARSER_ARGS+=(--check "$CHECK_REF")
[ -n "$CAP_CHECK_REF" ] && PARSER_ARGS+=(--capacity-check "$CAP_CHECK_REF")
[ -n "$EXPECTED_IDS" ] && PARSER_ARGS+=(--expected-ids "$EXPECTED_IDS")
[ -n "$VRAM_DELTA_BYTES" ] && PARSER_ARGS+=(--vram-delta-bytes "$VRAM_DELTA_BYTES")
if [ -f "$OUT_ROOT/vram_probe/vram_summary.json" ]; then
  PARSER_ARGS+=(--vram-probe-json "$OUT_ROOT/vram_probe/vram_summary.json")
fi
if [ "$ASYNC_GATE" = "1" ]; then
  [ -f "$ASYNC_REF" ] && PARSER_ARGS+=(--async-check "$ASYNC_REF")
  [ -n "$STATIC_USED" ] && PARSER_ARGS+=(--async-static-json "$STATIC_USED")
  [ -n "$EXPECTED_TEXT" ] && PARSER_ARGS+=(--expected-text "$EXPECTED_TEXT")
fi
set +e
"$PY" "$SCRIPT_DIR/perf_metrics.py" "${PARSER_ARGS[@]}"
RC=$?
set -e
log "report: $OUT_ROOT/report.md"
log "metrics: $OUT_ROOT/metrics.json"

# Split gate outputs into standalone artifacts + per-gate exit codes.
"$PY" "$SCRIPT_DIR/perf_metrics.py" --extract-gates "$OUT_ROOT/metrics.json" --out-dir "$OUT_ROOT" || true
"$PY" - "$OUT_ROOT" <<'PY' || true
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
status = {}
for name in ("gate_old_w6", "gate_capacity", "gate_async"):
    p = d / f"{name}.json"
    if not p.exists():
        status[name] = "skipped"
        continue
    g = json.loads(p.read_text())
    rc = 2 if g and g.get("verdict") == "FAIL" else 0
    (d / f"{name}.exit").write_text(str(rc))
    status[name] = f"{g.get('verdict') if g else 'null'}(exit={rc})"
print("[perf] gate status: old_w6=%s capacity=%s async=%s" % (
    status.get("gate_old_w6", "skipped"), status.get("gate_capacity", "skipped"),
    status.get("gate_async", "skipped")))
PY
echo "$ENGINE_FAIL" > "$OUT_ROOT/suite.exit"

if [ "$SAVE_BASELINE" = "1" ]; then
  mkdir -p "$SCRIPT_DIR/baselines"
  cp "$OUT_ROOT/metrics.json" "$SCRIPT_DIR/baselines/${GIT_COMMIT:0:8}_fresh_metrics.json"
  cp "$OUT_ROOT/report.md" "$SCRIPT_DIR/baselines/${GIT_COMMIT:0:8}_fresh_report.md"
  log "saved baseline copy under engine/tests/perf/baselines/${GIT_COMMIT:0:8}_fresh_*"
fi

# Final suite rc:
#  * any engine run failure -> 2
#  * capacity-gate mode: capacity gate FAIL -> 2; the legacy w6 gate keeps its
#    own gate_old_w6.exit (against the pre-capacity 04408ad reference its two
#    capacity-mismatch rows are EXPECTED to FAIL), but does not flip the suite
#    rc here -- the gates are reported independently as required.
#  * async gate FAIL (gate_async.exit=2) always flips the suite rc to 2.
#  * other modes: parser rc (legacy --check FAIL -> 2) is preserved.
if [ "$ENGINE_FAIL" -gt 0 ]; then
  RC=2
elif [ "$CAP_GATE" = "1" ]; then
  # Capacity mode deliberately isolates the legacy w6 gate: its two
  # capacity-mismatch rows are EXPECTED to FAIL against the pre-capacity ref.
  RC=0
  CAP_RC=0
  [ -f "$OUT_ROOT/gate_capacity.exit" ] && CAP_RC="$(cat "$OUT_ROOT/gate_capacity.exit")"
  [ "$CAP_RC" = "2" ] && RC=2
  ASYNC_RC=0
  [ -f "$OUT_ROOT/gate_async.exit" ] && ASYNC_RC="$(cat "$OUT_ROOT/gate_async.exit")"
  [ "$ASYNC_RC" = "2" ] && RC=2
  log "capacity-gate mode: suite rc=$RC; capacity.exit=$CAP_RC " \
      "async.exit=$ASYNC_RC legacy gate_old_w6.exit=$(cat "$OUT_ROOT/gate_old_w6.exit" 2>/dev/null || echo n/a) (independent)"
elif [ "$ASYNC_GATE" = "1" ]; then
  # Non-capacity async run: preserve parser RC (covers legacy --check FAIL),
  # and enforce the async gate exit file explicitly.
  ASYNC_RC=0
  [ -f "$OUT_ROOT/gate_async.exit" ] && ASYNC_RC="$(cat "$OUT_ROOT/gate_async.exit")"
  [ "$ASYNC_RC" = "2" ] && RC=2
  log "async-gate mode: suite rc=$RC (parser rc); async.exit=$ASYNC_RC"
fi
exit "$RC"
