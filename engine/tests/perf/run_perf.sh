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
#   bash engine/tests/perf/run_perf.sh --legacy-w6 /home/wpp/si-wt/reviews/logs/W6_FINAL_20261227_2345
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

log() { printf '[perf] %s\n' "$*" >&2; }
die() { printf '[perf] ERROR: %s\n' "$*" >&2; exit 2; }

usage() { sed -n '2,30p' "$0"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE="quick"; REPS=1; DO_SWEEP=0; DO_ONCE=0; shift ;;
    --full) MODE="full"; shift ;;
    --reps) REPS="$2"; shift 2 ;;
    --no-sweep) DO_SWEEP=0; shift ;;
    --no-once) DO_ONCE=0; shift ;;
    --save-baseline) SAVE_BASELINE=1; shift ;;
    --check) CHECK_REF="$2"; shift 2 ;;
    --legacy-w6) LEGACY_DIR="$2"; shift 2 ;;
    --lock) LOCK_FILE="$2"; shift 2 ;;
    --out) OUT_ROOT_ARG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown arg: $1" ;;
  esac
done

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
    | grep -oE '[0-9]+' | tail -1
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
  done | tr '\n' ' '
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
  local args=(--model-dir "$MODEL_DIR" --ids "$PROMPT_IDS" --max-tokens "$n"
              --temp 0 --verbose --gpu --stats-out "$rd/stats.json")
  if [ "$extra" = "once" ]; then args+=(--once); fi

  local cmd="$ENGINE_BIN ${args[*]}"
  log "=== $label (max_tokens=$n${extra:+ $extra}) ==="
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
  else
    log "done $label wall=${wall}ms vram_after=${vram_after}B residual=[${residual}]"
  fi
  # Small settle so ROCm releases allocations between processes.
  sleep 2
}

set -e
# Canonical repeated runs.
for i in $(seq 1 "$REPS"); do
  run_one "canonical_t16_r${i}" "$MAX_TOKENS"
done

# TPS sweep (single rep per N) for slope / breakdown.
if [ "$DO_SWEEP" = "1" ]; then
  IFS=',' read -ra NS <<< "$SWEEP_NS"
  for n in "${NS[@]}"; do
    [ "$n" = "$MAX_TOKENS" ] && continue
    run_one "sweep_n${n}" "$n"
  done
fi

# Prefill-only run.
if [ "$DO_ONCE" = "1" ]; then
  run_one "once_prefill" "$MAX_TOKENS" once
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
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showmeminfo vram 2>/dev/null | grep -E "Total Memory|Used Memory" > "$OUT_ROOT/vram_after.txt" || true
  VRAM_NOW="$(vram_used_bytes)"
  log "VRAM used after suite: ${VRAM_NOW} B (before ${GPU_USED_BEFORE} B)"
  if [ -n "$GPU_USED_BEFORE" ] && [ -n "$VRAM_NOW" ]; then
    python3 - "$GPU_USED_BEFORE" "$VRAM_NOW" <<'PY' || true
import sys
before, after = int(sys.argv[1]), int(sys.argv[2])
delta = after - before
print(f"[perf] VRAM delta after suite: {delta} B ({delta/2**20:.1f} MiB)")
if delta > 256 * 2**20:
    print("[perf] WARN: VRAM did not return to baseline (+>256 MiB); inspect residual/KFD pids")
PY
  fi
fi

# ---------------------------------------------------------------------------
# Aggregate + report
# ---------------------------------------------------------------------------
META="$(python3 -c "import json;print(json.dumps({'host':'$HOST','commit':'$GIT_COMMIT','dirty_files':'$GIT_DIRTY','model':'$MODEL_DIR','spec':'$SPEC_JSON','prompt_ids':'$PROMPT_IDS','mode':'$MODE','lock':'$LOCK_FILE'},ensure_ascii=False))")"
CHECK_ARG=()
if [ -n "$CHECK_REF" ]; then CHECK_ARG=(--check "$CHECK_REF"); fi
set +e
"$PY" "$SCRIPT_DIR/perf_metrics.py" "$OUT_ROOT" \
  --prompt-n "$PROMPT_N" --max-tokens "$MAX_TOKENS" \
  --meta "$META" \
  --out-json "$OUT_ROOT/metrics.json" --out-md "$OUT_ROOT/report.md" \
  "${CHECK_ARG[@]}"
RC=$?
set -e
log "report: $OUT_ROOT/report.md"
log "metrics: $OUT_ROOT/metrics.json"

if [ "$SAVE_BASELINE" = "1" ]; then
  mkdir -p "$SCRIPT_DIR/baselines"
  cp "$OUT_ROOT/metrics.json" "$SCRIPT_DIR/baselines/dae0f85_fresh_metrics.json"
  cp "$OUT_ROOT/report.md" "$SCRIPT_DIR/baselines/dae0f85_fresh_report.md"
  log "saved baseline copy under engine/tests/perf/baselines/"
fi

exit "$RC"
