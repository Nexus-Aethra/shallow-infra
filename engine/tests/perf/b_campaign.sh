#!/usr/bin/env bash
# W9-B GPU campaign: pristine before / B-default / W9-09 throttle / admission /
# slot sweep / poll-dedup.  Every run goes through b_run_one.sh with the frozen
# binary under the shared GPU flock.  Failed runs (e.g. slots=128 OOM) are
# recorded and do not abort the sweep.
set -uo pipefail

WT="/home/wpp/si-wt/w4-expert"
RUN="$WT/engine/tests/perf/b_run_one.sh"
PRISTINE="/tmp/engine_base_a7c2f36"
BIN="/tmp/engine_w9b_v1"
LOG="/tmp/w9b_campaign.log"
LOCK="/home/wpp/si-wt/.gpu_test.lock"

: > "$LOG"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

run() { # label binary [env assignments...]
  local label="$1" bin="$2"; shift 2
  log "=== START $label (env: $*)"
  env "$@" bash "$RUN" "$label" "$bin" >>"$LOG" 2>&1
  local rc=$?
  log "=== DONE  $label rc=$rc"
  # hygiene safety net: never leave an engine holding VRAM
  pkill -f "/tmp/engine_w9b_v1|/tmp/engine_base_a7c2f36|build/shallow-infra-engine" 2>/dev/null || true
  sleep 2
  return 0
}

exec 9>"$LOCK"
if ! flock -w 3600 9; then
  log "ERROR: flock acquire failed"
  exit 1
fi
log "flock acquired"
source /home/wpp/shallow-infra-p0/env.sh 2>/dev/null || true
RO="$(/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep 'VRAM Total Used Memory' | head -1 | grep -oE '[0-9,]+$' | tr -d ',' || echo na)"
log "VRAM used at lock: $RO"

# ---- Phase 0: pristine a7c2f36 before (base_pristine_r1 already on disk) ----
run base_pristine_r2 "$PRISTINE"
run base_pristine_r3 "$PRISTINE"

# ---- Phase 1: B binary, all knobs default (must reproduce baseline) ----
run b_def_r1 "$BIN"
run b_def_r2 "$BIN"
run b_def_r3 "$BIN"

# ---- Phase 2: W9-09 prefill prefetch throttle ----
run w909_p5skip "$BIN" SI_W5_EXPERT_PREFILL_STEPS=5 SI_W5_EXPERT_PREFILL_MAX=-1
run w909_p5c2   "$BIN" SI_W5_EXPERT_PREFILL_STEPS=5 SI_W5_EXPERT_PREFILL_MAX=2
run w909_p5c4   "$BIN" SI_W5_EXPERT_PREFILL_STEPS=5 SI_W5_EXPERT_PREFILL_MAX=4
run w909_p3skip "$BIN" SI_W5_EXPERT_PREFILL_STEPS=3 SI_W5_EXPERT_PREFILL_MAX=-1

# ---- Phase 3: predictor admission gates (prefill throttle off) ----
run adm_dec1   "$BIN" SI_W5_EXPERT_DECODE_MAX=1
run adm_dec2   "$BIN" SI_W5_EXPERT_DECODE_MAX=2
run adm_wm16   "$BIN" SI_W5_EXPERT_PREFETCH_MIN_FREE=16
run adm_conf05 "$BIN" SI_W5_PREDICT_MIN_PROB=0.05

# ---- Phase 4: W9-02 global poll dedup ----
run poll_dedup1 "$BIN" SI_W5_EXPERT_POLL_DEDUP=1

# ---- Phase 5: slot sweep 16..128 (102 == default, reuse b_def_*) ----
for s in 16 32 48 64 72 96 112 128; do
  run "slots_s${s}" "$BIN" SI_W5_EXPERT_SLOTS=$s
done
run slots_s64_r2 "$BIN" SI_W5_EXPERT_SLOTS=64
run slots_s64_r3 "$BIN" SI_W5_EXPERT_SLOTS=64
if [ -f "$WT/docs/reports/w9_b_runs/slots_s128/stats.json" ]; then
  run slots_s128_r2 "$BIN" SI_W5_EXPERT_SLOTS=128
  run slots_s128_r3 "$BIN" SI_W5_EXPERT_SLOTS=128
else
  log "skip slots_s128 reps: first run produced no stats.json (likely OOM)"
fi

RO2="$(/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep 'VRAM Total Used Memory' | head -1 | grep -oE '[0-9,]+$' | tr -d ',' || echo na)"
log "VRAM used at release: $RO2"
log "CAMPAIGN ALL DONE"
flock -u 9
