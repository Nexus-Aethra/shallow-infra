#!/usr/bin/env bash
# W9-B single canonical run driver (same 5-id prompt / 16 max-tokens 口径 as
# the 20261228 baseline audit).  All SI_W5_* / SI_W5_EXPERT_* knobs are
# inherited from the caller environment, so the sweep driver can vary them.
#
# Usage: b_run_one.sh <label> [engine_binary]
# Outputs under docs/reports/w9_b_runs/<label>/:
#   stdout.log stderr.log stats.json manifest.json vram_samples.txt
#
# Must be invoked under the shared GPU flock by the campaign driver.
set -uo pipefail

LABEL="${1:?label required}"
ENGINE_BIN="${2:-/home/wpp/si-wt/w4-expert/build/shallow-infra-engine}"
WT_ROOT="/home/wpp/si-wt/w4-expert"
RUN_ROOT="$WT_ROOT/docs/reports/w9_b_runs"
RUN_DIR="$RUN_ROOT/$LABEL"
mkdir -p "$RUN_DIR"

# shellcheck disable=SC1091
source /home/wpp/shallow-infra-p0/env.sh 2>/dev/null || true
HELPER_DIR="$WT_ROOT/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906"
export LD_LIBRARY_PATH="$HELPER_DIR:/home/wpp/shallow-infra-runtime/hip-gfx906:${LD_LIBRARY_PATH:-}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

MODEL_DIR="/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL"
PROMPT_IDS="760,6511,314,9338,369" # "The capital of France is" (5 tokens)

vram_used_b() {
  # ROCm 6.3 format: "GPU[0] : VRAM Total Used Memory (B): 90603520"
  rocm-smi --showmeminfo vram 2>/dev/null |
    grep -E 'VRAM Total Used Memory' | head -1 | grep -oE '[0-9,]+$' | tr -d ','
}

BEFORE="$(vram_used_b)"
[ -z "$BEFORE" ] && BEFORE="0"

# 1 Hz VRAM sampler (physical used bytes, best effort).
(
  while true; do
    v="$(vram_used_b)"
    echo "$(date +%s.%N) ${v:-0}" >> "$RUN_DIR/vram_samples.txt"
    sleep 1
  done
) &
SAMPLER_PID=$!

START_EPOCH="$(date +%s.%N)"
"$ENGINE_BIN" \
  --model-dir "$MODEL_DIR" \
  --ids "$PROMPT_IDS" \
  --max-tokens 16 \
  --temp 0 \
  --gpu \
  --verbose \
  --stats-out "$RUN_DIR/stats.json" \
  >"$RUN_DIR/stdout.log" 2>"$RUN_DIR/stderr.log"
RC=$?
END_EPOCH="$(date +%s.%N)"

kill "$SAMPLER_PID" 2>/dev/null
wait "$SAMPLER_PID" 2>/dev/null
AFTER="$(vram_used_b)"
[ -z "$AFTER" ] && AFTER="0"

WALL_MS="$(python3 -c "print(f'{($END_EPOCH-$START_EPOCH)*1000:.1f}')")"
SHA="$(sha256sum "$ENGINE_BIN" | awk '{print $1}')"

python3 - "$RUN_DIR/manifest.json" "$LABEL" "$RC" "$WALL_MS" "$BEFORE" "$AFTER" "$SHA" <<'PY'
import json, os, sys, datetime
out, label, rc, wall_ms, before, after, sha = sys.argv[1:8]
env = {k: v for k, v in os.environ.items() if k.startswith("SI_W5") or k.startswith("SI_W5_EXPERT") or k.startswith("SI_W5_PREDICT")}
man = {
    "label": label,
    "ts": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "rc": int(rc),
    "wall_shell_ms": float(wall_ms),
    "vram_before_b": int(before),
    "vram_after_b": int(after),
    "engine_sha256": sha,
    "args": ["--ids", "760,6511,314,9338,369", "--max-tokens", "16", "--temp", "0", "--gpu", "--verbose"],
    "env": env,
}
with open(out, "w") as f:
    json.dump(man, f, indent=1, ensure_ascii=False)
PY

echo "[$LABEL] rc=$RC wall=${WALL_MS}ms vram_before=$BEFORE after=$AFTER"
exit $RC
