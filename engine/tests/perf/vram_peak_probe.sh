#!/usr/bin/env bash
# =============================================================================
# vram_peak_probe.sh — sample MI50 VRAM used bytes at 1 Hz during one canonical
# dae0f85 run, to distinguish pool CAPACITY (arena reservations) from active
# lease bytes.  Serialized with the same flock as run_perf.sh.
#
# Usage: bash engine/tests/perf/vram_peak_probe.sh [max_tokens]
# Output: docs/reports/perf_runs/vram_probe_<ts>/vram_samples.csv + summary
# =============================================================================
set -u -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
LOCK_FILE="${LOCK_FILE:-/home/wpp/si-wt/.gpu_test.lock}"
SI_ENV_SH="${SI_ENV_SH:-/home/wpp/shallow-infra-p0/env.sh}"
ENGINE_BIN="${ENGINE_BIN:-$ROOT/build/shallow-infra-engine}"
MODEL_DIR="${MODEL_DIR:-/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL}"
SPEC_JSON="${SPEC_JSON:-$ROOT/configs/qwen4-35b-a3b.json}"
PROMPT_IDS="${PROMPT_IDS:-760,6511,314,9338,369}"
MAX_TOKENS="${1:-16}"

[ -x "$ENGINE_BIN" ] || { echo "missing $ENGINE_BIN" >&2; exit 2; }
[ -f "$SI_ENV_SH" ] && source "$SI_ENV_SH"
HELPER_DIR="$ROOT/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906"
[ -d "$HELPER_DIR" ] && export LD_LIBRARY_PATH="$HELPER_DIR:$ROOT/build/memory:${LD_LIBRARY_PATH:-}"
export SI_W5_SPEC="$SPEC_JSON"

if [ "${PERF_LOCK_HELD:-0}" != "1" ]; then
  exec 9>>"$LOCK_FILE"
  flock -w 1800 9
fi

OUT="$ROOT/docs/reports/perf_runs/vram_probe_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "ts,used_bytes" > "$OUT/vram_samples.csv"

sample_loop() {
  while true; do
    local b
    b="$(rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'Used Memory \(B\)' \
         | grep -oE '[0-9]+' | tail -1)"
    echo "$(date +%s),${b:-0}" >> "$OUT/vram_samples.csv"
    sleep 1
  done
}
sample_loop &
SAMPLER=$!

set +e
timeout --signal=TERM --kill-after=15s 900s "$ENGINE_BIN" \
  --model-dir "$MODEL_DIR" --ids "$PROMPT_IDS" --max-tokens "$MAX_TOKENS" \
  --temp 0 --verbose --gpu --stats-out "$OUT/stats.json" \
  >"$OUT/stdout.log" 2>"$OUT/stderr.log"
RC=$?
set -e
kill "$SAMPLER" 2>/dev/null || true
wait "$SAMPLER" 2>/dev/null || true

python3 - "$OUT" "$RC" <<'PY'
import csv, sys, json, pathlib
out = pathlib.Path(sys.argv[1]); rc = int(sys.argv[2])
rows = []
with open(out / "vram_samples.csv") as f:
    for r in csv.DictReader(f):
        try: rows.append(int(r["used_bytes"]))
        except ValueError: pass
rows = [x for x in rows if x > 0]
base = rows[0] if rows else 0
peak = max(rows) if rows else 0
last = rows[-1] if rows else 0
summary = {
    "exit_code": rc, "samples": len(rows),
    "vram_first_bytes": base, "vram_peak_bytes": peak,
    "vram_last_bytes": last,
    "vram_peak_mib": round(peak / 2**20, 1),
    "vram_peak_over_first_mib": round((peak - base) / 2**20, 1),
    "vram_last_over_first_mib": round((last - base) / 2**20, 1),
}
(out / "vram_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
echo "probe dir: $OUT"
exit "$RC"
