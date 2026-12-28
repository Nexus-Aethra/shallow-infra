#!/usr/bin/env bash
# W8-01 end-to-end performance sweep for the MTP GPU draft.
#
# Runs the same fixed prompt / 16 generated tokens for D=1..4 in both
# SI_MTP_GPU=1 (GPU draft, strict) and SI_MTP_GPU=0 (CPU draft control, still
# --gpu trunk) for R rounds, then emits build/mtp-gpu-tests/perf_sweep.csv and
# a median wall-time markdown table.  GPU commands are flock-serialized.
#
# Usage: bash engine/tests/run_mtp_perf_sweep.sh [rounds]
#   SI_MTP_SWEEP_ROUNDS=3 bash engine/tests/run_mtp_perf_sweep.sh
#
# The GPU MTP path remains an explicit opt-in (default off); this script only
# measures and does not change the default.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$ENGINE_DIR/.." && pwd)"
LOCK="/home/wpp/si-wt/.gpu_test.lock"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
QWEN_MODEL="${SI_W5_QWEN_MODEL:-/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL}"
PROMPT="The capital of France is"
LOG_DIR="$ROOT/build/mtp-gpu-tests/sweep"
BIN="$ROOT/build/shallow-infra-engine"
ROUNDS="${1:-${SI_MTP_SWEEP_ROUNDS:-2}}"

if [[ -f "$P0_ENV" ]]; then source "$P0_ENV"; fi

if [[ "${MTP_SWEEP_LOCKED:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOCK")" "$LOG_DIR"
  exec flock -w 3600 "$LOCK" env MTP_SWEEP_LOCKED=1 \
    SI_MTP_SWEEP_ROUNDS="$ROUNDS" bash "$0" "$@"
fi

mkdir -p "$LOG_DIR"
cd "$ROOT"
RUN_RC=0

for d in 1 2 3 4; do
  for mode in gpu cpu; do
    if [[ "$mode" == "gpu" ]]; then gpuenv="SI_MTP_GPU=1"; else gpuenv="SI_MTP_GPU=0"; fi
    for r in $(seq 1 "$ROUNDS"); do
      name="${mode}_d${d}_r${r}"
      echo "== sweep $name =="
      # shellcheck disable=SC2086
      env $gpuenv "$BIN" \
        --model-dir "$QWEN_MODEL" --prompt "$PROMPT" \
        --max-tokens 16 --gpu --mtp "$d" --verbose \
        --mtp-stats-out "$LOG_DIR/${name}.json" \
        >"$LOG_DIR/${name}.out" 2>"$LOG_DIR/${name}.err" || {
          echo "FAIL: $name exited non-zero"; RUN_RC=1; continue; }
    done
  done
done

# Non-MTP greedy baseline (plain autoregressive path); generation wall is
# emitted as "[gen] wall_ms=..." on stderr.
for r in $(seq 1 "$ROUNDS"); do
  name="base_r${r}"
  echo "== sweep $name (no MTP) =="
  env SI_MTP_GPU=0 "$BIN" \
    --model-dir "$QWEN_MODEL" --prompt "$PROMPT" \
    --max-tokens 16 --gpu --verbose \
    --stats-out "$LOG_DIR/${name}.json" \
    >"$LOG_DIR/${name}.out" 2>"$LOG_DIR/${name}.err" || {
      echo "FAIL: $name exited non-zero"; RUN_RC=1; continue; }
done

python3 - "$LOG_DIR" "$ROUNDS" <<'PY'
import csv, json, os, re, statistics, sys
d, rounds = sys.argv[1], int(sys.argv[2])
rows = []
cells = {}
for mode in ("gpu", "cpu"):
    for D in range(1, 5):
        walls, tgt, acc, mtpms, ev = [], [], [], [], []
        for r in range(1, rounds + 1):
            p = os.path.join(d, f"{mode}_d{D}_r{r}.json")
            if not os.path.exists(p):
                continue
            j = json.load(open(p)); m = j.get("mtp", {})
            walls.append(float(m.get("wall_ms", 0.0)))
            tgt.append(int(m.get("target_forwards", 0)))
            acc.append(float(m.get("acceptance_rate", 0.0)))
            mtpms.append(float(m.get("mtp_ms", 0.0)))
            ev.append((j.get("cleanup", {}).get("gpu", {}) or {}).get("events_live"))
            rows.append({"mode": mode, "D": D, "round": r,
                         "wall_ms": m.get("wall_ms"), "total_ms": m.get("total_ms"),
                         "mtp_ms": m.get("mtp_ms"),
                         "target_forwards": m.get("target_forwards"),
                         "mtp_forwards": m.get("mtp_forwards"),
                         "acceptance_rate": m.get("acceptance_rate"),
                         "gpu_enabled": m.get("gpu_enabled"),
                         "gpu_committed": m.get("gpu_committed_forwards"),
                         "cleanup_events_live": ev[-1]})
        if walls:
            cells[(mode, D)] = (statistics.median(walls),
                                statistics.median(tgt),
                                statistics.median(acc),
                                statistics.median(mtpms))

base_walls, base_decode, base_prefill = [], [], []
for r in range(1, rounds + 1):
    ep = os.path.join(d, f"base_r{r}.err")
    if os.path.exists(ep):
        txt = open(ep, errors="replace").read()
        # Matched scope: gen-full = prefill+decode, same boundary as MTP wall_ms
        # (generate_greedy_mtp prefills inside its timed region).  Fall back to
        # decode-only [gen] for older binaries, but label that clearly.
        mf = re.search(r"\[gen-full\] wall_ms=([0-9.]+)", txt)
        md = re.search(r"\[gen\] wall_ms=([0-9.]+)", txt)
        mp = re.search(r"\[prefill\] wall_ms=([0-9.]+)", txt)
        if mf:
            w = float(mf.group(1)); base_walls.append(w)
        elif md:
            w = float(md.group(1)); base_walls.append(w)
        if md: base_decode.append(float(md.group(1)))
        if mp: base_prefill.append(float(mp.group(1)))
        if base_walls and (mf or md):
            rows.append({"mode": "base", "D": 0, "round": r, "wall_ms": w,
                         "total_ms": "", "mtp_ms": "", "target_forwards": "",
                         "mtp_forwards": "", "acceptance_rate": "",
                         "gpu_enabled": 0, "gpu_committed": "",
                         "cleanup_events_live": ""})
base_med = statistics.median(base_walls) if base_walls else None
base_dec_med = statistics.median(base_decode) if base_decode else None
base_pf_med = statistics.median(base_prefill) if base_prefill else None
base_scope = "prefill+decode" if any(
    "[gen-full]" in open(os.path.join(d, f"base_r{r}.err"), errors="replace").read()
    for r in range(1, rounds + 1) if os.path.exists(os.path.join(d, f"base_r{r}.err"))
) else "decode-only (old binary; NOT same scope as mtp wall_ms)"

with open(os.path.join(d, "perf_sweep.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

print("\n| mode | D | wall_ms median | target_fwd median | acceptance median | mtp_ms median |")
print("|------|---|----------------|-------------------|-------------------|---------------|")
for mode in ("gpu", "cpu"):
    for D in range(1, 5):
        if (mode, D) in cells:
            w, t, a, mm = cells[(mode, D)]
            print(f"| {mode} | {D} | {w:.1f} | {t} | {a:.3f} | {mm:.1f} |")
if base_med is not None:
    print(f"| base | 0 | {base_med:.1f} | - | - | - |")
    print(f"base scope: {base_scope}")
print("\nwall ratio gpu/cpu (<1 means GPU faster than CPU-MTP):")
for D in range(1, 5):
    if ("gpu", D) in cells and ("cpu", D) in cells:
        g = cells[("gpu", D)][0]; c = cells[("cpu", D)][0]
        print(f"  D={D}: gpu={g:.1f} cpu={c:.1f} ratio={g/c:.3f} "
              f"delta={100*(g/c-1):+.1f}%")
if base_med is not None:
    extra = ""
    if base_dec_med is not None and base_pf_med is not None:
        extra = f" [prefill {base_pf_med:.1f} + decode {base_dec_med:.1f} ms]"
    print("\nvs non-MTP greedy baseline (wall median %.1f ms, %s%s; "
          "<1 means MTP-GPU faster):" % (base_med, base_scope, extra))
    for D in range(1, 5):
        if ("gpu", D) in cells:
            g = cells[("gpu", D)][0]
            print(f"  gpu D={D}: {g:.1f} ms ratio={g/base_med:.3f} "
                  f"delta={100*(g/base_med-1):+.1f}%")
print(f"\nwrote {os.path.join(d, 'perf_sweep.csv')}")
PY

# hygiene
echo "== hygiene =="
rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{print "vram_used="$NF}'
if ss -ltnp 2>/dev/null | grep -q ':8080'; then echo "WARNING: :8080 listening"; RUN_RC=1; fi
if ! rocm-smi --showpids 2>/dev/null | grep -q 'No KFD PIDs'; then echo "WARNING: KFD PIDs remain"; RUN_RC=1; fi
if [[ "$RUN_RC" -ne 0 ]]; then echo "PERF_SWEEP: FAILURES"; exit 1; fi
echo "PERF_SWEEP: DONE (diagnostic; GPU MTP remains opt-in default-off)"
