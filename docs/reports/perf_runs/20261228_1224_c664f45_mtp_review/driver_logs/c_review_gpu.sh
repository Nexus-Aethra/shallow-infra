#!/usr/bin/env bash
# C-line MTP stage-2 independent review GPU driver (D line, gpu/gpu-audit).
# One outer flock hold; children skip their own locking via *_LOCKED/HELD.
set -u
LOCK=/home/wpp/si-wt/.gpu_test.lock
REV=/home/wpp/si-wt/gpu-audit/.review-mtp
HELPER=/home/wpp/si-wt/mtp-gpu/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906
export SHALLOW_HIP_RUNTIME="$HELPER"
export LD_LIBRARY_PATH="$HELPER:$REV/build/memory:${LD_LIBRARY_PATH:-}"
source /home/wpp/shallow-infra-p0/env.sh 2>/dev/null || true

echo "[driver] waiting for lock $(date '+%F %T')"
exec 9>>"$LOCK"
if ! flock -w 3600 9; then echo "[driver] LOCK_TIMEOUT"; exit 3; fi
echo "[driver] acquired lock $(date '+%F %T')"

hygiene() {
  echo "--- hygiene $1 $(date +%T)"
  echo "vram: $(rocm-smi --showmeminfo vram 2>/dev/null | grep 'Used Memory')"
  echo "kfd_procs: $(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)"
  echo "engine_pids: $(pgrep -x shallow-infra-e | tr '\n' ' ')"
  echo "llama_pids: $(pgrep -x llama-server | tr '\n' ' ')"
  if ss -ltn 2>/dev/null | grep -q ':8080'; then echo ":8080 BUSY"; else echo ":8080 free"; fi
}
hygiene before | tee /tmp/c_hygiene_before.txt

cd "$REV" || exit 4

echo "=== C suite start $(date +%T) ==="
MTP_GPU_TEST_LOCKED=1 timeout 2400 bash engine/tests/run_mtp_gpu_tests.sh \
  > /tmp/c_suite_run.log 2>&1
echo "C_SUITE_RC=$? end $(date +%T)" | tee /tmp/c_review_gpu.status
tail -6 /tmp/c_suite_run.log

echo "=== D harness MTP sweep GPU-strict D1..4 $(date +%T) ==="
PERF_LOCK_HELD=1 SI_MTP_GPU=1 bash engine/tests/perf/run_perf.sh \
  --mtp-sweep 1,2,3,4 --async-gate --async-repo "$REV" \
  > /tmp/c_harness_sweep.log 2>&1
echo "SWEEP_RC=$? end $(date +%T)" | tee -a /tmp/c_review_gpu.status
tail -4 /tmp/c_harness_sweep.log

echo "=== D harness quick canonical + probe + async $(date +%T) ==="
PERF_LOCK_HELD=1 SI_MTP_GPU=0 bash engine/tests/perf/run_perf.sh \
  --quick --probe --async-gate --async-repo "$REV" \
  > /tmp/c_harness_quick.log 2>&1
echo "QUICK_RC=$? end $(date +%T)" | tee -a /tmp/c_review_gpu.status
tail -4 /tmp/c_harness_quick.log

sleep 3
hygiene after | tee /tmp/c_hygiene_after.txt
echo "[driver] done $(date '+%F %T')" | tee -a /tmp/c_review_gpu.status
