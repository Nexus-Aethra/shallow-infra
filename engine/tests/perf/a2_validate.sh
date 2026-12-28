#!/usr/bin/env bash
# W9-B/A2 GPU validation batch (serialized by the shared GPU flock).
# Labels:
#   a2_def_r1        default env (async off): zero-behavior-change gate
#   a2_async_r1/r2   SI_W5_EXPERT_ASYNC_DEMAND=1 canonical + repeat
#   a2_async_dedup  async demand + global poll dedup
#   a2_async_w909    async demand + W9-09 prefill throttle interaction
set -uo pipefail
cd /home/wpp/si-wt/w4-expert
LOCK=/home/wpp/si-wt/.gpu_test.lock
flock -w 3600 "$LOCK" bash -c '
set -uo pipefail
cd /home/wpp/si-wt/w4-expert
run() {
  label="$1"; shift
  echo "=== $label start $(date +%T) env: $*"
  env "$@" bash engine/tests/perf/b_run_one.sh "$label"
  echo "=== $label rc=$? end $(date +%T)"
}
run a2_def_r1
run a2_async_r1 SI_W5_EXPERT_ASYNC_DEMAND=1
run a2_async_r2 SI_W5_EXPERT_ASYNC_DEMAND=1
run a2_async_dedup SI_W5_EXPERT_ASYNC_DEMAND=1 SI_W5_EXPERT_POLL_DEDUP=1
run a2_async_w909 SI_W5_EXPERT_ASYNC_DEMAND=1 SI_W5_EXPERT_PREFILL_STEPS=5 SI_W5_EXPERT_PREFILL_MAX=-1
echo A2_BATCH_DONE
'
