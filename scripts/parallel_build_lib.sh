# Shared parallel compilation helper for repository build scripts.
#
# Callers build a bash array of shell-quoted command strings using:
#   printf -v qcmd '%q ' "${cmd[@]}"; CMDS+=("$qcmd")
# and call: si_parallel_run <jobs> <log_dir> <array_name>
# Link order is NEVER taken from completion order: callers construct OBJS from
# their deterministic source list and link with the exact original order.

si_parallel_jobs() {
  local n="${BUILD_JOBS:-}"
  if [[ -z "$n" ]]; then
    n="$(nproc 2>/dev/null || echo 8)"
    (( n > 20 )) && n=20
  fi
  if ! [[ "$n" =~ ^[0-9]+$ ]] || (( n < 1 )); then
    echo "ERROR: BUILD_JOBS must be a positive integer (got '$n')" >&2
    return 1
  fi
  printf '%s\n' "$n"
}

# Runs CMDS in parallel batches of at most <jobs> processes, keeping memory
# bounded (typical g++/hipcc TU uses ~0.3-0.6 GiB). On any failure, prints the
# full compiler log for every failed job and returns 1.
si_parallel_run() {
  local jobs="$1" log_dir="$2" arr_name="$3"
  local -n _cmds="$arr_name"
  local total=${#_cmds[@]}
  local failed=0 i k
  local -a batch_pids=()
  mkdir -p "$log_dir"
  for ((i = 0; i < total; i += jobs)); do
    batch_pids=()
    for ((k = i; k < i + jobs && k < total; k++)); do
      ( eval "${_cmds[$k]}" ) >"$log_dir/job-$k.log" 2>&1 &
      batch_pids+=("$!")
    done
    for ((k = 0; k < ${#batch_pids[@]}; k++)); do
      if ! wait "${batch_pids[$k]}"; then
        echo "ERROR: compile job $((i + k)) failed:" >&2
        cat "$log_dir/job-$((i + k)).log" >&2
        failed=1
      fi
    done
    if (( failed != 0 )); then
      # Wait for any remaining children of this batch before exiting.
      wait 2>/dev/null || true
      return 1
    fi
  done
}
