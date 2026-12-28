#!/usr/bin/env bash
# D-line independent integration rerun for E PR#5 merge tree 4eed164.
# Global GPU exclusivity: outer flock wraps the WHOLE candidate script
# (including its unlocked hygiene tail). The candidate's own inner flock
# line is removed in a same-dir wrapper copy to avoid nested-flock self
# deadlock (verified: separate open file descriptions conflict).
set -u
ROOT=/home/wpp/si-wt/gpu-audit
T=$ROOT/.review-e
EV=$ROOT/docs/reports/perf_runs/20261228_1405_a00c063_e_pr5_review/w5_4eed
LOCK=/home/wpp/si-wt/.gpu_test.lock
TARGET=4eed164c2f3fc20d192ea052430fc13390ca0308
mkdir -p "$EV/hygiene"
source /home/wpp/shallow-infra-p0/env.sh 2>/dev/null || true
exec > >(tee "$EV/driver.log") 2>&1

echo "=== E4EED driver start $(date '+%F %T') ==="

# 1) verify remote PR head == TARGET
H=""
for i in $(seq 1 60); do
  H=$(gh pr view 5 --repo Nexus-Aethra/shallow-infra --json headRefOid -q .headRefOid 2>/dev/null || true)
  [ "$H" = "$TARGET" ] && break
  echo "wait remote head... got=$H (try $i) $(date +%T)"
  sleep 20
done
echo "remote PR5 head=$H"
[ "$H" = "$TARGET" ] || { echo "FATAL: remote head mismatch"; echo FAIL_REMOTE > /tmp/e4eed/DONE; exit 1; }

# 2) checkout merge tree (tracked changes reset; untracked D harness files stay)
cd "$T" || exit 2
git checkout -f "$TARGET" >/tmp/e4eed/checkout.log 2>&1
echo "checked out: $(git rev-parse HEAD)"
git rev-parse HEAD > "$EV/head.txt"
git status --porcelain | wc -l > "$EV/dirty_count.txt"

# 3) same-dir wrapper copy: remove only the inner flock wrapper line
python3 - <<'PY'
p="engine/tests/run_w5_tests.sh"
s=open(p).read()
old='flock -w 3600 "$LOCK" bash -c \''
n=s.count(old)
assert n==1, f"flock wrapper line count={n}"
s=s.replace(old,"bash -c '")
open("engine/tests/_run_w5_outer.sh","w").write(s)
print("wrapper written")
PY
bash -n engine/tests/_run_w5_outer.sh || { echo "FATAL wrapper syntax"; echo FAIL_WRAPPER > /tmp/e4eed/DONE; exit 3; }
diff -u engine/tests/run_w5_tests.sh engine/tests/_run_w5_outer.sh > "$EV/outer_wrapper.diff" || true
cp engine/tests/run_w5_tests.sh "$EV/run_w5_tests.4eed164.sh"
echo "wrapper diff lines: $(wc -l < "$EV/outer_wrapper.diff")"

snap() {
  local n=$1
  {
    date '+%F %T'
    rocm-smi --showmeminfo vram 2>/dev/null | grep -i "Total Used" || true
    echo "KFD: [$(ls /sys/class/kfd/kfd/proc 2>/dev/null | tr '\n' ' ')]"
    ss -ltn 2>/dev/null | grep -q :8080 && echo ":8080 LISTEN" || echo ":8080 free"
    pgrep -af shallow-infra-engine | grep -v grep || echo no-engine
    pgrep -af test_w5_engine_runtime | grep -v grep || echo no-runtime-test
  } > "$EV/hygiene/$n.txt" 2>&1
}

# 4) wait until GPU physically idle (other agent GPU body); builds may run CPU
for i in $(seq 1 360); do
  k=$(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)
  u=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{print $NF; exit}')
  if [ "$k" -eq 0 ] && [ -n "$u" ] && [ "$u" -le 359039072 ]; then
    echo "gpu idle preflight ok: vram=$u $(date +%T)"; break
  fi
  if [ $((i % 6)) -eq 0 ]; then echo "wait gpu idle kfd=$k vram=$u $(date +%T)"; fi
  sleep 10
done
snap 00_preflight

# 5) outer flock wraps entire candidate wrapper (build + GPU body + hygiene)
echo "=== outer flock acquire+run START $(date '+%T') ==="
flock -w 3600 "$LOCK" bash -c '
  echo "OUTER_LOCK_ACQUIRED $(date "+%T")"
  cd "'"$T"'" || exit 9
  bash engine/tests/_run_w5_outer.sh
  echo $? > "'"$EV"'/w5.exit"
  echo "WRAPPER_EXIT=$(cat "'"$EV"'/w5.exit") $(date "+%T")"
' > "$EV/run.log" 2>&1
echo "=== outer flock returned rc=$? $(date '+%T') ==="

# 6) settle poll + final hygiene
for i in $(seq 1 20); do
  u=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/{print $NF; exit}')
  k=$(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)
  if [ "$k" -eq 0 ] && [ -n "$u" ] && [ "$u" -le 359039072 ]; then
    echo "settled after ${i}x4s: vram=$u kfd=0" > "$EV/hygiene/settle.txt"
    break
  fi
  sleep 4
done
snap 99_final
[ -f "$EV/hygiene/settle.txt" ] || echo "SETTLE_TIMEOUT last_u=$u kfd=$k" > "$EV/hygiene/settle.txt"

# 7) archive candidate logs
rm -rf "$EV/w5-logs"
cp -a "$T/build/w5-logs" "$EV/w5-logs" 2>/dev/null || echo "no w5-logs dir"

echo "=== E4EED driver done $(date '+%F %T') w5.exit=$(cat "$EV/w5.exit" 2>/dev/null) ==="
echo "E4EED_DONE w5_exit=$(cat "$EV/w5.exit" 2>/dev/null) at $(date '+%T')" > /tmp/e4eed/DONE
