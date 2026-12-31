#!/usr/bin/env bash
# CPU-only tests for backend driver contract, ModelMemoryService and ModelSlot.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${TMPDIR:-/tmp}/si-model-slot-tests"
mkdir -p "$OUT"
CXX="${CXX:-g++}"

NEXUSDB_REAL_LIB="${NEXUSDB_LIB:-}"
if [[ -z "$NEXUSDB_REAL_LIB" ]]; then
  for cand in \
    /home/wpp/nexus/NexusDB/target/release/libnexusdb.so \
    /home/wpp/nexus/NexusDB/target/debug/libnexusdb.so \
    /home/wpp/nexus/NexusDB/.worktrees/vram-engine/target/release/libnexusdb.so \
    /home/wpp/nexus/NexusDB/.worktrees/vram-engine/target/debug/libnexusdb.so; do
    if [[ -f "$cand" ]]; then NEXUSDB_REAL_LIB="$cand"; break; fi
  done
fi

run_suite() {
  local tag="$1"; shift
  local extra=("$@")
  local dir="$OUT/$tag"; mkdir -p "$dir"
  local flags=(-std=c++17 -O2 -Wall -Wextra -Werror "${extra[@]}")
  echo "==== model-slot suite [$tag] ===="

  "$CXX" "${flags[@]}" -I"$ROOT/memory/include" -I"$ROOT/memory/tests" \
    "$ROOT/memory/tests/test_driver_contract.cpp" \
    "$ROOT/memory/src/vram_manager.cpp" "$ROOT/memory/src/nexusdb_adapter.cpp" \
    -o "$dir/test_driver_contract"
  "$dir/test_driver_contract"

  "$CXX" "${flags[@]}" -I"$ROOT/engine" -I"$ROOT/memory/include" -I"$ROOT/memory/tests" \
    "$ROOT/engine/tests/test_model_memory_service.cpp" \
    "$ROOT/engine/memory/model_memory_service.cpp" \
    "$ROOT/memory/src/vram_manager.cpp" "$ROOT/memory/src/nexusdb_adapter.cpp" \
    -o "$dir/test_model_memory_service"
  "$dir/test_model_memory_service"

  "$CXX" "${flags[@]}" -I"$ROOT/engine" \
    "$ROOT/engine/tests/test_model_slots.cpp" "$ROOT/engine/memory/model_slot.cpp" \
    -o "$dir/test_model_slots"
  "$dir/test_model_slots"

  "$CXX" "${flags[@]}" -I"$ROOT/engine" \
    "$ROOT/engine/tests/test_backend_automation.cpp" "$ROOT/engine/memory/model_slot.cpp" \
    -o "$dir/test_backend_automation"
  "$dir/test_backend_automation"

  "$CXX" "${flags[@]}" -I"$ROOT/engine" -I"$ROOT/plugins/shallow-infra-backend-mi50/cpp" \
    "$ROOT/plugins/shallow-infra-backend-mi50/tests/test_gfx906_automation.cpp" \
    "$ROOT"/plugins/shallow-infra-backend-mi50/cpp/automation/gfx906_automation*.cpp \
    -o "$dir/test_gfx906_automation"
  "$dir/test_gfx906_automation"

  if [[ -n "$NEXUSDB_REAL_LIB" ]]; then
    "$CXX" "${flags[@]}" -I"$ROOT/engine" -I"$ROOT/memory/include" -I"$ROOT/memory/tests" \
      "$ROOT/engine/tests/test_nexusdb_model_slot_authority.cpp" \
      "$ROOT/engine/memory/nexusdb_model_slot_authority.cpp" \
      "$ROOT/engine/memory/model_slot.cpp" "$ROOT/engine/memory/model_memory_service.cpp" \
      "$ROOT/memory/src/vram_manager.cpp" "$ROOT/memory/src/nexusdb_adapter.cpp" -ldl \
      -o "$dir/test_nexusdb_model_slot_authority"
    NEXUSDB_LIB="$NEXUSDB_REAL_LIB" "$dir/test_nexusdb_model_slot_authority"
  else
    echo "test_nexusdb_model_slot_authority: SKIPPED (no libnexusdb.so; set NEXUSDB_LIB)" >&2
  fi
}

run_suite plain
run_suite asan -fsanitize=address,undefined -fno-omit-frame-pointer

# Real MI50 backend plugin export contract (CPU-only dlsym/probe/open_card).
BACKEND_SO="$ROOT/plugins/shallow-infra-backend-mi50/build/clevis-plugin/libclevis_shallow_infra_backend_mi50.so"
if [[ ! -f "$BACKEND_SO" ]]; then
  bash "$ROOT/plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh" >/dev/null
fi
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I"$ROOT/memory/include" \
  "$ROOT/engine/tests/test_backend_driver_export.cpp" -ldl -o "$OUT/test_backend_driver_export"
"$OUT/test_backend_driver_export" "$BACKEND_SO"
echo "run_model_slot_tests: ALL OK"
