#!/usr/bin/env bash
# CPU-only tests for backend driver contract, ModelMemoryService and ModelSlot.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${TMPDIR:-/tmp}/si-model-slot-tests"
mkdir -p "$OUT"
CXX="${CXX:-g++}"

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
    "$ROOT/engine/model_memory_service.cpp" \
    "$ROOT/memory/src/vram_manager.cpp" "$ROOT/memory/src/nexusdb_adapter.cpp" \
    -o "$dir/test_model_memory_service"
  "$dir/test_model_memory_service"

  "$CXX" "${flags[@]}" -I"$ROOT/engine" \
    "$ROOT/engine/tests/test_model_slots.cpp" "$ROOT/engine/model_slot.cpp" \
    -o "$dir/test_model_slots"
  "$dir/test_model_slots"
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
