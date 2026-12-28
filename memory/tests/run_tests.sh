#!/usr/bin/env bash
# CPU-only tests for shallow-infra-memory (no GPU, no HIP, no lock required).
#
# Groups:
#   legacy VramManager ledger (source-compat): test_vram_manager, test_vram_residency
#   physical page pool:      test_page_pool
#   device PTE table:        test_page_table
#   expert segment slots/tbl test_segment_table
#   NexusDB backend adapter: test_vram_adapter
#   adapter exception isolation (throwing allocator): test_vram_adapter_throw
#   real libnexusdb.so smoke (dlopen; FAIL if lib missing unless explicitly allowed)
#   C ABI v0 + singleton + double-free: test_instance_c_api
#   C ABI lifecycle concurrency (plain/ASan + TSan): test_instance_concurrent
#   cross-DSO host+dlopen plugin singleton gate: test_cross_dso_host/plugin
#   layout parity (C++):     test_layout_cpp
#   pure C11 header compile: test_c_header_c11.c
#   pure C11 runtime:        test_c_host.c (linked against the library)
# Every test runs twice: plain (-O2) and under ASan+UBSan; the shared library
# build + nm export gate runs as well.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEM="$(cd "$DIR/.." && pwd)"
ROOT="$(cd "$MEM/.." && pwd)"
INC="$MEM/include"
BASE_OUT="${TMPDIR:-/tmp}/si-memory-tests"
mkdir -p "$BASE_OUT"
CXX="${CXX:-g++}"
CC="${CC:-gcc}"
CORE_SRC=(
  "$MEM/src/vram_manager.cpp"
  "$MEM/src/vram_page_pool.cpp"
  "$MEM/src/device_page_table.cpp"
  "$MEM/src/segment_table.cpp"
  "$MEM/src/instance.cpp"
  "$MEM/src/c_backend.cpp"
  "$MEM/src/c_api_manager.cpp"
  "$MEM/src/c_api_paging.cpp"
  "$MEM/src/c_api_segment.cpp"
)

NEXUSDB_REAL_LIB="${NEXUSDB_LIB:-}"
if [ -z "$NEXUSDB_REAL_LIB" ]; then
  for cand in \
    /home/wpp/nexus/NexusDB/target/release/libnexusdb.so \
    /home/wpp/nexus/NexusDB/target/debug/libnexusdb.so \
    /home/wpp/nexus/NexusDB/.worktrees/vram-engine/target/release/libnexusdb.so \
    /home/wpp/nexus/NexusDB/.worktrees/vram-engine/target/debug/libnexusdb.so; do
    if [ -f "$cand" ]; then NEXUSDB_REAL_LIB="$cand"; break; fi
  done
fi
if [ -z "$NEXUSDB_REAL_LIB" ]; then
  if [ "${SI_ALLOW_SKIP_NEXUSDB_SMOKE:-0}" = "1" ]; then
    echo "WARNING: NexusDB real cdylib smoke skipped by SI_ALLOW_SKIP_NEXUSDB_SMOKE=1" >&2
  else
    echo "ERROR: real libnexusdb.so smoke is required; set NEXUSDB_LIB or build NexusDB" >&2
    echo "       (cargo build --lib), or explicitly set SI_ALLOW_SKIP_NEXUSDB_SMOKE=1." >&2
    exit 1
  fi
fi
echo "NexusDB real cdylib smoke target: ${NEXUSDB_REAL_LIB:-<explicit skip>}"

run_suite() {
  local tag="$1"
  shift
  local extra=("$@")
  local out="$BASE_OUT/$tag"
  mkdir -p "$out"
  local flags=(-std=c++17 -O2 -Wall -Wextra -Werror "${extra[@]}")
  echo "==== suite [$tag] flags: ${extra[*]:-<none>} ===="

  # legacy VramManager ledger (source-compat; one manager per binary)
  for t in test_vram_manager test_vram_residency; do
    "$CXX" -std=c++17 -O2 -Wall -Wextra "${extra[@]}" -I"$INC" -I"$DIR" \
      "$MEM/src/vram_manager.cpp" "$DIR/$t.cpp" -o "$out/$t"
    "$out/$t"
  done

  # HBM physical page pool
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$MEM/src/vram_page_pool.cpp" \
    "$DIR/test_page_pool.cpp" -o "$out/test_page_pool"
  "$out/test_page_pool"

  # device page table
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$MEM/src/device_page_table.cpp" \
    "$DIR/test_page_table.cpp" -o "$out/test_page_table"
  "$out/test_page_table"

  # expert segment slots / table
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$MEM/src/segment_table.cpp" \
    "$DIR/test_segment_table.cpp" -o "$out/test_segment_table"
  "$out/test_segment_table"

  # NexusDB vram-engine device adapter (si_vram_backend_ops_t)
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$MEM/src/nexusdb_adapter.cpp" \
    "$DIR/test_vram_adapter.cpp" -o "$out/test_vram_adapter"
  "$out/test_vram_adapter"

  # backend driver contract + VramBackendAdapter driver path
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$MEM/src/nexusdb_adapter.cpp" \
    "$DIR/test_driver_contract.cpp" -o "$out/test_driver_contract"
  "$out/test_driver_contract"

  # P0-2: throwing-allocator injection (no exception crosses C vtable, rollback)
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$MEM/src/nexusdb_adapter.cpp" \
    "$DIR/test_vram_adapter_throw.cpp" -o "$out/test_vram_adapter_throw"
  "$out/test_vram_adapter_throw"

  # real libnexusdb.so smoke: dlopen + si_vram_* flow with our adapter.
  # Skipped (exit 77 / absent) when no built NexusDB cdylib is available; the
  # vendored-header + layout contract tests above always run regardless.
  if [ -n "$NEXUSDB_REAL_LIB" ]; then
    "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
      "$MEM/src/vram_manager.cpp" "$MEM/src/nexusdb_adapter.cpp" \
      "$DIR/test_nexusdb_lib_smoke.cpp" -ldl -o "$out/test_nexusdb_lib_smoke"
    NEXUSDB_LIB="$NEXUSDB_REAL_LIB" "$out/test_nexusdb_lib_smoke"
    "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
      "$MEM/src/vram_manager.cpp" "$MEM/src/nexusdb_adapter.cpp" \
      "$DIR/test_driver_nexusdb_smoke.cpp" -ldl -o "$out/test_driver_nexusdb_smoke"
    NEXUSDB_LIB="$NEXUSDB_REAL_LIB" "$out/test_driver_nexusdb_smoke"
  else
    echo "test_nexusdb_lib_smoke: SKIPPED (explicit SI_ALLOW_SKIP_NEXUSDB_SMOKE=1)" >&2
  fi

  # C ABI v0 (instance, page pool/table, segment pool/table, double destroy)
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "${CORE_SRC[@]}" "$DIR/test_instance_c_api.cpp" \
    -o "$out/test_instance_c_api"
  "$out/test_instance_c_api"

  # P1-1: C ABI lifecycle concurrency (TOCTOU stress)
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "${CORE_SRC[@]}" "$DIR/test_instance_concurrent.cpp" -pthread \
    -o "$out/test_instance_concurrent"
  "$out/test_instance_concurrent"

  # C++ layout parity (static_asserts vs C ABI + NexusDB authority ABI)
  "$CXX" "${flags[@]}" -I"$INC" \
    "$DIR/test_layout_cpp.cpp" "${CORE_SRC[@]}" -o "$out/test_layout_cpp"
  "$out/test_layout_cpp"

  # pure C11 header compile + static layout assertions
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror "${extra[@]}" -I"$INC" \
    -c "$DIR/test_c_header_c11.c" -o "$out/test_c_header_c11.o"
  echo "test_c_header_c11: OK (C11 compile + layout static asserts)"

  # pure C11 runtime: C backend ops table linked against the library
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror "${extra[@]}" -I"$INC" \
    -c "$DIR/test_c_host.c" -o "$out/test_c_host.o"
  "$CXX" -std=c++17 -O2 -Wall -Wextra "${extra[@]}" -I"$INC" \
    "$out/test_c_host.o" "${CORE_SRC[@]}" -o "$out/test_c_host"
  "$out/test_c_host"
}

run_suite plain
SAN_EXTRA=(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
run_suite asan_ubsan "${SAN_EXTRA[@]}"

# ---- shared library build + export gate + cross-DSO gate + POC tests ------
if [ "${SI_MEM_SKIP_BUILD:-0}" != "1" ]; then
  echo "==== library build + nm export gate ===="
  ( cd "$ROOT" && bash memory/build_memory.sh "$BASE_OUT/lib" )
  echo "==== P0-1 cross-DSO host+dlopen plugin singleton gate ===="
  LIB_DIR="$BASE_OUT/lib"
  PLUGIN="$BASE_OUT/libtest_cross_dso_plugin.so"
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror -I"$INC" -fPIC -shared \
    "$DIR/test_cross_dso_plugin.c" -L"$LIB_DIR" -lshallow_infra_memory \
    -Wl,-rpath,"$LIB_DIR" -o "$PLUGIN"
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror -I"$INC" \
    "$DIR/test_cross_dso_host.c" -L"$LIB_DIR" -lshallow_infra_memory \
    -Wl,-rpath,"$LIB_DIR" -ldl -o "$BASE_OUT/test_cross_dso_host"
  "$BASE_OUT/test_cross_dso_host" "$PLUGIN"
  # Architecture: only the engine/host owns MemoryInstance; executor plugins
  # never embed a duplicate singleton and never instantiate/destroy the service.
  if nm -D --defined-only "$PLUGIN" | c++filt | \
       grep -qE 'si_memory_|MemoryInstance|VramManager|CBackend|g_c_backend'; then
    echo "ERROR: plugin exports memory singleton/C ABI symbols (embedded duplicate)" >&2
    exit 1
  fi
  if nm "$PLUGIN" | c++filt | \
       grep -qE 'MemoryInstance|VramManager|CBackend|g_c_backend'; then
    echo "ERROR: plugin contains embedded MemoryInstance/VramManager state" >&2
    exit 1
  fi
  if ! readelf -d "$PLUGIN" | grep -q 'NEEDED.*libshallow_infra_memory.so.0'; then
    echo "ERROR: plugin is not dynamically linked to libshallow_infra_memory.so.0" >&2
    exit 1
  fi
  if ! nm -D --undefined-only "$PLUGIN" | grep -q 'si_memory_instance_get'; then
    echo "ERROR: plugin does not resolve consumer si_memory_instance_get from the shared library" >&2
    exit 1
  fi
  if nm -D --undefined-only "$PLUGIN" | grep -qE 'si_memory_instance_(create|destroy)'; then
    echo "ERROR: executor plugin imports si_memory_instance_create/destroy (must not instantiate the memory service)" >&2
    exit 1
  fi
  if nm --defined-only "$PLUGIN" | c++filt | grep -q 'si_memory_instance_create'; then
    echo "ERROR: plugin defines/embeds si_memory_instance_create" >&2
    exit 1
  fi
  # backend/operator plugin build must never link/embed the memory library.
  if grep -nE 'memory/src|vram_manager|libshallow_infra_memory|-lshallow_infra_memory|shallow_infra_memory\.so|memory/build_memory' \
       plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh \
       plugins/shallow-infra-backend-mi50/build_hip_gfx906.sh 2>/dev/null | \
       grep -vE '^[0-9]+:[[:space:]]*#' >/dev/null; then
    echo "ERROR: backend/operator plugin build embeds or links the memory library" >&2
    exit 1
  fi
  echo "cross-DSO gate: OK (engine/host-owned single libshallow_infra_memory.so.0; executor plugins consume only, no embedded singleton/create)"
  echo "==== P1-1 TSan concurrent lifecycle gate ===="
  mkdir -p "$BASE_OUT/tsan"
  "$CXX" -std=c++17 -O1 -g -fsanitize=thread -Wall -Wextra -Werror \
    -I"$INC" -I"$DIR" "${CORE_SRC[@]}" "$DIR/test_instance_concurrent.cpp" \
    -pthread -o "$BASE_OUT/tsan/test_instance_concurrent"
  "$BASE_OUT/tsan/test_instance_concurrent"
  echo "==== POC tests ===="
  ( cd "$ROOT" && bash pocs/state_paging/run_tests.sh )
else
  echo "==== POC tests (library build/cross-DSO skipped) ===="
  ( cd "$ROOT" && bash pocs/state_paging/run_tests.sh )
fi
echo "ALL memory test suites passed (plain + asan_ubsan + throwing + concurrent + TSan + export + cross-DSO + smoke + POC)"
