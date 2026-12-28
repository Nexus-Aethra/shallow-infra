#!/usr/bin/env bash
# CPU-only tests for shallow-infra-memory (no GPU, no HIP, no lock required).
#
# Groups:
#   legacy VramManager ledger (source-compat): test_vram_manager, test_vram_residency
#   physical page pool:      test_page_pool
#   device PTE table:        test_page_table
#   expert segment slots/tbl test_segment_table
#   NexusDB backend adapter: test_vram_adapter
#   real libnexusdb.so smoke (dlopen, skipped if lib absent): test_nexusdb_lib_smoke
#   C ABI v0 + singleton + double-free: test_instance_c_api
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
echo "NexusDB real cdylib smoke target: ${NEXUSDB_REAL_LIB:-<none>}"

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

  # real libnexusdb.so smoke: dlopen + si_vram_* flow with our adapter.
  # Skipped (exit 77 / absent) when no built NexusDB cdylib is available; the
  # vendored-header + layout contract tests above always run regardless.
  if [ -n "$NEXUSDB_REAL_LIB" ]; then
    "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
      "$MEM/src/vram_manager.cpp" "$MEM/src/nexusdb_adapter.cpp" \
      "$DIR/test_nexusdb_lib_smoke.cpp" -ldl -o "$out/test_nexusdb_lib_smoke"
    set +e
    NEXUSDB_LIB="$NEXUSDB_REAL_LIB" "$out/test_nexusdb_lib_smoke"
    smoke_rc=$?
    set -e
    if [ "$smoke_rc" -ne 0 ] && [ "$smoke_rc" -ne 77 ]; then exit "$smoke_rc"; fi
  else
    echo "test_nexusdb_lib_smoke: SKIP (no libnexusdb.so; set NEXUSDB_LIB or build NexusDB with cargo build --lib)"
  fi

  # C ABI v0 (instance, page pool/table, segment pool/table, double destroy)
  "$CXX" "${flags[@]}" -I"$INC" -I"$DIR" \
    "${CORE_SRC[@]}" "$DIR/test_instance_c_api.cpp" \
    -o "$out/test_instance_c_api"
  "$out/test_instance_c_api"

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

# ---- shared library build + export gate + POC tests -----------------------
if [ "${SI_MEM_SKIP_BUILD:-0}" != "1" ]; then
  echo "==== library build + nm export gate ===="
  ( cd "$ROOT" && bash memory/build_memory.sh "$BASE_OUT/lib" && \
    bash pocs/state_paging/run_tests.sh )
else
  echo "==== POC tests (library build skipped) ===="
  ( cd "$ROOT" && bash pocs/state_paging/run_tests.sh )
fi
echo "ALL memory test suites passed (plain + asan_ubsan + export gate + POC)"
