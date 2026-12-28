#!/usr/bin/env bash
# CPU-only tests for shallow-infra-memory (no GPU, no HIP, no lock required).
#
# Groups:
#   legacy VramManager ledger:  test_vram_manager, test_vram_residency
#   HBM page tier (production): test_page_pool, test_page_table
#   expert segment abstraction: test_segment_table
#   tier boundary contract:     test_backing_store (IPageBackingStore)
#   C ABI v0 + singleton:       test_instance_c_api (+ pure C11 header check)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEM="$(cd "$DIR/.." && pwd)"
INC="$MEM/include"
OUT="${TMPDIR:-/tmp}/si-memory-tests"
mkdir -p "$OUT"
CXX="${CXX:-g++}"
CC="${CC:-gcc}"
STRICT=(-std=c++17 -O2 -Wall -Wextra -Werror)

# ---- legacy VramManager ledger (kept for source compatibility) -----------
for t in test_vram_manager test_vram_residency; do
  "$CXX" -std=c++17 -O2 -Wall -Wextra -I"$INC" -I"$DIR" \
    "$MEM/src/vram_manager.cpp" "$DIR/$t.cpp" -o "$OUT/$t"
  "$OUT/$t"
done

# ---- HBM page pool (VramPagePool) ----------------------------------------
"$CXX" "${STRICT[@]}" -I"$INC" -I"$DIR" \
  "$MEM/src/vram_page_pool.cpp" "$DIR/test_page_pool.cpp" \
  -o "$OUT/test_page_pool"
"$OUT/test_page_pool"

# ---- device page table (DevicePageTable) ----------------------------------
"$CXX" "${STRICT[@]}" -I"$INC" -I"$DIR" \
  "$MEM/src/device_page_table.cpp" "$DIR/test_page_table.cpp" \
  -o "$OUT/test_page_table"
"$OUT/test_page_table"

# ---- expert segment abstraction (SegmentSlotPool + SegmentTable) ---------
"$CXX" "${STRICT[@]}" -I"$INC" -I"$DIR" \
  "$MEM/src/segment_table.cpp" "$DIR/test_segment_table.cpp" \
  -o "$OUT/test_segment_table"
"$OUT/test_segment_table"

# ---- IPageBackingStore boundary contract + HBM integration ----------------
"$CXX" "${STRICT[@]}" -I"$INC" -I"$DIR" \
  "$MEM/src/vram_page_pool.cpp" "$MEM/src/device_page_table.cpp" \
  "$DIR/test_backing_store.cpp" -o "$OUT/test_backing_store"
"$OUT/test_backing_store"

# ---- C ABI v0 (singleton instance, page pool, page table, device lookup) --
"$CXX" "${STRICT[@]}" -fopenmp -I"$INC" -I"$DIR" \
  "$MEM/src/instance.cpp" "$MEM/src/c_api_manager.cpp" "$MEM/src/c_api_paging.cpp" \
  "$MEM/src/vram_page_pool.cpp" "$MEM/src/device_page_table.cpp" \
  "$MEM/src/vram_manager.cpp" "$DIR/test_instance_c_api.cpp" \
  -o "$OUT/test_instance_c_api"
"$OUT/test_instance_c_api"

# ---- pure C11 header compile check (abi.h + c_api.h) ----------------------
"$CC" -std=c11 -Wall -Wextra -Werror -I"$INC" -c "$DIR/test_c_header_c11.c" \
  -o "$OUT/test_c_header_c11.o"
echo "test_c_header_c11: OK (C11 header compile)"