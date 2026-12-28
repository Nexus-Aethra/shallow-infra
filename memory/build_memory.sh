#!/usr/bin/env bash
# Build the standalone shallow-infra-memory library (HBM / device adapter).
#
# shallow-infra-memory is model-agnostic, backend-agnostic, storage-agnostic:
#   include/shallow_infra/memory/*.hpp + abi.h / c_api.h
#   include/shallow_infra/memory/nexusdb_vram_engine.h (vendored NexusDB C ABI)
#   src/*.cpp
#
# ARCHITECTURE (docs/design/09_MEMORY_CORE_ABI_V0.md):
#   * NexusDB vram-engine (Rust, vendored include/nexusdb_vram_engine.h) is the
#     SINGLE authority for logical pages, 3-tier placement, eviction, leases,
#     COW/savepoints, quotas and the residency catalog.
#   * This library is ONLY the HBM/device adapter: physical page pool,
#     double-buffered PTE/segment tables, MemoryInstance single ledger and the
#     thin VramBackendAdapter implementing si_vram_backend_ops_t.  It contains
#     NO second logical-page / eviction / tier policy.
#   * Physical HBM comes from the runtime IMemoryBackend plugin through the one
#     instance-held VramManager (never direct device_alloc from adapters).
#
# Outputs under <out_dir> (default: ./build):
#   libshallow_infra_memory.a        static archive (C++ API + C ABI)
#   libshallow_infra_memory.so.0.1.0 shared library, soname
#                                    libshallow_infra_memory.so.0, exports ONLY
#                                    the si_* C ABI symbols (hidden visibility +
#                                    linker version script abi_exports.map;
#                                    nm -D check below fails on any non-si_*).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$ROOT/build}"
OBJ_DIR="$OUT_DIR/obj"
SOBJ_DIR="$OUT_DIR/obj_shared"
mkdir -p "$OBJ_DIR" "$SOBJ_DIR"
CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O3 -fPIC -Wall -Wextra -Werror -I"$ROOT/include")
SHARED_FLAGS=(-DSI_MEMORY_BUILDING_SHARED -fvisibility=hidden
              -fvisibility-inlines-hidden)
ABI_MAJOR=0
MINOR=1
PATCH=0
VERSION="$ABI_MAJOR.$MINOR.$PATCH"

# ---- static archive (PIC objects; embedded into plugin .so too) ----------
OBJS=()
for src in "$ROOT"/src/*.cpp; do
  base="$(basename "$src" .cpp)"
  obj="$OBJ_DIR/$base.o"
  "$CXX" "${CXXFLAGS[@]}" -c "$src" -o "$obj"
  OBJS+=("$obj")
done
ar rcs "$OUT_DIR/libshallow_infra_memory.a" "${OBJS[@]}"
echo "built: $OUT_DIR/libshallow_infra_memory.a"

# ---- shared library (C ABI only) ------------------------------------------
SOBJS=()
for src in "$ROOT"/src/*.cpp; do
  base="$(basename "$src" .cpp)"
  obj="$SOBJ_DIR/$base.o"
  "$CXX" "${CXXFLAGS[@]}" "${SHARED_FLAGS[@]}" -c "$src" -o "$obj"
  SOBJS+=("$obj")
done
SO_FILE="$OUT_DIR/libshallow_infra_memory.so.$VERSION"
"$CXX" -shared -Wl,-soname,"libshallow_infra_memory.so.$ABI_MAJOR" \
  -Wl,--version-script,"$ROOT/abi_exports.map" \
  "${SOBJS[@]}" -o "$SO_FILE"
ln -sf "libshallow_infra_memory.so.$VERSION" "$OUT_DIR/libshallow_infra_memory.so.$ABI_MAJOR"
ln -sf "libshallow_infra_memory.so.$ABI_MAJOR" "$OUT_DIR/libshallow_infra_memory.so"
echo "built: $SO_FILE (soname libshallow_infra_memory.so.$ABI_MAJOR)"

# ---- P1-1 export gate: ONLY si_* symbols may be exported -------------------
SYMS_FILE="$OUT_DIR/exported_symbols.txt"
nm -D --defined-only "$SO_FILE" | awk '{print $NF}' | sort > "$SYMS_FILE"
TOTAL="$(wc -l < "$SYMS_FILE" | tr -d ' ')"
SI_COUNT="$(grep -c '^si_' "$SYMS_FILE" || true)"
NON_SI_COUNT="$(grep -vc '^si_' "$SYMS_FILE" || true)"
echo "symbols: exported=$TOTAL si_*=$SI_COUNT non-si=$NON_SI_COUNT"
if [ "$TOTAL" -eq 0 ] || [ "$SI_COUNT" -eq 0 ]; then
  echo "ERROR: shared library exports no si_* symbols" >&2
  exit 1
fi
if [ "$NON_SI_COUNT" -ne 0 ]; then
  echo "ERROR: shared library exports non-si_* symbols:" >&2
  grep -v '^si_' "$SYMS_FILE" >&2
  exit 1
fi
