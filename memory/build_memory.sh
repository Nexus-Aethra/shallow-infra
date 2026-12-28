#!/usr/bin/env bash
# Build the standalone shallow-infra-memory library.
#
# shallow-infra-memory is the HBM / device backend adapter (model-agnostic,
# backend-agnostic, storage-agnostic):
#   include/shallow_infra/memory/*.hpp + abi.h / c_api.h
#   src/*.cpp
# It depends only on the abstract IMemoryBackend interface; physical HBM
# allocation is supplied at runtime by a backend plugin (e.g.
# shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp).  Logical-page
# authority / RAM tier live in the NexusDB vram-engine (ITierStore), and the
# cold-tier contract is IPageBackingStore — neither is implemented here.
#
# Outputs under <out_dir> (default: ./build):
#   libshallow_infra_memory.a               static archive (C++ API + C ABI),
#                                           linked by the standalone engine and
#                                           model plugins (engine build script
#                                           depends on this exact file name);
#   libshallow_infra_memory.so.0.0.0        shared library, soname
#                                           libshallow_infra_memory.so.0,
#                                           exports ONLY the si_* C ABI v0
#                                           symbols (hidden visibility C++);
#   libshallow_infra_memory.so.0 / .so      soname/dev symlinks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$ROOT/build}"
OBJ_DIR="$OUT_DIR/obj"
SOBJ_DIR="$OUT_DIR/obj_shared"
mkdir -p "$OBJ_DIR" "$SOBJ_DIR"
CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O3 -fPIC -Wall -Wextra -fopenmp -I"$ROOT/include")
SHARED_FLAGS=(-DSI_MEMORY_BUILDING_SHARED -fvisibility=hidden)
ABI_MAJOR=0
VERSION="0.0.0"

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

# ---- shared library (C ABI v0 only) ---------------------------------------
SOBJS=()
for src in "$ROOT"/src/*.cpp; do
  base="$(basename "$src" .cpp)"
  obj="$SOBJ_DIR/$base.o"
  "$CXX" "${CXXFLAGS[@]}" "${SHARED_FLAGS[@]}" -c "$src" -o "$obj"
  SOBJS+=("$obj")
done
SO_FILE="$OUT_DIR/libshallow_infra_memory.so.$VERSION"
"$CXX" -shared -fopenmp -Wl,-soname,"libshallow_infra_memory.so.$ABI_MAJOR" \
  "${SOBJS[@]}" -o "$SO_FILE"
ln -sf "libshallow_infra_memory.so.$VERSION" "$OUT_DIR/libshallow_infra_memory.so.$ABI_MAJOR"
ln -sf "libshallow_infra_memory.so.$ABI_MAJOR" "$OUT_DIR/libshallow_infra_memory.so"
echo "built: $SO_FILE (soname libshallow_infra_memory.so.$ABI_MAJOR)"