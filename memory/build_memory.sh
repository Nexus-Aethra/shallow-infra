#!/usr/bin/env bash
# Build the standalone shallow-infra-memory library (static archive).
#
# shallow-infra-memory is a model-agnostic, backend-agnostic library:
#   include/shallow_infra/memory/{types,backend,vram_manager}.hpp
#   src/vram_manager.cpp
# It depends only on the abstract IMemoryBackend interface; physical HBM
# allocation is supplied at runtime by a backend plugin (e.g.
# shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp).
#
# The standalone engine and every model plugin link this archive (same ABI,
# direct in-process calls, no RPC).  Output: <this dir>/build/libshallow_infra_memory.a
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$ROOT/build}"
OBJ_DIR="$OUT_DIR/obj"
mkdir -p "$OBJ_DIR"
CXX="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O3 -fPIC -Wall -Wextra -fopenmp -I"$ROOT/include")
# Callers embedding the archive with hidden visibility pass PIC objects; we
# always build PIC so the same archive links into the plugin .so too.
OBJS=()
for src in "$ROOT"/src/*.cpp; do
  base="$(basename "$src" .cpp)"
  obj="$OBJ_DIR/$base.o"
  "$CXX" "${CXXFLAGS[@]}" -c "$src" -o "$obj"
  OBJS+=("$obj")
done
ar rcs "$OUT_DIR/libshallow_infra_memory.a" "${OBJS[@]}"
echo "built: $OUT_DIR/libshallow_infra_memory.a"
