#!/usr/bin/env bash
# Build the shallow-infra-export plugin.
# Pure C++17 POSIX-socket HTTP/SSE frontend + Clevis RPC shell. It never links
# the engine core, memory service, model plugin or backend plugin, and embeds
# no MemoryInstance/VramManager/EngineRuntime/model/backend symbols.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ROOT/../.." && pwd)"
OUT_DIR="${1:-$ROOT/build/clevis-plugin}"
mkdir -p "$OUT_DIR"

CLEVIS_CLI="${CLEVIS_CLI:-}"
if [[ -z "$CLEVIS_CLI" ]]; then CLEVIS_CLI="$(command -v clevis || true)"; fi
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(find "${CLEVIS_REPO:-/home/wpp/nexus/clevis}" -path '*/target/release/clevis' -type f -perm -u+x 2>/dev/null | head -1 || true)"
fi
if [[ -n "$CLEVIS_CLI" && -x "$CLEVIS_CLI" ]]; then
  TMP_SDK="$(mktemp -d)"
  "$CLEVIS_CLI" sdk generate "$ROOT" --lang cpp --mode server --out "$TMP_SDK" >/dev/null
  cp "$TMP_SDK/include/shallow_infra_export.hpp" "$ROOT/generated/cpp/"
  rm -rf "$TMP_SDK"
else
  echo "note: no Clevis CLI found; using checked-in generated header" >&2
fi

CXXFLAGS=(-O3 -std=c++17 -fPIC -fvisibility=hidden -Wall -Wextra
  -Wno-unused-parameter -pthread -I"$ROOT/generated/cpp" -I"$ROOT/cpp")
TMP_OBJ="$(mktemp -d)"
trap 'rm -rf "$TMP_OBJ"' EXIT
OBJS=()
while IFS= read -r src; do
  base="$(basename "${src%.cpp}")"
  obj="$TMP_OBJ/${base}.o"
  g++ "${CXXFLAGS[@]}" -c "$src" -o "$obj"
  OBJS+=("$obj")
done < <(find "$ROOT/cpp" -maxdepth 1 -type f -name '*.cpp' | sort)
g++ -shared -O3 -std=c++17 -fPIC -pthread \
  -o "$OUT_DIR/libclevis_shallow_infra_export.so" "${OBJS[@]}"
SO="$OUT_DIR/libclevis_shallow_infra_export.so"
ls -lh "$SO"

# ABI gate: only the two Clevis entry points may be exported.
DEFINED_SYMS="$(nm -D --defined-only "$SO")"
if ! grep -q ' clevis_plugin_entry$' <<<"$DEFINED_SYMS"; then
  echo "ERROR: export plugin missing clevis_plugin_entry" >&2; exit 1
fi
if ! grep -q ' clevis_plugin_descriptor$' <<<"$DEFINED_SYMS"; then
  echo "ERROR: export plugin missing clevis_plugin_descriptor" >&2; exit 1
fi
EXTRA_SYMS="$(awk '$2 != "W" && $3 != "clevis_plugin_entry" && $3 != "clevis_plugin_descriptor" {print}' <<<"$DEFINED_SYMS")"
if [[ -n "$EXTRA_SYMS" ]]; then
  echo "ERROR: export plugin exports unexpected symbols:" >&2
  echo "$EXTRA_SYMS" >&2
  exit 1
fi

# Ownership gate: no engine/memory/model/backend implementation symbols.
if nm -D "$SO" | grep -E 'MemoryInstance|VramManager|EngineRuntimeC|EngineRuntimeD|si_memory_instance_create|si_model_qwen4_|si_mi50_|si_hip_gfx906_' >/dev/null; then
  echo "ERROR: export plugin embeds engine/memory/model/backend symbols" >&2; exit 1
fi
if readelf -d "$SO" | grep -E 'shallow_infra_engine_core|shallow_infra_memory|shallow_infra_backend|shallow_infra_model' >/dev/null; then
  echo "ERROR: export plugin links engine/memory/model/backend libraries" >&2; exit 1
fi
