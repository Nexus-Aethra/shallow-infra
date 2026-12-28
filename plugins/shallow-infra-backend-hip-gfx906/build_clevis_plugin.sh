#!/usr/bin/env bash
# Hardware/operator executor plugin: NEVER links/embeds shallow-infra-memory
# implementation/src or creates MemoryInstance/VramManager (pure interface
# headers such as backend.hpp are allowed).  The single engine plugin (or host) owns
# the process-wide memory service; this plugin only consumes engine-injected
# handles/function tables (or direct shared-library C ABI consumer symbols).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$ROOT/build/clevis-plugin}"
mkdir -p "$OUT_DIR"

# Regenerate the C++ SDK header when a Clevis CLI is available; otherwise use
# the checked-in generated header (same interface hash as plugin.clevis).
CLEVIS_CLI="${CLEVIS_CLI:-}"
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(command -v clevis || true)"
fi
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(find "${CLEVIS_REPO:-/home/wpp/nexus/clevis}" -path '*/target/release/clevis' -type f -perm -u+x 2>/dev/null | head -1 || true)"
fi
if [[ -n "$CLEVIS_CLI" && -x "$CLEVIS_CLI" ]]; then
  TMP_SDK="$(mktemp -d)"
  trap 'rm -rf "$TMP_SDK"' EXIT
  "$CLEVIS_CLI" sdk generate "$ROOT" --lang cpp --mode server --out "$TMP_SDK" >/dev/null
  cp "$TMP_SDK/include/shallow_infra_backend_hip_gfx906.hpp" "$ROOT/generated/cpp/"
else
  echo "note: no Clevis CLI found (set CLEVIS_CLI to regenerate); using checked-in SDK header" >&2
fi

g++ -O2 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -fvisibility=hidden \
  -I "$ROOT/generated/cpp" \
  "$ROOT/cpp/clevis_plugin_entry.cpp" \
  -ldl \
  -o "$OUT_DIR/libclevis_shallow_infra_backend_hip_gfx906.so"
ls -lh "$OUT_DIR/libclevis_shallow_infra_backend_hip_gfx906.so"