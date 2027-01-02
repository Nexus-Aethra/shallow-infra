#!/usr/bin/env bash
# CPU-only test: build the export plugin (no engine/GPU/P0 env required),
# validate manifest + ownership gates, then run the dlopen + fake engine HTTP
# integration test.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$ROOT/../.." && pwd)"
cd "$REPO"

bash "$ROOT/build_clevis_plugin.sh" >/dev/null
SO="$ROOT/build/clevis-plugin/libclevis_shallow_infra_export.so"

# Bundle membership gate.
grep -qx '  plugins/shallow-infra-export' "$REPO/bundle.clevis"
grep -q '^plugin shallow-infra-export ' "$ROOT/plugin.clevis"

# Manifest/SDK validation when the Clevis CLI is available.
CLEVIS_CLI="${CLEVIS_CLI:-}"
if [[ -z "$CLEVIS_CLI" ]]; then CLEVIS_CLI="$(command -v clevis || true)"; fi
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(find "${CLEVIS_REPO:-/home/wpp/nexus/clevis}" -path '*/target/release/clevis' -type f -perm -u+x 2>/dev/null | head -1 || true)"
fi
TMP_SDK=""
TMP_BIN=""
TMP_TOOLS_BIN=""
cleanup() {
  [[ -n "$TMP_SDK" ]] && rm -rf "$TMP_SDK"
  [[ -n "$TMP_BIN" ]] && rm -f "$TMP_BIN"
  [[ -n "$TMP_TOOLS_BIN" ]] && rm -f "$TMP_TOOLS_BIN"
}
trap cleanup EXIT
if [[ -n "$CLEVIS_CLI" && -x "$CLEVIS_CLI" ]]; then
  TMP_SDK="$(mktemp -d)"
  "$CLEVIS_CLI" sdk generate "$ROOT" --lang cpp --mode server --out "$TMP_SDK" >/dev/null
fi
TMP_BIN="$(mktemp /tmp/si-export-test.XXXXXX)"
TMP_TOOLS_BIN="$(mktemp /tmp/si-export-tools-test.XXXXXX)"

g++ -O2 -std=c++17 -Wall -Wextra -pthread -I"$ROOT/cpp" \
  "$ROOT/tests/test_export_plugin.cpp" -ldl -o "$TMP_BIN"
"$TMP_BIN" "$SO"
g++ -O2 -std=c++17 -Wall -Wextra -pthread -I"$ROOT/cpp" \
  "$ROOT/tests/test_export_tools.cpp" -ldl -o "$TMP_TOOLS_BIN"
"$TMP_TOOLS_BIN" "$SO"
