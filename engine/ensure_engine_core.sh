#!/usr/bin/env bash
# Rebuild libshallow_infra_engine_core.so when it is missing or older than any
# engine/memory/backend header or source that participates in its ABI.
# Plugin builds must never link a stale core: EngineRuntimeOptions and pool
# geometry are passed across the plugin <-> core boundary by value.
set -euo pipefail
ENG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ENG_DIR/.." && pwd)"
OUT_DIR="${1:-$REPO/build/engine}"
CORE="$OUT_DIR/libshallow_infra_engine_core.so"

need_build=0
if [[ ! -f "$CORE" ]]; then
  need_build=1
elif find "$ENG_DIR" "$REPO/memory/include" "$REPO/memory/src" \
          "$REPO/plugins/shallow-infra-backend-mi50/cpp" \
          -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.sh' \) \
          -newer "$CORE" -print -quit 2>/dev/null | grep -q .; then
  need_build=1
fi

if [[ "$need_build" -eq 1 ]]; then
  echo "rebuilding stale or missing engine core..." >&2
  bash "$ENG_DIR/build_engine_core.sh" "$OUT_DIR" >/dev/null
fi
