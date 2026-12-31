#!/usr/bin/env bash
# Rebuild libshallow_infra_engine_core.so when it is missing or older than any
# engine/memory/backend header or source that participates in its ABI.
# Plugin builds must never link a stale core: EngineRuntimeOptions and pool
# geometry are passed across the plugin <-> core boundary by value.
set -euo pipefail
ENG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ENG_DIR/.." && pwd)"
OUT_DIR="${1:-$REPO/build/engine}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
CORE="$OUT_DIR/libshallow_infra_engine_core.so"

need_build=0
if [[ ! -f "$CORE" ]]; then
  need_build=1
else
  # Only scan actual core compilation inputs: engine top-level sources/headers
  # (excluding tests and the standalone main.cpp), memory, and backend headers/sources.
  for scan_dir in "$REPO/memory/include" "$REPO/memory/src" \
                  "$REPO/plugins/shallow-infra-backend-mi50/cpp"; do
    [[ -d "$scan_dir" ]] || continue
    if find "$scan_dir" -type f \
         \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.cuh' \) \
         -newer "$CORE" -print -quit | grep -q .; then
      need_build=1
      break
    fi
  done
  if [[ "$need_build" -eq 0 ]]; then
    if find "$ENG_DIR" -type f \
         \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \) \
         ! -path "$ENG_DIR/tests/*" ! -path "$ENG_DIR/app/main.cpp" \
         -newer "$CORE" -print -quit | grep -q .; then
      need_build=1
    elif [[ "$ENG_DIR/build_engine_core.sh" -nt "$CORE" ]]; then
      need_build=1
    fi
  fi
fi

if [[ "$need_build" -eq 1 ]]; then
  echo "rebuilding stale or missing engine core..." >&2
  bash "$ENG_DIR/build_engine_core.sh" "$OUT_DIR" >/dev/null
fi
