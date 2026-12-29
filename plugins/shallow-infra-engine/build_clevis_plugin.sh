#!/usr/bin/env bash
# Build the single shallow-infra engine plugin.
# The engine owns the one EngineRuntime + memory service; it loads the Qwen4
# model plugin via pure C ABI and links the per-card MI50 backend plugin for
# raw device/kernel access (engine-core shared library carries orchestration).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ROOT/../.." && pwd)"
OUT_DIR="${1:-$ROOT/build/clevis-plugin}"
mkdir -p "$OUT_DIR"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi

CLEVIS_CLI="${CLEVIS_CLI:-}"
if [[ -z "$CLEVIS_CLI" ]]; then CLEVIS_CLI="$(command -v clevis || true)"; fi
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(find "${CLEVIS_REPO:-/home/wpp/nexus/clevis}" -path '*/target/release/clevis' -type f -perm -u+x 2>/dev/null | head -1 || true)"
fi
if [[ -n "$CLEVIS_CLI" && -x "$CLEVIS_CLI" ]]; then
  TMP_SDK="$(mktemp -d)"
  "$CLEVIS_CLI" sdk generate "$ROOT" --lang cpp --mode server --out "$TMP_SDK" >/dev/null
  cp "$TMP_SDK/include/shallow_infra_engine.hpp" "$ROOT/generated/cpp/"
  rm -rf "$TMP_SDK"
else
  echo "note: no Clevis CLI found; using checked-in generated header" >&2
fi

ENGINE_CORE_DIR="${ENGINE_CORE_DIR:-$REPO/build/engine}"
if [[ "$ENGINE_CORE_DIR" != /* ]]; then
  ENGINE_CORE_DIR="$(pwd)/$ENGINE_CORE_DIR"
fi
mkdir -p "$ENGINE_CORE_DIR"
ENGINE_CORE_DIR="$(cd "$ENGINE_CORE_DIR" && pwd)"
bash "$REPO/engine/ensure_engine_core.sh" "$ENGINE_CORE_DIR"
needs_rebuild() {
  local target="$1"
  shift
  [[ ! -f "$target" ]] && return 0
  local path
  for path in "$@"; do
    [[ -e "$path" ]] || continue
    if [[ -d "$path" ]]; then
      if find "$path" -type f \
           \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.cuh' -o -name '*.sh' \) \
           -newer "$target" -print -quit | grep -q .; then
        return 0
      fi
    elif [[ "$path" -nt "$target" ]]; then
      return 0
    fi
  done
  return 1
}
BACKEND_DIR="$REPO/plugins/shallow-infra-backend-mi50/build/clevis-plugin"
BACKEND_SO="$BACKEND_DIR/libclevis_shallow_infra_backend_mi50.so"
if needs_rebuild "$BACKEND_SO" \
    "$REPO/plugins/shallow-infra-backend-mi50/cpp" \
    "$REPO/plugins/shallow-infra-backend-mi50/generated/cpp" \
    "$REPO/plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh" \
    "$REPO/plugins/shallow-infra-backend-mi50/plugin.clevis" \
    "$REPO/plugins/common/cpp" "$REPO/memory/include"; then
  bash "$REPO/plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh" "$BACKEND_DIR" >/dev/null
fi
MODEL_DIR="$REPO/plugins/shallow-infra-model-qwen4"
MODEL_SO="$MODEL_DIR/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so"
if needs_rebuild "$MODEL_SO" \
    "$MODEL_DIR/cpp" "$MODEL_DIR/generated/cpp" "$MODEL_DIR/build_clevis_plugin.sh" \
    "$MODEL_DIR/plugin.clevis" "$REPO/engine" "$REPO/memory/include" \
    "$REPO/plugins/shallow-infra-backend-mi50/cpp" "$REPO/plugins/common/cpp"; then
  bash "$MODEL_DIR/build_clevis_plugin.sh" >/dev/null
fi
mkdir -p "$REPO/build/plugins"
cp -f "$MODEL_DIR/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so" "$REPO/build/plugins/"

CXXFLAGS=(-O3 -std=c++17 -fPIC -fvisibility=hidden -Wall -Wextra
  -Wno-unused-parameter -I"$ROOT/generated/cpp" -I"$ROOT/cpp"
  -I"$MODEL_DIR/cpp" -I"$REPO/plugins/shallow-infra-backend-mi50/cpp"
  -I"$REPO/engine" -I"$REPO/memory/include"
  -DSI_REPO_ROOT="\"$REPO\"")
TMP_OBJ="$(mktemp -d)"
trap 'rm -rf "$TMP_OBJ"' EXIT
g++ "${CXXFLAGS[@]}" -c "$ROOT/cpp/engine_plugin_entry.cpp" -o "$TMP_OBJ/entry.o"
g++ -shared -O3 -fopenmp -o "$OUT_DIR/libclevis_shallow_infra_engine.so" \
  "$TMP_OBJ/entry.o" \
  -Wl,--no-as-needed -L"$ENGINE_CORE_DIR" -lshallow_infra_engine_core \
  -L"$BACKEND_DIR" -l:libclevis_shallow_infra_backend_mi50.so \
  -Wl,-rpath,"$ENGINE_CORE_DIR" -Wl,-rpath,"$BACKEND_DIR"
ls -lh "$OUT_DIR/libclevis_shallow_infra_engine.so"
