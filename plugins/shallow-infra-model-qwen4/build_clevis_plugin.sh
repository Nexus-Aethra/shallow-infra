#!/usr/bin/env bash
# Build the Qwen4 model plugin (pure C ABI hot path + thin Clevis shell).
# It owns model implementation/GGUF/tokenizer/Qwen4Engine only and links the
# engine-core shared library; it NEVER compiles memory/src, embeds
# MemoryInstance/VramManager, or constructs EngineRuntime (engine plugin owns
# the single runtime/memory service and passes an opaque pointer at create).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$ROOT/../.." && pwd)"
source "$REPO/scripts/parallel_build_lib.sh"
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
  cp "$TMP_SDK/include/shallow_infra_model_qwen4.hpp" "$ROOT/generated/cpp/"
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
MEM_INC="$REPO/memory/include"
KERNEL_INC="$REPO/plugins/shallow-infra-backend-mi50/cpp"
TMP_OBJ="$(mktemp -d)"
trap 'rm -rf "$TMP_OBJ"' EXIT

CXXFLAGS=(-O3 -std=c++17 -fPIC -fvisibility=hidden -Wall -Wextra
  -Wno-unused-parameter -I"$ROOT/generated/cpp" -I"$ROOT/cpp"
  -I"$ROOT/cpp/model" -I"$REPO/engine" -I"$MEM_INC" -I"$KERNEL_INC")
JOBS="$(si_parallel_jobs)"
OBJS=()
CMDS=()
add_job() {
  local target="$1"; shift
  local qcmd
  printf -v qcmd '%q ' "$@"
  CMDS+=("$qcmd")
}
add_job "$TMP_OBJ/entry.o" g++ "${CXXFLAGS[@]}" -c "$ROOT/cpp/plugin/clevis_plugin_entry.cpp" -o "$TMP_OBJ/entry.o"
OBJS+=("$TMP_OBJ/entry.o")
MODEL_SRCS=("$ROOT/cpp/plugin/model_qwen4.cpp")
while IFS= read -r src; do MODEL_SRCS+=("$src"); done < <(find "$ROOT/cpp/model" -type f -name '*.cpp' | sort)
for src in "${MODEL_SRCS[@]}"; do
  base="$(basename "${src%.cpp}")"
  obj="$TMP_OBJ/${base}.o"
  add_job "$obj" g++ "${CXXFLAGS[@]}" -fopenmp -c "$src" -o "$obj"
  OBJS+=("$obj")
done
si_parallel_run "$JOBS" "$TMP_OBJ/logs" CMDS
g++ -shared -O3 -fopenmp -o "$OUT_DIR/libclevis_shallow_infra_model_qwen4.so" \
  "${OBJS[@]}" -Wl,--no-as-needed -L"$ENGINE_CORE_DIR" -lshallow_infra_engine_core \
  -Wl,-rpath,"$ENGINE_CORE_DIR"
ls -lh "$OUT_DIR/libclevis_shallow_infra_model_qwen4.so"

# Gate: model plugin must not own memory/runtime.
if nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_model_qwen4.so" | \
     grep -E 'MemoryInstance|VramManager|CBackend|si_memory_instance_create' >/dev/null; then
  echo "ERROR: model plugin defines memory/runtime symbols" >&2; exit 1
fi
if nm -D "$OUT_DIR/libclevis_shallow_infra_model_qwen4.so" | \
     grep -E 'EngineRuntimeC|EngineRuntimeD|VramManagerC|si_memory_instance_create' >/dev/null; then
  echo "ERROR: model plugin constructs EngineRuntime/VramManager or creates MemoryInstance" >&2; exit 1
fi
