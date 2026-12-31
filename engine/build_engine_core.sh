#!/usr/bin/env bash
# Build the model-agnostic Shallow Infra engine core shared library.
#
# The engine core owns orchestration/state/memory compat (EngineRuntime,
# sessions, paging, scheduler) and links:
#   * the unique shared shallow-infra-memory library (libshallow_infra_memory.so.0)
#   * the MI50 per-card backend plugin (libclevis_shallow_infra_backend_mi50.so)
#     which provides the raw gfx906 device/kernel C ABI.
# Model implementations (Qwen4) are NOT compiled here; they live in
# plugins/shallow-infra-model-qwen4 and link this core.
set -euo pipefail
ORIG_PWD="$(pwd)"
cd "$(dirname "$0")"
ENG_DIR="$(pwd)"
WT_ROOT="$(cd .. && pwd)"
source "$WT_ROOT/scripts/parallel_build_lib.sh"
OBJ="$WT_ROOT/build/obj/engine-core"
OUT_DIR="${1:-$WT_ROOT/build/engine}"
[[ "$OUT_DIR" = /* ]] || OUT_DIR="$ORIG_PWD/$OUT_DIR"
mkdir -p "$OBJ" "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
if [[ -f /home/wpp/shallow-infra-p0/env.sh ]]; then
  # shellcheck disable=SC1091
  source /home/wpp/shallow-infra-p0/env.sh
fi
export HIPCC="${HIPCC:-hipcc}"
BACKEND_DIR="$WT_ROOT/plugins/shallow-infra-backend-mi50/build/clevis-plugin"
BACKEND_SO="$BACKEND_DIR/libclevis_shallow_infra_backend_mi50.so"
need_backend=0
if [[ ! -f "$BACKEND_SO" ]]; then
  need_backend=1
else
  for scan_path in "$WT_ROOT/plugins/shallow-infra-backend-mi50/cpp" \
                   "$WT_ROOT/plugins/shallow-infra-backend-mi50/generated/cpp" \
                   "$WT_ROOT/plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh" \
                   "$WT_ROOT/plugins/shallow-infra-backend-mi50/plugin.clevis" \
                   "$WT_ROOT/plugins/common/cpp" "$WT_ROOT/memory/include"; do
    [[ -e "$scan_path" ]] || continue
    if [[ -d "$scan_path" ]]; then
      if find "$scan_path" -type f \
           \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.cuh' -o -name '*.sh' \) \
           -newer "$BACKEND_SO" -print -quit | grep -q .; then
        need_backend=1
        break
      fi
    elif [[ "$scan_path" -nt "$BACKEND_SO" ]]; then
      need_backend=1
      break
    fi
  done
fi
if [[ "$need_backend" -eq 1 ]]; then
  echo "building stale or missing MI50 per-card backend plugin..."
  bash "$WT_ROOT/plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh" "$BACKEND_DIR" >/dev/null
fi
MEM_INC="$WT_ROOT/memory/include"
KERNEL_INC="$WT_ROOT/plugins/shallow-infra-backend-mi50/cpp"
bash "$WT_ROOT/memory/build_memory.sh" "$WT_ROOT/build/memory" >/dev/null
MEM_LIB_DIR="$WT_ROOT/build/memory"

JOBS="$(si_parallel_jobs)"
TMP_LOG="$(mktemp -d)"
trap 'rm -rf "$TMP_LOG"' EXIT

OBJS=()
CMDS=()
add_job() {
  local target="$1"; shift
  local qcmd
  rm -f "$target"
  printf -v qcmd '%q ' "$@"
  CMDS+=("$qcmd")
}
add_job "$OBJ/mem_legacy_vram_manager.o" g++ -O3 -fPIC -std=c++17 -I"$MEM_INC" \
  -c "$WT_ROOT/memory/src/vram_manager.cpp" -o "$OBJ/mem_legacy_vram_manager.o"
add_job "$OBJ/mem_vram_adapter.o" g++ -O3 -fPIC -std=c++17 -I"$MEM_INC" \
  -c "$WT_ROOT/memory/src/nexusdb_adapter.cpp" -o "$OBJ/mem_vram_adapter.o"

while IFS= read -r src; do
  name="$(basename "${src%.cpp}")"
  obj="$OBJ/$name.o"
  if [[ "$name" == "gpu_hip" ]]; then
    add_job "$obj" "$HIPCC" -O3 -fPIC -std=c++17 -I. -I"$MEM_INC" -I"$KERNEL_INC" -c "$src" -o "$obj"
  else
    add_job "$obj" g++ -O3 -fPIC -std=c++17 -Wall -Wextra -Wno-unused-parameter \
      -I. -I"$MEM_INC" -I"$KERNEL_INC" -c "$src" -o "$obj"
  fi
  OBJS+=("$obj")
done < <(find "$ENG_DIR" -mindepth 2 -type f -name '*.cpp' ! -path "$ENG_DIR/tests/*" ! -path "$ENG_DIR/app/main.cpp" | sort)
si_parallel_run "$JOBS" "$TMP_LOG" CMDS
g++ -shared -O3 -fopenmp -o "$OUT_DIR/libshallow_infra_engine_core.so" \
  "${OBJS[@]}" "$OBJ/mem_legacy_vram_manager.o" "$OBJ/mem_vram_adapter.o" \
  -Wl,--no-as-needed -L"$MEM_LIB_DIR" -lshallow_infra_memory \
  -L"$BACKEND_DIR" -l:libclevis_shallow_infra_backend_mi50.so \
  -L"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" -lamdhip64 \
  -Wl,-rpath,"$MEM_LIB_DIR" -Wl,-rpath,"$BACKEND_DIR" \
  -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib" \
  -Wl,-rpath,"${ROCM_PATH:-/home/wpp/shallow-infra-p0/rocm/opt/rocm-6.3.3}/lib64"
ls -lh "$OUT_DIR/libshallow_infra_engine_core.so"
