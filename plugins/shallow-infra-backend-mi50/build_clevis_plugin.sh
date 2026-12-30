#!/usr/bin/env bash
# Build the per-card MI50 (gfx906) backend plugin.
#
# One plugin instance is bound to one physical card (config card=<n> or
# SI_MI50_CARD_INDEX).  The plugin compiles the gfx906 raw device/kernel C ABI
# into itself (the backend owns hardware kernels/device selection); it NEVER
# links/embeds shallow-infra-memory implementation or creates
# MemoryInstance/VramManager.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$ROOT/build/clevis-plugin}"
mkdir -p "$OUT_DIR"
P0_ENV="${SHALLOW_P0_ENV:-/home/wpp/shallow-infra-p0/env.sh}"
if [[ -f "$P0_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$P0_ENV"
fi
REPO="$(cd "$ROOT/../.." && pwd)"
export HIPCC="${HIPCC:-hipcc}"

CLEVIS_CLI="${CLEVIS_CLI:-}"
if [[ -z "$CLEVIS_CLI" ]]; then CLEVIS_CLI="$(command -v clevis || true)"; fi
if [[ -z "$CLEVIS_CLI" ]]; then
  CLEVIS_CLI="$(find "${CLEVIS_REPO:-/home/wpp/nexus/clevis}" -path '*/target/release/clevis' -type f -perm -u+x 2>/dev/null | head -1 || true)"
fi
TMP_SDK=""
TMP_OBJ="$(mktemp -d)"
trap 'rm -rf "$TMP_OBJ"; [[ -n "$TMP_SDK" ]] && rm -rf "$TMP_SDK"' EXIT
if [[ -n "$CLEVIS_CLI" && -x "$CLEVIS_CLI" ]]; then
  TMP_SDK="$(mktemp -d)"
  "$CLEVIS_CLI" sdk generate "$ROOT" --lang cpp --mode server --out "$TMP_SDK" >/dev/null
  cp "$TMP_SDK/include/shallow_infra_backend_mi50.hpp" "$ROOT/generated/cpp/"
else
  echo "note: no Clevis CLI found; using checked-in generated header" >&2
fi
g++ -O2 -std=c++17 -Wall -Wextra -Werror -fPIC -fvisibility=hidden \
  -I"$ROOT/generated/cpp" -c "$ROOT/cpp/clevis_plugin_entry.cpp" -o "$TMP_OBJ/entry.o"

shopt -s nullglob
SRCS=("$ROOT"/cpp/gfx906_*.cpp)
if [[ ${#SRCS[@]} -eq 0 ]]; then
  echo "no gfx906 sources found" >&2; exit 1
fi
"$HIPCC" -O3 -std=c++17 -fPIC -fvisibility=default --offload-arch=gfx906 \
  -I"$ROOT/cpp" -I"$REPO/memory/include" -I"$REPO/engine" \
  -shared -o "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so" \
  "$TMP_OBJ/entry.o" "${SRCS[@]}" \
  -Wl,--wrap=hipLaunchKernel -Wl,--wrap=hipMemcpyAsync -Wl,--wrap=hipMemsetAsync
ls -lh "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so"
# Gate: backend must not embed memory implementation or create VramManager.
if nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so" | \
     grep -Eq 'MemoryInstance|VramManager|si_memory_instance_create|CBackend'; then
  echo "ERROR: backend-mi50 embeds engine memory symbols" >&2; exit 1
fi

# Driver contract gate: Linux kernel/driver model requires the mandatory
# si_backend_driver_api() table export (in addition to the raw helper ABI).
nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so" | \
  grep -q ' T si_backend_driver_api$'
nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so" | \
  grep -q ' T si_backend_driver_contract_version$'

# Backend automation contract: declarative op graph -> continuous script.
nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so" | \
  grep -q ' T si_mi50_backend_slot_plugin_create$'
nm -D --defined-only "$OUT_DIR/libclevis_shallow_infra_backend_mi50.so" | \
  grep -q ' T si_mi50_backend_slot_plugin_destroy$'
