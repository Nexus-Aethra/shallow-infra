#!/usr/bin/env bash
# CPU-only split contract smoke: build all three plugins + engine core, verify
# architecture/ABI/ownership gates and dlopen contracts without GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$ROOT/../.." && pwd)"
cd "$REPO"
bash "$REPO/plugins/shallow-infra-backend-mi50/build_clevis_plugin.sh" >/dev/null
bash "$REPO/engine/build_engine_core.sh" >/dev/null
bash "$REPO/plugins/shallow-infra-model-qwen4/build_clevis_plugin.sh" >/dev/null
bash "$REPO/plugins/shallow-infra-engine/build_clevis_plugin.sh" >/dev/null
ENGINE_SO="$ROOT/build/clevis-plugin/libclevis_shallow_infra_engine.so"
MODEL_SO="$REPO/plugins/shallow-infra-model-qwen4/build/clevis-plugin/libclevis_shallow_infra_model_qwen4.so"
BACKEND_SO="$REPO/plugins/shallow-infra-backend-mi50/build/clevis-plugin/libclevis_shallow_infra_backend_mi50.so"
CORE_SO="$REPO/build/engine/libshallow_infra_engine_core.so"

grep -qx '  plugins/shallow-infra-backend-mi50' "$REPO/bundle.clevis"
grep -qx '  plugins/shallow-infra-engine' "$REPO/bundle.clevis"
grep -qx '  plugins/shallow-infra-model-qwen4' "$REPO/bundle.clevis"
grep -q '^plugin shallow-infra-engine ' "$ROOT/plugin.clevis"
grep -q '^plugin shallow-infra-model-qwen4 ' "$REPO/plugins/shallow-infra-model-qwen4/plugin.clevis"
grep -q '^plugin shallow-infra-backend-mi50 ' "$REPO/plugins/shallow-infra-backend-mi50/plugin.clevis"

# Ownership/linkage gates:
# - engine core is the only component that NEEDs memory + backend plugin.
readelf -d "$CORE_SO" | grep 'libshallow_infra_memory.so.0' >/dev/null
readelf -d "$CORE_SO" | grep 'libclevis_shallow_infra_backend_mi50.so' >/dev/null
# - model plugin links engine core only (not memory/backend directly) and does
#   not construct EngineRuntime/VramManager or create MemoryInstance.
readelf -d "$MODEL_SO" | grep 'libshallow_infra_engine_core.so' >/dev/null
! readelf -d "$MODEL_SO" | grep 'libshallow_infra_memory' >/dev/null
! readelf -d "$MODEL_SO" | grep 'libclevis_shallow_infra_backend_mi50' >/dev/null
! nm -D "$MODEL_SO" | grep -E 'EngineRuntimeC|EngineRuntimeD|VramManagerC|MemoryInstance|si_memory_instance_create' >/dev/null
# - backend plugin owns gfx906 device/kernel C ABI but has no memory service.
nm -D --defined-only "$BACKEND_SO" | grep 'si_hip_gfx906_mem_alloc' >/dev/null
nm -D --defined-only "$BACKEND_SO" | grep 'si_mi50_card_configure' >/dev/null
! nm -D --defined-only "$BACKEND_SO" | grep -E 'MemoryInstance|VramManager|CBackend|si_memory_instance_create' >/dev/null
! readelf -d "$BACKEND_SO" | grep 'libshallow_infra_memory' >/dev/null
# per-card binding gates: no hardcoded device 0; memory/kernel/executor entries
# must apply the bound card device on the calling thread.
! grep -RInE 'hipSetDevice\(0\)|hipGetDeviceProperties\([^,]*, 0\)' \
    "$REPO/plugins/shallow-infra-backend-mi50/cpp"
grep -q 'si_hip_gfx906_apply_device() != 0' "$REPO/plugins/shallow-infra-backend-mi50/cpp/core/gfx906_memory.cpp"
grep -q 'si_hip_gfx906_apply_device' "$REPO/plugins/shallow-infra-backend-mi50/cpp/core/gfx906_kernels.cpp"
grep -q 'si_hip_gfx906_apply_device' "$REPO/plugins/shallow-infra-backend-mi50/cpp/core/gfx906_executor.cpp"
# - engine plugin owns runtime orchestration and loads model plugin by C ABI;
#   it must not define model implementation symbols.
nm -D --defined-only "$ENGINE_SO" | grep 'clevis_plugin_entry' >/dev/null
! nm -D --defined-only "$ENGINE_SO" | grep -E 'si_model_qwen4_create|si_model_qwen4_forward' >/dev/null

TMP_BIN="$(mktemp /tmp/si-split-contract.XXXXXX)"
trap 'rm -f "$TMP_BIN"' EXIT
g++ -O2 -std=c++17 -Wall -Wextra "$ROOT/tests/test_split_contract.cpp" -ldl -o "$TMP_BIN"
"$TMP_BIN" "$ENGINE_SO" "$MODEL_SO" "$BACKEND_SO"
# Fresh process: numeric SI_MI50_CARD_INDEX=<n> must bind card on empty config.
SI_MI50_CARD_INDEX=1 "$TMP_BIN" env-probe "$BACKEND_SO"

# Backend driver contract export (kernel/driver boundary): backend plugin must
# export the required pure-C driver table and validate/probe/open card.
TMP_DRV="$(mktemp /tmp/si-driver-contract.XXXXXX)"
TMP_CFG="$(mktemp /tmp/si-config-rpc.XXXXXX)"
trap 'rm -f "$TMP_BIN" "$TMP_DRV" "$TMP_CFG"' EXIT
g++ -O2 -std=c++17 -Wall -Wextra -I"$REPO/memory/include" \
  "$REPO/engine/tests/test_backend_driver_export.cpp" -ldl -o "$TMP_DRV"
"$TMP_DRV" "$BACKEND_SO"

# Engine config/set_config RPC + model tuning config C ABI (CPU-only).
g++ -O2 -std=c++17 -Wall -Wextra -pthread \
  "$ROOT/tests/test_engine_config_rpc.cpp" -ldl -o "$TMP_CFG"
"$TMP_CFG" "$ENGINE_SO" "$MODEL_SO"
