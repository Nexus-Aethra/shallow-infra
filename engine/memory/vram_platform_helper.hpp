// Shallow Infra engine — binds VramPlatform hooks to the gfx906 helper C ABI.
//
// Plain C++17 (no HIP headers): declares the frozen C ABI from
// plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory_abi.h, which is
// implemented in the backend plugin's gfx906_memory.cpp (the only
// hipMalloc/hipFree/hipMemGetInfo site).  Included into the standalone engine
// and the shallow-infra-qwen4-core plugin (static compile).
#pragma once

#include "vram_types.hpp"

namespace si {

// VramPlatform hooks backed by libshallow_infra_hip_gfx906.so
// (si_hip_gfx906_mem_alloc / _free / _info).
VramPlatform vram_platform_helper();

} // namespace si