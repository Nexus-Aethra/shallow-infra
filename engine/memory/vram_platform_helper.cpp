// Shallow Infra engine — VramPlatform hooks over the gfx906 helper C ABI.
// See engine/memory/vram_platform_helper.hpp and gfx906_memory_abi.h.
#include "vram_platform_helper.hpp"

#include "gfx906_memory_abi.h"

namespace si {
namespace {

void * helper_vram_alloc(void * /*ctx*/, size_t bytes) {
    void * ptr = nullptr;
    if (si_hip_gfx906_mem_alloc(&ptr, bytes) != 0) return nullptr;
    return ptr;
}

void helper_vram_free(void * /*ctx*/, void * ptr, size_t bytes) {
    if (ptr != nullptr) (void)si_hip_gfx906_mem_free(ptr, bytes);
}

bool helper_vram_query(void * /*ctx*/, size_t * free_bytes, size_t * total_bytes) {
    size_t f = 0, t = 0;
    if (si_hip_gfx906_mem_info(&f, &t) != 0) return false;
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return true;
}

} // namespace

VramPlatform vram_platform_helper() {
    VramPlatform p;
    p.ctx = nullptr;
    p.alloc = &helper_vram_alloc;
    p.free = &helper_vram_free;
    p.query = &helper_vram_query;
    return p;
}

} // namespace si