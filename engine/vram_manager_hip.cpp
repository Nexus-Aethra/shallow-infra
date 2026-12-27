// Shallow Infra engine — HIP platform hooks for VramManager.
//
// THIS IS THE ONLY NEW-ENGINE FILE ALLOWED TO CALL hipMalloc / hipFree (and
// the single place that queries hipMemGetInfo for the VRAM budget).  All
// other engine modules obtain device memory as leases from VramManager
// (engine/vram_manager.hpp); see docs/GPU_VRAM_MANAGER_20261227.md.
//
// Compiled with hipcc (engine/build_engine.sh compiles *_hip*.cpp with hipcc).
#include "vram_manager.hpp"

#include <hip/hip_runtime.h>

namespace si {
namespace {

void * vram_hip_alloc(void * /*ctx*/, size_t bytes) {
    void * ptr = nullptr;
    if (hipMalloc(&ptr, bytes) != hipSuccess) return nullptr;
    return ptr;
}

void vram_hip_free(void * /*ctx*/, void * ptr, size_t /*bytes*/) {
    if (ptr != nullptr) (void)hipFree(ptr);
}

bool vram_hip_query(void * /*ctx*/, size_t * free_bytes, size_t * total_bytes) {
    size_t f = 0, t = 0;
    if (hipMemGetInfo(&f, &t) != hipSuccess) return false;
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return true;
}

} // namespace

VramPlatform vram_platform_hip() {
    VramPlatform p;
    p.ctx = nullptr;
    p.alloc = &vram_hip_alloc;
    p.free = &vram_hip_free;
    p.query = &vram_hip_query;
    return p;
}

} // namespace si