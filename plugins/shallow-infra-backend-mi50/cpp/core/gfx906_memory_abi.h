// Shallow Infra gfx906 HIP helper — physical device memory & transfer C ABI.
//
// FROZEN ABI (Organizer, 2026-12-27, branch gpu/execution-chain).
// Implemented in plugins/shallow-infra-backend-mi50/cpp/core/gfx906_memory.cpp
// (compiled into libshallow_infra_hip_gfx906.so).  THIS helper file is the
// ONLY place in the whole stack allowed to call hipMalloc / hipFree /
// hipMemGetInfo / hipHostMalloc and raw hip stream/event/copy APIs for the
// new execution chain.
//
// Consumers:
//   * engine/memory/vram_platform_helper.cpp  — binds VramPlatform hooks
//     (alloc / free / query) to si_hip_gfx906_mem_alloc/free/info.
//   * engine/gpu/gpu_hip.cpp — thin wrapper for streams, events, copies and the
//     workspace arena; must contain NO direct hip* runtime calls itself.
// The backend plugin stays model-agnostic: only physical device capabilities
// live here; session / expert / KV policy lives in the engine layer.
//
// Return convention: 0 = success, negative = error (HIP error code or -1).
// The ABI header is plain C and must stay free of HIP headers so plain g++
// translation units can include it.
#ifndef SI_HIP_GFX906_MEMORY_ABI_H
#define SI_HIP_GFX906_MEMORY_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- IMemoryBackend factory (model-agnostic / backend-agnostic contract) ----
// Returns a pointer to a si::memory::IMemoryBackend implementation backed by
// this helper (declared as void* in C ABI; cast in C++).  Memory library and
// model plugins never include HIP headers; swapping the GPU only replaces this
// backend implementation.
// Note: si::memory::IMemoryBackend is defined in memory/include/shallow_infra/
// memory/backend.hpp — include that header before using the returned pointer.
void * si_hip_gfx906_memory_backend(void);

// --- Physical HBM (the only hipMalloc/hipFree site in the new chain) -------
int si_hip_gfx906_mem_alloc(void ** out_ptr, size_t bytes);       // hipMalloc; 0 = ok
int si_hip_gfx906_mem_free(void * ptr, size_t bytes);             // hipFree; 0 = ok
int si_hip_gfx906_mem_info(size_t * free_bytes, size_t * total_bytes); // hipMemGetInfo; 0 = ok

// --- Host staging (pinned host memory for async H2D/D2H) -------------------
int si_hip_gfx906_mem_host_alloc(void ** out_ptr, size_t bytes, int pinned); // 0 = ok
// Mapped pinned host memory directly addressable from device kernels (zero-copy
// path).  out_host and out_dev receive the host and device-visible pointers.
int si_hip_gfx906_mem_host_alloc_mapped(void ** out_host, void ** out_dev, size_t bytes);
int si_hip_gfx906_mem_host_free(void * ptr, size_t bytes);                   // 0 = ok
// Page-lock an existing host allocation (e.g. mmap'd weight pages) in place so
// hipMemcpyAsync from it is truly non-blocking (~10 GB/s vs ~4 GB/s pageable).
// ptr and bytes must be page-aligned (4096).  0 = ok (or already registered),
// 0 = newly registered (caller owns and must unregister), 1 = already registered
// (caller may copy from it but must NOT unregister), <0 = failure (use pageable).
int si_hip_gfx906_mem_host_register(void * ptr, size_t bytes);
int si_hip_gfx906_mem_host_unregister(void * ptr);

// --- Copies (stream == NULL means the default stream) ----------------------
int si_hip_gfx906_mem_h2d(void * dst_dev, const void * src_host, size_t bytes, void * stream);
int si_hip_gfx906_mem_d2h(void * dst_host, const void * src_dev, size_t bytes, void * stream);
int si_hip_gfx906_mem_d2d(void * dst_dev, const void * src_dev, size_t bytes, void * stream);
int si_hip_gfx906_mem_memset(void * dst_dev, int value, size_t bytes, void * stream);

// --- Streams ----------------------------------------------------------------
// non_blocking != 0 creates a stream that does not implicitly sync with the
// default stream (required for the copy stream / compute stream contract in
// engine/gpu.hpp).
int si_hip_gfx906_stream_create(void ** out_stream, int non_blocking); // 0 = ok
int si_hip_gfx906_stream_destroy(void * stream);
int si_hip_gfx906_stream_sync(void * stream);
int si_hip_gfx906_stream_wait_event(void * stream, void * event);
int si_hip_gfx906_device_sync(void);

// --- Events -----------------------------------------------------------------
// blocking_sync != 0 creates an event with blocking host sync semantics.
int si_hip_gfx906_event_create(void ** out_event, int blocking_sync); // 0 = ok
int si_hip_gfx906_event_create_timed(void ** out_event); // timing-enabled event
int si_hip_gfx906_event_destroy(void * event);
int si_hip_gfx906_event_record(void * event, void * stream);  // stream NULL = default stream
int si_hip_gfx906_event_wait(void * event, void * stream);    // stream waits for event
// >= 0: 1 = event completed, 0 = not yet; < 0 = error
int si_hip_gfx906_event_query(void * event);
int si_hip_gfx906_event_sync(void * event);

#ifdef __cplusplus
}
#endif

#endif // SI_HIP_GFX906_MEMORY_ABI_H