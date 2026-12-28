// shallow-infra-memory — abstract physical memory backend contract.
//
// The memory library depends ONLY on this interface (alloc / free / copy /
// event / mem_info) plus PoolSpec/StateLayout descriptors.  It never includes
// model constants or GPU vendor headers.
//
// Implementations live in backend plugins:
//   * plugins/shallow-infra-backend-hip-gfx906/cpp/gfx906_memory.cpp
//     (HIP gfx906; factory `si_hip_gfx906_memory_backend()` from
//      gfx906_memory_abi.h).
// Swapping the GPU/accelerator only requires a new IMemoryBackend implementation
// and its factory; the memory library and the model plugins stay unchanged.
#pragma once

#include <cstddef>
#include <cstdint>

namespace si::memory {

struct MemoryInfo {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
};

// Abstract backend contract — physical device capabilities only.
// All pointers returned by device_alloc/host_alloc are backend-owned; `stream`
// and `event` are opaque backend handles (null stream = default stream).
class IMemoryBackend {
public:
    virtual ~IMemoryBackend() = default;

    // Backend identifier, e.g. "hip-gfx906".
    virtual const char * name() const = 0;

    // --- device memory (HBM): the only physical allocation surface ---------
    virtual void * device_alloc(size_t bytes) = 0;
    virtual bool device_free(void * ptr, size_t bytes) = 0;
    virtual bool memory_info(MemoryInfo * out) = 0;   // free/total device bytes

    // --- host staging (pinned host memory for async H2D/D2H) ---------------
    virtual void * host_alloc(size_t bytes, bool pinned) = 0;
    virtual bool host_free(void * ptr, size_t bytes) = 0;

    // --- copies (asynchronous on `stream`; null stream = default) ----------
    virtual bool h2d(void * dst_dev, const void * src_host, size_t bytes, void * stream) = 0;
    virtual bool d2h(void * dst_host, const void * src_dev, size_t bytes, void * stream) = 0;
    virtual bool d2d(void * dst_dev, const void * src_dev, size_t bytes, void * stream) = 0;
    virtual bool memset_device(void * dst_dev, int value, size_t bytes, void * stream) = 0;

    // --- streams -----------------------------------------------------------
    virtual void * stream_create(bool non_blocking) = 0;
    virtual bool stream_destroy(void * stream) = 0;
    virtual bool stream_sync(void * stream) = 0;                      // null = device sync
    virtual bool stream_wait_event(void * stream, void * event) = 0;
    virtual bool device_sync() = 0;

    // --- events ------------------------------------------------------------
    virtual void * event_create(bool blocking_sync) = 0;
    virtual bool event_destroy(void * event) = 0;
    virtual bool event_record(void * event, void * stream) = 0;       // null = default stream
    virtual bool event_wait(void * event, void * stream) = 0;         // stream waits for event
    virtual int event_query(void * event) = 0;                        // 1 ready, 0 pending, <0 error
    virtual bool event_sync(void * event) = 0;
};

// Backend factory provided by the linked backend plugin (C ABI, extern "C"):
//   void * si_hip_gfx906_memory_backend(void);  // declared in gfx906_memory_abi.h
// returns an IMemoryBackend* implemented by the backend plugin.

} // namespace si::memory