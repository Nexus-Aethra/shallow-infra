// Shallow Infra gfx906 — physical device memory / transfer / stream-event ABI.
//
// W1 ownership (2026-12-27), standalone shallow-infra-memory integration:
//   * This file is the ONLY translation unit in the new execution chain that
//     calls the HIP physical resource APIs: hipMalloc / hipFree / hipMemGetInfo,
//     hipHostMalloc / hipHostFree, and the raw stream/event/copy/memset runtime
//     entry points.  The model-agnostic si::memory::VramManager (top-level
//     memory/ library) reaches HBM only through the si::memory::IMemoryBackend
//     adapter implemented at the bottom of this file, which forwards to the C ABI
//     below; engine/gpu/gpu_hip.cpp is a thin wrapper over that C ABI + VramManager.
//   * Kernel translation units (gfx906_gemm_*, gfx906_moe_grouped, ...) only
//     launch kernels on a caller-provided void* stream; they never allocate,
//     free, query capacity or issue copies.
//
// The ABI header gfx906_memory_abi.h is plain C (no HIP headers) so plain g++
// engine objects can include it.  Return convention: 0 = success, negative =
// error; event_query additionally returns 1=complete / 0=not ready.
#include "core/gfx906_memory_abi.h"
#include <cstdlib>
#include <cstring>
#include "core/mi50_card_api.h"

#include "shallow_infra/memory/backend.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <mutex>
#include <vector>
#include <utility>
#include <cstdint>

namespace {

inline int hip_rc(hipError_t err) {
    return err == hipSuccess ? 0 : -static_cast<int>(err);
}

std::atomic<int> g_device_index{0};

// Page-aligned host ranges successfully locked by THIS process via
// si_hip_gfx906_mem_host_register (exact registered base -> end).
std::mutex g_reg_mtx;
std::vector<std::pair<uintptr_t, uintptr_t>> g_reg_ranges;

bool in_registered_host_range(const void * p) {
    const uintptr_t v = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(g_reg_mtx);
    for (const auto & r : g_reg_ranges)
        if (v >= r.first && v < r.second) return true;
    return false;
}

inline int apply_device() {
    const int idx = g_device_index.load(std::memory_order_relaxed);
    thread_local int last = -1;
    if (last == idx) return 0;
    const hipError_t err = hipSetDevice(idx);
    if (err != hipSuccess) return hip_rc(err);
    last = idx;
    return 0;
}

inline hipStream_t as_stream(void * s) { return reinterpret_cast<hipStream_t>(s); }
inline hipEvent_t as_event(void * e) { return reinterpret_cast<hipEvent_t>(e); }

}  // namespace

extern "C" {

int si_hip_gfx906_set_device(int device_index) {
    if (device_index < 0) return -1;
    g_device_index.store(device_index, std::memory_order_relaxed);
    return 0;
}

int si_hip_gfx906_device_index(void) {
    return g_device_index.load(std::memory_order_relaxed);
}

int si_hip_gfx906_apply_device(void) {
    return apply_device();
}

// ---------------------------------------------------------------------------
// Physical HBM
// ---------------------------------------------------------------------------

int si_hip_gfx906_mem_alloc(void ** out_ptr, size_t bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_ptr == nullptr || bytes == 0) return -1;
    void * ptr = nullptr;
    const hipError_t err = hipMalloc(&ptr, bytes);
    if (err != hipSuccess) return hip_rc(err);
    *out_ptr = ptr;
    return 0;
}

int si_hip_gfx906_mem_free(void * ptr, size_t /*bytes*/) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (ptr == nullptr) return 0;
    return hip_rc(hipFree(ptr));
}

int si_hip_gfx906_mem_info(size_t * free_bytes, size_t * total_bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (free_bytes == nullptr || total_bytes == nullptr) return -1;
    size_t fb = 0, tb = 0;
    const hipError_t err = hipMemGetInfo(&fb, &tb);
    if (err != hipSuccess) return hip_rc(err);
    *free_bytes = fb;
    *total_bytes = tb;
    return 0;
}

// ---------------------------------------------------------------------------
// Pinned host staging.  HIP host allocations are page-locked regardless of the
// pinned hint; the flag is accepted for ABI compatibility / future tuning.
// ---------------------------------------------------------------------------

int si_hip_gfx906_mem_host_alloc(void ** out_ptr, size_t bytes, int pinned) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_ptr == nullptr || bytes == 0) return -1;
    (void)pinned;
    void * ptr = nullptr;
    const hipError_t err = hipHostMalloc(&ptr, bytes, hipHostMallocDefault);
    if (err != hipSuccess) return hip_rc(err);
    *out_ptr = ptr;
    return 0;
}

int si_hip_gfx906_mem_host_alloc_mapped(void ** out_host, void ** out_dev, size_t bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_host == nullptr || out_dev == nullptr || bytes == 0) return -1;
    void * ptr = nullptr;
    hipError_t err = hipHostMalloc(&ptr, bytes, hipHostMallocMapped);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        return hip_rc(err);
    }
    void * dev = nullptr;
    err = hipHostGetDevicePointer(&dev, ptr, 0);
    if (err != hipSuccess || dev == nullptr) {
        (void)hipHostFree(ptr);
        return hip_rc(err != hipSuccess ? err : hipErrorInvalidDevicePointer);
    }
    *out_host = ptr;
    *out_dev = dev;
    return 0;
}

int si_hip_gfx906_mem_host_free(void * ptr, size_t /*bytes*/) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (ptr == nullptr) return 0;
    return hip_rc(hipHostFree(ptr));
}

int si_hip_gfx906_mem_host_register(void * ptr, size_t bytes) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (ptr == nullptr || bytes == 0) return -1;
    const hipError_t err = hipHostRegister(ptr, bytes, hipHostRegisterDefault);
    // Return 0 only when THIS call created the exact MemObjMap key, so the
    // caller's later hipHostUnregister(ptr) is guaranteed to find the exact
    // registration entry (avoids RemoveMemObj abort on ROCm builds with overlap
    // precheck).  1 = already registered elsewhere: DMA may use the pages, but
    // this handle must NOT unregister them.  <0 = failure.
    if (err == hipSuccess) {
        std::lock_guard<std::mutex> lk(g_reg_mtx);
        g_reg_ranges.emplace_back(reinterpret_cast<uintptr_t>(ptr),
                                  reinterpret_cast<uintptr_t>(ptr) + bytes);
        return 0;
    }
    if (err == hipErrorHostMemoryAlreadyRegistered) {
        (void)hipGetLastError();
        return 1;
    }
    (void)hipGetLastError();
    return hip_rc(err);
}

int si_hip_gfx906_mem_host_unregister(void * ptr) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (ptr == nullptr) return 0;
    const uintptr_t v = reinterpret_cast<uintptr_t>(ptr);
    {
        std::lock_guard<std::mutex> lk(g_reg_mtx);
        bool found = false;
        for (auto it = g_reg_ranges.begin(); it != g_reg_ranges.end(); ++it) {
            if (it->first == v) { g_reg_ranges.erase(it); found = true; break; }
        }
        if (!found) {
            // Refuse non-owned / unknown / duplicate base pointers: calling
            // hipHostUnregister on a key missing from MemObjMap aborts inside
            // ROCm.  Clear any stale thread-local error and fail closed.
            (void)hipGetLastError();
            return -1;
        }
    }
    const hipError_t err = hipHostUnregister(ptr);
    if (err != hipSuccess) (void)hipGetLastError();
    return hip_rc(err);
}

// ---------------------------------------------------------------------------
// Copies / memset.  A null stream selects the synchronous default-stream path;
// a non-null stream enqueues the async copy on that stream.
// ---------------------------------------------------------------------------

namespace {
// When hipHostRegister() page-locks expert weight envelopes, an adjacent
// non-expert host tensor (e.g. a router weight sharing the first boundary page)
// can have its base pointer INSIDE [lo, hi) while [ptr, ptr+bytes) extends PAST
// hi.  ROCm's SVM memobj lookup rejects any copy starting inside a registered
// memobj that extends past its end with hipErrorInvalidValue.  Retry such a
// failed H2D via an ordinary unregistered host bounce buffer (malloc pages do
// not match the SVM memobj key), which always succeeds.
int h2d_bounce_fallback(void * dst_dev, const void * src_host, size_t bytes,
                        hipStream_t s) {
    void * tmp = std::malloc(bytes);
    if (tmp == nullptr) return -2;
    std::memcpy(tmp, src_host, bytes);
    hipError_t err;
    if (s)
        err = hipMemcpyAsync(dst_dev, tmp, bytes, hipMemcpyHostToDevice, s);
    else
        err = hipMemcpy(dst_dev, tmp, bytes, hipMemcpyHostToDevice);
    hipError_t sync_err = hipSuccess;
    if (err == hipSuccess && s) sync_err = hipStreamSynchronize(s);
    std::free(tmp);
    if (err != hipSuccess) return hip_rc(err);
    return hip_rc(sync_err);
}
} // namespace

int si_hip_gfx906_mem_h2d(void * dst_dev, const void * src_host, size_t bytes, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (dst_dev == nullptr || src_host == nullptr || bytes == 0) return -1;
    hipStream_t s = stream ? as_stream(stream) : nullptr;
    hipError_t err;
    if (s == nullptr)
        err = hipMemcpy(dst_dev, src_host, bytes, hipMemcpyHostToDevice);
    else
        err = hipMemcpyAsync(dst_dev, src_host, bytes, hipMemcpyHostToDevice, s);
    if (err == hipErrorInvalidValue && in_registered_host_range(src_host)) {
        // Clear the failed call's last-error before attempting the fallback.
        // Restricted to pointers inside a range we registered ourselves so we
        // never mask genuine invalid-host-pointer errors with a bounce copy.
        (void)hipGetLastError();
        return h2d_bounce_fallback(dst_dev, src_host, bytes, s);
    }
    return hip_rc(err);
}

int si_hip_gfx906_mem_d2h(void * dst_host, const void * src_dev, size_t bytes, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (dst_host == nullptr || src_dev == nullptr || bytes == 0) return -1;
    if (stream == nullptr)
        return hip_rc(hipMemcpy(dst_host, src_dev, bytes, hipMemcpyDeviceToHost));
    return hip_rc(hipMemcpyAsync(dst_host, src_dev, bytes,
                                 hipMemcpyDeviceToHost, as_stream(stream)));
}

int si_hip_gfx906_mem_d2d(void * dst_dev, const void * src_dev, size_t bytes, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (dst_dev == nullptr || src_dev == nullptr || bytes == 0) return -1;
    if (stream == nullptr)
        return hip_rc(hipMemcpy(dst_dev, src_dev, bytes, hipMemcpyDeviceToDevice));
    return hip_rc(hipMemcpyAsync(dst_dev, src_dev, bytes,
                                 hipMemcpyDeviceToDevice, as_stream(stream)));
}

int si_hip_gfx906_mem_memset(void * dst_dev, int value, size_t bytes, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (dst_dev == nullptr || bytes == 0) return -1;
    if (stream == nullptr)
        return hip_rc(hipMemset(dst_dev, value, bytes));
    return hip_rc(hipMemsetAsync(dst_dev, value, bytes, as_stream(stream)));
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

int si_hip_gfx906_stream_create(void ** out_stream, int non_blocking) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_stream == nullptr) return -1;
    hipStream_t s = nullptr;
    const unsigned flags = non_blocking ? hipStreamNonBlocking : hipStreamDefault;
    const hipError_t err = hipStreamCreateWithFlags(&s, flags);
    if (err != hipSuccess) return hip_rc(err);
    *out_stream = reinterpret_cast<void *>(s);
    return 0;
}

int si_hip_gfx906_stream_destroy(void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream == nullptr) return 0;
    return hip_rc(hipStreamDestroy(as_stream(stream)));
}

int si_hip_gfx906_stream_sync(void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream == nullptr) return hip_rc(hipDeviceSynchronize());
    return hip_rc(hipStreamSynchronize(as_stream(stream)));
}

int si_hip_gfx906_stream_wait_event(void * stream, void * event) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream == nullptr || event == nullptr) return -1;
    return hip_rc(hipStreamWaitEvent(as_stream(stream), as_event(event), 0));
}

int si_hip_gfx906_device_sync(void) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    return hip_rc(hipDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// Events (timing disabled; only record / wait / query / sync are needed).
// ---------------------------------------------------------------------------

int si_hip_gfx906_event_create(void ** out_event, int blocking_sync) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_event == nullptr) return -1;
    unsigned flags = hipEventDisableTiming;
    if (blocking_sync) flags |= hipEventBlockingSync;
    hipEvent_t e = nullptr;
    const hipError_t err = hipEventCreateWithFlags(&e, flags);
    if (err != hipSuccess) return hip_rc(err);
    *out_event = reinterpret_cast<void *>(e);
    return 0;
}

int si_hip_gfx906_event_create_timed(void ** out_event) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (out_event == nullptr) return -1;
    hipEvent_t e = nullptr;
    const hipError_t err = hipEventCreateWithFlags(&e, 0);
    if (err != hipSuccess) return hip_rc(err);
    *out_event = reinterpret_cast<void *>(e);
    return 0;
}

int si_hip_gfx906_event_destroy(void * event) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (event == nullptr) return 0;
    return hip_rc(hipEventDestroy(as_event(event)));
}

int si_hip_gfx906_event_record(void * event, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (event == nullptr) return -1;
    return hip_rc(hipEventRecord(as_event(event), as_stream(stream)));
}

int si_hip_gfx906_event_wait(void * event, void * stream) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (event == nullptr || stream == nullptr) return -1;
    return hip_rc(hipStreamWaitEvent(as_stream(stream), as_event(event), 0));
}

int si_hip_gfx906_event_query(void * event) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (event == nullptr) return -1;
    const hipError_t err = hipEventQuery(as_event(event));
    if (err == hipSuccess) return 1;
    if (err == hipErrorNotReady) {
        // hipEventQuery(NotReady) sets thread-local last error in ROCm; clear it
        // so a subsequent kernel launch's hipGetLastError() is not misled.
        (void)hipGetLastError();
        return 0;
    }
    return hip_rc(err);
}

int si_hip_gfx906_event_sync(void * event) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (event == nullptr) return -1;
    return hip_rc(hipEventSynchronize(as_event(event)));
}

}  // extern "C"

// ---------------------------------------------------------------------------
// si::memory::IMemoryBackend adapter for the standalone shallow-infra-memory
// library.  Every method forwards to the C ABI above; no HIP call is added
// here.  The factory returns a process-static instance (non-owning).
// ---------------------------------------------------------------------------
namespace {

class Gfx906MemoryBackend final : public si::memory::IMemoryBackend {
public:
    const char * name() const override { return "hip-gfx906"; }

    void * device_alloc(size_t bytes) override {
        void * p = nullptr;
        return si_hip_gfx906_mem_alloc(&p, bytes) == 0 ? p : nullptr;
    }
    bool device_free(void * ptr, size_t bytes) override {
        return si_hip_gfx906_mem_free(ptr, bytes) == 0;
    }
    bool memory_info(si::memory::MemoryInfo * out) override {
        if (out == nullptr) return false;
        return si_hip_gfx906_mem_info(&out->free_bytes, &out->total_bytes) == 0;
    }

    void * host_alloc(size_t bytes, bool pinned) override {
        void * p = nullptr;
        return si_hip_gfx906_mem_host_alloc(&p, bytes, pinned ? 1 : 0) == 0 ? p : nullptr;
    }
    bool host_free(void * ptr, size_t bytes) override {
        return si_hip_gfx906_mem_host_free(ptr, bytes) == 0;
    }

    bool h2d(void * dst_dev, const void * src_host, size_t bytes, void * stream) override {
        return si_hip_gfx906_mem_h2d(dst_dev, src_host, bytes, stream) == 0;
    }
    bool d2h(void * dst_host, const void * src_dev, size_t bytes, void * stream) override {
        return si_hip_gfx906_mem_d2h(dst_host, src_dev, bytes, stream) == 0;
    }
    bool d2d(void * dst_dev, const void * src_dev, size_t bytes, void * stream) override {
        return si_hip_gfx906_mem_d2d(dst_dev, src_dev, bytes, stream) == 0;
    }
    bool memset_device(void * dst_dev, int value, size_t bytes, void * stream) override {
        return si_hip_gfx906_mem_memset(dst_dev, value, bytes, stream) == 0;
    }

    void * stream_create(bool non_blocking) override {
        void * s = nullptr;
        return si_hip_gfx906_stream_create(&s, non_blocking ? 1 : 0) == 0 ? s : nullptr;
    }
    bool stream_destroy(void * stream) override {
        return si_hip_gfx906_stream_destroy(stream) == 0;
    }
    bool stream_sync(void * stream) override {
        return si_hip_gfx906_stream_sync(stream) == 0;
    }
    bool stream_wait_event(void * stream, void * event) override {
        return si_hip_gfx906_stream_wait_event(stream, event) == 0;
    }
    bool device_sync() override {
        return si_hip_gfx906_device_sync() == 0;
    }

    void * event_create(bool blocking_sync) override {
        void * e = nullptr;
        return si_hip_gfx906_event_create(&e, blocking_sync ? 1 : 0) == 0 ? e : nullptr;
    }
    bool event_destroy(void * event) override {
        return si_hip_gfx906_event_destroy(event) == 0;
    }
    bool event_record(void * event, void * stream) override {
        return si_hip_gfx906_event_record(event, stream) == 0;
    }
    bool event_wait(void * event, void * stream) override {
        return si_hip_gfx906_event_wait(event, stream) == 0;
    }
    int event_query(void * event) override {
        return si_hip_gfx906_event_query(event);  // 1 ready / 0 pending / <0 error
    }
    bool event_sync(void * event) override {
        return si_hip_gfx906_event_sync(event) == 0;
    }
};

}  // namespace

extern "C" void * si_hip_gfx906_memory_backend(void) {
    static Gfx906MemoryBackend instance;
    return static_cast<si::memory::IMemoryBackend *>(&instance);
}
