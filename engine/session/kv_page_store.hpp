// Shallow Infra W4 — shared device-copy backend abstraction + host cold page store.
//
// The W4 infrastructure modules (PageManager / ExpertCache / SessionManager /
// PredictorBridge) must be unit-testable on a CPU-only machine without a GPU,
// while on the target MI50 they must drive the frozen DeviceBackend v2
// (engine/gpu.hpp).  ICopyBackend is the single seam:
//
//   * make_gpu_copy_backend(GpuHandle*) wraps the real gpu.hpp async-copy /
//     event / allocation API (copy stream, event ids, no implicit sync inside
//     copy ops);
//   * make_mock_copy_backend() implements the same surface with ordinary host
//     malloc + memcpy and immediately-completed event ids, so the full state
//     machine and data-flow can be exercised in CPU tests;
//   * make_default_copy_backend(nullptr) returns the mock backend (the
//     documented "host memory / planning mode"); a non-null GpuHandle selects
//     the real backend.
//
// Tests may also inject a custom ICopyBackend (e.g. a delayed-event backend) to
// exercise in-flight double-buffer behaviour.
//
// HostPageStore is the host cold tier for paged KV (plain host memory, one
// fixed-size byte slot per cold physical page).  It performs no copies itself;
// PageManager moves bytes through ICopyBackend.
#pragma once

#include "gpu/gpu.hpp"
#include "shallow_infra/memory/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace si::memory { class VramManager; }

namespace si {

namespace mem = ::si::memory;

// ---------------------------------------------------------------------------
// ICopyBackend — allocation + asynchronous copy/event seam used by W4.
//
// Threading: the real backend maps 1:1 to gpu.hpp.  All async copies are
// enqueued on the backend copy stream and return an opaque nonzero event id;
// eventReady() is a non-blocking query, eventSync() blocks the host.  The mock
// backend completes every copy synchronously and marks its events ready.
// ---------------------------------------------------------------------------
class ICopyBackend {
public:
    virtual ~ICopyBackend() = default;

    // "gpu" or "mock" (for logs / tests).
    virtual const char * name() const = 0;

    // Device-side allocation.  allocZero additionally zero-fills the buffer
    // before returning (initialization copy; one-time, not a hot-path op).
    //
    // In VramManager mode W4 policy modules allocate through VramLeaseBroker
    // named pools, NOT through this generic surface; alloc() remains as the
    // legacy/backend safety valve and is tagged Custom.  allocTagged lets a
    // caller attach the correct Purpose/Owner when a raw lease is unavoidable.
    virtual void * alloc(size_t nbytes) = 0;
    virtual void * allocTagged(size_t nbytes, mem::Purpose purpose,
                               mem::Owner owner, uint32_t session_id = 0);
    virtual void * allocZero(size_t nbytes) = 0;
    virtual void free_buf(void * ptr, size_t nbytes) = 0;
    // Reap fence-ready retired leases held by the backend (default: no-op;
    // VramLeaseBroker::poll() drives the same poll_reap globally).
    virtual size_t pollRetired();

    // Async copies; 0 on failure.  src_host must stay valid until the returned
    // event completes (gpu.hpp contract).
    virtual uint64_t h2dAsync(void * dst_dev, const void * src_host, size_t nbytes) = 0;
    // H2D on an explicit stream (default: existing h2dAsync on canonical copy stream).
    virtual uint64_t h2dAsyncOnStream(void * dst_dev, const void * src_host,
                                      size_t nbytes, void * stream) {
        (void)stream; return h2dAsync(dst_dev, src_host, nbytes);
    }
    // Mapped pinned host memory usable directly as a device source for a
    // compute-stream kernel copy (zero-copy staging, no copy-stream DMA).
    // Return false when the backend has no mapped-host support (mock/CPU).
    virtual bool mappedHostAlloc(size_t nbytes, void ** host_ptr, void ** dev_ptr) {
        (void)nbytes; (void)host_ptr; (void)dev_ptr;
        return false;
    }
    virtual void mappedHostFree(void * host_ptr) { (void)host_ptr; }
    // Copy a small mapped-host staging buffer into device memory on the
    // compute stream (ordered with subsequent kernels, no event required).
    virtual bool copyMappedToDeviceOnCompute(void * dst_dev,
                                             const void * src_host_mapped,
                                             size_t nbytes) {
        (void)dst_dev; (void)src_host_mapped; (void)nbytes;
        return false;
    }
    // H2D without an event; caller records one copyMarker() for a batch of
    // copies issued on the same stream (FIFO completion).
    virtual bool h2dCopyOnly(void * dst_dev, const void * src_host, size_t nbytes,
                             void * stream) {
        const uint64_t ev = h2dAsyncOnStream(dst_dev, src_host, nbytes, stream);
        if (!ev) return false;
        eventRelease(ev);
        return true;
    }
    // Completion marker on the copy stream (default: compute marker).
    virtual uint64_t copyMarker() { return computeMarker(); }
    // Concurrent batch H2D when the backend supports it (default: sequential
    // h2dAsync).  On failure every event created by this call is released and
    // out_events is zeroed (caller must not release partially-filled entries).
    // Page-lock an existing host range (default: no-op success owned).  Return
    // 0 = registered/owned (caller must hostUnregister), 1 = already registered
    // elsewhere (do NOT hostUnregister), <0 = failure (fallback pageable).
    virtual int hostRegister(void * host_ptr, size_t bytes) {
        (void)host_ptr; (void)bytes; return 0;
    }
    virtual bool hostUnregister(void * host_ptr) {
        (void)host_ptr; return true;
    }
    virtual bool h2dAsyncBatch(int count, void * const * dst_dev,
                               const void * const * src_host,
                               const size_t * nbytes, uint64_t * out_events) {
        if (count <= 0 || count > 8) return false;
        for (int i = 0; i < count; ++i) {
            out_events[i] = h2dAsync(dst_dev[i], src_host[i], nbytes[i]);
            if (!out_events[i]) {
                for (int j = 0; j < i; ++j) eventRelease(out_events[j]);
                for (int j = 0; j <= i; ++j) out_events[j] = 0;
                return false;
            }
        }
        return true;
    }
    // D2D copy without an event; caller records one copyMarker() for a batch.
    virtual bool d2dCopyOnly(void * dst_dev, const void * src_dev, size_t nbytes) {
        const uint64_t ev = d2dAsync(dst_dev, src_dev, nbytes);
        if (!ev) return false;
        eventRelease(ev);
        return true;
    }
    virtual uint64_t d2hAsync(void * dst_host, const void * src_dev, size_t nbytes) = 0;
    virtual uint64_t d2hAsyncOnStream(void * dst_host, const void * src_dev, size_t nbytes, void * stream) { (void)stream; return d2hAsync(dst_host, src_dev, nbytes); }
    virtual uint64_t d2dAsync(void * dst_dev, const void * src_dev, size_t nbytes) = 0;

    // Events.
    virtual bool eventReady(uint64_t event) = 0;
    virtual bool eventSync(uint64_t event) = 0;
    virtual void eventRelease(uint64_t event) = 0;
    // Stream ordering: make the compute / copy stream wait for an event.
    virtual bool eventWaitCompute(uint64_t event) = 0;
    virtual bool eventWaitCopy(uint64_t event) = 0;

    // Stream / boundary helpers.
    virtual bool copySync() = 0;
    virtual bool computeSync() = 0;
    // Marker on the compute stream (used to order copy -> compute dependencies).
    virtual uint64_t computeMarker() = 0;
    virtual void * computeStream() = 0;
    virtual void * copyStream() = 0;

    // Accounting (bytes actually allocated through this backend).
    virtual uint64_t bytesLive() const = 0;
    virtual uint64_t h2dBytes() const = 0;
    virtual uint64_t d2hBytes() const = 0;
    virtual uint64_t copyOps() const = 0;
};

// Real HIP backend over an existing gpu.hpp GpuHandle.  Returns nullptr if h
// is null; prefer make_default_copy_backend for the nullptr -> mock fallback.
//
// All device allocations are leases from the injected si::memory::VramManager
// formal pools — the backend never calls gpu_alloc/hipMalloc itself.
// W5's EngineRuntime owns the manager (init with buildVramBudgetPlan + an
// IMemoryBackend).  If vram is null or uninitialized, alloc() returns nullptr
// instead of bypassing the ledger.
std::unique_ptr<ICopyBackend> make_gpu_copy_backend(GpuHandle * h,
                                                    mem::VramManager * vram = nullptr);

// CPU-only mock: "device" pointers are ordinary host allocations and all
// copies are memcpy with immediately ready event ids.
std::unique_ptr<ICopyBackend> make_mock_copy_backend();

// gpu != nullptr -> real backend; gpu == nullptr -> mock host-memory backend.
std::unique_ptr<ICopyBackend> make_default_copy_backend(GpuHandle * gpu);

// ---------------------------------------------------------------------------
// HostPageStore — fixed-capacity host cold-page pool.
//
// Every slot holds exactly page_bytes bytes (the K+V payload of one logical
// KV page, layout chosen by PageManager).  Slots are allocated/freed by index;
// the store never touches the device.  Capacity 0 means "no host cold tier":
// PageManager then drops evicted pages instead of offloading them.
// ---------------------------------------------------------------------------
class HostPageStore {
public:
    HostPageStore() = default;
    HostPageStore(int capacity_pages, size_t page_bytes);

    int capacity() const { return static_cast<int>(slots_.size()); }
    int used() const { return used_; }
    size_t pageBytes() const { return page_bytes_; }
    bool valid() const { return page_bytes_ > 0 && capacity() > 0; }

    // Reserve one slot; returns its index or -1 when full / disabled.
    int allocSlot();
    // Release a slot previously returned by allocSlot().
    void freeSlot(int slot);
    void clear();

    uint8_t * data(int slot);
    const uint8_t * data(int slot) const;

private:
    size_t page_bytes_ = 0;
    std::vector<std::vector<uint8_t>> slots_;
    std::vector<int> free_list_;
    int used_ = 0;
};

} // namespace si
