// W4 shared copy-backend implementations (real gpu.hpp wrapper + CPU mock)
// and the HostPageStore cold-tier pool.
#include "session/kv_page_store.hpp"

#include "gpu/gpu_vec.hpp"
#include "shallow_infra/memory/vram_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>

namespace si {

namespace {

// ---------------------------------------------------------------------------
// Real backend: copies/events forward to the frozen DeviceBackend v2 C++ API;
// every device allocation is a VramManager lease (the only physical
// hipMalloc site is the helper gfx906_memory C ABI behind VramManager).
// ---------------------------------------------------------------------------
class GpuCopyBackend final : public ICopyBackend {
public:
    GpuCopyBackend(GpuHandle * h, mem::VramManager * vram) : h_(h), vram_(vram) {}

    const char * name() const override { return "gpu"; }

    mem::VramManager * vm() { return vram_; }

    void * alloc(size_t nbytes) override {
        return allocTagged(nbytes, mem::Purpose::Custom, mem::Owner::DeviceBackend, 0);
    }

    void * allocTagged(size_t nbytes, mem::Purpose purpose, mem::Owner owner,
                       uint32_t session_id) override {
        if (!h_ || nbytes == 0) return nullptr;
        mem::VramManager * vm = this->vm();
        if (!vm || !vm->initialized()) {
            if (!warned_no_vram_) {
                std::fprintf(stderr,
                    "[w4-gpu] VramManager not injected/initialized; refusing raw "
                    "device alloc of %zu B (W5 must init the budget plan first)\n",
                    nbytes);
                warned_no_vram_ = true;
            }
            return nullptr;
        }
        // Generic safety-valve allocation; policy modules normally use
        // VramLeaseBroker named pools (KVCachePages/ExpertSlotPool/...).
        const uint64_t id = vm->alloc(owner, purpose, session_id, nbytes, 256);
        if (id == 0) return nullptr;
        mem::Lease info{};
        vm->lease_info(id, &info);
        leases_[info.ptr] = {id, nbytes};
        live_ += nbytes;
        return info.ptr;
    }

    void * allocZero(size_t nbytes) override {
        void * dev = alloc(nbytes);
        if (!dev) return nullptr;
        // One-time initialization: stage zeros through the synchronous H2D
        // path (also drains the compute stream, which is harmless at init).
        std::vector<uint8_t> zeros(nbytes, 0);
        if (!gpu_h2d_sync(h_, dev, zeros.data(), nbytes)) {
            free_buf(dev, nbytes);
            return nullptr;
        }
        return dev;
    }

    void free_buf(void * ptr, size_t nbytes) override {
        (void)nbytes;
        if (!ptr) return;
        auto it = leases_.find(ptr);
        mem::VramManager * vm = this->vm();
        if (it != leases_.end()) {
            const uint64_t id = it->second.id;
            const size_t bytes = it->second.bytes;
            if (vm && vm->initialized()) {
                // Fence 0 is valid only when the caller has already synced
                // the owning copy stream; otherwise the caller must use
                // VramLeaseBroker::freeArena(..., event) / release_after(id,
                // event).  Reaping happens at the next broker.poll() boundary
                // via poll_reap(event_ready), never with a null callback.
                vm->release_after(id, 0);
            }
            live_ -= bytes;
            leases_.erase(it);
        } else if (vm && vm->initialized()) {
            // Pointer not leased through this backend (e.g. a pool base):
            // never free it here; the owning module releases its leases.
            std::fprintf(stderr, "[w4-gpu] free_buf on non-lease pointer %p\n", ptr);
        }
    }

    size_t pollRetired() override {
        mem::VramManager * vm = this->vm();
        if (!vm || !vm->initialized()) return 0;
        return vm->poll_reap([this](uint64_t ev) { return gpu_event_ready(h_, ev); });
    }

    uint64_t h2dAsync(void * dst, const void * src, size_t n) override {
        return gpu_h2d_async(h_, dst, src, n);
    }
    uint64_t h2dAsyncOnStream(void * dst, const void * src, size_t n, void * stream) override {
        return gpu_h2d_async_on(h_, dst, src, n, stream);
    }
    bool h2dCopyOnly(void * dst, const void * src, size_t n, void * stream) override {
        return gpu_h2d_copy_only(h_, dst, src, n, stream);
    }
    uint64_t copyMarker() override {
        return gpu_copy_marker(h_);
    }
    bool mappedHostAlloc(size_t nbytes, void ** host_ptr, void ** dev_ptr) override {
        return gpu_host_alloc_mapped(host_ptr, dev_ptr, nbytes) == 0;
    }
    void mappedHostFree(void * host_ptr) override {
        (void)gpu_host_free_mapped(host_ptr);
    }
    bool copyMappedToDeviceOnCompute(void * dst_dev, const void * src_host_mapped,
                                     size_t nbytes) override {
        if (!h_ || !dst_dev || !src_host_mapped || nbytes == 0 || (nbytes & 3u) != 0)
            return false;
        return gpu_copy_f32(h_, static_cast<const float *>(src_host_mapped),
                            static_cast<float *>(dst_dev),
                            static_cast<int>(nbytes >> 2));
    }
    int hostRegister(void * host_ptr, size_t bytes) override {
        return gpu_host_register(host_ptr, bytes);
    }
    bool hostUnregister(void * host_ptr) override {
        return gpu_host_unregister(host_ptr);
    }
    bool h2dAsyncBatch(int count, void * const * dst, const void * const * src,
                       const size_t * nbytes, uint64_t * out) override {
        return gpu_h2d_async_batch(h_, count, dst, src, nbytes, out);
    }
    uint64_t d2hAsync(void * dst, const void * src, size_t n) override {
        return gpu_d2h_async(h_, dst, src, n);
    }
    uint64_t d2hAsyncOnStream(void * dst, const void * src, size_t n, void * stream) override {
        return gpu_d2h_async(h_, dst, src, n, stream);
    }
    uint64_t d2dAsync(void * dst, const void * src, size_t n) override {
        return gpu_d2d_async(h_, dst, src, n);
    }
    bool d2dCopyOnly(void * dst, const void * src, size_t n) override {
        return gpu_d2d_copy_only(h_, dst, src, n);
    }

    bool eventReady(uint64_t ev) override { return gpu_event_ready(h_, ev); }
    bool eventSync(uint64_t ev) override { return gpu_event_sync(h_, ev); }
    void eventRelease(uint64_t ev) override { gpu_event_release(h_, ev); }
    bool eventWaitCompute(uint64_t ev) override { return gpu_event_wait_compute(h_, ev); }
    bool eventWaitCopy(uint64_t ev) override { return gpu_event_wait_copy(h_, ev); }

    bool copySync() override { return gpu_copy_sync(h_); }
    bool computeSync() override { return gpu_compute_sync(h_); }
    uint64_t computeMarker() override { return gpu_compute_marker(h_); }
    void * computeStream() override { return gpu_compute_stream(h_); }
    void * copyStream() override { return gpu_copy_stream(h_); }

    uint64_t bytesLive() const override { return live_; }
    uint64_t h2dBytes() const override {
        GpuBackendStats s{};
        return gpu_stats(h_, &s) ? s.h2d_bytes : 0;
    }
    uint64_t d2hBytes() const override {
        GpuBackendStats s{};
        return gpu_stats(h_, &s) ? s.d2h_bytes : 0;
    }
    uint64_t copyOps() const override {
        GpuBackendStats s{};
        return gpu_stats(h_, &s) ? s.copy_ops : 0;
    }

private:
    struct LeaseRec { uint64_t id; size_t bytes; };
    GpuHandle * h_;
    mem::VramManager * vram_;
    std::unordered_map<void *, LeaseRec> leases_;
    uint64_t live_ = 0;
    bool warned_no_vram_ = false;
};

// ---------------------------------------------------------------------------
// Mock backend: host malloc "device" memory, synchronous memcpy copies and
// immediately-ready event ids.  Every returned event is owned by the caller
// and may be released; release is a no-op beyond bookkeeping.
// ---------------------------------------------------------------------------
class MockCopyBackend final : public ICopyBackend {
public:
    const char * name() const override { return "mock"; }

    void * alloc(size_t nbytes) override {
        if (nbytes == 0) return nullptr;
        void * p = std::aligned_alloc(256, nbytes);
        if (p) {
            live_ += nbytes;
            allocs_[p] = nbytes;
        }
        return p;
    }

    void * allocZero(size_t nbytes) override {
        if (nbytes == 0) return nullptr;
        void * p = std::calloc(1, nbytes);
        if (p) {
            live_ += nbytes;
            allocs_[p] = nbytes;
        }
        return p;
    }

    void free_buf(void * ptr, size_t nbytes) override {
        if (!ptr) return;
        auto it = allocs_.find(ptr);
        if (it != allocs_.end()) {
            live_ -= it->second;
            allocs_.erase(it);
        } else if (nbytes) {
            live_ -= nbytes;
        }
        std::free(ptr);
    }

    uint64_t h2dAsync(void * dst, const void * src, size_t n) override {
        if (!dst || !src || n == 0) return 0;
        std::memcpy(dst, src, n);
        ++copy_ops_;
        h2d_bytes_ += n;
        return next_event_++;
    }
    uint64_t d2hAsync(void * dst, const void * src, size_t n) override {
        if (!dst || !src || n == 0) return 0;
        std::memcpy(dst, src, n);
        ++copy_ops_;
        d2h_bytes_ += n;
        return next_event_++;
    }
    uint64_t d2dAsync(void * dst, const void * src, size_t n) override {
        if (!dst || !src || n == 0) return 0;
        std::memcpy(dst, src, n);
        ++copy_ops_;
        return next_event_++;
    }

    bool eventReady(uint64_t ev) override { return ev != 0; }
    bool eventSync(uint64_t ev) override { return ev != 0; }
    void eventRelease(uint64_t) override {}
    bool eventWaitCompute(uint64_t) override { return true; }
    bool eventWaitCopy(uint64_t) override { return true; }

    bool copySync() override { return true; }
    bool computeSync() override { return true; }
    uint64_t computeMarker() override { return next_event_++; }
    void * computeStream() override { return reinterpret_cast<void *>(1); }
    void * copyStream() override { return reinterpret_cast<void *>(2); }

    uint64_t bytesLive() const override { return live_; }
    uint64_t h2dBytes() const override { return h2d_bytes_; }
    uint64_t d2hBytes() const override { return d2h_bytes_; }
    uint64_t copyOps() const override { return copy_ops_; }

private:
    uint64_t next_event_ = 1;
    uint64_t copy_ops_ = 0;
    uint64_t h2d_bytes_ = 0;
    uint64_t d2h_bytes_ = 0;
    uint64_t live_ = 0;
    std::unordered_map<void *, size_t> allocs_;
};

} // namespace

// Default tagged allocation falls back to the untagged backend surface.
void * ICopyBackend::allocTagged(size_t nbytes, mem::Purpose /*purpose*/,
                                 mem::Owner /*owner*/, uint32_t /*session_id*/) {
    return alloc(nbytes);
}

size_t ICopyBackend::pollRetired() { return 0; }

std::unique_ptr<ICopyBackend> make_gpu_copy_backend(GpuHandle * h,
                                                   mem::VramManager * vram) {
    if (!h) return nullptr;
    return std::make_unique<GpuCopyBackend>(h, vram);
}

std::unique_ptr<ICopyBackend> make_mock_copy_backend() {
    return std::make_unique<MockCopyBackend>();
}

std::unique_ptr<ICopyBackend> make_default_copy_backend(GpuHandle * gpu) {
    if (gpu) return make_gpu_copy_backend(gpu);
    return make_mock_copy_backend();
}

// ---------------------------------------------------------------------------
// HostPageStore
// ---------------------------------------------------------------------------
HostPageStore::HostPageStore(int capacity_pages, size_t page_bytes)
    : page_bytes_(page_bytes) {
    if (capacity_pages <= 0 || page_bytes == 0) return;
    slots_.resize(static_cast<size_t>(capacity_pages));
    for (auto & s : slots_) s.resize(page_bytes_);
    free_list_.reserve(capacity_pages);
    for (int i = capacity_pages - 1; i >= 0; --i) free_list_.push_back(i);
}

int HostPageStore::allocSlot() {
    if (free_list_.empty()) return -1;
    const int slot = free_list_.back();
    free_list_.pop_back();
    ++used_;
    return slot;
}

void HostPageStore::freeSlot(int slot) {
    if (slot < 0 || slot >= capacity()) return;
    for (int s : free_list_)
        if (s == slot) return; // double free guard
    free_list_.push_back(slot);
    --used_;
}

void HostPageStore::clear() {
    free_list_.clear();
    for (int i = capacity() - 1; i >= 0; --i) free_list_.push_back(i);
    used_ = 0;
}

uint8_t * HostPageStore::data(int slot) {
    if (slot < 0 || slot >= capacity()) return nullptr;
    return slots_[static_cast<size_t>(slot)].data();
}

const uint8_t * HostPageStore::data(int slot) const {
    if (slot < 0 || slot >= capacity()) return nullptr;
    return slots_[static_cast<size_t>(slot)].data();
}

} // namespace si
