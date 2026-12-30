#pragma once
// Helpers shared by the batched prefill implementation and its debug/profiling
// paths.  Kept out of qwen4_prefill_batch.cpp to keep that TU readable and
// under its line budget.
#include "qwen4_impl.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace si {
namespace pfutil {

struct BatchAlloc {
    void * ptr = nullptr;
    size_t bytes = 0;
};

// RAII device scratch for one batched prefill call.  Everything is freed on
// scope exit after draining the compute stream, so neither normal completion
// nor an exception can leak persistent device allocations.
class BatchScratch {
public:
    explicit BatchScratch(GpuHandle * gpu) : gpu_(gpu) {}
    ~BatchScratch() {
        if (!gpu_) return;
        gpu_compute_sync(gpu_);
        for (auto & b : bufs_) {
            if (b.ptr) gpu_free(gpu_, b.ptr, b.bytes);
        }
    }

    void * alloc(size_t bytes) {
        void * p = gpu_alloc(gpu_, bytes ? bytes : 4);
        if (!p) throw std::runtime_error("prefill batch scratch allocation failed");
        bufs_.push_back({p, bytes ? bytes : 4});
        return p;
    }

private:
    GpuHandle * gpu_;
    std::vector<BatchAlloc> bufs_;
};

inline bool q8_type(const Tensor * t) {
    return t && static_cast<int>(t->type) == 8 && (t->ne0() % 32) == 0;
}

inline int env_chunk_tokens() {
    const char * e = std::getenv("SI_PREFILL_CHUNK_TOKENS");
    int v = e ? std::atoi(e) : 32;
    if (v < 4) v = 4;
    if (v > 256) v = 256;
    return v;
}

struct PinnedHostBuf {
    void * p = nullptr;
    size_t bytes = 0;
    GpuHandle * gpu = nullptr;
    bool reg = false;
    ~PinnedHostBuf() {
        if (p) {
            // Async H2D may still be reading this host slab during exception
            // unwinding.  Drain before unregister/free, independently of the
            // device-scratch destructor's ordering.
            if (gpu) (void)gpu_compute_sync(gpu);
            if (reg && gpu) gpu_host_unregister(p);
            std::free(p);
        }
    }
};

constexpr int kBtRingSlots = 4;
struct BtRing {
    int32_t * dev = nullptr;
    int32_t * pin = nullptr;
    size_t n = 0;
    int slot = 0;
    GpuHandle * gpu = nullptr;
    uint64_t ev[kBtRingSlots] = {0, 0, 0, 0};
    ~BtRing() {
        if (!gpu) return;
        for (uint64_t & e : ev) {
            if (e) {
                (void)gpu_event_sync(gpu, e);
                gpu_event_release(gpu, e);
                e = 0;
            }
        }
    }
};

struct PleRing {
    float * pin = nullptr;
    size_t cap = 0;
    int slot = 0;
    uint64_t ev[4] = {0, 0, 0, 0};
    GpuHandle * gpu = nullptr;
    ~PleRing() {
        if (!gpu) return;
        (void)gpu_compute_sync(gpu);
        for (uint64_t & e : ev) if (e) gpu_event_release(gpu, e);
    }
};

inline bool debug_enabled() {
    const char * d = std::getenv("SI_PREFILL_DEBUG_DIR");
    return d && *d;
}

inline bool debug_wanted(int position) {
    const char * pd = std::getenv("SI_PREFILL_DEBUG_POS");
    if (pd && *pd) {
        const char * p = pd;
        while (*p) {
            char * end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end != p && v == position) return true;
            if (*end != ',') break;
            p = end + 1;
        }
        return false;
    }
    return position <= 33;
}

inline bool debug_layer_wanted(int il) {
    const char * pl = std::getenv("SI_PREFILL_DEBUG_LAYERS");
    if (!pl || !*pl) return true;
    const char * p = pl;
    while (*p) {
        char * end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end != p && v == il) return true;
        if (*end != ',') break;
        p = end + 1;
    }
    return false;
}

inline void debug_dump(GpuHandle * gpu, const char * stage, int il,
                       int position, const float * ptr, size_t n) {
    const char * dir = std::getenv("SI_PREFILL_DEBUG_DIR");
    if (!dir || !*dir || !debug_wanted(position) || !debug_layer_wanted(il)) return;
    std::vector<float> host(n);
    if (!gpu_d2h_sync(gpu, host.data(), ptr, n * sizeof(float)))
        throw std::runtime_error("prefill debug download failed");
    char path[512];
    std::snprintf(path, sizeof(path), "%s/pos%d_%s_%d.bin", dir, position, stage, il);
    FILE * f = std::fopen(path, "wb");
    if (f) { std::fwrite(host.data(), sizeof(float), n, f); std::fclose(f); }
}

}  // namespace pfutil
}  // namespace si
