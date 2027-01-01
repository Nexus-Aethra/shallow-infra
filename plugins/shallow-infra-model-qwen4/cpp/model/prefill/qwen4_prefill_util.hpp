#pragma once
// Helpers shared by the batched prefill implementation and its debug/profiling
// paths.  Kept out of qwen4_prefill_batch.cpp to keep that TU readable and
// under its line budget.
#include "core/qwen4_impl.hpp"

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
    if (v > 512) v = 512;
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

template <typename Layers, typename Runtime>
inline void init_bt_rings(const Layers & layers, int n_layer, Runtime * runtime,
                          GpuHandle * gpu, BatchScratch & sc,
                          std::vector<BtRing> & bt_rings,
                          PinnedHostBuf & bt_pin_slab) {
    bt_rings.resize((size_t)n_layer);
    size_t bt_total_ints = 0;
    std::vector<size_t> bt_layer_off((size_t)n_layer, 0);
    for (int il = 0; il < n_layer; ++il) {
        if (!layers[(size_t)il].recr) {
            auto * pm = runtime->pageManagerForLayer(il);
            const size_t n = (size_t)pm->config().max_logical_pages;
            bt_layer_off[(size_t)il] = bt_total_ints;
            bt_total_ints += (size_t)kBtRingSlots * n;
            bt_rings[(size_t)il].n = n;
            bt_rings[(size_t)il].gpu = gpu;
        }
    }
    int32_t * bt_dev_slab = static_cast<int32_t *>(sc.alloc(bt_total_ints * sizeof(int32_t)));
    bt_pin_slab.gpu = gpu;
    bt_pin_slab.bytes = ((bt_total_ints * sizeof(int32_t)) + 4095u) & ~size_t(4095u);
    if (posix_memalign(&bt_pin_slab.p, 4096, bt_pin_slab.bytes ? bt_pin_slab.bytes : 4096) != 0)
        throw std::runtime_error("prefill batch bt pin alloc failed");
    std::memset(bt_pin_slab.p, 0, bt_pin_slab.bytes);
    bt_pin_slab.reg = (gpu_host_register(bt_pin_slab.p, bt_pin_slab.bytes) == 0);
    for (int il = 0; il < n_layer; ++il) {
        BtRing & r = bt_rings[(size_t)il];
        if (r.n > 0) {
            r.dev = bt_dev_slab + bt_layer_off[(size_t)il];
            r.pin = static_cast<int32_t *>(bt_pin_slab.p) + bt_layer_off[(size_t)il];
        }
    }
}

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

// Cross-sub-window MoE batching bookkeeping.  Keeps the fixed 32-token
// Mode A pool trajectory while deferring all sub-window MoE work to one
// grouped call per chunk: experts used by earlier sub-windows are pinned via
// planLayer (InUse, not evictable by Mode A admissions), and a union slot map
// overlaying those pinned slots on the Ready-only pool map is uploaded for
// later pool top-k steps and the final batched MoE launch.
struct MoeBatchState {
    int n_exp = 0;
    int max_subs = 0;
    int32_t * dev_map = nullptr;
    int32_t * pin_base = nullptr;
    bool map_valid = false;
    PinnedHostBuf pin_owner;
    std::vector<int32_t> union_map, map_last, pinned_slot, host_tok;
    std::vector<uint8_t> pinned;
    std::vector<uint16_t> new_pin;

    void init(GpuHandle * gpu, BatchScratch & sc, int n_exp_, int max_subs_) {
        n_exp = n_exp_;
        max_subs = max_subs_;
        dev_map = static_cast<int32_t *>(sc.alloc((size_t)n_exp * sizeof(int32_t)));
        pin_owner.gpu = gpu;
        pin_owner.bytes =
            (((size_t)max_subs * (size_t)n_exp * sizeof(int32_t)) + 4095u) & ~size_t(4095u);
        if (posix_memalign(&pin_owner.p, 4096, pin_owner.bytes ? pin_owner.bytes : 4096) != 0)
            throw std::runtime_error("prefill batch moe map pin alloc failed");
        std::memset(pin_owner.p, 0, pin_owner.bytes ? pin_owner.bytes : 4096);
        pin_owner.reg = (gpu_host_register(pin_owner.p, pin_owner.bytes) == 0);
        pin_base = static_cast<int32_t *>(pin_owner.p);
        union_map.assign((size_t)n_exp, -1);
        map_last.assign((size_t)n_exp, -1);
        pinned.assign((size_t)n_exp, 0);
        pinned_slot.assign((size_t)n_exp, -1);
    }

    void begin_layer() {
        std::fill(pinned.begin(), pinned.end(), uint8_t(0));
        std::fill(pinned_slot.begin(), pinned_slot.end(), -1);
        map_valid = false;
    }

    const int32_t * prepare_map(GpuHandle * gpu, ExpertCache * cache, int il, int sub_idx) {
        const std::vector<int32_t> & cur = cache->slotMapHost(il);
        for (int e = 0; e < n_exp; ++e)
            union_map[(size_t)e] = pinned[(size_t)e] ? pinned_slot[(size_t)e] : cur[(size_t)e];
        if (!map_valid ||
            std::memcmp(union_map.data(), map_last.data(), (size_t)n_exp * sizeof(int32_t)) != 0) {
            int32_t * dstp = pin_base + (size_t)sub_idx * (size_t)n_exp;
            std::memcpy(dstp, union_map.data(), (size_t)n_exp * sizeof(int32_t));
            const uint64_t ev = gpu_h2d_async_on(
                gpu, dev_map, dstp, (size_t)n_exp * sizeof(int32_t), gpu_compute_stream(gpu));
            if (!ev) throw std::runtime_error("prefill batch moe map upload failed");
            gpu_event_release(gpu, ev);
            map_last = union_map;
            map_valid = true;
        }
        return dev_map;
    }

    void pin_window(GpuHandle * gpu, ExpertCache * cache, int il,
                    const int32_t * tok_e, int cnt, int topk) {
        const size_t nte = (size_t)cnt * (size_t)topk;
        host_tok.resize(nte);
        if (!gpu_d2h_sync(gpu, host_tok.data(), tok_e, nte * sizeof(int32_t)))
            throw std::runtime_error("prefill batch assignment harvest failed");
        new_pin.clear();
        for (size_t i = 0; i < nte; ++i) {
            const int e = host_tok[i];
            if (e < 0 || e >= n_exp || pinned[(size_t)e]) continue;
            const int sl = cache->slotOfExpert(il, e);
            if (sl < 0) continue;
            pinned[(size_t)e] = 1;
            pinned_slot[(size_t)e] = sl;
            new_pin.push_back(static_cast<uint16_t>(e));
        }
        if (!new_pin.empty()) (void)cache->planLayer(il, new_pin, nullptr);
    }
};

inline bool moe_batch_opt_in() {
    const char * e = std::getenv("SI_PREFILL_MOE_BATCH");
    return e && e[0] == '1';
}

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

inline void debug_rows(GpuHandle * gpu, const char * stage, int il, int position,
                       const float * base, int rows, int stride) {
    if (!std::getenv("SI_PREFILL_DEBUG_DIR")) return;
    for (int i = 0; i < rows; ++i)
        debug_dump(gpu, stage, il, position + i,
                   base + (size_t)i * (size_t)stride, (size_t)stride);
}

// Shared expert for one prefill chunk.  Fused Q8_0 path (gate/up+SwiGLU one
// call, occupancy-tuned split-K) with SI_PREFILL_SHARED_FUSED=0 fallback to
// the separate generic GEMM + SwiGLU sequence.
template <typename GemmFn, typename DevFn>
inline bool prefill_shared_expert(GpuHandle * gpu, const Tensor * gate_w,
                                  const Tensor * up_w, const Tensor * down_w,
                                  const float * gate_inp, const float * x,
                                  float * g_tmp, float * u_tmp, float * h_tmp,
                                  float * d_tmp, float * sg_tmp, float * ws,
                                  size_t ws_floats, int hidden, int ff, int m,
                                  GemmFn && gemm, DevFn && dev,
                                  bool allow_fused = true) {
    static const bool fused = [] {
        const char * e = std::getenv("SI_PREFILL_SHARED_FUSED");
        return !(e && e[0] == '0');
    }();
    // The fused shared-expert tile kernels use BM32 token tiles; for small
    // verify batches (m <= 4) the unfused weight-reuse small-M GEMMs are far
    // faster than padding 4 rows into a 32-row tile.
    if (fused && allow_fused) {
        if (gpu_prefill_shared_gate_up_f32(gpu, x, dev(gate_w), dev(up_w),
                                           h_tmp, ws, ws_floats, hidden, ff,
                                           m) &&
            gpu_prefill_shared_down_f32(gpu, dev(down_w), h_tmp, d_tmp, ws,
                                        ws_floats, hidden, ff, m) &&
            gpu_moe_shared_gate_f32(gpu, x, gate_inp, sg_tmp, m, hidden))
            return true;
    }
    if (!gemm(gate_w, x, g_tmp, m) || !gemm(up_w, x, u_tmp, m) ||
        !gpu_swiglu_f32(gpu, g_tmp, u_tmp, h_tmp, m * ff) ||
        !gemm(down_w, h_tmp, d_tmp, m))
        return false;
    return gpu_moe_shared_gate_f32(gpu, x, gate_inp, sg_tmp, m, hidden);
}

}  // namespace pfutil
}  // namespace si
