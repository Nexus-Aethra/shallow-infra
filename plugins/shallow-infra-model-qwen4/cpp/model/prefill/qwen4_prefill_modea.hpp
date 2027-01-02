#pragma once
// Per-layer router-probability aggregate precomputation for batched prefill.
// One device->host harvest per layer-chunk replaces the per-32-token async D2H
// ring round-trip used by stepModeAPool(), letting the host run ahead smoothly.
// The per-window arithmetic is identical to gpu_prefill_prob_mean_update_f32.
#include "prefill/qwen4_prefill_util.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace si {
namespace pfutil {

struct ModeAProbHost {
    int n_exp = 0;
    PinnedHostBuf pin;
    float * h = nullptr;    // pinned host D2H target [max_win][n_exp]
    float * dev = nullptr;  // device window scratch [max_win][n_exp]
    // Per-layer trailing two window aggregates for the next chunk's steps.
    std::vector<float> prev2, prev1;
    std::vector<uint8_t> has2, has1;
    uint64_t ev_a = 0, ev_b = 0;
    bool pending = false;
    bool synced = false;

    void init(GpuHandle * gpu, BatchScratch & sc, int n_layer, int n_exp_,
              int max_win) {
        n_exp = n_exp_;
        dev = static_cast<float *>(
            sc.alloc((size_t)max_win * (size_t)n_exp * sizeof(float)));
        pin.gpu = gpu;
        pin.bytes = ((size_t)max_win * (size_t)n_exp * sizeof(float) + 4095u) &
                    ~size_t(4095u);
        if (pin.bytes == 0) pin.bytes = 4096;
        if (posix_memalign(&pin.p, 4096, pin.bytes) != 0)
            throw std::runtime_error("prefill batch modea host pin alloc failed");
        std::memset(pin.p, 0, pin.bytes);
        pin.reg = (gpu_host_register(pin.p, pin.bytes) == 0);
        h = static_cast<float *>(pin.p);
        prev2.assign((size_t)n_layer * (size_t)n_exp, 0.0f);
        prev1.assign((size_t)n_layer * (size_t)n_exp, 0.0f);
        has2.assign((size_t)n_layer, 0);
        has1.assign((size_t)n_layer, 0);
    }

    // Launch every window's mean kernel for one layer-chunk, then async D2H
    // all window aggregates.  The last window writes prob_state directly so
    // canonical continuation observes the exact same state as before.
    void prepare(GpuHandle * gpu, int layer, const float * b_probs, int m,
                 int pool_step, float * prob_state) {
        (void)layer;
        const int n_win = (m + pool_step - 1) / pool_step;
        for (int w = 0; w < n_win; ++w) {
            const int off = w * pool_step;
            const int cnt = std::min(pool_step, m - off);
            float * dst = (w + 1 == n_win) ? prob_state
                                           : (dev + (size_t)w * (size_t)n_exp);
            if (!gpu_prefill_prob_mean_update_f32(
                    gpu, b_probs + (size_t)off * (size_t)n_exp, dst, cnt,
                    n_exp, 0))
                throw std::runtime_error("prefill batch prob state update failed");
        }
        const size_t bytes = (size_t)n_exp * sizeof(float);
        if (n_win > 1) {
            ev_a = gpu_d2h_async(gpu, h, dev, (size_t)(n_win - 1) * bytes,
                                 gpu_compute_stream(gpu));
            if (!ev_a)
                throw std::runtime_error("prefill batch prob aggregate D2H failed");
        }
        ev_b = gpu_d2h_async(gpu, h + (size_t)(n_win - 1) * (size_t)n_exp,
                             prob_state, bytes, gpu_compute_stream(gpu));
        if (!ev_b)
            throw std::runtime_error("prefill batch prob aggregate D2H failed");
        pending = true;
        synced = false;
    }

    void ensure_ready(GpuHandle * gpu) {
        if (!pending || synced) return;
        // Both D2Hs are FIFO-ordered on the compute stream; waiting the second
        // event proves the first and all window mean kernels completed.
        if (!gpu_event_sync(gpu, ev_b))
            throw std::runtime_error("prefill batch prob aggregate wait failed");
        gpu_event_release(gpu, ev_b);
        if (ev_a) gpu_event_release(gpu, ev_a);
        ev_a = ev_b = 0;
        synced = true;
    }

    // Return the host aggregate for window index w of the current chunk:
    // w>=2 uses this chunk's window (w-2) mean; w==0/1 use the previous
    // chunk's trailing aggregates (matching the canonical ring harvest).
    const float * agg_for(GpuHandle * gpu, int layer, int w) {
        if (w == 0)
            return has2[(size_t)layer]
                       ? prev2.data() + (size_t)layer * (size_t)n_exp : nullptr;
        if (w == 1)
            return has1[(size_t)layer]
                       ? prev1.data() + (size_t)layer * (size_t)n_exp : nullptr;
        ensure_ready(gpu);
        return h + (size_t)(w - 2) * (size_t)n_exp;
    }

    void finish_layer(GpuHandle * gpu, int layer, int n_win) {
        ensure_ready(gpu);
        const size_t bytes = (size_t)n_exp * sizeof(float);
        float * p2 = prev2.data() + (size_t)layer * (size_t)n_exp;
        float * p1 = prev1.data() + (size_t)layer * (size_t)n_exp;
        if (n_win >= 2) {
            std::memcpy(p2, h + (size_t)(n_win - 2) * (size_t)n_exp, bytes);
            std::memcpy(p1, h + (size_t)(n_win - 1) * (size_t)n_exp, bytes);
            has2[(size_t)layer] = 1;
            has1[(size_t)layer] = 1;
        } else {
            if (has1[(size_t)layer]) {
                std::memcpy(p2, p1, bytes);
                has2[(size_t)layer] = 1;
            }
            std::memcpy(p1, h, bytes);
            has1[(size_t)layer] = 1;
        }
        pending = false;
        synced = false;
    }

    // Flush the trailing pending aggregate that the canonical D2H ring would
    // have harvested on the first post-prefill step (no-op when absent).
    const float * trailing_for(int layer) const {
        return has2[(size_t)layer]
                   ? prev2.data() + (size_t)layer * (size_t)n_exp : nullptr;
    }

    // Seed prev2/prev1 from a restored prefix checkpoint (same-chunk-grid
    // continuation matches the uninterrupted prefill exactly).
    void seed_from_prefix(bool host_path, bool &pending,
                          const PrefixRestoreSeed &seed, int n_layer, int n_exp_) {
        if (!host_path) return;
        if (!pending) return;
        if (seed.valid && seed.n_layer == n_layer && seed.n_exp == n_exp_ &&
            seed.prev2.size() == prev2.size() &&
            seed.prev1.size() == prev1.size() &&
            seed.has2.size() == has2.size() &&
            seed.has1.size() == has1.size()) {
            prev2 = seed.prev2;
            prev1 = seed.prev1;
            has2 = seed.has2;
            has1 = seed.has1;
        }
        pending = false;
    }

};


// Batches consecutive pool_topk windows that share the same slot_map device
// snapshot into a single gpu_moe_pool_topk_f32 launch (each token row still
// runs the identical wave kernel, so results are bit-exact).  Caller must
// flush() before any consumer of topk ids/weights (MoE merge launch) and
// before a slot-map change is committed; the eviction hook flushes first so
// its pending MoE prefix still sees topk outputs written on the same stream.
struct PoolTopKBatcher {
    GpuHandle * gpu = nullptr;
    const float * probs = nullptr;
    int32_t * ids = nullptr;
    float * wts = nullptr;
    const int32_t * map_dev = nullptr;
    int n_exp = 0, topk = 0, start = 0, count = 0;
    static constexpr float kRenormFloor = 6.103515625e-5f;

    void init(GpuHandle * g, const float * p, int32_t * i, float * w,
              int ne, int tk) {
        gpu = g; probs = p; ids = i; wts = w; n_exp = ne; topk = tk;
        map_dev = nullptr; start = count = 0;
    }
    void launch_range(int off, int cnt, const int32_t * mp) {
        if (!gpu_moe_pool_topk_f32(
                gpu, probs + static_cast<size_t>(off) * n_exp, mp,
                ids + static_cast<size_t>(off) * topk,
                wts + static_cast<size_t>(off) * topk,
                cnt, n_exp, topk, kRenormFloor, true))
            throw std::runtime_error("prefill batch pool topk failed");
    }
    void add(int off, int cnt, const int32_t * mp, bool batch) {
        if (!batch) { launch_range(off, cnt, mp); return; }
        if (count && mp != map_dev) flush();
        if (!count) { map_dev = mp; start = off; }
        count += cnt;
    }
    void flush() {
        if (!count) return;
        launch_range(start, count, map_dev);
        count = 0;
        map_dev = nullptr;
    }
};

// Optimistic Ready promotion with a conservative rollback switch: set
// SI_PREFILL_OPT_PROMOTE=0 to restore the blocking waitModeAPrefetch path.
inline void modea_promote_loading(ExpertCache * cache, int layer) {
    static const bool optimistic = [] {
        const char * e = std::getenv("SI_PREFILL_OPT_PROMOTE");
        return !(e && e[0] == '0');
    }();
    if (optimistic) cache->promoteModeALoadingAsync(layer);
    else cache->waitModeAPrefetch(layer);
}

}  // namespace pfutil
}  // namespace si
