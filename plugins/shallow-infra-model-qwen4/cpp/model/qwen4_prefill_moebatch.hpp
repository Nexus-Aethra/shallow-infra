#pragma once
// Run-merge bookkeeping for batched prefill.  Each fixed pool_step sub-window
// still runs stepModeAPool / pool_topk with the exact canonical Mode A
// trajectory; MoE launches are deferred and coalesced while no slot holding
// an expert used by pending token assignments is evicted.  The ExpertCache
// pre-eviction hook flushes pending work before the replacement H2D fence.
#include "qwen4_prefill_util.hpp"

namespace si {
namespace pfutil {

struct MoeRunMergeState {
    int n_exp = 0;
    int topk = 0;
    int max_tokens = 0;
    int32_t * host_tok = nullptr;
    PinnedHostBuf tok_pin;
    std::vector<uint8_t> used;
    bool pending = false;
    int pend_start = 0;
    int pend_end = 0;
    uint64_t windows = 0;
    uint64_t launches = 0;
    uint64_t splits = 0;

    void init(GpuHandle * gpu, int n_exp_, int topk_, int max_tokens_) {
        n_exp = n_exp_;
        topk = topk_;
        max_tokens = max_tokens_;
        used.assign((size_t)n_exp, 0);
        const size_t raw = (size_t)max_tokens * (size_t)topk * sizeof(int32_t);
        tok_pin.gpu = gpu;
        tok_pin.bytes = ((raw + 4095u) & ~size_t(4095u));
        if (tok_pin.bytes == 0) tok_pin.bytes = 4096;
        if (posix_memalign(&tok_pin.p, 4096, tok_pin.bytes) != 0)
            throw std::runtime_error("prefill batch moe merge pin alloc failed");
        std::memset(tok_pin.p, 0, tok_pin.bytes);
        tok_pin.reg = (gpu_host_register(tok_pin.p, tok_pin.bytes) == 0);
        host_tok = static_cast<int32_t *>(tok_pin.p);
    }

    void reset_layer() {
        std::fill(used.begin(), used.end(), uint8_t(0));
        pending = false;
        pend_start = pend_end = 0;
    }

    void begin_window(int off, int cnt) {
        if (!pending) {
            pending = true;
            pend_start = off;
            std::fill(used.begin(), used.end(), uint8_t(0));
        }
        pend_end = off + cnt;
        ++windows;
    }

    // Called after the boundary compute sync completed the window's tok_e D2H.
    void harvest_window(int off, int cnt) {
        const int32_t * src = host_tok + (size_t)off * (size_t)topk;
        const size_t n = (size_t)cnt * (size_t)topk;
        for (size_t i = 0; i < n; ++i) {
            const int e = src[i];
            if (e >= 0 && e < n_exp) used[(size_t)e] = 1;
        }
    }

    bool pending_uses(int expert) const {
        return pending && expert >= 0 && expert < n_exp &&
               used[(size_t)expert] != 0;
    }

    void clear_pending() {
        pending = false;
        pend_start = pend_end = 0;
    }
};

inline void moe_runmerge_launch(GpuHandle * gpu, ExpertCache * cache, int layer,
                                const float * b_cur, float * b_routed,
                                const int32_t * tok_e, const float * tok_w,
                                int hidden, int topk, int off, int count) {
    if (count <= 0) return;
    GpuMoeGroupedArgs args;
    cache->buildMoeArgs(layer, count, b_cur + (size_t)off * hidden,
                        b_routed + (size_t)off * hidden, args);
    args.token_experts = tok_e + (size_t)off * topk;
    args.token_weights = tok_w + (size_t)off * topk;
    if (!gpu_moe_grouped(gpu, args))
        throw std::runtime_error("prefill batch moe_grouped failed");
}

struct ModeAPreEvictHookGuard {
    ExpertCache * cache = nullptr;
    explicit ModeAPreEvictHookGuard(ExpertCache * c) : cache(c) {}
    ~ModeAPreEvictHookGuard() {
        if (cache) cache->setModeAPreEvictHook(ExpertCache::ModeAPreEvictHook());
    }
};

}  // namespace pfutil
}  // namespace si
