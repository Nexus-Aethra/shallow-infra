#pragma once
// Run-merge bookkeeping for batched prefill.  Each fixed pool_step sub-window
// still runs stepModeAPool / pool_topk with the exact canonical Mode A
// trajectory; MoE launches are deferred and coalesced.  The ExpertCache
// pre-eviction hook flushes the pending prefix before the replacement H2D
// fence, so no slot holding an expert used by pending tokens is overwritten.
// The flush needs no host-side assignment harvest: the pending MoE launch is
// stream-ordered after the pool_topk kernels that produced its tok_e.
#include "prefill/qwen4_prefill_prof.hpp"
#include "prefill/qwen4_prefill_util.hpp"

namespace si {
namespace pfutil {

struct MoeRunMergeState {
    int n_exp = 0;
    int topk = 0;
    int max_tokens = 0;
    bool pending = false;
    int pend_start = 0;
    int pend_end = 0;
    uint64_t windows = 0;
    uint64_t launches = 0;
    uint64_t splits = 0;

    void init(GpuHandle * gpu, int n_exp_, int topk_, int max_tokens_) {
        (void)gpu;
        n_exp = n_exp_;
        topk = topk_;
        max_tokens = max_tokens_;
    }

    void reset_layer() {
        pending = false;
        pend_start = pend_end = 0;
    }

    void begin_window(int off, int cnt) {
        if (!pending) {
            pending = true;
            pend_start = off;
        }
        pend_end = off + cnt;
        ++windows;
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

// Pre-eviction flush of the pending merged window prefix.  Runs on the host
// inside stepModeAPool before the eviction commits; the MoE launch is enqueued
// on the compute stream ahead of the eviction computeMarker, so the existing
// eventWaitCopy fence orders the replacement expert H2D behind it.
inline void moe_runmerge_evict_hook(PrefillProf & prof, GpuHandle * gpu,
                                    ExpertCache * cache, int layer,
                                    MoeRunMergeState & st, const float * b_cur,
                                    float * b_routed, const int32_t * tok_e,
                                    const float * tok_w, int hidden, int topk) {
    if (!st.pending) return;
    { PrefillProf::AdjustScope adj(prof, 8, 7);
      moe_runmerge_launch(gpu, cache, layer, b_cur, b_routed, tok_e, tok_w,
                          hidden, topk, st.pend_start,
                          st.pend_end - st.pend_start); }
    ++st.splits;
    ++st.launches;
    st.clear_pending();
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
