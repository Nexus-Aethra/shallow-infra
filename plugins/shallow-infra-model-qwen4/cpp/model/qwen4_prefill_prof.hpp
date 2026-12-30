#pragma once
// Optional chunk-stage GPU profiler for batched prefill (SI_PREFILL_PROFILE=N
// profiles N chunks starting at chunk index SI_PREFILL_PROFILE_START, default
// 1).  Default off: every marker is skipped and no events are created/recorded.
// The first kTopCats categories are the original top-level stage breakdown;
// the remaining subcategories break down the outer "attn" stage without
// double-counting it in the top-level sum.
#include "gpu.hpp"

#include <cstdio>
#include <vector>

namespace si {

class PrefillProf {
public:
    static constexpr int kTopCats = 10;
    static constexpr int kSubCats = 8;
    static constexpr int kCats = kTopCats + kSubCats;
    static constexpr const char * kNames[kCats] = {
        "embed", "ple", "hc_mix", "attn", "hc_comb", "shared",
        "router", "pool_topk", "moe_group", "post",
        "qkv_proj", "idx_proj", "indexer", "qk_kv_attn", "wo",
        "gdn_proj", "gdn_chunk", "gdn_out"};

    static constexpr int kEmbed = 0, kPle = 1, kHcMix = 2, kAttn = 3,
                         kHcComb = 4, kShared = 5, kRouter = 6,
                         kPoolTopk = 7, kMoeGroup = 8, kPost = 9;
    static constexpr int kQkvProj = 10, kIdxProj = 11, kIndexer = 12,
                         kQkKvAttn = 13, kWo = 14, kGdnProj = 15,
                         kGdnChunk = 16, kGdnOut = 17;

    explicit PrefillProf(bool enable) : on(enable) {}
    ~PrefillProf() {
        for (void * e : free_evs_) gpu_timed_event_destroy(e);
    }

    void bind(GpuHandle * g) { gpu_ = g; }

    void * acquire_event() {
        if (!free_evs_.empty()) {
            void * e = free_evs_.back();
            free_evs_.pop_back();
            return e;
        }
        return gpu_timed_event_create();
    }

    struct Scope {
        PrefillProf * p = nullptr;
        int cat = 0;
        void * s = nullptr;
        Scope(PrefillProf & prof, int c) : p(&prof), cat(c) {
            if (p->on && p->active && p->gpu_) {
                s = p->acquire_event();
                if (s && !gpu_timed_event_record(p->gpu_, s)) s = nullptr;
            }
        }
        void end() {
            if (p && s) {
                void * e = p->acquire_event();
                if (e && gpu_timed_event_record(p->gpu_, e))
                    p->pairs[cat].push_back({s, e});
                else if (e) p->free_evs_.push_back(e);
            }
            p = nullptr; s = nullptr;
        }
        ~Scope() { end(); }
        Scope(const Scope &) = delete;
        Scope & operator=(const Scope &) = delete;
    };

    void finish_chunk(bool active, int tokens) {
        if (!active) return;
        if (!gpu_compute_sync(gpu_)) return;
        for (int c = 0; c < kCats; ++c) {
            for (auto & pr : pairs[c]) {
                double ms = 0.0;
                if (gpu_timed_event_elapsed_ms(pr.first, pr.second, &ms))
                    sum_ms[c] += ms;
                free_evs_.push_back(pr.first);
                free_evs_.push_back(pr.second);
            }
            pairs[c].clear();
        }
        ++chunks;
        tokens_sum += tokens;
        active = false;
    }

    void report() const {
        if (!on || chunks <= 0) return;
        double tot = 0.0;
        for (int c = 0; c < kTopCats; ++c) tot += sum_ms[c];
        std::fprintf(stderr,
                     "[prefill-prof] chunks=%d tokens=%lld stage_ms_per_chunk (sum=%.1f):",
                     chunks, (long long)tokens_sum, tot / chunks);
        for (int c = 0; c < kTopCats; ++c)
            std::fprintf(stderr, " %s=%.2f", kNames[c], sum_ms[c] / chunks);
        std::fprintf(stderr, "\n[prefill-prof-attn] attn_sub_ms_per_chunk:");
        for (int c = kTopCats; c < kCats; ++c)
            std::fprintf(stderr, " %s=%.2f", kNames[c], sum_ms[c] / chunks);
        std::fprintf(stderr, "\n");
    }

    bool on = false;
    bool active = false;
    GpuHandle * gpu_ = nullptr;
    std::vector<void *> free_evs_;
    std::vector<std::pair<void *, void *>> pairs[kCats];
    double sum_ms[kCats] = {};
    int chunks = 0;
    long long tokens_sum = 0;
};

}  // namespace si
