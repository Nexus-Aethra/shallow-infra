// Internal shared definitions for the Qwen4 decode/verify graph planners.
#pragma once

#include "runtime/qwen4_graph.hpp"
#include "gpu/gpu_graph.hpp"
#include "gpu/gpu_runner.hpp"
#include "expert/expert_cache.hpp"
#include "session/page_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace si {

// Page-locked host staging buffer (falls back to pageable if registration
// fails; correctness is unchanged, only DMA staging character differs).
struct GraphPinned {
    void * raw = nullptr;
    size_t cap = 0;
    bool owned = false;

    GraphPinned() = default;
    GraphPinned(const GraphPinned &) = delete;
    GraphPinned & operator=(const GraphPinned &) = delete;
    ~GraphPinned() { reset(); }

    bool ensure(size_t need);
    void reset();
    void * ptr() const { return raw; }
};

// Fixed per-plan device buffers shared by every captured graph variant of one
// phase (decode or verify).  Captured kernels bind these addresses; per-token
// dynamic contents are refreshed before replay via one compute-stream H2D.
struct GraphPlanBufs {
    int n_layer = 0;
    int n_exp = 0;
    int topk = 0;

    int32_t * map_dev = nullptr;      // [n_layer][n_exp]
    size_t map_bytes = 0;
    int32_t * tok_exp_dev = nullptr;  // [n_layer][topk]
    size_t tok_exp_bytes = 0;
    float * tok_w_dev = nullptr;      // [n_layer][topk]
    size_t tok_w_bytes = 0;
    float * probs_dev = nullptr;      // [n_layer][n_exp]
    size_t probs_bytes = 0;
    int32_t * bt_dev = nullptr;       // concatenated per-layer block tables
    size_t bt_bytes = 0;
    std::vector<int> bt_off;
    std::vector<int> bt_len;
    int bt_max_len = 0;

    GraphPinned map_stage;
    GraphPinned bt_stage;
    std::vector<int32_t> map_prev;
    std::vector<int32_t> bt_prev;
    std::vector<W4SplitKvView> kv_views;

    GpuGraphCache cache;
    // Counter increments performed by each captured body, applied once per
    // replay (capture itself restores the counters and never counts).
    std::unordered_map<uint64_t, GpuChainCounters> counter_deltas;
};

inline void qgraph_clear_plan_cache(GraphPlanBufs & P) {
    P.cache.clear();
    P.counter_deltas.clear();
}

struct Qwen4GraphState {
    GraphPlanBufs decode_plan;
    GraphPlanBufs verify_plan;
    GraphPinned decode_up;   // res + ple host staging (H2D source)
    GraphPinned decode_dl;   // logits + res + stats/err + probs (D2H target)
    std::vector<float> decode_res_host;
    std::vector<float> decode_ple_host;
    std::vector<float> decode_probs_host;
    bool decode_last_graph = false;
    // Grouped-MoE scratch generation captured graphs were built against.
    uint64_t scratch_gen = 0;
};

struct Qwen4GraphBodyCtx {
    GraphPlanBufs * bufs = nullptr;
    std::vector<const int32_t *> bt_ptrs;
    std::vector<W4SplitKvView> kv_views;
};

struct Qwen4GraphAttnPlan {
    int kind = 0;        // 0 legacy, 1 fast
    int variant = 0;     // legacy: kv_elem_bytes (2/4); fast: 0 split, 1 group
    int num_splits = 1;
    int gh = 0;
    bool dense_arg = false;
};

Qwen4GraphState * qgraph_state(Qwen4Engine::Impl & e, bool create);
uint64_t qgraph_mix(uint64_t h, uint64_t v);

// Allocate/resize fixed plan buffers and snapshot KV pool views.  Must be
// called before capture; destroys cached graphs only when geometry changes.
bool qgraph_prepare_plan(Qwen4Engine::Impl & e, GraphPlanBufs & P);

// Computes the attention kernel family/parameters selected for one QSA layer
// so the graph key matches the exact captured kernel variant.  Returns false
// when the selected path is not annotated/supported by the graph layer.
bool qgraph_plan_attention(Qwen4Engine::Impl & e,
                           const Qwen4Engine::Impl::LayerW & L,
                           PageManager * pm, const W4SplitKvView & view,
                           int pos0, int M, bool dense_arg,
                           Qwen4GraphAttnPlan * out);

// Refresh fixed slot-map / block-table device buffers from host state.
// Only changed contents are uploaded (compute stream, before graph launch).
bool qgraph_sync_slot_maps(Qwen4Engine::Impl & e, GraphPlanBufs & P,
                           ExpertCache * cache);
bool qgraph_sync_block_tables(Qwen4Engine::Impl & e, GraphPlanBufs & P);

// Pre-warm lazy MoE scratch allocations for a verify batch of m rows so the
// subsequent capture body performs no allocation or host sync.
bool qgraph_prewarm_verify(Qwen4Engine::Impl & e, GraphPlanBufs & P,
                           MtpVerifyScratch & s, int m);

// Drop all cached graphs for a plan and reset upload compare state.
void qgraph_clear_plan_graphs(GraphPlanBufs & P);
void qgraph_release_plan(Qwen4Engine::Impl & e, GraphPlanBufs & P);

// Invalidate all cached decode/verify graphs when the handle-owned MoE
// scratch buffers were reallocated since the graphs were captured.
bool qgraph_sync_scratch_generation(Qwen4Engine::Impl & e, Qwen4GraphState & st);

// Capture-body counter accounting: snapshot before the body, then on success
// take its increments as a per-replay delta and restore the counters; on
// failure simply restore.
void qgraph_restore_counters(Qwen4Engine::Impl & e, const GpuChainCounters & snap);
GpuChainCounters qgraph_take_counter_delta(Qwen4Engine::Impl & e,
                                           const GpuChainCounters & before);
void qgraph_apply_counter_delta(Qwen4Engine::Impl & e, const GraphPlanBufs & P,
                                uint64_t key);

// Thread-local capture-body context (set only while a capture body runs).
extern thread_local Qwen4GraphBodyCtx * qwen4_graph_tl_ctx;

}  // namespace si
