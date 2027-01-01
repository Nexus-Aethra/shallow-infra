// Qwen4 graph state helpers: scratch-generation invalidation and replay-time
// host counter accounting shared by the decode and verify graph integrations.
#include "runtime/qwen4_graph_internal.hpp"

#include "gpu/gpu.hpp"

namespace si {

bool qgraph_sync_scratch_generation(Qwen4Engine::Impl & e, Qwen4GraphState & st) {
    const uint64_t gen = gpu_moe_scratch_generation(e.gpu);
    if (gen == st.scratch_gen) return false;
    if (e.gpu) {
        (void)gpu_compute_sync(e.gpu);
        (void)gpu_copy_sync(e.gpu);
    }
    qgraph_clear_plan_graphs(st.decode_plan);
    qgraph_clear_plan_graphs(st.verify_plan);
    st.decode_last_graph = false;
    st.scratch_gen = gen;
    return true;
}

void qgraph_restore_counters(Qwen4Engine::Impl & e, const GpuChainCounters & snap) {
    if (e.chain) e.chain->counters() = snap;
}

static GpuChainCounters qgraph_counter_diff(const GpuChainCounters & before,
                                            const GpuChainCounters & after) {
    GpuChainCounters d;
    d.w1_matvec = after.w1_matvec - before.w1_matvec;
    d.w2_indexer_chunks = after.w2_indexer_chunks - before.w2_indexer_chunks;
    d.w2_qk_preprocess = after.w2_qk_preprocess - before.w2_qk_preprocess;
    d.w2_kv_append = after.w2_kv_append - before.w2_kv_append;
    d.w2_attention = after.w2_attention - before.w2_attention;
    d.w3_gdn_steps = after.w3_gdn_steps - before.w3_gdn_steps;
    d.w3_vec_ops = after.w3_vec_ops - before.w3_vec_ops;
    d.w4_expert_plans = after.w4_expert_plans - before.w4_expert_plans;
    d.w4_expert_launches = after.w4_expert_launches - before.w4_expert_launches;
    d.predictor_submits = after.predictor_submits - before.predictor_submits;
    d.host_staging_bytes = after.host_staging_bytes - before.host_staging_bytes;
    d.host_boundaries = after.host_boundaries - before.host_boundaries;
    return d;
}

static void qgraph_counter_add(GpuChainCounters & c, const GpuChainCounters & d) {
    c.w1_matvec += d.w1_matvec;
    c.w2_indexer_chunks += d.w2_indexer_chunks;
    c.w2_qk_preprocess += d.w2_qk_preprocess;
    c.w2_kv_append += d.w2_kv_append;
    c.w2_attention += d.w2_attention;
    c.w3_gdn_steps += d.w3_gdn_steps;
    c.w3_vec_ops += d.w3_vec_ops;
    c.w4_expert_plans += d.w4_expert_plans;
    c.w4_expert_launches += d.w4_expert_launches;
    c.predictor_submits += d.predictor_submits;
    c.host_staging_bytes += d.host_staging_bytes;
    c.host_boundaries += d.host_boundaries;
}

GpuChainCounters qgraph_take_counter_delta(Qwen4Engine::Impl & e,
                                           const GpuChainCounters & before) {
    GpuChainCounters delta;
    if (!e.chain) return delta;
    delta = qgraph_counter_diff(before, e.chain->counters());
    e.chain->counters() = before;
    return delta;
}

void qgraph_apply_counter_delta(Qwen4Engine::Impl & e, const GraphPlanBufs & P,
                                uint64_t key) {
    if (!e.chain) return;
    auto it = P.counter_deltas.find(key);
    if (it != P.counter_deltas.end()) qgraph_counter_add(e.chain->counters(), it->second);
}

}  // namespace si
