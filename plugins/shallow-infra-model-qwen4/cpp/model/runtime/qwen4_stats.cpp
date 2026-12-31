#include "core/qwen4_impl.hpp"

#include <cstdlib>

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    void Qwen4Engine::Impl::dump_i32(const std::string & name, int il, const int * data, size_t n) {
        if (!dump_enabled) return;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/pos%d_%s_%d.bin", dump_dir.c_str(), pos, name.c_str(), il);
        FILE * f = std::fopen(path, "wb");
        if (!f) return;
        std::fwrite(data, sizeof(int), n, f);
        std::fclose(f);
    }

    void Qwen4Engine::Impl::dump(const std::string & name, int il, const float * data, size_t n) {
        if (!dump_enabled) return;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/pos%d_%s_%d.bin", dump_dir.c_str(), pos, name.c_str(), il);
        FILE * f = std::fopen(path, "wb");
        if (!f) return;
        std::fwrite(data, sizeof(float), n, f);
        std::fclose(f);
    }

    std::string Qwen4Engine::Impl::gpu_chain_stats_json() const {
        if (!chain)
            return "{\"path\":\"legacy-reference\",\"modular_chain\":false}";
        const auto & c = chain->counters();
        const auto & pc = chain->pipe().counters();
        const bool dev_act = device_activation_enabled();
        const uint64_t compute_ops = c.w1_matvec + c.w2_indexer_chunks +
            c.w2_qk_preprocess + c.w2_kv_append + c.w2_attention +
            c.w3_gdn_steps + c.w3_vec_ops + c.w4_expert_launches;

        uint64_t reasons[GPU_SYNC_REASON_COUNT] = {};
        if (gpu) gpu_sync_reason_snapshot(gpu, reasons, GPU_SYNC_REASON_COUNT);
        char reason_buf[256];
        int rlen = 0;
        for (int i = 0; i < GPU_SYNC_REASON_COUNT; ++i) {
            rlen += std::snprintf(reason_buf + rlen, sizeof(reason_buf) - rlen,
                                  "%s%llu", i == 0 ? "" : ",",
                                  (unsigned long long)reasons[i]);
        }

        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "{\"path\":\"w5-modular-gpu-chain\",\"modular_chain\":true,"
            "\"compute_ops\":%llu,\"w1_matvec\":%llu,"
            "\"w2_indexer_chunks\":%llu,\"w2_qk_preprocess\":%llu,"
            "\"w2_kv_append\":%llu,\"w2_attention\":%llu,"
            "\"w3_gdn_steps\":%llu,\"w3_vec_ops\":%llu,"
            "\"w4_expert_plans\":%llu,\"w4_expert_launches\":%llu,"
            "\"predictor_submits\":%llu,\"host_staging_bytes\":%llu,\"host_boundaries\":%llu,"
            "\"cpu_matvec_calls\":%llu,\"gpu_matvec_calls\":%llu,"
            "\"gpu_matvec_counter\":\"w1_chain_matvec\","
            "\"sync_pipeline\":{"
            "\"enabled\":%s,\"device_activation\":%s,\"tokens\":%llu,\"generation\":%llu,"
            "\"compute_waits\":%llu,\"copy_waits\":%llu,\"wait_fallbacks\":%llu,"
            "\"boundary_syncs\":%llu,"
            "\"event_pool_created\":%llu,\"event_pool_reused\":%llu,\"event_pool_free\":%llu,"
            "\"host_sync_reasons\":[%s]}}",
            (unsigned long long)compute_ops,
            (unsigned long long)c.w1_matvec,
            (unsigned long long)c.w2_indexer_chunks,
            (unsigned long long)c.w2_qk_preprocess,
            (unsigned long long)c.w2_kv_append,
            (unsigned long long)c.w2_attention,
            (unsigned long long)c.w3_gdn_steps,
            (unsigned long long)c.w3_vec_ops,
            (unsigned long long)c.w4_expert_plans,
            (unsigned long long)c.w4_expert_launches,
            (unsigned long long)c.predictor_submits,
            (unsigned long long)c.host_staging_bytes,
            (unsigned long long)c.host_boundaries,
            (unsigned long long)cpu_calls_total,
            (unsigned long long)c.w1_matvec,
            pc.enabled ? "true" : "false",
            dev_act ? "true" : "false",
            (unsigned long long)pc.tokens,
            (unsigned long long)pc.generation,
            (unsigned long long)pc.compute_waits,
            (unsigned long long)pc.copy_waits,
            (unsigned long long)pc.wait_fallbacks,
            (unsigned long long)pc.boundary_syncs,
            (unsigned long long)(gpu ? gpu_event_pool_created(gpu) : 0),
            (unsigned long long)(gpu ? gpu_event_pool_reused(gpu) : 0),
            (unsigned long long)(gpu ? gpu_event_pool_free(gpu) : 0),
            reason_buf);
        std::string out(buf);
        if (!out.empty() && out.back() == '}') {
            char extra[256];
            std::snprintf(extra, sizeof(extra),
                          ",\"prefill_total_ms\":%.3f,\"prefill_batch_tokens\":%llu,"
                          "\"prefill_batch_chunks\":%llu}",
                          prefill_total_ms,
                          (unsigned long long)prefill_batch_tokens,
                          (unsigned long long)prefill_batch_chunks);
            out.pop_back();
            out += extra;
        }
        return out;
    }

    std::string Qwen4Engine::Impl::expert_stats_json() const {
        if (runtime_ && runtime_->experts()) {
            const ExpertCache & cache = *runtime_->experts();
            const ExpertCache::GlobalStats es = cache.globalStats();
            PredictorBridge::Stats ps{};
            if (runtime_->predictor()) ps = runtime_->predictor()->stats();
            const size_t total_slots =
                cache.layerIds().size() * static_cast<size_t>(cache.config().slots_per_layer);
            const uint64_t demand_total = es.demand_hits + es.demand_loads;
            const double demand_hit_rate = demand_total
                ? double(es.demand_hits) / double(demand_total) : 0.0;
            // Strict lifecycle yield: share of actual prefetch H2D loads that
            // were later consumed by demand (prefetch_hits <= prefetch_loads).
            const double prefetch_hit_rate = es.prefetch_loads
                ? double(es.prefetch_hits) / double(es.prefetch_loads) : 0.0;
            // Planning-funnel residency coverage: among predicted non-current
            // candidates (already resident / prefetch-loaded / dropped), the
            // share already resident at plan time (the former ambiguous metric
            // that was reported as prefetch_hits=3874 with prefetch_loads=0).
            const uint64_t planning_total =
                es.prediction_hits + es.prefetch_loads + es.prefetch_dropped;
            const double prediction_resident_rate = planning_total
                ? double(es.prediction_hits) / double(planning_total) : 0.0;
            char buf[6144];
            std::snprintf(buf, sizeof(buf),
                "{\"enabled\":true,\"backend\":\"w4-expert-cache\","
                "\"predictor\":\"runtime-bridge-topk-argmax+actual-feedback\","
                "\"async_prefetch\":true,\"slots_per_layer\":%d,\"total_slots\":%zu,"
                "\"gpu_bytes_used\":%llu,\"gpu_calls_total\":%llu,\"cpu_calls_total\":%llu,"
                "\"prefetch_k\":%d,\"predictor_submits\":%llu,"
                "\"prefetch_semantics\":\"strict-lifecycle-v2: prefetch_hits=demand hits on prefetch-loaded slots and is <= prefetch_loads; prediction_hits=predicted experts already resident at plan time; prefetch_loads=actual prefetch H2D submissions\","
                "\"cumulative\":{\"demand_hits\":%llu,\"demand_loads\":%llu,"
                "\"demand_hit_rate\":%.4f,\"prefetch_hits\":%llu,\"prefetch_loads\":%llu,"
                "\"prefetch_hit_rate\":%.4f,\"prediction_hits\":%llu,"
                "\"prediction_resident_rate\":%.4f,\"prefetch_dropped\":%llu,"
                "\"evictions\":%llu,\"evicted_next_predicted\":%llu,\"h2d_bytes\":%llu,"
                "\"slot_map_uploads\":%llu,\"assignment_uploads\":%llu,"
                "\"device_bytes\":%llu},"
                "\"predictor\":{\"submitted\":%llu,\"consumed\":%llu,\"published\":%llu,"
                "\"compared\":%llu,\"hits\":%llu,\"dropped\":%llu,"
                "\"thread_running\":%s}}",
                cache.config().slots_per_layer, total_slots,
                (unsigned long long)(gpu ? gpu_bytes_used(gpu) : 0),
                (unsigned long long)gpu_calls_total,
                (unsigned long long)cpu_calls_total,
                runtime_->predictor() ? runtime_->predictor()->config().predict_k : 0,
                (unsigned long long)ps.submitted,
                (unsigned long long)es.demand_hits,
                (unsigned long long)es.demand_loads, demand_hit_rate,
                (unsigned long long)es.prefetch_hits,
                (unsigned long long)es.prefetch_loads, prefetch_hit_rate,
                (unsigned long long)es.prediction_hits, prediction_resident_rate,
                (unsigned long long)es.prefetch_dropped,
                (unsigned long long)es.evictions,
                (unsigned long long)es.evicted_next,
                (unsigned long long)es.h2d_bytes,
                (unsigned long long)es.slot_map_uploads,
                (unsigned long long)es.assignment_uploads,
                (unsigned long long)es.device_bytes,
                (unsigned long long)ps.submitted,
                (unsigned long long)ps.consumed,
                (unsigned long long)ps.published,
                (unsigned long long)ps.compared,
                (unsigned long long)ps.hits,
                (unsigned long long)ps.dropped,
                ps.thread_running ? "true" : "false");
            return std::string(buf);
        }
        if (!expert_mgr) return "{\"enabled\":false,\"backend\":\"legacy-reference\"}";
        const ParamManagerState s = expert_mgr->state();
        const ExpertStepReport & lr = expert_mgr->last_report();
        const uint64_t demand_total = cum_demand_hits + cum_demand_loads;
        const uint64_t prefetch_total = cum_prefetch_hits + cum_prefetch_loads;
        const double demand_hit_rate = demand_total ? double(cum_demand_hits) / double(demand_total) : 0.0;
        const double prefetch_hit_rate = prefetch_total ? double(cum_prefetch_hits) / double(prefetch_total) : 0.0;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "{\"enabled\":true,\"predictor\":\"%s\",\"async_prefetch\":%s,"
            "\"slots_per_layer\":%d,\"total_slots\":%zu,\"free\":%zu,\"loading\":%zu,"
            "\"ready\":%zu,\"in_use\":%zu,\"resident_experts\":%zu,"
            "\"inflight_uploads\":%zu,\"inflight_bytes\":%llu,\"completed_uploads\":%llu,"
            "\"gpu_bytes_used\":%llu,\"gpu_calls_total\":%llu,\"cpu_calls_total\":%llu,"
            "\"prefetch_k\":%d,\"steps\":%llu,"
            "\"cumulative\":{\"overlap\":%llu,\"demand_hits\":%llu,\"demand_loads\":%llu,"
            "\"demand_hit_rate\":%.4f,\"prefetch_hits\":%llu,\"prefetch_loads\":%llu,"
            "\"prefetch_hit_rate\":%.4f,\"prefetch_dropped\":%llu,\"evictions\":%llu,"
            "\"evicted_next_predicted\":%llu,\"inflight_demand_waits\":%llu},"
            "\"last_step\":{\"step_id\":%llu,\"overlap\":%zu,\"demand_hits\":%zu,"
            "\"demand_loads\":%zu,\"prefetch_hits\":%zu,\"prefetch_loads\":%zu,"
            "\"prefetch_dropped\":%zu,\"evictions\":%zu,\"evicted_next\":%zu,"
            "\"working_set_guard\":%s}}",
            predictor_source_.c_str(),
            async_prefetch ? "true" : "false",
            s.slots_per_layer, s.total_slots, s.free_slots, s.loading_slots, s.ready_slots,
            s.in_use_slots, s.resident_experts, s.inflight_prefetch_uploads,
            (unsigned long long)s.inflight_prefetch_bytes,
            (unsigned long long)s.completed_uploads_total,
            (unsigned long long)(gpu ? gpu_bytes_used(gpu) : 0),
            (unsigned long long)gpu_calls_total, (unsigned long long)cpu_calls_total,
            predictor ? predictor->pred_k : 0,
            (unsigned long long)expert_tokens_seen,
            (unsigned long long)cum_overlap, (unsigned long long)cum_demand_hits,
            (unsigned long long)cum_demand_loads, demand_hit_rate,
            (unsigned long long)cum_prefetch_hits, (unsigned long long)cum_prefetch_loads,
            prefetch_hit_rate, (unsigned long long)cum_prefetch_dropped,
            (unsigned long long)cum_evictions, (unsigned long long)cum_evicted_next,
            (unsigned long long)cum_inflight_waits,
            (unsigned long long)lr.step_id, lr.overlap_current_next_total,
            lr.demand_hits_total, lr.demand_loads_total, lr.prefetch_hits_total,
            lr.prefetch_loads_total, lr.prefetch_dropped_total, lr.evictions_total,
            lr.evicted_next_predicted_total,
            lr.working_set_guard_passed ? "true" : "false");
        return std::string(buf);
    }

    std::string Qwen4Engine::Impl::qsa_stats_json() const {
        uint64_t queries = 0, cells = 0, pools = 0;
        uint64_t pools_available = 0, dense_queries = 0, sparse_queries = 0;
        for (const auto & q : qsa_states) {
            queries += q.idx_queries;
            cells += q.idx_selected_cells_total;
            pools += q.idx_pools_total;
            pools_available += q.idx_pools_available_total;
            dense_queries += q.idx_dense_fast_queries;
            sparse_queries += q.idx_sparse_select_queries;
        }
        const int eff_topk = qsa_topk_override > 0 ? qsa_topk_override : cfg.indexer_top_k;
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "{\"indexer_layers\":%zu,\"queries\":%llu,\"pools_scored\":%llu,"
            "\"pools_available\":%llu,\"cells_selected\":%llu,"
            "\"dense_fast_queries\":%llu,\"sparse_select_queries\":%llu,"
            "\"avg_cells_per_query\":%.2f,\"top_k_cells\":%d,"
            "\"top_k_override\":%d,\"indexer_mode\":\"gpu-projected-with-dense-fast-path\"}",
            qsa_states.size(), (unsigned long long)queries, (unsigned long long)pools,
            (unsigned long long)pools_available, (unsigned long long)cells,
            (unsigned long long)dense_queries, (unsigned long long)sparse_queries,
            queries ? double(cells) / double(queries) : 0.0,
            eff_topk, qsa_topk_override);
        return std::string(buf);
    }

} // namespace si
