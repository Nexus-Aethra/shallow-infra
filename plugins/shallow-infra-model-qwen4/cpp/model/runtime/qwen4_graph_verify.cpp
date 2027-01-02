// Qwen4 unified device-graph layer: MTP verify-batch integration.
//
// Supports the production early-stop small-M verify path: one captured graph
// replays the whole batch (QSA attention/indexer, GDN, HC, PLE, MoE, head and
// device argmax), while host-visible state (embedding/PLE uploads, deferred
// Mode A pool updates, PageManager COW/appends/block tables) runs in the
// prepass/postpass around replay.
#include "runtime/qwen4_graph_internal.hpp"
#include "core/qwen4_tuning.hpp"

#include "gpu/gpu_graph.hpp"
#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_runner.hpp"
#include "gpu/gpu_vec.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace si {

namespace {

bool graph_log_on() {
    static const bool on = [] {
        const char * v = std::getenv("SI_HIP_GRAPH_LOG");
        return v && v[0] == '1';
    }();
    return on;
}

void destroy_cached(GraphPlanBufs & P, uint64_t key) {
    GpuGraphExec * g = P.cache.take(key);
    if (g) gpu_graph_destroy(g);
    P.counter_deltas.erase(key);
}

}  // namespace

bool qwen4_graph_try_verify(
        Qwen4Engine::Impl & e, const MtpVerifyBatchDesc & batch, int pos0,
        std::vector<int> & out_ids, std::vector<float> * out_last_logits,
        std::vector<std::vector<float>> * out_residuals,
        bool update_mode_a_pool, const std::vector<int> * expected_drafts) {
    if (!gpu_graph_enabled()) return false;
    if (!e.gpu || !e.runtime_ || !e.chain || e.dump_enabled) return false;
    if (!e.device_activation_enabled() || e.qsa_dump_on()) return false;
    const int m = static_cast<int>(batch.tokens.size());
    if (m < 2 || m > 4) return false;
    if (batch.cols > 1 || (batch.rows > 0 && batch.rows * batch.cols != m))
        return false;
    if (!batch.positions.empty()) {
        for (int i = 0; i < m; ++i)
            if (batch.positions[static_cast<size_t>(i)] != pos0 + i) return false;
    }
    if (!batch.parents.empty()) {
        for (int i = 0; i < m; ++i)
            if (batch.parents[static_cast<size_t>(i)] != i - 1) return false;
    }
    if (!batch.attn_mask.empty()) return false;
    if (pos0 != e.pos) return false;
    // Only the production early-stop path (expected drafts + device argmax,
    // no logits/residual downloads) is captured.
    if (expected_drafts == nullptr || out_last_logits != nullptr ||
        out_residuals != nullptr)
        return false;
    if (!e.mtp_verify_batch_supported()) return false;
    auto * cache = e.runtime_->experts();
    if (!cache || !cache->modeAEnabled()) return false;
    if (std::getenv("SI_MTP_VERIFY_GENERIC_GEMM") != nullptr) return false;
    if (!e.mtp_verify_scratch || e.mtp_verify_scratch->cap_m < m) return false;
    if (!e.output_weight) return false;
    const Tensor & ow = *e.output_weight;
    if (!gpu_matmul_smallm_batch_supported(static_cast<int>(ow.type),
                                           static_cast<int>(ow.rows()),
                                           static_cast<int>(ow.ne0()), m))
        return false;
    if (e.prefill_staged_active() && e.pos < e.prefill_n_prompt) return false;

    const Qwen4Config & cfg = e.cfg;
    const int nl = cfg.n_layer;
    const int n_exp = cfg.n_experts;
    const int topk = cfg.n_experts_used;
    if (nl <= 0 || n_exp <= 0 || topk <= 0) return false;
    int first_kp = -1;
    int n_qsa = 0;
    int expected_b_first = 0;
    const Qwen4TuningConfig tcfg = qwen4_tuning_get();
    uint64_t key = qgraph_mix(0x5e11f1edULL, static_cast<uint64_t>(2));
    key = qgraph_mix(key, static_cast<uint64_t>(m));
    key = qgraph_mix(key, static_cast<uint64_t>(cfg.indexer_top_k));
    key = qgraph_mix(key, static_cast<uint64_t>(tcfg.verify_share_experts ? 1 : 0));
    key = qgraph_mix(key, static_cast<uint64_t>(tcfg.verify_cell_reuse ? 1 : 0));
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        auto * pm = e.runtime_->pageManagerForLayer(il);
        if (!pm) return false;
        if (static_cast<size_t>(L.qsa_idx) >= e.qsa_dev.size()) return false;
        if (!e.qsa_dev[static_cast<size_t>(L.qsa_idx)].ready) return false;
        const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
        if (kp <= 0) return false;
        if (first_kp < 0) first_kp = kp;
        else if (first_kp != kp) return false;
        const bool indexer_enabled =
            L.qsa.idx_q && L.qsa.idx_k && std::getenv("SI_QSA_DENSE") == nullptr;
        const bool sparse_select =
            indexer_enabled && (pos0 + m > cfg.indexer_top_k);
        const auto & qd = e.qsa_dev[static_cast<size_t>(L.qsa_idx)];
        if (indexer_enabled && qd.raw_rows > 0 && m > qd.raw_rows - kp)
            return false;  // would split into multiple pos0 patches
        const int b_first = pos0 / kp;
        const int n_new = (pos0 + m) / kp - b_first;
        if (n_new < 0) return false;
        if (indexer_enabled) ++expected_b_first;
        W4SplitKvView view = e.chain->bindSplitKv(pm);
        if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
            return false;
        Qwen4GraphAttnPlan ap;
        if (!qgraph_plan_attention(e, L, pm, view, pos0, m,
                                   /*dense_arg=*/!indexer_enabled, &ap))
            return false;
        key = qgraph_mix(key, static_cast<uint64_t>(il));
        key = qgraph_mix(key, static_cast<uint64_t>(indexer_enabled ? 1 : 0));
        key = qgraph_mix(key, static_cast<uint64_t>(sparse_select ? 1 : 0));
        key = qgraph_mix(key, static_cast<uint64_t>(kp));
        key = qgraph_mix(key, static_cast<uint64_t>(n_new));
        key = qgraph_mix(key, static_cast<uint64_t>(pm->config().kv_elem_bytes));
        key = qgraph_mix(key, static_cast<uint64_t>(ap.kind));
        key = qgraph_mix(key, static_cast<uint64_t>(ap.variant));
        key = qgraph_mix(key, static_cast<uint64_t>(ap.num_splits));
        key = qgraph_mix(key, static_cast<uint64_t>(ap.gh));
        ++n_qsa;
    }
    if (n_qsa == 0 || first_kp <= 0) return false;

    Qwen4GraphState * st = qgraph_state(e, true);
    if (!st) return false;
    (void)qgraph_sync_scratch_generation(e, *st);
    GraphPlanBufs & P = st->verify_plan;
    if (!qgraph_prepare_plan(e, P)) return false;

    Qwen4GraphBodyCtx ctx;
    ctx.bufs = &P;
    ctx.bt_ptrs.assign(static_cast<size_t>(nl), nullptr);
    ctx.kv_views.assign(static_cast<size_t>(nl), W4SplitKvView{});
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        if (P.bt_len[static_cast<size_t>(il)] <= 0) return false;
        ctx.bt_ptrs[static_cast<size_t>(il)] =
            P.bt_dev + P.bt_off[static_cast<size_t>(il)];
        ctx.kv_views[static_cast<size_t>(il)] = P.kv_views[static_cast<size_t>(il)];
    }

    GpuGraphExec * exec = P.cache.find(key);
    if (!exec) {
        MtpVerifyScratch & s = *e.mtp_verify_scratch;
        if (!qgraph_prewarm_verify(e, P, s, m)) {
            if (graph_log_on())
                std::fprintf(stderr, "[qwen4-graph] verify prewarm failed m=%d\n", m);
            return false;
        }
        // Prewarm can grow the handle-owned MoE scratch buffers; drop any
        // graph (decode or other verify m) that embedded the old pointers.
        (void)qgraph_sync_scratch_generation(e, *st);
        std::string err;
        if (!gpu_graph_capture_begin(e.gpu, &err)) {
            if (graph_log_on())
                std::fprintf(stderr, "[qwen4-graph] verify capture_begin failed: %s\n",
                             err.c_str());
            return false;
        }
        const uint64_t gen_before = gpu_moe_scratch_generation(e.gpu);
        const GpuChainCounters cnt_before = e.chain->counters();
        bool body_ok = true;
        {
            std::vector<int> dummy_ids;
            qwen4_graph_tl_ctx = &ctx;
            try {
                e.mtp_verify_run_batch(batch, pos0, dummy_ids, nullptr, nullptr,
                                       update_mode_a_pool, expected_drafts);
            } catch (const std::exception & ex) {
                body_ok = false;
                if (graph_log_on())
                    std::fprintf(stderr,
                                 "[qwen4-graph] verify capture body failed: %s\n",
                                 ex.what());
            } catch (...) {
                body_ok = false;
            }
            qwen4_graph_tl_ctx = nullptr;
        }
        if (!body_ok) {
            qgraph_restore_counters(e, cnt_before);
            gpu_graph_capture_abort(e.gpu);
            return false;
        }
        if (!gpu_graph_capture_end(e.gpu, &exec, &err) || !exec) {
            qgraph_restore_counters(e, cnt_before);
            if (graph_log_on())
                std::fprintf(stderr, "[qwen4-graph] verify capture_end failed: %s\n",
                             err.c_str());
            if (exec) gpu_graph_destroy(exec);
            return false;
        }
        const GpuChainCounters cnt_delta =
            qgraph_take_counter_delta(e, cnt_before);
        if (gpu_moe_scratch_generation(e.gpu) != gen_before) {
            gpu_graph_destroy(exec);
            exec = nullptr;
            (void)qgraph_sync_scratch_generation(e, *st);
            return false;
        }
        P.cache.put(key, exec);
        P.counter_deltas[key] = cnt_delta;
    }

    const int pc = gpu_graph_patch_i32(exec, "pos0", pos0);
    const int bpc = gpu_graph_patch_i32(exec, "qsa_pool_b_first", pos0 / first_kp);
    if (pc <= 0 || bpc < 0 || bpc != expected_b_first) {
        if (graph_log_on())
            std::fprintf(stderr,
                         "[qwen4-graph] verify patch mismatch pos0=%d b_first=%d exp=%d\n",
                         pc, bpc, expected_b_first);
        destroy_cached(P, key);
        return false;
    }

    MtpVerifyScratch & s = *e.mtp_verify_scratch;
    const int sid = e.runtime_->sessionId();
    // Prepass: embedding/PLE uploads, deferred Mode A pool updates, PageManager
    // COW/appends/block tables, then refresh fixed map/table device buffers.
    mtp_verify_fill_embeds(e, s, batch.tokens, m);
    if (s.has_ple) mtp_verify_fill_ple(e, s, batch.tokens, pos0, m);
    e.mtp_verify_mode_a_flush_pending();
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        auto * pm = e.runtime_->pageManagerForLayer(il);
        if (!pm) throw std::runtime_error("MTP verify graph: PageManager missing");
        const int page_tokens =
            pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
        const int last_lp = (pos0 + m - 1) / page_tokens;
        for (int lp = pos0 / page_tokens; lp <= last_lp; ++lp)
            if (pm->cowTouchPage(sid, lp) == -1)
                throw std::runtime_error("MTP verify graph: cowTouchPage failed");
        if (pm->appendTokens(sid, pos0 + m) < 0)
            throw std::runtime_error("MTP verify graph: appendTokens failed");
        if (!pm->drainCopiesOnComputeStream())
            throw std::runtime_error("MTP verify graph: PageManager fence failed");
        const uint64_t bt_event = pm->flushBlockTableAsync(sid, /*only_dirty=*/true);
        if (bt_event && !gpu_event_wait_compute(e.gpu, bt_event))
            throw std::runtime_error("MTP verify graph: block table wait failed");
    }
    if (!qgraph_sync_slot_maps(e, P, cache))
        throw std::runtime_error("MTP verify graph: slot map sync failed");
    if (!qgraph_sync_block_tables(e, P))
        throw std::runtime_error("MTP verify graph: block table sync failed");

    std::string lerr;
    if (!gpu_graph_launch(e.gpu, exec, &lerr))
        throw std::runtime_error("MTP verify graph launch failed: " + lerr);

    // Postpass: device argmax boundary, host metadata, pool/txn finalization.
    const GpuDownload req{s.h_argmax.data(), s.b_argmax,
                          static_cast<size_t>(m) * sizeof(int32_t)};
    if (!e.chain->downloadSync(&req, 1))
        throw std::runtime_error("MTP verify graph: argmax D2H failed");
    out_ids.resize(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i)
        out_ids[static_cast<size_t>(i)] = s.h_argmax[static_cast<size_t>(i)];
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        e.qsa_states[static_cast<size_t>(L.qsa_idx)].w2_kv_pos = pos0 + m;
        e.chain->counters().w2_attention += static_cast<uint64_t>(m);
    }
    qgraph_apply_counter_delta(e, P, key);
    cache->endStep();
    if (update_mode_a_pool) e.mtp_verify_mode_a_commit(m);
    return true;
}

}  // namespace si
