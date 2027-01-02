// Restore the authoritative target's device state to an accepted prefix of
// the verify block, using the per-layer inputs / GDN projections saved by the
// verify pass.  Replaces the full commit recompute forward: only PLE, GDN
// recurrence and QSA KV/indexer state updates are replayed for k tokens.
#include "core/qwen4_impl.hpp"
#include "prefill/qwen4_prefill_util.hpp"
#include "mtp/qwen4_mtp_verify_internal.hpp"

#include "gpu/gpu.hpp"
#include "gpu/gpu_gdn.hpp"
#include "gpu/gpu_ple.hpp"
#include "gpu/gpu_qsa_attention.hpp"
#include "gpu/gpu_qsa_indexer.hpp"
#include "gpu/gpu_vec.hpp"
#include "gpu/gpu_runner.hpp"
#include "session/page_manager.hpp"
#include "session/session_state.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace si {

void Qwen4Engine::Impl::mtp_verify_restore_prefix(
        const std::vector<int> & tokens, int k, int pos0) {
    if (!mtp_verify_scratch || k <= 0 || k > mtp_verify_scratch->cap_m ||
        static_cast<int>(tokens.size()) < k)
        throw std::runtime_error("MTP restore: invalid prefix length");
    MtpVerifyScratch & s = *mtp_verify_scratch;
    GpuHandle * g = gpu;
    auto * sessions = runtime_->sessions();
    const int sid = runtime_->sessionId();
    const Qwen4Config & cfg = this->cfg;
    const int hidden = cfg.hidden;
    const int hc = cfg.hc;
    const int hc_dim = s.hc_dim;
    const int nkv = cfg.n_kv_heads;
    const int hd = cfg.head_dim;
    const int kv_dim = s.kv_dim;
    const int idim = s.idim;
    const size_t ws_floats = s.ws_floats;
    static const bool generic_gemm =
        std::getenv("SI_MTP_VERIFY_GENERIC_GEMM") != nullptr;
    auto gemm_q8 = [&](const Tensor * w, const float * x, float * y, int mm) {
        const int rows = (int)w->rows();
        const int cols = (int)w->ne0();
        const void * wdev = device_tensor(*w);
        if (generic_gemm || mm <= 1)
            return gpu_matmul(g, wdev, (int)w->type, rows, cols, mm, x, y);
        if (mm <= 4) {
            if (mm == 4 && (int)w->type == 8 &&
                ((rows >= 512 && cols >= 1024) || (rows >= 1024 && cols <= 256)))
                return gpu_matmul(g, wdev, 8, rows, cols, mm, x, y);
            // Small batches: the optimized m=1 GEMV is faster for the
            // remaining (small-row) m <= 4 shapes.
            for (int t = 0; t < mm; ++t) {
                if (!gpu_matmul(g, wdev, (int)w->type, rows, cols, 1,
                                x + (size_t)t * (size_t)cols,
                                y + (size_t)t * (size_t)rows))
                    return false;
            }
            return true;
        }
        if ((int)w->type == 8)
            return gpu_prefill_gemm_q8(g, wdev, x, y, s.b_gemm_ws, ws_floats, rows,
                                       cols, mm);
        return gpu_matmul(g, wdev, (int)w->type, rows, cols, mm, x, y);
    };

    // ---- PLE history: replay k tokens from base history ----
    if (s.has_ple && cfg.ple_layer >= 0 && cfg.ple_layer < cfg.n_layer) {
        const int n_grams = cfg.ple_ngram;
        const int row_elems = cfg.ple_head_dim;
        const int per_gram = cfg.ple_heads / (cfg.ple_ngram - 1);
        auto token_at = [&](int idx) -> int {
            if (idx < 0 || idx >= pos0 + k) return cfg.ple_eos_id;
            if (idx >= pos0) return tokens[(size_t)(idx - pos0)];
            if ((size_t)idx >= history.size()) return cfg.ple_eos_id;
            return history[(size_t)idx];
        };
        std::vector<int> ctx((size_t)n_grams, cfg.ple_eos_id);
        float * ple_dst_base = s.map_ple_host ? s.map_ple_host : s.h_ple.data();
        for (int i = 0; i < k; ++i) {
            const int gpos = pos0 + i;
            ctx[0] = tokens[(size_t)i];
            bool cut = false;
            for (int sg = 1; sg < n_grams; ++sg) {
                if (cut || gpos < sg) {
                    ctx[(size_t)sg] = cfg.ple_eos_id;
                    cut = true;
                    continue;
                }
                const int prev = token_at(gpos - sg);
                if (prev == cfg.ple_eos_id) {
                    ctx[(size_t)sg] = cfg.ple_eos_id;
                    cut = true;
                } else {
                    ctx[(size_t)sg] = prev;
                }
            }
            float * dst = ple_dst_base + (size_t)i * s.ple_dim;
            for (int ng = 2; ng <= n_grams; ++ng) {
                uint64_t mixed = (uint64_t)(int64_t)ctx[0] * ple_multipliers[0];
                for (int j = 1; j < ng; ++j)
                    mixed ^= (uint64_t)(int64_t)ctx[(size_t)j] *
                             ple_multipliers[(size_t)j];
                const int base_h = (ng - 2) * per_gram;
                for (int gg = 0; gg < per_gram; ++gg) {
                    const int hh = base_h + gg;
                    const uint64_t idx = (mixed % ple_vocab_sizes[(size_t)hh]) +
                                         ple_offsets[(size_t)hh];
                    dequantize_row(ple_table->row_ptr(idx), ple_table->type,
                                   (size_t)row_elems, dst + (size_t)hh * row_elems);
                }
            }
        }
        if (s.map_ple_host) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (!gpu_copy_f32(g, s.map_ple_dev, s.b_ple, k * s.ple_dim))
                throw std::runtime_error("MTP restore: PLE copy failed");
        } else if (!gpu_h2d_on_compute_async(
                       g, s.b_ple, s.h_ple.data(),
                       (size_t)k * s.ple_dim * sizeof(float))) {
            throw std::runtime_error("MTP restore: PLE upload failed");
        }
        void * hist = sessions->pleHistoryDev(sid);
        const size_t hc_bytes = (size_t)hc_dim * sizeof(float);
        const float * nk = static_cast<const float *>(
            chain->constant(ple_norm_key, hc_bytes));
        const float * nqw = static_cast<const float *>(
            chain->constant(ple_norm_query, hc_bytes));
        const float * nc = static_cast<const float *>(
            chain->constant(ple_norm_conv, hc_bytes));
        const float * conv_w = static_cast<const float *>(
            chain->constant(ple_conv_w.data(), ple_conv_w.size() * sizeof(float)));
        if (!hist || !nk || !nqw || !nc || !conv_w)
            throw std::runtime_error("MTP restore: PLE constants/state missing");
        const PleDims pd{hc, hidden, s.ple_dim, cfg.ple_conv_k, n_grams,
                         cfg.rms_eps};
        const Tensor & kw = *ple_key;
        const Tensor & vw = *ple_value;
        if (!gpu_ple_apply_batch_f32(
                g, s.b_ple, device_tensor(kw), (int)kw.type,
                device_tensor(vw), (int)vw.type, nk, nqw, nc, conv_w,
                static_cast<float *>(hist), s.b_res, s.b_ple_key, s.b_ple_val,
                s.b_ple_qn, s.b_ple_gt, s.b_ple_xn, s.b_ple_gv, k, pd))
            throw std::runtime_error("MTP restore: PLE apply failed");
        ++chain->counters().w3_vec_ops;
    }

    const size_t cur_stride = (size_t)s.cap_m * (size_t)hidden;

    // ---- Layer state replay ----
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[(size_t)il];
        if (L.recr) {
            GdnDeviceState & gds = gdn_dev[(size_t)L.gdn_idx];
            ensure_gdn_device_temps(s.gdims, gds);
            void * state_dev = sessions->gdnStateDev(sid, il);
            void * conv_dev = sessions->gdnConvDev(sid, il);
            if (!state_dev || !conv_dev)
                throw std::runtime_error("MTP restore: GDN state missing");
            const Tensor & qw = *L.gdn.qkv_gate;
            const Tensor & bw = *L.gdn.beta_alpha;
            const int qw_rows = (int)qw.rows();
            const int bw_rows = (int)bw.rows();
            const float * dt_bias = static_cast<const float *>(
                chain->constant(L.gdn.dt_bias, (size_t)s.gdims.n_v_heads * 4));
            const float * ssm_a = static_cast<const float *>(
                chain->constant(L.gdn.ssm_a, (size_t)s.gdims.n_v_heads * 4));
            const float * conv_w = static_cast<const float *>(
                device_tensor(*L.gdn.conv_weight));
            const float * ssm_norm = static_cast<const float *>(
                chain->constant(L.gdn.ssm_norm, (size_t)s.gdims.v_dim * 4));
            const float * qkvz_l = s.b_saved_qkvz +
                (size_t)il * (size_t)s.cap_m * (size_t)s.max_qkvz_rows;
            const float * ba_l = s.b_saved_ba +
                (size_t)il * (size_t)s.cap_m * (size_t)s.max_ba_rows;
            if (!dt_bias || !ssm_a || !conv_w || !ssm_norm ||
                !gpu_gdn_prefill_chunk_f32(
                    g, qkvz_l, qw_rows, ba_l, bw_rows, dt_bias, ssm_a, conv_w,
                    ssm_norm, static_cast<float *>(state_dev),
                    static_cast<float *>(conv_dev), s.b_beta, s.b_decay,
                    s.b_conv, s.b_delta, s.b_gated, k, s.gdims))
                throw std::runtime_error("MTP restore: GDN replay failed");
            ++chain->counters().w3_gdn_steps;
            continue;
        }
        QsaDeviceState & qd = qsa_dev[(size_t)L.qsa_idx];
        auto * pm = runtime_->pageManagerForLayer(il);
        if (!pm) throw std::runtime_error("MTP restore: QSA PageManager missing");
        const int page_tokens =
            pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
        const int last_lp = (pos0 + k - 1) / page_tokens;
        for (int lp = pos0 / page_tokens; lp <= last_lp; ++lp)
            if (pm->cowTouchPage(sid, lp) == -1)
                throw std::runtime_error("MTP restore: QSA cowTouchPage failed");
        if (pm->appendTokens(sid, pos0 + k) < 0)
            throw std::runtime_error("MTP restore: QSA appendTokens failed");
        if (!pm->drainCopiesOnComputeStream())
            throw std::runtime_error("MTP restore: QSA copy fence failed");
        const uint64_t bt_event = pm->flushBlockTableAsync(sid, true);
        if (bt_event && !gpu_event_wait_compute(g, bt_event))
            throw std::runtime_error("MTP restore: block table wait failed");
        const int32_t * bt = pm->blockTableDevice(sid);
        if (!bt) throw std::runtime_error("MTP restore: block table null");
        const W4SplitKvView view = chain->bindSplitKv(pm);
        if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
            throw std::runtime_error("MTP restore: QSA KV view invalid");
        const int max_logical = pm->config().max_logical_pages;
        const int cap_cells = max_logical * view.page_tokens;
        const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
        const int cap_pools = (cap_cells + kp - 1) / kp;
        if (cap_pools > s.max_qsa_cap_pools)
            throw std::runtime_error("MTP restore: QSA pool cap exceeded");
        const float * cur = s.b_cur + (size_t)il * cur_stride;
        // Only the accepted prefix's persistent QSA state (paged K/V + indexer
        // raw/pool cache) must be restored.  Q projections and the query-side
        // indexer selection are recomputed by the next forward query and are
        // not consumed here, so skip wq/iqw and the full indexer forward.
        const Tensor & kw = *L.qsa.wk;
        const Tensor & vw = *L.qsa.wv;
        if (!gemm_q8(&kw, cur, s.q_k, k) || !gemm_q8(&vw, cur, s.q_v, k))
            throw std::runtime_error("MTP restore: QSA KV projection failed");
        const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                     std::getenv("SI_QSA_DENSE") == nullptr;
        if (indexer_enabled) {
            const Tensor & ikw = *L.qsa.idx_k;
            if (!gemm_q8(&ikw, cur, s.q_ik, k))
                throw std::runtime_error("MTP restore: indexer K projection failed");
            void * w4_pools = sessions->qsaIndexerPoolsDev(sid, il);
            if (!w4_pools) throw std::runtime_error("MTP restore: idx pools missing");
            QsaIdxAppendArgs ap;
            ap.raw_new = s.q_ik;
            ap.raw_cache = static_cast<float *>(qd.raw_cache);
            ap.raw_rows = qd.raw_rows;
            ap.pools = static_cast<float *>(w4_pools);
            ap.M = k;
            ap.pos0 = pos0;
            ap.cap_cells = cap_cells;
            ap.cap_pools = cap_pools;
            ap.idx_dim = idim;
            ap.kpool = kp;
            ap.norm_w = static_cast<const float *>(
                chain->constant(L.qsa.idx_k_norm, (size_t)idim * 4));
            ap.rope_dim = cfg.rope_dim;
            ap.rope_base = cfg.rope_base;
            ap.eps = cfg.rms_eps;
            if (gpu_qsa_idx_append_pool(g, ap) != QSA_OK)
                throw std::runtime_error("MTP restore: indexer append failed");
        }
        if (gpu_qsa_k_preprocess_f32(
                g, s.q_k,
                static_cast<const float *>(
                    chain->constant(L.qsa.k_norm, (size_t)hd * 4)),
                k, pos0, nkv, hd, cfg.rope_dim, cfg.rope_base, cfg.rms_eps) != QSA_OK)
            throw std::runtime_error("MTP restore: k_preprocess failed");
        QsaKvAppendArgs ka;
        ka.k_new = s.q_k;
        ka.v_new = s.q_v;
        ka.k_pool = static_cast<float *>(view.k_pool);
        ka.v_pool = static_cast<float *>(view.v_pool);
        ka.block_table = bt;
        ka.M = k;
        ka.pos0 = pos0;
        ka.page_tokens = view.page_tokens;
        ka.kv_dim = kv_dim;
        ka.n_phys_pages = view.physical_pages;
        ka.n_logical_pages = max_logical;
        ka.page_stride_elems = view.page_stride_elems;
        ka.err_dev = static_cast<int32_t *>(qd.err);
        ka.kv_elem_bytes = pm->config().kv_elem_bytes;
        if (gpu_qsa_kv_append(g, ka) != QSA_OK)
            throw std::runtime_error("MTP restore: kv_append failed");
        qsa_states[(size_t)L.qsa_idx].w2_kv_pos = pos0 + k;
    }
    if (!gpu_compute_sync(g))
        throw std::runtime_error("MTP restore: compute sync failed");
}

}  // namespace si
