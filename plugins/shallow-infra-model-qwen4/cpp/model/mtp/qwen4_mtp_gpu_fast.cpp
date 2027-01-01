// Device-resident MTP draft chain (single-token step, all ops on compute
// stream, one host boundary per step).  Seed/advance variants skip unused tail
// work (seed only populates the private QSA KV/indexer cache; advance skips the
// output head/lm_head).  Falls back to the legacy host-driven path on init.
#include "mtp/qwen4_mtp_gpu_internal.hpp"

#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_qsa_attention.hpp"
#include "gpu/gpu_qsa_indexer.hpp"
#include "gpu/gpu_vec.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <new>
#include <stdexcept>

namespace si {

bool MtpGpuAdapter::fastReady() const { return st_ && st_->dev_ready; }
void MtpGpuAdapter::fast_seed(int token_id, const std::vector<float> & h_in) {
    st_->run_fast_kind(token_id, h_in, 0);
}
int MtpGpuAdapter::fast_seed_batch(const std::vector<int> & history,
                                   const std::vector<std::vector<float>> & h_hist,
                                   int start, int max_n) {
    return st_->fast_seed_batch(history, h_hist, start, max_n);
}
void MtpGpuAdapter::fast_advance(int token_id, const std::vector<float> & h_in) {
    st_->run_fast_kind(token_id, h_in, 1);
}
int MtpGpuAdapter::fast_argmax(int token_id, const std::vector<float> & h_in) {
    return st_->run_fast_kind(token_id, h_in, 2);
}

bool MtpGpuState::init_device_chain(std::string * err) {
    auto fail = [&](const char * msg) -> bool {
        if (err) *err = msg;
        std::fprintf(stderr, "[mtp-gpu] device chain init failed: %s\n", msg);
        release_device_chain();
        return false;
    };
    if (!g || !chain || !ec || !pm || !qd.ready) return fail("missing GPU/EC/PM/QSA state");
    if (ec->config().slots_per_layer != e.cfg.n_experts)
        return fail("private MTP expert cache is not fully resident");
    const int H = hidden;
    const int hc = e.cfg.hc;
    const int hc_dim = e.hc_dim;
    const int hc_lr = e.cfg.hc_lr;
    const int n_exp = e.cfg.n_experts;
    const int ff = e.cfg.expert_ff;
    const int vocab = static_cast<int>(e.output_weight->rows());
    const auto alloc_f = [&](size_t n) -> float * {
        void * p = gpu_alloc_named(g, vram_pool::mtpScratch(),
                                   std::max<size_t>(n, 1) * sizeof(float));
        if (!p) throw std::bad_alloc();
        return static_cast<float *>(p);
    };
    try {
        dv_eh = alloc_f((size_t)hc * 2 * H);
        dv_res = alloc_f((size_t)hc_dim);
        dv_xn = alloc_f((size_t)hc_dim);
        dv_li = alloc_f((size_t)hc_lr + hc);
        dv_lo = alloc_f((size_t)hc_lr);
        dv_gate = alloc_f((size_t)hc_dim);
        dv_inj = alloc_f((size_t)hc);
        dv_mixed = alloc_f((size_t)H);
        dv_block = alloc_f((size_t)H);
        dv_logits = alloc_f((size_t)vocab);
        dv_router_logits = alloc_f((size_t)n_exp);
        dv_probs = alloc_f((size_t)n_exp);
        dv_weights = alloc_f((size_t)topk);
        dv_ids = static_cast<int32_t *>(
            gpu_alloc_named(g, vram_pool::mtpScratch(), (size_t)topk * sizeof(int32_t)));
        if (!dv_ids) throw std::bad_alloc();
        dv_sh_g = alloc_f((size_t)ff);
        dv_sh_up = alloc_f((size_t)ff);
        dv_sh_h = alloc_f((size_t)ff);
        dv_sh_d = alloc_f((size_t)H);
        dv_sh_sg = alloc_f(1);
        dv_hnorm_w = alloc_f((size_t)hc_dim);
        dv_hnorm = alloc_f((size_t)hc_dim);
        if (!e.mtp.hnorm)
            return fail("mtp hnorm missing");
        if (!gpu_h2d_sync(g, dv_hnorm_w, e.mtp.hnorm,
                          (size_t)hc_dim * sizeof(float)))
            return fail("mtp hnorm upload failed");
        // Batched seed scratch (kSeedCap tokens per call).
        const int cap = kSeedCap;
        dv_seed_eh = alloc_f((size_t)cap * (size_t)hc * (size_t)2 * (size_t)H);
        dv_seed_res = alloc_f((size_t)cap * (size_t)hc_dim);
        dv_seed_xn = alloc_f((size_t)cap * (size_t)hc_dim);
        dv_seed_li = alloc_f((size_t)cap * (size_t)(hc_lr + hc));
        dv_seed_lo = alloc_f((size_t)cap * (size_t)hc_lr);
        dv_seed_gate = alloc_f((size_t)cap * (size_t)hc_dim);
        dv_seed_inj = alloc_f((size_t)cap * (size_t)hc);
        dv_seed_mixed = alloc_f((size_t)cap * (size_t)H);
        dv_seed_k = alloc_f((size_t)cap * (size_t)kv_dim);
        dv_seed_v = alloc_f((size_t)cap * (size_t)kv_dim);
        dv_seed_ik = alloc_f((size_t)cap * (size_t)std::max(1, idim));
        dv_seed_ws = alloc_f(kSeedWsFloats);
    } catch (...) {
        return fail("scratch allocation failed");
    }
    try {
        host_eh_floats = (size_t)hc * 2 * (size_t)H;
        const size_t eh_bytes = host_eh_floats * sizeof(float);
        void * eh = nullptr;
        if (posix_memalign(&eh, 4096, (eh_bytes + 4095u) & ~size_t(4095u)) != 0 || !eh)
            throw std::bad_alloc();
        std::memset(eh, 0, eh_bytes);
        host_eh_pin = static_cast<float *>(eh);
        host_eh_pinned = gpu_host_register(host_eh_pin, eh_bytes) == 0;
    } catch (...) {
        return fail("pinned host scratch allocation failed");
    }
    try {
        auto alloc_map_f = [&](float *& host, float *& dev, size_t bytes) {
            void * hp = nullptr;
            void * dp = nullptr;
            if (gpu_host_alloc_mapped(&hp, &dp, bytes) != 0 || !hp || !dp)
                throw std::bad_alloc();
            host = static_cast<float *>(hp);
            dev = static_cast<float *>(dp);
        };
        alloc_map_f(map_e_norm_host, map_e_norm_dev, (size_t)H * sizeof(float));
        alloc_map_f(map_eh_host, map_eh_dev,
                    (size_t)hc * 2 * (size_t)H * sizeof(float));
        for (int k = 0; k < 2; ++k)
            alloc_map_f(map_hnext_host[k], map_hnext_dev[k],
                        (size_t)hc_dim * sizeof(float));
        {
            void * hp = nullptr;
            void * dp = nullptr;
            if (gpu_host_alloc_mapped(&hp, &dp, sizeof(int32_t)) != 0 || !hp || !dp)
                throw std::bad_alloc();
            map_tok_host = static_cast<int32_t *>(hp);
            map_tok_dev = static_cast<int32_t *>(dp);
        }
        for (int k = 0; k < 2; ++k)
            alloc_map_f(seed_eh_map_host[k], seed_eh_map_dev[k],
                        (size_t)kSeedCap * (size_t)hc * 2 * (size_t)H * sizeof(float));
        {
            const int max_logical = pm ? pm->config().max_logical_pages : 0;
            if (max_logical <= 0) throw std::bad_alloc();
            void * hp = nullptr;
            void * dp = nullptr;
            const size_t bt_bytes = (size_t)max_logical * sizeof(int32_t);
            if (gpu_host_alloc_mapped(&hp, &dp, bt_bytes) != 0 || !hp || !dp)
                throw std::bad_alloc();
            map_bt_host = static_cast<int32_t *>(hp);
            map_bt_dev = static_cast<int32_t *>(dp);
            map_bt_cap = max_logical;
            for (int i = 0; i < max_logical; ++i) map_bt_host[i] = -1;
        }
    } catch (...) {
        return fail("mapped host scratch allocation failed");
    }
    dev_ready = true;
    return true;
}

void MtpGpuState::release_device_chain() {
    void * fp[] = {dv_eh, dv_res, dv_xn, dv_li, dv_lo, dv_gate, dv_inj,
                   dv_mixed, dv_block, dv_logits, dv_router_logits, dv_probs,
                   dv_weights, dv_sh_g, dv_sh_up, dv_sh_h, dv_sh_d, dv_sh_sg,
                   dv_hnorm_w, dv_hnorm, dv_seed_eh, dv_seed_res, dv_seed_xn,
                   dv_seed_li, dv_seed_lo, dv_seed_gate, dv_seed_inj,
                   dv_seed_mixed, dv_seed_k, dv_seed_v, dv_seed_ik, dv_seed_ws};
    for (void * q : fp) {
        if (q && g) gpu_free(g, q, 0);
    }
    dv_eh = dv_res = dv_xn = dv_li = dv_lo = dv_gate = dv_inj = nullptr;
    dv_mixed = dv_block = dv_logits = dv_router_logits = dv_probs = nullptr;
    dv_weights = dv_sh_g = dv_sh_up = dv_sh_h = dv_sh_d = dv_sh_sg = nullptr;
    dv_hnorm_w = dv_hnorm = nullptr;
    dv_seed_eh = dv_seed_res = dv_seed_xn = dv_seed_li = dv_seed_lo = nullptr;
    dv_seed_gate = dv_seed_inj = dv_seed_mixed = nullptr;
    dv_seed_k = dv_seed_v = dv_seed_ik = dv_seed_ws = nullptr;
    if (dv_ids && g) gpu_free(g, dv_ids, 0);
    dv_ids = nullptr;
    if (host_eh_pinned && host_eh_pin)
        (void)gpu_host_unregister(host_eh_pin);
    if (host_eh_pin) std::free(host_eh_pin);
    host_eh_pin = nullptr;
    host_eh_floats = 0;
    host_eh_pinned = false;
    for (int k = 0; k < 2; ++k) {
        if (seed_eh_ev[k] && g) {
            gpu_event_release(g, seed_eh_ev[k]);
            seed_eh_ev[k] = 0;
        }
        if (seed_eh_map_host[k]) {
            (void)gpu_host_free_mapped(seed_eh_map_host[k]);
            seed_eh_map_host[k] = nullptr;
            seed_eh_map_dev[k] = nullptr;
        }
    }
    if (map_e_norm_host) {
        (void)gpu_host_free_mapped(map_e_norm_host);
        map_e_norm_host = map_e_norm_dev = nullptr;
    }
    if (map_eh_host) {
        (void)gpu_host_free_mapped(map_eh_host);
        map_eh_host = map_eh_dev = nullptr;
    }
    for (int k = 0; k < 2; ++k) {
        if (map_hnext_host[k]) {
            (void)gpu_host_free_mapped(map_hnext_host[k]);
            map_hnext_host[k] = map_hnext_dev[k] = nullptr;
        }
    }
    if (map_tok_host) {
        (void)gpu_host_free_mapped(map_tok_host);
        map_tok_host = nullptr;
        map_tok_dev = nullptr;
    }
    if (map_bt_host) {
        (void)gpu_host_free_mapped(map_bt_host);
        map_bt_host = nullptr;
        map_bt_dev = nullptr;
    }
    map_bt_cap = 0;
    dev_res_valid = false;
    hnext_cur = 0;
    hnext_prev = -1;
    hnext_prev_valid = false;
    seed_eh_slot = 0;
    dev_ready = false;
}

const int32_t * MtpGpuState::refresh_mtp_block_table() {
    if (!pm || !map_bt_host || !map_bt_dev || sid < 0 || map_bt_cap <= 0)
        throw std::runtime_error("mtp-fast: mapped block table unavailable");
    const int max_logical = pm->config().max_logical_pages;
    if (max_logical > map_bt_cap)
        throw std::runtime_error("mtp-fast: block table capacity exceeded");
    for (int lp = 0; lp < max_logical; ++lp)
        map_bt_host[lp] = pm->physicalPage(sid, lp);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return map_bt_dev;
}

int MtpGpuState::run_fast_kind(int token_id, const std::vector<float> & h_in, int kind) {
    if (!dev_ready) throw std::runtime_error("mtp-gpu device chain unavailable");
    if (fault_mode == 2 && fault_seen == 0) {
        ++fault_seen;
        session_valid = false;
        ++session_invalidations;
        session_dead_reason = "injected SI_MTP_GPU_FAULT=session";
    }
    if (!ensure_session())
        throw std::runtime_error("mtp-gpu session invalidated: " + session_dead_reason);
    if (fault_mode == 3) {
        ++fault_seen;
        if (fault_seen > fault_after)
            throw std::runtime_error(
                "injected SI_MTP_GPU_FAULT=step after " +
                std::to_string(fault_after) + " step(s)");
    }

    const int H = hidden;
    const int HC = e.hc_dim;
    const int hc = e.cfg.hc;
    const int hc_lr = e.cfg.hc_lr;
    const int n_exp = e.cfg.n_experts;
    const int ff = e.cfg.expert_ff;
    const int vocab = static_cast<int>(e.output_weight->rows());
    const float eps = e.cfg.rms_eps;
    const bool indexer_enabled = e.mtp.layer.qsa.idx_q && e.mtp.layer.qsa.idx_k &&
                                 std::getenv("SI_QSA_DENSE") == nullptr && idim > 0;

    const bool device_input = (kind == 2) && dev_res_valid;
    // Host-side token embedding + e_norm (cheap, 8 KiB).
    std::vector<float> emb((size_t)H), e_norm((size_t)H);
    dequantize_row(e.tok_embd->row_ptr((uint64_t)token_id), e.tok_embd->type,
                   (size_t)H, emb.data());
    rmsnorm(emb.data(), e.mtp.enorm, H, eps, e_norm.data());
    if (device_input) {
        if (!map_e_norm_host || !dv_hnorm_w || !dv_hnorm)
            throw std::runtime_error("mtp-fast: mapped e_norm unavailable");
        std::memcpy(map_e_norm_host, e_norm.data(), (size_t)H * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // h_norm from the device-resident previous residual, then pack both
        // halves of eh on device reading e_norm straight from mapped host.
        if (!gpu_rmsnorm_f32(g, dv_res, dv_hnorm_w, dv_hnorm, 1, HC, eps) ||
            !gpu_mtp_pack_eh_f32(g, map_e_norm_dev, dv_hnorm, dv_eh, hc, H))
            throw std::runtime_error("mtp-fast: eh prepare failed");
    } else {
        if (static_cast<int>(h_in.size()) != HC)
            throw std::runtime_error("mtp-fast: h_in size mismatch");
        std::vector<float> h_norm((size_t)HC);
        rmsnorm(h_in.data(), e.mtp.hnorm, HC, eps, h_norm.data());
        if (kind == 0) {
            if (!host_eh_pin || host_eh_floats != (size_t)hc * 2 * (size_t)H)
                throw std::runtime_error("mtp-fast: pinned host_eh unavailable");
            for (int c = 0; c < hc; ++c) {
                std::memcpy(host_eh_pin + (size_t)c * 2 * H, e_norm.data(),
                            (size_t)H * 4);
                std::memcpy(host_eh_pin + (size_t)c * 2 * H + H,
                            h_norm.data() + (size_t)c * H, (size_t)H * 4);
            }
            if (!gpu_h2d_sync(g, dv_eh, host_eh_pin,
                              host_eh_floats * sizeof(float)))
                throw std::runtime_error("mtp-fast: eh upload failed");
        } else {
            if (!map_eh_host || !map_eh_dev)
                throw std::runtime_error("mtp-fast: mapped eh unavailable");
            for (int c = 0; c < hc; ++c) {
                std::memcpy(map_eh_host + (size_t)c * 2 * H, e_norm.data(),
                            (size_t)H * 4);
                std::memcpy(map_eh_host + (size_t)c * 2 * H + H,
                            h_norm.data() + (size_t)c * H, (size_t)H * 4);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (!gpu_copy_f32(g, map_eh_dev, dv_eh, hc * 2 * H))
                throw std::runtime_error("mtp-fast: eh copy failed");
        }
    }

    const HcDims hcd{hc, H, hc_lr, eps};
    const Tensor & ehp = *e.mtp.eh_proj;
    for (int c = 0; c < hc; ++c) {
        if (!gpu_matmul(g, e.device_tensor(ehp), (int)ehp.type, (int)ehp.rows(),
                        (int)ehp.ne0(), 1, dv_eh + (size_t)c * 2 * H,
                        dv_res + (size_t)c * H))
            throw std::runtime_error("mtp-fast: eh_proj failed");
    }

    auto hc_mix_dev = [&](const auto & w, const float * res_dev,
                          float * mixed_out) {
        const Tensor & down = w.down_inject ? *w.down_inject : *w.head_down;
        const Tensor & up = *w.up;
        const float * norm_dev = static_cast<const float *>(
            e.device_host_ptr(w.norm, (size_t)HC * sizeof(float)));
        if (!norm_dev ||
            !gpu_hc_norm_f32(g, res_dev, norm_dev, dv_xn, hcd) ||
            !gpu_matmul(g, e.device_tensor(down), (int)down.type, (int)down.rows(),
                        (int)down.ne0(), 1, dv_xn, dv_li) ||
            !gpu_hc_prepare_f32(g, dv_li, dv_lo, dv_inj, hcd,
                                w.down_inject != nullptr) ||
            !gpu_matmul(g, e.device_tensor(up), (int)up.type, (int)up.rows(),
                        (int)up.ne0(), 1, dv_lo, dv_gate) ||
            !gpu_hc_mix_from_gate_f32(g, dv_xn, dv_gate, mixed_out, hcd))
            throw std::runtime_error("mtp-fast: HC mix failed");
    };

    hc_mix_dev(e.mtp.layer.hc_attn, dv_res, dv_mixed);

    // ---- QSA (paged private KV + indexer) ----
    const int position = dev_pos;
    auto * page_mgr = pm.get();
    page_mgr->cowTouchPage(sid, position / page_tokens);
    if (page_mgr->appendTokens(sid, position + 1) < 0)
        throw std::runtime_error("mtp-fast: PageManager appendTokens failed");
    if (!page_mgr->waitCopies())
        throw std::runtime_error("mtp-fast: PageManager waitCopies failed");
    const int32_t * bt = refresh_mtp_block_table();
    const W4SplitKvView view = chain->bindSplitKv(page_mgr);
    if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
        throw std::runtime_error("mtp-fast: KV view invalid");
    const int max_logical = page_mgr->config().max_logical_pages;
    const auto & L = e.mtp.layer;
    const Tensor & kw = *L.qsa.wk;
    const Tensor & vw = *L.qsa.wv;
    if (kind != 0) {
        const Tensor & qw = *L.qsa.wq;
        if (!gpu_matmul(g, e.device_tensor(qw), (int)qw.type, (int)qw.rows(),
                        (int)qw.ne0(), 1, dv_mixed, static_cast<float *>(qd.q)))
            throw std::runtime_error("mtp-fast: Q projection failed");
    }
    if (!gpu_matmul(g, e.device_tensor(kw), (int)kw.type, (int)kw.rows(),
                    (int)kw.ne0(), 1, dv_mixed, static_cast<float *>(qd.k)) ||
        !gpu_matmul(g, e.device_tensor(vw), (int)vw.type, (int)vw.rows(),
                    (int)vw.ne0(), 1, dv_mixed, static_cast<float *>(qd.v)))
        throw std::runtime_error("mtp-fast: KV projection failed");

    if (indexer_enabled) {
        const Tensor & ikw = *L.qsa.idx_k;
        if (!gpu_matmul(g, e.device_tensor(ikw), (int)ikw.type, (int)ikw.rows(),
                        (int)ikw.ne0(), 1, dv_mixed, static_cast<float *>(qd.idx_k)))
            throw std::runtime_error("mtp-fast: indexer K projection failed");
        if (!pools_dev) throw std::runtime_error("mtp-fast: indexer pools missing");
        if (kind == 0) {
            // Seed only populates the persistent raw/pool cache; q-side
            // projection/normalization/selection is never consumed.
            QsaIdxAppendArgs ap;
            ap.raw_new = static_cast<const float *>(qd.idx_k);
            ap.raw_cache = static_cast<float *>(qd.raw_cache);
            ap.raw_rows = qd.raw_rows;
            ap.pools = static_cast<float *>(pools_dev);
            ap.M = 1;
            ap.pos0 = position;
            ap.cap_cells = cap_cells;
            ap.cap_pools = cap_pools;
            ap.idx_dim = idim;
            ap.kpool = kp;
            ap.norm_w = static_cast<const float *>(
                e.device_host_ptr(L.qsa.idx_k_norm, (size_t)idim * 4));
            ap.rope_dim = e.cfg.rope_dim;
            ap.rope_base = e.cfg.rope_base;
            ap.eps = eps;
            if (gpu_qsa_idx_append_pool(g, ap) != QSA_OK)
                throw std::runtime_error("mtp-fast: indexer append failed");
            ++chain->counters().w2_indexer_chunks;
        } else {
            const Tensor & iqw = *L.qsa.idx_q;
            if (!gpu_matmul(g, e.device_tensor(iqw), (int)iqw.type, (int)iqw.rows(),
                            (int)iqw.ne0(), 1, dv_mixed, static_cast<float *>(qd.idx_q)))
                throw std::runtime_error("mtp-fast: indexer Q projection failed");
            gpu_qsa_idx_stats_zero(g, static_cast<int64_t *>(qd.stats));
            const int topk_cells = e.qsa_topk_override > 0 ? e.qsa_topk_override
                                                            : e.cfg.indexer_top_k;
            QsaIndexerForwardArgs ia;
            ia.k_proj = static_cast<const float *>(qd.idx_k);
            ia.q_proj = static_cast<float *>(qd.idx_q);
            ia.raw_cache = static_cast<float *>(qd.raw_cache);
            ia.pools = static_cast<float *>(pools_dev);
            ia.cap_cells = cap_cells;
            ia.cap_pools = cap_pools;
            ia.idx_k_norm_w = static_cast<const float *>(
                e.device_host_ptr(L.qsa.idx_k_norm, (size_t)idim * 4));
            ia.idx_q_norm_w = static_cast<const float *>(
                e.device_host_ptr(L.qsa.idx_q_norm, (size_t)idim * 4));
            ia.scores = static_cast<float *>(qd.scores);
            ia.sel_pools = static_cast<int32_t *>(qd.sel_pools);
            ia.pools_count = static_cast<int32_t *>(qd.pools_count);
            ia.cells = static_cast<int32_t *>(qd.cells);
            ia.cells_count = static_cast<int32_t *>(qd.cells_count);
            ia.stats = static_cast<int64_t *>(qd.stats);
            ia.err_dev = static_cast<int32_t *>(qd.err);
            ia.M = 1;
            ia.pos0 = position;
            ia.dims.n_heads = inh;
            ia.dims.head_dim = idim;
            ia.dims.kpool = kp;
            ia.dims.top_k_cells = topk_cells;
            ia.dims.rope_dim = e.cfg.rope_dim;
            ia.dims.rope_base = e.cfg.rope_base;
            ia.dims.rms_eps = eps;
            ia.n_pool_stride = cap_pools;
            ia.pools_stride = cap_pools;
            ia.cells_stride = cap_cells;
            ia.indexer_enabled = true;
            if (gpu_qsa_indexer_forward_projected(g, ia) != QSA_OK)
                throw std::runtime_error("mtp-fast: indexer forward failed");
            ++chain->counters().w2_indexer_chunks;
        }
    } else if (kind != 0) {
        if (gpu_qsa_idx_dense_cells(
                g, static_cast<int32_t *>(qd.cells),
                static_cast<int32_t *>(qd.cells_count),
                static_cast<int64_t *>(qd.stats), 1, position,
                cap_cells, cap_cells) != QSA_OK)
            throw std::runtime_error("mtp-fast: dense cells failed");
    }

    if (kind == 0) {
        if (gpu_qsa_k_preprocess_f32(
                g, static_cast<float *>(qd.k),
                static_cast<const float *>(
                    e.device_host_ptr(L.qsa.k_norm, (size_t)hd * 4)),
                1, position, nkv, hd, e.cfg.rope_dim, e.cfg.rope_base,
                eps) != QSA_OK)
            throw std::runtime_error("mtp-fast: k_preprocess failed");
    } else {
        QsaQkPreprocessArgs pa;
        pa.q = static_cast<float *>(qd.q);
        pa.k = static_cast<float *>(qd.k);
        pa.q_norm_w = static_cast<const float *>(
            e.device_host_ptr(L.qsa.q_norm, (size_t)hd * 4));
        pa.k_norm_w = static_cast<const float *>(
            e.device_host_ptr(L.qsa.k_norm, (size_t)hd * 4));
        pa.M = 1;
        pa.pos0 = position;
        pa.n_heads = nq;
        pa.n_kv_heads = nkv;
        pa.head_dim = hd;
        pa.has_gate = true;
        pa.rope_dim = e.cfg.rope_dim;
        pa.rope_base = e.cfg.rope_base;
        pa.eps = eps;
        if (gpu_qsa_qk_preprocess(g, pa) != QSA_OK)
            throw std::runtime_error("mtp-fast: qk_preprocess failed");
    }
    ++chain->counters().w2_qk_preprocess;

    QsaKvAppendArgs ka;
    ka.k_new = static_cast<const float *>(qd.k);
    ka.v_new = static_cast<const float *>(qd.v);
    ka.k_pool = static_cast<float *>(view.k_pool);
    ka.v_pool = static_cast<float *>(view.v_pool);
    ka.block_table = bt;
    ka.M = 1;
    ka.pos0 = position;
    ka.page_tokens = view.page_tokens;
    ka.kv_dim = kv_dim;
    ka.n_phys_pages = view.physical_pages;
    ka.n_logical_pages = max_logical;
    ka.page_stride_elems = view.page_stride_elems;
    ka.err_dev = static_cast<int32_t *>(qd.err);
    if (gpu_qsa_kv_append(g, ka) != QSA_OK)
        throw std::runtime_error("mtp-fast: kv_append failed");
    ++chain->counters().w2_kv_append;

    float * block_dev = dv_block;
    if (kind != 0) {
        QsaAttentionArgs aa;
        aa.q = static_cast<const float *>(qd.q);
        aa.k_pool = static_cast<const float *>(view.k_pool);
        aa.v_pool = static_cast<const float *>(view.v_pool);
        aa.block_table = bt;
        aa.cells = static_cast<const int32_t *>(qd.cells);
        aa.cells_count = static_cast<const int32_t *>(qd.cells_count);
        aa.out = static_cast<float *>(qd.attn_out);
        aa.err_dev = static_cast<int32_t *>(qd.err);
        aa.M = 1;
        aa.pos0 = position;
        aa.n_heads = nq;
        aa.n_kv_heads = nkv;
        aa.head_dim = hd;
        aa.page_tokens = view.page_tokens;
        aa.n_phys_pages = view.physical_pages;
        aa.n_logical_pages = max_logical;
        aa.page_stride_elems = view.page_stride_elems;
        aa.cells_stride = cap_cells;
        aa.dense = !indexer_enabled;
        aa.has_gate = true;
        aa.scale = 1.0f / std::sqrt(float(hd));
        if (gpu_qsa_attention(g, aa) != QSA_OK)
            throw std::runtime_error("mtp-fast: attention launch failed");
        ++chain->counters().w2_attention;
        const Tensor & ow = *L.qsa.wo;
        if (!gpu_matmul(g, e.device_tensor(ow), (int)ow.type, (int)ow.rows(),
                        (int)ow.ne0(), 1, static_cast<const float *>(qd.attn_out),
                        block_dev))
            throw std::runtime_error("mtp-fast: QSA wo failed");
        ++chain->counters().w1_matvec;
        if (!gpu_hc_combine_f32(g, dv_res, block_dev, dv_inj, hcd))
            throw std::runtime_error("mtp-fast: attn combine failed");
        hc_mix_dev(L.hc_ffn, dv_res, dv_mixed);

        const Tensor & rw = *L.moe.router;
        if (!gpu_moe_router_f32(g, dv_mixed, e.device_tensor(rw), (int)rw.type,
                                1, H, n_exp, dv_router_logits, dv_probs,
                                dv_ids, dv_weights, topk, 6.103515625e-5f, true))
            throw std::runtime_error("mtp-fast: MoE router failed");
        ec->waitForCompute(mtp_il);
        GpuMoeGroupedArgs args;
        ec->buildMoeArgs(mtp_il, 1, dv_mixed, block_dev, args);
        if (!args.slot_map) throw std::runtime_error("mtp-fast: slot_map missing");
        // Router top-k stays on the compute stream; no copy-stream assignment
        // bounce (which would queue behind target expert H2D bursts).
        args.token_experts = dv_ids;
        args.token_weights = dv_weights;
        if (!gpu_moe_grouped(g, args))
            throw std::runtime_error("mtp-fast: grouped MoE failed");
        ++chain->counters().w4_expert_launches;
        const float * gate_inp = static_cast<const float *>(
            e.device_host_ptr(L.moe.shexp_gate_inp, (size_t)H * 4));
        const Tensor & sg = *L.moe.gate_shexp;
        const Tensor & su = *L.moe.up_shexp;
        const Tensor & sd = *L.moe.down_shexp;
        if (!gate_inp ||
            !gpu_moe_shared_expert_f32(
                g, dv_mixed, e.device_tensor(sg), (int)sg.type,
                e.device_tensor(su), (int)su.type, e.device_tensor(sd),
                (int)sd.type, gate_inp, 1, H, ff, dv_sh_g, dv_sh_up,
                dv_sh_h, dv_sh_d, dv_sh_sg, block_dev))
            throw std::runtime_error("mtp-fast: shared expert failed");
        if (!gpu_hc_combine_f32(g, dv_res, block_dev, dv_inj, hcd))
            throw std::runtime_error("mtp-fast: MoE combine failed");
    }

    // Advance position / bookkeeping.
    int out_id = -1;
    if (kind == 0) {
        // Seed: no output needed; kernels are stream-ordered for the next step.
        dev_res_valid = false;
        dev_pos++;
        e.mtp_pos = dev_pos;
        primary_inputs.emplace_back(token_id, h_in);
        ++committed_steps;
        ++steps;
        return -1;
    }
    if (kind == 1) {
        // Boundary advance: queue the residual copy to mapped host and return
        // asynchronously; the next argmax step's sync makes it visible.
        if (!map_hnext_host[hnext_cur] || !map_hnext_dev[hnext_cur])
            throw std::runtime_error("mtp-fast: mapped h_next unavailable");
        if (!gpu_copy_f32(g, dv_res, map_hnext_dev[hnext_cur], HC))
            throw std::runtime_error("mtp-fast: h_next copy failed");
        hnext_prev = hnext_cur;
        hnext_prev_valid = true;
        hnext_cur ^= 1;
        dev_res_valid = true;
        dev_pos++;
        e.mtp_pos = dev_pos;
        primary_inputs.emplace_back(token_id, h_in);
        ++committed_steps;
        ++steps;
        return -1;
    }
    hc_mix_dev(e.mtp.head, dv_res, dv_mixed);
    const Tensor & ow = *e.output_weight;
    if (!gpu_matmul(g, e.device_tensor(ow), (int)ow.type, (int)ow.rows(),
                    (int)ow.ne0(), 1, dv_mixed, dv_logits) ||
        !gpu_argmax_f32(g, dv_logits, map_tok_dev, 1, vocab))
        throw std::runtime_error("mtp-fast: head/lm_head failed");
    const int out_slot = hnext_cur;
    if (!map_hnext_host[out_slot] || !map_hnext_dev[out_slot])
        throw std::runtime_error("mtp-fast: mapped h_next unavailable");
    if (!gpu_copy_f32(g, dv_res, map_hnext_dev[out_slot], HC))
        throw std::runtime_error("mtp-fast: h_next copy failed");
    if (!gpu_compute_sync(g))
        throw std::runtime_error("mtp-fast: compute sync failed");
    out_id = static_cast<int>(*map_tok_host);
    if (device_input) {
        if (hnext_prev_valid && hnext_prev >= 0 && map_hnext_host[hnext_prev]) {
            std::vector<float> hin(map_hnext_host[hnext_prev],
                                   map_hnext_host[hnext_prev] + HC);
            primary_inputs.emplace_back(token_id, std::move(hin));
        } else {
            primary_inputs.emplace_back(token_id, h_in);
        }
    } else {
        primary_inputs.emplace_back(token_id, h_in);
    }
    h_next.assign(map_hnext_host[out_slot], map_hnext_host[out_slot] + HC);
    e.mtp_h = h_next;
    hnext_prev = out_slot;
    hnext_prev_valid = true;
    hnext_cur ^= 1;
    dev_res_valid = true;
    dev_pos++;
    e.mtp_pos = dev_pos;
    ++committed_steps;
    ++steps;
    return out_id;
}

int MtpGpuState::fast_seed_batch(const std::vector<int> & history,
                                 const std::vector<std::vector<float>> & h_hist,
                                 int start, int max_n) {
    if (max_n <= 0) return 0;
    if (!dev_ready) throw std::runtime_error("mtp-gpu device chain unavailable");
    if (fault_mode != 0 || max_n < 8) {
        int done = 0;
        for (; done < max_n; ++done)
            run_fast_kind(history[(size_t)(start + done)],
                          h_hist[(size_t)(start + done)], 0);
        return done;
    }
    if (!ensure_session())
        throw std::runtime_error("mtp-gpu session invalidated: " + session_dead_reason);
    const int H = hidden;
    const int HC = e.hc_dim;
    const int hc = e.cfg.hc;
    const int hc_lr = e.cfg.hc_lr;
    const float eps = e.cfg.rms_eps;
    const int n = std::min(max_n, kSeedCap);
    if (dev_pos != start)
        throw std::runtime_error("mtp-seed-batch: device position mismatch");
    if (static_cast<int>(history.size()) < start + n ||
        static_cast<int>(h_hist.size()) < start + n)
        throw std::runtime_error("mtp-seed-batch: history shorter than chunk");
    if (!dv_seed_eh || !seed_eh_map_host[0])
        throw std::runtime_error("mtp-seed-batch: scratch missing");
    const int slot = seed_eh_slot;
    if (seed_eh_ev[slot]) {
        if (!gpu_event_ready(g, seed_eh_ev[slot]) &&
            !gpu_event_sync(g, seed_eh_ev[slot]))
            throw std::runtime_error("mtp-seed-batch: slot event sync failed");
        gpu_event_release(g, seed_eh_ev[slot]);
        seed_eh_ev[slot] = 0;
    }
    float * eh_host = seed_eh_map_host[slot];
    std::vector<float> emb((size_t)H), en((size_t)H), hn((size_t)HC);
    for (int i = 0; i < n; ++i) {
        const int tok = history[(size_t)(start + i)];
        const std::vector<float> & hi = h_hist[(size_t)(start + i)];
        if (static_cast<int>(hi.size()) != HC)
            throw std::runtime_error("mtp-seed-batch: h_in size mismatch");
        dequantize_row(e.tok_embd->row_ptr((uint64_t)tok), e.tok_embd->type,
                       (size_t)H, emb.data());
        rmsnorm(emb.data(), e.mtp.enorm, H, eps, en.data());
        rmsnorm(hi.data(), e.mtp.hnorm, HC, eps, hn.data());
        float * base = eh_host + (size_t)i * (size_t)hc * 2 * (size_t)H;
        for (int c = 0; c < hc; ++c) {
            std::memcpy(base + (size_t)c * 2 * H, en.data(), (size_t)H * 4);
            std::memcpy(base + (size_t)c * 2 * H + H, hn.data() + (size_t)c * H,
                        (size_t)H * 4);
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int eh_floats = n * hc * 2 * H;
    if (!gpu_copy_f32(g, seed_eh_map_dev[slot], dv_seed_eh, eh_floats))
        throw std::runtime_error("mtp-seed-batch: eh copy failed");
    {
        const uint64_t ev = gpu_compute_marker(g);
        if (!ev) throw std::runtime_error("mtp-seed-batch: marker failed");
        seed_eh_ev[slot] = ev;
        seed_eh_slot = slot ^ 1;
    }
    auto gemm = [&](const Tensor * w, const float * x, float * y, int mm) -> bool {
        const int rows = static_cast<int>(w->rows());
        const int cols = static_cast<int>(w->ne0());
        const void * wdev = e.device_tensor(*w);
        if ((int)w->type == 8 &&
            gpu_prefill_gemm_q8(g, wdev, x, y, dv_seed_ws, kSeedWsFloats,
                                rows, cols, mm))
            return true;
        return gpu_matmul(g, wdev, (int)w->type, rows, cols, mm, x, y);
    };
    const auto & L = e.mtp.layer;
    const Tensor & ehp = *e.mtp.eh_proj;
    if (!gemm(&ehp, dv_seed_eh, dv_seed_res, n * hc))
        throw std::runtime_error("mtp-seed-batch: eh_proj failed");
    auto mix_batch = [&](const auto & w, const float * res_in, float * mixed_out) {
        const Tensor & down = w.down_inject ? *w.down_inject : *w.head_down;
        const Tensor & up = *w.up;
        const float * norm_dev = static_cast<const float *>(
            e.device_host_ptr(w.norm, (size_t)HC * 4));
        bool ok = norm_dev &&
            gpu_prefill_hc_norm_batch_f32(g, res_in, norm_dev, dv_seed_xn, n, hc, H, eps) &&
            gemm(&down, dv_seed_xn, dv_seed_li, n) &&
            gpu_prefill_hc_prepare_batch_f32(g, dv_seed_li, dv_seed_lo, dv_seed_inj,
                                             n, hc_lr, hc, w.down_inject != nullptr) &&
            gemm(&up, dv_seed_lo, dv_seed_gate, n) &&
            gpu_prefill_hc_mix_batch_f32(g, dv_seed_xn, dv_seed_gate, mixed_out,
                                         n, hc, H);
        if (!ok) throw std::runtime_error("mtp-seed-batch: HC mix failed");
    };
    mix_batch(L.hc_attn, dv_seed_res, dv_seed_mixed);
    const int position = dev_pos;
    const Tensor & kw = *L.qsa.wk;
    const Tensor & vw = *L.qsa.wv;
    if (!gemm(&kw, dv_seed_mixed, dv_seed_k, n) ||
        !gemm(&vw, dv_seed_mixed, dv_seed_v, n))
        throw std::runtime_error("mtp-seed-batch: KV projection failed");
    const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                 std::getenv("SI_QSA_DENSE") == nullptr && idim > 0;
    if (indexer_enabled) {
        const Tensor & ikw = *L.qsa.idx_k;
        if (!gemm(&ikw, dv_seed_mixed, dv_seed_ik, n))
            throw std::runtime_error("mtp-seed-batch: indexer K projection failed");
        if (!pools_dev) throw std::runtime_error("mtp-seed-batch: pools missing");
        QsaIdxAppendArgs ap;
        ap.raw_new = dv_seed_ik;
        ap.raw_cache = static_cast<float *>(qd.raw_cache);
        ap.raw_rows = qd.raw_rows;
        ap.pools = static_cast<float *>(pools_dev);
        ap.M = n;
        ap.pos0 = position;
        ap.cap_cells = cap_cells;
        ap.cap_pools = cap_pools;
        ap.idx_dim = idim;
        ap.kpool = kp;
        ap.norm_w = static_cast<const float *>(
            e.device_host_ptr(L.qsa.idx_k_norm, (size_t)idim * 4));
        ap.rope_dim = e.cfg.rope_dim;
        ap.rope_base = e.cfg.rope_base;
        ap.eps = eps;
        if (gpu_qsa_idx_append_pool(g, ap) != QSA_OK)
            throw std::runtime_error("mtp-seed-batch: indexer append failed");
        ++chain->counters().w2_indexer_chunks;
    }
    if (gpu_qsa_k_preprocess_f32(
            g, dv_seed_k,
            static_cast<const float *>(
                e.device_host_ptr(L.qsa.k_norm, (size_t)hd * 4)),
            n, position, nkv, hd, e.cfg.rope_dim, e.cfg.rope_base, eps) != QSA_OK)
        throw std::runtime_error("mtp-seed-batch: k_preprocess failed");
    ++chain->counters().w2_qk_preprocess;
    auto * page_mgr = pm.get();
    const int end_pos = position + n;
    page_mgr->cowTouchPage(sid, position / page_tokens);
    if (page_mgr->appendTokens(sid, end_pos) < 0)
        throw std::runtime_error("mtp-seed-batch: PageManager appendTokens failed");
    if (!page_mgr->waitCopies())
        throw std::runtime_error("mtp-seed-batch: PageManager waitCopies failed");
    const int32_t * bt = refresh_mtp_block_table();
    const W4SplitKvView view = chain->bindSplitKv(page_mgr);
    if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
        throw std::runtime_error("mtp-seed-batch: KV view invalid");
    const int max_logical = page_mgr->config().max_logical_pages;
    QsaKvAppendArgs ka;
    ka.k_new = dv_seed_k;
    ka.v_new = dv_seed_v;
    ka.k_pool = static_cast<float *>(view.k_pool);
    ka.v_pool = static_cast<float *>(view.v_pool);
    ka.block_table = bt;
    ka.M = n;
    ka.pos0 = position;
    ka.page_tokens = view.page_tokens;
    ka.kv_dim = kv_dim;
    ka.n_phys_pages = view.physical_pages;
    ka.n_logical_pages = max_logical;
    ka.page_stride_elems = view.page_stride_elems;
    ka.err_dev = static_cast<int32_t *>(qd.err);
    if (gpu_qsa_kv_append(g, ka) != QSA_OK)
        throw std::runtime_error("mtp-seed-batch: kv_append failed");
    ++chain->counters().w2_kv_append;
    dev_pos += n;
    e.mtp_pos = dev_pos;
    dev_res_valid = false;
    for (int i = 0; i < n; ++i)
        primary_inputs.emplace_back(history[(size_t)(start + i)],
                                    h_hist[(size_t)(start + i)]);
    committed_steps += (uint64_t)n;
    steps += (uint64_t)n;
    return n;
}

}  // namespace si
