// MTP GPU adapter — W2 paged QSA attention + block indexer step.
// Mirrors Impl::qsa_forward_w2 (engine/qwen4_qsa.cpp) with the adapter-private
// PageManager and QsaDeviceState; the indexer pools may be the SessionManager
// MTP slot or a private scratch allocation.
#include "mtp/qwen4_mtp_gpu_internal.hpp"

namespace si {

std::vector<float> MtpGpuState::qsa_gpu() {
    const int position = dev_pos;
    auto * page_mgr = pm.get();

    // Outside the trunk target-verify transaction this is a cheap no-op; the
    // private MTP PM is never attached to SessionManager tentative COW.
    if (page_mgr->cowTouchPage(sid, position / page_tokens) == -1)
        throw std::runtime_error("mtp PageManager cowTouchPage failed");
    if (page_mgr->appendTokens(sid, position + 1) < 0)
        throw std::runtime_error("mtp PageManager appendTokens failed");
    if (!page_mgr->waitCopies())
        throw std::runtime_error("mtp PageManager copy completion failed");
    const uint64_t bt_event = page_mgr->flushBlockTableAsync(sid);
    if (bt_event && !gpu_event_wait_compute(g, bt_event))
        throw std::runtime_error("mtp block table event wait failed");
    const int32_t * bt = page_mgr->blockTableDevice(sid);
    if (!bt) throw std::runtime_error("mtp block table device pointer is null");

    const W4SplitKvView view = chain->bindSplitKv(page_mgr);
    if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
        throw std::runtime_error("mtp PageManager KV pool view is invalid");
    const int max_logical = page_mgr->config().max_logical_pages;

    QsaAttentionDims ad;
    ad.n_heads = nq;
    ad.n_kv_heads = nkv;
    ad.head_dim = hd;
    ad.page_tokens = view.page_tokens;
    ad.rope_dim = e.cfg.rope_dim;
    ad.rope_base = e.cfg.rope_base;
    ad.rms_eps = e.cfg.rms_eps;
    ad.output_gate = true;
    e.ensure_qsa_device_temps(ad, cap_cells, cap_pools, idim, inh, qd, 0,
                              vram_pool::mtpScratch());

    // ---- Q/K/V projections (W1 device GEMV) ----
    std::vector<float> qpacked((size_t)q_dim * 2);
    std::vector<float> kcur((size_t)kv_dim);
    std::vector<float> vcur((size_t)kv_dim);
    const Tensor & qw = *e.mtp.layer.qsa.wq;
    const Tensor & kw = *e.mtp.layer.qsa.wk;
    const Tensor & vw = *e.mtp.layer.qsa.wv;
    if (!chain->matvec(e.device_tensor(qw), qw.type, qw.rows(), qw.ne0(), e.cur_.data(),
                       qpacked.data()) ||
        !chain->matvec(e.device_tensor(kw), kw.type, kw.rows(), kw.ne0(), e.cur_.data(),
                       kcur.data()) ||
        !chain->matvec(e.device_tensor(vw), vw.type, vw.rows(), vw.ne0(), e.cur_.data(),
                       vcur.data()))
        throw std::runtime_error("mtp W2 Q/K/V projection failed");

    if (!gpu_h2d_sync(g, qd.q, qpacked.data(), qpacked.size() * sizeof(float)) ||
        !gpu_h2d_sync(g, qd.k, kcur.data(), kcur.size() * sizeof(float)) ||
        !gpu_h2d_sync(g, qd.v, vcur.data(), vcur.size() * sizeof(float)))
        throw std::runtime_error("mtp W2 Q/K/V upload failed");

    const bool indexer_enabled = e.mtp.layer.qsa.idx_q && e.mtp.layer.qsa.idx_k &&
                                 std::getenv("SI_QSA_DENSE") == nullptr && idim > 0;
    if (indexer_enabled) {
        std::vector<float> ik((size_t)idim);
        std::vector<float> iq((size_t)inh * idim);
        const Tensor & ikw = *e.mtp.layer.qsa.idx_k;
        const Tensor & iqw = *e.mtp.layer.qsa.idx_q;
        if (!chain->matvec(e.device_tensor(ikw), ikw.type, ikw.rows(), ikw.ne0(),
                           e.cur_.data(), ik.data()) ||
            !chain->matvec(e.device_tensor(iqw), iqw.type, iqw.rows(), iqw.ne0(),
                           e.cur_.data(), iq.data()))
            throw std::runtime_error("mtp W2 indexer projection failed");
        if (!gpu_h2d_sync(g, qd.idx_k, ik.data(), ik.size() * sizeof(float)) ||
            !gpu_h2d_sync(g, qd.idx_q, iq.data(), iq.size() * sizeof(float)))
            throw std::runtime_error("mtp W2 indexer input upload failed");
        if (!pools_dev) throw std::runtime_error("mtp indexer pools are unavailable");
        gpu_qsa_idx_stats_zero(g, static_cast<int64_t *>(qd.stats));

        const int topk_cells =
            e.qsa_topk_override > 0 ? e.qsa_topk_override : e.cfg.indexer_top_k;
        QsaIndexerForwardArgs ia;
        ia.k_proj = static_cast<const float *>(qd.idx_k);
        ia.q_proj = static_cast<float *>(qd.idx_q);
        ia.raw_cache = static_cast<float *>(qd.raw_cache);
        ia.pools = static_cast<float *>(pools_dev);
        ia.cap_cells = cap_cells;
        ia.cap_pools = cap_pools;
        ia.idx_k_norm_w = static_cast<const float *>(
            e.device_host_ptr(e.mtp.layer.qsa.idx_k_norm, (size_t)idim * sizeof(float)));
        ia.idx_q_norm_w = static_cast<const float *>(
            e.device_host_ptr(e.mtp.layer.qsa.idx_q_norm, (size_t)idim * sizeof(float)));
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
        ia.dims.rms_eps = e.cfg.rms_eps;
        ia.n_pool_stride = cap_pools;
        ia.pools_stride = cap_pools;
        ia.cells_stride = cap_cells;
        ia.indexer_enabled = true;
        const int rc = gpu_qsa_indexer_forward_projected(g, ia);
        if (rc != QSA_OK)
            throw std::runtime_error("mtp W2 indexer forward rc=" + std::to_string(rc));
        ++chain->counters().w2_indexer_chunks;
    } else {
        const int rc = gpu_qsa_idx_dense_cells(
            g, static_cast<int32_t *>(qd.cells), static_cast<int32_t *>(qd.cells_count),
            static_cast<int64_t *>(qd.stats), 1, position, cap_cells, cap_cells);
        if (rc != QSA_OK) throw std::runtime_error("mtp W2 dense cell generation failed");
    }

    QsaQkPreprocessArgs pa;
    pa.q = static_cast<float *>(qd.q);
    pa.k = static_cast<float *>(qd.k);
    pa.q_norm_w = static_cast<const float *>(
        e.device_host_ptr(e.mtp.layer.qsa.q_norm, (size_t)hd * sizeof(float)));
    pa.k_norm_w = static_cast<const float *>(
        e.device_host_ptr(e.mtp.layer.qsa.k_norm, (size_t)hd * sizeof(float)));
    pa.M = 1;
    pa.pos0 = position;
    pa.n_heads = nq;
    pa.n_kv_heads = nkv;
    pa.head_dim = hd;
    pa.has_gate = true;
    pa.rope_dim = e.cfg.rope_dim;
    pa.rope_base = e.cfg.rope_base;
    pa.eps = e.cfg.rms_eps;
    if (gpu_qsa_qk_preprocess(g, pa) != QSA_OK)
        throw std::runtime_error("mtp W2 qk_preprocess failed");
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
        throw std::runtime_error("mtp W2 kv_append failed");
    ++chain->counters().w2_kv_append;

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
        throw std::runtime_error("mtp W2 attention launch failed");
    ++chain->counters().w2_attention;
    if (!gpu_compute_sync(g)) throw std::runtime_error("mtp W2 attention sync failed");

    int32_t err_code = 0;
    if (!gpu_d2h_sync(g, &err_code, qd.err, sizeof(int32_t)) || err_code != 0)
        throw std::runtime_error("mtp W2 kernel error code=" + std::to_string(err_code));

    std::vector<float> attn((size_t)q_dim, 0.0f);
    if (!gpu_d2h_sync(g, attn.data(), qd.attn_out, attn.size() * sizeof(float)))
        throw std::runtime_error("mtp W2 attention output download failed");

    const Tensor & ow = *e.mtp.layer.qsa.wo;
    std::vector<float> out((size_t)hidden, 0.0f);
    if (!chain->matvec(e.device_tensor(ow), ow.type, ow.rows(), ow.ne0(), attn.data(),
                       out.data()))
        throw std::runtime_error("mtp W2 output projection failed");
    ++chain->counters().w1_matvec;
    return out;
}

}  // namespace si
