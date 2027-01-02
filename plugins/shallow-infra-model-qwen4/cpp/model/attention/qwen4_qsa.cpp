#include "core/qwen4_impl.hpp"
#include "runtime/qwen4_graph.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    bool Qwen4Engine::Impl::qsa_dump_on() const { return !qsa_dump_dir.empty() && !qsa_dump_pos.empty(); }

void Qwen4Engine::Impl::ensure_qsa_device_temps(const QsaAttentionDims & ad, int cap_cells, int cap_pools,
                                  int idx_dim, int idx_heads, QsaDeviceState & qd,
                                  int raw_rows, const char * pool_name) {
        if (qd.ready) return;
        const auto alloc = [&](size_t bytes) -> void * {
            void * p = pool_name ? gpu_alloc_named(gpu, pool_name, bytes)
                                 : gpu_alloc(gpu, bytes);
            if (!p) throw std::runtime_error("W5 QSA scratch allocation failed");
            return p;
        };
        const size_t q_bytes = static_cast<size_t>(ad.n_heads) * ad.q_head_stride() * sizeof(float);
        const size_t kv_bytes = static_cast<size_t>(ad.n_kv_heads) * ad.head_dim * sizeof(float);
        const size_t idx_q_bytes = static_cast<size_t>(idx_heads) * idx_dim * sizeof(float);
        qd.q = alloc(q_bytes);
        qd.k = alloc(kv_bytes);
        qd.v = alloc(kv_bytes);
        qd.idx_k = alloc(static_cast<size_t>(idx_dim) * sizeof(float));
        qd.idx_q = alloc(idx_q_bytes);
        qd.attn_out = alloc(static_cast<size_t>(ad.n_heads) * ad.head_dim * sizeof(float));
        const int raw_cap = raw_rows > 0 && raw_rows <= cap_cells ? raw_rows : cap_cells;
        qd.raw_rows = raw_rows > 0 && raw_rows <= cap_cells ? raw_rows : 0;
        qd.raw_cache = alloc(static_cast<size_t>(raw_cap) * idx_dim * sizeof(float));
        qd.scores = alloc(static_cast<size_t>(cap_pools) * sizeof(float));
        qd.sel_pools = alloc(static_cast<size_t>(cap_pools) * sizeof(int32_t));
        qd.pools_count = alloc(sizeof(int32_t));
        qd.cells = alloc(static_cast<size_t>(cap_cells) * sizeof(int32_t));
        qd.cells_count = alloc(sizeof(int32_t));
        qd.stats = alloc(3 * sizeof(int64_t));
        qd.err = alloc(sizeof(int32_t));
        qd.part_scratch_bytes = static_cast<size_t>(16) * ad.n_heads *
                                (ad.head_dim + 4) * sizeof(float);
        qd.part_scratch = alloc(qd.part_scratch_bytes);
        const int32_t zero_err = 0;
        if (!gpu_h2d_sync(gpu, qd.err, &zero_err, sizeof(int32_t)))
            throw std::runtime_error("QSA err reset failed");
        qd.ready = true;
    }

    void Qwen4Engine::Impl::qsa_token_boundary_request(std::vector<GpuDownload> & reqs,
                                                       QsaTokenBoundary & b) {
        b.stats.assign(qsa_dev.size() * 3, 0);
        b.err.assign(qsa_dev.size(), 0);
        b.requested.assign(qsa_dev.size(), 0);
        for (size_t idx = 0; idx < qsa_dev.size(); ++idx) {
            const QsaDeviceState & qd = qsa_dev[idx];
            if (!qd.ready) continue;
            b.requested[idx] = 1;
            reqs.push_back(GpuDownload{&b.stats[idx * 3], qd.stats, 3 * sizeof(int64_t)});
            reqs.push_back(GpuDownload{&b.err[idx], qd.err, sizeof(int32_t)});
        }
    }

    void Qwen4Engine::Impl::qsa_token_boundary_finish(int position,
                                                      const QsaTokenBoundary & b) {
        for (size_t il = 0; il < layers.size(); ++il) {
            const LayerW & L = layers[il];
            if (L.recr) continue;
            const size_t idx = (size_t)L.qsa_idx;
            if (idx >= b.requested.size() || !b.requested[idx]) continue;
            if (b.err[idx] != 0)
                throw std::runtime_error("W2 QSA layer " + std::to_string(il) +
                                         " kernel error code=" + std::to_string(b.err[idx]));
            QsaState & st = qsa_states[idx];
            st.idx_queries += static_cast<uint64_t>(b.stats[idx * 3 + 0]);
            st.idx_pools_total += static_cast<uint64_t>(b.stats[idx * 3 + 1]);
            st.idx_selected_cells_total += static_cast<uint64_t>(b.stats[idx * 3 + 2]);
            const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                         std::getenv("SI_QSA_DENSE") == nullptr;
            if (indexer_enabled) {
                const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
                st.idx_pools_available_total +=
                    static_cast<uint64_t>((position + 1) / kp);
            }
        }
    }

    std::vector<float> Qwen4Engine::Impl::qsa_forward_w2(const LayerW & L, QsaState & st, int position, int il,
                                                        const float * x_override,
                                                        float ** out_dev) {
        if (out_dev && dump_enabled)
            throw std::runtime_error("W2 QSA out_dev not supported with dumps");
        if (!runtime_ || !chain || !runtime_->sessions() || !runtime_->pageManagerForLayer(il))
            throw std::runtime_error("W4 PageManager/SessionManager is unavailable for QSA");
        const int hd = cfg.head_dim;
        const int nq = cfg.n_heads;
        const int nkv = cfg.n_kv_heads;
        const int kv_dim = nkv * hd;
        const int q_dim = nq * hd;
        const int idim = cfg.indexer_head_dim;
        const int inh = cfg.indexer_heads;
        const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;

        const bool gbody = qwen4_graph_body_active();
        auto * pm = runtime_->pageManagerForLayer(il);
        const int sid = runtime_->sessionId();
        // In an MTP tentative transaction, W2 is about to overwrite the tail
        // page that may already contain accepted-prefix KV.  COW it before the
        // append/kernel write; outside a transaction this is a cheap no-op.
        // Graph capture/replay performs these host PageManager steps in its
        // prepass and binds fixed block-table/KV pointers inside the body.
        const int page_tokens = pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
        const int32_t * bt = nullptr;
        W4SplitKvView view;
        if (!gbody) {
            if (pm->cowTouchPage(sid, position / page_tokens) == -1)
                throw std::runtime_error("W4 PageManager cowTouchPage failed");
            if (pm->appendTokens(sid, position + 1) < 0)
                throw std::runtime_error("W4 PageManager appendTokens failed");
            if (!pm->drainCopiesOnComputeStream())
                throw std::runtime_error("W4 PageManager non-blocking copy fence failed");
            const uint64_t bt_event = pm->flushBlockTableAsync(sid, /*only_dirty=*/true);
            if (bt_event && !gpu_event_wait_compute(gpu, bt_event))
                throw std::runtime_error("W4 block table event wait failed");
            bt = pm->blockTableDevice(sid);
            if (!bt) throw std::runtime_error("W4 block table device pointer is null");
            view = chain->bindSplitKv(pm);
        } else {
            bt = qwen4_graph_body_bt(il);
            const W4SplitKvView * bv = qwen4_graph_body_kv(il);
            if (!bt || !bv)
                throw std::runtime_error("W4 graph body block table/KV view missing");
            view = *bv;
        }
        if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
            throw std::runtime_error("W4 PageManager KV pool view is invalid");
        const int max_logical = pm->config().max_logical_pages;
        const int cap_cells = max_logical * view.page_tokens;
        const int cap_pools = (cap_cells + kp - 1) / kp;

        QsaAttentionDims ad;
        ad.n_heads = nq;
        ad.n_kv_heads = nkv;
        ad.head_dim = hd;
        ad.page_tokens = view.page_tokens;
        ad.rope_dim = cfg.rope_dim;
        ad.rope_base = cfg.rope_base;
        ad.rms_eps = cfg.rms_eps;
        ad.output_gate = true;
        QsaDeviceState & qd = qsa_dev[(size_t)L.qsa_idx];
        // raw_cache only needs the recent kpool blocks for pooling; keep a
        // small ring (512 rows rounded to a kpool multiple, enough for a
        // 256-token prefill chunk plus kpool in a single indexer call) when
        // it is smaller than the context-sized legacy buffer.
        int ring_rows = 0;
        if (kp > 0 && kp <= 512) {
            const int rr = (512 / kp) * kp;
            if (rr >= kp && rr < cap_cells) ring_rows = rr;
        }
        ensure_qsa_device_temps(ad, cap_cells, cap_pools, idim, inh, qd, ring_rows);

        // Device-resident projections: the layer activation is uploaded ONCE,
        // and the Q/K/V (plus indexer) projections write straight into the W2
        // device buffers.  No per-projection host staging, no intermediate
        // syncs: everything below is enqueued on the compute stream in order.
        const float * x_act = x_override;
        if (!x_act) {
            if (!chain->uploadActivationAsync(cur_.data(), (size_t)cfg.hidden))
                throw std::runtime_error("W2 QSA activation upload failed");
            x_act = chain->resident(GpuChainRunner::kSlotActivationInput,
                                    (size_t)cfg.hidden);
        }
        if (!x_act) throw std::runtime_error("W2 QSA activation slot unavailable");
        {
            const Tensor & qw = *L.qsa.wq;
            const Tensor & kw = *L.qsa.wk;
            const Tensor & vw = *L.qsa.wv;
            const size_t q_cap = static_cast<size_t>(nq) * ad.q_head_stride();
            const size_t kv_cap = static_cast<size_t>(kv_dim);
            if ((size_t)qw.rows() > q_cap || (size_t)kw.rows() > kv_cap ||
                (size_t)vw.rows() > kv_cap ||
                qw.ne0() != (uint64_t)cfg.hidden || kw.ne0() != (uint64_t)cfg.hidden ||
                vw.ne0() != (uint64_t)cfg.hidden)
                throw std::runtime_error("W2 QSA Q/K/V projection shape mismatch");
            if (!chain->matvecDev(device_tensor(qw), qw.type, qw.rows(), qw.ne0(), x_act,
                                  static_cast<float *>(qd.q)) ||
                !chain->matvecDev(device_tensor(kw), kw.type, kw.rows(), kw.ne0(), x_act,
                                  static_cast<float *>(qd.k)) ||
                !chain->matvecDev(device_tensor(vw), vw.type, vw.rows(), vw.ne0(), x_act,
                                  static_cast<float *>(qd.v)))
                throw std::runtime_error("W2 QSA Q/K/V projection failed");
        }

        const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                     std::getenv("SI_QSA_DENSE") == nullptr;
        // The projected indexer takes its dense fast path while the complete
        // prefix fits the selected-cell budget; in that mode it emits cells
        // directly and does not score sparse pools.
        const bool sparse_pool_selection =
            indexer_enabled && (position + 1) > cfg.indexer_top_k;
        gpu_qsa_idx_stats_zero(gpu, static_cast<int64_t *>(qd.stats));
        if (indexer_enabled) {
            const Tensor & ikw = *L.qsa.idx_k;
            const Tensor & iqw = *L.qsa.idx_q;
            if ((size_t)ikw.rows() > (size_t)idim ||
                (size_t)iqw.rows() > (size_t)inh * idim ||
                ikw.ne0() != (uint64_t)cfg.hidden || iqw.ne0() != (uint64_t)cfg.hidden)
                throw std::runtime_error("W2 QSA indexer projection shape mismatch");
            if (!chain->matvecDev(device_tensor(ikw), ikw.type, ikw.rows(), ikw.ne0(), x_act,
                                  static_cast<float *>(qd.idx_k)) ||
                !chain->matvecDev(device_tensor(iqw), iqw.type, iqw.rows(), iqw.ne0(), x_act,
                                  static_cast<float *>(qd.idx_q)))
                throw std::runtime_error("W2 QSA indexer projection failed");

            void * w4_pools = runtime_->sessions()->qsaIndexerPoolsDev(sid, il);
            if (!w4_pools) throw std::runtime_error("W4 QSA indexer pools are not allocated");
            QsaIndexerForwardArgs ia;
            ia.k_proj = static_cast<const float *>(qd.idx_k);
            ia.q_proj = static_cast<float *>(qd.idx_q);
            ia.raw_cache = static_cast<float *>(qd.raw_cache);
            ia.raw_rows = qd.raw_rows;
            ia.pools = static_cast<float *>(w4_pools);
            ia.cap_cells = cap_cells;
            ia.cap_pools = cap_pools;
            ia.idx_k_norm_w = static_cast<const float *>(
                chain->constant(L.qsa.idx_k_norm, static_cast<size_t>(idim) * sizeof(float)));
            ia.idx_q_norm_w = static_cast<const float *>(
                chain->constant(L.qsa.idx_q_norm, static_cast<size_t>(idim) * sizeof(float)));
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
            ia.dims.top_k_cells = cfg.indexer_top_k;
            ia.dims.rope_dim = cfg.rope_dim;
            ia.dims.rope_base = cfg.rope_base;
            ia.dims.rms_eps = cfg.rms_eps;
            ia.n_pool_stride = cap_pools;
            ia.pools_stride = cap_pools;
            ia.cells_stride = cap_cells;
            ia.indexer_enabled = true;
            const int rc = gpu_qsa_indexer_forward_projected(gpu, ia);
            if (rc != QSA_OK) throw std::runtime_error("W2 indexer forward rc=" + std::to_string(rc));
            ++chain->counters().w2_indexer_chunks;
            if (!gbody) {
                if (sparse_pool_selection) ++st.idx_sparse_select_queries;
                else ++st.idx_dense_fast_queries;
            }
        } else {
            if (!gbody) ++st.idx_dense_fast_queries;
            const int rc = gpu_qsa_idx_dense_cells(
                gpu, static_cast<int32_t *>(qd.cells),
                static_cast<int32_t *>(qd.cells_count),
                static_cast<int64_t *>(qd.stats), 1, position, cap_cells, cap_cells);
            if (rc != QSA_OK) throw std::runtime_error("W2 dense cell generation failed");
        }

        QsaQkPreprocessArgs pa;
        pa.q = static_cast<float *>(qd.q);
        pa.k = static_cast<float *>(qd.k);
        pa.q_norm_w = static_cast<const float *>(
            chain->constant(L.qsa.q_norm, static_cast<size_t>(hd) * sizeof(float)));
        pa.k_norm_w = static_cast<const float *>(
            chain->constant(L.qsa.k_norm, static_cast<size_t>(hd) * sizeof(float)));
        pa.M = 1;
        pa.pos0 = position;
        pa.n_heads = nq;
        pa.n_kv_heads = nkv;
        pa.head_dim = hd;
        pa.has_gate = true;
        pa.rope_dim = cfg.rope_dim;
        pa.rope_base = cfg.rope_base;
        pa.eps = cfg.rms_eps;
        if (gpu_qsa_qk_preprocess(gpu, pa) != QSA_OK)
            throw std::runtime_error("W2 qk_preprocess failed");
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
        ka.kv_elem_bytes = pm->config().kv_elem_bytes;
        if (gpu_qsa_kv_append(gpu, ka) != QSA_OK)
            throw std::runtime_error("W2 kv_append failed");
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
        aa.kv_elem_bytes = pm->config().kv_elem_bytes;
        aa.part_scratch = qd.part_scratch;
        aa.part_scratch_bytes = qd.part_scratch_bytes;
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
        if (gpu_qsa_attention(gpu, aa) != QSA_OK)
            throw std::runtime_error("W2 attention launch failed");
        ++chain->counters().w2_attention;

        // Output projection reads the device-resident attention output.
        const Tensor & ow = *L.qsa.wo;
        float * out_dev_ptr = chain->resident(GpuChainRunner::kSlotOutputStaging,
                                              (size_t)cfg.hidden);
        if (!out_dev_ptr || (size_t)ow.rows() > (size_t)cfg.hidden ||
            ow.ne0() != (uint64_t)q_dim)
            throw std::runtime_error("W2 QSA output projection shape mismatch");
        if (!chain->matvecDev(device_tensor(ow), ow.type, ow.rows(), ow.ne0(),
                              static_cast<const float *>(qd.attn_out), out_dev_ptr))
            throw std::runtime_error("W2 QSA output projection failed");

        // W2 attention keeps KV in the paged device pool; the legacy host
        // k_cache/v_cache mirror is never read on this path, so only track
        // the logical prefix length (host mirror vectors stay empty).
        if (!gbody) st.w2_kv_pos = static_cast<int64_t>(position) + 1;

        // dev_act: hand the device-resident projected output straight to the
        // HC combine kernel and skip the per-layer boundary sync. Kernel error
        // codes and indexer stats are read back once at the token boundary.
        if (out_dev) {
            *out_dev = out_dev_ptr;
            return {};
        }

        // Legacy host-boundary path: ONE boundary sync downloads the error
        // code, the W7-09 indexer stats readback, and the projected layer
        // output.
        int64_t indexer_stats[3] = {0, 0, 0};
        std::vector<float> out((size_t)cfg.hidden, 0.0f);
        int32_t err_code = 0;
        const GpuDownload reqs[3] = {
            {&err_code, qd.err, sizeof(int32_t)},
            {indexer_stats, qd.stats, sizeof(indexer_stats)},
            {out.data(), out_dev_ptr, static_cast<size_t>(cfg.hidden) * sizeof(float)},
        };
        if (!chain->downloadSync(reqs, 3))
            throw std::runtime_error("W2 QSA boundary sync failed");
        if (err_code != 0)
            throw std::runtime_error("W2 QSA kernel error code=" + std::to_string(err_code));
        st.idx_queries += static_cast<uint64_t>(indexer_stats[0]);
        st.idx_pools_total += static_cast<uint64_t>(indexer_stats[1]);
        st.idx_selected_cells_total += static_cast<uint64_t>(indexer_stats[2]);
        if (indexer_enabled) {
            // append_pool creates one pool for each complete kp-token block.
            // The dense fast path returns before the select kernel writes
            // pools_count, so derive the observed pool count from the same
            // deterministic block geometry instead of reading an uninitialized
            // device scratch word.
            const uint64_t pools_available =
                static_cast<uint64_t>((position + 1) / kp);
            st.idx_pools_available_total += pools_available;
        }
        return out;
    }

    std::vector<float> Qwen4Engine::Impl::qsa_forward(const LayerW & L, QsaState & st, int position, int il,
                                                     const float * x_override,
                                                     float ** out_dev) {
        const int hd = cfg.head_dim;
        const int nq = cfg.n_heads;
        const int nkv = cfg.n_kv_heads;
        const int kv_dim = nkv * hd;
        const int q_dim = nq * hd;
        // W2/PageManager wiring is for trunk attention layers.  The private
        // blk.40 MTP QSA cache (il == n_layers) remains on the reference CPU
        // path; target verification below still runs through the trunk GPU
        // chain and its W4 tentative transactions.  The trunk path keeps the
        // whole layer device-resident (projections write into W2 buffers).
        const bool trunk_w2 = runtime_ && chain && il >= 0 && il < cfg.n_layer &&
                              runtime_->pageManagerForLayer(il) != nullptr;
        if (trunk_w2) {
            // The device-resident path never maintains the host k_cache /
            // v_cache mirror; validate the logical prefix position instead.
            const bool pos_ok = (st.w2_kv_pos >= 0)
                ? (st.w2_kv_pos == position)
                : ((int)(st.k_cache.size() / (size_t)kv_dim) == position);
            if (!pos_ok)
                throw std::runtime_error("QSA KV cache out of sync with position");
            return qsa_forward_w2(L, st, position, il, x_override, out_dev);
        }
        if ((int)(st.k_cache.size() / (size_t)kv_dim) != position) {
            throw std::runtime_error("QSA KV cache out of sync with position");
        }
        if (x_override || out_dev)
            throw std::runtime_error("QSA x_override/out_dev requires trunk W2 page-managed path");
        std::vector<float> qpacked((size_t)(q_dim * 2));
        std::vector<float> kcur((size_t)kv_dim);
        std::vector<float> vcur((size_t)kv_dim);
        matvec(*L.qsa.wq, cur_.data(), qpacked.data());
        matvec(*L.qsa.wk, cur_.data(), kcur.data());
        matvec(*L.qsa.wv, cur_.data(), vcur.data());

        for (int h = 0; h < nq; ++h) {
            float * q = qpacked.data() + (size_t)h * (2 * hd);
            rmsnorm_inplace(q, L.qsa.q_norm, hd, cfg.rms_eps);
            rope_partial(q, hd, position, cfg.rope_dim, cfg.rope_base);
        }
        for (int h = 0; h < nkv; ++h) {
            float * k = kcur.data() + (size_t)h * hd;
            rmsnorm_inplace(k, L.qsa.k_norm, hd, cfg.rms_eps);
            rope_partial(k, hd, position, cfg.rope_dim, cfg.rope_base);
        }
        st.k_cache.insert(st.k_cache.end(), kcur.begin(), kcur.end());
        st.v_cache.insert(st.v_cache.end(), vcur.begin(), vcur.end());
        const int n = position + 1;

        // ---- QSA block indexer: score compressed blocks and select cells ----
        // At n <= indexer_top_k every complete block is selected and the cell
        // list is exactly 0..n-1, so this is numerically the old dense path.
        std::vector<int> cells;
        const bool idx_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                 std::getenv("SI_QSA_DENSE") == nullptr;
        if (idx_enabled) {
            const int idim = cfg.indexer_head_dim;
            const int inh = cfg.indexer_heads;
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            std::vector<float> ik((size_t)idim);
            matvec(*L.qsa.idx_k, cur_.data(), ik.data());
            st.idx_raw.insert(st.idx_raw.end(), ik.begin(), ik.end());
            // A block becomes poolable once kp raw keys are present.
            if (n % kp == 0) {
                std::vector<float> pooled((size_t)idim);
                const size_t base = (size_t)(n - kp) * (size_t)idim;
                pool_index_block(st.idx_raw.data() + base, kp, idim,
                                 L.qsa.idx_k_norm, n - kp,
                                 cfg.rope_dim, cfg.rope_base, cfg.rms_eps,
                                 pooled.data());
                st.idx_pools.insert(st.idx_pools.end(), pooled.begin(), pooled.end());
            }
            const int n_pool = n / kp;
            std::vector<float> iq((size_t)inh * (size_t)idim);
            matvec(*L.qsa.idx_q, cur_.data(), iq.data());
            for (int h = 0; h < inh; ++h) {
                float * qh = iq.data() + (size_t)h * idim;
                idx_rmsnorm(qh, L.qsa.idx_q_norm, idim, cfg.rms_eps);
                idx_rope(qh, idim, position, cfg.rope_dim, cfg.rope_base);
            }
            std::vector<float> scores;
            const float iscale = 1.0f / std::sqrt(float(idim));
            score_index_pools(iq.data(), inh, idim, st.idx_pools.data(), n_pool,
                             iscale, scores);
            const int topk_cells = qsa_topk_override > 0 ? qsa_topk_override : cfg.indexer_top_k;
            const int n_top = std::min(n_pool, topk_cells / kp);
            std::vector<int> pools = select_top_pools(scores, n_top);
            cells = build_selected_cells(n, kp, pools);
            ++st.idx_queries;
            st.idx_pools_total += (uint64_t)n_pool;
            st.idx_selected_cells_total += (uint64_t)cells.size();

            if (qsa_dump_on() && il < cfg.n_layer && qsa_dump_pos.count(position)) {
                const std::string base = qsa_dump_dir + "/qsa_p" +
                                         std::to_string(position) + "_L" + std::to_string(il) + "_";
                auto wrf = [&](const std::string & suf, const float * d, size_t cnt) {
                    FILE * f = std::fopen((base + suf).c_str(), "wb");
                    if (f) { std::fwrite(d, sizeof(float), cnt, f); std::fclose(f); }
                };
                auto wri = [&](const std::string & suf, const int * d, size_t cnt) {
                    FILE * f = std::fopen((base + suf).c_str(), "wb");
                    if (f) { std::fwrite(d, sizeof(int), cnt, f); std::fclose(f); }
                };
                wrf("q.f32", iq.data(), iq.size());
                wrf("pools_all.f32", st.idx_pools.data(), (size_t)n_pool * idim);
                wrf("scores.f32", scores.data(), scores.size());
                wri("pools_sel.i32", pools.data(), pools.size());
                wri("cells.i32", cells.data(), cells.size());
            }
        } else {
            cells.resize((size_t)n);
            std::iota(cells.begin(), cells.end(), 0);
        }

        std::vector<float> attn((size_t)q_dim, 0.0f);
        const float scale = 1.0f / std::sqrt(float(hd));
        const int group = nq / nkv;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < nq; ++h) {
            const int kvh = h / group;
            const float * q = qpacked.data() + (size_t)h * (2 * hd);
            float * outh = attn.data() + (size_t)h * hd;
            // Gate is applied with the engine's original fast sigmoid to keep
            // the <=2048 path bit-identical to the validated dense kernel.
            attend_head_sparse(q, st.k_cache.data(), st.v_cache.data(), kv_dim, kvh,
                               cells, hd, scale, nullptr, outh);
            const float * g = q + hd;
            for (int d = 0; d < hd; ++d) outh[d] *= sigmoidf_fast(g[d]);
        }
        dump("kqv_out", il, attn.data(), attn.size());
        std::vector<float> out((size_t)cfg.hidden);
        matvec(*L.qsa.wo, attn.data(), out.data());
        dump("linear_attn_out", il, out.data(), out.size());
        return out;
    }

} // namespace si
