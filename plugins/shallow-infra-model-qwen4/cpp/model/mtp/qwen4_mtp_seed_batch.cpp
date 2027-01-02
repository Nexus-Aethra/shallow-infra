// Batched MTP prefix seed (host-mapped or device-residual eh_proj input).
#include "mtp/qwen4_mtp_gpu_internal.hpp"

#include "core/qwen4_tuning.hpp"
#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_qsa_attention.hpp"
#include "gpu/gpu_qsa_indexer.hpp"
#include "gpu/gpu_vec.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <new>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace si {

int MtpGpuState::fast_seed_batch(const std::vector<int> & history,
                                 const std::vector<ResidualRow> & h_hist,
                                 const float * h_res_dev, int start,
                                 int max_n) {
    if (max_n <= 0) return 0;
    if (!dev_ready) throw std::runtime_error("mtp-gpu device chain unavailable");
    if (h_res_dev && (fault_mode != 0 || max_n < 8)) return 0;
    if (fault_mode != 0 || max_n < 8) {
        int done = 0;
        for (; done < max_n; ++done) {
            const ResidualRow & row = h_hist[(size_t)(start + done)];
            if (!row) throw std::runtime_error("mtp-seed-batch: missing residual row");
            run_fast_kind(history[(size_t)(start + done)], *row, 0);
        }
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
    if (dev_pos != start) {
        if (h_res_dev) return 0;  // caller falls back to host seeding
        throw std::runtime_error("mtp-seed-batch: device position mismatch");
    }
    if (static_cast<int>(history.size()) < start + n ||
        static_cast<int>(h_hist.size()) < start + n)
        throw std::runtime_error("mtp-seed-batch: history shorter than chunk");
    if (!dv_seed_eh || !seed_eh_map_host[0] ||
        (h_res_dev && !seed_en_map_host[0]))
        throw std::runtime_error("mtp-seed-batch: scratch missing");
    if (!seed_weights_ready) ensure_seed_weights();
    if (seed_cache_gen != qwen4_tuning_generation()) {
        // Runtime seed tuning changed: drain the streams before dropping the
        // cached weight copies, then rebuild with the new format.
        if (!gpu_compute_sync(g) || !gpu_copy_sync(g))
            throw std::runtime_error("mtp-seed-batch: tuning sync failed");
        release_seed_weights();
        ensure_seed_weights();
    }
    const int slot = seed_eh_slot;
    const auto t_dbg0 = std::chrono::steady_clock::now();
    if (seed_eh_ev[slot]) {
        if (!gpu_event_ready(g, seed_eh_ev[slot]) &&
            !gpu_event_sync(g, seed_eh_ev[slot]))
            throw std::runtime_error("mtp-seed-batch: slot event sync failed");
        gpu_event_release(g, seed_eh_ev[slot]);
        seed_eh_ev[slot] = 0;
    }
    const auto t_dbg_wait = std::chrono::steady_clock::now();
    float * eh_host = seed_eh_map_host[slot];
    const uint8_t * tok_embd_data = e.tok_embd->data;
    const GgufType tok_embd_type = e.tok_embd->type;
    const size_t tok_embd_row_bytes = e.tok_embd->row_bytes();
    std::atomic<bool> h_bad{false};
    const int seed_threads = qwen4_tuning_get().seed_threads;
    (void)seed_threads;
    if (h_res_dev) {
        // Device residual path: only tok_embd dequant + enorm rmsnorm run on
        // host (2 MiB en buffer); hnorm rmsnorm and eh_proj packing run on GPU.
        float * en_host = seed_en_map_host[slot];
#pragma omp parallel num_threads(seed_threads)
        {
            std::vector<float> emb((size_t)H), en((size_t)H);
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                if (h_bad.load(std::memory_order_relaxed)) continue;
                const int tok = history[(size_t)(start + i)];
                if (!h_hist[(size_t)(start + i)] ||
                    static_cast<int>(h_hist[(size_t)(start + i)]->size()) != HC) {
                    h_bad.store(true, std::memory_order_relaxed);
                    continue;
                }
                dequantize_row(tok_embd_data + (uint64_t)tok * tok_embd_row_bytes,
                               tok_embd_type, (size_t)H, emb.data());
                rmsnorm(emb.data(), e.mtp.enorm, H, eps, en.data());
                std::memcpy(en_host + (size_t)i * H, en.data(), (size_t)H * 4);
            }
        }
        if (h_bad.load(std::memory_order_relaxed))
            throw std::runtime_error("mtp-seed-batch: h_in size mismatch");
        std::atomic_thread_fence(std::memory_order_seq_cst);
    } else {
#pragma omp parallel for schedule(static) num_threads(seed_threads)
        for (int i = 0; i < n; ++i) {
            if (h_bad.load(std::memory_order_relaxed)) continue;
            const int tok = history[(size_t)(start + i)];
            const ResidualRow & rowp = h_hist[(size_t)(start + i)];
            if (!rowp || static_cast<int>(rowp->size()) != HC) {
                h_bad.store(true, std::memory_order_relaxed);
                continue;
            }
            const std::vector<float> & hi = *rowp;
            std::vector<float> emb((size_t)H), en((size_t)H), hn((size_t)HC);
            dequantize_row(tok_embd_data + (uint64_t)tok * tok_embd_row_bytes,
                           tok_embd_type, (size_t)H, emb.data());
            rmsnorm(emb.data(), e.mtp.enorm, H, eps, en.data());
            rmsnorm(hi.data(), e.mtp.hnorm, HC, eps, hn.data());
            float * base = eh_host + (size_t)i * (size_t)hc * 2 * (size_t)H;
            for (int c = 0; c < hc; ++c) {
                std::memcpy(base + (size_t)c * 2 * H, en.data(), (size_t)H * 4);
                std::memcpy(base + (size_t)c * 2 * H + H, hn.data() + (size_t)c * H,
                            (size_t)H * 4);
            }
        }
        if (h_bad.load(std::memory_order_relaxed))
            throw std::runtime_error("mtp-seed-batch: h_in size mismatch");
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const auto t_dbg_pack = std::chrono::steady_clock::now();
    if (h_res_dev) {
        if (!gpu_copy_f32(g, seed_en_map_dev[slot], dv_seed_mixed, n * H))
            throw std::runtime_error("mtp-seed-batch: en copy failed");
        if (!gpu_rmsnorm_f32(g, h_res_dev, dv_hnorm_w, dv_seed_xn, n, HC, eps, 0))
            throw std::runtime_error("mtp-seed-batch: hnorm failed");
        if (!gpu_mtp_pack_eh_batch_f32(g, dv_seed_mixed, dv_seed_xn, dv_seed_eh,
                                       n, hc, H))
            throw std::runtime_error("mtp-seed-batch: eh pack failed");
    } else {
        const int eh_floats = n * hc * 2 * H;
        if (!gpu_copy_f32(g, seed_eh_map_dev[slot], dv_seed_eh, eh_floats))
            throw std::runtime_error("mtp-seed-batch: eh copy failed");
    }
    const auto t_dbg_copy = std::chrono::steady_clock::now();
    {
        const uint64_t ev = gpu_compute_marker(g);
        if (!ev) throw std::runtime_error("mtp-seed-batch: marker failed");
        seed_eh_ev[slot] = ev;
        seed_eh_slot = slot ^ 1;
    }
    auto gemm = [&](const Tensor * w, const float * x, float * y, int mm) -> bool {
        const int rows = static_cast<int>(w->rows());
        const int cols = static_cast<int>(w->ne0());
        if (void * cached = seed_weight_bf16(*w)) {
            if (seed_cache_f16)
                return gpu_seed_f16_gemm(g, cached, x, y, rows, cols, mm);
            return gpu_matmul(g, cached, 30, rows, cols, mm, x, y);
        }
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
    if (page_mgr->cowTouchPage(sid, position / page_tokens) == -1)
        throw std::runtime_error("mtp-seed-batch: PageManager cowTouchPage failed");
    if (page_mgr->appendTokens(sid, end_pos) < 0)
        throw std::runtime_error("mtp-seed-batch: PageManager appendTokens failed");
    if (!page_mgr->waitCopies())
        throw std::runtime_error("mtp-seed-batch: PageManager waitCopies failed");
    const uint64_t bt_ev = page_mgr->flushBlockTableAsync(sid, true);
    if (bt_ev && !gpu_event_wait_compute(g, bt_ev))
        throw std::runtime_error("mtp-seed-batch: block table wait failed");
    const int32_t * bt = page_mgr->blockTableDevice(sid);
    if (!bt) throw std::runtime_error("mtp-seed-batch: block table is null");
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
    const auto t_dbg_launch = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        const size_t si = (size_t)(start + i);
        if (!h_hist[si]) throw std::runtime_error("mtp-seed-batch: missing residual row");
        primary_inputs.push_back(MtpReplayInput::borrow(
            history[si], h_hist[si]->data(), h_hist[si]->size()));
    }
    committed_steps += (uint64_t)n;
    steps += (uint64_t)n;
    if (std::getenv("SI_MTP_SEED_LOG")) {
        const auto t_end = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
                     "[seed-batch] n=%d wait=%.2f pack=%.2f copy=%.2f "
                     "launch=%.2f replay=%.2f total=%.2f\n",
                     n, ms(t_dbg0, t_dbg_wait), ms(t_dbg_wait, t_dbg_pack),
                     ms(t_dbg_pack, t_dbg_copy), ms(t_dbg_copy, t_dbg_launch),
                     ms(t_dbg_launch, t_end), ms(t_dbg0, t_end));
    }
    return n;
}

}  // namespace si
