// Batched target verification primitive for MTP speculative decoding.
//
// Runs M candidate tokens (typically M = D+1) through one batched pass of the
// existing GDN/QSA/MoE/HC/PLE kernels, reusing the same arithmetic as the
// batched prefill path but with a small persistent device scratch.  The
// caller owns the target state transaction: on the device-activation path the
// SessionManager tentative COW snapshot plus PageManager COW are opened before
// run() and either committed/rolled back afterwards by TargetTxn.
#include "core/qwen4_impl.hpp"
#include "prefill/qwen4_prefill_util.hpp"
#include "mtp/qwen4_mtp_verify_internal.hpp"

#include "expert/expert_cache.hpp"
#include "gpu/gpu.hpp"
#include "gpu/gpu_gdn.hpp"
#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_ple.hpp"
#include "gpu/gpu_qsa_attention.hpp"
#include "gpu/gpu_qsa_indexer.hpp"
#include "gpu/gpu_runner.hpp"
#include "gpu/gpu_vec.hpp"
#include "session/page_manager.hpp"
#include "session/session_state.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace si {


void Qwen4Engine::Impl::mtp_verify_alloc_scratch(MtpVerifyScratch & s, int cap_m) {
    Qwen4Engine::Impl & e = *this;
    const Qwen4Config & cfg = e.cfg;
    s.gpu = e.gpu;
    s.cap_m = cap_m;
    s.hidden = cfg.hidden;
    s.hc = cfg.hc;
    s.hc_lr = cfg.hc_lr;
    s.hc_dim = e.hc_dim;
    s.n_heads = cfg.n_heads;
    s.n_kv_heads = cfg.n_kv_heads;
    s.head_dim = cfg.head_dim;
    s.kv_dim = cfg.n_kv_heads * cfg.head_dim;
    s.q_dim = cfg.n_heads * cfg.head_dim;
    s.q_row = s.q_dim * 2;  // output_gate=true -> packed q|gate
    s.n_exp = cfg.n_experts;
    s.topk = cfg.n_experts_used;
    s.expert_ff = cfg.expert_ff;
    s.idim = cfg.indexer_head_dim;
    s.inh = cfg.indexer_heads;
    s.indexer_top_k = cfg.indexer_top_k;
    s.vocab = static_cast<int>(e.output_weight->rows());
    s.ple_dim = cfg.ple_heads * cfg.ple_head_dim;
    s.has_ple = cfg.ple_layer >= 0 && cfg.ple_layer < cfg.n_layer &&
                e.ple_table && s.ple_dim > 0 && !e.ple_multipliers.empty();
    s.gdims = make_gdn_dims(e.runtime_->spec().recurrent);
    s.gdn_qw = gdn_qkvz_width(s.gdims);
    s.gdn_ch = ::si::gdn_conv_channels(s.gdims);
    s.gdn_gw = gdn_gated_width(s.gdims);
    s.max_qkvz_rows = s.gdn_qw;
    s.max_ba_rows = 2 * s.gdims.n_v_heads;
    s.max_qsa_cap_pools = 1;
    s.max_qsa_cells_stride = 1;

    // Validate the same batched-path tensor geometry/quant contract as the
    // prefill runner; unsupported shapes fail cleanly before any state change.
    for (int il = 0; il < cfg.n_layer; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (!L.hc_attn.norm || !L.hc_ffn.norm ||
            !pfutil::q8_type(L.hc_attn.up) || !pfutil::q8_type(L.hc_ffn.up))
            throw std::runtime_error("MTP verify: HC weights unsupported");
        const Tensor * ad = L.hc_attn.down_inject ? L.hc_attn.down_inject : L.hc_attn.head_down;
        const Tensor * fd = L.hc_ffn.down_inject ? L.hc_ffn.down_inject : L.hc_ffn.head_down;
        if (!pfutil::q8_type(ad) || !pfutil::q8_type(fd) || ad->ne0() != (uint64_t)s.hc_dim ||
            fd->ne0() != (uint64_t)s.hc_dim)
            throw std::runtime_error("MTP verify: HC down weights unsupported");
        if (!pfutil::q8_type(L.moe.gate_shexp) || !pfutil::q8_type(L.moe.up_shexp) ||
            !pfutil::q8_type(L.moe.down_shexp) || !L.moe.router || !L.moe.shexp_gate_inp ||
            L.moe.gate_shexp->ne0() != (uint64_t)s.hidden ||
            L.moe.down_shexp->ne0() != (uint64_t)s.expert_ff ||
            L.moe.down_shexp->rows() != (uint64_t)s.hidden)
            throw std::runtime_error("MTP verify: shared expert weights unsupported");
        if (L.recr) {
            if (!pfutil::q8_type(L.gdn.qkv_gate) || !pfutil::q8_type(L.gdn.beta_alpha) ||
                !pfutil::q8_type(L.gdn.ssm_out) || !L.gdn.conv_weight ||
                !L.gdn.dt_bias || !L.gdn.ssm_a || !L.gdn.ssm_norm ||
                L.gdn.qkv_gate->ne0() != (uint64_t)s.hidden ||
                L.gdn.beta_alpha->ne0() != (uint64_t)s.hidden ||
                L.gdn.ssm_out->ne0() != (uint64_t)s.gdn_gw ||
                L.gdn.ssm_out->rows() != (uint64_t)s.hidden)
                throw std::runtime_error("MTP verify: GDN weights unsupported");
            s.max_qkvz_rows = std::max(s.max_qkvz_rows, (int)L.gdn.qkv_gate->rows());
            s.max_ba_rows = std::max(s.max_ba_rows, (int)L.gdn.beta_alpha->rows());
        } else {
            if (!pfutil::q8_type(L.qsa.wq) || !pfutil::q8_type(L.qsa.wk) ||
                !pfutil::q8_type(L.qsa.wv) || !pfutil::q8_type(L.qsa.wo) ||
                !L.qsa.q_norm || !L.qsa.k_norm ||
                (int)L.qsa.wq->rows() != s.q_row ||
                L.qsa.wq->ne0() != (uint64_t)s.hidden ||
                (int)L.qsa.wk->rows() != s.kv_dim ||
                (int)L.qsa.wv->rows() != s.kv_dim ||
                L.qsa.wo->ne0() != (uint64_t)s.q_dim ||
                L.qsa.wo->rows() != (uint64_t)s.hidden)
                throw std::runtime_error("MTP verify: QSA weights unsupported");
            auto * pm = e.runtime_->pageManagerForLayer(il);
            if (!pm) throw std::runtime_error("MTP verify: missing PageManager");
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            const int pt = pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
            const size_t cap_cells = (size_t)pm->config().max_logical_pages * (size_t)pt;
            const size_t cap_pools = (cap_cells + (size_t)kp - 1) / (size_t)kp;
            s.max_qsa_cap_pools = std::max(s.max_qsa_cap_pools, (int)cap_pools);
            const bool layer_indexer = L.qsa.idx_q && L.qsa.idx_k &&
                                       std::getenv("SI_QSA_DENSE") == nullptr;
            const size_t stride_need = layer_indexer
                ? std::min(cap_cells, (size_t)cfg.indexer_top_k + (size_t)kp - 1)
                : cap_cells;
            s.max_qsa_cells_stride = std::max(s.max_qsa_cells_stride, (int)stride_need);
        }
    }

    const size_t M = (size_t)cap_m;
    s.b_emb = s.alloc_f(M * (size_t)s.hidden);
    s.b_res = s.alloc_f(M * (size_t)s.hc_dim);
    s.b_cur = s.alloc_f((size_t)cfg.n_layer * M * (size_t)s.hidden);
    s.b_ffn_cur = s.alloc_f(M * (size_t)s.hidden);
    s.b_head_cur = s.alloc_f(M * (size_t)s.hidden);
    s.b_block = s.alloc_f(M * (size_t)s.hidden);
    s.b_xn = s.alloc_f(M * (size_t)s.hc_dim);
    s.b_li = s.alloc_f(M * (size_t)(s.hc_lr + s.hc));
    s.b_lo = s.alloc_f(M * (size_t)s.hc_lr);
    s.b_gate = s.alloc_f(M * (size_t)s.hc_dim);
    s.b_inj_a = s.alloc_f(M * (size_t)s.hc);
    s.b_inj_f = s.alloc_f(M * (size_t)s.hc);
    s.b_routed = s.alloc_f(M * (size_t)s.hidden);
    s.b_sh_g = s.alloc_f(M * (size_t)s.expert_ff);
    s.b_sh_u = s.alloc_f(M * (size_t)s.expert_ff);
    s.b_sh_h = s.alloc_f(M * (size_t)s.expert_ff);
    s.b_sh_d = s.alloc_f(M * (size_t)s.hidden);
    s.b_sh_sg = s.alloc_f(M);
    s.b_router_logits = s.alloc_f(M * (size_t)s.n_exp);
    s.b_probs = s.alloc_f(M * (size_t)s.n_exp);
    s.b_all_probs = s.alloc_f((size_t)cfg.n_layer * M * (size_t)s.n_exp);
    s.b_rk_ids = s.alloc_i(M * (size_t)s.topk);
    s.b_rk_w = s.alloc_f(M * (size_t)s.topk);
    s.b_tok_e = s.alloc_i(M * (size_t)s.topk);
    s.b_tok_w = s.alloc_f(M * (size_t)s.topk);
    s.b_gemm_ws = s.alloc_f(s.ws_floats);
    if (s.has_ple) {
        s.b_ple = s.alloc_f(M * (size_t)s.ple_dim);
        s.b_ple_key = s.alloc_f(M * (size_t)s.hc_dim);
        s.b_ple_val = s.alloc_f(M * (size_t)s.hidden);
        s.b_ple_qn = s.alloc_f(M * (size_t)s.hc_dim);
        s.b_ple_gt = s.alloc_f(M * (size_t)s.hc_dim);
        s.b_ple_xn = s.alloc_f(M * (size_t)s.hc_dim);
        s.b_ple_gv = s.alloc_f(M * (size_t)s.hc);
    }
    s.b_saved_qkvz = s.alloc_f((size_t)cfg.n_layer * M * (size_t)s.max_qkvz_rows);
    s.b_saved_ba = s.alloc_f((size_t)cfg.n_layer * M * (size_t)s.max_ba_rows);
    s.b_beta = s.alloc_f(M * (size_t)s.gdims.n_v_heads);
    s.b_decay = s.alloc_f(M * (size_t)s.gdims.n_v_heads);
    s.b_conv = s.alloc_f(M * (size_t)s.gdn_ch);
    s.b_delta = s.alloc_f(M * (size_t)s.gdn_gw);
    s.b_gated = s.alloc_f(M * (size_t)s.gdn_gw);
    s.q_q = s.alloc_f(M * (size_t)s.q_row);
    s.q_k = s.alloc_f(M * (size_t)s.kv_dim);
    s.q_v = s.alloc_f(M * (size_t)s.kv_dim);
    s.q_ik = s.alloc_f(M * (size_t)s.idim);
    s.q_iq = s.alloc_f(M * (size_t)s.inh * (size_t)s.idim);
    s.q_attn = s.alloc_f(M * (size_t)s.q_dim);
    s.q_scores = s.alloc_f(M * (size_t)s.max_qsa_cap_pools);
    s.q_sel = s.alloc_i(M * (size_t)s.max_qsa_cap_pools);
    s.q_pcnt = s.alloc_i(M);
    s.q_cells = s.alloc_i(M * (size_t)s.max_qsa_cells_stride);
    s.q_ccnt = s.alloc_i(M);
    s.b_head_logits = s.alloc_f(M * (size_t)s.vocab);
    s.b_argmax = s.alloc_i(M);

    s.h_emb.resize(M * (size_t)s.hidden);
    s.h_ple.resize(s.has_ple ? M * (size_t)s.ple_dim : 0);
    {
        void * hp = nullptr;
        void * dp = nullptr;
        if (gpu_host_alloc_mapped(&hp, &dp, M * (size_t)s.hidden * sizeof(float)) != 0 ||
            !hp || !dp)
            throw std::runtime_error("MTP verify: mapped emb allocation failed");
        s.map_emb_host = static_cast<float *>(hp);
        s.map_emb_dev = static_cast<float *>(dp);
        if (s.has_ple) {
            hp = nullptr;
            dp = nullptr;
            if (gpu_host_alloc_mapped(&hp, &dp,
                                      M * (size_t)s.ple_dim * sizeof(float)) != 0 ||
                !hp || !dp)
                throw std::runtime_error("MTP verify: mapped PLE allocation failed");
            s.map_ple_host = static_cast<float *>(hp);
            s.map_ple_dev = static_cast<float *>(dp);
        }
    }
    s.h_logits.resize((size_t)s.vocab);
    s.h_res.resize(M * (size_t)s.hc_dim);
    s.h_argmax.resize(M);
    s.h_rk_ids.resize(M * (size_t)s.topk);
    s.h_exp_seen.assign((size_t)s.n_exp, 0);
    s.h_exp_union.reserve((size_t)s.n_exp);
    s.h_all_probs.resize((size_t)cfg.n_layer * M * (size_t)s.n_exp);
}

void Qwen4Engine::Impl::mtp_verify_run_batch(
        const MtpVerifyBatchDesc & batch, int pos0,
        std::vector<int> & out_ids,
        std::vector<float> * out_last_logits,
        std::vector<std::vector<float>> * out_residuals,
        bool update_mode_a_pool,
        const std::vector<int> * expected_drafts) {
    const std::vector<int> & tokens = batch.tokens;
    const int m = static_cast<int>(tokens.size());
    if (m < 2) throw std::runtime_error("MTP verify: requires m >= 2");
    if (batch.rows > 0 && batch.cols > 0 &&
        batch.rows * batch.cols != m)
        throw std::runtime_error("MTP verify: rows*cols != tokens");
    if (!batch.positions.empty() &&
        batch.positions.size() != static_cast<size_t>(m))
        throw std::runtime_error("MTP verify: positions size mismatch");
    if (!batch.parents.empty() &&
        batch.parents.size() != static_cast<size_t>(m))
        throw std::runtime_error("MTP verify: parents size mismatch");
    if (!batch.attn_mask.empty() || batch.cols > 1)
        throw std::runtime_error(
            "MTP verify: tree/2D candidate layouts are reserved but not "
            "implemented yet");
    if (!batch.parents.empty()) {
        for (int i = 0; i < m; ++i) {
            if (batch.parents[static_cast<size_t>(i)] != i - 1)
                throw std::runtime_error(
                    "MTP verify: non-chain tree layout not yet supported");
        }
    }
    if (!batch.positions.empty()) {
        for (int i = 0; i < m; ++i) {
            if (batch.positions[static_cast<size_t>(i)] != pos0 + i)
                throw std::runtime_error(
                    "MTP verify: non-contiguous positions not yet supported");
        }
    }
    if (pos0 != pos) throw std::runtime_error("MTP verify: pos0 mismatch");
    if (!mtp_verify_batch_supported()) throw std::runtime_error("MTP verify: unsupported");
    if (!mtp_verify_scratch || mtp_verify_scratch->cap_m < m) {
        mtp_verify_release();
        auto * ns = new MtpVerifyScratch();
        try {
            mtp_verify_alloc_scratch(*ns, std::max(8, m));
        } catch (...) {
            ns->release();
            delete ns;
            throw;
        }
        mtp_verify_scratch = ns;
        if (std::getenv("SI_MTP_VERIFY_LOG"))
            std::fprintf(stderr, "[mtp-verify] scratch cap_m=%d owned_bytes=%zu\n",
                         ns->cap_m, [&]() {
                             size_t b = 0;
                             for (auto & o : ns->owned) b += o.second;
                             return b;
                         }());
    }
    MtpVerifyScratch & s = *mtp_verify_scratch;
    if (std::getenv("SI_MTP_VERIFY_LOG"))
        std::fprintf(stderr, "[mtp-verify] run m=%d pos0=%d\n", m, pos0);
    const Qwen4Config & cfg = this->cfg;
    GpuHandle * g = gpu;
    auto * sessions = runtime_->sessions();
    const int sid = runtime_->sessionId();
    auto * cache = runtime_->experts();
    const int hidden = cfg.hidden;
    const int hc = cfg.hc;
    const int hc_dim = s.hc_dim;
    const int hc_lr = cfg.hc_lr;
    const int n_exp = cfg.n_experts;
    const int topk = cfg.n_experts_used;
    const int ff = cfg.expert_ff;
    const int nq = cfg.n_heads;
    const int nkv = cfg.n_kv_heads;
    const int hd = cfg.head_dim;
    const int kv_dim = s.kv_dim;
    const int idim = s.idim;
    const int inh = s.inh;
    const size_t ws_floats = s.ws_floats;
    static const float renorm_floor = 6.103515625e-5f;

    static const bool generic_gemm =
        std::getenv("SI_MTP_VERIFY_GENERIC_GEMM") != nullptr;
    auto gemm_q8 = [&](const Tensor * w, const float * x, float * y, int mm) {
        const int rows = (int)w->rows();
        const int cols = (int)w->ne0();
        const void * wdev = device_tensor(*w);
        if (mm <= 4 || generic_gemm || (int)w->type != 8)
            return gpu_matmul(g, wdev, (int)w->type, rows, cols, mm, x, y);
        return gpu_prefill_gemm_q8(g, wdev, x, y, s.b_gemm_ws, ws_floats, rows,
                                   cols, mm);
    };
    auto do_hc_norm = [&](const HcW & hw) {
        const float * norm_dev = static_cast<const float *>(
            device_host_ptr(hw.norm, (size_t)hc_dim * sizeof(float)));
        return norm_dev &&
               gpu_prefill_hc_norm_batch_f32(g, s.b_res, norm_dev, s.b_xn, m,
                                             hc, hidden, cfg.rms_eps);
    };
    auto do_hc_mix_normed = [&](const HcW & hw, float * inj_out, float * cur_out) {
        const Tensor & down = hw.down_inject ? *hw.down_inject : *hw.head_down;
        bool ok = gemm_q8(&down, s.b_xn, s.b_li, m);
        if (ok) ok = gpu_prefill_hc_prepare_batch_f32(
            g, s.b_li, s.b_lo, inj_out, m, hc_lr, hc, hw.down_inject != nullptr);
        if (ok) ok = gemm_q8(hw.up, s.b_lo, s.b_gate, m);
        if (ok) ok = gpu_prefill_hc_mix_batch_f32(g, s.b_xn, s.b_gate, cur_out, m, hc, hidden);
        if (!ok) throw std::runtime_error("MTP verify: HC mix failed");
    };
    auto do_hc_combine_norm = [&](const float * block, const float * inject,
                                  const float * next_norm_host) {
        const float * norm_dev = static_cast<const float *>(
            device_host_ptr(next_norm_host, (size_t)hc_dim * sizeof(float)));
        return norm_dev &&
               gpu_prefill_hc_combine_norm_batch_f32(
                   g, s.b_res, block, inject, norm_dev, s.b_xn, m, hc, hidden,
                   cfg.rms_eps);
    };
    bool xn_ready = false;
    const bool ple_at_layer0 =
        s.has_ple && cfg.ple_layer == 0 && cfg.n_layer > 0;

    {
        float * emb_dst = s.map_emb_host ? s.map_emb_host : s.h_emb.data();
        for (int i = 0; i < m; ++i) {
            dequantize_row(tok_embd->row_ptr((uint64_t)tokens[(size_t)i]),
                           tok_embd->type, (size_t)hidden,
                           emb_dst + (size_t)i * hidden);
        }
        if (s.map_emb_host) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (!gpu_copy_f32(g, s.map_emb_dev, s.b_emb, m * hidden))
                throw std::runtime_error("MTP verify: embedding copy failed");
        } else if (!gpu_h2d_on_compute_async(g, s.b_emb, s.h_emb.data(),
                                             (size_t)m * hidden * sizeof(float))) {
            throw std::runtime_error("MTP verify: embedding upload failed");
        }
    }
    if (!gpu_prefill_expand_hc_f32(g, s.b_emb, s.b_res, m, hidden, hc))
        throw std::runtime_error("MTP verify: HC expand failed");
    if (cfg.n_layer > 0 && !ple_at_layer0) {
        if (!do_hc_norm(layers[0].hc_attn))
            throw std::runtime_error("MTP verify: initial HC norm failed");
        xn_ready = true;
    }

    const size_t cur_stride = (size_t)s.cap_m * (size_t)hidden;
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[(size_t)il];
        float * cur = s.b_cur + (size_t)il * cur_stride;
        if (s.has_ple && il == cfg.ple_layer) {
            const int n_grams = cfg.ple_ngram;
            const int row_elems = cfg.ple_head_dim;
            const int per_gram = cfg.ple_heads / (cfg.ple_ngram - 1);
            auto token_at = [&](int idx) -> int {
                if (idx < 0 || idx >= pos0 + m) return cfg.ple_eos_id;
                if (idx >= pos0) return tokens[(size_t)(idx - pos0)];
                if ((size_t)idx >= history.size()) return cfg.ple_eos_id;
                return history[(size_t)idx];
            };
            std::vector<int> ctx((size_t)n_grams, cfg.ple_eos_id);
            float * ple_dst_base = s.map_ple_host ? s.map_ple_host : s.h_ple.data();
            for (int i = 0; i < m; ++i) {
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
                        mixed ^= (uint64_t)(int64_t)ctx[(size_t)j] * ple_multipliers[(size_t)j];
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
                if (!gpu_copy_f32(g, s.map_ple_dev, s.b_ple, m * s.ple_dim))
                    throw std::runtime_error("MTP verify: PLE copy failed");
            } else if (!gpu_h2d_on_compute_async(
                           g, s.b_ple, s.h_ple.data(),
                           (size_t)m * s.ple_dim * sizeof(float))) {
                throw std::runtime_error("MTP verify: PLE upload failed");
            }
            void * hist = sessions->pleHistoryDev(sid);
            const size_t hc_bytes = (size_t)hc_dim * sizeof(float);
            const float * nk = static_cast<const float *>(chain->constant(ple_norm_key, hc_bytes));
            const float * nqw = static_cast<const float *>(chain->constant(ple_norm_query, hc_bytes));
            const float * nc = static_cast<const float *>(chain->constant(ple_norm_conv, hc_bytes));
            const float * conv_w = static_cast<const float *>(
                chain->constant(ple_conv_w.data(), ple_conv_w.size() * sizeof(float)));
            if (!hist || !nk || !nqw || !nc || !conv_w)
                throw std::runtime_error("MTP verify: PLE constants/state missing");
            const PleDims pd{hc, hidden, s.ple_dim, cfg.ple_conv_k, n_grams, cfg.rms_eps};
            const Tensor & kw = *ple_key;
            const Tensor & vw = *ple_value;
            if (!gpu_ple_apply_batch_f32(
                    g, s.b_ple, device_tensor(kw), (int)kw.type,
                    device_tensor(vw), (int)vw.type, nk, nqw, nc, conv_w,
                    static_cast<float *>(hist), s.b_res, s.b_ple_key, s.b_ple_val,
                    s.b_ple_qn, s.b_ple_gt, s.b_ple_xn, s.b_ple_gv, m, pd))
                throw std::runtime_error("MTP verify: PLE apply failed");
            ++chain->counters().w3_vec_ops;
            xn_ready = false;
        }

        if (!xn_ready) {
            if (!do_hc_norm(L.hc_attn))
                throw std::runtime_error("MTP verify: HC norm failed");
            xn_ready = true;
        }
        do_hc_mix_normed(L.hc_attn, s.b_inj_a, cur);

        if (L.recr) {
            GdnDeviceState & gds = gdn_dev[(size_t)L.gdn_idx];
            ensure_gdn_device_temps(s.gdims, gds);
            void * state_dev = sessions->gdnStateDev(sid, il);
            void * conv_dev = sessions->gdnConvDev(sid, il);
            if (!state_dev || !conv_dev)
                throw std::runtime_error("MTP verify: GDN session state missing");
            const Tensor & qw = *L.gdn.qkv_gate;
            const Tensor & bw = *L.gdn.beta_alpha;
            const Tensor & ow = *L.gdn.ssm_out;
            const int qw_rows = (int)qw.rows();
            const int bw_rows = (int)bw.rows();
            const float * dt_bias = static_cast<const float *>(
                chain->constant(L.gdn.dt_bias, (size_t)s.gdims.n_v_heads * 4));
            const float * ssm_a = static_cast<const float *>(
                chain->constant(L.gdn.ssm_a, (size_t)s.gdims.n_v_heads * 4));
            const float * conv_w = static_cast<const float *>(device_tensor(*L.gdn.conv_weight));
            const float * ssm_norm = static_cast<const float *>(
                chain->constant(L.gdn.ssm_norm, (size_t)s.gdims.v_dim * 4));
            float * qkvz_l = s.b_saved_qkvz +
                (size_t)il * (size_t)s.cap_m * (size_t)s.max_qkvz_rows;
            float * ba_l = s.b_saved_ba +
                (size_t)il * (size_t)s.cap_m * (size_t)s.max_ba_rows;
            bool ok = dt_bias && ssm_a && conv_w && ssm_norm &&
                      gemm_q8(&qw, cur, qkvz_l, m) &&
                      gemm_q8(&bw, cur, ba_l, m) &&
                      gpu_gdn_prefill_chunk_f32(
                          g, qkvz_l, qw_rows, ba_l, bw_rows, dt_bias, ssm_a,
                          conv_w, ssm_norm, static_cast<float *>(state_dev),
                          static_cast<float *>(conv_dev), s.b_beta, s.b_decay,
                          s.b_conv, s.b_delta, s.b_gated, m, s.gdims) &&
                      gemm_q8(&ow, s.b_gated, s.b_block, m);
            if (!ok) throw std::runtime_error("MTP verify: GDN block failed");
            ++chain->counters().w3_gdn_steps;
        } else {
            QsaDeviceState & qd = qsa_dev[(size_t)L.qsa_idx];
            auto * pm = runtime_->pageManagerForLayer(il);
            if (!pm) throw std::runtime_error("MTP verify: QSA PageManager missing");
            const int page_tokens = pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
            const int last_lp = (pos0 + m - 1) / page_tokens;
            for (int lp = pos0 / page_tokens; lp <= last_lp; ++lp)
                pm->cowTouchPage(sid, lp);
            if (pm->appendTokens(sid, pos0 + m) < 0)
                throw std::runtime_error("MTP verify: QSA appendTokens failed");
            if (!pm->drainCopiesOnComputeStream())
                throw std::runtime_error("MTP verify: PageManager copy fence failed");
            const uint64_t bt_event = pm->flushBlockTableAsync(sid, /*only_dirty=*/true);
            if (bt_event && !gpu_event_wait_compute(g, bt_event))
                throw std::runtime_error("MTP verify: block table wait failed");
            const int32_t * bt = pm->blockTableDevice(sid);
            if (!bt) throw std::runtime_error("MTP verify: block table is null");
            W4SplitKvView view = chain->bindSplitKv(pm);
            if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
                throw std::runtime_error("MTP verify: QSA KV view invalid");
            const int max_logical = pm->config().max_logical_pages;
            const int cap_cells = max_logical * view.page_tokens;
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            const int cap_pools = (cap_cells + kp - 1) / kp;
            if (cap_pools > s.max_qsa_cap_pools)
                throw std::runtime_error("MTP verify: QSA pool cap exceeded");

            const Tensor & qw = *L.qsa.wq;
            const Tensor & kw = *L.qsa.wk;
            const Tensor & vw = *L.qsa.wv;
            const Tensor & ow = *L.qsa.wo;
            bool ok = gemm_q8(&qw, cur, s.q_q, m) &&
                      gemm_q8(&kw, cur, s.q_k, m) &&
                      gemm_q8(&vw, cur, s.q_v, m);
            if (!ok) throw std::runtime_error("MTP verify: QSA QKV failed");

            const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                         std::getenv("SI_QSA_DENSE") == nullptr;
            if (gpu_qsa_idx_stats_zero(g, static_cast<int64_t *>(qd.stats)) != QSA_OK)
                throw std::runtime_error("MTP verify: idx stats zero failed");
            if (indexer_enabled) {
                const Tensor & ikw = *L.qsa.idx_k;
                const Tensor & iqw = *L.qsa.idx_q;
                if (!gpu_matmul(g, device_tensor(ikw), (int)ikw.type, (int)ikw.rows(),
                                (int)ikw.ne0(), m, s.b_cur, s.q_ik) ||
                    !gpu_matmul(g, device_tensor(iqw), (int)iqw.type, (int)iqw.rows(),
                                (int)iqw.ne0(), m, s.b_cur, s.q_iq))
                    throw std::runtime_error("MTP verify: indexer projection failed");
                void * w4_pools = sessions->qsaIndexerPoolsDev(sid, il);
                if (!w4_pools) throw std::runtime_error("MTP verify: idx pools missing");
                auto run_idx = [&](int off, int cnt) {
                    QsaIndexerForwardArgs ia;
                    ia.k_proj = s.q_ik + (size_t)off * idim;
                    ia.q_proj = s.q_iq + (size_t)off * (size_t)inh * idim;
                    ia.raw_cache = static_cast<float *>(qd.raw_cache);
                    ia.raw_rows = qd.raw_rows;
                    ia.pools = static_cast<float *>(w4_pools);
                    ia.cap_cells = cap_cells;
                    ia.cap_pools = cap_pools;
                    ia.idx_k_norm_w = static_cast<const float *>(
                        chain->constant(L.qsa.idx_k_norm, (size_t)idim * 4));
                    ia.idx_q_norm_w = static_cast<const float *>(
                        chain->constant(L.qsa.idx_q_norm, (size_t)idim * 4));
                    ia.scores = s.q_scores + (size_t)off * (size_t)s.max_qsa_cap_pools;
                    ia.sel_pools = s.q_sel + (size_t)off * (size_t)s.max_qsa_cap_pools;
                    ia.pools_count = s.q_pcnt + off;
                    ia.cells = s.q_cells + (size_t)off * (size_t)s.max_qsa_cells_stride;
                    ia.cells_count = s.q_ccnt + off;
                    ia.stats = static_cast<int64_t *>(qd.stats);
                    ia.err_dev = static_cast<int32_t *>(qd.err);
                    ia.M = cnt;
                    ia.pos0 = pos0 + off;
                    ia.dims.n_heads = inh;
                    ia.dims.head_dim = idim;
                    ia.dims.kpool = kp;
                    ia.dims.top_k_cells = cfg.indexer_top_k;
                    ia.dims.rope_dim = cfg.rope_dim;
                    ia.dims.rope_base = cfg.rope_base;
                    ia.dims.rms_eps = cfg.rms_eps;
                    ia.n_pool_stride = s.max_qsa_cap_pools;
                    ia.pools_stride = s.max_qsa_cap_pools;
                    ia.cells_stride = s.max_qsa_cells_stride;
                    ia.indexer_enabled = true;
                    if (gpu_qsa_indexer_forward_projected(g, ia) != QSA_OK)
                        throw std::runtime_error("MTP verify: indexer forward failed");
                };
                if (qd.raw_rows > 0 && m > qd.raw_rows - kp) {
                    const int max_call = std::max(1, qd.raw_rows - kp);
                    const int parts = (m + max_call - 1) / max_call;
                    const int step = (m + parts - 1) / parts;
                    for (int off = 0; off < m; off += step)
                        run_idx(off, std::min(step, m - off));
                } else {
                    run_idx(0, m);
                }
            } else {
                if (gpu_qsa_idx_dense_cells(
                        g, s.q_cells, s.q_ccnt, static_cast<int64_t *>(qd.stats),
                        m, pos0, s.max_qsa_cells_stride, cap_cells) != QSA_OK)
                    throw std::runtime_error("MTP verify: dense cells failed");
            }

            QsaQkPreprocessArgs pa;
            pa.q = s.q_q;
            pa.k = s.q_k;
            pa.q_norm_w = static_cast<const float *>(
                chain->constant(L.qsa.q_norm, (size_t)hd * 4));
            pa.k_norm_w = static_cast<const float *>(
                chain->constant(L.qsa.k_norm, (size_t)hd * 4));
            pa.M = m;
            pa.pos0 = pos0;
            pa.n_heads = nq;
            pa.n_kv_heads = nkv;
            pa.head_dim = hd;
            pa.has_gate = true;
            pa.rope_dim = cfg.rope_dim;
            pa.rope_base = cfg.rope_base;
            pa.eps = cfg.rms_eps;
            if (gpu_qsa_qk_preprocess(g, pa) != QSA_OK)
                throw std::runtime_error("MTP verify: qk_preprocess failed");

            QsaKvAppendArgs ka;
            ka.k_new = s.q_k;
            ka.v_new = s.q_v;
            ka.k_pool = static_cast<float *>(view.k_pool);
            ka.v_pool = static_cast<float *>(view.v_pool);
            ka.block_table = bt;
            ka.M = m;
            ka.pos0 = pos0;
            ka.page_tokens = view.page_tokens;
            ka.kv_dim = kv_dim;
            ka.n_phys_pages = view.physical_pages;
            ka.n_logical_pages = max_logical;
            ka.page_stride_elems = view.page_stride_elems;
            ka.err_dev = static_cast<int32_t *>(qd.err);
            ka.kv_elem_bytes = pm->config().kv_elem_bytes;
            if (gpu_qsa_kv_append(g, ka) != QSA_OK)
                throw std::runtime_error("MTP verify: kv_append failed");

            QsaAttentionArgs aa;
            aa.q = s.q_q;
            aa.k_pool = static_cast<const float *>(view.k_pool);
            aa.v_pool = static_cast<const float *>(view.v_pool);
            aa.block_table = bt;
            aa.cells = s.q_cells;
            aa.cells_count = s.q_ccnt;
            aa.out = s.q_attn;
            aa.err_dev = static_cast<int32_t *>(qd.err);
            aa.kv_elem_bytes = pm->config().kv_elem_bytes;
            aa.part_scratch = qd.part_scratch;
            aa.part_scratch_bytes = qd.part_scratch_bytes;
            aa.M = m;
            aa.pos0 = pos0;
            aa.n_heads = nq;
            aa.n_kv_heads = nkv;
            aa.head_dim = hd;
            aa.page_tokens = view.page_tokens;
            aa.n_phys_pages = view.physical_pages;
            aa.n_logical_pages = max_logical;
            aa.page_stride_elems = view.page_stride_elems;
            aa.cells_stride = s.max_qsa_cells_stride;
            aa.dense = !indexer_enabled;
            aa.has_gate = true;
            aa.scale = 1.0f / std::sqrt(float(hd));
            if (gpu_qsa_attention(g, aa) != QSA_OK)
                throw std::runtime_error("MTP verify: attention failed");
            if (!gemm_q8(&ow, s.q_attn, s.b_block, m))
                throw std::runtime_error("MTP verify: QSA wo failed");
            qsa_states[(size_t)L.qsa_idx].w2_kv_pos = pos0 + m;
            chain->counters().w2_attention += (uint64_t)m;
        }

        if (!do_hc_combine_norm(s.b_block, s.b_inj_a, L.hc_ffn.norm))
            throw std::runtime_error("MTP verify: attn HC combine failed");
        xn_ready = true;

        do_hc_mix_normed(L.hc_ffn, s.b_inj_f, s.b_ffn_cur);
        // Apply the previous round's accepted-prefix Mode A pool update for
        // this layer while the GPU is busy with the enqueued layer prefix.
        mtp_verify_mode_a_apply_layer(il);

        const Tensor & rw = *L.moe.router;
        const bool keep_probs = cache->modeAEnabled();
        float * router_probs = keep_probs
            ? s.b_all_probs + (size_t)il * (size_t)s.cap_m * (size_t)n_exp
            : s.b_probs;
        const int32_t * map_dev = nullptr;
        const int32_t * tok_exp = nullptr;
        const float * tok_w = nullptr;
        if (keep_probs) {
            // Frozen Mode A pool for the whole verify block: no stepModeAPool /
            // admission while candidates are uncommitted.  Project while the
            // slot-map copy is in flight, then one fused softmax+pool-topk.
            const uint64_t map_event = cache->flushSlotMapIfUnchanged(il);
            map_dev = cache->slotMapDevice(il);
            if (!map_dev) throw std::runtime_error("MTP verify: slot map missing");
            if (!gpu_moe_router_project_f32(
                    g, s.b_ffn_cur, device_tensor(rw), (int)rw.type, m, hidden,
                    n_exp, s.b_router_logits))
                throw std::runtime_error("MTP verify: MoE router projection failed");
            if (map_event && !gpu_event_wait_compute(g, map_event))
                throw std::runtime_error("MTP verify: slot map wait failed");
            if (!gpu_moe_router_pool_topk_f32(
                    g, s.b_router_logits, router_probs, map_dev, s.b_tok_e,
                    s.b_tok_w, m, n_exp, topk, renorm_floor, true))
                throw std::runtime_error("MTP verify: router pool topk failed");
            tok_exp = s.b_tok_e;
            tok_w = s.b_tok_w;
        } else {
            if (!gpu_moe_router_f32(
                    g, s.b_ffn_cur, device_tensor(rw), (int)rw.type, m, hidden,
                    n_exp, s.b_router_logits, router_probs, s.b_rk_ids,
                    s.b_rk_w, topk, renorm_floor, true))
                throw std::runtime_error("MTP verify: MoE router failed");
            // Exact mode: materialize every expert needed by any row of the
            // batch in the target slot pool, then route all rows through the
            // same grouped-MoE launch using the router's per-row top-k.
            cache->poll(il);
            if (!gpu_d2h_sync(g, s.h_rk_ids.data(), s.b_rk_ids,
                              (size_t)m * (size_t)topk * sizeof(int32_t)))
                throw std::runtime_error("MTP verify: topk ids D2H failed");
            std::fill(s.h_exp_seen.begin(), s.h_exp_seen.end(), uint8_t(0));
            s.h_exp_union.clear();
            for (int i = 0; i < m * topk; ++i) {
                const int e = s.h_rk_ids[(size_t)i];
                if (e < 0 || e >= n_exp)
                    throw std::runtime_error("MTP verify: router returned invalid expert id");
                if (!s.h_exp_seen[(size_t)e]) {
                    s.h_exp_seen[(size_t)e] = 1;
                    s.h_exp_union.push_back(static_cast<uint16_t>(e));
                }
            }
            if ((int)s.h_exp_union.size() > cache->config().slots_per_layer)
                throw std::runtime_error("MTP verify: exact MoE working set exceeds slots");
            cache->planLayer(il, s.h_exp_union, nullptr);
            const uint64_t map_event = cache->flushSlotMapIfUnchanged(il);
            if (map_event && !gpu_event_wait_compute(g, map_event))
                throw std::runtime_error("MTP verify: exact slot map wait failed");
            cache->waitForCompute(il);
            map_dev = cache->slotMapDevice(il);
            if (!map_dev) throw std::runtime_error("MTP verify: exact slot map missing");
            for (uint16_t e : s.h_exp_union) {
                if (cache->slotOfExpert(il, e) < 0)
                    throw std::runtime_error("MTP verify: exact expert not resident");
            }
            tok_exp = s.b_rk_ids;
            tok_w = s.b_rk_w;
        }

        const float * gate_inp = static_cast<const float *>(
            chain->constant(L.moe.shexp_gate_inp, (size_t)hidden * 4));
        if (!gate_inp ||
            !pfutil::prefill_shared_expert(
                g, L.moe.gate_shexp, L.moe.up_shexp, L.moe.down_shexp,
                gate_inp, s.b_ffn_cur, s.b_sh_g, s.b_sh_u, s.b_sh_h,
                s.b_sh_d, s.b_sh_sg, s.b_gemm_ws, ws_floats, hidden, ff, m,
                gemm_q8, [&](const Tensor * t) { return device_tensor(*t); },
                /*allow_fused=*/m > 4))
            throw std::runtime_error("MTP verify: shared expert failed");

        {
            GpuMoeGroupedArgs args;
            cache->buildMoeArgs(il, m, s.b_ffn_cur, s.b_routed, args);
            args.token_experts = tok_exp;
            args.token_weights = tok_w;
            args.slot_map = map_dev;
            if (!gpu_moe_grouped(g, args))
                throw std::runtime_error("MTP verify: grouped MoE failed");
            ++chain->counters().w4_expert_launches;
        }
        if (!gpu_moe_shared_scale_add_f32(g, s.b_routed, s.b_sh_d, s.b_sh_sg, m, hidden))
            throw std::runtime_error("MTP verify: MoE combine failed");
        const bool next_is_ple =
            s.has_ple && cfg.ple_layer == il + 1;
        if (next_is_ple) {
            // PLE updates the residual before the next HC norm; keep the
            // combine separate so the next iteration re-normalizes after PLE.
            if (!gpu_prefill_hc_combine_batch_f32(g, s.b_res, s.b_routed,
                                                  s.b_inj_f, m, hc, hidden))
                throw std::runtime_error("MTP verify: MoE combine failed");
            xn_ready = false;
        } else if (il + 1 < cfg.n_layer) {
            if (!do_hc_combine_norm(s.b_routed, s.b_inj_f,
                                    layers[(size_t)(il + 1)].hc_attn.norm))
                throw std::runtime_error("MTP verify: MoE combine failed");
            xn_ready = true;
        } else {
            if (!do_hc_combine_norm(s.b_routed, s.b_inj_f, head_norm))
                throw std::runtime_error("MTP verify: MoE combine failed");
            xn_ready = true;
        }
    }

    // Trunk output HC head + batched lm_head + device argmax.
    HcW head;
    head.norm = head_norm;
    head.head_down = head_down;
    head.up = head_up;
    if (!xn_ready) {
        if (!do_hc_norm(head))
            throw std::runtime_error("MTP verify: head HC norm failed");
        xn_ready = true;
    }
    do_hc_mix_normed(head, s.b_inj_a, s.b_head_cur);
    const Tensor & ow = *output_weight;
    const int ow_rows = (int)ow.rows();
    const int ow_cols = (int)ow.ne0();
    const void * ow_dev = device_tensor(ow);
    const bool early_stop = expected_drafts != nullptr && out_last_logits == nullptr &&
                            out_residuals == nullptr && m > 1;
    bool lm_ok = false;
    const bool smallm_head =
        !generic_gemm && m > 1 && m <= 4 &&
        gpu_matmul_smallm_batch_supported((int)ow.type, ow_rows, ow_cols, m);
    if (early_stop) {
        if (smallm_head) {
            // One weight-reuse lm_head pass for all rows + one argmax/D2H
            // boundary (eliminates per-row host sync stalls).  Bitwise equal
            // to the per-token Q6_K GEMV path.
            if (!gpu_matmul(g, ow_dev, (int)ow.type, ow_rows, ow_cols, m,
                            s.b_head_cur, s.b_head_logits))
                throw std::runtime_error("MTP verify: lm_head batched GEMM failed");
            if (!gpu_argmax_f32(g, s.b_head_logits, s.b_argmax, m, s.vocab))
                throw std::runtime_error("MTP verify: device argmax failed");
            const GpuDownload req{s.h_argmax.data(), s.b_argmax,
                                  (size_t)m * sizeof(int32_t)};
            if (!chain->downloadSync(&req, 1))
                throw std::runtime_error("MTP verify: argmax D2H failed");
            out_ids.resize((size_t)m);
            for (int i = 0; i < m; ++i)
                out_ids[(size_t)i] = s.h_argmax[(size_t)i];
            cache->endStep();
            if (update_mode_a_pool) mtp_verify_mode_a_commit(m);
            return;
        }
        out_ids.assign((size_t)m, 0);
        for (int t = 0; t < m; ++t) {
            if (!gpu_matmul(g, ow_dev, (int)ow.type, ow_rows, ow_cols, 1,
                            s.b_head_cur + (size_t)t * (size_t)hidden,
                            s.b_head_logits + (size_t)t * (size_t)s.vocab))
                throw std::runtime_error("MTP verify: lm_head row failed");
            if (!gpu_argmax_f32(g, s.b_head_logits + (size_t)t * (size_t)s.vocab,
                                s.b_argmax + t, 1, s.vocab))
                throw std::runtime_error("MTP verify: device argmax failed");
            const GpuDownload req{s.h_argmax.data() + t, s.b_argmax + t,
                                  sizeof(int32_t)};
            if (!chain->downloadSync(&req, 1))
                throw std::runtime_error("MTP verify: argmax D2H failed");
            const int id = s.h_argmax[(size_t)t];
            out_ids[(size_t)t] = id;
            if (t < static_cast<int>(expected_drafts->size()) &&
                id != (*expected_drafts)[(size_t)t])
                break;
        }
        if (out_ids.size() < (size_t)m) out_ids.resize((size_t)m, 0);
        cache->endStep();
        if (update_mode_a_pool) mtp_verify_mode_a_commit(m);
        return;
    }
    if (!smallm_head && !generic_gemm && m > 1 && m <= 4) {
        // m <= 4 without a weight-reuse kernel: per-token GEMV beats the
        // generic batched GEMM for the Q6_K lm_head projection.
        lm_ok = true;
        for (int t = 0; t < m; ++t) {
            if (!gpu_matmul(g, ow_dev, (int)ow.type, ow_rows, ow_cols, 1,
                            s.b_head_cur + (size_t)t * (size_t)hidden,
                            s.b_head_logits + (size_t)t * (size_t)s.vocab)) {
                lm_ok = false;
                break;
            }
        }
    } else {
        lm_ok = gpu_matmul(g, ow_dev, (int)ow.type, ow_rows, ow_cols, m,
                           s.b_head_cur, s.b_head_logits);
    }
    if (!lm_ok)
        throw std::runtime_error("MTP verify: lm_head batched GEMM failed");
    if (!gpu_argmax_f32(g, s.b_head_logits, s.b_argmax, m, s.vocab))
        throw std::runtime_error("MTP verify: device argmax failed");
    {
        const GpuDownload req{s.h_argmax.data(), s.b_argmax,
                              (size_t)m * sizeof(int32_t)};
        if (!chain->downloadSync(&req, 1))
            throw std::runtime_error("MTP verify: argmax D2H failed");
    }
    out_ids.resize((size_t)m);
    for (int i = 0; i < m; ++i) out_ids[(size_t)i] = s.h_argmax[(size_t)i];
    // Drain head outputs before Mode A expert H2D submission: synchronous
    // hipMemcpy would otherwise wait on the copy stream.
    if (out_last_logits) {
        if (!gpu_d2h_sync(g, s.h_logits.data(),
                          s.b_head_logits + (size_t)(m - 1) * (size_t)s.vocab,
                          (size_t)s.vocab * sizeof(float)))
            throw std::runtime_error("MTP verify: last-row logits D2H failed");
        *out_last_logits = s.h_logits;
    }
    if (out_residuals) {
        if (!gpu_d2h_sync(g, s.h_res.data(), s.b_res,
                          (size_t)m * (size_t)hc_dim * sizeof(float)))
            throw std::runtime_error("MTP verify: residual D2H failed");
        out_residuals->assign((size_t)m, {});
        for (int i = 0; i < m; ++i) {
            (*out_residuals)[(size_t)i].assign(
                s.h_res.begin() + (size_t)i * hc_dim,
                s.h_res.begin() + (size_t)(i + 1) * hc_dim);
        }
    }
    cache->endStep();
    if (update_mode_a_pool) mtp_verify_mode_a_commit(m);
}

}  // namespace si
