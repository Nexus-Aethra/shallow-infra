// Scratch allocation and shared host-prep helpers for the batched MTP verify
// primitive (split out of qwen4_mtp_verify.cpp to keep TUs under the line cap).
#include "core/qwen4_impl.hpp"
#include "prefill/qwen4_prefill_util.hpp"
#include "mtp/qwen4_mtp_verify_internal.hpp"

#include "gpu/gpu.hpp"
#include "gpu/gpu_runner.hpp"
#include "gpu/gpu_vec.hpp"
#include "model/quant.hpp"

#include <atomic>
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
    const size_t qsa_part_floats =
        (size_t)16 * M * (size_t)s.n_heads * (size_t)s.head_dim +
        (size_t)16 * M * (size_t)s.n_heads * 2;
    s.b_qsa_part = s.alloc_f(qsa_part_floats);
    s.b_qsa_part_bytes = qsa_part_floats * sizeof(float);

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



void mtp_verify_fill_embeds(Qwen4Engine::Impl & e, MtpVerifyScratch & s,
                            const std::vector<int> & tokens, int m) {
    const int hidden = s.hidden;
    GpuHandle * g = s.gpu ? s.gpu : e.gpu;
    float * emb_dst = s.map_emb_host ? s.map_emb_host : s.h_emb.data();
    for (int i = 0; i < m; ++i) {
        dequantize_row(e.tok_embd->row_ptr((uint64_t)tokens[(size_t)i]),
                       e.tok_embd->type, (size_t)hidden,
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

void mtp_verify_fill_ple(Qwen4Engine::Impl & e, MtpVerifyScratch & s,
                         const std::vector<int> & tokens, int pos0, int m) {
    GpuHandle * g = s.gpu ? s.gpu : e.gpu;
    const Qwen4Config & cfg = e.cfg;
    const int n_grams = cfg.ple_ngram;
    const int row_elems = cfg.ple_head_dim;
    const int per_gram = cfg.ple_heads / (cfg.ple_ngram - 1);
    auto token_at = [&](int idx) -> int {
        if (idx < 0 || idx >= pos0 + m) return cfg.ple_eos_id;
        if (idx >= pos0) return tokens[(size_t)(idx - pos0)];
        if ((size_t)idx >= e.history.size()) return cfg.ple_eos_id;
        return e.history[(size_t)idx];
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
            uint64_t mixed = (uint64_t)(int64_t)ctx[0] * e.ple_multipliers[0];
            for (int j = 1; j < ng; ++j)
                mixed ^= (uint64_t)(int64_t)ctx[(size_t)j] * e.ple_multipliers[(size_t)j];
            const int base_h = (ng - 2) * per_gram;
            for (int gg = 0; gg < per_gram; ++gg) {
                const int hh = base_h + gg;
                const uint64_t idx =
                    (mixed % e.ple_vocab_sizes[(size_t)hh]) + e.ple_offsets[(size_t)hh];
                dequantize_row(e.ple_table->row_ptr(idx), e.ple_table->type,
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
}

}  // namespace si
