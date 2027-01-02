// Persistent scratch for the small-M target VerifyBatch primitive.
#pragma once

#include "core/qwen4_impl.hpp"
#include "gpu/gpu.hpp"
#include "gpu/gpu_gdn.hpp"
#include "session/vram_pool_names.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace si {

// Row-batch / 2D candidate tensor description for MTP target verification.
// The current 1D speculative chain is the special case rows = m, cols = 1
// with parent[i] = i-1, positions[i] = pos0 + i.  Future tree MTP can feed
// [rows][cols] candidate matrices with explicit parent/depth/grid coordinates
// and an optional [m][m] visibility mask without changing operator ABIs
// (gpu_matmul_2d / QsaAttentionArgs row metadata are already reserved).
struct MtpVerifyBatchDesc {
    std::vector<int> tokens;  // flattened row-major candidate rows, m=rows*cols
    int rows = 0;             // logical rows (e.g. beam / candidate rows)
    int cols = 1;             // logical columns (chain: 1)
    int grid_rows = 0;        // optional 2D grid geometry for visualization
    int grid_cols = 1;
    std::vector<int32_t> positions;  // optional per-row absolute positions
    std::vector<int32_t> parents;    // optional per-row parent index (-1 root)
    std::vector<int32_t> depths;     // optional per-row tree depth
    std::vector<uint32_t> attn_mask; // optional [m][m] tree visibility mask

    static MtpVerifyBatchDesc chain(const std::vector<int> & toks, int pos0) {
        MtpVerifyBatchDesc d;
        const int m = static_cast<int>(toks.size());
        d.tokens = toks;
        d.rows = m;
        d.cols = 1;
        d.grid_rows = m;
        d.grid_cols = 1;
        d.positions.resize(static_cast<size_t>(m));
        d.parents.resize(static_cast<size_t>(m));
        d.depths.resize(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
            d.positions[static_cast<size_t>(i)] = pos0 + i;
            d.parents[static_cast<size_t>(i)] = i - 1;
            d.depths[static_cast<size_t>(i)] = i;
        }
        return d;
    }
};

struct MtpVerifyScratch {
    GpuHandle * gpu = nullptr;
    int cap_m = 0;

    int hidden = 0, hc = 0, hc_lr = 0, hc_dim = 0;
    int n_heads = 0, n_kv_heads = 0, head_dim = 0;
    int kv_dim = 0, q_dim = 0, q_row = 0;
    int n_exp = 0, topk = 0, expert_ff = 0;
    int idim = 0, inh = 0;
    int indexer_top_k = 0;
    int vocab = 0;
    int ple_dim = 0;
    bool has_ple = false;

    int gdn_qw = 0, gdn_ch = 0, gdn_gw = 0;
    int max_qkvz_rows = 0, max_ba_rows = 0;
    int max_qsa_cap_pools = 0;
    int max_qsa_cells_stride = 0;
    // Small-M verify only needs the shared-expert split-K workspace (~0.5 MiB
    // at M=8) plus occasional m=5..8 prefill-GEMM splits; 2M floats covers a
    // 4x margin while saving 56 MiB per persistent scratch vs the old 16M.
    size_t ws_floats = 2ull * 1024 * 1024;
    GdnDims gdims;

    std::vector<std::pair<void *, size_t>> owned;

    float * b_emb = nullptr;
    float * b_res = nullptr;
    float * b_cur = nullptr;     // [n_layer][cap_m][hidden] saved layer input
    float * b_ffn_cur = nullptr; // [cap_m][hidden] FFN input scratch
    float * b_head_cur = nullptr;// [cap_m][hidden] head input scratch
    float * b_block = nullptr;
    float * b_xn = nullptr;
    float * b_li = nullptr;
    float * b_lo = nullptr;
    float * b_gate = nullptr;
    float * b_inj_a = nullptr;
    float * b_inj_f = nullptr;
    float * b_routed = nullptr;
    float * b_sh_g = nullptr, * b_sh_u = nullptr, * b_sh_h = nullptr;
    float * b_sh_d = nullptr, * b_sh_sg = nullptr;
    float * b_router_logits = nullptr, * b_probs = nullptr;
    float * b_all_probs = nullptr;
    int32_t * b_rk_ids = nullptr;
    float * b_rk_w = nullptr;
    int32_t * b_tok_e = nullptr;
    float * b_tok_w = nullptr;
    float * b_gemm_ws = nullptr;

    float * b_ple = nullptr, * b_ple_key = nullptr, * b_ple_val = nullptr;
    float * b_ple_qn = nullptr, * b_ple_gt = nullptr, * b_ple_xn = nullptr;
    float * b_ple_gv = nullptr;

    float * b_saved_qkvz = nullptr, * b_saved_ba = nullptr;
    float * b_beta = nullptr, * b_decay = nullptr, * b_conv = nullptr;
    float * b_delta = nullptr, * b_gated = nullptr;

    float * q_q = nullptr, * q_k = nullptr, * q_v = nullptr;
    float * q_ik = nullptr, * q_iq = nullptr, * q_attn = nullptr;
    float * q_scores = nullptr;
    int32_t * q_sel = nullptr, * q_pcnt = nullptr;
    int32_t * q_cells = nullptr, * q_ccnt = nullptr;

    float * b_head_logits = nullptr;
    int32_t * b_argmax = nullptr;
    float * b_qsa_part = nullptr;
    size_t b_qsa_part_bytes = 0;

    float * map_emb_host = nullptr;
    float * map_emb_dev = nullptr;
    float * map_ple_host = nullptr;
    float * map_ple_dev = nullptr;

    std::vector<float> h_emb, h_ple, h_logits, h_res;
    std::vector<int32_t> h_argmax;
    std::vector<int32_t> h_rk_ids;
    std::vector<uint16_t> h_exp_union;
    std::vector<uint8_t> h_exp_seen;
    std::vector<float> h_all_probs;

    void * alloc(size_t bytes) {
        if (bytes == 0) bytes = 4;
        void * p = gpu_alloc_named(gpu, vram_pool::mtpScratch(), bytes);
        if (!p) throw std::runtime_error("MTP verify scratch allocation failed");
        owned.emplace_back(p, bytes);
        return p;
    }
    float * alloc_f(size_t n) {
        return static_cast<float *>(alloc(n * sizeof(float)));
    }
    int32_t * alloc_i(size_t n) {
        return static_cast<int32_t *>(alloc(n * sizeof(int32_t)));
    }
    void release() {
        if (gpu) {
            (void)gpu_compute_sync(gpu);
            (void)gpu_copy_sync(gpu);
        }
        for (auto & o : owned) gpu_free(gpu, o.first, o.second);
        owned.clear();
        b_emb = b_res = b_cur = b_ffn_cur = b_head_cur = b_block = nullptr;
        b_xn = b_li = b_lo = b_gate = nullptr;
        b_inj_a = b_inj_f = b_routed = nullptr;
        b_sh_g = b_sh_u = b_sh_h = b_sh_d = b_sh_sg = nullptr;
        b_router_logits = b_probs = b_all_probs = b_rk_w = b_tok_w = b_gemm_ws = nullptr;
        b_rk_ids = b_tok_e = nullptr;
        b_ple = b_ple_key = b_ple_val = b_ple_qn = b_ple_gt = b_ple_xn = b_ple_gv = nullptr;
        b_saved_qkvz = b_saved_ba = b_beta = b_decay = b_conv = b_delta = b_gated = nullptr;
        q_q = q_k = q_v = q_ik = q_iq = q_attn = q_scores = nullptr;
        q_sel = q_pcnt = q_cells = q_ccnt = nullptr;
        b_head_logits = nullptr;
        b_argmax = nullptr;
        b_qsa_part = nullptr;
        b_qsa_part_bytes = 0;
        if (map_emb_host) {
            (void)gpu_host_free_mapped(map_emb_host);
            map_emb_host = map_emb_dev = nullptr;
        }
        if (map_ple_host) {
            (void)gpu_host_free_mapped(map_ple_host);
            map_ple_host = map_ple_dev = nullptr;
        }
        h_emb.clear(); h_ple.clear(); h_logits.clear(); h_res.clear(); h_argmax.clear();
        h_rk_ids.clear(); h_exp_union.clear(); h_exp_seen.clear(); h_all_probs.clear();
        cap_m = 0;
    }
};

// Host-side embedding/PLE preparation shared by the eager verify body and the
// graph prepass (kept here so graph capture can skip it while staying
// byte-identical in eager mode).
void mtp_verify_fill_embeds(Qwen4Engine::Impl & e, MtpVerifyScratch & s,
                            const std::vector<int> & tokens, int m);
void mtp_verify_fill_ple(Qwen4Engine::Impl & e, MtpVerifyScratch & s,
                         const std::vector<int> & tokens, int pos0, int m);

}  // namespace si
