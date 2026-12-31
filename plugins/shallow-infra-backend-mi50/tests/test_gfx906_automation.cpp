// CPU-only tests for the MI50 backend automation adapter.  Raw gfx906 kernel
// symbols are replaced by recording stubs; no HIP runtime or GPU is needed.
#include "automation/gfx906_automation.hpp"

#include "moe/gfx906_moe_grouped_abi.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace si;
using namespace si::mi50;

namespace {

int g_fails = 0;
void check(bool ok, const char * msg) {
    if (!ok) { std::printf("FAIL: %s\n", msg); ++g_fails; }
}

struct Calls {
    int add = 0, rmsnorm = 0, argmax = 0, qgemv = 0, qgemm = 0, fgemm = 0;
    int softmax = 0, topk = 0, grouped = 0;
    int shared_gate = 0, shared_scale_add = 0, weighted_combine = 0;
    int swiglu = 0, hc_mix = 0, qsa_attn = 0, gdn_norm = 0, ple_gate = 0;
    int qsa_append = 0, qsa_pre = 0;
    int idx_append = 0, idx_prepare = 0, idx_select = 0, idx_zero = 0, idx_dense = 0;
    int router_fused = 0;
    int last_rf_tokens = 0, last_rf_n_experts = 0, last_rf_top_k = 0;
    int last_rf_renorm = -1;
    float last_rf_floor = 0.0f;
    const void * last_rf_logits = nullptr, * last_rf_probs = nullptr;
    const void * last_rf_ids = nullptr, * last_rf_weights = nullptr;
    void * last_stream = nullptr;
    int last_qgemv_type = -1, last_qgemv_rows = 0, last_qgemv_cols = 0;
    size_t last_qgemv_row_bytes = 0;
    int last_rmsnorm_rows = 0, last_rmsnorm_n = 0, last_rmsnorm_stride = -1;
    float last_rmsnorm_eps = 0.0f;
    SiGfxMoeGroupedArgs last_grouped{};
    int64_t last_softmax_tokens = 0, last_softmax_experts = 0;
    int last_topk_k = 0;
    int last_sg_tokens = 0, last_sg_hidden = 0;
    int last_sc_tokens = 0, last_sc_hidden = 0;
    int last_wc_tokens = 0, last_wc_topk = 0, last_wc_hidden = 0, last_wc_init = -1;
    int last_ia_M = 0, last_ia_pos0 = 0, last_ia_cap_cells = 0, last_ia_cap_pools = 0;
    int last_ia_idx_dim = 0, last_ia_kpool = 0, last_ia_rope_dim = 0;
    float last_ia_rope_base = 0.0f, last_ia_eps = 0.0f;
    int last_ip_M = 0, last_ip_pos0 = 0, last_ip_heads = 0, last_ip_idx_dim = 0;
    int last_ip_rope_dim = 0;
    float last_ip_rope_base = 0.0f, last_ip_eps = 0.0f;
    int last_is_M = 0, last_is_pos0 = 0, last_is_heads = 0, last_is_idx_dim = 0;
    int last_is_kpool = 0, last_is_topk = 0, last_is_npool = 0, last_is_pstride = 0;
    int last_is_cstride = 0, last_is_dense = -1;
    float last_is_scale = 0.0f;
    int last_id_M = 0, last_id_pos0 = 0, last_id_cstride = 0, last_id_cap = 0;
    const void * last_ia_raw_new = nullptr, * last_ia_raw_cache = nullptr;
    const void * last_ia_pools = nullptr, * last_ia_norm = nullptr;
    const void * last_ip_qin = nullptr, * last_ip_qout = nullptr, * last_ip_norm = nullptr;
    const void * last_is_q = nullptr, * last_is_pools = nullptr;
    const void * last_is_stats = nullptr, * last_is_err = nullptr;
    const void * last_id_stats = nullptr;
    int return_code = 0;
} g_calls;

} // namespace

extern "C" {
int si_hip_gfx906_vec_add_f32(void * stream, float *, const float *, const float *, int n) {
    (void)n; g_calls.add++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_vec_rmsnorm_f32(void * stream, const float *, const float *, float *,
                                  int rows, int n, float eps, int w_row_stride) {
    g_calls.rmsnorm++; g_calls.last_stream = stream; g_calls.last_rmsnorm_rows = rows;
    g_calls.last_rmsnorm_n = n; g_calls.last_rmsnorm_eps = eps;
    g_calls.last_rmsnorm_stride = w_row_stride; return g_calls.return_code;
}
int si_hip_gfx906_vec_argmax_f32(void * stream, const float *, int32_t *, int, int) {
    g_calls.argmax++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_qgemv_on_stream(void * stream, int w_type, const void *, const float *,
                                  float *, int rows, int cols, size_t row_bytes) {
    g_calls.qgemv++; g_calls.last_stream = stream; g_calls.last_qgemv_type = w_type;
    g_calls.last_qgemv_rows = rows; g_calls.last_qgemv_cols = cols;
    g_calls.last_qgemv_row_bytes = row_bytes; return g_calls.return_code;
}
int si_hip_gfx906_qgemm_on_stream(void * stream, int, const void *, const float *,
                                  float *, int, int, int, size_t) {
    g_calls.qgemm++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_fgemm_on_stream(void * stream, int, const void *, const float *,
                                  float *, int, int, int, size_t) {
    g_calls.fgemm++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_moe_softmax_f32(void * stream, const float *, float *, int tokens, int n_experts) {
    g_calls.softmax++; g_calls.last_stream = stream; g_calls.last_softmax_tokens = tokens;
    g_calls.last_softmax_experts = n_experts; return g_calls.return_code;
}
int si_hip_gfx906_moe_topk_renorm_f32(void * stream, const float *, int32_t *, float *,
                                      int, int, int top_k, float, int) {
    g_calls.topk++; g_calls.last_stream = stream; g_calls.last_topk_k = top_k;
    return g_calls.return_code;
}
int si_hip_gfx906_moe_grouped_on_stream(void * stream, const SiGfxMoeGroupedArgs * args) {
    g_calls.grouped++; g_calls.last_stream = stream;
    if (args) g_calls.last_grouped = *args;
    return g_calls.return_code;
}
int si_hip_gfx906_moe_shared_gate_f32(void * stream, const float *, const float *, float *,
                                      int tokens, int hidden) {
    g_calls.shared_gate++; g_calls.last_stream = stream;
    g_calls.last_sg_tokens = tokens; g_calls.last_sg_hidden = hidden;
    return g_calls.return_code;
}
int si_hip_gfx906_moe_shared_scale_add_f32(void * stream, float *, const float *, const float *,
                                           int tokens, int hidden) {
    g_calls.shared_scale_add++; g_calls.last_stream = stream;
    g_calls.last_sc_tokens = tokens; g_calls.last_sc_hidden = hidden;
    return g_calls.return_code;
}
int si_hip_gfx906_moe_weighted_combine_f32(void * stream, float *, const float *, const float *,
                                           int tokens, int top_k, int hidden, int initialize) {
    g_calls.weighted_combine++; g_calls.last_stream = stream;
    g_calls.last_wc_tokens = tokens; g_calls.last_wc_topk = top_k;
    g_calls.last_wc_hidden = hidden; g_calls.last_wc_init = initialize;
    return g_calls.return_code;
}
int si_hip_gfx906_vec_swiglu_f32(void * stream, const float *, const float *, float *, int) {
    g_calls.swiglu++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_vec_fill_zero_f32(void * stream, float *, int) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_vec_rope_partial_f32(void * stream, float *, const int32_t *, int,
                                      int, int, int, int, float) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_hc_prepare_f32(void * stream, const float *, float *, float *,
                                int, int, float, int) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_hc_mix_f32(void * stream, const float *, const float *, float *, int, int) {
    g_calls.hc_mix++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_hc_combine_f32(void * stream, float *, const float *, const float *, int, int) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_gdn_gate_f32(void * stream, const float *, const float *, const float *,
                              float *, float *, int, int, int) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_gdn_conv1d_silu_f32(void * stream, const float *, int, const float *,
                                     float *, float *, int, int, int, int, int) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_gdn_delta_f32(void * stream, const float *, const float *, const float *,
                               const float *, const float *, float *, float *,
                               int, int, int, int, int, int, float) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_gdn_gated_rmsnorm_f32(void * stream, const float *, const float *,
                                       const float *, float *, int, int, float, int) {
    g_calls.gdn_norm++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_ple_gate_f32(void * stream, const float *, const float *, const float *,
                              float *, float *, int, int) {
    g_calls.ple_gate++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_ple_conv_residual_f32(void * stream, const float *, const float *,
                                       const float *, float *, float *, float *,
                                       int, int, int, int) {
    g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_qsa_attn_qk_preprocess(void * stream, float *, float *,
                                        const float *, const float *, int, int,
                                        int, int, int, int, int, float, float) {
    g_calls.qsa_pre++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_qsa_attn_kv_append(void * stream, const float *, const float *,
                                    float *, float *, const int32_t *, int, int,
                                    int, int, int, int, int, int32_t *) {
    g_calls.qsa_append++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_qsa_attn_f32(void * stream, const float *, const float *, const float *,
                              const int32_t *, const int32_t *, const int32_t *,
                              float *, int32_t *, int, int, int, int, int, int,
                              int, int, int, int, int, int, float) {
    g_calls.qsa_attn++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_qsa_idx_append_pool(
    void * stream, const float * raw_new, float * raw_cache, float * pools, int M,
    int pos0, int cap_cells, int cap_pools, int idx_dim, int kpool,
    const float * norm_w, int rope_dim, float rope_base, float eps) {
    g_calls.idx_append++; g_calls.last_stream = stream;
    g_calls.last_ia_raw_new = raw_new; g_calls.last_ia_raw_cache = raw_cache;
    g_calls.last_ia_pools = pools; g_calls.last_ia_norm = norm_w;
    g_calls.last_ia_M = M; g_calls.last_ia_pos0 = pos0;
    g_calls.last_ia_cap_cells = cap_cells; g_calls.last_ia_cap_pools = cap_pools;
    g_calls.last_ia_idx_dim = idx_dim; g_calls.last_ia_kpool = kpool;
    g_calls.last_ia_rope_dim = rope_dim; g_calls.last_ia_rope_base = rope_base;
    g_calls.last_ia_eps = eps;
    return g_calls.return_code;
}
int si_hip_gfx906_qsa_idx_prepare_q(
    void * stream, const float * q_in, float * q_out, int M, int pos0, int n_heads,
    int idx_dim, const float * norm_w, int rope_dim, float rope_base, float eps) {
    g_calls.idx_prepare++; g_calls.last_stream = stream;
    g_calls.last_ip_qin = q_in; g_calls.last_ip_qout = q_out; g_calls.last_ip_norm = norm_w;
    g_calls.last_ip_M = M; g_calls.last_ip_pos0 = pos0;
    g_calls.last_ip_heads = n_heads; g_calls.last_ip_idx_dim = idx_dim;
    g_calls.last_ip_rope_dim = rope_dim; g_calls.last_ip_rope_base = rope_base;
    g_calls.last_ip_eps = eps;
    return g_calls.return_code;
}
int si_hip_gfx906_qsa_idx_select(
    void * stream, const float * q, const float * pools, float *, int32_t *, int32_t *,
    int32_t *, int32_t *, int64_t * stats_dev, int M, int pos0, int n_heads,
    int idx_dim, int kpool, int top_k_cells, int n_pool_stride, int pools_stride,
    int cells_stride, int dense_mode, float scale, int32_t * err_code_dev) {
    g_calls.idx_select++; g_calls.last_stream = stream;
    g_calls.last_is_q = q; g_calls.last_is_pools = pools;
    g_calls.last_is_stats = stats_dev; g_calls.last_is_err = err_code_dev;
    g_calls.last_is_M = M; g_calls.last_is_pos0 = pos0;
    g_calls.last_is_heads = n_heads; g_calls.last_is_idx_dim = idx_dim;
    g_calls.last_is_kpool = kpool; g_calls.last_is_topk = top_k_cells;
    g_calls.last_is_npool = n_pool_stride; g_calls.last_is_pstride = pools_stride;
    g_calls.last_is_cstride = cells_stride; g_calls.last_is_dense = dense_mode;
    g_calls.last_is_scale = scale;
    return g_calls.return_code;
}
int si_hip_gfx906_qsa_idx_stats_zero(void * stream, int64_t *) {
    g_calls.idx_zero++; g_calls.last_stream = stream; return g_calls.return_code;
}
int si_hip_gfx906_qsa_idx_dense_cells(
    void * stream, int32_t *, int32_t *, int64_t * stats_dev, int M, int pos0,
    int cells_stride, int cap_cells) {
    g_calls.idx_dense++; g_calls.last_stream = stream;
    g_calls.last_id_stats = stats_dev;
    g_calls.last_id_M = M; g_calls.last_id_pos0 = pos0;
    g_calls.last_id_cstride = cells_stride; g_calls.last_id_cap = cap_cells;
    return g_calls.return_code;
}
int si_hip_gfx906_moe_router_softmax_topk_f32(
    void * stream, const float * logits, float * probs, int32_t * topk_ids,
    float * topk_weights, int tokens, int n_experts, int top_k,
    float renorm_floor, int renorm) {
    g_calls.router_fused++; g_calls.last_stream = stream;
    g_calls.last_rf_logits = logits; g_calls.last_rf_probs = probs;
    g_calls.last_rf_ids = topk_ids; g_calls.last_rf_weights = topk_weights;
    g_calls.last_rf_tokens = tokens; g_calls.last_rf_n_experts = n_experts;
    g_calls.last_rf_top_k = top_k; g_calls.last_rf_floor = renorm_floor;
    g_calls.last_rf_renorm = renorm;
    return g_calls.return_code;
}
} // extern "C"

namespace {

struct Fixture {
    std::vector<uint8_t> xbuf = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> wbuf = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> ybuf = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> idxbuf = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> logits = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> probs = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> ids = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> weights = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> gate = std::vector<uint8_t>(4096, 0);
    std::vector<uint8_t> up = std::vector<uint8_t>(4096, 0);
    std::vector<uint8_t> down = std::vector<uint8_t>(4096, 0);
    std::vector<uint8_t> slotmap = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> tokexp = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> tokw = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> moe_out = std::vector<uint8_t>(256, 0);
    std::vector<uint8_t> shared_gate = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> ws = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> arena = std::vector<uint8_t>(256, 0);
    std::vector<uint8_t> qbuf = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> kpool = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> vpool = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> blocktable = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> qout = std::vector<uint8_t>(512, 0);
    std::vector<uint8_t> idx_new = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> idx_cache = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_pools = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_norm = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> idx_qin = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_qout = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_scores = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_sel = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_pcount = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> idx_cells = std::vector<uint8_t>(128, 0);
    std::vector<uint8_t> idx_ccount = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> idx_stats = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> idx_err = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> rlogits = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> rprobs = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> rids = std::vector<uint8_t>(64, 0);
    std::vector<uint8_t> rweights = std::vector<uint8_t>(64, 0);
    uint32_t gen_table[4] = {};

    std::vector<NonExpertParamRegion> regions;
    ExpertLayerRuntime expert{};
    ModelSlotView view{};
    ModelMountPlan plan{};

    void addRegion(const std::string & name, std::vector<uint8_t> & buf) {
        NonExpertParamRegion r;
        r.name = name;
        r.bytes = buf.size();
        r.device_ptr = buf.data();
        r.resident = true;
        regions.push_back(r);
    }
    void addTensor(const std::string & name, const std::string & region,
                   uint64_t bytes, const char * quant = "0") {
        (void)quant;
        plan.tensors.push_back({name, region, 0, bytes, 0, 0, 0});
    }
    Fixture() {
        addRegion("x", xbuf);
        addRegion("w", wbuf);
        addRegion("y", ybuf);
        addRegion("idx", idxbuf);
        addRegion("logits", logits);
        addRegion("probs", probs);
        addRegion("ids", ids);
        addRegion("weights", weights);
        addRegion("gate", gate);
        addRegion("up", up);
        addRegion("down", down);
        addRegion("slotmap", slotmap);
        addRegion("tokexp", tokexp);
        addRegion("tokw", tokw);
        addRegion("moe_out", moe_out);
        addRegion("shared_gate", shared_gate);
        addRegion("q", qbuf);
        addRegion("kpool", kpool);
        addRegion("vpool", vpool);
        addRegion("blocktable", blocktable);
        addRegion("qout", qout);
        addRegion("idx_new", idx_new);
        addRegion("idx_cache", idx_cache);
        addRegion("idx_pools", idx_pools);
        addRegion("idx_norm", idx_norm);
        addRegion("idx_qin", idx_qin);
        addRegion("idx_qout", idx_qout);
        addRegion("idx_scores", idx_scores);
        addRegion("idx_sel", idx_sel);
        addRegion("idx_pcount", idx_pcount);
        addRegion("idx_cells", idx_cells);
        addRegion("idx_ccount", idx_ccount);
        addRegion("idx_stats", idx_stats);
        addRegion("idx_err", idx_err);
        addRegion("rlogits", rlogits);
        addRegion("rprobs", rprobs);
        addRegion("rids", rids);
        addRegion("rweights", rweights);

        expert.layer = 0;
        expert.num_experts = 4;
        expert.reserved_slots = 2;
        expert.segment_bytes = 128;
        expert.slot_arena = arena.data();
        expert.generation_table = gen_table;

        view.slot_id = 0;
        view.generation = 11;
        view.model_id = "mi50-test";
        view.non_expert_regions = regions.data();
        view.non_expert_count = regions.size();
        view.expert_layers = &expert;
        view.expert_layer_count = 1;
        view.workspace = ws.data();
        view.workspace_bytes = ws.size();

        addTensor("x", "non_expert:x", 512);
        addTensor("w", "non_expert:w", 512);
        addTensor("y", "non_expert:y", 64);
        addTensor("idx", "non_expert:idx", 16);
        addTensor("logits", "non_expert:logits", 16);
        addTensor("probs", "non_expert:probs", 16);
        addTensor("ids", "non_expert:ids", 8);
        addTensor("weights", "non_expert:weights", 8);
        addTensor("gate", "non_expert:gate", 2176);
        addTensor("up", "non_expert:up", 2176);
        addTensor("down", "non_expert:down", 2176);
        addTensor("slotmap", "non_expert:slotmap", 16);
        addTensor("tokexp", "non_expert:tokexp", 8);
        addTensor("tokw", "non_expert:tokw", 8);
        addTensor("moe_out", "non_expert:moe_out", 128);
        addTensor("shared_gate", "non_expert:shared_gate", 64);
        addTensor("scratch", "workspace", 64);
        addTensor("arena", "expert:0", 16);
        addTensor("q", "non_expert:q", 64);
        addTensor("kpool", "non_expert:kpool", 512);
        addTensor("vpool", "non_expert:vpool", 512);
        addTensor("blocktable", "non_expert:blocktable", 16);
        addTensor("qout", "non_expert:qout", 64);
        addTensor("pvalue", "non_expert:q", 16);
        addTensor("idx_new", "non_expert:idx_new", 32);
        addTensor("idx_cache", "non_expert:idx_cache", 128);
        addTensor("idx_pools", "non_expert:idx_pools", 64);
        addTensor("idx_norm", "non_expert:idx_norm", 16);
        addTensor("idx_q_in", "non_expert:idx_qin", 64);
        addTensor("idx_q_out", "non_expert:idx_qout", 64);
        addTensor("idx_scores", "non_expert:idx_scores", 24);
        addTensor("idx_sel_pools", "non_expert:idx_sel", 16);
        addTensor("idx_pools_count", "non_expert:idx_pcount", 8);
        addTensor("idx_cells", "non_expert:idx_cells", 64);
        addTensor("idx_cells_count", "non_expert:idx_ccount", 8);
        addTensor("idx_stats", "non_expert:idx_stats", 24);
        addTensor("idx_err", "non_expert:idx_err", 4);
        addTensor("rlogits", "non_expert:rlogits", 32);
        addTensor("rprobs", "non_expert:rprobs", 32);
        addTensor("rids", "non_expert:rids", 16);
        addTensor("rweights", "non_expert:rweights", 16);

        plan.model_id = "mi50-test";
        auto addOp = [&](const std::string & name, const std::string & op,
                         std::vector<std::string> ins, std::vector<std::string> outs,
                         std::map<std::string, std::string> attrs) {
            ModelOpDesc d;
            d.name = name; d.op = op; d.inputs = std::move(ins);
            d.outputs = std::move(outs); d.attrs = std::move(attrs);
            plan.operations.push_back(std::move(d));
        };
        addOp("rmsnorm", "vec.rmsnorm", {"x", "w"}, {"y"},
              {{"rows", "1"}, {"n", "4"}, {"eps", "1e-5"}, {"w_row_stride", "0"}});
        addOp("argmax", "vec.argmax", {"y"}, {"idx"}, {{"rows", "1"}, {"n", "4"}});
        addOp("gemm", "gemm", {"w", "x"}, {"y"},
              {{"w_type", "8"}, {"rows", "4"}, {"cols", "32"}, {"m", "1"},
               {"row_bytes", "34"}});
        addOp("softmax", "moe.softmax", {"logits"}, {"probs"},
              {{"tokens", "1"}, {"n_experts", "4"}});
        addOp("topk", "moe.topk", {"probs"}, {"ids", "weights"},
              {{"tokens", "1"}, {"n_experts", "4"}, {"top_k", "2"},
               {"renorm_floor", "1e-6"}, {"renorm", "1"}});
        addOp("grouped", "moe.grouped",
              {"gate", "up", "down", "slotmap", "tokexp", "tokw", "x", "scratch"},
              {"moe_out"},
              {{"w_type", "8"}, {"down_w_type", "0"}, {"n_tokens", "1"},
               {"top_k", "2"}, {"n_slots", "2"}, {"n_experts", "4"},
               {"hidden", "32"}, {"ff", "32"}, {"slot_stride_gate_up", "1088"},
               {"slot_stride_down", "1088"}, {"scratch_bytes", "64"}});
        addOp("sharedgate", "moe.shared_gate", {"x", "w"}, {"shared_gate"},
              {{"tokens", "1"}, {"hidden", "4"}});
        addOp("sharedscale", "moe.shared_scale_add", {"moe_out", "down", "shared_gate"},
              {"moe_out"}, {{"tokens", "1"}, {"hidden", "4"}});
        addOp("weighted", "moe.weighted_combine", {"moe_out", "down", "weights"},
              {"moe_out"},
              {{"tokens", "1"}, {"top_k", "2"}, {"hidden", "4"}, {"initialize", "1"}});
        addOp("add", "vec.add", {"x", "y"}, {"y"}, {{"n", "8"}});
        addOp("swiglu", "vec.swiglu", {"x", "y"}, {"y"}, {{"n", "8"}});
        addOp("hcmix", "hc.mix", {"x", "y"}, {"y"}, {{"hc", "2"}, {"hidden", "4"}});
        addOp("gdnnorm", "gdn.gated_rmsnorm", {"y", "x", "q"}, {"y"},
              {{"n_v_heads", "1"}, {"v_dim", "4"}, {"eps", "1e-5"},
               {"w_row_stride", "0"}});
        addOp("plegate", "ple.gate", {"x", "y", "pvalue"}, {"qout"},
              {{"hc", "2"}, {"hidden", "4"}});
        addOp("qsapre", "qsa.qk_preprocess", {"q", "y"}, {},
              {{"M", "1"}, {"pos0", "0"}, {"n_heads", "1"}, {"n_kv_heads", "1"},
               {"head_dim", "4"}, {"has_gate", "0"}, {"rope_dim", "4"},
               {"rope_base", "10000"}, {"eps", "1e-5"}});
        addOp("qsaappend", "qsa.kv_append",
              {"x", "y", "kpool", "vpool", "blocktable"}, {},
              {{"M", "1"}, {"pos0", "0"}, {"page_tokens", "4"}, {"kv_dim", "4"},
               {"n_phys_pages", "2"}, {"n_logical_pages", "2"},
               {"page_stride_elems", "16"}});
        addOp("qsaattn", "qsa.attn", {"q", "kpool", "vpool", "blocktable"}, {"qout"},
              {{"M", "1"}, {"pos0", "0"}, {"n_heads", "1"}, {"n_kv_heads", "1"},
               {"head_dim", "4"}, {"page_tokens", "4"}, {"n_phys_pages", "2"},
               {"n_logical_pages", "2"}, {"page_stride_elems", "16"},
               {"cells_stride", "0"}, {"dense", "1"}, {"has_gate", "0"},
               {"scale", "0.5"}});
        addOp("idxstatszero", "qsa.idx_stats_zero", {"idx_stats"}, {}, {});
        addOp("idxappend", "qsa.idx_append_pool",
              {"idx_new", "idx_cache", "idx_pools", "idx_norm"}, {},
              {{"M", "2"}, {"pos0", "4"}, {"cap_cells", "8"}, {"cap_pools", "4"},
               {"idx_dim", "4"}, {"kpool", "2"}, {"rope_dim", "4"},
               {"rope_base", "10000"}, {"eps", "1e-5"}});
        addOp("idxprep", "qsa.idx_prepare_q", {"idx_q_in", "idx_norm"}, {"idx_q_out"},
              {{"M", "2"}, {"pos0", "4"}, {"n_heads", "2"}, {"idx_dim", "4"},
               {"rope_dim", "4"}, {"rope_base", "10000"}, {"eps", "1e-5"}});
        addOp("idxselect", "qsa.idx_select",
              {"idx_q_out", "idx_pools", "idx_stats", "idx_err"},
              {"idx_scores", "idx_sel_pools", "idx_pools_count", "idx_cells",
               "idx_cells_count"},
              {{"M", "2"}, {"pos0", "4"}, {"n_heads", "2"}, {"idx_dim", "4"},
               {"kpool", "2"}, {"top_k_cells", "4"}, {"n_pool_stride", "3"},
               {"pools_stride", "2"}, {"cells_stride", "5"}, {"dense", "0"},
               {"scale", "0.5"}});
        addOp("idxdense", "qsa.idx_dense_cells", {"idx_stats"},
              {"idx_cells", "idx_cells_count"},
              {{"M", "2"}, {"pos0", "4"}, {"cells_stride", "6"},
               {"cap_cells", "8"}});
        addOp("routerfused", "moe.router_softmax_topk", {"rlogits"},
              {"rprobs", "rids", "rweights"},
              {{"tokens", "2"}, {"n_experts", "4"}, {"top_k", "2"},
               {"renorm_floor", "6.103515625e-5"}, {"renorm", "1"}});
    }
};

void resetCalls() { g_calls = Calls{}; }

void testAutomationFlow() {
    resetCalls();
    Fixture f;
    Mi50BackendSlotPlugin plugin;
    void * script = nullptr;
    std::string err;
    check(plugin.generateScript(f.view, f.plan, nullptr, 0, &script, &err),
          "MI50 generateScript succeeds");
    check(script != nullptr && plugin.opCount(script) == 23, "twenty-three MI50 ops compiled");
    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0xabc);
    req.expected_generation = 11;
    check(plugin.runToken(script, req, &err), "MI50 runToken succeeds");
    check(g_calls.rmsnorm == 1 && g_calls.last_stream == req.stream,
          "rmsnorm launched on request stream");
    check(g_calls.last_rmsnorm_rows == 1 && g_calls.last_rmsnorm_n == 4 &&
              g_calls.last_rmsnorm_stride == 0,
          "rmsnorm attrs forwarded");
    check(g_calls.argmax == 1, "argmax launched");
    check(g_calls.qgemv == 1 && g_calls.last_qgemv_type == 8 &&
              g_calls.last_qgemv_rows == 4 && g_calls.last_qgemv_cols == 32 &&
              g_calls.last_qgemv_row_bytes == 34, "qgemv launched with attrs");
    check(g_calls.softmax == 1 && g_calls.last_softmax_tokens == 1 &&
              g_calls.last_softmax_experts == 4, "moe.softmax launched");
    check(g_calls.topk == 1 && g_calls.last_topk_k == 2, "moe.topk launched");
    check(g_calls.grouped == 1 && g_calls.last_grouped.n_tokens == 1 &&
              g_calls.last_grouped.top_k == 2 && g_calls.last_grouped.hidden == 32 &&
              g_calls.last_grouped.ff == 32 && g_calls.last_grouped.scratch != nullptr &&
              g_calls.last_grouped.scratch_bytes == 64,
          "moe.grouped args assembled");
    check(g_calls.shared_gate == 1 && g_calls.last_sg_tokens == 1 &&
              g_calls.last_sg_hidden == 4, "moe.shared_gate launched with attrs");
    check(g_calls.shared_scale_add == 1 && g_calls.last_sc_tokens == 1 &&
              g_calls.last_sc_hidden == 4, "moe.shared_scale_add launched with attrs");
    check(g_calls.weighted_combine == 1 && g_calls.last_wc_tokens == 1 &&
              g_calls.last_wc_topk == 2 && g_calls.last_wc_hidden == 4 &&
              g_calls.last_wc_init == 1, "moe.weighted_combine launched with attrs");
    check(g_calls.idx_zero == 1 && g_calls.idx_append == 1 &&
              g_calls.idx_prepare == 1 && g_calls.idx_select == 1 &&
              g_calls.idx_dense == 1 && g_calls.last_stream == req.stream,
          "QSA indexer ops launched on request stream");
    check(g_calls.last_ia_M == 2 && g_calls.last_ia_pos0 == 4 &&
              g_calls.last_ia_cap_cells == 8 && g_calls.last_ia_cap_pools == 4 &&
              g_calls.last_ia_idx_dim == 4 && g_calls.last_ia_kpool == 2 &&
              g_calls.last_ia_rope_dim == 4 && g_calls.last_ia_rope_base == 10000.0f &&
              g_calls.last_ia_eps == 1e-5f, "qsa.idx_append_pool attrs forwarded");
    check(g_calls.last_ip_M == 2 && g_calls.last_ip_pos0 == 4 &&
              g_calls.last_ip_heads == 2 && g_calls.last_ip_idx_dim == 4 &&
              g_calls.last_ip_rope_dim == 4 && g_calls.last_ip_rope_base == 10000.0f &&
              g_calls.last_ip_eps == 1e-5f, "qsa.idx_prepare_q attrs forwarded");
    check(g_calls.last_is_M == 2 && g_calls.last_is_pos0 == 4 &&
              g_calls.last_is_heads == 2 && g_calls.last_is_idx_dim == 4 &&
              g_calls.last_is_kpool == 2 && g_calls.last_is_topk == 4 &&
              g_calls.last_is_npool == 3 && g_calls.last_is_pstride == 2 &&
              g_calls.last_is_cstride == 5 && g_calls.last_is_dense == 0 &&
              g_calls.last_is_scale == 0.5f, "qsa.idx_select attrs forwarded");
    check(g_calls.last_id_M == 2 && g_calls.last_id_pos0 == 4 &&
              g_calls.last_id_cstride == 6 && g_calls.last_id_cap == 8,
          "qsa.idx_dense_cells attrs forwarded");
    check(g_calls.last_ia_raw_new == f.idx_new.data() &&
              g_calls.last_ia_raw_cache == f.idx_cache.data() &&
              g_calls.last_ia_pools == f.idx_pools.data() &&
              g_calls.last_ia_norm == f.idx_norm.data(),
          "qsa.idx_append_pool pointers forwarded");
    check(g_calls.last_ip_qin == f.idx_qin.data() &&
              g_calls.last_ip_qout == f.idx_qout.data() &&
              g_calls.last_ip_norm == f.idx_norm.data(),
          "qsa.idx_prepare_q pointers forwarded");
    check(g_calls.last_is_q == f.idx_qout.data() &&
              g_calls.last_is_pools == f.idx_pools.data() &&
              g_calls.last_is_stats == f.idx_stats.data() &&
              g_calls.last_is_err == f.idx_err.data(),
          "qsa.idx_select pointers forwarded");
    check(g_calls.last_id_stats == f.idx_stats.data(),
          "qsa.idx_dense_cells stats pointer forwarded");
    check(g_calls.router_fused == 1 && g_calls.last_stream == req.stream &&
              g_calls.last_rf_logits == f.rlogits.data() &&
              g_calls.last_rf_probs == f.rprobs.data() &&
              g_calls.last_rf_ids == f.rids.data() &&
              g_calls.last_rf_weights == f.rweights.data() &&
              g_calls.last_rf_tokens == 2 && g_calls.last_rf_n_experts == 4 &&
              g_calls.last_rf_top_k == 2 &&
              g_calls.last_rf_floor == 6.103515625e-5f &&
              g_calls.last_rf_renorm == 1,
          "moe.router_softmax_topk attrs/pointers/stream forwarded");
    check(g_calls.add == 1, "vec.add launched");
    check(g_calls.swiglu == 1 && g_calls.hc_mix == 1 && g_calls.qsa_attn == 1 &&
              g_calls.gdn_norm == 1 && g_calls.ple_gate == 1 &&
              g_calls.qsa_pre == 1 && g_calls.qsa_append == 1,
          "extended vec/hc/qsa/gdn/ple ops launched");
    plugin.destroyScript(script);
}

void testErrors() {
    resetCalls();
    Fixture f;
    Mi50BackendSlotPlugin plugin;
    std::string err;
    void * script = nullptr;

    ModelMountPlan bad = f.plan;
    bad.operations[0].attrs.erase("rows");
    check(!plugin.generateScript(f.view, bad, nullptr, 0, &script, &err),
          "missing attr rejected");
    check(err.find("rows") != std::string::npos, "missing attr named in error");

    bad = f.plan;
    bad.operations[2].attrs["rows"] = "999";
    check(!plugin.generateScript(f.view, bad, nullptr, 0, &script, &err),
          "too-small tensor rejected");

    bad = f.plan;
    bad.operations[5].inputs.pop_back();
    bad.operations[5].inputs.pop_back();
    check(!plugin.generateScript(f.view, bad, nullptr, 0, &script, &err),
          "moe.grouped missing x/scratch inputs rejected");

    auto expectReject = [&](const ModelMountPlan & p, const char * what) {
        void * s = nullptr;
        check(!plugin.generateScript(f.view, p, nullptr, 0, &s, &err), what);
    };
    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.topk") op.attrs["renorm_floor"] = "0";
    }
    expectReject(bad, "moe.topk renorm_floor <= 0 rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "gdn.gated_rmsnorm") op.inputs.pop_back();
    }
    expectReject(bad, "gdn.gated_rmsnorm missing norm_w rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.attn") op.attrs["page_stride_elems"] = "8";
    }
    expectReject(bad, "qsa.attn page_stride below page_tokens*kv_dim rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.kv_append") op.attrs["page_stride_elems"] = "8";
    }
    expectReject(bad, "qsa.kv_append page_stride below page_tokens*kv_dim rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.grouped") op.attrs["slot_stride_gate_up"] = "100";
    }
    expectReject(bad, "moe.grouped stride mismatch rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "pvalue") t.bytes = 8;
    }
    expectReject(bad, "ple.gate value smaller than hidden rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "vec.rmsnorm") op.attrs["eps"] = "0";
    }
    expectReject(bad, "vec.rmsnorm eps == 0 rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.shared_gate") op.attrs.erase("hidden");
    }
    expectReject(bad, "moe.shared_gate missing hidden rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.shared_scale_add") op.attrs["hidden"] = "999";
    }
    expectReject(bad, "moe.shared_scale_add too-small out rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.weighted_combine") op.attrs["initialize"] = "2";
    }
    expectReject(bad, "moe.weighted_combine invalid initialize rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.shared_scale_add") op.inputs[0] = "y";
    }
    expectReject(bad, "moe.shared_scale_add non-aliased out rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.weighted_combine") op.inputs[0] = "y";
    }
    expectReject(bad, "moe.weighted_combine non-aliased out rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_append_pool") op.attrs["cap_cells"] = "4";
    }
    expectReject(bad, "qsa.idx_append_pool cap_cells overflow rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_append_pool") op.attrs["rope_dim"] = "3";
    }
    expectReject(bad, "qsa.idx_append_pool odd rope_dim rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_append_pool") op.attrs["rope_dim"] = "6";
    }
    expectReject(bad, "qsa.idx_append_pool rope_dim above idx_dim rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_append_pool") op.attrs["cap_pools"] = "2";
    }
    expectReject(bad, "qsa.idx_append_pool cap_pools overflow rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_append_pool") op.attrs["idx_dim"] = "15360";
    }
    expectReject(bad, "qsa.idx_append_pool dynamic smem limit rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "idx_pools") t.bytes = 32;
    }
    expectReject(bad, "qsa.idx_append_pool too-small pools rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_append_pool") op.attrs.erase("kpool");
    }
    expectReject(bad, "qsa.idx_append_pool missing kpool rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "idx_new") t.bytes = 16;
    }
    expectReject(bad, "qsa.idx_append_pool too-small raw_new rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_prepare_q") op.attrs["rope_dim"] = "3";
    }
    expectReject(bad, "qsa.idx_prepare_q odd rope_dim rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "idx_q_out") t.bytes = 32;
    }
    expectReject(bad, "qsa.idx_prepare_q too-small q_out rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_select") op.attrs["n_pool_stride"] = "2";
    }
    expectReject(bad, "qsa.idx_select n_pool_stride below max_n_pool rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_select") op.attrs["pools_stride"] = "1";
    }
    expectReject(bad, "qsa.idx_select pools_stride below top pools rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_select") op.attrs["cells_stride"] = "4";
    }
    expectReject(bad, "qsa.idx_select cells_stride below need_cells rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_select") op.attrs["dense"] = "1";
    }
    expectReject(bad, "qsa.idx_select dense cells_stride below pos0+M rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_dense_cells") op.attrs["cap_cells"] = "5";
    }
    expectReject(bad, "qsa.idx_dense_cells cap_cells below pos0+M rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_dense_cells") op.attrs["cells_stride"] = "5";
    }
    expectReject(bad, "qsa.idx_dense_cells cells_stride below pos0+M rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "idx_stats") t.bytes = 16;
    }
    expectReject(bad, "qsa.idx_stats_zero too-small stats rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "idx_scores") t.bytes = 16;
    }
    expectReject(bad, "qsa.idx_select too-small scores_out rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "idx_cells") t.bytes = 32;
    }
    expectReject(bad, "qsa.idx_select too-small cells rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_prepare_q") op.attrs["M"] = "0";
    }
    expectReject(bad, "qsa.idx_prepare_q M<=0 rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_prepare_q") {
            op.attrs["M"] = "1073741824";
            op.attrs["n_heads"] = "4";
        }
    }
    expectReject(bad, "qsa.idx_prepare_q M*n_heads int overflow rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "qsa.idx_dense_cells") op.attrs["pos0"] = "-1";
    }
    expectReject(bad, "qsa.idx_dense_cells pos0<0 rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.router_softmax_topk") op.attrs.erase("top_k");
    }
    expectReject(bad, "moe.router_softmax_topk missing top_k rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.router_softmax_topk") op.attrs["top_k"] = "5";
    }
    expectReject(bad, "moe.router_softmax_topk top_k > n_experts rejected");

    bad = f.plan;
    for (auto & op : bad.operations) {
        if (op.op == "moe.router_softmax_topk") op.attrs["renorm_floor"] = "0";
    }
    expectReject(bad, "moe.router_softmax_topk renorm_floor<=0 rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "rlogits") t.bytes = 16;
    }
    expectReject(bad, "moe.router_softmax_topk too-small logits rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "rids") t.bytes = 8;
    }
    expectReject(bad, "moe.router_softmax_topk too-small topk_ids rejected");

    bad = f.plan;
    for (auto & t : bad.tensors) {
        if (t.name == "rweights") t.bytes = 8;
    }
    expectReject(bad, "moe.router_softmax_topk too-small topk_weights rejected");

    resetCalls();
    g_calls.return_code = -7;
    check(plugin.generateScript(f.view, f.plan, nullptr, 0, &script, &err),
          "generate before injected launch failure");
    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0x1);
    check(!plugin.runToken(script, req, &err), "kernel error propagates");
    plugin.destroyScript(script);
    g_calls.return_code = 0;
}

void testQsaIdxOptionalInputPaths() {
    resetCalls();
    Fixture f;
    ModelMountPlan plan = f.plan;
    plan.operations.clear();
    auto add = [&](const std::string & name, const std::string & op,
                   std::vector<std::string> ins, std::vector<std::string> outs,
                   std::map<std::string, std::string> attrs) {
        ModelOpDesc d;
        d.name = name; d.op = op; d.inputs = std::move(ins);
        d.outputs = std::move(outs); d.attrs = std::move(attrs);
        plan.operations.push_back(std::move(d));
    };
    add("idxappend", "qsa.idx_append_pool", {"idx_new", "idx_cache", "idx_pools"}, {},
        {{"M", "2"}, {"pos0", "4"}, {"cap_cells", "8"}, {"cap_pools", "4"},
         {"idx_dim", "4"}, {"kpool", "2"}, {"rope_dim", "4"},
         {"rope_base", "10000"}, {"eps", "1e-5"}});
    add("idxprep", "qsa.idx_prepare_q", {"idx_q_in"}, {"idx_q_out"},
        {{"M", "2"}, {"pos0", "4"}, {"n_heads", "2"}, {"idx_dim", "4"},
         {"rope_dim", "4"}, {"rope_base", "10000"}, {"eps", "1e-5"}});
    add("idxselect", "qsa.idx_select", {"idx_q_out", "idx_pools"},
        {"idx_scores", "idx_sel_pools", "idx_pools_count", "idx_cells",
         "idx_cells_count"},
        {{"M", "2"}, {"pos0", "4"}, {"n_heads", "2"}, {"idx_dim", "4"},
         {"kpool", "2"}, {"top_k_cells", "4"}, {"n_pool_stride", "3"},
         {"pools_stride", "2"}, {"cells_stride", "5"}, {"scale", "0.5"}});
    add("idxdense", "qsa.idx_dense_cells", {}, {"idx_cells", "idx_cells_count"},
        {{"M", "2"}, {"pos0", "4"}, {"cells_stride", "6"}, {"cap_cells", "8"}});
    Mi50BackendSlotPlugin plugin;
    void * script = nullptr;
    std::string err;
    check(plugin.generateScript(f.view, plan, nullptr, 0, &script, &err),
          "QSA indexer optional-input plan generates");
    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0x5151);
    check(script != nullptr && plugin.runToken(script, req, &err),
          "QSA indexer optional-input plan runs");
    check(g_calls.idx_append == 1 && g_calls.last_ia_norm == nullptr &&
              g_calls.idx_prepare == 1 && g_calls.last_ip_norm == nullptr &&
              g_calls.idx_select == 1 && g_calls.last_is_stats == nullptr &&
              g_calls.last_is_err == nullptr && g_calls.idx_dense == 1 &&
              g_calls.last_id_stats == nullptr && g_calls.last_stream == req.stream,
          "QSA indexer optional inputs map to null pointers");
    if (script) plugin.destroyScript(script);
}

void testMoeRouterDefaults() {
    resetCalls();
    Fixture f;
    ModelMountPlan plan = f.plan;
    plan.operations.clear();
    ModelOpDesc d;
    d.name = "routerfused";
    d.op = "moe.router_softmax_topk";
    d.inputs = {"rlogits"};
    d.outputs = {"rprobs", "rids", "rweights"};
    d.attrs = {{"tokens", "2"}, {"n_experts", "4"}, {"top_k", "2"}};
    plan.operations.push_back(std::move(d));
    Mi50BackendSlotPlugin plugin;
    void * script = nullptr;
    std::string err;
    check(plugin.generateScript(f.view, plan, nullptr, 0, &script, &err),
          "moe.router_softmax_topk default attrs plan generates");
    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0x6262);
    check(script != nullptr && plugin.runToken(script, req, &err),
          "moe.router_softmax_topk default attrs plan runs");
    check(g_calls.router_fused == 1 && g_calls.last_rf_floor == 1e-6f &&
              g_calls.last_rf_renorm == 1 && g_calls.last_stream == req.stream,
          "moe.router_softmax_topk defaults applied");
    if (script) plugin.destroyScript(script);
}

void testCFactory() {
    resetCalls();
    void * raw = si_mi50_backend_slot_plugin_create();
    check(raw != nullptr, "C ABI factory creates plugin");
    if (!raw) return;
    auto * derived = static_cast<Mi50BackendSlotPlugin *>(raw);
    auto * plugin = static_cast<IBackendSlotPlugin *>(derived);
    auto * exec = static_cast<IBackendSlotExecutor *>(derived);
    Fixture f;
    void * script = nullptr;
    std::string err;
    check(plugin->generateScript(f.view, f.plan, nullptr, 0, &script, &err),
          "factory plugin generates script");
    BackendRunRequest req;
    req.stream = reinterpret_cast<void *>(0x9);
    check(exec->runToken(script, req, &err), "factory plugin executes script");
    plugin->destroyScript(script);
    si_mi50_backend_slot_plugin_destroy(raw);
}

} // namespace

int main() {
    testAutomationFlow();
    testErrors();
    testQsaIdxOptionalInputPaths();
    testMoeRouterDefaults();
    testCFactory();
    if (g_fails != 0) {
        std::printf("test_gfx906_automation: %d FAILURES\n", g_fails);
        return 1;
    }
    std::printf("test_gfx906_automation: OK\n");
    return 0;
}
