// Qwen4 unified device-graph layer: shared plan machinery + decode integration.
//
// The graph body is the device-resident decode layer stack without host
// boundaries.  Host-only state transfers (embeddings/PLE uploads, Mode A pool
// accounting, PageManager appends/block-table maps, boundary downloads) are
// performed before/after replay, while all captured kernels bind fixed plan
// buffers so replay never depends on host pointer churn.
#include "runtime/qwen4_graph_internal.hpp"

#include "gpu/gpu_graph.hpp"
#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_vec.hpp"
#include "model/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace si {

thread_local Qwen4GraphBodyCtx * qwen4_graph_tl_ctx = nullptr;

namespace {



bool graph_log_on() {
    static const bool on = [] {
        const char * v = std::getenv("SI_HIP_GRAPH_LOG");
        return v && v[0] == '1';
    }();
    return on;
}

int env_int_or(const char * name, int fallback) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    return std::atoi(v);
}

size_t align64(size_t v) { return (v + 63u) & ~static_cast<size_t>(63u); }

bool same_kv_view(const W4SplitKvView & a, const W4SplitKvView & b) {
    return a.k_pool == b.k_pool && a.v_pool == b.v_pool &&
           a.physical_pages == b.physical_pages &&
           a.page_tokens == b.page_tokens && a.kv_dim == b.kv_dim &&
           a.page_stride_elems == b.page_stride_elems &&
           a.slab_bytes == b.slab_bytes;
}

const char * attn_env_group() {
    const char * v = std::getenv("SI_QSA_ATTN_GROUP");
    return (v && v[0]) ? v : nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------
// Pinned staging
// ---------------------------------------------------------------------------
bool GraphPinned::ensure(size_t need) {
    if (need == 0) need = 64;
    const size_t want = (need + 4095u) & ~static_cast<size_t>(4095u);
    if (raw && cap >= want) return true;
    reset();
    void * p = nullptr;
    if (posix_memalign(&p, 4096, want) != 0 || !p) return false;
    std::memset(p, 0, want);
    raw = p;
    cap = want;
    const int rc = gpu_host_register(raw, cap);
    owned = (rc == 0);
    return true;
}

void GraphPinned::reset() {
    if (!raw) return;
    if (owned) gpu_host_unregister(raw);
    std::free(raw);
    raw = nullptr;
    cap = 0;
    owned = false;
}

// ---------------------------------------------------------------------------
// Shared plan state
// ---------------------------------------------------------------------------
Qwen4GraphState * qgraph_state(Qwen4Engine::Impl & e, bool create) {
    if (!e.graph_state && create) e.graph_state = new Qwen4GraphState();
    return e.graph_state;
}

uint64_t qgraph_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

void qgraph_clear_plan_graphs(GraphPlanBufs & P) {
    qgraph_clear_plan_cache(P);
    const size_t map_elems = static_cast<size_t>(P.n_layer) * P.n_exp;
    if (!P.map_prev.empty()) P.map_prev.assign(map_elems, -999999);
    if (!P.bt_prev.empty()) P.bt_prev.assign(P.bt_prev.size(), -999999);
}

void qgraph_release_plan(Qwen4Engine::Impl & e, GraphPlanBufs & P) {
    if (e.gpu) {
        (void)gpu_compute_sync(e.gpu);
        (void)gpu_copy_sync(e.gpu);
        if (P.map_dev) gpu_free(e.gpu, P.map_dev, P.map_bytes);
        if (P.tok_exp_dev) gpu_free(e.gpu, P.tok_exp_dev, P.tok_exp_bytes);
        if (P.tok_w_dev) gpu_free(e.gpu, P.tok_w_dev, P.tok_w_bytes);
        if (P.probs_dev) gpu_free(e.gpu, P.probs_dev, P.probs_bytes);
        if (P.bt_dev) gpu_free(e.gpu, P.bt_dev, P.bt_bytes);
    }
    qgraph_clear_plan_cache(P);
    P.map_dev = nullptr;
    P.tok_exp_dev = nullptr;
    P.tok_w_dev = nullptr;
    P.probs_dev = nullptr;
    P.bt_dev = nullptr;
    P.map_bytes = P.tok_exp_bytes = P.tok_w_bytes = P.probs_bytes = P.bt_bytes = 0;
    P.bt_off.clear();
    P.bt_len.clear();
    P.bt_max_len = 0;
    P.map_stage.reset();
    P.bt_stage.reset();
    P.map_prev.clear();
    P.bt_prev.clear();
    P.kv_views.clear();
    P.n_layer = P.n_exp = P.topk = 0;
}

bool qgraph_prepare_plan(Qwen4Engine::Impl & e, GraphPlanBufs & P) {
    if (!e.gpu || !e.chain || !e.runtime_) return false;
    const int nl = e.cfg.n_layer;
    const int n_exp = e.cfg.n_experts;
    const int topk = e.cfg.n_experts_used;
    if (nl <= 0 || n_exp <= 0 || topk <= 0) return false;
    std::vector<int> bt_lens(static_cast<size_t>(nl), 0);
    std::vector<W4SplitKvView> views(static_cast<size_t>(nl));
    bool geometry_same = (P.n_layer == nl && P.n_exp == n_exp && P.topk == topk &&
                          static_cast<int>(P.bt_len.size()) == nl);
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        auto * pm = e.runtime_->pageManagerForLayer(il);
        if (!pm) return false;
        const int ml = pm->config().max_logical_pages;
        if (ml <= 0) return false;
        bt_lens[static_cast<size_t>(il)] = ml;
        W4SplitKvView v = e.chain->bindSplitKv(pm);
        if (!v.k_pool || !v.v_pool || v.physical_pages <= 0 || v.page_tokens <= 0)
            return false;
        views[static_cast<size_t>(il)] = v;
        if (geometry_same && ml != P.bt_len[static_cast<size_t>(il)])
            geometry_same = false;
    }
    if (!geometry_same) {
        qgraph_release_plan(e, P);
        P.n_layer = nl;
        P.counter_deltas.clear();
        P.n_exp = n_exp;
        P.topk = topk;
        P.bt_off.assign(static_cast<size_t>(nl), 0);
        P.bt_len = bt_lens;
        int total_ints = 0;
        int max_len = 0;
        for (int il = 0; il < nl; ++il) {
            P.bt_off[static_cast<size_t>(il)] = total_ints;
            total_ints += bt_lens[static_cast<size_t>(il)];
            max_len = std::max(max_len, bt_lens[static_cast<size_t>(il)]);
        }
        P.bt_max_len = max_len;
        P.map_bytes = static_cast<size_t>(nl) * n_exp * sizeof(int32_t);
        P.tok_exp_bytes = static_cast<size_t>(nl) * topk * sizeof(int32_t);
        P.tok_w_bytes = static_cast<size_t>(nl) * topk * sizeof(float);
        P.probs_bytes = static_cast<size_t>(nl) * n_exp * sizeof(float);
        P.bt_bytes = static_cast<size_t>(total_ints) * sizeof(int32_t);
        P.map_dev = static_cast<int32_t *>(gpu_alloc(e.gpu, P.map_bytes));
        P.tok_exp_dev = static_cast<int32_t *>(gpu_alloc(e.gpu, P.tok_exp_bytes));
        P.tok_w_dev = static_cast<float *>(gpu_alloc(e.gpu, P.tok_w_bytes));
        P.probs_dev = static_cast<float *>(gpu_alloc(e.gpu, P.probs_bytes));
        P.bt_dev = total_ints > 0
                       ? static_cast<int32_t *>(gpu_alloc(e.gpu, P.bt_bytes))
                       : nullptr;
        if (!P.map_dev || !P.tok_exp_dev || !P.tok_w_dev || !P.probs_dev ||
            (total_ints > 0 && !P.bt_dev)) {
            qgraph_release_plan(e, P);
            return false;
        }
        if (!P.map_stage.ensure(P.map_bytes) ||
            !P.bt_stage.ensure(P.bt_bytes > 0 ? P.bt_bytes : sizeof(int32_t))) {
            qgraph_release_plan(e, P);
            return false;
        }
        P.map_prev.assign(static_cast<size_t>(nl) * n_exp, -999999);
        P.bt_prev.assign(static_cast<size_t>(total_ints), -999999);
        P.kv_views.assign(static_cast<size_t>(nl), W4SplitKvView{});
    }
    bool view_changed = false;
    if (static_cast<int>(P.kv_views.size()) != nl)
        P.kv_views.assign(static_cast<size_t>(nl), W4SplitKvView{});
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        if (!same_kv_view(views[static_cast<size_t>(il)],
                          P.kv_views[static_cast<size_t>(il)])) {
            view_changed = true;
        }
    }
    if (view_changed) {
        qgraph_clear_plan_cache(P);
        P.kv_views = views;
    }
    return true;
}

bool qgraph_plan_attention(Qwen4Engine::Impl & e,
                           const Qwen4Engine::Impl::LayerW & L,
                           PageManager * pm, const W4SplitKvView & view,
                           int pos0, int M, bool dense_arg,
                           Qwen4GraphAttnPlan * out) {
    if (!out || !pm) return false;
    const Qwen4Config & cfg = e.cfg;
    const int hd = cfg.head_dim;
    const int nq = cfg.n_heads;
    const int nkv = cfg.n_kv_heads;
    const int kv_dim = nkv * hd;
    if (nq <= 0 || nkv <= 0 || hd <= 0 || nq % nkv != 0) return false;
    const PageManagerConfig & pc = pm->config();
    const int page_tokens = pc.page_tokens > 0 ? pc.page_tokens : 1;
    const int kv_elem_bytes = pc.kv_elem_bytes > 0 ? pc.kv_elem_bytes : 4;
    const int pstride = view.page_stride_elems > 0
                            ? view.page_stride_elems
                            : page_tokens * kv_dim;
    const char * fenv = std::getenv("SI_QSA_FAST");
    const bool fast_off = fenv && fenv[0] == '0';
    const bool fast_f32_on = fenv && fenv[0] == '1';
    const bool shape_ok = (hd == 64 || hd == 128 || hd == 256) &&
                          (kv_dim % 4 == 0) && (pstride % 4 == 0);
    bool fast = false;
    if (kv_elem_bytes == 2)
        fast = !fast_off && shape_ok;
    else
        fast = !fast_off && fast_f32_on && shape_ok;
    out->dense_arg = dense_arg;
    if (!fast) {
        out->kind = 0;
        out->variant = kv_elem_bytes;
        out->num_splits = 1;
        out->gh = 0;
        return true;
    }
    if (static_cast<size_t>(L.qsa_idx) >= e.qsa_dev.size()) return false;
    const auto & qd = e.qsa_dev[static_cast<size_t>(L.qsa_idx)];
    const int max_logical = pc.max_logical_pages;
    const int nvis_max = dense_arg
                             ? (pos0 + 1)
                             : std::min(pos0 + 1, page_tokens * max_logical);
    int num_splits = 1;
    if (M == 1 && nvis_max >= 96) {
        const int target = std::max(1, 64 / nq);
        const int by_len = nvis_max / 32;
        num_splits = std::min(16, std::min(target, std::max(1, by_len)));
    }
    if (num_splits > 1) {
        const size_t max_nh = static_cast<size_t>(M) * nq;
        const size_t po_floats = static_cast<size_t>(16) * max_nh * hd;
        const size_t total_bytes =
            (po_floats + static_cast<size_t>(16) * max_nh * 2) * sizeof(float);
        if (!qd.part_scratch || qd.part_scratch_bytes < total_bytes)
            num_splits = 1;
    }
    const char * genv = attn_env_group();
    const char * qenv = std::getenv("SI_QSA_ATTN_QUAD");
    const bool quad_ok = M > 1 && num_splits == 1 && (nq % 4) == 0 &&
                         M * nq >= 2048 &&
                         (kv_elem_bytes != 2 || (pstride % 8) == 0) &&
                         !(genv && genv[0]) && !(qenv && qenv[0] == '0');
    if (quad_ok) return false;  // quad kernels are not graph-annotated
    int gh = 0;
    const int group = nq / nkv;
    if (M > 1 && num_splits == 1 && group >= 2) {
        int want = 0;
        if (genv && genv[0]) want = std::atoi(genv);
        else want = (group % 4 == 0) ? 4 : 2;
        if (want == 2 || want == 4 || want == 8) {
            if (group % want == 0) gh = want;
            else if (want != 2 && (group % 2) == 0) gh = 2;
        }
    }
    out->kind = 1;
    out->variant = gh > 0 ? 1 : 0;
    out->num_splits = num_splits;
    out->gh = gh;
    return true;
}

bool qgraph_sync_slot_maps(Qwen4Engine::Impl & e, GraphPlanBufs & P,
                           ExpertCache * cache) {
    if (!cache || !P.map_dev || P.n_layer <= 0 || P.n_exp <= 0) return false;
    const size_t bytes = static_cast<size_t>(P.n_layer) * P.n_exp * sizeof(int32_t);
    if (!P.map_stage.ensure(bytes)) return false;
    int32_t * stage = static_cast<int32_t *>(P.map_stage.ptr());
    for (int il = 0; il < P.n_layer; ++il) {
        const auto & h = cache->slotMapHost(il);
        if (static_cast<int>(h.size()) != P.n_exp) return false;
        std::memcpy(stage + static_cast<size_t>(il) * P.n_exp, h.data(),
                    static_cast<size_t>(P.n_exp) * sizeof(int32_t));
    }
    if (P.map_prev.size() != static_cast<size_t>(P.n_layer) * P.n_exp ||
        std::memcmp(stage, P.map_prev.data(), bytes) != 0) {
        void * stream = gpu_compute_stream(e.gpu);
        if (!gpu_h2d_copy_only(e.gpu, P.map_dev, stage, bytes, stream)) return false;
        P.map_prev.assign(stage, stage + static_cast<size_t>(P.n_layer) * P.n_exp);
    }
    return true;
}

bool qgraph_sync_block_tables(Qwen4Engine::Impl & e, GraphPlanBufs & P) {
    if (!P.bt_dev || P.bt_max_len <= 0 || P.bt_bytes == 0 || !e.runtime_) return true;
    if (!P.bt_stage.ensure(P.bt_bytes)) return false;
    int32_t * stage = static_cast<int32_t *>(P.bt_stage.ptr());
    const int sid = e.runtime_->sessionId();
    if (sid < 0) return false;
    // Snapshot every layer into its own non-overlapping slice first: the H2D
    // copies below are asynchronous DMA from these pinned addresses, so a
    // single shared staging buffer would be overwritten by later layers before
    // earlier copies execute.
    for (int il = 0; il < P.n_layer; ++il) {
        const int len = P.bt_len[static_cast<size_t>(il)];
        if (len <= 0) continue;
        auto * pm = e.runtime_->pageManagerForLayer(il);
        if (!pm) return false;
        const std::vector<int32_t> & host = pm->blockTableHost(sid);
        if (static_cast<int>(host.size()) < len) return false;
        const int off = P.bt_off[static_cast<size_t>(il)];
        std::memcpy(stage + off, host.data(), static_cast<size_t>(len) * sizeof(int32_t));
    }
    if (P.bt_prev.size() < static_cast<size_t>(P.bt_bytes / sizeof(int32_t)))
        P.bt_prev.assign(static_cast<size_t>(P.bt_bytes / sizeof(int32_t)), -999999);
    for (int il = 0; il < P.n_layer; ++il) {
        const int len = P.bt_len[static_cast<size_t>(il)];
        if (len <= 0) continue;
        const int off = P.bt_off[static_cast<size_t>(il)];
        const size_t bytes = static_cast<size_t>(len) * sizeof(int32_t);
        if (std::memcmp(stage + off, P.bt_prev.data() + off, bytes) == 0) continue;
        void * stream = gpu_compute_stream(e.gpu);
        if (!gpu_h2d_copy_only(e.gpu, P.bt_dev + off, stage + off, bytes, stream))
            return false;
        std::memcpy(P.bt_prev.data() + off, stage + off, bytes);
    }
    return true;
}

bool qgraph_prewarm_verify(Qwen4Engine::Impl & e, GraphPlanBufs & P,
                           MtpVerifyScratch & s, int m) {
    if (!e.gpu || !P.map_dev || !P.tok_exp_dev || !P.tok_w_dev) return false;
    auto * cache = e.runtime_ ? e.runtime_->experts() : nullptr;
    if (!cache) return false;
    const int topk = e.cfg.n_experts_used;
    const int n_exp = e.cfg.n_experts;
    const size_t tk = static_cast<size_t>(m) * topk;
    std::vector<int32_t> zexp(tk, 0);
    std::vector<float> zw(tk, 0.0f);
    if (!gpu_h2d_sync(e.gpu, s.b_tok_e, zexp.data(), tk * sizeof(int32_t)))
        return false;
    if (!gpu_h2d_sync(e.gpu, s.b_tok_w, zw.data(), tk * sizeof(float)))
        return false;
    std::vector<int32_t> zmap(static_cast<size_t>(P.n_layer) * n_exp, 0);
    if (!gpu_h2d_sync(e.gpu, P.map_dev, zmap.data(),
                      zmap.size() * sizeof(int32_t)))
        return false;
    if (!P.map_prev.empty()) P.map_prev.assign(P.map_prev.size(), -999999);
    GpuMoeGroupedArgs args;
    cache->buildMoeArgs(0, m, s.b_ffn_cur, s.b_routed, args);
    args.slot_map = P.map_dev;
    args.token_experts = s.b_tok_e;
    args.token_weights = s.b_tok_w;
    if (!gpu_moe_grouped(e.gpu, args)) return false;
    const auto & L0 = e.layers[0];
    if (!L0.moe.router || !e.device_tensor(*L0.moe.router)) return false;
    const Tensor & rw = *L0.moe.router;
    if (!gpu_moe_router_project_f32(e.gpu, s.b_ffn_cur,
                                    e.device_tensor(rw), static_cast<int>(rw.type),
                                    m, e.cfg.hidden, n_exp, s.b_router_logits))
        return false;
    if (!gpu_compute_sync(e.gpu)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Body-visible fixed pointers
// ---------------------------------------------------------------------------
bool qwen4_graph_body_active() { return qwen4_graph_tl_ctx != nullptr; }

const int32_t * qwen4_graph_body_map(int il) {
    if (!qwen4_graph_tl_ctx || !qwen4_graph_tl_ctx->bufs || il < 0 || il >= qwen4_graph_tl_ctx->bufs->n_layer)
        return nullptr;
    return qwen4_graph_tl_ctx->bufs->map_dev + static_cast<size_t>(il) * qwen4_graph_tl_ctx->bufs->n_exp;
}
const int32_t * qwen4_graph_body_tok_exp(int il) {
    if (!qwen4_graph_tl_ctx || !qwen4_graph_tl_ctx->bufs || il < 0 || il >= qwen4_graph_tl_ctx->bufs->n_layer)
        return nullptr;
    return qwen4_graph_tl_ctx->bufs->tok_exp_dev + static_cast<size_t>(il) * qwen4_graph_tl_ctx->bufs->topk;
}
const float * qwen4_graph_body_tok_w(int il) {
    if (!qwen4_graph_tl_ctx || !qwen4_graph_tl_ctx->bufs || il < 0 || il >= qwen4_graph_tl_ctx->bufs->n_layer)
        return nullptr;
    return qwen4_graph_tl_ctx->bufs->tok_w_dev + static_cast<size_t>(il) * qwen4_graph_tl_ctx->bufs->topk;
}
const float * qwen4_graph_body_probs(int il) {
    if (!qwen4_graph_tl_ctx || !qwen4_graph_tl_ctx->bufs || il < 0 || il >= qwen4_graph_tl_ctx->bufs->n_layer)
        return nullptr;
    return qwen4_graph_tl_ctx->bufs->probs_dev + static_cast<size_t>(il) * qwen4_graph_tl_ctx->bufs->n_exp;
}
const int32_t * qwen4_graph_body_bt(int il) {
    if (!qwen4_graph_tl_ctx || il < 0 || il >= static_cast<int>(qwen4_graph_tl_ctx->bt_ptrs.size()))
        return nullptr;
    return qwen4_graph_tl_ctx->bt_ptrs[static_cast<size_t>(il)];
}
const W4SplitKvView * qwen4_graph_body_kv(int il) {
    if (!qwen4_graph_tl_ctx || il < 0 || il >= static_cast<int>(qwen4_graph_tl_ctx->kv_views.size()))
        return nullptr;
    const W4SplitKvView & v = qwen4_graph_tl_ctx->kv_views[static_cast<size_t>(il)];
    return v.k_pool ? &v : nullptr;
}

void qwen4_graph_reset(Qwen4Engine::Impl & e) {
    Qwen4GraphState * st = e.graph_state;
    if (!st) return;
    if (e.gpu) {
        (void)gpu_compute_sync(e.gpu);
        (void)gpu_copy_sync(e.gpu);
    }
    qgraph_clear_plan_graphs(st->decode_plan);
    qgraph_clear_plan_graphs(st->verify_plan);
    st->decode_last_graph = false;
}

void qwen4_graph_shutdown(Qwen4Engine::Impl & e) {
    Qwen4GraphState * st = e.graph_state;
    if (!st) return;
    qgraph_release_plan(e, st->decode_plan);
    qgraph_release_plan(e, st->verify_plan);
    delete st;
    e.graph_state = nullptr;
}

// ---------------------------------------------------------------------------
// Decode body (capture-time host traversal; kernels are recorded, not run)
// ---------------------------------------------------------------------------
namespace {

void qwen4_graph_decode_body(Qwen4Engine::Impl & e, int token_id) {
    (void)token_id;
    const Qwen4Config & cfg = e.cfg;
    std::vector<float> res(static_cast<size_t>(e.hc_dim), 0.0f);
    std::vector<float> ple(
        static_cast<size_t>(std::max(1, cfg.ple_heads * cfg.ple_head_dim)), 0.0f);
    for (int il = 0; il < cfg.n_layer; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (il == cfg.ple_layer) e.apply_ple_w3(res, ple, /*res_device=*/true);
        const float * cur_dev = e.hc_mix_launch(res, L.hc_attn, /*res_device=*/true);
        if (!cur_dev) throw std::runtime_error("graph decode: hc attn mix missing");
        float * block_dev = nullptr;
        if (L.recr) e.gdn_forward(L, il, cur_dev, &block_dev);
        else (void)e.qsa_forward(L, e.qsa_states[static_cast<size_t>(L.qsa_idx)],
                                 e.pos, il, cur_dev, &block_dev);
        if (!block_dev) throw std::runtime_error("graph decode: attention out missing");
        e.hc_combine_device(nullptr, block_dev);
        cur_dev = e.hc_mix_launch(res, L.hc_ffn, /*res_device=*/true);
        if (!cur_dev) throw std::runtime_error("graph decode: hc ffn mix missing");
        float * ffn_dev = nullptr;
        (void)e.moe_forward(L, il, cur_dev, &ffn_dev, /*defer_end_step=*/true);
        if (!ffn_dev) throw std::runtime_error("graph decode: MoE out missing");
        e.hc_combine_device(nullptr, ffn_dev);
    }
    Qwen4Engine::Impl::HcW head;
    head.norm = e.head_norm;
    head.head_down = e.head_down;
    head.up = e.head_up;
    const float * mixed_dev = e.hc_mix_launch(res, head, /*res_device=*/true);
    float * logits_dev = e.chain->resident(kSlotHeadLogits,
                                           static_cast<size_t>(e.output_weight->rows()));
    if (!mixed_dev || !logits_dev ||
        !e.chain->matvecDev(e.device_tensor(*e.output_weight), e.output_weight->type,
                            static_cast<int>(e.output_weight->rows()),
                            static_cast<int>(e.output_weight->ne0()), mixed_dev,
                            logits_dev))
        throw std::runtime_error("graph decode: head lm_head failed");
}

void decode_destroy_cached(GraphPlanBufs & P, uint64_t key) {
    GpuGraphExec * g = P.cache.take(key);
    if (g) gpu_graph_destroy(g);
    P.counter_deltas.erase(key);
}

}  // namespace

bool qwen4_graph_decode_forward(Qwen4Engine::Impl & e, int token_id) {
    if (!gpu_graph_enabled()) return false;
    if (!e.gpu || !e.runtime_ || !e.chain || e.dump_enabled) return false;
    if (!e.device_activation_enabled() || e.qsa_dump_on()) return false;
    if (!e.runtime_->sessions() || e.runtime_->sessionId() < 0) return false;
    auto * cache = e.runtime_->experts();
    if (!cache || !cache->modeAEnabled()) return false;
    static const int mode_a_warmup = [] {
        const char * v = std::getenv("SI_W5_MODE_A_WARMUP");
        return v ? std::max(1, std::atoi(v)) : 16;
    }();
    if (e.moe_mode_a_seq + 1 <= static_cast<uint64_t>(mode_a_warmup))
        return false;
    static const int d2h_every =
        env_int_or("SI_W5_MODE_A_D2H_EVERY", 1);
    if (d2h_every != 1) return false;
    if (e.pending_mode_a_k > 0) return false;
    if (e.prefill_staged_active() && e.pos < e.prefill_n_prompt &&
        e.prefill_chunk > 0)
        return false;

    const Qwen4Config & cfg = e.cfg;
    const int nl = cfg.n_layer;
    const int n_exp = cfg.n_experts;
    if (nl <= 0 || n_exp <= 0 || e.hc_dim <= 0) return false;
    int first_kp = -1;
    int n_qsa = 0;
    int expected_b_first = 0;
    int expected_pool_n_new = 0;
    uint64_t key = 0xdec0de5eedULL;
    key = qgraph_mix(key, static_cast<uint64_t>(1));  // decode mode, M=1
    key = qgraph_mix(key, static_cast<uint64_t>(cfg.indexer_top_k));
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
        // Sparse pool selection (pos+1 > indexer_top_k) is also graph-capable:
        // the decode score kernel uses a capacity-fixed grid with looped pool
        // coverage and select/fast-select kernels take patched pos0.
        const bool sparse_select =
            indexer_enabled && (e.pos + 1 > cfg.indexer_top_k);
        const int b_first = e.pos / kp;
        const int n_new = (e.pos + 1) / kp - b_first;
        if (n_new < 0) return false;
        // pool_blocks is always launched (grid=max(1,n_new)) for indexer
        // layers so the captured structure is independent of n_new; both
        // b_first and n_new are patched per replay.
        if (indexer_enabled) {
            ++expected_b_first;
            ++expected_pool_n_new;
        }
        W4SplitKvView view = e.chain->bindSplitKv(pm);
        if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
            return false;
        Qwen4GraphAttnPlan ap;
        if (!qgraph_plan_attention(e, L, pm, view, e.pos, 1,
                                   /*dense_arg=*/!indexer_enabled, &ap))
            return false;
        key = qgraph_mix(key, static_cast<uint64_t>(il));
        key = qgraph_mix(key, static_cast<uint64_t>(indexer_enabled ? 1 : 0));
        key = qgraph_mix(key, static_cast<uint64_t>(sparse_select ? 1 : 0));
        key = qgraph_mix(key, static_cast<uint64_t>(kp));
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
    GraphPlanBufs & P = st->decode_plan;
    if (!qgraph_prepare_plan(e, P)) return false;

    const int hc_dim = e.hc_dim;
    const int hidden = cfg.hidden;
    const int ple_dim = cfg.ple_heads * cfg.ple_head_dim;
    const size_t res_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
    const size_t ple_bytes = static_cast<size_t>(ple_dim) * sizeof(float);
    const size_t up_off_res = 0;
    const size_t up_off_ple = align64(res_bytes);
    const size_t up_total = up_off_ple + ple_bytes;
    const size_t vocab = static_cast<size_t>(e.output_weight ? e.output_weight->rows() : 0);
    if (vocab == 0) return false;
    // Match the postpass per-request alignment: every ready QSA device adds a
    // separate stats (3*i64) and err (i32) download, each rounded up to 64B.
    const size_t qsa_dl_bytes = e.qsa_dev.size() *
        (align64(3 * sizeof(int64_t)) + align64(sizeof(int32_t)));
    const size_t dl_need =
        align64(vocab * sizeof(float)) + align64(res_bytes) + qsa_dl_bytes +
        align64(static_cast<size_t>(nl) * n_exp * sizeof(float));
    if (!st->decode_up.ensure(up_total) || !st->decode_dl.ensure(dl_need))
        return false;
    // Pre-resolve resident slots (allocates/grows outside capture).
    float * res_slot = e.chain->resident(kSlotHcRes, static_cast<size_t>(hc_dim));
    float * ple_slot = e.chain->resident(kSlotPleEmb,
                                         static_cast<size_t>(std::max(1, ple_dim)));
    float * logits_slot = e.chain->resident(kSlotHeadLogits, vocab);
    if (!res_slot || !ple_slot || !logits_slot) return false;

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
        std::string err;
        if (!gpu_graph_capture_begin(e.gpu, &err)) {
            if (graph_log_on())
                std::fprintf(stderr, "[qwen4-graph] decode capture_begin failed: %s\n",
                             err.c_str());
            return false;
        }
        const uint64_t gen_before = gpu_moe_scratch_generation(e.gpu);
        const GpuChainCounters cnt_before = e.chain->counters();
        bool body_ok = true;
        try {
            qwen4_graph_tl_ctx = &ctx;
            qwen4_graph_decode_body(e, token_id);
        } catch (const std::exception & ex) {
            body_ok = false;
            if (graph_log_on())
                std::fprintf(stderr, "[qwen4-graph] decode capture body failed: %s\n",
                             ex.what());
        } catch (...) {
            body_ok = false;
        }
        qwen4_graph_tl_ctx = nullptr;
        if (!body_ok) {
            qgraph_restore_counters(e, cnt_before);
            gpu_graph_capture_abort(e.gpu);
            return false;
        }
        if (!gpu_graph_capture_end(e.gpu, &exec, &err) || !exec) {
            qgraph_restore_counters(e, cnt_before);
            if (graph_log_on())
                std::fprintf(stderr, "[qwen4-graph] decode capture_end failed: %s\n",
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

    // Patch dynamic positions before any state mutation; failures fall back
    // cleanly to the eager path.
    const int pc = gpu_graph_patch_i32(exec, "pos0", e.pos);
    const int bpc = gpu_graph_patch_i32(exec, "qsa_pool_b_first", e.pos / first_kp);
    const int cur_pool_n_new = (e.pos + 1) / first_kp - e.pos / first_kp;
    const int npc = gpu_graph_patch_i32(exec, "qsa_pool_n_new", cur_pool_n_new);
    if (pc <= 0 || bpc < 0 || bpc != expected_b_first || npc < 0 ||
        npc != expected_pool_n_new) {
        if (graph_log_on())
            std::fprintf(stderr,
                         "[qwen4-graph] decode patch mismatch pos0=%d b_first=%d/%d n_new=%d/%d\n",
                         pc, bpc, expected_b_first, npc, expected_pool_n_new);
        decode_destroy_cached(P, key);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    e.begin_token_experts();
    e.chain->pipe().beginToken(0);

    // Prepass: upload initial HC residual + PLE embedding, advance Mode A pool
    // maps, update paged KV/block tables and refresh fixed plan buffers.
    {
        std::vector<float> emb(static_cast<size_t>(hidden));
        dequantize_row(e.tok_embd->row_ptr(static_cast<uint64_t>(token_id)),
                       e.tok_embd->type, static_cast<size_t>(hidden), emb.data());
        float * res_host = reinterpret_cast<float *>(
            static_cast<uint8_t *>(st->decode_up.ptr()) + up_off_res);
        for (int c = 0; c < cfg.hc; ++c) {
            std::memcpy(res_host + static_cast<size_t>(c) * hidden, emb.data(),
                        static_cast<size_t>(hidden) * sizeof(float));
        }
        e.compute_ple_emb(token_id, st->decode_ple_host);
        if (ple_bytes > 0) {
            st->decode_ple_host.resize(static_cast<size_t>(ple_dim));
            std::memcpy(static_cast<uint8_t *>(st->decode_up.ptr()) + up_off_ple,
                        st->decode_ple_host.data(), ple_bytes);
        }
        void * stream = gpu_compute_stream(e.gpu);
        if (!gpu_h2d_copy_only(e.gpu, res_slot,
                               static_cast<uint8_t *>(st->decode_up.ptr()) + up_off_res,
                               res_bytes, stream))
            throw std::runtime_error("graph decode: HC res upload failed");
        if (ple_bytes > 0 &&
            !gpu_h2d_copy_only(e.gpu, ple_slot,
                               static_cast<uint8_t *>(st->decode_up.ptr()) + up_off_ple,
                               ple_bytes, stream))
            throw std::runtime_error("graph decode: PLE upload failed");

        for (int il = 0; il < nl; ++il) {
            int rn = 0;
            if (!cache->stepModeAPool(il, nullptr, &rn))
                throw std::runtime_error("graph decode: Mode A pool step failed");
        }
        const int sid = e.runtime_->sessionId();
        for (int il = 0; il < nl; ++il) {
            const auto & L = e.layers[static_cast<size_t>(il)];
            if (L.recr) continue;
            auto * pm = e.runtime_->pageManagerForLayer(il);
            if (!pm) throw std::runtime_error("graph decode: PageManager missing");
            const int page_tokens =
                pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
            if (pm->cowTouchPage(sid, e.pos / page_tokens) == -1)
                throw std::runtime_error("graph decode: cowTouchPage failed");
            if (pm->appendTokens(sid, e.pos + 1) < 0)
                throw std::runtime_error("graph decode: appendTokens failed");
            if (!pm->drainCopiesOnComputeStream())
                throw std::runtime_error("graph decode: PageManager copy fence failed");
            const uint64_t bt_ev = pm->flushBlockTableAsync(sid, /*only_dirty=*/true);
            if (bt_ev && !gpu_event_wait_compute(e.gpu, bt_ev))
                throw std::runtime_error("graph decode: block table wait failed");
        }
        if (!qgraph_sync_slot_maps(e, P, cache))
            throw std::runtime_error("graph decode: slot map sync failed");
        if (!qgraph_sync_block_tables(e, P))
            throw std::runtime_error("graph decode: block table sync failed");
        ++e.moe_mode_a_seq;
    }

    std::string lerr;
    if (!gpu_graph_launch(e.gpu, exec, &lerr))
        throw std::runtime_error("graph decode launch failed: " + lerr);
    e.end_token_experts();

    // Postpass: one boundary download, then host-visible bookkeeping.
    const int position = e.pos;
    e.logits.resize(vocab);
    st->decode_res_host.resize(static_cast<size_t>(hc_dim));
    st->decode_probs_host.resize(static_cast<size_t>(nl) * n_exp);
    std::vector<GpuDownload> reqs;
    Qwen4Engine::Impl::QsaTokenBoundary qb;
    e.qsa_token_boundary_request(reqs, qb);
    reqs.push_back(GpuDownload{e.logits.data(), logits_slot, vocab * sizeof(float)});
    reqs.push_back(GpuDownload{st->decode_res_host.data(), res_slot, res_bytes});
    reqs.push_back(GpuDownload{st->decode_probs_host.data(), P.probs_dev,
                               static_cast<size_t>(nl) * n_exp * sizeof(float)});
    size_t total_bytes = 0;
    for (const auto & r : reqs) total_bytes += align64(r.bytes);
    if (!st->decode_dl.ensure(total_bytes))
        throw std::runtime_error("graph decode: pinned download slab failed");
    uint8_t * slab = static_cast<uint8_t *>(st->decode_dl.ptr());
    std::vector<void *> orig(reqs.size());
    std::vector<size_t> offs(reqs.size());
    size_t off = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        orig[i] = reqs[i].host;
        offs[i] = off;
        reqs[i].host = slab + off;
        off += align64(reqs[i].bytes);
    }
    const bool ok_dl = e.chain->downloadSync(reqs.data(),
                                             static_cast<int>(reqs.size()),
                                             GPU_SYNC_TOKEN_BOUNDARY);
    for (size_t i = 0; i < reqs.size(); ++i)
        std::memcpy(orig[i], slab + offs[i], reqs[i].bytes);
    if (!ok_dl) throw std::runtime_error("graph decode: boundary download failed");
    e.qsa_token_boundary_finish(position, qb);
    for (int il = 0; il < nl; ++il) {
        const auto & L = e.layers[static_cast<size_t>(il)];
        if (L.recr) continue;
        auto & qs = e.qsa_states[static_cast<size_t>(L.qsa_idx)];
        qs.w2_kv_pos = static_cast<int64_t>(position) + 1;
        const bool indexer_enabled =
            L.qsa.idx_q && L.qsa.idx_k && std::getenv("SI_QSA_DENSE") == nullptr;
        if (indexer_enabled) {
            if (position + 1 > cfg.indexer_top_k) ++qs.idx_sparse_select_queries;
            else ++qs.idx_dense_fast_queries;
        } else {
            ++qs.idx_dense_fast_queries;
        }
    }
    for (int il = 0; il < nl; ++il) {
        cache->applyModeAProbAggregate(
            il, st->decode_probs_host.data() + static_cast<size_t>(il) * n_exp);
    }
    if (e.runtime_->experts()) e.runtime_->experts()->endStep();
    e.chain->pipe().endToken();
    qgraph_apply_counter_delta(e, P, key);
    ++e.chain->counters().w3_vec_ops;
    e.trunk_res_hist.push_back(
        std::make_shared<std::vector<float>>(st->decode_res_host));
    e.history.push_back(token_id);
    ++e.pos;
    st->decode_last_graph = true;
    if (e.verbose) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        std::fprintf(stderr,
                     "[engine] token=%d pos=%d forward_ms=%.1f gpu_calls=%llu cpu_calls=%llu\n",
                     token_id, e.pos - 1, ms,
                     (unsigned long long)e.gpu_calls,
                     (unsigned long long)e.cpu_calls);
        e.gpu_calls = 0;
        e.cpu_calls = 0;
    }
    return true;
}

}  // namespace si
