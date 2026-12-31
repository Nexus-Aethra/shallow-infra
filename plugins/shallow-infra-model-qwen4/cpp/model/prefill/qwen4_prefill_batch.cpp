#include "core/qwen4_impl.hpp"
#include "prefill/qwen4_prefill_prof.hpp"
#include "prefill/qwen4_prefill_util.hpp"
#include "prefill/qwen4_prefill_moebatch.hpp"
#include "prefill/qwen4_prefill_modea.hpp"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace si {
namespace {
extern "C" int si_hip_gfx906_device_meminfo(size_t * free_bytes, size_t * total_bytes);
}  // namespace
using namespace pfutil;
bool Qwen4Engine::Impl::ensure_prefill_prob_state() {
    if (!prefill_prob_state.empty()) return true;
    if (!gpu || cfg.n_layer <= 0 || cfg.n_experts <= 0) return false;
    const size_t per = static_cast<size_t>(cfg.n_experts) * sizeof(float);
    const size_t stride = (per + 255u) & ~size_t(255u);
    const size_t total = stride * static_cast<size_t>(cfg.n_layer);
    void * slab = gpu_alloc(gpu, total);
    if (!slab) return false;
    gpu_owned.emplace_back(slab, total);
    prefill_prob_state.resize(static_cast<size_t>(cfg.n_layer), nullptr);
    for (int il = 0; il < cfg.n_layer; ++il) {
        prefill_prob_state[static_cast<size_t>(il)] =
            reinterpret_cast<float *>(static_cast<uint8_t *>(slab) +
                                      static_cast<size_t>(il) * stride);
    }
    return true;
}

// Returns number of prompt tokens already processed by batched prefill; the
// caller runs canonical forward() for [done, n_prompt).  Returns 0 on any
// precheck failure (before touching model state).
int Qwen4Engine::Impl::prefill_batch_run(const std::vector<int> & prompt_ids,
                                         int n_prompt) {
    static const bool batch_on = [] {
        const char * e = std::getenv("SI_PREFILL_BATCH");
        return !(e && e[0] == '0');
    }();
    prefill_batch_tokens = 0;
    prefill_batch_chunks = 0;
    prefill_total_ms = 0.0;
    // Record the prefill window even when batching is disabled: the canonical
    // reference path then uses the same chunk-staged Mode A pool schedule as
    // the batched path, keeping the READY mask bit-identical between them.
    prefill_n_prompt = n_prompt > 0 ? n_prompt : 0;
    {
        const int c = env_chunk_tokens();
        static const int mode_a_warmup_cfg = [] {
            const char * e = std::getenv("SI_W5_MODE_A_WARMUP");
            return e ? std::max(1, std::atoi(e)) : 16;
        }();
        // Fixed 32-token staged-pool/MoE windows for multiples of 32 keep
        // canonical and batch pool trajectories identical; SI_PREFILL_POOL_STEP
        // overrides the window for A/B experiments.
        const int pool_cfg = [] {
            const char * e = std::getenv("SI_PREFILL_POOL_STEP");
            int v = e ? std::atoi(e) : 0;
            if (v > 0 && v < 4) v = 4;
            if (v > 256) v = 256;
            return v;
        }();
        if (pool_cfg > 0) prefill_chunk = pool_cfg;
        else prefill_chunk = (c >= 32 && (c % 32) == 0) ? 32 : c;
        // First Mode A token is position == mode_a_warmup (the gate is
        // seq > warmup with seq incremented before the check).  The chunk grid
        // is anchored there; canonical and batch share the same grid.
        prefill_warm = mode_a_warmup_cfg;
    }
    if (prefill_n_prompt > 0 && !ensure_prefill_prob_state())
        prefill_n_prompt = 0;
    if (!batch_on || prompt_ids.empty() || n_prompt < 64) return 0;
    if (!gpu || !chain || !runtime_ || !runtime_->experts() ||
        !runtime_->sessions() || !device_activation_enabled() || dump_enabled)
        return 0;
    auto * cache = runtime_->experts();
    if (!cache->modeAEnabled()) return 0;

    const int hidden = cfg.hidden;
    const int hc = cfg.hc;
    const int n_exp = cfg.n_experts;
    const int topk = cfg.n_experts_used;
    const int ff = cfg.expert_ff;
    if (hidden <= 0 || hc <= 0 || hc_dim != hc * hidden || n_exp <= 0 ||
        topk <= 0 || ff <= 0 || !tok_embd || !output_weight) return 0;

    const GdnDims gdims = make_gdn_dims(runtime_->spec().recurrent);
    const int gdn_qw = si::gdn_qkvz_width(gdims);
    const int gdn_ch = si::gdn_conv_channels(gdims);
    const int gdn_gw = si::gdn_gated_width(gdims);
    const int nq = cfg.n_heads;
    const int nkv = cfg.n_kv_heads;
    const int hd = cfg.head_dim;
    const int kv_dim = nkv * hd;
    const int idim = cfg.indexer_head_dim;
    const int inh = cfg.indexer_heads;
    const int q_row = nq * hd * 2;  // output_gate=true -> q_head_stride = 2*hd

    // Validate every non-expert projection is Q8_0 with expected runtime
    // geometry and every layer has a PageManager.  Max scratch extents computed
    // from runtime shapes.
    size_t max_qkvz_rows = (size_t)gdn_qw;
    size_t max_ba_rows = (size_t)(2 * gdims.n_v_heads);
    size_t max_qsa_cap_cells = 0;
    size_t max_qsa_cells_stride = 0;
    size_t max_qsa_cap_pools = 0;
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[(size_t)il];
        if (!L.hc_attn.norm || !L.hc_ffn.norm || !q8_type(L.hc_attn.up) ||
            !q8_type(L.hc_ffn.up))
            return 0;
        const Tensor * ad = L.hc_attn.down_inject ? L.hc_attn.down_inject : L.hc_attn.head_down;
        const Tensor * fd = L.hc_ffn.down_inject ? L.hc_ffn.down_inject : L.hc_ffn.head_down;
        const size_t li_a = (size_t)cfg.hc_lr + (L.hc_attn.down_inject ? (size_t)hc : 0);
        const size_t li_f = (size_t)cfg.hc_lr + (L.hc_ffn.down_inject ? (size_t)hc : 0);
        if (!q8_type(ad) || !q8_type(fd) || ad->ne0() != (uint64_t)hc_dim ||
            fd->ne0() != (uint64_t)hc_dim || ad->rows() != li_a || fd->rows() != li_f)
            return 0;
        if (!q8_type(L.moe.gate_shexp) || !q8_type(L.moe.up_shexp) ||
            !q8_type(L.moe.down_shexp) || !L.moe.router ||
            !L.moe.shexp_gate_inp ||
            L.moe.gate_shexp->ne0() != (uint64_t)hidden ||
            L.moe.down_shexp->ne0() != (uint64_t)ff ||
            L.moe.down_shexp->rows() != (uint64_t)hidden)
            return 0;
        if (L.recr) {
            if (!q8_type(L.gdn.qkv_gate) || !q8_type(L.gdn.beta_alpha) ||
                !q8_type(L.gdn.ssm_out) || !L.gdn.conv_weight ||
                !L.gdn.dt_bias || !L.gdn.ssm_a || !L.gdn.ssm_norm)
                return 0;
            if (L.gdn.qkv_gate->ne0() != (uint64_t)hidden ||
                L.gdn.beta_alpha->ne0() != (uint64_t)hidden ||
                L.gdn.ssm_out->ne0() != (uint64_t)gdn_gw ||
                L.gdn.ssm_out->rows() != (uint64_t)hidden ||
                L.gdn.qkv_gate->rows() < (uint64_t)gdn_qw ||
                L.gdn.beta_alpha->rows() < (uint64_t)(2 * gdims.n_v_heads))
                return 0;
            max_qkvz_rows = std::max(max_qkvz_rows, (size_t)L.gdn.qkv_gate->rows());
            max_ba_rows = std::max(max_ba_rows, (size_t)L.gdn.beta_alpha->rows());
        } else {
            if (!q8_type(L.qsa.wq) || !q8_type(L.qsa.wk) || !q8_type(L.qsa.wv) ||
                !q8_type(L.qsa.wo) || !L.qsa.q_norm || !L.qsa.k_norm)
                return 0;
            if ((size_t)L.qsa.wq->rows() != (size_t)q_row ||
                L.qsa.wq->ne0() != (uint64_t)hidden ||
                L.qsa.wk->rows() != (uint64_t)kv_dim ||
                L.qsa.wv->rows() != (uint64_t)kv_dim ||
                L.qsa.wo->ne0() != (uint64_t)(nq * hd) ||
                L.qsa.wo->rows() != (uint64_t)hidden)
                return 0;
            if (L.qsa.idx_q && L.qsa.idx_k) {
                if ((size_t)L.qsa.idx_k->rows() != (size_t)idim ||
                    (size_t)L.qsa.idx_q->rows() != (size_t)(inh * idim) ||
                    L.qsa.idx_k->ne0() != (uint64_t)hidden ||
                    L.qsa.idx_q->ne0() != (uint64_t)hidden ||
                    !L.qsa.idx_k_norm || !L.qsa.idx_q_norm)
                    return 0;
            }
            auto * pm = runtime_->pageManagerForLayer(il);
            if (!pm) return 0;
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            if (kp <= 0) return 0;
            const int pt = pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
            const size_t cap_cells = (size_t)pm->config().max_logical_pages * (size_t)pt;
            const size_t cap_pools = (cap_cells + (size_t)kp - 1) / (size_t)kp;
            max_qsa_cap_cells = std::max(max_qsa_cap_cells, cap_cells);
            max_qsa_cap_pools = std::max(max_qsa_cap_pools, cap_pools);
            // Non-dense select emits at most top_k_cells + kpool - 1 cells;
            // only the genuinely dense path needs a context-sized cell list.
            const bool layer_indexer = L.qsa.idx_q && L.qsa.idx_k &&
                                       std::getenv("SI_QSA_DENSE") == nullptr;
            const size_t stride_need = layer_indexer
                ? std::min(cap_cells, (size_t)cfg.indexer_top_k + (size_t)kp - 1)
                : cap_cells;
            max_qsa_cells_stride = std::max(max_qsa_cells_stride, stride_need);
        }
    }

    // Warmup single-token forwards so Mode A warmup gate is passed, GDN/QSA
    // device states and temps are initialized, and pos/history align.
    static const int mode_a_warmup = [] {
        const char * e = std::getenv("SI_W5_MODE_A_WARMUP");
        return e ? std::max(1, std::atoi(e)) : 16;
    }();
    int w_need = 0;
    if (moe_mode_a_seq <= static_cast<uint64_t>(mode_a_warmup))
        w_need = mode_a_warmup - static_cast<int>(moe_mode_a_seq) + 1;
    bool temps_ready = true;
    for (int il = 0; il < cfg.n_layer; ++il) {
        const LayerW & L = layers[(size_t)il];
        if (L.recr) {
            const GdnDeviceState & gds = gdn_dev[(size_t)L.gdn_idx];
            if (!gds.ready || !gds.state) { temps_ready = false; break; }
        } else {
            if (!qsa_dev[(size_t)L.qsa_idx].ready) { temps_ready = false; break; }
        }
    }
    if (!temps_ready) w_need = std::max(w_need, 2);
    w_need = std::max(w_need, 1);  // ensure fresh device states this session
    const int end_batch = n_prompt - 1;  // last prompt token uses canonical forward
    // Staged prefill anchors the chunk grid at the first Mode A token; only
    // the pre-staged path needs the legacy moe_mode_a_seq warmup count.
    const int warm = prefill_staged_active() ? prefill_warm
                                             : std::max(w_need, prefill_warm);
    if (warm < 0 || warm >= end_batch - 4) return 0;

    const int chunk_cap = env_chunk_tokens();
    const int pool_step = prefill_chunk;  // fixed staged-pool/MoE sub-window
    auto * sessions = runtime_->sessions();
    const int sid = runtime_->sessionId();

    // Estimate VRAM requirement and bail cleanly if headroom is insufficient.
    const size_t M = (size_t)chunk_cap;
    // 32 MiB split-K workspace: keeps Q8 split factors independent of m up to
    // chunk=256 (e.g. qsa wo / ssm_out need 16*m*2048 floats at m=256).
    const size_t ws_floats = 16ull * 1024 * 1024;
    size_t est_bytes = ws_floats * 4 + M * (size_t)(hc_dim * 3 + hidden * 6) * 4;
    est_bytes += M * (size_t)(max_qkvz_rows + max_ba_rows + 2 * gdn_gw + gdn_ch + 4 * gdims.n_v_heads) * 4;
    est_bytes += M * (size_t)(q_row + 2 * kv_dim + idim + inh * idim + nq * hd) * 4;
    est_bytes += M * (max_qsa_cells_stride + 2 * max_qsa_cap_pools) * 4 + M * (size_t)n_exp * 4 * 2;
    if (ple_table)
        est_bytes += M * (size_t)(4 * hc_dim + hidden + hc + cfg.ple_heads * cfg.ple_head_dim) * 4;
    size_t free_b = 0, tot_b = 0;
    if (si_hip_gfx906_device_meminfo(&free_b, &tot_b) != 0 ||
        free_b < est_bytes + (size_t)256 * 1024 * 1024)
        return 0;

    auto tn = [&]() { return std::chrono::steady_clock::now(); };
    auto t_start = tn(), hp_t = t_start;
    prefill_total_ms = 0.0;
    for (int i = 0; i < warm; ++i) forward(prompt_ids[(size_t)i]);
    static const bool hprof = std::getenv("SI_PREFILL_HOST_PROF") != nullptr;
    double hp_warm = std::chrono::duration<double, std::milli>(tn() - hp_t).count(); hp_t = tn();

    std::vector<BtRing> bt_rings;
    BatchScratch sc(gpu);
    PinnedHostBuf bt_pin_slab;
    init_bt_rings(layers, cfg.n_layer, runtime_, gpu, sc, bt_rings, bt_pin_slab);
    float *b_res = static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4));
    float *b_cur = static_cast<float *>(sc.alloc(M * (size_t)hidden * 4));
    float *b_block = static_cast<float *>(sc.alloc(M * (size_t)hidden * 4));
    float *b_xn = static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4));
    float *b_li = static_cast<float *>(sc.alloc(M * (size_t)(cfg.hc_lr + hc) * 4));
    float *b_lo = static_cast<float *>(sc.alloc(M * (size_t)cfg.hc_lr * 4));
    float *b_gate = static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4));
    float *b_inj_a = static_cast<float *>(sc.alloc(M * (size_t)hc * 4));
    float *b_inj_f = static_cast<float *>(sc.alloc(M * (size_t)hc * 4));

    float *b_routed = static_cast<float *>(sc.alloc(M * (size_t)hidden * 4));
    float *b_sh_g = static_cast<float *>(sc.alloc(M * (size_t)ff * 4));
    float *b_sh_u = static_cast<float *>(sc.alloc(M * (size_t)ff * 4));
    float *b_sh_h = static_cast<float *>(sc.alloc(M * (size_t)ff * 4));
    float *b_sh_d = static_cast<float *>(sc.alloc(M * (size_t)hidden * 4));
    float *b_sh_sg = static_cast<float *>(sc.alloc(M * sizeof(float)));
    float *b_probs = static_cast<float *>(sc.alloc(M * (size_t)n_exp * 4));
    float *b_logits = static_cast<float *>(sc.alloc(M * (size_t)n_exp * 4));
    int32_t *b_tok_e = static_cast<int32_t *>(sc.alloc(M * (size_t)topk * 4));
    float *b_tok_w = static_cast<float *>(sc.alloc(M * (size_t)topk * 4));
    int32_t *b_rk_ids = static_cast<int32_t *>(sc.alloc(M * (size_t)topk * 4));
    float *b_rk_w = static_cast<float *>(sc.alloc(M * (size_t)topk * 4));
    float *b_gemm_ws = static_cast<float *>(sc.alloc(ws_floats * 4));

    // Cross-sub-window MoE batching state (see MoeBatchState in util.hpp).
    const int max_moe_subs = (pool_step > 0)
        ? (chunk_cap + pool_step - 1) / pool_step : 1;
    MoeBatchState moe_batch;
    moe_batch.init(gpu, sc, n_exp, max_moe_subs);
    MoeRunMergeState moe_merge;
    moe_merge.init(gpu, n_exp, topk, chunk_cap);
    PoolTopKBatcher pool_tk;
    pool_tk.init(gpu, b_probs, b_tok_e, b_tok_w, n_exp, topk);
    ModeAProbHost prob_host;
    prob_host.init(gpu, sc, cfg.n_layer, n_exp, max_moe_subs);
    static const int merge_cfg = [] {
        const char * e = std::getenv("SI_PREFILL_MOE_RUNMERGE");
        return e ? std::atoi(e) : -1;
    }();
    auto moe_merge_launch = [&](int il, int off, int cnt) {
        moe_runmerge_launch(gpu, cache, il, b_cur, b_routed, b_tok_e, b_tok_w,
                            hidden, topk, off, cnt);
        ++chain->counters().w4_expert_launches;
        ++moe_merge.launches;
    };

    float *b_emb = static_cast<float *>(sc.alloc(M * (size_t)hidden * 4));
    const int ple_dim = cfg.ple_heads * cfg.ple_head_dim;
    const bool has_ple = cfg.ple_layer >= 0 && cfg.ple_layer < cfg.n_layer &&
                         ple_table && ple_dim > 0 && !ple_multipliers.empty();
    float *b_ple = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)ple_dim * 4)) : nullptr;
    float *b_ple_key = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4)) : nullptr;
    float *b_ple_val = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)hidden * 4)) : nullptr;
    float *b_ple_qn = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4)) : nullptr;
    float *b_ple_gt = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4)) : nullptr;
    float *b_ple_xn = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)hc_dim * 4)) : nullptr;
    float *b_ple_gv = has_ple ? static_cast<float *>(sc.alloc(M * (size_t)hc * 4)) : nullptr;

    float *b_qkvz = static_cast<float *>(sc.alloc(M * max_qkvz_rows * 4));
    float *b_ba = static_cast<float *>(sc.alloc(M * max_ba_rows * 4));
    float *b_beta = static_cast<float *>(sc.alloc(M * (size_t)gdims.n_v_heads * 4));
    float *b_decay = static_cast<float *>(sc.alloc(M * (size_t)gdims.n_v_heads * 4));
    float *b_conv = static_cast<float *>(sc.alloc(M * (size_t)gdn_ch * 4));
    float *b_delta = static_cast<float *>(sc.alloc(M * (size_t)gdn_gw * 4));
    float *b_gated = static_cast<float *>(sc.alloc(M * (size_t)gdn_gw * 4));

    float *q_q = static_cast<float *>(sc.alloc(M * (size_t)q_row * 4));
    float *q_k = static_cast<float *>(sc.alloc(M * (size_t)kv_dim * 4));
    float *q_v = static_cast<float *>(sc.alloc(M * (size_t)kv_dim * 4));
    float *q_ik = static_cast<float *>(sc.alloc(M * (size_t)idim * 4));
    float *q_iq = static_cast<float *>(sc.alloc(M * (size_t)inh * idim * 4));
    float *q_attn = static_cast<float *>(sc.alloc(M * (size_t)(nq * hd) * 4));
    float *q_scores = max_qsa_cap_pools ? static_cast<float *>(sc.alloc(M * max_qsa_cap_pools * 4)) : nullptr;
    int32_t *q_sel = max_qsa_cap_pools ? static_cast<int32_t *>(sc.alloc(M * max_qsa_cap_pools * 4)) : nullptr;
    int32_t *q_pcnt = max_qsa_cap_pools ? static_cast<int32_t *>(sc.alloc(M * 4)) : nullptr;
    int32_t *q_cells = max_qsa_cells_stride ? static_cast<int32_t *>(sc.alloc(M * max_qsa_cells_stride * 4)) : nullptr;
    int32_t *q_ccnt = max_qsa_cells_stride ? static_cast<int32_t *>(sc.alloc(M * 4)) : nullptr;

    std::vector<float> h_emb(M * (size_t)hidden);
    const size_t ws_cap_floats = ws_floats;

    auto gemm_q8 = [&](const Tensor * w, const float * x, float * y, int m) {
        return gpu_prefill_gemm_q8(gpu, device_tensor(*w), x, y, b_gemm_ws,
                                   ws_cap_floats, (int)w->rows(),
                                   (int)w->ne0(), m);
    };

    // Explicit HC mix writing inject into inj_out to avoid attn/ffn collision.
    auto do_hc_mix = [&](const HcW & hw, float * inj_out, int m) {
        const Tensor & down = hw.down_inject ? *hw.down_inject : *hw.head_down;
        const float * norm_dev = static_cast<const float *>(
            chain->constant(hw.norm, (size_t)hc_dim * sizeof(float)));
        bool ok = norm_dev &&
            gpu_prefill_hc_norm_batch_f32(gpu, b_res, norm_dev, b_xn, m, hc, hidden, cfg.rms_eps);
        if (ok) ok = gemm_q8(&down, b_xn, b_li, m);
        if (ok) ok = gpu_prefill_hc_prepare_batch_f32(gpu, b_li, b_lo, inj_out, m, cfg.hc_lr, hc,
                                                      hw.down_inject != nullptr);
        if (ok) ok = gemm_q8(hw.up, b_lo, b_gate, m);
        if (ok) ok = gpu_prefill_hc_mix_batch_f32(gpu, b_xn, b_gate, b_cur, m, hc, hidden);
        if (!ok) throw std::runtime_error("prefill batch HC mix failed");
    };

    // Pinned host ring for PLE embeddings; device visibility is ordered by
    // compute-stream FIFO without draining prior compute work.
    PleRing ple_ring;
    PinnedHostBuf ple_pin;
    if (has_ple) {
        ple_ring.gpu = gpu;
        ple_ring.cap = M * (size_t)ple_dim;
        ple_pin.gpu = gpu;
        ple_pin.bytes = ((size_t)4 * ple_ring.cap * sizeof(float) + 4095u) & ~size_t(4095u);
        if (posix_memalign(&ple_pin.p, 4096, ple_pin.bytes) != 0)
            throw std::runtime_error("prefill batch PLE pin alloc failed");
        ple_pin.reg = (gpu_host_register(ple_pin.p, ple_pin.bytes) == 0);
        ple_ring.pin = static_cast<float *>(ple_pin.p);
    }

    auto do_ple = [&](int pos0, int m) {
        // Host hash ngram embeddings for positions [pos0, pos0+m) replicating
        // compute_ple_emb using prompt_ids as exact context.
        const int n_grams = cfg.ple_ngram;
        const int row_elems = cfg.ple_head_dim;
        const int per_gram = cfg.ple_heads / (cfg.ple_ngram - 1);
        const int slot = ple_ring.slot;
        uint64_t & slot_ev = ple_ring.ev[slot];
        if (slot_ev) {
            if (!gpu_event_ready(gpu, slot_ev) && !gpu_event_sync(gpu, slot_ev))
                throw std::runtime_error("prefill batch PLE host fence failed");
            gpu_event_release(gpu, slot_ev);
            slot_ev = 0;
        }
        float * h_ple = ple_ring.pin + (size_t)slot * ple_ring.cap;
        std::vector<int> ctx((size_t)n_grams, cfg.ple_eos_id);
        for (int i = 0; i < m; ++i) {
            const int g = pos0 + i;
            ctx[0] = prompt_ids[(size_t)g];
            bool cut = false;
            for (int s = 1; s < n_grams; ++s) {
                if (cut || g < s) { ctx[s] = cfg.ple_eos_id; cut = true; continue; }
                const int prev = prompt_ids[(size_t)(g - s)];
                if (prev == cfg.ple_eos_id) { ctx[s] = cfg.ple_eos_id; cut = true; }
                else ctx[s] = prev;
            }
            float * dst = h_ple + (size_t)i * ple_dim;
            for (int n = 2; n <= n_grams; ++n) {
                uint64_t mixed = (uint64_t)(int64_t)ctx[0] * ple_multipliers[0];
                for (int j = 1; j < n; ++j)
                    mixed ^= (uint64_t)(int64_t)ctx[(size_t)j] * ple_multipliers[(size_t)j];
                const int base_h = (n - 2) * per_gram;
                for (int gg = 0; gg < per_gram; ++gg) {
                    const int hh = base_h + gg;
                    const uint64_t idx = (mixed % ple_vocab_sizes[(size_t)hh]) +
                                         ple_offsets[(size_t)hh];
                    dequantize_row(ple_table->row_ptr(idx), ple_table->type,
                                   (size_t)row_elems, dst + (size_t)hh * row_elems);
                }
            }
        }
        slot_ev = gpu_h2d_async_on(gpu, b_ple, h_ple,
                                   (size_t)m * (size_t)ple_dim * sizeof(float),
                                   gpu_compute_stream(gpu));
        if (!slot_ev) throw std::runtime_error("prefill batch PLE H2D failed");
        ple_ring.slot = (slot + 1) & 3;

        void * hist = sessions->pleHistoryDev(sid);
        const size_t hc_bytes = (size_t)hc_dim * sizeof(float);
        const float * nk = static_cast<const float *>(chain->constant(ple_norm_key, hc_bytes));
        const float * nq_w = static_cast<const float *>(chain->constant(ple_norm_query, hc_bytes));
        const float * nc = static_cast<const float *>(chain->constant(ple_norm_conv, hc_bytes));
        const float * conv_w = static_cast<const float *>(
            chain->constant(ple_conv_w.data(), ple_conv_w.size() * sizeof(float)));
        if (!hist || !nk || !nq_w || !nc || !conv_w)
            throw std::runtime_error("prefill batch PLE constants missing");
        const PleDims pd{hc, hidden, ple_dim, cfg.ple_conv_k, n_grams, cfg.rms_eps};
        const Tensor & kw = *ple_key;
        const Tensor & vw = *ple_value;
        if (!gpu_ple_apply_batch_f32(
                gpu, b_ple, device_tensor(kw), static_cast<int>(kw.type),
                device_tensor(vw), static_cast<int>(vw.type), nk, nq_w, nc,
                conv_w, static_cast<float *>(hist), b_res, b_ple_key, b_ple_val,
                b_ple_qn, b_ple_gt, b_ple_xn, b_ple_gv, m, pd))
            throw std::runtime_error("prefill batch PLE apply failed");
        ++chain->counters().w3_vec_ops;
    };
    static const int prof_n = [] {
        const char * e = std::getenv("SI_PREFILL_PROFILE");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    static const int prof_start = [] {
        const char * e = std::getenv("SI_PREFILL_PROFILE_START");
        return e ? std::max(0, std::atoi(e)) : 1;
    }();
    PrefillProf prof(prof_n > 0);
    prof.bind(gpu);
    cache->setModeAPreEvictHook([&](int il, int victim, int victim_slot) {
        (void)victim; (void)victim_slot;
        pool_tk.flush();
        moe_runmerge_evict_hook(prof, gpu, cache, il, moe_merge, b_cur, b_routed,
                                b_tok_e, b_tok_w, hidden, topk);
    });
    ModeAPreEvictHookGuard moe_hook_guard(cache);
    int cur_pos = warm;  // chunk loop = aligned prefill grid from warm
    while (cur_pos + 1 < end_batch) {
        const int m = std::min(chunk_cap, end_batch - cur_pos);
        if (m <= 1) break;
        const int position = cur_pos;
        prof.active = prof.on && prefill_batch_chunks >= (uint64_t)prof_start &&
                      prefill_batch_chunks < (uint64_t)(prof_start + prof_n);

        // Token embeddings -> [M][hidden] -> expanded HC [M][hc][hidden].
        PrefillProf::Scope p_embed(prof, 0);
        for (int i = 0; i < m; ++i) {
            dequantize_row(tok_embd->row_ptr((uint64_t)prompt_ids[(size_t)(position + i)]),
                           tok_embd->type, (size_t)hidden,
                           h_emb.data() + (size_t)i * hidden);
        }
        if (!gpu_h2d_sync(gpu, b_emb, h_emb.data(), (size_t)m * (size_t)hidden * sizeof(float)) ||
            !gpu_prefill_expand_hc_f32(gpu, b_emb, b_res, m, hidden, hc))
            throw std::runtime_error("prefill batch initial embedding failed");
        p_embed.end();

        for (int il = 0; il < cfg.n_layer; ++il) {
            const LayerW & L = layers[(size_t)il];
            PrefillProf::Scope p_ple(prof, 1);
            if (has_ple && il == cfg.ple_layer) do_ple(position, m);
            p_ple.end();
            PrefillProf::Scope p_hc_a(prof, 2);
            do_hc_mix(L.hc_attn, b_inj_a, m);
            p_hc_a.end();
            debug_rows(gpu, "mixa", il, position, b_cur, m, hidden);
            float * block_out = b_block;
            PrefillProf::Scope p_attn(prof, 3);
            if (L.recr) {
                GdnDeviceState & gds = gdn_dev[(size_t)L.gdn_idx];
                if (!gds.state) ensure_gdn_device_temps(gdims, gds);
                void * state_dev = sessions->gdnStateDev(sid, il);
                void * conv_dev = sessions->gdnConvDev(sid, il);
                if (!state_dev || !conv_dev) throw std::runtime_error("GDN state dev missing");
                const Tensor & qw = *L.gdn.qkv_gate;
                const Tensor & bw = *L.gdn.beta_alpha;
                const Tensor & ow = *L.gdn.ssm_out;
                const int qw_rows = (int)qw.rows();
                const int bw_rows = (int)bw.rows();
                const float * dt_bias = static_cast<const float *>(
                    chain->constant(L.gdn.dt_bias, (size_t)gdims.n_v_heads * 4));
                const float * ssm_a = static_cast<const float *>(
                    chain->constant(L.gdn.ssm_a, (size_t)gdims.n_v_heads * 4));
                const float * conv_w = static_cast<const float *>(device_tensor(*L.gdn.conv_weight));
                const float * ssm_norm = static_cast<const float *>(
                    chain->constant(L.gdn.ssm_norm, (size_t)gdims.v_dim * 4));
                bool ok = dt_bias && ssm_a && conv_w && ssm_norm;
                { PrefillProf::Scope p_gp(prof, PrefillProf::kGdnProj);
                  if (ok) ok = gemm_q8(&qw, b_cur, b_qkvz, m) &&
                               gemm_q8(&bw, b_cur, b_ba, m);
                  p_gp.end(); }
                { PrefillProf::Scope p_gc(prof, PrefillProf::kGdnChunk);
                  if (ok) ok = gpu_gdn_prefill_chunk_f32(
                      gpu, b_qkvz, qw_rows, b_ba, bw_rows, dt_bias, ssm_a, conv_w,
                      ssm_norm, static_cast<float *>(state_dev), static_cast<float *>(conv_dev),
                      b_beta, b_decay, b_conv, b_delta, b_gated, m, gdims);
                  p_gc.end(); }
                { PrefillProf::Scope p_go(prof, PrefillProf::kGdnOut);
                  if (ok) ok = gemm_q8(&ow, b_gated, block_out, m);
                  p_go.end(); }
                if (!ok) throw std::runtime_error("prefill batch GDN block failed");
            } else {
                QsaDeviceState & qd = qsa_dev[(size_t)L.qsa_idx];
                auto * pm = runtime_->pageManagerForLayer(il);
                const int page_tokens = pm->config().page_tokens > 0 ? pm->config().page_tokens : 1;
                const int last_lp = (position + m - 1) / page_tokens;
                for (int lp = position / page_tokens; lp <= last_lp; ++lp)
                    pm->cowTouchPage(sid, lp);
                if (pm->appendTokens(sid, position + m) < 0)
                    throw std::runtime_error("prefill batch QSA appendTokens failed");
                if (!pm->drainCopiesOnComputeStream())
                    throw std::runtime_error("prefill batch PM copy fence failed");
                const int32_t * bt = nullptr;
                static const bool bt_use_pm = std::getenv("SI_PREFILL_BT_PM") != nullptr;
                if (bt_use_pm) {
                    const uint64_t bt_event = pm->flushBlockTableAsync(sid, true);
                    if (bt_event && !gpu_event_wait_compute(gpu, bt_event))
                        throw std::runtime_error("prefill batch block table wait failed");
                    bt = pm->blockTableDevice(sid);
                } else {
                BtRing & br = bt_rings[(size_t)il];
                const std::vector<int32_t> & hbt = pm->blockTableHost(sid);
                const size_t nbt = std::min(br.n, hbt.size());
                const int slot_used = br.slot;
                // A compute-stream wait only orders device work; it cannot
                // protect the pinned host source from an early CPU overwrite.
                if (br.ev[slot_used]) {
                    if (!gpu_event_sync(gpu, br.ev[slot_used]))
                        throw std::runtime_error("prefill batch block table host fence failed");
                    gpu_event_release(gpu, br.ev[slot_used]);
                    br.ev[slot_used] = 0;
                }
                int32_t * pin_dst = br.pin + (size_t)slot_used * br.n;
                int32_t * dev_dst = br.dev + (size_t)slot_used * br.n;
                std::memcpy(pin_dst, hbt.data(), nbt * sizeof(int32_t));
                br.slot = (br.slot + 1) % kBtRingSlots;
                const uint64_t ev = gpu_h2d_async_on(gpu, dev_dst, pin_dst,
                    nbt * sizeof(int32_t), gpu_compute_stream(gpu));
                if (!ev) throw std::runtime_error("prefill batch block table upload failed");
                br.ev[slot_used] = ev;
                bt = dev_dst;
                }
                W4SplitKvView view = chain->bindSplitKv(pm);
                if (!bt || !view.k_pool || !view.v_pool || view.physical_pages <= 0)
                    throw std::runtime_error("prefill batch QSA KV view invalid");
                const int max_logical = pm->config().max_logical_pages;
                const int cap_cells = max_logical * view.page_tokens;
                const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
                const int cap_pools = (cap_cells + kp - 1) / kp;
                if ((size_t)cap_cells > max_qsa_cap_cells || (size_t)cap_pools > max_qsa_cap_pools)
                    throw std::runtime_error("prefill batch QSA scratch cap mismatch");

                const Tensor & qw = *L.qsa.wq;
                const Tensor & kw = *L.qsa.wk;
                const Tensor & vw = *L.qsa.wv;
                const Tensor & ow = *L.qsa.wo;
                bool ok = false;
                { PrefillProf::Scope p_qkv(prof, PrefillProf::kQkvProj);
                  ok = gemm_q8(&qw, b_cur, q_q, m) &&
                       gemm_q8(&kw, b_cur, q_k, m) &&
                       gemm_q8(&vw, b_cur, q_v, m);
                  p_qkv.end(); }
                if (!ok) throw std::runtime_error("prefill batch QSA QKV failed");

                const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                             std::getenv("SI_QSA_DENSE") == nullptr;
                { PrefillProf::Scope p_idxp(prof, PrefillProf::kIdxProj);
                  if (gpu_qsa_idx_stats_zero(gpu, static_cast<int64_t *>(qd.stats)) != QSA_OK)
                      throw std::runtime_error("prefill batch qsa idx stats zero failed");
                  if (indexer_enabled) {
                      const Tensor & ikw = *L.qsa.idx_k;
                      const Tensor & iqw = *L.qsa.idx_q;
                      if (!gpu_matmul(gpu, device_tensor(ikw), static_cast<int>(ikw.type),
                                      (int)ikw.rows(), (int)ikw.ne0(), m, b_cur, q_ik) ||
                          !gpu_matmul(gpu, device_tensor(iqw), static_cast<int>(iqw.type),
                                      (int)iqw.rows(), (int)iqw.ne0(), m, b_cur, q_iq))
                          throw std::runtime_error("prefill batch idx proj failed");
                  }
                  p_idxp.end(); }
                { PrefillProf::Scope p_idx(prof, PrefillProf::kIndexer);
                  if (indexer_enabled) {
                      void * w4_pools = sessions->qsaIndexerPoolsDev(sid, il);
                      if (!w4_pools) throw std::runtime_error("idx pools dev null");
                      auto run_idx = [&](int off, int cnt) {
                          QsaIndexerForwardArgs ia;
                          ia.k_proj = q_ik + (size_t)off * (size_t)idim;
                          ia.q_proj = q_iq + (size_t)off * (size_t)inh * (size_t)idim;
                          ia.raw_cache = static_cast<float *>(qd.raw_cache);
                          ia.raw_rows = qd.raw_rows;
                          ia.pools = static_cast<float *>(w4_pools);
                          ia.cap_cells = cap_cells;
                          ia.cap_pools = cap_pools;
                          ia.idx_k_norm_w = static_cast<const float *>(
                              chain->constant(L.qsa.idx_k_norm, (size_t)idim * 4));
                          ia.idx_q_norm_w = static_cast<const float *>(
                              chain->constant(L.qsa.idx_q_norm, (size_t)idim * 4));
                          ia.scores = q_scores + (size_t)off * (size_t)max_qsa_cap_pools;
                          ia.sel_pools = q_sel + (size_t)off * (size_t)max_qsa_cap_pools;
                          ia.pools_count = q_pcnt + off;
                          ia.cells = q_cells + (size_t)off * max_qsa_cells_stride;
                          ia.cells_count = q_ccnt + off;
                          ia.stats = static_cast<int64_t *>(qd.stats);
                          ia.err_dev = static_cast<int32_t *>(qd.err);
                          ia.M = cnt;
                          ia.pos0 = position + off;
                          ia.dims.n_heads = inh;
                          ia.dims.head_dim = idim;
                          ia.dims.kpool = kp;
                          ia.dims.top_k_cells = cfg.indexer_top_k;
                          ia.dims.rope_dim = cfg.rope_dim;
                          ia.dims.rope_base = cfg.rope_base;
                          ia.dims.rms_eps = cfg.rms_eps;
                          ia.n_pool_stride = cap_pools;
                          ia.pools_stride = cap_pools;
                          ia.cells_stride = max_qsa_cells_stride;
                          ia.indexer_enabled = true;
                          if (gpu_qsa_indexer_forward_projected(gpu, ia) != QSA_OK)
                              throw std::runtime_error("prefill batch indexer forward failed");
                      };
                      // The indexer raw_cache is a qd.raw_rows ring; large
                      // chunks (e.g. 256) are split so each call satisfies
                      // M + kpool <= raw_rows.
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
                      if (gpu_qsa_idx_dense_cells(gpu, q_cells, q_ccnt,
                                                  static_cast<int64_t *>(qd.stats), m,
                                                  position, max_qsa_cells_stride, cap_cells) != QSA_OK)
                          throw std::runtime_error("prefill batch dense cells failed");
                  }
                  p_idx.end(); }

                PrefillProf::Scope p_qka(prof, PrefillProf::kQkKvAttn);
                QsaQkPreprocessArgs pa;
                pa.q = q_q;
                pa.k = q_k;
                pa.q_norm_w = static_cast<const float *>(chain->constant(L.qsa.q_norm, (size_t)hd * 4));
                pa.k_norm_w = static_cast<const float *>(chain->constant(L.qsa.k_norm, (size_t)hd * 4));
                pa.M = m;
                pa.pos0 = position;
                pa.n_heads = nq;
                pa.n_kv_heads = nkv;
                pa.head_dim = hd;
                pa.has_gate = true;
                pa.rope_dim = cfg.rope_dim;
                pa.rope_base = cfg.rope_base;
                pa.eps = cfg.rms_eps;
                if (gpu_qsa_qk_preprocess(gpu, pa) != QSA_OK)
                    throw std::runtime_error("prefill batch qk_preprocess failed");

                QsaKvAppendArgs ka;
                ka.k_new = q_k;
                ka.v_new = q_v;
                ka.k_pool = static_cast<float *>(view.k_pool);
                ka.v_pool = static_cast<float *>(view.v_pool);
                ka.block_table = bt;
                ka.M = m;
                ka.pos0 = position;
                ka.page_tokens = view.page_tokens;
                ka.kv_dim = kv_dim;
                ka.n_phys_pages = view.physical_pages;
                ka.n_logical_pages = max_logical;
                ka.page_stride_elems = view.page_stride_elems;
                ka.err_dev = static_cast<int32_t *>(qd.err);
                ka.kv_elem_bytes = pm->config().kv_elem_bytes;
                if (gpu_qsa_kv_append(gpu, ka) != QSA_OK)
                    throw std::runtime_error("prefill batch kv_append failed");

                QsaAttentionArgs aa;
                aa.q = q_q;
                aa.k_pool = static_cast<const float *>(view.k_pool);
                aa.v_pool = static_cast<const float *>(view.v_pool);
                aa.block_table = bt;
                aa.cells = q_cells;
                aa.cells_count = q_ccnt;
                aa.out = q_attn;
                aa.err_dev = static_cast<int32_t *>(qd.err);
                aa.kv_elem_bytes = pm->config().kv_elem_bytes;
                aa.part_scratch = qd.part_scratch;
                aa.part_scratch_bytes = qd.part_scratch_bytes;
                aa.M = m;
                aa.pos0 = position;
                aa.n_heads = nq;
                aa.n_kv_heads = nkv;
                aa.head_dim = hd;
                aa.page_tokens = view.page_tokens;
                aa.n_phys_pages = view.physical_pages;
                aa.n_logical_pages = max_logical;
                aa.page_stride_elems = view.page_stride_elems;
                aa.cells_stride = max_qsa_cells_stride;
                aa.dense = !indexer_enabled;
                aa.has_gate = true;
                aa.scale = 1.0f / std::sqrt(float(hd));
                if (gpu_qsa_attention(gpu, aa) != QSA_OK)
                    throw std::runtime_error("prefill batch attention failed");
                p_qka.end();

                { PrefillProf::Scope p_wo(prof, PrefillProf::kWo);
                  if (!gemm_q8(&ow, q_attn, block_out, m))
                      throw std::runtime_error("prefill batch QSA wo failed");
                  p_wo.end(); }
                QsaState & st = qsa_states[(size_t)L.qsa_idx];
                // W2 attention keeps KV in the paged device pool; only the
                // logical prefix length is needed for the trailing canonical
                // forward.  Skip the context-sized host mirror entirely.
                st.w2_kv_pos = static_cast<int64_t>(position + m);
                chain->counters().w2_attention += (uint64_t)m;
            }
            p_attn.end();
            debug_rows(gpu, "blocka", il, position, block_out, m, hidden);
            PrefillProf::Scope p_comb(prof, 4);
            if (!gpu_prefill_hc_combine_batch_f32(gpu, b_res, block_out, b_inj_a, m, hc, hidden))
                throw std::runtime_error("prefill batch attn combine failed");
            p_comb.end();

            PrefillProf::Scope p_hc_f(prof, 2);
            do_hc_mix(L.hc_ffn, b_inj_f, m);
            p_hc_f.end();
            debug_rows(gpu, "mixf", il, position, b_cur, m, hidden);
            debug_rows(gpu, "resf", il, position, b_res, m, hc_dim);
            if (il == 0) ++moe_mode_a_seq;
            const float renorm_floor = 6.103515625e-5f;
            const Tensor & rw = *L.moe.router;
            PrefillProf::Scope p_router(prof, 6);
            bool mok = true;
            // The tiled F32 GEMM picks its split-K factor per 32-token tile
            // (independent of chunk size), so one batched call keeps the same
            // per-token router numerics as the former 32-token sub-batches.
            mok = gpu_moe_router_f32(
                gpu, b_cur, device_tensor(rw), (int)rw.type,
                m, hidden, n_exp, b_logits, b_probs, b_rk_ids, b_rk_w,
                topk, renorm_floor, true);
            p_router.end();
            if (!mok) throw std::runtime_error("prefill batch MoE router failed");

            if (prefill_prob_state.empty() ||
                il >= static_cast<int>(prefill_prob_state.size()) ||
                !prefill_prob_state[(size_t)il])
                throw std::runtime_error("prefill batch prob state missing");
            float * prob_state = prefill_prob_state[(size_t)il];
            // Fixed 32-token pool windows preserve canonical pool trajectory.
            const bool moe_batch_windows =
                (m > pool_step) && max_moe_subs > 1 && moe_batch_opt_in();
            const bool moe_merge_windows =
                (m > pool_step) && !moe_batch_windows &&
                (merge_cfg > 0 || (merge_cfg < 0 && chunk_cap > 32));
            const bool host_prob_path = chunk_cap > 32;
            int prob_n_win = 1;
            if (host_prob_path) {
                prob_n_win = (m + pool_step - 1) / pool_step;
                prob_host.prepare(gpu, il, b_probs, m, pool_step, prob_state);
            }
            // Shared expert GEMMs run on compute stream before/around grouped
            // experts on the same stream (no host blocking).
            PrefillProf::Scope p_sh(prof, 5);
            const float * gate_inp = static_cast<const float *>(
                chain->constant(L.moe.shexp_gate_inp, (size_t)hidden * 4));
            if (!gate_inp ||
                !prefill_shared_expert(gpu, L.moe.gate_shexp, L.moe.up_shexp,
                    L.moe.down_shexp, gate_inp, b_cur, b_sh_g, b_sh_u, b_sh_h,
                    b_sh_d, b_sh_sg, b_gemm_ws, ws_cap_floats, hidden, ff, m,
                    gemm_q8, [&](const Tensor * t) { return device_tensor(*t); }))
                throw std::runtime_error("prefill batch shared expert failed");
            p_sh.end();
            if (moe_batch_windows) moe_batch.begin_layer();
            if (moe_merge_windows) moe_merge.reset_layer();
            for (int off = 0; off < m; off += pool_step) {
                const int cnt = std::min(pool_step, m - off);
                const int sub_pos = position + off;
                const float * sub_probs = b_probs + (size_t)off * n_exp;
                int ready_n = 0;
                { PrefillProf::Scope p_pool(prof, 7);
                  if (host_prob_path) {
                      const float * agg = prob_host.agg_for(gpu, il, off / pool_step);
                      if (!cache->stepModeAPoolHost(il, agg, &ready_n))
                          throw std::runtime_error("prefill batch stepModeAPool failed");
                  } else {
                      const float * step_arg =
                          (sub_pos == prefill_warm) ? nullptr : prob_state;
                      if (!cache->stepModeAPool(il, step_arg, &ready_n))
                          throw std::runtime_error("prefill batch stepModeAPool failed");
                      // Enqueued after the D2H of the previous aggregate (stream
                      // FIFO) so the copied aggregate is the completed window.
                      if (!gpu_prefill_prob_mean_update_f32(gpu, sub_probs, prob_state,
                                                            cnt, n_exp, 0))
                          throw std::runtime_error("prefill batch prob state update failed");
                  }
                  const int32_t * map_dev = nullptr;
                  if (moe_batch_windows) {
                      map_dev = moe_batch.prepare_map(gpu, cache, il, off / pool_step);
                  } else {
                      const uint64_t map_event = cache->flushSlotMapIfUnchanged(il);
                      if (map_event != 0 && !gpu_event_wait_compute(gpu, map_event))
                          throw std::runtime_error("prefill batch slot map wait failed");
                      map_dev = cache->slotMapDevice(il);
                  }
                  if (!map_dev)
                      throw std::runtime_error("prefill batch pool topk failed");
                  pool_tk.add(off, cnt, map_dev, host_prob_path &&
                              moe_merge_windows && !moe_batch_windows);
                  p_pool.end(); }
                if (!moe_batch_windows) {
                    if (moe_merge_windows) {
                        moe_merge.begin_window(off, cnt);
                        modea_promote_loading(cache, il);
                    } else {
                        { PrefillProf::Scope p_moe(prof, 8);
                          GpuMoeGroupedArgs args;
                          cache->buildMoeArgs(il, cnt, b_cur + (size_t)off * hidden,
                                              b_routed + (size_t)off * hidden, args);
                          args.token_experts = b_tok_e + (size_t)off * topk;
                          args.token_weights = b_tok_w + (size_t)off * topk;
                          if (!gpu_moe_grouped(gpu, args))
                              throw std::runtime_error("prefill batch moe_grouped failed");
                          p_moe.end(); }
                        ++chain->counters().w4_expert_launches;
                        if (host_prob_path || off + cnt < m)
                            modea_promote_loading(cache, il);
                    }
                } else if (off + cnt < m) {
                    // Same boundary fence, then harvest/pin this window's
                    // routed experts before the next pool step may evict.
                    if (!gpu_compute_sync(gpu) || !cache->backend().copySync())
                        throw std::runtime_error("prefill batch pool fence failed");
                    moe_batch.pin_window(gpu, cache, il,
                                         b_tok_e + (size_t)off * topk, cnt, topk);
                }
            }
            if (moe_batch_windows) {
                { PrefillProf::Scope p_moe(prof, 8);
                  GpuMoeGroupedArgs args;
                  cache->buildMoeArgs(il, m, b_cur, b_routed, args);
                  args.token_experts = b_tok_e;
                  args.token_weights = b_tok_w;
                  args.slot_map = moe_batch.dev_map;
                  if (!gpu_moe_grouped(gpu, args))
                      throw std::runtime_error("prefill batch moe_grouped failed");
                  p_moe.end(); }
                ++chain->counters().w4_expert_launches;
            } else if (moe_merge_windows && moe_merge.pending) {
                { PrefillProf::Scope p_pf(prof, 7); pool_tk.flush(); p_pf.end(); }
                { PrefillProf::Scope p_moe(prof, 8);
                  moe_merge_launch(il, moe_merge.pend_start,
                                   moe_merge.pend_end - moe_merge.pend_start);
                  p_moe.end(); }
                moe_merge.clear_pending();
            }

            if (host_prob_path) prob_host.finish_layer(gpu, il, prob_n_win);
            debug_rows(gpu, "moe", il, position, b_routed, m, hidden);
            debug_rows(gpu, "shared", il, position, b_sh_d, m, hidden);
            PrefillProf::Scope p_post(prof, 9);
            if (!gpu_moe_shared_scale_add_f32(gpu, b_routed, b_sh_d, b_sh_sg, m, hidden) ||
                !gpu_prefill_hc_combine_batch_f32(gpu, b_res, b_routed, b_inj_f, m, hc, hidden))
                throw std::runtime_error("prefill batch MoE combine failed");
            p_post.end();
        }
        cache->endStep();
        prof.finish_chunk(prof.active, m);

        history.insert(history.end(), prompt_ids.begin() + position,
                       prompt_ids.begin() + position + m);
        pos = position + m;
        cur_pos += m;
        prefill_batch_tokens += (uint64_t)m;
        ++prefill_batch_chunks;
        if (hprof) { double dt = std::chrono::duration<double, std::milli>(tn() - hp_t).count(); hp_t = tn();
            std::fprintf(stderr, "[hp] chunk %llu %.2f ms\n", (unsigned long long)prefill_batch_chunks, dt); }
    }

    // Flush the trailing window aggregate the canonical D2H ring would have
    // collected on the first post-prefill step so the EMA state matches.
    if (chunk_cap > 32) {
        for (int il = 0; il < cfg.n_layer; ++il)
            cache->applyModeAProbAggregate(il, prob_host.trailing_for(il));
    }
    // Drain compute once before caller continues canonical single-token forward
    // (which does its own HC state upload / token boundary).
    if (!gpu_compute_sync(gpu) || !cache->backend().copySync())
        throw std::runtime_error("prefill batch final sync failed");
    prefill_total_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    prof.report(); if (hprof) std::fprintf(stderr, "[hp] warm %.2f total %.2f ms\n", hp_warm, prefill_total_ms);
    return cur_pos;
}

}  // namespace si
