// Shallow Infra W4 — mem::BudgetPlan derivation (see vram_plan_builder.hpp).
#include "session/vram_plan_builder.hpp"

#include "model/quant.hpp"
#include "session/vram_pool_names.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace si {

namespace {

void addPool(mem::BudgetPlan & plan, const char * name, mem::Purpose purpose,
             mem::PoolKind kind, size_t bytes, size_t slot_bytes = 0,
             size_t alignment = 256) {
    if (bytes == 0) return; // zero-capacity optional pools are omitted
    mem::PoolSpec s;
    s.name = name;
    s.purpose = purpose;
    s.kind = kind;
    s.bytes = bytes;
    s.slot_bytes = slot_bytes;
    s.alignment = alignment;
    plan.pools.push_back(std::move(s));
}

size_t roundUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// MI50 16GB calibration from rocm-smi --showmeminfo vram / hipMemGetInfo:
//   total 17,163,091,968 B (15.984 GiB), idle baseline used 97,353,728 B;
//   validated conservative planning ceiling 16,635,482,079 B (15.493 GiB).
// The headroom ratio (baseline + driver/context reserve) scales the ceiling
// to other SKU totals; the exact ceiling is the fallback when total is 0.
constexpr size_t kMi50TotalBytes = 17163091968ULL;
constexpr size_t kMi50CeilingBytes = 16635482079ULL;
constexpr double kMi50HeadroomFraction =
    double(kMi50TotalBytes - kMi50CeilingBytes) / double(kMi50TotalBytes);

// Conservative estimate of the MTP private scratch arena (fast-draft device
// buffers + verify-batch scratch + MTP QSA device temporaries).  Mirrors the
// allocation lists in qwen4_mtp_gpu_fast.cpp / qwen4_mtp_verify.cpp with a
// small headroom for per-allocation 256 B alignment and future growth.
size_t mtpScratchEstimateBytes(const ModelSpec & spec, const ModelLayout & layout) {
    if (!layout.mtp.enabled) return 0;
    const size_t H = static_cast<size_t>(std::max(0, spec.hidden));
    const size_t hc = static_cast<size_t>(std::max(0, spec.hc.count));
    const size_t hc_dim = hc * H;
    const size_t hc_lr = static_cast<size_t>(std::max(0, spec.hc.low_rank));
    const size_t n_layer = static_cast<size_t>(std::max(0, spec.n_layers));
    const size_t n_exp = static_cast<size_t>(std::max(0, spec.moe.n_experts));
    const size_t topk = static_cast<size_t>(std::max(0, spec.moe.top_k));
    const size_t ff = static_cast<size_t>(std::max(0, spec.moe.expert_ff));
    const size_t vocab = static_cast<size_t>(std::max(0, spec.vocab_size));
    const size_t nq = static_cast<size_t>(std::max(0, spec.attention.n_heads));
    const size_t nkv = static_cast<size_t>(std::max(0, spec.attention.n_kv_heads));
    const size_t hd = static_cast<size_t>(std::max(0, spec.attention.head_dim));
    const size_t idim = static_cast<size_t>(std::max(0, spec.attention.indexer_head_dim));
    const size_t inh = static_cast<size_t>(std::max(0, spec.attention.indexer_heads));
    const size_t q_dim = nq * hd;
    const size_t q_row = q_dim * (spec.attention.output_gate ? 2u : 1u);
    const size_t kv_dim = nkv * hd;
    const size_t ple_dim = spec.ple.enabled
        ? static_cast<size_t>(std::max(0, spec.ple.heads)) *
              static_cast<size_t>(std::max(0, spec.ple.head_dim))
        : 0;
    // GDN projection/buffer widths from the recurrent spec.
    const auto & rec = spec.recurrent;
    const size_t nv = static_cast<size_t>(std::max(0, rec.n_v_heads));
    const size_t nk = static_cast<size_t>(std::max(0, rec.n_k_heads));
    const size_t rqk = static_cast<size_t>(std::max(0, rec.head_dim));
    const size_t rv = static_cast<size_t>(rec.state_dim > 0 ? rec.state_dim
                                                            : rec.head_dim);
    const size_t gdn_ch = 2 * nk * rqk + nv * rv;
    const size_t gdn_qkvz = gdn_ch + nv * rv;
    const size_t gdn_gw = nv * rv;
    const size_t max_ba = 2 * nv;
    const size_t page_tokens =
        layout.mtp.attn.page_tokens > 0 ? static_cast<size_t>(layout.mtp.attn.page_tokens) : 16u;
    const size_t max_logical = layout.mtp.kv_max_logical_pages > 0
        ? static_cast<size_t>(layout.mtp.kv_max_logical_pages)
        : (static_cast<size_t>(layout.max_positions) + page_tokens - 1) / page_tokens;
    const size_t cap_cells = max_logical * page_tokens;
    const size_t kp = static_cast<size_t>(
        spec.attention.compress_ratio > 0 ? spec.attention.compress_ratio : 1);
    const size_t cap_pools = (cap_cells + kp - 1) / kp;
    const size_t cell_stride = cap_cells;
    const size_t ws_floats = 2ull * 1024 * 1024; // verify gemm/shared workspace
    const size_t cap_m = 8;
    const bool has_ple = spec.ple.enabled && spec.ple.layer >= 0 &&
                         spec.ple.layer < spec.n_layers;

    // --- verify batch scratch (MtpVerifyScratch::alloc_f/alloc_i list) ---
    size_t vf = 0;
    vf += cap_m * H;                       // b_emb
    vf += cap_m * hc_dim;                  // b_res
    vf += n_layer * cap_m * H;             // b_cur
    vf += 3 * cap_m * H;                   // ffn_cur/head_cur/block
    vf += cap_m * hc_dim;                  // b_xn
    vf += cap_m * (hc_lr + hc);            // b_li
    vf += cap_m * hc_lr;                   // b_lo
    vf += cap_m * hc_dim;                  // b_gate
    vf += 2 * cap_m * hc;                  // inj_a/f
    vf += cap_m * H;                       // b_routed
    vf += 3 * cap_m * ff;                  // shared g/u/h
    vf += cap_m * H;                       // shared down
    vf += cap_m;                           // shared gate
    vf += 2 * cap_m * n_exp;               // router logits/probs
    vf += n_layer * cap_m * n_exp;         // all probs
    vf += 4 * cap_m * topk;                // rk ids/w + tok e/w
    vf += ws_floats;                       // b_gemm_ws
    if (has_ple) {
        vf += cap_m * ple_dim + cap_m * hc_dim + cap_m * H +
              3 * cap_m * hc_dim + cap_m * hc; // PLE apply buffers
    }
    vf += n_layer * cap_m * gdn_qkvz;      // saved qkvz
    vf += n_layer * cap_m * max_ba;        // saved beta/alpha
    vf += 2 * cap_m * nv + cap_m * gdn_ch + 2 * cap_m * gdn_gw;
    vf += cap_m * q_row + 2 * cap_m * kv_dim + cap_m * idim +
          cap_m * inh * idim + cap_m * q_dim;
    vf += cap_m * cap_pools * 2;           // q_scores + q_sel
    vf += cap_m * 3;                       // q_pcnt/q_ccnt + b_argmax
    vf += cap_m * cell_stride;             // q_cells
    vf += cap_m * vocab;                   // b_head_logits

    // --- fast draft persistent scratch (init_device_chain allocation list) ---
    const size_t seed_cap = 256;
    const size_t seed_ws = 4ull * 1024 * 1024;
    size_t ff_fast = 0;
    // dv_* base buffers
    ff_fast += hc * 2 * H;                 // dv_eh
    ff_fast += 4 * hc_dim;                 // res/xn/gate/hnorm_w (hnorm separate)
    ff_fast += hc_dim;                     // dv_hnorm
    ff_fast += (hc_lr + hc) + hc_lr + hc;  // li/lo/inj
    ff_fast += 3 * H;                      // mixed/block/sh_d
    ff_fast += vocab;                      // dv_logits
    ff_fast += 2 * n_exp;                  // router logits/probs
    ff_fast += 2 * topk;                   // weights/ids
    ff_fast += 3 * ff + 1;                 // shared g/u/h + sg
    // seed_* batched buffers
    ff_fast += seed_cap * (hc * 2 * H + 3 * hc_dim + (hc_lr + hc) +
                           hc_lr + hc + H + 2 * kv_dim + idim);
    ff_fast += seed_ws;                    // dv_seed_ws
    // Optional BF16 seed-weight copies (eh_proj, hc_attn down/up, QSA wk/wv).
    const size_t seed_bf16_bytes =
        2u * (2u * H * H + hc_dim * (hc_lr + hc) + hc_lr * hc_dim +
              2u * H * kv_dim);

    // --- MTP QSA device temporaries (ensure_qsa_device_temps) ---
    const size_t q_bytes = nq * (spec.attention.output_gate ? 2 * hd : hd) * sizeof(float);
    const size_t kv_bytes = nkv * hd * sizeof(float);
    const size_t qsa_bytes =
        q_bytes + 2 * kv_bytes + idim * sizeof(float) +
        inh * idim * sizeof(float) + nq * hd * sizeof(float) +
        cap_cells * idim * sizeof(float) +
        cap_pools * (sizeof(float) + sizeof(int32_t)) + 2 * sizeof(int32_t) +
        cap_cells * sizeof(int32_t) + 3 * sizeof(int64_t) + sizeof(int32_t) +
        16 * nq * (hd + 4) * sizeof(float) + 256;

    size_t total = (vf + ff_fast) * sizeof(float) + qsa_bytes + seed_bf16_bytes;
    // 256 B lease alignment per allocation + 20% headroom.
    total += 64ull * 1024ull;
    total += total / 5;
    total = roundUp(total, 1024ULL * 1024ULL);
    return total;
}

} // namespace

size_t planningUsableBytes(size_t hip_free_bytes, size_t hip_total_bytes) {
    size_t ceiling = kMi50CeilingBytes;
    if (hip_total_bytes > 0) {
        // SKU-aware ceiling: total minus the calibrated headroom fraction.
        const double reserve_f =
            double(hip_total_bytes) * kMi50HeadroomFraction + 0.5;
        const size_t reserve = static_cast<size_t>(std::min(
            reserve_f, double(hip_total_bytes) / 2.0));
        ceiling = hip_total_bytes - reserve;
    }
    size_t usable = ceiling;
    // hipMemGetInfo free already reflects baseline/other-process usage and is
    // always the hard upper bound.
    if (hip_free_bytes != 0 && hip_free_bytes < usable) usable = hip_free_bytes;
    return usable;
}

bool buildVramBudgetPlan(const ModelSpec & spec, const VramPlanParams & params,
                         VramPlanResult * out, std::string * err) {
    if (out) *out = VramPlanResult{};
    auto fail = [&](const std::string & msg) -> bool {
        if (err) *err = msg;
        if (out) out->plan = mem::BudgetPlan{};
        return false;
    };

    std::string layout_err;
    ModelLayout layout = buildModelLayout(spec, params.max_positions, &layout_err);
    if (!layout_err.empty()) return fail("layout resolution failed: " + layout_err);

    const int sessions = std::max(1, params.max_sessions);
    const int gdn_slots = params.gdn_slots > 0 ? params.gdn_slots : sessions;
    const int indexer_slots = params.indexer_slots > 0 ? params.indexer_slots : sessions;
    const int ple_slots = params.ple_slots > 0 ? params.ple_slots : sessions;
    const int mtp_slots = params.mtp_slots > 0 ? params.mtp_slots : sessions;

    const size_t usable = params.usable_bytes > 0
                              ? params.usable_bytes
                              : planningUsableBytes(0, 0);
    const size_t reserve = params.reserve_bytes;
    if (usable <= reserve) return fail("usable_bytes <= reserve_bytes");

    VramPlanResult result;
    result.layout = std::move(layout);
    result.max_sessions = sessions;
    result.gdn_slots = gdn_slots;
    result.indexer_slots = indexer_slots;
    result.ple_slots = ple_slots;
    result.mtp_slots = mtp_slots;

    mem::BudgetPlan & plan = result.plan;
    plan.usable_bytes = usable;
    plan.reserve_bytes = reserve;

    // --- 1. Static weights (W5 fills the real GGUF resident size) ----------
    addPool(plan, "static_weights", mem::Purpose::StaticWeights,
            mem::PoolKind::Arena, params.static_weights_bytes);

    // --- 2. Expert geometry (one gate/up/down FixedSlot pool per MoE layer)
    const int wtype = params.expert_w_type > 0 ? params.expert_w_type
                                               : spec.quant.weight_type;
    const int down_wtype = params.expert_down_w_type > 0
                               ? params.expert_down_w_type
                               : wtype;
    size_t sum_expert_slot_total = 0;
    int max_top_k = spec.moe.top_k;
    for (int layer : result.layout.moe_layers) {
        const LayerLayout * ll = result.layout.find(layer);
        if (!ll) continue;
        VramExpertLayerGeom g;
        g.layer = layer;
        const int layer_gu_type =
            (layer >= 0 && static_cast<size_t>(layer) < params.expert_gate_types_by_layer.size() &&
             params.expert_gate_types_by_layer[static_cast<size_t>(layer)] > 0)
                ? params.expert_gate_types_by_layer[static_cast<size_t>(layer)]
                : wtype;
        const int layer_down_type =
            (layer >= 0 && static_cast<size_t>(layer) < params.expert_down_types_by_layer.size() &&
             params.expert_down_types_by_layer[static_cast<size_t>(layer)] > 0)
                ? params.expert_down_types_by_layer[static_cast<size_t>(layer)]
                : down_wtype;
        try {
            g.gate_up_slot_bytes =
                type_row_bytes(static_cast<GgufType>(layer_gu_type), spec.hidden) *
                static_cast<size_t>(ll->expert_ff);
            g.down_slot_bytes =
                type_row_bytes(static_cast<GgufType>(layer_down_type), ll->expert_ff) *
                static_cast<size_t>(spec.hidden);
        } catch (const std::exception & e) {
            return fail(std::string("expert stride for layer ") +
                        std::to_string(layer) + " failed: " + e.what() +
                        " (pass expert_w_type=8 for non-256-aligned tiny dims)");
        }
        g.expert_slot_total_bytes = 2 * g.gate_up_slot_bytes + g.down_slot_bytes;
        sum_expert_slot_total += g.expert_slot_total_bytes;
        max_top_k = std::max(max_top_k, ll->moe_top_k);
        result.expert_layers.push_back(g);
    }

    // --- 2b. MTP draft block private pools (fully resident) ---------------
    // The draft layer has its own routed expert table, private f32 KV cache
    // and persistent scratch; size them explicitly instead of hiding them in
    // the generic compatibility workspace arena.
    std::vector<int> mtp_layers;
    size_t mtp_expert_gu_slot = 0, mtp_expert_dn_slot = 0;
    int mtp_expert_count = 0;
    if (result.layout.mtp.enabled && spec.mtp.n_blocks > 0) {
        const int mtp_gu_type = params.mtp_expert_gate_type > 0
                                    ? params.mtp_expert_gate_type
                                    : wtype;
        const int mtp_dn_type = params.mtp_expert_down_type > 0
                                    ? params.mtp_expert_down_type
                                    : down_wtype;
        const int ff = spec.moe.expert_ff > 0
                           ? spec.moe.expert_ff
                           : (spec.moe.shared_ff > 0 ? spec.moe.shared_ff : 0);
        if (spec.hidden <= 0 || ff <= 0)
            return fail("MTP expert geometry unavailable (hidden/expert_ff)");
        try {
            mtp_expert_gu_slot =
                type_row_bytes(static_cast<GgufType>(mtp_gu_type), spec.hidden) *
                static_cast<size_t>(ff);
            mtp_expert_dn_slot =
                type_row_bytes(static_cast<GgufType>(mtp_dn_type), ff) *
                static_cast<size_t>(spec.hidden);
        } catch (const std::exception & e) {
            return fail(std::string("MTP expert stride failed: ") + e.what());
        }
        mtp_expert_count = params.mtp_expert_slots > 0
                               ? params.mtp_expert_slots
                               : std::max(1, spec.moe.n_experts);
        for (int b = 0; b < spec.mtp.n_blocks; ++b)
            mtp_layers.push_back(spec.mtp.first_block + b);
        result.mtp_expert_bytes =
            static_cast<size_t>(spec.mtp.n_blocks) *
            static_cast<size_t>(mtp_expert_count) *
            (2 * mtp_expert_gu_slot + mtp_expert_dn_slot);
    }
    if (result.layout.mtp.enabled && result.layout.mtp.kv_page_bytes > 0 &&
        result.layout.mtp.kv_active_pages > 0) {
        result.mtp_kv_bytes =
            static_cast<size_t>(std::max(1, result.layout.mtp.n_blocks)) *
            static_cast<size_t>(result.layout.mtp.kv_active_pages) *
            result.layout.mtp.kv_page_bytes;
    }
    if (result.layout.mtp.enabled) {
        result.mtp_scratch_bytes = params.mtp_scratch_bytes > 0
                                       ? params.mtp_scratch_bytes
                                       : mtpScratchEstimateBytes(spec, result.layout);
    }

    // --- 3. Per-session state pools (GDN / indexer / PLE / MTP) -----------
    size_t session_pools_bytes = 0;
    for (const LayerLayout & ll : result.layout.layers) {
        if (ll.is_recurrent && ll.gdn_state_bytes + ll.gdn_conv_bytes > 0) {
            const size_t slot = ll.gdn_state_bytes + ll.gdn_conv_bytes;
            addPool(plan, vram_pool::gdnState(ll.layer_index).c_str(),
                    mem::Purpose::RecurrentStateSlots, mem::PoolKind::FixedSlot,
                    slot * static_cast<size_t>(gdn_slots), slot);
            session_pools_bytes += slot * gdn_slots;
        }
        if (ll.is_attention && ll.indexer_total_bytes > 0) {
            addPool(plan, vram_pool::indexerCache(ll.layer_index).c_str(),
                    mem::Purpose::IndexerCache, mem::PoolKind::FixedSlot,
                    ll.indexer_total_bytes * static_cast<size_t>(indexer_slots),
                    ll.indexer_total_bytes);
            session_pools_bytes += ll.indexer_total_bytes * indexer_slots;
        }
    }
    if (result.layout.ple.enabled && result.layout.ple.bytes > 0) {
        const size_t slot = result.layout.ple.bytes;
        addPool(plan, vram_pool::pleHistory(), mem::Purpose::Custom,
                mem::PoolKind::FixedSlot, slot * ple_slots, slot);
        session_pools_bytes += slot * ple_slots;
    }
    if (result.layout.mtp.enabled) {
        const MtpLayout & mtp = result.layout.mtp;
        // One slot per (session, MTP block); n_blocks is 1 on both presets.
        const size_t mtp_pool_slots =
            static_cast<size_t>(mtp_slots) * static_cast<size_t>(std::max(1, mtp.n_blocks));
        if (mtp.indexer_total_bytes > 0) {
            addPool(plan, vram_pool::mtpIndexer(), mem::Purpose::IndexerCache,
                    mem::PoolKind::FixedSlot,
                    mtp.indexer_total_bytes * mtp_pool_slots,
                    mtp.indexer_total_bytes);
            session_pools_bytes += mtp.indexer_total_bytes * mtp_pool_slots;
        }
        const size_t mtp_state_slot = mtp.h_next_bytes + mtp.res_hist_bytes;
        if (mtp_state_slot > 0) {
            addPool(plan, vram_pool::mtpState(),
                    mem::Purpose::SpeculativeState,
                    mem::PoolKind::FixedSlot,
                    mtp_state_slot * mtp_pool_slots,
                    mtp_state_slot);
            session_pools_bytes += mtp_state_slot * mtp_pool_slots;
        }
    }

    // --- 4. Shared control Arena estimate ---------------------------------
    // block tables: 2 double buffers per session per attention layer, each
    // max_logical_pages int32; plus MTP table headroom.
    size_t control = 0;
    const int mtp_tables =
        result.layout.mtp.enabled ? std::max(1, result.layout.mtp.n_blocks) : 0;
    control += static_cast<size_t>(sessions) * 2 *
               result.layout.max_logical_pages * sizeof(int32_t) *
               (result.layout.attention_layers.size() + mtp_tables);
    // expert slot_maps (double buffered) + token assignment buffers.
    const int assign_cap = std::max({1, spec.moe.top_k * 8, params.max_positions});
    for (const VramExpertLayerGeom & g : result.expert_layers) {
        control += 2 * static_cast<size_t>(spec.moe.n_experts) * sizeof(int32_t);
        control += 2 * static_cast<size_t>(assign_cap) *
                   static_cast<size_t>(spec.moe.top_k) *
                   (sizeof(int32_t) + sizeof(float));
        (void)g;
    }
    // MTP private ExpertCache layer(s): slot_map double buffer + assignment
    // token buffers, plus the private PageManager block tables.
    const int mtp_assign_cap =
        std::max({1, spec.moe.top_k * 8, result.layout.max_positions});
    for (size_t i = 0; i < mtp_layers.size(); ++i) {
        control += 2 * static_cast<size_t>(spec.moe.n_experts) * sizeof(int32_t);
        control += 2 * static_cast<size_t>(mtp_assign_cap) *
                   static_cast<size_t>(spec.moe.top_k) *
                   (sizeof(int32_t) + sizeof(float));
        control += 2 * static_cast<size_t>(result.layout.mtp.kv_max_logical_pages) *
                   sizeof(int32_t);
    }
    control = roundUp(control * 5 / 4 + 4096, 256);
    if (params.control_bytes > 0) control = params.control_bytes;
    result.control_bytes = control;
    addPool(plan, vram_pool::kControl(), mem::Purpose::Custom,
            mem::PoolKind::Arena, control);

    // --- 5. Workspace / staging Arenas ------------------------------------
    if (params.include_workspace && params.workspace_bytes > 0)
        addPool(plan, "workspace_activations", mem::Purpose::WorkspaceActivations,
                mem::PoolKind::Arena, params.workspace_bytes);
    if (params.include_staging && params.staging_bytes > 0)
        addPool(plan, "upload_staging", mem::Purpose::UploadStaging,
                mem::PoolKind::Arena, params.staging_bytes);

    // --- 6. MTP tentative shadow Arena -------------------------------------
    size_t tentative = 0;
    if (params.include_mtp_tentative) {
        if (params.mtp_tentative_bytes > 0) {
            tentative = params.mtp_tentative_bytes;
        } else {
            // One shadow per mutable buffer; the Arena sub-allocator rounds
            // each lease to 256 B, so reserve 25% headroom + alignment.
            tentative = roundUp(
                static_cast<size_t>(sessions) * result.layout.bytesPerSessionDevice() *
                    5 / 4 + 4096,
                256);
        }
        result.tentative_bytes = tentative;
        addPool(plan, vram_pool::kTentative(), mem::Purpose::SpeculativeState,
                mem::PoolKind::Arena, tentative);
    }

    // --- 7. Fixed subtotal (everything except expert slots + KV pages) -----
    size_t fixed_total = params.static_weights_bytes + session_pools_bytes +
                         control +
                         (params.include_workspace ? params.workspace_bytes : 0) +
                         (params.include_staging ? params.staging_bytes : 0) +
                         tentative +
                         result.mtp_expert_bytes + result.mtp_kv_bytes +
                         result.mtp_scratch_bytes;
    result.fixed_non_kv_expert_bytes = fixed_total;

    size_t remaining = usable - reserve - fixed_total;
    if (remaining > usable) { // unsigned underflow guard
        return fail("fixed pools + reserve exceed usable_bytes (reduce "
                    "sessions/positions/features or raise usable_bytes)");
    }

    // --- 8. Expert slots per MoE layer -------------------------------------
    size_t sum_kv_page_bytes = 0;
    for (int layer : result.layout.attention_layers) {
        const LayerLayout * ll = result.layout.find(layer);
        if (ll) sum_kv_page_bytes += ll->kv_page_bytes;
    }
    int expert_slots = params.expert_slots_per_layer;
    size_t expert_total = 0;
    if (expert_slots > 0) {
        if (expert_slots < max_top_k) {
            return fail("expert_slots_per_layer < moe.top_k (one token must "
                        "fit its top-k experts per layer)");
        }
        for (VramExpertLayerGeom & g : result.expert_layers) {
            g.slots = expert_slots;
            expert_total += static_cast<size_t>(expert_slots) * g.expert_slot_total_bytes;
        }
    } else {
        size_t expert_budget = params.expert_pool_budget_bytes;
        if (expert_budget == 0) {
            // W7-02: size the automatic expert tier from what is actually
            // left after the explicitly-requested KV pages and a 768 MiB
            // workspace/compat reserve (still capped at 8 GiB), instead of
            // blindly taking 45% of `remaining`.  On the 16 GB MI50 that 45%
            // rule stopped at 72 slots (6.1 GiB) even though 96 slots (8 GiB)
            // fit and eliminated ~95% of evictions in the W7 sweep.  When KV
            // is left automatic (kv_pages_per_layer == 0) the legacy 45% rule
            // still applies so KV still gets the majority of what is left.
            if (params.kv_pages_per_layer > 0 && sum_kv_page_bytes > 0) {
                const size_t kv_known =
                    static_cast<size_t>(params.kv_pages_per_layer) * sum_kv_page_bytes;
                const size_t compat_reserve = 768ULL * 1024ULL * 1024ULL;
                const size_t avail =
                    remaining > kv_known + compat_reserve
                        ? remaining - kv_known - compat_reserve
                        : 0;
                expert_budget = std::min<size_t>(avail, static_cast<size_t>(8) * kGiB);
            }
            if (expert_budget == 0)
                expert_budget = std::min(remaining * 45 / 100,
                                         static_cast<size_t>(8) * kGiB);
        }
        if (sum_expert_slot_total == 0) {
            expert_slots = 0;
        } else {
            expert_slots = static_cast<int>(expert_budget / sum_expert_slot_total);
            if (expert_slots < max_top_k) {
                return fail("expert pool budget cannot hold top_k=" +
                            std::to_string(max_top_k) + " slots/layer; "
                            "increase expert_pool_budget_bytes or reduce "
                            "sessions/positions");
            }
            for (VramExpertLayerGeom & g : result.expert_layers) {
                g.slots = expert_slots;
                expert_total += static_cast<size_t>(expert_slots) * g.expert_slot_total_bytes;
            }
        }
    }
    result.expert_slots_per_layer = expert_slots;

    // --- 9. KV pages per attention layer ----------------------------------
    int kv_pages = params.kv_pages_per_layer;
    size_t kv_total = 0;
    if (sum_kv_page_bytes > 0) {
        if (kv_pages > 0) {
            kv_total = static_cast<size_t>(kv_pages) * sum_kv_page_bytes;
        } else {
            size_t kv_budget = params.kv_budget_bytes;
            if (kv_budget == 0) {
                // Auto split: KV gets whatever the expert pool did not consume.
                kv_budget = remaining > expert_total ? remaining - expert_total : 0;
            }
            kv_pages = static_cast<int>(kv_budget / sum_kv_page_bytes);
            if (kv_pages < 1) {
                return fail("KV budget cannot hold one page per attention "
                            "layer; increase kv_budget_bytes or reduce "
                            "expert_pool_budget_bytes");
            }
            kv_total = static_cast<size_t>(kv_pages) * sum_kv_page_bytes;
        }
        if (kv_pages < result.layout.max_logical_pages) {
            result.warnings.push_back(
                "kv_pages_per_layer=" + std::to_string(kv_pages) +
                " < max_logical_pages=" +
                std::to_string(result.layout.max_logical_pages) +
                ": PageManager will evict/spill cold pages");
        }
    }
    result.kv_pages_per_layer = kv_pages;

    // --- 10. Emit expert + KV FixedSlot pools ------------------------------
    for (const VramExpertLayerGeom & g : result.expert_layers) {
        const size_t slots = static_cast<size_t>(g.slots);
        addPool(plan, vram_pool::expertGate(g.layer).c_str(),
                mem::Purpose::ExpertSlotPool, mem::PoolKind::FixedSlot,
                slots * g.gate_up_slot_bytes, g.gate_up_slot_bytes);
        addPool(plan, vram_pool::expertUp(g.layer).c_str(),
                mem::Purpose::ExpertSlotPool, mem::PoolKind::FixedSlot,
                slots * g.gate_up_slot_bytes, g.gate_up_slot_bytes);
        addPool(plan, vram_pool::expertDown(g.layer).c_str(),
                mem::Purpose::ExpertSlotPool, mem::PoolKind::FixedSlot,
                slots * g.down_slot_bytes, g.down_slot_bytes);
    }
    for (int layer : result.layout.attention_layers) {
        const LayerLayout * ll = result.layout.find(layer);
        if (!ll || ll->kv_page_bytes == 0) continue;
        addPool(plan, vram_pool::kvPages(layer).c_str(),
                mem::Purpose::KVCachePages, mem::PoolKind::FixedSlot,
                static_cast<size_t>(kv_pages) * ll->kv_page_bytes,
                ll->kv_page_bytes);
    }
    // MTP draft block private pools: resident expert table, private KV page
    // pool, and its scratch Arena.
    if (mtp_expert_count > 0 && mtp_expert_gu_slot > 0 && mtp_expert_dn_slot > 0) {
        for (int layer : mtp_layers) {
            const size_t slots = static_cast<size_t>(mtp_expert_count);
            addPool(plan, vram_pool::expertGate(layer).c_str(),
                    mem::Purpose::ExpertSlotPool, mem::PoolKind::FixedSlot,
                    slots * mtp_expert_gu_slot, mtp_expert_gu_slot);
            addPool(plan, vram_pool::expertUp(layer).c_str(),
                    mem::Purpose::ExpertSlotPool, mem::PoolKind::FixedSlot,
                    slots * mtp_expert_gu_slot, mtp_expert_gu_slot);
            addPool(plan, vram_pool::expertDown(layer).c_str(),
                    mem::Purpose::ExpertSlotPool, mem::PoolKind::FixedSlot,
                    slots * mtp_expert_dn_slot, mtp_expert_dn_slot);
        }
    }
    if (result.layout.mtp.enabled && result.layout.mtp.kv_page_bytes > 0 &&
        result.layout.mtp.kv_active_pages > 0) {
        for (int layer : mtp_layers) {
            addPool(plan, vram_pool::kvPages(layer).c_str(),
                    mem::Purpose::KVCachePages, mem::PoolKind::FixedSlot,
                    static_cast<size_t>(result.layout.mtp.kv_active_pages) *
                        result.layout.mtp.kv_page_bytes,
                    result.layout.mtp.kv_page_bytes);
        }
    }
    if (result.mtp_scratch_bytes > 0) {
        addPool(plan, vram_pool::mtpScratch(),
                mem::Purpose::WorkspaceActivations, mem::PoolKind::Arena,
                result.mtp_scratch_bytes);
    }

    (void)kv_total;
    // --- 11. Final capacity validation (VramManager::init re-checks) ------
    size_t pool_total = 0;
    for (const mem::PoolSpec & s : plan.pools) pool_total += s.bytes;
    if (pool_total + reserve > usable) {
        return fail("planned pools " + std::to_string(pool_total) +
                    " B + reserve " + std::to_string(reserve) +
                    " B exceed usable " + std::to_string(usable) + " B");
    }
    if (pool_total > usable) return fail("pool total exceeds usable_bytes");

    // --- 12. StateLayout descriptive mirror (same names, layer field left 0
    // so to_pool_specs() does not append ".layer<N>" and rename pools) ------
    result.state_layout.model_name = spec.name;
    result.state_layout.model_family = spec.family;
    for (const mem::PoolSpec & s : plan.pools) {
        mem::StateLayoutEntry e;
        e.name = s.name;
        e.purpose = s.purpose;
        e.alignment = s.alignment;
        e.slab = (s.kind == mem::PoolKind::Arena);
        if (e.slab) {
            e.element_bytes = s.bytes;
            e.element_count = 1;
        } else {
            e.element_bytes = s.slot_bytes;
            e.element_count = s.slot_bytes > 0 ? s.bytes / s.slot_bytes : 0;
        }
        result.state_layout.entries.push_back(std::move(e));
    }

    if (out) *out = std::move(result);
    return true;
}

} // namespace si
