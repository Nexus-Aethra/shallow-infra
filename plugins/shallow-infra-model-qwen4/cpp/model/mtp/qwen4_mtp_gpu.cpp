// MTP GPU adapter: lifecycle, geometry, step orchestration and A/B dump.
// The W2 (QSA) and W4 (MoE) step bodies live in qwen4_mtp_gpu_qsa.cpp and
// qwen4_mtp_gpu_moe.cpp respectively.
#include "mtp/qwen4_mtp_gpu_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <sstream>

namespace si {

// ---------------------------------------------------------------------------
// Direct backend: zero-fill through a synchronous H2D of a zero host buffer.
// ---------------------------------------------------------------------------
void * MtpGpuCopyBackend::allocZero(size_t nbytes) {
    void * p = gpu_alloc(g_, nbytes);
    if (!p || nbytes == 0) return p;
    std::vector<char> zero(nbytes, 0);
    if (!gpu_h2d_sync(g_, p, zero.data(), nbytes)) {
        gpu_free(g_, p, nbytes);
        return nullptr;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Public adapter pimpl.
// ---------------------------------------------------------------------------
MtpGpuAdapter::MtpGpuAdapter(Qwen4Engine::Impl & impl) : st_(new MtpGpuState(impl)) {}
MtpGpuAdapter::~MtpGpuAdapter() {
    if (st_ && st_->ab_n > 0) st_->write_summary();
}

bool MtpGpuAdapter::init(std::string * err) { return st_->init(err); }

const std::vector<float> & MtpGpuAdapter::run(int token_id, const std::vector<float> & h_in,
                                              bool shadow) {
    return st_->run(token_id, h_in, shadow);
}
void MtpGpuAdapter::truncate_to(int target_len) { st_->truncate_to(target_len); }
void MtpGpuAdapter::reconcile(int host_pos) { st_->reconcile(host_pos); }
void MtpGpuAdapter::compare_cpu(const std::vector<float> & cpu_logits) {
    st_->compare_cpu(cpu_logits);
}
uint64_t MtpGpuAdapter::steps() const { return st_ ? st_->steps : 0; }
uint64_t MtpGpuAdapter::shadowSteps() const { return st_ ? st_->shadow_steps : 0; }
uint64_t MtpGpuAdapter::committedSteps() const { return st_ ? st_->committed_steps : 0; }
int MtpGpuAdapter::mtp_layer() const { return st_ ? st_->mtp_il : -1; }
std::string MtpGpuAdapter::statsJson() const {
    return st_ ? st_->statsJson() : std::string("null");
}
bool MtpGpuAdapter::sessionValid() const { return st_ && st_->session_valid; }

std::vector<std::pair<int, std::vector<float>>> MtpGpuAdapter::take_replay_inputs() {
    return st_ ? st_->take_inputs()
               : std::vector<std::pair<int, std::vector<float>>>{};
}

// ---------------------------------------------------------------------------
// State lifecycle.
// ---------------------------------------------------------------------------
bool MtpGpuState::init(std::string * err) {
    auto fail = [&](const std::string & msg) -> bool {
        if (err) *err = msg;
        std::fprintf(stderr, "[mtp-gpu] init failed: %s\n", msg.c_str());
        release();
        return false;
    };

    // Test-only fault injection (see internal.hpp).  Parsed before any failure
    // path so SI_MTP_GPU_FAULT=init exercises the init-failure CPU fallback.
    if (const char * f = std::getenv("SI_MTP_GPU_FAULT")) {
        const std::string fs = f;
        if (fs == "init") fault_mode = 1;
        else if (fs == "session") fault_mode = 2;
        else if (fs == "step") fault_mode = 3;
    }
    if (const char * a = std::getenv("SI_MTP_GPU_FAULT_AFTER")) {
        const int v = std::atoi(a);
        if (v >= 1) fault_after = static_cast<uint64_t>(v);
    }

    if (!e.use_gpu || !e.gpu || !e.runtime_ || !e.chain)
        return fail("GPU runtime/chain is unavailable");
    if (!e.runtime_->sessions() || e.runtime_->sessionId() < 0)
        return fail("SessionManager/session id is unavailable");
    if (!e.mtp.ok || !e.mtp.layer.qsa.wq || !e.mtp.layer.moe.gate_exps)
        return fail("MTP weights are not bound");
    if (fault_mode == 1)
        return fail("injected SI_MTP_GPU_FAULT=init (test fallback)");

    g = e.gpu;
    chain = e.chain.get();
    rt = e.runtime_;
    sid = rt->sessionId();
    sessions_ptr = rt->sessions();
    mtp_il = e.cfg.n_layer;  // dynamic: blk.<n_layer> from GGUF/ModelConfig

    const auto & layout = rt->planResult().layout;
    const auto & ma = layout.mtp.attn;
    pool_capacity = layout.mtp.indexer_pool_capacity;
    hidden = e.cfg.hidden;
    hd = e.cfg.head_dim;
    nq = e.cfg.n_heads;
    nkv = e.cfg.n_kv_heads;
    kv_dim = nkv * hd;
    q_dim = nq * hd;
    idim = e.cfg.indexer_head_dim;
    inh = e.cfg.indexer_heads;
    // kpool precedence: explicit MTP weight -> a per-layer compress_ratios
    // entry that happens to cover the draft index (some configs size the vector
    // to n_layer+1) -> model-level scalar compress_ratio.  The trunk vector is
    // normally sized n_layer (indices 0..n_layer-1), so the draft index is out
    // of range and the scalar fallback applies; the Qwen4 weights set kpool.
    if (e.mtp.layer.qsa.kpool > 0) {
        kp = e.mtp.layer.qsa.kpool;
    } else if (mtp_il < static_cast<int>(e.cfg.compress_ratios.size()) &&
               e.cfg.compress_ratios[(size_t)mtp_il] > 0) {
        kp = e.cfg.compress_ratios[(size_t)mtp_il];
    } else {
        kp = e.cfg.compress_ratio;
    }
    topk = e.cfg.n_experts_used;
    if (hidden <= 0 || hd <= 0 || kv_dim <= 0 || topk <= 0 || kp <= 0)
        return fail("invalid MTP geometry from ModelConfig");

    max_pos = layout.max_positions > 0 ? layout.max_positions : 64;
    page_tokens = ma.page_tokens > 0 ? ma.page_tokens : rt->spec().attention.page_tokens;
    if (page_tokens <= 0) page_tokens = 16;  // kernel page default, not model geometry
    // MTP draft owns a private KV PageManager that stays f32 regardless of
    // the trunk KV dtype (kv_dtype=1 for trunk FP16 KV pools).
    const int max_logical = (max_pos + page_tokens - 1) / page_tokens;
    cap_cells = max_logical * page_tokens;
    cap_pools = (cap_cells + kp - 1) / kp;

    // ---- Copy backend: copies/events delegate, allocs use gpu_alloc ----
    auto inner = rt->copyBackend();
    if (!inner) return fail("runtime copy backend is unavailable");
    be = std::make_shared<MtpGpuCopyBackend>(g, std::move(inner));

    auto * vm = &rt->manager();
    auto plan_pool_slots = [&](const std::string & name) -> int {
        if (!rt->initialized()) return 0;
        const int idx = vm->find_pool(name);
        if (idx < 0) return 0;
        const auto & spec = vm->plan().pools[static_cast<size_t>(idx)];
        return spec.slot_bytes > 0
                   ? static_cast<int>(spec.bytes / spec.slot_bytes)
                   : 0;
    };

    // ---- Private W4 PageManager for the MTP KV cache ----
    PageManagerConfig pc;
    pc.page_tokens = page_tokens;
    pc.kv_dim = kv_dim;
    pc.kv_elem_bytes = 4;
    pc.max_logical_pages = max_logical;
    pc.active_pool_pages = max_logical + 2;
    pc.host_cold_pages = 0;
    pc.layer_id = mtp_il;
    const bool vram_kv = rt->initialized() &&
                         vm->find_pool(vram_pool::kvPages(mtp_il)) >= 0;
    pm = std::make_unique<PageManager>(pc, be, vram_kv ? vm : nullptr);
    if (!pm->createTable(sid)) return fail("MTP PageManager createTable failed");

    // ---- Private W4 ExpertCache for the MTP routed experts ----
    const Tensor & gex = *e.mtp.layer.moe.gate_exps;
    const Tensor & uex = *e.mtp.layer.moe.up_exps;
    const Tensor & dex = *e.mtp.layer.moe.down_exps;
    if (static_cast<int>(gex.type) != static_cast<int>(uex.type))
        return fail("MTP gate/up expert quant types differ; grouped kernel needs one w_type");
    ExpertCacheConfig ec_cfg;
    ec_cfg.layer_ids = {mtp_il};
    ec_cfg.num_experts = e.cfg.n_experts;
    ec_cfg.top_k = topk;
    ec_cfg.hidden = hidden;
    ec_cfg.expert_ff = e.cfg.expert_ff;
    ec_cfg.w_type = static_cast<int>(gex.type);
    ec_cfg.down_w_type = static_cast<int>(dex.type);
    // W8-05: size the private MTP expert tier from a bounded byte budget and
    // the real per-slot footprint (gate+up+down expert slices) instead of a
    // hard floor of 16.  top_k is the hard correctness minimum (one token's
    // routed experts must be resident); n_experts is the upper cap.  The MTP
    // layer is demand-only (no one-token-ahead predictor), so this is a
    // residency/reuse tier, not a prefetch pool.
    const size_t slot_bytes = e.expert_slice_bytes(gex) + e.expert_slice_bytes(uex) +
                             e.expert_slice_bytes(dex);
    size_t budget_bytes = 128ULL * 1024ULL * 1024ULL;  // 128 MiB default MTP tier
    if (const char * mb = std::getenv("SI_MTP_EXPERT_BUDGET_MB")) {
        const long long v = std::atoll(mb);
        if (v > 0) budget_bytes = static_cast<size_t>(v) * 1024ULL * 1024ULL;
    }
    static const bool dev_fast_requested = [] {
        const char * e = std::getenv("SI_MTP_GPU_DEV");
        return !(e && e[0] == '0');
    }();
    int slots = topk;
    if (dev_fast_requested && !std::getenv("SI_MTP_EXPERT_SLOTS") &&
        !std::getenv("SI_MTP_EXPERT_BUDGET_MB")) {
        slots = e.cfg.n_experts;  // fully resident private draft expert tier
    } else if (slot_bytes > 0) {
        const int budget_slots = static_cast<int>(budget_bytes / slot_bytes);
        slots = std::min(e.cfg.n_experts, std::max(topk, budget_slots));
    } else {
        slots = std::min(e.cfg.n_experts, std::max(topk, topk * 2));
    }
    if (const char * env = std::getenv("SI_MTP_EXPERT_SLOTS")) {
        const int v = std::atoi(env);
        if (v >= topk) slots = std::min(e.cfg.n_experts, v);
    }
    ec_cfg.slots_per_layer = slots;
    if (dev_fast_requested) {
        ec_cfg.async_demand_loads = true;
        ec_cfg.pin_host_sources = false;  // full preload: pageable DMA avoids 200ms hostRegister
    }
    ec_cfg.assignment_capacity_tokens = std::max(64, max_pos);
    // Use the planned MTP expert FixedSlot pools when the runtime has them and
    // the slot count matches the plan.  Explicit SI_MTP_EXPERT_* overrides
    // keep the legacy compatibility-arena fallback path.
    const int plan_slots = plan_pool_slots(vram_pool::expertGate(mtp_il));
    const bool vram_experts = rt->initialized() && plan_slots > 0 &&
                              slots == plan_slots;
    ec = std::make_unique<ExpertCache>(ec_cfg, be, vram_experts ? vm : nullptr);

    ExpertHostSource src;
    src.gate = gex.data;
    src.up = uex.data;
    src.down = dex.data;
    src.gate_stride = e.expert_slice_bytes(gex);
    src.up_stride = e.expert_slice_bytes(uex);
    src.down_stride = e.expert_slice_bytes(dex);
    src.gate_type = static_cast<int>(gex.type);
    src.up_type = static_cast<int>(uex.type);
    src.down_type = static_cast<int>(dex.type);
    ec->setHostSource(mtp_il, src);
    if (dev_fast_requested && slots == e.cfg.n_experts) {
        std::vector<uint16_t> all_experts(static_cast<size_t>(e.cfg.n_experts));
        std::iota(all_experts.begin(), all_experts.end(), uint16_t(0));
        ec->planLayer(mtp_il, all_experts, nullptr);
        if (!gpu_compute_sync(g))
            return fail("MTP private expert preload compute sync failed");
        ec->endStep();
        const uint64_t map_ev = ec->flushSlotMapIfUnchanged(mtp_il);
        if (map_ev && !gpu_event_wait_compute(g, map_ev))
            return fail("MTP private expert slot_map wait failed");
        if (!gpu_compute_sync(g) || !ec->slotMapDevice(mtp_il))
            return fail("MTP private expert preload map flush failed");
        {
            std::vector<int32_t> dids((size_t)topk);
            std::iota(dids.begin(), dids.end(), int32_t(0));
            std::vector<float> dws((size_t)topk, 0.0f);
            if (!ec->setAssignmentsHost(mtp_il, 1, dids.data(), dws.data()))
                return fail("MTP private expert assignment init failed");
            const uint64_t aev = ec->assignmentEvent(mtp_il);
            if (aev && !gpu_event_wait_compute(g, aev))
                return fail("MTP private expert assignment init wait failed");
            if (!gpu_compute_sync(g))
                return fail("MTP private expert assignment init sync failed");
        }
    }

    // ---- Private MoE activation scratch ----
    const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
    moe_x = gpu_alloc_named(g, vram_pool::mtpScratch(), h_bytes);
    moe_out = gpu_alloc_named(g, vram_pool::mtpScratch(), h_bytes);
    if (!moe_x || !moe_out) return fail("MTP MoE scratch allocation failed");

    // ---- W2 QSA device scratch (raw cache / cells / attention out) ----
    QsaAttentionDims ad;
    ad.n_heads = nq;
    ad.n_kv_heads = nkv;
    ad.head_dim = hd;
    ad.page_tokens = page_tokens;
    ad.rope_dim = e.cfg.rope_dim;
    ad.rope_base = e.cfg.rope_base;
    ad.rms_eps = e.cfg.rms_eps;
    ad.output_gate = true;
    e.ensure_qsa_device_temps(ad, cap_cells, cap_pools, idim, inh, qd, 0,
                              vram_pool::mtpScratch());

    // ---- Indexer pools: reuse the SessionManager MTP W4 slot when sized ----
    void * sess_pools = rt->sessions()->mtpIndexerPoolsDev(sid, 0);
    const int pool_cap = layout.mtp.indexer_pool_capacity;
    if (idim > 0 && sess_pools && pool_cap >= cap_pools) {
        pools_dev = sess_pools;
        pools_from_session = true;
    } else if (idim > 0) {
        const size_t bytes = static_cast<size_t>(cap_pools) * idim * sizeof(float);
        pools_scratch = gpu_alloc_named(g, vram_pool::mtpScratch(), bytes);
        if (!pools_scratch) return fail("MTP indexer pools scratch allocation failed");
        pools_dev = pools_scratch;
        pools_from_session = false;
    }

    if (dev_fast_requested && slots == e.cfg.n_experts) {
        std::string derr;
        if (!init_device_chain(&derr))
            std::fprintf(stderr,
                         "[mtp-gpu] device chain disabled (%s); using host-driven GPU draft\n",
                         derr.c_str());
    }

    // ---- A/B alignment dump ----
    if (const char * d = std::getenv("SI_MTP_GPU_DUMP_DIR")) {
        if (*d) {
            dump_dir = d;
            std::error_code ec;
            std::filesystem::create_directories(dump_dir, ec);
            jsonl.open(dump_dir + "/ab_steps.jsonl", std::ios::trunc);
            dump_raw = std::getenv("SI_MTP_GPU_DUMP_RAW") != nullptr;
            if (!jsonl) std::fprintf(stderr, "[mtp-gpu] cannot open %s/ab_steps.jsonl\n",
                                     dump_dir.c_str());
        }
    }

    std::fprintf(stderr,
                 "[mtp-gpu] ready layer=%d pos_cap=%d pages=%d cap_cells=%d cap_pools=%d "
                 "kv=%dx%d idim=%d inh=%d experts=%d topk=%d slots=%d slot_bytes=%zu "
                 "pools=%s\n",
                 mtp_il, max_pos, page_tokens, cap_cells, cap_pools, nkv, hd, idim, inh,
                 e.cfg.n_experts, topk, slots, slot_bytes,
                 pools_from_session ? "session" : (pools_dev ? "scratch" : "none"));
    return true;
}

void MtpGpuState::release() {
    // W8-03: drain the compute and copy streams before freeing any device
    // buffer.  A normal step ends with a blocking D2H / compute sync, but an
    // exception mid-step (grouped-kernel launch failure, kernel err, copy
    // failure) can leave work in flight; gpu_free() is an immediate lease
    // release without a fence, so teardown synchronizes explicitly.  This is a
    // blocking teardown path and is never on the per-token hot path.
    if (g) {
        gpu_compute_sync(g);
        gpu_copy_sync(g);
    }
    if (be) {
        be->computeSync();
        be->copySync();
    }
    auto live_events = [this]() -> uint64_t {
        if (!g) return 0;
        GpuBackendStats gs{};
        return gpu_stats(g, &gs) ? gs.events_live : 0;
    };
    const uint64_t events_before = live_events();
    release_device_chain();

    // W4 modules free their large slot/pool buffers through the direct backend.
    // Their destructors run while `be` is still alive (copySync + eventRelease).
    ec.reset();
    pm.reset();
    if (g && qd.ready) {
        void * qs[] = {qd.q, qd.k, qd.v, qd.idx_k, qd.idx_q, qd.attn_out, qd.raw_cache,
                       qd.scores, qd.sel_pools, qd.pools_count, qd.cells, qd.cells_count,
                       qd.stats, qd.err, qd.part_scratch};
        for (void * p : qs)
            if (p) gpu_free(g, p, 0);
        qd = Qwen4Engine::Impl::QsaDeviceState{};
    }
    if (g) {
        if (moe_x) gpu_free(g, moe_x, 0);
        if (moe_out) gpu_free(g, moe_out, 0);
        if (pools_scratch) gpu_free(g, pools_scratch, 0);
    }
    moe_x = moe_out = pools_scratch = pools_dev = nullptr;
    pools_from_session = false;
    be.reset();

    if (g) {
        std::fprintf(stderr,
                     "[mtp-gpu] release global_events_live=%llu before=%llu "
                     "steps=%llu shadow=%llu committed=%llu session_invalidations=%llu\n",
                     (unsigned long long)live_events(),
                     (unsigned long long)events_before,
                     (unsigned long long)steps, (unsigned long long)shadow_steps,
                     (unsigned long long)committed_steps,
                     (unsigned long long)session_invalidations);
    }
}

// ---------------------------------------------------------------------------
// One MTP draft step.  Structure mirrors Impl::mtp_run CPU reference.
// ---------------------------------------------------------------------------
const std::vector<float> & MtpGpuState::run(int token_id, const std::vector<float> & h_in,
                                            bool shadow) {
    const int H = hidden;
    const int HC = e.hc_dim;

    // W8-02: never touch cached session/pool pointers across a reset/switch.
    if (fault_mode == 2 && fault_seen == 0) {
        ++fault_seen;
        session_valid = false;
        ++session_invalidations;
        session_dead_reason = "injected SI_MTP_GPU_FAULT=session";
    }
    if (!ensure_session())
        throw std::runtime_error("mtp-gpu session invalidated: " + session_dead_reason);

    // W8-07 test hook: fail after fault_after completed run() calls so the
    // auto-mode primary_inputs CPU replay path is exercised end to end.
    if (fault_mode == 3) {
        ++fault_seen;
        if (fault_seen > fault_after)
            throw std::runtime_error(
                "injected SI_MTP_GPU_FAULT=step after " +
                std::to_string(fault_after) + " step(s)");
    }

    // h_in may alias Impl::mtp_h (draft chain), which is overwritten on commit
    // below; snapshot the exact input for the CPU-fallback replay log.
    std::vector<float> input_copy = h_in;

    std::vector<float> emb((size_t)H);
    dequantize_row(e.tok_embd->row_ptr((uint64_t)token_id), e.tok_embd->type, (size_t)H,
                   emb.data());
    std::vector<float> e_norm((size_t)H);
    rmsnorm(emb.data(), e.mtp.enorm, H, e.cfg.rms_eps, e_norm.data());

    std::vector<float> h_norm((size_t)HC);
    rmsnorm(h_in.data(), e.mtp.hnorm, HC, e.cfg.rms_eps, h_norm.data());

    std::vector<float> res_hc((size_t)HC);
    std::vector<float> eh((size_t)(2 * H));
    std::vector<float> proj((size_t)H);
    for (int c = 0; c < e.cfg.hc; ++c) {
        std::memcpy(eh.data(), e_norm.data(), (size_t)H * sizeof(float));
        std::memcpy(eh.data() + H, h_norm.data() + (size_t)c * H,
                    (size_t)H * sizeof(float));
        const Tensor & wp = *e.mtp.eh_proj;
        if (!chain->matvec(e.device_tensor(wp), wp.type, wp.rows(), wp.ne0(), eh.data(),
                           proj.data()))
            throw std::runtime_error("mtp eh_proj W1 matvec failed");
        std::memcpy(res_hc.data() + (size_t)c * H, proj.data(), (size_t)H * sizeof(float));
    }

    std::vector<float> inject;
    e.hc_mix(res_hc, e.mtp.layer.hc_attn, inject, "mtp_attn", mtp_il);
    e.cur_ = e.mixed_;
    std::vector<float> block = qsa_gpu();
    e.hc_combine(res_hc, block, inject);

    e.hc_mix(res_hc, e.mtp.layer.hc_ffn, inject, "mtp_ffn", mtp_il);
    e.cur_ = e.mixed_;
    // Merge with W7-01/P2 device-resident MoE chain: the trunk router/shared
    // helpers now read activations and routed output from device pointers
    // instead of staging host vectors internally.  Bridge through the
    // adapter-private moe_x/moe_out scratch (the same buffers moe_gpu uses).
    if (!gpu_h2d_sync(g, moe_x, e.cur_.data(),
                      static_cast<size_t>(hidden) * sizeof(float)))
        throw std::runtime_error("mtp W3 router activation H2D failed");
    Qwen4Engine::Impl::W3Route route =
        e.moe_route_w3(e.mtp.layer, static_cast<const float *>(moe_x));
    // moe_gpu() runs the private routed experts and leaves their grouped result
    // resident in moe_out (it also D2H-copies a host vector as its return).
    std::vector<float> routed = moe_gpu(route);
    (void)routed;
    // The shared-expert helper accumulates into moe_out (routed result) and
    // performs the single D2H boundary, mirroring Impl::moe_forward trunk flow.
    block = e.run_w3_shared_expert(
        e.mtp.layer, static_cast<float *>(moe_out),
        static_cast<const float *>(moe_x));
    e.hc_combine(res_hc, block, inject);

    h_next = res_hc;
    ++dev_pos;

    e.hc_mix(res_hc, e.mtp.head, inject, "mtp_head", mtp_il);
    logits.assign((size_t)e.output_weight->rows(), 0.0f);
    const Tensor & ow = *e.output_weight;
    if (!chain->matvec(e.device_tensor(ow), ow.type, ow.rows(), ow.ne0(), e.mixed_.data(),
                       logits.data()))
        throw std::runtime_error("mtp lm_head W1 matvec failed");

    if (!shadow) {
        e.mtp_logits = logits;
        e.mtp_h = h_next;
        e.mtp_pos = dev_pos;
        primary_inputs.emplace_back(token_id, std::move(input_copy));
        ++committed_steps;
    } else {
        ++shadow_steps;
    }
    ++steps;
    return shadow ? logits : e.mtp_logits;
}

// ---------------------------------------------------------------------------
// Position / cache alignment (mirrors the host mtp_seed_to truncate branch).
// ---------------------------------------------------------------------------
void MtpGpuState::truncate_to(int target_len) {
    if (target_len < 0) target_len = 0;
    // If the session binding was invalidated the adapter is about to be torn
    // down by the dispatcher's CPU-replay fallback; never touch a stale PM.
    if (pm && sid >= 0 && session_valid) {
        pm->truncate(sid, target_len);
        pm->waitCopies();
    }
    // The indexer raw cache is position-addressed and overwritten on replay;
    // the retained prefix [0,target_len) stays valid.
    dev_pos = target_len;
    if ((int)primary_inputs.size() > target_len)
        primary_inputs.resize((size_t)target_len);
}

void MtpGpuState::reconcile(int host_pos) {
    // Called outside the dispatcher try/catch from mtp_seed_to: validate here
    // and leave the (safe) state untouched on invalidation; the next mtp_run()
    // throws into the CPU-replay fallback.
    if (!ensure_session()) return;
    if (dev_pos != host_pos) truncate_to(host_pos);
}

// W8-02: re-resolve the session identity and the borrowed MTP pool pointer on
// every step.  resetSession() keeps the pointer (zeroed), destroySession() /
// runtime re-init frees/replaces it; the signature catches the latter.
bool MtpGpuState::ensure_session() {
    if (!session_valid) return false;  // latched; dispatcher discards adapter
    SessionManager * sm = rt ? rt->sessions() : nullptr;
    const int cur_sid = rt ? rt->sessionId() : -1;
    if (!sm || cur_sid < 0) {
        session_valid = false;
        ++session_invalidations;
        session_dead_reason = "SessionManager/session gone (runtime shutdown/re-init)";
        return false;
    }
    if (sm != sessions_ptr || cur_sid != sid) {
        session_valid = false;
        ++session_invalidations;
        session_dead_reason =
            "session identity changed sm " +
            std::to_string(reinterpret_cast<uintptr_t>(sessions_ptr)) + "->" +
            std::to_string(reinterpret_cast<uintptr_t>(sm)) + " sid " +
            std::to_string(sid) + "->" + std::to_string(cur_sid);
        return false;
    }
    if (pools_from_session) {
        void * p = sm->mtpIndexerPoolsDev(cur_sid, 0);
        if (!p) {
            session_valid = false;
            ++session_invalidations;
            session_dead_reason = "borrowed MTP indexer pools vanished (session destroyed)";
            return false;
        }
        if (p != pools_dev) {
            // Same manager/sid but the pool was reallocated (destroy+create).
            // Re-bind only when the layout capacity still covers this adapter.
            if (pool_capacity >= cap_pools) {
                pools_dev = p;
                ++session_rebinds;
                std::fprintf(stderr, "[mtp-gpu] rebound session indexer pools to %p\n", p);
            } else {
                session_valid = false;
                ++session_invalidations;
                session_dead_reason = "reallocated MTP pools capacity smaller than geometry";
                return false;
            }
        }
    }
    return true;
}

// W8-04: private EC/PM telemetry + counters, emitted under "mtp_gpu" in the
// --mtp-stats-out JSON.  The runtime "expert_cache"/"page_cache" sections only
// aggregate the trunk caches, so without this block MTP private activity was
// visible only via global gpu_chain counters.
std::string MtpGpuState::statsJson() const {
    std::ostringstream o;
    o << "{\"enabled\":true";
    o << ",\"steps\":" << steps;
    o << ",\"shadow_forwards\":" << shadow_steps;
    o << ",\"committed_forwards\":" << committed_steps;
    o << ",\"mtp_layer\":" << mtp_il;
    o << ",\"sid\":" << sid;
    o << ",\"session_valid\":" << (session_valid ? "true" : "false");
    o << ",\"session_rebinds\":" << session_rebinds;
    o << ",\"session_invalidations\":" << session_invalidations;
    o << ",\"pools_source\":\""
      << (pools_from_session ? "session" : (pools_dev ? "scratch" : "none")) << "\"";
    o << ",\"pools_capacity\":" << pool_capacity;
    o << ",\"pools_dev\":\"0x" << std::hex
      << reinterpret_cast<uintptr_t>(pools_dev) << std::dec << "\"";
    if (!session_dead_reason.empty())
        o << ",\"session_dead_reason\":\"" << session_dead_reason << "\"";

    GpuBackendStats gs{};
    if (g && gpu_stats(g, &gs)) o << ",\"gpu_events_live\":" << gs.events_live;

    if (ec) {
        const ExpertCache::GlobalStats es = ec->globalStats();
        o << ",\"ec\":{\"slots\":" << ec->config().slots_per_layer
          << ",\"slot_bytes\":" << ec->slotBytesTotal()
          << ",\"demand_hits\":" << es.demand_hits
          << ",\"demand_loads\":" << es.demand_loads
          << ",\"prefetch_hits\":" << es.prefetch_hits
          << ",\"prefetch_loads\":" << es.prefetch_loads
          << ",\"prediction_hits\":" << es.prediction_hits
          << ",\"evictions\":" << es.evictions
          << ",\"evicted_next\":" << es.evicted_next
          << ",\"skipped\":" << es.skipped
          << ",\"prefetch_dropped\":" << es.prefetch_dropped
          << ",\"h2d_bytes\":" << es.h2d_bytes
          << ",\"slot_map_uploads\":" << es.slot_map_uploads
          << ",\"assignment_uploads\":" << es.assignment_uploads
          << ",\"device_bytes\":" << es.device_bytes;
        if (ec->hasLayer(mtp_il)) {
            const ExpertLayerStats ls = ec->layerStats(mtp_il);
            o << ",\"layer\":{\"demand_hits\":" << ls.demand_hits
              << ",\"demand_loads\":" << ls.demand_loads
              << ",\"h2d_bytes\":" << ls.h2d_bytes
              << ",\"slot_map_uploads\":" << ls.slot_map_uploads
              << ",\"assignment_uploads\":" << ls.assignment_uploads
              << ",\"resident\":" << ls.resident
              << ",\"slots_free\":" << ls.slots_free
              << ",\"slots_ready\":" << ls.slots_ready
              << ",\"slots_in_use\":" << ls.slots_in_use << "}";
        }
        o << "}";
    } else {
        o << ",\"ec\":null";
    }

    if (pm) {
        const PageManager::Stats ps = pm->stats();
        o << ",\"pm\":{\"cow_pages\":" << ps.cow_pages
          << ",\"tentative_begins\":" << ps.tentative_begins
          << ",\"tentative_rollbacks\":" << ps.tentative_rollbacks
          << ",\"h2d_bytes\":" << ps.h2d_bytes
          << ",\"d2h_bytes\":" << ps.d2h_bytes
          << ",\"truncations\":" << ps.truncations
          << ",\"block_table_uploads\":" << ps.block_table_uploads
          << ",\"active_pages\":" << ps.active_pages << "}";
    } else {
        o << ",\"pm\":null";
    }
    o << "}";
    return o.str();
}

// ---------------------------------------------------------------------------
// A/B numeric alignment against the CPU reference logits.
// ---------------------------------------------------------------------------
void MtpGpuState::compare_cpu(const std::vector<float> & cpu) {
    const size_t n = std::min(cpu.size(), logits.size());
    if (n == 0 || cpu.size() != logits.size()) {
        std::fprintf(stderr, "[mtp-gpu-ab] step=%llu size mismatch cpu=%zu gpu=%zu\n",
                     (unsigned long long)ab_step, cpu.size(), logits.size());
        return;
    }
    double dot = 0.0, nc = 0.0, ng = 0.0, max_abs = 0.0, sum_abs = 0.0, max_cpu = 0.0;
    int ac = 0, ag = 0;
    float best_c = -std::numeric_limits<float>::infinity();
    float best_g = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const double c = cpu[i], gv = logits[i];
        dot += c * gv;
        nc += c * c;
        ng += gv * gv;
        const double ad = std::fabs(c - gv);
        max_abs = std::max(max_abs, ad);
        sum_abs += ad;
        max_cpu = std::max(max_cpu, std::fabs(c));
        if (c > best_c) { best_c = c; ac = (int)i; }
        if (gv > best_g) { best_g = gv; ag = (int)i; }
    }
    const double cos = (nc > 0 && ng > 0) ? dot / (std::sqrt(nc) * std::sqrt(ng)) : 0.0;
    const double max_rel = max_cpu > 1e-6 ? max_abs / max_cpu : max_abs;
    const bool match = (ac == ag);
    if (!match) ++argmax_mismatch;
    ++ab_n;
    worst_cos = std::min(worst_cos, cos);
    worst_max_abs = std::max(worst_max_abs, max_abs);

    std::fprintf(stderr,
                 "[mtp-gpu-ab] step=%llu pos=%d n=%zu max_abs=%.4f max_rel=%.5f "
                 "mean_abs=%.5f cos=%.7f argmax cpu=%d gpu=%d %s\n",
                 (unsigned long long)ab_step, dev_pos - 1, n, max_abs, max_rel,
                 sum_abs / (double)n, cos, ac, ag, match ? "MATCH" : "DIFF");

    if (jsonl) {
        jsonl << "{\"step\":" << ab_step << ",\"pos\":" << (dev_pos - 1)
              << ",\"vocab\":" << n << ",\"max_abs\":" << max_abs
              << ",\"mean_abs\":" << (sum_abs / (double)n)
              << ",\"max_rel\":" << max_rel << ",\"cos\":" << cos
              << ",\"argmax_cpu\":" << ac << ",\"argmax_gpu\":" << ag
              << ",\"argmax_match\":" << (match ? "true" : "false") << "}\n";
        jsonl.flush();
    }
    if (dump_raw && !dump_dir.empty()) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/step_%04llu_cpu.f32", dump_dir.c_str(),
                       (unsigned long long)ab_step);
        if (FILE * f = std::fopen(path, "wb")) {
            std::fwrite(cpu.data(), sizeof(float), n, f);
            std::fclose(f);
        }
        std::snprintf(path, sizeof(path), "%s/step_%04llu_gpu.f32", dump_dir.c_str(),
                       (unsigned long long)ab_step);
        if (FILE * f = std::fopen(path, "wb")) {
            std::fwrite(logits.data(), sizeof(float), n, f);
            std::fclose(f);
        }
    }
    ++ab_step;
}

void MtpGpuState::write_summary() {
    if (!dump_dir.empty()) {
        std::string p = dump_dir + "/ab_summary.json";
        if (FILE * f = std::fopen(p.c_str(), "w")) {
            std::fprintf(f,
                          "{\"steps\":%llu,\"worst_cos\":%.8f,\"worst_max_abs\":%.6f,"
                          "\"argmax_mismatch\":%llu}\n",
                          (unsigned long long)ab_n, worst_cos, worst_max_abs,
                          (unsigned long long)argmax_mismatch);
            std::fclose(f);
        }
    }
    std::fprintf(stderr,
                 "[mtp-gpu-ab] summary steps=%llu worst_cos=%.8f worst_max_abs=%.6f "
                 "argmax_mismatch=%llu\n",
                 (unsigned long long)ab_n, worst_cos, worst_max_abs,
                 (unsigned long long)argmax_mismatch);
}

}  // namespace si
