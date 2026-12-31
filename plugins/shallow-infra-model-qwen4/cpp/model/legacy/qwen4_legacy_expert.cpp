// Retained pre-W5 ExpertSlotManager compatibility path.
//
// The production W5 path uses EngineRuntime::ExpertCache in
// qwen4_expert_cache.cpp.  This TU is intentionally the only qwen4 module that
// includes gpu_legacy_compat.hpp and calls the old host-staging copy/GEMV shims.
#include "core/qwen4_impl.hpp"
#include "gpu/gpu_legacy_compat.hpp"

namespace si {

void Qwen4Engine::Impl::init_expert_cache() {
    if (runtime_) {
        // The EngineRuntime-owned W4 ExpertCache is the production path.
        // Do not create the retained qwen4.cpp slot manager/arena.
        expert_cache_enabled = false;
        expert_gpu_ok = false;
        return;
    }
    const char * dis = std::getenv("SI_GPU_EXPERT_CACHE");
    if (dis && std::string(dis) == "0") {
        expert_cache_enabled = false;
        return;
    }
    const char * old_layers = std::getenv("SI_GPU_EXPERT_LAYERS");
    if (old_layers && *old_layers) {
        std::fprintf(stderr,
            "[engine] note: SI_GPU_EXPERT_LAYERS static preload was replaced by the "
            "prediction-driven dynamic slot cache (SI_GPU_EXPERT_SLOTS_PER_LAYER / "
            "SI_GPU_EXPERT_CACHE_MB); ignoring '%s'.\n", old_layers);
    }
    int per_layer = 0;
    // Legacy host-tier budget policy (MiB); the production W5 path sizes the
    // pool from the EngineRuntime VRAM plan instead.
    constexpr uint64_t kLegacyDefaultBudgetMib = 8192;
    uint64_t budget_mib = kLegacyDefaultBudgetMib;
    if (const char * b = std::getenv("SI_GPU_EXPERT_CACHE_MB")) {
        uint64_t v = std::strtoull(b, nullptr, 10);
        if (v > 0) budget_mib = v;
    }
    if (const char * s = std::getenv("SI_GPU_EXPERT_SLOTS_PER_LAYER")) {
        int v = std::atoi(s);
        if (v > 0) per_layer = v;
    }
    // MTP draft block index (static resident, outside the dynamic layers).
    int mtp_layer = cfg.n_layer;
    if (const ModelSpec * mspec = model_spec();
        mspec && mspec->mtp.enabled && mspec->mtp.n_blocks > 0)
        mtp_layer = mspec->mtp.first_block;
    const int num_layers = std::max(cfg.n_layer + 1, mtp_layer + 1);
    if (per_layer <= 0) {
        // Size the pool from the real per-expert bytes, keeping ~8 GiB for
        // experts (non-expert weights occupy ~2.2 GiB on the MI50).
        uint64_t slot_bytes = 2ULL * 1024 * 1024;
        if (layers.size() > 0 && layers[0].moe.gate_exps && layers[0].moe.up_exps &&
            layers[0].moe.down_exps) {
            slot_bytes = expert_slice_bytes(*layers[0].moe.gate_exps) +
                         expert_slice_bytes(*layers[0].moe.up_exps) +
                         expert_slice_bytes(*layers[0].moe.down_exps);
        }
        const uint64_t budget_bytes = budget_mib * 1024ULL * 1024ULL;
        per_layer = int(budget_bytes /
                        (uint64_t(cfg.n_layer) * slot_bytes));
        // The resident map can never hold more distinct experts than exist.
        const int min_slots = std::max(1, cfg.n_experts_used);
        per_layer = std::max(min_slots, std::min(per_layer, cfg.n_experts));
    }
    slots_per_layer_cfg = per_layer;
    expert_mgr = std::make_unique<ExpertSlotManager>(
        per_layer, cfg.n_layer, num_layers, cfg.n_experts, budget_mib, mtp_layer);
    slot_dev.assign(static_cast<size_t>(cfg.n_layer),
                    std::vector<SlotDev>(static_cast<size_t>(per_layer)));
    int prefetch_k = std::min(cfg.n_experts,
                              std::max(1, cfg.n_experts_used * 2));
    if (const char * k = std::getenv("SI_EXPERT_PREFETCH_K")) {
        int v = std::atoi(k);
        if (v > 0) prefetch_k = v;
    }
    predictor = std::make_unique<RecencyPredictor>(prefetch_k, cfg.n_experts);
    if (const char * p = std::getenv("SI_EXPERT_PREDICTOR")) {
        if (std::string(p) == "none") predictor->pred_k = 0; // no forecast: demand + LRU fallback
    }
    if (const char * a = std::getenv("SI_GPU_ASYNC_PREFETCH")) {
        async_prefetch = (std::string(a) != "0");
    }
    if (const char * pf = std::getenv("SI_EXPERT_PREDICT_FILE")) {
        file_prediction_ = parse_prediction_file(pf);
        if (verbose)
            std::fprintf(stderr, "[engine] loaded static expert prediction file: %zu layers\n",
                         file_prediction_.size());
    }
    expert_cache_enabled = true;
    expert_gpu_ok = true;
}

void Qwen4Engine::Impl::ensure_slot_device(int il, int si) {
    SlotDev & sd = slot_dev[static_cast<size_t>(il)][static_cast<size_t>(si)];
    for (int j = 0; j < 3; ++j) {
        if (sd.p[j]) continue;
        const Tensor * t = expert_tensor(il, j);
        const size_t nbytes = expert_slice_bytes(*t);
        void * dev = gpu_alloc(gpu, nbytes);
        if (!dev) throw std::runtime_error("expert slot hipMalloc failed");
        sd.p[j] = dev;
        sd.b[j] = nbytes;
        gpu_owned.emplace_back(dev, nbytes);
    }
}

// Execute the copy ops emitted by plan_layer; map policy events to HIP.
void Qwen4Engine::Impl::execute_expert_ops(int il, const std::vector<ExpertCopyOp> & ops) {
    for (const ExpertCopyOp & op : ops) {
        ensure_slot_device(il, op.slot);
        SlotDev & sd = slot_dev[static_cast<size_t>(il)][static_cast<size_t>(op.slot)];
        std::vector<uint64_t> gevs;
        bool ok = true;
        for (int j = 0; j < 3; ++j) {
            const Tensor * t = expert_tensor(il, j);
            const uint8_t * host = expert_slice_host(*t, op.expert_id);
            uint64_t gev = gpu_copy_async(gpu, sd.p[j], host, sd.b[j]);
            if (!gev) { ok = false; break; }
            gevs.push_back(gev);
        }
        if (!ok) {
            for (uint64_t g : gevs) gpu_copy_release(gpu, g);
            throw std::runtime_error("expert H2D copy failed");
        }
        if (op.reason == CopyReason::Demand || !async_prefetch) {
            for (uint64_t g : gevs) {
                if (!gpu_copy_wait(gpu, g)) throw std::runtime_error("expert copy wait failed");
                gpu_copy_release(gpu, g);
            }
            if (op.reason == CopyReason::Prefetch && !async_prefetch) {
                // Synchronous fallback: the copy is already complete.
                expert_mgr->complete_upload(op.event_id);
            }
        } else {
            copy_events[op.event_id] = std::move(gevs);
        }
    }
}

void Qwen4Engine::Impl::wait_demand_events(const std::vector<uint64_t> & policy_events) {
    for (uint64_t pe : policy_events) {
        auto it = copy_events.find(pe);
        if (it == copy_events.end()) continue;
        for (uint64_t g : it->second) {
            if (!gpu_copy_wait(gpu, g)) throw std::runtime_error("demand prefetch wait failed");
            gpu_copy_release(gpu, g);
        }
        copy_events.erase(it);
    }
}

// Poll copy-stream prefetch events and promote Loading -> Ready.
void Qwen4Engine::Impl::poll_prefetch_events() {
    for (auto it = copy_events.begin(); it != copy_events.end();) {
        bool ready = true;
        for (uint64_t g : it->second)
            if (!gpu_copy_ready(gpu, g)) { ready = false; break; }
        if (!ready) { ++it; continue; }
        const uint64_t pe = it->first;
        for (uint64_t g : it->second) gpu_copy_release(gpu, g);
        it = copy_events.erase(it);
        try {
            expert_mgr->complete_upload(pe);
        } catch (const std::exception &) {
            // Already consumed by a demand wait; safe to ignore.
        }
    }
}

void Qwen4Engine::Impl::begin_token_experts() {
    if (!expert_cache_enabled || !expert_gpu_ok) return;
    // External sidecar prediction is one-shot for this step; the static
    // file stand-in is re-applied each step. Otherwise the online
    // per-layer recency forecast supplies t+1 inside plan_layer.
    if (!file_prediction_.empty()) {
        external_prediction_ = file_prediction_;
        external_active_ = true;
        predictor_source_ = "external_file";
    } else if (external_active_) {
        predictor_source_ = "external";
    } else {
        predictor_source_ = (predictor && predictor->pred_k > 0) ? "recency" : "none";
    }
    expert_mgr->begin_token(external_active_ ? external_prediction_ : ExpertPredictionMap{});
    ++expert_tokens_seen;
}

void Qwen4Engine::Impl::end_token_experts() {
    if (!expert_cache_enabled || !expert_gpu_ok) return;
    try {
        expert_mgr->end_step();
        poll_prefetch_events();
        const ExpertStepReport & lr = expert_mgr->last_report();
        cum_overlap += lr.overlap_current_next_total;
        cum_demand_hits += lr.demand_hits_total;
        cum_demand_loads += lr.demand_loads_total;
        cum_prefetch_hits += lr.prefetch_hits_total;
        cum_prefetch_loads += lr.prefetch_loads_total;
        cum_prefetch_dropped += lr.prefetch_dropped_total;
        cum_evictions += lr.evictions_total;
        cum_evicted_next += lr.evicted_next_predicted_total;
        cum_inflight_waits += lr.demand_inflight_waits_total;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[engine] expert cache end_step error: %s\n", e.what());
    }
    external_active_ = false;
    external_prediction_.clear();
}

// Resolve the per-layer one-token-ahead prediction for this plan call.
const std::vector<uint16_t> * Qwen4Engine::Impl::resolve_next_prediction(
        int il, const std::vector<uint16_t> & current,
        std::vector<uint16_t> & storage) {
    if (external_active_) {
        auto it = external_prediction_.find(il);
        if (it != external_prediction_.end()) storage = it->second;
        return &storage;
    }
    if (predictor && predictor->pred_k > 0) {
        storage = predictor->forecast_next(il, current);
        return &storage;
    }
    return nullptr;
}

// GPU GEMV for one resident expert slot; returns false on any failure.
bool Qwen4Engine::Impl::expert_slot_gemv(int il, int si, int j, const Tensor & t, int rows, int cols,
                                          const float * x, float * y) {
    SlotDev & sd = slot_dev[static_cast<size_t>(il)][static_cast<size_t>(si)];
    if (!sd.p[j]) return false;
    if (!gpu_gemv(gpu, sd.p[j], static_cast<int>(t.type), rows, cols, x, y)) return false;
    ++gpu_calls;
    ++gpu_calls_total;
    return true;
}

} // namespace si
