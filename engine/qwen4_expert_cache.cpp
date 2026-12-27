#include "qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    // ---- Dynamic expert slot cache wiring (policy = ExpertSlotManager) ----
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
        uint64_t budget_mib = 8192;
        if (const char * b = std::getenv("SI_GPU_EXPERT_CACHE_MB")) {
            uint64_t v = std::strtoull(b, nullptr, 10);
            if (v > 0) budget_mib = v;
        }
        if (const char * s = std::getenv("SI_GPU_EXPERT_SLOTS_PER_LAYER")) {
            int v = std::atoi(s);
            if (v > 0) per_layer = v;
        }
        if (per_layer <= 0) {
            // MI50 16GB default: size the pool from the real per-expert bytes,
            // keeping ~8 GiB for experts (non-expert weights occupy ~2.2 GiB).
            uint64_t slot_bytes = 2ULL * 1024 * 1024;
            if (layers.size() > 0 && layers[0].moe.gate_exps && layers[0].moe.up_exps &&
                layers[0].moe.down_exps) {
                slot_bytes = expert_slice_bytes(*layers[0].moe.gate_exps) +
                             expert_slice_bytes(*layers[0].moe.up_exps) +
                             expert_slice_bytes(*layers[0].moe.down_exps);
            }
            const uint64_t budget_bytes = budget_mib * 1024ULL * 1024ULL;
            per_layer = int(budget_bytes / (uint64_t(kQwen4MainLayers) * slot_bytes));
            per_layer = std::max(8, std::min(per_layer, kQwen4DefaultSlotsPerLayer));
        }
        slots_per_layer_cfg = per_layer;
        expert_mgr = std::make_unique<ExpertSlotManager>(
            per_layer, kQwen4MainLayers, kQwen4NumLayers, kQwen4NumExperts, budget_mib);
        slot_dev.assign((size_t)kQwen4MainLayers,
                        std::vector<SlotDev>((size_t)per_layer));
        int prefetch_k = 16;
        if (const char * k = std::getenv("SI_EXPERT_PREFETCH_K")) {
            int v = std::atoi(k);
            if (v > 0) prefetch_k = v;
        }
        predictor = std::make_unique<RecencyPredictor>(prefetch_k);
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

    void Qwen4Engine::Impl::configure_w4_chain() {
        if (!runtime_ || !chain) return;
        if (auto * predictor = runtime_->predictor()) {
            predictor->setProbabilityPredictor(
                std::make_unique<TopKArgmaxPredictor>(cfg.n_experts_used));
            predictor->start();
        }
        auto * experts = runtime_->experts();
        if (!experts) return;

        for (int il = 0; il < cfg.n_layer && il < (int)layers.size(); ++il) {
            const auto & M = layers[(size_t)il].moe;
            if (!M.gate_exps || !M.up_exps || !M.down_exps) continue;
            if (!experts->hasLayer(il)) continue;
            if (M.gate_exps->type != M.up_exps->type) {
                throw std::runtime_error(
                    "W4 ExpertCache requires identical gate/up GGUF types at layer " +
                    std::to_string(il) + "; down may use a separate quant type");
            }
            ExpertHostSource src;
            src.gate = M.gate_exps->data;
            src.up = M.up_exps->data;
            src.down = M.down_exps->data;
            src.gate_stride = expert_slice_bytes(*M.gate_exps);
            src.up_stride = expert_slice_bytes(*M.up_exps);
            src.down_stride = expert_slice_bytes(*M.down_exps);
            src.gate_type = static_cast<int>(M.gate_exps->type);
            src.up_type = static_cast<int>(M.up_exps->type);
            src.down_type = static_cast<int>(M.down_exps->type);
            experts->setHostSource(il, src);
        }
        w4_sources_configured = true;
        if (verbose) {
            const auto gs = experts->globalStats();
            std::fprintf(stderr,
                         "[w5-chain] W4 host tier configured for %zu layers; slots=%d/layer\n",
                         experts->layerIds().size(), experts->config().slots_per_layer);
            (void)gs;
        }
    }

    const Tensor * Qwen4Engine::Impl::expert_tensor(int il, int j) const {
        const auto & M = layers[(size_t)il].moe;
        if (j == 0) return M.gate_exps;
        if (j == 1) return M.up_exps;
        return M.down_exps;
    }

    size_t Qwen4Engine::Impl::expert_slice_bytes(const Tensor & t) const {
        return (size_t)t.dims[1] * t.row_bytes();
    }

    const uint8_t * Qwen4Engine::Impl::expert_slice_host(const Tensor & t, int e) const {
        return t.data + (uint64_t)e * ((uint64_t)t.dims[1] * t.row_bytes());
    }

    void Qwen4Engine::Impl::ensure_slot_device(int il, int si) {
        SlotDev & sd = slot_dev[(size_t)il][(size_t)si];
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
            SlotDev & sd = slot_dev[(size_t)il][(size_t)op.slot];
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
        SlotDev & sd = slot_dev[(size_t)il][(size_t)si];
        if (!sd.p[j]) return false;
        if (!gpu_gemv(gpu, sd.p[j], (int)t.type, rows, cols, x, y)) return false;
        ++gpu_calls;
        ++gpu_calls_total;
        return true;
    }

void Qwen4Engine::Impl::set_external_prediction(const ExpertPredictionMap & prediction) {
        external_prediction_ = prediction;
        external_active_ = true;
    }

} // namespace si
