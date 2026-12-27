#include "qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    Qwen4Engine::Impl::W3Route Qwen4Engine::Impl::moe_route_w3(const LayerW & L) {
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        const size_t x_bytes = static_cast<size_t>(cfg.hidden) * sizeof(float);
        const size_t p_bytes = static_cast<size_t>(n_exp) * sizeof(float);
        const size_t k_bytes = static_cast<size_t>(topk) * sizeof(float);
        void * x = gpu_alloc(gpu, x_bytes);
        void * logits = gpu_alloc(gpu, p_bytes);
        void * probs = gpu_alloc(gpu, p_bytes);
        void * ids = gpu_alloc(gpu, static_cast<size_t>(topk) * sizeof(int32_t));
        void * weights = gpu_alloc(gpu, k_bytes);
        if (!x || !logits || !probs || !ids || !weights)
            throw std::runtime_error("W3 MoE router scratch allocation failed");
        const Tensor & rw = *L.moe.router;
        bool ok = gpu_h2d_sync(gpu, x, cur_.data(), x_bytes);
        if (ok) {
            ok = gpu_moe_router_f32(
                gpu, static_cast<const float *>(x), device_tensor(rw),
                static_cast<int>(rw.type),
                1, cfg.hidden, n_exp,
                static_cast<float *>(logits), static_cast<float *>(probs),
                static_cast<int32_t *>(ids), static_cast<float *>(weights),
                topk, 6.103515625e-5f, true);
        }
        if (ok) ok = gpu_compute_sync(gpu);
        W3Route route;
        route.probs.resize(n_exp);
        route.experts.resize(topk);
        route.weights.resize(topk);
        if (ok) ok = gpu_d2h_sync(gpu, route.probs.data(), probs, p_bytes);
        if (ok) ok = gpu_d2h_sync(gpu, route.experts.data(), ids,
                                   static_cast<size_t>(topk) * sizeof(int32_t));
        if (ok) ok = gpu_d2h_sync(gpu, route.weights.data(), weights, k_bytes);
        gpu_free(gpu, x, x_bytes);
        gpu_free(gpu, logits, p_bytes);
        gpu_free(gpu, probs, p_bytes);
        gpu_free(gpu, ids, static_cast<size_t>(topk) * sizeof(int32_t));
        gpu_free(gpu, weights, k_bytes);
        if (!ok) throw std::runtime_error("W3 MoE router/top-k failed");
        ++chain->counters().w3_vec_ops;
        return route;
    }

    std::vector<float> Qwen4Engine::Impl::run_w3_shared_expert(const LayerW & L,
                                            const std::vector<float> & routed) {
        const int hidden = cfg.hidden;
        const int ff = cfg.expert_ff;
        const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
        const size_t f_bytes = static_cast<size_t>(ff) * sizeof(float);
        void * x = gpu_alloc(gpu, h_bytes);
        void * out = gpu_alloc(gpu, h_bytes);
        void * gate = gpu_alloc(gpu, f_bytes);
        void * up = gpu_alloc(gpu, f_bytes);
        void * ff_h = gpu_alloc(gpu, f_bytes);
        void * down = gpu_alloc(gpu, h_bytes);
        void * sg = gpu_alloc(gpu, sizeof(float));
        if (!x || !out || !gate || !up || !ff_h || !down || !sg)
            throw std::runtime_error("W3 shared expert scratch allocation failed");
        bool ok = gpu_h2d_sync(gpu, x, cur_.data(), h_bytes);
        if (ok) ok = gpu_h2d_sync(gpu, out, routed.data(), h_bytes);
        const float * gate_inp = static_cast<const float *>(
            chain->constant(L.moe.shexp_gate_inp, h_bytes));
        const Tensor & gw = *L.moe.gate_shexp;
        const Tensor & uw = *L.moe.up_shexp;
        const Tensor & dw = *L.moe.down_shexp;
        if (ok) ok = gate_inp && gpu_moe_shared_expert_f32(
            gpu, static_cast<const float *>(x),
            device_tensor(gw), static_cast<int>(gw.type),
            device_tensor(uw), static_cast<int>(uw.type),
            device_tensor(dw), static_cast<int>(dw.type), gate_inp, 1, hidden, ff,
            static_cast<float *>(gate), static_cast<float *>(up),
            static_cast<float *>(ff_h), static_cast<float *>(down),
            static_cast<float *>(sg), static_cast<float *>(out));
        if (ok) ok = gpu_compute_sync(gpu);
        std::vector<float> result(hidden);
        if (ok) ok = gpu_d2h_sync(gpu, result.data(), out, h_bytes);
        gpu_free(gpu, x, h_bytes);
        gpu_free(gpu, out, h_bytes);
        gpu_free(gpu, gate, f_bytes);
        gpu_free(gpu, up, f_bytes);
        gpu_free(gpu, ff_h, f_bytes);
        gpu_free(gpu, down, h_bytes);
        gpu_free(gpu, sg, sizeof(float));
        if (!ok) throw std::runtime_error("W3 shared expert failed");
        ++chain->counters().w3_vec_ops;
        return result;
    }

    std::vector<float> Qwen4Engine::Impl::run_w4_routed_experts(
            const LayerW & L, int il, const std::vector<int> & experts,
            const std::vector<float> & weights, const std::vector<float> & probs) {
        (void)L; // geometry is resolved from il and the per-layer ExpertCache config.
        if (!runtime_ || !chain || !runtime_->experts())
            throw std::runtime_error("W4 ExpertCache is unavailable");
        ensure_moe_scratch();
        auto * cache = runtime_->experts();
        auto * predictor = runtime_->predictor();

        const int topk = cfg.n_experts_used;
        std::vector<uint16_t> current;
        current.reserve(topk);
        std::vector<int32_t> ids(topk);
        std::vector<float> ws(topk);
        for (int k = 0; k < topk; ++k) {
            const int e = experts[(size_t)k];
            if (e < 0 || e >= cfg.n_experts) {
                throw std::runtime_error("W3 router returned invalid expert id " +
                                         std::to_string(e) + " at layer " + std::to_string(il));
            }
            current.push_back(static_cast<uint16_t>(e));
            ids[(size_t)k] = e;
            ws[(size_t)k] = weights[(size_t)k];
        }

        const std::vector<uint16_t> * predicted = nullptr;
        std::vector<uint16_t> forecast;
        if (predictor) {
            // Capture the prior token's published forecast before feeding this
            // token's router probabilities to the asynchronous sidecar.
            if (predictor->latestLayer(il, forecast)) {
                bool valid = forecast.size() <= static_cast<size_t>(cfg.n_experts_used) * 2;
                for (uint16_t e : forecast) {
                    if (e >= static_cast<uint16_t>(cfg.n_experts)) valid = false;
                }
                if (valid) predicted = &forecast;
                else forecast.clear();
            }
            // Actual route is known here; evaluate the prior forecast and then
            // publish current probs for the next token's prediction.
            predictor->evaluateActualExperts(il, current, predicted);
            predictor->submitHostProbs(static_cast<uint64_t>(pos), il,
                                      probs.data(), cfg.n_experts);
            ++chain->counters().predictor_submits;
        }

        // W7-03: complete and release the previous token's prefetch H2D
        // events for this layer before planning.  Without this the event
        // markers for prefetched-but-not-yet-consumed slots are only reaped
        // by demand hits, evictions or shutdown, so events_live grows with
        // resident slots.  poll() is a non-blocking event query per loading
        // slot and releases finished events in completeSlot().
        cache->poll(il);
        const LayerExpertPlan plan = cache->planLayer(il, current, predicted);
        ++chain->counters().w4_expert_plans;
        if (!cache->setAssignmentsHost(il, 1, ids.data(), ws.data()))
            throw std::runtime_error("W4 setAssignmentsHost failed");
        const uint64_t map_event = cache->flushSlotMapAsync(il);
        if (map_event && !gpu_event_sync(gpu, map_event))
            throw std::runtime_error("W4 slot_map upload wait failed");
        const uint64_t assign_event = cache->assignmentEvent(il);
        if (assign_event && !gpu_event_sync(gpu, assign_event))
            throw std::runtime_error("W4 assignment upload wait failed");

        // Merge3 hard fence: every W4 ExpertCache-driven MoE kernel launch is
        // preceded by this idempotent compute-stream wait.  Eviction/reload is
        // only performed through planLayer/evictSlot; this path never releases a
        // slot directly with releaseSlot(..., 0).
        cache->waitForCompute(il);

        if (!gpu_h2d_sync(gpu, moe_x_dev, cur_.data(),
                          static_cast<size_t>(cfg.hidden) * sizeof(float)))
            throw std::runtime_error("W4 MoE activation H2D failed");

        GpuMoeGroupedArgs args;
        cache->buildMoeArgs(il, 1, static_cast<const float *>(moe_x_dev),
                            static_cast<float *>(moe_out_dev), args);
        if (!gpu_moe_grouped(gpu, args))
            throw std::runtime_error("W1 gpu_moe_grouped launch failed");
        ++chain->counters().w4_expert_launches;
        if (!gpu_compute_sync(gpu))
            throw std::runtime_error("W4 grouped MoE compute sync failed");

        std::vector<float> out((size_t)cfg.hidden, 0.0f);
        if (!gpu_d2h_sync(gpu, out.data(), moe_out_dev,
                          static_cast<size_t>(cfg.hidden) * sizeof(float)))
            throw std::runtime_error("W4 MoE output D2H failed");
        cache->endStep();
        (void)plan;
        return out;
    }

    std::vector<float> Qwen4Engine::Impl::moe_forward(const LayerW & L, int il) {
        const int hidden = cfg.hidden;
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        const int ff = cfg.expert_ff;

        const bool use_w4 = runtime_ && chain && runtime_->experts() &&
                            il >= 0 && il < cfg.n_layer;
        if (use_w4) {
            // Production W3/W4 path: GPU router and GPU routed/shared experts
            // only.  The retained CPU router below is fallback/reference code and
            // must not run alongside the GPU router on the hot path.
            const W3Route route = moe_route_w3(L);
            std::vector<float> out = run_w4_routed_experts(
                L, il, route.experts, route.weights, route.probs);
            out = run_w3_shared_expert(L, out);
            dump("ffn_moe_out", il, out.data(), out.size());
            dump("ffn_out", il, out.data(), out.size());
            return out;
        }

        std::vector<float> logits_r((size_t)n_exp);
        matvec(*L.moe.router, cur_.data(), logits_r.data());
        float mx = *std::max_element(logits_r.begin(), logits_r.end());
        double sum_e = 0.0;
        for (int e = 0; e < n_exp; ++e) {
            logits_r[(size_t)e] = std::exp(logits_r[(size_t)e] - mx);
            sum_e += logits_r[(size_t)e];
        }
        for (int e = 0; e < n_exp; ++e) logits_r[(size_t)e] = float(logits_r[(size_t)e] / sum_e);
        dump("ffn_moe_probs", il, logits_r.data(), logits_r.size());

        std::vector<int> idx((size_t)n_exp);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int a, int b) { return logits_r[(size_t)a] > logits_r[(size_t)b]; });
        dump_i32("ffn_moe_topk", il, idx.data(), (size_t)topk);

        double wsum = 0.0;
        for (int k = 0; k < topk; ++k) wsum += logits_r[(size_t)idx[(size_t)k]];
        if (wsum < 6.103515625e-5) wsum = 6.103515625e-5;
        std::vector<float> wdump((size_t)topk);
        for (int k = 0; k < topk; ++k) wdump[(size_t)k] = float(logits_r[(size_t)idx[(size_t)k]] / wsum);
        dump("ffn_moe_weights", il, wdump.data(), wdump.size());

        std::vector<float> out;
        bool routed_done = false;

        // Prediction-driven dynamic expert slot admission for this layer.
        // The manager decides pin/demand/prefetch/eviction; we execute its copy
        // ops and wait on any in-flight prefetch that compute now needs.
        if (!routed_done) {
        bool use_slots = expert_cache_enabled && expert_gpu_ok && expert_mgr &&
                         il < kQwen4MainLayers;
        std::unordered_map<uint16_t, int> slot_of;
        if (use_slots) {
            std::vector<uint16_t> current;
            current.reserve(topk);
            for (int k = 0; k < topk; ++k) current.push_back((uint16_t)idx[(size_t)k]);
            std::vector<uint16_t> next_storage;
            const std::vector<uint16_t> * next_pred =
                resolve_next_prediction(il, current, next_storage);
            try {
                auto pr = expert_mgr->plan_layer(il, current, next_pred);
                execute_expert_ops(il, pr.new_ops);
                wait_demand_events(pr.layer.inflight_demand_waits);
                for (const auto & ps : pr.layer.pinned_slots)
                    slot_of[ps.expert_id] = ps.slot;
            } catch (const std::exception & ex) {
                std::fprintf(stderr, "[engine] expert slot cache disabled after error: %s\n", ex.what());
                expert_gpu_ok = false;
                use_slots = false;
                slot_of.clear();
            }
        }

        out.assign((size_t)hidden, 0.0f);
        std::vector<float> gate((size_t)ff), up((size_t)ff), h((size_t)ff), down((size_t)hidden);
        std::vector<float> gate_all, up_all, h_all, down_all;
        if (dump_enabled) {
            gate_all.resize((size_t)topk * ff);
            up_all.resize((size_t)topk * ff);
            h_all.resize((size_t)topk * ff);
            down_all.resize((size_t)topk * hidden);
        }
        for (int k = 0; k < topk; ++k) {
            const int e = idx[(size_t)k];
            const float w = float(double(logits_r[(size_t)e]) / wsum);
            bool slot_done = false;
            if (use_slots) {
                auto sit = slot_of.find((uint16_t)e);
                if (sit != slot_of.end()) {
                    const int si = sit->second;
                    bool ok = expert_slot_gemv(il, si, 0, *L.moe.gate_exps, ff, hidden,
                                                cur_.data(), gate.data());
                    ok = ok && expert_slot_gemv(il, si, 1, *L.moe.up_exps, ff, hidden,
                                                cur_.data(), up.data());
                    if (ok) {
                        for (int i = 0; i < ff; ++i)
                            h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
                        ok = expert_slot_gemv(il, si, 2, *L.moe.down_exps, hidden, ff,
                                              h.data(), down.data());
                    }
                    if (ok) {
                        slot_done = true;
                    } else {
                        // Slot GEMV failed mid-expert: recompute this expert on CPU.
                        matvec_raw(expert_ptr(*L.moe.gate_exps, e), L.moe.gate_exps->type,
                                   (uint64_t)hidden, (uint64_t)ff, cur_.data(), gate.data());
                        matvec_raw(expert_ptr(*L.moe.up_exps, e), L.moe.up_exps->type,
                                   (uint64_t)hidden, (uint64_t)ff, cur_.data(), up.data());
                        for (int i = 0; i < ff; ++i)
                            h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
                        matvec_raw(expert_ptr(*L.moe.down_exps, e), L.moe.down_exps->type,
                                   (uint64_t)ff, (uint64_t)hidden, h.data(), down.data());
                    }
                }
            }
            if (!slot_done) {
                matvec_raw(expert_ptr(*L.moe.gate_exps, e), L.moe.gate_exps->type,
                           (uint64_t)hidden, (uint64_t)ff, cur_.data(), gate.data());
                matvec_raw(expert_ptr(*L.moe.up_exps, e), L.moe.up_exps->type,
                           (uint64_t)hidden, (uint64_t)ff, cur_.data(), up.data());
                for (int i = 0; i < ff; ++i) h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
                matvec_raw(expert_ptr(*L.moe.down_exps, e), L.moe.down_exps->type,
                           (uint64_t)ff, (uint64_t)hidden, h.data(), down.data());
            }
            for (int d = 0; d < hidden; ++d) out[(size_t)d] += w * down[(size_t)d];
            if (dump_enabled) {
                std::memcpy(gate_all.data() + (size_t)k * ff, gate.data(), (size_t)ff * sizeof(float));
                std::memcpy(up_all.data() + (size_t)k * ff, up.data(), (size_t)ff * sizeof(float));
                std::memcpy(h_all.data() + (size_t)k * ff, h.data(), (size_t)ff * sizeof(float));
                std::memcpy(down_all.data() + (size_t)k * hidden, down.data(), (size_t)hidden * sizeof(float));
            }
        }
        if (dump_enabled) {
            dump("ffn_moe_gate", il, gate_all.data(), gate_all.size());
            dump("ffn_moe_up", il, up_all.data(), up_all.size());
            dump("ffn_moe_swiglu", il, h_all.data(), h_all.size());
            dump("ffn_moe_down", il, down_all.data(), down_all.size());
        }
        } // end retained legacy expert path

        dump("ffn_moe_out", il, out.data(), out.size());
        if (!routed_done) {
            // Shared expert.
            std::vector<float> sg((size_t)ff), su((size_t)ff), sh((size_t)ff), sd((size_t)hidden);
            matvec(*L.moe.gate_shexp, cur_.data(), sg.data());
            matvec(*L.moe.up_shexp, cur_.data(), su.data());
            for (int i = 0; i < ff; ++i) sh[(size_t)i] = siluf(sg[(size_t)i]) * su[(size_t)i];
            matvec(*L.moe.down_shexp, sh.data(), sd.data());
            double dot = 0.0;
            for (int d = 0; d < hidden; ++d) dot += double(L.moe.shexp_gate_inp[d]) * cur_[d];
            const float shared_gate = sigmoidf_fast(float(dot));
            dump("ffn_shexp", il, sd.data(), sd.size());
            dump("shared_expert_gate_sigmoid", il, &shared_gate, 1);
            std::vector<float> sdg((size_t)hidden);
            for (int d = 0; d < hidden; ++d) sdg[(size_t)d] = shared_gate * sd[(size_t)d];
            dump("ffn_shexp_gated", il, sdg.data(), sdg.size());
            for (int d = 0; d < hidden; ++d) out[(size_t)d] += sdg[(size_t)d];
        }
        dump("ffn_out", il, out.data(), out.size());
        return out;
    }

} // namespace si
