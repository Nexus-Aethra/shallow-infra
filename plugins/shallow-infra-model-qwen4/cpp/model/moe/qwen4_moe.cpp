#include "runtime/timeline_trace_c.h"
#include "core/qwen4_impl.hpp"
#include "runtime/qwen4_graph.hpp"
#include "gpu/gpu.hpp"
#include "gpu/gpu_moe_ops.hpp"
#include <cstring>
#include <cstdlib>

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    Qwen4Engine::Impl::W3Route Qwen4Engine::Impl::moe_route_w3(const LayerW & L, const float * x_dev, bool need_weights) {
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        const size_t p_bytes = static_cast<size_t>(n_exp) * sizeof(float);
        const size_t k_bytes = static_cast<size_t>(topk) * sizeof(float);
        const auto align4k = [](size_t v) { return (v + 4095u) & ~size_t(4095u); };
        const size_t off_ids = align4k(p_bytes);
        const size_t off_w = off_ids + align4k(k_bytes);
        const size_t pin_bytes = off_w + align4k(k_bytes);

        float * logits = chain->resident(kSlotMoeLogits, (size_t)n_exp);
        float * probs = chain->resident(kSlotMoeProbs, (size_t)n_exp);
        int32_t * ids = reinterpret_cast<int32_t *>(chain->resident(kSlotMoeIds, (size_t)topk));
        float * weights = chain->resident(kSlotMoeWeights, (size_t)topk);
        if (!x_dev || !logits || !probs || !ids || !weights)
            throw std::runtime_error("W3 MoE router scratch allocation failed");
        const Tensor & rw = *L.moe.router;
        const bool ok = gpu_moe_router_f32(
            gpu, x_dev, device_tensor(rw), static_cast<int>(rw.type),
            1, cfg.hidden, n_exp, logits, probs, ids, weights,
            topk, 6.103515625e-5f, true);
        if (!ok) throw std::runtime_error("W3 MoE router/top-k failed");

        // Reuse one page-locked host staging block for router D2H so DMA copies
        // never stage into pageable std::vector memory (and avoid the 3rd weights
        // D2H on the main W4 path, which reads assignment weights on device).
        if (route_dl_pin_raw_bytes < pin_bytes) {
            if (route_dl_pin_range && route_dl_pin_owned) gpu_host_unregister(route_dl_pin_range);
            route_dl_pin_range = nullptr;
            route_dl_pin_owned = false;
            if (route_dl_pin_raw) std::free(route_dl_pin_raw);
            void * aligned = nullptr;
            const int arc = posix_memalign(&aligned, 4096, pin_bytes);
            route_dl_pin_raw = (arc == 0) ? aligned : nullptr;
            route_dl_pin_raw_bytes = route_dl_pin_raw ? pin_bytes : 0;
            if (route_dl_pin_raw) {
                // Exact page-aligned allocation: registered range equals the
                // allocation's own full pages and touches zero neighbor pages.
                void * pbase = route_dl_pin_raw;
                const int hrc = gpu_host_register(pbase, pin_bytes);
                route_dl_pin_range = pbase;
                route_dl_pin_owned = (hrc == 0);
                if (hrc < 0) {
                    std::free(route_dl_pin_raw);
                    route_dl_pin_raw = nullptr;
                    route_dl_pin_raw_bytes = 0;
                    route_dl_pin_range = nullptr;
                }
            }
        }

        W3Route route;
        route.probs.resize((size_t)n_exp);
        route.experts.resize((size_t)topk);
        if (need_weights) route.weights.resize((size_t)topk);

        uint8_t * pin = static_cast<uint8_t *>(route_dl_pin_raw);
        void * dst_p = pin ? static_cast<void *>(pin) : static_cast<void *>(route.probs.data());
        void * dst_i = pin ? static_cast<void *>(pin + off_ids) : static_cast<void *>(route.experts.data());
        void * dst_w = pin ? static_cast<void *>(pin + off_w) : (need_weights ? static_cast<void *>(route.weights.data()) : nullptr);

        const GpuDownload reqs[3] = {
            {dst_p, probs, p_bytes},
            {dst_i, ids, static_cast<size_t>(topk) * sizeof(int32_t)},
            {dst_w, weights, k_bytes},
        };
        if (!chain->downloadSync(reqs, need_weights ? 3 : 2))
            throw std::runtime_error("W3 MoE router boundary failed");
        if (pin) {
            std::memcpy(route.probs.data(), pin, p_bytes);
            std::memcpy(route.experts.data(), pin + off_ids, topk * sizeof(int32_t));
            if (need_weights) std::memcpy(route.weights.data(), pin + off_w, k_bytes);
        }
        ++chain->counters().w3_vec_ops;
        return route;
    }

    std::vector<float> Qwen4Engine::Impl::run_w3_shared_expert(const LayerW & L,
                                            float * routed_out_dev,
                                            const float * x_dev,
                                            bool keep_device,
                                            float ** out_dev) {
        const int hidden = cfg.hidden;
        const int ff = cfg.expert_ff;
        const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
        // The grouped-MoE output stays device-resident: the shared expert
        // accumulates into the same buffer and this is the single boundary.
        float * out = routed_out_dev;
        float * gate = chain->resident(kSlotMoeGate, (size_t)ff);
        float * up = chain->resident(kSlotMoeUp, (size_t)ff);
        float * ff_h = chain->resident(kSlotMoeFfH, (size_t)ff);
        float * down = chain->resident(kSlotMoeDown, (size_t)hidden);
        float * sg = chain->resident(kSlotMoeSharedGate, 1);
        if (!x_dev || !out || !gate || !up || !ff_h || !down || !sg)
            throw std::runtime_error("W3 shared expert scratch allocation failed");
        const float * gate_inp = static_cast<const float *>(
            chain->constant(L.moe.shexp_gate_inp, h_bytes));
        const Tensor & gw = *L.moe.gate_shexp;
        const Tensor & uw = *L.moe.up_shexp;
        const Tensor & dw = *L.moe.down_shexp;
        bool ok = gate_inp != nullptr;
        if (ok) ok = gpu_moe_shared_expert_f32(
            gpu, x_dev,
            device_tensor(gw), static_cast<int>(gw.type),
            device_tensor(uw), static_cast<int>(uw.type),
            device_tensor(dw), static_cast<int>(dw.type), gate_inp, 1, hidden, ff,
            gate, up, ff_h, down, sg, out);
        if (!ok) throw std::runtime_error("W3 shared expert failed");
        ++chain->counters().w3_vec_ops;
        if (keep_device) {
            if (!out_dev)
                throw std::runtime_error("W3 shared expert keep_device without out_dev");
            *out_dev = out;
            return {};
        }
        std::vector<float> result((size_t)hidden);
        const GpuDownload req = {result.data(), out, h_bytes};
        if (!chain->downloadSync(&req, 1))
            throw std::runtime_error("W3 shared expert boundary failed");
        return result;
    }

    float * Qwen4Engine::Impl::run_w4_routed_experts(
            const LayerW & L, int il, const std::vector<int> & experts,
            const std::vector<float> & probs, const float * x_dev) {
        (void)L; // geometry is resolved from il and the per-layer ExpertCache config.
        if (!runtime_ || !chain || !runtime_->experts())
            throw std::runtime_error("W4 ExpertCache is unavailable");
        ensure_moe_scratch();
        auto * cache = runtime_->experts();
        auto * predictor = runtime_->predictor();

        const int topk = cfg.n_experts_used;
        std::vector<uint16_t> current;
        current.reserve(topk);
        for (int k = 0; k < topk; ++k) {
            const int e = experts[(size_t)k];
            if (e < 0 || e >= cfg.n_experts) {
                throw std::runtime_error("W3 router returned invalid expert id " +
                                         std::to_string(e) + " at layer " + std::to_string(il));
            }
            current.push_back(static_cast<uint16_t>(e));
        }
        // W7-01 transition path (B increment ① pending): the router ids/weights
        // stay in the resident device slots and are published to the slot pool
        // with a D2D assignment, avoiding a per-layer assignment H2D.  The
        // preceding moe_route_w3() downloadSync already host-drained the router
        // marker, so these device buffers are final before the copy-stream D2D.
        int32_t * ids_dev = reinterpret_cast<int32_t *>(
            chain->resident(kSlotMoeIds, (size_t)topk));
        float * weights_dev = chain->resident(kSlotMoeWeights, (size_t)topk);
        if (!ids_dev || !weights_dev)
            throw std::runtime_error("W4 device assignment slots unavailable");

        const std::vector<uint16_t> * predicted = nullptr;
        std::vector<uint16_t> forecast;
        // During staged prefill warmup, predictor prefetch is timing-dependent
        // and would perturb the deterministic expert-pool trajectory shared by
        // the canonical and batched paths; warmup uses pure demand routing.
        const bool prefill_no_predictor =
            prefill_staged_active() && pos < prefill_n_prompt;
        if (predictor && !prefill_no_predictor) {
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
        // W7-01: B-line planning / demand-miss loads may block on their own
        // copy events; classify those host syncs as DEMAND_MISS.  The slot-map
        // and D2D-assignment fences become non-blocking compute-stream waits
        // (no per-layer host sync); waitComputePreferred honors SI_W7_SYNC=0 as
        // the legacy blocking-sync rollback.
        {
            SyncReasonScope demand_scope(GPU_SYNC_DEMAND_MISS);
            cache->poll(il);
            const LayerExpertPlan plan = cache->planLayer(il, current, predicted);
            (void)plan;
            ++chain->counters().w4_expert_plans;

            if (!cache->setAssignmentsDevice(il, 1, ids_dev, weights_dev))
                throw std::runtime_error("W4 setAssignmentsDevice failed");

            const uint64_t map_event = cache->flushSlotMapIfUnchanged(il);
            if (!chain->pipe().waitComputePreferred(map_event, "w4 slot_map upload"))
                throw std::runtime_error("W4 slot_map upload wait failed");
            const uint64_t assign_event = cache->assignmentEvent(il);
            if (!chain->pipe().waitComputePreferred(assign_event, "w4 assignment upload"))
                throw std::runtime_error("W4 assignment upload wait failed");

            // Merge3 hard fence: every W4 ExpertCache-driven MoE kernel launch is
            // preceded by this idempotent compute-stream wait.  Eviction/reload is
            // only performed through planLayer/evictSlot; this path never releases a
            // slot directly with releaseSlot(..., 0).
            cache->waitForCompute(il);
        }

        if (!x_dev)
            throw std::runtime_error("W4 MoE activation is unavailable");
        GpuMoeGroupedArgs args;
        cache->buildMoeArgs(il, 1, x_dev,
                            static_cast<float *>(moe_out_dev), args);
        if (!gpu_moe_grouped(gpu, args))
            throw std::runtime_error("W1 gpu_moe_grouped launch failed");
        ++chain->counters().w4_expert_launches;

        // The grouped-MoE output stays on device; run_w3_shared_expert consumes it
        // on the same stream.  endStep() (moe_forward) only flips the residency
        // ledger InUse->Ready; FixedSlot leases and memory are retained, and any
        // later eviction/reload is fenced by computeMarker/eventWaitCopy, so the
        // kernel may still be reading when endStep() runs in the keep_device path.
        float * out_dev = static_cast<float *>(moe_out_dev);
        return out_dev;
    }

    // Mode A: device-resident masked pool routing.  Router probs stay on GPU,
    // slot_map only exposes Ready experts, background EMA pool step never
    // blocks host, and pool top-8 writes directly into cache assignment buffers.
    std::vector<float> Qwen4Engine::Impl::moe_forward_mode_a(
            const LayerW & L, int il, const float * x_dev, float ** out_dev,
            bool defer_end_step) {
        const int hidden = cfg.hidden;
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        if (!x_dev || !runtime_ || !chain || !runtime_->experts())
            throw std::runtime_error("Mode A MoE requires device input and runtime");
        ensure_moe_scratch();
        auto * cache = runtime_->experts();
        const bool gbody = qwen4_graph_body_active();

        float * logits = chain->resident(kSlotMoeLogits, (size_t)n_exp);
        float * probs = chain->resident(kSlotMoeProbs, (size_t)n_exp);
        int32_t * ids = reinterpret_cast<int32_t *>(
            chain->resident(kSlotMoeIds, (size_t)topk));
        float * weights = chain->resident(kSlotMoeWeights, (size_t)topk);
        if (!logits || !probs || !ids || !weights)
            throw std::runtime_error("Mode A router scratch allocation failed");
        const Tensor & rw = *L.moe.router;
        const float * router_probs = gbody ? qwen4_graph_body_probs(il) : probs;
        if (!router_probs)
            throw std::runtime_error("Mode A graph probs buffer missing");
        auto tp = std::chrono::steady_clock::now();
        { SiTraceSpan sp("moe_router", "moe");
          if (!gpu_moe_router_f32(gpu, x_dev, device_tensor(rw),
                                static_cast<int>(rw.type), 1, cfg.hidden, n_exp,
                                logits, const_cast<float *>(router_probs), ids, weights, topk,
                                6.103515625e-5f, true))
            throw std::runtime_error("Mode A router failed"); }
        if (!gbody)
            perf_moe_route_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tp).count();
        ++chain->counters().w3_vec_ops;

        auto tp_sh0 = std::chrono::steady_clock::now();
        float * sh_tmp = chain->resident(kSlotMoeSharedOvOut, (size_t)hidden);
        if (!sh_tmp || !gpu_fill_zero_f32(gpu, sh_tmp, hidden))
            throw std::runtime_error("Mode A shared overlap buffer init failed");
        float * sh_keep = nullptr;
        { SiTraceSpan sp("moe_shared", "moe");
          (void)run_w3_shared_expert(L, sh_tmp, x_dev, true, &sh_keep); }
        int ready_n = 0;
        const bool prefill_staged = !gbody && prefill_staged_active() &&
            pos < prefill_n_prompt && prefill_chunk > 0 &&
            il < static_cast<int>(prefill_prob_state.size()) &&
            prefill_prob_state[static_cast<size_t>(il)] != nullptr;
        const int prefill_off =
            prefill_staged ? ((pos - prefill_warm) % prefill_chunk) : 0;
        if (!gbody) {
          SiTraceSpan sp("stepModeAPool", "moe");
          if (prefill_staged) {
            // Chunk-staged prefill: advance the pool once at each aligned
            // chunk boundary from the previous chunk's prob aggregate, then
            // fold this token's probs into the next chunk aggregate below.
            if (prefill_off == 0) {
              const float * agg = (pos == prefill_warm)
                  ? nullptr : prefill_prob_state[static_cast<size_t>(il)];
              if (!cache->stepModeAPool(il, agg, &ready_n))
                throw std::runtime_error("Mode A pool step failed");
            }
          } else if (!cache->stepModeAPool(il, probs, &ready_n)) {
            throw std::runtime_error("Mode A pool step failed");
          }
          const uint64_t map_event = cache->flushSlotMapIfUnchanged(il);
          // Pure compute-stream dependency (hipStreamWaitEvent): no host block.
          if (map_event != 0 && !gpu_event_wait_compute(gpu, map_event))
              throw std::runtime_error("Mode A slot_map stream wait failed");
          if (prefill_staged &&
              !gpu_prefill_prob_mean_update_f32(
                  gpu, probs, prefill_prob_state[static_cast<size_t>(il)],
                  1, n_exp, prefill_off))
              throw std::runtime_error("Mode A prefill prob state update failed");
        }

        const int32_t * map_dev =
            gbody ? qwen4_graph_body_map(il) : cache->slotMapDevice(il);
        int32_t * tok_exp = gbody
            ? const_cast<int32_t *>(qwen4_graph_body_tok_exp(il))
            : const_cast<int32_t *>(cache->tokenExpertsDevice(il));
        float * tok_w = gbody
            ? const_cast<float *>(qwen4_graph_body_tok_w(il))
            : const_cast<float *>(cache->tokenWeightsDevice(il));
        if (!map_dev || !tok_exp || !tok_w)
            throw std::runtime_error("Mode A assignment/map device ptr unavailable");
        { SiTraceSpan sp("moe_topk", "moe");
          if (!gpu_moe_pool_topk_f32(gpu, router_probs, map_dev, tok_exp, tok_w,
                                   1, n_exp, topk, 6.103515625e-5f, true))
            throw std::runtime_error("Mode A pool top-k launch failed"); }

        float * routed_dev = static_cast<float *>(moe_out_dev);
        GpuMoeGroupedArgs args;
        cache->buildMoeArgs(il, 1, x_dev, routed_dev, args);
        if (gbody) {
            args.slot_map = map_dev;
            args.token_experts = tok_exp;
            args.token_weights = tok_w;
        }
        { SiTraceSpan sp("moe_grouped", "moe");
          if (!gpu_moe_grouped(gpu, args))
            throw std::runtime_error("Mode A gpu_moe_grouped launch failed"); }
        ++chain->counters().w4_expert_launches;
        if (!gbody)
            perf_moe_routed_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tp).count();

        if (!gpu_residual_add_f32(gpu, routed_dev, routed_dev, sh_tmp,
                                  static_cast<int>(hidden)))
            throw std::runtime_error("Mode A shared combine failed");
        if (!gbody)
            perf_moe_shared_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tp_sh0).count();
        if (!defer_end_step && !gbody) cache->endStep();
        if (out_dev) {
            *out_dev = routed_dev;
            return {};
        }
        std::vector<float> out((size_t)hidden);
        const GpuDownload req = {out.data(), routed_dev,
                                 static_cast<size_t>(hidden) * sizeof(float)};
        if (!chain->downloadSync(&req, 1))
            throw std::runtime_error("Mode A routed output download failed");
        return out;
    }

    std::vector<float> Qwen4Engine::Impl::moe_forward(const LayerW & L, int il,
                                                       const float * x_override,
                                                       float ** out_dev,
                                                       bool defer_end_step) {
        const int hidden = cfg.hidden;
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        const int ff = cfg.expert_ff;

        const bool use_w4 = runtime_ && chain && runtime_->experts() &&
                            il >= 0 && il < cfg.n_layer;
        if ((x_override || out_dev) && !use_w4)
            throw std::runtime_error("MoE x_override/out_dev requires W4 GPU runtime");
        if (use_w4) {
            // W7-05 early-return GPU branch: production W3/W4 path runs the GPU
            // router and GPU routed/shared experts only.  The retained CPU router
            // below is fallback/reference code and must not run alongside the GPU
            // router on the hot path.
            //
            // perf-act device-resident chain: the layer activation is uploaded
            // ONCE and router / routed experts / shared expert all read the same
            // resident device input; the routed+shared outputs stay on device and
            // share one host boundary inside run_w3_shared_expert.
            const float * x_dev = x_override;
            if (!x_dev) {
                if (!chain->uploadActivationAsync(cur_.data(), (size_t)cfg.hidden))
                    throw std::runtime_error("W3 MoE activation upload failed");
                x_dev = chain->resident(GpuChainRunner::kSlotActivationInput,
                                        (size_t)cfg.hidden);
            }
            if (!x_dev) throw std::runtime_error("W3 MoE activation slot unavailable");
            const bool gbody = qwen4_graph_body_active();
            if (il == 0 && !gbody) ++moe_mode_a_seq;
            static const int mode_a_warmup = [] {
                const char * e = std::getenv("SI_W5_MODE_A_WARMUP");
                return e ? std::max(1, std::atoi(e)) : 16;
            }();
            const bool prefill_staged_warmup =
                prefill_staged_active() && pos < prefill_n_prompt &&
                pos < prefill_warm;
            if (runtime_->experts()->modeAEnabled() &&
                !prefill_staged_warmup &&
                (gbody || moe_mode_a_seq > static_cast<uint64_t>(mode_a_warmup))) {
                return moe_forward_mode_a(L, il, x_dev, out_dev, defer_end_step);
            }
            static const bool overlap_shared = [] {
                const char * e = std::getenv("SI_W5_MOE_OVERLAP_SHARED");
                return !(e && e[0] == '0');
            }();
            auto tp = std::chrono::steady_clock::now();
            const W3Route route = moe_route_w3(L, x_dev, false);
            perf_moe_route_ms +=
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tp).count();
            std::vector<float> out;
            float * routed_dev = nullptr;
            if (overlap_shared) {
                // Launch shared expert into its own zeroed resident buffer BEFORE
                // run_w4_routed_experts: shared kernels execute on compute_stream
                // concurrently with host planLayer / expert H2D PCIe transfers.
                // Final merge is one float add out = routed + shared on the same
                // stream (IEEE-754 R + (0 + S) == R + S, bit-exact with legacy).
                float * sh_tmp = chain->resident(kSlotMoeSharedOvOut, (size_t)hidden);
                if (!sh_tmp || !gpu_fill_zero_f32(gpu, sh_tmp, hidden))
                    throw std::runtime_error("W3 shared overlap buffer init failed");
                float * sh_keep = nullptr;
                (void)run_w3_shared_expert(L, sh_tmp, x_dev, true, &sh_keep);
                tp = std::chrono::steady_clock::now();
                routed_dev = run_w4_routed_experts(
                    L, il, route.experts, route.probs, x_dev);
                perf_moe_routed_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tp).count();
                tp = std::chrono::steady_clock::now();
                if (!gpu_residual_add_f32(gpu, routed_dev, routed_dev, sh_tmp,
                                          static_cast<int>(hidden)))
                    throw std::runtime_error("W3 shared overlap combine failed");
                perf_moe_shared_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tp).count();
                if (!out_dev) {
                    out.resize((size_t)hidden);
                    const GpuDownload req = {out.data(), routed_dev,
                                             static_cast<size_t>(hidden) * sizeof(float)};
                    if (!chain->downloadSync(&req, 1))
                        throw std::runtime_error("W3 shared overlap download failed");
                }
            } else {
                tp = std::chrono::steady_clock::now();
                routed_dev = run_w4_routed_experts(
                    L, il, route.experts, route.probs, x_dev);
                perf_moe_routed_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tp).count();
                tp = std::chrono::steady_clock::now();
                out = run_w3_shared_expert(
                    L, routed_dev, x_dev, out_dev != nullptr, out_dev);
                perf_moe_shared_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tp).count();
            }
            // Legacy path: shared-expert boundary above already drained the compute
            // stream.  keep_device (dev_act): no host boundary here; endStep only
            // deactivates ledger residency (no lease/memory release), and later
            // slot reuse is fenced by evictSlot's computeMarker/eventWaitCopy, while
            // same-layer replanning is after the token-boundary sync.  Because
            // async-demand finalization (drainDemandLoads) releases copy events that
            // the compute stream may still be waiting on, dev_act defers the single
            // endStep to the head token boundary after compute has drained.
            if (!defer_end_step) runtime_->experts()->endStep();
            if (out_dev) {
                if (overlap_shared) *out_dev = routed_dev;
                return {};
            }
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
                         il < cfg.n_layer;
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
