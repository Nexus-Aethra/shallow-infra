// MTP GPU adapter — W4 demand-loaded routed experts for the private MTP MoE
// layer.  Mirrors Impl::run_w4_routed_experts (engine/qwen4_moe.cpp) but drives
// the adapter-private ExpertCache (layer id = cfg.n_layer) and private scratch,
// so the trunk runtime_->experts() cache and its named L0..L(n_layer-1) pools
// are untouched.  The shared expert + router stay on the frozen W3 entry
// points invoked from the orchestration unit.
#include "mtp/qwen4_mtp_gpu_internal.hpp"

namespace si {

std::vector<float> MtpGpuState::moe_gpu(const Qwen4Engine::Impl::W3Route & route) {
    const int n_exp = e.cfg.n_experts;
    std::vector<uint16_t> current;
    current.reserve(topk);
    std::vector<int32_t> ids((size_t)topk);
    std::vector<float> ws((size_t)topk);
    for (int k = 0; k < topk; ++k) {
        const int ex = route.experts[(size_t)k];
        if (ex < 0 || ex >= n_exp)
            throw std::runtime_error("mtp W3 router returned invalid expert id " +
                                     std::to_string(ex));
        current.push_back(static_cast<uint16_t>(ex));
        ids[(size_t)k] = ex;
        ws[(size_t)k] = route.weights[(size_t)k];
    }

    // Demand-only residency (no one-token-ahead predictor for the draft layer).
    const LayerExpertPlan plan = ec->planLayer(mtp_il, current, nullptr);
    ++chain->counters().w4_expert_plans;
    if (!ec->setAssignmentsHost(mtp_il, 1, ids.data(), ws.data()))
        throw std::runtime_error("mtp W4 setAssignmentsHost failed");

    // W9-C M0: slot_map/assignment uploads are enqueued on the copy stream.
    // Order the compute stream behind their events with a device-side wait
    // instead of host-blocking gpu_event_sync (W4 deviceplan contract §6;
    // same pattern as the block-table event in qwen4_mtp_gpu_qsa.cpp).  The
    // events remain owned/released by ExpertCache; the grouped kernel below
    // is enqueued on the same compute stream, so stream ordering makes the
    // dependency race-free.  The legacy host drain inside
    // flushSlotMapAsync() on a busy double-buffer target is removed by B's
    // flushSlotMapAsyncFenced() once that interface lands (contract §3).
    const uint64_t map_event = ec->flushSlotMapAsync(mtp_il);
    if (map_event && !gpu_event_wait_compute(g, map_event))
        throw std::runtime_error("mtp W4 slot_map event wait failed");
    const uint64_t assign_event = ec->assignmentEvent(mtp_il);
    if (assign_event && !gpu_event_wait_compute(g, assign_event))
        throw std::runtime_error("mtp W4 assignment event wait failed");

    // Remaining merge3 fence (W8-06 / stage-3 W9-C).  M0 replaced the two
    // map/assignment host eventSync above with device-side waits; the fence
    // still contains waitForCompute (non-blocking eventWaitCompute on the
    // happy path, fail-closed host sync only on backend failure), the
    // moe_x H2D sync, the grouped compute sync and the moe_out D2H sync.
    // Per the stage-3 inventory (docs/reports/STAGE3_KERNEL_FUSION_INVENTORY.md
    // §3.2) the C-owned adapter issues ~35 host_sync increments per draft step
    // (11 host-staging chain->matvec x2 + QSA/MoE explicit); the W8 audit's
    // ~60/step is the full GPU-path delta vs cpu_d2 and additionally includes
    // EC/PM/trunk HC/router/shared boundaries.  Collapsing the rest into an
    // async event-chain helper shared with trunk qwen4_moe.cpp is deferred to
    // M1/M2 and to B's async-demand / fenced-flush interfaces; it touches the
    // correctness-critical W4 ordering and must stay green on the W5/W8
    // COW+event baselines.  Measured draft-module speedup over CPU draft is
    // 9.8-12.1x (D review §5.3, not the earlier ~14x estimate); end-to-end
    // GPU-MTP still trails plain greedy at low acceptance, so the default
    // SI_MTP_GPU=cpu opt-in is unchanged (W8-01).
    ec->waitForCompute(mtp_il);

    const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
    if (!gpu_h2d_sync(g, moe_x, e.cur_.data(), h_bytes))
        throw std::runtime_error("mtp W4 MoE activation H2D failed");

    GpuMoeGroupedArgs args;
    ec->buildMoeArgs(mtp_il, 1, static_cast<const float *>(moe_x),
                     static_cast<float *>(moe_out), args);
    if (!gpu_moe_grouped(g, args))
        throw std::runtime_error("mtp W1 gpu_moe_grouped launch failed");
    ++chain->counters().w4_expert_launches;
    if (!gpu_compute_sync(g)) throw std::runtime_error("mtp W4 grouped MoE sync failed");

    std::vector<float> out((size_t)hidden, 0.0f);
    if (!gpu_d2h_sync(g, out.data(), moe_out, h_bytes))
        throw std::runtime_error("mtp W4 MoE output D2H failed");
    ec->endStep();
    (void)plan;
    return out;
}

}  // namespace si
