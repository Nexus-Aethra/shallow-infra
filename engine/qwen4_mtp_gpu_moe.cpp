// MTP GPU adapter — W4 demand-loaded routed experts for the private MTP MoE
// layer.  Mirrors Impl::run_w4_routed_experts (engine/qwen4_moe.cpp) but drives
// the adapter-private ExpertCache (layer id = cfg.n_layer) and private scratch,
// so the trunk runtime_->experts() cache and its named L0..L(n_layer-1) pools
// are untouched.  The shared expert + router stay on the frozen W3 entry
// points invoked from the orchestration unit.
#include "qwen4_mtp_gpu_internal.hpp"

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

    const uint64_t map_event = ec->flushSlotMapAsync(mtp_il);
    if (map_event && !gpu_event_sync(g, map_event))
        throw std::runtime_error("mtp W4 slot_map upload wait failed");
    const uint64_t assign_event = ec->assignmentEvent(mtp_il);
    if (assign_event && !gpu_event_sync(g, assign_event))
        throw std::runtime_error("mtp W4 assignment upload wait failed");

    // Same merge3 hard fence as the trunk W4 path before the grouped kernel.
    // W8-06 (recorded follow-up, P3): one draft step runs the full W4 merge3
    // fence sequence here plus the QSA path (~60 host sync points per draft
    // step across map/assignment events, waitForCompute, H2D/compute/D2H).
    // Collapsing them into an async event-chain helper shared with the trunk
    // qwen4_moe.cpp is intentionally deferred: it touches the correctness-critical
    // W4 ordering and must be validated against the W5/W8 COW+event baselines;
    // the draft layer is already ~14x faster than CPU, so this is not the
    // end-to-end bottleneck (the trunk target forwards are; see W8-01).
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
