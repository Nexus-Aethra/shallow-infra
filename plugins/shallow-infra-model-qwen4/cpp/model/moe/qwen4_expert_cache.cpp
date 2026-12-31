#include "core/qwen4_impl.hpp"

namespace si {

// W4 EngineRuntime ExpertCache wiring.  The retained ExpertSlotManager
// compatibility implementation lives in qwen4_legacy_expert.cpp.

void Qwen4Engine::Impl::configure_w4_chain() {
    if (!runtime_ || !chain) return;
    if (auto * predictor = runtime_->predictor()) {
        const int candidate_k = predictor->config().predict_k > 0
            ? predictor->config().predict_k
            : std::min(cfg.n_experts, std::max(1, cfg.n_experts_used * 2));
        // The sidecar may already be running from EngineRuntime initialization;
        // stop it before replacing the pluggable predictor to avoid a race.
        predictor->stop();
        predictor->setProbabilityPredictor(
            std::make_unique<TopKArgmaxPredictor>(candidate_k));
        predictor->start();
    }
    auto * experts = runtime_->experts();
    if (!experts) return;

    for (int il = 0; il < cfg.n_layer && il < static_cast<int>(layers.size()); ++il) {
        const auto & M = layers[static_cast<size_t>(il)].moe;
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
    const auto & M = layers[static_cast<size_t>(il)].moe;
    if (j == 0) return M.gate_exps;
    if (j == 1) return M.up_exps;
    return M.down_exps;
}

size_t Qwen4Engine::Impl::expert_slice_bytes(const Tensor & t) const {
    return static_cast<size_t>(t.dims[1]) * t.row_bytes();
}

const uint8_t * Qwen4Engine::Impl::expert_slice_host(const Tensor & t, int e) const {
    return t.data + static_cast<uint64_t>(e) *
                        (static_cast<uint64_t>(t.dims[1]) * t.row_bytes());
}

void Qwen4Engine::Impl::set_external_prediction(const ExpertPredictionMap & prediction) {
    external_prediction_ = prediction;
    external_active_ = true;
}

} // namespace si
