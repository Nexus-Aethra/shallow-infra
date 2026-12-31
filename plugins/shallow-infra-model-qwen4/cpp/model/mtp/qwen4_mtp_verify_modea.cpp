// Deferred Mode A expert-pool updates for the batched MTP verify primitive.
//
// The previous round's accepted-prefix router probabilities are downloaded
// once at round end; per-layer pool admissions then run while the next verify
// pass is enqueueing GPU work (one layer at a time), hiding host bookkeeping.
#include "core/qwen4_impl.hpp"
#include "mtp/qwen4_mtp_verify_internal.hpp"

#include "expert/expert_cache.hpp"
#include "gpu/gpu.hpp"
#include "gpu/gpu_runner.hpp"

#include <stdexcept>

namespace si {

void Qwen4Engine::Impl::mtp_verify_mode_a_apply_layer(int il) {
    if (pending_mode_a_k <= 0 || il < 0 || il >= cfg.n_layer) return;
    auto * cache = runtime_->experts();
    if (!cache || !cache->modeAEnabled()) {
        pending_mode_a_k = 0;
        pending_mode_a_layer = 0;
        return;
    }
    MtpVerifyScratch & s = *mtp_verify_scratch;
    const int n_exp = cfg.n_experts;
    const size_t per_layer = (size_t)s.cap_m * (size_t)n_exp;
    const int m = pending_mode_a_k;
    while (pending_mode_a_layer <= il && pending_mode_a_layer < cfg.n_layer) {
        const int l = pending_mode_a_layer;
        const float * base = s.h_all_probs.data() + (size_t)l * per_layer;
        int rn = 0;
        if (!cache->stepModeAPool(l, nullptr, &rn))
            throw std::runtime_error("MTP verify: Mode A pool step failed");
        for (int i = 0; i + 1 < m; ++i) {
            if (!cache->stepModeAPoolHost(
                    l, base + (size_t)i * (size_t)n_exp, &rn))
                throw std::runtime_error("MTP verify: Mode A host step failed");
        }
        cache->applyModeAProbAggregate(l, base + (size_t)(m - 1) * (size_t)n_exp);
        ++pending_mode_a_layer;
    }
    if (pending_mode_a_layer >= cfg.n_layer) {
        pending_mode_a_k = 0;
        pending_mode_a_layer = 0;
    }
}

void Qwen4Engine::Impl::mtp_verify_mode_a_flush_pending() {
    if (pending_mode_a_k <= 0) return;
    const int n_layer = cfg.n_layer;
    if (pending_mode_a_layer < n_layer)
        mtp_verify_mode_a_apply_layer(n_layer - 1);
    pending_mode_a_k = 0;
    pending_mode_a_layer = 0;
}

void Qwen4Engine::Impl::mtp_verify_mode_a_prepare(int m) {
    if (!mtp_verify_scratch) throw std::runtime_error("MTP verify: scratch missing");
    if (pending_mode_a_k > 0) mtp_verify_mode_a_flush_pending();
    MtpVerifyScratch & s = *mtp_verify_scratch;
    auto * cache = runtime_->experts();
    if (!cache || !cache->modeAEnabled()) {
        pending_mode_a_k = 0;
        pending_mode_a_layer = 0;
        return;
    }
    const Qwen4Config & cfg = this->cfg;
    const int n_exp = cfg.n_experts;
    const size_t per_layer = (size_t)s.cap_m * (size_t)n_exp;
    {
        const GpuDownload req{s.h_all_probs.data(), s.b_all_probs,
                              (size_t)cfg.n_layer * per_layer * sizeof(float)};
        if (!chain->downloadSync(&req, 1))
            throw std::runtime_error("MTP verify: Mode A probs D2H failed");
    }
    pending_mode_a_k = m;
    pending_mode_a_layer = 0;
}

void Qwen4Engine::Impl::mtp_verify_mode_a_commit(int m) {
    mtp_verify_mode_a_prepare(m);
    mtp_verify_mode_a_flush_pending();
}


}  // namespace si
