// Lifecycle / support / output-fetch helpers for the batched MTP verify
// primitive, split out of qwen4_mtp_verify.cpp to keep both translation units
// under the line budget.
#include "core/qwen4_impl.hpp"
#include "mtp/qwen4_mtp_verify_internal.hpp"

#include "expert/expert_cache.hpp"
#include "gpu/gpu.hpp"
#include "gpu/gpu_runner.hpp"
#include "runtime/qwen4_graph.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace si {

bool Qwen4Engine::Impl::mtp_verify_batch_supported() const {
    if (mtp_verify_disabled) return false;
    if (!use_gpu || !gpu || !runtime_ || !chain || dump_enabled) return false;
    if (!device_activation_enabled()) return false;
    if (!runtime_->sessions() || runtime_->sessionId() < 0) return false;
    auto * cache = runtime_->experts();
    if (!cache) return false;
    if (cache->modeAEnabled()) {
        static const int warmup = [] {
            const char * v = std::getenv("SI_W5_MODE_A_WARMUP");
            return v ? std::max(1, std::atoi(v)) : 16;
        }();
        // Before the Mode A warmup the resident pool map is not yet the
        // canonical frozen map used by batched routing; keep the legacy
        // single-token verify path for those early tokens.
        if (moe_mode_a_seq <= (uint64_t)warmup) return false;
    }
    if (!mtp.ok || !tok_embd || !output_weight || !head_norm || !head_down || !head_up)
        return false;
    return true;
}

void Qwen4Engine::Impl::mtp_verify_release() {
    if (!mtp_verify_scratch) return;
    // Captured verify graphs reference scratch pointers; drop them first.
    qwen4_graph_reset(*this);
    mtp_verify_scratch->release();
    delete mtp_verify_scratch;
    mtp_verify_scratch = nullptr;
}

void Qwen4Engine::Impl::mtp_verify_fetch_outputs(
        int m, std::vector<float> & last_logits,
        std::vector<std::vector<float>> & residuals, bool fetch_logits) {
    if (!mtp_verify_scratch || m <= 0 || m > mtp_verify_scratch->cap_m)
        throw std::runtime_error("MTP verify: output fetch without scratch");
    MtpVerifyScratch & s = *mtp_verify_scratch;
    if (fetch_logits) {
        const GpuDownload reqs[2] = {
            {s.h_logits.data(),
             s.b_head_logits + (size_t)(m - 1) * (size_t)s.vocab,
             (size_t)s.vocab * sizeof(float)},
            {s.h_res.data(), s.b_res, (size_t)m * (size_t)s.hc_dim * sizeof(float)},
        };
        if (!chain->downloadSync(reqs, 2))
            throw std::runtime_error("MTP verify: outputs D2H failed");
        last_logits = s.h_logits;
    } else {
        const GpuDownload req{s.h_res.data(), s.b_res,
                              (size_t)m * (size_t)s.hc_dim * sizeof(float)};
        if (!chain->downloadSync(&req, 1))
            throw std::runtime_error("MTP verify: residual D2H failed");
        last_logits.clear();
    }
    residuals.assign((size_t)m, {});
    for (int i = 0; i < m; ++i)
        residuals[(size_t)i].assign(
            s.h_res.begin() + (size_t)i * s.hc_dim,
            s.h_res.begin() + (size_t)(i + 1) * s.hc_dim);
}

void Qwen4Engine::Impl::mtp_verify_run(
        const std::vector<int> & tokens, int pos0, std::vector<int> & out_ids,
        std::vector<float> * out_last_logits,
        std::vector<std::vector<float>> * out_residuals,
        bool update_mode_a_pool,
        const std::vector<int> * expected_drafts) {
    mtp_verify_run_batch(MtpVerifyBatchDesc::chain(tokens, pos0), pos0,
                         out_ids, out_last_logits, out_residuals,
                         update_mode_a_pool, expected_drafts);
}

}  // namespace si
