#include "core/qwen4_impl.hpp"
#include "expert/expert_cache.hpp"
#include "mtp/qwen4_mtp_gpu.hpp"

namespace si {

Qwen4Engine::Qwen4Engine(const GgufModel & model, const Tokenizer & tok, int n_threads,
                         bool verbose, bool use_gpu, EngineRuntime * runtime)
    : impl_(new Impl(model, tok, n_threads, verbose, use_gpu, runtime)) {
}

Qwen4Engine::~Qwen4Engine() = default;

const Qwen4Config & Qwen4Engine::config() const { return impl_->cfg; }

void Qwen4Engine::reset() {
    // Explicit reset drops every cached prefix branch (branch-table KV refs
    // are released before the active session/page tables are torn down).
    impl_->prefix_cache_clear();
    if (impl_->runtime_ && impl_->runtime_->experts())
        impl_->runtime_->experts()->resetForNewGeneration();
    impl_->reset_state();
    // Host-side reset_state() clears the CPU mirrors, but the device KV page
    // tables and GDN/PLE/indexer session buffers live in SessionManager and
    // must be cleared too; otherwise a second generation in the same process
    // observes stale state from the previous request.
    if (impl_->runtime_ && impl_->runtime_->sessions() &&
        impl_->runtime_->sessionId() >= 0)
        impl_->runtime_->sessions()->resetSession(impl_->runtime_->sessionId());
}

void Qwen4Engine::prepare_request(const std::vector<int> & prompt_ids, bool for_mtp) {
    if (impl_->prefix_prepare_request(prompt_ids, for_mtp)) return;
    if (for_mtp && impl_->prefix_cache_enabled()) {
        // Fresh sequence without a matching prefix: preserve cached branches
        // (their KV pages stay pinned by branch tables) while resetting the
        // active session/model state.
        impl_->prefix_reset_for_fresh_request();
    } else {
        reset();
    }
}

const std::vector<float> & Qwen4Engine::forward(int token_id) { return impl_->forward(token_id); }

int Qwen4Engine::prefill_batch(const std::vector<int> & prompt_ids) {
    return impl_->prefill_batch_run(prompt_ids, static_cast<int>(prompt_ids.size()));
}

std::vector<int> Qwen4Engine::generate_greedy_mtp(const std::vector<int> & prompt_ids,
                                                  int max_tokens, int draft_d,
                                                  MtpStats * stats) {
    return impl_->generate_greedy_mtp(prompt_ids, max_tokens, draft_d, stats);
}

int Qwen4Engine::seq_len() const { return impl_->pos; }

std::string Qwen4Engine::expert_stats_json() const { return impl_->expert_stats_json(); }
std::string Qwen4Engine::qsa_stats_json() const { return impl_->qsa_stats_json(); }
std::string Qwen4Engine::gpu_chain_stats_json() const { return impl_->gpu_chain_stats_json(); }
std::string Qwen4Engine::mtp_gpu_stats_json() const {
    return impl_->mtp_gpu ? impl_->mtp_gpu->statsJson() : std::string("null");
}

void Qwen4Engine::set_expert_prediction(const ExpertPredictionMap & prediction) {
    impl_->set_external_prediction(prediction);
}

} // namespace si
