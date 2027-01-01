#include "core/qwen4_impl.hpp"

namespace si {

bool Qwen4Engine::Impl::ensure_prefill_prob_state() {
    if (!prefill_prob_state.empty()) return true;
    if (!gpu || cfg.n_layer <= 0 || cfg.n_experts <= 0) return false;
    const size_t per = static_cast<size_t>(cfg.n_experts) * sizeof(float);
    const size_t stride = (per + 255u) & ~size_t(255u);
    const size_t total = stride * static_cast<size_t>(cfg.n_layer);
    void * slab = gpu_alloc(gpu, total);
    if (!slab) return false;
    gpu_owned.emplace_back(slab, total);
    prefill_prob_state.resize(static_cast<size_t>(cfg.n_layer), nullptr);
    for (int il = 0; il < cfg.n_layer; ++il) {
        prefill_prob_state[static_cast<size_t>(il)] =
            reinterpret_cast<float *>(static_cast<uint8_t *>(slab) +
                                      static_cast<size_t>(il) * stride);
    }
    return true;
}

}  // namespace si
