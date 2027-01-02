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


int Qwen4Engine::Impl::prefill_plan_grid(int start_pos, int n_prompt, int chunk_cap,
                                         int * warm_out, int * end_batch_out) {
    if (!warm_out || !end_batch_out || chunk_cap <= 0) return -1;
    const int end_batch = n_prompt - 1;
    int warm = prefill_warm;
    if (start_pos == 0) {
        static const int mode_a_warmup = [] {
            const char * e = std::getenv("SI_W5_MODE_A_WARMUP");
            return e ? std::max(1, std::atoi(e)) : 16;
        }();
        int w_need = 0;
        if (moe_mode_a_seq <= static_cast<uint64_t>(mode_a_warmup))
            w_need = mode_a_warmup - static_cast<int>(moe_mode_a_seq) + 1;
        bool temps_ready = true;
        for (int il = 0; il < cfg.n_layer; ++il) {
            const LayerW & L = layers[(size_t)il];
            if (L.recr) {
                const GdnDeviceState & gds = gdn_dev[(size_t)L.gdn_idx];
                if (!gds.ready || !gds.state) { temps_ready = false; break; }
            } else if (!qsa_dev[(size_t)L.qsa_idx].ready) {
                temps_ready = false;
                break;
            }
        }
        if (!temps_ready) w_need = std::max(w_need, 2);
        w_need = std::max(w_need, 1);  // ensure fresh device states this session
        warm = prefill_staged_active() ? prefill_warm
                                       : std::max(w_need, prefill_warm);
        if (warm < 0 || warm >= end_batch - 4) return -1;
    } else {
        if (!prefill_staged_active() || prefill_warm < 0 ||
            start_pos < prefill_warm ||
            ((start_pos - prefill_warm) % chunk_cap) != 0 ||
            start_pos > end_batch)
            return -1;
    }
    *warm_out = warm;
    *end_batch_out = end_batch;
    return 0;
}

}  // namespace si
