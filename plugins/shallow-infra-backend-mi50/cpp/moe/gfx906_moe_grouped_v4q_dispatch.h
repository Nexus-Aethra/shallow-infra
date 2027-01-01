// Shared active-expert resolution and dispatch helpers for V4q grouped MoE.
#pragma once

#include "moe/gfx906_moe_grouped_abi.h"

#include <cstdint>
#include <cstdlib>

namespace siw1 {

// Maps blockIdx.y to an expert id through the compact active list when
// present (grid.y = min(n_experts, n_assign)); returns -1 for inactive slots.
__device__ __forceinline__ int moe_v4q_active_expert(
    const int32_t * active_experts, const int32_t * active_count,
    int n_experts, int by) {
    int expert = by;
    if (active_experts) {
        if (by >= *active_count) return -1;
        expert = active_experts[by];
    }
    if (expert < 0 || expert >= n_experts) return -1;
    return expert;
}

}  // namespace siw1

namespace siw1_v4q {

inline int v4q_env_int(const char * name, int def) {
    const char * e = getenv(name);
    if (!e || !e[0]) return def;
    return atoi(e);
}

inline bool v4q_enabled(const SiGfxMoeGroupedArgs & a) {
    static const int mode = []() -> int {
        const char * e = getenv("SI_MOE_V4Q");
        return (e != nullptr && e[0] == '0') ? 0 : 1;
    }();
    if (!mode) return false;
    if (!a.q_x || !a.q_x_lo || !a.q_x_scale || !a.q_x_sum ||
        !a.q_h || !a.q_h_lo || !a.q_h_scale || !a.q_h_sum)
        return false;
    if ((a.hidden % 512) != 0 || (a.ff % 256) != 0) return false;
    return true;
}

}  // namespace siw1_v4q
