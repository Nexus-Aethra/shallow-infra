// Runtime MTP tuning knobs for the Qwen4 model plugin.
//
// Process-wide (one model plugin instance per process) configuration that can
// be changed between steps through si_model_qwen4_config_set() / the engine
// plugin config RPC.  Defaults are seeded once from the legacy environment
// variables so existing launch scripts keep working; runtime updates take
// precedence until the next explicit set.
#pragma once

#include <cstdint>

namespace si {

struct Qwen4TuningConfig {
    int32_t verify_share_experts = 0;  // 1: approx, broadcast row-0 MoE route
    int32_t verify_cell_reuse = 0;     // 1: approx, reuse QSA indexer cells
    int32_t seed_f16 = 0;              // 1: FP16 seed weight cache
    int32_t seed_bf16 = 1;             // 0: disable BF16 seed weight cache
    int32_t seed_threads = 8;          // host seed-pack OpenMP threads (1..64)
};

// Defaults captured at first use (environment variables applied).
Qwen4TuningConfig qwen4_tuning_defaults();
// Current effective values.
Qwen4TuningConfig qwen4_tuning_get();
// Apply sanitized values; bumps the generation counter only on change.
void qwen4_tuning_set(const Qwen4TuningConfig & cfg);
// Monotonic counter incremented whenever any knob changes.  Consumers that
// cache derived state (seed weight copies, captured graphs) compare against
// this to know when to rebuild.
uint32_t qwen4_tuning_generation();

}  // namespace si
