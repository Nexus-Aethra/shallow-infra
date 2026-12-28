// Shallow Infra gfx906 — W1 grouped MoE expert GEMM C ABI.
//
// Slot pool layout (see engine/gpu.hpp GpuMoeGroupedArgs):
//   gate/up pools: n_slots back-to-back slots, each `ff` rows x `hidden` cols
//                  in GGUF quant layout; slot s byte offset = s*stride_gu.
//   down pool:     n_slots slots, each `hidden` rows x `ff` cols;
//                  slot s byte offset = s*stride_down.
//
// Routing arrays are device pointers:
//   slot_map[n_experts]            : slot index or -1 (absent -> skip)
//   token_experts[n_tokens*top_k]  : expert id per (token, rank)
//   token_weights[n_tokens*top_k]   : normalized routing weight
//
// For every (t,k) with a resident slot the kernel computes, on `stream`:
//   g = gate_slot . x[t]; u = up_slot . x[t]; h = silu(g) * u;
//   out[t] += w[t,k] * (down_slot . h)
// The caller must zero `out` (e.g. si_hip_gfx906_mem_memset on the same stream)
// before this launch; the kernel only performs the atomic combine.
// The launch is fully asynchronous; no host/device sync is performed.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SiGfxMoeGroupedArgs {
    const void * gate_slots;
    const void * up_slots;
    const void * down_slots;
    const int32_t * slot_map;
    const int32_t * token_experts;
    const float * token_weights;

    int w_type;  // gate/up: 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K
    int down_w_type; // zero/equal means same as w_type; supports mixed Q4_K/Q5_K
    int n_tokens;
    int top_k;
    int n_slots;
    int n_experts;
    int hidden;
    int ff;

    size_t slot_stride_gate_up;
    size_t slot_stride_down;

    const float * x;
    float * out;

    // Optional per-assignment global scratch used only when ff*4 exceeds the
    // per-block shared-memory budget.  Must hold n_tokens*top_k*ff floats.
    // Nullptr means the kernel uses dynamic shared memory.
    void * scratch;
    size_t scratch_bytes;
} SiGfxMoeGroupedArgs;

int si_hip_gfx906_moe_grouped_on_stream(void * stream, const SiGfxMoeGroupedArgs * args);

#ifdef __cplusplus
}
#endif
