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

    // Optional deterministic combine: when deterministic != 0 and assign_out
    // holds n_tokens*top_k*hidden floats, down kernels store each weighted
    // assignment into its own slice instead of atomicAdd into out, and a final
    // reduce kernel sums k=0..top_k-1 in fixed order into out (overwrite).
    float * assign_out;
    size_t assign_out_bytes;
    int deterministic;

    // Optional expert-sorted assignment metadata (engine-side GPU sort):
    //   token_experts/token_weights refer to sorted positions;
    //   assign_token[sorted_pos] gives the owning token index;
    //   assign_inverse[orig_pos] gives the sorted position of original (t,k);
    //   orig_token_experts is the original unsorted token_experts array.
    const int32_t * assign_token;
    const int32_t * assign_inverse;
    const int32_t * orig_token_experts;
    // Expert-sorted segment metadata (device): assign_counts[e] is the number
    // of sorted assignments routed to expert e and assign_ends[e] is the end
    // (start + count).  Optional; when null the backend falls back to the
    // per-assignment row-parallel kernels.
    const int32_t * assign_counts;
    const int32_t * assign_ends;
    int sorted_assign;
    // Optional compact active-expert list (device) built by the counting sort:
    // active_experts[0..*active_count) are the experts with assign_counts>0.
    // Kernels launch grid.y = min(n_experts, n_tokens*top_k) and map blockIdx.y
    // through this list, avoiding the mostly-empty expert grid for small verify
    // batches (n_tokens <= 4).  Null falls back to direct expert-id indexing.
    const int32_t * active_experts;
    const int32_t * active_count;

    // Optional int8-quantized activation scratch for the V4q sdot4 kernels
    // (enabled by default; SI_MOE_V4Q=0 disables V4q).  Device pointers supplied by the engine:
    //   q_x: n_tokens*hidden int8 (q_hi stage)
    //   q_x_lo: 2*n_tokens*hidden int8 (q_mid stage, then q_lo stage)
    //   q_x_scale/q_x_sum: n_tokens*(hidden/16)
    //   q_h: n_tokens*top_k*ff int8; q_h_lo: 2*n_tokens*top_k*ff int8;
    //   q_h_scale/q_h_sum: n_tokens*top_k*(ff/16)
    // Each activation row is quantized per 16-element block to a three-stage
    // base-128 int8 decomposition (fp32 scale + int32 combined block sum).
    // Null pointers disable V4q.
    int8_t * q_x;
    int8_t * q_x_lo;
    float * q_x_scale;
    int32_t * q_x_sum;
    int8_t * q_h;
    int8_t * q_h_lo;
    float * q_h_scale;
    int32_t * q_h_sum;

    // Transformer layer index (set by the engine) for per-layer tuning masks;
    // -1 means unknown and falls back to the unmasked behavior.
    int layer;
} SiGfxMoeGroupedArgs;

int si_hip_gfx906_moe_grouped_on_stream(void * stream, const SiGfxMoeGroupedArgs * args);

// Counting-sort (token,top_k) assignments by expert id on the stream.
int si_hip_gfx906_moe_group_sort_on_stream(
    void * stream, const int32_t * token_experts, const float * token_weights,
    int n_tokens, int top_k, int n_experts,
    int32_t * sorted_experts, int32_t * sorted_token, float * sorted_weights,
    int32_t * inverse, int32_t * counts, int32_t * offsets);

// Same counting sort plus a compact active-expert list/count written on the
// same stream (active_experts has capacity n_experts, active_count is 1 int).
int si_hip_gfx906_moe_group_sort_active_on_stream(
    void * stream, const int32_t * token_experts, const float * token_weights,
    int n_tokens, int top_k, int n_experts,
    int32_t * sorted_experts, int32_t * sorted_token, float * sorted_weights,
    int32_t * inverse, int32_t * counts, int32_t * offsets,
    int32_t * active_experts, int32_t * active_count);

#ifdef __cplusplus
}
#endif
