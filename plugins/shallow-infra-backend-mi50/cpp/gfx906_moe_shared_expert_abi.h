// Shallow Infra gfx906 — fused dense shared-expert MoE C ABI.
//
// Computes, for each token t:
//   h[ff]        = SwiGLU(gate_w . x[t], up_w . x[t])
//   out[t]      += shared_gate[t] * (down_w . h)
// The separate shared_gate scalar (sigmoid(x[t] . gate_inp)) is produced by
// si_hip_gfx906_moe_shared_gate_f32 on the same stream before this launch.
//
// All operations are stream-ordered and asynchronous; no host sync is issued.
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SiGfxMoeSharedExpertArgs {
    const float * x;            // [tokens, hidden]
    const void * gate_weight;   // [ff, hidden] quantized row-major
    const void * up_weight;     // [ff, hidden] quantized row-major
    const void * down_weight;   // [hidden, ff] quantized row-major
    const float * shared_gate;  // [tokens] sigmoid gate scalar from gate_inp
    float * hidden_ff;          // [tokens, ff] scratch written by this call
    float * out;                // [tokens, hidden] accumulated in place

    int gate_w_type;  // 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K (gate/up same)
    int down_w_type;

    int tokens;
    int hidden;
    int ff;
} SiGfxMoeSharedExpertArgs;

int si_hip_gfx906_moe_shared_expert_on_stream(
    void * stream, const SiGfxMoeSharedExpertArgs * args);

#ifdef __cplusplus
}
#endif