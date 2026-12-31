// C ABI for W3 hyper-connection (HC) device fusion kernels.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Prepare low-rank and inject vectors from a down/head-down projection result.
// li layout: [low_rank + hc] when has_inject != 0, otherwise [low_rank].
//   lo[i] = silu(li[i] * inv_hc)
//   inject[c] = li[low_rank + c] * inv_hc (has_inject != 0)
// When has_inject == 0 and inject != NULL, inject is zero-filled.
int si_hip_gfx906_hc_prepare_f32(
    void * stream, const float * li, float * lo, float * inject,
    int low_rank, int hc, float inv_hc, int has_inject);

// mixed[d] = mean_c(xn[c*hidden+d] * sigmoid(gate[c*hidden+d])).
int si_hip_gfx906_hc_mix_f32(
    void * stream, const float * xn, const float * gate, float * mixed,
    int hc, int hidden);

// res[c*hidden+d] += block[d] * (2 * sigmoid(inject[c])).
int si_hip_gfx906_hc_combine_f32(
    void * stream, float * res, const float * block, const float * inject,
    int hc, int hidden);

#ifdef __cplusplus
}
#endif
