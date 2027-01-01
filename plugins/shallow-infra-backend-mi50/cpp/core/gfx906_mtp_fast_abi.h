// Shallow Infra gfx906 — MTP fast-path helper kernels and mapped-host plumbing.
//
// All entries take an opaque stream pointer and device/mapped-host pointers;
// none synchronize the stream or perform host<->device copies themselves.
// Shapes are runtime values (no model constants).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// dst[i] = src[i] for n floats.  src/dst may be device or mapped-host
// pointers (both are device-addressable on UVA systems).
int si_hip_gfx906_vec_copy_f32(void * stream, const float * src, float * dst, int n);

// MTP eh_prepare pack: for each stream c in [0, hc):
//   eh[c*2*hidden + 0..hidden)      = e_norm[0..hidden)
//   eh[c*2*hidden + hidden..2*hidden) = h_norm[c*hidden..(c+1)*hidden)
// e_norm may live in mapped host memory; eh and h_norm are device buffers.
int si_hip_gfx906_vec_mtp_pack_eh_f32(void * stream, const float * e_norm,
                                      const float * h_norm, float * eh,
                                      int hc, int hidden);

// K-only RMSNorm + partial NeoX RoPE for M contiguous tokens starting at pos0.
// Matches the k branch of si_hip_gfx906_qsa_attn_qk_preprocess bit-for-bit.
int si_hip_gfx906_qsa_k_preprocess_f32(void * stream, float * k,
                                       const float * k_norm_w, int M, int pos0,
                                       int n_kv_heads, int head_dim, int rope_dim,
                                       float rope_base, float eps);

#ifdef __cplusplus
}
#endif
