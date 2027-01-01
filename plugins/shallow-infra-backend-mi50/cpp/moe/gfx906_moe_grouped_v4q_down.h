// Shallow Infra gfx906 — bit-exact multi-lane-grouped MoE down kernel.
//
// Lanes=4: each lane handles two 16-byte qs slices (s = lir, lir + 4) with
// separate accumulators accA/accB.  After the K-block loop p = accA + accB
// reproduces the baseline off=4 shuffle step (l_lir + l_{lir+4}); the
// remaining off=2,1 shuffles over 4 lanes reproduce the baseline 8-lane
// reduction tree operand-for-operand, so outputs are bit-identical (bad=0).
// 256/Lanes = 64 rows per block amortize staging, prologue and shuffle cost.
#pragma once


namespace siw1_v4q {


template <int KindDown, int T, int MB, int Lanes>
__global__ void __launch_bounds__(kThreads, MB) moe_down_fast_v4q_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ assign_counts,
    const int32_t * __restrict__ assign_ends,
    const int32_t * __restrict__ active_experts,
    const int32_t * __restrict__ active_count,
    const float * __restrict__ token_weights,
    const int8_t * __restrict__ q_h,
    const int8_t * __restrict__ q_h_lo,
    const float * __restrict__ q_h_scale,
    const int32_t * __restrict__ q_h_sum,
    float * __restrict__ out,
    float * __restrict__ assign_out,
    const int32_t * __restrict__ assign_token,
    int n_slots, int n_experts, int hidden, int ff,
    size_t stride_d, size_t rb_d) {
    constexpr int NL = 8 / Lanes;
    constexpr int RowsBlock = 256 / Lanes;
    constexpr int RowsWarp = 64 / Lanes;
    const int expert = moe_v4q_active_expert(
        active_experts, active_count, n_experts, static_cast<int>(blockIdx.y));
    if (expert < 0) return;
    const int count = assign_counts[expert];
    if (count <= 0) return;
    const int end = assign_ends[expert];
    const int start = end - count;
    if (start < 0) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int warp_id = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int lir = lane & (Lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * RowsBlock + warp_id * RowsWarp +
                    (lane / Lanes);
    const int rc = row < hidden ? row : hidden - 1;
    const uint8_t * drow = down_slots + static_cast<size_t>(slot) * stride_d +
                           static_cast<size_t>(rc) * rb_d;

    extern __shared__ __align__(16) uint8_t sh_mem[];
    uint8_t * sh_hi = sh_mem;
    uint8_t * sh_lo = sh_mem + T * 256;
    float2 * sh_meta = reinterpret_cast<float2 *>(sh_mem + T * 512);

    const int nb = ff >> 8;

    for (int base = start; base < end; base += T) {
        const int tn = (end - base) < T ? (end - base) : T;
        const bool full = (tn == T);
        float acc[NL][T];
#pragma unroll
        for (int sl = 0; sl < NL; ++sl)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[sl][t] = 0.f;

        for (int b = 0; b < nb; ++b) {
            uint16_t hd = 0, hm = 0;
            uint32_t sw[3];
            uint4 qv, hv;
            int sca_i = 0, scb_i = 0;
            float dsc_a = 0.f, dsc_b = 0.f, ds0 = 0.f, nm0 = 0.f, ds1 = 0.f, nm1 = 0.f;

            v4q_stage_down<KindDown, T, 2>(q_h, q_h_lo, nullptr, q_h_scale, q_h_sum,
                                           base, tn, ff, b << 8, sh_hi, sh_lo,
                                           nullptr, sh_meta);
            __syncthreads();

#pragma unroll
            for (int sl = 0; sl < NL; ++sl) {
                const int s = lir + sl * Lanes;
                uint32_t wa[4], wb[4];
                if constexpr (KindDown == 2) {
                    const int chunk = s >> 1;
                    const int half = s & 1;
                    const BlockQ5K & blk =
                        reinterpret_cast<const BlockQ5K *>(drow)[b];
                    __builtin_memcpy(&hd, &blk.d, 2);
                    __builtin_memcpy(&hm, &blk.dmin, 2);
                    v4_read_scales12(blk.scales, sw);
                    __builtin_memcpy(&qv, blk.qs + chunk * 32 + half * 16, sizeof(uint4));
                    __builtin_memcpy(&hv, blk.qh + half * 16, sizeof(uint4));
                    const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
                    const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        v4q_unpack_pair<2>(qw[k], hw[k], chunk, wa[k], wb[k]);
                    const float d = fp16_to_f32(hd);
                    const float dmin = fp16_to_f32(hm);
                    float s0, m0, s1, m1;
                    v4_scale_min_words(sw, chunk * 2 + 0, s0, m0);
                    v4_scale_min_words(sw, chunk * 2 + 1, s1, m1);
                    ds0 = d * s0; nm0 = -(dmin * m0);
                    ds1 = d * s1; nm1 = -(dmin * m1);
                } else {
                    const int half6 = s >> 2;
                    const int c6 = s & 3;
                    const int ql_off = half6 * 64 + c6 * 16;
                    const int qh_off = half6 * 32 + (c6 & 1) * 16;
                    const int shA = (c6 >> 1) * 2;
                    const int shB = shA + 4;
                    const int sc_a = half6 * 8 + c6;
                    const int sc_b = sc_a + 4;
                    const BlockQ6K & blk =
                        reinterpret_cast<const BlockQ6K *>(drow)[b];
                    __builtin_memcpy(&hd, &blk.d, 2);
                    __builtin_memcpy(&qv, blk.ql + ql_off, sizeof(uint4));
                    __builtin_memcpy(&hv, blk.qh + qh_off, sizeof(uint4));
                    sca_i = static_cast<int>(blk.scales[sc_a]);
                    scb_i = static_cast<int>(blk.scales[sc_b]);
                    const uint32_t lw[4] = {qv.x, qv.y, qv.z, qv.w};
                    const uint32_t hwv[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t l = lw[i], h = hwv[i];
                        const uint32_t qa = (l & 0x0F0F0F0Fu) |
                                            (((h >> shA) & 0x03030303u) << 4);
                        const uint32_t qb = ((l >> 4) & 0x0F0F0F0Fu) |
                                            (((h >> shB) & 0x03030303u) << 4);
                        wa[i] = v4q_s8_q6(qa);
                        wb[i] = v4q_s8_q6(qb);
                    }
                    const float d = fp16_to_f32(hd);
                    dsc_a = d * static_cast<float>(sca_i);
                    dsc_b = d * static_cast<float>(scb_i);
                }
                const uint4 * sh_hi_b = reinterpret_cast<const uint4 *>(sh_hi) + s;
                const uint4 * sh_lo_b = reinterpret_cast<const uint4 *>(sh_lo) + s;
                const float2 * sh_meta_b = sh_meta + s;
                {
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if (full || t < tn) {
                            const uint4 qa = sh_hi_b[t * 16];
                            const uint4 qa2 = sh_lo_b[t * 16];
                            const uint4 qb = sh_hi_b[t * 16 + 8];
                            const uint4 qb2 = sh_lo_b[t * 16 + 8];
                            const float2 ma = sh_meta_b[t * 16];
                            const float2 mb = sh_meta_b[t * 16 + 8];
                            if constexpr (KindDown == 2) {
                                const int da = v4q_dot4_2s(wa, qa, qa2);
                                const int db = v4q_dot4_2s(wb, qb, qb2);
                                acc[sl][t] = fmaf(ds0 * ma.x, static_cast<float>(da), acc[sl][t]);
                                acc[sl][t] = fmaf(nm0 * ma.x, ma.y, acc[sl][t]);
                                acc[sl][t] = fmaf(ds1 * mb.x, static_cast<float>(db), acc[sl][t]);
                                acc[sl][t] = fmaf(nm1 * mb.x, mb.y, acc[sl][t]);
                            } else {
                                const int da = v4q_dot4_2s(wa, qa, qa2);
                                const int db = v4q_dot4_2s(wb, qb, qb2);
                                acc[sl][t] = fmaf(dsc_a * ma.x, static_cast<float>(da), acc[sl][t]);
                                acc[sl][t] = fmaf(dsc_b * mb.x, static_cast<float>(db), acc[sl][t]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        float red[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            // NL == 1 (Lanes 8): red = acc_lir; NL == 2 (Lanes 4): l_lir + l_{lir+4},
            // matching the baseline off=4 shuffle step order.
            red[t] = (NL == 1) ? acc[0][t] : (acc[0][t] + acc[1][t]);
        }
#pragma unroll
        for (int off = Lanes / 2; off > 0; off >>= 1) {
            float sg[T];
#pragma unroll
            for (int t = 0; t < T; ++t) sg[t] = __shfl_xor(red[t], off, Lanes);
#pragma unroll
            for (int t = 0; t < T; ++t) red[t] += sg[t];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < tn && lir == 0 && row < hidden) {
                const int pos = base + t;
                const float contrib = red[t] * token_weights[pos];
                if (assign_out) {
                    assign_out[static_cast<size_t>(pos) * hidden + row] = contrib;
                } else {
                    const int tok = assign_token ? assign_token[pos] : 0;
                    atomicAdd(out + static_cast<size_t>(tok) * hidden + row, contrib);
                }
            }
        }
    }
}


// Fast down launcher: bit-exact Lanes=4 variants.
//   TDn == 16: KD2 uses T16/MB2, KD3 uses T16/MB3.
//   TDn == 8 : T8/MB3 for both kinds (small launch windows).
// SI_MOE_V4Q_DN_LANES=0 disables the fast path (handled in v4q.h).
template <int KindDown, int TDn>
inline void launch_v4q_down_fast(hipStream_t stream,
                                 const SiGfxMoeGroupedArgs & a,
                                 size_t rb_d, float * assign_out) {
    const int n_assign = a.n_tokens * a.top_k;
    const unsigned n_experts = static_cast<unsigned>(
        (a.active_experts && a.active_count)
            ? (a.n_experts < n_assign ? a.n_experts : n_assign)
            : a.n_experts);
    const dim3 fg(static_cast<unsigned>((a.hidden + 63) / 64), n_experts);
    if constexpr (TDn == 16) {
        if constexpr (KindDown == 2) {
            moe_down_fast_v4q_kernel<2, 16, 2, 4><<<fg, kThreads, 16 * 640, stream>>>(
                static_cast<const uint8_t *>(a.down_slots), a.slot_map,
                a.assign_counts, a.assign_ends,
                a.active_experts, a.active_count, a.token_weights,
                a.q_h, a.q_h_lo, a.q_h_scale, a.q_h_sum,
                a.out, assign_out, a.assign_token,
                a.n_slots, a.n_experts, a.hidden, a.ff, a.slot_stride_down, rb_d);
        } else {
            moe_down_fast_v4q_kernel<3, 16, 3, 4><<<fg, kThreads, 16 * 640, stream>>>(
                static_cast<const uint8_t *>(a.down_slots), a.slot_map,
                a.assign_counts, a.assign_ends,
                a.active_experts, a.active_count, a.token_weights,
                a.q_h, a.q_h_lo, a.q_h_scale, a.q_h_sum,
                a.out, assign_out, a.assign_token,
                a.n_slots, a.n_experts, a.hidden, a.ff, a.slot_stride_down, rb_d);
        }
    } else {
        if constexpr (KindDown == 2) {
            moe_down_fast_v4q_kernel<2, 8, 3, 4><<<fg, kThreads, 8 * 640, stream>>>(
                static_cast<const uint8_t *>(a.down_slots), a.slot_map,
                a.assign_counts, a.assign_ends,
                a.active_experts, a.active_count, a.token_weights,
                a.q_h, a.q_h_lo, a.q_h_scale, a.q_h_sum,
                a.out, assign_out, a.assign_token,
                a.n_slots, a.n_experts, a.hidden, a.ff, a.slot_stride_down, rb_d);
        } else {
            moe_down_fast_v4q_kernel<3, 8, 3, 4><<<fg, kThreads, 8 * 640, stream>>>(
                static_cast<const uint8_t *>(a.down_slots), a.slot_map,
                a.assign_counts, a.assign_ends,
                a.active_experts, a.active_count, a.token_weights,
                a.q_h, a.q_h_lo, a.q_h_scale, a.q_h_sum,
                a.out, assign_out, a.assign_token,
                a.n_slots, a.n_experts, a.hidden, a.ff, a.slot_stride_down, rb_d);
        }
    }
}

}  // namespace siw1_v4q
