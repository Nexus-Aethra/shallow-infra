// Shallow Infra gfx906 — fused dense shared-expert kernels.
//
// The previous wrapper issued six independent ops per MoE layer:
//   gate matmul, up matmul, swiglu, down matmul, shared_gate, scale_add.
// The dense down matmul used the generic row-per-warp GEMV and, for ff=512
// Q5_K, only 16 of 64 wave lanes were active (25% utilization).  This file
// fuses gate/up/SwiGLU and down/scale-add into two row-parallel launches,
// reusing the width-aware quant dot from the grouped MoE helpers so the dense
// down projection packs 4 output rows per 64-lane wave at ff=512.
#include "moe/gfx906_moe_shared_expert_abi.h"
#include "core/mi50_card_api.h"
#include "core/gfx906_quant_common.h"
#include "moe/gfx906_moe_grouped_helpers.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

using namespace siw1;

constexpr int kSharedWarps = 4;
constexpr int kSharedThreads = kSharedWarps * 64;
constexpr int kSharedGateRowsPerWarp = 2;
constexpr int kSharedGateRowsPerBlock = kSharedWarps * kSharedGateRowsPerWarp;

template <int KindGu>
__global__ void __launch_bounds__(kSharedThreads) moe_shared_gate_up_kernel(
    const float * __restrict__ x,
    const uint8_t * __restrict__ gate_weight,
    const uint8_t * __restrict__ up_weight,
    float * __restrict__ hidden_ff,
    int hidden,
    int ff,
    size_t rb_gu) {
    const int t = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const float * x_t = x + static_cast<size_t>(t) * hidden;
    float * out_ff = hidden_ff + static_cast<size_t>(t) * ff;
    const int row_base =
        (static_cast<int>(blockIdx.x) * kSharedWarps + warp_id) * kSharedGateRowsPerWarp;
#pragma unroll
    for (int i = 0; i < kSharedGateRowsPerWarp; ++i) {
        const int r = row_base + i;
        if (r >= ff) break;
        const uint8_t * grow = gate_weight + static_cast<size_t>(r) * rb_gu;
        const uint8_t * urow = up_weight + static_cast<size_t>(r) * rb_gu;
        float g = 0.0f;
        float u = 0.0f;
        if constexpr (KindGu == 1) {
            dot_quant_row_pair_q4k_lanes64(grow, urow, x_t, hidden, lane, g, u);
        } else {
            g = dot_quant_row_width<KindGu>(grow, x_t, hidden, lane, 64);
            u = dot_quant_row_width<KindGu>(urow, x_t, hidden, lane, 64);
        }
        g = warp_allreduce_sum(g);
        u = warp_allreduce_sum(u);
        if (lane == 0) {
            const float silu = g / (1.0f + expf(-g));
            out_ff[r] = silu * u;
        }
    }
}

template <int KindDown>
__global__ void __launch_bounds__(kSharedThreads) moe_shared_down_kernel(
    const uint8_t * __restrict__ down_weight,
    const float * __restrict__ hidden_ff,
    const float * __restrict__ shared_gate,
    float * __restrict__ out,
    int hidden,
    int ff,
    size_t rb_d,
    int row_width,
    int rows_per_wave) {
    const int t = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int sub_row = (rows_per_wave > 1) ? (lane / row_width) : 0;
    const int lane_in_row = (rows_per_wave > 1) ? (lane % row_width) : lane;
    const int row = (static_cast<int>(blockIdx.x) * kSharedWarps + warp_id) *
                        rows_per_wave + sub_row;
    const int row_clamped = row < hidden ? row : hidden - 1;
    const uint8_t * drow = down_weight + static_cast<size_t>(row_clamped) * rb_d;
    const float * h = hidden_ff + static_cast<size_t>(t) * ff;
    float d = dot_quant_row_width<KindDown>(drow, h, ff, lane_in_row, row_width);
    d = warp_allreduce_sum_width(d, row_width);
    if (lane_in_row == 0 && row < hidden) {
        out[static_cast<size_t>(t) * hidden + row_clamped] += d * shared_gate[t];
    }
}

using SharedLaunchFn = void (*)(hipStream_t, const SiGfxMoeSharedExpertArgs &,
                                size_t, size_t);

template <int KindGu, int KindDown>
void launch_shared_pair(hipStream_t stream, const SiGfxMoeSharedExpertArgs & a,
                        size_t rb_gu, size_t rb_d) {
    const dim3 gate_grid(
        (static_cast<unsigned>(a.ff) + kSharedGateRowsPerBlock - 1) /
            kSharedGateRowsPerBlock,
        static_cast<unsigned>(a.tokens));
    moe_shared_gate_up_kernel<KindGu><<<gate_grid, kSharedThreads, 0, stream>>>(
        a.x, static_cast<const uint8_t *>(a.gate_weight),
        static_cast<const uint8_t *>(a.up_weight), a.hidden_ff, a.hidden, a.ff, rb_gu);

    const int row_width = quant_row_width_for(KindDown, a.ff);
    const int rows_per_wave = 64 / row_width;
    const int rows_per_block = kSharedWarps * rows_per_wave;
    const dim3 down_grid(
        (static_cast<unsigned>(a.hidden) + rows_per_block - 1) / rows_per_block,
        static_cast<unsigned>(a.tokens));
    moe_shared_down_kernel<KindDown><<<down_grid, kSharedThreads, 0, stream>>>(
        static_cast<const uint8_t *>(a.down_weight), a.hidden_ff, a.shared_gate,
        a.out, a.hidden, a.ff, rb_d, row_width, rows_per_wave);
}

}  // namespace

extern "C" int si_hip_gfx906_moe_shared_expert_on_stream(
    void * stream_handle, const SiGfxMoeSharedExpertArgs * a) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream_handle == nullptr || a == nullptr) return -1001;
    if (!a->x || !a->gate_weight || !a->up_weight || !a->down_weight ||
        !a->shared_gate || !a->hidden_ff || !a->out) return -1001;
    if (a->tokens <= 0 || a->hidden <= 0 || a->ff <= 0) return -1002;
    const int kind_gu = kind_from_wtype(a->gate_w_type);
    const int kind_down = kind_from_wtype(a->down_w_type);
    if (kind_gu < 0 || kind_down < 0) return -1003;
    const size_t rb_gu = row_bytes_for_kind(kind_gu, a->hidden);
    const size_t rb_d = row_bytes_for_kind(kind_down, a->ff);
    if (rb_gu == 0 || rb_d == 0) return -1004;

    static const SharedLaunchFn table[4][4] = {
        {launch_shared_pair<0, 0>, launch_shared_pair<0, 1>, launch_shared_pair<0, 2>,
         launch_shared_pair<0, 3>},
        {launch_shared_pair<1, 0>, launch_shared_pair<1, 1>, launch_shared_pair<1, 2>,
         launch_shared_pair<1, 3>},
        {launch_shared_pair<2, 0>, launch_shared_pair<2, 1>, launch_shared_pair<2, 2>,
         launch_shared_pair<2, 3>},
        {launch_shared_pair<3, 0>, launch_shared_pair<3, 1>, launch_shared_pair<3, 2>,
         launch_shared_pair<3, 3>},
    };
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);
    table[kind_gu][kind_down](stream, *a, rb_gu, rb_d);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}