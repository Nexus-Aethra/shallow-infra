// Shallow Infra gfx906 — W1 fused grouped MoE expert GEMM.
//
// Two execution strategies share the same device-side routing contract
// (slot_map / token_experts / token_weights are device pointers):
//
//   1. Row-parallel path (used whenever the caller provides the small
//      intermediate h[assign][ff] scratch):
//        kernel A: gate/up matvec + SwiGLU, one warp per output row;
//        kernel B: down matvec + weighted atomic combine, one warp per row.
//      This mirrors the row-parallel grid used by llama.cpp mul_mat_id / fused
//      MoE kernels: decode top-k=8 produces hundreds of blocks instead of 8,
//      keeping all MI50 CUs busy and turning the grouped kernel from a single
//      block per assignment into a bandwidth-bound row sweep.
//
//   2. Legacy fused fallback (one block per assignment, h[ff] in LDS):
//      retained for callers that do not provide scratch (automation/unit-test
//      ABI compatibility) and for ff vectors too large for the scratch plan.
//
// Slot indirection (slot_map), invalid-slot skipping and the weighted combine
// are device-side.  Every launch is enqueued on the caller compute stream; the
// output zeroing is a stream-ordered memset before these kernels.

#include "gfx906_moe_grouped_abi.h"
#include "mi50_card_api.h"
#include "gfx906_quant_common.h"
#include "gfx906_moe_grouped_helpers.h"
#include "gfx906_moe_grouped_fast.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

using namespace siw1;

constexpr size_t kLdsBudgetBytes = 32u * 1024u;  // safe under gfx906 64 KiB LDS

// Row-parallel tuning: each warp owns a fixed number of contiguous rows.  A
// block therefore covers 8 (gate/up) / 16 (down) rows, giving ~500-1000 blocks
// for a decode token's top-8 assignments on a 60-CU gfx906.
constexpr int kGateRowsPerWarp = 2;
constexpr int kGateRowsPerBlock = kWarpsPerBlock * kGateRowsPerWarp;
constexpr int kDownRowsPerWarp = 4;
constexpr int kDownRowsPerBlock = kWarpsPerBlock * kDownRowsPerWarp;

// ---------------------------------------------------------------------------
// Legacy fused one-block-per-assignment kernel (fallback without scratch)
// ---------------------------------------------------------------------------
template <int KindGu, int KindDown>
__global__ void __launch_bounds__(kThreads) moe_grouped_fused_kernel(
    const uint8_t * __restrict__ gate_slots,
    const uint8_t * __restrict__ up_slots,
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ token_experts,
    const float * __restrict__ token_weights,
    const float * __restrict__ x,
    float * __restrict__ out,
    float * __restrict__ scratch,
    int n_tokens,
    int top_k,
    int n_slots,
    int n_experts,
    int hidden,
    int ff,
    size_t stride_gu,
    size_t stride_d,
    size_t rb_gu,
    size_t rb_d,
    int use_lds) {
    const int assign = static_cast<int>(blockIdx.x);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    constexpr int nwarps = kWarpsPerBlock;

    const int expert = token_experts[assign];
    if (expert < 0 || expert >= n_experts) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int t = assign / top_k;
    const float weight = token_weights[assign];
    const float * x_t = x + static_cast<size_t>(t) * hidden;
    float * out_t = out + static_cast<size_t>(t) * hidden;

    const uint8_t * gate_base = gate_slots + static_cast<size_t>(slot) * stride_gu;
    const uint8_t * up_base = up_slots + static_cast<size_t>(slot) * stride_gu;
    const uint8_t * down_base = down_slots + static_cast<size_t>(slot) * stride_d;

    extern __shared__ __align__(16) float sh_h[];
    float * hbuf = use_lds ? sh_h : (scratch + static_cast<size_t>(assign) * ff);

    // Phase 1: gate + up matvecs, fused SwiGLU into hbuf[ff].
    for (int r = warp_id; r < ff; r += nwarps) {
        const uint8_t * grow = gate_base + static_cast<size_t>(r) * rb_gu;
        const uint8_t * uraw = up_base + static_cast<size_t>(r) * rb_gu;
        float g = dot_quant_row<KindGu>(grow, x_t, hidden, lane);
        float u = dot_quant_row<KindGu>(uraw, x_t, hidden, lane);
        g = warp_allreduce_sum(g);
        u = warp_allreduce_sum(u);
        if (lane == 0) {
            const float silu = g / (1.0f + expf(-g));
            hbuf[r] = silu * u;
        }
    }
    __syncthreads();

    // Phase 2: down matvec and weighted atomic combine into out[t].
    for (int r = warp_id; r < hidden; r += nwarps) {
        const uint8_t * drow = down_base + static_cast<size_t>(r) * rb_d;
        float d = dot_quant_row<KindDown>(drow, hbuf, ff, lane);
        d = warp_allreduce_sum(d);
        if (lane == 0) {
            atomicAdd(out_t + r, d * weight);
        }
    }
}

// ---------------------------------------------------------------------------
// Row-parallel path: phase 1 gate/up/SwiGLU -> scratch h[assign][ff]
// ---------------------------------------------------------------------------
template <int KindGu>
__global__ void __launch_bounds__(kThreads) moe_grouped_gate_up_kernel(
    const uint8_t * __restrict__ gate_slots,
    const uint8_t * __restrict__ up_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ token_experts,
    const float * __restrict__ x,
    float * __restrict__ scratch,
    int n_tokens,
    int top_k,
    int n_slots,
    int n_experts,
    int hidden,
    int ff,
    size_t stride_gu,
    size_t rb_gu) {
    const int assign = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;

    const int expert = token_experts[assign];
    if (expert < 0 || expert >= n_experts) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int t = assign / top_k;
    const float * x_t = x + static_cast<size_t>(t) * hidden;
    const uint8_t * gate_base = gate_slots + static_cast<size_t>(slot) * stride_gu;
    const uint8_t * up_base = up_slots + static_cast<size_t>(slot) * stride_gu;
    float * hbuf = scratch + static_cast<size_t>(assign) * ff;

    const int row_base =
        (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * kGateRowsPerWarp;
#pragma unroll
    for (int i = 0; i < kGateRowsPerWarp; ++i) {
        const int r = row_base + i;
        if (r >= ff) break;
        const uint8_t * grow = gate_base + static_cast<size_t>(r) * rb_gu;
        const uint8_t * uraw = up_base + static_cast<size_t>(r) * rb_gu;
        float g = 0.0f;
        float u = 0.0f;
        if constexpr (KindGu == 1) {
            dot_quant_row_pair_q4k_lanes64(grow, uraw, x_t, hidden, lane, g, u);
        } else {
            g = dot_quant_row_width<KindGu>(grow, x_t, hidden, lane, 64);
            u = dot_quant_row_width<KindGu>(uraw, x_t, hidden, lane, 64);
        }
        g = warp_allreduce_sum(g);
        u = warp_allreduce_sum(u);
        if (lane == 0) {
            const float silu = g / (1.0f + expf(-g));
            hbuf[r] = silu * u;
        }
    }
}

// ---------------------------------------------------------------------------
// Row-parallel path: phase 2 down matvec + weighted atomic combine
// ---------------------------------------------------------------------------
template <int KindDown>
__global__ void __launch_bounds__(kThreads) moe_grouped_down_kernel(
    const uint8_t * __restrict__ down_slots,
    const int32_t * __restrict__ slot_map,
    const int32_t * __restrict__ token_experts,
    const float * __restrict__ token_weights,
    const float * __restrict__ scratch,
    float * __restrict__ out,
    int n_tokens,
    int top_k,
    int n_slots,
    int n_experts,
    int hidden,
    int ff,
    size_t stride_d,
    size_t rb_d,
    int row_width,
    int rows_per_wave) {
    const int assign = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;

    const int expert = token_experts[assign];
    if (expert < 0 || expert >= n_experts) return;
    const int slot = slot_map[expert];
    if (slot < 0 || slot >= n_slots) return;

    const int t = assign / top_k;
    const float weight = token_weights[assign];
    float * out_t = out + static_cast<size_t>(t) * hidden;
    const uint8_t * down_base = down_slots + static_cast<size_t>(slot) * stride_d;
    const float * hbuf = scratch + static_cast<size_t>(assign) * ff;

    const int sub_row = (rows_per_wave > 1) ? (lane / row_width) : 0;
    const int lane_in_row = (rows_per_wave > 1) ? (lane % row_width) : lane;
    const int row = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) *
                        rows_per_wave + sub_row;
    // Clamp out-of-range tail rows so every lane executes the same shuffle
    // sequence; only in-range rows perform the atomic combine.
    const int row_clamped = row < hidden ? row : hidden - 1;
    const uint8_t * drow = down_base + static_cast<size_t>(row_clamped) * rb_d;
    float d = dot_quant_row_width<KindDown>(drow, hbuf, ff, lane_in_row, row_width);
    d = warp_allreduce_sum_width(d, row_width);
    if (lane_in_row == 0 && row < hidden) {
        atomicAdd(out_t + row_clamped, d * weight);
    }
}

using LaunchFn = void (*)(hipStream_t, const SiGfxMoeGroupedArgs &, size_t, size_t,
                          size_t, int);
using LaunchRowFn = void (*)(hipStream_t, const SiGfxMoeGroupedArgs &, size_t, size_t);

template <int KindGu, int KindDown>
void launch_pair(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                 size_t rb_gu, size_t rb_d, size_t lds_bytes, int use_lds) {
    const int n_assign = a.n_tokens * a.top_k;
    float * scratch = static_cast<float *>(a.scratch);
    moe_grouped_fused_kernel<KindGu, KindDown><<<n_assign, kThreads, lds_bytes, stream>>>(
        static_cast<const uint8_t *>(a.gate_slots), static_cast<const uint8_t *>(a.up_slots),
        static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts, a.token_weights,
        a.x, a.out, scratch, a.n_tokens, a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
        a.slot_stride_gate_up, a.slot_stride_down, rb_gu, rb_d, use_lds);
}

template <int KindGu, int KindDown>
void launch_row_pair(hipStream_t stream, const SiGfxMoeGroupedArgs & a,
                     size_t rb_gu, size_t rb_d) {
    if (siw1_fast::launch_fast_pair<KindGu, KindDown>(stream, a, rb_gu, rb_d)) {
        return;
    }
    const int n_assign = a.n_tokens * a.top_k;
    const int row_width = quant_row_width_for(KindDown, a.ff);
    const int rows_per_wave = 64 / row_width;
    const dim3 gate_grid((static_cast<unsigned>(a.ff) + kGateRowsPerBlock - 1) /
                             kGateRowsPerBlock,
                         static_cast<unsigned>(n_assign));
    moe_grouped_gate_up_kernel<KindGu><<<gate_grid, kThreads, 0, stream>>>(
        static_cast<const uint8_t *>(a.gate_slots), static_cast<const uint8_t *>(a.up_slots),
        a.slot_map, a.token_experts, a.x, static_cast<float *>(a.scratch), a.n_tokens, a.top_k,
        a.n_slots, a.n_experts, a.hidden, a.ff, a.slot_stride_gate_up, rb_gu);

    const int rows_per_block = kWarpsPerBlock * rows_per_wave;
    const dim3 down_grid((static_cast<unsigned>(a.hidden) + rows_per_block - 1) /
                             static_cast<unsigned>(rows_per_block),
                         static_cast<unsigned>(n_assign));
    moe_grouped_down_kernel<KindDown><<<down_grid, kThreads, 0, stream>>>(
        static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts,
        a.token_weights, static_cast<const float *>(a.scratch), a.out, a.n_tokens, a.top_k,
        a.n_slots, a.n_experts, a.hidden, a.ff, a.slot_stride_down, rb_d, row_width,
        rows_per_wave);
}

inline int launch_kind(
    hipStream_t stream, int kind_gu, int kind_down, const SiGfxMoeGroupedArgs & a,
    size_t rb_gu, size_t rb_d, size_t lds_bytes, int use_lds, int row_parallel) {
    static const LaunchFn table[4][4] = {
        {launch_pair<0, 0>, launch_pair<0, 1>, launch_pair<0, 2>, launch_pair<0, 3>},
        {launch_pair<1, 0>, launch_pair<1, 1>, launch_pair<1, 2>, launch_pair<1, 3>},
        {launch_pair<2, 0>, launch_pair<2, 1>, launch_pair<2, 2>, launch_pair<2, 3>},
        {launch_pair<3, 0>, launch_pair<3, 1>, launch_pair<3, 2>, launch_pair<3, 3>},
    };
    static const LaunchRowFn row_table[4][4] = {
        {launch_row_pair<0, 0>, launch_row_pair<0, 1>, launch_row_pair<0, 2>,
         launch_row_pair<0, 3>},
        {launch_row_pair<1, 0>, launch_row_pair<1, 1>, launch_row_pair<1, 2>,
         launch_row_pair<1, 3>},
        {launch_row_pair<2, 0>, launch_row_pair<2, 1>, launch_row_pair<2, 2>,
         launch_row_pair<2, 3>},
        {launch_row_pair<3, 0>, launch_row_pair<3, 1>, launch_row_pair<3, 2>,
         launch_row_pair<3, 3>},
    };
    if (kind_gu < 0 || kind_gu > 3 || kind_down < 0 || kind_down > 3) return -1003;
    if (row_parallel) {
        row_table[kind_gu][kind_down](stream, a, rb_gu, rb_d);
    } else {
        table[kind_gu][kind_down](stream, a, rb_gu, rb_d, lds_bytes, use_lds);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_moe_grouped_on_stream(
    void * stream_handle, const SiGfxMoeGroupedArgs * a) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (stream_handle == nullptr || a == nullptr) return -1001;
    if (a->gate_slots == nullptr || a->up_slots == nullptr || a->down_slots == nullptr ||
        a->slot_map == nullptr || a->token_experts == nullptr || a->token_weights == nullptr ||
        a->x == nullptr || a->out == nullptr) {
        return -1001;
    }
    if (a->n_tokens <= 0 || a->top_k <= 0 || a->n_slots <= 0 || a->n_experts <= 0 ||
        a->hidden <= 0 || a->ff <= 0) {
        return -1002;
    }
    const int kind_gu = kind_from_wtype(a->w_type);
    const int kind_down = kind_from_wtype(a->down_w_type > 0 ? a->down_w_type : a->w_type);
    if (kind_gu < 0 || kind_down < 0) return -1003;

    // Layout validation: strides must equal the GGUF row-byte stride times the
    // matrix row count for the runtime hidden/ff dimensions.
    const size_t rb_gu = row_bytes_for_kind(kind_gu, a->hidden);
    const size_t rb_d = row_bytes_for_kind(kind_down, a->ff);
    if (rb_gu == 0 || rb_d == 0) return -1004;
    const size_t expect_gu = static_cast<size_t>(a->ff) * rb_gu;
    const size_t expect_d = static_cast<size_t>(a->hidden) * rb_d;
    if (a->slot_stride_gate_up != expect_gu || a->slot_stride_down != expect_d) return -1005;

    const size_t lds_bytes = static_cast<size_t>(a->ff) * sizeof(float);
    const size_t n_assign = static_cast<size_t>(a->n_tokens) * a->top_k;
    const size_t need = n_assign * lds_bytes;
    // The row-parallel path needs a tiny per-assignment h[ff] scratch buffer.
    // Without it (automation/unit tests using the legacy ABI), fall back to the
    // fused one-block-per-assignment kernel.
    const int row_parallel =
        (a->scratch != nullptr && a->scratch_bytes >= need) ? 1 : 0;

    int use_lds = 1;
    size_t launch_lds = 0;
    if (!row_parallel) {
        if (lds_bytes <= kLdsBudgetBytes) {
            launch_lds = lds_bytes;
        } else {
            use_lds = 0;
            if (a->scratch == nullptr || a->scratch_bytes < need) return -1006;
        }
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);

    // The accumulation output is zeroed by the engine layer through the
    // gfx906_memory C ABI (si_hip_gfx906_mem_memset) on the same compute
    // stream before this launch; these kernels only perform the atomic combine.
    return launch_kind(stream, kind_gu, kind_down, *a, rb_gu, rb_d, launch_lds,
                       use_lds, row_parallel);
}