// Shallow Infra gfx906 — W1 fused grouped MoE expert GEMM.
//
// One thread block handles one (token, top-k rank) assignment and performs the
// whole expert FFN for the mapped resident slot:
//   phase 1: gate/up matvecs over x[t] -> h[ff] = silu(gate) * up
//   phase 2: down matvec over h[ff] -> atomic accumulation into out[t]
//
// The h[ff] vector lives in dynamic shared memory for the common case (ff is
// small); a per-block global scratch region is used as a generic fallback for
// very large ff.  Slot indirection (slot_map), invalid-slot skipping and the
// weighted combine are all device-side.  Every launch is enqueued on the
// caller compute stream; the output zeroing is a stream-ordered memset.

#include "gfx906_moe_grouped_abi.h"
#include "gfx906_quant_common.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

using namespace siw1;

constexpr size_t kLdsBudgetBytes = 32u * 1024u;  // safe under gfx906 64 KiB LDS

template <int Kind>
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
        float g = dot_quant_row<Kind>(grow, x_t, hidden, lane);
        float u = dot_quant_row<Kind>(uraw, x_t, hidden, lane);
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
        float d = dot_quant_row<Kind>(drow, hbuf, ff, lane);
        d = warp_allreduce_sum(d);
        if (lane == 0) {
            atomicAdd(out_t + r, d * weight);
        }
    }
}

inline int launch_kind(
    hipStream_t stream, int kind, const SiGfxMoeGroupedArgs & a,
    size_t rb_gu, size_t rb_d, size_t lds_bytes, int use_lds) {
    const int n_assign = a.n_tokens * a.top_k;
    float * scratch = static_cast<float *>(a.scratch);
    switch (kind) {
        case 0:
            moe_grouped_fused_kernel<0><<<n_assign, kThreads, lds_bytes, stream>>>(
                static_cast<const uint8_t *>(a.gate_slots), static_cast<const uint8_t *>(a.up_slots),
                static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts, a.token_weights,
                a.x, a.out, scratch, a.n_tokens, a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_gate_up, a.slot_stride_down, rb_gu, rb_d, use_lds);
            break;
        case 1:
            moe_grouped_fused_kernel<1><<<n_assign, kThreads, lds_bytes, stream>>>(
                static_cast<const uint8_t *>(a.gate_slots), static_cast<const uint8_t *>(a.up_slots),
                static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts, a.token_weights,
                a.x, a.out, scratch, a.n_tokens, a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_gate_up, a.slot_stride_down, rb_gu, rb_d, use_lds);
            break;
        case 2:
            moe_grouped_fused_kernel<2><<<n_assign, kThreads, lds_bytes, stream>>>(
                static_cast<const uint8_t *>(a.gate_slots), static_cast<const uint8_t *>(a.up_slots),
                static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts, a.token_weights,
                a.x, a.out, scratch, a.n_tokens, a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_gate_up, a.slot_stride_down, rb_gu, rb_d, use_lds);
            break;
        case 3:
            moe_grouped_fused_kernel<3><<<n_assign, kThreads, lds_bytes, stream>>>(
                static_cast<const uint8_t *>(a.gate_slots), static_cast<const uint8_t *>(a.up_slots),
                static_cast<const uint8_t *>(a.down_slots), a.slot_map, a.token_experts, a.token_weights,
                a.x, a.out, scratch, a.n_tokens, a.top_k, a.n_slots, a.n_experts, a.hidden, a.ff,
                a.slot_stride_gate_up, a.slot_stride_down, rb_gu, rb_d, use_lds);
            break;
        default:
            return -1003;
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}

}  // namespace

extern "C" int si_hip_gfx906_moe_grouped_on_stream(
    void * stream_handle, const SiGfxMoeGroupedArgs * a) {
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
    const int kind = kind_from_wtype(a->w_type);
    if (kind < 0) return -1003;

    // Layout validation: strides must equal the GGUF row-byte stride times the
    // matrix row count for the runtime hidden/ff dimensions.
    const size_t rb_gu = row_bytes_for_kind(kind, a->hidden);
    const size_t rb_d = row_bytes_for_kind(kind, a->ff);
    if (rb_gu == 0 || rb_d == 0) return -1004;
    const size_t expect_gu = static_cast<size_t>(a->ff) * rb_gu;
    const size_t expect_d = static_cast<size_t>(a->hidden) * rb_d;
    if (a->slot_stride_gate_up != expect_gu || a->slot_stride_down != expect_d) return -1005;

    const size_t lds_bytes = static_cast<size_t>(a->ff) * sizeof(float);
    int use_lds = 1;
    size_t launch_lds = 0;
    if (lds_bytes <= kLdsBudgetBytes) {
        launch_lds = lds_bytes;
    } else {
        use_lds = 0;
        const size_t n_assign = static_cast<size_t>(a->n_tokens) * a->top_k;
        const size_t need = n_assign * lds_bytes;
        if (a->scratch == nullptr || a->scratch_bytes < need) return -1006;
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_handle);

    // Zero the accumulation output on the same stream before the atomics.
    const size_t out_bytes = static_cast<size_t>(a->n_tokens) * a->hidden * sizeof(float);
    hipError_t err = hipMemsetAsync(a->out, 0, out_bytes, stream);
    if (err != hipSuccess) return -1000 - static_cast<int>(err);

    return launch_kind(stream, kind, *a, rb_gu, rb_d, launch_lds, use_lds);
}
