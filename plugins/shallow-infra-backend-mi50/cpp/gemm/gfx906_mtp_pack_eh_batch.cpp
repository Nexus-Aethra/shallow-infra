// Shallow Infra gfx906 — batched MTP seed eh_proj input packing on device.
//
// eh layout: [n][hc][2*hidden], row (i,c) = [en[i][0..H), hn[i*hc+c][0..H)).
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__global__ void mtp_pack_eh_batch_kernel(
    const float * __restrict__ en, const float * __restrict__ hn,
    float * __restrict__ eh, int total4, int h4, int hc) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx >= total4) return;
    const int d4 = idx % h4;
    const int row = idx / h4;
    const int i = row / hc;
    const float4 e = reinterpret_cast<const float4 *>(en)[i * h4 + d4];
    const float4 h = reinterpret_cast<const float4 *>(hn)[row * h4 + d4];
    float * dst = eh + static_cast<size_t>(row) * 2 * static_cast<size_t>(h4) * 4;
    reinterpret_cast<float4 *>(dst)[d4] = e;
    reinterpret_cast<float4 *>(dst + static_cast<size_t>(h4) * 4)[d4] = h;
}

}  // namespace

extern "C" int si_hip_gfx906_vec_mtp_pack_eh_batch_f32(
    void * stream, const float * en, const float * hn, float * eh, int n,
    int hc, int hidden) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !en || !hn || !eh || n <= 0 || hc <= 0 || hidden <= 0)
        return -1001;
    if ((hidden & 3) != 0) return -1002;
    if (((reinterpret_cast<uintptr_t>(en) |
          reinterpret_cast<uintptr_t>(hn) |
          reinterpret_cast<uintptr_t>(eh)) & 15u) != 0)
        return -1003;
    const int h4 = hidden >> 2;
    const int total4 = n * hc * h4;
    const unsigned blocks = static_cast<unsigned>((total4 + 255) / 256);
    mtp_pack_eh_batch_kernel<<<blocks, 256, 0,
                               reinterpret_cast<hipStream_t>(stream)>>>(
        en, hn, eh, total4, h4, hc);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
