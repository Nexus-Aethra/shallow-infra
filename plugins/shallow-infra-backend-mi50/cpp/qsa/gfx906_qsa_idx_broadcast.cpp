// Shallow Infra gfx906 — broadcast row-0 QSA indexer cells to all M rows.
// Used by the approximate batched verify path: indexer selection runs once for
// the first candidate row and the selected cell list is shared by the others.
#include "core/mi50_card_api.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

__global__ void qsa_idx_broadcast_cells_kernel(
    int32_t * __restrict__ cells, int32_t * __restrict__ cells_count,
    int cells_stride, int M) {
    const int total = (M - 1) * cells_stride;
    for (int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         e < total; e += static_cast<int>(gridDim.x * blockDim.x)) {
        const int r = 1 + e / cells_stride;
        const int j = e % cells_stride;
        cells[static_cast<size_t>(r) * cells_stride + j] = cells[j];
    }
    if (blockIdx.x == 0 && threadIdx.x < static_cast<unsigned>(M - 1))
        cells_count[1 + threadIdx.x] = cells_count[0];
}

}  // namespace

extern "C" int si_hip_gfx906_qsa_idx_broadcast_cells(
    void * stream, int32_t * cells, int32_t * cells_count,
    int cells_stride, int M) {
    if (si_hip_gfx906_apply_device() != 0) return -1;
    if (!stream || !cells || !cells_count || cells_stride <= 0 || M < 2)
        return -1001;
    const int total = (M - 1) * cells_stride;
    int blocks = (total + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;
    qsa_idx_broadcast_cells_kernel<<<blocks, 256, 0,
                                     reinterpret_cast<hipStream_t>(stream)>>>(
        cells, cells_count, cells_stride, M);
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? 0 : -1000 - static_cast<int>(err);
}
