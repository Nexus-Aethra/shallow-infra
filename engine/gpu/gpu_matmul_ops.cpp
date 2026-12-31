// Shallow Infra — W1 DeviceBackend matmul op wrapper (gpu.hpp contract).
//
// This translation unit is compiled by plain g++ (no HIP headers): it validates
// the runtime shape/dtype, derives the GGUF row stride with engine/quant.hpp,
// and dispatches to the stream-aware C ABI in the gfx906 helper library.
//
// Hard rules (GPU_WORK_CONVENTIONS §1.4):
//   * device pointers only; no implicit H2D/D2H and no host synchronization;
//   * every kernel is enqueued on gpu_compute_stream(h);
//   * all dims/strides are runtime parameters — no model-specific constants;
//   * validation or launch failure returns false without throwing.
#include "gpu/gpu.hpp"

#include "model/quant.hpp"
#include "gemm/gfx906_gemm_abi.h"
#include "gemm/gfx906_prefill_bf16_gemm.h"

#include <cstddef>
#include <cstdlib>

namespace si {

// Defined in gpu_hip.cpp (GpuHandle is private to that translation unit).
void gpu_w1_note_compute_enqueue(GpuHandle * h);

namespace {

bool is_float_type(int w_type) {
    return w_type == 0 || w_type == 1 || w_type == 30;  // F32 / F16 / BF16
}

bool is_quant_type(int w_type) {
    return w_type == 8 || w_type == 12 || w_type == 13 || w_type == 14;  // Q8_0/Q4_K/Q5_K/Q6_K
}

}  // namespace

bool gpu_matmul(GpuHandle * h, const void * w_dev, int w_type, int rows, int cols,
                int m, const float * x_dev, float * y_dev) {
    if (!h || w_dev == nullptr || x_dev == nullptr || y_dev == nullptr) return false;
    if (rows <= 0 || cols <= 0 || m <= 0) return false;
    if (!is_float_type(w_type) && !is_quant_type(w_type)) return false;

    // type_row_bytes also enforces GGUF block alignment: Q8_0 needs cols%32==0
    // and Q4_K/Q5_K/Q6_K need cols%256==0; it throws otherwise.
    size_t row_bytes = 0;
    try {
        row_bytes = type_row_bytes(static_cast<GgufType>(w_type), static_cast<size_t>(cols));
    } catch (...) {
        return false;
    }
    if (row_bytes == 0) return false;

    void * stream = gpu_compute_stream(h);
    if (stream == nullptr) return false;

    int rc = -1;
    if (is_float_type(w_type)) {
        if (w_type == 30 && m > 1) {
            static const bool bf16_gemm_on = [] {
                const char * e = std::getenv("SI_PREFILL_BF16_GEMM");
                return !(e && e[0] == '0');
            }();
            if (bf16_gemm_on) {
                rc = si_hip_gfx906_prefill_bf16_gemm_on_stream(
                    stream, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
            }
            if (rc != 0)
                rc = si_hip_gfx906_fgemm_on_stream(
                    stream, w_type, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
        } else {
            rc = si_hip_gfx906_fgemm_on_stream(
                stream, w_type, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
        }
    } else if (m == 1) {
        // Dedicated decode GEMV path (validated warp mapping).
        rc = si_hip_gfx906_qgemv_on_stream(
            stream, w_type, w_dev, x_dev, y_dev, rows, cols, row_bytes);
    } else {
        // Token-tiled GEMM for prefill / MTP-verify batches.
        rc = si_hip_gfx906_qgemm_on_stream(
            stream, w_type, w_dev, x_dev, y_dev, rows, cols, m, row_bytes);
    }
    if (rc != 0) return false;

    gpu_w1_note_compute_enqueue(h);
    return true;
}

}  // namespace si
