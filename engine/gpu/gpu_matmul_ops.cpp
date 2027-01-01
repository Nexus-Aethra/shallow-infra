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
#include "gemm/gfx906_qgemm_smallm.h"
#include "gemm/gfx906_qgemm_q6k_smallm.h"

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

bool gpu_matmul_smallm_batch_supported(int w_type, int rows, int cols, int m) {
    if (m < 2 || m > 4) return false;
    if (w_type == 8)
        return si_hip_gfx906_qgemm_smallm_q8_shape_ok(rows, cols, m);
    if (w_type == 14)
        return si_hip_gfx906_qgemm_smallm_q6k_shape_ok(rows, cols, m);
    return false;
}

bool gpu_matmul_2d(GpuHandle * h, const void * w_dev, int w_type,
                   const GpuGemm2DView & view) {
    if (!h || !w_dev || !view.x || !view.y) return false;
    if (view.m <= 0 || view.cols <= 0 || view.out_rows <= 0) return false;
    if (!is_float_type(w_type) && !is_quant_type(w_type)) return false;
    const size_t x_stride = view.x_row_stride ? view.x_row_stride
                                              : static_cast<size_t>(view.cols);
    const size_t y_stride = view.y_row_stride ? view.y_row_stride
                                              : static_cast<size_t>(view.out_rows);
    if (x_stride < static_cast<size_t>(view.cols) ||
        y_stride < static_cast<size_t>(view.out_rows))
        return false;
    for (int i = 0; i < view.m; ++i) {
        if (view.rows && (view.rows[i].parent < -1 || view.rows[i].parent >= view.m))
            return false;
    }
    if (view.attn_mask && view.mask_stride < view.m) return false;

    // Dense row-major views keep the canonical dispatch (small-M kernels,
    // prefill tiles, GEMV); 2D metadata does not alter per-row arithmetic.
    if (x_stride == static_cast<size_t>(view.cols) &&
        y_stride == static_cast<size_t>(view.out_rows)) {
        return gpu_matmul(h, w_dev, w_type, view.out_rows, view.cols, view.m,
                          view.x, view.y);
    }

    void * stream = gpu_compute_stream(h);
    if (!stream) return false;
    // Strided 2D small-M fast paths (weight-reuse across rows).  Other types
    // fall back to one gpu_matmul per row, preserving async ordering.
    if (view.m >= 2 && view.m <= 4 && (x_stride & 3) == 0) {
        size_t row_bytes = 0;
        try {
            row_bytes = type_row_bytes(static_cast<GgufType>(w_type),
                                       static_cast<size_t>(view.cols));
        } catch (...) {
            row_bytes = 0;
        }
        if (row_bytes != 0) {
            if (w_type == 8 &&
                si_hip_gfx906_qgemm_smallm_q8_shape_ok(
                    view.out_rows, view.cols, view.m)) {
                if (si_hip_gfx906_qgemm_smallm_q8_2d_on_stream(
                        stream, w_dev, view.x, view.y, view.out_rows, view.cols,
                        view.m, row_bytes, static_cast<int>(x_stride),
                        static_cast<int>(y_stride)) == 0) {
                    gpu_w1_note_compute_enqueue(h);
                    return true;
                }
            } else if (w_type == 14 &&
                       si_hip_gfx906_qgemm_smallm_q6k_shape_ok(
                           view.out_rows, view.cols, view.m)) {
                if (si_hip_gfx906_qgemm_smallm_q6k_on_stream(
                        stream, w_dev, view.x, view.y, view.out_rows, view.cols,
                        view.m, row_bytes, static_cast<int>(x_stride),
                        static_cast<int>(y_stride)) == 0) {
                    gpu_w1_note_compute_enqueue(h);
                    return true;
                }
            }
        }
    }
    for (int t = 0; t < view.m; ++t) {
        if (!gpu_matmul(h, w_dev, w_type, view.out_rows, view.cols, 1,
                        view.x + static_cast<size_t>(t) * x_stride,
                        view.y + static_cast<size_t>(t) * y_stride))
            return false;
    }
    return true;
}

}  // namespace si
