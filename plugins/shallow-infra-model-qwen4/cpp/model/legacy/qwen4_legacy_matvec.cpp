// Retained CPU/reference GEMV fallback and the old host-staging GEMV shim.
//
// The W5 modular GPU chain uses GpuChainRunner::matvec()/device kernels and must
// not include or call gpu_legacy_compat.hpp.  This translation unit is the only
// compatibility boundary for legacy fallback paths that still accept host
// vectors and may stage activations through the old one-shot gpu_gemv wrapper.
#include "core/qwen4_impl.hpp"
#include "gpu/gpu_legacy_compat.hpp"

namespace si {

void Qwen4Engine::Impl::matvec_raw(const uint8_t * base, GgufType type, uint64_t cols, uint64_t rows,
                                   const float * x, float * y) const {
    if (use_gpu && gpu && cols <= 1048576 && rows <= 1048576 && cols * rows >= 262144) {
        void * dev = nullptr;
        auto it = gpu_weights.find(base);
        if (it != gpu_weights.end()) dev = it->second;
        if (dev && gpu_gemv(gpu, dev, (int)type, (int)rows, (int)cols, x, y)) {
            ++gpu_calls;
            ++gpu_calls_total;
            return;
        }
    }
    ++cpu_calls;
    ++cpu_calls_total;
    const size_t rb = type_row_bytes(type, static_cast<size_t>(cols));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(rows >= 32)
#endif
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        y[r] = row_dot(base + static_cast<size_t>(r) * rb, type,
                       static_cast<size_t>(cols), x);
    }
}

void Qwen4Engine::Impl::matvec(const Tensor & t, const float * x, float * y) const {
    matvec_raw(t.data, t.type, t.ne0(), t.rows(), x, y);
}

} // namespace si
