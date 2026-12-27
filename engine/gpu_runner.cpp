// W5 GPU execution-chain helper implementation.
#include "gpu_runner.hpp"

#include "engine_runtime.hpp"
#include "page_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace si {

GpuChainRunner::GpuChainRunner(EngineRuntime * runtime) : runtime_(runtime) {
    if (!runtime_ || !runtime_->gpu())
        throw std::runtime_error("GpuChainRunner requires an initialized EngineRuntime");
    h_ = runtime_->gpu();
}

GpuChainRunner::~GpuChainRunner() {
    releaseScratch();
    for (const auto & kv : constants_)
        gpu_free(h_, kv.second, kv.first.bytes);
    constants_.clear();
}

void * GpuChainRunner::constant(const void * host, size_t bytes) {
    if (!host || bytes == 0) return nullptr;
    const ConstantKey key{host, bytes};
    auto it = constants_.find(key);
    if (it != constants_.end()) return it->second;
    // Small F32 constants are runtime scratch.  The immutable GGUF weight
    // tensors themselves are uploaded through gpu_upload() into the dedicated
    // StaticWeights pool by the model loader.
    void * dev = gpu_alloc(h_, bytes);
    if (!dev || !gpu_h2d_sync(h_, dev, host, bytes)) {
        if (dev) gpu_free(h_, dev, bytes);
        return nullptr;
    }
    constants_.emplace(key, dev);
    return dev;
}

bool GpuChainRunner::matvec(const void * weight_dev, GgufType weight_type, int rows, int cols,
                            const float * x_host, float * y_host) {
    if (!weight_dev || !x_host || !y_host || rows <= 0 || cols <= 0) return false;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    void * x_dev = gpu_alloc(h_, x_bytes);
    void * y_dev = gpu_alloc(h_, y_bytes);
    if (!x_dev || !y_dev) {
        if (x_dev) gpu_free(h_, x_dev, x_bytes);
        if (y_dev) gpu_free(h_, y_dev, y_bytes);
        return false;
    }

    const bool debug = std::getenv("SI_W5_CHAIN_DEBUG") != nullptr;
    if (debug) {
        std::fprintf(stderr, "[chain-matvec] type=%d rows=%d cols=%d w=%p x=%p y=%p host_x=%p host_y=%p\n",
                     static_cast<int>(weight_type), rows, cols, weight_dev, x_dev, y_dev,
                     static_cast<const void *>(x_host), static_cast<void *>(y_host));
    }
    bool ok = gpu_h2d_sync(h_, x_dev, x_host, x_bytes);
    if (ok) ok = gpu_matmul(h_, weight_dev, static_cast<int>(weight_type), rows, cols, 1,
                            static_cast<const float *>(x_dev),
                            static_cast<float *>(y_dev));
    if (debug) std::fprintf(stderr, "[chain-matvec] launch ok=%d\n", ok ? 1 : 0);
    if (ok) ok = gpu_d2h_sync(h_, y_host, y_dev, y_bytes);
    if (debug) std::fprintf(stderr, "[chain-matvec] sync ok=%d\n", ok ? 1 : 0);

    gpu_free(h_, x_dev, x_bytes);
    gpu_free(h_, y_dev, y_bytes);
    if (ok) {
        ++counters_.w1_matvec;
        counters_.host_staging_bytes += x_bytes + y_bytes;
    }
    return ok;
}

bool GpuChainRunner::uploadF32(const std::vector<float> & host, float ** dev) {
    if (!dev || host.empty()) return false;
    const size_t bytes = host.size() * sizeof(float);
    void * p = gpu_alloc(h_, bytes);
    if (!p) return false;
    if (!gpu_h2d_sync(h_, p, host.data(), bytes)) {
        gpu_free(h_, p, bytes);
        return false;
    }
    *dev = static_cast<float *>(p);
    return true;
}

bool GpuChainRunner::downloadF32(const float * dev, std::vector<float> & host) {
    if (!dev || host.empty()) return false;
    const size_t bytes = host.size() * sizeof(float);
    return gpu_d2h_sync(h_, host.data(), dev, bytes);
}

bool GpuChainRunner::syncCompute() {
    return gpu_compute_sync(h_);
}

W4SplitKvView GpuChainRunner::bindSplitKv(PageManager * pm) const {
    W4SplitKvView view;
    if (!pm || !pm->poolDevicePtr()) return view;
    const PageManagerConfig & cfg = pm->config();
    const int pages = cfg.active_pool_pages;
    const int kv_dim = cfg.kv_dim;
    const int page_tokens = cfg.page_tokens;
    if (pages <= 0 || kv_dim <= 0 || page_tokens <= 0) return view;

    const size_t region_bytes =
        static_cast<size_t>(page_tokens) * kv_dim * sizeof(float);
    const size_t page_bytes = 2 * region_bytes;
    const size_t slab_bytes = static_cast<size_t>(pages) * page_bytes;
    auto * base = static_cast<uint8_t *>(pm->poolDevicePtr());
    view.k_pool = base;
    view.v_pool = base + region_bytes;
    view.physical_pages = pages;
    view.page_tokens = page_tokens;
    view.kv_dim = kv_dim;
    view.page_stride_elems = page_tokens * 2 * kv_dim;
    view.slab_bytes = slab_bytes;
    return view;
}

void * GpuChainRunner::scratch(size_t bytes) {
    if (bytes == 0) return nullptr;
    if (scratch_ && scratch_bytes_ >= bytes) return scratch_;
    releaseScratch();
    scratch_ = gpu_alloc(h_, bytes);
    if (!scratch_) return nullptr;
    scratch_bytes_ = bytes;
    return scratch_;
}

void GpuChainRunner::releaseScratch() {
    if (scratch_) {
        gpu_free(h_, scratch_, scratch_bytes_);
        scratch_ = nullptr;
        scratch_bytes_ = 0;
    }
}

} // namespace si
