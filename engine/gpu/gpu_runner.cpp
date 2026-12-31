// W5 GPU execution-chain helper implementation.
#include "gpu/gpu_runner.hpp"

#include "runtime/engine_runtime.hpp"
#include "session/page_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace si {

GpuChainRunner::GpuChainRunner(EngineRuntime * runtime) : runtime_(runtime) {
    if (!runtime_ || !runtime_->gpu())
        throw std::runtime_error("GpuChainRunner requires an initialized EngineRuntime");
    h_ = runtime_->gpu();
    pipe_ = std::make_unique<GpuSyncPipeline>(h_);
}

GpuChainRunner::~GpuChainRunner() {
    releaseScratch();
    for (const auto & kv : constants_)
        gpu_free(h_, kv.second, kv.first.bytes);
    constants_.clear();
    releasePendingEvents();
    for (const auto & kv : resident_) {
        if (kv.second.ptr) gpu_free(h_, kv.second.ptr, kv.second.bytes);
    }
    resident_.clear();
}

void GpuChainRunner::releasePendingEvents() {
    for (uint64_t ev : pending_events_) gpu_event_release(h_, ev);
    pending_events_.clear();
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

float * GpuChainRunner::resident(int slot, size_t count) {
    if (count == 0) return nullptr;
    const size_t bytes = count * sizeof(float);
    auto it = resident_.find(slot);
    if (it != resident_.end() && it->second.bytes >= bytes)
        return static_cast<float *>(it->second.ptr);
    // Grow-only: allocate the new lease first so a failed growth keeps the old
    // buffer intact for any already-enqueued work.
    void * p = gpu_alloc(h_, bytes);
    if (!p) return nullptr;
    if (it != resident_.end()) {
        // Callers only grow between boundaries, after the previous lease's
        // work has been synchronized by the host boundary.
        gpu_free(h_, it->second.ptr, it->second.bytes);
        it->second.ptr = p;
        it->second.bytes = bytes;
    } else {
        resident_.emplace(slot, ResidentSlot{p, bytes});
    }
    return static_cast<float *>(p);
}

bool GpuChainRunner::uploadAsync(const float * host, size_t count, void * dst_dev) {
    if (!h_ || !host || !dst_dev || count == 0) return false;
    const size_t bytes = count * sizeof(float);
    const uint64_t ev = gpu_h2d_async(h_, dst_dev, host, bytes);
    if (ev == 0) return false;
    if (!gpu_event_wait_compute(h_, ev)) {
        gpu_event_release(h_, ev);
        return false;
    }
    pending_events_.push_back(ev);
    counters_.host_staging_bytes += bytes;
    return true;
}

bool GpuChainRunner::uploadActivationAsync(const float * host, size_t count) {
    float * x_dev = resident(kSlotActivationInput, count);
    if (!x_dev) return false;
    return uploadAsync(host, count, x_dev);
}

bool GpuChainRunner::matvecDev(const void * weight_dev, GgufType weight_type, int rows, int cols,
                               const float * x_dev, float * y_dev) {
    if (!weight_dev || !x_dev || !y_dev || rows <= 0 || cols <= 0) return false;
    if (!gpu_matmul(h_, weight_dev, static_cast<int>(weight_type), rows, cols, 1, x_dev, y_dev))
        return false;
    ++counters_.w1_matvec;
    return true;
}

bool GpuChainRunner::downloadSync(const GpuDownload * reqs, int n_reqs, int reason) {
    if (!h_ || n_reqs < 0 || (n_reqs > 0 && !reqs)) return false;
    SyncReasonScope reason_scope(reason);

    // D-039 default: enqueue D2H directly on compute_stream (already ordered
    // after all prior compute kernels), reusing gpu_d2h_async's stats and event
    // tracking via stream_override.  Blocks host on the last FIFO event and
    // releases every event handle.  SI_W5_LEGACY_DL_COPY_STREAM=1 opts out.
    static const bool legacy_copy_stream = [] {
        const char * e = std::getenv("SI_W5_LEGACY_DL_COPY_STREAM");
        return e && e[0] == '1';
    }();
    void * cs = gpu_compute_stream(h_);
    if (!legacy_copy_stream && cs != nullptr && n_reqs > 0) {
        std::vector<uint64_t> evs;
        evs.reserve(static_cast<size_t>(n_reqs));
        bool ok = true;
        for (int i = 0; i < n_reqs && ok; ++i) {
            if (!reqs[i].host || !reqs[i].dev || reqs[i].bytes == 0) {
                ok = false;
                break;
            }
            const uint64_t ev = gpu_d2h_async(h_, reqs[i].host, reqs[i].dev, reqs[i].bytes, cs);
            if (ev == 0) { ok = false; break; }
            evs.push_back(ev);
            counters_.host_staging_bytes += reqs[i].bytes;
        }
        if (!ok || evs.empty() || !gpu_event_sync(h_, evs.back())) {
            for (uint64_t e : evs) gpu_event_release(h_, e);
            (void)gpu_compute_sync(h_);
            (void)gpu_copy_sync(h_);
            releasePendingEvents();
            return false;
        }
        for (uint64_t e : evs) gpu_event_release(h_, e);
        releasePendingEvents();
        ++counters_.host_boundaries;
        if (reason == GPU_SYNC_TOKEN_BOUNDARY) pipe_->noteBoundarySynced();
        return true;
    }

    std::vector<uint64_t> evs;
    if (n_reqs > 0) {
        const uint64_t marker = gpu_compute_marker(h_);
        if (marker == 0) return false;
        if (!gpu_event_wait_copy(h_, marker)) {
            gpu_event_release(h_, marker);
            return false;
        }
        evs.push_back(marker);
        bool ok = true;
        for (int i = 0; i < n_reqs && ok; ++i) {
            if (!reqs[i].host || !reqs[i].dev || reqs[i].bytes == 0) {
                ok = false;
                break;
            }
            const uint64_t ev = gpu_d2h_async(h_, reqs[i].host, reqs[i].dev, reqs[i].bytes);
            if (ev == 0) { ok = false; break; }
            evs.push_back(ev);
            counters_.host_staging_bytes += reqs[i].bytes;
        }
        if (!ok || !gpu_event_sync(h_, evs.back())) {
            (void)gpu_compute_sync(h_);
            (void)gpu_copy_sync(h_);
            for (uint64_t ev : evs) gpu_event_release(h_, ev);
            releasePendingEvents();
            return false;
        }
        for (uint64_t ev : evs) gpu_event_release(h_, ev);
    } else {
        if (!gpu_compute_sync(h_)) {
            releasePendingEvents();
            return false;
        }
    }
    releasePendingEvents();
    ++counters_.host_boundaries;
    if (reason == GPU_SYNC_TOKEN_BOUNDARY) pipe_->noteBoundarySynced();
    return true;
}

bool GpuChainRunner::matvecBatch(const float * x_host, int cols, const GpuMatvecTask * tasks,
                                 int n_tasks, int reason) {
    if (!h_ || !x_host || !tasks || n_tasks <= 0 || cols <= 0) return false;
    SyncReasonScope reason_scope(reason);
    // Validate the task list and reserve one staging partition per host-bound
    // output (256-byte aligned, all partitions live at the same time).
    size_t staging_floats = 0;
    for (int i = 0; i < n_tasks; ++i) {
        const GpuMatvecTask & t = tasks[i];
        if (!t.weight_dev || t.rows <= 0 || t.cols != cols) return false;
        if (!t.y_dev && !t.y_host) return false;
        if (!t.y_dev) {
            staging_floats = (staging_floats + 63u) & ~size_t(63u);
            staging_floats += static_cast<size_t>(t.rows);
        }
    }
    float * x_dev = resident(kSlotActivationInput, static_cast<size_t>(cols));
    if (!x_dev) return false;
    float * staging = staging_floats ? resident(kSlotOutputStaging, staging_floats) : nullptr;
    if (staging_floats && !staging) return false;
    if (!uploadAsync(x_host, static_cast<size_t>(cols), x_dev)) return false;

    const bool debug = std::getenv("SI_W5_CHAIN_DEBUG") != nullptr;
    if (debug) {
        std::fprintf(stderr, "[chain-matvec] batch tasks=%d cols=%d x=%p staging=%.1f KB\n",
                     n_tasks, cols, static_cast<void *>(x_dev),
                     double(staging_floats * sizeof(float)) / 1024.0);
    }

    std::vector<float *> dst(static_cast<size_t>(n_tasks), nullptr);
    size_t off = 0;
    for (int i = 0; i < n_tasks; ++i) {
        const GpuMatvecTask & t = tasks[i];
        if (t.y_dev) {
            dst[i] = t.y_dev;
        } else {
            off = (off + 63u) & ~size_t(63u);
            dst[i] = staging + off;
            off += static_cast<size_t>(t.rows);
        }
    }

    int launched = 0;
    bool ok = true;
    for (int i = 0; i < n_tasks; ++i) {
        const GpuMatvecTask & t = tasks[i];
        if (!gpu_matmul(h_, t.weight_dev, static_cast<int>(t.weight_type), t.rows, t.cols, 1,
                        x_dev, dst[i])) {
            ok = false;
            break;
        }
        ++launched;
    }
    counters_.w1_matvec += static_cast<uint64_t>(launched);
    if (debug) std::fprintf(stderr, "[chain-matvec] launches=%d ok=%d\n", launched, ok ? 1 : 0);

    if (!ok) {
        (void)gpu_compute_sync(h_);
        releasePendingEvents();
        return false;
    }

    std::vector<GpuDownload> reqs;
    reqs.reserve(static_cast<size_t>(n_tasks));
    for (int i = 0; i < n_tasks; ++i) {
        const GpuMatvecTask & t = tasks[i];
        if (t.y_host)
            reqs.push_back(GpuDownload{t.y_host, dst[i], static_cast<size_t>(t.rows) * sizeof(float)});
    }
    if (!reqs.empty())
        return downloadSync(reqs.data(), static_cast<int>(reqs.size()), reason);

    // No host output: still close the boundary so the resident input/staging
    // slots are safe to reuse and the caller's host input may be released.
    if (!gpu_compute_sync(h_)) {
        releasePendingEvents();
        return false;
    }
    releasePendingEvents();
    ++counters_.host_boundaries;
    if (reason == GPU_SYNC_TOKEN_BOUNDARY) pipe_->noteBoundarySynced();
    return true;
}

bool GpuChainRunner::matvec(const void * weight_dev, GgufType weight_type, int rows, int cols,
                            const float * x_host, float * y_host, int reason) {
    if (!weight_dev || !x_host || !y_host || rows <= 0 || cols <= 0) return false;
    GpuMatvecTask task;
    task.weight_dev = weight_dev;
    task.weight_type = weight_type;
    task.rows = rows;
    task.cols = cols;
    task.y_host = y_host;
    return matvecBatch(x_host, cols, &task, 1, reason);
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

    const size_t kv_elem_bytes = static_cast<size_t>(cfg.kv_elem_bytes > 0 ? cfg.kv_elem_bytes : 4);
    const size_t region_bytes =
        static_cast<size_t>(page_tokens) * kv_dim * kv_elem_bytes;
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