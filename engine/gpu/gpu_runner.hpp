// Shallow Infra W5 — modular GPU execution-chain helpers.
//
// This header intentionally contains no HIP calls.  It bridges host-side model
// orchestration (the retained Qwen4 reference structure and model-agnostic
// synthetic runner) to the W1/W2/W3/W4 device modules and the single
// EngineRuntime-owned VramManager.
#pragma once

#include "gpu/gpu.hpp"
#include "gpu/gpu_sync_pipeline.hpp"
#include "model/quant.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace si {

class EngineRuntime;
class PageManager;

struct GpuChainCounters {
    uint64_t w1_matvec = 0;
    uint64_t w2_indexer_chunks = 0;
    uint64_t w2_qk_preprocess = 0;
    uint64_t w2_kv_append = 0;
    uint64_t w2_attention = 0;
    uint64_t w3_gdn_steps = 0;
    uint64_t w3_vec_ops = 0;
    uint64_t w4_expert_plans = 0;
    uint64_t w4_expert_launches = 0;
    uint64_t predictor_submits = 0;
    uint64_t host_staging_bytes = 0;
    // Host round trips issued through the runner (upload / download / matvec
    // boundaries).  One batched boundary counts once.
    uint64_t host_boundaries = 0;
};

// One quantized matvec inside a batched, device-resident projection.
//
//   y_dev  (optional) persistent device destination for a device-resident
//          chain (e.g. the W2 QSA q/k/v buffers or W3 GDN qkvz/ba buffers).
//   y_host (optional) host destination; downloaded after the single boundary
//          sync of the batch.  At least one of y_dev / y_host must be set.
struct GpuMatvecTask {
    const void * weight_dev = nullptr;
    GgufType weight_type = GgufType::F32;
    int rows = 0;
    int cols = 0;
    float * y_dev = nullptr;
    float * y_host = nullptr;
};

// One host download request executed after a compute-stream marker.
struct GpuDownload {
    void * host = nullptr;
    const void * dev = nullptr;
    size_t bytes = 0;
};

// K/V view over one W4 PageManager pool.
//
// W4's canonical physical page is interleaved:
//   [K: page_tokens*kv_dim][V: page_tokens*kv_dim].
// W2 accepts a page stride and separate K/V base pointers.  The V base points
// at the V half of physical page 0; both kernels use the same
// page_stride_elems = page_tokens*2*kv_dim.  This is a view over the *same*
// W4 lease: no second KV allocation and no bypass of W4 block tables.
struct W4SplitKvView {
    void * k_pool = nullptr;
    void * v_pool = nullptr;
    int physical_pages = 0;
    int page_tokens = 0;
    int kv_dim = 0;
    int page_stride_elems = 0;
    size_t slab_bytes = 0;
};

class GpuChainRunner {
public:
    // Runner-owned resident device slots.  Slots 0/1 are the shared activation
    // input and host-bound output staging used by the built-in helpers below;
    // model chains allocate their own persistent buffers from kUserSlotBase.
    static constexpr int kSlotActivationInput = 0;
    static constexpr int kSlotOutputStaging = 1;
    static constexpr int kUserSlotBase = 2;

    explicit GpuChainRunner(EngineRuntime * runtime);
    ~GpuChainRunner();

    GpuHandle * handle() const { return h_; }
    EngineRuntime * runtime() const { return runtime_; }
    GpuChainCounters & counters() { return counters_; }
    const GpuChainCounters & counters() const { return counters_; }
    // W7-01 unified async sync pipeline (event pool, reason accounting, holds).
    GpuSyncPipeline & pipe() { return *pipe_; }
    const GpuSyncPipeline & pipe() const { return *pipe_; }

    // Upload an immutable host constant once.  Quantized weight tensors are
    // normally already uploaded by the engine and passed through gpu_weights;
    // this helper is for F32 norm/bias/conv constants.
    void * constant(const void * host, size_t bytes);

    // Persistent, grow-only device buffer for a chain slot.  `count` is in
    // floats.  Buffers live until the runner is destroyed (no per-call
    // gpu_alloc/gpu_free churn and no lease release on the hot path).
    float * resident(int slot, size_t count);

    // ---- device-resident chain primitives (async on the compute stream) ----
    // Queue an H2D copy of `count` floats on the copy stream and make the
    // compute stream wait on it.  The host buffer must stay valid until the
    // next downloadSync()/matvec()/matvecBatch() boundary sync.
    bool uploadAsync(const float * host, size_t count, void * dst_dev);
    // Same, into the shared activation-input slot 0.
    bool uploadActivationAsync(const float * host, size_t count);
    // Device-to-device quantized matvec; never synchronizes.
    bool matvecDev(const void * weight_dev, GgufType weight_type, int rows, int cols,
                   const float * x_dev, float * y_dev);
    // Boundary: record a compute marker, order the copy stream after it,
    // enqueue all host downloads, then perform ONE host synchronization.
    // `reason` classifies the blocking sync for W7-01 stats.
    bool downloadSync(const GpuDownload * reqs, int n_reqs,
                      int reason = GPU_SYNC_CHAIN_BOUNDARY);

    // Batched host-vector GEMV: uploads `x_host` once, runs every task on the
    // compute stream (each into its own y_dev / staging partition) and then
    // performs one host boundary sync for all host-bound outputs.
    bool matvecBatch(const float * x_host, int cols, const GpuMatvecTask * tasks,
                     int n_tasks, int reason = GPU_SYNC_CHAIN_BOUNDARY);

    // Convenience single-matvec entry point (host in, host out).  Kept for
    // callers that genuinely need a host activation boundary (e.g. the lm_head
    // logits); it shares the resident buffers and one-sync boundary above.
    bool matvec(const void * weight_dev, GgufType weight_type, int rows, int cols,
                const float * x_host, float * y_host,
                int reason = GPU_SYNC_CHAIN_BOUNDARY);

    bool uploadF32(const std::vector<float> & host, float ** dev);
    bool downloadF32(const float * dev, std::vector<float> & host);
    bool syncCompute();

    W4SplitKvView bindSplitKv(PageManager * pm) const;

    // Small device scratch cache.  Scratch is released when the runner is
    // destroyed; model weights and W4 pools remain owned by EngineRuntime.
    void * scratch(size_t bytes);
    void releaseScratch();

private:
    struct ResidentSlot {
        void * ptr = nullptr;
        size_t bytes = 0;
    };

    void releasePendingEvents();

    EngineRuntime * runtime_ = nullptr;
    GpuHandle * h_ = nullptr;
    GpuChainCounters counters_;
    std::unique_ptr<GpuSyncPipeline> pipe_;

    struct ConstantKey {
        const void * host;
        size_t bytes;
        bool operator==(const ConstantKey & o) const {
            return host == o.host && bytes == o.bytes;
        }
    };
    struct ConstantHash {
        size_t operator()(const ConstantKey & k) const {
            return std::hash<const void *>{}(k.host) ^
                   (std::hash<size_t>{}(k.bytes) << 1);
        }
    };
    std::unordered_map<ConstantKey, void *, ConstantHash> constants_;

    std::unordered_map<int, ResidentSlot> resident_;
    // Copy/compute events whose host-visible ordering is still pending; they
    // are released after the next host boundary sync.
    std::vector<uint64_t> pending_events_;

    void * scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
};

} // namespace si