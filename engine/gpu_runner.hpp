// Shallow Infra W5 — modular GPU execution-chain helpers.
//
// This header intentionally contains no HIP calls.  It bridges host-side model
// orchestration (the retained Qwen4 reference structure and model-agnostic
// synthetic runner) to the W1/W2/W3/W4 device modules and the single
// EngineRuntime-owned VramManager.
#pragma once

#include "gpu.hpp"
#include "quant.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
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
    explicit GpuChainRunner(EngineRuntime * runtime);
    ~GpuChainRunner();

    GpuHandle * handle() const { return h_; }
    EngineRuntime * runtime() const { return runtime_; }
    GpuChainCounters & counters() { return counters_; }
    const GpuChainCounters & counters() const { return counters_; }

    // Upload an immutable host constant once.  Quantized weight tensors are
    // normally already uploaded by the engine and passed through gpu_weights;
    // this helper is for F32 norm/bias/conv constants.
    void * constant(const void * host, size_t bytes);

    // Host-vector GEMV entry point.  The weight pointer must be a device lease
    // obtained through VramManager/gpu_upload.  This is the explicit boundary
    // used by the first integrated chain; activation residency is tracked as a
    // follow-up rather than hidden behind the old gpu_legacy_compat header.
    bool matvec(const void * weight_dev, GgufType weight_type, int rows, int cols,
                const float * x_host, float * y_host);

    bool uploadF32(const std::vector<float> & host, float ** dev);
    bool downloadF32(const float * dev, std::vector<float> & host);
    bool syncCompute();

    W4SplitKvView bindSplitKv(PageManager * pm) const;

    // Small device scratch cache.  Scratch is released when the runner is
    // destroyed; model weights and W4 pools remain owned by EngineRuntime.
    void * scratch(size_t bytes);
    void releaseScratch();

private:
    EngineRuntime * runtime_ = nullptr;
    GpuHandle * h_ = nullptr;
    GpuChainCounters counters_;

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

    void * scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
};

} // namespace si
