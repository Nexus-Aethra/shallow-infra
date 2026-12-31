// Internal state for the MTP GPU adapter (shared by the orchestration, QSA and
// MoE translation units).  Not part of the public engine surface.
#pragma once

#include "mtp/qwen4_mtp_gpu.hpp"

#include "expert/expert_cache.hpp"
#include "gpu/gpu_runner.hpp"
#include "session/kv_page_store.hpp"
#include "session/page_manager.hpp"
#include "session/session_state.hpp"

#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace si {

// Copy/event/stream calls delegate to the runtime's GpuCopyBackend so W4
// modules share the exact same HIP streams and ordering as the trunk chain.
// Only alloc/free are redirected to gpu_alloc/gpu_free (compatibility arenas):
// the runtime VramManager has no w4_kv_L<mtp> / w4_expert_*_L<mtp> named pools
// for the private draft layer, and routing arbitrary-sized buffers through the
// Custom-purpose GpuCopyBackend would hit the fixed-slot w4_ple pool.
class MtpGpuCopyBackend : public ICopyBackend {
public:
    MtpGpuCopyBackend(GpuHandle * gpu, std::shared_ptr<ICopyBackend> inner)
        : g_(gpu), inner_(std::move(inner)) {}

    const char * name() const override { return "mtp-gpu-direct"; }

    void * alloc(size_t nbytes) override { return gpu_alloc(g_, nbytes); }
    void * allocTagged(size_t nbytes, mem::Purpose, mem::Owner, uint32_t = 0) override {
        return gpu_alloc(g_, nbytes);
    }
    void * allocZero(size_t nbytes) override;
    void free_buf(void * ptr, size_t nbytes) override {
        if (ptr) gpu_free(g_, ptr, nbytes);
    }

    size_t pollRetired() override { return inner_ ? inner_->pollRetired() : 0; }

    uint64_t h2dAsync(void * d, const void * s, size_t n) override {
        return inner_->h2dAsync(d, s, n);
    }
    uint64_t d2hAsync(void * d, const void * s, size_t n) override {
        return inner_->d2hAsync(d, s, n);
    }
    uint64_t d2dAsync(void * d, const void * s, size_t n) override {
        return inner_->d2dAsync(d, s, n);
    }
    bool h2dAsyncBatch(int count, void * const * dst, const void * const * src,
                       const size_t * bytes, uint64_t * evs) override {
        if (inner_) return inner_->h2dAsyncBatch(count, dst, src, bytes, evs);
        return ICopyBackend::h2dAsyncBatch(count, dst, src, bytes, evs);
    }
    int hostRegister(void * host_ptr, size_t bytes) override {
        return inner_ ? inner_->hostRegister(host_ptr, bytes) : -1;
    }
    bool hostUnregister(void * host_ptr) override {
        return inner_ ? inner_->hostUnregister(host_ptr) : true;
    }

    bool eventReady(uint64_t e) override { return inner_->eventReady(e); }
    bool eventSync(uint64_t e) override { return inner_->eventSync(e); }
    void eventRelease(uint64_t e) override { inner_->eventRelease(e); }
    bool eventWaitCompute(uint64_t e) override { return inner_->eventWaitCompute(e); }
    bool eventWaitCopy(uint64_t e) override { return inner_->eventWaitCopy(e); }

    bool copySync() override { return inner_->copySync(); }
    bool computeSync() override { return inner_->computeSync(); }
    uint64_t computeMarker() override { return inner_->computeMarker(); }
    void * computeStream() override { return inner_->computeStream(); }
    void * copyStream() override { return inner_->copyStream(); }

    uint64_t bytesLive() const override { return inner_ ? inner_->bytesLive() : 0; }
    uint64_t h2dBytes() const override { return inner_ ? inner_->h2dBytes() : 0; }
    uint64_t d2hBytes() const override { return inner_ ? inner_->d2hBytes() : 0; }
    uint64_t copyOps() const override { return inner_ ? inner_->copyOps() : 0; }

private:
    GpuHandle * g_;
    std::shared_ptr<ICopyBackend> inner_;
};

struct MtpGpuState {
    explicit MtpGpuState(Qwen4Engine::Impl & impl) : e(impl) {}
    ~MtpGpuState() { release(); }

    Qwen4Engine::Impl & e;
    GpuHandle * g = nullptr;
    GpuChainRunner * chain = nullptr;
    EngineRuntime * rt = nullptr;
    std::shared_ptr<MtpGpuCopyBackend> be;
    std::unique_ptr<PageManager> pm;
    std::unique_ptr<ExpertCache> ec;
    Qwen4Engine::Impl::QsaDeviceState qd;

    int sid = -1;
    int mtp_il = 0;

    // W8-02 session lifecycle validation.  The adapter caches the primary
    // session id and may borrow the SessionManager-owned MTP indexer pools.
    // SessionManager::resetSession() keeps those pointers alive (it only zeroes
    // them and rebuilds trunk page tables), but destroySession()/runtime
    // shutdown+re-init free/replace them.  We re-resolve the signature on every
    // step and never dereference a pointer cached across an invalidation.
    SessionManager * sessions_ptr = nullptr;  // identity of the SessionManager
    int pool_capacity = 0;                    // layout.mtp.indexer_pool_capacity
    bool session_valid = true;
    uint64_t session_rebinds = 0;
    uint64_t session_invalidations = 0;
    std::string session_dead_reason;

    // W8-04 step counters (shadow = A/B evaluation, not committed to host).
    uint64_t shadow_steps = 0;
    uint64_t committed_steps = 0;

    // Test-only fault injection (SI_MTP_GPU_FAULT=init|session|step), used by
    // engine/tests/run_mtp_gpu_tests.sh to exercise the auto-mode CPU replay
    // fallback without a real GPU failure.  fault_after counts committed steps
    // before a "step" fault is raised (SI_MTP_GPU_FAULT_AFTER, default 3).
    int fault_mode = 0;  // 0 none, 1 init, 2 session, 3 step
    uint64_t fault_after = 3;
    uint64_t fault_seen = 0;

    // Runtime-resolved geometry / capacity.
    int max_pos = 0;
    int page_tokens = 16;
    int cap_cells = 0;
    int cap_pools = 0;
    int kp = 1;
    int hd = 0, nq = 0, nkv = 0, kv_dim = 0, q_dim = 0;
    int idim = 0, inh = 0;
    int topk = 0;
    int hidden = 0;

    int dev_pos = 0;
    uint64_t steps = 0;

    // Inputs of committed non-shadow steps in position order.  Truncated to
    // target_len on seed rollback; consumed once by the auto-mode CPU fallback
    // to deterministically rebuild the host QSA/MoE cache.
    std::vector<std::pair<int, std::vector<float>>> primary_inputs;

    // W2 indexer pools: prefer the SessionManager MTP slot (W4 session
    // buffer); fall back to a private scratch allocation if unavailable.
    void * pools_dev = nullptr;
    bool pools_from_session = false;
    void * pools_scratch = nullptr;

    // W4 grouped-MoE activation scratch (private).
    void * moe_x = nullptr;
    void * moe_out = nullptr;

    // Latest step outputs (used by the A/B comparator).
    std::vector<float> logits;
    std::vector<float> h_next;

    // ---- A/B alignment dump ----
    bool ab = false;
    std::string dump_dir;
    std::ofstream jsonl;
    bool dump_raw = false;
    uint64_t ab_step = 0;
    uint64_t ab_n = 0;
    double worst_cos = 1.0;
    double worst_max_abs = 0.0;
    uint64_t argmax_mismatch = 0;

    bool init(std::string * err);
    void release();

    // W8-02 re-resolve the current SessionManager/sid/borrowed-pool signature.
    // Returns true when all cached pointers are still valid.  On invalidation it
    // latches session_valid=false (the caller throws into the dispatcher's CPU
    // replay fallback); a same-session pool reallocation is re-bound to the new
    // pointer or to private scratch when capacity allows.
    bool ensure_session();

    // W8-04 private EC/PM telemetry + counters as a JSON object (no trailing
    // comma), embedded under "mtp_gpu" by main.cpp.
    std::string statsJson() const;

    const std::vector<float> & run(int token_id, const std::vector<float> & h_in,
                                    bool shadow);
    std::vector<float> qsa_gpu();
    std::vector<float> moe_gpu(const Qwen4Engine::Impl::W3Route & route);

    void truncate_to(int target_len);
    void reconcile(int host_pos);
    void compare_cpu(const std::vector<float> & cpu_logits);
    void write_summary();

    std::vector<std::pair<int, std::vector<float>>> take_inputs() {
        return std::move(primary_inputs);
    }
};

}  // namespace si
