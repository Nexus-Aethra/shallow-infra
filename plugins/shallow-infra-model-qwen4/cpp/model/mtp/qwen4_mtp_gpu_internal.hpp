// Internal state for the MTP GPU adapter (shared by the orchestration, QSA and
// MoE translation units).  Not part of the public engine surface.
#pragma once

#include "mtp/qwen4_mtp_gpu.hpp"

#include "expert/expert_cache.hpp"
#include "gpu/gpu_runner.hpp"
#include "session/kv_page_store.hpp"
#include "session/page_manager.hpp"
#include "session/session_state.hpp"
#include "session/vram_pool_names.hpp"

#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace si {

// Copy/event/stream calls delegate to the runtime's GpuCopyBackend so W4
// modules share the exact same HIP streams and ordering as the trunk chain.
// MTP private experts/KV/scratch/dense weights now live in dedicated
// VramBudgetPlan pools (w4_expert_*_L<mtp>, w4_kv_L<mtp>,
// w4_mtp_scratch, StaticWeights); this wrapper's alloc/free only cover small
// miscellaneous compat-arena buffers used by the copy path.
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
    uint64_t h2dAsyncOnStream(void * d, const void * s, size_t n,
                              void * stream) override {
        return inner_->h2dAsyncOnStream(d, s, n, stream);
    }
    bool h2dCopyOnly(void * d, const void * s, size_t n,
                     void * stream) override {
        return inner_->h2dCopyOnly(d, s, n, stream);
    }
    uint64_t copyMarker() override { return inner_->copyMarker(); }
    bool mappedHostAlloc(size_t nbytes, void ** host_ptr, void ** dev_ptr) override {
        return inner_ && inner_->mappedHostAlloc(nbytes, host_ptr, dev_ptr);
    }
    void mappedHostFree(void * host_ptr) override {
        if (inner_) inner_->mappedHostFree(host_ptr);
    }
    bool copyMappedToDeviceOnCompute(void * d, const void * s,
                                     size_t nbytes) override {
        return inner_ && inner_->copyMappedToDeviceOnCompute(d, s, nbytes);
    }
    uint64_t d2hAsync(void * d, const void * s, size_t n) override {
        return inner_->d2hAsync(d, s, n);
    }
    uint64_t d2dAsync(void * d, const void * s, size_t n) override {
        return inner_->d2dAsync(d, s, n);
    }
    bool d2dCopyOnly(void * d, const void * s, size_t n) override {
        return inner_->d2dCopyOnly(d, s, n);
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
    std::vector<MtpReplayInput> primary_inputs;

    // W2 indexer pools: prefer the SessionManager MTP slot (W4 session
    // buffer); fall back to a private scratch allocation if unavailable.
    void * pools_dev = nullptr;
    bool pools_from_session = false;
    void * pools_scratch = nullptr;

    // W4 grouped-MoE activation scratch (private).
    void * moe_x = nullptr;
    void * moe_out = nullptr;

    // ---- Device-resident draft chain scratch (SI_MTP_GPU_DEV default on) ----
    bool dev_ready = false;
    float * host_eh_pin = nullptr;
    size_t host_eh_floats = 0;
    bool host_eh_pinned = false;
    float * dv_eh = nullptr;
    float * dv_res = nullptr;
    float * dv_xn = nullptr;
    float * dv_li = nullptr;
    float * dv_lo = nullptr;
    float * dv_gate = nullptr;
    float * dv_inj = nullptr;
    float * dv_mixed = nullptr;
    float * dv_block = nullptr;
    float * dv_logits = nullptr;
    float * dv_router_logits = nullptr;
    float * dv_probs = nullptr;
    int32_t * dv_ids = nullptr;
    float * dv_weights = nullptr;
    float * dv_sh_g = nullptr;
    float * dv_sh_up = nullptr;
    float * dv_sh_h = nullptr;
    float * dv_sh_d = nullptr;
    float * dv_sh_sg = nullptr;

    // Zero-copy mapped-host staging + device-resident residual chain.
    float * dv_hnorm_w = nullptr;
    float * dv_hnorm = nullptr;
    float * map_e_norm_host = nullptr;
    float * map_e_norm_dev = nullptr;
    float * map_eh_host = nullptr;
    float * map_eh_dev = nullptr;
    float * map_hnext_host[2] = {nullptr, nullptr};
    float * map_hnext_dev[2] = {nullptr, nullptr};
    int32_t * map_tok_host = nullptr;
    int32_t * map_tok_dev = nullptr;
    int32_t * map_bt_host = nullptr;
    int32_t * map_bt_dev = nullptr;
    int map_bt_cap = 0;
    bool dev_res_valid = false;
    int hnext_cur = 0;
    int hnext_prev = -1;
    bool hnext_prev_valid = false;

    // Batched MTP prefix seed scratch (cap = kSeedCap tokens per call).
    static constexpr int kSeedCap = 256;
    static constexpr size_t kSeedWsFloats = 4ull * 1024 * 1024;
    float * dv_seed_eh = nullptr;
    float * dv_seed_res = nullptr;
    float * dv_seed_xn = nullptr;
    float * dv_seed_li = nullptr;
    float * dv_seed_lo = nullptr;
    float * dv_seed_gate = nullptr;
    float * dv_seed_inj = nullptr;
    float * dv_seed_mixed = nullptr;
    float * dv_seed_k = nullptr;
    float * dv_seed_v = nullptr;
    float * dv_seed_ik = nullptr;
    float * dv_seed_ws = nullptr;
    float * seed_eh_map_host[2] = {nullptr, nullptr};
    float * seed_eh_map_dev[2] = {nullptr, nullptr};
    float * seed_en_map_host[2] = {nullptr, nullptr};
    float * seed_en_map_dev[2] = {nullptr, nullptr};
    uint64_t seed_eh_ev[2] = {0, 0};
    int seed_eh_slot = 0;

    // One-time dequantized BF16 copies of the MTP block's Q5_K/Q4_K/Q6_K
    // weights used only by batched seed (JIT-cached in mtp_scratch; the draft
    // path keeps the original quantized weights).  Empty when disabled or if
    // allocation fell back to the quant path.
    struct SeedWeightCopy {
        const void * src = nullptr;
        void * dev = nullptr;
        size_t bytes = 0;
    };
    std::vector<SeedWeightCopy> seed_weight_copies;
    bool seed_weights_ready = false;
    bool seed_cache_f16 = false;     // cached copy format actually uploaded
    uint32_t seed_cache_gen = 0;     // tuning generation used to build the cache

    bool init_device_chain(std::string * err);
    void release_device_chain();
    // kind: 0 = seed (QSA KV/indexer only), 1 = advance (no head), 2 = argmax.
    int run_fast_kind(int token_id, const std::vector<float> & h_in, int kind);
    // Refresh the private MTP PageManager block table into mapped host memory
    // (device-visible pointer, no copy-stream H2D) and return it.
    const int32_t * refresh_mtp_block_table();
    // Batched prefix seed: feed history[start..start+n) (max kSeedCap) in one
    // stream of batched kernels, returning the count seeded.
    // When h_res_dev is non-null it points at [max_n][hc_dim] device
    // residuals for tokens [start, start+max_n) and the eh_proj input is
    // built on device (rmsnorm + pack) instead of host-mapped memory.
    int fast_seed_batch(const std::vector<int> & history,
                        const std::vector<std::vector<float>> & h_hist,
                        const float * h_res_dev, int start, int max_n);
    // Build/free the optional BF16 seed-weight copies; lookup returns the
    // dequantized device pointer for a cached Tensor or nullptr.
    void ensure_seed_weights();
    void release_seed_weights();
    void * seed_weight_bf16(const Tensor & w) const;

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
    bool fastReady() const;
    void fast_seed(int token_id, const std::vector<float> & h_in);
    void fast_advance(int token_id, const std::vector<float> & h_in);
    int fast_argmax(int token_id, const std::vector<float> & h_in);
    std::vector<float> qsa_gpu();
    std::vector<float> moe_gpu(const Qwen4Engine::Impl::W3Route & route);

    void truncate_to(int target_len);
    void reconcile(int host_pos);
    void compare_cpu(const std::vector<float> & cpu_logits);
    void write_summary();

    std::vector<MtpReplayInput> take_inputs() {
        return std::move(primary_inputs);
    }
};

}  // namespace si
