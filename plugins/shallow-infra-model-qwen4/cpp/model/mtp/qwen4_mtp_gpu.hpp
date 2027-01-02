// Shallow Infra — GPU migration of the Qwen4 MTP draft block (blk.<n_layer>).
//
// MtpGpuAdapter owns the *private* GPU state of the MTP draft layer:
//   * a W4 PageManager (paged KV) driven through a DirectGpuCopyBackend whose
//     allocations come from the shared GpuHandle compatibility arenas;
//   * a W4 ExpertCache (demand-loaded routed experts) for the MTP MoE layer;
//   * W2 QSA device scratch (indexer raw cache / cells / attention output).
//
// The adapter reuses the frozen W1 (chain->matvec / gpu_matmul), W2
// (gpu_qsa_*), W3 (hc_mix / moe_route / shared expert) and W4
// (PageManager / ExpertCache / gpu_moe_grouped) entry points.  It never
// touches engine/gpu_runner.* and never attaches its private PageManager to
// SessionManager: the MTP draft cache has the same lifecycle as the baseline
// host mtp_qsa cache (seed truncate/replay outside the target verify
// transaction), so the W4 tentative COW commit/rollback semantics of the
// trunk verification loop are unchanged.
//
// All geometry (layer index, hidden/head/experts/page sizes, capacities) is
// resolved at runtime from Qwen4Config / ModelSpec / the VramPlan layout.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/qwen4_impl.hpp"

namespace si {

struct MtpGpuState;

// One recorded MTP step for CPU replay after a GPU fault.  Seed-batch tokens
// borrow the engine's residual vectors (already resident as trunk_res_hist)
// instead of duplicating 32 KiB per prompt token into the adapter.
struct MtpReplayInput {
    int token = 0;
    const float * borrowed = nullptr;
    size_t borrowed_n = 0;
    std::vector<float> owned;

    MtpReplayInput() = default;
    MtpReplayInput(int t, const std::vector<float> & v)
        : token(t), owned(v) {}
    MtpReplayInput(int t, std::vector<float> && v)
        : token(t), owned(std::move(v)) {}
    static MtpReplayInput borrow(int t, const float * p, size_t n) {
        MtpReplayInput r;
        r.token = t;
        r.borrowed = p;
        r.borrowed_n = n;
        return r;
    }
    std::vector<float> take() {
        if (borrowed)
            return std::vector<float>(borrowed, borrowed + borrowed_n);
        return std::move(owned);
    }
};

class MtpGpuAdapter {
public:
    explicit MtpGpuAdapter(Qwen4Engine::Impl & impl);
    ~MtpGpuAdapter();

    MtpGpuAdapter(const MtpGpuAdapter &) = delete;
    MtpGpuAdapter & operator=(const MtpGpuAdapter &) = delete;

    // Builds private W4 PM/EC and W2 scratch.  On failure returns false and
    // fills *err; the caller decides between strict throw and CPU fallback.
    bool init(std::string * err);

    // One MTP draft step (mirrors Impl::mtp_run CPU reference).
    //   shadow=true  : compute only; do not commit Impl::mtp_pos/mtp_h/mtp_logits
    //                  (A/B alignment mode, where the CPU run stays authoritative).
    //   shadow=false : commit the host members and return Impl::mtp_logits.
    const std::vector<float> & run(int token_id, const std::vector<float> & h_in,
                                    bool shadow);

    // Device-resident draft-chain fast paths (SI_MTP_GPU_DEV=0 disables).
    bool fastReady() const;
    void fast_seed(int token_id, const std::vector<float> & h_in);
    int fast_seed_batch(const std::vector<int> & history,
                        const std::vector<std::vector<float>> & h_hist,
                        int start, int max_n);
    int fast_seed_batch_dev(const std::vector<int> & history,
                            const std::vector<std::vector<float>> & h_hist,
                            const float * h_res_dev, int start, int max_n);
    void fast_advance(int token_id, const std::vector<float> & h_in);
    int fast_argmax(int token_id, const std::vector<float> & h_in);

    // Drop the speculative suffix after a rejected target verify / seed
    // truncation (mirrors the host mtp_qsa resize in mtp_seed_to).
    void truncate_to(int target_len);

    // Re-align the private position after an external state reset that zeroed
    // Impl::mtp_pos without going through mtp_seed_to's truncate branch.
    void reconcile(int host_pos);

    // A/B alignment: compare the last shadow GPU logits against the CPU
    // reference logits produced for the identical (token, h_in) input.
    void compare_cpu(const std::vector<float> & cpu_logits);

    uint64_t steps() const;
    uint64_t shadowSteps() const;
    uint64_t committedSteps() const;
    int mtp_layer() const;

    // W8-04 telemetry fragment (private EC/PM stats, counters, session signature).
    std::string statsJson() const;
    // W8-02 lifecycle validity of the cached session/pool binding.
    bool sessionValid() const;

    // Move out the (token, h_in) inputs of committed non-shadow steps, in
    // position order.  Used by the auto-mode CPU fallback to rebuild the host
    // QSA cache deterministically before re-running the failed step.
    std::vector<MtpReplayInput> take_replay_inputs();

private:
    std::unique_ptr<MtpGpuState> st_;
};

}  // namespace si
