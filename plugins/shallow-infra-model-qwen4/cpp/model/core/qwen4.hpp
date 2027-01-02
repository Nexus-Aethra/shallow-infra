// Shallow Infra — Qwen4-35B-A3B (qwen4exp) native reference engine on gfx906 host.
// Uses only Shallow Infra's own GGUF/quant code; HIP kernels are wired in separately.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model/gguf.hpp"
#include "model/tokenizer.hpp"

namespace si {

class EngineRuntime;

using ExpertPredictionMap = std::map<int, std::vector<uint16_t>>;

// Telemetry for the greedy MTP speculative-decoding path (blk.<n_layer> +
// nextn.*; the draft block index is cfg.n_layer, e.g. 40 on the 40-layer
// model).  The target trunk remains authoritative; MTP only proposes drafts.
struct MtpStats {
    int enabled = 0;
    int draft_d = 0;
    int rounds = 0;
    uint64_t drafts_proposed = 0;
    uint64_t drafts_accepted = 0;
    uint64_t mtp_forwards = 0;     // draft forwards (incl. boundary call)
    uint64_t target_forwards = 0;  // trunk forwards during verification + commit
    uint64_t seed_forwards = 0;    // one-time / alignment MTP prefix replays
    double acceptance_rate = 0.0;  // accepted drafts / proposed drafts
    double total_ms = 0.0;
    double mtp_ms = 0.0;
    double target_ms = 0.0;
    int final_pos = 0;
    int gpu_enabled = 0;       // 1 when the MTP GPU adapter stayed active
    uint64_t gpu_forwards = 0; // total adapter run() calls (seed/boundary/draft + AB shadow)
    uint64_t gpu_shadow_forwards = 0;   // A/B shadow evaluations (not committed)
    uint64_t gpu_committed_forwards = 0; // committed GPU draft steps (strict/auto)
};

struct Qwen4Config {
    int n_layer = 40;           // trunk layers (MTP layer 40 excluded)
    int hidden = 2048;
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 256;
    int n_experts = 256;
    int n_experts_used = 8;
    int expert_ff = 512;
    int n_ssm_v_heads = 32;
    int n_ssm_k_heads = 16;
    int ssm_head_dim = 128;
    int ssm_conv_k = 4;
    int hc = 4;
    int hc_lr = 256;
    int rope_dim = 64;
    float rope_base = 10000000.0f;
    float rms_eps = 1e-6f;
    int ple_layer = 1;
    int ple_ngram = 3;
    int ple_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int ple_eos_id = 248044;
    int compress_ratio = 4;
    int indexer_top_k = 2048;
    int indexer_heads = 4;
    int indexer_head_dim = 128;
    std::vector<int> compress_ratios; // per trunk layer, 0 for recurrent layers
};

class MtpGpuAdapter;  // GPU migration of the MTP draft block (qwen4_mtp_gpu.*)
struct MtpGpuState;    // adapter pimpl state (qwen4_mtp_gpu_internal.hpp)

class Qwen4Engine {
public:
    struct Impl;
    Qwen4Engine(const GgufModel & model, const Tokenizer & tok, int n_threads = 0,
                bool verbose = false, bool use_gpu = false,
                EngineRuntime * runtime = nullptr);
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine & operator=(const Qwen4Engine &) = delete;

    const Qwen4Config & config() const;
    // Explicit hard reset: clears model/session/expert state and the
    // cross-request prefix cache.
    void reset();
    // Request entry point: reuse a cached token-prefix checkpoint when the
    // new prompt extends a previously processed prefix (GPU MTP path), else
    // fall back to reset().  Call instead of reset() before prefill/generate.
    void prepare_request(const std::vector<int> & prompt_ids, bool for_mtp);
    // Optional one-time preload of the MTP GPU adapter (private draft expert
    // weights / QSA pools) during model initialization, outside first-token
    // latency.  Lazy init still works if this is not called.
    void mtp_preinit();
    // Process one token at the next sequence position and return its full logits.
    const std::vector<float> & forward(int token_id);
    // Batch-prefill Phase 1: process as many leading prompt tokens as possible
    // in M>1 chunks and return the index of the first unprocessed token (0 on
    // fallback).  Caller continues normal forward() from that index so the
    // final prompt logits and token boundary run the canonical path.
    int prefill_batch(const std::vector<int> & prompt_ids);
    int seq_len() const;

    // Greedy speculative decoding with the blk.<n_layer> MTP head (blk.40 on
    // the 40-layer Qwen4 model; the index is read from the model config). The
    // trunk target is authoritative: drafts are verified and the target state
    // is snapshotted / restored to the accepted prefix. Returns the generated
    // token ids (prompt excluded), identical to the non-MTP greedy path.
    std::vector<int> generate_greedy_mtp(const std::vector<int> & prompt_ids,
                                        int max_tokens, int draft_d,
                                        MtpStats * stats = nullptr);

    // Dynamic expert slot-cache / QSA indexer telemetry (JSON).
    std::string expert_stats_json() const;
    std::string qsa_stats_json() const;
    std::string gpu_chain_stats_json() const;
    // W8-04 private MTP-GPU EC/PM telemetry + session signature (JSON fragment).
    std::string mtp_gpu_stats_json() const;
    // Inject the one-token-ahead expert prediction from the CPU sidecar / RPC.
    // Keys are trunk layer ids; values are predicted expert ids. When unset, the
    // built-in recency predictor drives admission and LRU is the fallback.
    void set_expert_prediction(const ExpertPredictionMap & prediction);

private:
    friend class MtpGpuAdapter;
    friend struct MtpGpuState;
    std::unique_ptr<Impl> impl_;
};

} // namespace si