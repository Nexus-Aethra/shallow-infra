// Shallow Infra — Qwen4-35B-A3B (qwen4exp) native reference engine on gfx906 host.
// Uses only Shallow Infra's own GGUF/quant code; HIP kernels are wired in separately.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "tokenizer.hpp"

namespace si {

using ExpertPredictionMap = std::map<int, std::vector<uint16_t>>;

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

class Qwen4Engine {
public:
    Qwen4Engine(const GgufModel & model, const Tokenizer & tok, int n_threads = 0,
                bool verbose = false, bool use_gpu = false);
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine & operator=(const Qwen4Engine &) = delete;

    const Qwen4Config & config() const;
    void reset();
    // Process one token at the next sequence position and return its full logits.
    const std::vector<float> & forward(int token_id);
    int seq_len() const;

    // Dynamic expert slot-cache / QSA indexer telemetry (JSON).
    std::string expert_stats_json() const;
    std::string qsa_stats_json() const;
    // Inject the one-token-ahead expert prediction from the CPU sidecar / RPC.
    // Keys are trunk layer ids; values are predicted expert ids. When unset, the
    // built-in recency predictor drives admission and LRU is the fallback.
    void set_expert_prediction(const ExpertPredictionMap & prediction);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace si