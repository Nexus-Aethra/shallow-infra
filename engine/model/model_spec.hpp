// Shallow Infra — model-agnostic execution spec (ModelSpec / ModelConfig).
//
// The GPU backend, all kernel wrappers (QSA / GDN / vector / MoE), the session
// and paging infrastructure, the expert cache and the GPU runner read every
// shape from a ModelSpec at runtime.  NO generic code may hard-code model
// constants (layer counts, hidden size, head counts, expert counts, ...).
// Qwen4-35B-A3B is only the first preset under configs/qwen4-35b-a3b.json; any
// other model is supported by supplying another config file (+ a family tensor
// adapter in the host binder when its GGUF tensor names differ).
//
// Every required dimension has a neutral zero default: a config must state it
// explicitly and validate_model_spec() rejects missing/inconsistent values.
// Optional features are switched by explicit flags: attention.indexer,
// moe.n_experts/top_k (0 = dense FFN), hc.count (0 = no hyper-connection),
// ple.enabled, mtp.enabled.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace si {

// Per-layer execution kind.  The attention / recurrent details come from the
// model-default specs plus optional per-layer overrides in LayerSpec.
enum class LayerKind : uint8_t {
    Recurrent = 0,  // gated delta-rule / linear attention layer (GDN-style)
    Attention = 1,  // (block-)sparse attention layer with paged KV (+ optional indexer)
    MtpDraft = 2,   // speculative draft block (attention + MoE + private KV)
};

struct RopeSpec {
    int dim = 0;             // partial RoPE width (even, <= head_dim)
    float base = 0.0f;       // theta base
};

struct AttentionSpec {
    int n_heads = 0;
    int n_kv_heads = 0;      // GQA: group size = n_heads / n_kv_heads
    int head_dim = 0;
    float rms_eps = 1e-6f;
    bool output_gate = false; // q projection packed [n_heads][2*head_dim]: q | gate
    // Lightning / block indexer (selects top-k cells, pooled every compress_ratio cells).
    bool indexer = false;
    int indexer_heads = 0;
    int indexer_head_dim = 0;
    int indexer_top_k = 0;   // cells
    int compress_ratio = 1;  // cells per pooled block (kpool)
    // Paged KV cache geometry.
    int page_tokens = 16;    // tokens per logical page
    int kv_dtype = 0;        // 0 = f32, 1 = f16

    int group_size() const { return n_kv_heads > 0 ? n_heads / n_kv_heads : 0; }
    int kv_dim() const { return n_kv_heads * head_dim; }
    int q_dim() const { return n_heads * head_dim * (output_gate ? 2 : 1); }
    int top_pools() const { return compress_ratio > 0 ? indexer_top_k / compress_ratio : 0; }
    float score_scale() const { return head_dim > 0 ? 1.0f / std::sqrt(static_cast<float>(head_dim)) : 0.0f; }
    float indexer_scale() const {
        return indexer_head_dim > 0 ? 1.0f / std::sqrt(static_cast<float>(indexer_head_dim)) : 0.0f;
    }
};

struct RecurrentSpec {
    // Gated delta-rule linear attention.  q/k heads are shared by GQA-style
    // groups: v head hv reads q/k head (hv % n_k_heads).
    int n_v_heads = 0;       // time-step rank (beta/alpha/gate/state count)
    int n_k_heads = 0;       // query/key heads (= group_count)
    int head_dim = 0;        // q/k/v head dim
    int state_dim = 0;       // delta-rule state matrix is [state_dim][head_dim] per v head
    int conv_k = 0;          // depthwise conv kernel width
    int group_count = 0;     // number of q/k groups (must equal n_k_heads when both set)
    float rms_eps = 1e-6f;
    float attn_scale = 0.0f; // 0 -> 1/sqrt(state_dim)
    bool gated_norm = true;  // sigmoid(z) * RMSNorm(delta_out) per v head

    int conv_channels() const { return 2 * n_k_heads * head_dim + n_v_heads * head_dim; }
    int ssm_out_dim() const { return n_v_heads * head_dim; }
    int qk_dim() const { return n_k_heads * head_dim; }
    float scale() const {
        return attn_scale > 0.0f ? attn_scale : (state_dim > 0 ? 1.0f / std::sqrt(static_cast<float>(state_dim)) : 0.0f);
    }
};

struct HcSpec {             // hyper-connection streams; count == 0 -> plain residual, no HC
    int count = 0;
    int low_rank = 0;
    float rms_eps = 1e-6f;
};

struct MoeSpec {
    int n_experts = 0;       // 0 -> dense FFN (single expert, expert_ff = ffn width)
    int top_k = 0;
    int expert_ff = 0;
    bool shared_expert = false;
    int shared_ff = 0;       // 0 -> expert_ff
    bool router_renorm = true;
    float renorm_floor = 6.103515625e-5f;

    int shared_ffn() const { return shared_ff > 0 ? shared_ff : expert_ff; }
};

struct PleSpec {
    bool enabled = false;
    int layer = 0;           // trunk layer index before which PLE is injected
    int ngram = 0;
    int heads = 0;
    int head_dim = 0;
    int conv_k = 0;
    int eos_id = -1;

    int emb_dim() const { return heads * head_dim; }
    int hist_len() const { return (conv_k - 1) * ngram; }
};

struct MtpSpec {
    bool enabled = false;
    int n_blocks = 0;        // draft blocks
    int first_block = 0;     // blk.N index of first draft block
    int eh_proj_streams = 0; // streams concatenated by eh_proj; 0 -> HcSpec.count
};

struct QuantLayout {
    int weight_type = 0;     // default GGUF type for large weights (GgufType numeric)
    int activation_dtype = 0;// 0 = f32, 1 = f16, 2 = bf16
    int kv_dtype = 0;        // 0 = f32, 1 = f16, 2 = int8
    int row_alignment = 32;  // bytes
};

struct LayerSpec {
    LayerKind kind = LayerKind::Attention;
    // Per-layer overrides; -1 means "inherit the model default".
    int n_heads = -1;
    int n_kv_heads = -1;
    int head_dim = -1;
    int indexer_heads = -1;
    int indexer_head_dim = -1;
    int indexer_top_k = -1;
    int compress_ratio = -1;
    int n_v_heads = -1;
    int n_k_heads = -1;
    int state_dim = -1;
    int conv_k = -1;
    int moe_top_k = -1;
    int expert_ff = -1;
    int indexer = -1;        // -1 inherit, 0 off, 1 on
    int has_moe = -1;        // -1 inherit, 0 dense FFN, 1 MoE
    int has_ple = 0;         // 1 = PLE injected before this trunk layer
};

struct ModelSpec {
    std::string name = "unnamed";
    std::string family = "generic";
    int n_layers = 0;        // trunk layers (draft blocks excluded)
    int hidden = 0;
    int vocab_size = 0;
    int max_seq = 0;         // 0 = unspecified
    float rms_eps = 1e-6f;
    RopeSpec rope;
    AttentionSpec attention;
    RecurrentSpec recurrent;
    HcSpec hc;
    MoeSpec moe;
    PleSpec ple;
    MtpSpec mtp;
    QuantLayout quant;
    std::vector<LayerSpec> layers; // size == n_layers after load

    int hc_dim() const { return hc.count * hidden; }
    int ple_dim() const { return hc.count * hidden; }
    int count_kind(LayerKind k) const {
        int n = 0;
        for (const auto & l : layers) if (l.kind == k) ++n;
        return n;
    }
};

// ---- per-layer resolution helpers (apply LayerSpec overrides) ----
AttentionSpec resolved_attention(const ModelSpec & spec, const LayerSpec & layer);
RecurrentSpec resolved_recurrent(const ModelSpec & spec, const LayerSpec & layer);
int resolved_moe_top_k(const ModelSpec & spec, const LayerSpec & layer);
int resolved_expert_ff(const ModelSpec & spec, const LayerSpec & layer);
bool resolved_has_moe(const ModelSpec & spec, const LayerSpec & layer);
bool resolved_indexer(const ModelSpec & spec, const LayerSpec & layer);

// ---- config loading ----
// Config format: JSON object with keys mirroring the structs above (snake_case).
// See configs/qwen4-35b-a3b.json (Qwen4 preset) and configs/tiny-synth.json
// (non-Qwen4 synthetic test preset).  Unknown keys are rejected to catch typos.
bool parse_model_spec_json(const std::string & text, ModelSpec & out, std::string * err);
bool load_model_spec_file(const std::string & path, ModelSpec & out, std::string * err);
bool validate_model_spec(const ModelSpec & spec, std::string * err);

// Resolve the effective KV dtype (0=f32, 1=f16) from the model spec with
// explicit runtime overrides: SI_KV_FP16=1/0 and SI_KV_FP32=1 take precedence
// over attention.kv_dtype so the default (FP16 on Qwen4) can be A/B'd or
// rolled back to the FP32 reference path without editing the config.
int resolveKvDtype(int spec_kv_dtype);
std::string model_spec_summary(const ModelSpec & spec);

} // namespace si