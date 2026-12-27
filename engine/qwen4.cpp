#include "qwen4.hpp"
#include "gpu.hpp"
#include <unordered_map>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace si {

namespace {

inline float sigmoidf_fast(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}
inline float siluf(float x) {
    return x * sigmoidf_fast(x);
}
inline float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void rmsnorm(const float * x, const float * w, int n, float eps, float * y) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

void rmsnorm_inplace(float * x, const float * w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) x[i] *= inv;
    }
}

void l2norm_inplace(float * x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss) + eps);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// NEOX partial RoPE. Qwen4 text positions have identical axes, so IMRoPE reduces to this.
void rope_partial(float * x, int head_dim, int pos, int rope_dim, float freq_base) {
    (void)head_dim;
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dim));
    float theta = float(pos);
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

} // namespace

struct Qwen4Engine::Impl {
    struct GdnW {
        const Tensor * qkv_gate = nullptr;
        const Tensor * ssm_out = nullptr;
        const Tensor * beta_alpha = nullptr;
        const Tensor * conv_weight = nullptr; // F32 [conv_k, conv_channels], channel-major
        const float * ssm_a = nullptr;
        const float * dt_bias = nullptr;
        const float * ssm_norm = nullptr;
    };
    struct QsaW {
        const Tensor * wq = nullptr;
        const Tensor * wk = nullptr;
        const Tensor * wv = nullptr;
        const Tensor * wo = nullptr;
        const float * q_norm = nullptr;
        const float * k_norm = nullptr;
    };
    struct HcW {
        const float * norm = nullptr;       // F32 [hc*hidden]
        const Tensor * down_inject = nullptr; // Q8_0 [hc*hidden, hc_lr+hc]
        const Tensor * up = nullptr;        // Q8_0 [hc_lr, hc*hidden]
        const Tensor * head_down = nullptr; // for output head: [hc*hidden, hc_lr]
    };
    struct MoeW {
        const Tensor * router = nullptr;      // F32 [hidden, n_experts]
        const float * shexp_gate_inp = nullptr; // F32 [hidden]
        const Tensor * gate_shexp = nullptr;  // [hidden, expert_ff]
        const Tensor * up_shexp = nullptr;
        const Tensor * down_shexp = nullptr;  // [expert_ff, hidden]
        const Tensor * gate_exps = nullptr;   // [hidden, expert_ff, n_experts]
        const Tensor * up_exps = nullptr;
        const Tensor * down_exps = nullptr;   // [expert_ff, hidden, n_experts]
    };
    struct LayerW {
        bool recr = false;
        int gdn_idx = -1;
        int qsa_idx = -1;
        HcW hc_attn;
        HcW hc_ffn;
        GdnW gdn;
        QsaW qsa;
        MoeW moe;
    };
    struct GdnState {
        std::vector<float> conv_hist; // [conv_channels][conv_k-1]
        std::vector<float> ssm;       // [32][128][128] (row-major transposed state M[j][i])
    };
    struct QsaState {
        std::vector<float> k_cache; // [tokens][512]
        std::vector<float> v_cache;
    };

    const GgufModel & model;
    const Tokenizer & tok;
    Qwen4Config cfg;
    std::vector<LayerW> layers;
    std::vector<GdnState> gdn_states;
    std::vector<QsaState> qsa_states;

    // PLE weights / metadata.
    const Tensor * tok_embd = nullptr;
    const Tensor * ple_table = nullptr;
    const Tensor * ple_key = nullptr;
    const Tensor * ple_value = nullptr;
    const Tensor * ple_conv = nullptr;
    const float * ple_norm_key = nullptr;
    const float * ple_norm_query = nullptr;
    const float * ple_norm_conv = nullptr;
    std::vector<float> ple_conv_w; // decoded F16 [hc_dim][ple_conv_k]
    std::vector<float> ple_hist;   // [hc_dim][(ple_conv_k-1)*ple_ngram]
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vocab_sizes;
    std::vector<uint64_t> ple_multipliers;

    // Output head + output weight.
    const float * head_norm = nullptr;
    const Tensor * head_down = nullptr;
    const Tensor * head_up = nullptr;
    const Tensor * output_weight = nullptr;

    std::vector<int> history;
    std::vector<float> logits;
    int pos = 0;
    bool verbose = false;
    int hc_dim = 8192;
    int gdn_conv_channels() const {
        return 2 * cfg.n_ssm_k_heads * cfg.ssm_head_dim + cfg.n_ssm_v_heads * cfg.ssm_head_dim;
    }
    int ple_hist_len() const { return (cfg.ple_conv_k - 1) * cfg.ple_ngram; }
    bool dump_enabled = false;
    std::string dump_dir;
    bool use_gpu = false;
    GpuHandle * gpu = nullptr;
    std::unordered_map<const uint8_t *, void *> gpu_weights;
    std::unordered_map<const uint8_t *, void *> gpu_experts;
    std::vector<std::pair<void *, size_t>> gpu_owned;
    mutable uint64_t gpu_calls = 0;
    mutable uint64_t cpu_calls = 0;

    void dump_i32(const std::string & name, int il, const int * data, size_t n) {
        if (!dump_enabled) return;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/pos%d_%s_%d.bin", dump_dir.c_str(), pos, name.c_str(), il);
        FILE * f = std::fopen(path, "wb");
        if (!f) return;
        std::fwrite(data, sizeof(int), n, f);
        std::fclose(f);
    }
    void dump(const std::string & name, int il, const float * data, size_t n) {
        if (!dump_enabled) return;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/pos%d_%s_%d.bin", dump_dir.c_str(), pos, name.c_str(), il);
        FILE * f = std::fopen(path, "wb");
        if (!f) return;
        std::fwrite(data, sizeof(float), n, f);
        std::fclose(f);
    }

    Impl(const GgufModel & m, const Tokenizer & t, int n_threads, bool vb, bool gpu_requested)
        : model(m), tok(t), verbose(vb), use_gpu(gpu_requested) {
        if (n_threads > 0) {
#ifdef _OPENMP
            omp_set_num_threads(n_threads);
#endif
        }
        const char * dd = std::getenv("SI_DUMP_DIR");
        if (dd && *dd) { dump_enabled = true; dump_dir = dd; }
        parse_config();
        bind_weights();
        reset_state();
        if (use_gpu) init_gpu();
    }

    ~Impl() {
        if (gpu) {
            for (auto & own : gpu_owned) gpu_free_weight(gpu, own.first, own.second);
            gpu_owned.clear();
            gpu_destroy(gpu);
            gpu = nullptr;
        }
    }

    void init_gpu() {
        char err[256] = {0};
        gpu = gpu_create_hip(err, sizeof(err));
        if (!gpu) {
            std::fprintf(stderr, "[engine] GPU init failed: %s (falling back to CPU)\n", err);
            use_gpu = false;
            return;
        }
        auto own = [&](void * dev, size_t nbytes) {
            try {
                gpu_owned.emplace_back(dev, nbytes);
            } catch (...) {
                gpu_free_weight(gpu, dev, nbytes);
                throw;
            }
        };
        try {
            size_t skipped = 0;
            for (const Tensor * tp : model.all_tensors()) {
                const Tensor & t = *tp;
                if (t.name.rfind("blk.40.", 0) == 0) continue;
                if (t.name.find("_exps.weight") != std::string::npos) continue;
                if (!(t.type == GgufType::Q8_0 || t.type == GgufType::Q4_K ||
                      t.type == GgufType::Q5_K || t.type == GgufType::Q6_K)) continue;
                if (t.nbytes < 64 * 1024) continue;
                void * dev = gpu_upload(gpu, t.data, (size_t)t.nbytes);
                if (!dev) {
                    ++skipped;
                    continue;
                }
                own(dev, (size_t)t.nbytes);
                gpu_weights.emplace(t.data, dev);
            }
            int expert_layers = 0;
            const char * el = std::getenv("SI_GPU_EXPERT_LAYERS");
            if (el && *el) {
                const int want = (std::strcmp(el, "all") == 0) ? cfg.n_layer : std::atoi(el);
                for (int il = 0; il < want && il < cfg.n_layer; ++il) {
                    char nm[3][96];
                    std::snprintf(nm[0], sizeof(nm[0]), "blk.%d.ffn_gate_exps.weight", il);
                    std::snprintf(nm[1], sizeof(nm[1]), "blk.%d.ffn_up_exps.weight", il);
                    std::snprintf(nm[2], sizeof(nm[2]), "blk.%d.ffn_down_exps.weight", il);
                    const Tensor * ts[3] = { model.find_tensor(nm[0]), model.find_tensor(nm[1]), model.find_tensor(nm[2]) };
                    if (!ts[0] || !ts[1] || !ts[2]) break;
                    void * dev[3] = { nullptr, nullptr, nullptr };
                    bool ok = true;
                    for (int j = 0; j < 3; ++j) {
                        dev[j] = gpu_upload(gpu, ts[j]->data, (size_t)ts[j]->nbytes);
                        if (!dev[j]) { ok = false; break; }
                    }
                    if (!ok) {
                        for (int j = 0; j < 3; ++j) if (dev[j]) {
                            gpu_free_weight(gpu, dev[j], (size_t)ts[j]->nbytes);
                        }
                        break;
                    }
                    for (int j = 0; j < 3; ++j) own(dev[j], (size_t)ts[j]->nbytes);
                    for (int j = 0; j < 3; ++j) {
                        const Tensor & t = *ts[j];
                        const size_t stride = (size_t)t.dims[1] * t.row_bytes();
                        for (int e = 0; e < cfg.n_experts; ++e) {
                            const uint8_t * hp = t.data + (size_t)e * stride;
                            uint8_t * dp = static_cast<uint8_t *>(dev[j]) + (size_t)e * stride;
                            gpu_experts.emplace(hp, dp);
                        }
                    }
                    ++expert_layers;
                }
            }
            if (verbose) {
                std::fprintf(stderr, "[engine] GPU gfx906 offload: %zu tensors + %d expert layers (%zu slices), %.2f MB (skipped=%zu)\n",
                             gpu_weights.size(), expert_layers, gpu_experts.size(),
                             double(gpu_bytes_used(gpu)) / (1024.0 * 1024.0), skipped);
            }
        } catch (...) {
            for (auto & own_pair : gpu_owned) gpu_free_weight(gpu, own_pair.first, own_pair.second);
            gpu_owned.clear();
            gpu_weights.clear();
            gpu_experts.clear();
            gpu_destroy(gpu);
            gpu = nullptr;
            use_gpu = false;
            throw;
        }
    }

    static const Tensor & need(const GgufModel & m, const std::string & name) {
        return m.tensor(name);
    }

    void parse_config() {
        cfg.n_layer = (int)model.meta_u64("qwen4exp.block_count", 41) -
                      (int)model.meta_u64("qwen4exp.nextn_predict_layers", 1);
        cfg.hidden = (int)model.meta_u64("qwen4exp.embedding_length", 2048);
        cfg.n_heads = (int)model.meta_u64("qwen4exp.attention.head_count", 16);
        cfg.n_kv_heads = (int)model.meta_u64("qwen4exp.attention.head_count_kv", 2);
        cfg.head_dim = (int)model.meta_u64("qwen4exp.attention.key_length", 256);
        cfg.n_experts = (int)model.meta_u64("qwen4exp.expert_count", 256);
        cfg.n_experts_used = (int)model.meta_u64("qwen4exp.expert_used_count", 8);
        cfg.expert_ff = (int)model.meta_u64("qwen4exp.expert_feed_forward_length", 512);
        cfg.n_ssm_v_heads = (int)model.meta_u64("qwen4exp.ssm.time_step_rank", 32);
        cfg.n_ssm_k_heads = (int)model.meta_u64("qwen4exp.ssm.group_count", 16);
        cfg.ssm_head_dim = (int)model.meta_u64("qwen4exp.ssm.state_size", 128);
        cfg.ssm_conv_k = (int)model.meta_u64("qwen4exp.ssm.conv_kernel", 4);
        cfg.hc = (int)model.meta_u64("qwen4exp.hyper_connection.count", 4);
        cfg.hc_lr = (int)model.meta_u64("qwen4exp.hyper_connection.low_rank", 256);
        cfg.rope_dim = (int)model.meta_u64("qwen4exp.rope.dimension_count", 64);
        cfg.rope_base = (float)model.meta_f64("qwen4exp.rope.freq_base", 10000000.0);
        cfg.rms_eps = (float)model.meta_f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.ple_ngram = (int)model.meta_u64("qwen4exp.ple.ngram_size", 3);
        cfg.ple_head_dim = (int)model.meta_u64("qwen4exp.embedding_length_per_layer_input", 128);
        cfg.ple_conv_k = (int)model.meta_u64("qwen4exp.ple.conv_kernel", 4);
        cfg.ple_eos_id = (int)model.meta_u64("qwen4exp.ple.eos_token_id", tok.ple_eos_id());
        const int heads_per_ngram = (int)model.meta_u64("qwen4exp.ple.heads_per_ngram", 8);
        cfg.ple_heads = (cfg.ple_ngram - 1) * heads_per_ngram;
        cfg.compress_ratio = 4;
        cfg.indexer_top_k = (int)model.meta_u64("qwen4exp.attention.indexer.top_k", 2048);
        if (model.meta().count("qwen4exp.ple.layers")) {
            const auto & v = model.meta().at("qwen4exp.ple.layers");
            if (!v.ai.empty()) cfg.ple_layer = (int)v.ai[0];
            else if (!v.au.empty()) cfg.ple_layer = (int)v.au[0];
        }
        hc_dim = cfg.hc * cfg.hidden;

        // PLE hash tables.
        const auto & off = model.meta_at("qwen4exp.ple.head_offsets");
        const auto & vsz = model.meta_at("qwen4exp.ple.head_vocab_sizes");
        const auto & mul = model.meta_at("qwen4exp.ple.layer_multipliers");
        ple_offsets = off.au;
        ple_vocab_sizes = vsz.au;
        ple_multipliers = mul.au;
        if ((int)ple_offsets.size() != cfg.ple_heads ||
            (int)ple_vocab_sizes.size() != cfg.ple_heads ||
            (int)ple_multipliers.size() < cfg.ple_ngram) {
            throw std::runtime_error("unexpected PLE metadata sizes");
        }

        // Recurrent layer mask from metadata if present.
        std::vector<bool> recr(cfg.n_layer, false);
        auto it = model.meta().find("qwen4exp.attention.recurrent_layers");
        if (it != model.meta().end() && (int)it->second.ab.size() >= cfg.n_layer) {
            for (int i = 0; i < cfg.n_layer; ++i) recr[i] = it->second.ab[i] != 0;
        } else {
            for (int i = 0; i < cfg.n_layer; ++i) recr[i] = (i % 4 != 3);
        }

        int gi = 0, qi = 0;
        layers.resize(cfg.n_layer);
        for (int il = 0; il < cfg.n_layer; ++il) {
            auto & L = layers[il];
            L.recr = recr[il];
            const std::string p = "blk." + std::to_string(il) + ".";
            L.hc_attn.norm = (const float *)need(model, p + "hc_attn_norm.weight").data;
            L.hc_attn.down_inject = &need(model, p + "hc_attn_down_inject.weight");
            L.hc_attn.up = &need(model, p + "hc_attn_up.weight");
            L.hc_ffn.norm = (const float *)need(model, p + "hc_ffn_norm.weight").data;
            L.hc_ffn.down_inject = &need(model, p + "hc_ffn_down_inject.weight");
            L.hc_ffn.up = &need(model, p + "hc_ffn_up.weight");

            if (L.recr) {
                L.gdn_idx = gi++;
                L.gdn.qkv_gate = &need(model, p + "attn_qkv_gate.weight");
                L.gdn.ssm_out = &need(model, p + "ssm_out.weight");
                L.gdn.beta_alpha = &need(model, p + "ssm_beta_alpha.weight");
                L.gdn.conv_weight = &need(model, p + "ssm_conv1d.weight");
                L.gdn.ssm_a = (const float *)need(model, p + "ssm_a").data;
                L.gdn.dt_bias = (const float *)need(model, p + "ssm_dt.bias").data;
                L.gdn.ssm_norm = (const float *)need(model, p + "ssm_norm.weight").data;
            } else {
                L.qsa_idx = qi++;
                L.qsa.wq = &need(model, p + "attn_q.weight");
                L.qsa.wk = &need(model, p + "attn_k.weight");
                L.qsa.wv = &need(model, p + "attn_v.weight");
                L.qsa.wo = &need(model, p + "attn_output.weight");
                L.qsa.q_norm = (const float *)need(model, p + "attn_q_norm.weight").data;
                L.qsa.k_norm = (const float *)need(model, p + "attn_k_norm.weight").data;
            }

            L.moe.router = &need(model, p + "ffn_gate_inp.weight");
            L.moe.shexp_gate_inp = (const float *)need(model, p + "ffn_gate_inp_shexp.weight").data;
            L.moe.gate_shexp = &need(model, p + "ffn_gate_shexp.weight");
            L.moe.up_shexp = &need(model, p + "ffn_up_shexp.weight");
            L.moe.down_shexp = &need(model, p + "ffn_down_shexp.weight");
            L.moe.gate_exps = &need(model, p + "ffn_gate_exps.weight");
            L.moe.up_exps = &need(model, p + "ffn_up_exps.weight");
            L.moe.down_exps = &need(model, p + "ffn_down_exps.weight");
        }
        gdn_states.resize((size_t)gi);
        qsa_states.resize((size_t)qi);
    }

    void bind_weights() {
        tok_embd = &need(model, "token_embd.weight");
        ple_table = &need(model, "per_layer_token_embd.weight");
        const std::string p = "blk." + std::to_string(cfg.ple_layer) + ".";
        ple_key = &need(model, p + "ple_key.weight");
        ple_value = &need(model, p + "ple_value.weight");
        ple_conv = &need(model, p + "ple_conv1d.weight");
        ple_norm_key = (const float *)need(model, p + "ple_norm_key.weight").data;
        ple_norm_query = (const float *)need(model, p + "ple_norm_query.weight").data;
        ple_norm_conv = (const float *)need(model, p + "ple_norm_conv.weight").data;

        ple_conv_w.resize((size_t)cfg.ple_conv_k * hc_dim);
        dequantize_row(ple_conv->data, ple_conv->type, (size_t)cfg.ple_conv_k * hc_dim, ple_conv_w.data());

        head_norm = (const float *)need(model, "output_hc_norm.weight").data;
        head_down = &need(model, "output_hc_down.weight");
        head_up = &need(model, "output_hc_up.weight");
        output_weight = &need(model, "output.weight");
    }

    void reset_state() {
        for (auto & g : gdn_states) {
            g.conv_hist.assign((size_t)gdn_conv_channels() * (cfg.ssm_conv_k - 1), 0.0f);
            g.ssm.assign((size_t)cfg.n_ssm_v_heads * cfg.ssm_head_dim * cfg.ssm_head_dim, 0.0f);
        }
        for (auto & q : qsa_states) {
            q.k_cache.clear();
            q.v_cache.clear();
        }
        ple_hist.assign((size_t)hc_dim * ple_hist_len(), 0.0f);
        mixed_.assign((size_t)cfg.hidden, 0.0f);
        history.clear();
        pos = 0;
        logits.clear();
    }

    void matvec_raw(const uint8_t * base, GgufType type, uint64_t cols, uint64_t rows,
                    const float * x, float * y) const {
        if (use_gpu && gpu && cols <= 1048576 && rows <= 1048576 && cols * rows >= 262144) {
            void * dev = nullptr;
            auto it = gpu_weights.find(base);
            if (it != gpu_weights.end()) dev = it->second;
            if (!dev) {
                auto ie = gpu_experts.find(base);
                if (ie != gpu_experts.end()) dev = ie->second;
            }
            if (dev && gpu_gemv(gpu, dev, (int)type, (int)rows, (int)cols, x, y)) {
                ++gpu_calls;
                return;
            }
        }
        ++cpu_calls;
        const size_t rb = type_row_bytes(type, (size_t)cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(rows >= 32)
#endif
        for (int64_t r = 0; r < (int64_t)rows; ++r) {
            y[r] = row_dot(base + (size_t)r * rb, type, (size_t)cols, x);
        }
    }

    void matvec(const Tensor & t, const float * x, float * y) const {
        matvec_raw(t.data, t.type, t.ne0(), t.rows(), x, y);
    }

    const uint8_t * expert_ptr(const Tensor & t, int e) const {
        const uint64_t rows_per_expert = t.dims[1];
        return t.data + (uint64_t)e * (rows_per_expert * t.row_bytes());
    }

    // Hyper-connection mix. If down_inject is provided, its last hc rows yield inject[hc];
    // otherwise down is the plain [hc*hidden, hc_lr] matrix and inject is left at zero.
    void hc_mix(const std::vector<float> & res, const HcW & w, std::vector<float> & inject,
                const char * tag, int il) {
        std::vector<float> xn((size_t)hc_dim);
        for (int c = 0; c < cfg.hc; ++c) {
            rmsnorm(res.data() + (size_t)c * cfg.hidden, w.norm + (size_t)c * cfg.hidden,
                    cfg.hidden, cfg.rms_eps, xn.data() + (size_t)c * cfg.hidden);
        }
        dump(std::string("hc_norm_") + tag, il, xn.data(), xn.size());
        std::vector<float> lo((size_t)cfg.hc_lr);
        if (w.down_inject) {
            std::vector<float> li((size_t)(cfg.hc_lr + cfg.hc));
            matvec(*w.down_inject, xn.data(), li.data());
            const float scale = 1.0f / float(cfg.hc);
            for (int i = 0; i < cfg.hc_lr; ++i) lo[i] = siluf(li[i] * scale);
            inject.assign((size_t)cfg.hc, 0.0f);
            for (int c = 0; c < cfg.hc; ++c) inject[c] = li[cfg.hc_lr + c] * scale;
        } else {
            std::vector<float> tmp((size_t)cfg.hc_lr);
            matvec(*w.head_down, xn.data(), tmp.data());
            const float scale = 1.0f / float(cfg.hc);
            for (int i = 0; i < cfg.hc_lr; ++i) lo[i] = siluf(tmp[i] * scale);
            inject.assign((size_t)cfg.hc, 0.0f);
        }
        std::vector<float> gate((size_t)hc_dim);
        matvec(*w.up, lo.data(), gate.data());
        std::fill(mixed_.begin(), mixed_.end(), 0.0f);
        for (int c = 0; c < cfg.hc; ++c) {
            for (int d = 0; d < cfg.hidden; ++d) {
                const size_t idx = (size_t)c * cfg.hidden + d;
                mixed_[d] += xn[idx] * sigmoidf_fast(gate[idx]);
            }
        }
        const float inv_hc = 1.0f / float(cfg.hc);
        for (int d = 0; d < cfg.hidden; ++d) mixed_[d] *= inv_hc;
        dump(std::string("hc_mixed_") + tag, il, mixed_.data(), mixed_.size());
    }

    void hc_combine(std::vector<float> & res, const std::vector<float> & block,
                    const std::vector<float> & inject) {
        for (int c = 0; c < cfg.hc; ++c) {
            const float g = 2.0f * sigmoidf_fast(inject[c]);
            float * rc = res.data() + (size_t)c * cfg.hidden;
            for (int d = 0; d < cfg.hidden; ++d) rc[d] += block[d] * g;
        }
    }

    void compute_ple_emb(int token_id, std::vector<float> & emb) {
        emb.resize((size_t)cfg.ple_heads * cfg.ple_head_dim);
        std::vector<int> ctx((size_t)cfg.ple_ngram, cfg.ple_eos_id);
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < cfg.ple_ngram; ++s) {
            if (cut || pos < s) {
                ctx[s] = cfg.ple_eos_id;
                cut = true;
            } else {
                int prev = history[history.size() - (size_t)s];
                if (prev == cfg.ple_eos_id) {
                    ctx[s] = cfg.ple_eos_id;
                    cut = true;
                } else {
                    ctx[s] = prev;
                }
            }
        }
        const int row_elems = cfg.ple_head_dim;
        const int per_gram = cfg.ple_heads / (cfg.ple_ngram - 1);
        for (int n = 2; n <= cfg.ple_ngram; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)ctx[0] * ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)ctx[(size_t)j] * ple_multipliers[(size_t)j];
            }
            const int base_h = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base_h + g;
                const uint64_t idx = (mixed % ple_vocab_sizes[(size_t)h]) + ple_offsets[(size_t)h];
                dequantize_row(ple_table->row_ptr(idx), ple_table->type, (size_t)row_elems,
                               emb.data() + (size_t)h * row_elems);
            }
        }
        dump("ple_embd", -1, emb.data(), emb.size());
    }

    void apply_ple(std::vector<float> & res, const std::vector<float> & emb) {
        std::vector<float> key((size_t)hc_dim);
        std::vector<float> value((size_t)cfg.hidden);
        matvec(*ple_key, emb.data(), key.data());
        matvec(*ple_value, emb.data(), value.data());

        std::vector<float> qnorm((size_t)hc_dim);
        std::vector<float> gated((size_t)hc_dim);
        std::vector<float> gate_vals((size_t)cfg.hc);
        for (int c = 0; c < cfg.hc; ++c) {
            const size_t off = (size_t)c * cfg.hidden;
            rmsnorm_inplace(key.data() + off, ple_norm_key + off, cfg.hidden, cfg.rms_eps);
            rmsnorm(res.data() + off, ple_norm_query + off, cfg.hidden, cfg.rms_eps,
                    qnorm.data() + off);
            double dot = 0.0;
            for (int d = 0; d < cfg.hidden; ++d) dot += double(key[off + d]) * qnorm[off + d];
            const float s = float(dot) / std::sqrt(float(cfg.hidden));
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            const float g = sigmoidf_fast(sgn * mag);
            gate_vals[(size_t)c] = g;
            for (int d = 0; d < cfg.hidden; ++d) gated[off + d] = value[d] * g;
        }
        dump("ple_gate", cfg.ple_layer, gate_vals.data(), gate_vals.size());
        dump("ple_gated_value", cfg.ple_layer, gated.data(), gated.size());

        std::vector<float> xnorm((size_t)hc_dim);
        for (int c = 0; c < cfg.hc; ++c) {
            const size_t off = (size_t)c * cfg.hidden;
            rmsnorm(gated.data() + off, ple_norm_conv + off, cfg.hidden, cfg.rms_eps,
                    xnorm.data() + off);
        }

        const int hist_len = ple_hist_len();
        const int dil = cfg.ple_ngram;
        std::vector<float> conv_out((size_t)hc_dim);
        for (int ch = 0; ch < hc_dim; ++ch) {
            float * h = ple_hist.data() + (size_t)ch * hist_len;
            const float cur = xnorm[(size_t)ch];
            float y = 0.0f;
            for (int k = 0; k < cfg.ple_conv_k; ++k) {
                const float xin = (k == cfg.ple_conv_k - 1)
                                      ? cur
                                      : h[(size_t)k * dil];
                y += ple_conv_w[(size_t)ch * cfg.ple_conv_k + k] * xin;
            }
            for (int i = 0; i + 1 < hist_len; ++i) h[i] = h[i + 1];
            h[hist_len - 1] = cur;
            const float cv = siluf(y);
            conv_out[(size_t)ch] = cv;
            res[(size_t)ch] += gated[(size_t)ch] + cv;
        }
        dump("ple_conv_out", cfg.ple_layer, conv_out.data(), conv_out.size());
    }

    std::vector<float> gdn_forward(const LayerW & L, int il) {
        GdnState & st = gdn_states[(size_t)L.gdn_idx];
        const int hidden = cfg.hidden;
        const int conv_channels = gdn_conv_channels();
        const int n_qk = cfg.n_ssm_k_heads * cfg.ssm_head_dim; // 2048
        const int n_v = cfg.n_ssm_v_heads * cfg.ssm_head_dim;  // 4096
        const int hd = cfg.ssm_head_dim;
        const int nv = cfg.n_ssm_v_heads;

        std::vector<float> qkvz((size_t)(conv_channels + n_v));
        matvec(*L.gdn.qkv_gate, cur_.data(), qkvz.data());
        std::vector<float> ba((size_t)(nv * 2));
        matvec(*L.gdn.beta_alpha, cur_.data(), ba.data());
        dump("beta_alpha", il, ba.data(), ba.size());
        dump("qkvz", il, qkvz.data(), qkvz.size());

        std::vector<float> beta((size_t)nv), gate((size_t)nv);
        for (int h = 0; h < nv; ++h) {
            beta[(size_t)h] = sigmoidf_fast(ba[(size_t)h]);
            const float a = softplusf(ba[(size_t)nv + h] + L.gdn.dt_bias[h]) * L.gdn.ssm_a[h];
            gate[(size_t)h] = a;
        }

        std::vector<float> conv_out((size_t)conv_channels);
        const float * cw = (const float *)L.gdn.conv_weight->data;
        const int hs = cfg.ssm_conv_k - 1;
        for (int c = 0; c < conv_channels; ++c) {
            float * h = st.conv_hist.data() + (size_t)c * hs;
            float y = cw[(size_t)c * cfg.ssm_conv_k + (cfg.ssm_conv_k - 1)] * qkvz[(size_t)c];
            for (int k = 0; k < hs; ++k) y += cw[(size_t)c * cfg.ssm_conv_k + k] * h[k];
            for (int k = 0; k + 1 < hs; ++k) h[k] = h[k + 1];
            h[hs - 1] = qkvz[(size_t)c];
            conv_out[(size_t)c] = siluf(y);
        }
        dump("conv_output_silu", il, conv_out.data(), conv_out.size());

        float * q = conv_out.data();
        float * k = conv_out.data() + n_qk;
        float * v = conv_out.data() + 2 * n_qk;
        for (int h = 0; h < cfg.n_ssm_k_heads; ++h) {
            l2norm_inplace(q + (size_t)h * hd, hd, cfg.rms_eps);
            l2norm_inplace(k + (size_t)h * hd, hd, cfg.rms_eps);
        }

        std::vector<float> delta_out((size_t)n_v, 0.0f);
        const float attn_scale = 1.0f / std::sqrt(float(hd));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int hv = 0; hv < nv; ++hv) {
            const int qk_head = hv % cfg.n_ssm_k_heads;
            const float * qv = q + (size_t)qk_head * hd;
            const float * kv = k + (size_t)qk_head * hd;
            const float * vv = v + (size_t)hv * hd;
            float * M = st.ssm.data() + (size_t)hv * hd * hd;
            const float decay = std::exp(gate[(size_t)hv]);
            const float b = beta[(size_t)hv];
            for (int j = 0; j < hd; ++j) {
                float * row = M + (size_t)j * hd;
                for (int i = 0; i < hd; ++i) row[i] *= decay;
                float dot = 0.0f;
                for (int i = 0; i < hd; ++i) dot += row[i] * kv[i];
                const float d = (vv[j] - dot) * b;
                for (int i = 0; i < hd; ++i) row[i] += d * kv[i];
            }
            float * outh = delta_out.data() + (size_t)hv * hd;
            for (int j = 0; j < hd; ++j) {
                const float * row = M + (size_t)j * hd;
                float dot = 0.0f;
                for (int i = 0; i < hd; ++i) dot += row[i] * qv[i];
                outh[j] = dot * attn_scale;
            }
        }

        // gated RMSNorm: sigmoid(z) * RMSNorm(delta_out), per v-head.
        std::vector<float> gated((size_t)n_v);
        for (int hv = 0; hv < nv; ++hv) {
            const float * x = delta_out.data() + (size_t)hv * hd;
            const float * z = qkvz.data() + conv_channels + (size_t)hv * hd;
            double ss = 0.0;
            for (int i = 0; i < hd; ++i) ss += double(x[i]) * x[i];
            const float inv = 1.0f / std::sqrt(float(ss / hd) + cfg.rms_eps);
            for (int i = 0; i < hd; ++i) {
                gated[(size_t)hv * hd + i] = x[i] * inv * L.gdn.ssm_norm[i] * sigmoidf_fast(z[i]);
            }
        }
        dump("gdn_delta", il, delta_out.data(), delta_out.size());
        dump("final_output", il, gated.data(), gated.size());
        std::vector<float> out((size_t)hidden);
        matvec(*L.gdn.ssm_out, gated.data(), out.data());
        dump("linear_attn_out", il, out.data(), out.size());
        return out;
    }

    std::vector<float> qsa_forward(const LayerW & L, int il) {
        QsaState & st = qsa_states[(size_t)L.qsa_idx];
        const int hd = cfg.head_dim;
        const int nq = cfg.n_heads;
        const int nkv = cfg.n_kv_heads;
        const int kv_dim = nkv * hd;
        const int q_dim = nq * hd;
        if ((int)(st.k_cache.size() / (size_t)kv_dim) != pos) {
            throw std::runtime_error("QSA KV cache out of sync with position");
        }
        std::vector<float> qpacked((size_t)(q_dim * 2));
        std::vector<float> kcur((size_t)kv_dim);
        std::vector<float> vcur((size_t)kv_dim);
        matvec(*L.qsa.wq, cur_.data(), qpacked.data());
        matvec(*L.qsa.wk, cur_.data(), kcur.data());
        matvec(*L.qsa.wv, cur_.data(), vcur.data());

        for (int h = 0; h < nq; ++h) {
            float * q = qpacked.data() + (size_t)h * (2 * hd);
            rmsnorm_inplace(q, L.qsa.q_norm, hd, cfg.rms_eps);
            rope_partial(q, hd, pos, cfg.rope_dim, cfg.rope_base);
        }
        for (int h = 0; h < nkv; ++h) {
            float * k = kcur.data() + (size_t)h * hd;
            rmsnorm_inplace(k, L.qsa.k_norm, hd, cfg.rms_eps);
            rope_partial(k, hd, pos, cfg.rope_dim, cfg.rope_base);
        }
        st.k_cache.insert(st.k_cache.end(), kcur.begin(), kcur.end());
        st.v_cache.insert(st.v_cache.end(), vcur.begin(), vcur.end());
        const int n = pos + 1;

        std::vector<float> attn((size_t)q_dim, 0.0f);
        const float scale = 1.0f / std::sqrt(float(hd));
        const int group = nq / nkv;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < nq; ++h) {
            const int kvh = h / group;
            const float * q = qpacked.data() + (size_t)h * (2 * hd);
            std::vector<float> scores((size_t)n);
            float mx = -INFINITY;
            for (int t = 0; t < n; ++t) {
                const float * k = st.k_cache.data() + (size_t)t * kv_dim + (size_t)kvh * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += q[d] * k[d];
                scores[(size_t)t] = dot * scale;
                mx = std::max(mx, scores[(size_t)t]);
            }
            float sum = 0.0f;
            for (int t = 0; t < n; ++t) {
                scores[(size_t)t] = std::exp(scores[(size_t)t] - mx);
                sum += scores[(size_t)t];
            }
            const float inv = 1.0f / sum;
            float * outh = attn.data() + (size_t)h * hd;
            for (int t = 0; t < n; ++t) {
                const float p = scores[(size_t)t] * inv;
                if (p == 0.0f) continue;
                const float * v = st.v_cache.data() + (size_t)t * kv_dim + (size_t)kvh * hd;
                for (int d = 0; d < hd; ++d) outh[d] += p * v[d];
            }
            const float * g = q + hd; // gate sits right after the 256-d query in each head
            for (int d = 0; d < hd; ++d) outh[d] *= sigmoidf_fast(g[d]);
        }
        dump("kqv_out", il, attn.data(), attn.size());
        std::vector<float> out((size_t)cfg.hidden);
        matvec(*L.qsa.wo, attn.data(), out.data());
        dump("linear_attn_out", il, out.data(), out.size());
        return out;
    }

    std::vector<float> moe_forward(const LayerW & L, int il) {
        const int hidden = cfg.hidden;
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        const int ff = cfg.expert_ff;

        std::vector<float> logits_r((size_t)n_exp);
        matvec(*L.moe.router, cur_.data(), logits_r.data());
        float mx = *std::max_element(logits_r.begin(), logits_r.end());
        double sum_e = 0.0;
        for (int e = 0; e < n_exp; ++e) {
            logits_r[(size_t)e] = std::exp(logits_r[(size_t)e] - mx);
            sum_e += logits_r[(size_t)e];
        }
        for (int e = 0; e < n_exp; ++e) logits_r[(size_t)e] = float(logits_r[(size_t)e] / sum_e);
        dump("ffn_moe_probs", il, logits_r.data(), logits_r.size());

        std::vector<int> idx((size_t)n_exp);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int a, int b) { return logits_r[(size_t)a] > logits_r[(size_t)b]; });
        dump_i32("ffn_moe_topk", il, idx.data(), (size_t)topk);

        double wsum = 0.0;
        for (int k = 0; k < topk; ++k) wsum += logits_r[(size_t)idx[(size_t)k]];
        if (wsum < 6.103515625e-5) wsum = 6.103515625e-5;
        std::vector<float> wdump((size_t)topk);
        for (int k = 0; k < topk; ++k) wdump[(size_t)k] = float(logits_r[(size_t)idx[(size_t)k]] / wsum);
        dump("ffn_moe_weights", il, wdump.data(), wdump.size());

        std::vector<float> out((size_t)hidden, 0.0f);
        std::vector<float> gate((size_t)ff), up((size_t)ff), h((size_t)ff), down((size_t)hidden);
        std::vector<float> gate_all, up_all, h_all, down_all;
        if (dump_enabled) {
            gate_all.resize((size_t)topk * ff);
            up_all.resize((size_t)topk * ff);
            h_all.resize((size_t)topk * ff);
            down_all.resize((size_t)topk * hidden);
        }
        for (int k = 0; k < topk; ++k) {
            const int e = idx[(size_t)k];
            const float w = float(double(logits_r[(size_t)e]) / wsum);
            matvec_raw(expert_ptr(*L.moe.gate_exps, e), L.moe.gate_exps->type,
                       (uint64_t)hidden, (uint64_t)ff, cur_.data(), gate.data());
            matvec_raw(expert_ptr(*L.moe.up_exps, e), L.moe.up_exps->type,
                       (uint64_t)hidden, (uint64_t)ff, cur_.data(), up.data());
            for (int i = 0; i < ff; ++i) h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
            matvec_raw(expert_ptr(*L.moe.down_exps, e), L.moe.down_exps->type,
                       (uint64_t)ff, (uint64_t)hidden, h.data(), down.data());
            for (int d = 0; d < hidden; ++d) out[(size_t)d] += w * down[(size_t)d];
            if (dump_enabled) {
                std::memcpy(gate_all.data() + (size_t)k * ff, gate.data(), (size_t)ff * sizeof(float));
                std::memcpy(up_all.data() + (size_t)k * ff, up.data(), (size_t)ff * sizeof(float));
                std::memcpy(h_all.data() + (size_t)k * ff, h.data(), (size_t)ff * sizeof(float));
                std::memcpy(down_all.data() + (size_t)k * hidden, down.data(), (size_t)hidden * sizeof(float));
            }
        }
        if (dump_enabled) {
            dump("ffn_moe_gate", il, gate_all.data(), gate_all.size());
            dump("ffn_moe_up", il, up_all.data(), up_all.size());
            dump("ffn_moe_swiglu", il, h_all.data(), h_all.size());
            dump("ffn_moe_down", il, down_all.data(), down_all.size());
        }

        dump("ffn_moe_out", il, out.data(), out.size());
        // Shared expert.
        std::vector<float> sg((size_t)ff), su((size_t)ff), sh((size_t)ff), sd((size_t)hidden);
        matvec(*L.moe.gate_shexp, cur_.data(), sg.data());
        matvec(*L.moe.up_shexp, cur_.data(), su.data());
        for (int i = 0; i < ff; ++i) sh[(size_t)i] = siluf(sg[(size_t)i]) * su[(size_t)i];
        matvec(*L.moe.down_shexp, sh.data(), sd.data());
        double dot = 0.0;
        for (int d = 0; d < hidden; ++d) dot += double(L.moe.shexp_gate_inp[d]) * cur_[d];
        const float shared_gate = sigmoidf_fast(float(dot));
        dump("ffn_shexp", il, sd.data(), sd.size());
        dump("shared_expert_gate_sigmoid", il, &shared_gate, 1);
        std::vector<float> sdg((size_t)hidden);
        for (int d = 0; d < hidden; ++d) sdg[(size_t)d] = shared_gate * sd[(size_t)d];
        dump("ffn_shexp_gated", il, sdg.data(), sdg.size());
        for (int d = 0; d < hidden; ++d) out[(size_t)d] += sdg[(size_t)d];
        dump("ffn_out", il, out.data(), out.size());
        return out;
    }

    const std::vector<float> & forward(int token_id) {
        const auto t0 = std::chrono::steady_clock::now();
        if (pos >= cfg.indexer_top_k) {
            throw std::runtime_error("context exceeds dense QSA window (2048 tokens); sparse indexer not yet wired");
        }
        std::vector<float> emb((size_t)cfg.hidden);
        dequantize_row(tok_embd->row_ptr((uint64_t)token_id), tok_embd->type,
                       (size_t)cfg.hidden, emb.data());
        std::vector<float> res((size_t)hc_dim);
        for (int c = 0; c < cfg.hc; ++c) {
            std::memcpy(res.data() + (size_t)c * cfg.hidden, emb.data(),
                        (size_t)cfg.hidden * sizeof(float));
        }
        std::vector<float> ple_emb;
        compute_ple_emb(token_id, ple_emb);

        cur_.resize((size_t)cfg.hidden);
        std::vector<float> inject;
        for (int il = 0; il < cfg.n_layer; ++il) {
            const LayerW & L = layers[(size_t)il];
            if (il == cfg.ple_layer) apply_ple(res, ple_emb);

            hc_mix(res, L.hc_attn, inject, "attn", il);
            cur_ = mixed_;
            std::vector<float> block = L.recr ? gdn_forward(L, il) : qsa_forward(L, il);
            hc_combine(res, block, inject);

            hc_mix(res, L.hc_ffn, inject, "ffn", il);
            cur_ = mixed_;
            block = moe_forward(L, il);
            hc_combine(res, block, inject);
        }

        HcW head;
        head.norm = head_norm;
        head.head_down = head_down;
        head.up = head_up;
        hc_mix(res, head, inject, "head", -1); // result in mixed_
        dump("result_norm", -1, mixed_.data(), mixed_.size());
        logits.resize(output_weight->rows());
        matvec(*output_weight, mixed_.data(), logits.data());
        dump("result_output", -1, logits.data(), logits.size());

        history.push_back(token_id);
        ++pos;
        if (verbose) {
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::fprintf(stderr, "[engine] token=%d pos=%d forward_ms=%.1f gpu_calls=%llu cpu_calls=%llu\n",
                         token_id, pos - 1, ms,
                         (unsigned long long)gpu_calls, (unsigned long long)cpu_calls);
            gpu_calls = 0;
            cpu_calls = 0;
        }
        return logits;
    }

    std::vector<float> cur_;
    std::vector<float> mixed_;
};

Qwen4Engine::Qwen4Engine(const GgufModel & model, const Tokenizer & tok, int n_threads,
                         bool verbose, bool use_gpu)
    : impl_(new Impl(model, tok, n_threads, verbose, use_gpu)) {
}

Qwen4Engine::~Qwen4Engine() = default;

const Qwen4Config & Qwen4Engine::config() const { return impl_->cfg; }

void Qwen4Engine::reset() { impl_->reset_state(); }

const std::vector<float> & Qwen4Engine::forward(int token_id) { return impl_->forward(token_id); }

int Qwen4Engine::seq_len() const { return impl_->pos; }

} // namespace si