#include "qwen4.hpp"
#include "engine_runtime.hpp"
#include "gpu.hpp"
#include "gpu_legacy_compat.hpp"
#include "gpu_gdn.hpp"
#include "gpu_vec.hpp"
#include "gpu_qsa_attention.hpp"
#include "gpu_qsa_indexer.hpp"
#include "gpu_ple.hpp"
#include "gpu_moe_ops.hpp"
#include "gpu_runner.hpp"
#include "qsa_indexer.hpp"
#include "expert_slot_manager.hpp"
#include <unordered_map>
#include <deque>
#include <array>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <set>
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

inline int argmax_vec(const std::vector<float> & v) {
    int best = 0;
    for (int i = 1; i < (int)v.size(); ++i)
        if (v[(size_t)i] > v[(size_t)best]) best = i;
    return best;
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
        // QSA block indexer (qwen4exp indexer.* tensors), present on QSA layers.
        const Tensor * idx_q = nullptr;
        const Tensor * idx_k = nullptr;
        const float * idx_q_norm = nullptr;
        const float * idx_k_norm = nullptr;
        int kpool = 4;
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
    // blk.40 MTP block + nextn.* projection/head weights. The MTP block is a
    // single non-recurrent QSA layer (recurrent_layers[40]=false, kpool=4) with
    // its own private KV/indexer state; it is never part of the trunk loop.
    struct MtpW {
        bool ok = false;
        LayerW layer;
        const Tensor * eh_proj = nullptr; // [2*hidden=4096 in, hidden=2048 out]
        const float * enorm = nullptr;    // [hidden]
        const float * hnorm = nullptr;    // [hc*hidden=8192], one RMS over all streams
        HcW head;                         // nextn.hc_head_{norm,down,up}
    };
    struct GdnState {
        std::vector<float> conv_hist; // [conv_channels][conv_k-1]
        std::vector<float> ssm;       // [32][128][128] (row-major transposed state M[j][i])
    };
    struct QsaState {
        std::vector<float> k_cache; // [tokens][kv_dim]
        std::vector<float> v_cache;
        // Block indexer caches: raw projected keys [n_cells][idx_dim] and the
        // normed+RoPEd pooled keys [n_pools][idx_dim].
        std::vector<float> idx_raw;
        std::vector<float> idx_pools;
        uint64_t idx_queries = 0;
        uint64_t idx_selected_cells_total = 0;
        uint64_t idx_pools_total = 0;
    };

    const GgufModel & model;
    const Tokenizer & tok;
    Qwen4Config cfg;
    std::vector<LayerW> layers;
    std::vector<GdnState> gdn_states;
    std::vector<QsaState> qsa_states;

    // ---- MTP (blk.40) draft state ----
    MtpW mtp;
    QsaState mtp_qsa;                 // private QSA KV + indexer cache for blk.40
    int mtp_pos = 0;                  // number of MTP KV cells / next position
    std::vector<float> mtp_h;         // last MTP h_next residual (hc_dim)
    std::vector<float> mtp_logits;    // latest draft logits (vocab)
    // Trunk post-layer residual (pre output-HC-head) for every processed token,
    // used to seed the MTP cache and as the boundary h input. Index == position.
    std::vector<std::vector<float>> trunk_res_hist;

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
    // QSA selection cross-check instrumentation (off unless SI_QSA_DUMP_DIR
    // and SI_QSA_DUMP_POS are set). Writes raw f32/i32 binaries at chosen
    // trunk positions so an external llama.cpp oracle can compare the exact
    // indexer query/pool/score/top-k/cell selection.
    std::string qsa_dump_dir;
    std::set<int> qsa_dump_pos;
    int qsa_topk_override = 0; // SI_QSA_TOPK_CELLS; 0 = GGUF indexer.top_k
    bool qsa_dump_on() const { return !qsa_dump_dir.empty() && !qsa_dump_pos.empty(); }
    bool use_gpu = false;
    GpuHandle * gpu = nullptr;
    bool owns_gpu = true;
    EngineRuntime * runtime_ = nullptr;
    std::unique_ptr<GpuChainRunner> chain;
    std::unordered_map<const uint8_t *, void *> gpu_weights;
    std::vector<std::pair<void *, size_t>> gpu_owned;

    struct GdnDeviceState {
        void * state = nullptr;
        void * conv_hist = nullptr;
        void * qkvz = nullptr;
        void * ba = nullptr;
        void * beta = nullptr;
        void * decay = nullptr;
        void * conv_out = nullptr;
        void * delta_out = nullptr;
        void * gated = nullptr;
        bool ready = false;
    };
    struct QsaDeviceState {
        void * q = nullptr;
        void * k = nullptr;
        void * v = nullptr;
        void * idx_k = nullptr;
        void * idx_q = nullptr;
        void * attn_out = nullptr;
        void * raw_cache = nullptr;
        void * scores = nullptr;
        void * sel_pools = nullptr;
        void * pools_count = nullptr;
        void * cells = nullptr;
        void * cells_count = nullptr;
        void * stats = nullptr;
        void * err = nullptr;
        bool ready = false;
    };
    std::vector<GdnDeviceState> gdn_dev;
    std::vector<QsaDeviceState> qsa_dev;
    void * moe_x_dev = nullptr;
    void * moe_out_dev = nullptr;
    bool w4_sources_configured = false;
    mutable uint64_t gpu_calls = 0;
    mutable uint64_t cpu_calls = 0;
    mutable uint64_t gpu_calls_total = 0;
    mutable uint64_t cpu_calls_total = 0;

    // ---- Prediction-driven dynamic expert slot cache ----
    // The ExpertSlotManager is the qwen4-core-compatible residency/state
    // machine (Free/Loading/Ready/InUse, current∪next protection, demand vs
    // prefetch, event completion, LRU tie-break). slot_dev holds the fixed GPU
    // slot buffers that the manager assigns to (layer, slot).
    struct SlotDev {
        std::array<void *, 3> p{nullptr, nullptr, nullptr};
        std::array<size_t, 3> b{0, 0, 0};
    };
    std::unique_ptr<ExpertSlotManager> expert_mgr;
    std::vector<std::vector<SlotDev>> slot_dev; // [dynamic layer][slot]
    // policy copy event id -> one or more HIP copy event ids (3 matrices/expert)
    std::unordered_map<uint64_t, std::vector<uint64_t>> copy_events;
    bool expert_cache_enabled = false;
    bool expert_gpu_ok = false;
    bool async_prefetch = true;
    int slots_per_layer_cfg = kQwen4DefaultSlotsPerLayer;
    // Recency fallback predictor (only used when no sidecar/RPC prediction).
    //
    // It is deliberately a *forecast driver*, not a cache policy: the
    // ExpertSlotManager still owns admission/eviction.  For token t it returns
    // a candidate set for t+1 = the current experts (persistence) followed by
    // the most-recently-used experts not in current, up to prefetch_k.  A real
    // one-token-ahead CPU sidecar replaces this via set_expert_prediction().
    struct RecencyPredictor {
        int pred_k = 16; // forecast candidate count (may exceed topk=8)
        std::map<int, std::deque<uint16_t>> recent;
        explicit RecencyPredictor(int k) : pred_k(k) {}
        void observe(int layer, const std::vector<uint16_t> & cur) {
            auto & dq = recent[layer];
            std::deque<uint16_t> nd;
            auto add = [&](uint16_t e) {
                if (std::find(nd.begin(), nd.end(), e) == nd.end()) nd.push_back(e);
            };
            for (uint16_t e : cur) add(e);
            for (uint16_t e : dq) add(e);
            while (nd.size() > (size_t)kQwen4NumExperts) nd.pop_back();
            dq.swap(nd);
        }
        // Update MRU with the just-revealed current set and forecast t+1.
        std::vector<uint16_t> forecast_next(int layer,
                                              const std::vector<uint16_t> & cur) {
            observe(layer, cur);
            std::vector<uint16_t> out;
            auto push = [&](uint16_t e) {
                if ((int)out.size() >= pred_k) return;
                if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
            };
            for (uint16_t e : cur) push(e); // persistence: current experts first
            for (uint16_t e : recent[layer]) push(e);
            return out;
        }
    };
    std::unique_ptr<RecencyPredictor> predictor;
    // One-shot prediction delivered by the external CPU async sidecar / RPC
    // host for the next forward step (keyed by dynamic layer).
    ExpertPredictionMap external_prediction_;
    bool external_active_ = false;
    // Optional static prediction file (SI_EXPERT_PREDICT_FILE), re-applied
    // every step as a sidecar stand-in for tests / offline RPC replay.
    ExpertPredictionMap file_prediction_;
    uint64_t expert_tokens_seen = 0;
    std::string predictor_source_ = "recency";
    // Cumulative counters across all steps (the manager only keeps the last
    // step report plus the prefetch-completion total).
    uint64_t cum_overlap = 0, cum_demand_hits = 0, cum_demand_loads = 0;
    uint64_t cum_prefetch_hits = 0, cum_prefetch_loads = 0, cum_prefetch_dropped = 0;
    uint64_t cum_evictions = 0, cum_evicted_next = 0, cum_inflight_waits = 0;

    // Parse the simple sidecar prediction text format:
    //   <layer>[:]<e1>,<e2>,...   (one line per layer; '#' comments)
    static ExpertPredictionMap parse_prediction_file(const std::string & path) {
        ExpertPredictionMap out;
        std::ifstream f(path);
        if (!f) return out;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::vector<int> nums;
            int cur = 0;
            bool have = false;
            for (char c : line) {
                if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); have = true; }
                else if (have) { nums.push_back(cur); cur = 0; have = false; }
            }
            if (have) nums.push_back(cur);
            if (nums.size() < 2) continue;
            const int layer = nums[0];
            std::vector<uint16_t> exps;
            for (size_t i = 1; i < nums.size(); ++i)
                if (nums[i] >= 0 && nums[i] < kQwen4NumExperts)
                    exps.push_back((uint16_t)nums[i]);
            if (layer >= 0 && layer < kQwen4MainLayers && !exps.empty())
                out[layer] = std::move(exps);
        }
        return out;
    }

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

    Impl(const GgufModel & m, const Tokenizer & t, int n_threads, bool vb, bool gpu_requested,
         EngineRuntime * rt = nullptr)
        : model(m), tok(t), verbose(vb), use_gpu(gpu_requested), runtime_(rt) {
        if (n_threads > 0) {
#ifdef _OPENMP
            omp_set_num_threads(n_threads);
#endif
        }
        const char * dd = std::getenv("SI_DUMP_DIR");
        if (dd && *dd) { dump_enabled = true; dump_dir = dd; }
        if (const char * qd = std::getenv("SI_QSA_DUMP_DIR")) {
            if (*qd) qsa_dump_dir = qd;
        } else if (dump_enabled) {
            qsa_dump_dir = dump_dir;
        }
        if (const char * qp = std::getenv("SI_QSA_DUMP_POS")) {
            std::string s(qp);
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                if (q > p) {
                    try { qsa_dump_pos.insert(std::stoi(s.substr(p, q - p))); }
                    catch (...) {}
                }
                p = q + 1;
            }
        }
        if (const char * tk = std::getenv("SI_QSA_TOPK_CELLS")) {
            if (*tk) qsa_topk_override = std::atoi(tk);
        }
        parse_config();
        bind_weights();
        bind_mtp();
        reset_state();
        if (use_gpu) {
            init_gpu();
            if (runtime_) configure_w4_chain();
        }
    }

    ~Impl() {
        if (gpu) {
            for (auto & own : gpu_owned) gpu_free_weight(gpu, own.first, own.second);
            gpu_owned.clear();
            if (owns_gpu) gpu_destroy(gpu);
            gpu = nullptr;
        }
    }

    void init_gpu() {
        char err[256] = {0};
        if (runtime_ && runtime_->gpu()) {
            gpu = runtime_->gpu();
            owns_gpu = false;
            chain = std::make_unique<GpuChainRunner>(runtime_);
        } else {
            gpu = gpu_create_hip(err, sizeof(err));
            if (!gpu) {
                std::fprintf(stderr, "[engine] GPU init failed: %s (falling back to CPU)\n", err);
                use_gpu = false;
                return;
            }
            owns_gpu = true;
        }
        gdn_dev.assign(gdn_states.size(), GdnDeviceState{});
        qsa_dev.assign(qsa_states.size(), QsaDeviceState{});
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
            init_expert_cache();
            if (verbose) {
                const ParamManagerState st = expert_mgr ? expert_mgr->state() : ParamManagerState{};
                std::fprintf(stderr,
                    "[engine] GPU gfx906 offload: %zu weight tensors, %.2f MB total (skipped=%zu); "
                    "dynamic expert pool %zu slots x %d/layer, budget %llu MiB, async_prefetch=%d\n",
                    gpu_weights.size(), double(gpu_bytes_used(gpu)) / (1024.0 * 1024.0), skipped,
                    st.total_slots, slots_per_layer_cfg,
                    (unsigned long long)(expert_mgr ? expert_mgr->state().gpu_expert_cache_mib : 0),
                    (int)async_prefetch);
            }
        } catch (...) {
            for (auto & own_pair : gpu_owned) gpu_free_weight(gpu, own_pair.first, own_pair.second);
            gpu_owned.clear();
            gpu_weights.clear();
            copy_events.clear();
            if (owns_gpu) gpu_destroy(gpu);
            gpu = nullptr;
            use_gpu = false;
            throw;
        }
    }

    // ---- Dynamic expert slot cache wiring (policy = ExpertSlotManager) ----
    void init_expert_cache() {
        if (runtime_) {
            // The EngineRuntime-owned W4 ExpertCache is the production path.
            // Do not create the retained qwen4.cpp slot manager/arena.
            expert_cache_enabled = false;
            expert_gpu_ok = false;
            return;
        }
        const char * dis = std::getenv("SI_GPU_EXPERT_CACHE");
        if (dis && std::string(dis) == "0") {
            expert_cache_enabled = false;
            return;
        }
        const char * old_layers = std::getenv("SI_GPU_EXPERT_LAYERS");
        if (old_layers && *old_layers) {
            std::fprintf(stderr,
                "[engine] note: SI_GPU_EXPERT_LAYERS static preload was replaced by the "
                "prediction-driven dynamic slot cache (SI_GPU_EXPERT_SLOTS_PER_LAYER / "
                "SI_GPU_EXPERT_CACHE_MB); ignoring '%s'.\n", old_layers);
        }
        int per_layer = 0;
        uint64_t budget_mib = 8192;
        if (const char * b = std::getenv("SI_GPU_EXPERT_CACHE_MB")) {
            uint64_t v = std::strtoull(b, nullptr, 10);
            if (v > 0) budget_mib = v;
        }
        if (const char * s = std::getenv("SI_GPU_EXPERT_SLOTS_PER_LAYER")) {
            int v = std::atoi(s);
            if (v > 0) per_layer = v;
        }
        if (per_layer <= 0) {
            // MI50 16GB default: size the pool from the real per-expert bytes,
            // keeping ~8 GiB for experts (non-expert weights occupy ~2.2 GiB).
            uint64_t slot_bytes = 2ULL * 1024 * 1024;
            if (layers.size() > 0 && layers[0].moe.gate_exps && layers[0].moe.up_exps &&
                layers[0].moe.down_exps) {
                slot_bytes = expert_slice_bytes(*layers[0].moe.gate_exps) +
                             expert_slice_bytes(*layers[0].moe.up_exps) +
                             expert_slice_bytes(*layers[0].moe.down_exps);
            }
            const uint64_t budget_bytes = budget_mib * 1024ULL * 1024ULL;
            per_layer = int(budget_bytes / (uint64_t(kQwen4MainLayers) * slot_bytes));
            per_layer = std::max(8, std::min(per_layer, kQwen4DefaultSlotsPerLayer));
        }
        slots_per_layer_cfg = per_layer;
        expert_mgr = std::make_unique<ExpertSlotManager>(
            per_layer, kQwen4MainLayers, kQwen4NumLayers, kQwen4NumExperts, budget_mib);
        slot_dev.assign((size_t)kQwen4MainLayers,
                        std::vector<SlotDev>((size_t)per_layer));
        int prefetch_k = 16;
        if (const char * k = std::getenv("SI_EXPERT_PREFETCH_K")) {
            int v = std::atoi(k);
            if (v > 0) prefetch_k = v;
        }
        predictor = std::make_unique<RecencyPredictor>(prefetch_k);
        if (const char * p = std::getenv("SI_EXPERT_PREDICTOR")) {
            if (std::string(p) == "none") predictor->pred_k = 0; // no forecast: demand + LRU fallback
        }
        if (const char * a = std::getenv("SI_GPU_ASYNC_PREFETCH")) {
            async_prefetch = (std::string(a) != "0");
        }
        if (const char * pf = std::getenv("SI_EXPERT_PREDICT_FILE")) {
            file_prediction_ = parse_prediction_file(pf);
            if (verbose)
                std::fprintf(stderr, "[engine] loaded static expert prediction file: %zu layers\n",
                             file_prediction_.size());
        }
        expert_cache_enabled = true;
        expert_gpu_ok = true;
    }

    void configure_w4_chain() {
        if (!runtime_ || !chain) return;
        if (auto * predictor = runtime_->predictor()) {
            predictor->setProbabilityPredictor(
                std::make_unique<TopKArgmaxPredictor>(cfg.n_experts_used));
            predictor->start();
        }
        auto * experts = runtime_->experts();
        if (!experts) return;

        for (int il = 0; il < cfg.n_layer && il < (int)layers.size(); ++il) {
            const auto & M = layers[(size_t)il].moe;
            if (!M.gate_exps || !M.up_exps || !M.down_exps) continue;
            if (!experts->hasLayer(il)) continue;
            if (M.gate_exps->type != M.up_exps->type) {
                throw std::runtime_error(
                    "W4 ExpertCache requires identical gate/up GGUF types at layer " +
                    std::to_string(il) + "; down may use a separate quant type");
            }
            ExpertHostSource src;
            src.gate = M.gate_exps->data;
            src.up = M.up_exps->data;
            src.down = M.down_exps->data;
            src.gate_stride = expert_slice_bytes(*M.gate_exps);
            src.up_stride = expert_slice_bytes(*M.up_exps);
            src.down_stride = expert_slice_bytes(*M.down_exps);
            src.gate_type = static_cast<int>(M.gate_exps->type);
            src.up_type = static_cast<int>(M.up_exps->type);
            src.down_type = static_cast<int>(M.down_exps->type);
            experts->setHostSource(il, src);
        }
        w4_sources_configured = true;
        if (verbose) {
            const auto gs = experts->globalStats();
            std::fprintf(stderr,
                         "[w5-chain] W4 host tier configured for %zu layers; slots=%d/layer\n",
                         experts->layerIds().size(), experts->config().slots_per_layer);
            (void)gs;
        }
    }

    void * device_tensor(const Tensor & t) {
        auto it = gpu_weights.find(t.data);
        if (it != gpu_weights.end()) return it->second;
        if (chain) return chain->constant(t.data, (size_t)t.nbytes);
        return nullptr;
    }

    void ensure_moe_scratch() {
        if (moe_x_dev && moe_out_dev) return;
        const size_t bytes = (size_t)cfg.hidden * sizeof(float);
        moe_x_dev = gpu_alloc(gpu, bytes);
        moe_out_dev = gpu_alloc(gpu, bytes);
        if (!moe_x_dev || !moe_out_dev)
            throw std::runtime_error("W5 MoE device scratch allocation failed");
    }

    const Tensor * expert_tensor(int il, int j) const {
        const auto & M = layers[(size_t)il].moe;
        if (j == 0) return M.gate_exps;
        if (j == 1) return M.up_exps;
        return M.down_exps;
    }
    size_t expert_slice_bytes(const Tensor & t) const {
        return (size_t)t.dims[1] * t.row_bytes();
    }
    const uint8_t * expert_slice_host(const Tensor & t, int e) const {
        return t.data + (uint64_t)e * ((uint64_t)t.dims[1] * t.row_bytes());
    }

    void ensure_slot_device(int il, int si) {
        SlotDev & sd = slot_dev[(size_t)il][(size_t)si];
        for (int j = 0; j < 3; ++j) {
            if (sd.p[j]) continue;
            const Tensor * t = expert_tensor(il, j);
            const size_t nbytes = expert_slice_bytes(*t);
            void * dev = gpu_alloc(gpu, nbytes);
            if (!dev) throw std::runtime_error("expert slot hipMalloc failed");
            sd.p[j] = dev;
            sd.b[j] = nbytes;
            gpu_owned.emplace_back(dev, nbytes);
        }
    }

    // Execute the copy ops emitted by plan_layer; map policy events to HIP.
    void execute_expert_ops(int il, const std::vector<ExpertCopyOp> & ops) {
        for (const ExpertCopyOp & op : ops) {
            ensure_slot_device(il, op.slot);
            SlotDev & sd = slot_dev[(size_t)il][(size_t)op.slot];
            std::vector<uint64_t> gevs;
            bool ok = true;
            for (int j = 0; j < 3; ++j) {
                const Tensor * t = expert_tensor(il, j);
                const uint8_t * host = expert_slice_host(*t, op.expert_id);
                uint64_t gev = gpu_copy_async(gpu, sd.p[j], host, sd.b[j]);
                if (!gev) { ok = false; break; }
                gevs.push_back(gev);
            }
            if (!ok) {
                for (uint64_t g : gevs) gpu_copy_release(gpu, g);
                throw std::runtime_error("expert H2D copy failed");
            }
            if (op.reason == CopyReason::Demand || !async_prefetch) {
                for (uint64_t g : gevs) {
                    if (!gpu_copy_wait(gpu, g)) throw std::runtime_error("expert copy wait failed");
                    gpu_copy_release(gpu, g);
                }
                if (op.reason == CopyReason::Prefetch && !async_prefetch) {
                    // Synchronous fallback: the copy is already complete.
                    expert_mgr->complete_upload(op.event_id);
                }
            } else {
                copy_events[op.event_id] = std::move(gevs);
            }
        }
    }

    void wait_demand_events(const std::vector<uint64_t> & policy_events) {
        for (uint64_t pe : policy_events) {
            auto it = copy_events.find(pe);
            if (it == copy_events.end()) continue;
            for (uint64_t g : it->second) {
                if (!gpu_copy_wait(gpu, g)) throw std::runtime_error("demand prefetch wait failed");
                gpu_copy_release(gpu, g);
            }
            copy_events.erase(it);
        }
    }

    // Poll copy-stream prefetch events and promote Loading -> Ready.
    void poll_prefetch_events() {
        for (auto it = copy_events.begin(); it != copy_events.end();) {
            bool ready = true;
            for (uint64_t g : it->second)
                if (!gpu_copy_ready(gpu, g)) { ready = false; break; }
            if (!ready) { ++it; continue; }
            const uint64_t pe = it->first;
            for (uint64_t g : it->second) gpu_copy_release(gpu, g);
            it = copy_events.erase(it);
            try {
                expert_mgr->complete_upload(pe);
            } catch (const std::exception &) {
                // Already consumed by a demand wait; safe to ignore.
            }
        }
    }

    void begin_token_experts() {
        if (!expert_cache_enabled || !expert_gpu_ok) return;
        // External sidecar prediction is one-shot for this step; the static
        // file stand-in is re-applied each step. Otherwise the online
        // per-layer recency forecast supplies t+1 inside plan_layer.
        if (!file_prediction_.empty()) {
            external_prediction_ = file_prediction_;
            external_active_ = true;
            predictor_source_ = "external_file";
        } else if (external_active_) {
            predictor_source_ = "external";
        } else {
            predictor_source_ = (predictor && predictor->pred_k > 0) ? "recency" : "none";
        }
        expert_mgr->begin_token(external_active_ ? external_prediction_ : ExpertPredictionMap{});
        ++expert_tokens_seen;
    }

    void end_token_experts() {
        if (!expert_cache_enabled || !expert_gpu_ok) return;
        try {
            expert_mgr->end_step();
            poll_prefetch_events();
            const ExpertStepReport & lr = expert_mgr->last_report();
            cum_overlap += lr.overlap_current_next_total;
            cum_demand_hits += lr.demand_hits_total;
            cum_demand_loads += lr.demand_loads_total;
            cum_prefetch_hits += lr.prefetch_hits_total;
            cum_prefetch_loads += lr.prefetch_loads_total;
            cum_prefetch_dropped += lr.prefetch_dropped_total;
            cum_evictions += lr.evictions_total;
            cum_evicted_next += lr.evicted_next_predicted_total;
            cum_inflight_waits += lr.demand_inflight_waits_total;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[engine] expert cache end_step error: %s\n", e.what());
        }
        external_active_ = false;
        external_prediction_.clear();
    }

    // Resolve the per-layer one-token-ahead prediction for this plan call.
    const std::vector<uint16_t> * resolve_next_prediction(
            int il, const std::vector<uint16_t> & current,
            std::vector<uint16_t> & storage) {
        if (external_active_) {
            auto it = external_prediction_.find(il);
            if (it != external_prediction_.end()) storage = it->second;
            return &storage;
        }
        if (predictor && predictor->pred_k > 0) {
            storage = predictor->forecast_next(il, current);
            return &storage;
        }
        return nullptr;
    }

    // GPU GEMV for one resident expert slot; returns false on any failure.
    bool expert_slot_gemv(int il, int si, int j, const Tensor & t, int rows, int cols,
                          const float * x, float * y) {
        SlotDev & sd = slot_dev[(size_t)il][(size_t)si];
        if (!sd.p[j]) return false;
        if (!gpu_gemv(gpu, sd.p[j], (int)t.type, rows, cols, x, y)) return false;
        ++gpu_calls;
        ++gpu_calls_total;
        return true;
    }

    std::string expert_stats_json() const {
        if (!expert_mgr) return "{\"enabled\":false}";
        const ParamManagerState s = expert_mgr->state();
        const ExpertStepReport & lr = expert_mgr->last_report();
        const uint64_t demand_total = cum_demand_hits + cum_demand_loads;
        const uint64_t prefetch_total = cum_prefetch_hits + cum_prefetch_loads;
        const double demand_hit_rate = demand_total ? double(cum_demand_hits) / double(demand_total) : 0.0;
        const double prefetch_hit_rate = prefetch_total ? double(cum_prefetch_hits) / double(prefetch_total) : 0.0;
        char buf[4096];
        std::snprintf(buf, sizeof(buf),
            "{\"enabled\":true,\"predictor\":\"%s\",\"async_prefetch\":%s,"
            "\"slots_per_layer\":%d,\"total_slots\":%zu,\"free\":%zu,\"loading\":%zu,"
            "\"ready\":%zu,\"in_use\":%zu,\"resident_experts\":%zu,"
            "\"inflight_uploads\":%zu,\"inflight_bytes\":%llu,\"completed_uploads\":%llu,"
            "\"gpu_bytes_used\":%llu,\"gpu_calls_total\":%llu,\"cpu_calls_total\":%llu,"
            "\"prefetch_k\":%d,\"steps\":%llu,"
            "\"cumulative\":{\"overlap\":%llu,\"demand_hits\":%llu,\"demand_loads\":%llu,"
            "\"demand_hit_rate\":%.4f,\"prefetch_hits\":%llu,\"prefetch_loads\":%llu,"
            "\"prefetch_hit_rate\":%.4f,\"prefetch_dropped\":%llu,\"evictions\":%llu,"
            "\"evicted_next_predicted\":%llu,\"inflight_demand_waits\":%llu},"
            "\"last_step\":{\"step_id\":%llu,\"overlap\":%zu,\"demand_hits\":%zu,"
            "\"demand_loads\":%zu,\"prefetch_hits\":%zu,\"prefetch_loads\":%zu,"
            "\"prefetch_dropped\":%zu,\"evictions\":%zu,\"evicted_next\":%zu,"
            "\"working_set_guard\":%s}}",
            predictor_source_.c_str(),
            async_prefetch ? "true" : "false",
            s.slots_per_layer, s.total_slots, s.free_slots, s.loading_slots, s.ready_slots,
            s.in_use_slots, s.resident_experts, s.inflight_prefetch_uploads,
            (unsigned long long)s.inflight_prefetch_bytes,
            (unsigned long long)s.completed_uploads_total,
            (unsigned long long)(gpu ? gpu_bytes_used(gpu) : 0),
            (unsigned long long)gpu_calls_total, (unsigned long long)cpu_calls_total,
            predictor ? predictor->pred_k : 0,
            (unsigned long long)expert_tokens_seen,
            (unsigned long long)cum_overlap, (unsigned long long)cum_demand_hits,
            (unsigned long long)cum_demand_loads, demand_hit_rate,
            (unsigned long long)cum_prefetch_hits, (unsigned long long)cum_prefetch_loads,
            prefetch_hit_rate, (unsigned long long)cum_prefetch_dropped,
            (unsigned long long)cum_evictions, (unsigned long long)cum_evicted_next,
            (unsigned long long)cum_inflight_waits,
            (unsigned long long)lr.step_id, lr.overlap_current_next_total,
            lr.demand_hits_total, lr.demand_loads_total, lr.prefetch_hits_total,
            lr.prefetch_loads_total, lr.prefetch_dropped_total, lr.evictions_total,
            lr.evicted_next_predicted_total,
            lr.working_set_guard_passed ? "true" : "false");
        return std::string(buf);
    }

    std::string qsa_stats_json() const {
        uint64_t queries = 0, cells = 0, pools = 0;
        for (const auto & q : qsa_states) {
            queries += q.idx_queries;
            cells += q.idx_selected_cells_total;
            pools += q.idx_pools_total;
        }
        const int eff_topk = qsa_topk_override > 0 ? qsa_topk_override : cfg.indexer_top_k;
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "{\"indexer_layers\":%zu,\"queries\":%llu,\"pools_scored\":%llu,"
            "\"cells_selected\":%llu,\"avg_cells_per_query\":%.2f,\"top_k_cells\":%d,"
            "\"top_k_override\":%d}",
            qsa_states.size(), (unsigned long long)queries, (unsigned long long)pools,
            (unsigned long long)cells, queries ? double(cells) / double(queries) : 0.0,
            eff_topk, qsa_topk_override);
        return std::string(buf);
    }

    std::string gpu_chain_stats_json() const {
        if (!chain)
            return "{\"path\":\"legacy-reference\",\"modular_chain\":false}";
        const auto & c = chain->counters();
        const uint64_t compute_ops = c.w1_matvec + c.w2_indexer_chunks +
            c.w2_qk_preprocess + c.w2_kv_append + c.w2_attention +
            c.w3_gdn_steps + c.w3_vec_ops + c.w4_expert_launches;
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "{\"path\":\"w5-modular-gpu-chain\",\"modular_chain\":true,"
            "\"compute_ops\":%llu,\"w1_matvec\":%llu,"
            "\"w2_indexer_chunks\":%llu,\"w2_qk_preprocess\":%llu,"
            "\"w2_kv_append\":%llu,\"w2_attention\":%llu,"
            "\"w3_gdn_steps\":%llu,\"w3_vec_ops\":%llu,"
            "\"w4_expert_plans\":%llu,\"w4_expert_launches\":%llu,"
            "\"predictor_submits\":%llu,\"host_staging_bytes\":%llu}",
            (unsigned long long)compute_ops,
            (unsigned long long)c.w1_matvec,
            (unsigned long long)c.w2_indexer_chunks,
            (unsigned long long)c.w2_qk_preprocess,
            (unsigned long long)c.w2_kv_append,
            (unsigned long long)c.w2_attention,
            (unsigned long long)c.w3_gdn_steps,
            (unsigned long long)c.w3_vec_ops,
            (unsigned long long)c.w4_expert_plans,
            (unsigned long long)c.w4_expert_launches,
            (unsigned long long)c.predictor_submits,
            (unsigned long long)c.host_staging_bytes);
        return std::string(buf);
    }

    void set_external_prediction(const ExpertPredictionMap & prediction) {
        external_prediction_ = prediction;
        external_active_ = true;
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
        cfg.indexer_heads = (int)model.meta_u64("qwen4exp.attention.indexer.head_count", 4);
        cfg.indexer_head_dim = (int)model.meta_u64("qwen4exp.attention.indexer.key_length", 128);
        cfg.compress_ratios.assign((size_t)cfg.n_layer, cfg.compress_ratio);
        {
            auto cr = model.meta().find("qwen4exp.attention.compress_ratios");
            if (cr != model.meta().end() && !cr->second.au.empty()) {
                for (int i = 0; i < cfg.n_layer && i < (int)cr->second.au.size(); ++i)
                    cfg.compress_ratios[(size_t)i] = (int)cr->second.au[(size_t)i];
            }
        }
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
                L.qsa.kpool = cfg.compress_ratios[(size_t)il];
                // QSA block indexer (present on the compressed QSA layers).
                // GGUF tensor names use a dot segment: blk.N.indexer.{q,k}_*.
                const std::string iq = p + "indexer.q_proj.weight";
                const std::string ik = p + "indexer.k_proj.weight";
                if (model.find_tensor(iq) && model.find_tensor(ik)) {
                    L.qsa.idx_q = model.find_tensor(iq);
                    L.qsa.idx_k = model.find_tensor(ik);
                    const Tensor * qn = model.find_tensor(p + "indexer.q_norm.weight");
                    const Tensor * kn = model.find_tensor(p + "indexer.k_norm.weight");
                    L.qsa.idx_q_norm = qn ? (const float *)qn->data : nullptr;
                    L.qsa.idx_k_norm = kn ? (const float *)kn->data : nullptr;
                }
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

    // Bind the single MTP block (blk.40) and its nextn.* projection/head.
    // Structural mirror of the trunk non-recurrent (QSA) layer binding.
    void bind_mtp() {
        const int il = cfg.n_layer; // 40
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!model.find_tensor(p + "attn_q.weight") ||
            !model.find_tensor(p + "nextn.eh_proj.weight")) {
            if (verbose)
                std::fprintf(stderr, "[engine] MTP blk.%d/nextn.* absent; MTP disabled\n", il);
            return;
        }
        MtpW & M = mtp;
        M.ok = true;
        LayerW & L = M.layer;
        L.recr = false;
        L.gdn_idx = -1;
        L.qsa_idx = -1;

        L.hc_attn.norm = (const float *)need(model, p + "hc_attn_norm.weight").data;
        L.hc_attn.down_inject = &need(model, p + "hc_attn_down_inject.weight");
        L.hc_attn.up = &need(model, p + "hc_attn_up.weight");
        L.hc_ffn.norm = (const float *)need(model, p + "hc_ffn_norm.weight").data;
        L.hc_ffn.down_inject = &need(model, p + "hc_ffn_down_inject.weight");
        L.hc_ffn.up = &need(model, p + "hc_ffn_up.weight");

        L.qsa.wq = &need(model, p + "attn_q.weight");
        L.qsa.wk = &need(model, p + "attn_k.weight");
        L.qsa.wv = &need(model, p + "attn_v.weight");
        L.qsa.wo = &need(model, p + "attn_output.weight");
        L.qsa.q_norm = (const float *)need(model, p + "attn_q_norm.weight").data;
        L.qsa.k_norm = (const float *)need(model, p + "attn_k_norm.weight").data;
        L.qsa.kpool = cfg.compress_ratio; // compress_ratios[40] = 4
        {
            const std::string iq = p + "indexer.q_proj.weight";
            const std::string ik = p + "indexer.k_proj.weight";
            if (model.find_tensor(iq) && model.find_tensor(ik)) {
                L.qsa.idx_q = model.find_tensor(iq);
                L.qsa.idx_k = model.find_tensor(ik);
                const Tensor * qn = model.find_tensor(p + "indexer.q_norm.weight");
                const Tensor * kn = model.find_tensor(p + "indexer.k_norm.weight");
                L.qsa.idx_q_norm = qn ? (const float *)qn->data : nullptr;
                L.qsa.idx_k_norm = kn ? (const float *)kn->data : nullptr;
            }
        }

        L.moe.router = &need(model, p + "ffn_gate_inp.weight");
        L.moe.shexp_gate_inp = (const float *)need(model, p + "ffn_gate_inp_shexp.weight").data;
        L.moe.gate_shexp = &need(model, p + "ffn_gate_shexp.weight");
        L.moe.up_shexp = &need(model, p + "ffn_up_shexp.weight");
        L.moe.down_shexp = &need(model, p + "ffn_down_shexp.weight");
        L.moe.gate_exps = &need(model, p + "ffn_gate_exps.weight");
        L.moe.up_exps = &need(model, p + "ffn_up_exps.weight");
        L.moe.down_exps = &need(model, p + "ffn_down_exps.weight");

        M.eh_proj = &need(model, p + "nextn.eh_proj.weight");
        M.enorm = (const float *)need(model, p + "nextn.enorm.weight").data;
        M.hnorm = (const float *)need(model, p + "nextn.hnorm.weight").data;
        M.head.norm = (const float *)need(model, p + "nextn.hc_head_norm.weight").data;
        M.head.head_down = &need(model, p + "nextn.hc_head_down.weight");
        M.head.up = &need(model, p + "nextn.hc_head_up.weight");
        M.head.down_inject = nullptr;
        if (verbose)
            std::fprintf(stderr, "[engine] MTP blk.%d + nextn.* bound (QSA kpool=%d)\n", il,
                         L.qsa.kpool);
    }

    void reset_state() {
        for (auto & g : gdn_states) {
            g.conv_hist.assign((size_t)gdn_conv_channels() * (cfg.ssm_conv_k - 1), 0.0f);
            g.ssm.assign((size_t)cfg.n_ssm_v_heads * cfg.ssm_head_dim * cfg.ssm_head_dim, 0.0f);
        }
        for (auto & q : qsa_states) {
            q.k_cache.clear();
            q.v_cache.clear();
            q.idx_raw.clear();
            q.idx_pools.clear();
            q.idx_queries = 0;
            q.idx_selected_cells_total = 0;
            q.idx_pools_total = 0;
        }
        ple_hist.assign((size_t)hc_dim * ple_hist_len(), 0.0f);
        mixed_.assign((size_t)hc_dim, 0.0f);
        history.clear();
        pos = 0;
        logits.clear();
        trunk_res_hist.clear();
        mtp_qsa = QsaState{};
        mtp_pos = 0;
        mtp_h.clear();
        mtp_logits.clear();
    }

    void matvec_raw(const uint8_t * base, GgufType type, uint64_t cols, uint64_t rows,
                    const float * x, float * y) const {
        if (use_gpu && gpu && cols <= 1048576 && rows <= 1048576 && cols * rows >= 262144) {
            void * dev = nullptr;
            auto it = gpu_weights.find(base);
            if (it != gpu_weights.end()) dev = it->second;
            if (dev && gpu_gemv(gpu, dev, (int)type, (int)rows, (int)cols, x, y)) {
                ++gpu_calls;
                ++gpu_calls_total;
                return;
            }
        }
        ++cpu_calls;
        ++cpu_calls_total;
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

    void hc_mix_w3(const std::vector<float> & res, const HcW & w,
                   std::vector<float> & inject) {
        const HcDims d{cfg.hc, cfg.hidden, cfg.hc_lr, cfg.rms_eps};
        const int hc_dim = cfg.hc * cfg.hidden;
        const int li_rows = cfg.hc_lr + (w.down_inject ? cfg.hc : 0);
        const size_t hc_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
        const size_t lr_bytes = static_cast<size_t>(cfg.hc_lr) * sizeof(float);
        const size_t li_bytes = static_cast<size_t>(li_rows) * sizeof(float);
        const size_t inj_bytes = static_cast<size_t>(cfg.hc) * sizeof(float);
        mixed_.assign(static_cast<size_t>(hc_dim), 0.0f);

        void * res_dev = gpu_alloc(gpu, hc_bytes);
        void * xn_dev = gpu_alloc(gpu, hc_bytes);
        void * li_dev = gpu_alloc(gpu, li_bytes);
        void * lo_dev = gpu_alloc(gpu, lr_bytes);
        void * gate_dev = gpu_alloc(gpu, hc_bytes);
        void * inj_dev = gpu_alloc(gpu, inj_bytes);
        void * mixed_dev = gpu_alloc(gpu, hc_bytes);
        if (!res_dev || !xn_dev || !li_dev || !lo_dev || !gate_dev || !inj_dev || !mixed_dev)
            throw std::runtime_error("W3 HC scratch allocation failed");

        bool ok = gpu_h2d_sync(gpu, res_dev, res.data(), hc_bytes);
        const float * norm_dev = static_cast<const float *>(
            chain->constant(w.norm, hc_bytes));
        ok = ok && norm_dev && gpu_hc_norm_f32(
            gpu, static_cast<const float *>(res_dev), norm_dev,
            static_cast<float *>(xn_dev), d);

        const Tensor & down = w.down_inject ? *w.down_inject : *w.head_down;
        const Tensor & up = *w.up;
        ok = ok && gpu_matmul(gpu, device_tensor(down), static_cast<int>(down.type),
                              li_rows, hc_dim, 1,
                              static_cast<const float *>(xn_dev),
                              static_cast<float *>(li_dev));
        ok = ok && gpu_hc_prepare_f32(
            gpu, static_cast<const float *>(li_dev), static_cast<float *>(lo_dev),
            static_cast<float *>(inj_dev), d, w.down_inject != nullptr);
        ok = ok && gpu_matmul(gpu, device_tensor(up), static_cast<int>(up.type),
                              hc_dim, cfg.hc_lr, 1,
                              static_cast<const float *>(lo_dev),
                              static_cast<float *>(gate_dev));
        ok = ok && gpu_hc_mix_from_gate_f32(
            gpu, static_cast<const float *>(xn_dev), static_cast<const float *>(gate_dev),
            static_cast<float *>(mixed_dev), d);
        if (ok) ok = gpu_compute_sync(gpu);
        if (ok) ok = gpu_d2h_sync(gpu, mixed_.data(), mixed_dev, hc_bytes);
        if (ok) {
            inject.assign((size_t)cfg.hc, 0.0f);
            ok = gpu_d2h_sync(gpu, inject.data(), inj_dev, inj_bytes);
        }

        gpu_free(gpu, res_dev, hc_bytes);
        gpu_free(gpu, xn_dev, hc_bytes);
        gpu_free(gpu, li_dev, li_bytes);
        gpu_free(gpu, lo_dev, lr_bytes);
        gpu_free(gpu, gate_dev, hc_bytes);
        gpu_free(gpu, inj_dev, inj_bytes);
        gpu_free(gpu, mixed_dev, hc_bytes);
        if (!ok) throw std::runtime_error("W3 HC mix failed");
        ++chain->counters().w3_vec_ops;
    }

    // Hyper-connection mix. If down_inject is provided, its last hc rows yield inject[hc];
    // otherwise down is the plain [hc*hidden, hc_lr] matrix and inject is left at zero.
    void hc_mix(const std::vector<float> & res, const HcW & w, std::vector<float> & inject,
                const char * tag, int il) {
        if (runtime_ && chain) {
            hc_mix_w3(res, w, inject);
            dump(std::string("hc_mixed_") + tag, il, mixed_.data(), mixed_.size());
            return;
        }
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

    void hc_combine_w3(std::vector<float> & res, const std::vector<float> & block,
                       const std::vector<float> & inject) {
        const HcDims d{cfg.hc, cfg.hidden, cfg.hc_lr, cfg.rms_eps};
        const size_t hc_bytes = res.size() * sizeof(float);
        const size_t block_bytes = block.size() * sizeof(float);
        const size_t inj_bytes = inject.size() * sizeof(float);
        void * res_dev = gpu_alloc(gpu, hc_bytes);
        void * block_dev = gpu_alloc(gpu, block_bytes);
        void * inj_dev = gpu_alloc(gpu, inj_bytes);
        bool ok = res_dev && block_dev && inj_dev;
        if (ok) ok = gpu_h2d_sync(gpu, res_dev, res.data(), hc_bytes);
        if (ok) ok = gpu_h2d_sync(gpu, block_dev, block.data(), block_bytes);
        if (ok) ok = gpu_h2d_sync(gpu, inj_dev, inject.data(), inj_bytes);
        if (ok) ok = gpu_hc_combine_f32(
            gpu, static_cast<float *>(res_dev), static_cast<const float *>(block_dev),
            static_cast<const float *>(inj_dev), d);
        if (ok) ok = gpu_compute_sync(gpu);
        if (ok) ok = gpu_d2h_sync(gpu, res.data(), res_dev, hc_bytes);
        if (res_dev) gpu_free(gpu, res_dev, hc_bytes);
        if (block_dev) gpu_free(gpu, block_dev, block_bytes);
        if (inj_dev) gpu_free(gpu, inj_dev, inj_bytes);
        if (!ok) throw std::runtime_error("W3 HC combine failed");
        ++chain->counters().w3_vec_ops;
    }

    void hc_combine(std::vector<float> & res, const std::vector<float> & block,
                    const std::vector<float> & inject) {
        if (runtime_ && chain) {
            hc_combine_w3(res, block, inject);
            return;
        }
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

    void apply_ple_w3(std::vector<float> & res, const std::vector<float> & emb) {
        if (!runtime_ || !chain || !runtime_->sessions())
            throw std::runtime_error("W4 SessionManager is unavailable for PLE");
        const PleDims pd{cfg.hc, cfg.hidden, static_cast<int>(emb.size()),
                         cfg.ple_conv_k, cfg.ple_ngram, cfg.rms_eps};
        void * hist = runtime_->sessions()->pleHistoryDev(runtime_->sessionId());
        if (!hist) throw std::runtime_error("W4 PLE history device state is not allocated");

        const size_t hc_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
        const size_t hidden_bytes = static_cast<size_t>(cfg.hidden) * sizeof(float);
        const size_t emb_bytes = emb.size() * sizeof(float);
        const size_t hist_bytes = ple_hist_bytes(pd);
        void * emb_dev = gpu_alloc(gpu, emb_bytes);
        void * res_dev = gpu_alloc(gpu, hc_bytes);
        void * key = gpu_alloc(gpu, hc_bytes);
        void * value = gpu_alloc(gpu, hidden_bytes);
        void * qnorm = gpu_alloc(gpu, hc_bytes);
        void * gated = gpu_alloc(gpu, hc_bytes);
        void * xnorm = gpu_alloc(gpu, hc_bytes);
        void * conv_out = gpu_alloc(gpu, hc_bytes);
        void * gate_vals = gpu_alloc(gpu, static_cast<size_t>(cfg.hc) * sizeof(float));
        if (!emb_dev || !res_dev || !key || !value || !qnorm || !gated || !xnorm ||
            !conv_out || !gate_vals)
            throw std::runtime_error("W3 PLE scratch allocation failed");

        bool ok = gpu_h2d_sync(gpu, emb_dev, emb.data(), emb_bytes);
        if (ok) ok = gpu_h2d_sync(gpu, res_dev, res.data(), hc_bytes);
        const float * nk = static_cast<const float *>(
            chain->constant(ple_norm_key, hc_bytes));
        const float * nq = static_cast<const float *>(
            chain->constant(ple_norm_query, hc_bytes));
        const float * nc = static_cast<const float *>(
            chain->constant(ple_norm_conv, hc_bytes));
        const float * conv_w = static_cast<const float *>(
            chain->constant(ple_conv_w.data(), ple_conv_w.size() * sizeof(float)));
        const Tensor & kw = *ple_key;
        const Tensor & vw = *ple_value;
        if (ok) ok = nk && nq && nc && conv_w;
        if (ok) {
            ok = gpu_ple_apply_f32(
                gpu, static_cast<const float *>(emb_dev),
                device_tensor(kw), static_cast<int>(kw.type),
                device_tensor(vw), static_cast<int>(vw.type),
                nk, nq, nc, conv_w,
                static_cast<float *>(hist), static_cast<float *>(res_dev),
                static_cast<float *>(key), static_cast<float *>(value),
                static_cast<float *>(qnorm), static_cast<float *>(gated),
                static_cast<float *>(xnorm), static_cast<float *>(conv_out),
                static_cast<float *>(gate_vals), pd);
        }
        if (ok) ok = gpu_compute_sync(gpu);
        if (ok) ok = gpu_d2h_sync(gpu, res.data(), res_dev, hc_bytes);
        if (ok) {
            ple_hist.resize(ple_hist_elements(pd));
            ok = gpu_d2h_sync(gpu, ple_hist.data(), hist, hist_bytes);
        }

        gpu_free(gpu, emb_dev, emb_bytes);
        gpu_free(gpu, res_dev, hc_bytes);
        gpu_free(gpu, key, hc_bytes);
        gpu_free(gpu, value, hidden_bytes);
        gpu_free(gpu, qnorm, hc_bytes);
        gpu_free(gpu, gated, hc_bytes);
        gpu_free(gpu, xnorm, hc_bytes);
        gpu_free(gpu, conv_out, hc_bytes);
        gpu_free(gpu, gate_vals, static_cast<size_t>(cfg.hc) * sizeof(float));
        if (!ok) throw std::runtime_error("W3 PLE apply failed");
        ++chain->counters().w3_vec_ops;
    }

    void apply_ple(std::vector<float> & res, const std::vector<float> & emb) {
        if (runtime_ && chain) {
            apply_ple_w3(res, emb);
            return;
        }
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

    void ensure_gdn_device_temps(const GdnDims & d, GdnDeviceState & gd) {
        if (gd.ready) return;
        const auto alloc = [&](size_t bytes) -> void * {
            void * p = gpu_alloc(gpu, bytes);
            if (!p) throw std::runtime_error("W5 GDN scratch allocation failed");
            return p;
        };
        gd.qkvz = alloc(static_cast<size_t>(gdn_qkvz_width(d)) * sizeof(float));
        gd.ba = alloc(static_cast<size_t>(2 * d.n_v_heads) * sizeof(float));
        gd.beta = alloc(static_cast<size_t>(d.n_v_heads) * sizeof(float));
        gd.decay = alloc(static_cast<size_t>(d.n_v_heads) * sizeof(float));
        gd.conv_out = alloc(static_cast<size_t>(::si::gdn_conv_channels(d)) * sizeof(float));
        gd.delta_out = alloc(static_cast<size_t>(gdn_gated_width(d)) * sizeof(float));
        gd.gated = alloc(static_cast<size_t>(gdn_gated_width(d)) * sizeof(float));
        gd.ready = true;
    }

    std::vector<float> gdn_forward_w3(const LayerW & L, int il,
                                       const std::vector<float> & qkvz_host,
                                       const std::vector<float> & ba_host) {
        if (!runtime_ || !chain || !runtime_->sessions())
            throw std::runtime_error("W4 SessionManager is unavailable");
        const GdnDims d = make_gdn_dims(runtime_->spec().recurrent);
        if (d.v_dim != d.state_rows || d.state_cols != cfg.ssm_head_dim) {
            throw std::runtime_error("W3 GDN rectangular/state layout mismatch with ModelSpec");
        }
        GdnDeviceState & gd = gdn_dev[(size_t)L.gdn_idx];
        ensure_gdn_device_temps(d, gd);

        auto * sessions = runtime_->sessions();
        const int sid = runtime_->sessionId();
        void * state_dev = sessions->gdnStateDev(sid, il);
        void * conv_dev = sessions->gdnConvDev(sid, il);
        if (!state_dev || !conv_dev)
            throw std::runtime_error("W4 SessionManager GDN device state is not allocated");

        const size_t state_bytes = gdn_state_bytes(d);
        const size_t conv_bytes = gdn_conv_hist_bytes(d);
        if (!gd.state) {
            std::vector<uint8_t> zeros(std::max(state_bytes, conv_bytes), 0);
            if (!gpu_h2d_sync(gpu, state_dev, zeros.data(), state_bytes) ||
                !gpu_h2d_sync(gpu, conv_dev, zeros.data(), conv_bytes))
                throw std::runtime_error("failed to initialize W4 GDN state");
            gd.state = state_dev;
            gd.conv_hist = conv_dev;
        }

        if (!gpu_h2d_sync(gpu, gd.qkvz, qkvz_host.data(), qkvz_host.size() * sizeof(float)) ||
            !gpu_h2d_sync(gpu, gd.ba, ba_host.data(), ba_host.size() * sizeof(float)))
            throw std::runtime_error("W3 GDN input upload failed");

        const float * dt_bias = static_cast<const float *>(
            chain->constant(L.gdn.dt_bias, static_cast<size_t>(d.n_v_heads) * sizeof(float)));
        const float * ssm_a = static_cast<const float *>(
            chain->constant(L.gdn.ssm_a, static_cast<size_t>(d.n_v_heads) * sizeof(float)));
        const float * conv_w = static_cast<const float *>(device_tensor(*L.gdn.conv_weight));
        const float * ssm_norm = static_cast<const float *>(
            chain->constant(L.gdn.ssm_norm, static_cast<size_t>(d.v_dim) * sizeof(float)));
        if (!dt_bias || !ssm_a || !conv_w || !ssm_norm)
            throw std::runtime_error("W3 GDN constant weight upload failed");

        const bool ok = gpu_gdn_step_f32(
            gpu, static_cast<const float *>(gd.qkvz), static_cast<const float *>(gd.ba),
            dt_bias, ssm_a, conv_w, ssm_norm,
            static_cast<float *>(state_dev), static_cast<float *>(conv_dev),
            static_cast<float *>(gd.beta), static_cast<float *>(gd.decay),
            static_cast<float *>(gd.conv_out), static_cast<float *>(gd.delta_out),
            static_cast<float *>(gd.gated), d);
        if (!ok || !gpu_compute_sync(gpu))
            throw std::runtime_error("W3 gpu_gdn_step_f32 failed");
        ++chain->counters().w3_gdn_steps;

        std::vector<float> gated(static_cast<size_t>(gdn_gated_width(d)));
        if (!gpu_d2h_sync(gpu, gated.data(), gd.gated, gated.size() * sizeof(float)))
            throw std::runtime_error("W3 GDN gated output download failed");

        // Keep the retained host snapshot/rollback mirror coherent.  The W4
        // device state remains canonical for the new chain; MTP rollback uploads
        // this mirror back through sync_gdn_device_from_host().
        GdnState & st = gdn_states[(size_t)L.gdn_idx];
        st.ssm.resize(gdn_state_elements(d));
        st.conv_hist.resize(static_cast<size_t>(::si::gdn_conv_channels(d)) * (d.conv_k - 1));
        if (!gpu_d2h_sync(gpu, st.ssm.data(), state_dev, state_bytes) ||
            !gpu_d2h_sync(gpu, st.conv_hist.data(), conv_dev, conv_bytes))
            throw std::runtime_error("W3 GDN state mirror download failed");

        const Tensor & ow = *L.gdn.ssm_out;
        std::vector<float> out((size_t)cfg.hidden, 0.0f);
        if (!chain->matvec(device_tensor(ow), ow.type, ow.rows(), ow.ne0(),
                            gated.data(), out.data()))
            throw std::runtime_error("W3 GDN output projection failed");
        ++chain->counters().w3_vec_ops;
        return out;
    }

    void sync_gdn_device_from_host(int il) {
        if (!runtime_ || !runtime_->sessions() || !chain) return;
        const auto & L = layers[(size_t)il];
        const GdnDims d = make_gdn_dims(runtime_->spec().recurrent);
        void * state = runtime_->sessions()->gdnStateDev(runtime_->sessionId(), il);
        void * conv = runtime_->sessions()->gdnConvDev(runtime_->sessionId(), il);
        GdnState & st = gdn_states[(size_t)L.gdn_idx];
        if (state && st.ssm.size() == gdn_state_elements(d))
            gpu_h2d_sync(gpu, state, st.ssm.data(), gdn_state_bytes(d));
        if (conv && st.conv_hist.size() ==
                        static_cast<size_t>(::si::gdn_conv_channels(d)) * (d.conv_k - 1))
            gpu_h2d_sync(gpu, conv, st.conv_hist.data(), gdn_conv_hist_bytes(d));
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
        std::vector<float> ba((size_t)(nv * 2));
        if (runtime_ && chain) {
            const Tensor & qw = *L.gdn.qkv_gate;
            const Tensor & bw = *L.gdn.beta_alpha;
            if (!chain->matvec(device_tensor(qw), qw.type, qw.rows(), qw.ne0(),
                                cur_.data(), qkvz.data()) ||
                !chain->matvec(device_tensor(bw), bw.type, bw.rows(), bw.ne0(),
                                cur_.data(), ba.data()))
                throw std::runtime_error("W5 GDN projection matvec failed");
            dump("beta_alpha", il, ba.data(), ba.size());
            dump("qkvz", il, qkvz.data(), qkvz.size());
            return gdn_forward_w3(L, il, qkvz, ba);
        }
        matvec(*L.gdn.qkv_gate, cur_.data(), qkvz.data());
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

    void ensure_qsa_device_temps(const QsaAttentionDims & ad, int cap_cells, int cap_pools,
                                  int idx_dim, int idx_heads, QsaDeviceState & qd) {
        if (qd.ready) return;
        const auto alloc = [&](size_t bytes) -> void * {
            void * p = gpu_alloc(gpu, bytes);
            if (!p) throw std::runtime_error("W5 QSA scratch allocation failed");
            return p;
        };
        const size_t q_bytes = static_cast<size_t>(ad.n_heads) * ad.q_head_stride() * sizeof(float);
        const size_t kv_bytes = static_cast<size_t>(ad.n_kv_heads) * ad.head_dim * sizeof(float);
        const size_t idx_q_bytes = static_cast<size_t>(idx_heads) * idx_dim * sizeof(float);
        qd.q = alloc(q_bytes);
        qd.k = alloc(kv_bytes);
        qd.v = alloc(kv_bytes);
        qd.idx_k = alloc(static_cast<size_t>(idx_dim) * sizeof(float));
        qd.idx_q = alloc(idx_q_bytes);
        qd.attn_out = alloc(static_cast<size_t>(ad.n_heads) * ad.head_dim * sizeof(float));
        qd.raw_cache = alloc(static_cast<size_t>(cap_cells) * idx_dim * sizeof(float));
        qd.scores = alloc(static_cast<size_t>(cap_pools) * sizeof(float));
        qd.sel_pools = alloc(static_cast<size_t>(cap_pools) * sizeof(int32_t));
        qd.pools_count = alloc(sizeof(int32_t));
        qd.cells = alloc(static_cast<size_t>(cap_cells) * sizeof(int32_t));
        qd.cells_count = alloc(sizeof(int32_t));
        qd.stats = alloc(3 * sizeof(int64_t));
        qd.err = alloc(sizeof(int32_t));
        const int32_t zero_err = 0;
        if (!gpu_h2d_sync(gpu, qd.err, &zero_err, sizeof(int32_t)))
            throw std::runtime_error("QSA err reset failed");
        qd.ready = true;
    }

    std::vector<float> qsa_forward_w2(const LayerW & L, QsaState & st, int position, int il,
                                       const std::vector<float> & qpacked,
                                       const std::vector<float> & kcur,
                                       const std::vector<float> & vcur) {
        if (!runtime_ || !chain || !runtime_->sessions() || !runtime_->pageManagerForLayer(il))
            throw std::runtime_error("W4 PageManager/SessionManager is unavailable for QSA");
        const int hd = cfg.head_dim;
        const int nq = cfg.n_heads;
        const int nkv = cfg.n_kv_heads;
        const int kv_dim = nkv * hd;
        const int q_dim = nq * hd;
        const int idim = cfg.indexer_head_dim;
        const int inh = cfg.indexer_heads;
        const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;

        auto * pm = runtime_->pageManagerForLayer(il);
        const int sid = runtime_->sessionId();
        if (pm->appendTokens(sid, position + 1) < 0)
            throw std::runtime_error("W4 PageManager appendTokens failed");
        if (!pm->waitCopies())
            throw std::runtime_error("W4 PageManager copy completion failed");
        const uint64_t bt_event = pm->flushBlockTableAsync(sid);
        if (bt_event && !gpu_event_wait_compute(gpu, bt_event))
            throw std::runtime_error("W4 block table event wait failed");
        const int32_t * bt = pm->blockTableDevice(sid);
        if (!bt) throw std::runtime_error("W4 block table device pointer is null");

        W4SplitKvView view = chain->bindSplitKv(pm);
        if (!view.k_pool || !view.v_pool || view.physical_pages <= 0)
            throw std::runtime_error("W4 PageManager KV pool view is invalid");
        const int max_logical = pm->config().max_logical_pages;
        const int cap_cells = max_logical * view.page_tokens;
        const int cap_pools = (cap_cells + kp - 1) / kp;

        QsaAttentionDims ad;
        ad.n_heads = nq;
        ad.n_kv_heads = nkv;
        ad.head_dim = hd;
        ad.page_tokens = view.page_tokens;
        ad.rope_dim = cfg.rope_dim;
        ad.rope_base = cfg.rope_base;
        ad.rms_eps = cfg.rms_eps;
        ad.output_gate = true;
        QsaDeviceState & qd = qsa_dev[(size_t)L.qsa_idx];
        ensure_qsa_device_temps(ad, cap_cells, cap_pools, idim, inh, qd);

        if (!gpu_h2d_sync(gpu, qd.q, qpacked.data(), qpacked.size() * sizeof(float)) ||
            !gpu_h2d_sync(gpu, qd.k, kcur.data(), kcur.size() * sizeof(float)) ||
            !gpu_h2d_sync(gpu, qd.v, vcur.data(), vcur.size() * sizeof(float)))
            throw std::runtime_error("W2 QSA Q/K/V upload failed");

        const bool indexer_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                     std::getenv("SI_QSA_DENSE") == nullptr;
        if (indexer_enabled) {
            std::vector<float> ik((size_t)idim), iq((size_t)inh * idim);
            const Tensor & ikw = *L.qsa.idx_k;
            const Tensor & iqw = *L.qsa.idx_q;
            if (!chain->matvec(device_tensor(ikw), ikw.type, ikw.rows(), ikw.ne0(),
                                 cur_.data(), ik.data()) ||
                !chain->matvec(device_tensor(iqw), iqw.type, iqw.rows(), iqw.ne0(),
                                 cur_.data(), iq.data()))
                throw std::runtime_error("W2 QSA indexer projection failed");
            if (!gpu_h2d_sync(gpu, qd.idx_k, ik.data(), ik.size() * sizeof(float)) ||
                !gpu_h2d_sync(gpu, qd.idx_q, iq.data(), iq.size() * sizeof(float)))
                throw std::runtime_error("W2 QSA indexer input upload failed");

            void * w4_pools = runtime_->sessions()->qsaIndexerPoolsDev(sid, il);
            if (!w4_pools) throw std::runtime_error("W4 QSA indexer pools are not allocated");
            gpu_qsa_idx_stats_zero(gpu, static_cast<int64_t *>(qd.stats));

            QsaIndexerForwardArgs ia;
            ia.k_proj = static_cast<const float *>(qd.idx_k);
            ia.q_proj = static_cast<float *>(qd.idx_q);
            ia.raw_cache = static_cast<float *>(qd.raw_cache);
            ia.pools = static_cast<float *>(w4_pools);
            ia.cap_cells = cap_cells;
            ia.cap_pools = cap_pools;
            ia.idx_k_norm_w = static_cast<const float *>(
                chain->constant(L.qsa.idx_k_norm, static_cast<size_t>(idim) * sizeof(float)));
            ia.idx_q_norm_w = static_cast<const float *>(
                chain->constant(L.qsa.idx_q_norm, static_cast<size_t>(idim) * sizeof(float)));
            ia.scores = static_cast<float *>(qd.scores);
            ia.sel_pools = static_cast<int32_t *>(qd.sel_pools);
            ia.pools_count = static_cast<int32_t *>(qd.pools_count);
            ia.cells = static_cast<int32_t *>(qd.cells);
            ia.cells_count = static_cast<int32_t *>(qd.cells_count);
            ia.stats = static_cast<int64_t *>(qd.stats);
            ia.err_dev = static_cast<int32_t *>(qd.err);
            ia.M = 1;
            ia.pos0 = position;
            ia.dims.n_heads = inh;
            ia.dims.head_dim = idim;
            ia.dims.kpool = kp;
            ia.dims.top_k_cells = cfg.indexer_top_k;
            ia.dims.rope_dim = cfg.rope_dim;
            ia.dims.rope_base = cfg.rope_base;
            ia.dims.rms_eps = cfg.rms_eps;
            ia.n_pool_stride = cap_pools;
            ia.pools_stride = cap_pools;
            ia.cells_stride = cap_cells;
            ia.indexer_enabled = true;
            const int rc = gpu_qsa_indexer_forward_projected(gpu, ia);
            if (rc != QSA_OK) throw std::runtime_error("W2 indexer forward rc=" + std::to_string(rc));
            ++chain->counters().w2_indexer_chunks;
        } else {
            const int rc = gpu_qsa_idx_dense_cells(
                gpu, static_cast<int32_t *>(qd.cells),
                static_cast<int32_t *>(qd.cells_count),
                static_cast<int64_t *>(qd.stats), 1, position, cap_cells, cap_cells);
            if (rc != QSA_OK) throw std::runtime_error("W2 dense cell generation failed");
        }

        QsaQkPreprocessArgs pa;
        pa.q = static_cast<float *>(qd.q);
        pa.k = static_cast<float *>(qd.k);
        pa.q_norm_w = static_cast<const float *>(
            chain->constant(L.qsa.q_norm, static_cast<size_t>(hd) * sizeof(float)));
        pa.k_norm_w = static_cast<const float *>(
            chain->constant(L.qsa.k_norm, static_cast<size_t>(hd) * sizeof(float)));
        pa.M = 1;
        pa.pos0 = position;
        pa.n_heads = nq;
        pa.n_kv_heads = nkv;
        pa.head_dim = hd;
        pa.has_gate = true;
        pa.rope_dim = cfg.rope_dim;
        pa.rope_base = cfg.rope_base;
        pa.eps = cfg.rms_eps;
        if (gpu_qsa_qk_preprocess(gpu, pa) != QSA_OK)
            throw std::runtime_error("W2 qk_preprocess failed");
        ++chain->counters().w2_qk_preprocess;

        QsaKvAppendArgs ka;
        ka.k_new = static_cast<const float *>(qd.k);
        ka.v_new = static_cast<const float *>(qd.v);
        ka.k_pool = static_cast<float *>(view.k_pool);
        ka.v_pool = static_cast<float *>(view.v_pool);
        ka.block_table = bt;
        ka.M = 1;
        ka.pos0 = position;
        ka.page_tokens = view.page_tokens;
        ka.kv_dim = kv_dim;
        ka.n_phys_pages = view.physical_pages;
        ka.n_logical_pages = max_logical;
        ka.page_stride_elems = view.page_stride_elems;
        ka.err_dev = static_cast<int32_t *>(qd.err);
        if (gpu_qsa_kv_append(gpu, ka) != QSA_OK)
            throw std::runtime_error("W2 kv_append failed");
        ++chain->counters().w2_kv_append;

        QsaAttentionArgs aa;
        aa.q = static_cast<const float *>(qd.q);
        aa.k_pool = static_cast<const float *>(view.k_pool);
        aa.v_pool = static_cast<const float *>(view.v_pool);
        aa.block_table = bt;
        aa.cells = static_cast<const int32_t *>(qd.cells);
        aa.cells_count = static_cast<const int32_t *>(qd.cells_count);
        aa.out = static_cast<float *>(qd.attn_out);
        aa.err_dev = static_cast<int32_t *>(qd.err);
        aa.M = 1;
        aa.pos0 = position;
        aa.n_heads = nq;
        aa.n_kv_heads = nkv;
        aa.head_dim = hd;
        aa.page_tokens = view.page_tokens;
        aa.n_phys_pages = view.physical_pages;
        aa.n_logical_pages = max_logical;
        aa.page_stride_elems = view.page_stride_elems;
        aa.cells_stride = cap_cells;
        aa.dense = !indexer_enabled;
        aa.has_gate = true;
        aa.scale = 1.0f / std::sqrt(float(hd));
        if (gpu_qsa_attention(gpu, aa) != QSA_OK)
            throw std::runtime_error("W2 attention launch failed");
        ++chain->counters().w2_attention;
        if (!gpu_compute_sync(gpu)) throw std::runtime_error("W2 attention sync failed");

        int32_t err_code = 0;
        if (!gpu_d2h_sync(gpu, &err_code, qd.err, sizeof(int32_t)) || err_code != 0)
            throw std::runtime_error("W2 QSA kernel error code=" + std::to_string(err_code));

        std::vector<float> attn((size_t)q_dim, 0.0f);
        if (!gpu_d2h_sync(gpu, attn.data(), qd.attn_out, attn.size() * sizeof(float)))
            throw std::runtime_error("W2 attention output download failed");

        st.k_cache.resize((size_t)(position + 1) * kv_dim);
        st.v_cache.resize((size_t)(position + 1) * kv_dim);
        if (!gpu_d2h_sync(gpu, st.k_cache.data() + (size_t)position * kv_dim,
                          qd.k, static_cast<size_t>(kv_dim) * sizeof(float)) ||
            !gpu_d2h_sync(gpu, st.v_cache.data() + (size_t)position * kv_dim,
                          qd.v, static_cast<size_t>(kv_dim) * sizeof(float)))
            throw std::runtime_error("W2 KV host mirror download failed");

        const Tensor & ow = *L.qsa.wo;
        std::vector<float> out((size_t)cfg.hidden, 0.0f);
        if (!chain->matvec(device_tensor(ow), ow.type, ow.rows(), ow.ne0(),
                            attn.data(), out.data()))
            throw std::runtime_error("W2 QSA output projection failed");
        ++chain->counters().w1_matvec;
        return out;
    }

    std::vector<float> qsa_forward(const LayerW & L, QsaState & st, int position, int il) {
        const int hd = cfg.head_dim;
        const int nq = cfg.n_heads;
        const int nkv = cfg.n_kv_heads;
        const int kv_dim = nkv * hd;
        const int q_dim = nq * hd;
        if ((int)(st.k_cache.size() / (size_t)kv_dim) != position) {
            throw std::runtime_error("QSA KV cache out of sync with position");
        }
        std::vector<float> qpacked((size_t)(q_dim * 2));
        std::vector<float> kcur((size_t)kv_dim);
        std::vector<float> vcur((size_t)kv_dim);
        if (runtime_ && chain) {
            const Tensor & qw = *L.qsa.wq;
            const Tensor & kw = *L.qsa.wk;
            const Tensor & vw = *L.qsa.wv;
            if (!chain->matvec(device_tensor(qw), qw.type, qw.rows(), qw.ne0(),
                                cur_.data(), qpacked.data()) ||
                !chain->matvec(device_tensor(kw), kw.type, kw.rows(), kw.ne0(),
                                cur_.data(), kcur.data()) ||
                !chain->matvec(device_tensor(vw), vw.type, vw.rows(), vw.ne0(),
                                cur_.data(), vcur.data()))
                throw std::runtime_error("W2 QSA Q/K/V projection failed");
            return qsa_forward_w2(L, st, position, il, qpacked, kcur, vcur);
        }
        matvec(*L.qsa.wq, cur_.data(), qpacked.data());
        matvec(*L.qsa.wk, cur_.data(), kcur.data());
        matvec(*L.qsa.wv, cur_.data(), vcur.data());

        for (int h = 0; h < nq; ++h) {
            float * q = qpacked.data() + (size_t)h * (2 * hd);
            rmsnorm_inplace(q, L.qsa.q_norm, hd, cfg.rms_eps);
            rope_partial(q, hd, position, cfg.rope_dim, cfg.rope_base);
        }
        for (int h = 0; h < nkv; ++h) {
            float * k = kcur.data() + (size_t)h * hd;
            rmsnorm_inplace(k, L.qsa.k_norm, hd, cfg.rms_eps);
            rope_partial(k, hd, position, cfg.rope_dim, cfg.rope_base);
        }
        st.k_cache.insert(st.k_cache.end(), kcur.begin(), kcur.end());
        st.v_cache.insert(st.v_cache.end(), vcur.begin(), vcur.end());
        const int n = position + 1;

        // ---- QSA block indexer: score compressed blocks and select cells ----
        // At n <= indexer_top_k every complete block is selected and the cell
        // list is exactly 0..n-1, so this is numerically the old dense path.
        std::vector<int> cells;
        const bool idx_enabled = L.qsa.idx_q && L.qsa.idx_k &&
                                 std::getenv("SI_QSA_DENSE") == nullptr;
        if (idx_enabled) {
            const int idim = cfg.indexer_head_dim;
            const int inh = cfg.indexer_heads;
            const int kp = L.qsa.kpool > 0 ? L.qsa.kpool : cfg.compress_ratio;
            std::vector<float> ik((size_t)idim);
            matvec(*L.qsa.idx_k, cur_.data(), ik.data());
            st.idx_raw.insert(st.idx_raw.end(), ik.begin(), ik.end());
            // A block becomes poolable once kp raw keys are present.
            if (n % kp == 0) {
                std::vector<float> pooled((size_t)idim);
                const size_t base = (size_t)(n - kp) * (size_t)idim;
                pool_index_block(st.idx_raw.data() + base, kp, idim,
                                 L.qsa.idx_k_norm, n - kp,
                                 cfg.rope_dim, cfg.rope_base, cfg.rms_eps,
                                 pooled.data());
                st.idx_pools.insert(st.idx_pools.end(), pooled.begin(), pooled.end());
            }
            const int n_pool = n / kp;
            std::vector<float> iq((size_t)inh * (size_t)idim);
            matvec(*L.qsa.idx_q, cur_.data(), iq.data());
            for (int h = 0; h < inh; ++h) {
                float * qh = iq.data() + (size_t)h * idim;
                idx_rmsnorm(qh, L.qsa.idx_q_norm, idim, cfg.rms_eps);
                idx_rope(qh, idim, position, cfg.rope_dim, cfg.rope_base);
            }
            std::vector<float> scores;
            const float iscale = 1.0f / std::sqrt(float(idim));
            score_index_pools(iq.data(), inh, idim, st.idx_pools.data(), n_pool,
                             iscale, scores);
            const int topk_cells = qsa_topk_override > 0 ? qsa_topk_override : cfg.indexer_top_k;
            const int n_top = std::min(n_pool, topk_cells / kp);
            std::vector<int> pools = select_top_pools(scores, n_top);
            cells = build_selected_cells(n, kp, pools);
            ++st.idx_queries;
            st.idx_pools_total += (uint64_t)n_pool;
            st.idx_selected_cells_total += (uint64_t)cells.size();

            if (qsa_dump_on() && il < cfg.n_layer && qsa_dump_pos.count(position)) {
                const std::string base = qsa_dump_dir + "/qsa_p" +
                                         std::to_string(position) + "_L" + std::to_string(il) + "_";
                auto wrf = [&](const std::string & suf, const float * d, size_t cnt) {
                    FILE * f = std::fopen((base + suf).c_str(), "wb");
                    if (f) { std::fwrite(d, sizeof(float), cnt, f); std::fclose(f); }
                };
                auto wri = [&](const std::string & suf, const int * d, size_t cnt) {
                    FILE * f = std::fopen((base + suf).c_str(), "wb");
                    if (f) { std::fwrite(d, sizeof(int), cnt, f); std::fclose(f); }
                };
                wrf("q.f32", iq.data(), iq.size());
                wrf("pools_all.f32", st.idx_pools.data(), (size_t)n_pool * idim);
                wrf("scores.f32", scores.data(), scores.size());
                wri("pools_sel.i32", pools.data(), pools.size());
                wri("cells.i32", cells.data(), cells.size());
            }
        } else {
            cells.resize((size_t)n);
            std::iota(cells.begin(), cells.end(), 0);
        }

        std::vector<float> attn((size_t)q_dim, 0.0f);
        const float scale = 1.0f / std::sqrt(float(hd));
        const int group = nq / nkv;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < nq; ++h) {
            const int kvh = h / group;
            const float * q = qpacked.data() + (size_t)h * (2 * hd);
            float * outh = attn.data() + (size_t)h * hd;
            // Gate is applied with the engine's original fast sigmoid to keep
            // the <=2048 path bit-identical to the validated dense kernel.
            attend_head_sparse(q, st.k_cache.data(), st.v_cache.data(), kv_dim, kvh,
                               cells, hd, scale, nullptr, outh);
            const float * g = q + hd;
            for (int d = 0; d < hd; ++d) outh[d] *= sigmoidf_fast(g[d]);
        }
        dump("kqv_out", il, attn.data(), attn.size());
        std::vector<float> out((size_t)cfg.hidden);
        matvec(*L.qsa.wo, attn.data(), out.data());
        dump("linear_attn_out", il, out.data(), out.size());
        return out;
    }

    struct W3Route {
        std::vector<int> experts;
        std::vector<float> weights;
        std::vector<float> probs;
    };

    W3Route moe_route_w3(const LayerW & L) {
        const int n_exp = cfg.n_experts;
        const int topk = cfg.n_experts_used;
        const size_t x_bytes = static_cast<size_t>(cfg.hidden) * sizeof(float);
        const size_t p_bytes = static_cast<size_t>(n_exp) * sizeof(float);
        const size_t k_bytes = static_cast<size_t>(topk) * sizeof(float);
        void * x = gpu_alloc(gpu, x_bytes);
        void * logits = gpu_alloc(gpu, p_bytes);
        void * probs = gpu_alloc(gpu, p_bytes);
        void * ids = gpu_alloc(gpu, static_cast<size_t>(topk) * sizeof(int32_t));
        void * weights = gpu_alloc(gpu, k_bytes);
        if (!x || !logits || !probs || !ids || !weights)
            throw std::runtime_error("W3 MoE router scratch allocation failed");
        const Tensor & rw = *L.moe.router;
        bool ok = gpu_h2d_sync(gpu, x, cur_.data(), x_bytes);
        if (ok) {
            ok = gpu_moe_router_f32(
                gpu, static_cast<const float *>(x), device_tensor(rw),
                static_cast<int>(rw.type),
                1, cfg.hidden, n_exp,
                static_cast<float *>(logits), static_cast<float *>(probs),
                static_cast<int32_t *>(ids), static_cast<float *>(weights),
                topk, 6.103515625e-5f, true);
        }
        if (ok) ok = gpu_compute_sync(gpu);
        W3Route route;
        route.probs.resize(n_exp);
        route.experts.resize(topk);
        route.weights.resize(topk);
        if (ok) ok = gpu_d2h_sync(gpu, route.probs.data(), probs, p_bytes);
        if (ok) ok = gpu_d2h_sync(gpu, route.experts.data(), ids,
                                   static_cast<size_t>(topk) * sizeof(int32_t));
        if (ok) ok = gpu_d2h_sync(gpu, route.weights.data(), weights, k_bytes);
        gpu_free(gpu, x, x_bytes);
        gpu_free(gpu, logits, p_bytes);
        gpu_free(gpu, probs, p_bytes);
        gpu_free(gpu, ids, static_cast<size_t>(topk) * sizeof(int32_t));
        gpu_free(gpu, weights, k_bytes);
        if (!ok) throw std::runtime_error("W3 MoE router/top-k failed");
        ++chain->counters().w3_vec_ops;
        return route;
    }

    std::vector<float> run_w3_shared_expert(const LayerW & L,
                                            const std::vector<float> & routed) {
        const int hidden = cfg.hidden;
        const int ff = cfg.expert_ff;
        const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
        const size_t f_bytes = static_cast<size_t>(ff) * sizeof(float);
        void * x = gpu_alloc(gpu, h_bytes);
        void * out = gpu_alloc(gpu, h_bytes);
        void * gate = gpu_alloc(gpu, f_bytes);
        void * up = gpu_alloc(gpu, f_bytes);
        void * ff_h = gpu_alloc(gpu, f_bytes);
        void * down = gpu_alloc(gpu, h_bytes);
        void * sg = gpu_alloc(gpu, sizeof(float));
        if (!x || !out || !gate || !up || !ff_h || !down || !sg)
            throw std::runtime_error("W3 shared expert scratch allocation failed");
        bool ok = gpu_h2d_sync(gpu, x, cur_.data(), h_bytes);
        if (ok) ok = gpu_h2d_sync(gpu, out, routed.data(), h_bytes);
        const float * gate_inp = static_cast<const float *>(
            chain->constant(L.moe.shexp_gate_inp, h_bytes));
        const Tensor & gw = *L.moe.gate_shexp;
        const Tensor & uw = *L.moe.up_shexp;
        const Tensor & dw = *L.moe.down_shexp;
        if (ok) ok = gate_inp && gpu_moe_shared_expert_f32(
            gpu, static_cast<const float *>(x),
            device_tensor(gw), static_cast<int>(gw.type),
            device_tensor(uw), static_cast<int>(uw.type),
            device_tensor(dw), static_cast<int>(dw.type), gate_inp, 1, hidden, ff,
            static_cast<float *>(gate), static_cast<float *>(up),
            static_cast<float *>(ff_h), static_cast<float *>(down),
            static_cast<float *>(sg), static_cast<float *>(out));
        if (ok) ok = gpu_compute_sync(gpu);
        std::vector<float> result(hidden);
        if (ok) ok = gpu_d2h_sync(gpu, result.data(), out, h_bytes);
        gpu_free(gpu, x, h_bytes);
        gpu_free(gpu, out, h_bytes);
        gpu_free(gpu, gate, f_bytes);
        gpu_free(gpu, up, f_bytes);
        gpu_free(gpu, ff_h, f_bytes);
        gpu_free(gpu, down, h_bytes);
        gpu_free(gpu, sg, sizeof(float));
        if (!ok) throw std::runtime_error("W3 shared expert failed");
        ++chain->counters().w3_vec_ops;
        return result;
    }

    std::vector<float> run_w4_routed_experts(
            const LayerW & L, int il, const std::vector<int> & experts,
            const std::vector<float> & weights, const std::vector<float> & probs) {
        if (!runtime_ || !chain || !runtime_->experts())
            throw std::runtime_error("W4 ExpertCache is unavailable");
        ensure_moe_scratch();
        auto * cache = runtime_->experts();
        auto * predictor = runtime_->predictor();

        const int topk = cfg.n_experts_used;
        std::vector<uint16_t> current;
        current.reserve(topk);
        std::vector<int32_t> ids(topk);
        std::vector<float> ws(topk);
        for (int k = 0; k < topk; ++k) {
            const int e = experts[(size_t)k];
            if (e < 0 || e >= cfg.n_experts) {
                throw std::runtime_error("W3 router returned invalid expert id " +
                                         std::to_string(e) + " at layer " + std::to_string(il));
            }
            current.push_back(static_cast<uint16_t>(e));
            ids[(size_t)k] = e;
            ws[(size_t)k] = weights[(size_t)k];
        }

        const std::vector<uint16_t> * predicted = nullptr;
        std::vector<uint16_t> forecast;
        if (predictor) {
            predictor->submitHostProbs(static_cast<uint64_t>(pos), il,
                                      probs.data(), cfg.n_experts);
            ++chain->counters().predictor_submits;
            if (predictor->latestLayer(il, forecast)) {
                bool valid = forecast.size() <= static_cast<size_t>(cfg.n_experts_used) * 2;
                for (uint16_t e : forecast) {
                    if (e >= static_cast<uint16_t>(cfg.n_experts)) valid = false;
                }
                if (valid) predicted = &forecast;
                else forecast.clear();
            }
        }

        const LayerExpertPlan plan = cache->planLayer(il, current, predicted);
        ++chain->counters().w4_expert_plans;
        if (!cache->setAssignmentsHost(il, 1, ids.data(), ws.data()))
            throw std::runtime_error("W4 setAssignmentsHost failed");
        const uint64_t map_event = cache->flushSlotMapAsync(il);
        if (map_event && !gpu_event_sync(gpu, map_event))
            throw std::runtime_error("W4 slot_map upload wait failed");
        const uint64_t assign_event = cache->assignmentEvent(il);
        if (assign_event && !gpu_event_sync(gpu, assign_event))
            throw std::runtime_error("W4 assignment upload wait failed");

        // Merge3 hard fence: every W4 ExpertCache-driven MoE kernel launch is
        // preceded by this idempotent compute-stream wait.  Eviction/reload is
        // only performed through planLayer/evictSlot; this path never releases a
        // slot directly with releaseSlot(..., 0).
        cache->waitForCompute(il);

        if (!gpu_h2d_sync(gpu, moe_x_dev, cur_.data(),
                          static_cast<size_t>(cfg.hidden) * sizeof(float)))
            throw std::runtime_error("W4 MoE activation H2D failed");

        GpuMoeGroupedArgs args;
        cache->buildMoeArgs(il, 1, static_cast<const float *>(moe_x_dev),
                            static_cast<float *>(moe_out_dev), args);
        if (!gpu_moe_grouped(gpu, args))
            throw std::runtime_error("W1 gpu_moe_grouped launch failed");
        ++chain->counters().w4_expert_launches;
        if (!gpu_compute_sync(gpu))
            throw std::runtime_error("W4 grouped MoE compute sync failed");

        std::vector<float> out((size_t)cfg.hidden, 0.0f);
        if (!gpu_d2h_sync(gpu, out.data(), moe_out_dev,
                          static_cast<size_t>(cfg.hidden) * sizeof(float)))
            throw std::runtime_error("W4 MoE output D2H failed");
        cache->endStep();
        (void)plan;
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

        std::vector<float> out;
        bool routed_done = false;
        if (runtime_ && chain && runtime_->experts()) {
            const W3Route route = moe_route_w3(L);
            out = run_w4_routed_experts(L, il, route.experts, route.weights, route.probs);
            out = run_w3_shared_expert(L, out);
            routed_done = true;
        }

        // Prediction-driven dynamic expert slot admission for this layer.
        // The manager decides pin/demand/prefetch/eviction; we execute its copy
        // ops and wait on any in-flight prefetch that compute now needs.
        if (!routed_done) {
        bool use_slots = expert_cache_enabled && expert_gpu_ok && expert_mgr &&
                         il < kQwen4MainLayers;
        std::unordered_map<uint16_t, int> slot_of;
        if (use_slots) {
            std::vector<uint16_t> current;
            current.reserve(topk);
            for (int k = 0; k < topk; ++k) current.push_back((uint16_t)idx[(size_t)k]);
            std::vector<uint16_t> next_storage;
            const std::vector<uint16_t> * next_pred =
                resolve_next_prediction(il, current, next_storage);
            try {
                auto pr = expert_mgr->plan_layer(il, current, next_pred);
                execute_expert_ops(il, pr.new_ops);
                wait_demand_events(pr.layer.inflight_demand_waits);
                for (const auto & ps : pr.layer.pinned_slots)
                    slot_of[ps.expert_id] = ps.slot;
            } catch (const std::exception & ex) {
                std::fprintf(stderr, "[engine] expert slot cache disabled after error: %s\n", ex.what());
                expert_gpu_ok = false;
                use_slots = false;
                slot_of.clear();
            }
        }

        out.assign((size_t)hidden, 0.0f);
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
            bool slot_done = false;
            if (use_slots) {
                auto sit = slot_of.find((uint16_t)e);
                if (sit != slot_of.end()) {
                    const int si = sit->second;
                    bool ok = expert_slot_gemv(il, si, 0, *L.moe.gate_exps, ff, hidden,
                                                cur_.data(), gate.data());
                    ok = ok && expert_slot_gemv(il, si, 1, *L.moe.up_exps, ff, hidden,
                                                cur_.data(), up.data());
                    if (ok) {
                        for (int i = 0; i < ff; ++i)
                            h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
                        ok = expert_slot_gemv(il, si, 2, *L.moe.down_exps, hidden, ff,
                                              h.data(), down.data());
                    }
                    if (ok) {
                        slot_done = true;
                    } else {
                        // Slot GEMV failed mid-expert: recompute this expert on CPU.
                        matvec_raw(expert_ptr(*L.moe.gate_exps, e), L.moe.gate_exps->type,
                                   (uint64_t)hidden, (uint64_t)ff, cur_.data(), gate.data());
                        matvec_raw(expert_ptr(*L.moe.up_exps, e), L.moe.up_exps->type,
                                   (uint64_t)hidden, (uint64_t)ff, cur_.data(), up.data());
                        for (int i = 0; i < ff; ++i)
                            h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
                        matvec_raw(expert_ptr(*L.moe.down_exps, e), L.moe.down_exps->type,
                                   (uint64_t)ff, (uint64_t)hidden, h.data(), down.data());
                    }
                }
            }
            if (!slot_done) {
                matvec_raw(expert_ptr(*L.moe.gate_exps, e), L.moe.gate_exps->type,
                           (uint64_t)hidden, (uint64_t)ff, cur_.data(), gate.data());
                matvec_raw(expert_ptr(*L.moe.up_exps, e), L.moe.up_exps->type,
                           (uint64_t)hidden, (uint64_t)ff, cur_.data(), up.data());
                for (int i = 0; i < ff; ++i) h[(size_t)i] = siluf(gate[(size_t)i]) * up[(size_t)i];
                matvec_raw(expert_ptr(*L.moe.down_exps, e), L.moe.down_exps->type,
                           (uint64_t)ff, (uint64_t)hidden, h.data(), down.data());
            }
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
        } // end retained legacy expert path

        dump("ffn_moe_out", il, out.data(), out.size());
        if (!routed_done) {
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
        }
        dump("ffn_out", il, out.data(), out.size());
        return out;
    }

    const std::vector<float> & forward(int token_id) {
        const auto t0 = std::chrono::steady_clock::now();
        // QSA now supports long context via block indexer sparse selection;
        // SI_QSA_DENSE=1 forces the full dense cell list (debug/reference).
        begin_token_experts();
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
            std::vector<float> block = L.recr
                ? gdn_forward(L, il)
                : qsa_forward(L, qsa_states[(size_t)L.qsa_idx], pos, il);
            hc_combine(res, block, inject);

            hc_mix(res, L.hc_ffn, inject, "ffn", il);
            cur_ = mixed_;
            block = moe_forward(L, il);
            hc_combine(res, block, inject);
        }
        end_token_experts();

        // h_nextn source for MTP: wide HC residual after the final trunk layer,
        // before the output HC head. Indexed by the position just processed.
        trunk_res_hist.push_back(res);

        HcW head;
        head.norm = head_norm;
        head.head_down = head_down;
        head.up = head_up;
        hc_mix(res, head, inject, "head", -1); // result in mixed_
        dump("result_norm", -1, mixed_.data(), mixed_.size());
        logits.resize(output_weight->rows());
        if (runtime_ && chain) {
            if (!chain->matvec(device_tensor(*output_weight), output_weight->type,
                                output_weight->rows(), output_weight->ne0(),
                                mixed_.data(), logits.data()))
                throw std::runtime_error("W1 lm_head matvec failed");
        } else {
            matvec(*output_weight, mixed_.data(), logits.data());
        }
        dump("result_output", -1, logits.data(), logits.size());
        if (qsa_dump_on() && qsa_dump_pos.count(pos)) {
            const std::string lp = qsa_dump_dir + "/logits_p" + std::to_string(pos) + ".f32";
            FILE * lf = std::fopen(lp.c_str(), "wb");
            if (lf) { std::fwrite(logits.data(), sizeof(float), logits.size(), lf); std::fclose(lf); }
        }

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

    // ---------------- MTP speculative decoding (blk.40 + nextn.*) ----------------

    // Complete rollback surface for the authoritative target. Expert slot cache
    // / GPU copy events are intentionally NOT snapshotted: they are a rebuildable
    // residency layer and are numerically transparent (CPU fallback equals slot
    // GEMV), so rolling back token state must not invalidate slot bookkeeping.
    struct TargetSnapshot {
        std::vector<GdnState> gdn;
        std::vector<QsaState> qsa;
        std::vector<float> ple_hist;
        std::vector<int> history;
        std::vector<float> logits;
        int pos = 0;
        std::vector<std::vector<float>> res_hist;
    };

    TargetSnapshot snapshot_target() const {
        TargetSnapshot s;
        s.gdn = gdn_states;
        s.qsa = qsa_states;
        s.ple_hist = ple_hist;
        s.history = history;
        s.logits = logits;
        s.pos = pos;
        s.res_hist = trunk_res_hist;
        return s;
    }

    void restore_target(const TargetSnapshot & s) {
        gdn_states = s.gdn;
        qsa_states = s.qsa;
        ple_hist = s.ple_hist;
        history = s.history;
        logits = s.logits;
        pos = s.pos;
        trunk_res_hist = s.res_hist;
    }

    // One blk.40 MTP step. h_in is the hc_dim-wide hidden fed to nextn.eh_proj:
    // the trunk post-layer residual for the boundary call, or the previous MTP
    // h_next residual for autoregressive draft calls. Returns draft logits.
    const std::vector<float> & mtp_run(int token_id, const std::vector<float> & h_in) {
        const int H = cfg.hidden;
        const int HC = hc_dim;

        std::vector<float> emb((size_t)H);
        dequantize_row(tok_embd->row_ptr((uint64_t)token_id), tok_embd->type,
                      (size_t)H, emb.data());
        std::vector<float> e_norm((size_t)H);
        rmsnorm(emb.data(), mtp.enorm, H, cfg.rms_eps, e_norm.data());

        // nextn.hnorm is one RMS over the full 8192-wide HC residual, then the
        // result is viewed as hc=4 streams of hidden=2048.
        std::vector<float> h_norm((size_t)HC);
        rmsnorm(h_in.data(), mtp.hnorm, HC, cfg.rms_eps, h_norm.data());

        // Per stream: eh_in = concat(e_norm[H], h_norm_c[H]) (2H=4096), then
        // eh_proj [4096,2048] -> one 2048 residual slice. Layout matches the
        // ggml concat+reshape: four contiguous 4096 blocks, block c = [e;h_c].
        std::vector<float> res_hc((size_t)HC);
        std::vector<float> eh((size_t)(2 * H));
        std::vector<float> proj((size_t)H);
        for (int c = 0; c < cfg.hc; ++c) {
            std::memcpy(eh.data(), e_norm.data(), (size_t)H * sizeof(float));
            std::memcpy(eh.data() + H, h_norm.data() + (size_t)c * H,
                        (size_t)H * sizeof(float));
            matvec(*mtp.eh_proj, eh.data(), proj.data());
            std::memcpy(res_hc.data() + (size_t)c * H, proj.data(),
                        (size_t)H * sizeof(float));
        }

        // Full blk.40 block: HC-attn -> QSA (private cache) -> HC-FFN -> MoE.
        // No PLE and no GDN in the MTP graph (mirrors llama.cpp graph_mtp).
        std::vector<float> inject;
        hc_mix(res_hc, mtp.layer.hc_attn, inject, "mtp_attn", 40);
        cur_ = mixed_;
        std::vector<float> block = qsa_forward(mtp.layer, mtp_qsa, mtp_pos, 40);
        hc_combine(res_hc, block, inject);

        hc_mix(res_hc, mtp.layer.hc_ffn, inject, "mtp_ffn", 40);
        cur_ = mixed_;
        block = moe_forward(mtp.layer, 40); // il=40 => CPU experts (not slot-managed)
        hc_combine(res_hc, block, inject);

        mtp_h = res_hc;
        ++mtp_pos;

        // nextn HC head (same structure as the trunk output head), then the
        // shared lm_head output.weight.
        hc_mix(res_hc, mtp.head, inject, "mtp_head", 40); // result in mixed_
        mtp_logits.resize(output_weight->rows());
        matvec(*output_weight, mixed_.data(), mtp_logits.data());
        return mtp_logits;
    }

    // Ensure the private MTP QSA cache holds cells [0,target_len). Truncates the
    // speculative suffix on rollback; replays missing prefix positions using the
    // stored trunk residuals (the graph_mtp "prefill with target h" semantics).
    uint64_t mtp_seed_to(int target_len) {
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idim = cfg.indexer_head_dim;
        const int kp = mtp.layer.qsa.kpool > 0 ? mtp.layer.qsa.kpool : cfg.compress_ratio;
        uint64_t seeded = 0;
        if (mtp_pos > target_len) {
            mtp_qsa.k_cache.resize((size_t)target_len * kv_dim);
            mtp_qsa.v_cache.resize((size_t)target_len * kv_dim);
            mtp_qsa.idx_raw.resize((size_t)target_len * idim);
            mtp_qsa.idx_pools.resize((size_t)(target_len / kp) * idim);
            mtp_pos = target_len;
        }
        while (mtp_pos < target_len) {
            const int i = mtp_pos;
            mtp_run(history[(size_t)i], trunk_res_hist[(size_t)i]);
            ++seeded;
        }
        return seeded;
    }

    std::vector<int> generate_greedy_mtp(const std::vector<int> & prompt_ids,
                                         int max_tokens, int D, MtpStats * st) {
        const auto wall0 = std::chrono::steady_clock::now();
        std::vector<int> out;

        // Fallback: no MTP weights -> plain authoritative greedy loop.
        if (!mtp.ok) {
            for (int id : prompt_ids) forward(id);
            while ((int)out.size() < max_tokens) {
                int nx = argmax_vec(logits);
                if (nx == tok.eos_id()) break;
                out.push_back(nx);
                if ((int)out.size() < max_tokens) forward(nx);
            }
            if (st) {
                st->enabled = 0;
                st->final_pos = pos;
                st->total_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - wall0).count();
            }
            return out;
        }

        D = std::max(1, D);
        uint64_t mtp_fwd = 0, tgt_fwd = 0, seed_fwd = 0;
        double mtp_ms = 0.0, tgt_ms = 0.0;
        uint64_t proposed = 0, accepted = 0;
        int rounds = 0;

        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        for (int id : prompt_ids) {
            const double a = now_ms();
            forward(id);
            tgt_ms += now_ms() - a;
            ++tgt_fwd;
        }

        const int eos = tok.eos_id();
        while ((int)out.size() < max_tokens) {
            ++rounds;
            const int y0 = argmax_vec(logits);

            // Align MTP cache to the prefix excluding the last processed token;
            // the boundary MTP call below re-processes that token with trunk h.
            {
                const double a = now_ms();
                seed_fwd += mtp_seed_to(pos - 1);
                mtp_ms += now_ms() - a;
            }

            // Boundary call: last processed token + its trunk residual -> m0.
            {
                const double a = now_ms();
                mtp_run(history[(size_t)(pos - 1)], trunk_res_hist[(size_t)(pos - 1)]);
                ++mtp_fwd;
                mtp_ms += now_ms() - a;
            }

            // Autoregressive draft chain: feed y0 then each draft, feeding back
            // the previous MTP h_next. Produces d1..dD (predictions for the next
            // D positions after y0).
            std::vector<int> drafts;
            drafts.reserve((size_t)D);
            int feed = y0;
            for (int j = 0; j < D; ++j) {
                const double a = now_ms();
                const std::vector<float> & lg = mtp_run(feed, mtp_h);
                ++mtp_fwd;
                mtp_ms += now_ms() - a;
                const int d = argmax_vec(lg);
                drafts.push_back(d);
                feed = d;
            }

            // Transactional target verification. Over-feed the candidate block
            // (f0=y0, f1=d1, ..., f_{D-1}=d_{D-1}), snapshot before every feed,
            // then restore to the accepted-prefix boundary and commit its last
            // token with one authoritative forward.
            std::vector<TargetSnapshot> snaps;
            snaps.reserve((size_t)D);
            snaps.push_back(snapshot_target());
            std::vector<int> outs;
            outs.reserve((size_t)D);
            int feed_tok = y0;
            for (int j = 1; j <= D; ++j) {
                if (j >= 2) snaps.push_back(snapshot_target()); // S_{j-1} before f_{j-1}
                const double a = now_ms();
                const std::vector<float> & lg = forward(feed_tok);
                ++tgt_fwd;
                tgt_ms += now_ms() - a;
                outs.push_back(argmax_vec(lg));
                if (j < D) feed_tok = drafts[(size_t)(j - 1)];
            }

            int a = 0;
            for (int j = 1; j <= D; ++j) {
                if (outs[(size_t)(j - 1)] == drafts[(size_t)(j - 1)]) ++a;
                else break;
            }
            proposed += (uint64_t)D;
            accepted += (uint64_t)a;

            if (a < D) restore_target(snaps[(size_t)a]);
            // a == D: current target state is already after all D verification feeds.
            const int pending = argmax_vec(logits);
            {
                const double t = now_ms();
                forward(pending);
                ++tgt_fwd;
                tgt_ms += now_ms() - t;
            }

            out.push_back(y0);
            for (int j = 1; j <= a; ++j) out.push_back(drafts[(size_t)(j - 1)]);

            bool hit_eos = false;
            for (int id : out)
                if (id == eos) { hit_eos = true; break; }
            if (hit_eos) {
                std::vector<int> clean;
                for (int id : out) {
                    if (id == eos) break;
                    clean.push_back(id);
                }
                out.swap(clean);
                break;
            }
        }

        if ((int)out.size() > max_tokens) out.resize(max_tokens);
        const double total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - wall0).count();

        if (st) {
            st->enabled = 1;
            st->draft_d = D;
            st->rounds = rounds;
            st->drafts_proposed = proposed;
            st->drafts_accepted = accepted;
            st->acceptance_rate = proposed ? double(accepted) / double(proposed) : 0.0;
            st->mtp_forwards = mtp_fwd;
            st->target_forwards = tgt_fwd;
            st->seed_forwards = seed_fwd;
            st->mtp_ms = mtp_ms;
            st->target_ms = tgt_ms;
            st->total_ms = total_ms;
            st->final_pos = pos;
        }
        return out;
    }

    std::vector<float> cur_;
    std::vector<float> mixed_;
};

Qwen4Engine::Qwen4Engine(const GgufModel & model, const Tokenizer & tok, int n_threads,
                         bool verbose, bool use_gpu, EngineRuntime * runtime)
    : impl_(new Impl(model, tok, n_threads, verbose, use_gpu, runtime)) {
}

Qwen4Engine::~Qwen4Engine() = default;

const Qwen4Config & Qwen4Engine::config() const { return impl_->cfg; }

void Qwen4Engine::reset() { impl_->reset_state(); }

const std::vector<float> & Qwen4Engine::forward(int token_id) { return impl_->forward(token_id); }

std::vector<int> Qwen4Engine::generate_greedy_mtp(const std::vector<int> & prompt_ids,
                                                  int max_tokens, int draft_d,
                                                  MtpStats * stats) {
    return impl_->generate_greedy_mtp(prompt_ids, max_tokens, draft_d, stats);
}

int Qwen4Engine::seq_len() const { return impl_->pos; }

std::string Qwen4Engine::expert_stats_json() const { return impl_->expert_stats_json(); }
std::string Qwen4Engine::qsa_stats_json() const { return impl_->qsa_stats_json(); }
std::string Qwen4Engine::gpu_chain_stats_json() const { return impl_->gpu_chain_stats_json(); }

void Qwen4Engine::set_expert_prediction(const ExpertPredictionMap & prediction) {
    impl_->set_external_prediction(prediction);
}

} // namespace si