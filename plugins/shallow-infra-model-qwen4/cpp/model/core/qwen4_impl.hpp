#pragma once

#include "core/qwen4.hpp"
#include "runtime/engine_runtime.hpp"
#include "gpu/gpu.hpp"
#include "gpu/gpu_gdn.hpp"
#include "gpu/gpu_vec.hpp"
#include "gpu/gpu_qsa_attention.hpp"
#include "gpu/gpu_qsa_indexer.hpp"
#include "gpu/gpu_ple.hpp"
#include "gpu/gpu_moe_ops.hpp"
#include "gpu/gpu_runner.hpp"
#include "model/qsa_indexer.hpp"
#include "expert/expert_slot_manager.hpp"
#include "runtime/qwen4_prefix_cache.hpp"
#include "core/qwen4_math.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace si {

// Residual row shared by prefix-branch snapshots (rows are immutable once
// produced; branches share the prefix rows by shared_ptr instead of copying).
using ResidualRow = std::shared_ptr<std::vector<float>>;

// Resident device slot ids for the Qwen4 GPU chain (>= kUserSlotBase; slots 0
// and 1 are the runner's shared activation input / output staging).  Each slot
// is a grow-only persistent device buffer, so the hot path never allocates or
// frees device memory per layer.
enum Qwen4ChainSlot : int {
    kSlotHcXn = GpuChainRunner::kUserSlotBase,
    kSlotHcLi,
    kSlotHcLo,
    kSlotHcGate,
    kSlotHcInj,
    kSlotHcMixed,
    kSlotHcRes,
    kSlotHcBlock,
    kSlotHcCInj,
    kSlotPleEmb,
    kSlotPleRes,
    kSlotPleKey,
    kSlotPleValue,
    kSlotPleQnorm,
    kSlotPleGated,
    kSlotPleXnorm,
    kSlotPleConvOut,
    kSlotPleGateVals,
    kSlotMoeLogits,
    kSlotMoeProbs,
    kSlotMoeIds,
    kSlotMoeWeights,
    kSlotMoeGate,
    kSlotMoeUp,
    kSlotMoeFfH,
    kSlotMoeDown,
    kSlotMoeSharedGate,
    // W7-01 Stage-3 P2: lm_head output staging when the head HC mix stays
    // device-resident (single TOKEN-boundary D2H for logits + final res).
    kSlotHeadLogits,
    kSlotMoeSharedOvOut,
};

class MtpGpuAdapter;  // qwen4_mtp_gpu.hpp (GPU migration of the MTP draft block)
struct MtpVerifyScratch;  // qwen4_mtp_verify.cpp (persistent M-token verify batch)
struct Qwen4GraphState;    // runtime/qwen4_graph.cpp (unified device graph layer)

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
        // Set from the ModelSpec/GGUF compress ratio during parse_config().
        int kpool = 0;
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

    // blk.<n_layer> MTP block + nextn.* projection/head weights (blk.40 on the
    // 40-trunk-layer Qwen4 model; the index is cfg.n_layer, never hard-coded).
    // The MTP block is a single non-recurrent QSA layer (recurrent_layers[40]
    // =false for this model, kpool=4) with its own private KV/indexer state; it
    // is never part of the trunk loop.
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
        std::vector<float> k_cache; // [tokens][kv_dim] (reference CPU path only)
        std::vector<float> v_cache;
        // Logical KV prefix length for the device-resident W2 path, which
        // keeps KV in the paged device pool and never maintains the host
        // mirror vectors above. -1 means the W2 path has not been used yet.
        int64_t w2_kv_pos = -1;
        // Block indexer caches: raw projected keys [n_cells][idx_dim] and the
        // normed+RoPEd pooled keys [n_pools][idx_dim].
        std::vector<float> idx_raw;
        std::vector<float> idx_pools;
        uint64_t idx_queries = 0;
        uint64_t idx_selected_cells_total = 0;
        uint64_t idx_pools_total = 0;
        uint64_t idx_pools_available_total = 0;
        uint64_t idx_dense_fast_queries = 0;
        uint64_t idx_sparse_select_queries = 0;
    };

    const GgufModel & model;

    const Tokenizer & tok;

    Qwen4Config cfg;

    std::vector<LayerW> layers;

    std::vector<GdnState> gdn_states;

    std::vector<QsaState> qsa_states;

    // ---- MTP (blk.<n_layer>) draft state ----
    MtpW mtp;

    QsaState mtp_qsa;                 // private QSA KV + indexer cache for the MTP block

    int mtp_pos = 0;                  // number of MTP KV cells / next position

    std::vector<float> mtp_h;         // last MTP h_next residual (hc_dim)

    std::vector<float> mtp_logits;    // latest draft logits (vocab)

    // Optional GPU adapter for the blk.<n_layer> private QSA/MoE draft compute.
    // Owned via raw pointer so this header stays light; deleted in ~Impl.
    MtpGpuAdapter * mtp_gpu = nullptr;
    // Set permanently after an auto-mode init/step failure so later MTP calls
    // stay on the CPU reference instead of retrying a broken adapter.
    bool mtp_gpu_disabled = false;

    // Persistent scratch/state for the small-M target verify batch
    // (D+1 tokens through the batched GDN/QSA/MoE/HC/PLE path).
    MtpVerifyScratch * mtp_verify_scratch = nullptr;
    Qwen4GraphState * graph_state = nullptr;
    // Set permanently when a scratch allocation/init failure disables the
    // batch verify path (falls back to the legacy single-token verify loop).
    bool mtp_verify_disabled = false;
    // Deferred Mode A pool updates from the previous verify round: probs are
    // downloaded into scratch at round end, then applied one layer at a time
    // while the next verify enqueues GPU work (hides host pool bookkeeping).
    int pending_mode_a_k = 0;
    int pending_mode_a_layer = 0;

    // Trunk post-layer residual (pre output-HC-head) for every processed token,
    // used to seed the MTP cache and as the boundary h input. Index == position.
    std::vector<ResidualRow> trunk_res_hist;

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

    // Assigned in parse_config() from hc.count * hidden.
    int hc_dim = 0;

int gdn_conv_channels () const ;

int ple_hist_len () const ;

int prefill_batch_run (const std::vector<int> & prompt_ids, int n_prompt) ;
int prefill_plan_grid (int start_pos, int n_prompt, int chunk_cap,
                       int * warm_out, int * end_batch_out) ;
bool ensure_prefill_prob_state () ;

    bool dump_enabled = false;

    std::string dump_dir;

    // QSA selection cross-check instrumentation (off unless SI_QSA_DUMP_DIR
    // and SI_QSA_DUMP_POS are set). Writes raw f32/i32 binaries at chosen
    // trunk positions so an external llama.cpp oracle can compare the exact
    // indexer query/pool/score/top-k/cell selection.
    std::string qsa_dump_dir;

    std::set<int> qsa_dump_pos;

    int qsa_topk_override = 0; // SI_QSA_TOPK_CELLS; 0 = GGUF indexer.top_k

bool qsa_dump_on () const ;

    bool use_gpu = false;

    GpuHandle * gpu = nullptr;

    bool owns_gpu = true;

    EngineRuntime * runtime_ = nullptr;

    // Lazily resolved ModelSpec when no runtime was injected (CPU/legacy).
    std::unique_ptr<ModelSpec> loaded_spec_;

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
        int raw_rows = 0;  // >0: raw_cache ring capacity in token rows
        void * scores = nullptr;
        void * sel_pools = nullptr;
        void * pools_count = nullptr;
        void * cells = nullptr;
        void * cells_count = nullptr;
        void * stats = nullptr;
        void * err = nullptr;
        void * part_scratch = nullptr;
        size_t part_scratch_bytes = 0;
        bool ready = false;
    };

    std::vector<GdnDeviceState> gdn_dev;

    std::vector<QsaDeviceState> qsa_dev;

    void * moe_x_dev = nullptr;

    void * moe_out_dev = nullptr;
    uint64_t moe_mode_a_seq = 0;
    double prefill_total_ms = 0.0;
    uint64_t prefill_batch_tokens = 0;
    uint64_t prefill_batch_chunks = 0;
    // Internal: when set, prefill_batch_run appends per-token final trunk
    // residuals to trunk_res_hist so MTP draft seeding can consume a batched
    // prefill result instead of a token-by-token forward loop.
    bool prefill_capture_residuals = false;
    // When >0, chunked prefill seeds the MTP cache directly from the device
    // residual buffer for prompt positions [0, limit) and clears the limit if
    // the device path cannot continue.
    int prefill_mtp_seed_limit = 0;

    // Chunk-staged prefill Mode A pool alignment.  During prompt prefill the
    // canonical per-token path and the batched chunk path advance the expert
    // pool at identical aligned chunk boundaries with the same per-chunk
    // router-prob aggregate, giving one deterministic READY slot-map
    // trajectory for both paths.
    int prefill_n_prompt = 0;
    int prefill_chunk = 0;
    int prefill_warm = 0;
    std::vector<float *> prefill_prob_state;  // [n_layer] device states [n_exp]

    // ---- Cross-request prefix cache (multi-branch prefix tree) ----
    struct PrefixBranch {
        int id = 0;
        std::vector<int> tokens;          // processed token history
        std::vector<ResidualRow> residuals;
        std::map<int, std::shared_ptr<PrefixCheckpoint>> checkpoints;
        uint64_t last_used = 0;
    };
    std::map<int, std::shared_ptr<PrefixCheckpoint>> prefix_checkpoints;
    std::map<int, std::shared_ptr<PrefixBranch>> prefix_branches;
    std::map<uint64_t, std::shared_ptr<PrefixCheckpoint>> prefix_registry;
    size_t prefix_cache_bytes = 0;
    uint64_t prefix_next_checkpoint_id = 1;
    uint64_t prefix_next_branch_table_id = 1;
    int prefix_next_branch_id = 1;
    uint64_t prefix_use_clock = 1;
    PrefixRestoreSeed prefix_seed;
    bool prefix_seed_pending = false;
    int prefix_last_reuse_tokens = 0;
    int prefix_last_prefill_done = 0;

    bool prefix_cache_enabled() const;
    void prefix_cache_clear();          // clear active + branches + registry
    void prefix_cache_clear_active();   // clear active fields only
    bool prefix_prepare_request(const std::vector<int> & prompt_ids, bool for_mtp);
    bool prefix_capture_checkpoint(int position, const float * prev2,
                                   const float * prev1, const uint8_t * has2,
                                   const uint8_t * has1, int n_layer, int n_exp);
    void prefix_maybe_capture(int position, bool full_chunk, const float * prev2,
                              const float * prev1, const uint8_t * has2,
                              const uint8_t * has1, int n_layer, int n_exp);
    bool prefix_restore_checkpoint(const PrefixCheckpoint & ck, bool branch_switch);
    bool prefix_archive_active_branch();
    void prefix_prune_branches();
    void prefix_collect_garbage();
    void prefix_gc_budget();
    void prefix_destroy_checkpoint(const std::shared_ptr<PrefixCheckpoint> & ck);
    void prefix_reset_for_fresh_request();
    bool prefill_staged_active() const {
        return prefill_n_prompt > 0 && !prefill_prob_state.empty();
    }

    bool w4_sources_configured = false;

    mutable uint64_t gpu_calls = 0;

    mutable uint64_t cpu_calls = 0;

    // Optional stage breakdown (SI_PERF_BREAKDOWN=1): wall ms per chain stage,
    // printed once at engine teardown.  Each stage ends at a host boundary, so
    // the sums reflect serialized device time per forward.
    bool perf_on = false;

    double perf_hc_mix_ms = 0, perf_hc_combine_ms = 0, perf_qsa_ms = 0, perf_gdn_ms = 0;

    double perf_moe_route_ms = 0, perf_moe_routed_ms = 0, perf_moe_shared_ms = 0;
    void * route_dl_pin_raw = nullptr;
    size_t route_dl_pin_raw_bytes = 0;
    void * route_dl_pin_range = nullptr;
    bool route_dl_pin_owned = false;
    void * boundary_pin_raw = nullptr;
    size_t boundary_pin_raw_bytes = 0;
    void * boundary_pin_range = nullptr;
    bool boundary_pin_owned = false;

    double perf_ple_ms = 0, perf_head_ms = 0;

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

    // 0 = not configured on the retained legacy path; the production runtime
    // path reports the EngineRuntime ExpertCache geometry instead.
    int slots_per_layer_cfg = 0;

    // Recency fallback predictor (only used when no sidecar/RPC prediction).
    //
    // It is deliberately a *forecast driver*, not a cache policy: the
    // ExpertSlotManager still owns admission/eviction.  For token t it returns
    // a candidate set for t+1 = the current experts (persistence) followed by
    // the most-recently-used experts not in current, up to prefetch_k.  A real
    // one-token-ahead CPU sidecar replaces this via set_expert_prediction().
    struct RecencyPredictor {
        int pred_k = 16; // forecast candidate count (may exceed topk=8)
        int max_experts = 256; // model expert count cap for the MRU deque
        std::map<int, std::deque<uint16_t>> recent;
        explicit RecencyPredictor(int k, int experts = 256)
            : pred_k(k), max_experts(experts) {}
        void observe(int layer, const std::vector<uint16_t> & cur) {
            auto & dq = recent[layer];
            std::deque<uint16_t> nd;
            auto add = [&](uint16_t e) {
                if (std::find(nd.begin(), nd.end(), e) == nd.end()) nd.push_back(e);
            };
            for (uint16_t e : cur) add(e);
            for (uint16_t e : dq) add(e);
            while (nd.size() > (size_t)max_experts) nd.pop_back();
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
ExpertPredictionMap parse_prediction_file (const std::string & path) ;

// Resolve the explicit ModelConfig (ModelSpec JSON): the injected runtime
// spec when available, otherwise the spec resolved next to the GGUF shards
// / configs directory.  Returns nullptr when no spec can be loaded.
const ModelSpec * model_spec () ;

void dump_i32 (const std::string & name, int il, const int * data, size_t n) ;

void dump (const std::string & name, int il, const float * data, size_t n) ;

Impl (const GgufModel & m, const Tokenizer & t, int n_threads, bool vb, bool gpu_requested,
         EngineRuntime * rt = nullptr) ;

~Impl () ;

void init_gpu () ;

// ---- Dynamic expert slot cache wiring (policy = ExpertSlotManager) ----
void init_expert_cache () ;

void configure_w4_chain () ;

void * device_tensor (const Tensor & t) ;

// Dev pointer for a raw host weight pointer (e.g. F32 norm fields parsed from
// a Tensor).  Uses the static-weight upload when present, otherwise the chain
// constant cache.
void * device_host_ptr (const void * host, size_t bytes) ;

void ensure_moe_scratch () ;

const Tensor * expert_tensor (int il, int j) const ;

size_t expert_slice_bytes (const Tensor & t) const ;

const uint8_t * expert_slice_host (const Tensor & t, int e) const ;

void ensure_slot_device (int il, int si) ;

// Execute the copy ops emitted by plan_layer; map policy events to HIP.
void execute_expert_ops (int il, const std::vector<ExpertCopyOp> & ops) ;

void wait_demand_events (const std::vector<uint64_t> & policy_events) ;

// Poll copy-stream prefetch events and promote Loading -> Ready.
void poll_prefetch_events () ;

void begin_token_experts () ;

void end_token_experts () ;

// Resolve the per-layer one-token-ahead prediction for this plan call.
const std::vector<uint16_t> * resolve_next_prediction (
            int il, const std::vector<uint16_t> & current,
            std::vector<uint16_t> & storage) ;

// GPU GEMV for one resident expert slot; returns false on any failure.
bool expert_slot_gemv (int il, int si, int j, const Tensor & t, int rows, int cols,
                          const float * x, float * y) ;

std::string expert_stats_json () const ;

std::string qsa_stats_json () const ;

bool device_activation_enabled () const ;
std::string gpu_chain_stats_json () const ;

void set_external_prediction (const ExpertPredictionMap & prediction) ;

static const Tensor & need (const GgufModel & m, const std::string & name) ;

void parse_config () ;

void bind_weights () ;

// Bind the single MTP block (blk.<n_layer>, blk.40 on this model) and its
// nextn.* projection/head.
    // Structural mirror of the trunk non-recurrent (QSA) layer binding.
void bind_mtp () ;

void reset_state () ;

void matvec_raw (const uint8_t * base, GgufType type, uint64_t cols, uint64_t rows,
                    const float * x, float * y) const ;

void matvec (const Tensor & t, const float * x, float * y) const ;

const uint8_t * expert_ptr (const Tensor & t, int e) const ;

// W7-01 Stage-3 P2: launch the device HC-mix kernels and return the resident
// mixed buffer.  When res_device is true the wide residual is read from
// kSlotHcRes (device-resident chain) instead of uploading host `res`.  No host
// download is performed; callers choose the boundary.
const float * hc_mix_launch (const std::vector<float> & res, const HcW & w,
                             bool res_device) ;

// keep_inject_device=true leaves the inject vector in kSlotHcInj (no D2H);
// the device-resident combine consumes it directly.
void hc_mix_w3 (const std::vector<float> & res, const HcW & w,
                   std::vector<float> & inject,
                   bool res_device = false, bool keep_inject_device = false) ;

// Hyper-connection mix. If down_inject is provided, its last hc rows yield inject[hc];
    // otherwise down is the plain [hc*hidden, hc_lr] matrix and inject is left at zero.
void hc_mix (const std::vector<float> & res, const HcW & w, std::vector<float> & inject,
                const char * tag, int il,
                bool res_device = false, bool keep_inject_device = false) ;

void hc_combine_w3 (std::vector<float> & res, const std::vector<float> & block,
                       const std::vector<float> & inject) ;

// W7-01 Stage-3 P2: enqueue the HC combine with res/inject taken from their
// resident device slots and NO host sync.  Exactly one of block_host /
// block_dev is set: block_host is uploaded async (attention block from GDN/QSA),
// block_dev is an already-resident MoE output.  The next hc_mix/head boundary
// drains the copy stream before any host block buffer is reused.
void hc_combine_device (const std::vector<float> * block_host,
                        const float * block_dev) ;

// Async upload the wide residual into kSlotHcRes (one-time init / PLE refresh).
void hc_res_upload (const std::vector<float> & res) ;

void hc_combine (std::vector<float> & res, const std::vector<float> & block,
                    const std::vector<float> & inject) ;

void compute_ple_emb (int token_id, std::vector<float> & emb) ;

void apply_ple_w3 (std::vector<float> & res, const std::vector<float> & emb, bool res_device = false) ;

void apply_ple (std::vector<float> & res, const std::vector<float> & emb) ;

void ensure_gdn_device_temps (const GdnDims & d, GdnDeviceState & gd) ;

std::vector<float> gdn_forward_w3 (const LayerW & L, int il,
                                         const float * x_override = nullptr,
                                         float ** out_dev = nullptr) ;

void sync_gdn_device_from_host (int il) ;

std::vector<float> gdn_forward (const LayerW & L, int il,
                                      const float * x_override = nullptr,
                                      float ** out_dev = nullptr) ;

struct QsaTokenBoundary {
    std::vector<int64_t> stats;
    std::vector<int32_t> err;
    std::vector<unsigned char> requested;
};

void ensure_qsa_device_temps (const QsaAttentionDims & ad, int cap_cells, int cap_pools,
                                  int idx_dim, int idx_heads, QsaDeviceState & qd,
                                  int raw_rows = 0, const char * pool_name = nullptr) ;
void qsa_token_boundary_request (std::vector<GpuDownload> & reqs, QsaTokenBoundary & b) ;
void qsa_token_boundary_finish (int position, const QsaTokenBoundary & b) ;

std::vector<float> qsa_forward_w2 (const LayerW & L, QsaState & st, int position, int il,
                                         const float * x_override = nullptr,
                                         float ** out_dev = nullptr) ;

std::vector<float> qsa_forward (const LayerW & L, QsaState & st, int position, int il,
                                      const float * x_override = nullptr,
                                      float ** out_dev = nullptr) ;

    struct W3Route {
        std::vector<int> experts;
        std::vector<float> weights;
        std::vector<float> probs;
    };

W3Route moe_route_w3 (const LayerW & L, const float * x_dev, bool need_weights = true) ;

std::vector<float> run_w3_shared_expert (const LayerW & L,
                                            float * routed_out_dev,
                                            const float * x_dev,
                                            bool keep_device = false,
                                            float ** out_dev = nullptr) ;

// Returns the device-resident grouped-MoE output (the shared expert consumes
// it on the compute stream; the single host boundary happens afterwards).
float * run_w4_routed_experts (
            const LayerW & L, int il, const std::vector<int> & experts,
            const std::vector<float> & probs, const float * x_dev) ;

std::vector<float> moe_forward (const LayerW & L, int il,
                                      const float * x_override = nullptr,
                                      float ** out_dev = nullptr,
                                      bool defer_end_step = false) ;
std::vector<float> moe_forward_mode_a (const LayerW & L, int il,
                                      const float * x_dev, float ** out_dev,
                                      bool defer_end_step) ;

const std::vector<float> & forward (int token_id) ;

    // Complete rollback surface for the authoritative target. Expert slot cache
    // / GPU copy events are intentionally NOT snapshotted: they are a rebuildable
    // residency layer and are numerically transparent (CPU fallback equals slot
    // GEMV), so rolling back token state must not invalidate slot bookkeeping.
    //
    // On the device-activation GPU path the authoritative GDN/PLE/QSA KV state
    // lives in the device SessionManager + PageManager and is rolled back by
    // the W4 tentative COW transaction; only host metadata mutated by forward()
    // is copied here. The CPU/reference path (or dev_act-disabled debug paths)
    // keeps the full host-state copy.
    struct TargetSnapshot {
        bool device_path = false;
        // Full host copies (only populated when device_path == false).
        std::vector<GdnState> gdn;
        std::vector<QsaState> qsa;
        std::vector<float> ple_hist;
        // Host metadata mutated by forward() (always populated).
        struct QsaMeta {
            uint64_t idx_queries = 0;
            uint64_t idx_selected_cells_total = 0;
            uint64_t idx_pools_total = 0;
            uint64_t idx_pools_available_total = 0;
            uint64_t idx_dense_fast_queries = 0;
            uint64_t idx_sparse_select_queries = 0;
            int64_t w2_kv_pos = -1;
        };
        std::vector<QsaMeta> qsa_meta;
        size_t history_len = 0;
        size_t res_hist_len = 0;
        std::vector<float> logits;
        int pos = 0;
    };

TargetSnapshot snapshot_target () const ;

void restore_target (const TargetSnapshot & s) ;

    // Transaction around a target forward that may be rolled back (single-token
    // verify today; the batch verify path will open one transaction for a whole
    // candidate block). Owns the host metadata snapshot and the optional W4
    // SessionManager tentative transaction (device buffers + paged KV COW).
    struct TargetTxn {
        TargetSnapshot snap;
        SessionManager * sessions = nullptr;
        int sid = -1;
        bool tx_open = false;
    };

TargetTxn begin_target_txn () ;

void commit_target_txn (TargetTxn & t) ;

void rollback_target_txn (TargetTxn & t) ;

// One MTP draft step, dispatched to the GPU adapter (when enabled/available)
// or the CPU reference. h_in is the hc_dim-wide hidden fed to nextn.eh_proj:
// the trunk post-layer residual for the boundary call, or the previous MTP
// h_next residual for autoregressive draft calls. Returns draft logits.
const std::vector<float> & mtp_run (int token_id, const std::vector<float> & h_in) ;

// CPU reference implementation (private host QSA cache + CPU experts).
const std::vector<float> & mtp_run_cpu (int token_id, const std::vector<float> & h_in) ;

// Fast draft-chain entry points (GPU device-resident path when available).
void mtp_seed_step (int token_id, const std::vector<float> & h_in) ;

void mtp_advance (int token_id, const std::vector<float> & h_in) ;

int mtp_argmax (int token_id, const std::vector<float> & h_in) ;

bool mtp_fast_step (int token_id, const std::vector<float> & h_in, int kind,
                    int * out_id) ;

int mtp_fast_seed_batch (int max_n) ;

bool mtp_ensure_gpu_adapter () ;

bool mtp_prepare_seed_gpu () ;

int mtp_prefill_seed_chunk (const float * h_res_dev, int chunk_start,
                            int count) ;

void mtp_prefill_seed_warm (int warm) ;

void mtp_prefill_seed_after_chunk (const float * b_res, int position, int m) ;

void mtp_preinit_gpu () ;

// Ensure the private MTP QSA cache holds cells [0,target_len). Truncates the
    // speculative suffix on rollback; replays missing prefix positions using the
    // stored trunk residuals (the graph_mtp "prefill with target h" semantics).
uint64_t mtp_seed_to (int target_len) ;

std::vector<int> generate_greedy_mtp (const std::vector<int> & prompt_ids,
                                         int max_tokens, int D, MtpStats * st) ;

    // Batch target verification primitive (M = D+1 candidate tokens):
    // runs one batched forward through the shared GDN/QSA/MoE/HC/PLE kernels,
    // updating session device state / paged KV under the caller's TargetTxn,
    // and returns per-row greedy argmax ids. When out_last_logits is non-null
    // the last row's logits are downloaded; when out_residuals is non-null the
    // per-row trunk post-layer HC residuals are downloaded.
    bool mtp_verify_batch_supported() const ;

    void mtp_verify_run(const std::vector<int> & tokens, int pos0,
                        std::vector<int> & out_ids,
                        std::vector<float> * out_last_logits,
                        std::vector<std::vector<float>> * out_residuals,
                        bool update_mode_a_pool = false,
                        const std::vector<int> * expected_drafts = nullptr) ;

    // Row-batch / 2D tensor entry reserved for tree MTP verification.  The
    // existing 1D chain is a special case (rows=m, cols=1, parent=i-1).
    void mtp_verify_run_batch(const struct MtpVerifyBatchDesc & batch, int pos0,
                              std::vector<int> & out_ids,
                              std::vector<float> * out_last_logits,
                              std::vector<std::vector<float>> * out_residuals,
                              bool update_mode_a_pool = false,
                              const std::vector<int> * expected_drafts = nullptr) ;

    void mtp_verify_mode_a_commit(int m) ;
    void mtp_verify_mode_a_prepare(int m) ;
    void mtp_verify_mode_a_apply_layer(int il) ;
    void mtp_verify_mode_a_flush_pending() ;

    void mtp_verify_fetch_outputs(int m, std::vector<float> & last_logits,
                                  std::vector<std::vector<float>> & residuals,
                                  bool fetch_logits = true) ;

    void mtp_verify_restore_prefix(const std::vector<int> & tokens, int k, int pos0) ;

    void mtp_verify_alloc_scratch(MtpVerifyScratch & s, int cap_m) ;

    void mtp_verify_release() ;

    std::vector<float> cur_;

    std::vector<float> mixed_;

}; // struct Qwen4Engine::Impl

} // namespace si
