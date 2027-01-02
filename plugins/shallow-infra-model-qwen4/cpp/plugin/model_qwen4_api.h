// Shallow Infra — Qwen4 model plugin pure C ABI.
//
// This plugin owns only the Qwen4 model implementation (GGUF weights,
// Tokenizer, layer/state/quant descriptor, forward/generate).  It NEVER owns
// EngineRuntime, VramManager, MemoryInstance, logical pages, or memory policy;
// the single engine plugin creates/owns the runtime and passes its opaque
// pointer at create time.  All functions are C-linkage and exception-isolated.
#ifndef SI_MODEL_QWEN4_API_H
#define SI_MODEL_QWEN4_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SI_MODEL_QWEN4_API __attribute__((visibility("default")))
#else
#define SI_MODEL_QWEN4_API
#endif

#define SI_MODEL_QWEN4_ABI_VERSION 1u

typedef void * si_model_qwen4_handle_t;

SI_MODEL_QWEN4_API uint32_t si_model_qwen4_abi_version(void);
// Static model descriptor JSON (name/architecture/layer kinds/state layout).
SI_MODEL_QWEN4_API const char * si_model_qwen4_descriptor_json(void);

// engine_runtime is owned by the engine plugin (opaque si::EngineRuntime*);
// null is valid only for CPU mode.  Model plugin does not destroy it.
SI_MODEL_QWEN4_API int si_model_qwen4_create(
    void * engine_runtime, const char * model_dir, int threads, int use_gpu,
    si_model_qwen4_handle_t * out_handle, char * err, size_t err_cap);
SI_MODEL_QWEN4_API void si_model_qwen4_destroy(si_model_qwen4_handle_t h);

SI_MODEL_QWEN4_API int si_model_qwen4_reset(
    si_model_qwen4_handle_t h, char * err, size_t err_cap);
SI_MODEL_QWEN4_API int si_model_qwen4_seq_len(si_model_qwen4_handle_t h);
SI_MODEL_QWEN4_API int si_model_qwen4_eos_id(si_model_qwen4_handle_t h);
SI_MODEL_QWEN4_API double si_model_qwen4_load_ms(si_model_qwen4_handle_t h);

// Single-token stateful forward; writes greedy argmax next token + seq len.
SI_MODEL_QWEN4_API int si_model_qwen4_forward(
    si_model_qwen4_handle_t h, int token_id, int * out_next_token,
    int * out_seq_len, char * err, size_t err_cap);

// Encode UTF-8 text into token ids; writes required count into out_n.
SI_MODEL_QWEN4_API int si_model_qwen4_encode(
    si_model_qwen4_handle_t h, const char * text, int * out_ids, int cap,
    int * out_n, char * err, size_t err_cap);

// Token text into out (NUL terminated); returns copied byte count or <0.
SI_MODEL_QWEN4_API int si_model_qwen4_token_text(
    si_model_qwen4_handle_t h, int token_id, char * out, size_t cap);

// Self-contained greedy generation (resets state, prefills prompt, emits up
// to max_tokens ids).  Writes count into out_n, elapsed ms, seq_len.
SI_MODEL_QWEN4_API int si_model_qwen4_generate(
    si_model_qwen4_handle_t h, const int * prompt_ids, int n_prompt,
    int max_tokens, int * out_ids, int out_cap, int * out_n,
    double * elapsed_ms, int * out_seq_len, char * err, size_t err_cap);

// MTP speculative-decoding statistics returned by generate_mtp.
typedef struct si_model_qwen4_mtp_stats_s {
  int enabled;
  int draft_d;
  int rounds;
  int drafts_proposed;
  int drafts_accepted;
  int mtp_forwards;
  int target_forwards;
  int seed_forwards;
  int gpu_enabled;
  double acceptance_rate;
  double mtp_ms;
  double target_ms;
} si_model_qwen4_mtp_stats_t;

// Self-contained greedy speculative generation using the MTP draft head
// (draft_d >= 1).  Resets state, prefills the prompt, emits up to max_tokens
// target-authoritative greedy ids, and fills optional MTP stats.
SI_MODEL_QWEN4_API int si_model_qwen4_generate_mtp(
    si_model_qwen4_handle_t h, const int * prompt_ids, int n_prompt,
    int max_tokens, int draft_d, int * out_ids, int out_cap, int * out_n,
    double * elapsed_ms, int * out_seq_len,
    si_model_qwen4_mtp_stats_t * out_stats, char * err, size_t err_cap);

// JSON object containing expert/qsa/gpu_chain/mtp_gpu stats.  Returns copied
// byte count (excluding NUL) or <0 with err.
SI_MODEL_QWEN4_API int si_model_qwen4_stats_json(
    si_model_qwen4_handle_t h, char * out, size_t cap);

// ---- Process-wide MTP tuning config -------------------------------------
//
// get/set operate on the model plugin instance loaded by the engine (one per
// process) and can be called without a model handle, before or after create.
// Changes take effect at the next verify/seed step; seed weight format changes
// rebuild the cached seed weights automatically.  Fields default to the exact
// path except mtp_seed_bf16 (BF16 seed weight cache, enabled by default).
#define SI_MODEL_QWEN4_CONFIG_VERSION 1u

typedef struct si_model_qwen4_config_s {
  uint32_t struct_size;         // in/out: sizeof(si_model_qwen4_config_t); 0 = current
  uint32_t version;             // in/out: SI_MODEL_QWEN4_CONFIG_VERSION; 0 = current
  int32_t mtp_verify_share_experts;  // 0=exact (default), 1=approx broadcast row-0 MoE route
  int32_t mtp_verify_cell_reuse;     // 0=exact (default), 1=approx reuse QSA indexer cells
  int32_t mtp_seed_f16;              // 0=BF16 seed cache (default), 1=FP16 seed cache
  int32_t mtp_seed_bf16;             // 1=BF16 seed weight cache (default), 0=disabled
  int32_t mtp_seed_threads;          // 1..64 host seed-pack threads; 0 = default 8
  int32_t reserved[4];               // must be 0 (reserved for forward compatibility)
} si_model_qwen4_config_t;

// Fill *out with factory defaults (legacy env vars applied at plugin load).
SI_MODEL_QWEN4_API int si_model_qwen4_config_defaults(si_model_qwen4_config_t * out);
// Read the current effective config.
SI_MODEL_QWEN4_API int si_model_qwen4_config_get(si_model_qwen4_config_t * out);
// Validate/apply config; returns 0 on success or <0 with err.  The struct is
// validated (flags 0/1, threads 0..64); reserved fields are ignored.
SI_MODEL_QWEN4_API int si_model_qwen4_config_set(
    const si_model_qwen4_config_t * cfg, char * err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif  // SI_MODEL_QWEN4_API_H
