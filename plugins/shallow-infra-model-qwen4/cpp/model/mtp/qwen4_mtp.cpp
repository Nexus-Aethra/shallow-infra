#include "core/qwen4_impl.hpp"
#include "mtp/qwen4_mtp_gpu.hpp"
#include "runtime/timeline_trace_c.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace si {

// SI_MTP_GPU selection (W8-01/W8-05: GPU draft is an explicit opt-in and is
// OFF by default; the default CPU path is the correctness reference):
//   unset / "0" / "cpu" : CPU reference only (baseline behavior)
//   "auto"              : use the GPU adapter under --gpu, fall back to CPU on
//                         init/step failure (one-shot replay of the recorded
//                         inputs); recommended for embedded/multi-session use
//   "1" / "gpu"         : strict GPU (throw on init/step failure, no fallback)
//   "ab"                : DIAGNOSTIC A/B mode only.  The CPU step runs first and
//                         its logits are authoritative; the GPU step is a shadow
//                         evaluation compared for cosine/argmax.  The GPU shadow
//                         is invoked OUTSIDE the try/catch (see mtp_run), so a
//                         GPU failure in "ab" propagates and aborts the run on
//                         purpose instead of silently changing the comparison.
//                         gpu_forwards in "ab" counts shadow evaluations, not
//                         committed forwards; use gpu_shadow_forwards /
//                         gpu_committed_forwards to disambiguate.
static std::string mtp_gpu_mode() {
    const char * s = std::getenv("SI_MTP_GPU");
    std::string m = s ? s : "cpu";
    for (char & c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return m;
}
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    Qwen4Engine::Impl::TargetSnapshot Qwen4Engine::Impl::snapshot_target() const {
        TargetSnapshot s;
        s.device_path = device_activation_enabled() && runtime_ && chain &&
                        runtime_->sessions() && runtime_->sessionId() >= 0;
        if (s.device_path) {
            s.qsa_meta.resize(qsa_states.size());
            for (size_t i = 0; i < qsa_states.size(); ++i) {
                const QsaState & q = qsa_states[i];
                TargetSnapshot::QsaMeta & m = s.qsa_meta[i];
                m.idx_queries = q.idx_queries;
                m.idx_selected_cells_total = q.idx_selected_cells_total;
                m.idx_pools_total = q.idx_pools_total;
                m.idx_pools_available_total = q.idx_pools_available_total;
                m.idx_dense_fast_queries = q.idx_dense_fast_queries;
                m.idx_sparse_select_queries = q.idx_sparse_select_queries;
                m.w2_kv_pos = q.w2_kv_pos;
            }
        } else {
            s.gdn = gdn_states;
            s.qsa = qsa_states;
            s.ple_hist = ple_hist;
        }
        s.history_len = history.size();
        s.res_hist_len = trunk_res_hist.size();
        s.logits = logits;
        s.pos = pos;
        return s;
    }

    void Qwen4Engine::Impl::restore_target(const TargetSnapshot & s) {
        if (s.device_path) {
            for (size_t i = 0; i < qsa_states.size() && i < s.qsa_meta.size(); ++i) {
                QsaState & q = qsa_states[i];
                const TargetSnapshot::QsaMeta & m = s.qsa_meta[i];
                q.idx_queries = m.idx_queries;
                q.idx_selected_cells_total = m.idx_selected_cells_total;
                q.idx_pools_total = m.idx_pools_total;
                q.idx_pools_available_total = m.idx_pools_available_total;
                q.idx_dense_fast_queries = m.idx_dense_fast_queries;
                q.idx_sparse_select_queries = m.idx_sparse_select_queries;
                q.w2_kv_pos = m.w2_kv_pos;
            }
        } else {
            gdn_states = s.gdn;
            qsa_states = s.qsa;
            ple_hist = s.ple_hist;
        }
        history.resize(s.history_len);
        trunk_res_hist.resize(s.res_hist_len);
        logits = s.logits;
        pos = s.pos;
    }

    Qwen4Engine::Impl::TargetTxn Qwen4Engine::Impl::begin_target_txn() {
        TargetTxn t;
        t.snap = snapshot_target();
        t.sessions = runtime_ ? runtime_->sessions() : nullptr;
        t.sid = runtime_ ? runtime_->sessionId() : -1;
        t.tx_open = t.sessions && t.sid >= 0 && t.sessions->beginTentative(t.sid);
        return t;
    }

    void Qwen4Engine::Impl::commit_target_txn(TargetTxn & t) {
        if (t.tx_open && t.sessions) t.sessions->commitTentative(t.sid);
        t.tx_open = false;
    }

    void Qwen4Engine::Impl::rollback_target_txn(TargetTxn & t) {
        if (t.tx_open && t.sessions) t.sessions->rollbackTentative(t.sid);
        t.tx_open = false;
        restore_target(t.snap);
    }

    // CPU reference MTP step (private host QSA cache + CPU experts).  The MTP
    // block index is cfg.n_layer (blk.<n_layer>), never hard-coded.  h_in is the
    // hc_dim-wide hidden fed to nextn.eh_proj: the trunk post-layer residual for
    // the boundary call, or the previous MTP h_next residual for draft calls.
    const std::vector<float> & Qwen4Engine::Impl::mtp_run_cpu(
            int token_id, const std::vector<float> & h_in) {
        const int H = cfg.hidden;
        const int HC = hc_dim;
        const int mtp_il = cfg.n_layer;  // e.g. blk.40 for the 40-trunk-layer model
        std::vector<float> emb((size_t)H);
        dequantize_row(tok_embd->row_ptr((uint64_t)token_id), tok_embd->type,
                      (size_t)H, emb.data());
        std::vector<float> e_norm((size_t)H);
        rmsnorm(emb.data(), mtp.enorm, H, cfg.rms_eps, e_norm.data());

        // nextn.hnorm is one RMS over the full HC-wide residual, then the
        // result is viewed as cfg.hc streams of hidden width.
        std::vector<float> h_norm((size_t)HC);
        rmsnorm(h_in.data(), mtp.hnorm, HC, cfg.rms_eps, h_norm.data());

        // Per stream: eh_in = concat(e_norm[H], h_norm_c[H]) (2H), then
        // eh_proj [2H,H] -> one H residual slice. Layout matches the ggml
        // concat+reshape: contiguous 2H blocks, block c = [e;h_c].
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

        // Full MTP block: HC-attn -> QSA (private cache) -> HC-FFN -> MoE.
        // No PLE and no GDN in the MTP graph (mirrors llama.cpp graph_mtp).
        std::vector<float> inject;
        hc_mix(res_hc, mtp.layer.hc_attn, inject, "mtp_attn", mtp_il);
        cur_ = mixed_;
        std::vector<float> block = qsa_forward(mtp.layer, mtp_qsa, mtp_pos, mtp_il);
        hc_combine(res_hc, block, inject);

        hc_mix(res_hc, mtp.layer.hc_ffn, inject, "mtp_ffn", mtp_il);
        cur_ = mixed_;
        block = moe_forward(mtp.layer, mtp_il); // il == n_layer => CPU experts
        hc_combine(res_hc, block, inject);

        mtp_h = res_hc;
        ++mtp_pos;

        // nextn HC head (same structure as the trunk output head), then the
        // shared lm_head output.weight.
        hc_mix(res_hc, mtp.head, inject, "mtp_head", mtp_il); // result in mixed_
        mtp_logits.resize(output_weight->rows());
        matvec(*output_weight, mixed_.data(), mtp_logits.data());
        return mtp_logits;
    }

    // Dispatcher: GPU adapter (W1/W2/W3/W4) or the CPU reference.  In "ab"
    // mode the GPU shadow run is compared against the CPU result for identical
    // inputs and the CPU trajectory stays authoritative.
    const std::vector<float> & Qwen4Engine::Impl::mtp_run(
            int token_id, const std::vector<float> & h_in) {
        const std::string mode = mtp_gpu_mode();
        const bool gpu_available = use_gpu && gpu && runtime_ && chain && mtp.ok;
        const bool want_gpu = mode == "1" || mode == "gpu" || mode == "auto" ||
                              mode == "ab";
        const bool strict = mode == "1" || mode == "gpu";
        const bool ab = mode == "ab";
        if (mtp_gpu_disabled || !want_gpu || !gpu_available)
            return mtp_run_cpu(token_id, h_in);

        if (!mtp_gpu) {
            auto * adapter = new MtpGpuAdapter(*this);
            std::string err;
            bool init_ok = false;
            try {
                init_ok = adapter->init(&err);
            } catch (const std::exception & ex) {
                err = ex.what();  // e.g. W2 scratch allocation failure
                init_ok = false;
            } catch (...) {
                err = "unknown exception during MTP GPU init";
                init_ok = false;
            }
            if (!init_ok) {
                delete adapter;
                mtp_gpu_disabled = true;  // permanent: do not retry a broken init
                if (strict || ab)
                    throw std::runtime_error("MTP GPU adapter init failed: " + err);
                std::fprintf(stderr,
                             "[mtp-gpu] init failed (%s); using CPU reference\n",
                             err.c_str());
                return mtp_run_cpu(token_id, h_in);
            }
            mtp_gpu = adapter;
        }

        if (ab) {
            mtp_gpu->run(token_id, h_in, /*shadow=*/true);
            const std::vector<float> & cpu_logits = mtp_run_cpu(token_id, h_in);
            mtp_gpu->compare_cpu(cpu_logits);
            return cpu_logits;
        }

        try {
            return mtp_gpu->run(token_id, h_in, /*shadow=*/false);
        } catch (const std::exception & ex) {
            if (strict) {
                mtp_gpu_disabled = true;
                throw;
            }
            const uint64_t committed = mtp_gpu ? mtp_gpu->steps() : 0;
            std::fprintf(stderr,
                         "[mtp-gpu] step failed (%s); disabling GPU MTP and "
                         "rebuilding CPU cache from %llu recorded step(s)\n",
                         ex.what(), (unsigned long long)committed);
            // Snapshot the committed inputs before destroying the adapter.
            std::vector<MtpReplayInput> replay;
            if (mtp_gpu) replay = mtp_gpu->take_replay_inputs();
            delete mtp_gpu;
            mtp_gpu = nullptr;
            mtp_gpu_disabled = true;

            // The GPU-primary path never populated the host mtp_qsa cache, so
            // rebuild it from position 0 with the exact committed (token,h_in)
            // sequence, then evaluate the failed call on the CPU reference.
            mtp_qsa = QsaState{};
            mtp_pos = 0;
            for (auto & step : replay)
                mtp_run_cpu(step.token, step.take());
            return mtp_run_cpu(token_id, h_in);
        }
    }

    bool Qwen4Engine::Impl::mtp_fast_step(int token_id,
                                          const std::vector<float> & h_in, int kind,
                                          int * out_id) {
        const std::string mode = mtp_gpu_mode();
        const bool gpu_available = use_gpu && gpu && runtime_ && chain && mtp.ok;
        const bool want_gpu = mode == "1" || mode == "gpu" || mode == "auto" ||
                              mode == "ab";
        const bool strict = mode == "1" || mode == "gpu";
        const bool ab = mode == "ab";
        if (!ab && !mtp_gpu_disabled && want_gpu && gpu_available) {
            if (!mtp_gpu) {
                auto * adapter = new MtpGpuAdapter(*this);
                std::string err;
                bool init_ok = false;
                try {
                    init_ok = adapter->init(&err);
                } catch (const std::exception & ex) {
                    err = ex.what();
                    init_ok = false;
                } catch (...) {
                    err = "unknown exception during MTP GPU init";
                    init_ok = false;
                }
                if (!init_ok) {
                    delete adapter;
                    mtp_gpu_disabled = true;
                    if (strict)
                        throw std::runtime_error("MTP GPU adapter init failed: " + err);
                    std::fprintf(stderr,
                                 "[mtp-gpu] init failed (%s); using CPU reference\n",
                                 err.c_str());
                } else {
                    mtp_gpu = adapter;
                }
            }
            if (mtp_gpu && mtp_gpu->fastReady()) {
                try {
                    if (kind == 0)
                        mtp_gpu->fast_seed(token_id, h_in);
                    else if (kind == 1)
                        mtp_gpu->fast_advance(token_id, h_in);
                    else
                        *out_id = mtp_gpu->fast_argmax(token_id, h_in);
                    return true;
                } catch (const std::exception & ex) {
                    if (strict) {
                        mtp_gpu_disabled = true;
                        throw;
                    }
                    const uint64_t committed = mtp_gpu ? mtp_gpu->steps() : 0;
                    std::fprintf(stderr,
                                 "[mtp-gpu] step failed (%s); disabling GPU MTP and "
                                 "rebuilding CPU cache from %llu recorded step(s)\n",
                                 ex.what(), (unsigned long long)committed);
                    std::vector<MtpReplayInput> replay;
                    if (mtp_gpu) replay = mtp_gpu->take_replay_inputs();
                    delete mtp_gpu;
                    mtp_gpu = nullptr;
                    mtp_gpu_disabled = true;
                    mtp_qsa = QsaState{};
                    mtp_pos = 0;
                    for (auto & step : replay)
                        mtp_run_cpu(step.token, step.take());
                }
            }
        }
        return false;
    }

    void Qwen4Engine::mtp_preinit() {
        if (impl_) impl_->mtp_preinit_gpu();
    }

    void Qwen4Engine::Impl::mtp_preinit_gpu() {
        const std::string mode = mtp_gpu_mode();
        if (mode == "ab") return;  // A/B keeps the legacy lazy init path
        const bool gpu_available = use_gpu && gpu && runtime_ && chain && mtp.ok;
        const bool want_gpu = mode == "1" || mode == "gpu" || mode == "auto";
        const bool strict = mode == "1" || mode == "gpu";
        if (mtp_gpu_disabled || !want_gpu || !gpu_available || mtp_gpu) return;
        auto * adapter = new MtpGpuAdapter(*this);
        std::string err;
        bool init_ok = false;
        try {
            init_ok = adapter->init(&err);
        } catch (const std::exception & ex) {
            err = ex.what();
            init_ok = false;
        } catch (...) {
            err = "unknown exception during MTP GPU init";
            init_ok = false;
        }
        if (!init_ok) {
            delete adapter;
            mtp_gpu_disabled = true;
            if (strict)
                throw std::runtime_error("MTP GPU adapter init failed: " + err);
            std::fprintf(stderr, "[mtp-gpu] init failed (%s); using CPU reference\n",
                         err.c_str());
            return;
        }
        mtp_gpu = adapter;
    }

    bool Qwen4Engine::Impl::mtp_ensure_gpu_adapter() {
        const std::string mode = mtp_gpu_mode();
        const bool gpu_available = use_gpu && gpu && runtime_ && chain && mtp.ok;
        const bool want_gpu = mode == "1" || mode == "gpu" || mode == "auto" ||
                              mode == "ab";
        const bool strict = mode == "1" || mode == "gpu";
        const bool ab = mode == "ab";
        if (ab || mtp_gpu_disabled || !want_gpu || !gpu_available) return false;
        if (!mtp_gpu) {
            auto * adapter = new MtpGpuAdapter(*this);
            std::string err;
            bool init_ok = false;
            try {
                init_ok = adapter->init(&err);
            } catch (const std::exception & ex) {
                err = ex.what();
                init_ok = false;
            } catch (...) {
                err = "unknown exception during MTP GPU init";
                init_ok = false;
            }
            if (!init_ok) {
                delete adapter;
                mtp_gpu_disabled = true;
                if (strict)
                    throw std::runtime_error("MTP GPU adapter init failed: " + err);
                std::fprintf(stderr,
                             "[mtp-gpu] init failed (%s); using CPU reference\n",
                             err.c_str());
                return false;
            }
            mtp_gpu = adapter;
        }
        return mtp_gpu && mtp_gpu->fastReady();
    }

    bool Qwen4Engine::Impl::mtp_prepare_seed_gpu() {
        return mtp_ensure_gpu_adapter();
    }

    int Qwen4Engine::Impl::mtp_prefill_seed_chunk(const float * h_res_dev,
                                                  int chunk_start, int count) {
        if (!mtp_gpu || count <= 0) return 0;
        int total = 0;
        while (total < count) {
            int n = count - total;
            if (n > 256) n = 256;
            int got = 0;
            try {
                got = h_res_dev
                    ? mtp_gpu->fast_seed_batch_dev(
                          history, trunk_res_hist,
                          h_res_dev + (size_t)total * (size_t)hc_dim,
                          chunk_start + total, n)
                    : mtp_gpu->fast_seed_batch(history, trunk_res_hist,
                                               chunk_start + total, n);
            } catch (const std::exception & ex) {
                std::fprintf(stderr, "[mtp-seed-dev] chunk failed: %s\n", ex.what());
                return total;
            }
            if (got <= 0) break;
            total += got;
            if (got < n) break;
        }
        return total;
    }

    void Qwen4Engine::Impl::mtp_prefill_seed_warm(int warm) {
        if (prefill_mtp_seed_limit <= 0 || !mtp_gpu) return;
        const int want = std::min(warm, prefill_mtp_seed_limit);
        if (want <= 0) return;
        const int seeded = mtp_prefill_seed_chunk(nullptr, 0, want);
        if (seeded < want) prefill_mtp_seed_limit = 0;
    }

    void Qwen4Engine::Impl::mtp_prefill_seed_after_chunk(const float * b_res,
                                                         int position, int m) {
        if (prefill_mtp_seed_limit <= 0 || !mtp_gpu) return;
        const int seed_end = std::min(position + m, prefill_mtp_seed_limit);
        if (seed_end <= position) {
            prefill_mtp_seed_limit = 0;
            return;
        }
        const int want = seed_end - position;
        const int seeded = mtp_prefill_seed_chunk(b_res, position, want);
        if (seeded < want) prefill_mtp_seed_limit = 0;
    }

    int Qwen4Engine::Impl::mtp_fast_seed_batch(int max_n) {
        if (!mtp_ensure_gpu_adapter()) return 0;
        try {
            return mtp_gpu->fast_seed_batch(history, trunk_res_hist,
                                            mtp_pos, max_n);
        } catch (const std::exception & ex) {
            const bool strict = [&] {
                const std::string mode = mtp_gpu_mode();
                return mode == "1" || mode == "gpu";
            }();
            if (strict) {
                mtp_gpu_disabled = true;
                throw;
            }
            const uint64_t committed = mtp_gpu ? mtp_gpu->steps() : 0;
            std::fprintf(stderr,
                         "[mtp-gpu] batch seed failed (%s); disabling GPU MTP and "
                         "rebuilding CPU cache from %llu recorded step(s)\n",
                         ex.what(), (unsigned long long)committed);
            std::vector<MtpReplayInput> replay;
            if (mtp_gpu) replay = mtp_gpu->take_replay_inputs();
            delete mtp_gpu;
            mtp_gpu = nullptr;
            mtp_gpu_disabled = true;
            mtp_qsa = QsaState{};
            mtp_pos = 0;
            for (auto & step : replay)
                mtp_run_cpu(step.token, step.take());
            return 0;
        }
    }

    void Qwen4Engine::Impl::mtp_seed_step(int token_id,
                                          const std::vector<float> & h_in) {
        if (mtp_fast_step(token_id, h_in, 0, nullptr)) return;
        (void)mtp_run(token_id, h_in);
    }

    void Qwen4Engine::Impl::mtp_advance(int token_id,
                                        const std::vector<float> & h_in) {
        if (mtp_fast_step(token_id, h_in, 1, nullptr)) return;
        (void)mtp_run(token_id, h_in);
    }

    int Qwen4Engine::Impl::mtp_argmax(int token_id,
                                      const std::vector<float> & h_in) {
        int id = -1;
        if (mtp_fast_step(token_id, h_in, 2, &id)) return id;
        return argmax_vec(mtp_run(token_id, h_in));
    }

    // Ensure the private MTP QSA cache holds cells [0,target_len). Truncates the
    // speculative suffix on rollback; replays missing prefix positions using the
    // stored trunk residuals (the graph_mtp "prefill with target h" semantics).
    uint64_t Qwen4Engine::Impl::mtp_seed_to(int target_len) {
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idim = cfg.indexer_head_dim;
        const int kp = mtp.layer.qsa.kpool > 0 ? mtp.layer.qsa.kpool : cfg.compress_ratio;
        uint64_t seeded = 0;
        // Cover reset_state() clearing mtp_pos while the adapter still holds
        // a private PM at the old position (no-op when already in lockstep).
        if (mtp_gpu) mtp_gpu->reconcile(mtp_pos);
        if (mtp_pos > target_len) {
            // The host cache mirrors are only consumed by the CPU reference
            // path; with the GPU adapter active, resizing them here would
            // allocate/zero hundreds of MiB that are never read.
            const bool cpu_authoritative =
                !mtp_gpu || mtp_gpu_mode() == "ab";
            if (cpu_authoritative) {
                mtp_qsa.k_cache.resize((size_t)target_len * kv_dim);
                mtp_qsa.v_cache.resize((size_t)target_len * kv_dim);
                mtp_qsa.idx_raw.resize((size_t)target_len * idim);
                mtp_qsa.idx_pools.resize((size_t)(target_len / kp) * idim);
            }
            mtp_pos = target_len;
            // Mirror the host cache truncation on the adapter's private W4 PM.
            if (mtp_gpu) mtp_gpu->truncate_to(target_len);
        }
        while (mtp_pos < target_len) {
            const int rem = target_len - mtp_pos;
            if (rem >= 8) {
                const int got = mtp_fast_seed_batch(rem);
                if (got > 0) {
                    seeded += (uint64_t)got;
                    continue;
                }
            }
            const int i = mtp_pos;
            mtp_seed_step(history[(size_t)i], *trunk_res_hist[(size_t)i]);
            ++seeded;
        }
        return seeded;
    }

    std::vector<int> Qwen4Engine::Impl::generate_greedy_mtp(const std::vector<int> & prompt_ids,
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
        double seed_acc_ms = 0.0, draft_acc_ms = 0.0;
        uint64_t proposed = 0, accepted = 0;
        int rounds = 0;

        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        // Prefill the prompt.  Long prompts use the batched prefill path (with
        // per-token trunk residual capture for MTP draft seeding); the tail
        // token(s) still go through canonical forward() to produce logits.
        const double prefill_t0 = now_ms();
        int prefill_done = 0;
        if (prompt_ids.size() >= 64) {
            const bool prev_capture = prefill_capture_residuals;
            prefill_capture_residuals = true;
            // Seed MTP directly from device residuals while chunked prefill is
            // still producing them (skips host pack + PCIe eh transfer).  If
            // the adapter or device path is unavailable the normal host seed
            // in mtp_seed_to() covers the remaining prefix.
            if (mtp_gpu || !mtp_gpu_disabled) {
                if (mtp_prepare_seed_gpu())
                    prefill_mtp_seed_limit =
                        static_cast<int>(prompt_ids.size()) - 1;
            }
            try {
                prefill_done = prefill_batch_run(
                    prompt_ids, static_cast<int>(prompt_ids.size()));
            } catch (...) {
                prefill_mtp_seed_limit = 0;
                prefill_capture_residuals = prev_capture;
                throw;
            }
            prefill_mtp_seed_limit = 0;
            prefill_capture_residuals = prev_capture;
        }
        for (int i = prefill_done; i < static_cast<int>(prompt_ids.size()); ++i)
            forward(prompt_ids[(size_t)i]);
        tgt_ms += now_ms() - prefill_t0;
        tgt_fwd += static_cast<uint64_t>(prompt_ids.size());

        const int eos = tok.eos_id();
        int pending_y0 = -1;
        while ((int)out.size() < max_tokens) {
            ++rounds;
            si_timeline_token_tick(pos);
            const int y0 = pending_y0 >= 0 ? pending_y0 : argmax_vec(logits);
            pending_y0 = -1;

            // Align MTP cache to the prefix excluding the last processed token;
            // the boundary MTP call below re-processes that token with trunk h.
            {
                const double a = now_ms();
                seed_fwd += mtp_seed_to(pos - 1);
                const double dt = now_ms() - a;
                mtp_ms += dt;
                seed_acc_ms += dt;
            }

            // Boundary call: last processed token + its trunk residual -> m0.
            {
                const double a = now_ms();
                mtp_advance(history[(size_t)(pos - 1)], *trunk_res_hist[(size_t)(pos - 1)]);
                ++mtp_fwd;
                const double dt = now_ms() - a;
                mtp_ms += dt;
                draft_acc_ms += dt;
            }

            // Autoregressive draft chain: feed y0 then each draft, feeding back
            // the previous MTP h_next. Produces d1..dD (predictions for the next
            // D positions after y0).
            std::vector<int> drafts;
            drafts.reserve((size_t)D);
            int feed = y0;
            for (int j = 0; j < D; ++j) {
                const double a = now_ms();
                const int d = mtp_argmax(feed, mtp_h);
                ++mtp_fwd;
                const double dt = now_ms() - a;
                mtp_ms += dt;
                draft_acc_ms += dt;
                drafts.push_back(d);
                feed = d;
            }

            // Batched whole-block verification: one batched forward over
            // [y0, d1..dD] under a single TargetTxn, then roll back the
            // tentative block and commit only the accepted prefix.
            static const bool verify_batch_on = [] {
                const char * v = std::getenv("SI_MTP_VERIFY");
                if (!v || !*v) return true;
                return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "legacy") == 0 ||
                         std::strcmp(v, "off") == 0);
            }();
            // Sparse-QSA long-context batch verify is exact after the indexer
            // projection fix (ids match sequential verify), so batch verify is
            // the default for both dense and sparse QSA prefixes.
            const bool dense_verify = pos + D + 1 <= cfg.indexer_top_k;
            if (verify_batch_on && mtp_verify_batch_supported()) {
                std::vector<int> feed;
                feed.reserve((size_t)D + 1);
                feed.push_back(y0);
                for (int id : drafts) feed.push_back(id);
                std::vector<int> tgt_ids;
                int a = 0;
                bool batch_ok = false;
                const double tv0 = now_ms();
                TargetTxn vtx = begin_target_txn();
                if (!(vtx.snap.device_path && !vtx.tx_open)) {
                    try {
                        mtp_verify_run(feed, pos, tgt_ids, nullptr, nullptr, false,
                                       &drafts);
                        for (int j = 0; j < D; ++j) {
                            if (tgt_ids[(size_t)j] == drafts[(size_t)j]) ++a;
                            else break;
                        }
                        batch_ok = true;
                    } catch (const std::exception & ex) {
                        rollback_target_txn(vtx);
                        mtp_verify_disabled = true;
                        std::fprintf(stderr, "[mtp-verify] batch disabled: %s\n",
                                     ex.what());
                    }
                }
                if (batch_ok) {
                    const int k = a + 1;
                    // Fetch prefix outputs from the verify scratch before any
                    // state restore overwrites its buffers.
                    std::vector<float> last_logits;
                    std::vector<std::vector<float>> res_rows;
                    mtp_verify_fetch_outputs(k, last_logits, res_rows, /*fetch_logits=*/false);
                    if (a == D) {
                        // Full acceptance: the verify pass already processed
                        // exactly k = D+1 tokens; commit the transaction.
                        commit_target_txn(vtx);
                    } else {
                        rollback_target_txn(vtx);
                        mtp_verify_restore_prefix(feed, k, pos);
                    }
                    mtp_verify_mode_a_prepare(k);
                    history.insert(history.end(), feed.begin(), feed.begin() + k);
                    for (auto & row : res_rows)
                        trunk_res_hist.push_back(
                            std::make_shared<std::vector<float>>(std::move(row)));
                    pending_y0 = tgt_ids[(size_t)(k - 1)];
                    pos += k;
                    moe_mode_a_seq += (uint64_t)k;
                    tgt_ms += now_ms() - tv0;
                    ++tgt_fwd;

                    proposed += (uint64_t)D;
                    accepted += (uint64_t)a;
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
                    continue;
                }
                // If the transaction could not open on the device path, fall
                // through to the legacy loop only when no device state changed;
                // otherwise fail closed (batch disabled for later rounds).
                if (vtx.tx_open) rollback_target_txn(vtx);
            }

            mtp_verify_mode_a_flush_pending();
            int a = 0;
            if (dense_verify) {
                // Dense short-context path: retain the transactional candidate
                // verify semantics (tentative COW begin/commit/rollback).
                std::vector<int> outs;
                outs.reserve((size_t)D);
                int feed_tok = y0;
                for (int j = 1; j <= D; ++j) {
                    TargetTxn txn = begin_target_txn();

                    const double t0 = now_ms();
                    const std::vector<float> & lg = forward(feed_tok);
                    ++tgt_fwd;
                    tgt_ms += now_ms() - t0;
                    const int out_id = argmax_vec(lg);
                    outs.push_back(out_id);
                    const bool match = out_id == drafts[(size_t)(j - 1)];

                    if (match) {
                        ++a;
                        commit_target_txn(txn);
                    } else {
                        rollback_target_txn(txn);
                        break;
                    }
                    if (j < D) feed_tok = drafts[(size_t)(j - 1)];
                }
                const int pending = (a == 0) ? y0 : argmax_vec(logits);
                {
                    const double t = now_ms();
                    forward(pending);
                    ++tgt_fwd;
                    tgt_ms += now_ms() - t;
                }
            } else {
                // Exact sequential verification without rollback.  Process each
                // accepted token with the canonical single-token forward path
                // and compare the resulting prediction with the next draft; on
                // the first mismatch stop *before* processing the rejected
                // draft token.  Every processed token is authoritative and is
                // never undone, so discontinuous state (Mode A expert pool,
                // sparse QSA selections, GDN/KV state, residuals) evolves
                // exactly as in the non-MTP greedy path.
                for (int j = 0; j <= D; ++j) {
                    const int feed_tok = (j == 0) ? y0 : drafts[(size_t)(j - 1)];
                    const double t0 = now_ms();
                    const std::vector<float> & lg = forward(feed_tok);
                    ++tgt_fwd;
                    tgt_ms += now_ms() - t0;
                    const int out_id = argmax_vec(lg);
                    if (j < D) {
                        if (out_id != drafts[(size_t)j]) {
                            a = j;
                            break;
                        }
                        a = j + 1;
                    } else {
                        a = D;
                    }
                }
            }

            proposed += (uint64_t)D;
            accepted += (uint64_t)a;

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
        mtp_verify_mode_a_flush_pending();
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
            st->gpu_enabled = mtp_gpu ? 1 : 0;
            // gpu_forwards is the total adapter run() count (seed/boundary/draft
            // + every A/B shadow evaluation).  Use the split counters to tell
            // committed GPU drafts apart from A/B-only shadow steps.
            st->gpu_forwards = mtp_gpu ? mtp_gpu->steps() : 0;
            st->gpu_shadow_forwards = mtp_gpu ? mtp_gpu->shadowSteps() : 0;
            st->gpu_committed_forwards = mtp_gpu ? mtp_gpu->committedSteps() : 0;
        }
        if (std::getenv("SI_MTP_TIMING")) {
            std::fprintf(stderr,
                         "[mtp-timing] seed_ms=%.1f draft_ms=%.1f rounds=%d "
                         "seed_fwd=%llu mtp_fwd=%llu\n",
                         seed_acc_ms, draft_acc_ms, rounds,
                         (unsigned long long)seed_fwd,
                         (unsigned long long)mtp_fwd);
        }
        return out;
    }

} // namespace si
