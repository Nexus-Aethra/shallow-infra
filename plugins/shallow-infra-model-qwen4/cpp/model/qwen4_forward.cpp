#include "qwen4_impl.hpp"

#include <cstdlib>

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

static inline double perf_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

    bool Qwen4Engine::Impl::device_activation_enabled() const {
        if (!runtime_ || !chain || dump_enabled) return false;
        const char * da = std::getenv("SI_W7_DEVICE_ACT");
        const bool requested = !(da && da[0] == '0');
        if (!requested) return false;
        if (runtime_->experts() && runtime_->experts()->asyncDemandLoads())
            return false;
        return true;
    }

    int Qwen4Engine::Impl::ple_hist_len() const { return (cfg.ple_conv_k - 1) * cfg.ple_ngram; }

    void Qwen4Engine::Impl::reset_state() {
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
            q.idx_pools_available_total = 0;
            q.idx_dense_fast_queries = 0;
            q.idx_sparse_select_queries = 0;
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

    const std::vector<float> & Qwen4Engine::Impl::forward(int token_id) {
        const auto t0 = std::chrono::steady_clock::now();
        // QSA now supports long context via block indexer sparse selection;
        // SI_QSA_DENSE=1 forces the full dense cell list (debug/reference).
        begin_token_experts();
        // W7-01: open the token generation in the unified sync pipeline.  All
        // per-layer fences are stream dependencies; the only host-visible sync
        // is the logits boundary at the end of this forward.
        if (chain) chain->pipe().beginToken(0);
        // W7-01 Stage-3 P2: device-resident HC activation chain.  Default on;
        // SI_W7_DEVICE_ACT=0 restores the byte-for-byte legacy host path.
        // Debug dumps require host activations and force legacy; async-demand
        // expert finalization (drainDemandLoads) also requires the legacy
        // compute-drained endStep sequence, so it disables dev_act fail-closed.
        bool dev_act = device_activation_enabled();
        std::vector<float> emb((size_t)cfg.hidden);
        dequantize_row(tok_embd->row_ptr((uint64_t)token_id), tok_embd->type,
                       (size_t)cfg.hidden, emb.data());
        std::vector<float> res((size_t)hc_dim);
        for (int c = 0; c < cfg.hc; ++c) {
            std::memcpy(res.data() + (size_t)c * cfg.hidden, emb.data(),
                        (size_t)cfg.hidden * sizeof(float));
        }
        if (dev_act) hc_res_upload(res);
        std::vector<float> ple_emb;
        compute_ple_emb(token_id, ple_emb);

        cur_.resize((size_t)cfg.hidden);
        std::vector<float> inject;
        for (int il = 0; il < cfg.n_layer; ++il) {
            const LayerW & L = layers[(size_t)il];
            if (il == cfg.ple_layer) {
                const auto tp = std::chrono::steady_clock::now();
                if (dev_act) {
                    // PLE still runs on the host residual (Stage-3 S3).  For a
                    // non-zero PLE layer the device residual is authoritative,
                    // so refresh host res before PLE; layer 0 host res is the
                    // just-uploaded initial embedding.  Re-upload async; the
                    // following hc_mix compute wait orders it.
                    if (il > 0) {
                        float * rd = chain->resident(kSlotHcRes, res.size());
                        const GpuDownload req = {res.data(), rd,
                                                  res.size() * sizeof(float)};
                        if (!chain->downloadSync(&req, 1, GPU_SYNC_CHAIN_BOUNDARY))
                            throw std::runtime_error("W7 device PLE res refresh failed");
                    }
                    apply_ple(res, ple_emb);
                    hc_res_upload(res);
                } else {
                    apply_ple(res, ple_emb);
                }
                perf_ple_ms += perf_ms(tp);
            }

            auto tp = std::chrono::steady_clock::now();
            const float * cur_dev = nullptr;
            if (dev_act) {
                cur_dev = hc_mix_launch(res, L.hc_attn, /*res_device=*/true);
            } else {
                hc_mix(res, L.hc_attn, inject, "attn", il);
                cur_ = mixed_;
            }
            perf_hc_mix_ms += perf_ms(tp);
            tp = std::chrono::steady_clock::now();
            float * block_dev = nullptr;
            std::vector<float> block = L.recr
                ? gdn_forward(L, il, cur_dev, dev_act ? &block_dev : nullptr)
                : qsa_forward(L, qsa_states[(size_t)L.qsa_idx], pos, il, cur_dev,
                              dev_act ? &block_dev : nullptr);
            if (L.recr) perf_gdn_ms += perf_ms(tp);
            else perf_qsa_ms += perf_ms(tp);
            tp = std::chrono::steady_clock::now();
            if (dev_act) {
                if (block_dev)
                    hc_combine_device(nullptr, block_dev);
                else
                    hc_combine_device(&block, nullptr);
            } else {
                hc_combine(res, block, inject);
            }
            perf_hc_combine_ms += perf_ms(tp);

            tp = std::chrono::steady_clock::now();
            if (dev_act) {
                cur_dev = hc_mix_launch(res, L.hc_ffn, /*res_device=*/true);
            } else {
                hc_mix(res, L.hc_ffn, inject, "ffn", il);
                cur_ = mixed_;
            }
            perf_hc_mix_ms += perf_ms(tp);
            tp = std::chrono::steady_clock::now();
            float * ffn_dev = nullptr;
            if (dev_act) {
                block = moe_forward(L, il, cur_dev, &ffn_dev);
                hc_combine_device(nullptr, ffn_dev);
            } else {
                block = moe_forward(L, il);
                hc_combine(res, block, inject);
            }
            perf_hc_combine_ms += perf_ms(tp);
        }
        end_token_experts();

        // h_nextn source for MTP: wide HC residual after the final trunk layer,
        // before the output HC head. Indexed by the position just processed.
        // In device-activation mode host `res` is refreshed by the TOKEN-boundary
        // D2H below, so defer the push until that sync completes.
        if (!dev_act) trunk_res_hist.push_back(res);

        HcW head;
        head.norm = head_norm;
        head.head_down = head_down;
        head.up = head_up;
        logits.resize(output_weight->rows());
        const auto tp_head = std::chrono::steady_clock::now();
        if (dev_act) {
            // W7-01 Stage-3 P2 S0: head HC mix stays on device and feeds
            // lm_head device-to-device.  The single TOKEN-boundary download
            // brings logits home AND refreshes the final wide residual for the
            // MTP trunk_res_hist (folded into the same sync, no extra barrier).
            const float * mixed_dev = hc_mix_launch(res, head, /*res_device=*/true);
            float * logits_dev = chain->resident(kSlotHeadLogits,
                                                 static_cast<size_t>(output_weight->rows()));
            if (!mixed_dev || !logits_dev ||
                !chain->matvecDev(device_tensor(*output_weight), output_weight->type,
                                  output_weight->rows(), output_weight->ne0(),
                                  mixed_dev, logits_dev))
                throw std::runtime_error("W7 device head lm_head matvec failed");
            float * res_dev = chain->resident(kSlotHcRes, res.size());
            std::vector<GpuDownload> reqs;
            reqs.push_back({logits.data(), logits_dev, logits.size() * sizeof(float)});
            reqs.push_back({res.data(), res_dev, res.size() * sizeof(float)});
            QsaTokenBoundary qb;
            qsa_token_boundary_request(reqs, qb);
            if (!chain->downloadSync(reqs.data(), (int)reqs.size(), GPU_SYNC_TOKEN_BOUNDARY))
                throw std::runtime_error("W7 device head boundary failed");
            qsa_token_boundary_finish(pos, qb);
            chain->pipe().endToken();
            ++chain->counters().w3_vec_ops;  // head HC mix launch parity with legacy
            trunk_res_hist.push_back(res);
        } else {
            hc_mix(res, head, inject, "head", -1); // result in mixed_
            dump("result_norm", -1, mixed_.data(), mixed_.size());
            if (runtime_ && chain) {
                if (!chain->matvec(device_tensor(*output_weight), output_weight->type,
                                    output_weight->rows(), output_weight->ne0(),
                                    mixed_.data(), logits.data(),
                                    GPU_SYNC_TOKEN_BOUNDARY))
                    throw std::runtime_error("W1 lm_head matvec failed");
                // The lm_head downloadSync just performed the token-boundary host
                // sync; release any pipeline-held transient staging for this token.
                chain->pipe().endToken();
            } else {
                matvec(*output_weight, mixed_.data(), logits.data());
            }
        }
        perf_head_ms += perf_ms(tp_head);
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

} // namespace si
