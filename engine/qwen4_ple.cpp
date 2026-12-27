#include "qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    void Qwen4Engine::Impl::compute_ple_emb(int token_id, std::vector<float> & emb) {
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

    void Qwen4Engine::Impl::apply_ple_w3(std::vector<float> & res, const std::vector<float> & emb) {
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

    void Qwen4Engine::Impl::apply_ple(std::vector<float> & res, const std::vector<float> & emb) {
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

} // namespace si
