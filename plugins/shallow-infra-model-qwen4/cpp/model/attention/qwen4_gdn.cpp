#include "core/qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    int Qwen4Engine::Impl::gdn_conv_channels() const {
        return 2 * cfg.n_ssm_k_heads * cfg.ssm_head_dim + cfg.n_ssm_v_heads * cfg.ssm_head_dim;
    }

    void Qwen4Engine::Impl::ensure_gdn_device_temps(const GdnDims & d, GdnDeviceState & gd) {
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

    std::vector<float> Qwen4Engine::Impl::gdn_forward_w3(const LayerW & L, int il,
                                                       const float * x_override,
                                                       float ** out_dev) {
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

        // Device-resident projections: the layer activation is uploaded ONCE and
        // qkv_gate / beta_alpha are written straight into the W3 device inputs.
        const Tensor & qw = *L.gdn.qkv_gate;
        const Tensor & bw = *L.gdn.beta_alpha;
        const float * x_act = x_override;
        if (!x_act) {
            if (!chain->uploadActivationAsync(cur_.data(), (size_t)cfg.hidden))
                throw std::runtime_error("W3 GDN activation upload failed");
            x_act = chain->resident(GpuChainRunner::kSlotActivationInput,
                                    (size_t)cfg.hidden);
        }
        if (!x_act || (size_t)qw.rows() > (size_t)gdn_qkvz_width(d) ||
            (size_t)bw.rows() > (size_t)(2 * d.n_v_heads) ||
            qw.ne0() != (uint64_t)cfg.hidden || bw.ne0() != (uint64_t)cfg.hidden)
            throw std::runtime_error("W3 GDN projection shape mismatch");
        if (!chain->matvecDev(device_tensor(qw), qw.type, qw.rows(), qw.ne0(), x_act,
                              static_cast<float *>(gd.qkvz)) ||
            !chain->matvecDev(device_tensor(bw), bw.type, bw.rows(), bw.ne0(), x_act,
                              static_cast<float *>(gd.ba)))
            throw std::runtime_error("W5 GDN projection matvec failed");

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
        if (!ok) throw std::runtime_error("W3 gpu_gdn_step_f32 failed");
        ++chain->counters().w3_gdn_steps;

        // Output projection consumes the device-resident gated output; the
        // layer closes with ONE boundary sync (state mirror + layer output).
        const Tensor & ow = *L.gdn.ssm_out;
        float * out_dev_ptr = chain->resident(GpuChainRunner::kSlotOutputStaging,
                                              (size_t)cfg.hidden);
        if (!out_dev_ptr || (size_t)ow.rows() > (size_t)cfg.hidden ||
            ow.ne0() != (uint64_t)gdn_gated_width(d))
            throw std::runtime_error("W3 GDN output projection shape mismatch");
        if (!chain->matvecDev(device_tensor(ow), ow.type, ow.rows(), ow.ne0(),
                              static_cast<const float *>(gd.gated), out_dev_ptr))
            throw std::runtime_error("W3 GDN output projection failed");

        // dev_act: hand the device-resident projected output straight to the
        // HC combine kernel.  The W4 device state is canonical and rollback is
        // handled by SessionManager tentative device shadows, so the host GDN
        // mirror is not needed; skip the 2MB+ per-layer D2H boundary entirely.
        if (out_dev) {
            if (dump_enabled)
                throw std::runtime_error("W3 GDN out_dev not supported with dumps");
            *out_dev = out_dev_ptr;
            ++chain->counters().w3_vec_ops;
            return {};
        }

        // Legacy host-boundary path: keep the retained host snapshot/rollback
        // mirror coherent for CPU fallback/MTP legacy consumers.
        GdnState & st = gdn_states[(size_t)L.gdn_idx];
        st.ssm.resize(gdn_state_elements(d));
        st.conv_hist.resize(static_cast<size_t>(::si::gdn_conv_channels(d)) * (d.conv_k - 1));
        std::vector<float> out((size_t)cfg.hidden, 0.0f);
        std::vector<float> qkvz_host, ba_host;
        std::vector<GpuDownload> reqs;
        reqs.push_back(GpuDownload{st.ssm.data(), state_dev, state_bytes});
        reqs.push_back(GpuDownload{st.conv_hist.data(), conv_dev, conv_bytes});
        reqs.push_back(GpuDownload{out.data(), out_dev_ptr, (size_t)cfg.hidden * sizeof(float)});
        if (dump_enabled) {
            qkvz_host.resize((size_t)gdn_qkvz_width(d));
            ba_host.resize((size_t)(2 * d.n_v_heads));
            reqs.push_back(GpuDownload{qkvz_host.data(), gd.qkvz,
                                       qkvz_host.size() * sizeof(float)});
            reqs.push_back(GpuDownload{ba_host.data(), gd.ba, ba_host.size() * sizeof(float)});
        }
        if (!chain->downloadSync(reqs.data(), (int)reqs.size()))
            throw std::runtime_error("W3 GDN boundary download failed");
        if (dump_enabled) {
            dump("beta_alpha", il, ba_host.data(), ba_host.size());
            dump("qkvz", il, qkvz_host.data(), qkvz_host.size());
        }
        ++chain->counters().w3_vec_ops;
        return out;
    }

    void Qwen4Engine::Impl::sync_gdn_device_from_host(int il) {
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

    std::vector<float> Qwen4Engine::Impl::gdn_forward(const LayerW & L, int il,
                                                    const float * x_override,
                                                    float ** out_dev) {
        GdnState & st = gdn_states[(size_t)L.gdn_idx];
        const int hidden = cfg.hidden;
        const int conv_channels = gdn_conv_channels();
        const int n_qk = cfg.n_ssm_k_heads * cfg.ssm_head_dim; // 2048
        const int n_v = cfg.n_ssm_v_heads * cfg.ssm_head_dim;  // 4096
        const int hd = cfg.ssm_head_dim;
        const int nv = cfg.n_ssm_v_heads;

        if (runtime_ && chain) return gdn_forward_w3(L, il, x_override, out_dev);
        if (x_override || out_dev)
            throw std::runtime_error("GDN x_override/out_dev requires W3 GPU runtime");

        std::vector<float> qkvz((size_t)(conv_channels + n_v));
        std::vector<float> ba((size_t)(nv * 2));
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

} // namespace si
