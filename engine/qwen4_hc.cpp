#include "qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    void Qwen4Engine::Impl::hc_mix_w3(const std::vector<float> & res, const HcW & w,
                   std::vector<float> & inject) {
        const HcDims d{cfg.hc, cfg.hidden, cfg.hc_lr, cfg.rms_eps};
        const int hc_dim = cfg.hc * cfg.hidden;
        const int li_rows = cfg.hc_lr + (w.down_inject ? cfg.hc : 0);
        const size_t hc_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
        const size_t inj_bytes = static_cast<size_t>(cfg.hc) * sizeof(float);
        mixed_.assign(static_cast<size_t>(hc_dim), 0.0f);

        // Persistent runner slots: no per-call device allocation/free, one
        // async upload, kernels enqueued back-to-back, one boundary sync.
        if (!chain->uploadActivationAsync(res.data(), (size_t)hc_dim))
            throw std::runtime_error("W3 HC activation upload failed");
        const float * res_dev = chain->resident(GpuChainRunner::kSlotActivationInput,
                                                (size_t)hc_dim);
        float * xn_dev = chain->resident(kSlotHcXn, (size_t)hc_dim);
        float * li_dev = chain->resident(kSlotHcLi, (size_t)li_rows);
        float * lo_dev = chain->resident(kSlotHcLo, (size_t)cfg.hc_lr);
        float * gate_dev = chain->resident(kSlotHcGate, (size_t)hc_dim);
        float * inj_dev = chain->resident(kSlotHcInj, (size_t)cfg.hc);
        float * mixed_dev = chain->resident(kSlotHcMixed, (size_t)hc_dim);
        if (!res_dev || !xn_dev || !li_dev || !lo_dev || !gate_dev || !inj_dev || !mixed_dev)
            throw std::runtime_error("W3 HC scratch allocation failed");

        const float * norm_dev = static_cast<const float *>(
            chain->constant(w.norm, hc_bytes));
        if (!norm_dev || !gpu_hc_norm_f32(gpu, res_dev, norm_dev, xn_dev, d))
            throw std::runtime_error("W3 HC norm failed");

        const Tensor & down = w.down_inject ? *w.down_inject : *w.head_down;
        const Tensor & up = *w.up;
        bool ok = chain->matvecDev(device_tensor(down), down.type, li_rows, hc_dim,
                                   xn_dev, li_dev);
        ok = ok && gpu_hc_prepare_f32(gpu, li_dev, lo_dev, inj_dev, d,
                                      w.down_inject != nullptr);
        ok = ok && chain->matvecDev(device_tensor(up), up.type, hc_dim, cfg.hc_lr,
                                    lo_dev, gate_dev);
        ok = ok && gpu_hc_mix_from_gate_f32(gpu, xn_dev, gate_dev, mixed_dev, d);
        if (!ok) throw std::runtime_error("W3 HC mix failed");

        inject.assign((size_t)cfg.hc, 0.0f);
        const GpuDownload reqs[2] = {
            {mixed_.data(), mixed_dev, hc_bytes},
            {inject.data(), inj_dev, inj_bytes},
        };
        if (!chain->downloadSync(reqs, 2))
            throw std::runtime_error("W3 HC mix boundary failed");
        ++chain->counters().w3_vec_ops;
    }

    // Hyper-connection mix. If down_inject is provided, its last hc rows yield inject[hc];
    // otherwise down is the plain [hc*hidden, hc_lr] matrix and inject is left at zero.
    void Qwen4Engine::Impl::hc_mix(const std::vector<float> & res, const HcW & w, std::vector<float> & inject,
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

    void Qwen4Engine::Impl::hc_combine_w3(std::vector<float> & res, const std::vector<float> & block,
                       const std::vector<float> & inject) {
        const HcDims d{cfg.hc, cfg.hidden, cfg.hc_lr, cfg.rms_eps};
        const size_t hc_bytes = res.size() * sizeof(float);
        float * res_dev = chain->resident(kSlotHcRes, res.size());
        float * block_dev = chain->resident(kSlotHcBlock, block.size());
        float * inj_dev = chain->resident(kSlotHcCInj, inject.size());
        if (!res_dev || !block_dev || !inj_dev)
            throw std::runtime_error("W3 HC combine scratch allocation failed");
        bool ok = chain->uploadAsync(res.data(), res.size(), res_dev) &&
                  chain->uploadAsync(block.data(), block.size(), block_dev) &&
                  chain->uploadAsync(inject.data(), inject.size(), inj_dev) &&
                  gpu_hc_combine_f32(gpu, res_dev, block_dev, inj_dev, d);
        if (!ok) throw std::runtime_error("W3 HC combine failed");
        const GpuDownload req = {res.data(), res_dev, hc_bytes};
        if (!chain->downloadSync(&req, 1))
            throw std::runtime_error("W3 HC combine boundary failed");
        ++chain->counters().w3_vec_ops;
    }

    void Qwen4Engine::Impl::hc_combine(std::vector<float> & res, const std::vector<float> & block,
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

} // namespace si
