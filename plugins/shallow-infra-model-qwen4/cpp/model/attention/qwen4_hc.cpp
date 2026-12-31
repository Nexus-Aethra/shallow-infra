#include "core/qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    // W7-01 Stage-3 P2: enqueue the device HC-mix kernels.  Returns the
    // resident mixed buffer; performs no host synchronization or download.
    const float * Qwen4Engine::Impl::hc_mix_launch(const std::vector<float> & res,
                                                   const HcW & w, bool res_device) {
        const HcDims d{cfg.hc, cfg.hidden, cfg.hc_lr, cfg.rms_eps};
        const int hc_dim = cfg.hc * cfg.hidden;
        const int li_rows = cfg.hc_lr + (w.down_inject ? cfg.hc : 0);
        const size_t hc_bytes = static_cast<size_t>(hc_dim) * sizeof(float);

        float * res_dev = nullptr;
        if (res_device) {
            // Device-resident wide residual (kSlotHcRes), populated by the
            // initial upload / PLE refresh / previous device combine.
            res_dev = chain->resident(kSlotHcRes, (size_t)hc_dim);
        } else {
            // Persistent runner slots: no per-call device allocation/free, one
            // async upload, kernels enqueued back-to-back.
            if (!chain->uploadActivationAsync(res.data(), (size_t)hc_dim))
                throw std::runtime_error("W3 HC activation upload failed");
            res_dev = chain->resident(GpuChainRunner::kSlotActivationInput,
                                     (size_t)hc_dim);
        }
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
        return mixed_dev;
    }

    void Qwen4Engine::Impl::hc_mix_w3(const std::vector<float> & res, const HcW & w,
                   std::vector<float> & inject,
                   bool res_device, bool keep_inject_device) {
        const int hc_dim = cfg.hc * cfg.hidden;
        const size_t hc_bytes = static_cast<size_t>(hc_dim) * sizeof(float);
        const size_t inj_bytes = static_cast<size_t>(cfg.hc) * sizeof(float);
        mixed_.assign(static_cast<size_t>(hc_dim), 0.0f);
        inject.assign((size_t)cfg.hc, 0.0f);

        const float * mixed_dev = hc_mix_launch(res, w, res_device);
        float * inj_dev = chain->resident(kSlotHcInj, (size_t)cfg.hc);

        // mixed_ is always downloaded because GDN/QSA/MoE host orchestration
        // consumes cur_ = mixed_.  Inject only needs a host copy on the legacy
        // combine path; the device-resident combine reads kSlotHcInj directly.
        std::vector<GpuDownload> reqs;
        reqs.push_back({mixed_.data(), mixed_dev, hc_bytes});
        if (!keep_inject_device)
            reqs.push_back({inject.data(), inj_dev, inj_bytes});
        if (!chain->downloadSync(reqs.data(), static_cast<int>(reqs.size())))
            throw std::runtime_error("W3 HC mix boundary failed");
        ++chain->counters().w3_vec_ops;
    }

    // Hyper-connection mix. If down_inject is provided, its last hc rows yield inject[hc];
    // otherwise down is the plain [hc*hidden, hc_lr] matrix and inject is left at zero.
    void Qwen4Engine::Impl::hc_mix(const std::vector<float> & res, const HcW & w, std::vector<float> & inject,
                const char * tag, int il, bool res_device, bool keep_inject_device) {
        if (runtime_ && chain) {
            hc_mix_w3(res, w, inject, res_device, keep_inject_device);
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

    void Qwen4Engine::Impl::hc_combine_device(const std::vector<float> * block_host,
                                               const float * block_dev) {
        const HcDims d{cfg.hc, cfg.hidden, cfg.hc_lr, cfg.rms_eps};
        const size_t hc_dim = static_cast<size_t>(cfg.hc) * cfg.hidden;
        float * res_dev = chain->resident(kSlotHcRes, hc_dim);
        float * inj_dev = chain->resident(kSlotHcInj, (size_t)cfg.hc);
        float * block_use = const_cast<float *>(block_dev);
        if (block_host) {
            if (block_dev)
                throw std::runtime_error("hc_combine_device: both host and device block");
            block_use = chain->resident(kSlotHcBlock, block_host->size());
            if (!block_use || !chain->uploadAsync(block_host->data(), block_host->size(), block_use))
                throw std::runtime_error("W7 device HC combine block upload failed");
        }
        if (!res_dev || !inj_dev || !block_use)
            throw std::runtime_error("W7 device HC combine scratch allocation failed");
        // res_dev is both input and output (in-place, same as hc_combine_w3);
        // inj_dev is the resident kSlotHcInj produced by the preceding hc_mix.
        if (!gpu_hc_combine_f32(gpu, res_dev, block_use, inj_dev, d))
            throw std::runtime_error("W7 device HC combine failed");
        ++chain->counters().w3_vec_ops;
    }

    void Qwen4Engine::Impl::hc_res_upload(const std::vector<float> & res) {
        float * res_dev = chain->resident(kSlotHcRes, res.size());
        if (!res_dev || !chain->uploadAsync(res.data(), res.size(), res_dev))
            throw std::runtime_error("W7 device HC res upload failed");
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
