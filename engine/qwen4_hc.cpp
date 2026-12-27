#include "qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    void Qwen4Engine::Impl::hc_mix_w3(const std::vector<float> & res, const HcW & w,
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
