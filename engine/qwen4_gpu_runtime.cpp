#include "qwen4_impl.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    void Qwen4Engine::Impl::init_gpu() {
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

    void * Qwen4Engine::Impl::device_tensor(const Tensor & t) {
        auto it = gpu_weights.find(t.data);
        if (it != gpu_weights.end()) return it->second;
        if (chain) return chain->constant(t.data, (size_t)t.nbytes);
        return nullptr;
    }

    void Qwen4Engine::Impl::ensure_moe_scratch() {
        if (moe_x_dev && moe_out_dev) return;
        const size_t bytes = (size_t)cfg.hidden * sizeof(float);
        moe_x_dev = gpu_alloc(gpu, bytes);
        moe_out_dev = gpu_alloc(gpu, bytes);
        if (!moe_x_dev || !moe_out_dev)
            throw std::runtime_error("W5 MoE device scratch allocation failed");
    }

    void Qwen4Engine::Impl::matvec_raw(const uint8_t * base, GgufType type, uint64_t cols, uint64_t rows,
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

    void Qwen4Engine::Impl::matvec(const Tensor & t, const float * x, float * y) const {
        matvec_raw(t.data, t.type, t.ne0(), t.rows(), x, y);
    }

    const uint8_t * Qwen4Engine::Impl::expert_ptr(const Tensor & t, int e) const {
        const uint64_t rows_per_expert = t.dims[1];
        return t.data + (uint64_t)e * (rows_per_expert * t.row_bytes());
    }

} // namespace si
