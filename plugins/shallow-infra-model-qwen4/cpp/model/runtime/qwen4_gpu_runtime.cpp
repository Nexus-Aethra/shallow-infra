#include "core/qwen4_impl.hpp"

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
                gpu_free(gpu, dev, nbytes);
                throw;
            }
        };
        try {
            // The MTP draft block is bound separately by bind_mtp() and must
            // not enter the generic static-weight upload.  Its block index is
            // read from the ModelSpec when available, otherwise derived from
            // the parsed trunk layer count (Qwen4: blk.<n_layer>).
            int mtp_block = cfg.n_layer;
            if (runtime_ && runtime_->initialized() &&
                runtime_->spec().mtp.enabled && runtime_->spec().mtp.n_blocks > 0)
                mtp_block = runtime_->spec().mtp.first_block;
            const std::string mtp_prefix = "blk." + std::to_string(mtp_block) + ".";
            size_t skipped = 0;
            for (const Tensor * tp : model.all_tensors()) {
                const Tensor & t = *tp;
                if (t.nbytes == 0) continue;
                if (t.name.find("_exps.weight") != std::string::npos ||
                    t.name.find(".experts.") != std::string::npos) continue;
                const bool is_mtp = t.name.rfind(mtp_prefix, 0) == 0;
                if (!is_mtp) {
                    if (!(t.type == GgufType::Q8_0 || t.type == GgufType::Q4_K ||
                          t.type == GgufType::Q5_K || t.type == GgufType::Q6_K)) continue;
                    if (t.nbytes < 64 * 1024) continue;
                }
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
                // Report the active expert tier geometry: the retained legacy
                // ExpertSlotManager when present, otherwise the production
                // EngineRuntime ExpertCache (slots from the VRAM plan).
                size_t expert_total_slots = 0;
                int expert_slots = slots_per_layer_cfg;
                uint64_t expert_budget_mib = 0;
                if (expert_mgr) {
                    const ParamManagerState st = expert_mgr->state();
                    expert_total_slots = st.total_slots;
                    expert_slots = st.slots_per_layer;
                    expert_budget_mib = st.gpu_expert_cache_mib;
                } else if (runtime_ && runtime_->experts()) {
                    const auto & ec = runtime_->experts()->config();
                    expert_slots = ec.slots_per_layer;
                    expert_total_slots =
                        runtime_->experts()->layerIds().size() *
                        static_cast<size_t>(std::max(0, ec.slots_per_layer));
                    for (const auto & gl : runtime_->planResult().expert_layers)
                        expert_budget_mib +=
                            static_cast<uint64_t>(gl.slots) *
                            static_cast<uint64_t>(gl.expert_slot_total_bytes) /
                            (1024ULL * 1024ULL);
                }
                std::fprintf(stderr,
                    "[engine] GPU gfx906 offload: %zu weight tensors, %.2f MB total (skipped=%zu); "
                    "dynamic expert pool %zu slots x %d/layer, budget %llu MiB, async_prefetch=%d\n",
                    gpu_weights.size(), double(gpu_bytes_used(gpu)) / (1024.0 * 1024.0), skipped,
                    expert_total_slots, expert_slots,
                    (unsigned long long)expert_budget_mib,
                    (int)async_prefetch);
            }
        } catch (...) {
            for (auto & own_pair : gpu_owned) gpu_free(gpu, own_pair.first, own_pair.second);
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

    void * Qwen4Engine::Impl::device_host_ptr(const void * host, size_t bytes) {
        if (!host) return nullptr;
        auto it = gpu_weights.find(static_cast<const uint8_t *>(host));
        if (it != gpu_weights.end()) return it->second;
        if (chain) return chain->constant(host, bytes);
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

    const uint8_t * Qwen4Engine::Impl::expert_ptr(const Tensor & t, int e) const {
        const uint64_t rows_per_expert = t.dims[1];
        return t.data + (uint64_t)e * (rows_per_expert * t.row_bytes());
    }

} // namespace si
