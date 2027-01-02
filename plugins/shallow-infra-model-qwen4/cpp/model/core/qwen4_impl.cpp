#include "core/qwen4_impl.hpp"
#include <cstdlib>
#include "mtp/qwen4_mtp_gpu.hpp"
#include "runtime/qwen4_graph.hpp"

namespace si {
// Equivalent method definitions moved from the former monolithic qwen4.cpp.

    Qwen4Engine::Impl::Impl(const GgufModel & m, const Tokenizer & t, int n_threads, bool vb, bool gpu_requested,
         EngineRuntime * rt)
        : model(m), tok(t), verbose(vb), use_gpu(gpu_requested), runtime_(rt) {
        if (n_threads > 0) {
#ifdef _OPENMP
            omp_set_num_threads(n_threads);
#endif
        }
        const char * dd = std::getenv("SI_DUMP_DIR");
        if (dd && *dd) { dump_enabled = true; dump_dir = dd; }
        if (const char * qd = std::getenv("SI_QSA_DUMP_DIR")) {
            if (*qd) qsa_dump_dir = qd;
        } else if (dump_enabled) {
            qsa_dump_dir = dump_dir;
        }
        if (const char * qp = std::getenv("SI_QSA_DUMP_POS")) {
            std::string s(qp);
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                if (q > p) {
                    try { qsa_dump_pos.insert(std::stoi(s.substr(p, q - p))); }
                    catch (...) {}
                }
                p = q + 1;
            }
        }
        if (const char * tk = std::getenv("SI_QSA_TOPK_CELLS")) {
            if (*tk) qsa_topk_override = std::atoi(tk);
        }
        perf_on = std::getenv("SI_PERF_BREAKDOWN") != nullptr;
        parse_config();
        bind_weights();
        bind_mtp();
        reset_state();
        if (use_gpu) {
            init_gpu();
            if (runtime_) configure_w4_chain();
        }
    }

    Qwen4Engine::Impl::~Impl() {
        if (perf_on && verbose) {
            std::fprintf(stderr,
                "[perf] stage_ms hc_mix=%.1f hc_combine=%.1f qsa=%.1f gdn=%.1f "
                "moe_route=%.1f moe_routed=%.1f moe_shared=%.1f ple=%.1f head=%.1f\n",
                perf_hc_mix_ms, perf_hc_combine_ms, perf_qsa_ms, perf_gdn_ms,
                perf_moe_route_ms, perf_moe_routed_ms, perf_moe_shared_ms,
                perf_ple_ms, perf_head_ms);
        }
        // Release cached prefix branch tables before the runtime page
        // managers are destroyed (idempotent with PageManager teardown).
        prefix_cache_clear();
        // Destroy captured graphs and graph plan buffers while the GPU handle
        // is still valid.
        qwen4_graph_shutdown(*this);
        // Release private MTP GPU PM/EC/scratch while the GpuHandle is still valid.
        delete mtp_gpu;
        mtp_gpu = nullptr;
        mtp_verify_release();
        if (boundary_pin_range && boundary_pin_owned) {
            gpu_host_unregister(boundary_pin_range);
            boundary_pin_owned = false;
            boundary_pin_range = nullptr;
        }
        if (boundary_pin_raw) {
            std::free(boundary_pin_raw);
            boundary_pin_raw = nullptr;
            boundary_pin_raw_bytes = 0;
        }
        if (route_dl_pin_range && route_dl_pin_owned) {
            gpu_host_unregister(route_dl_pin_range);
            route_dl_pin_owned = false;
            route_dl_pin_range = nullptr;
        }
        if (route_dl_pin_raw) {
            std::free(route_dl_pin_raw);
            route_dl_pin_raw = nullptr;
            route_dl_pin_raw_bytes = 0;
        }
        if (gpu) {
            for (auto & own : gpu_owned) gpu_free(gpu, own.first, own.second);
            gpu_owned.clear();
            if (owns_gpu) gpu_destroy(gpu);
            gpu = nullptr;
        }
    }

} // namespace si
