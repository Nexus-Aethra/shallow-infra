#include "qwen4_impl.hpp"
#include "qwen4_mtp_gpu.hpp"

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
        // Release private MTP GPU PM/EC/scratch while the GpuHandle is still valid.
        delete mtp_gpu;
        mtp_gpu = nullptr;
        if (gpu) {
            for (auto & own : gpu_owned) gpu_free(gpu, own.first, own.second);
            gpu_owned.clear();
            if (owns_gpu) gpu_destroy(gpu);
            gpu = nullptr;
        }
    }

} // namespace si
