#include "core/qwen4_tuning.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace si {
namespace {

int32_t env_is_one(const char * name) {
    const char * v = std::getenv(name);
    return (v && v[0] == '1') ? 1 : 0;
}

int32_t clamp_threads(int32_t n) {
    if (n < 1) return 8;
    return n > 64 ? 64 : n;
}

struct TuningState {
    std::atomic<int32_t> verify_share_experts;
    std::atomic<int32_t> verify_cell_reuse;
    std::atomic<int32_t> seed_f16;
    std::atomic<int32_t> seed_bf16;
    std::atomic<int32_t> seed_threads;
    std::atomic<uint32_t> generation{0};
    Qwen4TuningConfig initial;

    TuningState() {
        const int32_t share = env_is_one("SI_MTP_VERIFY_SHARE_EXPERTS");
        const int32_t reuse = env_is_one("SI_MTP_VERIFY_CELL_REUSE");
        const int32_t f16 = env_is_one("SI_MTP_SEED_F16");
        const int32_t bf16 = [] {
            const char * v = std::getenv("SI_MTP_SEED_BF16");
            return (v && v[0] == '0') ? 0 : 1;
        }();
        int32_t threads = 8;
        if (const char * e = std::getenv("SI_MTP_SEED_THREADS")) {
            if (e[0]) {
                const int n = std::atoi(e);
                threads = n < 1 ? 1 : (n > 64 ? 64 : n);
            }
        }
        verify_share_experts.store(share, std::memory_order_relaxed);
        verify_cell_reuse.store(reuse, std::memory_order_relaxed);
        seed_f16.store(f16, std::memory_order_relaxed);
        seed_bf16.store(bf16, std::memory_order_relaxed);
        seed_threads.store(threads, std::memory_order_relaxed);
        initial.verify_share_experts = share;
        initial.verify_cell_reuse = reuse;
        initial.seed_f16 = f16;
        initial.seed_bf16 = bf16;
        initial.seed_threads = threads;
    }
};

TuningState & state() {
    static TuningState s;
    return s;
}

bool store_if_changed(std::atomic<int32_t> & slot, int32_t v) {
    if (slot.load(std::memory_order_relaxed) == v) return false;
    slot.store(v, std::memory_order_relaxed);
    return true;
}

}  // namespace

Qwen4TuningConfig qwen4_tuning_defaults() { return state().initial; }

Qwen4TuningConfig qwen4_tuning_get() {
    TuningState & s = state();
    Qwen4TuningConfig c;
    c.verify_share_experts = s.verify_share_experts.load(std::memory_order_relaxed);
    c.verify_cell_reuse = s.verify_cell_reuse.load(std::memory_order_relaxed);
    c.seed_f16 = s.seed_f16.load(std::memory_order_relaxed);
    c.seed_bf16 = s.seed_bf16.load(std::memory_order_relaxed);
    c.seed_threads = s.seed_threads.load(std::memory_order_relaxed);
    return c;
}

void qwen4_tuning_set(const Qwen4TuningConfig & cfg) {
    TuningState & s = state();
    bool changed = false;
    changed |= store_if_changed(s.verify_share_experts,
                                cfg.verify_share_experts ? 1 : 0);
    changed |= store_if_changed(s.verify_cell_reuse,
                                cfg.verify_cell_reuse ? 1 : 0);
    changed |= store_if_changed(s.seed_f16, cfg.seed_f16 ? 1 : 0);
    changed |= store_if_changed(s.seed_bf16, cfg.seed_bf16 ? 1 : 0);
    changed |= store_if_changed(s.seed_threads, clamp_threads(cfg.seed_threads));
    if (changed) s.generation.fetch_add(1, std::memory_order_release);
}

uint32_t qwen4_tuning_generation() {
    return state().generation.load(std::memory_order_acquire);
}

}  // namespace si
