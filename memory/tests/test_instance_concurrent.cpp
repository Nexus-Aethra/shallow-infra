// P1-1 concurrency / TSan test: hammer the C ABI instance lifecycle
// (create/get/live_handles/destroy) from multiple threads.  Specifically
// stresses the create/destroy TOCTOU window: a destroy must not reset a
// brand-new CBackend created concurrently right after destroy() released the
// instance.  Run both plain and with -fsanitize=thread.
#include "shallow_infra/memory/c_api.h"
#include "c_test_backend.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using namespace si::memory;
using namespace si::memory::test;

int main() {
    MockBackend backend;
    backend.total_bytes = 64ull << 20;
    backend.free_bytes = 64ull << 20;
    si_memory_backend_ops_t ops = makeCTestOps();
    ops.user_data = &backend;
    if (ops.header.struct_size == 0) return 2;
    si_memory_instance_desc_t desc{};
    si_memory_fill_header(&desc.header, sizeof(desc));
    desc.backend_ops = &ops;
    desc.hbm_budget_bytes = 1u << 20;

    std::atomic<int> failures{0};
    std::atomic<int> created{0};
    std::atomic<int> already{0};
    std::atomic<int> destroyed{0};
    std::atomic<int> noinst{0};
    std::atomic<int> same_token{0};

    constexpr int kThreads = 4;
    constexpr int kIters = 400;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                if ((t + i) % 2 == 0) {
                    si_memory_instance_t * tok = nullptr;
                    const si_memory_status_t st = si_memory_instance_create(&desc, &tok);
                    if (st == SI_MEMORY_OK) {
                        if (!tok) ++failures;
                        ++created;
                        si_memory_instance_t * got = nullptr;
                        const si_memory_status_t gs = si_memory_instance_get(&got);
                        if (gs == SI_MEMORY_OK) {
                            if (got == tok) ++same_token;
                            uint32_t live = 99;
                            const si_memory_status_t ls =
                                si_memory_instance_live_handles(tok, &live);
                            if (ls != SI_MEMORY_OK || live != 0) ++failures;
                        } else if (gs != SI_MEMORY_ERR_NO_INSTANCE) {
                            ++failures;
                        }
                    } else if (st == SI_MEMORY_ERR_ALREADY_EXISTS) {
                        ++already;
                    } else {
                        ++failures;
                    }
                } else {
                    si_memory_instance_t * tok = nullptr;
                    const si_memory_status_t gs = si_memory_instance_get(&tok);
                    if (gs == SI_MEMORY_OK) {
                        const si_memory_status_t ds = si_memory_instance_destroy(tok);
                        if (ds == SI_MEMORY_OK) ++destroyed;
                        else if (ds != SI_MEMORY_ERR_NO_INSTANCE &&
                                 ds != SI_MEMORY_ERR_INVALID_ARGUMENT &&
                                 ds != SI_MEMORY_ERR_BUSY)
                            ++failures;
                    } else if (gs == SI_MEMORY_ERR_NO_INSTANCE) {
                        ++noinst;
                    } else {
                        ++failures;
                    }
                }
                if ((i & 7) == 0) std::this_thread::yield();
            }
        });
    }
    for (auto & th : threads) th.join();

    // Drain any surviving instance, then verify the singleton still works.
    for (;;) {
        si_memory_instance_t * tok = nullptr;
        if (si_memory_instance_get(&tok) != SI_MEMORY_OK) break;
        const si_memory_status_t st = si_memory_instance_destroy(tok);
        if (st != SI_MEMORY_OK) {
            std::fprintf(stderr, "final drain destroy failed: %d\n", (int)st);
            ++failures;
            break;
        }
    }
    si_memory_instance_t * tok = nullptr;
    if (si_memory_instance_create(&desc, &tok) != SI_MEMORY_OK) ++failures;
    si_memory_instance_t * got = nullptr;
    if (si_memory_instance_get(&got) != SI_MEMORY_OK || got != tok) ++failures;
    if (si_memory_instance_destroy(tok) != SI_MEMORY_OK) ++failures;
    if (backend.free_calls < 1) ++failures;

    if (failures.load() == 0) {
        std::printf("test_instance_concurrent: OK (created=%d already=%d destroyed=%d "
                    "noinst=%d same_token=%d)\n",
                    created.load(), already.load(), destroyed.load(), noinst.load(),
                    same_token.load());
        return 0;
    }
    std::fprintf(stderr, "test_instance_concurrent: FAILED failures=%d\n",
                 failures.load());
    return 1;
}
