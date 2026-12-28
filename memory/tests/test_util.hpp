// Shared test helpers: CHECK macro + a VramManager fixture backed by
// MockBackend with one Arena pool 0 ("device_arena").
#pragma once

#include "mock_backend.hpp"
#include "shallow_infra/memory/vram_manager.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace si::memory::test {

inline int & checkFailures() {
    static int failures = 0;
    return failures;
}
inline int & checkCount() {
    static int checks = 0;
    return checks;
}

#define CHECK(cond)                                                        \
    do {                                                                   \
        ++::si::memory::test::checkCount();                                \
        if (!(cond)) {                                                     \
            ++::si::memory::test::checkFailures();                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,   \
                         #cond);                                           \
        }                                                                  \
    } while (0)

#define CHECK_EQ(a, b) CHECK((a) == (b))

inline int finishTest(const char * name) {
    const int f = checkFailures();
    if (f == 0) {
        std::printf("%s: OK (%d checks)\n", name, checkCount());
        return 0;
    }
    std::printf("%s: FAILED (%d failures / %d checks)\n", name, f, checkCount());
    return 1;
}

// Owns MockBackend then VramManager (manager must die before backend).
class ManagerFixture {
public:
    MockBackend backend;
    VramManager mgr;
    void * stream = nullptr;
    bool ready = false;

    ManagerFixture() = default;
    ~ManagerFixture() {
        if (ready) mgr.shutdown();
    }

    bool init(size_t pool_bytes = 4u << 20, bool guard = false) {
        backend.guard_device = guard;
        backend.total_bytes = std::max<uint64_t>(backend.total_bytes,
                                                 pool_bytes * 4);
        backend.free_bytes = backend.total_bytes;
        stream = backend.stream_create(true);
        if (!stream) return false;
        BudgetPlan plan;
        plan.usable_bytes = pool_bytes;
        plan.reserve_bytes = 0;
        PoolSpec p;
        p.name = "device_arena";
        p.purpose = Purpose::KVCachePages;
        p.kind = PoolKind::Arena;
        p.bytes = pool_bytes;
        p.alignment = 256;
        plan.pools.push_back(p);
        std::string err;
        if (!mgr.init(plan, &backend, &err)) {
            std::fprintf(stderr, "ManagerFixture init failed: %s\n", err.c_str());
            return false;
        }
        ready = true;
        return true;
    }
};

}  // namespace si::memory::test
