// P0-2 throwing-allocator test: inject std::bad_alloc into adapter callbacks
// via global operator new countdown and prove (a) no exception crosses the
// si_vram_backend_ops_t C vtable, (b) strong exception safety: failed
// allocate rolls back HBM lease / host allocation, failed beginCopy destroys
// the event + quiesces the stream, (c) markFenceReady/trackFence are noexcept
// and report failure, (d) no live slots/leases/events/host bytes remain.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
#include "shallow_infra/memory/nexusdb_adapter.hpp"
#include "test_util.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

namespace {
thread_local int g_throw_countdown = -1;  // -1 disarmed; 0 throws next new

void * raw_alloc(size_t n) {
    void * p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void * raw_alloc_aligned(size_t n, std::align_val_t a) {
    const size_t align = static_cast<size_t>(a);
    const size_t sz = ((n ? n : 1) + align - 1) / align * align;
    void * p = std::aligned_alloc(align, sz ? sz : align);
    if (!p) throw std::bad_alloc();
    return p;
}
bool should_throw() {
    if (g_throw_countdown == 0) {
        g_throw_countdown = -1;  // one-shot: disarm before throwing
        return true;
    }
    if (g_throw_countdown > 0) --g_throw_countdown;
    return false;
}
}  // namespace

void * operator new(std::size_t n) {
    if (should_throw()) throw std::bad_alloc();
    return raw_alloc(n);
}
void * operator new[](std::size_t n) {
    if (should_throw()) throw std::bad_alloc();
    return raw_alloc(n);
}
void * operator new(std::size_t n, std::align_val_t a) {
    if (should_throw()) throw std::bad_alloc();
    return raw_alloc_aligned(n, a);
}
void * operator new[](std::size_t n, std::align_val_t a) {
    if (should_throw()) throw std::bad_alloc();
    return raw_alloc_aligned(n, a);
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }
void operator delete(void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void * p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t, std::align_val_t) noexcept { std::free(p); }

using namespace si::memory;
using namespace si::memory::test;

template <typename Fn>
static int armed_call(int k, Fn && fn) {
    g_throw_countdown = k;
    int rc;
    try {
        rc = fn();
    } catch (...) {
        g_throw_countdown = -1;
        return -999;  // exception escaped the C vtable boundary: FAIL
    }
    g_throw_countdown = -1;
    return rc;
}

static void testAllocateRollback() {
    bool saw_adapter_throw = false;
    for (int k = 0; k < 16; ++k) {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const si_vram_backend_ops_t * ops = a.ops();
        const uint32_t leases0 = f.mgr.live_leases();
        uint32_t hbm = 0;
        const uint64_t exc0 = a.callbackExceptions();
        const int rc = armed_call(k, [&] {
            return ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm);
        });
        CHECK(rc != -999);  // no exception crossed the C vtable
        if (rc == 0) {
            CHECK(a.liveSlots() == 1 && a.liveBytes() == 4096);
            CHECK(f.mgr.live_leases() == leases0 + 1);
            CHECK(a.deallocate(SI_VRAM_TIER_HBM, hbm) == 0);
        } else {
            CHECK(rc != -999);
            CHECK(a.liveSlots() == 0 && a.liveBytes() == 0);
            CHECK(f.mgr.live_leases() == leases0);  // lease fully rolled back
            if (a.callbackExceptions() > exc0) saw_adapter_throw = true;
        }
        CHECK(a.shutdown());
        CHECK(f.mgr.live_leases() == leases0);
        CHECK(a.liveSlots() == 0 && f.backend.host_live_bytes == 0);
    }
    CHECK(saw_adapter_throw);  // at least one run hit push_back bad_alloc

    // Host-RAM slot rollback (host_alloc succeeded, slots_.push_back threw)
    bool saw_host_throw = false;
    for (int k = 0; k < 8; ++k) {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const si_vram_backend_ops_t * ops = a.ops();
        uint32_t ram = 0;
        const uint64_t exc0 = a.callbackExceptions();
        const int rc = armed_call(k, [&] {
            return ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 2048, &ram);
        });
        CHECK(rc != -999);
        if (rc == 0) {
            CHECK(a.liveSlots() == 1);
            CHECK(f.backend.host_live_bytes == 2048);
            CHECK(a.deallocate(SI_VRAM_TIER_HOST_RAM, ram) == 0);
        } else {
            CHECK(a.liveSlots() == 0);
            CHECK(f.backend.host_live_bytes == 0);  // host allocation rolled back
            if (a.callbackExceptions() > exc0) saw_host_throw = true;
        }
        CHECK(a.shutdown());
        CHECK(f.backend.host_live_bytes == 0 && f.mgr.live_leases() == 0);
    }
    CHECK(saw_host_throw);
}

static void testBeginCopyRollback() {
    bool saw_adapter_throw = false;
    bool saw_sync_rollback = false;
    for (int k = 0; k < 12; ++k) {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const si_vram_backend_ops_t * ops = a.ops();
        uint32_t hbm = 0, ram = 0;
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HBM, 4096, &hbm) == 0);
        CHECK(ops->allocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, 4096, &ram) == 0);
        si_vram_copy_req_t req{};
        req.src_tier = SI_VRAM_TIER_HBM;
        req.src_slot = hbm;
        req.dst_tier = SI_VRAM_TIER_HOST_RAM;
        req.dst_slot = ram;
        req.bytes = 256;
        uint64_t fence = 0;
        const int sync_before = f.backend.stream_sync_calls;
        const uint64_t copy_before = f.backend.copy_ops;
        const uint64_t exc0 = a.callbackExceptions();
        const int rc = armed_call(k, [&] {
            return ops->begin_copy(ops->user_data, &req, &fence);
        });
        CHECK(rc != -999);
        if (rc == 0) {
            CHECK(fence != 0);
            uint32_t ready = 0;
            CHECK(ops->poll_fence(ops->user_data, fence, &ready) == 0);
            CHECK(ready == 1);
        } else {
            CHECK(fence == 0);
            CHECK(f.backend.events_live == 0);  // event destroyed on rollback
            if (f.backend.copy_ops > copy_before) {
                CHECK(f.backend.stream_sync_calls > sync_before);  // quiesced
                saw_sync_rollback = true;
            }
            if (a.callbackExceptions() > exc0) saw_adapter_throw = true;
            // slots intact and reusable (sync succeeded, not tainted)
            CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HOST_RAM, ram) == 0);
            CHECK(ops->deallocate(ops->user_data, SI_VRAM_TIER_HBM, hbm) == 0);
        }
        CHECK(a.shutdown());
        CHECK(a.liveSlots() == 0 && f.backend.events_live == 0 &&
              f.backend.host_live_bytes == 0 && f.mgr.live_leases() == 0);
    }
    CHECK(saw_adapter_throw);   // at least one hit pending_.push_back bad_alloc
    CHECK(saw_sync_rollback);   // copy already issued => stream quiesced on rollback

    // markFenceReady / trackFence: noexcept + explicit failure on bad_alloc
    {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        const uint64_t exc0 = a.callbackExceptions();
        bool r = true;
        g_throw_countdown = 0;
        try {
            r = a.markFenceReady(77);
        } catch (...) {
            CHECK(false);
        }
        g_throw_countdown = -1;
        CHECK(!r);
        CHECK(a.callbackExceptions() == exc0 + 1);
        CHECK(a.markFenceReady(78));  // unarmed works
        a.shutdown();
    }
    {
        ManagerFixture f;
        CHECK(f.init(1u << 20));
        VramBackendAdapter a;
        std::string err;
        CHECK(a.init(&f.mgr, &f.backend, f.stream, &err) == MemoryStatus::Ok);
        void * tev = f.backend.event_create(false);
        CHECK(tev != nullptr);
        bool r = true;
        g_throw_countdown = 0;
        try {
            r = a.trackFence(99, tev);
        } catch (...) {
            CHECK(false);
        }
        g_throw_countdown = -1;
        CHECK(!r);
        CHECK(a.trackFence(0, tev) == false);
        a.shutdown();
        f.backend.event_destroy(tev);
    }
}

int main() {
    testAllocateRollback();
    testBeginCopyRollback();
    return finishTest("test_vram_adapter_throw");
}
