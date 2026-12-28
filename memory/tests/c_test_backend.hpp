// Pure-C si_memory_backend_ops_t wrapper around MockBackend for C++ tests.
#pragma once

#include "mock_backend.hpp"
#include "shallow_infra/memory/abi.h"

namespace si::memory::test {

inline si_memory_backend_ops_t makeCTestOps() {
    si_memory_backend_ops_t o{};
    o.header.struct_size = sizeof(o);
    o.header.abi_version = SI_MEMORY_ABI_VERSION;
    o.user_data = nullptr;  // set to MockBackend* by caller
    o.name = [](void * ud) -> const char * {
        return static_cast<MockBackend *>(ud)->name();
    };
    o.device_alloc = [](void * ud, uint64_t bytes) -> void * {
        if (bytes > 0x7FFFFFFFu) return nullptr;  // guard 32-bit size_t mock
        return static_cast<MockBackend *>(ud)->device_alloc(static_cast<size_t>(bytes));
    };
    o.device_free = [](void * ud, void * ptr, uint64_t bytes) -> int {
        return static_cast<MockBackend *>(ud)->device_free(ptr, static_cast<size_t>(bytes)) ? 0 : 1;
    };
    o.memory_info = [](void * ud, uint64_t * f, uint64_t * t) -> int {
        MemoryInfo mi;
        if (!static_cast<MockBackend *>(ud)->memory_info(&mi)) return 1;
        if (f) *f = mi.free_bytes;
        if (t) *t = mi.total_bytes;
        return 0;
    };
    o.host_alloc = [](void * ud, uint64_t bytes, uint32_t pinned) -> void * {
        return static_cast<MockBackend *>(ud)->host_alloc(static_cast<size_t>(bytes), pinned != 0);
    };
    o.host_free = [](void * ud, void * ptr, uint64_t bytes) -> int {
        return static_cast<MockBackend *>(ud)->host_free(ptr, static_cast<size_t>(bytes)) ? 0 : 1;
    };
    o.h2d = [](void * ud, void * d, const void * s, uint64_t n, void * st) -> int {
        return static_cast<MockBackend *>(ud)->h2d(d, s, static_cast<size_t>(n), st) ? 0 : 1;
    };
    o.d2h = [](void * ud, void * d, const void * s, uint64_t n, void * st) -> int {
        return static_cast<MockBackend *>(ud)->d2h(d, s, static_cast<size_t>(n), st) ? 0 : 1;
    };
    o.d2d = [](void * ud, void * d, const void * s, uint64_t n, void * st) -> int {
        return static_cast<MockBackend *>(ud)->d2d(d, s, static_cast<size_t>(n), st) ? 0 : 1;
    };
    o.memset_device = [](void * ud, void * d, int v, uint64_t n, void * st) -> int {
        return static_cast<MockBackend *>(ud)->memset_device(d, v, static_cast<size_t>(n), st) ? 0 : 1;
    };
    o.stream_create = [](void * ud, uint32_t nb) -> void * {
        return static_cast<MockBackend *>(ud)->stream_create(nb != 0);
    };
    o.stream_destroy = [](void * ud, void * s) -> int {
        return static_cast<MockBackend *>(ud)->stream_destroy(s) ? 0 : 1;
    };
    o.stream_sync = [](void * ud, void * s) -> int {
        return static_cast<MockBackend *>(ud)->stream_sync(s) ? 0 : 1;
    };
    o.stream_wait_event = [](void * ud, void * s, void * e) -> int {
        return static_cast<MockBackend *>(ud)->stream_wait_event(s, e) ? 0 : 1;
    };
    o.device_sync = [](void * ud) -> int {
        return static_cast<MockBackend *>(ud)->device_sync() ? 0 : 1;
    };
    o.event_create = [](void * ud, uint32_t b) -> void * {
        return static_cast<MockBackend *>(ud)->event_create(b != 0);
    };
    o.event_destroy = [](void * ud, void * e) -> int {
        return static_cast<MockBackend *>(ud)->event_destroy(e) ? 0 : 1;
    };
    o.event_record = [](void * ud, void * e, void * s) -> int {
        return static_cast<MockBackend *>(ud)->event_record(e, s) ? 0 : 1;
    };
    o.event_wait = [](void * ud, void * e, void * s) -> int {
        return static_cast<MockBackend *>(ud)->event_wait(e, s) ? 0 : 1;
    };
    o.event_query = [](void * ud, void * e) -> int {
        return static_cast<MockBackend *>(ud)->event_query(e);
    };
    o.event_sync = [](void * ud, void * e) -> int {
        return static_cast<MockBackend *>(ud)->event_sync(e) ? 0 : 1;
    };
    return o;
}

}  // namespace si::memory::test
