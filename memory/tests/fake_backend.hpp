// CPU-only fake IMemoryBackend for shallow-infra-memory unit tests.
// Device memory is host aligned_alloc; every alloc/free is counted so tests
// can assert "zero physical allocation" and "no leak on shutdown".
#pragma once

#include "shallow_infra/memory/backend.hpp"

#include <cstdlib>
#include <cstring>

namespace si::memory::test {

class FakeBackend final : public IMemoryBackend {
public:
    size_t live_bytes = 0;
    int alloc_calls = 0;
    size_t fail_after_allocations = static_cast<size_t>(-1); // test OOM rollback

    const char * name() const override { return "fake"; }

    void * device_alloc(size_t bytes) override {
        if (live_bytes >= fail_after_allocations) return nullptr;
        ++alloc_calls;
        void * p = std::aligned_alloc(4096, align(bytes));
        if (p != nullptr) {
            std::memset(p, 0, bytes);
            live_bytes += bytes;
        }
        return p;
    }
    bool device_free(void * ptr, size_t bytes) override {
        if (!ptr) return false;
        std::free(ptr);
        live_bytes -= bytes;
        return true;
    }
    bool memory_info(MemoryInfo * out) override {
        if (!out) return false;
        out->total_bytes = 16ull << 30;
        out->free_bytes = out->total_bytes;
        return true;
    }
    void * host_alloc(size_t bytes, bool /*pinned*/) override { return std::malloc(bytes); }
    bool host_free(void * ptr, size_t /*bytes*/) override { std::free(ptr); return true; }
    bool h2d(void *, const void *, size_t, void *) override { return true; }
    bool d2h(void *, const void *, size_t, void *) override { return true; }
    bool d2d(void *, const void *, size_t, void *) override { return true; }
    bool memset_device(void *, int, size_t, void *) override { return true; }
    void * stream_create(bool) override { return reinterpret_cast<void *>(1); }
    bool stream_destroy(void *) override { return true; }
    bool stream_sync(void *) override { return true; }
    bool stream_wait_event(void *, void *) override { return true; }
    bool device_sync() override { return true; }
    void * event_create(bool) override { return reinterpret_cast<void *>(2); }
    bool event_destroy(void *) override { return true; }
    bool event_record(void *, void *) override { return true; }
    bool event_wait(void *, void *) override { return true; }
    int event_query(void *) override { return 1; }
    bool event_sync(void *) override { return true; }

private:
    static size_t align(size_t n) { return (n + 4095) / 4096 * 4096; }
};

} // namespace si::memory::test
