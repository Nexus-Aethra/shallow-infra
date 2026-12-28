// CPU mock IMemoryBackend for the state-paging POC tests.
//
// Device memory is ordinary aligned host memory; copies are memcpy.  Events
// can be immediate (delay_events == false) or stay pending until completeAll()
// so tests can exercise in-flight double-buffer / fence behaviour.
#pragma once

#include "shallow_infra/memory/backend.hpp"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace si::state_paging::test {

class MockBackend final : public si::memory::IMemoryBackend {
public:
    struct Ev {
        bool ready = false;
        bool recorded = false;
    };

    bool delay_events = false;
    size_t live_bytes = 0;
    size_t peak_bytes = 0;
    int alloc_calls = 0;
    int events_live = 0;
    int event_create_calls = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    uint64_t copy_ops = 0;

    const char * name() const override { return "mock-state-paging"; }

    void * device_alloc(size_t bytes) override {
        ++alloc_calls;
        size_t n = align(bytes);
        void * p = std::aligned_alloc(4096, n);
        if (!p) return nullptr;
        std::memset(p, 0, bytes);
        live_bytes += n;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        return p;
    }
    bool device_free(void * ptr, size_t bytes) override {
        if (!ptr) return false;
        std::free(ptr);
        size_t n = align(bytes);
        live_bytes -= (live_bytes >= n) ? n : live_bytes;
        return true;
    }
    bool memory_info(si::memory::MemoryInfo * out) override {
        if (!out) return false;
        out->total_bytes = 16ull << 30;
        out->free_bytes = out->total_bytes;
        return true;
    }
    void * host_alloc(size_t bytes, bool) override { return std::malloc(bytes); }
    bool host_free(void * ptr, size_t) override {
        std::free(ptr);
        return true;
    }
    bool h2d(void * dst, const void * src, size_t n, void *) override {
        if (!dst || !src) return false;
        std::memcpy(dst, src, n);
        h2d_bytes += n;
        ++copy_ops;
        return true;
    }
    bool d2h(void * dst, const void * src, size_t n, void *) override {
        if (!dst || !src) return false;
        std::memcpy(dst, src, n);
        d2h_bytes += n;
        ++copy_ops;
        return true;
    }
    bool d2d(void * dst, const void * src, size_t n, void *) override {
        if (!dst || !src) return false;
        std::memcpy(dst, src, n);
        ++copy_ops;
        return true;
    }
    bool memset_device(void * dst, int v, size_t n, void *) override {
        if (!dst) return false;
        std::memset(dst, v, n);
        return true;
    }
    void * stream_create(bool) override { return reinterpret_cast<void *>(0x1); }
    bool stream_destroy(void *) override { return true; }
    bool stream_sync(void *) override { return true; }
    bool stream_wait_event(void *, void *) override { return true; }
    bool device_sync() override { return true; }

    void * event_create(bool) override {
        auto * ev = new Ev();
        events_.push_back(ev);
        ++events_live;
        ++event_create_calls;
        return ev;
    }
    bool event_destroy(void * e) override {
        if (!e) return false;
        auto * ev = static_cast<Ev *>(e);
        for (size_t i = 0; i < events_.size(); ++i) {
            if (events_[i] == ev) {
                events_.erase(events_.begin() + static_cast<long>(i));
                delete ev;
                --events_live;
                return true;
            }
        }
        return false;
    }
    bool event_record(void * e, void *) override {
        if (!e) return false;
        auto * ev = static_cast<Ev *>(e);
        ev->recorded = true;
        ev->ready = !delay_events;
        return true;
    }
    bool event_wait(void *, void * e) override {
        return event_sync(e);
    }
    int event_query(void * e) override {
        if (!e) return -1;
        return static_cast<Ev *>(e)->ready ? 1 : 0;
    }
    bool event_sync(void * e) override {
        if (!e) return false;
        static_cast<Ev *>(e)->ready = true;
        return true;
    }

    // Test hook: flip every live event to ready (copy/fence completed).
    void completeAll() {
        for (Ev * ev : events_) ev->ready = true;
    }

private:
    static size_t align(size_t n) { return (n + 4095) / 4096 * 4096; }
    std::vector<Ev *> events_;
};

}  // namespace si::state_paging::test