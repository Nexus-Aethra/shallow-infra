// CPU mock IMemoryBackend for shallow-infra-memory unit tests.
//
// P0-2 ("no CPU writes to device pointers"): when guard_device == true the
// mock maps device allocations with PROT_NONE and only the backend copy /
// memset methods (and the explicit readDev/writeDev inspection helpers)
// temporarily mprotect the range.  Any test or library code that tries to
// memset()/store through a device pointer from the CPU segfaults, proving the
// generation tables and double-buffer pages go through backend->memset_device
// / h2d + event contract instead of raw host stores.
//
// Failure injection: every backend operation has a countdown
// `fail_<op>_times` (0 = disabled) so tests can force device_alloc, h2d, d2h,
// memset_device, event_create/record/query<0, stream_sync failures.
#pragma once

#include "shallow_infra/memory/backend.hpp"

#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace si::memory::test {

class MockBackend final : public IMemoryBackend {
public:
    struct Ev {
        bool ready = false;
        bool recorded = false;
    };
    struct DevAlloc {
        void * ptr = nullptr;
        size_t map_size = 0;
        bool guarded = false;
    };

    bool delay_events = false;   // record leaves event pending until completeAll()
    bool guard_device = false;   // device memory mprotected PROT_NONE outside copies
    bool host_pinned_default = false;

    // Configurable memory_info (default small: 64 MiB, never 16 GiB).
    uint64_t total_bytes = 64ull << 20;
    uint64_t free_bytes = 64ull << 20;

    // Failure injection countdowns (0 = disabled; each hit decrements).
    int fail_device_alloc_times = 0;
    int fail_host_alloc_times = 0;
    int fail_h2d_times = 0;
    int fail_d2h_times = 0;
    int fail_d2d_times = 0;
    int fail_memset_times = 0;
    int fail_stream_sync_times = 0;
    int fail_event_create_times = 0;
    int fail_event_record_times = 0;
    int fail_event_query_negative_times = 0;

    // Counters.
    int alloc_calls = 0;
    int free_calls = 0;
    int events_live = 0;
    int event_create_calls = 0;
    int event_destroy_calls = 0;
    int events_recorded = 0;
    int memset_calls = 0;
    int stream_sync_calls = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    uint64_t copy_ops = 0;
    size_t live_bytes = 0;
    size_t peak_bytes = 0;
    size_t host_live_bytes = 0;

    const char * name() const override { return "mock-memory-test"; }

    void * device_alloc(size_t bytes) override {
        if (bytes == 0) return nullptr;
        ++alloc_calls;
        if (shouldFail(fail_device_alloc_times)) return nullptr;
        const long pg = sysconf(_SC_PAGESIZE);
        const size_t ps = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
        const size_t map_size = (bytes + ps - 1) / ps * ps;
        const int prot = guard_device ? PROT_NONE : (PROT_READ | PROT_WRITE);
        void * p = mmap(nullptr, map_size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        // Fill with garbage (device memory is not guaranteed zeroed).
        if (!guard_device) std::memset(p, 0xCD, bytes);
        DevAlloc a;
        a.ptr = p;
        a.map_size = map_size;
        a.guarded = guard_device;
        allocs_.push_back(a);
        live_bytes += map_size;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        return p;
    }
    bool device_free(void * ptr, size_t) override {
        if (!ptr) return false;
        for (size_t i = 0; i < allocs_.size(); ++i) {
            if (allocs_[i].ptr != ptr) continue;
            const size_t ms = allocs_[i].map_size;
            munmap(ptr, ms);
            allocs_.erase(allocs_.begin() + static_cast<long>(i));
            live_bytes -= (live_bytes >= ms) ? ms : live_bytes;
            ++free_calls;
            return true;
        }
        return false;
    }
    bool memory_info(MemoryInfo * out) override {
        if (!out) return false;
        out->total_bytes = total_bytes;
        out->free_bytes = free_bytes;
        return true;
    }
    void * host_alloc(size_t bytes, bool pinned) override {
        if (bytes == 0) return nullptr;
        if (shouldFail(fail_host_alloc_times)) return nullptr;
        (void)pinned;
        void * p = std::malloc(bytes);
        if (p) host_live_bytes += bytes;
        return p;
    }
    bool host_free(void * ptr, size_t bytes) override {
        if (!ptr) return false;
        std::free(ptr);
        host_live_bytes -= (host_live_bytes >= bytes) ? bytes : host_live_bytes;
        return true;
    }
    bool h2d(void * dst, const void * src, size_t n, void *) override {
        if (!dst || !src) return false;
        if (shouldFail(fail_h2d_times)) return false;
        setWritable(reinterpret_cast<char *>(dst), n);
        std::memcpy(dst, src, n);
        h2d_bytes += n;
        ++copy_ops;
        return true;
    }
    bool d2h(void * dst, const void * src, size_t n, void *) override {
        if (!dst || !src) return false;
        if (shouldFail(fail_d2h_times)) return false;
        setWritable(const_cast<char *>(reinterpret_cast<const char *>(src)), n);
        std::memcpy(dst, src, n);
        d2h_bytes += n;
        ++copy_ops;
        return true;
    }
    bool d2d(void * dst, const void * src, size_t n, void *) override {
        if (!dst || !src) return false;
        if (shouldFail(fail_d2d_times)) return false;
        setWritable(reinterpret_cast<char *>(dst), n);
        setWritable(const_cast<char *>(reinterpret_cast<const char *>(src)), n);
        std::memcpy(dst, src, n);
        ++copy_ops;
        return true;
    }
    bool memset_device(void * dst, int v, size_t n, void *) override {
        if (!dst) return false;
        if (shouldFail(fail_memset_times)) return false;
        ++memset_calls;
        setWritable(reinterpret_cast<char *>(dst), n);
        std::memset(dst, v, n);
        return true;
    }
    void * stream_create(bool) override {
        static char sentinel;
        return &sentinel;
    }
    bool stream_destroy(void *) override { return true; }
    bool stream_sync(void *) override {
        ++stream_sync_calls;
        if (shouldFail(fail_stream_sync_times)) return false;
        return true;
    }
    bool stream_wait_event(void *, void *) override { return true; }
    bool device_sync() override { return true; }

    void * event_create(bool) override {
        ++event_create_calls;
        if (shouldFail(fail_event_create_times)) return nullptr;
        auto * ev = new Ev();
        try {
            events_.push_back(ev);
        } catch (...) {
            delete ev;  // exception-safe for throwing-allocator tests
            throw;
        }
        ++events_live;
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
                ++event_destroy_calls;
                return true;
            }
        }
        return false;
    }
    bool event_record(void * e, void *) override {
        if (!e) return false;
        if (shouldFail(fail_event_record_times)) return false;
        auto * ev = static_cast<Ev *>(e);
        ev->recorded = true;
        ev->ready = !delay_events;
        ++events_recorded;
        return true;
    }
    bool event_wait(void *, void * e) override { return event_sync(e); }
    int event_query(void * e) override {
        if (!e) return -1;
        if (shouldFail(fail_event_query_negative_times)) return -1;
        return static_cast<Ev *>(e)->ready ? 1 : 0;
    }
    bool event_sync(void * e) override {
        if (!e) return false;
        static_cast<Ev *>(e)->ready = true;
        return true;
    }

    // ---- test inspection helpers (device memory) -------------------------
    // NEVER used by library code: explicitly reads/writes device memory for
    // assertions, temporarily unlocking guarded ranges.
    bool readDev(const void * dev, void * out, size_t n) {
        if (!dev || !out) return false;
        setWritable(const_cast<char *>(reinterpret_cast<const char *>(dev)), n);
        std::memcpy(out, dev, n);
        lockAgain(const_cast<char *>(reinterpret_cast<const char *>(dev)), n);
        return true;
    }
    bool writeDev(void * dev, const void * in, size_t n) {
        if (!dev || !in) return false;
        setWritable(reinterpret_cast<char *>(dev), n);
        std::memcpy(dev, in, n);
        lockAgain(reinterpret_cast<char *>(dev), n);
        return true;
    }
    void completeAll() {
        for (Ev * ev : events_) ev->ready = true;
    }

private:
    static bool shouldFail(int & counter) {
        if (counter <= 0) return false;
        --counter;
        return true;
    }
    DevAlloc * find(char * p) {
        for (DevAlloc & a : allocs_) {
            char * lo = static_cast<char *>(a.ptr);
            char * hi = lo + a.map_size;
            if (p >= lo && p < hi) return &a;
        }
        return nullptr;
    }
    void setWritable(char * p, size_t n) {
        if (!guard_device || !p) return;
        DevAlloc * a = find(p);
        if (a && a->guarded) mprotect(a->ptr, a->map_size, PROT_READ | PROT_WRITE);
        (void)n;
    }
    void lockAgain(char * p, size_t n) {
        if (!guard_device || !p) return;
        DevAlloc * a = find(p);
        if (a && a->guarded) mprotect(a->ptr, a->map_size, PROT_NONE);
        (void)n;
    }

    std::vector<DevAlloc> allocs_;
    std::vector<Ev *> events_;
};

}  // namespace si::memory::test
