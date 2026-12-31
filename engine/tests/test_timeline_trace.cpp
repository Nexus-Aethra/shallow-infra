#include "../runtime/timeline_trace_c.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static std::string read_file(const std::string & p) {
    std::ifstream f(p.c_str());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

// ---- Fake HIP events + fake backend hook registry (exported via -rdynamic) ----
namespace {
struct FakeEvent { std::atomic<uint64_t> seq{0}; };
std::atomic<uint64_t> g_fake_seq{1};
std::atomic<uint64_t> g_fake_rec_calls{0};

using FakeGpuBeginFn = void * (*)(const char *, const char *, void *);
using FakeGpuEndFn = void (*)(void *);
FakeGpuBeginFn g_fake_begin = nullptr;
FakeGpuEndFn g_fake_end = nullptr;
std::atomic<int> g_fake_mode{0};
std::atomic<int> g_stress_run{0};
} // namespace

extern "C" {

int hipEventCreateWithFlags(void ** out, unsigned int) {
    if (!out) return 1;
    *out = static_cast<void *>(new FakeEvent());
    return 0;
}

int hipEventRecord(void * ev, void *) {
    if (!ev) return 1;
    static_cast<FakeEvent *>(ev)->seq.store(g_fake_seq.fetch_add(1, std::memory_order_relaxed),
                                            std::memory_order_relaxed);
    // Occasionally stall inside record to widen preemption windows for stress.
    const uint64_t c = g_fake_rec_calls.fetch_add(1, std::memory_order_relaxed);
    if ((c % 101) == 7) std::this_thread::sleep_for(std::chrono::microseconds(80));
    return 0;
}

int hipEventSynchronize(void * ev) {
    return ev ? 0 : 1;
}

int hipEventElapsedTime(float * ms, void * a, void * b) {
    if (!ms || !a || !b) return 1;
    const uint64_t sa = static_cast<FakeEvent *>(a)->seq.load(std::memory_order_relaxed);
    const uint64_t sb = static_cast<FakeEvent *>(b)->seq.load(std::memory_order_relaxed);
    *ms = static_cast<float>(sb >= sa ? (sb - sa) * 0.002 : 0.001);
    return 0;
}

void si_hip_gfx906_trace_set_hooks(FakeGpuBeginFn b, FakeGpuEndFn e) {
    g_fake_begin = b;
    g_fake_end = e;
}

void si_hip_gfx906_trace_set_mode(int mode) {
    g_fake_mode.store(mode, std::memory_order_release);
}

} // extern "C"

int main() {
    // Force a tiny CPU span budget before the lazy singleton is constructed.
    setenv("SI_TIMELINE_MAX_CPU_SPANS", "256", 1);
    const char * p1 = "/tmp/test_timeline_trace_1.json";
    const char * p2 = "/tmp/test_timeline_trace_2.json";
    const char * p3 = "/tmp/test_timeline_trace_3.json";
    std::remove(p1);
    std::remove(p2);
    std::remove(p3);

    // 1) Default disabled hot-path behavior.
    assert(si_timeline_is_enabled() == 0);
    assert(si_timeline_span_begin("never", "test", 0) == 0);
    si_timeline_span_end();
    si_timeline_token_tick(0);
    assert(si_timeline_is_enabled() == 0);

    // 2) Nested CPU capture across multiple threads; exact overflow counting.
    // Closed spans = outer/inner (2) + 4 threads * 80 * 2 (640) = 642 exact.
    // Budget = 256 -> kept = 256, dropped = 642 - 256 = 386 (not doubled).
    assert(si_timeline_start(p1, 0, 0, 0) == 0);
    assert(si_timeline_is_enabled() == 1);
    si_timeline_name_thread("main-test-thread");

    {
        SiTraceSpan outer("outer", "cat_a", 7);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        {
            SiTraceSpan inner("inner", "cat_b", 9);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t) {
        pool.emplace_back([t]() {
            si_timeline_name_thread("worker-test-thread");
            for (int i = 0; i < 80; ++i) {
                SiTraceSpan a("worker_span", "worker", t);
                SiTraceSpan b("worker_leaf", "worker", i);
            }
        });
    }
    for (auto & th : pool) th.join();
    si_timeline_stop();
    assert(si_timeline_is_enabled() == 0);
    si_timeline_stop(); // idempotent

    const std::string j1 = read_file(p1);
    assert(!j1.empty());
    assert(contains(j1, "\"process_name\""));
    assert(contains(j1, "main-test-thread"));
    assert(contains(j1, "\"outer\""));
    assert(contains(j1, "\"inner\""));
    assert(contains(j1, "\"worker_leaf\""));
    assert(contains(j1, "\"ph\":\"X\""));
    assert(contains(j1, "\"cpu_spans\":256"));
    assert(contains(j1, "\"dropped_cpu\":386"));

    // 3) endNow() idempotency + restart reuse within budget (101 exact spans).
    assert(si_timeline_start(p2, 0, 0, 0) == 0);
    {
        SiTraceSpan e0("early_end_once", "reuse", 0);
        e0.endNow();
        e0.endNow(); // second call must be a no-op
    }
    for (int i = 0; i < 100; ++i) {
        assert(si_timeline_span_begin("reuse_span", "reuse", i) == 1);
        si_timeline_span_end();
    }
    si_timeline_stop();
    const std::string j2 = read_file(p2);
    assert(contains(j2, "early_end_once"));
    assert(contains(j2, "\"cpu_spans\":101"));
    assert(contains(j2, "\"dropped_cpu\":0,"));

    // 4) Cross-generation stop/start: old-gen outer span still open must not
    //    clobber new-gen inner span stack entry (strict LIFO, never clear()).
    assert(si_timeline_start(p3, 0, 0, 0) == 0);
    SiTraceSpan * old_outer = new SiTraceSpan("old_gen_outer", "cross", 1);
    si_timeline_stop(); // bumps generation while old_outer still open
    assert(si_timeline_start(p3, 0, 0, 0) == 0);
    { SiTraceSpan new_inner("new_gen_inner", "cross", 2); } // RAII unwinds LIFO
    old_outer->endNow();
    delete old_outer;
    si_timeline_stop();
    const std::string j3 = read_file(p3);
    assert(contains(j3, "\"new_gen_inner\""));
    assert(!contains(j3, "\"name\":\"old_gen_outer\""));
    assert(!contains(j3, ",\n]")); // never emit trailing comma before array close
    // Empty capture (0 spans) must also produce strictly valid JSON (no trailing comma).
    assert(si_timeline_start(p3, 0, 0, 0) == 0);
    si_timeline_stop();
    const std::string je = read_file(p3);
    assert(!je.empty() && contains(je, "\"otherData\"") && !contains(je, ",\n]"));
    std::remove(p3);

    // 5) Multi-threaded mock GPU hook begin/end storm concurrent with repeated
    //    start/stop cycles (exercises pair-held inflight refs, slot done release/
    //    acquire publication, event pool reuse, and cross-generation isolation).
    si_timeline_register_stream(reinterpret_cast<void *>(0x1001), "GPU compute_stream");
    si_timeline_register_stream(reinterpret_cast<void *>(0x1002), "GPU copy_stream");
    g_stress_run.store(1, std::memory_order_release);
    std::vector<std::thread> gpu_threads;
    for (int t = 0; t < 4; ++t) {
        gpu_threads.emplace_back([t]() {
            std::mt19937 rng(static_cast<unsigned>(1000 + t));
            void * streams[3] = {reinterpret_cast<void *>(0x1001),
                                 reinterpret_cast<void *>(0x1002),
                                 reinterpret_cast<void *>(0x2003)};
            while (g_stress_run.load(std::memory_order_acquire)) {
                const int m = g_fake_mode.load(std::memory_order_acquire);
                void * h = nullptr;
                if (m && g_fake_begin) {
                    h = g_fake_begin("gpu_kernel", "fake_stress_kernel", streams[rng() % 3]);
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 35));
                    if (g_fake_end) g_fake_end(h); // unconditional like wrapper
                } else {
                    { SiTraceSpan cs("cpu_storm_leaf", "stress"); }
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 20));
                }
            }
        });
    }
    const char * ps = "/tmp/test_timeline_stress.json";
    std::remove(ps);
    size_t max_gpu_seen = 0;
    for (int cycle = 0; cycle < 30; ++cycle) {
        assert(si_timeline_start(ps, 0, 1, 1) == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        si_timeline_stop();
        const std::string js = read_file(ps);
        assert(!js.empty() && js.front() == '{' && contains(js, "\"otherData\""));
        const std::string key = "\"gpu_spans\":";
        size_t kp = js.find(key);
        assert(kp != std::string::npos);
        const size_t gn = std::strtoull(js.c_str() + kp + key.size(), nullptr, 10);
        if (gn > max_gpu_seen) max_gpu_seen = gn;
    }
    g_stress_run.store(0, std::memory_order_release);
    for (auto & th : gpu_threads) th.join();
    assert(g_fake_mode.load() == 0);
    // Keep last stress JSON on disk for external json.load syntax verification.
    std::fprintf(stderr, "test_timeline_trace: OK (max_gpu_spans_per_cycle=%zu)\n", max_gpu_seen);
    assert(max_gpu_seen > 0);
    std::remove(p1);
    std::remove(p2);
    return 0;
}
