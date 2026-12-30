#include "../timeline_trace_c.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

int main() {
    // Force a tiny CPU span budget before the lazy singleton is constructed.
    setenv("SI_TIMELINE_MAX_CPU_SPANS", "256", 1);
    const char * p1 = "/tmp/test_timeline_trace_1.json";
    const char * p2 = "/tmp/test_timeline_trace_2.json";
    std::remove(p1);
    std::remove(p2);

    // 1) Default disabled hot-path behavior.
    assert(si_timeline_is_enabled() == 0);
    assert(si_timeline_span_begin("never", "test", 0) == 0);
    si_timeline_span_end();
    si_timeline_token_tick(0);
    assert(si_timeline_is_enabled() == 0);

    // 2) Nested CPU capture across multiple threads (no GPU involved).
    assert(si_timeline_start(p1, 0, 0, 0) == 0);
    assert(si_timeline_is_enabled() == 1);
    si_timeline_name_thread("main-test-thread");

    {
        SiTraceSpan outer("outer", "cat_a", 7);
        assert(si_timeline_is_enabled() == 1);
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
    assert(contains(j1, "\"CPU Threads\""));
    assert(contains(j1, "main-test-thread"));
    assert(contains(j1, "\"outer\""));
    assert(contains(j1, "\"inner\""));
    assert(contains(j1, "\"worker_leaf\""));
    assert(contains(j1, "\"ph\":\"X\""));
    assert(!contains(j1, "\"dropped_cpu\":0,")); // overflow drop counter engaged

    // 3) Overflow protection + restart reuse (manual API).
    assert(si_timeline_start(p2, 0, 0, 0) == 0);
    for (int i = 0; i < 100; ++i) {
        si_timeline_span_begin("reuse_span", "reuse", i);
        si_timeline_span_end();
    }
    si_timeline_stop();
    const std::string j2 = read_file(p2);
    assert(contains(j2, "reuse_span"));

    std::remove(p1);
    std::remove(p2);
    std::fprintf(stderr, "test_timeline_trace: OK\n");
    return 0;
}
