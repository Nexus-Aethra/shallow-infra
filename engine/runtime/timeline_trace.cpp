#include "runtime/timeline_trace_c.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kMaxThreads = 128;
constexpr int kMaxStreams = 64;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Minimal HIP runtime ABI resolved via dlsym so this TU compiles/links on CPU
// test hosts without ROCm and has zero link-time impact on mock backends.
struct HipFns {
    using CreateFn = int (*)(void **, unsigned int);
    using RecFn = int (*)(void *, void *);
    using ElapsedFn = int (*)(float *, void *, void *);
    using SyncFn = int (*)(void *);
    CreateFn create = nullptr;
    RecFn record = nullptr;
    ElapsedFn elapsed = nullptr;
    SyncFn sync = nullptr;
    bool loaded = false;

    void load() {
        if (loaded) return;
        loaded = true;
        create = reinterpret_cast<CreateFn>(dlsym(RTLD_DEFAULT, "hipEventCreateWithFlags"));
        record = reinterpret_cast<RecFn>(dlsym(RTLD_DEFAULT, "hipEventRecord"));
        elapsed = reinterpret_cast<ElapsedFn>(dlsym(RTLD_DEFAULT, "hipEventElapsedTime"));
        sync = reinterpret_cast<SyncFn>(dlsym(RTLD_DEFAULT, "hipEventSynchronize"));
    }
    bool ok() const { return create && record && elapsed && sync; }
};

struct OpenSpan {
    const char * name;
    const char * cat;
    int arg;
    double ts_ms;
    int tid;
    uint64_t gen;
};

struct TlsState {
    std::vector<OpenSpan> stack;
    int tid = -1;
    TlsState() { stack.reserve(64); }
};
static thread_local TlsState tls;

struct CpuSpanRec {
    const char * name;
    const char * cat;
    int tid;
    int arg;
    double ts_ms;
    double dur_ms;
};

struct GpuSpanRec {
    // State machine: 0 = slot claimed / begin in progress (never emitted),
    //                2 = end_cb finished recording e1 and published slot.
    // All non-atomic fields of the slot are written by begin (then program order
    // on the wrapper thread into end_cb) before end_cb release-stores done=2;
    // stopLocked reads fields only after acquire-loading done==2 (TSan-safe).
    std::atomic<int> done{0};
    void * stream = nullptr;
    const char * name = nullptr;
    const char * cat = nullptr;
    double enq_ms = 0.0;
    int cpu_tid = -1;
    int str_tid = 0;
    uint64_t gen = 0;
    // ev0 / ev1 live in the preallocated cached_events vector at 2*i, 2*i+1
};

struct ThreadInfo {
    std::thread::id sys_id;
    std::string label;
};

struct StreamInfo {
    void * ptr = nullptr;
    char label[64] = {};
};

using GpuSpanBeginCb = void * (*)(const char *, const char *, void *);
using GpuSpanEndCb = void (*)(void *);
using SetBackendHooksFn = void (*)(GpuSpanBeginCb, GpuSpanEndCb);
using SetBackendModeFn = void (*)(int);

static void * gpu_span_begin_cb(const char * cat, const char * name, void * stream);
static void gpu_span_end_cb(void * handle);

struct Tracer {
    std::mutex ctrl_mu;
    std::mutex reg_mu;

    std::atomic<int> enabled{0};
    std::atomic<uint64_t> gen{1};
    std::atomic<int> inflight{0};

    // Hot-path buffers (allocated only while enabled; freed/kept on stop safely).
    std::unique_ptr<CpuSpanRec[]> cpu_buf;
    std::unique_ptr<GpuSpanRec[]> gpu_buf;
    size_t max_cpu = 1000000;
    size_t max_gpu = 24000;
    std::atomic<size_t> cpu_used{0};
    std::atomic<size_t> gpu_used{0};
    std::atomic<size_t> drop_cpu{0};
    std::atomic<size_t> drop_gpu{0};

    // Cached HIP event pool reused across start/stop cycles.
    std::vector<void *> cached_events;
    void * anchor0 = nullptr;
    void * anchor1 = nullptr;
    bool anchor_ready = false;
    double h0_ms = 0.0, h1_ms = 0.0;
    void * anchor_stream = nullptr;

    HipFns hip;

    // Thread & stream registries (lookup lock-free on cached thread_local tid;
    // stream array appended before count release-store).
    ThreadInfo threads[kMaxThreads];
    std::atomic<int> n_threads{0};
    StreamInfo streams[kMaxStreams];
    std::atomic<int> n_streams{0};

    // Configuration & auto trigger state.
    bool armed = false;
    std::atomic<int> armed_flag{0};
    std::string out_path;
    int arm_start_pos = 0;
    int cfg_tokens = 12;
    int cfg_gpu_kernels = 1;
    int cfg_gpu_copies = 1;
    bool auto_stop = false;
    int auto_tokens_target = 0;
    std::atomic<int> ticks_since_start{0};

    SetBackendHooksFn backend_set_hooks = nullptr;
    SetBackendModeFn backend_set_mode = nullptr;
    bool hooks_registered = false;
    bool hooks_lookup_done = false;

    Tracer() {
        hip.load();
        const char * env_path = std::getenv("SI_TIMELINE_TRACE");
        if (env_path && *env_path && std::strcmp(env_path, "0") != 0) {
            out_path = env_path;
            arm_start_pos = envInt("SI_TIMELINE_START_POS", 0);
            cfg_tokens = envInt("SI_TIMELINE_TOKENS", 12);
            cfg_gpu_kernels = envInt("SI_TIMELINE_GPU_KERNELS", 1);
            cfg_gpu_copies = envInt("SI_TIMELINE_GPU_COPIES", 1);
            armed = true;
            armed_flag.store(1, std::memory_order_release);
        }
        size_t mc = envSize("SI_TIMELINE_MAX_CPU_SPANS", 1000000);
        size_t mg = envSize("SI_TIMELINE_MAX_GPU_SPANS", 24000);
        max_cpu = std::min<size_t>(mc, 5000000);
        max_gpu = std::min<size_t>(mg, 200000);
    }

    static size_t envSize(const char * k, size_t def) {
        const char * v = std::getenv(k);
        if (!v || !*v) return def;
        long long n = std::atoll(v);
        return n > 0 ? static_cast<size_t>(n) : def;
    }
    static int envInt(const char * k, int def) {
        const char * v = std::getenv(k);
        return (v && *v) ? std::atoi(v) : def;
    }

    static Tracer & inst() {
        // Intentionally leaked singleton to avoid static-destruction order
        // issues with backend/core teardown.
        static Tracer * p = new Tracer();
        return *p;
    }

    int currentThreadId(const char * default_label) {
        if (tls.tid >= 0 && tls.tid < n_threads.load(std::memory_order_acquire))
            return tls.tid;
        int idx = -1;
        {
            std::lock_guard<std::mutex> lk(reg_mu);
            // Re-scan for this thread (handles recycled thread ids safely enough
            // by assigning a fresh slot if none matches).
            for (int i = 0; i < n_threads.load(); ++i) {
                if (threads[i].sys_id == std::this_thread::get_id()) { idx = i; break; }
            }
            if (idx < 0 && n_threads.load() < kMaxThreads) {
                idx = n_threads.load();
                threads[idx].sys_id = std::this_thread::get_id();
                char buf[64];
                std::snprintf(buf, sizeof(buf), "CPU thread %d", idx);
                threads[idx].label = default_label ? default_label : buf;
                n_threads.store(idx + 1, std::memory_order_release);
            }
        }
        tls.tid = idx;
        return idx;
    }

    void nameCurrentThread(const char * label) {
        int idx = currentThreadId("CPU thread");
        if (idx < 0 || !label) return;
        std::lock_guard<std::mutex> lk(reg_mu);
        threads[idx].label = label;
    }

    void registerStream(void * stream, const char * label) {
        if (!stream || !label) return;
        const int n = n_streams.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i) {
            if (streams[i].ptr == stream) {
                if (label && *label) {
                    std::lock_guard<std::mutex> lk(reg_mu);
                    std::strncpy(streams[i].label, label, sizeof(streams[i].label) - 1);
                    streams[i].label[sizeof(streams[i].label) - 1] = 0;
                }
                return;
            }
        }
        std::lock_guard<std::mutex> lk(reg_mu);
        for (int i = 0; i < n_streams.load(); ++i)
            if (streams[i].ptr == stream) return;
        const int cur = n_streams.load();
        if (cur >= kMaxStreams) return;
        streams[cur].ptr = stream;
        std::strncpy(streams[cur].label, label, sizeof(streams[cur].label) - 1);
        streams[cur].label[sizeof(streams[cur].label) - 1] = 0;
        n_streams.store(cur + 1, std::memory_order_release);
    }

    int streamTrackId(void * stream) {
        const int n = n_streams.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i)
            if (streams[i].ptr == stream) return i;
        std::lock_guard<std::mutex> lk(reg_mu);
        for (int i = 0; i < n_streams.load(); ++i)
            if (streams[i].ptr == stream) return i;
        const int cur = n_streams.load();
        if (cur >= kMaxStreams) return 0;
        streams[cur].ptr = stream;
        std::snprintf(streams[cur].label, sizeof(streams[cur].label),
                      "GPU stream %p", stream);
        n_streams.store(cur + 1, std::memory_order_release);
        return cur;
    }

    int findComputeStreamIndex() {
        const int n = n_streams.load(std::memory_order_acquire);
        for (int i = 0; i < n; ++i) {
            if (std::strstr(streams[i].label, "compute_stream")) return i;
        }
        return n > 0 ? 0 : -1;
    }

    bool initAnchor(void * stream) {
        if (!hip.ok() || !stream) return false;
        if (!anchor0) {
            if (hip.create(&anchor0, 0) != 0 || hip.create(&anchor1, 0) != 0)
                return false;
        }
        if (hip.record(anchor0, stream) != 0) return false;
        if (hip.sync(anchor0) != 0) return false;
        h0_ms = now_ms();
        anchor_stream = stream;
        anchor_ready = true;
        return true;
    }

    bool ensureEventPoolLocked(size_t pairs_needed) {
        if (!hip.ok()) return pairs_needed == 0;
        const size_t need = pairs_needed * 2;
        while (cached_events.size() < need) {
            void * ev = nullptr;
            if (hip.create(&ev, 0) != 0 || !ev) return false;
            cached_events.push_back(ev);
        }
        return true;
    }

    void lookupBackendHooksLocked() {
        if (hooks_lookup_done) return;
        hooks_lookup_done = true;
        void * bh = dlopen("libclevis_shallow_infra_backend_mi50.so", RTLD_NOW | RTLD_NOLOAD);
        if (!bh) bh = dlopen("libshallow_infra_hip_gfx906.so", RTLD_NOW | RTLD_NOLOAD);
        if (bh) {
            backend_set_hooks = reinterpret_cast<SetBackendHooksFn>(
                dlsym(bh, "si_hip_gfx906_trace_set_hooks"));
            backend_set_mode = reinterpret_cast<SetBackendModeFn>(
                dlsym(bh, "si_hip_gfx906_trace_set_mode"));
        }
        // Fallback to globally exported symbols (also used by mock-hook unit test).
        if (!backend_set_hooks)
            backend_set_hooks = reinterpret_cast<SetBackendHooksFn>(
                dlsym(RTLD_DEFAULT, "si_hip_gfx906_trace_set_hooks"));
        if (!backend_set_mode)
            backend_set_mode = reinterpret_cast<SetBackendModeFn>(
                dlsym(RTLD_DEFAULT, "si_hip_gfx906_trace_set_mode"));
    }

    void setBackendModeLocked(int mask) {
        lookupBackendHooksLocked();
        if (!hooks_registered && backend_set_hooks) {
            backend_set_hooks(&gpu_span_begin_cb, &gpu_span_end_cb);
            hooks_registered = true;
        }
        if (backend_set_mode) backend_set_mode(mask);
    }

    int startLocked(const std::string & path, int tokens, int gk, int gc) {
        if (enabled.load(std::memory_order_relaxed)) return 0; // already on
        out_path = path.empty() ? "/tmp/shallow_infra_timeline.json" : path;
        cpu_used.store(0, std::memory_order_relaxed);
        gpu_used.store(0, std::memory_order_relaxed);
        drop_cpu.store(0, std::memory_order_relaxed);
        drop_gpu.store(0, std::memory_order_relaxed);
        ticks_since_start.store(0, std::memory_order_relaxed);

        hip.load();
        if (!cpu_buf) cpu_buf.reset(new CpuSpanRec[max_cpu]());
        if (!gpu_buf) gpu_buf.reset(new GpuSpanRec[max_gpu]());
        anchor_ready = false;

        const int mask = (gk ? 1 : 0) | (gc ? 2 : 0);
        if (mask != 0 && hip.ok()) {
            if (!ensureEventPoolLocked(max_gpu)) {
                std::fprintf(stderr, "[timeline] failed to allocate HIP event pool\n");
                return -2;
            }
        }
        const int si = findComputeStreamIndex();
        if (mask != 0 && hip.ok() && si >= 0) {
            initAnchor(streams[si].ptr);
        }

        setBackendModeLocked(mask);
        gen.fetch_add(1, std::memory_order_relaxed);
        enabled.store(1, std::memory_order_release);
        armed = false;
        armed_flag.store(0, std::memory_order_release);

        auto_stop = (tokens > 0);
        auto_tokens_target = tokens;
        std::fprintf(stderr, "[timeline] capture started -> %s (tokens=%d, gpu_kernels=%d, gpu_copies=%d, max_gpu_spans=%zu)\n",
                     out_path.c_str(), tokens, gk, gc, max_gpu);
        std::fflush(stderr);
        return 0;
    }

    static std::string jsonEsc(const std::string & s) {
        std::string o;
        for (char c : s) {
            if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
            else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
            else o.push_back(c);
        }
        return o;
    }

    void stopLocked() {
        if (!enabled.load(std::memory_order_relaxed)) return;
        // 1) Stop backend wrappers from issuing new begin callbacks first.
        setBackendModeLocked(0);
        // 2) seq_cst RMW pairs with begin's seq_cst inflight fetch_add + seq_cst
        //    enabled load: any begin that passed enabled==1 is guaranteed to have
        //    its inflight reference visible to the loop below.
        enabled.exchange(0, std::memory_order_seq_cst);
        gen.fetch_add(1, std::memory_order_acq_rel);
        auto_stop = false;
        armed = false;
        armed_flag.store(0, std::memory_order_release);

        // Each non-null handle returned by gpu_span_begin_cb holds one inflight
        // reference until its matching gpu_span_end_cb finishes writing the slot.
        // CPU spans hold an inflight reference while touching cpu_buf.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (inflight.load(std::memory_order_seq_cst) > 0 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }

        const size_t n_cpu_raw = cpu_used.load(std::memory_order_relaxed);
        const size_t n_gpu_raw = gpu_used.load(std::memory_order_relaxed);
        const size_t n_cpu = std::min(n_cpu_raw, max_cpu);
        const size_t n_gpu = std::min(n_gpu_raw, max_gpu);
        // Overflow spans increment both *_used and drop_* once, so drop_* alone
        // is the exact dropped count (never add n_raw - max a second time).
        const size_t drop_c = drop_cpu.load(std::memory_order_relaxed);
        const size_t drop_g = drop_gpu.load(std::memory_order_relaxed);

        double scale = 1.0;
        if (n_gpu > 0 && anchor_ready && hip.ok() && anchor_stream) {
            // Drain traced streams via their last completed end event (no global
            // sync; only streams we actually touched).
            std::vector<std::pair<void *, void *>> last_ev_by_stream;
            for (size_t i = 0; i < n_gpu; ++i) {
                GpuSpanRec & g = gpu_buf[i];
                if (g.done.load(std::memory_order_acquire) != 2) continue;
                bool found = false;
                for (auto & kv : last_ev_by_stream) {
                    if (kv.first == g.stream) { kv.second = cached_events[2 * i + 1]; found = true; break; }
                }
                if (!found) last_ev_by_stream.emplace_back(g.stream, cached_events[2 * i + 1]);
            }
            for (const auto & kv : last_ev_by_stream)
                if (kv.second) (void)hip.sync(kv.second);

            if (hip.record(anchor1, anchor_stream) == 0 && hip.sync(anchor1) == 0) {
                const double h1 = now_ms();
                float ams = 0.0f;
                if (hip.elapsed(&ams, anchor0, anchor1) == 0) {
                    const double hspan = h1 - h0_ms;
                    if (hspan > 1.0 && ams > 1.0f) {
                        const double sc = hspan / static_cast<double>(ams);
                        if (sc > 0.9 && sc < 1.1) scale = sc;
                    }
                }
            }
        }

        // Compute GPU timestamps relative to anchor0; mark only fully validated
        // spans so gts0==0 is never used as a valid timestamp fallback.
        std::vector<double> gts0(n_gpu, 0.0), gtdur(n_gpu, 0.0);
        std::vector<uint8_t> gvalid(n_gpu, 0);
        size_t n_gpu_emit = 0;
        for (size_t i = 0; i < n_gpu; ++i) {
            GpuSpanRec & g = gpu_buf[i];
            if (g.done.load(std::memory_order_acquire) != 2 || !anchor_ready || !hip.ok())
                continue;
            float ms0 = 0.0f, ms1 = 0.0f;
            void * e0 = cached_events[2 * i];
            void * e1 = cached_events[2 * i + 1];
            if (hip.elapsed(&ms0, anchor0, e0) != 0 ||
                hip.elapsed(&ms1, anchor0, e1) != 0) continue;
            if (!(ms0 >= 0.0f) || !(ms1 >= ms0 - 0.05f)) continue;
            const double ts0 = h0_ms + static_cast<double>(ms0) * scale;
            const double ts1 = h0_ms + static_cast<double>(ms1) * scale;
            gts0[i] = ts0;
            gtdur[i] = ts1 > ts0 ? (ts1 - ts0) : 0.0;
            gvalid[i] = 1;
            ++n_gpu_emit;
        }
        const size_t n_gpu_skip = n_gpu - n_gpu_emit;

        // Origin = min timestamp across CPU/GPU spans so trace starts near 0 us.
        double origin = 0.0;
        bool origin_set = false;
        for (size_t i = 0; i < n_cpu; ++i) {
            if (!origin_set || cpu_buf[i].ts_ms < origin) { origin = cpu_buf[i].ts_ms; origin_set = true; }
        }
        for (size_t i = 0; i < n_gpu; ++i) {
            if (!gvalid[i]) continue;
            if (!origin_set || gts0[i] < origin) { origin = gts0[i]; origin_set = true; }
            if (!origin_set || gpu_buf[i].enq_ms < origin) { origin = gpu_buf[i].enq_ms; origin_set = true; }
        }
        if (!origin_set) origin = now_ms();

        struct Order { double ts; int kind; size_t idx; }; // 0 cpu, 1 gpu, 2 flow_s, 3 flow_f
        std::vector<Order> ord;
        ord.reserve(n_cpu + n_gpu * 3 + 16);
        for (size_t i = 0; i < n_cpu; ++i) ord.push_back({cpu_buf[i].ts_ms, 0, i});
        for (size_t i = 0; i < n_gpu; ++i) {
            if (!gvalid[i]) continue;
            ord.push_back({gts0[i], 1, i});
            if (gpu_buf[i].cpu_tid >= 0) {
                ord.push_back({gpu_buf[i].enq_ms, 2, i});
                ord.push_back({gts0[i], 3, i});
            }
        }
        std::sort(ord.begin(), ord.end(), [](const Order & a, const Order & b) {
            if (a.ts != b.ts) return a.ts < b.ts;
            return a.kind < b.kind;
        });

        FILE * f = std::fopen(out_path.c_str(), "w");
        if (!f) {
            std::fprintf(stderr, "[timeline] cannot open %s for write\n", out_path.c_str());
            anchor_ready = false;
            return;
        }
        std::vector<char> wbuf(1 << 20);
        std::setvbuf(f, wbuf.data(), _IOFBF, wbuf.size());

        std::fprintf(f, "{\"traceEvents\":[\n");
        bool first_item = true;
        auto sep = [&]() {
            if (!first_item) std::fputs(",\n", f);
            first_item = false;
        };

        sep();
        std::fprintf(f, "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":1,\"tid\":0,\"args\":{\"name\":\"CPU Threads\"}}");
        sep();
        std::fprintf(f, "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":2,\"tid\":0,\"args\":{\"name\":\"GPU Streams\"}}");

        int nthreads_snap = n_threads.load();
        for (int t = 0; t < nthreads_snap; ++t) {
            std::string lb;
            { std::lock_guard<std::mutex> lk(reg_mu); lb = threads[t].label; }
            if (lb.empty()) { char b[64]; std::snprintf(b, sizeof(b), "CPU thread %d", t); lb = b; }
            sep();
            std::fprintf(f, "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":%d,\"args\":{\"name\":\"%s\"}}",
                         t, jsonEsc(lb).c_str());
        }
        int nstreams_snap = n_streams.load();
        for (int s = 0; s < nstreams_snap; ++s) {
            std::string slb;
            { std::lock_guard<std::mutex> lk(reg_mu); slb = streams[s].label; }
            sep();
            std::fprintf(f, "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":2,\"tid\":%d,\"args\":{\"name\":\"%s\"}}",
                         s, jsonEsc(slb).c_str());
        }

        for (size_t k = 0; k < ord.size(); ++k) {
            const Order & o = ord[k];
            const double ts_us = (o.ts - origin) * 1000.0;
            sep();
            if (o.kind == 0) {
                const CpuSpanRec & c = cpu_buf[o.idx];
                std::fprintf(f, "{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"ts\":%.2f,\"dur\":%.2f,\"args\":{\"arg\":%d}}",
                             jsonEsc(c.name ? c.name : "?").c_str(),
                             jsonEsc(c.cat ? c.cat : "cpu").c_str(),
                             c.tid, (c.ts_ms - origin) * 1000.0,
                             std::max(0.0, c.dur_ms) * 1000.0, c.arg);
            } else if (o.kind == 1) {
                const GpuSpanRec & g = gpu_buf[o.idx];
                std::fprintf(f, "{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":2,\"tid\":%d,\"ts\":%.2f,\"dur\":%.2f,\"args\":{}}",
                             jsonEsc(g.name ? g.name : "?").c_str(),
                             jsonEsc(g.cat ? g.cat : "gpu").c_str(),
                             g.str_tid, ts_us, std::max(0.0, gtdur[o.idx]) * 1000.0);
            } else if (o.kind == 2) {
                const GpuSpanRec & g = gpu_buf[o.idx];
                std::fprintf(f, "{\"name\":\"launch_to_gpu\",\"cat\":\"flow\",\"ph\":\"s\",\"pid\":1,\"tid\":%d,\"ts\":%.2f,\"id\":%zu}",
                             g.cpu_tid, ts_us, o.idx + 1);
            } else {
                const GpuSpanRec & g = gpu_buf[o.idx];
                std::fprintf(f, "{\"name\":\"launch_to_gpu\",\"cat\":\"flow\",\"ph\":\"f\",\"pid\":2,\"tid\":%d,\"ts\":%.2f,\"id\":%zu}",
                             g.str_tid, ts_us, o.idx + 1);
            }
        }
        std::fputs("\n", f);

        std::fprintf(f, "],\"otherData\":{\"cpu_spans\":%zu,\"gpu_spans\":%zu,\"dropped_cpu\":%zu,\"dropped_gpu\":%zu,\"gpu_skipped\":%zu,\"origin_ms\":%.3f}}\n",
                     n_cpu, n_gpu_emit, drop_c, drop_g, n_gpu_skip, origin);
        std::fclose(f);

        std::fprintf(stderr, "[timeline] wrote %s: cpu_spans=%zu gpu_spans=%zu dropped_cpu=%zu dropped_gpu=%zu gpu_skipped=%zu\n",
                     out_path.c_str(), n_cpu, n_gpu_emit, drop_c, drop_g, n_gpu_skip);
        std::fflush(stderr);
        anchor_ready = false;
    }

    void onTokenTick(int pos) {
        // Lock-free idle fast path: 2 atomic loads when trace is not armed/active.
        if (!enabled.load(std::memory_order_acquire) &&
            armed_flag.load(std::memory_order_acquire) == 0) return;

        if (enabled.load(std::memory_order_acquire) && auto_stop) {
            const int seen = ticks_since_start.fetch_add(1, std::memory_order_relaxed) + 1;
            if (auto_tokens_target > 0 && seen >= auto_tokens_target) {
                stop();
                return;
            }
        }
        std::lock_guard<std::mutex> lk(ctrl_mu);
        if (enabled.load(std::memory_order_relaxed)) return;
        if (armed && pos >= arm_start_pos) {
            startLocked(out_path, cfg_tokens, cfg_gpu_kernels, cfg_gpu_copies);
        }
    }

    void stop() {
        std::lock_guard<std::mutex> lk(ctrl_mu);
        stopLocked();
    }

    bool start(const std::string & path, int tokens, int gk, int gc) {
        std::lock_guard<std::mutex> lk(ctrl_mu);
        return startLocked(path, tokens, gk, gc) == 0;
    }

    void arm(const std::string & path, int start_pos, int tokens, int gk, int gc) {
        std::lock_guard<std::mutex> lk(ctrl_mu);
        out_path = path;
        arm_start_pos = start_pos;
        cfg_tokens = tokens;
        cfg_gpu_kernels = gk;
        cfg_gpu_copies = gc;
        armed = true;
        armed_flag.store(1, std::memory_order_release);
    }
};

static void * gpu_span_begin_cb(const char * cat, const char * name, void * stream) {
    Tracer & T = Tracer::inst();
    if (!stream || !T.enabled.load(std::memory_order_acquire)) return nullptr;
    // Claim an inflight reference covering the ENTIRE begin -> end wrapper window.
    // seq_cst ordering pairs with stopLocked's enabled.exchange(0, seq_cst).
    T.inflight.fetch_add(1, std::memory_order_seq_cst);
    if (!T.enabled.load(std::memory_order_seq_cst)) {
        T.inflight.fetch_sub(1, std::memory_order_acq_rel);
        return nullptr;
    }
    // Track lookup uses reg_mu only (never ctrl_mu -> no lock-order cycle with stop).
    const int cpu_tid = T.currentThreadId("CPU launch/copy 线程");
    const int str_tid = T.streamTrackId(stream);
    const uint64_t gen = T.gen.load(std::memory_order_acquire);
    const size_t i = T.gpu_used.fetch_add(1, std::memory_order_relaxed);
    if (i >= T.max_gpu || !T.hip.ok() || T.cached_events.size() < 2 * T.max_gpu) {
        if (i >= T.max_gpu) T.drop_gpu.fetch_add(1, std::memory_order_relaxed);
        T.inflight.fetch_sub(1, std::memory_order_acq_rel);
        return nullptr;
    }
    void * ev0 = T.cached_events[2 * i];
    if (T.hip.record(ev0, stream) != 0) {
        T.inflight.fetch_sub(1, std::memory_order_acq_rel);
        return nullptr; // handle null -> inflight already released here
    }
    GpuSpanRec & g = T.gpu_buf[i];
    g.done.store(0, std::memory_order_relaxed); // reset reused slot before field writes
    g.stream = stream;
    g.name = name ? name : "?";
    g.cat = cat ? cat : "gpu_kernel";
    g.enq_ms = now_ms();
    g.cpu_tid = cpu_tid;
    g.str_tid = str_tid;
    g.gen = gen;
    // Do NOT decrement inflight here: ownership transfers to returned handle,
    // and gpu_span_end_cb releases it after recording e1 and publishing done=2.
    return reinterpret_cast<void *>(i + 1);
}

static void gpu_span_end_cb(void * handle) {
    if (!handle) return;
    Tracer & T = Tracer::inst();
    const size_t i = reinterpret_cast<size_t>(handle) - 1;
    if (i < T.max_gpu && T.gpu_buf) {
        GpuSpanRec & g = T.gpu_buf[i];
        // Same wrapper thread as begin -> program order guarantees g.stream ready.
        if (T.hip.ok() && g.stream && T.cached_events.size() >= 2 * (i + 1))
            (void)T.hip.record(T.cached_events[2 * i + 1], g.stream);
        // Release-store publishes ALL slot fields to stopLocked's acquire-load.
        g.done.store(2, std::memory_order_release);
    }
    // Release the pair's inflight reference held since gpu_span_begin_cb.
    T.inflight.fetch_sub(1, std::memory_order_acq_rel);
}

} // namespace

extern "C" {

int si_timeline_span_begin(const char * name, const char * cat, int arg) {
    Tracer & T = Tracer::inst();
    if (!T.enabled.load(std::memory_order_acquire)) return 0;
    if (tls.tid < 0 || tls.tid >= T.n_threads.load(std::memory_order_acquire)) {
        if (T.currentThreadId("CPU thread") < 0) return 0;
    }
    T.inflight.fetch_add(1, std::memory_order_seq_cst);
    if (!T.enabled.load(std::memory_order_seq_cst)) {
        T.inflight.fetch_sub(1, std::memory_order_acq_rel);
        return 0;
    }
    const uint64_t gen = T.gen.load(std::memory_order_acquire);
    // Strictly one push per successful begin; span_end always pops exactly one
    // entry (never clear() mid-nesting), so LIFO pairing survives cross-gen stop.
    tls.stack.push_back({name, cat, arg, now_ms(), tls.tid, gen});
    T.inflight.fetch_sub(1, std::memory_order_acq_rel);
    return 1;
}

void si_timeline_span_end(void) {
    if (tls.stack.empty()) return;
    OpenSpan o = tls.stack.back();
    tls.stack.pop_back();
    Tracer & T = Tracer::inst();
    T.inflight.fetch_add(1, std::memory_order_seq_cst);
    if (T.enabled.load(std::memory_order_seq_cst) &&
        o.gen == T.gen.load(std::memory_order_acquire) && T.cpu_buf) {
        const double end_ms = now_ms();
        const size_t idx = T.cpu_used.fetch_add(1, std::memory_order_relaxed);
        if (idx < T.max_cpu) {
            CpuSpanRec & c = T.cpu_buf[idx];
            c.name = o.name; c.cat = o.cat; c.tid = o.tid; c.arg = o.arg;
            c.ts_ms = o.ts_ms; c.dur_ms = end_ms - o.ts_ms;
        } else {
            T.drop_cpu.fetch_add(1, std::memory_order_relaxed);
        }
    }
    T.inflight.fetch_sub(1, std::memory_order_acq_rel);
}

void si_timeline_name_thread(const char * label) {
    Tracer::inst().nameCurrentThread(label);
}

void si_timeline_register_stream(void * stream, const char * label) {
    Tracer::inst().registerStream(stream, label);
}

void si_timeline_token_tick(int pos) {
    Tracer::inst().onTokenTick(pos);
}

int si_timeline_start(const char * out_path, int tokens, int gpu_kernels, int gpu_copies) {
    return Tracer::inst().start(out_path ? out_path : "/tmp/shallow_infra_timeline.json",
                                tokens, gpu_kernels, gpu_copies) ? 0 : -1;
}

int si_timeline_arm(const char * out_path, int start_pos, int tokens, int gpu_kernels, int gpu_copies) {
    Tracer::inst().arm(out_path ? out_path : "/tmp/shallow_infra_timeline.json",
                       start_pos, tokens, gpu_kernels, gpu_copies);
    return 0;
}

void si_timeline_stop(void) {
    Tracer::inst().stop();
}

int si_timeline_is_enabled(void) {
    return Tracer::inst().enabled.load(std::memory_order_relaxed);
}

} // extern "C"
