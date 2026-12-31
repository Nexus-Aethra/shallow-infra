// W5 composition-root integration test on the real gfx906 backend.
//
// This is intentionally model-agnostic: it loads configs/tiny-synth.json and
// exercises EngineRuntime -> VramManager -> GpuHandle -> W1 matmul / W3 vec /
// W4 session+page COW.  Full GGUF/Qwen4 output comparison is driven by
// run_w5_tests.sh.
#include "../runtime/engine_runtime.hpp"
#include "../gpu/gpu_runner.hpp"
#include "../gpu/gpu_vec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace si;

namespace {

int g_failures = 0;

void check(bool cond, const std::string & what) {
    if (cond) {
        std::printf("  OK: %s\n", what.c_str());
    } else {
        ++g_failures;
        std::printf("  FAIL: %s\n", what.c_str());
    }
}

template <typename T>
T * upload(GpuHandle * h, const std::vector<T> & host) {
    void * dev = gpu_alloc(h, host.size() * sizeof(T));
    if (!dev) return nullptr;
    if (!gpu_h2d_sync(h, dev, host.data(), host.size() * sizeof(T))) {
        gpu_free(h, dev, host.size() * sizeof(T));
        return nullptr;
    }
    return static_cast<T *>(dev);
}

template <typename T>
bool download(GpuHandle * h, std::vector<T> & host, const T * dev) {
    return gpu_d2h_sync(h, host.data(), dev, host.size() * sizeof(T));
}

void test_w1_f32_matmul(EngineRuntime & rt) {
    std::printf("== W1 F32 identity matmul through EngineRuntime GpuHandle ==\n");
    GpuHandle * h = rt.gpu();
    constexpr int N = 192; // tiny-synth hidden width; not a Qwen4 constant.
    std::vector<float> w(static_cast<size_t>(N) * N, 0.0f);
    std::vector<float> x(N), y(N, 0.0f), expected(N);
    for (int i = 0; i < N; ++i) {
        w[static_cast<size_t>(i) * N + i] = 1.0f;
        x[i] = 0.5f + 0.001f * i;
        expected[i] = x[i];
    }

    float * wd = upload(h, w);
    float * xd = upload(h, x);
    float * yd = upload(h, y);
    check(wd && xd && yd, "allocate/upload F32 matmul buffers");
    if (wd && xd && yd) {
        const bool launched = gpu_matmul(h, wd, 0, N, N, 1, xd, yd);
        check(launched, "gpu_matmul F32 identity launch");
        check(gpu_compute_sync(h), "gpu_compute_sync after matmul");
        check(download(h, y, yd), "download matmul result");
        double max_abs = 0.0;
        for (int i = 0; i < N; ++i)
            max_abs = std::max(max_abs, std::abs(double(y[i]) - expected[i]));
        std::printf("  max_abs=%.9g\n", max_abs);
        check(max_abs < 2e-5, "F32 identity result matches CPU");
    }
    if (wd) gpu_free(h, wd, w.size() * sizeof(float));
    if (xd) gpu_free(h, xd, x.size() * sizeof(float));
    if (yd) gpu_free(h, yd, y.size() * sizeof(float));
}

void test_w3_rmsnorm(EngineRuntime & rt) {
    std::printf("== W3 RMSNorm device op ==\n");
    GpuHandle * h = rt.gpu();
    constexpr int N = 192;
    std::vector<float> x(N), w(N, 1.0f), y(N, 0.0f);
    double ss = 0.0;
    for (int i = 0; i < N; ++i) {
        x[i] = 0.25f + 0.01f * (i % 17);
        ss += double(x[i]) * x[i];
    }
    const float inv = 1.0f / std::sqrt(float(ss / N) + 1e-6f);
    std::vector<float> expected(N);
    for (int i = 0; i < N; ++i) expected[i] = x[i] * inv;

    float * xd = upload(h, x);
    float * wd = upload(h, w);
    float * yd = upload(h, y);
    check(xd && wd && yd, "allocate/upload RMSNorm buffers");
    if (xd && wd && yd) {
        check(gpu_rmsnorm_f32(h, xd, wd, yd, 1, N, 1e-6f), "gpu_rmsnorm_f32 launch");
        check(gpu_compute_sync(h), "sync RMSNorm");
        check(download(h, y, yd), "download RMSNorm result");
        double max_abs = 0.0;
        for (int i = 0; i < N; ++i)
            max_abs = std::max(max_abs, std::abs(double(y[i]) - expected[i]));
        std::printf("  max_abs=%.9g\n", max_abs);
        check(max_abs < 2e-5, "RMSNorm matches CPU reference");
    }
    if (xd) gpu_free(h, xd, x.size() * sizeof(float));
    if (wd) gpu_free(h, wd, w.size() * sizeof(float));
    if (yd) gpu_free(h, yd, y.size() * sizeof(float));
}

void test_chain_logits(EngineRuntime & rt) {
    std::printf("== model-agnostic GpuChainRunner tiny-synth logits boundary ==\n");
    const ModelSpec & spec = rt.spec();
    const int H = spec.hidden;
    const int V = spec.vocab_size;
    check(H > 0 && V > 0, "tiny-synth spec provides hidden and vocab geometry");
    GpuChainRunner runner(&rt);

    std::vector<float> x(H), w(static_cast<size_t>(V) * H), y(V, 0.0f), expected(V, 0.0f);
    for (int i = 0; i < H; ++i) x[i] = 0.25f + 0.002f * (i % 31);
    // Deterministic small projection.  This is not a Qwen4 tensor: geometry is
    // read from the tiny-synth preset and the same runner path is used by Qwen4.
    for (int v = 0; v < V; ++v) {
        for (int h = 0; h < H; ++h) {
            w[static_cast<size_t>(v) * H + h] =
                0.001f * static_cast<float>(((v * 17 + h * 31) % 101) - 50);
        }
    }
    for (int v = 0; v < V; ++v) {
        double acc = 0.0;
        for (int h = 0; h < H; ++h)
            acc += double(w[static_cast<size_t>(v) * H + h]) * x[h];
        expected[v] = static_cast<float>(acc);
    }

    void * wd = runner.constant(w.data(), w.size() * sizeof(float));
    check(wd != nullptr, "GpuChainRunner uploads tiny-synth F32 output projection");
    const bool ok = wd && runner.matvec(wd, GgufType::F32, V, H, x.data(), y.data());
    check(ok, "GpuChainRunner.matvec produces tiny-synth logits");
    double max_abs = 0.0;
    for (int v = 0; v < V; ++v)
        max_abs = std::max(max_abs, std::abs(double(y[v]) - expected[v]));
    std::printf("  logits max_abs=%.9g\n", max_abs);
    check(max_abs < 2e-4, "tiny-synth chain logits match CPU reference");
    check(runner.counters().w1_matvec == 1, "chain counter records one W1 matvec");
    check(runner.counters().host_staging_bytes > 0, "chain records host staging bytes");
}

void test_w4_cow(EngineRuntime & rt) {
    std::printf("== W4 PageManager COW + SessionManager tentative rollback/commit ==\n");
    PageManager * pm = rt.pageManagerForLayer(2);
    SessionManager * sm = rt.sessions();
    check(pm != nullptr, "tiny-synth attention layer 2 PageManager exists");
    check(sm != nullptr && sm->activeCount() >= 1, "W4 session 0 allocated");
    if (!pm || !sm) return;

    {
        GpuChainRunner runner(&rt);
        const W4SplitKvView view = runner.bindSplitKv(pm);
        const AttentionSpec attn = resolved_attention(rt.spec(), rt.spec().layers.at(2));
        const int expected_stride = attn.page_tokens * 2 * attn.kv_dim();
        check(view.k_pool != nullptr && view.v_pool != nullptr,
              "GpuChainRunner binds W4 interleaved K/V pool");
        check(view.page_tokens == attn.page_tokens && view.kv_dim == attn.kv_dim() &&
              view.page_stride_elems == expected_stride,
              "W4 KV geometry follows tiny-synth config");
    }

    const int sid = 0;
    const int pages = pm->ensureTokens(sid, 8);
    check(pages >= 1, "ensureTokens(0,8) maps a logical page");
    const uint64_t bt_ev = pm->flushBlockTableAsync(sid);
    check(bt_ev != 0 && pm->waitCopies(), "flush block table and complete copies");
    pm->pollBlockTable(sid);
    const auto before = pm->blockTableHost(sid);
    check(!before.empty() && before[0] >= 0, "block table has physical page before COW");

    check(sm->beginTentative(sid), "session beginTentative");
    const int cow_phys = pm->cowTouchPage(sid, 0);
    check(cow_phys >= 0, "cowTouchPage allocates/remaps a physical page");
    check(pm->blockTableHost(sid)[0] == cow_phys, "block table points at COW page");
    check(sm->rollbackTentative(sid), "session rollbackTentative");
    check(gpu_compute_sync(rt.gpu()), "sync rollback copies");
    rt.poll();
    pm->pollBlockTable(sid);
    const auto after_rollback = pm->blockTableHost(sid);
    check(after_rollback.size() == before.size() && after_rollback[0] == before[0],
          "rollback restores original block-table mapping");

    // Commit path must also close the transaction and retire its shadow arena.
    check(sm->beginTentative(sid), "second beginTentative for commit");
    const int commit_phys = pm->cowTouchPage(sid, 0);
    check(commit_phys >= 0, "second COW touch succeeds");
    check(sm->commitTentative(sid), "session commitTentative");
    check(gpu_compute_sync(rt.gpu()), "sync commit boundary");
    rt.poll();

    si::memory::Stats stats;
    rt.manager().stats(&stats);
    size_t tentative_used = 0;
    for (const auto & p : stats.pools) {
        if (p.name == "w4_mtp_tentative") tentative_used = p.used_bytes;
    }
    check(tentative_used == 0, "tentative shadow arena has no live bytes after commit");
    std::printf("  manager live_leases=%u used_bytes=%zu peak_bytes=%zu\n",
                stats.live_leases, stats.used_bytes, stats.peak_bytes);
}

void test_fence_aware_reap(EngineRuntime & rt) {
    std::printf("== F-FINAL-02 allocation-pressure reap respects event fences ==\n");
    GpuHandle * h = rt.gpu();
    auto & vm = rt.manager();
    check(h != nullptr, "fence test has GpuHandle");
    if (!h) return;

    std::vector<uint64_t> workspace_leases;
    std::vector<uint64_t> staging_leases;
    constexpr size_t kAllocBytes = 4096;
    for (;;) {
        const uint64_t id = vm.alloc(mem::Owner::DeviceBackend,
                                     mem::Purpose::WorkspaceActivations,
                                     0, kAllocBytes, 256);
        if (id == 0) break;
        workspace_leases.push_back(id);
    }
    for (;;) {
        const uint64_t id = vm.alloc(mem::Owner::DeviceBackend,
                                     mem::Purpose::UploadStaging,
                                     0, kAllocBytes, 256);
        if (id == 0) break;
        staging_leases.push_back(id);
    }
    check(workspace_leases.size() >= 2 && staging_leases.size() >= 1,
          "fence test fills formal workspace/staging pools");
    if (workspace_leases.size() < 2 || staging_leases.empty()) return;

    const uint64_t pending_id = workspace_leases.back();
    const uint64_t ready_id = workspace_leases[workspace_leases.size() - 2];
    const uint64_t unknown_event = std::numeric_limits<uint64_t>::max();
    check(vm.release_after(pending_id, unknown_event),
          "retire a workspace lease behind an event unknown to this handle");
    check(!vm.lease_valid(pending_id), "pending-fence lease is retired but not live");

    check(gpu_poll_reap_ready(h) == 0,
          "gpu_poll_reap_ready does not reap an event that is not ready");
    mem::Lease lease{};
    check(vm.lease_info(pending_id, &lease),
          "pending-fence lease remains queryable after poll");

    // This drives the allocation-failure retry path in gpu_alloc(): both formal
    // pools are full, and the only retired lease still has an unready fence.
    void * failed = gpu_alloc(h, kAllocBytes);
    check(failed == nullptr, "allocation pressure does not recycle fenced lease");
    if (failed) gpu_free(h, failed, kAllocBytes);
    check(vm.lease_info(pending_id, &lease),
          "fenced lease remains after gpu_alloc failure retry");

    const uint64_t ready_event = gpu_compute_marker(h);
    check(ready_event != 0 && gpu_compute_sync(h), "record and complete a real event");
    check(gpu_event_ready(h, ready_event), "real completed event reports ready");
    check(vm.release_after(ready_id, ready_event),
          "retire a second lease behind the completed event");
    const size_t reaped = gpu_poll_reap_ready(h);
    check(reaped >= 1, "gpu_poll_reap_ready reaps fence-ready lease");
    check(!vm.lease_info(ready_id, nullptr), "ready-fence lease is discarded after reap");
    check(vm.lease_info(pending_id, &lease),
          "unready-fence lease is still retained after ready-event reap");

    // The process/runtime shutdown owns final pool destruction; release the
    // remaining fenceless test allocations where possible to keep stats tidy.
    for (uint64_t id : workspace_leases) {
        if (id != pending_id && id != ready_id && vm.lease_valid(id)) vm.release(id);
    }
    for (uint64_t id : staging_leases) {
        if (vm.lease_valid(id)) vm.release(id);
    }
    vm.poll_reap([](uint64_t) { return false; });
}

} // namespace

int main(int argc, char ** argv) {
    const std::string config_dir = argc > 1 ? argv[1] : "configs";
    const std::string spec_path = config_dir + "/tiny-synth.json";
    // The synthetic test does not need the production compatibility arena.
    ::setenv("SI_W5_COMPAT_WORKSPACE_MB", "0", 1);
    ::setenv("SI_W5_COMPAT_SCRATCH_MB", "0", 1);

    EngineRuntimeOptions opts;
    opts.spec_path = spec_path;
    opts.max_sessions = 1;
    opts.max_positions = 16;
    opts.kv_pages_per_layer = 4;
    opts.expert_slots_per_layer = 6;
    opts.init_w4_infra = true;
    opts.start_predictor = false;
    opts.verbose = true;

    EngineRuntime rt;
    std::string err;
    if (!rt.initializeFromSpec(spec_path, opts, &err)) {
        std::fprintf(stderr, "EngineRuntime init failed: %s\n", err.c_str());
        return 2;
    }

    check(rt.gpu() != nullptr, "EngineRuntime owns GpuHandle");
    check(rt.pageManagers().size() == 2, "two tiny-synth attention PageManagers");
    check(rt.sessions() != nullptr && rt.experts() != nullptr,
          "SessionManager and ExpertCache constructed");

    test_w1_f32_matmul(rt);
    test_w3_rmsnorm(rt);
    test_chain_logits(rt);
    test_w4_cow(rt);
    test_fence_aware_reap(rt);

    rt.poll();
    std::printf("%s\n", rt.statsJson().c_str());
    rt.shutdown();

    if (g_failures != 0) {
        std::printf("W5_RUNTIME_TEST: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("W5_RUNTIME_TEST: ALL PASSED\n");
    return 0;
}
