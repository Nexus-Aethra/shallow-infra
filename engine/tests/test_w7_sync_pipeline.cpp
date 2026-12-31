// W7-01 unit test — unified async sync pipeline:
//   * pooled event reuse (bounded creates, no live-map growth after release)
//   * stream-waited events (compute OR copy dependency) are never recycled
//   * host-sync reason classification + nested-scope innermost-wins
//   * GpuSyncPipeline token generation, non-blocking waits, fail-closed fallback
//   * SI_W7_SYNC=0 rollback switch
//
// Build/run via engine/tests/run_w7_sync_pipeline.sh (GPU under shared flock).
#include "../gpu/gpu.hpp"
#include "../gpu/gpu_sync_pipeline.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace si;

namespace {
int g_fail = 0;
int g_checks = 0;
#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } \
} while (0)

uint64_t sumReasons(const uint64_t r[GPU_SYNC_REASON_COUNT]) {
    uint64_t s = 0;
    for (int i = 0; i < GPU_SYNC_REASON_COUNT; ++i) s += r[i];
    return s;
}
}  // namespace

int main() {
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "gpu_create_hip failed: %s\n", err);
        return 1;
    }
    CHECK(gpu_compute_stream(h) != nullptr);

    // ---- T1: copy-only marker events recycle; creates stay bounded --------
    const uint64_t created0 = gpu_event_pool_created(h);
    const uint64_t reused0 = gpu_event_pool_reused(h);
    for (int i = 0; i < 200; ++i) {
        const uint64_t e = gpu_compute_marker(h);
        CHECK(e != 0);
        CHECK(gpu_event_sync(h, e));
        gpu_event_release(h, e);
    }
    GpuBackendStats st{};
    CHECK(gpu_stats(h, &st));
    CHECK(st.events_live == 0);  // parked pool handles are NOT live leases
    const uint64_t created1 = gpu_event_pool_created(h);
    const uint64_t reused1 = gpu_event_pool_reused(h);
    // Sequential record/release must not create one handle per event: at most the
    // preallocated pool (default 64, env-capped 4096) plus one cold-start handle.
    CHECK(created1 - created0 <= 65);
    CHECK(reused1 - reused0 >= 199);
    CHECK(gpu_event_pool_free(h) <= 4096);

    // ---- T2: a compute-stream-waited event is destroyed, never pooled -----
    // T1 leaves at least one parked handle; popping it for the compute-waited
    // cycle and destroying it (instead of recycling) leaves the pool one short.
    const uint64_t free_before = gpu_event_pool_free(h);
    CHECK(free_before >= 1);
    {
        const uint64_t e = gpu_compute_marker(h);
        CHECK(e != 0);
        CHECK(gpu_event_wait_compute(h, e));
        CHECK(gpu_event_sync(h, e));
        gpu_event_release(h, e);
    }
    CHECK(gpu_event_pool_free(h) == free_before - 1);
    CHECK(gpu_stats(h, &st) && st.events_live == 0);

    // ---- T2b: a copy-stream-waited event is also destroyed, never pooled --
    // downloadSync markers (and the Stage-3 fenced slot_map flush) make the
    // copy stream wait on a compute event; that dependency must pin the handle
    // exactly like a compute-stream wait, so it is not recycled.
    const uint64_t free_before_c = gpu_event_pool_free(h);
    CHECK(free_before_c >= 1);
    {
        const uint64_t e = gpu_compute_marker(h);
        CHECK(e != 0);
        CHECK(gpu_event_wait_copy(h, e));
        CHECK(gpu_event_sync(h, e));
        gpu_event_release(h, e);
    }
    CHECK(gpu_event_pool_free(h) == free_before_c - 1);
    CHECK(gpu_stats(h, &st) && st.events_live == 0);

    // ---- T3: reason classification, innermost scope wins --------------------
    uint64_t rs[GPU_SYNC_REASON_COUNT] = {};
    gpu_sync_reason_snapshot(h, rs, GPU_SYNC_REASON_COUNT);
    const uint64_t token_before = rs[GPU_SYNC_TOKEN_BOUNDARY];
    const uint64_t moe_before = rs[GPU_SYNC_MOE_ASSIGN];
    const uint64_t dem_before = rs[GPU_SYNC_DEMAND_MISS];
    {
        SyncReasonScope sc(GPU_SYNC_TOKEN_BOUNDARY);
        const uint64_t e = gpu_compute_marker(h);
        CHECK(gpu_event_sync(h, e));
        gpu_event_release(h, e);
    }
    {
        SyncReasonScope outer(GPU_SYNC_DEMAND_MISS);
        SyncReasonScope inner(GPU_SYNC_MOE_ASSIGN);
        const uint64_t e = gpu_compute_marker(h);
        CHECK(gpu_event_sync(h, e));
        gpu_event_release(h, e);
    }
    gpu_sync_reason_snapshot(h, rs, GPU_SYNC_REASON_COUNT);
    CHECK(rs[GPU_SYNC_TOKEN_BOUNDARY] == token_before + 1);
    CHECK(rs[GPU_SYNC_MOE_ASSIGN] == moe_before + 1);
    CHECK(rs[GPU_SYNC_DEMAND_MISS] == dem_before);  // inner scope overrode outer

    // Every successful host sync is bucketed exactly once.
    CHECK(gpu_stats(h, &st));
    CHECK(sumReasons(rs) == st.host_syncs);

    // ---- T4: GpuSyncPipeline waits / generation / fail-closed -------------
    GpuSyncPipeline pipe(h);
    CHECK(pipe.enabled());
    pipe.beginToken(0);
    pipe.beginToken(1);
    CHECK(pipe.counters().tokens == 2);
    CHECK(pipe.counters().generation == 2);

    const uint64_t e = gpu_compute_marker(h);
    CHECK(pipe.waitComputeFailClosed(e, "unit compute"));
    CHECK(pipe.counters().compute_waits == 1);
    CHECK(pipe.waitCopyFailClosed(e, "unit copy"));
    CHECK(pipe.counters().copy_waits == 1);
    gpu_event_release(h, e);

    CHECK(pipe.waitComputeFailClosed(0, "zero event"));  // no-op, no count
    CHECK(pipe.counters().compute_waits == 1);

    const uint64_t fb_before = pipe.counters().wait_fallbacks;
    CHECK(!pipe.waitComputeFailClosed(999999, "bogus event"));  // fail-closed
    CHECK(pipe.counters().wait_fallbacks == fb_before + 1);
    pipe.noteBoundarySynced();
    CHECK(pipe.counters().boundary_syncs == 1);
    uint64_t snap[GPU_SYNC_REASON_COUNT] = {};
    pipe.reasonSnapshot(snap);
    CHECK(snap[GPU_SYNC_TOKEN_BOUNDARY] >= 1);
    pipe.endToken();

    // Preferred wait in enabled mode is the async dependency (no host sync).
    const uint64_t hs_before = st.host_syncs;
    {
        const uint64_t e2 = gpu_compute_marker(h);
        CHECK(pipe.waitComputePreferred(e2, "preferred"));
        gpu_event_release(h, e2);
    }
    CHECK(gpu_stats(h, &st) && st.host_syncs == hs_before);

    // ---- T5: SI_W7_SYNC=0 rollback switch ----------------------------------
    setenv("SI_W7_SYNC", "0", 1);
    {
        GpuSyncPipeline disabled(h);
        CHECK(!disabled.enabled());
    }
    unsetenv("SI_W7_SYNC");

    // ---- T6: mixed compute-waited + pooled churn keeps live map at zero ----
    for (int i = 0; i < 120; ++i) {
        const uint64_t a = gpu_compute_marker(h);
        CHECK(gpu_event_wait_compute(h, a));
        gpu_event_release(h, a);  // destroyed (compute-waited)
        const uint64_t b = gpu_compute_marker(h);
        CHECK(gpu_event_sync(h, b));
        gpu_event_release(h, b);  // pooled
    }
    CHECK(gpu_stats(h, &st) && st.events_live == 0);
    CHECK(gpu_event_pool_free(h) <= 4096);

    gpu_destroy(h);

    std::printf("W7_SYNC_PIPELINE %s: checks=%d failures=%d\n",
                g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
