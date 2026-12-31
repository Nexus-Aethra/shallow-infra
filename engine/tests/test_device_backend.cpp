// W1 test — DeviceBackend v2 core: lifecycle, dedicated compute/copy streams,
// event cross-stream ordering (copy H2D -> compute wait -> kernel -> copy D2H),
// workspace arena, stats accounting and alloc/free zeroing.
//
// Build via engine/tests/run_w1_tests.sh (GPU tests under the shared flock).
#include "../gpu/gpu.hpp"
#include "../model/quant.hpp"
#include "../../plugins/shallow-infra-backend-mi50/cpp/gemm/gfx906_gemm_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace si;

namespace {
#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)

uint16_t f32_to_fp16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

void print_meminfo() {
    size_t fb = 0, tb = 0;
    if (si_hip_gfx906_device_meminfo(&fb, &tb) == 0)
        std::printf("[meminfo] total=%.3f GiB free=%.3f GiB (%zu / %zu B)\n",
                     tb / 1073741824.0, fb / 1073741824.0, tb, fb);
}
}  // namespace

int main() {
    print_meminfo();
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "gpu_create_hip failed: %s\n", err);
        return 1;
    }
    CHECK(gpu_compute_stream(h) != nullptr);  // dedicated non-blocking stream
    CHECK(gpu_copy_stream(h) != nullptr);

    // ---- workspace arena: 256B alignment, bump usage, reset, OOM ----
    GpuWorkspace * ws = gpu_workspace_create(h, 64 * 1024);
    CHECK(ws != nullptr);
    void * wa = gpu_workspace_alloc(ws, 100);
    void * wb = gpu_workspace_alloc(ws, 200);
    CHECK(wa != nullptr && wb != nullptr && wa != wb);
    CHECK(((uintptr_t)wb - (uintptr_t)wa) >= 256);
    CHECK(gpu_workspace_used(ws) >= 300);
    CHECK(gpu_workspace_capacity(ws) == 64 * 1024);
    gpu_workspace_reset(ws);
    CHECK(gpu_workspace_used(ws) == 0);
    CHECK(gpu_workspace_alloc(ws, 64 * 1024 + 1) == nullptr);
    gpu_workspace_destroy(ws);

    // ---- Q8_0 matmul m=1 with copy-stream H2D -> compute event dependency ----
    const int rows = 6, cols = 64;
    const int blocks_per_row = cols / 32;
    std::vector<BlockQ8_0> w(static_cast<size_t>(rows) * blocks_per_row);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            BlockQ8_0 & blk = w[static_cast<size_t>(r) * blocks_per_row + b];
            blk.d = f32_to_fp16_bits(0.01f * (1 + (r % 3)) + 0.003f * b);
            for (int i = 0; i < 32; ++i)
                blk.qs[i] = static_cast<int8_t>(((r * 7 + b * 3 + i * 5) % 37) - 18);
        }
    }
    std::vector<float> x(static_cast<size_t>(cols)), y(static_cast<size_t>(rows), 0.0f);
    std::vector<float> ref(static_cast<size_t>(rows), 0.0f);
    for (int i = 0; i < cols; ++i) x[i] = 0.05f * static_cast<float>((i % 13) - 6);
    const size_t row_bytes = type_row_bytes(GgufType::Q8_0, static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r)
        ref[r] = row_dot(&w[static_cast<size_t>(r) * blocks_per_row], GgufType::Q8_0,
                         static_cast<size_t>(cols), x.data());

    void * w_dev = gpu_upload(h, w.data(), w.size() * sizeof(BlockQ8_0));
    float * x_dev = static_cast<float *>(gpu_alloc(h, static_cast<size_t>(cols) * sizeof(float)));
    float * y_dev = static_cast<float *>(gpu_alloc(h, static_cast<size_t>(rows) * sizeof(float)));
    CHECK(w_dev && x_dev && y_dev);

    // Async H2D on the copy stream; compute stream waits on its event BEFORE the
    // matmul is enqueued, with no host synchronization in between.
    GpuBackendStats s0{};
    gpu_stats(h, &s0);
    uint64_t ev_h2d = gpu_h2d_async(h, x_dev, x.data(), static_cast<size_t>(cols) * sizeof(float));
    CHECK(ev_h2d != 0);
    CHECK(gpu_event_wait_compute(h, ev_h2d));

    GpuBackendStats s_before{};
    gpu_stats(h, &s_before);
    const bool ok = gpu_matmul(h, w_dev, 8, rows, cols, 1, x_dev, y_dev);
    GpuBackendStats s_after{};
    gpu_stats(h, &s_after);
    CHECK(ok);
    // Zero per-op copies / host syncs; exactly one compute enqueue.
    CHECK(s_after.h2d_bytes == s_before.h2d_bytes);
    CHECK(s_after.d2h_bytes == s_before.d2h_bytes);
    CHECK(s_after.host_syncs == s_before.host_syncs);
    CHECK(s_after.copy_ops == s_before.copy_ops);
    CHECK(s_after.compute_ops == s_before.compute_ops + 1);

    // Compute marker -> copy stream waits -> async D2H on copy stream.
    const uint64_t ev_marker = gpu_compute_marker(h);
    CHECK(ev_marker != 0);
    CHECK(gpu_event_wait_copy(h, ev_marker));
    uint64_t ev_d2h = gpu_d2h_async(h, y.data(), y_dev, static_cast<size_t>(rows) * sizeof(float));
    CHECK(ev_d2h != 0);
    CHECK(gpu_event_sync(h, ev_d2h));
    CHECK(gpu_event_ready(h, ev_d2h));
    gpu_event_release(h, ev_d2h);
    gpu_event_release(h, ev_marker);
    gpu_event_release(h, ev_h2d);

    float max_abs = 0.0f;
    for (int r = 0; r < rows; ++r) max_abs = std::max(max_abs, std::fabs(y[r] - ref[r]));
    CHECK(max_abs < 1e-3f);
    std::printf("q8_0 gemv m=1 rows=%d cols=%d max_abs=%.3e row_bytes=%zu\n", rows, cols, max_abs, row_bytes);

    // ---- stats accounting ----
    GpuBackendStats st{};
    CHECK(gpu_stats(h, &st));
    CHECK(st.h2d_bytes >= w.size() * sizeof(BlockQ8_0) + static_cast<size_t>(cols) * sizeof(float));
    CHECK(st.d2h_bytes >= static_cast<size_t>(rows) * sizeof(float));
    CHECK(st.upload_count >= 1);
    CHECK(st.compute_ops >= 2);  // matmul + marker
    CHECK(st.host_syncs >= 1);
    CHECK(st.device_bytes_live >= w.size() * sizeof(BlockQ8_0) +
                                     static_cast<size_t>(cols + rows) * sizeof(float));
    CHECK(st.device_bytes_peak >= st.device_bytes_live);
    CHECK(st.events_live == 0);  // all released
    std::printf("stats: live=%llu peak=%llu h2d=%llu d2h=%llu uploads=%u compute=%llu syncs=%llu\n",
                (unsigned long long)st.device_bytes_live, (unsigned long long)st.device_bytes_peak,
                (unsigned long long)st.h2d_bytes, (unsigned long long)st.d2h_bytes,
                st.upload_count, (unsigned long long)st.compute_ops,
                (unsigned long long)st.host_syncs);

    gpu_free(h, x_dev, static_cast<size_t>(cols) * sizeof(float));
    gpu_free(h, y_dev, static_cast<size_t>(rows) * sizeof(float));
    gpu_free(h, w_dev, w.size() * sizeof(BlockQ8_0));
    CHECK(gpu_bytes_used(h) == 0);
    CHECK(gpu_upload_count(h) == static_cast<int>(st.upload_count));
    gpu_destroy(h);

    if (g_fail == 0) {
        std::printf("test_device_backend: OK\n");
        return 0;
    }
    std::printf("test_device_backend: %d FAILURES\n", g_fail);
    return 1;
}
