// Scaffold smoke test for the DeviceBackend v2 core (engine/gpu.hpp).
// Organizer baseline; W1 owns and extends this test (m>1 GEMM, BF16/F32/F16,
// grouped MoE, stream/event ordering, workspace, stats).
//
// Build (from engine/):
//   g++ -O2 -std=c++17 -I. tests/test_device_backend.cpp gpu_hip_stub.c ...  <-- cannot,
// gpu_hip.cpp is hipcc-compiled; link against a prebuilt gpu_hip.o:
//   hipcc -O3 -fPIC -std=c++17 -I. -c gpu_hip.cpp -o /tmp/gpu_hip.o
//   g++ -O2 -std=c++17 -I. tests/test_device_backend.cpp /tmp/gpu_hip.o \
//       -L<worktree>/plugins/shallow-infra-backend-hip-gfx906/build/hip-gfx906 \
//       -lshallow_infra_hip_gfx906 -L$ROCM_PATH/lib -lamdhip64 \
//       -Wl,-rpath,<helper dir> -Wl,-rpath,$ROCM_PATH/lib -o /tmp/test_device_backend
// Run GPU tests only under the shared lock:
//   flock -w 1800 /home/wpp/si-wt/.gpu_test.lock /tmp/test_device_backend
#include "../gpu.hpp"
#include "../quant.hpp"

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
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}
} // namespace

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

int main() {
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "gpu_create_hip failed: %s\n", err);
        return 1;
    }
    CHECK(gpu_compute_stream(h) != nullptr || true); // may be the legacy null stream
    CHECK(gpu_copy_stream(h) != nullptr);

    // ---- workspace arena ----
    GpuWorkspace * ws = gpu_workspace_create(h, 64 * 1024);
    CHECK(ws != nullptr);
    void * wa = gpu_workspace_alloc(ws, 100);
    void * wb = gpu_workspace_alloc(ws, 200);
    CHECK(wa != nullptr && wb != nullptr && wa != wb);
    CHECK(((uintptr_t)wb - (uintptr_t)wa) >= 256);
    CHECK(gpu_workspace_used(ws) >= 300);
    gpu_workspace_reset(ws);
    CHECK(gpu_workspace_used(ws) == 0);
    CHECK(gpu_workspace_alloc(ws, 64 * 1024 + 1) == nullptr);
    gpu_workspace_destroy(ws);

    // ---- Q8_0 matmul m=1 with async H2D on the copy stream ----
    const int rows = 6, cols = 64;
    const int blocks_per_row = cols / 32;
    std::vector<BlockQ8_0> w((size_t)rows * blocks_per_row);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            BlockQ8_0 & blk = w[(size_t)r * blocks_per_row + b];
            blk.d = f32_to_fp16_bits(0.01f * (1 + (r % 3)) + 0.003f * b);
            for (int i = 0; i < 32; ++i)
                blk.qs[i] = (int8_t)(((r * 7 + b * 3 + i * 5) % 37) - 18);
        }
    }
    std::vector<float> x((size_t)cols), y((size_t)rows, 0.0f), ref((size_t)rows, 0.0f);
    for (int i = 0; i < cols; ++i) x[(size_t)i] = 0.05f * (float)((i % 13) - 6);
    const size_t row_bytes = type_row_bytes(GgufType::Q8_0, (size_t)cols);
    for (int r = 0; r < rows; ++r)
        ref[(size_t)r] = row_dot(&w[(size_t)r * blocks_per_row], GgufType::Q8_0, (size_t)cols, x.data());

    void * w_dev = gpu_upload(h, w.data(), w.size() * sizeof(BlockQ8_0));
    float * x_dev = (float *)gpu_alloc(h, (size_t)cols * sizeof(float));
    float * y_dev = (float *)gpu_alloc(h, (size_t)rows * sizeof(float));
    CHECK(w_dev && x_dev && y_dev);
    uint64_t ev = gpu_h2d_async(h, x_dev, x.data(), (size_t)cols * sizeof(float));
    CHECK(ev != 0);
    CHECK(gpu_event_wait_compute(h, ev));
    CHECK(gpu_event_sync(h, ev));
    gpu_event_release(h, ev);

    const bool ok = gpu_matmul(h, w_dev, 8, rows, cols, 1, x_dev, y_dev);
    CHECK(ok);
    CHECK(gpu_compute_sync(h));
    CHECK(gpu_d2h_sync(h, y.data(), y_dev, (size_t)rows * sizeof(float)));

    float max_abs = 0.0f;
    for (int r = 0; r < rows; ++r) max_abs = std::max(max_abs, std::fabs(y[(size_t)r] - ref[(size_t)r]));
    CHECK(max_abs < 1e-3f);
    std::printf("q8_0 gemv m=1 rows=%d cols=%d max_abs=%.3e row_bytes=%zu\n", rows, cols, max_abs, row_bytes);

    GpuBackendStats st{};
    CHECK(gpu_stats(h, &st));
    CHECK(st.h2d_bytes >= w.size() * sizeof(BlockQ8_0) + (size_t)cols * sizeof(float));
    CHECK(st.d2h_bytes >= (size_t)rows * sizeof(float));
    CHECK(st.upload_count >= 1);
    CHECK(st.compute_ops >= 1);
    CHECK(st.host_syncs >= 1);
    CHECK(st.device_bytes_live >= w.size() * sizeof(BlockQ8_0) + (size_t)(cols + rows) * sizeof(float));
    std::printf("stats: alloc_live=%llu bytes=%llu h2d=%llu d2h=%llu uploads=%u compute_ops=%llu host_syncs=%llu\n",
                (unsigned long long)st.device_bytes_live, (unsigned long long)st.device_bytes_peak,
                (unsigned long long)st.h2d_bytes, (unsigned long long)st.d2h_bytes,
                st.upload_count, (unsigned long long)st.compute_ops, (unsigned long long)st.host_syncs);

    gpu_event_release(h, ev);
    gpu_free(h, x_dev, (size_t)cols * sizeof(float));
    gpu_free(h, y_dev, (size_t)rows * sizeof(float));
    gpu_free(h, w_dev, w.size() * sizeof(BlockQ8_0));
    CHECK(gpu_bytes_used(h) == 0);
    gpu_destroy(h);

    if (g_fail == 0) {
        std::printf("test_device_backend: OK\n");
        return 0;
    }
    std::printf("test_device_backend: %d FAILURES\n", g_fail);
    return 1;
}