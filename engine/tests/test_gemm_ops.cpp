// W1 test — gpu_matmul device-pointer GEMV/GEMM correctness + zero-copy stats.
//
// Covers Q8_0/Q4_K/Q5_K/Q6_K and F32/F16/BF16, m in {1,2,4,16,32}, the
// non-Qwen4 synthetic shape family (rows=96/192, cols=192/256/512) and the
// Qwen4-style 512x2048 shape, plus alignment/validation negative tests and
// the per-op h2d/d2h/host_syncs/copy_ops immutability assertion.
//
// CPU oracle: engine/quant.hpp dequantize_row + double-precision f32 matmul.
//
// Build/run via engine/tests/run_w1_tests.sh (GPU access under the shared
// flock).  `test_gemm_ops bench` prints measured timing / bandwidth / TFLOPS.
#include "../gpu/gpu.hpp"
#include "../model/quant.hpp"
#include "../model/model_spec.hpp"
#include "../../plugins/shallow-infra-backend-mi50/cpp/gemm/gfx906_gemm_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace si;

namespace {

int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

struct Rng {
    uint32_t s = 0x13579BDFu;
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() >> 8) * (1.0f / 16777216.0f));
    }
    int8_t i8() { return static_cast<int8_t>(next() >> 24); }
    uint8_t u8() { return static_cast<uint8_t>(next() >> 24); }
};

uint16_t f32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;  // round to nearest even
    return static_cast<uint16_t>(u >> 16);
}

const char * type_name(int t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 30: return "BF16";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        default: return "?";
    }
}

// Fill a contiguous [rows x cols] GGUF weight blob with valid random blocks.
std::vector<uint8_t> make_weights(int w_type, int rows, int cols, Rng & rng) {
    const GgufType gt = static_cast<GgufType>(w_type);
    const size_t rb = type_row_bytes(gt, static_cast<size_t>(cols));
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rb, 0);
    const int nb = cols / static_cast<int>(type_block_elems(gt));
    for (int r = 0; r < rows; ++r) {
        uint8_t * row = buf.data() + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = row + static_cast<size_t>(b) * type_block_bytes(gt);
            switch (w_type) {
                case 8: {
                    struct B { uint16_t d; int8_t qs[32]; };
                    auto * p = reinterpret_cast<B *>(blk);
                    p->d = f32_to_fp16(0.01f);
                    for (int i = 0; i < 32; ++i) p->qs[i] = rng.i8();
                    break;
                }
                case 12: {
                    struct B { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
                    auto * p = reinterpret_cast<B *>(blk);
                    p->d = f32_to_fp16(0.02f);
                    p->dmin = f32_to_fp16(0.004f);
                    for (int i = 0; i < 12; ++i) p->scales[i] = rng.u8();
                    for (int i = 0; i < 128; ++i) p->qs[i] = rng.u8();
                    break;
                }
                case 13: {
                    struct B { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
                    auto * p = reinterpret_cast<B *>(blk);
                    p->d = f32_to_fp16(0.02f);
                    p->dmin = f32_to_fp16(0.004f);
                    for (int i = 0; i < 12; ++i) p->scales[i] = rng.u8();
                    for (int i = 0; i < 32; ++i) p->qh[i] = rng.u8();
                    for (int i = 0; i < 128; ++i) p->qs[i] = rng.u8();
                    break;
                }
                case 14: {
                    struct B { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
                    auto * p = reinterpret_cast<B *>(blk);
                    for (int i = 0; i < 128; ++i) p->ql[i] = rng.u8();
                    for (int i = 0; i < 64; ++i) p->qh[i] = rng.u8();
                    for (int i = 0; i < 16; ++i) p->scales[i] = static_cast<int8_t>(rng.next() % 33u - 16u);
                    p->d = f32_to_fp16(0.005f);
                    break;
                }
                case 0: {
                    *reinterpret_cast<float *>(blk) = rng.uniform(-0.08f, 0.08f);
                    break;
                }
                case 1: {
                    *reinterpret_cast<uint16_t *>(blk) = f32_to_fp16(rng.uniform(-0.08f, 0.08f));
                    break;
                }
                case 30: {
                    *reinterpret_cast<uint16_t *>(blk) = f32_to_bf16(rng.uniform(-0.08f, 0.08f));
                    break;
                }
                default: break;
            }
        }
    }
    return buf;
}

// Dequantize the whole weight blob to f32 [rows x cols] for the oracle.
std::vector<float> dequant_weights(const std::vector<uint8_t> & w, int w_type, int rows, int cols) {
    const GgufType gt = static_cast<GgufType>(w_type);
    const size_t rb = type_row_bytes(gt, static_cast<size_t>(cols));
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r)
        dequantize_row(w.data() + static_cast<size_t>(r) * rb, gt, static_cast<size_t>(cols),
                       out.data() + static_cast<size_t>(r) * cols);
    return out;
}

std::string find_config(const char * name) {
    const char * env = std::getenv("W1_CONFIG_DIR");
    std::vector<std::string> dirs;
    if (env && *env) dirs.emplace_back(env);
    dirs.push_back("configs");
    dirs.push_back("../configs");
    dirs.push_back("../../configs");
    for (const auto & d : dirs) {
        const std::string p = d + "/" + name;
        FILE * f = std::fopen(p.c_str(), "r");
        if (f) { std::fclose(f); return p; }
    }
    return "";
}

struct CaseResult {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double max_ref = 0.0;
};

CaseResult run_case(GpuHandle * h, int w_type, int rows, int cols, int m, Rng & rng,
                    bool check_stats = true) {
    CaseResult cr;

    std::vector<uint8_t> wb = make_weights(w_type, rows, cols, rng);
    std::vector<float> wf = dequant_weights(wb, w_type, rows, cols);
    std::vector<float> x(static_cast<size_t>(m) * cols);
    for (auto & v : x) v = rng.uniform(-0.5f, 0.5f);
    std::vector<float> ref(static_cast<size_t>(m) * rows, 0.0f);
    for (int t = 0; t < m; ++t) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            const float * wr = wf.data() + static_cast<size_t>(r) * cols;
            const float * xt = x.data() + static_cast<size_t>(t) * cols;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(wr[c]) * xt[c];
            ref[static_cast<size_t>(t) * rows + r] = static_cast<float>(acc);
        }
    }

    void * w_dev = gpu_upload(h, wb.data(), wb.size());
    float * x_dev = static_cast<float *>(gpu_upload(h, x.data(), x.size() * sizeof(float)));
    float * y_dev = static_cast<float *>(gpu_alloc(h, static_cast<size_t>(m) * rows * sizeof(float)));
    if (!w_dev || !x_dev || !y_dev) {
        std::fprintf(stderr, "  alloc failed type=%s %dx%d m=%d\n", type_name(w_type), rows, cols, m);
        ++g_fail;
        if (w_dev) gpu_free(h, w_dev, wb.size());
        if (x_dev) gpu_free(h, x_dev, x.size() * sizeof(float));
        if (y_dev) gpu_free(h, y_dev, static_cast<size_t>(m) * rows * sizeof(float));
        return cr;
    }

    GpuBackendStats s0{}, s1{};
    gpu_stats(h, &s0);
    const bool ok = gpu_matmul(h, w_dev, w_type, rows, cols, m, x_dev, y_dev);
    gpu_stats(h, &s1);
    CHECK(ok);
    if (check_stats) {
        CHECK(s1.h2d_bytes == s0.h2d_bytes);
        CHECK(s1.d2h_bytes == s0.d2h_bytes);
        CHECK(s1.host_syncs == s0.host_syncs);
        CHECK(s1.copy_ops == s0.copy_ops);
        CHECK(s1.compute_ops == s0.compute_ops + 1);
    }

    CHECK(gpu_compute_sync(h));
    std::vector<float> y(static_cast<size_t>(m) * rows, 0.0f);
    CHECK(gpu_d2h_sync(h, y.data(), y_dev, y.size() * sizeof(float)));

    for (size_t i = 0; i < y.size(); ++i) {
        const float diff = std::fabs(y[i] - ref[i]);
        cr.max_abs = std::max(cr.max_abs, diff);
        cr.max_ref = std::max(cr.max_ref, static_cast<double>(std::fabs(ref[i])));
        const float denom = std::max(1e-3f, std::fabs(ref[i]));
        cr.max_rel = std::max(cr.max_rel, diff / denom);
    }

    // Tolerances: both GPU and oracle consume the same quantized weights, so
    // differences are f32 association only.  Quant K formats have more
    // pre-rounded per-element scale factors; keep a generous safety margin.
    const float tol_rel = (w_type == 0) ? 2e-5f : (w_type <= 1 ? 2e-4f : 2e-3f);
    const float tol_abs = std::max(2e-3f, static_cast<float>(cr.max_ref) * tol_rel * 4.0f);
    if (!(cr.max_rel <= tol_rel || cr.max_abs <= tol_abs)) {
        std::fprintf(stderr, "  MISMATCH %s %dx%d m=%d max_abs=%.3e max_rel=%.3e max_ref=%.3f "
                             "tol_abs=%.3e tol_rel=%.1e\n",
                     type_name(w_type), rows, cols, m, cr.max_abs, cr.max_rel, cr.max_ref, tol_abs, tol_rel);
        ++g_fail;
    }

    gpu_free(h, w_dev, wb.size());
    gpu_free(h, x_dev, x.size() * sizeof(float));
    gpu_free(h, y_dev, y.size() * sizeof(float));
    return cr;
}

void print_meminfo() {
    size_t fb = 0, tb = 0;
    if (si_hip_gfx906_device_meminfo(&fb, &tb) == 0) {
        std::printf("[meminfo] backend memory_info total=%.3f GiB free=%.3f GiB (%zu / %zu B)\n",
                    tb / 1073741824.0, fb / 1073741824.0, tb, fb);
    }
}

int run_tests() {
    print_meminfo();
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) { std::fprintf(stderr, "create failed: %s\n", err); return 1; }

    // Config-driven geometry: tiny-synth moe hidden/expert_ff and Qwen4 style.
    ModelSpec tiny, qwen;
    std::string tp = find_config("tiny-synth.json");
    std::string qp = find_config("qwen4-35b-a3b.json");
    if (!tp.empty() && load_model_spec_file(tp.c_str(), tiny, nullptr)) {
        std::printf("[config] tiny-synth: hidden=%d experts=%d topk=%d ff=%d\n",
                    tiny.hidden, tiny.moe.n_experts, tiny.moe.top_k, tiny.moe.expert_ff);
    } else {
        std::printf("[config] tiny-synth.json not loaded; using built-in synthetic dims\n");
        tiny.hidden = 192; tiny.moe.expert_ff = 96; tiny.moe.n_experts = 12; tiny.moe.top_k = 3;
    }
    if (!qp.empty()) load_model_spec_file(qp.c_str(), qwen, nullptr);

    Rng rng;
    const int ms[] = {1, 2, 4, 16, 32};

    struct Shape { int rows, cols; const char * tag; };
    // Q8_0: 32-element blocks; includes the tiny-synth style 96x192 / 192x192
    // and a non-power-of-two row count.
    const Shape q8_shapes[] = {
        {96, 192, "tiny-ffxh"}, {192, 192, "tiny-192"}, {97, 192, "odd-rows"},
        {512, 2048, "qwen-style"},
    };
    // K-quants require cols % 256 == 0; small K-aligned synthetic shapes plus
    // the Qwen4-style 512x2048.
    const Shape k_shapes[] = {
        {96, 256, "small-k"}, {192, 256, "small-k2"}, {97, 512, "odd-rows-k"},
        {512, 2048, "qwen-style"},
    };

    for (int wtype : {8, 12, 13, 14}) {
        const Shape * shapes = (wtype == 8) ? q8_shapes : k_shapes;
        const int nsh = (wtype == 8) ? 4 : 4;
        for (int si = 0; si < nsh; ++si) {
            for (int m : ms) {
                CaseResult cr = run_case(h, wtype, shapes[si].rows, shapes[si].cols, m, rng);
                std::printf("[GEMM] %-5s %-11s %4dx%-4d m=%-2d max_abs=%.3e max_rel=%.3e\n",
                            type_name(wtype), shapes[si].tag, shapes[si].rows, shapes[si].cols, m,
                            cr.max_abs, cr.max_rel);
            }
        }
    }

    // Float types at m=1 and m=4 on small + Qwen-style shapes.
    for (int wtype : {0, 1, 30}) {
        for (const Shape & s : {Shape{96, 192, "tiny"}, Shape{512, 2048, "qwen-style"}}) {
            for (int m : {1, 4}) {
                CaseResult cr = run_case(h, wtype, s.rows, s.cols, m, rng);
                std::printf("[GEMM] %-5s %-11s %4dx%-4d m=%-2d max_abs=%.3e max_rel=%.3e\n",
                            type_name(wtype), s.tag, s.rows, s.cols, m, cr.max_abs, cr.max_rel);
            }
        }
    }

    // ---- validation / negative tests (no launch, no stats movement) ----
    {
        void * dummy = gpu_alloc(h, 4096);
        float * xd = static_cast<float *>(gpu_alloc(h, 4096));
        float * yd = static_cast<float *>(gpu_alloc(h, 4096));
        GpuBackendStats s0{}; gpu_stats(h, &s0);
        CHECK(!gpu_matmul(h, dummy, 12, 96, 192, 1, xd, yd));   // Q4_K cols%256
        CHECK(!gpu_matmul(h, dummy, 8, 96, 100, 1, xd, yd));    // Q8_0 cols%32
        CHECK(!gpu_matmul(h, dummy, 99, 96, 192, 1, xd, yd));   // unsupported type
        CHECK(!gpu_matmul(h, dummy, 20, 96, 192, 1, xd, yd));   // IQ4_NL optional, not enabled
        CHECK(!gpu_matmul(h, dummy, 8, 0, 192, 1, xd, yd));
        CHECK(!gpu_matmul(h, dummy, 8, 96, 192, 0, xd, yd));
        CHECK(!gpu_matmul(h, nullptr, 8, 96, 192, 1, xd, yd));
        CHECK(!gpu_matmul(h, dummy, 8, 96, 192, 1, nullptr, yd));
        GpuBackendStats s1{}; gpu_stats(h, &s1);
        CHECK(s1.compute_ops == s0.compute_ops);
        CHECK(s1.h2d_bytes == s0.h2d_bytes && s1.d2h_bytes == s0.d2h_bytes);
        CHECK(s1.host_syncs == s0.host_syncs);
        gpu_free(h, dummy, 4096); gpu_free(h, xd, 4096); gpu_free(h, yd, 4096);
        std::printf("[neg] alignment/type/arg rejection OK\n");
    }

    GpuBackendStats sf{};
    gpu_stats(h, &sf);
    std::printf("[stats] tracked live=%llu peak=%llu B (peak=%.2f MiB); h2d=%llu d2h=%llu "
                "compute=%llu host_syncs=%llu\n",
                (unsigned long long)sf.device_bytes_live, (unsigned long long)sf.device_bytes_peak,
                sf.device_bytes_peak / 1048576.0,
                (unsigned long long)sf.h2d_bytes, (unsigned long long)sf.d2h_bytes,
                (unsigned long long)sf.compute_ops, (unsigned long long)sf.host_syncs);
    gpu_destroy(h);
    print_meminfo();
    if (g_fail == 0) { std::printf("test_gemm_ops: OK\n"); return 0; }
    std::printf("test_gemm_ops: %d FAILURES\n", g_fail);
    return 1;
}

// ---------------------------------------------------------------------------
// Microbenchmark (bench mode)
// ---------------------------------------------------------------------------
double time_iters(GpuHandle * h, int iters, const std::function<void()> & fn) {
    for (int i = 0; i < 10; ++i) fn();
    CHECK(gpu_compute_sync(h));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    CHECK(gpu_compute_sync(h));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int run_bench() {
    print_meminfo();
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) { std::fprintf(stderr, "create failed: %s\n", err); return 1; }
    Rng rng;
    const int rows = 2048, cols = 2048;

    for (int wtype : {8, 12, 13, 14}) {
        std::vector<uint8_t> wb = make_weights(wtype, rows, cols, rng);
        void * wd = gpu_upload(h, wb.data(), wb.size());
        std::vector<float> x(cols);
        for (auto & v : x) v = rng.uniform(-0.5f, 0.5f);
        float * xd = static_cast<float *>(gpu_upload(h, x.data(), x.size() * 4));
        float * yd = static_cast<float *>(gpu_alloc(h, rows * 4));
        const int iters = 100;
        double sec = time_iters(h, iters, [&] {
            CHECK(gpu_matmul(h, wd, wtype, rows, cols, 1, xd, yd));
        });
        const double us = sec * 1e6 / iters;
        const double bytes = static_cast<double>(wb.size() + cols * 4 + rows * 4);
        const double gbps = bytes / (sec / iters) / 1e9;
        std::printf("[BENCH] m=1  %-5s %dx%d  %.2f us/iter  %.1f GB/s (bytes=W+x+y)\n",
                    type_name(wtype), rows, cols, us, gbps);
        gpu_free(h, wd, wb.size()); gpu_free(h, xd, cols * 4); gpu_free(h, yd, rows * 4);
    }

    for (int m : {16, 32}) {
        for (int wtype : {8, 12, 13, 14}) {
            std::vector<uint8_t> wb = make_weights(wtype, rows, cols, rng);
            void * wd = gpu_upload(h, wb.data(), wb.size());
            std::vector<float> x(static_cast<size_t>(m) * cols);
            for (auto & v : x) v = rng.uniform(-0.5f, 0.5f);
            float * xd = static_cast<float *>(gpu_upload(h, x.data(), x.size() * 4));
            float * yd = static_cast<float *>(gpu_alloc(h, static_cast<size_t>(m) * rows * 4));
            const int iters = 50;
            double sec = time_iters(h, iters, [&] {
                CHECK(gpu_matmul(h, wd, wtype, rows, cols, m, xd, yd));
            });
            const double us = sec * 1e6 / iters;
            const double flops = 2.0 * rows * cols * m;
            const double tflops = flops / (sec / iters) / 1e12;
            const double bytes = static_cast<double>(wb.size() + x.size() * 4 +
                                                     static_cast<size_t>(m) * rows * 4);
            const double gbps = bytes / (sec / iters) / 1e9;
            std::printf("[BENCH] m=%-2d %-5s %dx%d  %.2f us/iter  %.2f TFLOPS  %.1f GB/s "
                        "(algorithmic bytes=W+x+y)\n",
                        m, type_name(wtype), rows, cols, us, tflops, gbps);
            gpu_free(h, wd, wb.size()); gpu_free(h, xd, x.size() * 4);
            gpu_free(h, yd, static_cast<size_t>(m) * rows * 4);
        }
    }
    gpu_destroy(h);
    print_meminfo();
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) return run_bench();
    return run_tests();
}
