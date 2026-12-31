// W3 vector + HC operator tests.  Uses only temporary device buffers.
#include "../gpu/gpu_vec.hpp"
#include "w3_test_util.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace si;
using namespace w3test;

namespace {

void test_rmsnorm(GpuHandle * h, Checker & ck, int rows, int n, bool per_row_w) {
    auto x = random_f32((size_t)rows * n, 100 + n + rows);
    auto w = random_f32((size_t)(per_row_w ? rows * n : n), 200 + n);
    std::vector<float> y(x.size(), 0.0f), ref(x.size(), 0.0f);
    cpu_rmsnorm(x.data(), w.data(), ref.data(), rows, n, 1e-6f, per_row_w ? n : 0);

    float * xd = upload(h, x);
    float * wd = upload(h, w);
    float * yd = alloc<float>(h, x.size());
    bool ok = gpu_rmsnorm_f32(h, xd, wd, yd, rows, n, 1e-6f, per_row_w ? n : 0);
    ck.expect(ok, "rmsnorm launch");
    ck.expect(gpu_compute_sync(h), "rmsnorm sync");
    auto got = download(h, yd, y.size());
    ck.close("rmsnorm " + std::to_string(rows) + "x" + std::to_string(n) +
                 (per_row_w ? " per-row-w" : " shared-w"), got, ref);
    gpu_free(h, xd, x.size() * sizeof(float));
    gpu_free(h, wd, w.size() * sizeof(float));
    gpu_free(h, yd, y.size() * sizeof(float));
}

void test_l2norm(GpuHandle * h, Checker & ck, int rows, int n) {
    auto x = random_f32((size_t)rows * n, 300 + n);
    auto ref = x;
    cpu_l2norm_inplace(ref.data(), rows, n, 1e-6f);
    float * xd = upload(h, x);
    ck.expect(gpu_l2norm_inplace_f32(h, xd, rows, n, 1e-6f), "l2 launch");
    ck.expect(gpu_compute_sync(h), "l2 sync");
    auto got = download(h, xd, x.size());
    ck.close("l2norm " + std::to_string(rows) + "x" + std::to_string(n), got, ref);
    gpu_free(h, xd, x.size() * sizeof(float));
}

void test_swiglu(GpuHandle * h, Checker & ck, int n) {
    auto gate = random_f32(n, 401);
    auto up = random_f32(n, 402);
    std::vector<float> ref(n);
    for (int i = 0; i < n; ++i) ref[i] = silu_f32(gate[i]) * up[i];
    float * gd = upload(h, gate), *ud = upload(h, up), *od = alloc<float>(h, n);
    ck.expect(gpu_swiglu_f32(h, gd, ud, od, n), "swiglu launch");
    ck.expect(gpu_compute_sync(h), "swiglu sync");
    ck.close("swiglu " + std::to_string(n), download(h, od, n), ref);
    gpu_free(h, gd, n * sizeof(float)); gpu_free(h, ud, n * sizeof(float));
    gpu_free(h, od, n * sizeof(float));
}

void test_gated_rmsnorm(GpuHandle * h, Checker & ck, int heads, int dim,
                        bool per_head_w) {
    const size_t n = (size_t)heads * dim;
    auto x = random_f32(n, 501 + dim);
    auto z = random_f32(n, 502 + dim);
    auto w = random_f32(per_head_w ? n : dim, 503 + dim);
    std::vector<float> ref(n);
    for (int hh = 0; hh < heads; ++hh) {
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += double(x[hh * dim + i]) * x[hh * dim + i];
        const float inv = 1.0f / std::sqrt(float(ss / dim) + 1e-6f);
        for (int i = 0; i < dim; ++i) {
            const float wv = w[per_head_w ? hh * dim + i : i];
            ref[hh * dim + i] = x[hh * dim + i] * inv * wv * sigmoid_f32(z[hh * dim + i]);
        }
    }
    float *xd = upload(h, x), *zd = upload(h, z), *wd = upload(h, w), *yd = alloc<float>(h, n);
    ck.expect(gpu_gated_rmsnorm_f32(h, xd, zd, wd, yd, heads, dim, 1e-6f,
                                    per_head_w ? dim : 0), "gated rms launch");
    ck.expect(gpu_compute_sync(h), "gated rms sync");
    ck.close("gated_rmsnorm h=" + std::to_string(heads) + " d=" + std::to_string(dim),
             download(h, yd, n), ref);
    gpu_free(h, xd, n * 4); gpu_free(h, zd, n * 4); gpu_free(h, wd, w.size() * 4);
    gpu_free(h, yd, n * 4);
}

void test_rope(GpuHandle * h, Checker & ck, int rows, int heads, int hd,
               int rope_dim, bool device_pos) {
    const size_t n = (size_t)rows * heads * hd;
    auto x = random_f32(n, 601 + hd);
    auto ref = x;
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = 3 + r;
    const float base = 10000.0f;
    const int half = rope_dim / 2;
    for (int r = 0; r < rows; ++r) {
        for (int hh = 0; hh < heads; ++hh) {
            float * p = ref.data() + ((size_t)r * heads + hh) * hd;
            for (int i = 0; i < half; ++i) {
                const float theta = float(pos[r]) * std::pow(base, -2.0f * i / rope_dim);
                const float c = std::cos(theta), s = std::sin(theta);
                const float x0 = p[i], x1 = p[i + half];
                p[i] = x0 * c - x1 * s;
                p[i + half] = x0 * s + x1 * c;
            }
        }
    }
    float *xd = upload(h, x);
    int32_t *pd = device_pos ? upload(h, pos) : nullptr;
    ck.expect(gpu_rope_partial_f32(h, xd, pd, 3, rows, heads, hd, rope_dim, base),
              "rope launch");
    ck.expect(gpu_compute_sync(h), "rope sync");
    ck.close("rope rows=" + std::to_string(rows) + " heads=" + std::to_string(heads) +
                 " hd=" + std::to_string(hd), download(h, xd, n), ref, 1e-5, 1e-5);
    gpu_free(h, xd, n * 4);
    if (pd) gpu_free(h, pd, pos.size() * 4);
}

void test_argmax(GpuHandle * h, Checker & ck) {
    std::vector<float> x = {
        1, 3, 3, 2, -1, 3, 0, 5, 5, 5,
        5, 5, 4, 3, 2, 1, 0, -1, -2, -3,
        0, 0, 9, 9, 8, 7, 6, 5, 4, 3
    };
    std::vector<int32_t> ref = {7, 0, 2};
    float *xd = upload(h, x);
    int32_t *od = alloc<int32_t>(h, 3);
    ck.expect(gpu_argmax_f32(h, xd, od, 3, 10), "argmax launch");
    ck.expect(gpu_compute_sync(h), "argmax sync");
    ck.close_i32("argmax ties", download(h, od, 3), ref);
    gpu_free(h, xd, x.size() * 4); gpu_free(h, od, 12);
}

void test_hc_case(GpuHandle * h, Checker & ck, int C, int D, int L,
                  bool down_inject, uint32_t seed) {
    HcDims dims{C, D, L, 1e-6f};
    const size_t cd = (size_t)C * D;
    auto res = random_f32(cd, seed);
    auto nw = random_f32(cd, seed + 1, 0.8f, 1.2f);
    std::vector<float> xn(cd), ref_xn(cd);
    cpu_rmsnorm(res.data(), nw.data(), ref_xn.data(), C, D, 1e-6f, D);

    const int li_n = L + (down_inject ? C : 0);
    auto li = random_f32(li_n, seed + 2, -2.0f, 2.0f);
    std::vector<float> ref_lo(L), ref_inj(C, 0.0f);
    for (int i = 0; i < L; ++i) ref_lo[i] = silu_f32(li[i] / C);
    if (down_inject)
        for (int c = 0; c < C; ++c) ref_inj[c] = li[L + c] / C;

    auto gate = random_f32(cd, seed + 3, -2.0f, 2.0f);
    std::vector<float> ref_mixed(D, 0.0f);
    for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int c = 0; c < C; ++c)
            acc += double(ref_xn[(size_t)c * D + d]) *
                   sigmoid_f32(gate[(size_t)c * D + d]);
        ref_mixed[d] = float(acc / C);
    }

    auto block = random_f32(D, seed + 4);
    auto ref_res = res;
    for (int c = 0; c < C; ++c) {
        const float gain = 2.0f * sigmoid_f32(ref_inj[c]);
        for (int d = 0; d < D; ++d)
            ref_res[(size_t)c * D + d] += block[d] * gain;
    }

    float *rd = upload(h, res), *nwd = upload(h, nw), *xnd = alloc<float>(h, cd);
    float *lid = upload(h, li), *lod = alloc<float>(h, L), *injd = alloc<float>(h, C);
    float *gd = upload(h, gate), *md = alloc<float>(h, D);
    float *bd = upload(h, block);
    ck.expect(gpu_hc_norm_f32(h, rd, nwd, xnd, dims), "hc norm launch");
    ck.expect(gpu_hc_prepare_f32(h, lid, lod, injd, dims, down_inject), "hc prepare");
    ck.expect(gpu_hc_mix_from_gate_f32(h, xnd, gd, md, dims), "hc mix");
    ck.expect(gpu_hc_combine_f32(h, rd, bd, injd, dims), "hc combine");
    ck.expect(gpu_compute_sync(h), "hc sync");
    ck.close("hc_norm C=" + std::to_string(C) + " D=" + std::to_string(D),
             download(h, xnd, cd), ref_xn, 1e-5, 1e-5);
    ck.close("hc_prepare lo", download(h, lod, L), ref_lo, 1e-5, 1e-5);
    ck.close("hc_prepare inject", download(h, injd, C), ref_inj, 1e-5, 1e-5);
    ck.close("hc_mix", download(h, md, D), ref_mixed, 1e-5, 1e-5);
    ck.close("hc_combine", download(h, rd, cd), ref_res, 1e-5, 1e-5);

    gpu_free(h, rd, cd * 4); gpu_free(h, nwd, cd * 4); gpu_free(h, xnd, cd * 4);
    gpu_free(h, lid, li_n * 4); gpu_free(h, lod, L * 4); gpu_free(h, injd, C * 4);
    gpu_free(h, gd, cd * 4); gpu_free(h, md, D * 4); gpu_free(h, bd, D * 4);
}

void benchmark_vec(GpuHandle * h) {
    const int n2048 = 2048, n4096 = 4096;
    auto x = random_f32(n2048, 900);
    auto w = random_f32(n2048, 901, 0.9f, 1.1f);
    float *xd = upload(h, x), *wd = upload(h, w), *yd = alloc<float>(h, n2048);
    gpu_rmsnorm_f32(h, xd, wd, yd, 1, n2048, 1e-6f, 0);
    gpu_compute_sync(h);
    auto t0 = std::chrono::steady_clock::now();
    const int iters = 200;
    for (int i = 0; i < iters; ++i) gpu_rmsnorm_f32(h, xd, wd, yd, 1, n2048, 1e-6f, 0);
    gpu_compute_sync(h);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("BENCH rmsnorm_2048: %.3f us\n", us);

    auto g = random_f32(n4096, 902), u = random_f32(n4096, 903);
    float *gd = upload(h, g), *ud = upload(h, u), *od = alloc<float>(h, n4096);
    gpu_swiglu_f32(h, gd, ud, od, n4096); gpu_compute_sync(h);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) gpu_swiglu_f32(h, gd, ud, od, n4096);
    gpu_compute_sync(h);
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("BENCH swiglu_4096: %.3f us\n", us);

    const int C = 4, D = 2048;
    const size_t cd = (size_t)C * D;
    auto xn = random_f32(cd, 904), gate = random_f32(cd, 905);
    float *xnd = upload(h, xn), *gated = upload(h, gate), *mixed = alloc<float>(h, D);
    HcDims dims{C, D, 32, 1e-6f};
    gpu_hc_mix_from_gate_f32(h, xnd, gated, mixed, dims); gpu_compute_sync(h);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) gpu_hc_mix_from_gate_f32(h, xnd, gated, mixed, dims);
    gpu_compute_sync(h);
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("BENCH hc_mix_C4_D2048: %.3f us\n", us);

    gpu_free(h, xd, n2048 * 4); gpu_free(h, wd, n2048 * 4); gpu_free(h, yd, n2048 * 4);
    gpu_free(h, gd, n4096 * 4); gpu_free(h, ud, n4096 * 4); gpu_free(h, od, n4096 * 4);
    gpu_free(h, xnd, cd * 4); gpu_free(h, gated, cd * 4); gpu_free(h, mixed, D * 4);
}

}  // namespace

int main() {
    GpuHandle * h = make_handle();
    Checker ck;

    test_rmsnorm(h, ck, 5, 129, false);
    test_rmsnorm(h, ck, 4, 192, true);
    test_rmsnorm(h, ck, 3, 256, false);
    test_l2norm(h, ck, 4, 33);
    test_l2norm(h, ck, 8, 32);
    test_swiglu(h, ck, 130);
    test_swiglu(h, ck, 192);
    test_gated_rmsnorm(h, ck, 3, 33, false);
    test_gated_rmsnorm(h, ck, 8, 32, true);
    test_rope(h, ck, 2, 3, 32, 16, false);
    test_rope(h, ck, 2, 4, 64, 32, true);
    test_argmax(h, ck);

    test_hc_case(h, ck, 2, 192, 16, true, 700);
    test_hc_case(h, ck, 2, 192, 16, false, 710);
    test_hc_case(h, ck, 4, 256, 32, true, 720);
    test_hc_case(h, ck, 4, 256, 32, false, 730);
    benchmark_vec(h);

    print_backend_stats(h, "test_gpu_vec");
    gpu_destroy(h);
    std::printf("test_gpu_vec: checks=%d failures=%d max_abs_seen=%.6e\n",
                ck.checks, ck.failures, ck.max_abs_seen);
    return ck.failures ? 1 : 0;
}
