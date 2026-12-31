// W3 MoE softmax/top-k/renorm/combine/shared-expert tests.
#include "../gpu/gpu_moe_ops.hpp"
#include "w3_test_util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

using namespace si;
using namespace w3test;

namespace {

struct TopKRef {
    std::vector<int32_t> ids;
    std::vector<float> weights;
};

TopKRef cpu_topk(const std::vector<float> & probs, int T, int E, int K,
                 float floor_v, bool renorm) {
    TopKRef out;
    out.ids.resize((size_t)T * K);
    out.weights.resize((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            const float va = probs[(size_t)t * E + a];
            const float vb = probs[(size_t)t * E + b];
            if (va != vb) return va > vb;
            return a < b;
        });
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            out.ids[(size_t)t * K + k] = idx[k];
            out.weights[(size_t)t * K + k] = probs[(size_t)t * E + idx[k]];
            sum += out.weights[(size_t)t * K + k];
        }
        if (renorm) {
            const double denom = sum < floor_v ? floor_v : sum;
            for (int k = 0; k < K; ++k)
                out.weights[(size_t)t * K + k] = float(out.weights[(size_t)t * K + k] / denom);
        }
    }
    return out;
}

std::vector<float> cpu_softmax(const std::vector<float> & logits, int T, int E) {
    std::vector<float> p(logits.size());
    for (int t = 0; t < T; ++t) {
        double mx = -INFINITY;
        for (int e = 0; e < E; ++e) mx = std::max(mx, double(logits[(size_t)t * E + e]));
        double sum = 0.0;
        for (int e = 0; e < E; ++e) {
            p[(size_t)t * E + e] = float(std::exp(double(logits[(size_t)t * E + e]) - mx));
            sum += p[(size_t)t * E + e];
        }
        for (int e = 0; e < E; ++e) p[(size_t)t * E + e] = float(p[(size_t)t * E + e] / sum);
    }
    return p;
}

void test_router_case(GpuHandle * h, Checker & ck, int T, int E, int K,
                      uint32_t seed, const std::string & label) {
    auto logits = random_f32((size_t)T * E, seed, -3.0f, 3.0f);
    auto ref_probs = cpu_softmax(logits, T, E);
    auto ref_top = cpu_topk(ref_probs, T, E, K, 6.103515625e-5f, true);

    float *ld = upload(h, logits), *pd = alloc<float>(h, (size_t)T * E);
    int32_t *id = alloc<int32_t>(h, (size_t)T * K);
    float *wd = alloc<float>(h, (size_t)T * K);
    ck.expect(gpu_moe_softmax_f32(h, ld, pd, T, E), label + " softmax");
    ck.expect(gpu_moe_topk_renorm_f32(h, pd, id, wd, T, E, K,
                                       6.103515625e-5f, true), label + " topk");
    ck.expect(gpu_compute_sync(h), label + " sync");
    ck.close(label + " probs", download(h, pd, (size_t)T * E), ref_probs, 1e-5, 1e-5);
    ck.close_i32(label + " ids", download(h, id, (size_t)T * K), ref_top.ids);
    ck.close(label + " weights", download(h, wd, (size_t)T * K), ref_top.weights, 1e-5, 1e-5);

    gpu_free(h, ld, logits.size() * 4); gpu_free(h, pd, logits.size() * 4);
    gpu_free(h, id, (size_t)T * K * 4); gpu_free(h, wd, (size_t)T * K * 4);
}

void test_fused_router_case(GpuHandle * h, Checker & ck, int T, int E, int K,
                            uint32_t seed, const std::string & label) {
    auto logits = random_f32((size_t)T * E, seed, -3.0f, 3.0f);
    auto ref_probs = cpu_softmax(logits, T, E);
    auto ref_top = cpu_topk(ref_probs, T, E, K, 6.103515625e-5f, true);

    float *ld = upload(h, logits);
    float *fpd = alloc<float>(h, (size_t)T * E);
    int32_t *fid = alloc<int32_t>(h, (size_t)T * K);
    float *fwd = alloc<float>(h, (size_t)T * K);
    ck.expect(gpu_moe_router_softmax_topk_f32(
                  h, ld, fpd, fid, fwd, T, E, K, 6.103515625e-5f, true),
              label + " fused router");
    ck.expect(gpu_compute_sync(h), label + " fused sync");
    ck.close(label + " fused probs", download(h, fpd, (size_t)T * E),
             ref_probs, 1e-5, 1e-5);
    ck.close_i32(label + " fused ids", download(h, fid, (size_t)T * K),
                 ref_top.ids);
    ck.close(label + " fused weights", download(h, fwd, (size_t)T * K),
             ref_top.weights, 1e-5, 1e-5);
    ck.expect(!gpu_moe_router_softmax_topk_f32(
                  h, ld, fpd, fid, fwd, T, E, E + 1, 6.103515625e-5f, true),
              label + " fused invalid top_k rejected");

    // logits may alias probs; verify the in-place path against the reference.
    float *alias = upload(h, logits);
    int32_t *aid = alloc<int32_t>(h, (size_t)T * K);
    float *awd = alloc<float>(h, (size_t)T * K);
    ck.expect(gpu_moe_router_softmax_topk_f32(
                  h, alias, alias, aid, awd, T, E, K, 6.103515625e-5f, true),
              label + " fused alias router");
    ck.expect(gpu_compute_sync(h), label + " fused alias sync");
    ck.close(label + " fused alias probs", download(h, alias, (size_t)T * E),
             ref_probs, 1e-5, 1e-5);
    ck.close_i32(label + " fused alias ids", download(h, aid, (size_t)T * K),
                 ref_top.ids);
    ck.close(label + " fused alias weights", download(h, awd, (size_t)T * K),
             ref_top.weights, 1e-5, 1e-5);

    gpu_free(h, ld, logits.size() * 4);
    gpu_free(h, fpd, logits.size() * 4);
    gpu_free(h, fid, (size_t)T * K * 4);
    gpu_free(h, fwd, (size_t)T * K * 4);
    gpu_free(h, alias, logits.size() * 4);
    gpu_free(h, aid, (size_t)T * K * 4);
    gpu_free(h, awd, (size_t)T * K * 4);
}


void test_fused_ties_wide(GpuHandle * h, Checker & ck) {
    const int T = 2, E = 300, K = 5;
    std::vector<float> logits((size_t)T * E, 0.0f);
    // Make one row have a tie at high vs low ids across the block stride.
    for (int e = 0; e < E; ++e)
        logits[(size_t)E + e] = (e == 0 || e == 299) ? 4.0f : 0.0f;
    auto ref_probs = cpu_softmax(logits, T, E);
    auto ref_top = cpu_topk(ref_probs, T, E, K, 6.103515625e-5f, true);
    float *ld = upload(h, logits);
    float *pd = alloc<float>(h, (size_t)T * E);
    int32_t *id = alloc<int32_t>(h, (size_t)T * K);
    float *wd = alloc<float>(h, (size_t)T * K);
    ck.expect(gpu_moe_router_softmax_topk_f32(
                  h, ld, pd, id, wd, T, E, K, 6.103515625e-5f, true),
              "fused ties wide");
    ck.expect(gpu_compute_sync(h), "fused ties wide sync");
    ck.close("fused ties wide probs", download(h, pd, (size_t)T * E),
             ref_probs, 1e-5, 1e-5);
    ck.close_i32("fused ties wide ids", download(h, id, (size_t)T * K),
                 ref_top.ids);
    ck.close("fused ties wide weights", download(h, wd, (size_t)T * K),
             ref_top.weights, 1e-5, 1e-5);

    // The standalone top-k path shares the block-parallel implementation.
    float *ppd = upload(h, ref_probs);
    ck.expect(gpu_moe_topk_renorm_f32(h, ppd, id, wd, T, E, K,
                                      6.103515625e-5f, true),
              "standalone ties wide topk");
    ck.expect(gpu_compute_sync(h), "standalone ties wide sync");
    ck.close_i32("standalone ties wide ids", download(h, id, (size_t)T * K),
                 ref_top.ids);
    ck.close("standalone ties wide weights", download(h, wd, (size_t)T * K),
             ref_top.weights, 1e-5, 1e-5);
    gpu_free(h, ppd, ref_probs.size() * 4);
    gpu_free(h, ld, logits.size() * 4);
    gpu_free(h, pd, logits.size() * 4);
    gpu_free(h, id, (size_t)T * K * 4);
    gpu_free(h, wd, (size_t)T * K * 4);
}

void test_ties_and_floor(GpuHandle * h, Checker & ck) {
    const int E = 5, K = 2, T = 2;
    std::vector<float> probs = {
        0.5f, 0.5f, 0.2f, 0.2f, 0.1f,
        1e-8f, 1e-8f, 0.99999998f, 0.0f, 0.0f
    };
    auto ref = cpu_topk(probs, T, E, K, 6.103515625e-5f, true);
    float *pd = upload(h, probs);
    int32_t *id = alloc<int32_t>(h, T * K);
    float *wd = alloc<float>(h, T * K);
    ck.expect(gpu_moe_topk_renorm_f32(h, pd, id, wd, T, E, K,
                                      6.103515625e-5f, true), "tie/floor launch");
    ck.expect(gpu_compute_sync(h), "tie/floor sync");
    ck.close_i32("tie ids", download(h, id, T * K), ref.ids);
    ck.close("floor-renorm weights", download(h, wd, T * K), ref.weights, 1e-6, 1e-6);
    gpu_free(h, pd, probs.size() * 4); gpu_free(h, id, T * K * 4); gpu_free(h, wd, T * K * 4);
}

void test_combine(GpuHandle * h, Checker & ck, int T, int K, int H) {
    const size_t down_n = (size_t)T * K * H;
    auto down = random_f32(down_n, 1000 + H, -0.5f, 0.5f);
    auto weights = random_f32((size_t)T * K, 1001, 0.1f, 1.0f);
    auto initial = random_f32((size_t)T * H, 1002);
    std::vector<float> ref = initial;
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < H; ++d) {
            double acc = initial[(size_t)t * H + d];
            for (int k = 0; k < K; ++k)
                acc += double(weights[(size_t)t * K + k]) *
                       down[((size_t)t * K + k) * H + d];
            ref[(size_t)t * H + d] = float(acc);
        }
    float *dd = upload(h, down), *ww = upload(h, weights), *od = upload(h, initial);
    ck.expect(gpu_moe_weighted_combine_f32(h, od, dd, ww, T, K, H, false), "combine");
    ck.expect(gpu_compute_sync(h), "combine sync");
    ck.close("weighted combine accumulate", download(h, od, (size_t)T * H), ref, 2e-5, 2e-5);

    std::fill(ref.begin(), ref.end(), 0.0f);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < H; ++d) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += double(weights[(size_t)t * K + k]) *
                       down[((size_t)t * K + k) * H + d];
            ref[(size_t)t * H + d] = float(acc);
        }
    ck.expect(gpu_moe_weighted_combine_f32(h, od, dd, ww, T, K, H, true), "combine init");
    ck.expect(gpu_compute_sync(h), "combine init sync");
    ck.close("weighted combine initialize", download(h, od, (size_t)T * H), ref, 2e-5, 2e-5);
    gpu_free(h, dd, down_n * 4); gpu_free(h, ww, (size_t)T * K * 4); gpu_free(h, od, (size_t)T * H * 4);
}

void test_shared(GpuHandle * h, Checker & ck, int T, int H) {
    auto x = random_f32((size_t)T * H, 1100);
    auto gin = random_f32(H, 1101, -0.2f, 0.2f);
    auto sd = random_f32((size_t)T * H, 1102, -0.4f, 0.4f);
    auto out0 = random_f32((size_t)T * H, 1103);
    std::vector<float> gate(T), ref = out0;
    for (int t = 0; t < T; ++t) {
        double dot = 0.0;
        for (int d = 0; d < H; ++d) dot += double(x[(size_t)t * H + d]) * gin[d];
        gate[t] = sigmoid_f32(float(dot));
        for (int d = 0; d < H; ++d)
            ref[(size_t)t * H + d] += sd[(size_t)t * H + d] * gate[t];
    }
    float *xd = upload(h, x), *gid = upload(h, gin), *sdd = upload(h, sd);
    float *gd = alloc<float>(h, T), *od = upload(h, out0);
    ck.expect(gpu_moe_shared_gate_f32(h, xd, gid, gd, T, H), "shared gate");
    ck.expect(gpu_moe_shared_scale_add_f32(h, od, sdd, gd, T, H), "shared add");
    ck.expect(gpu_compute_sync(h), "shared sync");
    ck.close("shared gate", download(h, gd, T), gate, 2e-5, 2e-5);
    ck.close("shared scale add", download(h, od, (size_t)T * H), ref, 2e-5, 2e-5);
    gpu_free(h, xd, (size_t)T * H * 4); gpu_free(h, gid, H * 4); gpu_free(h, sdd, (size_t)T * H * 4);
    gpu_free(h, gd, T * 4); gpu_free(h, od, (size_t)T * H * 4);
}

void benchmark_router(GpuHandle * h) {
    const int T = 256, E = 256, K = 8;
    auto logits = random_f32((size_t)T * E, 1200, -4.0f, 4.0f);
    float *ld = upload(h, logits), *pd = alloc<float>(h, (size_t)T * E);
    int32_t *id = alloc<int32_t>(h, (size_t)T * K);
    float *wd = alloc<float>(h, (size_t)T * K);
    gpu_moe_softmax_f32(h, ld, pd, T, E);
    gpu_moe_topk_renorm_f32(h, pd, id, wd, T, E, K, 6.103515625e-5f, true);
    gpu_compute_sync(h);
    const int iters = 50;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        gpu_moe_softmax_f32(h, ld, pd, T, E);
        gpu_moe_topk_renorm_f32(h, pd, id, wd, T, E, K, 6.103515625e-5f, true);
    }
    gpu_compute_sync(h);
    const double us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("BENCH router_softmax_topk_T256_E256_K8: %.3f us\n", us);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        gpu_moe_router_softmax_topk_f32(
            h, ld, pd, id, wd, T, E, K, 6.103515625e-5f, true);
    }
    gpu_compute_sync(h);
    const double fused_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t1).count() / iters;
    std::printf("BENCH router_softmax_topk_fused_T256_E256_K8: %.3f us\n", fused_us);
    gpu_free(h, ld, logits.size() * 4); gpu_free(h, pd, logits.size() * 4);
    gpu_free(h, id, (size_t)T * K * 4); gpu_free(h, wd, (size_t)T * K * 4);

    const int T1 = 1, iters1 = 1000;
    auto logits1 = random_f32((size_t)T1 * E, 1201, -4.0f, 4.0f);
    float *l1 = upload(h, logits1), *p1 = alloc<float>(h, (size_t)T1 * E);
    int32_t *i1 = alloc<int32_t>(h, (size_t)T1 * K);
    float *w1 = alloc<float>(h, (size_t)T1 * K);
    auto detect_and_run = [&](bool fused) {
        for (int i = 0; i < iters1; ++i) {
            if (fused)
                gpu_moe_router_softmax_topk_f32(
                    h, l1, p1, i1, w1, T1, E, K, 6.103515625e-5f, true);
            else {
                gpu_moe_softmax_f32(h, l1, p1, T1, E);
                gpu_moe_topk_renorm_f32(h, p1, i1, w1, T1, E, K,
                                        6.103515625e-5f, true);
            }
        }
    };
    detect_and_run(false);
    gpu_compute_sync(h);
    auto s0 = std::chrono::steady_clock::now();
    detect_and_run(false);
    gpu_compute_sync(h);
    const double sep1 = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - s0).count() / iters1;
    auto s1 = std::chrono::steady_clock::now();
    detect_and_run(true);
    gpu_compute_sync(h);
    const double fused1 = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - s1).count() / iters1;
    std::printf("BENCH router_softmax_topk_T1_E256_K8: %.3f us\n", sep1);
    std::printf("BENCH router_softmax_topk_fused_T1_E256_K8: %.3f us\n", fused1);
    gpu_free(h, l1, logits1.size() * 4); gpu_free(h, p1, logits1.size() * 4);
    gpu_free(h, i1, (size_t)T1 * K * 4); gpu_free(h, w1, (size_t)T1 * K * 4);
}

}  // namespace

int main() {
    GpuHandle * h = make_handle();
    Checker ck;

    test_router_case(h, ck, 5, 12, 3, 1300, "tiny");
    test_router_case(h, ck, 3, 256, 8, 1310, "qwen_style");
    test_fused_router_case(h, ck, 5, 12, 3, 1500, "fused_tiny");
    test_fused_router_case(h, ck, 3, 256, 8, 1510, "fused_qwen_style");
    test_fused_ties_wide(h, ck);
    test_ties_and_floor(h, ck);
    test_combine(h, ck, 3, 3, 192);
    test_combine(h, ck, 2, 8, 256);
    test_combine(h, ck, 2, 3, 520);  // hidden > 256 must loop, not truncate
    test_shared(h, ck, 4, 192);
    test_shared(h, ck, 3, 256);
    test_shared(h, ck, 2, 520);
    benchmark_router(h);

    // Current W1 scaffold only implements m=1 quantized gpu_matmul.  This call
    // must not synchronize and should report unsupported F32 projection.
    auto x = random_f32(192, 1400);
    auto w = random_f32(12 * 192, 1401);
    float *xd = upload(h, x), *wd = upload(h, w);
    float *logits = alloc<float>(h, 12), *probs = alloc<float>(h, 12);
    int32_t *ids = alloc<int32_t>(h, 3); float *weights = alloc<float>(h, 3);
    const bool full_router = gpu_moe_router_f32(
        h, xd, wd, 0, 1, 192, 12, logits, probs, ids, weights, 3,
        6.103515625e-5f, true);
    std::printf("DEPENDENCY gpu_moe_router_f32 F32 m=1 supported=%d (W1 F32/BF16/m>1)\n",
                full_router ? 1 : 0);
    gpu_free(h, xd, 192 * 4); gpu_free(h, wd, 12 * 192 * 4);
    gpu_free(h, logits, 12 * 4); gpu_free(h, probs, 12 * 4);
    gpu_free(h, ids, 3 * 4); gpu_free(h, weights, 3 * 4);

    print_backend_stats(h, "test_gpu_moe");
    gpu_destroy(h);
    std::printf("test_gpu_moe: checks=%d failures=%d max_abs_seen=%.6e\n",
                ck.checks, ck.failures, ck.max_abs_seen);
    return ck.failures ? 1 : 0;
}
