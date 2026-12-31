// W3 PLE gate/normalization/depthwise-conv/history tests over multiple steps.
#include "../gpu/gpu_ple.hpp"
#include "../gpu/gpu_vec.hpp"
#include "w3_test_util.hpp"

#include <chrono>
#include <cmath>
#include <vector>

using namespace si;
using namespace w3test;

namespace {

struct PleStepRef {
    std::vector<float> key;
    std::vector<float> qnorm;
    std::vector<float> gated;
    std::vector<float> xnorm;
    std::vector<float> conv_out;
    std::vector<float> gate;
};

PleStepRef cpu_ple_step(const PleDims & d, const float * key_in,
                        const float * value, const float * norm_key,
                        const float * norm_q, const float * norm_conv,
                        const float * conv_w, std::vector<float> & res,
                        std::vector<float> & hist) {
    const int C = d.hc, D = d.hidden, cd = C * D;
    const int hl = ple_hist_len(d);
    PleStepRef r;
    r.key.assign(key_in, key_in + cd);
    r.qnorm.resize(cd); r.gated.resize(cd); r.xnorm.resize(cd);
    r.conv_out.resize(cd); r.gate.resize(C);

    cpu_rmsnorm(r.key.data(), norm_key, r.key.data(), C, D, d.eps, D);
    cpu_rmsnorm(res.data(), norm_q, r.qnorm.data(), C, D, d.eps, D);

    for (int c = 0; c < C; ++c) {
        const size_t off = (size_t)c * D;
        double dot = 0.0;
        for (int i = 0; i < D; ++i) dot += double(r.key[off + i]) * r.qnorm[off + i];
        const float s = float(dot) / std::sqrt(float(D));
        const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
        const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float g = sigmoid_f32(sign * mag);
        r.gate[c] = g;
        for (int i = 0; i < D; ++i) r.gated[off + i] = value[i] * g;
    }

    cpu_rmsnorm(r.gated.data(), norm_conv, r.xnorm.data(), C, D, d.eps, D);

    for (int ch = 0; ch < cd; ++ch) {
        float * h = hist.data() + (size_t)ch * hl;
        const float * w = conv_w + (size_t)ch * d.conv_k;
        const float cur = r.xnorm[ch];
        float y = w[d.conv_k - 1] * cur;
        for (int k = 0; k + 1 < d.conv_k; ++k) y += w[k] * h[k * d.ngram];
        for (int i = 0; i + 1 < hl; ++i) h[i] = h[i + 1];
        h[hl - 1] = cur;
        const float cv = silu_f32(y);
        r.conv_out[ch] = cv;
        res[ch] += r.gated[ch] + cv;
    }
    return r;
}

void run_ple_case(GpuHandle * h, Checker & ck, const PleDims & d, int T,
                  uint32_t seed, const std::string & label, bool bench) {
    const int cd = ple_hc_dim(d), D = d.hidden, hl = ple_hist_len(d);
    const size_t hist_n = (size_t)cd * hl;

    auto res0 = random_f32(cd, seed, -0.5f, 0.5f);
    auto hist0 = random_f32(hist_n, seed + 1, -0.2f, 0.2f);
    auto key_all = random_f32((size_t)T * cd, seed + 2, -0.8f, 0.8f);
    auto value_all = random_f32((size_t)T * D, seed + 3, -0.8f, 0.8f);
    auto nk = random_f32(cd, seed + 4, 0.85f, 1.15f);
    auto nq = random_f32(cd, seed + 5, 0.85f, 1.15f);
    auto nc = random_f32(cd, seed + 6, 0.85f, 1.15f);
    auto cw = random_f32((size_t)cd * d.conv_k, seed + 7, -0.25f, 0.25f);

    std::vector<float> cpu_res = res0, cpu_hist = hist0;
    std::vector<PleStepRef> oracle(T);
    for (int t = 0; t < T; ++t)
        oracle[t] = cpu_ple_step(d, key_all.data() + (size_t)t * cd,
                                 value_all.data() + (size_t)t * D,
                                 nk.data(), nq.data(), nc.data(), cw.data(),
                                 cpu_res, cpu_hist);

    float *res_d = upload(h, res0), *hist_d = upload(h, hist0);
    float *key_d = upload(h, key_all), *val_d = upload(h, value_all);
    float *nk_d = upload(h, nk), *nq_d = upload(h, nq), *nc_d = upload(h, nc);
    float *cw_d = upload(h, cw);
    float *qnorm_d = alloc<float>(h, cd), *gated_d = alloc<float>(h, (size_t)T * cd);
    float *xnorm_d = alloc<float>(h, cd), *conv_d = alloc<float>(h, (size_t)T * cd);
    float *gate_d = alloc<float>(h, (size_t)T * d.hc);

    for (int t = 0; t < T; ++t) {
        float *key_t = key_d + (size_t)t * cd;
        float *val_t = val_d + (size_t)t * D;
        float *gated_t = gated_d + (size_t)t * cd;
        float *conv_t = conv_d + (size_t)t * cd;
        float *gate_t = gate_d + (size_t)t * d.hc;
        ck.expect(gpu_rmsnorm_f32(h, key_t, nk_d, key_t, d.hc, D, d.eps, D), "ple key norm");
        ck.expect(gpu_rmsnorm_f32(h, res_d, nq_d, qnorm_d, d.hc, D, d.eps, D), "ple qnorm");
        ck.expect(gpu_ple_gate_f32(h, key_t, qnorm_d, val_t, gated_t, gate_t, d), "ple gate");
        ck.expect(gpu_rmsnorm_f32(h, gated_t, nc_d, xnorm_d, d.hc, D, d.eps, D), "ple conv norm");
        ck.expect(gpu_ple_conv_residual_f32(h, xnorm_d, gated_t, cw_d, hist_d,
                                            res_d, conv_t, d), "ple conv");
    }
    ck.expect(gpu_compute_sync(h), "ple sync");

    auto got_res = download(h, res_d, cd);
    auto got_hist = download(h, hist_d, hist_n);
    auto got_gated = download(h, gated_d, (size_t)T * cd);
    auto got_conv = download(h, conv_d, (size_t)T * cd);
    auto got_gate = download(h, gate_d, (size_t)T * d.hc);
    for (int t = 0; t < T; ++t) {
        const std::string p = label + " t=" + std::to_string(t);
        ck.close(p + " gate", std::vector<float>(got_gate.begin() + t * d.hc,
                                                 got_gate.begin() + (t + 1) * d.hc),
                 oracle[t].gate, 2e-5, 2e-5);
        ck.close(p + " gated", std::vector<float>(got_gated.begin() + t * cd,
                                                  got_gated.begin() + (t + 1) * cd),
                 oracle[t].gated, 2e-4, 2e-4);
        ck.close(p + " conv", std::vector<float>(got_conv.begin() + t * cd,
                                                 got_conv.begin() + (t + 1) * cd),
                 oracle[t].conv_out, 2e-4, 2e-4);
    }
    ck.close(label + " final res", got_res, cpu_res, 3e-4, 3e-4);
    ck.close(label + " final hist", got_hist, cpu_hist, 3e-4, 3e-4);

    if (bench) {
        const int iters = 100;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            float *key_t = key_d;
            gpu_rmsnorm_f32(h, key_t, nk_d, key_t, d.hc, D, d.eps, D);
            gpu_rmsnorm_f32(h, res_d, nq_d, qnorm_d, d.hc, D, d.eps, D);
            gpu_ple_gate_f32(h, key_t, qnorm_d, val_d, gated_d, gate_d, d);
            gpu_rmsnorm_f32(h, gated_d, nc_d, xnorm_d, d.hc, D, d.eps, D);
            gpu_ple_conv_residual_f32(h, xnorm_d, gated_d, cw_d, hist_d,
                                      res_d, conv_d, d);
        }
        gpu_compute_sync(h);
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("BENCH ple_step_%s C=%d D=%d convk=%d ngram=%d: %.3f us\n",
                    label.c_str(), d.hc, D, d.conv_k, d.ngram, us);
    }

    gpu_free(h, res_d, cd * 4); gpu_free(h, hist_d, hist_n * 4);
    gpu_free(h, key_d, (size_t)T * cd * 4); gpu_free(h, val_d, (size_t)T * D * 4);
    gpu_free(h, nk_d, cd * 4); gpu_free(h, nq_d, cd * 4); gpu_free(h, nc_d, cd * 4);
    gpu_free(h, cw_d, (size_t)cd * d.conv_k * 4);
    gpu_free(h, qnorm_d, cd * 4); gpu_free(h, gated_d, (size_t)T * cd * 4);
    gpu_free(h, xnorm_d, cd * 4); gpu_free(h, conv_d, (size_t)T * cd * 4);
    gpu_free(h, gate_d, (size_t)T * d.hc * 4);
}

}  // namespace

int main() {
    GpuHandle * h = make_handle();
    Checker ck;

    PleDims tiny{2, 64, 64, 3, 2, 1e-6f};
    run_ple_case(h, ck, tiny, 4, 1500, "tiny", true);

    PleDims qwen_style{4, 2048, 2048, 4, 3, 1e-6f};
    run_ple_case(h, ck, qwen_style, 4, 1510, "qwen_style", true);

    // Full projection wrapper depends on W1 F32 gpu_matmul; current scaffold
    // should fail without host synchronization.
    PleDims d{2, 64, 64, 3, 2, 1e-6f};
    auto emb = random_f32(64, 1600);
    auto kw = random_f32(128 * 64, 1601), vw = random_f32(64 * 64, 1602);
    float *ed = upload(h, emb), *kwd = upload(h, kw), *vwd = upload(h, vw);
    float *res = alloc<float>(h, 128), *hist = alloc<float>(h, 128 * 4);
    float *key = alloc<float>(h, 128), *val = alloc<float>(h, 64);
    float *qnorm = alloc<float>(h, 128), *gated = alloc<float>(h, 128);
    float *xnorm = alloc<float>(h, 128), *conv = alloc<float>(h, 128);
    float *gate = alloc<float>(h, 2);
    auto nw = random_f32(128, 1603);
    float * nwd = upload(h, nw);
    auto cw = random_f32(128 * 3, 1604);
    float * cwd = upload(h, cw);
    const bool full = gpu_ple_apply_f32(
        h, ed, kwd, 0, vwd, 0, nwd, nwd, nwd, cwd, hist, res, key, val,
        qnorm, gated, xnorm, conv, gate, d);
    std::printf("DEPENDENCY gpu_ple_apply_f32 F32 matmul supported=%d (W1 F32/BF16)\n",
                full ? 1 : 0);
    gpu_free(h, ed, 64 * 4);
    gpu_free(h, kwd, 128 * 64 * 4);
    gpu_free(h, vwd, 64 * 64 * 4);
    gpu_free(h, res, 128 * 4);
    gpu_free(h, hist, 128 * 4 * 4);
    gpu_free(h, key, 128 * 4);
    gpu_free(h, val, 64 * 4);
    gpu_free(h, qnorm, 128 * 4);
    gpu_free(h, gated, 128 * 4);
    gpu_free(h, xnorm, 128 * 4);
    gpu_free(h, conv, 128 * 4);
    gpu_free(h, gate, 2 * 4);
    gpu_free(h, nwd, 128 * 4);
    gpu_free(h, cwd, 128 * 3 * 4);
    print_backend_stats(h, "test_gpu_ple");
    gpu_destroy(h);
    std::printf("test_gpu_ple: checks=%d failures=%d max_abs_seen=%.6e\n",
                ck.checks, ck.failures, ck.max_abs_seen);
    return ck.failures ? 1 : 0;
}
