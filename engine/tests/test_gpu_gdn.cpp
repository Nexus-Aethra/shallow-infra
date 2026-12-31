// W3 GDN step/chunk oracle tests, including T=4 continuity and rectangular
// tiny-synth-style state dimensions.
#include "../gpu/gpu_gdn.hpp"
#include "w3_test_util.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace si;
using namespace w3test;

namespace {

struct GdnHostResult {
    std::vector<float> beta;
    std::vector<float> decay;
    std::vector<float> conv_out;
    std::vector<float> delta;
    std::vector<float> gated;
};

GdnHostResult cpu_gdn_step(const GdnDims & d, const float * qkvz,
                           const float * ba, const std::vector<float> & dt_bias,
                           const std::vector<float> & ssm_a,
                           const std::vector<float> & conv_w,
                           const std::vector<float> & ssm_norm,
                           std::vector<float> & state,
                           std::vector<float> & hist) {
    const int nv = d.n_v_heads, nk = d.n_k_heads;
    const int qk = d.qk_dim, vd = d.v_dim;
    const int qk_total = nk * qk;
    const int channels = gdn_conv_channels(d);
    const int hist_len = d.conv_k - 1;
    GdnHostResult r;
    r.beta.resize(nv); r.decay.resize(nv); r.conv_out.resize(channels);
    r.delta.assign(nv * vd, 0.0f); r.gated.resize(nv * vd);

    for (int h = 0; h < nv; ++h) {
        r.beta[h] = sigmoid_f32(ba[h]);
        const float alpha = softplus_f32(ba[nv + h] + dt_bias[h]) * ssm_a[h];
        r.decay[h] = std::exp(alpha);
    }

    for (int ch = 0; ch < channels; ++ch) {
        float * hp = hist.data() + (size_t)ch * hist_len;
        const float * wp = conv_w.data() + (size_t)ch * d.conv_k;
        float y = wp[d.conv_k - 1] * qkvz[ch];
        for (int k = 0; k < hist_len; ++k) y += wp[k] * hp[k];
        for (int i = 0; i + 1 < hist_len; ++i) hp[i] = hp[i + 1];
        hp[hist_len - 1] = qkvz[ch];
        r.conv_out[ch] = silu_f32(y);
    }

    cpu_l2norm_inplace(r.conv_out.data(), nk, qk, d.eps);
    cpu_l2norm_inplace(r.conv_out.data() + qk_total, nk, qk, d.eps);

    const float scale = d.attn_scale > 0.0f
        ? d.attn_scale : 1.0f / std::sqrt(float(d.state_cols));
    for (int hv = 0; hv < nv; ++hv) {
        const int qkh = hv % nk;
        const float * qh = r.conv_out.data() + (size_t)qkh * qk;
        const float * kh = r.conv_out.data() + qk_total + (size_t)qkh * qk;
        const float * vh = r.conv_out.data() + 2 * qk_total + (size_t)hv * vd;
        float * M = state.data() + (size_t)hv * d.state_rows * d.state_cols;
        float * outh = r.delta.data() + (size_t)hv * vd;
        for (int j = 0; j < vd; ++j) {
            float * row = M + (size_t)j * d.state_cols;
            double dot = 0.0;
            for (int i = 0; i < qk; ++i) {
                row[i] *= r.decay[hv];
                dot += double(row[i]) * kh[i];
            }
            const float delta = float((double(vh[j]) - dot) * double(r.beta[hv]));
            double odot = 0.0;
            for (int i = 0; i < qk; ++i) {
                row[i] += delta * kh[i];
                odot += double(row[i]) * qh[i];
            }
            outh[j] = float(odot * scale);
        }
    }

    for (int hv = 0; hv < nv; ++hv) {
        const float * x = r.delta.data() + (size_t)hv * vd;
        const float * z = qkvz + channels + (size_t)hv * vd;
        double ss = 0.0;
        for (int i = 0; i < vd; ++i) ss += double(x[i]) * x[i];
        const float inv = 1.0f / std::sqrt(float(ss / vd) + d.eps);
        for (int i = 0; i < vd; ++i)
            r.gated[(size_t)hv * vd + i] =
                x[i] * inv * ssm_norm[i] * sigmoid_f32(z[i]);
    }
    return r;
}

struct GdnBuffers {
    float *state = nullptr, *hist = nullptr, *qkvz = nullptr, *ba = nullptr;
    float *beta = nullptr, *decay = nullptr, *conv = nullptr;
    float *delta = nullptr, *gated = nullptr;
};

GdnBuffers alloc_gdn(GpuHandle * h, const GdnDims & d, int T) {
    GdnBuffers b;
    const int width = gdn_qkvz_width(d);
    b.state = alloc<float>(h, gdn_state_elements(d));
    b.hist = alloc<float>(h, gdn_conv_hist_elements(d));
    b.qkvz = alloc<float>(h, (size_t)T * width);
    b.ba = alloc<float>(h, (size_t)T * 2 * d.n_v_heads);
    b.beta = alloc<float>(h, (size_t)T * d.n_v_heads);
    b.decay = alloc<float>(h, (size_t)T * d.n_v_heads);
    b.conv = alloc<float>(h, (size_t)T * gdn_conv_channels(d));
    b.delta = alloc<float>(h, (size_t)T * gdn_gated_width(d));
    b.gated = alloc<float>(h, (size_t)T * gdn_gated_width(d));
    return b;
}

void free_gdn(GpuHandle * h, const GdnBuffers & b, const GdnDims & d, int T) {
    gpu_free(h, b.state, gdn_state_bytes(d));
    gpu_free(h, b.hist, gdn_conv_hist_bytes(d));
    gpu_free(h, b.qkvz, (size_t)T * gdn_qkvz_width(d) * 4);
    gpu_free(h, b.ba, (size_t)T * 2 * d.n_v_heads * 4);
    gpu_free(h, b.beta, (size_t)T * d.n_v_heads * 4);
    gpu_free(h, b.decay, (size_t)T * d.n_v_heads * 4);
    gpu_free(h, b.conv, (size_t)T * gdn_conv_channels(d) * 4);
    gpu_free(h, b.delta, (size_t)T * gdn_gated_width(d) * 4);
    gpu_free(h, b.gated, (size_t)T * gdn_gated_width(d) * 4);
}

void run_gdn_case(GpuHandle * h, Checker & ck, const GdnDims & d, int T,
                  uint32_t seed, const std::string & label, bool benchmark) {
    const int nv = d.n_v_heads, width = gdn_qkvz_width(d);
    const int channels = gdn_conv_channels(d), gw = gdn_gated_width(d);
    const int vd = d.v_dim;
    const size_t state_n = gdn_state_elements(d), hist_n = gdn_conv_hist_elements(d);

    auto state0 = random_f32(state_n, seed, -0.08f, 0.08f);
    auto hist0 = random_f32(hist_n, seed + 1, -0.08f, 0.08f);
    auto qkvz = random_f32((size_t)T * width, seed + 2, -0.7f, 0.7f);
    auto ba = random_f32((size_t)T * 2 * nv, seed + 3, -1.2f, 1.2f);
    auto dt = random_f32(nv, seed + 4, -0.2f, 0.2f);
    auto sa = random_f32(nv, seed + 5, -0.08f, 0.08f);
    auto cw = random_f32((size_t)channels * d.conv_k, seed + 6, -0.25f, 0.25f);
    auto norm = random_f32(vd, seed + 7, 0.85f, 1.15f);

    std::vector<float> cpu_state = state0, cpu_hist = hist0;
    std::vector<GdnHostResult> oracle(T);
    for (int t = 0; t < T; ++t) {
        oracle[t] = cpu_gdn_step(d, qkvz.data() + (size_t)t * width,
                                ba.data() + (size_t)t * 2 * nv, dt, sa, cw, norm,
                                cpu_state, cpu_hist);
    }

    // T sequential T=1 launches.
    GdnBuffers bs = alloc_gdn(h, d, T);
    float *state_s = upload(h, state0), *hist_s = upload(h, hist0);
    float *qkvz_s = upload(h, qkvz), *ba_s = upload(h, ba);
    float *dt_d = upload(h, dt), *sa_d = upload(h, sa), *cw_d = upload(h, cw), *norm_d = upload(h, norm);
    for (int t = 0; t < T; ++t) {
        const bool ok = gpu_gdn_step_f32(
            h, qkvz_s + (size_t)t * width, ba_s + (size_t)t * 2 * nv,
            dt_d, sa_d, cw_d, norm_d, state_s, hist_s,
            bs.beta + (size_t)t * nv, bs.decay + (size_t)t * nv,
            bs.conv + (size_t)t * channels, bs.delta + (size_t)t * gw,
            bs.gated + (size_t)t * gw, d);
        ck.expect(ok, label + " step enqueue");
    }
    ck.expect(gpu_compute_sync(h), label + " step sync");
    auto step_state = download(h, state_s, state_n);
    auto step_hist = download(h, hist_s, hist_n);
    auto step_gated = download(h, bs.gated, (size_t)T * gw);
    auto step_conv = download(h, bs.conv, (size_t)T * channels);
    auto step_delta = download(h, bs.delta, (size_t)T * gw);
    auto step_beta = download(h, bs.beta, (size_t)T * nv);

    // T=4 chunk launch from the same initial state.
    GdnBuffers bc = alloc_gdn(h, d, T);
    float *state_c = upload(h, state0), *hist_c = upload(h, hist0);
    ck.expect(gpu_gdn_chunk_f32(h, qkvz_s, width, ba_s, 2 * nv, dt_d, sa_d,
                                cw_d, norm_d, state_c, hist_c, bc.beta, bc.decay,
                                bc.conv, bc.delta, bc.gated, T, d),
              label + " chunk enqueue");
    ck.expect(gpu_compute_sync(h), label + " chunk sync");
    auto chunk_state = download(h, state_c, state_n);
    auto chunk_hist = download(h, hist_c, hist_n);
    auto chunk_gated = download(h, bc.gated, (size_t)T * gw);
    auto chunk_conv = download(h, bc.conv, (size_t)T * channels);
    auto chunk_delta = download(h, bc.delta, (size_t)T * gw);

    for (int t = 0; t < T; ++t) {
        const std::string p = label + " t=" + std::to_string(t);
        ck.close(p + " beta", std::vector<float>(step_beta.begin() + t * nv,
                                                 step_beta.begin() + (t + 1) * nv),
                 oracle[t].beta, 1e-5, 1e-5);
        ck.close(p + " conv", std::vector<float>(step_conv.begin() + t * channels,
                                                 step_conv.begin() + (t + 1) * channels),
                 oracle[t].conv_out, 2e-4, 2e-4);
        ck.close(p + " delta", std::vector<float>(step_delta.begin() + t * gw,
                                                  step_delta.begin() + (t + 1) * gw),
                 oracle[t].delta, 2e-4, 2e-4);
        ck.close(p + " gated", std::vector<float>(step_gated.begin() + t * gw,
                                                  step_gated.begin() + (t + 1) * gw),
                 oracle[t].gated, 2e-4, 2e-4);
        ck.close(p + " chunk-gated", std::vector<float>(chunk_gated.begin() + t * gw,
                                                         chunk_gated.begin() + (t + 1) * gw),
                 oracle[t].gated, 2e-4, 2e-4);
        ck.close(p + " chunk-vs-step gated",
                 std::vector<float>(chunk_gated.begin() + t * gw, chunk_gated.begin() + (t + 1) * gw),
                 std::vector<float>(step_gated.begin() + t * gw, step_gated.begin() + (t + 1) * gw),
                 1e-5, 1e-5);
    }
    ck.close(label + " final state", step_state, cpu_state, 3e-4, 3e-4);
    ck.close(label + " chunk final state", chunk_state, cpu_state, 3e-4, 3e-4);
    ck.close(label + " state continuity", chunk_state, step_state, 1e-5, 1e-5);
    ck.close(label + " final hist", step_hist, cpu_hist, 2e-4, 2e-4);
    ck.close(label + " chunk hist", chunk_hist, step_hist, 1e-5, 1e-5);

    if (benchmark) {
        const int iters = 50;
        gpu_gdn_step_f32(h, qkvz_s, ba_s, dt_d, sa_d, cw_d, norm_d, state_s, hist_s,
                         bs.beta, bs.decay, bs.conv, bs.delta, bs.gated, d);
        gpu_compute_sync(h);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            gpu_gdn_step_f32(h, qkvz_s, ba_s, dt_d, sa_d, cw_d, norm_d, state_s, hist_s,
                             bs.beta, bs.decay, bs.conv, bs.delta, bs.gated, d);
        gpu_compute_sync(h);
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("BENCH gdn_step_%s nv=%d qk=%d v=%d state=%dx%d convk=%d: %.3f us\n",
                    label.c_str(), nv, d.qk_dim, vd, d.state_rows, d.state_cols,
                    d.conv_k, us);
    }

    gpu_free(h, state_s, state_n * 4); gpu_free(h, hist_s, hist_n * 4);
    gpu_free(h, qkvz_s, (size_t)T * width * 4); gpu_free(h, ba_s, (size_t)T * 2 * nv * 4);
    gpu_free(h, dt_d, nv * 4); gpu_free(h, sa_d, nv * 4); gpu_free(h, cw_d, channels * d.conv_k * 4);
    gpu_free(h, norm_d, vd * 4);
    free_gdn(h, bs, d, T); free_gdn(h, bc, d, T);
    gpu_free(h, state_c, state_n * 4); gpu_free(h, hist_c, hist_n * 4);
}

}  // namespace

int main() {
    GpuHandle * h = make_handle();
    Checker ck;

    GdnDims tiny;
    tiny.n_v_heads = 8; tiny.n_k_heads = 4; tiny.group_count = 4;
    tiny.qk_dim = 32; tiny.v_dim = 24; tiny.state_rows = 24; tiny.state_cols = 32;
    tiny.conv_k = 3; tiny.eps = 1e-6f; tiny.attn_scale = 0.0f;
    run_gdn_case(h, ck, tiny, 4, 800, "tiny", true);

    GdnDims qwen;
    qwen.n_v_heads = 32; qwen.n_k_heads = 16; qwen.group_count = 16;
    qwen.qk_dim = 128; qwen.v_dim = 128; qwen.state_rows = 128; qwen.state_cols = 128;
    qwen.conv_k = 4; qwen.eps = 1e-6f; qwen.attn_scale = 0.0f;
    run_gdn_case(h, ck, qwen, 4, 810, "qwen_style", true);

    print_backend_stats(h, "test_gpu_gdn");
    gpu_destroy(h);
    std::printf("test_gpu_gdn: checks=%d failures=%d max_abs_seen=%.6e\n",
                ck.checks, ck.failures, ck.max_abs_seen);
    return ck.failures ? 1 : 0;
}
