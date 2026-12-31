#include "core/qwen4_math.hpp"

#include <algorithm>
#include <cmath>

namespace si {

float sigmoidf_fast(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

float siluf(float x) {
    return x * sigmoidf_fast(x);
}

float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

int argmax_vec(const std::vector<float> & v) {
    int best = 0;
    for (int i = 1; i < (int)v.size(); ++i)
        if (v[(size_t)i] > v[(size_t)best]) best = i;
    return best;
}

void rmsnorm(const float * x, const float * w, int n, float eps, float * y) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

void rmsnorm_inplace(float * x, const float * w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) x[i] *= inv;
    }
}

void l2norm_inplace(float * x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(float(ss) + eps);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// NEOX partial RoPE. Qwen4 text positions have identical axes, so IMRoPE reduces to this.
void rope_partial(float * x, int head_dim, int pos, int rope_dim, float freq_base) {
    (void)head_dim;
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dim));
    float theta = float(pos);
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i]        = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

} // namespace si
