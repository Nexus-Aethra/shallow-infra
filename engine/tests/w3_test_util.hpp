// Shared helpers for W3 GPU operator tests.  Test-only; not part of the engine
// production API.  Setup/verification copies are allowed at test boundaries;
// production ops themselves never synchronize or copy.
#pragma once

#include "../gpu/gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace w3test {

struct Checker {
    int failures = 0;
    int checks = 0;
    double max_abs_seen = 0.0;

    void expect(bool ok, const std::string & what) {
        ++checks;
        if (!ok) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        }
    }

    template <typename T>
    void close(const std::string & name, const std::vector<T> & got,
               const std::vector<T> & ref, double atol = 1e-4,
               double rtol = 1e-4) {
        ++checks;
        if (got.size() != ref.size()) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s size %zu != %zu\n", name.c_str(),
                         got.size(), ref.size());
            return;
        }
        double max_abs = 0.0;
        double max_rel = 0.0;
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double a = static_cast<double>(got[i]);
            const double b = static_cast<double>(ref[i]);
            const double abs_err = std::fabs(a - b);
            const double rel_err = abs_err / std::max(1e-12, std::fabs(b));
            max_abs = std::max(max_abs, abs_err);
            max_rel = std::max(max_rel, rel_err);
            const double tol = atol + rtol * std::fabs(b);
            if (abs_err > tol) {
                if (bad < 5) {
                    std::fprintf(stderr, "  [%zu] got=%.9g ref=%.9g abs=%.3e\n",
                                 i, a, b, abs_err);
                }
                ++bad;
            }
        }
        max_abs_seen = std::max(max_abs_seen, max_abs);
        if (bad) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s max_abs=%.6e max_rel=%.6e bad=%zu/%zu\n",
                         name.c_str(), max_abs, max_rel, bad, got.size());
        } else {
            std::printf("PASS: %s max_abs=%.6e max_rel=%.6e n=%zu\n",
                         name.c_str(), max_abs, max_rel, got.size());
        }
    }

    void close_i32(const std::string & name, const std::vector<int32_t> & got,
                   const std::vector<int32_t> & ref) {
        ++checks;
        bool ok = got.size() == ref.size();
        size_t first = 0;
        if (ok) {
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != ref[i]) { ok = false; first = i; break; }
            }
        }
        if (!ok) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s size=%zu/%zu first=%zu got=%d ref=%d\n",
                         name.c_str(), got.size(), ref.size(), first,
                         got.empty() ? 0 : got[first], ref.empty() ? 0 : ref[first]);
        } else {
            std::printf("PASS: %s n=%zu\n", name.c_str(), got.size());
        }
    }
};

inline si::GpuHandle * make_handle() {
    char err[256] = {0};
    si::GpuHandle * h = si::gpu_create_hip(err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "gpu_create_hip: %s\n", err);
        std::exit(2);
    }
    return h;
}

template <typename T>
T * upload(si::GpuHandle * h, const std::vector<T> & host) {
    void * p = si::gpu_upload(h, host.data(), host.size() * sizeof(T));
    return static_cast<T *>(p);
}

template <typename T>
T * alloc(si::GpuHandle * h, size_t n) {
    return static_cast<T *>(si::gpu_alloc(h, n * sizeof(T)));
}

template <typename T>
std::vector<T> download(si::GpuHandle * h, const T * dev, size_t n) {
    std::vector<T> out(n);
    if (!si::gpu_d2h_sync(h, out.data(), dev, n * sizeof(T))) {
        std::fprintf(stderr, "gpu_d2h_sync failed for %zu elements\n", n);
        std::exit(3);
    }
    return out;
}

inline void print_backend_stats(si::GpuHandle * h, const char * tag) {
    si::GpuBackendStats stats{};
    if (si::gpu_stats(h, &stats)) {
        std::printf("STATS %s peak_bytes=%llu live_bytes=%llu h2d_bytes=%llu "
                    "d2h_bytes=%llu compute_ops=%llu host_syncs=%llu\n",
                    tag,
                    static_cast<unsigned long long>(stats.device_bytes_peak),
                    static_cast<unsigned long long>(stats.device_bytes_live),
                    static_cast<unsigned long long>(stats.h2d_bytes),
                    static_cast<unsigned long long>(stats.d2h_bytes),
                    static_cast<unsigned long long>(stats.compute_ops),
                    static_cast<unsigned long long>(stats.host_syncs));
    }
}

inline std::vector<float> random_f32(size_t n, uint32_t seed,
                                     float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto & x : v) x = dist(rng);
    return v;
}

inline std::vector<int32_t> random_i32(size_t n, uint32_t seed, int lo, int hi) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int32_t> v(n);
    for (auto & x : v) x = dist(rng);
    return v;
}

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float silu_f32(float x) { return x * sigmoid_f32(x); }

inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline void cpu_rmsnorm(const float * x, const float * w, float * y,
                        int rows, int n, float eps, int w_row_stride) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = x[(size_t)r * n + i];
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(float(ss / n) + eps);
        for (int i = 0; i < n; ++i) {
            const size_t idx = (size_t)r * n + i;
            const float wv = w ? w[(w_row_stride ? (size_t)r * w_row_stride : 0) + i] : 1.0f;
            y[idx] = x[idx] * inv * wv;
        }
    }
}

inline void cpu_l2norm_inplace(float * x, int rows, int n, float eps) {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = x[(size_t)r * n + i];
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(float(ss) + eps);
        for (int i = 0; i < n; ++i) x[(size_t)r * n + i] *= inv;
    }
}

inline double max_abs_diff(const std::vector<float> & a,
                           const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

}  // namespace w3test
