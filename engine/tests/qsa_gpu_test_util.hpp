// Shared helpers for W2 QSA GPU tests (indexer + paged attention).
// Test-only header: GPU handle lifecycle, device buffers, upload/readback,
// comparison, ModelSpec loading and wall-clock batched timing.
//
// Compliance (frozen VramManager / gpu_hip.cpp contract): this header makes
// NO direct HIP runtime calls — no hipMalloc/hipFree/hipMemGetInfo, no stream/
// event/copy API.  Buffers come from si::gpu_alloc/gpu_free (which W1 routes to
// the VramManager TestScratch pool), copies use the si::gpu_*_sync helpers,
// and timing drains via si::gpu_compute_sync.  Physical VRAM bytes are read
// from `rocm-smi --showmeminfo vram` by run_w2_tests.sh.
#pragma once

#include "../gpu/gpu.hpp"
#include "../model/model_spec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace qsa_test {

inline int g_fail = 0;

#define QSA_CHECK(cond)                                                                          \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            ++::qsa_test::g_fail;                                                                \
        }                                                                                        \
    } while (0)

#define QSA_CHECK_EQ(a, b)                                                                       \
    do {                                                                                         \
        auto _va = (a);                                                                          \
        auto _vb = (b);                                                                          \
        if (!(_va == _vb)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__, __LINE__,   \
                         #a, #b, (long long)_va, (long long)_vb);                               \
            ++::qsa_test::g_fail;                                                                \
        }                                                                                        \
    } while (0)

struct Dev {
    si::GpuHandle * h = nullptr;
    bool ok = false;

    bool init() {
        char err[256] = {0};
        h = si::gpu_create_hip(err, sizeof(err));
        if (!h) {
            std::fprintf(stderr, "gpu_create_hip failed: %s\n", err);
            return false;
        }
        ok = true;
        // Physical VRAM total/free is reported by run_w2_tests.sh via
        // `rocm-smi --showmeminfo vram` (authoritative: 17163091968 B total).
        // Tests must not call hipMemGetInfo directly: VramManager is the sole
        // owner of hipMalloc/hipFree/hipMemGetInfo in production.
        std::printf("[dev] HIP device ready (16GB-class MI50; VRAM budget per "
                    "rocm-smi --showmeminfo vram / VramManager)\n");
        return true;
    }
    ~Dev() {
        if (h) si::gpu_destroy(h);
    }
    void * alloc(size_t nbytes) {
        void * p = si::gpu_alloc(h, nbytes);
        if (!p) std::fprintf(stderr, "gpu_alloc(%zu) failed\n", nbytes);
        return p;
    }
    template <class T>
    T * alloc(size_t n) {
        return static_cast<T *>(alloc(n * sizeof(T)));
    }
    void free(void * p, size_t nbytes) { si::gpu_free(h, p, nbytes); }
    bool upload(void * dst, const void * src, size_t nbytes) {
        return si::gpu_h2d_sync(h, dst, src, nbytes);
    }
    template <class T>
    bool upload(T * dst, const std::vector<T> & v) {
        return upload(dst, v.data(), v.size() * sizeof(T));
    }
    bool read(void * dst_host, const void * src_dev, size_t nbytes) {
        return si::gpu_d2h_sync(h, dst_host, src_dev, nbytes);
    }
    template <class T>
    std::vector<T> read(const T * src, size_t n) {
        std::vector<T> out(n);
        if (n == 0) return out;  // e.g. zero completed pools for n_cells < kpool
        if (!read(out.data(), src, n * sizeof(T))) {
            std::fprintf(stderr, "d2h read failed for %zu elements\n", n);
        }
        return out;
    }
    void sync() { si::gpu_compute_sync(h); }
};

inline void fill_rand(std::vector<float> & v, uint32_t seed, float scale = 0.5f,
                      float mean = 0.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(mean, scale);
    for (auto & x : v) x = nd(rng);
}

inline void fill_rand(std::vector<int32_t> & v, uint32_t seed, int lo, int hi) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> ud(lo, hi);
    for (auto & x : v) x = ud(rng);
}

// Max absolute difference; optionally reports the argmax index and the value.
inline double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b,
                          size_t * arg = nullptr, float * va = nullptr, float * vb = nullptr) {
    double worst = 0.0;
    size_t wi = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > worst) {
            worst = d;
            wi = i;
        }
    }
    if (arg) *arg = wi;
    if (va) *va = a.empty() ? 0.0f : a[wi];
    if (vb) *vb = b.empty() ? 0.0f : b[wi];
    return worst;
}

inline double max_rel_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double worst = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double den = std::max(1e-6, std::fabs(static_cast<double>(b[i])));
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]) / den);
    }
    return worst;
}

inline bool same_int_vec(const std::vector<int32_t> & a, const std::vector<int> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return false;
    return true;
}

// Note: on gfx906 Linux int32_t is `int`, so a single vector<int> overload
// covers both std::vector<int> and std::vector<int32_t>.
inline std::string int_vec_str(const std::vector<int> & v, size_t max_show = 24) {
    std::string s = "[";
    for (size_t i = 0; i < v.size() && i < max_show; ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    if (v.size() > max_show) s += ",...";
    s += "]";
    return s;
}

inline si::ModelSpec load_spec(const std::string & file) {
    si::ModelSpec spec;
    std::string err;
    const std::string path = "../configs/" + file + ".json";
    if (!si::load_model_spec_file(path, spec, &err)) {
        std::fprintf(stderr, "FATAL: cannot load %s: %s\n", path.c_str(), err.c_str());
    }
    return spec;
}

// Wall-clock timing of an async enqueue lambda using only the frozen si::
// backend API (no HIP event/runtime calls in tests).  Warmups are drained,
// then `iters` launches are enqueued back-to-back on the compute stream and
// drained once; returns average microseconds per launch.  The batch pipelines
// host enqueue with GPU execution, so for kernels longer than host launch cost
// it approximates GPU kernel time; very short kernels additionally include
// per-launch enqueue overhead.
inline double time_kernel_us(si::GpuHandle * h, int iters,
                             const std::function<void()> & fn, int warmup = 5) {
    for (int i = 0; i < warmup; ++i) fn();
    si::gpu_compute_sync(h);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    si::gpu_compute_sync(h);
    const auto t1 = std::chrono::steady_clock::now();
    const double total_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    return total_us / static_cast<double>(iters);
}

}  // namespace qsa_test
