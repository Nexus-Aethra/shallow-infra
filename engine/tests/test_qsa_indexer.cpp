// Standalone correctness tests for the QSA block indexer selection and the
// LRU expert-slot policy. No GGUF/HIP/model required:
//   g++ -O2 -std=c++17 -I.. test_qsa_indexer.cpp -o /tmp/test_qsa && /tmp/test_qsa
#include "../model/qsa_indexer.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace si;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

static bool near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

// Brute-force reference for lightning indexer scoring.
static std::vector<float> ref_scores(const float * q, int nh, int dim,
                                      const std::vector<float> & pools, int n_pool) {
    std::vector<float> s(n_pool, 0.0f);
    const float scale = 1.0f / std::sqrt(float(dim));
    for (int p = 0; p < n_pool; ++p) {
        for (int h = 0; h < nh; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d)
                dot += q[h * dim + d] * pools[p * dim + d];
            s[p] += std::max(dot, 0.0f) * scale;
        }
    }
    return s;
}

static void test_scoring_and_selection() {
    QsaIndexerSpec spec;
    const int dim = spec.head_dim, nh = spec.n_heads;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int n_pool = 1024;
    std::vector<float> q(nh * dim), pools(n_pool * dim);
    for (auto & x : q) x = nd(rng);
    for (auto & x : pools) x = nd(rng);

    std::vector<float> got;
    score_index_pools(q.data(), nh, dim, pools.data(), n_pool, spec.score_scale(), got);
    std::vector<float> exp = ref_scores(q.data(), nh, dim, pools, n_pool);
    for (int p = 0; p < n_pool; ++p) CHECK(near(got[p], exp[p], 1e-4f));

    // top-512 selection must match a brute-force sort as a set (sel is sorted).
    auto sel = select_top_pools(got, spec.top_pools());
    CHECK((int)sel.size() == 512);
    std::vector<int> order(n_pool);
    for (int i = 0; i < n_pool; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 512, order.end(),
                       [&](int a, int b) {
                           if (got[a] != got[b]) return got[a] > got[b];
                           return a < b;
                       });
    std::vector<int> expect(order.begin(), order.begin() + 512);
    std::sort(expect.begin(), expect.end());
    for (int i = 0; i < 512; ++i) CHECK(sel[i] == expect[i]);
    // selected scores are the 512 largest.
    for (int i = 0; i < 512; ++i) {
        for (int j = 512; j < n_pool; ++j) CHECK(got[sel[i]] >= got[order[j]] - 1e-6f);
    }
}

static void test_boundaries() {
    QsaIndexerSpec spec;
    const int kp = spec.kpool; // 4

    // n_cells <= 2048 => every cell retained (dense-equivalent).
    for (int n : {1, 3, 4, 7, 8, 2047, 2048}) {
        const int n_pool = n / kp;
        std::vector<float> scores(n_pool, 0.1f);
        auto pools = select_top_pools(scores, spec.top_pools());
        auto cells = build_selected_cells(n, kp, pools);
        CHECK((int)cells.size() == n);
        for (int i = 0; i < n; ++i) CHECK(cells[i] == i);
    }
    // 2049..2051: 512 complete pools + 1..3 tail => still all cells.
    for (int n : {2049, 2050, 2051}) {
        const int n_pool = n / kp; // 512
        std::vector<float> scores(n_pool, 0.1f);
        auto pools = select_top_pools(scores, spec.top_pools());
        auto cells = build_selected_cells(n, kp, pools);
        CHECK((int)pools.size() == 512);
        CHECK((int)cells.size() == n);
    }
    // 2052: 513 pools, keep 512; no tail => exactly 2048 cells, one block dropped.
    {
        const int n = 2052;
        const int n_pool = n / kp; // 513
        std::vector<float> scores(n_pool);
        for (int p = 0; p < n_pool; ++p) scores[p] = float(p); // block 512 best
        auto pools = select_top_pools(scores, spec.top_pools());
        CHECK((int)pools.size() == 512);
        CHECK(std::find(pools.begin(), pools.end(), 512) != pools.end());
        CHECK(std::find(pools.begin(), pools.end(), 0) == pools.end()); // worst dropped
        auto cells = build_selected_cells(n, kp, pools);
        CHECK((int)cells.size() == 2048);
        // cells are unique sorted and within range.
        for (size_t i = 1; i < cells.size(); ++i) CHECK(cells[i] > cells[i - 1]);
        CHECK(cells.back() < n);
    }
    // 4096: 1024 pools, keep 512 => 2048 cells (half), no tail.
    {
        const int n = 4096;
        const int n_pool = n / kp;
        std::vector<float> scores(n_pool);
        for (int p = 0; p < n_pool; ++p) scores[p] = float((p * 37) % 101) / 101.0f;
        auto pools = select_top_pools(scores, spec.top_pools());
        auto cells = build_selected_cells(n, kp, pools);
        CHECK((int)cells.size() == spec.top_k_cells);
        CHECK(cells.front() >= 0 && cells.back() < n);
    }
    // tail always retained even if its block would be "low score" (it has no pool).
    {
        const int n = 2055; // 513 pools (0..512 complete) + 3 tail cells 2052..2054
        const int n_pool = n / kp;
        std::vector<float> scores(n_pool, 1.0f);
        // mark pool 512 (covers 2048..2051) as worst; tail 2052..2054 must stay
        scores[512] = -100.0f;
        auto pools = select_top_pools(scores, spec.top_pools());
        auto cells = build_selected_cells(n, kp, pools);
        for (int t = 2052; t <= 2054; ++t)
            CHECK(std::find(cells.begin(), cells.end(), t) != cells.end());
        CHECK((int)cells.size() == 2048 + 3);
    }
}

static void test_pool_and_attention() {
    QsaIndexerSpec spec;
    const int dim = spec.head_dim, kp = spec.kpool;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // Pooling: mean then RMSNorm must have RMS ~1 and RoPE leaves norm scale.
    std::vector<float> raw(kp * dim), pooled(dim), w(dim, 1.0f);
    for (auto & x : raw) x = nd(rng);
    pool_index_block(raw.data(), kp, dim, w.data(), /*first_pos=*/12,
                     spec.rope_dim, 1e7f, spec.rms_eps, pooled.data());
    double ss = 0;
    for (float x : pooled) ss += double(x) * x;
    CHECK(std::fabs(std::sqrt(ss / dim) - 1.0f) < 1e-3);

    // Sparse attention over all cells equals a brute-force dense softmax head.
    const int n = 40, kv_dim = 2 * 256, hd = 256, kvh = 0;
    std::vector<float> kc(n * kv_dim), vc(n * kv_dim), q(hd), gate(hd);
    for (auto & x : kc) x = nd(rng);
    for (auto & x : vc) x = nd(rng);
    for (auto & x : q) x = nd(rng);
    for (auto & x : gate) x = nd(rng);

    std::vector<int> all(n);
    for (int i = 0; i < n; ++i) all[i] = i;
    std::vector<float> out_sp(hd);
    attend_head_sparse(q.data(), kc.data(), vc.data(), kv_dim, kvh, all, hd,
                        1.0f / std::sqrt(float(hd)), gate.data(), out_sp.data());

    // brute force dense
    std::vector<float> sc(n);
    float mx = -INFINITY;
    for (int t = 0; t < n; ++t) {
        const float * k = kc.data() + t * kv_dim + kvh * hd;
        float dot = 0;
        for (int d = 0; d < hd; ++d) dot += q[d] * k[d];
        sc[t] = dot / std::sqrt(float(hd));
        mx = std::max(mx, sc[t]);
    }
    float sum = 0;
    for (int t = 0; t < n; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
    std::vector<float> out_ref(hd, 0.0f);
    for (int t = 0; t < n; ++t) {
        float p = sc[t] / sum;
        const float * v = vc.data() + t * kv_dim + kvh * hd;
        for (int d = 0; d < hd; ++d) out_ref[d] += p * v[d];
    }
    for (int d = 0; d < hd; ++d) out_ref[d] *= 1.0f / (1.0f + std::exp(-gate[d]));
    for (int d = 0; d < hd; ++d) CHECK(near(out_sp[d], out_ref[d], 1e-4f));

    // Sparse subset: result must match brute force masked to the same cells.
    std::vector<int> cells = {0, 3, 7, 8, 15, 31, 39};
    std::vector<float> out_sub(hd);
    attend_head_sparse(q.data(), kc.data(), vc.data(), kv_dim, kvh, cells, hd,
                       1.0f / std::sqrt(float(hd)), gate.data(), out_sub.data());
    std::vector<float> sc2(cells.size());
    mx = -INFINITY;
    for (size_t i = 0; i < cells.size(); ++i) {
        int t = cells[i];
        const float * k = kc.data() + t * kv_dim + kvh * hd;
        float dot = 0;
        for (int d = 0; d < hd; ++d) dot += q[d] * k[d];
        sc2[i] = dot / std::sqrt(float(hd));
        mx = std::max(mx, sc2[i]);
    }
    sum = 0;
    for (auto & x : sc2) { x = std::exp(x - mx); sum += x; }
    std::vector<float> ref2(hd, 0.0f);
    for (size_t i = 0; i < cells.size(); ++i) {
        float p = sc2[i] / sum;
        const float * v = vc.data() + cells[i] * kv_dim + kvh * hd;
        for (int d = 0; d < hd; ++d) ref2[d] += p * v[d];
    }
    for (int d = 0; d < hd; ++d) ref2[d] *= 1.0f / (1.0f + std::exp(-gate[d]));
    for (int d = 0; d < hd; ++d) CHECK(near(out_sub[d], ref2[d], 1e-4f));
}

int main() {
    test_scoring_and_selection();
    test_boundaries();
    test_pool_and_attention();
    if (g_fail == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }
    std::printf("%d CHECK(S) FAILED\n", g_fail);
    return 1;
}
