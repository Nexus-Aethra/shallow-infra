// W2 GPU QSA indexer correctness + microbenchmark test (MI50/gfx906).
//
// Oracle: engine/qsa_indexer.hpp pure-CPU reference (pool/score/topk/cells).
// Configs: Qwen4 preset dims cropped to small contexts + tiny-synth preset
// (non-Qwen4: 2 idx heads x 48 dim, kpool 3, top_k 48).  All dims runtime.
//
// Build/run: engine/tests/run_w2_tests.sh (holds the shared GPU flock).
#include "../gpu/gpu_qsa_indexer.hpp"
#include "../model/model_spec.hpp"
#include "../model/qsa_indexer.hpp"
#include "qsa_gpu_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace qsa_test;
using namespace si;  // QSA_OK / QSA_ERR_* / Qsa*Args

namespace {

struct IdxCfg {
    std::string name;
    int nh = 0, dim = 0, kp = 0, topk = 0, rope_dim = 0;
    float base = 0.0f, eps = 1e-6f;
    int cap_cells = 0, cap_pools = 0;
    int pools_stride = 0, cells_stride = 0, n_pool_stride = 0;
};

IdxCfg cfg_from_spec(const si::ModelSpec & spec, int layer_idx, const std::string & name) {
    const si::AttentionSpec a = si::resolved_attention(spec, spec.layers[layer_idx]);
    IdxCfg c;
    c.name = name;
    c.nh = a.indexer_heads;
    c.dim = a.indexer_head_dim;
    c.kp = a.compress_ratio;
    c.topk = a.indexer_top_k;
    c.rope_dim = spec.rope.dim;
    c.base = spec.rope.base;
    c.eps = spec.rms_eps;
    // Test-only capacities (small contexts; well under the 16GB MI50 budget).
    c.cap_cells = (name == "qwen4-crop") ? 4096 : 512;
    c.cap_pools = c.cap_cells / c.kp + 4;
    c.n_pool_stride = c.cap_pools;
    c.pools_stride = std::max(1, c.topk / c.kp) + 4;
    c.cells_stride = c.cap_cells;
    return c;
}

// Persistent CPU reference state mirroring raw_cache + pools.
struct CpuIndexer {
    const IdxCfg & c;
    std::vector<float> raw;    // [n_cells][dim]
    std::vector<float> pools;  // [n_pool][dim]

    explicit CpuIndexer(const IdxCfg & cfg) : c(cfg) {}

    void append_chunk(const std::vector<float> & k, int pos0, int M,
                      const std::vector<float> & kw) {
        const int n = pos0 + M;
        if ((int)raw.size() < n * c.dim) raw.resize((size_t)n * c.dim, 0.0f);
        for (int i = 0; i < M; ++i)
            for (int d = 0; d < c.dim; ++d)
                raw[(size_t)(pos0 + i) * c.dim + d] = k[(size_t)i * c.dim + d];
        const int n_pool = n / c.kp;
        const int b_first = pos0 / c.kp;
        for (int b = b_first; b < n_pool; ++b) {
            std::vector<float> blk((size_t)c.kp * c.dim);
            for (int r = 0; r < c.kp; ++r)
                for (int d = 0; d < c.dim; ++d)
                    blk[(size_t)r * c.dim + d] = raw[(size_t)(b * c.kp + r) * c.dim + d];
            std::vector<float> pooled(c.dim);
            si::pool_index_block(blk.data(), c.kp, c.dim, kw.data(), b * c.kp,
                                 c.rope_dim, c.base, c.eps, pooled.data());
            pools.insert(pools.end(), pooled.begin(), pooled.end());
        }
    }

    struct QRes {
        std::vector<float> q;
        std::vector<float> scores;
        std::vector<int> sel;
        std::vector<int> cells;
        int n_pool = 0;
    };

    QRes query(const std::vector<float> & qproj, int pos, const std::vector<float> & qw) {
        QRes r;
        const int n_cells = pos + 1;
        r.n_pool = n_cells / c.kp;
        r.q.resize((size_t)c.nh * c.dim);
        for (int h = 0; h < c.nh; ++h) {
            float * qh = r.q.data() + (size_t)h * c.dim;
            std::copy(qproj.begin() + (size_t)h * c.dim,
                      qproj.begin() + (size_t)(h + 1) * c.dim, qh);
            si::idx_rmsnorm(qh, qw.data(), c.dim, c.eps);
            si::idx_rope(qh, c.dim, pos, c.rope_dim, c.base);
        }
        si::score_index_pools(r.q.data(), c.nh, c.dim, pools.data(), r.n_pool,
                              1.0f / std::sqrt((float)c.dim), r.scores);
        const int n_top = std::min(r.n_pool, c.topk / c.kp);
        r.sel = si::select_top_pools(r.scores, n_top);
        r.cells = si::build_selected_cells(n_cells, c.kp, r.sel);
        return r;
    }
};

struct GpuIndexer {
    Dev & d;
    const IdxCfg & c;
    float *raw = nullptr, *pools = nullptr, *scores = nullptr, *qprep = nullptr;
    float *kscratch = nullptr, *qscratch = nullptr;
    float *kw = nullptr, *qw = nullptr;
    int32_t *sel = nullptr, *pcount = nullptr, *cells = nullptr, *ccount = nullptr;
    int64_t *stats = nullptr;
    int32_t *err = nullptr;

    GpuIndexer(Dev & dev, const IdxCfg & cfg, const std::vector<float> & kw_h,
               const std::vector<float> & qw_h)
        : d(dev), c(cfg) {
        raw = d.alloc<float>((size_t)c.cap_cells * c.dim);
        pools = d.alloc<float>((size_t)c.cap_pools * c.dim);
        scores = d.alloc<float>((size_t)c.n_pool_stride * c.cap_cells);  // M<=cap_cells
        qprep = d.alloc<float>((size_t)c.cap_cells * c.nh * c.dim);
        kscratch = d.alloc<float>((size_t)c.cap_cells * c.dim);
        qscratch = d.alloc<float>((size_t)c.cap_cells * c.nh * c.dim);
        kw = d.alloc<float>(c.dim);
        qw = d.alloc<float>(c.dim);
        sel = d.alloc<int32_t>((size_t)c.cap_cells * c.pools_stride);
        pcount = d.alloc<int32_t>(c.cap_cells);
        cells = d.alloc<int32_t>((size_t)c.cap_cells * c.cells_stride);
        ccount = d.alloc<int32_t>(c.cap_cells);
        stats = d.alloc<int64_t>(3);
        err = d.alloc<int32_t>(1);
        d.upload(kw, kw_h);
        d.upload(qw, qw_h);
        d.sync();
        zero_stats();
    }
    ~GpuIndexer() {
        if (!d.h) return;
        d.free(raw, (size_t)c.cap_cells * c.dim * 4);
        d.free(pools, (size_t)c.cap_pools * c.dim * 4);
        d.free(scores, (size_t)c.n_pool_stride * c.cap_cells * 4);
        d.free(qprep, (size_t)c.cap_cells * c.nh * c.dim * 4);
        d.free(kscratch, (size_t)c.cap_cells * c.dim * 4);
        d.free(qscratch, (size_t)c.cap_cells * c.nh * c.dim * 4);
        d.free(kw, c.dim * 4);
        d.free(qw, c.dim * 4);
        d.free(sel, (size_t)c.cap_cells * c.pools_stride * 4);
        d.free(pcount, c.cap_cells * 4);
        d.free(cells, (size_t)c.cap_cells * c.cells_stride * 4);
        d.free(ccount, c.cap_cells * 4);
        d.free(stats, 24);
        d.free(err, 4);
    }
    void zero_stats() { si::gpu_qsa_idx_stats_zero(d.h, stats); d.sync(); }

    int run_chunk(const std::vector<float> & k_host, const std::vector<float> & q_host,
                  int pos0, int M, bool do_select = true, bool dense = false) {
        d.upload(kscratch, k_host);
        d.upload(qscratch, q_host);
        QsaIdxAppendArgs ap;
        ap.raw_new = kscratch;
        ap.raw_cache = raw;
        ap.pools = pools;
        ap.M = M;
        ap.pos0 = pos0;
        ap.cap_cells = c.cap_cells;
        ap.cap_pools = c.cap_pools;
        ap.idx_dim = c.dim;
        ap.kpool = c.kp;
        ap.norm_w = kw;
        ap.rope_dim = c.rope_dim;
        ap.rope_base = c.base;
        ap.eps = c.eps;
        int rc = si::gpu_qsa_idx_append_pool(d.h, ap);
        if (rc != QSA_OK) return rc;

        QsaIdxPrepareQArgs pq;
        pq.q_in = qscratch;
        pq.q_out = qprep;
        pq.M = M;
        pq.pos0 = pos0;
        pq.n_heads = c.nh;
        pq.idx_dim = c.dim;
        pq.norm_w = qw;
        pq.rope_dim = c.rope_dim;
        pq.rope_base = c.base;
        pq.eps = c.eps;
        rc = si::gpu_qsa_idx_prepare_q(d.h, pq);
        if (rc != QSA_OK) return rc;

        if (!do_select) return QSA_OK;
        QsaIdxSelectArgs sa;
        sa.q = qprep;
        sa.pools = pools;
        sa.scores = scores;
        sa.sel_pools = sel;
        sa.pools_count = pcount;
        sa.cells = cells;
        sa.cells_count = ccount;
        sa.stats = stats;
        sa.err_dev = err;
        sa.M = M;
        sa.pos0 = pos0;
        sa.n_heads = c.nh;
        sa.idx_dim = c.dim;
        sa.kpool = c.kp;
        sa.top_k_cells = c.topk;
        sa.n_pool_stride = c.n_pool_stride;
        sa.pools_stride = c.pools_stride;
        sa.cells_stride = c.cells_stride;
        sa.dense = dense;
        sa.scale = 1.0f / std::sqrt((float)c.dim);
        return si::gpu_qsa_idx_select(d.h, sa);
    }

    void download(int M, std::vector<float> & scores_h, std::vector<int32_t> & sel_h,
                  std::vector<int32_t> & pcount_h, std::vector<int32_t> & cells_h,
                  std::vector<int32_t> & ccount_h, std::vector<int64_t> & stats_h,
                  int32_t & err_h, std::vector<float> & pools_h, int n_pools) {
        d.sync();
        scores_h = d.read(scores, (size_t)M * c.n_pool_stride);
        sel_h = d.read(sel, (size_t)M * c.pools_stride);
        pcount_h = d.read(pcount, M);
        cells_h = d.read(cells, (size_t)M * c.cells_stride);
        ccount_h = d.read(ccount, M);
        stats_h = d.read(stats, 3);
        err_h = d.read(err, 1)[0];
        pools_h = d.read(pools, (size_t)n_pools * c.dim);
    }
};

// Compare one chunk's GPU outputs against the CPU oracle for every query.
void check_chunk(const IdxCfg & c, GpuIndexer & g, CpuIndexer & cpu,
                 int pos0, int M, const std::vector<float> & k_all,
                 const std::vector<float> & q_all, const std::vector<float> & kw,
                 const std::vector<float> & qw, const std::string & tag,
                 bool dense = false) {
    std::vector<float> k_chunk((size_t)M * c.dim);
    std::vector<float> q_chunk((size_t)M * c.nh * c.dim);
    for (int i = 0; i < M; ++i) {
        std::copy(k_all.begin() + (size_t)(pos0 + i) * c.dim,
                  k_all.begin() + (size_t)(pos0 + i + 1) * c.dim,
                  k_chunk.begin() + (size_t)i * c.dim);
        std::copy(q_all.begin() + (size_t)(pos0 + i) * c.nh * c.dim,
                  q_all.begin() + (size_t)(pos0 + i + 1) * c.nh * c.dim,
                  q_chunk.begin() + (size_t)i * c.nh * c.dim);
    }
    // CPU state evolution.
    cpu.append_chunk(k_chunk, pos0, M, kw);
    std::vector<CpuIndexer::QRes> refs(M);
    for (int m = 0; m < M; ++m) {
        std::vector<float> qm((size_t)c.nh * c.dim);
        std::copy(q_chunk.begin() + (size_t)m * c.nh * c.dim,
                  q_chunk.begin() + (size_t)(m + 1) * c.nh * c.dim, qm.begin());
        refs[m] = cpu.query(qm, pos0 + m, qw);
    }

    g.zero_stats();
    const int rc = g.run_chunk(k_chunk, q_chunk, pos0, M, true, dense);
    QSA_CHECK_EQ(rc, QSA_OK);

    const int n_pools_total = (pos0 + M) / c.kp;
    std::vector<float> scores_h, pools_h;
    std::vector<int32_t> sel_h, pcount_h, cells_h, ccount_h;
    std::vector<int64_t> stats_h;
    int32_t err_h = 0;
    g.download(M, scores_h, sel_h, pcount_h, cells_h, ccount_h, stats_h, err_h,
               pools_h, n_pools_total);
    QSA_CHECK_EQ(err_h, 0);

    // Pool values.  Track the worst pool and split low/high RoPE position to
    // distinguish a logic error from f32 large-angle trig rounding.
    double pool_err = 0.0, pool_err_low = 0.0;
    int worst_p = -1;
    for (int p = 0; p < n_pools_total; ++p) {
        double pe = 0.0;
        for (int d = 0; d < c.dim; ++d) {
            const double pd = std::fabs(static_cast<double>(pools_h[(size_t)p * c.dim + d]) -
                                        static_cast<double>(cpu.pools[(size_t)p * c.dim + d]));
            pe = std::max(pe, pd);
        }
        if (p * c.kp < 128) pool_err_low = std::max(pool_err_low, pe);
        if (pe > pool_err) { pool_err = pe; worst_p = p; }
    }
    // f32 kernel vs f64 oracle: at large RoPE angles (first_pos up to ~2044,
    // sin/cos argument reduction in f32) ~2e-4 absolute is expected; low
    // positions must stay at f32 norm/rope rounding level.
    QSA_CHECK(pool_err_low <= 2e-5);
    QSA_CHECK(pool_err <= 5e-4);
    if (pool_err > 1e-4f)
        std::printf("  [%s] pool max_abs=%.3e worst_p=%d first_pos=%d lowpos_err=%.3e\n",
                    tag.c_str(), pool_err, worst_p, worst_p * c.kp, pool_err_low);

    int64_t exp_pools_scored = 0;
    int64_t exp_cells = 0;
    for (int m = 0; m < M; ++m) {
        const auto & r = refs[m];
        exp_pools_scored += r.n_pool;
        exp_cells += (int64_t)r.cells.size();

        // q prepared (recompute from GPU qprep buffer).
        std::vector<float> qg = g.d.read(g.qprep + (size_t)m * c.nh * c.dim,
                                         (size_t)c.nh * c.dim);
        double q_err = max_abs_diff(qg, r.q);
        QSA_CHECK(q_err <= 2e-4);
        if (q_err > 2e-4)
            std::printf("  [%s m=%d] q max_abs=%.3e\n", tag.c_str(), m, q_err);

        // scores
        std::vector<float> sg(c.n_pool_stride);
        std::copy(scores_h.begin() + (size_t)m * c.n_pool_stride,
                  scores_h.begin() + (size_t)(m + 1) * c.n_pool_stride, sg.begin());
        std::vector<float> sr(r.n_pool);
        std::copy(sg.begin(), sg.begin() + r.n_pool, sr.begin());
        double s_err = max_abs_diff(sr, r.scores);
        double s_rel = max_rel_diff(sr, r.scores);
        QSA_CHECK(s_err <= 2e-3 || s_rel <= 2e-4);
        if (s_err > 2e-3 && s_rel > 2e-4)
            std::printf("  [%s m=%d] score max_abs=%.3e rel=%.3e\n", tag.c_str(), m, s_err, s_rel);

        // Dense fast path (n_cells <= top_k_cells): the select kernel emits
        // 0..n-1 cells and explicitly reports pools_count=0, no pool list.
        const bool dense_auto = (pos0 + m + 1) <= c.topk;
        std::vector<int32_t> sel_used;
        if (dense_auto) {
            QSA_CHECK_EQ(pcount_h[m], 0);
        } else {
            // selected pools exact
            QSA_CHECK_EQ(pcount_h[m], (int32_t)r.sel.size());
            std::vector<int32_t> sel_g(c.pools_stride);
            std::copy(sel_h.begin() + (size_t)m * c.pools_stride,
                      sel_h.begin() + (size_t)(m + 1) * c.pools_stride, sel_g.begin());
            sel_used.assign(sel_g.begin(), sel_g.begin() + r.sel.size());
            QSA_CHECK(same_int_vec(sel_used, r.sel));
            if (!same_int_vec(sel_used, r.sel))
                std::printf("  [%s m=%d] pools gpu=%s cpu=%s\n", tag.c_str(), m,
                            int_vec_str(sel_used).c_str(), int_vec_str(r.sel).c_str());
        }

        // cells exact (CPU selection keeps every pool when within budget, so
        // its expanded cells are exactly 0..n-1 on the dense path too).
        QSA_CHECK_EQ(ccount_h[m], (int32_t)r.cells.size());
        std::vector<int32_t> cells_g(c.cells_stride);
        std::copy(cells_h.begin() + (size_t)m * c.cells_stride,
                  cells_h.begin() + (size_t)(m + 1) * c.cells_stride, cells_g.begin());
        std::vector<int32_t> cells_used(cells_g.begin(), cells_g.begin() + r.cells.size());
        QSA_CHECK(same_int_vec(cells_used, r.cells));
        if (!same_int_vec(cells_used, r.cells))
            std::printf("  [%s m=%d] cells gpu=%s cpu=%s\n", tag.c_str(), m,
                        int_vec_str(cells_used).c_str(), int_vec_str(r.cells).c_str());

        // sorted + unique sanity
        for (size_t i = 1; i < cells_used.size(); ++i) QSA_CHECK(cells_used[i] > cells_used[i - 1]);
        if (!dense_auto)
            for (size_t i = 1; i < sel_used.size(); ++i)
                QSA_CHECK(sel_used[i] > sel_used[i - 1]);
    }

    QSA_CHECK_EQ(stats_h[0], (int64_t)M);
    QSA_CHECK_EQ(stats_h[1], exp_pools_scored);
    QSA_CHECK_EQ(stats_h[2], exp_cells);
}

}  // namespace

int main() {
    Dev dev;
    if (!dev.init()) return 2;

    const si::ModelSpec qwen = load_spec("qwen4-35b-a3b");
    const si::ModelSpec tiny = load_spec("tiny-synth");
    const IdxCfg cq = cfg_from_spec(qwen, 3, "qwen4-crop");
    const IdxCfg ct = cfg_from_spec(tiny, 4, "tiny-synth-kv1");  // layer 4: n_kv=1 override

    int total_fail_before = g_fail;

    // ------------------------------------------------------------------
    // 1) Decode at representative context lengths (prefix + 1 token).
    // ------------------------------------------------------------------
    for (const IdxCfg & c : {cq, ct}) {
        const int max_n = (c.name == "qwen4-crop") ? 2052 : 52;
        std::vector<float> k_all((size_t)max_n * c.dim);
        std::vector<float> q_all((size_t)max_n * c.nh * c.dim);
        std::vector<float> kw(c.dim), qw(c.dim);
        fill_rand(k_all, 100 + c.dim, 0.4f);
        fill_rand(q_all, 200 + c.dim, 0.4f);
        fill_rand(kw, 300 + c.dim, 0.15f, 1.0f);
        fill_rand(qw, 400 + c.dim, 0.15f, 1.0f);

        std::vector<int> lengths;
        if (c.name == "qwen4-crop") lengths = {1, 15, 17, 64, 2048, 2052};
        else lengths = {1, 2, 3, 4, 8, 16, 48, 49, 51, 52};

        for (int n : lengths) {
            if (n > max_n) continue;
            // Fresh cache/pool state per context length (isolated cases).
            CpuIndexer cpu(c);
            GpuIndexer g(dev, c, kw, qw);
            // Prefix [0, n-1): append-only on both sides.
            if (n > 1) {
                std::vector<float> kpre((size_t)(n - 1) * c.dim);
                std::copy(k_all.begin(), k_all.begin() + (size_t)(n - 1) * c.dim, kpre.begin());
                cpu.append_chunk(kpre, 0, n - 1, kw);
                std::vector<float> qdummy((size_t)(n - 1) * c.nh * c.dim, 0.0f);
                g.zero_stats();
                QSA_CHECK_EQ(g.run_chunk(kpre, qdummy, 0, n - 1, false), QSA_OK);
                dev.sync();
            }
            // Decode token at pos n-1.
            check_chunk(c, g, cpu, n - 1, 1, k_all, q_all, kw, qw,
                        c.name + "-decode-n" + std::to_string(n));
        }
    }

    // ------------------------------------------------------------------
    // 2) Multi-query contiguous chunk (M=4) after a prefix; per-query pools.
    // ------------------------------------------------------------------
    {
        const IdxCfg & c = cq;
        const int pos0 = 13, M = 4, max_n = pos0 + M;
        std::vector<float> k_all((size_t)max_n * c.dim), q_all((size_t)max_n * c.nh * c.dim);
        std::vector<float> kw(c.dim), qw(c.dim);
        fill_rand(k_all, 501, 0.4f);
        fill_rand(q_all, 502, 0.4f);
        fill_rand(kw, 503, 0.15f, 1.0f);
        fill_rand(qw, 504, 0.15f, 1.0f);
        CpuIndexer cpu(c);
        GpuIndexer g(dev, c, kw, qw);
        std::vector<float> kpre((size_t)pos0 * c.dim);
        std::copy(k_all.begin(), k_all.begin() + (size_t)pos0 * c.dim, kpre.begin());
        cpu.append_chunk(kpre, 0, pos0, kw);
        std::vector<float> qdummy((size_t)pos0 * c.nh * c.dim, 0.0f);
        g.zero_stats();
        QSA_CHECK_EQ(g.run_chunk(kpre, qdummy, 0, pos0, false), QSA_OK);
        check_chunk(c, g, cpu, pos0, M, k_all, q_all, kw, qw, "qwen4-chunk-M4");
    }
    {
        const IdxCfg & c = ct;
        const int pos0 = 14, M = 4, max_n = pos0 + M;
        std::vector<float> k_all((size_t)max_n * c.dim), q_all((size_t)max_n * c.nh * c.dim);
        std::vector<float> kw(c.dim), qw(c.dim);
        fill_rand(k_all, 601, 0.4f);
        fill_rand(q_all, 602, 0.4f);
        fill_rand(kw, 603, 0.15f, 1.0f);
        fill_rand(qw, 604, 0.15f, 1.0f);
        CpuIndexer cpu(c);
        GpuIndexer g(dev, c, kw, qw);
        std::vector<float> kpre((size_t)pos0 * c.dim);
        std::copy(k_all.begin(), k_all.begin() + (size_t)pos0 * c.dim, kpre.begin());
        cpu.append_chunk(kpre, 0, pos0, kw);
        std::vector<float> qdummy((size_t)pos0 * c.nh * c.dim, 0.0f);
        g.zero_stats();
        QSA_CHECK_EQ(g.run_chunk(kpre, qdummy, 0, pos0, false), QSA_OK);
        check_chunk(c, g, cpu, pos0, M, k_all, q_all, kw, qw, "tiny-chunk-M4");
    }
    {
        // Forced sparse multi-query chunk: shrink top_k so every query (n=21..24)
        // actually runs radix select + compaction instead of the dense fast path.
        IdxCfg c = ct;
        c.topk = 12;  // top_pools = 4 for kpool=3; copied strides stay sufficient
        const int pos0 = 20, M = 4, max_n = pos0 + M;
        std::vector<float> k_all((size_t)max_n * c.dim), q_all((size_t)max_n * c.nh * c.dim);
        std::vector<float> kw(c.dim), qw(c.dim);
        fill_rand(k_all, 611, 0.4f);
        fill_rand(q_all, 612, 0.4f);
        fill_rand(kw, 613, 0.15f, 1.0f);
        fill_rand(qw, 614, 0.15f, 1.0f);
        CpuIndexer cpu(c);
        GpuIndexer g(dev, c, kw, qw);
        std::vector<float> kpre((size_t)pos0 * c.dim);
        std::copy(k_all.begin(), k_all.begin() + (size_t)pos0 * c.dim, kpre.begin());
        cpu.append_chunk(kpre, 0, pos0, kw);
        std::vector<float> qdummy((size_t)pos0 * c.nh * c.dim, 0.0f);
        g.zero_stats();
        QSA_CHECK_EQ(g.run_chunk(kpre, qdummy, 0, pos0, false), QSA_OK);
        check_chunk(c, g, cpu, pos0, M, k_all, q_all, kw, qw, "tiny-sparse-M4-top12");
    }

    // ------------------------------------------------------------------
    // 3) Tie-break: zero queries => every score 0 => smallest pool indices.
    //    Crafted select-only case with controlled pools (no append needed).
    // ------------------------------------------------------------------
    for (const IdxCfg & c : {cq, ct}) {
        const int n_pool = (c.name == "qwen4-crop") ? 513 : 37;
        const int n_cells = n_pool * c.kp;
        const int pos0 = n_cells - 1;
        const int keep = std::min(n_pool, c.topk / c.kp);
        std::vector<float> q((size_t)c.nh * c.dim, 0.0f);
        std::vector<float> pools((size_t)n_pool * c.dim);
        fill_rand(pools, 700 + c.dim, 0.5f);

        float * d_q = dev.alloc<float>(q.size());
        float * d_pools = dev.alloc<float>(pools.size());
        float * d_scores = dev.alloc<float>((size_t)c.n_pool_stride);
        int32_t * d_sel = dev.alloc<int32_t>(c.pools_stride);
        int32_t * d_pc = dev.alloc<int32_t>(1);
        int32_t * d_cells = dev.alloc<int32_t>(c.cells_stride);
        int32_t * d_cc = dev.alloc<int32_t>(1);
        int64_t * d_stats = dev.alloc<int64_t>(3);
        int32_t * d_err = dev.alloc<int32_t>(1);
        dev.upload(d_q, q);
        dev.upload(d_pools, pools);
        si::gpu_qsa_idx_stats_zero(dev.h, d_stats);

        QsaIdxSelectArgs sa;
        sa.q = d_q;
        sa.pools = d_pools;
        sa.scores = d_scores;
        sa.sel_pools = d_sel;
        sa.pools_count = d_pc;
        sa.cells = d_cells;
        sa.cells_count = d_cc;
        sa.stats = d_stats;
        sa.err_dev = d_err;
        sa.M = 1;
        sa.pos0 = pos0;
        sa.n_heads = c.nh;
        sa.idx_dim = c.dim;
        sa.kpool = c.kp;
        sa.top_k_cells = c.topk;
        sa.n_pool_stride = c.n_pool_stride;
        sa.pools_stride = c.pools_stride;
        sa.cells_stride = c.cells_stride;
        sa.scale = 1.0f / std::sqrt((float)c.dim);
        QSA_CHECK_EQ(si::gpu_qsa_idx_select(dev.h, sa), QSA_OK);
        dev.sync();
        const auto sel_g = dev.read(d_sel, keep);
        const auto pc_g = dev.read(d_pc, 1);
        const auto cells_g = dev.read(d_cells, dev.read(d_cc, 1)[0]);
        const auto stats_g = dev.read(d_stats, 3);
        QSA_CHECK_EQ(pc_g[0], keep);
        for (int i = 0; i < keep; ++i) QSA_CHECK_EQ(sel_g[i], i);  // tie -> smallest
        std::vector<int> exp_sel(keep);
        for (int i = 0; i < keep; ++i) exp_sel[i] = i;
        const auto exp_cells = si::build_selected_cells(n_cells, c.kp, exp_sel);
        QSA_CHECK(same_int_vec(cells_g, exp_cells));
        QSA_CHECK_EQ(stats_g[0], 1);
        QSA_CHECK_EQ(stats_g[1], n_pool);
        QSA_CHECK_EQ(stats_g[2], (int64_t)exp_cells.size());

        // Nonzero scores with deliberate duplicate pool rows (partial ties).
        std::vector<float> pools2 = pools;
        const int dup = 7;
        for (int p : {2, 9, 20})
            std::copy(pools.begin() + (size_t)dup * c.dim,
                      pools.begin() + (size_t)(dup + 1) * c.dim,
                      pools2.begin() + (size_t)p * c.dim);
        std::vector<float> q2((size_t)c.nh * c.dim);
        fill_rand(q2, 777 + c.dim, 0.5f);
        dev.upload(d_q, q2);
        dev.upload(d_pools, pools2);
        si::gpu_qsa_idx_stats_zero(dev.h, d_stats);
        QSA_CHECK_EQ(si::gpu_qsa_idx_select(dev.h, sa), QSA_OK);
        dev.sync();
        std::vector<float> scores_cpu;
        si::score_index_pools(q2.data(), c.nh, c.dim, pools2.data(), n_pool,
                              1.0f / std::sqrt((float)c.dim), scores_cpu);
        const auto sel_cpu = si::select_top_pools(scores_cpu, keep);
        const auto sel2 = dev.read(d_sel, keep);
        QSA_CHECK(same_int_vec(sel2, sel_cpu));
        const auto cells2 = dev.read(d_cells, dev.read(d_cc, 1)[0]);
        const auto cells_exp = si::build_selected_cells(n_cells, c.kp, sel_cpu);
        QSA_CHECK(same_int_vec(cells2, cells_exp));

        si::gpu_free(dev.h, d_q, q.size() * 4);
        si::gpu_free(dev.h, d_pools, pools.size() * 4);
        si::gpu_free(dev.h, d_scores, c.n_pool_stride * 4);
        si::gpu_free(dev.h, d_sel, c.pools_stride * 4);
        si::gpu_free(dev.h, d_pc, 4);
        si::gpu_free(dev.h, d_cells, c.cells_stride * 4);
        si::gpu_free(dev.h, d_cc, 4);
        si::gpu_free(dev.h, d_stats, 24);
        si::gpu_free(dev.h, d_err, 4);
    }

    // ------------------------------------------------------------------
    // 4) Dense fast path (within budget) + dense_cells ABI + stats.
    // ------------------------------------------------------------------
    {
        const IdxCfg & c = ct;
        const int n = 10, M = 1, pos0 = n - 1;
        std::vector<float> k((size_t)n * c.dim), q((size_t)n * c.nh * c.dim);
        std::vector<float> kw(c.dim, 1.0f), qw(c.dim, 1.0f);
        fill_rand(k, 801, 0.4f);
        fill_rand(q, 802, 0.4f);
        CpuIndexer cpu(c);
        GpuIndexer g(dev, c, kw, qw);
        std::vector<float> kpre((size_t)(n - 1) * c.dim);
        std::copy(k.begin(), k.begin() + (size_t)(n - 1) * c.dim, kpre.begin());
        cpu.append_chunk(kpre, 0, n - 1, kw);
        std::vector<float> qdummy((size_t)(n - 1) * c.nh * c.dim, 0.0f);
        g.zero_stats();
        QSA_CHECK_EQ(g.run_chunk(kpre, qdummy, 0, n - 1, false), QSA_OK);

        std::vector<float> k1(k.begin() + (size_t)(n - 1) * c.dim, k.end());
        std::vector<float> q1(q.begin() + (size_t)(n - 1) * c.nh * c.dim, q.end());
        check_chunk(c, g, cpu, pos0, M, k, q, kw, qw, "tiny-dense-auto");

        // Standalone dense_cells ABI.
        int32_t * dc = dev.alloc<int32_t>((size_t)4 * c.cells_stride);
        int32_t * dcc = dev.alloc<int32_t>(4);
        int64_t * ds = dev.alloc<int64_t>(3);
        si::gpu_qsa_idx_stats_zero(dev.h, ds);
        QSA_CHECK_EQ(si::gpu_qsa_idx_dense_cells(dev.h, dc, dcc, ds, 4, 13,
                                                 c.cells_stride, c.cap_cells),
                     QSA_OK);
        dev.sync();
        const auto dch = dev.read(dc, 4 * c.cells_stride);
        const auto dcch = dev.read(dcc, 4);
        const auto dsh = dev.read(ds, 3);
        for (int m = 0; m < 4; ++m) {
            QSA_CHECK_EQ(dcch[m], 14 + m);
            for (int t = 0; t < 14 + m; ++t) QSA_CHECK_EQ(dch[m * c.cells_stride + t], t);
        }
        QSA_CHECK_EQ(dsh[0], 4);
        QSA_CHECK_EQ(dsh[2], (int64_t)(14 + 15 + 16 + 17));
        si::gpu_free(dev.h, dc, 4 * c.cells_stride * 4);
        si::gpu_free(dev.h, dcc, 16);
        si::gpu_free(dev.h, ds, 24);
    }

    // ------------------------------------------------------------------
    // 5) Argument / capacity error paths (no out-of-bounds, negative rc).
    // ------------------------------------------------------------------
    {
        const IdxCfg & c = ct;
        GpuIndexer g(dev, c, std::vector<float>(c.dim, 1.0f),
                    std::vector<float>(c.dim, 1.0f));
        std::vector<float> k((size_t)c.dim, 0.1f);
        QsaIdxAppendArgs ap;
        ap.raw_new = g.kscratch;
        ap.raw_cache = g.raw;
        ap.pools = g.pools;
        ap.M = 100000;  // way beyond cap
        ap.pos0 = 0;
        ap.cap_cells = c.cap_cells;
        ap.cap_pools = c.cap_pools;
        ap.idx_dim = c.dim;
        ap.kpool = c.kp;
        ap.rope_dim = c.rope_dim;
        ap.rope_base = c.base;
        ap.eps = c.eps;
        QSA_CHECK_EQ(si::gpu_qsa_idx_append_pool(dev.h, ap), QSA_ERR_CAP);
        ap.M = 1;
        ap.pos0 = c.cap_cells;  // end_cells > cap
        QSA_CHECK_EQ(si::gpu_qsa_idx_append_pool(dev.h, ap), QSA_ERR_CAP);
        ap.pos0 = 0;
        ap.raw_new = nullptr;
        QSA_CHECK_EQ(si::gpu_qsa_idx_append_pool(dev.h, ap), QSA_ERR_ARG);

        QsaIdxSelectArgs sa;
        sa.q = g.qprep;
        sa.pools = g.pools;
        sa.scores = g.scores;
        sa.sel_pools = g.sel;
        sa.pools_count = g.pcount;
        sa.cells = g.cells;
        sa.cells_count = g.ccount;
        sa.M = 1;
        sa.pos0 = 100;
        sa.n_heads = c.nh;
        sa.idx_dim = c.dim;
        sa.kpool = c.kp;
        sa.top_k_cells = c.topk;
        sa.n_pool_stride = c.n_pool_stride;
        sa.pools_stride = c.pools_stride;
        sa.cells_stride = 8;  // too small
        sa.scale = 0.1f;
        QSA_CHECK_EQ(si::gpu_qsa_idx_select(dev.h, sa), QSA_ERR_CAP);

        QSA_CHECK_EQ(si::gpu_qsa_idx_dense_cells(dev.h, g.cells, g.ccount, nullptr, 1,
                                                 100000, c.cells_stride, c.cap_cells),
                     QSA_ERR_CAP);
        // bad rope dim rejected
        QsaIdxPrepareQArgs pq;
        pq.q_in = g.qscratch;
        pq.q_out = g.qprep;
        pq.M = 1;
        pq.pos0 = 0;
        pq.n_heads = c.nh;
        pq.idx_dim = c.dim;
        pq.rope_dim = c.dim - 1;  // odd
        pq.rope_base = c.base;
        pq.eps = c.eps;
        QSA_CHECK_EQ(si::gpu_qsa_idx_prepare_q(dev.h, pq), QSA_ERR_DIM);
    }

    // ------------------------------------------------------------------
    // 6) Microbenchmark: score + radix top-k + cell expand, n_pool=512 M=1.
    // ------------------------------------------------------------------
    {
        const IdxCfg & c = cq;
        const int n_pool = 512;
        const int n_cells = n_pool * c.kp;  // 2048
        const int pos0 = n_cells - 1;
        std::vector<float> q((size_t)c.nh * c.dim), pools((size_t)n_pool * c.dim);
        fill_rand(q, 901, 0.5f);
        fill_rand(pools, 902, 0.5f);
        float * d_q = dev.alloc<float>(q.size());
        float * d_pools = dev.alloc<float>(pools.size());
        float * d_scores = dev.alloc<float>((size_t)c.n_pool_stride);
        int32_t * d_sel = dev.alloc<int32_t>(c.pools_stride);
        int32_t * d_pc = dev.alloc<int32_t>(1);
        int32_t * d_cells = dev.alloc<int32_t>(c.cells_stride);
        int32_t * d_cc = dev.alloc<int32_t>(1);
        int64_t * d_stats = dev.alloc<int64_t>(3);
        int32_t * d_err = dev.alloc<int32_t>(1);
        dev.upload(d_q, q);
        dev.upload(d_pools, pools);

        QsaIdxSelectArgs sa;
        sa.q = d_q;
        sa.pools = d_pools;
        sa.scores = d_scores;
        sa.sel_pools = d_sel;
        sa.pools_count = d_pc;
        sa.cells = d_cells;
        sa.cells_count = d_cc;
        sa.stats = d_stats;
        sa.err_dev = d_err;
        sa.M = 1;
        sa.pos0 = pos0;
        sa.n_heads = c.nh;
        sa.idx_dim = c.dim;
        sa.kpool = c.kp;
        sa.top_k_cells = c.topk;
        sa.n_pool_stride = c.n_pool_stride;
        sa.pools_stride = c.pools_stride;
        sa.cells_stride = c.cells_stride;
        sa.scale = 1.0f / std::sqrt((float)c.dim);
        QSA_CHECK_EQ(si::gpu_qsa_idx_select(dev.h, sa), QSA_OK);
        dev.sync();
        const double us = time_kernel_us(dev.h, 200, [&] {
            si::gpu_qsa_idx_select(dev.h, sa);
        });
        std::printf("[bench] indexer score+topk M=1 n_pool=%d dim=%d nh=%d: %.2f us/call "
                    "(score kernel + radix select + cell expand)\n",
                    n_pool, c.dim, c.nh, us);

        si::gpu_free(dev.h, d_q, q.size() * 4);
        si::gpu_free(dev.h, d_pools, pools.size() * 4);
        si::gpu_free(dev.h, d_scores, c.n_pool_stride * 4);
        si::gpu_free(dev.h, d_sel, c.pools_stride * 4);
        si::gpu_free(dev.h, d_pc, 4);
        si::gpu_free(dev.h, d_cells, c.cells_stride * 4);
        si::gpu_free(dev.h, d_cc, 4);
        si::gpu_free(dev.h, d_stats, 24);
        si::gpu_free(dev.h, d_err, 4);
    }

    si::GpuBackendStats st;
    si::gpu_stats(dev.h, &st);
    std::printf("[mem] gpu_stats live=%llu B peak=%llu B; h2d=%llu B d2h=%llu B "
                "copy_ops=%llu host_syncs=%llu upload_calls=%u; physical total "
                "17163091968 B = 15.984 GiB (16GB-class MI50)\n",
                (unsigned long long)st.device_bytes_live,
                (unsigned long long)st.device_bytes_peak,
                (unsigned long long)st.h2d_bytes,
                (unsigned long long)st.d2h_bytes,
                (unsigned long long)st.copy_ops,
                (unsigned long long)st.host_syncs,
                (unsigned)st.upload_count);

    if (g_fail == 0) {
        std::printf("ALL W2 INDEXER TESTS PASSED (total_fail_before=%d)\n", total_fail_before);
        return 0;
    }
    std::printf("W2 INDEXER TESTS FAILED: %d check(s)\n", g_fail);
    return 1;
}
