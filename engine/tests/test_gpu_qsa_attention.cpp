// W2 GPU paged GQA attention correctness + microbenchmark test (MI50/gfx906).
//
// CPU oracle: stable-softmax attention over the LOGICAL contiguous K/V layout
// (same math as qsa_indexer.hpp attend_head_sparse), plus q/k RMSNorm+RoPE
// recomputed with the shared idx_* reference helpers.  The GPU reads through a
// non-identity permuted block table, so paging/table indirection is exercised.
//
// Covers: decode M=1, chunk prefill / MTP verify M>1 with causal masking,
// GQA groups (incl. n_kv_heads=1), sparse cells vs dense identity, output
// gate on/off, page boundaries (page_tokens 16 and 8), KV append readback,
// block-table permutation invariance, invalid-table errors and decode timing.
#include "../gpu/gpu_qsa_attention.hpp"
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

struct AttnCfg {
    std::string name;
    int nh = 0, nkv = 0, hd = 0, P = 0, rope_dim = 0;
    float base = 0.0f, eps = 1e-6f;
    bool gate = false;
    int topk_cells = 0;
    int kv_dim() const { return nkv * hd; }
    int qhs() const { return hd * (gate ? 2 : 1); }
};

AttnCfg cfg_qwen4() {
    const si::ModelSpec s = load_spec("qwen4-35b-a3b");
    const si::AttentionSpec a = si::resolved_attention(s, s.layers[3]);
    AttnCfg c;
    c.name = "qwen4";
    c.nh = a.n_heads;
    c.nkv = a.n_kv_heads;
    c.hd = a.head_dim;
    c.P = a.page_tokens;
    c.rope_dim = s.rope.dim;
    c.base = s.rope.base;
    c.eps = s.rms_eps;
    c.gate = a.output_gate;
    c.topk_cells = a.indexer_top_k;
    return c;
}

AttnCfg cfg_tiny(int layer_idx, const std::string & name) {
    const si::ModelSpec s = load_spec("tiny-synth");
    const si::AttentionSpec a = si::resolved_attention(s, s.layers[layer_idx]);
    AttnCfg c;
    c.name = name;
    c.nh = a.n_heads;
    c.nkv = a.n_kv_heads;  // layer 4 overrides to 1
    c.hd = a.head_dim;
    c.P = a.page_tokens;
    c.rope_dim = s.rope.dim;
    c.base = s.rope.base;
    c.eps = s.rms_eps;
    c.gate = a.output_gate;
    c.topk_cells = a.indexer_top_k;
    return c;
}

// ---- CPU preprocess (norm + partial RoPE); gate half untouched ----
void cpu_preprocess_qk(const std::vector<float> & qraw, const std::vector<float> & kraw,
                       int M, int pos0, const AttnCfg & c,
                       const std::vector<float> & qw, const std::vector<float> & kw,
                       std::vector<float> & qout, std::vector<float> & kout) {
    qout.assign((size_t)M * c.nh * c.qhs(), 0.0f);
    kout.assign((size_t)M * c.kv_dim(), 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < c.nh; ++h) {
            float * qh = qout.data() + ((size_t)m * c.nh + h) * c.qhs();
            const float * src = qraw.data() + ((size_t)m * c.nh + h) * c.qhs();
            std::copy(src, src + c.hd, qh);
            si::idx_rmsnorm(qh, qw.data(), c.hd, c.eps);
            si::idx_rope(qh, c.hd, pos0 + m, c.rope_dim, c.base);
            if (c.gate) std::copy(src + c.hd, src + 2 * c.hd, qh + c.hd);
        }
        for (int kh = 0; kh < c.nkv; ++kh) {
            float * khp = kout.data() + ((size_t)m * c.nkv + kh) * c.hd;
            const float * src = kraw.data() + ((size_t)m * c.nkv + kh) * c.hd;
            std::copy(src, src + c.hd, khp);
            si::idx_rmsnorm(khp, kw.data(), c.hd, c.eps);
            si::idx_rope(khp, c.hd, pos0 + m, c.rope_dim, c.base);
        }
    }
}

// ---- CPU stable-softmax GQA attention over logical contiguous K/V ----
std::vector<float> cpu_attention(const std::vector<float> & qprep,
                                 const std::vector<float> & kprep,
                                 const std::vector<float> & vlog,
                                 int M, int pos0, const AttnCfg & c,
                                 const std::vector<std::vector<int>> & cells,
                                 const std::vector<int> & counts, bool dense) {
    std::vector<float> out((size_t)M * c.nh * c.hd, 0.0f);
    const float scale = 1.0f / std::sqrt((float)c.hd);
    const int group = c.nh / c.nkv;
    for (int m = 0; m < M; ++m) {
        const int qpos = pos0 + m;
        for (int h = 0; h < c.nh; ++h) {
            const int kvh = h / group;
            const float * qh = qprep.data() + ((size_t)m * c.nh + h) * c.qhs();
            std::vector<int> vis;
            if (dense) {
                for (int t = 0; t <= qpos; ++t) vis.push_back(t);
            } else {
                for (int j = 0; j < counts[m]; ++j) {
                    const int t = cells[m][j];
                    if (t <= qpos) vis.push_back(t);
                }
            }
            std::vector<float> sc(vis.size());
            float mx = -INFINITY;
            for (size_t i = 0; i < vis.size(); ++i) {
                const int t = vis[i];
                const float * k = kprep.data() + (size_t)t * c.kv_dim() + (size_t)kvh * c.hd;
                float dot = 0.0f;
                for (int d = 0; d < c.hd; ++d) dot += qh[d] * k[d];
                sc[i] = dot * scale;
                mx = std::max(mx, sc[i]);
            }
            float sum = 0.0f;
            for (auto & x : sc) {
                x = std::exp(x - mx);
                sum += x;
            }
            float * oh = out.data() + ((size_t)m * c.nh + h) * c.hd;
            std::fill(oh, oh + c.hd, 0.0f);
            for (size_t i = 0; i < vis.size(); ++i) {
                const float p = sc[i] / sum;
                const int t = vis[i];
                const float * v = vlog.data() + (size_t)t * c.kv_dim() + (size_t)kvh * c.hd;
                for (int d = 0; d < c.hd; ++d) oh[d] += p * v[d];
            }
            if (c.gate) {
                const float * g = qh + c.hd;
                for (int d = 0; d < c.hd; ++d)
                    oh[d] *= 1.0f / (1.0f + std::exp(-g[d]));
            }
        }
    }
    return out;
}

struct PagedGpu {
    Dev & d;
    AttnCfg c;
    int N = 0, n_logical = 0, n_phys = 0;
    float *qbuf = nullptr, *kbuf = nullptr, *vbuf = nullptr;
    float *kpool = nullptr, *vpool = nullptr;
    int32_t *table = nullptr;
    int32_t *cells = nullptr, *ccount = nullptr;
    float *out = nullptr;
    int32_t *err = nullptr;
    int cells_stride = 4096;

    PagedGpu(Dev & dev, const AttnCfg & cfg, int n_cells, bool permute, uint32_t seed)
        : d(dev), c(cfg), N(n_cells) {
        n_logical = (N + c.P - 1) / c.P;
        n_phys = n_logical + 2;  // two spare physical pages; mapping starts at 2
        const size_t pool_elems = (size_t)n_phys * c.P * c.kv_dim();
        kpool = d.alloc<float>(pool_elems);
        vpool = d.alloc<float>(pool_elems);
        table = d.alloc<int32_t>(n_logical);
        std::vector<int32_t> th(n_logical);
        std::vector<int> perm(n_logical);
        for (int i = 0; i < n_logical; ++i) perm[i] = i;
        if (permute) {
            std::mt19937 rng(seed);
            std::shuffle(perm.begin(), perm.end(), rng);
        }
        for (int lp = 0; lp < n_logical; ++lp) th[lp] = 2 + perm[lp];
        d.upload(table, th);
        const int maxM = N;
        qbuf = d.alloc<float>((size_t)maxM * c.nh * c.qhs());
        kbuf = d.alloc<float>((size_t)maxM * c.kv_dim());
        vbuf = d.alloc<float>((size_t)maxM * c.kv_dim());
        cells = d.alloc<int32_t>((size_t)maxM * cells_stride);
        ccount = d.alloc<int32_t>(maxM);
        out = d.alloc<float>((size_t)maxM * c.nh * c.hd);
        err = d.alloc<int32_t>(1);
        {
            int32_t zero = 0;
            d.upload(err, std::vector<int32_t>{zero});
        }
        d.sync();
    }
    ~PagedGpu() {
        d.free(kpool, (size_t)n_phys * c.P * c.kv_dim() * 4);
        d.free(vpool, (size_t)n_phys * c.P * c.kv_dim() * 4);
        d.free(table, n_logical * 4);
        d.free(qbuf, (size_t)N * c.nh * c.qhs() * 4);
        d.free(kbuf, (size_t)N * c.kv_dim() * 4);
        d.free(vbuf, (size_t)N * c.kv_dim() * 4);
        d.free(cells, (size_t)N * cells_stride * 4);
        d.free(ccount, N * 4);
        d.free(out, (size_t)N * c.nh * c.hd * 4);
        d.free(err, 4);
    }

    // Upload sparse cell lists once (outside any timed region).
    void upload_cells(int M, const std::vector<std::vector<int>> & cell_lists,
                      const std::vector<int> & counts) {
        std::vector<int32_t> ch((size_t)M * cells_stride, -1);
        std::vector<int32_t> cch(M);
        for (int m = 0; m < M; ++m) {
            cch[m] = counts[m];
            for (size_t j = 0; j < cell_lists[m].size(); ++j)
                ch[(size_t)m * cells_stride + j] = cell_lists[m][j];
        }
        d.upload(cells, ch);
        d.upload(ccount, cch);
    }

    int run_attention(int M, int pos0, bool dense, float scale = 0.0f) {
        QsaAttentionArgs aa;
        aa.q = qbuf;
        aa.k_pool = kpool;
        aa.v_pool = vpool;
        aa.block_table = table;
        aa.cells = dense ? nullptr : cells;
        aa.cells_count = dense ? nullptr : ccount;
        aa.out = out;
        aa.err_dev = err;
        aa.M = M;
        aa.pos0 = pos0;
        aa.n_heads = c.nh;
        aa.n_kv_heads = c.nkv;
        aa.head_dim = c.hd;
        aa.page_tokens = c.P;
        aa.n_phys_pages = n_phys;
        aa.n_logical_pages = n_logical;
        aa.cells_stride = cells_stride;
        aa.dense = dense;
        aa.has_gate = c.gate;
        aa.scale = scale;
        return si::gpu_qsa_attention(d.h, aa);
    }

    std::vector<float> read_out(int M) {
        d.sync();
        return d.read(out, (size_t)M * c.nh * c.hd);
    }
    int32_t read_err() {
        d.sync();
        return d.read(err, 1)[0];
    }
    void reset_err() {
        int32_t z = 0;
        d.upload(err, std::vector<int32_t>{z});
    }
};

}  // namespace

int main() {
    Dev dev;
    if (!dev.init()) return 2;

    const AttnCfg cq = cfg_qwen4();
    const AttnCfg ct2 = cfg_tiny(2, "tiny-6x2-gateoff");   // layer 2: indexer off, nkv=2
    const AttnCfg ct1 = cfg_tiny(4, "tiny-6x1-kv1");       // layer 4: n_kv_heads=1
    const AttnCfg cq_nogate = [&] {
        AttnCfg x = cq;
        x.name = "qwen4-nogate";
        x.gate = false;
        return x;
    }();

    int cases = 0;

    // One full scenario: populate KV in prefix+target chunks, run attention
    // (dense and/or sparse), compare with CPU oracle, verify append readback.
    auto scenario = [&](const AttnCfg & c, int N, int pos0, int M, bool dense,
                       bool sparse_all, bool permute, uint32_t seed,
                       const std::string & tag, bool marker_v = false,
                       bool zero_k = false) {
        ++cases;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        const int kvd = c.kv_dim();
        std::vector<float> qraw((size_t)N * c.nh * c.qhs());
        std::vector<float> kraw((size_t)N * kvd);
        std::vector<float> vlog((size_t)N * kvd);
        for (auto & x : qraw) x = nd(rng);
        for (auto & x : kraw) x = zero_k ? 0.0f : nd(rng);
        for (int t = 0; t < N; ++t) {
            for (int d = 0; d < kvd; ++d) {
                if (marker_v)
                    vlog[(size_t)t * kvd + d] = static_cast<float>(t + 1);
                else
                    vlog[(size_t)t * kvd + d] = nd(rng);
            }
        }
        std::vector<float> qw(c.hd), kw(c.hd);
        for (auto & x : qw) x = 1.0f + 0.1f * nd(rng);
        for (auto & x : kw) x = 1.0f + 0.1f * nd(rng);

        // CPU preprocess all q/k (positions == row index).
        std::vector<float> qprep_all, kprep_all;
        cpu_preprocess_qk(qraw, kraw, N, 0, c, qw, kw, qprep_all, kprep_all);

        PagedGpu g(dev, c, N, permute, seed + 1);
        // Upload norm weights into device buffers owned by the test via a small
        // persistent pair: reuse process_chunk's pointers through a helper.
        float *d_qw = dev.alloc<float>(c.hd);
        float *d_kw = dev.alloc<float>(c.hd);
        dev.upload(d_qw, qw);
        dev.upload(d_kw, kw);

        // Populate in two chunks: prefix [0,pos0), target [pos0,pos0+M).
        auto chunk = [&](int s, int mlen) {
            std::vector<float> qc((size_t)mlen * c.nh * c.qhs());
            std::vector<float> kc((size_t)mlen * kvd);
            std::vector<float> vc((size_t)mlen * kvd);
            std::copy(qraw.begin() + (size_t)s * c.nh * c.qhs(),
                      qraw.begin() + (size_t)(s + mlen) * c.nh * c.qhs(), qc.begin());
            std::copy(kraw.begin() + (size_t)s * kvd,
                      kraw.begin() + (size_t)(s + mlen) * kvd, kc.begin());
            std::copy(vlog.begin() + (size_t)s * kvd,
                      vlog.begin() + (size_t)(s + mlen) * kvd, vc.begin());
            // process_chunk expects host weights? It uses pa.q_norm_w=nullptr
            // unless set; patch via ABI wrapper directly below instead.
            QsaQkPreprocessArgs pa;
            pa.q = g.qbuf;
            pa.k = g.kbuf;
            pa.q_norm_w = d_qw;
            pa.k_norm_w = d_kw;
            pa.M = mlen;
            pa.pos0 = s;
            pa.n_heads = c.nh;
            pa.n_kv_heads = c.nkv;
            pa.head_dim = c.hd;
            pa.has_gate = c.gate;
            pa.rope_dim = c.rope_dim;
            pa.rope_base = c.base;
            pa.eps = c.eps;
            dev.upload(g.qbuf, qc);
            dev.upload(g.kbuf, kc);
            dev.upload(g.vbuf, vc);
            int rc = si::gpu_qsa_qk_preprocess(dev.h, pa);
            QSA_CHECK_EQ(rc, QSA_OK);
            QsaKvAppendArgs aa;
            aa.k_new = g.kbuf;
            aa.v_new = g.vbuf;
            aa.k_pool = g.kpool;
            aa.v_pool = g.vpool;
            aa.block_table = g.table;
            aa.M = mlen;
            aa.pos0 = s;
            aa.page_tokens = c.P;
            aa.kv_dim = kvd;
            aa.n_phys_pages = g.n_phys;
            aa.n_logical_pages = g.n_logical;
            aa.err_dev = g.err;
            rc = si::gpu_qsa_kv_append(dev.h, aa);
            QSA_CHECK_EQ(rc, QSA_OK);
            dev.sync();
            QSA_CHECK_EQ(g.read_err(), 0);
        };
        if (pos0 > 0) chunk(0, pos0);
        chunk(pos0, M);

        // Append readback through the permuted table.  Only the cells actually
        // populated by the prefix+target chunks [0, appended) are compared;
        // later pool slots are intentionally uninitialized.
        const int appended = pos0 + M;
        {
            const auto kp = dev.read(g.kpool, (size_t)g.n_phys * c.P * kvd);
            const auto vp = dev.read(g.vpool, (size_t)g.n_phys * c.P * kvd);
            const auto th = dev.read(g.table, g.n_logical);
            double kerr = 0.0, kerr_low = 0.0, verr = 0.0;
            int worst_t = -1;
            for (int t = 0; t < appended; ++t) {
                const int lp = t / c.P, slot = t % c.P;
                const int phys = th[lp];
                for (int d = 0; d < kvd; ++d) {
                    const size_t dst = ((size_t)phys * c.P + slot) * kvd + d;
                    const double ke = std::fabs(static_cast<double>(kp[dst]) -
                                                static_cast<double>(kprep_all[(size_t)t * kvd + d]));
                    const double ve = std::fabs(static_cast<double>(vp[dst]) -
                                                static_cast<double>(vlog[(size_t)t * kvd + d]));
                    if (t < 128) kerr_low = std::max(kerr_low, ke);
                    if (ke > kerr) { kerr = ke; worst_t = t; }
                    verr = std::max(verr, ve);
                }
            }
            // K is normed+RoPEd in f32: large positions show f32 trig rounding
            // vs the f64 oracle; low positions stay at rounding level.  V is
            // copied verbatim and must be bit-identical.
            QSA_CHECK(kerr_low <= 2e-5);
            QSA_CHECK(kerr <= 5e-4);
            QSA_CHECK(verr == 0.0);
            if (kerr > 1e-4f)
                std::printf("  [%s] append K readback max_abs=%.3e worst_t=%d lowpos=%.3e\n",
                            tag.c_str(), kerr, worst_t, kerr_low);
        }

        // CPU oracle for the target chunk.
        std::vector<float> qtarget((size_t)M * c.nh * c.qhs());
        std::copy(qprep_all.begin() + (size_t)pos0 * c.nh * c.qhs(),
                  qprep_all.begin() + (size_t)(pos0 + M) * c.nh * c.qhs(), qtarget.begin());
        std::vector<std::vector<int>> cell_lists(M);
        std::vector<int> counts(M);
        if (!dense) {
            for (int m = 0; m < M; ++m) {
                if (sparse_all) {
                    for (int t = 0; t < appended; ++t) cell_lists[m].push_back(t);
                } else {
                    // Sparse subset: first half of the populated context
                    // (non-contiguous pattern), plus a few later cells; the
                    // kernel's causal filter drops future entries for prefill.
                    for (int t = 0; t < appended / 2; ++t) cell_lists[m].push_back(t);
                    for (int t = appended / 2; t < appended; t += 7) cell_lists[m].push_back(t);
                    std::sort(cell_lists[m].begin(), cell_lists[m].end());
                    cell_lists[m].erase(std::unique(cell_lists[m].begin(), cell_lists[m].end()),
                                        cell_lists[m].end());
                }
                counts[m] = (int)cell_lists[m].size();
            }
            g.upload_cells(M, cell_lists, counts);
        }
        const auto ref = cpu_attention(qtarget, kprep_all, vlog, M, pos0, c,
                                       cell_lists, counts, dense);

        const int rc = g.run_attention(M, pos0, dense);
        QSA_CHECK_EQ(rc, QSA_OK);
        const auto got = g.read_out(M);
        QSA_CHECK_EQ(g.read_err(), 0);
        const double mae = max_abs_diff(got, ref);
        const double mre = max_rel_diff(got, ref);
        std::printf("  [%s] %s M=%d pos0=%d N=%d gate=%d perm=%d: max_abs=%.3e max_rel=%.3e\n",
                    tag.c_str(), dense ? "dense " : "sparse", M, pos0, N, (int)c.gate,
                    (int)permute, mae, mre);
        // f32 online-softmax kernel vs f64 oracle; measured worst ~3e-7.
        QSA_CHECK(mae <= 1e-5);
        if (mae > 1e-5) {
            size_t ai = 0;
            float gv = 0, rv = 0;
            max_abs_diff(got, ref, &ai, &gv, &rv);
            std::printf("    worst idx=%zu gpu=%.6f cpu=%.6f\n", ai, gv, rv);
        }

        // Sparse-with-all-cells must equal dense on the same chunk.
        if (!dense && sparse_all) {
            const int rc2 = g.run_attention(M, pos0, true);
            QSA_CHECK_EQ(rc2, QSA_OK);
            const auto dense_out = g.read_out(M);
            const double de = max_abs_diff(got, dense_out);
            QSA_CHECK(de <= 1e-5f);
            if (de > 1e-5f) std::printf("  [%s] sparse-vs-dense max_abs=%.3e\n", tag.c_str(), de);
        }

        // Causal marker check: uniform scores -> mean of visible V markers.
        if (marker_v && zero_k) {
            for (int m = 0; m < M; ++m) {
                const int qpos = pos0 + m;
                const float expected = (float)(qpos + 2) / 2.0f;  // mean(1..qpos+1)
                for (int h = 0; h < c.nh; ++h) {
                    const float * oh = got.data() + ((size_t)m * c.nh + h) * c.hd;
                    for (int d = 0; d < c.hd; ++d) {
                        if (std::fabs(oh[d] - expected) > 2e-3f) {
                            QSA_CHECK(false);
                            std::printf("  [causal] m=%d h=%d d=%d got=%.4f exp=%.4f\n",
                                        m, h, d, oh[d], expected);
                        }
                    }
                }
            }
        }

        si::gpu_free(dev.h, d_qw, c.hd * 4);
        si::gpu_free(dev.h, d_kw, c.hd * 4);
    };

    // ---- Qwen4-dims cropped contexts (16/2 heads, hd256, P16, gate on) ----
    for (int N : {1, 15, 17, 64, 2052}) {
        scenario(cq, N, N - 1, 1, /*dense=*/true, true, true, 1000 + N,
                 "qwen4-decode-dense-n" + std::to_string(N));
        if (N == 17 || N == 64 || N == 2052) {
            scenario(cq, N, N - 1, 1, false, N <= cq.topk_cells, true, 2000 + N,
                     "qwen4-decode-sparse-n" + std::to_string(N));
        }
    }
    // Chunk prefill / MTP verify semantics (M=4 contiguous, causal union).
    scenario(cq, 17, 13, 4, true, true, true, 3001, "qwen4-prefill-M4-dense");
    scenario(cq, 17, 13, 4, false, true, true, 3002, "qwen4-prefill-M4-union");
    scenario(cq, 104, 100, 4, true, true, true, 3003, "qwen4-verify-M4-pos100");

    // ---- tiny-synth (6/2 hd64 P8 gate off) + n_kv=1 layer override ----
    for (int N : {1, 7, 8, 9, 16, 17, 48}) {
        scenario(ct2, N, N - 1, 1, true, true, true, 4000 + N,
                 "tiny6x2-decode-dense-n" + std::to_string(N));
        if (N == 9 || N == 48)
            scenario(ct2, N, N - 1, 1, false, N <= ct2.topk_cells, true, 5000 + N,
                     "tiny6x2-decode-sparse-n" + std::to_string(N));
        scenario(ct1, N, N - 1, 1, true, true, true, 6000 + N,
                 "tiny6x1-decode-dense-n" + std::to_string(N));
    }
    scenario(ct2, 12, 5, 3, true, true, true, 7001, "tiny-prefill-M3-dense");
    scenario(ct2, 12, 5, 3, false, true, true, 7002, "tiny-prefill-M3-union");
    scenario(ct1, 20, 16, 4, true, true, true, 7003, "tiny-kv1-prefill-M4");

    // ---- Causal sensitivity: zero K (uniform scores), marker V ----
    scenario(ct2, 12, 8, 4, false, true, true, 8001, "causal-marker-union",
             /*marker_v=*/true, /*zero_k=*/true);
    scenario(ct2, 12, 8, 4, true, true, true, 8002, "causal-marker-dense", true, true);

    // ---- Gate-off flag on qwen4 dims (layout hd, no gate half) ----
    scenario(cq_nogate, 64, 63, 1, true, true, true, 9001, "qwen4-nogate-decode");

    // ---- Identity block table path (permute=false) ----
    scenario(ct2, 17, 16, 1, true, true, false, 9101, "tiny-identity-table");

    // ---- Invalid block table must surface a negative device error ----
    {
        const AttnCfg & c = ct2;
        PagedGpu g(dev, c, 16, false, 1);
        std::vector<int32_t> bad_table(g.n_logical, 0);
        bad_table[0] = 99999;  // out of physical range for logical page 0
        dev.upload(g.table, bad_table);
        std::vector<float> kc((size_t)c.kv_dim(), 0.1f), vc((size_t)c.kv_dim(), 0.1f);
        std::vector<float> qc((size_t)c.nh * c.qhs(), 0.1f);
        float *dqw = dev.alloc<float>(c.hd), *dkw = dev.alloc<float>(c.hd);
        dev.upload(dqw, std::vector<float>(c.hd, 1.0f));
        dev.upload(dkw, std::vector<float>(c.hd, 1.0f));
        QsaQkPreprocessArgs pa;
        pa.q = g.qbuf; pa.k = g.kbuf; pa.q_norm_w = dqw; pa.k_norm_w = dkw;
        pa.M = 1; pa.pos0 = 0; pa.n_heads = c.nh; pa.n_kv_heads = c.nkv;
        pa.head_dim = c.hd; pa.has_gate = c.gate; pa.rope_dim = c.rope_dim;
        pa.rope_base = c.base; pa.eps = c.eps;
        dev.upload(g.qbuf, qc); dev.upload(g.kbuf, kc); dev.upload(g.vbuf, vc);
        QSA_CHECK_EQ(si::gpu_qsa_qk_preprocess(dev.h, pa), QSA_OK);
        QsaKvAppendArgs aa;
        aa.k_new = g.kbuf; aa.v_new = g.vbuf; aa.k_pool = g.kpool; aa.v_pool = g.vpool;
        aa.block_table = g.table; aa.M = 1; aa.pos0 = 0; aa.page_tokens = c.P;
        aa.kv_dim = c.kv_dim(); aa.n_phys_pages = g.n_phys;
        aa.n_logical_pages = g.n_logical; aa.err_dev = g.err;
        QSA_CHECK_EQ(si::gpu_qsa_kv_append(dev.h, aa), QSA_OK);
        QSA_CHECK_EQ(g.read_err(), SI_QSA_ATTN_ERR_TABLE);
        si::gpu_free(dev.h, dqw, c.hd * 4);
        si::gpu_free(dev.h, dkw, c.hd * 4);
    }

    // ---- Argument validation ----
    {
        QsaAttentionArgs aa{};
        aa.M = 1; aa.pos0 = 0; aa.n_heads = 6; aa.n_kv_heads = 2; aa.head_dim = 64;
        aa.page_tokens = 8; aa.n_phys_pages = 4; aa.n_logical_pages = 1;
        QSA_CHECK_EQ(si::gpu_qsa_attention(dev.h, aa), QSA_ERR_ARG);
        aa.q = (float *)1; aa.k_pool = (float *)1; aa.v_pool = (float *)1;
        aa.block_table = (int32_t *)1; aa.out = (float *)1;
        aa.dense = false; aa.cells = nullptr; aa.cells_count = nullptr;
        QSA_CHECK_EQ(si::gpu_qsa_attention(dev.h, aa), QSA_ERR_ARG);
        aa.dense = true;
        aa.n_heads = 6; aa.n_kv_heads = 4;  // not divisible
        QSA_CHECK_EQ(si::gpu_qsa_attention(dev.h, aa), QSA_ERR_DIM);
    }

    // ---- Microbenchmark: decode M=1, qwen4 dims, 2048 sparse cells ----
    {
        const AttnCfg c = cq;
        const int N = 2052, pos0 = N - 1;
        PagedGpu g(dev, c, N, true, 4242);
        std::mt19937 rng(4243);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        const int kvd = c.kv_dim();
        std::vector<float> qraw((size_t)N * c.nh * c.qhs());
        std::vector<float> kraw((size_t)N * kvd), vraw((size_t)N * kvd);
        for (auto & x : qraw) x = nd(rng);
        for (auto & x : kraw) x = nd(rng);
        for (auto & x : vraw) x = nd(rng);
        std::vector<float> qw(c.hd, 1.0f), kw(c.hd, 1.0f);
        float *dqw = dev.alloc<float>(c.hd), *dkw = dev.alloc<float>(c.hd);
        dev.upload(dqw, qw); dev.upload(dkw, kw);
        auto fill_chunk = [&](int s, int mlen) {
            std::vector<float> qc((size_t)mlen * c.nh * c.qhs());
            std::vector<float> kc((size_t)mlen * kvd), vc((size_t)mlen * kvd);
            std::copy(qraw.begin() + (size_t)s * c.nh * c.qhs(),
                      qraw.begin() + (size_t)(s + mlen) * c.nh * c.qhs(), qc.begin());
            std::copy(kraw.begin() + (size_t)s * kvd,
                      kraw.begin() + (size_t)(s + mlen) * kvd, kc.begin());
            std::copy(vraw.begin() + (size_t)s * kvd,
                      vraw.begin() + (size_t)(s + mlen) * kvd, vc.begin());
            dev.upload(g.qbuf, qc); dev.upload(g.kbuf, kc); dev.upload(g.vbuf, vc);
            QsaQkPreprocessArgs pa;
            pa.q = g.qbuf; pa.k = g.kbuf; pa.q_norm_w = dqw; pa.k_norm_w = dkw;
            pa.M = mlen; pa.pos0 = s; pa.n_heads = c.nh; pa.n_kv_heads = c.nkv;
            pa.head_dim = c.hd; pa.has_gate = c.gate; pa.rope_dim = c.rope_dim;
            pa.rope_base = c.base; pa.eps = c.eps;
            QSA_CHECK_EQ(si::gpu_qsa_qk_preprocess(dev.h, pa), QSA_OK);
            QsaKvAppendArgs aa;
            aa.k_new = g.kbuf; aa.v_new = g.vbuf; aa.k_pool = g.kpool; aa.v_pool = g.vpool;
            aa.block_table = g.table; aa.M = mlen; aa.pos0 = s; aa.page_tokens = c.P;
            aa.kv_dim = kvd; aa.n_phys_pages = g.n_phys; aa.n_logical_pages = g.n_logical;
            aa.err_dev = g.err;
            QSA_CHECK_EQ(si::gpu_qsa_kv_append(dev.h, aa), QSA_OK);
        };
        fill_chunk(0, N - 1);
        fill_chunk(pos0, 1);
        dev.sync();
        // Sparse list: first 2048 cells (512 pools x 4), dropping last pool.
        // Cells are uploaded once; the timed lambda only enqueues the kernel
        // (no synchronous H2D inside the timed region).
        std::vector<std::vector<int>> lists(1);
        lists[0].resize(2048);
        for (int t = 0; t < 2048; ++t) lists[0][t] = t;
        std::vector<int> counts{2048};
        g.upload_cells(1, lists, counts);
        constexpr int kBenchCells = 2048;
        QSA_CHECK_EQ(g.run_attention(1, kBenchCells - 1, false), QSA_OK);
        dev.sync();
        const double us_sparse = time_kernel_us(dev.h, 50, [&] {
            g.run_attention(1, kBenchCells - 1, false);
        });
        // Dense 0..2047 (same visit count for an apples-to-apples timing).
        QSA_CHECK_EQ(g.run_attention(1, kBenchCells - 1, true), QSA_OK);
        dev.sync();
        const double us_dense = time_kernel_us(dev.h, 50, [&] {
            g.run_attention(1, kBenchCells - 1, true);
        });
        // Unique KV bytes once (both KV heads); as-issued bytes count every
        // query-head block reading its GQA slice (group=8), before L2 reuse.
        const size_t bytes_unique = (size_t)kBenchCells * 2 * kvd * sizeof(float);
        const size_t bytes_issued = (size_t)c.nh * kBenchCells * 2 * c.hd * sizeof(float);
        std::printf("[bench] decode sparse M=1 cells=%d qwen4 hd256 GQA16/2: "
                    "%.2f us/kernel; unique K+V %.2f MiB (%.1f GB/s), as-issued %.2f MiB "
                    "(%.1f GB/s; GQA group=8 re-reads, L2 may absorb)\n",
                    kBenchCells, us_sparse, bytes_unique / 1048576.0,
                    bytes_unique / (us_sparse * 1e-6) / 1e9,
                    bytes_issued / 1048576.0, bytes_issued / (us_sparse * 1e-6) / 1e9);
        std::printf("[bench] decode dense  M=1 cells=%d qwen4 hd256 GQA16/2: "
                    "%.2f us/kernel; unique K+V %.2f MiB (%.1f GB/s), as-issued %.2f MiB "
                    "(%.1f GB/s)\n",
                    kBenchCells, us_dense, bytes_unique / 1048576.0,
                    bytes_unique / (us_dense * 1e-6) / 1e9,
                    bytes_issued / 1048576.0, bytes_issued / (us_dense * 1e-6) / 1e9);
        si::gpu_free(dev.h, dqw, c.hd * 4);
        si::gpu_free(dev.h, dkw, c.hd * 4);
    }

    // Backend accounting only; physical free/total GiB come from
    // `rocm-smi --showmeminfo vram` in run_w2_tests.sh (VramManager owns
    // hipMemGetInfo in production; tests must not call it directly).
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
    std::printf("[cases] %d attention scenarios\n", cases);

    if (g_fail == 0) {
        std::printf("ALL W2 ATTENTION TESTS PASSED\n");
        return 0;
    }
    std::printf("W2 ATTENTION TESTS FAILED: %d check(s)\n", g_fail);
    return 1;
}
