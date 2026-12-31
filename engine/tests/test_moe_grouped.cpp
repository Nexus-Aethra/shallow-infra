// W1 test — gpu_moe_grouped slot-pool grouped MoE GEMM (compute stream, async).
//
// Covers Q8_0 and Q4_K pools, the tiny-synth geometry (12 experts / top-3 /
// hidden=192 / ff=96 / 5 slots) and Qwen4-style geometry (256 / top-8 /
// 2048 / 512 / 16 slots), a 256-expert / 32-slot Q8 pool, a small K-aligned
// synthetic Q4 pool, n_tokens in {1,4,16}, slot_map=-1 skipping, zero
// initialization / weighted accumulation, and the zero-copy / zero-sync
// stats contract around the launch.
//
// CPU oracle: dequantize every resident slot once with engine/quant.hpp, then
// run gate/up matvec -> silu*up -> down matvec -> weighted sum in double.
//
// `test_moe_grouped bench` prints grouped-kernel timing.
#include "../gpu/gpu.hpp"
#include "../model/quant.hpp"
#include "../model/model_spec.hpp"
#include "../../plugins/shallow-infra-backend-mi50/cpp/moe/gfx906_moe_grouped_abi.h"
#include "../../plugins/shallow-infra-backend-mi50/cpp/gemm/gfx906_gemm_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace si;

namespace {

int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

struct Rng {
    uint32_t s = 0x2468ACE1u;
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() >> 8) * (1.0f / 16777216.0f));
    }
    int8_t i8() { return static_cast<int8_t>(next() >> 24); }
    uint8_t u8() { return static_cast<uint8_t>(next() >> 24); }
};

uint16_t f32_to_fp16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

const char * tname(int t) {
    switch (t) { case 8: return "Q8_0"; case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K"; default: return "?"; }
}

// Fill one quantized matrix of `rows` x `cols` (GGUF layout) into `dst`.
void fill_quant_matrix(uint8_t * dst, int w_type, int rows, int cols, Rng & rng) {
    const GgufType gt = static_cast<GgufType>(w_type);
    const size_t rb = type_row_bytes(gt, static_cast<size_t>(cols));
    const int nb = cols / static_cast<int>(type_block_elems(gt));
    for (int r = 0; r < rows; ++r) {
        uint8_t * row = dst + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = row + static_cast<size_t>(b) * type_block_bytes(gt);
            // Realistic calibrated magnitudes (small fp16 block scales and
            // small 6-bit/int8 sub-scales) so activations stay O(1..100),
            // matching real GGUF distributions rather than max-range noise.
            if (w_type == 8) {
                struct B { uint16_t d; int8_t qs[32]; };
                auto * p = reinterpret_cast<B *>(blk);
                p->d = f32_to_fp16(0.005f);
                for (int i = 0; i < 32; ++i) p->qs[i] = rng.i8();
            } else if (w_type == 12) {
                struct B { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
                auto * p = reinterpret_cast<B *>(blk);
                p->d = f32_to_fp16(0.004f); p->dmin = f32_to_fp16(0.001f);
                for (int i = 0; i < 12; ++i) p->scales[i] = 4;
                for (int i = 0; i < 128; ++i) p->qs[i] = rng.u8();
            } else if (w_type == 13) {
                struct B { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
                auto * p = reinterpret_cast<B *>(blk);
                p->d = f32_to_fp16(0.004f); p->dmin = f32_to_fp16(0.001f);
                for (int i = 0; i < 12; ++i) p->scales[i] = 4;
                for (int i = 0; i < 32; ++i) p->qh[i] = rng.u8();
                for (int i = 0; i < 128; ++i) p->qs[i] = rng.u8();
            } else {
                struct B { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
                auto * p = reinterpret_cast<B *>(blk);
                for (int i = 0; i < 128; ++i) p->ql[i] = rng.u8();
                for (int i = 0; i < 64; ++i) p->qh[i] = rng.u8();
                for (int i = 0; i < 16; ++i) p->scales[i] = static_cast<int8_t>(1 + rng.next() % 5u);
                p->d = f32_to_fp16(0.002f);
            }
        }
    }
}

struct SlotPools {
    int w_type = 0, down_w_type = 0, n_slots = 0, hidden = 0, ff = 0;
    size_t stride_gu = 0, stride_d = 0;
    std::vector<uint8_t> gate, up, downb;
    // Dequantized oracle: [slot][rows*cols]
    std::vector<float> dg, du, dd;

    size_t gu_bytes() const { return stride_gu * n_slots; }
    size_t d_bytes() const { return stride_d * n_slots; }
};

SlotPools build_pools(int w_type, int n_slots, int hidden, int ff, Rng & rng, bool dequant, int down_w_type = 0) {
    SlotPools p;
    if (down_w_type <= 0) down_w_type = w_type;
    p.w_type = w_type; p.down_w_type = down_w_type; p.n_slots = n_slots; p.hidden = hidden; p.ff = ff;
    const GgufType gt = static_cast<GgufType>(w_type);
    const GgufType gtd = static_cast<GgufType>(down_w_type);
    const size_t rb_gu = type_row_bytes(gt, static_cast<size_t>(hidden));
    const size_t rb_d = type_row_bytes(gtd, static_cast<size_t>(ff));
    p.stride_gu = static_cast<size_t>(ff) * rb_gu;
    p.stride_d = static_cast<size_t>(hidden) * rb_d;
    p.gate.assign(p.stride_gu * n_slots, 0);
    p.up.assign(p.stride_gu * n_slots, 0);
    p.downb.assign(p.stride_d * n_slots, 0);
    for (int s = 0; s < n_slots; ++s) {
        fill_quant_matrix(p.gate.data() + static_cast<size_t>(s) * p.stride_gu, w_type, ff, hidden, rng);
        fill_quant_matrix(p.up.data() + static_cast<size_t>(s) * p.stride_gu, w_type, ff, hidden, rng);
        fill_quant_matrix(p.downb.data() + static_cast<size_t>(s) * p.stride_d, down_w_type, hidden, ff, rng);
    }
    if (dequant) {
        p.dg.resize(static_cast<size_t>(n_slots) * ff * hidden);
        p.du.resize(p.dg.size());
        p.dd.resize(static_cast<size_t>(n_slots) * hidden * ff);
        for (int s = 0; s < n_slots; ++s) {
            for (int r = 0; r < ff; ++r) {
                dequantize_row(p.gate.data() + s * p.stride_gu + static_cast<size_t>(r) * rb_gu, gt,
                               hidden, p.dg.data() + (static_cast<size_t>(s) * ff + r) * hidden);
                dequantize_row(p.up.data() + s * p.stride_gu + static_cast<size_t>(r) * rb_gu, gt,
                               hidden, p.du.data() + (static_cast<size_t>(s) * ff + r) * hidden);
            }
            for (int r = 0; r < hidden; ++r) {
                dequantize_row(p.downb.data() + s * p.stride_d + static_cast<size_t>(r) * rb_d, gtd, ff,
                               p.dd.data() + (static_cast<size_t>(s) * hidden + r) * ff);
            }
        }
    }
    return p;
}

double dot_f32(const float * a, const float * b, int n) {
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * b[i];
    return acc;
}

// Deterministic routing: map experts to slots with several -1 holes; every
// 7th assignment targets an absent expert to exercise skipping.
void make_routing(const SlotPools & p, int n_experts, int n_tokens, int top_k,
                  std::vector<int32_t> & slot_map, std::vector<int32_t> & experts,
                  std::vector<float> & weights, bool all_absent = false) {
    slot_map.assign(n_experts, -1);
    if (!all_absent) {
        for (int e = 0; e < n_experts; ++e) {
            if (e % 11 == 3 || e % 17 == 9) continue;  // holes
            slot_map[e] = (e * 13 + 5) % p.n_slots;
        }
    }
    experts.assign(static_cast<size_t>(n_tokens) * top_k, 0);
    weights.assign(experts.size(), 0.0f);
    Rng rng;
    for (int a = 0; a < n_tokens * top_k; ++a) {
        if (all_absent) {
            experts[a] = 0;
        } else if (a % 7 == 6) {
            // Pick an expert whose map is -1 (search a few ids).
            int e = 0;
            for (int tries = 0; tries < n_experts && slot_map[e] >= 0; ++tries) e = (e + 1) % n_experts;
            experts[a] = e;
        } else {
            experts[a] = (a * 37 + 11) % n_experts;
        }
        weights[a] = 0.5f + 0.5f * rng.uniform(0.0f, 1.0f);
    }
}

struct MoeResult { float max_abs = 0, max_scale_rel = 0; double max_out = 0; int skipped = 0; int active = 0; };

MoeResult run_moe_case(GpuHandle * h, const SlotPools & p, int n_experts, int n_tokens, int top_k,
                       Rng & rng, bool all_absent = false) {
    MoeResult mr;
    std::vector<int32_t> slot_map, experts;
    std::vector<float> weights;
    make_routing(p, n_experts, n_tokens, top_k, slot_map, experts, weights, all_absent);

    std::vector<float> x(static_cast<size_t>(n_tokens) * p.hidden);
    for (auto & v : x) v = rng.uniform(-0.4f, 0.4f);
    std::vector<float> ref(static_cast<size_t>(n_tokens) * p.hidden, 0.0f);
    std::vector<float> hvec(p.ff);

    // CPU oracle.
    for (int a = 0; a < n_tokens * top_k; ++a) {
        const int t = a / top_k;
        const int e = experts[a];
        if (e < 0 || e >= n_experts) { ++mr.skipped; continue; }
        const int s = slot_map[e];
        if (s < 0 || s >= p.n_slots) { ++mr.skipped; continue; }
        ++mr.active;
        const float * xt = x.data() + static_cast<size_t>(t) * p.hidden;
        const float * wg = p.dg.data() + static_cast<size_t>(s) * p.ff * p.hidden;
        const float * wu = p.du.data() + static_cast<size_t>(s) * p.ff * p.hidden;
        const float * wd = p.dd.data() + static_cast<size_t>(s) * p.hidden * p.ff;
        for (int r = 0; r < p.ff; ++r) {
            const double g = dot_f32(wg + static_cast<size_t>(r) * p.hidden, xt, p.hidden);
            const double u = dot_f32(wu + static_cast<size_t>(r) * p.hidden, xt, p.hidden);
            const float gf = static_cast<float>(g);
            hvec[r] = (gf / (1.0f + std::exp(-gf))) * static_cast<float>(u);
        }
        float * ot = ref.data() + static_cast<size_t>(t) * p.hidden;
        for (int rr = 0; rr < p.hidden; ++rr) {
            const double d = dot_f32(wd + static_cast<size_t>(rr) * p.ff, hvec.data(), p.ff);
            ot[rr] += weights[a] * static_cast<float>(d);
        }
    }

    // Device uploads.
    void * gate_d = gpu_upload(h, p.gate.data(), p.gate.size());
    void * up_d = gpu_upload(h, p.up.data(), p.up.size());
    void * down_d = gpu_upload(h, p.downb.data(), p.downb.size());
    int32_t * map_d = static_cast<int32_t *>(gpu_upload(h, slot_map.data(), slot_map.size() * 4));
    int32_t * exp_d = static_cast<int32_t *>(gpu_upload(h, experts.data(), experts.size() * 4));
    float * w_d = static_cast<float *>(gpu_upload(h, weights.data(), weights.size() * 4));
    float * x_d = static_cast<float *>(gpu_upload(h, x.data(), x.size() * 4));
    float * out_d = static_cast<float *>(gpu_alloc(h, ref.size() * 4));
    CHECK(gate_d && up_d && down_d && map_d && exp_d && w_d && x_d && out_d);

    GpuMoeGroupedArgs args{};
    args.gate_slots = gate_d; args.up_slots = up_d; args.down_slots = down_d;
    args.slot_map = map_d; args.token_experts = exp_d; args.token_weights = w_d;
    args.w_type = p.w_type;
    args.down_w_type = p.down_w_type;
    args.n_tokens = n_tokens; args.top_k = top_k; args.n_slots = p.n_slots; args.n_experts = n_experts;
    args.hidden = p.hidden; args.ff = p.ff;
    args.slot_stride_gate_up = p.stride_gu; args.slot_stride_down = p.stride_d;
    args.x = x_d; args.out = out_d;

    GpuBackendStats s0{}, s1{};
    gpu_stats(h, &s0);
    const bool ok = gpu_moe_grouped(h, args);
    gpu_stats(h, &s1);
    CHECK(ok);
    CHECK(s1.h2d_bytes == s0.h2d_bytes);
    CHECK(s1.d2h_bytes == s0.d2h_bytes);
    CHECK(s1.host_syncs == s0.host_syncs);
    CHECK(s1.copy_ops == s0.copy_ops);
    CHECK(s1.compute_ops == s0.compute_ops + 1);

    CHECK(gpu_compute_sync(h));
    std::vector<float> y(ref.size(), -12345.0f);
    CHECK(gpu_d2h_sync(h, y.data(), out_d, y.size() * 4));

    double scale = 1e-6;
    for (float v : ref) scale = std::max(scale, static_cast<double>(std::fabs(v)));
    mr.max_out = scale;
    for (size_t i = 0; i < y.size(); ++i) {
        const float diff = std::fabs(y[i] - ref[i]);
        mr.max_abs = std::max(mr.max_abs, diff);
        mr.max_scale_rel = std::max<double>(mr.max_scale_rel, diff / scale);
    }
    // f32 associativity over three matvecs + atomics; relative-to-output-scale
    // tolerance, plus an absolute floor for near-zero outputs.
    const float tol_abs = std::max(2e-2f, static_cast<float>(scale) * 5e-3f);
    if (!(mr.max_scale_rel <= 5e-3 || mr.max_abs <= tol_abs)) {
        std::fprintf(stderr, "  MOE MISMATCH %s/%s n_tok=%d topk=%d: max_abs=%.4e scale_rel=%.4e "
                             "scale=%.3f tol_abs=%.3e active=%d skipped=%d\n",
                     tname(p.w_type), tname(p.down_w_type), n_tokens, top_k, mr.max_abs, mr.max_scale_rel, scale, tol_abs,
                     mr.active, mr.skipped);
        ++g_fail;
    }
    if (all_absent) {
        for (float v : y) if (v != 0.0f) { std::fprintf(stderr, "  absent-map output not zero\n"); ++g_fail; break; }
    }

    gpu_free(h, gate_d, p.gate.size()); gpu_free(h, up_d, p.up.size()); gpu_free(h, down_d, p.downb.size());
    gpu_free(h, map_d, slot_map.size() * 4); gpu_free(h, exp_d, experts.size() * 4);
    gpu_free(h, w_d, weights.size() * 4); gpu_free(h, x_d, x.size() * 4); gpu_free(h, out_d, ref.size() * 4);
    return mr;
}

std::string find_config(const char * name) {
    const char * env = std::getenv("W1_CONFIG_DIR");
    std::vector<std::string> dirs;
    if (env && *env) dirs.emplace_back(env);
    dirs.push_back("configs"); dirs.push_back("../configs"); dirs.push_back("../../configs");
    for (const auto & d : dirs) {
        const std::string pth = d + "/" + name;
        FILE * f = std::fopen(pth.c_str(), "r");
        if (f) { std::fclose(f); return pth; }
    }
    return "";
}

void print_meminfo() {
    size_t fb = 0, tb = 0;
    if (si_hip_gfx906_device_meminfo(&fb, &tb) == 0)
        std::printf("[meminfo] total=%.3f GiB free=%.3f GiB (%zu / %zu B)\n",
                     tb / 1073741824.0, fb / 1073741824.0, tb, fb);
}

int run_tests() {
    print_meminfo();
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) { std::fprintf(stderr, "create failed: %s\n", err); return 1; }

    ModelSpec tiny, qwen;
    std::string tp = find_config("tiny-synth.json");
    std::string qp = find_config("qwen4-35b-a3b.json");
    int tiny_experts = 12, tiny_topk = 3, tiny_hidden = 192, tiny_ff = 96;
    int q_experts = 256, q_topk = 8, q_hidden = 2048, q_ff = 512;
    if (!tp.empty() && load_model_spec_file(tp.c_str(), tiny, nullptr)) {
        tiny_experts = tiny.moe.n_experts; tiny_topk = tiny.moe.top_k;
        tiny_hidden = tiny.hidden; tiny_ff = tiny.moe.expert_ff;
        std::printf("[config] tiny-synth %d experts top%d hidden=%d ff=%d\n",
                    tiny_experts, tiny_topk, tiny_hidden, tiny_ff);
    }
    if (!qp.empty() && load_model_spec_file(qp.c_str(), qwen, nullptr)) {
        q_experts = qwen.moe.n_experts; q_topk = qwen.moe.top_k;
        q_hidden = qwen.hidden; q_ff = qwen.moe.expert_ff;
        std::printf("[config] qwen-style %d experts top%d hidden=%d ff=%d\n",
                    q_experts, q_topk, q_hidden, q_ff);
    }

    Rng rng;

    // 1) Non-Qwen4 tiny geometry, Q8_0 (192/96 are 32-aligned), all token counts.
    {
        SlotPools p = build_pools(8, 5, tiny_hidden, tiny_ff, rng, true);
        for (int nt : {1, 4, 16}) {
            MoeResult mr = run_moe_case(h, p, tiny_experts, nt, tiny_topk, rng);
            std::printf("[MOE] Q8_0 tiny  E=%d K=%d H=%d F=%d slots=5 nt=%-2d active=%d skip=%d "
                        "max_abs=%.3e scale_rel=%.3e\n",
                        tiny_experts, tiny_topk, tiny_hidden, tiny_ff, nt, mr.active, mr.skipped,
                        mr.max_abs, mr.max_scale_rel);
        }
        // All maps absent -> zero output, no contribution.
        MoeResult z = run_moe_case(h, p, tiny_experts, 4, tiny_topk, rng, true);
        std::printf("[MOE] Q8_0 tiny all-absent nt=4 max_abs=%.3e (expect 0)\n", z.max_abs);
    }

    // 2) Small K-aligned synthetic Q4_K pool (proves dynamic K-quant shapes).
    {
        SlotPools p = build_pools(12, 5, 768, 256, rng, true);
        MoeResult mr = run_moe_case(h, p, 12, 4, 3, rng);
        std::printf("[MOE] Q4_K small E=12 K=3 H=768 F=256 slots=5 nt=4 max_abs=%.3e scale_rel=%.3e\n",
                    mr.max_abs, mr.max_scale_rel);
    }

    // 3) Qwen4-style Q4_K pool (2048/512 are 256-aligned), n_tokens 1/4/16.
    {
        SlotPools p = build_pools(12, 16, q_hidden, q_ff, rng, true);
        for (int nt : {1, 4, 16}) {
            MoeResult mr = run_moe_case(h, p, q_experts, nt, q_topk, rng);
            std::printf("[MOE] Q4_K qwen E=%d K=%d H=%d F=%d slots=16 nt=%-2d active=%d skip=%d "
                        "max_abs=%.3e scale_rel=%.3e\n",
                        q_experts, q_topk, q_hidden, q_ff, nt, mr.active, mr.skipped,
                        mr.max_abs, mr.max_scale_rel);
        }
    }

    // 3b) Mixed gate/up x down K-quant types (model UD-Q4_K_XL combinations:
    //     gu in {Q4_K, Q5_K}, down in {Q5_K, Q6_K}) plus fallback mix (gu Q5_K,
    //     down Q4_K, unsupported KindDown=1) to verify clean fallback.
    for (int gu_t : {12, 13}) {
        for (int d_t : {13, 14}) {
            SlotPools p = build_pools(gu_t, 16, q_hidden, q_ff, rng, true, d_t);
            for (int nt : {1, 4}) {
                MoeResult mr = run_moe_case(h, p, q_experts, nt, q_topk, rng);
                std::printf("[MOE] MIX %s/%s H=%d F=%d slots=16 nt=%-2d max_abs=%.3e scale_rel=%.3e\n",
                            tname(gu_t), tname(d_t), q_hidden, q_ff, nt, mr.max_abs, mr.max_scale_rel);
            }
        }
    }
    {
        SlotPools pq6 = build_pools(12, 16, 1024, 768, rng, true, 14);
        MoeResult mrq6 = run_moe_case(h, pq6, q_experts, 2, q_topk, rng);
        std::printf("[MOE] Q6K ODD NB H=1024 F=768 nb=3 max_abs=%.3e scale_rel=%.3e\n",
                    mrq6.max_abs, mrq6.max_scale_rel);
        SlotPools p = build_pools(13, 8, 1024, 512, rng, true, 12);
        MoeResult mr = run_moe_case(h, p, q_experts, 2, q_topk, rng);
        std::printf("[MOE] FALLBACK MIX Q5_K/Q4_K H=1024 F=512 max_abs=%.3e scale_rel=%.3e\n",
                    mr.max_abs, mr.max_scale_rel);
    }

    // 4) 256 experts / 32 slots Q8_0 pool (arbitrary slot count + larger pool).
    {
        SlotPools p = build_pools(8, 32, q_hidden, q_ff, rng, true);
        MoeResult mr = run_moe_case(h, p, q_experts, 4, q_topk, rng);
        std::printf("[MOE] Q8_0 qwen E=%d K=%d H=%d F=%d slots=32 nt=4 active=%d skip=%d "
                    "max_abs=%.3e scale_rel=%.3e\n",
                    q_experts, q_topk, q_hidden, q_ff, mr.active, mr.skipped, mr.max_abs, mr.max_scale_rel);
    }

    // 5) Negative / validation paths.
    {
        SlotPools p = build_pools(8, 2, 192, 96, rng, false);
        void * gate_d = gpu_upload(h, p.gate.data(), p.gate.size());
        void * up_d = gpu_upload(h, p.up.data(), p.up.size());
        void * down_d = gpu_upload(h, p.downb.data(), p.downb.size());
        int32_t map_h[4] = {0, 1, -1, 0};
        int32_t exp_h[2] = {0, 1};
        float w_h[2] = {1.0f, 1.0f};
        float x_h[192] = {0};
        float out_h[192] = {0};
        int32_t * map_d = static_cast<int32_t *>(gpu_upload(h, map_h, sizeof(map_h)));
        int32_t * exp_d = static_cast<int32_t *>(gpu_upload(h, exp_h, sizeof(exp_h)));
        float * w_d = static_cast<float *>(gpu_upload(h, w_h, sizeof(w_h)));
        float * x_d = static_cast<float *>(gpu_upload(h, x_h, sizeof(x_h)));
        float * out_d = static_cast<float *>(gpu_alloc(h, sizeof(out_h)));
        GpuMoeGroupedArgs a{};
        a.gate_slots = gate_d; a.up_slots = up_d; a.down_slots = down_d;
        a.slot_map = map_d; a.token_experts = exp_d; a.token_weights = w_d;
        a.w_type = 8; a.n_tokens = 1; a.top_k = 2; a.n_slots = 2; a.n_experts = 4;
        a.hidden = 192; a.ff = 96; a.slot_stride_gate_up = p.stride_gu; a.slot_stride_down = p.stride_d;
        a.x = x_d; a.out = out_d;
        GpuBackendStats s0{}; gpu_stats(h, &s0);
        CHECK(gpu_moe_grouped(h, a));
        GpuMoeGroupedArgs bad = a;
        bad.slot_stride_gate_up += 1;
        CHECK(!gpu_moe_grouped(h, bad));
        bad = a; bad.w_type = 20;
        CHECK(!gpu_moe_grouped(h, bad));
        bad = a; bad.n_tokens = 0;
        CHECK(!gpu_moe_grouped(h, bad));
        bad = a; bad.gate_slots = nullptr;
        CHECK(!gpu_moe_grouped(h, bad));
        GpuBackendStats s1{}; gpu_stats(h, &s1);
        CHECK(s1.compute_ops == s0.compute_ops + 1);
        CHECK(s1.host_syncs == s0.host_syncs);
        gpu_compute_sync(h);
        gpu_free(h, gate_d, p.gate.size()); gpu_free(h, up_d, p.up.size()); gpu_free(h, down_d, p.downb.size());
        gpu_free(h, map_d, sizeof(map_h)); gpu_free(h, exp_d, sizeof(exp_h)); gpu_free(h, w_d, sizeof(w_h));
        gpu_free(h, x_d, sizeof(x_h)); gpu_free(h, out_d, sizeof(out_h));
        std::printf("[neg] moe stride/type/dim/null rejection OK\n");
    }

    GpuBackendStats sf{};
    gpu_stats(h, &sf);
    std::printf("[stats] tracked live=%llu peak=%llu B (peak=%.2f MiB); h2d=%llu d2h=%llu "
                "compute=%llu host_syncs=%llu\n",
                (unsigned long long)sf.device_bytes_live, (unsigned long long)sf.device_bytes_peak,
                sf.device_bytes_peak / 1048576.0,
                (unsigned long long)sf.h2d_bytes, (unsigned long long)sf.d2h_bytes,
                (unsigned long long)sf.compute_ops, (unsigned long long)sf.host_syncs);
    gpu_destroy(h);
    print_meminfo();
    if (g_fail == 0) { std::printf("test_moe_grouped: OK\n"); return 0; }
    std::printf("test_moe_grouped: %d FAILURES\n", g_fail);
    return 1;
}

int run_bench() {
    print_meminfo();
    char err[256] = {0};
    GpuHandle * h = gpu_create_hip(err, sizeof(err));
    if (!h) { std::fprintf(stderr, "create failed: %s\n", err); return 1; }
    Rng rng;
    const int n_tokens = 16, top_k = 8, n_slots = 16, n_experts = 256, hidden = 2048, ff = 512;

    for (int wtype : {12, 8}) {
        SlotPools p = build_pools(wtype, n_slots, hidden, ff, rng, false);
        std::vector<int32_t> sm, ex; std::vector<float> wt;
        make_routing(p, n_experts, n_tokens, top_k, sm, ex, wt);
        std::vector<float> x(static_cast<size_t>(n_tokens) * hidden, 0.1f);
        void * gd = gpu_upload(h, p.gate.data(), p.gate.size());
        void * ud = gpu_upload(h, p.up.data(), p.up.size());
        void * dd = gpu_upload(h, p.downb.data(), p.downb.size());
        auto * smd = static_cast<int32_t *>(gpu_upload(h, sm.data(), sm.size() * 4));
        auto * exd = static_cast<int32_t *>(gpu_upload(h, ex.data(), ex.size() * 4));
        auto * wtd = static_cast<float *>(gpu_upload(h, wt.data(), wt.size() * 4));
        auto * xd = static_cast<float *>(gpu_upload(h, x.data(), x.size() * 4));
        auto * od = static_cast<float *>(gpu_alloc(h, static_cast<size_t>(n_tokens) * hidden * 4));
        GpuMoeGroupedArgs a{};
        a.gate_slots = gd; a.up_slots = ud; a.down_slots = dd;
        a.slot_map = smd; a.token_experts = exd; a.token_weights = wtd;
        a.w_type = wtype; a.n_tokens = n_tokens; a.top_k = top_k; a.n_slots = n_slots;
        a.n_experts = n_experts; a.hidden = hidden; a.ff = ff;
        a.slot_stride_gate_up = p.stride_gu; a.slot_stride_down = p.stride_d;
        a.x = xd; a.out = od;

        for (int i = 0; i < 5; ++i) CHECK(gpu_moe_grouped(h, a));
        CHECK(gpu_compute_sync(h));
        const int iters = 30;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) CHECK(gpu_moe_grouped(h, a));
        CHECK(gpu_compute_sync(h));
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double us = sec * 1e6 / iters;
        // Logical weight bytes read per call if every assignment re-reads its
        // slot's gate+up+down matrices (same basis as the legacy grouped bench).
        const double per_assign = 2.0 * p.stride_gu + p.stride_d;
        const double bytes = per_assign * n_tokens * top_k;
        std::printf("[BENCH] MOE %-5s nt=%d top%d slots=%d H=%d F=%d  %.2f us/call  %.1f GB/s "
                    "(assigned-slot basis, %zu B/assign)\n",
                    tname(wtype), n_tokens, top_k, n_slots, hidden, ff, us, bytes / (sec / iters) / 1e9,
                    static_cast<size_t>(per_assign));
        gpu_free(h, gd, p.gate.size()); gpu_free(h, ud, p.up.size()); gpu_free(h, dd, p.downb.size());
        gpu_free(h, smd, sm.size() * 4); gpu_free(h, exd, ex.size() * 4); gpu_free(h, wtd, wt.size() * 4);
        gpu_free(h, xd, x.size() * 4); gpu_free(h, od, static_cast<size_t>(n_tokens) * hidden * 4);
    }
    gpu_destroy(h);
    print_meminfo();
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) return run_bench();
    return run_tests();
}
