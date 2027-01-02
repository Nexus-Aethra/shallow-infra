// MTP batched-prefix seed: cached BF16 copies of the MTP block's quantized
// projection weights.  The seed pass reads these weights only for batched
// projections (eh_proj, hc_attn down/up, QSA wk/wv); using the tiled BF16
// prefill GEMM avoids the generic multi-token quant GEMM's repeated
// activation reads.  The single-token draft path keeps the original weights.
#include "mtp/qwen4_mtp_gpu_internal.hpp"

#include "core/qwen4_tuning.hpp"
#include "model/quant.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace si {

namespace {

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u |
                                     (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

bool is_quant_weight(const Tensor & w) {
    return w.type == GgufType::Q4_K || w.type == GgufType::Q5_K ||
           w.type == GgufType::Q6_K || w.type == GgufType::IQ4_NL;
}

}  // namespace

void MtpGpuState::release_seed_weights() {
    for (auto & c : seed_weight_copies) {
        if (c.dev && g) gpu_free(g, c.dev, c.bytes);
    }
    seed_weight_copies.clear();
    seed_weights_ready = false;
}

void * MtpGpuState::seed_weight_bf16(const Tensor & w) const {
    if (!seed_weights_ready || !is_quant_weight(w)) return nullptr;
    for (const auto & c : seed_weight_copies) {
        if (c.src == w.data) return c.dev;
    }
    return nullptr;
}

void MtpGpuState::ensure_seed_weights() {
    if (seed_weights_ready) return;
    seed_weights_ready = true;
    const Qwen4TuningConfig tcfg = qwen4_tuning_get();
    seed_cache_gen = qwen4_tuning_generation();
    seed_cache_f16 = tcfg.seed_bf16 != 0 && tcfg.seed_f16 != 0;
    const int seed_threads = tcfg.seed_threads;
    if (tcfg.seed_bf16 == 0) return;
    if (!g || !e.mtp.ok) return;
    std::vector<const Tensor *> candidates;
    auto add = [&](const Tensor * w) {
        if (!w || !is_quant_weight(*w)) return;
        for (const Tensor * q : candidates)
            if (q == w || q->data == w->data) return;
        candidates.push_back(w);
    };
    add(e.mtp.eh_proj);
    add(e.mtp.layer.hc_attn.down_inject);
    add(e.mtp.layer.hc_attn.head_down);
    add(e.mtp.layer.hc_attn.up);
    add(e.mtp.layer.qsa.wk);
    add(e.mtp.layer.qsa.wv);
    if (candidates.empty()) return;

    for (const Tensor * w : candidates) {
        const uint64_t nelem = w->nelem();
        if (nelem == 0 || nelem > (uint64_t(1) << 40)) {
            release_seed_weights();
            seed_weights_ready = true;
            return;
        }
    }
    try {
        for (const Tensor * w : candidates) {
            const int rows = static_cast<int>(w->rows());
            const int cols = static_cast<int>(w->ne0());
            if (rows <= 0 || cols <= 0 || !w->data) throw std::bad_alloc();
            const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
            const size_t bytes = elems * sizeof(uint16_t);
            std::vector<uint16_t> host(elems);
            const size_t src_row_bytes = w->row_bytes();
#pragma omp parallel for schedule(static) num_threads(seed_threads)
            for (int r = 0; r < rows; ++r) {
                std::vector<float> local(static_cast<size_t>(cols));
                dequantize_row(w->data + static_cast<size_t>(r) * src_row_bytes,
                               w->type, static_cast<size_t>(cols), local.data());
                uint16_t * dst = host.data() + static_cast<size_t>(r) * cols;
                if (seed_cache_f16) {
                    for (int c = 0; c < cols; ++c)
                        dst[c] = f32_to_f16_bits(local[static_cast<size_t>(c)]);
                } else {
                    for (int c = 0; c < cols; ++c)
                        dst[c] = f32_to_bf16_bits(local[static_cast<size_t>(c)]);
                }
            }
            void * dev = gpu_alloc_named(g, vram_pool::mtpScratch(), bytes);
            if (!dev) throw std::bad_alloc();
            if (!gpu_h2d_sync(g, dev, host.data(), bytes)) {
                gpu_free(g, dev, bytes);
                throw std::bad_alloc();
            }
            seed_weight_copies.push_back({w->data, dev, bytes});
        }
    } catch (const std::exception & ex) {
        release_seed_weights();
        seed_weights_ready = true;
        std::fprintf(stderr,
                     "[mtp-gpu] seed BF16 weight cache unavailable (%s); "
                     "falling back to quantized seed GEMM\n", ex.what());
    }
}

}  // namespace si
