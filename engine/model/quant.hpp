// Shallow Infra — minimal GGUF quant helpers (CPU reference path).
// Formulas follow the GGML block formats; no ggml/llama.cpp code is linked.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace si {

enum class GgufType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    BF16 = 30,
};

inline uint16_t rd_u16(const void * p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd_u32(const void * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t rd_u64(const void * p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; --e; }
            mant &= 0x3ff;
            bits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline size_t type_block_elems(GgufType t) {
    switch (t) {
        case GgufType::F32: return 1;
        case GgufType::F16: return 1;
        case GgufType::BF16: return 1;
        case GgufType::Q8_0: return 32;
        case GgufType::Q4_K: return 256;
        case GgufType::Q5_K: return 256;
        case GgufType::Q6_K: return 256;
        case GgufType::IQ4_NL: return 32;
    }
    throw std::runtime_error("unsupported gguf type");
}

inline size_t type_block_bytes(GgufType t) {
    switch (t) {
        case GgufType::F32: return 4;
        case GgufType::F16: return 2;
        case GgufType::BF16: return 2;
        case GgufType::Q8_0: return 34;
        case GgufType::Q4_K: return 144;
        case GgufType::Q5_K: return 176;
        case GgufType::Q6_K: return 210;
        case GgufType::IQ4_NL: return 18;
    }
    throw std::runtime_error("unsupported gguf type");
}

inline size_t type_row_bytes(GgufType t, size_t cols) {
    const size_t be = type_block_elems(t);
    if (cols % be != 0) throw std::runtime_error("row length not divisible by quant block");
    return (cols / be) * type_block_bytes(t);
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

static constexpr int8_t kIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Dequantize one row (or a fragment of one row) to float.
inline void dequantize_row(const void * src, GgufType type, size_t n, float * dst) {
    const uint8_t * p = (const uint8_t *) src;
    switch (type) {
        case GgufType::F32: {
            std::memcpy(dst, p, n * sizeof(float));
            return;
        }
        case GgufType::F16: {
            for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(rd_u16(p + 2 * i));
            return;
        }
        case GgufType::BF16: {
            for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(rd_u16(p + 2 * i));
            return;
        }
        case GgufType::Q8_0: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 34;
                const float d = fp16_to_f32(rd_u16(blk));
                const int8_t * qs = (const int8_t *)(blk + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(qs[i]);
            }
            return;
        }
        case GgufType::IQ4_NL: {
            const size_t nb = n / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 18;
                const float d = fp16_to_f32(rd_u16(blk));
                const uint8_t * qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = d * float(kIq4Nl[qs[j] & 0xf]);
                    dst[b * 32 + j + 16] = d * float(kIq4Nl[qs[j] >> 4]);
                }
            }
            return;
        }
        case GgufType::Q4_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 144;
                const float d   = fp16_to_f32(rd_u16(blk));
                const float mn  = fp16_to_f32(rd_u16(blk + 2));
                const uint8_t * scales = blk + 4;
                const uint8_t * qs = blk + 16;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = mn * m;
                    const uint8_t * q = qs + (j / 64) * 32;
                    for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * (q[l] & 0xf) - m1;
                    for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * (q[l] >> 4)   - m2;
                    is += 2;
                }
            }
            return;
        }
        case GgufType::Q5_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 176;
                const float d   = fp16_to_f32(rd_u16(blk));
                const float mn  = fp16_to_f32(rd_u16(blk + 2));
                const uint8_t * scales = blk + 4;
                const uint8_t * qh = blk + 16;
                const uint8_t * ql = blk + 16 + 32;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = mn * m;
                    const uint8_t * q = ql + (j / 64) * 32;
                    for (int l = 0; l < 32; ++l)
                        dst[b * 256 + j + l] = d1 * ((q[l] & 0xf) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l)
                        dst[b * 256 + j + 32 + l] = d2 * ((q[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }
        case GgufType::Q6_K: {
            const size_t nb = n / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 210;
                const float d = fp16_to_f32(rd_u16(blk + 208));
                const uint8_t * ql = blk;
                const uint8_t * qh = blk + 128;
                const int8_t  * sc = (const int8_t *)(blk + 192);
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = (int8_t)((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const size_t base = b * 256 + half * 128;
                        dst[base + l]      = d * sc[is + 0] * q1;
                        dst[base + l + 32] = d * sc[is + 2] * q2;
                        dst[base + l + 64] = d * sc[is + 4] * q3;
                        dst[base + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
    }
    throw std::runtime_error("dequant unsupported type");
}

// Dot product of one stored row with a float vector x[cols].
inline float row_dot(const void * src, GgufType type, size_t cols, const float * x) {
    const uint8_t * p = (const uint8_t *) src;
    float acc = 0.0f;
    switch (type) {
        case GgufType::F32: {
            const float * w = (const float *) p;
            for (size_t i = 0; i < cols; ++i) acc += w[i] * x[i];
            return acc;
        }
        case GgufType::F16: {
            for (size_t i = 0; i < cols; ++i) acc += fp16_to_f32(rd_u16(p + 2 * i)) * x[i];
            return acc;
        }
        case GgufType::BF16: {
            for (size_t i = 0; i < cols; ++i) acc += bf16_to_f32(rd_u16(p + 2 * i)) * x[i];
            return acc;
        }
        case GgufType::Q8_0: {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 34;
                const float d = fp16_to_f32(rd_u16(blk));
                const int8_t * qs = (const int8_t *)(blk + 2);
                float s = 0.0f;
                const float * xb = x + b * 32;
                for (int i = 0; i < 32; ++i) s += float(qs[i]) * xb[i];
                acc += d * s;
            }
            return acc;
        }
        case GgufType::IQ4_NL: {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 18;
                const float d = fp16_to_f32(rd_u16(blk));
                const uint8_t * qs = blk + 2;
                const float * xb = x + b * 32;
                float s = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    s += float(kIq4Nl[qs[j] & 0xf]) * xb[j];
                    s += float(kIq4Nl[qs[j] >> 4]) * xb[j + 16];
                }
                acc += d * s;
            }
            return acc;
        }
        case GgufType::Q4_K: {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 144;
                const float d  = fp16_to_f32(rd_u16(blk));
                const float mn = fp16_to_f32(rd_u16(blk + 2));
                const uint8_t * scales = blk + 4;
                const uint8_t * qs = blk + 16;
                int is = 0;
                const float * xb = x + b * 256;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = mn * m;
                    const uint8_t * q = qs + (j / 64) * 32;
                    float sqx1 = 0.0f, sx1 = 0.0f, sqx2 = 0.0f, sx2 = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const float xv = xb[j + l];
                        sqx1 += float(q[l] & 0xf) * xv;
                        sx1  += xv;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const float xv = xb[j + 32 + l];
                        sqx2 += float(q[l] >> 4) * xv;
                        sx2  += xv;
                    }
                    acc += d1 * sqx1 - m1 * sx1 + d2 * sqx2 - m2 * sx2;
                    is += 2;
                }
            }
            return acc;
        }
        case GgufType::Q5_K: {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 176;
                const float d  = fp16_to_f32(rd_u16(blk));
                const float mn = fp16_to_f32(rd_u16(blk + 2));
                const uint8_t * scales = blk + 4;
                const uint8_t * qh = blk + 16;
                const uint8_t * ql = blk + 16 + 32;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                const float * xb = x + b * 256;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = mn * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = mn * m;
                    const uint8_t * q = ql + (j / 64) * 32;
                    float sqx1 = 0.0f, sx1 = 0.0f, sqx2 = 0.0f, sx2 = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const float xv = xb[j + l];
                        sqx1 += float((q[l] & 0xf) + ((qh[l] & u1) ? 16 : 0)) * xv;
                        sx1  += xv;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const float xv = xb[j + 32 + l];
                        sqx2 += float((q[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * xv;
                        sx2  += xv;
                    }
                    acc += d1 * sqx1 - m1 * sx1 + d2 * sqx2 - m2 * sx2;
                    is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return acc;
        }
        case GgufType::Q6_K: {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * blk = p + b * 210;
                const float d = fp16_to_f32(rd_u16(blk + 208));
                const uint8_t * ql = blk;
                const uint8_t * qh = blk + 128;
                const int8_t  * sc = (const int8_t *)(blk + 192);
                const float * xb = x + b * 256;
                float s = 0.0f;
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = (int8_t)((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t)((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const int base = half * 128 + l;
                        s += float(sc[is + 0] * q1) * xb[base + 0];
                        s += float(sc[is + 2] * q2) * xb[base + 32];
                        s += float(sc[is + 4] * q3) * xb[base + 64];
                        s += float(sc[is + 6] * q4) * xb[base + 96];
                    }
                    ql += 64; qh += 32; sc += 8;
                }
                acc += d * s;
            }
            return acc;
        }
    }
    throw std::runtime_error("row_dot unsupported type");
}

} // namespace si