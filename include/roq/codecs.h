// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include <cstdint>
#include <cmath>
#include <algorithm>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#define ROQ_HD __host__ __device__ __forceinline__
#else
#define ROQ_HD inline
#endif

namespace roq {

// ============================================================================
// Exact FP8 E4M3FN (OCP / gfx1201 native format: 1 sign, 4 exp bias=7, 3 mant)
// Used for per-32-element micro-scales (always positive [0.001953, 448.0])
// and native gfx1201 v_wmma_f32_16x16x16_fp8_fp8 weights/activations.
// ============================================================================
ROQ_HD uint8_t float_to_fp8_e4m3(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__GFX12__))
    // Native 1-cycle RDNA 4 FP32 -> FP8 E4M3FN conversion with saturation clamp (prevents 0x7F NaN)
    float clamped = fminf(fmaxf(x, -448.0f), 448.0f);
    uint32_t pk;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(pk) : "v"(clamped), "v"(0.0f));
    return static_cast<uint8_t>(pk & 0xFFu);
#else
    uint32_t bits;
#ifdef __HIP_DEVICE_COMPILE__
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, 4);
#endif
    uint8_t sign = (bits >> 24) & 0x80;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) return sign | 0x7E; // max finite E4M3FN = 448.0
    if (ax < 0.0009765625f) return sign;  // flush < 2^-10 to 0

    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFF) - 127;
    uint32_t mant23 = bits & 0x7FFFFFu;

    if (exp_unbiased < -6) {
        int scaled = static_cast<int>(ax * 512.0f + 0.5f);
        if (scaled <= 0) return sign;
        if (scaled >= 8) return sign | 0x08;
        return sign | static_cast<uint8_t>(scaled);
    }

    int e4 = exp_unbiased + 7;
    uint32_t m3 = (mant23 + (1u << 19)) >> 20;
    if (m3 >= 8) {
        m3 = 0;
        e4 += 1;
    }
    if (e4 >= 15) {
        if (e4 > 15 || m3 >= 7) return sign | 0x7E;
    }
    return sign | static_cast<uint8_t>((e4 << 3) | (m3 & 0x7));
#endif
}

ROQ_HD float fp8_e4m3_to_float(uint8_t v) {
    uint8_t sign = v & 0x80;
    uint8_t e = (v >> 3) & 0x0F;
    uint8_t m = v & 0x07;
    float res;
    if (e == 0) {
        res = static_cast<float>(m) * (1.0f / 512.0f);
    } else if (e == 15 && m == 7) {
        return 0.0f;
    } else {
        float mant = 1.0f + static_cast<float>(m) * 0.125f;
        res = std::ldexp(mant, static_cast<int>(e) - 7);
    }
    return sign ? -res : res;
}

// ============================================================================
// Exact Block Structures (128 weights per block = 4x Wave32)
// ============================================================================

// ROQ-FP8M: 132 bytes / 128 weights (8.25 bpw)
struct alignas(4) BlockFP8M {
    uint8_t q[128];            // 128 FP8 E4M3 weights
    uint8_t micro_scales[4];   // 4x FP8 E4M3 micro-scales (1 per 32 weights)
};
static_assert(sizeof(BlockFP8M) == 132, "BlockFP8M size");

// ROQ-L4-INT / ROQ-L4-NF4: 68 bytes / 128 weights (4.25 bpw)
// ROQ-L4-INT: signed 4-bit codes in [-7, +7] packed 8 per uint32
// ROQ-L4-NF4: unsigned 4-bit indices [0..15] into 16-level Lloyd-Max optimal Gaussian LUT
struct alignas(4) BlockL4Int {
    uint32_t q[16];            // 128 4-bit codes (8 per uint32)
    uint8_t  micro_scales[4];  // 4x FP8 E4M3 micro-scales (1 per 32 weights)
};
static_assert(sizeof(BlockL4Int) == 68, "BlockL4Int size");

// ROQ-NVFP4: 72 bytes / 128 weights (4.50 bpw) — lossless native ModelOpt NVFP4!
// 64B packed FP4 E2M1 (low nibble = even, high nibble = odd) + 8B FP8 E4M3 scales (1 per 16 weights)
// Plus per-row FP32 outer scale (amax / outer_scale_denominator) in row_scales header!
struct alignas(4) BlockNVFP4 {
    uint32_t q[16];            // 128 FP4 E2M1 codes (8 per uint32, low nibble first)
    uint8_t  micro_scales[8];  // 8x FP8 E4M3 micro-scales (1 per 16 weights)
};
static_assert(sizeof(BlockNVFP4) == 72, "BlockNVFP4 size");

// Exact OCP FP4 E2M1 codebook (4-bit: 1 sign, 2 exp, 1 mantissa)
static constexpr float kFP4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact 16-level Lloyd-Max optimal N(0,1) Gaussian quantizer centroids (Max 1960, SQNR = 20.22 dB scalar / ~24.2 dB per-32 microscaled!)
// Strictly symmetric, uses all 16 codes (no wasted -8 code!)
static constexpr float kRoqNF4Levels[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};
// Exact midpoints between consecutive kRoqNF4Levels for O(1) branchless binary search encoding!
static constexpr float kRoqNF4Bounds[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.0993f,
    -0.7996f, -0.52245f, -0.25825f, 0.0f,
     0.25825f, 0.52245f, 0.7996f, 1.0993f,
     1.4371f,  1.8435f,  2.4008f
};

// ROQ-L4-VQ: 68 bytes / 128 weights (4.25 bpw)
// 64 x 2D spherical Gaussian codebook indices (256 centroids -> 1KB LDS)
struct alignas(4) BlockL4VQ {
    uint8_t idx[64];           // 64 pairs of weights -> 2D codebook [0..255]
    uint8_t micro_scales[4];   // 4x FP8 E4M3 micro-scales (1 per 32 weights)
};
static_assert(sizeof(BlockL4VQ) == 68, "BlockL4VQ size");

// ROQ-L3: 52 bytes / 128 weights (3.25 bpw)
// 32 x 4D Sign-Magnitude VQ codes (12 bits each: 8-bit positive centroid + 4-bit signs)
// Packed as 16 x 3-byte pairs = 48 bytes (12 uint32s: every 3 uint32s hold 8 x 12-bit codes)
// Wait: even cleaner for GPU register unpacking with ZERO unaligned access:
//   - idx[32]:   32 bytes = 32 x uint8_t positive-orthant centroid index [0..255]
//   - signs[16]: 16 bytes = 32 x 4-bit sign masks (2 per byte, 8 per uint32!)
// Total = 32 + 16 + 4 = 52 bytes! ZERO cross-word bit splitting!!
struct alignas(4) BlockL3 {
    uint8_t  idx[32];          // 32 x 4D magnitude centroid index [0..255]
    uint32_t signs[4];         // 4 x uint32 = 128 sign bits (1 bit per weight!)
    uint8_t  micro_scales[4];  // 4x FP8 E4M3 micro-scales (1 per 32 weights)
};
static_assert(sizeof(BlockL3) == 52, "BlockL3 size");

// ROQ-L2: 36 bytes / 128 weights (2.25 bpw)
// 32 x 4D spherical Gaussian codebook indices (256 centroids -> 2KB LDS)
struct alignas(4) BlockL2 {
    uint8_t idx[32];           // 32 x 4D codebook indices (256 centroids)
    uint8_t micro_scales[4];   // 4x FP8 E4M3 micro-scales (1 per 32 weights)
};
static_assert(sizeof(BlockL2) == 36, "BlockL2 size");

// ROQ-L175: 28 bytes / 128 weights (1.75 bpw)
// 4 micro-groups x 6 bytes (each 6 bytes packs 8 x 6-bit indices [0..63] into 512B LDS 4D-VQ codebook!)
struct alignas(4) BlockL175 {
    uint8_t idx6[24];          // 4 micro-groups x 6B (8 x 6-bit codes per group)
    uint8_t micro_scales[4];   // 4x FP8 E4M3 micro-scales (1 per 32 weights)
};
static_assert(sizeof(BlockL175) == 28, "BlockL175 size");

// ROQ-E8S2: 32 bytes / 128 weights (EXACT 2.0000 bpw, 16-byte aligned!)
// 16 x 8D Sign-Magnitude VQ vectors: 256 positive-orthant 8D centroids (4KB LDS) x 256 sign combos = 65,536 points!
struct alignas(16) BlockE8S2 {
    uint8_t idx[16];           // 16 x 8D positive-orthant centroid index [0..255]
    uint8_t signs[16];         // 16 x 8 sign bits (bit d = 1 -> negate dim d)
};
static_assert(sizeof(BlockE8S2) == 32, "BlockE8S2 size");

// ROQ-RANS: Variable-rate (0.75-2.50 bpw) GPU-native 8-stream Wave32 M=256 byte-renorm rANS!
// Binary layout: [RansHeader (128B)] + [Half 0 (half_bytes[0])] + optional [Half 1 (half_bytes[1])]
// Each Half: [uint32_t rg_off[rows/4 + 1] (16B aligned)] + [rows/4 RansTileHeader(48B)+8 byte streams]
struct alignas(16) RansHeader {
    uint32_t rows;             // total rows R (multiple of 4)
    uint32_t cols;             // total cols C (multiple of 128)
    uint32_t num_halves;       // 1 for row-split W1 (or TP=1), 2 for col-split W2
    uint32_t num_syms;         // active alphabet size <= 16
    float    sym_val[16];      // exact 1D centroid value per symbol [0..num_syms-1]
    uint8_t  freq[16];         // 8-bit probabilities summing to 256 (0 iff unused)
    uint8_t  cdf[16];          // cumulative distribution [0..255]
    uint32_t half_bytes[2];    // 16B-aligned byte length of half 0 and half 1
    uint32_t pad[2];
};
static_assert(sizeof(RansHeader) == 128, "RansHeader size");

struct alignas(4) RansTileHeader {
    float    row_scales[4];    // per-row FP32 scale for rows [rg*4 + 0..3]
    uint16_t init_state[8];    // initial 16-bit rANS state in [256, 65535] for stream 0..7
    uint16_t stream_off[8];    // byte offset of stream[s] relative to end of RansTileHeader (48B)
};
static_assert(sizeof(RansTileHeader) == 48, "RansTileHeader size");

// ROQ-QT10/QT125/QT15/QT20: AMD RDNA 4 Native Tail-Biting 10-bit 2D-Gaussian Trellis (1.00 - 2.00 bpw, 1KB LDS!)
// Self-contained per 128-weight block -> 100% parallel random-access decode & O(1) TP=2 slicing!
struct alignas(16) BlockQT10  { uint32_t w[4]; }; // 16B / 128w = 1.000 bpw (64 steps x 2b, V=2)
struct alignas(4)  BlockQT125 { uint32_t w[5]; }; // 20B / 128w = 1.250 bpw (32 steps x 5b, V=4)
struct alignas(4)  BlockQT15  { uint32_t w[6]; }; // 24B / 128w = 1.500 bpw (64 steps x 3b, V=2)
struct alignas(16) BlockQT20  { uint32_t w[8]; }; // 32B / 128w = 2.000 bpw (64 steps x 4b, V=2)
static_assert(sizeof(BlockQT10)  == 16, "BlockQT10 size");
static_assert(sizeof(BlockQT125) == 20, "BlockQT125 size");
static_assert(sizeof(BlockQT15)  == 24, "BlockQT15 size");
static_assert(sizeof(BlockQT20)  == 32, "BlockQT20 size");

// ROQ-T158: AMD RDNA 4 Native Base-3 Packed Ternary {-1, 0, +1} (5 trits/byte, 28B/128w = 1.75 bpw, 4B aligned!)
// Zero row-scale header; each 128-element FWHT block carries its own optimal Hessian-weighted FP16 scale.
// Decodes via 1.2KB LDS base-3 LUT + single-cycle gfx1201 v_dot4_i32_i8 (zero FP multiplies in inner loop!).
struct alignas(4) BlockT158 {
    uint8_t  packed[26];       // bytes 0..24: 5 trits each (0..242); byte 25: final 3 trits (0..26), trit+1 in {0,1,2}
    uint16_t scale_fp16;       // optimal per-128-block FP16 scale alpha
};
static_assert(sizeof(BlockT158) == 28, "BlockT158 size");

ROQ_HD uint32_t qt_state_hash2d(uint32_t st, uint32_t pair_idx) {
    uint32_t h = (st ^ (0x9E3779B9u * (pair_idx + 1u))) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    return (h ^ (h >> 16)) & 0xFFu;
}

ROQ_HD uint32_t qt_extract_bits(const uint32_t* w, uint32_t bit_pos, uint32_t nbits) {
    uint32_t wi = bit_pos >> 5;
    uint32_t bo = bit_pos & 31u;
    uint32_t mask = (1u << nbits) - 1u;
    uint32_t val = w[wi] >> bo;
    if (bo + nbits > 32u) {
        val |= (w[wi + 1] << (32u - bo));
    }
    return val & mask;
}

// PLE N-gram 128-dim row blocks (exact 1 row = 128 dims = 1 head of PLE!)
struct alignas(2) BlockNG2 {
    uint8_t  idx[32];          // 32 x 4D codebook indices
    uint16_t scale_fp16;       // Per-row FP16 scale
};
static_assert(sizeof(BlockNG2) == 34, "BlockNG2 size");

struct alignas(4) BlockNG3 {
    uint8_t  idx[32];          // 32 x 4D positive-orthant centroid indices
    uint32_t signs[4];         // 128 sign bits
    uint16_t scale_fp16;       // Per-row FP16 scale
    uint16_t pad;              // 4-byte alignment padding
};
static_assert(sizeof(BlockNG3) == 52, "BlockNG3 size");

struct alignas(2) BlockNG4 {
    uint8_t  idx[64];          // 64 x 2D codebook indices
    uint16_t scale_fp16;       // Per-row FP16 scale
};
static_assert(sizeof(BlockNG4) == 66, "BlockNG4 size");

// Deterministic Rademacher sign bit for FWHT-128 / FWHT-256 given (seed, idx)
ROQ_HD float rademacher_sign(uint32_t seed, uint32_t idx) {
    uint32_t h = (seed ^ (idx * 0x9E3779B9u));
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Host-side exact normalized FWHT of power-of-two length N (128 or 256)
inline void fwht_host(float* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt_n;
}

} // namespace roq
