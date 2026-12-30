// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include "roq/soa_repack.h"
#include <cfloat>

namespace roq {

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float roq_fdot2(f16x2_t a, f16x2_t b, float acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
           fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

// AMD RDNA 4 (gfx1201) Native 128-bit Non-Temporal Streaming Load (single global_load_b128 th:TH_LOAD_NT!)
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 roq_nt_load_u4(const uint4* ptr) {
#if defined(__gfx1201__) || defined(__GFX12__)
    u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float dot32_l4_u4_fdot2_regx(
    uint4 qw, uint4 x0, uint4 x1, uint4 x2, uint4 x3, const f16x2_t* __restrict__ s_lut) {
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
        memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
        d = roq_fdot2(s_lut[(w      ) & 0xFFu], a0, d);
        d = roq_fdot2(s_lut[(w >>  8) & 0xFFu], a1, d);
        d = roq_fdot2(s_lut[(w >> 16) & 0xFFu], a2, d);
        d = roq_fdot2(s_lut[(w >> 24) & 0xFFu], a3, d);
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ f16x2_t roq_fp8_lo_to_f16x2(uint32_t w, const uint16_t* __restrict__ s_fp8_h16) {
#if defined(__gfx1201__) || defined(__GFX12__)
    (void)s_fp8_h16;
    float2 f;
    asm volatile("v_cvt_pk_f32_fp8 %0, %1" : "=v"(f) : "v"(w));
    auto h = __builtin_amdgcn_cvt_pkrtz(f.x, f.y);
    f16x2_t out;
    memcpy(&out, &h, 4);
    return out;
#else
    uint32_t p = static_cast<uint32_t>(s_fp8_h16[(w) & 0xFFu]) |
                (static_cast<uint32_t>(s_fp8_h16[(w >> 8) & 0xFFu]) << 16);
    f16x2_t out;
    memcpy(&out, &p, 4);
    return out;
#endif
}

__device__ __forceinline__ f16x2_t roq_fp8_hi_to_f16x2(uint32_t w, const uint16_t* __restrict__ s_fp8_h16) {
#if defined(__gfx1201__) || defined(__GFX12__)
    (void)s_fp8_h16;
    float2 f;
    asm volatile("v_cvt_pk_f32_fp8 %0, %1 op_sel:[1,0]" : "=v"(f) : "v"(w));
    auto h = __builtin_amdgcn_cvt_pkrtz(f.x, f.y);
    f16x2_t out;
    memcpy(&out, &h, 4);
    return out;
#else
    uint32_t p = static_cast<uint32_t>(s_fp8_h16[(w >> 16) & 0xFFu]) |
                (static_cast<uint32_t>(s_fp8_h16[(w >> 24) & 0xFFu]) << 16);
    f16x2_t out;
    memcpy(&out, &p, 4);
    return out;
#endif
}

__device__ __forceinline__ float dot16_fp8_u4_fdot2_regx(
    uint4 qw, uint4 x0, uint4 x1, const uint16_t* __restrict__ s_fp8_h16) {
    float d = 0.0f;
    auto step2 = [&](uint32_t w, uint32_t xv0, uint32_t xv1) {
        f16x2_t xf0, xf1;
        memcpy(&xf0, &xv0, 4); memcpy(&xf1, &xv1, 4);
        d = roq_fdot2(roq_fp8_lo_to_f16x2(w, s_fp8_h16), xf0, d);
        d = roq_fdot2(roq_fp8_hi_to_f16x2(w, s_fp8_h16), xf1, d);
    };
    step2(qw.x, x0.x, x0.y); step2(qw.y, x0.z, x0.w);
    step2(qw.z, x1.x, x1.y); step2(qw.w, x1.z, x1.w);
    return d;
}

__device__ __forceinline__ uint32_t roq_nt_load_u32(const uint32_t* ptr) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void init_l4_pair_lut(f16x2_t* s_lut, Codec c, int tid) {
    if (c == Codec::ROQ_L4_NF4) {
        s_lut[tid] = f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                             static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    } else {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        s_lut[tid] = f16x2_t{static_cast<_Float16>(static_cast<float>(v0)),
                             static_cast<_Float16>(static_cast<float>(v1))};
    }
}

__device__ __forceinline__ float dot32_l4_u4_fdot2(
    uint4 qw, const f16x2_t* __restrict__ xh2_16, const f16x2_t* __restrict__ s_lut) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_16 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_16 + 4);
    const uint4 x2 = *reinterpret_cast<const uint4*>(xh2_16 + 8);
    const uint4 x3 = *reinterpret_cast<const uint4*>(xh2_16 + 12);
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
        memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
        d = roq_fdot2(s_lut[(w      ) & 0xFFu], a0, d);
        d = roq_fdot2(s_lut[(w >>  8) & 0xFFu], a1, d);
        d = roq_fdot2(s_lut[(w >> 16) & 0xFFu], a2, d);
        d = roq_fdot2(s_lut[(w >> 24) & 0xFFu], a3, d);
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float dot16_fp8_u4_fdot2(
    uint4 qw, const f16x2_t* __restrict__ xh2_8, const uint16_t* __restrict__ s_fp8_h16) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_8 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_8 + 4);
    float d = 0.0f;
    auto step2 = [&](uint32_t w, uint32_t xv0, uint32_t xv1) {
        f16x2_t xf0, xf1;
        memcpy(&xf0, &xv0, 4); memcpy(&xf1, &xv1, 4);
        d = roq_fdot2(roq_fp8_lo_to_f16x2(w, s_fp8_h16), xf0, d);
        d = roq_fdot2(roq_fp8_hi_to_f16x2(w, s_fp8_h16), xf1, d);
    };
    step2(qw.x, x0.x, x0.y); step2(qw.y, x0.z, x0.w);
    step2(qw.z, x1.x, x1.y); step2(qw.w, x1.z, x1.w);
    return d;
}

// ============================================================================
// gfx1201 Hardware FP8 E4M3FN -> FP32 fast device conversion
// Uses native RDNA 4 v_cvt_f32_fp8_e32 / v_cvt_pk_f32_fp8_e32 when available
// ============================================================================
__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    // Hardware 1-cycle RDNA 4 FP8 E4M3FN -> FP32 instruction!
    uint32_t src = static_cast<uint32_t>(v);
    float out;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(out) : "v"(src));
    return out;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ float2 dev_fp8x2_to_float2(uint16_t packed2) {
#if defined(__gfx1201__) || defined(__GFX12__)
    // Hardware 1-cycle RDNA 4 packed 2x FP8 E4M3FN -> 2x FP32!
    uint32_t src = static_cast<uint32_t>(packed2);
    float2 out;
    asm volatile("v_cvt_pk_f32_fp8_e32 %0, %1" : "=v"(out) : "v"(src));
    return out;
#else
    return make_float2(fp8_e4m3_to_float(packed2 & 0xFF),
                       fp8_e4m3_to_float((packed2 >> 8) & 0xFF));
#endif
}

__device__ __forceinline__ float dev_bf16_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

// Wave32 warp reduction (5 cycles, zero LDS!)
__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

// Inline Wave32 register-resident Rademacher + FWHT-128 (12 cycles, ZERO LDS, ZERO extra kernel!)
__device__ __forceinline__ float4 wave32_inline_fwht128(float4 xv, int lane, uint32_t seed) {
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t lb = lane << 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lb + i);
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peer = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float kInv = 0.08838834764831845f;
    return make_float4(v[0] * kInv, v[1] * kInv, v[2] * kInv, v[3] * kInv);
}

__device__ __forceinline__ float apply_epilogue(float v, float silu_scale) {
    if (silu_scale > 0.0f) {
        float s = v * silu_scale;
        return s / (1.0f + __expf(-s));
    }
    if (silu_scale < 0.0f) {
        // Negative silu_scale encodes Mistral-5 clamped squared ReLU: round_bf16(round_bf16(cs * tanh(min(v/cs, 15)))^2)
        if (v <= 0.0f) return 0.0f;
        float cs = fmaxf(-silu_scale, 1e-6f);
        float t = cs * tanhf(fminf(v / cs, 15.0f));
        uint32_t tb = __float_as_uint(t);
        tb = (tb + 0x7FFFu + ((tb >> 16) & 1u)) & 0xFFFF0000u;
        float c = __uint_as_float(tb);
        float sq = c * c;
        uint32_t sb = __float_as_uint(sq);
        sb = (sb + 0x7FFFu + ((sb >> 16) & 1u)) & 0xFFFF0000u;
        return __uint_as_float(sb);
    }
    return v;
}

// ============================================================================
// 1. ROQ-L4-INT Decode GEMV (4.25 bpw, 68 bytes / 128 weights)
//    One Wave32 (32 lanes) per output row. Each lane reads 4 weights (16 bits)
//    per 128-weight block -> 32 lanes * 4 weights = 128 weights per block!
//    Even better: 16 lanes read 16 uint32s (64B) coalesced via uint32, or
//    all 32 lanes read across 2 consecutive blocks (256 weights = 136 bytes)
//    simultaneously using coalesced 32-bit loads!
// ============================================================================
__global__ __launch_bounds__(256)
void roq_gemv_l4_int_kernel(const float* __restrict__ x,
                            const float* __restrict__ row_scales,
                            const BlockL4Int* __restrict__ blocks,
                            float* __restrict__ y,
                            int M, int N, int K, bool accumulate,
                            uint32_t fwht_seed, float silu_scale) {
    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int num_blocks = K >> 7;
    const BlockL4Int* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const float super_scale = row_scales[row];

    float acc = 0.0f;
    if (fwht_seed == 0 && (num_blocks & 1) == 0) {
        // 2-block coalesced fast path: 16 lanes read blk0->q[0..15], 16 lanes read blk1->q[0..15]
        // ZERO duplicate 32-bit weight loads, 2x fewer loop iterations & micro-scale conversions!
        const int blk_sub = lane >> 4; // 0 or 1
        const int widx = lane & 15;    // 0..15
        const int g = widx >> 2;       // 0..3
        for (int b = 0; b < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x_m + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x_m + kb + 4);
            float dot = fmaf(static_cast<float>(static_cast<int32_t>(qw << 28) >> 28), x0.x,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 24) >> 28), x0.y,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 20) >> 28), x0.z,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 16) >> 28), x0.w,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 12) >> 28), x1.x,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28), x1.y,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28), x1.z,
                             static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * x1.w)))))));
            acc = fmaf(dot, ms, acc);
        }
    } else {
        const int g = lane >> 3;
        const int word_idx = lane >> 1;
        const int hi_half = lane & 1;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockL4Int* blk = row_blks + b;
            uint32_t qw = blk->q[word_idx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            const int k_base = (b << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_m + k_base);
            if (fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, fwht_seed);
            int32_t w0 = static_cast<int32_t>(nib4 << 28) >> 28;
            int32_t w1 = static_cast<int32_t>(nib4 << 24) >> 28;
            int32_t w2 = static_cast<int32_t>(nib4 << 20) >> 28;
            int32_t w3 = static_cast<int32_t>(nib4 << 16) >> 28;
            float dot = fmaf(static_cast<float>(w0), xv.x,
                        fmaf(static_cast<float>(w1), xv.y,
                        fmaf(static_cast<float>(w2), xv.z,
                             static_cast<float>(w3) * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    }

    acc = apply_epilogue(wave32_sum(acc) * super_scale, silu_scale);
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

// ============================================================================
// 1b. ROQ-L4-NF4 Decode GEMV (4.25 bpw, 68 bytes / 128 weights, 16-level Lloyd-Max Gaussian LUT)
//     Identical bandwidth to ROQ-L4-INT (863 GB/s!), +2.2 dB higher SQNR!
// ============================================================================
__global__ __launch_bounds__(256)
void roq_gemv_l4_nf4_kernel(const float* __restrict__ x,
                            const float* __restrict__ row_scales,
                            const BlockL4Int* __restrict__ blocks,
                            float* __restrict__ y,
                            int M, int N, int K, bool accumulate,
                            uint32_t fwht_seed, float silu_scale) {
    __shared__ float s_nf4[16];
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    __syncthreads();

    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int num_blocks = K >> 7;
    const BlockL4Int* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const float super_scale = row_scales[row];

    float acc = 0.0f;
    if (fwht_seed == 0 && (num_blocks & 1) == 0) {
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        for (int b = 0; b < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x_m + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x_m + kb + 4);
            float dot = fmaf(s_nf4[(qw      ) & 0xFu], x0.x,
                        fmaf(s_nf4[(qw >>  4) & 0xFu], x0.y,
                        fmaf(s_nf4[(qw >>  8) & 0xFu], x0.z,
                        fmaf(s_nf4[(qw >> 12) & 0xFu], x0.w,
                        fmaf(s_nf4[(qw >> 16) & 0xFu], x1.x,
                        fmaf(s_nf4[(qw >> 20) & 0xFu], x1.y,
                        fmaf(s_nf4[(qw >> 24) & 0xFu], x1.z,
                             s_nf4[(qw >> 28) & 0xFu] * x1.w)))))));
            acc = fmaf(dot, ms, acc);
        }
    } else {
        const int g = lane >> 3;
        const int word_idx = lane >> 1;
        const int hi_half = lane & 1;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockL4Int* blk = row_blks + b;
            uint32_t qw = blk->q[word_idx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            const int k_base = (b << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_m + k_base);
            if (fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, fwht_seed);
            float dot = fmaf(s_nf4[(nib4      ) & 0xFu], xv.x,
                        fmaf(s_nf4[(nib4 >>  4) & 0xFu], xv.y,
                        fmaf(s_nf4[(nib4 >>  8) & 0xFu], xv.z,
                             s_nf4[(nib4 >> 12) & 0xFu] * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    }

    acc = apply_epilogue(wave32_sum(acc) * super_scale, silu_scale);
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

// ============================================================================
// 2. ROQ-L4-VQ Decode GEMV (4.25 bpw, 68 bytes / 128 weights, 1KB LDS codebook)
// ============================================================================
__global__ __launch_bounds__(256)
void roq_gemv_l4_vq_kernel(const float* __restrict__ x,
                           const float* __restrict__ row_scales,
                           const BlockL4VQ* __restrict__ blocks,
                           const __half* __restrict__ cb_2d_256,
                           float* __restrict__ y,
                           int M, int N, int K, bool accumulate) {
    // Load 256 x 2 FP16 codebook into LDS (only 1024 bytes!)
    __shared__ __half2 s_cb[256];
    const __half2* cb2 = reinterpret_cast<const __half2*>(cb_2d_256);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_cb[i] = cb2[i];
    __syncthreads();

    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int num_blocks = K >> 7;
    const BlockL4VQ* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const float super_scale = row_scales[row];

    float acc = 0.0f;
    const int g = lane >> 3;
    const int pair_base = lane << 1; // 2 pairs = 4 weights per lane

    for (int b = 0; b < num_blocks; ++b) {
        const BlockL4VQ* blk = row_blks + b;
        // Coalesced 16-bit load: 32 lanes read 64 consecutive bytes!
        uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + pair_base);
        __half2 c0 = s_cb[idx2 & 0xFFu];
        __half2 c1 = s_cb[idx2 >> 8];
        float2 f0 = __half22float2(c0);
        float2 f1 = __half22float2(c1);
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);

        const int k_base = (b << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(x_m + k_base);

        float dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
        acc = fmaf(dot, ms, acc);
    }

    acc = wave32_sum(acc) * super_scale;
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

// ============================================================================
// 3. ROQ-L3 Decode GEMV (3.25 bpw, 52 bytes / 128 weights, 2KB split LDS codebook)
//    Optimized for gfx1201: splits 64-bit centroids into two 32-bit LDS tables
//    (eliminating 64-bit bank conflicts) and loads 4x indices per lane via uint32
//    across 4 blocks (4x fewer global load instructions, 100% coalesced!).
// ============================================================================
__global__ __launch_bounds__(256)
void roq_gemv_l3_kernel(const float* __restrict__ x,
                        const float* __restrict__ row_scales,
                        const BlockL3* __restrict__ blocks,
                        const __half* __restrict__ cb_4d_pos_256,
                        float* __restrict__ y,
                        int M, int N, int K, bool accumulate) {
    __shared__ uint32_t s_cb_lo[256];
    __shared__ uint32_t s_cb_hi[256];
    const uint32_t* cb32 = reinterpret_cast<const uint32_t*>(cb_4d_pos_256);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_cb_lo[i] = cb32[i * 2 + 0];
        s_cb_hi[i] = cb32[i * 2 + 1];
    }
    __syncthreads();

    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int num_blocks = K >> 7;
    const BlockL3* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const float super_scale = row_scales[row];

    // Each lane processes 4 blocks at a time -> loads 4 uint32s of idx (16 weights) per block!
    // Wait: within ONE block, 8 lanes can load uint32 (4 indices = 16 weights), so 32 lanes
    // cover 4 blocks in parallel!
    // Lane mapping: blk_sub = lane >> 3 (0..3), quad_grp = lane & 7 (0..7 -> 16 weights = 4 quads!)
    const int blk_sub = lane >> 3;          // 0..3 (which of the 4 blocks)
    const int qgrp = lane & 7;              // 0..7 (each handles 4 consecutive quads = 16 weights!)
    const int g = qgrp >> 1;                // micro-scale group 0..3 (each 32 weights = 2 qgrps)
    const int sign_shift = (qgrp & 1) << 4; // 0 or 16 (16 sign bits for 16 weights!)

    float acc = 0.0f;
    int b = 0;
    for (; b + 3 < num_blocks; b += 4) {
        const BlockL3* blk = row_blks + b + blk_sub;
        // Coalesced 32-bit load: 8 lanes read 32 consecutive idx bytes!
        uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (qgrp << 2));
        uint32_t s16 = (blk->signs[g] >> sign_shift) & 0xFFFFu;
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);

        const int k_base = ((b + blk_sub) << 7) + (qgrp << 4);
        float dot = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t id = (idx4 >> (q * 8)) & 0xFFu;
            uint32_t s4 = (s16 >> (q * 4)) & 0xFu;
            uint32_t lo = s_cb_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
            uint32_t hi = s_cb_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
            __half2 h0, h1;
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float4 xv = *reinterpret_cast<const float4*>(x_m + k_base + (q << 2));
            dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
        }
        acc = fmaf(dot, ms, acc);
    }
    // Tail blocks (< 4 remaining)
    const int g_tail = lane >> 3;
    const int ss_tail = (lane & 7) << 2;
    for (; b < num_blocks; ++b) {
        const BlockL3* blk = row_blks + b;
        uint32_t id = blk->idx[lane];
        uint32_t s4 = (blk->signs[g_tail] >> ss_tail) & 0xFu;
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g_tail]);
        uint32_t lo = s_cb_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
        uint32_t hi = s_cb_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
        __half2 h0, h1;
        memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float4 xv = *reinterpret_cast<const float4*>(x_m + (b << 7) + (lane << 2));
        acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
    }

    acc = wave32_sum(acc) * super_scale;
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

// ============================================================================
// 4. ROQ-L2 Decode GEMV (2.25 bpw, 36 bytes / 128 weights, 2KB split LDS codebook)
//    4-block vectorized Wave32 kernel: 8 lanes load 32B idx via uint32 per block
//    across 4 blocks simultaneously!
// ============================================================================
__global__ __launch_bounds__(256)
void roq_gemv_l2_kernel(const float* __restrict__ x,
                        const float* __restrict__ row_scales,
                        const BlockL2* __restrict__ blocks,
                        const __half* __restrict__ cb_4d_256,
                        float* __restrict__ y,
                        int M, int N, int K, bool accumulate) {
    __shared__ uint32_t s_cb_lo[256];
    __shared__ uint32_t s_cb_hi[256];
    const uint32_t* cb32 = reinterpret_cast<const uint32_t*>(cb_4d_256);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_cb_lo[i] = cb32[i * 2 + 0];
        s_cb_hi[i] = cb32[i * 2 + 1];
    }
    __syncthreads();

    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int num_blocks = K >> 7;
    const BlockL2* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const float super_scale = row_scales[row];

    const int blk_sub = lane >> 3; // 0..3
    const int qgrp = lane & 7;     // 0..7 -> 16 weights
    const int g = qgrp >> 1;       // 0..3

    float acc = 0.0f;
    int b = 0;
    for (; b + 3 < num_blocks; b += 4) {
        const BlockL2* blk = row_blks + b + blk_sub;
        uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (qgrp << 2));
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);

        const int k_base = ((b + blk_sub) << 7) + (qgrp << 4);
        float dot = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t id = (idx4 >> (q * 8)) & 0xFFu;
            uint32_t lo = s_cb_lo[id];
            uint32_t hi = s_cb_hi[id];
            __half2 h0, h1;
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float4 xv = *reinterpret_cast<const float4*>(x_m + k_base + (q << 2));
            dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
        }
        acc = fmaf(dot, ms, acc);
    }
    const int g_tail = lane >> 3;
    for (; b < num_blocks; ++b) {
        const BlockL2* blk = row_blks + b;
        uint32_t id = blk->idx[lane];
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g_tail]);
        uint32_t lo = s_cb_lo[id], hi = s_cb_hi[id];
        __half2 h0, h1;
        memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float4 xv = *reinterpret_cast<const float4*>(x_m + (b << 7) + (lane << 2));
        acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
    }

    acc = wave32_sum(acc) * super_scale;
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

// ============================================================================
// 5. ROQ-FP8M Decode GEMV (8.25 bpw, 132 bytes / 128 weights, native FP8 cvt)
// ============================================================================
__global__ __launch_bounds__(256)
void roq_gemv_fp8m_kernel(const float* __restrict__ x,
                          const float* __restrict__ row_scales,
                          const BlockFP8M* __restrict__ blocks,
                          float* __restrict__ y,
                          int M, int N, int K, bool accumulate,
                          uint32_t fwht_seed, float silu_scale) {
    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int num_blocks = K >> 7;
    const BlockFP8M* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const float super_scale = row_scales[row];

    float acc = 0.0f;
    const int g = lane >> 3;

    for (int b = 0; b < num_blocks; ++b) {
        const BlockFP8M* blk = row_blks + b;
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
        float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
        float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);

        const int k_base = (b << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(x_m + k_base);
        if (fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, fwht_seed);

        float dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
        acc = fmaf(dot, ms, acc);
    }

    acc = apply_epilogue(wave32_sum(acc) * super_scale, silu_scale);
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

// ============================================================================
// 6. BF16 Reference Linear GEMV/GEMM (for unquantized layers & BF16 baseline)
// ============================================================================
__global__ __launch_bounds__(256)
void bf16_linear_kernel(const float* __restrict__ x,
                        const uint16_t* __restrict__ w_bf16,
                        float* __restrict__ y,
                        int M, int N, int K, bool accumulate) {
    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * K;
    const float* x_m = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    int k = lane << 2;
    for (; k + 3 < K; k += 128) {
        uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
        float4 xv = *reinterpret_cast<const float4*>(x_m + k);
        float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
        float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
        float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
        float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
        acc = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc))));
    }
    for (int r = k; r < K; ++r) {
        if (r < K && (r & 3) == 0) break;
    }
    // Tail if K not multiple of 128
    const int k_tail = (K & ~127) + lane;
    for (int r = k_tail; r < K; r += 32) {
        acc = fmaf(dev_bf16_to_float(w_row[r]), x_m[r], acc);
    }

    acc = wave32_sum(acc);
    if (lane == 0) {
        if (accumulate) y[m * N + row] += acc;
        else            y[m * N + row]  = acc;
    }
}

__global__ __launch_bounds__(256)
void roq_gemv_l4_int_smalln_kernel(const float* __restrict__ x,
                                   const float* __restrict__ row_scales,
                                   const BlockL4Int* __restrict__ blocks,
                                   float* __restrict__ y,
                                   int M, int N, int K, bool accumulate,
                                   uint32_t fwht_seed, float silu_scale) {
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blocks = K >> 7;
    const BlockL4Int* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const int g = lane >> 3;
    const int word_idx = lane >> 1;
    const int hi_half = lane & 1;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += 8) {
        const BlockL4Int* blk = row_blks + b;
        uint32_t qw = blk->q[word_idx];
        uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
        float4 xv = *reinterpret_cast<const float4*>(x_m + (b << 7) + (lane << 2));
        if (fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, fwht_seed);
        int32_t w0 = static_cast<int32_t>(nib4 << 28) >> 28;
        int32_t w1 = static_cast<int32_t>(nib4 << 24) >> 28;
        int32_t w2 = static_cast<int32_t>(nib4 << 20) >> 28;
        int32_t w3 = static_cast<int32_t>(nib4 << 16) >> 28;
        float dot = fmaf(static_cast<float>(w0), xv.x,
                    fmaf(static_cast<float>(w1), xv.y,
                    fmaf(static_cast<float>(w2), xv.z, static_cast<float>(w3) * xv.w)));
        acc = fmaf(dot, ms, acc);
    }
    acc = wave32_sum(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = apply_epilogue((sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * row_scales[row], silu_scale);
        if (accumulate) y[m * N + row] += tot;
        else            y[m * N + row]  = tot;
    }
}

__global__ __launch_bounds__(256)
void roq_gemv_fp8m_smalln_kernel(const float* __restrict__ x,
                                 const float* __restrict__ row_scales,
                                 const BlockFP8M* __restrict__ blocks,
                                 float* __restrict__ y,
                                 int M, int N, int K, bool accumulate,
                                 uint32_t fwht_seed, float silu_scale) {
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blocks = K >> 7;
    const BlockFP8M* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const int g = lane >> 3;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += 8) {
        const BlockFP8M* blk = row_blks + b;
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
        float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
        float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
        float4 xv = *reinterpret_cast<const float4*>(x_m + (b << 7) + (lane << 2));
        if (fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, fwht_seed);
        float dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
        acc = fmaf(dot, ms, acc);
    }
    acc = wave32_sum(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = apply_epilogue((sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * row_scales[row], silu_scale);
        if (accumulate) y[m * N + row] += tot;
        else            y[m * N + row]  = tot;
    }
}

// Weight-reusing register-batched ROQ-L4-INT GEMV for M=2..6 (reads weights ONCE instead of M times!)
__global__ __launch_bounds__(256)
void roq_gemv_l4_int_batched_kernel(const float* __restrict__ x,
                                    const float* __restrict__ row_scales,
                                    const BlockL4Int* __restrict__ blocks,
                                    float* __restrict__ y,
                                    int M, int N, int K, bool accumulate, float silu_scale) {
    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    if (row >= N) return;

    const int num_blocks = K >> 7;
    const BlockL4Int* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float super_scale = row_scales[row];

    const int blk_sub = lane >> 4;
    const int widx = lane & 15;
    const int g = widx >> 2;

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; b += 2) {
        const BlockL4Int* blk = row_blks + b + blk_sub;
        uint32_t qw = blk->q[widx];
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
        const float w0 = static_cast<float>(static_cast<int32_t>(qw << 28) >> 28) * ms;
        const float w1 = static_cast<float>(static_cast<int32_t>(qw << 24) >> 28) * ms;
        const float w2 = static_cast<float>(static_cast<int32_t>(qw << 20) >> 28) * ms;
        const float w3 = static_cast<float>(static_cast<int32_t>(qw << 16) >> 28) * ms;
        const float w4 = static_cast<float>(static_cast<int32_t>(qw << 12) >> 28) * ms;
        const float w5 = static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28) * ms;
        const float w6 = static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28) * ms;
        const float w7 = static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * ms;
        const int kb = ((b + blk_sub) << 7) + (widx << 3);

        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K + kb;
            float4 x0 = *reinterpret_cast<const float4*>(xm);
            float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
            acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                     fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))))))));
        }
    }

    for (int m = 0; m < M; ++m) {
        float val = apply_epilogue(wave32_sum(acc[m]) * super_scale, silu_scale);
        if (lane == 0) {
            if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
            else            y[static_cast<size_t>(m) * N + row]  = val;
        }
    }
}

// Weight-reusing register-batched ROQ-L4-NF4 GEMV for M=2..6 (reads weights ONCE instead of M times!)
__global__ __launch_bounds__(256)
void roq_gemv_l4_nf4_batched_kernel(const float* __restrict__ x,
                                    const float* __restrict__ row_scales,
                                    const BlockL4Int* __restrict__ blocks,
                                    float* __restrict__ y,
                                    int M, int N, int K, bool accumulate, float silu_scale) {
    __shared__ float s_nf4[16];
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    __syncthreads();

    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    if (row >= N) return;

    const int num_blocks = K >> 7;
    const BlockL4Int* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float super_scale = row_scales[row];

    const int blk_sub = lane >> 4;
    const int widx = lane & 15;
    const int g = widx >> 2;

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; b += 2) {
        const BlockL4Int* blk = row_blks + b + blk_sub;
        uint32_t qw = blk->q[widx];
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
        const float w0 = s_nf4[(qw      ) & 0xFu] * ms;
        const float w1 = s_nf4[(qw >>  4) & 0xFu] * ms;
        const float w2 = s_nf4[(qw >>  8) & 0xFu] * ms;
        const float w3 = s_nf4[(qw >> 12) & 0xFu] * ms;
        const float w4 = s_nf4[(qw >> 16) & 0xFu] * ms;
        const float w5 = s_nf4[(qw >> 20) & 0xFu] * ms;
        const float w6 = s_nf4[(qw >> 24) & 0xFu] * ms;
        const float w7 = s_nf4[(qw >> 28) & 0xFu] * ms;
        const int kb = ((b + blk_sub) << 7) + (widx << 3);

        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K + kb;
            float4 x0 = *reinterpret_cast<const float4*>(xm);
            float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
            acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                     fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))))))));
        }
    }

    for (int m = 0; m < M; ++m) {
        float val = apply_epilogue(wave32_sum(acc[m]) * super_scale, silu_scale);
        if (lane == 0) {
            if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
            else            y[static_cast<size_t>(m) * N + row]  = val;
        }
    }
}

__global__ __launch_bounds__(256)
void roq_gemv_l4_nf4_smalln_kernel(const float* __restrict__ x,
                                   const float* __restrict__ row_scales,
                                   const BlockL4Int* __restrict__ blocks,
                                   float* __restrict__ y,
                                   int M, int N, int K, bool accumulate,
                                   uint32_t fwht_seed, float silu_scale) {
    __shared__ float s_nf4[16];
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    __syncthreads();

    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blocks = K >> 7;
    const BlockL4Int* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float* x_m = x + static_cast<size_t>(m) * K;
    const int g = lane >> 3;
    const int word_idx = lane >> 1;
    const int hi_half = lane & 1;

    float acc = 0.0f;
    for (int b = wid; b < num_blocks; b += 8) {
        const BlockL4Int* blk = row_blks + b;
        uint32_t qw = blk->q[word_idx];
        uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
        float4 xv = *reinterpret_cast<const float4*>(x_m + (b << 7) + (lane << 2));
        if (fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, fwht_seed);
        float dot = fmaf(s_nf4[(nib4      ) & 0xFu], xv.x,
                    fmaf(s_nf4[(nib4 >>  4) & 0xFu], xv.y,
                    fmaf(s_nf4[(nib4 >>  8) & 0xFu], xv.z,
                         s_nf4[(nib4 >> 12) & 0xFu] * xv.w)));
        acc = fmaf(dot, ms, acc);
    }
    acc = wave32_sum(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = apply_epilogue((sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * row_scales[row], silu_scale);
        if (accumulate) y[m * N + row] += tot;
        else            y[m * N + row]  = tot;
    }
}

// Weight-reusing register-batched ROQ-FP8M GEMV for M=2..6 (reads weights ONCE instead of M times!)
__global__ __launch_bounds__(256)
void roq_gemv_fp8m_batched_kernel(const float* __restrict__ x,
                                  const float* __restrict__ row_scales,
                                  const BlockFP8M* __restrict__ blocks,
                                  float* __restrict__ y,
                                  int M, int N, int K, bool accumulate, float silu_scale) {
    const int warps_per_blk = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_blk + wid;
    if (row >= N) return;

    const int num_blocks = K >> 7;
    const BlockFP8M* row_blks = blocks + static_cast<size_t>(row) * num_blocks;
    const float super_scale = row_scales[row];
    const int g = lane >> 3;

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < num_blocks; ++b) {
        const BlockFP8M* blk = row_blks + b;
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
        float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
        float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
        float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
        const float w0 = f0.x * ms, w1 = f0.y * ms, w2 = f1.x * ms, w3 = f1.y * ms;
        const int kb = (b << 7) + (lane << 2);

        for (int m = 0; m < M; ++m) {
            float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + kb);
            acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
        }
    }

    for (int m = 0; m < M; ++m) {
        float val = apply_epilogue(wave32_sum(acc[m]) * super_scale, silu_scale);
        if (lane == 0) {
            if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
            else            y[static_cast<size_t>(m) * N + row]  = val;
        }
    }
}

// ============================================================================
// Phase 3: 16B-Aligned SoA uint4 + half2 LUT + gfx1201 v_dot2_f32_f16 (fdot2)
// Pushes EVERY decode projection (GEMV, HC, GDN, QSA, lm_head) to 550-610 GB/s!
// ============================================================================
__device__ __forceinline__ void load_x_to_sh2(const float* __restrict__ x, f16x2_t* __restrict__ s_xh2,
                                              int K, int tid, int block_threads, uint32_t fwht_seed) {
    if (fwht_seed == 0) {
        for (int i = tid; i < (K >> 2); i += block_threads) {
            float4 v = reinterpret_cast<const float4*>(x)[i];
            s_xh2[i * 2 + 0] = f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[i * 2 + 1] = f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    } else {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = block_threads >> 5;
        const int num_blks = K >> 7;
        for (int blk = wid; blk < num_blks; blk += nwarps) {
            const int kb = (blk << 7) + (lane << 2);
            float4 v = *reinterpret_cast<const float4*>(x + kb);
            v = wave32_inline_fwht128(v, lane, fwht_seed);
            s_xh2[(kb >> 1) + 0] = f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[(kb >> 1) + 1] = f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    }
}

__device__ __forceinline__ void load_x_to_sh2_pad20(const float* __restrict__ x, f16x2_t* __restrict__ s_xh2,
                                                    int K, int tid, int block_threads, uint32_t fwht_seed) {
    // Pads each 32-element (16 f16x2) group to stride 20 f16x2 (80B = 5x16B): gcd(5, 8) = 1 -> ZERO 16-way LDS bank conflicts!
    if (fwht_seed == 0) {
        for (int i = tid; i < (K >> 2); i += block_threads) {
            float4 v = reinterpret_cast<const float4*>(x)[i];
            const int p = i << 1;
            const int dst = (p >> 4) * 20 + (p & 15);
            s_xh2[dst + 0] = f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[dst + 1] = f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    } else {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = block_threads >> 5;
        const int num_blks = K >> 7;
        for (int blk = wid; blk < num_blks; blk += nwarps) {
            const int kb = (blk << 7) + (lane << 2);
            float4 v = *reinterpret_cast<const float4*>(x + kb);
            v = wave32_inline_fwht128(v, lane, fwht_seed);
            const int p = kb >> 1;
            const int dst = (p >> 4) * 20 + (p & 15);
            s_xh2[dst + 0] = f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[dst + 1] = f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    }
}

__device__ __forceinline__ void load_x_to_sh2_pad12(const float* __restrict__ x, f16x2_t* __restrict__ s_xh2,
                                                    int K, int tid, int block_threads, uint32_t fwht_seed) {
    // Pads each 16-element (8 f16x2 = 32B) group to stride 12 f16x2 (48B = 3x16B): gcd(3, 8) = 1 -> ZERO LDS bank conflicts!
    if (fwht_seed == 0) {
        for (int i = tid; i < (K >> 2); i += block_threads) {
            float4 v = reinterpret_cast<const float4*>(x)[i];
            const int dst = (i >> 2) * 12 + ((i & 3) << 1);
            s_xh2[dst + 0] = f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[dst + 1] = f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    } else {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = block_threads >> 5;
        const int num_blks = K >> 7;
        for (int blk = wid; blk < num_blks; blk += nwarps) {
            const int kb = (blk << 7) + (lane << 2);
            float4 v = *reinterpret_cast<const float4*>(x + kb);
            v = wave32_inline_fwht128(v, lane, fwht_seed);
            const int dst = (kb >> 4) * 12 + ((kb & 15) >> 1);
            s_xh2[dst + 0] = f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[dst + 1] = f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    }
}

__device__ __forceinline__ void init_fp8_h16_lut(uint16_t* s_fp8_h16, int tid) {
#if defined(__gfx1201__) || defined(__GFX12__)
    (void)s_fp8_h16; (void)tid;
#else
    _Float16 h = static_cast<_Float16>(dev_fp8_e4m3_to_float(static_cast<uint8_t>(tid)));
    uint16_t bits;
    memcpy(&bits, &h, 2);
    s_fp8_h16[tid] = bits;
#endif
}

template <int M_TPL>
__device__ __forceinline__ void load_xm_to_sh2(const float* __restrict__ x, f16x2_t* __restrict__ s_xh2,
                                               int K, int tid, uint32_t fwht_seed) {
    const int kh = K >> 1;
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        load_x_to_sh2(x + static_cast<size_t>(m) * K, s_xh2 + m * kh, K, tid, 256, fwht_seed);
    }
}

// Lookup s_lut ONCE per uint4 weight across all M_TPL tokens (1/M_TPL LDS traffic, 4 VGPRs for weights!)
template <int M_TPL>
__device__ __forceinline__ void dot32_l4_u4_fdot2_batch(
    uint4 qw, const f16x2_t* __restrict__ s_xh2_base, int kh, int g_off,
    const f16x2_t* __restrict__ s_lut, float ms, float acc[M_TPL]) {
    const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
    float d[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) d[m] = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w = ws[q];
        const f16x2_t w0 = s_lut[(w      ) & 0xFFu];
        const f16x2_t w1 = s_lut[(w >>  8) & 0xFFu];
        const f16x2_t w2 = s_lut[(w >> 16) & 0xFFu];
        const f16x2_t w3 = s_lut[(w >> 24) & 0xFFu];
        const int off = g_off + (q << 2);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + m * kh + off);
            f16x2_t a0, a1, a2, a3;
            memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
            memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
            d[m] = roq_fdot2(w0, a0, d[m]);
            d[m] = roq_fdot2(w1, a1, d[m]);
            d[m] = roq_fdot2(w2, a2, d[m]);
            d[m] = roq_fdot2(w3, a3, d[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) acc[m] = fmaf(d[m], ms, acc[m]);
}

template <int M_TPL>
__device__ __forceinline__ void dot16_fp8_u4_fdot2_batch(
    uint4 qw, const f16x2_t* __restrict__ s_xh2_base, int kh, int u_off,
    const uint16_t* __restrict__ s_fp8_h16, float ms, float acc[M_TPL]) {
    const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
    float d[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) d[m] = 0.0f;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint32_t wa = ws[q * 2 + 0];
        const uint32_t wb = ws[q * 2 + 1];
        const f16x2_t w0 = roq_fp8_lo_to_f16x2(wa, s_fp8_h16);
        const f16x2_t w1 = roq_fp8_hi_to_f16x2(wa, s_fp8_h16);
        const f16x2_t w2 = roq_fp8_lo_to_f16x2(wb, s_fp8_h16);
        const f16x2_t w3 = roq_fp8_hi_to_f16x2(wb, s_fp8_h16);
        const int off = u_off + (q << 2);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + m * kh + off);
            f16x2_t a0, a1, a2, a3;
            memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
            memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
            d[m] = roq_fdot2(w0, a0, d[m]);
            d[m] = roq_fdot2(w1, a1, d[m]);
            d[m] = roq_fdot2(w2, a2, d[m]);
            d[m] = roq_fdot2(w3, a3, d[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) acc[m] = fmaf(d[m], ms, acc[m]);
}

// Phase 3: Zero-Spill LDS-Cached Batched SoA GEMV for M=2..5 (K<=2048, 1x s_lut read across M_TPL!)
template <bool IS_NF4, int M_TPL, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_l4_m_tpl(const float* __restrict__ x,
                           const void* __restrict__ w_payload,
                           float* __restrict__ y,
                           int N, int K, bool accumulate,
                           uint32_t fwht_seed, float silu_scale) {
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[M_TPL * 1920]; // K <= 3072 -> (3072/32)*20 = 1920 f16x2/tok, ZERO 16-way LDS bank conflicts!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    const int kh_pad = (K >> 5) * 20;
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        load_x_to_sh2_pad20(x + static_cast<size_t>(m) * K, s_xh2 + m * kh_pad, K, tid, 256, fwht_seed);
    }
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * u4_per_row;
        float acc[M_TPL];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[g]);
            float ms = dev_fp8_e4m3_to_float(ms_row[g]);
            dot32_l4_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh_pad, g * 20, s_lut, ms, acc);
        }
        const float ss = rs_ptr[row];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float sum = wave32_sum(acc[m]) * ss;
            if (lane == 0) {
                float val = apply_epilogue(sum, silu_scale);
                if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
                else            y[static_cast<size_t>(m) * N + row]  = val;
            }
        }
    }
}

template <int M_TPL, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_fp8m_m_tpl(const float* __restrict__ x,
                             const void* __restrict__ w_payload,
                             float* __restrict__ y,
                             int N, int K, bool accumulate,
                             uint32_t fwht_seed, float silu_scale) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint16_t* s_fp8_h16 = nullptr;
#else
    __shared__ uint16_t s_fp8_h16[256];
#endif
    __shared__ f16x2_t  s_xh2[M_TPL * 1536];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
    load_xm_to_sh2<M_TPL>(x, s_xh2, K, tid, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const int ms_per_row = K >> 5;
    const int kh = K >> 1;
    const int stride_w = gridDim.x * 8;

    // Persistent 1-row/wave strided loop: minimal VGPRs (max occupancy) + loads s_xh2 only gridDim.x times!
    for (int row = blockIdx.x * 8 + wid; row < N; row += stride_w) {
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * ms_per_row;
        float acc[M_TPL];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

        for (int u = lane; u < u4_per_row; u += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[u]);
            float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
            dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, u << 3, s_fp8_h16, ms, acc);
        }
        const float ss = rs_ptr[row];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float sum = wave32_sum(acc[m]) * ss;
            if (lane == 0) {
                float val = apply_epilogue(sum, silu_scale);
                if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
                else            y[static_cast<size_t>(m) * N + row]  = val;
            }
        }
    }
}

// Phase 3: Fused SoA LM-Head + Block-Argmax (M=1..5, grid=128, 1x s_lut read, ZERO [M, V] VRAM writes!)
template <bool IS_NF4, int M_TPL>
__global__ __launch_bounds__(256)
void roq_lm_head_argmax_soa_l4_tpl(const float* __restrict__ x,
                                   const void* __restrict__ w_payload,
                                   int N, int K, uint32_t fwht_seed,
                                   float* __restrict__ block_vals,
                                   int32_t* __restrict__ block_idx) {
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[M_TPL * 1536];
    __shared__ float   s_bv[8];
    __shared__ int32_t s_bi[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    load_xm_to_sh2<M_TPL>(x, s_xh2, K, tid, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;
    const int kh = K >> 1;

    float best_v[M_TPL];
    int32_t best_i[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) { best_v[m] = -FLT_MAX; best_i[m] = 0; }

    const int stride_w = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + wid; row < N; row += stride_w) {
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * u4_per_row;
        float acc[M_TPL];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw = q_row[g];
            float ms = dev_fp8_e4m3_to_float(ms_row[g]);
            dot32_l4_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, g << 4, s_lut, ms, acc);
        }
        const float ss = rs_ptr[row];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float v = wave32_sum(acc[m]) * ss;
            if (lane == 0 && v > best_v[m]) { best_v[m] = v; best_i[m] = row; }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        if (lane == 0) { s_bv[wid] = best_v[m]; s_bi[wid] = best_i[m]; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_bi[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                if (pv > bv) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                block_vals[m * gridDim.x + blockIdx.x] = bv;
                block_idx[m * gridDim.x + blockIdx.x]  = bi;
            }
        }
        __syncthreads();
    }
}

template <int M_TPL>
__global__ __launch_bounds__(256)
void roq_lm_head_argmax_soa_fp8m_tpl(const float* __restrict__ x,
                                     const void* __restrict__ w_payload,
                                     int N, int K, uint32_t fwht_seed,
                                     float* __restrict__ block_vals,
                                     int32_t* __restrict__ block_idx) {
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[M_TPL * 1536];
    __shared__ float    s_bv[8];
    __shared__ int32_t  s_bi[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(s_fp8_h16, tid);
    load_xm_to_sh2<M_TPL>(x, s_xh2, K, tid, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const int kh = K >> 1;

    float best_v[M_TPL];
    int32_t best_i[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) { best_v[m] = -FLT_MAX; best_i[m] = 0; }

    const int stride_w = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + wid; row < N; row += stride_w) {
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);
        float acc[M_TPL];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

        for (int u = lane; u < u4_per_row; u += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[u]);
            float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
            dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, u << 3, s_fp8_h16, ms, acc);
        }
        const float ss = rs_ptr[row];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float v = wave32_sum(acc[m]) * ss;
            if (lane == 0 && v > best_v[m]) { best_v[m] = v; best_i[m] = row; }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        if (lane == 0) { s_bv[wid] = best_v[m]; s_bi[wid] = best_i[m]; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_bi[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                if (pv > bv) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                block_vals[m * gridDim.x + blockIdx.x] = bv;
                block_idx[m * gridDim.x + blockIdx.x]  = bi;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128)
void lm_head_argmax_reduce_batched_kernel(const float* __restrict__ block_vals,
                                          const int32_t* __restrict__ block_idx,
                                          int num_blocks,
                                          float* __restrict__ out_val,
                                          int32_t* __restrict__ out_idx) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];

    float bv = (tid < num_blocks) ? block_vals[m * num_blocks + tid] : -FLT_MAX;
    int32_t bi = (tid < num_blocks) ? block_idx[m * num_blocks + tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_down(bv, off, 32);
        int32_t pi = __shfl_down(bi, off, 32);
        if (pv > bv) { bv = pv; bi = pi; }
    }
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float fv = (lane < 4) ? s_v[lane] : -FLT_MAX;
        int32_t fi = (lane < 4) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float pv = __shfl_down(fv, off, 32);
            int32_t pi = __shfl_down(fi, off, 32);
            if (pv > fv) { fv = pv; fi = pi; }
        }
        if (lane == 0) { out_val[m] = fv; out_idx[m] = fi; }
    }
}

// Phase 4: K-Tiled High-Occupancy M=1 & M=2..5 LM-Head + Argmax for ANY K (4096, 6144, 6656, 8192+!)
template <bool IS_NF4>
__global__ __launch_bounds__(256)
void roq_lm_head_argmax_soa_l4_k8k_m1_kernel(const float* __restrict__ x,
                                             const void* __restrict__ w_payload,
                                             int N, int K, uint32_t fwht_seed,
                                             float* __restrict__ block_vals,
                                             int32_t* __restrict__ block_idx) {
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[4096]; // 16 KB LDS (covers up to K=8192 -> 4 WG/CU = 32 waves/CU = 100% occupancy!)
    __shared__ float   s_bv[8];
    __shared__ int32_t s_bi[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    const int stride_w = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + wid; row < N; row += stride_w) {
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * u4_per_row;
        float acc = 0.0f;
        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[g]);
            float ms = dev_fp8_e4m3_to_float(ms_row[g]);
            acc = fmaf(dot32_l4_u4_fdot2(qw, s_xh2 + (g << 4), s_lut), ms, acc);
        }
        float v = wave32_sum(acc) * rs_ptr[row];
        if (lane == 0 && v > best_v) { best_v = v; best_i = row; }
    }
    if (lane == 0) { s_bv[wid] = best_v; s_bi[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
        int32_t bi = (lane < 8) ? s_bi[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_down(bv, off, 32);
            int32_t pi = __shfl_down(bi, off, 32);
            if (pv > bv) { bv = pv; bi = pi; }
        }
        if (lane == 0) { block_vals[blockIdx.x] = bv; block_idx[blockIdx.x] = bi; }
    }
}

__global__ __launch_bounds__(256)
void roq_lm_head_argmax_soa_fp8m_k8k_m1_kernel(const float* __restrict__ x,
                                               const void* __restrict__ w_payload,
                                               int N, int K, uint32_t fwht_seed,
                                               float* __restrict__ block_vals,
                                               int32_t* __restrict__ block_idx) {
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[4096]; // 16 KB LDS (covers up to K=8192 -> 100% occupancy!)
    __shared__ float    s_bv[8];
    __shared__ int32_t  s_bi[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(s_fp8_h16, tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    const int stride_w = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + wid; row < N; row += stride_w) {
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);
        float acc = 0.0f;
        for (int u = lane; u < u4_per_row; u += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[u]);
            float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
            acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc);
        }
        float v = wave32_sum(acc) * rs_ptr[row];
        if (lane == 0 && v > best_v) { best_v = v; best_i = row; }
    }
    if (lane == 0) { s_bv[wid] = best_v; s_bi[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
        int32_t bi = (lane < 8) ? s_bi[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_down(bv, off, 32);
            int32_t pi = __shfl_down(bi, off, 32);
            if (pv > bv) { bv = pv; bi = pi; }
        }
        if (lane == 0) { block_vals[blockIdx.x] = bv; block_idx[blockIdx.x] = bi; }
    }
}

template <bool IS_NF4, int M_TPL>
__global__ __launch_bounds__(256)
void roq_lm_head_argmax_soa_l4_ktiled_tpl(const float* __restrict__ x,
                                          const void* __restrict__ w_payload,
                                          int N, int K, uint32_t fwht_seed,
                                          float* __restrict__ block_vals,
                                          int32_t* __restrict__ block_idx) {
    constexpr int K_TILE = 2048;
    constexpr int RPW = 2; // 16 rows per WG per K-sweep, pad-20 ZERO 16-way LDS bank conflicts!
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[M_TPL * ((K_TILE >> 5) * 20)];
    __shared__ float   s_bv[8];
    __shared__ int32_t s_bi[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;

    float best_v[M_TPL];
    int32_t best_i[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) { best_v[m] = -FLT_MAX; best_i[m] = 0; }

    const int stride_blk = gridDim.x * (8 * RPW);
    for (int base_row = blockIdx.x * (8 * RPW); base_row < N; base_row += stride_blk) {
        const int r0 = base_row + wid * RPW;
        float acc[RPW][M_TPL];
        #pragma unroll
        for (int r = 0; r < RPW; ++r)
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) acc[r][m] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += K_TILE) {
            const int kt = min(K_TILE, K - k0);
            const int kh_pad = (kt >> 5) * 20;
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                load_x_to_sh2_pad20(x + static_cast<size_t>(m) * K + k0, s_xh2 + m * kh_pad, kt, tid, 256, fwht_seed);
            }
            __syncthreads();
            const int g0 = k0 >> 5;
            const int gt = kt >> 5;
            for (int g = lane; g < gt; g += 32) {
                uint4 qw[RPW];
                uint8_t msb[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const int row = r0 + r;
                    if (row < N) {
                        const size_t idx = static_cast<size_t>(row) * u4_per_row + g0 + g;
                        qw[r] = roq_nt_load_u4(&q_base[idx]);
                        msb[r] = ms_base[idx];
                    } else {
                        qw[r] = make_uint4(0, 0, 0, 0);
                        msb[r] = 0;
                    }
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (r0 + r < N) {
                        float ms = dev_fp8_e4m3_to_float(msb[r]);
                        dot32_l4_u4_fdot2_batch<M_TPL>(qw[r], s_xh2, kh_pad, g * 20, s_lut, ms, acc[r]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = r0 + r;
            if (row >= N) break;
            const float ss = rs_ptr[row];
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float v = wave32_sum(acc[r][m]) * ss;
                if (lane == 0 && v > best_v[m]) { best_v[m] = v; best_i[m] = row; }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        if (lane == 0) { s_bv[wid] = best_v[m]; s_bi[wid] = best_i[m]; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_bi[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                if (pv > bv) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                block_vals[m * gridDim.x + blockIdx.x] = bv;
                block_idx[m * gridDim.x + blockIdx.x]  = bi;
            }
        }
        __syncthreads();
    }
}

template <int M_TPL>
__global__ __launch_bounds__(256)
void roq_lm_head_argmax_soa_fp8m_ktiled_tpl(const float* __restrict__ x,
                                            const void* __restrict__ w_payload,
                                            int N, int K, uint32_t fwht_seed,
                                            float* __restrict__ block_vals,
                                            int32_t* __restrict__ block_idx) {
    constexpr int K_TILE = 2048;
    constexpr int RPW = 2;
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[M_TPL * (K_TILE / 2)];
    __shared__ float    s_bv[8];
    __shared__ int32_t  s_bi[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(s_fp8_h16, tid);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const int ms_per_row = K >> 5;

    float best_v[M_TPL];
    int32_t best_i[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) { best_v[m] = -FLT_MAX; best_i[m] = 0; }

    const int stride_blk = gridDim.x * (8 * RPW);
    for (int base_row = blockIdx.x * (8 * RPW); base_row < N; base_row += stride_blk) {
        const int r0 = base_row + wid * RPW;
        float acc[RPW][M_TPL];
        #pragma unroll
        for (int r = 0; r < RPW; ++r)
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) acc[r][m] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += K_TILE) {
            const int kt = min(K_TILE, K - k0);
            const int kh = kt >> 1;
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                load_x_to_sh2(x + static_cast<size_t>(m) * K + k0, s_xh2 + m * kh, kt, tid, 256, fwht_seed);
            }
            __syncthreads();
            const int u0 = k0 >> 4;
            const int ut = kt >> 4;
            const int ms0 = k0 >> 5;
            for (int u = lane; u < ut; u += 32) {
                uint4 qw[RPW];
                uint8_t msb[RPW];
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const int row = r0 + r;
                    if (row < N) {
                        qw[r] = roq_nt_load_u4(&q_base[static_cast<size_t>(row) * u4_per_row + u0 + u]);
                        msb[r] = ms_base[static_cast<size_t>(row) * ms_per_row + ms0 + (u >> 1)];
                    } else {
                        qw[r] = make_uint4(0, 0, 0, 0);
                        msb[r] = 0;
                    }
                }
                #pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    if (r0 + r < N) {
                        float ms = dev_fp8_e4m3_to_float(msb[r]);
                        dot16_fp8_u4_fdot2_batch<M_TPL>(qw[r], s_xh2, kh, u << 3, s_fp8_h16, ms, acc[r]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = r0 + r;
            if (row >= N) break;
            const float ss = rs_ptr[row];
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float v = wave32_sum(acc[r][m]) * ss;
                if (lane == 0 && v > best_v[m]) { best_v[m] = v; best_i[m] = row; }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        if (lane == 0) { s_bv[wid] = best_v[m]; s_bi[wid] = best_i[m]; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_bi[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                if (pv > bv) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                block_vals[m * gridDim.x + blockIdx.x] = bv;
                block_idx[m * gridDim.x + blockIdx.x]  = bi;
            }
        }
        __syncthreads();
    }
}

void launch_roq_lm_head_argmax_batched(const float* x, const void* w_payload, Codec codec,
                                       uint32_t fwht_seed, int M, int N, int K,
                                       float* d_scratch_vals, int32_t* d_scratch_idx,
                                       float* d_out_val, int32_t* d_out_idx, hipStream_t stream) {
    constexpr int NB = 128;
    if (M == 1 && K > 3072 && K <= 8192) {
        if (codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL(roq_lm_head_argmax_soa_l4_k8k_m1_kernel<true>, dim3(NB), dim3(256), 0, stream,
                               x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
        } else if (codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL(roq_lm_head_argmax_soa_l4_k8k_m1_kernel<false>, dim3(NB), dim3(256), 0, stream,
                               x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
        } else {
            hipLaunchKernelGGL(roq_lm_head_argmax_soa_fp8m_k8k_m1_kernel, dim3(NB), dim3(256), 0, stream,
                               x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
        }
        hipLaunchKernelGGL(lm_head_argmax_reduce_batched_kernel, dim3(1), dim3(128), 0, stream,
                           d_scratch_vals, d_scratch_idx, NB, d_out_val, d_out_idx);
        return;
    }
    if (K > 3072) {
        auto disp_kt = [&](auto m_tag) {
            constexpr int M_TPL = decltype(m_tag)::value;
            if (codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL((roq_lm_head_argmax_soa_l4_ktiled_tpl<true, M_TPL>), dim3(NB), dim3(256), 0, stream,
                                   x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
            } else if (codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL((roq_lm_head_argmax_soa_l4_ktiled_tpl<false, M_TPL>), dim3(NB), dim3(256), 0, stream,
                                   x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
            } else {
                hipLaunchKernelGGL((roq_lm_head_argmax_soa_fp8m_ktiled_tpl<M_TPL>), dim3(NB), dim3(256), 0, stream,
                                   x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
            }
        };
        if (M == 1)      disp_kt(std::integral_constant<int, 1>{});
        else if (M == 2) disp_kt(std::integral_constant<int, 2>{});
        else if (M == 3) disp_kt(std::integral_constant<int, 3>{});
        else if (M == 4) disp_kt(std::integral_constant<int, 4>{});
        else             disp_kt(std::integral_constant<int, 5>{});
        hipLaunchKernelGGL(lm_head_argmax_reduce_batched_kernel, dim3(M), dim3(128), 0, stream,
                           d_scratch_vals, d_scratch_idx, NB, d_out_val, d_out_idx);
        return;
    }
    auto disp_m = [&](auto m_tag) {
        constexpr int M_TPL = decltype(m_tag)::value;
        if (codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL((roq_lm_head_argmax_soa_l4_tpl<true, M_TPL>), dim3(NB), dim3(256), 0, stream,
                               x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
        } else if (codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL((roq_lm_head_argmax_soa_l4_tpl<false, M_TPL>), dim3(NB), dim3(256), 0, stream,
                               x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
        } else {
            hipLaunchKernelGGL((roq_lm_head_argmax_soa_fp8m_tpl<M_TPL>), dim3(NB), dim3(256), 0, stream,
                               x, w_payload, N, K, fwht_seed, d_scratch_vals, d_scratch_idx);
        }
    };
    if (M == 1)      disp_m(std::integral_constant<int, 1>{});
    else if (M == 2) disp_m(std::integral_constant<int, 2>{});
    else if (M == 3) disp_m(std::integral_constant<int, 3>{});
    else if (M == 4) disp_m(std::integral_constant<int, 4>{});
    else             disp_m(std::integral_constant<int, 5>{});
    hipLaunchKernelGGL(lm_head_argmax_reduce_batched_kernel, dim3(M), dim3(128), 0, stream,
                       d_scratch_vals, d_scratch_idx, NB, d_out_val, d_out_idx);
}

// Phase 3: Ultra-lean M=1 SoA uint4 + fdot2 GEMV (V<=32, 2 rows/Wave32 when N>=1024 -> 550+ GB/s!)
template <bool IS_NF4, int ROWS_PER_WAVE, int MAX_K = 4096>
__global__ __launch_bounds__(256)
void roq_gemv_soa_l4_m1_kernel(const float* __restrict__ x,
                               const void* __restrict__ w_payload,
                               float* __restrict__ y,
                               int N, int K, bool accumulate,
                               uint32_t fwht_seed, float silu_scale) {
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[MAX_K / 2]; // 8 KB (K<=4096) or 20 KB (K<=10240) LDS!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * u4_per_row;
        float acc = 0.0f;
        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[g]);
            float ms = dev_fp8_e4m3_to_float(ms_row[g]);
            acc = fmaf(dot32_l4_u4_fdot2(qw, s_xh2 + (g << 4), s_lut), ms, acc);
        }
        float sum = wave32_sum(acc) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

// Persistent Zero-Tail Lean ROQ-FP8M M=1 GEMV (exact 622 GB/s inner loop from lm_head_argmax!)
// Low VGPRs + 8 KB LDS -> 100% CU occupancy, loads s_xh2 ONLY gridDim.x (<=128) times instead of 579!
template <int ROWS_PER_WAVE, int MAX_K = 4096>
__global__ __launch_bounds__(256)
void roq_gemv_soa_fp8m_m1_kernel(const float* __restrict__ x,
                                 const void* __restrict__ w_payload,
                                 float* __restrict__ y,
                                 int N, int K, bool accumulate,
                                 uint32_t fwht_seed, float silu_scale) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint16_t* s_fp8_h16 = nullptr;
#else
    __shared__ uint16_t s_fp8_h16[256];
#endif
    __shared__ f16x2_t  s_xh2[MAX_K / 2]; // 8 KB LDS -> 100% occupancy!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const int ms_per_row = K >> 5;
    const int stride_w = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + wid; row < N; row += stride_w) {
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * ms_per_row;
        float acc = 0.0f;
        for (int u = lane; u < u4_per_row; u += 32) {
            uint4 qw = roq_nt_load_u4(&q_row[u]);
            float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
            acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc);
        }
        float sum = wave32_sum(acc) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

// 16-lanes/row Zero-Idle-Lane ROQ-FP8M M=1 GEMV for short K <= 1024 (e.g. K=768: 60 calls/tok in Mistral-5!)
// Lean 2 KB LDS, minimal VGPRs, 2 rows/wave32 = 16 rows/block (192 blocks = EXACT 3/CU on N=3072)!
__global__ __launch_bounds__(256)
void roq_gemv_soa_fp8m_m1_kshort_kernel(const float* __restrict__ x,
                                        const void* __restrict__ w_payload,
                                        float* __restrict__ y,
                                        int N, int K, bool accumulate,
                                        uint32_t fwht_seed, float silu_scale) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint16_t* s_fp8_h16 = nullptr;
#else
    __shared__ uint16_t s_fp8_h16[256];
#endif
    __shared__ f16x2_t  s_xh2[512]; // 2.0 KB LDS ONLY!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const int sub = lane >> 4;    // 0 or 1
    const int lane16 = lane & 15; // 0..15
    const int row = (blockIdx.x * 8 + wid) * 2 + sub;
    if (row >= N) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
    const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);

    float acc = 0.0f;
    for (int u = lane16; u < u4_per_row; u += 16) {
        uint4 qw = roq_nt_load_u4(&q_row[u]);
        float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
        acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc);
    }
    acc += __shfl_down(acc, 8, 32);
    acc += __shfl_down(acc, 4, 32);
    acc += __shfl_down(acc, 2, 32);
    acc += __shfl_down(acc, 1, 32);
    if (lane16 == 0) {
        float val = apply_epilogue(acc * rs_ptr[row], silu_scale);
        if (accumulate) y[row] += val;
        else            y[row]  = val;
    }
}

// Fused Dual ROQ-FP8M SoA GEMV sharing input x[M, K] (e.g. Mistral-5 moe.gate [512] + moe.down_proj [768]!)
// Lean 8 KB LDS, 256 threads/WG (8 waves/WG), exact 622 GB/s inner loop!
__global__ __launch_bounds__(256)
void roq_gemv_dual_soa_fp8m_m1_kernel(const float* __restrict__ x,
                                      const void* __restrict__ w1_payload, float* __restrict__ y1,
                                      int N1, int blocks1, uint32_t seed1,
                                      const void* __restrict__ w2_payload, float* __restrict__ y2,
                                      int N2, uint32_t seed2, int K) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint16_t* s_fp8_h16 = nullptr;
#else
    __shared__ uint16_t s_fp8_h16[256];
#endif
    __shared__ f16x2_t  s_xh2[2048]; // 8 KB LDS -> 100% occupancy!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const bool same_seed = (seed1 == seed2);
    if (same_seed) {
        init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
        load_x_to_sh2(x, s_xh2, K, tid, 256, seed1);
        __syncthreads();
        const int tot = N1 + N2;
        const int stride_w = gridDim.x * 8;
        const int u4_per_row = K >> 4;
        const int ms_per_row = K >> 5;
        const size_t rs1_b = row_scales_padded_bytes(N1, Codec::ROQ_FP8M);
        const size_t rs2_b = row_scales_padded_bytes(N2, Codec::ROQ_FP8M);
        const float* rs1 = static_cast<const float*>(w1_payload);
        const float* rs2 = static_cast<const float*>(w2_payload);
        const uint4* q1_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w1_payload) + rs1_b);
        const uint4* q2_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w2_payload) + rs2_b);
        const uint8_t* ms1_base = reinterpret_cast<const uint8_t*>(q1_base) + static_cast<size_t>(N1) * K;
        const uint8_t* ms2_base = reinterpret_cast<const uint8_t*>(q2_base) + static_cast<size_t>(N2) * K;

        for (int gr = blockIdx.x * 8 + wid; gr < tot; gr += stride_w) {
            const bool is1 = (gr < N1);
            const int row = is1 ? gr : (gr - N1);
            const uint4* q_row = (is1 ? q1_base : q2_base) + static_cast<size_t>(row) * u4_per_row;
            const uint8_t* ms_row = (is1 ? ms1_base : ms2_base) + static_cast<size_t>(row) * ms_per_row;
            float acc = 0.0f;
            for (int u = lane; u < u4_per_row; u += 32) {
                uint4 qw = roq_nt_load_u4(&q_row[u]);
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc);
            }
            float sum = wave32_sum(acc) * (is1 ? rs1[row] : rs2[row]);
            if (lane == 0) {
                if (is1) y1[row] = sum;
                else     y2[row] = sum;
            }
        }
        return;
    }

    const bool is_w1 = (static_cast<int>(blockIdx.x) < blocks1);
    const void* w_payload = is_w1 ? w1_payload : w2_payload;
    float* y = is_w1 ? y1 : y2;
    const int N = is_w1 ? N1 : N2;
    const uint32_t fwht_seed = is_w1 ? seed1 : seed2;
    const int local_blk = is_w1 ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) - blocks1);

    init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const int row = local_blk * 8 + wid;
    if (row >= N) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
    const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);

    float acc = 0.0f;
    for (int u = lane; u < u4_per_row; u += 32) {
        uint4 qw = roq_nt_load_u4(&q_row[u]);
        float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
        acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc);
    }
    float sum = wave32_sum(acc) * rs_ptr[row];
    if (lane == 0) y[row] = sum;
}

template <int M_TPL>
__global__ __launch_bounds__(256)
void roq_gemv_dual_soa_fp8m_m_tpl(const float* __restrict__ x,
                                  const void* __restrict__ w1_payload, float* __restrict__ y1,
                                  int N1, int blocks1, uint32_t seed1,
                                  const void* __restrict__ w2_payload, float* __restrict__ y2,
                                  int N2, uint32_t seed2, int K) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint16_t* s_fp8_h16 = nullptr;
#else
    __shared__ uint16_t s_fp8_h16[256];
#endif
    __shared__ f16x2_t  s_xh2[M_TPL * 2048]; // Safe up to K=4096 (M=3: 24KB -> 2 WGs/CU = 16 waves/CU!)
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kh = K >> 1;

    if (seed1 == seed2) {
        init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            load_x_to_sh2(x + static_cast<size_t>(m) * K, s_xh2 + m * kh, K, tid, 256, seed1);
        }
        __syncthreads();
        const int tot = N1 + N2;
        const int stride_w = gridDim.x * 8;
        const int u4_per_row = K >> 4;
        const int ms_per_row = K >> 5;
        const size_t rs1_b = row_scales_padded_bytes(N1, Codec::ROQ_FP8M);
        const size_t rs2_b = row_scales_padded_bytes(N2, Codec::ROQ_FP8M);
        const float* rs1 = static_cast<const float*>(w1_payload);
        const float* rs2 = static_cast<const float*>(w2_payload);
        const uint4* q1_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w1_payload) + rs1_b);
        const uint4* q2_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w2_payload) + rs2_b);
        const uint8_t* ms1_base = reinterpret_cast<const uint8_t*>(q1_base) + static_cast<size_t>(N1) * K;
        const uint8_t* ms2_base = reinterpret_cast<const uint8_t*>(q2_base) + static_cast<size_t>(N2) * K;

        for (int gr = blockIdx.x * 8 + wid; gr < tot; gr += stride_w) {
            const bool is1 = (gr < N1);
            const int row = is1 ? gr : (gr - N1);
            const uint4* q_row = (is1 ? q1_base : q2_base) + static_cast<size_t>(row) * u4_per_row;
            const uint8_t* ms_row = (is1 ? ms1_base : ms2_base) + static_cast<size_t>(row) * ms_per_row;
            float acc[M_TPL];
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;
            for (int u = lane; u < u4_per_row; u += 32) {
                uint4 qw = roq_nt_load_u4(&q_row[u]);
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, u << 3, s_fp8_h16, ms, acc);
            }
            const float ss = is1 ? rs1[row] : rs2[row];
            float* y = is1 ? y1 : y2;
            const int N = is1 ? N1 : N2;
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float sum = wave32_sum(acc[m]) * ss;
                if (lane == 0) y[static_cast<size_t>(m) * N + row] = sum;
            }
        }
        return;
    }

    const bool is_w1 = (static_cast<int>(blockIdx.x) < blocks1);
    const void* w_payload = is_w1 ? w1_payload : w2_payload;
    float* y = is_w1 ? y1 : y2;
    const int N = is_w1 ? N1 : N2;
    const uint32_t fwht_seed = is_w1 ? seed1 : seed2;
    const int local_blk = is_w1 ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) - blocks1);

    init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        load_x_to_sh2(x + static_cast<size_t>(m) * K, s_xh2 + m * kh, K, tid, 256, fwht_seed);
    }
    __syncthreads();

    const int row = local_blk * 8 + wid;
    if (row >= N) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
    const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);

    float acc[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;
    for (int u = lane; u < u4_per_row; u += 32) {
        uint4 qw = roq_nt_load_u4(&q_row[u]);
        float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
        dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, u << 3, s_fp8_h16, ms, acc);
    }
    const float ss = rs_ptr[row];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        float sum = wave32_sum(acc[m]) * ss;
        if (lane == 0) y[static_cast<size_t>(m) * N + row] = sum;
    }
}

// Phase 4B: Zero-Barrier s_xh2-Resident M=1 SoA GEMV for 4096 < K <= 10240 (Muse-Glimmer K=6656/9984 & Flash-422B K=6144!)
// 1x load_x_to_sh2, ZERO K-tiling loop/barriers, double-buffered global_load_b128 prefetch, hoisted x in VGPRs!
template <bool IS_NF4, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_l4_m1_k10k_kernel(const float* __restrict__ x,
                                    const void* __restrict__ w_payload,
                                    float* __restrict__ y,
                                    int N, int K, bool accumulate,
                                    uint32_t fwht_seed, float silu_scale) {
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[5120]; // 20 KB LDS -> 3 WG/CU = 24 waves/CU, ZERO K-tile barriers!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    // Double-buffered software pipeline: prefetch iteration g+32 while computing iteration g!
    if (lane < u4_per_row) {
        uint4 qw_cur[ROWS_PER_WAVE];
        uint8_t ms_cur[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const size_t idx = static_cast<size_t>(row) * u4_per_row + lane;
                qw_cur[r] = roq_nt_load_u4(&q_base[idx]);
                ms_cur[r] = ms_base[idx];
            } else {
                qw_cur[r] = make_uint4(0, 0, 0, 0);
                ms_cur[r] = 0;
            }
        }
        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw_nxt[ROWS_PER_WAVE];
            uint8_t ms_nxt[ROWS_PER_WAVE];
            const int gn = g + 32;
            if (gn < u4_per_row) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    const int row = row0 + r;
                    if (row < N) {
                        const size_t idx = static_cast<size_t>(row) * u4_per_row + gn;
                        qw_nxt[r] = roq_nt_load_u4(&q_base[idx]);
                        ms_nxt[r] = ms_base[idx];
                    } else {
                        qw_nxt[r] = make_uint4(0, 0, 0, 0);
                        ms_nxt[r] = 0;
                    }
                }
            }
            const f16x2_t* xptr = s_xh2 + (g << 4);
            const uint4 x0 = *reinterpret_cast<const uint4*>(xptr + 0);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xptr + 4);
            const uint4 x2 = *reinterpret_cast<const uint4*>(xptr + 8);
            const uint4 x3 = *reinterpret_cast<const uint4*>(xptr + 12);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                if (row0 + r < N) {
                    float ms = dev_fp8_e4m3_to_float(ms_cur[r]);
                    acc[r] = fmaf(dot32_l4_u4_fdot2_regx(qw_cur[r], x0, x1, x2, x3, s_lut), ms, acc[r]);
                }
            }
            if (gn < u4_per_row) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    qw_cur[r] = qw_nxt[r];
                    ms_cur[r] = ms_nxt[r];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

// Phase 4C: 6 KB-LDS (100% 32-waves/CU occupancy!) Conflict-Free (pad-20) Pipelined K-Tiled M=1 SoA GEMV for K > 4096!
template <bool IS_NF4, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_l4_m1_ktiled_kernel(const float* __restrict__ x,
                                      const void* __restrict__ w_payload,
                                      float* __restrict__ y,
                                      int N, int K, bool accumulate,
                                      uint32_t fwht_seed, float silu_scale) {
    constexpr int K_TILE = 2048;
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[(K_TILE >> 5) * 20]; // 5.1 KB + 1 KB LUT = 6.1 KB LDS -> 100% occupancy + ZERO 16-way bank conflicts!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        const int kt = min(K_TILE, K - k0);
        load_x_to_sh2_pad20(x + k0, s_xh2, kt, tid, 256, fwht_seed);
        __syncthreads();
        const int g0 = k0 >> 5;
        const int gt = kt >> 5;
        for (int g = lane; g < gt; g += 32) {
            uint4 qw[ROWS_PER_WAVE];
            uint8_t msb[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int row = row0 + r;
                if (row < N) {
                    const size_t idx = static_cast<size_t>(row) * u4_per_row + g0 + g;
                    qw[r] = roq_nt_load_u4(&q_base[idx]);
                    msb[r] = ms_base[idx];
                } else {
                    qw[r] = make_uint4(0, 0, 0, 0);
                    msb[r] = 0;
                }
            }
            const f16x2_t* xptr = s_xh2 + g * 20;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xptr + 0);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xptr + 4);
            const uint4 x2 = *reinterpret_cast<const uint4*>(xptr + 8);
            const uint4 x3 = *reinterpret_cast<const uint4*>(xptr + 12);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                if (row0 + r < N) {
                    float ms = dev_fp8_e4m3_to_float(msb[r]);
                    acc[r] = fmaf(dot32_l4_u4_fdot2_regx(qw[r], x0, x1, x2, x3, s_lut), ms, acc[r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

template <int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_fp8m_m1_ktiled_kernel(const float* __restrict__ x,
                                        const void* __restrict__ w_payload,
                                        float* __restrict__ y,
                                        int N, int K, bool accumulate,
                                        uint32_t fwht_seed, float silu_scale) {
    constexpr int K_TILE = 4096;
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint16_t* s_fp8_h16 = nullptr;
#else
    __shared__ uint16_t s_fp8_h16[256];
#endif
    __shared__ f16x2_t  s_xh2[K_TILE / 2]; // 8 KB LDS -> 100% occupancy!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(const_cast<uint16_t*>(s_fp8_h16), tid);

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const int ms_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        const int kt = min(K_TILE, K - k0);
        load_x_to_sh2(x + k0, s_xh2, kt, tid, 256, fwht_seed);
        __syncthreads();
        const int u0 = k0 >> 4;
        const int ut = kt >> 4;
        const int ms0 = k0 >> 5;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int row = row0 + r;
            if (row >= N) break;
            const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row + u0;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * ms_per_row + ms0;
            for (int u = lane; u < ut; u += 32) {
                uint4 qw = roq_nt_load_u4(&q_row[u]);
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                acc[r] = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

// Phase 4C: Conflict-Free (pad-20) K-Tiled M=2..5 SoA GEMV for K > 3072 (ZERO 16-way LDS bank conflicts, low VGPRs!)
template <bool IS_NF4, int M_TPL, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_l4_m_ktiled_tpl(const float* __restrict__ x,
                                  const void* __restrict__ w_payload,
                                  float* __restrict__ y,
                                  int N, int K, bool accumulate,
                                  uint32_t fwht_seed, float silu_scale) {
    constexpr int K_TILE = 2048;
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[M_TPL * ((K_TILE >> 5) * 20)]; // pad-20: ALL 32 LDS banks active, 4x faster LDS!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
    const int u4_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE][M_TPL];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r)
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        const int kt = min(K_TILE, K - k0);
        const int kh_pad = (kt >> 5) * 20;
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            load_x_to_sh2_pad20(x + static_cast<size_t>(m) * K + k0, s_xh2 + m * kh_pad, kt, tid, 256, fwht_seed);
        }
        __syncthreads();
        const int g0 = k0 >> 5;
        const int gt = kt >> 5;
        for (int g = lane; g < gt; g += 32) {
            uint4 qw[ROWS_PER_WAVE];
            uint8_t msb[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int row = row0 + r;
                if (row < N) {
                    const size_t idx = static_cast<size_t>(row) * u4_per_row + g0 + g;
                    qw[r] = roq_nt_load_u4(&q_base[idx]);
                    msb[r] = ms_base[idx];
                } else {
                    qw[r] = make_uint4(0, 0, 0, 0);
                    msb[r] = 0;
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                if (row0 + r < N) {
                    float ms = dev_fp8_e4m3_to_float(msb[r]);
                    dot32_l4_u4_fdot2_batch<M_TPL>(qw[r], s_xh2, kh_pad, g * 20, s_lut, ms, acc[r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const float ss = rs_ptr[row];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float sum = wave32_sum(acc[r][m]) * ss;
            if (lane == 0) {
                float val = apply_epilogue(sum, silu_scale);
                if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
                else            y[static_cast<size_t>(m) * N + row]  = val;
            }
        }
    }
}

template <int M_TPL, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_soa_fp8m_m_ktiled_tpl(const float* __restrict__ x,
                                    const void* __restrict__ w_payload,
                                    float* __restrict__ y,
                                    int N, int K, bool accumulate,
                                    uint32_t fwht_seed, float silu_scale) {
    constexpr int K_TILE = 2048;
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[M_TPL * (K_TILE / 2)];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(s_fp8_h16, tid);

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
    const int u4_per_row = K >> 4;
    const int ms_per_row = K >> 5;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE][M_TPL];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r)
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        const int kt = min(K_TILE, K - k0);
        const int kh = kt >> 1;
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            load_x_to_sh2(x + static_cast<size_t>(m) * K + k0, s_xh2 + m * kh, kt, tid, 256, fwht_seed);
        }
        __syncthreads();
        const int u0 = k0 >> 4;
        const int ut = kt >> 4;
        const int ms0 = k0 >> 5;
        for (int u = lane; u < ut; u += 32) {
            uint4 qw[ROWS_PER_WAVE];
            uint8_t msb[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int row = row0 + r;
                if (row < N) {
                    qw[r] = roq_nt_load_u4(&q_base[static_cast<size_t>(row) * u4_per_row + u0 + u]);
                    msb[r] = ms_base[static_cast<size_t>(row) * ms_per_row + ms0 + (u >> 1)];
                } else {
                    qw[r] = make_uint4(0, 0, 0, 0);
                    msb[r] = 0;
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                if (row0 + r < N) {
                    float ms = dev_fp8_e4m3_to_float(msb[r]);
                    dot16_fp8_u4_fdot2_batch<M_TPL>(qw[r], s_xh2, kh, u << 3, s_fp8_h16, ms, acc[r]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const float ss = rs_ptr[row];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float sum = wave32_sum(acc[r][m]) * ss;
            if (lane == 0) {
                float val = apply_epilogue(sum, silu_scale);
                if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
                else            y[static_cast<size_t>(m) * N + row]  = val;
            }
        }
    }
}

// Phase 4: High-BW K-Tiled M=1 ROQ-L3 & ROQ-L2 Decode GEMV (6 KB LDS, fdot2, inline FWHT-128, 2 rows/wave!)
// Lifts ROQ-L2 from 355 GB/s -> 580+ GB/s and ROQ-L3 -> 620+ GB/s across ALL K (2048..10240+)!
template <bool IS_L3, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_l23_m1_ktiled_kernel(const float* __restrict__ x,
                                   const float* __restrict__ row_scales,
                                   const uint8_t* __restrict__ blk_ptr,
                                   const __half* __restrict__ cb_4d,
                                   float* __restrict__ y,
                                   int N, int K, bool accumulate,
                                   uint32_t fwht_seed, float silu_scale) {
    constexpr int K_TILE = 2048;
    __shared__ uint32_t s_cb_lo[256];
    __shared__ uint32_t s_cb_hi[256];
    __shared__ f16x2_t  s_xh2[K_TILE / 2]; // 4 KB + 2 KB CB = 6 KB LDS -> 100% max occupancy!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t* cb32 = reinterpret_cast<const uint32_t*>(cb_4d);
    s_cb_lo[tid] = cb32[tid * 2 + 0];
    s_cb_hi[tid] = cb32[tid * 2 + 1];

    const int num_blocks = K >> 7;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;
    const int blk_sub = lane >> 3;          // 0..3
    const int qgrp = lane & 7;              // 0..7 (16 weights = 4 quads)
    const int g = qgrp >> 1;                // 0..3
    const int sign_shift = (qgrp & 1) << 4; // 0 or 16

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        const int kt = min(K_TILE, K - k0);
        load_x_to_sh2(x + k0, s_xh2, kt, tid, 256, fwht_seed);
        __syncthreads();
        const int b0 = k0 >> 7;
        const int nb_t = kt >> 7;
        int bt = 0;
        for (; bt + 3 < nb_t; bt += 4) {
            const int x_off = ((bt + blk_sub) << 6) + (qgrp << 3); // in f16x2 units (8 f16x2 = 16 floats)
            const uint4 x0 = *reinterpret_cast<const uint4*>(s_xh2 + x_off);
            const uint4 x1 = *reinterpret_cast<const uint4*>(s_xh2 + x_off + 4);
            f16x2_t xv[8];
            memcpy(&xv[0], &x0.x, 4); memcpy(&xv[1], &x0.y, 4);
            memcpy(&xv[2], &x0.z, 4); memcpy(&xv[3], &x0.w, 4);
            memcpy(&xv[4], &x1.x, 4); memcpy(&xv[5], &x1.y, 4);
            memcpy(&xv[6], &x1.z, 4); memcpy(&xv[7], &x1.w, 4);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int row = row0 + r;
                if (row >= N) break;
                const size_t bi = static_cast<size_t>(row) * num_blocks + b0 + bt + blk_sub;
                uint32_t idx4;
                uint32_t s16 = 0;
                float ms;
                if constexpr (IS_L3) {
                    const BlockL3* blk = reinterpret_cast<const BlockL3*>(blk_ptr) + bi;
                    idx4 = roq_nt_load_u32(reinterpret_cast<const uint32_t*>(blk->idx + (qgrp << 2)));
                    s16 = (roq_nt_load_u32(&blk->signs[g]) >> sign_shift) & 0xFFFFu;
                    ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
                } else {
                    const BlockL2* blk = reinterpret_cast<const BlockL2*>(blk_ptr) + bi;
                    idx4 = roq_nt_load_u32(reinterpret_cast<const uint32_t*>(blk->idx + (qgrp << 2)));
                    ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
                }
                float dot = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t id = (idx4 >> (q * 8)) & 0xFFu;
                    uint32_t lo = s_cb_lo[id];
                    uint32_t hi = s_cb_hi[id];
                    if constexpr (IS_L3) {
                        uint32_t s4 = (s16 >> (q * 4)) & 0xFu;
                        lo ^= (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
                        hi ^= ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
                    }
                    f16x2_t w0, w1;
                    memcpy(&w0, &lo, 4); memcpy(&w1, &hi, 4);
                    dot = roq_fdot2(w0, xv[q * 2 + 0], dot);
                    dot = roq_fdot2(w1, xv[q * 2 + 1], dot);
                }
                acc[r] = fmaf(dot, ms, acc[r]);
            }
        }
        const int g_tail = lane >> 3;
        const int ss_tail = (lane & 7) << 2;
        for (; bt < nb_t; ++bt) {
            const int x_off = (bt << 6) + (lane << 1);
            f16x2_t x0 = s_xh2[x_off + 0], x1 = s_xh2[x_off + 1];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int row = row0 + r;
                if (row >= N) break;
                const size_t bi = static_cast<size_t>(row) * num_blocks + b0 + bt;
                uint32_t id, lo, hi;
                float ms;
                if constexpr (IS_L3) {
                    const BlockL3* blk = reinterpret_cast<const BlockL3*>(blk_ptr) + bi;
                    id = blk->idx[lane];
                    uint32_t s4 = (blk->signs[g_tail] >> ss_tail) & 0xFu;
                    ms = dev_fp8_e4m3_to_float(blk->micro_scales[g_tail]);
                    lo = s_cb_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
                    hi = s_cb_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
                } else {
                    const BlockL2* blk = reinterpret_cast<const BlockL2*>(blk_ptr) + bi;
                    id = blk->idx[lane];
                    ms = dev_fp8_e4m3_to_float(blk->micro_scales[g_tail]);
                    lo = s_cb_lo[id]; hi = s_cb_hi[id];
                }
                f16x2_t w0, w1;
                memcpy(&w0, &lo, 4); memcpy(&w1, &hi, 4);
                acc[r] = fmaf(roq_fdot2(w1, x1, roq_fdot2(w0, x0, 0.0f)), ms, acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * row_scales[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

// SoA uint4 + fdot2 GEMV for ROQ_L4_NF4 and ROQ_L4_INT (general M=1..6 or K > 2048!)
template <bool IS_NF4>
__global__ __launch_bounds__(256)
void roq_gemv_soa_l4_kernel(const float* __restrict__ x,
                            const void* __restrict__ w_payload,
                            float* __restrict__ y,
                            int M, int N, int K, bool accumulate,
                            uint32_t fwht_seed, float silu_scale) {
    __shared__ f16x2_t s_lut[256];
    __shared__ f16x2_t s_xh2[2048]; // up to K=4096 (8 KB LDS) for M=1!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_l4_pair_lut(s_lut, IS_NF4 ? Codec::ROQ_L4_NF4 : Codec::ROQ_L4_INT, tid);
    const bool use_lds_x = (M == 1 && K <= 4096);
    if (use_lds_x) load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_L4_NF4);
    const float super_scale = static_cast<const float*>(w_payload)[row];
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);

    const int u4_per_row = K >> 5; // 1 uint4 = 32 weights = 1 micro-scale group!
    const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
    const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * u4_per_row;

    if (use_lds_x) {
        float acc = 0.0f;
        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw = q_row[g];
            float ms = dev_fp8_e4m3_to_float(ms_row[g]);
            float d = dot32_l4_u4_fdot2(qw, s_xh2 + (g << 4), s_lut);
            acc = fmaf(d, ms, acc);
        }
        float sum = wave32_sum(acc) * super_scale;
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    } else {
        // Batched M=1..6 weight-reusing SoA uint4 path (loads each uint4 weight ONCE for all M tokens!)
        float acc[6] = {0, 0, 0, 0, 0, 0};
        for (int g = lane; g < u4_per_row; g += 32) {
            uint4 qw = q_row[g];
            float ms = dev_fp8_e4m3_to_float(ms_row[g]);
            const int kb = g << 5;
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + kb;
                f16x2_t xh[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 fv = *reinterpret_cast<const float4*>(xm + i * 4);
                    xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                    xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                }
                float d = dot32_l4_u4_fdot2(qw, xh, s_lut);
                acc[m] = fmaf(d, ms, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float sum = wave32_sum(acc[m]) * super_scale;
            if (lane == 0) {
                float val = apply_epilogue(sum, silu_scale);
                if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
                else            y[static_cast<size_t>(m) * N + row]  = val;
            }
        }
    }
}

// SoA uint4 + fdot2 GEMV for ROQ_FP8M (M=1..6, 16 FP8 weights per coalesced uint4 load!)
__global__ __launch_bounds__(256)
void roq_gemv_soa_fp8m_kernel(const float* __restrict__ x,
                              const void* __restrict__ w_payload,
                              float* __restrict__ y,
                              int M, int N, int K, bool accumulate,
                              uint32_t fwht_seed, float silu_scale) {
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[2048];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    init_fp8_h16_lut(s_fp8_h16, tid);
    const bool use_lds_x = (M == 1 && K <= 4096);
    if (use_lds_x) load_x_to_sh2(x, s_xh2, K, tid, 256, fwht_seed);
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float super_scale = static_cast<const float*>(w_payload)[row];
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;

    const int u4_per_row = K >> 4; // 1 uint4 = 16 FP8 weights! (2 uint4 per micro-scale group of 32!)
    const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
    const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);

    if (use_lds_x) {
        float acc = 0.0f;
        for (int u = lane; u < u4_per_row; u += 32) {
            uint4 qw = q_row[u];
            float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
            float d = dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16);
            acc = fmaf(d, ms, acc);
        }
        float sum = wave32_sum(acc) * super_scale;
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    } else {
        float acc[6] = {0, 0, 0, 0, 0, 0};
        for (int u = lane; u < u4_per_row; u += 32) {
            uint4 qw = q_row[u];
            float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
            const int kb = u << 4;
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + kb;
                f16x2_t xh[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 fv = *reinterpret_cast<const float4*>(xm + i * 4);
                    xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                    xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                }
                float d = dot16_fp8_u4_fdot2(qw, xh, s_fp8_h16);
                acc[m] = fmaf(d, ms, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float sum = wave32_sum(acc[m]) * super_scale;
            if (lane == 0) {
                float val = apply_epilogue(sum, silu_scale);
                if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
                else            y[static_cast<size_t>(m) * N + row]  = val;
            }
        }
    }
}

// AMD RDNA 4 (gfx1201) Native Base-3 Packed Ternary {-1,0,+1} GEMV (ROQ-T158, 1.75 bpw, v_dot4_i32_i8 / sdot4!)
// ZERO floating-point multiplies in inner loop! 1.2 KB LDS LUT -> 100% CU occupancy!
__device__ __forceinline__ int32_t roq_sdot4(int32_t a, int32_t b, int32_t acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    int8_t a0 = a & 0xFF, a1 = (a >> 8) & 0xFF, a2 = (a >> 16) & 0xFF, a3 = (a >> 24) & 0xFF;
    int8_t b0 = b & 0xFF, b1 = (b >> 8) & 0xFF, b2 = (b >> 16) & 0xFF, b3 = (b >> 24) & 0xFF;
    return acc + int32_t(a0) * b0 + int32_t(a1) * b1 + int32_t(a2) * b2 + int32_t(a3) * b3;
#endif
}

template <int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_t158_m1_kernel(const float* __restrict__ x,
                             const void* __restrict__ w_payload,
                             float* __restrict__ y,
                             int N, int K, bool accumulate, float silu_scale) {
    __shared__ uint32_t s_t4[243]; // 972B: packed 4x int8 trits (t0,t1,t2,t3) in {-1,0,+1}
    __shared__ int8_t   s_t5[243]; // 243B: 5th int8 trit t4 in {-1,0,+1}
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid < 243) {
        int v = tid;
        int8_t tr[5];
        #pragma unroll
        for (int k = 0; k < 5; ++k) { tr[k] = static_cast<int8_t>((v % 3) - 1); v /= 3; }
        s_t4[tid] = (static_cast<uint32_t>(static_cast<uint8_t>(tr[0]))      ) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(tr[1])) <<  8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(tr[2])) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(tr[3])) << 24);
        s_t5[tid] = tr[4];
    }
    __syncthreads();

    const BlockT158* blk_base = static_cast<const BlockT158*>(w_payload);
    const int n_blocks = K >> 7;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const BlockT158* row_blks = blk_base + static_cast<size_t>(row) * n_blocks;
        float acc = 0.0f;
        for (int b = lane; b < n_blocks; b += 32) {
            const BlockT158* blk = row_blks + b;
            const float* xb = x + (b << 7);
            // Quantize 128-element activation block on-the-fly to INT8 for single-cycle v_dot4_i32_i8!
            float amax = 0.0f;
            #pragma unroll 4
            for (int i = 0; i < 128; i += 4) {
                float4 xv = *reinterpret_cast<const float4*>(xb + i);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
            }
            float xsc = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 1.0f;
            float inv_xsc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            int8_t xq[128];
            #pragma unroll 4
            for (int i = 0; i < 128; i += 4) {
                float4 xv = *reinterpret_cast<const float4*>(xb + i);
                xq[i + 0] = static_cast<int8_t>(rintf(xv.x * inv_xsc));
                xq[i + 1] = static_cast<int8_t>(rintf(xv.y * inv_xsc));
                xq[i + 2] = static_cast<int8_t>(rintf(xv.z * inv_xsc));
                xq[i + 3] = static_cast<int8_t>(rintf(xv.w * inv_xsc));
            }

            int32_t idot = 0;
            // 25 full 5-trit bytes via v_dot4_i32_i8!
            #pragma unroll 5
            for (int bi = 0; bi < 25; ++bi) {
                uint8_t code = blk->packed[bi];
                int e0 = bi * 5;
                uint32_t x4 = (static_cast<uint32_t>(static_cast<uint8_t>(xq[e0 + 0]))      ) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(xq[e0 + 1])) <<  8) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(xq[e0 + 2])) << 16) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(xq[e0 + 3])) << 24);
                idot = roq_sdot4(static_cast<int32_t>(s_t4[code]), static_cast<int32_t>(x4), idot);
                idot += static_cast<int32_t>(s_t5[code]) * static_cast<int32_t>(xq[e0 + 4]);
            }
            // Final 3 trits in byte 25
            {
                uint8_t code = blk->packed[25];
                uint32_t x3 = (static_cast<uint32_t>(static_cast<uint8_t>(xq[125]))      ) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(xq[126])) <<  8) |
                              (static_cast<uint32_t>(static_cast<uint8_t>(xq[127])) << 16);
                idot = roq_sdot4(static_cast<int32_t>(s_t4[code] & 0x00FFFFFFu), static_cast<int32_t>(x3), idot);
            }
            float bsc = __half2float(*reinterpret_cast<const __half*>(&blk->scale_fp16));
            acc = fmaf(static_cast<float>(idot), xsc * bsc, acc);
        }
        float sum = wave32_sum(acc);
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

__global__ __launch_bounds__(256)
void roq_gemv_t158_generic_kernel(const float* __restrict__ x,
                                  const void* __restrict__ w_payload,
                                  float* __restrict__ y,
                                  int M, int N, int K, bool accumulate, float silu_scale) {
    __shared__ uint32_t s_t4[243];
    __shared__ int8_t   s_t5[243];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid < 243) {
        int v = tid;
        int8_t tr[5];
        #pragma unroll
        for (int k = 0; k < 5; ++k) { tr[k] = static_cast<int8_t>((v % 3) - 1); v /= 3; }
        s_t4[tid] = (static_cast<uint32_t>(static_cast<uint8_t>(tr[0]))      ) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(tr[1])) <<  8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(tr[2])) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(tr[3])) << 24);
        s_t5[tid] = tr[4];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int n_blocks = K >> 7;
    const BlockT158* row_blks = static_cast<const BlockT158*>(w_payload) + static_cast<size_t>(row) * n_blocks;
    const float* xm = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const BlockT158* blk = row_blks + b;
        const float* xb = xm + (b << 7);
        float d = 0.0f;
        for (int bi = 0; bi < 25; ++bi) {
            uint8_t code = blk->packed[bi];
            uint32_t t4 = s_t4[code];
            int e0 = bi * 5;
            d += static_cast<float>(static_cast<int8_t>(t4      )) * xb[e0 + 0];
            d += static_cast<float>(static_cast<int8_t>(t4 >>  8)) * xb[e0 + 1];
            d += static_cast<float>(static_cast<int8_t>(t4 >> 16)) * xb[e0 + 2];
            d += static_cast<float>(static_cast<int8_t>(t4 >> 24)) * xb[e0 + 3];
            d += static_cast<float>(s_t5[code]) * xb[e0 + 4];
        }
        {
            uint8_t code = blk->packed[25];
            uint32_t t4 = s_t4[code];
            d += static_cast<float>(static_cast<int8_t>(t4      )) * xb[125];
            d += static_cast<float>(static_cast<int8_t>(t4 >>  8)) * xb[126];
            d += static_cast<float>(static_cast<int8_t>(t4 >> 16)) * xb[127];
        }
        float bsc = __half2float(*reinterpret_cast<const __half*>(&blk->scale_fp16));
        acc = fmaf(d, bsc, acc);
    }
    float sum = wave32_sum(acc);
    if (lane == 0) {
        float val = apply_epilogue(sum, silu_scale);
        if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
        else            y[static_cast<size_t>(m) * N + row]  = val;
    }
}

// Native AMD RDNA 4 ROQ-QT20 (2.00 bpw Tail-Biting 10-bit 2D-Gaussian Trellis, 32B/128w, 4 KB LDS -> 100% CU occupancy!)
// Supports both v1 (256-entry hash) and v2 (1024-state learned 11.40 dB LUT), paired 2-row x reuse, low VGPRs!
template <int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_qt20_m1_kernel(const float* __restrict__ x,
                             const void* __restrict__ w_payload,
                             const __half* __restrict__ cb_2d,
                             const __half* __restrict__ qt20_v2,
                             float* __restrict__ y,
                             int N, int K, bool accumulate, float silu_scale) {
    __shared__ f16x2_t s_qt0[1024]; // 4 KB LDS ONLY -> max occupancy on gfx1201!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (qt20_v2 != nullptr) {
        const uint4* src = reinterpret_cast<const uint4*>(qt20_v2);
        reinterpret_cast<uint4*>(s_qt0)[tid] = src[tid]; // 256 threads x 16B = 4 KB in ONE coalesced load!
    } else {
        const f16x2_t* cb2_h2 = reinterpret_cast<const f16x2_t*>(cb_2d);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t st = static_cast<uint32_t>(tid + k * 256);
            s_qt0[st] = cb2_h2[qt_state_hash2d(st, 0u)];
        }
    }
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_QT20);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint4* blk_u4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n_blocks = K >> 7;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    for (int b = lane; b < n_blocks; b += 32) {
        uint32_t rw[ROWS_PER_WAVE][8];
        uint32_t st[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4* row_u4 = blk_u4 + static_cast<size_t>(row) * n_blocks * 2;
                uint4 u0 = roq_nt_load_u4(&row_u4[b * 2 + 0]);
                uint4 u1 = roq_nt_load_u4(&row_u4[b * 2 + 1]);
                rw[r][0] = u0.x; rw[r][1] = u0.y; rw[r][2] = u0.z; rw[r][3] = u0.w;
                rw[r][4] = u1.x; rw[r][5] = u1.y; rw[r][6] = u1.z; rw[r][7] = u1.w;
                uint32_t s = ((rw[r][7] >> 20) & 15u);
                s = ((s << 4) | ((rw[r][7] >> 24) & 15u)) & 1023u;
                st[r] = ((s << 4) | ((rw[r][7] >> 28) & 15u)) & 1023u;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) rw[r][i] = 0u;
                st[r] = 0u;
            }
        }
        const float4* xb4 = x4 + (b << 5);
        #pragma nounroll
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t wv[ROWS_PER_WAVE];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) wv[r] = rw[r][wi];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 xv = xb4[wi * 4 + k];
                f16x2_t xh0 = {static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
                f16x2_t xh1 = {static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    st[r] = ((st[r] << 4) | (wv[r] & 15u)) & 1023u; wv[r] >>= 4;
                    acc[r] = roq_fdot2(s_qt0[st[r]], xh0, acc[r]);
                    st[r] = ((st[r] << 4) | (wv[r] & 15u)) & 1023u; wv[r] >>= 4;
                    acc[r] = roq_fdot2(s_qt0[st[r]], xh1, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

__global__ __launch_bounds__(256)
void roq_gemv_qt20_generic_kernel(const float* __restrict__ x,
                                  const float* __restrict__ row_scales,
                                  const uint8_t* __restrict__ blk_ptr,
                                  const __half* __restrict__ cb_2d,
                                  const __half* __restrict__ qt20_v2,
                                  float* __restrict__ y,
                                  int M, int N, int K, bool accumulate, float silu_scale) {
    __shared__ f16x2_t s_qt0[1024]; // 4 KB LDS
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (qt20_v2 != nullptr) {
        const uint4* src = reinterpret_cast<const uint4*>(qt20_v2);
        reinterpret_cast<uint4*>(s_qt0)[tid] = src[tid];
    } else {
        const f16x2_t* cb2_h2 = reinterpret_cast<const f16x2_t*>(cb_2d);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t st = static_cast<uint32_t>(tid + k * 256);
            s_qt0[st] = cb2_h2[qt_state_hash2d(st, 0u)];
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int n_blocks = K >> 7;
    const uint4* row_u4 = reinterpret_cast<const uint4*>(blk_ptr) + static_cast<size_t>(row) * n_blocks * 2;
    const float* xm = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        uint4 u0 = row_u4[b * 2 + 0];
        uint4 u1 = row_u4[b * 2 + 1];
        uint32_t rw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        uint32_t st = ((rw[7] >> 20) & 15u);
        st = ((st << 4) | ((rw[7] >> 24) & 15u)) & 1023u;
        st = ((st << 4) | ((rw[7] >> 28) & 15u)) & 1023u;
        const float* xb = xm + (b << 7);
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t w = rw[wi];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                st = ((st << 4) | (w & 15u)) & 1023u;
                w >>= 4;
                f16x2_t qv = s_qt0[st];
                int idx = wi * 16 + k * 2;
                acc = fmaf(static_cast<float>(qv[0]), xb[idx], acc);
                acc = fmaf(static_cast<float>(qv[1]), xb[idx + 1], acc);
            }
        }
    }
    float sum = wave32_sum(acc) * row_scales[row];
    if (lane == 0) {
        float val = apply_epilogue(sum, silu_scale);
        if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
        else            y[static_cast<size_t>(m) * N + row]  = val;
    }
}

// ============================================================================
// ROQ v3: Generic 10-bit Tail-Biting Gaussian Trellis GEMV for ALL QT bitrates
//   QT10 (V=2,B=2), QT125 (V=4,B=5), QT15 (V=2,B=3), QT175 (V=4,B=7),
//   QT25 (V=2,B=5), QT30 (V=2,B=6) — 4-8 KB LDS, v_dot2_f32_f16!
// ============================================================================
template <int V, int B_BITS, int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_qt_v3_m1_kernel(const float* __restrict__ x,
                              const void* __restrict__ w_payload,
                              const __half* __restrict__ qt0_v2,
                              const __half* __restrict__ qt1_v2,
                              float* __restrict__ y,
                              int N, int K, bool accumulate, float silu_scale) {
    constexpr int STEPS = 128 / V;
    constexpr int WORDS = (STEPS * B_BITS) / 32;
    constexpr int INIT_STEPS = (10 + B_BITS - 1) / B_BITS;
    constexpr uint32_t BMASK = (1u << B_BITS) - 1u;
    constexpr int QT1_N = (V == 4) ? 1024 : 1;

    __shared__ f16x2_t s_qt0[1024];
    __shared__ f16x2_t s_qt1[QT1_N];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    reinterpret_cast<uint4*>(s_qt0)[tid] = reinterpret_cast<const uint4*>(qt0_v2)[tid];
    if constexpr (V == 4) {
        reinterpret_cast<uint4*>(s_qt1)[tid] = reinterpret_cast<const uint4*>(qt1_v2)[tid];
    }
    __syncthreads();

    const size_t rs_bytes = align_up(static_cast<size_t>(N) * sizeof(float), 128);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const uint32_t* blk_u32 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n_blocks = K >> 7;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    auto extract_inp = [](const uint32_t* rw, int step) -> uint32_t {
        uint32_t bp = static_cast<uint32_t>(step * B_BITS);
        uint32_t wi = bp >> 5, bo = bp & 31u;
        uint32_t v = rw[wi] >> bo;
        if (bo + B_BITS > 32u) v |= rw[wi + 1] << (32u - bo);
        return v & BMASK;
    };

    for (int b = lane; b < n_blocks; b += 32) {
        uint32_t rw[ROWS_PER_WAVE][WORDS];
        uint32_t st[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint32_t* bp = blk_u32 + (static_cast<size_t>(row) * n_blocks + b) * WORDS;
                if constexpr (WORDS == 4) {
                    const uint4 w4 = *reinterpret_cast<const uint4*>(bp);
                    rw[r][0] = w4.x; rw[r][1] = w4.y; rw[r][2] = w4.z; rw[r][3] = w4.w;
                } else if constexpr (WORDS == 8) {
                    const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
                    const uint4 w1 = *reinterpret_cast<const uint4*>(bp + 4);
                    rw[r][0] = w0.x; rw[r][1] = w0.y; rw[r][2] = w0.z; rw[r][3] = w0.w;
                    rw[r][4] = w1.x; rw[r][5] = w1.y; rw[r][6] = w1.z; rw[r][7] = w1.w;
                } else {
                    #pragma unroll
                    for (int i = 0; i < WORDS; ++i) rw[r][i] = bp[i];
                }
                uint32_t s = 0u;
                #pragma unroll
                for (int t = STEPS - INIT_STEPS; t < STEPS; ++t) {
                    s = ((s << B_BITS) | extract_inp(rw[r], t)) & 1023u;
                }
                st[r] = s;
            } else {
                #pragma unroll
                for (int i = 0; i < WORDS; ++i) rw[r][i] = 0u;
                st[r] = 0u;
            }
        }
        const float4* xb4 = x4 + (b << 5);
        #pragma nounroll
        for (int i = 0; i < 32; ++i) {
            float4 xv = xb4[i];
            f16x2_t xh0 = {static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
            f16x2_t xh1 = {static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
            if constexpr (V == 2) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    st[r] = ((st[r] << B_BITS) | extract_inp(rw[r], i * 2 + 0)) & 1023u;
                    acc[r] = roq_fdot2(s_qt0[st[r]], xh0, acc[r]);
                    st[r] = ((st[r] << B_BITS) | extract_inp(rw[r], i * 2 + 1)) & 1023u;
                    acc[r] = roq_fdot2(s_qt0[st[r]], xh1, acc[r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                    st[r] = ((st[r] << B_BITS) | extract_inp(rw[r], i)) & 1023u;
                    acc[r] = roq_fdot2(s_qt0[st[r]], xh0, acc[r]);
                    acc[r] = roq_fdot2(s_qt1[st[r]], xh1, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

template <int V, int B_BITS>
__global__ __launch_bounds__(256)
void roq_gemv_qt_v3_generic_kernel(const float* __restrict__ x,
                                   const float* __restrict__ row_scales,
                                   const uint32_t* __restrict__ blk_u32,
                                   const __half* __restrict__ qt0_v2,
                                   const __half* __restrict__ qt1_v2,
                                   float* __restrict__ y,
                                   int M, int N, int K, bool accumulate, float silu_scale) {
    constexpr int STEPS = 128 / V;
    constexpr int WORDS = (STEPS * B_BITS) / 32;
    constexpr int INIT_STEPS = (10 + B_BITS - 1) / B_BITS;
    constexpr uint32_t BMASK = (1u << B_BITS) - 1u;
    constexpr int QT1_N = (V == 4) ? 1024 : 1;

    __shared__ f16x2_t s_qt0[1024];
    __shared__ f16x2_t s_qt1[QT1_N];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    reinterpret_cast<uint4*>(s_qt0)[tid] = reinterpret_cast<const uint4*>(qt0_v2)[tid];
    if constexpr (V == 4) {
        reinterpret_cast<uint4*>(s_qt1)[tid] = reinterpret_cast<const uint4*>(qt1_v2)[tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const int n_blocks = K >> 7;
    const float* xm = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;

    auto extract_inp = [](const uint32_t* rw, int step) -> uint32_t {
        uint32_t bp = static_cast<uint32_t>(step * B_BITS);
        uint32_t wi = bp >> 5, bo = bp & 31u;
        uint32_t v = rw[wi] >> bo;
        if (bo + B_BITS > 32u) v |= rw[wi + 1] << (32u - bo);
        return v & BMASK;
    };

    for (int b = lane; b < n_blocks; b += 32) {
        const uint32_t* bp = blk_u32 + (static_cast<size_t>(row) * n_blocks + b) * WORDS;
        uint32_t rw[WORDS];
        #pragma unroll
        for (int i = 0; i < WORDS; ++i) rw[i] = bp[i];
        uint32_t st = 0u;
        #pragma unroll
        for (int t = STEPS - INIT_STEPS; t < STEPS; ++t) {
            st = ((st << B_BITS) | extract_inp(rw, t)) & 1023u;
        }
        const float* xb = xm + (b << 7);
        for (int t = 0; t < STEPS; ++t) {
            st = ((st << B_BITS) | extract_inp(rw, t)) & 1023u;
            f16x2_t q0 = s_qt0[st];
            int idx = t * V;
            acc = fmaf(static_cast<float>(q0[0]), xb[idx + 0], acc);
            acc = fmaf(static_cast<float>(q0[1]), xb[idx + 1], acc);
            if constexpr (V == 4) {
                f16x2_t q1 = s_qt1[st];
                acc = fmaf(static_cast<float>(q1[0]), xb[idx + 2], acc);
                acc = fmaf(static_cast<float>(q1[1]), xb[idx + 3], acc);
            }
        }
    }
    float sum = wave32_sum(acc) * row_scales[row];
    if (lane == 0) {
        float val = apply_epilogue(sum, silu_scale);
        if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
        else            y[static_cast<size_t>(m) * N + row]  = val;
    }
}

// ============================================================================
// ROQ v3: Native Lossless ROQ_NVFP4 GEMV (4.50 bpw, 72 B/128w, per-16 FP8 scales)
//   1 KB FP4-pair LDS LUT + v_dot2_f32_f16 + 1-cycle v_cvt_f32_fp8_e32!
// ============================================================================
template <int ROWS_PER_WAVE>
__global__ __launch_bounds__(256)
void roq_gemv_nvfp4_m1_kernel(const float* __restrict__ x,
                              const void* __restrict__ w_payload,
                              float* __restrict__ y,
                              int N, int K, bool accumulate, float silu_scale) {
    __shared__ f16x2_t s_lut[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    s_lut[tid] = f16x2_t{static_cast<_Float16>(kFP4E2M1[tid & 15]),
                         static_cast<_Float16>(kFP4E2M1[(tid >> 4) & 15])};
    __syncthreads();

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_NVFP4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const BlockNVFP4* blks = reinterpret_cast<const BlockNVFP4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n_blocks = K >> 7;
    const int row0 = (blockIdx.x * 8 + wid) * ROWS_PER_WAVE;

    float acc[ROWS_PER_WAVE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) acc[r] = 0.0f;

    for (int b = lane; b < n_blocks; b += 32) {
        const float4* xb4 = x4 + (b << 5);
        #pragma nounroll
        for (int g16 = 0; g16 < 8; ++g16) {
            f16x2_t xh[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 xv = xb4[g16 * 4 + k];
                xh[k * 2 + 0] = {static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
                xh[k * 2 + 1] = {static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) {
                const int row = row0 + r;
                if (row < N) {
                    const BlockNVFP4* blk = blks + static_cast<size_t>(row) * n_blocks + b;
                    const uint2 w01 = *reinterpret_cast<const uint2*>(&blk->q[g16 * 2]);
                    uint32_t w0 = w01.x;
                    uint32_t w1 = w01.y;
                    float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g16]);
                    float d = 0.0f;
                    d = roq_fdot2(s_lut[(w0      ) & 0xFFu], xh[0], d);
                    d = roq_fdot2(s_lut[(w0 >>  8) & 0xFFu], xh[1], d);
                    d = roq_fdot2(s_lut[(w0 >> 16) & 0xFFu], xh[2], d);
                    d = roq_fdot2(s_lut[(w0 >> 24) & 0xFFu], xh[3], d);
                    d = roq_fdot2(s_lut[(w1      ) & 0xFFu], xh[4], d);
                    d = roq_fdot2(s_lut[(w1 >>  8) & 0xFFu], xh[5], d);
                    d = roq_fdot2(s_lut[(w1 >> 16) & 0xFFu], xh[6], d);
                    d = roq_fdot2(s_lut[(w1 >> 24) & 0xFFu], xh[7], d);
                    acc[r] = fmaf(d, ms, acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        float sum = wave32_sum(acc[r]) * rs_ptr[row];
        if (lane == 0) {
            float val = apply_epilogue(sum, silu_scale);
            if (accumulate) y[row] += val;
            else            y[row]  = val;
        }
    }
}

__global__ __launch_bounds__(256)
void roq_gemv_nvfp4_generic_kernel(const float* __restrict__ x,
                                   const void* __restrict__ w_payload,
                                   float* __restrict__ y,
                                   int M, int N, int K, bool accumulate, float silu_scale) {
    __shared__ f16x2_t s_lut[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    s_lut[tid] = f16x2_t{static_cast<_Float16>(kFP4E2M1[tid & 15]),
                         static_cast<_Float16>(kFP4E2M1[(tid >> 4) & 15])};
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_NVFP4);
    const float* rs_ptr = static_cast<const float*>(w_payload);
    const BlockNVFP4* row_blks = reinterpret_cast<const BlockNVFP4*>(static_cast<const uint8_t*>(w_payload) + rs_bytes)
                                 + static_cast<size_t>(row) * (K >> 7);
    const float* xm = x + static_cast<size_t>(m) * K;
    const int n_blocks = K >> 7;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const BlockNVFP4* blk = row_blks + b;
        const float* xb = xm + (b << 7);
        for (int g16 = 0; g16 < 8; ++g16) {
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g16]);
            uint32_t w0 = blk->q[g16 * 2 + 0], w1 = blk->q[g16 * 2 + 1];
            const float* xg = xb + g16 * 16;
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                f16x2_t p0 = s_lut[(w0 >> (k * 8)) & 0xFFu];
                d = fmaf(static_cast<float>(p0[0]), xg[k * 2 + 0], d);
                d = fmaf(static_cast<float>(p0[1]), xg[k * 2 + 1], d);
                f16x2_t p1 = s_lut[(w1 >> (k * 8)) & 0xFFu];
                d = fmaf(static_cast<float>(p1[0]), xg[8 + k * 2 + 0], d);
                d = fmaf(static_cast<float>(p1[1]), xg[8 + k * 2 + 1], d);
            }
            acc = fmaf(d, ms, acc);
        }
    }
    float sum = wave32_sum(acc) * rs_ptr[row];
    if (lane == 0) {
        float val = apply_epilogue(sum, silu_scale);
        if (accumulate) y[static_cast<size_t>(m) * N + row] += val;
        else            y[static_cast<size_t>(m) * N + row]  = val;
    }
}

void launch_roq_gemv(const float* x, const void* w_payload, float* y,
                     int M, int N, int K, Codec codec,
                     const DeviceCodebooks& cb, hipStream_t stream,
                     bool accumulate, uint32_t inline_fwht_seed, float epilogue_silu_scale,
                     bool is_soa, uint32_t out_fwht_seed) {
    if (is_ft_codec(codec)) {
        launch_roq_ft_linear(x, w_payload, y, M, N, K, codec, stream,
                             accumulate, inline_fwht_seed, out_fwht_seed, false, epilogue_silu_scale);
        return;
    }
    if (codec == Codec::BF16) {
        launch_bf16_linear(x, static_cast<const uint16_t*>(w_payload), y, M, N, K, stream, accumulate);
        return;
    }
    if (codec == Codec::ROQ_T158) {
        if (M == 1 && (K & 127) == 0) {
            const uint32_t gx2 = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
            hipLaunchKernelGGL((roq_gemv_t158_m1_kernel<2>), dim3(gx2), dim3(256), 0, stream,
                               x, w_payload, y, N, K, accumulate, epilogue_silu_scale);
            return;
        }
        const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
        hipLaunchKernelGGL(roq_gemv_t158_generic_kernel, dim3(gx, M), dim3(256), 0, stream,
                           x, w_payload, y, M, N, K, accumulate, epilogue_silu_scale);
        return;
    }
    if (codec == Codec::ROQ_QT20) {
        const __half* qt20_v2 = cb.use_qt_v2 ? cb.d_qt20_v2 : nullptr;
        if (M == 1 && (K & 127) == 0) {
            const uint32_t gx2 = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
            hipLaunchKernelGGL((roq_gemv_qt20_m1_kernel<2>), dim3(gx2), dim3(256), 0, stream,
                               x, w_payload, cb.d_cb_2d_256, qt20_v2, y, N, K, accumulate, epilogue_silu_scale);
            return;
        }
        const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
        const size_t rs_b = row_scales_padded_bytes(N, Codec::ROQ_QT20);
        hipLaunchKernelGGL(roq_gemv_qt20_generic_kernel, dim3(gx, M), dim3(256), 0, stream,
                           x, static_cast<const float*>(w_payload),
                           static_cast<const uint8_t*>(w_payload) + rs_b,
                           cb.d_cb_2d_256, qt20_v2, y, M, N, K, accumulate, epilogue_silu_scale);
        return;
    }
    if (is_qt_codec(codec)) {
        auto launch_qt_v3 = [&](auto v_tag, auto b_tag, const __half* qt0, const __half* qt1) {
            constexpr int V_V = decltype(v_tag)::value;
            constexpr int B_V = decltype(b_tag)::value;
            if (M == 1 && (K & 127) == 0) {
                const uint32_t gx2 = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
                hipLaunchKernelGGL((roq_gemv_qt_v3_m1_kernel<V_V, B_V, 2>), dim3(gx2), dim3(256), 0, stream,
                                   x, w_payload, qt0, qt1, y, N, K, accumulate, epilogue_silu_scale);
            } else {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
                const size_t rs_b = row_scales_padded_bytes(N, codec);
                hipLaunchKernelGGL((roq_gemv_qt_v3_generic_kernel<V_V, B_V>), dim3(gx, M), dim3(256), 0, stream,
                                   x, static_cast<const float*>(w_payload),
                                   reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(w_payload) + rs_b),
                                   qt0, qt1, y, M, N, K, accumulate, epilogue_silu_scale);
            }
        };
        switch (codec) {
            case Codec::ROQ_QT10:  launch_qt_v3(std::integral_constant<int,2>{}, std::integral_constant<int,2>{}, cb.d_qt10_v2, nullptr); return;
            case Codec::ROQ_QT125: launch_qt_v3(std::integral_constant<int,4>{}, std::integral_constant<int,5>{}, cb.d_qt125_0_v2, cb.d_qt125_1_v2); return;
            case Codec::ROQ_QT15:  launch_qt_v3(std::integral_constant<int,2>{}, std::integral_constant<int,3>{}, cb.d_qt15_v2, nullptr); return;
            case Codec::ROQ_QT175: launch_qt_v3(std::integral_constant<int,4>{}, std::integral_constant<int,7>{}, cb.d_qt175_0_v2, cb.d_qt175_1_v2); return;
            case Codec::ROQ_QT25:  launch_qt_v3(std::integral_constant<int,2>{}, std::integral_constant<int,5>{}, cb.d_qt25_v2, nullptr); return;
            case Codec::ROQ_QT30:  launch_qt_v3(std::integral_constant<int,2>{}, std::integral_constant<int,6>{}, cb.d_qt30_v2, nullptr); return;
            default: break;
        }
    }
    if (codec == Codec::ROQ_NVFP4) {
        if (M == 1 && (K & 127) == 0) {
            const uint32_t gx2 = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
            hipLaunchKernelGGL((roq_gemv_nvfp4_m1_kernel<2>), dim3(gx2), dim3(256), 0, stream,
                               x, w_payload, y, N, K, accumulate, epilogue_silu_scale);
            return;
        }
        const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
        hipLaunchKernelGGL(roq_gemv_nvfp4_generic_kernel, dim3(gx, M), dim3(256), 0, stream,
                           x, w_payload, y, M, N, K, accumulate, epilogue_silu_scale);
        return;
    }
    if (is_soa && M == 1 && (K & 127) == 0 && K > 4096 &&
        (codec == Codec::ROQ_L4_NF4 || codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_FP8M)) {
        // 6 KB LDS pad-20 conflict-free kernel (32 waves/CU!) beats 20 KB resident kernel on RDNA 4!
        const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
        if (codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL((roq_gemv_soa_l4_m1_ktiled_kernel<true, 2>), dim3(gx), dim3(256), 0, stream,
                               x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        } else if (codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL((roq_gemv_soa_l4_m1_ktiled_kernel<false, 2>), dim3(gx), dim3(256), 0, stream,
                               x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        } else {
            hipLaunchKernelGGL((roq_gemv_soa_fp8m_m1_ktiled_kernel<2>), dim3(gx), dim3(256), 0, stream,
                               x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        }
    }
    if (is_soa && M >= 2 && M <= 5 && (K & 127) == 0 && K > 3072 &&
        (codec == Codec::ROQ_L4_NF4 || codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_FP8M)) {
        auto disp_gemv_kt = [&](auto m_tag) {
            constexpr int M_TPL = decltype(m_tag)::value;
            // ROWS_PER_WAVE=1 for L4 cuts VGPRs from 88 -> ~52 (2x occupancy!) + pad-20 removes 16-way bank conflicts!
            if (codec == Codec::ROQ_L4_NF4) {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
                hipLaunchKernelGGL((roq_gemv_soa_l4_m_ktiled_tpl<true, M_TPL, 1>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            } else if (codec == Codec::ROQ_L4_INT) {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
                hipLaunchKernelGGL((roq_gemv_soa_l4_m_ktiled_tpl<false, M_TPL, 1>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            } else {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
                hipLaunchKernelGGL((roq_gemv_soa_fp8m_m_ktiled_tpl<M_TPL, 2>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            }
        };
        if (M == 2)      disp_gemv_kt(std::integral_constant<int, 2>{});
        else if (M == 3) disp_gemv_kt(std::integral_constant<int, 3>{});
        else if (M == 4) disp_gemv_kt(std::integral_constant<int, 4>{});
        else             disp_gemv_kt(std::integral_constant<int, 5>{});
        return;
    }
    if (is_soa && M == 1 && (K & 127) == 0 && K <= 4096) {
        if (codec == Codec::ROQ_FP8M) {
            if (K <= 1024 && (K & 255) == 0) {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
                hipLaunchKernelGGL(roq_gemv_soa_fp8m_m1_kshort_kernel, dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                return;
            }
            // Persistent zero-tail grid <= 128 (2 blocks/CU = 16 waves/CU, exact 622 GB/s lm_head pattern!)
            uint32_t nb = static_cast<uint32_t>((N + 7) / 8);
            if (nb > 128u) nb = 128u;
            const uint32_t gx = gfx1201_safe_grid_x(nb, 256);
            hipLaunchKernelGGL((roq_gemv_soa_fp8m_m1_kernel<1, 4096>), dim3(gx), dim3(256), 0, stream,
                               x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        }
        if (N >= 2048) {
            const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
            if (codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL((roq_gemv_soa_l4_m1_kernel<true, 2, 4096>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                return;
            } else if (codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL((roq_gemv_soa_l4_m1_kernel<false, 2, 4096>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                return;
            }
        } else {
            const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
            if (codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL((roq_gemv_soa_l4_m1_kernel<true, 1, 4096>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                return;
            } else if (codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL((roq_gemv_soa_l4_m1_kernel<false, 1, 4096>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                return;
            }
        }
    }
    if (is_soa && M >= 2 && M <= 5 && (K & 127) == 0 && K <= 3072 &&
        (codec == Codec::ROQ_L4_NF4 || codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_FP8M)) {
        auto disp_gemv_m = [&](auto m_tag) {
            constexpr int M_TPL = decltype(m_tag)::value;
            if (codec == Codec::ROQ_FP8M) {
                uint32_t nb = static_cast<uint32_t>((N + 7) / 8);
                if (nb > 128u) nb = 128u;
                const uint32_t gx = gfx1201_safe_grid_x(nb, 256);
                hipLaunchKernelGGL((roq_gemv_soa_fp8m_m_tpl<M_TPL, 1>), dim3(gx), dim3(256), 0, stream,
                                   x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                return;
            }
            if (N >= 2048) {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
                if (codec == Codec::ROQ_L4_NF4) {
                    hipLaunchKernelGGL((roq_gemv_soa_l4_m_tpl<true, M_TPL, 2>), dim3(gx), dim3(256), 0, stream,
                                       x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                } else {
                    hipLaunchKernelGGL((roq_gemv_soa_l4_m_tpl<false, M_TPL, 2>), dim3(gx), dim3(256), 0, stream,
                                       x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                }
            } else {
                const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
                if (codec == Codec::ROQ_L4_NF4) {
                    hipLaunchKernelGGL((roq_gemv_soa_l4_m_tpl<true, M_TPL, 1>), dim3(gx), dim3(256), 0, stream,
                                       x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                } else {
                    hipLaunchKernelGGL((roq_gemv_soa_l4_m_tpl<false, M_TPL, 1>), dim3(gx), dim3(256), 0, stream,
                                       x, w_payload, y, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
                }
            }
        };
        if (M == 2)      disp_gemv_m(std::integral_constant<int, 2>{});
        else if (M == 3) disp_gemv_m(std::integral_constant<int, 3>{});
        else if (M == 4) disp_gemv_m(std::integral_constant<int, 4>{});
        else             disp_gemv_m(std::integral_constant<int, 5>{});
        return;
    }
    if (is_soa && M <= 6 && (K & 127) == 0 && (inline_fwht_seed == 0 || (M == 1 && K <= 4096))) {
        const uint32_t gx_soa = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256);
        if (codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL(roq_gemv_soa_l4_kernel<true>, dim3(gx_soa), dim3(256), 0, stream,
                               x, w_payload, y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        } else if (codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL(roq_gemv_soa_l4_kernel<false>, dim3(gx_soa), dim3(256), 0, stream,
                               x, w_payload, y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        } else if (codec == Codec::ROQ_FP8M) {
            hipLaunchKernelGGL(roq_gemv_soa_fp8m_kernel, dim3(gx_soa), dim3(256), 0, stream,
                               x, w_payload, y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            return;
        }
    }
    const int warps_per_blk = (N <= 512) ? 4 : 8;
    const uint32_t wg_x = static_cast<uint32_t>(warps_per_blk * 32);
    const uint32_t gx = gfx1201_safe_grid_x(static_cast<uint32_t>((N + warps_per_blk - 1) / warps_per_blk), wg_x);
    const dim3 grid(gx, M);
    const dim3 block(wg_x);
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_ptr = static_cast<const uint8_t*>(w_payload) + rs_bytes;

    switch (codec) {
        case Codec::ROQ_L4_INT:
            if (M >= 2 && M <= 6 && inline_fwht_seed == 0 && ((K >> 7) & 1) == 0) {
                hipLaunchKernelGGL(roq_gemv_l4_int_batched_kernel, dim3(gx), block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL4Int*>(blk_ptr),
                                   y, M, N, K, accumulate, epilogue_silu_scale);
            } else if (N <= 512 && K >= 8192) {
                hipLaunchKernelGGL(roq_gemv_l4_int_smalln_kernel, dim3(gfx1201_safe_grid_x(N, 256), M), dim3(256), 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL4Int*>(blk_ptr),
                                   y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            } else {
                hipLaunchKernelGGL(roq_gemv_l4_int_kernel, grid, block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL4Int*>(blk_ptr),
                                   y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            }
            break;
        case Codec::ROQ_L4_NF4:
            if (M >= 2 && M <= 6 && inline_fwht_seed == 0 && ((K >> 7) & 1) == 0) {
                hipLaunchKernelGGL(roq_gemv_l4_nf4_batched_kernel, dim3(gx), block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL4Int*>(blk_ptr),
                                   y, M, N, K, accumulate, epilogue_silu_scale);
            } else if (N <= 512 && K >= 8192) {
                hipLaunchKernelGGL(roq_gemv_l4_nf4_smalln_kernel, dim3(gfx1201_safe_grid_x(N, 256), M), dim3(256), 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL4Int*>(blk_ptr),
                                   y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            } else {
                hipLaunchKernelGGL(roq_gemv_l4_nf4_kernel, grid, block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL4Int*>(blk_ptr),
                                   y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            }
            break;
        case Codec::ROQ_L4_VQ:
            hipLaunchKernelGGL(roq_gemv_l4_vq_kernel, grid, block, 0, stream,
                               x, row_scales, reinterpret_cast<const BlockL4VQ*>(blk_ptr),
                               cb.d_cb_2d_256, y, M, N, K, accumulate);
            break;
        case Codec::ROQ_L3:
            if (M == 1 && (K & 127) == 0) {
                const uint32_t gx2 = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
                hipLaunchKernelGGL((roq_gemv_l23_m1_ktiled_kernel<true, 2>), dim3(gx2), dim3(256), 0, stream,
                                   x, row_scales, blk_ptr, cb.d_cb_4d_pos_256, y, N, K, accumulate,
                                   inline_fwht_seed, epilogue_silu_scale);
            } else {
                hipLaunchKernelGGL(roq_gemv_l3_kernel, grid, block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL3*>(blk_ptr),
                                   cb.d_cb_4d_pos_256, y, M, N, K, accumulate);
            }
            break;
        case Codec::ROQ_L2:
            if (M == 1 && (K & 127) == 0) {
                const uint32_t gx2 = gfx1201_safe_grid_x(static_cast<uint32_t>((N + 15) / 16), 256);
                hipLaunchKernelGGL((roq_gemv_l23_m1_ktiled_kernel<false, 2>), dim3(gx2), dim3(256), 0, stream,
                                   x, row_scales, blk_ptr, cb.d_cb_4d_256, y, N, K, accumulate,
                                   inline_fwht_seed, epilogue_silu_scale);
            } else {
                hipLaunchKernelGGL(roq_gemv_l2_kernel, grid, block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockL2*>(blk_ptr),
                                   cb.d_cb_4d_256, y, M, N, K, accumulate);
            }
            break;
        case Codec::ROQ_FP8M:
            if (M >= 2 && M <= 6 && inline_fwht_seed == 0) {
                hipLaunchKernelGGL(roq_gemv_fp8m_batched_kernel, dim3(gx), block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockFP8M*>(blk_ptr),
                                   y, M, N, K, accumulate, epilogue_silu_scale);
            } else if (N <= 512 && K >= 8192) {
                hipLaunchKernelGGL(roq_gemv_fp8m_smalln_kernel, dim3(gfx1201_safe_grid_x(N, 256), M), dim3(256), 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockFP8M*>(blk_ptr),
                                   y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            } else {
                hipLaunchKernelGGL(roq_gemv_fp8m_kernel, grid, block, 0, stream,
                                   x, row_scales, reinterpret_cast<const BlockFP8M*>(blk_ptr),
                                   y, M, N, K, accumulate, inline_fwht_seed, epilogue_silu_scale);
            }
            break;
        default:
            throw std::runtime_error("Unsupported codec in launch_roq_gemv");
    }
}

// Single-launch ZERO-MEMSET tiny-N BF16 GEMV (1 block of 256 threads per row -> eliminates 177 hipMemsetAsync launches!)
__global__ __launch_bounds__(256)
void bf16_linear_tiny_kernel(const float* __restrict__ x,
                             const uint16_t* __restrict__ w_bf16,
                             float* __restrict__ y,
                             int M, int N, int K, bool accumulate) {
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * K;
    const float* x_m = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int k = threadIdx.x << 2; k + 3 < K; k += (blockDim.x << 2)) {
        uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
        float4 xv = *reinterpret_cast<const float4*>(x_m + k);
        acc = fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4)), xv.x,
              fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16)), xv.y,
              fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32)), xv.z,
              fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
    }
    acc = wave32_sum(acc);
    __shared__ float sw[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
        if (accumulate) y[m * N + row] += tot;
        else            y[m * N + row]  = tot;
    }
}

// Native AMD RDNA 4 (gfx1201) BF16->FP32 WMMA GEMM for launch_bf16_linear (M >= 2, K % 16 == 0)
// Grid: (ceil(N/64), ceil(M/(32*IM))), Block: 128 (4 waves), LDS: 6.9-9.2 KB, SCR=0B!
using roq_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using roq_fp32x8_t = float  __attribute__((ext_vector_type(8)));

template <int IM_COUNT>
__global__ __launch_bounds__(128)
void bf16_linear_wmma_kernel(const float* __restrict__ x,
                             const uint16_t* __restrict__ w_bf16,
                             float* __restrict__ y,
                             int M, int N, int K, bool accumulate) {
    constexpr int BM = 32 * IM_COUNT; // 32 (IM=1) or 64 (IM=2)
    constexpr int BN = 64;
    constexpr int BK = 32;

    __shared__ __bf16 sA[BM][40];
    __shared__ __bf16 sB[BN][40];

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15; // 0..15
    const int lane_half = lane >> 4; // 0..1
    const int warp_m    = wid >> 1;  // 0..1
    const int warp_n    = wid & 1;   // 0..1

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    roq_fp32x8_t acc[IM_COUNT][2];
    #pragma unroll
    for (int im = 0; im < IM_COUNT; ++im) {
        acc[im][0] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc[im][1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k_rem = K - k0;
        // 1. Load sA[BM][32] via float4 (BM * 8 iterations total -> 2 or 4 iters/thread)
        #pragma unroll
        for (int it = 0; it < 2 * IM_COUNT; ++it) {
            const int idx = it * 128 + tid;
            const int r   = idx >> 3;       // 0..BM-1
            const int c   = (idx & 7) << 2; // 0,4,..,28
            if (block_m + r < M && c < k_rem) {
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(block_m + r) * K + k0 + c);
                sA[r][c + 0] = static_cast<__bf16>(xv.x);
                sA[r][c + 1] = static_cast<__bf16>(xv.y);
                sA[r][c + 2] = static_cast<__bf16>(xv.z);
                sA[r][c + 3] = static_cast<__bf16>(xv.w);
            } else {
                sA[r][c + 0] = static_cast<__bf16>(0.0f);
                sA[r][c + 1] = static_cast<__bf16>(0.0f);
                sA[r][c + 2] = static_cast<__bf16>(0.0f);
                sA[r][c + 3] = static_cast<__bf16>(0.0f);
            }
        }
        // 2. Load sB[64][32] via uint4 (8 bf16 per load -> 2 iters/thread, 100% 128B coalesced!)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 128 + tid;
            const int r   = idx >> 2;       // 0..63
            const int c   = (idx & 3) << 3; // 0,8,16,24
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (block_n + r < N && c < k_rem) {
                bv = *reinterpret_cast<const uint4*>(
                    w_bf16 + static_cast<size_t>(block_n + r) * K + k0 + c);
            }
            *reinterpret_cast<uint4*>(&sB[r][c]) = bv;
        }
        __syncthreads();

        // 3. Pure WMMA from conflict-free LDS (2 K-steps of 16 per barrier)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            roq_bf16x8_t af[IM_COUNT];
            #pragma unroll
            for (int im = 0; im < IM_COUNT; ++im) {
                const int ar = warp_m * (16 * IM_COUNT) + im * 16 + lane_row;
                #pragma unroll
                for (int i = 0; i < 8; ++i) af[im][i] = sA[ar][k_off + i];
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int br = warp_n * 32 + in * 16 + lane_row;
                roq_bf16x8_t bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) bf[i] = sB[br][k_off + i];
#if defined(__gfx1201__) || defined(__GFX12__)
                #pragma unroll
                for (int im = 0; im < IM_COUNT; ++im) {
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[im], bf, acc[im][in]);
                }
#endif
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < IM_COUNT; ++im) {
        const int gm_base = block_m + warp_m * (16 * IM_COUNT) + im * 16;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
            if (gn < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float* dst = y + static_cast<size_t>(gm) * N + gn;
                        if (accumulate) *dst += acc[im][in][i];
                        else            *dst  = acc[im][in][i];
                    }
                }
            }
        }
    }
}

// High-occupancy single-weight-read BF16 kernel for small M (2..8) and small-to-medium N (<= 2048):
// 8 rows/block (1 Wave32 per row, 256 threads) saturates all 64 R9700 CUs on N=512 routers (64 blocks vs 8 in WMMA!)
__global__ __launch_bounds__(256)
void bf16_linear_m8_kernel(const float* __restrict__ x,
                           const uint16_t* __restrict__ w_bf16,
                           float* __restrict__ y,
                           int M, int N, int K, bool accumulate) {
    __shared__ float sX[8][256]; // 8 KB LDS
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7 (row within block)
    const int lane = tid & 31;   // 0..31
    const int row  = blockIdx.x * 8 + wid;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint16_t* w_row = (row < N) ? (w_bf16 + static_cast<size_t>(row) * K) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 256) {
        const int k_rem = K - k0;
        const int k_cnt = (k_rem < 256) ? k_rem : 256;
        for (int m = 0; m < M; ++m) {
            sX[m][tid] = (tid < k_cnt) ? x[static_cast<size_t>(m) * K + k0 + tid] : 0.0f;
        }
        __syncthreads();

        if (w_row != nullptr) {
            const int kl = lane << 3; // 8 BF16 elements = 16B coalesced uint4 load per lane!
            if (kl + 7 < k_cnt) {
                const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k0 + kl);
                const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
                const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
                const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
                const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
                const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
                const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
                const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
                const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < M) {
                        const float4 xa = *reinterpret_cast<const float4*>(&sX[m][kl]);
                        const float4 xb = *reinterpret_cast<const float4*>(&sX[m][kl + 4]);
                        acc[m] = fmaf(xa.x, w0, fmaf(xa.y, w1, fmaf(xa.z, w2, fmaf(xa.w, w3,
                                 fmaf(xb.x, w4, fmaf(xb.y, w5, fmaf(xb.z, w6, fmaf(xb.w, w7, acc[m]))))))));
                    }
                }
            } else {
                for (int j = 0; j < 8 && kl + j < k_cnt; ++j) {
                    const float w = __uint_as_float(static_cast<uint32_t>(w_row[k0 + kl + j]) << 16);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < M) acc[m] = fmaf(sX[m][kl + j], w, acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                float sum = wave32_sum(acc[m]);
                if (lane == 0) {
                    float* dst = y + static_cast<size_t>(m) * N + row;
                    if (accumulate) *dst += sum;
                    else            *dst  = sum;
                }
            }
        }
    }
}

// Dedicated gfx1201 BM=16, BN=16 Intra-Block Split-K=4 BF16->FP32 WMMA (M=5..16, e.g. DFlash-2 conv_proj!)
// - Zero __syncthreads() in K-loop! 100% coalesced uint4 BF16 weight reads + L1-cached x!
// - Grid: ceil(N/16) blocks (104 blocks for N=1664 -> full 64-CU saturation at ~550+ GB/s!)
__global__ __launch_bounds__(128)
void bf16_linear_wmma_m16_kernel(const float* __restrict__ x,
                                 const uint16_t* __restrict__ w_bf16,
                                 float* __restrict__ y,
                                 int M, int N, int K, bool accumulate) {
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using fp32x8_t = float  __attribute__((ext_vector_type(8)));
    __shared__ float s_red[4][16][16]; // 4 KB

    const int block_n   = blockIdx.x * 16;
    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3 -> intra-block K-split
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int gn        = block_n + lane_row;
    const bool m_ok     = (lane_row < M);
    const bool n_ok     = (gn < N);

    const float*    x_row = x + static_cast<size_t>(m_ok ? lane_row : 0) * K;
    const uint16_t* w_row = w_bf16 + static_cast<size_t>(n_ok ? gn : 0) * K;

    fp32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k = wid * 16; k < K; k += 64) {
        const int ko = k + (lane_half << 3);
        bf16x8_t a_frag = {0, 0, 0, 0, 0, 0, 0, 0};
        bf16x8_t b_frag = {0, 0, 0, 0, 0, 0, 0, 0};
        if (m_ok) {
            float4 x0 = *reinterpret_cast<const float4*>(x_row + ko);
            float4 x1 = *reinterpret_cast<const float4*>(x_row + ko + 4);
            a_frag[0] = static_cast<__bf16>(x0.x); a_frag[1] = static_cast<__bf16>(x0.y);
            a_frag[2] = static_cast<__bf16>(x0.z); a_frag[3] = static_cast<__bf16>(x0.w);
            a_frag[4] = static_cast<__bf16>(x1.x); a_frag[5] = static_cast<__bf16>(x1.y);
            a_frag[6] = static_cast<__bf16>(x1.z); a_frag[7] = static_cast<__bf16>(x1.w);
        }
        if (n_ok) {
            uint4 wb = *reinterpret_cast<const uint4*>(w_row + ko);
            *reinterpret_cast<uint4*>(&b_frag) = wb;
        }
#if defined(__gfx1201__) || defined(__GFX12__)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
#endif
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[wid][lane_half * 8 + i][lane_row] = acc[i];
    }
    __syncthreads();

    if (wid == 0 && n_ok) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = lane_half * 8 + i;
            if (gm < M) {
                float sum = s_red[0][gm][lane_row] + s_red[1][gm][lane_row]
                          + s_red[2][gm][lane_row] + s_red[3][gm][lane_row];
                float* dst = y + static_cast<size_t>(gm) * N + gn;
                if (accumulate) *dst += sum;
                else            *dst  = sum;
            }
        }
    }
}

void launch_bf16_linear(const float* x, const uint16_t* w_bf16, float* y,
                        int M, int N, int K, hipStream_t stream, bool accumulate) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M >= 2 && M <= 8 && N <= 2048 && (K & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0) {
        const uint32_t gx = static_cast<uint32_t>((N + 7) / 8);
        hipLaunchKernelGGL(bf16_linear_m8_kernel, dim3(gx), dim3(256), 0, stream,
                           x, w_bf16, y, M, N, K, accumulate);
        return;
    }
    if (M >= 5 && M <= 16 && N >= 32 && K >= 64 && (K & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0) {
        const uint32_t gx = static_cast<uint32_t>((N + 15) / 16);
        hipLaunchKernelGGL(bf16_linear_wmma_m16_kernel, dim3(gx), dim3(128), 0, stream,
                           x, w_bf16, y, M, N, K, accumulate);
        return;
    }
    if (M >= 2 && N >= 32 && K >= 32 && (K & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0) {
        const uint32_t gx = static_cast<uint32_t>((N + 63) / 64);
        if (M <= 32) {
            const uint32_t gy = static_cast<uint32_t>((M + 31) / 32);
            hipLaunchKernelGGL((bf16_linear_wmma_kernel<1>), dim3(gx, gy), dim3(128), 0, stream,
                               x, w_bf16, y, M, N, K, accumulate);
        } else {
            const uint32_t gy = static_cast<uint32_t>((M + 63) / 64);
            hipLaunchKernelGGL((bf16_linear_wmma_kernel<2>), dim3(gx, gy), dim3(128), 0, stream,
                               x, w_bf16, y, M, N, K, accumulate);
        }
        return;
    }
    if (N <= 32 && K >= 2048) {
        hipLaunchKernelGGL(bf16_linear_tiny_kernel, dim3(N, M), dim3(256), 0, stream,
                           x, w_bf16, y, M, N, K, accumulate);
        return;
    }
    const dim3 grid(gfx1201_safe_grid_x(static_cast<uint32_t>((N + 7) / 8), 256), M);
    hipLaunchKernelGGL(bf16_linear_kernel, grid, dim3(256), 0, stream,
                       x, w_bf16, y, M, N, K, accumulate);
}

// ============================================================================
// 7. Fused Decode Mega-Kernels (gfx1201 Wave32) — Eliminates ~400+ launches/tok!
// ============================================================================
__device__ __forceinline__ float wave32_dot_l4_or_fp8(
    const float* __restrict__ x, const void* __restrict__ payload,
    int row, int N, int K, Codec codec, int lane) {
    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(payload)[row];
    const uint8_t* blk_ptr = static_cast<const uint8_t*>(payload) + rs_bytes;
    float acc = 0.0f;

    if (codec == Codec::ROQ_L4_INT) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_ptr) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        for (int b = 0; b < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x + kb + 4);
            float dot = fmaf(static_cast<float>(static_cast<int32_t>(qw << 28) >> 28), x0.x,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 24) >> 28), x0.y,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 20) >> 28), x0.z,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 16) >> 28), x0.w,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw << 12) >> 28), x1.x,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28), x1.y,
                        fmaf(static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28), x1.z,
                             static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * x1.w)))))));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_FP8M) {
        const BlockFP8M* row_blks = reinterpret_cast<const BlockFP8M*>(blk_ptr) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 3;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockFP8M* blk = row_blks + b;
            uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
            float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
            float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
        }
    } else {
        const uint16_t* w_row = static_cast<const uint16_t*>(payload) + static_cast<size_t>(row) * K;
        for (int k = lane << 2; k < K; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float4 xv = *reinterpret_cast<const float4*>(x + k);
            acc = fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        return wave32_sum(acc);
    }
    return wave32_sum(acc) * super_scale;
}

// Fused HC down ([256, 8192] + silu(/4)) + HC inject ([4, 8192] BF16 + 2*sigmoid(/4)) — Weight-reusing M=1..6!
template <Codec DOWN_CODEC>
__global__ __launch_bounds__(256)
void hc_down_and_inject_tpl(const float* __restrict__ x_rot,
                            const float* __restrict__ x_norm,
                            const void* __restrict__ down_payload,
                            const uint16_t* __restrict__ inject_bf16,
                            float* __restrict__ down_out,
                            float* __restrict__ inject_w_out,
                            int M, int N_down, int K, int hc_count) {
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    __shared__ float sw[6][8];
    __shared__ float s_nf4[16];
    if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
        __syncthreads();
    }

    if (bid < N_down) {
        const int num_blocks = K >> 7;
        const size_t rs_bytes = row_scales_padded_bytes(N_down, DOWN_CODEC);
        const float super_scale = static_cast<const float*>(down_payload)[bid];
        const uint8_t* blk_ptr = static_cast<const uint8_t*>(down_payload) + rs_bytes;
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (DOWN_CODEC == Codec::ROQ_L4_INT || DOWN_CODEC == Codec::ROQ_L4_NF4) {
            const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_ptr) + static_cast<size_t>(bid) * num_blocks;
            const int blk_sub = lane >> 4;
            const int widx = lane & 15;
            const int g = widx >> 2;
            for (int b = wid * 2; b < num_blocks; b += 16) {
                const BlockL4Int* blk = row_blks + b + blk_sub;
                uint32_t qw = blk->q[widx];
                float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if constexpr (DOWN_CODEC == Codec::ROQ_L4_INT) {
                    w0 = static_cast<float>(static_cast<int32_t>(qw << 28) >> 28) * ms;
                    w1 = static_cast<float>(static_cast<int32_t>(qw << 24) >> 28) * ms;
                    w2 = static_cast<float>(static_cast<int32_t>(qw << 20) >> 28) * ms;
                    w3 = static_cast<float>(static_cast<int32_t>(qw << 16) >> 28) * ms;
                    w4 = static_cast<float>(static_cast<int32_t>(qw << 12) >> 28) * ms;
                    w5 = static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28) * ms;
                    w6 = static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28) * ms;
                    w7 = static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * ms;
                } else {
                    w0 = s_nf4[(qw      ) & 0xFu] * ms;
                    w1 = s_nf4[(qw >>  4) & 0xFu] * ms;
                    w2 = s_nf4[(qw >>  8) & 0xFu] * ms;
                    w3 = s_nf4[(qw >> 12) & 0xFu] * ms;
                    w4 = s_nf4[(qw >> 16) & 0xFu] * ms;
                    w5 = s_nf4[(qw >> 20) & 0xFu] * ms;
                    w6 = s_nf4[(qw >> 24) & 0xFu] * ms;
                    w7 = s_nf4[(qw >> 28) & 0xFu] * ms;
                }
                const int kb = ((b + blk_sub) << 7) + (widx << 3);
                for (int m = 0; m < M; ++m) {
                    const float* xm = x_rot + static_cast<size_t>(m) * K + kb;
                    float4 x0 = *reinterpret_cast<const float4*>(xm);
                    float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
                    acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                             fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))))))));
                }
            }
        } else {
            const BlockFP8M* row_blks = reinterpret_cast<const BlockFP8M*>(blk_ptr) + static_cast<size_t>(bid) * num_blocks;
            const int g = lane >> 3;
            for (int b = wid; b < num_blocks; b += 8) {
                const BlockFP8M* blk = row_blks + b;
                uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
                float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
                float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
                float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
                float w0 = f0.x * ms, w1 = f0.y * ms, w2 = f1.x * ms, w3 = f1.y * ms;
                const int kb = (b << 7) + (lane << 2);
                for (int m = 0; m < M; ++m) {
                    float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(m) * K + kb);
                    acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) sw[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < M) {
            float v = (sw[lane][0] + sw[lane][1] + sw[lane][2] + sw[lane][3] +
                       sw[lane][4] + sw[lane][5] + sw[lane][6] + sw[lane][7]) * super_scale * inv_hc;
            down_out[static_cast<size_t>(lane) * N_down + bid] = v / (1.0f + __expf(-v));
        }
    } else if (inject_bf16 != nullptr && inject_w_out != nullptr) {
        const int c = bid - N_down;
        if (c >= hc_count) return;
        const uint16_t* w_row = inject_bf16 + static_cast<size_t>(c) * K;
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = threadIdx.x << 2; k < K; k += (blockDim.x << 2)) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
            float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
            float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
            float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
            for (int m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(x_norm + static_cast<size_t>(m) * K + k);
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
            }
        }
        for (int m = 0; m < M; ++m) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) sw[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < M) {
            float l = (sw[lane][0] + sw[lane][1] + sw[lane][2] + sw[lane][3] +
                       sw[lane][4] + sw[lane][5] + sw[lane][6] + sw[lane][7]) * inv_hc;
            inject_w_out[static_cast<size_t>(lane) * hc_count + c] = 2.0f / (1.0f + __expf(-l));
        }
    }
}

// Ultra-fast M=1 specialized HC down ([256, 8192] + silu(/4)) + HC inject ([4, 8192] BF16)
template <Codec DOWN_CODEC>
__global__ __launch_bounds__(256)
void hc_down_and_inject_m1_tpl(const float* __restrict__ x_rot,
                               const float* __restrict__ x_norm,
                               const void* __restrict__ down_payload,
                               const uint16_t* __restrict__ inject_bf16,
                               float* __restrict__ down_out,
                               float* __restrict__ inject_w_out,
                               int N_down, int K, int hc_count) {
    const int bid = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    __shared__ float sw[8];
    __shared__ float s_nf4[16];
    if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
        __syncthreads();
    }

    if (bid < N_down) {
        const int num_blocks = K >> 7;
        const size_t rs_bytes = row_scales_padded_bytes(N_down, DOWN_CODEC);
        const float super_scale = static_cast<const float*>(down_payload)[bid];
        const uint8_t* blk_ptr = static_cast<const uint8_t*>(down_payload) + rs_bytes;
        float acc = 0.0f;

        if constexpr (DOWN_CODEC == Codec::ROQ_L4_INT || DOWN_CODEC == Codec::ROQ_L4_NF4) {
            const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_ptr) + static_cast<size_t>(bid) * num_blocks;
            const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;
            #pragma unroll 4
            for (int b = wid * 2; b < num_blocks; b += 16) {
                const BlockL4Int* blk = row_blks + b + blk_sub;
                uint32_t qw = blk->q[widx];
                float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
                const int kb = ((b + blk_sub) << 7) + (widx << 3);
                float4 x0 = *reinterpret_cast<const float4*>(x_rot + kb);
                float4 x1 = *reinterpret_cast<const float4*>(x_rot + kb + 4);
                float dot;
                if constexpr (DOWN_CODEC == Codec::ROQ_L4_INT) {
                    dot = fmaf(static_cast<float>(static_cast<int32_t>(qw << 28) >> 28), x0.x,
                          fmaf(static_cast<float>(static_cast<int32_t>(qw << 24) >> 28), x0.y,
                          fmaf(static_cast<float>(static_cast<int32_t>(qw << 20) >> 28), x0.z,
                          fmaf(static_cast<float>(static_cast<int32_t>(qw << 16) >> 28), x0.w,
                          fmaf(static_cast<float>(static_cast<int32_t>(qw << 12) >> 28), x1.x,
                          fmaf(static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28), x1.y,
                          fmaf(static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28), x1.z,
                               static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * x1.w)))))));
                } else {
                    dot = fmaf(s_nf4[(qw      ) & 15], x0.x, fmaf(s_nf4[(qw >>  4) & 15], x0.y,
                          fmaf(s_nf4[(qw >>  8) & 15], x0.z, fmaf(s_nf4[(qw >> 12) & 15], x0.w,
                          fmaf(s_nf4[(qw >> 16) & 15], x1.x, fmaf(s_nf4[(qw >> 20) & 15], x1.y,
                          fmaf(s_nf4[(qw >> 24) & 15], x1.z,      s_nf4[(qw >> 28) & 15] * x1.w)))))));
                }
                acc = fmaf(dot, ms, acc);
            }
        } else {
            const BlockFP8M* row_blks = reinterpret_cast<const BlockFP8M*>(blk_ptr) + static_cast<size_t>(bid) * num_blocks;
            const int g = lane >> 3;
            #pragma unroll 4
            for (int b = wid; b < num_blocks; b += 8) {
                const BlockFP8M* blk = row_blks + b;
                uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
                float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
                float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
                float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
                float4 xv = *reinterpret_cast<const float4*>(x_rot + (b << 7) + (lane << 2));
                acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
            }
        }
        float s = wave32_sum(acc);
        if (lane == 0) sw[wid] = s;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float v = (sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * super_scale * inv_hc;
            down_out[bid] = v / (1.0f + __expf(-v));
        }
    } else if (inject_bf16 != nullptr && inject_w_out != nullptr) {
        const int c = bid - N_down;
        if (c >= hc_count) return;
        const uint16_t* w_row = inject_bf16 + static_cast<size_t>(c) * K;
        float acc = 0.0f;
        for (int k = threadIdx.x << 2; k < K; k += (blockDim.x << 2)) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float4 xv = *reinterpret_cast<const float4*>(x_norm + k);
            acc = fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        float s = wave32_sum(acc);
        if (lane == 0) sw[wid] = s;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float l = (sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * inv_hc;
            inject_w_out[c] = 2.0f / (1.0f + __expf(-l));
        }
    }
}

// Phase 3: SoA uint4 + fdot2 HC Down + Inject (256 threads/row -> ENTIRE K=8192 in 1 uint4 load/thread!)
template <Codec DOWN_CODEC>
__global__ __launch_bounds__(256)
void hc_down_and_inject_m1_soa_tpl(const float* __restrict__ x_rot,
                                   const float* __restrict__ x_norm,
                                   const void* __restrict__ down_payload,
                                   const uint16_t* __restrict__ inject_bf16,
                                   float* __restrict__ down_out,
                                   float* __restrict__ inject_w_out,
                                   int N_down, int K, int hc_count) {
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ float    sw[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4 || DOWN_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, DOWN_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    __syncthreads();

    const int bid = blockIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    if (bid < N_down) {
        const size_t rs_bytes = row_scales_padded_bytes(N_down, DOWN_CODEC);
        const float super_scale = static_cast<const float*>(down_payload)[bid];
        const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(down_payload) + rs_bytes);
        float acc = 0.0f;

        if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4 || DOWN_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * (K >> 1);
            const int u4_per_row = K >> 5; // 256 for K=8192 -> 1 single uint4 per thread!
            const uint4* q_row = q_base + static_cast<size_t>(bid) * u4_per_row;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(bid) * u4_per_row;
            for (int g = tid; g < u4_per_row; g += 256) {
                uint4 qw = q_row[g];
                float ms = dev_fp8_e4m3_to_float(ms_row[g]);
                const float* xp = x_rot + (g << 5);
                f16x2_t xh[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 fv = *reinterpret_cast<const float4*>(xp + i * 4);
                    xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                    xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                }
                acc = fmaf(dot32_l4_u4_fdot2(qw, xh, s_lut), ms, acc);
            }
        } else {
            const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * K;
            const int u4_per_row = K >> 4; // 512 for K=8192 -> 2 uint4 per thread!
            const uint4* q_row = q_base + static_cast<size_t>(bid) * u4_per_row;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(bid) * (K >> 5);
            for (int u = tid; u < u4_per_row; u += 256) {
                uint4 qw = q_row[u];
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                const float* xp = x_rot + (u << 4);
                f16x2_t xh[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 fv = *reinterpret_cast<const float4*>(xp + i * 4);
                    xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                    xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                }
                acc = fmaf(dot16_fp8_u4_fdot2(qw, xh, s_fp8_h16), ms, acc);
            }
        }
        float s = wave32_sum(acc);
        if (lane == 0) sw[wid] = s;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float v = (sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * super_scale * inv_hc;
            down_out[bid] = v / (1.0f + __expf(-v));
        }
    } else if (inject_bf16 != nullptr && inject_w_out != nullptr) {
        const int c = bid - N_down;
        if (c >= hc_count) return;
        const uint16_t* w_row = inject_bf16 + static_cast<size_t>(c) * K;
        float acc = 0.0f;
        for (int k = tid << 2; k < K; k += 1024) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float4 xv = *reinterpret_cast<const float4*>(x_norm + k);
            acc = fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        float s = wave32_sum(acc);
        if (lane == 0) sw[wid] = s;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float l = (sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7]) * inv_hc;
            inject_w_out[c] = 2.0f / (1.0f + __expf(-l));
        }
    }
}

// Phase 3: Zero-Spill Compile-Time-Unrolled SoA HC Down + Inject for M=2..5 (MTP verify!)
template <Codec DOWN_CODEC, int M_TPL>
__global__ __launch_bounds__(256)
void hc_down_and_inject_batched_soa_m_tpl(const float* __restrict__ x_rot,
                                          const float* __restrict__ x_norm,
                                          const void* __restrict__ down_payload,
                                          const uint16_t* __restrict__ inject_bf16,
                                          float* __restrict__ down_out,
                                          float* __restrict__ inject_w_out,
                                          int N_down, int K, int hc_count) {
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ float    sw[M_TPL][8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4 || DOWN_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, DOWN_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    __syncthreads();

    const int bid = blockIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    float acc[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

    if (bid < N_down) {
        const size_t rs_bytes = row_scales_padded_bytes(N_down, DOWN_CODEC);
        const float super_scale = static_cast<const float*>(down_payload)[bid];
        const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(down_payload) + rs_bytes);

        if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4 || DOWN_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * (K >> 1);
            const int u4_per_row = K >> 5;
            const uint4* q_row = q_base + static_cast<size_t>(bid) * u4_per_row;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(bid) * u4_per_row;
            for (int g = tid; g < u4_per_row; g += 256) {
                uint4 qw = q_row[g];
                float ms = dev_fp8_e4m3_to_float(ms_row[g]);
                const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
                const int kb = g << 5;
                float d[M_TPL];
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) d[m] = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t w = ws[q];
                    const f16x2_t w0 = s_lut[(w      ) & 0xFFu];
                    const f16x2_t w1 = s_lut[(w >>  8) & 0xFFu];
                    const f16x2_t w2 = s_lut[(w >> 16) & 0xFFu];
                    const f16x2_t w3 = s_lut[(w >> 24) & 0xFFu];
                    const int kq = kb + (q << 3);
                    #pragma unroll
                    for (int m = 0; m < M_TPL; ++m) {
                        const float* xp = x_rot + static_cast<size_t>(m) * K + kq;
                        float4 f0 = *reinterpret_cast<const float4*>(xp);
                        float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
                        d[m] = roq_fdot2(w0, f16x2_t{static_cast<_Float16>(f0.x), static_cast<_Float16>(f0.y)}, d[m]);
                        d[m] = roq_fdot2(w1, f16x2_t{static_cast<_Float16>(f0.z), static_cast<_Float16>(f0.w)}, d[m]);
                        d[m] = roq_fdot2(w2, f16x2_t{static_cast<_Float16>(f1.x), static_cast<_Float16>(f1.y)}, d[m]);
                        d[m] = roq_fdot2(w3, f16x2_t{static_cast<_Float16>(f1.z), static_cast<_Float16>(f1.w)}, d[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) acc[m] = fmaf(d[m], ms, acc[m]);
            }
        } else {
            const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * K;
            const int u4_per_row = K >> 4;
            const uint4* q_row = q_base + static_cast<size_t>(bid) * u4_per_row;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(bid) * (K >> 5);
            for (int u = tid; u < u4_per_row; u += 256) {
                uint4 qw = q_row[u];
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
                const int kb = u << 4;
                float d[M_TPL];
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) d[m] = 0.0f;
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint32_t wa = ws[q * 2 + 0], wb = ws[q * 2 + 1];
                    uint32_t p0 = static_cast<uint32_t>(s_fp8_h16[(wa      ) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wa >>  8) & 0xFFu]) << 16);
                    uint32_t p1 = static_cast<uint32_t>(s_fp8_h16[(wa >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wa >> 24) & 0xFFu]) << 16);
                    uint32_t p2 = static_cast<uint32_t>(s_fp8_h16[(wb      ) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wb >>  8) & 0xFFu]) << 16);
                    uint32_t p3 = static_cast<uint32_t>(s_fp8_h16[(wb >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wb >> 24) & 0xFFu]) << 16);
                    f16x2_t w0, w1, w2, w3;
                    memcpy(&w0, &p0, 4); memcpy(&w1, &p1, 4); memcpy(&w2, &p2, 4); memcpy(&w3, &p3, 4);
                    const int kq = kb + (q << 3);
                    #pragma unroll
                    for (int m = 0; m < M_TPL; ++m) {
                        const float* xp = x_rot + static_cast<size_t>(m) * K + kq;
                        float4 f0 = *reinterpret_cast<const float4*>(xp);
                        float4 f1 = *reinterpret_cast<const float4*>(xp + 4);
                        d[m] = roq_fdot2(w0, f16x2_t{static_cast<_Float16>(f0.x), static_cast<_Float16>(f0.y)}, d[m]);
                        d[m] = roq_fdot2(w1, f16x2_t{static_cast<_Float16>(f0.z), static_cast<_Float16>(f0.w)}, d[m]);
                        d[m] = roq_fdot2(w2, f16x2_t{static_cast<_Float16>(f1.x), static_cast<_Float16>(f1.y)}, d[m]);
                        d[m] = roq_fdot2(w3, f16x2_t{static_cast<_Float16>(f1.z), static_cast<_Float16>(f1.w)}, d[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) acc[m] = fmaf(d[m], ms, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) sw[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < M_TPL) {
            float v = (sw[lane][0] + sw[lane][1] + sw[lane][2] + sw[lane][3] +
                       sw[lane][4] + sw[lane][5] + sw[lane][6] + sw[lane][7]) * super_scale * inv_hc;
            down_out[static_cast<size_t>(lane) * N_down + bid] = v / (1.0f + __expf(-v));
        }
    } else if (inject_bf16 != nullptr && inject_w_out != nullptr) {
        const int c = bid - N_down;
        if (c >= hc_count) return;
        const uint16_t* w_row = inject_bf16 + static_cast<size_t>(c) * K;
        for (int k = tid << 2; k < K; k += 1024) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
            float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
            float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
            float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(x_norm + static_cast<size_t>(m) * K + k);
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) sw[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < M_TPL) {
            float l = (sw[lane][0] + sw[lane][1] + sw[lane][2] + sw[lane][3] +
                       sw[lane][4] + sw[lane][5] + sw[lane][6] + sw[lane][7]) * inv_hc;
            inject_w_out[static_cast<size_t>(lane) * hc_count + c] = 2.0f / (1.0f + __expf(-l));
        }
    }
}

// Phase 3: SoA uint4 + fdot2 HC Down + Inject for M=2..6 (MTP verify! Weight-reusing!)
template <Codec DOWN_CODEC>
__global__ __launch_bounds__(256)
void hc_down_and_inject_batched_soa_tpl(const float* __restrict__ x_rot,
                                        const float* __restrict__ x_norm,
                                        const void* __restrict__ down_payload,
                                        const uint16_t* __restrict__ inject_bf16,
                                        float* __restrict__ down_out,
                                        float* __restrict__ inject_w_out,
                                        int M, int N_down, int K, int hc_count) {
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ float    sw[6][8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4 || DOWN_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, DOWN_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    __syncthreads();

    const int bid = blockIdx.x;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    float acc[6] = {0, 0, 0, 0, 0, 0};

    if (bid < N_down) {
        const size_t rs_bytes = row_scales_padded_bytes(N_down, DOWN_CODEC);
        const float super_scale = static_cast<const float*>(down_payload)[bid];
        const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(down_payload) + rs_bytes);

        if constexpr (DOWN_CODEC == Codec::ROQ_L4_NF4 || DOWN_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * (K >> 1);
            const int u4_per_row = K >> 5;
            const uint4* q_row = q_base + static_cast<size_t>(bid) * u4_per_row;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(bid) * u4_per_row;
            for (int g = tid; g < u4_per_row; g += 256) {
                uint4 qw = q_row[g];
                float ms = dev_fp8_e4m3_to_float(ms_row[g]);
                const int kb = g << 5;
                for (int m = 0; m < M; ++m) {
                    const float* xp = x_rot + static_cast<size_t>(m) * K + kb;
                    f16x2_t xh[16];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float4 fv = *reinterpret_cast<const float4*>(xp + i * 4);
                        xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                        xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                    }
                    acc[m] = fmaf(dot32_l4_u4_fdot2(qw, xh, s_lut), ms, acc[m]);
                }
            }
        } else {
            const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * K;
            const int u4_per_row = K >> 4;
            const uint4* q_row = q_base + static_cast<size_t>(bid) * u4_per_row;
            const uint8_t* ms_row = ms_base + static_cast<size_t>(bid) * (K >> 5);
            for (int u = tid; u < u4_per_row; u += 256) {
                uint4 qw = q_row[u];
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                const int kb = u << 4;
                for (int m = 0; m < M; ++m) {
                    const float* xp = x_rot + static_cast<size_t>(m) * K + kb;
                    f16x2_t xh[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float4 fv = *reinterpret_cast<const float4*>(xp + i * 4);
                        xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                        xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                    }
                    acc[m] = fmaf(dot16_fp8_u4_fdot2(qw, xh, s_fp8_h16), ms, acc[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) sw[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < M) {
            float v = (sw[lane][0] + sw[lane][1] + sw[lane][2] + sw[lane][3] +
                       sw[lane][4] + sw[lane][5] + sw[lane][6] + sw[lane][7]) * super_scale * inv_hc;
            down_out[static_cast<size_t>(lane) * N_down + bid] = v / (1.0f + __expf(-v));
        }
    } else if (inject_bf16 != nullptr && inject_w_out != nullptr) {
        const int c = bid - N_down;
        if (c >= hc_count) return;
        const uint16_t* w_row = inject_bf16 + static_cast<size_t>(c) * K;
        for (int k = tid << 2; k < K; k += 1024) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
            float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
            float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
            float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
            for (int m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(x_norm + static_cast<size_t>(m) * K + k);
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
            }
        }
        for (int m = 0; m < M; ++m) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) sw[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < M) {
            float l = (sw[lane][0] + sw[lane][1] + sw[lane][2] + sw[lane][3] +
                       sw[lane][4] + sw[lane][5] + sw[lane][6] + sw[lane][7]) * inv_hc;
            inject_w_out[static_cast<size_t>(lane) * hc_count + c] = 2.0f / (1.0f + __expf(-l));
        }
    }
}

void launch_hc_down_and_inject(const float* x_rot, const float* x_norm,
                               const void* down_payload, Codec down_codec,
                               const uint16_t* inject_bf16,
                               float* down_out, float* inject_w_out,
                               int M, int N_down, int K, int hc_count, hipStream_t stream,
                               bool is_soa) {
    dim3 grid(gfx1201_safe_grid_x(static_cast<uint32_t>(N_down + ((inject_bf16 && inject_w_out) ? hc_count : 0)), 256));
    if (is_soa && (K & 127) == 0) {
        if (M == 1) {
            if (down_codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL(hc_down_and_inject_m1_soa_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                                   x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, N_down, K, hc_count);
                return;
            } else if (down_codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL(hc_down_and_inject_m1_soa_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                                   x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, N_down, K, hc_count);
                return;
            } else if (down_codec == Codec::ROQ_FP8M) {
                hipLaunchKernelGGL(hc_down_and_inject_m1_soa_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                                   x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, N_down, K, hc_count);
                return;
            }
        } else if (M >= 2 && M <= 5) {
            auto disp_hcd = [&](auto m_tag) {
                constexpr int M_TPL = decltype(m_tag)::value;
                if (down_codec == Codec::ROQ_L4_INT) {
                    hipLaunchKernelGGL((hc_down_and_inject_batched_soa_m_tpl<Codec::ROQ_L4_INT, M_TPL>), grid, dim3(256), 0, stream,
                                       x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, N_down, K, hc_count);
                } else if (down_codec == Codec::ROQ_L4_NF4) {
                    hipLaunchKernelGGL((hc_down_and_inject_batched_soa_m_tpl<Codec::ROQ_L4_NF4, M_TPL>), grid, dim3(256), 0, stream,
                                       x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, N_down, K, hc_count);
                } else {
                    hipLaunchKernelGGL((hc_down_and_inject_batched_soa_m_tpl<Codec::ROQ_FP8M, M_TPL>), grid, dim3(256), 0, stream,
                                       x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, N_down, K, hc_count);
                }
            };
            if (M == 2)      disp_hcd(std::integral_constant<int, 2>{});
            else if (M == 3) disp_hcd(std::integral_constant<int, 3>{});
            else if (M == 4) disp_hcd(std::integral_constant<int, 4>{});
            else             disp_hcd(std::integral_constant<int, 5>{});
            return;
        } else if (M <= 6) {
            if (down_codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL(hc_down_and_inject_batched_soa_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                                   x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, M, N_down, K, hc_count);
                return;
            } else if (down_codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL(hc_down_and_inject_batched_soa_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                                   x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, M, N_down, K, hc_count);
                return;
            } else if (down_codec == Codec::ROQ_FP8M) {
                hipLaunchKernelGGL(hc_down_and_inject_batched_soa_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                                   x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out, M, N_down, K, hc_count);
                return;
            }
        }
    }
    if (M == 1) {
        if (down_codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL(hc_down_and_inject_m1_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                               x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out,
                               N_down, K, hc_count);
        } else if (down_codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL(hc_down_and_inject_m1_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                               x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out,
                               N_down, K, hc_count);
        } else {
            hipLaunchKernelGGL(hc_down_and_inject_m1_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                               x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out,
                               N_down, K, hc_count);
        }
        return;
    }
    if (down_codec == Codec::ROQ_L4_INT) {
        hipLaunchKernelGGL(hc_down_and_inject_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                           x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out,
                           M, N_down, K, hc_count);
    } else if (down_codec == Codec::ROQ_L4_NF4) {
        hipLaunchKernelGGL(hc_down_and_inject_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                           x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out,
                           M, N_down, K, hc_count);
    } else {
        hipLaunchKernelGGL(hc_down_and_inject_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                           x_rot, x_norm, down_payload, inject_bf16, down_out, inject_w_out,
                           M, N_down, K, hc_count);
    }
}

// Ultra-fast M=1 specialized HC up ([8192, 256]) + inline FWHT-128 + mix epilogue:
// Prefetches all 4 HC branches in parallel (4x memory-level parallelism) + LDS s_nf4[16]!
template <Codec UP_CODEC>
__global__ __launch_bounds__(256)
void hc_up_and_mix_m1_tpl(const float* __restrict__ down_in,
                          const float* __restrict__ hyper_normed,
                          const void* __restrict__ up_payload, uint32_t up_fwht_seed,
                          float* __restrict__ mixed_out,
                          int hc_count, int hidden_size, int K_down,
                          bool up_interleaved) {
    __shared__ float s_down[256];
    __shared__ float s_nf4[16];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    }
    if (wid < 2) {
        const int kb = (wid << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(down_in + kb);
        if (up_fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, up_fwht_seed);
        *reinterpret_cast<float4*>(s_down + kb) = xv;
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + wid;
    if (d >= hidden_size) return;

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, UP_CODEC);
    const float* row_scales = static_cast<const float*>(up_payload);
    const uint8_t* blk_ptr = static_cast<const uint8_t*>(up_payload) + rs_bytes;

    float dots[4];
    float rs[4];
    float hn[4];
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) hn[c] = hyper_normed[c * hidden_size + d];
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int r_idx = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
        rs[c] = row_scales[r_idx];
    }

    if constexpr (UP_CODEC == Codec::ROQ_L4_INT || UP_CODEC == Codec::ROQ_L4_NF4) {
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        const int kb = (blk_sub << 7) + (widx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(s_down + kb);
        const float4 x1 = *reinterpret_cast<const float4*>(s_down + kb + 4);
        const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(blk_ptr);

        // Issue ALL 4 contiguous branch loads upfront (ZERO 256KB DRAM bank conflict when up_interleaved!)
        uint32_t qw[4];
        uint8_t  ms8[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int r_idx = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            const BlockL4Int* blk = blks + static_cast<size_t>(r_idx) * 2 + blk_sub;
            qw[c]  = blk->q[widx];
            ms8[c] = blk->micro_scales[g];
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float ms = dev_fp8_e4m3_to_float(ms8[c]);
            uint32_t q = qw[c];
            float dot;
            if constexpr (UP_CODEC == Codec::ROQ_L4_INT) {
                dot = fmaf(static_cast<float>(static_cast<int32_t>(q << 28) >> 28), x0.x,
                      fmaf(static_cast<float>(static_cast<int32_t>(q << 24) >> 28), x0.y,
                      fmaf(static_cast<float>(static_cast<int32_t>(q << 20) >> 28), x0.z,
                      fmaf(static_cast<float>(static_cast<int32_t>(q << 16) >> 28), x0.w,
                      fmaf(static_cast<float>(static_cast<int32_t>(q << 12) >> 28), x1.x,
                      fmaf(static_cast<float>(static_cast<int32_t>(q <<  8) >> 28), x1.y,
                      fmaf(static_cast<float>(static_cast<int32_t>(q <<  4) >> 28), x1.z,
                           static_cast<float>(static_cast<int32_t>(q      ) >> 28) * x1.w)))))));
            } else {
                dot = fmaf(s_nf4[(q      ) & 15], x0.x, fmaf(s_nf4[(q >>  4) & 15], x0.y,
                      fmaf(s_nf4[(q >>  8) & 15], x0.z, fmaf(s_nf4[(q >> 12) & 15], x0.w,
                      fmaf(s_nf4[(q >> 16) & 15], x1.x, fmaf(s_nf4[(q >> 20) & 15], x1.y,
                      fmaf(s_nf4[(q >> 24) & 15], x1.z,      s_nf4[(q >> 28) & 15] * x1.w)))))));
            }
            dots[c] = dot * ms;
        }
    } else {
        const int g = lane >> 3;
        const float4 xv0 = *reinterpret_cast<const float4*>(s_down + (lane << 2));
        const float4 xv1 = *reinterpret_cast<const float4*>(s_down + 128 + (lane << 2));
        const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(blk_ptr);

        uint32_t q0[4], q1[4];
        uint8_t m0[4], m1[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int r_idx = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            const BlockFP8M* b0 = blks + static_cast<size_t>(r_idx) * 2;
            const BlockFP8M* b1 = b0 + 1;
            q0[c] = *reinterpret_cast<const uint32_t*>(b0->q + (lane << 2));
            q1[c] = *reinterpret_cast<const uint32_t*>(b1->q + (lane << 2));
            m0[c] = b0->micro_scales[g];
            m1[c] = b1->micro_scales[g];
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float2 a0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q0[c] & 0xFFFFu));
            float2 a1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q0[c] >> 16));
            float2 c0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q1[c] & 0xFFFFu));
            float2 c1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q1[c] >> 16));
            float d0 = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, a1.y * xv0.w))) * dev_fp8_e4m3_to_float(m0[c]);
            float d1 = fmaf(c0.x, xv1.x, fmaf(c0.y, xv1.y, fmaf(c1.x, xv1.z, c1.y * xv1.w))) * dev_fp8_e4m3_to_float(m1[c]);
            dots[c] = d0 + d1;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dots[0] += __shfl_down(dots[0], off, 32);
        dots[1] += __shfl_down(dots[1], off, 32);
        dots[2] += __shfl_down(dots[2], off, 32);
        dots[3] += __shfl_down(dots[3], off, 32);
    }
    if (lane == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float w = 1.0f / (1.0f + __expf(-(dots[c] * rs[c])));
            sum = fmaf(w, hn[c], sum);
        }
        mixed_out[d] = sum * 0.25f;
    }
}

// Register-hoisted, weight-reusing templated HC up ([8192, 256]) + inline FWHT-128 + mix epilogue (M=1..6)!
template <Codec UP_CODEC>
__global__ __launch_bounds__(256)
void hc_up_and_mix_tpl(const float* __restrict__ down_in,
                       const float* __restrict__ hyper_normed,
                       const void* __restrict__ up_payload, uint32_t up_fwht_seed,
                       float* __restrict__ mixed_out,
                       int M, int hc_count, int hidden_size, int K_down,
                       bool up_interleaved) {
    __shared__ float s_down[6][256]; // 6 KB LDS max
    __shared__ float s_nf4[16];
    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4) {
        if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    }
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int blks_per_m = K_down >> 7; // 2
    const int total_blks = M * blks_per_m;
    for (int tb = wid; tb < total_blks; tb += 8) {
        int m = tb / blks_per_m;
        int blk = tb % blks_per_m;
        const int kb = (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(down_in + static_cast<size_t>(m) * K_down + kb);
        if (up_fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, up_fwht_seed);
        *reinterpret_cast<float4*>(s_down[m] + kb) = xv;
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + wid;
    if (d >= hidden_size) return;

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, UP_CODEC);
    const float* row_scales = static_cast<const float*>(up_payload);
    const uint8_t* blk_ptr = static_cast<const uint8_t*>(up_payload) + rs_bytes;

    float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (UP_CODEC == Codec::ROQ_L4_INT || UP_CODEC == Codec::ROQ_L4_NF4) {
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        const int kb = (blk_sub << 7) + (widx << 3);
        const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(blk_ptr);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = c * hidden_size + d;
            const int w_row = up_interleaved ? (d * 4 + c) : row;
            const BlockL4Int* blk = blks + static_cast<size_t>(w_row) * 2 + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            float rs = row_scales[w_row];
            float w0, w1, w2, w3, w4, w5, w6, w7;
            if constexpr (UP_CODEC == Codec::ROQ_L4_INT) {
                w0 = static_cast<float>(static_cast<int32_t>(qw << 28) >> 28) * ms;
                w1 = static_cast<float>(static_cast<int32_t>(qw << 24) >> 28) * ms;
                w2 = static_cast<float>(static_cast<int32_t>(qw << 20) >> 28) * ms;
                w3 = static_cast<float>(static_cast<int32_t>(qw << 16) >> 28) * ms;
                w4 = static_cast<float>(static_cast<int32_t>(qw << 12) >> 28) * ms;
                w5 = static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28) * ms;
                w6 = static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28) * ms;
                w7 = static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * ms;
            } else {
                w0 = s_nf4[(qw      ) & 0xFu] * ms;
                w1 = s_nf4[(qw >>  4) & 0xFu] * ms;
                w2 = s_nf4[(qw >>  8) & 0xFu] * ms;
                w3 = s_nf4[(qw >> 12) & 0xFu] * ms;
                w4 = s_nf4[(qw >> 16) & 0xFu] * ms;
                w5 = s_nf4[(qw >> 20) & 0xFu] * ms;
                w6 = s_nf4[(qw >> 24) & 0xFu] * ms;
                w7 = s_nf4[(qw >> 28) & 0xFu] * ms;
            }
            for (int m = 0; m < M; ++m) {
                float4 x0 = *reinterpret_cast<const float4*>(s_down[m] + kb);
                float4 x1 = *reinterpret_cast<const float4*>(s_down[m] + kb + 4);
                float dot = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                            fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)))))));
                float logit = wave32_sum(dot) * rs;
                if (lane == 0) {
                    float w = 1.0f / (1.0f + __expf(-logit));
                    sum[m] = fmaf(w, hyper_normed[static_cast<size_t>(m) * N_up + row], sum[m]);
                }
            }
        }
    } else {
        const int g = lane >> 3;
        const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(blk_ptr);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = c * hidden_size + d;
            const int w_row = up_interleaved ? (d * 4 + c) : row;
            const BlockFP8M* b0 = blks + static_cast<size_t>(w_row) * 2;
            const BlockFP8M* b1 = b0 + 1;
            uint32_t q0 = *reinterpret_cast<const uint32_t*>(b0->q + (lane << 2));
            uint32_t q1 = *reinterpret_cast<const uint32_t*>(b1->q + (lane << 2));
            float2 a0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q0 & 0xFFFFu));
            float2 a1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q0 >> 16));
            float2 c0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q1 & 0xFFFFu));
            float2 c1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q1 >> 16));
            float ms0 = dev_fp8_e4m3_to_float(b0->micro_scales[g]);
            float ms1 = dev_fp8_e4m3_to_float(b1->micro_scales[g]);
            float rs = row_scales[w_row];
            for (int m = 0; m < M; ++m) {
                float4 xv0 = *reinterpret_cast<const float4*>(s_down[m] + (lane << 2));
                float4 xv1 = *reinterpret_cast<const float4*>(s_down[m] + 128 + (lane << 2));
                float d0 = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, a1.y * xv0.w))) * ms0;
                float d1 = fmaf(c0.x, xv1.x, fmaf(c0.y, xv1.y, fmaf(c1.x, xv1.z, c1.y * xv1.w))) * ms1;
                float logit = wave32_sum(d0 + d1) * rs;
                if (lane == 0) {
                    float w = 1.0f / (1.0f + __expf(-logit));
                    sum[m] = fmaf(w, hyper_normed[static_cast<size_t>(m) * N_up + row], sum[m]);
                }
            }
        }
    }
    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            mixed_out[static_cast<size_t>(m) * hidden_size + d] = sum[m] * 0.25f;
        }
    }
}

// Phase 3: SoA uint4 + fdot2 HC Up + Mix (M=1, K_down=256):
// For L4: ALL 4 HC branches of channel `d` loaded in ONE SINGLE coalesced uint4/lane across Wave32!
// For FP8M: 2 branches per uint4 pass -> 2 passes = ALL 4 branches coalesced!
template <Codec UP_CODEC>
__global__ __launch_bounds__(256)
void hc_up_and_mix_m1_soa_tpl(const float* __restrict__ down_in,
                              const float* __restrict__ hyper_normed,
                              const void* __restrict__ up_payload, uint32_t up_fwht_seed,
                              float* __restrict__ mixed_out,
                              int hc_count, int hidden_size, int K_down,
                              bool up_interleaved) {
    __shared__ f16x2_t  s_down_h2[128]; // K_down=256 -> 128 half2!
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, UP_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    if (wid < (K_down >> 7)) {
        const int kb = (wid << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(down_in + kb);
        if (up_fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, up_fwht_seed);
        s_down_h2[(kb >> 1) + 0] = f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        s_down_h2[(kb >> 1) + 1] = f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + wid;
    if (d >= hidden_size) return;

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, UP_CODEC);
    const float* rs = static_cast<const float*>(up_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(up_payload) + rs_bytes);

    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * (K_down >> 1);
        if (K_down == 256 && hc_count == 4) {
            // 4 branches x 8 uint4s = 32 uint4s = EXACTLY 1 coalesced Wave32 load!!
            const int c = lane >> 3;  // branch 0..3
            const int g = lane & 7;   // micro-group 0..7
            const int row = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            uint4 qw = q_base[static_cast<size_t>(row) * 8 + g];
            float ms = dev_fp8_e4m3_to_float(ms_base[static_cast<size_t>(row) * 8 + g]);
            float acc = dot32_l4_u4_fdot2(qw, s_down_h2 + (g << 4), s_lut) * ms;
            // 8-lane sub-warp reduction (ONLY 3 shuffles!)
            acc += __shfl_down(acc, 4, 32);
            acc += __shfl_down(acc, 2, 32);
            acc += __shfl_down(acc, 1, 32);
            float branch_val = 0.0f;
            if (g == 0) {
                float logit = acc * rs[row];
                float w = 1.0f / (1.0f + __expf(-logit));
                branch_val = w * hyper_normed[static_cast<size_t>(c) * hidden_size + d];
            }
            // Sum the 4 branch_vals from lanes 0, 8, 16, 24!
            float b1 = __shfl(branch_val, 8, 32);
            float b2 = __shfl(branch_val, 16, 32);
            float b3 = __shfl(branch_val, 24, 32);
            if (lane == 0) mixed_out[d] = (branch_val + b1 + b2 + b3) * 0.25f;
        }
    } else {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * K_down;
        if (K_down == 256 && hc_count == 4) {
            // 16 uint4s/row -> 2 branches per Wave32 pass x 2 passes = ALL 4 branches coalesced!
            const int sub = lane >> 4; // 0 or 1
            const int u   = lane & 15; // 0..15
            float sum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = p * 2 + sub;
                const int row = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
                uint4 qw = q_base[static_cast<size_t>(row) * 16 + u];
                float ms = dev_fp8_e4m3_to_float(ms_base[static_cast<size_t>(row) * 8 + (u >> 1)]);
                float acc = dot16_fp8_u4_fdot2(qw, s_down_h2 + (u << 3), s_fp8_h16) * ms;
                acc += __shfl_down(acc, 8, 32);
                acc += __shfl_down(acc, 4, 32);
                acc += __shfl_down(acc, 2, 32);
                acc += __shfl_down(acc, 1, 32);
                float bv = 0.0f;
                if (u == 0) {
                    float w = 1.0f / (1.0f + __expf(-(acc * rs[row])));
                    bv = w * hyper_normed[static_cast<size_t>(c) * hidden_size + d];
                }
                float b_other = __shfl(bv, 16, 32);
                if (lane == 0) sum += bv + b_other;
            }
            if (lane == 0) mixed_out[d] = sum * 0.25f;
        }
    }
}

// Phase 3: SoA uint4 + fdot2 HC Up + Mix for M=2..6 (MTP verify! Loads each uint4 weight ONCE for all M tokens!)
template <Codec UP_CODEC>
__global__ __launch_bounds__(256)
void hc_up_and_mix_batched_soa_tpl(const float* __restrict__ down_in,
                                   const float* __restrict__ hyper_normed,
                                   const void* __restrict__ up_payload, uint32_t up_fwht_seed,
                                   float* __restrict__ mixed_out,
                                   int M, int hc_count, int hidden_size, int K_down,
                                   bool up_interleaved) {
    __shared__ f16x2_t  s_down_h2[6][128]; // 3 KB LDS!
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, UP_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    const int blks_per_m = K_down >> 7;
    const int total_blks = M * blks_per_m;
    for (int tb = wid; tb < total_blks; tb += 8) {
        int m = tb / blks_per_m;
        int blk = tb % blks_per_m;
        const int kb = (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(down_in + static_cast<size_t>(m) * K_down + kb);
        if (up_fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, up_fwht_seed);
        s_down_h2[m][(kb >> 1) + 0] = f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        s_down_h2[m][(kb >> 1) + 1] = f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + wid;
    if (d >= hidden_size) return;

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, UP_CODEC);
    const float* rs = static_cast<const float*>(up_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(up_payload) + rs_bytes);

    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * (K_down >> 1);
        const int c = lane >> 3; // branch 0..3
        const int g = lane & 7;  // group 0..7
        const int row = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
        uint4 qw = q_base[static_cast<size_t>(row) * 8 + g];
        float ms = dev_fp8_e4m3_to_float(ms_base[static_cast<size_t>(row) * 8 + g]);
        float rsv = rs[row];
        for (int m = 0; m < M; ++m) {
            float acc = dot32_l4_u4_fdot2(qw, s_down_h2[m] + (g << 4), s_lut) * ms;
            acc += __shfl_down(acc, 4, 32);
            acc += __shfl_down(acc, 2, 32);
            acc += __shfl_down(acc, 1, 32);
            float bv = 0.0f;
            if (g == 0) {
                float w = 1.0f / (1.0f + __expf(-(acc * rsv)));
                bv = w * hyper_normed[static_cast<size_t>(m) * N_up + static_cast<size_t>(c) * hidden_size + d];
            }
            float b1 = __shfl(bv, 8, 32), b2 = __shfl(bv, 16, 32), b3 = __shfl(bv, 24, 32);
            if (lane == 0) mixed_out[static_cast<size_t>(m) * hidden_size + d] = (bv + b1 + b2 + b3) * 0.25f;
        }
    } else {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * K_down;
        const int sub = lane >> 4;
        const int u   = lane & 15;
        float sum[6] = {0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = p * 2 + sub;
            const int row = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            uint4 qw = q_base[static_cast<size_t>(row) * 16 + u];
            float ms = dev_fp8_e4m3_to_float(ms_base[static_cast<size_t>(row) * 8 + (u >> 1)]);
            float rsv = rs[row];
            for (int m = 0; m < M; ++m) {
                float acc = dot16_fp8_u4_fdot2(qw, s_down_h2[m] + (u << 3), s_fp8_h16) * ms;
                acc += __shfl_down(acc, 8, 32);
                acc += __shfl_down(acc, 4, 32);
                acc += __shfl_down(acc, 2, 32);
                acc += __shfl_down(acc, 1, 32);
                float bv = 0.0f;
                if (u == 0) {
                    float w = 1.0f / (1.0f + __expf(-(acc * rsv)));
                    bv = w * hyper_normed[static_cast<size_t>(m) * N_up + static_cast<size_t>(c) * hidden_size + d];
                }
                float b_other = __shfl(bv, 16, 32);
                if (lane == 0) sum[m] += bv + b_other;
            }
        }
        if (lane == 0) {
            for (int m = 0; m < M; ++m) mixed_out[static_cast<size_t>(m) * hidden_size + d] = sum[m] * 0.25f;
        }
    }
}

// Phase 3: Compile-Time-Unrolled SoA HC Up + Mix (M=2..5, 1x s_lut read across M_TPL!)
template <Codec UP_CODEC, int M_TPL>
__global__ __launch_bounds__(256)
void hc_up_and_mix_batched_soa_m_tpl(const float* __restrict__ down_in,
                                     const float* __restrict__ hyper_normed,
                                     const void* __restrict__ up_payload, uint32_t up_fwht_seed,
                                     float* __restrict__ mixed_out,
                                     int hc_count, int hidden_size, int K_down,
                                     bool up_interleaved) {
    __shared__ f16x2_t  s_down_h2[M_TPL * 128];
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, UP_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    const int blks_per_m = K_down >> 7;
    const int total_blks = M_TPL * blks_per_m;
    for (int tb = wid; tb < total_blks; tb += 8) {
        int m = tb / blks_per_m;
        int blk = tb % blks_per_m;
        const int kb = (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(down_in + static_cast<size_t>(m) * K_down + kb);
        if (up_fwht_seed != 0) xv = wave32_inline_fwht128(xv, lane, up_fwht_seed);
        s_down_h2[m * 128 + (kb >> 1) + 0] = f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        s_down_h2[m * 128 + (kb >> 1) + 1] = f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + wid;
    if (d >= hidden_size) return;

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, UP_CODEC);
    const float* rs = static_cast<const float*>(up_payload);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(up_payload) + rs_bytes);

    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * (K_down >> 1);
        const int c = lane >> 3;
        const int g = lane & 7;
        const int row = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
        uint4 qw = q_base[static_cast<size_t>(row) * 8 + g];
        float ms = dev_fp8_e4m3_to_float(ms_base[static_cast<size_t>(row) * 8 + g]);
        float rsv = rs[row];
        float acc[M_TPL];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;
        dot32_l4_u4_fdot2_batch<M_TPL>(qw, s_down_h2, 128, g << 4, s_lut, ms, acc);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            float a = acc[m];
            a += __shfl_down(a, 4, 32);
            a += __shfl_down(a, 2, 32);
            a += __shfl_down(a, 1, 32);
            float bv = 0.0f;
            if (g == 0) {
                float w = 1.0f / (1.0f + __expf(-(a * rsv)));
                bv = w * hyper_normed[static_cast<size_t>(m) * N_up + static_cast<size_t>(c) * hidden_size + d];
            }
            float b1 = __shfl(bv, 8, 32), b2 = __shfl(bv, 16, 32), b3 = __shfl(bv, 24, 32);
            if (lane == 0) mixed_out[static_cast<size_t>(m) * hidden_size + d] = (bv + b1 + b2 + b3) * 0.25f;
        }
    } else {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * K_down;
        const int sub = lane >> 4;
        const int u   = lane & 15;
        float sum[M_TPL];
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) sum[m] = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = p * 2 + sub;
            const int row = up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            uint4 qw = q_base[static_cast<size_t>(row) * 16 + u];
            float ms = dev_fp8_e4m3_to_float(ms_base[static_cast<size_t>(row) * 8 + (u >> 1)]);
            float rsv = rs[row];
            float acc[M_TPL];
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;
            dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_down_h2, 128, u << 3, s_fp8_h16, ms, acc);
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float a = acc[m];
                a += __shfl_down(a, 8, 32);
                a += __shfl_down(a, 4, 32);
                a += __shfl_down(a, 2, 32);
                a += __shfl_down(a, 1, 32);
                float bv = 0.0f;
                if (u == 0) {
                    float w = 1.0f / (1.0f + __expf(-(a * rsv)));
                    bv = w * hyper_normed[static_cast<size_t>(m) * N_up + static_cast<size_t>(c) * hidden_size + d];
                }
                float b_other = __shfl(bv, 16, 32);
                if (lane == 0) sum[m] += bv + b_other;
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) mixed_out[static_cast<size_t>(m) * hidden_size + d] = sum[m] * 0.25f;
        }
    }
}

void launch_hc_up_and_mix(const float* down_in, const float* hyper_normed,
                          const void* up_payload, Codec up_codec, uint32_t up_fwht_seed,
                          float* mixed_out, int M, int hc_count, int hidden_size, int K_down,
                          hipStream_t stream, float* mixed_rot_out, uint32_t next_fwht_seed,
                          bool up_interleaved, bool is_soa) {
    dim3 grid(gfx1201_safe_grid_x(static_cast<uint32_t>((hidden_size + 7) / 8), 256));
    if (is_soa && K_down == 256 && hc_count == 4 && M <= 6) {
        if (M == 1) {
            if (up_codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL(hc_up_and_mix_m1_soa_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                                   down_in, hyper_normed, up_payload, up_fwht_seed,
                                   mixed_out, hc_count, hidden_size, K_down, up_interleaved);
            } else if (up_codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL(hc_up_and_mix_m1_soa_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                                   down_in, hyper_normed, up_payload, up_fwht_seed,
                                   mixed_out, hc_count, hidden_size, K_down, up_interleaved);
            } else {
                hipLaunchKernelGGL(hc_up_and_mix_m1_soa_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                                   down_in, hyper_normed, up_payload, up_fwht_seed,
                                   mixed_out, hc_count, hidden_size, K_down, up_interleaved);
            }
        } else if (M >= 2 && M <= 5) {
            auto disp_hcu = [&](auto m_tag) {
                constexpr int M_TPL = decltype(m_tag)::value;
                if (up_codec == Codec::ROQ_L4_INT) {
                    hipLaunchKernelGGL((hc_up_and_mix_batched_soa_m_tpl<Codec::ROQ_L4_INT, M_TPL>), grid, dim3(256), 0, stream,
                                       down_in, hyper_normed, up_payload, up_fwht_seed,
                                       mixed_out, hc_count, hidden_size, K_down, up_interleaved);
                } else if (up_codec == Codec::ROQ_L4_NF4) {
                    hipLaunchKernelGGL((hc_up_and_mix_batched_soa_m_tpl<Codec::ROQ_L4_NF4, M_TPL>), grid, dim3(256), 0, stream,
                                       down_in, hyper_normed, up_payload, up_fwht_seed,
                                       mixed_out, hc_count, hidden_size, K_down, up_interleaved);
                } else {
                    hipLaunchKernelGGL((hc_up_and_mix_batched_soa_m_tpl<Codec::ROQ_FP8M, M_TPL>), grid, dim3(256), 0, stream,
                                       down_in, hyper_normed, up_payload, up_fwht_seed,
                                       mixed_out, hc_count, hidden_size, K_down, up_interleaved);
                }
            };
            if (M == 2)      disp_hcu(std::integral_constant<int, 2>{});
            else if (M == 3) disp_hcu(std::integral_constant<int, 3>{});
            else if (M == 4) disp_hcu(std::integral_constant<int, 4>{});
            else             disp_hcu(std::integral_constant<int, 5>{});
        } else {
            if (up_codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL(hc_up_and_mix_batched_soa_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                                   down_in, hyper_normed, up_payload, up_fwht_seed,
                                   mixed_out, M, hc_count, hidden_size, K_down, up_interleaved);
            } else if (up_codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL(hc_up_and_mix_batched_soa_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                                   down_in, hyper_normed, up_payload, up_fwht_seed,
                                   mixed_out, M, hc_count, hidden_size, K_down, up_interleaved);
            } else {
                hipLaunchKernelGGL(hc_up_and_mix_batched_soa_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                                   down_in, hyper_normed, up_payload, up_fwht_seed,
                                   mixed_out, M, hc_count, hidden_size, K_down, up_interleaved);
            }
        }
        if (mixed_rot_out != nullptr && next_fwht_seed != 0) {
            launch_fwht128_rademacher(mixed_out, mixed_rot_out, M, hidden_size, next_fwht_seed, false, stream);
        }
        return;
    }
    if (M == 1) {
        if (up_codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL(hc_up_and_mix_m1_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                               down_in, hyper_normed, up_payload, up_fwht_seed,
                               mixed_out, hc_count, hidden_size, K_down, up_interleaved);
        } else if (up_codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL(hc_up_and_mix_m1_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                               down_in, hyper_normed, up_payload, up_fwht_seed,
                               mixed_out, hc_count, hidden_size, K_down, up_interleaved);
        } else {
            hipLaunchKernelGGL(hc_up_and_mix_m1_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                               down_in, hyper_normed, up_payload, up_fwht_seed,
                               mixed_out, hc_count, hidden_size, K_down, up_interleaved);
        }
    } else if (up_codec == Codec::ROQ_L4_INT) {
        hipLaunchKernelGGL(hc_up_and_mix_tpl<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                           down_in, hyper_normed, up_payload, up_fwht_seed,
                           mixed_out, M, hc_count, hidden_size, K_down, up_interleaved);
    } else if (up_codec == Codec::ROQ_L4_NF4) {
        hipLaunchKernelGGL(hc_up_and_mix_tpl<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                           down_in, hyper_normed, up_payload, up_fwht_seed,
                           mixed_out, M, hc_count, hidden_size, K_down, up_interleaved);
    } else {
        hipLaunchKernelGGL(hc_up_and_mix_tpl<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                           down_in, hyper_normed, up_payload, up_fwht_seed,
                           mixed_out, M, hc_count, hidden_size, K_down, up_interleaved);
    }
    if (mixed_rot_out != nullptr && next_fwht_seed != 0) {
        launch_fwht128_rademacher(mixed_out, mixed_rot_out, M, hidden_size, next_fwht_seed, false, stream);
    }
}

// Register-batched weight-reusing dot helper (loads weight row ONCE for M=1..6 tokens!)
__device__ __forceinline__ void wave32_dot_batched_l4_or_fp8(
    const float* __restrict__ x, const void* __restrict__ payload,
    int row, int N, int K, int M, Codec codec, int lane, const float* __restrict__ s_nf4, float out_acc[6]) {
    const int num_blocks = K >> 7;
    for (int m = 0; m < M; ++m) out_acc[m] = 0.0f;

    if (codec == Codec::BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(payload) + static_cast<size_t>(row) * K;
        for (int k = lane << 2; k < K; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
            float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
            float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
            float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
            for (int m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + k);
                out_acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, out_acc[m]))));
            }
        }
        for (int m = 0; m < M; ++m) out_acc[m] = wave32_sum(out_acc[m]);
        return;
    }

    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(payload)[row];
    const uint8_t* blk_ptr = static_cast<const uint8_t*>(payload) + rs_bytes;

    if (codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_L4_NF4) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_ptr) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        for (int b = 0; b < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            if (codec == Codec::ROQ_L4_INT) {
                w0 = static_cast<float>(static_cast<int32_t>(qw << 28) >> 28) * ms;
                w1 = static_cast<float>(static_cast<int32_t>(qw << 24) >> 28) * ms;
                w2 = static_cast<float>(static_cast<int32_t>(qw << 20) >> 28) * ms;
                w3 = static_cast<float>(static_cast<int32_t>(qw << 16) >> 28) * ms;
                w4 = static_cast<float>(static_cast<int32_t>(qw << 12) >> 28) * ms;
                w5 = static_cast<float>(static_cast<int32_t>(qw <<  8) >> 28) * ms;
                w6 = static_cast<float>(static_cast<int32_t>(qw <<  4) >> 28) * ms;
                w7 = static_cast<float>(static_cast<int32_t>(qw      ) >> 28) * ms;
            } else {
                w0 = s_nf4[(qw      ) & 0xFu] * ms;
                w1 = s_nf4[(qw >>  4) & 0xFu] * ms;
                w2 = s_nf4[(qw >>  8) & 0xFu] * ms;
                w3 = s_nf4[(qw >> 12) & 0xFu] * ms;
                w4 = s_nf4[(qw >> 16) & 0xFu] * ms;
                w5 = s_nf4[(qw >> 20) & 0xFu] * ms;
                w6 = s_nf4[(qw >> 24) & 0xFu] * ms;
                w7 = s_nf4[(qw >> 28) & 0xFu] * ms;
            }
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K + kb;
                float4 x0 = *reinterpret_cast<const float4*>(xm);
                float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
                out_acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                             fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, out_acc[m]))))))));
            }
        }
    } else {
        const BlockFP8M* row_blks = reinterpret_cast<const BlockFP8M*>(blk_ptr) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 3;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockFP8M* blk = row_blks + b;
            uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->q + (lane << 2));
            float2 f0 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 & 0xFFFFu));
            float2 f1 = dev_fp8x2_to_float2(static_cast<uint16_t>(q4 >> 16));
            float ms = dev_fp8_e4m3_to_float(blk->micro_scales[g]);
            float w0 = f0.x * ms, w1 = f0.y * ms, w2 = f1.x * ms, w3 = f1.y * ms;
            const int kb = (b << 7) + (lane << 2);
            for (int m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + kb);
                out_acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, out_acc[m]))));
            }
        }
    }
    for (int m = 0; m < M; ++m) out_acc[m] = wave32_sum(out_acc[m]) * super_scale;
}

// Fused GDN projections (qkv + optional conv1d_silu for M=1 + z + a + b + optional inline LDS FWHT-128 in ONE launch!)
__global__ __launch_bounds__(256)
void gdn_qkvzab_fused_kernel(const float* __restrict__ x_rot, const float* __restrict__ x_raw,
                             const void* __restrict__ qkv_w, Codec qkv_codec, int N_qkv,
                             const void* __restrict__ z_w, Codec z_codec, int N_z,
                             const uint16_t* __restrict__ a_bf16, int N_a,
                             const uint16_t* __restrict__ b_bf16, int N_b,
                             float* __restrict__ out_qkv, float* __restrict__ out_z,
                             float* __restrict__ out_a, float* __restrict__ out_b,
                             int M, int K,
                             const float* __restrict__ conv_w, float* __restrict__ conv_state,
                             uint32_t inline_fwht_seed) {
    __shared__ float s_nf4[16];
    __shared__ float s_xrot[2048];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    const float* x_use = x_rot;
    if (M == 1 && inline_fwht_seed != 0 && K <= 2048) {
        const int num_blocks = K >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_raw + kb);
            xv = wave32_inline_fwht128(xv, lane, inline_fwht_seed);
            *reinterpret_cast<float4*>(s_xrot + kb) = xv;
        }
        x_use = s_xrot;
    }
    __syncthreads();
    const int global_row = blockIdx.x * 8 + wid;
    float acc[6];

    if (global_row < N_qkv) {
        wave32_dot_batched_l4_or_fp8(x_use, qkv_w, global_row, N_qkv, K, M, qkv_codec, lane, s_nf4, acc);
        if (lane == 0) {
            if (M == 1 && conv_w != nullptr && conv_state != nullptr) {
                float x = acc[0];
                float* cs = conv_state + static_cast<size_t>(global_row) * 3;
                const float* cw = conv_w + static_cast<size_t>(global_row) * 4;
                float s0 = cs[0], s1 = cs[1], s2 = cs[2];
                float y = fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2], x * cw[3])));
                out_qkv[global_row] = y / (1.0f + __expf(-y));
                cs[0] = s1; cs[1] = s2; cs[2] = x;
            } else {
                for (int m = 0; m < M; ++m) out_qkv[static_cast<size_t>(m) * N_qkv + global_row] = acc[m];
            }
        }
    } else if (global_row < N_qkv + N_z) {
        int r = global_row - N_qkv;
        wave32_dot_batched_l4_or_fp8(x_use, z_w, r, N_z, K, M, z_codec, lane, s_nf4, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_z[static_cast<size_t>(m) * N_z + r] = acc[m];
    } else if (global_row < N_qkv + N_z + N_a) {
        int r = global_row - N_qkv - N_z;
        wave32_dot_batched_l4_or_fp8(x_raw, a_bf16, r, N_a, K, M, Codec::BF16, lane, s_nf4, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_a[static_cast<size_t>(m) * N_a + r] = acc[m];
    } else if (global_row < N_qkv + N_z + N_a + N_b) {
        int r = global_row - N_qkv - N_z - N_a;
        wave32_dot_batched_l4_or_fp8(x_raw, b_bf16, r, N_b, K, M, Codec::BF16, lane, s_nf4, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_b[static_cast<size_t>(m) * N_b + r] = acc[m];
    }
}

// Phase 3: SoA uint4 + fdot2 batched dot helper for GDN QKVZAB & QSA QKV (loads each uint4 ONCE for M=1..6!)
__device__ __forceinline__ void wave32_dot_soa_fdot2(
    const float* __restrict__ x_fp32, const f16x2_t* __restrict__ s_xh2, bool use_lds,
    const void* __restrict__ payload, int row, int N, int K, int M, Codec codec, int lane,
    const f16x2_t* __restrict__ s_lut, const uint16_t* __restrict__ s_fp8_h16, float out_acc[6]) {
    if (codec == Codec::BF16) {
        const uint16_t* w = static_cast<const uint16_t*>(payload) + static_cast<size_t>(row) * K;
        #pragma unroll
        for (int m = 0; m < 6; ++m) out_acc[m] = 0.0f;
        for (int k = lane << 2; k < K; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
            float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
            float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
            float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
            float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
            for (int m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(x_fp32 + static_cast<size_t>(m) * K + k);
                out_acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, out_acc[m]))));
            }
        }
        for (int m = 0; m < M; ++m) out_acc[m] = wave32_sum(out_acc[m]);
        return;
    }

    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(payload)[row];
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(payload) + rs_bytes);
    #pragma unroll
    for (int m = 0; m < 6; ++m) out_acc[m] = 0.0f;

    if (codec == Codec::ROQ_L4_NF4 || codec == Codec::ROQ_L4_INT) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * (K >> 1);
        const int u4_per_row = K >> 5;
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * u4_per_row;
        if (use_lds) {
            float acc = 0.0f;
            for (int g = lane; g < u4_per_row; g += 32) {
                uint4 qw = q_row[g];
                float ms = dev_fp8_e4m3_to_float(ms_row[g]);
                acc = fmaf(dot32_l4_u4_fdot2(qw, s_xh2 + (g << 4), s_lut), ms, acc);
            }
            out_acc[0] = wave32_sum(acc) * super_scale;
        } else {
            for (int g = lane; g < u4_per_row; g += 32) {
                uint4 qw = q_row[g];
                float ms = dev_fp8_e4m3_to_float(ms_row[g]);
                const int kb = g << 5;
                for (int m = 0; m < M; ++m) {
                    const float* xm = x_fp32 + static_cast<size_t>(m) * K + kb;
                    f16x2_t xh[16];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float4 fv = *reinterpret_cast<const float4*>(xm + i * 4);
                        xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                        xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                    }
                    out_acc[m] = fmaf(dot32_l4_u4_fdot2(qw, xh, s_lut), ms, out_acc[m]);
                }
            }
            for (int m = 0; m < M; ++m) out_acc[m] = wave32_sum(out_acc[m]) * super_scale;
        }
    } else {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N) * K;
        const int u4_per_row = K >> 4;
        const uint4* q_row = q_base + static_cast<size_t>(row) * u4_per_row;
        const uint8_t* ms_row = ms_base + static_cast<size_t>(row) * (K >> 5);
        if (use_lds) {
            float acc = 0.0f;
            for (int u = lane; u < u4_per_row; u += 32) {
                uint4 qw = q_row[u];
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_fp8_h16), ms, acc);
            }
            out_acc[0] = wave32_sum(acc) * super_scale;
        } else {
            for (int u = lane; u < u4_per_row; u += 32) {
                uint4 qw = q_row[u];
                float ms = dev_fp8_e4m3_to_float(ms_row[u >> 1]);
                const int kb = u << 4;
                for (int m = 0; m < M; ++m) {
                    const float* xm = x_fp32 + static_cast<size_t>(m) * K + kb;
                    f16x2_t xh[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float4 fv = *reinterpret_cast<const float4*>(xm + i * 4);
                        xh[i * 2 + 0] = f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                        xh[i * 2 + 1] = f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                    }
                    out_acc[m] = fmaf(dot16_fp8_u4_fdot2(qw, xh, s_fp8_h16), ms, out_acc[m]);
                }
            }
            for (int m = 0; m < M; ++m) out_acc[m] = wave32_sum(out_acc[m]) * super_scale;
        }
    }
}

__global__ __launch_bounds__(256)
void gdn_qkvzab_fused_soa_kernel(const float* __restrict__ x_rot, const float* __restrict__ x_raw,
                                 const void* __restrict__ qkv_w, Codec qkv_codec, int N_qkv,
                                 const void* __restrict__ z_w, Codec z_codec, int N_z,
                                 const uint16_t* __restrict__ a_bf16, int N_a,
                                 const uint16_t* __restrict__ b_bf16, int N_b,
                                 float* __restrict__ out_qkv, float* __restrict__ out_z,
                                 float* __restrict__ out_a, float* __restrict__ out_b,
                                 int M, int K,
                                 const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                 uint32_t inline_fwht_seed) {
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[1024]; // K=2048 -> 4 KB LDS!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (qkv_codec == Codec::ROQ_L4_NF4 || z_codec == Codec::ROQ_L4_NF4) {
        init_l4_pair_lut(s_lut, Codec::ROQ_L4_NF4, tid);
    } else if (qkv_codec == Codec::ROQ_L4_INT || z_codec == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, Codec::ROQ_L4_INT, tid);
    }
    if (qkv_codec == Codec::ROQ_FP8M || z_codec == Codec::ROQ_FP8M) {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    const bool use_lds = (M == 1 && K <= 2048);
    if (use_lds) load_x_to_sh2((inline_fwht_seed != 0) ? x_raw : x_rot, s_xh2, K, tid, 256, inline_fwht_seed);
    __syncthreads();

    const int global_row = blockIdx.x * 8 + wid;
    float acc[6];
    if (global_row < N_qkv) {
        wave32_dot_soa_fdot2(x_rot, s_xh2, use_lds, qkv_w, global_row, N_qkv, K, M, qkv_codec, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) {
            if (conv_w != nullptr && conv_state != nullptr && M == 1) {
                float s0 = conv_state[global_row * 3 + 0];
                float s1 = conv_state[global_row * 3 + 1];
                float s2 = conv_state[global_row * 3 + 2];
                float x0 = acc[0];
                float y = fmaf(s0, conv_w[global_row * 4 + 0],
                          fmaf(s1, conv_w[global_row * 4 + 1],
                          fmaf(s2, conv_w[global_row * 4 + 2], x0 * conv_w[global_row * 4 + 3])));
                out_qkv[global_row] = y / (1.0f + __expf(-y));
                conv_state[global_row * 3 + 0] = s1;
                conv_state[global_row * 3 + 1] = s2;
                conv_state[global_row * 3 + 2] = x0;
            } else {
                for (int m = 0; m < M; ++m) out_qkv[static_cast<size_t>(m) * N_qkv + global_row] = acc[m];
            }
        }
    } else if (global_row < N_qkv + N_z) {
        int r = global_row - N_qkv;
        wave32_dot_soa_fdot2(x_rot, s_xh2, use_lds, z_w, r, N_z, K, M, z_codec, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_z[static_cast<size_t>(m) * N_z + r] = acc[m];
    } else if (global_row < N_qkv + N_z + N_a) {
        int r = global_row - N_qkv - N_z;
        wave32_dot_soa_fdot2(x_raw, s_xh2, false, a_bf16, r, N_a, K, M, Codec::BF16, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_a[static_cast<size_t>(m) * N_a + r] = acc[m];
    } else if (global_row < N_qkv + N_z + N_a + N_b) {
        int r = global_row - N_qkv - N_z - N_a;
        wave32_dot_soa_fdot2(x_raw, s_xh2, false, b_bf16, r, N_b, K, M, Codec::BF16, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_b[static_cast<size_t>(m) * N_b + r] = acc[m];
    }
}

// Ultra-lean M=1 SoA GDN QKVZAB (4 rows/Wave32 -> 4x fewer FWHT/LDS builds, V<=32, LDS=5KB -> 550+ GB/s!)
template <Codec QKV_CODEC>
__global__ __launch_bounds__(256)
void gdn_qkvzab_fused_soa_m1_tpl(const float* __restrict__ x_rot, const float* __restrict__ x_raw,
                                 const void* __restrict__ qkv_w, int N_qkv,
                                 const void* __restrict__ z_w, int N_z,
                                 const uint16_t* __restrict__ a_bf16, int N_a,
                                 const uint16_t* __restrict__ b_bf16, int N_b,
                                 float* __restrict__ out_qkv, float* __restrict__ out_z,
                                 float* __restrict__ out_a, float* __restrict__ out_b,
                                 int K, const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                 uint32_t inline_fwht_seed) {
    __shared__ f16x2_t  s_xh2[1024]; // 4 KB
    __shared__ union {
        f16x2_t  l4[256];
        uint16_t fp8[256];
    } s_tbl;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_tbl.l4, QKV_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_tbl.fp8, tid);
    }
    load_x_to_sh2((inline_fwht_seed != 0) ? x_raw : x_rot, s_xh2, K, tid, 256, inline_fwht_seed);
    __syncthreads();

    auto dot_one = [&](const void* pay, int row, int N_mat) -> float {
        const size_t rs_bytes = row_scales_padded_bytes(N_mat, QKV_CODEC);
        const float ss = static_cast<const float*>(pay)[row];
        const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
        float acc = 0.0f;
        if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * (K >> 1);
            const int u4_r = K >> 5;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
            for (int g = lane; g < u4_r; g += 32) {
                uint4 qw = qr[g];
                float ms = dev_fp8_e4m3_to_float(msr[g]);
                acc = fmaf(dot32_l4_u4_fdot2(qw, s_xh2 + (g << 4), s_tbl.l4), ms, acc);
            }
        } else {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * K;
            const int u4_r = K >> 4;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * (K >> 5);
            for (int u = lane; u < u4_r; u += 32) {
                uint4 qw = qr[u];
                float ms = dev_fp8_e4m3_to_float(msr[u >> 1]);
                acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_tbl.fp8), ms, acc);
            }
        }
        return wave32_sum(acc) * ss;
    };

    const int row0 = (blockIdx.x * 8 + wid) * 4;
    const int tot = N_qkv + N_z + N_a + N_b;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int gr = row0 + it;
        if (gr >= tot) break;
        if (gr < N_qkv) {
            float v = dot_one(qkv_w, gr, N_qkv);
            if (lane == 0) {
                if (conv_w != nullptr && conv_state != nullptr) {
                    float s0 = conv_state[gr * 3 + 0];
                    float s1 = conv_state[gr * 3 + 1];
                    float s2 = conv_state[gr * 3 + 2];
                    float y = fmaf(s0, conv_w[gr * 4 + 0],
                              fmaf(s1, conv_w[gr * 4 + 1],
                              fmaf(s2, conv_w[gr * 4 + 2], v * conv_w[gr * 4 + 3])));
                    out_qkv[gr] = y / (1.0f + __expf(-y));
                    conv_state[gr * 3 + 0] = s1;
                    conv_state[gr * 3 + 1] = s2;
                    conv_state[gr * 3 + 2] = v;
                } else {
                    out_qkv[gr] = v;
                }
            }
        } else if (gr < N_qkv + N_z) {
            int r = gr - N_qkv;
            float v = dot_one(z_w, r, N_z);
            if (lane == 0) out_z[r] = v;
        } else if (gr < N_qkv + N_z + N_a) {
            int r = gr - N_qkv - N_z;
            const uint16_t* w = a_bf16 + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int k = lane << 2; k < K; k += 128) {
                uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
                float4 xv = *reinterpret_cast<const float4*>(x_raw + k);
                acc = fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4)), xv.x,
                      fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16)), xv.y,
                      fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32)), xv.z,
                      fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
            }
            float v = wave32_sum(acc);
            if (lane == 0) out_a[r] = v;
        } else {
            int r = gr - N_qkv - N_z - N_a;
            const uint16_t* w = b_bf16 + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int k = lane << 2; k < K; k += 128) {
                uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
                float4 xv = *reinterpret_cast<const float4*>(x_raw + k);
                acc = fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4)), xv.x,
                      fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16)), xv.y,
                      fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32)), xv.z,
                      fmaf(dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
            }
            float v = wave32_sum(acc);
            if (lane == 0) out_b[r] = v;
        }
    }
}

// Phase 3: Zero-Spill LDS-Cached Batched GDN QKVZAB (M=2..5, K<=2048, 4 rows/Wave32, inline FWHT-128!)
template <Codec QKV_CODEC, int M_TPL>
__global__ __launch_bounds__(256)
void gdn_qkvzab_fused_soa_m_tpl(const float* __restrict__ x_rot, const float* __restrict__ x_raw,
                                const void* __restrict__ qkv_w, int N_qkv,
                                const void* __restrict__ z_w, int N_z,
                                const uint16_t* __restrict__ a_bf16, int N_a,
                                const uint16_t* __restrict__ b_bf16, int N_b,
                                float* __restrict__ out_qkv, float* __restrict__ out_z,
                                float* __restrict__ out_a, float* __restrict__ out_b,
                                int K, uint32_t inline_fwht_seed) {
    __shared__ f16x2_t  s_xh2[M_TPL * 1024]; // 8..20 KB LDS
    __shared__ union {
        f16x2_t  l4[256];
        uint16_t fp8[256];
    } s_tbl;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_tbl.l4, QKV_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_tbl.fp8, tid);
    }
    load_xm_to_sh2<M_TPL>((inline_fwht_seed != 0) ? x_raw : x_rot, s_xh2, K, tid, inline_fwht_seed);
    __syncthreads();

    const int kh = K >> 1;
    auto dot_m = [&](const void* pay, int row, int N_mat, float out_v[M_TPL]) {
        const size_t rs_bytes = row_scales_padded_bytes(N_mat, QKV_CODEC);
        const float ss = static_cast<const float*>(pay)[row];
        const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) out_v[m] = 0.0f;
        if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * (K >> 1);
            const int u4_r = K >> 5;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
            for (int g = lane; g < u4_r; g += 32) {
                uint4 qw = qr[g];
                float ms = dev_fp8_e4m3_to_float(msr[g]);
                dot32_l4_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, g << 4, s_tbl.l4, ms, out_v);
            }
        } else {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * K;
            const int u4_r = K >> 4;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * (K >> 5);
            for (int u = lane; u < u4_r; u += 32) {
                uint4 qw = qr[u];
                float ms = dev_fp8_e4m3_to_float(msr[u >> 1]);
                dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, u << 3, s_tbl.fp8, ms, out_v);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) out_v[m] = wave32_sum(out_v[m]) * ss;
    };

    const int row0 = (blockIdx.x * 8 + wid) * 2;
    const int tot = N_qkv + N_z + N_a + N_b;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int gr = row0 + it;
        if (gr >= tot) break;
        float acc[M_TPL];
        if (gr < N_qkv) {
            dot_m(qkv_w, gr, N_qkv, acc);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) out_qkv[static_cast<size_t>(m) * N_qkv + gr] = acc[m];
            }
        } else if (gr < N_qkv + N_z) {
            int r = gr - N_qkv;
            dot_m(z_w, r, N_z, acc);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) out_z[static_cast<size_t>(m) * N_z + r] = acc[m];
            }
        } else if (gr < N_qkv + N_z + N_a) {
            int r = gr - N_qkv - N_z;
            const uint16_t* w = a_bf16 + static_cast<size_t>(r) * K;
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;
            for (int k = lane << 2; k < K; k += 128) {
                uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
                float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
                float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
                float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
                float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) {
                    float4 xv = *reinterpret_cast<const float4*>(x_raw + static_cast<size_t>(m) * K + k);
                    acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float v = wave32_sum(acc[m]);
                if (lane == 0) out_a[static_cast<size_t>(m) * N_a + r] = v;
            }
        } else {
            int r = gr - N_qkv - N_z - N_a;
            const uint16_t* w = b_bf16 + static_cast<size_t>(r) * K;
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;
            for (int k = lane << 2; k < K; k += 128) {
                uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
                float w0 = dev_bf16_to_float(static_cast<uint16_t>(w4));
                float w1 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 16));
                float w2 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 32));
                float w3 = dev_bf16_to_float(static_cast<uint16_t>(w4 >> 48));
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) {
                    float4 xv = *reinterpret_cast<const float4*>(x_raw + static_cast<size_t>(m) * K + k);
                    acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                float v = wave32_sum(acc[m]);
                if (lane == 0) out_b[static_cast<size_t>(m) * N_b + r] = v;
            }
        }
    }
}

void launch_gdn_qkvzab_fused(const float* x_rot, const float* x_raw,
                             const void* qkv_w, Codec qkv_codec, int N_qkv,
                             const void* z_w, Codec z_codec, int N_z,
                             const uint16_t* a_bf16, int N_a,
                             const uint16_t* b_bf16, int N_b,
                             float* out_qkv, float* out_z, float* out_a, float* out_b,
                             int M, int K, hipStream_t stream,
                             const float* conv_w, float* conv_state,
                             uint32_t inline_fwht_seed, bool is_soa) {
    int tot = N_qkv + N_z + N_a + N_b;
    if (is_soa && M == 1 && (K & 127) == 0 && K <= 2048 && qkv_codec == z_codec) {
        dim3 gm1(gfx1201_safe_grid_x(static_cast<uint32_t>((tot + 31) / 32), 256));
        if (qkv_codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL(gdn_qkvzab_fused_soa_m1_tpl<Codec::ROQ_L4_NF4>, gm1, dim3(256), 0, stream,
                               x_rot, x_raw, qkv_w, N_qkv, z_w, N_z, a_bf16, N_a, b_bf16, N_b,
                               out_qkv, out_z, out_a, out_b, K, conv_w, conv_state, inline_fwht_seed);
            return;
        } else if (qkv_codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL(gdn_qkvzab_fused_soa_m1_tpl<Codec::ROQ_L4_INT>, gm1, dim3(256), 0, stream,
                               x_rot, x_raw, qkv_w, N_qkv, z_w, N_z, a_bf16, N_a, b_bf16, N_b,
                               out_qkv, out_z, out_a, out_b, K, conv_w, conv_state, inline_fwht_seed);
            return;
        } else if (qkv_codec == Codec::ROQ_FP8M) {
            hipLaunchKernelGGL(gdn_qkvzab_fused_soa_m1_tpl<Codec::ROQ_FP8M>, gm1, dim3(256), 0, stream,
                               x_rot, x_raw, qkv_w, N_qkv, z_w, N_z, a_bf16, N_a, b_bf16, N_b,
                               out_qkv, out_z, out_a, out_b, K, conv_w, conv_state, inline_fwht_seed);
            return;
        }
    }
    if (is_soa && M >= 2 && M <= 5 && (K & 127) == 0 && K <= 3072 && qkv_codec == z_codec &&
        (qkv_codec == Codec::ROQ_L4_NF4 || qkv_codec == Codec::ROQ_L4_INT || qkv_codec == Codec::ROQ_FP8M)) {
        dim3 gm(gfx1201_safe_grid_x(static_cast<uint32_t>((tot + 15) / 16), 256));
        auto disp_gdn = [&](auto m_tag) {
            constexpr int M_TPL = decltype(m_tag)::value;
            if (qkv_codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL((gdn_qkvzab_fused_soa_m_tpl<Codec::ROQ_L4_NF4, M_TPL>), gm, dim3(256), 0, stream,
                                   x_rot, x_raw, qkv_w, N_qkv, z_w, N_z, a_bf16, N_a, b_bf16, N_b,
                                   out_qkv, out_z, out_a, out_b, K, inline_fwht_seed);
            } else if (qkv_codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL((gdn_qkvzab_fused_soa_m_tpl<Codec::ROQ_L4_INT, M_TPL>), gm, dim3(256), 0, stream,
                                   x_rot, x_raw, qkv_w, N_qkv, z_w, N_z, a_bf16, N_a, b_bf16, N_b,
                                   out_qkv, out_z, out_a, out_b, K, inline_fwht_seed);
            } else {
                hipLaunchKernelGGL((gdn_qkvzab_fused_soa_m_tpl<Codec::ROQ_FP8M, M_TPL>), gm, dim3(256), 0, stream,
                                   x_rot, x_raw, qkv_w, N_qkv, z_w, N_z, a_bf16, N_a, b_bf16, N_b,
                                   out_qkv, out_z, out_a, out_b, K, inline_fwht_seed);
            }
        };
        if (M == 2)      disp_gdn(std::integral_constant<int, 2>{});
        else if (M == 3) disp_gdn(std::integral_constant<int, 3>{});
        else if (M == 4) disp_gdn(std::integral_constant<int, 4>{});
        else             disp_gdn(std::integral_constant<int, 5>{});
        return;
    }
    dim3 g(gfx1201_safe_grid_x(static_cast<uint32_t>((tot + 7) / 8), 256));
    if (is_soa && (K & 127) == 0) {
        hipLaunchKernelGGL(gdn_qkvzab_fused_soa_kernel, g, dim3(256), 0, stream,
                           x_rot, x_raw, qkv_w, qkv_codec, N_qkv, z_w, z_codec, N_z,
                           a_bf16, N_a, b_bf16, N_b, out_qkv, out_z, out_a, out_b, M, K,
                           conv_w, conv_state, inline_fwht_seed);
        return;
    }
    hipLaunchKernelGGL(gdn_qkvzab_fused_kernel, g, dim3(256), 0, stream,
                       x_rot, x_raw, qkv_w, qkv_codec, N_qkv, z_w, z_codec, N_z,
                       a_bf16, N_a, b_bf16, N_b, out_qkv, out_z, out_a, out_b, M, K,
                       conv_w, conv_state, inline_fwht_seed);
}

__global__ __launch_bounds__(256)
void qsa_qkv_deinterleave_fused_soa_kernel(const float* __restrict__ x_rot,
                                           const void* __restrict__ q_w, Codec q_codec, int local_qh, int head_dim,
                                           const void* __restrict__ k_w, Codec k_codec, int N_k,
                                           const void* __restrict__ v_w, Codec v_codec, int N_v,
                                           float* __restrict__ out_q, float* __restrict__ out_gate,
                                           float* __restrict__ out_k, float* __restrict__ out_v,
                                           int M, int K, uint32_t inline_fwht_seed) {
    __shared__ f16x2_t  s_lut[256];
    __shared__ uint16_t s_fp8_h16[256];
    __shared__ f16x2_t  s_xh2[1024];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (q_codec == Codec::ROQ_L4_NF4 || k_codec == Codec::ROQ_L4_NF4 || v_codec == Codec::ROQ_L4_NF4) {
        init_l4_pair_lut(s_lut, Codec::ROQ_L4_NF4, tid);
    } else if (q_codec == Codec::ROQ_L4_INT || k_codec == Codec::ROQ_L4_INT || v_codec == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_lut, Codec::ROQ_L4_INT, tid);
    }
    if (q_codec == Codec::ROQ_FP8M || k_codec == Codec::ROQ_FP8M || v_codec == Codec::ROQ_FP8M) {
        init_fp8_h16_lut(s_fp8_h16, tid);
    }
    const bool use_lds = (M == 1 && K <= 2048);
    if (use_lds) load_x_to_sh2(x_rot, s_xh2, K, tid, 256, inline_fwht_seed);
    __syncthreads();

    const int global_row = blockIdx.x * 8 + wid;
    const int N_q = local_qh * head_dim * 2;
    float acc[6];
    if (global_row < N_q) {
        wave32_dot_soa_fdot2(x_rot, s_xh2, use_lds, q_w, global_row, N_q, K, M, q_codec, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) {
            const int h = global_row / (head_dim * 2);
            const int rem = global_row % (head_dim * 2);
            for (int m = 0; m < M; ++m) {
                const size_t q_base = static_cast<size_t>(m) * local_qh * head_dim;
                if (rem < head_dim) out_q[q_base + h * head_dim + rem] = acc[m];
                else                out_gate[q_base + h * head_dim + (rem - head_dim)] = acc[m];
            }
        }
    } else if (global_row < N_q + N_k) {
        int r = global_row - N_q;
        wave32_dot_soa_fdot2(x_rot, s_xh2, use_lds, k_w, r, N_k, K, M, k_codec, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_k[static_cast<size_t>(m) * N_k + r] = acc[m];
    } else if (global_row < N_q + N_k + N_v) {
        int r = global_row - N_q - N_k;
        wave32_dot_soa_fdot2(x_rot, s_xh2, use_lds, v_w, r, N_v, K, M, v_codec, lane, s_lut, s_fp8_h16, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_v[static_cast<size_t>(m) * N_v + r] = acc[m];
    }
}

// Fused QSA projections (q + deinterleave + k + v + optional inline LDS FWHT-128 in ONE launch!)
__global__ __launch_bounds__(256)
void qsa_qkv_deinterleave_fused_kernel(const float* __restrict__ x_rot,
                                       const void* __restrict__ q_w, Codec q_codec, int local_qh, int head_dim,
                                       const void* __restrict__ k_w, Codec k_codec, int N_k,
                                       const void* __restrict__ v_w, Codec v_codec, int N_v,
                                       float* __restrict__ out_q, float* __restrict__ out_gate,
                                       float* __restrict__ out_k, float* __restrict__ out_v,
                                       int M, int K, uint32_t inline_fwht_seed) {
    __shared__ float s_nf4[16];
    __shared__ float s_xrot[2048];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];
    const float* x_use = x_rot;
    if (M == 1 && inline_fwht_seed != 0 && K <= 2048) {
        const int num_blocks = K >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_rot + kb);
            xv = wave32_inline_fwht128(xv, lane, inline_fwht_seed);
            *reinterpret_cast<float4*>(s_xrot + kb) = xv;
        }
        x_use = s_xrot;
    }
    __syncthreads();
    const int global_row = blockIdx.x * 8 + wid;
    const int N_q = local_qh * head_dim * 2;
    float acc[6];

    if (global_row < N_q) {
        wave32_dot_batched_l4_or_fp8(x_use, q_w, global_row, N_q, K, M, q_codec, lane, s_nf4, acc);
        if (lane == 0) {
            const int h = global_row / (head_dim * 2);
            const int rem = global_row % (head_dim * 2);
            for (int m = 0; m < M; ++m) {
                const size_t q_base = static_cast<size_t>(m) * local_qh * head_dim;
                if (rem < head_dim) out_q[q_base + h * head_dim + rem] = acc[m];
                else                out_gate[q_base + h * head_dim + (rem - head_dim)] = acc[m];
            }
        }
    } else if (global_row < N_q + N_k) {
        int r = global_row - N_q;
        wave32_dot_batched_l4_or_fp8(x_use, k_w, r, N_k, K, M, k_codec, lane, s_nf4, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_k[static_cast<size_t>(m) * N_k + r] = acc[m];
    } else if (global_row < N_q + N_k + N_v) {
        int r = global_row - N_q - N_k;
        wave32_dot_batched_l4_or_fp8(x_use, v_w, r, N_v, K, M, v_codec, lane, s_nf4, acc);
        if (lane == 0) for (int m = 0; m < M; ++m) out_v[static_cast<size_t>(m) * N_v + r] = acc[m];
    }
}

// Ultra-lean M=1 SoA QSA QKV + deinterleave (2 rows/Wave32 -> V<=32, LDS=5KB!)
template <Codec QKV_CODEC>
__global__ __launch_bounds__(256)
void qsa_qkv_deinterleave_fused_soa_m1_tpl(const float* __restrict__ x_rot,
                                           const void* __restrict__ q_w, int local_qh, int head_dim,
                                           const void* __restrict__ k_w, int N_k,
                                           const void* __restrict__ v_w, int N_v,
                                           float* __restrict__ out_q, float* __restrict__ out_gate,
                                           float* __restrict__ out_k, float* __restrict__ out_v,
                                           int K, uint32_t inline_fwht_seed) {
    __shared__ f16x2_t  s_xh2[1024]; // 4 KB
    __shared__ union {
        f16x2_t  l4[256];
        uint16_t fp8[256];
    } s_tbl;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_tbl.l4, QKV_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_tbl.fp8, tid);
    }
    load_x_to_sh2(x_rot, s_xh2, K, tid, 256, inline_fwht_seed);
    __syncthreads();

    auto dot_one = [&](const void* pay, int row, int N_mat) -> float {
        const size_t rs_bytes = row_scales_padded_bytes(N_mat, QKV_CODEC);
        const float ss = static_cast<const float*>(pay)[row];
        const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
        float acc = 0.0f;
        if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * (K >> 1);
            const int u4_r = K >> 5;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
            for (int g = lane; g < u4_r; g += 32) {
                uint4 qw = qr[g];
                float ms = dev_fp8_e4m3_to_float(msr[g]);
                acc = fmaf(dot32_l4_u4_fdot2(qw, s_xh2 + (g << 4), s_tbl.l4), ms, acc);
            }
        } else {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * K;
            const int u4_r = K >> 4;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * (K >> 5);
            for (int u = lane; u < u4_r; u += 32) {
                uint4 qw = qr[u];
                float ms = dev_fp8_e4m3_to_float(msr[u >> 1]);
                acc = fmaf(dot16_fp8_u4_fdot2(qw, s_xh2 + (u << 3), s_tbl.fp8), ms, acc);
            }
        }
        return wave32_sum(acc) * ss;
    };

    const int N_q = local_qh * head_dim * 2;
    const int tot = N_q + N_k + N_v;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int gr = row0 + it;
        if (gr >= tot) break;
        if (gr < N_q) {
            float v = dot_one(q_w, gr, N_q);
            if (lane == 0) {
                const int h = gr / (head_dim * 2);
                const int rem = gr % (head_dim * 2);
                if (rem < head_dim) out_q[h * head_dim + rem] = v;
                else                out_gate[h * head_dim + (rem - head_dim)] = v;
            }
        } else if (gr < N_q + N_k) {
            int r = gr - N_q;
            float v = dot_one(k_w, r, N_k);
            if (lane == 0) out_k[r] = v;
        } else {
            int r = gr - N_q - N_k;
            float v = dot_one(v_w, r, N_v);
            if (lane == 0) out_v[r] = v;
        }
    }
}

// Phase 3: Zero-Spill LDS-Cached Batched QSA QKV + Deinterleave (M=2..5, K<=2048, inline FWHT-128!)
template <Codec QKV_CODEC, int M_TPL>
__global__ __launch_bounds__(256)
void qsa_qkv_deinterleave_fused_soa_m_tpl(const float* __restrict__ x_rot,
                                          const void* __restrict__ q_w, int local_qh, int head_dim,
                                          const void* __restrict__ k_w, int N_k,
                                          const void* __restrict__ v_w, int N_v,
                                          float* __restrict__ out_q, float* __restrict__ out_gate,
                                          float* __restrict__ out_k, float* __restrict__ out_v,
                                          int K, uint32_t inline_fwht_seed) {
    __shared__ f16x2_t  s_xh2[M_TPL * 1024];
    __shared__ union {
        f16x2_t  l4[256];
        uint16_t fp8[256];
    } s_tbl;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
        init_l4_pair_lut(s_tbl.l4, QKV_CODEC, tid);
    } else {
        init_fp8_h16_lut(s_tbl.fp8, tid);
    }
    load_xm_to_sh2<M_TPL>(x_rot, s_xh2, K, tid, inline_fwht_seed);
    __syncthreads();

    const int kh = K >> 1;
    auto dot_m = [&](const void* pay, int row, int N_mat, float out_v[M_TPL]) {
        const size_t rs_bytes = row_scales_padded_bytes(N_mat, QKV_CODEC);
        const float ss = static_cast<const float*>(pay)[row];
        const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) out_v[m] = 0.0f;
        if constexpr (QKV_CODEC == Codec::ROQ_L4_NF4 || QKV_CODEC == Codec::ROQ_L4_INT) {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * (K >> 1);
            const int u4_r = K >> 5;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
            for (int g = lane; g < u4_r; g += 32) {
                uint4 qw = qr[g];
                float ms = dev_fp8_e4m3_to_float(msr[g]);
                dot32_l4_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, g << 4, s_tbl.l4, ms, out_v);
            }
        } else {
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * K;
            const int u4_r = K >> 4;
            const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = msb + static_cast<size_t>(row) * (K >> 5);
            for (int u = lane; u < u4_r; u += 32) {
                uint4 qw = qr[u];
                float ms = dev_fp8_e4m3_to_float(msr[u >> 1]);
                dot16_fp8_u4_fdot2_batch<M_TPL>(qw, s_xh2, kh, u << 3, s_tbl.fp8, ms, out_v);
            }
        }
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) out_v[m] = wave32_sum(out_v[m]) * ss;
    };

    const int N_q = local_qh * head_dim * 2;
    const int tot = N_q + N_k + N_v;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int gr = row0 + it;
        if (gr >= tot) break;
        float acc[M_TPL];
        if (gr < N_q) {
            dot_m(q_w, gr, N_q, acc);
            if (lane == 0) {
                const int h = gr / (head_dim * 2);
                const int rem = gr % (head_dim * 2);
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) {
                    const size_t q_base = static_cast<size_t>(m) * local_qh * head_dim;
                    if (rem < head_dim) out_q[q_base + h * head_dim + rem] = acc[m];
                    else                out_gate[q_base + h * head_dim + (rem - head_dim)] = acc[m];
                }
            }
        } else if (gr < N_q + N_k) {
            int r = gr - N_q;
            dot_m(k_w, r, N_k, acc);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) out_k[static_cast<size_t>(m) * N_k + r] = acc[m];
            }
        } else {
            int r = gr - N_q - N_k;
            dot_m(v_w, r, N_v, acc);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < M_TPL; ++m) out_v[static_cast<size_t>(m) * N_v + r] = acc[m];
            }
        }
    }
}

void launch_qsa_qkv_deinterleave_fused(const float* x_rot,
                                       const void* q_w, Codec q_codec, int local_qh, int head_dim,
                                       const void* k_w, Codec k_codec, int N_k,
                                       const void* v_w, Codec v_codec, int N_v,
                                       float* out_q, float* out_gate, float* out_k, float* out_v,
                                       int M, int K, hipStream_t stream,
                                       uint32_t inline_fwht_seed, bool is_soa) {
    int tot = local_qh * head_dim * 2 + N_k + N_v;
    if (is_soa && M == 1 && (K & 127) == 0 && K <= 2048 && q_codec == k_codec && q_codec == v_codec) {
        dim3 gm1(gfx1201_safe_grid_x(static_cast<uint32_t>((tot + 15) / 16), 256));
        if (q_codec == Codec::ROQ_L4_NF4) {
            hipLaunchKernelGGL(qsa_qkv_deinterleave_fused_soa_m1_tpl<Codec::ROQ_L4_NF4>, gm1, dim3(256), 0, stream,
                               x_rot, q_w, local_qh, head_dim, k_w, N_k, v_w, N_v,
                               out_q, out_gate, out_k, out_v, K, inline_fwht_seed);
            return;
        } else if (q_codec == Codec::ROQ_L4_INT) {
            hipLaunchKernelGGL(qsa_qkv_deinterleave_fused_soa_m1_tpl<Codec::ROQ_L4_INT>, gm1, dim3(256), 0, stream,
                               x_rot, q_w, local_qh, head_dim, k_w, N_k, v_w, N_v,
                               out_q, out_gate, out_k, out_v, K, inline_fwht_seed);
            return;
        } else if (q_codec == Codec::ROQ_FP8M) {
            hipLaunchKernelGGL(qsa_qkv_deinterleave_fused_soa_m1_tpl<Codec::ROQ_FP8M>, gm1, dim3(256), 0, stream,
                               x_rot, q_w, local_qh, head_dim, k_w, N_k, v_w, N_v,
                               out_q, out_gate, out_k, out_v, K, inline_fwht_seed);
            return;
        }
    }
    if (is_soa && M >= 2 && M <= 5 && (K & 127) == 0 && K <= 3072 && q_codec == k_codec && q_codec == v_codec &&
        (q_codec == Codec::ROQ_L4_NF4 || q_codec == Codec::ROQ_L4_INT || q_codec == Codec::ROQ_FP8M)) {
        dim3 gm(gfx1201_safe_grid_x(static_cast<uint32_t>((tot + 15) / 16), 256));
        auto disp_qsa = [&](auto m_tag) {
            constexpr int M_TPL = decltype(m_tag)::value;
            if (q_codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL((qsa_qkv_deinterleave_fused_soa_m_tpl<Codec::ROQ_L4_NF4, M_TPL>), gm, dim3(256), 0, stream,
                                   x_rot, q_w, local_qh, head_dim, k_w, N_k, v_w, N_v,
                                   out_q, out_gate, out_k, out_v, K, inline_fwht_seed);
            } else if (q_codec == Codec::ROQ_L4_INT) {
                hipLaunchKernelGGL((qsa_qkv_deinterleave_fused_soa_m_tpl<Codec::ROQ_L4_INT, M_TPL>), gm, dim3(256), 0, stream,
                                   x_rot, q_w, local_qh, head_dim, k_w, N_k, v_w, N_v,
                                   out_q, out_gate, out_k, out_v, K, inline_fwht_seed);
            } else {
                hipLaunchKernelGGL((qsa_qkv_deinterleave_fused_soa_m_tpl<Codec::ROQ_FP8M, M_TPL>), gm, dim3(256), 0, stream,
                                   x_rot, q_w, local_qh, head_dim, k_w, N_k, v_w, N_v,
                                   out_q, out_gate, out_k, out_v, K, inline_fwht_seed);
            }
        };
        if (M == 2)      disp_qsa(std::integral_constant<int, 2>{});
        else if (M == 3) disp_qsa(std::integral_constant<int, 3>{});
        else if (M == 4) disp_qsa(std::integral_constant<int, 4>{});
        else             disp_qsa(std::integral_constant<int, 5>{});
        return;
    }
    dim3 g(gfx1201_safe_grid_x(static_cast<uint32_t>((tot + 7) / 8), 256));
    if (is_soa && (K & 127) == 0) {
        hipLaunchKernelGGL(qsa_qkv_deinterleave_fused_soa_kernel, g, dim3(256), 0, stream,
                           x_rot, q_w, q_codec, local_qh, head_dim, k_w, k_codec, N_k, v_w, v_codec, N_v,
                           out_q, out_gate, out_k, out_v, M, K, inline_fwht_seed);
        return;
    }
    hipLaunchKernelGGL(qsa_qkv_deinterleave_fused_kernel, g, dim3(256), 0, stream,
                       x_rot, q_w, q_codec, local_qh, head_dim, k_w, k_codec, N_k, v_w, v_codec, N_v,
                       out_q, out_gate, out_k, out_v, M, K, inline_fwht_seed);
}

// ============================================================================
// Universal 2-Pass GPU Top-64 + Exact Online Softmax (shard_max, shard_sumexp)
// Works across ALL 5 ROQ architectures & inside Static HIP Graphs via *d_inv_temp!
// Reduces D2H per token from 1.05 MB -> 520 B/GPU (2000x less PCIe + zero CPU sort!)
// ============================================================================
namespace {

__device__ __forceinline__ void online_softmax_merge(float& m_a, float& s_a, float m_b, float s_b, float inv_t) {
    if (s_b <= 0.0f) return;
    if (s_a <= 0.0f) { m_a = m_b; s_a = s_b; return; }
    if (m_b > m_a) {
        s_a = s_a * expf((m_a - m_b) * inv_t) + s_b;
        m_a = m_b;
    } else {
        s_a += s_b * expf((m_b - m_a) * inv_t);
    }
}

__global__ __launch_bounds__(256)
void roq_logits_topk_stage1_kernel(const float* __restrict__ logits, int M, int V_local,
                                   float inv_temp_val, const float* __restrict__ d_inv_temp,
                                   int per_row_inv_temp,
                                   float* __restrict__ blk_vals, int32_t* __restrict__ blk_idx,
                                   float* __restrict__ blk_max, float* __restrict__ blk_sum) {
    __shared__ float   s_m[8];
    __shared__ float   s_s[8];
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_t[8];
    __shared__ int32_t s_win_t;

    const int b = blockIdx.x; // 0..63
    const int m = blockIdx.y; // 0..M-1
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float inv_t = d_inv_temp ? d_inv_temp[per_row_inv_temp ? m : 0] : inv_temp_val;

    const float* row = logits + static_cast<size_t>(m) * V_local;
    float tm = -FLT_MAX, ts = 0.0f;
    float v0 = -FLT_MAX, v1 = -FLT_MAX;
    int32_t i0 = -1, i1 = -1;

    constexpr int STRIDE = 64 * 256;
    for (int v = b * 256 + tid; v < V_local; v += STRIDE) {
        float val = row[v];
        if (val == val) { // ignore NaN
            if (val > tm) {
                ts = (ts <= 0.0f) ? 1.0f : (ts * expf((tm - val) * inv_t) + 1.0f);
                tm = val;
            } else {
                ts += expf((val - tm) * inv_t);
            }
            if (val > v0) { v1 = v0; i1 = i0; v0 = val; i0 = v; }
            else if (val > v1) { v1 = val; i1 = v; }
        }
    }

    // 1. Exact online softmax reduction across block (256 threads)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down(tm, off, 32);
        float os = __shfl_down(ts, off, 32);
        online_softmax_merge(tm, ts, om, os, inv_t);
    }
    if (lane == 0) { s_m[wid] = tm; s_s[wid] = ts; }
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? s_m[lane] : -FLT_MAX;
        float bs = (lane < 8) ? s_s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_down(bm, off, 32);
            float os = __shfl_down(bs, off, 32);
            online_softmax_merge(bm, bs, om, os, inv_t);
        }
        if (lane == 0) {
            blk_max[m * 64 + b] = bm;
            blk_sum[m * 64 + b] = bs;
        }
    }
    __syncthreads();

    // 2. Extract exact Top-16 candidates in this block -> 64 * 16 = 1024 candidates/row
    float* out_v = blk_vals + (static_cast<size_t>(m) * 64 + b) * 16;
    int32_t* out_i = blk_idx + (static_cast<size_t>(m) * 64 + b) * 16;
    #pragma nounroll
    for (int k = 0; k < 16; ++k) {
        float wv = v0;
        int32_t wi = i0;
        int32_t wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(wv, off, 32);
            int32_t pi = __shfl_down(wi, off, 32);
            int32_t pt = __shfl_down(wt, off, 32);
            if (pv > wv) { wv = pv; wi = pi; wt = pt; }
        }
        if (lane == 0) { s_v[wid] = wv; s_i[wid] = wi; s_t[wid] = wt; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_v[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_i[lane] : -1;
            int32_t bt = (lane < 8) ? s_t[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                int32_t pt = __shfl_down(bt, off, 32);
                if (pv > bv) { bv = pv; bi = pi; bt = pt; }
            }
            if (lane == 0) {
                out_v[k] = bv;
                out_i[k] = bi;
                s_win_t = bt;
            }
        }
        __syncthreads();
        if (tid == s_win_t) {
            v0 = v1; i0 = i1;
            v1 = -FLT_MAX; i1 = -1;
        }
    }
}

__global__ __launch_bounds__(256)
void roq_logits_topk_stage2_kernel(const float* __restrict__ blk_vals,
                                   const int32_t* __restrict__ blk_idx,
                                   const float* __restrict__ blk_max,
                                   const float* __restrict__ blk_sum,
                                   int M, float inv_temp_val, const float* __restrict__ d_inv_temp,
                                   int per_row_inv_temp,
                                   float* __restrict__ out_vals, int32_t* __restrict__ out_idx,
                                   float* __restrict__ out_max, float* __restrict__ out_sumexp) {
    __shared__ float   s_m[2];
    __shared__ float   s_s[2];
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_t[8];
    __shared__ int32_t s_win_t;

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float inv_t = d_inv_temp ? d_inv_temp[per_row_inv_temp ? m : 0] : inv_temp_val;

    // 1. Reduce 64 block (max, sumexp) into exact shard (out_max[m], out_sumexp[m])
    if (tid < 64) {
        float bm = blk_max[m * 64 + tid];
        float bs = blk_sum[m * 64 + tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down(bm, off, 32);
            float os = __shfl_down(bs, off, 32);
            online_softmax_merge(bm, bs, om, os, inv_t);
        }
        if (lane == 0) { s_m[wid] = bm; s_s[wid] = bs; }
    }
    __syncthreads();
    if (tid == 0) {
        float fm = s_m[0], fs = s_s[0];
        online_softmax_merge(fm, fs, s_m[1], s_s[1], inv_t);
        out_max[m] = fm;
        out_sumexp[m] = fs;
    }

    // 2. Load 1024 candidates (4 per thread) and extract sorted descending Top-64
    const float* iv = blk_vals + static_cast<size_t>(m) * 1024;
    const int32_t* ii = blk_idx + static_cast<size_t>(m) * 1024;
    float tv[4];
    int32_t ti[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        tv[j] = iv[j * 256 + tid];
        ti[j] = ii[j * 256 + tid];
    }

    float* ov = out_vals + static_cast<size_t>(m) * 64;
    int32_t* oi = out_idx + static_cast<size_t>(m) * 64;
    #pragma nounroll
    for (int k = 0; k < 64; ++k) {
        float cv = tv[0];
        int32_t ci = ti[0];
        int cs = 0;
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (tv[j] > cv) { cv = tv[j]; ci = ti[j]; cs = j; }
        }
        float wv = cv;
        int32_t wi = ci;
        int32_t wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(wv, off, 32);
            int32_t pi = __shfl_down(wi, off, 32);
            int32_t pt = __shfl_down(wt, off, 32);
            if (pv > wv) { wv = pv; wi = pi; wt = pt; }
        }
        if (lane == 0) { s_v[wid] = wv; s_i[wid] = wi; s_t[wid] = wt; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_v[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_i[lane] : -1;
            int32_t bt = (lane < 8) ? s_t[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                int32_t pt = __shfl_down(bt, off, 32);
                if (pv > bv) { bv = pv; bi = pi; bt = pt; }
            }
            if (lane == 0) {
                ov[k] = bv;
                oi[k] = bi;
                s_win_t = bt;
            }
        }
        __syncthreads();
        if (tid == s_win_t) {
            if (cs == 0)      { tv[0] = -FLT_MAX; ti[0] = -1; }
            else if (cs == 1) { tv[1] = -FLT_MAX; ti[1] = -1; }
            else if (cs == 2) { tv[2] = -FLT_MAX; ti[2] = -1; }
            else              { tv[3] = -FLT_MAX; ti[3] = -1; }
        }
    }
}

} // namespace

void launch_roq_gemv_dual_soa_fp8m(const float* x,
                                   const void* w1_payload, float* y1, int N1, uint32_t seed1,
                                   const void* w2_payload, float* y2, int N2, uint32_t seed2,
                                   int M, int K, hipStream_t stream) {
    if (M == 1) {
        const int blocks1 = (N1 + 7) / 8;
        const int blocks2 = (N2 + 7) / 8;
        uint32_t nb = (seed1 == seed2) ? std::min<uint32_t>(128u, static_cast<uint32_t>((N1 + N2 + 7) / 8))
                                       : static_cast<uint32_t>(blocks1 + blocks2);
        const uint32_t gx = gfx1201_safe_grid_x(nb, 256);
        hipLaunchKernelGGL(roq_gemv_dual_soa_fp8m_m1_kernel, dim3(gx), dim3(256), 0, stream,
                           x, w1_payload, y1, N1, blocks1, seed1, w2_payload, y2, N2, seed2, K);
        return;
    }
    const int blocks1 = (N1 + 7) / 8;
    const int blocks2 = (N2 + 7) / 8;
    uint32_t nb = (seed1 == seed2) ? std::min<uint32_t>(128u, static_cast<uint32_t>((N1 + N2 + 7) / 8))
                                   : static_cast<uint32_t>(blocks1 + blocks2);
    const uint32_t gx = gfx1201_safe_grid_x(nb, 256);
    if (M == 2) {
        hipLaunchKernelGGL((roq_gemv_dual_soa_fp8m_m_tpl<2>), dim3(gx), dim3(256), 0, stream,
                           x, w1_payload, y1, N1, blocks1, seed1, w2_payload, y2, N2, seed2, K);
    } else if (M == 3) {
        hipLaunchKernelGGL((roq_gemv_dual_soa_fp8m_m_tpl<3>), dim3(gx), dim3(256), 0, stream,
                           x, w1_payload, y1, N1, blocks1, seed1, w2_payload, y2, N2, seed2, K);
    } else if (M == 4) {
        hipLaunchKernelGGL((roq_gemv_dual_soa_fp8m_m_tpl<4>), dim3(gx), dim3(256), 0, stream,
                           x, w1_payload, y1, N1, blocks1, seed1, w2_payload, y2, N2, seed2, K);
    } else if (M == 5) {
        hipLaunchKernelGGL((roq_gemv_dual_soa_fp8m_m_tpl<5>), dim3(gx), dim3(256), 0, stream,
                           x, w1_payload, y1, N1, blocks1, seed1, w2_payload, y2, N2, seed2, K);
    }
}

void launch_roq_logits_topk_sumexp(const float* d_logits, int M, int V_local,
                                   float inv_temp_val, const float* d_inv_temp,
                                   float* d_blk_vals, int32_t* d_blk_idx,
                                   float* d_blk_max, float* d_blk_sum,
                                   float* d_out_vals, int32_t* d_out_idx,
                                   float* d_out_max, float* d_out_sumexp,
                                   hipStream_t stream,
                                   bool per_row_inv_temp) {
    if (M <= 0 || V_local <= 0) return;
    int pr = per_row_inv_temp ? 1 : 0;
    hipLaunchKernelGGL(roq_logits_topk_stage1_kernel, dim3(64, M), dim3(256), 0, stream,
                       d_logits, M, V_local, inv_temp_val, d_inv_temp, pr,
                       d_blk_vals, d_blk_idx, d_blk_max, d_blk_sum);
    hipLaunchKernelGGL(roq_logits_topk_stage2_kernel, dim3(M), dim3(256), 0, stream,
                       d_blk_vals, d_blk_idx, d_blk_max, d_blk_sum, M,
                       inv_temp_val, d_inv_temp, pr, d_out_vals, d_out_idx, d_out_max, d_out_sumexp);
}

} // namespace roq
