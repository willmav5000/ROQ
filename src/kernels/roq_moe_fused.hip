// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/lora.h"
#include "roq/hip_utils.h"
#include "roq/soa_repack.h"
#include <cfloat>

namespace roq {

namespace {

using moe_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float moe_fdot2(moe_f16x2_t a, moe_f16x2_t b, float acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
           fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

__device__ __forceinline__ float moe_dot32_l4_u4_fdot2(
    uint4 qw, const moe_f16x2_t* __restrict__ xh2_16, const moe_f16x2_t* __restrict__ s_lut) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_16 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_16 + 4);
    const uint4 x2 = *reinterpret_cast<const uint4*>(xh2_16 + 8);
    const uint4 x3 = *reinterpret_cast<const uint4*>(xh2_16 + 12);
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        moe_f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
        memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
        d = moe_fdot2(s_lut[(w      ) & 0xFFu], a0, d);
        d = moe_fdot2(s_lut[(w >>  8) & 0xFFu], a1, d);
        d = moe_fdot2(s_lut[(w >> 16) & 0xFFu], a2, d);
        d = moe_fdot2(s_lut[(w >> 24) & 0xFFu], a3, d);
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float moe_dot16_fp8_u4_fdot2(
    uint4 qw, const moe_f16x2_t* __restrict__ xh2_8, const uint16_t* __restrict__ s_fp8_h16) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_8 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_8 + 4);
    float d = 0.0f;
    auto step2 = [&](uint32_t w, uint32_t xv0, uint32_t xv1) {
        moe_f16x2_t wf0, wf1, xf0, xf1;
#if defined(__gfx1201__) || defined(__GFX12__)
        (void)s_fp8_h16;
        float2 fl, fh;
        asm volatile("v_cvt_pk_f32_fp8 %0, %1" : "=v"(fl) : "v"(w));
        asm volatile("v_cvt_pk_f32_fp8 %0, %1 op_sel:[1,0]" : "=v"(fh) : "v"(w));
        auto hl = __builtin_amdgcn_cvt_pkrtz(fl.x, fl.y);
        auto hh = __builtin_amdgcn_cvt_pkrtz(fh.x, fh.y);
        memcpy(&wf0, &hl, 4); memcpy(&wf1, &hh, 4);
#else
        uint32_t w0 = static_cast<uint32_t>(s_fp8_h16[(w      ) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8_h16[(w >>  8) & 0xFFu]) << 16);
        uint32_t w1 = static_cast<uint32_t>(s_fp8_h16[(w >> 16) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8_h16[(w >> 24) & 0xFFu]) << 16);
        memcpy(&wf0, &w0, 4); memcpy(&wf1, &w1, 4);
#endif
        memcpy(&xf0, &xv0, 4); memcpy(&xf1, &xv1, 4);
        d = moe_fdot2(wf0, xf0, d);
        d = moe_fdot2(wf1, xf1, d);
    };
    step2(qw.x, x0.x, x0.y); step2(qw.y, x0.z, x0.w);
    step2(qw.z, x1.x, x1.y); step2(qw.w, x1.z, x1.w);
    return d;
}

__device__ __forceinline__ float dev_fp8_to_f32_m(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v;
    float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ float dev_bf16_to_f32_m(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float wave32_sum_m(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

struct MoeQtPack {
    const __half* qt10;
    const __half* qt125_0;
    const __half* qt125_1;
    const __half* qt15;
    const __half* qt175_0;
    const __half* qt175_1;
    const __half* qt20;
    const __half* qt25;
    const __half* qt30;
};

__device__ __forceinline__ const moe_f16x2_t* moe_qt_lut0(Codec c, const MoeQtPack& qt) {
    if (c == Codec::ROQ_QT10)  return reinterpret_cast<const moe_f16x2_t*>(qt.qt10);
    if (c == Codec::ROQ_QT125) return reinterpret_cast<const moe_f16x2_t*>(qt.qt125_0);
    if (c == Codec::ROQ_QT15)  return reinterpret_cast<const moe_f16x2_t*>(qt.qt15);
    if (c == Codec::ROQ_QT175) return reinterpret_cast<const moe_f16x2_t*>(qt.qt175_0);
    if (c == Codec::ROQ_QT20)  return reinterpret_cast<const moe_f16x2_t*>(qt.qt20);
    if (c == Codec::ROQ_QT25)  return reinterpret_cast<const moe_f16x2_t*>(qt.qt25);
    return reinterpret_cast<const moe_f16x2_t*>(qt.qt30);
}

__device__ __forceinline__ const moe_f16x2_t* moe_qt_lut1(Codec c, const MoeQtPack& qt) {
    return (c == Codec::ROQ_QT125) ? reinterpret_cast<const moe_f16x2_t*>(qt.qt125_1)
                                   : reinterpret_cast<const moe_f16x2_t*>(qt.qt175_1);
}

template <int V_DIM, int B_BITS>
__device__ __forceinline__ float moe_dot128_qt_f4(
    const uint8_t* __restrict__ bp, const float4* __restrict__ x4,
    const moe_f16x2_t* __restrict__ q0, const moe_f16x2_t* __restrict__ q1) {
    constexpr int T_STEPS = 128 / V_DIM;
    constexpr int TOT_BITS = T_STEPS * B_BITS;
    constexpr uint32_t B_MASK = (1u << B_BITS) - 1u;
    constexpr int INIT_STEPS = (10 + B_BITS - 1) / B_BITS;
    auto rb = [&](int bit_pos) -> uint32_t {
        int byte_idx = bit_pos >> 3;
        int bit_off  = bit_pos & 7;
        uint32_t w = static_cast<uint32_t>(bp[byte_idx]) | (static_cast<uint32_t>(bp[byte_idx + 1]) << 8);
        return (w >> bit_off) & B_MASK;
    };
    uint32_t st = 0u;
    #pragma unroll
    for (int s = 0; s < INIT_STEPS; ++s) {
        st = ((st << B_BITS) | rb(TOT_BITS - (INIT_STEPS - s) * B_BITS)) & 1023u;
    }
    float acc = 0.0f;
    if constexpr (V_DIM == 2) {
        for (int t = 0; t < T_STEPS; t += 2) {
            float4 xv = x4[t >> 1];
            st = ((st << B_BITS) | rb(t * B_BITS)) & 1023u;
            moe_f16x2_t w0 = q0[st];
            st = ((st << B_BITS) | rb((t + 1) * B_BITS)) & 1023u;
            moe_f16x2_t w1 = q0[st];
            acc = fmaf(static_cast<float>(w0[0]), xv.x, fmaf(static_cast<float>(w0[1]), xv.y,
                  fmaf(static_cast<float>(w1[0]), xv.z, fmaf(static_cast<float>(w1[1]), xv.w, acc))));
        }
    } else {
        for (int t = 0; t < T_STEPS; ++t) {
            float4 xv = x4[t];
            st = ((st << B_BITS) | rb(t * B_BITS)) & 1023u;
            moe_f16x2_t w0 = q0[st], w1 = q1[st];
            acc = fmaf(static_cast<float>(w0[0]), xv.x, fmaf(static_cast<float>(w0[1]), xv.y,
                  fmaf(static_cast<float>(w1[0]), xv.z, fmaf(static_cast<float>(w1[1]), xv.w, acc))));
        }
    }
    return acc;
}

__device__ __forceinline__ float moe_wave32_qt_lane(
    const float* __restrict__ x, const uint8_t* __restrict__ blk_base,
    int row, int num_blocks, Codec codec, const MoeQtPack& qt, int lane) {
    const size_t blk_bytes = block_bytes_for_codec(codec);
    const moe_f16x2_t* q0 = moe_qt_lut0(codec, qt);
    const moe_f16x2_t* q1 = moe_qt_lut1(codec, qt);
    float acc = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* bp = blk_base + (static_cast<size_t>(row) * num_blocks + b) * blk_bytes;
        const float4* x4 = reinterpret_cast<const float4*>(x + (b << 7));
        if (codec == Codec::ROQ_QT10)       acc += moe_dot128_qt_f4<2, 2>(bp, x4, q0, nullptr);
        else if (codec == Codec::ROQ_QT125) acc += moe_dot128_qt_f4<4, 5>(bp, x4, q0, q1);
        else if (codec == Codec::ROQ_QT15)  acc += moe_dot128_qt_f4<2, 3>(bp, x4, q0, nullptr);
        else if (codec == Codec::ROQ_QT175) acc += moe_dot128_qt_f4<4, 7>(bp, x4, q0, q1);
        else if (codec == Codec::ROQ_QT20)  acc += moe_dot128_qt_f4<2, 4>(bp, x4, q0, nullptr);
        else if (codec == Codec::ROQ_QT25)  acc += moe_dot128_qt_f4<2, 5>(bp, x4, q0, nullptr);
        else                                acc += moe_dot128_qt_f4<2, 6>(bp, x4, q0, nullptr);
    }
    return acc;
}

template <int V_DIM, int B_BITS>
__device__ __forceinline__ void moe_dequant8_qt_to_f16(
    const uint8_t* __restrict__ bp, int pos_in_128,
    const moe_f16x2_t* __restrict__ q0, const moe_f16x2_t* __restrict__ q1,
    _Float16* __restrict__ dst8) {
    constexpr int T_STEPS = 128 / V_DIM;
    constexpr uint32_t B_MASK = (1u << B_BITS) - 1u;
    constexpr int INIT_STEPS = (10 + B_BITS - 1) / B_BITS;
    auto rb = [&](int bit_pos) -> uint32_t {
        int byte_idx = bit_pos >> 3;
        int bit_off  = bit_pos & 7;
        uint32_t w = static_cast<uint32_t>(bp[byte_idx]) | (static_cast<uint32_t>(bp[byte_idx + 1]) << 8);
        return (w >> bit_off) & B_MASK;
    };
    const int t0 = pos_in_128 / V_DIM;
    const int n_out = 8 / V_DIM;
    uint32_t st = 0u;
    #pragma unroll
    for (int s = 0; s < INIT_STEPS; ++s) {
        int step = (t0 - INIT_STEPS + s + T_STEPS) % T_STEPS;
        st = ((st << B_BITS) | rb(step * B_BITS)) & 1023u;
    }
    #pragma unroll
    for (int i = 0; i < n_out; ++i) {
        st = ((st << B_BITS) | rb((t0 + i) * B_BITS)) & 1023u;
        if constexpr (V_DIM == 2) {
            moe_f16x2_t w = q0[st];
            dst8[i * 2 + 0] = w[0];
            dst8[i * 2 + 1] = w[1];
        } else {
            moe_f16x2_t w0 = q0[st], w1 = q1[st];
            dst8[i * 4 + 0] = w0[0]; dst8[i * 4 + 1] = w0[1];
            dst8[i * 4 + 2] = w1[0]; dst8[i * 4 + 3] = w1[1];
        }
    }
}

// Vectorized, split-LDS-bank-conflict-free Wave32 per-lane partial row dot (caller reduces once with wave32_sum_m!)
__device__ __forceinline__ float wave32_row_dot_lane(
    const float* __restrict__ x,
    const void* __restrict__ mat_payload,
    int row, int N, int K, Codec codec,
    const uint32_t* __restrict__ s_cb4_lo, const uint32_t* __restrict__ s_cb4_hi,
    const uint32_t* __restrict__ s_cb4p_lo, const uint32_t* __restrict__ s_cb4p_hi,
    const __half2*  __restrict__ s_cb2,
    const float*    __restrict__ s_nf4,
    int lane,
    const MoeQtPack* qt = nullptr) {
    if (codec == Codec::BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(mat_payload) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (int k = lane << 2; k < K; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float4 xv = *reinterpret_cast<const float4*>(x + k);
            acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        return acc;
    }

    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(mat_payload)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(mat_payload) + rs_bytes;
    float acc = 0.0f;

    if (codec == Codec::ROQ_L2) {
        const BlockL2* row_blks = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 3;
        const int qgrp = lane & 7;
        const int g = qgrp >> 1;
        int b = 0;
        for (; b + 3 < num_blocks; b += 4) {
            const BlockL2* blk = row_blks + b + blk_sub;
            uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (qgrp << 2));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (qgrp << 4);
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t id = (idx4 >> (q * 8)) & 0xFFu;
                uint32_t lo = s_cb4_lo[id], hi = s_cb4_hi[id];
                __half2 h0, h1;
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float4 xv = *reinterpret_cast<const float4*>(x + kb + (q << 2));
                dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
            }
            acc = fmaf(dot, ms, acc);
        }
        const int blk_sub2 = lane >> 4;
        const int pair_in_blk = lane & 15; // 16 lanes * 2 quads = 32 quads = 128 weights per block!
        const int g2 = pair_in_blk >> 2;
        for (; b + 1 < num_blocks; b += 2) {
            const BlockL2* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kb = ((b + blk_sub2) << 7) + (pair_in_blk << 3);
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t id = (idx2 >> (q * 8)) & 0xFFu;
                uint32_t lo = s_cb4_lo[id], hi = s_cb4_hi[id];
                __half2 h0, h1;
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float4 xv = *reinterpret_cast<const float4*>(x + kb + (q << 2));
                dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
            }
            acc = fmaf(dot, ms, acc);
        }
        const int gt = lane >> 3;
        for (; b < num_blocks; ++b) {
            const BlockL2* blk = row_blks + b;
            uint32_t id = blk->idx[lane];
            uint32_t lo = s_cb4_lo[id], hi = s_cb4_hi[id];
            __half2 h0, h1;
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[gt]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* row_blks = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 3;
        const int qgrp = lane & 7;
        const int g = qgrp >> 1;
        const int sshift = (qgrp & 1) << 4;
        int b = 0;
        for (; b + 3 < num_blocks; b += 4) {
            const BlockL3* blk = row_blks + b + blk_sub;
            uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (qgrp << 2));
            uint32_t s16 = (blk->signs[g] >> sshift) & 0xFFFFu;
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (qgrp << 4);
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t id = (idx4 >> (q * 8)) & 0xFFu;
                uint32_t s4 = (s16 >> (q * 4)) & 0xFu;
                uint32_t lo = s_cb4p_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
                uint32_t hi = s_cb4p_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
                __half2 h0, h1;
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float4 xv = *reinterpret_cast<const float4*>(x + kb + (q << 2));
                dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
            }
            acc = fmaf(dot, ms, acc);
        }
        const int blk_sub2 = lane >> 4;
        const int pair_in_blk = lane & 15;
        const int g2 = pair_in_blk >> 2;
        const int sshift2 = (pair_in_blk & 3) << 3; // 8 sign bits for 2 quads (8 weights)!
        for (; b + 1 < num_blocks; b += 2) {
            const BlockL3* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            uint32_t s8 = (blk->signs[g2] >> sshift2) & 0xFFu;
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kb = ((b + blk_sub2) << 7) + (pair_in_blk << 3);
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t id = (idx2 >> (q * 8)) & 0xFFu;
                uint32_t s4 = (s8 >> (q * 4)) & 0xFu;
                uint32_t lo = s_cb4p_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
                uint32_t hi = s_cb4p_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
                __half2 h0, h1;
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float4 xv = *reinterpret_cast<const float4*>(x + kb + (q << 2));
                dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
            }
            acc = fmaf(dot, ms, acc);
        }
        const int gt = lane >> 3, sst = (lane & 7) << 2;
        for (; b < num_blocks; ++b) {
            const BlockL3* blk = row_blks + b;
            uint32_t id = blk->idx[lane];
            uint32_t s4 = (blk->signs[gt] >> sst) & 0xFu;
            uint32_t lo = s_cb4p_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
            uint32_t hi = s_cb4p_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
            __half2 h0, h1;
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[gt]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_INT) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        int b = 0;
        for (; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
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
        const int gt = lane >> 3, word_idx = lane >> 1, hi_half = lane & 1;
        for (; b < num_blocks; ++b) {
            const BlockL4Int* blk = row_blks + b;
            uint32_t qw = blk->q[word_idx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[gt]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(static_cast<float>(static_cast<int32_t>(nib4 << 28) >> 28), xv.x,
                        fmaf(static_cast<float>(static_cast<int32_t>(nib4 << 24) >> 28), xv.y,
                        fmaf(static_cast<float>(static_cast<int32_t>(nib4 << 20) >> 28), xv.z,
                             static_cast<float>(static_cast<int32_t>(nib4 << 16) >> 28) * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_NF4) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4;
        const int widx = lane & 15;
        const int g = widx >> 2;
        int b = 0;
        for (; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x + kb + 4);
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
        const int gt = lane >> 3, word_idx = lane >> 1, hi_half = lane & 1;
        for (; b < num_blocks; ++b) {
            const BlockL4Int* blk = row_blks + b;
            uint32_t qw = blk->q[word_idx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[gt]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(s_nf4[(nib4      ) & 0xFu], xv.x,
                        fmaf(s_nf4[(nib4 >>  4) & 0xFu], xv.y,
                        fmaf(s_nf4[(nib4 >>  8) & 0xFu], xv.z,
                             s_nf4[(nib4 >> 12) & 0xFu] * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_VQ) {
        const BlockL4VQ* row_blks = reinterpret_cast<const BlockL4VQ*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 3;
        const int pair_base = lane << 1;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockL4VQ* blk = row_blks + b;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + pair_base);
            float2 f0 = __half22float2(s_cb2[idx2 & 0xFFu]);
            float2 f1 = __half22float2(s_cb2[idx2 >> 8]);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            acc = fmaf(fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w))), ms, acc);
        }
    } else if (codec == Codec::ROQ_FP8M) {
        const BlockFP8M* row_blks = reinterpret_cast<const BlockFP8M*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 3;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockFP8M* blk = row_blks + b;
            const uint8_t* qp = blk->q + (lane << 2);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(dev_fp8_to_f32_m(qp[0]), xv.x,
                        fmaf(dev_fp8_to_f32_m(qp[1]), xv.y,
                        fmaf(dev_fp8_to_f32_m(qp[2]), xv.z, dev_fp8_to_f32_m(qp[3]) * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_NVFP4) {
        const BlockNVFP4* row_blks = reinterpret_cast<const BlockNVFP4*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 2, widx = lane >> 1, hi_half = lane & 1;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockNVFP4* blk = row_blks + b;
            uint32_t qw = blk->q[widx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(kFP4E2M1[(nib4      ) & 0xFu], xv.x,
                        fmaf(kFP4E2M1[(nib4 >>  4) & 0xFu], xv.y,
                        fmaf(kFP4E2M1[(nib4 >>  8) & 0xFu], xv.z,
                             kFP4E2M1[(nib4 >> 12) & 0xFu] * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (is_qt_codec(codec) && qt != nullptr) {
        acc = moe_wave32_qt_lane(x, blk_base, row, num_blocks, codec, *qt, lane);
    }
    return acc * super_scale;
}

__device__ __forceinline__ float wave32_row_dot_fast(
    const float* __restrict__ x,
    const void* __restrict__ mat_payload,
    int row, int N, int K, Codec codec,
    const uint32_t* __restrict__ s_cb4_lo, const uint32_t* __restrict__ s_cb4_hi,
    const uint32_t* __restrict__ s_cb4p_lo, const uint32_t* __restrict__ s_cb4p_hi,
    const __half2*  __restrict__ s_cb2,
    const float*    __restrict__ s_nf4,
    int lane,
    const MoeQtPack* qt = nullptr) {
    return wave32_sum_m(wave32_row_dot_lane(x, mat_payload, row, N, K, codec,
                                            s_cb4_lo, s_cb4_hi, s_cb4p_lo, s_cb4p_hi, s_cb2, s_nf4, lane, qt));
}

// Lean routed-expert dot helper ({ROQ_L2, ROQ_L3, ROQ_L4_NF4, ROQ_L4_INT, ROQ_NVFP4, ROQ_QT*})
__device__ __forceinline__ float wave32_row_dot_routed_lane(
    const float* __restrict__ x,
    const void* __restrict__ mat_payload,
    int row, int N, int K, Codec codec,
    const uint32_t* __restrict__ s_cb4_lo, const uint32_t* __restrict__ s_cb4_hi,
    const uint32_t* __restrict__ s_cb4p_lo, const uint32_t* __restrict__ s_cb4p_hi,
    const float*    __restrict__ s_nf4,
    int lane,
    const MoeQtPack* qt = nullptr) {
    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(mat_payload)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(mat_payload) + rs_bytes;
    float acc = 0.0f;

    if (codec == Codec::ROQ_L4_NF4) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x + kb + 4);
            float dot = fmaf(s_nf4[(qw      ) & 0xFu], x0.x, fmaf(s_nf4[(qw >>  4) & 0xFu], x0.y,
                        fmaf(s_nf4[(qw >>  8) & 0xFu], x0.z, fmaf(s_nf4[(qw >> 12) & 0xFu], x0.w,
                        fmaf(s_nf4[(qw >> 16) & 0xFu], x1.x, fmaf(s_nf4[(qw >> 20) & 0xFu], x1.y,
                        fmaf(s_nf4[(qw >> 24) & 0xFu], x1.z,      s_nf4[(qw >> 28) & 0xFu] * x1.w)))))));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* row_blks = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2, sshift2 = (pair_in_blk & 3) << 3;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL3* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            uint32_t s8 = (blk->signs[g2] >> sshift2) & 0xFFu;
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kb = ((b + blk_sub2) << 7) + (pair_in_blk << 3);
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t id = (idx2 >> (q * 8)) & 0xFFu;
                uint32_t s4 = (s8 >> (q * 4)) & 0xFu;
                uint32_t lo = s_cb4p_lo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
                uint32_t hi = s_cb4p_hi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
                __half2 h0, h1;
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float4 xv = *reinterpret_cast<const float4*>(x + kb + (q << 2));
                dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
            }
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L2) {
        const BlockL2* row_blks = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL2* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kb = ((b + blk_sub2) << 7) + (pair_in_blk << 3);
            float dot = 0.0f;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t id = (idx2 >> (q * 8)) & 0xFFu;
                uint32_t lo = s_cb4_lo[id], hi = s_cb4_hi[id];
                __half2 h0, h1;
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float4 xv = *reinterpret_cast<const float4*>(x + kb + (q << 2));
                dot = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, dot))));
            }
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_INT) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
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
    } else if (codec == Codec::ROQ_NVFP4) {
        const BlockNVFP4* row_blks = reinterpret_cast<const BlockNVFP4*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 2, widx = lane >> 1, hi_half = lane & 1;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockNVFP4* blk = row_blks + b;
            uint32_t qw = blk->q[widx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(kFP4E2M1[(nib4      ) & 0xFu], xv.x,
                        fmaf(kFP4E2M1[(nib4 >>  4) & 0xFu], xv.y,
                        fmaf(kFP4E2M1[(nib4 >>  8) & 0xFu], xv.z,
                             kFP4E2M1[(nib4 >> 12) & 0xFu] * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (is_qt_codec(codec) && qt != nullptr) {
        acc = moe_wave32_qt_lane(x, blk_base, row, num_blocks, codec, *qt, lane);
    }
    return acc * super_scale;
}

// Lean shared-expert dot helper (ONLY {ROQ_FP8M, ROQ_L4_NF4, ROQ_L4_INT, BF16})
__device__ __forceinline__ float wave32_row_dot_shared_lane(
    const float* __restrict__ x,
    const void* __restrict__ mat_payload,
    int row, int N, int K, Codec codec,
    const float* __restrict__ s_nf4,
    int lane,
    const MoeQtPack* qt = nullptr) {
    if (codec == Codec::BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(mat_payload) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (int k = lane << 2; k < K; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
            float4 xv = *reinterpret_cast<const float4*>(x + k);
            acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        return acc;
    }
    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(mat_payload)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(mat_payload) + rs_bytes;
    float acc = 0.0f;
    if (codec == Codec::ROQ_FP8M) {
        const BlockFP8M* row_blks = reinterpret_cast<const BlockFP8M*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 3;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockFP8M* blk = row_blks + b;
            const uint8_t* qp = blk->q + (lane << 2);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(dev_fp8_to_f32_m(qp[0]), xv.x,
                        fmaf(dev_fp8_to_f32_m(qp[1]), xv.y,
                        fmaf(dev_fp8_to_f32_m(qp[2]), xv.z, dev_fp8_to_f32_m(qp[3]) * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_NF4) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x + kb + 4);
            float dot = fmaf(s_nf4[(qw      ) & 0xFu], x0.x, fmaf(s_nf4[(qw >>  4) & 0xFu], x0.y,
                        fmaf(s_nf4[(qw >>  8) & 0xFu], x0.z, fmaf(s_nf4[(qw >> 12) & 0xFu], x0.w,
                        fmaf(s_nf4[(qw >> 16) & 0xFu], x1.x, fmaf(s_nf4[(qw >> 20) & 0xFu], x1.y,
                        fmaf(s_nf4[(qw >> 24) & 0xFu], x1.z,      s_nf4[(qw >> 28) & 0xFu] * x1.w)))))));
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_INT) {
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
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
    } else if (codec == Codec::ROQ_NVFP4) {
        const BlockNVFP4* row_blks = reinterpret_cast<const BlockNVFP4*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int g = lane >> 2, widx = lane >> 1, hi_half = lane & 1;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockNVFP4* blk = row_blks + b;
            uint32_t qw = blk->q[widx];
            uint32_t nib4 = hi_half ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            float4 xv = *reinterpret_cast<const float4*>(x + (b << 7) + (lane << 2));
            float dot = fmaf(kFP4E2M1[(nib4      ) & 0xFu], xv.x,
                        fmaf(kFP4E2M1[(nib4 >>  4) & 0xFu], xv.y,
                        fmaf(kFP4E2M1[(nib4 >>  8) & 0xFu], xv.z,
                             kFP4E2M1[(nib4 >> 12) & 0xFu] * xv.w)));
            acc = fmaf(dot, ms, acc);
        }
    } else if (is_qt_codec(codec) && qt != nullptr) {
        acc = moe_wave32_qt_lane(x, blk_base, row, num_blocks, codec, *qt, lane);
    }
    return acc * super_scale;
}

__device__ __forceinline__ float4 wave32_fwht128_moe(float4 xv, int lane, uint32_t seed) {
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

} // namespace

// Stage 1: 64-CU parallel router GEMV + optional fused shared_e_gate (eliminates 40 launches/tok!)
__global__ __launch_bounds__(128)
void moe_router_logits_kernel(const float* __restrict__ hidden,
                              const uint16_t* __restrict__ gate_w_bf16,
                              float* __restrict__ router_logits,
                              int num_tokens, int hidden_size, int num_experts,
                              const uint16_t* __restrict__ shared_egate_bf16,
                              float* __restrict__ shared_gate_out) {
    const int tok = blockIdx.y;
    const int wid = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + wid;
    if (tok >= num_tokens) return;

    const float* x = hidden + static_cast<size_t>(tok) * hidden_size;
    if (e < num_experts) {
        const uint16_t* w = gate_w_bf16 + static_cast<size_t>(e) * hidden_size;
        float acc = 0.0f;
        for (int k = lane << 2; k < hidden_size; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
            float4 xv = *reinterpret_cast<const float4*>(x + k);
            acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        acc = wave32_sum_m(acc);
        if (lane == 0) router_logits[static_cast<size_t>(tok) * num_experts + e] = acc;
    } else if (e == num_experts && shared_egate_bf16 != nullptr && shared_gate_out != nullptr) {
        float acc = 0.0f;
        for (int k = lane << 2; k < hidden_size; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(shared_egate_bf16 + k);
            float4 xv = *reinterpret_cast<const float4*>(x + k);
            acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        acc = wave32_sum_m(acc);
        if (lane == 0) shared_gate_out[tok] = acc;
    }
}

// Stage 2: Parallel 256-thread softmax + Wave32 parallel top-8 selection + optional fused FWHT-128 (~2 us!)
__global__ __launch_bounds__(256)
void moe_router_topk_kernel(const float* __restrict__ router_logits,
                            int32_t* __restrict__ topk_ids,
                            float* __restrict__ topk_weights,
                            int num_tokens, int num_experts, int top_k,
                            const float* __restrict__ hidden,
                            int hidden_size,
                            float* __restrict__ out_hidden_rot,
                            uint32_t rot_seed) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    if (tok >= num_tokens) return;

    __shared__ float s_val[256];
    __shared__ float s_wred[8];
    __shared__ float s_gmax;
    __shared__ float s_inv_sm;
    __shared__ int32_t s_widx[8];

    float v = (tid < num_experts) ? router_logits[static_cast<size_t>(tok) * num_experts + tid] : -FLT_MAX;

    // 1. Parallel max across 256 threads
    float mx = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_wred[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? s_wred[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor(bm, off, 32));
        if (lane == 0) s_gmax = bm;
    }
    __syncthreads();
    const float global_max = s_gmax;

    // 2. Parallel exp & sum
    float p = (tid < num_experts) ? __expf(v - global_max) : 0.0f;
    float sm = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor(sm, off, 32);
    if (lane == 0) s_wred[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float bs = (lane < 8) ? s_wred[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bs += __shfl_xor(bs, off, 32);
        if (lane == 0) s_inv_sm = 1.0f / bs;
    }
    __syncthreads();
    p *= s_inv_sm;
    s_val[tid] = p;
    __syncthreads();

    // 3. 8 iterations of parallel 256-thread argmax (only 8 wave reductions total -> ~1.5 us!)
    __shared__ float s_top_w[8];
    __shared__ int32_t s_top_i[8];
    for (int k = 0; k < top_k; ++k) {
        float cv = s_val[tid];
        int32_t ci = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(cv, off, 32);
            int32_t pi = __shfl_down(ci, off, 32);
            if (pv > cv) { cv = pv; ci = pi; }
        }
        if (lane == 0) { s_wred[wid] = cv; s_widx[wid] = ci; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_wred[lane] : -1.0f;
            int32_t bi = (lane < 8) ? s_widx[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                if (pv > bv) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                s_top_w[k] = bv;
                s_top_i[k] = bi;
                s_val[bi] = -1.0f;
            }
        }
        __syncthreads();
    }

    if (tid < top_k) {
        float sum8 = 0.0f;
        for (int k = 0; k < top_k; ++k) sum8 += s_top_w[k];
        float inv8 = (sum8 > 0.0f) ? (1.0f / sum8) : 1.0f;
        topk_ids[tok * top_k + tid] = s_top_i[tid];
        topk_weights[tok * top_k + tid] = s_top_w[tid] * inv8;
    }

    // 4. Optional fused FWHT-128 of hidden[tok, hidden_size] -> eliminates 40 fwht128 launches/tok!
    if (out_hidden_rot != nullptr && rot_seed != 0 && hidden != nullptr) {
        const float* x_in  = hidden + static_cast<size_t>(tok) * hidden_size;
        float*       x_out = out_hidden_rot + static_cast<size_t>(tok) * hidden_size;
        const int num_blocks = hidden_size >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_in + kb);
            xv = wave32_fwht128_moe(xv, lane, rot_seed);
            *reinterpret_cast<float4*>(x_out + kb) = xv;
        }
    }
}

__global__ __launch_bounds__(256)
void roq_moe_gate_up_silu_kernel(const float* __restrict__ x_rot,
                                 const int32_t* __restrict__ topk_ids,
                                 const void* __restrict__ gate_up_payload,
                                 Codec gate_up_codec,
                                 const __half* __restrict__ cb_4d,
                                 const __half* __restrict__ cb_4d_pos,
                                 const __half* __restrict__ cb_2d,
                                 float* __restrict__ scratch_inter,
                                 int num_tokens, int hidden_size, int inter_size,
                                 int top_k,
                                 const float* __restrict__ x_raw_shared,
                                 const void* __restrict__ shared_gate_w,
                                 const void* __restrict__ shared_up_w,
                                 Codec shared_codec, uint32_t shared_gu_seed,
                                 MoeQtPack qt) {
    // Compact unified codebook LDS (2 KB instead of 5 KB -> higher CU occupancy!) + 64B NF4 LUT
    __shared__ uint32_t s_cb_lo[256];
    __shared__ uint32_t s_cb_hi[256];
    __shared__ float    s_nf4[16];
    __shared__ float    s_x[2048];
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];

    const int slots_per_tok = shared_gate_w ? (top_k + 1) : top_k;
    const int pair_idx = blockIdx.y;
    const int tok = pair_idx / slots_per_tok;
    const int slot = pair_idx % slots_per_tok;
    const bool is_shared = (slot == top_k);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const void* e_payload = nullptr;
    Codec e_codec = is_shared ? shared_codec : gate_up_codec;
    if (!is_shared) {
        const int expert_id = topk_ids[tok * top_k + slot];
        if (gate_up_codec == Codec::EXPERT_MIXED) {
            const ExpertSlice* slices = static_cast<const ExpertSlice*>(gate_up_payload);
            e_codec = static_cast<Codec>(slices[expert_id].codec);
            e_payload = static_cast<const uint8_t*>(gate_up_payload) + slices[expert_id].rel_offset;
        } else {
            size_t stride = matrix_payload_bytes(2 * inter_size, hidden_size, gate_up_codec);
            e_payload = static_cast<const uint8_t*>(gate_up_payload) + static_cast<size_t>(expert_id) * stride;
        }
    }

    if (e_codec == Codec::ROQ_L2 && cb_4d) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d);
        s_cb_lo[threadIdx.x] = p[threadIdx.x * 2 + 0];
        s_cb_hi[threadIdx.x] = p[threadIdx.x * 2 + 1];
    } else if (e_codec == Codec::ROQ_L3 && cb_4d_pos) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d_pos);
        s_cb_lo[threadIdx.x] = p[threadIdx.x * 2 + 0];
        s_cb_hi[threadIdx.x] = p[threadIdx.x * 2 + 1];
    } else if (e_codec == Codec::ROQ_L4_VQ && cb_2d) {
        reinterpret_cast<__half2*>(s_cb_lo)[threadIdx.x] = reinterpret_cast<const __half2*>(cb_2d)[threadIdx.x];
    }

    if (!is_shared) {
        const float* x_g = x_rot + static_cast<size_t>(tok) * hidden_size;
        for (int i = threadIdx.x; i < (hidden_size >> 2); i += 256) {
            reinterpret_cast<float4*>(s_x)[i] = reinterpret_cast<const float4*>(x_g)[i];
        }
    } else {
        // Shared expert: load raw x and apply FWHT-128 once in LDS across 8 warps!
        const float* x_g = x_raw_shared + static_cast<size_t>(tok) * hidden_size;
        const int num_blocks = hidden_size >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_g + kb);
            if (shared_gu_seed != 0 && shared_codec != Codec::BF16) {
                xv = wave32_fwht128_moe(xv, lane, shared_gu_seed);
            }
            *reinterpret_cast<float4*>(s_x + kb) = xv;
        }
    }
    __syncthreads();

    const int ch = blockIdx.x * 8 + wid;
    if (ch >= inter_size) return;

    float g_val, u_val;
    const __half2* s_cb2_ptr = reinterpret_cast<const __half2*>(s_cb_lo);
    if (!is_shared && (e_codec == Codec::ROQ_L4_NF4 || e_codec == Codec::ROQ_L4_INT)) {
        // Fused single-pass gate + up (reads s_x ONCE and overlaps BOTH HBM loads in parallel!)
        const int num_blocks = hidden_size >> 7;
        const size_t rs_bytes = row_scales_padded_bytes(2 * inter_size, e_codec);
        const float* rs = static_cast<const float*>(e_payload);
        const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(static_cast<const uint8_t*>(e_payload) + rs_bytes);
        const BlockL4Int* g_blks = blks + static_cast<size_t>(ch) * num_blocks;
        const BlockL4Int* u_blks = blks + static_cast<size_t>(inter_size + ch) * num_blocks;
        const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;
        float ga = 0.0f, ua = 0.0f;
        for (int b = 0; b < num_blocks; b += 2) {
            const BlockL4Int* gb = g_blks + b + blk_sub;
            const BlockL4Int* ub = u_blks + b + blk_sub;
            uint32_t gqw = gb->q[widx];
            uint32_t uqw = ub->q[widx];
            float gms = dev_fp8_to_f32_m(gb->micro_scales[g]);
            float ums = dev_fp8_to_f32_m(ub->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(s_x + kb);
            float4 x1 = *reinterpret_cast<const float4*>(s_x + kb + 4);
            if (e_codec == Codec::ROQ_L4_NF4) {
                float gd = fmaf(s_nf4[(gqw      )&15], x0.x, fmaf(s_nf4[(gqw >>  4)&15], x0.y,
                           fmaf(s_nf4[(gqw >>  8)&15], x0.z, fmaf(s_nf4[(gqw >> 12)&15], x0.w,
                           fmaf(s_nf4[(gqw >> 16)&15], x1.x, fmaf(s_nf4[(gqw >> 20)&15], x1.y,
                           fmaf(s_nf4[(gqw >> 24)&15], x1.z,      s_nf4[(gqw >> 28)&15] * x1.w)))))));
                float ud = fmaf(s_nf4[(uqw      )&15], x0.x, fmaf(s_nf4[(uqw >>  4)&15], x0.y,
                           fmaf(s_nf4[(uqw >>  8)&15], x0.z, fmaf(s_nf4[(uqw >> 12)&15], x0.w,
                           fmaf(s_nf4[(uqw >> 16)&15], x1.x, fmaf(s_nf4[(uqw >> 20)&15], x1.y,
                           fmaf(s_nf4[(uqw >> 24)&15], x1.z,      s_nf4[(uqw >> 28)&15] * x1.w)))))));
                ga = fmaf(gd, gms, ga);
                ua = fmaf(ud, ums, ua);
            } else {
                float gd = fmaf(static_cast<float>(static_cast<int32_t>(gqw << 28) >> 28), x0.x,
                           fmaf(static_cast<float>(static_cast<int32_t>(gqw << 24) >> 28), x0.y,
                           fmaf(static_cast<float>(static_cast<int32_t>(gqw << 20) >> 28), x0.z,
                           fmaf(static_cast<float>(static_cast<int32_t>(gqw << 16) >> 28), x0.w,
                           fmaf(static_cast<float>(static_cast<int32_t>(gqw << 12) >> 28), x1.x,
                           fmaf(static_cast<float>(static_cast<int32_t>(gqw <<  8) >> 28), x1.y,
                           fmaf(static_cast<float>(static_cast<int32_t>(gqw <<  4) >> 28), x1.z,
                                static_cast<float>(static_cast<int32_t>(gqw      ) >> 28) * x1.w)))))));
                float ud = fmaf(static_cast<float>(static_cast<int32_t>(uqw << 28) >> 28), x0.x,
                           fmaf(static_cast<float>(static_cast<int32_t>(uqw << 24) >> 28), x0.y,
                           fmaf(static_cast<float>(static_cast<int32_t>(uqw << 20) >> 28), x0.z,
                           fmaf(static_cast<float>(static_cast<int32_t>(uqw << 16) >> 28), x0.w,
                           fmaf(static_cast<float>(static_cast<int32_t>(uqw << 12) >> 28), x1.x,
                           fmaf(static_cast<float>(static_cast<int32_t>(uqw <<  8) >> 28), x1.y,
                           fmaf(static_cast<float>(static_cast<int32_t>(uqw <<  4) >> 28), x1.z,
                                static_cast<float>(static_cast<int32_t>(uqw      ) >> 28) * x1.w)))))));
                ga = fmaf(gd, gms, ga);
                ua = fmaf(ud, ums, ua);
            }
        }
        g_val = wave32_sum_m(ga) * rs[ch];
        u_val = wave32_sum_m(ua) * rs[inter_size + ch];
    } else if (!is_shared) {
        g_val = wave32_row_dot_fast(s_x, e_payload, ch, 2 * inter_size, hidden_size, e_codec,
                                    s_cb_lo, s_cb_hi, s_cb_lo, s_cb_hi, s_cb2_ptr, s_nf4, lane, &qt);
        u_val = wave32_row_dot_fast(s_x, e_payload, inter_size + ch, 2 * inter_size, hidden_size, e_codec,
                                    s_cb_lo, s_cb_hi, s_cb_lo, s_cb_hi, s_cb2_ptr, s_nf4, lane, &qt);
    } else {
        g_val = wave32_row_dot_fast(s_x, shared_gate_w, ch, inter_size, hidden_size, shared_codec,
                                    s_cb_lo, s_cb_hi, s_cb_lo, s_cb_hi, s_cb2_ptr, s_nf4, lane, &qt);
        u_val = wave32_row_dot_fast(s_x, shared_up_w,   ch, inter_size, hidden_size, shared_codec,
                                    s_cb_lo, s_cb_hi, s_cb_lo, s_cb_hi, s_cb2_ptr, s_nf4, lane, &qt);
    }

    if (lane == 0) {
        scratch_inter[static_cast<size_t>(pair_idx) * inter_size + ch] = silu_f(g_val) * u_val;
    }
}

// Dynamic-LDS templated MoE down-reduce: shrinks LDS from 23KB -> 9KB on TP=2 (2x higher occupancy!)
template <bool USE_VQ>
__global__ __launch_bounds__(256)
void roq_moe_down_reduce_tpl(const float* __restrict__ inter_in,
                             const int32_t* __restrict__ topk_ids,
                             const float* __restrict__ topk_weights,
                             const void* __restrict__ down_payload,
                             Codec down_codec,
                             uint32_t down_fwht_seed,
                             const __half* __restrict__ cb_4d,
                             const __half* __restrict__ cb_4d_pos,
                             const __half* __restrict__ cb_2d,
                             float* __restrict__ out,
                             int num_tokens, int hidden_size, int inter_size,
                             int top_k, bool accumulate,
                             const void* __restrict__ shared_down_w,
                             Codec shared_codec, uint32_t shared_dn_seed,
                             const float* __restrict__ shared_gate_logit,
                             MoeQtPack qt) {
    extern __shared__ uint8_t dyn_smem[];
    float* s_inter = reinterpret_cast<float*>(dyn_smem);
    uint32_t* s_cb4_lo  = nullptr;
    uint32_t* s_cb4_hi  = nullptr;
    uint32_t* s_cb4p_lo = nullptr;
    uint32_t* s_cb4p_hi = nullptr;
    __half2*  s_cb2     = nullptr;

    const int slots_per_tok = shared_down_w ? (top_k + 1) : top_k;
    if constexpr (USE_VQ) {
        uint8_t* p_cb = dyn_smem + static_cast<size_t>(slots_per_tok) * inter_size * sizeof(float);
        s_cb4_lo  = reinterpret_cast<uint32_t*>(p_cb);
        s_cb4_hi  = s_cb4_lo + 256;
        s_cb4p_lo = s_cb4_hi + 256;
        s_cb4p_hi = s_cb4p_lo + 256;
        s_cb2     = reinterpret_cast<__half2*>(s_cb4p_hi + 256);
        if (cb_4d) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d);
            s_cb4_lo[threadIdx.x] = p[threadIdx.x * 2 + 0];
            s_cb4_hi[threadIdx.x] = p[threadIdx.x * 2 + 1];
        }
        if (cb_4d_pos) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d_pos);
            s_cb4p_lo[threadIdx.x] = p[threadIdx.x * 2 + 0];
            s_cb4p_hi[threadIdx.x] = p[threadIdx.x * 2 + 1];
        }
        if (cb_2d) s_cb2[threadIdx.x] = reinterpret_cast<const __half2*>(cb_2d)[threadIdx.x];
    }

    __shared__ float s_nf4[16];
    __shared__ const void* s_epayload[8];
    __shared__ uint32_t s_ecodec[8];
    __shared__ float s_wroute[8];
    __shared__ float s_sh_gate;

    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];

    const int tok = blockIdx.y;
    if (threadIdx.x < static_cast<unsigned>(top_k)) {
        const int k = threadIdx.x;
        const int expert_id = topk_ids[tok * top_k + k];
        s_wroute[k] = topk_weights[tok * top_k + k];
        if (down_codec == Codec::EXPERT_MIXED) {
            const ExpertSlice* slices = static_cast<const ExpertSlice*>(down_payload);
            s_ecodec[k] = slices[expert_id].codec;
            s_epayload[k] = static_cast<const uint8_t*>(down_payload) + slices[expert_id].rel_offset;
        } else {
            size_t stride = matrix_payload_bytes(hidden_size, inter_size, down_codec);
            s_ecodec[k] = static_cast<uint32_t>(down_codec);
            s_epayload[k] = static_cast<const uint8_t*>(down_payload) + static_cast<size_t>(expert_id) * stride;
        }
    }
    if (threadIdx.x == 0 && shared_down_w != nullptr && shared_gate_logit != nullptr) {
        s_sh_gate = 1.0f / (1.0f + __expf(-shared_gate_logit[tok]));
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blks_per_slot = inter_size >> 7;
    const int total_blks = slots_per_tok * blks_per_slot;

    // Load & inline-FWHT-128 all active intermediate vectors into LDS across 8 warps!
    const float* tok_inter = inter_in + static_cast<size_t>(tok) * slots_per_tok * inter_size;
    for (int tb = wid; tb < total_blks; tb += 8) {
        int slot = tb / blks_per_slot;
        int blk  = tb % blks_per_slot;
        int off  = slot * inter_size + (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(tok_inter + off);
        uint32_t seed = (slot == top_k) ? shared_dn_seed : down_fwht_seed;
        if (seed != 0) xv = wave32_fwht128_moe(xv, lane, seed);
        *reinterpret_cast<float4*>(s_inter + off) = xv;
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    if (row >= hidden_size) return;

    // Accumulate all 8 routed experts + shared expert per-lane, then ONE single wave32_sum!
    float lane_sum = 0.0f;
    if constexpr (USE_VQ) {
        for (int k = 0; k < top_k; ++k) {
            const float* x_e = s_inter + k * inter_size;
            float val = wave32_row_dot_routed_lane(x_e, s_epayload[k], row, hidden_size, inter_size,
                                                   static_cast<Codec>(s_ecodec[k]),
                                                   s_cb4_lo, s_cb4_hi, s_cb4p_lo, s_cb4p_hi, s_nf4, lane, &qt);
            lane_sum = fmaf(val, s_wroute[k], lane_sum);
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            const float* x_e = s_inter + k * inter_size;
            Codec ek = static_cast<Codec>(s_ecodec[k]);
            float val = (is_qt_codec(ek) || ek == Codec::ROQ_NVFP4)
                ? wave32_row_dot_routed_lane(x_e, s_epayload[k], row, hidden_size, inter_size, ek,
                                             s_cb4_lo, s_cb4_hi, s_cb4p_lo, s_cb4p_hi, s_nf4, lane, &qt)
                : wave32_row_dot_shared_lane(x_e, s_epayload[k], row, hidden_size, inter_size,
                                             ek, s_nf4, lane);
            lane_sum = fmaf(val, s_wroute[k], lane_sum);
        }
    }

    if (shared_down_w != nullptr && shared_gate_logit != nullptr) {
        const float* x_sh = s_inter + top_k * inter_size;
        float sh_val = (is_qt_codec(shared_codec) || shared_codec == Codec::ROQ_NVFP4)
            ? wave32_row_dot_routed_lane(x_sh, shared_down_w, row, hidden_size, inter_size, shared_codec,
                                         s_cb4_lo, s_cb4_hi, s_cb4p_lo, s_cb4p_hi, s_nf4, lane, &qt)
            : wave32_row_dot_shared_lane(x_sh, shared_down_w, row, hidden_size, inter_size,
                                         shared_codec, s_nf4, lane);
        lane_sum = fmaf(sh_val, s_sh_gate, lane_sum);
    }

    float sum = wave32_sum_m(lane_sum);
    if (lane == 0) {
        if (accumulate) out[static_cast<size_t>(tok) * hidden_size + row] += sum;
        else            out[static_cast<size_t>(tok) * hidden_size + row]  = sum;
    }
}

// Dedicated ultra-low-VGPR (<36 VGPR) homogeneous ROQ_L4_NF4 MoE Down-Reduce (100% of ROQ-Max!)
__global__ __launch_bounds__(256)
void roq_moe_down_reduce_nf4_kernel(const float* __restrict__ inter_in,
                                    const int32_t* __restrict__ topk_ids,
                                    const float* __restrict__ topk_weights,
                                    const void* __restrict__ down_payload,
                                    uint32_t down_fwht_seed,
                                    float* __restrict__ out,
                                    int num_tokens, int hidden_size, int inter_size,
                                    int top_k, bool accumulate,
                                    const void* __restrict__ shared_down_w,
                                    Codec shared_codec, uint32_t shared_dn_seed,
                                    const float* __restrict__ shared_gate_logit) {
    extern __shared__ uint8_t dyn_smem[];
    float* s_inter = reinterpret_cast<float*>(dyn_smem);
    __shared__ float s_nf4[16];
    __shared__ const uint8_t* s_epayload[8];
    __shared__ float s_wroute[8];
    __shared__ float s_sh_gate;

    if (threadIdx.x < 16) s_nf4[threadIdx.x] = kRoqNF4Levels[threadIdx.x];

    const int tok = blockIdx.y;
    const size_t e_stride = matrix_payload_bytes(hidden_size, inter_size, Codec::ROQ_L4_NF4);
    if (threadIdx.x < static_cast<unsigned>(top_k)) {
        const int k = threadIdx.x;
        const int expert_id = topk_ids[tok * top_k + k];
        s_wroute[k] = topk_weights[tok * top_k + k];
        s_epayload[k] = static_cast<const uint8_t*>(down_payload) + static_cast<size_t>(expert_id) * e_stride;
    }
    if (threadIdx.x == 0 && shared_down_w != nullptr && shared_gate_logit != nullptr) {
        s_sh_gate = 1.0f / (1.0f + __expf(-shared_gate_logit[tok]));
    }

    const int slots_per_tok = shared_down_w ? (top_k + 1) : top_k;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blks_per_slot = inter_size >> 7;
    const int total_blks = slots_per_tok * blks_per_slot;

    const float* tok_inter = inter_in + static_cast<size_t>(tok) * slots_per_tok * inter_size;
    for (int tb = wid; tb < total_blks; tb += 8) {
        int slot = tb / blks_per_slot;
        int blk  = tb % blks_per_slot;
        int off  = slot * inter_size + (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(tok_inter + off);
        uint32_t seed = (slot == top_k) ? shared_dn_seed : down_fwht_seed;
        if (seed != 0) xv = wave32_fwht128_moe(xv, lane, seed);
        *reinterpret_cast<float4*>(s_inter + off) = xv;
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + wid;
    if (row >= hidden_size) return;

    const size_t rs_bytes = row_scales_padded_bytes(hidden_size, Codec::ROQ_L4_NF4);
    const int num_blocks = inter_size >> 7;
    const int blk_sub = lane >> 4, widx = lane & 15, g = widx >> 2;

    float lane_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float* x_e = s_inter + k * inter_size;
        const uint8_t* ep = s_epayload[k];
        const float super_scale = reinterpret_cast<const float*>(ep)[row] * s_wroute[k];
        const BlockL4Int* row_blks = reinterpret_cast<const BlockL4Int*>(ep + rs_bytes) + static_cast<size_t>(row) * num_blocks;
        float acc = 0.0f;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4Int* blk = row_blks + b + blk_sub;
            uint32_t qw = blk->q[widx];
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
            const int kb = ((b + blk_sub) << 7) + (widx << 3);
            float4 x0 = *reinterpret_cast<const float4*>(x_e + kb);
            float4 x1 = *reinterpret_cast<const float4*>(x_e + kb + 4);
            float dot = fmaf(s_nf4[(qw      ) & 0xFu], x0.x, fmaf(s_nf4[(qw >>  4) & 0xFu], x0.y,
                        fmaf(s_nf4[(qw >>  8) & 0xFu], x0.z, fmaf(s_nf4[(qw >> 12) & 0xFu], x0.w,
                        fmaf(s_nf4[(qw >> 16) & 0xFu], x1.x, fmaf(s_nf4[(qw >> 20) & 0xFu], x1.y,
                        fmaf(s_nf4[(qw >> 24) & 0xFu], x1.z,      s_nf4[(qw >> 28) & 0xFu] * x1.w)))))));
            acc = fmaf(dot, ms, acc);
        }
        lane_sum = fmaf(acc, super_scale, lane_sum);
    }

    if (shared_down_w != nullptr && shared_gate_logit != nullptr) {
        const float* x_sh = s_inter + top_k * inter_size;
        float sh_val = wave32_row_dot_shared_lane(x_sh, shared_down_w, row, hidden_size, inter_size,
                                                  shared_codec, s_nf4, lane);
        lane_sum = fmaf(sh_val, s_sh_gate, lane_sum);
    }

    float sum = wave32_sum_m(lane_sum);
    if (lane == 0) {
        if (accumulate) out[static_cast<size_t>(tok) * hidden_size + row] += sum;
        else            out[static_cast<size_t>(tok) * hidden_size + row]  = sum;
    }
}

// Single-launch M=1 Fused MoE Router (65-block GEMV + shared_e_gate + atomic last-block Top-8 + FWHT-128!)
// Eliminates ALL 40 moe_router_topk_kernel launches per token (-250 us/tok)!
__global__ __launch_bounds__(128)
void moe_router_fused_m1_kernel(const float* __restrict__ hidden,
                                const uint16_t* __restrict__ gate_w_bf16,
                                float* __restrict__ router_logits,
                                uint32_t* __restrict__ done_cnt,
                                int32_t* __restrict__ topk_ids,
                                float* __restrict__ topk_weights,
                                int hidden_size, int num_experts, int top_k,
                                const uint16_t* __restrict__ shared_egate_bf16,
                                float* __restrict__ shared_gate_out,
                                float* __restrict__ out_hidden_rot,
                                uint32_t rot_seed) {
    const int wid = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int e = blockIdx.x * 4 + wid;

    if (e < num_experts) {
        const uint16_t* w = gate_w_bf16 + static_cast<size_t>(e) * hidden_size;
        float acc = 0.0f;
        for (int k = lane << 2; k < hidden_size; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
            float4 xv = *reinterpret_cast<const float4*>(hidden + k);
            acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        acc = wave32_sum_m(acc);
        if (lane == 0) {
            __hip_atomic_store(reinterpret_cast<uint32_t*>(&router_logits[e]),
                               __float_as_uint(acc), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else if (e == num_experts && shared_egate_bf16 != nullptr && shared_gate_out != nullptr) {
        float acc = 0.0f;
        for (int k = lane << 2; k < hidden_size; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(shared_egate_bf16 + k);
            float4 xv = *reinterpret_cast<const float4*>(hidden + k);
            acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        acc = wave32_sum_m(acc);
        if (lane == 0) shared_gate_out[0] = acc;
    }

    // Also let block 0 compute FWHT-128 in parallel while other blocks finish? Even better:
    // The last block to finish runs Softmax + Top-8 + FWHT-128 (zero race, zero extra launch!)
    __shared__ uint32_t s_is_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t finished = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_is_last = (finished == gridDim.x) ? 1u : 0u;
        if (s_is_last) __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_is_last) return;

    // 128 threads = 4 warps: each thread holds 2 experts (tid and tid + 128)!
    __shared__ float s_val[256];
    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wred[4];
    __shared__ int32_t s_widx[4];
    const int tid = threadIdx.x;
    float v0 = (tid < num_experts)
                   ? __uint_as_float(__hip_atomic_load(reinterpret_cast<uint32_t*>(&router_logits[tid]),
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))
                   : -FLT_MAX;
    float v1 = (tid + 128 < num_experts)
                   ? __uint_as_float(__hip_atomic_load(reinterpret_cast<uint32_t*>(&router_logits[tid + 128]),
                                                       __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))
                   : -FLT_MAX;

    float mx = fmaxf(v0, v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if (lane == 0) s_wmax[wid] = mx;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));

    float p0 = (tid < num_experts) ? __expf(v0 - gmax) : 0.0f;
    float p1 = (tid + 128 < num_experts) ? __expf(v1 - gmax) : 0.0f;
    float sm = p0 + p1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor(sm, off, 32);
    if (lane == 0) s_wsum[wid] = sm;
    __syncthreads();
    const float inv_sm = 1.0f / (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]);
    s_val[tid] = p0 * inv_sm;
    s_val[tid + 128] = p1 * inv_sm;
    __syncthreads();

    __shared__ float s_top_w[8];
    __shared__ int32_t s_top_i[8];
    for (int k = 0; k < top_k; ++k) {
        float a = s_val[tid], b = s_val[tid + 128];
        float cv = (a >= b) ? a : b;
        int32_t ci = (a >= b) ? tid : (tid + 128);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(cv, off, 32);
            int32_t pi = __shfl_down(ci, off, 32);
            if (pv > cv) { cv = pv; ci = pi; }
        }
        if (lane == 0) { s_wred[wid] = cv; s_widx[wid] = ci; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wred[0]; int32_t bi = s_widx[0];
            if (s_wred[1] > bv) { bv = s_wred[1]; bi = s_widx[1]; }
            if (s_wred[2] > bv) { bv = s_wred[2]; bi = s_widx[2]; }
            if (s_wred[3] > bv) { bv = s_wred[3]; bi = s_widx[3]; }
            s_top_w[k] = bv; s_top_i[k] = bi; s_val[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (tid < top_k) {
        float sum8 = 0.0f;
        for (int k = 0; k < top_k; ++k) sum8 += s_top_w[k];
        float inv8 = (sum8 > 0.0f) ? (1.0f / sum8) : 1.0f;
        topk_ids[tid] = s_top_i[tid];
        topk_weights[tid] = s_top_w[tid] * inv8;
    }

    if (out_hidden_rot != nullptr && rot_seed != 0) {
        const int num_blocks = hidden_size >> 7;
        for (int blk = wid; blk < num_blocks; blk += 4) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(hidden + kb);
            xv = wave32_fwht128_moe(xv, lane, rot_seed);
            *reinterpret_cast<float4*>(out_hidden_rot + kb) = xv;
        }
    }
}

__global__ __launch_bounds__(128)
void moe_shared_egate_only_kernel(const float* __restrict__ hidden,
                                  const uint16_t* __restrict__ shared_egate_bf16,
                                  float* __restrict__ shared_gate_out,
                                  int num_tokens, int hidden_size) {
    const int tok = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (tok >= num_tokens) return;
    const float* x = hidden + static_cast<size_t>(tok) * hidden_size;
    float acc = 0.0f;
    for (int k = lane << 2; k < hidden_size; k += 128) {
        uint64_t w4 = *reinterpret_cast<const uint64_t*>(shared_egate_bf16 + k);
        float4 xv = *reinterpret_cast<const float4*>(x + k);
        acc = fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4)), xv.x,
              fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 16)), xv.y,
              fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 32)), xv.z,
              fmaf(dev_bf16_to_f32_m(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
    }
    acc = wave32_sum_m(acc);
    if (lane == 0) shared_gate_out[tok] = acc;
}

void launch_moe_topk_router(const float* hidden, const uint16_t* gate_w_bf16,
                            int32_t* topk_ids, float* topk_weights,
                            int num_tokens, int hidden_size, int num_experts,
                            int top_k, hipStream_t stream,
                            const uint16_t* shared_egate_bf16, float* shared_gate_out,
                            float* out_hidden_rot, uint32_t rot_seed) {
    static float*    d_rlogits[2] = {nullptr, nullptr};
    static uint32_t* d_done_cnt[2] = {nullptr, nullptr};
    int dev = 0;
    (void)hipGetDevice(&dev);
    if (d_rlogits[dev] == nullptr) {
        ROQ_HIP_CHECK(hipMalloc(&d_rlogits[dev], 2048 * 256 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_done_cnt[dev], sizeof(uint32_t)));
        ROQ_HIP_CHECK(hipMemset(d_done_cnt[dev], 0, sizeof(uint32_t)));
    }
    int total_e = num_experts + ((shared_egate_bf16 && shared_gate_out) ? 1 : 0);
    if (num_tokens == 1 && num_experts <= 256) {
        dim3 g1((total_e + 3) / 4);
        hipLaunchKernelGGL(moe_router_fused_m1_kernel, g1, dim3(128), 0, stream,
                           hidden, gate_w_bf16, d_rlogits[dev], d_done_cnt[dev],
                           topk_ids, topk_weights, hidden_size, num_experts, top_k,
                           shared_egate_bf16, shared_gate_out, out_hidden_rot, rot_seed);
        return;
    }
    if (num_tokens >= 16 && num_tokens <= 2048 && (hidden_size & 31) == 0) {
        DeviceCodebooks empty_cb{};
        launch_roq_gemm_wmma(hidden, gate_w_bf16, d_rlogits[dev],
                             num_tokens, num_experts, hidden_size, Codec::BF16, empty_cb, stream, false);
        if (shared_egate_bf16 && shared_gate_out) {
            hipLaunchKernelGGL(moe_shared_egate_only_kernel, dim3((num_tokens + 3) / 4), dim3(128), 0, stream,
                               hidden, shared_egate_bf16, shared_gate_out, num_tokens, hidden_size);
        }
    } else {
        dim3 g1((total_e + 3) / 4, num_tokens);
        hipLaunchKernelGGL(moe_router_logits_kernel, g1, dim3(128), 0, stream,
                           hidden, gate_w_bf16, d_rlogits[dev], num_tokens, hidden_size, num_experts,
                           shared_egate_bf16, shared_gate_out);
    }
    hipLaunchKernelGGL(moe_router_topk_kernel, dim3(num_tokens), dim3(256), 0, stream,
                       d_rlogits[dev], topk_ids, topk_weights, num_tokens, num_experts, top_k,
                       hidden, hidden_size, out_hidden_rot, rot_seed);
}

// ============================================================================
// Phase 3: Token-Grouped Native gfx1201 FP16 WMMA MoE Prefill (M >= 16)
// Eliminates 512x redundant expert weight reloads -> ~45-60x faster MoE prefill!
// ============================================================================
using moe_fp32x8_t = float    __attribute__((ext_vector_type(8)));
using moe_fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));

struct MoeWorkTile {
    uint16_t expert_id;
    uint16_t m_start;
    uint16_t m_count;
    uint16_t pad;
};

__device__ __forceinline__ void dequant_8_to_f16_moe(
    const void* __restrict__ e_payload, Codec codec,
    int row, int N, int num_blocks_k, int bk, int c,
    const uint64_t* __restrict__ s_cb64, const __half2* __restrict__ s_nf4_pair,
    _Float16* __restrict__ dst8, bool is_soa = false, const MoeQtPack* qt = nullptr) {
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const uint8_t* blk_base = static_cast<const uint8_t*>(e_payload) + rs_bytes;
    const int blk_idx = bk >> 7;
    const int g = (bk >> 5) & 3;
    const int K = num_blocks_k << 7;
    __half2* dst2 = reinterpret_cast<__half2*>(dst8);

    if (codec == Codec::ROQ_L4_NF4) {
        uint32_t qw;
        uint8_t ms_b;
        if (is_soa) {
            const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
            const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
            qw = q_u32[static_cast<size_t>(row) * (K >> 3) + ((bk + c) >> 3)];
            ms_b = ms_base[static_cast<size_t>(row) * (K >> 5) + (bk >> 5)];
        } else {
            const BlockL4Int* blk = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
            qw = blk->q[g * 4 + (c >> 3)];
            ms_b = blk->micro_scales[g];
        }
        const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32_m(ms_b)));
        dst2[0] = __hmul2(s_nf4_pair[(qw      ) & 0xFFu], ms2);
        dst2[1] = __hmul2(s_nf4_pair[(qw >>  8) & 0xFFu], ms2);
        dst2[2] = __hmul2(s_nf4_pair[(qw >> 16) & 0xFFu], ms2);
        dst2[3] = __hmul2(s_nf4_pair[(qw >> 24) & 0xFFu], ms2);
    } else if (codec == Codec::ROQ_L4_INT) {
        uint32_t qw;
        uint8_t ms_b;
        if (is_soa) {
            const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
            const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
            qw = q_u32[static_cast<size_t>(row) * (K >> 3) + ((bk + c) >> 3)];
            ms_b = ms_base[static_cast<size_t>(row) * (K >> 5) + (bk >> 5)];
        } else {
            const BlockL4Int* blk = reinterpret_cast<const BlockL4Int*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
            qw = blk->q[g * 4 + (c >> 3)];
            ms_b = blk->micro_scales[g];
        }
        float ms = dev_fp8_to_f32_m(ms_b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t w = static_cast<int32_t>(qw << (28 - i * 4)) >> 28;
            dst8[i] = static_cast<_Float16>(static_cast<float>(w) * ms);
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* blk = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
        const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32_m(blk->micro_scales[g])));
        uint32_t sign_word = blk->signs[g];
        const int q0 = (g * 8) + (c >> 2);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint64_t raw = s_cb64[blk->idx[q0 + q]];
            uint32_t s4 = (sign_word >> (c + q * 4)) & 0xFu;
            uint64_t smask = ((uint64_t)(s4 & 1u) << 15) | ((uint64_t)((s4 >> 1) & 1u) << 31) |
                             ((uint64_t)((s4 >> 2) & 1u) << 47) | ((uint64_t)((s4 >> 3) & 1u) << 63);
            raw ^= smask;
            __half2 h0, h1;
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            dst2[q * 2 + 0] = __hmul2(h0, ms2);
            dst2[q * 2 + 1] = __hmul2(h1, ms2);
        }
    } else if (codec == Codec::ROQ_L2) {
        const BlockL2* blk = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
        const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32_m(blk->micro_scales[g])));
        const int q0 = (g * 8) + (c >> 2);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint64_t raw = s_cb64[blk->idx[q0 + q]];
            __half2 h0, h1;
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            dst2[q * 2 + 0] = __hmul2(h0, ms2);
            dst2[q * 2 + 1] = __hmul2(h1, ms2);
        }
    } else if (codec == Codec::ROQ_L4_VQ) {
        const BlockL4VQ* blk = reinterpret_cast<const BlockL4VQ*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
        const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32_m(blk->micro_scales[g])));
        const __half2* cb2 = reinterpret_cast<const __half2*>(s_cb64);
        const int p0 = (g * 16) + (c >> 1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) dst2[p] = __hmul2(cb2[blk->idx[p0 + p]], ms2);
    } else if (codec == Codec::ROQ_FP8M) {
        const uint8_t* qp;
        uint8_t ms_b;
        if (is_soa) {
            const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * K;
            qp = blk_base + static_cast<size_t>(row) * K + bk + c;
            ms_b = ms_base[static_cast<size_t>(row) * (K >> 5) + (bk >> 5)];
        } else {
            const BlockFP8M* blk = reinterpret_cast<const BlockFP8M*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
            qp = blk->q + (g * 32) + c;
            ms_b = blk->micro_scales[g];
        }
        float ms = dev_fp8_to_f32_m(ms_b);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst8[i] = static_cast<_Float16>(dev_fp8_to_f32_m(qp[i]) * ms);
    } else if (codec == Codec::ROQ_NVFP4) {
        const BlockNVFP4* blk = reinterpret_cast<const BlockNVFP4*>(blk_base) + static_cast<size_t>(row) * num_blocks_k + blk_idx;
        const int pos = (bk & 127) + c;
        const uint32_t qw = blk->q[pos >> 3];
        const float ms = dev_fp8_to_f32_m(blk->micro_scales[pos >> 4]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst8[i] = static_cast<_Float16>(kFP4E2M1[(qw >> (i * 4)) & 0xFu] * ms);
    } else if (is_qt_codec(codec) && qt != nullptr) {
        const size_t blk_bytes = block_bytes_for_codec(codec);
        const uint8_t* bp = blk_base + (static_cast<size_t>(row) * num_blocks_k + blk_idx) * blk_bytes;
        const int pos = (bk & 127) + c;
        const moe_f16x2_t* q0 = moe_qt_lut0(codec, *qt);
        const moe_f16x2_t* q1 = moe_qt_lut1(codec, *qt);
        if (codec == Codec::ROQ_QT10)       moe_dequant8_qt_to_f16<2, 2>(bp, pos, q0, nullptr, dst8);
        else if (codec == Codec::ROQ_QT125) moe_dequant8_qt_to_f16<4, 5>(bp, pos, q0, q1, dst8);
        else if (codec == Codec::ROQ_QT15)  moe_dequant8_qt_to_f16<2, 3>(bp, pos, q0, nullptr, dst8);
        else if (codec == Codec::ROQ_QT175) moe_dequant8_qt_to_f16<4, 7>(bp, pos, q0, q1, dst8);
        else if (codec == Codec::ROQ_QT20)  moe_dequant8_qt_to_f16<2, 4>(bp, pos, q0, nullptr, dst8);
        else if (codec == Codec::ROQ_QT25)  moe_dequant8_qt_to_f16<2, 5>(bp, pos, q0, nullptr, dst8);
        else                                moe_dequant8_qt_to_f16<2, 6>(bp, pos, q0, nullptr, dst8);
    }
}

// Stage 1: Group (T * top_k) token-expert assignments by expert ID & emit BM=64 work tiles (~4 us!)
__global__ __launch_bounds__(256)
void moe_group_tokens_kernel(const int32_t* __restrict__ topk_ids,
                             const float* __restrict__ topk_weights,
                             int32_t* __restrict__ sorted_tok,
                             float* __restrict__ sorted_w,
                             int32_t* __restrict__ slot_to_sorted,
                             MoeWorkTile* __restrict__ tiles,
                             uint32_t* __restrict__ num_tiles_out,
                             int num_tokens, int top_k, int num_experts) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_cur[256];

    const int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    const int total = num_tokens * top_k;
    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    // Exclusive prefix sum + BM=64 tile emission on thread 0 (256 experts -> < 1 us!)
    if (tid == 0) {
        uint32_t acc = 0;
        uint32_t nt = 0;
        for (int e = 0; e < num_experts; ++e) {
            uint32_t c = s_cnt[e];
            s_cur[e] = acc;
            for (uint32_t m = 0; m < c; m += 64u) {
                uint32_t mc = (c - m < 64u) ? (c - m) : 64u;
                tiles[nt++] = {static_cast<uint16_t>(e), static_cast<uint16_t>(acc + m), static_cast<uint16_t>(mc), 0};
            }
            acc += c;
        }
        *num_tiles_out = nt;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            sorted_tok[pos] = i / top_k;
            sorted_w[pos]   = topk_weights[i];
            slot_to_sorted[i] = static_cast<int32_t>(pos);
        } else {
            slot_to_sorted[i] = -1;
        }
    }
}

// Helper: pack 8 floats into uint64_t (8x FP8 E4M3FN) using native gfx1201 v_cvt_pk_fp8_f32
using moe_i32x2_t = int32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float moe_clamp_fp8(float v) {
    return fminf(fmaxf(v, -448.0f), 448.0f);
}

__device__ __forceinline__ uint64_t moe_pack8_f32_to_fp8_u64(float f0, float f1, float f2, float f3,
                                                             float f4, float f5, float f6, float f7) {
#if defined(__gfx1201__) || defined(__GFX12__)
    f0 = moe_clamp_fp8(f0); f1 = moe_clamp_fp8(f1); f2 = moe_clamp_fp8(f2); f3 = moe_clamp_fp8(f3);
    f4 = moe_clamp_fp8(f4); f5 = moe_clamp_fp8(f5); f6 = moe_clamp_fp8(f6); f7 = moe_clamp_fp8(f7);
    uint32_t p0, p1, p2, p3;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p0) : "v"(f0), "v"(f1));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p1) : "v"(f2), "v"(f3));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p2) : "v"(f4), "v"(f5));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p3) : "v"(f6), "v"(f7));
    uint32_t w0 = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
    uint32_t w1 = (p2 & 0xFFFFu) | ((p3 & 0xFFFFu) << 16);
    return static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
#else
    float f[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
    uint64_t r = 0;
    for (int i = 0; i < 8; ++i) r |= static_cast<uint64_t>(float_to_fp8_e4m3(f[i])) << (i * 8);
    return r;
#endif
}

__device__ __forceinline__ uint64_t moe_dequant_8_to_fp8_u64(
    const void* e_payload, Codec e_codec, int row, int N, int num_blocks_k,
    int bk, int c, const uint64_t* s_cb64, const __half2* s_nf4_pair, bool is_soa, float b_scale,
    const MoeQtPack* qt = nullptr) {
    _Float16 tmp[8];
    dequant_8_to_f16_moe(e_payload, e_codec, row, N, num_blocks_k, bk, c, s_cb64, s_nf4_pair, tmp, is_soa, qt);
    return moe_pack8_f32_to_fp8_u64(
        static_cast<float>(tmp[0]) * b_scale, static_cast<float>(tmp[1]) * b_scale,
        static_cast<float>(tmp[2]) * b_scale, static_cast<float>(tmp[3]) * b_scale,
        static_cast<float>(tmp[4]) * b_scale, static_cast<float>(tmp[5]) * b_scale,
        static_cast<float>(tmp[6]) * b_scale, static_cast<float>(tmp[7]) * b_scale);
}

// Stage 2: Grouped Expert Gate + Up + SwiGLU WMMA (<USE_FP8=true> 2x FLOPS FP8, <USE_FP8=false> ds_read_b128 FP16!)
template <bool USE_FP8>
__global__ __launch_bounds__(256)
void roq_moe_gate_up_grouped_wmma_kernel(const float* __restrict__ x_rot,
                                         const int32_t* __restrict__ sorted_tok,
                                         const MoeWorkTile* __restrict__ tiles,
                                         const uint32_t* __restrict__ num_tiles_ptr,
                                         const void* __restrict__ gate_up_payload,
                                         Codec gate_up_codec,
                                         const __half* __restrict__ cb_4d,
                                         const __half* __restrict__ cb_4d_pos,
                                         const __half* __restrict__ cb_2d,
                                         float* __restrict__ sorted_inter,
                                         int hidden_size, int inter_size, bool is_soa,
                                         MoeQtPack qt) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_ptr) return;

    const MoeWorkTile tile = tiles[tile_idx];
    const int expert_id = tile.expert_id;
    const int m_start   = tile.m_start;
    const int m_count   = tile.m_count;
    const int block_n   = blockIdx.x * 32;

    const void* e_payload = nullptr;
    Codec e_codec = gate_up_codec;
    if (gate_up_codec == Codec::EXPERT_MIXED) {
        const ExpertSlice* slices = static_cast<const ExpertSlice*>(gate_up_payload);
        e_codec = static_cast<Codec>(slices[expert_id].codec);
        e_payload = static_cast<const uint8_t*>(gate_up_payload) + slices[expert_id].rel_offset;
    } else {
        size_t stride = matrix_payload_bytes(2 * inter_size, hidden_size, gate_up_codec);
        e_payload = static_cast<const uint8_t*>(gate_up_payload) + static_cast<size_t>(expert_id) * stride;
    }
    const float b_scale = USE_FP8 ? ((e_codec == Codec::ROQ_FP8M) ? 1.0f : (e_codec == Codec::ROQ_L4_INT ? 8.0f : 16.0f)) : 1.0f;
    const float inv_b_scale = 1.0f / b_scale;

    __shared__ uint8_t  sA8[USE_FP8 ? 64 : 1][USE_FP8 ? 40 : 1];
    __shared__ uint8_t  sBg8[USE_FP8 ? 32 : 1][USE_FP8 ? 40 : 1];
    __shared__ uint8_t  sBu8[USE_FP8 ? 32 : 1][USE_FP8 ? 40 : 1];
    __shared__ _Float16 sA16[USE_FP8 ? 1 : 64][USE_FP8 ? 1 : 40];
    __shared__ _Float16 sBg16[USE_FP8 ? 1 : 32][USE_FP8 ? 1 : 40];
    __shared__ _Float16 sBu16[USE_FP8 ? 1 : 32][USE_FP8 ? 1 : 40];
    __shared__ uint64_t s_cb64[256];
    __shared__ int32_t  s_toks[64];

    const int tid = threadIdx.x;
    if (tid < m_count) s_toks[tid] = sorted_tok[m_start + tid];
    if (e_codec == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else if (e_codec == Codec::ROQ_L2 && cb_4d) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_4d)[tid];
    } else if (e_codec == Codec::ROQ_L3 && cb_4d_pos) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_4d_pos)[tid];
    } else if (e_codec == Codec::ROQ_L4_VQ && cb_2d) {
        reinterpret_cast<uint32_t*>(s_cb64)[tid] = reinterpret_cast<const uint32_t*>(cb_2d)[tid];
    }
    __syncthreads();

    const __half2* s_nf4_pair = reinterpret_cast<const __half2*>(s_cb64);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int num_blocks_k = hidden_size >> 7;
    const int N_tot = 2 * inter_size;

    moe_fp32x8_t acc_g = {0, 0, 0, 0, 0, 0, 0, 0};
    moe_fp32x8_t acc_u = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int bk = 0; bk < hidden_size; bk += 32) {
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            if constexpr (USE_FP8) {
                uint64_t pk = 0ull;
                if (r < m_count) {
                    const float* xp = x_rot + static_cast<size_t>(s_toks[r]) * hidden_size + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    pk = moe_pack8_f32_to_fp8_u64(x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
                }
                *reinterpret_cast<uint64_t*>(&sA8[r][c]) = pk;
            } else {
                if (r < m_count) {
                    const float* xp = x_rot + static_cast<size_t>(s_toks[r]) * hidden_size + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    sA16[r][c + 0] = static_cast<_Float16>(x0.x); sA16[r][c + 1] = static_cast<_Float16>(x0.y);
                    sA16[r][c + 2] = static_cast<_Float16>(x0.z); sA16[r][c + 3] = static_cast<_Float16>(x0.w);
                    sA16[r][c + 4] = static_cast<_Float16>(x1.x); sA16[r][c + 5] = static_cast<_Float16>(x1.y);
                    sA16[r][c + 6] = static_cast<_Float16>(x1.z); sA16[r][c + 7] = static_cast<_Float16>(x1.w);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sA16[r][c + i] = static_cast<_Float16>(0.0f);
                }
            }
        }
        {
            const bool is_up = (tid >= 128);
            const int ltid = tid & 127;
            const int r = ltid >> 2;
            const int c = (ltid & 3) << 3;
            const int ch = block_n + r;
            if constexpr (USE_FP8) {
                uint64_t* dst = reinterpret_cast<uint64_t*>(is_up ? &sBu8[r][c] : &sBg8[r][c]);
                if (ch < inter_size) {
                    const int w_row = is_up ? (inter_size + ch) : ch;
                    *dst = moe_dequant_8_to_fp8_u64(e_payload, e_codec, w_row, N_tot, num_blocks_k, bk, c, s_cb64, s_nf4_pair, is_soa, b_scale, &qt);
                } else {
                    *dst = 0ull;
                }
            } else {
                _Float16* dst = is_up ? &sBu16[r][c] : &sBg16[r][c];
                if (ch < inter_size) {
                    const int w_row = is_up ? (inter_size + ch) : ch;
                    dequant_8_to_f16_moe(e_payload, e_codec, w_row, N_tot, num_blocks_k, bk, c, s_cb64, s_nf4_pair, dst, is_soa, &qt);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = static_cast<_Float16>(0.0f);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            if constexpr (USE_FP8) {
                uint64_t va  = *reinterpret_cast<const uint64_t*>(&sA8[warp_m * 16 + lane_row][k_off]);
                uint64_t vbg = *reinterpret_cast<const uint64_t*>(&sBg8[warp_n * 16 + lane_row][k_off]);
                uint64_t vbu = *reinterpret_cast<const uint64_t*>(&sBu8[warp_n * 16 + lane_row][k_off]);
#if defined(__gfx1201__) || defined(__GFX12__)
                moe_i32x2_t af{static_cast<int32_t>(va),  static_cast<int32_t>(va  >> 32)};
                moe_i32x2_t bgf{static_cast<int32_t>(vbg), static_cast<int32_t>(vbg >> 32)};
                moe_i32x2_t buf{static_cast<int32_t>(vbu), static_cast<int32_t>(vbu >> 32)};
                acc_g = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, bgf, acc_g);
                acc_u = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, buf, acc_u);
#else
                (void)va; (void)vbg; (void)vbu;
#endif
            } else {
                moe_fp16x8_t af, bgf, buf;
                uint4 va  = *reinterpret_cast<const uint4*>(&sA16[warp_m * 16 + lane_row][k_off]);
                uint4 vbg = *reinterpret_cast<const uint4*>(&sBg16[warp_n * 16 + lane_row][k_off]);
                uint4 vbu = *reinterpret_cast<const uint4*>(&sBu16[warp_n * 16 + lane_row][k_off]);
                memcpy(&af, &va, 16); memcpy(&bgf, &vbg, 16); memcpy(&buf, &vbu, 16);
#if defined(__gfx1201__) || defined(__GFX12__)
                acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bgf, acc_g);
                acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, buf, acc_u);
#endif
            }
        }
        __syncthreads();
    }

    const int ch = block_n + warp_n * 16 + lane_row;
    if (ch < inter_size) {
        const float* rs = static_cast<const float*>(e_payload);
        const float rsg = rs[ch] * inv_b_scale;
        const float rsu = rs[inter_size + ch] * inv_b_scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lm = warp_m * 16 + lane_half * 8 + i;
            if (lm < m_count) {
                float gv = acc_g[i] * rsg;
                float uv = acc_u[i] * rsu;
                sorted_inter[static_cast<size_t>(m_start + lm) * inter_size + ch] = silu_f(gv) * uv;
            }
        }
    }
}

// Stage 3: Grouped Expert Down WMMA (<USE_FP8=true> 2x FLOPS FP8, <USE_FP8=false> ds_read_b128 FP16!)
template <bool USE_FP8>
__global__ __launch_bounds__(256)
void roq_moe_down_grouped_wmma_kernel(const float* __restrict__ sorted_inter_rot,
                                      const float* __restrict__ sorted_w,
                                      const MoeWorkTile* __restrict__ tiles,
                                      const uint32_t* __restrict__ num_tiles_ptr,
                                      const void* __restrict__ down_payload,
                                      Codec down_codec,
                                      const __half* __restrict__ cb_4d,
                                      const __half* __restrict__ cb_4d_pos,
                                      const __half* __restrict__ cb_2d,
                                      __half* __restrict__ sorted_out,
                                      int hidden_size, int inter_size, bool is_soa,
                                      MoeQtPack qt) {
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *num_tiles_ptr) return;

    const MoeWorkTile tile = tiles[tile_idx];
    const int expert_id = tile.expert_id;
    const int m_start   = tile.m_start;
    const int m_count   = tile.m_count;
    const int block_n   = blockIdx.x * 64;

    const void* e_payload = nullptr;
    Codec e_codec = down_codec;
    if (down_codec == Codec::EXPERT_MIXED) {
        const ExpertSlice* slices = static_cast<const ExpertSlice*>(down_payload);
        e_codec = static_cast<Codec>(slices[expert_id].codec);
        e_payload = static_cast<const uint8_t*>(down_payload) + slices[expert_id].rel_offset;
    } else {
        size_t stride = matrix_payload_bytes(hidden_size, inter_size, down_codec);
        e_payload = static_cast<const uint8_t*>(down_payload) + static_cast<size_t>(expert_id) * stride;
    }
    const float b_scale = USE_FP8 ? ((e_codec == Codec::ROQ_FP8M) ? 1.0f : (e_codec == Codec::ROQ_L4_INT ? 8.0f : 16.0f)) : 1.0f;
    const float inv_b_scale = 1.0f / b_scale;

    __shared__ uint8_t  sA8[USE_FP8 ? 64 : 1][USE_FP8 ? 40 : 1];
    __shared__ uint8_t  sB8[USE_FP8 ? 64 : 1][USE_FP8 ? 40 : 1];
    __shared__ _Float16 sA16[USE_FP8 ? 1 : 64][USE_FP8 ? 1 : 40];
    __shared__ _Float16 sB16[USE_FP8 ? 1 : 64][USE_FP8 ? 1 : 40];
    __shared__ uint64_t s_cb64[256];
    __shared__ float    s_w[64];

    const int tid = threadIdx.x;
    if (tid < m_count) s_w[tid] = sorted_w[m_start + tid];
    if (e_codec == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else if (e_codec == Codec::ROQ_L2 && cb_4d) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_4d)[tid];
    } else if (e_codec == Codec::ROQ_L3 && cb_4d_pos) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_4d_pos)[tid];
    } else if (e_codec == Codec::ROQ_L4_VQ && cb_2d) {
        reinterpret_cast<uint32_t*>(s_cb64)[tid] = reinterpret_cast<const uint32_t*>(cb_2d)[tid];
    }
    __syncthreads();

    const __half2* s_nf4_pair = reinterpret_cast<const __half2*>(s_cb64);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 2;
    const int warp_n = wid & 3;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int num_blocks_k = inter_size >> 7;

    moe_fp32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    moe_fp32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int bk = 0; bk < inter_size; bk += 32) {
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            if constexpr (USE_FP8) {
                uint64_t pk = 0ull;
                if (r < m_count) {
                    const float* xp = sorted_inter_rot + static_cast<size_t>(m_start + r) * inter_size + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    pk = moe_pack8_f32_to_fp8_u64(x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
                }
                *reinterpret_cast<uint64_t*>(&sA8[r][c]) = pk;
            } else {
                if (r < m_count) {
                    const float* xp = sorted_inter_rot + static_cast<size_t>(m_start + r) * inter_size + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    sA16[r][c + 0] = static_cast<_Float16>(x0.x); sA16[r][c + 1] = static_cast<_Float16>(x0.y);
                    sA16[r][c + 2] = static_cast<_Float16>(x0.z); sA16[r][c + 3] = static_cast<_Float16>(x0.w);
                    sA16[r][c + 4] = static_cast<_Float16>(x1.x); sA16[r][c + 5] = static_cast<_Float16>(x1.y);
                    sA16[r][c + 6] = static_cast<_Float16>(x1.z); sA16[r][c + 7] = static_cast<_Float16>(x1.w);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sA16[r][c + i] = static_cast<_Float16>(0.0f);
                }
            }
        }
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            const int gn = block_n + r;
            if constexpr (USE_FP8) {
                if (gn < hidden_size) {
                    *reinterpret_cast<uint64_t*>(&sB8[r][c]) =
                        moe_dequant_8_to_fp8_u64(e_payload, e_codec, gn, hidden_size, num_blocks_k, bk, c, s_cb64, s_nf4_pair, is_soa, b_scale, &qt);
                } else {
                    *reinterpret_cast<uint64_t*>(&sB8[r][c]) = 0ull;
                }
            } else {
                if (gn < hidden_size) {
                    dequant_8_to_f16_moe(e_payload, e_codec, gn, hidden_size, num_blocks_k, bk, c, s_cb64, s_nf4_pair, &sB16[r][c], is_soa, &qt);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sB16[r][c + i] = static_cast<_Float16>(0.0f);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            if constexpr (USE_FP8) {
                uint64_t va0 = *reinterpret_cast<const uint64_t*>(&sA8[warp_m * 32 + lane_row][k_off]);
                uint64_t va1 = *reinterpret_cast<const uint64_t*>(&sA8[warp_m * 32 + 16 + lane_row][k_off]);
                uint64_t vb  = *reinterpret_cast<const uint64_t*>(&sB8[warp_n * 16 + lane_row][k_off]);
#if defined(__gfx1201__) || defined(__GFX12__)
                moe_i32x2_t af0{static_cast<int32_t>(va0), static_cast<int32_t>(va0 >> 32)};
                moe_i32x2_t af1{static_cast<int32_t>(va1), static_cast<int32_t>(va1 >> 32)};
                moe_i32x2_t bf{static_cast<int32_t>(vb),   static_cast<int32_t>(vb  >> 32)};
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, bf, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, bf, acc1);
#else
                (void)va0; (void)va1; (void)vb;
#endif
            } else {
                moe_fp16x8_t af0, af1, bf;
                uint4 va0 = *reinterpret_cast<const uint4*>(&sA16[warp_m * 32 + lane_row][k_off]);
                uint4 va1 = *reinterpret_cast<const uint4*>(&sA16[warp_m * 32 + 16 + lane_row][k_off]);
                uint4 vb  = *reinterpret_cast<const uint4*>(&sB16[warp_n * 16 + lane_row][k_off]);
                memcpy(&af0, &va0, 16); memcpy(&af1, &va1, 16); memcpy(&bf, &vb, 16);
#if defined(__gfx1201__) || defined(__GFX12__)
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bf, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bf, acc1);
#endif
            }
        }
        __syncthreads();
    }

    const int gn = block_n + warp_n * 16 + lane_row;
    if (gn < hidden_size) {
        const float rs = static_cast<const float*>(e_payload)[gn] * inv_b_scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lm0 = warp_m * 32 + lane_half * 8 + i;
            if (lm0 < m_count) {
                sorted_out[static_cast<size_t>(m_start + lm0) * hidden_size + gn] = __float2half(acc0[i] * rs * s_w[lm0]);
            }
            const int lm1 = warp_m * 32 + 16 + lane_half * 8 + i;
            if (lm1 < m_count) {
                sorted_out[static_cast<size_t>(m_start + lm1) * hidden_size + gn] = __float2half(acc1[i] * rs * s_w[lm1]);
            }
        }
    }
}

// Stage 4: Deterministic zero-atomic gather-reduce across top_k experts (FP16 sorted_out -> FP32 acc) + shared_expert sigmoid!
__global__ __launch_bounds__(256)
void moe_gather_reduce_kernel(const __half* __restrict__ sorted_out,
                              const int32_t* __restrict__ slot_to_sorted,
                              const float* __restrict__ shared_out,
                              const float* __restrict__ shared_gate_logit,
                              float* __restrict__ out,
                              int num_tokens, int hidden_size, int top_k, bool accumulate) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    __shared__ int32_t s_pos[16];
    if (static_cast<int>(threadIdx.x) < top_k) s_pos[threadIdx.x] = slot_to_sorted[tok * top_k + threadIdx.x];
    __syncthreads();

    const float sh_g = (shared_out && shared_gate_logit) ? (1.0f / (1.0f + __expf(-shared_gate_logit[tok]))) : 0.0f;
    const size_t t_base = static_cast<size_t>(tok) * hidden_size;
    for (int c4 = threadIdx.x; c4 < (hidden_size >> 2); c4 += 256) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (shared_out && shared_gate_logit) {
            float4 sv = reinterpret_cast<const float4*>(shared_out + t_base)[c4];
            acc.x = sv.x * sh_g; acc.y = sv.y * sh_g; acc.z = sv.z * sh_g; acc.w = sv.w * sh_g;
        }
        for (int k = 0; k < top_k; ++k) {
            int p = s_pos[k];
            if (p >= 0) {
                const uint64_t h4 = reinterpret_cast<const uint64_t*>(sorted_out + static_cast<size_t>(p) * hidden_size)[c4];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(h4), hi = static_cast<uint32_t>(h4 >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                acc.x += f0.x; acc.y += f0.y; acc.z += f1.x; acc.w += f1.y;
            }
        }
        float4* dst = reinterpret_cast<float4*>(out + t_base) + c4;
        if (accumulate) {
            float4 prev = *dst;
            *dst = make_float4(prev.x + acc.x, prev.y + acc.y, prev.z + acc.z, prev.w + acc.w);
        } else {
            *dst = acc;
        }
    }
}

// Ultra-fast FP16 fdot2 VQ row dot (L2, L3, L4_VQ) reading s_xh2 directly — ZERO FP32 s_x LDS needed!
__device__ __forceinline__ float moe_vq_row_dot_h2_lane(
    const moe_f16x2_t* __restrict__ xh2,
    const void* __restrict__ mat_payload,
    int row, int N, int K, Codec codec,
    const uint32_t* __restrict__ s_cb4_lo, const uint32_t* __restrict__ s_cb4_hi,
    const uint32_t* __restrict__ s_cb4p_lo, const uint32_t* __restrict__ s_cb4p_hi,
    const moe_f16x2_t* __restrict__ s_cb2,
    int lane) {
    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(mat_payload)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(mat_payload) + rs_bytes;
    float acc = 0.0f;

    if (codec == Codec::ROQ_L2) {
        const BlockL2* row_blks = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL2* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(xh2 + kh);
            moe_f16x2_t a0, a1, a2, a3, w0, w1, w2, w3;
            memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4_lo[id0], h0 = s_cb4_hi[id0];
            uint32_t l1 = s_cb4_lo[id1], h1 = s_cb4_hi[id1];
            memcpy(&w0, &l0, 4); memcpy(&w1, &h0, 4); memcpy(&w2, &l1, 4); memcpy(&w3, &h1, 4);
            float dot = moe_fdot2(w0, a0, 0.0f);
            dot = moe_fdot2(w1, a1, dot);
            dot = moe_fdot2(w2, a2, dot);
            dot = moe_fdot2(w3, a3, dot);
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* row_blks = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2, sshift2 = (pair_in_blk & 3) << 3;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL3* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            uint32_t s8 = (blk->signs[g2] >> sshift2) & 0xFFu;
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(xh2 + kh);
            moe_f16x2_t a0, a1, a2, a3, w0, w1, w2, w3;
            memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4p_lo[id0] ^ (((s8 & 1u) << 15) | (((s8 >> 1) & 1u) << 31));
            uint32_t h0 = s_cb4p_hi[id0] ^ ((((s8 >> 2) & 1u) << 15) | (((s8 >> 3) & 1u) << 31));
            uint32_t l1 = s_cb4p_lo[id1] ^ ((((s8 >> 4) & 1u) << 15) | (((s8 >> 5) & 1u) << 31));
            uint32_t h1 = s_cb4p_hi[id1] ^ ((((s8 >> 6) & 1u) << 15) | (((s8 >> 7) & 1u) << 31));
            memcpy(&w0, &l0, 4); memcpy(&w1, &h0, 4); memcpy(&w2, &l1, 4); memcpy(&w3, &h1, 4);
            float dot = moe_fdot2(w0, a0, 0.0f);
            dot = moe_fdot2(w1, a1, dot);
            dot = moe_fdot2(w2, a2, dot);
            dot = moe_fdot2(w3, a3, dot);
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_VQ) {
        const BlockL4VQ* row_blks = reinterpret_cast<const BlockL4VQ*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4VQ* blk = row_blks + b + blk_sub2;
            uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (pair_in_blk << 2));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(xh2 + kh);
            moe_f16x2_t a0, a1, a2, a3;
            memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
            float dot = moe_fdot2(s_cb2[(idx4      ) & 0xFFu], a0, 0.0f);
            dot = moe_fdot2(s_cb2[(idx4 >>  8) & 0xFFu], a1, dot);
            dot = moe_fdot2(s_cb2[(idx4 >> 16) & 0xFFu], a2, dot);
            dot = moe_fdot2(s_cb2[(idx4 >> 24) & 0xFFu], a3, dot);
            acc = fmaf(dot, ms, acc);
        }
    }
    return acc * super_scale;
}

// ============================================================================
// Phase 3: Lean SoA uint4 + fdot2 MoE Decode Kernels (LDS <= 6 KB, V <= 48!)
// ============================================================================
__global__ __launch_bounds__(256)
void roq_moe_gate_up_silu_soa_kernel(const float* __restrict__ x_rot,
                                     const int32_t* __restrict__ topk_ids,
                                     const void* __restrict__ gate_up_payload,
                                     Codec gate_up_codec,
                                     const __half* __restrict__ cb_4d,
                                     const __half* __restrict__ cb_4d_pos,
                                     const __half* __restrict__ cb_2d,
                                     float* __restrict__ scratch_inter,
                                     int num_tokens, int hidden_size, int inter_size,
                                     int top_k,
                                     const float* __restrict__ x_raw_shared,
                                     const void* __restrict__ shared_gate_w,
                                     const void* __restrict__ shared_up_w,
                                     Codec shared_codec, uint32_t shared_gu_seed) {
    // ONLY 6 KB total LDS (down from 15.8 KB -> 5 WG/CU!) via union + FP16 fdot2 for VQ too!
    __shared__ union {
        struct { uint32_t lo[256]; uint32_t hi[256]; } cb;
        moe_f16x2_t l4[256];
        uint16_t    fp8[256];
    } s_tbl;
    __shared__ moe_f16x2_t s_xh2[1024]; // 4 KB for K=2048

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int slots_per_tok = shared_gate_w ? (top_k + 1) : top_k;
    const int pair_idx = blockIdx.y;
    const int tok = pair_idx / slots_per_tok;
    const int slot = pair_idx % slots_per_tok;
    const bool is_shared = (slot == top_k);

    const void* e_payload = nullptr;
    Codec e_codec = is_shared ? shared_codec : gate_up_codec;
    if (!is_shared) {
        const int expert_id = topk_ids[tok * top_k + slot];
        if (gate_up_codec == Codec::EXPERT_MIXED) {
            const ExpertSlice* slices = static_cast<const ExpertSlice*>(gate_up_payload);
            e_codec = static_cast<Codec>(slices[expert_id].codec);
            e_payload = static_cast<const uint8_t*>(gate_up_payload) + slices[expert_id].rel_offset;
        } else {
            size_t stride = matrix_payload_bytes(2 * inter_size, hidden_size, gate_up_codec);
            e_payload = static_cast<const uint8_t*>(gate_up_payload) + static_cast<size_t>(expert_id) * stride;
        }
    }

    const bool is_soa_e = codec_supports_soa(e_codec);
    if (e_codec == Codec::ROQ_L4_NF4) {
        s_tbl.l4[tid] = moe_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                                    static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    } else if (e_codec == Codec::ROQ_L4_INT) {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        s_tbl.l4[tid] = moe_f16x2_t{static_cast<_Float16>(static_cast<float>(v0)),
                                    static_cast<_Float16>(static_cast<float>(v1))};
    } else if (e_codec == Codec::ROQ_FP8M) {
        _Float16 h = static_cast<_Float16>(dev_fp8_to_f32_m(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &h, 2);
        s_tbl.fp8[tid] = bits;
    } else if (e_codec == Codec::ROQ_L2 && cb_4d) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d);
        s_tbl.cb.lo[tid] = p[tid * 2 + 0]; s_tbl.cb.hi[tid] = p[tid * 2 + 1];
    } else if (e_codec == Codec::ROQ_L3 && cb_4d_pos) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d_pos);
        s_tbl.cb.lo[tid] = p[tid * 2 + 0]; s_tbl.cb.hi[tid] = p[tid * 2 + 1];
    } else if (e_codec == Codec::ROQ_L4_VQ && cb_2d) {
        s_tbl.l4[tid] = reinterpret_cast<const moe_f16x2_t*>(cb_2d)[tid];
    }

    if (!is_shared) {
        const float* x_g = x_rot + static_cast<size_t>(tok) * hidden_size;
        for (int i = tid; i < (hidden_size >> 2); i += 256) {
            float4 fv = reinterpret_cast<const float4*>(x_g)[i];
            s_xh2[i * 2 + 0] = moe_f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
            s_xh2[i * 2 + 1] = moe_f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
        }
    } else {
        const float* x_g = x_raw_shared + static_cast<size_t>(tok) * hidden_size;
        const int num_blocks = hidden_size >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x_g + kb);
            if (shared_gu_seed != 0 && shared_codec != Codec::BF16) {
                xv = wave32_fwht128_moe(xv, lane, shared_gu_seed);
            }
            s_xh2[(kb >> 1) + 0] = moe_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
            s_xh2[(kb >> 1) + 1] = moe_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
        }
    }
    __syncthreads();

    const int ch = blockIdx.x * 8 + wid;
    if (ch >= inter_size) return;

    float g_val = 0.0f, u_val = 0.0f;
    if (is_soa_e) {
        const int N_mat = is_shared ? inter_size : (2 * inter_size);
        const void* g_pay = is_shared ? shared_gate_w : e_payload;
        const void* u_pay = is_shared ? shared_up_w   : e_payload;
        const int g_row = ch;
        const int u_row = is_shared ? ch : (inter_size + ch);
        const size_t rs_bytes = row_scales_padded_bytes(N_mat, e_codec);
        const float rsg = static_cast<const float*>(g_pay)[g_row];
        const float rsu = static_cast<const float*>(u_pay)[u_row];
        const uint4* g_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(g_pay) + rs_bytes);
        const uint4* u_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(u_pay) + rs_bytes);

        float ga = 0.0f, ua = 0.0f;
        if (e_codec == Codec::ROQ_L4_NF4 || e_codec == Codec::ROQ_L4_INT) {
            const int u4_r = hidden_size >> 5;
            const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
            const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
            const uint4* g_qr = g_qb + static_cast<size_t>(g_row) * u4_r;
            const uint4* u_qr = u_qb + static_cast<size_t>(u_row) * u4_r;
            const uint8_t* g_msr = g_msb + static_cast<size_t>(g_row) * u4_r;
            const uint8_t* u_msr = u_msb + static_cast<size_t>(u_row) * u4_r;
            for (int g = lane; g < u4_r; g += 32) {
                uint4 gq = g_qr[g], uq = u_qr[g];
                float gms = dev_fp8_to_f32_m(g_msr[g]);
                float ums = dev_fp8_to_f32_m(u_msr[g]);
                const moe_f16x2_t* xp = s_xh2 + (g << 4);
                ga = fmaf(moe_dot32_l4_u4_fdot2(gq, xp, s_tbl.l4), gms, ga);
                ua = fmaf(moe_dot32_l4_u4_fdot2(uq, xp, s_tbl.l4), ums, ua);
            }
        } else { // ROQ_FP8M
            const int u4_r = hidden_size >> 4;
            const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + static_cast<size_t>(N_mat) * hidden_size;
            const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + static_cast<size_t>(N_mat) * hidden_size;
            const uint4* g_qr = g_qb + static_cast<size_t>(g_row) * u4_r;
            const uint4* u_qr = u_qb + static_cast<size_t>(u_row) * u4_r;
            const uint8_t* g_msr = g_msb + static_cast<size_t>(g_row) * (hidden_size >> 5);
            const uint8_t* u_msr = u_msb + static_cast<size_t>(u_row) * (hidden_size >> 5);
            for (int u = lane; u < u4_r; u += 32) {
                uint4 gq = g_qr[u], uq = u_qr[u];
                float gms = dev_fp8_to_f32_m(g_msr[u >> 1]);
                float ums = dev_fp8_to_f32_m(u_msr[u >> 1]);
                const moe_f16x2_t* xp = s_xh2 + (u << 3);
                ga = fmaf(moe_dot16_fp8_u4_fdot2(gq, xp, s_tbl.fp8), gms, ga);
                ua = fmaf(moe_dot16_fp8_u4_fdot2(uq, xp, s_tbl.fp8), ums, ua);
            }
        }
        g_val = wave32_sum_m(ga) * rsg;
        u_val = wave32_sum_m(ua) * rsu;
    } else {
        const void* g_pay = is_shared ? shared_gate_w : e_payload;
        const void* u_pay = is_shared ? shared_up_w   : e_payload;
        const int N_mat = is_shared ? inter_size : (2 * inter_size);
        const int u_row = is_shared ? ch : (inter_size + ch);
        g_val = wave32_sum_m(moe_vq_row_dot_h2_lane(s_xh2, g_pay, ch, N_mat, hidden_size, e_codec,
                                                    s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.l4, lane));
        u_val = wave32_sum_m(moe_vq_row_dot_h2_lane(s_xh2, u_pay, u_row, N_mat, hidden_size, e_codec,
                                                    s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.l4, lane));
    }

    if (lane == 0) {
        scratch_inter[static_cast<size_t>(pair_idx) * inter_size + ch] = silu_f(g_val) * u_val;
    }
}

// Phase 3: Ultra-Lean SoA uint4 + fdot2 MoE Down + Reduce!
// Unified single loop (routed + shared -> V <= 56 instead of 200!), ZERO s_if32 (LDS = 5.6..11 KB!),
// 128 threads/block (4 warps) -> 128 blocks across 64 CUs = 2-4 WG/CU for full memory-latency hiding!
template <int ROWS_PER_WAVE, bool USE_VQ, bool HAS_FP8>
__global__ __launch_bounds__(128)
void roq_moe_down_reduce_soa_tpl(const float* __restrict__ scratch_inter,
                                 const int32_t* __restrict__ topk_ids,
                                 const float* __restrict__ topk_weights,
                                 const void* __restrict__ down_payload,
                                 Codec down_codec,
                                 uint32_t down_hadamard_seed,
                                 const __half* __restrict__ cb_4d,
                                 const __half* __restrict__ cb_4d_pos,
                                 const __half* __restrict__ cb_2d,
                                 float* __restrict__ out,
                                 int num_tokens, int hidden_size, int inter_size,
                                 int top_k, bool accumulate,
                                 const void* __restrict__ shared_down_w,
                                 Codec shared_codec, uint32_t shared_dn_seed,
                                 const float* __restrict__ shared_gate_logit) {
    extern __shared__ uint8_t smem_raw[];
    const int slots = shared_down_w ? (top_k + 1) : top_k;
    moe_f16x2_t* s_ih2 = reinterpret_cast<moe_f16x2_t*>(smem_raw);
    const size_t ih2_bytes = static_cast<size_t>(slots) * (inter_size >> 1) * sizeof(moe_f16x2_t);

    uint32_t*    s_cb4_lo  = USE_VQ ? reinterpret_cast<uint32_t*>(smem_raw + ih2_bytes) : nullptr;
    uint32_t*    s_cb4_hi  = USE_VQ ? (s_cb4_lo + 256) : nullptr;
    uint32_t*    s_cb4p_lo = USE_VQ ? (s_cb4_hi + 256) : nullptr;
    uint32_t*    s_cb4p_hi = USE_VQ ? (s_cb4p_lo + 256) : nullptr;
    moe_f16x2_t* s_cb2     = USE_VQ ? reinterpret_cast<moe_f16x2_t*>(s_cb4p_hi + 256) : nullptr;

    __shared__ moe_f16x2_t s_nf4_lut[256];
    __shared__ uint16_t    s_fp8_h16[HAS_FP8 ? 256 : 1];
    __shared__ int32_t     s_eids[16];
    __shared__ float       s_ew[16];

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int tok = blockIdx.y;

    for (int i = tid; i < 256; i += 128) {
        s_nf4_lut[i] = moe_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[i & 15]),
                                   static_cast<_Float16>(kRoqNF4Levels[(i >> 4) & 15])};
        if constexpr (HAS_FP8) {
            _Float16 h = static_cast<_Float16>(dev_fp8_to_f32_m(static_cast<uint8_t>(i)));
            uint16_t bits; memcpy(&bits, &h, 2);
            s_fp8_h16[i] = bits;
        }
        if constexpr (USE_VQ) {
            if (cb_4d) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d);
                s_cb4_lo[i] = p[i * 2 + 0]; s_cb4_hi[i] = p[i * 2 + 1];
            }
            if (cb_4d_pos) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d_pos);
                s_cb4p_lo[i] = p[i * 2 + 0]; s_cb4p_hi[i] = p[i * 2 + 1];
            }
            if (cb_2d) s_cb2[i] = reinterpret_cast<const moe_f16x2_t*>(cb_2d)[i];
        }
    }
    if (tid < top_k) {
        s_eids[tid] = topk_ids[tok * top_k + tid];
        s_ew[tid]   = topk_weights[tok * top_k + tid];
    } else if (tid == top_k && shared_down_w != nullptr) {
        s_eids[top_k] = -1;
        s_ew[top_k]   = shared_gate_logit ? (1.0f / (1.0f + __expf(-shared_gate_logit[tok]))) : 1.0f;
    }

    // Load scratch_inter[tok, slots, inter_size], apply inline FWHT-128, write ONLY half2!
    const int blks_per_slot = inter_size >> 7;
    const int total_blks = slots * blks_per_slot;
    const float* tok_inter = scratch_inter + static_cast<size_t>(tok) * slots * inter_size;
    for (int wb = wid; wb < total_blks; wb += 4) {
        const int s_idx = wb / blks_per_slot;
        const int b_idx = wb % blks_per_slot;
        const int off = s_idx * inter_size + (b_idx << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(tok_inter + off);
        uint32_t seed = (s_idx == top_k) ? shared_dn_seed : down_hadamard_seed;
        if (seed != 0) xv = wave32_fwht128_moe(xv, lane, seed);
        s_ih2[(off >> 1) + 0] = moe_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        s_ih2[(off >> 1) + 1] = moe_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    __syncthreads();

    constexpr int LANES_PER_ROW = 32 / ROWS_PER_WAVE; // 8 for inter=256, 16 for inter=512
    const int row_sub = lane / LANES_PER_ROW;
    const int rlane   = lane & (LANES_PER_ROW - 1);
    const int row_base = (blockIdx.x * 4 + wid) * ROWS_PER_WAVE;
    const int row = row_base + row_sub;
    if (row >= hidden_size) return;

    const size_t homo_stride = (down_codec == Codec::EXPERT_MIXED) ? 0 : matrix_payload_bytes(hidden_size, inter_size, down_codec);
    const ExpertSlice* slices = (down_codec == Codec::EXPERT_MIXED) ? static_cast<const ExpertSlice*>(down_payload) : nullptr;
    float total_out = 0.0f;

    // Single unified loop over routed experts + optional shared expert (no duplicated lambda!)
    for (int k = 0; k < slots; ++k) {
        const bool is_sh = (k == top_k);
        const float weight = s_ew[k];
        Codec ec;
        const void* pay;
        if (is_sh) {
            ec = shared_codec;
            pay = shared_down_w;
        } else {
            const int eid = s_eids[k];
            ec = slices ? static_cast<Codec>(slices[eid].codec) : down_codec;
            pay = slices ? (static_cast<const uint8_t*>(down_payload) + slices[eid].rel_offset)
                         : (static_cast<const uint8_t*>(down_payload) + static_cast<size_t>(eid) * homo_stride);
        }
        const moe_f16x2_t* xh_slot = s_ih2 + static_cast<size_t>(k) * (inter_size >> 1);
        const size_t rs_bytes = row_scales_padded_bytes(hidden_size, ec);

        if (ec == Codec::ROQ_L4_NF4) {
            const float ss = static_cast<const float*>(pay)[row];
            const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(hidden_size) * (inter_size >> 1);
            const int u4_r = inter_size >> 5;
            uint4 qw = qb[static_cast<size_t>(row) * u4_r + rlane];
            float ms = dev_fp8_to_f32_m(msb[static_cast<size_t>(row) * u4_r + rlane]);
            float acc = moe_dot32_l4_u4_fdot2(qw, xh_slot + (rlane << 4), s_nf4_lut) * ms;
            #pragma unroll
            for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
            total_out = fmaf(acc * ss, weight, total_out);
        } else if constexpr (HAS_FP8) {
            if (ec == Codec::ROQ_FP8M) {
                const float ss = static_cast<const float*>(pay)[row];
                const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
                const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(hidden_size) * inter_size;
                const int u4_r = inter_size >> 4;
                const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
                const uint8_t* msr = msb + static_cast<size_t>(row) * (inter_size >> 5);
                const int u0 = rlane * 2;
                float ms = dev_fp8_to_f32_m(msr[rlane]);
                float d = (moe_dot16_fp8_u4_fdot2(qr[u0 + 0], xh_slot + ((u0 + 0) << 3), s_fp8_h16) +
                           moe_dot16_fp8_u4_fdot2(qr[u0 + 1], xh_slot + ((u0 + 1) << 3), s_fp8_h16)) * ms;
                #pragma unroll
                for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) d += __shfl_down(d, off, 32);
                total_out = fmaf(d * ss, weight, total_out);
                continue;
            }
        }
        if constexpr (USE_VQ) {
            if (ec == Codec::ROQ_L2) {
                // 8-lane/16-lane sub-warp parallel L2 (4 rows/wave for inter=256, 2 rows/wave for inter=512 -> 4x faster!)
                const float ss = static_cast<const float*>(pay)[row];
                const BlockL2* rblks = reinterpret_cast<const BlockL2*>(static_cast<const uint8_t*>(pay) + rs_bytes) +
                                       static_cast<size_t>(row) * (inter_size >> 7);
                const BlockL2* blk = rblks + (rlane >> 2);
                const int g = rlane & 3;
                const uint64_t idx8 = *reinterpret_cast<const uint64_t*>(blk->idx + (g << 3));
                const float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
                const moe_f16x2_t* xp = xh_slot + (rlane << 4);
                float dot = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t pair = static_cast<uint32_t>((idx8 >> (q * 16)) & 0xFFFFu);
                    const uint32_t id0 = pair & 0xFFu, id1 = pair >> 8;
                    uint32_t l0 = s_cb4_lo[id0], h0 = s_cb4_hi[id0];
                    uint32_t l1 = s_cb4_lo[id1], h1 = s_cb4_hi[id1];
                    const uint4 xv = *reinterpret_cast<const uint4*>(xp + (q << 2));
                    moe_f16x2_t a0, a1, a2, a3, w0, w1, w2, w3;
                    memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                    memcpy(&w0, &l0, 4); memcpy(&w1, &h0, 4); memcpy(&w2, &l1, 4); memcpy(&w3, &h1, 4);
                    dot = moe_fdot2(w0, a0, dot); dot = moe_fdot2(w1, a1, dot);
                    dot = moe_fdot2(w2, a2, dot); dot = moe_fdot2(w3, a3, dot);
                }
                float acc = dot * ms;
                #pragma unroll
                for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
                total_out = fmaf(acc * ss, weight, total_out);
            } else if (ec == Codec::ROQ_L3) {
                // 8-lane/16-lane sub-warp parallel L3 (ZERO for-sr serialization, 4x faster!)
                const float ss = static_cast<const float*>(pay)[row];
                const BlockL3* rblks = reinterpret_cast<const BlockL3*>(static_cast<const uint8_t*>(pay) + rs_bytes) +
                                       static_cast<size_t>(row) * (inter_size >> 7);
                const BlockL3* blk = rblks + (rlane >> 2);
                const int g = rlane & 3;
                const uint64_t idx8 = *reinterpret_cast<const uint64_t*>(blk->idx + (g << 3));
                const uint32_t s32  = blk->signs[g];
                const float ms = dev_fp8_to_f32_m(blk->micro_scales[g]);
                const moe_f16x2_t* xp = xh_slot + (rlane << 4);
                float dot = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t pair = static_cast<uint32_t>((idx8 >> (q * 16)) & 0xFFFFu);
                    const uint32_t s8   = (s32 >> (q * 8)) & 0xFFu;
                    const uint32_t id0 = pair & 0xFFu, id1 = pair >> 8;
                    uint32_t l0 = s_cb4p_lo[id0] ^ (((s8 & 1u) << 15) | (((s8 >> 1) & 1u) << 31));
                    uint32_t h0 = s_cb4p_hi[id0] ^ ((((s8 >> 2) & 1u) << 15) | (((s8 >> 3) & 1u) << 31));
                    uint32_t l1 = s_cb4p_lo[id1] ^ ((((s8 >> 4) & 1u) << 15) | (((s8 >> 5) & 1u) << 31));
                    uint32_t h1 = s_cb4p_hi[id1] ^ ((((s8 >> 6) & 1u) << 15) | (((s8 >> 7) & 1u) << 31));
                    const uint4 xv = *reinterpret_cast<const uint4*>(xp + (q << 2));
                    moe_f16x2_t a0, a1, a2, a3, w0, w1, w2, w3;
                    memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                    memcpy(&w0, &l0, 4); memcpy(&w1, &h0, 4); memcpy(&w2, &l1, 4); memcpy(&w3, &h1, 4);
                    dot = moe_fdot2(w0, a0, dot); dot = moe_fdot2(w1, a1, dot);
                    dot = moe_fdot2(w2, a2, dot); dot = moe_fdot2(w3, a3, dot);
                }
                float acc = dot * ms;
                #pragma unroll
                for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
                total_out = fmaf(acc * ss, weight, total_out);
            } else if (ec != Codec::ROQ_L4_NF4 && ec != Codec::ROQ_FP8M) {
                #pragma unroll
                for (int sr = 0; sr < ROWS_PER_WAVE; ++sr) {
                    const int rr = row_base + sr;
                    if (rr < hidden_size) {
                        float d = moe_vq_row_dot_h2_lane(xh_slot, pay, rr, hidden_size, inter_size, ec,
                                                         s_cb4_lo, s_cb4_hi, s_cb4p_lo, s_cb4p_hi, s_cb2, lane);
                        float s = __shfl(wave32_sum_m(d), 0, 32);
                        if (row_sub == sr && rlane == 0) total_out = fmaf(s, weight, total_out);
                    }
                }
            }
        }
    }

    if (rlane == 0) {
        size_t oidx = static_cast<size_t>(tok) * hidden_size + row;
        if (accumulate) out[oidx] += total_out;
        else            out[oidx]  = total_out;
    }
}

// ============================================================================
// Phase 3: Expert-Deduplicated M=2..5 SoA+VQ MoE Kernels (100% HIP-Graph Safe!)
// Loads each UNIQUE routed expert + shared expert ONCE across all sharing tokens!
// ============================================================================
__global__ __launch_bounds__(32)
void moe_build_dedup_table_kernel(const int32_t* __restrict__ topk_ids,
                                  int32_t* __restrict__ d_dedup,
                                  int M, int top_k) {
    __shared__ int32_t s_eids[48];
    __shared__ int32_t s_masks[48];
    __shared__ int32_t s_slots[48 * 8];
    const int lane = threadIdx.x;
    for (int i = lane; i < 48 * 8; i += 32) s_slots[i] = -1;
    __syncthreads();
    if (lane == 0) {
        int num_u = 0;
        for (int t = 0; t < M; ++t) {
            for (int s = 0; s < top_k; ++s) {
                int32_t eid = topk_ids[t * top_k + s];
                int found = -1;
                for (int u = 0; u < num_u; ++u) {
                    if (s_eids[u] == eid) { found = u; break; }
                }
                if (found < 0) {
                    found = num_u++;
                    s_eids[found] = eid;
                    s_masks[found] = 0;
                }
                s_masks[found] |= (1 << t);
                s_slots[found * 8 + t] = s;
            }
        }
        d_dedup[0] = num_u;
    }
    __syncthreads();
    const int num_u = d_dedup[0];
    for (int u = lane; u < num_u; u += 32) {
        d_dedup[1 + u]  = s_eids[u];
        d_dedup[64 + u] = s_masks[u];
    }
    for (int i = lane; i < num_u * 8; i += 32) {
        d_dedup[128 + i] = s_slots[i];
    }
}

template <int M_TPL>
__device__ __forceinline__ void moe_dot32_l4_u4_fdot2_mask(
    uint4 qw, const moe_f16x2_t* __restrict__ s_xh2_base, int kh, int g_off,
    const moe_f16x2_t* __restrict__ s_lut, float ms, int mask, float acc[M_TPL]) {
    const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
    float d[M_TPL];
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) d[t] = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t w = ws[q];
        const moe_f16x2_t w0 = s_lut[(w      ) & 0xFFu];
        const moe_f16x2_t w1 = s_lut[(w >>  8) & 0xFFu];
        const moe_f16x2_t w2 = s_lut[(w >> 16) & 0xFFu];
        const moe_f16x2_t w3 = s_lut[(w >> 24) & 0xFFu];
        const int off = g_off + (q << 2);
        #pragma unroll
        for (int t = 0; t < M_TPL; ++t) {
            if ((mask >> t) & 1) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + t * kh + off);
                moe_f16x2_t a0, a1, a2, a3;
                memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
                memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                d[t] = moe_fdot2(w0, a0, d[t]);
                d[t] = moe_fdot2(w1, a1, d[t]);
                d[t] = moe_fdot2(w2, a2, d[t]);
                d[t] = moe_fdot2(w3, a3, d[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) if ((mask >> t) & 1) acc[t] = fmaf(d[t], ms, acc[t]);
}

template <int M_TPL>
__device__ __forceinline__ void moe_dot16_fp8_u4_fdot2_mask(
    uint4 qw, const moe_f16x2_t* __restrict__ s_xh2_base, int kh, int u_off,
    const uint16_t* __restrict__ s_fp8_h16, float ms, int mask, float acc[M_TPL]) {
    const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
    float d[M_TPL];
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) d[t] = 0.0f;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint32_t wa = ws[q * 2 + 0], wb = ws[q * 2 + 1];
        uint32_t p0 = static_cast<uint32_t>(s_fp8_h16[(wa      ) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wa >>  8) & 0xFFu]) << 16);
        uint32_t p1 = static_cast<uint32_t>(s_fp8_h16[(wa >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wa >> 24) & 0xFFu]) << 16);
        uint32_t p2 = static_cast<uint32_t>(s_fp8_h16[(wb      ) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wb >>  8) & 0xFFu]) << 16);
        uint32_t p3 = static_cast<uint32_t>(s_fp8_h16[(wb >> 16) & 0xFFu]) | (static_cast<uint32_t>(s_fp8_h16[(wb >> 24) & 0xFFu]) << 16);
        moe_f16x2_t w0, w1, w2, w3;
        memcpy(&w0, &p0, 4); memcpy(&w1, &p1, 4); memcpy(&w2, &p2, 4); memcpy(&w3, &p3, 4);
        const int off = u_off + (q << 2);
        #pragma unroll
        for (int t = 0; t < M_TPL; ++t) {
            if ((mask >> t) & 1) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + t * kh + off);
                moe_f16x2_t a0, a1, a2, a3;
                memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
                memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                d[t] = moe_fdot2(w0, a0, d[t]);
                d[t] = moe_fdot2(w1, a1, d[t]);
                d[t] = moe_fdot2(w2, a2, d[t]);
                d[t] = moe_fdot2(w3, a3, d[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) if ((mask >> t) & 1) acc[t] = fmaf(d[t], ms, acc[t]);
}

// Batched weight-reusing FP16 fdot2 VQ row dot for active tokens in `mask` (L2, L3, L4_VQ)
template <int M_TPL>
__device__ __forceinline__ void moe_vq_row_dot_h2_dedup_lane(
    const moe_f16x2_t* __restrict__ s_xh2_base, int kh_stride,
    const int32_t* __restrict__ slot_offsets_kh, // nullptr -> use t * kh_stride directly
    int mask,
    const void* __restrict__ mat_payload,
    int row, int N, int K, Codec codec,
    const uint32_t* __restrict__ s_cb4_lo, const uint32_t* __restrict__ s_cb4_hi,
    const uint32_t* __restrict__ s_cb4p_lo, const uint32_t* __restrict__ s_cb4p_hi,
    const moe_f16x2_t* __restrict__ s_cb2,
    int lane, float out_acc[M_TPL]) {
    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float super_scale = static_cast<const float*>(mat_payload)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(mat_payload) + rs_bytes;
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) out_acc[t] = 0.0f;

    if (codec == Codec::ROQ_L2) {
        const BlockL2* row_blks = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL2* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4_lo[id0], h0 = s_cb4_hi[id0];
            uint32_t l1 = s_cb4_lo[id1], h1 = s_cb4_hi[id1];
            moe_f16x2_t w0, w1, w2, w3;
            memcpy(&w0, &l0, 4); memcpy(&w1, &h0, 4); memcpy(&w2, &l1, 4); memcpy(&w3, &h1, 4);
            #pragma unroll
            for (int t = 0; t < M_TPL; ++t) {
                if ((mask >> t) & 1) {
                    const int base_off = slot_offsets_kh ? slot_offsets_kh[t] : (t * kh_stride);
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + base_off + kh);
                    moe_f16x2_t a0, a1, a2, a3;
                    memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                    float dot = moe_fdot2(w0, a0, 0.0f);
                    dot = moe_fdot2(w1, a1, dot);
                    dot = moe_fdot2(w2, a2, dot);
                    dot = moe_fdot2(w3, a3, dot);
                    out_acc[t] = fmaf(dot, ms, out_acc[t]);
                }
            }
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* row_blks = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2, sshift2 = (pair_in_blk & 3) << 3;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL3* blk = row_blks + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            uint32_t s8 = (blk->signs[g2] >> sshift2) & 0xFFu;
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4p_lo[id0] ^ (((s8 & 1u) << 15) | (((s8 >> 1) & 1u) << 31));
            uint32_t h0 = s_cb4p_hi[id0] ^ ((((s8 >> 2) & 1u) << 15) | (((s8 >> 3) & 1u) << 31));
            uint32_t l1 = s_cb4p_lo[id1] ^ ((((s8 >> 4) & 1u) << 15) | (((s8 >> 5) & 1u) << 31));
            uint32_t h1 = s_cb4p_hi[id1] ^ ((((s8 >> 6) & 1u) << 15) | (((s8 >> 7) & 1u) << 31));
            moe_f16x2_t w0, w1, w2, w3;
            memcpy(&w0, &l0, 4); memcpy(&w1, &h0, 4); memcpy(&w2, &l1, 4); memcpy(&w3, &h1, 4);
            #pragma unroll
            for (int t = 0; t < M_TPL; ++t) {
                if ((mask >> t) & 1) {
                    const int base_off = slot_offsets_kh ? slot_offsets_kh[t] : (t * kh_stride);
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + base_off + kh);
                    moe_f16x2_t a0, a1, a2, a3;
                    memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                    float dot = moe_fdot2(w0, a0, 0.0f);
                    dot = moe_fdot2(w1, a1, dot);
                    dot = moe_fdot2(w2, a2, dot);
                    dot = moe_fdot2(w3, a3, dot);
                    out_acc[t] = fmaf(dot, ms, out_acc[t]);
                }
            }
        }
    } else if (codec == Codec::ROQ_L4_VQ) {
        const BlockL4VQ* row_blks = reinterpret_cast<const BlockL4VQ*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4VQ* blk = row_blks + b + blk_sub2;
            uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (pair_in_blk << 2));
            float ms = dev_fp8_to_f32_m(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            moe_f16x2_t w0 = s_cb2[(idx4      ) & 0xFFu];
            moe_f16x2_t w1 = s_cb2[(idx4 >>  8) & 0xFFu];
            moe_f16x2_t w2 = s_cb2[(idx4 >> 16) & 0xFFu];
            moe_f16x2_t w3 = s_cb2[(idx4 >> 24) & 0xFFu];
            #pragma unroll
            for (int t = 0; t < M_TPL; ++t) {
                if ((mask >> t) & 1) {
                    const int base_off = slot_offsets_kh ? slot_offsets_kh[t] : (t * kh_stride);
                    const uint4 xv = *reinterpret_cast<const uint4*>(s_xh2_base + base_off + kh);
                    moe_f16x2_t a0, a1, a2, a3;
                    memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4); memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
                    float dot = moe_fdot2(w0, a0, 0.0f);
                    dot = moe_fdot2(w1, a1, dot);
                    dot = moe_fdot2(w2, a2, dot);
                    dot = moe_fdot2(w3, a3, dot);
                    out_acc[t] = fmaf(dot, ms, out_acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) out_acc[t] *= super_scale;
}

template <int M_TPL>
__global__ __launch_bounds__(256)
void roq_moe_gate_up_dedup_soa_tpl(const float* __restrict__ x_rot,
                                   const int32_t* __restrict__ d_dedup,
                                   const void* __restrict__ gate_up_payload,
                                   Codec gate_up_codec,
                                   const __half* __restrict__ cb_4d,
                                   const __half* __restrict__ cb_4d_pos,
                                   const __half* __restrict__ cb_2d,
                                   float* __restrict__ scratch_inter,
                                   int hidden_size, int inter_size, int top_k,
                                   const float* __restrict__ x_raw_shared,
                                   const void* __restrict__ shared_gate_w,
                                   const void* __restrict__ shared_up_w,
                                   Codec shared_codec, uint32_t shared_gu_seed) {
    const int u = blockIdx.y;
    const bool is_shared = (shared_gate_w != nullptr && u == M_TPL * top_k);
    const int num_u = d_dedup[0];
    if (!is_shared && u >= num_u) return;

    __shared__ union {
        struct { uint32_t lo[256]; uint32_t hi[256]; } cb;
        moe_f16x2_t l4[256];
        uint16_t    fp8[256];
    } s_tbl;
    __shared__ moe_f16x2_t s_xh2[M_TPL * 1024]; // 8..20 KB LDS

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slots = shared_gate_w ? (top_k + 1) : top_k;

    const void* e_payload = nullptr;
    Codec e_codec = is_shared ? shared_codec : gate_up_codec;
    int mask = (1 << M_TPL) - 1;
    if (!is_shared) {
        const int expert_id = d_dedup[1 + u];
        mask = d_dedup[64 + u];
        if (gate_up_codec == Codec::EXPERT_MIXED) {
            const ExpertSlice* slices = static_cast<const ExpertSlice*>(gate_up_payload);
            e_codec = static_cast<Codec>(slices[expert_id].codec);
            e_payload = static_cast<const uint8_t*>(gate_up_payload) + slices[expert_id].rel_offset;
        } else {
            size_t stride = matrix_payload_bytes(2 * inter_size, hidden_size, gate_up_codec);
            e_payload = static_cast<const uint8_t*>(gate_up_payload) + static_cast<size_t>(expert_id) * stride;
        }
    }

    const bool is_soa_e = codec_supports_soa(e_codec);
    if (e_codec == Codec::ROQ_L4_NF4) {
        s_tbl.l4[tid] = moe_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                                    static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    } else if (e_codec == Codec::ROQ_L4_INT) {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        s_tbl.l4[tid] = moe_f16x2_t{static_cast<_Float16>(static_cast<float>(v0)),
                                    static_cast<_Float16>(static_cast<float>(v1))};
    } else if (e_codec == Codec::ROQ_FP8M) {
        _Float16 h = static_cast<_Float16>(dev_fp8_to_f32_m(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &h, 2);
        s_tbl.fp8[tid] = bits;
    } else if (e_codec == Codec::ROQ_L2 && cb_4d) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d);
        s_tbl.cb.lo[tid] = p[tid * 2 + 0]; s_tbl.cb.hi[tid] = p[tid * 2 + 1];
    } else if (e_codec == Codec::ROQ_L3 && cb_4d_pos) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d_pos);
        s_tbl.cb.lo[tid] = p[tid * 2 + 0]; s_tbl.cb.hi[tid] = p[tid * 2 + 1];
    } else if (e_codec == Codec::ROQ_L4_VQ && cb_2d) {
        s_tbl.l4[tid] = reinterpret_cast<const moe_f16x2_t*>(cb_2d)[tid];
    }

    const int kh = hidden_size >> 1;
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) {
        if ((mask >> t) & 1) {
            moe_f16x2_t* dst_h2 = s_xh2 + t * kh;
            if (!is_shared) {
                const float* x_g = x_rot + static_cast<size_t>(t) * hidden_size;
                for (int i = tid; i < (hidden_size >> 2); i += 256) {
                    float4 fv = reinterpret_cast<const float4*>(x_g)[i];
                    dst_h2[i * 2 + 0] = moe_f16x2_t{static_cast<_Float16>(fv.x), static_cast<_Float16>(fv.y)};
                    dst_h2[i * 2 + 1] = moe_f16x2_t{static_cast<_Float16>(fv.z), static_cast<_Float16>(fv.w)};
                }
            } else {
                const float* x_g = x_raw_shared + static_cast<size_t>(t) * hidden_size;
                const int num_blocks = hidden_size >> 7;
                for (int blk = wid; blk < num_blocks; blk += 8) {
                    const int kb = (blk << 7) + (lane << 2);
                    float4 xv = *reinterpret_cast<const float4*>(x_g + kb);
                    if (shared_gu_seed != 0 && shared_codec != Codec::BF16) {
                        xv = wave32_fwht128_moe(xv, lane, shared_gu_seed);
                    }
                    dst_h2[(kb >> 1) + 0] = moe_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
                    dst_h2[(kb >> 1) + 1] = moe_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
                }
            }
        }
    }
    __syncthreads();

    const int ch = blockIdx.x * 8 + wid;
    if (ch >= inter_size) return;

    float ga[M_TPL], ua[M_TPL];
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }

    const int N_mat = is_shared ? inter_size : (2 * inter_size);
    const void* g_pay = is_shared ? shared_gate_w : e_payload;
    const void* u_pay = is_shared ? shared_up_w   : e_payload;
    const int g_row = ch;
    const int u_row = is_shared ? ch : (inter_size + ch);

    if (is_soa_e) {
        const size_t rs_bytes = row_scales_padded_bytes(N_mat, e_codec);
        const float rsg = static_cast<const float*>(g_pay)[g_row];
        const float rsu = static_cast<const float*>(u_pay)[u_row];
        const uint4* g_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(g_pay) + rs_bytes);
        const uint4* u_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(u_pay) + rs_bytes);

        if (e_codec == Codec::ROQ_L4_NF4 || e_codec == Codec::ROQ_L4_INT) {
            const int u4_r = hidden_size >> 5;
            const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
            const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
            const uint4* g_qr = g_qb + static_cast<size_t>(g_row) * u4_r;
            const uint4* u_qr = u_qb + static_cast<size_t>(u_row) * u4_r;
            const uint8_t* g_msr = g_msb + static_cast<size_t>(g_row) * u4_r;
            const uint8_t* u_msr = u_msb + static_cast<size_t>(u_row) * u4_r;
            for (int g = lane; g < u4_r; g += 32) {
                uint4 gq = g_qr[g], uq = u_qr[g];
                float gms = dev_fp8_to_f32_m(g_msr[g]);
                float ums = dev_fp8_to_f32_m(u_msr[g]);
                const int g_off = g << 4;
                moe_dot32_l4_u4_fdot2_mask<M_TPL>(gq, s_xh2, kh, g_off, s_tbl.l4, gms, mask, ga);
                moe_dot32_l4_u4_fdot2_mask<M_TPL>(uq, s_xh2, kh, g_off, s_tbl.l4, ums, mask, ua);
            }
        } else {
            const int u4_r = hidden_size >> 4;
            const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + static_cast<size_t>(N_mat) * hidden_size;
            const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + static_cast<size_t>(N_mat) * hidden_size;
            const uint4* g_qr = g_qb + static_cast<size_t>(g_row) * u4_r;
            const uint4* u_qr = u_qb + static_cast<size_t>(u_row) * u4_r;
            const uint8_t* g_msr = g_msb + static_cast<size_t>(g_row) * (hidden_size >> 5);
            const uint8_t* u_msr = u_msb + static_cast<size_t>(u_row) * (hidden_size >> 5);
            for (int ui = lane; ui < u4_r; ui += 32) {
                uint4 gq = g_qr[ui], uq = u_qr[ui];
                float gms = dev_fp8_to_f32_m(g_msr[ui >> 1]);
                float ums = dev_fp8_to_f32_m(u_msr[ui >> 1]);
                const int u_off = ui << 3;
                moe_dot16_fp8_u4_fdot2_mask<M_TPL>(gq, s_xh2, kh, u_off, s_tbl.fp8, gms, mask, ga);
                moe_dot16_fp8_u4_fdot2_mask<M_TPL>(uq, s_xh2, kh, u_off, s_tbl.fp8, ums, mask, ua);
            }
        }
        #pragma unroll
        for (int t = 0; t < M_TPL; ++t) {
            if ((mask >> t) & 1) {
                float gv = wave32_sum_m(ga[t]) * rsg;
                float uv = wave32_sum_m(ua[t]) * rsu;
                if (lane == 0) {
                    int dst_slot = is_shared ? top_k : d_dedup[128 + u * 8 + t];
                    scratch_inter[(static_cast<size_t>(t) * slots + dst_slot) * inter_size + ch] = silu_f(gv) * uv;
                }
            }
        }
    } else {
        moe_vq_row_dot_h2_dedup_lane<M_TPL>(s_xh2, kh, nullptr, mask, g_pay, g_row, N_mat, hidden_size, e_codec,
                                            s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.l4, lane, ga);
        moe_vq_row_dot_h2_dedup_lane<M_TPL>(s_xh2, kh, nullptr, mask, u_pay, u_row, N_mat, hidden_size, e_codec,
                                            s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.cb.lo, s_tbl.cb.hi, s_tbl.l4, lane, ua);
        #pragma unroll
        for (int t = 0; t < M_TPL; ++t) {
            if ((mask >> t) & 1) {
                float gv = wave32_sum_m(ga[t]);
                float uv = wave32_sum_m(ua[t]);
                if (lane == 0) {
                    int dst_slot = is_shared ? top_k : d_dedup[128 + u * 8 + t];
                    scratch_inter[(static_cast<size_t>(t) * slots + dst_slot) * inter_size + ch] = silu_f(gv) * uv;
                }
            }
        }
    }
}

template <int M_TPL, int ROWS_PER_WAVE, bool USE_VQ, bool HAS_FP8>
__global__ __launch_bounds__(128)
void roq_moe_down_dedup_soa_tpl(const float* __restrict__ scratch_inter,
                                const int32_t* __restrict__ d_dedup,
                                const float* __restrict__ topk_weights,
                                const void* __restrict__ down_payload,
                                Codec down_codec,
                                uint32_t down_hadamard_seed,
                                const __half* __restrict__ cb_4d,
                                const __half* __restrict__ cb_4d_pos,
                                const __half* __restrict__ cb_2d,
                                float* __restrict__ out,
                                int hidden_size, int inter_size,
                                int top_k, bool accumulate,
                                const void* __restrict__ shared_down_w,
                                Codec shared_codec, uint32_t shared_dn_seed,
                                const float* __restrict__ shared_gate_logit) {
    extern __shared__ uint8_t smem_raw[];
    const int slots = shared_down_w ? (top_k + 1) : top_k;
    const int ih = inter_size >> 1;
    moe_f16x2_t* s_ih2 = reinterpret_cast<moe_f16x2_t*>(smem_raw);
    const size_t ih2_bytes = static_cast<size_t>(M_TPL) * slots * ih * sizeof(moe_f16x2_t);

    uint32_t*    s_cb4_lo  = USE_VQ ? reinterpret_cast<uint32_t*>(smem_raw + ih2_bytes) : nullptr;
    uint32_t*    s_cb4_hi  = USE_VQ ? (s_cb4_lo + 256) : nullptr;
    uint32_t*    s_cb4p_lo = USE_VQ ? (s_cb4_hi + 256) : nullptr;
    uint32_t*    s_cb4p_hi = USE_VQ ? (s_cb4p_lo + 256) : nullptr;
    moe_f16x2_t* s_cb2     = USE_VQ ? reinterpret_cast<moe_f16x2_t*>(s_cb4p_hi + 256) : nullptr;

    __shared__ moe_f16x2_t s_nf4_lut[256];
    __shared__ uint16_t    s_fp8_h16[HAS_FP8 ? 256 : 1];
    __shared__ float       s_ew[M_TPL][10];

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;

    for (int i = tid; i < 256; i += 128) {
        s_nf4_lut[i] = moe_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[i & 15]),
                                   static_cast<_Float16>(kRoqNF4Levels[(i >> 4) & 15])};
        if constexpr (HAS_FP8) {
            _Float16 h = static_cast<_Float16>(dev_fp8_to_f32_m(static_cast<uint8_t>(i)));
            uint16_t bits; memcpy(&bits, &h, 2);
            s_fp8_h16[i] = bits;
        }
        if constexpr (USE_VQ) {
            if (cb_4d) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d);
                s_cb4_lo[i] = p[i * 2 + 0]; s_cb4_hi[i] = p[i * 2 + 1];
            }
            if (cb_4d_pos) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(cb_4d_pos);
                s_cb4p_lo[i] = p[i * 2 + 0]; s_cb4p_hi[i] = p[i * 2 + 1];
            }
            if (cb_2d) s_cb2[i] = reinterpret_cast<const moe_f16x2_t*>(cb_2d)[i];
        }
    }
    if (tid < M_TPL * slots) {
        int t = tid / slots;
        int sl = tid % slots;
        if (sl < top_k) s_ew[t][sl] = topk_weights[t * top_k + sl];
        else            s_ew[t][sl] = shared_gate_logit ? (1.0f / (1.0f + __expf(-shared_gate_logit[t]))) : 1.0f;
    }

    // Load scratch_inter[0..M_TPL-1, 0..slots-1, 0..inter_size-1], apply inline FWHT-128, write half2 to LDS!
    const int blks_per_slot = inter_size >> 7;
    const int total_blks = M_TPL * slots * blks_per_slot;
    for (int wb = wid; wb < total_blks; wb += 4) {
        const int ts_idx = wb / blks_per_slot;
        const int b_idx  = wb % blks_per_slot;
        const int sl     = ts_idx % slots;
        const int off    = ts_idx * inter_size + (b_idx << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(scratch_inter + off);
        uint32_t seed = (sl == top_k) ? shared_dn_seed : down_hadamard_seed;
        if (seed != 0) xv = wave32_fwht128_moe(xv, lane, seed);
        s_ih2[(off >> 1) + 0] = moe_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        s_ih2[(off >> 1) + 1] = moe_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    __syncthreads();

    constexpr int LANES_PER_ROW = 32 / ROWS_PER_WAVE;
    const int row_sub = lane / LANES_PER_ROW;
    const int rlane   = lane & (LANES_PER_ROW - 1);
    const int row_base = (blockIdx.x * 4 + wid) * ROWS_PER_WAVE;
    const int row = row_base + row_sub;
    if (row >= hidden_size) return;

    const size_t homo_stride = (down_codec == Codec::EXPERT_MIXED) ? 0 : matrix_payload_bytes(hidden_size, inter_size, down_codec);
    const ExpertSlice* slices = (down_codec == Codec::EXPERT_MIXED) ? static_cast<const ExpertSlice*>(down_payload) : nullptr;

    float total_out[M_TPL];
    #pragma unroll
    for (int t = 0; t < M_TPL; ++t) total_out[t] = 0.0f;

    const int num_u = d_dedup[0];
    const int total_u = shared_down_w ? (num_u + 1) : num_u;
    for (int u = 0; u < total_u; ++u) {
        const bool is_sh = (u == num_u);
        int mask = is_sh ? ((1 << M_TPL) - 1) : d_dedup[64 + u];
        Codec ec;
        const void* pay;
        if (is_sh) {
            ec = shared_codec;
            pay = shared_down_w;
        } else {
            const int eid = d_dedup[1 + u];
            ec = slices ? static_cast<Codec>(slices[eid].codec) : down_codec;
            pay = slices ? (static_cast<const uint8_t*>(down_payload) + slices[eid].rel_offset)
                         : (static_cast<const uint8_t*>(down_payload) + static_cast<size_t>(eid) * homo_stride);
        }
        int32_t sl_kh[M_TPL];
        float   ew_t[M_TPL];
        #pragma unroll
        for (int t = 0; t < M_TPL; ++t) {
            int sl = is_sh ? top_k : d_dedup[128 + u * 8 + t];
            sl_kh[t] = (sl >= 0) ? ((t * slots + sl) * ih) : 0;
            ew_t[t]  = (sl >= 0) ? s_ew[t][sl] : 0.0f;
        }
        const size_t rs_bytes = row_scales_padded_bytes(hidden_size, ec);

        if (ec == Codec::ROQ_L4_NF4) {
            const float ss = static_cast<const float*>(pay)[row];
            const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
            const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(hidden_size) * (inter_size >> 1);
            const int u4_r = inter_size >> 5;
            uint4 qw = qb[static_cast<size_t>(row) * u4_r + rlane];
            float ms = dev_fp8_to_f32_m(msb[static_cast<size_t>(row) * u4_r + rlane]);
            #pragma unroll
            for (int t = 0; t < M_TPL; ++t) {
                if ((mask >> t) & 1) {
                    float acc = moe_dot32_l4_u4_fdot2(qw, s_ih2 + sl_kh[t] + (rlane << 4), s_nf4_lut) * ms;
                    #pragma unroll
                    for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
                    total_out[t] = fmaf(acc * ss, ew_t[t], total_out[t]);
                }
            }
        } else if constexpr (HAS_FP8) {
            if (ec == Codec::ROQ_FP8M) {
                const float ss = static_cast<const float*>(pay)[row];
                const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
                const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(hidden_size) * inter_size;
                const int u4_r = inter_size >> 4;
                const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
                const uint8_t* msr = msb + static_cast<size_t>(row) * (inter_size >> 5);
                const int u0 = rlane * 2;
                uint4 qw0 = qr[u0 + 0], qw1 = qr[u0 + 1];
                float ms = dev_fp8_to_f32_m(msr[rlane]);
                #pragma unroll
                for (int t = 0; t < M_TPL; ++t) {
                    if ((mask >> t) & 1) {
                        const moe_f16x2_t* xh_slot = s_ih2 + sl_kh[t];
                        float d = (moe_dot16_fp8_u4_fdot2(qw0, xh_slot + ((u0 + 0) << 3), s_fp8_h16) +
                                   moe_dot16_fp8_u4_fdot2(qw1, xh_slot + ((u0 + 1) << 3), s_fp8_h16)) * ms;
                        #pragma unroll
                        for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) d += __shfl_down(d, off, 32);
                        total_out[t] = fmaf(d * ss, ew_t[t], total_out[t]);
                    }
                }
                continue;
            }
        }
        if constexpr (USE_VQ) {
            if (ec != Codec::ROQ_L4_NF4 && ec != Codec::ROQ_FP8M) {
                #pragma unroll
                for (int sr = 0; sr < ROWS_PER_WAVE; ++sr) {
                    const int rr = row_base + sr;
                    if (rr < hidden_size) {
                        float dv[M_TPL];
                        moe_vq_row_dot_h2_dedup_lane<M_TPL>(s_ih2, ih, sl_kh, mask, pay, rr, hidden_size, inter_size, ec,
                                                            s_cb4_lo, s_cb4_hi, s_cb4p_lo, s_cb4p_hi, s_cb2, lane, dv);
                        #pragma unroll
                        for (int t = 0; t < M_TPL; ++t) {
                            if ((mask >> t) & 1) {
                                float s = __shfl(wave32_sum_m(dv[t]), 0, 32);
                                if (row_sub == sr && rlane == 0) total_out[t] = fmaf(s, ew_t[t], total_out[t]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (rlane == 0) {
        #pragma unroll
        for (int t = 0; t < M_TPL; ++t) {
            size_t oidx = static_cast<size_t>(t) * hidden_size + row;
            if (accumulate) out[oidx] += total_out[t];
            else            out[oidx]  = total_out[t];
        }
    }
}

namespace {
struct GroupedScratch {
    int32_t*     sorted_tok     = nullptr;
    float*       sorted_w       = nullptr;
    int32_t*     slot_to_sorted = nullptr;
    MoeWorkTile* tiles          = nullptr;
    uint32_t*    num_tiles      = nullptr;
    __half*      sorted_out     = nullptr;
    float*       sh_rot         = nullptr;
    float*       sh_g           = nullptr;
    float*       sh_u           = nullptr;
    float*       sh_out         = nullptr;
};
GroupedScratch g_moe_grouped_scratch[2];
} // namespace

void prealloc_moe_grouped_scratch(int dev) {
    if (dev < 0 || dev >= 2) return;
    auto& g = g_moe_grouped_scratch[dev];
    if (g.sorted_tok != nullptr) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    ROQ_HIP_CHECK(hipMalloc(&g.sorted_tok,     2048 * 8 * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&g.sorted_w,       2048 * 8 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&g.slot_to_sorted, 2048 * 8 * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&g.tiles,          1024 * sizeof(MoeWorkTile)));
    ROQ_HIP_CHECK(hipMalloc(&g.num_tiles,      sizeof(uint32_t)));
    ROQ_HIP_CHECK(hipMalloc(&g.sorted_out,     2048 * 8 * 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&g.sh_rot,         2048 * 2048 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&g.sh_g,           2048 * 512 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&g.sh_u,           2048 * 512 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&g.sh_out,         2048 * 2048 * sizeof(float)));
}

void launch_roq_moe_forward(const float* x_rot,
                            const int32_t* topk_ids,
                            const float* topk_weights,
                            const void* gate_up_payload,
                            const void* down_payload,
                            Codec gate_up_codec, Codec down_codec,
                            uint32_t down_hadamard_seed,
                            float* out,
                            float* scratch_inter,
                            int num_tokens, int hidden_size, int inter_size,
                            int num_experts, int top_k,
                            const DeviceCodebooks& cb, hipStream_t stream,
                            bool accumulate,
                            const float* x_raw_for_shared,
                            const void* shared_gate_w, const void* shared_up_w,
                            const void* shared_down_w, Codec shared_codec,
                            uint32_t shared_gu_seed, uint32_t shared_dn_seed,
                            const float* shared_gate_logit,
                            bool is_soa, int32_t* d_dedup,
                            const LoraSlot* down_lora) {
    MoeQtPack qt_pack{
        cb.d_qt10_v2, cb.d_qt125_0_v2, cb.d_qt125_1_v2, cb.d_qt15_v2,
        cb.d_qt175_0_v2, cb.d_qt175_1_v2, cb.d_qt20_v2, cb.d_qt25_v2, cb.d_qt30_v2
    };
    const bool has_v3_codec = is_qt_codec(gate_up_codec) || is_qt_codec(down_codec) ||
                              is_qt_codec(shared_codec) || gate_up_codec == Codec::ROQ_NVFP4 ||
                              down_codec == Codec::ROQ_NVFP4 || shared_codec == Codec::ROQ_NVFP4 ||
                              (cb.use_qt_v2 && (gate_up_codec == Codec::EXPERT_MIXED || down_codec == Codec::EXPERT_MIXED));

    // Fast Token-Grouped WMMA Prefill Path for T >= 16 on quantized ROQ weights!
    if (num_tokens >= 16 && gate_up_codec != Codec::BF16 && down_codec != Codec::BF16 &&
        num_tokens <= 2048 && num_experts <= 256) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        prealloc_moe_grouped_scratch(dev);
        auto& g = g_moe_grouped_scratch[dev];

        // 1. Group tokens by expert & emit BM=64 tiles
        hipLaunchKernelGGL(moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream,
                           topk_ids, topk_weights, g.sorted_tok, g.sorted_w, g.slot_to_sorted,
                           g.tiles, g.num_tiles, num_tokens, top_k, num_experts);

        // 2. Shared expert via WMMA GEMM -> g.sh_out
        const bool has_shared = (shared_gate_w != nullptr && shared_up_w != nullptr &&
                                 shared_down_w != nullptr && shared_gate_logit != nullptr);
        if (has_shared) {
            const float* sh_in = x_raw_for_shared;
            if (shared_gu_seed != 0 && shared_codec != Codec::BF16) {
                launch_fwht128_rademacher(x_raw_for_shared, g.sh_rot, num_tokens, hidden_size, shared_gu_seed, false, stream);
                sh_in = g.sh_rot;
            }
            launch_roq_gemm_wmma(sh_in, shared_gate_w, g.sh_g, num_tokens, inter_size, hidden_size, shared_codec, cb, stream, false, is_soa);
            launch_roq_gemm_wmma(sh_in, shared_up_w,   g.sh_u, num_tokens, inter_size, hidden_size, shared_codec, cb, stream, false, is_soa);
            launch_swiglu_mul(g.sh_g, g.sh_u, g.sh_g, num_tokens * inter_size, stream);
            if (shared_dn_seed != 0 && shared_codec != Codec::BF16) {
                launch_fwht128_rademacher(g.sh_g, g.sh_g, num_tokens, inter_size, shared_dn_seed, false, stream);
            }
            launch_roq_gemm_wmma(g.sh_g, shared_down_w, g.sh_out, num_tokens, hidden_size, inter_size, shared_codec, cb, stream, false, is_soa);
        }

        // 3. Grouped Expert Gate+Up+SwiGLU WMMA:
        //    - Default FP16 WMMA across ALL tiers for guaranteed zero-NaN exact BF16-parity PPL
        //      (FP8 E4M3 WMMA can overflow >448 on outlier MoE activations; opt-in via ROQ_USE_FP8_WMMA=1).
        static const bool use_fp8_wmma = (std::getenv("ROQ_USE_FP8_WMMA") != nullptr);
        const bool moe_fp8_gu = use_fp8_wmma && (gate_up_codec == Codec::EXPERT_MIXED || gate_up_codec == Codec::ROQ_L2 || gate_up_codec == Codec::ROQ_L3);
        const bool moe_fp8_dn = use_fp8_wmma && (down_codec == Codec::EXPERT_MIXED || down_codec == Codec::ROQ_L2 || down_codec == Codec::ROQ_L3);
        const int max_tiles = num_experts + (num_tokens * top_k) / 64;
        dim3 g_gu((inter_size + 31) / 32, max_tiles);
        if (moe_fp8_gu) {
            hipLaunchKernelGGL(roq_moe_gate_up_grouped_wmma_kernel<true>, g_gu, dim3(256), 0, stream,
                               x_rot, g.sorted_tok, g.tiles, g.num_tiles,
                               gate_up_payload, gate_up_codec,
                               cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                               scratch_inter, hidden_size, inter_size, is_soa && !has_v3_codec, qt_pack);
        } else {
            hipLaunchKernelGGL(roq_moe_gate_up_grouped_wmma_kernel<false>, g_gu, dim3(256), 0, stream,
                               x_rot, g.sorted_tok, g.tiles, g.num_tiles,
                               gate_up_payload, gate_up_codec,
                               cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                               scratch_inter, hidden_size, inter_size, is_soa && !has_v3_codec, qt_pack);
        }

        // 4. Optional routed-MoE LoRA Stage 1 (reads unrotated sorted scratch_inter BEFORE in-place FWHT-128!)
        if (down_lora != nullptr) {
            launch_lora_moe_down_stage1(scratch_inter, g.slot_to_sorted, topk_ids, topk_weights,
                                        *down_lora, num_tokens, top_k, top_k, stream);
        }

        // 4b. FWHT-128 on sorted_inter for down projection
        if (down_hadamard_seed != 0) {
            launch_fwht128_rademacher(scratch_inter, scratch_inter, num_tokens * top_k, inter_size,
                                      down_hadamard_seed, false, stream);
        }

        // 5. Grouped Expert Down WMMA (BM=64, BN=64 -> FP16 sorted_out, ZERO atomics!)
        dim3 g_dn((hidden_size + 63) / 64, max_tiles);
        if (moe_fp8_dn) {
            hipLaunchKernelGGL(roq_moe_down_grouped_wmma_kernel<true>, g_dn, dim3(256), 0, stream,
                               scratch_inter, g.sorted_w, g.tiles, g.num_tiles,
                               down_payload, down_codec,
                               cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                               g.sorted_out, hidden_size, inter_size, is_soa && !has_v3_codec, qt_pack);
        } else {
            hipLaunchKernelGGL(roq_moe_down_grouped_wmma_kernel<false>, g_dn, dim3(256), 0, stream,
                               scratch_inter, g.sorted_w, g.tiles, g.num_tiles,
                               down_payload, down_codec,
                               cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                               g.sorted_out, hidden_size, inter_size, is_soa && !has_v3_codec, qt_pack);
        }

        // 6. Deterministic gather-reduce across top_k experts + shared_expert sigmoid gate -> out
        hipLaunchKernelGGL(moe_gather_reduce_kernel, dim3(num_tokens), dim3(256), 0, stream,
                           g.sorted_out, g.slot_to_sorted,
                           has_shared ? g.sh_out : nullptr,
                           has_shared ? shared_gate_logit : nullptr,
                           out, num_tokens, hidden_size, top_k, accumulate);
        if (down_lora != nullptr) {
            launch_lora_moe_down_stage2(topk_ids, *down_lora, out, num_tokens, top_k, stream);
        }
        return;
    }

    const int slots = shared_gate_w ? (top_k + 1) : top_k;
    uint32_t dn_seed = (down_codec != Codec::BF16) ? down_hadamard_seed : 0u;
    uint32_t sh_seed = (shared_down_w && shared_codec != Codec::BF16) ? shared_dn_seed : 0u;

    if (is_soa && !has_v3_codec && hidden_size <= 2048 && (inter_size == 256 || inter_size == 512) &&
        gate_up_codec != Codec::BF16 && down_codec != Codec::BF16) {
        const bool use_vq = (down_codec == Codec::EXPERT_MIXED || down_codec == Codec::ROQ_L2 ||
                             down_codec == Codec::ROQ_L3 || down_codec == Codec::ROQ_L4_VQ ||
                             shared_codec == Codec::ROQ_L2 || shared_codec == Codec::ROQ_L3 ||
                             shared_codec == Codec::ROQ_L4_VQ);
        const bool has_fp8 = (down_codec == Codec::ROQ_FP8M || down_codec == Codec::EXPERT_MIXED ||
                              shared_codec == Codec::ROQ_FP8M);

        // Phase 3: Expert-Deduplicated Gate+Up for M=4..5 (high overlap!) + lean direct SoA for M<=3 (zero dedup overhead!)
        if (d_dedup != nullptr && num_tokens >= 4 && num_tokens <= 5 && top_k <= 8) {
            hipLaunchKernelGGL(moe_build_dedup_table_kernel, dim3(1), dim3(32), 0, stream,
                               topk_ids, d_dedup, num_tokens, top_k);

            auto launch_gu_m = [&](auto m_tag) {
                constexpr int M_TPL = decltype(m_tag)::value;
                dim3 g1(gfx1201_safe_grid_x(static_cast<uint32_t>((inter_size + 7) / 8), 256),
                        M_TPL * top_k + (shared_gate_w ? 1 : 0));
                hipLaunchKernelGGL((roq_moe_gate_up_dedup_soa_tpl<M_TPL>), g1, dim3(256), 0, stream,
                                   x_rot, d_dedup, gate_up_payload, gate_up_codec,
                                   cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                                   scratch_inter, hidden_size, inter_size, top_k,
                                   x_raw_for_shared, shared_gate_w, shared_up_w, shared_codec, shared_gu_seed);
            };
            if (num_tokens == 2)      launch_gu_m(std::integral_constant<int, 2>{});
            else if (num_tokens == 3) launch_gu_m(std::integral_constant<int, 3>{});
            else if (num_tokens == 4) launch_gu_m(std::integral_constant<int, 4>{});
            else                      launch_gu_m(std::integral_constant<int, 5>{});
        } else {
            dim3 g1(gfx1201_safe_grid_x(static_cast<uint32_t>((inter_size + 7) / 8), 256), num_tokens * slots);
            hipLaunchKernelGGL(roq_moe_gate_up_silu_soa_kernel, g1, dim3(256), 0, stream,
                               x_rot, topk_ids, gate_up_payload, gate_up_codec,
                               cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                               scratch_inter, num_tokens, hidden_size, inter_size, top_k,
                               x_raw_for_shared, shared_gate_w, shared_up_w, shared_codec, shared_gu_seed);
        }

        const size_t ih2_smem = static_cast<size_t>(slots) * (inter_size >> 1) * sizeof(moe_f16x2_t);
        const size_t smem = ih2_smem + (use_vq ? 5120 : 0);

        auto launch_dn = [&](auto rpw_tag) {
            constexpr int RPW = decltype(rpw_tag)::value;
            dim3 g2(gfx1201_safe_grid_x(static_cast<uint32_t>((hidden_size + 4 * RPW - 1) / (4 * RPW)), 128), num_tokens);
            if (use_vq && has_fp8) {
                hipLaunchKernelGGL((roq_moe_down_reduce_soa_tpl<RPW, true, true>), g2, dim3(128), smem, stream,
                                   scratch_inter, topk_ids, topk_weights, down_payload, down_codec, dn_seed,
                                   cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                                   out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                                   shared_down_w, shared_codec, sh_seed, shared_gate_logit);
            } else if (use_vq) {
                hipLaunchKernelGGL((roq_moe_down_reduce_soa_tpl<RPW, true, false>), g2, dim3(128), smem, stream,
                                   scratch_inter, topk_ids, topk_weights, down_payload, down_codec, dn_seed,
                                   cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                                   out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                                   shared_down_w, shared_codec, sh_seed, shared_gate_logit);
            } else if (has_fp8) {
                hipLaunchKernelGGL((roq_moe_down_reduce_soa_tpl<RPW, false, true>), g2, dim3(128), smem, stream,
                                   scratch_inter, topk_ids, topk_weights, down_payload, down_codec, dn_seed,
                                   cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                                   out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                                   shared_down_w, shared_codec, sh_seed, shared_gate_logit);
            } else {
                hipLaunchKernelGGL((roq_moe_down_reduce_soa_tpl<RPW, false, false>), g2, dim3(128), smem, stream,
                                   scratch_inter, topk_ids, topk_weights, down_payload, down_codec, dn_seed,
                                   cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                                   out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                                   shared_down_w, shared_codec, sh_seed, shared_gate_logit);
            }
        };
        if (inter_size == 256) launch_dn(std::integral_constant<int, 4>{});
        else                   launch_dn(std::integral_constant<int, 2>{});
        if (down_lora != nullptr) {
            launch_lora_moe_down_add(scratch_inter, nullptr, topk_ids, topk_weights,
                                     *down_lora, out, num_tokens, top_k, slots, stream);
        }
        return;
    }
    dim3 g1(gfx1201_safe_grid_x(static_cast<uint32_t>((inter_size + 7) / 8), 256), num_tokens * slots);
    hipLaunchKernelGGL(roq_moe_gate_up_silu_kernel, g1, dim3(256), 0, stream,
                       x_rot, topk_ids, gate_up_payload, gate_up_codec,
                       cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                       scratch_inter, num_tokens, hidden_size, inter_size, top_k,
                       x_raw_for_shared, shared_gate_w, shared_up_w, shared_codec, shared_gu_seed, qt_pack);

    dim3 g2(gfx1201_safe_grid_x(static_cast<uint32_t>((hidden_size + 7) / 8), 256), num_tokens);
    const size_t inter_smem = static_cast<size_t>(slots) * inter_size * sizeof(float);
    const bool use_vq = (down_codec == Codec::EXPERT_MIXED || down_codec == Codec::ROQ_L2 ||
                         down_codec == Codec::ROQ_L3 || down_codec == Codec::ROQ_L4_VQ ||
                         shared_codec == Codec::ROQ_L2 || shared_codec == Codec::ROQ_L3 ||
                         shared_codec == Codec::ROQ_L4_VQ);
    if (down_codec == Codec::ROQ_L4_NF4 && !use_vq && !has_v3_codec && ((inter_size >> 7) & 1) == 0) {
        hipLaunchKernelGGL(roq_moe_down_reduce_nf4_kernel, g2, dim3(256), inter_smem, stream,
                           scratch_inter, topk_ids, topk_weights, down_payload, dn_seed,
                           out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                           shared_down_w, shared_codec, sh_seed, shared_gate_logit);
    } else if (use_vq) {
        const size_t smem = inter_smem + 5120; // + 2KB cb4 + 2KB cb4p + 1KB cb2
        hipLaunchKernelGGL(roq_moe_down_reduce_tpl<true>, g2, dim3(256), smem, stream,
                           scratch_inter, topk_ids, topk_weights, down_payload, down_codec, dn_seed,
                           cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                           out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                           shared_down_w, shared_codec, sh_seed, shared_gate_logit, qt_pack);
    } else {
        hipLaunchKernelGGL(roq_moe_down_reduce_tpl<false>, g2, dim3(256), inter_smem, stream,
                           scratch_inter, topk_ids, topk_weights, down_payload, down_codec, dn_seed,
                           cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                           out, num_tokens, hidden_size, inter_size, top_k, accumulate,
                           shared_down_w, shared_codec, sh_seed, shared_gate_logit, qt_pack);
    }
    if (down_lora != nullptr) {
        launch_lora_moe_down_add(scratch_inter, nullptr, topk_ids, topk_weights,
                                 *down_lora, out, num_tokens, top_k, slots, stream);
    }
}

} // namespace roq
