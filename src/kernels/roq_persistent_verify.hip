// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/persistent_decode.h"
#include "roq/hip_utils.h"
#include "roq/soa_repack.h"
#include <cfloat>
#include <cmath>
#include <cstring>

namespace roq {

namespace {

using pv_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
static constexpr int PV_MAX_K = 5;

__device__ __forceinline__ float pv_fdot2(pv_f16x2_t a, pv_f16x2_t b, float acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
           fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

__device__ __forceinline__ float pv_fp8_to_f32(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v; float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ uint8_t pv_f32_to_fp8(float v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t dst = 0;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(dst) : "v"(clamped), "v"(clamped));
    return static_cast<uint8_t>(dst & 0xFFu);
#else
    return float_to_fp8_e4m3(v);
#endif
}

__device__ __forceinline__ float pv_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float pv_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float pv_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float pv_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

// Monotonic lock-free cross-CU grid barrier on gfx1201 (~0.95 us, preserves GL2 + 64 MB Infinity Cache!)
__device__ __forceinline__ void pv_grid_barrier(uint32_t* bar, uint32_t& sense, uint32_t G) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t target = sense + G;
        uint32_t prev = __hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u < target) {
            while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    sense += G;
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ float4 pv_fwht128_wave32(float4 xv, int lane, uint32_t seed) {
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    if (seed != 0) {
        const uint32_t lb = lane << 2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lb + i);
    }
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

__device__ __forceinline__ void pv_fwht128_inv_v4(float v[4], int lane, uint32_t seed) {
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
    const uint32_t lb = lane << 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInv;
        if (seed != 0) v[i] *= rademacher_sign(seed, lb + i);
    }
}

__device__ __forceinline__ void pv_fwht256_v8(float v[8], int lane) {
    #pragma unroll
    for (int s = 0; s < 8; s += 4) {
        float a0 = v[s+0] + v[s+1], a1 = v[s+0] - v[s+1];
        float a2 = v[s+2] + v[s+3], a3 = v[s+2] - v[s+3];
        v[s+0] = a0 + a2; v[s+2] = a0 - a2;
        v[s+1] = a1 + a3; v[s+3] = a1 - a3;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = v[i], y = v[i + 4];
        v[i] = x + y; v[i + 4] = x - y;
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float kInv = 0.0625f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kInv;
}

// Batched Verify Shared Memory: holds ALL K<=5 tokens of H=2048 (5120 half2 = 20 KB!)
// Total LDS: ~22.3 KB (no VQ) / ~27.4 KB (VQ) -> 2 resident WGs/WGP = grid=64 on gfx1201!
struct PvSmemBase {
    pv_f16x2_t nf4_lut[256]; // 1,024 B
    uint16_t   fp8_h16[256]; //   512 B
    union {
        pv_f16x2_t xh2[5120]; // 20,480 B (K<=5 * 1024 half2 for H=2048!)
        float      f32[5120]; // 20,480 B
    } u;
    float      red[8];
    int32_t    eids[16];
    float      ew[16];
};

template <bool USE_VQ>
struct PvSmem {
    PvSmemBase base;
    uint32_t   cb4_lo[USE_VQ ? 256 : 1];
    uint32_t   cb4_hi[USE_VQ ? 256 : 1];
    uint32_t   cb4p_lo[USE_VQ ? 256 : 1];
    uint32_t   cb4p_hi[USE_VQ ? 256 : 1];
    pv_f16x2_t cb2[USE_VQ ? 256 : 1];
};

// Smaller Shared Memory for 1-Launch Chained MTP Drafter (10.7 KB / 15.8 KB -> grid=128!)
struct PmSmemBase {
    pv_f16x2_t nf4_lut[256];
    uint16_t   fp8_h16[256];
    union {
        pv_f16x2_t xh2[2304];
        float      f32[2304];
    } u;
    float      red[8];
    int32_t    eids[16];
    float      ew[16];
};

template <bool USE_VQ>
struct PmSmem {
    PmSmemBase base;
    uint32_t   cb4_lo[USE_VQ ? 256 : 1];
    uint32_t   cb4_hi[USE_VQ ? 256 : 1];
    uint32_t   cb4p_lo[USE_VQ ? 256 : 1];
    uint32_t   cb4p_hi[USE_VQ ? 256 : 1];
    pv_f16x2_t cb2[USE_VQ ? 256 : 1];
};

__device__ __forceinline__ uint4 pv_load_8f_as_u4(const float* __restrict__ p) {
    float4 a = *reinterpret_cast<const float4*>(p + 0);
    float4 b = *reinterpret_cast<const float4*>(p + 4);
    pv_f16x2_t h0{static_cast<_Float16>(a.x), static_cast<_Float16>(a.y)};
    pv_f16x2_t h1{static_cast<_Float16>(a.z), static_cast<_Float16>(a.w)};
    pv_f16x2_t h2{static_cast<_Float16>(b.x), static_cast<_Float16>(b.y)};
    pv_f16x2_t h3{static_cast<_Float16>(b.z), static_cast<_Float16>(b.w)};
    uint4 r;
    memcpy(&r.x, &h0, 4); memcpy(&r.y, &h1, 4);
    memcpy(&r.z, &h2, 4); memcpy(&r.w, &h3, 4);
    return r;
}

__device__ __forceinline__ float pv_dot32_nf4_u4_reg(
    uint4 qw, uint4 x0, uint4 x1, uint4 x2, uint4 x3, const pv_f16x2_t* __restrict__ s_nf4) {
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        pv_f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
        memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
        d = pv_fdot2(s_nf4[(w      ) & 0xFFu], a0, d);
        d = pv_fdot2(s_nf4[(w >>  8) & 0xFFu], a1, d);
        d = pv_fdot2(s_nf4[(w >> 16) & 0xFFu], a2, d);
        d = pv_fdot2(s_nf4[(w >> 24) & 0xFFu], a3, d);
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float pv_dot32_nf4_u4(
    uint4 qw, const pv_f16x2_t* __restrict__ xh2_16, const pv_f16x2_t* __restrict__ s_nf4) {
    return pv_dot32_nf4_u4_reg(qw,
        *reinterpret_cast<const uint4*>(xh2_16 + 0),
        *reinterpret_cast<const uint4*>(xh2_16 + 4),
        *reinterpret_cast<const uint4*>(xh2_16 + 8),
        *reinterpret_cast<const uint4*>(xh2_16 + 12), s_nf4);
}

__device__ __forceinline__ float pv_dot32_int4_u4_reg(
    uint4 qw, uint4 x0, uint4 x1, uint4 x2, uint4 x3) {
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t b = (w >> (i * 8)) & 0xFFu;
            int v0 = static_cast<int32_t>((b & 15u) << 28) >> 28;
            int v1 = static_cast<int32_t>(((b >> 4) & 15u) << 28) >> 28;
            pv_f16x2_t wf{static_cast<_Float16>(static_cast<float>(v0)),
                          static_cast<_Float16>(static_cast<float>(v1))};
            pv_f16x2_t af; memcpy(&af, &xs[i], 4);
            d = pv_fdot2(wf, af, d);
        }
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float pv_dot32_int4_u4(
    uint4 qw, const pv_f16x2_t* __restrict__ xh2_16) {
    return pv_dot32_int4_u4_reg(qw,
        *reinterpret_cast<const uint4*>(xh2_16 + 0),
        *reinterpret_cast<const uint4*>(xh2_16 + 4),
        *reinterpret_cast<const uint4*>(xh2_16 + 8),
        *reinterpret_cast<const uint4*>(xh2_16 + 12));
}

__device__ __forceinline__ float pv_dot16_fp8_u4_reg(
    uint4 qw, uint4 x0, uint4 x1, const uint16_t* __restrict__ s_fp8) {
    float d = 0.0f;
    auto step2 = [&](uint32_t w, uint32_t xv0, uint32_t xv1) {
        uint32_t w0 = static_cast<uint32_t>(s_fp8[(w      ) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8[(w >>  8) & 0xFFu]) << 16);
        uint32_t w1 = static_cast<uint32_t>(s_fp8[(w >> 16) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8[(w >> 24) & 0xFFu]) << 16);
        pv_f16x2_t wf0, wf1, xf0, xf1;
        memcpy(&wf0, &w0, 4); memcpy(&wf1, &w1, 4);
        memcpy(&xf0, &xv0, 4); memcpy(&xf1, &xv1, 4);
        d = pv_fdot2(wf0, xf0, d);
        d = pv_fdot2(wf1, xf1, d);
    };
    step2(qw.x, x0.x, x0.y); step2(qw.y, x0.z, x0.w);
    step2(qw.z, x1.x, x1.y); step2(qw.w, x1.z, x1.w);
    return d;
}

__device__ __forceinline__ float pv_dot16_fp8_u4(
    uint4 qw, const pv_f16x2_t* __restrict__ xh2_8, const uint16_t* __restrict__ s_fp8) {
    return pv_dot16_fp8_u4_reg(qw,
        *reinterpret_cast<const uint4*>(xh2_8 + 0),
        *reinterpret_cast<const uint4*>(xh2_8 + 4), s_fp8);
}

// Load K tokens of [K, K_in] into s_xh2[K * (K_in/2)] with optional inline FWHT-128!
__device__ __forceinline__ void pv_load_batch_x_to_sh2(
    const float* __restrict__ x, pv_f16x2_t* __restrict__ s_xh2,
    int M, int K_in, int tid, uint32_t fwht_seed) {
    const int k2 = K_in >> 1;
    if (fwht_seed == 0) {
        const int tot4 = (M * K_in) >> 2;
        for (int i = tid; i < tot4; i += 256) {
            float4 v = reinterpret_cast<const float4*>(x)[i];
            s_xh2[i * 2 + 0] = pv_f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[i * 2 + 1] = pv_f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    } else {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int blks_per_t = K_in >> 7;
        const int tot_blks = M * blks_per_t;
        for (int wb = wid; wb < tot_blks; wb += 8) {
            const int t = wb / blks_per_t;
            const int b = wb % blks_per_t;
            const int kb = (b << 7) + (lane << 2);
            float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K_in + kb);
            v = pv_fwht128_wave32(v, lane, fwht_seed);
            pv_f16x2_t* dst = s_xh2 + static_cast<size_t>(t) * k2 + (kb >> 1);
            dst[0] = pv_f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            dst[1] = pv_f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    }
}

// 1x-Weight-Load Wave32 SoA Dot Product across ALL M<=5 tokens simultaneously (100% VGPR, 0 scratch!)
__device__ __forceinline__ void pv_wave32_soa_dot_batch(
    const pv_f16x2_t* __restrict__ s_xh2, const void* __restrict__ pay,
    int row, int N, int K_in, int M, Codec codec, int lane,
    const pv_f16x2_t* __restrict__ s_nf4, const uint16_t* __restrict__ s_fp8,
    float out[PV_MAX_K]) {
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float ss = static_cast<const float*>(pay)[row];
    const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
    const int k2 = K_in >> 1;
    #pragma unroll
    for (int t = 0; t < PV_MAX_K; ++t) out[t] = 0.0f;

    if (codec == Codec::ROQ_L4_NF4) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * (K_in >> 1);
        const int u4_r = K_in >> 5;
        const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
        const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
        for (int g = lane; g < u4_r; g += 32) {
            const uint4 qw = qr[g];
            const float ms = pv_fp8_to_f32(msr[g]);
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) out[t] = fmaf(pv_dot32_nf4_u4(qw, s_xh2 + t * k2 + (g << 4), s_nf4), ms, out[t]);
            }
        }
    } else if (codec == Codec::ROQ_FP8M) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * K_in;
        const int u4_r = K_in >> 4;
        const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
        const uint8_t* msr = msb + static_cast<size_t>(row) * (K_in >> 5);
        for (int u = lane; u < u4_r; u += 32) {
            const uint4 qw = qr[u];
            const float ms = pv_fp8_to_f32(msr[u >> 1]);
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) out[t] = fmaf(pv_dot16_fp8_u4(qw, s_xh2 + t * k2 + (u << 3), s_fp8), ms, out[t]);
            }
        }
    } else if (codec == Codec::ROQ_L4_INT) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * (K_in >> 1);
        const int u4_r = K_in >> 5;
        const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
        const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
        for (int g = lane; g < u4_r; g += 32) {
            const uint4 qw = qr[g];
            const float ms = pv_fp8_to_f32(msr[g]);
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) out[t] = fmaf(pv_dot32_int4_u4(qw, s_xh2 + t * k2 + (g << 4)), ms, out[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < PV_MAX_K; ++t) {
        if (t < M) out[t] = pv_wave32_sum(out[t]) * ss;
    }
}

// VQ fdot2 helper across M tokens (100% VGPR unrolled + supports per-token custom offsets!)
__device__ __forceinline__ void pv_vq_row_dot_masked(
    const pv_f16x2_t* __restrict__ xh2_base, const size_t x_off[PV_MAX_K],
    const void* __restrict__ pay, int row, int N, int K_in, Codec codec,
    uint32_t tok_mask, int M,
    const uint32_t* s_cb4_lo, const uint32_t* s_cb4_hi,
    const uint32_t* s_cb4p_lo, const uint32_t* s_cb4p_hi,
    const pv_f16x2_t* s_cb2, int lane, float out[PV_MAX_K]) {
    const int num_blocks = K_in >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float ss = static_cast<const float*>(pay)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(pay) + rs_bytes;
    const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;
    #pragma unroll
    for (int t = 0; t < PV_MAX_K; ++t) out[t] = 0.0f;

    if (codec == Codec::ROQ_L2) {
        const BlockL2* rb = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL2* blk = rb + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            float ms = pv_fp8_to_f32(blk->micro_scales[g2]);
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4_lo[id0], h0 = s_cb4_hi[id0], l1 = s_cb4_lo[id1], h1 = s_cb4_hi[id1];
            pv_f16x2_t w0, w1, w2, w3;
            memcpy(&w0,&l0,4); memcpy(&w1,&h0,4); memcpy(&w2,&l1,4); memcpy(&w3,&h1,4);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M && ((tok_mask >> t) & 1u)) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xh2_base + x_off[t] + kh);
                    pv_f16x2_t a0, a1, a2, a3;
                    memcpy(&a0,&xv.x,4); memcpy(&a1,&xv.y,4); memcpy(&a2,&xv.z,4); memcpy(&a3,&xv.w,4);
                    float dot = pv_fdot2(w0, a0, 0.0f); dot = pv_fdot2(w1, a1, dot);
                    dot = pv_fdot2(w2, a2, dot);       dot = pv_fdot2(w3, a3, dot);
                    out[t] = fmaf(dot, ms, out[t]);
                }
            }
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* rb = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int sshift2 = (pair_in_blk & 3) << 3;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL3* blk = rb + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            uint32_t s8 = (blk->signs[g2] >> sshift2) & 0xFFu;
            float ms = pv_fp8_to_f32(blk->micro_scales[g2]);
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4p_lo[id0] ^ (((s8 & 1u) << 15) | (((s8 >> 1) & 1u) << 31));
            uint32_t h0 = s_cb4p_hi[id0] ^ ((((s8 >> 2) & 1u) << 15) | (((s8 >> 3) & 1u) << 31));
            uint32_t l1 = s_cb4p_lo[id1] ^ ((((s8 >> 4) & 1u) << 15) | (((s8 >> 5) & 1u) << 31));
            uint32_t h1 = s_cb4p_hi[id1] ^ ((((s8 >> 6) & 1u) << 15) | (((s8 >> 7) & 1u) << 31));
            pv_f16x2_t w0, w1, w2, w3;
            memcpy(&w0,&l0,4); memcpy(&w1,&h0,4); memcpy(&w2,&l1,4); memcpy(&w3,&h1,4);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M && ((tok_mask >> t) & 1u)) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xh2_base + x_off[t] + kh);
                    pv_f16x2_t a0, a1, a2, a3;
                    memcpy(&a0,&xv.x,4); memcpy(&a1,&xv.y,4); memcpy(&a2,&xv.z,4); memcpy(&a3,&xv.w,4);
                    float dot = pv_fdot2(w0, a0, 0.0f); dot = pv_fdot2(w1, a1, dot);
                    dot = pv_fdot2(w2, a2, dot);       dot = pv_fdot2(w3, a3, dot);
                    out[t] = fmaf(dot, ms, out[t]);
                }
            }
        }
    } else if (codec == Codec::ROQ_L4_VQ) {
        const BlockL4VQ* rb = reinterpret_cast<const BlockL4VQ*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4VQ* blk = rb + b + blk_sub2;
            uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (pair_in_blk << 2));
            float ms = pv_fp8_to_f32(blk->micro_scales[g2]);
            pv_f16x2_t w0 = s_cb2[(idx4      )&0xFFu];
            pv_f16x2_t w1 = s_cb2[(idx4 >>  8)&0xFFu];
            pv_f16x2_t w2 = s_cb2[(idx4 >> 16)&0xFFu];
            pv_f16x2_t w3 = s_cb2[(idx4 >> 24)&0xFFu];
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M && ((tok_mask >> t) & 1u)) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xh2_base + x_off[t] + kh);
                    pv_f16x2_t a0, a1, a2, a3;
                    memcpy(&a0,&xv.x,4); memcpy(&a1,&xv.y,4); memcpy(&a2,&xv.z,4); memcpy(&a3,&xv.w,4);
                    float dot = pv_fdot2(w0, a0, 0.0f); dot = pv_fdot2(w1, a1, dot);
                    dot = pv_fdot2(w2, a2, dot);       dot = pv_fdot2(w3, a3, dot);
                    out[t] = fmaf(dot, ms, out[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < PV_MAX_K; ++t) {
        if (t < M && ((tok_mask >> t) & 1u)) out[t] = pv_wave32_sum(out[t]) * ss;
    }
}

__device__ __forceinline__ void pv_partial_rope_256(float v[8], int lane, int pos, int rotary_dim, double theta) {
    const int half = rotary_dim >> 1;
    const int half_lanes = half >> 3;
    if (lane < (rotary_dim >> 3)) {
        const bool is_second = (lane >= half_lanes);
        const int base_idx = (lane & (half_lanes - 1)) * 8;
        const float neg_log2_theta_over_d = -log2f(static_cast<float>(theta)) * (2.0f / static_cast<float>(rotary_dim));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor(v[i], half_lanes, 32);
            int idx = base_idx + i;
            float freq = exp2f(neg_log2_theta_over_d * static_cast<float>(idx));
            float angle = static_cast<float>(pos) * freq;
            float s, c;
            __sincosf(angle, &s, &c);
            v[i] = is_second ? (v[i] * c + peer * s) : (v[i] * c - peer * s);
        }
    }
}

template <bool KV_FAST_FP8>
__device__ __forceinline__ void pv_decode_kv256(
    const uint8_t* src, int lane, KVCodec kvc,
    const uint32_t* s_cblo, const uint32_t* s_cbhi, float out[8]) {
    if constexpr (KV_FAST_FP8) {
        float sc = *reinterpret_cast<const float*>(src + 256);
        uint32_t q0 = *reinterpret_cast<const uint32_t*>(src + lane * 8);
        uint32_t q1 = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 4);
        out[0] = pv_fp8_to_f32(q0 & 0xFFu) * sc;        out[1] = pv_fp8_to_f32((q0 >> 8) & 0xFFu) * sc;
        out[2] = pv_fp8_to_f32((q0 >> 16) & 0xFFu) * sc; out[3] = pv_fp8_to_f32(q0 >> 24) * sc;
        out[4] = pv_fp8_to_f32(q1 & 0xFFu) * sc;        out[5] = pv_fp8_to_f32((q1 >> 8) & 0xFFu) * sc;
        out[6] = pv_fp8_to_f32((q1 >> 16) & 0xFFu) * sc; out[7] = pv_fp8_to_f32(q1 >> 24) * sc;
    } else if (kvc == KVCodec::FP8) {
        float sc = *reinterpret_cast<const float*>(src + 256);
        uint32_t q0 = *reinterpret_cast<const uint32_t*>(src + lane * 8);
        uint32_t q1 = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 4);
        out[0] = pv_fp8_to_f32(q0 & 0xFFu) * sc;        out[1] = pv_fp8_to_f32((q0 >> 8) & 0xFFu) * sc;
        out[2] = pv_fp8_to_f32((q0 >> 16) & 0xFFu) * sc; out[3] = pv_fp8_to_f32(q0 >> 24) * sc;
        out[4] = pv_fp8_to_f32(q1 & 0xFFu) * sc;        out[5] = pv_fp8_to_f32((q1 >> 8) & 0xFFu) * sc;
        out[6] = pv_fp8_to_f32((q1 >> 16) & 0xFFu) * sc; out[7] = pv_fp8_to_f32(q1 >> 24) * sc;
    } else if (kvc == KVCodec::BF16) {
        const uint16_t* in16 = reinterpret_cast<const uint16_t*>(src);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = pv_bf16_to_f32(in16[lane * 8 + i]);
    } else if (kvc == KVCodec::ROQ_KV3) {
        float rms = *reinterpret_cast<const float*>(src + 96);
        uint8_t sb = src[64 + lane];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint8_t id = src[lane * 2 + q];
            uint32_t s4 = (sb >> (q * 4)) & 0xFu;
            uint32_t lo = s_cblo[id] ^ (((s4 & 1u) << 15) | (((s4 >> 1) & 1u) << 31));
            uint32_t hi = s_cbhi[id] ^ ((((s4 >> 2) & 1u) << 15) | (((s4 >> 3) & 1u) << 31));
            __half2 h0, h1; memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            out[q*4+0] = f0.x*rms; out[q*4+1] = f0.y*rms; out[q*4+2] = f1.x*rms; out[q*4+3] = f1.y*rms;
        }
    } else if (kvc == KVCodec::ROQ_KV2) {
        float rms = *reinterpret_cast<const float*>(src + 64);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint8_t id = src[lane * 2 + q];
            uint32_t lo = s_cblo[id], hi = s_cbhi[id];
            __half2 h0, h1; memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            out[q*4+0] = f0.x*rms; out[q*4+1] = f0.y*rms; out[q*4+2] = f1.x*rms; out[q*4+3] = f1.y*rms;
        }
    } else if (kvc == KVCodec::ROQ_KV4) {
        float rms = *reinterpret_cast<const float*>(src + 128);
        const __half2* cb2 = reinterpret_cast<const __half2*>(s_cblo);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 c = __half22float2(cb2[src[lane * 4 + p]]);
            out[p*2+0] = c.x * rms; out[p*2+1] = c.y * rms;
        }
    }
}

// ============================================================================
// Batched Stage Helpers for M=K Persistent Verify (K in 2..5)
// ============================================================================
__device__ __forceinline__ void ver_stage_embed(
    const uint8_t* embed_ptr, Codec codec, uint32_t seed, int full_vocab,
    const int32_t* tok_ids, int M, float* out_hyper, int hidden_size, int hc_count, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_blocks = hidden_size >> 7; // 16
    const int total_tasks = M * num_blocks;
    for (int task = bid * 8 + wid; task < total_tasks; task += G * 8) {
        const int t = task / num_blocks;
        const int blk = task % num_blocks;
        const int tok_id = tok_ids[t];
        float v[4];
        const int col_base = (blk << 7) + (lane << 2);
        if (codec == Codec::BF16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(embed_ptr) + static_cast<size_t>(tok_id) * hidden_size;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = pv_bf16_to_f32(row[col_base + i]);
        } else if (codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_L4_NF4) {
            const size_t rs_bytes = row_scales_padded_bytes(full_vocab, codec);
            const float ss = reinterpret_cast<const float*>(embed_ptr)[tok_id];
            const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(embed_ptr + rs_bytes) +
                                     static_cast<size_t>(tok_id) * num_blocks + blk;
            uint32_t qw = blks->q[lane >> 1];
            uint32_t nib4 = (lane & 1) ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = pv_fp8_to_f32(blks->micro_scales[lane >> 3]) * ss;
            if (codec == Codec::ROQ_L4_INT) {
                v[0] = static_cast<float>(static_cast<int32_t>(nib4 << 28) >> 28) * ms;
                v[1] = static_cast<float>(static_cast<int32_t>(nib4 << 24) >> 28) * ms;
                v[2] = static_cast<float>(static_cast<int32_t>(nib4 << 20) >> 28) * ms;
                v[3] = static_cast<float>(static_cast<int32_t>(nib4 << 16) >> 28) * ms;
            } else {
                v[0] = kRoqNF4Levels[(nib4      ) & 15u] * ms;
                v[1] = kRoqNF4Levels[(nib4 >>  4) & 15u] * ms;
                v[2] = kRoqNF4Levels[(nib4 >>  8) & 15u] * ms;
                v[3] = kRoqNF4Levels[(nib4 >> 12) & 15u] * ms;
            }
            if (seed != 0) pv_fwht128_inv_v4(v, lane, seed);
        } else if (codec == Codec::ROQ_FP8M) {
            const size_t rs_bytes = row_scales_padded_bytes(full_vocab, codec);
            const float ss = reinterpret_cast<const float*>(embed_ptr)[tok_id];
            const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(embed_ptr + rs_bytes) +
                                    static_cast<size_t>(tok_id) * num_blocks + blk;
            const uint8_t* qp = blks->q + (lane << 2);
            float ms = pv_fp8_to_f32(blks->micro_scales[lane >> 3]) * ss;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = pv_fp8_to_f32(qp[i]) * ms;
            if (seed != 0) pv_fwht128_inv_v4(v, lane, seed);
        }
        float4 fv = make_float4(v[0], v[1], v[2], v[3]);
        float* dst_t = out_hyper + static_cast<size_t>(t) * hc_count * hidden_size;
        for (int c = 0; c < hc_count; ++c) {
            *reinterpret_cast<float4*>(dst_t + static_cast<size_t>(c) * hidden_size + col_base) = fv;
        }
    }
}

__device__ __forceinline__ void ver_stage_hc_inject_norm_fwht(
    float* d_hyper, const float* d_block_out, const float* d_inj_w,
    const float* hc_norm_w, float* d_hyper_norm, float* d_rot,
    int M, int hc_count, int hidden_size, float eps, uint32_t fwht_seed,
    PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = M * hc_count;
    for (int task = bid; task < total; task += G) {
        const int t = task / hc_count;
        const int c = task % hc_count;
        const size_t t_hc = static_cast<size_t>(t) * hc_count * hidden_size;
        float* h_row = d_hyper + t_hc + static_cast<size_t>(c) * hidden_size;
        const float* w_row = hc_norm_w + static_cast<size_t>(c) * hidden_size;
        float* n_row = d_hyper_norm + t_hc + static_cast<size_t>(c) * hidden_size;
        float* r_row = d_rot + t_hc + static_cast<size_t>(c) * hidden_size;

        const float iw = (d_block_out && d_inj_w) ? d_inj_w[t * hc_count + c] : 0.0f;
        const float* b_row = d_block_out ? (d_block_out + static_cast<size_t>(t) * hidden_size) : nullptr;
        float sum_sq = 0.0f;
        for (int i = tid; i < (hidden_size >> 2); i += 256) {
            float4 hv = reinterpret_cast<const float4*>(h_row)[i];
            if (b_row && d_inj_w) {
                float4 bv = reinterpret_cast<const float4*>(b_row)[i];
                hv = make_float4(fmaf(bv.x, iw, hv.x), fmaf(bv.y, iw, hv.y),
                                 fmaf(bv.z, iw, hv.z), fmaf(bv.w, iw, hv.w));
                reinterpret_cast<float4*>(h_row)[i] = hv;
            }
            sm.u.f32[i * 4 + 0] = hv.x; sm.u.f32[i * 4 + 1] = hv.y;
            sm.u.f32[i * 4 + 2] = hv.z; sm.u.f32[i * 4 + 3] = hv.w;
            sum_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_sq))));
        }
        sum_sq = pv_wave32_sum(sum_sq);
        if (lane == 0) sm.red[wid] = sum_sq;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float tot = sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                        sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7];
            sm.red[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();
        const float inv_rms = sm.red[0];

        const int num_blocks = hidden_size >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int col_base = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(sm.u.f32 + col_base);
            float4 wv = *reinterpret_cast<const float4*>(w_row + col_base);
            float4 nv = make_float4(xv.x * inv_rms * (1.0f + wv.x),
                                    xv.y * inv_rms * (1.0f + wv.y),
                                    xv.z * inv_rms * (1.0f + wv.z),
                                    xv.w * inv_rms * (1.0f + wv.w));
            *reinterpret_cast<float4*>(n_row + col_base) = nv;
            if (fwht_seed != 0) nv = pv_fwht128_wave32(nv, lane, fwht_seed);
            *reinterpret_cast<float4*>(r_row + col_base) = nv;
        }
        if (task + G < total) __syncthreads();
    }
}

// 1x-Weight-Load & 1x-Activation-Load HC Down + Inject across ALL M tokens (100% VGPR unrolled!)
__device__ __forceinline__ void ver_stage_hc_down_inject(
    const PersistentHCDesc& hc, const float* x_rot, const float* x_norm,
    float* down_out, float* inj_w_out, int M, int K_in, int hc_count,
    PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int N_down = hc.down_rows;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const size_t rs_bytes = row_scales_padded_bytes(N_down, hc.down_codec);
    const float* rs_ptr = static_cast<const float*>(hc.down_ptr);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(hc.down_ptr) + rs_bytes);

    if ((hc.down_codec == Codec::ROQ_L4_NF4 || hc.down_codec == Codec::ROQ_L4_INT) && K_in == 8192) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * (K_in >> 1);
        constexpr int u4_r = 256;
        // Load all 4 rows owned by this block ONCE into VGPRs -> stream each token's x_rot ONCE!
        for (int base = bid; base < N_down; base += 4 * G) {
            const int r0 = base, r1 = base + G, r2 = base + 2 * G, r3 = base + 3 * G;
            uint4 qw0 = q_base[static_cast<size_t>(r0) * u4_r + tid];
            float m0  = pv_fp8_to_f32(ms_base[static_cast<size_t>(r0) * u4_r + tid]);
            uint4 qw1{}, qw2{}, qw3{}; float m1 = 0, m2 = 0, m3 = 0;
            if (r1 < N_down) { qw1 = q_base[static_cast<size_t>(r1)*u4_r+tid]; m1 = pv_fp8_to_f32(ms_base[static_cast<size_t>(r1)*u4_r+tid]); }
            if (r2 < N_down) { qw2 = q_base[static_cast<size_t>(r2)*u4_r+tid]; m2 = pv_fp8_to_f32(ms_base[static_cast<size_t>(r2)*u4_r+tid]); }
            if (r3 < N_down) { qw3 = q_base[static_cast<size_t>(r3)*u4_r+tid]; m3 = pv_fp8_to_f32(ms_base[static_cast<size_t>(r3)*u4_r+tid]); }

            for (int t = 0; t < M; ++t) {
                const float* xp = x_rot + static_cast<size_t>(t) * 8192 + (tid << 5);
                const uint4 x0 = pv_load_8f_as_u4(xp + 0),  x1 = pv_load_8f_as_u4(xp + 8);
                const uint4 x2 = pv_load_8f_as_u4(xp + 16), x3 = pv_load_8f_as_u4(xp + 24);
                float a0, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (hc.down_codec == Codec::ROQ_L4_NF4) {
                    a0 = pv_dot32_nf4_u4_reg(qw0, x0, x1, x2, x3, sm.nf4_lut) * m0;
                    if (r1 < N_down) a1 = pv_dot32_nf4_u4_reg(qw1, x0, x1, x2, x3, sm.nf4_lut) * m1;
                    if (r2 < N_down) a2 = pv_dot32_nf4_u4_reg(qw2, x0, x1, x2, x3, sm.nf4_lut) * m2;
                    if (r3 < N_down) a3 = pv_dot32_nf4_u4_reg(qw3, x0, x1, x2, x3, sm.nf4_lut) * m3;
                } else {
                    a0 = pv_dot32_int4_u4_reg(qw0, x0, x1, x2, x3) * m0;
                    if (r1 < N_down) a1 = pv_dot32_int4_u4_reg(qw1, x0, x1, x2, x3) * m1;
                    if (r2 < N_down) a2 = pv_dot32_int4_u4_reg(qw2, x0, x1, x2, x3) * m2;
                    if (r3 < N_down) a3 = pv_dot32_int4_u4_reg(qw3, x0, x1, x2, x3) * m3;
                }
                a0 = pv_wave32_sum(a0); a1 = pv_wave32_sum(a1);
                a2 = pv_wave32_sum(a2); a3 = pv_wave32_sum(a3);
                if (lane == 0) {
                    sm.u.f32[(t * 4 + 0) * 8 + wid] = a0;
                    sm.u.f32[(t * 4 + 1) * 8 + wid] = a1;
                    sm.u.f32[(t * 4 + 2) * 8 + wid] = a2;
                    sm.u.f32[(t * 4 + 3) * 8 + wid] = a3;
                }
            }
            __syncthreads();
            if (tid < M * 4) {
                const int t = tid >> 2;
                const int sub = tid & 3;
                const int rr = base + sub * G;
                if (rr < N_down) {
                    const float* sp = sm.u.f32 + tid * 8;
                    float s = sp[0]+sp[1]+sp[2]+sp[3]+sp[4]+sp[5]+sp[6]+sp[7];
                    down_out[t * N_down + rr] = pv_silu(s * rs_ptr[rr] * inv_hc);
                }
            }
            if (base + 4 * G < N_down) __syncthreads();
        }
    } else if (hc.down_codec == Codec::ROQ_FP8M) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * K_in;
        const int u4_r = K_in >> 4;
        for (int row = bid; row < N_down; row += G) {
            float acc[PV_MAX_K];
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) acc[t] = 0.0f;
            const uint4* qr = q_base + static_cast<size_t>(row) * u4_r;
            const uint8_t* msr = ms_base + static_cast<size_t>(row) * (K_in >> 5);
            for (int u = tid; u < u4_r; u += 256) {
                const uint4 qw = qr[u];
                const float ms = pv_fp8_to_f32(msr[u >> 1]);
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) {
                        const float* xp = x_rot + static_cast<size_t>(t) * K_in + (u << 4);
                        uint4 x0 = pv_load_8f_as_u4(xp + 0), x1 = pv_load_8f_as_u4(xp + 8);
                        acc[t] = fmaf(pv_dot16_fp8_u4_reg(qw, x0, x1, sm.fp8_h16), ms, acc[t]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) {
                    float s = pv_wave32_sum(acc[t]);
                    if (lane == 0) sm.u.f32[t * 8 + wid] = s;
                }
            }
            __syncthreads();
            if (tid < M) {
                float v = (sm.u.f32[tid*8+0] + sm.u.f32[tid*8+1] + sm.u.f32[tid*8+2] + sm.u.f32[tid*8+3] +
                           sm.u.f32[tid*8+4] + sm.u.f32[tid*8+5] + sm.u.f32[tid*8+6] + sm.u.f32[tid*8+7]) * rs_ptr[row] * inv_hc;
                down_out[tid * N_down + row] = pv_silu(v);
            }
            __syncthreads();
        }
    }

    // 4 BF16 inject rows (1x weight load across M tokens, 100% VGPR unrolled!)
    if (hc.inject_bf16 && inj_w_out) {
        const int c = bid - (G - hc_count);
        if (c >= 0 && c < hc_count) {
            const uint16_t* w_row = hc.inject_bf16 + static_cast<size_t>(c) * K_in;
            float acc[PV_MAX_K];
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) acc[t] = 0.0f;
            for (int k = tid << 2; k < K_in; k += 1024) {
                uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
                float w0 = pv_bf16_to_f32(static_cast<uint16_t>(w4));
                float w1 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 16));
                float w2 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 32));
                float w3 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 48));
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) {
                        float4 xv = *reinterpret_cast<const float4*>(x_norm + static_cast<size_t>(t) * K_in + k);
                        acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) {
                    float s = pv_wave32_sum(acc[t]);
                    if (lane == 0) sm.u.f32[t * 8 + wid] = s;
                }
            }
            __syncthreads();
            if (tid < M) {
                float l = (sm.u.f32[tid*8+0] + sm.u.f32[tid*8+1] + sm.u.f32[tid*8+2] + sm.u.f32[tid*8+3] +
                           sm.u.f32[tid*8+4] + sm.u.f32[tid*8+5] + sm.u.f32[tid*8+6] + sm.u.f32[tid*8+7]) * inv_hc;
                inj_w_out[tid * hc_count + c] = 2.0f / (1.0f + __expf(-l));
            }
        }
    }
}

// 1x-Weight-Load HC Up + Mix across ALL M tokens!
__device__ __forceinline__ void ver_stage_hc_up_mix(
    const PersistentHCDesc& hc, const float* down_in, const float* hyper_normed,
    float* mixed_out, int M, int hc_count, int hidden_size,
    PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int K_down = hc.down_rows; // 256
    const int kd2 = K_down >> 1;     // 128

    pv_load_batch_x_to_sh2(down_in, sm.u.xh2, M, K_down, tid, hc.up_seed);
    __syncthreads();

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, hc.up_codec);
    const float* rs = static_cast<const float*>(hc.up_ptr);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(hc.up_ptr) + rs_bytes);

    if (hc.up_codec == Codec::ROQ_L4_NF4 || hc.up_codec == Codec::ROQ_L4_INT) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * (K_down >> 1);
        const int c = lane >> 3;
        const int g = lane & 7;
        for (int d = bid * 8 + wid; d < hidden_size; d += G * 8) {
            const int row = hc.up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            const uint4 qw = q_base[static_cast<size_t>(row) * 8 + g];
            const float ms = pv_fp8_to_f32(ms_base[static_cast<size_t>(row) * 8 + g]);
            const float rsv = rs[row];
            for (int t = 0; t < M; ++t) {
                float dot = (hc.up_codec == Codec::ROQ_L4_NF4)
                                ? pv_dot32_nf4_u4(qw, sm.u.xh2 + t * kd2 + (g << 4), sm.nf4_lut)
                                : pv_dot32_int4_u4(qw, sm.u.xh2 + t * kd2 + (g << 4));
                float acc = dot * ms;
                acc += __shfl_down(acc, 4, 32);
                acc += __shfl_down(acc, 2, 32);
                acc += __shfl_down(acc, 1, 32);
                float bv = 0.0f;
                if (g == 0) {
                    float w = 1.0f / (1.0f + __expf(-(acc * rsv)));
                    bv = w * hyper_normed[(static_cast<size_t>(t) * hc_count + c) * hidden_size + d];
                }
                float b1 = __shfl(bv, 8, 32), b2 = __shfl(bv, 16, 32), b3 = __shfl(bv, 24, 32);
                if (lane == 0) mixed_out[static_cast<size_t>(t) * hidden_size + d] = (bv + b1 + b2 + b3) * 0.25f;
            }
        }
    } else {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * K_down;
        const int sub = lane >> 4;
        const int u   = lane & 15;
        for (int d = bid * 8 + wid; d < hidden_size; d += G * 8) {
            float sum[PV_MAX_K];
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) sum[t] = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = p * 2 + sub;
                const int row = hc.up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
                const uint4 qw = q_base[static_cast<size_t>(row) * 16 + u];
                const float ms = pv_fp8_to_f32(ms_base[static_cast<size_t>(row) * 8 + (u >> 1)]);
                const float rsv = rs[row];
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) {
                    float acc = pv_dot16_fp8_u4(qw, sm.u.xh2 + t * kd2 + (u << 3), sm.fp8_h16) * ms;
                    acc += __shfl_down(acc, 8, 32);
                    acc += __shfl_down(acc, 4, 32);
                    acc += __shfl_down(acc, 2, 32);
                    acc += __shfl_down(acc, 1, 32);
                    float bv = 0.0f;
                    if (u == 0) {
                        float w = 1.0f / (1.0f + __expf(-(acc * rsv)));
                        bv = w * hyper_normed[(static_cast<size_t>(t) * hc_count + c) * hidden_size + d];
                    }
                    float b_other = __shfl(bv, 16, 32);
                    if (lane == 0) sum[t] += bv + b_other;
                }
            }
            }
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) mixed_out[static_cast<size_t>(t) * hidden_size + d] = sum[t] * 0.25f;
                }
            }
        }
    }
}

// 1x-Weight-Load Generic SoA GEMV across ALL M tokens!
__device__ __forceinline__ void ver_stage_soa_gemv(
    const float* x, const void* w_ptr, Codec codec, uint32_t fwht_seed,
    float* y, int M, int N, int K_in, PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    pv_load_batch_x_to_sh2(x, sm.u.xh2, M, K_in, tid, fwht_seed);
    __syncthreads();

    for (int row = bid * 8 + wid; row < N; row += G * 8) {
        float vals[PV_MAX_K];
        pv_wave32_soa_dot_batch(sm.u.xh2, w_ptr, row, N, K_in, M, codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) y[static_cast<size_t>(t) * N + row] = vals[t];
            }
        }
    }
}

// 1x-Weight-Load GDN QKV + Zero-Copy Rollback Conv1D + Snapshots + Z + A + B across ALL M tokens!
__device__ __forceinline__ void ver_stage_gdn_qkvzab(
    const PersistentLayerDesc& lw, const float* d_mixed,
    float* out_qkv_conv, float* out_z, float* out_a, float* out_b,
    int M, int K_in, int restore_slot, PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    pv_load_batch_x_to_sh2(d_mixed, sm.u.xh2, M, K_in, tid, lw.gdn_qkv_seed);
    __syncthreads();

    const int N_qkv = lw.gdn_qkv_rows;
    const int N_z   = lw.gdn_z_rows;
    const int N_a   = lw.gdn_a_rows;
    const int N_b   = lw.gdn_b_rows;
    const int tot   = N_qkv + N_z + N_a + N_b;
    const size_t conv_stride = static_cast<size_t>(N_qkv) * 3;

    for (int gr = bid * 8 + wid; gr < tot; gr += G * 8) {
        if (gr < N_qkv) {
            float vals[PV_MAX_K];
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.gdn_qkv_ptr, gr, N_qkv, K_in, M, lw.gdn_qkv_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                const float* cs_in = (restore_slot >= 0 && lw.d_gdn_conv_snaps)
                                         ? (lw.d_gdn_conv_snaps + static_cast<size_t>(restore_slot) * conv_stride + static_cast<size_t>(gr) * 3)
                                         : (lw.d_gdn_conv_state + static_cast<size_t>(gr) * 3);
                const float* cw = lw.d_gdn_conv + static_cast<size_t>(gr) * 4;
                float s0 = cs_in[0], s1 = cs_in[1], s2 = cs_in[2];
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) {
                        float v = vals[t];
                        float y = fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2], v * cw[3])));
                        out_qkv_conv[static_cast<size_t>(t) * N_qkv + gr] = pv_silu(y);
                        s0 = s1; s1 = s2; s2 = v;
                        if (lw.d_gdn_conv_snaps && t + 1 < M) {
                            float* sn = lw.d_gdn_conv_snaps + static_cast<size_t>(t) * conv_stride + static_cast<size_t>(gr) * 3;
                            sn[0] = s0; sn[1] = s1; sn[2] = s2;
                        }
                    }
                }
                float* cs_out = lw.d_gdn_conv_state + static_cast<size_t>(gr) * 3;
                cs_out[0] = s0; cs_out[1] = s1; cs_out[2] = s2;
            }
        } else if (gr < N_qkv + N_z) {
            int r = gr - N_qkv;
            float vals[PV_MAX_K];
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.gdn_z_ptr, r, N_z, K_in, M, lw.gdn_z_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) out_z[static_cast<size_t>(t) * N_z + r] = vals[t];
                }
            }
        } else {
            const bool is_a = (gr < N_qkv + N_z + N_a);
            const int r = is_a ? (gr - N_qkv - N_z) : (gr - N_qkv - N_z - N_a);
            const int N_ab = is_a ? N_a : N_b;
            const uint16_t* w = (is_a ? lw.gdn_a_bf16 : lw.gdn_b_bf16) + static_cast<size_t>(r) * K_in;
            float* dst = is_a ? out_a : out_b;
            float acc[PV_MAX_K];
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) acc[t] = 0.0f;
            for (int k = lane << 2; k < K_in; k += 128) {
                uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
                float w0 = pv_bf16_to_f32(static_cast<uint16_t>(w4));
                float w1 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 16));
                float w2 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 32));
                float w3 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 48));
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) {
                        float4 xv = *reinterpret_cast<const float4*>(d_mixed + static_cast<size_t>(t) * K_in + k);
                        acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) {
                    float v = pv_wave32_sum(acc[t]);
                    if (lane == 0) dst[static_cast<size_t>(t) * N_ab + r] = v;
                }
            }
        }
    }
}

// Register-Resident GDN Recurrence across ALL M tokens + Zero-Copy Rollback + Snapshot Save + Epilogue!
__device__ __forceinline__ void ver_stage_gdn_recurrence(
    const PersistentLayerDesc& lw, const float* qkv, const float* a_proj, const float* b_proj,
    const float* z_gate, float* out_v, int M, int local_kh, int local_vh, float eps, int restore_slot,
    PvSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blks_per_head = (local_vh == 16) ? 4 : 2;
    const int active_blks = local_vh * blks_per_head; // 64
    const int key_dim = local_kh * 128;
    const int qkv_stride = 2 * key_dim + local_vh * 128;
    const size_t ssm_total = static_cast<size_t>(local_vh) * 128 * 128;

    for (int task = bid; task < active_blks; task += G) {
        const int vh = task / blks_per_head;
        const int sub = task % blks_per_head;
        const int kh = vh / (local_vh / local_kh);
        const float neg_A = -__expf(lw.d_gdn_A_log[vh]);
        const float dt_b  = lw.d_gdn_dt_bias[vh];

        const float* S_in_base = (restore_slot >= 0 && lw.d_gdn_ssm_snaps)
                                     ? (lw.d_gdn_ssm_snaps + static_cast<size_t>(restore_slot) * ssm_total + static_cast<size_t>(vh) * 128 * 128)
                                     : (lw.d_gdn_ssm_state + static_cast<size_t>(vh) * 128 * 128);
        float* S_out_base = lw.d_gdn_ssm_state + static_cast<size_t>(vh) * 128 * 128;

        float* s_q   = sm.u.f32;
        float* s_k   = sm.u.f32 + 128;
        float* s_mat = sm.u.f32 + 256;

        if (blks_per_head == 4) {
            const int j = sub * 32 + lane;
            const int i0 = wid * 16;
            float sr[16];
            #pragma unroll
            for (int ii = 0; ii < 16; ++ii) sr[ii] = S_in_base[(i0 + ii) * 128 + j];

            for (int t = 0; t < M; ++t) {
                const float* qkv_t = qkv + static_cast<size_t>(t) * qkv_stride;
                if (tid < 128) {
                    float qj = qkv_t[kh * 128 + tid];
                    float kj = qkv_t[key_dim + kh * 128 + tid];
                    float qsq = pv_wave32_sum(qj * qj);
                    float ksq = pv_wave32_sum(kj * kj);
                    if (lane == 0) { sm.red[wid] = qsq; sm.red[wid + 4] = ksq; }
                    s_q[tid] = qj; s_k[tid] = kj;
                }
                __syncthreads();
                const float q_inv = rsqrtf(sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] + 1e-6f) * 0.08838834764831845f;
                const float k_inv = rsqrtf(sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7] + 1e-6f);
                if (tid < 128) { s_q[tid] *= q_inv; s_k[tid] *= k_inv; }
                __syncthreads();

                const float decay = __expf(neg_A * pv_softplus(a_proj[t * local_vh + vh] + dt_b));
                const float beta  = 1.0f / (1.0f + __expf(-b_proj[t * local_vh + vh]));

                float kv_part = 0.0f;
                #pragma unroll
                for (int ii = 0; ii < 16; ++ii) kv_part = fmaf(sr[ii], s_k[i0 + ii], kv_part);
                s_mat[wid * 32 + lane] = kv_part;
                __syncthreads();
                float kv_mem = (s_mat[0*32+lane] + s_mat[1*32+lane] + s_mat[2*32+lane] + s_mat[3*32+lane] +
                                s_mat[4*32+lane] + s_mat[5*32+lane] + s_mat[6*32+lane] + s_mat[7*32+lane]) * decay;
                const float vj = qkv_t[2 * key_dim + vh * 128 + j];
                const float delta = (vj - kv_mem) * beta;

                float o_part = 0.0f;
                #pragma unroll
                for (int ii = 0; ii < 16; ++ii) {
                    sr[ii] = fmaf(s_k[i0 + ii], delta, sr[ii] * decay);
                    o_part = fmaf(sr[ii], s_q[i0 + ii], o_part);
                }
                if (lw.d_gdn_ssm_snaps && t + 1 < M) {
                    float* sn = lw.d_gdn_ssm_snaps + static_cast<size_t>(t) * ssm_total + static_cast<size_t>(vh) * 128 * 128;
                    #pragma unroll
                    for (int ii = 0; ii < 16; ++ii) sn[(i0 + ii) * 128 + j] = sr[ii];
                }
                s_mat[wid * 32 + lane] = o_part;
                __syncthreads();
                if (wid == 0) {
                    out_v[static_cast<size_t>(t) * local_vh * 128 + vh * 128 + j] =
                        s_mat[0*32+lane] + s_mat[1*32+lane] + s_mat[2*32+lane] + s_mat[3*32+lane] +
                        s_mat[4*32+lane] + s_mat[5*32+lane] + s_mat[6*32+lane] + s_mat[7*32+lane];
                }
                __syncthreads();
            }
            #pragma unroll
            for (int ii = 0; ii < 16; ++ii) S_out_base[(i0 + ii) * 128 + j] = sr[ii];
        } else {
            const int j_grp = wid >> 2;
            const int w_sub = wid & 3;
            const int j = sub * 64 + j_grp * 32 + lane;
            const int i0 = w_sub * 32;
            float sr[32];
            #pragma unroll 8
            for (int ii = 0; ii < 32; ++ii) sr[ii] = S_in_base[(i0 + ii) * 128 + j];

            for (int t = 0; t < M; ++t) {
                const float* qkv_t = qkv + static_cast<size_t>(t) * qkv_stride;
                if (tid < 128) {
                    float qj = qkv_t[kh * 128 + tid];
                    float kj = qkv_t[key_dim + kh * 128 + tid];
                    float qsq = pv_wave32_sum(qj * qj);
                    float ksq = pv_wave32_sum(kj * kj);
                    if (lane == 0) { sm.red[wid] = qsq; sm.red[wid + 4] = ksq; }
                    s_q[tid] = qj; s_k[tid] = kj;
                }
                __syncthreads();
                const float q_inv = rsqrtf(sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] + 1e-6f) * 0.08838834764831845f;
                const float k_inv = rsqrtf(sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7] + 1e-6f);
                if (tid < 128) { s_q[tid] *= q_inv; s_k[tid] *= k_inv; }
                __syncthreads();

                const float decay = __expf(neg_A * pv_softplus(a_proj[t * local_vh + vh] + dt_b));
                const float beta  = 1.0f / (1.0f + __expf(-b_proj[t * local_vh + vh]));

                float kv_part = 0.0f;
                #pragma unroll 8
                for (int ii = 0; ii < 32; ++ii) kv_part = fmaf(sr[ii], s_k[i0 + ii], kv_part);
                s_mat[(j_grp * 4 + w_sub) * 32 + lane] = kv_part;
                __syncthreads();
                float kv_mem = (s_mat[(j_grp*4+0)*32+lane] + s_mat[(j_grp*4+1)*32+lane] +
                                s_mat[(j_grp*4+2)*32+lane] + s_mat[(j_grp*4+3)*32+lane]) * decay;
                const float vj = qkv_t[2 * key_dim + vh * 128 + j];
                const float delta = (vj - kv_mem) * beta;

                float o_part = 0.0f;
                #pragma unroll 8
                for (int ii = 0; ii < 32; ++ii) {
                    sr[ii] = fmaf(s_k[i0 + ii], delta, sr[ii] * decay);
                    o_part = fmaf(sr[ii], s_q[i0 + ii], o_part);
                }
                if (lw.d_gdn_ssm_snaps && t + 1 < M) {
                    float* sn = lw.d_gdn_ssm_snaps + static_cast<size_t>(t) * ssm_total + static_cast<size_t>(vh) * 128 * 128;
                    #pragma unroll 8
                    for (int ii = 0; ii < 32; ++ii) sn[(i0 + ii) * 128 + j] = sr[ii];
                }
                s_mat[(j_grp * 4 + w_sub) * 32 + lane] = o_part;
                __syncthreads();
                if (w_sub == 0) {
                    out_v[static_cast<size_t>(t) * local_vh * 128 + vh * 128 + j] =
                        s_mat[(j_grp*4+0)*32+lane] + s_mat[(j_grp*4+1)*32+lane] +
                        s_mat[(j_grp*4+2)*32+lane] + s_mat[(j_grp*4+3)*32+lane];
                }
                __syncthreads();
            }
            #pragma unroll 8
            for (int ii = 0; ii < 32; ++ii) S_out_base[(i0 + ii) * 128 + j] = sr[ii];
        }
    }
    pv_grid_barrier(bar, sense, G);

    // Epilogue across ALL M * local_vh heads!
    const int tot_h = M * local_vh;
    for (int task = bid * 8 + wid; task < tot_h; task += G * 8) {
        const int base = task * 128 + (lane << 2);
        float4 ov = *reinterpret_cast<const float4*>(out_v + base);
        float4 zv = *reinterpret_cast<const float4*>(z_gate + base);
        float4 nw = *reinterpret_cast<const float4*>(lw.d_gdn_norm + (lane << 2));
        float sq = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float4 y = make_float4(
            ov.x * inv_rms * nw.x / (1.0f + __expf(-zv.x)),
            ov.y * inv_rms * nw.y / (1.0f + __expf(-zv.y)),
            ov.z * inv_rms * nw.z / (1.0f + __expf(-zv.z)),
            ov.w * inv_rms * nw.w / (1.0f + __expf(-zv.w)));
        if (lw.gdn_out_seed != 0 && lw.gdn_out_codec != Codec::BF16) {
            y = pv_fwht128_wave32(y, lane, lw.gdn_out_seed);
        }
        *reinterpret_cast<float4*>(out_v + base) = y;
    }
}

// Batched QSA QKV (1x weight load!) + Overlapped Indexer (Block 0)
__device__ __forceinline__ void ver_stage_qsa_qkv_and_indexer(
    const PersistentLayerDesc& lw, const float* d_mixed, const float* d_idx_qk,
    float* out_q, float* out_gate, float* out_k, float* out_v,
    int32_t* out_sel, int32_t* out_nsel,
    int cur_pos, int M, int K_in, int local_qh, int head_dim, int idx_compress, int idx_topk,
    int rotary_dim, double rope_theta, float eps, PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool run_indexer = (d_idx_qk != nullptr && lw.idx_qk_ptr != nullptr && lw.idx_tail_k != nullptr);

    if (bid == 0 && run_indexer) {
        for (int t = 0; t < M; ++t) {
            const int pos_t = cur_pos + t;
            const float* iqk_t = d_idx_qk + static_cast<size_t>(t) * 640;
            const int slot = pos_t % idx_compress;
            if (tid < 128) lw.idx_tail_k[slot * 128 + tid] = iqk_t[512 + tid];
            __syncthreads();
            if (slot == idx_compress - 1) {
                const int blk_id = pos_t / idx_compress;
                const int blk_start = blk_id * idx_compress;
                float kv = 0.0f;
                if (tid < 128) {
                    float avg = 0.0f;
                    for (int s = 0; s < idx_compress; ++s) avg += lw.idx_tail_k[s * 128 + tid];
                    avg *= (1.0f / static_cast<float>(idx_compress));
                    float sq = pv_wave32_sum(avg * avg);
                    if (lane == 0) sm.red[wid] = sq;
                    sm.u.f32[tid] = avg;
                }
                __syncthreads();
                if (tid < 128) {
                    float inv = rsqrtf((sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3]) * (1.0f / 128.0f) + eps);
                    sm.u.f32[tid] = sm.u.f32[tid] * inv * (1.0f + lw.d_idx_k_ln[tid]);
                }
                __syncthreads();
                if (tid < 128) {
                    kv = sm.u.f32[tid];
                    if (tid < rotary_dim) {
                        int half = rotary_dim >> 1;
                        int pd = (tid < half) ? (tid + half) : (tid - half);
                        int idx = (tid < half) ? tid : (tid - half);
                        float freq = exp2f(-log2f(static_cast<float>(rope_theta)) * (2.0f / static_cast<float>(rotary_dim)) * static_cast<float>(idx));
                        float s, c; __sincosf(static_cast<float>(blk_start) * freq, &s, &c);
                        kv = (tid < half) ? (kv * c - sm.u.f32[pd] * s) : (kv * c + sm.u.f32[pd] * s);
                    }
                    float am = fabsf(kv);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down(am, off, 32));
                    if (lane == 0) sm.red[wid] = am;
                }
                __syncthreads();
                if (tid < 128) {
                    float bmax = fmaxf(fmaxf(sm.red[0], sm.red[1]), fmaxf(sm.red[2], sm.red[3]));
                    float sc = fmaxf(bmax / 448.0f, 1e-8f);
                    lw.idx_blk_fp8[static_cast<size_t>(blk_id) * 128 + tid] = pv_f32_to_fp8(kv / sc);
                    if (tid == 0) lw.idx_blk_scale[blk_id] = __float2half(sc);
                }
                __syncthreads();
            }
            const int num_complete = (pos_t + 1) / idx_compress;
            int32_t* sel_t = out_sel + static_cast<size_t>(t) * idx_topk;
            if (num_complete <= idx_topk) {
                if (tid == 0) out_nsel[t] = num_complete;
                for (int b = tid; b < num_complete; b += 256) sel_t[b] = b;
            } else {
                float* s_q = sm.u.f32;
                for (int h = 0; h < 4; ++h) {
                    float v = 0.0f;
                    if (tid < 128) {
                        v = iqk_t[h * 128 + tid];
                        float sq = pv_wave32_sum(v * v);
                        if (lane == 0) sm.red[wid] = sq;
                    }
                    __syncthreads();
                    if (tid < 128) {
                        float inv = rsqrtf((sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3]) * (1.0f / 128.0f) + eps);
                        s_q[h * 128 + tid] = v * inv * (1.0f + lw.d_idx_q_ln[tid]);
                    }
                    __syncthreads();
                    float rv = 0.0f;
                    if (tid < rotary_dim) {
                        int half = rotary_dim >> 1;
                        int pd = (tid < half) ? (tid + half) : (tid - half);
                        int idx = (tid < half) ? tid : (tid - half);
                        float freq = exp2f(-log2f(static_cast<float>(rope_theta)) * (2.0f / static_cast<float>(rotary_dim)) * static_cast<float>(idx));
                        float s, c; __sincosf(static_cast<float>(pos_t) * freq, &s, &c);
                        rv = (tid < half) ? (s_q[h*128+tid]*c - s_q[h*128+pd]*s) : (s_q[h*128+tid]*c + s_q[h*128+pd]*s);
                    }
                    __syncthreads();
                    if (tid < rotary_dim) s_q[h * 128 + tid] = rv;
                    __syncthreads();
                }
                float best_s[2] = {-1e30f, -1e30f};
                int32_t best_b[2] = {-1, -1};
                for (int b = tid; b < num_complete; b += 256) {
                    const uint8_t* kp = lw.idx_blk_fp8 + static_cast<size_t>(b) * 128;
                    const float sc = __half2float(lw.idx_blk_scale[b]);
                    float h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                    for (int d = 0; d < 128; ++d) {
                        float kv = pv_fp8_to_f32(kp[d]) * sc;
                        h0 = fmaf(s_q[0*128+d], kv, h0); h1 = fmaf(s_q[1*128+d], kv, h1);
                        h2 = fmaf(s_q[2*128+d], kv, h2); h3 = fmaf(s_q[3*128+d], kv, h3);
                    }
                    float sc_tot = (fmaxf(h0,0.0f)+fmaxf(h1,0.0f)+fmaxf(h2,0.0f)+fmaxf(h3,0.0f)) * 0.0883883476f;
                    if (sc_tot > best_s[0]) { best_s[1]=best_s[0]; best_b[1]=best_b[0]; best_s[0]=sc_tot; best_b[0]=b; }
                    else if (sc_tot > best_s[1]) { best_s[1]=sc_tot; best_b[1]=b; }
                }
                if (idx_topk == 512) {
                    sel_t[tid * 2 + 0] = best_b[0];
                    sel_t[tid * 2 + 1] = best_b[1];
                    if (tid == 0) out_nsel[t] = 512;
                } else {
                    __syncthreads();
                    float* s_cs = sm.u.f32;
                    int32_t* s_cb = reinterpret_cast<int32_t*>(s_cs + 512);
                    float* s_ws = s_cs + 1024;
                    int32_t* s_wi = reinterpret_cast<int32_t*>(s_ws + 8);
                    s_cs[tid * 2 + 0] = best_s[0]; s_cb[tid * 2 + 0] = best_b[0];
                    s_cs[tid * 2 + 1] = best_s[1]; s_cb[tid * 2 + 1] = best_b[1];
                    __syncthreads();
                    for (int k = 0; k < idx_topk; ++k) {
                        float v0 = s_cs[tid * 2 + 0], v1 = s_cs[tid * 2 + 1];
                        float mv = (v0 >= v1) ? v0 : v1;
                        int mi = (v0 >= v1) ? (tid * 2 + 0) : (tid * 2 + 1);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            float pv = __shfl_xor(mv, off, 32);
                            int pi = __shfl_xor(mi, off, 32);
                            if (pv > mv || (pv == mv && pi < mi)) { mv = pv; mi = pi; }
                        }
                        if (lane == 0) { s_ws[wid] = mv; s_wi[wid] = mi; }
                        __syncthreads();
                        if (tid == 0) {
                            float bv = s_ws[0]; int bi = s_wi[0];
                            #pragma unroll
                            for (int w = 1; w < 8; ++w) {
                                if (s_ws[w] > bv || (s_ws[w] == bv && s_wi[w] < bi)) { bv = s_ws[w]; bi = s_wi[w]; }
                            }
                            sel_t[k] = s_cb[bi];
                            s_cs[bi] = -1e30f;
                        }
                        __syncthreads();
                    }
                    if (tid == 0) out_nsel[t] = idx_topk;
                }
            }
            __syncthreads();
        }
        return;
    }

    const int eff_bid = run_indexer ? (bid - 1) : bid;
    const int eff_G   = run_indexer ? (G - 1) : G;
    pv_load_batch_x_to_sh2(d_mixed, sm.u.xh2, M, K_in, tid, lw.qsa_q_seed);
    __syncthreads();

    const int N_q = local_qh * head_dim * 2;
    const int N_k = lw.qsa_k_rows;
    const int N_v = lw.qsa_v_rows;
    const int tot = N_q + N_k + N_v;
    const int q_stride = local_qh * head_dim;

    for (int gr = eff_bid * 8 + wid; gr < tot; gr += eff_G * 8) {
        float vals[PV_MAX_K];
        if (gr < N_q) {
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.qsa_q_ptr, gr, N_q, K_in, M, lw.qsa_q_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                const int h = gr / (head_dim * 2);
                const int rem = gr % (head_dim * 2);
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) {
                        if (rem < head_dim) out_q[static_cast<size_t>(t) * q_stride + h * head_dim + rem] = vals[t];
                        else                out_gate[static_cast<size_t>(t) * q_stride + h * head_dim + (rem - head_dim)] = vals[t];
                    }
                }
            }
        } else if (gr < N_q + N_k) {
            int r = gr - N_q;
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.qsa_k_ptr, r, N_k, K_in, M, lw.qsa_k_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) if (t < M) out_k[static_cast<size_t>(t) * N_k + r] = vals[t];
            }
        } else {
            int r = gr - N_q - N_k;
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.qsa_v_ptr, r, N_v, K_in, M, lw.qsa_v_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) if (t < M) out_v[static_cast<size_t>(t) * N_v + r] = vals[t];
            }
        }
    }
}

template <bool KV_FAST_FP8>
__device__ __forceinline__ void ver_stage_qsa_rope_kv_append(
    const PersistentLayerDesc& lw, float* q_states, const float* k_raw, const float* v_raw,
    KVCodec kv_codec, const __half* cb4, const __half* cb4p, const __half* cb2,
    int cur_pos, int M, int mrope_delta, int local_qh, int local_kvh, int head_dim,
    int rotary_dim, double rope_theta, float eps, PvSmemBase& sm, int bid, int G) {
    const int heads_per_t = local_qh + 2 * local_kvh;
    const int total = M * heads_per_t;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    uint32_t* s_cblo = reinterpret_cast<uint32_t*>(sm.u.f32 + 512);
    uint32_t* s_cbhi = s_cblo + 256;
    if constexpr (!KV_FAST_FP8) {
        if (kv_codec == KVCodec::ROQ_KV2 && cb4) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4);
            s_cblo[tid] = p[tid * 2 + 0]; s_cbhi[tid] = p[tid * 2 + 1];
        } else if (kv_codec == KVCodec::ROQ_KV3 && cb4p) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4p);
            s_cblo[tid] = p[tid * 2 + 0]; s_cbhi[tid] = p[tid * 2 + 1];
        } else if (kv_codec == KVCodec::ROQ_KV4 && cb2) {
            s_cblo[tid] = reinterpret_cast<const uint32_t*>(cb2)[tid];
        }
        __syncthreads();
    }

    for (int task = bid; task < total; task += G) {
        const int t = task / heads_per_t;
        const int h = task % heads_per_t;
        const int pos_t = cur_pos + t;
        const int rope_pos = pos_t + mrope_delta;

        if (h < local_qh) {
            if (wid == 0) {
                float* qp = q_states + (static_cast<size_t>(t) * local_qh + h) * head_dim;
                float v[8]; float sq = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { v[i] = qp[lane * 8 + i]; sq = fmaf(v[i], v[i], sq); }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
                float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] *= inv_rms * (1.0f + lw.d_qsa_q_norm[lane * 8 + i]);
                pv_partial_rope_256(v, lane, rope_pos, rotary_dim, rope_theta);
                #pragma unroll
                for (int i = 0; i < 8; ++i) qp[lane * 8 + i] = v[i];
            }
            if constexpr (!KV_FAST_FP8) { if (task + G < total) __syncthreads(); }
            continue;
        }

        const bool is_k = (h < local_qh + local_kvh);
        const int kvh = is_k ? (h - local_qh) : (h - local_qh - local_kvh);
        const size_t slot = static_cast<size_t>(pos_t) * local_kvh + kvh;
        uint8_t* dst = is_k ? (lw.kv_k_data + slot * lw.kv_k_stride) : (lw.kv_v_data + slot * lw.kv_v_stride);
        const float* sp = is_k ? (k_raw + (static_cast<size_t>(t) * local_kvh + kvh) * head_dim)
                               : (v_raw + (static_cast<size_t>(t) * local_kvh + kvh) * head_dim);

        if constexpr (KV_FAST_FP8) {
            if (wid == 0) {
                float v[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = sp[lane * 8 + i];
                if (is_k) {
                    float sq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
                    float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] *= inv * (1.0f + lw.d_qsa_k_norm[lane * 8 + i]);
                    pv_partial_rope_256(v, lane, rope_pos, rotary_dim, rope_theta);
                }
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                float sc = fmaxf(am / 448.0f, 1e-8f);
                float isc = 1.0f / sc;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = pv_f32_to_fp8(v[i] * isc);
                if (lane == 0) *reinterpret_cast<float*>(dst + 256) = sc;
            }
        } else {
            uint8_t* qjl = (is_k && lw.kv_k_qjl) ? (lw.kv_k_qjl + slot * (head_dim / 8 + 4)) : nullptr;
            float* s_vn  = sm.u.f32;
            float* s_res = sm.u.f32 + 256;
            uint8_t* s_sgn = reinterpret_cast<uint8_t*>(s_cbhi + 256);

            if (wid == 0) {
                float v[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = sp[lane * 8 + i];
                if (is_k) {
                    float sq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
                    float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] *= inv * (1.0f + lw.d_qsa_k_norm[lane * 8 + i]);
                    pv_partial_rope_256(v, lane, rope_pos, rotary_dim, rope_theta);
                }
                if (kv_codec == KVCodec::BF16) {
                    uint16_t* o16 = reinterpret_cast<uint16_t*>(dst);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o16[lane * 8 + i] = static_cast<uint16_t>((__float_as_uint(v[i]) + 0x7FFFu) >> 16);
                } else if (kv_codec == KVCodec::FP8) {
                    float am = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                    float sc = fmaxf(am / 448.0f, 1e-8f);
                    float isc = 1.0f / sc;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = pv_f32_to_fp8(v[i] * isc);
                    if (lane == 0) *reinterpret_cast<float*>(dst + 256) = sc;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                    pv_fwht256_v8(v, lane);
                    float sq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
                    float rms = sqrtf(sq * (1.0f / 256.0f) + 1e-12f);
                    float irms = 1.0f / rms;
                    if (lane == 0) sm.red[0] = rms;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_vn[lane * 8 + i] = v[i] * irms;
                }
            }
            __syncthreads();
            if (kv_codec != KVCodec::BF16 && kv_codec != KVCodec::FP8) {
                const float rms = sm.red[0];
                if (kv_codec == KVCodec::ROQ_KV3) {
                    if (tid == 0) *reinterpret_cast<float*>(dst + 96) = rms;
                    const int q = tid >> 2, sub = tid & 3;
                    float v0 = s_vn[q*4+0], v1 = s_vn[q*4+1], v2 = s_vn[q*4+2], v3 = s_vn[q*4+3];
                    float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);
                    uint8_t s4 = ((v0<0)?1u:0u)|((v1<0)?2u:0u)|((v2<0)?4u:0u)|((v3<0)?8u:0u);
                    int bk = sub * 64; float bd = FLT_MAX, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                    for (int k = sub * 64; k < sub * 64 + 64; ++k) {
                        uint32_t lo = s_cblo[k], hi = s_cbhi[k];
                        __half2 h0, h1; memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                        float d0 = a0-f0.x, d1 = a1-f0.y, d2 = a2-f1.x, d3 = a3-f1.y;
                        float dist = fmaf(d0,d0,fmaf(d1,d1,fmaf(d2,d2,d3*d3)));
                        if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
                    }
                    #pragma unroll
                    for (int off = 2; off >= 1; off >>= 1) {
                        float pd = __shfl_xor(bd, off, 32); int pk = __shfl_xor(bk, off, 32);
                        float pb0 = __shfl_xor(b0, off, 32), pb1 = __shfl_xor(b1, off, 32);
                        float pb2 = __shfl_xor(b2, off, 32), pb3 = __shfl_xor(b3, off, 32);
                        if (pd < bd) { bd = pd; bk = pk; b0 = pb0; b1 = pb1; b2 = pb2; b3 = pb3; }
                    }
                    if (sub == 0) {
                        dst[q] = static_cast<uint8_t>(bk); s_sgn[q] = s4;
                        s_res[q*4+0]=v0-((s4&1u)?-b0:b0); s_res[q*4+1]=v1-((s4&2u)?-b1:b1);
                        s_res[q*4+2]=v2-((s4&4u)?-b2:b2); s_res[q*4+3]=v3-((s4&8u)?-b3:b3);
                    }
                    __syncthreads();
                    if (tid < 32) dst[64 + tid] = static_cast<uint8_t>(s_sgn[tid*2] | (s_sgn[tid*2+1] << 4));
                } else if (kv_codec == KVCodec::ROQ_KV2) {
                    if (tid == 0) *reinterpret_cast<float*>(dst + 64) = rms;
                    const int q = tid >> 2, sub = tid & 3;
                    float x0 = s_vn[q*4+0], x1 = s_vn[q*4+1], x2 = s_vn[q*4+2], x3 = s_vn[q*4+3];
                    int bk = sub * 64; float bd = FLT_MAX, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                    for (int k = sub * 64; k < sub * 64 + 64; ++k) {
                        uint32_t lo = s_cblo[k], hi = s_cbhi[k];
                        __half2 h0, h1; memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                        float d0 = x0-f0.x, d1 = x1-f0.y, d2 = x2-f1.x, d3 = x3-f1.y;
                        float dist = fmaf(d0,d0,fmaf(d1,d1,fmaf(d2,d2,d3*d3)));
                        if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
                    }
                    #pragma unroll
                    for (int off = 2; off >= 1; off >>= 1) {
                        float pd = __shfl_xor(bd, off, 32); int pk = __shfl_xor(bk, off, 32);
                        float pb0 = __shfl_xor(b0, off, 32), pb1 = __shfl_xor(b1, off, 32);
                        float pb2 = __shfl_xor(b2, off, 32), pb3 = __shfl_xor(b3, off, 32);
                        if (pd < bd) { bd = pd; bk = pk; b0 = pb0; b1 = pb1; b2 = pb2; b3 = pb3; }
                    }
                    if (sub == 0) {
                        dst[q] = static_cast<uint8_t>(bk);
                        s_res[q*4+0]=x0-b0; s_res[q*4+1]=x1-b1; s_res[q*4+2]=x2-b2; s_res[q*4+3]=x3-b3;
                    }
                    __syncthreads();
                } else if (kv_codec == KVCodec::ROQ_KV4) {
                    if (tid == 0) *reinterpret_cast<float*>(dst + 128) = rms;
                    const int p = tid >> 1, sub = tid & 1;
                    float x0 = s_vn[p*2+0], x1 = s_vn[p*2+1];
                    int bk = sub * 128; float bd = FLT_MAX, bx0 = 0, bx1 = 0;
                    const __half2* h2cb = reinterpret_cast<const __half2*>(s_cblo);
                    for (int k = sub * 128; k < sub * 128 + 128; ++k) {
                        float2 c = __half22float2(h2cb[k]);
                        float d0 = x0-c.x, d1 = x1-c.y;
                        float dist = fmaf(d0,d0,d1*d1);
                        if (dist < bd) { bd = dist; bk = k; bx0 = c.x; bx1 = c.y; }
                    }
                    float pd = __shfl_xor(bd, 1, 32); int pk = __shfl_xor(bk, 1, 32);
                    float px0 = __shfl_xor(bx0, 1, 32), px1 = __shfl_xor(bx1, 1, 32);
                    if (pd < bd) { bd = pd; bk = pk; bx0 = px0; bx1 = px1; }
                    if (sub == 0) { dst[p] = static_cast<uint8_t>(bk); s_res[p*2+0]=x0-bx0; s_res[p*2+1]=x1-bx1; }
                    __syncthreads();
                }
                if (qjl != nullptr && wid == 0) {
                    float res[8]; float rsq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) { res[i] = s_res[lane*8+i]; rsq = fmaf(res[i], res[i], rsq); }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) rsq += __shfl_xor(rsq, off, 32);
                    float res_norm = sqrtf(rsq + 1e-12f) * rms;
                    const uint32_t qjl_seed = lw.kv_seed ^ 0xA5A55A5Au;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) res[i] *= rademacher_sign(qjl_seed, lane * 8 + i);
                    pv_fwht256_v8(res, lane);
                    uint8_t bits = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) if (res[i] >= 0.0f) bits |= (1u << i);
                    qjl[lane] = bits;
                    if (lane == 0) *reinterpret_cast<float*>(qjl + 32) = res_norm;
                }
            }
            if (task + G < total) __syncthreads();
        }
    }
}

// 8-Warp-Per-Block Causal Flash-Decoding QSA across ALL M tokens!
template <bool KV_FAST_FP8>
__device__ __forceinline__ void ver_stage_qsa_attention(
    const PersistentLayerDesc& lw, const float* q_states, const float* q_gate,
    const int32_t* sel_blocks, const int32_t* nsel_ptr,
    float* attn_out, KVCodec kvc, const __half* cb4, const __half* cb4p, const __half* cb2,
    int cur_pos, int M, int local_qh, int local_kvh, int head_dim, int idx_compress, int idx_topk, int idx_budget,
    PvSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool rotated = (!KV_FAST_FP8) && (kvc == KVCodec::ROQ_KV4 || kvc == KVCodec::ROQ_KV3 || kvc == KVCodec::ROQ_KV2);
    const bool use_qjl = (!KV_FAST_FP8) && (lw.kv_k_qjl != nullptr) && (kvc == KVCodec::ROQ_KV3 || kvc == KVCodec::ROQ_KV2);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    constexpr float kQjlConst = 0.0783329f;

    // Place codebooks in sm.u.f32[2560..3071] so sm.u.f32[0..2063] is ALWAYS free for 8-warp merge!
    uint32_t* s_cblo = reinterpret_cast<uint32_t*>(sm.u.f32 + 2560);
    uint32_t* s_cbhi = s_cblo + 256;
    if constexpr (!KV_FAST_FP8) {
        if (kvc == KVCodec::ROQ_KV2 && cb4) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4);
            s_cblo[tid] = p[tid * 2 + 0]; s_cbhi[tid] = p[tid * 2 + 1];
        } else if (kvc == KVCodec::ROQ_KV3 && cb4p) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4p);
            s_cblo[tid] = p[tid * 2 + 0]; s_cbhi[tid] = p[tid * 2 + 1];
        } else if (kvc == KVCodec::ROQ_KV4 && cb2) {
            s_cblo[tid] = reinterpret_cast<const uint32_t*>(cb2)[tid];
        }
        __syncthreads();
    }

    const int total = M * local_qh;
    for (int task = bid; task < total; task += G) {
        const int t = task / local_qh;
        const int qh = task % local_qh;
        const int kvh = qh / (local_qh / local_kvh);
        const int total_kv = cur_pos + t + 1;
        const bool use_sparse = (sel_blocks != nullptr && nsel_ptr != nullptr && total_kv > idx_budget);

        const float* qp = q_states + static_cast<size_t>(task) * head_dim;
        float q_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = qp[lane * 8 + i];
        float q_qjl[KV_FAST_FP8 ? 1 : 8];
        if constexpr (!KV_FAST_FP8) {
            if (rotated) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_reg[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                pv_fwht256_v8(q_reg, lane);
                if (use_qjl) {
                    const uint32_t qjl_seed = lw.kv_seed ^ 0xA5A55A5Au;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) q_qjl[i] = q_reg[i] * rademacher_sign(qjl_seed, lane * 8 + i);
                    pv_fwht256_v8(q_qjl, lane);
                }
            }
        }

        float m_max = -FLT_MAX;
        float l_sum = 0.0f;
        float acc_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        auto attend_t = [&](int t_kv) {
            size_t slot = static_cast<size_t>(t_kv) * local_kvh + kvh;
            float k_reg[8], v_reg[8];
            pv_decode_kv256<KV_FAST_FP8>(lw.kv_k_data + slot * lw.kv_k_stride, lane, kvc, s_cblo, s_cbhi, k_reg);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);
            if constexpr (!KV_FAST_FP8) {
                if (use_qjl) {
                    const uint8_t* qp_j = lw.kv_k_qjl + slot * (head_dim / 8 + 4);
                    uint8_t bits = qp_j[lane];
                    float res_norm = *reinterpret_cast<const float*>(qp_j + 32);
                    float qd = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) qd = fmaf(q_qjl[i], ((bits >> i) & 1u) ? 1.0f : -1.0f, qd);
                    dot = fmaf(qd, res_norm * kQjlConst, dot);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            float score = dot * scale;
            float m_new = fmaxf(m_max, score);
            float exp_old = __expf(m_max - m_new);
            float exp_cur = __expf(score - m_new);
            l_sum = l_sum * exp_old + exp_cur;
            m_max = m_new;
            pv_decode_kv256<KV_FAST_FP8>(lw.kv_v_data + slot * lw.kv_v_stride, lane, kvc, s_cblo, s_cbhi, v_reg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] = fmaf(acc_v[i], exp_old, exp_cur * v_reg[i]);
        };

        if (use_sparse) {
            int nb = nsel_ptr[t];
            const int32_t* sb = sel_blocks + static_cast<size_t>(t) * idx_topk;
            for (int bi = wid; bi < nb; bi += 8) {
                int b_id = sb[bi];
                int t0 = b_id * idx_compress;
                for (int s = 0; s < idx_compress; ++s) {
                    if (t0 + s < total_kv) attend_t(t0 + s);
                }
            }
            if (wid == 0) {
                int tail0 = (total_kv / idx_compress) * idx_compress;
                for (int tk = tail0; tk < total_kv; ++tk) attend_t(tk);
            }
        } else {
            for (int tk = wid; tk < total_kv; tk += 8) attend_t(tk);
        }

        float* wp = sm.u.f32 + wid * 258;
        if (lane == 0) { wp[0] = m_max; wp[1] = l_sum; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) wp[2 + lane * 8 + i] = acc_v[i];
        __syncthreads();

        if (wid == 0) {
            float m_blk = -FLT_MAX;
            #pragma unroll
            for (int w = 0; w < 8; ++w) m_blk = fmaxf(m_blk, sm.u.f32[w * 258 + 0]);
            float l_blk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float* src = sm.u.f32 + w * 258;
                float ms = src[0], ls = src[1];
                if (ls > 0.0f) {
                    float wt = __expf(ms - m_blk);
                    l_blk = fmaf(ls, wt, l_blk);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc_v[i] = fmaf(src[2 + lane * 8 + i], wt, acc_v[i]);
                }
            }
            float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] *= inv_l;
            if constexpr (!KV_FAST_FP8) {
                if (rotated) {
                    pv_fwht256_v8(acc_v, lane);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc_v[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                }
            }
            const float* gp = q_gate + static_cast<size_t>(task) * head_dim;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] *= 1.0f / (1.0f + __expf(-gp[lane * 8 + i]));
            float* op = attn_out + static_cast<size_t>(task) * head_dim;
            if (lw.qsa_o_seed != 0 && lw.qsa_o_codec != Codec::BF16) {
                float* s_o = sm.u.f32 + 2080;
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_o[lane * 8 + i] = acc_v[i];
                __threadfence_block();
                for (int h128 = 0; h128 < 2; ++h128) {
                    float4 fv = *reinterpret_cast<const float4*>(s_o + h128 * 128 + (lane << 2));
                    fv = pv_fwht128_wave32(fv, lane, lw.qsa_o_seed);
                    *reinterpret_cast<float4*>(op + h128 * 128 + (lane << 2)) = fv;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) op[lane * 8 + i] = acc_v[i];
            }
        }
        if (task + G < total) __syncthreads();
    }
}

// Fused M*4-Block-Parallel Push-P2P AllReduce + HC Inject + Optional RMSNorm & FWHT-128 (ONE barrier!)
__device__ __forceinline__ void ver_stage_p2p_and_hc_inject(
    const float* d_block_out, float* d_hyper, const float* d_inj_w,
    const float* hc_norm_w, float* d_hyper_norm, float* d_rot,
    int M, int hc_count, int hidden_size, float eps, uint32_t fwht_seed,
    float* p2p_wbuf, const float* p2p_rbuf,
    uint32_t* peer_flag, uint32_t* local_flag, uint32_t& p2p_seq, int slot_stride,
    PvSmemBase& sm, int bid) {
    p2p_seq += 1u;
    const int total_b = M * hc_count; // <= 20 blocks
    if (bid >= total_b) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t off = static_cast<size_t>(p2p_seq & 1u) * slot_stride;
    __half2* w2 = reinterpret_cast<__half2*>(p2p_wbuf + off);
    const __half2* r2 = reinterpret_cast<const __half2*>(p2p_rbuf + off);
    const int count4 = hidden_size >> 2; // 512

    // Block 0 pushes all M * 2048 floats as FP16 to peer (<= 20 KB -> ~5 us over PCIe 5.0!)
    if (bid == 0) {
        const int tot4 = M * count4;
        for (int i = tid; i < tot4; i += 256) {
            float4 v = reinterpret_cast<const float4*>(d_block_out)[i];
            __half2 h0 = __floats2half2_rn(v.x, v.y);
            __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint32_t lo, hi; memcpy(&lo, &h0, 4); memcpy(&hi, &h1, 4);
            reinterpret_cast<uint64_t*>(w2)[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(peer_flag, p2p_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (tid == 0) {
        while (__hip_atomic_load(local_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < p2p_seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const int t = bid / hc_count;
    const int c = bid % hc_count;
    const size_t t_hc = static_cast<size_t>(t) * hc_count * hidden_size;
    float* h_row = d_hyper + t_hc + static_cast<size_t>(c) * hidden_size;
    const float* b_loc = d_block_out + static_cast<size_t>(t) * hidden_size;
    const uint64_t* r2_t = reinterpret_cast<const uint64_t*>(r2) + static_cast<size_t>(t) * count4;
    const float iw = d_inj_w[t * hc_count + c];

    float sum_sq = 0.0f;
    for (int i = tid; i < count4; i += 256) {
        uint64_t pk = r2_t[i];
        uint32_t lo = static_cast<uint32_t>(pk), hi = static_cast<uint32_t>(pk >> 32);
        __half2 h0, h1; memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float4 v = reinterpret_cast<const float4*>(b_loc)[i];
        float4 bv = make_float4(v.x + f0.x, v.y + f0.y, v.z + f1.x, v.w + f1.y);
        float4 hv = reinterpret_cast<const float4*>(h_row)[i];
        hv = make_float4(fmaf(bv.x, iw, hv.x), fmaf(bv.y, iw, hv.y),
                         fmaf(bv.z, iw, hv.z), fmaf(bv.w, iw, hv.w));
        reinterpret_cast<float4*>(h_row)[i] = hv;
        if (hc_norm_w != nullptr) {
            sm.u.f32[i * 4 + 0] = hv.x; sm.u.f32[i * 4 + 1] = hv.y;
            sm.u.f32[i * 4 + 2] = hv.z; sm.u.f32[i * 4 + 3] = hv.w;
            sum_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_sq))));
        }
    }
    if (hc_norm_w != nullptr) {
        sum_sq = pv_wave32_sum(sum_sq);
        if (lane == 0) sm.red[wid] = sum_sq;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float tot = sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                        sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7];
            sm.red[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();
        const float inv_rms = sm.red[0];
        const float* w_row = hc_norm_w + static_cast<size_t>(c) * hidden_size;
        float* n_row = d_hyper_norm + t_hc + static_cast<size_t>(c) * hidden_size;
        float* r_row = d_rot + t_hc + static_cast<size_t>(c) * hidden_size;
        const int num_blocks = hidden_size >> 7;
        for (int blk = wid; blk < num_blocks; blk += 8) {
            const int col_base = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(sm.u.f32 + col_base);
            float4 wv = *reinterpret_cast<const float4*>(w_row + col_base);
            float4 nv = make_float4(xv.x * inv_rms * (1.0f + wv.x),
                                    xv.y * inv_rms * (1.0f + wv.y),
                                    xv.z * inv_rms * (1.0f + wv.z),
                                    xv.w * inv_rms * (1.0f + wv.w));
            *reinterpret_cast<float4*>(n_row + col_base) = nv;
            if (fwht_seed != 0) nv = pv_fwht128_wave32(nv, lane, fwht_seed);
            *reinterpret_cast<float4*>(r_row + col_base) = nv;
        }
    }
}

// 1x-Weight-Load MoE Router + Top-8 + Unique Expert Dedup Table + FWHT-128 across ALL M tokens!
__device__ __forceinline__ void ver_stage_moe_router_and_dedup(
    const PersistentLayerDesc& lw, const float* d_mixed,
    float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w,
    float* d_shared_gate, float* d_rot, int32_t* d_dedup,
    int M, int hidden_size, int num_experts, int top_k,
    PvSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total_e = num_experts + ((lw.shared_egate_bf16 && d_shared_gate) ? 1 : 0);

    for (int e = bid * 8 + wid; e < total_e; e += G * 8) {
        const uint16_t* w = (e < num_experts)
                                ? (lw.moe_router_bf16 + static_cast<size_t>(e) * hidden_size)
                                : lw.shared_egate_bf16;
        float acc[PV_MAX_K];
        #pragma unroll
        for (int t = 0; t < PV_MAX_K; ++t) acc[t] = 0.0f;
        for (int k = lane << 2; k < hidden_size; k += 128) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
            float w0 = pv_bf16_to_f32(static_cast<uint16_t>(w4));
            float w1 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 16));
            float w2 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 32));
            float w3 = pv_bf16_to_f32(static_cast<uint16_t>(w4 >> 48));
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) {
                    float4 xv = *reinterpret_cast<const float4*>(d_mixed + static_cast<size_t>(t) * hidden_size + k);
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < PV_MAX_K; ++t) {
            if (t < M) {
                float v = pv_wave32_sum(acc[t]);
                if (lane == 0) {
                    if (e < num_experts) d_rlogits[t * num_experts + e] = v;
                    else                 d_shared_gate[t] = v;
                }
            }
        }
    }
    pv_grid_barrier(bar, sense, G);

    // Blocks 0..M-1: parallel Softmax + Top-8; Blocks M..2M-1: parallel FWHT-128(d_mixed -> d_rot)!
    if (bid < M) {
        const int t = bid;
        const float* rl = d_rlogits + t * num_experts;
        float v = (tid < num_experts) ? rl[tid] : -FLT_MAX;
        float mx = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        if (lane == 0) sm.red[wid] = mx;
        __syncthreads();
        float gmax = sm.red[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, sm.red[i]);

        float p = (tid < num_experts) ? __expf(v - gmax) : 0.0f;
        float sm_v = p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm_v += __shfl_xor(sm_v, off, 32);
        if (lane == 0) sm.red[wid] = sm_v;
        __syncthreads();
        float inv_sm = 1.0f / (sm.red[0]+sm.red[1]+sm.red[2]+sm.red[3]+sm.red[4]+sm.red[5]+sm.red[6]+sm.red[7]);
        sm.u.f32[tid] = p * inv_sm;
        __syncthreads();

        int32_t* s_widx = reinterpret_cast<int32_t*>(sm.u.f32 + 256);
        for (int k = 0; k < top_k; ++k) {
            float cv = sm.u.f32[tid];
            int32_t ci = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float pv = __shfl_down(cv, off, 32);
                int32_t pi = __shfl_down(ci, off, 32);
                if (pv > cv) { cv = pv; ci = pi; }
            }
            if (lane == 0) { sm.red[wid] = cv; s_widx[wid] = ci; }
            __syncthreads();
            if (tid == 0) {
                float bv = sm.red[0]; int32_t bi = s_widx[0];
                for (int i = 1; i < 8; ++i) if (sm.red[i] > bv) { bv = sm.red[i]; bi = s_widx[i]; }
                sm.ew[k] = bv; sm.eids[k] = bi; sm.u.f32[bi] = -1.0f;
            }
            __syncthreads();
        }
        if (tid < top_k) {
            float s8 = 0.0f;
            for (int k = 0; k < top_k; ++k) s8 += sm.ew[k];
            float inv8 = (s8 > 0.0f) ? (1.0f / s8) : 1.0f;
            d_topk_ids[t * top_k + tid] = sm.eids[tid];
            d_topk_w[t * top_k + tid]   = sm.ew[tid] * inv8;
        }
    } else if (bid < 2 * M && lw.moe_gu_seed != 0) {
        const int t = bid - M;
        const int num_blks = hidden_size >> 7;
        for (int blk = wid; blk < num_blks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(d_mixed + static_cast<size_t>(t) * hidden_size + kb);
            xv = pv_fwht128_wave32(xv, lane, lw.moe_gu_seed);
            *reinterpret_cast<float4*>(d_rot + static_cast<size_t>(t) * hidden_size + kb) = xv;
        }
    }
    pv_grid_barrier(bar, sense, G);

    // Build compact Unique Active Expert Table in d_dedup[0..511] (Block 0, thread 0 — ~0.3 us!)
    // Layout: [0]=num_uniq, [1..63]=uniq_eids, [64..127]=uniq_mask, [128 + u*6 + t]=slot_in_tok
    if (bid == 0 && tid == 0) {
        int num_u = 0;
        for (int t = 0; t < M; ++t) {
            for (int s = 0; s < top_k; ++s) {
                int eid = d_topk_ids[t * top_k + s];
                int found = -1;
                for (int u = 0; u < num_u; ++u) {
                    if (d_dedup[1 + u] == eid) { found = u; break; }
                }
                if (found < 0) {
                    found = num_u++;
                    d_dedup[1 + found] = eid;
                    d_dedup[64 + found] = 0;
                }
                d_dedup[64 + found] |= (1 << t);
                d_dedup[128 + found * 6 + t] = s;
            }
        }
        d_dedup[0] = num_u;
    }
}

// Expert-Deduplicated MoE Gate + Up + SwiGLU (loads each unique active expert ONCE for all sharing tokens!)
template <bool USE_VQ>
__device__ __forceinline__ void ver_stage_moe_gate_up_dedup(
    const PersistentLayerDesc& lw, const float* d_rot, const float* d_mixed,
    const int32_t* d_dedup, float* d_moe_inter,
    int M, int hidden_size, int local_inter, int top_k,
    PvSmem<USE_VQ>& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slots = lw.shared_gate_ptr ? (top_k + 1) : top_k;
    const int num_u = d_dedup[0];
    const int h2 = hidden_size >> 1;

    // Pass 1: Routed unique experts (x_rot loaded ONCE into sm.base.u.xh2[0..M*1024-1]!)
    pv_load_batch_x_to_sh2((lw.moe_gu_seed != 0) ? d_rot : d_mixed, sm.base.u.xh2, M, hidden_size, tid, 0u);
    __syncthreads();

    const ExpertSlice* slices = (lw.moe_gu_codec == Codec::EXPERT_MIXED) ? static_cast<const ExpertSlice*>(lw.moe_gu_ptr) : nullptr;
    const size_t homo_stride = slices ? 0 : matrix_payload_bytes(2 * local_inter, hidden_size, lw.moe_gu_codec);
    const int total_routed_ch = num_u * local_inter;

    for (int idx = bid * 8 + wid; idx < total_routed_ch; idx += G * 8) {
        const int u = idx / local_inter;
        const int ch = idx % local_inter;
        const int eid = d_dedup[1 + u];
        const uint32_t mask = static_cast<uint32_t>(d_dedup[64 + u]);
        const Codec ec = slices ? static_cast<Codec>(slices[eid].codec) : lw.moe_gu_codec;
        const void* pay = slices ? (static_cast<const uint8_t*>(lw.moe_gu_ptr) + slices[eid].rel_offset)
                                 : (static_cast<const uint8_t*>(lw.moe_gu_ptr) + static_cast<size_t>(eid) * homo_stride);
        const int N_mat = 2 * local_inter;
        const int u_row = local_inter + ch;

        float gv[PV_MAX_K], uv[PV_MAX_K];
        #pragma unroll
        for (int t = 0; t < PV_MAX_K; ++t) { gv[t] = 0.0f; uv[t] = 0.0f; }

        if (codec_supports_soa(ec)) {
            const size_t rs_bytes = row_scales_padded_bytes(N_mat, ec);
            const float rsg = static_cast<const float*>(pay)[ch];
            const float rsu = static_cast<const float*>(pay)[u_row];
            const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
            if (ec == Codec::ROQ_L4_NF4 || ec == Codec::ROQ_L4_INT) {
                const int u4_r = hidden_size >> 5;
                const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
                const uint4* g_qr = qb + static_cast<size_t>(ch) * u4_r;
                const uint4* u_qr = qb + static_cast<size_t>(u_row) * u4_r;
                const uint8_t* g_msr = msb + static_cast<size_t>(ch) * u4_r;
                const uint8_t* u_msr = msb + static_cast<size_t>(u_row) * u4_r;
                for (int g = lane; g < u4_r; g += 32) {
                    const uint4 gq = g_qr[g], uq = u_qr[g];
                    const float gms = pv_fp8_to_f32(g_msr[g]), ums = pv_fp8_to_f32(u_msr[g]);
                    #pragma unroll
                    for (int t = 0; t < PV_MAX_K; ++t) {
                        if (t < M && ((mask >> t) & 1u)) {
                            const pv_f16x2_t* xp = sm.base.u.xh2 + t * h2 + (g << 4);
                            if (ec == Codec::ROQ_L4_NF4) {
                                gv[t] = fmaf(pv_dot32_nf4_u4(gq, xp, sm.base.nf4_lut), gms, gv[t]);
                                uv[t] = fmaf(pv_dot32_nf4_u4(uq, xp, sm.base.nf4_lut), ums, uv[t]);
                            } else {
                                gv[t] = fmaf(pv_dot32_int4_u4(gq, xp), gms, gv[t]);
                                uv[t] = fmaf(pv_dot32_int4_u4(uq, xp), ums, uv[t]);
                            }
                        }
                    }
                }
            } else {
                const int u4_r = hidden_size >> 4;
                const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N_mat) * hidden_size;
                const uint4* g_qr = qb + static_cast<size_t>(ch) * u4_r;
                const uint4* u_qr = qb + static_cast<size_t>(u_row) * u4_r;
                const uint8_t* g_msr = msb + static_cast<size_t>(ch) * (hidden_size >> 5);
                const uint8_t* u_msr = msb + static_cast<size_t>(u_row) * (hidden_size >> 5);
                for (int ui = lane; ui < u4_r; ui += 32) {
                    const uint4 gq = g_qr[ui], uq = u_qr[ui];
                    const float gms = pv_fp8_to_f32(g_msr[ui >> 1]), ums = pv_fp8_to_f32(u_msr[ui >> 1]);
                    #pragma unroll
                    for (int t = 0; t < PV_MAX_K; ++t) {
                        if (t < M && ((mask >> t) & 1u)) {
                            const pv_f16x2_t* xp = sm.base.u.xh2 + t * h2 + (ui << 3);
                            gv[t] = fmaf(pv_dot16_fp8_u4(gq, xp, sm.base.fp8_h16), gms, gv[t]);
                            uv[t] = fmaf(pv_dot16_fp8_u4(uq, xp, sm.base.fp8_h16), ums, uv[t]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M && ((mask >> t) & 1u)) {
                    float gsum = pv_wave32_sum(gv[t]) * rsg;
                    float usum = pv_wave32_sum(uv[t]) * rsu;
                    if (lane == 0) {
                        int s = d_dedup[128 + u * 6 + t];
                        d_moe_inter[(t * slots + s) * local_inter + ch] = pv_silu(gsum) * usum;
                    }
                }
            }
        } else if constexpr (USE_VQ) {
            size_t x_off[PV_MAX_K];
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) x_off[t] = static_cast<size_t>(t) * h2;
            pv_vq_row_dot_masked(sm.base.u.xh2, x_off, pay, ch, N_mat, hidden_size, ec, mask, M,
                                 sm.cb4_lo, sm.cb4_hi, sm.cb4p_lo, sm.cb4p_hi, sm.cb2, lane, gv);
            pv_vq_row_dot_masked(sm.base.u.xh2, x_off, pay, u_row, N_mat, hidden_size, ec, mask, M,
                                 sm.cb4_lo, sm.cb4_hi, sm.cb4p_lo, sm.cb4p_hi, sm.cb2, lane, uv);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M && ((mask >> t) & 1u)) {
                        int s = d_dedup[128 + u * 6 + t];
                        d_moe_inter[(t * slots + s) * local_inter + ch] = pv_silu(gv[t]) * uv[t];
                    }
                }
            }
        }
    }

    // Pass 2: Shared expert (1x weight load across ALL M tokens!)
    if (lw.shared_gate_ptr) {
        __syncthreads();
        uint32_t sh_seed = (lw.shared_codec != Codec::BF16) ? lw.shared_gu_seed : 0u;
        pv_load_batch_x_to_sh2(d_mixed, sm.base.u.xh2, M, hidden_size, tid, sh_seed);
        __syncthreads();
        for (int ch = bid * 8 + wid; ch < local_inter; ch += G * 8) {
            float gv[PV_MAX_K], uv[PV_MAX_K];
            pv_wave32_soa_dot_batch(sm.base.u.xh2, lw.shared_gate_ptr, ch, local_inter, hidden_size, M,
                                    lw.shared_codec, lane, sm.base.nf4_lut, sm.base.fp8_h16, gv);
            pv_wave32_soa_dot_batch(sm.base.u.xh2, lw.shared_up_ptr, ch, local_inter, hidden_size, M,
                                    lw.shared_codec, lane, sm.base.nf4_lut, sm.base.fp8_h16, uv);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M) d_moe_inter[(t * slots + top_k) * local_inter + ch] = pv_silu(gv[t]) * uv[t];
                }
            }
        }
    }
}

// Expert-Deduplicated MoE Down + Reduce (loads each unique active expert ONCE for all sharing tokens!)
template <bool USE_VQ>
__device__ __forceinline__ void ver_stage_moe_down_dedup(
    const PersistentLayerDesc& lw, const float* d_moe_inter, pv_f16x2_t* d_inter_h2,
    const int32_t* d_dedup, const float* d_topk_w, const float* d_shared_gate,
    float* d_block_out, int M, int hidden_size, int local_inter, int top_k,
    PvSmem<USE_VQ>& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slots = lw.shared_down_ptr ? (top_k + 1) : top_k;
    const int blks_per_slot = local_inter >> 7;
    const int tot_blks = M * slots * blks_per_slot;

    // 1. Rotate & pack all M * slots intermediate vectors into L2-resident d_inter_h2 (<= 45 KB!)
    for (int wb = bid * 8 + wid; wb < tot_blks; wb += G * 8) {
        const int sb = wb / blks_per_slot;
        const int b_idx = wb % blks_per_slot;
        const int s_in_t = sb % slots;
        const int off = sb * local_inter + (b_idx << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(d_moe_inter + off);
        uint32_t seed = (s_in_t == top_k) ? lw.shared_dn_seed : lw.moe_dn_seed;
        if (seed != 0) xv = pv_fwht128_wave32(xv, lane, seed);
        d_inter_h2[(off >> 1) + 0] = pv_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        d_inter_h2[(off >> 1) + 1] = pv_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    pv_grid_barrier(bar, sense, G);

    // 2. Deduplicated Down Projection across all G blocks!
    const int num_u = d_dedup[0];
    const int total_u = lw.shared_down_ptr ? (num_u + 1) : num_u;
    const int rpw = (local_inter == 256) ? 4 : 2;
    const int lpr = (local_inter == 256) ? 8 : 16;
    const int row_sub = lane / lpr;
    const int rlane   = lane & (lpr - 1);
    const int inter2  = local_inter >> 1;

    const ExpertSlice* slices = (lw.moe_dn_codec == Codec::EXPERT_MIXED) ? static_cast<const ExpertSlice*>(lw.moe_dn_ptr) : nullptr;
    const size_t homo_stride = slices ? 0 : matrix_payload_bytes(hidden_size, local_inter, lw.moe_dn_codec);
    const size_t rs_bytes_nf4 = row_scales_padded_bytes(hidden_size, Codec::ROQ_L4_NF4);
    const size_t rs_bytes_fp8 = row_scales_padded_bytes(hidden_size, Codec::ROQ_FP8M);
    const size_t ms_off_nf4 = static_cast<size_t>(hidden_size) * (local_inter >> 1);
    const size_t ms_off_fp8 = static_cast<size_t>(hidden_size) * local_inter;

    // Cache shared sigmoid weights in sm.base.ew[0..M-1]
    if (tid < M) {
        sm.base.ew[tid] = (lw.shared_down_ptr && d_shared_gate)
                              ? (1.0f / (1.0f + __expf(-d_shared_gate[tid])))
                              : 1.0f;
    }
    __syncthreads();

    for (int row_base = (bid * 8 + wid) * rpw; row_base < hidden_size; row_base += G * 8 * rpw) {
        const int row = row_base + row_sub;
        const size_t q_off = static_cast<size_t>(row) * lpr + rlane;
        float tot_out[PV_MAX_K];
        #pragma unroll
        for (int t = 0; t < PV_MAX_K; ++t) tot_out[t] = 0.0f;

        for (int u = 0; u < total_u; ++u) {
            const bool is_sh = (u == num_u);
            const uint32_t mask = is_sh ? ((1u << M) - 1u) : static_cast<uint32_t>(d_dedup[64 + u]);
            Codec ec;
            const void* pay;
            if (is_sh) {
                ec = lw.shared_codec;
                pay = lw.shared_down_ptr;
            } else {
                int eid = d_dedup[1 + u];
                ec = slices ? static_cast<Codec>(slices[eid].codec) : lw.moe_dn_codec;
                pay = slices ? (static_cast<const uint8_t*>(lw.moe_dn_ptr) + slices[eid].rel_offset)
                             : (static_cast<const uint8_t*>(lw.moe_dn_ptr) + static_cast<size_t>(eid) * homo_stride);
            }

            if (ec == Codec::ROQ_L4_NF4 || ec == Codec::ROQ_L4_INT) {
                const uint8_t* p = static_cast<const uint8_t*>(pay);
                const float ss = reinterpret_cast<const float*>(p)[row];
                const uint4 qw = reinterpret_cast<const uint4*>(p + rs_bytes_nf4)[q_off];
                const float ms = pv_fp8_to_f32((p + rs_bytes_nf4 + ms_off_nf4)[q_off]);
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M && ((mask >> t) & 1u)) {
                        const int s = is_sh ? top_k : d_dedup[128 + u * 6 + t];
                        const float w = is_sh ? sm.base.ew[t] : d_topk_w[t * top_k + s];
                        const pv_f16x2_t* xh = d_inter_h2 + static_cast<size_t>(t * slots + s) * inter2 + (rlane << 4);
                        float acc = ((ec == Codec::ROQ_L4_NF4)
                                         ? pv_dot32_nf4_u4(qw, xh, sm.base.nf4_lut)
                                         : pv_dot32_int4_u4(qw, xh)) * ms;
                        if (lpr == 16) acc += __shfl_down(acc, 8, 32);
                        acc += __shfl_down(acc, 4, 32); acc += __shfl_down(acc, 2, 32); acc += __shfl_down(acc, 1, 32);
                        tot_out[t] = fmaf(acc * ss, w, tot_out[t]);
                    }
                }
            } else if (ec == Codec::ROQ_FP8M) {
                const uint8_t* p = static_cast<const uint8_t*>(pay);
                const float ss = reinterpret_cast<const float*>(p)[row];
                const uint4* qr = reinterpret_cast<const uint4*>(p + rs_bytes_fp8) + static_cast<size_t>(row) * (lpr * 2);
                const int u0 = rlane * 2;
                const uint4 qa = qr[u0 + 0], qb = qr[u0 + 1];
                const float ms = pv_fp8_to_f32((p + rs_bytes_fp8 + ms_off_fp8)[q_off]);
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M && ((mask >> t) & 1u)) {
                        const int s = is_sh ? top_k : d_dedup[128 + u * 6 + t];
                        const float w = is_sh ? sm.base.ew[t] : d_topk_w[t * top_k + s];
                        const pv_f16x2_t* xh = d_inter_h2 + static_cast<size_t>(t * slots + s) * inter2;
                        float d = (pv_dot16_fp8_u4(qa, xh + ((u0 + 0) << 3), sm.base.fp8_h16) +
                                   pv_dot16_fp8_u4(qb, xh + ((u0 + 1) << 3), sm.base.fp8_h16)) * ms;
                        if (lpr == 16) d += __shfl_down(d, 8, 32);
                        d += __shfl_down(d, 4, 32); d += __shfl_down(d, 2, 32); d += __shfl_down(d, 1, 32);
                        tot_out[t] = fmaf(d * ss, w, tot_out[t]);
                    }
                }
            } else if constexpr (USE_VQ) {
                // TRUE 1x-weight-load VQ dedup across ALL sharing tokens t in mask!
                size_t x_off[PV_MAX_K];
                float  w_tok[PV_MAX_K];
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) {
                    if (t < M && ((mask >> t) & 1u)) {
                        const int s = d_dedup[128 + u * 6 + t];
                        x_off[t] = static_cast<size_t>(t * slots + s) * inter2;
                        w_tok[t] = d_topk_w[t * top_k + s];
                    } else {
                        x_off[t] = 0;
                        w_tok[t] = 0.0f;
                    }
                }
                for (int sr = 0; sr < rpw; ++sr) {
                    const int rr = row_base + sr;
                    if (rr < hidden_size) {
                        float tmp[PV_MAX_K];
                        pv_vq_row_dot_masked(d_inter_h2, x_off, pay, rr, hidden_size, local_inter, ec, mask, M,
                                             sm.cb4_lo, sm.cb4_hi, sm.cb4p_lo, sm.cb4p_hi, sm.cb2, lane, tmp);
                        #pragma unroll
                        for (int t = 0; t < PV_MAX_K; ++t) {
                            if (t < M && ((mask >> t) & 1u)) {
                                float val = __shfl(tmp[t], 0, 32);
                                if (row_sub == sr && rlane == 0) tot_out[t] = fmaf(val, w_tok[t], tot_out[t]);
                            }
                        }
                    }
                }
            }
        }
        if (rlane == 0 && row < hidden_size) {
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M) d_block_out[static_cast<size_t>(t) * hidden_size + row] = tot_out[t];
            }
        }
    }
}

// Batched PLE Layer 1 with Zero-Copy Rollback + Snapshot Save!
__device__ __forceinline__ void ver_stage_ple_layer1(
    const PersistentDecodeArgs* args, const PersistentLayerDesc& lw,
    int M, int restore_slot, PvSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H = args->hidden_size;
    const int HC = args->hc_count;
    const int H_HC = HC * H;

    // 1. Dequant M * 16 PLE rows -> d_ple_emb[M * 2048]
    const int total_rows = M * 16;
    {
        uint64_t* s_cb64 = reinterpret_cast<uint64_t*>(sm.u.f32);
        __half2*  s_cb2  = reinterpret_cast<__half2*>(sm.u.f32);
        if (args->ple_codec == Codec::ROQ_NG2 && args->cb_4d)          s_cb64[tid] = reinterpret_cast<const uint64_t*>(args->cb_4d)[tid];
        else if (args->ple_codec == Codec::ROQ_NG3 && args->cb_4d_pos) s_cb64[tid] = reinterpret_cast<const uint64_t*>(args->cb_4d_pos)[tid];
        else if (args->ple_codec == Codec::ROQ_NG4 && args->cb_2d)     s_cb2[tid]  = reinterpret_cast<const __half2*>(args->cb_2d)[tid];
        __syncthreads();
        for (int row_id = bid * 8 + wid; row_id < total_rows; row_id += G * 8) {
            float v[4];
            if (args->ple_codec == Codec::ROQ_NG2) {
                const BlockNG2* blk = reinterpret_cast<const BlockNG2*>(args->ple_staging + static_cast<size_t>(row_id) * sizeof(BlockNG2));
                __half hs; memcpy(&hs, &blk->scale_fp16, 2); float sc = __half2float(hs);
                uint64_t raw = s_cb64[blk->idx[lane]];
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                __half2 h0, h1; memcpy(&h0,&lo,4); memcpy(&h1,&hi,4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                v[0]=f0.x*sc; v[1]=f0.y*sc; v[2]=f1.x*sc; v[3]=f1.y*sc;
                pv_fwht128_inv_v4(v, lane, args->ple_seed);
            } else if (args->ple_codec == Codec::ROQ_NG3) {
                const BlockNG3* blk = reinterpret_cast<const BlockNG3*>(args->ple_staging + static_cast<size_t>(row_id) * sizeof(BlockNG3));
                __half hs; memcpy(&hs, &blk->scale_fp16, 2); float sc = __half2float(hs);
                uint64_t raw = s_cb64[blk->idx[lane]];
                uint32_t s4 = (blk->signs[lane >> 3] >> ((lane & 7) << 2)) & 0xFu;
                raw ^= ((uint64_t)(s4&1u)<<15) | ((uint64_t)((s4>>1)&1u)<<31) |
                       ((uint64_t)((s4>>2)&1u)<<47) | ((uint64_t)((s4>>3)&1u)<<63);
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                __half2 h0, h1; memcpy(&h0,&lo,4); memcpy(&h1,&hi,4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                v[0]=f0.x*sc; v[1]=f0.y*sc; v[2]=f1.x*sc; v[3]=f1.y*sc;
                pv_fwht128_inv_v4(v, lane, args->ple_seed);
            } else if (args->ple_codec == Codec::ROQ_NG4) {
                const BlockNG4* blk = reinterpret_cast<const BlockNG4*>(args->ple_staging + static_cast<size_t>(row_id) * sizeof(BlockNG4));
                __half hs; memcpy(&hs, &blk->scale_fp16, 2); float sc = __half2float(hs);
                float2 f0 = __half22float2(s_cb2[blk->idx[lane * 2 + 0]]);
                float2 f1 = __half22float2(s_cb2[blk->idx[lane * 2 + 1]]);
                v[0]=f0.x*sc; v[1]=f0.y*sc; v[2]=f1.x*sc; v[3]=f1.y*sc;
                pv_fwht128_inv_v4(v, lane, args->ple_seed);
            } else {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(args->ple_staging + static_cast<size_t>(row_id) * 256);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = pv_bf16_to_f32(sp[lane * 4 + i]);
            }
            *reinterpret_cast<float4*>(args->d_ple_emb + static_cast<size_t>(row_id) * 128 + (lane << 2)) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    pv_grid_barrier(bar, sense, G);

    // 2. Fused 1x-weight-load ple_key_proj + ple_val_proj across M tokens!
    pv_load_batch_x_to_sh2(args->d_ple_emb, sm.u.xh2, M, H, tid, lw.ple_key_seed);
    __syncthreads();
    const int Nk = H_HC, Nv = H;
    for (int gr = bid * 8 + wid; gr < Nk + Nv; gr += G * 8) {
        float vals[PV_MAX_K];
        if (gr < Nk) {
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.ple_key_ptr, gr, Nk, H, M, lw.ple_key_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) if (t < M) args->d_ple_k[static_cast<size_t>(t) * Nk + gr] = vals[t];
            }
        } else {
            int r = gr - Nk;
            pv_wave32_soa_dot_batch(sm.u.xh2, lw.ple_val_ptr, r, Nv, H, M, lw.ple_val_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < PV_MAX_K; ++t) if (t < M) args->d_ple_v[static_cast<size_t>(t) * Nv + r] = vals[t];
            }
        }
    }
    pv_grid_barrier(bar, sense, G);

    // 3. PLE gate across M * HC branches in parallel!
    if (bid < M * HC) {
        const int t = bid / HC;
        const int c = bid % HC;
        const size_t c_base = static_cast<size_t>(c) * H;
        const size_t tc_base = static_cast<size_t>(t) * H_HC + c_base;
        const float* wk = lw.d_ple_norm_k + c_base;
        const float* wq = lw.d_ple_norm_q + c_base;
        const float* wc = lw.d_ple_norm_c + c_base;
        const float* pv_t = args->d_ple_v + static_cast<size_t>(t) * H;
        float ksq = 0.0f, qsq = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float kv = args->d_ple_k[tc_base + d], qv = args->d_hyper[tc_base + d];
            ksq = fmaf(kv, kv, ksq); qsq = fmaf(qv, qv, qsq);
        }
        ksq = pv_wave32_sum(ksq); qsq = pv_wave32_sum(qsq);
        if (lane == 0) { sm.u.f32[wid] = ksq; sm.u.f32[8 + wid] = qsq; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0, tq = 0;
            for (int i = 0; i < 8; ++i) { tk += sm.u.f32[i]; tq += sm.u.f32[8 + i]; }
            sm.red[0] = rsqrtf(tk / static_cast<float>(H) + args->rms_eps);
            sm.red[1] = rsqrtf(tq / static_cast<float>(H) + args->rms_eps);
        }
        __syncthreads();
        const float inv_k = sm.red[0], inv_q = sm.red[1];
        float dot = 0.0f, vsq = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float kn = args->d_ple_k[tc_base + d] * inv_k * (1.0f + wk[d]);
            float qn = args->d_hyper[tc_base + d] * inv_q * (1.0f + wq[d]);
            dot = fmaf(kn, qn, dot);
            float vv = pv_t[d];
            vsq = fmaf(vv, vv, vsq);
        }
        dot = pv_wave32_sum(dot); vsq = pv_wave32_sum(vsq);
        if (lane == 0) { sm.u.f32[wid] = dot; sm.u.f32[8 + wid] = vsq; }
        __syncthreads();
        if (tid == 0) {
            float td = 0, tv = 0;
            for (int i = 0; i < 8; ++i) { td += sm.u.f32[i]; tv += sm.u.f32[8 + i]; }
            float g = td * rsqrtf(static_cast<float>(H));
            float ss = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g < 0.0f ? -1.0f : (g > 0.0f ? 1.0f : 0.0f));
            float sig = 1.0f / (1.0f + __expf(-ss));
            sm.red[0] = sig;
            sm.red[1] = rsqrtf((tv * sig * sig) / static_cast<float>(H) + args->rms_eps);
        }
        __syncthreads();
        const float sig = sm.red[0], inv_gv = sm.red[1];
        for (int d = tid; d < H; d += 256) {
            float gv = sig * pv_t[d];
            args->d_ple_gv[tc_base + d] = gv;
            args->d_ple_gn[tc_base + d] = gv * inv_gv * (1.0f + wc[d]);
        }
    }
    pv_grid_barrier(bar, sense, G);

    // 4. Dilated depthwise conv1d + zero-copy rollback + snapshot save across M tokens!
    const size_t ple_stride = static_cast<size_t>(H_HC) * 9;
    for (int ch = bid * 256 + tid; ch < H_HC; ch += G * 256) {
        const float* cs_in = (restore_slot >= 0 && lw.d_ple_conv_snaps)
                                 ? (lw.d_ple_conv_snaps + static_cast<size_t>(restore_slot) * ple_stride + ch * 9)
                                 : (lw.d_ple_conv_st + ch * 9);
        const float* cw = lw.d_ple_conv_w + ch * 4;
        float r0=cs_in[0], r1=cs_in[1], r2=cs_in[2], r3=cs_in[3], r4=cs_in[4],
              r5=cs_in[5], r6=cs_in[6], r7=cs_in[7], r8=cs_in[8];
        for (int t = 0; t < M; ++t) {
            const size_t idx = static_cast<size_t>(t) * H_HC + ch;
            float r9 = args->d_ple_gn[idx];
            float acc = fmaf(r0, cw[0], fmaf(r3, cw[1], fmaf(r6, cw[2], r9 * cw[3])));
            args->d_hyper[idx] += args->d_ple_gv[idx] + pv_silu(acc);
            r0=r1; r1=r2; r2=r3; r3=r4; r4=r5; r5=r6; r6=r7; r7=r8; r8=r9;
            if (lw.d_ple_conv_snaps && t + 1 < M) {
                float* sn = lw.d_ple_conv_snaps + static_cast<size_t>(t) * ple_stride + ch * 9;
                sn[0]=r0; sn[1]=r1; sn[2]=r2; sn[3]=r3; sn[4]=r4; sn[5]=r5; sn[6]=r6; sn[7]=r7; sn[8]=r8;
            }
        }
        float* cs_out = lw.d_ple_conv_st + ch * 9;
        cs_out[0]=r0; cs_out[1]=r1; cs_out[2]=r2; cs_out[3]=r3; cs_out[4]=r4;
        cs_out[5]=r5; cs_out[6]=r6; cs_out[7]=r7; cs_out[8]=r8;
    }
}

// 1x-Weight-Load Fused lm_head + Zero-VRAM-Write Argmax across ALL M tokens!
__device__ __forceinline__ void ver_stage_lm_head_argmax(
    const float* d_mixed, const void* lm_ptr, Codec lm_codec, uint32_t lm_seed,
    int M, int local_vocab, int K_in,
    float* d_argmax_vals, int32_t* d_argmax_idx, float* d_out_val, int32_t* d_out_idx,
    PvSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    pv_load_batch_x_to_sh2(d_mixed, sm.u.xh2, M, K_in, tid, lm_seed);
    __syncthreads();

    float best_v[PV_MAX_K];
    int32_t best_i[PV_MAX_K];
    #pragma unroll
    for (int t = 0; t < PV_MAX_K; ++t) { best_v[t] = -FLT_MAX; best_i[t] = 0; }

    for (int row = bid * 8 + wid; row < local_vocab; row += G * 8) {
        float vals[PV_MAX_K];
        pv_wave32_soa_dot_batch(sm.u.xh2, lm_ptr, row, local_vocab, K_in, M, lm_codec, lane, sm.nf4_lut, sm.fp8_h16, vals);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < PV_MAX_K; ++t) {
                if (t < M && vals[t] > best_v[t]) { best_v[t] = vals[t]; best_i[t] = row; }
            }
        }
    }
    __syncthreads();

    float* s_bv   = sm.u.f32;
    int32_t* s_bi = reinterpret_cast<int32_t*>(sm.u.f32 + 64);
    #pragma unroll
    for (int t = 0; t < PV_MAX_K; ++t) {
        if (t < M && lane == 0) { s_bv[t * 8 + wid] = best_v[t]; s_bi[t * 8 + wid] = best_i[t]; }
    }
    __syncthreads();
    if (tid < M) {
        float bv = s_bv[tid * 8 + 0]; int32_t bi = s_bi[tid * 8 + 0];
        for (int i = 1; i < 8; ++i) {
            if (s_bv[tid * 8 + i] > bv) { bv = s_bv[tid * 8 + i]; bi = s_bi[tid * 8 + i]; }
        }
        d_argmax_vals[tid * G + bid] = bv;
        d_argmax_idx[tid * G + bid]  = bi;
    }
    pv_grid_barrier(bar, sense, G);

    // Blocks 0..M-1 reduce G block argmaxes in parallel!
    if (bid < M) {
        const int t = bid;
        float cv = (tid < G) ? d_argmax_vals[t * G + tid] : -FLT_MAX;
        int32_t ci = (tid < G) ? d_argmax_idx[t * G + tid] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(cv, off, 32);
            int32_t pi = __shfl_down(ci, off, 32);
            if (pv > cv) { cv = pv; ci = pi; }
        }
        if (lane == 0) { sm.red[wid] = cv; s_bi[wid] = ci; }
        __syncthreads();
        if (tid == 0) {
            float bv = sm.red[0]; int32_t bi = s_bi[0];
            for (int i = 1; i < 8; ++i) if (sm.red[i] > bv) { bv = sm.red[i]; bi = s_bi[i]; }
            d_out_val[t] = bv;
            d_out_idx[t] = bi;
        }
    }
}

// ============================================================================
// MAIN PERSISTENT COOPERATIVE M=K VERIFY MEGA-KERNEL (1 LAUNCH / K TOKENS!)
// ============================================================================
template <bool USE_VQ, bool KV_FAST_FP8>
__global__ __launch_bounds__(256, 4)
void roq_persistent_verify_kernel(const PersistentDecodeArgs* __restrict__ args) {
    __shared__ PvSmem<USE_VQ> sm;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int G   = gridDim.x;

    sm.base.nf4_lut[tid] = pv_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                                      static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    {
        _Float16 h = static_cast<_Float16>(pv_fp8_to_f32(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &h, 2);
        sm.base.fp8_h16[tid] = bits;
    }
    if constexpr (USE_VQ) {
        if (args->cb_4d) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(args->cb_4d);
            sm.cb4_lo[tid] = p[tid * 2 + 0]; sm.cb4_hi[tid] = p[tid * 2 + 1];
        }
        if (args->cb_4d_pos) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(args->cb_4d_pos);
            sm.cb4p_lo[tid] = p[tid * 2 + 0]; sm.cb4p_hi[tid] = p[tid * 2 + 1];
        }
        if (args->cb_2d) sm.cb2[tid] = reinterpret_cast<const pv_f16x2_t*>(args->cb_2d)[tid];
    }
    __syncthreads();

    uint32_t* bar = args->d_grid_bar;
    uint32_t sense = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    uint32_t p2p_seq = (args->tp_size == 2 && args->p2p_seq_dev) ? args->p2p_seq_dev[0] : 0u;

    const int cur_pos      = args->d_pos[0];
    const int M            = args->d_pos[1];
    const int restore_slot = args->d_pos[2];
    const int H = args->hidden_size;
    const int HC = args->hc_count;
    const int H_HC = HC * H;
    const int num_layers = args->num_layers;

    uint64_t* prof = (bid == 0 && tid == 0) ? args->d_prof_ns : nullptr;
    uint64_t t0 = 0, t1 = 0;
    auto prof_tick = [&](int slot) {
        if (prof) { t1 = static_cast<uint64_t>(wall_clock64()); prof[slot] += (t1 - t0); t0 = t1; }
    };
    if (prof) { for (int i = 0; i < 16; ++i) prof[i] = 0; t0 = static_cast<uint64_t>(wall_clock64()); }

    // 1. Embed M candidate tokens -> d_hyper[M, 8192]
    ver_stage_embed(args->embed_ptr, args->embed_codec, args->embed_seed, args->full_vocab,
                    args->d_tok_id, M, args->d_hyper, H, HC, bid, G);
    pv_grid_barrier(bar, sense, G);
    prof_tick(0);

    bool next_hc_prefused = false;

    // 2. All 40 layers with 1x dense weight reuse + expert-dedup MoE + zero-copy rollback!
    for (int l = 0; l < num_layers; ++l) {
        const PersistentLayerDesc& lw = args->layers[l];

        if (lw.has_ple) {
            next_hc_prefused = false;
            ver_stage_ple_layer1(args, lw, M, restore_slot, sm.base, bid, G, bar, sense);
            pv_grid_barrier(bar, sense, G);
            prof_tick(1);
        }

        if (!next_hc_prefused) {
            ver_stage_hc_inject_norm_fwht(args->d_hyper, nullptr, nullptr, lw.attn_hc.d_hc_norm,
                                          args->d_hyper_norm, args->d_rot, M, HC, H, args->rms_eps,
                                          lw.attn_hc.down_seed, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);
        }
        next_hc_prefused = false;

        ver_stage_hc_down_inject(lw.attn_hc, args->d_rot, args->d_hyper_norm,
                                 args->d_hc_down, args->d_hc_inj_w, M, H_HC, HC, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_hc_up_mix(lw.attn_hc, args->d_hc_down, args->d_hyper_norm,
                            args->d_mixed, M, HC, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        prof_tick(2);

        if (!lw.is_full_attn) {
            ver_stage_gdn_qkvzab(lw, args->d_mixed, args->d_qkv_conv, args->d_z, args->d_a, args->d_b,
                                 M, H, restore_slot, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);
            prof_tick(3);

            ver_stage_gdn_recurrence(lw, args->d_qkv_conv, args->d_a, args->d_b, args->d_z, args->d_attn_out,
                                     M, args->local_kh, args->local_vh, args->rms_eps, restore_slot,
                                     sm.base, bid, G, bar, sense);
            pv_grid_barrier(bar, sense, G);
            prof_tick(4);

            ver_stage_soa_gemv(args->d_attn_out, lw.gdn_out_ptr, lw.gdn_out_codec, 0u,
                               args->d_block_out, M, H, lw.gdn_out_cols, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);
            prof_tick(5);
        } else {
            ver_stage_soa_gemv(args->d_mixed, lw.idx_qk_ptr, lw.idx_qk_codec, lw.idx_qk_seed,
                               args->d_idx_qk, M, 640, H, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);

            ver_stage_qsa_qkv_and_indexer(lw, args->d_mixed, args->d_idx_qk,
                                          args->d_qsa_q, args->d_qsa_gate, args->d_qsa_k, args->d_qsa_v,
                                          args->d_idx_sel, args->d_idx_nsel,
                                          cur_pos, M, H, args->local_qh, args->head_dim,
                                          args->idx_compress, args->idx_topk, args->rotary_dim,
                                          args->rope_theta, args->rms_eps, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);

            ver_stage_qsa_rope_kv_append<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_k, args->d_qsa_v,
                                                      args->kv_codec, args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                                      cur_pos, M, args->mrope_delta, args->local_qh, args->local_kvh,
                                                      args->head_dim, args->rotary_dim, args->rope_theta, args->rms_eps,
                                                      sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);

            ver_stage_qsa_attention<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_gate,
                                                 args->d_idx_sel, args->d_idx_nsel, args->d_attn_out,
                                                 args->kv_codec, args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                                 cur_pos, M, args->local_qh, args->local_kvh, args->head_dim,
                                                 args->idx_compress, args->idx_topk, args->idx_budget, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);

            ver_stage_soa_gemv(args->d_attn_out, lw.qsa_o_ptr, lw.qsa_o_codec, 0u,
                               args->d_block_out, M, H, lw.qsa_o_cols, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);
            prof_tick(6);
        }

        if (args->tp_size == 2) {
            ver_stage_p2p_and_hc_inject(args->d_block_out, args->d_hyper, args->d_hc_inj_w,
                                        lw.mlp_hc.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                        M, HC, H, args->rms_eps, lw.mlp_hc.down_seed,
                                        args->p2p_wbuf, args->p2p_rbuf,
                                        args->p2p_peer_flag, args->p2p_local_flag, p2p_seq,
                                        args->p2p_slot_stride, sm.base, bid);
        } else {
            ver_stage_hc_inject_norm_fwht(args->d_hyper, args->d_block_out, args->d_hc_inj_w,
                                          lw.mlp_hc.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                          M, HC, H, args->rms_eps, lw.mlp_hc.down_seed, sm.base, bid, G);
        }
        pv_grid_barrier(bar, sense, G);
        prof_tick(7);

        ver_stage_hc_down_inject(lw.mlp_hc, args->d_rot, args->d_hyper_norm,
                                 args->d_hc_down, args->d_hc_inj_w, M, H_HC, HC, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_hc_up_mix(lw.mlp_hc, args->d_hc_down, args->d_hyper_norm,
                            args->d_mixed, M, HC, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        prof_tick(2);

        ver_stage_moe_router_and_dedup(lw, args->d_mixed, args->d_rlogits, args->d_topk_ids, args->d_topk_w,
                                       args->d_shared_gate, args->d_rot, args->d_dedup,
                                       M, H, args->num_experts, args->top_k, sm.base, bid, G, bar, sense);
        pv_grid_barrier(bar, sense, G);
        prof_tick(8);

        ver_stage_moe_gate_up_dedup<USE_VQ>(lw, args->d_rot, args->d_mixed, args->d_dedup, args->d_moe_inter,
                                            M, H, args->local_inter, args->top_k, sm, bid, G);
        pv_grid_barrier(bar, sense, G);
        prof_tick(9);

        ver_stage_moe_down_dedup<USE_VQ>(lw, args->d_moe_inter, reinterpret_cast<pv_f16x2_t*>(args->d_qkv),
                                         args->d_dedup, args->d_topk_w, args->d_shared_gate,
                                         args->d_block_out, M, H, args->local_inter, args->top_k,
                                         sm, bid, G, bar, sense);
        pv_grid_barrier(bar, sense, G);
        prof_tick(10);

        const PersistentHCDesc* next_hc = nullptr;
        if (l + 1 < num_layers) {
            if (!args->layers[l + 1].has_ple) next_hc = &args->layers[l + 1].attn_hc;
        } else {
            next_hc = &args->final_mixer;
        }
        next_hc_prefused = (next_hc != nullptr);

        if (args->tp_size == 2) {
            ver_stage_p2p_and_hc_inject(args->d_block_out, args->d_hyper, args->d_hc_inj_w,
                                        next_hc ? next_hc->d_hc_norm : nullptr,
                                        args->d_hyper_norm, args->d_rot,
                                        M, HC, H, args->rms_eps, next_hc ? next_hc->down_seed : 0u,
                                        args->p2p_wbuf, args->p2p_rbuf,
                                        args->p2p_peer_flag, args->p2p_local_flag, p2p_seq,
                                        args->p2p_slot_stride, sm.base, bid);
        } else {
            if (next_hc != nullptr) {
                ver_stage_hc_inject_norm_fwht(args->d_hyper, args->d_block_out, args->d_hc_inj_w,
                                              next_hc->d_hc_norm, args->d_hyper_norm, args->d_rot,
                                              M, HC, H, args->rms_eps, next_hc->down_seed, sm.base, bid, G);
            } else {
                const int tot_el = M * H_HC;
                for (int idx = bid * 256 + tid; idx < tot_el; idx += G * 256) {
                    int t = idx / H_HC;
                    int rem = idx % H_HC;
                    int c = rem / H;
                    int d = rem % H;
                    args->d_hyper[idx] = fmaf(args->d_block_out[t * H + d], args->d_hc_inj_w[t * HC + c], args->d_hyper[idx]);
                }
            }
        }
        pv_grid_barrier(bar, sense, G);
        prof_tick(7);
    }

    // 3. Save ALL M pre-mixer 4-branch hidden states [M, 8192] for MTP drafter!
    if (args->d_last_hidden != nullptr) {
        const int tot4 = (M * H_HC) >> 2;
        for (int i = bid * 256 + tid; i < tot4; i += G * 256) {
            reinterpret_cast<float4*>(args->d_last_hidden)[i] = reinterpret_cast<const float4*>(args->d_hyper)[i];
        }
    }

    // 4. Final Mixer (1x weight load!) + Fused lm_head & Argmax (1x weight load, ZERO d_logits write!)
    ver_stage_hc_down_inject(args->final_mixer, args->d_rot, args->d_hyper_norm,
                             args->d_hc_down, nullptr, M, H_HC, HC, sm.base, bid, G);
    pv_grid_barrier(bar, sense, G);

    ver_stage_hc_up_mix(args->final_mixer, args->d_hc_down, args->d_hyper_norm,
                        args->d_mixed, M, HC, H, sm.base, bid, G);
    pv_grid_barrier(bar, sense, G);
    prof_tick(2);

    ver_stage_lm_head_argmax(args->d_mixed, args->lm_head_ptr, args->lm_head_codec, args->lm_head_seed,
                             M, args->local_vocab, H, args->d_argmax_vals, args->d_argmax_idx,
                             args->d_out_val, args->d_out_idx, sm.base, bid, G, bar, sense);
    prof_tick(11);

    pv_grid_barrier(bar, sense, G);
    if (bid == 0 && tid == 0) {
        __hip_atomic_store(bar + 1, sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (args->tp_size == 2 && args->p2p_seq_dev) *args->p2p_seq_dev = p2p_seq;
    }
}

// ============================================================================
// 1-LAUNCH CHAINED MTP DRAFTER MEGA-KERNEL (Inline KV Refresh + K-1 Drafts + P2P Argmax!)
// ============================================================================
template <bool USE_VQ, bool KV_FAST_FP8>
__global__ __launch_bounds__(256, 4)
void roq_persistent_mtp_chain_kernel(const PersistentMtpArgs* __restrict__ args) {
    __shared__ PvSmem<USE_VQ> sm;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const int G   = gridDim.x;

    sm.base.nf4_lut[tid] = pv_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                                      static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    {
        _Float16 h = static_cast<_Float16>(pv_fp8_to_f32(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &h, 2);
        sm.base.fp8_h16[tid] = bits;
    }
    if constexpr (USE_VQ) {
        if (args->cb_4d) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(args->cb_4d);
            sm.cb4_lo[tid] = p[tid * 2 + 0]; sm.cb4_hi[tid] = p[tid * 2 + 1];
        }
        if (args->cb_4d_pos) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(args->cb_4d_pos);
            sm.cb4p_lo[tid] = p[tid * 2 + 0]; sm.cb4p_hi[tid] = p[tid * 2 + 1];
        }
        if (args->cb_2d) sm.cb2[tid] = reinterpret_cast<const pv_f16x2_t*>(args->cb_2d)[tid];
    }
    __syncthreads();

    uint32_t* bar = args->d_grid_bar;
    uint32_t sense = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    uint32_t p2p_seq = (args->tp_size == 2 && args->p2p_seq_dev) ? args->p2p_seq_dev[0] : 0u;

    const int draft_pos0    = args->d_pos[0];
    const int draft_steps   = args->d_pos[1];
    const int refresh_count = args->d_pos[2];
    const int refresh_pos0  = args->d_pos[3];
    const int H = args->hidden_size;
    const int HC = args->hc_count;
    const int H_HC = HC * H;
    const PersistentLayerDesc& lw = args->layer0;

    // --- PHASE 1: Fast Inline mtp_kv Refresh (ONLY K & V append — skips Q/Attn/O/MoE/lm_head! ~60 us!) ---
    if (refresh_count > 0) {
        // Embed accepted tokens d_tok_id[1..refresh_count] -> d_ple_v[refresh_count, H]
        ver_stage_embed(args->embed_ptr, args->embed_codec, args->embed_seed, args->full_vocab,
                        args->d_tok_id + 1, refresh_count, args->d_ple_v, H, 1, bid, G);
        pv_grid_barrier(bar, sense, G);

        // RMSNorm(emb) + Grouped RMSNorm(d_last_hidden[0..refresh_count-1]) IN PARALLEL!
        if (bid < refresh_count) {
            const int t = bid;
            const float* x = args->d_ple_v + static_cast<size_t>(t) * H;
            float* o = args->d_ple_emb + static_cast<size_t>(t) * H;
            float sq = 0.0f;
            for (int i = tid; i < H; i += 256) { float v = x[i]; sq = fmaf(v, v, sq); }
            sq = pv_wave32_sum(sq);
            if (lane == 0) sm.base.red[wid] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = sm.base.red[0]+sm.base.red[1]+sm.base.red[2]+sm.base.red[3]+
                            sm.base.red[4]+sm.base.red[5]+sm.base.red[6]+sm.base.red[7];
                sm.base.red[0] = rsqrtf(tot / static_cast<float>(H) + args->rms_eps);
            }
            __syncthreads();
            float inv = sm.base.red[0];
            for (int i = tid; i < H; i += 256) o[i] = x[i] * inv * (1.0f + args->d_pre_norm_emb[i]);
        } else if (bid < refresh_count + refresh_count * HC) {
            const int task = bid - refresh_count;
            const int t = task / HC;
            const int c = task % HC;
            const float* x = args->d_last_hidden + static_cast<size_t>(t) * H_HC + static_cast<size_t>(c) * H;
            float* o = args->d_hyper_norm + static_cast<size_t>(t) * H_HC + static_cast<size_t>(c) * H;
            float sq = 0.0f;
            for (int i = tid; i < H; i += 256) { float v = x[i]; sq = fmaf(v, v, sq); }
            sq = pv_wave32_sum(sq);
            if (lane == 0) sm.base.red[wid] = sq;
            __syncthreads();
            if (tid == 0) {
                float tot = sm.base.red[0]+sm.base.red[1]+sm.base.red[2]+sm.base.red[3]+
                            sm.base.red[4]+sm.base.red[5]+sm.base.red[6]+sm.base.red[7];
                sm.base.red[0] = rsqrtf(tot / static_cast<float>(H) + args->rms_eps);
            }
            __syncthreads();
            float inv = sm.base.red[0];
            const float* wh = args->d_pre_norm_hid + static_cast<size_t>(c) * H;
            for (int i = tid; i < H; i += 256) o[i] = x[i] * inv * (1.0f + wh[i]);
        }
        pv_grid_barrier(bar, sense, G);

        ver_stage_soa_gemv(args->d_ple_emb, args->fc_emb_ptr, args->fc_emb_codec, args->fc_emb_seed,
                           args->d_ple_v, refresh_count, H, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        for (int rt = 0; rt < refresh_count; ++rt) {
            ver_stage_soa_gemv(args->d_hyper_norm + static_cast<size_t>(rt) * H_HC,
                               args->fc_hid_ptr, args->fc_hid_codec, args->fc_hid_seed,
                               args->d_hyper + static_cast<size_t>(rt) * H_HC, HC, H, H, sm.base, bid, G);
            pv_grid_barrier(bar, sense, G);
        }
        const int tot_el = refresh_count * H_HC;
        for (int idx = bid * 256 + tid; idx < tot_el; idx += G * 256) {
            int rt = idx / H_HC;
            int d = idx % H;
            args->d_hyper[idx] += args->d_ple_v[rt * H + d];
        }
        pv_grid_barrier(bar, sense, G);

        // attn_hc -> d_mixed[refresh_count, H]
        ver_stage_hc_inject_norm_fwht(args->d_hyper, nullptr, nullptr, lw.attn_hc.d_hc_norm,
                                      args->d_hyper_norm, args->d_rot, refresh_count, HC, H, args->rms_eps,
                                      lw.attn_hc.down_seed, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        ver_stage_hc_down_inject(lw.attn_hc, args->d_rot, args->d_hyper_norm,
                                 args->d_hc_down, nullptr, refresh_count, H_HC, HC, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        ver_stage_hc_up_mix(lw.attn_hc, args->d_hc_down, args->d_hyper_norm,
                            args->d_mixed, refresh_count, HC, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        // Compute ONLY K and V projections -> append to mtp_kv[refresh_pos0 .. refresh_pos0 + refresh_count - 1]!
        pv_load_batch_x_to_sh2(args->d_mixed, sm.base.u.xh2, refresh_count, H, tid, lw.qsa_q_seed);
        __syncthreads();
        const int Nk = lw.qsa_k_rows, Nv = lw.qsa_v_rows;
        for (int gr = bid * 8 + wid; gr < Nk + Nv; gr += G * 8) {
            float vals[PV_MAX_K];
            if (gr < Nk) {
                pv_wave32_soa_dot_batch(sm.base.u.xh2, lw.qsa_k_ptr, gr, Nk, H, refresh_count, lw.qsa_k_codec, lane, sm.base.nf4_lut, sm.base.fp8_h16, vals);
                if (lane == 0) for (int t = 0; t < refresh_count; ++t) args->d_qsa_k[t * Nk + gr] = vals[t];
            } else {
                int r = gr - Nk;
                pv_wave32_soa_dot_batch(sm.base.u.xh2, lw.qsa_v_ptr, r, Nv, H, refresh_count, lw.qsa_v_codec, lane, sm.base.nf4_lut, sm.base.fp8_h16, vals);
                if (lane == 0) for (int t = 0; t < refresh_count; ++t) args->d_qsa_v[t * Nv + r] = vals[t];
            }
        }
        pv_grid_barrier(bar, sense, G);

        ver_stage_qsa_rope_kv_append<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_k, args->d_qsa_v,
                                                  args->kv_codec, args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                                  refresh_pos0, refresh_count, 0, args->local_qh, args->local_kvh,
                                                  args->head_dim, args->rotary_dim, args->rope_theta, args->rms_eps,
                                                  sm.base, bid, G);
        // Shift d_last_hidden[refresh_count] -> d_last_hidden[0] in parallel!
        for (int i = bid * 256 + tid; i < (H_HC >> 2); i += G * 256) {
            reinterpret_cast<float4*>(args->d_last_hidden)[i] =
                reinterpret_cast<const float4*>(args->d_last_hidden + static_cast<size_t>(refresh_count) * H_HC)[i];
        }
        pv_grid_barrier(bar, sense, G);
    }

    // --- PHASE 2: ALL draft_steps (1..4) Chained Drafts Inside ONE Launch (with inline P2P Argmax!) ---
    int32_t cur_tok = args->d_tok_id[0];

    for (int step = 0; step < draft_steps; ++step) {
        const int cur_pos = draft_pos0 + step;

        // 1. Embed cur_tok -> d_ple_v[H]
        {
            int32_t t_arr = cur_tok;
            ver_stage_embed(args->embed_ptr, args->embed_codec, args->embed_seed, args->full_vocab,
                            &t_arr, 1, args->d_ple_v, H, 1, bid, G);
        }
        pv_grid_barrier(bar, sense, G);

        // 2. RMSNorm(emb) on block 0 + Grouped RMSNorm(d_last_hidden[0]) on blocks 1..4
        if (bid == 0) {
            float sq = 0.0f;
            for (int i = tid; i < H; i += 256) { float v = args->d_ple_v[i]; sq = fmaf(v, v, sq); }
            sq = pv_wave32_sum(sq);
            if (lane == 0) sm.base.red[wid] = sq;
            __syncthreads();
            if (tid == 0) {
                float t = sm.base.red[0]+sm.base.red[1]+sm.base.red[2]+sm.base.red[3]+
                          sm.base.red[4]+sm.base.red[5]+sm.base.red[6]+sm.base.red[7];
                sm.base.red[0] = rsqrtf(t / static_cast<float>(H) + args->rms_eps);
            }
            __syncthreads();
            float inv = sm.base.red[0];
            for (int i = tid; i < H; i += 256) args->d_ple_emb[i] = args->d_ple_v[i] * inv * (1.0f + args->d_pre_norm_emb[i]);
        } else if (bid <= HC) {
            const int c = bid - 1;
            const float* x = args->d_last_hidden + static_cast<size_t>(c) * H;
            float* o = args->d_hyper_norm + static_cast<size_t>(c) * H;
            float sq = 0.0f;
            for (int i = tid; i < H; i += 256) { float v = x[i]; sq = fmaf(v, v, sq); }
            sq = pv_wave32_sum(sq);
            if (lane == 0) sm.base.red[wid] = sq;
            __syncthreads();
            if (tid == 0) {
                float t = sm.base.red[0]+sm.base.red[1]+sm.base.red[2]+sm.base.red[3]+
                          sm.base.red[4]+sm.base.red[5]+sm.base.red[6]+sm.base.red[7];
                sm.base.red[0] = rsqrtf(t / static_cast<float>(H) + args->rms_eps);
            }
            __syncthreads();
            float inv = sm.base.red[0];
            const float* wh = args->d_pre_norm_hid + static_cast<size_t>(c) * H;
            for (int i = tid; i < H; i += 256) o[i] = x[i] * inv * (1.0f + wh[i]);
        }
        pv_grid_barrier(bar, sense, G);

        // 3. fc_emb (M=1) + fc_hid (M=4 in ONE 1x-weight-load pass!! 4x faster fc_hid!!)
        ver_stage_soa_gemv(args->d_ple_emb, args->fc_emb_ptr, args->fc_emb_codec, args->fc_emb_seed,
                           args->d_ple_v, 1, H, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_soa_gemv(args->d_hyper_norm, args->fc_hid_ptr, args->fc_hid_codec, args->fc_hid_seed,
                           args->d_hyper, HC, H, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        for (int idx = bid * 256 + tid; idx < H_HC; idx += G * 256) {
            args->d_hyper[idx] += args->d_ple_v[idx % H];
        }
        pv_grid_barrier(bar, sense, G);

        // 4. MTP Layer 0 (QSA + MoE)
        ver_stage_hc_inject_norm_fwht(args->d_hyper, nullptr, nullptr, lw.attn_hc.d_hc_norm,
                                      args->d_hyper_norm, args->d_rot, 1, HC, H, args->rms_eps,
                                      lw.attn_hc.down_seed, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        ver_stage_hc_down_inject(lw.attn_hc, args->d_rot, args->d_hyper_norm,
                                 args->d_hc_down, args->d_hc_inj_w, 1, H_HC, HC, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        ver_stage_hc_up_mix(lw.attn_hc, args->d_hc_down, args->d_hyper_norm,
                            args->d_mixed, 1, HC, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_qsa_qkv_and_indexer(lw, args->d_mixed, nullptr,
                                      args->d_qsa_q, args->d_qsa_gate, args->d_qsa_k, args->d_qsa_v,
                                      nullptr, nullptr, cur_pos, 1, H, args->local_qh, args->head_dim,
                                      4, 512, args->rotary_dim, args->rope_theta, args->rms_eps, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_qsa_rope_kv_append<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_k, args->d_qsa_v,
                                                  args->kv_codec, args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                                  cur_pos, 1, 0, args->local_qh, args->local_kvh,
                                                  args->head_dim, args->rotary_dim, args->rope_theta, args->rms_eps,
                                                  sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_qsa_attention<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_gate, nullptr, nullptr,
                                             args->d_attn_out, args->kv_codec,
                                             args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                             cur_pos, 1, args->local_qh, args->local_kvh, args->head_dim,
                                             4, 512, 10000000, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_soa_gemv(args->d_attn_out, lw.qsa_o_ptr, lw.qsa_o_codec, 0u,
                           args->d_block_out, 1, H, lw.qsa_o_cols, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        if (args->tp_size == 2) {
            ver_stage_p2p_and_hc_inject(args->d_block_out, args->d_hyper, args->d_hc_inj_w,
                                        lw.mlp_hc.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                        1, HC, H, args->rms_eps, lw.mlp_hc.down_seed,
                                        args->p2p_wbuf, args->p2p_rbuf,
                                        args->p2p_peer_flag, args->p2p_local_flag, p2p_seq,
                                        args->p2p_slot_stride, sm.base, bid);
        } else {
            ver_stage_hc_inject_norm_fwht(args->d_hyper, args->d_block_out, args->d_hc_inj_w,
                                          lw.mlp_hc.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                          1, HC, H, args->rms_eps, lw.mlp_hc.down_seed, sm.base, bid, G);
        }
        pv_grid_barrier(bar, sense, G);

        ver_stage_hc_down_inject(lw.mlp_hc, args->d_rot, args->d_hyper_norm,
                                 args->d_hc_down, args->d_hc_inj_w, 1, H_HC, HC, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        ver_stage_hc_up_mix(lw.mlp_hc, args->d_hc_down, args->d_hyper_norm,
                            args->d_mixed, 1, HC, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        // Reuse args->d_argmax_idx + 512 as tiny d_dedup scratch for MTP!
        int32_t* mtp_dedup = args->d_argmax_idx + 512;
        ver_stage_moe_router_and_dedup(lw, args->d_mixed, args->d_rlogits, args->d_topk_ids, args->d_topk_w,
                                       args->d_shared_gate, args->d_rot, mtp_dedup,
                                       1, H, args->num_experts, args->top_k, sm.base, bid, G, bar, sense);
        pv_grid_barrier(bar, sense, G);

        ver_stage_moe_gate_up_dedup<USE_VQ>(lw, args->d_rot, args->d_mixed, mtp_dedup, args->d_moe_inter,
                                            1, H, args->local_inter, args->top_k, sm, bid, G);
        pv_grid_barrier(bar, sense, G);

        ver_stage_moe_down_dedup<USE_VQ>(lw, args->d_moe_inter, reinterpret_cast<pv_f16x2_t*>(args->d_qkv),
                                         mtp_dedup, args->d_topk_w, args->d_shared_gate,
                                         args->d_block_out, 1, H, args->local_inter, args->top_k,
                                         sm, bid, G, bar, sense);
        pv_grid_barrier(bar, sense, G);

        if (args->tp_size == 2) {
            ver_stage_p2p_and_hc_inject(args->d_block_out, args->d_hyper, args->d_hc_inj_w,
                                        args->final_mixer.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                        1, HC, H, args->rms_eps, args->final_mixer.down_seed,
                                        args->p2p_wbuf, args->p2p_rbuf,
                                        args->p2p_peer_flag, args->p2p_local_flag, p2p_seq,
                                        args->p2p_slot_stride, sm.base, bid);
        } else {
            ver_stage_hc_inject_norm_fwht(args->d_hyper, args->d_block_out, args->d_hc_inj_w,
                                          args->final_mixer.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                          1, HC, H, args->rms_eps, args->final_mixer.down_seed, sm.base, bid, G);
        }
        pv_grid_barrier(bar, sense, G);

        // Save updated d_last_hidden[0] for next chained draft!
        if (step + 1 < draft_steps) {
            for (int i = bid * 256 + tid; i < (H_HC >> 2); i += G * 256) {
                reinterpret_cast<float4*>(args->d_last_hidden)[i] = reinterpret_cast<const float4*>(args->d_hyper)[i];
            }
        }

        ver_stage_hc_down_inject(args->final_mixer, args->d_rot, args->d_hyper_norm,
                                 args->d_hc_down, nullptr, 1, H_HC, HC, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);
        ver_stage_hc_up_mix(args->final_mixer, args->d_hc_down, args->d_hyper_norm,
                            args->d_mixed, 1, HC, H, sm.base, bid, G);
        pv_grid_barrier(bar, sense, G);

        // Local lm_head + argmax -> args->d_out_val[0], args->d_argmax_idx[0] (temp!)
        ver_stage_lm_head_argmax(args->d_mixed, args->lm_head_ptr, args->lm_head_codec, args->lm_head_seed,
                                 1, args->local_vocab, H, args->d_argmax_vals, args->d_argmax_idx,
                                 args->d_out_val, args->d_out_idx + step, sm.base, bid, G, bar, sense);
        pv_grid_barrier(bar, sense, G);

        // On TP=2: 8-byte inline P2P Argmax reduction (~3 us, ZERO host sync between drafts!)
        if (args->tp_size == 2) {
            p2p_seq += 1u;
            if (bid == 0 && tid == 0) {
                const float my_val = args->d_out_val[0];
                const int32_t my_gidx = args->vocab_offset + args->d_out_idx[step];
                const size_t off = static_cast<size_t>(p2p_seq & 1u) * args->p2p_slot_stride;
                float* w_f = args->p2p_wbuf + off;
                const float* r_f = args->p2p_rbuf + off;
                w_f[0] = my_val;
                *reinterpret_cast<int32_t*>(w_f + 1) = my_gidx;
                __hip_atomic_store(args->p2p_peer_flag, p2p_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                while (__hip_atomic_load(args->p2p_local_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < p2p_seq) {
                    __builtin_amdgcn_s_sleep(1);
                }
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                const float p_val = r_f[0];
                const int32_t p_gidx = *reinterpret_cast<const int32_t*>(r_f + 1);
                bool i_win = (args->rank == 0) ? (my_val >= p_val) : (my_val > p_val);
                args->d_out_idx[step] = i_win ? my_gidx : p_gidx;
            }
            pv_grid_barrier(bar, sense, G);
        }
        cur_tok = args->d_out_idx[step];
    }

    pv_grid_barrier(bar, sense, G);
    if (bid == 0 && tid == 0) {
        __hip_atomic_store(bar + 1, sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (args->tp_size == 2 && args->p2p_seq_dev) *args->p2p_seq_dev = p2p_seq;
    }
}

static int compute_safe_ver_grid(const hipDeviceProp_t& prop, const hipFuncAttributes& attr, int max_blks) {
    int aligned_regs = ((attr.numRegs + 7) & ~7);
    int max_waves_per_simd = (aligned_regs > 0) ? (1536 / aligned_regs) : 4;
    int vgpr_blks_per_wgp = (attr.numRegs > 192) ? 2 : (max_waves_per_simd / 2);
    int safe_blks = (vgpr_blks_per_wgp < max_blks) ? vgpr_blks_per_wgp : max_blks;
    if (safe_blks < 1) safe_blks = 1;
    int chosen = prop.multiProcessorCount * safe_blks;
    if (chosen > 128) chosen = 128;
    if (chosen < 32)  chosen = 32;
    return chosen;
}

} // namespace

int persistent_verify_grid_size(bool use_vq, KVCodec kv_codec) {
    if (const char* env = std::getenv("ROQ_VER_GRID")) {
        int g = std::atoi(env);
        if (g >= 32 && g <= 128) return g;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    hipDeviceProp_t prop{};
    ROQ_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    hipFuncAttributes attr{};
    int max_blks = 1;
    const bool fp8_kv = (kv_codec == KVCodec::FP8);
    if (use_vq && fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_verify_kernel<true, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_verify_kernel<true, true>, 256, 0));
    } else if (use_vq && !fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_verify_kernel<true, false>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_verify_kernel<true, false>, 256, 0));
    } else if (!use_vq && fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_verify_kernel<false, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_verify_kernel<false, true>, 256, 0));
    } else {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_verify_kernel<false, false>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_verify_kernel<false, false>, 256, 0));
    }
    int chosen = compute_safe_ver_grid(prop, attr, max_blks);
    static bool printed = false;
    if (!printed && std::getenv("ROQ_PERS_PROF")) {
        printed = true;
        fprintf(stderr, "[PersistentVerify] vq=%d fp8kv=%d MP=%d max_blks=%d regs=%d lds=%zu local=%zu -> grid=%d\n",
                (int)use_vq, (int)fp8_kv, prop.multiProcessorCount, max_blks, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, chosen);
    }
    return chosen;
}

void launch_persistent_verify(const PersistentDecodeArgs* d_args, bool use_vq, KVCodec kv_codec,
                              int grid_blocks, hipStream_t stream) {
    const bool fp8_kv = (kv_codec == KVCodec::FP8);
    if (use_vq && fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_verify_kernel<true, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else if (use_vq && !fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_verify_kernel<true, false>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else if (!use_vq && fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_verify_kernel<false, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else {
        hipLaunchKernelGGL((roq_persistent_verify_kernel<false, false>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    }
}

int persistent_mtp_chain_grid_size(bool use_vq, KVCodec kv_codec) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    hipDeviceProp_t prop{};
    ROQ_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    hipFuncAttributes attr{};
    int max_blks = 1;
    const bool fp8_kv = (kv_codec == KVCodec::FP8);
    if (use_vq && fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_mtp_chain_kernel<true, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_mtp_chain_kernel<true, true>, 256, 0));
    } else if (use_vq && !fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_mtp_chain_kernel<true, false>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_mtp_chain_kernel<true, false>, 256, 0));
    } else if (!use_vq && fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_mtp_chain_kernel<false, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_mtp_chain_kernel<false, true>, 256, 0));
    } else {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_mtp_chain_kernel<false, false>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_mtp_chain_kernel<false, false>, 256, 0));
    }
    int chosen = compute_safe_ver_grid(prop, attr, max_blks);
    static bool printed = false;
    if (!printed && std::getenv("ROQ_PERS_PROF")) {
        printed = true;
        fprintf(stderr, "[PersistentMtpChain] vq=%d fp8kv=%d MP=%d max_blks=%d regs=%d lds=%zu local=%zu -> grid=%d\n",
                (int)use_vq, (int)fp8_kv, prop.multiProcessorCount, max_blks, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, chosen);
    }
    return chosen;
}

void launch_persistent_mtp_chain(const PersistentMtpArgs* d_args, bool use_vq, KVCodec kv_codec,
                                 int grid_blocks, hipStream_t stream) {
    const bool fp8_kv = (kv_codec == KVCodec::FP8);
    if (use_vq && fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_mtp_chain_kernel<true, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else if (use_vq && !fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_mtp_chain_kernel<true, false>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else if (!use_vq && fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_mtp_chain_kernel<false, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else {
        hipLaunchKernelGGL((roq_persistent_mtp_chain_kernel<false, false>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    }
}

} // namespace roq
