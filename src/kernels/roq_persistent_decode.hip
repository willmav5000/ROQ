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

using pf_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

// ============================================================================
// Low-level gfx1201 hardware primitives (Wave32 + fdot2 + FP8 + Agent Barrier)
// ============================================================================
__device__ __forceinline__ float pf_fdot2(pf_f16x2_t a, pf_f16x2_t b, float acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
           fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

__device__ __forceinline__ float pf_fp8_to_f32(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v; float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ uint8_t pf_f32_to_fp8(float v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t dst = 0;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(dst) : "v"(clamped), "v"(clamped));
    return static_cast<uint8_t>(dst & 0xFFu);
#else
    return float_to_fp8_e4m3(v);
#endif
}

__device__ __forceinline__ float pf_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float pf_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float pf_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float pf_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ uint64_t pf_clock() {
    return static_cast<uint64_t>(wall_clock64());
}

// Monotonic lock-free cross-CU grid barrier on gfx1201 (~0.95 us, ZERO reset races!)
// On gfx1201 (RDNA 4): L0/GL1 are write-through to shared GL2 + 64 MB Infinity Cache (MALL).
// __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) compiles to
// `global_inv scope:SCOPE_SE` — invalidates L0+GL1 ONLY while preserving GL2 & 64 MB Infinity Cache!
__device__ __forceinline__ void pf_grid_barrier(uint32_t* bar, uint32_t& sense, uint32_t G) {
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

__device__ __forceinline__ float4 pf_fwht128_wave32(float4 xv, int lane, uint32_t seed) {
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

__device__ __forceinline__ void pf_fwht128_inv_v4(float v[4], int lane, uint32_t seed) {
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

__device__ __forceinline__ void pf_fwht256_v8(float v[8], int lane) {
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

// Persistent Shared Memory Layout (10.7 KB without VQ, 15.65 KB with VQ -> guaranteed 2 WGs/CU = 128 WGs!)
struct PfSmemBase {
    pf_f16x2_t nf4_lut[256]; // 1,024 B (persists all 40 layers!)
    uint16_t   fp8_h16[256]; //   512 B (persists all 40 layers!)
    union {
        pf_f16x2_t xh2[2304]; // 9,216 B (K <= 4096 or MoE 9*512 half2)
        float      f32[2304]; // 9,216 B (also holds 8-warp Flash-Decoding merge 8*258 = 2064)
    } u;
    float      red[8];
    int32_t    eids[16];
    float      ew[16];
    // Pre-resolved active expert descriptors for batched HBM prefetch in stage_moe_down (128 B)
    const void* e_pay[10];
    uint8_t     e_codec[10];
    uint8_t     nf4_idx[10];
    uint8_t     fp8_idx[10];
    uint8_t     oth_idx[10];
    uint8_t     n_nf4;
    uint8_t     n_fp8;
    uint8_t     n_oth;
    // Optional VQ codebooks placed right after (only accessed when USE_VQ == true!)
};

template <bool USE_VQ>
struct PfSmem {
    PfSmemBase base;
    uint32_t   cb4_lo[USE_VQ ? 256 : 1];
    uint32_t   cb4_hi[USE_VQ ? 256 : 1];
    uint32_t   cb4p_lo[USE_VQ ? 256 : 1];
    uint32_t   cb4p_hi[USE_VQ ? 256 : 1];
    pf_f16x2_t cb2[USE_VQ ? 256 : 1];
};

// Dot-product primitives using persistent LDS tables
__device__ __forceinline__ float pf_dot32_nf4_u4(
    uint4 qw, const pf_f16x2_t* __restrict__ xh2_16, const pf_f16x2_t* __restrict__ s_nf4) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_16 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_16 + 4);
    const uint4 x2 = *reinterpret_cast<const uint4*>(xh2_16 + 8);
    const uint4 x3 = *reinterpret_cast<const uint4*>(xh2_16 + 12);
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        pf_f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
        memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
        d = pf_fdot2(s_nf4[(w      ) & 0xFFu], a0, d);
        d = pf_fdot2(s_nf4[(w >>  8) & 0xFFu], a1, d);
        d = pf_fdot2(s_nf4[(w >> 16) & 0xFFu], a2, d);
        d = pf_fdot2(s_nf4[(w >> 24) & 0xFFu], a3, d);
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float pf_dot32_int4_u4(
    uint4 qw, const pf_f16x2_t* __restrict__ xh2_16) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_16 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_16 + 4);
    const uint4 x2 = *reinterpret_cast<const uint4*>(xh2_16 + 8);
    const uint4 x3 = *reinterpret_cast<const uint4*>(xh2_16 + 12);
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t b = (w >> (i * 8)) & 0xFFu;
            int v0 = static_cast<int32_t>((b & 15u) << 28) >> 28;
            int v1 = static_cast<int32_t>(((b >> 4) & 15u) << 28) >> 28;
            pf_f16x2_t wf{static_cast<_Float16>(static_cast<float>(v0)),
                          static_cast<_Float16>(static_cast<float>(v1))};
            pf_f16x2_t af; memcpy(&af, &xs[i], 4);
            d = pf_fdot2(wf, af, d);
        }
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float pf_dot16_fp8_u4(
    uint4 qw, const pf_f16x2_t* __restrict__ xh2_8, const uint16_t* __restrict__ s_fp8) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xh2_8 + 0);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xh2_8 + 4);
    float d = 0.0f;
    auto step2 = [&](uint32_t w, uint32_t xv0, uint32_t xv1) {
        uint32_t w0 = static_cast<uint32_t>(s_fp8[(w      ) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8[(w >>  8) & 0xFFu]) << 16);
        uint32_t w1 = static_cast<uint32_t>(s_fp8[(w >> 16) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8[(w >> 24) & 0xFFu]) << 16);
        pf_f16x2_t wf0, wf1, xf0, xf1;
        memcpy(&wf0, &w0, 4); memcpy(&wf1, &w1, 4);
        memcpy(&xf0, &xv0, 4); memcpy(&xf1, &xv1, 4);
        d = pf_fdot2(wf0, xf0, d);
        d = pf_fdot2(wf1, xf1, d);
    };
    step2(qw.x, x0.x, x0.y); step2(qw.y, x0.z, x0.w);
    step2(qw.z, x1.x, x1.y); step2(qw.w, x1.z, x1.w);
    return d;
}

__device__ __forceinline__ void pf_load_x_to_sh2(
    const float* __restrict__ x, pf_f16x2_t* __restrict__ s_xh2,
    int K, int tid, uint32_t fwht_seed) {
    if (fwht_seed == 0) {
        for (int i = tid; i < (K >> 2); i += 256) {
            float4 v = reinterpret_cast<const float4*>(x)[i];
            s_xh2[i * 2 + 0] = pf_f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[i * 2 + 1] = pf_f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    } else {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int num_blks = K >> 7;
        for (int blk = wid; blk < num_blks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 v = *reinterpret_cast<const float4*>(x + kb);
            v = pf_fwht128_wave32(v, lane, fwht_seed);
            s_xh2[(kb >> 1) + 0] = pf_f16x2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
            s_xh2[(kb >> 1) + 1] = pf_f16x2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
        }
    }
}

// Register-resident dot primitives (0 stack spills, enables multi-row x reuse!)
__device__ __forceinline__ uint4 pf_load_8f_as_u4(const float* __restrict__ p) {
    float4 a = *reinterpret_cast<const float4*>(p + 0);
    float4 b = *reinterpret_cast<const float4*>(p + 4);
    pf_f16x2_t h0{static_cast<_Float16>(a.x), static_cast<_Float16>(a.y)};
    pf_f16x2_t h1{static_cast<_Float16>(a.z), static_cast<_Float16>(a.w)};
    pf_f16x2_t h2{static_cast<_Float16>(b.x), static_cast<_Float16>(b.y)};
    pf_f16x2_t h3{static_cast<_Float16>(b.z), static_cast<_Float16>(b.w)};
    uint4 r;
    memcpy(&r.x, &h0, 4); memcpy(&r.y, &h1, 4);
    memcpy(&r.z, &h2, 4); memcpy(&r.w, &h3, 4);
    return r;
}

__device__ __forceinline__ float pf_dot32_nf4_u4_reg(
    uint4 qw, uint4 x0, uint4 x1, uint4 x2, uint4 x3, const pf_f16x2_t* __restrict__ s_nf4) {
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        pf_f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &xv.x, 4); memcpy(&a1, &xv.y, 4);
        memcpy(&a2, &xv.z, 4); memcpy(&a3, &xv.w, 4);
        d = pf_fdot2(s_nf4[(w      ) & 0xFFu], a0, d);
        d = pf_fdot2(s_nf4[(w >>  8) & 0xFFu], a1, d);
        d = pf_fdot2(s_nf4[(w >> 16) & 0xFFu], a2, d);
        d = pf_fdot2(s_nf4[(w >> 24) & 0xFFu], a3, d);
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float pf_dot32_int4_u4_reg(
    uint4 qw, uint4 x0, uint4 x1, uint4 x2, uint4 x3) {
    float d = 0.0f;
    auto step = [&](uint32_t w, uint4 xv) {
        uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t b = (w >> (i * 8)) & 0xFFu;
            int v0 = static_cast<int32_t>((b & 15u) << 28) >> 28;
            int v1 = static_cast<int32_t>(((b >> 4) & 15u) << 28) >> 28;
            pf_f16x2_t wf{static_cast<_Float16>(static_cast<float>(v0)),
                          static_cast<_Float16>(static_cast<float>(v1))};
            pf_f16x2_t af; memcpy(&af, &xs[i], 4);
            d = pf_fdot2(wf, af, d);
        }
    };
    step(qw.x, x0); step(qw.y, x1); step(qw.z, x2); step(qw.w, x3);
    return d;
}

__device__ __forceinline__ float pf_dot16_fp8_u4_reg(
    uint4 qw, uint4 x0, uint4 x1, const uint16_t* __restrict__ s_fp8) {
    float d = 0.0f;
    auto step2 = [&](uint32_t w, uint32_t xv0, uint32_t xv1) {
        uint32_t w0 = static_cast<uint32_t>(s_fp8[(w      ) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8[(w >>  8) & 0xFFu]) << 16);
        uint32_t w1 = static_cast<uint32_t>(s_fp8[(w >> 16) & 0xFFu]) |
                     (static_cast<uint32_t>(s_fp8[(w >> 24) & 0xFFu]) << 16);
        pf_f16x2_t wf0, wf1, xf0, xf1;
        memcpy(&wf0, &w0, 4); memcpy(&wf1, &w1, 4);
        memcpy(&xf0, &xv0, 4); memcpy(&xf1, &xv1, 4);
        d = pf_fdot2(wf0, xf0, d);
        d = pf_fdot2(wf1, xf1, d);
    };
    step2(qw.x, x0.x, x0.y); step2(qw.y, x0.z, x0.w);
    step2(qw.z, x1.x, x1.y); step2(qw.w, x1.z, x1.w);
    return d;
}

// Generic Wave32 SoA dot product (s_xh2 already loaded in LDS!) with 2x memory-clause unroll!
__device__ __forceinline__ float pf_wave32_soa_dot(
    const pf_f16x2_t* __restrict__ s_xh2, const void* __restrict__ pay,
    int row, int N, int K, Codec codec, int lane,
    const pf_f16x2_t* __restrict__ s_nf4, const uint16_t* __restrict__ s_fp8) {
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float ss = static_cast<const float*>(pay)[row];
    const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
    float acc = 0.0f;
    if (codec == Codec::ROQ_L4_NF4) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * (K >> 1);
        const int u4_r = K >> 5;
        const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
        const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
        int g = lane;
        for (; g + 32 < u4_r; g += 64) {
            uint4 q0 = qr[g], q1 = qr[g + 32];
            uint8_t m0 = msr[g], m1 = msr[g + 32];
            acc = fmaf(pf_dot32_nf4_u4(q0, s_xh2 + (g << 4), s_nf4), pf_fp8_to_f32(m0), acc);
            acc = fmaf(pf_dot32_nf4_u4(q1, s_xh2 + ((g + 32) << 4), s_nf4), pf_fp8_to_f32(m1), acc);
        }
        if (g < u4_r) {
            acc = fmaf(pf_dot32_nf4_u4(qr[g], s_xh2 + (g << 4), s_nf4), pf_fp8_to_f32(msr[g]), acc);
        }
    } else if (codec == Codec::ROQ_FP8M) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * K;
        const int u4_r = K >> 4;
        const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
        const uint8_t* msr = msb + static_cast<size_t>(row) * (K >> 5);
        int u = lane;
        for (; u + 32 < u4_r; u += 64) {
            uint4 q0 = qr[u], q1 = qr[u + 32];
            uint8_t m0 = msr[u >> 1], m1 = msr[(u + 32) >> 1];
            acc = fmaf(pf_dot16_fp8_u4(q0, s_xh2 + (u << 3), s_fp8), pf_fp8_to_f32(m0), acc);
            acc = fmaf(pf_dot16_fp8_u4(q1, s_xh2 + ((u + 32) << 3), s_fp8), pf_fp8_to_f32(m1), acc);
        }
        if (u < u4_r) {
            acc = fmaf(pf_dot16_fp8_u4(qr[u], s_xh2 + (u << 3), s_fp8), pf_fp8_to_f32(msr[u >> 1]), acc);
        }
    } else if (codec == Codec::ROQ_L4_INT) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * (K >> 1);
        const int u4_r = K >> 5;
        const uint4* qr = qb + static_cast<size_t>(row) * u4_r;
        const uint8_t* msr = msb + static_cast<size_t>(row) * u4_r;
        int g = lane;
        for (; g + 32 < u4_r; g += 64) {
            uint4 q0 = qr[g], q1 = qr[g + 32];
            uint8_t m0 = msr[g], m1 = msr[g + 32];
            acc = fmaf(pf_dot32_int4_u4(q0, s_xh2 + (g << 4)), pf_fp8_to_f32(m0), acc);
            acc = fmaf(pf_dot32_int4_u4(q1, s_xh2 + ((g + 32) << 4)), pf_fp8_to_f32(m1), acc);
        }
        if (g < u4_r) {
            acc = fmaf(pf_dot32_int4_u4(qr[g], s_xh2 + (g << 4)), pf_fp8_to_f32(msr[g]), acc);
        }
    }
    return pf_wave32_sum(acc) * ss;
}

// Phase 4: 2-row-per-warp SoA dot (halves LDS reads of s_xh2 & doubles HBM MLP!)
__device__ __forceinline__ void pf_wave32_soa_dot2(
    const pf_f16x2_t* __restrict__ s_xh2, const void* __restrict__ pay,
    int r0, int r1, int N, int K, Codec codec, int lane,
    const pf_f16x2_t* __restrict__ s_nf4, const uint16_t* __restrict__ s_fp8,
    float& out0, float& out1) {
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float ss0 = static_cast<const float*>(pay)[r0];
    const float ss1 = static_cast<const float*>(pay)[r1];
    const uint4* qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(pay) + rs_bytes);
    float a0 = 0.0f, a1 = 0.0f;
    if (codec == Codec::ROQ_L4_NF4) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * (K >> 1);
        const int u4_r = K >> 5;
        const uint4* qr0 = qb + static_cast<size_t>(r0) * u4_r;
        const uint4* qr1 = qb + static_cast<size_t>(r1) * u4_r;
        const uint8_t* msr0 = msb + static_cast<size_t>(r0) * u4_r;
        const uint8_t* msr1 = msb + static_cast<size_t>(r1) * u4_r;
        for (int g = lane; g < u4_r; g += 32) {
            uint4 q0 = qr0[g], q1 = qr1[g];
            uint8_t m0 = msr0[g], m1 = msr1[g];
            const pf_f16x2_t* xp = s_xh2 + (g << 4);
            a0 = fmaf(pf_dot32_nf4_u4(q0, xp, s_nf4), pf_fp8_to_f32(m0), a0);
            a1 = fmaf(pf_dot32_nf4_u4(q1, xp, s_nf4), pf_fp8_to_f32(m1), a1);
        }
    } else if (codec == Codec::ROQ_FP8M) {
        const uint8_t* msb = reinterpret_cast<const uint8_t*>(qb) + static_cast<size_t>(N) * K;
        const int u4_r = K >> 4;
        const uint4* qr0 = qb + static_cast<size_t>(r0) * u4_r;
        const uint4* qr1 = qb + static_cast<size_t>(r1) * u4_r;
        const uint8_t* msr0 = msb + static_cast<size_t>(r0) * (K >> 5);
        const uint8_t* msr1 = msb + static_cast<size_t>(r1) * (K >> 5);
        for (int u = lane; u < u4_r; u += 32) {
            uint4 q0 = qr0[u], q1 = qr1[u];
            uint8_t m0 = msr0[u >> 1], m1 = msr1[u >> 1];
            const pf_f16x2_t* xp = s_xh2 + (u << 3);
            a0 = fmaf(pf_dot16_fp8_u4(q0, xp, s_fp8), pf_fp8_to_f32(m0), a0);
            a1 = fmaf(pf_dot16_fp8_u4(q1, xp, s_fp8), pf_fp8_to_f32(m1), a1);
        }
    } else {
        out0 = pf_wave32_soa_dot(s_xh2, pay, r0, N, K, codec, lane, s_nf4, s_fp8);
        out1 = pf_wave32_soa_dot(s_xh2, pay, r1, N, K, codec, lane, s_nf4, s_fp8);
        return;
    }
    out0 = pf_wave32_sum(a0) * ss0;
    out1 = pf_wave32_sum(a1) * ss1;
}

// ============================================================================
// Inlined Stages (ZERO HSA ABI scratch spills, low VGPRs, 96-128 resident WGs!)
// ============================================================================

// Stage A: Embedding Lookup (AoS) -> d_hyper [hc_count * hidden_size]
__device__ __forceinline__ void stage_embed(
    const uint8_t* embed_ptr, Codec codec, uint32_t seed, int full_vocab,
    int tok_id, float* out_hyper, int hidden_size, int hc_count, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_blocks = hidden_size >> 7; // 16
    for (int blk = bid * 8 + wid; blk < num_blocks; blk += G * 8) {
        float v[4];
        const int col_base = (blk << 7) + (lane << 2);
        if (codec == Codec::BF16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(embed_ptr) + static_cast<size_t>(tok_id) * hidden_size;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = pf_bf16_to_f32(row[col_base + i]);
        } else if (codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_L4_NF4) {
            const size_t rs_bytes = row_scales_padded_bytes(full_vocab, codec);
            const float ss = reinterpret_cast<const float*>(embed_ptr)[tok_id];
            const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(embed_ptr + rs_bytes) +
                                     static_cast<size_t>(tok_id) * num_blocks + blk;
            uint32_t qw = blks->q[lane >> 1];
            uint32_t nib4 = (lane & 1) ? (qw >> 16) : (qw & 0xFFFFu);
            float ms = pf_fp8_to_f32(blks->micro_scales[lane >> 3]) * ss;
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
            if (seed != 0) pf_fwht128_inv_v4(v, lane, seed);
        } else if (codec == Codec::ROQ_FP8M) {
            const size_t rs_bytes = row_scales_padded_bytes(full_vocab, codec);
            const float ss = reinterpret_cast<const float*>(embed_ptr)[tok_id];
            const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(embed_ptr + rs_bytes) +
                                    static_cast<size_t>(tok_id) * num_blocks + blk;
            const uint8_t* qp = blks->q + (lane << 2);
            float ms = pf_fp8_to_f32(blks->micro_scales[lane >> 3]) * ss;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = pf_fp8_to_f32(qp[i]) * ms;
            if (seed != 0) pf_fwht128_inv_v4(v, lane, seed);
        }
        float4 fv = make_float4(v[0], v[1], v[2], v[3]);
        for (int c = 0; c < hc_count; ++c) {
            *reinterpret_cast<float4*>(out_hyper + static_cast<size_t>(c) * hidden_size + col_base) = fv;
        }
    }
}

// Stage B: Grouped HC RMSNorm + optional HC Inject Add + FWHT-128 (4 blocks handle 4 branches!)
__device__ __forceinline__ void stage_hc_inject_norm_fwht(
    float* d_hyper, const float* d_block_out, const float* d_inj_w,
    const float* hc_norm_w, float* d_hyper_norm, float* d_rot,
    int hc_count, int hidden_size, float eps, uint32_t fwht_seed,
    PfSmemBase& sm, int bid) {
    if (bid >= hc_count) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int c = bid;
    float* h_row = d_hyper + static_cast<size_t>(c) * hidden_size;
    const float* w_row = hc_norm_w + static_cast<size_t>(c) * hidden_size;
    float* n_row = d_hyper_norm + static_cast<size_t>(c) * hidden_size;
    float* r_row = d_rot + static_cast<size_t>(c) * hidden_size;

    const float iw = (d_block_out && d_inj_w) ? d_inj_w[c] : 0.0f;
    float sum_sq = 0.0f;
    for (int i = tid; i < (hidden_size >> 2); i += 256) {
        float4 hv = reinterpret_cast<const float4*>(h_row)[i];
        if (d_block_out && d_inj_w) {
            float4 bv = reinterpret_cast<const float4*>(d_block_out)[i];
            hv = make_float4(fmaf(bv.x, iw, hv.x), fmaf(bv.y, iw, hv.y),
                             fmaf(bv.z, iw, hv.z), fmaf(bv.w, iw, hv.w));
            reinterpret_cast<float4*>(h_row)[i] = hv;
        }
        sm.u.f32[i * 4 + 0] = hv.x; sm.u.f32[i * 4 + 1] = hv.y;
        sm.u.f32[i * 4 + 2] = hv.z; sm.u.f32[i * 4 + 3] = hv.w;
        sum_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_sq))));
    }
    sum_sq = pf_wave32_sum(sum_sq);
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
        if (fwht_seed != 0) nv = pf_fwht128_wave32(nv, lane, fwht_seed);
        *reinterpret_cast<float4*>(r_row + col_base) = nv;
    }
}

// Stage C1: 4-Row Register-Reusing SoA HC Down ([256, 8192] + silu(/4)) + HC Inject ([4, 8192] BF16)!
// Loads x_rot[tid*32..tid*32+31] ONCE into VGPRs and processes up to 4 rows back-to-back with 1 barrier!
__device__ __forceinline__ void stage_hc_down_inject(
    const PersistentHCDesc& hc, const float* x_rot, const float* x_norm,
    float* down_out, float* inj_w_out, float* inj_part, int K, int hc_count,
    PfSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int N_down = hc.down_rows;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    const size_t rs_bytes = row_scales_padded_bytes(N_down, hc.down_codec);
    const float* rs_ptr = static_cast<const float*>(hc.down_ptr);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(hc.down_ptr) + rs_bytes);

    if ((hc.down_codec == Codec::ROQ_L4_NF4 || hc.down_codec == Codec::ROQ_L4_INT) && K == 8192) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * (K >> 1);
        constexpr int u4_r = 256; // 8192 / 32 == blockDim.x!
        const float* xp = x_rot + (tid << 5);
        // Load x_rot ONCE into VGPRs; 2 rows/pass matches G=128 (N_down=256) with half the VGPR pressure!
        const uint4 x0 = pf_load_8f_as_u4(xp + 0);
        const uint4 x1 = pf_load_8f_as_u4(xp + 8);
        const uint4 x2 = pf_load_8f_as_u4(xp + 16);
        const uint4 x3 = pf_load_8f_as_u4(xp + 24);

        for (int base = bid; base < N_down; base += 2 * G) {
            const int r0 = base;
            const int r1 = base + G;
            uint4 qw0 = q_base[static_cast<size_t>(r0) * u4_r + tid];
            uint8_t m0 = ms_base[static_cast<size_t>(r0) * u4_r + tid];
            uint4 qw1{}; uint8_t m1 = 0;
            if (r1 < N_down) { qw1 = q_base[static_cast<size_t>(r1) * u4_r + tid]; m1 = ms_base[static_cast<size_t>(r1) * u4_r + tid]; }

            float a0, a1 = 0.0f;
            if (hc.down_codec == Codec::ROQ_L4_NF4) {
                a0 = pf_dot32_nf4_u4_reg(qw0, x0, x1, x2, x3, sm.nf4_lut) * pf_fp8_to_f32(m0);
                if (r1 < N_down) a1 = pf_dot32_nf4_u4_reg(qw1, x0, x1, x2, x3, sm.nf4_lut) * pf_fp8_to_f32(m1);
            } else {
                a0 = pf_dot32_int4_u4_reg(qw0, x0, x1, x2, x3) * pf_fp8_to_f32(m0);
                if (r1 < N_down) a1 = pf_dot32_int4_u4_reg(qw1, x0, x1, x2, x3) * pf_fp8_to_f32(m1);
            }
            a0 = pf_wave32_sum(a0); a1 = pf_wave32_sum(a1);
            if (lane == 0) {
                sm.u.f32[0 * 8 + wid] = a0;
                sm.u.f32[1 * 8 + wid] = a1;
            }
            __syncthreads();
            if (tid < 2) {
                const int rr = base + tid * G;
                if (rr < N_down) {
                    float s = sm.u.f32[tid*8+0] + sm.u.f32[tid*8+1] + sm.u.f32[tid*8+2] + sm.u.f32[tid*8+3] +
                              sm.u.f32[tid*8+4] + sm.u.f32[tid*8+5] + sm.u.f32[tid*8+6] + sm.u.f32[tid*8+7];
                    down_out[rr] = pf_silu(s * rs_ptr[rr] * inv_hc);
                }
            }
            if (base + 2 * G < N_down) __syncthreads();
        }
    } else if (hc.down_codec == Codec::ROQ_FP8M && K == 8192) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * K;
        constexpr int u4_r = 512; // 8192 / 16
        const uint4 xa0 = pf_load_8f_as_u4(x_rot + (tid << 4) + 0);
        const uint4 xa1 = pf_load_8f_as_u4(x_rot + (tid << 4) + 8);
        const uint4 xb0 = pf_load_8f_as_u4(x_rot + ((tid + 256) << 4) + 0);
        const uint4 xb1 = pf_load_8f_as_u4(x_rot + ((tid + 256) << 4) + 8);

        for (int base = bid; base < N_down; base += 2 * G) {
            const int r0 = base, r1 = base + G;
            float a0 = 0.0f, a1 = 0.0f;
            {
                uint4 qw0 = q_base[static_cast<size_t>(r0) * u4_r + tid];
                uint8_t m0 = ms_base[static_cast<size_t>(r0) * 256 + (tid >> 1)];
                uint4 qw1{}; uint8_t m1 = 0;
                if (r1 < N_down) { qw1 = q_base[static_cast<size_t>(r1)*u4_r+tid]; m1 = ms_base[static_cast<size_t>(r1)*256+(tid>>1)]; }
                a0 = pf_dot16_fp8_u4_reg(qw0, xa0, xa1, sm.fp8_h16) * pf_fp8_to_f32(m0);
                if (r1 < N_down) a1 = pf_dot16_fp8_u4_reg(qw1, xa0, xa1, sm.fp8_h16) * pf_fp8_to_f32(m1);
            }
            {
                const int u = tid + 256;
                uint4 qw0 = q_base[static_cast<size_t>(r0) * u4_r + u];
                uint8_t m0 = ms_base[static_cast<size_t>(r0) * 256 + (u >> 1)];
                uint4 qw1{}; uint8_t m1 = 0;
                if (r1 < N_down) { qw1 = q_base[static_cast<size_t>(r1)*u4_r+u]; m1 = ms_base[static_cast<size_t>(r1)*256+(u>>1)]; }
                a0 = fmaf(pf_dot16_fp8_u4_reg(qw0, xb0, xb1, sm.fp8_h16), pf_fp8_to_f32(m0), a0);
                if (r1 < N_down) a1 = fmaf(pf_dot16_fp8_u4_reg(qw1, xb0, xb1, sm.fp8_h16), pf_fp8_to_f32(m1), a1);
            }
            a0 = pf_wave32_sum(a0); a1 = pf_wave32_sum(a1);
            if (lane == 0) {
                sm.u.f32[0 * 8 + wid] = a0;
                sm.u.f32[1 * 8 + wid] = a1;
            }
            __syncthreads();
            if (tid < 2) {
                const int rr = base + tid * G;
                if (rr < N_down) {
                    float s = sm.u.f32[tid*8+0] + sm.u.f32[tid*8+1] + sm.u.f32[tid*8+2] + sm.u.f32[tid*8+3] +
                              sm.u.f32[tid*8+4] + sm.u.f32[tid*8+5] + sm.u.f32[tid*8+6] + sm.u.f32[tid*8+7];
                    down_out[rr] = pf_silu(s * rs_ptr[rr] * inv_hc);
                }
            }
            if (base + 2 * G < N_down) __syncthreads();
        }
    } else {
        for (int row = bid; row < N_down; row += G) {
            float acc = 0.0f;
            if (hc.down_codec == Codec::ROQ_L4_NF4 || hc.down_codec == Codec::ROQ_L4_INT) {
                const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * (K >> 1);
                const int u4_r = K >> 5;
                const uint4* qr = q_base + static_cast<size_t>(row) * u4_r;
                const uint8_t* msr = ms_base + static_cast<size_t>(row) * u4_r;
                for (int g = tid; g < u4_r; g += 256) {
                    const float* xp = x_rot + (g << 5);
                    uint4 x0 = pf_load_8f_as_u4(xp + 0), x1 = pf_load_8f_as_u4(xp + 8);
                    uint4 x2 = pf_load_8f_as_u4(xp + 16), x3 = pf_load_8f_as_u4(xp + 24);
                    float d = (hc.down_codec == Codec::ROQ_L4_NF4)
                                  ? pf_dot32_nf4_u4_reg(qr[g], x0, x1, x2, x3, sm.nf4_lut)
                                  : pf_dot32_int4_u4_reg(qr[g], x0, x1, x2, x3);
                    acc = fmaf(d, pf_fp8_to_f32(msr[g]), acc);
                }
            } else {
                const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_down) * K;
                const int u4_r = K >> 4;
                const uint4* qr = q_base + static_cast<size_t>(row) * u4_r;
                const uint8_t* msr = ms_base + static_cast<size_t>(row) * (K >> 5);
                for (int u = tid; u < u4_r; u += 256) {
                    uint4 x0 = pf_load_8f_as_u4(x_rot + (u << 4) + 0);
                    uint4 x1 = pf_load_8f_as_u4(x_rot + (u << 4) + 8);
                    acc = fmaf(pf_dot16_fp8_u4_reg(qr[u], x0, x1, sm.fp8_h16), pf_fp8_to_f32(msr[u >> 1]), acc);
                }
            }
            float s = pf_wave32_sum(acc);
            if (lane == 0) sm.red[wid] = s;
            __syncthreads();
            if (wid == 0 && lane == 0) {
                float v = (sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                           sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7]) * rs_ptr[row] * inv_hc;
                down_out[row] = pf_silu(v);
            }
            __syncthreads();
        }
    }

    // Phase 4: Distribute the 4 BF16 inject rows across ALL G blocks (32 blocks/branch = 1 load/thread!),
    // writing partials to inj_part[0..G-1] (d_rlogits, 100% dead during HC) -> finalized by block 0 in stage_hc_up_mix!
    if (hc.inject_bf16 && inj_w_out) {
        if (inj_part != nullptr && G <= 256 && (G % hc_count) == 0 && (K % (G / hc_count)) == 0) {
            const int bpc = G / hc_count;
            const int c = bid / bpc;
            const int sub = bid % bpc;
            const int chunk = K / bpc;
            const uint16_t* w_row = hc.inject_bf16 + static_cast<size_t>(c) * K + sub * chunk;
            const float* xp = x_norm + sub * chunk;
            float acc = 0.0f;
            for (int k = tid; k < chunk; k += 256) {
                acc = fmaf(pf_bf16_to_f32(w_row[k]), xp[k], acc);
            }
            float s = pf_wave32_sum(acc);
            if (lane == 0) sm.red[wid] = s;
            __syncthreads();
            if (wid == 0 && lane == 0) {
                inj_part[bid] = (sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                                 sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7]) * inv_hc;
            }
        } else {
            const int c = bid - (G - hc_count);
            if (c >= 0 && c < hc_count) {
                const uint16_t* w_row = hc.inject_bf16 + static_cast<size_t>(c) * K;
                float acc = 0.0f;
                for (int k = tid << 2; k < K; k += 1024) {
                    uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
                    float4 xv = *reinterpret_cast<const float4*>(x_norm + k);
                    acc = fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4)), xv.x,
                          fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 16)), xv.y,
                          fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 32)), xv.z,
                          fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
                }
                float s = pf_wave32_sum(acc);
                if (lane == 0) sm.red[wid] = s;
                __syncthreads();
                if (wid == 0 && lane == 0) {
                    float l = (sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                               sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7]) * inv_hc;
                    inj_w_out[c] = 2.0f / (1.0f + __expf(-l));
                }
            }
        }
    }
}

// Stage C2: SoA HC Up ([8192, 256]) + inline FWHT-128 + Mix -> d_mixed [2048]
// Also finalizes split-K hc.inject partials on block 0 (0 extra barriers, 0 atomics!)
__device__ __forceinline__ void stage_hc_up_mix(
    const PersistentHCDesc& hc, const float* down_in, const float* hyper_normed,
    float* mixed_out, float* inj_w_out, const float* inj_part, int hc_count, int hidden_size,
    PfSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int K_down = hc.down_rows; // 256

    if (bid == 0 && hc.inject_bf16 && inj_w_out && inj_part && G <= 256 && (G % hc_count) == 0) {
        if (wid < hc_count) {
            const int bpc = G / hc_count;
            float sum = 0.0f;
            for (int s = lane; s < bpc; s += 32) sum += inj_part[wid * bpc + s];
            sum = pf_wave32_sum(sum);
            if (lane == 0) inj_w_out[wid] = 2.0f / (1.0f + __expf(-sum));
        }
    }

    if (wid < (K_down >> 7)) {
        const int kb = (wid << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(down_in + kb);
        if (hc.up_seed != 0) xv = pf_fwht128_wave32(xv, lane, hc.up_seed);
        sm.u.xh2[(kb >> 1) + 0] = pf_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        sm.u.xh2[(kb >> 1) + 1] = pf_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }
    __syncthreads();

    const int N_up = hc_count * hidden_size;
    const size_t rs_bytes = row_scales_padded_bytes(N_up, hc.up_codec);
    const float* rs = static_cast<const float*>(hc.up_ptr);
    const uint4* q_base = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(hc.up_ptr) + rs_bytes);

    if (hc.up_codec == Codec::ROQ_L4_NF4 || hc.up_codec == Codec::ROQ_L4_INT) {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * (K_down >> 1);
        const int c = lane >> 3;
        const int g = lane & 7;
        const int step = G * 8;
        int d = bid * 8 + wid;
        for (; d + step < hidden_size; d += step * 2) {
            const int d1 = d + step;
            const int row0 = hc.up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            const int row1 = hc.up_interleaved ? (d1 * 4 + c) : (c * hidden_size + d1);
            uint4 qw0 = q_base[static_cast<size_t>(row0) * 8 + g];
            uint4 qw1 = q_base[static_cast<size_t>(row1) * 8 + g];
            uint8_t m0 = ms_base[static_cast<size_t>(row0) * 8 + g];
            uint8_t m1 = ms_base[static_cast<size_t>(row1) * 8 + g];
            float dot0 = (hc.up_codec == Codec::ROQ_L4_NF4)
                             ? pf_dot32_nf4_u4(qw0, sm.u.xh2 + (g << 4), sm.nf4_lut)
                             : pf_dot32_int4_u4(qw0, sm.u.xh2 + (g << 4));
            float dot1 = (hc.up_codec == Codec::ROQ_L4_NF4)
                             ? pf_dot32_nf4_u4(qw1, sm.u.xh2 + (g << 4), sm.nf4_lut)
                             : pf_dot32_int4_u4(qw1, sm.u.xh2 + (g << 4));
            float acc0 = dot0 * pf_fp8_to_f32(m0);
            float acc1 = dot1 * pf_fp8_to_f32(m1);
            acc0 += __shfl_down(acc0, 4, 32); acc0 += __shfl_down(acc0, 2, 32); acc0 += __shfl_down(acc0, 1, 32);
            acc1 += __shfl_down(acc1, 4, 32); acc1 += __shfl_down(acc1, 2, 32); acc1 += __shfl_down(acc1, 1, 32);
            float bv0 = 0.0f, bv1 = 0.0f;
            if (g == 0) {
                bv0 = (1.0f / (1.0f + __expf(-(acc0 * rs[row0])))) * hyper_normed[static_cast<size_t>(c) * hidden_size + d];
                bv1 = (1.0f / (1.0f + __expf(-(acc1 * rs[row1])))) * hyper_normed[static_cast<size_t>(c) * hidden_size + d1];
            }
            float b01 = __shfl(bv0, 8, 32), b02 = __shfl(bv0, 16, 32), b03 = __shfl(bv0, 24, 32);
            float b11 = __shfl(bv1, 8, 32), b12 = __shfl(bv1, 16, 32), b13 = __shfl(bv1, 24, 32);
            if (lane == 0) {
                mixed_out[d]  = (bv0 + b01 + b02 + b03) * 0.25f;
                mixed_out[d1] = (bv1 + b11 + b12 + b13) * 0.25f;
            }
        }
        if (d < hidden_size) {
            const int row = hc.up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
            uint4 qw = q_base[static_cast<size_t>(row) * 8 + g];
            float ms = pf_fp8_to_f32(ms_base[static_cast<size_t>(row) * 8 + g]);
            float dot = (hc.up_codec == Codec::ROQ_L4_NF4)
                            ? pf_dot32_nf4_u4(qw, sm.u.xh2 + (g << 4), sm.nf4_lut)
                            : pf_dot32_int4_u4(qw, sm.u.xh2 + (g << 4));
            float acc = dot * ms;
            acc += __shfl_down(acc, 4, 32);
            acc += __shfl_down(acc, 2, 32);
            acc += __shfl_down(acc, 1, 32);
            float bv = 0.0f;
            if (g == 0) {
                float w = 1.0f / (1.0f + __expf(-(acc * rs[row])));
                bv = w * hyper_normed[static_cast<size_t>(c) * hidden_size + d];
            }
            float b1 = __shfl(bv, 8, 32), b2 = __shfl(bv, 16, 32), b3 = __shfl(bv, 24, 32);
            if (lane == 0) mixed_out[d] = (bv + b1 + b2 + b3) * 0.25f;
        }
    } else {
        const uint8_t* ms_base = reinterpret_cast<const uint8_t*>(q_base) + static_cast<size_t>(N_up) * K_down;
        const int sub = lane >> 4;
        const int u   = lane & 15;
        for (int d = bid * 8 + wid; d < hidden_size; d += G * 8) {
            float sum = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = p * 2 + sub;
                const int row = hc.up_interleaved ? (d * 4 + c) : (c * hidden_size + d);
                uint4 qw = q_base[static_cast<size_t>(row) * 16 + u];
                float ms = pf_fp8_to_f32(ms_base[static_cast<size_t>(row) * 8 + (u >> 1)]);
                float acc = pf_dot16_fp8_u4(qw, sm.u.xh2 + (u << 3), sm.fp8_h16) * ms;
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

// Stage D1: GDN QKV + Fused Conv1D + Z + A + B (inline FWHT-128 ONCE per block!)
__device__ __forceinline__ void stage_gdn_qkvzab(
    const PersistentLayerDesc& lw, const float* d_mixed,
    float* out_qkv_conv, float* out_z, float* out_a, float* out_b,
    int K, PfSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    pf_load_x_to_sh2(d_mixed, sm.u.xh2, K, tid, lw.gdn_qkv_seed);
    __syncthreads();

    const int N_qkv = lw.gdn_qkv_rows;
    const int N_z   = lw.gdn_z_rows;
    const int N_a   = lw.gdn_a_rows;
    const int N_b   = lw.gdn_b_rows;
    const int step  = G * 8;

    // 1. 2-row-per-warp QKV + fused Conv1D (halves LDS reads, doubles HBM MLP!)
    int r = bid * 8 + wid;
    for (; r + step < N_qkv; r += step * 2) {
        const int r1 = r + step;
        float v0, v1;
        pf_wave32_soa_dot2(sm.u.xh2, lw.gdn_qkv_ptr, r, r1, N_qkv, K, lw.gdn_qkv_codec, lane, sm.nf4_lut, sm.fp8_h16, v0, v1);
        if (lane == 0) {
            auto apply_conv = [&](int gr, float v) {
                float* cs = lw.d_gdn_conv_state + static_cast<size_t>(gr) * 3;
                const float* cw = lw.d_gdn_conv + static_cast<size_t>(gr) * 4;
                float s0 = cs[0], s1 = cs[1], s2 = cs[2];
                out_qkv_conv[gr] = pf_silu(fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2], v * cw[3]))));
                cs[0] = s1; cs[1] = s2; cs[2] = v;
            };
            apply_conv(r, v0);
            apply_conv(r1, v1);
        }
    }
    if (r < N_qkv) {
        float v = pf_wave32_soa_dot(sm.u.xh2, lw.gdn_qkv_ptr, r, N_qkv, K, lw.gdn_qkv_codec, lane, sm.nf4_lut, sm.fp8_h16);
        if (lane == 0) {
            float* cs = lw.d_gdn_conv_state + static_cast<size_t>(r) * 3;
            const float* cw = lw.d_gdn_conv + static_cast<size_t>(r) * 4;
            float s0 = cs[0], s1 = cs[1], s2 = cs[2];
            out_qkv_conv[r] = pf_silu(fmaf(s0, cw[0], fmaf(s1, cw[1], fmaf(s2, cw[2], v * cw[3]))));
            cs[0] = s1; cs[1] = s2; cs[2] = v;
        }
    }

    // 2. 2-row-per-warp Z projection
    int rz = bid * 8 + wid;
    for (; rz + step < N_z; rz += step * 2) {
        float v0, v1;
        pf_wave32_soa_dot2(sm.u.xh2, lw.gdn_z_ptr, rz, rz + step, N_z, K, lw.gdn_z_codec, lane, sm.nf4_lut, sm.fp8_h16, v0, v1);
        if (lane == 0) { out_z[rz] = v0; out_z[rz + step] = v1; }
    }
    if (rz < N_z) {
        float v = pf_wave32_soa_dot(sm.u.xh2, lw.gdn_z_ptr, rz, N_z, K, lw.gdn_z_codec, lane, sm.nf4_lut, sm.fp8_h16);
        if (lane == 0) out_z[rz] = v;
    }

    // 3. 1-block-per-row (256-thread) parallel A & B projections (8x faster than 1-warp tail!)
    const int ab_tot = N_a + N_b;
    for (int ab = bid; ab < ab_tot; ab += G) {
        const bool is_a = (ab < N_a);
        const int row = is_a ? ab : (ab - N_a);
        const uint16_t* w = (is_a ? lw.gdn_a_bf16 : lw.gdn_b_bf16) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (int k = tid << 2; k < K; k += 1024) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
            float4 xv = *reinterpret_cast<const float4*>(d_mixed + k);
            acc = fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        float s = pf_wave32_sum(acc);
        if (lane == 0) sm.red[wid] = s;
        __syncthreads();
        if (wid == 0 && lane == 0) {
            float v = sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                      sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7];
            if (is_a) out_a[row] = v;
            else      out_b[row] = v;
        }
        if (ab + G < ab_tot) __syncthreads();
    }
}

// Stage D2: 64-CU Parallel GDN Recurrence (4 blocks/head for TP=2, 2 blocks/head for TP=1 -> 100% CU saturation!)
// Followed by inline RMSNormGated + FWHT-128 epilogue!
__device__ __forceinline__ void stage_gdn_recurrence(
    const PersistentLayerDesc& lw, const float* qkv, const float* a_proj, const float* b_proj,
    const float* z_gate, float* out_v, int local_kh, int local_vh, float eps,
    PfSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blks_per_head = (local_vh == 16) ? 4 : 2; // 64 blocks total!
    const int active_blks = local_vh * blks_per_head;

    for (int task = bid; task < active_blks; task += G) {
        const int vh = task / blks_per_head;
        const int sub = task % blks_per_head;
        const int kh = vh / (local_vh / local_kh);
        const int key_dim = local_kh * 128;

        // First 128 threads normalize Q and K into sm.u.f32[0..255]
        float* s_q = sm.u.f32;
        float* s_k = sm.u.f32 + 128;
        if (tid < 128) {
            float qj = qkv[kh * 128 + tid];
            float kj = qkv[key_dim + kh * 128 + tid];
            float qsq = pf_wave32_sum(qj * qj);
            float ksq = pf_wave32_sum(kj * kj);
            if (lane == 0) { sm.red[wid] = qsq; sm.red[wid + 4] = ksq; }
            s_q[tid] = qj;
            s_k[tid] = kj;
        }
        __syncthreads();
        const float inv_sqrt_d = 0.08838834764831845f;
        const float q_inv = rsqrtf(sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] + 1e-6f) * inv_sqrt_d;
        const float k_inv = rsqrtf(sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7] + 1e-6f);
        if (tid < 128) {
            s_q[tid] *= q_inv;
            s_k[tid] *= k_inv;
        }
        __syncthreads();

        const float neg_A = -__expf(lw.d_gdn_A_log[vh]);
        const float decay = __expf(neg_A * pf_softplus(a_proj[vh] + lw.d_gdn_dt_bias[vh]));
        const float beta  = 1.0f / (1.0f + __expf(-b_proj[vh]));
        float* S_head = lw.d_gdn_ssm_state + static_cast<size_t>(vh) * 128 * 128;

        // Assign j columns to threads! (256 threads, j_per_blk = 32 or 64 -> 8 or 4 threads/col?
        // Simpler & 100% coalesced: tid < j_per_blk handles col j = sub*j_per_blk + tid, OR 128 threads split i!)
        // Wait: 256 threads = 8 warps! If j_per_blk = 32, 1 thread per col = only 32 threads active.
        // Instead: split i across 8 warps (wid=0..7 handles 16 rows of i each!) -> ALL 256 threads 100% active!!
        if (blks_per_head == 4) {
            const int j = sub * 32 + lane;
            const int i0 = wid * 16;
            float kv_part = 0.0f;
            #pragma unroll 4
            for (int ii = 0; ii < 16; ++ii) {
                kv_part = fmaf(S_head[(i0 + ii) * 128 + j], s_k[i0 + ii], kv_part);
            }
            float* s_mat = sm.u.f32 + 256;
            s_mat[wid * 32 + lane] = kv_part;
            __syncthreads();
            float kv_mem = (s_mat[0*32+lane] + s_mat[1*32+lane] + s_mat[2*32+lane] + s_mat[3*32+lane] +
                            s_mat[4*32+lane] + s_mat[5*32+lane] + s_mat[6*32+lane] + s_mat[7*32+lane]) * decay;
            const float vj = qkv[2 * key_dim + vh * 128 + j];
            const float delta = (vj - kv_mem) * beta;
            float o_part = 0.0f;
            #pragma unroll 4
            for (int ii = 0; ii < 16; ++ii) {
                float s_new = fmaf(s_k[i0 + ii], delta, S_head[(i0 + ii) * 128 + j] * decay);
                S_head[(i0 + ii) * 128 + j] = s_new;
                o_part = fmaf(s_new, s_q[i0 + ii], o_part);
            }
            s_mat[wid * 32 + lane] = o_part;
            __syncthreads();
            if (wid == 0) {
                out_v[vh * 128 + j] = s_mat[0*32+lane] + s_mat[1*32+lane] + s_mat[2*32+lane] + s_mat[3*32+lane] +
                                      s_mat[4*32+lane] + s_mat[5*32+lane] + s_mat[6*32+lane] + s_mat[7*32+lane];
            }
        } else {
            const int j_grp = wid >> 2;
            const int w_sub = wid & 3;
            const int j = sub * 64 + j_grp * 32 + lane;
            const int i0 = w_sub * 32;
            float kv_part = 0.0f;
            #pragma unroll 4
            for (int ii = 0; ii < 32; ++ii) {
                kv_part = fmaf(S_head[(i0 + ii) * 128 + j], s_k[i0 + ii], kv_part);
            }
            float* s_mat = sm.u.f32 + 256;
            s_mat[(j_grp * 4 + w_sub) * 32 + lane] = kv_part;
            __syncthreads();
            float kv_mem = (s_mat[(j_grp*4+0)*32+lane] + s_mat[(j_grp*4+1)*32+lane] +
                            s_mat[(j_grp*4+2)*32+lane] + s_mat[(j_grp*4+3)*32+lane]) * decay;
            const float vj = qkv[2 * key_dim + vh * 128 + j];
            const float delta = (vj - kv_mem) * beta;
            float o_part = 0.0f;
            #pragma unroll 4
            for (int ii = 0; ii < 32; ++ii) {
                float s_new = fmaf(s_k[i0 + ii], delta, S_head[(i0 + ii) * 128 + j] * decay);
                S_head[(i0 + ii) * 128 + j] = s_new;
                o_part = fmaf(s_new, s_q[i0 + ii], o_part);
            }
            s_mat[(j_grp * 4 + w_sub) * 32 + lane] = o_part;
            __syncthreads();
            if (w_sub == 0) {
                out_v[vh * 128 + j] = s_mat[(j_grp*4+0)*32+lane] + s_mat[(j_grp*4+1)*32+lane] +
                                      s_mat[(j_grp*4+2)*32+lane] + s_mat[(j_grp*4+3)*32+lane];
            }
        }
        __syncthreads();
    }
    pf_grid_barrier(bar, sense, G);

    // Epilogue: RMSNormGated(sigmoid) + FWHT-128 in-place on out_v[local_vh * 128] (1 warp/head!)
    for (int vh = bid * 8 + wid; vh < local_vh; vh += G * 8) {
        const int base = vh * 128 + (lane << 2);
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
            y = pf_fwht128_wave32(y, lane, lw.gdn_out_seed);
        }
        *reinterpret_cast<float4*>(out_v + base) = y;
    }
}

// Stage E: Generic SoA GEMV y[N] = x[K] @ W[N, K]^T (K <= 4096, optional inline FWHT-128)
__device__ __forceinline__ void stage_soa_gemv(
    const float* x, const void* w_ptr, Codec codec, uint32_t fwht_seed,
    float* y, int N, int K, PfSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    pf_load_x_to_sh2(x, sm.u.xh2, K, tid, fwht_seed);
    __syncthreads();

    const int step = G * 8;
    int row = bid * 8 + wid;
    for (; row + step < N; row += step * 2) {
        float v0, v1;
        pf_wave32_soa_dot2(sm.u.xh2, w_ptr, row, row + step, N, K, codec, lane, sm.nf4_lut, sm.fp8_h16, v0, v1);
        if (lane == 0) { y[row] = v0; y[row + step] = v1; }
    }
    if (row < N) {
        float v = pf_wave32_soa_dot(sm.u.xh2, w_ptr, row, N, K, codec, lane, sm.nf4_lut, sm.fp8_h16);
        if (lane == 0) y[row] = v;
    }
}

// Stage F1: QSA Indexer Update + Select (block 0) OVERLAPPED with QSA QKV + Deinterleave (blocks 1..G-1)!
__device__ __forceinline__ void stage_qsa_qkv_and_indexer(
    const PersistentLayerDesc& lw, const float* d_mixed, const float* d_idx_qk,
    float* out_q, float* out_gate, float* out_k, float* out_v,
    int32_t* out_sel, int32_t* out_nsel,
    int cur_pos, int K, int local_qh, int head_dim, int idx_compress, int idx_topk,
    int rotary_dim, double rope_theta, float eps,
    PfSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const bool run_indexer = (d_idx_qk != nullptr && lw.idx_qk_ptr != nullptr && lw.idx_tail_k != nullptr);
    if (bid == 0 && run_indexer) {
        // Block 0: Indexer block update + top-k scoring (overlapped with QKV on blocks 1..G-1!)
        const int slot = cur_pos % idx_compress;
        if (tid < 128) {
            lw.idx_tail_k[slot * 128 + tid] = d_idx_qk[512 + tid];
        }
        __syncthreads();
        if (slot == idx_compress - 1) {
            const int blk_id = cur_pos / idx_compress;
            const int blk_start = blk_id * idx_compress;
            float kv = 0.0f;
            if (tid < 128) {
                float avg = 0.0f;
                for (int s = 0; s < idx_compress; ++s) avg += lw.idx_tail_k[s * 128 + tid];
                avg *= (1.0f / static_cast<float>(idx_compress));
                float sq = pf_wave32_sum(avg * avg);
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
                    float ang = static_cast<float>(blk_start) * freq;
                    float s, c; __sincosf(ang, &s, &c);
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
                lw.idx_blk_fp8[static_cast<size_t>(blk_id) * 128 + tid] = pf_f32_to_fp8(kv / sc);
                if (tid == 0) lw.idx_blk_scale[blk_id] = __float2half(sc);
            }
            __syncthreads();
        }

        const int num_complete = (cur_pos + 1) / idx_compress;
        if (num_complete <= idx_topk) {
            if (tid == 0) out_nsel[0] = num_complete;
            for (int b = tid; b < num_complete; b += 256) out_sel[b] = b;
        } else if (num_complete > 2048 && G >= 32 && (idx_topk % G == 0 || idx_topk == 512)) {
            // Defer massive 16K..1M context scan to stage_qsa_indexer_parallel_1m (all G blocks in parallel!)
            if (tid == 0) out_nsel[0] = idx_topk;
        } else {
            float* s_q = sm.u.f32; // [4][128]
            for (int h = 0; h < 4; ++h) {
                float v = 0.0f;
                if (tid < 128) {
                    v = d_idx_qk[h * 128 + tid];
                    float sq = pf_wave32_sum(v * v);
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
                    float ang = static_cast<float>(cur_pos) * freq;
                    float s, c; __sincosf(ang, &s, &c);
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
                    float kv = pf_fp8_to_f32(kp[d]) * sc;
                    h0 = fmaf(s_q[0*128+d], kv, h0);
                    h1 = fmaf(s_q[1*128+d], kv, h1);
                    h2 = fmaf(s_q[2*128+d], kv, h2);
                    h3 = fmaf(s_q[3*128+d], kv, h3);
                }
                float sc_tot = (fmaxf(h0, 0.0f) + fmaxf(h1, 0.0f) + fmaxf(h2, 0.0f) + fmaxf(h3, 0.0f)) * 0.0883883476f;
                if (sc_tot > best_s[0]) {
                    best_s[1] = best_s[0]; best_b[1] = best_b[0];
                    best_s[0] = sc_tot;    best_b[0] = b;
                } else if (sc_tot > best_s[1]) {
                    best_s[1] = sc_tot;    best_b[1] = b;
                }
            }
            if (idx_topk == 512) {
                // O(1) direct write of all 256*2 = 512 strided winners (ZERO 512-iter loop!)
                out_sel[tid * 2 + 0] = best_b[0];
                out_sel[tid * 2 + 1] = best_b[1];
                if (tid == 0) out_nsel[0] = 512;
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
                        out_sel[k] = s_cb[bi];
                        s_cs[bi] = -1e30f;
                    }
                    __syncthreads();
                }
                if (tid == 0) out_nsel[0] = idx_topk;
            }
        }
        return;
    }

    // Blocks 1..G-1 (or all blocks if no indexer, e.g. MTP): QSA Q(deinterleave) + K + V!
    const int eff_bid = run_indexer ? (bid - 1) : bid;
    const int eff_G   = run_indexer ? (G - 1) : G;
    pf_load_x_to_sh2(d_mixed, sm.u.xh2, K, tid, lw.qsa_q_seed);
    __syncthreads();

    const int N_q = local_qh * head_dim * 2;
    const int N_k = lw.qsa_k_rows;
    const int N_v = lw.qsa_v_rows;
    const int tot = N_q + N_k + N_v;
    for (int gr = eff_bid * 8 + wid; gr < tot; gr += eff_G * 8) {
        if (gr < N_q) {
            float v = pf_wave32_soa_dot(sm.u.xh2, lw.qsa_q_ptr, gr, N_q, K, lw.qsa_q_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0) {
                const int h = gr / (head_dim * 2);
                const int rem = gr % (head_dim * 2);
                if (rem < head_dim) out_q[h * head_dim + rem] = v;
                else                out_gate[h * head_dim + (rem - head_dim)] = v;
            }
        } else if (gr < N_q + N_k) {
            int r = gr - N_q;
            float v = pf_wave32_soa_dot(sm.u.xh2, lw.qsa_k_ptr, r, N_k, K, lw.qsa_k_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0) out_k[r] = v;
        } else {
            int r = gr - N_q - N_k;
            float v = pf_wave32_soa_dot(sm.u.xh2, lw.qsa_v_ptr, r, N_v, K, lw.qsa_v_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0) out_v[r] = v;
        }
    }
}

// Phase 4: Multi-Block 1M-Context Parallel Sparse Indexer Scan (all G blocks in parallel -> ~15 us at 1M ctx!)
__device__ __forceinline__ void stage_qsa_indexer_parallel_1m(
    const PersistentLayerDesc& lw, const float* d_idx_qk,
    int32_t* out_sel, int32_t* out_nsel,
    int cur_pos, int idx_compress, int idx_topk,
    int rotary_dim, double rope_theta, float eps,
    PfSmemBase& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_complete = (cur_pos + 1) / idx_compress;
    const int active_g = (G >= 128) ? 128 : ((G >= 64) ? 64 : 32);
    const int per_blk = idx_topk / active_g; // 4 for G=128, 8 for G=64, 16 for G=32
    if (bid < active_g && per_blk > 0 && per_blk * active_g == idx_topk) {
        float* s_q = sm.u.f32; // [4][128]
        for (int h = 0; h < 4; ++h) {
            float v = 0.0f;
            if (tid < 128) {
                v = d_idx_qk[h * 128 + tid];
                float sq = pf_wave32_sum(v * v);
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
                float ang = static_cast<float>(cur_pos) * freq;
                float s, c; __sincosf(ang, &s, &c);
                rv = (tid < half) ? (s_q[h*128+tid]*c - s_q[h*128+pd]*s) : (s_q[h*128+tid]*c + s_q[h*128+pd]*s);
            }
            __syncthreads();
            if (tid < rotary_dim) s_q[h * 128 + tid] = rv;
            __syncthreads();
        }
        const int b0 = static_cast<int>((static_cast<int64_t>(bid) * num_complete) / active_g);
        const int b1 = static_cast<int>((static_cast<int64_t>(bid + 1) * num_complete) / active_g);
        float best_s[2] = {-1e30f, -1e30f};
        int32_t best_b[2] = {-1, -1};
        for (int b = b0 + tid; b < b1; b += 256) {
            const uint8_t* kp = lw.idx_blk_fp8 + static_cast<size_t>(b) * 128;
            const float sc = __half2float(lw.idx_blk_scale[b]);
            float h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            for (int d = 0; d < 128; ++d) {
                float kv = pf_fp8_to_f32(kp[d]) * sc;
                h0 = fmaf(s_q[0*128+d], kv, h0);
                h1 = fmaf(s_q[1*128+d], kv, h1);
                h2 = fmaf(s_q[2*128+d], kv, h2);
                h3 = fmaf(s_q[3*128+d], kv, h3);
            }
            float sc_tot = (fmaxf(h0, 0.0f) + fmaxf(h1, 0.0f) + fmaxf(h2, 0.0f) + fmaxf(h3, 0.0f)) * 0.0883883476f;
            if (sc_tot > best_s[0]) {
                best_s[1] = best_s[0]; best_b[1] = best_b[0];
                best_s[0] = sc_tot;    best_b[0] = b;
            } else if (sc_tot > best_s[1]) {
                best_s[1] = sc_tot;    best_b[1] = b;
            }
        }
        __syncthreads();
        float* s_cs = sm.u.f32;
        int32_t* s_cb = reinterpret_cast<int32_t*>(s_cs + 512);
        float* s_ws = s_cs + 1024;
        int32_t* s_wi = reinterpret_cast<int32_t*>(s_ws + 8);
        s_cs[tid * 2 + 0] = best_s[0]; s_cb[tid * 2 + 0] = best_b[0];
        s_cs[tid * 2 + 1] = best_s[1]; s_cb[tid * 2 + 1] = best_b[1];
        __syncthreads();
        for (int k = 0; k < per_blk; ++k) {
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
                out_sel[bid * per_blk + k] = s_cb[bi];
                s_cs[bi] = -1e30f;
            }
            __syncthreads();
        }
        if (bid == 0 && tid == 0) out_nsel[0] = idx_topk;
    }
}

__device__ __forceinline__ void pf_partial_rope_256(float v[8], int lane, int pos, int rotary_dim, double theta) {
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

// Stage F2: QSA RoPE + KV Cache Quantize & Append (KV_FAST_FP8 compiles away all VQ/QJL bloat!)
template <bool KV_FAST_FP8>
__device__ __forceinline__ void stage_qsa_rope_kv_append(
    const PersistentLayerDesc& lw, float* q_states, const float* k_raw, const float* v_raw,
    KVCodec kv_codec, const __half* cb4, const __half* cb4p, const __half* cb2,
    int cur_pos, int mrope_delta, int local_qh, int local_kvh, int head_dim,
    int rotary_dim, double rope_theta, float eps, PfSmemBase& sm, int bid) {
    const int total_heads = local_qh + 2 * local_kvh;
    if (bid >= total_heads) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int rope_pos = cur_pos + mrope_delta;

    if (bid < local_qh) {
        if (wid != 0) return;
        float* qp = q_states + static_cast<size_t>(bid) * head_dim;
        float v[8]; float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = qp[lane * 8 + i]; sq = fmaf(v[i], v[i], sq); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_rms * (1.0f + lw.d_qsa_q_norm[lane * 8 + i]);
        pf_partial_rope_256(v, lane, rope_pos, rotary_dim, rope_theta);
        #pragma unroll
        for (int i = 0; i < 8; ++i) qp[lane * 8 + i] = v[i];
        return;
    }

    const bool is_k = (bid < local_qh + local_kvh);
    const int kvh = is_k ? (bid - local_qh) : (bid - local_qh - local_kvh);
    const size_t slot = static_cast<size_t>(cur_pos) * local_kvh + kvh;
    uint8_t* dst = is_k ? (lw.kv_k_data + slot * lw.kv_k_stride) : (lw.kv_v_data + slot * lw.kv_v_stride);

    if constexpr (KV_FAST_FP8) {
        if (wid != 0) return;
        const float* sp = is_k ? (k_raw + kvh * head_dim) : (v_raw + kvh * head_dim);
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
            pf_partial_rope_256(v, lane, rope_pos, rotary_dim, rope_theta);
        }
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        float sc = fmaxf(am / 448.0f, 1e-8f);
        float isc = 1.0f / sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = pf_f32_to_fp8(v[i] * isc);
        if (lane == 0) *reinterpret_cast<float*>(dst + 256) = sc;
        return;
    } else {
        uint8_t* qjl = (is_k && lw.kv_k_qjl) ? (lw.kv_k_qjl + slot * (head_dim / 8 + 4)) : nullptr;
        float* s_vn  = sm.u.f32;          // [256]
        float* s_res = sm.u.f32 + 256;    // [256]
        uint32_t* s_cblo = reinterpret_cast<uint32_t*>(sm.u.f32 + 512); // [256]
        uint32_t* s_cbhi = s_cblo + 256;                                 // [256]
        uint8_t*  s_sgn  = reinterpret_cast<uint8_t*>(s_cbhi + 256);     // [64]

        if (kv_codec == KVCodec::ROQ_KV2 && cb4) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4);
            s_cblo[tid] = p[tid * 2 + 0]; s_cbhi[tid] = p[tid * 2 + 1];
        } else if (kv_codec == KVCodec::ROQ_KV3 && cb4p) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4p);
            s_cblo[tid] = p[tid * 2 + 0]; s_cbhi[tid] = p[tid * 2 + 1];
        } else if (kv_codec == KVCodec::ROQ_KV4 && cb2) {
            s_cblo[tid] = reinterpret_cast<const uint32_t*>(cb2)[tid];
        }

        if (wid == 0) {
            const float* sp = is_k ? (k_raw + kvh * head_dim) : (v_raw + kvh * head_dim);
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
                pf_partial_rope_256(v, lane, rope_pos, rotary_dim, rope_theta);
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
                for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = pf_f32_to_fp8(v[i] * isc);
                if (lane == 0) *reinterpret_cast<float*>(dst + 256) = sc;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                pf_fwht256_v8(v, lane);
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
        if (kv_codec == KVCodec::BF16 || kv_codec == KVCodec::FP8) return;

        const float rms = sm.red[0];
        if (kv_codec == KVCodec::ROQ_KV3) {
            if (tid == 0) *reinterpret_cast<float*>(dst + 96) = rms;
            const int q = tid >> 2, sub = tid & 3;
            float v0 = s_vn[q*4+0], v1 = s_vn[q*4+1], v2 = s_vn[q*4+2], v3 = s_vn[q*4+3];
            float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);
            uint8_t s4 = ((v0<0)?1u:0u) | ((v1<0)?2u:0u) | ((v2<0)?4u:0u) | ((v3<0)?8u:0u);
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
                s_res[q*4+0] = v0 - ((s4&1u)?-b0:b0); s_res[q*4+1] = v1 - ((s4&2u)?-b1:b1);
                s_res[q*4+2] = v2 - ((s4&4u)?-b2:b2); s_res[q*4+3] = v3 - ((s4&8u)?-b3:b3);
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
                s_res[q*4+0] = x0-b0; s_res[q*4+1] = x1-b1; s_res[q*4+2] = x2-b2; s_res[q*4+3] = x3-b3;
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
            if (sub == 0) { dst[p] = static_cast<uint8_t>(bk); s_res[p*2+0] = x0-bx0; s_res[p*2+1] = x1-bx1; }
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
            pf_fwht256_v8(res, lane);
            uint8_t bits = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (res[i] >= 0.0f) bits |= (1u << i);
            qjl[lane] = bits;
            if (lane == 0) *reinterpret_cast<float*>(qjl + 32) = res_norm;
        }
    }
}

template <bool KV_FAST_FP8>
__device__ __forceinline__ void pf_decode_kv256(
    const uint8_t* src, int lane, KVCodec kvc,
    const uint32_t* s_cblo, const uint32_t* s_cbhi, float out[8]) {
    if constexpr (KV_FAST_FP8) {
        float sc = *reinterpret_cast<const float*>(src + 256);
        uint32_t q0 = *reinterpret_cast<const uint32_t*>(src + lane * 8);
        uint32_t q1 = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 4);
        out[0] = pf_fp8_to_f32(q0 & 0xFFu) * sc;        out[1] = pf_fp8_to_f32((q0 >> 8) & 0xFFu) * sc;
        out[2] = pf_fp8_to_f32((q0 >> 16) & 0xFFu) * sc; out[3] = pf_fp8_to_f32(q0 >> 24) * sc;
        out[4] = pf_fp8_to_f32(q1 & 0xFFu) * sc;        out[5] = pf_fp8_to_f32((q1 >> 8) & 0xFFu) * sc;
        out[6] = pf_fp8_to_f32((q1 >> 16) & 0xFFu) * sc; out[7] = pf_fp8_to_f32(q1 >> 24) * sc;
    } else if (kvc == KVCodec::FP8) {
        float sc = *reinterpret_cast<const float*>(src + 256);
        uint32_t q0 = *reinterpret_cast<const uint32_t*>(src + lane * 8);
        uint32_t q1 = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 4);
        out[0] = pf_fp8_to_f32(q0 & 0xFFu) * sc;        out[1] = pf_fp8_to_f32((q0 >> 8) & 0xFFu) * sc;
        out[2] = pf_fp8_to_f32((q0 >> 16) & 0xFFu) * sc; out[3] = pf_fp8_to_f32(q0 >> 24) * sc;
        out[4] = pf_fp8_to_f32(q1 & 0xFFu) * sc;        out[5] = pf_fp8_to_f32((q1 >> 8) & 0xFFu) * sc;
        out[6] = pf_fp8_to_f32((q1 >> 16) & 0xFFu) * sc; out[7] = pf_fp8_to_f32(q1 >> 24) * sc;
    } else if (kvc == KVCodec::BF16) {
        const uint16_t* in16 = reinterpret_cast<const uint16_t*>(src);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = pf_bf16_to_f32(in16[lane * 8 + i]);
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

// Stage F3: 8-Warp-Per-Block Flash-Decoding QSA Attention (+ Split-K for total_kv > 256!) + Sigmoid Gate + FWHT-128!
template <bool KV_FAST_FP8>
__device__ __forceinline__ void stage_qsa_attention(
    const PersistentLayerDesc& lw, const float* q_states, const float* q_gate,
    const int32_t* sel_blocks, const int32_t* nsel_ptr,
    float* attn_out, float* splitk_scratch,
    KVCodec kvc, const __half* cb4, const __half* cb4p, const __half* cb2,
    int cur_pos, int local_qh, int local_kvh, int head_dim, int idx_compress, int idx_budget,
    PfSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total_kv = cur_pos + 1;
    const bool rotated = (!KV_FAST_FP8) && (kvc == KVCodec::ROQ_KV4 || kvc == KVCodec::ROQ_KV3 || kvc == KVCodec::ROQ_KV2);
    const bool use_qjl = (!KV_FAST_FP8) && (lw.kv_k_qjl != nullptr) && (kvc == KVCodec::ROQ_KV3 || kvc == KVCodec::ROQ_KV2);
    const bool use_sparse = (sel_blocks != nullptr && nsel_ptr != nullptr && total_kv > idx_budget);

    uint32_t* s_cblo = reinterpret_cast<uint32_t*>(sm.u.f32);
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

    // All 8 warps/block parallelize KV tokens! Split-K across ALL G blocks for BOTH dense & sparse when total_kv > 256!
    const int splits = (total_kv > 256) ? (G / local_qh) : 1;
    const int active_blks = local_qh * splits;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    constexpr float kQjlConst = 0.0783329f;

    if (bid < active_blks) {
        const int qh = bid / splits;
        const int sp = bid % splits;
        const int kvh = qh / (local_qh / local_kvh);

        const float* qp = q_states + static_cast<size_t>(qh) * head_dim;
        float q_reg[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = qp[lane * 8 + i];
        float q_qjl[KV_FAST_FP8 ? 1 : 8];
        if constexpr (!KV_FAST_FP8) {
            if (rotated) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_reg[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                pf_fwht256_v8(q_reg, lane);
                if (use_qjl) {
                    const uint32_t qjl_seed = lw.kv_seed ^ 0xA5A55A5Au;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) q_qjl[i] = q_reg[i] * rademacher_sign(qjl_seed, lane * 8 + i);
                    pf_fwht256_v8(q_qjl, lane);
                }
            }
        }

        float m_max = -FLT_MAX;
        float l_sum = 0.0f;
        float acc_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        auto attend_t = [&](int t_kv) {
            size_t slot = static_cast<size_t>(t_kv) * local_kvh + kvh;
            float k_reg[8], v_reg[8];
            pf_decode_kv256<KV_FAST_FP8>(lw.kv_k_data + slot * lw.kv_k_stride, lane, kvc, s_cblo, s_cbhi, k_reg);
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
            pf_decode_kv256<KV_FAST_FP8>(lw.kv_v_data + slot * lw.kv_v_stride, lane, kvc, s_cblo, s_cbhi, v_reg);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] = fmaf(acc_v[i], exp_old, exp_cur * v_reg[i]);
        };

        if (use_sparse) {
            int nb = nsel_ptr[0];
            int total_sparse = nb * idx_compress;
            int chunk = (total_sparse + splits - 1) / splits;
            int s0 = sp * chunk;
            int s1 = (s0 + chunk < total_sparse) ? (s0 + chunk) : total_sparse;
            for (int si = s0 + wid; si < s1; si += 8) {
                int b_id = sel_blocks[si / idx_compress];
                if (b_id >= 0) {
                    int t_kv = b_id * idx_compress + (si % idx_compress);
                    if (t_kv < total_kv) attend_t(t_kv);
                }
            }
            if (sp == 0 && wid == 0) {
                int tail0 = (total_kv / idx_compress) * idx_compress;
                for (int t = tail0; t < total_kv; ++t) attend_t(t);
            }
        } else {
            int chunk = (total_kv + splits - 1) / splits;
            int t0 = sp * chunk;
            int t1 = (t0 + chunk < total_kv) ? (t0 + chunk) : total_kv;
            for (int t = t0 + wid; t < t1; t += 8) attend_t(t);
        }

        // 8-warp Flash-Decoding merge in LDS (sm.u.f32[0..2063], after s_cblo/s_cbhi are no longer needed!)
        if constexpr (!KV_FAST_FP8) __syncthreads();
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

            if (splits == 1) {
                float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_v[i] *= inv_l;
                if constexpr (!KV_FAST_FP8) {
                    if (rotated) {
                        pf_fwht256_v8(acc_v, lane);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc_v[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                    }
                }
                const float* gp = q_gate + static_cast<size_t>(qh) * head_dim;
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_v[i] *= 1.0f / (1.0f + __expf(-gp[lane * 8 + i]));
                float* op = attn_out + static_cast<size_t>(qh) * head_dim;
                if (lw.qsa_o_seed != 0 && lw.qsa_o_codec != Codec::BF16) {
                    // Warps 1..7 are done; warp 0 safely reuses sm.u.f32[0..255]
                    float* s_o = sm.u.f32;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s_o[lane * 8 + i] = acc_v[i];
                    __threadfence_block();
                    for (int h128 = 0; h128 < 2; ++h128) {
                        float4 fv = *reinterpret_cast<const float4*>(s_o + h128 * 128 + (lane << 2));
                        fv = pf_fwht128_wave32(fv, lane, lw.qsa_o_seed);
                        *reinterpret_cast<float4*>(op + h128 * 128 + (lane << 2)) = fv;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) op[lane * 8 + i] = acc_v[i];
                }
            } else {
                float* dst = splitk_scratch + static_cast<size_t>(bid) * 260;
                if (lane == 0) { dst[0] = m_blk; dst[1] = l_blk; }
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[2 + lane * 8 + i] = acc_v[i];
            }
        }
    }

    if (splits > 1) {
        pf_grid_barrier(bar, sense, G);
        if (bid < local_qh && wid == 0) {
            const int qh = bid;
            float m_glob = -FLT_MAX;
            for (int sp = 0; sp < splits; ++sp) {
                float ms = splitk_scratch[static_cast<size_t>(qh * splits + sp) * 260 + 0];
                m_glob = fmaxf(m_glob, ms);
            }
            float l_glob = 0.0f;
            float acc_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int sp = 0; sp < splits; ++sp) {
                const float* src = splitk_scratch + static_cast<size_t>(qh * splits + sp) * 260;
                float ms = src[0], ls = src[1];
                if (ls > 0.0f) {
                    float w = __expf(ms - m_glob);
                    l_glob = fmaf(ls, w, l_glob);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc_v[i] = fmaf(src[2 + lane * 8 + i], w, acc_v[i]);
                }
            }
            float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] *= inv_l;
            if constexpr (!KV_FAST_FP8) {
                if (rotated) {
                    pf_fwht256_v8(acc_v, lane);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc_v[i] *= rademacher_sign(lw.kv_seed, lane * 8 + i);
                }
            }
            const float* gp = q_gate + static_cast<size_t>(qh) * head_dim;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_v[i] *= 1.0f / (1.0f + __expf(-gp[lane * 8 + i]));
            float* op = attn_out + static_cast<size_t>(qh) * head_dim;
            if (lw.qsa_o_seed != 0 && lw.qsa_o_codec != Codec::BF16) {
                float* s_o = sm.u.f32;
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_o[lane * 8 + i] = acc_v[i];
                __threadfence_block();
                for (int h128 = 0; h128 < 2; ++h128) {
                    float4 fv = *reinterpret_cast<const float4*>(s_o + h128 * 128 + (lane << 2));
                    fv = pf_fwht128_wave32(fv, lane, lw.qsa_o_seed);
                    *reinterpret_cast<float4*>(op + h128 * 128 + (lane << 2)) = fv;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) op[lane * 8 + i] = acc_v[i];
            }
        }
    }
}

// Stage G: 4-Block-Parallel Fused Push-P2P AllReduce + HC Inject + Optional RMSNorm & FWHT-128 (ONE barrier!)
// Block 0 pushes local d_block_out to peer; ALL 4 blocks (bid=0..3) wait on local_flag and run their branch in parallel!
__device__ __forceinline__ void stage_p2p_and_hc_inject(
    const float* d_block_out, float* d_hyper, const float* d_inj_w,
    const float* hc_norm_w, float* d_hyper_norm, float* d_rot,
    int hc_count, int hidden_size, float eps, uint32_t fwht_seed,
    float* p2p_wbuf, const float* p2p_rbuf,
    uint32_t* peer_flag, uint32_t* local_flag, uint32_t& p2p_seq, int slot_stride,
    PfSmemBase& sm, int bid) {
    p2p_seq += 1u;
    if (bid >= hc_count) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t off = static_cast<size_t>(p2p_seq & 1u) * slot_stride;
    __half2* w2 = reinterpret_cast<__half2*>(p2p_wbuf + off);
    const __half2* r2 = reinterpret_cast<const __half2*>(p2p_rbuf + off);
    const int count4 = hidden_size >> 2; // 512 -> 2 float4s/thread!

    float4 loc[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int i = tid + it * 256;
        if (i < count4) {
            float4 v = reinterpret_cast<const float4*>(d_block_out)[i];
            loc[it] = v;
            if (bid == 0) {
                __half2 h0 = __floats2half2_rn(v.x, v.y);
                __half2 h1 = __floats2half2_rn(v.z, v.w);
                uint32_t lo, hi; memcpy(&lo, &h0, 4); memcpy(&hi, &h1, 4);
                reinterpret_cast<uint64_t*>(w2)[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            }
        }
    }
    if (bid == 0) {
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

    // Each block c = bid (0..3) independently injects + RMSNorm + FWHT-128 in 4x parallel!
    const int c = bid;
    float* h_row = d_hyper + static_cast<size_t>(c) * hidden_size;
    const float iw = d_inj_w[c];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int i = tid + it * 256;
        if (i < count4) {
            uint64_t pk = reinterpret_cast<const uint64_t*>(r2)[i];
            uint32_t lo = static_cast<uint32_t>(pk), hi = static_cast<uint32_t>(pk >> 32);
            __half2 h0, h1; memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float4 v = loc[it];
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
    }
    if (hc_norm_w != nullptr) {
        sum_sq = pf_wave32_sum(sum_sq);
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
        float* n_row = d_hyper_norm + static_cast<size_t>(c) * hidden_size;
        float* r_row = d_rot + static_cast<size_t>(c) * hidden_size;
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
            if (fwht_seed != 0) nv = pf_fwht128_wave32(nv, lane, fwht_seed);
            *reinterpret_cast<float4*>(r_row + col_base) = nv;
        }
    }
}

// Stage H1: MoE Router Logits + Shared Gate + Top-8 + Fused FWHT-128 (LDS-cached d_mixed + 2x unroll!)
__device__ __forceinline__ void stage_moe_router(
    const PersistentLayerDesc& lw, const float* d_mixed,
    float* d_rlogits, int32_t* d_topk_ids, float* d_topk_w,
    float* d_shared_gate, float* d_rot,
    int hidden_size, int num_experts, int top_k,
    PfSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total_e = num_experts + ((lw.shared_egate_bf16 && d_shared_gate) ? 1 : 0);

    // Preload d_mixed[0..2047] ONCE into sm.u.f32 (zero redundant L2 reads across warps!)
    for (int i = tid; i < (hidden_size >> 2); i += 256) {
        reinterpret_cast<float4*>(sm.u.f32)[i] = reinterpret_cast<const float4*>(d_mixed)[i];
    }
    __syncthreads();

    for (int e = bid * 8 + wid; e < total_e; e += G * 8) {
        const uint16_t* w = (e < num_experts)
                                ? (lw.moe_router_bf16 + static_cast<size_t>(e) * hidden_size)
                                : lw.shared_egate_bf16;
        float acc = 0.0f;
        int k = lane << 2;
        for (; k + 128 < hidden_size; k += 256) {
            uint64_t w0 = *reinterpret_cast<const uint64_t*>(w + k);
            uint64_t w1 = *reinterpret_cast<const uint64_t*>(w + k + 128);
            float4 x0 = *reinterpret_cast<const float4*>(sm.u.f32 + k);
            float4 x1 = *reinterpret_cast<const float4*>(sm.u.f32 + k + 128);
            acc = fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w0)), x0.x,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w0 >> 16)), x0.y,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w0 >> 32)), x0.z,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w0 >> 48)), x0.w, acc))));
            acc = fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w1)), x1.x,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w1 >> 16)), x1.y,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w1 >> 32)), x1.z,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w1 >> 48)), x1.w, acc))));
        }
        if (k < hidden_size) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(w + k);
            float4 xv = *reinterpret_cast<const float4*>(sm.u.f32 + k);
            acc = fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4)), xv.x,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 16)), xv.y,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 32)), xv.z,
                  fmaf(pf_bf16_to_f32(static_cast<uint16_t>(w4 >> 48)), xv.w, acc))));
        }
        acc = pf_wave32_sum(acc);
        if (lane == 0) {
            if (e < num_experts) d_rlogits[e] = acc;
            else                 d_shared_gate[0] = acc;
        }
    }
    pf_grid_barrier(bar, sense, G);

    // Block 0: softmax + top-8 selection; Block 1: parallel FWHT-128 of d_mixed -> d_rot!
    if (bid == 0) {
        float v = (tid < num_experts) ? d_rlogits[tid] : -FLT_MAX;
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
        float inv_sm = 1.0f / (sm.red[0] + sm.red[1] + sm.red[2] + sm.red[3] +
                               sm.red[4] + sm.red[5] + sm.red[6] + sm.red[7]);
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
            d_topk_ids[tid] = sm.eids[tid];
            d_topk_w[tid]   = sm.ew[tid] * inv8;
        }
    } else if (bid == 1 && lw.moe_gu_seed != 0) {
        const int num_blks = hidden_size >> 7;
        for (int blk = wid; blk < num_blks; blk += 8) {
            const int kb = (blk << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(d_mixed + kb);
            xv = pf_fwht128_wave32(xv, lane, lw.moe_gu_seed);
            *reinterpret_cast<float4*>(d_rot + kb) = xv;
        }
    }
}

// VQ fdot2 helper for EXPERT_MIXED (L2, L3, L4_VQ) using persistent LDS codebooks!
__device__ __forceinline__ float pf_vq_row_dot_h2_lane(
    const pf_f16x2_t* __restrict__ xh2, const void* __restrict__ pay,
    int row, int N, int K, Codec codec,
    const uint32_t* s_cb4_lo, const uint32_t* s_cb4_hi,
    const uint32_t* s_cb4p_lo, const uint32_t* s_cb4p_hi,
    const pf_f16x2_t* s_cb2, int lane) {
    const int num_blocks = K >> 7;
    const size_t rs_bytes = row_scales_padded_bytes(N, codec);
    const float ss = static_cast<const float*>(pay)[row];
    const uint8_t* blk_base = static_cast<const uint8_t*>(pay) + rs_bytes;
    float acc = 0.0f;
    const int blk_sub2 = lane >> 4, pair_in_blk = lane & 15, g2 = pair_in_blk >> 2;

    if (codec == Codec::ROQ_L2) {
        const BlockL2* rb = reinterpret_cast<const BlockL2*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL2* blk = rb + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            float ms = pf_fp8_to_f32(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(xh2 + kh);
            pf_f16x2_t a0, a1, a2, a3, w0, w1, w2, w3;
            memcpy(&a0,&xv.x,4); memcpy(&a1,&xv.y,4); memcpy(&a2,&xv.z,4); memcpy(&a3,&xv.w,4);
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4_lo[id0], h0 = s_cb4_hi[id0], l1 = s_cb4_lo[id1], h1 = s_cb4_hi[id1];
            memcpy(&w0,&l0,4); memcpy(&w1,&h0,4); memcpy(&w2,&l1,4); memcpy(&w3,&h1,4);
            float dot = pf_fdot2(w0, a0, 0.0f); dot = pf_fdot2(w1, a1, dot);
            dot = pf_fdot2(w2, a2, dot);       dot = pf_fdot2(w3, a3, dot);
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* rb = reinterpret_cast<const BlockL3*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        const int sshift2 = (pair_in_blk & 3) << 3;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL3* blk = rb + b + blk_sub2;
            uint16_t idx2 = *reinterpret_cast<const uint16_t*>(blk->idx + (pair_in_blk << 1));
            uint32_t s8 = (blk->signs[g2] >> sshift2) & 0xFFu;
            float ms = pf_fp8_to_f32(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(xh2 + kh);
            pf_f16x2_t a0, a1, a2, a3, w0, w1, w2, w3;
            memcpy(&a0,&xv.x,4); memcpy(&a1,&xv.y,4); memcpy(&a2,&xv.z,4); memcpy(&a3,&xv.w,4);
            uint32_t id0 = idx2 & 0xFFu, id1 = (idx2 >> 8) & 0xFFu;
            uint32_t l0 = s_cb4p_lo[id0] ^ (((s8 & 1u) << 15) | (((s8 >> 1) & 1u) << 31));
            uint32_t h0 = s_cb4p_hi[id0] ^ ((((s8 >> 2) & 1u) << 15) | (((s8 >> 3) & 1u) << 31));
            uint32_t l1 = s_cb4p_lo[id1] ^ ((((s8 >> 4) & 1u) << 15) | (((s8 >> 5) & 1u) << 31));
            uint32_t h1 = s_cb4p_hi[id1] ^ ((((s8 >> 6) & 1u) << 15) | (((s8 >> 7) & 1u) << 31));
            memcpy(&w0,&l0,4); memcpy(&w1,&h0,4); memcpy(&w2,&l1,4); memcpy(&w3,&h1,4);
            float dot = pf_fdot2(w0, a0, 0.0f); dot = pf_fdot2(w1, a1, dot);
            dot = pf_fdot2(w2, a2, dot);       dot = pf_fdot2(w3, a3, dot);
            acc = fmaf(dot, ms, acc);
        }
    } else if (codec == Codec::ROQ_L4_VQ) {
        const BlockL4VQ* rb = reinterpret_cast<const BlockL4VQ*>(blk_base) + static_cast<size_t>(row) * num_blocks;
        for (int b = 0; b + 1 < num_blocks; b += 2) {
            const BlockL4VQ* blk = rb + b + blk_sub2;
            uint32_t idx4 = *reinterpret_cast<const uint32_t*>(blk->idx + (pair_in_blk << 2));
            float ms = pf_fp8_to_f32(blk->micro_scales[g2]);
            const int kh = (((b + blk_sub2) << 7) + (pair_in_blk << 3)) >> 1;
            const uint4 xv = *reinterpret_cast<const uint4*>(xh2 + kh);
            pf_f16x2_t a0, a1, a2, a3;
            memcpy(&a0,&xv.x,4); memcpy(&a1,&xv.y,4); memcpy(&a2,&xv.z,4); memcpy(&a3,&xv.w,4);
            float dot = pf_fdot2(s_cb2[(idx4      )&0xFFu], a0, 0.0f);
            dot = pf_fdot2(s_cb2[(idx4 >>  8)&0xFFu], a1, dot);
            dot = pf_fdot2(s_cb2[(idx4 >> 16)&0xFFu], a2, dot);
            dot = pf_fdot2(s_cb2[(idx4 >> 24)&0xFFu], a3, dot);
            acc = fmaf(dot, ms, acc);
        }
    }
    return acc * ss;
}

// Stage H2: MoE Gate + Up + SwiGLU (8 routed + 1 shared = 9 slots distributed across ALL G blocks!)
template <bool USE_VQ>
__device__ __forceinline__ void stage_moe_gate_up(
    const PersistentLayerDesc& lw, const float* d_rot, const float* d_mixed,
    const int32_t* d_topk_ids, float* d_moe_inter,
    int hidden_size, int local_inter, int top_k,
    PfSmem<USE_VQ>& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slots = lw.shared_gate_ptr ? (top_k + 1) : top_k;
    // Load routed x_rot ONCE into sm.base.u.xh2[0..1023] AND shared x_rot into sm.base.u.xh2[1024..2047]!
    pf_load_x_to_sh2((lw.moe_gu_seed != 0) ? d_rot : d_mixed, sm.base.u.xh2, hidden_size, tid, 0u);
    if (lw.shared_gate_ptr) {
        uint32_t sh_seed = (lw.shared_codec != Codec::BF16) ? lw.shared_gu_seed : 0u;
        pf_load_x_to_sh2(d_mixed, sm.base.u.xh2 + 1024, hidden_size, tid, sh_seed);
    }
    if (tid < top_k) sm.base.eids[tid] = d_topk_ids[tid];
    __syncthreads();

    const int routed_ch = top_k * local_inter;
    const bool fast_shared = (lw.shared_gate_ptr != nullptr && codec_supports_soa(lw.shared_codec));
    const int loop_ch = fast_shared ? routed_ch : (slots * local_inter);
    const ExpertSlice* slices = (lw.moe_gu_codec == Codec::EXPERT_MIXED) ? static_cast<const ExpertSlice*>(lw.moe_gu_ptr) : nullptr;
    const size_t homo_stride = slices ? 0 : matrix_payload_bytes(2 * local_inter, hidden_size, lw.moe_gu_codec);

    for (int idx = bid * 8 + wid; idx < loop_ch; idx += G * 8) {
        const int slot = idx / local_inter;
        const int ch   = idx % local_inter;
        const bool is_sh = (slot == top_k);
        const pf_f16x2_t* xh = is_sh ? (sm.base.u.xh2 + 1024) : sm.base.u.xh2;

        Codec ec;
        const void* g_pay;
        const void* u_pay;
        int N_mat, u_row;
        if (is_sh) {
            ec = lw.shared_codec;
            g_pay = lw.shared_gate_ptr;
            u_pay = lw.shared_up_ptr;
            N_mat = local_inter;
            u_row = ch;
        } else {
            int eid = sm.base.eids[slot];
            ec = slices ? static_cast<Codec>(slices[eid].codec) : lw.moe_gu_codec;
            g_pay = slices ? (static_cast<const uint8_t*>(lw.moe_gu_ptr) + slices[eid].rel_offset)
                           : (static_cast<const uint8_t*>(lw.moe_gu_ptr) + static_cast<size_t>(eid) * homo_stride);
            u_pay = g_pay;
            N_mat = 2 * local_inter;
            u_row = local_inter + ch;
        }

        float gv = 0.0f, uv = 0.0f;
        if (codec_supports_soa(ec)) {
            const size_t rs_bytes = row_scales_padded_bytes(N_mat, ec);
            const float rsg = static_cast<const float*>(g_pay)[ch];
            const float rsu = static_cast<const float*>(u_pay)[u_row];
            const uint4* g_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(g_pay) + rs_bytes);
            const uint4* u_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(u_pay) + rs_bytes);
            float ga = 0.0f, ua = 0.0f;
            if (ec == Codec::ROQ_L4_NF4 || ec == Codec::ROQ_L4_INT) {
                const int u4_r = hidden_size >> 5;
                const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
                const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + static_cast<size_t>(N_mat) * (hidden_size >> 1);
                const uint4* g_qr = g_qb + static_cast<size_t>(ch) * u4_r;
                const uint4* u_qr = u_qb + static_cast<size_t>(u_row) * u4_r;
                const uint8_t* g_msr = g_msb + static_cast<size_t>(ch) * u4_r;
                const uint8_t* u_msr = u_msb + static_cast<size_t>(u_row) * u4_r;
                int g = lane;
                for (; g + 32 < u4_r; g += 64) {
                    uint4 gq0 = g_qr[g],      uq0 = u_qr[g];
                    uint4 gq1 = g_qr[g + 32], uq1 = u_qr[g + 32];
                    uint8_t gm0 = g_msr[g],      um0 = u_msr[g];
                    uint8_t gm1 = g_msr[g + 32], um1 = u_msr[g + 32];
                    const pf_f16x2_t* xp0 = xh + (g << 4);
                    const pf_f16x2_t* xp1 = xh + ((g + 32) << 4);
                    if (ec == Codec::ROQ_L4_NF4) {
                        ga = fmaf(pf_dot32_nf4_u4(gq0, xp0, sm.base.nf4_lut), pf_fp8_to_f32(gm0), ga);
                        ua = fmaf(pf_dot32_nf4_u4(uq0, xp0, sm.base.nf4_lut), pf_fp8_to_f32(um0), ua);
                        ga = fmaf(pf_dot32_nf4_u4(gq1, xp1, sm.base.nf4_lut), pf_fp8_to_f32(gm1), ga);
                        ua = fmaf(pf_dot32_nf4_u4(uq1, xp1, sm.base.nf4_lut), pf_fp8_to_f32(um1), ua);
                    } else {
                        ga = fmaf(pf_dot32_int4_u4(gq0, xp0), pf_fp8_to_f32(gm0), ga);
                        ua = fmaf(pf_dot32_int4_u4(uq0, xp0), pf_fp8_to_f32(um0), ua);
                        ga = fmaf(pf_dot32_int4_u4(gq1, xp1), pf_fp8_to_f32(gm1), ga);
                        ua = fmaf(pf_dot32_int4_u4(uq1, xp1), pf_fp8_to_f32(um1), ua);
                    }
                }
                if (g < u4_r) {
                    uint4 gq = g_qr[g], uq = u_qr[g];
                    float gms = pf_fp8_to_f32(g_msr[g]), ums = pf_fp8_to_f32(u_msr[g]);
                    const pf_f16x2_t* xp = xh + (g << 4);
                    if (ec == Codec::ROQ_L4_NF4) {
                        ga = fmaf(pf_dot32_nf4_u4(gq, xp, sm.base.nf4_lut), gms, ga);
                        ua = fmaf(pf_dot32_nf4_u4(uq, xp, sm.base.nf4_lut), ums, ua);
                    } else {
                        ga = fmaf(pf_dot32_int4_u4(gq, xp), gms, ga);
                        ua = fmaf(pf_dot32_int4_u4(uq, xp), ums, ua);
                    }
                }
            } else {
                const int u4_r = hidden_size >> 4;
                const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + static_cast<size_t>(N_mat) * hidden_size;
                const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + static_cast<size_t>(N_mat) * hidden_size;
                const uint4* g_qr = g_qb + static_cast<size_t>(ch) * u4_r;
                const uint4* u_qr = u_qb + static_cast<size_t>(u_row) * u4_r;
                const uint8_t* g_msr = g_msb + static_cast<size_t>(ch) * (hidden_size >> 5);
                const uint8_t* u_msr = u_msb + static_cast<size_t>(u_row) * (hidden_size >> 5);
                int u = lane;
                for (; u + 32 < u4_r; u += 64) {
                    uint4 gq0 = g_qr[u],      uq0 = u_qr[u];
                    uint4 gq1 = g_qr[u + 32], uq1 = u_qr[u + 32];
                    uint8_t gm0 = g_msr[u >> 1],        um0 = u_msr[u >> 1];
                    uint8_t gm1 = g_msr[(u + 32) >> 1], um1 = u_msr[(u + 32) >> 1];
                    const pf_f16x2_t* xp0 = xh + (u << 3);
                    const pf_f16x2_t* xp1 = xh + ((u + 32) << 3);
                    ga = fmaf(pf_dot16_fp8_u4(gq0, xp0, sm.base.fp8_h16), pf_fp8_to_f32(gm0), ga);
                    ua = fmaf(pf_dot16_fp8_u4(uq0, xp0, sm.base.fp8_h16), pf_fp8_to_f32(um0), ua);
                    ga = fmaf(pf_dot16_fp8_u4(gq1, xp1, sm.base.fp8_h16), pf_fp8_to_f32(gm1), ga);
                    ua = fmaf(pf_dot16_fp8_u4(uq1, xp1, sm.base.fp8_h16), pf_fp8_to_f32(um1), ua);
                }
                if (u < u4_r) {
                    uint4 gq = g_qr[u], uq = u_qr[u];
                    float gms = pf_fp8_to_f32(g_msr[u >> 1]), ums = pf_fp8_to_f32(u_msr[u >> 1]);
                    const pf_f16x2_t* xp = xh + (u << 3);
                    ga = fmaf(pf_dot16_fp8_u4(gq, xp, sm.base.fp8_h16), gms, ga);
                    ua = fmaf(pf_dot16_fp8_u4(uq, xp, sm.base.fp8_h16), ums, ua);
                }
            }
            gv = pf_wave32_sum(ga) * rsg;
            uv = pf_wave32_sum(ua) * rsu;
        } else if constexpr (USE_VQ) {
            gv = pf_wave32_sum(pf_vq_row_dot_h2_lane(xh, g_pay, ch, N_mat, hidden_size, ec,
                                                     sm.cb4_lo, sm.cb4_hi, sm.cb4p_lo, sm.cb4p_hi, sm.cb2, lane));
            uv = pf_wave32_sum(pf_vq_row_dot_h2_lane(xh, u_pay, u_row, N_mat, hidden_size, ec,
                                                     sm.cb4_lo, sm.cb4_hi, sm.cb4p_lo, sm.cb4p_hi, sm.cb2, lane));
        }
        if (lane == 0) d_moe_inter[idx] = pf_silu(gv) * uv;
    }

    // Phase 4: 100%-CU-saturated Shared Expert (eliminates 75%-idle wave tail across all 40 layers!)
    // TP=2 (local_inter=256, G=128): 2 channels/block, 4 warps/channel (gate/up x 2 K-halves = 100% active!)
    // TP=1 (local_inter=512, G=128): 4 channels/block, 2 warps/channel (gate vs up = 100% active!)
    if (fast_shared) {
        const Codec ec = lw.shared_codec;
        const pf_f16x2_t* xh = sm.base.u.xh2 + 1024;
        const size_t rs_bytes = row_scales_padded_bytes(local_inter, ec);
        const float* g_rs = static_cast<const float*>(lw.shared_gate_ptr);
        const float* u_rs = static_cast<const float*>(lw.shared_up_ptr);
        const uint4* g_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(lw.shared_gate_ptr) + rs_bytes);
        const uint4* u_qb = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(lw.shared_up_ptr) + rs_bytes);
        const bool is_4b = (ec == Codec::ROQ_L4_NF4 || ec == Codec::ROQ_L4_INT);
        const int u4_r = is_4b ? (hidden_size >> 5) : (hidden_size >> 4);
        const size_t ms_off = is_4b ? (static_cast<size_t>(local_inter) * (hidden_size >> 1))
                                    : (static_cast<size_t>(local_inter) * hidden_size);
        const uint8_t* g_msb = reinterpret_cast<const uint8_t*>(g_qb) + ms_off;
        const uint8_t* u_msb = reinterpret_cast<const uint8_t*>(u_qb) + ms_off;

        if (local_inter <= 2 * G) {
            // 2 channels per block, 2 warps per (gate or up) row splitting K in half -> 0% idle CUs!
            const int half_u4 = u4_r >> 1;
            for (int ch_base = bid * 2; ch_base < local_inter; ch_base += G * 2) {
                const int local_c = wid >> 2;        // 0 or 1
                const int is_up   = (wid >> 1) & 1;  // 0=gate, 1=up
                const int khalf   = wid & 1;         // 0 or 1
                const int ch = ch_base + local_c;
                float part = 0.0f;
                if (ch < local_inter) {
                    const uint4* qr = (is_up ? u_qb : g_qb) + static_cast<size_t>(ch) * u4_r;
                    const uint8_t* msr = (is_up ? u_msb : g_msb) + static_cast<size_t>(ch) * (hidden_size >> 5);
                    const int g0 = khalf * half_u4;
                    const int g1 = g0 + half_u4;
                    if (is_4b) {
                        for (int g = g0 + lane; g < g1; g += 32) {
                            float d = (ec == Codec::ROQ_L4_NF4)
                                          ? pf_dot32_nf4_u4(qr[g], xh + (g << 4), sm.base.nf4_lut)
                                          : pf_dot32_int4_u4(qr[g], xh + (g << 4));
                            part = fmaf(d, pf_fp8_to_f32(msr[g]), part);
                        }
                    } else {
                        for (int u = g0 + lane; u < g1; u += 32) {
                            part = fmaf(pf_dot16_fp8_u4(qr[u], xh + (u << 3), sm.base.fp8_h16),
                                        pf_fp8_to_f32(msr[u >> 1]), part);
                        }
                    }
                    part = pf_wave32_sum(part);
                }
                if (lane == 0) sm.base.red[wid] = part;
                __syncthreads();
                if (tid < 2) {
                    const int c_out = ch_base + tid;
                    if (c_out < local_inter) {
                        float gv = (sm.base.red[tid * 4 + 0] + sm.base.red[tid * 4 + 1]) * g_rs[c_out];
                        float uv = (sm.base.red[tid * 4 + 2] + sm.base.red[tid * 4 + 3]) * u_rs[c_out];
                        d_moe_inter[routed_ch + c_out] = pf_silu(gv) * uv;
                    }
                }
                if (ch_base + G * 2 < local_inter) __syncthreads();
            }
        } else {
            // 4 channels per block, 1 warp for gate and 1 warp for up -> 100% active on TP=1 (local_inter=512)!
            for (int ch_base = bid * 4; ch_base < local_inter; ch_base += G * 4) {
                const int local_c = wid >> 1; // 0..3
                const int is_up   = wid & 1;  // 0=gate, 1=up
                const int ch = ch_base + local_c;
                float val = 0.0f;
                if (ch < local_inter) {
                    val = pf_wave32_soa_dot(xh, is_up ? lw.shared_up_ptr : lw.shared_gate_ptr,
                                            ch, local_inter, hidden_size, ec, lane,
                                            sm.base.nf4_lut, sm.base.fp8_h16);
                }
                if (lane == 0) sm.base.red[wid] = val;
                __syncthreads();
                if (tid < 4) {
                    const int c_out = ch_base + tid;
                    if (c_out < local_inter) {
                        d_moe_inter[routed_ch + c_out] = pf_silu(sm.base.red[tid * 2 + 0]) * sm.base.red[tid * 2 + 1];
                    }
                }
                if (ch_base + G * 4 < local_inter) __syncthreads();
            }
        }
    }
}

// Stage H3: MoE Down + Inline FWHT-128 + Reduce + Shared Sigmoid -> d_block_out [2048]
template <bool USE_VQ>
__device__ __forceinline__ void stage_moe_down(
    const PersistentLayerDesc& lw, const float* d_moe_inter,
    const int32_t* d_topk_ids, const float* d_topk_w, const float* d_shared_gate,
    float* d_block_out, int hidden_size, int local_inter, int top_k,
    PfSmem<USE_VQ>& sm, int bid, int G) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int slots = lw.shared_down_ptr ? (top_k + 1) : top_k;

    if (tid < top_k) {
        sm.base.eids[tid] = d_topk_ids[tid];
        sm.base.ew[tid]   = d_topk_w[tid];
    } else if (tid == top_k && lw.shared_down_ptr) {
        sm.base.eids[top_k] = -1;
        sm.base.ew[top_k]   = d_shared_gate ? (1.0f / (1.0f + __expf(-d_shared_gate[0]))) : 1.0f;
    }

    // Load all 9 slots of d_moe_inter, apply inline FWHT-128 -> sm.base.u.xh2[slots * (local_inter/2)]!
    const int blks_per_slot = local_inter >> 7;
    const int total_blks = slots * blks_per_slot;
    for (int wb = wid; wb < total_blks; wb += 8) {
        const int s_idx = wb / blks_per_slot;
        const int b_idx = wb % blks_per_slot;
        const int off = s_idx * local_inter + (b_idx << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(d_moe_inter + off);
        uint32_t seed = (s_idx == top_k) ? lw.shared_dn_seed : lw.moe_dn_seed;
        if (seed != 0) xv = pf_fwht128_wave32(xv, lane, seed);
        sm.base.u.xh2[(off >> 1) + 0] = pf_f16x2_t{static_cast<_Float16>(xv.x), static_cast<_Float16>(xv.y)};
        sm.base.u.xh2[(off >> 1) + 1] = pf_f16x2_t{static_cast<_Float16>(xv.z), static_cast<_Float16>(xv.w)};
    }

    // Pre-resolve active expert pointers & partition by codec ONCE per block -> 3x batched HBM prefetch!
    const ExpertSlice* slices = (lw.moe_dn_codec == Codec::EXPERT_MIXED) ? static_cast<const ExpertSlice*>(lw.moe_dn_ptr) : nullptr;
    const size_t homo_stride = slices ? 0 : matrix_payload_bytes(hidden_size, local_inter, lw.moe_dn_codec);
    __syncthreads();
    if (tid == 0) {
        uint8_t nn = 0, nf = 0, no = 0;
        for (int k = 0; k < slots; ++k) {
            Codec ec;
            const void* pay;
            if (k == top_k) {
                ec = lw.shared_codec;
                pay = lw.shared_down_ptr;
            } else {
                int eid = sm.base.eids[k];
                ec = slices ? static_cast<Codec>(slices[eid].codec) : lw.moe_dn_codec;
                pay = slices ? (static_cast<const uint8_t*>(lw.moe_dn_ptr) + slices[eid].rel_offset)
                             : (static_cast<const uint8_t*>(lw.moe_dn_ptr) + static_cast<size_t>(eid) * homo_stride);
            }
            sm.base.e_pay[k] = pay;
            sm.base.e_codec[k] = static_cast<uint8_t>(ec);
            if (ec == Codec::ROQ_L4_NF4)    sm.base.nf4_idx[nn++] = static_cast<uint8_t>(k);
            else if (ec == Codec::ROQ_FP8M) sm.base.fp8_idx[nf++] = static_cast<uint8_t>(k);
            else                            sm.base.oth_idx[no++] = static_cast<uint8_t>(k);
        }
        sm.base.n_nf4 = nn;
        sm.base.n_fp8 = nf;
        sm.base.n_oth = no;
    }
    __syncthreads();

    // 4 rows/Wave32 for inter=256 (8 lanes/row), 2 rows/Wave32 for inter=512 (16 lanes/row)!
    const int rpw = (local_inter == 256) ? 4 : 2;
    const int lpr = (local_inter == 256) ? 8 : 16;
    const int row_sub = lane / lpr;
    const int rlane   = lane & (lpr - 1);
    const size_t rs_bytes_nf4 = row_scales_padded_bytes(hidden_size, Codec::ROQ_L4_NF4);
    const size_t rs_bytes_fp8 = row_scales_padded_bytes(hidden_size, Codec::ROQ_FP8M);
    const size_t ms_off_nf4 = static_cast<size_t>(hidden_size) * (local_inter >> 1);
    const size_t ms_off_fp8 = static_cast<size_t>(hidden_size) * local_inter;
    const int n_nf4 = sm.base.n_nf4;
    const int n_fp8 = sm.base.n_fp8;
    const int n_oth = sm.base.n_oth;

    for (int row_base = (bid * 8 + wid) * rpw; row_base < hidden_size; row_base += G * 8 * rpw) {
        const int row = row_base + row_sub;
        const size_t q_off = static_cast<size_t>(row) * lpr + rlane;
        float total_out = 0.0f;

        // 1. Batched 2-expert-in-flight ROQ_L4_NF4 prefetch (2x MLP, low VGPR!)
        int i = 0;
        for (; i + 1 < n_nf4; i += 2) {
            const int k0 = sm.base.nf4_idx[i + 0], k1 = sm.base.nf4_idx[i + 1];
            const uint8_t* p0 = static_cast<const uint8_t*>(sm.base.e_pay[k0]);
            const uint8_t* p1 = static_cast<const uint8_t*>(sm.base.e_pay[k1]);
            const float ss0 = reinterpret_cast<const float*>(p0)[row];
            const float ss1 = reinterpret_cast<const float*>(p1)[row];
            const uint4 qw0 = reinterpret_cast<const uint4*>(p0 + rs_bytes_nf4)[q_off];
            const uint4 qw1 = reinterpret_cast<const uint4*>(p1 + rs_bytes_nf4)[q_off];
            const uint8_t m0 = (p0 + rs_bytes_nf4 + ms_off_nf4)[q_off];
            const uint8_t m1 = (p1 + rs_bytes_nf4 + ms_off_nf4)[q_off];

            float a0 = pf_dot32_nf4_u4(qw0, sm.base.u.xh2 + static_cast<size_t>(k0) * (local_inter >> 1) + (rlane << 4), sm.base.nf4_lut) * pf_fp8_to_f32(m0);
            float a1 = pf_dot32_nf4_u4(qw1, sm.base.u.xh2 + static_cast<size_t>(k1) * (local_inter >> 1) + (rlane << 4), sm.base.nf4_lut) * pf_fp8_to_f32(m1);
            if (lpr == 16) { a0 += __shfl_down(a0, 8, 32); a1 += __shfl_down(a1, 8, 32); }
            a0 += __shfl_down(a0, 4, 32); a0 += __shfl_down(a0, 2, 32); a0 += __shfl_down(a0, 1, 32);
            a1 += __shfl_down(a1, 4, 32); a1 += __shfl_down(a1, 2, 32); a1 += __shfl_down(a1, 1, 32);
            total_out = fmaf(a0 * ss0, sm.base.ew[k0], fmaf(a1 * ss1, sm.base.ew[k1], total_out));
        }
        for (; i < n_nf4; ++i) {
            const int k = sm.base.nf4_idx[i];
            const uint8_t* p = static_cast<const uint8_t*>(sm.base.e_pay[k]);
            const float ss = reinterpret_cast<const float*>(p)[row];
            const uint4 qw = reinterpret_cast<const uint4*>(p + rs_bytes_nf4)[q_off];
            const float ms = pf_fp8_to_f32((p + rs_bytes_nf4 + ms_off_nf4)[q_off]);
            float acc = pf_dot32_nf4_u4(qw, sm.base.u.xh2 + static_cast<size_t>(k) * (local_inter >> 1) + (rlane << 4), sm.base.nf4_lut) * ms;
            if (lpr == 16) acc += __shfl_down(acc, 8, 32);
            acc += __shfl_down(acc, 4, 32); acc += __shfl_down(acc, 2, 32); acc += __shfl_down(acc, 1, 32);
            total_out = fmaf(acc * ss, sm.base.ew[k], total_out);
        }

        // 2. Batched 2-expert-in-flight ROQ_FP8M prefetch (4 uint4 loads in flight!)
        int f = 0;
        for (; f + 1 < n_fp8; f += 2) {
            const int k0 = sm.base.fp8_idx[f + 0], k1 = sm.base.fp8_idx[f + 1];
            const uint8_t* p0 = static_cast<const uint8_t*>(sm.base.e_pay[k0]);
            const uint8_t* p1 = static_cast<const uint8_t*>(sm.base.e_pay[k1]);
            const float ss0 = reinterpret_cast<const float*>(p0)[row];
            const float ss1 = reinterpret_cast<const float*>(p1)[row];
            const uint4* qr0 = reinterpret_cast<const uint4*>(p0 + rs_bytes_fp8) + static_cast<size_t>(row) * (lpr * 2);
            const uint4* qr1 = reinterpret_cast<const uint4*>(p1 + rs_bytes_fp8) + static_cast<size_t>(row) * (lpr * 2);
            const int u0 = rlane * 2;
            uint4 q0a = qr0[u0 + 0], q0b = qr0[u0 + 1];
            uint4 q1a = qr1[u0 + 0], q1b = qr1[u0 + 1];
            uint8_t m0 = (p0 + rs_bytes_fp8 + ms_off_fp8)[q_off];
            uint8_t m1 = (p1 + rs_bytes_fp8 + ms_off_fp8)[q_off];
            const pf_f16x2_t* xh0 = sm.base.u.xh2 + static_cast<size_t>(k0) * (local_inter >> 1);
            const pf_f16x2_t* xh1 = sm.base.u.xh2 + static_cast<size_t>(k1) * (local_inter >> 1);
            float d0 = (pf_dot16_fp8_u4(q0a, xh0 + ((u0 + 0) << 3), sm.base.fp8_h16) +
                        pf_dot16_fp8_u4(q0b, xh0 + ((u0 + 1) << 3), sm.base.fp8_h16)) * pf_fp8_to_f32(m0);
            float d1 = (pf_dot16_fp8_u4(q1a, xh1 + ((u0 + 0) << 3), sm.base.fp8_h16) +
                        pf_dot16_fp8_u4(q1b, xh1 + ((u0 + 1) << 3), sm.base.fp8_h16)) * pf_fp8_to_f32(m1);
            if (lpr == 16) { d0 += __shfl_down(d0, 8, 32); d1 += __shfl_down(d1, 8, 32); }
            d0 += __shfl_down(d0, 4, 32); d0 += __shfl_down(d0, 2, 32); d0 += __shfl_down(d0, 1, 32);
            d1 += __shfl_down(d1, 4, 32); d1 += __shfl_down(d1, 2, 32); d1 += __shfl_down(d1, 1, 32);
            total_out = fmaf(d0 * ss0, sm.base.ew[k0], fmaf(d1 * ss1, sm.base.ew[k1], total_out));
        }
        for (; f < n_fp8; ++f) {
            const int k = sm.base.fp8_idx[f];
            const uint8_t* p = static_cast<const uint8_t*>(sm.base.e_pay[k]);
            const float ss = reinterpret_cast<const float*>(p)[row];
            const uint4* qr = reinterpret_cast<const uint4*>(p + rs_bytes_fp8) + static_cast<size_t>(row) * (lpr * 2);
            const int u0 = rlane * 2;
            uint4 qa = qr[u0 + 0], qb = qr[u0 + 1];
            const float ms = pf_fp8_to_f32((p + rs_bytes_fp8 + ms_off_fp8)[q_off]);
            const pf_f16x2_t* xh_slot = sm.base.u.xh2 + static_cast<size_t>(k) * (local_inter >> 1);
            float d = (pf_dot16_fp8_u4(qa, xh_slot + ((u0 + 0) << 3), sm.base.fp8_h16) +
                       pf_dot16_fp8_u4(qb, xh_slot + ((u0 + 1) << 3), sm.base.fp8_h16)) * ms;
            if (lpr == 16) d += __shfl_down(d, 8, 32);
            d += __shfl_down(d, 4, 32); d += __shfl_down(d, 2, 32); d += __shfl_down(d, 1, 32);
            total_out = fmaf(d * ss, sm.base.ew[k], total_out);
        }

        // 3. Remaining codecs (ROQ_L4_INT or VQ L2/L3/L4_VQ)
        for (int o = 0; o < n_oth; ++o) {
            const int k = sm.base.oth_idx[o];
            const float w = sm.base.ew[k];
            const Codec ec = static_cast<Codec>(sm.base.e_codec[k]);
            const void* pay = sm.base.e_pay[k];
            const pf_f16x2_t* xh_slot = sm.base.u.xh2 + static_cast<size_t>(k) * (local_inter >> 1);
            if (ec == Codec::ROQ_L4_INT) {
                const uint8_t* p = static_cast<const uint8_t*>(pay);
                const float ss = reinterpret_cast<const float*>(p)[row];
                const uint4 qw = reinterpret_cast<const uint4*>(p + rs_bytes_nf4)[q_off];
                const float ms = pf_fp8_to_f32((p + rs_bytes_nf4 + ms_off_nf4)[q_off]);
                float acc = pf_dot32_int4_u4(qw, xh_slot + (rlane << 4)) * ms;
                if (lpr == 16) acc += __shfl_down(acc, 8, 32);
                acc += __shfl_down(acc, 4, 32); acc += __shfl_down(acc, 2, 32); acc += __shfl_down(acc, 1, 32);
                total_out = fmaf(acc * ss, w, total_out);
            } else if constexpr (USE_VQ) {
                for (int sr = 0; sr < rpw; ++sr) {
                    const int rr = row_base + sr;
                    if (rr < hidden_size) {
                        float d = pf_vq_row_dot_h2_lane(xh_slot, pay, rr, hidden_size, local_inter, ec,
                                                        sm.cb4_lo, sm.cb4_hi, sm.cb4p_lo, sm.cb4p_hi, sm.cb2, lane);
                        float s = __shfl(pf_wave32_sum(d), 0, 32);
                        if (row_sub == sr && rlane == 0) total_out = fmaf(s, w, total_out);
                    }
                }
            }
        }
        if (rlane == 0 && row < hidden_size) d_block_out[row] = total_out;
    }
}

// Stage I: PLE Layer 1 (dequant 16 rows + key/val proj + gate + dilated conv1d residual add!)
__device__ __forceinline__ void stage_ple_layer1(
    const PersistentDecodeArgs* args, const PersistentLayerDesc& lw,
    PfSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // 1. Dequant 16 n-gram rows (128-dim each -> d_ple_emb[2048]) on blocks 0..1
    if (bid < 2) {
        uint64_t* s_cb64 = reinterpret_cast<uint64_t*>(sm.u.f32);
        __half2*  s_cb2  = reinterpret_cast<__half2*>(sm.u.f32);
        if (args->ple_codec == Codec::ROQ_NG2 && args->cb_4d)          s_cb64[tid] = reinterpret_cast<const uint64_t*>(args->cb_4d)[tid];
        else if (args->ple_codec == Codec::ROQ_NG3 && args->cb_4d_pos) s_cb64[tid] = reinterpret_cast<const uint64_t*>(args->cb_4d_pos)[tid];
        else if (args->ple_codec == Codec::ROQ_NG4 && args->cb_2d)     s_cb2[tid]  = reinterpret_cast<const __half2*>(args->cb_2d)[tid];
        __syncthreads();
        const int row_id = bid * 8 + wid;
        float v[4];
        if (args->ple_codec == Codec::ROQ_NG2) {
            const BlockNG2* blk = reinterpret_cast<const BlockNG2*>(args->ple_staging + static_cast<size_t>(row_id) * sizeof(BlockNG2));
            __half hs; memcpy(&hs, &blk->scale_fp16, 2); float sc = __half2float(hs);
            uint64_t raw = s_cb64[blk->idx[lane]];
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            __half2 h0, h1; memcpy(&h0,&lo,4); memcpy(&h1,&hi,4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            v[0]=f0.x*sc; v[1]=f0.y*sc; v[2]=f1.x*sc; v[3]=f1.y*sc;
            pf_fwht128_inv_v4(v, lane, args->ple_seed);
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
            pf_fwht128_inv_v4(v, lane, args->ple_seed);
        } else if (args->ple_codec == Codec::ROQ_NG4) {
            const BlockNG4* blk = reinterpret_cast<const BlockNG4*>(args->ple_staging + static_cast<size_t>(row_id) * sizeof(BlockNG4));
            __half hs; memcpy(&hs, &blk->scale_fp16, 2); float sc = __half2float(hs);
            float2 f0 = __half22float2(s_cb2[blk->idx[lane * 2 + 0]]);
            float2 f1 = __half22float2(s_cb2[blk->idx[lane * 2 + 1]]);
            v[0]=f0.x*sc; v[1]=f0.y*sc; v[2]=f1.x*sc; v[3]=f1.y*sc;
            pf_fwht128_inv_v4(v, lane, args->ple_seed);
        } else {
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(args->ple_staging + static_cast<size_t>(row_id) * 256);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = pf_bf16_to_f32(sp[lane * 4 + i]);
        }
        *reinterpret_cast<float4*>(args->d_ple_emb + row_id * 128 + (lane << 2)) = make_float4(v[0], v[1], v[2], v[3]);
    }
    pf_grid_barrier(bar, sense, G);

    // 2. Fused ple_key_proj ([8192, 2048]) + ple_val_proj ([2048, 2048]) sharing s_xh2!
    const int H = args->hidden_size;
    const int HC = args->hc_count;
    pf_load_x_to_sh2(args->d_ple_emb, sm.u.xh2, H, tid, lw.ple_key_seed);
    __syncthreads();
    const int Nk = HC * H;
    const int Nv = H;
    for (int gr = bid * 8 + wid; gr < Nk + Nv; gr += G * 8) {
        if (gr < Nk) {
            float v = pf_wave32_soa_dot(sm.u.xh2, lw.ple_key_ptr, gr, Nk, H, lw.ple_key_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0) args->d_ple_k[gr] = v;
        } else {
            int r = gr - Nk;
            float v = pf_wave32_soa_dot(sm.u.xh2, lw.ple_val_ptr, r, Nv, H, lw.ple_val_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0) args->d_ple_v[r] = v;
        }
    }
    pf_grid_barrier(bar, sense, G);

    // 3. PLE gate (blocks 0..3 for 4 branches)
    if (bid < HC) {
        const int c = bid;
        const size_t base = static_cast<size_t>(c) * H;
        const float* wk = lw.d_ple_norm_k + base;
        const float* wq = lw.d_ple_norm_q + base;
        const float* wc = lw.d_ple_norm_c + base;
        float ksq = 0.0f, qsq = 0.0f;
        for (int d = tid; d < H; d += 256) {
            float kv = args->d_ple_k[base + d], qv = args->d_hyper[base + d];
            ksq = fmaf(kv, kv, ksq); qsq = fmaf(qv, qv, qsq);
        }
        ksq = pf_wave32_sum(ksq); qsq = pf_wave32_sum(qsq);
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
            float kn = args->d_ple_k[base + d] * inv_k * (1.0f + wk[d]);
            float qn = args->d_hyper[base + d] * inv_q * (1.0f + wq[d]);
            dot = fmaf(kn, qn, dot);
            float vv = args->d_ple_v[d];
            vsq = fmaf(vv, vv, vsq);
        }
        dot = pf_wave32_sum(dot); vsq = pf_wave32_sum(vsq);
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
            float gv = sig * args->d_ple_v[d];
            args->d_ple_gv[base + d] = gv;
            args->d_ple_gn[base + d] = gv * inv_gv * (1.0f + wc[d]);
        }
    }
    pf_grid_barrier(bar, sense, G);

    // 4. Dilated depthwise conv1d (k=4, d=3 -> state_len=9) + residual add across all blocks!
    const int ch_tot = HC * H;
    for (int ch = bid * 256 + tid; ch < ch_tot; ch += G * 256) {
        float* cs = lw.d_ple_conv_st + ch * 9;
        const float* cw = lw.d_ple_conv_w + ch * 4;
        float r0 = cs[0], r1 = cs[1], r2 = cs[2], r3 = cs[3], r4 = cs[4],
              r5 = cs[5], r6 = cs[6], r7 = cs[7], r8 = cs[8];
        float r9 = args->d_ple_gn[ch];
        float acc = fmaf(r0, cw[0], fmaf(r3, cw[1], fmaf(r6, cw[2], r9 * cw[3])));
        args->d_hyper[ch] += args->d_ple_gv[ch] + pf_silu(acc);
        cs[0]=r1; cs[1]=r2; cs[2]=r3; cs[3]=r4; cs[4]=r5; cs[5]=r6; cs[6]=r7; cs[7]=r8; cs[8]=r9;
    }
}

// Stage J: Fused lm_head + Zero-VRAM-Write Block-Local Argmax! (580+ GB/s!)
__device__ __forceinline__ void stage_lm_head_argmax(
    const float* d_mixed, const void* lm_ptr, Codec lm_codec, uint32_t lm_seed,
    int local_vocab, int K,
    float* d_argmax_vals, int32_t* d_argmax_idx, float* d_out_val, int32_t* d_out_idx,
    PfSmemBase& sm, int bid, int G, uint32_t* bar, uint32_t& sense) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    pf_load_x_to_sh2(d_mixed, sm.u.xh2, K, tid, lm_seed);
    __syncthreads();

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    if (lm_codec == Codec::ROQ_L4_NF4 || lm_codec == Codec::ROQ_FP8M) {
        const int step = G * 8;
        int row = bid * 8 + wid;
        for (; row + step < local_vocab; row += step * 2) {
            float v0, v1;
            pf_wave32_soa_dot2(sm.u.xh2, lm_ptr, row, row + step, local_vocab, K, lm_codec, lane, sm.nf4_lut, sm.fp8_h16, v0, v1);
            if (lane == 0) {
                if (v0 > best_v) { best_v = v0; best_i = row; }
                if (v1 > best_v) { best_v = v1; best_i = row + step; }
            }
        }
        if (row < local_vocab) {
            float val = pf_wave32_soa_dot(sm.u.xh2, lm_ptr, row, local_vocab, K, lm_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0 && val > best_v) { best_v = val; best_i = row; }
        }
    } else {
        for (int row = bid * 8 + wid; row < local_vocab; row += G * 8) {
            float val = pf_wave32_soa_dot(sm.u.xh2, lm_ptr, row, local_vocab, K, lm_codec, lane, sm.nf4_lut, sm.fp8_h16);
            if (lane == 0 && val > best_v) { best_v = val; best_i = row; }
        }
    }

    __syncthreads();
    int32_t* s_bidx = reinterpret_cast<int32_t*>(sm.u.f32);
    if (lane == 0) { sm.red[wid] = best_v; s_bidx[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sm.red[0]; int32_t bi = s_bidx[0];
        for (int i = 1; i < 8; ++i) if (sm.red[i] > bv) { bv = sm.red[i]; bi = s_bidx[i]; }
        d_argmax_vals[bid] = bv;
        d_argmax_idx[bid]  = bi;
    }
    pf_grid_barrier(bar, sense, G);

    if (bid == 0) {
        float cv = (tid < G) ? d_argmax_vals[tid] : -FLT_MAX;
        int32_t ci = (tid < G) ? d_argmax_idx[tid] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(cv, off, 32);
            int32_t pi = __shfl_down(ci, off, 32);
            if (pv > cv) { cv = pv; ci = pi; }
        }
        if (lane == 0) { sm.red[wid] = cv; s_bidx[wid] = ci; }
        __syncthreads();
        if (tid == 0) {
            float bv = sm.red[0]; int32_t bi = s_bidx[0];
            for (int i = 1; i < 8; ++i) if (sm.red[i] > bv) { bv = sm.red[i]; bi = s_bidx[i]; }
            d_out_val[0] = bv;
            d_out_idx[0] = bi;
        }
    }
}

__device__ __forceinline__ const PersistentDecodeArgs* pf_nolicm(const PersistentDecodeArgs* p) {
    const PersistentDecodeArgs* out = p;
    asm volatile("" : "+s"(out));
    return out;
}

// ============================================================================
// MAIN PERSISTENT COOPERATIVE 40-LAYER DECODE MEGA-KERNEL (1 LAUNCH / TOKEN!)
// On ROCm/HIP gfx1201, __launch_bounds__(256, 8) requests 8 waves/SIMD (<=128 VGPRs),
// unlocking 128 resident WGs (2 WGs/CU = 100% HBM latency hiding)!
// ============================================================================
template <bool USE_VQ, bool KV_FAST_FP8>
__global__ __launch_bounds__(256, 8)
void roq_persistent_decode_kernel(const PersistentDecodeArgs* __restrict__ args) {
    __shared__ PfSmem<USE_VQ> sm;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int G   = gridDim.x;

    // 1. Initialize persistent LUTs & codebooks ONCE for all 40 layers!
    sm.base.nf4_lut[tid] = pf_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                                      static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    {
        _Float16 h = static_cast<_Float16>(pf_fp8_to_f32(static_cast<uint8_t>(tid)));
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
        if (args->cb_2d) {
            sm.cb2[tid] = reinterpret_cast<const pf_f16x2_t*>(args->cb_2d)[tid];
        }
    }
    __syncthreads();

    uint32_t* bar = args->d_grid_bar;
    uint32_t sense = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    uint32_t p2p_seq = (args->tp_size == 2 && args->p2p_seq_dev) ? args->p2p_seq_dev[0] : 0u;
    const int tok_id  = args->d_tok_id[0];
    const int cur_pos = args->d_pos[0];
    const int H = args->hidden_size;
    const int HC = args->hc_count;
    const int H_HC = HC * H;

    uint64_t* prof = (bid == 0 && tid == 0) ? args->d_prof_ns : nullptr;
    uint64_t t0 = 0, t1 = 0;
    auto prof_tick = [&](int slot) {
        if (prof) { t1 = pf_clock(); prof[slot] += (t1 - t0); t0 = t1; }
    };
    if (prof) { for (int i = 0; i < 16; ++i) prof[i] = 0; t0 = pf_clock(); }

    // 2. Embedding lookup -> d_hyper [8192]
    stage_embed(args->embed_ptr, args->embed_codec, args->embed_seed, args->full_vocab,
                tok_id, args->d_hyper, H, HC, bid, G);
    pf_grid_barrier(bar, sense, G);
    prof_tick(0); // 0: embed

    bool next_hc_prefused = false;

    // 3. All 40 Qwen4-35B-A3B Layers inside ONE kernel launch!
    const int num_layers = args->num_layers;
    for (int l = 0; l < num_layers; ++l) {
        const PersistentDecodeArgs* a = pf_nolicm(args);
        const PersistentLayerDesc& lw = a->layers[l];

        if (lw.has_ple) {
            next_hc_prefused = false;
            stage_ple_layer1(a, lw, sm.base, bid, G, bar, sense);
            pf_grid_barrier(bar, sense, G);
            prof_tick(1); // 1: ple
        }

        // --- Attention/GDN HC Pre ---
        {
            const PersistentDecodeArgs* ah = pf_nolicm(args);
            const PersistentLayerDesc& lwh = ah->layers[l];
            if (!next_hc_prefused) {
                stage_hc_inject_norm_fwht(ah->d_hyper, nullptr, nullptr, lwh.attn_hc.d_hc_norm,
                                          ah->d_hyper_norm, ah->d_rot, HC, H, ah->rms_eps,
                                          lwh.attn_hc.down_seed, sm.base, bid);
                pf_grid_barrier(bar, sense, G);
            }
            next_hc_prefused = false;

            stage_hc_down_inject(lwh.attn_hc, ah->d_rot, ah->d_hyper_norm,
                                 ah->d_hc_down, ah->d_hc_inj_w, ah->d_rlogits, H_HC, HC, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);

            stage_hc_up_mix(lwh.attn_hc, ah->d_hc_down, ah->d_hyper_norm,
                            ah->d_mixed, ah->d_hc_inj_w, ah->d_rlogits, HC, H, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(2); // 2: hc
        }

        // --- Sequence Mixing: GDN (30 layers) or QSA (10 layers) ---
        if (!lw.is_full_attn) {
            const PersistentDecodeArgs* ag = pf_nolicm(args);
            const PersistentLayerDesc& lwg = ag->layers[l];
            stage_gdn_qkvzab(lwg, ag->d_mixed, ag->d_qkv_conv, ag->d_z, ag->d_a, ag->d_b,
                             H, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(3); // 3: gdn_qkv

            stage_gdn_recurrence(lwg, ag->d_qkv_conv, ag->d_a, ag->d_b, ag->d_z, ag->d_attn_out,
                                 ag->local_kh, ag->local_vh, ag->rms_eps, sm.base, bid, G, bar, sense);
            pf_grid_barrier(bar, sense, G);
            prof_tick(4); // 4: gdn_rec

            stage_soa_gemv(ag->d_attn_out, lwg.gdn_out_ptr, lwg.gdn_out_codec, 0u,
                           ag->d_block_out, H, lwg.gdn_out_cols, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(5); // 5: gdn_out
        } else {
            const PersistentDecodeArgs* aq = pf_nolicm(args);
            const PersistentLayerDesc& lwq = aq->layers[l];
            stage_soa_gemv(aq->d_mixed, lwq.idx_qk_ptr, lwq.idx_qk_codec, lwq.idx_qk_seed,
                           aq->d_idx_qk, 640, H, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);

            stage_qsa_qkv_and_indexer(lwq, aq->d_mixed, aq->d_idx_qk,
                                      aq->d_qsa_q, aq->d_qsa_gate, aq->d_qsa_k, aq->d_qsa_v,
                                      aq->d_idx_sel, aq->d_idx_nsel,
                                      cur_pos, H, aq->local_qh, aq->head_dim,
                                      aq->idx_compress, aq->idx_topk, aq->rotary_dim,
                                      aq->rope_theta, aq->rms_eps, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);

            if ((cur_pos + 1) / aq->idx_compress > 2048 && lwq.idx_blk_fp8 != nullptr) {
                stage_qsa_indexer_parallel_1m(lwq, aq->d_idx_qk, aq->d_idx_sel, aq->d_idx_nsel,
                                              cur_pos, aq->idx_compress, aq->idx_topk,
                                              aq->rotary_dim, aq->rope_theta, aq->rms_eps,
                                              sm.base, bid, G);
                pf_grid_barrier(bar, sense, G);
            }

            stage_qsa_rope_kv_append<KV_FAST_FP8>(lwq, aq->d_qsa_q, aq->d_qsa_k, aq->d_qsa_v,
                                                  aq->kv_codec, aq->cb_4d, aq->cb_4d_pos, aq->cb_2d,
                                                  cur_pos, aq->mrope_delta, aq->local_qh, aq->local_kvh,
                                                  aq->head_dim, aq->rotary_dim, aq->rope_theta, aq->rms_eps,
                                                  sm.base, bid);
            pf_grid_barrier(bar, sense, G);

            stage_qsa_attention<KV_FAST_FP8>(lwq, aq->d_qsa_q, aq->d_qsa_gate,
                                             aq->d_idx_sel, aq->d_idx_nsel, aq->d_attn_out, aq->d_qkv,
                                             aq->kv_codec, aq->cb_4d, aq->cb_4d_pos, aq->cb_2d,
                                             cur_pos, aq->local_qh, aq->local_kvh, aq->head_dim,
                                             aq->idx_compress, aq->idx_budget, sm.base, bid, G, bar, sense);
            pf_grid_barrier(bar, sense, G);

            stage_soa_gemv(aq->d_attn_out, lwq.qsa_o_ptr, lwq.qsa_o_codec, 0u,
                           aq->d_block_out, H, lwq.qsa_o_cols, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(6); // 6: qsa_all
        }

        // --- Fused Push-P2P AllReduce (TP=2) + HC Inject + mlp_hc RMSNorm & FWHT-128 (1 barrier!) ---
        {
            const PersistentDecodeArgs* ap = pf_nolicm(args);
            const PersistentLayerDesc& lwp = ap->layers[l];
            if (ap->tp_size == 2) {
                stage_p2p_and_hc_inject(ap->d_block_out, ap->d_hyper, ap->d_hc_inj_w,
                                        lwp.mlp_hc.d_hc_norm, ap->d_hyper_norm, ap->d_rot,
                                        HC, H, ap->rms_eps, lwp.mlp_hc.down_seed,
                                        ap->p2p_wbuf, ap->p2p_rbuf,
                                        ap->p2p_peer_flag, ap->p2p_local_flag, p2p_seq,
                                        ap->p2p_slot_stride, sm.base, bid);
                pf_grid_barrier(bar, sense, G);
                prof_tick(7); // 7: p2p+inject
            } else {
                stage_hc_inject_norm_fwht(ap->d_hyper, ap->d_block_out, ap->d_hc_inj_w,
                                          lwp.mlp_hc.d_hc_norm, ap->d_hyper_norm, ap->d_rot,
                                          HC, H, ap->rms_eps, lwp.mlp_hc.down_seed, sm.base, bid);
                pf_grid_barrier(bar, sense, G);
            }

            // --- MoE HC Pre ---
            stage_hc_down_inject(lwp.mlp_hc, ap->d_rot, ap->d_hyper_norm,
                                 ap->d_hc_down, ap->d_hc_inj_w, ap->d_rlogits, H_HC, HC, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);

            stage_hc_up_mix(lwp.mlp_hc, ap->d_hc_down, ap->d_hyper_norm,
                            ap->d_mixed, ap->d_hc_inj_w, ap->d_rlogits, HC, H, sm.base, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(2); // 2: hc
        }

        // --- MoE Router + Gate/Up + Down ---
        {
            const PersistentDecodeArgs* am = pf_nolicm(args);
            const PersistentLayerDesc& lwm = am->layers[l];
            stage_moe_router(lwm, am->d_mixed, am->d_rlogits, am->d_topk_ids, am->d_topk_w,
                             am->d_shared_gate, am->d_rot, H, am->num_experts, am->top_k,
                             sm.base, bid, G, bar, sense);
            pf_grid_barrier(bar, sense, G);
            prof_tick(8); // 8: moe_router

            stage_moe_gate_up<USE_VQ>(lwm, am->d_rot, am->d_mixed, am->d_topk_ids, am->d_moe_inter,
                                      H, am->local_inter, am->top_k, sm, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(9); // 9: moe_gu

            stage_moe_down<USE_VQ>(lwm, am->d_moe_inter, am->d_topk_ids, am->d_topk_w, am->d_shared_gate,
                                   am->d_block_out, H, am->local_inter, am->top_k, sm, bid, G);
            pf_grid_barrier(bar, sense, G);
            prof_tick(10); // 10: moe_dn
        }

        // --- Fused Push-P2P AllReduce (TP=2) + HC Inject + next HC RMSNorm & FWHT-128 (1 barrier!) ---
        {
            const PersistentDecodeArgs* an = pf_nolicm(args);
            const PersistentHCDesc* next_hc = nullptr;
            if (l + 1 < num_layers) {
                if (!an->layers[l + 1].has_ple) next_hc = &an->layers[l + 1].attn_hc;
            } else {
                next_hc = &an->final_mixer;
            }
            next_hc_prefused = (next_hc != nullptr);

            if (an->tp_size == 2) {
                stage_p2p_and_hc_inject(an->d_block_out, an->d_hyper, an->d_hc_inj_w,
                                        next_hc ? next_hc->d_hc_norm : nullptr,
                                        an->d_hyper_norm, an->d_rot,
                                        HC, H, an->rms_eps, next_hc ? next_hc->down_seed : 0u,
                                        an->p2p_wbuf, an->p2p_rbuf,
                                        an->p2p_peer_flag, an->p2p_local_flag, p2p_seq,
                                        an->p2p_slot_stride, sm.base, bid);
                pf_grid_barrier(bar, sense, G);
                prof_tick(7); // 7: p2p+inject
            } else {
                if (next_hc != nullptr) {
                    stage_hc_inject_norm_fwht(an->d_hyper, an->d_block_out, an->d_hc_inj_w,
                                              next_hc->d_hc_norm, an->d_hyper_norm, an->d_rot,
                                              HC, H, an->rms_eps, next_hc->down_seed, sm.base, bid);
                } else {
                    for (int idx = bid * 256 + tid; idx < H_HC; idx += G * 256) {
                        int c = idx / H;
                        int d = idx % H;
                        an->d_hyper[idx] = fmaf(an->d_block_out[d], an->d_hc_inj_w[c], an->d_hyper[idx]);
                    }
                }
                pf_grid_barrier(bar, sense, G);
                prof_tick(2); // 2: hc
            }
        }
    }

    // 4. Optional save d_last_hidden [8192] for MTP drafter!
    if (args->save_last_hidden && args->d_last_hidden != nullptr) {
        for (int i = bid * 256 + tid; i < (H_HC >> 2); i += G * 256) {
            reinterpret_cast<float4*>(args->d_last_hidden)[i] = reinterpret_cast<const float4*>(args->d_hyper)[i];
        }
    }

    // 5. Final Mixer -> Fused lm_head + Argmax (ZERO d_logits VRAM write!)
    stage_hc_down_inject(args->final_mixer, args->d_rot, args->d_hyper_norm,
                         args->d_hc_down, nullptr, nullptr, H_HC, HC, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    stage_hc_up_mix(args->final_mixer, args->d_hc_down, args->d_hyper_norm,
                    args->d_mixed, nullptr, nullptr, HC, H, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);
    prof_tick(2);

    stage_lm_head_argmax(args->d_mixed, args->lm_head_ptr, args->lm_head_codec, args->lm_head_seed,
                         args->local_vocab, H, args->d_argmax_vals, args->d_argmax_idx,
                         args->d_out_val, args->d_out_idx, sm.base, bid, G, bar, sense);
    prof_tick(11); // 11: lm_head

    pf_grid_barrier(bar, sense, G);
    if (bid == 0 && tid == 0) {
        __hip_atomic_store(bar + 1, sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (args->tp_size == 2 && args->p2p_seq_dev) *args->p2p_seq_dev = p2p_seq;
    }
}

// ============================================================================
// PERSISTENT 1-LAUNCH MTP DRAFTER MEGA-KERNEL (Step 4!)
// ============================================================================
template <bool USE_VQ, bool KV_FAST_FP8>
__global__ __launch_bounds__(256, 8)
void roq_persistent_mtp_draft_kernel(const PersistentMtpArgs* __restrict__ args) {
    __shared__ PfSmem<USE_VQ> sm;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bid = blockIdx.x;
    const int G   = gridDim.x;

    sm.base.nf4_lut[tid] = pf_f16x2_t{static_cast<_Float16>(kRoqNF4Levels[tid & 15]),
                                      static_cast<_Float16>(kRoqNF4Levels[(tid >> 4) & 15])};
    {
        _Float16 h = static_cast<_Float16>(pf_fp8_to_f32(static_cast<uint8_t>(tid)));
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
        if (args->cb_2d) sm.cb2[tid] = reinterpret_cast<const pf_f16x2_t*>(args->cb_2d)[tid];
    }
    __syncthreads();

    uint32_t* bar = args->d_grid_bar;
    uint32_t sense = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    uint32_t p2p_seq = (args->tp_size == 2 && args->p2p_seq_dev) ? args->p2p_seq_dev[0] : 0u;
    const int tok_id  = args->d_tok_id[0];
    const int cur_pos = args->d_pos[0];
    const int H = args->hidden_size;
    const int HC = args->hc_count;
    const int H_HC = HC * H;

    // 1. Embed token -> d_ple_v[2048]
    stage_embed(args->embed_ptr, args->embed_codec, args->embed_seed, args->full_vocab,
                tok_id, args->d_ple_v, H, 1, bid, G);
    pf_grid_barrier(bar, sense, G);

    // 2. RMSNorm(emb) on block 0 + Grouped RMSNorm(d_last_hidden) on blocks 1..4 IN PARALLEL!
    if (bid == 0) {
        float sq = 0.0f;
        for (int i = tid; i < H; i += 256) { float v = args->d_ple_v[i]; sq = fmaf(v, v, sq); }
        sq = pf_wave32_sum(sq);
        if (lane == 0) sm.base.red[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            float t = sm.base.red[0]+sm.base.red[1]+sm.base.red[2]+sm.base.red[3]+
                      sm.base.red[4]+sm.base.red[5]+sm.base.red[6]+sm.base.red[7];
            sm.base.red[0] = rsqrtf(t / static_cast<float>(H) + args->rms_eps);
        }
        __syncthreads();
        float inv = sm.base.red[0];
        for (int i = tid; i < H; i += 256) {
            args->d_ple_emb[i] = args->d_ple_v[i] * inv * (1.0f + args->d_pre_norm_emb[i]);
        }
    } else if (bid <= HC) {
        const int c = bid - 1;
        const float* x = args->d_last_hidden + static_cast<size_t>(c) * H;
        float* o = args->d_hyper_norm + static_cast<size_t>(c) * H;
        float sq = 0.0f;
        for (int i = tid; i < H; i += 256) { float v = x[i]; sq = fmaf(v, v, sq); }
        sq = pf_wave32_sum(sq);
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
    pf_grid_barrier(bar, sense, G);

    // 3. fc_emb(d_ple_emb) -> d_ple_v, then fc_hid(d_hyper_norm[c]) + d_ple_v -> d_hyper[c]!
    stage_soa_gemv(args->d_ple_emb, args->fc_emb_ptr, args->fc_emb_codec, args->fc_emb_seed,
                   args->d_ple_v, H, H, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    for (int c = 0; c < HC; ++c) {
        stage_soa_gemv(args->d_hyper_norm + static_cast<size_t>(c) * H,
                       args->fc_hid_ptr, args->fc_hid_codec, args->fc_hid_seed,
                       args->d_hyper + static_cast<size_t>(c) * H, H, H, sm.base, bid, G);
        pf_grid_barrier(bar, sense, G);
    }
    for (int idx = bid * 256 + tid; idx < H_HC; idx += G * 256) {
        args->d_hyper[idx] += args->d_ple_v[idx % H];
    }
    pf_grid_barrier(bar, sense, G);

    // 4. MTP Layer 0 (QSA + MoE)
    const PersistentLayerDesc& lw = args->layer0;
    stage_hc_inject_norm_fwht(args->d_hyper, nullptr, nullptr, lw.attn_hc.d_hc_norm,
                              args->d_hyper_norm, args->d_rot, HC, H, args->rms_eps,
                              lw.attn_hc.down_seed, sm.base, bid);
    pf_grid_barrier(bar, sense, G);
    stage_hc_down_inject(lw.attn_hc, args->d_rot, args->d_hyper_norm,
                         args->d_hc_down, args->d_hc_inj_w, args->d_rlogits, H_HC, HC, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);
    stage_hc_up_mix(lw.attn_hc, args->d_hc_down, args->d_hyper_norm,
                    args->d_mixed, args->d_hc_inj_w, args->d_rlogits, HC, H, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    stage_qsa_qkv_and_indexer(lw, args->d_mixed, nullptr,
                              args->d_qsa_q, args->d_qsa_gate, args->d_qsa_k, args->d_qsa_v,
                              nullptr, nullptr, cur_pos, H, args->local_qh, args->head_dim,
                              4, 512, args->rotary_dim, args->rope_theta, args->rms_eps,
                              sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    stage_qsa_rope_kv_append<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_k, args->d_qsa_v,
                                          args->kv_codec, args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                          cur_pos, 0, args->local_qh, args->local_kvh,
                                          args->head_dim, args->rotary_dim, args->rope_theta, args->rms_eps,
                                          sm.base, bid);
    pf_grid_barrier(bar, sense, G);

    stage_qsa_attention<KV_FAST_FP8>(lw, args->d_qsa_q, args->d_qsa_gate, nullptr, nullptr,
                                     args->d_attn_out, args->d_qkv, args->kv_codec,
                                     args->cb_4d, args->cb_4d_pos, args->cb_2d,
                                     cur_pos, args->local_qh, args->local_kvh, args->head_dim,
                                     4, 10000000, sm.base, bid, G, bar, sense);
    pf_grid_barrier(bar, sense, G);

    stage_soa_gemv(args->d_attn_out, lw.qsa_o_ptr, lw.qsa_o_codec, 0u,
                   args->d_block_out, H, lw.qsa_o_cols, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    if (args->tp_size == 2) {
        stage_p2p_and_hc_inject(args->d_block_out, args->d_hyper, args->d_hc_inj_w,
                                lw.mlp_hc.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                HC, H, args->rms_eps, lw.mlp_hc.down_seed,
                                args->p2p_wbuf, args->p2p_rbuf,
                                args->p2p_peer_flag, args->p2p_local_flag, p2p_seq,
                                args->p2p_slot_stride, sm.base, bid);
    } else {
        stage_hc_inject_norm_fwht(args->d_hyper, args->d_block_out, args->d_hc_inj_w,
                                  lw.mlp_hc.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                  HC, H, args->rms_eps, lw.mlp_hc.down_seed, sm.base, bid);
    }
    pf_grid_barrier(bar, sense, G);

    stage_hc_down_inject(lw.mlp_hc, args->d_rot, args->d_hyper_norm,
                         args->d_hc_down, args->d_hc_inj_w, args->d_rlogits, H_HC, HC, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);
    stage_hc_up_mix(lw.mlp_hc, args->d_hc_down, args->d_hyper_norm,
                    args->d_mixed, args->d_hc_inj_w, args->d_rlogits, HC, H, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    stage_moe_router(lw, args->d_mixed, args->d_rlogits, args->d_topk_ids, args->d_topk_w,
                     args->d_shared_gate, args->d_rot, H, args->num_experts, args->top_k,
                     sm.base, bid, G, bar, sense);
    pf_grid_barrier(bar, sense, G);

    stage_moe_gate_up<USE_VQ>(lw, args->d_rot, args->d_mixed, args->d_topk_ids, args->d_moe_inter,
                              H, args->local_inter, args->top_k, sm, bid, G);
    pf_grid_barrier(bar, sense, G);

    stage_moe_down<USE_VQ>(lw, args->d_moe_inter, args->d_topk_ids, args->d_topk_w, args->d_shared_gate,
                           args->d_block_out, H, args->local_inter, args->top_k, sm, bid, G);
    pf_grid_barrier(bar, sense, G);

    if (args->tp_size == 2) {
        stage_p2p_and_hc_inject(args->d_block_out, args->d_hyper, args->d_hc_inj_w,
                                args->final_mixer.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                HC, H, args->rms_eps, args->final_mixer.down_seed,
                                args->p2p_wbuf, args->p2p_rbuf,
                                args->p2p_peer_flag, args->p2p_local_flag, p2p_seq,
                                args->p2p_slot_stride, sm.base, bid);
    } else {
        stage_hc_inject_norm_fwht(args->d_hyper, args->d_block_out, args->d_hc_inj_w,
                                  args->final_mixer.d_hc_norm, args->d_hyper_norm, args->d_rot,
                                  HC, H, args->rms_eps, args->final_mixer.down_seed, sm.base, bid);
    }
    pf_grid_barrier(bar, sense, G);

    // Save updated 4-branch hyper state [8192] for chained drafting!
    for (int i = bid * 256 + tid; i < (H_HC >> 2); i += G * 256) {
        reinterpret_cast<float4*>(args->d_last_hidden)[i] = reinterpret_cast<const float4*>(args->d_hyper)[i];
    }

    stage_hc_down_inject(args->final_mixer, args->d_rot, args->d_hyper_norm,
                         args->d_hc_down, nullptr, nullptr, H_HC, HC, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);
    stage_hc_up_mix(args->final_mixer, args->d_hc_down, args->d_hyper_norm,
                    args->d_mixed, nullptr, nullptr, HC, H, sm.base, bid, G);
    pf_grid_barrier(bar, sense, G);

    stage_lm_head_argmax(args->d_mixed, args->lm_head_ptr, args->lm_head_codec, args->lm_head_seed,
                         args->local_vocab, H, args->d_argmax_vals, args->d_argmax_idx,
                         args->d_out_val, args->d_out_idx, sm.base, bid, G, bar, sense);

    pf_grid_barrier(bar, sense, G);
    if (bid == 0 && tid == 0) {
        __hip_atomic_store(bar + 1, sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (args->tp_size == 2 && args->p2p_seq_dev) *args->p2p_seq_dev = p2p_seq;
    }
}

} // namespace

static int compute_safe_pers_grid(const hipDeviceProp_t& prop, const hipFuncAttributes& attr, int max_blks) {
    // On gfx1201 (RDNA 4): 1536 VGPRs per SIMD32, 4 SIMD32s per WGP, 1 WG(256T) = 8 waves = 2 waves/SIMD!
    // At regs <= 192: 1536 / 192 = 8 waves/SIMD = 4 WGs/WGP -> 128 co-resident WGs (2 WGs/CU)!
    int aligned_regs = ((attr.numRegs + 7) & ~7);
    int max_waves_per_simd = (aligned_regs > 0) ? (1536 / aligned_regs) : 8;
    int vgpr_blks_per_wgp = (attr.numRegs > 192) ? 2 : (max_waves_per_simd / 2);
    int safe_blks = (vgpr_blks_per_wgp < max_blks) ? vgpr_blks_per_wgp : max_blks;
    if (safe_blks < 1) safe_blks = 1;
    int chosen = prop.multiProcessorCount * safe_blks;
    if (chosen > 128) chosen = 128;
    if (chosen < 32)  chosen = 32;
    return chosen;
}

int persistent_decode_grid_size(bool use_vq, KVCodec kv_codec) {
    if (const char* env = std::getenv("ROQ_PERS_GRID")) {
        int g = std::atoi(env);
        if (g >= 16 && g <= 192) return g;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    hipDeviceProp_t prop{};
    ROQ_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    hipFuncAttributes attr{};
    int max_blks = 1;
    const bool fp8_kv = (kv_codec == KVCodec::FP8);
    if (use_vq && fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_decode_kernel<true, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_decode_kernel<true, true>, 256, 0));
    } else if (use_vq && !fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_decode_kernel<true, false>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_decode_kernel<true, false>, 256, 0));
    } else if (!use_vq && fp8_kv) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_decode_kernel<false, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_decode_kernel<false, true>, 256, 0));
    } else {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_decode_kernel<false, false>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_decode_kernel<false, false>, 256, 0));
    }
    int chosen = compute_safe_pers_grid(prop, attr, max_blks);
    static bool printed = false;
    if (!printed && std::getenv("ROQ_PERS_PROF")) {
        printed = true;
        fprintf(stderr, "[PersistentDecode] vq=%d fp8kv=%d MP=%d max_blks=%d regs=%d lds=%zu local=%zu -> grid=%d\n",
                (int)use_vq, (int)fp8_kv, prop.multiProcessorCount, max_blks, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, chosen);
    }
    return chosen;
}

void launch_persistent_decode(const PersistentDecodeArgs* d_args, bool use_vq, KVCodec kv_codec,
                              int grid_blocks, hipStream_t stream) {
    const bool fp8_kv = (kv_codec == KVCodec::FP8);
    if (use_vq && fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_decode_kernel<true, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else if (use_vq && !fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_decode_kernel<true, false>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else if (!use_vq && fp8_kv) {
        hipLaunchKernelGGL((roq_persistent_decode_kernel<false, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else {
        hipLaunchKernelGGL((roq_persistent_decode_kernel<false, false>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    }
}

int persistent_mtp_grid_size(bool use_vq) {
    if (const char* env = std::getenv("ROQ_PERS_GRID")) {
        int g = std::atoi(env);
        if (g >= 16 && g <= 192) return g;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    hipDeviceProp_t prop{};
    ROQ_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    hipFuncAttributes attr{};
    int max_blks = 1;
    if (use_vq) {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_mtp_draft_kernel<true, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_mtp_draft_kernel<true, true>, 256, 0));
    } else {
        ROQ_HIP_CHECK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(roq_persistent_mtp_draft_kernel<false, true>)));
        ROQ_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, roq_persistent_mtp_draft_kernel<false, true>, 256, 0));
    }
    int chosen = compute_safe_pers_grid(prop, attr, max_blks);
    static bool printed = false;
    if (!printed && std::getenv("ROQ_PERS_PROF")) {
        printed = true;
        fprintf(stderr, "[PersistentMtp] MP=%d max_blks=%d regs=%d lds=%zu local=%zu -> grid=%d\n",
                prop.multiProcessorCount, max_blks, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, chosen);
    }
    return chosen;
}

void launch_persistent_mtp_draft(const PersistentMtpArgs* d_args, bool use_vq,
                                 int grid_blocks, hipStream_t stream) {
    if (use_vq) {
        hipLaunchKernelGGL((roq_persistent_mtp_draft_kernel<true, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    } else {
        hipLaunchKernelGGL((roq_persistent_mtp_draft_kernel<false, true>), dim3(grid_blocks), dim3(256), 0, stream, d_args);
    }
}

} // namespace roq
