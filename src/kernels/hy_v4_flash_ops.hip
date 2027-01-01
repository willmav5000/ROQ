// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hy_v4_flash_kernels.h"
#include "roq/ft_codecs.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace roq {

namespace {

using hy4_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using hy4_fp32x8_t = float  __attribute__((ext_vector_type(8)));

// ============================================================================
// Device Numeric Helpers (100% AMD RDNA 4 gfx1201 Wave32, SCR=0B / SPILL=0)
// ============================================================================

__device__ __forceinline__ float hy4_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t hy4_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float2 hy4_fp8x2_to_f32x2(uint16_t packed2) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint32_t src = static_cast<uint32_t>(packed2) << 16;
    const auto r = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(src), true);
    return make_float2(r[0], r[1]);
#else
    uint8_t lo = static_cast<uint8_t>(packed2 & 0xFFu);
    uint8_t hi = static_cast<uint8_t>((packed2 >> 8) & 0xFFu);
    auto cvt = [](uint8_t b) -> float {
        uint32_t sign = (b >> 7) & 1u;
        uint32_t exp  = (b >> 3) & 0xFu;
        uint32_t mant = b & 0x7u;
        float val = (exp == 0) ? (static_cast<float>(mant) * 0.001953125f)
                  : ((exp == 15 && mant == 7) ? 0.0f : __uint_as_float(((exp + 120u) << 23) | (mant << 20)));
        return sign ? -val : val;
    };
    return make_float2(cvt(lo), cvt(hi));
#endif
}

__device__ __forceinline__ float hy4_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 5.877471754111438e-39f;
    if (u == 255) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint8_t hy4_f32_to_ue8m0_ceil(float amax_scaled) {
    if (amax_scaled <= 5.877471754111438e-39f) return 0;
    uint32_t bits = __float_as_uint(amax_scaled);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float hy4_fp8_e4m3fn_to_f32(uint8_t b) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t src = static_cast<uint32_t>(b);
    float out;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(out) : "v"(src));
    return out;
#else
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val;
    if (exp == 0) {
        val = static_cast<float>(mant) * 0.001953125f;
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        uint32_t f_bits = ((exp + 120u) << 23) | (mant << 20);
        val = __uint_as_float(f_bits);
    }
    return sign ? -val : val;
#endif
}

__device__ __forceinline__ uint8_t hy4_f32_to_fp8_e4m3fn(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.015625f) {
        int m = __float2int_rn(ax * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return sign | 0x08u;
        return sign | static_cast<uint8_t>(m);
    }
    uint32_t abits = __float_as_uint(ax);
    int exp = static_cast<int>((abits >> 23) & 0xFFu) - 120;
    uint32_t rem = abits & 0x7FFFFFu;
    uint32_t mant = rem >> 20;
    uint32_t tail = rem & 0xFFFFFu;
    if (tail > 0x80000u || (tail == 0x80000u && (mant & 1u))) {
        ++mant;
        if (mant == 8u) {
            mant = 0;
            ++exp;
        }
    }
    if (exp >= 15 && mant >= 7u) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((exp << 3) | mant);
}

__device__ __forceinline__ float hy4_wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float hy4_wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float hy4_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nw   = (blockDim.x + 31) >> 5;
    v = hy4_wave_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (static_cast<int>(threadIdx.x) < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = hy4_wave_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float hy4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hy4_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Compute Interleaved 3D MRoPE angle for pair j in [0, rope_dim/2):
// mrope_section = [12, 10, 10]: j%3==1 && j<30 -> pos_h; j%3==2 && j<30 -> pos_w; else pos_t
__device__ __forceinline__ void hy4_mrope_cos_sin(int j, int rope_dim, float theta,
                                                  int pos_t, int pos_h, int pos_w,
                                                  float& out_c, float& out_s) {
    int pos = pos_t;
    if (j < 30) {
        int rem = j % 3;
        if (rem == 1) pos = pos_h;
        else if (rem == 2) pos = pos_w;
    }
    float inv_freq = powf(theta, -static_cast<float>(2 * j) / static_cast<float>(rope_dim));
    float angle = static_cast<float>(pos) * inv_freq;
    __sincosf(angle, &out_s, &out_c);
}

// ============================================================================
// 1. Embedding Lookup + Repeat Across hc_mult = 4 Streams
// ============================================================================

__global__ void hy4_embed_bf16_repeat_hc_kernel(const uint16_t* __restrict__ embed_w,
                                                const int32_t* __restrict__ tokens,
                                                float* __restrict__ hc_streams,
                                                int T, int H, int hc_mult) {
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    const uint16_t* row = embed_w + static_cast<int64_t>(tok) * H;
    float* out_t = hc_streams + static_cast<int64_t>(t) * hc_mult * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = hy4_bf16_to_f32(row[d]);
        for (int k = 0; k < hc_mult; ++k) out_t[k * H + d] = v;
    }
}

__global__ void hy4_repeat_hc_from_fp32_kernel(const float* __restrict__ emb_in,
                                               float* __restrict__ hc_streams,
                                               int T, int H, int hc_mult) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = emb_in + static_cast<int64_t>(t) * H;
    float* out_t = hc_streams + static_cast<int64_t>(t) * hc_mult * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = row[d];
        for (int k = 0; k < hc_mult; ++k) out_t[k * H + d] = v;
    }
}

// ============================================================================
// 2. Standard RMSNorm (eps = 1e-5)
// ============================================================================

__global__ void hy4_rmsnorm_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ out,
                                   int T, int D, float eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = x + static_cast<int64_t>(t) * D;
    float* dst = out + static_cast<int64_t>(t) * D;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = row[i];
        sq += v * v;
    }
    float rstd = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(D) + eps);
    if (w != nullptr) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = row[i] * rstd * w[i];
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = row[i] * rstd;
    }
}

// ============================================================================
// 3. Identity Hyper-Connection Pre (Fused Mix + Collapse + Optional RMSNorm)
//    - T <= 8: 64-CU Split-K float4 vectorized (16x faster than 1-CU decode!)
//    - T >  8: float4 vectorized per-token block (saturates all CUs directly!)
// ============================================================================

__global__ __launch_bounds__(256)
void hy4_ihc_pre_splitk_kernel(const float* __restrict__ hc_streams,
                               const float* __restrict__ hc_fn,
                               float* __restrict__ partials,
                               int T, int flat_dim, int ksplit) {
    __shared__ float smem[8];
    __shared__ float smem_sq[8];

    const int bm = blockIdx.x;
    const int m  = bm / ksplit;      // 0..7
    const int ks = bm - m * ksplit;  // 0..ksplit-1
    const int t  = blockIdx.y;
    if (m >= 8 || t >= T) return;

    const int flat4 = flat_dim >> 2;
    const int k0 = (flat4 * ks) / ksplit;
    const int k1 = (flat4 * (ks + 1)) / ksplit;

    const float4* x4  = reinterpret_cast<const float4*>(hc_streams + static_cast<int64_t>(t) * flat_dim);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<int64_t>(m) * flat_dim);

    float acc = 0.0f;
    float sq  = 0.0f;
    const bool do_sq = (m == 0);
    for (int k = k0 + threadIdx.x; k < k1; k += 256) {
        float4 xv = x4[k];
        float4 fv = fn4[k];
        acc = fmaf(xv.x, fv.x, fmaf(xv.y, fv.y, fmaf(xv.z, fv.z, fmaf(xv.w, fv.w, acc))));
        if (do_sq) {
            sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
        }
    }

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    acc = hy4_wave_sum(acc);
    if (lane == 0) smem[wid] = acc;
    if (do_sq) {
        sq = hy4_wave_sum(sq);
        if (lane == 0) smem_sq[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = hy4_wave_sum(v);
        if (lane == 0) {
            partials[(static_cast<int64_t>(t) * 9 + m) * ksplit + ks] = v;
        }
        if (do_sq) {
            float vs = (lane < 8) ? smem_sq[lane] : 0.0f;
            vs = hy4_wave_sum(vs);
            if (lane == 0) {
                partials[(static_cast<int64_t>(t) * 9 + 8) * ksplit + ks] = vs;
            }
        }
    }
}

__global__ __launch_bounds__(512)
void hy4_ihc_pre_finish_kernel(const float* __restrict__ hc_streams,
                               const float* __restrict__ partials,
                               const float* __restrict__ hc_base,
                               const float* __restrict__ hc_scale,
                               const float* __restrict__ norm_w,
                               float* __restrict__ post_out,
                               float* __restrict__ sub_in_out,
                               int T, int H, int ksplit, float hc_mag,
                               float rms_eps, float hc_eps) {
    __shared__ float s_pre[4];
    __shared__ float s_wave[16];
    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int flat_dim = 4 * H;
    const int H4 = H >> 2;

    if (wid == 0 && lane < 9) {
        const float* pt = partials + static_cast<int64_t>(t) * 9 * ksplit + lane * ksplit;
        float sum = 0.0f;
        for (int ks = 0; ks < ksplit; ++ks) sum += pt[ks];
        s_wave[lane] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        float inv_rms = rsqrtf(s_wave[8] / static_cast<float>(flat_dim) + rms_eps);
        float sc_pre  = hc_scale[0];
        float sc_post = hc_scale[1];
        s_pre[0] = hy4_sigmoid(s_wave[0] * inv_rms * sc_pre + hc_base[0]) + hc_eps;
        s_pre[1] = hy4_sigmoid(s_wave[1] * inv_rms * sc_pre + hc_base[1]) + hc_eps;
        s_pre[2] = hy4_sigmoid(s_wave[2] * inv_rms * sc_pre + hc_base[2]) + hc_eps;
        s_pre[3] = hy4_sigmoid(s_wave[3] * inv_rms * sc_pre + hc_base[3]) + hc_eps;
        float* po = post_out + static_cast<int64_t>(t) * 4;
        po[0] = hc_mag * hy4_sigmoid(s_wave[4] * inv_rms * sc_post + hc_base[4]) + hc_eps;
        po[1] = hc_mag * hy4_sigmoid(s_wave[5] * inv_rms * sc_post + hc_base[5]) + hc_eps;
        po[2] = hc_mag * hy4_sigmoid(s_wave[6] * inv_rms * sc_post + hc_base[6]) + hc_eps;
        po[3] = hc_mag * hy4_sigmoid(s_wave[7] * inv_rms * sc_post + hc_base[7]) + hc_eps;
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float4* f0 = reinterpret_cast<const float4*>(hc_streams + static_cast<int64_t>(t) * flat_dim);
    const float4* f1 = f0 + H4;
    const float4* f2 = f1 + H4;
    const float4* f3 = f2 + H4;
    float4* dst4 = reinterpret_cast<float4*>(sub_in_out + static_cast<int64_t>(t) * H);

    // H=3072 -> H4=768 -> at most 2 float4s per thread (supports up to H=8192 with 4 regs, SCR=0B!)
    float4 reg[4];
    float sub_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 512;
        if (i < H4) {
            float4 a0 = f0[i], a1 = f1[i], a2 = f2[i], a3 = f3[i];
            float4 v = make_float4(
                fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x))),
                fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y))),
                fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z))),
                fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w))));
            reg[k] = v;
            if (norm_w != nullptr) {
                sub_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sub_sq))));
            } else {
                dst4[i] = v;
            }
        }
    }

    if (norm_w != nullptr) {
        sub_sq = hy4_wave_sum(sub_sq);
        if (lane == 0) s_wave[wid] = sub_sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_wave[lane] : 0.0f;
            tot = hy4_wave_sum(tot);
            if (lane == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(H) + rms_eps);
        }
        __syncthreads();
        const float rstd = s_wave[0];
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 v = reg[k];
                float4 w = nw4[i];
                dst4[i] = make_float4(v.x * rstd * w.x, v.y * rstd * w.y,
                                      v.z * rstd * w.z, v.w * rstd * w.w);
            }
        }
    }
}

__global__ void hy4_ihc_pre_kernel(const float* __restrict__ hc_streams,
                                   const float* __restrict__ hc_fn,
                                   const float* __restrict__ hc_base,
                                   const float* __restrict__ hc_scale,
                                   const float* __restrict__ norm_w,
                                   float* __restrict__ post_out,
                                   float* __restrict__ sub_in_out,
                                   int T, int H, int hc_mult, float hc_mag,
                                   float rms_eps, float hc_eps) {
    __shared__ float smem[32];
    __shared__ float s_pre[8];
    int t = blockIdx.x;
    if (t >= T) return;

    const int flat_dim = hc_mult * H;
    const float* flat = hc_streams + static_cast<int64_t>(t) * flat_dim;

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    const float* f0 = hc_fn + static_cast<int64_t>(0) * flat_dim;
    const float* f1 = hc_fn + static_cast<int64_t>(1) * flat_dim;
    const float* f2 = hc_fn + static_cast<int64_t>(2) * flat_dim;
    const float* f3 = hc_fn + static_cast<int64_t>(3) * flat_dim;
    const float* f4 = hc_fn + static_cast<int64_t>(4) * flat_dim;
    const float* f5 = hc_fn + static_cast<int64_t>(5) * flat_dim;
    const float* f6 = hc_fn + static_cast<int64_t>(6) * flat_dim;
    const float* f7 = hc_fn + static_cast<int64_t>(7) * flat_dim;

    if ((flat_dim & 3) == 0) {
        const int flat4 = flat_dim >> 2;
        const float4* x4  = reinterpret_cast<const float4*>(flat);
        const float4* g0  = reinterpret_cast<const float4*>(f0);
        const float4* g1  = reinterpret_cast<const float4*>(f1);
        const float4* g2  = reinterpret_cast<const float4*>(f2);
        const float4* g3  = reinterpret_cast<const float4*>(f3);
        const float4* g4  = reinterpret_cast<const float4*>(f4);
        const float4* g5  = reinterpret_cast<const float4*>(f5);
        const float4* g6  = reinterpret_cast<const float4*>(f6);
        const float4* g7  = reinterpret_cast<const float4*>(f7);
        auto dot4 = [](float4 a, float4 b, float acc) {
            return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
        };
        for (int i = threadIdx.x; i < flat4; i += blockDim.x) {
            float4 xv = x4[i];
            sq = dot4(xv, xv, sq);
            d0 = dot4(xv, g0[i], d0); d1 = dot4(xv, g1[i], d1);
            d2 = dot4(xv, g2[i], d2); d3 = dot4(xv, g3[i], d3);
            d4 = dot4(xv, g4[i], d4); d5 = dot4(xv, g5[i], d5);
            d6 = dot4(xv, g6[i], d6); d7 = dot4(xv, g7[i], d7);
        }
    } else {
        for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
            float x = flat[i];
            sq += x * x;
            d0 += x * f0[i]; d1 += x * f1[i]; d2 += x * f2[i]; d3 += x * f3[i];
            d4 += x * f4[i]; d5 += x * f5[i]; d6 += x * f6[i]; d7 += x * f7[i];
        }
    }

    float inv_rms = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(flat_dim) + rms_eps);
    float m0 = hy4_block_sum(d0, smem) * inv_rms;
    float m1 = hy4_block_sum(d1, smem) * inv_rms;
    float m2 = hy4_block_sum(d2, smem) * inv_rms;
    float m3 = hy4_block_sum(d3, smem) * inv_rms;
    float m4 = hy4_block_sum(d4, smem) * inv_rms;
    float m5 = hy4_block_sum(d5, smem) * inv_rms;
    float m6 = hy4_block_sum(d6, smem) * inv_rms;
    float m7 = hy4_block_sum(d7, smem) * inv_rms;

    if (threadIdx.x == 0) {
        float sc_pre  = hc_scale[0];
        float sc_post = hc_scale[1];
        s_pre[0] = hy4_sigmoid(m0 * sc_pre + hc_base[0]) + hc_eps;
        s_pre[1] = hy4_sigmoid(m1 * sc_pre + hc_base[1]) + hc_eps;
        s_pre[2] = hy4_sigmoid(m2 * sc_pre + hc_base[2]) + hc_eps;
        s_pre[3] = hy4_sigmoid(m3 * sc_pre + hc_base[3]) + hc_eps;
        float* po = post_out + static_cast<int64_t>(t) * hc_mult;
        po[0] = hc_mag * hy4_sigmoid(m4 * sc_post + hc_base[4]) + hc_eps;
        po[1] = hc_mag * hy4_sigmoid(m5 * sc_post + hc_base[5]) + hc_eps;
        po[2] = hc_mag * hy4_sigmoid(m6 * sc_post + hc_base[6]) + hc_eps;
        po[3] = hc_mag * hy4_sigmoid(m7 * sc_post + hc_base[7]) + hc_eps;
    }
    __syncthreads();

    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float* dst = sub_in_out + static_cast<int64_t>(t) * H;

    if (norm_w != nullptr) {
        float sub_sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float v = p0 * flat[d] + p1 * flat[H + d] + p2 * flat[2 * H + d] + p3 * flat[3 * H + d];
            dst[d] = v;
            sub_sq += v * v;
        }
        float rstd = rsqrtf(hy4_block_sum(sub_sq, smem) / static_cast<float>(H) + rms_eps);
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = dst[d] * rstd * norm_w[d];
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = p0 * flat[d] + p1 * flat[H + d] + p2 * flat[2 * H + d] + p3 * flat[3 * H + d];
        }
    }
}

// ============================================================================
// 4. Identity Hyper-Connection Post Residual Add (+ Fused Sandwich RMSNorm)
// ============================================================================

__global__ __launch_bounds__(512)
void hy4_ihc_post_add_kernel(float* __restrict__ hc_streams,
                             const float* __restrict__ sub_out,
                             const float* __restrict__ post,
                             const float* __restrict__ post_norm_w,
                             int T, int H, int hc_mult, float rms_eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;

    const float* sub = sub_out + static_cast<int64_t>(t) * H;
    float* dst = hc_streams + static_cast<int64_t>(t) * hc_mult * H;
    const float* po = post + static_cast<int64_t>(t) * hc_mult;
    float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];

    if ((H & 3) == 0 && hc_mult == 4) {
        const int H4 = H >> 2;
        const float4* sub4 = reinterpret_cast<const float4*>(sub);
        float rstd = 1.0f;
        if (post_norm_w != nullptr) {
            float sq = 0.0f;
            for (int i = threadIdx.x; i < H4; i += blockDim.x) {
                float4 v = sub4[i];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
            rstd = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(H) + rms_eps);
        }
        const float4* nw4 = post_norm_w ? reinterpret_cast<const float4*>(post_norm_w) : nullptr;
        float4* d0 = reinterpret_cast<float4*>(dst);
        float4* d1 = d0 + H4;
        float4* d2 = d1 + H4;
        float4* d3 = d2 + H4;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            float4 v = sub4[i];
            if (nw4 != nullptr) {
                float4 w = nw4[i];
                v.x *= rstd * w.x; v.y *= rstd * w.y; v.z *= rstd * w.z; v.w *= rstd * w.w;
            }
            float4 a0 = d0[i], a1 = d1[i], a2 = d2[i], a3 = d3[i];
            d0[i] = make_float4(fmaf(p0, v.x, a0.x), fmaf(p0, v.y, a0.y), fmaf(p0, v.z, a0.z), fmaf(p0, v.w, a0.w));
            d1[i] = make_float4(fmaf(p1, v.x, a1.x), fmaf(p1, v.y, a1.y), fmaf(p1, v.z, a1.z), fmaf(p1, v.w, a1.w));
            d2[i] = make_float4(fmaf(p2, v.x, a2.x), fmaf(p2, v.y, a2.y), fmaf(p2, v.z, a2.z), fmaf(p2, v.w, a2.w));
            d3[i] = make_float4(fmaf(p3, v.x, a3.x), fmaf(p3, v.y, a3.y), fmaf(p3, v.z, a3.z), fmaf(p3, v.w, a3.w));
        }
        return;
    }

    float rstd = 1.0f;
    if (post_norm_w != nullptr) {
        float sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float v = sub[d];
            sq += v * v;
        }
        rstd = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(H) + rms_eps);
    }

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = (post_norm_w != nullptr) ? (sub[d] * rstd * post_norm_w[d]) : sub[d];
        dst[d]         += p0 * v;
        dst[H + d]     += p1 * v;
        dst[2 * H + d] += p2 * v;
        dst[3 * H + d] += p3 * v;
    }
}

// ============================================================================
// 5. Final Hyper-Head Collapse + Final RMSNorm (float4 vectorized, blockDim=512)
// ============================================================================

__global__ __launch_bounds__(512)
void hy4_hc_head_norm_kernel(const float* __restrict__ hc_streams,
                             const float* __restrict__ hc_fn,
                             const float* __restrict__ hc_base,
                             const float* __restrict__ hc_scale,
                             const float* __restrict__ final_norm_w,
                             float* __restrict__ out,
                             int T, int H, int hc_mult,
                             float rms_eps, float hc_eps) {
    __shared__ float smem[32];
    __shared__ float s_pre[4];
    int t = blockIdx.x;
    if (t >= T) return;

    const int flat_dim = hc_mult * H;
    const float* flat = hc_streams + static_cast<int64_t>(t) * flat_dim;

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const float* f0 = hc_fn + static_cast<int64_t>(0) * flat_dim;
    const float* f1 = hc_fn + static_cast<int64_t>(1) * flat_dim;
    const float* f2 = hc_fn + static_cast<int64_t>(2) * flat_dim;
    const float* f3 = hc_fn + static_cast<int64_t>(3) * flat_dim;

    if ((flat_dim & 3) == 0) {
        const int flat4 = flat_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(flat);
        const float4* g0 = reinterpret_cast<const float4*>(f0);
        const float4* g1 = reinterpret_cast<const float4*>(f1);
        const float4* g2 = reinterpret_cast<const float4*>(f2);
        const float4* g3 = reinterpret_cast<const float4*>(f3);
        auto dot4 = [](float4 a, float4 b, float acc) {
            return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
        };
        for (int i = threadIdx.x; i < flat4; i += blockDim.x) {
            float4 xv = x4[i];
            sq = dot4(xv, xv, sq);
            d0 = dot4(xv, g0[i], d0); d1 = dot4(xv, g1[i], d1);
            d2 = dot4(xv, g2[i], d2); d3 = dot4(xv, g3[i], d3);
        }
    } else {
        for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
            float x = flat[i];
            sq += x * x;
            d0 += x * f0[i]; d1 += x * f1[i]; d2 += x * f2[i]; d3 += x * f3[i];
        }
    }
    float inv_rms = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(flat_dim) + rms_eps);
    float m0 = hy4_block_sum(d0, smem) * inv_rms;
    float m1 = hy4_block_sum(d1, smem) * inv_rms;
    float m2 = hy4_block_sum(d2, smem) * inv_rms;
    float m3 = hy4_block_sum(d3, smem) * inv_rms;

    if (threadIdx.x == 0) {
        float sc = hc_scale[0];
        s_pre[0] = hy4_sigmoid(m0 * sc + hc_base[0]) + hc_eps;
        s_pre[1] = hy4_sigmoid(m1 * sc + hc_base[1]) + hc_eps;
        s_pre[2] = hy4_sigmoid(m2 * sc + hc_base[2]) + hc_eps;
        s_pre[3] = hy4_sigmoid(m3 * sc + hc_base[3]) + hc_eps;
    }
    __syncthreads();

    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float* dst = out + static_cast<int64_t>(t) * H;
    float sub_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = p0 * flat[d] + p1 * flat[H + d] + p2 * flat[2 * H + d] + p3 * flat[3 * H + d];
        dst[d] = v;
        sub_sq += v * v;
    }
    if (final_norm_w != nullptr) {
        float rstd = rsqrtf(hy4_block_sum(sub_sq, smem) / static_cast<float>(H) + rms_eps);
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = dst[d] * rstd * final_norm_w[d];
        }
    }
}

// ============================================================================
// 6-8. Engram Per-Head Norm, Bias Add, and Gated Residual Add into 4 iHC Streams
// ============================================================================

__global__ void hy4_engram_head_norm_kernel(const float* __restrict__ raw,
                                            const float* __restrict__ head_norms,
                                            float* __restrict__ normed,
                                            int T, int num_heads, int head_dim, float eps) {
    // 1 Wave32 per (t, head)
    int idx = blockIdx.x;
    int total = T * num_heads;
    if (idx >= total) return;
    int h = idx % num_heads;
    const float* src = raw + static_cast<int64_t>(idx) * head_dim;
    const float* w   = head_norms + static_cast<int64_t>(h) * head_dim;
    float* dst       = normed + static_cast<int64_t>(idx) * head_dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 32) {
        float v = src[d];
        sq += v * v;
    }
    float rstd = rsqrtf(hy4_wave_sum(sq) / static_cast<float>(head_dim) + eps);
    for (int d = threadIdx.x; d < head_dim; d += 32) {
        dst[d] = src[d] * rstd * w[d];
    }
}

__global__ void hy4_add_bias_inplace_kernel(float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            int T, int D) {
    int64_t total = static_cast<int64_t>(T) * D;
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) x[i] += bias[i % D];
}

__global__ __launch_bounds__(512)
void hy4_engram_gate_add_kernel(float* __restrict__ hc_streams,
                                const float* __restrict__ keys,
                                const float* __restrict__ val,
                                const float* __restrict__ norm_key,
                                const float* __restrict__ norm_query,
                                const float* __restrict__ pre_gamma,
                                const float* __restrict__ hc_scales,
                                const uint8_t* __restrict__ ple_mask,
                                int T, int H, int hc_mult, float eps) {
    __shared__ float smem[32];
    __shared__ float s_gate[4];
    int t = blockIdx.x;
    if (t >= T) return;
    if (ple_mask != nullptr && ple_mask[t] == 0) return;

    const float* v_row = val + static_cast<int64_t>(t) * H;
    float* x_t = hc_streams + static_cast<int64_t>(t) * hc_mult * H;
    const float* k_t = keys + static_cast<int64_t>(t) * hc_mult * H;

    const bool use_vec4 = ((H & 3) == 0);
    const int H4 = H >> 2;
    auto dot4 = [](float4 a, float4 b, float acc) {
        return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
    };

    // 1. Unified RMSNorm(val) (no weight) -> val_rstd
    float v_sq = 0.0f;
    if (use_vec4) {
        const float4* v4 = reinterpret_cast<const float4*>(v_row);
        for (int i = threadIdx.x; i < H4; i += blockDim.x) { float4 v = v4[i]; v_sq = dot4(v, v, v_sq); }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) { float v = v_row[d]; v_sq += v * v; }
    }
    float val_rstd = rsqrtf(hy4_block_sum(v_sq, smem) / static_cast<float>(H) + eps);

    // 2. Per-HC stream gate: dot(norm_key[hc](k[hc]), norm_query[hc](x[hc])) / sqrt(H)
    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
    for (int hc = 0; hc < hc_mult; ++hc) {
        const float* kh  = k_t + static_cast<int64_t>(hc) * H;
        const float* xh  = x_t + static_cast<int64_t>(hc) * H;
        const float* nkw = norm_key + static_cast<int64_t>(hc) * H;
        const float* nqw = norm_query + static_cast<int64_t>(hc) * H;

        float k_sq = 0.0f, q_sq = 0.0f, raw_dot = 0.0f;
        if (use_vec4) {
            const float4* k4  = reinterpret_cast<const float4*>(kh);
            const float4* x4  = reinterpret_cast<const float4*>(xh);
            const float4* nk4 = reinterpret_cast<const float4*>(nkw);
            const float4* nq4 = reinterpret_cast<const float4*>(nqw);
            for (int i = threadIdx.x; i < H4; i += blockDim.x) {
                float4 kv = k4[i], qv = x4[i], kw = nk4[i], qw = nq4[i];
                k_sq = dot4(kv, kv, k_sq);
                q_sq = dot4(qv, qv, q_sq);
                raw_dot = fmaf(kv.x * kw.x, qv.x * qw.x,
                          fmaf(kv.y * kw.y, qv.y * qw.y,
                          fmaf(kv.z * kw.z, qv.z * qw.z,
                          fmaf(kv.w * kw.w, qv.w * qw.w, raw_dot))));
            }
        } else {
            for (int d = threadIdx.x; d < H; d += blockDim.x) {
                float kv = kh[d], qv = xh[d];
                k_sq += kv * kv;
                q_sq += qv * qv;
                raw_dot += (kv * nkw[d]) * (qv * nqw[d]);
            }
        }
        // Single pass! Because k_rstd and q_rstd are scalar factors, dot(k*k_rstd*w_k, q*q_rstd*w_q) == k_rstd*q_rstd*raw_dot!
        float k_rstd = rsqrtf(hy4_block_sum(k_sq, smem) / static_cast<float>(H) + eps);
        float q_rstd = rsqrtf(hy4_block_sum(q_sq, smem) / static_cast<float>(H) + eps);
        float g = hy4_block_sum(raw_dot, smem) * (k_rstd * q_rstd * inv_sqrt_h);
        if (threadIdx.x == 0) {
            float sg = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            s_gate[hc] = hy4_sigmoid(sg * mag);
        }
        __syncthreads();
    }

    float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    if (use_vec4 && hc_mult == 4) {
        const float4* v4  = reinterpret_cast<const float4*>(v_row);
        const float4* pg4 = reinterpret_cast<const float4*>(pre_gamma);
        const float4* s0  = reinterpret_cast<const float4*>(hc_scales + static_cast<int64_t>(0) * H);
        const float4* s1  = s0 + H4;
        const float4* s2  = s1 + H4;
        const float4* s3  = s2 + H4;
        float4* x0 = reinterpret_cast<float4*>(x_t);
        float4* x1 = x0 + H4;
        float4* x2 = x1 + H4;
        float4* x3 = x2 + H4;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            float4 vv = v4[i], pg = pg4[i];
            float4 ms = make_float4(pg.x * vv.x * val_rstd, pg.y * vv.y * val_rstd,
                                    pg.z * vv.z * val_rstd, pg.w * vv.w * val_rstd);
            float4 c0 = s0[i], c1 = s1[i], c2 = s2[i], c3 = s3[i];
            float4 a0 = x0[i], a1 = x1[i], a2 = x2[i], a3 = x3[i];
            x0[i] = make_float4(fmaf(g0 + c0.x, ms.x, a0.x), fmaf(g0 + c0.y, ms.y, a0.y),
                                fmaf(g0 + c0.z, ms.z, a0.z), fmaf(g0 + c0.w, ms.w, a0.w));
            x1[i] = make_float4(fmaf(g1 + c1.x, ms.x, a1.x), fmaf(g1 + c1.y, ms.y, a1.y),
                                fmaf(g1 + c1.z, ms.z, a1.z), fmaf(g1 + c1.w, ms.w, a1.w));
            x2[i] = make_float4(fmaf(g2 + c2.x, ms.x, a2.x), fmaf(g2 + c2.y, ms.y, a2.y),
                                fmaf(g2 + c2.z, ms.z, a2.z), fmaf(g2 + c2.w, ms.w, a2.w));
            x3[i] = make_float4(fmaf(g3 + c3.x, ms.x, a3.x), fmaf(g3 + c3.y, ms.y, a3.y),
                                fmaf(g3 + c3.z, ms.z, a3.z), fmaf(g3 + c3.w, ms.w, a3.w));
        }
        return;
    }

    const float* sc0 = hc_scales + static_cast<int64_t>(0) * H;
    const float* sc1 = hc_scales + static_cast<int64_t>(1) * H;
    const float* sc2 = hc_scales + static_cast<int64_t>(2) * H;
    const float* sc3 = hc_scales + static_cast<int64_t>(3) * H;

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float main_sig = pre_gamma[d] * (v_row[d] * val_rstd);
        x_t[d]         += (g0 + sc0[d]) * main_sig;
        x_t[H + d]     += (g1 + sc1[d]) * main_sig;
        x_t[2 * H + d] += (g2 + sc2[d]) * main_sig;
        x_t[3 * H + d] += (g3 + sc3[d]) * main_sig;
    }
}

// ============================================================================
// 9. Exact Interleaved 3D MRoPE on Trailing `rope_dim=64` Channels
// ============================================================================

__global__ void hy4_mrope_interleaved_kernel(float* __restrict__ x,
                                             int T, int n_heads, int head_dim, int rope_dim,
                                             float rope_theta, int start_pos,
                                             const int32_t* __restrict__ pos3,
                                             const int32_t* __restrict__ pos_ptr) {
    int th = blockIdx.x;
    int total_th = T * n_heads;
    if (th >= total_th) return;
    int t = th / n_heads;
    int h = th - t * n_heads;
    int j = threadIdx.x;
    if (j >= rope_dim / 2) return;

    int pos_t, pos_h, pos_w;
    if (pos3 != nullptr) {
        pos_t = pos3[t];
        pos_h = pos3[T + t];
        pos_w = pos3[2 * T + t];
    } else {
        int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
        pos_t = pos_h = pos_w = base + t;
    }

    float c, s;
    hy4_mrope_cos_sin(j, rope_dim, rope_theta, pos_t, pos_h, pos_w, c, s);

    int rope_off = head_dim - rope_dim;
    float* ptr = x + (static_cast<int64_t>(t) * n_heads + h) * head_dim + rope_off;
    float x0 = ptr[2 * j];
    float x1 = ptr[2 * j + 1];
    ptr[2 * j]     = x0 * c - x1 * s;
    ptr[2 * j + 1] = x1 * c + x0 * s;
}

// ============================================================================
// 10. Write Compressed MLA Latent KV (c_kv [512] + k_rot [64]) to Cache
// ============================================================================

__global__ void hy4_kv_latent_write_fp8_kernel(const float* __restrict__ ckv,
                                               const float* __restrict__ krot,
                                               uint8_t* __restrict__ dst_fp8,
                                               uint8_t* __restrict__ dst_scale,
                                               uint16_t* __restrict__ dst_krot,
                                               int T, int start_pos,
                                               const int32_t* __restrict__ pos_ptr,
                                               bool is_ring, int capacity,
                                               int kv_lora_rank, int rope_dim) {
    int t = blockIdx.x;
    if (t >= T) return;
    int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int pos = base + t;
    int slot = is_ring ? (pos % capacity) : pos;
    if (slot < 0 || slot >= capacity) return;

    // 16 groups of 32 dims for kv_lora_rank = 512 -> 16 waves (512 threads? Use 16 waves = 512 or 8 waves x 2!)
    // Use blockDim.x = 256 (8 waves): each wave handles 2 groups of 32 dims!
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int n_groups = kv_lora_rank >> 5; // 16
    const float* src_c = ckv + static_cast<int64_t>(t) * kv_lora_rank;
    uint8_t* out_c     = dst_fp8 + static_cast<int64_t>(slot) * kv_lora_rank;
    uint8_t* out_s     = dst_scale + static_cast<int64_t>(slot) * n_groups;

    for (int g = wid; g < n_groups; g += 8) {
        int idx = g * 32 + lane;
        float v = src_c[idx];
        float amax = hy4_wave_max(fabsf(v));
        uint8_t sc_u8 = hy4_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float sc = hy4_ue8m0_to_f32(sc_u8);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        out_c[idx] = hy4_f32_to_fp8_e4m3fn(v * inv_sc);
        if (lane == 0) out_s[g] = sc_u8;
    }

    // Store k_rot [64] in BF16
    if (static_cast<int>(threadIdx.x) < rope_dim) {
        dst_krot[static_cast<int64_t>(slot) * rope_dim + threadIdx.x] =
            hy4_f32_to_bf16(krot[static_cast<int64_t>(t) * rope_dim + threadIdx.x]);
    }
}

__global__ void hy4_kv_latent_write_bf16_kernel(const float* __restrict__ ckv,
                                                const float* __restrict__ krot,
                                                uint16_t* __restrict__ dst_ckv,
                                                uint16_t* __restrict__ dst_krot,
                                                int T, int start_pos,
                                                const int32_t* __restrict__ pos_ptr,
                                                bool is_ring, int capacity,
                                                int kv_lora_rank, int rope_dim) {
    int t = blockIdx.x;
    if (t >= T) return;
    int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int pos = base + t;
    int slot = is_ring ? (pos % capacity) : pos;
    if (slot < 0 || slot >= capacity) return;

    const float* src_c = ckv + static_cast<int64_t>(t) * kv_lora_rank;
    uint16_t* out_c    = dst_ckv + static_cast<int64_t>(slot) * kv_lora_rank;
    for (int i = threadIdx.x; i < kv_lora_rank; i += blockDim.x) {
        out_c[i] = hy4_f32_to_bf16(src_c[i]);
    }
    if (static_cast<int>(threadIdx.x) < rope_dim) {
        dst_krot[static_cast<int64_t>(slot) * rope_dim + threadIdx.x] =
            hy4_f32_to_bf16(krot[static_cast<int64_t>(t) * rope_dim + threadIdx.x]);
    }
}

// ============================================================================
// 10b. Fused MLA Prep Kernels (split_q+MRoPE, kv_split+RMSNorm+MRoPE+KVWrite)
// ============================================================================

__global__ __launch_bounds__(256)
void hy4_split_q_mrope_kernel(const float* __restrict__ q_full,
                              float* __restrict__ q_nope,
                              float* __restrict__ q_rot,
                              int T, int local_h, int nope_dim, int rope_dim,
                              float rope_theta, int start_pos,
                              const int32_t* __restrict__ pos3,
                              const int32_t* __restrict__ pos_ptr) {
    const int th = blockIdx.x;
    if (th >= T * local_h) return;
    const int t = th / local_h;
    const int qk_dim = nope_dim + rope_dim;
    const float* src = q_full + static_cast<int64_t>(th) * qk_dim;
    float* dn = q_nope + static_cast<int64_t>(th) * nope_dim;
    float* dr = q_rot  + static_cast<int64_t>(th) * rope_dim;

    if ((nope_dim & 3) == 0) {
        const int n4 = nope_dim >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dn);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < nope_dim; i += blockDim.x) dn[i] = src[i];
    }

    const int j = threadIdx.x;
    if (j < (rope_dim >> 1)) {
        int pos_t, pos_h, pos_w;
        if (pos3 != nullptr) {
            pos_t = pos3[t];
            pos_h = pos3[T + t];
            pos_w = pos3[2 * T + t];
        } else {
            int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
            pos_t = pos_h = pos_w = base + t;
        }
        float c, s;
        hy4_mrope_cos_sin(j, rope_dim, rope_theta, pos_t, pos_h, pos_w, c, s);
        float x0 = src[nope_dim + 2 * j];
        float x1 = src[nope_dim + 2 * j + 1];
        dr[2 * j]     = x0 * c - x1 * s;
        dr[2 * j + 1] = x1 * c + x0 * s;
    }
}

template <bool USE_FP8>
__global__ __launch_bounds__(256)
void hy4_kv_norm_mrope_write_kernel(const float* __restrict__ kv_raw,
                                    const float* __restrict__ kv_a_norm,
                                    uint8_t* __restrict__ dst_fp8,
                                    uint8_t* __restrict__ dst_scale,
                                    uint16_t* __restrict__ dst_ckv_bf16,
                                    uint16_t* __restrict__ dst_krot_bf16,
                                    int T, int start_pos,
                                    const int32_t* __restrict__ pos3,
                                    const int32_t* __restrict__ pos_ptr,
                                    bool is_ring, int capacity,
                                    int kv_lora_rank, int rope_dim,
                                    float rope_theta, float rms_eps, int rope_delta) {
    __shared__ float smem[32];
    const int t = blockIdx.x;
    if (t >= T) return;

    const int kv_base = (pos_ptr != nullptr) ? pos_ptr[0] : start_pos;
    const int pos = kv_base + t;
    const int slot = is_ring ? (pos % capacity) : pos;
    if (slot < 0 || slot >= capacity) return;

    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int wid  = tid >> 5;    // 0..7 -> handles groups wid and wid+8 (exact 512/32=16 groups!)
    const float* src = kv_raw + static_cast<int64_t>(t) * (kv_lora_rank + rope_dim);

    // 1. RMSNorm on c_kv [512] in registers (2 elems/thread, exact wave=32 alignment!)
    const float raw0 = src[tid];
    const float raw1 = src[tid + 256];
    const float sq = raw0 * raw0 + raw1 * raw1;
    const float rstd = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(kv_lora_rank) + rms_eps);
    const float v0 = raw0 * rstd * kv_a_norm[tid];
    const float v1 = raw1 * rstd * kv_a_norm[tid + 256];

    if constexpr (USE_FP8) {
        const int n_groups = kv_lora_rank >> 5;
        uint8_t* out_c = dst_fp8   + static_cast<int64_t>(slot) * kv_lora_rank;
        uint8_t* out_s = dst_scale + static_cast<int64_t>(slot) * n_groups;

        float am0 = hy4_wave_max(fabsf(v0));
        uint8_t su0 = hy4_f32_to_ue8m0_ceil(am0 * (1.0f / 448.0f));
        float sc0 = hy4_ue8m0_to_f32(su0);
        out_c[tid] = hy4_f32_to_fp8_e4m3fn(v0 * ((sc0 > 0.0f) ? (1.0f / sc0) : 0.0f));
        if (lane == 0) out_s[wid] = su0;

        float am1 = hy4_wave_max(fabsf(v1));
        uint8_t su1 = hy4_f32_to_ue8m0_ceil(am1 * (1.0f / 448.0f));
        float sc1 = hy4_ue8m0_to_f32(su1);
        out_c[tid + 256] = hy4_f32_to_fp8_e4m3fn(v1 * ((sc1 > 0.0f) ? (1.0f / sc1) : 0.0f));
        if (lane == 0) out_s[wid + 8] = su1;
    } else {
        uint16_t* out_c = dst_ckv_bf16 + static_cast<int64_t>(slot) * kv_lora_rank;
        out_c[tid]       = hy4_f32_to_bf16(v0);
        out_c[tid + 256] = hy4_f32_to_bf16(v1);
    }

    // 2. Interleaved MRoPE on k_rot [64] + store BF16 directly to cache!
    if (tid < (rope_dim >> 1)) {
        int pos_t, pos_h, pos_w;
        if (pos3 != nullptr) {
            pos_t = pos3[t];
            pos_h = pos3[T + t];
            pos_w = pos3[2 * T + t];
        } else {
            int rbase = (pos_ptr != nullptr) ? pos_ptr[1] : (start_pos + rope_delta);
            pos_t = pos_h = pos_w = rbase + t;
        }
        float c, s;
        hy4_mrope_cos_sin(tid, rope_dim, rope_theta, pos_t, pos_h, pos_w, c, s);
        float x0 = src[kv_lora_rank + 2 * tid];
        float x1 = src[kv_lora_rank + 2 * tid + 1];
        uint16_t* out_kr = dst_krot_bf16 + static_cast<int64_t>(slot) * rope_dim;
        out_kr[2 * tid]     = hy4_f32_to_bf16(x0 * c - x1 * s);
        out_kr[2 * tid + 1] = hy4_f32_to_bf16(x1 * c + x0 * s);
    }
}

// ============================================================================
// 11. Compressed Lightning Indexer Pooler (index_kpool = 4, FP32 Gated Softmax)
//     - T <= 8 or graphed: single-block sequential + ring snapshot (d_recent_keys/pos3)
//     - T >  8 prefill:    multi-CU parallel across all complete 4-token groups!
// ============================================================================

__global__ void hy4_indexer_pool_and_store_kernel(const float* __restrict__ tok_keys,
                                                  const float* __restrict__ w_val,
                                                  const float* __restrict__ w_gate,
                                                  const float* __restrict__ pos_bias,
                                                  const float* __restrict__ key_norm,
                                                  uint16_t* __restrict__ k_groups,
                                                  float* __restrict__ tail_keys,
                                                  int32_t* __restrict__ tail_pos3,
                                                  float* __restrict__ recent_keys,
                                                  int32_t* __restrict__ recent_pos3,
                                                  int T, int start_pos,
                                                  const int32_t* __restrict__ pos3,
                                                  const int32_t* __restrict__ pos_ptr,
                                                  int cap_groups, float rope_theta, float rms_eps,
                                                  int rope_delta) {
    __shared__ float s_grp[4][128];
    __shared__ float s_pooled[128];
    __shared__ float smem[32];
    __shared__ int32_t s_p0[3];

    int d = threadIdx.x;
    if (d >= 128) return;

    int base_pos = (pos_ptr != nullptr) ? pos_ptr[0] : start_pos;
    int rope_base = (pos_ptr != nullptr) ? pos_ptr[1] : (start_pos + rope_delta);
    int tail_len = base_pos & 3; // 0..3

    for (int s = 0; s < tail_len; ++s) {
        s_grp[s][d] = tail_keys[s * 128 + d];
    }
    if (d < 3 && tail_len > 0) s_p0[d] = tail_pos3[d];
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        int cur_pos = base_pos + t;
        int slot = cur_pos & 3;
        float tk_val = tok_keys[static_cast<int64_t>(t) * 128 + d];
        s_grp[slot][d] = tk_val;
        if (recent_keys != nullptr) {
            recent_keys[static_cast<int64_t>(cur_pos & 15) * 128 + d] = tk_val;
        }
        if (d < 3) {
            int32_t pv = (pos3 != nullptr) ? pos3[d * T + t] : (rope_base + t);
            if (recent_pos3 != nullptr) recent_pos3[(cur_pos & 15) * 3 + d] = pv;
            if (slot == 0) s_p0[d] = pv;
        }
        __syncthreads();

        if (slot == 3) {
            int g = cur_pos >> 2;
            if (g < cap_groups) {
                const float* wv_row = w_val  + static_cast<int64_t>(d) * 128;
                const float* wg_row = w_gate + static_cast<int64_t>(d) * 128;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                float g0 = pos_bias[0 * 128 + d];
                float g1 = pos_bias[1 * 128 + d];
                float g2 = pos_bias[2 * 128 + d];
                float g3 = pos_bias[3 * 128 + d];

                for (int k = 0; k < 128; ++k) {
                    float wv = wv_row[k];
                    float wg = wg_row[k];
                    float x0 = s_grp[0][k], x1 = s_grp[1][k], x2 = s_grp[2][k], x3 = s_grp[3][k];
                    v0 += wv * x0; v1 += wv * x1; v2 += wv * x2; v3 += wv * x3;
                    g0 += wg * x0; g1 += wg * x1; g2 += wg * x2; g3 += wg * x3;
                }
                float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
                float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm), e3 = expf(g3 - gm);
                float inv_se = 1.0f / (e0 + e1 + e2 + e3);
                float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) * inv_se;

                float rstd = rsqrtf(hy4_block_sum(pooled * pooled, smem) * (1.0f / 128.0f) + rms_eps);
                s_pooled[d] = pooled * rstd * key_norm[d];
                __syncthreads();

                float out_val = s_pooled[d];
                if (d >= 64) {
                    int j = (d - 64) >> 1;
                    float c, s;
                    hy4_mrope_cos_sin(j, 64, rope_theta, s_p0[0], s_p0[1], s_p0[2], c, s);
                    float a = s_pooled[64 + 2 * j];
                    float b = s_pooled[64 + 2 * j + 1];
                    out_val = ((d & 1) == 0) ? (a * c - b * s) : (b * c + a * s);
                }
                k_groups[static_cast<int64_t>(g) * 128 + d] = hy4_f32_to_bf16(out_val);
            }
            __syncthreads();
        }
    }

    int new_tail = (base_pos + T) & 3;
    for (int s = 0; s < new_tail; ++s) {
        tail_keys[s * 128 + d] = s_grp[s][d];
    }
    if (d < 3 && new_tail > 0) tail_pos3[d] = s_p0[d];
}

__global__ __launch_bounds__(128)
void hy4_indexer_pool_groups_parallel_kernel(const float* __restrict__ tok_keys,
                                             const float* __restrict__ w_val,
                                             const float* __restrict__ w_gate,
                                             const float* __restrict__ pos_bias,
                                             const float* __restrict__ key_norm,
                                             uint16_t* __restrict__ k_groups,
                                             const float* __restrict__ tail_keys,
                                             const int32_t* __restrict__ tail_pos3,
                                             int T, int base_pos, int first_g, int num_complete,
                                             const int32_t* __restrict__ pos3,
                                             int cap_groups, float rope_theta, float rms_eps,
                                             int rope_delta) {
    __shared__ float s_grp[4][128];
    __shared__ float s_pooled[128];
    __shared__ float smem[32];
    __shared__ int32_t s_p0[3];

    const int gi = blockIdx.x;
    const int d  = threadIdx.x;
    if (gi >= num_complete || d >= 128) return;
    const int g = first_g + gi;
    if (g >= cap_groups) return;

    const int g_pos0 = g << 2;
    for (int s = 0; s < 4; ++s) {
        int p = g_pos0 + s;
        s_grp[s][d] = (p < base_pos) ? tail_keys[s * 128 + d]
                                     : tok_keys[static_cast<int64_t>(p - base_pos) * 128 + d];
    }
    if (d < 3) {
        if (g_pos0 < base_pos) s_p0[d] = tail_pos3[d];
        else if (pos3 != nullptr) s_p0[d] = pos3[d * T + (g_pos0 - base_pos)];
        else s_p0[d] = g_pos0 + rope_delta;
    }
    __syncthreads();

    const float* wv_row = w_val  + static_cast<int64_t>(d) * 128;
    const float* wg_row = w_gate + static_cast<int64_t>(d) * 128;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0 = pos_bias[0 * 128 + d];
    float g1 = pos_bias[1 * 128 + d];
    float g2 = pos_bias[2 * 128 + d];
    float g3 = pos_bias[3 * 128 + d];
    for (int k = 0; k < 128; ++k) {
        float wv = wv_row[k];
        float wg = wg_row[k];
        float x0 = s_grp[0][k], x1 = s_grp[1][k], x2 = s_grp[2][k], x3 = s_grp[3][k];
        v0 = fmaf(wv, x0, v0); v1 = fmaf(wv, x1, v1); v2 = fmaf(wv, x2, v2); v3 = fmaf(wv, x3, v3);
        g0 = fmaf(wg, x0, g0); g1 = fmaf(wg, x1, g1); g2 = fmaf(wg, x2, g2); g3 = fmaf(wg, x3, g3);
    }
    float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm), e3 = expf(g3 - gm);
    float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) / (e0 + e1 + e2 + e3);

    float rstd = rsqrtf(hy4_block_sum(pooled * pooled, smem) * (1.0f / 128.0f) + rms_eps);
    s_pooled[d] = pooled * rstd * key_norm[d];
    __syncthreads();

    float out_val = s_pooled[d];
    if (d >= 64) {
        int j = (d - 64) >> 1;
        float c, s;
        hy4_mrope_cos_sin(j, 64, rope_theta, s_p0[0], s_p0[1], s_p0[2], c, s);
        float a = s_pooled[64 + 2 * j];
        float b = s_pooled[64 + 2 * j + 1];
        out_val = ((d & 1) == 0) ? (a * c - b * s) : (b * c + a * s);
    }
    k_groups[static_cast<int64_t>(g) * 128 + d] = hy4_f32_to_bf16(out_val);
}

__global__ __launch_bounds__(128)
void hy4_indexer_update_tail_kernel(const float* __restrict__ tok_keys,
                                    float* __restrict__ tail_keys,
                                    int32_t* __restrict__ tail_pos3,
                                    float* __restrict__ recent_keys,
                                    int32_t* __restrict__ recent_pos3,
                                    int T, int base_pos,
                                    const int32_t* __restrict__ pos3, int rope_delta) {
    const int d = threadIdx.x;
    if (d >= 128) return;
    const int end_pos = base_pos + T;
    const int new_tail = end_pos & 3;
    const int tail_pos0 = end_pos - new_tail;

    // Update 16-slot recent ring for the last min(T, 16) tokens
    if (recent_keys != nullptr) {
        int t_start = max(0, T - 16);
        for (int t = t_start; t < T; ++t) {
            int p = base_pos + t;
            recent_keys[static_cast<int64_t>(p & 15) * 128 + d] = tok_keys[static_cast<int64_t>(t) * 128 + d];
            if (recent_pos3 != nullptr && d < 3) {
                recent_pos3[(p & 15) * 3 + d] = (pos3 != nullptr) ? pos3[d * T + t] : (p + rope_delta);
            }
        }
    }

    // Update incomplete tail group (0..3 tokens)
    for (int s = 0; s < new_tail; ++s) {
        int p = tail_pos0 + s;
        if (p >= base_pos) {
            tail_keys[s * 128 + d] = tok_keys[static_cast<int64_t>(p - base_pos) * 128 + d];
        }
    }
    if (d < 3 && new_tail > 0 && tail_pos0 >= base_pos) {
        tail_pos3[d] = (pos3 != nullptr) ? pos3[d * T + (tail_pos0 - base_pos)] : (tail_pos0 + rope_delta);
    }
}

__global__ __launch_bounds__(128)
void hy4_indexer_restore_tail_kernel(const float* __restrict__ recent_keys,
                                     const int32_t* __restrict__ recent_pos3,
                                     float* __restrict__ tail_keys,
                                     int32_t* __restrict__ tail_pos3,
                                     int new_pos) {
    const int d = threadIdx.x;
    if (d >= 128 || recent_keys == nullptr) return;
    const int new_tail = new_pos & 3;
    const int tail_pos0 = new_pos - new_tail;
    for (int s = 0; s < new_tail; ++s) {
        int p = tail_pos0 + s;
        tail_keys[s * 128 + d] = recent_keys[static_cast<int64_t>(p & 15) * 128 + d];
    }
    if (d < 3 && new_tail > 0 && recent_pos3 != nullptr) {
        tail_pos3[d] = recent_pos3[(tail_pos0 & 15) * 3 + d];
    }
}

// ============================================================================
// 12. Compressed Lightning Indexer Scoring & Top-K Group Selection -> Tokens
// ============================================================================

__global__ void hy4_indexer_scores_kernel(const float* __restrict__ q_ix,    // [T, 16, 128]
                                          const float* __restrict__ head_w,  // [T, 16]
                                          const uint16_t* __restrict__ k_grp,// [cap_groups, 128] BF16
                                          float* __restrict__ scores,        // [T, stride]
                                          int T, int start_pos, const int32_t* __restrict__ pos_ptr,
                                          int n_heads, int head_dim, int stride, float w_scale) {
    // Grid: (ceil(num_groups / 8), T), Block: 256 (8 waves -> 1 wave per group g!)
    int t = blockIdx.y;
    if (t >= T) return;
    int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int q_pos = base + t;
    int own_group = q_pos >> 2;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * 8 + wid;
    if (g >= own_group) return;

    // Load k_grp[g] (128 dims -> 4 elements per lane in registers, ZERO spill!)
    const uint16_t* kg = k_grp + static_cast<int64_t>(g) * head_dim;
    float k0 = hy4_bf16_to_f32(kg[lane]);
    float k1 = hy4_bf16_to_f32(kg[32 + lane]);
    float k2 = hy4_bf16_to_f32(kg[64 + lane]);
    float k3 = hy4_bf16_to_f32(kg[96 + lane]);

    const float* qt = q_ix + static_cast<int64_t>(t) * n_heads * head_dim;
    const float* wt = head_w + static_cast<int64_t>(t) * n_heads;

    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = qt + h * head_dim;
        float dot = qh[lane] * k0 + qh[32 + lane] * k1 + qh[64 + lane] * k2 + qh[96 + lane] * k3;
        dot = hy4_wave_sum(dot);
        if (lane == 0) {
            float r = (dot > 0.0f) ? dot : 0.0f;
            total += (wt[h] * w_scale) * r;
        }
    }
    if (lane == 0) scores[static_cast<int64_t>(t) * stride + g] = total;
}

// Native AMD RDNA 4 (gfx1201) BF16->FP32 WMMA Tiled Compressed Indexer (16x K-reuse + 0 bank conflicts!)
// Grid: (ceil(max_groups / 64), ceil(T / BT)), Block: 128 (4 waves), 21.8 KB LDS (2 WGs/CU!), SCR = 0B!
template <int BT>
__global__ __launch_bounds__(128)
void hy4_indexer_scores_wmma_kernel(const float* __restrict__ q_ix,
                                    const float* __restrict__ head_w,
                                    const uint16_t* __restrict__ k_grp,
                                    float* __restrict__ scores,
                                    int T, int start_pos, int n_heads,
                                    int stride, float w_scale) {
    const int g0    = static_cast<int>(blockIdx.x) * 64;
    const int t0    = static_cast<int>(blockIdx.y) * BT;
    const int t_cnt = min(BT, T - t0);
    if (t_cnt <= 0) return;

    const int max_own_group = (start_pos + t0 + t_cnt - 1) >> 2;
    if (g0 >= max_own_group) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;   // 0..3 (4x16 = 64 groups!)
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;  // 0..15
    const int lane_half = lane >> 4;  // 0..1

    __shared__ alignas(16) uint16_t sK[64][136]; // 17,408 B (+8 padding = 0 LDS bank conflicts!)
    __shared__ alignas(16) uint16_t sQ[16][136]; //  4,352 B
    __shared__ float sW[16];                     //     64 B -> Total 21,824 B <= 32 KB (2 WGs/CU!)

    // 1. Load K[g0 .. g0+63, 0..127] BF16 ONCE across BT query tokens via coalesced uint4 loads!
    const int k_valid = min(64, max_own_group - g0);
    for (int idx = tid; idx < 1024; idx += 128) {
        const int kl  = idx >> 4;
        const int kc8 = (idx & 15) << 3;
        if (kl < k_valid) {
            *reinterpret_cast<uint4*>(&sK[kl][kc8]) =
                *reinterpret_cast<const uint4*>(k_grp + static_cast<int64_t>(g0 + kl) * 128 + kc8);
        } else {
            *reinterpret_cast<uint4*>(&sK[kl][kc8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int k_b_row = wid * 16 + lane_row;
    const int g_out   = g0 + k_b_row;

    // 2. Score up to BT tokens reusing sK[64][136]!
    for (int bt = 0; bt < t_cnt; ++bt) {
        const int t = t0 + bt;
        const int own_group = (start_pos + t) >> 2;
        if (g0 >= own_group) continue;

        const float* qt = q_ix   + static_cast<int64_t>(t) * n_heads * 128;
        const float* wt = head_w + static_cast<int64_t>(t) * n_heads;
        float total = 0.0f;

        for (int h0 = 0; h0 < n_heads; h0 += 16) {
            if (tid < 16) {
                sW[tid] = wt[h0 + tid] * w_scale;
            }
            for (int idx = tid; idx < 512; idx += 128) {
                const int r  = idx >> 5;
                const int d4 = (idx & 31) << 2;
                const float4 qv = *reinterpret_cast<const float4*>(qt + static_cast<int64_t>(h0 + r) * 128 + d4);
                uint64_t pk = static_cast<uint64_t>(hy4_f32_to_bf16(qv.x)) |
                             (static_cast<uint64_t>(hy4_f32_to_bf16(qv.y)) << 16) |
                             (static_cast<uint64_t>(hy4_f32_to_bf16(qv.z)) << 32) |
                             (static_cast<uint64_t>(hy4_f32_to_bf16(qv.w)) << 48);
                *reinterpret_cast<uint64_t*>(&sQ[r][d4]) = pk;
            }
            __syncthreads();

            hy4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 2
            for (int ks = 0; ks < 8; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                hy4_bf16x8_t af, bf;
                uint4 va = *reinterpret_cast<const uint4*>(&sQ[lane_row][kd]);
                uint4 vb = *reinterpret_cast<const uint4*>(&sK[k_b_row][kd]);
                memcpy(&af, &va, 16);
                memcpy(&bf, &vb, 16);
#if defined(__gfx1201__) || defined(__GFX12__)
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
#else
                for (int i = 0; i < 8; ++i) {
                    float ss = 0.0f;
                    for (int kk = 0; kk < 16; ++kk) {
                        ss = fmaf(hy4_bf16_to_f32(sQ[lane_half * 8 + i][ks * 16 + kk]),
                                  hy4_bf16_to_f32(sK[k_b_row][ks * 16 + kk]), ss);
                    }
                    s_acc[i] += ss;
                }
#endif
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = (s_acc[i] > 0.0f) ? s_acc[i] : 0.0f;
                total = fmaf(rv, sW[lane_half * 8 + i], total);
            }
            __syncthreads();
        }

        // Single-shuffle merge across lane_half (heads 0..7 + 8..15 for group g_out!)
        total += __shfl_xor(total, 16, 32);
        if (lane_half == 0 && g_out < own_group) {
            scores[static_cast<int64_t>(t) * stride + g_out] = total;
        }
    }
}

__global__ void hy4_indexer_select_kernel(const float* __restrict__ scores,
                                          int32_t* __restrict__ topk_tokens,
                                          int T, int start_pos, const int32_t* __restrict__ pos_ptr,
                                          int stride, int index_topk) {
    // 1 block (256 threads) per query token t!
    // Selects top prior_groups = (index_topk / 4) - 1 = 511 strictly earlier groups g in [0, own_group)
    // and unconditionally appends causal tokens in own_group!
    // Fast radix-threshold selection over arbitrary own_group (up to 262,144 groups @ 1M ctx) with ZERO spills!
    __shared__ uint32_t s_hist[256];
    __shared__ int      s_count;
    __shared__ uint32_t s_thresh;
    __shared__ int      s_gt_cnt;

    int t = blockIdx.x;
    if (t >= T) return;

    int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int q_pos = base + t;
    int own_group = q_pos >> 2;
    int prior_budget_groups = (index_topk >> 2) - 1; // 511
    int prior_budget_tokens = prior_budget_groups << 2; // 2044
    int32_t* out_t = topk_tokens + static_cast<int64_t>(t) * index_topk;

    // Fast path: all strictly earlier groups fit inside budget (q_pos < 2048!)
    if (own_group <= prior_budget_groups) {
        for (int i = threadIdx.x; i < prior_budget_tokens; i += blockDim.x) {
            int g = i >> 2;
            out_t[i] = (g < own_group) ? i : -1;
        }
        if (threadIdx.x < 4) {
            int tok = (own_group << 2) + threadIdx.x;
            out_t[prior_budget_tokens + threadIdx.x] = (tok <= q_pos) ? tok : -1;
        }
        return;
    }

    // Radix top-K threshold search (4 passes of 8-bit MSB radix over sortable uint32 scores!)
    const float* sc = scores + static_cast<int64_t>(t) * stride;
    uint32_t prefix = 0;
    int k_rem = prior_budget_groups;

    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        s_hist[threadIdx.x] = 0;
        __syncthreads();

        for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
            uint32_t bits = __float_as_uint(sc[g]);
            uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if ((key & mask) == prefix) {
                uint32_t b = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int acc = 0;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (acc + c >= k_rem) {
                    chosen = static_cast<uint32_t>(b);
                    k_rem -= acc;
                    break;
                }
                acc += c;
            }
            prefix |= (chosen << shift);
            s_thresh = prefix;
            s_gt_cnt = k_rem;
        }
        __syncthreads();
        prefix = s_thresh;
        k_rem  = s_gt_cnt;
    }

    // Collect strictly > threshold groups first, then fill ties == threshold up to prior_budget_groups
    uint32_t thresh = s_thresh;
    if (threadIdx.x == 0) s_count = 0;
    __syncthreads();

    for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
        uint32_t bits = __float_as_uint(sc[g]);
        uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if (key > thresh) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < prior_budget_groups) {
                int base_tok = g << 2;
                out_t[pos * 4 + 0] = base_tok + 0;
                out_t[pos * 4 + 1] = base_tok + 1;
                out_t[pos * 4 + 2] = base_tok + 2;
                out_t[pos * 4 + 3] = base_tok + 3;
            }
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
        uint32_t bits = __float_as_uint(sc[g]);
        uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if (key == thresh) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < prior_budget_groups) {
                int base_tok = g << 2;
                out_t[pos * 4 + 0] = base_tok + 0;
                out_t[pos * 4 + 1] = base_tok + 1;
                out_t[pos * 4 + 2] = base_tok + 2;
                out_t[pos * 4 + 3] = base_tok + 3;
            }
        }
    }
    __syncthreads();

    // Unconditionally append causal tokens of own_group
    if (threadIdx.x < 4) {
        int tok = (own_group << 2) + threadIdx.x;
        out_t[prior_budget_tokens + threadIdx.x] = (tok <= q_pos) ? tok : -1;
    }
}

// ============================================================================
// 13. Batched Per-Head MLA Absorption (W_UK^T) & Expansion + Sigmoid Gate (W_UV)
//     - T <= 4:  128B-coalesced LDS-cached 2-row/wave vectorized FP8 / BF16 GEMV
//     - T >= 5:  Native gfx1201 BF16 WMMA Batched Per-Head GEMM (BM=16 or 32, BN=64, BK=32)
// ============================================================================

__global__ __launch_bounds__(256)
void hy4_batched_head_proj_bf16_kernel(const float* __restrict__ x,
                                       const uint16_t* __restrict__ w,
                                       const float* __restrict__ gate,
                                       float* __restrict__ y,
                                       int T, int H_loc, int N, int K) {
    // Grid: (ceil(N / 16), H_loc, T), Block: 256 (8 waves x 2 rows/wave = 16 rows/block!)
    __shared__ float sX[512];
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16 + wid * 2;
    const int n1 = n0 + 1;
    if (t >= T || h >= H_loc) return;

    const float* x_ptr = x + (static_cast<int64_t>(t) * H_loc + h) * K;
    if (K <= 512 && (K & 3) == 0) {
        const int K4 = K >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
        float4* s4 = reinterpret_cast<float4*>(sX);
        for (int i = threadIdx.x; i < K4; i += 256) s4[i] = x4[i];
        __syncthreads();

        if (n0 >= N) return;
        const uint2* w0 = reinterpret_cast<const uint2*>(w + (static_cast<int64_t>(h) * N + n0) * K);
        const uint2* w1 = (n1 < N) ? reinterpret_cast<const uint2*>(w + (static_cast<int64_t>(h) * N + n1) * K) : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int i = lane; i < K4; i += 32) {
            float4 xv = s4[i];
            uint2 b0 = w0[i];
            acc0 = fmaf(xv.x, hy4_bf16_to_f32(b0.x & 0xFFFFu),
                   fmaf(xv.y, hy4_bf16_to_f32(b0.x >> 16),
                   fmaf(xv.z, hy4_bf16_to_f32(b0.y & 0xFFFFu),
                   fmaf(xv.w, hy4_bf16_to_f32(b0.y >> 16), acc0))));
            if (w1 != nullptr) {
                uint2 b1 = w1[i];
                acc1 = fmaf(xv.x, hy4_bf16_to_f32(b1.x & 0xFFFFu),
                       fmaf(xv.y, hy4_bf16_to_f32(b1.x >> 16),
                       fmaf(xv.z, hy4_bf16_to_f32(b1.y & 0xFFFFu),
                       fmaf(xv.w, hy4_bf16_to_f32(b1.y >> 16), acc1))));
            }
        }
        acc0 = hy4_wave_sum(acc0);
        if (w1 != nullptr) acc1 = hy4_wave_sum(acc1);
        if (lane == 0) {
            int64_t o0 = (static_cast<int64_t>(t) * H_loc + h) * N + n0;
            if (gate != nullptr) acc0 *= hy4_sigmoid(gate[o0]);
            y[o0] = acc0;
            if (n1 < N) {
                int64_t o1 = o0 + 1;
                if (gate != nullptr) acc1 *= hy4_sigmoid(gate[o1]);
                y[o1] = acc1;
            }
        }
        return;
    }

    // Fallback for arbitrary K
    for (int r = 0; r < 2; ++r) {
        int n = n0 + r;
        if (n >= N) break;
        const uint16_t* wp = w + (static_cast<int64_t>(h) * N + n) * K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32) acc += x_ptr[k] * hy4_bf16_to_f32(wp[k]);
        acc = hy4_wave_sum(acc);
        if (lane == 0) {
            int64_t oi = (static_cast<int64_t>(t) * H_loc + h) * N + n;
            if (gate != nullptr) acc *= hy4_sigmoid(gate[oi]);
            y[oi] = acc;
        }
    }
}

// Dedicated ultra-fast K == 512 FP8 batched per-head GEMV (W_UV decode):
// 32 lanes x uint4 (16B) = ENTIRE 512-byte row in ONE 128-bit vector load per lane!
// x stays pinned in 16 VGPRs across 4 output rows/wave -> ZERO LDS, ZERO __syncthreads(), SCR=0B!
__global__ __launch_bounds__(256)
void hy4_batched_head_proj_fp8_k512_kernel(const float* __restrict__ x,
                                           const uint8_t* __restrict__ w_fp8,
                                           const uint8_t* __restrict__ w_scale,
                                           const float* __restrict__ gate,
                                           float* __restrict__ y,
                                           int T, int H_loc, int N) {
    // Grid: (ceil(N / 32), H_loc, T), Block: 256 (8 waves x 4 rows/wave = 32 rows/block!)
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 32 + wid * 4;
    if (t >= T || h >= H_loc || n0 >= N) return;

    const int grp = lane >> 1;         // 0..15 (16 UE8M0 groups of 32 dims!)
    const int off = (lane << 4);       // 0, 16, 32, ..., 496 (exact 16B aligned!)

    // Pin 16 floats of x[t, h, off..off+15] in VGPRs across all 4 rows!
    const float* xp = x + (static_cast<int64_t>(t) * H_loc + h) * 512 + off;
    const float4 x0 = *reinterpret_cast<const float4*>(xp + 0);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);

    const uint8_t* w_base = w_fp8   + (static_cast<int64_t>(h) * N + n0) * 512 + off;
    const uint8_t* s_base = w_scale + (static_cast<int64_t>(h) * N + n0) * 16  + grp;

    auto dot16 = [&](const uint8_t* wp, uint8_t su8) -> float {
        const uint4 w16 = *reinterpret_cast<const uint4*>(wp);
        const float sc  = hy4_ue8m0_to_f32(su8);
        float2 a0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.x));
        float2 a1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.x >> 16));
        float2 b0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.y));
        float2 b1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.y >> 16));
        float2 c0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.z));
        float2 c1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.z >> 16));
        float2 d0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.w));
        float2 d1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(w16.w >> 16));
        float s = fmaf(x0.x, a0.x, fmaf(x0.y, a0.y, fmaf(x0.z, a1.x, x0.w * a1.y)));
        s       = fmaf(x1.x, b0.x, fmaf(x1.y, b0.y, fmaf(x1.z, b1.x, fmaf(x1.w, b1.y, s))));
        s       = fmaf(x2.x, c0.x, fmaf(x2.y, c0.y, fmaf(x2.z, c1.x, fmaf(x2.w, c1.y, s))));
        s       = fmaf(x3.x, d0.x, fmaf(x3.y, d0.y, fmaf(x3.z, d1.x, fmaf(x3.w, d1.y, s))));
        return s * sc;
    };

    float acc0 = dot16(w_base + 0 * 512, s_base[0 * 16]);
    float acc1 = (n0 + 1 < N) ? dot16(w_base + 1 * 512, s_base[1 * 16]) : 0.0f;
    float acc2 = (n0 + 2 < N) ? dot16(w_base + 2 * 512, s_base[2 * 16]) : 0.0f;
    float acc3 = (n0 + 3 < N) ? dot16(w_base + 3 * 512, s_base[3 * 16]) : 0.0f;

    acc0 = hy4_wave_sum(acc0);
    acc1 = hy4_wave_sum(acc1);
    acc2 = hy4_wave_sum(acc2);
    acc3 = hy4_wave_sum(acc3);

    if (lane == 0) {
        const int64_t o0 = (static_cast<int64_t>(t) * H_loc + h) * N + n0;
        if (gate != nullptr) {
            y[o0 + 0] = acc0 * hy4_sigmoid(gate[o0 + 0]);
            if (n0 + 1 < N) y[o0 + 1] = acc1 * hy4_sigmoid(gate[o0 + 1]);
            if (n0 + 2 < N) y[o0 + 2] = acc2 * hy4_sigmoid(gate[o0 + 2]);
            if (n0 + 3 < N) y[o0 + 3] = acc3 * hy4_sigmoid(gate[o0 + 3]);
        } else {
            y[o0 + 0] = acc0;
            if (n0 + 1 < N) y[o0 + 1] = acc1;
            if (n0 + 2 < N) y[o0 + 2] = acc2;
            if (n0 + 3 < N) y[o0 + 3] = acc3;
        }
    }
}

__global__ __launch_bounds__(256)
void hy4_batched_head_proj_fp8_kernel(const float* __restrict__ x,
                                      const uint8_t* __restrict__ w_fp8,
                                      const uint8_t* __restrict__ w_scale,
                                      const float* __restrict__ gate,
                                      float* __restrict__ y,
                                      int T, int H_loc, int N, int K) {
    // 128B full cache-line burst FP8 + v_cvt_pk_f32_fp8_e32 + 4 rows/wave + LDS-cached x!
    // Grid: (ceil(N / 32), H_loc, T), Block: 256 (8 waves x 4 rows/wave = 32 rows/block!)
    __shared__ float sX[512];
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 32 + wid * 4;
    if (t >= T || h >= H_loc) return;

    const float* x_ptr = x + (static_cast<int64_t>(t) * H_loc + h) * K;
    const int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
    float4* s4 = reinterpret_cast<float4*>(sX);
    for (int i = threadIdx.x; i < K4; i += 256) s4[i] = x4[i];
    __syncthreads();

    if (n0 >= N) return;
    const int k_blks = K >> 5;
    const uint8_t* w0 = w_fp8   + (static_cast<int64_t>(h) * N + n0) * K;
    const uint8_t* s0 = w_scale + (static_cast<int64_t>(h) * N + n0) * k_blks;

    const int grp = lane >> 3;        // 0..3
    const int sub = (lane & 7) << 2;  // 0, 4, ..., 28

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = 0; kb0 < k_blks; kb0 += 4) {
        const int kb = kb0 + grp;
        if (kb < k_blks) {
            const int k = (kb << 5) + sub;
            const float4 xv = *reinterpret_cast<const float4*>(&sX[k]);

            auto step4 = [&](const uint8_t* wp, uint8_t su8, float acc) -> float {
                const float sc = hy4_ue8m0_to_f32(su8);
                const uint32_t p = *reinterpret_cast<const uint32_t*>(wp + k);
                const float2 fa = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(p));
                const float2 fb = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(p >> 16));
                return fmaf(fmaf(xv.x, fa.x, fmaf(xv.y, fa.y, fmaf(xv.z, fb.x, xv.w * fb.y))), sc, acc);
            };
            acc0 = step4(w0 + 0 * K, s0[0 * k_blks + kb], acc0);
            if (n0 + 1 < N) acc1 = step4(w0 + 1 * K, s0[1 * k_blks + kb], acc1);
            if (n0 + 2 < N) acc2 = step4(w0 + 2 * K, s0[2 * k_blks + kb], acc2);
            if (n0 + 3 < N) acc3 = step4(w0 + 3 * K, s0[3 * k_blks + kb], acc3);
        }
    }

    acc0 = hy4_wave_sum(acc0);
    acc1 = hy4_wave_sum(acc1);
    acc2 = hy4_wave_sum(acc2);
    acc3 = hy4_wave_sum(acc3);
    if (lane == 0) {
        const int64_t o0 = (static_cast<int64_t>(t) * H_loc + h) * N + n0;
        if (gate != nullptr) {
            y[o0 + 0] = acc0 * hy4_sigmoid(gate[o0 + 0]);
            if (n0 + 1 < N) y[o0 + 1] = acc1 * hy4_sigmoid(gate[o0 + 1]);
            if (n0 + 2 < N) y[o0 + 2] = acc2 * hy4_sigmoid(gate[o0 + 2]);
            if (n0 + 3 < N) y[o0 + 3] = acc3 * hy4_sigmoid(gate[o0 + 3]);
        } else {
            y[o0 + 0] = acc0;
            if (n0 + 1 < N) y[o0 + 1] = acc1;
            if (n0 + 2 < N) y[o0 + 2] = acc2;
            if (n0 + 3 < N) y[o0 + 3] = acc3;
        }
    }
}

// Native gfx1201 BF16 WMMA Batched Per-Head GEMM for Prefill (BM=32) & DFly Block (BM=16)!
// Reads W_UK_T / W_UV ONCE per 16 or 32 tokens instead of per-token (~50x faster prefill!)
template <bool USE_FP8, int BM>
__global__ __launch_bounds__(BM == 32 ? 256 : 128)
void hy4_batched_head_proj_wmma_kernel(const float* __restrict__ x,
                                       const uint8_t* __restrict__ w_fp8,
                                       const uint8_t* __restrict__ w_scale,
                                       const uint16_t* __restrict__ w_bf16,
                                       const float* __restrict__ gate,
                                       float* __restrict__ y,
                                       int T, int H_loc, int N, int K) {
    // BN = 64, BK = 32; 4 waves (BM=16) or 8 waves (BM=32): 1 WMMA acc per wave -> SCR=0B!
    __shared__ __bf16 sA[BM][36];
    __shared__ __bf16 sB[64][36];

    const int n0 = blockIdx.x * 64;
    const int h  = blockIdx.y;
    const int t0 = blockIdx.z * BM;
    if (h >= H_loc || n0 >= N || t0 >= T) return;

    const int tid       = threadIdx.x;
    const int nthreads  = (BM == 32) ? 256 : 128;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int warp_m    = wid >> 2; // 0 (BM=16) or 0..1 (BM=32)
    const int warp_n    = wid & 3;  // 0..3

    const int k_blks = K >> 5;
    const uint8_t*  w_fp8_h = USE_FP8  ? (w_fp8   + static_cast<int64_t>(h) * N * K)      : nullptr;
    const uint8_t*  w_sc_h  = USE_FP8  ? (w_scale + static_cast<int64_t>(h) * N * k_blks) : nullptr;
    const uint16_t* w_bf_h  = !USE_FP8 ? (w_bf16  + static_cast<int64_t>(h) * N * K)      : nullptr;

    hy4_fp32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        // 1. Load sA[BM][32]: BM*8 float4s == nthreads -> 1 single load per thread!
        {
            const int r = tid >> 3;         // 0..BM-1
            const int c = (tid & 7) << 2;   // 0, 4, ..., 28
            const int gt = t0 + r;
            if (gt < T) {
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + (static_cast<int64_t>(gt) * H_loc + h) * K + k0 + c);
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
        // 2. Load & dequant sB[64][32]: 512 4-elem chunks (2 iters for 256th, 4 for 128th)
        const int kb = k0 >> 5;
        for (int idx = tid; idx < 512; idx += nthreads) {
            const int r  = idx >> 3;         // 0..63
            const int c  = (idx & 7) << 2;   // 0, 4, ..., 28
            const int gn = n0 + r;
            if (gn < N) {
                if constexpr (USE_FP8) {
                    const float sc = hy4_ue8m0_to_f32(w_sc_h[static_cast<int64_t>(gn) * k_blks + kb]);
                    const uint32_t p = *reinterpret_cast<const uint32_t*>(
                        w_fp8_h + static_cast<int64_t>(gn) * K + k0 + c);
                    const float2 fa = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(p));
                    const float2 fb = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(p >> 16));
                    sB[r][c + 0] = static_cast<__bf16>(fa.x * sc);
                    sB[r][c + 1] = static_cast<__bf16>(fa.y * sc);
                    sB[r][c + 2] = static_cast<__bf16>(fb.x * sc);
                    sB[r][c + 3] = static_cast<__bf16>(fb.y * sc);
                } else {
                    const uint2 b = *reinterpret_cast<const uint2*>(
                        w_bf_h + static_cast<int64_t>(gn) * K + k0 + c);
                    sB[r][c + 0] = static_cast<__bf16>(hy4_bf16_to_f32(b.x & 0xFFFFu));
                    sB[r][c + 1] = static_cast<__bf16>(hy4_bf16_to_f32(b.x >> 16));
                    sB[r][c + 2] = static_cast<__bf16>(hy4_bf16_to_f32(b.y & 0xFFFFu));
                    sB[r][c + 3] = static_cast<__bf16>(hy4_bf16_to_f32(b.y >> 16));
                }
            } else {
                sB[r][c + 0] = static_cast<__bf16>(0.0f);
                sB[r][c + 1] = static_cast<__bf16>(0.0f);
                sB[r][c + 2] = static_cast<__bf16>(0.0f);
                sB[r][c + 3] = static_cast<__bf16>(0.0f);
            }
        }
        __syncthreads();

        // 3. 2x gfx1201 BF16 WMMA (16x16x16)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 16 + lane_half * 8;
            hy4_bf16x8_t af, bf;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                af[i] = sA[warp_m * 16 + lane_row][kc + i];
                bf[i] = sB[warp_n * 16 + lane_row][kc + i];
            }
#if defined(__gfx1201__) || defined(__GFX12__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, acc);
#endif
        }
        __syncthreads();
    }

    const int gn = n0 + warp_n * 16 + lane_row;
    if (gn < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gt = t0 + warp_m * 16 + lane_half * 8 + i;
            if (gt < T) {
                const int64_t out_idx = (static_cast<int64_t>(gt) * H_loc + h) * N + gn;
                float val = acc[i];
                if (gate != nullptr) val *= hy4_sigmoid(gate[out_idx]);
                y[out_idx] = val;
            }
        }
    }
}

// ============================================================================
// 14. Absorbed Gated MLA Attention (BOTH SWA-512 AND DSA-2048, Learnable Sinks)
//     Zero-spill Split-K Wave32 design:
//       - 256 threads per block: s_q_abs[512] + s_q_rot[64] in LDS (2.3 KB)
//       - Each thread holds 2 elements of o_acc (2 VGPRs -> SCR=0B!)
// ============================================================================

template <bool USE_FP8, bool IS_DSA>
__global__ void hy4_mla_absorbed_attn_kernel(const float* __restrict__ q_abs,     // [T, H_loc, 512]
                                             const float* __restrict__ q_rot,     // [T, H_loc, 64]
                                             const float* __restrict__ sinks,     // [H_loc]
                                             const uint8_t* __restrict__ ckv_fp8,
                                             const uint8_t* __restrict__ ckv_sc,
                                             const uint16_t* __restrict__ ckv_bf16,
                                             const uint16_t* __restrict__ krot_bf16,
                                             const int32_t* __restrict__ topk_toks,
                                             float* __restrict__ o_out,           // [T, H_loc, 512] (if split_k==1)
                                             float* __restrict__ split_buf,       // [H_loc, split_k, 514] (if split_k>1)
                                             int T, int start_pos, const int32_t* __restrict__ pos_ptr,
                                             int H_loc, int kv_lora_rank, int rope_dim,
                                             bool is_ring, int capacity, int sliding_window,
                                             int index_topk, float softmax_scale, int split_k) {
    __shared__ float s_qa[512];
    __shared__ float s_qr[64];
    __shared__ float smem[32];

    int h = blockIdx.x;
    int t = (split_k > 1) ? 0 : blockIdx.y;
    int sp = (split_k > 1) ? blockIdx.y : 0;
    if (h >= H_loc || t >= T) return;

    int tid = threadIdx.x; // 0..255
    const float* qa_ptr = q_abs + (static_cast<int64_t>(t) * H_loc + h) * kv_lora_rank;
    const float* qr_ptr = q_rot + (static_cast<int64_t>(t) * H_loc + h) * rope_dim;
    s_qa[tid]       = qa_ptr[tid];
    s_qa[tid + 256] = qa_ptr[tid + 256];
    if (tid < rope_dim) s_qr[tid] = qr_ptr[tid];
    __syncthreads();

    int base = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    int q_pos = base + t;

    int k_start = 0, k_end = 0;
    if constexpr (IS_DSA) {
        int total_k = (q_pos + 1 < index_topk) ? (q_pos + 1) : index_topk;
        int chunk = (total_k + split_k - 1) / split_k;
        k_start = sp * chunk;
        k_end   = min(total_k, k_start + chunk);
    } else {
        int win_lo = max(0, q_pos - sliding_window + 1);
        int total_k = q_pos - win_lo + 1;
        int chunk = (total_k + split_k - 1) / split_k;
        k_start = win_lo + sp * chunk;
        k_end   = min(q_pos + 1, k_start + chunk);
    }

    float q0 = s_qa[tid];
    float q1 = s_qa[tid + 256];
    float qr = (tid < rope_dim) ? s_qr[tid] : 0.0f;

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    const int32_t* idx_row = IS_DSA ? (topk_toks + static_cast<int64_t>(t) * index_topk) : nullptr;
    int n_groups = kv_lora_rank >> 5; // 16
    int g0 = tid >> 5;                // 0..7
    int g1 = (tid + 256) >> 5;        // 8..15

    for (int ki = k_start; ki < k_end; ++ki) {
        int phys;
        if constexpr (IS_DSA) {
            phys = (q_pos + 1 < index_topk) ? ki : idx_row[ki];
            if (phys < 0 || phys > q_pos) continue;
        } else {
            phys = ki;
        }
        int slot = is_ring ? (phys % capacity) : phys;

        float v0, v1;
        if constexpr (USE_FP8) {
            const uint8_t* cp = ckv_fp8 + static_cast<int64_t>(slot) * kv_lora_rank;
            const uint8_t* sp_ptr = ckv_sc + static_cast<int64_t>(slot) * n_groups;
            v0 = hy4_fp8_e4m3fn_to_f32(cp[tid])       * hy4_ue8m0_to_f32(sp_ptr[g0]);
            v1 = hy4_fp8_e4m3fn_to_f32(cp[tid + 256]) * hy4_ue8m0_to_f32(sp_ptr[g1]);
        } else {
            const uint16_t* cp = ckv_bf16 + static_cast<int64_t>(slot) * kv_lora_rank;
            v0 = hy4_bf16_to_f32(cp[tid]);
            v1 = hy4_bf16_to_f32(cp[tid + 256]);
        }

        float p_dot = q0 * v0 + q1 * v1;
        if (tid < rope_dim) {
            float kr = hy4_bf16_to_f32(krot_bf16[static_cast<int64_t>(slot) * rope_dim + tid]);
            p_dot += qr * kr;
        }
        float score = hy4_block_sum(p_dot, smem) * softmax_scale;

        float m_new = fmaxf(m_val, score);
        float alpha = (m_val > -1e30f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        o0    = o0 * alpha + p * v0;
        o1    = o1 * alpha + p * v1;
        m_val = m_new;
    }

    if (split_k == 1) {
        // Incorporate learnable attention sink once and normalize!
        float sink_v = (sinks != nullptr) ? sinks[h] : -1e30f;
        float m_fin = (sinks != nullptr) ? fmaxf(m_val, sink_v) : m_val;
        float scale_o = (m_val > -1e30f) ? expf(m_val - m_fin) : 0.0f;
        float sink_e  = (sinks != nullptr) ? expf(sink_v - m_fin) : 0.0f;
        float inv_l = 1.0f / fmaxf(l_val * scale_o + sink_e, 1e-20f);
        float* dst = o_out + (static_cast<int64_t>(t) * H_loc + h) * kv_lora_rank;
        dst[tid]       = o0 * scale_o * inv_l;
        dst[tid + 256] = o1 * scale_o * inv_l;
    } else {
        float* sb = split_buf + (static_cast<int64_t>(h) * split_k + sp) * 514;
        sb[tid]       = o0;
        sb[tid + 256] = o1;
        if (tid == 0) { sb[512] = m_val; sb[513] = l_val; }
    }
}

// ============================================================================
// 14B. Native gfx1201 BF16 WMMA Absorbed Gated MLA Attention (16 Q heads/block!)
//      - 16x less KV bandwidth & FP8 dequant than scalar kernel; ZERO per-key barriers!
//      - 31.9 KB LDS (< 32 KB -> 2 workgroups/CU!), SCR=0B, SPILL=0!
//      - Supports SWA-512 ring, DSA-2048 top-k, DFly2.1 external top-k, AND Split-K!
// ============================================================================
template <bool USE_FP8, bool IS_DSA>
__global__ __launch_bounds__(128)
void hy4_mla_absorbed_attn_wmma_kernel(const float* __restrict__ q_abs,     // [T, H_loc, 512]
                                       const float* __restrict__ q_rot,     // [T, H_loc, 64]
                                       const float* __restrict__ sinks,     // [H_loc]
                                       const uint8_t* __restrict__ ckv_fp8,
                                       const uint8_t* __restrict__ ckv_sc,
                                       const uint16_t* __restrict__ ckv_bf16,
                                       const uint16_t* __restrict__ krot_bf16,
                                       const int32_t* __restrict__ topk_toks,
                                       float* __restrict__ o_out,           // [T, H_loc, 512] (if split_k==1)
                                       float* __restrict__ split_buf,       // [T, H_loc, split_k, 514] (if split_k>1)
                                       int T, int start_pos, const int32_t* __restrict__ pos_ptr,
                                       int H_loc, bool is_ring, int capacity, int sliding_window,
                                       int index_topk, float softmax_scale, int split_k,
                                       bool explicit_topk) {
    const int h0 = blockIdx.x * 16;
    const int t  = blockIdx.y / split_k;
    const int sp = blockIdx.y - t * split_k;
    if (h0 >= H_loc || t >= T) return;

    const int tid       = threadIdx.x; // 0..127 (4 waves)
    const int wid       = tid >> 5;    // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;   // 0..15
    const int lane_half = lane >> 4;   // 0..1

    __shared__ __bf16 sQ[16][576];     // 18,432 B (512 c_kv + 64 q_rot, pre-scaled!)
    __shared__ __bf16 sKV[64][68];     //  8,704 B
    __shared__ union {
        float  sS[16][64];             //  4,096 B
        __bf16 sP[16][68];             //  2,176 B
    } sp_u;                            //  4,096 B (total LDS = 31,744 B < 32 KB!)
    __shared__ int32_t s_slot[64];     //    256 B
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_rescale[16];
    __shared__ int32_t s_any_valid;

    // 1. Load Q_abs[16, 512] + Q_rot[16, 64] * softmax_scale into sQ once!
    const float* qa_base = q_abs + (static_cast<int64_t>(t) * H_loc + h0) * 512;
    const float* qr_base = q_rot + (static_cast<int64_t>(t) * H_loc + h0) * 64;
    for (int idx = tid; idx < 2048; idx += 128) {
        const int r  = idx >> 7;
        const int d4 = (idx & 127) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(qa_base + static_cast<int64_t>(r) * 512 + d4);
        sQ[r][d4 + 0] = static_cast<__bf16>(qv.x * softmax_scale);
        sQ[r][d4 + 1] = static_cast<__bf16>(qv.y * softmax_scale);
        sQ[r][d4 + 2] = static_cast<__bf16>(qv.z * softmax_scale);
        sQ[r][d4 + 3] = static_cast<__bf16>(qv.w * softmax_scale);
    }
    for (int idx = tid; idx < 256; idx += 128) {
        const int r  = idx >> 4;
        const int d4 = (idx & 15) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(qr_base + static_cast<int64_t>(r) * 64 + d4);
        sQ[r][512 + d4 + 0] = static_cast<__bf16>(qv.x * softmax_scale);
        sQ[r][512 + d4 + 1] = static_cast<__bf16>(qv.y * softmax_scale);
        sQ[r][512 + d4 + 2] = static_cast<__bf16>(qv.z * softmax_scale);
        sQ[r][512 + d4 + 3] = static_cast<__bf16>(qv.w * softmax_scale);
    }
    if (tid < 16) {
        if (split_k == 1 && sinks != nullptr) {
            s_m[tid] = sinks[h0 + tid];
            s_l[tid] = 1.0f;
        } else {
            s_m[tid] = -1e30f;
            s_l[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int base  = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int q_pos = base + t;
    const int cap_mask = (is_ring && (capacity & (capacity - 1)) == 0) ? (capacity - 1) : 0;

    int k_start = 0, k_end = 0;
    if constexpr (IS_DSA) {
        const int total_k = (!explicit_topk && (q_pos + 1 < index_topk)) ? (q_pos + 1) : index_topk;
        const int chunk = (total_k + split_k - 1) / split_k;
        k_start = sp * chunk;
        k_end   = min(total_k, k_start + chunk);
    } else {
        const int win_lo  = max(0, q_pos - sliding_window + 1);
        const int total_k = q_pos - win_lo + 1;
        const int chunk   = (total_k + split_k - 1) / split_k;
        k_start = win_lo + sp * chunk;
        k_end   = min(q_pos + 1, k_start + chunk);
    }

    const int32_t* idx_row = IS_DSA ? (topk_toks + static_cast<int64_t>(t) * index_topk) : nullptr;
    const bool use_direct_idx = IS_DSA && !explicit_topk && (q_pos + 1 < index_topk);

    hy4_fp32x8_t o_acc[8];
    #pragma unroll
    for (int dq = 0; dq < 8; ++dq) o_acc[dq] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = k_start; kb < k_end; kb += 64) {
        const int k_cnt = min(64, k_end - kb);
        if (tid == 0) s_any_valid = 0;
        __syncthreads();
        if (tid < 64) {
            int32_t slot = -1;
            if (tid < k_cnt) {
                int phys;
                if constexpr (IS_DSA) {
                    phys = use_direct_idx ? (kb + tid) : idx_row[kb + tid];
                    if (phys >= 0 && (explicit_topk || phys <= q_pos)) {
                        slot = is_ring ? (cap_mask ? (phys & cap_mask) : (phys % capacity)) : phys;
                    }
                } else {
                    phys = kb + tid;
                    slot = is_ring ? (cap_mask ? (phys & cap_mask) : (phys % capacity)) : phys;
                }
            }
            s_slot[tid] = slot;
            if (slot >= 0) s_any_valid = 1;
        }
        __syncthreads();
        if (!s_any_valid) {
            if (explicit_topk) break;
            continue;
        }

        // A. S[16, 64] = (Q_abs * scale) @ c_kv^T + (Q_rot * scale) @ k_rot^T
        hy4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int dq = 0; dq < 9; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;         // 0..63
                const int dl = (idx & 15) << 2;  // 0..60
                const int32_t slot = s_slot[kl];
                if (slot >= 0) {
                    if (dq < 8) {
                        if constexpr (USE_FP8) {
                            const uint8_t* cp = ckv_fp8 + static_cast<int64_t>(slot) * 512 + d_base + dl;
                            const float sc = hy4_ue8m0_to_f32(ckv_sc[static_cast<int64_t>(slot) * 16 + ((d_base + dl) >> 5)]);
                            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(cp);
                            const float2 p0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                            const float2 p1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                            sKV[kl][dl + 0] = static_cast<__bf16>(p0.x * sc);
                            sKV[kl][dl + 1] = static_cast<__bf16>(p0.y * sc);
                            sKV[kl][dl + 2] = static_cast<__bf16>(p1.x * sc);
                            sKV[kl][dl + 3] = static_cast<__bf16>(p1.y * sc);
                        } else {
                            const uint2 k4 = *reinterpret_cast<const uint2*>(
                                ckv_bf16 + static_cast<int64_t>(slot) * 512 + d_base + dl);
                            sKV[kl][dl + 0] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x & 0xFFFFu));
                            sKV[kl][dl + 1] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x >> 16));
                            sKV[kl][dl + 2] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y & 0xFFFFu));
                            sKV[kl][dl + 3] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y >> 16));
                        }
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            krot_bf16 + static_cast<int64_t>(slot) * 64 + dl);
                        sKV[kl][dl + 0] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x & 0xFFFFu));
                        sKV[kl][dl + 1] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x >> 16));
                        sKV[kl][dl + 2] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y & 0xFFFFu));
                        sKV[kl][dl + 3] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y >> 16));
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                hy4_bf16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sQ[lane_row][d_base + kd + i];
                    bf[i] = sKV[wid * 16 + lane_row][kd + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
#endif
            }
            __syncthreads();
        }

        const int kl = wid * 16 + lane_row;
        const bool k_valid = (s_slot[kl] >= 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sp_u.sS[lane_half * 8 + i][kl] = k_valid ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        // B. Online Softmax over sS[16][64] -> write sP[16][68] (register-buffered so union is 100% safe!)
        float e0_buf[4], e1_buf[4];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = wid + ri * 4;
            const float v0 = sp_u.sS[r][lane];
            const float v1 = sp_u.sS[r][lane + 32];
            const float mx = hy4_wave_max(fmaxf(v0, v1));
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, mx);
            const float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            const float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            const float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            const float ls  = hy4_wave_sum(e0 + e1);
            e0_buf[ri] = e0;
            e1_buf[ri] = e1;
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = wid + ri * 4;
            sp_u.sP[r][lane]      = static_cast<__bf16>(e0_buf[ri]);
            sp_u.sP[r][lane + 32] = static_cast<__bf16>(e1_buf[ri]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = s_rescale[lane_half * 8 + i];
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) o_acc[dq][i] *= rsc;
        }

        // C. O[16, 512] += P[16, 64] @ c_kv[64, 512]
        for (int dq = 0; dq < 8; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                const int32_t slot = s_slot[kl];
                if (slot >= 0) {
                    if constexpr (USE_FP8) {
                        const uint8_t* cp = ckv_fp8 + static_cast<int64_t>(slot) * 512 + d_base + dl;
                        const float sc = hy4_ue8m0_to_f32(ckv_sc[static_cast<int64_t>(slot) * 16 + ((d_base + dl) >> 5)]);
                        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(cp);
                        const float2 p0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                        const float2 p1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                        sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * sc);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            ckv_bf16 + static_cast<int64_t>(slot) * 512 + d_base + dl);
                        sKV[dl + 0][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x & 0xFFFFu));
                        sKV[dl + 1][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x >> 16));
                        sKV[dl + 2][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y & 0xFFFFu));
                        sKV[dl + 3][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y >> 16));
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                hy4_bf16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sp_u.sP[lane_row][kk + i];
                    bf[i] = sKV[wid * 16 + lane_row][kk + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                o_acc[dq] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, o_acc[dq]);
#endif
            }
            __syncthreads();
        }
    }

    // Write final normalized O (split_k==1) or partial (split_k>1)
    if (split_k == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            const float inv_l = 1.0f / fmaxf(s_l[r], 1e-20f);
            float* dst = o_out + (static_cast<int64_t>(t) * H_loc + h0 + r) * 512;
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) {
                dst[dq * 64 + wid * 16 + lane_row] = o_acc[dq][i] * inv_l;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            float* sb = split_buf + ((static_cast<int64_t>(t) * H_loc + h0 + r) * split_k + sp) * 514;
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) {
                sb[dq * 64 + wid * 16 + lane_row] = o_acc[dq][i];
            }
            if (wid == 0 && lane_row == 0) {
                sb[512] = s_m[r];
                sb[513] = s_l[r];
            }
        }
    }
}

// ============================================================================
// 14C. Ultra-Fast T==1 Vectorized Absorbed MLA Decode Kernel (128 threads = 4 waves!)
//      - 4 dims/thread (uint32 FP8 + 2x v_cvt_pk_f32_fp8_e32 = 128B full cache-line bursts!)
//      - 1 head x split_k=8 = 128..256 blocks saturating all 64 CUs, ZERO 64-key padding waste!
// ============================================================================
template <bool USE_FP8, bool IS_DSA>
__global__ __launch_bounds__(128)
void hy4_mla_absorbed_decode_vec_kernel(const float* __restrict__ q_abs,     // [1, H_loc, 512]
                                        const float* __restrict__ q_rot,     // [1, H_loc, 64]
                                        const float* __restrict__ sinks,     // [H_loc]
                                        const uint8_t* __restrict__ ckv_fp8,
                                        const uint8_t* __restrict__ ckv_sc,
                                        const uint16_t* __restrict__ ckv_bf16,
                                        const uint16_t* __restrict__ krot_bf16,
                                        const int32_t* __restrict__ topk_toks,
                                        float* __restrict__ o_out,
                                        float* __restrict__ split_buf,
                                        int start_pos, const int32_t* __restrict__ pos_ptr,
                                        int H_loc, bool is_ring, int capacity, int sliding_window,
                                        int index_topk, float softmax_scale, int split_k) {
    __shared__ float smem[4];
    const int h  = blockIdx.x;
    const int sp = blockIdx.y;
    if (h >= H_loc) return;

    const int tid  = threadIdx.x; // 0..127 (4 waves -> 4 dims/thread = 512 dims!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int d4   = tid << 2;    // 0, 4, ..., 508
    const int g32  = tid >> 3;    // 0..15 (exact 32-element UE8M0 group!)

    const float4 qv = *reinterpret_cast<const float4*>(q_abs + static_cast<int64_t>(h) * 512 + d4);
    const float q0 = qv.x * softmax_scale;
    const float q1 = qv.y * softmax_scale;
    const float q2 = qv.z * softmax_scale;
    const float q3 = qv.w * softmax_scale;
    float qr0 = 0.0f, qr1 = 0.0f;
    if (tid < 32) {
        const float2 qrv = *reinterpret_cast<const float2*>(q_rot + static_cast<int64_t>(h) * 64 + (tid << 1));
        qr0 = qrv.x * softmax_scale;
        qr1 = qrv.y * softmax_scale;
    }

    const int q_pos = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
    const int cap_mask = (is_ring && (capacity & (capacity - 1)) == 0) ? (capacity - 1) : 0;

    int k_start = 0, k_end = 0;
    if constexpr (IS_DSA) {
        const int total_k = (q_pos + 1 < index_topk) ? (q_pos + 1) : index_topk;
        const int chunk = (total_k + split_k - 1) / split_k;
        k_start = sp * chunk;
        k_end   = min(total_k, k_start + chunk);
    } else {
        const int win_lo  = max(0, q_pos - sliding_window + 1);
        const int total_k = q_pos - win_lo + 1;
        const int chunk   = (total_k + split_k - 1) / split_k;
        k_start = win_lo + sp * chunk;
        k_end   = min(q_pos + 1, k_start + chunk);
    }

    const bool use_direct = IS_DSA && (q_pos + 1 < index_topk);
    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int ki = k_start; ki < k_end; ++ki) {
        int phys;
        if constexpr (IS_DSA) {
            phys = use_direct ? ki : topk_toks[ki];
            if (phys < 0 || phys > q_pos) continue;
        } else {
            phys = ki;
        }
        const int slot = is_ring ? (cap_mask ? (phys & cap_mask) : (phys % capacity)) : phys;

        float v0, v1, v2, v3;
        if constexpr (USE_FP8) {
            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(ckv_fp8 + static_cast<int64_t>(slot) * 512 + d4);
            const float sc = hy4_ue8m0_to_f32(ckv_sc[static_cast<int64_t>(slot) * 16 + g32]);
            const float2 fa = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
            const float2 fb = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
            v0 = fa.x * sc; v1 = fa.y * sc; v2 = fb.x * sc; v3 = fb.y * sc;
        } else {
            const uint2 k4 = *reinterpret_cast<const uint2*>(ckv_bf16 + static_cast<int64_t>(slot) * 512 + d4);
            v0 = hy4_bf16_to_f32(k4.x & 0xFFFFu); v1 = hy4_bf16_to_f32(k4.x >> 16);
            v2 = hy4_bf16_to_f32(k4.y & 0xFFFFu); v3 = hy4_bf16_to_f32(k4.y >> 16);
        }

        float dot = fmaf(q0, v0, fmaf(q1, v1, fmaf(q2, v2, q3 * v3)));
        if (tid < 32) {
            const uint32_t kr2 = *reinterpret_cast<const uint32_t*>(krot_bf16 + static_cast<int64_t>(slot) * 64 + (tid << 1));
            dot = fmaf(qr0, hy4_bf16_to_f32(kr2 & 0xFFFFu), fmaf(qr1, hy4_bf16_to_f32(kr2 >> 16), dot));
        }

        // Fast 4-wave reduction (2nd barrier protects smem[0..3] before next ki overwrites it!)
        dot = hy4_wave_sum(dot);
        if (lane == 0) smem[wid] = dot;
        __syncthreads();
        const float score = smem[0] + smem[1] + smem[2] + smem[3];
        __syncthreads();

        const float m_new = fmaxf(m_val, score);
        const float alpha = (m_val > -1e30f) ? __expf(m_val - m_new) : 0.0f;
        const float p     = __expf(score - m_new);
        l_val = l_val * alpha + p;
        o0    = fmaf(o0, alpha, p * v0);
        o1    = fmaf(o1, alpha, p * v1);
        o2    = fmaf(o2, alpha, p * v2);
        o3    = fmaf(o3, alpha, p * v3);
        m_val = m_new;
    }

    if (split_k == 1) {
        const float sink_v  = (sinks != nullptr) ? sinks[h] : -1e30f;
        const float m_fin   = (sinks != nullptr) ? fmaxf(m_val, sink_v) : m_val;
        const float scale_o = (m_val > -1e30f) ? __expf(m_val - m_fin) : 0.0f;
        const float sink_e  = (sinks != nullptr) ? __expf(sink_v - m_fin) : 0.0f;
        const float inv_l   = scale_o / fmaxf(l_val * scale_o + sink_e, 1e-20f);
        *reinterpret_cast<float4*>(o_out + static_cast<int64_t>(h) * 512 + d4) =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    } else {
        float* sb = split_buf + (static_cast<int64_t>(h) * split_k + sp) * 514;
        *reinterpret_cast<float4*>(sb + d4) = make_float4(o0, o1, o2, o3);
        if (tid == 0) { sb[512] = m_val; sb[513] = l_val; }
    }
}

__global__ __launch_bounds__(128)
void hy4_mla_split_reduce_kernel(const float* __restrict__ split_buf,
                                 const float* __restrict__ sinks,
                                 float* __restrict__ o_out,
                                 int T, int H_loc, int split_k, int kv_lora_rank) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 -> float4 (4 dims/thread = 512 dims!)
    if (h >= H_loc || t >= T) return;

    const int ht = t * H_loc + h;
    const int d4 = tid << 2;
    float m_max = (sinks != nullptr) ? sinks[h] : -FLT_MAX;
    for (int s = 0; s < split_k; ++s) {
        float ms = split_buf[(static_cast<int64_t>(ht) * split_k + s) * 514 + 512];
        m_max = fmaxf(m_max, ms);
    }
    float l_sum = (sinks != nullptr) ? __expf(sinks[h] - m_max) : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float* sb = split_buf + (static_cast<int64_t>(ht) * split_k + s) * 514;
        const float ms = sb[512];
        const float ls = sb[513];
        if (ls > 0.0f && ms > -1e29f) {
            const float w = __expf(ms - m_max);
            l_sum += ls * w;
            if (d4 < kv_lora_rank) {
                const float4 sv = *reinterpret_cast<const float4*>(sb + d4);
                o0 = fmaf(sv.x, w, o0);
                o1 = fmaf(sv.y, w, o1);
                o2 = fmaf(sv.z, w, o2);
                o3 = fmaf(sv.w, w, o3);
            }
        }
    }
    if (d4 < kv_lora_rank) {
        const float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
        *reinterpret_cast<float4*>(o_out + static_cast<int64_t>(ht) * kv_lora_rank + d4) =
            make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    }
}

// ============================================================================
// 15. LatentMoE Router (Fast LDS Vectorized BF16/FP32 + 1-Wave32 Zero-Barrier Top-16!)
// ============================================================================

__global__ __launch_bounds__(256)
void hy4_router_scores_kernel(const float* __restrict__ x,
                              const void* __restrict__ w_gate,
                              bool w_is_fp32,
                              float* __restrict__ scores_out,
                              int T, int H, int n_experts) {
    // Grid: (ceil(n_experts / 16), T), Block: 256 (8 waves x 2 rows/wave = 16 experts/block!)
    __shared__ float sX[3072];
    const int t = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e0 = blockIdx.x * 16 + wid * 2;
    const int e1 = e0 + 1;
    if (t >= T) return;

    const float* x_t = x + static_cast<int64_t>(t) * H;
    if (H <= 3072 && (H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_t);
        float4* s4 = reinterpret_cast<float4*>(sX);
        for (int i = threadIdx.x; i < H4; i += 256) s4[i] = x4[i];
        __syncthreads();

        if (e0 >= n_experts) return;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (w_is_fp32) {
            const float4* w0 = reinterpret_cast<const float4*>(static_cast<const float*>(w_gate) + static_cast<int64_t>(e0) * H);
            const float4* w1 = (e1 < n_experts) ? (w0 + H4) : nullptr;
            for (int i = lane; i < H4; i += 32) {
                float4 xv = s4[i];
                float4 v0 = w0[i];
                acc0 = fmaf(xv.x, v0.x, fmaf(xv.y, v0.y, fmaf(xv.z, v0.z, fmaf(xv.w, v0.w, acc0))));
                if (w1 != nullptr) {
                    float4 v1 = w1[i];
                    acc1 = fmaf(xv.x, v1.x, fmaf(xv.y, v1.y, fmaf(xv.z, v1.z, fmaf(xv.w, v1.w, acc1))));
                }
            }
        } else {
            const uint2* w0 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w_gate) + static_cast<int64_t>(e0) * H);
            const uint2* w1 = (e1 < n_experts) ? (w0 + H4) : nullptr;
            for (int i = lane; i < H4; i += 32) {
                float4 xv = s4[i];
                uint2 b0 = w0[i];
                acc0 = fmaf(xv.x, hy4_bf16_to_f32(b0.x & 0xFFFFu),
                       fmaf(xv.y, hy4_bf16_to_f32(b0.x >> 16),
                       fmaf(xv.z, hy4_bf16_to_f32(b0.y & 0xFFFFu),
                       fmaf(xv.w, hy4_bf16_to_f32(b0.y >> 16), acc0))));
                if (w1 != nullptr) {
                    uint2 b1 = w1[i];
                    acc1 = fmaf(xv.x, hy4_bf16_to_f32(b1.x & 0xFFFFu),
                           fmaf(xv.y, hy4_bf16_to_f32(b1.x >> 16),
                           fmaf(xv.z, hy4_bf16_to_f32(b1.y & 0xFFFFu),
                           fmaf(xv.w, hy4_bf16_to_f32(b1.y >> 16), acc1))));
                }
            }
        }
        acc0 = hy4_wave_sum(acc0);
        if (e1 < n_experts) acc1 = hy4_wave_sum(acc1);
        if (lane == 0) {
            scores_out[static_cast<int64_t>(t) * n_experts + e0] = hy4_sigmoid(acc0);
            if (e1 < n_experts) scores_out[static_cast<int64_t>(t) * n_experts + e1] = hy4_sigmoid(acc1);
        }
        return;
    }

    for (int r = 0; r < 2; ++r) {
        int e = e0 + r;
        if (e >= n_experts) break;
        float acc = 0.0f;
        if (w_is_fp32) {
            const float* we = static_cast<const float*>(w_gate) + static_cast<int64_t>(e) * H;
            for (int i = lane; i < H; i += 32) acc += x_t[i] * we[i];
        } else {
            const uint16_t* we = static_cast<const uint16_t*>(w_gate) + static_cast<int64_t>(e) * H;
            for (int i = lane; i < H; i += 32) acc += x_t[i] * hy4_bf16_to_f32(we[i]);
        }
        acc = hy4_wave_sum(acc);
        if (lane == 0) scores_out[static_cast<int64_t>(t) * n_experts + e] = hy4_sigmoid(acc);
    }
}

// 512-Thread Register-Resident Exact Top-K Selection (1 expert/thread in VGPR, ZERO inner loop -> ~3us!)
__global__ __launch_bounds__(512)
void hy4_router_topk16_kernel(const float* __restrict__ scores,
                              const float* __restrict__ bias,
                              int32_t* __restrict__ topk_ids,
                              float* __restrict__ topk_weights,
                              int T, int n_experts, int topk, float route_scale,
                              bool apply_sigmoid) {
    __shared__ float s_wv[16];
    __shared__ int   s_wi[16];
    __shared__ int   s_win;
    __shared__ float s_sum;

    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid  = threadIdx.x; // 0..511 (16 waves!)
    const int wid  = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31

    const float* sc = scores + static_cast<int64_t>(t) * n_experts;
    float my_score  = 0.0f;
    float my_choice = -FLT_MAX;
    if (tid < n_experts) {
        float s = apply_sigmoid ? hy4_sigmoid(sc[tid]) : sc[tid];
        my_score  = s;
        my_choice = s + (bias != nullptr ? bias[tid] : 0.0f);
    }

    int32_t* out_id = topk_ids     + static_cast<int64_t>(t) * topk;
    float*   out_w  = topk_weights + static_cast<int64_t>(t) * topk;
    if (tid == 0) s_sum = 0.0f;
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float bv = my_choice;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int   oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();

        if (wid == 0) {
            float wv = (lane < 16) ? s_wv[lane] : -FLT_MAX;
            int   wi = (lane < 16) ? s_wi[lane] : n_experts;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(wv, off, 32);
                int   oi = __shfl_xor(wi, off, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) s_win = wi;
        }
        __syncthreads();

        const int win = s_win;
        if (tid == win) {
            out_id[k] = win;
            out_w[k]  = my_score;
            s_sum    += my_score;
            my_choice = -FLT_MAX;
        }
        __syncthreads();
    }

    if (tid < topk) {
        out_w[tid] = (out_w[tid] / (s_sum + 1e-20f)) * route_scale;
    }
}

// ============================================================================
// 16-17. Dense SwiGLU, Upper-Clamped SwiGLU, and BF16 Reference LatentMoE
// ============================================================================

__global__ void hy4_swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                  float* __restrict__ out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = hy4_silu(g[i]) * u[i];
}

__global__ void hy4_swiglu_clamp_upper_kernel(const float* __restrict__ gate_up,
                                              float* __restrict__ out,
                                              int rows, int inter_size, float limit) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(rows) * inter_size;
    if (idx >= total) return;
    int r = static_cast<int>(idx / inter_size);
    int j = static_cast<int>(idx - static_cast<int64_t>(r) * inter_size);
    const float* row = gate_up + static_cast<int64_t>(r) * (2 * inter_size);
    float g = row[j];
    float u = row[inter_size + j];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(limit, u));
    }
    out[idx] = hy4_silu(g) * u;
}

__global__ void hy4_bf16_moe_gate_up_kernel(const float* __restrict__ x_lat,
                                            const int32_t* __restrict__ topk_ids,
                                            const uint16_t* __restrict__ w_gate_up,
                                            float* __restrict__ mid_out,
                                            int T, int topk, int H_lat, int I, float swiglu_limit) {
    // Grid: (ceil(I / 8), T * topk), Block: 256 (8 waves -> 1 wave per inter dim j!)
    int slot = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 8 + wid;
    if (slot >= T * topk || j >= I) return;

    int e = topk_ids[slot];
    if (e < 0) {
        if (lane == 0) mid_out[static_cast<int64_t>(slot) * I + j] = 0.0f;
        return;
    }
    int t = slot / topk;
    const float* xt = x_lat + static_cast<int64_t>(t) * H_lat;
    const uint16_t* wg = w_gate_up + (static_cast<int64_t>(e) * (2 * I) + j) * H_lat;
    const uint16_t* wu = wg + static_cast<int64_t>(I) * H_lat;

    float g = 0.0f, u = 0.0f;
    for (int k = lane; k < H_lat; k += 32) {
        float x = xt[k];
        g += x * hy4_bf16_to_f32(wg[k]);
        u += x * hy4_bf16_to_f32(wu[k]);
    }
    g = hy4_wave_sum(g);
    u = hy4_wave_sum(u);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fmaxf(-swiglu_limit, fminf(swiglu_limit, u));
        }
        mid_out[static_cast<int64_t>(slot) * I + j] = hy4_silu(g) * u;
    }
}

__global__ void hy4_bf16_moe_down_accum_kernel(const float* __restrict__ mid,
                                               const int32_t* __restrict__ topk_ids,
                                               const float* __restrict__ topk_weights,
                                               const uint16_t* __restrict__ w_down,
                                               float* __restrict__ out_lat,
                                               int T, int topk, int H_lat, int I) {
    // Grid: (ceil(H_lat / 8), T), Block: 256 (8 waves -> 1 wave per output dim d!)
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 8 + wid;
    if (t >= T || d >= H_lat) return;

    float total = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int slot = t * topk + k;
        int e = topk_ids[slot];
        if (e < 0) continue;
        float w_scale = topk_weights[slot];
        const float* m_ptr = mid + static_cast<int64_t>(slot) * I;
        const uint16_t* wd = w_down + (static_cast<int64_t>(e) * H_lat + d) * I;
        float acc = 0.0f;
        for (int j = lane; j < I; j += 32) {
            acc += m_ptr[j] * hy4_bf16_to_f32(wd[j]);
        }
        acc = hy4_wave_sum(acc);
        if (lane == 0) total += w_scale * acc;
    }
    if (lane == 0) out_lat[static_cast<int64_t>(t) * H_lat + d] = total;
}

// ============================================================================
// 18. Vector Add & Split Helpers
// ============================================================================

__global__ void hy4_vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void hy4_split_q_nope_rot_kernel(const float* __restrict__ q_full,
                                            float* __restrict__ q_nope,
                                            float* __restrict__ q_rot,
                                            int T, int local_h, int nope_dim, int rope_dim) {
    int th = blockIdx.x;
    if (th >= T * local_h) return;
    int qk_dim = nope_dim + rope_dim;
    const float* src = q_full + static_cast<int64_t>(th) * qk_dim;
    float* dn = q_nope + static_cast<int64_t>(th) * nope_dim;
    float* dr = q_rot  + static_cast<int64_t>(th) * rope_dim;
    for (int i = threadIdx.x; i < nope_dim; i += blockDim.x) dn[i] = src[i];
    for (int i = threadIdx.x; i < rope_dim; i += blockDim.x) dr[i] = src[nope_dim + i];
}

__global__ void hy4_split_kv_pass_rot_kernel(const float* __restrict__ kv_raw,
                                             float* __restrict__ kv_pass,
                                             float* __restrict__ k_rot,
                                             int T, int kv_lora_rank, int rope_dim) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* src = kv_raw + static_cast<int64_t>(t) * (kv_lora_rank + rope_dim);
    float* dp = kv_pass + static_cast<int64_t>(t) * kv_lora_rank;
    float* dr = k_rot   + static_cast<int64_t>(t) * rope_dim;
    for (int i = threadIdx.x; i < kv_lora_rank; i += blockDim.x) dp[i] = src[i];
    for (int i = threadIdx.x; i < rope_dim; i += blockDim.x) dr[i] = src[kv_lora_rank + i];
}

// ============================================================================
// 19. Hy4.1 27-Layer ViT Helpers (Bilinear PosEmbed + Row Newline Append)
// ============================================================================

__global__ void hy4_vit_pos_embed_add_kernel(float* __restrict__ hidden,
                                             const float* __restrict__ pos_table, // [1 + pos_edge^2, D]
                                             int T_grid, int grid_h, int grid_w,
                                             int pos_edge, int D) {
    int idx = blockIdx.x;
    int total = T_grid * grid_h * grid_w;
    if (idx >= total) return;
    int hw = idx % (grid_h * grid_w);
    int y = hw / grid_w;
    int x = hw % grid_w;

    // Exact PyTorch F.interpolate(..., scale_factor=((h+0.1)/edge, (w+0.1)/edge), mode="bilinear", align_corners=False)
    // Note PyTorch computes output size = floor(edge * scale_factor) = floor(h + 0.1) = h, and real_scale = 1/scale_factor!
    float scale_h = (static_cast<float>(grid_h) + 0.1f) / static_cast<float>(pos_edge);
    float scale_w = (static_cast<float>(grid_w) + 0.1f) / static_cast<float>(pos_edge);
    float sy = (static_cast<float>(y) + 0.5f) / scale_h - 0.5f;
    float sx = (static_cast<float>(x) + 0.5f) / scale_w - 0.5f;
    sy = fmaxf(0.0f, fminf(static_cast<float>(pos_edge - 1), sy));
    sx = fmaxf(0.0f, fminf(static_cast<float>(pos_edge - 1), sx));

    int y0 = static_cast<int>(floorf(sy));
    int x0 = static_cast<int>(floorf(sx));
    int y1 = min(y0 + 1, pos_edge - 1);
    int x1 = min(x0 + 1, pos_edge - 1);
    float wy = sy - static_cast<float>(y0);
    float wx = sx - static_cast<float>(x0);

    // Index 0 in pos_table is CLS -> patch grid starts at row 1!
    const float* p00 = pos_table + static_cast<int64_t>(1 + y0 * pos_edge + x0) * D;
    const float* p01 = pos_table + static_cast<int64_t>(1 + y0 * pos_edge + x1) * D;
    const float* p10 = pos_table + static_cast<int64_t>(1 + y1 * pos_edge + x0) * D;
    const float* p11 = pos_table + static_cast<int64_t>(1 + y1 * pos_edge + x1) * D;
    float* dst = hidden + static_cast<int64_t>(idx) * D;

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
    }
}

__global__ void hy4_vit_append_newline_kernel(const float* __restrict__ merged,
                                              const float* __restrict__ newline,
                                              float* __restrict__ out,
                                              int T_grid, int mh, int mw, int D) {
    int out_idx = blockIdx.x;
    int total = T_grid * mh * (mw + 1);
    if (out_idx >= total) return;
    int row_stride = mw + 1;
    int frame_stride = mh * row_stride;
    int t = out_idx / frame_stride;
    int rem = out_idx - t * frame_stride;
    int r = rem / row_stride;
    int c = rem - r * row_stride;

    float* dst = out + static_cast<int64_t>(out_idx) * D;
    if (c == mw) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = newline[d];
    } else {
        const float* src = merged + static_cast<int64_t>((t * mh + r) * mw + c) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
    }
}

// ============================================================================
// 20. DFly2.1 Native Block-Parallel Speculative Drafting Kernels (SCR=0B, SPILL=0)
// ============================================================================

__global__ __launch_bounds__(512)
void hy4_dfly_norm_cat_kernel(const float* __restrict__ a_in,
                              const float* __restrict__ b_in,
                              const float* __restrict__ wa,
                              const float* __restrict__ wb,
                              float* __restrict__ out_2h,
                              int H, float rms_eps) {
    __shared__ float smem[32];
    const int tid = threadIdx.x;
    float sq_a = 0.0f, sq_b = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a_in);
        const float4* b4 = reinterpret_cast<const float4*>(b_in);
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 va = a4[i], vb = b4[i];
            sq_a = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, sq_a))));
            sq_b = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, sq_b))));
        }
        float ra = rsqrtf(hy4_block_sum(sq_a, smem) / static_cast<float>(H) + rms_eps);
        float rb = rsqrtf(hy4_block_sum(sq_b, smem) / static_cast<float>(H) + rms_eps);
        const float4* wa4 = reinterpret_cast<const float4*>(wa);
        const float4* wb4 = reinterpret_cast<const float4*>(wb);
        float4* oa4 = reinterpret_cast<float4*>(out_2h);
        float4* ob4 = oa4 + H4;
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 va = a4[i], wva = wa4[i];
            float4 vb = b4[i], wvb = wb4[i];
            oa4[i] = make_float4(va.x * ra * wva.x, va.y * ra * wva.y, va.z * ra * wva.z, va.w * ra * wva.w);
            ob4[i] = make_float4(vb.x * rb * wvb.x, vb.y * rb * wvb.y, vb.z * rb * wvb.z, vb.w * rb * wvb.w);
        }
        return;
    }
    for (int d = tid; d < H; d += blockDim.x) {
        sq_a += a_in[d] * a_in[d];
        sq_b += b_in[d] * b_in[d];
    }
    float ra = rsqrtf(hy4_block_sum(sq_a, smem) / static_cast<float>(H) + rms_eps);
    float rb = rsqrtf(hy4_block_sum(sq_b, smem) / static_cast<float>(H) + rms_eps);
    for (int d = tid; d < H; d += blockDim.x) {
        out_2h[d]     = a_in[d] * ra * wa[d];
        out_2h[H + d] = b_in[d] * rb * wb[d];
    }
}

__global__ __launch_bounds__(512)
void hy4_dfly_fuse012_add_kernel(float* __restrict__ blocks,
                                 const float* __restrict__ fused,
                                 const float* __restrict__ g0,
                                 const float* __restrict__ g1,
                                 const float* __restrict__ g2,
                                 int query_width, int H) {
    const int slot = blockIdx.x;
    if (slot >= query_width || slot >= 3) return;
    const float* gp = (slot == 0) ? g0 : ((slot == 1) ? g1 : g2);
    if (gp == nullptr) return;
    float* dst = blocks + static_cast<int64_t>(slot) * H;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* f4 = reinterpret_cast<const float4*>(fused);
        const float4* g4 = reinterpret_cast<const float4*>(gp);
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            float4 dv = d4[i], fv = f4[i], gv = g4[i];
            d4[i] = make_float4(fmaf(gv.x, fv.x, dv.x), fmaf(gv.y, fv.y, dv.y),
                                fmaf(gv.z, fv.z, dv.z), fmaf(gv.w, fv.w, dv.w));
        }
        return;
    }
    for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] += gp[d] * fused[d];
}

__global__ __launch_bounds__(256)
void hy4_dfly_build_topk_one_kernel(const int32_t* __restrict__ state_topk,
                                    int32_t* __restrict__ out_topk,
                                    int query_width, int target_topk, int draft_topk_stride,
                                    int anchor_pos, const int32_t* __restrict__ pos_ptr) {
    __shared__ int s_wave_cnt[8];
    __shared__ int s_base;
    const int j = blockIdx.x;
    if (j >= query_width) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int p = (pos_ptr != nullptr) ? pos_ptr[0] : anchor_pos;
    int32_t* dst = out_topk + static_cast<int64_t>(j) * draft_topk_stride;

    if (tid == 0) s_base = 0;
    __syncthreads();

    // 1. 100% deterministic wave+block prefix compaction of all valid history entries (< p)
    for (int i0 = 0; i0 < target_topk; i0 += 256) {
        const int idx = i0 + tid;
        const int32_t v = (idx < target_topk) ? state_topk[idx] : -1;
        const bool ok = (v >= 0 && v < p);
        const uint32_t mask = static_cast<uint32_t>(__ballot(ok));
        const int w_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_wave_cnt[wid] = __popc(mask);
        __syncthreads();

        int block_off = 0;
        for (int w = 0; w < wid; ++w) block_off += s_wave_cnt[w];
        const int cur_base = s_base;
        if (ok) {
            const int pos = cur_base + block_off + w_off;
            if (pos < target_topk) dst[pos] = v;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_wave_cnt[w];
            s_base = cur_base + tot;
        }
        __syncthreads();
    }
    const int nv = min(s_base, target_topk);

    // 2. Append causal block positions p .. p + j
    if (tid <= j && (nv + tid) < draft_topk_stride) {
        dst[nv + tid] = p + tid;
    }
    // 3. Pad remainder with -1
    for (int i = nv + j + 1 + tid; i < draft_topk_stride; i += 256) {
        dst[i] = -1;
    }
}

__global__ __launch_bounds__(512)
void hy4_dfly_res_add_norm_kernel(float* __restrict__ hidden,
                                  const float* __restrict__ sub_out,
                                  const float* __restrict__ post_norm_w,
                                  int T, int H, float rms_eps) {
    __shared__ float smem[32];
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* sub = sub_out + static_cast<int64_t>(t) * H;
    float* dst = hidden + static_cast<int64_t>(t) * H;
    float rstd = 1.0f;
    if (post_norm_w != nullptr) {
        float sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) sq += sub[d] * sub[d];
        rstd = rsqrtf(hy4_block_sum(sq, smem) / static_cast<float>(H) + rms_eps);
    }
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = (post_norm_w != nullptr) ? (sub[d] * rstd * post_norm_w[d]) : sub[d];
        dst[d] += v;
    }
}

// Fused Rank-128 LogitCorrection (out_proj [V_local, 128] @ (low * slot_scale)) + base_logits + Local Argmax!
template <bool W_IS_BF16>
__global__ __launch_bounds__(256)
void hy4_dfly_lc_add_argmax_s1_kernel(const float* __restrict__ base_logits,
                                      const void* __restrict__ out_proj,
                                      const float* __restrict__ low,
                                      float slot_scale,
                                      int V_local, int rank,
                                      float* __restrict__ blk_vals,
                                      int32_t* __restrict__ blk_idx) {
    // Grid: ceil(V_local / 128), Block: 256 (8 waves x 16 rows/wave = 128 vocab rows/block!)
    __shared__ float s_low[256];
    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    if (tid < rank) s_low[tid] = low[tid] * slot_scale;
    __syncthreads();

    // Load 4 floats of low into registers per lane when rank == 128 (zero LDS reads in row loop!)
    float lv0 = 0.0f, lv1 = 0.0f, lv2 = 0.0f, lv3 = 0.0f;
    if (rank == 128) {
        const float4 lv = *reinterpret_cast<const float4*>(&s_low[lane << 2]);
        lv0 = lv.x; lv1 = lv.y; lv2 = lv.z; lv3 = lv.w;
    }

    const int v_base = blockIdx.x * 128 + wid * 16;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int r = 0; r < 16; ++r) {
        const int v = v_base + r;
        if (v >= V_local) break;
        float dot = 0.0f;
        if (rank == 128) {
            if constexpr (W_IS_BF16) {
                const uint2 b = *reinterpret_cast<const uint2*>(
                    static_cast<const uint16_t*>(out_proj) + static_cast<int64_t>(v) * 128 + (lane << 2));
                dot = fmaf(lv0, hy4_bf16_to_f32(b.x & 0xFFFFu),
                      fmaf(lv1, hy4_bf16_to_f32(b.x >> 16),
                      fmaf(lv2, hy4_bf16_to_f32(b.y & 0xFFFFu),
                           lv3 * hy4_bf16_to_f32(b.y >> 16))));
            } else {
                const float4 w = *reinterpret_cast<const float4*>(
                    static_cast<const float*>(out_proj) + static_cast<int64_t>(v) * 128 + (lane << 2));
                dot = fmaf(lv0, w.x, fmaf(lv1, w.y, fmaf(lv2, w.z, lv3 * w.w)));
            }
        } else {
            if constexpr (W_IS_BF16) {
                const uint16_t* wp = static_cast<const uint16_t*>(out_proj) + static_cast<int64_t>(v) * rank;
                for (int k = lane; k < rank; k += 32) dot = fmaf(s_low[k], hy4_bf16_to_f32(wp[k]), dot);
            } else {
                const float* wp = static_cast<const float*>(out_proj) + static_cast<int64_t>(v) * rank;
                for (int k = lane; k < rank; k += 32) dot = fmaf(s_low[k], wp[k], dot);
            }
        }
        dot = hy4_wave_sum(dot);
        if (lane == 0) {
            float val = base_logits[v] + dot;
            if (val > best_v || (val == best_v && v < best_i)) {
                best_v = val;
                best_i = v;
            }
        }
    }

    if (lane == 0) { s_bv[wid] = best_v; s_bi[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
        int32_t bi = (lane < 8) ? s_bi[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            blk_vals[blockIdx.x] = bv;
            blk_idx[blockIdx.x]  = bi;
        }
    }
}

__global__ __launch_bounds__(256)
void hy4_dfly_argmax_s2_kernel(const float* __restrict__ blk_vals,
                               const int32_t* __restrict__ blk_idx,
                               float* __restrict__ out_val,
                               int32_t* __restrict__ out_idx,
                               int num_blks) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < num_blks; i += 256) {
        float v = blk_vals[i];
        int32_t idx = blk_idx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { out_val[0] = v; out_idx[0] = idx; }
    }
}

__global__ __launch_bounds__(256)
void hy4_dfly_conf_score_kernel(const float* __restrict__ h_slot,
                                const float* __restrict__ low,
                                float slot_scale,
                                const float* __restrict__ conf_w,
                                const float* __restrict__ conf_b,
                                float* __restrict__ out_prob,
                                int H, int rank) {
    __shared__ float smem[32];
    float acc = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        acc = fmaf(h_slot[d], conf_w[d], acc);
    }
    if (low != nullptr && rank > 0) {
        for (int k = threadIdx.x; k < rank; k += blockDim.x) {
            acc = fmaf(low[k] * slot_scale, conf_w[H + k], acc);
        }
    }
    float total = hy4_block_sum(acc, smem);
    if (threadIdx.x == 0) {
        float b = (conf_b != nullptr) ? conf_b[0] : 0.0f;
        out_prob[0] = hy4_sigmoid(total + b);
    }
}

// ============================================================================
// 21. Batched Decode & Batched DFly2.1 Speculative Kernels (SCR=0B, SPILL=0)
// ============================================================================

__global__ __launch_bounds__(256)
void hy4_split_q_mrope_batch_kernel(const float* __restrict__ q_full,
                                    float* __restrict__ q_nope,
                                    float* __restrict__ q_rot,
                                    int B, int V, int local_h, int nope_dim, int rope_dim,
                                    float rope_theta, const int32_t* __restrict__ seq_rope_pos) {
    const int th = blockIdx.x;
    const int T = B * V;
    if (th >= T * local_h) return;
    const int t = th / local_h;
    const int b = t / V;
    const int k = t - b * V;
    const int qk_dim = nope_dim + rope_dim;
    const float* src = q_full + static_cast<int64_t>(th) * qk_dim;
    float* dn = q_nope + static_cast<int64_t>(th) * nope_dim;
    float* dr = q_rot  + static_cast<int64_t>(th) * rope_dim;

    if ((nope_dim & 3) == 0) {
        const int n4 = nope_dim >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dn);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < nope_dim; i += blockDim.x) dn[i] = src[i];
    }

    const int j = threadIdx.x;
    if (j < (rope_dim >> 1)) {
        const int p = seq_rope_pos[b] + k;
        float c, s;
        hy4_mrope_cos_sin(j, rope_dim, rope_theta, p, p, p, c, s);
        const float x0 = src[nope_dim + 2 * j];
        const float x1 = src[nope_dim + 2 * j + 1];
        dr[2 * j]     = x0 * c - x1 * s;
        dr[2 * j + 1] = x1 * c + x0 * s;
    }
}

__global__ __launch_bounds__(32)
void hy4_mrope_interleaved_batch_kernel(float* __restrict__ x,
                                        int B, int V, int n_heads, int head_dim, int rope_dim,
                                        float rope_theta, const int32_t* __restrict__ seq_rope_pos) {
    const int th = blockIdx.x;
    const int T = B * V;
    if (th >= T * n_heads) return;
    const int t = th / n_heads;
    const int h = th - t * n_heads;
    const int j = threadIdx.x;
    if (j >= (rope_dim >> 1)) return;
    const int b = t / V;
    const int k = t - b * V;
    const int p = seq_rope_pos[b] + k;

    float c, s;
    hy4_mrope_cos_sin(j, rope_dim, rope_theta, p, p, p, c, s);
    float* ptr = x + (static_cast<int64_t>(t) * n_heads + h) * head_dim + (head_dim - rope_dim);
    const float x0 = ptr[2 * j];
    const float x1 = ptr[2 * j + 1];
    ptr[2 * j]     = x0 * c - x1 * s;
    ptr[2 * j + 1] = x1 * c + x0 * s;
}

template <bool USE_FP8>
__global__ __launch_bounds__(256)
void hy4_kv_norm_mrope_write_batch_kernel(const float* __restrict__ kv_raw,
                                          const float* __restrict__ kv_a_norm,
                                          uint8_t* const* __restrict__ ckv_fp8_ptrs,
                                          uint8_t* const* __restrict__ ckv_sc_ptrs,
                                          uint16_t* const* __restrict__ ckv_bf16_ptrs,
                                          uint16_t* const* __restrict__ krot_ptrs,
                                          const int32_t* __restrict__ seq_kv_cap,
                                          const int32_t* __restrict__ seq_kv_pos,
                                          const int32_t* __restrict__ seq_rope_pos,
                                          int B, int V, bool is_ring,
                                          int kv_lora_rank, int rope_dim,
                                          float rope_theta, float rms_eps) {
    __shared__ float smem[32];
    const int t = blockIdx.x;
    if (t >= B * V) return;
    const int b = t / V;
    const int k = t - b * V;
    const int pos = seq_kv_pos[b] + k;
    const int cap = seq_kv_cap[b];
    const int slot = is_ring ? (pos % cap) : pos;
    if (slot < 0 || slot >= cap) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const float* src = kv_raw + static_cast<int64_t>(t) * (kv_lora_rank + rope_dim);

    const float raw0 = src[tid];
    const float raw1 = src[tid + 256];
    const float rstd = rsqrtf(hy4_block_sum(raw0 * raw0 + raw1 * raw1, smem) / static_cast<float>(kv_lora_rank) + rms_eps);
    const float v0 = raw0 * rstd * kv_a_norm[tid];
    const float v1 = raw1 * rstd * kv_a_norm[tid + 256];

    if constexpr (USE_FP8) {
        const int n_groups = kv_lora_rank >> 5;
        uint8_t* out_c = ckv_fp8_ptrs[b] + static_cast<int64_t>(slot) * kv_lora_rank;
        uint8_t* out_s = ckv_sc_ptrs[b]  + static_cast<int64_t>(slot) * n_groups;

        float am0 = hy4_wave_max(fabsf(v0));
        uint8_t su0 = hy4_f32_to_ue8m0_ceil(am0 * (1.0f / 448.0f));
        float sc0 = hy4_ue8m0_to_f32(su0);
        out_c[tid] = hy4_f32_to_fp8_e4m3fn(v0 * ((sc0 > 0.0f) ? (1.0f / sc0) : 0.0f));
        if (lane == 0) out_s[wid] = su0;

        float am1 = hy4_wave_max(fabsf(v1));
        uint8_t su1 = hy4_f32_to_ue8m0_ceil(am1 * (1.0f / 448.0f));
        float sc1 = hy4_ue8m0_to_f32(su1);
        out_c[tid + 256] = hy4_f32_to_fp8_e4m3fn(v1 * ((sc1 > 0.0f) ? (1.0f / sc1) : 0.0f));
        if (lane == 0) out_s[wid + 8] = su1;
    } else {
        uint16_t* out_c = ckv_bf16_ptrs[b] + static_cast<int64_t>(slot) * kv_lora_rank;
        out_c[tid]       = hy4_f32_to_bf16(v0);
        out_c[tid + 256] = hy4_f32_to_bf16(v1);
    }

    if (tid < (rope_dim >> 1)) {
        const int rpos = seq_rope_pos[b] + k;
        float c, s;
        hy4_mrope_cos_sin(tid, rope_dim, rope_theta, rpos, rpos, rpos, c, s);
        const float x0 = src[kv_lora_rank + 2 * tid];
        const float x1 = src[kv_lora_rank + 2 * tid + 1];
        uint16_t* out_kr = krot_ptrs[b] + static_cast<int64_t>(slot) * rope_dim;
        out_kr[2 * tid]     = hy4_f32_to_bf16(x0 * c - x1 * s);
        out_kr[2 * tid + 1] = hy4_f32_to_bf16(x1 * c + x0 * s);
    }
}

__global__ __launch_bounds__(128)
void hy4_indexer_pool_and_store_batch_kernel(const float* __restrict__ tok_keys,
                                             const float* __restrict__ w_val,
                                             const float* __restrict__ w_gate,
                                             const float* __restrict__ pos_bias,
                                             const float* __restrict__ key_norm,
                                             uint16_t* const* __restrict__ k_groups_ptrs,
                                             float* const* __restrict__ tail_keys_ptrs,
                                             int32_t* const* __restrict__ tail_pos3_ptrs,
                                             float* const* __restrict__ recent_keys_ptrs,
                                             int32_t* const* __restrict__ recent_pos3_ptrs,
                                             const int32_t* __restrict__ cap_groups_arr,
                                             const int32_t* __restrict__ seq_kv_pos,
                                             const int32_t* __restrict__ seq_rope_pos,
                                             int B, int V, float rope_theta, float rms_eps) {
    __shared__ float s_grp[4][128];
    __shared__ float s_pooled[128];
    __shared__ float smem[32];
    __shared__ int32_t s_p0[3];

    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= B || d >= 128) return;

    uint16_t* k_groups    = k_groups_ptrs[b];
    float*    tail_keys   = tail_keys_ptrs[b];
    int32_t*  tail_pos3   = tail_pos3_ptrs[b];
    float*    recent_keys = recent_keys_ptrs[b];
    int32_t*  recent_pos3 = recent_pos3_ptrs[b];
    const int cap_groups  = cap_groups_arr[b];
    const int base_pos    = seq_kv_pos[b];
    const int rope_base   = seq_rope_pos[b];
    const int tail_len    = base_pos & 3;
    const float* seq_tk   = tok_keys + static_cast<int64_t>(b) * V * 128;

    for (int s = 0; s < tail_len; ++s) s_grp[s][d] = tail_keys[s * 128 + d];
    if (d < 3 && tail_len > 0) s_p0[d] = tail_pos3[d];
    __syncthreads();

    for (int t = 0; t < V; ++t) {
        const int cur_pos = base_pos + t;
        const int slot = cur_pos & 3;
        const float tk_val = seq_tk[static_cast<int64_t>(t) * 128 + d];
        s_grp[slot][d] = tk_val;
        if (recent_keys != nullptr) {
            recent_keys[static_cast<int64_t>(cur_pos & 15) * 128 + d] = tk_val;
        }
        if (d < 3) {
            const int32_t pv = rope_base + t;
            if (recent_pos3 != nullptr) recent_pos3[(cur_pos & 15) * 3 + d] = pv;
            if (slot == 0) s_p0[d] = pv;
        }
        __syncthreads();

        if (slot == 3) {
            const int g = cur_pos >> 2;
            if (g < cap_groups) {
                const float* wv_row = w_val  + static_cast<int64_t>(d) * 128;
                const float* wg_row = w_gate + static_cast<int64_t>(d) * 128;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                float g0 = pos_bias[0 * 128 + d];
                float g1 = pos_bias[1 * 128 + d];
                float g2 = pos_bias[2 * 128 + d];
                float g3 = pos_bias[3 * 128 + d];

                for (int k = 0; k < 128; ++k) {
                    const float wv = wv_row[k];
                    const float wg = wg_row[k];
                    const float x0 = s_grp[0][k], x1 = s_grp[1][k], x2 = s_grp[2][k], x3 = s_grp[3][k];
                    v0 += wv * x0; v1 += wv * x1; v2 += wv * x2; v3 += wv * x3;
                    g0 += wg * x0; g1 += wg * x1; g2 += wg * x2; g3 += wg * x3;
                }
                const float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
                const float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm), e3 = expf(g3 - gm);
                const float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) / (e0 + e1 + e2 + e3);

                const float rstd = rsqrtf(hy4_block_sum(pooled * pooled, smem) * (1.0f / 128.0f) + rms_eps);
                s_pooled[d] = pooled * rstd * key_norm[d];
                __syncthreads();

                float out_val = s_pooled[d];
                if (d >= 64) {
                    const int j = (d - 64) >> 1;
                    float c, s;
                    hy4_mrope_cos_sin(j, 64, rope_theta, s_p0[0], s_p0[1], s_p0[2], c, s);
                    const float a = s_pooled[64 + 2 * j];
                    const float b_v = s_pooled[64 + 2 * j + 1];
                    out_val = ((d & 1) == 0) ? (a * c - b_v * s) : (b_v * c + a * s);
                }
                k_groups[static_cast<int64_t>(g) * 128 + d] = hy4_f32_to_bf16(out_val);
            }
            __syncthreads();
        }
    }

    const int new_tail = (base_pos + V) & 3;
    for (int s = 0; s < new_tail; ++s) tail_keys[s * 128 + d] = s_grp[s][d];
    if (d < 3 && new_tail > 0) tail_pos3[d] = s_p0[d];
}

__global__ __launch_bounds__(128)
void hy4_indexer_restore_tail_batch_kernel(float* const* __restrict__ recent_keys_ptrs,
                                           int32_t* const* __restrict__ recent_pos3_ptrs,
                                           float* const* __restrict__ tail_keys_ptrs,
                                           int32_t* const* __restrict__ tail_pos3_ptrs,
                                           const int32_t* __restrict__ new_pos_arr,
                                           int B, int num_dsa) {
    const int b   = blockIdx.x;
    const int dsa = blockIdx.y;
    const int d   = threadIdx.x;
    if (b >= B || dsa >= num_dsa || d >= 128) return;
    const int idx = dsa * B + b;
    const float* recent_keys   = recent_keys_ptrs[idx];
    const int32_t* recent_pos3 = recent_pos3_ptrs[idx];
    float* tail_keys           = tail_keys_ptrs[idx];
    int32_t* tail_pos3         = tail_pos3_ptrs[idx];
    if (recent_keys == nullptr) return;
    const int new_pos   = new_pos_arr[b];
    const int new_tail  = new_pos & 3;
    const int tail_pos0 = new_pos - new_tail;
    for (int s = 0; s < new_tail; ++s) {
        const int p = tail_pos0 + s;
        tail_keys[s * 128 + d] = recent_keys[static_cast<int64_t>(p & 15) * 128 + d];
    }
    if (d < 3 && new_tail > 0 && recent_pos3 != nullptr) {
        tail_pos3[d] = recent_pos3[(tail_pos0 & 15) * 3 + d];
    }
}

__global__ __launch_bounds__(256)
void hy4_indexer_scores_batch_kernel(const float* __restrict__ q_ix,
                                     const float* __restrict__ head_w,
                                     const uint16_t* const* __restrict__ k_grp_ptrs,
                                     float* __restrict__ scores,
                                     const int32_t* __restrict__ seq_kv_pos,
                                     int B, int V, int n_heads, int head_dim,
                                     int stride, float w_scale) {
    const int t = blockIdx.y;
    if (t >= B * V) return;
    const int b = t / V;
    const int k = t - b * V;
    const int q_pos = seq_kv_pos[b] + k;
    const int own_group = q_pos >> 2;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + wid;
    if (g >= own_group) return;

    const uint16_t* kg = k_grp_ptrs[b] + static_cast<int64_t>(g) * head_dim;
    const float k0 = hy4_bf16_to_f32(kg[lane]);
    const float k1 = hy4_bf16_to_f32(kg[32 + lane]);
    const float k2 = hy4_bf16_to_f32(kg[64 + lane]);
    const float k3 = hy4_bf16_to_f32(kg[96 + lane]);

    const float* qt = q_ix   + static_cast<int64_t>(t) * n_heads * head_dim;
    const float* wt = head_w + static_cast<int64_t>(t) * n_heads;

    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = qt + h * head_dim;
        float dot = qh[lane] * k0 + qh[32 + lane] * k1 + qh[64 + lane] * k2 + qh[96 + lane] * k3;
        dot = hy4_wave_sum(dot);
        if (lane == 0) {
            const float r = (dot > 0.0f) ? dot : 0.0f;
            total += (wt[h] * w_scale) * r;
        }
    }
    if (lane == 0) scores[static_cast<int64_t>(t) * stride + g] = total;
}

__global__ __launch_bounds__(256)
void hy4_indexer_select_batch_kernel(const float* __restrict__ scores,
                                     int32_t* __restrict__ topk_tokens,
                                     const int32_t* __restrict__ seq_kv_pos,
                                     int B, int V, int stride, int index_topk) {
    __shared__ uint32_t s_hist[256];
    __shared__ int      s_count;
    __shared__ uint32_t s_thresh;
    __shared__ int      s_gt_cnt;

    const int t = blockIdx.x;
    if (t >= B * V) return;
    const int b = t / V;
    const int k = t - b * V;
    const int q_pos = seq_kv_pos[b] + k;
    const int own_group = q_pos >> 2;
    const int prior_budget_groups = (index_topk >> 2) - 1;
    const int prior_budget_tokens = prior_budget_groups << 2;
    int32_t* out_t = topk_tokens + static_cast<int64_t>(t) * index_topk;

    if (own_group <= prior_budget_groups) {
        for (int i = threadIdx.x; i < prior_budget_tokens; i += blockDim.x) {
            const int g = i >> 2;
            out_t[i] = (g < own_group) ? i : -1;
        }
        if (threadIdx.x < 4) {
            const int tok = (own_group << 2) + threadIdx.x;
            out_t[prior_budget_tokens + threadIdx.x] = (tok <= q_pos) ? tok : -1;
        }
        return;
    }

    const float* sc = scores + static_cast<int64_t>(t) * stride;
    uint32_t prefix = 0;
    int k_rem = prior_budget_groups;

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        s_hist[threadIdx.x] = 0;
        __syncthreads();

        for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
            const uint32_t bits = __float_as_uint(sc[g]);
            const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if ((key & mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int acc = 0;
            uint32_t chosen = 0;
            for (int bb = 255; bb >= 0; --bb) {
                const int c = static_cast<int>(s_hist[bb]);
                if (acc + c >= k_rem) {
                    chosen = static_cast<uint32_t>(bb);
                    k_rem -= acc;
                    break;
                }
                acc += c;
            }
            prefix |= (chosen << shift);
            s_thresh = prefix;
            s_gt_cnt = k_rem;
        }
        __syncthreads();
        prefix = s_thresh;
        k_rem  = s_gt_cnt;
    }

    const uint32_t thresh = s_thresh;
    if (threadIdx.x == 0) s_count = 0;
    __syncthreads();

    for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
        const uint32_t bits = __float_as_uint(sc[g]);
        const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if (key > thresh) {
            const int pos = atomicAdd(&s_count, 1);
            if (pos < prior_budget_groups) {
                const int base_tok = g << 2;
                out_t[pos * 4 + 0] = base_tok + 0;
                out_t[pos * 4 + 1] = base_tok + 1;
                out_t[pos * 4 + 2] = base_tok + 2;
                out_t[pos * 4 + 3] = base_tok + 3;
            }
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < own_group; g += blockDim.x) {
        const uint32_t bits = __float_as_uint(sc[g]);
        const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if (key == thresh) {
            const int pos = atomicAdd(&s_count, 1);
            if (pos < prior_budget_groups) {
                const int base_tok = g << 2;
                out_t[pos * 4 + 0] = base_tok + 0;
                out_t[pos * 4 + 1] = base_tok + 1;
                out_t[pos * 4 + 2] = base_tok + 2;
                out_t[pos * 4 + 3] = base_tok + 3;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 4) {
        const int tok = (own_group << 2) + threadIdx.x;
        out_t[prior_budget_tokens + threadIdx.x] = (tok <= q_pos) ? tok : -1;
    }
}

template <bool USE_FP8, bool IS_DSA>
__global__ __launch_bounds__(128)
void hy4_mla_absorbed_attn_wmma_batch_kernel(const float* __restrict__ q_abs,
                                             const float* __restrict__ q_rot,
                                             const float* __restrict__ sinks,
                                             const uint8_t* const* __restrict__ ckv_fp8_ptrs,
                                             const uint8_t* const* __restrict__ ckv_sc_ptrs,
                                             const uint16_t* const* __restrict__ ckv_bf16_ptrs,
                                             const uint16_t* const* __restrict__ krot_ptrs,
                                             const int32_t* __restrict__ seq_kv_cap,
                                             const int32_t* __restrict__ seq_kv_pos,
                                             const int32_t* __restrict__ topk_toks,
                                             float* __restrict__ o_out,
                                             float* __restrict__ split_buf,
                                             int B, int V, int H_loc, bool is_ring,
                                             int sliding_window, int index_topk,
                                             float softmax_scale, int split_k,
                                             bool explicit_topk) {
    const int h0 = blockIdx.x * 16;
    const int t  = blockIdx.y / split_k;
    const int sp = blockIdx.y - t * split_k;
    const int T  = B * V;
    if (h0 >= H_loc || t >= T) return;

    const int b = t / V;
    const int k = t - b * V;
    const int q_pos    = seq_kv_pos[b] + k;
    const int capacity = seq_kv_cap[b];
    const uint8_t*  ckv_fp8   = USE_FP8  ? ckv_fp8_ptrs[b]  : nullptr;
    const uint8_t*  ckv_sc    = USE_FP8  ? ckv_sc_ptrs[b]   : nullptr;
    const uint16_t* ckv_bf16  = !USE_FP8 ? ckv_bf16_ptrs[b] : nullptr;
    const uint16_t* krot_bf16 = krot_ptrs[b];

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;

    __shared__ __bf16 sQ[16][576];
    __shared__ __bf16 sKV[64][68];
    __shared__ union {
        float  sS[16][64];
        __bf16 sP[16][68];
    } sp_u;
    __shared__ int32_t s_slot[64];
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_rescale[16];
    __shared__ int32_t s_any_valid;

    const float* qa_base = q_abs + (static_cast<int64_t>(t) * H_loc + h0) * 512;
    const float* qr_base = q_rot + (static_cast<int64_t>(t) * H_loc + h0) * 64;
    for (int idx = tid; idx < 2048; idx += 128) {
        const int r  = idx >> 7;
        const int d4 = (idx & 127) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(qa_base + static_cast<int64_t>(r) * 512 + d4);
        sQ[r][d4 + 0] = static_cast<__bf16>(qv.x * softmax_scale);
        sQ[r][d4 + 1] = static_cast<__bf16>(qv.y * softmax_scale);
        sQ[r][d4 + 2] = static_cast<__bf16>(qv.z * softmax_scale);
        sQ[r][d4 + 3] = static_cast<__bf16>(qv.w * softmax_scale);
    }
    for (int idx = tid; idx < 256; idx += 128) {
        const int r  = idx >> 4;
        const int d4 = (idx & 15) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(qr_base + static_cast<int64_t>(r) * 64 + d4);
        sQ[r][512 + d4 + 0] = static_cast<__bf16>(qv.x * softmax_scale);
        sQ[r][512 + d4 + 1] = static_cast<__bf16>(qv.y * softmax_scale);
        sQ[r][512 + d4 + 2] = static_cast<__bf16>(qv.z * softmax_scale);
        sQ[r][512 + d4 + 3] = static_cast<__bf16>(qv.w * softmax_scale);
    }
    if (tid < 16) {
        if (split_k == 1 && sinks != nullptr) {
            s_m[tid] = sinks[h0 + tid];
            s_l[tid] = 1.0f;
        } else {
            s_m[tid] = -1e30f;
            s_l[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int cap_mask = (is_ring && (capacity & (capacity - 1)) == 0) ? (capacity - 1) : 0;

    int k_start = 0, k_end = 0;
    if constexpr (IS_DSA) {
        const int total_k = (!explicit_topk && (q_pos + 1 < index_topk)) ? (q_pos + 1) : index_topk;
        const int chunk = (total_k + split_k - 1) / split_k;
        k_start = sp * chunk;
        k_end   = min(total_k, k_start + chunk);
    } else {
        const int win_lo  = max(0, q_pos - sliding_window + 1);
        const int total_k = q_pos - win_lo + 1;
        const int chunk   = (total_k + split_k - 1) / split_k;
        k_start = win_lo + sp * chunk;
        k_end   = min(q_pos + 1, k_start + chunk);
    }

    const int32_t* idx_row = IS_DSA ? (topk_toks + static_cast<int64_t>(t) * index_topk) : nullptr;
    const bool use_direct_idx = IS_DSA && !explicit_topk && (q_pos + 1 < index_topk);

    hy4_fp32x8_t o_acc[8];
    #pragma unroll
    for (int dq = 0; dq < 8; ++dq) o_acc[dq] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = k_start; kb < k_end; kb += 64) {
        const int k_cnt = min(64, k_end - kb);
        if (tid == 0) s_any_valid = 0;
        __syncthreads();
        if (tid < 64) {
            int32_t slot = -1;
            if (tid < k_cnt) {
                int phys;
                if constexpr (IS_DSA) {
                    phys = use_direct_idx ? (kb + tid) : idx_row[kb + tid];
                    if (phys >= 0 && (explicit_topk || phys <= q_pos)) {
                        slot = is_ring ? (cap_mask ? (phys & cap_mask) : (phys % capacity)) : phys;
                    }
                } else {
                    phys = kb + tid;
                    slot = is_ring ? (cap_mask ? (phys & cap_mask) : (phys % capacity)) : phys;
                }
            }
            s_slot[tid] = slot;
            if (slot >= 0) s_any_valid = 1;
        }
        __syncthreads();
        if (!s_any_valid) {
            if (explicit_topk) break;
            continue;
        }

        hy4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int dq = 0; dq < 9; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                const int32_t slot = s_slot[kl];
                if (slot >= 0) {
                    if (dq < 8) {
                        if constexpr (USE_FP8) {
                            const uint8_t* cp = ckv_fp8 + static_cast<int64_t>(slot) * 512 + d_base + dl;
                            const float sc = hy4_ue8m0_to_f32(ckv_sc[static_cast<int64_t>(slot) * 16 + ((d_base + dl) >> 5)]);
                            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(cp);
                            const float2 p0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                            const float2 p1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                            sKV[kl][dl + 0] = static_cast<__bf16>(p0.x * sc);
                            sKV[kl][dl + 1] = static_cast<__bf16>(p0.y * sc);
                            sKV[kl][dl + 2] = static_cast<__bf16>(p1.x * sc);
                            sKV[kl][dl + 3] = static_cast<__bf16>(p1.y * sc);
                        } else {
                            const uint2 k4 = *reinterpret_cast<const uint2*>(
                                ckv_bf16 + static_cast<int64_t>(slot) * 512 + d_base + dl);
                            sKV[kl][dl + 0] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x & 0xFFFFu));
                            sKV[kl][dl + 1] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x >> 16));
                            sKV[kl][dl + 2] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y & 0xFFFFu));
                            sKV[kl][dl + 3] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y >> 16));
                        }
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            krot_bf16 + static_cast<int64_t>(slot) * 64 + dl);
                        sKV[kl][dl + 0] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x & 0xFFFFu));
                        sKV[kl][dl + 1] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x >> 16));
                        sKV[kl][dl + 2] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y & 0xFFFFu));
                        sKV[kl][dl + 3] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y >> 16));
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                hy4_bf16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sQ[lane_row][d_base + kd + i];
                    bf[i] = sKV[wid * 16 + lane_row][kd + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
#endif
            }
            __syncthreads();
        }

        const int kl = wid * 16 + lane_row;
        const bool k_valid = (s_slot[kl] >= 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sp_u.sS[lane_half * 8 + i][kl] = k_valid ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        float e0_buf[4], e1_buf[4];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = wid + ri * 4;
            const float v0 = sp_u.sS[r][lane];
            const float v1 = sp_u.sS[r][lane + 32];
            const float mx = hy4_wave_max(fmaxf(v0, v1));
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, mx);
            const float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            const float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            const float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            const float ls  = hy4_wave_sum(e0 + e1);
            e0_buf[ri] = e0;
            e1_buf[ri] = e1;
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = wid + ri * 4;
            sp_u.sP[r][lane]      = static_cast<__bf16>(e0_buf[ri]);
            sp_u.sP[r][lane + 32] = static_cast<__bf16>(e1_buf[ri]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = s_rescale[lane_half * 8 + i];
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) o_acc[dq][i] *= rsc;
        }

        for (int dq = 0; dq < 8; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                const int32_t slot = s_slot[kl];
                if (slot >= 0) {
                    if constexpr (USE_FP8) {
                        const uint8_t* cp = ckv_fp8 + static_cast<int64_t>(slot) * 512 + d_base + dl;
                        const float sc = hy4_ue8m0_to_f32(ckv_sc[static_cast<int64_t>(slot) * 16 + ((d_base + dl) >> 5)]);
                        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(cp);
                        const float2 p0 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                        const float2 p1 = hy4_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                        sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * sc);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            ckv_bf16 + static_cast<int64_t>(slot) * 512 + d_base + dl);
                        sKV[dl + 0][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x & 0xFFFFu));
                        sKV[dl + 1][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.x >> 16));
                        sKV[dl + 2][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y & 0xFFFFu));
                        sKV[dl + 3][kl] = static_cast<__bf16>(hy4_bf16_to_f32(k4.y >> 16));
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                hy4_bf16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sp_u.sP[lane_row][kk + i];
                    bf[i] = sKV[wid * 16 + lane_row][kk + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                o_acc[dq] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, o_acc[dq]);
#endif
            }
            __syncthreads();
        }
    }

    if (split_k == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            const float inv_l = 1.0f / fmaxf(s_l[r], 1e-20f);
            float* dst = o_out + (static_cast<int64_t>(t) * H_loc + h0 + r) * 512;
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) {
                dst[dq * 64 + wid * 16 + lane_row] = o_acc[dq][i] * inv_l;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            float* sb = split_buf + ((static_cast<int64_t>(t) * H_loc + h0 + r) * split_k + sp) * 514;
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) {
                sb[dq * 64 + wid * 16 + lane_row] = o_acc[dq][i];
            }
            if (wid == 0 && lane_row == 0) {
                sb[512] = s_m[r];
                sb[513] = s_l[r];
            }
        }
    }
}

__global__ __launch_bounds__(512)
void hy4_dfly_fuse012_cat_batch_kernel(const float* __restrict__ dfly_hidden,
                                       const float* const* __restrict__ target_h_ptrs,
                                       const float* __restrict__ wa,
                                       const float* __restrict__ wb,
                                       float* __restrict__ out_2h,
                                       int B, int query_width, int H, float rms_eps) {
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* a_in = dfly_hidden + static_cast<int64_t>(b) * query_width * H;
    const float* b_in = target_h_ptrs[b];
    float* dst_2h = out_2h + static_cast<int64_t>(b) * 2 * H;
    const int tid = threadIdx.x;

    float sq_a = 0.0f, sq_b = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a_in);
        const float4* b4 = reinterpret_cast<const float4*>(b_in);
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 va = a4[i], vb = b4[i];
            sq_a = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, sq_a))));
            sq_b = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, sq_b))));
        }
        const float ra = rsqrtf(hy4_block_sum(sq_a, smem) / static_cast<float>(H) + rms_eps);
        const float rb = rsqrtf(hy4_block_sum(sq_b, smem) / static_cast<float>(H) + rms_eps);
        const float4* wa4 = reinterpret_cast<const float4*>(wa);
        const float4* wb4 = reinterpret_cast<const float4*>(wb);
        float4* oa4 = reinterpret_cast<float4*>(dst_2h);
        float4* ob4 = oa4 + H4;
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 va = a4[i], wva = wa4[i];
            float4 vb = b4[i], wvb = wb4[i];
            oa4[i] = make_float4(va.x * ra * wva.x, va.y * ra * wva.y, va.z * ra * wva.z, va.w * ra * wva.w);
            ob4[i] = make_float4(vb.x * rb * wvb.x, vb.y * rb * wvb.y, vb.z * rb * wvb.z, vb.w * rb * wvb.w);
        }
        return;
    }
    for (int d = tid; d < H; d += blockDim.x) {
        sq_a += a_in[d] * a_in[d];
        sq_b += b_in[d] * b_in[d];
    }
    const float ra = rsqrtf(hy4_block_sum(sq_a, smem) / static_cast<float>(H) + rms_eps);
    const float rb = rsqrtf(hy4_block_sum(sq_b, smem) / static_cast<float>(H) + rms_eps);
    for (int d = tid; d < H; d += blockDim.x) {
        dst_2h[d]     = a_in[d] * ra * wa[d];
        dst_2h[H + d] = b_in[d] * rb * wb[d];
    }
}

__global__ __launch_bounds__(512)
void hy4_dfly_fuse012_add_batch_kernel(float* __restrict__ dfly_hidden,
                                       const float* __restrict__ fused,
                                       const float* __restrict__ g0,
                                       const float* __restrict__ g1,
                                       const float* __restrict__ g2,
                                       int B, int query_width, int H) {
    const int slot = blockIdx.x;
    const int b    = blockIdx.y;
    if (b >= B || slot >= query_width || slot >= 3) return;
    const float* gp = (slot == 0) ? g0 : ((slot == 1) ? g1 : g2);
    if (gp == nullptr) return;
    float* dst = dfly_hidden + (static_cast<int64_t>(b) * query_width + slot) * H;
    const float* fb = fused + static_cast<int64_t>(b) * H;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* f4 = reinterpret_cast<const float4*>(fb);
        const float4* g4 = reinterpret_cast<const float4*>(gp);
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            float4 dv = d4[i], fv = f4[i], gv = g4[i];
            d4[i] = make_float4(fmaf(gv.x, fv.x, dv.x), fmaf(gv.y, fv.y, dv.y),
                                fmaf(gv.z, fv.z, dv.z), fmaf(gv.w, fv.w, dv.w));
        }
        return;
    }
    for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] += gp[d] * fb[d];
}

__global__ __launch_bounds__(256)
void hy4_dfly_build_topk_batch_kernel(const int32_t* const* __restrict__ state_topk_ptrs,
                                      int32_t* __restrict__ out_topk_all,
                                      const int32_t* __restrict__ seq_kv_pos,
                                      int B, int num_layers, int query_width,
                                      int target_topk, int draft_topk_stride) {
    __shared__ int s_wave_cnt[8];
    __shared__ int s_base;
    const int j = blockIdx.x;
    const int b = blockIdx.y;
    const int l = blockIdx.z;
    if (j >= query_width || b >= B || l >= num_layers) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int p = seq_kv_pos[b];
    const int32_t* state_topk = state_topk_ptrs[l * B + b];
    int32_t* dst = out_topk_all + (static_cast<int64_t>(l * B + b) * query_width + j) * draft_topk_stride;

    if (tid == 0) s_base = 0;
    __syncthreads();

    for (int i0 = 0; i0 < target_topk; i0 += 256) {
        const int idx = i0 + tid;
        const int32_t v = (idx < target_topk) ? state_topk[idx] : -1;
        const bool ok = (v >= 0 && v < p);
        const uint32_t mask = static_cast<uint32_t>(__ballot(ok));
        const int w_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_wave_cnt[wid] = __popc(mask);
        __syncthreads();

        int block_off = 0;
        for (int w = 0; w < wid; ++w) block_off += s_wave_cnt[w];
        const int cur_base = s_base;
        if (ok) {
            const int pos = cur_base + block_off + w_off;
            if (pos < target_topk) dst[pos] = v;
        }
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_wave_cnt[w];
            s_base = cur_base + tot;
        }
        __syncthreads();
    }
    const int nv = min(s_base, target_topk);
    if (tid <= j && (nv + tid) < draft_topk_stride) dst[nv + tid] = p + tid;
    for (int i = nv + j + 1 + tid; i < draft_topk_stride; i += 256) dst[i] = -1;
}

__global__ __launch_bounds__(512)
void hy4_dfly_lc_cat_batch_kernel(const float* __restrict__ dfly_hidden,
                                  const float* __restrict__ prev_emb,
                                  const float* __restrict__ wa,
                                  const float* __restrict__ wb,
                                  float* __restrict__ out_2h,
                                  int B, int query_width, int step, int H, float rms_eps) {
    __shared__ float smem[32];
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* a_in = dfly_hidden + (static_cast<int64_t>(b) * query_width + step) * H;
    const float* b_in = prev_emb + static_cast<int64_t>(b) * H;
    float* dst_2h = out_2h + static_cast<int64_t>(b) * 2 * H;
    const int tid = threadIdx.x;

    float sq_a = 0.0f, sq_b = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a_in);
        const float4* b4 = reinterpret_cast<const float4*>(b_in);
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 va = a4[i], vb = b4[i];
            sq_a = fmaf(va.x, va.x, fmaf(va.y, va.y, fmaf(va.z, va.z, fmaf(va.w, va.w, sq_a))));
            sq_b = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, fmaf(vb.z, vb.z, fmaf(vb.w, vb.w, sq_b))));
        }
        const float ra = rsqrtf(hy4_block_sum(sq_a, smem) / static_cast<float>(H) + rms_eps);
        const float rb = rsqrtf(hy4_block_sum(sq_b, smem) / static_cast<float>(H) + rms_eps);
        const float4* wa4 = reinterpret_cast<const float4*>(wa);
        const float4* wb4 = reinterpret_cast<const float4*>(wb);
        float4* oa4 = reinterpret_cast<float4*>(dst_2h);
        float4* ob4 = oa4 + H4;
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 va = a4[i], wva = wa4[i];
            float4 vb = b4[i], wvb = wb4[i];
            oa4[i] = make_float4(va.x * ra * wva.x, va.y * ra * wva.y, va.z * ra * wva.z, va.w * ra * wva.w);
            ob4[i] = make_float4(vb.x * rb * wvb.x, vb.y * rb * wvb.y, vb.z * rb * wvb.z, vb.w * rb * wvb.w);
        }
        return;
    }
    for (int d = tid; d < H; d += blockDim.x) {
        sq_a += a_in[d] * a_in[d];
        sq_b += b_in[d] * b_in[d];
    }
    const float ra = rsqrtf(hy4_block_sum(sq_a, smem) / static_cast<float>(H) + rms_eps);
    const float rb = rsqrtf(hy4_block_sum(sq_b, smem) / static_cast<float>(H) + rms_eps);
    for (int d = tid; d < H; d += blockDim.x) {
        dst_2h[d]     = a_in[d] * ra * wa[d];
        dst_2h[H + d] = b_in[d] * rb * wb[d];
    }
}

template <bool W_IS_BF16>
__global__ __launch_bounds__(256)
void hy4_dfly_lc_add_argmax_s1_batch_kernel(const float* __restrict__ base_logits_all,
                                            const void* __restrict__ out_proj,
                                            const float* __restrict__ low_all,
                                            float slot_scale,
                                            int B, int query_width, int step,
                                            int V_local, int rank, int num_blks,
                                            float* __restrict__ blk_vals,
                                            int32_t* __restrict__ blk_idx) {
    // Grid: (B, num_blks) -> consecutive blocks share out_proj rows in L2/MALL!
    __shared__ float s_low[256];
    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];

    const int b   = blockIdx.x;
    const int blk = blockIdx.y;
    if (b >= B || blk >= num_blks) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* low = low_all + static_cast<int64_t>(b) * rank;
    if (tid < rank) s_low[tid] = low[tid] * slot_scale;
    __syncthreads();

    float lv0 = 0.0f, lv1 = 0.0f, lv2 = 0.0f, lv3 = 0.0f;
    if (rank == 128) {
        const float4 lv = *reinterpret_cast<const float4*>(&s_low[lane << 2]);
        lv0 = lv.x; lv1 = lv.y; lv2 = lv.z; lv3 = lv.w;
    }

    const float* base_logits = base_logits_all + (static_cast<int64_t>(b) * query_width + step) * V_local;
    const int v_base = blk * 128 + wid * 16;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int r = 0; r < 16; ++r) {
        const int v = v_base + r;
        if (v >= V_local) break;
        float dot = 0.0f;
        if (rank == 128) {
            if constexpr (W_IS_BF16) {
                const uint2 b2 = *reinterpret_cast<const uint2*>(
                    static_cast<const uint16_t*>(out_proj) + static_cast<int64_t>(v) * 128 + (lane << 2));
                dot = fmaf(lv0, hy4_bf16_to_f32(b2.x & 0xFFFFu),
                      fmaf(lv1, hy4_bf16_to_f32(b2.x >> 16),
                      fmaf(lv2, hy4_bf16_to_f32(b2.y & 0xFFFFu),
                           lv3 * hy4_bf16_to_f32(b2.y >> 16))));
            } else {
                const float4 w = *reinterpret_cast<const float4*>(
                    static_cast<const float*>(out_proj) + static_cast<int64_t>(v) * 128 + (lane << 2));
                dot = fmaf(lv0, w.x, fmaf(lv1, w.y, fmaf(lv2, w.z, lv3 * w.w)));
            }
        } else {
            if constexpr (W_IS_BF16) {
                const uint16_t* wp = static_cast<const uint16_t*>(out_proj) + static_cast<int64_t>(v) * rank;
                for (int k = lane; k < rank; k += 32) dot = fmaf(s_low[k], hy4_bf16_to_f32(wp[k]), dot);
            } else {
                const float* wp = static_cast<const float*>(out_proj) + static_cast<int64_t>(v) * rank;
                for (int k = lane; k < rank; k += 32) dot = fmaf(s_low[k], wp[k], dot);
            }
        }
        dot = hy4_wave_sum(dot);
        if (lane == 0) {
            const float val = base_logits[v] + dot;
            if (val > best_v || (val == best_v && v < best_i)) {
                best_v = val;
                best_i = v;
            }
        }
    }

    if (lane == 0) { s_bv[wid] = best_v; s_bi[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
        int32_t bi = (lane < 8) ? s_bi[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            blk_vals[static_cast<int64_t>(b) * num_blks + blk] = bv;
            blk_idx[static_cast<int64_t>(b) * num_blks + blk]  = bi;
        }
    }
}

__global__ __launch_bounds__(256)
void hy4_dfly_argmax_s2_batch_kernel(const float* __restrict__ blk_vals,
                                     const int32_t* __restrict__ blk_idx,
                                     float* __restrict__ out_val,
                                     int32_t* __restrict__ out_idx,
                                     int B, int num_blks) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float*   bv_row = blk_vals + static_cast<int64_t>(b) * num_blks;
    const int32_t* bi_row = blk_idx  + static_cast<int64_t>(b) * num_blks;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < num_blks; i += 256) {
        const float v = bv_row[i];
        const int32_t idx = bi_row[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -FLT_MAX;
        int32_t idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int32_t oi = __shfl_xor(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { out_val[b] = v; out_idx[b] = idx; }
    }
}

} // namespace

// ============================================================================
// Host Launchers
// ============================================================================

void launch_hy4_embed_repeat_hc(const void* d_embed_w, Codec embed_codec, uint32_t embed_seed,
                                const int32_t* d_tokens, float* d_hc_streams,
                                int T, int H, int hc_mult, hipStream_t stream) {
    if (T <= 0) return;
    if (embed_codec == Codec::BF16) {
        hipLaunchKernelGGL(hy4_embed_bf16_repeat_hc_kernel, dim3(T), dim3(256), 0, stream,
                           static_cast<const uint16_t*>(d_embed_w), d_tokens, d_hc_streams,
                           T, H, hc_mult);
    } else if (is_ft_codec(embed_codec)) {
        // Dequantize into the last stream slice [T, H] of d_hc_streams (zero overlap!), then broadcast to 0..hc_mult-1
        float* d_src = d_hc_streams + static_cast<int64_t>(T) * (hc_mult - 1) * H;
        launch_ft_embed_lookup(d_tokens, d_embed_w, embed_codec, 120832, d_src, T, H, embed_seed, stream);
        if (hc_mult > 1) {
            hipLaunchKernelGGL(hy4_repeat_hc_from_fp32_kernel, dim3(T), dim3(256), 0, stream,
                               d_src, d_hc_streams, T, H, hc_mult);
        }
    } else {
        throw std::runtime_error(std::string("Unsupported Hy4.1 embed codec: ") + codec_name(embed_codec));
    }
}

void launch_hy4_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                        int T, int D, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_rmsnorm_kernel, dim3(T), dim3(256), 0, stream, d_x, d_w, d_out, T, D, eps);
}

void launch_hy4_ihc_pre(const float* d_hc_streams, const float* d_hc_fn,
                        const float* d_hc_base, const float* d_hc_scale,
                        const float* d_norm_w,
                        float* d_post_out, float* d_sub_in_out,
                        int T, int H, int hc_mult, float hc_mag,
                        float rms_eps, float hc_eps, hipStream_t stream,
                        float* d_partials) {
    if (T <= 0) return;
    if (d_partials != nullptr && T <= 8 && hc_mult == 4 && (H & 3) == 0 && H <= 8192) {
        constexpr int ksplit = 8;
        hipLaunchKernelGGL(hy4_ihc_pre_splitk_kernel, dim3(8 * ksplit, T), dim3(256), 0, stream,
                           d_hc_streams, d_hc_fn, d_partials, T, 4 * H, ksplit);
        hipLaunchKernelGGL(hy4_ihc_pre_finish_kernel, dim3(T), dim3(512), 0, stream,
                           d_hc_streams, d_partials, d_hc_base, d_hc_scale, d_norm_w,
                           d_post_out, d_sub_in_out, T, H, ksplit, hc_mag, rms_eps, hc_eps);
        return;
    }
    hipLaunchKernelGGL(hy4_ihc_pre_kernel, dim3(T), dim3(256), 0, stream,
                       d_hc_streams, d_hc_fn, d_hc_base, d_hc_scale, d_norm_w,
                       d_post_out, d_sub_in_out, T, H, hc_mult, hc_mag, rms_eps, hc_eps);
}

void launch_hy4_ihc_post_add(float* d_hc_streams, const float* d_sub_out,
                             const float* d_post, const float* d_post_norm_w,
                             int T, int H, int hc_mult, float rms_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_ihc_post_add_kernel, dim3(T), dim3(512), 0, stream,
                       d_hc_streams, d_sub_out, d_post, d_post_norm_w, T, H, hc_mult, rms_eps);
}

void launch_hy4_hc_head_norm(const float* d_hc_streams, const float* d_hc_fn,
                             const float* d_hc_base, const float* d_hc_scale,
                             const float* d_final_norm_w, float* d_out,
                             int T, int H, int hc_mult,
                             float rms_eps, float hc_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_hc_head_norm_kernel, dim3(T), dim3(512), 0, stream,
                       d_hc_streams, d_hc_fn, d_hc_base, d_hc_scale, d_final_norm_w,
                       d_out, T, H, hc_mult, rms_eps, hc_eps);
}

void launch_hy4_engram_head_norm(const float* d_raw, const float* d_head_norms,
                                 float* d_normed, int T, int num_heads, int head_dim,
                                 float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_engram_head_norm_kernel, dim3(T * num_heads), dim3(32), 0, stream,
                       d_raw, d_head_norms, d_normed, T, num_heads, head_dim, eps);
}

void launch_hy4_add_bias_inplace(float* d_x, const float* d_bias, int T, int D, hipStream_t stream) {
    int64_t n = static_cast<int64_t>(T) * D;
    if (n <= 0) return;
    hipLaunchKernelGGL(hy4_add_bias_inplace_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)),
                       dim3(256), 0, stream, d_x, d_bias, T, D);
}

void launch_hy4_engram_gate_add(float* d_hc_streams,
                                const float* d_keys, const float* d_val,
                                const float* d_norm_key, const float* d_norm_query,
                                const float* d_pre_gamma, const float* d_hc_scales,
                                const uint8_t* d_ple_mask,
                                int T, int H, int hc_mult, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_engram_gate_add_kernel, dim3(T), dim3(512), 0, stream,
                       d_hc_streams, d_keys, d_val, d_norm_key, d_norm_query,
                       d_pre_gamma, d_hc_scales, d_ple_mask, T, H, hc_mult, eps);
}

void launch_hy4_mrope_interleaved(float* d_x, int T, int n_heads, int head_dim, int rope_dim,
                                  float rope_theta, int start_pos,
                                  const int32_t* d_pos3, const int32_t* d_pos_ptr,
                                  hipStream_t stream) {
    if (T <= 0 || n_heads <= 0) return;
    hipLaunchKernelGGL(hy4_mrope_interleaved_kernel, dim3(T * n_heads), dim3(32), 0, stream,
                       d_x, T, n_heads, head_dim, rope_dim, rope_theta, start_pos, d_pos3, d_pos_ptr);
}

void launch_hy4_kv_latent_write(const float* d_ckv, const float* d_krot,
                                Hy4LatentKVCache& cache,
                                int T, int start_pos, const int32_t* d_pos_ptr,
                                hipStream_t stream) {
    if (T <= 0) return;
    if (cache.use_fp8) {
        hipLaunchKernelGGL(hy4_kv_latent_write_fp8_kernel, dim3(T), dim3(256), 0, stream,
                           d_ckv, d_krot, cache.d_ckv_fp8, cache.d_ckv_scale, cache.d_krot_bf16,
                           T, start_pos, d_pos_ptr, cache.is_ring, cache.capacity,
                           cache.kv_lora_rank, cache.rope_dim);
    } else {
        hipLaunchKernelGGL(hy4_kv_latent_write_bf16_kernel, dim3(T), dim3(256), 0, stream,
                           d_ckv, d_krot, cache.d_ckv_bf16, cache.d_krot_bf16,
                           T, start_pos, d_pos_ptr, cache.is_ring, cache.capacity,
                           cache.kv_lora_rank, cache.rope_dim);
    }
}

void launch_hy4_split_q_mrope(const float* d_q_full, float* d_q_nope, float* d_q_rot,
                              int T, int local_h, int nope_dim, int rope_dim,
                              float rope_theta, int start_pos,
                              const int32_t* d_pos3, const int32_t* d_pos_ptr,
                              hipStream_t stream) {
    if (T <= 0 || local_h <= 0) return;
    hipLaunchKernelGGL(hy4_split_q_mrope_kernel, dim3(T * local_h), dim3(256), 0, stream,
                       d_q_full, d_q_nope, d_q_rot, T, local_h, nope_dim, rope_dim,
                       rope_theta, start_pos, d_pos3, d_pos_ptr);
}

void launch_hy4_kv_norm_mrope_write(const float* d_kv_raw, const float* d_kv_a_norm,
                                    Hy4LatentKVCache& cache,
                                    int T, int start_pos,
                                    const int32_t* d_pos3, const int32_t* d_pos_ptr,
                                    float rope_theta, float rms_eps,
                                    hipStream_t stream, int rope_delta) {
    if (T <= 0) return;
    if (cache.use_fp8) {
        hipLaunchKernelGGL((hy4_kv_norm_mrope_write_kernel<true>), dim3(T), dim3(256), 0, stream,
                           d_kv_raw, d_kv_a_norm, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                           cache.d_krot_bf16, T, start_pos, d_pos3, d_pos_ptr,
                           cache.is_ring, cache.capacity, cache.kv_lora_rank, cache.rope_dim,
                           rope_theta, rms_eps, rope_delta);
    } else {
        hipLaunchKernelGGL((hy4_kv_norm_mrope_write_kernel<false>), dim3(T), dim3(256), 0, stream,
                           d_kv_raw, d_kv_a_norm, nullptr, nullptr, cache.d_ckv_bf16,
                           cache.d_krot_bf16, T, start_pos, d_pos3, d_pos_ptr,
                           cache.is_ring, cache.capacity, cache.kv_lora_rank, cache.rope_dim,
                           rope_theta, rms_eps, rope_delta);
    }
}

void launch_hy4_indexer_pool_and_store(const float* d_tok_keys,
                                       const float* d_w_val,
                                       const float* d_w_gate,
                                       const float* d_pos_bias,
                                       const float* d_key_norm,
                                       Hy4IndexerKCache& cache,
                                       int T, int start_pos,
                                       const int32_t* d_pos3, const int32_t* d_pos_ptr,
                                       float rope_theta, float rms_eps,
                                       hipStream_t stream,
                                       int rope_delta) {
    if (T <= 0) return;
    if (T >= 8 && d_pos_ptr == nullptr) {
        int first_g = start_pos >> 2;
        int end_pos = start_pos + T;
        int last_complete_g = (end_pos >> 2) - 1;
        int num_complete = std::max(0, last_complete_g - first_g + 1);
        if (num_complete > 0) {
            hipLaunchKernelGGL(hy4_indexer_pool_groups_parallel_kernel,
                               dim3(num_complete), dim3(128), 0, stream,
                               d_tok_keys, d_w_val, d_w_gate, d_pos_bias, d_key_norm,
                               cache.d_k_groups, cache.d_tail_keys, cache.d_tail_pos3,
                               T, start_pos, first_g, num_complete, d_pos3,
                               cache.capacity_groups, rope_theta, rms_eps, rope_delta);
        }
        hipLaunchKernelGGL(hy4_indexer_update_tail_kernel, dim3(1), dim3(128), 0, stream,
                           d_tok_keys, cache.d_tail_keys, cache.d_tail_pos3,
                           cache.d_recent_keys, cache.d_recent_pos3,
                           T, start_pos, d_pos3, rope_delta);
        return;
    }
    hipLaunchKernelGGL(hy4_indexer_pool_and_store_kernel, dim3(1), dim3(128), 0, stream,
                       d_tok_keys, d_w_val, d_w_gate, d_pos_bias, d_key_norm,
                       cache.d_k_groups, cache.d_tail_keys, cache.d_tail_pos3,
                       cache.d_recent_keys, cache.d_recent_pos3,
                       T, start_pos, d_pos3, d_pos_ptr, cache.capacity_groups, rope_theta, rms_eps,
                       rope_delta);
}

void launch_hy4_indexer_restore_tail(Hy4IndexerKCache& cache, int new_pos, hipStream_t stream) {
    if (!cache.d_recent_keys) return;
    hipLaunchKernelGGL(hy4_indexer_restore_tail_kernel, dim3(1), dim3(128), 0, stream,
                       cache.d_recent_keys, cache.d_recent_pos3,
                       cache.d_tail_keys, cache.d_tail_pos3, new_pos);
}

void launch_hy4_indexer_score_and_select(const float* d_q_ix,
                                         const float* d_head_w,
                                         const Hy4IndexerKCache& cache,
                                         float* d_scores_scratch,
                                         int32_t* d_topk_tokens,
                                         int T, int start_pos, const int32_t* d_pos_ptr,
                                         int n_heads, int head_dim, int index_topk,
                                         int max_groups_stride,
                                         hipStream_t stream) {
    if (T <= 0) return;
    // Scale = (n_heads^-0.5) * (head_dim^-0.5)
    float w_scale = 1.0f / sqrtf(static_cast<float>(n_heads) * static_cast<float>(head_dim));
    // Launch enough group blocks to cover max_groups_stride when graphed (d_pos_ptr != nullptr) or exact own_group
    int max_g = (d_pos_ptr != nullptr) ? max_groups_stride : ((start_pos + T - 1) >> 2);
    if (max_g > 0) {
        if (T >= 4 && d_pos_ptr == nullptr && head_dim == 128 && (n_heads & 15) == 0 && n_heads > 0) {
            constexpr int BT = 16;
            dim3 grid((max_g + 63) / 64, (T + BT - 1) / BT);
            hipLaunchKernelGGL((hy4_indexer_scores_wmma_kernel<BT>), grid, dim3(128), 0, stream,
                               d_q_ix, d_head_w, cache.d_k_groups, d_scores_scratch,
                               T, start_pos, n_heads, max_groups_stride, w_scale);
        } else {
            dim3 grid((max_g + 7) / 8, T);
            hipLaunchKernelGGL(hy4_indexer_scores_kernel, grid, dim3(256), 0, stream,
                               d_q_ix, d_head_w, cache.d_k_groups, d_scores_scratch,
                               T, start_pos, d_pos_ptr, n_heads, head_dim, max_groups_stride, w_scale);
        }
    }
    hipLaunchKernelGGL(hy4_indexer_select_kernel, dim3(T), dim3(256), 0, stream,
                       d_scores_scratch, d_topk_tokens, T, start_pos, d_pos_ptr,
                       max_groups_stride, index_topk);
}

void launch_hy4_mla_absorb_q(const float* d_q_nope,
                             const void* d_w_uk, Codec w_codec,
                             float* d_q_abs,
                             int T, int local_heads, int nope_dim, int kv_lora_rank,
                             hipStream_t stream) {
    if (T <= 0 || local_heads <= 0) return;
    if (T >= 5 && (nope_dim & 31) == 0 && (kv_lora_rank & 15) == 0) {
        if (w_codec == Codec::ROQ_FP8M) {
            const uint8_t* base = static_cast<const uint8_t*>(d_w_uk);
            const uint8_t* sc   = base + static_cast<size_t>(local_heads) * kv_lora_rank * nope_dim;
            if (T <= 16) {
                dim3 grid((kv_lora_rank + 63) / 64, local_heads, (T + 15) / 16);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<true, 16>), grid, dim3(128), 0, stream,
                                   d_q_nope, base, sc, nullptr, nullptr, d_q_abs,
                                   T, local_heads, kv_lora_rank, nope_dim);
            } else {
                dim3 grid((kv_lora_rank + 63) / 64, local_heads, (T + 31) / 32);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<true, 32>), grid, dim3(256), 0, stream,
                                   d_q_nope, base, sc, nullptr, nullptr, d_q_abs,
                                   T, local_heads, kv_lora_rank, nope_dim);
            }
            return;
        } else if (w_codec == Codec::BF16) {
            if (T <= 16) {
                dim3 grid((kv_lora_rank + 63) / 64, local_heads, (T + 15) / 16);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<false, 16>), grid, dim3(128), 0, stream,
                                   d_q_nope, nullptr, nullptr, static_cast<const uint16_t*>(d_w_uk), nullptr, d_q_abs,
                                   T, local_heads, kv_lora_rank, nope_dim);
            } else {
                dim3 grid((kv_lora_rank + 63) / 64, local_heads, (T + 31) / 32);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<false, 32>), grid, dim3(256), 0, stream,
                                   d_q_nope, nullptr, nullptr, static_cast<const uint16_t*>(d_w_uk), nullptr, d_q_abs,
                                   T, local_heads, kv_lora_rank, nope_dim);
            }
            return;
        }
    }
    if (w_codec == Codec::BF16) {
        dim3 grid((kv_lora_rank + 15) / 16, local_heads, T);
        hipLaunchKernelGGL(hy4_batched_head_proj_bf16_kernel, grid, dim3(256), 0, stream,
                           d_q_nope, static_cast<const uint16_t*>(d_w_uk), nullptr,
                           d_q_abs, T, local_heads, kv_lora_rank, nope_dim);
    } else if (w_codec == Codec::ROQ_FP8M) {
        const uint8_t* base = static_cast<const uint8_t*>(d_w_uk);
        const uint8_t* sc   = base + static_cast<size_t>(local_heads) * kv_lora_rank * nope_dim;
        dim3 grid((kv_lora_rank + 31) / 32, local_heads, T);
        if (nope_dim == 512) {
            hipLaunchKernelGGL(hy4_batched_head_proj_fp8_k512_kernel, grid, dim3(256), 0, stream,
                               d_q_nope, base, sc, nullptr,
                               d_q_abs, T, local_heads, kv_lora_rank);
        } else {
            hipLaunchKernelGGL(hy4_batched_head_proj_fp8_kernel, grid, dim3(256), 0, stream,
                               d_q_nope, base, sc, nullptr,
                               d_q_abs, T, local_heads, kv_lora_rank, nope_dim);
        }
    } else {
        throw std::runtime_error(std::string("Unsupported Hy4.1 W_UK codec: ") + codec_name(w_codec));
    }
}

void launch_hy4_mla_expand_o_gated(const float* d_o_lat,
                                   const void* d_w_uv, Codec w_codec,
                                   const float* d_gate,
                                   float* d_o_out,
                                   int T, int local_heads, int v_dim, int kv_lora_rank,
                                   hipStream_t stream) {
    if (T <= 0 || local_heads <= 0) return;
    if (T >= 5 && (kv_lora_rank & 31) == 0 && (v_dim & 15) == 0) {
        if (w_codec == Codec::ROQ_FP8M) {
            const uint8_t* base = static_cast<const uint8_t*>(d_w_uv);
            const uint8_t* sc   = base + static_cast<size_t>(local_heads) * v_dim * kv_lora_rank;
            if (T <= 16) {
                dim3 grid((v_dim + 63) / 64, local_heads, (T + 15) / 16);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<true, 16>), grid, dim3(128), 0, stream,
                                   d_o_lat, base, sc, nullptr, d_gate, d_o_out,
                                   T, local_heads, v_dim, kv_lora_rank);
            } else {
                dim3 grid((v_dim + 63) / 64, local_heads, (T + 31) / 32);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<true, 32>), grid, dim3(256), 0, stream,
                                   d_o_lat, base, sc, nullptr, d_gate, d_o_out,
                                   T, local_heads, v_dim, kv_lora_rank);
            }
            return;
        } else if (w_codec == Codec::BF16) {
            if (T <= 16) {
                dim3 grid((v_dim + 63) / 64, local_heads, (T + 15) / 16);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<false, 16>), grid, dim3(128), 0, stream,
                                   d_o_lat, nullptr, nullptr, static_cast<const uint16_t*>(d_w_uv), d_gate, d_o_out,
                                   T, local_heads, v_dim, kv_lora_rank);
            } else {
                dim3 grid((v_dim + 63) / 64, local_heads, (T + 31) / 32);
                hipLaunchKernelGGL((hy4_batched_head_proj_wmma_kernel<false, 32>), grid, dim3(256), 0, stream,
                                   d_o_lat, nullptr, nullptr, static_cast<const uint16_t*>(d_w_uv), d_gate, d_o_out,
                                   T, local_heads, v_dim, kv_lora_rank);
            }
            return;
        }
    }
    if (w_codec == Codec::BF16) {
        dim3 grid((v_dim + 15) / 16, local_heads, T);
        hipLaunchKernelGGL(hy4_batched_head_proj_bf16_kernel, grid, dim3(256), 0, stream,
                           d_o_lat, static_cast<const uint16_t*>(d_w_uv), d_gate,
                           d_o_out, T, local_heads, v_dim, kv_lora_rank);
    } else if (w_codec == Codec::ROQ_FP8M) {
        const uint8_t* base = static_cast<const uint8_t*>(d_w_uv);
        const uint8_t* sc   = base + static_cast<size_t>(local_heads) * v_dim * kv_lora_rank;
        dim3 grid((v_dim + 31) / 32, local_heads, T);
        if (kv_lora_rank == 512) {
            hipLaunchKernelGGL(hy4_batched_head_proj_fp8_k512_kernel, grid, dim3(256), 0, stream,
                               d_o_lat, base, sc, d_gate,
                               d_o_out, T, local_heads, v_dim);
        } else {
            hipLaunchKernelGGL(hy4_batched_head_proj_fp8_kernel, grid, dim3(256), 0, stream,
                               d_o_lat, base, sc, d_gate,
                               d_o_out, T, local_heads, v_dim, kv_lora_rank);
        }
    } else {
        throw std::runtime_error(std::string("Unsupported Hy4.1 W_UV codec: ") + codec_name(w_codec));
    }
}

void launch_hy4_mla_absorbed_attn(const float* d_q_abs,
                                  const float* d_q_rot,
                                  const float* d_sinks,
                                  const Hy4LatentKVCache& cache,
                                  const int32_t* d_topk_tokens,
                                  int index_topk,
                                  float* d_o_lat,
                                  float* d_split_scratch,
                                  int T, int start_pos, const int32_t* d_pos_ptr,
                                  int local_h, int kv_lora_rank, int rope_dim,
                                  int sliding_window, float softmax_scale,
                                  hipStream_t stream,
                                  bool explicit_topk) {
    if (T <= 0 || local_h <= 0) return;
    const bool is_dsa = (d_topk_tokens != nullptr);

    // 1. T == 1 Ultra-Fast Vectorized 4-Wave Decode Kernel (128B FP8 bursts, ZERO 64-key padding!)
    if (T == 1 && !explicit_topk && kv_lora_rank == 512 && rope_dim == 64) {
        int split_k = 1;
        if (d_split_scratch != nullptr && (d_pos_ptr != nullptr || start_pos >= 128)) split_k = 8;
        dim3 grid(local_h, split_k);
        if (cache.use_fp8) {
            if (is_dsa) {
                hipLaunchKernelGGL((hy4_mla_absorbed_decode_vec_kernel<true, true>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                                   cache.d_krot_bf16, d_topk_tokens, d_o_lat, d_split_scratch,
                                   start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k);
            } else {
                hipLaunchKernelGGL((hy4_mla_absorbed_decode_vec_kernel<true, false>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                                   cache.d_krot_bf16, nullptr, d_o_lat, d_split_scratch,
                                   start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k);
            }
        } else {
            if (is_dsa) {
                hipLaunchKernelGGL((hy4_mla_absorbed_decode_vec_kernel<false, true>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, cache.d_ckv_bf16,
                                   cache.d_krot_bf16, d_topk_tokens, d_o_lat, d_split_scratch,
                                   start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k);
            } else {
                hipLaunchKernelGGL((hy4_mla_absorbed_decode_vec_kernel<false, false>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, cache.d_ckv_bf16,
                                   cache.d_krot_bf16, nullptr, d_o_lat, d_split_scratch,
                                   start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k);
            }
        }
        if (split_k > 1) {
            hipLaunchKernelGGL(hy4_mla_split_reduce_kernel, dim3(local_h, 1), dim3(128), 0, stream,
                               d_split_scratch, d_sinks, d_o_lat, 1, local_h, split_k, kv_lora_rank);
        }
        return;
    }

    // 2. T >= 2 (Prefill & DFly Block) Native gfx1201 BF16 WMMA path: 16 Q heads/block!
    if ((local_h & 15) == 0 && kv_lora_rank == 512 && rope_dim == 64) {
        int split_k = 1;
        if (d_split_scratch != nullptr && T <= 8 && (d_pos_ptr != nullptr || start_pos >= 256)) split_k = 4;
        dim3 grid(local_h / 16, T * split_k);
        if (cache.use_fp8) {
            if (is_dsa) {
                hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_kernel<true, true>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                                   cache.d_krot_bf16, d_topk_tokens, d_o_lat, d_split_scratch,
                                   T, start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k, explicit_topk);
            } else {
                hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_kernel<true, false>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                                   cache.d_krot_bf16, nullptr, d_o_lat, d_split_scratch,
                                   T, start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k, false);
            }
        } else {
            if (is_dsa) {
                hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_kernel<false, true>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, cache.d_ckv_bf16,
                                   cache.d_krot_bf16, d_topk_tokens, d_o_lat, d_split_scratch,
                                   T, start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k, explicit_topk);
            } else {
                hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_kernel<false, false>), grid, dim3(128), 0, stream,
                                   d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, cache.d_ckv_bf16,
                                   cache.d_krot_bf16, nullptr, d_o_lat, d_split_scratch,
                                   T, start_pos, d_pos_ptr, local_h, cache.is_ring, cache.capacity,
                                   sliding_window, index_topk, softmax_scale, split_k, false);
            }
        }
        if (split_k > 1) {
            hipLaunchKernelGGL(hy4_mla_split_reduce_kernel, dim3(local_h, T), dim3(128), 0, stream,
                               d_split_scratch, d_sinks, d_o_lat, T, local_h, split_k, kv_lora_rank);
        }
        return;
    }

    // Scalar fallback for tiny unit-test head counts (local_h not a multiple of 16)
    int split_k = 1;
    if (T == 1 && d_split_scratch != nullptr) {
        if (d_pos_ptr != nullptr || start_pos >= 128) split_k = 8;
    }
    dim3 grid(local_h, (split_k > 1) ? split_k : T);

    if (cache.use_fp8) {
        if (is_dsa) {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_kernel<true, true>), grid, dim3(256), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                               cache.d_krot_bf16, d_topk_tokens, d_o_lat, d_split_scratch,
                               T, start_pos, d_pos_ptr, local_h, kv_lora_rank, rope_dim,
                               cache.is_ring, cache.capacity, sliding_window, index_topk, softmax_scale, split_k);
        } else {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_kernel<true, false>), grid, dim3(256), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, cache.d_ckv_fp8, cache.d_ckv_scale, nullptr,
                               cache.d_krot_bf16, nullptr, d_o_lat, d_split_scratch,
                               T, start_pos, d_pos_ptr, local_h, kv_lora_rank, rope_dim,
                               cache.is_ring, cache.capacity, sliding_window, index_topk, softmax_scale, split_k);
        }
    } else {
        if (is_dsa) {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_kernel<false, true>), grid, dim3(256), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, cache.d_ckv_bf16,
                               cache.d_krot_bf16, d_topk_tokens, d_o_lat, d_split_scratch,
                               T, start_pos, d_pos_ptr, local_h, kv_lora_rank, rope_dim,
                               cache.is_ring, cache.capacity, sliding_window, index_topk, softmax_scale, split_k);
        } else {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_kernel<false, false>), grid, dim3(256), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, cache.d_ckv_bf16,
                               cache.d_krot_bf16, nullptr, d_o_lat, d_split_scratch,
                               T, start_pos, d_pos_ptr, local_h, kv_lora_rank, rope_dim,
                               cache.is_ring, cache.capacity, sliding_window, index_topk, softmax_scale, split_k);
        }
    }

    if (split_k > 1) {
        hipLaunchKernelGGL(hy4_mla_split_reduce_kernel, dim3(local_h, T), dim3(128), 0, stream,
                           d_split_scratch, d_sinks, d_o_lat, T, local_h, split_k, kv_lora_rank);
    }
}

void launch_hy4_router_topk16(const float* d_x, const void* d_w_gate, Codec w_codec,
                              const float* d_bias, float* d_scores_scratch,
                              int32_t* d_topk_ids, float* d_topk_weights,
                              int T, int H, int n_experts, int topk,
                              float route_scale, hipStream_t stream) {
    if (T <= 0) return;
    bool is_fp32 = (w_codec == Codec::FP32);
    bool apply_sig = false;
    if (!is_fp32 && T >= 8) {
        // Native gfx1201 BF16 WMMA router GEMM (~50x faster prefill & verify!)
        launch_bf16_linear(d_x, static_cast<const uint16_t*>(d_w_gate), d_scores_scratch,
                           T, n_experts, H, stream, false);
        apply_sig = true;
    } else {
        dim3 grid((n_experts + 15) / 16, T);
        hipLaunchKernelGGL(hy4_router_scores_kernel, grid, dim3(256), 0, stream,
                           d_x, d_w_gate, is_fp32, d_scores_scratch, T, H, n_experts);
    }
    hipLaunchKernelGGL(hy4_router_topk16_kernel, dim3(T), dim3(512), 0, stream,
                       d_scores_scratch, d_bias, d_topk_ids, d_topk_weights,
                       T, n_experts, topk, route_scale, apply_sig);
}

void launch_hy4_swiglu(const float* d_gate, const float* d_up, float* d_out,
                       int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(hy4_swiglu_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)),
                       dim3(256), 0, stream, d_gate, d_up, d_out, n);
}

void launch_hy4_swiglu_clamp_upper(const float* d_gate_up, float* d_out,
                                   int rows, int inter_size, float limit, hipStream_t stream) {
    int64_t n = static_cast<int64_t>(rows) * inter_size;
    if (n <= 0) return;
    hipLaunchKernelGGL(hy4_swiglu_clamp_upper_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)),
                       dim3(256), 0, stream, d_gate_up, d_out, rows, inter_size, limit);
}

void launch_hy4_bf16_moe_forward(const float* d_x_lat,
                                 const int32_t* d_topk_ids,
                                 const float* d_topk_weights,
                                 const uint16_t* d_w_gate_up,
                                 const uint16_t* d_w_down,
                                 float* d_out_lat,
                                 float* d_mid_scratch,
                                 int T, int topk, int H_lat, int I,
                                 float swiglu_limit, hipStream_t stream) {
    if (T <= 0) return;
    dim3 g1((I + 7) / 8, T * topk);
    hipLaunchKernelGGL(hy4_bf16_moe_gate_up_kernel, g1, dim3(256), 0, stream,
                       d_x_lat, d_topk_ids, d_w_gate_up, d_mid_scratch,
                       T, topk, H_lat, I, swiglu_limit);
    dim3 g2((H_lat + 7) / 8, T);
    hipLaunchKernelGGL(hy4_bf16_moe_down_accum_kernel, g2, dim3(256), 0, stream,
                       d_mid_scratch, d_topk_ids, d_topk_weights, d_w_down, d_out_lat,
                       T, topk, H_lat, I);
}

void launch_hy4_vec_add_inplace(float* d_dst, const float* d_src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(hy4_vec_add_inplace_kernel, dim3(static_cast<uint32_t>((n + 255) / 256)),
                       dim3(256), 0, stream, d_dst, d_src, n);
}

void launch_hy4_split_q_nope_rot(const float* d_q_full, float* d_q_nope, float* d_q_rot,
                                 int T, int local_h, int nope_dim, int rope_dim, hipStream_t stream) {
    if (T <= 0 || local_h <= 0) return;
    hipLaunchKernelGGL(hy4_split_q_nope_rot_kernel, dim3(T * local_h), dim3(256), 0, stream,
                       d_q_full, d_q_nope, d_q_rot, T, local_h, nope_dim, rope_dim);
}

void launch_hy4_split_kv_pass_rot(const float* d_kv_raw, float* d_kv_pass, float* d_k_rot,
                                  int T, int kv_lora_rank, int rope_dim, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_split_kv_pass_rot_kernel, dim3(T), dim3(256), 0, stream,
                       d_kv_raw, d_kv_pass, d_k_rot, T, kv_lora_rank, rope_dim);
}

void launch_hy4_vit_pos_embed_add(float* d_hidden, const float* d_pos_table,
                                  int T_grid, int grid_h, int grid_w,
                                  int pos_edge, int hidden_size, hipStream_t stream) {
    int total = T_grid * grid_h * grid_w;
    if (total <= 0) return;
    hipLaunchKernelGGL(hy4_vit_pos_embed_add_kernel, dim3(total), dim3(256), 0, stream,
                       d_hidden, d_pos_table, T_grid, grid_h, grid_w, pos_edge, hidden_size);
}

void launch_hy4_vit_append_newline(const float* d_merged, const float* d_newline,
                                   float* d_out, int T_grid, int mh, int mw,
                                   int out_hidden_size, hipStream_t stream) {
    int total = T_grid * mh * (mw + 1);
    if (total <= 0) return;
    hipLaunchKernelGGL(hy4_vit_append_newline_kernel, dim3(total), dim3(256), 0, stream,
                       d_merged, d_newline, d_out, T_grid, mh, mw, out_hidden_size);
}

void launch_hy4_dfly_fuse012_cat(const float* d_anchor_emb, const float* d_target_h,
                                 const float* d_enorm_w, const float* d_hnorm_w,
                                 float* d_cat6144, int H, float rms_eps, hipStream_t stream) {
    hipLaunchKernelGGL(hy4_dfly_norm_cat_kernel, dim3(1), dim3(512), 0, stream,
                       d_anchor_emb, d_target_h, d_enorm_w, d_hnorm_w, d_cat6144, H, rms_eps);
}

void launch_hy4_dfly_fuse012_add(float* d_blocks, const float* d_fused,
                                 const float* d_gate, const float* d_gate1, const float* d_gate2,
                                 int query_width, int H, hipStream_t stream) {
    int n_slots = std::min(query_width, 3);
    if (n_slots <= 0) return;
    hipLaunchKernelGGL(hy4_dfly_fuse012_add_kernel, dim3(n_slots), dim3(512), 0, stream,
                       d_blocks, d_fused, d_gate, d_gate1, d_gate2, query_width, H);
}

void launch_hy4_dfly_build_topk(const int32_t* const* d_state_topk_arr,
                                int32_t* const* d_out_topk_arr,
                                int num_layers, int query_width,
                                int target_topk, int draft_topk_stride,
                                int anchor_pos, const int32_t* d_pos_ptr,
                                hipStream_t stream) {
    for (int l = 0; l < num_layers; ++l) {
        hipLaunchKernelGGL(hy4_dfly_build_topk_one_kernel, dim3(query_width), dim3(256), 0, stream,
                           d_state_topk_arr[l], d_out_topk_arr[l],
                           query_width, target_topk, draft_topk_stride, anchor_pos, d_pos_ptr);
    }
}

void launch_hy4_dfly_res_add_norm(float* d_hidden, const float* d_sub_out,
                                  const float* d_post_norm_w, int T, int H,
                                  float rms_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_dfly_res_add_norm_kernel, dim3(T), dim3(512), 0, stream,
                       d_hidden, d_sub_out, d_post_norm_w, T, H, rms_eps);
}

void launch_hy4_dfly_lc_cat(const float* d_h_slot, const float* d_prev_emb,
                            const float* d_hidden_norm_w, const float* d_embed_norm_w,
                            float* d_cat6144, int H, float rms_eps, hipStream_t stream) {
    hipLaunchKernelGGL(hy4_dfly_norm_cat_kernel, dim3(1), dim3(512), 0, stream,
                       d_h_slot, d_prev_emb, d_hidden_norm_w, d_embed_norm_w, d_cat6144, H, rms_eps);
}

void launch_hy4_dfly_lc_add_argmax(const float* d_base_logits,
                                   const void* d_out_proj, Codec out_codec,
                                   const float* d_low, float slot_scale,
                                   int V_local, int rank,
                                   float* d_blk_vals, int32_t* d_blk_idx,
                                   float* d_out_val, int32_t* d_out_idx,
                                   hipStream_t stream) {
    if (V_local <= 0) return;
    int num_blks = (V_local + 127) / 128;
    if (out_codec == Codec::BF16) {
        hipLaunchKernelGGL((hy4_dfly_lc_add_argmax_s1_kernel<true>), dim3(num_blks), dim3(256), 0, stream,
                           d_base_logits, d_out_proj, d_low, slot_scale,
                           V_local, rank, d_blk_vals, d_blk_idx);
    } else if (out_codec == Codec::FP32) {
        hipLaunchKernelGGL((hy4_dfly_lc_add_argmax_s1_kernel<false>), dim3(num_blks), dim3(256), 0, stream,
                           d_base_logits, d_out_proj, d_low, slot_scale,
                           V_local, rank, d_blk_vals, d_blk_idx);
    } else {
        throw std::runtime_error(std::string("Unsupported DFly logit_correction out_proj codec: ") + codec_name(out_codec));
    }
    hipLaunchKernelGGL(hy4_dfly_argmax_s2_kernel, dim3(1), dim3(256), 0, stream,
                       d_blk_vals, d_blk_idx, d_out_val, d_out_idx, num_blks);
}

void launch_hy4_dfly_conf_score(const float* d_h_slot, const float* d_low, float slot_scale,
                                const float* d_conf_w, const float* d_conf_b,
                                float* d_out_prob, int H, int rank, hipStream_t stream) {
    hipLaunchKernelGGL(hy4_dfly_conf_score_kernel, dim3(1), dim3(256), 0, stream,
                       d_h_slot, d_low, slot_scale, d_conf_w, d_conf_b, d_out_prob, H, rank);
}

void launch_hy4_split_q_mrope_batch(const float* d_q_full, float* d_q_nope, float* d_q_rot,
                                    int B, int V, int local_h, int nope_dim, int rope_dim,
                                    float rope_theta, const int32_t* d_seq_rope_pos,
                                    hipStream_t stream) {
    const int T = B * V;
    if (T <= 0 || local_h <= 0) return;
    hipLaunchKernelGGL(hy4_split_q_mrope_batch_kernel, dim3(T * local_h), dim3(256), 0, stream,
                       d_q_full, d_q_nope, d_q_rot, B, V, local_h, nope_dim, rope_dim,
                       rope_theta, d_seq_rope_pos);
}

void launch_hy4_mrope_interleaved_batch(float* d_x, int B, int V, int n_heads,
                                        int head_dim, int rope_dim, float rope_theta,
                                        const int32_t* d_seq_rope_pos, hipStream_t stream) {
    const int T = B * V;
    if (T <= 0 || n_heads <= 0) return;
    hipLaunchKernelGGL(hy4_mrope_interleaved_batch_kernel, dim3(T * n_heads), dim3(32), 0, stream,
                       d_x, B, V, n_heads, head_dim, rope_dim, rope_theta, d_seq_rope_pos);
}

void launch_hy4_kv_norm_mrope_write_batch(const float* d_kv_raw, const float* d_kv_a_norm,
                                          uint8_t* const* d_ckv_fp8_ptrs,
                                          uint8_t* const* d_ckv_sc_ptrs,
                                          uint16_t* const* d_ckv_bf16_ptrs,
                                          uint16_t* const* d_krot_ptrs,
                                          const int32_t* d_seq_kv_cap,
                                          const int32_t* d_seq_kv_pos,
                                          const int32_t* d_seq_rope_pos,
                                          int B, int V, bool is_ring, bool use_fp8,
                                          int kv_lora_rank, int rope_dim,
                                          float rope_theta, float rms_eps,
                                          hipStream_t stream) {
    const int T = B * V;
    if (T <= 0) return;
    if (use_fp8) {
        hipLaunchKernelGGL((hy4_kv_norm_mrope_write_batch_kernel<true>), dim3(T), dim3(256), 0, stream,
                           d_kv_raw, d_kv_a_norm, d_ckv_fp8_ptrs, d_ckv_sc_ptrs, nullptr, d_krot_ptrs,
                           d_seq_kv_cap, d_seq_kv_pos, d_seq_rope_pos, B, V, is_ring,
                           kv_lora_rank, rope_dim, rope_theta, rms_eps);
    } else {
        hipLaunchKernelGGL((hy4_kv_norm_mrope_write_batch_kernel<false>), dim3(T), dim3(256), 0, stream,
                           d_kv_raw, d_kv_a_norm, nullptr, nullptr, d_ckv_bf16_ptrs, d_krot_ptrs,
                           d_seq_kv_cap, d_seq_kv_pos, d_seq_rope_pos, B, V, is_ring,
                           kv_lora_rank, rope_dim, rope_theta, rms_eps);
    }
}

void launch_hy4_indexer_pool_and_store_batch(const float* d_tok_keys,
                                             const float* d_w_val,
                                             const float* d_w_gate,
                                             const float* d_pos_bias,
                                             const float* d_key_norm,
                                             uint16_t* const* d_k_groups_ptrs,
                                             float* const* d_tail_keys_ptrs,
                                             int32_t* const* d_tail_pos3_ptrs,
                                             float* const* d_recent_keys_ptrs,
                                             int32_t* const* d_recent_pos3_ptrs,
                                             const int32_t* d_cap_groups,
                                             const int32_t* d_seq_kv_pos,
                                             const int32_t* d_seq_rope_pos,
                                             int B, int V,
                                             float rope_theta, float rms_eps,
                                             hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(hy4_indexer_pool_and_store_batch_kernel, dim3(B), dim3(128), 0, stream,
                       d_tok_keys, d_w_val, d_w_gate, d_pos_bias, d_key_norm,
                       d_k_groups_ptrs, d_tail_keys_ptrs, d_tail_pos3_ptrs,
                       d_recent_keys_ptrs, d_recent_pos3_ptrs, d_cap_groups,
                       d_seq_kv_pos, d_seq_rope_pos, B, V, rope_theta, rms_eps);
}

void launch_hy4_indexer_restore_tail_batch(float* const* d_recent_keys_ptrs,
                                           int32_t* const* d_recent_pos3_ptrs,
                                           float* const* d_tail_keys_ptrs,
                                           int32_t* const* d_tail_pos3_ptrs,
                                           const int32_t* d_new_pos,
                                           int B, int num_dsa, hipStream_t stream) {
    if (B <= 0 || num_dsa <= 0) return;
    hipLaunchKernelGGL(hy4_indexer_restore_tail_batch_kernel, dim3(B, num_dsa), dim3(128), 0, stream,
                       d_recent_keys_ptrs, d_recent_pos3_ptrs, d_tail_keys_ptrs, d_tail_pos3_ptrs,
                       d_new_pos, B, num_dsa);
}

void launch_hy4_indexer_score_and_select_batch(const float* d_q_ix,
                                               const float* d_head_w,
                                               const uint16_t* const* d_k_groups_ptrs,
                                               float* d_scores_scratch,
                                               int32_t* d_topk_tokens,
                                               const int32_t* d_seq_kv_pos,
                                               int B, int V, int max_groups_to_score,
                                               int n_heads, int head_dim, int index_topk,
                                               int max_groups_stride, hipStream_t stream) {
    const int T = B * V;
    if (T <= 0) return;
    const float w_scale = 1.0f / sqrtf(static_cast<float>(n_heads) * static_cast<float>(head_dim));
    if (max_groups_to_score > 0) {
        dim3 grid((max_groups_to_score + 7) / 8, T);
        hipLaunchKernelGGL(hy4_indexer_scores_batch_kernel, grid, dim3(256), 0, stream,
                           d_q_ix, d_head_w, d_k_groups_ptrs, d_scores_scratch,
                           d_seq_kv_pos, B, V, n_heads, head_dim, max_groups_stride, w_scale);
    }
    hipLaunchKernelGGL(hy4_indexer_select_batch_kernel, dim3(T), dim3(256), 0, stream,
                       d_scores_scratch, d_topk_tokens, d_seq_kv_pos, B, V,
                       max_groups_stride, index_topk);
}

void launch_hy4_mla_absorbed_attn_batch(const float* d_q_abs,
                                        const float* d_q_rot,
                                        const float* d_sinks,
                                        const uint8_t* const* d_ckv_fp8_ptrs,
                                        const uint8_t* const* d_ckv_sc_ptrs,
                                        const uint16_t* const* d_ckv_bf16_ptrs,
                                        const uint16_t* const* d_krot_ptrs,
                                        const int32_t* d_seq_kv_cap,
                                        const int32_t* d_seq_kv_pos,
                                        const int32_t* d_topk_tokens,
                                        int index_topk,
                                        float* d_o_lat,
                                        float* d_split_scratch,
                                        int B, int V, bool is_ring, bool use_fp8,
                                        int local_h, int kv_lora_rank, int rope_dim,
                                        int sliding_window, float softmax_scale,
                                        int max_q_pos, hipStream_t stream,
                                        bool explicit_topk) {
    const int T = B * V;
    if (T <= 0 || local_h <= 0) return;
    if ((local_h & 15) != 0 || kv_lora_rank != 512 || rope_dim != 64) {
        throw std::runtime_error("launch_hy4_mla_absorbed_attn_batch requires local_h%16==0, kv_lora_rank==512, rope_dim==64");
    }
    const bool is_dsa = (d_topk_tokens != nullptr);
    int split_k = 1;
    if (d_split_scratch != nullptr && T <= 8 && max_q_pos >= 256) split_k = 4;
    dim3 grid(local_h / 16, T * split_k);

    if (use_fp8) {
        if (is_dsa) {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_batch_kernel<true, true>), grid, dim3(128), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, d_ckv_fp8_ptrs, d_ckv_sc_ptrs, nullptr, d_krot_ptrs,
                               d_seq_kv_cap, d_seq_kv_pos, d_topk_tokens, d_o_lat, d_split_scratch,
                               B, V, local_h, is_ring, sliding_window, index_topk, softmax_scale, split_k, explicit_topk);
        } else {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_batch_kernel<true, false>), grid, dim3(128), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, d_ckv_fp8_ptrs, d_ckv_sc_ptrs, nullptr, d_krot_ptrs,
                               d_seq_kv_cap, d_seq_kv_pos, nullptr, d_o_lat, d_split_scratch,
                               B, V, local_h, is_ring, sliding_window, index_topk, softmax_scale, split_k, false);
        }
    } else {
        if (is_dsa) {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_batch_kernel<false, true>), grid, dim3(128), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, d_ckv_bf16_ptrs, d_krot_ptrs,
                               d_seq_kv_cap, d_seq_kv_pos, d_topk_tokens, d_o_lat, d_split_scratch,
                               B, V, local_h, is_ring, sliding_window, index_topk, softmax_scale, split_k, explicit_topk);
        } else {
            hipLaunchKernelGGL((hy4_mla_absorbed_attn_wmma_batch_kernel<false, false>), grid, dim3(128), 0, stream,
                               d_q_abs, d_q_rot, d_sinks, nullptr, nullptr, d_ckv_bf16_ptrs, d_krot_ptrs,
                               d_seq_kv_cap, d_seq_kv_pos, nullptr, d_o_lat, d_split_scratch,
                               B, V, local_h, is_ring, sliding_window, index_topk, softmax_scale, split_k, false);
        }
    }
    if (split_k > 1) {
        hipLaunchKernelGGL(hy4_mla_split_reduce_kernel, dim3(local_h, T), dim3(128), 0, stream,
                           d_split_scratch, d_sinks, d_o_lat, T, local_h, split_k, kv_lora_rank);
    }
}

void launch_hy4_dfly_fuse012_cat_batch(const float* d_dfly_hidden,
                                       const float* const* d_target_h_ptrs,
                                       const float* d_enorm_w, const float* d_hnorm_w,
                                       float* d_cat6144, int B, int query_width,
                                       int H, float rms_eps, hipStream_t stream) {
    if (B <= 0) return;
    hipLaunchKernelGGL(hy4_dfly_fuse012_cat_batch_kernel, dim3(B), dim3(512), 0, stream,
                       d_dfly_hidden, d_target_h_ptrs, d_enorm_w, d_hnorm_w, d_cat6144,
                       B, query_width, H, rms_eps);
}

void launch_hy4_dfly_fuse012_add_batch(float* d_dfly_hidden, const float* d_fused,
                                       const float* d_gate, const float* d_gate1, const float* d_gate2,
                                       int B, int query_width, int H, hipStream_t stream) {
    const int n_slots = std::min(query_width, 3);
    if (B <= 0 || n_slots <= 0) return;
    hipLaunchKernelGGL(hy4_dfly_fuse012_add_batch_kernel, dim3(n_slots, B), dim3(512), 0, stream,
                       d_dfly_hidden, d_fused, d_gate, d_gate1, d_gate2, B, query_width, H);
}

void launch_hy4_dfly_build_topk_batch(const int32_t* const* d_state_topk_ptrs,
                                      int32_t* d_out_topk_all,
                                      const int32_t* d_seq_kv_pos,
                                      int B, int num_layers, int query_width,
                                      int target_topk, int draft_topk_stride,
                                      hipStream_t stream) {
    if (B <= 0 || num_layers <= 0 || query_width <= 0) return;
    hipLaunchKernelGGL(hy4_dfly_build_topk_batch_kernel, dim3(query_width, B, num_layers), dim3(256), 0, stream,
                       d_state_topk_ptrs, d_out_topk_all, d_seq_kv_pos,
                       B, num_layers, query_width, target_topk, draft_topk_stride);
}

void launch_hy4_dfly_lc_cat_batch(const float* d_dfly_hidden, const float* d_prev_emb,
                                  const float* d_hidden_norm_w, const float* d_embed_norm_w,
                                  float* d_cat6144, int B, int query_width, int step,
                                  int H, float rms_eps, hipStream_t stream) {
    if (B <= 0) return;
    hipLaunchKernelGGL(hy4_dfly_lc_cat_batch_kernel, dim3(B), dim3(512), 0, stream,
                       d_dfly_hidden, d_prev_emb, d_hidden_norm_w, d_embed_norm_w, d_cat6144,
                       B, query_width, step, H, rms_eps);
}

void launch_hy4_dfly_lc_add_argmax_batch(const float* d_base_logits,
                                         const void* d_out_proj, Codec out_codec,
                                         const float* d_low, float slot_scale,
                                         int B, int query_width, int step,
                                         int V_local, int rank,
                                         float* d_blk_vals, int32_t* d_blk_idx,
                                         float* d_out_val, int32_t* d_out_idx,
                                         hipStream_t stream) {
    if (B <= 0 || V_local <= 0) return;
    const int num_blks = (V_local + 127) / 128;
    if (out_codec == Codec::BF16) {
        hipLaunchKernelGGL((hy4_dfly_lc_add_argmax_s1_batch_kernel<true>), dim3(B, num_blks), dim3(256), 0, stream,
                           d_base_logits, d_out_proj, d_low, slot_scale,
                           B, query_width, step, V_local, rank, num_blks, d_blk_vals, d_blk_idx);
    } else if (out_codec == Codec::FP32) {
        hipLaunchKernelGGL((hy4_dfly_lc_add_argmax_s1_batch_kernel<false>), dim3(B, num_blks), dim3(256), 0, stream,
                           d_base_logits, d_out_proj, d_low, slot_scale,
                           B, query_width, step, V_local, rank, num_blks, d_blk_vals, d_blk_idx);
    } else {
        throw std::runtime_error(std::string("Unsupported DFly logit_correction out_proj codec: ") + codec_name(out_codec));
    }
    hipLaunchKernelGGL(hy4_dfly_argmax_s2_batch_kernel, dim3(B), dim3(256), 0, stream,
                       d_blk_vals, d_blk_idx, d_out_val, d_out_idx, B, num_blks);
}

} // namespace roq
