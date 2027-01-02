// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/deepseek_v4_kernels.h"
#include "roq/ft_codecs.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace roq {

namespace {

using dsv4_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using dsv4_fp32x8_t = float  __attribute__((ext_vector_type(8)));

__device__ __constant__ float kDsv4FP4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// ============================================================================
// Device Numeric Helpers (100% RDNA 4 gfx1201 Wave32)
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 5.877471754111438e-39f; // 2^-127
    if (u == 255) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float amax_scaled) {
    // Matches kernel.py fast_log2_ceil + fast_pow2
    if (amax_scaled <= 5.877471754111438e-39f) return 0;
    uint32_t bits = __float_as_uint(amax_scaled);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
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
        val = static_cast<float>(mant) * 0.001953125f; // 2^-9
    } else if (exp == 15 && mant == 7) {
        val = 0.0f; // NaN guard
    } else {
        uint32_t f_bits = ((exp + 120u) << 23) | (mant << 20);
        val = __uint_as_float(f_bits);
    }
    return sign ? -val : val;
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t packed2) {
#if defined(__gfx1201__) || defined(__GFX12__)
    const uint32_t src = static_cast<uint32_t>(packed2) << 16;
    const auto r = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(src), true);
    return make_float2(r[0], r[1]);
#else
    return make_float2(fp8_e4m3fn_to_f32(packed2 & 0xFFu), fp8_e4m3fn_to_f32((packed2 >> 8) & 0xFFu));
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu; // max finite E4M3FN = 448.0
    if (ax < 0.015625f) { // < 2^-6 -> subnormal (mant * 2^-9)
        int m = __float2int_rn(ax * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return sign | 0x08u; // smallest normal 2^-6
        return sign | static_cast<uint8_t>(m);
    }
    uint32_t abits = __float_as_uint(ax);
    int exp = static_cast<int>((abits >> 23) & 0xFFu) - 120; // E4M3 bias 7 - FP32 bias 127 = -120
    uint32_t rem = abits & 0x7FFFFFu;
    // Round-to-nearest-even on top 3 mantissa bits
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

__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t nibble) {
    return kDsv4FP4Lut[nibble & 0xFu];
}

__device__ __forceinline__ uint8_t f32_to_fp4_e2m1(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t code;
    if (a <= 0.25f)      code = 0u;
    else if (a < 0.75f)  code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f)  code = 3u;
    else if (a <= 2.50f) code = 4u;
    else if (a < 3.50f)  code = 5u;
    else if (a <= 5.00f) code = 6u;
    else                 code = 7u;
    return s | code;
}

__device__ __forceinline__ float wave_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nw   = (blockDim.x + 31) >> 5;
    v = wave_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (static_cast<int>(threadIdx.x) < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = wave_reduce_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ============================================================================
// 1. Embedding Lookup + Repeat Across hc_mult + Identity pre_mix
// ============================================================================

__global__ void dsv4_embed_bf16_repeat_hc_kernel(const uint16_t* __restrict__ embed_w,
                                                 const int32_t* __restrict__ tokens,
                                                 float* __restrict__ hc_streams,
                                                 float* __restrict__ pre_mix,
                                                 int T, int H, int hc_mult) {
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    const uint16_t* row = embed_w + static_cast<int64_t>(tok) * H;
    float* out_t = hc_streams + static_cast<int64_t>(t) * hc_mult * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = bf16_to_f32(row[d]);
        for (int j = 0; j < hc_mult; ++j) {
            out_t[j * H + d] = v;
        }
    }
    if (static_cast<int>(threadIdx.x) < hc_mult) {
        pre_mix[t * hc_mult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
    }
}

__global__ void dsv4_repeat_hc_from_fp32_kernel(const float* __restrict__ emb_in,
                                                float* __restrict__ hc_streams,
                                                float* __restrict__ pre_mix,
                                                int T, int H, int hc_mult) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row = emb_in + static_cast<int64_t>(t) * H;
    float* out_t = hc_streams + static_cast<int64_t>(t) * hc_mult * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = row[d];
        for (int j = 0; j < hc_mult; ++j) {
            out_t[j * H + d] = v;
        }
    }
    if (static_cast<int>(threadIdx.x) < hc_mult) {
        pre_mix[t * hc_mult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
    }
}

// ============================================================================
// 2. Standard RMSNorm (eps = 1e-20)
// ============================================================================

__global__ void dsv4_rmsnorm_kernel(const float* __restrict__ x,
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
    float mean_sq = block_reduce_sum(sq, smem) / static_cast<float>(D);
    float rstd = rsqrtf(mean_sq + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = row[i] * rstd * w[i];
    }
}

// ============================================================================
// 3. mHC Mixes Projection + Exact 20-iter Sinkhorn
//    hc_mult = 4, mix_hc = 24, hc_dim = 4 * H (20480)
// ============================================================================

__global__ void dsv4_hc_mixes_sinkhorn_kernel(const float* __restrict__ x_streams,
                                              const float* __restrict__ hc_fn,
                                              const float* __restrict__ hc_scale,
                                              const float* __restrict__ hc_base,
                                              float* __restrict__ out_pre,
                                              float* __restrict__ out_post,
                                              float* __restrict__ out_comb,
                                              int T, int H, int hc_mult, int sinkhorn_iters,
                                              float norm_eps, float hc_eps) {
    // 1 block per token, 256 threads (8 waves). Each block computes rsqrt + all 24 mixes + Sinkhorn!
    __shared__ float smem[32];
    __shared__ float s_mixes[64]; // max hc_mult <= 6 -> mix_hc <= 48

    int t = blockIdx.x;
    if (t >= T) return;
    const int hc_dim = hc_mult * H;
    const int mix_hc = (2 + hc_mult) * hc_mult;
    const float* x_t = x_streams + static_cast<int64_t>(t) * hc_dim;

    // 1) Compute rsqrt(mean(x_flat^2) + norm_eps)
    float sq = 0.0f;
    for (int i = threadIdx.x; i < hc_dim; i += blockDim.x) {
        float v = x_t[i];
        sq += v * v;
    }
    float rstd = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(hc_dim) + norm_eps);

    // 2) Compute mixes[m] = dot(x_t, hc_fn[m]) * rstd
    // 8 waves handle 24 rows (3 rows per wave) in parallel!
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw   = blockDim.x >> 5;
    for (int m = wid; m < mix_hc; m += nw) {
        const float* fn_row = hc_fn + static_cast<int64_t>(m) * hc_dim;
        float acc = 0.0f;
        for (int k = lane; k < hc_dim; k += 32) {
            acc += x_t[k] * fn_row[k];
        }
        acc = wave_reduce_sum(acc);
        if (lane == 0) s_mixes[m] = acc * rstd;
    }
    __syncthreads();

    // 3) Exact hc_split_sinkhorn in lane 0 (hc_mult=4 -> 16 floats in registers, 20 iters takes <0.5us!)
    if (threadIdx.x == 0) {
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];

        float* pre_t  = out_pre  + static_cast<int64_t>(t) * hc_mult;
        float* post_t = out_post + static_cast<int64_t>(t) * hc_mult;
        float* comb_t = out_comb + static_cast<int64_t>(t) * hc_mult * hc_mult;

        for (int j = 0; j < hc_mult; ++j) {
            float v_pre  = s_mixes[j] * s0 + hc_base[j];
            float v_post = s_mixes[hc_mult + j] * s1 + hc_base[hc_mult + j];
            pre_t[j]  = 1.0f / (1.0f + expf(-v_pre)) + hc_eps;
            post_t[j] = 2.0f / (1.0f + expf(-v_post));
        }

        float C[16]; // hc_mult <= 4 (generalize to 36 if needed)
        for (int j = 0; j < hc_mult; ++j) {
            float rmax = -1e38f;
            for (int k = 0; k < hc_mult; ++k) {
                int idx = 2 * hc_mult + j * hc_mult + k;
                float v = s_mixes[idx] * s2 + hc_base[idx];
                C[j * hc_mult + k] = v;
                rmax = fmaxf(rmax, v);
            }
            float rsum = 0.0f;
            for (int k = 0; k < hc_mult; ++k) {
                float e = expf(C[j * hc_mult + k] - rmax);
                C[j * hc_mult + k] = e;
                rsum += e;
            }
            float inv_r = 1.0f / rsum;
            for (int k = 0; k < hc_mult; ++k) {
                C[j * hc_mult + k] = C[j * hc_mult + k] * inv_r + hc_eps;
            }
        }

        // First col norm
        for (int k = 0; k < hc_mult; ++k) {
            float csum = 0.0f;
            for (int j = 0; j < hc_mult; ++j) csum += C[j * hc_mult + k];
            float inv_c = 1.0f / (csum + hc_eps);
            for (int j = 0; j < hc_mult; ++j) C[j * hc_mult + k] *= inv_c;
        }

        // Remaining sinkhorn_iters - 1 iterations of (row_norm, col_norm)
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int j = 0; j < hc_mult; ++j) {
                float rsum = 0.0f;
                for (int k = 0; k < hc_mult; ++k) rsum += C[j * hc_mult + k];
                float inv_r = 1.0f / (rsum + hc_eps);
                for (int k = 0; k < hc_mult; ++k) C[j * hc_mult + k] *= inv_r;
            }
            for (int k = 0; k < hc_mult; ++k) {
                float csum = 0.0f;
                for (int j = 0; j < hc_mult; ++j) csum += C[j * hc_mult + k];
                float inv_c = 1.0f / (csum + hc_eps);
                for (int j = 0; j < hc_mult; ++j) C[j * hc_mult + k] *= inv_c;
            }
        }

        for (int i = 0; i < hc_mult * hc_mult; ++i) comb_t[i] = C[i];
    }
}

// Fast 64-CU Split-K Vectorized mHC Mixes GEMV + Exact Sinkhorn (eliminates 1-CU bottleneck!)
// Grid: (mix_hc * ksplit, T), Block: 256 threads (float4 vectorized)
// partials layout per token: [mix_hc + 1][ksplit] (row mix_hc holds sum(x^2) computed by m==0!)
__global__ __launch_bounds__(256)
void dsv4_hc_mixes_splitk_kernel(const float* __restrict__ x_streams,
                                 const float* __restrict__ hc_fn,
                                 float* __restrict__ partials,
                                 int T, int hc_dim, int mix_hc, int ksplit) {
    __shared__ float smem[8];
    __shared__ float smem_sq[8];

    const int bm = blockIdx.x;
    const int m  = bm / ksplit;
    const int ks = bm - m * ksplit;
    const int t  = blockIdx.y;
    if (m >= mix_hc || t >= T) return;

    const int hc_dim4 = hc_dim >> 2;
    const int k0 = (hc_dim4 * ks) / ksplit;
    const int k1 = (hc_dim4 * (ks + 1)) / ksplit;

    const float4* x4  = reinterpret_cast<const float4*>(x_streams + static_cast<int64_t>(t) * hc_dim);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn + static_cast<int64_t>(m) * hc_dim);

    float acc = 0.0f;
    float sq  = 0.0f;
    const bool do_sq = (m == 0);
    for (int k = k0 + threadIdx.x; k < k1; k += 256) {
        float4 xv = x4[k];
        float4 fv = fn4[k];
        acc += xv.x * fv.x + xv.y * fv.y + xv.z * fv.z + xv.w * fv.w;
        if (do_sq) {
            sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
    }

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    acc = wave_reduce_sum(acc);
    if (lane == 0) smem[wid] = acc;
    if (do_sq) {
        sq = wave_reduce_sum(sq);
        if (lane == 0) smem_sq[wid] = sq;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = wave_reduce_sum(v);
        if (lane == 0) {
            int64_t base = static_cast<int64_t>(t) * (mix_hc + 1) * ksplit;
            partials[base + m * ksplit + ks] = v;
        }
        if (do_sq) {
            float vs = (lane < 8) ? smem_sq[lane] : 0.0f;
            vs = wave_reduce_sum(vs);
            if (lane == 0) {
                int64_t base = static_cast<int64_t>(t) * (mix_hc + 1) * ksplit;
                partials[base + mix_hc * ksplit + ks] = vs;
            }
        }
    }
}

__global__ __launch_bounds__(32)
void dsv4_hc_sinkhorn_finish_kernel(const float* __restrict__ partials,
                                    const float* __restrict__ hc_scale,
                                    const float* __restrict__ hc_base,
                                    float* __restrict__ out_pre,
                                    float* __restrict__ out_post,
                                    float* __restrict__ out_comb,
                                    int T, int hc_dim, int hc_mult, int mix_hc,
                                    int ksplit, int sinkhorn_iters,
                                    float norm_eps, float hc_eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x & 31;
    __shared__ float s_mixes[64];

    const float* pt = partials + static_cast<int64_t>(t) * (mix_hc + 1) * ksplit;
    float sq_sum = 0.0f;
    for (int ks = 0; ks < ksplit; ++ks) sq_sum += pt[mix_hc * ksplit + ks];
    float rstd = rsqrtf(sq_sum / static_cast<float>(hc_dim) + norm_eps);

    if (lane < mix_hc) {
        float s = 0.0f;
        for (int ks = 0; ks < ksplit; ++ks) s += pt[lane * ksplit + ks];
        s_mixes[lane] = s * rstd;
    }
    __syncthreads();

    if (lane == 0) {
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];

        float* pre_t  = out_pre  + static_cast<int64_t>(t) * hc_mult;
        float* post_t = out_post + static_cast<int64_t>(t) * hc_mult;
        float* comb_t = out_comb + static_cast<int64_t>(t) * hc_mult * hc_mult;

        for (int j = 0; j < hc_mult; ++j) {
            float v_pre  = s_mixes[j] * s0 + hc_base[j];
            float v_post = s_mixes[hc_mult + j] * s1 + hc_base[hc_mult + j];
            pre_t[j]  = 1.0f / (1.0f + expf(-v_pre)) + hc_eps;
            post_t[j] = 2.0f / (1.0f + expf(-v_post));
        }

        float C[16];
        for (int j = 0; j < hc_mult; ++j) {
            float rmax = -1e38f;
            for (int k = 0; k < hc_mult; ++k) {
                int idx = 2 * hc_mult + j * hc_mult + k;
                float v = s_mixes[idx] * s2 + hc_base[idx];
                C[j * hc_mult + k] = v;
                rmax = fmaxf(rmax, v);
            }
            float rsum = 0.0f;
            for (int k = 0; k < hc_mult; ++k) {
                float e = expf(C[j * hc_mult + k] - rmax);
                C[j * hc_mult + k] = e;
                rsum += e;
            }
            float inv_r = 1.0f / rsum;
            for (int k = 0; k < hc_mult; ++k) {
                C[j * hc_mult + k] = C[j * hc_mult + k] * inv_r + hc_eps;
            }
        }
        for (int k = 0; k < hc_mult; ++k) {
            float csum = 0.0f;
            for (int j = 0; j < hc_mult; ++j) csum += C[j * hc_mult + k];
            float inv_c = 1.0f / (csum + hc_eps);
            for (int j = 0; j < hc_mult; ++j) C[j * hc_mult + k] *= inv_c;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int j = 0; j < hc_mult; ++j) {
                float rsum = 0.0f;
                for (int k = 0; k < hc_mult; ++k) rsum += C[j * hc_mult + k];
                float inv_r = 1.0f / (rsum + hc_eps);
                for (int k = 0; k < hc_mult; ++k) C[j * hc_mult + k] *= inv_r;
            }
            for (int k = 0; k < hc_mult; ++k) {
                float csum = 0.0f;
                for (int j = 0; j < hc_mult; ++j) csum += C[j * hc_mult + k];
                float inv_c = 1.0f / (csum + hc_eps);
                for (int j = 0; j < hc_mult; ++j) C[j * hc_mult + k] *= inv_c;
            }
        }
        for (int i = 0; i < hc_mult * hc_mult; ++i) comb_t[i] = C[i];
    }
}

// ============================================================================
// 4. mHC Pre Collapse (+ optional fused RMSNorm)
// ============================================================================

__global__ void dsv4_hc_pre_kernel(const float* __restrict__ x_streams,
                                   const float* __restrict__ pre,
                                   const float* __restrict__ norm_w,
                                   float* __restrict__ out,
                                   int T, int H, int hc_mult, float norm_eps) {
    __shared__ float smem[32];
    int t = blockIdx.x;
    if (t >= T) return;
    const float* x_t = x_streams + static_cast<int64_t>(t) * hc_mult * H;
    const float* p_t = pre + static_cast<int64_t>(t) * hc_mult;
    float* dst = out + static_cast<int64_t>(t) * H;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < hc_mult; ++j) {
            acc += p_t[j] * x_t[j * H + d];
        }
        dst[d] = acc;
        sq += acc * acc;
    }
    if (norm_w != nullptr) {
        float rstd = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(H) + norm_eps);
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            dst[d] = dst[d] * rstd * norm_w[d];
        }
    }
}

// ============================================================================
// 5. mHC Post Expand + Sinkhorn Residual Mix
//    out[t, j, d] = post[t, j] * sub[t, d] + sum_k comb[t, k, j] * res[t, k, d]
// ============================================================================

__global__ void dsv4_hc_post_kernel(const float* __restrict__ sub,
                                    const float* __restrict__ res_streams,
                                    const float* __restrict__ post,
                                    const float* __restrict__ comb,
                                    float* __restrict__ out_streams,
                                    int T, int H, int hc_mult) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H;
    if (idx >= total) return;
    int t = idx / H;
    int d = idx - t * H;

    const float s_val = sub[idx];
    const float* res_t  = res_streams + static_cast<int64_t>(t) * hc_mult * H;
    const float* post_t = post + static_cast<int64_t>(t) * hc_mult;
    const float* comb_t = comb + static_cast<int64_t>(t) * hc_mult * hc_mult;
    float* out_t = out_streams + static_cast<int64_t>(t) * hc_mult * H;

    float r_vals[4];
    for (int k = 0; k < hc_mult; ++k) r_vals[k] = res_t[k * H + d];

    for (int j = 0; j < hc_mult; ++j) {
        float acc = post_t[j] * s_val;
        for (int k = 0; k < hc_mult; ++k) {
            acc += comb_t[k * hc_mult + j] * r_vals[k];
        }
        out_t[j * H + d] = acc;
    }
}

// ============================================================================
// 6. Engram Gated Residual Addition
// ============================================================================

__global__ void dsv4_engram_gate_add_kernel(float* __restrict__ x_streams,
                                            const float* __restrict__ kv,
                                            const float* __restrict__ q_weight,
                                            const float* __restrict__ k_weight,
                                            int T, int H, int hc_mult, float norm_eps) {
    // Grid: (hc_mult, T), Block: 256 threads
    __shared__ float smem[32];
    int j = blockIdx.x;
    int t = blockIdx.y;
    if (j >= hc_mult || t >= T) return;

    float* h_row = x_streams + (static_cast<int64_t>(t) * hc_mult + j) * H;
    const float* kv_t  = kv + static_cast<int64_t>(t) * (hc_mult + 1) * H;
    const float* k_row = kv_t + static_cast<int64_t>(j) * H;
    const float* v_row = kv_t + static_cast<int64_t>(hc_mult) * H;
    const float* qw    = q_weight + static_cast<int64_t>(j) * H;
    const float* kw    = k_weight + static_cast<int64_t>(j) * H;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float hv = h_row[d];
        float kv_v = k_row[d];
        h_sq += hv * hv;
        k_sq += kv_v * kv_v;
        dot  += hv * (qw[d] * kw[d]) * kv_v;
    }
    float h_mean = block_reduce_sum(h_sq, smem) / static_cast<float>(H);
    float k_mean = block_reduce_sum(k_sq, smem) / static_cast<float>(H);
    float dot_s  = block_reduce_sum(dot, smem);

    float rstd = rsqrtf(h_mean + norm_eps) * rsqrtf(k_mean + norm_eps);
    float norm_dot = dot_s * rstd * rsqrtf(static_cast<float>(H));
    float mag = sqrtf(fmaxf(fabsf(norm_dot), 1e-6f));
    float signed_mag = copysignf(mag, norm_dot);
    float gate = 1.0f / (1.0f + expf(-signed_mag));

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        h_row[d] += gate * v_row[d];
    }
}

// ============================================================================
// 7. Partial RoPE (last rope_dim=64 dims, adjacent complex pairs, fwd/inv)
// ============================================================================

__global__ void dsv4_rope_partial_kernel(float* __restrict__ x,
                                         const float* __restrict__ cos_tbl,
                                         const float* __restrict__ sin_tbl,
                                         int T, int n_heads, int head_dim, int rope_dim,
                                         int start_pos, int pos_stride, bool inverse,
                                         const int32_t* __restrict__ d_pos_ptr, int pos_div) {
    int half_r = rope_dim >> 1;
    int total = T * n_heads * half_r;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int pair = idx % half_r;
    int rem  = idx / half_r;
    int h    = rem % n_heads;
    int t    = rem / n_heads;
    int base_pos = d_pos_ptr ? ((d_pos_ptr[0] / pos_div) * pos_stride) : start_pos;
    int pos  = base_pos + t * pos_stride;

    float c = cos_tbl[static_cast<int64_t>(pos) * half_r + pair];
    float s = sin_tbl[static_cast<int64_t>(pos) * half_r + pair];
    if (inverse) s = -s;

    int base = ((t * n_heads + h) * head_dim) + (head_dim - rope_dim) + 2 * pair;
    float x0 = x[base];
    float x1 = x[base + 1];
    x[base]     = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}

// ============================================================================
// 8. Window KV Pack (FP8 E4M3 + UE8M0 per-32)
// ============================================================================

__global__ void dsv4_window_kv_pack_kernel(const float* __restrict__ kv_in,
                                           uint8_t* __restrict__ ring_fp8,
                                           uint8_t* __restrict__ ring_scale,
                                           uint8_t* __restrict__ chunk_fp8,
                                           uint8_t* __restrict__ chunk_scale,
                                           int T, int start_pos, int win_size, int head_dim,
                                           const int32_t* __restrict__ d_pos_ptr) {
    // 1 Wave32 per (token, 32-elem group)!
    int n_groups = head_dim >> 5;
    int g_idx = blockIdx.x;
    int t     = blockIdx.y;
    int lane  = threadIdx.x; // 0..31
    if (g_idx >= n_groups || t >= T) return;

    int pos  = (d_pos_ptr ? d_pos_ptr[0] : start_pos) + t;
    int slot = ((win_size & (win_size - 1)) == 0) ? (pos & (win_size - 1)) : (pos % win_size);
    int col  = (g_idx << 5) + lane;
    float v  = kv_in[static_cast<int64_t>(t) * head_dim + col];

    float amax = wave_reduce_max(fabsf(v));
    amax = fmaxf(amax, 1e-4f);
    uint8_t sc_u8 = f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    float sc = ue8m0_to_f32(sc_u8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t q8 = f32_to_fp8_e4m3fn(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));

    if (chunk_fp8 != nullptr) {
        chunk_fp8[static_cast<int64_t>(t) * head_dim + col] = q8;
        if (lane == 0) chunk_scale[static_cast<int64_t>(t) * n_groups + g_idx] = sc_u8;
    } else {
        ring_fp8[static_cast<int64_t>(slot) * head_dim + col] = q8;
        if (lane == 0) ring_scale[static_cast<int64_t>(slot) * n_groups + g_idx] = sc_u8;
    }
}

__global__ void dsv4_window_kv_commit_kernel(const uint8_t* __restrict__ chunk_fp8,
                                             const uint8_t* __restrict__ chunk_scale,
                                             uint8_t* __restrict__ ring_fp8,
                                             uint8_t* __restrict__ ring_scale,
                                             int T, int start_pos, int win_size, int head_dim) {
    int n_copy = (T < win_size) ? T : win_size;
    int t_off  = T - n_copy;
    int i      = blockIdx.y;
    int col    = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_copy || col >= head_dim) return;
    int t    = t_off + i;
    int slot = (start_pos + t) % win_size;
    ring_fp8[static_cast<int64_t>(slot) * head_dim + col] = chunk_fp8[static_cast<int64_t>(t) * head_dim + col];
    int n_groups = head_dim >> 5;
    if (col < n_groups) {
        ring_scale[static_cast<int64_t>(slot) * n_groups + col] = chunk_scale[static_cast<int64_t>(t) * n_groups + col];
    }
}

// ============================================================================
// 9. Ratio-2 Stateful Softmax-Gated Compressor Pooling + RMSNorm
// ============================================================================

__global__ void dsv4_compressor_ratio2_kernel(const float* __restrict__ kv_raw,
                                              const float* __restrict__ score_raw,
                                              const float* __restrict__ norm_w,
                                              float* __restrict__ kv_state,
                                              float* __restrict__ score_state,
                                              float* __restrict__ latent_out,
                                              int T, int start_pos, int head_dim, float norm_eps) {
    // Single block (256 threads) handles sequential pair state update cleanly (n_new <= T/2 <= 1024, head_dim=512).
    // Even better: for prefill T > 1, pairs inside the chunk are completely independent!
    // Let's handle both cleanly in 1 kernel with grid = max(n_new, 1) + 1 block for tail state.
    __shared__ float smem[32];
    int n_new = (start_pos + T) / 2 - start_pos / 2;
    int first_pair_start_global = (start_pos / 2) * 2; // even global pos of pair 0 (may be start_pos - 1)
    int b = blockIdx.x;

    if (b < n_new) {
        int p0 = first_pair_start_global + 2 * b;
        int p1 = p0 + 1;
        float* dst = latent_out + static_cast<int64_t>(b) * head_dim;

        float sq = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float k0 = (p0 < start_pos) ? kv_state[d] : kv_raw[static_cast<int64_t>(p0 - start_pos) * head_dim + d];
            float s0 = (p0 < start_pos) ? score_state[d] : score_raw[static_cast<int64_t>(p0 - start_pos) * head_dim + d];
            float k1 = kv_raw[static_cast<int64_t>(p1 - start_pos) * head_dim + d];
            float s1 = score_raw[static_cast<int64_t>(p1 - start_pos) * head_dim + d];

            float sm = fmaxf(s0, s1);
            float e0 = expf(s0 - sm);
            float e1 = expf(s1 - sm);
            float inv = 1.0f / (e0 + e1);
            float pooled = (k0 * e0 + k1 * e1) * inv;
            dst[d] = pooled;
            sq += pooled * pooled;
        }
        float rstd = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(head_dim) + norm_eps);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = dst[d] * rstd * norm_w[d];
        }
    }
}

__global__ void dsv4_compressor_save_tail_kernel(const float* __restrict__ kv_raw,
                                                 const float* __restrict__ score_raw,
                                                 float* __restrict__ kv_state,
                                                 float* __restrict__ score_state,
                                                 int tail_t, int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    kv_state[d]    = kv_raw[static_cast<int64_t>(tail_t) * head_dim + d];
    score_state[d] = score_raw[static_cast<int64_t>(tail_t) * head_dim + d];
}

// Graph-safe T=1 odd-parity ratio-2 compressor (pools saved even kv_state + current odd kv_raw[0] + RMSNorm)
__global__ void dsv4_compressor_ratio2_odd_m1_kernel(const float* __restrict__ kv_raw,
                                                     const float* __restrict__ score_raw,
                                                     const float* __restrict__ norm_w,
                                                     const float* __restrict__ kv_state,
                                                     const float* __restrict__ score_state,
                                                     float* __restrict__ latent_out,
                                                     int head_dim, float norm_eps) {
    __shared__ float smem[32];
    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float k0 = kv_state[d],    s0 = score_state[d];
        float k1 = kv_raw[d],      s1 = score_raw[d];
        float sm = fmaxf(s0, s1);
        float e0 = expf(s0 - sm);
        float e1 = expf(s1 - sm);
        float inv = 1.0f / (e0 + e1);
        float pooled = (k0 * e0 + k1 * e1) * inv;
        latent_out[d] = pooled;
        sq += pooled * pooled;
    }
    float rstd = rsqrtf(block_reduce_sum(sq, smem) / static_cast<float>(head_dim) + norm_eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        latent_out[d] = latent_out[d] * rstd * norm_w[d];
    }
}

// ============================================================================
// 10 & 11. Compressed KV Pack (FP4 + E4M3 per-16) & Indexer K Pack (FP4 + UE8M0 per-32)
// ============================================================================

__global__ void dsv4_compress_kv_pack_kernel(const float* __restrict__ latent_roped,
                                             uint8_t* __restrict__ dst_fp4,
                                             uint8_t* __restrict__ dst_scale,
                                             int n_new, int start_comp_idx, int head_dim,
                                             const int32_t* __restrict__ d_pos_ptr, int ratio) {
    // 16 elements per group -> 2 groups per Wave32 (half-warp)
    int n_groups = head_dim >> 4; // 512 / 16 = 32
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (g >= n_groups || t >= n_new) return;

    const float* src = latent_roped + static_cast<int64_t>(t) * head_dim + (g << 4);
    float amax = 6.0f * 0.001953125f; // 6 * 2^-9 (matches kernel.py:162)
    float vals[16];
    for (int i = 0; i < 16; ++i) {
        vals[i] = src[i];
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    uint8_t sc_u8 = f32_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
    float sc = fp8_e4m3fn_to_f32(sc_u8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int base_idx = d_pos_ptr ? (d_pos_ptr[0] / ratio) : start_comp_idx;
    int slot = base_idx + t;
    dst_scale[static_cast<int64_t>(slot) * n_groups + g] = sc_u8;
    uint8_t* out_p = dst_fp4 + static_cast<int64_t>(slot) * (head_dim >> 1) + (g << 3);
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = f32_to_fp4_e2m1(vals[2 * i]     * inv_sc);
        uint8_t hi = f32_to_fp4_e2m1(vals[2 * i + 1] * inv_sc);
        out_p[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

__global__ void dsv4_indexer_k_pack_kernel(const float* __restrict__ k_roped,
                                           uint8_t* __restrict__ dst_fp4,
                                           uint8_t* __restrict__ dst_scale,
                                           int n_new, int start_comp_idx, int head_dim,
                                           const int32_t* __restrict__ d_pos_ptr, int ratio) {
    // 32 elements per group -> head_dim=128 -> 4 groups per token
    int n_groups = head_dim >> 5;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (g >= n_groups || t >= n_new) return;

    const float* src = k_roped + static_cast<int64_t>(t) * head_dim + (g << 5);
    float amax = 6.0f * 1.17549435e-38f; // 6 * 2^-126 (matches kernel.py:165)
    float vals[32];
    for (int i = 0; i < 32; ++i) {
        vals[i] = src[i];
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    uint8_t sc_u8 = f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float sc = ue8m0_to_f32(sc_u8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int base_idx = d_pos_ptr ? (d_pos_ptr[0] / ratio) : start_comp_idx;
    int slot = base_idx + t;
    dst_scale[static_cast<int64_t>(slot) * n_groups + g] = sc_u8;
    uint8_t* out_p = dst_fp4 + static_cast<int64_t>(slot) * (head_dim >> 1) + (g << 4);
    for (int i = 0; i < 16; ++i) {
        uint8_t lo = f32_to_fp4_e2m1(vals[2 * i]     * inv_sc);
        uint8_t hi = f32_to_fp4_e2m1(vals[2 * i + 1] * inv_sc);
        out_p[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

// ============================================================================
// 12. In-place FP4 (32, UE8M0) & FP8 (32, UE8M0) Act Quant-Dequant
// ============================================================================

__global__ void dsv4_fp4_act_quant_inplace_kernel(float* __restrict__ x, int rows, int D) {
    int n_groups = D >> 5;
    int g = blockIdx.x;
    int r = blockIdx.y;
    int lane = threadIdx.x;
    if (g >= n_groups || r >= rows) return;
    int idx = static_cast<int64_t>(r) * D + (g << 5) + lane;
    float v = x[idx];
    float amax = fmaxf(wave_reduce_max(fabsf(v)), 6.0f * 1.17549435e-38f);
    uint8_t sc_u8 = f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float sc = ue8m0_to_f32(sc_u8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t q4 = f32_to_fp4_e2m1(v * inv_sc);
    x[idx] = fp4_e2m1_to_f32(q4) * sc;
}

__global__ void dsv4_fp8_act_quant_inplace_kernel(float* __restrict__ x, int rows, int D) {
    int n_groups = D >> 5;
    int g = blockIdx.x;
    int r = blockIdx.y;
    int lane = threadIdx.x;
    if (g >= n_groups || r >= rows) return;
    int idx = static_cast<int64_t>(r) * D + (g << 5) + lane;
    float v = x[idx];
    float amax = fmaxf(wave_reduce_max(fabsf(v)), 1e-4f);
    uint8_t sc_u8 = f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    float sc = ue8m0_to_f32(sc_u8);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t q8 = f32_to_fp8_e4m3fn(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    x[idx] = fp8_e4m3fn_to_f32(q8) * sc;
}

// ============================================================================
// 13. Indexer Local Scores: score[t, c] = sum_h relu(q[t,h] . k_cache[c]) * (w[t,h] * scale)
// ============================================================================

__global__ void dsv4_indexer_scores_kernel(const float* __restrict__ q,
                                           const float* __restrict__ weights,
                                           const uint8_t* __restrict__ k_fp4,
                                           const uint8_t* __restrict__ k_scale,
                                           float* __restrict__ scores,
                                           int T, int local_h, int head_dim,
                                           int compress_len, int score_stride,
                                           float weight_scale,
                                           const int32_t* __restrict__ d_pos_ptr, int ratio) {
    // 1 Wave32 computes 1 compressed position `c` for token `t`!
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c    = blockIdx.x * 4 + wid;
    int t    = blockIdx.y;
    if (t >= T || c >= score_stride) return;

    int eff_comp_len = d_pos_ptr ? ((d_pos_ptr[0] + 1) / ratio) : compress_len;
    if (c >= eff_comp_len) {
        if (lane == 0) scores[static_cast<int64_t>(t) * score_stride + c] = 0.0f;
        return;
    }

    const int n_groups = head_dim >> 5; // 4
    const uint8_t* k_row = k_fp4   + static_cast<int64_t>(c) * (head_dim >> 1);
    const uint8_t* s_row = k_scale + static_cast<int64_t>(c) * n_groups;

    int g = lane >> 3;
    float sc = ue8m0_to_f32(s_row[g]);
    uint8_t b0 = k_row[2 * lane];
    uint8_t b1 = k_row[2 * lane + 1];
    float k0 = fp4_e2m1_to_f32(b0 & 0xFu) * sc;
    float k1 = fp4_e2m1_to_f32(b0 >> 4)   * sc;
    float k2 = fp4_e2m1_to_f32(b1 & 0xFu) * sc;
    float k3 = fp4_e2m1_to_f32(b1 >> 4)   * sc;

    const float* q_t = q + static_cast<int64_t>(t) * local_h * head_dim;
    const float* w_t = weights + static_cast<int64_t>(t) * local_h;

    float total = 0.0f;
    for (int h = 0; h < local_h; ++h) {
        const float* q_h = q_t + h * head_dim + 4 * lane;
        float dot = q_h[0] * k0 + q_h[1] * k1 + q_h[2] * k2 + q_h[3] * k3;
        dot = wave_reduce_sum(dot);
        if (lane == 0) {
            float r = (dot > 0.0f) ? dot : 0.0f;
            total += r * (w_t[h] * weight_scale);
        }
    }
    if (lane == 0) {
        scores[static_cast<int64_t>(t) * score_stride + c] = total;
    }
}

// Native gfx1201 BF16->FP32 WMMA Lightning Indexer (BIT-EXACT for FP4-E2M1+UE8M0 Q & K!)
// Grid: (ceil(score_stride / 64), ceil(T / BT)), Block: 128 (4 warps), ~20.2 KB LDS, 0 B scratch!
// Loads K[64, 128] ONCE across BT tokens (8x less K-cache BW in prefill) & fuses ReLU*w + 1-shuffle reduce!
template <int BT>
__global__ __launch_bounds__(128)
void dsv4_indexer_scores_wmma_kernel(const float* __restrict__ q,
                                     const float* __restrict__ weights,
                                     const uint8_t* __restrict__ k_fp4,
                                     const uint8_t* __restrict__ k_scale,
                                     float* __restrict__ scores,
                                     int T, int local_h,
                                     int compress_len, int score_stride,
                                     float weight_scale,
                                     const int32_t* __restrict__ d_pos_ptr, int ratio) {
    const int c0    = blockIdx.x * 64;
    const int t0    = blockIdx.y * BT;
    const int t_cnt = min(BT, T - t0);
    if (c0 >= score_stride || t_cnt <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15; // 0..15
    const int lane_half = lane >> 4; // 0..1

    const int eff_comp_len = d_pos_ptr ? ((d_pos_ptr[0] + 1) / ratio) : compress_len;
    const int k_cnt = min(64, max(0, eff_comp_len - c0));
    const int c_out = c0 + wid * 16 + lane_row;

    if (k_cnt <= 0) {
        if (lane_half == 0 && c_out < score_stride) {
            for (int bt = 0; bt < t_cnt; ++bt) {
                scores[static_cast<int64_t>(t0 + bt) * score_stride + c_out] = 0.0f;
            }
        }
        return;
    }

    __shared__ __bf16 sK[64][128]; // 16,384 B
    __shared__ __bf16 sQ[16][128]; //  4,096 B
    __shared__ float  sW[64];      //    256 B

    // 1. Cooperatively dequantize K[c0 .. c0+k_cnt-1, 0..127] (FP4+UE8M0 -> BF16 bit-exact!)
    for (int idx = tid; idx < 2048; idx += 128) {
        const int kl = idx >> 5;        // 0..63
        const int d4 = (idx & 31) << 2; // 0, 4, ..., 124
        if (kl < k_cnt) {
            const int c = c0 + kl;
            const float sc = ue8m0_to_f32(k_scale[static_cast<int64_t>(c) * 4 + (d4 >> 5)]);
            const uint8_t* kp = k_fp4 + static_cast<int64_t>(c) * 64 + (d4 >> 1);
            const uint8_t b0 = kp[0];
            const uint8_t b1 = kp[1];
            sK[kl][d4 + 0] = static_cast<__bf16>(kDsv4FP4Lut[b0 & 0xFu] * sc);
            sK[kl][d4 + 1] = static_cast<__bf16>(kDsv4FP4Lut[b0 >> 4]   * sc);
            sK[kl][d4 + 2] = static_cast<__bf16>(kDsv4FP4Lut[b1 & 0xFu] * sc);
            sK[kl][d4 + 3] = static_cast<__bf16>(kDsv4FP4Lut[b1 >> 4]   * sc);
        } else {
            sK[kl][d4 + 0] = static_cast<__bf16>(0.0f);
            sK[kl][d4 + 1] = static_cast<__bf16>(0.0f);
            sK[kl][d4 + 2] = static_cast<__bf16>(0.0f);
            sK[kl][d4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    __syncthreads();

    // 2. Score up to BT tokens reusing sK[64][128]
    for (int bt = 0; bt < t_cnt; ++bt) {
        const int t = t0 + bt;
        if (tid < local_h) {
            sW[tid] = weights[static_cast<int64_t>(t) * local_h + tid] * weight_scale;
        }
        const float* q_t = q + static_cast<int64_t>(t) * local_h * 128;
        float total = 0.0f;

        for (int h0 = 0; h0 < local_h; h0 += 16) {
            for (int idx = tid; idx < 512; idx += 128) {
                const int r  = idx >> 5;        // 0..15
                const int d4 = (idx & 31) << 2; // 0..124
                const float4 qv = *reinterpret_cast<const float4*>(q_t + static_cast<int64_t>(h0 + r) * 128 + d4);
                sQ[r][d4 + 0] = static_cast<__bf16>(qv.x);
                sQ[r][d4 + 1] = static_cast<__bf16>(qv.y);
                sQ[r][d4 + 2] = static_cast<__bf16>(qv.z);
                sQ[r][d4 + 3] = static_cast<__bf16>(qv.w);
            }
            __syncthreads();

            dsv4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                dsv4_bf16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sQ[lane_row][kd + i];
                    bf[i] = sK[wid * 16 + lane_row][kd + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
#endif
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float rv = (s_acc[i] > 0.0f) ? s_acc[i] : 0.0f;
                total = fmaf(rv, sW[h0 + lane_half * 8 + i], total);
            }
            __syncthreads();
        }

        // Single-shuffle merge across lane_half (0..7 + 8..15 heads for key c_out!)
        total += __shfl_xor(total, 16, 32);
        if (lane_half == 0 && c_out < score_stride) {
            scores[static_cast<int64_t>(t) * score_stride + c_out] = (c_out < eff_comp_len) ? total : 0.0f;
        }
    }
}

// ============================================================================
// 14. Indexer Causal Mask + 2-Level Candidate Blocks + Exact O(N) Radix Top-K
// ============================================================================

static constexpr float kNegInf = -1e30f;
static constexpr float kPosInf =  1e30f;

__global__ void dsv4_indexer_mask_kernel(float* __restrict__ scores,
                                         const uint8_t* __restrict__ cand_mask,
                                         int T, int start_pos, int ratio, int score_stride,
                                         bool uses_candidates,
                                         const int32_t* __restrict__ d_pos_ptr) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= score_stride) return;
    int pos0 = d_pos_ptr ? d_pos_ptr[0] : start_pos;
    int clen = (pos0 + t + 1) / ratio;
    int64_t idx = static_cast<int64_t>(t) * score_stride + c;
    if (c >= clen || (uses_candidates && cand_mask[idx] == 0)) {
        scores[idx] = kNegInf;
    }
}

// Exact O(N) 4-pass 8-bit Radix Top-K over float array `vals[0..N-1]` in a single block (256 threads).
// Finds threshold `thr_key` such that `count(key > thr_key) < K <= count(key >= thr_key)`.
__device__ uint32_t block_radix_select_kth_largest(const float* __restrict__ vals, int N, int K,
                                                   int32_t* s_hist, uint32_t* s_prefix_val) {
    uint32_t prefix = 0u;
    int rem_k = K; // 1-based rank among matching elements
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[threadIdx.x] = 0;
        __syncthreads();

        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            uint32_t key = float_to_sortable_u32(vals[i]);
            if ((key & mask) == prefix) {
                uint32_t bin = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bin], 1);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            int acc = 0;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int cnt = s_hist[b];
                if (acc + cnt >= rem_k) {
                    chosen = static_cast<uint32_t>(b);
                    rem_k -= acc;
                    break;
                }
                acc += cnt;
            }
            prefix |= (chosen << shift);
            *s_prefix_val = prefix;
            s_hist[0] = rem_k;
        }
        __syncthreads();
        prefix = *s_prefix_val;
        rem_k  = s_hist[0];
    }
    return prefix;
}

// Level-1 candidate block selection (layer 20): 2048 blocks of size 8
__global__ void dsv4_select_candidates_kernel(const float* __restrict__ scores,
                                              uint8_t* __restrict__ cand_mask,
                                              float* __restrict__ block_scores_buf, // [T, num_blocks_stride]
                                              int T, int start_pos, int ratio, int compress_len, int score_stride,
                                              int topk_blocks, int block_size,
                                              const int32_t* __restrict__ d_pos_ptr) {
    __shared__ int32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_strict_cnt;
    __shared__ int32_t s_tie_budget;

    int t = blockIdx.x;
    if (t >= T) return;
    int pos0 = d_pos_ptr ? d_pos_ptr[0] : start_pos;
    int eff_comp_len = d_pos_ptr ? ((pos0 + 1) / ratio) : compress_len;
    const float* sc_t = scores + static_cast<int64_t>(t) * score_stride;
    uint8_t* mask_t   = cand_mask + static_cast<int64_t>(t) * score_stride;
    int blk_stride    = (score_stride + block_size - 1) / block_size;
    int num_blocks    = (eff_comp_len + block_size - 1) / block_size;
    float* bsc_t      = block_scores_buf + static_cast<int64_t>(t) * blk_stride;

    for (int c = eff_comp_len + threadIdx.x; c < score_stride; c += blockDim.x) mask_t[c] = 0u;
    if (eff_comp_len <= 0) return;

    int clen = (pos0 + t + 1) / ratio;
    int last_blk = (clen > 0) ? ((clen - 1) / block_size) : -1;

    // 1) Compute per-block amax; pin `last_blk` to +inf (model.py:605-606)
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        if (b == last_blk) {
            bsc_t[b] = kPosInf;
        } else {
            float m = kNegInf;
            int c0 = b * block_size;
            int c1 = min(c0 + block_size, eff_comp_len);
            for (int c = c0; c < c1; ++c) m = fmaxf(m, sc_t[c]);
            bsc_t[b] = m;
        }
    }
    __syncthreads();

    int K = min(topk_blocks, num_blocks);
    if (num_blocks <= topk_blocks) {
        for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
            uint8_t keep = (bsc_t[b] > -0.5e30f) ? 1u : 0u;
            int c0 = b * block_size;
            int c1 = min(c0 + block_size, eff_comp_len);
            for (int c = c0; c < c1; ++c) mask_t[c] = keep;
        }
        return;
    }

    uint32_t thr_key = block_radix_select_kth_largest(bsc_t, num_blocks, K, s_hist, &s_prefix);
    if (threadIdx.x == 0) s_strict_cnt = 0;
    __syncthreads();

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        if (float_to_sortable_u32(bsc_t[b]) > thr_key) atomicAdd(&s_strict_cnt, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) s_tie_budget = K - s_strict_cnt;
    __syncthreads();

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float v = bsc_t[b];
        uint32_t key = float_to_sortable_u32(v);
        bool keep = false;
        if (v > -0.5e30f) {
            if (key > thr_key) {
                keep = true;
            } else if (key == thr_key) {
                if (atomicSub(&s_tie_budget, 1) > 0) keep = true;
            }
        }
        int c0 = b * block_size;
        int c1 = min(c0 + block_size, eff_comp_len);
        for (int c = c0; c < c1; ++c) mask_t[c] = keep ? 1u : 0u;
    }
}

// Level-2 / standard Top-K selection (`index_topk = 512`), sorted ascending by position!
__global__ void dsv4_indexer_topk_kernel(const float* __restrict__ scores,
                                         int32_t* __restrict__ topk_idxs,
                                         int T, int start_pos, int ratio,
                                         int compress_len, int score_stride, int index_topk,
                                         const int32_t* __restrict__ d_pos_ptr) {
    __shared__ int32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_out_cnt;
    __shared__ int32_t s_tie_budget;
    __shared__ int32_t s_sel[1024]; // supports index_topk <= 1024 (DeepSeek-V4.1 uses 512)

    int t = blockIdx.x;
    if (t >= T) return;
    int pos0 = d_pos_ptr ? d_pos_ptr[0] : start_pos;
    int eff_comp_len = d_pos_ptr ? ((pos0 + 1) / ratio) : compress_len;
    const float* sc_t = scores + static_cast<int64_t>(t) * score_stride;
    int32_t* dst_t    = topk_idxs + static_cast<int64_t>(t) * index_topk;
    int clen = (pos0 + t + 1) / ratio;
    int K = min(index_topk, eff_comp_len);

    // Fast path when eff_comp_len <= index_topk
    if (eff_comp_len <= index_topk) {
        for (int i = threadIdx.x; i < index_topk; i += blockDim.x) {
            dst_t[i] = (i < clen && i < eff_comp_len && sc_t[i] > -0.5e30f) ? i : -1;
        }
        return;
    }

    uint32_t thr_key = block_radix_select_kth_largest(sc_t, eff_comp_len, K, s_hist, &s_prefix);
    if (threadIdx.x == 0) s_out_cnt = 0;
    __syncthreads();

    // Pass 1: gather strictly greater than threshold
    for (int c = threadIdx.x; c < eff_comp_len; c += blockDim.x) {
        if (float_to_sortable_u32(sc_t[c]) > thr_key) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < K) s_sel[pos] = (c < clen && sc_t[c] > -0.5e30f) ? c : -1;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) s_tie_budget = K - s_out_cnt;
    __syncthreads();

    // Pass 2: gather ties up to exact K
    for (int c = threadIdx.x; c < eff_comp_len; c += blockDim.x) {
        if (float_to_sortable_u32(sc_t[c]) == thr_key) {
            if (atomicSub(&s_tie_budget, 1) > 0) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < K) s_sel[pos] = (c < clen && sc_t[c] > -0.5e30f) ? c : -1;
            }
        }
    }
    __syncthreads();

    // Pad to power-of-2 (1024) for parallel bitonic sort ascending (push -1 to end via INT_MAX key!)
    int n_pad = 1;
    while (n_pad < K) n_pad <<= 1;
    for (int i = threadIdx.x; i < n_pad; i += blockDim.x) {
        if (i >= K || s_sel[i] < 0) s_sel[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < (n_pad >> 1); i += blockDim.x) {
                int pos = 2 * i - (i & (stride - 1));
                int partner = pos + stride;
                bool asc = ((pos & size) == 0);
                int32_t a = s_sel[pos];
                int32_t b = s_sel[partner];
                if (asc ? (a > b) : (a < b)) {
                    s_sel[pos]     = b;
                    s_sel[partner] = a;
                }
            }
            __syncthreads();
        }
    }

    for (int i = threadIdx.x; i < index_topk; i += blockDim.x) {
        if (i < K) {
            int32_t v = s_sel[i];
            dst_t[i] = (v == 0x7FFFFFFF) ? -1 : v;
        } else {
            dst_t[i] = -1;
        }
    }
}

// ============================================================================
// 15. Unified CSA2 Sparse Attention (Sliding Window FP8 + Top-K Compressed FP4)
//     + attn_sink + Fused Inverse RoPE on last rope_dim=64 dims!
// ============================================================================

__global__ void dsv4_csa2_sparse_attn_kernel(
    const float* __restrict__ q,               // [T, local_h, head_dim]
    const float* __restrict__ attn_sink,       // [local_h]
    const uint8_t* __restrict__ win_fp8,       // [win_size, head_dim]
    const uint8_t* __restrict__ win_scale,     // [win_size, head_dim/32]
    const uint8_t* __restrict__ chunk_fp8,     // optional [T, head_dim] when T > 1
    const uint8_t* __restrict__ chunk_scale,   // optional [T, head_dim/32]
    const uint8_t* __restrict__ comp_fp4,      // optional [comp_cap, head_dim/2]
    const uint8_t* __restrict__ comp_scale,    // optional [comp_cap, head_dim/16]
    const int32_t* __restrict__ topk_idxs,     // optional [T, topk_stride]
    int topk, int topk_stride,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    float* __restrict__ out,                   // [T, local_h, head_dim]
    int T, int start_pos, int win_size, int local_h, int head_dim, int rope_dim,
    float softmax_scale) {

    // Grid: (local_h, T), Block: 256 threads (head_dim=512 -> 2 dims per thread!)
    // Fits ALL Q and O accumulator in registers (2 floats each -> zero LDS spills!).
    __shared__ float smem[32];

    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= local_h || t >= T) return;

    int tid = threadIdx.x; // 0..255
    int d0  = tid * 2;
    int d1  = d0 + 1;
    int g32 = d0 >> 5;     // 0..15 (for FP8 per-32 scale)
    int g16 = d0 >> 4;     // 0..31 (for FP4 per-16 scale)
    int byte_fp4 = tid;    // packed byte holds dims (2*tid, 2*tid+1)!

    const float* q_row = q + (static_cast<int64_t>(t) * local_h + h) * head_dim;
    float q0 = q_row[d0];
    float q1 = q_row[d1];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_max = -1e30f; // Finite bound matches kernel.py:355!
    float sum_exp = 0.0f;

    int pos = start_pos + t;
    int w_start = (pos - win_size + 1 > 0) ? (pos - win_size + 1) : 0;
    int w_end   = pos; // inclusive
    int n_g32   = head_dim >> 5;
    int n_g16   = head_dim >> 4;

    // 1) Sliding-window KV (FP8 + UE8M0)
    for (int wp = w_start; wp <= w_end; ++wp) {
        const uint8_t* kv_row;
        const uint8_t* sc_row;
        if (chunk_fp8 != nullptr && wp >= start_pos) {
            int ct = wp - start_pos;
            kv_row = chunk_fp8   + static_cast<int64_t>(ct) * head_dim;
            sc_row = chunk_scale + static_cast<int64_t>(ct) * n_g32;
        } else {
            int slot = wp % win_size;
            kv_row = win_fp8   + static_cast<int64_t>(slot) * head_dim;
            sc_row = win_scale + static_cast<int64_t>(slot) * n_g32;
        }
        float sc = ue8m0_to_f32(sc_row[g32]);
        float k0 = fp8_e4m3fn_to_f32(kv_row[d0]) * sc;
        float k1 = fp8_e4m3fn_to_f32(kv_row[d1]) * sc;

        float dot = block_reduce_sum(q0 * k0 + q1 * k1, smem) * softmax_scale;
        float new_max = fmaxf(m_max, dot);
        float alpha = expf(m_max - new_max);
        float p_w   = expf(dot - new_max);
        sum_exp = sum_exp * alpha + p_w;
        acc0    = acc0 * alpha + p_w * k0;
        acc1    = acc1 * alpha + p_w * k1;
        m_max   = new_max;
    }

    // 2) Top-K Compressed KV (FP4 + E4M3)
    if (comp_fp4 != nullptr && topk_idxs != nullptr && topk > 0) {
        const int32_t* idxs_t = topk_idxs + static_cast<int64_t>(t) * topk_stride;
        for (int ki = 0; ki < topk; ++ki) {
            int32_t c_slot = idxs_t[ki];
            if (c_slot < 0) continue;
            float sc = fp8_e4m3fn_to_f32(comp_scale[static_cast<int64_t>(c_slot) * n_g16 + g16]);
            uint8_t b = comp_fp4[static_cast<int64_t>(c_slot) * (head_dim >> 1) + byte_fp4];
            float k0 = fp4_e2m1_to_f32(b & 0xFu) * sc;
            float k1 = fp4_e2m1_to_f32(b >> 4)   * sc;

            float dot = block_reduce_sum(q0 * k0 + q1 * k1, smem) * softmax_scale;
            float new_max = fmaxf(m_max, dot);
            float alpha = expf(m_max - new_max);
            float p_w   = expf(dot - new_max);
            sum_exp = sum_exp * alpha + p_w;
            acc0    = acc0 * alpha + p_w * k0;
            acc1    = acc1 * alpha + p_w * k1;
            m_max   = new_max;
        }
    }

    // 3) Add learnable attn_sink to softmax denominator (kernel.py:383)
    sum_exp += expf(attn_sink[h] - m_max);
    float inv_sum = 1.0f / sum_exp;
    float o0 = acc0 * inv_sum;
    float o1 = acc1 * inv_sum;

    // 4) Fused inverse RoPE on the LAST rope_dim=64 dims! (d0, d1 are already an adjacent complex pair!)
    if (d0 >= head_dim - rope_dim && cos_tbl != nullptr) {
        int half_r = rope_dim >> 1;
        int pair   = (d0 - (head_dim - rope_dim)) >> 1;
        float c = cos_tbl[static_cast<int64_t>(pos) * half_r + pair];
        float s = -sin_tbl[static_cast<int64_t>(pos) * half_r + pair]; // conjugate for inverse RoPE
        float r0 = o0 * c - o1 * s;
        float r1 = o0 * s + o1 * c;
        o0 = r0;
        o1 = r1;
    }

    float* o_row = out + (static_cast<int64_t>(t) * local_h + h) * head_dim;
    o_row[d0] = o0;
    o_row[d1] = o1;
}

// ============================================================================
// 15B. Native gfx1201 BF16->FP32 WMMA CSA2 Sparse Attention (MQA: 16 Q heads share 1 KV load!)
//      - 16x less KV bandwidth & FP8/FP4 dequant than scalar kernel; ZERO per-key __syncthreads()!
//      - Fuses attn_sink via online-softmax init + 1-cycle __shfl_xor inverse RoPE on last 64 dims!
//      - Grid: (local_h / 16, T), Block: 128 (4 waves), ~31.7 KB LDS, 0 B scratch!
// ============================================================================
__global__ __launch_bounds__(128)
void dsv4_csa2_sparse_attn_wmma_kernel(
    const float* __restrict__ q,
    const float* __restrict__ attn_sink,
    const uint8_t* __restrict__ win_fp8,
    const uint8_t* __restrict__ win_scale,
    const uint8_t* __restrict__ chunk_fp8,
    const uint8_t* __restrict__ chunk_scale,
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_scale,
    const int32_t* __restrict__ topk_idxs,
    int topk, int topk_stride,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    float* __restrict__ out,
    int T, int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int win_size, int local_h, float softmax_scale) {

    const int h0 = blockIdx.x * 16;
    const int t  = blockIdx.y;
    if (h0 >= local_h || t >= T) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15; // 0..15
    const int lane_half = lane >> 4; // 0..1

    const int pos0    = d_pos_ptr ? d_pos_ptr[0] : start_pos;
    const int pos     = pos0 + t;
    const int w_start = (pos - win_size + 1 > 0) ? (pos - win_size + 1) : 0;
    const int w_cnt   = pos - w_start + 1;
    const int w_mask  = ((win_size & (win_size - 1)) == 0) ? (win_size - 1) : 0;
    const int c_cnt   = (comp_fp4 != nullptr && topk_idxs != nullptr && topk > 0) ? topk : 0;

    __shared__ __bf16  sQ[16][512];  // 16,384 B
    __shared__ __bf16  sKV[64][68];  //  8,704 B
    __shared__ __bf16  sP[16][68];   //  2,176 B
    __shared__ float   sS[16][64];   //  4,096 B
    __shared__ int32_t s_cslot[64];  //    256 B
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ float   s_rescale[16];
    __shared__ int32_t s_any_valid;

    // 1. Load Q[t, h0..h0+15, 0..511] * softmax_scale into sQ once (2048 float4s / 128 = 16 iters)
    const float* q_base = q + (static_cast<int64_t>(t) * local_h + h0) * 512;
    for (int idx = tid; idx < 2048; idx += 128) {
        const int r  = idx >> 7;        // 0..15
        const int d4 = (idx & 127) << 2; // 0..508
        const float4 qv = *reinterpret_cast<const float4*>(q_base + static_cast<int64_t>(r) * 512 + d4);
        sQ[r][d4 + 0] = static_cast<__bf16>(qv.x * softmax_scale);
        sQ[r][d4 + 1] = static_cast<__bf16>(qv.y * softmax_scale);
        sQ[r][d4 + 2] = static_cast<__bf16>(qv.z * softmax_scale);
        sQ[r][d4 + 3] = static_cast<__bf16>(qv.w * softmax_scale);
    }
    // Fold attn_sink directly into online softmax init (0 post-loop overhead!)
    if (tid < 16) {
        s_m[tid] = attn_sink[h0 + tid];
        s_l[tid] = 1.0f;
    }
    __syncthreads();

    dsv4_fp32x8_t o_acc[8];
    #pragma unroll
    for (int dq = 0; dq < 8; ++dq) o_acc[dq] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Helper lambda to run online softmax + rescale o_acc for a 64-key tile already in sS[16][64]
    auto softmax_and_rescale = [&]() {
        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = wave_reduce_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = wave_reduce_sum(e0 + e1);
            sP[r][lane]      = static_cast<__bf16>(e0);
            sP[r][lane + 32] = static_cast<__bf16>(e1);
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = s_rescale[lane_half * 8 + i];
            #pragma unroll
            for (int dq = 0; dq < 8; ++dq) o_acc[dq][i] *= rsc;
        }
    };

    // Phase 1: Sliding-window FP8 + UE8M0 keys (<= 128 keys = <= 2 tiles of 64)
    for (int wk = 0; wk < w_cnt; wk += 64) {
        const int k_cnt = min(64, w_cnt - wk);

        // 1A. S[16, 64] = (Q * scale) @ K^T
        dsv4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int dq = 0; dq < 8; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;        // 0..63
                const int dl = (idx & 15) << 2; // 0..60
                if (kl < k_cnt) {
                    const int wp = w_start + wk + kl;
                    const uint8_t* kv_row;
                    const uint8_t* sc_row;
                    if (chunk_fp8 != nullptr && wp >= pos0) {
                        const int ct = wp - pos0;
                        kv_row = chunk_fp8   + static_cast<int64_t>(ct) * 512;
                        sc_row = chunk_scale + static_cast<int64_t>(ct) * 16;
                    } else {
                        const int slot = w_mask ? (wp & w_mask) : (wp % win_size);
                        kv_row = win_fp8   + static_cast<int64_t>(slot) * 512;
                        sc_row = win_scale + static_cast<int64_t>(slot) * 16;
                    }
                    const float sc = ue8m0_to_f32(sc_row[(d_base + dl) >> 5]);
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kv_row + d_base + dl);
                    float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                    float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                    sKV[kl][dl + 0] = static_cast<__bf16>(p0.x * sc);
                    sKV[kl][dl + 1] = static_cast<__bf16>(p0.y * sc);
                    sKV[kl][dl + 2] = static_cast<__bf16>(p1.x * sc);
                    sKV[kl][dl + 3] = static_cast<__bf16>(p1.y * sc);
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
                dsv4_bf16x8_t af, bf;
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
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sS[lane_half * 8 + i][kl] = (kl < k_cnt) ? s_acc[i] : -1e30f;
        }
        __syncthreads();
        softmax_and_rescale();

        // 1B. O += P[16, 64] @ K[64, 512] (V == K!)
        for (int dq = 0; dq < 8; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int wp = w_start + wk + kl;
                    const uint8_t* kv_row;
                    const uint8_t* sc_row;
                    if (chunk_fp8 != nullptr && wp >= pos0) {
                        const int ct = wp - pos0;
                        kv_row = chunk_fp8   + static_cast<int64_t>(ct) * 512;
                        sc_row = chunk_scale + static_cast<int64_t>(ct) * 16;
                    } else {
                        const int slot = w_mask ? (wp & w_mask) : (wp % win_size);
                        kv_row = win_fp8   + static_cast<int64_t>(slot) * 512;
                        sc_row = win_scale + static_cast<int64_t>(slot) * 16;
                    }
                    const float sc = ue8m0_to_f32(sc_row[(d_base + dl) >> 5]);
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kv_row + d_base + dl);
                    float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                    float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                    sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * sc);
                    sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * sc);
                    sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * sc);
                    sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * sc);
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
                dsv4_bf16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sP[lane_row][kk + i];
                    bf[i] = sKV[wid * 16 + lane_row][kk + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                o_acc[dq] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, o_acc[dq]);
#endif
            }
            __syncthreads();
        }
    }

    // Phase 2: Top-K Compressed FP4 + E4M3 keys (<= 512 keys = <= 8 tiles of 64; skips empty tiles!)
    if (c_cnt > 0) {
        const int32_t* idxs_t = topk_idxs + static_cast<int64_t>(t) * topk_stride;
        for (int ck = 0; ck < c_cnt; ck += 64) {
            const int k_cnt = min(64, c_cnt - ck);
            if (tid == 0) s_any_valid = 0;
            __syncthreads();
            if (tid < 64) {
                int32_t cs = (tid < k_cnt) ? idxs_t[ck + tid] : -1;
                s_cslot[tid] = cs;
                if (cs >= 0) s_any_valid = 1;
            }
            __syncthreads();
            if (!s_any_valid) continue;

            // 2A. S[16, 64] = (Q * scale) @ K_comp^T
            dsv4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int dq = 0; dq < 8; ++dq) {
                const int d_base = dq * 64;
                for (int idx = tid; idx < 1024; idx += 128) {
                    const int kl = idx >> 4;
                    const int dl = (idx & 15) << 2;
                    const int32_t cs = s_cslot[kl];
                    if (cs >= 0) {
                        const float sc = fp8_e4m3fn_to_f32(comp_scale[static_cast<int64_t>(cs) * 32 + ((d_base + dl) >> 4)]);
                        const uint8_t* kp = comp_fp4 + static_cast<int64_t>(cs) * 256 + ((d_base + dl) >> 1);
                        const uint8_t b0 = kp[0], b1 = kp[1];
                        sKV[kl][dl + 0] = static_cast<__bf16>(kDsv4FP4Lut[b0 & 0xFu] * sc);
                        sKV[kl][dl + 1] = static_cast<__bf16>(kDsv4FP4Lut[b0 >> 4]   * sc);
                        sKV[kl][dl + 2] = static_cast<__bf16>(kDsv4FP4Lut[b1 & 0xFu] * sc);
                        sKV[kl][dl + 3] = static_cast<__bf16>(kDsv4FP4Lut[b1 >> 4]   * sc);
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
                    dsv4_bf16x8_t af, bf;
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
            const bool valid_k = (s_cslot[kl] >= 0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sS[lane_half * 8 + i][kl] = valid_k ? s_acc[i] : -1e30f;
            }
            __syncthreads();
            softmax_and_rescale();

            // 2B. O += P[16, 64] @ K_comp[64, 512]
            for (int dq = 0; dq < 8; ++dq) {
                const int d_base = dq * 64;
                for (int idx = tid; idx < 1024; idx += 128) {
                    const int kl = idx >> 4;
                    const int dl = (idx & 15) << 2;
                    const int32_t cs = s_cslot[kl];
                    if (cs >= 0) {
                        const float sc = fp8_e4m3fn_to_f32(comp_scale[static_cast<int64_t>(cs) * 32 + ((d_base + dl) >> 4)]);
                        const uint8_t* kp = comp_fp4 + static_cast<int64_t>(cs) * 256 + ((d_base + dl) >> 1);
                        const uint8_t b0 = kp[0], b1 = kp[1];
                        sKV[dl + 0][kl] = static_cast<__bf16>(kDsv4FP4Lut[b0 & 0xFu] * sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(kDsv4FP4Lut[b0 >> 4]   * sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(kDsv4FP4Lut[b1 & 0xFu] * sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(kDsv4FP4Lut[b1 >> 4]   * sc);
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
                    dsv4_bf16x8_t af, bf;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        af[i] = sP[lane_row][kk + i];
                        bf[i] = sKV[wid * 16 + lane_row][kk + i];
                    }
#if defined(__gfx1201__) || defined(__GFX12__)
                    o_acc[dq] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, o_acc[dq]);
#endif
                }
                __syncthreads();
            }
        }
    }

    // 3. Normalize by 1/s_l[r] + 1-cycle __shfl_xor Inverse RoPE on last 64 dims (dq == 7, d >= 448)!
    for (int dq = 0; dq < 8; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        float cos_v = 1.0f, sin_v = 0.0f;
        const bool do_irope = (dq == 7 && cos_tbl != nullptr);
        if (do_irope) {
            const int pair = (d - 448) >> 1;
            cos_v =  cos_tbl[static_cast<int64_t>(pos) * 32 + pair];
            sin_v = -sin_tbl[static_cast<int64_t>(pos) * 32 + pair];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            float val = o_acc[dq][i] / s_l[r];
            if (do_irope) {
                float partner = __shfl_xor(val, 1, 32);
                val = (lane_row & 1) ? (partner * sin_v + val * cos_v)
                                     : (val * cos_v - partner * sin_v);
            }
            out[(static_cast<int64_t>(t) * local_h + h0 + r) * 512 + d] = val;
        }
    }
}

// ============================================================================
// 15C. Split-K WMMA CSA2 Decode (T == 1, 100% Static HIP-Graph Safe via d_pos_ptr!)
//      Stage 1: Grid (local_h/16, num_splits), Block 128 — 1 single 64-key WMMA tile per block!
//      Stage 2: Grid (local_h), Block 256 — merges <=10 splits + attn_sink + Inverse RoPE!
// ============================================================================
__global__ __launch_bounds__(128)
void dsv4_csa2_sparse_attn_splitk_wmma_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ win_fp8,
    const uint8_t* __restrict__ win_scale,
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_scale,
    const int32_t* __restrict__ topk_idxs,
    int topk,
    float* __restrict__ partial, // [local_h, num_splits, 514]
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int win_size, int local_h, int num_splits, float softmax_scale) {

    const int h0 = blockIdx.x * 16;
    const int sp = blockIdx.y;
    if (h0 >= local_h || sp >= num_splits) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;

    const int pos     = d_pos_ptr ? d_pos_ptr[0] : start_pos;
    const int w_start = (pos - win_size + 1 > 0) ? (pos - win_size + 1) : 0;
    const int w_cnt   = pos - w_start + 1;
    const int w_mask  = ((win_size & (win_size - 1)) == 0) ? (win_size - 1) : 0;
    const bool is_win = (sp < 2);

    __shared__ __bf16  sQ[16][512];
    __shared__ __bf16  sKV[64][68];
    __shared__ __bf16  sP[16][68];
    __shared__ float   sS[16][64];
    __shared__ int32_t s_cslot[64];
    __shared__ float   s_m[16];
    __shared__ float   s_l[16];
    __shared__ int32_t s_any_valid;

    int k_cnt = 0;
    if (is_win) {
        k_cnt = min(64, max(0, w_cnt - sp * 64));
        if (k_cnt <= 0) {
            if (tid < 16) {
                float* pb = partial + (static_cast<int64_t>(h0 + tid) * num_splits + sp) * 514;
                pb[512] = -1e30f;
                pb[513] = 0.0f;
            }
            return;
        }
    } else {
        const int ck = (sp - 2) * 64;
        k_cnt = min(64, max(0, topk - ck));
        if (tid == 0) s_any_valid = 0;
        __syncthreads();
        if (tid < 64) {
            int32_t cs = (tid < k_cnt && topk_idxs != nullptr) ? topk_idxs[ck + tid] : -1;
            s_cslot[tid] = cs;
            if (cs >= 0) s_any_valid = 1;
        }
        __syncthreads();
        if (!s_any_valid) {
            if (tid < 16) {
                float* pb = partial + (static_cast<int64_t>(h0 + tid) * num_splits + sp) * 514;
                pb[512] = -1e30f;
                pb[513] = 0.0f;
            }
            return;
        }
    }

    // Load Q[0, h0..h0+15, 0..511] * softmax_scale
    const float* q_base = q + static_cast<int64_t>(h0) * 512;
    for (int idx = tid; idx < 2048; idx += 128) {
        const int r  = idx >> 7;
        const int d4 = (idx & 127) << 2;
        const float4 qv = *reinterpret_cast<const float4*>(q_base + static_cast<int64_t>(r) * 512 + d4);
        sQ[r][d4 + 0] = static_cast<__bf16>(qv.x * softmax_scale);
        sQ[r][d4 + 1] = static_cast<__bf16>(qv.y * softmax_scale);
        sQ[r][d4 + 2] = static_cast<__bf16>(qv.z * softmax_scale);
        sQ[r][d4 + 3] = static_cast<__bf16>(qv.w * softmax_scale);
    }
    __syncthreads();

    // 1. S[16, 64] = (Q * scale) @ K^T
    dsv4_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int dq = 0; dq < 8; ++dq) {
        const int d_base = dq * 64;
        for (int idx = tid; idx < 1024; idx += 128) {
            const int kl = idx >> 4;
            const int dl = (idx & 15) << 2;
            if (is_win) {
                if (kl < k_cnt) {
                    const int wp = w_start + sp * 64 + kl;
                    const int slot = w_mask ? (wp & w_mask) : (wp % win_size);
                    const float sc = ue8m0_to_f32(win_scale[static_cast<int64_t>(slot) * 16 + ((d_base + dl) >> 5)]);
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(win_fp8 + static_cast<int64_t>(slot) * 512 + d_base + dl);
                    float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                    float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                    sKV[kl][dl + 0] = static_cast<__bf16>(p0.x * sc);
                    sKV[kl][dl + 1] = static_cast<__bf16>(p0.y * sc);
                    sKV[kl][dl + 2] = static_cast<__bf16>(p1.x * sc);
                    sKV[kl][dl + 3] = static_cast<__bf16>(p1.y * sc);
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f); sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f); sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            } else {
                const int32_t cs = s_cslot[kl];
                if (cs >= 0) {
                    const float sc = fp8_e4m3fn_to_f32(comp_scale[static_cast<int64_t>(cs) * 32 + ((d_base + dl) >> 4)]);
                    const uint8_t* kp = comp_fp4 + static_cast<int64_t>(cs) * 256 + ((d_base + dl) >> 1);
                    const uint8_t b0 = kp[0], b1 = kp[1];
                    sKV[kl][dl + 0] = static_cast<__bf16>(kDsv4FP4Lut[b0 & 0xFu] * sc);
                    sKV[kl][dl + 1] = static_cast<__bf16>(kDsv4FP4Lut[b0 >> 4]   * sc);
                    sKV[kl][dl + 2] = static_cast<__bf16>(kDsv4FP4Lut[b1 & 0xFu] * sc);
                    sKV[kl][dl + 3] = static_cast<__bf16>(kDsv4FP4Lut[b1 >> 4]   * sc);
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f); sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f); sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kd = ks * 16 + lane_half * 8;
            dsv4_bf16x8_t af, bf;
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
    const bool valid_k = is_win ? (kl < k_cnt) : (s_cslot[kl] >= 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sS[lane_half * 8 + i][kl] = valid_k ? s_acc[i] : -1e30f;
    }
    __syncthreads();

    // 2. Local softmax across 64 keys
    for (int r = wid; r < 16; r += 4) {
        float v0 = sS[r][lane];
        float v1 = sS[r][lane + 32];
        float mx = wave_reduce_max(fmaxf(v0, v1));
        float e0 = (v0 > -1e29f) ? __expf(v0 - mx) : 0.0f;
        float e1 = (v1 > -1e29f) ? __expf(v1 - mx) : 0.0f;
        float ls = wave_reduce_sum(e0 + e1);
        sP[r][lane]      = static_cast<__bf16>(e0);
        sP[r][lane + 32] = static_cast<__bf16>(e1);
        if (lane == 0) { s_m[r] = mx; s_l[r] = ls; }
    }
    __syncthreads();

    // 3. O = P[16, 64] @ K[64, 512] -> write directly to partial (no o_acc[8] live simultaneously -> low VGPR!)
    for (int dq = 0; dq < 8; ++dq) {
        const int d_base = dq * 64;
        for (int idx = tid; idx < 1024; idx += 128) {
            const int kl = idx >> 4;
            const int dl = (idx & 15) << 2;
            if (is_win) {
                if (kl < k_cnt) {
                    const int wp = w_start + sp * 64 + kl;
                    const int slot = w_mask ? (wp & w_mask) : (wp % win_size);
                    const float sc = ue8m0_to_f32(win_scale[static_cast<int64_t>(slot) * 16 + ((d_base + dl) >> 5)]);
                    const uint32_t k4 = *reinterpret_cast<const uint32_t*>(win_fp8 + static_cast<int64_t>(slot) * 512 + d_base + dl);
                    float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                    float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                    sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * sc);
                    sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * sc);
                    sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * sc);
                    sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * sc);
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f); sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f); sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            } else {
                const int32_t cs = s_cslot[kl];
                if (cs >= 0) {
                    const float sc = fp8_e4m3fn_to_f32(comp_scale[static_cast<int64_t>(cs) * 32 + ((d_base + dl) >> 4)]);
                    const uint8_t* kp = comp_fp4 + static_cast<int64_t>(cs) * 256 + ((d_base + dl) >> 1);
                    const uint8_t b0 = kp[0], b1 = kp[1];
                    sKV[dl + 0][kl] = static_cast<__bf16>(kDsv4FP4Lut[b0 & 0xFu] * sc);
                    sKV[dl + 1][kl] = static_cast<__bf16>(kDsv4FP4Lut[b0 >> 4]   * sc);
                    sKV[dl + 2][kl] = static_cast<__bf16>(kDsv4FP4Lut[b1 & 0xFu] * sc);
                    sKV[dl + 3][kl] = static_cast<__bf16>(kDsv4FP4Lut[b1 >> 4]   * sc);
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f); sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f); sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
        }
        __syncthreads();

        dsv4_fp32x8_t o_tile = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16 + lane_half * 8;
            dsv4_bf16x8_t af, bf;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                af[i] = sP[lane_row][kk + i];
                bf[i] = sKV[wid * 16 + lane_row][kk + i];
            }
#if defined(__gfx1201__) || defined(__GFX12__)
            o_tile = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, o_tile);
#endif
        }
        const int d = d_base + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            partial[(static_cast<int64_t>(h0 + r) * num_splits + sp) * 514 + d] = o_tile[i];
        }
        __syncthreads();
    }

    if (tid < 16) {
        float* pb = partial + (static_cast<int64_t>(h0 + tid) * num_splits + sp) * 514;
        pb[512] = s_m[tid];
        pb[513] = s_l[tid];
    }
}

__global__ __launch_bounds__(256)
void dsv4_csa2_sparse_attn_splitk_reduce_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ attn_sink,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    float* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos_ptr,
    int local_h, int num_splits) {
    const int h   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> dims (2*tid, 2*tid+1)
    if (h >= local_h) return;

    const int d0 = tid * 2;
    const int d1 = d0 + 1;
    const float* base = partial + static_cast<int64_t>(h) * num_splits * 514;

    float gm = attn_sink[h];
    for (int sp = 0; sp < num_splits; ++sp) {
        if (base[sp * 514 + 513] > 0.0f) gm = fmaxf(gm, base[sp * 514 + 512]);
    }
    float gl = __expf(attn_sink[h] - gm);
    float o0 = 0.0f, o1 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* pb = base + sp * 514;
        const float sl = pb[513];
        if (sl > 0.0f) {
            const float sc = __expf(pb[512] - gm);
            gl = fmaf(sl, sc, gl);
            o0 = fmaf(pb[d0], sc, o0);
            o1 = fmaf(pb[d1], sc, o1);
        }
    }
    const float inv_l = 1.0f / fmaxf(gl, 1e-20f);
    o0 *= inv_l;
    o1 *= inv_l;

    if (d0 >= 448 && cos_tbl != nullptr) {
        const int pos  = d_pos_ptr ? d_pos_ptr[0] : start_pos;
        const int pair = (d0 - 448) >> 1;
        const float c  =  cos_tbl[static_cast<int64_t>(pos) * 32 + pair];
        const float s  = -sin_tbl[static_cast<int64_t>(pos) * 32 + pair];
        const float r0 = o0 * c - o1 * s;
        const float r1 = o0 * s + o1 * c;
        o0 = r0; o1 = r1;
    }
    float* dst = out + static_cast<int64_t>(h) * 512;
    dst[d0] = o0;
    dst[d1] = o1;
}

// ============================================================================
// 16. Grouped LoRA Output Projection wo_a (BF16 & FP8-b32)
// ============================================================================

__global__ void dsv4_grouped_wo_a_bf16_kernel(const float* __restrict__ o,
                                              const uint16_t* __restrict__ wo_a,
                                              float* __restrict__ out,
                                              int T, int n_groups, int o_lora_rank, int group_in) {
    // 1 Wave32 per output row (g, r), grid = (o_lora_rank, n_groups, T) or batched
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int g = blockIdx.y;
    int t = blockIdx.z;
    int lane = threadIdx.x & 31;
    if (r >= o_lora_rank || g >= n_groups || t >= T) return;

    const float* o_row = o + (static_cast<int64_t>(t) * n_groups + g) * group_in;
    const uint16_t* w_row = wo_a + (static_cast<int64_t>(g) * o_lora_rank + r) * group_in;

    float acc = 0.0f;
    for (int k = lane; k < group_in; k += 32) {
        acc += o_row[k] * bf16_to_f32(w_row[k]);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        out[(static_cast<int64_t>(t) * n_groups + g) * o_lora_rank + r] = acc;
    }
}
__global__ void dsv4_grouped_wo_a_fp8_kernel(const float* __restrict__ o,
                                             const uint8_t* __restrict__ wo_a_fp8,
                                             const uint8_t* __restrict__ wo_a_scale,
                                             float* __restrict__ out,
                                             int T, int n_groups, int o_lora_rank, int group_in) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int g = blockIdx.y;
    int t = blockIdx.z;
    int lane = threadIdx.x & 31;
    if (r >= o_lora_rank || g >= n_groups || t >= T) return;

    int global_row = g * o_lora_rank + r;
    int row_blk = global_row >> 5;
    int k_blks  = group_in >> 5;

    const float* o_row = o + (static_cast<int64_t>(t) * n_groups + g) * group_in;
    const uint8_t* w_row = wo_a_fp8 + static_cast<int64_t>(global_row) * group_in;
    const uint8_t* s_row = wo_a_scale + static_cast<int64_t>(row_blk) * k_blks;

    float acc = 0.0f;
    for (int kb = 0; kb < k_blks; ++kb) {
        float sc = ue8m0_to_f32(s_row[kb]);
        int k = (kb << 5) + lane;
        acc += o_row[k] * (fp8_e4m3fn_to_f32(w_row[k]) * sc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        out[(static_cast<int64_t>(t) * n_groups + g) * o_lora_rank + r] = acc;
    }
}

// Fast transpose [T, n_groups, group_in] -> [n_groups, T, group_in] for batched INT8 WMMA wo_a prefill
__global__ __launch_bounds__(256)
void dsv4_wo_a_gather_group_kernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   int T, int n_groups, int group_in) {
    int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int group_in4 = group_in >> 2;
    int64_t total4 = static_cast<int64_t>(T) * n_groups * group_in4;
    if (idx4 >= total4) return;
    int k4 = static_cast<int>(idx4 % group_in4);
    int64_t rem = idx4 / group_in4;
    int g = static_cast<int>(rem % n_groups);
    int t = static_cast<int>(rem / n_groups);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    d4[(static_cast<int64_t>(g) * T + t) * group_in4 + k4] = s4[idx4];
}

// Fast 64-CU Vectorized Router Gate: Stage 1 (96 blocks x 4 waves, float4) + Stage 2 (Top-K)
__global__ __launch_bounds__(128)
void dsv4_router_dots_kernel(const float* __restrict__ x,
                             const void* __restrict__ w,
                             bool w_is_fp32,
                             float* __restrict__ scores_out,
                             int T, int H, int n_experts,
                             float inv_temp, int score_func_id) {
    int e = blockIdx.x * 4 + (threadIdx.x >> 5);
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (e >= n_experts || t >= T) return;

    const float* x_t = x + static_cast<int64_t>(t) * H;
    float dot = 0.0f;
    if (w_is_fp32 && ((H & 3) == 0)) {
        const float4* x4 = reinterpret_cast<const float4*>(x_t);
        const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(w) + static_cast<int64_t>(e) * H);
        int H4 = H >> 2;
        for (int k = lane; k < H4; k += 32) {
            float4 xv = x4[k];
            float4 wv = w4[k];
            dot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else if (w_is_fp32) {
        const float* wr = static_cast<const float*>(w) + static_cast<int64_t>(e) * H;
        for (int k = lane; k < H; k += 32) dot += x_t[k] * wr[k];
    } else {
        const uint16_t* wr = static_cast<const uint16_t*>(w) + static_cast<int64_t>(e) * H;
        for (int k = lane; k < H; k += 32) dot += x_t[k] * bf16_to_f32(wr[k]);
    }
    dot = wave_reduce_sum(dot) * inv_temp;
    if (lane == 0) {
        float sc;
        if (score_func_id == 0) {
            float sp = (dot > 20.0f) ? dot : log1pf(expf(dot));
            sc = sqrtf(fmaxf(sp, 0.0f));
        } else if (score_func_id == 1) {
            sc = 1.0f / (1.0f + expf(-dot));
        } else {
            sc = dot;
        }
        scores_out[static_cast<int64_t>(t) * n_experts + e] = sc;
    }
}

__global__ __launch_bounds__(256)
void dsv4_router_topk_kernel(const float* __restrict__ scores_in,
                             const float* __restrict__ bias,
                             int32_t* __restrict__ topk_ids,
                             float* __restrict__ topk_weights,
                             int T, int n_experts, int topk,
                             float route_scale, int score_func_id) {
    __shared__ float s_scores[512];
    __shared__ float s_sel[512];
    int t = blockIdx.x;
    if (t >= T) return;

    const float* sc_t = scores_in + static_cast<int64_t>(t) * n_experts;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        s_scores[e] = sc_t[e];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (score_func_id == 2) {
            float mx = -1e38f;
            for (int e = 0; e < n_experts; ++e) mx = fmaxf(mx, s_scores[e]);
            float sm = 0.0f;
            for (int e = 0; e < n_experts; ++e) { s_scores[e] = expf(s_scores[e] - mx); sm += s_scores[e]; }
            float inv = 1.0f / sm;
            for (int e = 0; e < n_experts; ++e) s_scores[e] *= inv;
        }
        for (int e = 0; e < n_experts; ++e) {
            s_sel[e] = s_scores[e] + (bias ? bias[e] : 0.0f);
        }
        int32_t* ids_t = topk_ids + static_cast<int64_t>(t) * topk;
        float*   w_t   = topk_weights + static_cast<int64_t>(t) * topk;
        float w_sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int best_e = 0;
            float best_v = -1e38f;
            for (int e = 0; e < n_experts; ++e) {
                if (s_sel[e] > best_v) {
                    best_v = s_sel[e];
                    best_e = e;
                }
            }
            s_sel[best_e] = -1e38f;
            ids_t[k] = best_e;
            float raw_w = s_scores[best_e];
            w_t[k] = raw_w;
            w_sum += raw_w;
        }
        float scale = (topk > 1) ? (route_scale / (w_sum + 1e-20f)) : route_scale;
        for (int k = 0; k < topk; ++k) w_t[k] *= scale;
    }
}

// ============================================================================
// 17. Router Gate (see Split-K dsv4_router_gate_split_kernel below)
// ============================================================================

// ============================================================================
// 18. Clamped SwiGLU
// ============================================================================

__global__ void dsv4_swiglu_clamp_kernel(const float* __restrict__ gate,
                                         const float* __restrict__ up,
                                         float* __restrict__ out,
                                         int64_t n, float limit) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    float sg = g / (1.0f + expf(-g));
    out[i] = sg * u;
}

// ============================================================================
// 19. Native Block-32x32 FP8 (E4M3 + UE8M0) MatMul (exact reference)
// ============================================================================

__global__ void dsv4_fp8_b32_matmul_kernel(const float* __restrict__ x,
                                           const uint8_t* __restrict__ w_fp8,
                                           const uint8_t* __restrict__ w_scale,
                                           float* __restrict__ out,
                                           int M, int N, int K, bool fp8_act_quant) {
    // 4 waves per block -> 4 output rows per block, 1 Wave32 per row!
    int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (n >= N || m >= M) return;

    int k_blks = K >> 5;
    int n_blk  = n >> 5;
    const float* x_row   = x + static_cast<int64_t>(m) * K;
    const uint8_t* w_row = w_fp8 + static_cast<int64_t>(n) * K;
    const uint8_t* s_row = w_scale + static_cast<int64_t>(n_blk) * k_blks;

    float acc = 0.0f;
    for (int kb = 0; kb < k_blks; ++kb) {
        int k = (kb << 5) + lane;
        float xv = x_row[k];
        if (fp8_act_quant) {
            float amax = fmaxf(wave_reduce_max(fabsf(xv)), 1e-4f);
            uint8_t asc_u8 = f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
            float asc = ue8m0_to_f32(asc_u8);
            float inv_a = (asc > 0.0f) ? (1.0f / asc) : 0.0f;
            xv = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(fminf(fmaxf(xv * inv_a, -448.0f), 448.0f))) * asc;
        }
        float wsc = ue8m0_to_f32(s_row[kb]);
        float wv  = fp8_e4m3fn_to_f32(w_row[k]) * wsc;
        acc += xv * wv;
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) out[static_cast<int64_t>(m) * N + n] = acc;
}

// ============================================================================
// 20. Native 1x32 FP4 (E2M1x2 + UE8M0) MoE Forward with SwiGLU-Clamp
// ============================================================================

__global__ void dsv4_fp4_b32_moe_gate_up_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ w1_s_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ w3_s_ptrs,
    float* __restrict__ mid,
    int T, int K_top, int H, int I,
    int expert_start, int n_local_experts, float swiglu_limit) {

    // Grid: (ceil(I/4), K_top, T), Block: 128 threads (4 waves -> 4 intermediate rows)
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int ki  = blockIdx.y;
    int t   = blockIdx.z;
    int lane = threadIdx.x & 31;
    if (row >= I || ki >= K_top || t >= T) return;

    int32_t eid = topk_ids[t * K_top + ki];
    int local_e = eid - expert_start;
    if (local_e < 0 || local_e >= n_local_experts) return;

    const uint8_t* w1   = w1_ptrs[local_e];
    const uint8_t* w1_s = w1_s_ptrs[local_e];
    const uint8_t* w3   = w3_ptrs[local_e];
    const uint8_t* w3_s = w3_s_ptrs[local_e];
    if (!w1 || !w3) return;

    const int k_blks = H >> 5;
    const float* x_t = x + static_cast<int64_t>(t) * H;
    const uint8_t* r1   = w1   + static_cast<int64_t>(row) * (H >> 1);
    const uint8_t* r1_s = w1_s + static_cast<int64_t>(row) * k_blks;
    const uint8_t* r3   = w3   + static_cast<int64_t>(row) * (H >> 1);
    const uint8_t* r3_s = w3_s + static_cast<int64_t>(row) * k_blks;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int kb = 0; kb < k_blks; ++kb) {
        float sc1 = ue8m0_to_f32(r1_s[kb]);
        float sc3 = ue8m0_to_f32(r3_s[kb]);
        int k = (kb << 5) + lane;
        int byte_idx = k >> 1;
        bool hi = (lane & 1) != 0;
        uint8_t b1 = r1[byte_idx];
        uint8_t b3 = r3[byte_idx];
        float v1 = fp4_e2m1_to_f32(hi ? (b1 >> 4) : (b1 & 0xFu)) * sc1;
        float v3 = fp4_e2m1_to_f32(hi ? (b3 >> 4) : (b3 & 0xFu)) * sc3;
        float xv = x_t[k];
        g_acc += xv * v1;
        u_acc += xv * v3;
    }
    g_acc = wave_reduce_sum(g_acc);
    u_acc = wave_reduce_sum(u_acc);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            g_acc = fminf(g_acc, swiglu_limit);
            u_acc = fminf(fmaxf(u_acc, -swiglu_limit), swiglu_limit);
        }
        float act = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
        mid[(static_cast<int64_t>(t) * K_top + ki) * I + row] = act * topk_weights[t * K_top + ki];
    }
}

__global__ void dsv4_fp4_b32_moe_down_kernel(
    const float* __restrict__ mid,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ w2_s_ptrs,
    float* __restrict__ out,
    int T, int K_top, int H, int I,
    int expert_start, int n_local_experts) {

    // Grid: (ceil(H/4), T), Block: 128 threads (4 waves -> 4 output hidden dims)
    int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (h >= H || t >= T) return;

    const int i_blks = I >> 5;
    float total = 0.0f;

    for (int ki = 0; ki < K_top; ++ki) {
        int32_t eid = topk_ids[t * K_top + ki];
        int local_e = eid - expert_start;
        if (local_e < 0 || local_e >= n_local_experts) continue;
        const uint8_t* w2   = w2_ptrs[local_e];
        const uint8_t* w2_s = w2_s_ptrs[local_e];
        if (!w2) continue;

        const float* m_row = mid + (static_cast<int64_t>(t) * K_top + ki) * I;
        const uint8_t* r2   = w2   + static_cast<int64_t>(h) * (I >> 1);
        const uint8_t* r2_s = w2_s + static_cast<int64_t>(h) * i_blks;

        for (int ib = 0; ib < i_blks; ++ib) {
            float sc = ue8m0_to_f32(r2_s[ib]);
            int col = (ib << 5) + lane;
            uint8_t b = r2[col >> 1];
            float v = fp4_e2m1_to_f32((lane & 1) ? (b >> 4) : (b & 0xFu)) * sc;
            total += m_row[col] * v;
        }
    }
    total = wave_reduce_sum(total);
    if (lane == 0) {
        out[static_cast<int64_t>(t) * H + h] = total;
    }
}

} // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

void launch_dsv4_embed_repeat_hc(const void* d_embed_w, Codec embed_codec, uint32_t embed_seed,
                                 const int32_t* d_tokens, float* d_hc_streams, float* d_pre_mix,
                                 int T, int H, int hc_mult, hipStream_t stream) {
    if (T <= 0) return;
    if (is_ft_codec(embed_codec)) {
        launch_ft_embed_lookup(d_tokens, d_embed_w, embed_codec, 129280, d_hc_streams, T, H, embed_seed, stream);
        if (T == 1) {
            hipLaunchKernelGGL(dsv4_repeat_hc_from_fp32_kernel, dim3(1), dim3(256), 0, stream,
                               d_hc_streams, d_hc_streams, d_pre_mix, 1, H, hc_mult);
        } else {
            throw std::runtime_error("FT embed with T>1 requires temporary buffer");
        }
        return;
    }
    hipLaunchKernelGGL(dsv4_embed_bf16_repeat_hc_kernel, dim3(T), dim3(256), 0, stream,
                       static_cast<const uint16_t*>(d_embed_w), d_tokens, d_hc_streams, d_pre_mix, T, H, hc_mult);
}

void launch_dsv4_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                         int T, int D, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(dsv4_rmsnorm_kernel, dim3(T), dim3(256), 0, stream, d_x, d_w, d_out, T, D, eps);
}

void launch_dsv4_hc_mixes_sinkhorn(const float* d_x_streams, const float* d_hc_fn,
                                   const float* d_hc_scale, const float* d_hc_base,
                                   float* d_pre, float* d_post, float* d_comb,
                                   int T, int H, int hc_mult, int sinkhorn_iters,
                                   float norm_eps, float hc_eps, hipStream_t stream) {
    if (T <= 0) return;
    const int hc_dim = hc_mult * H;
    const int mix_hc = (2 + hc_mult) * hc_mult;
    if ((hc_dim & 3) == 0 && mix_hc <= 32) {
        const int ksplit = (T <= 4) ? 4 : ((T <= 16) ? 2 : 1);
        static thread_local float* s_hc_part = nullptr;
        static thread_local size_t s_hc_cap  = 0;
        static thread_local int    s_hc_dev  = -1;
        int dev = 0;
        (void)hipGetDevice(&dev);
        size_t need = static_cast<size_t>(T) * (mix_hc + 1) * ksplit;
        if (dev != s_hc_dev || need > s_hc_cap) {
            if (s_hc_part) {
                (void)hipSetDevice(s_hc_dev >= 0 ? s_hc_dev : dev);
                (void)hipFree(s_hc_part);
                (void)hipSetDevice(dev);
            }
            s_hc_cap = std::max<size_t>(need, 4096);
            s_hc_dev = dev;
            if (hipMalloc(&s_hc_part, s_hc_cap * sizeof(float)) != hipSuccess) {
                throw std::runtime_error("hipMalloc failed for mHC split-K partials");
            }
        }
        hipLaunchKernelGGL(dsv4_hc_mixes_splitk_kernel, dim3(mix_hc * ksplit, T), dim3(256), 0, stream,
                           d_x_streams, d_hc_fn, s_hc_part, T, hc_dim, mix_hc, ksplit);
        hipLaunchKernelGGL(dsv4_hc_sinkhorn_finish_kernel, dim3(T), dim3(32), 0, stream,
                           s_hc_part, d_hc_scale, d_hc_base, d_pre, d_post, d_comb,
                           T, hc_dim, hc_mult, mix_hc, ksplit, sinkhorn_iters, norm_eps, hc_eps);
        return;
    }
    hipLaunchKernelGGL(dsv4_hc_mixes_sinkhorn_kernel, dim3(T), dim3(256), 0, stream,
                       d_x_streams, d_hc_fn, d_hc_scale, d_hc_base,
                       d_pre, d_post, d_comb, T, H, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
}

void launch_dsv4_hc_pre(const float* d_x_streams, const float* d_pre,
                        const float* d_norm_w, float* d_out,
                        int T, int H, int hc_mult, float norm_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(dsv4_hc_pre_kernel, dim3(T), dim3(256), 0, stream,
                       d_x_streams, d_pre, d_norm_w, d_out, T, H, hc_mult, norm_eps);
}

void launch_dsv4_hc_post(const float* d_sub, const float* d_res_streams,
                         const float* d_post, const float* d_comb,
                         float* d_out_streams,
                         int T, int H, int hc_mult, hipStream_t stream) {
    if (T <= 0) return;
    int total = T * H;
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(dsv4_hc_post_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_sub, d_res_streams, d_post, d_comb, d_out_streams, T, H, hc_mult);
}

void launch_dsv4_engram_gate_add(float* d_x_streams, const float* d_kv,
                                 const float* d_q_weight, const float* d_k_weight,
                                 int T, int H, int hc_mult, float norm_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(dsv4_engram_gate_add_kernel, dim3(hc_mult, T), dim3(256), 0, stream,
                       d_x_streams, d_kv, d_q_weight, d_k_weight, T, H, hc_mult, norm_eps);
}

void launch_dsv4_rope_partial(float* d_x, const float* d_cos, const float* d_sin,
                              int T, int n_heads, int head_dim, int rope_dim,
                              int start_pos, int pos_stride, bool inverse, hipStream_t stream,
                              const int32_t* d_pos_ptr, int pos_div) {
    if (T <= 0 || rope_dim <= 0) return;
    int total = T * n_heads * (rope_dim >> 1);
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(dsv4_rope_partial_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_x, d_cos, d_sin, T, n_heads, head_dim, rope_dim,
                       start_pos, pos_stride, inverse, d_pos_ptr, pos_div > 0 ? pos_div : 1);
}

void launch_dsv4_window_kv_pack(const float* d_kv_in,
                                Dsv4WindowKVCache& win_cache,
                                uint8_t* d_chunk_fp8, uint8_t* d_chunk_scale,
                                int T, int start_pos, hipStream_t stream,
                                const int32_t* d_pos_ptr) {
    if (T <= 0) return;
    int n_groups = win_cache.head_dim >> 5;
    hipLaunchKernelGGL(dsv4_window_kv_pack_kernel, dim3(n_groups, T), dim3(32), 0, stream,
                       d_kv_in, win_cache.d_fp8, win_cache.d_scale,
                       d_chunk_fp8, d_chunk_scale, T, start_pos, win_cache.window_size,
                       win_cache.head_dim, d_pos_ptr);
}

void launch_dsv4_window_kv_commit(const uint8_t* d_chunk_fp8, const uint8_t* d_chunk_scale,
                                  Dsv4WindowKVCache& win_cache,
                                  int T, int start_pos, hipStream_t stream) {
    if (T <= 0 || !d_chunk_fp8) return;
    int n_copy = (T < win_cache.window_size) ? T : win_cache.window_size;
    int blk_c = (win_cache.head_dim + 255) / 256;
    hipLaunchKernelGGL(dsv4_window_kv_commit_kernel, dim3(blk_c, n_copy), dim3(256), 0, stream,
                       d_chunk_fp8, d_chunk_scale, win_cache.d_fp8, win_cache.d_scale,
                       T, start_pos, win_cache.window_size, win_cache.head_dim);
}

void launch_dsv4_compressor_ratio2(const float* d_kv_raw, const float* d_score_raw,
                                   const float* d_norm_w,
                                   float* d_kv_state, float* d_score_state,
                                   float* d_latent_out,
                                   int T, int start_pos, int head_dim, float norm_eps,
                                   hipStream_t stream,
                                   const int32_t* d_pos_ptr, int graph_parity) {
    if (T <= 0) return;
    if (d_pos_ptr != nullptr && T == 1 && graph_parity >= 0) {
        if (graph_parity == 1) {
            hipLaunchKernelGGL(dsv4_compressor_ratio2_odd_m1_kernel, dim3(1), dim3(256), 0, stream,
                               d_kv_raw, d_score_raw, d_norm_w, d_kv_state, d_score_state,
                               d_latent_out, head_dim, norm_eps);
        } else {
            int blocks = (head_dim + 255) / 256;
            hipLaunchKernelGGL(dsv4_compressor_save_tail_kernel, dim3(blocks), dim3(256), 0, stream,
                               d_kv_raw, d_score_raw, d_kv_state, d_score_state, 0, head_dim);
        }
        return;
    }
    int n_new = (start_pos + T) / 2 - start_pos / 2;
    if (n_new > 0) {
        hipLaunchKernelGGL(dsv4_compressor_ratio2_kernel, dim3(n_new), dim3(256), 0, stream,
                           d_kv_raw, d_score_raw, d_norm_w, d_kv_state, d_score_state,
                           d_latent_out, T, start_pos, head_dim, norm_eps);
    }
    if (((start_pos + T) & 1) != 0) {
        int blocks = (head_dim + 255) / 256;
        hipLaunchKernelGGL(dsv4_compressor_save_tail_kernel, dim3(blocks), dim3(256), 0, stream,
                           d_kv_raw, d_score_raw, d_kv_state, d_score_state, T - 1, head_dim);
    }
}

void launch_dsv4_compress_kv_pack(const float* d_latent_roped,
                                  Dsv4CompressKVCache& comp_cache,
                                  int n_new, int start_comp_idx, hipStream_t stream,
                                  const int32_t* d_pos_ptr, int ratio) {
    if (n_new <= 0) return;
    int n_groups = comp_cache.head_dim >> 4;
    hipLaunchKernelGGL(dsv4_compress_kv_pack_kernel, dim3(1, n_new), dim3(n_groups), 0, stream,
                       d_latent_roped, comp_cache.d_fp4, comp_cache.d_scale,
                       n_new, start_comp_idx, comp_cache.head_dim, d_pos_ptr, ratio > 0 ? ratio : 1);
}

void launch_dsv4_indexer_k_pack(const float* d_k_roped,
                                Dsv4IndexerKCache& ix_cache,
                                int n_new, int start_comp_idx, hipStream_t stream,
                                const int32_t* d_pos_ptr, int ratio) {
    if (n_new <= 0) return;
    int n_groups = ix_cache.head_dim >> 5;
    hipLaunchKernelGGL(dsv4_indexer_k_pack_kernel, dim3(1, n_new), dim3(n_groups), 0, stream,
                       d_k_roped, ix_cache.d_fp4, ix_cache.d_scale,
                       n_new, start_comp_idx, ix_cache.head_dim, d_pos_ptr, ratio > 0 ? ratio : 1);
}

void launch_dsv4_fp4_act_quant_inplace(float* d_x, int rows, int D, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(dsv4_fp4_act_quant_inplace_kernel, dim3(D >> 5, rows), dim3(32), 0, stream, d_x, rows, D);
}

void launch_dsv4_fp8_act_quant_inplace(float* d_x, int rows, int D, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(dsv4_fp8_act_quant_inplace_kernel, dim3(D >> 5, rows), dim3(32), 0, stream, d_x, rows, D);
}

void launch_dsv4_indexer_scores(const float* d_q, const float* d_weights,
                                const Dsv4IndexerKCache& k_cache,
                                float* d_scores,
                                int T, int local_heads, int head_dim,
                                int compress_len, float weight_scale, hipStream_t stream,
                                int score_stride, const int32_t* d_pos_ptr, int ratio) {
    const int stride = (score_stride > 0) ? score_stride : compress_len;
    if (T <= 0 || stride <= 0) return;
    if (head_dim == 128 && local_heads >= 16 && (local_heads & 15) == 0 && local_heads <= 64) {
        const int blocks_c = (stride + 63) / 64;
        if (T == 1) {
            hipLaunchKernelGGL(dsv4_indexer_scores_wmma_kernel<1>, dim3(blocks_c, 1), dim3(128), 0, stream,
                               d_q, d_weights, k_cache.d_fp4, k_cache.d_scale, d_scores,
                               T, local_heads, compress_len, stride, weight_scale, d_pos_ptr, ratio > 0 ? ratio : 1);
        } else {
            hipLaunchKernelGGL(dsv4_indexer_scores_wmma_kernel<8>, dim3(blocks_c, (T + 7) / 8), dim3(128), 0, stream,
                               d_q, d_weights, k_cache.d_fp4, k_cache.d_scale, d_scores,
                               T, local_heads, compress_len, stride, weight_scale, d_pos_ptr, ratio > 0 ? ratio : 1);
        }
        return;
    }
    int blocks_c = (stride + 3) / 4;
    hipLaunchKernelGGL(dsv4_indexer_scores_kernel, dim3(blocks_c, T), dim3(128), 0, stream,
                       d_q, d_weights, k_cache.d_fp4, k_cache.d_scale, d_scores,
                       T, local_heads, head_dim, compress_len, stride, weight_scale, d_pos_ptr, ratio > 0 ? ratio : 1);
}

void launch_dsv4_indexer_select(float* d_scores,
                                uint8_t* d_cand_mask,
                                int32_t* d_topk_idxs,
                                int T, int start_pos, int ratio, int compress_len,
                                int index_topk,
                                bool is_candidate_source, bool uses_candidates,
                                int candidate_topk_blocks, int candidate_block_size,
                                hipStream_t stream,
                                int score_stride, const int32_t* d_pos_ptr,
                                float* d_cand_blk_scratch) {
    const int stride = (score_stride > 0) ? score_stride : compress_len;
    if (T <= 0 || stride <= 0) return;

    // 1) Causal mask (and Level-2 candidate mask if uses_candidates)
    int blocks_c = (stride + 255) / 256;
    hipLaunchKernelGGL(dsv4_indexer_mask_kernel, dim3(blocks_c, T), dim3(256), 0, stream,
                       d_scores, d_cand_mask, T, start_pos, ratio, stride, uses_candidates, d_pos_ptr);

    // 2) Level-1 candidate block selection (layer 20)
    if (is_candidate_source && d_cand_mask != nullptr && candidate_block_size > 0) {
        int num_blocks = (stride + candidate_block_size - 1) / candidate_block_size;
        float* blk_buf = d_cand_blk_scratch;
        if (!blk_buf) {
            static thread_local float* s_blk_buf = nullptr;
            static thread_local size_t s_blk_cap = 0;
            size_t need = static_cast<size_t>(T) * num_blocks;
            if (need > s_blk_cap) {
                if (s_blk_buf) (void)hipFree(s_blk_buf);
                s_blk_cap = std::max<size_t>(need, 65536);
                if (hipMalloc(&s_blk_buf, s_blk_cap * sizeof(float)) != hipSuccess) {
                    throw std::runtime_error("hipMalloc failed for indexer candidate block scores");
                }
            }
            blk_buf = s_blk_buf;
        }
        hipLaunchKernelGGL(dsv4_select_candidates_kernel, dim3(T), dim3(256), 0, stream,
                           d_scores, d_cand_mask, blk_buf, T, start_pos, ratio, compress_len, stride,
                           candidate_topk_blocks, candidate_block_size, d_pos_ptr);
    }

    // 3) Top-K sorted ascending
    hipLaunchKernelGGL(dsv4_indexer_topk_kernel, dim3(T), dim3(256), 0, stream,
                       d_scores, d_topk_idxs, T, start_pos, ratio, compress_len, stride, index_topk, d_pos_ptr);
}

void launch_dsv4_csa2_sparse_attn(const float* d_q,
                                  const float* d_attn_sink,
                                  const Dsv4WindowKVCache& win_cache,
                                  const uint8_t* d_chunk_fp8,
                                  const uint8_t* d_chunk_scale,
                                  const Dsv4CompressKVCache* comp_cache,
                                  const int32_t* d_topk_idxs,
                                  int topk,
                                  const float* d_cos, const float* d_sin,
                                  float* d_out,
                                  int T, int start_pos, int local_h, int head_dim, int rope_dim,
                                  float softmax_scale, hipStream_t stream,
                                  int topk_stride,
                                  const int32_t* d_pos_ptr,
                                  float* d_split_scratch) {
    if (T <= 0) return;
    const int eff_stride = (topk_stride > 0) ? topk_stride : topk;
    const uint8_t* c_fp4 = comp_cache ? comp_cache->d_fp4 : nullptr;
    const uint8_t* c_sc  = comp_cache ? comp_cache->d_scale : nullptr;

    // Native gfx1201 BF16 WMMA CSA2 Sparse Attention (MQA 16x KV reuse!)
    if (head_dim == 512 && rope_dim == 64 && local_h >= 16 && (local_h & 15) == 0) {
        if (T == 1 && d_chunk_fp8 == nullptr && d_split_scratch != nullptr && topk <= 512) {
            const int num_splits = (c_fp4 != nullptr && d_topk_idxs != nullptr && topk > 0)
                                   ? (2 + (topk + 63) / 64) : 2;
            hipLaunchKernelGGL(dsv4_csa2_sparse_attn_splitk_wmma_kernel,
                               dim3(local_h / 16, num_splits), dim3(128), 0, stream,
                               d_q, win_cache.d_fp8, win_cache.d_scale, c_fp4, c_sc,
                               d_topk_idxs, topk, d_split_scratch,
                               start_pos, d_pos_ptr, win_cache.window_size, local_h, num_splits, softmax_scale);
            hipLaunchKernelGGL(dsv4_csa2_sparse_attn_splitk_reduce_kernel,
                               dim3(local_h), dim3(256), 0, stream,
                               d_split_scratch, d_attn_sink, d_cos, d_sin, d_out,
                               start_pos, d_pos_ptr, local_h, num_splits);
            return;
        }
        hipLaunchKernelGGL(dsv4_csa2_sparse_attn_wmma_kernel,
                           dim3(local_h / 16, T), dim3(128), 0, stream,
                           d_q, d_attn_sink, win_cache.d_fp8, win_cache.d_scale,
                           d_chunk_fp8, d_chunk_scale, c_fp4, c_sc, d_topk_idxs, topk, eff_stride,
                           d_cos, d_sin, d_out, T, start_pos, d_pos_ptr, win_cache.window_size,
                           local_h, softmax_scale);
        return;
    }

    hipLaunchKernelGGL(dsv4_csa2_sparse_attn_kernel, dim3(local_h, T), dim3(head_dim >> 1), 0, stream,
                       d_q, d_attn_sink, win_cache.d_fp8, win_cache.d_scale,
                       d_chunk_fp8, d_chunk_scale, c_fp4, c_sc, d_topk_idxs, topk, eff_stride,
                       d_cos, d_sin, d_out, T, start_pos, win_cache.window_size,
                       local_h, head_dim, rope_dim, softmax_scale);
}

void launch_dsv4_grouped_wo_a(const float* d_o,
                              const void* d_wo_a, const uint8_t* d_wo_a_scale, Codec codec,
                              uint32_t hadamard_seed, uint32_t flags,
                              float* d_out, float* d_x_rot_scratch,
                              int T, int n_local_groups, int o_lora_rank, int group_in,
                              hipStream_t stream) {
    if (T <= 0) return;
    if (is_ft_codec(codec)) {
        size_t group_bytes = matrix_payload_bytes(o_lora_rank, group_in, codec);
        const uint8_t* base = static_cast<const uint8_t*>(d_wo_a);
        bool two_sided = (flags & TENSOR_FLAG_FWHT_OUT) != 0;
        uint32_t g_seed = hadamard_seed;
        uint32_t out_seed = two_sided ? ft_out_seed(g_seed) : 0u;
        if (T == 1) {
            for (int g = 0; g < n_local_groups; ++g) {
                launch_roq_ft_linear(d_o + g * group_in, base + g * group_bytes, d_out + g * o_lora_rank,
                                     1, o_lora_rank, group_in, codec, stream, false, g_seed, out_seed);
            }
        } else {
            // Transpose [T, G, group_in] -> [G, T, group_in] and run batched INT8 WMMA (M=T) with strided output!
            static thread_local float* s_woa_buf = nullptr;
            static thread_local size_t s_woa_cap = 0;
            static thread_local int    s_woa_dev = -1;
            int dev = 0;
            (void)hipGetDevice(&dev);
            size_t need = static_cast<size_t>(T) * n_local_groups * group_in;
            if (dev != s_woa_dev || need > s_woa_cap) {
                if (s_woa_buf) {
                    (void)hipSetDevice(s_woa_dev >= 0 ? s_woa_dev : dev);
                    (void)hipFree(s_woa_buf);
                    (void)hipSetDevice(dev);
                }
                s_woa_cap = need;
                s_woa_dev = dev;
                if (hipMalloc(&s_woa_buf, s_woa_cap * sizeof(float)) != hipSuccess) {
                    throw std::runtime_error("hipMalloc failed for batched wo_a transpose");
                }
            }
            int64_t total4 = static_cast<int64_t>(T) * n_local_groups * (group_in >> 2);
            int blocks = static_cast<int>((total4 + 255) / 256);
            hipLaunchKernelGGL(dsv4_wo_a_gather_group_kernel, dim3(blocks), dim3(256), 0, stream,
                               d_o, s_woa_buf, T, n_local_groups, group_in);
            const int y_stride = n_local_groups * o_lora_rank;
            for (int g = 0; g < n_local_groups; ++g) {
                launch_roq_ft_linear(s_woa_buf + static_cast<int64_t>(g) * T * group_in,
                                     base + g * group_bytes,
                                     d_out + g * o_lora_rank,
                                     T, o_lora_rank, group_in, codec, stream, false, g_seed, out_seed,
                                     false, 0.0f, y_stride);
            }
        }
        return;
    }
    int blocks_r = (o_lora_rank + 3) / 4;
    if (d_wo_a_scale != nullptr) {
        hipLaunchKernelGGL(dsv4_grouped_wo_a_fp8_kernel, dim3(blocks_r, n_local_groups, T), dim3(128), 0, stream,
                           d_o, static_cast<const uint8_t*>(d_wo_a), d_wo_a_scale, d_out,
                           T, n_local_groups, o_lora_rank, group_in);
    } else {
        hipLaunchKernelGGL(dsv4_grouped_wo_a_bf16_kernel, dim3(blocks_r, n_local_groups, T), dim3(128), 0, stream,
                           d_o, static_cast<const uint16_t*>(d_wo_a), d_out,
                           T, n_local_groups, o_lora_rank, group_in);
    }
}

void launch_dsv4_router_gate(const float* d_x, const void* d_w, Codec w_codec,
                             const float* d_bias,
                             int32_t* d_topk_ids, float* d_topk_weights,
                             int T, int H, int n_experts, int topk,
                             float gate_temp, float route_scale, int score_func_id,
                             hipStream_t stream, float* d_rt_scores_scratch) {
    if (T <= 0) return;
    bool is_fp32 = (w_codec == Codec::FP32);
    float* rt_scores = d_rt_scores_scratch;
    if (!rt_scores) {
        static thread_local float* s_rt_scores = nullptr;
        static thread_local size_t s_rt_cap    = 0;
        static thread_local int    s_rt_dev    = -1;
        int dev = 0;
        (void)hipGetDevice(&dev);
        size_t need = static_cast<size_t>(T) * n_experts;
        if (dev != s_rt_dev || need > s_rt_cap) {
            if (s_rt_scores) {
                (void)hipSetDevice(s_rt_dev >= 0 ? s_rt_dev : dev);
                (void)hipFree(s_rt_scores);
                (void)hipSetDevice(dev);
            }
            s_rt_cap = std::max<size_t>(need, 8192);
            s_rt_dev = dev;
            if (hipMalloc(&s_rt_scores, s_rt_cap * sizeof(float)) != hipSuccess) {
                throw std::runtime_error("hipMalloc failed for router scores buffer");
            }
        }
        rt_scores = s_rt_scores;
    }
    int blocks_e = (n_experts + 3) / 4;
    hipLaunchKernelGGL(dsv4_router_dots_kernel, dim3(blocks_e, T), dim3(128), 0, stream,
                       d_x, d_w, is_fp32, rt_scores, T, H, n_experts, 1.0f / gate_temp, score_func_id);
    hipLaunchKernelGGL(dsv4_router_topk_kernel, dim3(T), dim3(256), 0, stream,
                       rt_scores, d_bias, d_topk_ids, d_topk_weights,
                       T, n_experts, topk, route_scale, score_func_id);
}

void launch_dsv4_swiglu_clamp(const float* d_gate, const float* d_up, float* d_out,
                              int64_t n, float limit, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(dsv4_swiglu_clamp_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_gate, d_up, d_out, n, limit);
}

void launch_dsv4_fp8_b32_matmul(const float* d_x,
                                const uint8_t* d_w_fp8, const uint8_t* d_w_scale,
                                float* d_out, int M, int N, int K,
                                bool fp8_act_quant, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    int blocks_n = (N + 3) / 4;
    hipLaunchKernelGGL(dsv4_fp8_b32_matmul_kernel, dim3(blocks_n, M), dim3(128), 0, stream,
                       d_x, d_w_fp8, d_w_scale, d_out, M, N, K, fp8_act_quant);
}

void launch_dsv4_fp4_b32_moe_forward(const float* d_x,
                                     const int32_t* d_topk_ids,
                                     const float* d_topk_weights,
                                     const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w1_s_ptrs,
                                     const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_w3_s_ptrs,
                                     const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_w2_s_ptrs,
                                     float* d_out, float* d_mid,
                                     int T, int K_top, int H, int I,
                                     int expert_start, int n_local_experts,
                                     float swiglu_limit, hipStream_t stream) {
    if (T <= 0) return;
    int blk_i = (I + 3) / 4;
    hipLaunchKernelGGL(dsv4_fp4_b32_moe_gate_up_kernel, dim3(blk_i, K_top, T), dim3(128), 0, stream,
                       d_x, d_topk_ids, d_topk_weights, d_w1_ptrs, d_w1_s_ptrs,
                       d_w3_ptrs, d_w3_s_ptrs, d_mid, T, K_top, H, I,
                       expert_start, n_local_experts, swiglu_limit);
    int blk_h = (H + 3) / 4;
    hipLaunchKernelGGL(dsv4_fp4_b32_moe_down_kernel, dim3(blk_h, T), dim3(128), 0, stream,
                       d_mid, d_topk_ids, d_w2_ptrs, d_w2_s_ptrs, d_out,
                       T, K_top, H, I, expert_start, n_local_experts);
}

namespace {

__global__ void dsv4_bf16_linear_kernel(const float* __restrict__ x,
                                        const uint16_t* __restrict__ w,
                                        float* __restrict__ out,
                                        int M, int N, int K, bool accumulate) {
    int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (n >= N || m >= M) return;
    const float* xr = x + static_cast<int64_t>(m) * K;
    const uint16_t* wr = w + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += xr[k] * bf16_to_f32(wr[k]);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        int64_t idx = static_cast<int64_t>(m) * N + n;
        out[idx] = accumulate ? (out[idx] + acc) : acc;
    }
}

__global__ void dsv4_fp32_linear_kernel(const float* __restrict__ x,
                                        const float* __restrict__ w,
                                        float* __restrict__ out,
                                        int M, int N, int K, bool accumulate) {
    int n = blockIdx.x * 4 + (threadIdx.x >> 5);
    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (n >= N || m >= M) return;
    const float* xr = x + static_cast<int64_t>(m) * K;
    const float* wr = w + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) acc += xr[k] * wr[k];
    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        int64_t idx = static_cast<int64_t>(m) * N + n;
        out[idx] = accumulate ? (out[idx] + acc) : acc;
    }
}

__global__ void dsv4_vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

} // namespace

void launch_dsv4_bf16_linear(const float* d_x, const uint16_t* d_w, float* d_out,
                             int M, int N, int K, bool accumulate, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(dsv4_bf16_linear_kernel, dim3((N + 3) / 4, M), dim3(128), 0, stream,
                       d_x, d_w, d_out, M, N, K, accumulate);
}

void launch_dsv4_fp32_linear(const float* d_x, const float* d_w, float* d_out,
                             int M, int N, int K, bool accumulate, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(dsv4_fp32_linear_kernel, dim3((N + 3) / 4, M), dim3(128), 0, stream,
                       d_x, d_w, d_out, M, N, K, accumulate);
}

void launch_dsv4_vec_add_inplace(float* d_dst, const float* d_src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(dsv4_vec_add_inplace_kernel, dim3(static_cast<int>((n + 255) / 256)), dim3(256), 0, stream,
                       d_dst, d_src, n);
}

void build_dsv4_rope_tables(int rope_dim, int max_seq_len, int original_seq_len,
                            float base_theta, float factor, float beta_fast, float beta_slow,
                            std::vector<float>& out_cos, std::vector<float>& out_sin) {
    int half = rope_dim / 2;
    std::vector<double> freqs(half);
    for (int i = 0; i < half; ++i) {
        freqs[i] = 1.0 / std::pow(static_cast<double>(base_theta), static_cast<double>(2 * i) / static_cast<double>(rope_dim));
    }
    if (original_seq_len > 0) {
        // Matches model.py:377-386 exactly!
        auto corrected_dim = [&](double rotations) -> double {
            return static_cast<double>(rope_dim) *
                   std::log(static_cast<double>(original_seq_len) / (rotations * 2.0 * M_PI)) /
                   (2.0 * std::log(static_cast<double>(base_theta)));
        };
        double low  = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
        double high = std::min(std::ceil(corrected_dim(beta_slow)), static_cast<double>(rope_dim - 1));
        double span = std::max(high - low, 1e-3);
        for (int i = 0; i < half; ++i) {
            double ramp = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
            double smooth = 1.0 - ramp;
            freqs[i] = (freqs[i] / static_cast<double>(factor)) * (1.0 - smooth) + freqs[i] * smooth;
        }
    }
    out_cos.resize(static_cast<size_t>(max_seq_len) * half);
    out_sin.resize(static_cast<size_t>(max_seq_len) * half);
    for (int pos = 0; pos < max_seq_len; ++pos) {
        for (int i = 0; i < half; ++i) {
            double ang = static_cast<double>(pos) * freqs[i];
            out_cos[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::cos(ang));
            out_sin[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

} // namespace roq
