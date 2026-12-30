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
//    hc_mult = 4, flat_dim = 4 * H (12288), hc_fn: [8, 12288] FP32
// ============================================================================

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

    // 1. Compute inv_rms over flat [12288] AND dot products with all 8 rows of hc_fn [8, 12288]
    //    Only 8 accumulators in VGPRs -> ZERO spill!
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

    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
        float x = flat[i];
        sq += x * x;
        d0 += x * f0[i]; d1 += x * f1[i]; d2 += x * f2[i]; d3 += x * f3[i];
        d4 += x * f4[i]; d5 += x * f5[i]; d6 += x * f6[i]; d7 += x * f7[i];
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

__global__ void hy4_ihc_post_add_kernel(float* __restrict__ hc_streams,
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
// 5. Final Hyper-Head Collapse + Final RMSNorm
// ============================================================================

__global__ void hy4_hc_head_norm_kernel(const float* __restrict__ hc_streams,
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

    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
        float x = flat[i];
        sq += x * x;
        d0 += x * f0[i]; d1 += x * f1[i]; d2 += x * f2[i]; d3 += x * f3[i];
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

__global__ void hy4_engram_gate_add_kernel(float* __restrict__ hc_streams,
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

    // 1. Unified RMSNorm(val) (no weight) -> val_rstd
    float v_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = v_row[d];
        v_sq += v * v;
    }
    float val_rstd = rsqrtf(hy4_block_sum(v_sq, smem) / static_cast<float>(H) + eps);

    // 2. Per-HC stream gate: dot(norm_key[hc](k[hc]), norm_query[hc](x[hc])) / sqrt(H)
    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
    for (int hc = 0; hc < hc_mult; ++hc) {
        const float* kh  = k_t + static_cast<int64_t>(hc) * H;
        const float* xh  = x_t + static_cast<int64_t>(hc) * H;
        const float* nkw = norm_key + static_cast<int64_t>(hc) * H;
        const float* nqw = norm_query + static_cast<int64_t>(hc) * H;

        float k_sq = 0.0f, q_sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float kv = kh[d];
            float qv = xh[d];
            k_sq += kv * kv;
            q_sq += qv * qv;
        }
        float k_rstd = rsqrtf(hy4_block_sum(k_sq, smem) / static_cast<float>(H) + eps);
        float q_rstd = rsqrtf(hy4_block_sum(q_sq, smem) / static_cast<float>(H) + eps);

        float dot = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float nk = kh[d] * k_rstd * nkw[d];
            float nq = xh[d] * q_rstd * nqw[d];
            dot += nk * nq;
        }
        float g = hy4_block_sum(dot, smem) * inv_sqrt_h;
        if (threadIdx.x == 0) {
            float sg = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            s_gate[hc] = hy4_sigmoid(sg * mag);
        }
        __syncthreads();
    }

    float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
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
// 11. Compressed Lightning Indexer Pooler (index_kpool = 4, FP32 Gated Softmax)
// ============================================================================

__global__ void hy4_indexer_pool_and_store_kernel(const float* __restrict__ tok_keys,
                                                  const float* __restrict__ w_val,
                                                  const float* __restrict__ w_gate,
                                                  const float* __restrict__ pos_bias,
                                                  const float* __restrict__ key_norm,
                                                  uint16_t* __restrict__ k_groups,
                                                  float* __restrict__ tail_keys,
                                                  int32_t* __restrict__ tail_pos3,
                                                  int T, int start_pos,
                                                  const int32_t* __restrict__ pos3,
                                                  const int32_t* __restrict__ pos_ptr,
                                                  int cap_groups, float rope_theta, float rms_eps,
                                                  int rope_delta) {
    // Single-block sequential over T tokens (T <= 2048; only triggers pooling every 4 tokens!)
    // blockDim.x = 128 (4 waves = 1 thread per head_dim channel d in 0..127 -> ZERO spills!)
    __shared__ float s_grp[4][128];
    __shared__ float s_pooled[128];
    __shared__ float smem[32];
    __shared__ int32_t s_p0[3];

    int d = threadIdx.x;
    if (d >= 128) return;

    int base_pos = (pos_ptr != nullptr) ? pos_ptr[0] : start_pos;
    int rope_base = (pos_ptr != nullptr) ? pos_ptr[1] : (start_pos + rope_delta);
    int tail_len = base_pos & 3; // 0..3

    // Load existing tail into shared memory
    for (int s = 0; s < tail_len; ++s) {
        s_grp[s][d] = tail_keys[s * 128 + d];
    }
    if (d < 3 && tail_len > 0) s_p0[d] = tail_pos3[d];
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        int cur_pos = base_pos + t;
        int slot = cur_pos & 3;
        s_grp[slot][d] = tok_keys[static_cast<int64_t>(t) * 128 + d];
        if (slot == 0 && d < 3) {
            if (pos3 != nullptr) s_p0[d] = pos3[d * T + t];
            else s_p0[d] = rope_base + t;
        }
        __syncthreads();

        if (slot == 3) {
            // Complete 4-token group g = cur_pos / 4! Pool in FP32!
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

                // RMSNorm across 128 channels
                float rstd = rsqrtf(hy4_block_sum(pooled * pooled, smem) * (1.0f / 128.0f) + rms_eps);
                s_pooled[d] = pooled * rstd * key_norm[d];
                __syncthreads();

                // Apply Interleaved MRoPE on trailing 64 channels [64..127] at group's 1st token position s_p0!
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

    // Save remaining tail (0..3 slots) back to cache
    int new_tail = (base_pos + T) & 3;
    for (int s = 0; s < new_tail; ++s) {
        tail_keys[s * 128 + d] = s_grp[s][d];
    }
    if (d < 3 && new_tail > 0) tail_pos3[d] = s_p0[d];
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
//     Supports BF16 and compact per-32 FP8-E4M3+UE8M0 weights!
// ============================================================================

// Per-head batched GEMV: Y[t, h, n] = sum_{k=0..K-1} X[t, h, k] * W[h, n, k]
// Optional gate: if gate != nullptr, Y[t, h, n] *= sigmoid(gate[t, h, n])
__global__ void hy4_batched_head_proj_bf16_kernel(const float* __restrict__ x,
                                                  const uint16_t* __restrict__ w,
                                                  const float* __restrict__ gate,
                                                  float* __restrict__ y,
                                                  int T, int H_loc, int N, int K) {
    // Grid: (ceil(N / 8), H_loc, T), Block: 256 (8 waves -> 1 wave per output row n!)
    int t = blockIdx.z;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (t >= T || h >= H_loc || n >= N) return;

    const float* x_ptr = x + (static_cast<int64_t>(t) * H_loc + h) * K;
    const uint16_t* w_ptr = w + (static_cast<int64_t>(h) * N + n) * K;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += x_ptr[k] * hy4_bf16_to_f32(w_ptr[k]);
    }
    acc = hy4_wave_sum(acc);
    if (lane == 0) {
        int64_t out_idx = (static_cast<int64_t>(t) * H_loc + h) * N + n;
        if (gate != nullptr) acc *= hy4_sigmoid(gate[out_idx]);
        y[out_idx] = acc;
    }
}

__global__ void hy4_batched_head_proj_fp8_kernel(const float* __restrict__ x,
                                                 const uint8_t* __restrict__ w_fp8,
                                                 const uint8_t* __restrict__ w_scale,
                                                 const float* __restrict__ gate,
                                                 float* __restrict__ y,
                                                 int T, int H_loc, int N, int K) {
    // K is a multiple of 32 (192 or 512): each lane handles 1 elem per 32-block -> exact 1 scale per 32!
    int t = blockIdx.z;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (t >= T || h >= H_loc || n >= N) return;

    int k_blks = K >> 5;
    const float* x_ptr = x + (static_cast<int64_t>(t) * H_loc + h) * K;
    const uint8_t* w_ptr = w_fp8 + (static_cast<int64_t>(h) * N + n) * K;
    const uint8_t* s_ptr = w_scale + (static_cast<int64_t>(h) * N + n) * k_blks;

    float acc = 0.0f;
    for (int kb = 0; kb < k_blks; ++kb) {
        float sc = hy4_ue8m0_to_f32(s_ptr[kb]);
        int k = (kb << 5) + lane;
        acc += x_ptr[k] * (hy4_fp8_e4m3fn_to_f32(w_ptr[k]) * sc);
    }
    acc = hy4_wave_sum(acc);
    if (lane == 0) {
        int64_t out_idx = (static_cast<int64_t>(t) * H_loc + h) * N + n;
        if (gate != nullptr) acc *= hy4_sigmoid(gate[out_idx]);
        y[out_idx] = acc;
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

__global__ void hy4_mla_split_reduce_kernel(const float* __restrict__ split_buf,
                                            const float* __restrict__ sinks,
                                            float* __restrict__ o_out,
                                            int H_loc, int split_k, int kv_lora_rank) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    if (h >= H_loc) return;

    float m_max = (sinks != nullptr) ? sinks[h] : -FLT_MAX;
    for (int s = 0; s < split_k; ++s) {
        float ms = split_buf[(static_cast<int64_t>(h) * split_k + s) * 514 + 512];
        m_max = fmaxf(m_max, ms);
    }
    float l_sum = (sinks != nullptr) ? expf(sinks[h] - m_max) : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float* sb = split_buf + (static_cast<int64_t>(h) * split_k + s) * 514;
        float ms = sb[512];
        float ls = sb[513];
        if (ls > 0.0f && ms > -1e30f) {
            float w = expf(ms - m_max);
            l_sum += ls * w;
            o0 += sb[tid]       * w;
            o1 += sb[tid + 256] * w;
        }
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    float* dst = o_out + static_cast<int64_t>(h) * kv_lora_rank;
    dst[tid]       = o0 * inv_l;
    dst[tid + 256] = o1 * inv_l;
}

// ============================================================================
// 15. LatentMoE Router (FP32 exact: sigmoid + bias -> global top-16 -> norm * scale)
// ============================================================================

__global__ void hy4_router_scores_kernel(const float* __restrict__ x,
                                         const void* __restrict__ w_gate,
                                         bool w_is_fp32,
                                         float* __restrict__ scores_out,
                                         int T, int H, int n_experts) {
    // Grid: (ceil(n_experts / 8), T), Block: 256 (8 waves -> 1 wave per expert!)
    int t = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 8 + wid;
    if (t >= T || e >= n_experts) return;

    const float* x_t = x + static_cast<int64_t>(t) * H;
    float acc = 0.0f;
    if (w_is_fp32) {
        const float* we = static_cast<const float*>(w_gate) + static_cast<int64_t>(e) * H;
        for (int i = lane; i < H; i += 32) acc += x_t[i] * we[i];
    } else {
        const uint16_t* we = static_cast<const uint16_t*>(w_gate) + static_cast<int64_t>(e) * H;
        for (int i = lane; i < H; i += 32) acc += x_t[i] * hy4_bf16_to_f32(we[i]);
    }
    acc = hy4_wave_sum(acc);
    if (lane == 0) {
        scores_out[static_cast<int64_t>(t) * n_experts + e] = hy4_sigmoid(acc);
    }
}

__global__ void hy4_router_topk16_kernel(const float* __restrict__ scores,
                                         const float* __restrict__ bias,
                                         int32_t* __restrict__ topk_ids,
                                         float* __restrict__ topk_weights,
                                         int T, int n_experts, int topk, float route_scale) {
    // 1 block (256 threads) per token t; exact selection of top-16 via 16 iterations of block-argmax over 512!
    __shared__ float s_choice[512];
    __shared__ float s_score[512];
    __shared__ float smem_v[32];
    __shared__ int   smem_i[32];
    __shared__ float s_sum;

    int t = blockIdx.x;
    if (t >= T) return;

    const float* sc = scores + static_cast<int64_t>(t) * n_experts;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        float s = sc[e];
        s_score[e]  = s;
        s_choice[e] = s + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    int32_t* out_id = topk_ids + static_cast<int64_t>(t) * topk;
    float*   out_w  = topk_weights + static_cast<int64_t>(t) * topk;
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nw   = blockDim.x >> 5;

    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float best_v = -FLT_MAX;
        int   best_i = 0;
        for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
            float c = s_choice[e];
            if (c > best_v || (c == best_v && e < best_i)) {
                best_v = c;
                best_i = e;
            }
        }
        // Wave argmax
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int   oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { smem_v[wid] = best_v; smem_i[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < nw) ? smem_v[lane] : -FLT_MAX;
            int   bi = (lane < nw) ? smem_i[lane] : 0;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int   oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                out_id[k] = bi;
                float w = s_score[bi];
                out_w[k] = w;
                s_sum += w;
                s_choice[bi] = -FLT_MAX;
            }
        }
        __syncthreads();
    }

    if (static_cast<int>(threadIdx.x) < topk) {
        float denom = s_sum + 1e-20f;
        out_w[threadIdx.x] = (out_w[threadIdx.x] / denom) * route_scale;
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
                        float rms_eps, float hc_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_ihc_pre_kernel, dim3(T), dim3(256), 0, stream,
                       d_hc_streams, d_hc_fn, d_hc_base, d_hc_scale, d_norm_w,
                       d_post_out, d_sub_in_out, T, H, hc_mult, hc_mag, rms_eps, hc_eps);
}

void launch_hy4_ihc_post_add(float* d_hc_streams, const float* d_sub_out,
                             const float* d_post, const float* d_post_norm_w,
                             int T, int H, int hc_mult, float rms_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_ihc_post_add_kernel, dim3(T), dim3(256), 0, stream,
                       d_hc_streams, d_sub_out, d_post, d_post_norm_w, T, H, hc_mult, rms_eps);
}

void launch_hy4_hc_head_norm(const float* d_hc_streams, const float* d_hc_fn,
                             const float* d_hc_base, const float* d_hc_scale,
                             const float* d_final_norm_w, float* d_out,
                             int T, int H, int hc_mult,
                             float rms_eps, float hc_eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(hy4_hc_head_norm_kernel, dim3(T), dim3(256), 0, stream,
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
    hipLaunchKernelGGL(hy4_engram_gate_add_kernel, dim3(T), dim3(256), 0, stream,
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
    hipLaunchKernelGGL(hy4_indexer_pool_and_store_kernel, dim3(1), dim3(128), 0, stream,
                       d_tok_keys, d_w_val, d_w_gate, d_pos_bias, d_key_norm,
                       cache.d_k_groups, cache.d_tail_keys, cache.d_tail_pos3,
                       T, start_pos, d_pos3, d_pos_ptr, cache.capacity_groups, rope_theta, rms_eps,
                       rope_delta);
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
        dim3 grid((max_g + 7) / 8, T);
        hipLaunchKernelGGL(hy4_indexer_scores_kernel, grid, dim3(256), 0, stream,
                           d_q_ix, d_head_w, cache.d_k_groups, d_scores_scratch,
                           T, start_pos, d_pos_ptr, n_heads, head_dim, max_groups_stride, w_scale);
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
    dim3 grid((kv_lora_rank + 7) / 8, local_heads, T);
    if (w_codec == Codec::BF16) {
        hipLaunchKernelGGL(hy4_batched_head_proj_bf16_kernel, grid, dim3(256), 0, stream,
                           d_q_nope, static_cast<const uint16_t*>(d_w_uk), nullptr,
                           d_q_abs, T, local_heads, kv_lora_rank, nope_dim);
    } else if (w_codec == Codec::ROQ_FP8M) {
        // Packed layout: [H_loc * kv_lora_rank * nope_dim] uint8 fp8 followed by [H_loc * kv_lora_rank * (nope_dim/32)] uint8 UE8M0
        const uint8_t* base = static_cast<const uint8_t*>(d_w_uk);
        const uint8_t* sc   = base + static_cast<size_t>(local_heads) * kv_lora_rank * nope_dim;
        hipLaunchKernelGGL(hy4_batched_head_proj_fp8_kernel, grid, dim3(256), 0, stream,
                           d_q_nope, base, sc, nullptr,
                           d_q_abs, T, local_heads, kv_lora_rank, nope_dim);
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
    dim3 grid((v_dim + 7) / 8, local_heads, T);
    if (w_codec == Codec::BF16) {
        hipLaunchKernelGGL(hy4_batched_head_proj_bf16_kernel, grid, dim3(256), 0, stream,
                           d_o_lat, static_cast<const uint16_t*>(d_w_uv), d_gate,
                           d_o_out, T, local_heads, v_dim, kv_lora_rank);
    } else if (w_codec == Codec::ROQ_FP8M) {
        const uint8_t* base = static_cast<const uint8_t*>(d_w_uv);
        const uint8_t* sc   = base + static_cast<size_t>(local_heads) * v_dim * kv_lora_rank;
        hipLaunchKernelGGL(hy4_batched_head_proj_fp8_kernel, grid, dim3(256), 0, stream,
                           d_o_lat, base, sc, d_gate,
                           d_o_out, T, local_heads, v_dim, kv_lora_rank);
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
                                  hipStream_t stream) {
    if (T <= 0 || local_h <= 0) return;
    bool is_dsa = (d_topk_tokens != nullptr);
    int split_k = 1;
    if (T == 1 && d_split_scratch != nullptr) {
        // Use Split-K=8 for high CU occupancy on T=1 decode (and always consistent in HIP Graph!)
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
        hipLaunchKernelGGL(hy4_mla_split_reduce_kernel, dim3(local_h), dim3(256), 0, stream,
                           d_split_scratch, d_sinks, d_o_lat, local_h, split_k, kv_lora_rank);
    }
}

void launch_hy4_router_topk16(const float* d_x, const void* d_w_gate, Codec w_codec,
                              const float* d_bias, float* d_scores_scratch,
                              int32_t* d_topk_ids, float* d_topk_weights,
                              int T, int H, int n_experts, int topk,
                              float route_scale, hipStream_t stream) {
    if (T <= 0) return;
    bool is_fp32 = (w_codec == Codec::FP32);
    dim3 grid((n_experts + 7) / 8, T);
    hipLaunchKernelGGL(hy4_router_scores_kernel, grid, dim3(256), 0, stream,
                       d_x, d_w_gate, is_fp32, d_scores_scratch, T, H, n_experts);
    hipLaunchKernelGGL(hy4_router_topk16_kernel, dim3(T), dim3(256), 0, stream,
                       d_scores_scratch, d_bias, d_topk_ids, d_topk_weights,
                       T, n_experts, topk, route_scale);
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

} // namespace roq
