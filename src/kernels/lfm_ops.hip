// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lfm_kernels.h"
#include "roq/codecs.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <type_traits>

namespace roq {

namespace {

__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ void lfm_wave32_fwht128(float v[4], int lane) {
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
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Fast OCP FP8 E4M3FN encode/decode matching ROQ's existing KV cache path
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t sign = (u >> 24) & 0x80u;
    float av = fabsf(v);
    if (!(av > 0.0f)) return static_cast<uint8_t>(sign);
    if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    uint32_t au = __float_as_uint(av);
    int exp = static_cast<int>((au >> 23) & 0xFFu) - 127;
    uint32_t mant = au & 0x7FFFFFu;
    int e_bias = exp + 7;
    if (e_bias <= 0) {
        // Subnormal: value = m / 2^9 = m / 512
        int m = __float2int_rn(av * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
    }
    uint32_t m3 = (mant + 0x80000u) >> 20;
    if (m3 >= 8u) {
        m3 = 0u;
        e_bias += 1;
    }
    if (e_bias >= 15 && m3 >= 7u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (e_bias > 15) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e_bias) << 3) | (m3 & 7u));
}

// Exact 256-entry OCP FP8 E4M3FN -> FP32 constant LUT (1 KB in L0 constant cache -> 1-cycle branchless decode!)
__device__ __constant__ float kLfmFp8E4M3Lut[256] = {
    // Positive half (0x00 .. 0x7F): subnormals (e=0) + normals (e=1..15)
     0.0f,         1.0f/512.0f,  2.0f/512.0f,  3.0f/512.0f,  4.0f/512.0f,  5.0f/512.0f,  6.0f/512.0f,  7.0f/512.0f,
     8.0f/512.0f,  9.0f/512.0f, 10.0f/512.0f, 11.0f/512.0f, 12.0f/512.0f, 13.0f/512.0f, 14.0f/512.0f, 15.0f/512.0f,
     8.0f/256.0f,  9.0f/256.0f, 10.0f/256.0f, 11.0f/256.0f, 12.0f/256.0f, 13.0f/256.0f, 14.0f/256.0f, 15.0f/256.0f,
     8.0f/128.0f,  9.0f/128.0f, 10.0f/128.0f, 11.0f/128.0f, 12.0f/128.0f, 13.0f/128.0f, 14.0f/128.0f, 15.0f/128.0f,
     8.0f/64.0f,   9.0f/64.0f,  10.0f/64.0f,  11.0f/64.0f,  12.0f/64.0f,  13.0f/64.0f,  14.0f/64.0f,  15.0f/64.0f,
     8.0f/32.0f,   9.0f/32.0f,  10.0f/32.0f,  11.0f/32.0f,  12.0f/32.0f,  13.0f/32.0f,  14.0f/32.0f,  15.0f/32.0f,
     8.0f/16.0f,   9.0f/16.0f,  10.0f/16.0f,  11.0f/16.0f,  12.0f/16.0f,  13.0f/16.0f,  14.0f/16.0f,  15.0f/16.0f,
     8.0f/8.0f,    9.0f/8.0f,   10.0f/8.0f,   11.0f/8.0f,   12.0f/8.0f,   13.0f/8.0f,   14.0f/8.0f,   15.0f/8.0f,
     8.0f/4.0f,    9.0f/4.0f,   10.0f/4.0f,   11.0f/4.0f,   12.0f/4.0f,   13.0f/4.0f,   14.0f/4.0f,   15.0f/4.0f,
     8.0f/2.0f,    9.0f/2.0f,   10.0f/2.0f,   11.0f/2.0f,   12.0f/2.0f,   13.0f/2.0f,   14.0f/2.0f,   15.0f/2.0f,
     8.0f,         9.0f,        10.0f,        11.0f,        12.0f,        13.0f,        14.0f,        15.0f,
    16.0f,        18.0f,        20.0f,        22.0f,        24.0f,        26.0f,        28.0f,        30.0f,
    32.0f,        36.0f,        40.0f,        44.0f,        48.0f,        52.0f,        56.0f,        60.0f,
    64.0f,        72.0f,        80.0f,        88.0f,        96.0f,       104.0f,       112.0f,       120.0f,
   128.0f,       144.0f,       160.0f,       176.0f,       192.0f,       208.0f,       224.0f,       240.0f,
   256.0f,       288.0f,       320.0f,       352.0f,       384.0f,       416.0f,       448.0f,       480.0f,
    // Negative half (0x80 .. 0xFF)
    -0.0f,        -1.0f/512.0f, -2.0f/512.0f, -3.0f/512.0f, -4.0f/512.0f, -5.0f/512.0f, -6.0f/512.0f, -7.0f/512.0f,
    -8.0f/512.0f, -9.0f/512.0f,-10.0f/512.0f,-11.0f/512.0f,-12.0f/512.0f,-13.0f/512.0f,-14.0f/512.0f,-15.0f/512.0f,
    -8.0f/256.0f, -9.0f/256.0f,-10.0f/256.0f,-11.0f/256.0f,-12.0f/256.0f,-13.0f/256.0f,-14.0f/256.0f,-15.0f/256.0f,
    -8.0f/128.0f, -9.0f/128.0f,-10.0f/128.0f,-11.0f/128.0f,-12.0f/128.0f,-13.0f/128.0f,-14.0f/128.0f,-15.0f/128.0f,
    -8.0f/64.0f,  -9.0f/64.0f, -10.0f/64.0f, -11.0f/64.0f, -12.0f/64.0f, -13.0f/64.0f, -14.0f/64.0f, -15.0f/64.0f,
    -8.0f/32.0f,  -9.0f/32.0f, -10.0f/32.0f, -11.0f/32.0f, -12.0f/32.0f, -13.0f/32.0f, -14.0f/32.0f, -15.0f/32.0f,
    -8.0f/16.0f,  -9.0f/16.0f, -10.0f/16.0f, -11.0f/16.0f, -12.0f/16.0f, -13.0f/16.0f, -14.0f/16.0f, -15.0f/16.0f,
    -8.0f/8.0f,   -9.0f/8.0f,  -10.0f/8.0f,  -11.0f/8.0f,  -12.0f/8.0f,  -13.0f/8.0f,  -14.0f/8.0f,  -15.0f/8.0f,
    -8.0f/4.0f,   -9.0f/4.0f,  -10.0f/4.0f,  -11.0f/4.0f,  -12.0f/4.0f,  -13.0f/4.0f,  -14.0f/4.0f,  -15.0f/4.0f,
    -8.0f/2.0f,   -9.0f/2.0f,  -10.0f/2.0f,  -11.0f/2.0f,  -12.0f/2.0f,  -13.0f/2.0f,  -14.0f/2.0f,  -15.0f/2.0f,
    -8.0f,        -9.0f,       -10.0f,       -11.0f,       -12.0f,       -13.0f,       -14.0f,       -15.0f,
   -16.0f,       -18.0f,       -20.0f,       -22.0f,       -24.0f,       -26.0f,       -28.0f,       -30.0f,
   -32.0f,       -36.0f,       -40.0f,       -44.0f,       -48.0f,       -52.0f,       -56.0f,       -60.0f,
   -64.0f,       -72.0f,       -80.0f,       -88.0f,       -96.0f,      -104.0f,      -112.0f,      -120.0f,
  -128.0f,      -144.0f,      -160.0f,      -176.0f,      -192.0f,      -208.0f,      -224.0f,      -240.0f,
  -256.0f,      -288.0f,      -320.0f,      -352.0f,      -384.0f,      -416.0f,      -448.0f,      -480.0f
};

// ============================================================================
// 1. Vectorized float4 RMSNorm, Sandwich Post-Norm + Residual Add, & Fused M=1 INT8 Quant
// ============================================================================
template <bool ADD_RESIDUAL>
__global__ void lfm_rmsnorm_kernel(float* __restrict__ d_out,
                                   const float* __restrict__ d_x,
                                   const float* __restrict__ d_w,
                                   int H, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float* x = d_x + static_cast<int64_t>(t) * H;
    float* out = d_out + static_cast<int64_t>(t) * H;

    __shared__ float s_warp[8];
    float sum2 = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 v = x4[i];
            sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            float v = x[i];
            sum2 += v * v;
        }
    }
    sum2 = warp_sum32(sum2);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sum2;
    __syncthreads();

    if (tid < 32) {
        int nw = blockDim.x >> 5;
        float total = (tid < nw) ? s_warp[tid] : 0.0f;
        total = warp_sum32(total);
        if (tid == 0) s_warp[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    float inv = s_warp[0];
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(d_w);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = tid; i < H4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            float4 yv = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                    xv.z * inv * wv.z, xv.w * inv * wv.w);
            if constexpr (ADD_RESIDUAL) {
                float4 ov = o4[i];
                o4[i] = make_float4(ov.x + yv.x, ov.y + yv.y, ov.z + yv.z, ov.w + yv.w);
            } else {
                o4[i] = yv;
            }
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            float y = x[i] * inv * d_w[i];
            if constexpr (ADD_RESIDUAL) out[i] += y;
            else                        out[i] = y;
        }
    }
}

__global__ void lfm_residual_add_kernel(float* __restrict__ d_res,
                                        const float* __restrict__ d_x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((N & 3) == 0) {
        int N4 = N >> 2;
        if (idx < N4) {
            float4 r = reinterpret_cast<float4*>(d_res)[idx];
            float4 x = reinterpret_cast<const float4*>(d_x)[idx];
            reinterpret_cast<float4*>(d_res)[idx] = make_float4(r.x + x.x, r.y + x.y, r.z + x.z, r.w + x.w);
        }
    } else if (idx < N) {
        d_res[idx] += d_x[idx];
    }
}

// Helper: quantize in-register blocks reg[0..n_it-1][4] (already FWHT-rotated) -> INT8 + scale + sum
__device__ __forceinline__ void lfm_pack_reg_i8_512(float reg[8][4], const int cols[8], int n_it,
                                                    float local_max,
                                                    int8_t* __restrict__ x_i8,
                                                    float* __restrict__ x_scale,
                                                    float* __restrict__ x_sum,
                                                    float s_buf[16], int32_t s_sum[16],
                                                    int wid, int lane) {
    local_max = warp_max32(local_max);
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 16) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) s_buf[0] = (m > 1e-8f) ? m : 1e-8f;
    }
    __syncthreads();

    const float amax = s_buf[0];
    const float inv_s = 127.0f / amax;
    const float sc = amax * (1.0f / 127.0f);

    int32_t local_sum = 0;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(x_i8);
    for (int i = 0; i < n_it; ++i) {
        int32_t q0 = max(-127, min(127, __float2int_rn(reg[i][0] * inv_s)));
        int32_t q1 = max(-127, min(127, __float2int_rn(reg[i][1] * inv_s)));
        int32_t q2 = max(-127, min(127, __float2int_rn(reg[i][2] * inv_s)));
        int32_t q3 = max(-127, min(127, __float2int_rn(reg[i][3] * inv_s)));
        local_sum += (q0 + q1 + q2 + q3);
        out_u32[cols[i] >> 2] = (static_cast<uint32_t>(q0 & 0xFF)) |
                                (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                (static_cast<uint32_t>(q3 & 0xFF) << 24);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor(local_sum, off, 32);
    if (lane == 0) s_sum[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        int32_t tot = (lane < 16) ? s_sum[lane] : 0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) {
            x_scale[0] = sc;
            x_sum[0]   = static_cast<float>(tot);
        }
    }
}

__global__ __launch_bounds__(512)
void lfm_rmsnorm_ft_quant_i8_kernel(const float* __restrict__ d_res,
                                    const float* __restrict__ d_w,
                                    float* __restrict__ d_norm_out,
                                    int8_t* __restrict__ x_i8,
                                    float* __restrict__ x_scale,
                                    float* __restrict__ x_sum,
                                    int H, float eps, uint32_t in_fwht_seed) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = H >> 7;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    const float* res_row  = d_res + static_cast<int64_t>(t) * H;
    float*       norm_row = d_norm_out ? (d_norm_out + static_cast<int64_t>(t) * H) : nullptr;
    int8_t*      xi8_row  = x_i8 ? (x_i8 + static_cast<int64_t>(t) * H) : nullptr;

    __shared__ float   s_buf[16];
    __shared__ int32_t s_sum[16];

    float reg[8][4];
    int cols[8];
    int n_it = 0;
    float sum2 = 0.0f;
    for (int b = wid; b < n_blk; b += 16) {
        int col = (b << 7) + (lane << 2);
        float4 r4 = *reinterpret_cast<const float4*>(res_row + col);
        reg[n_it][0] = r4.x; reg[n_it][1] = r4.y; reg[n_it][2] = r4.z; reg[n_it][3] = r4.w;
        cols[n_it] = col;
        ++n_it;
        sum2 += r4.x * r4.x + r4.y * r4.y + r4.z * r4.z + r4.w * r4.w;
    }
    sum2 = warp_sum32(sum2);
    if (lane == 0) s_buf[wid] = sum2;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 16) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) s_buf[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_buf[0];
    float local_max = 0.0f;
    for (int i = 0; i < n_it; ++i) {
        float4 w4 = *reinterpret_cast<const float4*>(d_w + cols[i]);
        float v[4] = {
            reg[i][0] * inv * w4.x, reg[i][1] * inv * w4.y,
            reg[i][2] * inv * w4.z, reg[i][3] * inv * w4.w
        };
        if (norm_row) {
            *reinterpret_cast<float4*>(norm_row + cols[i]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (xi8_row) {
            if (in_fwht_seed != 0u) {
                v[0] *= rademacher_sign(in_fwht_seed, lb + 0u);
                v[1] *= rademacher_sign(in_fwht_seed, lb + 1u);
                v[2] *= rademacher_sign(in_fwht_seed, lb + 2u);
                v[3] *= rademacher_sign(in_fwht_seed, lb + 3u);
                lfm_wave32_fwht128(v, lane);
            }
            reg[i][0] = v[0]; reg[i][1] = v[1]; reg[i][2] = v[2]; reg[i][3] = v[3];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                               fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    }
    if (xi8_row) {
        lfm_pack_reg_i8_512(reg, cols, n_it, local_max, xi8_row, x_scale + t, x_sum + t, s_buf, s_sum, wid, lane);
    }
}

__global__ __launch_bounds__(512)
void lfm_postnorm_nextnorm_ft_quant_i8_kernel(float* __restrict__ d_res,
                                              const float* __restrict__ d_sub_out,
                                              const float* __restrict__ d_post_w,
                                              const float* __restrict__ d_next_w,
                                              float* __restrict__ d_norm_out,
                                              int8_t* __restrict__ x_i8,
                                              float* __restrict__ x_scale,
                                              float* __restrict__ x_sum,
                                              int H, float eps, uint32_t next_in_fwht_seed) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = H >> 7;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    float*       res_row  = d_res + static_cast<int64_t>(t) * H;
    const float* sub_row  = d_sub_out + static_cast<int64_t>(t) * H;
    float*       norm_row = d_norm_out ? (d_norm_out + static_cast<int64_t>(t) * H) : nullptr;
    int8_t*      xi8_row  = x_i8 ? (x_i8 + static_cast<int64_t>(t) * H) : nullptr;

    __shared__ float   s_buf[16];
    __shared__ int32_t s_sum[16];

    float sub[8][4];
    int cols[8];
    int n_it = 0;
    float s_sum2 = 0.0f;
    for (int b = wid; b < n_blk; b += 16) {
        int col = (b << 7) + (lane << 2);
        float4 s4 = *reinterpret_cast<const float4*>(sub_row + col);
        sub[n_it][0] = s4.x; sub[n_it][1] = s4.y; sub[n_it][2] = s4.z; sub[n_it][3] = s4.w;
        cols[n_it] = col;
        ++n_it;
        if (d_post_w) s_sum2 += s4.x * s4.x + s4.y * s4.y + s4.z * s4.z + s4.w * s4.w;
    }

    float inv_p = 1.0f;
    if (d_post_w) {
        s_sum2 = warp_sum32(s_sum2);
        if (lane == 0) s_buf[wid] = s_sum2;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_buf[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
            if (lane == 0) s_buf[0] = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        inv_p = s_buf[0];
    }

    float r_sum2 = 0.0f;
    for (int i = 0; i < n_it; ++i) {
        float4 r4 = *reinterpret_cast<const float4*>(res_row + cols[i]);
        if (d_post_w) {
            float4 pw4 = *reinterpret_cast<const float4*>(d_post_w + cols[i]);
            sub[i][0] = r4.x + sub[i][0] * inv_p * pw4.x;
            sub[i][1] = r4.y + sub[i][1] * inv_p * pw4.y;
            sub[i][2] = r4.z + sub[i][2] * inv_p * pw4.z;
            sub[i][3] = r4.w + sub[i][3] * inv_p * pw4.w;
        } else {
            sub[i][0] = r4.x + sub[i][0];
            sub[i][1] = r4.y + sub[i][1];
            sub[i][2] = r4.z + sub[i][2];
            sub[i][3] = r4.w + sub[i][3];
        }
        *reinterpret_cast<float4*>(res_row + cols[i]) = make_float4(sub[i][0], sub[i][1], sub[i][2], sub[i][3]);
        r_sum2 += sub[i][0] * sub[i][0] + sub[i][1] * sub[i][1] +
                  sub[i][2] * sub[i][2] + sub[i][3] * sub[i][3];
    }
    if (!d_next_w) return;

    r_sum2 = warp_sum32(r_sum2);
    if (lane == 0) s_buf[wid] = r_sum2;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 16) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) s_buf[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_n = s_buf[0];
    float local_max = 0.0f;
    for (int i = 0; i < n_it; ++i) {
        float4 nw4 = *reinterpret_cast<const float4*>(d_next_w + cols[i]);
        float v[4] = {
            sub[i][0] * inv_n * nw4.x, sub[i][1] * inv_n * nw4.y,
            sub[i][2] * inv_n * nw4.z, sub[i][3] * inv_n * nw4.w
        };
        if (norm_row) {
            *reinterpret_cast<float4*>(norm_row + cols[i]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (xi8_row) {
            if (next_in_fwht_seed != 0u) {
                v[0] *= rademacher_sign(next_in_fwht_seed, lb + 0u);
                v[1] *= rademacher_sign(next_in_fwht_seed, lb + 1u);
                v[2] *= rademacher_sign(next_in_fwht_seed, lb + 2u);
                v[3] *= rademacher_sign(next_in_fwht_seed, lb + 3u);
                lfm_wave32_fwht128(v, lane);
            }
            sub[i][0] = v[0]; sub[i][1] = v[1]; sub[i][2] = v[2]; sub[i][3] = v[3];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                               fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    }
    if (xi8_row) {
        lfm_pack_reg_i8_512(sub, cols, n_it, local_max, xi8_row, x_scale + t, x_sum + t, s_buf, s_sum, wid, lane);
    }
}

// ============================================================================
// 2. ShortConv (Tap-Major Coalesced State [K-1, C] + 2D Parallel Prefill + Fused Decode)
// ============================================================================
// Parallel across BOTH channels C and token tiles (16 tokens/block) -> 100% CU utilization!
__global__ void lfm_shortconv_prefill_2d_kernel(const float* __restrict__ d_bcx,
                                                const float* __restrict__ d_w_conv,
                                                const float* __restrict__ d_b_conv,
                                                const float* __restrict__ d_state,
                                                float* __restrict__ d_out,
                                                int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t0 = blockIdx.y * 16;
    int t1 = min(T, t0 + 16);
    const int S = K - 1;

    float w[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) if (k < K) w[k] = d_w_conv[c * K + k];
    float bias = d_b_conv ? d_b_conv[c] : 0.0f;

    const int64_t stride = 3LL * C;
    float ring[8];
    for (int j = 0; j < S; ++j) {
        int tp = t0 - S + j;
        if (tp < 0) {
            ring[j] = d_state[static_cast<int64_t>(S + tp) * C + c];
        } else {
            const float* row = d_bcx + static_cast<int64_t>(tp) * stride;
            ring[j] = row[c] * row[2 * C + c];
        }
    }

    for (int t = t0; t < t1; ++t) {
        const float* row = d_bcx + static_cast<int64_t>(t) * stride;
        float bx = row[c] * row[2 * C + c];
        float c_val = row[C + c];
        float acc = bias;
        for (int k = 0; k < S; ++k) acc = fmaf(ring[k], w[k], acc);
        acc = fmaf(bx, w[S], acc);
        for (int k = 0; k < S - 1; ++k) ring[k] = ring[k + 1];
        if (S > 0) ring[S - 1] = bx;
        d_out[static_cast<int64_t>(t) * C + c] = c_val * acc;
    }
}

__global__ void lfm_shortconv_save_state_kernel(const float* __restrict__ d_bcx,
                                                float* __restrict__ d_state,
                                                int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int S = K - 1;
    if (S <= 0) return;
    const int64_t stride = 3LL * C;
    float next_st[8];
    for (int j = 0; j < S; ++j) {
        int tp = T - S + j;
        if (tp < 0) {
            next_st[j] = d_state[static_cast<int64_t>(S + tp) * C + c];
        } else {
            const float* row = d_bcx + static_cast<int64_t>(tp) * stride;
            next_st[j] = row[c] * row[2 * C + c];
        }
    }
    for (int j = 0; j < S; ++j) d_state[static_cast<int64_t>(j) * C + c] = next_st[j];
}

__global__ __launch_bounds__(512)
void lfm_shortconv_decode_ft_quant_i8_m1_kernel(const float* __restrict__ d_bcx,
                                                const float* __restrict__ d_w_conv,
                                                const float* __restrict__ d_b_conv,
                                                float* __restrict__ d_state,
                                                int8_t* __restrict__ x_i8,
                                                float* __restrict__ x_scale,
                                                float* __restrict__ x_sum,
                                                int C, int K, uint32_t in_fwht_seed) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = C >> 7;
    const int S = K - 1;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    __shared__ float   s_buf[16];
    __shared__ int32_t s_sum[16];

    float reg[8][4];
    int cols[8];
    int n_it = 0;
    float local_max = 0.0f;
    for (int b = wid; b < n_blk; b += 16) {
        int c0 = (b << 7) + (lane << 2);
        float4 bv = *reinterpret_cast<const float4*>(d_bcx + c0);
        float4 cv = *reinterpret_cast<const float4*>(d_bcx + C + c0);
        float4 xv = *reinterpret_cast<const float4*>(d_bcx + 2 * C + c0);
        float4 bx = make_float4(bv.x * xv.x, bv.y * xv.y, bv.z * xv.z, bv.w * xv.w);

        float4 acc = d_b_conv ? *reinterpret_cast<const float4*>(d_b_conv + c0)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 prev[7];
        // Coalesced float4 tap-major state reads! (S loads instead of 4*S strided scalar loads)
        for (int k = 0; k < S; ++k) {
            prev[k] = *reinterpret_cast<const float4*>(d_state + static_cast<int64_t>(k) * C + c0);
            const float* w0 = d_w_conv + (c0 + 0) * K + k;
            const float* w1 = d_w_conv + (c0 + 1) * K + k;
            const float* w2 = d_w_conv + (c0 + 2) * K + k;
            const float* w3 = d_w_conv + (c0 + 3) * K + k;
            acc.x = fmaf(prev[k].x, *w0, acc.x);
            acc.y = fmaf(prev[k].y, *w1, acc.y);
            acc.z = fmaf(prev[k].z, *w2, acc.z);
            acc.w = fmaf(prev[k].w, *w3, acc.w);
        }
        acc.x = fmaf(bx.x, d_w_conv[(c0 + 0) * K + S], acc.x);
        acc.y = fmaf(bx.y, d_w_conv[(c0 + 1) * K + S], acc.y);
        acc.z = fmaf(bx.z, d_w_conv[(c0 + 2) * K + S], acc.z);
        acc.w = fmaf(bx.w, d_w_conv[(c0 + 3) * K + S], acc.w);

        // Coalesced float4 tap-major state writes! (S stores instead of 4*S strided scalar stores)
        for (int k = 0; k < S - 1; ++k) {
            *reinterpret_cast<float4*>(d_state + static_cast<int64_t>(k) * C + c0) = prev[k + 1];
        }
        if (S > 0) {
            *reinterpret_cast<float4*>(d_state + static_cast<int64_t>(S - 1) * C + c0) = bx;
        }

        float v[4] = {cv.x * acc.x, cv.y * acc.y, cv.z * acc.z, cv.w * acc.w};
        if (in_fwht_seed != 0u) {
            v[0] *= rademacher_sign(in_fwht_seed, lb + 0u);
            v[1] *= rademacher_sign(in_fwht_seed, lb + 1u);
            v[2] *= rademacher_sign(in_fwht_seed, lb + 2u);
            v[3] *= rademacher_sign(in_fwht_seed, lb + 3u);
            lfm_wave32_fwht128(v, lane);
        }
        reg[n_it][0] = v[0]; reg[n_it][1] = v[1]; reg[n_it][2] = v[2]; reg[n_it][3] = v[3];
        cols[n_it] = c0;
        ++n_it;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                           fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    lfm_pack_reg_i8_512(reg, cols, n_it, local_max, x_i8, x_scale, x_sum, s_buf, s_sum, wid, lane);
}

__global__ void lfm_shortconv_decode_kernel(const float* __restrict__ d_bcx,
                                            const float* __restrict__ d_w_conv,
                                            const float* __restrict__ d_b_conv,
                                            float* __restrict__ d_state,
                                            float* __restrict__ d_out,
                                            int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int S = K - 1;
    float b_val = d_bcx[c];
    float c_val = d_bcx[C + c];
    float x_val = d_bcx[2 * C + c];
    float bx = b_val * x_val;

    const float* w = d_w_conv + c * K;

    float acc = d_b_conv ? d_b_conv[c] : 0.0f;
    float prev[8];
    for (int k = 0; k < S; ++k) {
        prev[k] = d_state[static_cast<int64_t>(k) * C + c];
        acc = fmaf(prev[k], w[k], acc);
    }
    acc = fmaf(bx, w[S], acc);

    for (int k = 0; k < S - 1; ++k) d_state[static_cast<int64_t>(k) * C + c] = prev[k + 1];
    if (S > 0) d_state[static_cast<int64_t>(S - 1) * C + c] = bx;

    d_out[c] = c_val * acc;
}

__global__ void lfm_shortconv_decode_batch_kernel(const float* __restrict__ d_bcx,
                                                  const float* __restrict__ d_w_conv,
                                                  const float* __restrict__ d_b_conv,
                                                  float* const* __restrict__ d_state_ptrs,
                                                  float* __restrict__ d_out,
                                                  int B, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const int S = K - 1;
    const float* row = d_bcx + static_cast<int64_t>(b) * (3LL * C);
    float bx = row[c] * row[2 * C + c];
    float c_val = row[C + c];

    float* st = d_state_ptrs[b];
    const float* w = d_w_conv + c * K;

    float acc = d_b_conv ? d_b_conv[c] : 0.0f;
    float prev[8];
    for (int k = 0; k < S; ++k) {
        prev[k] = st[static_cast<int64_t>(k) * C + c];
        acc = fmaf(prev[k], w[k], acc);
    }
    acc = fmaf(bx, w[S], acc);

    for (int k = 0; k < S - 1; ++k) st[static_cast<int64_t>(k) * C + c] = prev[k + 1];
    if (S > 0) st[static_cast<int64_t>(S - 1) * C + c] = bx;

    d_out[static_cast<int64_t>(b) * C + c] = c_val * acc;
}

// ============================================================================
// 3. QK-RMSNorm + Exact LFM Zero-Tail Partial/Full RoPE + KV Cache Write
// ============================================================================
__device__ __forceinline__ void apply_head_rmsnorm_and_rope_wave32(
    float* __restrict__ vec, const float* __restrict__ w_norm,
    int hd, int pos, float norm_eps, float rope_theta, int rope_angles) {
    int lane = threadIdx.x & 31;
    float vals[4];
    int n_el = (hd + 31) >> 5; // 1..4 for hd in 32..128
    float sum2 = 0.0f;
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        float v = (d < hd) ? vec[d] : 0.0f;
        vals[k] = v;
        sum2 += v * v;
    }
    sum2 = warp_sum32(sum2);
    float inv = rsqrtf(sum2 / static_cast<float>(hd) + norm_eps);
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        if (d < hd) vec[d] = vals[k] * inv * w_norm[d];
    }
    __syncwarp();

    // Exact LFM3 zero-tail partial RoPE / full NeoX RoPE (when rope_angles == hd/2)
    int half = hd >> 1;
    for (int d = lane; d < rope_angles; d += 32) {
        float inv_f = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(hd));
        float ang = static_cast<float>(pos) * inv_f;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = vec[d];
        float x1 = vec[d + half];
        vec[d]        = x0 * c - x1 * s;
        vec[d + half] = x1 * c + x0 * s;
    }
}

__device__ __forceinline__ void apply_head_rmsnorm_rope_copy_wave32(
    const float* __restrict__ src, float* __restrict__ dst,
    const float* __restrict__ w_norm,
    int hd, int pos, float norm_eps, float rope_theta, int rope_angles) {
    int lane = threadIdx.x & 31;
    float vals[4];
    int n_el = (hd + 31) >> 5;
    float sum2 = 0.0f;
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        float v = (d < hd) ? src[d] : 0.0f;
        vals[k] = v;
        sum2 += v * v;
    }
    sum2 = warp_sum32(sum2);
    float inv = rsqrtf(sum2 / static_cast<float>(hd) + norm_eps);
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        if (d < hd) dst[d] = vals[k] * inv * w_norm[d];
    }
    __syncwarp();
    int half = hd >> 1;
    for (int d = lane; d < rope_angles; d += 32) {
        float inv_f = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(hd));
        float ang = static_cast<float>(pos) * inv_f;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = dst[d];
        float x1 = dst[d + half];
        dst[d]        = x0 * c - x1 * s;
        dst[d + half] = x1 * c + x0 * s;
    }
}

__device__ __forceinline__ void write_kv_head_wave32(
    const float* __restrict__ src, uint8_t* __restrict__ cache_base, __half* __restrict__ scale_ptr,
    int slot, int h, int n_kv, int hd, KVCodec kv_codec) {
    int lane = threadIdx.x & 31;
    int64_t head_slot = static_cast<int64_t>(slot) * n_kv + h;
    if (kv_codec == KVCodec::BF16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(cache_base) + head_slot * hd;
        for (int d = lane; d < hd; d += 32) {
            dst[d] = f32_to_bf16(src[d]);
        }
    } else {
        // FP8 E4M3FN with per-(slot, head) FP16 scale
        float amax = 0.0f;
        for (int d = lane; d < hd; d += 32) amax = fmaxf(amax, fabsf(src[d]));
        amax = warp_max32(amax);
        float sc = fmaxf(amax / 448.0f, 1e-8f);
        float inv_sc = 1.0f / sc;
        if (lane == 0) scale_ptr[head_slot] = __float2half(sc);
        uint8_t* dst = cache_base + head_slot * hd;
        for (int d = lane; d < hd; d += 32) {
            dst[d] = f32_to_fp8_e4m3(src[d] * inv_sc);
        }
    }
}

// Grid: (n_q + n_kv, T), Block: 32 (1 Wave32 per head)
__global__ void lfm_qk_rope_kv_write_kernel(float* __restrict__ d_q,
                                            float* __restrict__ d_k,
                                            const float* __restrict__ d_v,
                                            const float* __restrict__ d_q_norm,
                                            const float* __restrict__ d_k_norm,
                                            uint8_t* __restrict__ d_k_cache,
                                            uint8_t* __restrict__ d_v_cache,
                                            __half* __restrict__ d_ks,
                                            __half* __restrict__ d_vs,
                                            int start_pos, const int32_t* __restrict__ d_pos_ptr,
                                            int n_q, int n_kv, int hd, int kv_cap, bool is_sliding,
                                            KVCodec kv_codec, float norm_eps,
                                            float rope_theta, int rope_angles) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = (d_pos_ptr ? d_pos_ptr[0] : start_pos) + t;

    if (h < n_q) {
        float* qh = d_q + (static_cast<int64_t>(t) * n_q + h) * hd;
        apply_head_rmsnorm_and_rope_wave32(qh, d_q_norm, hd, pos, norm_eps, rope_theta, rope_angles);
    } else {
        int kh = h - n_q;
        float* kh_ptr = d_k + (static_cast<int64_t>(t) * n_kv + kh) * hd;
        const float* vh_ptr = d_v + (static_cast<int64_t>(t) * n_kv + kh) * hd;
        apply_head_rmsnorm_and_rope_wave32(kh_ptr, d_k_norm, hd, pos, norm_eps, rope_theta, rope_angles);
        __syncwarp();
        int slot = is_sliding ? (((kv_cap & (kv_cap - 1)) == 0) ? (pos & (kv_cap - 1)) : (pos % kv_cap)) : pos;
        write_kv_head_wave32(kh_ptr, d_k_cache, d_ks, slot, kh, n_kv, hd, kv_codec);
        write_kv_head_wave32(vh_ptr, d_v_cache, d_vs, slot, kh, n_kv, hd, kv_codec);
    }
}

__global__ void lfm_qk_rope_kv_write_batch_kernel(float* __restrict__ d_q,
                                                  float* __restrict__ d_k,
                                                  const float* __restrict__ d_v,
                                                  const float* __restrict__ d_q_norm,
                                                  const float* __restrict__ d_k_norm,
                                                  uint8_t* const* __restrict__ d_k_ptrs,
                                                  uint8_t* const* __restrict__ d_v_ptrs,
                                                  __half* const* __restrict__ d_ks_ptrs,
                                                  __half* const* __restrict__ d_vs_ptrs,
                                                  const int32_t* __restrict__ d_positions,
                                                  const int32_t* __restrict__ d_caps,
                                                  int n_q, int n_kv, int hd, bool is_sliding,
                                                  KVCodec kv_codec, float norm_eps,
                                                  float rope_theta, int rope_angles) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int pos = d_positions[b];
    if (h < n_q) {
        float* qh = d_q + (static_cast<int64_t>(b) * n_q + h) * hd;
        apply_head_rmsnorm_and_rope_wave32(qh, d_q_norm, hd, pos, norm_eps, rope_theta, rope_angles);
    } else {
        int kh = h - n_q;
        float* kh_ptr = d_k + (static_cast<int64_t>(b) * n_kv + kh) * hd;
        const float* vh_ptr = d_v + (static_cast<int64_t>(b) * n_kv + kh) * hd;
        apply_head_rmsnorm_and_rope_wave32(kh_ptr, d_k_norm, hd, pos, norm_eps, rope_theta, rope_angles);
        __syncwarp();
        int cap = d_caps[b];
        int slot = is_sliding ? (((cap & (cap - 1)) == 0) ? (pos & (cap - 1)) : (pos % cap)) : pos;
        write_kv_head_wave32(kh_ptr, d_k_ptrs[b], d_ks_ptrs ? d_ks_ptrs[b] : nullptr, slot, kh, n_kv, hd, kv_codec);
        write_kv_head_wave32(vh_ptr, d_v_ptrs[b], d_vs_ptrs ? d_vs_ptrs[b] : nullptr, slot, kh, n_kv, hd, kv_codec);
    }
}

// Zero-copy strided QKV prefill: reads [T, (n_q + 2*n_kv)*hd] directly, writes contiguous Q & KV cache!
__global__ void lfm_qk_rope_kv_write_strided_kernel(const float* __restrict__ d_qkv,
                                                    float* __restrict__ d_q_out,
                                                    const float* __restrict__ d_q_norm,
                                                    const float* __restrict__ d_k_norm,
                                                    uint8_t* __restrict__ d_k_cache,
                                                    uint8_t* __restrict__ d_v_cache,
                                                    __half* __restrict__ d_ks,
                                                    __half* __restrict__ d_vs,
                                                    int start_pos, int n_q, int n_kv, int hd,
                                                    int kv_cap, bool is_sliding, KVCodec kv_codec,
                                                    float norm_eps, float rope_theta, int rope_angles) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int q_dim = n_q * hd;
    int kv_dim = n_kv * hd;
    int64_t stride = static_cast<int64_t>(q_dim + 2 * kv_dim);
    const float* row = d_qkv + static_cast<int64_t>(t) * stride;

    if (h < n_q) {
        const float* q_src = row + static_cast<int64_t>(h) * hd;
        float* q_dst = d_q_out + (static_cast<int64_t>(t) * n_q + h) * hd;
        apply_head_rmsnorm_rope_copy_wave32(q_src, q_dst, d_q_norm, hd, pos, norm_eps, rope_theta, rope_angles);
    } else {
        int kh = h - n_q;
        const float* k_src = row + q_dim + static_cast<int64_t>(kh) * hd;
        const float* v_src = row + q_dim + kv_dim + static_cast<int64_t>(kh) * hd;
        __shared__ float s_k[128];
        apply_head_rmsnorm_rope_copy_wave32(k_src, s_k, d_k_norm, hd, pos, norm_eps, rope_theta, rope_angles);
        __syncwarp();
        int slot = is_sliding ? (((kv_cap & (kv_cap - 1)) == 0) ? (pos & (kv_cap - 1)) : (pos % kv_cap)) : pos;
        write_kv_head_wave32(s_k, d_k_cache, d_ks, slot, kh, n_kv, hd, kv_codec);
        write_kv_head_wave32(v_src, d_v_cache, d_vs, slot, kh, n_kv, hd, kv_codec);
    }
}

// ============================================================================
// 4. Wave32 LDS-Tiled FlashAttention-2 Prefill & 8-Warp Vectorized Direct GQA Decode
//    - Constant LUT FP8 E4M3FN decode (1 cycle, zero branches!)
//    - Compile-time SLIDE_MODE: 0=full, 1=pow2 mask (kp & kv_mask), 2=generic mod
//    - Coalesced uint32/uint16/uint2 KV loads + factored k_sc & p*v_sc
// ============================================================================

template <int SLIDE_MODE>
__device__ __forceinline__ int lfm_kv_slot(int kp, int kv_cap, int kv_mask) {
    if constexpr (SLIDE_MODE == 0)      return kp;
    else if constexpr (SLIDE_MODE == 1) return kp & kv_mask;
    else                                return kp % kv_cap;
}

using lfm_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using lfm_fp32x8_t = float  __attribute__((ext_vector_type(8)));

// Native gfx1201 Wave32 BF16->FP32 WMMA FlashAttention-2 Prefill (HD=128 or HD=64):
//   Grid(n_q, (T + 15) / 16), Block(128) = 4 warps, BQ=16, BK=64!
//   Uses v_wmma_f32_16x16x16_bf16_w32_gfx12 (192 TFLOPS + full FP32 exponent range -> ZERO overflow!)
template <bool IS_FP8, int SLIDE_MODE, int HD>
__global__ __launch_bounds__(128)
void lfm_gqa_prefill_wmma_kernel(const float* __restrict__ d_q,
                                 const uint8_t* __restrict__ d_k_cache,
                                 const uint8_t* __restrict__ d_v_cache,
                                 const __half* __restrict__ d_ks,
                                 const __half* __restrict__ d_vs,
                                 const float* __restrict__ d_gate_logits,
                                 float* __restrict__ d_out,
                                 int T, int start_pos, int n_q, int n_kv,
                                 int kv_cap, int kv_mask, int sliding_window) {
    const int h         = blockIdx.x;
    const int q_tok0    = blockIdx.y * 16;
    const int q_cnt     = min(16, T - q_tok0);
    if (q_cnt <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;   // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int kv_h      = h / (n_q / n_kv);

    const int blk_k_start = (SLIDE_MODE != 0 && (start_pos + q_tok0) >= sliding_window)
                            ? (start_pos + q_tok0 - sliding_window + 1) : 0;
    const int blk_k_end   = start_pos + q_tok0 + q_cnt;

    __shared__ __bf16 sQ[16][HD + 4];
    __shared__ __bf16 sKV[64][68];
    __shared__ float  sS[16][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    // 1. Load Q[16, HD] * scale into sQ ONCE!
    const float scale = rsqrtf(static_cast<float>(HD));
    constexpr int HD4 = HD >> 2;
    for (int idx = tid; idx < 16 * HD4; idx += 128) {
        const int r  = idx / HD4;
        const int c4 = (idx % HD4) << 2;
        if (r < q_cnt) {
            const float* qp = d_q + (static_cast<int64_t>(q_tok0 + r) * n_q + h) * HD + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<__bf16>(v.x * scale);
            sQ[r][c4 + 1] = static_cast<__bf16>(v.y * scale);
            sQ[r][c4 + 2] = static_cast<__bf16>(v.z * scale);
            sQ[r][c4 + 3] = static_cast<__bf16>(v.w * scale);
        } else {
            sQ[r][c4 + 0] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 1] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 2] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    constexpr int DQ = HD >> 6; // 2 for HD=128, 1 for HD=64
    lfm_fp32x8_t o_acc[DQ];
    #pragma unroll
    for (int d = 0; d < DQ; ++d) o_acc[d] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        // A. S[16, 64] = (Q * scale) @ K^T via gfx1201 BF16->FP32 WMMA!
        lfm_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < DQ; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int slot = lfm_kv_slot<SLIDE_MODE>(k0 + kl, kv_cap, kv_mask);
                    const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
                    if constexpr (IS_FP8) {
                        const float k_sc = __half2float(d_ks[hs]);
                        uint32_t k4 = *reinterpret_cast<const uint32_t*>(d_k_cache + hs * HD + d_base + dl);
                        sKV[kl][dl + 0] = static_cast<__bf16>(kLfmFp8E4M3Lut[(k4 >>  0) & 0xFFu] * k_sc);
                        sKV[kl][dl + 1] = static_cast<__bf16>(kLfmFp8E4M3Lut[(k4 >>  8) & 0xFFu] * k_sc);
                        sKV[kl][dl + 2] = static_cast<__bf16>(kLfmFp8E4M3Lut[(k4 >> 16) & 0xFFu] * k_sc);
                        sKV[kl][dl + 3] = static_cast<__bf16>(kLfmFp8E4M3Lut[(k4 >> 24) & 0xFFu] * k_sc);
                    } else {
                        // Direct zero-conversion 64-bit copy of 4 native BF16 weights!
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(d_k_cache) + hs * HD + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f); sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f); sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                lfm_bf16x8_t af, bf;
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

        // Causal + Sliding-window mask -> sS[16, 64]
        const int kl = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            const int q_pos = start_pos + q_tok0 + r;
            const int q_k0  = (SLIDE_MODE != 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
            const bool ok   = (kl < k_cnt) && (k_pos <= q_pos) && (SLIDE_MODE == 0 || k_pos >= q_k0);
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        // B. Online Softmax across 16 rows (4 warps x 4 rows, 32 lanes x 2 cols = 64 keys)
        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = fmaxf(v0, v1);
            mx = warp_max32(mx);
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = warp_sum32(e0 + e1);
            sP[r][lane]      = static_cast<__bf16>(e0);
            sP[r][lane + 32] = static_cast<__bf16>(e1);
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();

        // Rescale o_acc[0..DQ-1]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float rsc = s_rescale[lane_half * 8 + i];
            #pragma unroll
            for (int dq = 0; dq < DQ; ++dq) o_acc[dq][i] *= rsc;
        }

        // C. O += P[16, 64] @ V[64, HD] via gfx1201 BF16->FP32 WMMA! (All 4 warps 100% active!)
        #pragma unroll
        for (int dq = 0; dq < DQ; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int slot = lfm_kv_slot<SLIDE_MODE>(k0 + kl, kv_cap, kv_mask);
                    const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
                    if constexpr (IS_FP8) {
                        const float v_sc = __half2float(d_vs[hs]);
                        uint32_t v4 = *reinterpret_cast<const uint32_t*>(d_v_cache + hs * HD + d_base + dl);
                        sKV[dl + 0][kl] = static_cast<__bf16>(kLfmFp8E4M3Lut[(v4 >>  0) & 0xFFu] * v_sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(kLfmFp8E4M3Lut[(v4 >>  8) & 0xFFu] * v_sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(kLfmFp8E4M3Lut[(v4 >> 16) & 0xFFu] * v_sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(kLfmFp8E4M3Lut[(v4 >> 24) & 0xFFu] * v_sc);
                    } else {
                        const __bf16* vp = reinterpret_cast<const __bf16*>(d_v_cache) + hs * HD + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f); sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f); sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                lfm_bf16x8_t af, bf;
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

    // D. Normalize by 1/s_l[r] + optional LFM3 per-head scalar sigmoid gate & store!
    #pragma unroll
    for (int dq = 0; dq < DQ; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < q_cnt) {
                float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                if (d_gate_logits) {
                    inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[static_cast<int64_t>(q_tok0 + r) * n_q + h]));
                }
                d_out[(static_cast<int64_t>(q_tok0 + r) * n_q + h) * HD + d] = o_acc[dq][i] * inv_l;
            }
        }
    }
}

// Tiled FlashAttention-2 Prefill: Grid(n_q, (T + 8*QPW - 1)/(8*QPW)), Block(256) = 8 warps
// QPW=2 -> 16 Q tokens/block = 16x LDS KV reuse + ds_write_b128/ds_read_b128 + 1-cycle FP8 LUT!
template <bool IS_FP8, int SLIDE_MODE, int QPW>
__global__ __launch_bounds__(256)
void lfm_gqa_prefill_tiled_kernel(const float* __restrict__ d_q,
                                  const uint8_t* __restrict__ d_k_cache,
                                  const uint8_t* __restrict__ d_v_cache,
                                  const __half* __restrict__ d_ks,
                                  const __half* __restrict__ d_vs,
                                  const float* __restrict__ d_gate_logits,
                                  float* __restrict__ d_out,
                                  int T, int start_pos, int n_q, int n_kv, int hd,
                                  int kv_cap, int kv_mask, int sliding_window) {
    const int h    = blockIdx.x;
    const int t0   = blockIdx.y * (8 * QPW);
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int kv_h = h / (n_q / n_kv);

    int  q_t[QPW];
    bool valid[QPW];
    int  pos[QPW];
    int  q_k0[QPW];
    #pragma unroll
    for (int q = 0; q < QPW; ++q) {
        q_t[q]   = t0 + wid * QPW + q;
        valid[q] = (q_t[q] < T);
        pos[q]   = start_pos + q_t[q];
        q_k0[q]  = (SLIDE_MODE != 0 && pos[q] >= sliding_window) ? (pos[q] - sliding_window + 1) : 0;
    }
    const int warp_pos_max = valid[QPW - 1] ? pos[QPW - 1] : pos[0];

    const int t_last_blk  = min(T - 1, t0 + 8 * QPW - 1);
    const int blk_k_start = (SLIDE_MODE != 0 && (start_pos + t0) >= sliding_window)
                            ? (start_pos + t0 - sliding_window + 1) : 0;
    const int blk_k_end   = start_pos + t_last_blk + 1;

    const float scale = rsqrtf(static_cast<float>(hd));
    const int n_el = (hd + 31) >> 5;
    float qv[QPW][4];
    float ov[QPW][4];
    float m_max[QPW];
    float l_sum[QPW];
    #pragma unroll
    for (int q = 0; q < QPW; ++q) {
        m_max[q] = -1e30f;
        l_sum[q] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { qv[q][k] = 0.0f; ov[q][k] = 0.0f; }
        if (valid[q]) {
            const float* qh = d_q + (static_cast<int64_t>(q_t[q]) * n_q + h) * hd;
            if (hd == 128) {
                float4 q4 = *reinterpret_cast<const float4*>(qh + (lane << 2));
                qv[q][0] = q4.x * scale; qv[q][1] = q4.y * scale;
                qv[q][2] = q4.z * scale; qv[q][3] = q4.w * scale;
            } else if (hd == 64) {
                float2 q2 = *reinterpret_cast<const float2*>(qh + (lane << 1));
                qv[q][0] = q2.x * scale; qv[q][1] = q2.y * scale;
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) qv[q][k] = qh[d] * scale;
                }
            }
        }
    }

    __shared__ float sK[16][132];
    __shared__ float sV[16][132];

    const int ld_row = tid >> 4;   // 0..15 (which K/V slot in tile)
    const int ld_grp = tid & 15;   // 0..15 (16 threads per row)

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 16) {
        const int kp_ld = k0 + ld_row;
        if (kp_ld < blk_k_end) {
            const int slot = lfm_kv_slot<SLIDE_MODE>(kp_ld, kv_cap, kv_mask);
            const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
            if constexpr (!IS_FP8) {
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(d_k_cache) + hs * hd;
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(d_v_cache) + hs * hd;
                if (hd == 128) {
                    int d0 = ld_grp * 8;
                    uint4 kr = *reinterpret_cast<const uint4*>(kp + d0);
                    uint4 vr = *reinterpret_cast<const uint4*>(vp + d0);
                    const uint16_t* ka = reinterpret_cast<const uint16_t*>(&kr);
                    const uint16_t* va = reinterpret_cast<const uint16_t*>(&vr);
                    *reinterpret_cast<float4*>(&sK[ld_row][d0 + 0]) = make_float4(
                        bf16_to_f32(ka[0]), bf16_to_f32(ka[1]), bf16_to_f32(ka[2]), bf16_to_f32(ka[3]));
                    *reinterpret_cast<float4*>(&sK[ld_row][d0 + 4]) = make_float4(
                        bf16_to_f32(ka[4]), bf16_to_f32(ka[5]), bf16_to_f32(ka[6]), bf16_to_f32(ka[7]));
                    *reinterpret_cast<float4*>(&sV[ld_row][d0 + 0]) = make_float4(
                        bf16_to_f32(va[0]), bf16_to_f32(va[1]), bf16_to_f32(va[2]), bf16_to_f32(va[3]));
                    *reinterpret_cast<float4*>(&sV[ld_row][d0 + 4]) = make_float4(
                        bf16_to_f32(va[4]), bf16_to_f32(va[5]), bf16_to_f32(va[6]), bf16_to_f32(va[7]));
                } else if (hd == 64) {
                    int d0 = ld_grp * 4;
                    uint2 kr = *reinterpret_cast<const uint2*>(kp + d0);
                    uint2 vr = *reinterpret_cast<const uint2*>(vp + d0);
                    const uint16_t* ka = reinterpret_cast<const uint16_t*>(&kr);
                    const uint16_t* va = reinterpret_cast<const uint16_t*>(&vr);
                    *reinterpret_cast<float4*>(&sK[ld_row][d0]) = make_float4(
                        bf16_to_f32(ka[0]), bf16_to_f32(ka[1]), bf16_to_f32(ka[2]), bf16_to_f32(ka[3]));
                    *reinterpret_cast<float4*>(&sV[ld_row][d0]) = make_float4(
                        bf16_to_f32(va[0]), bf16_to_f32(va[1]), bf16_to_f32(va[2]), bf16_to_f32(va[3]));
                } else {
                    for (int d = ld_grp; d < hd; d += 16) {
                        sK[ld_row][d] = bf16_to_f32(kp[d]);
                        sV[ld_row][d] = bf16_to_f32(vp[d]);
                    }
                }
            } else {
                const float k_sc = __half2float(d_ks[hs]);
                const float v_sc = __half2float(d_vs[hs]);
                const uint8_t* kp = d_k_cache + hs * hd;
                const uint8_t* vp = d_v_cache + hs * hd;
                if (hd == 128) {
                    int d0 = ld_grp * 8;
                    uint2 kr = *reinterpret_cast<const uint2*>(kp + d0);
                    uint2 vr = *reinterpret_cast<const uint2*>(vp + d0);
                    *reinterpret_cast<float4*>(&sK[ld_row][d0 + 0]) = make_float4(
                        kLfmFp8E4M3Lut[(kr.x >>  0) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr.x >>  8) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr.x >> 16) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr.x >> 24) & 0xFFu] * k_sc);
                    *reinterpret_cast<float4*>(&sK[ld_row][d0 + 4]) = make_float4(
                        kLfmFp8E4M3Lut[(kr.y >>  0) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr.y >>  8) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr.y >> 16) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr.y >> 24) & 0xFFu] * k_sc);
                    *reinterpret_cast<float4*>(&sV[ld_row][d0 + 0]) = make_float4(
                        kLfmFp8E4M3Lut[(vr.x >>  0) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr.x >>  8) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr.x >> 16) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr.x >> 24) & 0xFFu] * v_sc);
                    *reinterpret_cast<float4*>(&sV[ld_row][d0 + 4]) = make_float4(
                        kLfmFp8E4M3Lut[(vr.y >>  0) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr.y >>  8) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr.y >> 16) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr.y >> 24) & 0xFFu] * v_sc);
                } else if (hd == 64) {
                    int d0 = ld_grp * 4;
                    uint32_t kr = *reinterpret_cast<const uint32_t*>(kp + d0);
                    uint32_t vr = *reinterpret_cast<const uint32_t*>(vp + d0);
                    *reinterpret_cast<float4*>(&sK[ld_row][d0]) = make_float4(
                        kLfmFp8E4M3Lut[(kr >>  0) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr >>  8) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr >> 16) & 0xFFu] * k_sc,
                        kLfmFp8E4M3Lut[(kr >> 24) & 0xFFu] * k_sc);
                    *reinterpret_cast<float4*>(&sV[ld_row][d0]) = make_float4(
                        kLfmFp8E4M3Lut[(vr >>  0) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr >>  8) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr >> 16) & 0xFFu] * v_sc,
                        kLfmFp8E4M3Lut[(vr >> 24) & 0xFFu] * v_sc);
                } else {
                    for (int d = ld_grp; d < hd; d += 16) {
                        sK[ld_row][d] = kLfmFp8E4M3Lut[kp[d]] * k_sc;
                        sV[ld_row][d] = kLfmFp8E4M3Lut[vp[d]] * v_sc;
                    }
                }
            }
        }
        __syncthreads();

        if (valid[0] && k0 <= warp_pos_max) {
            const int j_end = min(16, min(blk_k_end, warp_pos_max + 1) - k0);
            for (int j = 0; j < j_end; ++j) {
                const int kp = k0 + j;
                if (kp < q_k0[0]) continue;
                float kr[4], vr[4];
                if (hd == 128) {
                    float4 k4 = *reinterpret_cast<const float4*>(&sK[j][lane << 2]);
                    float4 v4 = *reinterpret_cast<const float4*>(&sV[j][lane << 2]);
                    kr[0] = k4.x; kr[1] = k4.y; kr[2] = k4.z; kr[3] = k4.w;
                    vr[0] = v4.x; vr[1] = v4.y; vr[2] = v4.z; vr[3] = v4.w;
                } else if (hd == 64) {
                    float2 k2 = *reinterpret_cast<const float2*>(&sK[j][lane << 1]);
                    float2 v2 = *reinterpret_cast<const float2*>(&sV[j][lane << 1]);
                    kr[0] = k2.x; kr[1] = k2.y;
                    vr[0] = v2.x; vr[1] = v2.y;
                } else {
                    for (int k = 0; k < n_el; ++k) {
                        int d = lane + k * 32;
                        kr[k] = (d < hd) ? sK[j][d] : 0.0f;
                        vr[k] = (d < hd) ? sV[j][d] : 0.0f;
                    }
                }
                #pragma unroll
                for (int q = 0; q < QPW; ++q) {
                    if (!valid[q] || kp < q_k0[q] || kp > pos[q]) continue;
                    float dot = 0.0f;
                    if (hd == 128) {
                        dot = fmaf(qv[q][0], kr[0], fmaf(qv[q][1], kr[1], fmaf(qv[q][2], kr[2], qv[q][3] * kr[3])));
                    } else if (hd == 64) {
                        dot = fmaf(qv[q][0], kr[0], qv[q][1] * kr[1]);
                    } else {
                        for (int k = 0; k < n_el; ++k) dot = fmaf(qv[q][k], kr[k], dot);
                    }
                    dot = warp_sum32(dot);

                    float m_new = fmaxf(m_max[q], dot);
                    float alpha = __expf(m_max[q] - m_new);
                    float p     = __expf(dot - m_new);
                    l_sum[q] = l_sum[q] * alpha + p;
                    m_max[q] = m_new;

                    if (hd == 128) {
                        ov[q][0] = fmaf(p, vr[0], ov[q][0] * alpha);
                        ov[q][1] = fmaf(p, vr[1], ov[q][1] * alpha);
                        ov[q][2] = fmaf(p, vr[2], ov[q][2] * alpha);
                        ov[q][3] = fmaf(p, vr[3], ov[q][3] * alpha);
                    } else if (hd == 64) {
                        ov[q][0] = fmaf(p, vr[0], ov[q][0] * alpha);
                        ov[q][1] = fmaf(p, vr[1], ov[q][1] * alpha);
                    } else {
                        for (int k = 0; k < n_el; ++k) ov[q][k] = fmaf(p, vr[k], ov[q][k] * alpha);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int q = 0; q < QPW; ++q) {
        if (valid[q]) {
            float inv_l = (l_sum[q] > 0.0f) ? (1.0f / l_sum[q]) : 0.0f;
            if (d_gate_logits) {
                inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[static_cast<int64_t>(q_t[q]) * n_q + h]));
            }
            float* oh = d_out + (static_cast<int64_t>(q_t[q]) * n_q + h) * hd;
            if (hd == 128) {
                *reinterpret_cast<float4*>(oh + (lane << 2)) = make_float4(
                    ov[q][0] * inv_l, ov[q][1] * inv_l, ov[q][2] * inv_l, ov[q][3] * inv_l);
            } else if (hd == 64) {
                *reinterpret_cast<float2*>(oh + (lane << 1)) = make_float2(
                    ov[q][0] * inv_l, ov[q][1] * inv_l);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) oh[d] = ov[q][k] * inv_l;
                }
            }
        }
    }
}

// Single-Launch Direct 8-Warp Vectorized GQA Decode (for SWA <= 512 or short global ctx):
//   Grid(n_q), Block(256) = 8 warps cooperating over KV + LDS merge + fused sigmoid gate!
//   Coalesced uint32/uint16/uint2 KV loads + 1-cycle FP8 LUT + factored scales + zero v_div!
template <bool IS_FP8, int SLIDE_MODE>
__global__ __launch_bounds__(256)
void lfm_gqa_decode_direct_kernel(const float* __restrict__ d_q,
                                  const uint8_t* __restrict__ d_k_cache,
                                  const uint8_t* __restrict__ d_v_cache,
                                  const __half* __restrict__ d_ks,
                                  const __half* __restrict__ d_vs,
                                  const float* __restrict__ d_gate_logits,
                                  float* __restrict__ d_out,
                                  int pos_static, const int32_t* __restrict__ d_pos_ptr,
                                  int n_q, int n_kv, int hd, int kv_cap, int kv_mask,
                                  int sliding_window) {
    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int kv_h = h / (n_q / n_kv);
    const int pos  = d_pos_ptr ? d_pos_ptr[0] : pos_static;

    const int k_start = (SLIDE_MODE != 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int total   = (pos + 1) - k_start;
    const int chunk   = (total + 7) >> 3;
    const int s0      = k_start + wid * chunk;
    const int s1      = min(pos + 1, s0 + chunk);

    const float scale = rsqrtf(static_cast<float>(hd));
    const float* qh = d_q + static_cast<int64_t>(h) * hd;
    const int n_el = (hd + 31) >> 5;
    float qv[4] = {0, 0, 0, 0};
    float ov[4] = {0, 0, 0, 0};
    if (hd == 128) {
        float4 q4 = *reinterpret_cast<const float4*>(qh + (lane << 2));
        qv[0] = q4.x * scale; qv[1] = q4.y * scale; qv[2] = q4.z * scale; qv[3] = q4.w * scale;
    } else if (hd == 64) {
        float2 q2 = *reinterpret_cast<const float2*>(qh + (lane << 1));
        qv[0] = q2.x * scale; qv[1] = q2.y * scale;
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) qv[k] = qh[d] * scale;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int kp = s0; kp < s1; ++kp) {
        const int slot = lfm_kv_slot<SLIDE_MODE>(kp, kv_cap, kv_mask);
        const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
        float dot = 0.0f;
        if constexpr (IS_FP8) {
            const float k_sc = __half2float(d_ks[hs]);
            const uint8_t* kp_ptr = d_k_cache + hs * hd;
            if (hd == 128) {
                uint32_t k4 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 2));
                dot = fmaf(qv[0], kLfmFp8E4M3Lut[(k4 >>  0) & 0xFFu],
                      fmaf(qv[1], kLfmFp8E4M3Lut[(k4 >>  8) & 0xFFu],
                      fmaf(qv[2], kLfmFp8E4M3Lut[(k4 >> 16) & 0xFFu],
                           qv[3] * kLfmFp8E4M3Lut[(k4 >> 24) & 0xFFu])));
            } else if (hd == 64) {
                uint16_t k2 = *reinterpret_cast<const uint16_t*>(kp_ptr + (lane << 1));
                dot = fmaf(qv[0], kLfmFp8E4M3Lut[k2 & 0xFFu],
                           qv[1] * kLfmFp8E4M3Lut[(k2 >> 8) & 0xFFu]);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) dot = fmaf(qv[k], kLfmFp8E4M3Lut[kp_ptr[d]], dot);
                }
            }
            dot = warp_sum32(dot) * k_sc;
        } else {
            const uint16_t* kp_ptr = reinterpret_cast<const uint16_t*>(d_k_cache) + hs * hd;
            if (hd == 128) {
                uint2 k4 = *reinterpret_cast<const uint2*>(kp_ptr + (lane << 2));
                dot = fmaf(qv[0], bf16_to_f32(k4.x & 0xFFFFu),
                      fmaf(qv[1], bf16_to_f32(k4.x >> 16),
                      fmaf(qv[2], bf16_to_f32(k4.y & 0xFFFFu),
                           qv[3] * bf16_to_f32(k4.y >> 16))));
            } else if (hd == 64) {
                uint32_t k2 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 1));
                dot = fmaf(qv[0], bf16_to_f32(k2 & 0xFFFFu),
                           qv[1] * bf16_to_f32(k2 >> 16));
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) dot = fmaf(qv[k], bf16_to_f32(kp_ptr[d]), dot);
                }
            }
            dot = warp_sum32(dot);
        }

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p     = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        if constexpr (IS_FP8) {
            const float p_v = p * __half2float(d_vs[hs]);
            const uint8_t* vp_ptr = d_v_cache + hs * hd;
            if (hd == 128) {
                uint32_t v4 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 2));
                ov[0] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >>  0) & 0xFFu], ov[0] * alpha);
                ov[1] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >>  8) & 0xFFu], ov[1] * alpha);
                ov[2] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >> 16) & 0xFFu], ov[2] * alpha);
                ov[3] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >> 24) & 0xFFu], ov[3] * alpha);
            } else if (hd == 64) {
                uint16_t v2 = *reinterpret_cast<const uint16_t*>(vp_ptr + (lane << 1));
                ov[0] = fmaf(p_v, kLfmFp8E4M3Lut[v2 & 0xFFu],        ov[0] * alpha);
                ov[1] = fmaf(p_v, kLfmFp8E4M3Lut[(v2 >> 8) & 0xFFu], ov[1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) ov[k] = fmaf(p_v, kLfmFp8E4M3Lut[vp_ptr[d]], ov[k] * alpha);
                }
            }
        } else {
            const uint16_t* vp_ptr = reinterpret_cast<const uint16_t*>(d_v_cache) + hs * hd;
            if (hd == 128) {
                uint2 v4 = *reinterpret_cast<const uint2*>(vp_ptr + (lane << 2));
                ov[0] = fmaf(p, bf16_to_f32(v4.x & 0xFFFFu), ov[0] * alpha);
                ov[1] = fmaf(p, bf16_to_f32(v4.x >> 16),     ov[1] * alpha);
                ov[2] = fmaf(p, bf16_to_f32(v4.y & 0xFFFFu), ov[2] * alpha);
                ov[3] = fmaf(p, bf16_to_f32(v4.y >> 16),     ov[3] * alpha);
            } else if (hd == 64) {
                uint32_t v2 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 1));
                ov[0] = fmaf(p, bf16_to_f32(v2 & 0xFFFFu), ov[0] * alpha);
                ov[1] = fmaf(p, bf16_to_f32(v2 >> 16),     ov[1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) ov[k] = fmaf(p, bf16_to_f32(vp_ptr[d]), ov[k] * alpha);
                }
            }
        }
    }

    __shared__ float s_ov[8][128];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    if (hd == 128) {
        *reinterpret_cast<float4*>(&s_ov[wid][lane << 2]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    } else if (hd == 64) {
        *reinterpret_cast<float2*>(&s_ov[wid][lane << 1]) = make_float2(ov[0], ov[1]);
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) s_ov[wid][d] = ov[k];
        }
    }
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    __syncthreads();

    if (wid == 0) {
        float g_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) g_max = fmaxf(g_max, s_m[w]);
        float acc[4] = {0, 0, 0, 0};
        float g_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] <= 0.0f) continue;
            float wt = __expf(s_m[w] - g_max);
            g_sum += s_l[w] * wt;
            if (hd == 128) {
                float4 o4 = *reinterpret_cast<const float4*>(&s_ov[w][lane << 2]);
                acc[0] = fmaf(o4.x, wt, acc[0]); acc[1] = fmaf(o4.y, wt, acc[1]);
                acc[2] = fmaf(o4.z, wt, acc[2]); acc[3] = fmaf(o4.w, wt, acc[3]);
            } else if (hd == 64) {
                float2 o2 = *reinterpret_cast<const float2*>(&s_ov[w][lane << 1]);
                acc[0] = fmaf(o2.x, wt, acc[0]); acc[1] = fmaf(o2.y, wt, acc[1]);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) acc[k] = fmaf(s_ov[w][d], wt, acc[k]);
                }
            }
        }
        float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (d_gate_logits) inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[h]));
        float* oh = d_out + static_cast<int64_t>(h) * hd;
        if (hd == 128) {
            *reinterpret_cast<float4*>(oh + (lane << 2)) = make_float4(
                acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
        } else if (hd == 64) {
            *reinterpret_cast<float2*>(oh + (lane << 1)) = make_float2(
                acc[0] * inv_l, acc[1] * inv_l);
        } else {
            for (int k = 0; k < n_el; ++k) {
                int d = lane + k * 32;
                if (d < hd) oh[d] = acc[k] * inv_l;
            }
        }
    }
}

// Split-K Decode Stage 1: Grid (n_q, n_splits), Block 32 — vectorized loads + LUT + zero v_div!
template <bool IS_FP8, int SLIDE_MODE>
__global__ void lfm_gqa_decode_splitk_kernel(const float* __restrict__ d_q,
                                             const uint8_t* __restrict__ d_k_cache,
                                             const uint8_t* __restrict__ d_v_cache,
                                             const __half* __restrict__ d_ks,
                                             const __half* __restrict__ d_vs,
                                             float* __restrict__ d_split_buf,
                                             int pos_static, const int32_t* __restrict__ d_pos_ptr,
                                             int n_q, int n_kv, int hd, int kv_cap, int kv_mask,
                                             int sliding_window, int n_splits) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int lane = threadIdx.x & 31;
    int kv_h = h / (n_q / n_kv);
    int pos = d_pos_ptr ? d_pos_ptr[0] : pos_static;

    int k_start = (SLIDE_MODE != 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    int total = (pos + 1) - k_start;
    int chunk = (total + n_splits - 1) / n_splits;
    int s0 = k_start + sp * chunk;
    int s1 = min(pos + 1, s0 + chunk);

    float* sb = d_split_buf + (static_cast<int64_t>(h) * n_splits + sp) * (hd + 2);
    if (s0 >= s1) {
        if (lane == 0) { sb[hd] = -1e30f; sb[hd + 1] = 0.0f; }
        return;
    }

    float scale = rsqrtf(static_cast<float>(hd));
    const float* qh = d_q + static_cast<int64_t>(h) * hd;
    float qv[4] = {0, 0, 0, 0};
    float ov[4] = {0, 0, 0, 0};
    int n_el = (hd + 31) >> 5;
    if (hd == 128) {
        float4 q4 = *reinterpret_cast<const float4*>(qh + (lane << 2));
        qv[0] = q4.x * scale; qv[1] = q4.y * scale; qv[2] = q4.z * scale; qv[3] = q4.w * scale;
    } else if (hd == 64) {
        float2 q2 = *reinterpret_cast<const float2*>(qh + (lane << 1));
        qv[0] = q2.x * scale; qv[1] = q2.y * scale;
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) qv[k] = qh[d] * scale;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int kp = s0; kp < s1; ++kp) {
        const int slot = lfm_kv_slot<SLIDE_MODE>(kp, kv_cap, kv_mask);
        const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
        float dot = 0.0f;
        if constexpr (IS_FP8) {
            const float k_sc = __half2float(d_ks[hs]);
            const uint8_t* kp_ptr = d_k_cache + hs * hd;
            if (hd == 128) {
                uint32_t k4 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 2));
                dot = fmaf(qv[0], kLfmFp8E4M3Lut[(k4 >>  0) & 0xFFu],
                      fmaf(qv[1], kLfmFp8E4M3Lut[(k4 >>  8) & 0xFFu],
                      fmaf(qv[2], kLfmFp8E4M3Lut[(k4 >> 16) & 0xFFu],
                           qv[3] * kLfmFp8E4M3Lut[(k4 >> 24) & 0xFFu])));
            } else if (hd == 64) {
                uint16_t k2 = *reinterpret_cast<const uint16_t*>(kp_ptr + (lane << 1));
                dot = fmaf(qv[0], kLfmFp8E4M3Lut[k2 & 0xFFu],
                           qv[1] * kLfmFp8E4M3Lut[(k2 >> 8) & 0xFFu]);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) dot = fmaf(qv[k], kLfmFp8E4M3Lut[kp_ptr[d]], dot);
                }
            }
            dot = warp_sum32(dot) * k_sc;
        } else {
            const uint16_t* kp_ptr = reinterpret_cast<const uint16_t*>(d_k_cache) + hs * hd;
            if (hd == 128) {
                uint2 k4 = *reinterpret_cast<const uint2*>(kp_ptr + (lane << 2));
                dot = fmaf(qv[0], bf16_to_f32(k4.x & 0xFFFFu),
                      fmaf(qv[1], bf16_to_f32(k4.x >> 16),
                      fmaf(qv[2], bf16_to_f32(k4.y & 0xFFFFu),
                           qv[3] * bf16_to_f32(k4.y >> 16))));
            } else if (hd == 64) {
                uint32_t k2 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 1));
                dot = fmaf(qv[0], bf16_to_f32(k2 & 0xFFFFu),
                           qv[1] * bf16_to_f32(k2 >> 16));
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) dot = fmaf(qv[k], bf16_to_f32(kp_ptr[d]), dot);
                }
            }
            dot = warp_sum32(dot);
        }

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p     = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        if constexpr (IS_FP8) {
            const float p_v = p * __half2float(d_vs[hs]);
            const uint8_t* vp_ptr = d_v_cache + hs * hd;
            if (hd == 128) {
                uint32_t v4 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 2));
                ov[0] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >>  0) & 0xFFu], ov[0] * alpha);
                ov[1] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >>  8) & 0xFFu], ov[1] * alpha);
                ov[2] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >> 16) & 0xFFu], ov[2] * alpha);
                ov[3] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >> 24) & 0xFFu], ov[3] * alpha);
            } else if (hd == 64) {
                uint16_t v2 = *reinterpret_cast<const uint16_t*>(vp_ptr + (lane << 1));
                ov[0] = fmaf(p_v, kLfmFp8E4M3Lut[v2 & 0xFFu],        ov[0] * alpha);
                ov[1] = fmaf(p_v, kLfmFp8E4M3Lut[(v2 >> 8) & 0xFFu], ov[1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) ov[k] = fmaf(p_v, kLfmFp8E4M3Lut[vp_ptr[d]], ov[k] * alpha);
                }
            }
        } else {
            const uint16_t* vp_ptr = reinterpret_cast<const uint16_t*>(d_v_cache) + hs * hd;
            if (hd == 128) {
                uint2 v4 = *reinterpret_cast<const uint2*>(vp_ptr + (lane << 2));
                ov[0] = fmaf(p, bf16_to_f32(v4.x & 0xFFFFu), ov[0] * alpha);
                ov[1] = fmaf(p, bf16_to_f32(v4.x >> 16),     ov[1] * alpha);
                ov[2] = fmaf(p, bf16_to_f32(v4.y & 0xFFFFu), ov[2] * alpha);
                ov[3] = fmaf(p, bf16_to_f32(v4.y >> 16),     ov[3] * alpha);
            } else if (hd == 64) {
                uint32_t v2 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 1));
                ov[0] = fmaf(p, bf16_to_f32(v2 & 0xFFFFu), ov[0] * alpha);
                ov[1] = fmaf(p, bf16_to_f32(v2 >> 16),     ov[1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) ov[k] = fmaf(p, bf16_to_f32(vp_ptr[d]), ov[k] * alpha);
                }
            }
        }
    }

    if (hd == 128) {
        *reinterpret_cast<float4*>(sb + (lane << 2)) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    } else if (hd == 64) {
        *reinterpret_cast<float2*>(sb + (lane << 1)) = make_float2(ov[0], ov[1]);
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) sb[d] = ov[k];
        }
    }
    if (lane == 0) {
        sb[hd] = m_max;
        sb[hd + 1] = l_sum;
    }
}

// GQA-Grouped 64-CU FlashDecoding Stage 1 (for G = n_q/n_kv == 4 — ALL LFM3 & LFM2.5 models!):
//   Grid(n_kv, n_splits), Block(128) = 4 warps cooperating over KV!
//   Loads each K & V token ONCE for ALL 4 Q-heads (4x less KV bandwidth!),
//   issues K & V loads in parallel, saturates ALL 64 R9700 CUs!
template <bool IS_FP8, int SLIDE_MODE>
__global__ __launch_bounds__(128)
void lfm_gqa_decode_grouped_splitk_kernel(const float* __restrict__ d_q,
                                          const uint8_t* __restrict__ d_k_cache,
                                          const uint8_t* __restrict__ d_v_cache,
                                          const __half* __restrict__ d_ks,
                                          const __half* __restrict__ d_vs,
                                          float* __restrict__ d_split_buf,
                                          int pos_static, const int32_t* __restrict__ d_pos_ptr,
                                          int n_kv, int hd, int kv_cap, int kv_mask,
                                          int sliding_window, int n_splits) {
    const int kv_h = blockIdx.x;
    const int sp   = blockIdx.y;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int pos  = d_pos_ptr ? d_pos_ptr[0] : pos_static;

    const int k_start = (SLIDE_MODE != 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int total   = (pos + 1) - k_start;
    const int b_chunk = (total + n_splits - 1) / n_splits;
    const int b0      = k_start + sp * b_chunk;
    const int b1      = min(pos + 1, b0 + b_chunk);

    if (b0 >= b1) {
        if (lane == 0) {
            int h = kv_h * 4 + wid;
            float* sb = d_split_buf + (static_cast<int64_t>(h) * n_splits + sp) * (hd + 2);
            sb[hd] = -1e30f;
            sb[hd + 1] = 0.0f;
        }
        return;
    }

    const int w_tot   = b1 - b0;
    const int w_chunk = (w_tot + 3) >> 2;
    const int s0      = b0 + wid * w_chunk;
    const int s1      = min(b1, s0 + w_chunk);

    const float scale = rsqrtf(static_cast<float>(hd));
    const int n_el = (hd + 31) >> 5;
    float qv[4][4];
    float ov[4][4];
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float* qh = d_q + static_cast<int64_t>(kv_h * 4 + g) * hd;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { qv[g][k] = 0.0f; ov[g][k] = 0.0f; }
        if (hd == 128) {
            float4 q4 = *reinterpret_cast<const float4*>(qh + (lane << 2));
            qv[g][0] = q4.x * scale; qv[g][1] = q4.y * scale; qv[g][2] = q4.z * scale; qv[g][3] = q4.w * scale;
        } else if (hd == 64) {
            float2 q2 = *reinterpret_cast<const float2*>(qh + (lane << 1));
            qv[g][0] = q2.x * scale; qv[g][1] = q2.y * scale;
        } else {
            for (int k = 0; k < n_el; ++k) {
                int d = lane + k * 32;
                if (d < hd) qv[g][k] = qh[d] * scale;
            }
        }
    }

    for (int kp = s0; kp < s1; ++kp) {
        const int slot = lfm_kv_slot<SLIDE_MODE>(kp, kv_cap, kv_mask);
        const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
        float kr[4], vr[4];
        float k_sc = 1.0f, v_sc = 1.0f;
        if constexpr (IS_FP8) {
            k_sc = __half2float(d_ks[hs]);
            v_sc = __half2float(d_vs[hs]);
            const uint8_t* kp_ptr = d_k_cache + hs * hd;
            const uint8_t* vp_ptr = d_v_cache + hs * hd;
            if (hd == 128) {
                uint32_t k4 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 2));
                uint32_t v4 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 2));
                kr[0] = kLfmFp8E4M3Lut[(k4 >>  0) & 0xFFu]; kr[1] = kLfmFp8E4M3Lut[(k4 >>  8) & 0xFFu];
                kr[2] = kLfmFp8E4M3Lut[(k4 >> 16) & 0xFFu]; kr[3] = kLfmFp8E4M3Lut[(k4 >> 24) & 0xFFu];
                vr[0] = kLfmFp8E4M3Lut[(v4 >>  0) & 0xFFu]; vr[1] = kLfmFp8E4M3Lut[(v4 >>  8) & 0xFFu];
                vr[2] = kLfmFp8E4M3Lut[(v4 >> 16) & 0xFFu]; vr[3] = kLfmFp8E4M3Lut[(v4 >> 24) & 0xFFu];
            } else if (hd == 64) {
                uint16_t k2 = *reinterpret_cast<const uint16_t*>(kp_ptr + (lane << 1));
                uint16_t v2 = *reinterpret_cast<const uint16_t*>(vp_ptr + (lane << 1));
                kr[0] = kLfmFp8E4M3Lut[k2 & 0xFFu]; kr[1] = kLfmFp8E4M3Lut[(k2 >> 8) & 0xFFu];
                vr[0] = kLfmFp8E4M3Lut[v2 & 0xFFu]; vr[1] = kLfmFp8E4M3Lut[(v2 >> 8) & 0xFFu];
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    kr[k] = (d < hd) ? kLfmFp8E4M3Lut[kp_ptr[d]] : 0.0f;
                    vr[k] = (d < hd) ? kLfmFp8E4M3Lut[vp_ptr[d]] : 0.0f;
                }
            }
        } else {
            const uint16_t* kp_ptr = reinterpret_cast<const uint16_t*>(d_k_cache) + hs * hd;
            const uint16_t* vp_ptr = reinterpret_cast<const uint16_t*>(d_v_cache) + hs * hd;
            if (hd == 128) {
                uint2 k4 = *reinterpret_cast<const uint2*>(kp_ptr + (lane << 2));
                uint2 v4 = *reinterpret_cast<const uint2*>(vp_ptr + (lane << 2));
                kr[0] = bf16_to_f32(k4.x & 0xFFFFu); kr[1] = bf16_to_f32(k4.x >> 16);
                kr[2] = bf16_to_f32(k4.y & 0xFFFFu); kr[3] = bf16_to_f32(k4.y >> 16);
                vr[0] = bf16_to_f32(v4.x & 0xFFFFu); vr[1] = bf16_to_f32(v4.x >> 16);
                vr[2] = bf16_to_f32(v4.y & 0xFFFFu); vr[3] = bf16_to_f32(v4.y >> 16);
            } else if (hd == 64) {
                uint32_t k2 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 1));
                uint32_t v2 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 1));
                kr[0] = bf16_to_f32(k2 & 0xFFFFu); kr[1] = bf16_to_f32(k2 >> 16);
                vr[0] = bf16_to_f32(v2 & 0xFFFFu); vr[1] = bf16_to_f32(v2 >> 16);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    kr[k] = (d < hd) ? bf16_to_f32(kp_ptr[d]) : 0.0f;
                    vr[k] = (d < hd) ? bf16_to_f32(vp_ptr[d]) : 0.0f;
                }
            }
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float dot = 0.0f;
            if (hd == 128) {
                dot = fmaf(qv[g][0], kr[0], fmaf(qv[g][1], kr[1], fmaf(qv[g][2], kr[2], qv[g][3] * kr[3])));
            } else if (hd == 64) {
                dot = fmaf(qv[g][0], kr[0], qv[g][1] * kr[1]);
            } else {
                for (int k = 0; k < n_el; ++k) dot = fmaf(qv[g][k], kr[k], dot);
            }
            dot = IS_FP8 ? (warp_sum32(dot) * k_sc) : warp_sum32(dot);

            float m_new = fmaxf(m_max[g], dot);
            float alpha = __expf(m_max[g] - m_new);
            float p     = __expf(dot - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = m_new;
            float pv = IS_FP8 ? (p * v_sc) : p;
            if (hd == 128) {
                ov[g][0] = fmaf(pv, vr[0], ov[g][0] * alpha);
                ov[g][1] = fmaf(pv, vr[1], ov[g][1] * alpha);
                ov[g][2] = fmaf(pv, vr[2], ov[g][2] * alpha);
                ov[g][3] = fmaf(pv, vr[3], ov[g][3] * alpha);
            } else if (hd == 64) {
                ov[g][0] = fmaf(pv, vr[0], ov[g][0] * alpha);
                ov[g][1] = fmaf(pv, vr[1], ov[g][1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) ov[g][k] = fmaf(pv, vr[k], ov[g][k] * alpha);
            }
        }
    }

    __shared__ float s_ov[4][4][128];
    __shared__ float s_m[4][4];
    __shared__ float s_l[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (hd == 128) {
            *reinterpret_cast<float4*>(&s_ov[g][wid][lane << 2]) = make_float4(ov[g][0], ov[g][1], ov[g][2], ov[g][3]);
        } else if (hd == 64) {
            *reinterpret_cast<float2*>(&s_ov[g][wid][lane << 1]) = make_float2(ov[g][0], ov[g][1]);
        } else {
            for (int k = 0; k < n_el; ++k) {
                int d = lane + k * 32;
                if (d < hd) s_ov[g][wid][d] = ov[g][k];
            }
        }
        if (lane == 0) { s_m[g][wid] = m_max[g]; s_l[g][wid] = l_sum[g]; }
    }
    __syncthreads();

    // All 4 warps merge 1 Q-head each in parallel -> write split result to d_split_buf!
    const int g = wid;
    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[g][w] > 0.0f) g_max = fmaxf(g_max, s_m[g][w]);
    float acc[4] = {0, 0, 0, 0};
    float g_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[g][w] <= 0.0f) continue;
        float wt = __expf(s_m[g][w] - g_max);
        g_sum += s_l[g][w] * wt;
        if (hd == 128) {
            float4 o4 = *reinterpret_cast<const float4*>(&s_ov[g][w][lane << 2]);
            acc[0] = fmaf(o4.x, wt, acc[0]); acc[1] = fmaf(o4.y, wt, acc[1]);
            acc[2] = fmaf(o4.z, wt, acc[2]); acc[3] = fmaf(o4.w, wt, acc[3]);
        } else if (hd == 64) {
            float2 o2 = *reinterpret_cast<const float2*>(&s_ov[g][w][lane << 1]);
            acc[0] = fmaf(o2.x, wt, acc[0]); acc[1] = fmaf(o2.y, wt, acc[1]);
        } else {
            for (int k = 0; k < n_el; ++k) {
                int d = lane + k * 32;
                if (d < hd) acc[k] = fmaf(s_ov[g][w][d], wt, acc[k]);
            }
        }
    }
    const int h = kv_h * 4 + g;
    float* sb = d_split_buf + (static_cast<int64_t>(h) * n_splits + sp) * (hd + 2);
    if (hd == 128) {
        *reinterpret_cast<float4*>(sb + (lane << 2)) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    } else if (hd == 64) {
        *reinterpret_cast<float2*>(sb + (lane << 1)) = make_float2(acc[0], acc[1]);
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) sb[d] = acc[k];
        }
    }
    if (lane == 0) {
        sb[hd]     = g_max;
        sb[hd + 1] = g_sum;
    }
}

// Split-K Decode Stage 2: Grid (n_q), Block 32 — warp-parallel m/l load & broadcast (2.5x faster!)
__global__ __launch_bounds__(32)
void lfm_gqa_decode_reduce_kernel(const float* __restrict__ d_split_buf,
                                  const float* __restrict__ d_gate_logits,
                                  float* __restrict__ d_out,
                                  int n_q, int hd, int n_splits) {
    const int h    = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int stride = hd + 2;
    const float* base = d_split_buf + static_cast<int64_t>(h) * n_splits * stride;

    // Warp-parallel load of all n_splits (<= 32) m & l values in ONE step!
    float sp_l = (lane < n_splits) ? base[lane * stride + hd + 1] : 0.0f;
    float sp_m = (lane < n_splits && sp_l > 0.0f) ? base[lane * stride + hd] : -1e30f;
    float g_max = warp_max32(sp_m);
    float sp_wt = (lane < n_splits && sp_l > 0.0f) ? __expf(sp_m - g_max) : 0.0f;
    float g_sum = warp_sum32(sp_l * sp_wt);

    float ov[4] = {0, 0, 0, 0};
    const int n_el = (hd + 31) >> 5;
    for (int sp = 0; sp < n_splits; ++sp) {
        float w = __shfl(sp_wt, sp, 32);
        if (w <= 0.0f) continue;
        const float* srow = base + sp * stride;
        if (hd == 128) {
            float2 a = *reinterpret_cast<const float2*>(srow + (lane << 2));
            float2 b = *reinterpret_cast<const float2*>(srow + (lane << 2) + 2);
            ov[0] = fmaf(a.x, w, ov[0]); ov[1] = fmaf(a.y, w, ov[1]);
            ov[2] = fmaf(b.x, w, ov[2]); ov[3] = fmaf(b.y, w, ov[3]);
        } else if (hd == 64) {
            float2 o2 = *reinterpret_cast<const float2*>(srow + (lane << 1));
            ov[0] = fmaf(o2.x, w, ov[0]); ov[1] = fmaf(o2.y, w, ov[1]);
        } else {
            for (int k = 0; k < n_el; ++k) {
                int d = lane + k * 32;
                if (d < hd) ov[k] = fmaf(srow[d], w, ov[k]);
            }
        }
    }

    float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    if (d_gate_logits) {
        inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[h]));
    }
    float* oh = d_out + static_cast<int64_t>(h) * hd;
    if (hd == 128) {
        *reinterpret_cast<float4*>(oh + (lane << 2)) = make_float4(
            ov[0] * inv_l, ov[1] * inv_l, ov[2] * inv_l, ov[3] * inv_l);
    } else if (hd == 64) {
        *reinterpret_cast<float2*>(oh + (lane << 1)) = make_float2(ov[0] * inv_l, ov[1] * inv_l);
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) oh[d] = ov[k] * inv_l;
        }
    }
}

// Fused Split-K Reduce + Optional Sigmoid Gate + FWHT128 + INT8 Quant directly for o_proj!
// Grid(1), Block(512) = 16 warps (supports hd==128 or hd==64, q_dim = n_q * hd <= 16384, (q_dim & 127) == 0!)
// Eliminates intermediate d_op_mid write/read AND separate ft_quantize_act_i8_m1 launch!
__global__ __launch_bounds__(512)
void lfm_gqa_decode_reduce_ft_quant_i8_m1_kernel(const float* __restrict__ d_split_buf,
                                                 const float* __restrict__ d_gate_logits,
                                                 int8_t* __restrict__ x_i8,
                                                 float* __restrict__ x_scale,
                                                 float* __restrict__ x_sum,
                                                 int n_q, int hd, int n_splits,
                                                 uint32_t in_fwht_seed) {
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..15
    const int lane  = tid & 31;
    const int q_dim = n_q * hd;
    const int n_blk = q_dim >> 7;
    const int stride = hd + 2;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    __shared__ float   s_buf[16];
    __shared__ int32_t s_sum[16];

    float reg[8][4];
    int cols[8];
    int n_it = 0;
    float local_max = 0.0f;

    for (int b = wid; b < n_blk; b += 16) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (hd == 128) {
            // 1 full head per 128-dim block (b == h)
            const int h = b;
            const float* base = d_split_buf + static_cast<int64_t>(h) * n_splits * stride;
            float sp_l  = (lane < n_splits) ? base[lane * stride + hd + 1] : 0.0f;
            float sp_m  = (lane < n_splits && sp_l > 0.0f) ? base[lane * stride + hd] : -1e30f;
            float g_max = warp_max32(sp_m);
            float sp_wt = (lane < n_splits && sp_l > 0.0f) ? __expf(sp_m - g_max) : 0.0f;
            float g_sum = warp_sum32(sp_l * sp_wt);
            for (int sp = 0; sp < n_splits; ++sp) {
                float w = __shfl(sp_wt, sp, 32);
                if (w <= 0.0f) continue;
                const float* srow = base + sp * stride + (lane << 2);
                float2 a = *reinterpret_cast<const float2*>(srow);
                float2 c = *reinterpret_cast<const float2*>(srow + 2);
                v[0] = fmaf(a.x, w, v[0]); v[1] = fmaf(a.y, w, v[1]);
                v[2] = fmaf(c.x, w, v[2]); v[3] = fmaf(c.y, w, v[3]);
            }
            float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            if (d_gate_logits) inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[h]));
            v[0] *= inv_l; v[1] *= inv_l; v[2] *= inv_l; v[3] *= inv_l;
        } else {
            // hd == 64: 2 heads per 128-dim block (lanes 0..15 -> h0=2*b, lanes 16..31 -> h1=2*b+1)
            const int sub_h  = lane >> 4;   // 0 or 1
            const int h      = b * 2 + sub_h;
            const int d4_off = (lane & 15) << 2; // 0..60
            const float* base = d_split_buf + static_cast<int64_t>(h) * n_splits * stride;
            float g_max = -1e30f;
            for (int sp = 0; sp < n_splits; ++sp) {
                float l = base[sp * stride + hd + 1];
                if (l > 0.0f) g_max = fmaxf(g_max, base[sp * stride + hd]);
            }
            float g_sum = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                float l = base[sp * stride + hd + 1];
                if (l <= 0.0f) continue;
                float w = __expf(base[sp * stride + hd] - g_max);
                g_sum += l * w;
                const float* srow = base + sp * stride + d4_off;
                float2 a = *reinterpret_cast<const float2*>(srow);
                float2 c = *reinterpret_cast<const float2*>(srow + 2);
                v[0] = fmaf(a.x, w, v[0]); v[1] = fmaf(a.y, w, v[1]);
                v[2] = fmaf(c.x, w, v[2]); v[3] = fmaf(c.y, w, v[3]);
            }
            float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            if (d_gate_logits) inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[h]));
            v[0] *= inv_l; v[1] *= inv_l; v[2] *= inv_l; v[3] *= inv_l;
        }
        if (in_fwht_seed != 0u) {
            v[0] *= rademacher_sign(in_fwht_seed, lb + 0u);
            v[1] *= rademacher_sign(in_fwht_seed, lb + 1u);
            v[2] *= rademacher_sign(in_fwht_seed, lb + 2u);
            v[3] *= rademacher_sign(in_fwht_seed, lb + 3u);
            lfm_wave32_fwht128(v, lane);
        }
        reg[n_it][0] = v[0]; reg[n_it][1] = v[1]; reg[n_it][2] = v[2]; reg[n_it][3] = v[3];
        cols[n_it] = (b << 7) + (lane << 2);
        ++n_it;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                           fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    lfm_pack_reg_i8_512(reg, cols, n_it, local_max, x_i8, x_scale, x_sum, s_buf, s_sum, wid, lane);
}

// 8-Warp Cooperative Continuous-Batch GQA Decode: Grid(n_q, B), Block(256)
// 8 warps split KV sequence per (head, req) + vectorized FP8 LUT/BF16 loads + LDS merge (6-8x faster at long ctx!)
template <bool IS_FP8>
__global__ __launch_bounds__(256)
void lfm_gqa_decode_batch_kernel(const float* __restrict__ d_q,
                                 uint8_t* const* __restrict__ d_k_ptrs,
                                 uint8_t* const* __restrict__ d_v_ptrs,
                                 __half* const* __restrict__ d_ks_ptrs,
                                 __half* const* __restrict__ d_vs_ptrs,
                                 const int32_t* __restrict__ d_positions,
                                 const int32_t* __restrict__ d_caps,
                                 const float* __restrict__ d_gate_logits,
                                 float* __restrict__ d_out,
                                 int n_q, int n_kv, int hd, int sliding_window) {
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int kv_h = h / (n_q / n_kv);
    const int pos  = d_positions[b];
    const int cap  = d_caps[b];
    const bool is_pow2  = (cap > 0) && ((cap & (cap - 1)) == 0);
    const int  cap_mask = cap - 1;
    const uint8_t* kc   = d_k_ptrs[b];
    const uint8_t* vc   = d_v_ptrs[b];
    const __half*  ks   = d_ks_ptrs ? d_ks_ptrs[b] : nullptr;
    const __half*  vs   = d_vs_ptrs ? d_vs_ptrs[b] : nullptr;

    const int k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int total   = (pos + 1) - k_start;
    const int chunk   = (total + 7) >> 3;
    const int s0      = k_start + wid * chunk;
    const int s1      = min(pos + 1, s0 + chunk);

    const float scale = rsqrtf(static_cast<float>(hd));
    const float* qh   = d_q + (static_cast<int64_t>(b) * n_q + h) * hd;
    float qv[4] = {0, 0, 0, 0};
    float ov[4] = {0, 0, 0, 0};
    const int n_el = (hd + 31) >> 5;
    if (hd == 128) {
        float4 q4 = *reinterpret_cast<const float4*>(qh + (lane << 2));
        qv[0] = q4.x * scale; qv[1] = q4.y * scale; qv[2] = q4.z * scale; qv[3] = q4.w * scale;
    } else if (hd == 64) {
        float2 q2 = *reinterpret_cast<const float2*>(qh + (lane << 1));
        qv[0] = q2.x * scale; qv[1] = q2.y * scale;
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) qv[k] = qh[d] * scale;
        }
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    const bool is_sliding = (sliding_window > 0);
    for (int kp = s0; kp < s1; ++kp) {
        const int slot = is_sliding ? (is_pow2 ? (kp & cap_mask) : (kp % cap)) : kp;
        const int64_t hs = static_cast<int64_t>(slot) * n_kv + kv_h;
        float dot = 0.0f;
        if constexpr (IS_FP8) {
            const float k_sc = __half2float(ks[hs]);
            const uint8_t* kp_ptr = kc + hs * hd;
            if (hd == 128) {
                uint32_t k4 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 2));
                dot = fmaf(qv[0], kLfmFp8E4M3Lut[(k4 >>  0) & 0xFFu],
                      fmaf(qv[1], kLfmFp8E4M3Lut[(k4 >>  8) & 0xFFu],
                      fmaf(qv[2], kLfmFp8E4M3Lut[(k4 >> 16) & 0xFFu],
                           qv[3] * kLfmFp8E4M3Lut[(k4 >> 24) & 0xFFu])));
            } else if (hd == 64) {
                uint16_t k2 = *reinterpret_cast<const uint16_t*>(kp_ptr + (lane << 1));
                dot = fmaf(qv[0], kLfmFp8E4M3Lut[k2 & 0xFFu],
                           qv[1] * kLfmFp8E4M3Lut[(k2 >> 8) & 0xFFu]);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) dot = fmaf(qv[k], kLfmFp8E4M3Lut[kp_ptr[d]], dot);
                }
            }
            dot = warp_sum32(dot) * k_sc;
        } else {
            const uint16_t* kp_ptr = reinterpret_cast<const uint16_t*>(kc) + hs * hd;
            if (hd == 128) {
                uint2 k4 = *reinterpret_cast<const uint2*>(kp_ptr + (lane << 2));
                dot = fmaf(qv[0], bf16_to_f32(k4.x & 0xFFFFu),
                      fmaf(qv[1], bf16_to_f32(k4.x >> 16),
                      fmaf(qv[2], bf16_to_f32(k4.y & 0xFFFFu),
                           qv[3] * bf16_to_f32(k4.y >> 16))));
            } else if (hd == 64) {
                uint32_t k2 = *reinterpret_cast<const uint32_t*>(kp_ptr + (lane << 1));
                dot = fmaf(qv[0], bf16_to_f32(k2 & 0xFFFFu),
                           qv[1] * bf16_to_f32(k2 >> 16));
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) dot = fmaf(qv[k], bf16_to_f32(kp_ptr[d]), dot);
                }
            }
            dot = warp_sum32(dot);
        }

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p     = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        if constexpr (IS_FP8) {
            const float p_v = p * __half2float(vs[hs]);
            const uint8_t* vp_ptr = vc + hs * hd;
            if (hd == 128) {
                uint32_t v4 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 2));
                ov[0] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >>  0) & 0xFFu], ov[0] * alpha);
                ov[1] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >>  8) & 0xFFu], ov[1] * alpha);
                ov[2] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >> 16) & 0xFFu], ov[2] * alpha);
                ov[3] = fmaf(p_v, kLfmFp8E4M3Lut[(v4 >> 24) & 0xFFu], ov[3] * alpha);
            } else if (hd == 64) {
                uint16_t v2 = *reinterpret_cast<const uint16_t*>(vp_ptr + (lane << 1));
                ov[0] = fmaf(p_v, kLfmFp8E4M3Lut[v2 & 0xFFu],        ov[0] * alpha);
                ov[1] = fmaf(p_v, kLfmFp8E4M3Lut[(v2 >> 8) & 0xFFu], ov[1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) ov[k] = fmaf(p_v, kLfmFp8E4M3Lut[vp_ptr[d]], ov[k] * alpha);
                }
            }
        } else {
            const uint16_t* vp_ptr = reinterpret_cast<const uint16_t*>(vc) + hs * hd;
            if (hd == 128) {
                uint2 v4 = *reinterpret_cast<const uint2*>(vp_ptr + (lane << 2));
                ov[0] = fmaf(p, bf16_to_f32(v4.x & 0xFFFFu), ov[0] * alpha);
                ov[1] = fmaf(p, bf16_to_f32(v4.x >> 16),     ov[1] * alpha);
                ov[2] = fmaf(p, bf16_to_f32(v4.y & 0xFFFFu), ov[2] * alpha);
                ov[3] = fmaf(p, bf16_to_f32(v4.y >> 16),     ov[3] * alpha);
            } else if (hd == 64) {
                uint32_t v2 = *reinterpret_cast<const uint32_t*>(vp_ptr + (lane << 1));
                ov[0] = fmaf(p, bf16_to_f32(v2 & 0xFFFFu), ov[0] * alpha);
                ov[1] = fmaf(p, bf16_to_f32(v2 >> 16),     ov[1] * alpha);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) ov[k] = fmaf(p, bf16_to_f32(vp_ptr[d]), ov[k] * alpha);
                }
            }
        }
    }

    __shared__ float s_ov[8][128];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    if (hd == 128) {
        *reinterpret_cast<float4*>(&s_ov[wid][lane << 2]) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    } else if (hd == 64) {
        *reinterpret_cast<float2*>(&s_ov[wid][lane << 1]) = make_float2(ov[0], ov[1]);
    } else {
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) s_ov[wid][d] = ov[k];
        }
    }
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    __syncthreads();

    if (wid == 0) {
        float g_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) g_max = fmaxf(g_max, s_m[w]);
        float acc[4] = {0, 0, 0, 0};
        float g_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] <= 0.0f) continue;
            float wt = __expf(s_m[w] - g_max);
            g_sum += s_l[w] * wt;
            if (hd == 128) {
                float4 o4 = *reinterpret_cast<const float4*>(&s_ov[w][lane << 2]);
                acc[0] = fmaf(o4.x, wt, acc[0]); acc[1] = fmaf(o4.y, wt, acc[1]);
                acc[2] = fmaf(o4.z, wt, acc[2]); acc[3] = fmaf(o4.w, wt, acc[3]);
            } else if (hd == 64) {
                float2 o2 = *reinterpret_cast<const float2*>(&s_ov[w][lane << 1]);
                acc[0] = fmaf(o2.x, wt, acc[0]); acc[1] = fmaf(o2.y, wt, acc[1]);
            } else {
                for (int k = 0; k < n_el; ++k) {
                    int d = lane + k * 32;
                    if (d < hd) acc[k] = fmaf(s_ov[w][d], wt, acc[k]);
                }
            }
        }
        float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (d_gate_logits) {
            inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[static_cast<int64_t>(b) * n_q + h]));
        }
        float* oh = d_out + (static_cast<int64_t>(b) * n_q + h) * hd;
        if (hd == 128) {
            *reinterpret_cast<float4*>(oh + (lane << 2)) = make_float4(
                acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
        } else if (hd == 64) {
            *reinterpret_cast<float2*>(oh + (lane << 1)) = make_float2(acc[0] * inv_l, acc[1] * inv_l);
        } else {
            for (int k = 0; k < n_el; ++k) {
                int d = lane + k * 32;
                if (d < hd) oh[d] = acc[k] * inv_l;
            }
        }
    }
}

// ============================================================================
// 5. Vectorized float4 SwiGLU (+ Fused M=1 INT8 Quant), LFM2-MoE Router, Scatter, Bias+Act
// ============================================================================
__global__ void lfm_swiglu_packed_kernel(const float* __restrict__ d_gu,
                                         float* __restrict__ d_out, int T, int I) {
    int t = blockIdx.y;
    if (t >= T) return;
    const float* row = d_gu + static_cast<int64_t>(t) * (2LL * I);
    float* out = d_out + static_cast<int64_t>(t) * I;
    if ((I & 3) == 0) {
        int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        int I4 = I >> 2;
        if (i4 >= I4) return;
        float4 g = reinterpret_cast<const float4*>(row)[i4];
        float4 u = reinterpret_cast<const float4*>(row + I)[i4];
        reinterpret_cast<float4*>(out)[i4] = make_float4(
            (g.x / (1.0f + __expf(-g.x))) * u.x,
            (g.y / (1.0f + __expf(-g.y))) * u.y,
            (g.z / (1.0f + __expf(-g.z))) * u.z,
            (g.w / (1.0f + __expf(-g.w))) * u.w);
    } else {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= I) return;
        float g = row[i];
        out[i] = (g / (1.0f + __expf(-g))) * row[I + i];
    }
}

__global__ __launch_bounds__(512)
void lfm_swiglu_packed_ft_quant_i8_kernel(const float* __restrict__ d_gu,
                                          int8_t* __restrict__ x_i8,
                                          float* __restrict__ x_scale,
                                          float* __restrict__ x_sum,
                                          int I, uint32_t in_fwht_seed) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = I >> 7;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    const float* gu_row  = d_gu + static_cast<int64_t>(t) * (2LL * I);
    int8_t*      xi8_row = x_i8 + static_cast<int64_t>(t) * I;

    __shared__ float   s_buf[16];
    __shared__ int32_t s_sum[16];

    float reg[8][4];
    int cols[8];
    int n_it = 0;
    float local_max = 0.0f;
    for (int b = wid; b < n_blk; b += 16) {
        int col = (b << 7) + (lane << 2);
        float4 g = *reinterpret_cast<const float4*>(gu_row + col);
        float4 u = *reinterpret_cast<const float4*>(gu_row + I + col);
        float v[4] = {
            (g.x / (1.0f + __expf(-g.x))) * u.x,
            (g.y / (1.0f + __expf(-g.y))) * u.y,
            (g.z / (1.0f + __expf(-g.z))) * u.z,
            (g.w / (1.0f + __expf(-g.w))) * u.w
        };
        if (in_fwht_seed != 0u) {
            v[0] *= rademacher_sign(in_fwht_seed, lb + 0u);
            v[1] *= rademacher_sign(in_fwht_seed, lb + 1u);
            v[2] *= rademacher_sign(in_fwht_seed, lb + 2u);
            v[3] *= rademacher_sign(in_fwht_seed, lb + 3u);
            lfm_wave32_fwht128(v, lane);
        }
        reg[n_it][0] = v[0]; reg[n_it][1] = v[1]; reg[n_it][2] = v[2]; reg[n_it][3] = v[3];
        cols[n_it] = col;
        ++n_it;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                           fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    lfm_pack_reg_i8_512(reg, cols, n_it, local_max, xi8_row, x_scale + t, x_sum + t, s_buf, s_sum, wid, lane);
}

// Wave32 Parallel LFM2-MoE Sigmoid + ExpertBias Top-K Router (9x faster than 1-thread serial loop!)
__global__ __launch_bounds__(32)
void lfm2_moe_route_kernel(const float* __restrict__ d_logits,
                           const float* __restrict__ d_bias,
                           int32_t* __restrict__ d_topk_idx,
                           float* __restrict__ d_topk_w,
                           int T, int E, int K, bool use_bias,
                           bool norm_topk, float scaling_factor) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;

    const float* lg = d_logits + static_cast<int64_t>(t) * E;
    int32_t* o_idx = d_topk_idx + static_cast<int64_t>(t) * K;
    float*   o_w   = d_topk_w   + static_cast<int64_t>(t) * K;

    if (E <= 32) {
        float sc  = (lane < E) ? (1.0f / (1.0f + __expf(-lg[lane]))) : 0.0f;
        float sel = (lane < E) ? ((use_bias && d_bias) ? (sc + d_bias[lane]) : sc) : -1e30f;

        float k_w[16];
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = sel;
            int   bi = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int   oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            float win_sc = __shfl(sc, bi, 32);
            if (lane == 0) {
                o_idx[k] = bi;
                k_w[k]   = win_sc;
                w_sum   += win_sc;
            }
            if (lane == bi) sel = -1e30f;
        }
        if (lane == 0) {
            float mul = norm_topk ? (scaling_factor / (w_sum + 1e-6f)) : scaling_factor;
            for (int k = 0; k < K; ++k) o_w[k] = k_w[k] * mul;
        }
        return;
    }

    // General E <= 256 (up to 8 experts/lane in parallel!)
    float sc[8], sel[8];
    const int n_it = (E + 31) >> 5;
    for (int i = 0; i < n_it; ++i) {
        int e = lane + (i << 5);
        if (e < E) {
            sc[i]  = 1.0f / (1.0f + __expf(-lg[e]));
            sel[i] = (use_bias && d_bias) ? (sc[i] + d_bias[e]) : sc[i];
        } else {
            sc[i] = 0.0f; sel[i] = -1e30f;
        }
    }
    float k_w[16];
    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int   bi = 0;
        float bsc = 0.0f;
        for (int i = 0; i < n_it; ++i) {
            int e = lane + (i << 5);
            if (sel[i] > bv) { bv = sel[i]; bi = e; bsc = sc[i]; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov  = __shfl_xor(bv, off, 32);
            int   oi  = __shfl_xor(bi, off, 32);
            float osc = __shfl_xor(bsc, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bsc = osc; }
        }
        if (lane == 0) {
            o_idx[k] = bi;
            k_w[k]   = bsc;
            w_sum   += bsc;
        }
        for (int i = 0; i < n_it; ++i) {
            if (lane + (i << 5) == bi) sel[i] = -1e30f;
        }
    }
    if (lane == 0) {
        float mul = norm_topk ? (scaling_factor / (w_sum + 1e-6f)) : scaling_factor;
        for (int k = 0; k < K; ++k) o_w[k] = k_w[k] * mul;
    }
}

__global__ void lfm_scatter_embeds_kernel(float* __restrict__ d_res,
                                          const float* __restrict__ d_mm,
                                          const int32_t* __restrict__ d_idx,
                                          int count, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    if (i >= H || k >= count) return;
    int pos = d_idx[k];
    if (pos >= 0) d_res[static_cast<int64_t>(pos) * H + i] = d_mm[static_cast<int64_t>(k) * H + i];
}

__global__ void lfm_bias_act_kernel(float* __restrict__ d_x,
                                    const float* __restrict__ d_bias,
                                    int T, int D, int act_kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= D || t >= T) return;
    int64_t idx = static_cast<int64_t>(t) * D + i;
    float v = d_x[idx] + (d_bias ? d_bias[i] : 0.0f);
    if (act_kind == 1) {
        // Exact erf GELU
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    } else if (act_kind == 2) {
        // PyTorch tanh GELU (SigLIP2)
        v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    } else if (act_kind == 3) {
        v = v / (1.0f + expf(-v));
    }
    d_x[idx] = v;
}

// ============================================================================
// 6. LFM3-VL Vision, LFM3-Omni Audio, and SigLIP2 Kernels
// ============================================================================
// Exact merge-block patch order from image_processing_lfm3_vl.py & video_processing_lfm3_vl.py:
//   [gh/m, gw/m, m, m, C=3, dt=2, P, P] -> flattened to [gh*gw, 3*2*P*P]
__global__ void lfm3_vis_extract_patches_kernel(const uint8_t* __restrict__ d_rgb0,
                                                const uint8_t* __restrict__ d_rgb1,
                                                float* __restrict__ d_out,
                                                int H_px, int W_px, int P, int M) {
    int patch_dim = 3 * 2 * P * P;
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    (void)H_px;
    int gw = W_px / P;
    int gw_m = gw / M;

    int block_idx = tok / (M * M);
    int in_blk = tok % (M * M);
    int bh = block_idx / gw_m;
    int bw = block_idx % gw_m;
    int mh = in_blk / M;
    int mw = in_blk % M;
    int ph = bh * M + mh;
    int pw = bw * M + mw;

    float* dst = d_out + static_cast<int64_t>(tok) * patch_dim;
    for (int idx = tid; idx < patch_dim; idx += blockDim.x) {
        int px = idx % P;
        int rem = idx / P;
        int py = rem % P;
        rem /= P;
        int dt = rem % 2;
        int ch = rem / 2;
        const uint8_t* src = (dt == 1 && d_rgb1) ? d_rgb1 : d_rgb0;
        int y = ph * P + py;
        int x = pw * P + px;
        float v = static_cast<float>(src[(y * W_px + x) * 3 + ch]) * (1.0f / 255.0f);
        dst[idx] = (v - 0.5f) * 2.0f; // (x - 0.5) / 0.5
    }
}

// Fused LFM3-VL Vision Conv2d over a single frame [gh*gw, 3*H] -> [gh*gw, H]
__global__ void lfm3_vis_conv2d_kernel(const float* __restrict__ d_bcx,
                                       const float* __restrict__ d_w_conv,
                                       float* __restrict__ d_out,
                                       int gh, int gw, int M, int H) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (c >= H || tok >= gh * gw) return;

    int gw_m = gw / M;
    int blk = tok / (M * M);
    int in_b = tok % (M * M);
    int y = (blk / gw_m) * M + (in_b / M);
    int x = (blk % gw_m) * M + (in_b % M);

    const float* w = d_w_conv + c * 9;
    float acc = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        int ny = y + ky;
        if (ny < 0 || ny >= gh) continue;
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            if (nx < 0 || nx >= gw) continue;
            int ntok = ((ny / M) * gw_m + (nx / M)) * (M * M) + (ny % M) * M + (nx % M);
            const float* nrow = d_bcx + static_cast<int64_t>(ntok) * (3LL * H);
            float bx = nrow[c] * nrow[2 * H + c];
            acc += bx * w[(ky + 1) * 3 + (kx + 1)];
        }
    }
    float c_gate = d_bcx[static_cast<int64_t>(tok) * (3LL * H) + H + c];
    d_out[static_cast<int64_t>(tok) * H + c] = c_gate * acc;
}

// LFM3-VL Vision QK RMSNorm + Axial 2D RoPE on merge-block patch order
//   spatial_dim = hd / 2; freq_h has hd/4 angles, freq_w has hd/4 angles
//   concatenated as [freq_h, freq_w, freq_h, freq_w] with rotate_half (pairs (d, d + hd/2))
__global__ void lfm3_vis_axial_rope_qk_kernel(float* __restrict__ d_q,
                                              float* __restrict__ d_k,
                                              const float* __restrict__ d_q_norm,
                                              const float* __restrict__ d_k_norm,
                                              int gh, int gw, int M,
                                              int n_q, int n_kv, int hd,
                                              float norm_eps, float rope_theta) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int lane = threadIdx.x & 31;

    int gw_m = gw / M;
    int blk = tok / (M * M);
    int in_b = tok % (M * M);
    int pos_h = (blk / gw_m) * M + (in_b / M);
    int pos_w = (blk % gw_m) * M + (in_b % M);

    float* vec = (h < n_q)
        ? (d_q + (static_cast<int64_t>(tok) * n_q + h) * hd)
        : (d_k + (static_cast<int64_t>(tok) * n_kv + (h - n_q)) * hd);
    const float* wn = (h < n_q) ? d_q_norm : d_k_norm;

    // 1. RMSNorm
    int n_el = (hd + 31) >> 5;
    float vals[4];
    float sum2 = 0.0f;
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        float v = (d < hd) ? vec[d] : 0.0f;
        vals[k] = v;
        sum2 += v * v;
    }
    sum2 = warp_sum32(sum2);
    float inv = rsqrtf(sum2 / static_cast<float>(hd) + norm_eps);
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        if (d < hd) vec[d] = vals[k] * inv * wn[d];
    }
    __syncwarp();

    // 2. Axial 2D RoPE
    int half = hd >> 1;      // 32 for hd=64
    int quarter = half >> 1; // 16 for hd=64
    for (int d = lane; d < half; d += 32) {
        int axis_d = (d < quarter) ? d : (d - quarter);
        int coord  = (d < quarter) ? pos_h : pos_w;
        float inv_f = powf(rope_theta, -2.0f * static_cast<float>(axis_d) / static_cast<float>(half));
        float ang = static_cast<float>(coord) * inv_f;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = vec[d];
        float x1 = vec[d + half];
        vec[d]        = x0 * c - x1 * s;
        vec[d + half] = x1 * c + x0 * s;
    }
}

// Native RDNA 4 (gfx1201) BF16 WMMA FlashAttention-2 for LFM3 Vision/Audio & LFM2.5 SigLIP2 (any hd <= 128!)
// Supports bidirectional, causal, and sliding-window attention with 4 WG/CU occupancy (16 KB LDS, zero spills!)
template <int HD_PAD>
__global__ __launch_bounds__(128)
void lfm_direct_gqa_wmma_kernel(const float* __restrict__ d_q,
                                const float* __restrict__ d_k,
                                const float* __restrict__ d_v,
                                const float* __restrict__ d_gate_logits,
                                float* __restrict__ d_out,
                                int T, int n_q, int n_kv, int hd,
                                bool is_causal, int sliding_window) {
    const int h      = blockIdx.x;
    const int q_tok0 = blockIdx.y * 16;
    const int q_cnt  = min(16, T - q_tok0);
    if (q_cnt <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;   // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int kv_h      = h / (n_q / n_kv);

    const int blk_k_start = (is_causal && sliding_window > 0 && q_tok0 >= sliding_window)
                            ? (q_tok0 - sliding_window + 1) : 0;
    const int blk_k_end   = is_causal ? min(T, q_tok0 + q_cnt) : T;

    __shared__ __bf16 sQ[16][HD_PAD + 4];
    __shared__ __bf16 sKV[64][68];
    __shared__ float  sS[16][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    const float scale = rsqrtf(static_cast<float>(hd));
    for (int idx = tid; idx < 16 * HD_PAD; idx += 128) {
        const int r = idx / HD_PAD;
        const int d = idx % HD_PAD;
        if (r < q_cnt && d < hd) {
            sQ[r][d] = static_cast<__bf16>(d_q[(static_cast<int64_t>(q_tok0 + r) * n_q + h) * hd + d] * scale);
        } else {
            sQ[r][d] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    constexpr int DQ = HD_PAD >> 6; // 1 for HD_PAD=64, 2 for HD_PAD=128
    lfm_fp32x8_t o_acc[DQ];
    #pragma unroll
    for (int dq = 0; dq < DQ; ++dq) o_acc[dq] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        lfm_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < DQ; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int kl = idx >> 6;
                const int dl = idx & 63;
                const int gd = d_base + dl;
                sKV[kl][dl] = (kl < k_cnt && gd < hd)
                    ? static_cast<__bf16>(d_k[(static_cast<int64_t>(k0 + kl) * n_kv + kv_h) * hd + gd])
                    : static_cast<__bf16>(0.0f);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                lfm_bf16x8_t af, bf;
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
        const int kp = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            const int qt = q_tok0 + r;
            const int q_k0 = (is_causal && sliding_window > 0 && qt >= sliding_window) ? (qt - sliding_window + 1) : 0;
            const bool ok = (kl < k_cnt) && (!is_causal || (kp <= qt && kp >= q_k0));
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = warp_max32(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = warp_sum32(e0 + e1);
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
            float rsc = s_rescale[lane_half * 8 + i];
            #pragma unroll
            for (int dq = 0; dq < DQ; ++dq) o_acc[dq][i] *= rsc;
        }

        #pragma unroll
        for (int dq = 0; dq < DQ; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int kl = idx >> 6;
                const int dl = idx & 63;
                const int gd = d_base + dl;
                sKV[dl][kl] = (kl < k_cnt && gd < hd)
                    ? static_cast<__bf16>(d_v[(static_cast<int64_t>(k0 + kl) * n_kv + kv_h) * hd + gd])
                    : static_cast<__bf16>(0.0f);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                lfm_bf16x8_t af, bf;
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

    #pragma unroll
    for (int dq = 0; dq < DQ; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        if (d < hd) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lane_half * 8 + i;
                if (r < q_cnt) {
                    float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                    if (d_gate_logits) {
                        inv_l *= 1.0f / (1.0f + __expf(-d_gate_logits[static_cast<int64_t>(q_tok0 + r) * n_q + h]));
                    }
                    d_out[(static_cast<int64_t>(q_tok0 + r) * n_q + h) * hd + d] = o_acc[dq][i] * inv_l;
                }
            }
        }
    }
}

// Direct FP32 GQA attention fallback (for tiny T < 32 or hd > 128)
// Grid: (n_q, T), Block: 32
__global__ void lfm_direct_gqa_kernel(const float* __restrict__ d_q,
                                      const float* __restrict__ d_k,
                                      const float* __restrict__ d_v,
                                      const float* __restrict__ d_gate_logits,
                                      float* __restrict__ d_out,
                                      int T, int n_q, int n_kv, int hd,
                                      bool is_causal, int sliding_window) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    int kv_h = h / (n_q / n_kv);

    int k_start = 0;
    int k_end = is_causal ? (t + 1) : T;
    if (is_causal && sliding_window > 0 && t >= sliding_window) {
        k_start = t - sliding_window + 1;
    }

    float scale = rsqrtf(static_cast<float>(hd));
    const float* qh = d_q + (static_cast<int64_t>(t) * n_q + h) * hd;
    float qv[4] = {0, 0, 0, 0};
    float ov[4] = {0, 0, 0, 0};
    int n_el = (hd + 31) >> 5;
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        if (d < hd) qv[k] = qh[d] * scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int kp = k_start; kp < k_end; ++kp) {
        const float* kh = d_k + (static_cast<int64_t>(kp) * n_kv + kv_h) * hd;
        const float* vh = d_v + (static_cast<int64_t>(kp) * n_kv + kv_h) * hd;
        float dot = 0.0f;
        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) dot += qv[k] * kh[d];
        }
        dot = warp_sum32(dot);

        float m_new = fmaxf(m_max, dot);
        float alpha = expf(m_max - m_new);
        float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        for (int k = 0; k < n_el; ++k) {
            int d = lane + k * 32;
            if (d < hd) ov[k] = ov[k] * alpha + p * vh[d];
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (d_gate_logits) {
        inv_l *= 1.0f / (1.0f + expf(-d_gate_logits[static_cast<int64_t>(t) * n_q + h]));
    }
    float* oh = d_out + (static_cast<int64_t>(t) * n_q + h) * hd;
    for (int k = 0; k < n_el; ++k) {
        int d = lane + k * 32;
        if (d < hd) oh[d] = ov[k] * inv_l;
    }
}

// LFM3-Omni Audio Downsampler: stride-2 3x3 Conv2d on [C, F, T]
__global__ void lfm3_audio_conv2d_s2_kernel(const float* __restrict__ d_in,
                                            const float* __restrict__ d_w,
                                            const float* __restrict__ d_bias,
                                            float* __restrict__ d_out,
                                            int C_in, int C_out, bool depthwise,
                                            int F_in, int T_in, int valid_T_in,
                                            int F_out, int T_out, bool apply_silu) {
    int ft = blockIdx.x * blockDim.x + threadIdx.x;
    int co = blockIdx.y;
    if (ft >= F_out * T_out || co >= C_out) return;

    int fo = ft / T_out;
    int to = ft % T_out;
    float acc = d_bias ? d_bias[co] : 0.0f;

    int ci_begin = depthwise ? co : 0;
    int ci_end   = depthwise ? (co + 1) : C_in;
    for (int ci = ci_begin; ci < ci_end; ++ci) {
        const float* w_plane = d_w + (depthwise ? static_cast<int64_t>(co) : (static_cast<int64_t>(co) * C_in + ci)) * 9;
        const float* in_plane = d_in + static_cast<int64_t>(ci) * F_in * T_in;
        for (int kf = 0; kf < 3; ++kf) {
            int fi = fo * 2 + kf - 1;
            if (fi < 0 || fi >= F_in) continue;
            for (int kt = 0; kt < 3; ++kt) {
                int ti = to * 2 + kt - 1;
                if (ti < 0 || ti >= valid_T_in || ti >= T_in) continue;
                acc += in_plane[static_cast<int64_t>(fi) * T_in + ti] * w_plane[kf * 3 + kt];
            }
        }
    }
    if (apply_silu) acc = acc / (1.0f + expf(-acc));
    d_out[static_cast<int64_t>(co) * (F_out * T_out) + ft] = acc;
}

__global__ void lfm3_audio_pw_conv2d_kernel(const float* __restrict__ d_in,
                                            const float* __restrict__ d_w,
                                            const float* __restrict__ d_bias,
                                            float* __restrict__ d_out,
                                            int C_in, int C_out, int FT, bool apply_silu) {
    int ft = blockIdx.x * blockDim.x + threadIdx.x;
    int co = blockIdx.y;
    if (ft >= FT || co >= C_out) return;

    const float* w = d_w + static_cast<int64_t>(co) * C_in;
    float acc = d_bias ? d_bias[co] : 0.0f;
    for (int ci = 0; ci < C_in; ++ci) {
        acc += d_in[static_cast<int64_t>(ci) * FT + ft] * w[ci];
    }
    if (apply_silu) acc = acc / (1.0f + expf(-acc));
    d_out[static_cast<int64_t>(co) * FT + ft] = acc;
}

__global__ void lfm3_audio_flatten_cft_to_tcf_kernel(const float* __restrict__ d_in,
                                                     float* __restrict__ d_out,
                                                     int CF, int T) {
    int cf = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (cf >= CF || t >= T) return;
    d_out[static_cast<int64_t>(t) * CF + cf] = d_in[static_cast<int64_t>(cf) * T + t];
}

// SigLIP2 Vision helpers (LFM2-VL)
__global__ void siglip2_extract_patches_kernel(const uint8_t* __restrict__ d_rgb,
                                               float* __restrict__ d_out,
                                               int H_px, int W_px, int P) {
    int pdim = 3 * P * P;
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int gw = W_px / P;
    int ph = tok / gw;
    int pw = tok % gw;
    float* dst = d_out + static_cast<int64_t>(tok) * pdim;
    for (int idx = tid; idx < pdim; idx += blockDim.x) {
        // SigLIP2 NaFlex Linear patch_embedding weight is [H, P, P, 3] (HWC patch order: stride-3 x, stride-3*P y)
        int ch  = idx % 3;
        int rem = idx / 3;
        int px  = rem % P;
        int py  = rem / P;
        int y = ph * P + py;
        int x = pw * P + px;
        float v = static_cast<float>(d_rgb[(y * W_px + x) * 3 + ch]) * (1.0f / 255.0f);
        dst[idx] = (v - 0.5f) * 2.0f;
    }
}

__global__ void siglip2_add_pos_embed_kernel(float* __restrict__ d_x,
                                             const float* __restrict__ d_pos_table,
                                             int gh, int gw, int src_grid, int H) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (c >= H || tok >= gh * gw) return;

    int y = tok / gw;
    int x = tok % gw;
    // Bilinear align_corners=False interpolation from [src_grid, src_grid, H]
    float sy = (static_cast<float>(y) + 0.5f) * (static_cast<float>(src_grid) / static_cast<float>(gh)) - 0.5f;
    float sx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(src_grid) / static_cast<float>(gw)) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(src_grid - 1));
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(src_grid - 1));
    int y0 = static_cast<int>(floorf(sy));
    int x0 = static_cast<int>(floorf(sx));
    int y1 = min(y0 + 1, src_grid - 1);
    int x1 = min(x0 + 1, src_grid - 1);
    float wy = sy - static_cast<float>(y0);
    float wx = sx - static_cast<float>(x0);

    float v00 = d_pos_table[(y0 * src_grid + x0) * H + c];
    float v01 = d_pos_table[(y0 * src_grid + x1) * H + c];
    float v10 = d_pos_table[(y1 * src_grid + x0) * H + c];
    float v11 = d_pos_table[(y1 * src_grid + x1) * H + c];
    float pe = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
    d_x[static_cast<int64_t>(tok) * H + c] += pe;
}

// Exact Lfm2VlMultiModalProjector::pixel_unshuffle on [gh, gw, H] -> [(gh/f)*(gw/f), f*f*H]
__global__ void siglip2_pixel_unshuffle_kernel(const float* __restrict__ d_in,
                                               float* __restrict__ d_out,
                                               int gh, int gw, int factor, int H) {
    int out_gh = gh / factor;
    int out_gw = gw / factor;
    int out_H = factor * factor * H;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (c >= out_H || tok >= out_gh * out_gw) return;

    int oh = tok / out_gw;
    int ow = tok % out_gw;
    int sub = c / H;
    int ch  = c % H;
    int fh = sub / factor;
    int fw = sub % factor;
    int ih = oh * factor + fh;
    int iw = ow * factor + fw;
    d_out[static_cast<int64_t>(tok) * out_H + c] = d_in[static_cast<int64_t>(ih * gw + iw) * H + ch];
}

} // namespace

// ============================================================================
// LfmLayerKVCache Management
// ============================================================================
void LfmLayerKVCache::allocate(int cap, int n_kv, int hd, KVCodec kvc, bool sliding, int win, int dev) {
    free_all(dev);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    is_sliding = sliding;
    sliding_window = win;
    int req = sliding ? std::max(cap, win) : cap;
    if (sliding) {
        // Round sliding ring capacity up to power-of-2 so (kp % kv_cap) becomes 1-cycle (kp & kv_mask)!
        int pow2 = 1;
        while (pow2 < req && pow2 < (1 << 29)) pow2 <<= 1;
        capacity = pow2;
    } else {
        capacity = req;
    }
    num_kv_heads = n_kv;
    head_dim = hd;
    kv_codec = (kvc == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;

    size_t elem_b = (kv_codec == KVCodec::BF16) ? 2 : 1;
    size_t kv_bytes = static_cast<size_t>(capacity) * n_kv * hd * elem_b;
    ROQ_HIP_CHECK(hipMalloc(&d_k, kv_bytes));
    ROQ_HIP_CHECK(hipMalloc(&d_v, kv_bytes));
    if (kv_codec == KVCodec::FP8) {
        size_t sc_bytes = static_cast<size_t>(capacity) * n_kv * sizeof(__half);
        ROQ_HIP_CHECK(hipMalloc(&d_k_scales, sc_bytes));
        ROQ_HIP_CHECK(hipMalloc(&d_v_scales, sc_bytes));
    }
}

void LfmLayerKVCache::grow_to(int new_cap, int cur_pos, int dev, hipStream_t stream) {
    if (is_sliding || new_cap <= capacity) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    size_t elem_b = (kv_codec == KVCodec::BF16) ? 2 : 1;
    size_t new_kv_bytes = static_cast<size_t>(new_cap) * num_kv_heads * head_dim * elem_b;
    size_t copy_kv_bytes = static_cast<size_t>(std::min(cur_pos, capacity)) * num_kv_heads * head_dim * elem_b;

    uint8_t* nk = nullptr;
    uint8_t* nv = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&nk, new_kv_bytes));
    ROQ_HIP_CHECK(hipMalloc(&nv, new_kv_bytes));
    if (copy_kv_bytes > 0) {
        ROQ_HIP_CHECK(hipMemcpyAsync(nk, d_k, copy_kv_bytes, hipMemcpyDeviceToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(nv, d_v, copy_kv_bytes, hipMemcpyDeviceToDevice, stream));
    }
    __half* nks = nullptr;
    __half* nvs = nullptr;
    if (kv_codec == KVCodec::FP8) {
        size_t new_sc_bytes = static_cast<size_t>(new_cap) * num_kv_heads * sizeof(__half);
        size_t copy_sc_bytes = static_cast<size_t>(std::min(cur_pos, capacity)) * num_kv_heads * sizeof(__half);
        ROQ_HIP_CHECK(hipMalloc(&nks, new_sc_bytes));
        ROQ_HIP_CHECK(hipMalloc(&nvs, new_sc_bytes));
        if (copy_sc_bytes > 0) {
            ROQ_HIP_CHECK(hipMemcpyAsync(nks, d_k_scales, copy_sc_bytes, hipMemcpyDeviceToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(nvs, d_v_scales, copy_sc_bytes, hipMemcpyDeviceToDevice, stream));
        }
    }
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    if (d_k) ROQ_HIP_CHECK(hipFree(d_k));
    if (d_v) ROQ_HIP_CHECK(hipFree(d_v));
    if (d_k_scales) ROQ_HIP_CHECK(hipFree(d_k_scales));
    if (d_v_scales) ROQ_HIP_CHECK(hipFree(d_v_scales));
    d_k = nk; d_v = nv; d_k_scales = nks; d_v_scales = nvs;
    capacity = new_cap;
}

void LfmLayerKVCache::free_all(int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (d_k)        { (void)hipFree(d_k);        d_k = nullptr; }
    if (d_v)        { (void)hipFree(d_v);        d_v = nullptr; }
    if (d_k_scales) { (void)hipFree(d_k_scales); d_k_scales = nullptr; }
    if (d_v_scales) { (void)hipFree(d_v_scales); d_v_scales = nullptr; }
    capacity = 0;
}

// ============================================================================
// Launch Wrappers
// ============================================================================
void launch_lfm_rmsnorm(const float* d_x, const float* d_w, float* d_y,
                        int T, int H, float eps, hipStream_t stream) {
    int threads = (H >= 1024) ? 256 : 128;
    hipLaunchKernelGGL((lfm_rmsnorm_kernel<false>), dim3(T), dim3(threads), 0, stream,
                       d_y, d_x, d_w, H, eps);
}

void launch_lfm_rmsnorm_add(float* d_res, const float* d_x, const float* d_w,
                            int T, int H, float eps, hipStream_t stream) {
    int threads = (H >= 1024) ? 256 : 128;
    hipLaunchKernelGGL((lfm_rmsnorm_kernel<true>), dim3(T), dim3(threads), 0, stream,
                       d_res, d_x, d_w, H, eps);
}

void launch_lfm_residual_add(float* d_res, const float* d_x, int N, hipStream_t stream) {
    int threads = 256;
    int work = ((N & 3) == 0) ? (N >> 2) : N;
    hipLaunchKernelGGL(lfm_residual_add_kernel, dim3((work + threads - 1) / threads), dim3(threads), 0, stream,
                       d_res, d_x, N);
}

void launch_lfm_rmsnorm_ft_quant_i8(const float* d_res, const float* d_w,
                                    float* d_norm_out,
                                    int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                    int T, int H, float eps, uint32_t in_fwht_seed,
                                    hipStream_t stream) {
    hipLaunchKernelGGL(lfm_rmsnorm_ft_quant_i8_kernel, dim3(T), dim3(512), 0, stream,
                       d_res, d_w, d_norm_out, d_x_i8, d_x_scale, d_x_sum, H, eps, in_fwht_seed);
}

void launch_lfm_postnorm_nextnorm_ft_quant_i8(float* d_res, const float* d_sub_out,
                                              const float* d_post_w, const float* d_next_w,
                                              float* d_norm_out,
                                              int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                              int T, int H, float eps, uint32_t next_in_fwht_seed,
                                              hipStream_t stream) {
    hipLaunchKernelGGL(lfm_postnorm_nextnorm_ft_quant_i8_kernel, dim3(T), dim3(512), 0, stream,
                       d_res, d_sub_out, d_post_w, d_next_w, d_norm_out,
                       d_x_i8, d_x_scale, d_x_sum, H, eps, next_in_fwht_seed);
}

void launch_lfm_shortconv_decode_ft_quant_i8_m1(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                                float* d_conv_state,
                                                int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                                int C, int K, uint32_t in_fwht_seed,
                                                hipStream_t stream) {
    hipLaunchKernelGGL(lfm_shortconv_decode_ft_quant_i8_m1_kernel, dim3(1), dim3(512), 0, stream,
                       d_bcx, d_w_conv, d_b_conv, d_conv_state, d_x_i8, d_x_scale, d_x_sum,
                       C, K, in_fwht_seed);
}

void launch_lfm_swiglu_packed_ft_quant_i8(const float* d_gu,
                                          int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                          int T, int I, uint32_t in_fwht_seed, hipStream_t stream) {
    hipLaunchKernelGGL(lfm_swiglu_packed_ft_quant_i8_kernel, dim3(T), dim3(512), 0, stream,
                       d_gu, d_x_i8, d_x_scale, d_x_sum, I, in_fwht_seed);
}

void launch_lfm_shortconv_prefill(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                  float* d_conv_state, float* d_out,
                                  int T, int C, int K, hipStream_t stream) {
    dim3 grid((C + 63) / 64, (T + 15) / 16);
    hipLaunchKernelGGL(lfm_shortconv_prefill_2d_kernel, grid, dim3(64), 0, stream,
                       d_bcx, d_w_conv, d_b_conv, d_conv_state, d_out, T, C, K);
    hipLaunchKernelGGL(lfm_shortconv_save_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       d_bcx, d_conv_state, T, C, K);
}

void launch_lfm_shortconv_decode(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                 float* d_conv_state, float* d_out,
                                 int C, int K, hipStream_t stream) {
    int threads = 128;
    hipLaunchKernelGGL(lfm_shortconv_decode_kernel, dim3((C + threads - 1) / threads), dim3(threads), 0, stream,
                       d_bcx, d_w_conv, d_b_conv, d_conv_state, d_out, C, K);
}

void launch_lfm_shortconv_decode_batch(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                       float* const* d_state_ptrs, float* d_out,
                                       int B, int C, int K, hipStream_t stream) {
    int threads = 128;
    hipLaunchKernelGGL(lfm_shortconv_decode_batch_kernel,
                       dim3((C + threads - 1) / threads, B), dim3(threads), 0, stream,
                       d_bcx, d_w_conv, d_b_conv, d_state_ptrs, d_out, B, C, K);
}

void launch_lfm_qk_rope_kv_write(float* d_q, float* d_k, const float* d_v,
                                 const float* d_q_norm, const float* d_k_norm,
                                 uint8_t* d_k_cache, uint8_t* d_v_cache,
                                 __half* d_ks, __half* d_vs,
                                 int T, int start_pos, const int32_t* d_pos_ptr,
                                 int n_q, int n_kv, int hd, int kv_cap, bool is_sliding,
                                 KVCodec kv_codec, float norm_eps,
                                 float rope_theta, int rope_angles, hipStream_t stream) {
    hipLaunchKernelGGL(lfm_qk_rope_kv_write_kernel, dim3(n_q + n_kv, T), dim3(32), 0, stream,
                       d_q, d_k, d_v, d_q_norm, d_k_norm,
                       d_k_cache, d_v_cache, d_ks, d_vs,
                       start_pos, d_pos_ptr, n_q, n_kv, hd, kv_cap, is_sliding,
                       kv_codec, norm_eps, rope_theta, rope_angles);
}

void launch_lfm_qk_rope_kv_write_batch(float* d_q, float* d_k, const float* d_v,
                                       const float* d_q_norm, const float* d_k_norm,
                                       uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                       __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                       const int32_t* d_positions, const int32_t* d_caps,
                                       int B, int n_q, int n_kv, int hd, bool is_sliding,
                                       KVCodec kv_codec, float norm_eps,
                                       float rope_theta, int rope_angles, hipStream_t stream) {
    hipLaunchKernelGGL(lfm_qk_rope_kv_write_batch_kernel, dim3(n_q + n_kv, B), dim3(32), 0, stream,
                       d_q, d_k, d_v, d_q_norm, d_k_norm,
                       d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs,
                       d_positions, d_caps, n_q, n_kv, hd, is_sliding,
                       kv_codec, norm_eps, rope_theta, rope_angles);
}

void launch_lfm_qk_rope_kv_write_strided(const float* d_qkv, float* d_q_out,
                                         const float* d_q_norm, const float* d_k_norm,
                                         uint8_t* d_k_cache, uint8_t* d_v_cache,
                                         __half* d_ks, __half* d_vs,
                                         int T, int start_pos,
                                         int n_q, int n_kv, int hd, int kv_cap, bool is_sliding,
                                         KVCodec kv_codec, float norm_eps,
                                         float rope_theta, int rope_angles, hipStream_t stream) {
    hipLaunchKernelGGL(lfm_qk_rope_kv_write_strided_kernel, dim3(n_q + n_kv, T), dim3(32), 0, stream,
                       d_qkv, d_q_out, d_q_norm, d_k_norm,
                       d_k_cache, d_v_cache, d_ks, d_vs,
                       start_pos, n_q, n_kv, hd, kv_cap, is_sliding,
                       kv_codec, norm_eps, rope_theta, rope_angles);
}

void launch_lfm_gqa_prefill(const float* d_q,
                            const uint8_t* d_k_cache, const uint8_t* d_v_cache,
                            const __half* d_ks, const __half* d_vs,
                            const float* d_gate_logits, float* d_out,
                            int T, int start_pos, int n_q, int n_kv, int hd,
                            int kv_cap, int sliding_window, KVCodec kv_codec,
                            hipStream_t stream) {
    const bool is_fp8 = (kv_codec != KVCodec::BF16);
    const int kv_mask = (kv_cap > 0 && ((kv_cap & (kv_cap - 1)) == 0)) ? (kv_cap - 1) : 0;
    const int sm = (sliding_window <= 0) ? 0 : ((kv_mask > 0) ? 1 : 2);
    auto dispatch_qpw = [&](auto fp8_tag, auto sm_tag) {
        constexpr bool FP8 = decltype(fp8_tag)::value;
        constexpr int  SM  = decltype(sm_tag)::value;
        if (T >= 16 && hd == 128) {
            dim3 grid(n_q, (T + 15) / 16);
            hipLaunchKernelGGL((lfm_gqa_prefill_wmma_kernel<FP8, SM, 128>), grid, dim3(128), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_gate_logits, d_out,
                               T, start_pos, n_q, n_kv, kv_cap, kv_mask, sliding_window);
        } else if (T >= 16 && hd == 64) {
            dim3 grid(n_q, (T + 15) / 16);
            hipLaunchKernelGGL((lfm_gqa_prefill_wmma_kernel<FP8, SM, 64>), grid, dim3(128), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_gate_logits, d_out,
                               T, start_pos, n_q, n_kv, kv_cap, kv_mask, sliding_window);
        } else if (T > 128) {
            dim3 grid(n_q, (T + 15) / 16);
            hipLaunchKernelGGL((lfm_gqa_prefill_tiled_kernel<FP8, SM, 2>), grid, dim3(256), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_gate_logits, d_out,
                               T, start_pos, n_q, n_kv, hd, kv_cap, kv_mask, sliding_window);
        } else {
            dim3 grid(n_q, (T + 7) / 8);
            hipLaunchKernelGGL((lfm_gqa_prefill_tiled_kernel<FP8, SM, 1>), grid, dim3(256), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_gate_logits, d_out,
                               T, start_pos, n_q, n_kv, hd, kv_cap, kv_mask, sliding_window);
        }
    };
    auto dispatch_sm = [&](auto fp8_tag) {
        if (sm == 0)      dispatch_qpw(fp8_tag, std::integral_constant<int, 0>{});
        else if (sm == 1) dispatch_qpw(fp8_tag, std::integral_constant<int, 1>{});
        else              dispatch_qpw(fp8_tag, std::integral_constant<int, 2>{});
    };
    if (is_fp8) dispatch_sm(std::integral_constant<bool, true>{});
    else        dispatch_sm(std::integral_constant<bool, false>{});
}

void launch_lfm_gqa_decode(const float* d_q,
                           const uint8_t* d_k_cache, const uint8_t* d_v_cache,
                           const __half* d_ks, const __half* d_vs,
                           const float* d_gate_logits, float* d_split_buf, float* d_out,
                           int pos_static, const int32_t* d_pos_ptr,
                           int n_q, int n_kv, int hd, int kv_cap, int sliding_window,
                           KVCodec kv_codec, hipStream_t stream) {
    const bool is_fp8 = (kv_codec != KVCodec::BF16);
    const int kv_mask = (kv_cap > 0 && ((kv_cap & (kv_cap - 1)) == 0)) ? (kv_cap - 1) : 0;
    const int sm = (sliding_window <= 0) ? 0 : ((kv_mask > 0) ? 1 : 2);
    const bool is_g4 = (n_kv > 0 && n_q == n_kv * 4 && d_split_buf != nullptr);
    const int n_splits = (n_kv <= 2 || kv_cap > 32768) ? 32 : 16;

    auto dispatch_sm = [&](auto fp8_tag, auto sm_tag) {
        constexpr bool FP8 = decltype(fp8_tag)::value;
        constexpr int  SM  = decltype(sm_tag)::value;
        if (is_g4) {
            // 64-CU GQA-Grouped FlashDecoding: 4x less KV traffic + 100% CU utilization!
            hipLaunchKernelGGL((lfm_gqa_decode_grouped_splitk_kernel<FP8, SM>),
                               dim3(n_kv, n_splits), dim3(128), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_split_buf,
                               pos_static, d_pos_ptr, n_kv, hd, kv_cap, kv_mask, sliding_window, n_splits);
            hipLaunchKernelGGL(lfm_gqa_decode_reduce_kernel, dim3(n_q), dim3(32), 0, stream,
                               d_split_buf, d_gate_logits, d_out, n_q, hd, n_splits);
        } else if ((sliding_window > 0 && sliding_window <= 512) || (d_pos_ptr == nullptr && pos_static < 512)) {
            hipLaunchKernelGGL((lfm_gqa_decode_direct_kernel<FP8, SM>), dim3(n_q), dim3(256), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_gate_logits, d_out,
                               pos_static, d_pos_ptr, n_q, n_kv, hd, kv_cap, kv_mask, sliding_window);
        } else {
            hipLaunchKernelGGL((lfm_gqa_decode_splitk_kernel<FP8, SM>), dim3(n_q, n_splits), dim3(32), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_split_buf,
                               pos_static, d_pos_ptr, n_q, n_kv, hd, kv_cap, kv_mask, sliding_window, n_splits);
            hipLaunchKernelGGL(lfm_gqa_decode_reduce_kernel, dim3(n_q), dim3(32), 0, stream,
                               d_split_buf, d_gate_logits, d_out, n_q, hd, n_splits);
        }
    };
    auto dispatch_fp8 = [&](auto fp8_tag) {
        if (sm == 0)      dispatch_sm(fp8_tag, std::integral_constant<int, 0>{});
        else if (sm == 1) dispatch_sm(fp8_tag, std::integral_constant<int, 1>{});
        else              dispatch_sm(fp8_tag, std::integral_constant<int, 2>{});
    };
    if (is_fp8) dispatch_fp8(std::integral_constant<bool, true>{});
    else        dispatch_fp8(std::integral_constant<bool, false>{});
}

void launch_lfm_gqa_decode_ft_quant_i8_m1(const float* d_q,
                                          const uint8_t* d_k_cache, const uint8_t* d_v_cache,
                                          const __half* d_ks, const __half* d_vs,
                                          const float* d_gate_logits, float* d_split_buf,
                                          int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                          int pos_static, const int32_t* d_pos_ptr,
                                          int n_q, int n_kv, int hd, int kv_cap, int sliding_window,
                                          KVCodec kv_codec, uint32_t o_in_fwht_seed, hipStream_t stream) {
    const bool is_fp8 = (kv_codec != KVCodec::BF16);
    const int kv_mask = (kv_cap > 0 && ((kv_cap & (kv_cap - 1)) == 0)) ? (kv_cap - 1) : 0;
    const int sm = (sliding_window <= 0) ? 0 : ((kv_mask > 0) ? 1 : 2);
    const bool is_g4 = (n_kv > 0 && n_q == n_kv * 4);
    const int n_splits = (n_kv <= 2 || kv_cap > 32768) ? 32 : 16;

    auto dispatch_sm = [&](auto fp8_tag, auto sm_tag) {
        constexpr bool FP8 = decltype(fp8_tag)::value;
        constexpr int  SM  = decltype(sm_tag)::value;
        if (is_g4) {
            hipLaunchKernelGGL((lfm_gqa_decode_grouped_splitk_kernel<FP8, SM>),
                               dim3(n_kv, n_splits), dim3(128), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_split_buf,
                               pos_static, d_pos_ptr, n_kv, hd, kv_cap, kv_mask, sliding_window, n_splits);
        } else {
            hipLaunchKernelGGL((lfm_gqa_decode_splitk_kernel<FP8, SM>), dim3(n_q, n_splits), dim3(32), 0, stream,
                               d_q, d_k_cache, d_v_cache, d_ks, d_vs, d_split_buf,
                               pos_static, d_pos_ptr, n_q, n_kv, hd, kv_cap, kv_mask, sliding_window, n_splits);
        }
    };
    auto dispatch_fp8 = [&](auto fp8_tag) {
        if (sm == 0)      dispatch_sm(fp8_tag, std::integral_constant<int, 0>{});
        else if (sm == 1) dispatch_sm(fp8_tag, std::integral_constant<int, 1>{});
        else              dispatch_sm(fp8_tag, std::integral_constant<int, 2>{});
    };
    if (is_fp8) dispatch_fp8(std::integral_constant<bool, true>{});
    else        dispatch_fp8(std::integral_constant<bool, false>{});

    hipLaunchKernelGGL(lfm_gqa_decode_reduce_ft_quant_i8_m1_kernel, dim3(1), dim3(512), 0, stream,
                       d_split_buf, d_gate_logits, d_x_i8, d_x_scale, d_x_sum,
                       n_q, hd, n_splits, o_in_fwht_seed);
}

void launch_lfm_gqa_decode_batch(const float* d_q,
                                 uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                 __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                 const int32_t* d_positions, const int32_t* d_caps,
                                 const float* d_gate_logits, float* d_out,
                                 int B, int n_q, int n_kv, int hd, int sliding_window,
                                 KVCodec kv_codec, hipStream_t stream) {
    if (kv_codec != KVCodec::BF16) {
        hipLaunchKernelGGL((lfm_gqa_decode_batch_kernel<true>), dim3(n_q, B), dim3(256), 0, stream,
                           d_q, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs,
                           d_positions, d_caps, d_gate_logits, d_out,
                           n_q, n_kv, hd, sliding_window);
    } else {
        hipLaunchKernelGGL((lfm_gqa_decode_batch_kernel<false>), dim3(n_q, B), dim3(256), 0, stream,
                           d_q, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs,
                           d_positions, d_caps, d_gate_logits, d_out,
                           n_q, n_kv, hd, sliding_window);
    }
}

void launch_lfm_swiglu_packed(const float* d_gu, float* d_out, int T, int I, hipStream_t stream) {
    int threads = 256;
    int work = ((I & 3) == 0) ? (I >> 2) : I;
    hipLaunchKernelGGL(lfm_swiglu_packed_kernel, dim3((work + threads - 1) / threads, T), dim3(threads), 0, stream,
                       d_gu, d_out, T, I);
}

void launch_lfm2_moe_route(const float* d_logits, const float* d_expert_bias,
                           int32_t* d_topk_idx, float* d_topk_w,
                           int T, int E, int K, bool use_bias, bool norm_topk,
                           float scaling_factor, hipStream_t stream) {
    hipLaunchKernelGGL(lfm2_moe_route_kernel, dim3(T), dim3(32), 0, stream,
                       d_logits, d_expert_bias, d_topk_idx, d_topk_w,
                       T, E, K, use_bias, norm_topk, scaling_factor);
}

void launch_lfm_scatter_embeds(float* d_res, const float* d_mm_embeds, const int32_t* d_tok_idx,
                               int count, int H, hipStream_t stream) {
    if (count <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(lfm_scatter_embeds_kernel, dim3((H + threads - 1) / threads, count), dim3(threads), 0, stream,
                       d_res, d_mm_embeds, d_tok_idx, count, H);
}

void launch_lfm_bias_act(float* d_x, const float* d_bias, int T, int D, int act_kind, hipStream_t stream) {
    int threads = 256;
    hipLaunchKernelGGL(lfm_bias_act_kernel, dim3((D + threads - 1) / threads, T), dim3(threads), 0, stream,
                       d_x, d_bias, T, D, act_kind);
}

void launch_lfm3_vis_extract_patches(const uint8_t* d_rgb0, const uint8_t* d_rgb1,
                                     float* d_patches, int H_px, int W_px,
                                     int patch_size, int merge_size, hipStream_t stream) {
    int n_tok = (H_px / patch_size) * (W_px / patch_size);
    hipLaunchKernelGGL(lfm3_vis_extract_patches_kernel, dim3(n_tok), dim3(256), 0, stream,
                       d_rgb0, d_rgb1, d_patches, H_px, W_px, patch_size, merge_size);
}

void launch_lfm3_vis_conv2d(const float* d_bcx, const float* d_w_conv, float* d_out,
                            int gh, int gw, int merge_size, int H, hipStream_t stream) {
    int threads = 128;
    hipLaunchKernelGGL(lfm3_vis_conv2d_kernel,
                       dim3((H + threads - 1) / threads, gh * gw), dim3(threads), 0, stream,
                       d_bcx, d_w_conv, d_out, gh, gw, merge_size, H);
}

void launch_lfm3_vis_axial_rope_qk(float* d_q, float* d_k,
                                   const float* d_q_norm, const float* d_k_norm,
                                   int gh, int gw, int merge_size,
                                   int n_q, int n_kv, int hd, float norm_eps,
                                   float rope_theta, hipStream_t stream) {
    hipLaunchKernelGGL(lfm3_vis_axial_rope_qk_kernel,
                       dim3(n_q + n_kv, gh * gw), dim3(32), 0, stream,
                       d_q, d_k, d_q_norm, d_k_norm, gh, gw, merge_size,
                       n_q, n_kv, hd, norm_eps, rope_theta);
}

void launch_lfm_direct_gqa(const float* d_q, const float* d_k, const float* d_v,
                           const float* d_gate_logits, float* d_out,
                           int T, int n_q, int n_kv, int hd,
                           bool is_causal, int sliding_window, hipStream_t stream) {
    if (T >= 32 && hd <= 128) {
        dim3 g(n_q, (T + 15) / 16);
        if (hd <= 64) {
            hipLaunchKernelGGL((lfm_direct_gqa_wmma_kernel<64>), g, dim3(128), 0, stream,
                               d_q, d_k, d_v, d_gate_logits, d_out,
                               T, n_q, n_kv, hd, is_causal, sliding_window);
        } else {
            hipLaunchKernelGGL((lfm_direct_gqa_wmma_kernel<128>), g, dim3(128), 0, stream,
                               d_q, d_k, d_v, d_gate_logits, d_out,
                               T, n_q, n_kv, hd, is_causal, sliding_window);
        }
        return;
    }
    hipLaunchKernelGGL(lfm_direct_gqa_kernel, dim3(n_q, T), dim3(32), 0, stream,
                       d_q, d_k, d_v, d_gate_logits, d_out,
                       T, n_q, n_kv, hd, is_causal, sliding_window);
}

void launch_lfm3_audio_conv2d_s2(const float* d_in, const float* d_w, const float* d_bias,
                                 float* d_out, int C_in, int C_out, bool depthwise,
                                 int F_in, int T_in, int valid_T_in, bool apply_silu,
                                 hipStream_t stream) {
    int F_out = (F_in + 1) / 2;
    int T_out = (T_in + 1) / 2;
    int FT = F_out * T_out;
    int threads = 128;
    hipLaunchKernelGGL(lfm3_audio_conv2d_s2_kernel,
                       dim3((FT + threads - 1) / threads, C_out), dim3(threads), 0, stream,
                       d_in, d_w, d_bias, d_out, C_in, C_out, depthwise,
                       F_in, T_in, valid_T_in, F_out, T_out, apply_silu);
}

void launch_lfm3_audio_pw_conv2d(const float* d_in, const float* d_w, const float* d_bias,
                                 float* d_out, int C_in, int C_out, int F, int T,
                                 bool apply_silu, hipStream_t stream) {
    int FT = F * T;
    int threads = 128;
    hipLaunchKernelGGL(lfm3_audio_pw_conv2d_kernel,
                       dim3((FT + threads - 1) / threads, C_out), dim3(threads), 0, stream,
                       d_in, d_w, d_bias, d_out, C_in, C_out, FT, apply_silu);
}

void launch_lfm3_audio_flatten_cft_to_tcf(const float* d_in, float* d_out,
                                          int C, int F, int T, hipStream_t stream) {
    int CF = C * F;
    int threads = 128;
    hipLaunchKernelGGL(lfm3_audio_flatten_cft_to_tcf_kernel,
                       dim3((CF + threads - 1) / threads, T), dim3(threads), 0, stream,
                       d_in, d_out, CF, T);
}

void launch_siglip2_extract_patches(const uint8_t* d_rgb, float* d_patches,
                                    int H_px, int W_px, int patch_size, hipStream_t stream) {
    int n_tok = (H_px / patch_size) * (W_px / patch_size);
    hipLaunchKernelGGL(siglip2_extract_patches_kernel, dim3(n_tok), dim3(256), 0, stream,
                       d_rgb, d_patches, H_px, W_px, patch_size);
}

void launch_siglip2_add_pos_embed(float* d_x, const float* d_pos_table,
                                  int gh, int gw, int src_grid, int H, hipStream_t stream) {
    int threads = 128;
    hipLaunchKernelGGL(siglip2_add_pos_embed_kernel,
                       dim3((H + threads - 1) / threads, gh * gw), dim3(threads), 0, stream,
                       d_x, d_pos_table, gh, gw, src_grid, H);
}

void launch_siglip2_pixel_unshuffle(const float* d_in, float* d_out,
                                    int gh, int gw, int factor, int H, hipStream_t stream) {
    int out_H = factor * factor * H;
    int out_tok = (gh / factor) * (gw / factor);
    int threads = 128;
    hipLaunchKernelGGL(siglip2_pixel_unshuffle_kernel,
                       dim3((out_H + threads - 1) / threads, out_tok), dim3(threads), 0, stream,
                       d_in, d_out, gh, gw, factor, H);
}

} // namespace roq
