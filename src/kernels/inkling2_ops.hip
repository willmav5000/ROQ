// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/inkling2_kernels.h"
#include "roq/codecs.h"
#include "roq/hip_utils.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace roq {

namespace {

constexpr float kConvStaticDiv = 0.4472135954999579f; // 1 / sqrt(5)
constexpr float kConvDynDiv    = 0.3333333432674408f; // 1 / 3
constexpr float kInvSqrt128    = 0.08838834764831845f;

using ink_f16x2_t  = _Float16 __attribute__((ext_vector_type(2)));
using ink_f16x8_t  = _Float16 __attribute__((ext_vector_type(8)));
using ink_fp32x8_t = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int ink_ring_slot(int kp, int ring_cap, int ring_mask) {
    return ring_mask ? (kp & ring_mask) : (kp % ring_cap);
}

__device__ __forceinline__ float ink_fdot2(ink_f16x2_t a, ink_f16x2_t b, float acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
           fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

__device__ __forceinline__ float ink_fp8_to_f32(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t src = static_cast<uint32_t>(v);
    float out;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(out) : "v"(src));
    return out;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ uint8_t ink_f32_to_fp8(float x) {
    return float_to_fp8_e4m3(x);
}

__device__ __forceinline__ float ink_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float ink_f16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ float ink_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float ink_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float ink_block256_sum(float v, float* s_red) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    v = ink_wave32_sum(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        int n_waves = (blockDim.x + 31) >> 5;
        for (int i = 0; i < n_waves; ++i) acc += s_red[i];
        s_red[0] = acc;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float ink_safe_tanh(float x) {
    return tanhf(fminf(fmaxf(x, -15.0f), 15.0f));
}

__device__ __forceinline__ float ink_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float ink_situ(float g, float u, float gate_cap, float up_cap) {
    float g_term = gate_cap * ink_safe_tanh(g / gate_cap) * ink_sigmoid(g);
    float u_term = up_cap * ink_safe_tanh(u / up_cap);
    return g_term * u_term;
}

__device__ __constant__ float kInkFP4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __constant__ float kInkNF4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// ============================================================================
// 1. Embed + RMSNorm Kernel
// ============================================================================
__global__ void ink2_embed_norm_bf16_kernel(const int32_t* __restrict__ tokens,
                                            const uint16_t* __restrict__ emb,
                                            const float* __restrict__ norm_w,
                                            float* __restrict__ out,
                                            int T, int H, float eps) {
    int r = blockIdx.x;
    if (r >= T) return;
    int tid = threadIdx.x;
    int tok = tokens[r];
    if (tok < 0) tok = 0;

    const uint16_t* src = emb + static_cast<size_t>(tok) * H;
    float* dst = out + static_cast<size_t>(r) * H;

    __shared__ float s_red[8];
    float sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float v = ink_bf16_to_f32(src[d]);
        dst[d] = v;
        sq = fmaf(v, v, sq);
    }
    float total_sq = ink_block256_sum(sq, s_red);
    float inv = rsqrtf(total_sq / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        dst[d] = dst[d] * inv * norm_w[d];
    }
}

__global__ void ink2_embed_norm_quant_kernel(const int32_t* __restrict__ tokens,
                                             const uint8_t* __restrict__ body,
                                             const float* __restrict__ row_scales,
                                             Codec codec,
                                             const float* __restrict__ norm_w,
                                             float* __restrict__ out,
                                             int T, int H, float eps) {
    int r = blockIdx.x;
    if (r >= T) return;
    int tid = threadIdx.x;
    int tok = tokens[r];
    if (tok < 0) tok = 0;

    int blocks_per_row = H >> 7;
    size_t blk_bytes = block_bytes_for_codec(codec);
    const uint8_t* row_ptr = body + static_cast<size_t>(tok) * blocks_per_row * blk_bytes;
    float rsc = row_scales ? row_scales[tok] : 1.0f;
    float* dst = out + static_cast<size_t>(r) * H;

    __shared__ float s_red[8];
    float sq = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        int b = d >> 7;
        int off = d & 127;
        const uint8_t* bp = row_ptr + b * blk_bytes;
        float val = 0.0f;
        if (codec == Codec::ROQ_FP8M) {
            int g = off >> 5;
            val = ink_fp8_to_f32(bp[off]) * (rsc * ink_fp8_to_f32(bp[128 + g]));
        } else if (codec == Codec::ROQ_L4_NF4) {
            int g = off >> 5;
            uint8_t byte = bp[off >> 1];
            uint8_t nib = (off & 1) ? (byte >> 4) : (byte & 0xF);
            val = kInkNF4[nib] * (rsc * ink_fp8_to_f32(bp[64 + g]));
        } else if (codec == Codec::ROQ_L4_INT) {
            int g = off >> 5;
            uint8_t byte = bp[off >> 1];
            int8_t nib = (off & 1) ? static_cast<int8_t>(byte) >> 4
                                   : static_cast<int8_t>(byte << 4) >> 4;
            val = static_cast<float>(nib) * (rsc * ink_fp8_to_f32(bp[64 + g]));
        } else if (codec == Codec::ROQ_NVFP4) {
            int g = off >> 4; // 1 per 16 weights
            uint8_t byte = bp[off >> 1];
            uint8_t nib = (off & 1) ? (byte >> 4) : (byte & 0xF);
            val = kInkFP4E2M1[nib] * (rsc * ink_fp8_to_f32(bp[64 + g]));
        }
        dst[d] = val;
        sq = fmaf(val, val, sq);
    }
    float total_sq = ink_block256_sum(sq, s_red);
    float inv = rsqrtf(total_sq / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += blockDim.x) {
        dst[d] = dst[d] * inv * norm_w[d];
    }
}

// Direct Inkling-2 RMSNorm (y = x * inv_rms * w, NO 1+w offset!)
__global__ __launch_bounds__(256)
void ink2_rmsnorm_kernel(const float* __restrict__ x,
                         const float* __restrict__ w,
                         float* __restrict__ out,
                         int T, int H, float eps) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * H;
    float* dst = out + static_cast<size_t>(row) * H;

    __shared__ float s_red[8];
    float sq = 0.0f;
    if ((H & 3) == 0) {
        for (int d = tid * 4; d < H; d += 1024) {
            float4 xv = *reinterpret_cast<const float4*>(xr + d);
            sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            float v = xr[d];
            sq = fmaf(v, v, sq);
        }
    }
    float tot_sq = ink_block256_sum(sq, s_red);
    float inv = rsqrtf(tot_sq / static_cast<float>(H) + eps);
    if ((H & 3) == 0) {
        for (int d = tid * 4; d < H; d += 1024) {
            float4 xv = *reinterpret_cast<const float4*>(xr + d);
            float4 wv = *reinterpret_cast<const float4*>(w + d);
            *reinterpret_cast<float4*>(dst + d) = make_float4(xv.x*inv*wv.x, xv.y*inv*wv.y, xv.z*inv*wv.z, xv.w*inv*wv.w);
        }
    } else {
        for (int d = tid; d < H; d += 256) dst[d] = xr[d] * inv * w[d];
    }
}

// ============================================================================
// 2. Attention Residuals (float4 vectorized + register-pinned q)
//    Grid: (n_queries, T), Block: 256
// ============================================================================
__global__ __launch_bounds__(256)
void ink2_attn_res_kernel(const float* __restrict__ blocks,  // [T, 4, H]
                          const float* __restrict__ partial, // [T, H]
                          const float* __restrict__ queries, // [n_queries, H]
                          const float* __restrict__ norm_w,  // nullptr or [n_queries, H]
                          float* __restrict__ out,           // [n_queries, T, H]
                          int T, int H, int n_blocks, int n_queries,
                          bool apply_norm, int norm_stride, float eps) {
    int q_idx = blockIdx.x;
    int row = blockIdx.y;
    if (q_idx >= n_queries || row >= T) return;

    int tid = threadIdx.x;
    int n_sources = (n_blocks + 1 < 8) ? (n_blocks + 1) : 8;
    float h_f = static_cast<float>(H);
    float inv_sqrt_h = rsqrtf(h_f);

    const float* q_row = queries + static_cast<size_t>(q_idx) * H;
    const float* partial_row = partial + static_cast<size_t>(row) * H;
    const float* blk_base = blocks + static_cast<size_t>(row) * 4 * H;
    float* out_row = out + static_cast<size_t>(q_idx * T + row) * H;

    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    __shared__ float s_inv[8];
    __shared__ float s_logit[8];
    __shared__ float s_coeff[8];

    int wid = tid >> 5;
    int lane = tid & 31;

    // Fast float4 register-pinned path for H <= 3072 && H % 4 == 0 (Inkling-2 H=2304: 3 float4s/thread!)
    const int d0 = tid * 4;
    const int d1 = d0 + 1024;
    const int d2 = d0 + 2048;
    const bool in0 = (d0 < H);
    const bool in1 = (d1 < H);
    const bool in2 = (d2 < H);

    if (H <= 3072 && (H & 3) == 0) {
        float4 q0 = in0 ? *reinterpret_cast<const float4*>(q_row + d0) : make_float4(0,0,0,0);
        float4 q1 = in1 ? *reinterpret_cast<const float4*>(q_row + d1) : make_float4(0,0,0,0);
        float4 q2 = in2 ? *reinterpret_cast<const float4*>(q_row + d2) : make_float4(0,0,0,0);

        for (int s = 0; s < n_sources; ++s) {
            const float* src = (s < n_blocks) ? (blk_base + static_cast<size_t>(s) * H) : partial_row;
            float sq = 0.0f, dq = 0.0f;
            if (in0) {
                float4 x = *reinterpret_cast<const float4*>(src + d0);
                sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
                dq = fmaf(q0.x, x.x, fmaf(q0.y, x.y, fmaf(q0.z, x.z, fmaf(q0.w, x.w, dq))));
            }
            if (in1) {
                float4 x = *reinterpret_cast<const float4*>(src + d1);
                sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
                dq = fmaf(q1.x, x.x, fmaf(q1.y, x.y, fmaf(q1.z, x.z, fmaf(q1.w, x.w, dq))));
            }
            if (in2) {
                float4 x = *reinterpret_cast<const float4*>(src + d2);
                sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq))));
                dq = fmaf(q2.x, x.x, fmaf(q2.y, x.y, fmaf(q2.z, x.z, fmaf(q2.w, x.w, dq))));
            }
            sq = ink_wave32_sum(sq);
            dq = ink_wave32_sum(dq);
            if (lane == 0) { s_red1[wid] = sq; s_red2[wid] = dq; }
            __syncthreads();
            if (tid == 0) {
                float tsq = 0.0f, tdq = 0.0f;
                for (int w = 0; w < 8; ++w) { tsq += s_red1[w]; tdq += s_red2[w]; }
                float inv_rms = rsqrtf(tsq / h_f + eps);
                s_inv[s] = inv_rms;
                s_logit[s] = tdq * inv_rms * inv_sqrt_h;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float m = s_logit[0];
            for (int s = 1; s < n_sources; ++s) m = fmaxf(m, s_logit[s]);
            float se = 0.0f;
            for (int s = 0; s < n_sources; ++s) { float e = expf(s_logit[s] - m); s_coeff[s] = e; se += e; }
            float inv_se = 1.0f / se;
            for (int s = 0; s < n_sources; ++s) s_coeff[s] = s_coeff[s] * inv_se * s_inv[s];
        }
        __syncthreads();

        float4 y0 = make_float4(0,0,0,0), y1 = make_float4(0,0,0,0), y2 = make_float4(0,0,0,0);
        for (int s = 0; s < n_sources; ++s) {
            const float* src = (s < n_blocks) ? (blk_base + static_cast<size_t>(s) * H) : partial_row;
            float c = s_coeff[s];
            if (in0) {
                float4 x = *reinterpret_cast<const float4*>(src + d0);
                y0.x = fmaf(c, x.x, y0.x); y0.y = fmaf(c, x.y, y0.y);
                y0.z = fmaf(c, x.z, y0.z); y0.w = fmaf(c, x.w, y0.w);
            }
            if (in1) {
                float4 x = *reinterpret_cast<const float4*>(src + d1);
                y1.x = fmaf(c, x.x, y1.x); y1.y = fmaf(c, x.y, y1.y);
                y1.z = fmaf(c, x.z, y1.z); y1.w = fmaf(c, x.w, y1.w);
            }
            if (in2) {
                float4 x = *reinterpret_cast<const float4*>(src + d2);
                y2.x = fmaf(c, x.x, y2.x); y2.y = fmaf(c, x.y, y2.y);
                y2.z = fmaf(c, x.z, y2.z); y2.w = fmaf(c, x.w, y2.w);
            }
        }
        if (apply_norm) {
            float sq_y = 0.0f;
            if (in0) sq_y = fmaf(y0.x, y0.x, fmaf(y0.y, y0.y, fmaf(y0.z, y0.z, fmaf(y0.w, y0.w, sq_y))));
            if (in1) sq_y = fmaf(y1.x, y1.x, fmaf(y1.y, y1.y, fmaf(y1.z, y1.z, fmaf(y1.w, y1.w, sq_y))));
            if (in2) sq_y = fmaf(y2.x, y2.x, fmaf(y2.y, y2.y, fmaf(y2.z, y2.z, fmaf(y2.w, y2.w, sq_y))));
            float tot_sq = ink_block256_sum(sq_y, s_red1);
            float inv_y = rsqrtf(tot_sq / h_f + eps);
            const float* nw = norm_w + static_cast<size_t>(q_idx) * norm_stride;
            if (in0) {
                float4 w = *reinterpret_cast<const float4*>(nw + d0);
                *reinterpret_cast<float4*>(out_row + d0) = make_float4(y0.x*inv_y*w.x, y0.y*inv_y*w.y, y0.z*inv_y*w.z, y0.w*inv_y*w.w);
            }
            if (in1) {
                float4 w = *reinterpret_cast<const float4*>(nw + d1);
                *reinterpret_cast<float4*>(out_row + d1) = make_float4(y1.x*inv_y*w.x, y1.y*inv_y*w.y, y1.z*inv_y*w.z, y1.w*inv_y*w.w);
            }
            if (in2) {
                float4 w = *reinterpret_cast<const float4*>(nw + d2);
                *reinterpret_cast<float4*>(out_row + d2) = make_float4(y2.x*inv_y*w.x, y2.y*inv_y*w.y, y2.z*inv_y*w.z, y2.w*inv_y*w.w);
            }
        } else {
            if (in0) *reinterpret_cast<float4*>(out_row + d0) = y0;
            if (in1) *reinterpret_cast<float4*>(out_row + d1) = y1;
            if (in2) *reinterpret_cast<float4*>(out_row + d2) = y2;
        }
        return;
    }

    // Fallback for arbitrary H
    for (int s = 0; s < n_sources; ++s) {
        const float* src = (s < n_blocks) ? (blk_base + static_cast<size_t>(s) * H) : partial_row;
        float sq = 0.0f, dq = 0.0f;
        for (int d = tid; d < H; d += blockDim.x) {
            float xv = src[d];
            sq = fmaf(xv, xv, sq);
            dq = fmaf(q_row[d], xv, dq);
        }
        sq = ink_wave32_sum(sq); dq = ink_wave32_sum(dq);
        if (lane == 0) { s_red1[wid] = sq; s_red2[wid] = dq; }
        __syncthreads();
        if (tid == 0) {
            float tsq = 0.0f, tdq = 0.0f;
            for (int w = 0; w < 8; ++w) { tsq += s_red1[w]; tdq += s_red2[w]; }
            float inv_rms = rsqrtf(tsq / h_f + eps);
            s_inv[s] = inv_rms;
            s_logit[s] = tdq * inv_rms * inv_sqrt_h;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float m = s_logit[0];
        for (int s = 1; s < n_sources; ++s) m = fmaxf(m, s_logit[s]);
        float se = 0.0f;
        for (int s = 0; s < n_sources; ++s) { float e = expf(s_logit[s] - m); s_coeff[s] = e; se += e; }
        float inv_se = 1.0f / se;
        for (int s = 0; s < n_sources; ++s) s_coeff[s] = s_coeff[s] * inv_se * s_inv[s];
    }
    __syncthreads();
    if (!apply_norm) {
        for (int d = tid; d < H; d += blockDim.x) {
            float y = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                const float* src = (s < n_blocks) ? (blk_base + static_cast<size_t>(s) * H) : partial_row;
                y = fmaf(s_coeff[s], src[d], y);
            }
            out_row[d] = y;
        }
    } else {
        float sq_y = 0.0f;
        for (int d = tid; d < H; d += blockDim.x) {
            float y = 0.0f;
            for (int s = 0; s < n_sources; ++s) {
                const float* src = (s < n_blocks) ? (blk_base + static_cast<size_t>(s) * H) : partial_row;
                y = fmaf(s_coeff[s], src[d], y);
            }
            out_row[d] = y;
            sq_y = fmaf(y, y, sq_y);
        }
        float tot_sq = ink_block256_sum(sq_y, s_red1);
        float inv_y = rsqrtf(tot_sq / h_f + eps);
        const float* nw = norm_w + static_cast<size_t>(q_idx) * norm_stride;
        for (int d = tid; d < H; d += blockDim.x) out_row[d] = out_row[d] * inv_y * nw[d];
    }
}

// ============================================================================
// 3. Cross-Pass Loop Messages (48 entries from blocks[row, 2] & p[row])
//    Grid: (T), Block: 256
// ============================================================================
__global__ __launch_bounds__(256)
void ink2_loop_messages_kernel(const float* __restrict__ blocks,      // [T, 4, H]
                               const float* __restrict__ p,           // [T, H]
                               const float* __restrict__ all_queries, // [48, H]
                               float* __restrict__ bank0_norm,        // [T, H]
                               float* __restrict__ bank1_norm,        // [T, H]
                               float* __restrict__ msg_weights,       // [48, T, 2]
                               int T, int H, float eps) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float h_f = static_cast<float>(H);
    float inv_sqrt_h = rsqrtf(h_f);
    const float* b0_src = blocks + (static_cast<size_t>(row) * 4 + 2) * H;
    const float* b1_src = p + static_cast<size_t>(row) * H;
    float* b0_dst = bank0_norm + static_cast<size_t>(row) * H;
    float* b1_dst = bank1_norm + static_cast<size_t>(row) * H;

    extern __shared__ float smem[];
    float* s_b0 = smem;          // [H]
    float* s_b1 = smem + H;      // [H]
    __shared__ float s_r0[8];
    __shared__ float s_r1[8];
    __shared__ float s_inv[2];

    float sq0 = 0.0f, sq1 = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float v0 = b0_src[d];
        float v1 = b1_src[d];
        s_b0[d] = v0;
        s_b1[d] = v1;
        sq0 = fmaf(v0, v0, sq0);
        sq1 = fmaf(v1, v1, sq1);
    }
    sq0 = ink_wave32_sum(sq0);
    sq1 = ink_wave32_sum(sq1);
    if (lane == 0) { s_r0[wid] = sq0; s_r1[wid] = sq1; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        for (int w = 0; w < 8; ++w) { t0 += s_r0[w]; t1 += s_r1[w]; }
        s_inv[0] = rsqrtf(t0 / h_f + eps);
        s_inv[1] = rsqrtf(t1 / h_f + eps);
    }
    __syncthreads();
    float inv0 = s_inv[0], inv1 = s_inv[1];
    for (int d = tid; d < H; d += blockDim.x) {
        float n0 = s_b0[d] * inv0;
        float n1 = s_b1[d] * inv1;
        s_b0[d] = n0;
        s_b1[d] = n1;
        b0_dst[d] = n0;
        b1_dst[d] = n1;
    }
    __syncthreads();

    // 48 entries -> 12 batches of 4 or 6 batches of 8 (1 warp per entry = 8 entries per iteration!)
    for (int e_base = 0; e_base < 48; e_base += 8) {
        int entry = e_base + wid;
        const float* qr = all_queries + static_cast<size_t>(entry) * H;
        float d0 = 0.0f, d1 = 0.0f;
        for (int d = lane; d < H; d += 32) {
            float qv = qr[d];
            d0 = fmaf(qv, s_b0[d], d0);
            d1 = fmaf(qv, s_b1[d], d1);
        }
        d0 = ink_wave32_sum(d0);
        d1 = ink_wave32_sum(d1);
        if (lane == 0) {
            float w0 = d0 * inv_sqrt_h;
            float w1 = d1 * inv_sqrt_h;
            float mx = fmaxf(w0, w1);
            float e0 = expf(w0 - mx);
            float e1 = expf(w1 - mx);
            float inv_s = 1.0f / (e0 + e1);
            size_t pair_idx = static_cast<size_t>(entry) * T + row;
            msg_weights[pair_idx * 2 + 0] = e0 * inv_s;
            msg_weights[pair_idx * 2 + 1] = e1 * inv_s;
        }
    }
}

// ============================================================================
// 4. Multi-CU Parallel Loop Controller (64 CUs instead of 1 CU -> 15x faster!)
//    Stage A: ink2_loop_norm_pair_kernel  -> hm_norm[T, 2*H]
//    Stage B: ink2_loop_ctrl_down_kernel  -> zeta[T, 64] (16 blocks x 4 waves = 64 ranks in parallel!)
//    Stage C: ink2_loop_ctrl_apply_kernel -> y[T, H]     (36 blocks x 64 dims/block in parallel!)
//    Stage D: rmsnorm (if apply_norm)
// ============================================================================
__global__ __launch_bounds__(256)
void ink2_loop_norm_pair_kernel(const float* __restrict__ h_in,
                                const float* __restrict__ bank0_norm,
                                const float* __restrict__ bank1_norm,
                                const float* __restrict__ msg_w,
                                float* __restrict__ hm_norm, // [T, 2*H]
                                int T, int H, float eps) {
    int row = blockIdx.x;
    if (row >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float h_f = static_cast<float>(H);
    const float* h_row = h_in + static_cast<size_t>(row) * H;
    const float* b0_row = bank0_norm + static_cast<size_t>(row) * H;
    const float* b1_row = bank1_norm + static_cast<size_t>(row) * H;
    float* dst = hm_norm + static_cast<size_t>(row) * (2 * H);
    float c0 = msg_w[static_cast<size_t>(row) * 2 + 0];
    float c1 = msg_w[static_cast<size_t>(row) * 2 + 1];

    __shared__ float s_r0[8];
    __shared__ float s_r1[8];
    __shared__ float s_inv[2];

    float sq_h = 0.0f, sq_m = 0.0f;
    for (int d = tid * 4; d < H; d += 1024) {
        float4 hv = *reinterpret_cast<const float4*>(h_row + d);
        float4 b0 = *reinterpret_cast<const float4*>(b0_row + d);
        float4 b1 = *reinterpret_cast<const float4*>(b1_row + d);
        float4 mv = make_float4(fmaf(c0, b0.x, c1 * b1.x), fmaf(c0, b0.y, c1 * b1.y),
                                fmaf(c0, b0.z, c1 * b1.z), fmaf(c0, b0.w, c1 * b1.w));
        *reinterpret_cast<float4*>(dst + d) = hv;
        *reinterpret_cast<float4*>(dst + H + d) = mv;
        sq_h = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sq_h))));
        sq_m = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sq_m))));
    }
    sq_h = ink_wave32_sum(sq_h);
    sq_m = ink_wave32_sum(sq_m);
    if (lane == 0) { s_r0[wid] = sq_h; s_r1[wid] = sq_m; }
    __syncthreads();
    if (tid == 0) {
        float th = 0.0f, tm = 0.0f;
        for (int w = 0; w < 8; ++w) { th += s_r0[w]; tm += s_r1[w]; }
        s_inv[0] = rsqrtf(th / h_f + eps);
        s_inv[1] = rsqrtf(tm / h_f + eps);
    }
    __syncthreads();
    float inv_h = s_inv[0], inv_m = s_inv[1];
    for (int d = tid * 4; d < H; d += 1024) {
        float4 hv = *reinterpret_cast<const float4*>(dst + d);
        float4 mv = *reinterpret_cast<const float4*>(dst + H + d);
        *reinterpret_cast<float4*>(dst + d)     = make_float4(hv.x*inv_h, hv.y*inv_h, hv.z*inv_h, hv.w*inv_h);
        *reinterpret_cast<float4*>(dst + H + d) = make_float4(mv.x*inv_m, mv.y*inv_m, mv.z*inv_m, mv.w*inv_m);
    }
}

// Grid: (gate_rank, T), Block: 256 (8 waves cooperate on ONE rank row of length 2*H = 4608!)
// All 64 CUs saturate 640 GB/s memory bandwidth simultaneously -> ~2 us!
__global__ __launch_bounds__(256)
void ink2_loop_ctrl_down_kernel(const float* __restrict__ hm_norm,   // [T, 2*H]
                                const uint16_t* __restrict__ down_f16, // [rank, 2*H]
                                float* __restrict__ zeta,            // [T, rank]
                                int T, int H2, int gate_rank) {
    int r_idx = blockIdx.x;
    int row = blockIdx.y;
    if (r_idx >= gate_rank || row >= T) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* x = hm_norm + static_cast<size_t>(row) * H2;
    const uint16_t* w = down_f16 + static_cast<size_t>(r_idx) * H2;

    float acc = 0.0f;
    for (int k = tid * 8; k < H2; k += 2048) {
        uint4 w8 = *reinterpret_cast<const uint4*>(w + k);
        float4 x0 = *reinterpret_cast<const float4*>(x + k);
        float4 x1 = *reinterpret_cast<const float4*>(x + k + 4);
        ink_f16x2_t a0, a1, a2, a3;
        memcpy(&a0, &w8.x, 4); memcpy(&a1, &w8.y, 4);
        memcpy(&a2, &w8.z, 4); memcpy(&a3, &w8.w, 4);
        acc = ink_fdot2(a0, ink_f16x2_t{static_cast<_Float16>(x0.x), static_cast<_Float16>(x0.y)}, acc);
        acc = ink_fdot2(a1, ink_f16x2_t{static_cast<_Float16>(x0.z), static_cast<_Float16>(x0.w)}, acc);
        acc = ink_fdot2(a2, ink_f16x2_t{static_cast<_Float16>(x1.x), static_cast<_Float16>(x1.y)}, acc);
        acc = ink_fdot2(a3, ink_f16x2_t{static_cast<_Float16>(x1.z), static_cast<_Float16>(x1.w)}, acc);
    }
    acc = ink_wave32_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) sum += s_w[i];
        zeta[static_cast<size_t>(row) * gate_rank + r_idx] = sum;
    }
}

// Grid: (ceil(H / 64), T), Block: 64 (36 blocks across CUs -> ~3 us!)
__global__ __launch_bounds__(64)
void ink2_loop_ctrl_apply_kernel(const float* __restrict__ h_in,
                                 const float* __restrict__ bank0_norm,
                                 const float* __restrict__ bank1_norm,
                                 const float* __restrict__ msg_w,
                                 const float* __restrict__ zeta,
                                 const uint16_t* __restrict__ forget_f16,
                                 const uint16_t* __restrict__ gain_f16,
                                 float* __restrict__ out,
                                 int T, int H, int gate_rank) {
    int d = blockIdx.x * 64 + threadIdx.x;
    int row = blockIdx.y;
    if (row >= T) return;

    __shared__ ink_f16x2_t s_zh2[32]; // 64 FP16 values = 32 f16x2
    if (static_cast<int>(threadIdx.x) < (gate_rank >> 1)) {
        const float* zr = zeta + static_cast<size_t>(row) * gate_rank;
        s_zh2[threadIdx.x] = ink_f16x2_t{static_cast<_Float16>(zr[threadIdx.x * 2]),
                                         static_cast<_Float16>(zr[threadIdx.x * 2 + 1])};
    }
    __syncthreads();
    if (d >= H) return;

    const uint16_t* fr = forget_f16 + static_cast<size_t>(d) * gate_rank;
    const uint16_t* gr = gain_f16 + static_cast<size_t>(d) * gate_rank;
    float fa = 0.0f, ga = 0.0f;
    for (int rk = 0; rk < gate_rank; rk += 8) {
        uint4 fw = *reinterpret_cast<const uint4*>(fr + rk);
        uint4 gw = *reinterpret_cast<const uint4*>(gr + rk);
        ink_f16x2_t f0, f1, f2, f3, g0, g1, g2, g3;
        memcpy(&f0, &fw.x, 4); memcpy(&f1, &fw.y, 4); memcpy(&f2, &fw.z, 4); memcpy(&f3, &fw.w, 4);
        memcpy(&g0, &gw.x, 4); memcpy(&g1, &gw.y, 4); memcpy(&g2, &gw.z, 4); memcpy(&g3, &gw.w, 4);
        int zi = rk >> 1;
        fa = ink_fdot2(f0, s_zh2[zi + 0], fa);
        fa = ink_fdot2(f1, s_zh2[zi + 1], fa);
        fa = ink_fdot2(f2, s_zh2[zi + 2], fa);
        fa = ink_fdot2(f3, s_zh2[zi + 3], fa);
        ga = ink_fdot2(g0, s_zh2[zi + 0], ga);
        ga = ink_fdot2(g1, s_zh2[zi + 1], ga);
        ga = ink_fdot2(g2, s_zh2[zi + 2], ga);
        ga = ink_fdot2(g3, s_zh2[zi + 3], ga);
    }
    float f_val = ink_safe_tanh(fa);
    float g_val = ink_safe_tanh(ga);
    float c0 = msg_w[static_cast<size_t>(row) * 2 + 0];
    float c1 = msg_w[static_cast<size_t>(row) * 2 + 1];
    size_t idx = static_cast<size_t>(row) * H + d;
    float hv = h_in[idx];
    float mv = fmaf(c0, bank0_norm[idx], c1 * bank1_norm[idx]);
    out[idx] = fmaf(1.0f - f_val, hv, g_val * mv);
}

// ============================================================================
// 5. Short Convolution Kernels (static, dynamic global, attn_partial, mlp_partial)
// ============================================================================
__global__ void ink2_short_conv_kernel(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       const float* __restrict__ dyn,
                                       float* __restrict__ hist,
                                       float* __restrict__ out,
                                       int T, int C, bool is_dyn) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float4 wv = *reinterpret_cast<const float4*>(w + c * 4);
    float h0 = hist[0 * C + c];
    float h1 = hist[1 * C + c];
    float h2 = hist[2 * C + c];
    float div_c = is_dyn ? kConvDynDiv : kConvStaticDiv;
    int head = c >> 7;
    int dyn_stride = (C >> 7) * 4;

    for (int r = 0; r < T; ++r) {
        float cur = x[static_cast<size_t>(r) * C + c];
        float acc = fmaf(wv.w, cur, cur);
        acc = fmaf(wv.z, h2, acc);
        acc = fmaf(wv.y, h1, acc);
        acc = fmaf(wv.x, h0, acc);
        if (is_dyn) {
            float4 dv = *reinterpret_cast<const float4*>(dyn + static_cast<size_t>(r) * dyn_stride + head * 4);
            acc = fmaf(dv.x, cur, acc);
            acc = fmaf(dv.y, h2, acc);
            acc = fmaf(dv.z, h1, acc);
            acc = fmaf(dv.w, h0, acc);
        }
        out[static_cast<size_t>(r) * C + c] = acc * div_c;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    hist[0 * C + c] = h0;
    hist[1 * C + c] = h1;
    hist[2 * C + c] = h2;
}

__global__ void ink2_short_conv_batch_kernel(const float* __restrict__ x,
                                             const float* __restrict__ w,
                                             const float* __restrict__ dyn,
                                             float* const* __restrict__ hist_ptrs,
                                             float* __restrict__ out,
                                             int B, int C, bool is_dyn) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;
    float4 wv = *reinterpret_cast<const float4*>(w + c * 4);
    float* hist = hist_ptrs[b];
    float h0 = hist[0 * C + c];
    float h1 = hist[1 * C + c];
    float h2 = hist[2 * C + c];
    float div_c = is_dyn ? kConvDynDiv : kConvStaticDiv;
    int head = c >> 7;
    int dyn_stride = (C >> 7) * 4;

    float cur = x[static_cast<size_t>(b) * C + c];
    float acc = fmaf(wv.w, cur, cur);
    acc = fmaf(wv.z, h2, acc);
    acc = fmaf(wv.y, h1, acc);
    acc = fmaf(wv.x, h0, acc);
    if (is_dyn) {
        float4 dv = *reinterpret_cast<const float4*>(dyn + static_cast<size_t>(b) * dyn_stride + head * 4);
        acc = fmaf(dv.x, cur, acc);
        acc = fmaf(dv.y, h2, acc);
        acc = fmaf(dv.z, h1, acc);
        acc = fmaf(dv.w, h0, acc);
    }
    out[static_cast<size_t>(b) * C + c] = acc * div_c;
    hist[0 * C + c] = h1;
    hist[1 * C + c] = h2;
    hist[2 * C + c] = cur;
}

__global__ void ink2_short_conv_attn_partial_kernel(const float* __restrict__ x,
                                                    const float* __restrict__ w,
                                                    float* __restrict__ hist,
                                                    const float* __restrict__ p,
                                                    float* __restrict__ blocks,
                                                    float* __restrict__ partial,
                                                    int T, int H, int boundary_slot) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float4 wv = *reinterpret_cast<const float4*>(w + c * 4);
    float h0 = hist[0 * H + c];
    float h1 = hist[1 * H + c];
    float h2 = hist[2 * H + c];

    for (int r = 0; r < T; ++r) {
        size_t off = static_cast<size_t>(r) * H + c;
        float cur = x[off];
        float acc = fmaf(wv.w, cur, cur);
        acc = fmaf(wv.z, h2, acc);
        acc = fmaf(wv.y, h1, acc);
        acc = fmaf(wv.x, h0, acc);
        float conv = acc * kConvStaticDiv;
        float pv = p[off];
        if (boundary_slot != 0) {
            blocks[(static_cast<size_t>(r) * 4 + (boundary_slot - 1)) * H + c] = pv;
            partial[off] = conv;
        } else {
            partial[off] = pv + conv;
        }
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    hist[0 * H + c] = h0;
    hist[1 * H + c] = h1;
    hist[2 * H + c] = h2;
}

__global__ void ink2_short_conv_attn_partial_batch_kernel(const float* __restrict__ x,
                                                          const float* __restrict__ w,
                                                          float* const* __restrict__ hist_ptrs,
                                                          const float* __restrict__ p,
                                                          float* __restrict__ blocks,
                                                          float* __restrict__ partial,
                                                          int B, int H, int boundary_slot) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= H || b >= B) return;
    float4 wv = *reinterpret_cast<const float4*>(w + c * 4);
    float* hist = hist_ptrs[b];
    float h0 = hist[0 * H + c];
    float h1 = hist[1 * H + c];
    float h2 = hist[2 * H + c];

    size_t off = static_cast<size_t>(b) * H + c;
    float cur = x[off];
    float acc = fmaf(wv.w, cur, cur);
    acc = fmaf(wv.z, h2, acc);
    acc = fmaf(wv.y, h1, acc);
    acc = fmaf(wv.x, h0, acc);
    float conv = acc * kConvStaticDiv;
    float pv = p[off];
    if (boundary_slot != 0) {
        blocks[(static_cast<size_t>(b) * 4 + (boundary_slot - 1)) * H + c] = pv;
        partial[off] = conv;
    } else {
        partial[off] = pv + conv;
    }
    hist[0 * H + c] = h1;
    hist[1 * H + c] = h2;
    hist[2 * H + c] = cur;
}

__global__ void ink2_short_conv_mlp_partial_kernel(const float* __restrict__ x,
                                                   const float* __restrict__ w,
                                                   float* __restrict__ hist,
                                                   const float* __restrict__ partial,
                                                   float* __restrict__ p,
                                                   int T, int H) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float4 wv = *reinterpret_cast<const float4*>(w + c * 4);
    float h0 = hist[0 * H + c];
    float h1 = hist[1 * H + c];
    float h2 = hist[2 * H + c];

    for (int r = 0; r < T; ++r) {
        size_t off = static_cast<size_t>(r) * H + c;
        float cur = x[off];
        float acc = fmaf(wv.w, cur, cur);
        acc = fmaf(wv.z, h2, acc);
        acc = fmaf(wv.y, h1, acc);
        acc = fmaf(wv.x, h0, acc);
        p[off] = partial[off] + acc * kConvStaticDiv;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    hist[0 * H + c] = h0;
    hist[1 * H + c] = h1;
    hist[2 * H + c] = h2;
}

__global__ void ink2_short_conv_mlp_partial_batch_kernel(const float* __restrict__ x,
                                                         const float* __restrict__ w,
                                                         float* const* __restrict__ hist_ptrs,
                                                         const float* __restrict__ partial,
                                                         float* __restrict__ p,
                                                         int B, int H) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= H || b >= B) return;
    float4 wv = *reinterpret_cast<const float4*>(w + c * 4);
    float* hist = hist_ptrs[b];
    float h0 = hist[0 * H + c];
    float h1 = hist[1 * H + c];
    float h2 = hist[2 * H + c];

    size_t off = static_cast<size_t>(b) * H + c;
    float cur = x[off];
    float acc = fmaf(wv.w, cur, cur);
    acc = fmaf(wv.z, h2, acc);
    acc = fmaf(wv.y, h1, acc);
    acc = fmaf(wv.x, h0, acc);
    p[off] = partial[off] + acc * kConvStaticDiv;
    hist[0 * H + c] = h1;
    hist[1 * H + c] = h2;
    hist[2 * H + c] = cur;
}

// ============================================================================
// 6. Attention Prep: Q/R L2-clip + log scaling, K L2-clip, V RMSNorm + KV Write
//    Grid: (local_q + 2 * local_kv, T), Block: 32 (1 Wave32 per unit!)
// ============================================================================
__device__ __forceinline__ void write_kv_head_vec(const float4& v4, int lane,
                                                  uint8_t* dst_data, __half* dst_scale,
                                                  int kvh, int slot, int ring_cap,
                                                  KVCodec kv_codec) {
    size_t row_idx = static_cast<size_t>(kvh) * ring_cap + slot;
    if (kv_codec == KVCodec::FP8) {
        float amax = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        amax = ink_wave32_max(amax);
        float sc = fmaxf(amax / 448.0f, 1e-8f);
        float inv_sc = 1.0f / sc;
        if (lane == 0) dst_scale[row_idx] = __float2half(sc);
        uint8_t* out = dst_data + row_idx * 128 + lane * 4;
        out[0] = ink_f32_to_fp8(v4.x * inv_sc);
        out[1] = ink_f32_to_fp8(v4.y * inv_sc);
        out[2] = ink_f32_to_fp8(v4.z * inv_sc);
        out[3] = ink_f32_to_fp8(v4.w * inv_sc);
    } else {
        __half* out = reinterpret_cast<__half*>(dst_data) + row_idx * 128 + lane * 4;
        out[0] = __float2half(v4.x);
        out[1] = __float2half(v4.y);
        out[2] = __float2half(v4.z);
        out[3] = __float2half(v4.w);
    }
}

__global__ __launch_bounds__(32)
void ink2_attn_prep_kernel(const float* __restrict__ qgrs,
                           const float* __restrict__ k_conv,
                           const float* __restrict__ v_conv,
                           const float* __restrict__ q_clip,
                           const float* __restrict__ rel_clip,
                           __half* __restrict__ q_f16,
                           __half* __restrict__ r_f16,
                           uint8_t* __restrict__ k_data,
                           uint8_t* __restrict__ v_data,
                           __half* __restrict__ k_scale,
                           __half* __restrict__ v_scale,
                           int ring_cap, KVCodec kv_codec, bool is_global,
                           int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                           int local_q, int local_kv, int qgrs_stride,
                           float qk_clip_thresh, float rel_clip_thresh,
                           float log_floor_inv, float log_alpha, float eps) {
    int unit = blockIdx.x;
    int row = blockIdx.y;
    int lane = threadIdx.x;
    if (row >= T || unit >= local_q + 2 * local_kv) return;

    int pos0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    int pos = pos0 + row;
    int dim0 = lane * 4;

    if (unit < local_q) {
        int h = unit;
        float tau = 1.0f;
        if (is_global) {
            float ratio = fmaxf(1.0f, static_cast<float>(pos + 1) * log_floor_inv);
            tau = fmaf(log_alpha, logf(ratio), 1.0f);
        }
        int h_off = h * 128 + dim0;
        const float* qr = qgrs + static_cast<size_t>(row) * qgrs_stride;
        float4 q_raw = *reinterpret_cast<const float4*>(qr + h_off);
        float4 q_cw  = *reinterpret_cast<const float4*>(q_clip + h_off);
        float4 qv = make_float4(q_raw.x * q_cw.x, q_raw.y * q_cw.y, q_raw.z * q_cw.z, q_raw.w * q_cw.w);
        float q_sq = ink_wave32_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float q_f = fminf(qk_clip_thresh / (sqrtf(q_sq) + eps), 1.0f) * tau;
        __half* q_out = q_f16 + static_cast<size_t>(row) * (local_q * 128) + h_off;
        q_out[0] = __float2half(qv.x * q_f);
        q_out[1] = __float2half(qv.y * q_f);
        q_out[2] = __float2half(qv.z * q_f);
        q_out[3] = __float2half(qv.w * q_f);

        // Relative projection R (d_rel = 16)
        int qgrs_rel_off = local_q * 256;
        float r_val = 0.0f;
        if (lane < 16) {
            int r_off = h * 16 + lane;
            r_val = qr[qgrs_rel_off + r_off] * rel_clip[r_off];
        }
        float r_sq = ink_wave32_sum(r_val * r_val);
        float r_f = fminf(rel_clip_thresh / (sqrtf(r_sq) + eps), 1.0f) * tau;
        if (lane < 16) {
            r_f16[static_cast<size_t>(row) * (local_q * 16) + h * 16 + lane] = __float2half(r_val * r_f);
        }
    } else {
        int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
        int slot = ink_ring_slot(pos, ring_cap, ring_mask);
        if (unit < local_q + local_kv) {
            int kvh = unit - local_q;
            int kv_off = kvh * 128 + dim0;
            float4 kv = *reinterpret_cast<const float4*>(k_conv + static_cast<size_t>(row) * (local_kv * 128) + kv_off);
            float k_sq = ink_wave32_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float k_f = fminf(qk_clip_thresh / (sqrtf(k_sq) + eps), 1.0f);
            float4 ks = make_float4(kv.x * k_f, kv.y * k_f, kv.z * k_f, kv.w * k_f);
            write_kv_head_vec(ks, lane, k_data, k_scale, kvh, slot, ring_cap, kv_codec);
        } else {
            int kvh = unit - local_q - local_kv;
            int kv_off = kvh * 128 + dim0;
            float4 vv = *reinterpret_cast<const float4*>(v_conv + static_cast<size_t>(row) * (local_kv * 128) + kv_off);
            float v_sq = ink_wave32_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
            float v_inv = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
            float4 vs = make_float4(vv.x * v_inv, vv.y * v_inv, vv.z * v_inv, vv.w * v_inv);
            write_kv_head_vec(vs, lane, v_data, v_scale, kvh, slot, ring_cap, kv_codec);
        }
    }
}

__global__ __launch_bounds__(32)
void ink2_attn_prep_batch_kernel(const float* __restrict__ qgrs,
                                 const float* __restrict__ k_conv,
                                 const float* __restrict__ v_conv,
                                 const float* __restrict__ q_clip,
                                 const float* __restrict__ rel_clip,
                                 __half* __restrict__ q_f16,
                                 __half* __restrict__ r_f16,
                                 uint8_t* const* __restrict__ k_ptrs,
                                 uint8_t* const* __restrict__ v_ptrs,
                                 __half* const* __restrict__ ks_ptrs,
                                 __half* const* __restrict__ vs_ptrs,
                                 const int32_t* __restrict__ ring_caps,
                                 const int32_t* __restrict__ pos_arr,
                                 KVCodec kv_codec, bool is_global,
                                 int B, int local_q, int local_kv, int qgrs_stride,
                                 float qk_clip_thresh, float rel_clip_thresh,
                                 float log_floor_inv, float log_alpha, float eps) {
    int unit = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (b >= B || unit >= local_q + 2 * local_kv) return;

    int pos = pos_arr[b];
    int dim0 = lane * 4;

    if (unit < local_q) {
        int h = unit;
        float tau = 1.0f;
        if (is_global) {
            float ratio = fmaxf(1.0f, static_cast<float>(pos + 1) * log_floor_inv);
            tau = fmaf(log_alpha, logf(ratio), 1.0f);
        }
        int h_off = h * 128 + dim0;
        const float* qr = qgrs + static_cast<size_t>(b) * qgrs_stride;
        float4 q_raw = *reinterpret_cast<const float4*>(qr + h_off);
        float4 q_cw  = *reinterpret_cast<const float4*>(q_clip + h_off);
        float4 qv = make_float4(q_raw.x * q_cw.x, q_raw.y * q_cw.y, q_raw.z * q_cw.z, q_raw.w * q_cw.w);
        float q_sq = ink_wave32_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float q_f = fminf(qk_clip_thresh / (sqrtf(q_sq) + eps), 1.0f) * tau;
        __half* q_out = q_f16 + static_cast<size_t>(b) * (local_q * 128) + h_off;
        q_out[0] = __float2half(qv.x * q_f);
        q_out[1] = __float2half(qv.y * q_f);
        q_out[2] = __float2half(qv.z * q_f);
        q_out[3] = __float2half(qv.w * q_f);

        int qgrs_rel_off = local_q * 256;
        float r_val = 0.0f;
        if (lane < 16) {
            int r_off = h * 16 + lane;
            r_val = qr[qgrs_rel_off + r_off] * rel_clip[r_off];
        }
        float r_sq = ink_wave32_sum(r_val * r_val);
        float r_f = fminf(rel_clip_thresh / (sqrtf(r_sq) + eps), 1.0f) * tau;
        if (lane < 16) {
            r_f16[static_cast<size_t>(b) * (local_q * 16) + h * 16 + lane] = __float2half(r_val * r_f);
        }
    } else {
        int ring_cap = ring_caps[b];
        int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
        int slot = ink_ring_slot(pos, ring_cap, ring_mask);
        if (unit < local_q + local_kv) {
            int kvh = unit - local_q;
            int kv_off = kvh * 128 + dim0;
            float4 kv = *reinterpret_cast<const float4*>(k_conv + static_cast<size_t>(b) * (local_kv * 128) + kv_off);
            float k_sq = ink_wave32_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float k_f = fminf(qk_clip_thresh / (sqrtf(k_sq) + eps), 1.0f);
            float4 ks = make_float4(kv.x * k_f, kv.y * k_f, kv.z * k_f, kv.w * k_f);
            write_kv_head_vec(ks, lane, k_ptrs[b], ks_ptrs ? ks_ptrs[b] : nullptr, kvh, slot, ring_cap, kv_codec);
        } else {
            int kvh = unit - local_q - local_kv;
            int kv_off = kvh * 128 + dim0;
            float4 vv = *reinterpret_cast<const float4*>(v_conv + static_cast<size_t>(b) * (local_kv * 128) + kv_off);
            float v_sq = ink_wave32_sum(vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w);
            float v_inv = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
            float4 vs = make_float4(vv.x * v_inv, vv.y * v_inv, vv.z * v_inv, vv.w * v_inv);
            write_kv_head_vec(vs, lane, v_ptrs[b], vs_ptrs ? vs_ptrs[b] : nullptr, kvh, slot, ring_cap, kv_codec);
        }
    }
}

// ============================================================================
// 7. NoPE Attention with 16D Relative Bias + Attention Sink + Sigmoid Gate
// ============================================================================
__device__ __forceinline__ float4 load_kv_vec4(const uint8_t* data, const __half* scale,
                                               size_t row_idx, int lane, KVCodec kv_codec) {
    if (kv_codec == KVCodec::FP8) {
        float sc = __half2float(scale[row_idx]);
        uint32_t pk = *reinterpret_cast<const uint32_t*>(data + row_idx * 128 + lane * 4);
        return make_float4(ink_fp8_to_f32(pk & 0xFFu) * sc,
                           ink_fp8_to_f32((pk >> 8) & 0xFFu) * sc,
                           ink_fp8_to_f32((pk >> 16) & 0xFFu) * sc,
                           ink_fp8_to_f32((pk >> 24) & 0xFFu) * sc);
    } else {
        const __half* p = reinterpret_cast<const __half*>(data) + row_idx * 128 + lane * 4;
        return make_float4(__half2float(p[0]), __half2float(p[1]),
                           __half2float(p[2]), __half2float(p[3]));
    }
}

// Direct multi-wave attention kernel (8 waves = 256 threads per (head, row))
__global__ __launch_bounds__(256)
void ink2_attn_direct_kernel(const __half* __restrict__ q_f16,
                             const __half* __restrict__ r_f16,
                             const float* __restrict__ qgrs,
                             const __half* __restrict__ rel_bias, // [1024, 16]
                             const uint8_t* __restrict__ k_data,
                             const uint8_t* __restrict__ v_data,
                             const __half* __restrict__ k_scale,
                             const __half* __restrict__ v_scale,
                             int ring_cap, KVCodec kv_codec,
                             float* __restrict__ out,
                             int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                             int local_q, int local_kv, int qgrs_stride, int window) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= local_q || row >= T) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wy = tid >> 5; // 0..7
    int q_per_kv = local_q / local_kv;
    int kvh = h / q_per_kv;

    int pos0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    int pos = pos0 + row;
    int kv_hi = pos + 1;
    int kv_lo = (window > 0 && kv_hi > window) ? (kv_hi - window) : 0;

    int dim0 = lane * 4;
    const __half* qp = q_f16 + static_cast<size_t>(row) * (local_q * 128) + h * 128 + dim0;
    float q0 = __half2float(qp[0]) * kInvSqrt128;
    float q1 = __half2float(qp[1]) * kInvSqrt128;
    float q2 = __half2float(qp[2]) * kInvSqrt128;
    float q3 = __half2float(qp[3]) * kInvSqrt128;

    __shared__ float s_r[16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * 128];

    if (wy == 0 && lane < 16) {
        s_r[lane] = rel_bias ? __half2float(r_f16[static_cast<size_t>(row) * (local_q * 16) + h * 16 + lane]) : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m = -FLT_MAX;
    float l = 0.0f;
    const size_t kvh_base = static_cast<size_t>(kvh) * ring_cap;
    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;

    for (int kp = kv_lo + wy; kp < kv_hi; kp += 8) {
        size_t row_idx = kvh_base + ink_ring_slot(kp, ring_cap, ring_mask);
        float4 kv = load_kv_vec4(k_data, k_scale, row_idx, lane, kv_codec);
        float score = ink_wave32_sum(q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w);
        int dist = pos - kp;
        if (rel_bias && dist < 1024) {
            const __half* rb = rel_bias + static_cast<size_t>(dist) * 16;
            float rdot = 0.0f;
            if (lane < 16) rdot = s_r[lane] * __half2float(rb[lane]);
            score += ink_wave32_sum(rdot);
        }
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p_val = __expf(score - m_new);
        float4 vv = load_kv_vec4(v_data, v_scale, row_idx, lane, kv_codec);
        a0 = fmaf(a0, alpha, p_val * vv.x);
        a1 = fmaf(a1, alpha, p_val * vv.y);
        a2 = fmaf(a2, alpha, p_val * vv.z);
        a3 = fmaf(a3, alpha, p_val * vv.w);
        l = fmaf(l, alpha, p_val);
        m = m_new;
    }

    if (lane == 0) { s_m[wy] = m; s_l[wy] = l; }
    s_acc[wy * 128 + dim0 + 0] = a0;
    s_acc[wy * 128 + dim0 + 1] = a1;
    s_acc[wy * 128 + dim0 + 2] = a2;
    s_acc[wy * 128 + dim0 + 3] = a3;
    __syncthreads();

    // Final wave-0 merge + attention sink + sigmoid gate!
    if (wy == 0) {
        const float* qr = qgrs + static_cast<size_t>(row) * qgrs_stride;
        float sink_logit = qr[local_q * 256 + local_q * 16 + h];
        float gm = sink_logit;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = __expf(sink_logit - gm);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = __expf(s_m[w] - gm);
                gl = fmaf(s_l[w], sc, gl);
                o0 = fmaf(s_acc[w * 128 + dim0 + 0], sc, o0);
                o1 = fmaf(s_acc[w * 128 + dim0 + 1], sc, o1);
                o2 = fmaf(s_acc[w * 128 + dim0 + 2], sc, o2);
                o3 = fmaf(s_acc[w * 128 + dim0 + 3], sc, o3);
            }
        }
        float inv_l = 1.0f / fmaxf(gl, 1e-20f);
        const float* gp = qr + local_q * 128 + h * 128 + dim0;
        float* op = out + static_cast<size_t>(row) * (local_q * 128) + h * 128 + dim0;
        op[0] = (o0 * inv_l) * ink_sigmoid(gp[0]);
        op[1] = (o1 * inv_l) * ink_sigmoid(gp[1]);
        op[2] = (o2 * inv_l) * ink_sigmoid(gp[2]);
        op[3] = (o3 * inv_l) * ink_sigmoid(gp[3]);
    }
}

// Split-K Decode Attention Stage 1: Grid (local_q, num_splits, T), Block 128 (4 waves)
__global__ __launch_bounds__(128)
void ink2_attn_splitk_kernel(const __half* __restrict__ q_f16,
                             const __half* __restrict__ r_f16,
                             const __half* __restrict__ rel_bias,
                             const uint8_t* __restrict__ k_data,
                             const uint8_t* __restrict__ v_data,
                             const __half* __restrict__ k_scale,
                             const __half* __restrict__ v_scale,
                             int ring_cap, KVCodec kv_codec,
                             float* __restrict__ partial_out, // [T, num_splits, local_q, 130]
                             int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                             int local_q, int local_kv, int window, int num_splits) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int row = blockIdx.z;
    if (h >= local_q || sp >= num_splits || row >= T) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wy = tid >> 5; // 0..3
    int kvh = h / (local_q / local_kv);

    int pos0 = d_pos_ptr ? *d_pos_ptr : pos_start;
    int pos = pos0 + row;
    int kv_hi = pos + 1;
    int kv_lo = (window > 0 && kv_hi > window) ? (kv_hi - window) : 0;
    int span = kv_hi - kv_lo;
    int per_sp = (span + num_splits - 1) / num_splits;
    int sp_lo = kv_lo + sp * per_sp;
    int sp_hi = (sp_lo + per_sp < kv_hi) ? (sp_lo + per_sp) : kv_hi;

    int dim0 = lane * 4;
    const __half* qp = q_f16 + static_cast<size_t>(row) * (local_q * 128) + h * 128 + dim0;
    float q0 = __half2float(qp[0]) * kInvSqrt128;
    float q1 = __half2float(qp[1]) * kInvSqrt128;
    float q2 = __half2float(qp[2]) * kInvSqrt128;
    float q3 = __half2float(qp[3]) * kInvSqrt128;

    __shared__ float s_r[16];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4 * 128];

    if (wy == 0 && lane < 16) {
        s_r[lane] = rel_bias ? __half2float(r_f16[static_cast<size_t>(row) * (local_q * 16) + h * 16 + lane]) : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m = -FLT_MAX;
    float l = 0.0f;
    const size_t kvh_base = static_cast<size_t>(kvh) * ring_cap;
    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;

    for (int kp = sp_lo + wy; kp < sp_hi; kp += 4) {
        size_t row_idx = kvh_base + ink_ring_slot(kp, ring_cap, ring_mask);
        float4 kv = load_kv_vec4(k_data, k_scale, row_idx, lane, kv_codec);
        float score = ink_wave32_sum(q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w);
        int dist = pos - kp;
        if (rel_bias && dist < 1024) {
            const __half* rb = rel_bias + static_cast<size_t>(dist) * 16;
            float rdot = (lane < 16) ? (s_r[lane] * __half2float(rb[lane])) : 0.0f;
            score += ink_wave32_sum(rdot);
        }
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p_val = __expf(score - m_new);
        float4 vv = load_kv_vec4(v_data, v_scale, row_idx, lane, kv_codec);
        a0 = fmaf(a0, alpha, p_val * vv.x);
        a1 = fmaf(a1, alpha, p_val * vv.y);
        a2 = fmaf(a2, alpha, p_val * vv.z);
        a3 = fmaf(a3, alpha, p_val * vv.w);
        l = fmaf(l, alpha, p_val);
        m = m_new;
    }

    if (lane == 0) { s_m[wy] = m; s_l[wy] = l; }
    s_acc[wy * 128 + dim0 + 0] = a0;
    s_acc[wy * 128 + dim0 + 1] = a1;
    s_acc[wy * 128 + dim0 + 2] = a2;
    s_acc[wy * 128 + dim0 + 3] = a3;
    __syncthreads();

    if (wy == 0) {
        float gm = -FLT_MAX;
        for (int w = 0; w < 4; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = __expf(s_m[w] - gm);
                gl = fmaf(s_l[w], sc, gl);
                o0 = fmaf(s_acc[w * 128 + dim0 + 0], sc, o0);
                o1 = fmaf(s_acc[w * 128 + dim0 + 1], sc, o1);
                o2 = fmaf(s_acc[w * 128 + dim0 + 2], sc, o2);
                o3 = fmaf(s_acc[w * 128 + dim0 + 3], sc, o3);
            }
        }
        float* dst = partial_out + (static_cast<size_t>(row * num_splits + sp) * local_q + h) * 130;
        dst[dim0 + 0] = o0;
        dst[dim0 + 1] = o1;
        dst[dim0 + 2] = o2;
        dst[dim0 + 3] = o3;
        if (lane == 0) {
            dst[128] = gm;
            dst[129] = gl;
        }
    }
}

// Split-K Decode Attention Stage 2 Reduce + Sink + Sigmoid Gate: Grid (local_q, T), Block 32
__global__ __launch_bounds__(32)
void ink2_attn_splitk_reduce_kernel(const float* __restrict__ partial_in,
                                    const float* __restrict__ qgrs,
                                    float* __restrict__ out,
                                    int T, int local_q, int qgrs_stride, int num_splits) {
    int h = blockIdx.x;
    int row = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= local_q || row >= T) return;

    int dim0 = lane * 4;
    const float* qr = qgrs + static_cast<size_t>(row) * qgrs_stride;
    float sink_logit = qr[local_q * 256 + local_q * 16 + h];

    float gm = sink_logit;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* src = partial_in + (static_cast<size_t>(row * num_splits + sp) * local_q + h) * 130;
        if (src[129] > 0.0f) gm = fmaxf(gm, src[128]);
    }
    float gl = __expf(sink_logit - gm);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* src = partial_in + (static_cast<size_t>(row * num_splits + sp) * local_q + h) * 130;
        float sl = src[129];
        if (sl > 0.0f) {
            float sc = __expf(src[128] - gm);
            gl = fmaf(sl, sc, gl);
            o0 = fmaf(src[dim0 + 0], sc, o0);
            o1 = fmaf(src[dim0 + 1], sc, o1);
            o2 = fmaf(src[dim0 + 2], sc, o2);
            o3 = fmaf(src[dim0 + 3], sc, o3);
        }
    }
    float inv_l = 1.0f / fmaxf(gl, 1e-20f);
    const float* gp = qr + local_q * 128 + h * 128 + dim0;
    float* op = out + static_cast<size_t>(row) * (local_q * 128) + h * 128 + dim0;
    op[0] = (o0 * inv_l) * ink_sigmoid(gp[0]);
    op[1] = (o1 * inv_l) * ink_sigmoid(gp[1]);
    op[2] = (o2 * inv_l) * ink_sigmoid(gp[2]);
    op[3] = (o3 * inv_l) * ink_sigmoid(gp[3]);
}

// Continuous-batched 1-step attention across B independent sequences: Grid (local_q, B), Block 256
__global__ __launch_bounds__(256)
void ink2_attn_batch_kernel(const __half* __restrict__ q_f16,
                            const __half* __restrict__ r_f16,
                            const float* __restrict__ qgrs,
                            const __half* __restrict__ rel_bias,
                            uint8_t* const* __restrict__ k_ptrs,
                            uint8_t* const* __restrict__ v_ptrs,
                            __half* const* __restrict__ ks_ptrs,
                            __half* const* __restrict__ vs_ptrs,
                            const int32_t* __restrict__ ring_caps,
                            const int32_t* __restrict__ pos_arr,
                            KVCodec kv_codec,
                            float* __restrict__ out,
                            int B, int local_q, int local_kv, int qgrs_stride, int window) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= local_q || b >= B) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wy = tid >> 5;
    int kvh = h / (local_q / local_kv);
    int pos = pos_arr[b];
    int ring_cap = ring_caps[b];
    int kv_hi = pos + 1;
    int kv_lo = (window > 0 && kv_hi > window) ? (kv_hi - window) : 0;

    int dim0 = lane * 4;
    const __half* qp = q_f16 + static_cast<size_t>(b) * (local_q * 128) + h * 128 + dim0;
    float q0 = __half2float(qp[0]) * kInvSqrt128;
    float q1 = __half2float(qp[1]) * kInvSqrt128;
    float q2 = __half2float(qp[2]) * kInvSqrt128;
    float q3 = __half2float(qp[3]) * kInvSqrt128;

    __shared__ float s_r[16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * 128];

    if (wy == 0 && lane < 16) {
        s_r[lane] = rel_bias ? __half2float(r_f16[static_cast<size_t>(b) * (local_q * 16) + h * 16 + lane]) : 0.0f;
    }
    __syncthreads();

    const uint8_t* kd = k_ptrs[b];
    const uint8_t* vd = v_ptrs[b];
    const __half* ks = ks_ptrs ? ks_ptrs[b] : nullptr;
    const __half* vs = vs_ptrs ? vs_ptrs[b] : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m = -FLT_MAX;
    float l = 0.0f;
    const size_t kvh_base = static_cast<size_t>(kvh) * ring_cap;
    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;

    for (int kp = kv_lo + wy; kp < kv_hi; kp += 8) {
        size_t row_idx = kvh_base + ink_ring_slot(kp, ring_cap, ring_mask);
        float4 kv = load_kv_vec4(kd, ks, row_idx, lane, kv_codec);
        float score = ink_wave32_sum(q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w);
        int dist = pos - kp;
        if (rel_bias && dist < 1024) {
            const __half* rb = rel_bias + static_cast<size_t>(dist) * 16;
            float rdot = (lane < 16) ? (s_r[lane] * __half2float(rb[lane])) : 0.0f;
            score += ink_wave32_sum(rdot);
        }
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p_val = __expf(score - m_new);
        float4 vv = load_kv_vec4(vd, vs, row_idx, lane, kv_codec);
        a0 = fmaf(a0, alpha, p_val * vv.x);
        a1 = fmaf(a1, alpha, p_val * vv.y);
        a2 = fmaf(a2, alpha, p_val * vv.z);
        a3 = fmaf(a3, alpha, p_val * vv.w);
        l = fmaf(l, alpha, p_val);
        m = m_new;
    }

    if (lane == 0) { s_m[wy] = m; s_l[wy] = l; }
    s_acc[wy * 128 + dim0 + 0] = a0;
    s_acc[wy * 128 + dim0 + 1] = a1;
    s_acc[wy * 128 + dim0 + 2] = a2;
    s_acc[wy * 128 + dim0 + 3] = a3;
    __syncthreads();

    if (wy == 0) {
        const float* qr = qgrs + static_cast<size_t>(b) * qgrs_stride;
        float sink_logit = qr[local_q * 256 + local_q * 16 + h];
        float gm = sink_logit;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = __expf(sink_logit - gm);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = __expf(s_m[w] - gm);
                gl = fmaf(s_l[w], sc, gl);
                o0 = fmaf(s_acc[w * 128 + dim0 + 0], sc, o0);
                o1 = fmaf(s_acc[w * 128 + dim0 + 1], sc, o1);
                o2 = fmaf(s_acc[w * 128 + dim0 + 2], sc, o2);
                o3 = fmaf(s_acc[w * 128 + dim0 + 3], sc, o3);
            }
        }
        float inv_l = 1.0f / fmaxf(gl, 1e-20f);
        const float* gp = qr + local_q * 128 + h * 128 + dim0;
        float* op = out + static_cast<size_t>(b) * (local_q * 128) + h * 128 + dim0;
        op[0] = (o0 * inv_l) * ink_sigmoid(gp[0]);
        op[1] = (o1 * inv_l) * ink_sigmoid(gp[1]);
        op[2] = (o2 * inv_l) * ink_sigmoid(gp[2]);
        op[3] = (o3 * inv_l) * ink_sigmoid(gp[3]);
    }
}

// Native gfx1201 FP16->FP32 WMMA FlashAttention-2 Prefill for Inkling-2:
//   - Fuses NoPE Q@K^T (HD=128) + 16D Toeplitz Relative Bias (zero global traffic via sKV reuse & v_dot2_f32_f16)
//   - Fuses Attention Sink (zero extra passes via s_m[r]=sink_logit, s_l[r]=1.0f init)
//   - Fuses Sliding-Window / Global causal mask + Power-of-2 Ring Bitmasking + Sigmoid Output Gate
//   - Grid: (local_q, ceil(T / 16)), Block: 128 (4 waves), ~19.6 KB LDS, 0 B scratch!
template <bool IS_FP8, bool POW2_RING>
__global__ __launch_bounds__(128)
void ink2_attn_prefill_wmma_kernel(const __half* __restrict__ q_f16,
                                   const __half* __restrict__ r_f16,
                                   const float* __restrict__ qgrs,
                                   const __half* __restrict__ rel_bias, // [1024, 16] or nullptr
                                   const uint8_t* __restrict__ k_data,
                                   const uint8_t* __restrict__ v_data,
                                   const __half* __restrict__ k_scale,
                                   const __half* __restrict__ v_scale,
                                   int ring_cap, int ring_mask,
                                   float* __restrict__ out,
                                   int T, int pos_start,
                                   int local_q, int local_kv, int qgrs_stride, int window) {
    const int h      = blockIdx.x;
    const int q_tok0 = blockIdx.y * 16;
    const int q_cnt  = min(16, T - q_tok0);
    if (h >= local_q || q_cnt <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;       // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;      // 0..15
    const int lane_half = lane >> 4;      // 0..1
    const int kvh       = h / (local_q / local_kv);
    const size_t kvh_base = static_cast<size_t>(kvh) * ring_cap;

    const int pos_first   = pos_start + q_tok0;
    const int pos_last    = pos_first + q_cnt - 1;
    const int blk_k_start = (window > 0 && (pos_first + 1) > window) ? (pos_first + 1 - window) : 0;
    const int blk_k_end   = pos_last + 1;

    __shared__ _Float16             sQ[16][128];  // 4,096 B
    __shared__ alignas(16) _Float16 sKV[64][68];  // 8,704 B (reused for 80x16 FP16 rel_bias = 2,560 B!)
    __shared__ _Float16             sP[16][68];   // 2,176 B
    __shared__ float                sS[16][64];   // 4,096 B
    __shared__ alignas(16) ink_f16x2_t sR[16][8]; //   512 B (16 tokens x 16D FP16 R)
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_rescale[16];

    // 1. Load Q[16, 128] * kInvSqrt128 into sQ once (128 threads x 16 elems)
    for (int idx = tid; idx < 512; idx += 128) {
        const int r  = idx >> 5;        // 0..15
        const int c4 = (idx & 31) << 2; // 0..124
        if (r < q_cnt) {
            const __half* qp = q_f16 + static_cast<size_t>(q_tok0 + r) * (local_q * 128) + h * 128 + c4;
            sQ[r][c4 + 0] = static_cast<_Float16>(__half2float(qp[0]) * kInvSqrt128);
            sQ[r][c4 + 1] = static_cast<_Float16>(__half2float(qp[1]) * kInvSqrt128);
            sQ[r][c4 + 2] = static_cast<_Float16>(__half2float(qp[2]) * kInvSqrt128);
            sQ[r][c4 + 3] = static_cast<_Float16>(__half2float(qp[3]) * kInvSqrt128);
        } else {
            sQ[r][c4 + 0] = static_cast<_Float16>(0.0f);
            sQ[r][c4 + 1] = static_cast<_Float16>(0.0f);
            sQ[r][c4 + 2] = static_cast<_Float16>(0.0f);
            sQ[r][c4 + 3] = static_cast<_Float16>(0.0f);
        }
    }
    // Load R[16, 16] into sR[16][8] (128 threads -> 1 ink_f16x2_t per thread!)
    if (rel_bias) {
        const int r = tid >> 3; // 0..15
        const int j = tid & 7;  // 0..7
        if (r < q_cnt) {
            const _Float16* rp = reinterpret_cast<const _Float16*>(
                r_f16 + static_cast<size_t>(q_tok0 + r) * (local_q * 16) + h * 16 + j * 2);
            sR[r][j] = ink_f16x2_t{rp[0], rp[1]};
        } else {
            sR[r][j] = ink_f16x2_t{static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
        }
    }
    // Initialize Attention Sink directly into online softmax state (zero post-loop work!)
    if (tid < 16) {
        if (tid < q_cnt) {
            const float* qr = qgrs + static_cast<size_t>(q_tok0 + tid) * qgrs_stride;
            s_m[tid] = qr[local_q * 256 + local_q * 16 + h];
            s_l[tid] = 1.0f;
        } else {
            s_m[tid] = -1e30f;
            s_l[tid] = 0.0f;
        }
    }
    __syncthreads();

    ink_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        // A. S[16, 64] = (Q * kInvSqrt128) @ K^T via gfx1201 FP16->FP32 WMMA!
        ink_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;        // 0..63
                const int dl = (idx & 15) << 2; // 0..60
                if (kl < k_cnt) {
                    const int slot = POW2_RING ? ((k0 + kl) & ring_mask) : ((k0 + kl) % ring_cap);
                    const size_t row_idx = kvh_base + slot;
                    if constexpr (IS_FP8) {
                        const float k_sc = __half2float(k_scale[row_idx]);
                        uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_data + row_idx * 128 + d_base + dl);
                        sKV[kl][dl + 0] = static_cast<_Float16>(ink_fp8_to_f32((k4 >>  0) & 0xFFu) * k_sc);
                        sKV[kl][dl + 1] = static_cast<_Float16>(ink_fp8_to_f32((k4 >>  8) & 0xFFu) * k_sc);
                        sKV[kl][dl + 2] = static_cast<_Float16>(ink_fp8_to_f32((k4 >> 16) & 0xFFu) * k_sc);
                        sKV[kl][dl + 3] = static_cast<_Float16>(ink_fp8_to_f32((k4 >> 24) & 0xFFu) * k_sc);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(k_data) + row_idx * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<_Float16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<_Float16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<_Float16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                ink_f16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sQ[lane_row][d_base + kd + i];
                    bf[i] = sKV[wid * 16 + lane_row][kd + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, s_acc);
#endif
            }
            __syncthreads();
        }

        // B. Optional 16D Relative Bias staged into unused sKV (<= 79 rows x 32 B = 2.5 KB!)
        const int d_min = max(0, pos_first - (k0 + k_cnt - 1));
        const int d_max = min(1023, pos_last - k0);
        const int n_d   = (rel_bias && d_max >= d_min) ? (d_max - d_min + 1) : 0;
        ink_f16x2_t* sRB = reinterpret_cast<ink_f16x2_t*>(sKV);
        if (n_d > 0) {
            for (int idx = tid; idx < n_d * 2; idx += 128) {
                const int dr    = idx >> 1;
                const int half8 = idx & 1;
                *reinterpret_cast<uint4*>(sRB + dr * 8 + half8 * 4) =
                    *reinterpret_cast<const uint4*>(rel_bias + static_cast<size_t>(d_min + dr) * 16 + half8 * 8);
            }
            __syncthreads();
        }

        // Causal + Sliding-window mask + 16D rel_bias -> sS[16, 64]
        const int kl    = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r     = lane_half * 8 + i;
            const int q_pos = pos_first + r;
            const int q_k0  = (window > 0 && (q_pos + 1) > window) ? (q_pos + 1 - window) : 0;
            const bool ok   = (r < q_cnt) && (kl < k_cnt) && (k_pos <= q_pos) && (window <= 0 || k_pos >= q_k0);
            float val = -1e30f;
            if (ok) {
                val = s_acc[i];
                const int dist = q_pos - k_pos;
                if (n_d > 0 && dist < 1024) {
                    const ink_f16x2_t* rb_row = sRB + (dist - d_min) * 8;
                    float rb_dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        rb_dot = ink_fdot2(sR[r][j], rb_row[j], rb_dot);
                    }
                    val += rb_dot;
                }
            }
            sS[r][kl] = val;
        }
        __syncthreads();

        // C. Online Softmax across 16 rows (4 warps x 4 rows, 32 lanes x 2 cols = 64 keys)
        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = ink_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = ink_wave32_sum(e0 + e1);
            sP[r][lane]      = static_cast<_Float16>(e0);
            sP[r][lane + 32] = static_cast<_Float16>(e1);
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();

        // Rescale o_acc[0..1]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = s_rescale[lane_half * 8 + i];
            o_acc[0][i] *= rsc;
            o_acc[1][i] *= rsc;
        }

        // D. O += P[16, 64] @ V[64, 128] via gfx1201 FP16->FP32 WMMA!
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int slot = POW2_RING ? ((k0 + kl) & ring_mask) : ((k0 + kl) % ring_cap);
                    const size_t row_idx = kvh_base + slot;
                    if constexpr (IS_FP8) {
                        const float v_sc = __half2float(v_scale[row_idx]);
                        uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_data + row_idx * 128 + d_base + dl);
                        sKV[dl + 0][kl] = static_cast<_Float16>(ink_fp8_to_f32((v4 >>  0) & 0xFFu) * v_sc);
                        sKV[dl + 1][kl] = static_cast<_Float16>(ink_fp8_to_f32((v4 >>  8) & 0xFFu) * v_sc);
                        sKV[dl + 2][kl] = static_cast<_Float16>(ink_fp8_to_f32((v4 >> 16) & 0xFFu) * v_sc);
                        sKV[dl + 3][kl] = static_cast<_Float16>(ink_fp8_to_f32((v4 >> 24) & 0xFFu) * v_sc);
                    } else {
                        const _Float16* vp = reinterpret_cast<const _Float16*>(v_data) + row_idx * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<_Float16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<_Float16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<_Float16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                ink_f16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sP[lane_row][kk + i];
                    bf[i] = sKV[wid * 16 + lane_row][kk + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                o_acc[dq] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, o_acc[dq]);
#endif
            }
            __syncthreads();
        }
    }

    // E. Normalize by 1/s_l[r] + Sigmoid Output Gate & store!
    #pragma unroll
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < q_cnt) {
                const float inv_l = 1.0f / fmaxf(s_l[r], 1e-20f);
                const float* qr = qgrs + static_cast<size_t>(q_tok0 + r) * qgrs_stride;
                const float g = qr[local_q * 128 + h * 128 + d];
                out[static_cast<size_t>(q_tok0 + r) * (local_q * 128) + h * 128 + d] =
                    (o_acc[dq][i] * inv_l) * ink_sigmoid(g);
            }
        }
    }
}

// ============================================================================
// 8. 128E MoE Router Top-K (Wave32 parallel top-8 selection -> ~2 us!)
// ============================================================================
__global__ __launch_bounds__(32)
void ink2_router_topk_kernel(const float* __restrict__ logits,
                             const float* __restrict__ bias,
                             int32_t* __restrict__ topk_ids,
                             float* __restrict__ topk_weights,
                             int T, int E, int top_k, float route_scale) {
    int row = blockIdx.x;
    if (row >= T) return;
    int lane = threadIdx.x; // 0..31; each lane owns 4 experts (E = 128)

    float sc[4], sg[4];
    int   id[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int e = lane + j * 32;
        id[j] = e;
        if (e < E) {
            float s = ink_sigmoid(logits[static_cast<size_t>(row) * E + e]);
            sg[j] = s;
            sc[j] = s + (bias ? bias[e] : 0.0f);
        } else {
            sg[j] = 0.0f;
            sc[j] = -FLT_MAX;
        }
    }

    int32_t out_ids[16];
    float   out_sigs[16];
    for (int k = 0; k < top_k; ++k) {
        // Local best among 4 owned experts
        float b_sc = sc[0], b_sg = sg[0];
        int   b_id = id[0], b_j = 0;
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (sc[j] > b_sc) { b_sc = sc[j]; b_sg = sg[j]; b_id = id[j]; b_j = j; }
        }
        // Wave32 max-argmax reduction
        float w_sc = b_sc, w_sg = b_sg;
        int   w_id = b_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor(w_sc, off, 32);
            float o_sg = __shfl_xor(w_sg, off, 32);
            int   o_id = __shfl_xor(w_id, off, 32);
            if (o_sc > w_sc || (o_sc == w_sc && o_id < w_id)) {
                w_sc = o_sc; w_sg = o_sg; w_id = o_id;
            }
        }
        out_ids[k] = w_id;
        out_sigs[k] = w_sg;
        if (b_id == w_id) sc[b_j] = -FLT_MAX;
    }

    if (lane == 0) {
        for (int i = 1; i < top_k; ++i) {
            int32_t ki = out_ids[i];
            float si = out_sigs[i];
            int j = i - 1;
            while (j >= 0 && out_ids[j] > ki) {
                out_ids[j + 1] = out_ids[j];
                out_sigs[j + 1] = out_sigs[j];
                --j;
            }
            out_ids[j + 1] = ki;
            out_sigs[j + 1] = si;
        }
        float sum_sig = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_sig += out_sigs[k];
        float inv_s = route_scale / (sum_sig + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            topk_ids[row * top_k + k] = out_ids[k];
            topk_weights[row * top_k + k] = out_sigs[k] * inv_s;
        }
    }
}

// ============================================================================
// 9. High-Throughput gfx1201 Multi-Codec MoE Kernels (LDS LUT/CB + v_dot2_f32_f16!)
//    Supports ROQ_NVFP4, ROQ_FP8M, ROQ_L4_NF4, ROQ_L3, ROQ_L2, EXPERT_MIXED, BF16!
// ============================================================================
__device__ __forceinline__ void resolve_expert_slice(
    const void* payload, Codec top_codec, int local_e, int rows, int cols,
    Codec& out_codec, const float*& out_rscales, const uint8_t*& out_body) {
    if (top_codec == Codec::EXPERT_MIXED) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(payload);
        const ExpertSlice* slices = reinterpret_cast<const ExpertSlice*>(base + 16);
        const ExpertSlice& sl = slices[local_e];
        out_codec = static_cast<Codec>(sl.codec);
        const uint8_t* ep = base + sl.rel_offset;
        size_t hdr = row_scales_padded_bytes(rows, out_codec);
        out_rscales = (hdr > 0) ? reinterpret_cast<const float*>(ep) : nullptr;
        out_body = ep + hdr;
    } else {
        out_codec = top_codec;
        size_t expert_bytes = matrix_payload_bytes(rows, cols, top_codec);
        const uint8_t* ep = reinterpret_cast<const uint8_t*>(payload) + static_cast<size_t>(local_e) * expert_bytes;
        size_t hdr = row_scales_padded_bytes(rows, top_codec);
        out_rscales = (hdr > 0) ? reinterpret_cast<const float*>(ep) : nullptr;
        out_body = ep + hdr;
    }
}

template <int V_DIM, int B_BITS>
__device__ __forceinline__ float ink_dot128_qt_h2_fdot2(
    const uint8_t* __restrict__ bp,
    const ink_f16x2_t* __restrict__ xh64,
    const ink_f16x2_t* __restrict__ qt0,
    const ink_f16x2_t* __restrict__ qt1) {
    constexpr int T_STEPS = 128 / V_DIM;
    constexpr int TOT_BITS = T_STEPS * B_BITS;
    constexpr uint32_t B_MASK = (1u << B_BITS) - 1u;
    constexpr int INIT_STEPS = (10 + B_BITS - 1) / B_BITS;
    auto read_bits = [&](int bit_pos) -> uint32_t {
        int byte_idx = bit_pos >> 3;
        int bit_off  = bit_pos & 7;
        uint32_t w = static_cast<uint32_t>(bp[byte_idx]) |
                     (static_cast<uint32_t>(bp[byte_idx + 1]) << 8);
        return (w >> bit_off) & B_MASK;
    };
    uint32_t st = 0u;
    #pragma unroll
    for (int s = 0; s < INIT_STEPS; ++s) {
        int bpos = TOT_BITS - (INIT_STEPS - s) * B_BITS;
        st = ((st << B_BITS) | read_bits(bpos)) & 1023u;
    }
    float acc = 0.0f;
    for (int t = 0; t < T_STEPS; ++t) {
        st = ((st << B_BITS) | read_bits(t * B_BITS)) & 1023u;
        if constexpr (V_DIM == 2) {
            acc = ink_fdot2(qt0[st], xh64[t], acc);
        } else {
            acc = ink_fdot2(qt0[st], xh64[t * 2 + 0], acc);
            acc = ink_fdot2(qt1[st], xh64[t * 2 + 1], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float wave32_row_dot_fast(
    const ink_f16x2_t* __restrict__ s_xh2,
    const float* __restrict__ x_row_f32,
    const uint8_t* __restrict__ row_body,
    float row_scale,
    Codec codec,
    const ink_f16x2_t* __restrict__ s_lut256,   // 256-entry f16x2 LUT for NVFP4/NF4
    const uint16_t* __restrict__ s_fp8_h16,     // 256-entry fp8->fp16 LUT
    const uint32_t* __restrict__ s_cb4_pk,      // 256x2 uint32 packed 4xFP16 VQ codebook
    const __half* __restrict__ qt0_lut,         // 1024x2 FP16 QT v2 LUT 0 (or nullptr)
    const __half* __restrict__ qt1_lut,         // 1024x2 FP16 QT v2 LUT 1 (for QT125/QT175)
    int K, int lane) {
    const int num_blocks = K >> 7;
    float acc = 0.0f;

    if (codec == Codec::ROQ_NVFP4) {
        // 72 bytes / 128 weights: 16 uint32s + 8 FP8 microscales (1 per 16 weights)
        // 16 lanes read blk0, 16 lanes read blk1 when num_blocks is even -> 2x fewer loop steps!
        const BlockNVFP4* blks = reinterpret_cast<const BlockNVFP4*>(row_body);
        if ((num_blocks & 1) == 0) {
            const int bsub = lane >> 4;  // 0 or 1
            const int widx = lane & 15;  // 0..15 (each uint32 = 8 weights = 4 f16x2 pairs)
            const int g = widx >> 1;     // 0..7 (16-weight group!)
            for (int b = 0; b < num_blocks; b += 2) {
                const BlockNVFP4& blk = blks[b + bsub];
                uint32_t qw = blk.q[widx];
                float ms = ink_fp8_to_f32(blk.micro_scales[g]);
                const ink_f16x2_t* xp = s_xh2 + ((b + bsub) << 6) + (widx << 2);
                float d = 0.0f;
                d = ink_fdot2(s_lut256[(qw      ) & 0xFFu], xp[0], d);
                d = ink_fdot2(s_lut256[(qw >>  8) & 0xFFu], xp[1], d);
                d = ink_fdot2(s_lut256[(qw >> 16) & 0xFFu], xp[2], d);
                d = ink_fdot2(s_lut256[(qw >> 24) & 0xFFu], xp[3], d);
                acc = fmaf(d, ms, acc);
            }
        } else {
            const int g = lane >> 2;
            const int widx = lane >> 1;
            const int hi = lane & 1;
            for (int b = 0; b < num_blocks; ++b) {
                const BlockNVFP4& blk = blks[b];
                uint32_t q16 = hi ? (blk.q[widx] >> 16) : (blk.q[widx] & 0xFFFFu);
                float ms = ink_fp8_to_f32(blk.micro_scales[g]);
                const ink_f16x2_t* xp = s_xh2 + (b << 6) + (lane << 1);
                float d = ink_fdot2(s_lut256[q16 & 0xFFu], xp[0], 0.0f);
                d = ink_fdot2(s_lut256[(q16 >> 8) & 0xFFu], xp[1], d);
                acc = fmaf(d, ms, acc);
            }
        }
        return ink_wave32_sum(acc) * row_scale;
    } else if (codec == Codec::ROQ_L4_NF4) {
        const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(row_body);
        if ((num_blocks & 1) == 0) {
            const int bsub = lane >> 4;
            const int widx = lane & 15;
            const int g = widx >> 2;
            for (int b = 0; b < num_blocks; b += 2) {
                const BlockL4Int& blk = blks[b + bsub];
                uint32_t qw = blk.q[widx];
                float ms = ink_fp8_to_f32(blk.micro_scales[g]);
                const ink_f16x2_t* xp = s_xh2 + ((b + bsub) << 6) + (widx << 2);
                float d = 0.0f;
                d = ink_fdot2(s_lut256[(qw      ) & 0xFFu], xp[0], d);
                d = ink_fdot2(s_lut256[(qw >>  8) & 0xFFu], xp[1], d);
                d = ink_fdot2(s_lut256[(qw >> 16) & 0xFFu], xp[2], d);
                d = ink_fdot2(s_lut256[(qw >> 24) & 0xFFu], xp[3], d);
                acc = fmaf(d, ms, acc);
            }
        } else {
            const int g = lane >> 3;
            const int widx = lane >> 1;
            const int hi = lane & 1;
            for (int b = 0; b < num_blocks; ++b) {
                const BlockL4Int& blk = blks[b];
                uint32_t q16 = hi ? (blk.q[widx] >> 16) : (blk.q[widx] & 0xFFFFu);
                float ms = ink_fp8_to_f32(blk.micro_scales[g]);
                const ink_f16x2_t* xp = s_xh2 + (b << 6) + (lane << 1);
                float d = ink_fdot2(s_lut256[q16 & 0xFFu], xp[0], 0.0f);
                d = ink_fdot2(s_lut256[(q16 >> 8) & 0xFFu], xp[1], d);
                acc = fmaf(d, ms, acc);
            }
        }
        return ink_wave32_sum(acc) * row_scale;
    } else if (codec == Codec::ROQ_FP8M) {
        const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(row_body);
        const int g = lane >> 3;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockFP8M& blk = blks[b];
            uint32_t pk = *reinterpret_cast<const uint32_t*>(blk.q + (lane << 2));
            float ms = ink_fp8_to_f32(blk.micro_scales[g]);
            uint32_t w0 = static_cast<uint32_t>(s_fp8_h16[(pk      ) & 0xFFu]) |
                         (static_cast<uint32_t>(s_fp8_h16[(pk >>  8) & 0xFFu]) << 16);
            uint32_t w1 = static_cast<uint32_t>(s_fp8_h16[(pk >> 16) & 0xFFu]) |
                         (static_cast<uint32_t>(s_fp8_h16[(pk >> 24) & 0xFFu]) << 16);
            ink_f16x2_t wf0, wf1;
            memcpy(&wf0, &w0, 4); memcpy(&wf1, &w1, 4);
            const ink_f16x2_t* xp = s_xh2 + (b << 6) + (lane << 1);
            float d = ink_fdot2(wf0, xp[0], 0.0f);
            d = ink_fdot2(wf1, xp[1], d);
            acc = fmaf(d, ms, acc);
        }
        return ink_wave32_sum(acc) * row_scale;
    } else if (codec == Codec::ROQ_L3) {
        const BlockL3* blks = reinterpret_cast<const BlockL3*>(row_body);
        const int g = lane >> 3;
        const int s_word = lane >> 3;
        const int s_shift = (lane & 7) << 2;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockL3& blk = blks[b];
            uint8_t idx = blk.idx[lane];
            uint32_t smask = (blk.signs[s_word] >> s_shift) & 0xFu;
            float ms = ink_fp8_to_f32(blk.micro_scales[g]);
            uint32_t c01 = s_cb4_pk[static_cast<int>(idx) * 2 + 0];
            uint32_t c23 = s_cb4_pk[static_cast<int>(idx) * 2 + 1];
            // XOR sign bits of packed FP16 pairs!
            uint32_t x01 = ((smask & 1u) ? 0x00008000u : 0u) | ((smask & 2u) ? 0x80000000u : 0u);
            uint32_t x23 = ((smask & 4u) ? 0x00008000u : 0u) | ((smask & 8u) ? 0x80000000u : 0u);
            c01 ^= x01; c23 ^= x23;
            ink_f16x2_t cf0, cf1;
            memcpy(&cf0, &c01, 4); memcpy(&cf1, &c23, 4);
            const ink_f16x2_t* xp = s_xh2 + (b << 6) + (lane << 1);
            float d = ink_fdot2(cf0, xp[0], 0.0f);
            d = ink_fdot2(cf1, xp[1], d);
            acc = fmaf(d, ms, acc);
        }
        return ink_wave32_sum(acc) * row_scale;
    } else if (codec == Codec::ROQ_L2) {
        const BlockL2* blks = reinterpret_cast<const BlockL2*>(row_body);
        const int g = lane >> 3;
        for (int b = 0; b < num_blocks; ++b) {
            const BlockL2& blk = blks[b];
            uint8_t idx = blk.idx[lane];
            float ms = ink_fp8_to_f32(blk.micro_scales[g]);
            uint32_t c01 = s_cb4_pk[static_cast<int>(idx) * 2 + 0];
            uint32_t c23 = s_cb4_pk[static_cast<int>(idx) * 2 + 1];
            ink_f16x2_t cf0, cf1;
            memcpy(&cf0, &c01, 4); memcpy(&cf1, &c23, 4);
            const ink_f16x2_t* xp = s_xh2 + (b << 6) + (lane << 1);
            float d = ink_fdot2(cf0, xp[0], 0.0f);
            d = ink_fdot2(cf1, xp[1], d);
            acc = fmaf(d, ms, acc);
        }
        return ink_wave32_sum(acc) * row_scale;
    } else if (is_qt_codec(codec)) {
        const size_t blk_bytes = block_bytes_for_codec(codec);
        const ink_f16x2_t* q0 = reinterpret_cast<const ink_f16x2_t*>(qt0_lut);
        const ink_f16x2_t* q1 = reinterpret_cast<const ink_f16x2_t*>(qt1_lut);
        for (int b = lane; b < num_blocks; b += 32) {
            const uint8_t* bp = row_body + static_cast<size_t>(b) * blk_bytes;
            const ink_f16x2_t* xh64 = s_xh2 + (b << 6);
            if (codec == Codec::ROQ_QT10)       acc += ink_dot128_qt_h2_fdot2<2, 2>(bp, xh64, q0, nullptr);
            else if (codec == Codec::ROQ_QT125) acc += ink_dot128_qt_h2_fdot2<4, 5>(bp, xh64, q0, q1);
            else if (codec == Codec::ROQ_QT15)  acc += ink_dot128_qt_h2_fdot2<2, 3>(bp, xh64, q0, nullptr);
            else if (codec == Codec::ROQ_QT175) acc += ink_dot128_qt_h2_fdot2<4, 7>(bp, xh64, q0, q1);
            else if (codec == Codec::ROQ_QT20)  acc += ink_dot128_qt_h2_fdot2<2, 4>(bp, xh64, q0, nullptr);
            else if (codec == Codec::ROQ_QT25)  acc += ink_dot128_qt_h2_fdot2<2, 5>(bp, xh64, q0, nullptr);
            else                                acc += ink_dot128_qt_h2_fdot2<2, 6>(bp, xh64, q0, nullptr);
        }
        return ink_wave32_sum(acc) * row_scale;
    } else if (codec == Codec::BF16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row_body);
        for (int k = lane * 4; k < K; k += 128) {
            uint2 w4 = *reinterpret_cast<const uint2*>(bp + k);
            float4 xv = *reinterpret_cast<const float4*>(x_row_f32 + k);
            acc = fmaf(ink_bf16_to_f32(w4.x & 0xFFFFu), xv.x, acc);
            acc = fmaf(ink_bf16_to_f32(w4.x >> 16),     xv.y, acc);
            acc = fmaf(ink_bf16_to_f32(w4.y & 0xFFFFu), xv.z, acc);
            acc = fmaf(ink_bf16_to_f32(w4.y >> 16),     xv.w, acc);
        }
        return ink_wave32_sum(acc);
    }
    return 0.0f;
}

// MoE Stage 1: Gate + Up + SiTU (8 waves = 256 threads = 8 output channels per block, LDS-staged x + LUT/CB!)
// Grid: (ceil(I / 8), top_k, T), Block: 256
__global__ __launch_bounds__(256)
void ink2_moe_gu_situ_kernel(const float* __restrict__ x_raw,
                             const float* __restrict__ x_rot,
                             const int32_t* __restrict__ topk_ids,
                             const void* __restrict__ w13_payload,
                             Codec w13_codec,
                             const __half* __restrict__ cb_4d_256,
                             const __half* __restrict__ cb_4d_pos_256,
                             const __half* __restrict__ qt10_v2,
                             const __half* __restrict__ qt125_0_v2,
                             const __half* __restrict__ qt125_1_v2,
                             const __half* __restrict__ qt15_v2,
                             const __half* __restrict__ qt175_0_v2,
                             const __half* __restrict__ qt175_1_v2,
                             const __half* __restrict__ qt20_v2,
                             const __half* __restrict__ qt25_v2,
                             const __half* __restrict__ qt30_v2,
                             float* __restrict__ act_out, // [T * top_k, I]
                             int T, int H, int I,
                             int expert_start, int local_experts, int top_k,
                             float gate_cap, float up_cap) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int col = blockIdx.x * 8 + wid;
    const int k_idx = blockIdx.y;
    const int t = blockIdx.z;
    if (k_idx >= top_k || t >= T) return;

    int eid = topk_ids[t * top_k + k_idx];
    int local_e = eid - expert_start;
    if (local_e < 0 || local_e >= local_experts) return;

    Codec c;
    const float* rscales = nullptr;
    const uint8_t* body = nullptr;
    resolve_expert_slice(w13_payload, w13_codec, local_e, 2 * I, H, c, rscales, body);

    const bool use_raw = (c == Codec::ROQ_NVFP4 || c == Codec::ROQ_FP8M || c == Codec::BF16);
    const float* x_row = (use_raw ? x_raw : x_rot) + static_cast<size_t>(t) * H;

    // LDS: 2KB codebook/LUT + up to 4.6KB FP16 x_row (total ~6.7 KB -> high occupancy!)
    __shared__ uint32_t s_table[512]; // 2048 bytes: serves as f16x2[256] LUT OR fp8_h16[256] OR cb4_pk[512]
    extern __shared__ ink_f16x2_t s_xh2[]; // [H / 2]

    if (c == Codec::ROQ_NVFP4) {
        ink_f16x2_t* lut = reinterpret_cast<ink_f16x2_t*>(s_table);
        lut[tid] = ink_f16x2_t{static_cast<_Float16>(kInkFP4E2M1[tid & 15]),
                               static_cast<_Float16>(kInkFP4E2M1[(tid >> 4) & 15])};
    } else if (c == Codec::ROQ_L4_NF4) {
        ink_f16x2_t* lut = reinterpret_cast<ink_f16x2_t*>(s_table);
        lut[tid] = ink_f16x2_t{static_cast<_Float16>(kInkNF4[tid & 15]),
                               static_cast<_Float16>(kInkNF4[(tid >> 4) & 15])};
    } else if (c == Codec::ROQ_FP8M) {
        uint16_t* fp8_lut = reinterpret_cast<uint16_t*>(s_table);
        __half hh = __float2half(ink_fp8_to_f32(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &hh, 2);
        fp8_lut[tid] = bits;
    } else if (c == Codec::ROQ_L3) {
        const uint32_t* src_cb = reinterpret_cast<const uint32_t*>(cb_4d_pos_256);
        s_table[tid]       = src_cb[tid];
        s_table[tid + 256] = src_cb[tid + 256];
    } else if (c == Codec::ROQ_L2) {
        const uint32_t* src_cb = reinterpret_cast<const uint32_t*>(cb_4d_256);
        s_table[tid]       = src_cb[tid];
        s_table[tid + 256] = src_cb[tid + 256];
    }

    // Cooperatively load & convert x_row [H] -> FP16x2 [H/2] ONCE for all 8 waves (16 dot products!)
    if (c != Codec::BF16) {
        const int half_h = H >> 1;
        for (int i = tid; i < half_h; i += 256) {
            float2 xf = *reinterpret_cast<const float2*>(x_row + (i << 1));
            s_xh2[i] = ink_f16x2_t{static_cast<_Float16>(xf.x), static_cast<_Float16>(xf.y)};
        }
    }
    __syncthreads();

    if (col >= I) return;

    size_t row_bytes = (c == Codec::BF16) ? static_cast<size_t>(H) * 2
                                          : static_cast<size_t>(H >> 7) * block_bytes_for_codec(c);
    float g_sc = rscales ? rscales[col] : 1.0f;
    float u_sc = rscales ? rscales[I + col] : 1.0f;

    const ink_f16x2_t* lut256 = reinterpret_cast<const ink_f16x2_t*>(s_table);
    const uint16_t* fp8_lut = reinterpret_cast<const uint16_t*>(s_table);
    const __half* qt0 = (c == Codec::ROQ_QT10) ? qt10_v2 :
                        ((c == Codec::ROQ_QT125) ? qt125_0_v2 :
                         ((c == Codec::ROQ_QT15) ? qt15_v2 :
                          ((c == Codec::ROQ_QT175) ? qt175_0_v2 :
                           ((c == Codec::ROQ_QT20) ? qt20_v2 :
                            ((c == Codec::ROQ_QT25) ? qt25_v2 : qt30_v2)))));
    const __half* qt1 = (c == Codec::ROQ_QT125) ? qt125_1_v2 : qt175_1_v2;

    float g = wave32_row_dot_fast(s_xh2, x_row, body + static_cast<size_t>(col) * row_bytes,
                                  g_sc, c, lut256, fp8_lut, s_table, qt0, qt1, H, lane);
    float u = wave32_row_dot_fast(s_xh2, x_row, body + static_cast<size_t>(I + col) * row_bytes,
                                  u_sc, c, lut256, fp8_lut, s_table, qt0, qt1, H, lane);

    if (lane == 0) {
        act_out[static_cast<size_t>(t * top_k + k_idx) * I + col] = ink_situ(g, u, gate_cap, up_cap);
    }
}

// MoE Stage 2: Down Projection + Weighted Combine (8 waves = 256 threads = 8 hidden rows per block, LDS-staged act + LUT/CB!)
// Grid: (ceil(H / 8), T), Block: 256
__global__ __launch_bounds__(256)
void ink2_moe_down_combine_kernel(const float* __restrict__ act_in,
                                  const int32_t* __restrict__ topk_ids,
                                  const float* __restrict__ topk_weights,
                                  const void* __restrict__ w2_payload,
                                  Codec w2_codec,
                                  const __half* __restrict__ cb_4d_256,
                                  const __half* __restrict__ cb_4d_pos_256,
                                  const __half* __restrict__ qt10_v2,
                                  const __half* __restrict__ qt125_0_v2,
                                  const __half* __restrict__ qt125_1_v2,
                                  const __half* __restrict__ qt15_v2,
                                  const __half* __restrict__ qt175_0_v2,
                                  const __half* __restrict__ qt175_1_v2,
                                  const __half* __restrict__ qt20_v2,
                                  const __half* __restrict__ qt25_v2,
                                  const __half* __restrict__ qt30_v2,
                                  float* __restrict__ out, // [T, H]
                                  int T, int H, int I,
                                  int expert_start, int local_experts, int top_k) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + wid;
    const int t = blockIdx.y;
    if (t >= T) return;

    __shared__ uint32_t s_table[512]; // 2KB LUT/CB
    extern __shared__ ink_f16x2_t s_ah2[]; // [I / 2]

    // Preload homogeneous LUT/CB once if not EXPERT_MIXED
    if (w2_codec == Codec::ROQ_NVFP4) {
        ink_f16x2_t* lut = reinterpret_cast<ink_f16x2_t*>(s_table);
        lut[tid] = ink_f16x2_t{static_cast<_Float16>(kInkFP4E2M1[tid & 15]),
                               static_cast<_Float16>(kInkFP4E2M1[(tid >> 4) & 15])};
    } else if (w2_codec == Codec::ROQ_L4_NF4) {
        ink_f16x2_t* lut = reinterpret_cast<ink_f16x2_t*>(s_table);
        lut[tid] = ink_f16x2_t{static_cast<_Float16>(kInkNF4[tid & 15]),
                               static_cast<_Float16>(kInkNF4[(tid >> 4) & 15])};
    } else if (w2_codec == Codec::ROQ_FP8M) {
        uint16_t* fp8_lut = reinterpret_cast<uint16_t*>(s_table);
        __half hh = __float2half(ink_fp8_to_f32(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &hh, 2);
        fp8_lut[tid] = bits;
    } else if (w2_codec == Codec::ROQ_L3) {
        const uint32_t* src_cb = reinterpret_cast<const uint32_t*>(cb_4d_pos_256);
        s_table[tid]       = src_cb[tid];
        s_table[tid + 256] = src_cb[tid + 256];
    } else if (w2_codec == Codec::ROQ_L2) {
        const uint32_t* src_cb = reinterpret_cast<const uint32_t*>(cb_4d_256);
        s_table[tid]       = src_cb[tid];
        s_table[tid + 256] = src_cb[tid + 256];
    }
    __syncthreads();

    float total = 0.0f;
    const int half_i = I >> 1;
    const ink_f16x2_t* lut256 = reinterpret_cast<const ink_f16x2_t*>(s_table);
    const uint16_t* fp8_lut = reinterpret_cast<const uint16_t*>(s_table);

    for (int k_idx = 0; k_idx < top_k; ++k_idx) {
        int eid = topk_ids[t * top_k + k_idx];
        int local_e = eid - expert_start;
        if (local_e < 0 || local_e >= local_experts) continue;

        Codec c;
        const float* rscales = nullptr;
        const uint8_t* body = nullptr;
        resolve_expert_slice(w2_payload, w2_codec, local_e, H, I, c, rscales, body);

        const float* a_row = act_in + static_cast<size_t>(t * top_k + k_idx) * I;

        // Stage a_row [I] -> FP16x2 [I/2] in LDS ONCE for all 8 waves!
        if (c != Codec::BF16) {
            for (int i = tid; i < half_i; i += 256) {
                float2 af = *reinterpret_cast<const float2*>(a_row + (i << 1));
                s_ah2[i] = ink_f16x2_t{static_cast<_Float16>(af.x), static_cast<_Float16>(af.y)};
            }
            if (w2_codec == Codec::EXPERT_MIXED) {
                if (c == Codec::ROQ_L3) {
                    const uint32_t* src_cb = reinterpret_cast<const uint32_t*>(cb_4d_pos_256);
                    s_table[tid] = src_cb[tid]; s_table[tid + 256] = src_cb[tid + 256];
                } else if (c == Codec::ROQ_L2) {
                    const uint32_t* src_cb = reinterpret_cast<const uint32_t*>(cb_4d_256);
                    s_table[tid] = src_cb[tid]; s_table[tid + 256] = src_cb[tid + 256];
                } else if (c == Codec::ROQ_NVFP4) {
                    ink_f16x2_t* lut = reinterpret_cast<ink_f16x2_t*>(s_table);
                    lut[tid] = ink_f16x2_t{static_cast<_Float16>(kInkFP4E2M1[tid & 15]),
                                           static_cast<_Float16>(kInkFP4E2M1[(tid >> 4) & 15])};
                } else if (c == Codec::ROQ_L4_NF4) {
                    ink_f16x2_t* lut = reinterpret_cast<ink_f16x2_t*>(s_table);
                    lut[tid] = ink_f16x2_t{static_cast<_Float16>(kInkNF4[tid & 15]),
                                           static_cast<_Float16>(kInkNF4[(tid >> 4) & 15])};
                }
            }
            __syncthreads();
        }

        if (row < H) {
            size_t row_bytes = (c == Codec::BF16) ? static_cast<size_t>(I) * 2
                                                  : static_cast<size_t>(I >> 7) * block_bytes_for_codec(c);
            float rsc = rscales ? rscales[row] : 1.0f;
            const __half* qt0 = (c == Codec::ROQ_QT10) ? qt10_v2 :
                                ((c == Codec::ROQ_QT125) ? qt125_0_v2 :
                                 ((c == Codec::ROQ_QT15) ? qt15_v2 :
                                  ((c == Codec::ROQ_QT175) ? qt175_0_v2 :
                                   ((c == Codec::ROQ_QT20) ? qt20_v2 :
                                    ((c == Codec::ROQ_QT25) ? qt25_v2 : qt30_v2)))));
            const __half* qt1 = (c == Codec::ROQ_QT125) ? qt125_1_v2 : qt175_1_v2;
            float dot = wave32_row_dot_fast(s_ah2, a_row, body + static_cast<size_t>(row) * row_bytes,
                                            rsc, c, lut256, fp8_lut, s_table, qt0, qt1, I, lane);
            total = fmaf(dot, topk_weights[t * top_k + k_idx], total);
        }
        if (c != Codec::BF16) __syncthreads();
    }
    if (row < H && lane == 0) {
        out[static_cast<size_t>(t) * H + row] = total;
    }
}

// ============================================================================
// 10. Logit Softcap & Small FP16 Linear
// ============================================================================
__global__ void ink2_softcap_kernel(float* __restrict__ logits, int total_elems, float cap, float inv_cap) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    logits[idx] = cap * ink_safe_tanh(logits[idx] * inv_cap);
}

__global__ __launch_bounds__(128)
void ink2_fp16_linear_kernel(const float* __restrict__ x,
                             const uint16_t* __restrict__ w_f16,
                             float* __restrict__ y,
                             int M, int N, int K) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const float* xm = x + static_cast<size_t>(m) * K;
    const uint16_t* wr = w_f16 + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int k = lane * 4; k < K; k += 128) {
        uint2 w4 = *reinterpret_cast<const uint2*>(wr + k);
        float4 x4 = *reinterpret_cast<const float4*>(xm + k);
        acc = fmaf(ink_f16_to_f32(w4.x & 0xFFFFu), x4.x, acc);
        acc = fmaf(ink_f16_to_f32(w4.x >> 16),     x4.y, acc);
        acc = fmaf(ink_f16_to_f32(w4.y & 0xFFFFu), x4.z, acc);
        acc = fmaf(ink_f16_to_f32(w4.y >> 16),     x4.w, acc);
    }
    acc = ink_wave32_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + row] = acc;
}

} // namespace

// ============================================================================
// Ink2KVCacheVisit Implementation
// ============================================================================
void Ink2KVCacheVisit::allocate(int initial_cap, int hard_max, int kv_heads, int hdim,
                                bool global, KVCodec kvc, int device_id) {
    free_all(device_id);
    codec = (kvc == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;
    is_global = global;
    ring_cap = initial_cap;
    hard_max_tokens = hard_max;
    local_kv_heads = kv_heads;
    head_dim = hdim;

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    size_t elem_bytes = (codec == KVCodec::FP8) ? 1 : 2;
    size_t data_bytes = static_cast<size_t>(local_kv_heads) * ring_cap * head_dim * elem_bytes;
    ROQ_HIP_CHECK(hipMalloc(&d_k_data, data_bytes));
    ROQ_HIP_CHECK(hipMalloc(&d_v_data, data_bytes));
    ROQ_HIP_CHECK(hipMemset(d_k_data, 0, data_bytes));
    ROQ_HIP_CHECK(hipMemset(d_v_data, 0, data_bytes));
    if (codec == KVCodec::FP8) {
        size_t sc_bytes = static_cast<size_t>(local_kv_heads) * ring_cap * sizeof(__half);
        ROQ_HIP_CHECK(hipMalloc(&d_k_scale, sc_bytes));
        ROQ_HIP_CHECK(hipMalloc(&d_v_scale, sc_bytes));
        ROQ_HIP_CHECK(hipMemset(d_k_scale, 0, sc_bytes));
        ROQ_HIP_CHECK(hipMemset(d_v_scale, 0, sc_bytes));
    }
}

bool Ink2KVCacheVisit::ensure_capacity(int needed_tokens, int cur_tokens, int device_id, hipStream_t stream) {
    if (!is_global || needed_tokens <= ring_cap) return false;
    int new_cap = ring_cap;
    while (new_cap < needed_tokens) {
        new_cap = std::min(new_cap * 2, hard_max_tokens);
        if (new_cap >= hard_max_tokens) break;
    }
    if (new_cap <= ring_cap) return false;

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    size_t elem_bytes = (codec == KVCodec::FP8) ? 1 : 2;
    size_t new_data_bytes = static_cast<size_t>(local_kv_heads) * new_cap * head_dim * elem_bytes;
    uint8_t *nk = nullptr, *nv = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&nk, new_data_bytes));
    ROQ_HIP_CHECK(hipMalloc(&nv, new_data_bytes));

    int copy_toks = std::min(cur_tokens, ring_cap);
    if (copy_toks > 0) {
        size_t row_bytes = static_cast<size_t>(copy_toks) * head_dim * elem_bytes;
        for (int h = 0; h < local_kv_heads; ++h) {
            size_t old_off = static_cast<size_t>(h) * ring_cap * head_dim * elem_bytes;
            size_t new_off = static_cast<size_t>(h) * new_cap * head_dim * elem_bytes;
            ROQ_HIP_CHECK(hipMemcpyAsync(nk + new_off, d_k_data + old_off, row_bytes, hipMemcpyDeviceToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(nv + new_off, d_v_data + old_off, row_bytes, hipMemcpyDeviceToDevice, stream));
        }
    }
    __half *nks = nullptr, *nvs = nullptr;
    if (codec == KVCodec::FP8) {
        size_t new_sc_bytes = static_cast<size_t>(local_kv_heads) * new_cap * sizeof(__half);
        ROQ_HIP_CHECK(hipMalloc(&nks, new_sc_bytes));
        ROQ_HIP_CHECK(hipMalloc(&nvs, new_sc_bytes));
        if (copy_toks > 0) {
            for (int h = 0; h < local_kv_heads; ++h) {
                ROQ_HIP_CHECK(hipMemcpyAsync(nks + static_cast<size_t>(h) * new_cap,
                                             d_k_scale + static_cast<size_t>(h) * ring_cap,
                                             copy_toks * sizeof(__half), hipMemcpyDeviceToDevice, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(nvs + static_cast<size_t>(h) * new_cap,
                                             d_v_scale + static_cast<size_t>(h) * ring_cap,
                                             copy_toks * sizeof(__half), hipMemcpyDeviceToDevice, stream));
            }
        }
    }
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    (void)hipFree(d_k_data); (void)hipFree(d_v_data);
    d_k_data = nk; d_v_data = nv;
    if (codec == KVCodec::FP8) {
        (void)hipFree(d_k_scale); (void)hipFree(d_v_scale);
        d_k_scale = nks; d_v_scale = nvs;
    }
    ring_cap = new_cap;
    return true;
}

void Ink2KVCacheVisit::free_all(int device_id) {
    if (!d_k_data && !d_v_data && !d_k_scale && !d_v_scale) return;
    (void)hipSetDevice(device_id);
    if (d_k_data) { (void)hipFree(d_k_data); d_k_data = nullptr; }
    if (d_v_data) { (void)hipFree(d_v_data); d_v_data = nullptr; }
    if (d_k_scale) { (void)hipFree(d_k_scale); d_k_scale = nullptr; }
    if (d_v_scale) { (void)hipFree(d_v_scale); d_v_scale = nullptr; }
    ring_cap = 0;
}

size_t Ink2KVCacheVisit::vram_bytes() const {
    if (ring_cap <= 0) return 0;
    size_t elem_bytes = (codec == KVCodec::FP8) ? 1 : 2;
    size_t total = 2ULL * local_kv_heads * ring_cap * head_dim * elem_bytes;
    if (codec == KVCodec::FP8) total += 2ULL * local_kv_heads * ring_cap * sizeof(__half);
    return total;
}

// ============================================================================
// Public Launch Wrappers
// ============================================================================
void launch_ink2_embed_norm(const int32_t* d_tokens,
                            const void* d_tok_emb, Codec emb_codec,
                            int vocab_size,
                            const DeviceCodebooks& cb,
                            const float* d_embed_norm_w,
                            float* d_out,
                            int T, int H, float eps, hipStream_t stream) {
    (void)cb;
    if (emb_codec == Codec::BF16) {
        hipLaunchKernelGGL(ink2_embed_norm_bf16_kernel, dim3(T), dim3(256), 0, stream,
                           d_tokens, reinterpret_cast<const uint16_t*>(d_tok_emb),
                           d_embed_norm_w, d_out, T, H, eps);
    } else {
        size_t hdr = row_scales_padded_bytes(vocab_size, emb_codec);
        const float* rscales = (hdr > 0) ? reinterpret_cast<const float*>(d_tok_emb) : nullptr;
        const uint8_t* body = reinterpret_cast<const uint8_t*>(d_tok_emb) + hdr;
        hipLaunchKernelGGL(ink2_embed_norm_quant_kernel, dim3(T), dim3(256), 0, stream,
                           d_tokens, body, rscales, emb_codec,
                           d_embed_norm_w, d_out, T, H, eps);
    }
}

void launch_ink2_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                         int T, int H, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_rmsnorm_kernel, dim3(T), dim3(256), 0, stream,
                       d_x, d_w, d_out, T, H, eps);
}

void launch_ink2_attn_res(const float* d_blocks, const float* d_partial,
                          const float* d_queries, const float* d_norm_w,
                          float* d_out, int T, int H, int n_blocks, int n_queries,
                          bool apply_norm, int norm_stride, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_attn_res_kernel, dim3(n_queries, T), dim3(256), 0, stream,
                       d_blocks, d_partial, d_queries, d_norm_w, d_out,
                       T, H, n_blocks, n_queries, apply_norm, norm_stride, eps);
}

void launch_ink2_loop_messages(const float* d_blocks, const float* d_p,
                               const float* d_all_queries,
                               float* d_bank0_norm, float* d_bank1_norm,
                               float* d_msg_weights, int T, int H, float eps, hipStream_t stream) {
    size_t smem = static_cast<size_t>(2 * H) * sizeof(float);
    hipLaunchKernelGGL(ink2_loop_messages_kernel, dim3(T), dim3(256), smem, stream,
                       d_blocks, d_p, d_all_queries, d_bank0_norm, d_bank1_norm, d_msg_weights,
                       T, H, eps);
}

void launch_ink2_loop_control(const float* d_h, const float* d_bank0_norm,
                              const float* d_bank1_norm, const float* d_msg_w,
                              const uint16_t* d_down_f16, const uint16_t* d_forget_f16,
                              const uint16_t* d_gain_f16, const float* d_norm_w,
                              float* d_hm_scratch, float* d_zeta_scratch,
                              float* d_out, int T, int H, int gate_rank,
                              bool apply_norm, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_loop_norm_pair_kernel, dim3(T), dim3(256), 0, stream,
                       d_h, d_bank0_norm, d_bank1_norm, d_msg_w, d_hm_scratch, T, H, eps);
    hipLaunchKernelGGL(ink2_loop_ctrl_down_kernel, dim3(gate_rank, T), dim3(256), 0, stream,
                       d_hm_scratch, d_down_f16, d_zeta_scratch, T, H * 2, gate_rank);
    hipLaunchKernelGGL(ink2_loop_ctrl_apply_kernel, dim3((H + 63) / 64, T), dim3(64), 0, stream,
                       d_h, d_bank0_norm, d_bank1_norm, d_msg_w, d_zeta_scratch,
                       d_forget_f16, d_gain_f16, d_out, T, H, gate_rank);
    if (apply_norm && d_norm_w) {
        launch_ink2_rmsnorm(d_out, d_norm_w, d_out, T, H, eps, stream);
    }
}

void launch_ink2_short_conv(const float* d_x, const float* d_w, const float* d_dyn,
                            float* d_hist, float* d_out,
                            int T, int C, bool is_dyn, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_short_conv_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       d_x, d_w, d_dyn, d_hist, d_out, T, C, is_dyn);
}

void launch_ink2_short_conv_batch(const float* d_x, const float* d_w, const float* d_dyn,
                                  float* const* d_hist_ptrs, float* d_out,
                                  int B, int C, bool is_dyn, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_short_conv_batch_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       d_x, d_w, d_dyn, d_hist_ptrs, d_out, B, C, is_dyn);
}

void launch_ink2_short_conv_attn_partial(const float* d_x, const float* d_w,
                                         float* d_hist, const float* d_p,
                                         float* d_blocks, float* d_partial,
                                         int T, int H, int boundary_slot, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_short_conv_attn_partial_kernel, dim3((H + 255) / 256), dim3(256), 0, stream,
                       d_x, d_w, d_hist, d_p, d_blocks, d_partial, T, H, boundary_slot);
}

void launch_ink2_short_conv_attn_partial_batch(const float* d_x, const float* d_w,
                                               float* const* d_hist_ptrs, const float* d_p,
                                               float* d_blocks, float* d_partial,
                                               int B, int H, int boundary_slot, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_short_conv_attn_partial_batch_kernel, dim3((H + 255) / 256, B), dim3(256), 0, stream,
                       d_x, d_w, d_hist_ptrs, d_p, d_blocks, d_partial, B, H, boundary_slot);
}

void launch_ink2_short_conv_mlp_partial(const float* d_x, const float* d_w,
                                        float* d_hist, const float* d_partial,
                                        float* d_p, int T, int H, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_short_conv_mlp_partial_kernel, dim3((H + 255) / 256), dim3(256), 0, stream,
                       d_x, d_w, d_hist, d_partial, d_p, T, H);
}

void launch_ink2_short_conv_mlp_partial_batch(const float* d_x, const float* d_w,
                                              float* const* d_hist_ptrs, const float* d_partial,
                                              float* d_p, int B, int H, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_short_conv_mlp_partial_batch_kernel, dim3((H + 255) / 256, B), dim3(256), 0, stream,
                       d_x, d_w, d_hist_ptrs, d_partial, d_p, B, H);
}

void launch_ink2_attn_prep(const float* d_qgrs, const float* d_k_conv, const float* d_v_conv,
                           const float* d_q_clip, const float* d_rel_clip,
                           __half* d_q_f16, __half* d_r_f16,
                           const Ink2KVCacheVisit& kv,
                           int T, int pos_start,
                           int local_q_heads, int local_kv_heads, int qgrs_stride,
                           float qk_clip, float rel_clip,
                           float log_floor, float log_alpha, float eps,
                           hipStream_t stream, const int32_t* d_pos_ptr) {
    dim3 grid(local_q_heads + 2 * local_kv_heads, T);
    hipLaunchKernelGGL(ink2_attn_prep_kernel, grid, dim3(32), 0, stream,
                       d_qgrs, d_k_conv, d_v_conv, d_q_clip, d_rel_clip,
                       d_q_f16, d_r_f16,
                       kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                       kv.ring_cap, kv.codec, kv.is_global,
                       T, pos_start, d_pos_ptr, local_q_heads, local_kv_heads, qgrs_stride,
                       qk_clip, rel_clip, 1.0f / log_floor, log_alpha, eps);
}

void launch_ink2_attn_prep_batch(const float* d_qgrs, const float* d_k_conv, const float* d_v_conv,
                                 const float* d_q_clip, const float* d_rel_clip,
                                 __half* d_q_f16, __half* d_r_f16,
                                 uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                 __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                 const int32_t* d_ring_caps, const int32_t* d_pos_arr,
                                 KVCodec kv_codec, bool is_global,
                                 int B, int local_q_heads, int local_kv_heads, int qgrs_stride,
                                 float qk_clip, float rel_clip,
                                 float log_floor, float log_alpha, float eps,
                                 hipStream_t stream) {
    dim3 grid(local_q_heads + 2 * local_kv_heads, B);
    hipLaunchKernelGGL(ink2_attn_prep_batch_kernel, grid, dim3(32), 0, stream,
                       d_qgrs, d_k_conv, d_v_conv, d_q_clip, d_rel_clip,
                       d_q_f16, d_r_f16,
                       d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_ring_caps, d_pos_arr,
                       kv_codec, is_global, B, local_q_heads, local_kv_heads, qgrs_stride,
                       qk_clip, rel_clip, 1.0f / log_floor, log_alpha, eps);
}

void launch_ink2_attention(const __half* d_q_f16, const __half* d_r_f16,
                           const float* d_qgrs, const __half* d_rel_bias,
                           const Ink2KVCacheVisit& kv,
                           float* d_out, float* d_split_partial,
                           int T, int pos_start,
                           int local_q_heads, int local_kv_heads, int qgrs_stride,
                           int window, int max_splits,
                           hipStream_t stream, const int32_t* d_pos_ptr) {
    if (T >= 16 && d_pos_ptr == nullptr) {
        const bool is_fp8 = (kv.codec == KVCodec::FP8);
        const bool pow2   = (kv.ring_cap > 0) && ((kv.ring_cap & (kv.ring_cap - 1)) == 0);
        const int  rmask  = pow2 ? (kv.ring_cap - 1) : 0;
        const dim3 grid(local_q_heads, (T + 15) / 16);
        auto launch = [&](auto fp8_tag, auto p2_tag) {
            hipLaunchKernelGGL((ink2_attn_prefill_wmma_kernel<decltype(fp8_tag)::value, decltype(p2_tag)::value>),
                               grid, dim3(128), 0, stream,
                               d_q_f16, d_r_f16, d_qgrs, d_rel_bias,
                               kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                               kv.ring_cap, rmask, d_out, T, pos_start,
                               local_q_heads, local_kv_heads, qgrs_stride, window);
        };
        if (is_fp8) {
            if (pow2) launch(std::true_type{}, std::true_type{});
            else      launch(std::true_type{}, std::false_type{});
        } else {
            if (pow2) launch(std::false_type{}, std::true_type{});
            else      launch(std::false_type{}, std::false_type{});
        }
        return;
    }
    int eff_len = (window > 0) ? std::min(pos_start + T, window) : (pos_start + T);
    bool use_splitk = (T <= 4 && d_split_partial != nullptr && max_splits > 1 &&
                       (d_pos_ptr != nullptr || eff_len >= 512));
    if (use_splitk) {
        int splits = d_pos_ptr ? std::min(max_splits, 16)
                               : std::min(max_splits, std::max(2, eff_len / 256));
        hipLaunchKernelGGL(ink2_attn_splitk_kernel, dim3(local_q_heads, splits, T), dim3(128), 0, stream,
                           d_q_f16, d_r_f16, d_rel_bias,
                           kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                           kv.ring_cap, kv.codec, d_split_partial,
                           T, pos_start, d_pos_ptr, local_q_heads, local_kv_heads, window, splits);
        hipLaunchKernelGGL(ink2_attn_splitk_reduce_kernel, dim3(local_q_heads, T), dim3(32), 0, stream,
                           d_split_partial, d_qgrs, d_out, T, local_q_heads, qgrs_stride, splits);
    } else {
        hipLaunchKernelGGL(ink2_attn_direct_kernel, dim3(local_q_heads, T), dim3(256), 0, stream,
                           d_q_f16, d_r_f16, d_qgrs, d_rel_bias,
                           kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                           kv.ring_cap, kv.codec, d_out,
                           T, pos_start, d_pos_ptr, local_q_heads, local_kv_heads, qgrs_stride, window);
    }
}

void launch_ink2_attention_batch(const __half* d_q_f16, const __half* d_r_f16,
                                 const float* d_qgrs, const __half* d_rel_bias,
                                 uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                 __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                 const int32_t* d_ring_caps, const int32_t* d_pos_arr,
                                 KVCodec kv_codec, float* d_out,
                                 int B, int local_q_heads, int local_kv_heads, int qgrs_stride,
                                 int window, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_attn_batch_kernel, dim3(local_q_heads, B), dim3(256), 0, stream,
                       d_q_f16, d_r_f16, d_qgrs, d_rel_bias,
                       d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_ring_caps, d_pos_arr,
                       kv_codec, d_out, B, local_q_heads, local_kv_heads, qgrs_stride, window);
}

void launch_ink2_router_topk(const float* d_logits, const float* d_bias,
                             int32_t* d_topk_ids, float* d_topk_weights,
                             int T, int num_experts, int top_k, float route_scale,
                             hipStream_t stream) {
    hipLaunchKernelGGL(ink2_router_topk_kernel, dim3(T), dim3(32), 0, stream,
                       d_logits, d_bias, d_topk_ids, d_topk_weights,
                       T, num_experts, top_k, route_scale);
}

void launch_ink2_moe_forward(const float* d_x_raw, const float* d_x_rot,
                             const int32_t* d_topk_ids, const float* d_topk_weights,
                             const void* d_w13_payload, const void* d_w2_payload,
                             Codec w13_codec, Codec w2_codec, uint32_t w2_hadamard_seed,
                             float* d_act_scratch, float* d_out,
                             int T, int H, int I,
                             int expert_start, int local_experts, int top_k,
                             float gate_softcap, float up_softcap,
                             const DeviceCodebooks& cb, hipStream_t stream) {
    dim3 g1((I + 7) / 8, top_k, T);
    size_t smem1 = static_cast<size_t>(H) * 2;
    hipLaunchKernelGGL(ink2_moe_gu_situ_kernel, g1, dim3(256), smem1, stream,
                       d_x_raw, d_x_rot, d_topk_ids, d_w13_payload, w13_codec,
                       cb.d_cb_4d_256, cb.d_cb_4d_pos_256,
                       cb.d_qt10_v2, cb.d_qt125_0_v2, cb.d_qt125_1_v2, cb.d_qt15_v2,
                       cb.d_qt175_0_v2, cb.d_qt175_1_v2, cb.d_qt20_v2, cb.d_qt25_v2, cb.d_qt30_v2,
                       d_act_scratch,
                       T, H, I, expert_start, local_experts, top_k, gate_softcap, up_softcap);

    if (w2_hadamard_seed != 0 &&
        w2_codec != Codec::ROQ_NVFP4 && w2_codec != Codec::ROQ_FP8M && w2_codec != Codec::BF16) {
        launch_fwht128_rademacher(d_act_scratch, d_act_scratch, T * top_k, I,
                                  w2_hadamard_seed, false, stream);
    }

    dim3 g2((H + 7) / 8, T);
    size_t smem2 = static_cast<size_t>(I) * 2;
    hipLaunchKernelGGL(ink2_moe_down_combine_kernel, g2, dim3(256), smem2, stream,
                       d_act_scratch, d_topk_ids, d_topk_weights, d_w2_payload, w2_codec,
                       cb.d_cb_4d_256, cb.d_cb_4d_pos_256,
                       cb.d_qt10_v2, cb.d_qt125_0_v2, cb.d_qt125_1_v2, cb.d_qt15_v2,
                       cb.d_qt175_0_v2, cb.d_qt175_1_v2, cb.d_qt20_v2, cb.d_qt25_v2, cb.d_qt30_v2,
                       d_out,
                       T, H, I, expert_start, local_experts, top_k);
}

void launch_ink2_softcap(float* d_logits, int total_elems, float cap, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_softcap_kernel, dim3((total_elems + 255) / 256), dim3(256), 0, stream,
                       d_logits, total_elems, cap, 1.0f / cap);
}

void launch_ink2_fp16_linear(const float* d_x, const uint16_t* d_w_f16, float* d_y,
                             int M, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(ink2_fp16_linear_kernel, dim3((N + 3) / 4, M), dim3(128), 0, stream,
                       d_x, d_w_f16, d_y, M, N, K);
}

} // namespace roq
