// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/vision.h"
#include "roq/hip_utils.h"
#include <cmath>

namespace roq {

namespace {

using q4v_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using q4v_fp32x8_t = float  __attribute__((ext_vector_type(8)));

// Native gfx1201 BF16->FP32 WMMA Non-Causal FlashAttention-2 for Qwen4 ViT (head_dim <= 128, e.g. hd=72)
// Input Q, K, V: [num_heads, num_patches, head_dim]
// Output attn_out: [num_patches, num_heads, head_dim]
// Grid: (ceil(num_patches / 16), num_heads), Block: 128 (4 waves), ~19.1 KB LDS, 0 B scratch!
__global__ __launch_bounds__(128)
void vision_flash_attn_wmma_kernel(const float* __restrict__ Q,
                                   const float* __restrict__ K,
                                   const float* __restrict__ V,
                                   float* __restrict__ attn_out,
                                   int num_patches, int num_heads, int head_dim) {
    const int q_tok0 = blockIdx.x * 16;
    const int h      = blockIdx.y;
    const int q_cnt  = min(16, num_patches - q_tok0);
    if (h >= num_heads || q_cnt <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15; // 0..15
    const int lane_half = lane >> 4; // 0..1
    const size_t h_base = static_cast<size_t>(h) * num_patches * head_dim;
    const float scale   = rsqrtf(static_cast<float>(head_dim));

    __shared__ __bf16 sQ[16][128];  // 4,096 B
    __shared__ __bf16 sKV[64][68];  // 8,704 B
    __shared__ __bf16 sP[16][68];   // 2,176 B
    __shared__ float  sS[16][64];   // 4,096 B
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    // 1. Load Q[16, head_dim] * scale (zero-padded to 128) into sQ once
    for (int idx = tid; idx < 16 * 128; idx += 128) {
        const int r = idx >> 7;
        const int d = idx & 127;
        float val = (r < q_cnt && d < head_dim)
                    ? (Q[h_base + static_cast<size_t>(q_tok0 + r) * head_dim + d] * scale)
                    : 0.0f;
        sQ[r][d] = static_cast<__bf16>(val);
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    q4v_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < num_patches; k0 += 64) {
        const int k_cnt = min(64, num_patches - k0);

        // A. S[16, 64] = (Q * scale) @ K^T via gfx1201 BF16->FP32 WMMA!
        q4v_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            if (d_base >= head_dim) break;
            for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int kl = idx >> 6;
                const int dl = idx & 63;
                const int d  = d_base + dl;
                float kv = (kl < k_cnt && d < head_dim)
                           ? K[h_base + static_cast<size_t>(k0 + kl) * head_dim + d]
                           : 0.0f;
                sKV[kl][dl] = static_cast<__bf16>(kv);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                q4v_bf16x8_t af, bf;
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
            const int r = lane_half * 8 + i;
            sS[r][kl] = (r < q_cnt && kl < k_cnt) ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        // B. Online Softmax across 16 rows
        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = fmaxf(v0, v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = e0 + e1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor(ls, off, 32);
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
            o_acc[0][i] *= rsc;
            o_acc[1][i] *= rsc;
        }

        // C. O += P[16, 64] @ V[64, head_dim] via gfx1201 BF16->FP32 WMMA!
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            if (d_base >= head_dim) break;
            for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int kl = idx >> 6;
                const int dl = idx & 63;
                const int d  = d_base + dl;
                float vv = (kl < k_cnt && d < head_dim)
                           ? V[h_base + static_cast<size_t>(k0 + kl) * head_dim + d]
                           : 0.0f;
                sKV[dl][kl] = static_cast<__bf16>(vv);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                q4v_bf16x8_t af, bf;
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

    // D. Normalize & store [num_patches, num_heads, head_dim]
    #pragma unroll
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        if (d < head_dim) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lane_half * 8 + i;
                if (r < q_cnt) {
                    const float inv_l = 1.0f / fmaxf(s_l[r], 1e-12f);
                    attn_out[static_cast<size_t>(q_tok0 + r) * (num_heads * head_dim) + h * head_dim + d] =
                        o_acc[dq][i] * inv_l;
                }
            }
        }
    }
}

// Extract RGB pixels into [N_patches, 3 * 16 * 16 = 768] in exact Qwen4 2x2 spatial-merge-block order!
// Pixel normalization: p = rgb / 127.5f - 1.0f (mean=0.5, std=0.5)
__global__ __launch_bounds__(256)
void vision_extract_patches_kernel(const uint8_t* __restrict__ rgb,
                                   float* __restrict__ patches_out,
                                   int height, int width, int grid_h, int grid_w,
                                   int patch_size, int merge_size) {
    const int patch_idx = blockIdx.x;
    const int num_patches = grid_h * grid_w;
    if (patch_idx >= num_patches) return;

    const int blocks_w = grid_w / merge_size;
    const int in_col = patch_idx % merge_size;
    const int in_row = (patch_idx / merge_size) % merge_size;
    const int blk_col = (patch_idx / (merge_size * merge_size)) % blocks_w;
    const int blk_row = patch_idx / (merge_size * merge_size * blocks_w);

    const int row = blk_row * merge_size + in_row;
    const int col = blk_col * merge_size + in_col;
    const int y0 = row * patch_size;
    const int x0 = col * patch_size;

    const int patch_dim = 3 * patch_size * patch_size; // 768
    float* dst = patches_out + static_cast<size_t>(patch_idx) * patch_dim;

    for (int i = threadIdx.x; i < patch_dim; i += blockDim.x) {
        int c = i / (patch_size * patch_size);
        int rem = i % (patch_size * patch_size);
        int py = rem / patch_size;
        int px = rem % patch_size;
        int iy = y0 + py;
        int ix = x0 + px;
        float val = 0.0f;
        if (iy < height && ix < width) {
            val = static_cast<float>(rgb[(iy * width + ix) * 3 + c]) * (1.0f / 127.5f) - 1.0f;
        }
        dst[i] = val;
    }
}

// Add patch_embed bias + exact bilinear (align_corners=True) interpolated 48x48 pos_embed!
__global__ __launch_bounds__(256)
void vision_add_bias_pos_kernel(float* __restrict__ hidden,
                                const float* __restrict__ bias,
                                const float* __restrict__ pos_embed,
                                int grid_h, int grid_w, int side, int merge_size, int hidden_size) {
    const int patch_idx = blockIdx.x;
    const int num_patches = grid_h * grid_w;
    if (patch_idx >= num_patches) return;

    const int blocks_w = grid_w / merge_size;
    const int in_col = patch_idx % merge_size;
    const int in_row = (patch_idx / merge_size) % merge_size;
    const int blk_col = (patch_idx / (merge_size * merge_size)) % blocks_w;
    const int blk_row = patch_idx / (merge_size * merge_size * blocks_w);
    const int row = blk_row * merge_size + in_row;
    const int col = blk_col * merge_size + in_col;

    // Exact PyTorch F.interpolate(mode='bilinear', align_corners=True) coordinates
    float yf = (grid_h > 1) ? (static_cast<float>(row) * static_cast<float>(side - 1) / static_cast<float>(grid_h - 1)) : 0.0f;
    float xf = (grid_w > 1) ? (static_cast<float>(col) * static_cast<float>(side - 1) / static_cast<float>(grid_w - 1)) : 0.0f;
    int y0 = static_cast<int>(floorf(yf));
    int x0 = static_cast<int>(floorf(xf));
    int y1 = min(y0 + 1, side - 1);
    int x1 = min(x0 + 1, side - 1);
    float wy = yf - static_cast<float>(y0);
    float wx = xf - static_cast<float>(x0);

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    const float* p00 = pos_embed + static_cast<size_t>(y0 * side + x0) * hidden_size;
    const float* p01 = pos_embed + static_cast<size_t>(y0 * side + x1) * hidden_size;
    const float* p10 = pos_embed + static_cast<size_t>(y1 * side + x0) * hidden_size;
    const float* p11 = pos_embed + static_cast<size_t>(y1 * side + x1) * hidden_size;
    float* h = hidden + static_cast<size_t>(patch_idx) * hidden_size;

    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float pos = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        h[d] = h[d] + bias[d] + pos;
    }
}

// Exact nn.LayerNorm(dim, eps=1e-6) with weight and bias (1 block per token)
__global__ __launch_bounds__(256)
void vision_layernorm_kernel(const float* __restrict__ in,
                             const float* __restrict__ weight,
                             const float* __restrict__ bias,
                             float* __restrict__ out,
                             int num_tokens, int dim, float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const float* x = in + static_cast<size_t>(tok) * dim;
    float* y = out + static_cast<size_t>(tok) * dim;

    float sum = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i];
        sum += v;
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down(sum, off, 32);
        sq  += __shfl_down(sq,  off, 32);
    }
    __shared__ float s_sum[8], s_sq[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { ts += s_sum[i]; tq += s_sq[i]; }
        float mean = ts / static_cast<float>(dim);
        float var  = fmaxf(tq / static_cast<float>(dim) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = s_sum[0];
    const float inv_std = s_sq[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

__global__ __launch_bounds__(256)
void vision_bias_act_residual_kernel(const float* __restrict__ in,
                                     const float* __restrict__ bias,
                                     float* __restrict__ out,
                                     int num_tokens, int in_stride, int out_stride,
                                     int valid_cols, int mode) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= out_stride) return;

    float* dst = out + static_cast<size_t>(tok) * out_stride + col;
    if (col >= valid_cols) {
        *dst = 0.0f;
        return;
    }
    float v = in[static_cast<size_t>(tok) * in_stride + col] + (bias ? bias[col] : 0.0f);
    if (mode == 1) {
        // Exact PyTorch gelu_pytorch_tanh
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float t = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        *dst = 0.5f * v * (1.0f + tanhf(t));
    } else if (mode == 2) {
        // Exact PyTorch nn.GELU() (erf)
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        *dst = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    } else if (mode == 3) {
        *dst += v;
    } else {
        *dst = v;
    }
}

// Unpack qkv [N_p, 3, num_heads, head_dim] + qkv_bias -> Q, K, V [num_heads, N_p, head_dim]
// and apply exact 2D axial Vision RoPE (spatial_dim = head_dim/2 = 36, half = 18 H + 18 W)!
__global__ __launch_bounds__(256)
void vision_qkv_rope_kernel(const float* __restrict__ qkv_raw,
                            const float* __restrict__ qkv_bias,
                            float* __restrict__ q_out,
                            float* __restrict__ k_out,
                            float* __restrict__ v_out,
                            int grid_h, int grid_w, int merge_size,
                            int num_heads, int head_dim, float rope_theta) {
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int num_patches = grid_h * grid_w;
    if (p >= num_patches || h >= num_heads) return;

    const int blocks_w = grid_w / merge_size;
    const int in_col = p % merge_size;
    const int in_row = (p / merge_size) % merge_size;
    const int blk_col = (p / (merge_size * merge_size)) % blocks_w;
    const int blk_row = p / (merge_size * merge_size * blocks_w);
    const float pos_h = static_cast<float>(blk_row * merge_size + in_row);
    const float pos_w = static_cast<float>(blk_col * merge_size + in_col);

    const int dim = num_heads * head_dim; // 1152
    const int half = head_dim / 2;        // 36
    const int quarter = half / 2;         // 18

    const float* src = qkv_raw + static_cast<size_t>(p) * (3 * dim);
    const size_t dst_off = (static_cast<size_t>(h) * num_patches + p) * head_dim;

    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        int q0_idx = h * head_dim + d;
        int q1_idx = q0_idx + half;
        int k0_idx = dim + q0_idx;
        int k1_idx = dim + q1_idx;
        int v0_idx = 2 * dim + q0_idx;
        int v1_idx = 2 * dim + q1_idx;

        float q0 = src[q0_idx] + qkv_bias[q0_idx];
        float q1 = src[q1_idx] + qkv_bias[q1_idx];
        float k0 = src[k0_idx] + qkv_bias[k0_idx];
        float k1 = src[k1_idx] + qkv_bias[k1_idx];
        float v0 = src[v0_idx] + qkv_bias[v0_idx];
        float v1 = src[v1_idx] + qkv_bias[v1_idx];

        // Axial 2D RoPE: d in [0..17] uses pos_h, d in [18..35] uses pos_w
        int fk = (d < quarter) ? d : (d - quarter);
        float pos = (d < quarter) ? pos_h : pos_w;
        float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * fk) / static_cast<float>(half));
        float angle = pos * inv_freq;
        float c = cosf(angle), s = sinf(angle);

        q_out[dst_off + d]        = q0 * c - q1 * s;
        q_out[dst_off + d + half] = q1 * c + q0 * s;
        k_out[dst_off + d]        = k0 * c - k1 * s;
        k_out[dst_off + d + half] = k1 * c + k0 * s;
        v_out[dst_off + d]        = v0;
        v_out[dst_off + d + half] = v1;
    }
}

// Non-causal full Flash Attention for Qwen4 ViT (head_dim = 72, num_heads = 16)
// 1 Wave32 (32 threads) per (head, query_patch), 4 waves per block (128 threads)!
// Each lane holds 3 dims (lane, lane+32, lane+64 where < 72) in registers -> ZERO LDS spills!
__global__ __launch_bounds__(128)
void vision_flash_attn_kernel(const float* __restrict__ Q,
                              const float* __restrict__ K,
                              const float* __restrict__ V,
                              float* __restrict__ attn_out,
                              int num_patches, int num_heads, int head_dim) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = blockIdx.x * 4 + wid;
    const int h = blockIdx.y;
    if (qp >= num_patches || h >= num_heads) return;

    const size_t h_base = static_cast<size_t>(h) * num_patches * head_dim;
    const float* q_ptr = Q + h_base + static_cast<size_t>(qp) * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    float q0 = (d0 < head_dim) ? (q_ptr[d0] * scale) : 0.0f;
    float q1 = (d1 < head_dim) ? (q_ptr[d1] * scale) : 0.0f;
    float q2 = (d2 < head_dim) ? (q_ptr[d2] * scale) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int kp = 0; kp < num_patches; ++kp) {
        const float* k_ptr = K + h_base + static_cast<size_t>(kp) * head_dim;
        const float* v_ptr = V + h_base + static_cast<size_t>(kp) * head_dim;
        float dot = 0.0f;
        if (d0 < head_dim) dot = fmaf(q0, k_ptr[d0], dot);
        if (d1 < head_dim) dot = fmaf(q1, k_ptr[d1], dot);
        if (d2 < head_dim) dot = fmaf(q2, k_ptr[d2], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p_w   = __expf(dot - m_new);
        l_sum = l_sum * alpha + p_w;
        o0 = o0 * alpha + ((d0 < head_dim) ? (p_w * v_ptr[d0]) : 0.0f);
        o1 = o1 * alpha + ((d1 < head_dim) ? (p_w * v_ptr[d1]) : 0.0f);
        o2 = o2 * alpha + ((d2 < head_dim) ? (p_w * v_ptr[d2]) : 0.0f);
        m_max = m_new;
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* out_p = attn_out + static_cast<size_t>(qp) * (num_heads * head_dim) + h * head_dim;
    if (d0 < head_dim) out_p[d0] = o0 * inv_l;
    if (d1 < head_dim) out_p[d1] = o1 * inv_l;
    if (d2 < head_dim) out_p[d2] = o2 * inv_l;
}

} // namespace

void launch_vision_extract_patches(const uint8_t* d_rgb, float* d_patches_out,
                                   int height, int width, int grid_h, int grid_w,
                                   int patch_size, int merge_size, hipStream_t stream) {
    hipLaunchKernelGGL(vision_extract_patches_kernel, dim3(grid_h * grid_w), dim3(256), 0, stream,
                       d_rgb, d_patches_out, height, width, grid_h, grid_w, patch_size, merge_size);
}

void launch_vision_add_bias_and_pos_embed(float* d_hidden, const float* d_bias, const float* d_pos_embed,
                                          int grid_h, int grid_w, int pos_grid_side, int merge_size,
                                          int hidden_size, hipStream_t stream) {
    hipLaunchKernelGGL(vision_add_bias_pos_kernel, dim3(grid_h * grid_w), dim3(256), 0, stream,
                       d_hidden, d_bias, d_pos_embed, grid_h, grid_w, pos_grid_side, merge_size, hidden_size);
}

void launch_vision_layernorm(const float* d_in, const float* d_w, const float* d_b, float* d_out,
                             int num_tokens, int dim, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(vision_layernorm_kernel, dim3(num_tokens), dim3(256), 0, stream,
                       d_in, d_w, d_b, d_out, num_tokens, dim, eps);
}

void launch_vision_bias_act_residual(const float* d_in, const float* d_bias, float* d_out,
                                     int num_tokens, int in_stride, int out_stride,
                                     int valid_cols, int mode, hipStream_t stream) {
    dim3 grid((out_stride + 255) / 256, num_tokens);
    hipLaunchKernelGGL(vision_bias_act_residual_kernel, grid, dim3(256), 0, stream,
                       d_in, d_bias, d_out, num_tokens, in_stride, out_stride, valid_cols, mode);
}

void launch_vision_qkv_rope_and_attn(const float* d_qkv_raw, const float* d_qkv_bias,
                                     float* d_q, float* d_k, float* d_v, float* d_attn_out,
                                     int grid_h, int grid_w, int merge_size, int num_heads,
                                     int head_dim, float rope_theta, hipStream_t stream) {
    int num_patches = grid_h * grid_w;
    hipLaunchKernelGGL(vision_qkv_rope_kernel, dim3(num_patches, num_heads), dim3(64), 0, stream,
                       d_qkv_raw, d_qkv_bias, d_q, d_k, d_v,
                       grid_h, grid_w, merge_size, num_heads, head_dim, rope_theta);
    if (num_patches >= 32 && head_dim <= 128) {
        hipLaunchKernelGGL(vision_flash_attn_wmma_kernel, dim3((num_patches + 15) / 16, num_heads), dim3(128), 0, stream,
                           d_q, d_k, d_v, d_attn_out, num_patches, num_heads, head_dim);
    } else {
        hipLaunchKernelGGL(vision_flash_attn_kernel, dim3((num_patches + 3) / 4, num_heads), dim3(128), 0, stream,
                           d_q, d_k, d_v, d_attn_out, num_patches, num_heads, head_dim);
    }
}

} // namespace roq
