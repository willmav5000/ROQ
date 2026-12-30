// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/multimodal_vision.h"
#include "roq/hip_utils.h"
#include <cmath>

namespace roq {

namespace {

// ============================================================================
// 1. Patch Extraction: RGB8 frames -> FP32 [T_grid * grid_h * grid_w, temporal * 3 * p * p]
//    Layout: (dt, c, py, px) — temporal OUTER, channel INNER.
//    When temporal == 1: (c, py, px).
// ============================================================================
__global__ __launch_bounds__(256)
void mm_extract_patches_chw_kernel(const uint8_t* __restrict__ rgb_frames,
                                   float* __restrict__ out,
                                   int num_frames, int T_grid, int height, int width,
                                   int grid_h, int grid_w, int p, int temporal,
                                   float mr, float mg, float mb,
                                   float isr, float isg, float isb) {
    const int patch_idx = blockIdx.x;
    const int hw = grid_h * grid_w;
    if (patch_idx >= T_grid * hw) return;

    const int t = patch_idx / hw;
    const int rem_hw = patch_idx - t * hw;
    const int row = rem_hw / grid_w;
    const int col = rem_hw - row * grid_w;
    const int y0 = row * p;
    const int x0 = col * p;

    const int pp = p * p;
    const int cpp = 3 * pp;
    const int patch_dim = temporal * cpp;
    const size_t frame_bytes = static_cast<size_t>(height) * width * 3;
    float* dst = out + static_cast<size_t>(patch_idx) * patch_dim;

    for (int i = threadIdx.x; i < patch_dim; i += blockDim.x) {
        int dt = i / cpp;
        int r0 = i - dt * cpp;
        int c  = r0 / pp;
        int r1 = r0 - c * pp;
        int py = r1 / p;
        int px = r1 - py * p;

        int f_idx = (temporal == 1) ? t : min(t * temporal + dt, num_frames - 1);
        int iy = y0 + py;
        int ix = x0 + px;
        float val = 0.0f;
        if (iy < height && ix < width) {
            const uint8_t* fr = rgb_frames + static_cast<size_t>(f_idx) * frame_bytes;
            float pix = static_cast<float>(fr[(iy * width + ix) * 3 + c]) * (1.0f / 255.0f);
            float m = (c == 0) ? mr : ((c == 1) ? mg : mb);
            float is = (c == 0) ? isr : ((c == 1) ? isg : isb);
            val = (pix - m) * is;
        }
        dst[i] = val;
    }
}

// ============================================================================
// 2. Exact RMSNorm (optional weight; unweighted when w == nullptr)
// ============================================================================
__global__ __launch_bounds__(256)
void mm_rmsnorm_kernel(const float* __restrict__ in,
                       const float* __restrict__ w,
                       float* __restrict__ out,
                       int num_tokens, int dim, float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const float* x = in + static_cast<size_t>(tok) * dim;
    float* y = out + static_cast<size_t>(tok) * dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down(sq, off, 32);
    __shared__ float s_sq[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sq[i];
        s_sq[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sq[0];
    if (w) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] = x[i] * inv_rms * w[i];
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] = x[i] * inv_rms;
    }
}

// ============================================================================
// 3. Exact LayerNorm
// ============================================================================
__global__ __launch_bounds__(256)
void mm_layernorm_kernel(const float* __restrict__ in,
                         const float* __restrict__ w,
                         const float* __restrict__ b,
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
        y[i] = (x[i] - mean) * inv_std * w[i] + (b ? b[i] : 0.0f);
    }
}

// ============================================================================
// 4. Muse-Glimmer Bilinear PosEmbed (align_corners=False, padding="zeros",
//    patch (h, w) reads 32x32 table at (row=w, col=h))
// ============================================================================
__global__ __launch_bounds__(256)
void mm_pos_embed_bilinear_mg_kernel(float* __restrict__ hidden,
                                     const float* __restrict__ table,
                                     int T_grid, int grid_h, int grid_w,
                                     int side, int dim) {
    const int patch_idx = blockIdx.x;
    const int hw = grid_h * grid_w;
    if (patch_idx >= T_grid * hw) return;

    const int rem = patch_idx % hw;
    const int h = rem / grid_w;
    const int w = rem - h * grid_w;

    // Exact F.grid_sample(align_corners=False, padding_mode="zeros") at swapped (w, h)
    const float yf = (static_cast<float>(w) + 0.5f) * (static_cast<float>(side) / static_cast<float>(grid_w)) - 0.5f;
    const float xf = (static_cast<float>(h) + 0.5f) * (static_cast<float>(side) / static_cast<float>(grid_h)) - 0.5f;

    const int y0 = static_cast<int>(floorf(yf));
    const int x0 = static_cast<int>(floorf(xf));
    const int y1 = y0 + 1;
    const int x1 = x0 + 1;
    const float wy = yf - static_cast<float>(y0);
    const float wx = xf - static_cast<float>(x0);

    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const bool v00 = (y0 >= 0 && y0 < side && x0 >= 0 && x0 < side);
    const bool v01 = (y0 >= 0 && y0 < side && x1 >= 0 && x1 < side);
    const bool v10 = (y1 >= 0 && y1 < side && x0 >= 0 && x0 < side);
    const bool v11 = (y1 >= 0 && y1 < side && x1 >= 0 && x1 < side);

    const float* p00 = v00 ? (table + static_cast<size_t>(y0 * side + x0) * dim) : nullptr;
    const float* p01 = v01 ? (table + static_cast<size_t>(y0 * side + x1) * dim) : nullptr;
    const float* p10 = v10 ? (table + static_cast<size_t>(y1 * side + x0) * dim) : nullptr;
    const float* p11 = v11 ? (table + static_cast<size_t>(y1 * side + x1) * dim) : nullptr;

    float* dst = hidden + static_cast<size_t>(patch_idx) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        if (p00) acc = fmaf(w00, p00[d], acc);
        if (p01) acc = fmaf(w01, p01[d], acc);
        if (p10) acc = fmaf(w10, p10[d], acc);
        if (p11) acc = fmaf(w11, p11[d], acc);
        dst[d] += acc;
    }
}

// ============================================================================
// 5. Universal 2D RoPE + QKV Layout Conversion -> [num_heads, N_p, head_dim]
//    Supports all 3 architectures:
//      mode 0 (PIXTRAL)      : inv_freq[0::2] for H, inv_freq[1::2] for W
//      mode 1 (MUSE_GLIMMER) : (w+1, h+1) axial, spatial_dim = head_dim / 2
//      mode 2 (DEEPSEEK_V41) : (h, w) axial, rope_dim = head_dim / 2
// ============================================================================
__global__ __launch_bounds__(64)
void mm_2d_rope_qkv_kernel(const float* __restrict__ q_or_qkv,
                           const float* __restrict__ k_in,
                           const float* __restrict__ v_in,
                           const float* __restrict__ bq_or_bqkv,
                           const float* __restrict__ bk,
                           const float* __restrict__ bv,
                           float* __restrict__ q_out,
                           float* __restrict__ k_out,
                           float* __restrict__ v_out,
                           int T_grid, int grid_h, int grid_w,
                           int num_heads, int head_dim, float rope_theta,
                           int rope_mode) {
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int hw = grid_h * grid_w;
    const int N_p = T_grid * hw;
    if (p >= N_p || h >= num_heads) return;

    const int rem = p % hw;
    const int row = rem / grid_w;
    const int col = rem - row * grid_w;

    const int dim = num_heads * head_dim;
    const int half = head_dim >> 1;
    const int quarter = half >> 1;
    const bool packed = (k_in == nullptr);

    const float* sq = packed ? (q_or_qkv + static_cast<size_t>(p) * (3 * dim))
                             : (q_or_qkv + static_cast<size_t>(p) * dim);
    const float* sk = packed ? (sq + dim) : (k_in + static_cast<size_t>(p) * dim);
    const float* sv = packed ? (sq + 2 * dim) : (v_in + static_cast<size_t>(p) * dim);

    const float* bq_p = bq_or_bqkv;
    const float* bk_p = packed ? (bq_or_bqkv ? (bq_or_bqkv + dim) : nullptr) : bk;
    const float* bv_p = packed ? (bq_or_bqkv ? (bq_or_bqkv + 2 * dim) : nullptr) : bv;

    const size_t dst_off = (static_cast<size_t>(h) * N_p + p) * head_dim;

    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        // Native Mistral Pixtral (mode 0) uses interleaved complex pairs (2*d, 2*d+1);
        // Muse-Glimmer (mode 1) and DeepSeek-V4.1 (mode 2) use split-half pairs (d, d+half).
        const bool interleaved = (rope_mode == 0);
        int i0 = h * head_dim + (interleaved ? (2 * d) : d);
        int i1 = interleaved ? (i0 + 1) : (i0 + half);

        float q0 = sq[i0] + (bq_p ? bq_p[i0] : 0.0f);
        float q1 = sq[i1] + (bq_p ? bq_p[i1] : 0.0f);
        float k0 = sk[i0] + (bk_p ? bk_p[i0] : 0.0f);
        float k1 = sk[i1] + (bk_p ? bk_p[i1] : 0.0f);
        float v0 = sv[i0] + (bv_p ? bv_p[i0] : 0.0f);
        float v1 = sv[i1] + (bv_p ? bv_p[i1] : 0.0f);

        float angle = 0.0f;
        if (rope_mode == 0) {
            // Native Mistral Pixtral interleaved complex axial 2D RoPE:
            //   inv_freq[k] = 1 / theta^(2k / head_dim), k = 0..half-1
            //   d in [0..quarter-1] -> H * inv_freq[2*d]
            //   d in [quarter..half-1] -> W * inv_freq[2*(d - quarter) + 1]
            int fk = (d < quarter) ? (2 * d) : (2 * (d - quarter) + 1);
            float pos = (d < quarter) ? static_cast<float>(row) : static_cast<float>(col);
            float inv_f = 1.0f / powf(rope_theta, static_cast<float>(2 * fk) / static_cast<float>(head_dim));
            angle = pos * inv_f;
        } else if (rope_mode == 1) {
            // Muse-Glimmer 1-indexed (w+1, h+1) axial:
            //   spatial_dim = half (= head_dim / 2)
            //   inv_freq[j] = 1 / theta^(2j / half), j = 0..quarter-1
            //   d in [0..quarter-1] -> (col + 1) * inv_freq[d]
            //   d in [quarter..half-1] -> (row + 1) * inv_freq[d - quarter]
            int j = (d < quarter) ? d : (d - quarter);
            float pos = (d < quarter) ? static_cast<float>(col + 1) : static_cast<float>(row + 1);
            float inv_f = 1.0f / powf(rope_theta, static_cast<float>(2 * j) / static_cast<float>(half));
            angle = pos * inv_f;
        } else {
            // DeepSeek-V4.1 0-indexed (h, w) axial:
            //   rope_dim = half (= head_dim / 2)
            //   inv_freq[j] = 1 / theta^(2j / half), j = 0..quarter-1
            //   d in [0..quarter-1] -> row * inv_freq[d]
            //   d in [quarter..half-1] -> col * inv_freq[d - quarter]
            int j = (d < quarter) ? d : (d - quarter);
            float pos = (d < quarter) ? static_cast<float>(row) : static_cast<float>(col);
            float inv_f = 1.0f / powf(rope_theta, static_cast<float>(2 * j) / static_cast<float>(half));
            angle = pos * inv_f;
        }

        float c = cosf(angle), s = sinf(angle);
        int o0 = interleaved ? (2 * d) : d;
        int o1 = interleaved ? (2 * d + 1) : (d + half);
        q_out[dst_off + o0] = q0 * c - q1 * s;
        q_out[dst_off + o1] = q1 * c + q0 * s;
        k_out[dst_off + o0] = k0 * c - k1 * s;
        k_out[dst_off + o1] = k1 * c + k0 * s;
        v_out[dst_off + o0] = v0;
        v_out[dst_off + o1] = v1;
    }
}

// ============================================================================
// 6. RDNA 4 (gfx1201) Native BF16 WMMA Vision FlashAttention-2 (any head_dim <= 128!)
//    Supports BOTH Full-Frame (Pixtral/DeepSeek-V4/Muse Global) AND 2D Windowed Attention!
//    4 warps (128 threads), 16 KB LDS -> 4 WG/CU, 16x-32x less KV VRAM traffic!
// ============================================================================
using mm_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using mm_fp32x8_t = float  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float mm_warp_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float mm_warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

template <int HD_PAD, bool WINDOWED>
__global__ __launch_bounds__(128)
void mm_flash_attn_wmma_kernel(const float* __restrict__ Q,
                               const float* __restrict__ K,
                               const float* __restrict__ V,
                               float* __restrict__ attn_out,
                               int T_grid, int grid_h, int grid_w,
                               int num_heads, int head_dim, int win_size) {
    const int h  = blockIdx.x;
    const int qt = blockIdx.z;
    if (h >= num_heads || qt >= T_grid) return;

    const int hw = grid_h * grid_w;
    const int N_p = T_grid * hw;
    const int t_base = qt * hw;

    int r_beg = 0, c_beg = 0, c_len = grid_w, seq_len = hw, q_tok0 = 0;
    if constexpr (WINDOWED) {
        const int n_wh = (grid_h + win_size - 1) / win_size;
        const int n_ww = (grid_w + win_size - 1) / win_size;
        const int q_tiles_per_win = (win_size * win_size + 15) / 16;
        const int w_idx = static_cast<int>(blockIdx.y) / q_tiles_per_win;
        const int q_tile = static_cast<int>(blockIdx.y) % q_tiles_per_win;
        const int wr = w_idx / n_ww;
        const int wc = w_idx % n_ww;
        if (wr >= n_wh) return;
        r_beg = wr * win_size;
        c_beg = wc * win_size;
        const int r_len = min(win_size, grid_h - r_beg);
        c_len = min(win_size, grid_w - c_beg);
        seq_len = r_len * c_len;
        q_tok0 = q_tile * 16;
        if (q_tok0 >= seq_len) return;
    } else {
        q_tok0 = static_cast<int>(blockIdx.y) * 16;
        if (q_tok0 >= hw) return;
    }
    const int q_cnt = min(16, seq_len - q_tok0);

    auto map_patch = [&](int idx) -> int {
        if constexpr (WINDOWED) {
            const int lr = idx / c_len;
            const int lc = idx - lr * c_len;
            return t_base + (r_beg + lr) * grid_w + (c_beg + lc);
        } else {
            return t_base + idx;
        }
    };

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;   // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;

    const size_t h_base = static_cast<size_t>(h) * N_p * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    __shared__ __bf16 sQ[16][HD_PAD + 4];
    __shared__ __bf16 sKV[64][68];
    __shared__ float  sS[16][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    for (int idx = tid; idx < 16 * HD_PAD; idx += 128) {
        const int r = idx / HD_PAD;
        const int d = idx % HD_PAD;
        if (r < q_cnt && d < head_dim) {
            const int qp = map_patch(q_tok0 + r);
            sQ[r][d] = static_cast<__bf16>(Q[h_base + static_cast<size_t>(qp) * head_dim + d] * scale);
        } else {
            sQ[r][d] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    constexpr int DQ = HD_PAD >> 6;
    mm_fp32x8_t o_acc[DQ];
    #pragma unroll
    for (int dq = 0; dq < DQ; ++dq) o_acc[dq] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < seq_len; k0 += 64) {
        const int k_cnt = min(64, seq_len - k0);
        mm_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < DQ; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 64 * 64; idx += 128) {
                const int kl = idx >> 6;
                const int dl = idx & 63;
                const int gd = d_base + dl;
                if (kl < k_cnt && gd < head_dim) {
                    const int kp = map_patch(k0 + kl);
                    sKV[kl][dl] = static_cast<__bf16>(K[h_base + static_cast<size_t>(kp) * head_dim + gd]);
                } else {
                    sKV[kl][dl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                mm_bf16x8_t af, bf;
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
            sS[r][kl] = (kl < k_cnt) ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = mm_warp_max32(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mm_warp_sum32(e0 + e1);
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
                if (kl < k_cnt && gd < head_dim) {
                    const int kp = map_patch(k0 + kl);
                    sKV[dl][kl] = static_cast<__bf16>(V[h_base + static_cast<size_t>(kp) * head_dim + gd]);
                } else {
                    sKV[dl][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                mm_bf16x8_t af, bf;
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
        if (d < head_dim) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = lane_half * 8 + i;
                if (r < q_cnt) {
                    const int qp = map_patch(q_tok0 + r);
                    const float inv_l = 1.0f / fmaxf(s_l[r], 1e-12f);
                    attn_out[static_cast<size_t>(qp) * (num_heads * head_dim) + h * head_dim + d] = o_acc[dq][i] * inv_l;
                }
            }
        }
    }
}

// Scalar Wave32 Vision Flash Attention fallback (tiny grids < 32 patches)
__global__ __launch_bounds__(128)
void mm_flash_attn_kernel(const float* __restrict__ Q,
                          const float* __restrict__ K,
                          const float* __restrict__ V,
                          float* __restrict__ attn_out,
                          int T_grid, int grid_h, int grid_w,
                          int num_heads, int head_dim, int win_size) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qp = blockIdx.x * 4 + wid;
    const int h = blockIdx.y;
    const int hw = grid_h * grid_w;
    const int N_p = T_grid * hw;
    if (qp >= N_p || h >= num_heads) return;

    const int qt = qp / hw;
    const int qrem = qp - qt * hw;
    const int qrow = qrem / grid_w;
    const int qcol = qrem - qrow * grid_w;

    const size_t h_base = static_cast<size_t>(h) * N_p * head_dim;
    const float* q_ptr = Q + h_base + static_cast<size_t>(qp) * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;

    float q0 = (d0 < head_dim) ? (q_ptr[d0] * scale) : 0.0f;
    float q1 = (d1 < head_dim) ? (q_ptr[d1] * scale) : 0.0f;
    float q2 = (d2 < head_dim) ? (q_ptr[d2] * scale) : 0.0f;
    float q3 = (d3 < head_dim) ? (q_ptr[d3] * scale) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    int r_beg = 0, r_end = grid_h, c_beg = 0, c_end = grid_w;
    if (win_size > 0) {
        r_beg = (qrow / win_size) * win_size;
        r_end = min(r_beg + win_size, grid_h);
        c_beg = (qcol / win_size) * win_size;
        c_end = min(c_beg + win_size, grid_w);
    }

    const int t_base = qt * hw;
    for (int kr = r_beg; kr < r_end; ++kr) {
        const int row_off = t_base + kr * grid_w;
        for (int kc = c_beg; kc < c_end; ++kc) {
            const int kp = row_off + kc;
            const float* k_ptr = K + h_base + static_cast<size_t>(kp) * head_dim;
            const float* v_ptr = V + h_base + static_cast<size_t>(kp) * head_dim;

            float dot = 0.0f;
            if (d0 < head_dim) dot = fmaf(q0, k_ptr[d0], dot);
            if (d1 < head_dim) dot = fmaf(q1, k_ptr[d1], dot);
            if (d2 < head_dim) dot = fmaf(q2, k_ptr[d2], dot);
            if (d3 < head_dim) dot = fmaf(q3, k_ptr[d3], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);

            float m_new = fmaxf(m_max, dot);
            float alpha = __expf(m_max - m_new);
            float p_w   = __expf(dot - m_new);
            l_sum = l_sum * alpha + p_w;
            if (d0 < head_dim) o0 = fmaf(p_w, v_ptr[d0], o0 * alpha);
            if (d1 < head_dim) o1 = fmaf(p_w, v_ptr[d1], o1 * alpha);
            if (d2 < head_dim) o2 = fmaf(p_w, v_ptr[d2], o2 * alpha);
            if (d3 < head_dim) o3 = fmaf(p_w, v_ptr[d3], o3 * alpha);
            m_max = m_new;
        }
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* out_p = attn_out + static_cast<size_t>(qp) * (num_heads * head_dim) + h * head_dim;
    if (d0 < head_dim) out_p[d0] = o0 * inv_l;
    if (d1 < head_dim) out_p[d1] = o1 * inv_l;
    if (d2 < head_dim) out_p[d2] = o2 * inv_l;
    if (d3 < head_dim) out_p[d3] = o3 * inv_l;
}

// ============================================================================
// 7. SwiGLU (Separate or Packed [T, 2*I]) & Bias+Act+Residual
// ============================================================================
__global__ __launch_bounds__(256)
void mm_swiglu_kernel(const float* __restrict__ gate,
                      const float* __restrict__ up,
                      float* __restrict__ out,
                      int num_tokens, int inter) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= inter) return;

    float g, u;
    if (up != nullptr) {
        size_t idx = static_cast<size_t>(tok) * inter + col;
        g = gate[idx];
        u = up[idx];
    } else {
        size_t base = static_cast<size_t>(tok) * (2 * inter);
        g = gate[base + col];
        u = gate[base + inter + col];
    }
    float sg = g / (1.0f + __expf(-g));
    out[static_cast<size_t>(tok) * inter + col] = sg * u;
}

__global__ __launch_bounds__(256)
void mm_bias_act_residual_kernel(const float* __restrict__ in,
                                 const float* __restrict__ bias,
                                 float* __restrict__ out,
                                 int num_tokens, int dim, int mode) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= dim) return;

    const size_t idx = static_cast<size_t>(tok) * dim + col;
    float v = in[idx] + (bias ? bias[col] : 0.0f);
    if (mode == 1) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float t = kSqrt2OverPi * (v + 0.044715f * v * v * v);
        out[idx] = 0.5f * v * (1.0f + tanhf(t));
    } else if (mode == 2) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        out[idx] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    } else if (mode == 3) {
        out[idx] += v;
    } else {
        out[idx] = v;
    }
}

// ============================================================================
// 8. Spatial Channel-Outer Unfold (r = 2 or 3, zero-pad bottom/right)
//    Exact match with PyTorch F.unfold(x.view(H,W,D).permute(2,0,1), r, r)
// ============================================================================
__global__ __launch_bounds__(256)
void mm_spatial_unfold_kernel(const float* __restrict__ in,
                              float* __restrict__ out,
                              int T_grid, int grid_h, int grid_w,
                              int mh, int mw, int dim, int r) {
    const int out_tok = blockIdx.x;
    const int mhw = mh * mw;
    if (out_tok >= T_grid * mhw) return;

    const int t = out_tok / mhw;
    const int rem = out_tok - t * mhw;
    const int br = rem / mw;
    const int bc = rem - br * mw;

    const int rr = r * r;
    const int out_dim = dim * rr;
    float* dst = out + static_cast<size_t>(out_tok) * out_dim;
    const float* t_in = in + static_cast<size_t>(t) * (grid_h * grid_w) * dim;

    for (int col = threadIdx.x; col < out_dim; col += blockDim.x) {
        int d = col / rr;
        int sub = col - d * rr;
        int dy = sub / r;
        int dx = sub - dy * r;
        int ih = br * r + dy;
        int iw = bc * r + dx;
        float val = 0.0f;
        if (ih < grid_h && iw < grid_w) {
            val = t_in[static_cast<size_t>(ih * grid_w + iw) * dim + d];
        }
        dst[col] = val;
    }
}

// ============================================================================
// 9. DeepSeek-V4.1 Visual Span Assembly:
//    [image_start] + mh x (mw x features + [image_newline]) + [image_end]
// ============================================================================
__global__ __launch_bounds__(256)
void mm_dsv4_build_span_kernel(const float* __restrict__ feat,
                               const float* __restrict__ img_start,
                               const float* __restrict__ img_newline,
                               const float* __restrict__ img_end,
                               float* __restrict__ out,
                               int mh, int mw, int H) {
    const int span_len = 1 + mh * (mw + 1) + 1;
    const int pos = blockIdx.x;
    if (pos >= span_len) return;

    const float* src = nullptr;
    if (pos == 0) {
        src = img_start;
    } else if (pos == span_len - 1) {
        src = img_end;
    } else {
        int k = pos - 1;
        int row = k / (mw + 1);
        int col = k - row * (mw + 1);
        if (col == mw) src = img_newline;
        else           src = feat + static_cast<size_t>(row * mw + col) * H;
    }

    float* dst = out + static_cast<size_t>(pos) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = src[d];
}

// ============================================================================
// 10. Universal Scatter Visual Embeddings into [T, streams, H]
// ============================================================================
__global__ __launch_bounds__(256)
void mm_scatter_embeds_kernel(float* __restrict__ dst,
                              const float* __restrict__ vis_embeds,
                              const int32_t* __restrict__ dst_tok_idx,
                              int num_vis, int H, int num_streams) {
    const int v = blockIdx.x;
    if (v >= num_vis) return;
    const int tok = dst_tok_idx[v];
    if (tok < 0) return;

    const float* src = vis_embeds + static_cast<size_t>(v) * H;
    float* base = dst + static_cast<size_t>(tok) * num_streams * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float val = src[d];
        for (int s = 0; s < num_streams; ++s) {
            base[static_cast<size_t>(s) * H + d] = val;
        }
    }
}

} // namespace

void launch_mm_extract_patches_chw(
    const uint8_t* d_rgb_frames, float* d_patches_out,
    int num_frames, int T_grid, int height, int width,
    int grid_h, int grid_w, int patch_size, int temporal_size,
    float mean_r, float mean_g, float mean_b,
    float inv_std_r, float inv_std_g, float inv_std_b,
    hipStream_t stream) {
    int n_p = T_grid * grid_h * grid_w;
    if (n_p <= 0) return;
    hipLaunchKernelGGL(mm_extract_patches_chw_kernel, dim3(n_p), dim3(256), 0, stream,
                       d_rgb_frames, d_patches_out, num_frames, T_grid, height, width,
                       grid_h, grid_w, patch_size, temporal_size,
                       mean_r, mean_g, mean_b, inv_std_r, inv_std_g, inv_std_b);
}

void launch_mm_rmsnorm(const float* d_in, const float* d_w, float* d_out,
                       int num_tokens, int dim, float eps, hipStream_t stream) {
    if (num_tokens <= 0) return;
    hipLaunchKernelGGL(mm_rmsnorm_kernel, dim3(num_tokens), dim3(256), 0, stream,
                       d_in, d_w, d_out, num_tokens, dim, eps);
}

void launch_mm_layernorm(const float* d_in, const float* d_w, const float* d_b, float* d_out,
                         int num_tokens, int dim, float eps, hipStream_t stream) {
    if (num_tokens <= 0) return;
    hipLaunchKernelGGL(mm_layernorm_kernel, dim3(num_tokens), dim3(256), 0, stream,
                       d_in, d_w, d_b, d_out, num_tokens, dim, eps);
}

void launch_mm_pos_embed_bilinear_mg(float* d_hidden, const float* d_pos_table,
                                     int T_grid, int grid_h, int grid_w, int pos_side,
                                     int hidden_size, hipStream_t stream) {
    int n_p = T_grid * grid_h * grid_w;
    if (n_p <= 0) return;
    hipLaunchKernelGGL(mm_pos_embed_bilinear_mg_kernel, dim3(n_p), dim3(256), 0, stream,
                       d_hidden, d_pos_table, T_grid, grid_h, grid_w, pos_side, hidden_size);
}

void launch_mm_2d_rope_qkv(
    const float* d_q_or_qkv, const float* d_k_in, const float* d_v_in,
    const float* d_bq_or_bqkv, const float* d_bk, const float* d_bv,
    float* d_q_out, float* d_k_out, float* d_v_out,
    int T_grid, int grid_h, int grid_w,
    int num_heads, int head_dim, float rope_theta,
    VisionRopeMode rope_mode, hipStream_t stream) {
    int n_p = T_grid * grid_h * grid_w;
    if (n_p <= 0) return;
    hipLaunchKernelGGL(mm_2d_rope_qkv_kernel, dim3(n_p, num_heads), dim3(64), 0, stream,
                       d_q_or_qkv, d_k_in, d_v_in, d_bq_or_bqkv, d_bk, d_bv,
                       d_q_out, d_k_out, d_v_out, T_grid, grid_h, grid_w,
                       num_heads, head_dim, rope_theta, static_cast<int>(rope_mode));
}

void launch_mm_flash_attn(const float* d_q, const float* d_k, const float* d_v, float* d_attn_out,
                          int T_grid, int grid_h, int grid_w,
                          int num_heads, int head_dim, int win_size, hipStream_t stream) {
    const int hw = grid_h * grid_w;
    const int n_p = T_grid * hw;
    if (n_p <= 0) return;
    if (head_dim <= 128) {
        if (win_size <= 0 && hw >= 32) {
            dim3 g(num_heads, (hw + 15) / 16, T_grid);
            if (head_dim <= 64) {
                hipLaunchKernelGGL((mm_flash_attn_wmma_kernel<64, false>), g, dim3(128), 0, stream,
                                   d_q, d_k, d_v, d_attn_out, T_grid, grid_h, grid_w, num_heads, head_dim, win_size);
            } else {
                hipLaunchKernelGGL((mm_flash_attn_wmma_kernel<128, false>), g, dim3(128), 0, stream,
                                   d_q, d_k, d_v, d_attn_out, T_grid, grid_h, grid_w, num_heads, head_dim, win_size);
            }
            return;
        }
        if (win_size > 0 && win_size * win_size >= 32) {
            const int n_wh = (grid_h + win_size - 1) / win_size;
            const int n_ww = (grid_w + win_size - 1) / win_size;
            const int q_tiles = (win_size * win_size + 15) / 16;
            dim3 g(num_heads, n_wh * n_ww * q_tiles, T_grid);
            if (head_dim <= 64) {
                hipLaunchKernelGGL((mm_flash_attn_wmma_kernel<64, true>), g, dim3(128), 0, stream,
                                   d_q, d_k, d_v, d_attn_out, T_grid, grid_h, grid_w, num_heads, head_dim, win_size);
            } else {
                hipLaunchKernelGGL((mm_flash_attn_wmma_kernel<128, true>), g, dim3(128), 0, stream,
                                   d_q, d_k, d_v, d_attn_out, T_grid, grid_h, grid_w, num_heads, head_dim, win_size);
            }
            return;
        }
    }
    hipLaunchKernelGGL(mm_flash_attn_kernel, dim3((n_p + 3) / 4, num_heads), dim3(128), 0, stream,
                       d_q, d_k, d_v, d_attn_out, T_grid, grid_h, grid_w,
                       num_heads, head_dim, win_size);
}

void launch_mm_swiglu(const float* d_gate, const float* d_up, float* d_out,
                      int num_tokens, int inter_size, hipStream_t stream) {
    if (num_tokens <= 0 || inter_size <= 0) return;
    dim3 grid((inter_size + 255) / 256, num_tokens);
    hipLaunchKernelGGL(mm_swiglu_kernel, grid, dim3(256), 0, stream,
                       d_gate, d_up, d_out, num_tokens, inter_size);
}

void launch_mm_bias_act_residual(const float* d_in, const float* d_bias, float* d_out,
                                 int num_tokens, int dim, int mode, hipStream_t stream) {
    if (num_tokens <= 0 || dim <= 0) return;
    dim3 grid((dim + 255) / 256, num_tokens);
    hipLaunchKernelGGL(mm_bias_act_residual_kernel, grid, dim3(256), 0, stream,
                       d_in, d_bias, d_out, num_tokens, dim, mode);
}

void launch_mm_spatial_unfold(const float* d_in, float* d_out,
                              int T_grid, int grid_h, int grid_w, int dim, int r,
                              hipStream_t stream) {
    int mh = (grid_h + r - 1) / r;
    int mw = (grid_w + r - 1) / r;
    int out_toks = T_grid * mh * mw;
    if (out_toks <= 0) return;
    hipLaunchKernelGGL(mm_spatial_unfold_kernel, dim3(out_toks), dim3(256), 0, stream,
                       d_in, d_out, T_grid, grid_h, grid_w, mh, mw, dim, r);
}

void launch_mm_dsv4_build_span(const float* d_feat, const float* d_img_start,
                               const float* d_img_newline, const float* d_img_end,
                               float* d_span_out, int mh, int mw, int hidden_size,
                               hipStream_t stream) {
    int span_len = 1 + mh * (mw + 1) + 1;
    hipLaunchKernelGGL(mm_dsv4_build_span_kernel, dim3(span_len), dim3(256), 0, stream,
                       d_feat, d_img_start, d_img_newline, d_img_end, d_span_out, mh, mw, hidden_size);
}

void launch_mm_scatter_embeds(float* d_dst, const float* d_vis_embeds,
                              const int32_t* d_dst_tok_idx, int num_vis,
                              int hidden_size, int num_streams, hipStream_t stream) {
    if (num_vis <= 0) return;
    hipLaunchKernelGGL(mm_scatter_embeds_kernel, dim3(num_vis), dim3(256), 0, stream,
                       d_dst, d_vis_embeds, d_dst_tok_idx, num_vis, hidden_size, num_streams);
}

} // namespace roq
