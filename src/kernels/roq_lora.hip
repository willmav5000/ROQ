// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lora.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace roq {

namespace {

using bf16x8_t = short __attribute__((ext_vector_type(8)));
using f32x8_t  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ short f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    // RNE rounding to BF16
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<short>(static_cast<uint16_t>(u >> 16));
}

__device__ __forceinline__ float wave32_sum_lora(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8,  32);
    v += __shfl_down(v, 4,  32);
    v += __shfl_down(v, 2,  32);
    v += __shfl_down(v, 1,  32);
    return v;
}

// ============================================================================
// Per-Device Pre-Allocated Intermediate Buffer z [T, R] FP32 (HIP-Graph safe!)
// ============================================================================
struct LoraScratch {
    float* d_z = nullptr;
    size_t cap_elems = 0;
};

static std::mutex  g_lora_sc_mtx[8];
static LoraScratch g_lora_sc[8];

float* get_lora_z_buf(int dev, size_t need_elems) {
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(g_lora_sc_mtx[dev]);
    auto& sc = g_lora_sc[dev];
    if (need_elems > sc.cap_elems) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_z) (void)hipFree(sc.d_z);
        size_t alloc_e = std::max<size_t>(need_elems, std::max<size_t>(sc.cap_elems * 2, 1024ull * 1024ull));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_z, alloc_e * sizeof(float)));
        sc.cap_elems = alloc_e;
    }
    return sc.d_z;
}

// Graph-capture-safe zeroing kernel for Split-K z[T, R] accumulator
__global__ __launch_bounds__(256)
void lora_zero_z_kernel(float* __restrict__ z, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) z[i] = 0.0f;
}

// ============================================================================
// Stage 1 Decode (T = 1..8): z[m, r] = sum_k x[m, k] * A[r, k]
//   1 workgroup (256 threads = 8 Wave32) per rank row r -> streams A[r] ONCE
//   across all M_TPL tokens using coalesced uint4 (8 BF16) loads!
// ============================================================================
template <int M_TPL>
__global__ __launch_bounds__(256)
void lora_stage1_decode_kernel(const float* __restrict__ x,
                               const uint16_t* __restrict__ A,
                               float* __restrict__ z,
                               int R, int K) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_part[M_TPL][8];

    const uint16_t* a_row = A + static_cast<size_t>(r) * K;
    float acc[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

    // Vectorized 8-element loop (aligned uint4 BF16 + two float4 x loads)
    const int k_vec = K & ~7;
    const bool a_u4_ok = ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u) && ((K & 7) == 0);
    if (a_u4_ok) {
        const uint4* a_u4 = reinterpret_cast<const uint4*>(a_row);
        const int n_u4 = k_vec >> 3;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 av = a_u4[i];
            const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu));
            const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(av.x >> 16));
            const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu));
            const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(av.y >> 16));
            const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu));
            const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(av.z >> 16));
            const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu));
            const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(av.w >> 16));
            const int kb = i << 3;
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                const float* xp = x + static_cast<size_t>(m) * K + kb;
                float4 x0 = *reinterpret_cast<const float4*>(xp);
                float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[m]))));
                acc[m] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))));
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            const float w = bf16_bits_to_f32(a_row[k]);
            #pragma unroll
            for (int m = 0; m < M_TPL; ++m) {
                acc[m] = fmaf(w, x[static_cast<size_t>(m) * K + k], acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        float ws = wave32_sum_lora(acc[m]);
        if (lane == 0) s_part[m][wid] = ws;
    }
    __syncthreads();

    if (wid == 0 && lane < M_TPL) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_part[lane][w];
        z[static_cast<size_t>(lane) * R + r] = sum;
    }
}

// ============================================================================
// Stage 2 Decode (T = 1..8): y[m, y_off + n] += scale * (z[m] . B[n]) [+ bias[n]]
//   32 output rows per workgroup (256 threads = 8 threads per row, 4 rows/Wave32).
//   Caches z[0..M_TPL-1, 0..R-1] in LDS when M_TPL * R <= 2048.
// ============================================================================
template <int M_TPL>
__global__ __launch_bounds__(256)
void lora_stage2_decode_kernel(const float* __restrict__ z,
                               const uint16_t* __restrict__ B,
                               const float* __restrict__ bias,
                               float* __restrict__ y,
                               int N, int R,
                               int y_stride, int y_col_offset,
                               float scale) {
    __shared__ float s_z[2048]; // Up to M_TPL=8 * R=256 FP32 = 8 KB LDS
    const int tid = threadIdx.x;
    const int total_z = M_TPL * R;
    const bool use_lds = (total_z <= 2048);
    if (use_lds) {
        for (int i = tid; i < total_z; i += 256) s_z[i] = z[i];
        __syncthreads();
    }

    const int sub_lane = tid & 7;          // 0..7 along R
    const int row = (blockIdx.x << 5) + (tid >> 3); // 32 rows/workgroup
    if (row >= N) return;

    const uint16_t* b_row = B + static_cast<size_t>(row) * R;
    float acc[M_TPL];
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) acc[m] = 0.0f;

    const float* z_src = use_lds ? s_z : z;
    for (int k = sub_lane; k < R; k += 8) {
        const float bw = bf16_bits_to_f32(b_row[k]);
        #pragma unroll
        for (int m = 0; m < M_TPL; ++m) {
            acc[m] = fmaf(bw, z_src[m * R + k], acc[m]);
        }
    }

    // 8-lane sub-wave reduction (works inside Wave32 without cross-group bleed since 8 divides 32!)
    const float b_val = bias ? bias[row] : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_TPL; ++m) {
        float v = acc[m];
        v += __shfl_down(v, 4, 8);
        v += __shfl_down(v, 2, 8);
        v += __shfl_down(v, 1, 8);
        if (sub_lane == 0) {
            y[static_cast<size_t>(m) * y_stride + y_col_offset + row] += fmaf(v, scale, b_val);
        }
    }
}

// ============================================================================
// Stage 1 Prefill / Block-Verify (T > 8):
//   Register-direct gfx1201 BF16 WMMA z[T, R] = x[T, K] @ A[R, K]^T
//   Tile: BM=16 x BN=16, 4 Wave32s split BK=64 in registers (ZERO LDS and ZERO
//   __syncthreads() inside the K-loop!), PLUS grid.z Split-K across all 64 CUs!
//   Handles ANY arbitrary T, R, K cleanly with vectorized float4/uint4 fast paths.
// ============================================================================
template <bool SPLIT_K>
__global__ __launch_bounds__(128)
void lora_stage1_wmma_kernel(const float* __restrict__ x,
                             const uint16_t* __restrict__ A,
                             float* __restrict__ z,
                             int T, int R, int K,
                             int k_chunk) {
    __shared__ float s_red[4][16][16]; // 4 KB LDS — used ONCE at epilogue to sum 4 waves

    const int tid  = threadIdx.x; // 0..127 (4 waves)
    const int wid  = tid >> 5;    // 0..3 (K-stripe wave)
    const int lane = tid & 31;    // 0..31
    const int col  = lane & 15;   // 0..15
    const int half = lane >> 4;   // 0 or 1

    const int r0 = blockIdx.x * 16;
    const int m0 = blockIdx.y * 16;
    const int k_start = SPLIT_K ? (static_cast<int>(blockIdx.z) * k_chunk) : 0;
    const int k_end   = SPLIT_K ? min(K, k_start + k_chunk) : K;

    const int gm_in = m0 + col;
    const int gr_in = r0 + col;
    const float* x_row = (gm_in < T) ? (x + static_cast<size_t>(gm_in) * K) : nullptr;
    const uint16_t* a_row = (gr_in < R) ? (A + static_cast<size_t>(gr_in) * K) : nullptr;
    const bool x_vec_ok = (x_row != nullptr) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);
    const bool a_vec_ok = (a_row != nullptr) && ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u);

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = k_start + wid * 16; k0 < k_end; k0 += 64) {
        const int gk = k0 + half * 8;
        bf16x8_t a_frag = {0, 0, 0, 0, 0, 0, 0, 0};
        bf16x8_t b_frag = {0, 0, 0, 0, 0, 0, 0, 0};

        if (x_vec_ok && gk + 8 <= k_end) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_row + gk);
            const float4 x1 = *reinterpret_cast<const float4*>(x_row + gk + 4);
            a_frag[0] = f32_to_bf16_bits(x0.x);
            a_frag[1] = f32_to_bf16_bits(x0.y);
            a_frag[2] = f32_to_bf16_bits(x0.z);
            a_frag[3] = f32_to_bf16_bits(x0.w);
            a_frag[4] = f32_to_bf16_bits(x1.x);
            a_frag[5] = f32_to_bf16_bits(x1.y);
            a_frag[6] = f32_to_bf16_bits(x1.z);
            a_frag[7] = f32_to_bf16_bits(x1.w);
        } else if (x_row != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ki = gk + i;
                a_frag[i] = (ki < k_end) ? f32_to_bf16_bits(x_row[ki]) : static_cast<short>(0);
            }
        }

        if (a_vec_ok && gk + 8 <= k_end) {
            const uint4 av = *reinterpret_cast<const uint4*>(a_row + gk);
            a_frag = a_frag; // keep register order clean
            b_frag[0] = static_cast<short>(static_cast<uint16_t>(av.x & 0xFFFFu));
            b_frag[1] = static_cast<short>(static_cast<uint16_t>(av.x >> 16));
            b_frag[2] = static_cast<short>(static_cast<uint16_t>(av.y & 0xFFFFu));
            b_frag[3] = static_cast<short>(static_cast<uint16_t>(av.y >> 16));
            b_frag[4] = static_cast<short>(static_cast<uint16_t>(av.z & 0xFFFFu));
            b_frag[5] = static_cast<short>(static_cast<uint16_t>(av.z >> 16));
            b_frag[6] = static_cast<short>(static_cast<uint16_t>(av.w & 0xFFFFu));
            b_frag[7] = static_cast<short>(static_cast<uint16_t>(av.w >> 16));
        } else if (a_row != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ki = gk + i;
                b_frag[i] = (ki < k_end) ? static_cast<short>(a_row[ki]) : static_cast<short>(0);
            }
        }

        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
    }

    // Reduce the 4 K-stripe waves once via 4 KB LDS
    const int base_lm = half * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_red[wid][base_lm + i][col] = acc[i];
    }
    __syncthreads();

    if (wid == 0 && gr_in < R) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m0 + base_lm + i;
            if (gm < T) {
                const float v = s_red[0][base_lm + i][col] + s_red[1][base_lm + i][col] +
                                s_red[2][base_lm + i][col] + s_red[3][base_lm + i][col];
                if (SPLIT_K) {
                    atomicAdd(&z[static_cast<size_t>(gm) * R + gr_in], v);
                } else {
                    z[static_cast<size_t>(gm) * R + gr_in] = v;
                }
            }
        }
    }
}

// ============================================================================
// Stage 2 Prefill / Block-Verify (T > 8):
//   Register-direct gfx1201 BF16 WMMA (ZERO LDS, ZERO __syncthreads()!)
//   y[m, y_col_offset + n] += scale * (z[m, :] @ B[n, :]^T) [+ bias[n]]
//   Tile: BM=16 x BN=64 (4 Wave32s x 16 cols each along N), BK=16 along R.
// ============================================================================
__global__ __launch_bounds__(128)
void lora_stage2_wmma_kernel(const float* __restrict__ z,
                             const uint16_t* __restrict__ B,
                             const float* __restrict__ bias,
                             float* __restrict__ y,
                             int T, int N, int R,
                             int y_stride, int y_col_offset,
                             float scale) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..3 -> 16 output columns each (total 64 along N)
    const int lane = tid & 31;
    const int col  = lane & 15;
    const int half = lane >> 4;

    const int m0 = blockIdx.y * 16;
    const int n0 = blockIdx.x * 64;

    const int gm_in = m0 + col;
    const int gn_in = n0 + wid * 16 + col;
    const float* z_row = (gm_in < T) ? (z + static_cast<size_t>(gm_in) * R) : nullptr;
    const uint16_t* b_row = (gn_in < N) ? (B + static_cast<size_t>(gn_in) * R) : nullptr;
    const bool z_vec_ok = (z_row != nullptr) && ((reinterpret_cast<uintptr_t>(z_row) & 15u) == 0u);
    const bool b_vec_ok = (b_row != nullptr) && ((reinterpret_cast<uintptr_t>(b_row) & 15u) == 0u);

    f32x8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int r0 = 0; r0 < R; r0 += 16) {
        const int gr = r0 + half * 8;
        bf16x8_t a_frag = {0, 0, 0, 0, 0, 0, 0, 0};
        bf16x8_t b_frag = {0, 0, 0, 0, 0, 0, 0, 0};

        if (z_vec_ok && gr + 8 <= R) {
            const float4 z0 = *reinterpret_cast<const float4*>(z_row + gr);
            const float4 z1 = *reinterpret_cast<const float4*>(z_row + gr + 4);
            a_frag[0] = f32_to_bf16_bits(z0.x);
            a_frag[1] = f32_to_bf16_bits(z0.y);
            a_frag[2] = f32_to_bf16_bits(z0.z);
            a_frag[3] = f32_to_bf16_bits(z0.w);
            a_frag[4] = f32_to_bf16_bits(z1.x);
            a_frag[5] = f32_to_bf16_bits(z1.y);
            a_frag[6] = f32_to_bf16_bits(z1.z);
            a_frag[7] = f32_to_bf16_bits(z1.w);
        } else if (z_row != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ri = gr + i;
                a_frag[i] = (ri < R) ? f32_to_bf16_bits(z_row[ri]) : static_cast<short>(0);
            }
        }

        if (b_vec_ok && gr + 8 <= R) {
            const uint4 bv = *reinterpret_cast<const uint4*>(b_row + gr);
            b_frag[0] = static_cast<short>(static_cast<uint16_t>(bv.x & 0xFFFFu));
            b_frag[1] = static_cast<short>(static_cast<uint16_t>(bv.x >> 16));
            b_frag[2] = static_cast<short>(static_cast<uint16_t>(bv.y & 0xFFFFu));
            b_frag[3] = static_cast<short>(static_cast<uint16_t>(bv.y >> 16));
            b_frag[4] = static_cast<short>(static_cast<uint16_t>(bv.z & 0xFFFFu));
            b_frag[5] = static_cast<short>(static_cast<uint16_t>(bv.z >> 16));
            b_frag[6] = static_cast<short>(static_cast<uint16_t>(bv.w & 0xFFFFu));
            b_frag[7] = static_cast<short>(static_cast<uint16_t>(bv.w >> 16));
        } else if (b_row != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ri = gr + i;
                b_frag[i] = (ri < R) ? static_cast<short>(b_row[ri]) : static_cast<short>(0);
            }
        }

        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, acc);
    }

    if (gn_in < N) {
        const float b_val = bias ? bias[gn_in] : 0.0f;
        const int base_m = m0 + half * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = base_m + i;
            if (gm < T) {
                y[static_cast<size_t>(gm) * y_stride + y_col_offset + gn_in] += fmaf(acc[i], scale, b_val);
            }
        }
    }
}

// ============================================================================
// Routed-MoE 3D target_parameters Down-Proj LoRA (SCR=0B, deterministic, Graph-safe!)
// Stage 1: z[slot_idx, rk] = topk_w[slot_idx] * scale * dot(d_inter[row, :], A[e, rk, :])
// ============================================================================
__global__ __launch_bounds__(128)
void lora_moe_down_stage1_kernel(const float* __restrict__ d_inter,
                                 const int32_t* __restrict__ d_slot_to_sorted,
                                 const int32_t* __restrict__ d_topk_ids,
                                 const float* __restrict__ d_topk_w,
                                 const uint16_t* __restrict__ A,
                                 float* __restrict__ z,
                                 int T, int top_k, int inter_slot_stride,
                                 int E, int R, int K,
                                 float eff_scale) {
    __shared__ float s_wave[4];
    const int rk = blockIdx.x;
    const int slot_idx = blockIdx.y; // 0 .. T * top_k - 1
    if (rk >= R || slot_idx >= T * top_k) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int e = d_topk_ids[slot_idx];
    if (e < 0 || e >= E) {
        if (tid == 0) z[static_cast<size_t>(slot_idx) * R + rk] = 0.0f;
        return;
    }
    const int t = slot_idx / top_k;
    const int k = slot_idx - t * top_k;
    const int inter_row = d_slot_to_sorted ? d_slot_to_sorted[slot_idx] : (t * inter_slot_stride + k);
    if (inter_row < 0) {
        if (tid == 0) z[static_cast<size_t>(slot_idx) * R + rk] = 0.0f;
        return;
    }

    const float* x_row = d_inter + static_cast<size_t>(inter_row) * K;
    const uint16_t* a_row = A + (static_cast<size_t>(e) * R + rk) * K;
    float acc = 0.0f;

    const bool vec_ok = ((K & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u);
    if (vec_ok) {
        const int n_u4 = K >> 3;
        const uint4* a_u4 = reinterpret_cast<const uint4*>(a_row);
        for (int i = tid; i < n_u4; i += 128) {
            const uint4 av = a_u4[i];
            const float* xp = x_row + (i << 3);
            const float4 x0 = *reinterpret_cast<const float4*>(xp);
            const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)), x0.x,
                  fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.x >> 16)),      x0.y,
                  fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)), x0.z,
                  fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.y >> 16)),      x0.w, acc))));
            acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu)), x1.x,
                  fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.z >> 16)),      x1.y,
                  fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu)), x1.z,
                  fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.w >> 16)),      x1.w, acc))));
        }
    } else {
        for (int i = tid; i < K; i += 128) {
            acc = fmaf(bf16_bits_to_f32(a_row[i]), x_row[i], acc);
        }
    }

    float ws = wave32_sum_lora(acc);
    if (lane == 0) s_wave[wid] = ws;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
        z[static_cast<size_t>(slot_idx) * R + rk] = tot * d_topk_w[slot_idx] * eff_scale;
    }
}

// Stage 2: d_out[t, h] += sum_{k=0..top_k-1} sum_{rk=0..R-1} z[t, k, rk] * B[topk_ids[t, k], h, rk]
__global__ __launch_bounds__(64)
void lora_moe_down_stage2_kernel(const float* __restrict__ z,
                                 const int32_t* __restrict__ d_topk_ids,
                                 const uint16_t* __restrict__ B,
                                 float* __restrict__ d_out,
                                 int T, int top_k,
                                 int E, int H, int R) {
    __shared__ int32_t s_e[32];
    __shared__ float   s_z[1024];

    const int tid = threadIdx.x;
    const int t   = blockIdx.y;
    if (t >= T) return;

    const int tok_slots = top_k * R;
    const float* z_tok = z + static_cast<size_t>(t) * tok_slots;
    if (tid < top_k && tid < 32) {
        s_e[tid] = d_topk_ids[static_cast<size_t>(t) * top_k + tid];
    }
    const bool use_lds = (tok_slots <= 1024);
    if (use_lds) {
        for (int i = tid; i < tok_slots; i += 64) s_z[i] = z_tok[i];
    }
    __syncthreads();

    const int h = blockIdx.x * 64 + tid;
    if (h >= H) return;

    const float* z_src = use_lds ? s_z : z_tok;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e = (k < 32) ? s_e[k] : d_topk_ids[static_cast<size_t>(t) * top_k + k];
        if (e < 0 || e >= E) continue;
        const uint16_t* b_row = B + (static_cast<size_t>(e) * H + h) * R;
        const float* zk = z_src + k * R;
        for (int rk = 0; rk < R; ++rk) {
            acc = fmaf(bf16_bits_to_f32(b_row[rk]), zk[rk], acc);
        }
    }
    d_out[static_cast<size_t>(t) * H + h] += acc;
}

} // namespace

void ensure_lora_scratch(int device_id, int max_T, int max_rank) {
    if (max_T <= 0) max_T = 4096;
    if (max_rank <= 0) max_rank = 256;
    (void)get_lora_z_buf(device_id, static_cast<size_t>(max_T) * static_cast<size_t>(max_rank));
}

void launch_lora_add(const float* d_x, const LoraSlot& lora,
                     float* d_y, int T, int y_stride, int y_col_offset,
                     hipStream_t stream, float extra_scale) {
    if (T <= 0 || lora.rank <= 0 || lora.rows <= 0 || lora.cols <= 0 || !lora.d_A || !lora.d_B) return;
    const float eff_scale = lora.scale * extra_scale;
    if (eff_scale == 0.0f && lora.d_bias == nullptr) return;

    const int R = lora.rank;
    const int N = lora.rows;
    const int K = lora.cols;
    float* d_z = get_lora_z_buf(lora.device_id, static_cast<size_t>(T) * static_cast<size_t>(R));

    if (T <= 8) {
        auto launch_dec = [&](auto m_tag) {
            constexpr int M_TPL = decltype(m_tag)::value;
            hipLaunchKernelGGL((lora_stage1_decode_kernel<M_TPL>),
                               dim3(static_cast<uint32_t>(R)), dim3(256), 0, stream,
                               d_x, lora.d_A, d_z, R, K);
            hipLaunchKernelGGL((lora_stage2_decode_kernel<M_TPL>),
                               dim3(static_cast<uint32_t>((N + 31) / 32)), dim3(256), 0, stream,
                               d_z, lora.d_B, lora.d_bias, d_y,
                               N, R, y_stride, y_col_offset, eff_scale);
        };
        switch (T) {
            case 1: launch_dec(std::integral_constant<int, 1>{}); break;
            case 2: launch_dec(std::integral_constant<int, 2>{}); break;
            case 3: launch_dec(std::integral_constant<int, 3>{}); break;
            case 4: launch_dec(std::integral_constant<int, 4>{}); break;
            case 5: launch_dec(std::integral_constant<int, 5>{}); break;
            case 6: launch_dec(std::integral_constant<int, 6>{}); break;
            case 7: launch_dec(std::integral_constant<int, 7>{}); break;
            default: launch_dec(std::integral_constant<int, 8>{}); break;
        }
        return;
    }

    // Prefill / Block-Verify register-direct gfx1201 BF16 WMMA path (T > 8)
    const int bx = (R + 15) / 16;
    const int by = (T + 15) / 16;
    const int base_blocks = bx * by;
    int split_k = 1;
    if (base_blocks < 128 && K >= 512) {
        const int max_sk = std::min(32, std::max(1, K / 256));
        split_k = std::min(max_sk, (128 + base_blocks - 1) / base_blocks);
    }

    if (split_k > 1) {
        const int z_elems = T * R;
        hipLaunchKernelGGL(lora_zero_z_kernel,
                           dim3(static_cast<uint32_t>((z_elems + 255) / 256)), dim3(256), 0, stream,
                           d_z, z_elems);
        int k_chunk = ((K + split_k - 1) / split_k + 63) & ~63;
        int actual_sk = (K + k_chunk - 1) / k_chunk;
        dim3 g1(static_cast<uint32_t>(bx), static_cast<uint32_t>(by), static_cast<uint32_t>(actual_sk));
        hipLaunchKernelGGL((lora_stage1_wmma_kernel<true>), g1, dim3(128), 0, stream,
                           d_x, lora.d_A, d_z, T, R, K, k_chunk);
    } else {
        dim3 g1(static_cast<uint32_t>(bx), static_cast<uint32_t>(by), 1u);
        hipLaunchKernelGGL((lora_stage1_wmma_kernel<false>), g1, dim3(128), 0, stream,
                           d_x, lora.d_A, d_z, T, R, K, K);
    }

    dim3 g2(static_cast<uint32_t>((N + 63) / 64), static_cast<uint32_t>(by));
    hipLaunchKernelGGL(lora_stage2_wmma_kernel, g2, dim3(128), 0, stream,
                       d_z, lora.d_B, lora.d_bias, d_y,
                       T, N, R, y_stride, y_col_offset, eff_scale);
}

void launch_lora_moe_down_stage1(const float* d_inter,
                                 const int32_t* d_slot_to_sorted,
                                 const int32_t* d_topk_ids,
                                 const float* d_topk_w,
                                 const LoraSlot& lora,
                                 int T, int top_k, int inter_slot_stride,
                                 hipStream_t stream, float extra_scale) {
    if (T <= 0 || top_k <= 0 || lora.num_experts <= 0 || lora.rank <= 0 ||
        lora.rows <= 0 || lora.cols <= 0 || !lora.d_A || !lora.d_B) return;
    const float eff_scale = lora.scale * extra_scale;
    if (eff_scale == 0.0f) return;

    float* d_z = get_lora_z_buf(lora.device_id, static_cast<size_t>(T) * static_cast<size_t>(top_k) * static_cast<size_t>(lora.rank));
    dim3 g1(static_cast<uint32_t>(lora.rank), static_cast<uint32_t>(T * top_k));
    hipLaunchKernelGGL(lora_moe_down_stage1_kernel, g1, dim3(128), 0, stream,
                       d_inter, d_slot_to_sorted, d_topk_ids, d_topk_w,
                       lora.d_A, d_z, T, top_k, inter_slot_stride,
                       lora.num_experts, lora.rank, lora.cols, eff_scale);
}

void launch_lora_moe_down_stage2(const int32_t* d_topk_ids,
                                 const LoraSlot& lora,
                                 float* d_out,
                                 int T, int top_k,
                                 hipStream_t stream) {
    if (T <= 0 || top_k <= 0 || lora.num_experts <= 0 || lora.rank <= 0 ||
        lora.rows <= 0 || lora.cols <= 0 || !lora.d_A || !lora.d_B) return;
    if (lora.scale == 0.0f) return;

    float* d_z = get_lora_z_buf(lora.device_id, static_cast<size_t>(T) * static_cast<size_t>(top_k) * static_cast<size_t>(lora.rank));
    dim3 g2(static_cast<uint32_t>((lora.rows + 63) / 64), static_cast<uint32_t>(T));
    hipLaunchKernelGGL(lora_moe_down_stage2_kernel, g2, dim3(64), 0, stream,
                       d_z, d_topk_ids, lora.d_B, d_out,
                       T, top_k, lora.num_experts, lora.rows, lora.rank);
}

void launch_lora_moe_down_add(const float* d_inter,
                              const int32_t* d_slot_to_sorted,
                              const int32_t* d_topk_ids,
                              const float* d_topk_w,
                              const LoraSlot& lora,
                              float* d_out,
                              int T, int top_k, int inter_slot_stride,
                              hipStream_t stream, float extra_scale) {
    if (lora.scale * extra_scale == 0.0f) return;
    launch_lora_moe_down_stage1(d_inter, d_slot_to_sorted, d_topk_ids, d_topk_w,
                                lora, T, top_k, inter_slot_stride, stream, extra_scale);
    launch_lora_moe_down_stage2(d_topk_ids, lora, d_out, T, top_k, stream);
}

} // namespace roq
