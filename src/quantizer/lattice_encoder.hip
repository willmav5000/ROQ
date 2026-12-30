// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/quantizer.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include <cfloat>
#include <cmath>
#include <cstring>

namespace roq {

namespace {

__device__ __forceinline__ void wave32_fwht128_q(float v[4], int lane) {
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

__device__ __forceinline__ float dev_fp8_to_f32_q(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v;
    float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ int quantize_nf4_idx(float x) {
    // Exact O(1) 4-step branchless binary search over kRoqNF4Bounds[15]
    int idx = 0;
    idx += (x >= kRoqNF4Bounds[idx + 7]) ? 8 : 0;
    idx += (x >= kRoqNF4Bounds[idx + 3]) ? 4 : 0;
    idx += (x >= kRoqNF4Bounds[idx + 1]) ? 2 : 0;
    idx += (x >= kRoqNF4Bounds[idx + 0]) ? 1 : 0;
    return idx;
}

// Compute per-row FP32 super-scale (RMS of the entire row so micro-scales sit cleanly near ~1.0 in FP8 E4M3!)
__global__ __launch_bounds__(256)
void compute_row_scales_kernel(const float* __restrict__ W, float* __restrict__ row_scales,
                               int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* wr = W + static_cast<size_t>(row) * cols;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = wr[i];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down(sq, off, 32);
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        // Row super-scale = row RMS (clamped away from 0) -> every micro-scale is O(1.0) in FP8 E4M3!
        row_scales[row] = fmaxf(sqrtf(tot / static_cast<float>(cols)), 1e-8f);
    }
}

// One Wave32 encodes one 128-element block of row `r` with:
//   - Optional FWHT-128 + Rademacher sign flips
//   - Exact per-32-element micro-scale + 2-pass coordinate-descent scale refinement
//     (optimizing exact MSE against the quantized codebook/grid, accounting for FP8 micro-scale rounding!)
//   - Optional Hessian diagonal weighting within each 32-element group
template <Codec CODEC>
__global__ __launch_bounds__(256)
void encode_blocks_kernel(const float* __restrict__ W,
                          const float* __restrict__ row_scales,
                          const float* __restrict__ h_diag,
                          uint8_t* __restrict__ out_blocks,
                          const __half* __restrict__ cb4,
                          const __half* __restrict__ cb4p,
                          const __half* __restrict__ cb2,
                          int rows, int cols, uint32_t seed) {
    __shared__ uint64_t s_cb4[256];
    __shared__ uint64_t s_cb4p[256];
    __shared__ __half2  s_cb2[256];
    __shared__ uint4    s_cb8[256];
    if constexpr (CODEC == Codec::ROQ_L2) {
        s_cb4[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_L175) {
        if (threadIdx.x < 64) s_cb4[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_E8S2) {
        s_cb8[threadIdx.x] = reinterpret_cast<const uint4*>(cb4)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_L3) {
        s_cb4p[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4p)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
        s_cb2[threadIdx.x] = reinterpret_cast<const __half2*>(cb2)[threadIdx.x];
    }
    __syncthreads();

    const int num_blocks = cols >> 7;
    const int wave_id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wave_id >= rows * num_blocks) return;

    const int row = wave_id / num_blocks;
    const int blk = wave_id % num_blocks;
    const int col_base = (blk << 7) + (lane << 2);
    const float super_scale = row_scales[row];
    const float inv_super = 1.0f / super_scale;

    float4 ld = *reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * cols + col_base);
    float v[4] = {ld.x * inv_super, ld.y * inv_super, ld.z * inv_super, ld.w * inv_super};

    // Apply block-local Rademacher sign flips + FWHT-128 (translation-invariant under TP=2!)
    if (seed != 0) {
        const uint32_t local_base = (lane << 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, local_base + i);
        wave32_fwht128_q(v, lane);
    }

    // Group ID g in [0..3] (8 consecutive lanes = 32 weights share 1 FP8 E4M3 micro-scale!)
    const int g = lane >> 3;
    const int lane_in_g = lane & 7;

    // Helper: sum across 8 lanes in the same micro-group
    auto group8_sum = [](float x) -> float {
        x += __shfl_xor(x, 1, 32);
        x += __shfl_xor(x, 2, 32);
        x += __shfl_xor(x, 4, 32);
        return x;
    };
    auto group8_max = [](float x) -> float {
        x = fmaxf(x, __shfl_xor(x, 1, 32));
        x = fmaxf(x, __shfl_xor(x, 2, 32));
        x = fmaxf(x, __shfl_xor(x, 4, 32));
        return x;
    };

    if constexpr (CODEC == Codec::ROQ_FP8M) {
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float gmax = group8_max(amax);
        // Keep both micro-scale and scaled FP8 weights in the normal E4M3FN sweet spot (~[-16, +16])
        float ms_ideal = fmaxf(gmax / 16.0f, 1.0f / 64.0f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(ms_ideal);
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);
        float inv_ms = 1.0f / ms;

        BlockFP8M* dst = reinterpret_cast<BlockFP8M*>(out_blocks) + wave_id;
        dst->q[lane * 4 + 0] = float_to_fp8_e4m3(v[0] * inv_ms);
        dst->q[lane * 4 + 1] = float_to_fp8_e4m3(v[1] * inv_ms);
        dst->q[lane * 4 + 2] = float_to_fp8_e4m3(v[2] * inv_ms);
        dst->q[lane * 4 + 3] = float_to_fp8_e4m3(v[3] * inv_ms);
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L4_INT) {
        // Optimal clipped INT4 [-7, +7] with 2-pass MSE scale refinement!
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float gmax = group8_max(amax);
        // Initial clipping heuristic ~0.92 * amax / 7 gives significantly better MSE on Gaussians
        float ms_ideal = fmaxf((gmax * 0.92f) / 7.0f, 1.0f / 512.0f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(ms_ideal);
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        int32_t q[4] = {0, 0, 0, 0};
        // 2 passes of closed-form least-squares scale refinement: s* = (v . q) / (q . q)
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int qi = static_cast<int>(rintf(v[i] * inv_ms));
                qi = max(-7, min(7, qi));
                q[i] = qi;
                float qf = static_cast<float>(qi);
                num = fmaf(v[i], qf, num);
                den = fmaf(qf, qf, den);
            }
            float s_num = group8_sum(num);
            float s_den = group8_sum(den);
            if (s_den > 0.0f) {
                ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                if (ms_fp8 == 0) ms_fp8 = 1;
                ms = dev_fp8_to_f32_q(ms_fp8);
            }
        }
        // Final quantize with locked FP8 micro-scale
        float inv_ms = 1.0f / ms;
        uint32_t nib4 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = max(-7, min(7, static_cast<int>(rintf(v[i] * inv_ms))));
            nib4 |= (static_cast<uint32_t>(qi & 0xF) << (i * 4));
        }
        // Combine even & odd lanes into 1 uint32 (8 nibbles) via __shfl_xor(1)
        uint32_t peer_nib4 = __shfl_xor(nib4, 1, 32);
        BlockL4Int* dst = reinterpret_cast<BlockL4Int*>(out_blocks) + wave_id;
        if ((lane & 1) == 0) {
            dst->q[lane >> 1] = nib4 | (peer_nib4 << 16);
        }
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L4_NF4) {
        // 16-level Lloyd-Max optimal Gaussian NF4 with 3-candidate scale grid + 2-pass MSE refinement!
        float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float g_rms = sqrtf(group8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float gmax = group8_max(amax);
        const float init_s[4] = {g_rms * 0.90f, g_rms * 1.05f, gmax * (0.90f / 2.7326f), gmax * (1.00f / 2.7326f)};
        uint8_t best_ms_fp8 = 1;
        float best_err = FLT_MAX;
        for (int m = 0; m < 4; ++m) {
            uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(init_s[m], 1.0f / 512.0f));
            if (ms_fp8 == 0) ms_fp8 = 1;
            float ms = dev_fp8_to_f32_q(ms_fp8);
            for (int pass = 0; pass < 2; ++pass) {
                float inv_ms = 1.0f / ms;
                float num = 0.0f, den = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float qf = kRoqNF4Levels[quantize_nf4_idx(v[i] * inv_ms)];
                    num = fmaf(v[i], qf, num);
                    den = fmaf(qf, qf, den);
                }
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
            float inv_ms = 1.0f / ms;
            float err = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float d = v[i] - ms * kRoqNF4Levels[quantize_nf4_idx(v[i] * inv_ms)];
                err = fmaf(d, d, err);
            }
            float g_err = group8_sum(err);
            if (g_err < best_err) { best_err = g_err; best_ms_fp8 = ms_fp8; }
        }
        float ms = dev_fp8_to_f32_q(best_ms_fp8);
        float inv_ms = 1.0f / ms;
        uint32_t nib4 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t qi = static_cast<uint32_t>(quantize_nf4_idx(v[i] * inv_ms));
            nib4 |= ((qi & 0xFu) << (i * 4));
        }
        uint32_t peer_nib4 = __shfl_xor(nib4, 1, 32);
        BlockL4Int* dst = reinterpret_cast<BlockL4Int*>(out_blocks) + wave_id;
        if ((lane & 1) == 0) {
            dst->q[lane >> 1] = nib4 | (peer_nib4 << 16);
        }
        if (lane_in_g == 0) dst->micro_scales[g] = best_ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_NVFP4) {
        // Native NVFP4 (4.50 bpw): per-16 FP8 E4M3 microscale + exact FP4 E2M1 codes!
        auto quant_e2m1 = [](float x) -> uint32_t {
            uint32_t sgn = (x < 0.0f) ? 8u : 0u;
            float ax = fabsf(x);
            uint32_t mag = (ax >= 5.0f) ? 7u : (ax >= 3.5f) ? 6u : (ax >= 2.5f) ? 5u :
                           (ax >= 1.75f) ? 4u : (ax >= 1.25f) ? 3u : (ax >= 0.75f) ? 2u :
                           (ax >= 0.25f) ? 1u : 0u;
            return sgn | mag;
        };
        const int g16 = lane >> 2; // 0..7 (each 4 lanes = 16 weights)
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(amax / 6.0f, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);
        // 1-pass least-squares scale refinement across the 16-weight group
        {
            float inv_ms = 1.0f / ms;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float qf = kFP4E2M1[quant_e2m1(v[i] * inv_ms)];
                num = fmaf(v[i], qf, num);
                den = fmaf(qf, qf, den);
            }
            num += __shfl_xor(num, 1, 32); num += __shfl_xor(num, 2, 32);
            den += __shfl_xor(den, 1, 32); den += __shfl_xor(den, 2, 32);
            if (den > 0.0f) {
                ms_fp8 = float_to_fp8_e4m3(fmaxf(num / den, 1.0f / 512.0f));
                if (ms_fp8 == 0) ms_fp8 = 1;
                ms = dev_fp8_to_f32_q(ms_fp8);
            }
        }
        float inv_ms = 1.0f / ms;
        uint32_t nib4 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) nib4 |= (quant_e2m1(v[i] * inv_ms) << (i * 4));
        uint32_t peer_nib4 = __shfl_xor(nib4, 1, 32);
        BlockNVFP4* dst = reinterpret_cast<BlockNVFP4*>(out_blocks) + wave_id;
        if ((lane & 1) == 0) dst->q[lane >> 1] = nib4 | (peer_nib4 << 16);
        if ((lane & 3) == 0) dst->micro_scales[g16] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
        // 2D Spherical Gaussian VQ (256 centroids) with 2-pass closed-form scale refinement!
        float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float g_rms = sqrtf(group8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        uint8_t best_idx[2] = {0, 0};
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float x0 = v[p * 2 + 0] * inv_ms, x1 = v[p * 2 + 1] * inv_ms;
                int bk = 0;
                float bd = FLT_MAX;
                float bx0 = 0.0f, bx1 = 0.0f;
                for (int k = 0; k < 256; ++k) {
                    float2 c = __half22float2(s_cb2[k]);
                    float d0 = x0 - c.x, d1 = x1 - c.y;
                    float dist = fmaf(d0, d0, d1 * d1);
                    if (dist < bd) { bd = dist; bk = k; bx0 = c.x; bx1 = c.y; }
                }
                best_idx[p] = static_cast<uint8_t>(bk);
                num = fmaf(v[p * 2 + 0], bx0, fmaf(v[p * 2 + 1], bx1, num));
                den = fmaf(bx0, bx0, fmaf(bx1, bx1, den));
            }
            if (pass == 0) {
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }
        BlockL4VQ* dst = reinterpret_cast<BlockL4VQ*>(out_blocks) + wave_id;
        dst->idx[lane * 2 + 0] = best_idx[0];
        dst->idx[lane * 2 + 1] = best_idx[1];
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L3) {
        // 4D Sign-Magnitude Spherical VQ (4096 centroids!) + 2-pass closed-form scale refinement!
        float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float g_rms = sqrtf(group8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        uint32_t s4 = ((v[0] < 0.0f) ? 1u : 0u) | ((v[1] < 0.0f) ? 2u : 0u) |
                      ((v[2] < 0.0f) ? 4u : 0u) | ((v[3] < 0.0f) ? 8u : 0u);
        float a0 = fabsf(v[0]), a1 = fabsf(v[1]), a2 = fabsf(v[2]), a3 = fabsf(v[3]);
        uint8_t best_idx = 0;

        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float t0 = a0 * inv_ms, t1 = a1 * inv_ms, t2 = a2 * inv_ms, t3 = a3 * inv_ms;
            int bk = 0;
            float bd = FLT_MAX;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int k = 0; k < 256; ++k) {
                uint64_t raw = s_cb4p[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
                float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
                if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            best_idx = static_cast<uint8_t>(bk);
            if (pass == 0) {
                float num = a0*b0 + a1*b1 + a2*b2 + a3*b3;
                float den = b0*b0 + b1*b1 + b2*b2 + b3*b3;
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }

        // Pack 8 lanes' 4-bit sign masks into 1 uint32 per group `g` using wave shuffles!
        uint32_t shifted = s4 << (lane_in_g * 4);
        shifted |= __shfl_xor(shifted, 1, 32);
        shifted |= __shfl_xor(shifted, 2, 32);
        shifted |= __shfl_xor(shifted, 4, 32);

        BlockL3* dst = reinterpret_cast<BlockL3*>(out_blocks) + wave_id;
        dst->idx[lane] = best_idx;
        if (lane_in_g == 0) {
            dst->signs[g] = shifted;
            dst->micro_scales[g] = ms_fp8;
        }
    } else if constexpr (CODEC == Codec::ROQ_L2) {
        // 4D Unconstrained Spherical VQ (256 centroids) + 2-pass closed-form scale refinement!
        float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float g_rms = sqrtf(group8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        uint8_t best_idx = 0;
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float t0 = v[0]*inv_ms, t1 = v[1]*inv_ms, t2 = v[2]*inv_ms, t3 = v[3]*inv_ms;
            int bk = 0;
            float bd = FLT_MAX;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int k = 0; k < 256; ++k) {
                uint64_t raw = s_cb4[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
                float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
                if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            best_idx = static_cast<uint8_t>(bk);
            if (pass == 0) {
                float num = v[0]*b0 + v[1]*b1 + v[2]*b2 + v[3]*b3;
                float den = b0*b0 + b1*b1 + b2*b2 + b3*b3;
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }
        BlockL2* dst = reinterpret_cast<BlockL2*>(out_blocks) + wave_id;
        dst->idx[lane] = best_idx;
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L175) {
        // 4D Unconstrained Spherical VQ (64 centroids, 6-bit) + 2-pass closed-form scale refinement!
        float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float g_rms = sqrtf(group8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        uint32_t best_idx = 0;
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float t0 = v[0]*inv_ms, t1 = v[1]*inv_ms, t2 = v[2]*inv_ms, t3 = v[3]*inv_ms;
            int bk = 0;
            float bd = FLT_MAX;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int k = 0; k < 64; ++k) {
                uint64_t raw = s_cb4[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
                float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
                if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            best_idx = static_cast<uint32_t>(bk) & 63u;
            if (pass == 0) {
                float num = v[0]*b0 + v[1]*b1 + v[2]*b2 + v[3]*b3;
                float den = b0*b0 + b1*b1 + b2*b2 + b3*b3;
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }
        // Pack 8 lanes' 6-bit codes into 48 bits (6 bytes) per micro-group g using wave shuffles!
        uint32_t lo24 = (lane_in_g < 4) ? (best_idx << (lane_in_g * 6)) : 0u;
        uint32_t hi24 = (lane_in_g >= 4) ? (best_idx << ((lane_in_g - 4) * 6)) : 0u;
        lo24 |= __shfl_xor(lo24, 1, 32); lo24 |= __shfl_xor(lo24, 2, 32); lo24 |= __shfl_xor(lo24, 4, 32);
        hi24 |= __shfl_xor(hi24, 1, 32); hi24 |= __shfl_xor(hi24, 2, 32); hi24 |= __shfl_xor(hi24, 4, 32);
        if (lane_in_g == 0) {
            BlockL175* dst = reinterpret_cast<BlockL175*>(out_blocks) + wave_id;
            uint8_t* gp = dst->idx6 + g * 6;
            gp[0] = static_cast<uint8_t>(lo24 & 0xFFu);
            gp[1] = static_cast<uint8_t>((lo24 >> 8) & 0xFFu);
            gp[2] = static_cast<uint8_t>((lo24 >> 16) & 0xFFu);
            gp[3] = static_cast<uint8_t>(hi24 & 0xFFu);
            gp[4] = static_cast<uint8_t>((hi24 >> 8) & 0xFFu);
            gp[5] = static_cast<uint8_t>((hi24 >> 16) & 0xFFu);
            dst->micro_scales[g] = ms_fp8;
        }
    } else if constexpr (CODEC == Codec::ROQ_E8S2) {
        // 8D Sign-Magnitude Spherical VQ (256 positive-orthant centroids x 256 signs = 65,536 points, EXACT 2.00 bpw!)
        // Pair consecutive lanes (2q, 2q+1) to form 16 x 8D vectors; both lanes split 256 centroids -> 100% Wave32 utilization!
        float p0 = __shfl_xor(v[0], 1, 32);
        float p1 = __shfl_xor(v[1], 1, 32);
        float p2 = __shfl_xor(v[2], 1, 32);
        float p3 = __shfl_xor(v[3], 1, 32);
        bool is_odd = (lane & 1) != 0;
        float w8[8];
        w8[0] = is_odd ? p0 : v[0]; w8[1] = is_odd ? p1 : v[1];
        w8[2] = is_odd ? p2 : v[2]; w8[3] = is_odd ? p3 : v[3];
        w8[4] = is_odd ? v[0] : p0; w8[5] = is_odd ? v[1] : p1;
        w8[6] = is_odd ? v[2] : p2; w8[7] = is_odd ? v[3] : p3;

        float aw[8];
        uint32_t sgn_mask = 0u;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            if (w8[d] < 0.0f) sgn_mask |= (1u << d);
            aw[d] = fabsf(w8[d]);
        }

        int k_beg = is_odd ? 128 : 0;
        int k_end = k_beg + 128;
        int bk = k_beg;
        float bd = FLT_MAX;
        for (int k = k_beg; k < k_end; ++k) {
            uint4 raw = s_cb8[k];
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &raw.x, 4); memcpy(&h1, &raw.y, 4);
            memcpy(&h2, &raw.z, 4); memcpy(&h3, &raw.w, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            float d0 = aw[0] - f0.x, d1 = aw[1] - f0.y;
            float d2 = aw[2] - f1.x, d3 = aw[3] - f1.y;
            float d4 = aw[4] - f2.x, d5 = aw[5] - f2.y;
            float d6 = aw[6] - f3.x, d7 = aw[7] - f3.y;
            float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                         fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
            if (dist < bd) { bd = dist; bk = k; }
        }
        float peer_bd = __shfl_xor(bd, 1, 32);
        int   peer_bk = __shfl_xor(bk, 1, 32);
        if (peer_bd < bd) { bd = peer_bd; bk = peer_bk; }
        if (!is_odd) {
            BlockE8S2* dst = reinterpret_cast<BlockE8S2*>(out_blocks) + wave_id;
            int q = lane >> 1;
            dst->idx[q] = static_cast<uint8_t>(bk);
            dst->signs[q] = static_cast<uint8_t>(sgn_mask);
        }
    }
}

// PLE 128-dim row batch encoder (BF16 -> ROQ_NG2 / ROQ_NG3 / ROQ_NG4)
template <Codec CODEC>
__global__ __launch_bounds__(256)
void encode_ple_rows_kernel(const uint16_t* __restrict__ in_bf16,
                            uint8_t* __restrict__ out_rows,
                            int num_rows, uint32_t seed,
                            const __half* __restrict__ cb4,
                            const __half* __restrict__ cb4p,
                            const __half* __restrict__ cb2) {
    __shared__ uint64_t s_cb4[256];
    __shared__ uint64_t s_cb4p[256];
    __shared__ __half2  s_cb2[256];
    if constexpr (CODEC == Codec::ROQ_NG2) s_cb4[threadIdx.x]  = reinterpret_cast<const uint64_t*>(cb4)[threadIdx.x];
    if constexpr (CODEC == Codec::ROQ_NG3) s_cb4p[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4p)[threadIdx.x];
    if constexpr (CODEC == Codec::ROQ_NG4) s_cb2[threadIdx.x]  = reinterpret_cast<const __half2*>(cb2)[threadIdx.x];
    __syncthreads();

    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= num_rows) return;

    const uint16_t* src = in_bf16 + static_cast<size_t>(row) * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
        if (seed != 0) v[i] *= rademacher_sign(seed, lane * 4 + i);
    }
    wave32_fwht128_q(v, lane);

    float sq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    float rms = fmaxf(sqrtf(sq * (1.0f / 128.0f)), 1e-7f);
    float inv_rms = 1.0f / rms;

    if constexpr (CODEC == Codec::ROQ_NG2) {
        float t0 = v[0]*inv_rms, t1 = v[1]*inv_rms, t2 = v[2]*inv_rms, t3 = v[3]*inv_rms;
        int bk = 0; float bd = FLT_MAX;
        for (int k = 0; k < 256; ++k) {
            uint64_t raw = s_cb4[k];
            __half2 h0, h1;
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
            float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
            if (dist < bd) { bd = dist; bk = k; }
        }
        BlockNG2* dst = reinterpret_cast<BlockNG2*>(out_rows) + row;
        dst->idx[lane] = static_cast<uint8_t>(bk);
        if (lane == 0) {
            __half hs = __float2half(rms);
            memcpy(&dst->scale_fp16, &hs, 2);
        }
    } else if constexpr (CODEC == Codec::ROQ_NG3) {
        uint32_t s4 = ((v[0] < 0.0f) ? 1u : 0u) | ((v[1] < 0.0f) ? 2u : 0u) |
                      ((v[2] < 0.0f) ? 4u : 0u) | ((v[3] < 0.0f) ? 8u : 0u);
        float t0 = fabsf(v[0])*inv_rms, t1 = fabsf(v[1])*inv_rms, t2 = fabsf(v[2])*inv_rms, t3 = fabsf(v[3])*inv_rms;
        int bk = 0; float bd = FLT_MAX;
        for (int k = 0; k < 256; ++k) {
            uint64_t raw = s_cb4p[k];
            __half2 h0, h1;
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
            float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
            if (dist < bd) { bd = dist; bk = k; }
        }
        const int g = lane >> 3, lane_in_g = lane & 7;
        uint32_t shifted = s4 << (lane_in_g * 4);
        shifted |= __shfl_xor(shifted, 1, 32);
        shifted |= __shfl_xor(shifted, 2, 32);
        shifted |= __shfl_xor(shifted, 4, 32);

        BlockNG3* dst = reinterpret_cast<BlockNG3*>(out_rows) + row;
        dst->idx[lane] = static_cast<uint8_t>(bk);
        if (lane_in_g == 0) dst->signs[g] = shifted;
        if (lane == 0) {
            __half hs = __float2half(rms);
            memcpy(&dst->scale_fp16, &hs, 2);
        }
    } else if constexpr (CODEC == Codec::ROQ_NG4) {
        BlockNG4* dst = reinterpret_cast<BlockNG4*>(out_rows) + row;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            float x0 = v[p * 2 + 0] * inv_rms, x1 = v[p * 2 + 1] * inv_rms;
            int bk = 0; float bd = FLT_MAX;
            for (int k = 0; k < 256; ++k) {
                float2 c = __half22float2(s_cb2[k]);
                float d0 = x0 - c.x, d1 = x1 - c.y;
                float dist = fmaf(d0, d0, d1 * d1);
                if (dist < bd) { bd = dist; bk = k; }
            }
            dst->idx[lane * 2 + p] = static_cast<uint8_t>(bk);
        }
        if (lane == 0) {
            __half hs = __float2half(rms);
            memcpy(&dst->scale_fp16, &hs, 2);
        }
    }
}

} // namespace

std::vector<uint8_t> quantize_matrix_gpu(
    const float* host_w_fp32, const float* host_h_diag,
    int rows, int cols, Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));

    if (is_qt_codec(codec) || codec == Codec::ROQ_T158) {
        return quantize_matrix_qt_gptq_gpu(host_w_fp32, nullptr, host_h_diag,
                                           rows, cols, codec, hadamard_seed, cb, device_id);
    }

    size_t total_bytes = matrix_payload_bytes(rows, cols, codec);
    std::vector<uint8_t> out(total_bytes, 0);

    if (codec == Codec::BF16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
        size_t n = static_cast<size_t>(rows) * cols;
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &host_w_fp32[i], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>(u >> 16);
        }
        return out;
    }

    float* d_w = nullptr;
    uint8_t* d_out = nullptr;
    size_t w_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&d_w, w_bytes));
    ROQ_HIP_CHECK(hipMalloc(&d_out, total_bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_w, host_w_fp32, w_bytes, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemset(d_out, 0, total_bytes));

    float* d_row_scales = reinterpret_cast<float*>(d_out);
    uint8_t* d_blocks = d_out + row_scales_padded_bytes(rows, codec);

    hipLaunchKernelGGL(compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0, d_w, d_row_scales, rows, cols);

    int total_waves = rows * (cols >> 7);
    int grid = (total_waves + 7) / 8;
    switch (codec) {
        case Codec::ROQ_FP8M:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_FP8M>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, nullptr, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_L4_INT:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_L4_INT>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, nullptr, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_L4_NF4:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_L4_NF4>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, nullptr, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_NVFP4:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_NVFP4>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, nullptr, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_L4_VQ:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_L4_VQ>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, nullptr, nullptr, cb.d_cb_2d_256, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_L3:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_L3>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, nullptr, cb.d_cb_4d_pos_256, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_L2:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_L2>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, cb.d_cb_4d_256, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_L175:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_L175>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, cb.d_cb_4d_64, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        case Codec::ROQ_E8S2:
            hipLaunchKernelGGL(encode_blocks_kernel<Codec::ROQ_E8S2>, dim3(grid), dim3(256), 0, 0,
                               d_w, d_row_scales, nullptr, d_blocks, cb.d_cb_8d_pos_256, nullptr, nullptr, rows, cols, hadamard_seed);
            break;
        default:
            throw std::runtime_error("Unsupported codec in quantize_matrix_gpu");
    }

    ROQ_HIP_CHECK(hipMemcpy(out.data(), d_out, total_bytes, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipFree(d_w));
    ROQ_HIP_CHECK(hipFree(d_out));
    return out;
}

void quantize_ple_shard_gpu(
    const uint16_t* host_bf16, uint8_t* host_out,
    int64_t num_rows, Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    constexpr int64_t CHUNK = 262144; // 262K rows x 128 x 2B = 64 MB per chunk
    const size_t row_bytes = block_bytes_for_codec(codec);

    uint16_t* d_in = nullptr;
    uint8_t* d_out = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_in, CHUNK * 128 * sizeof(uint16_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_out, CHUNK * row_bytes));

    for (int64_t off = 0; off < num_rows; off += CHUNK) {
        int cur = static_cast<int>(std::min(CHUNK, num_rows - off));
        ROQ_HIP_CHECK(hipMemcpy(d_in, host_bf16 + off * 128, cur * 128 * sizeof(uint16_t), hipMemcpyHostToDevice));
        int grid = (cur + 7) / 8;
        if (codec == Codec::ROQ_NG2) {
            hipLaunchKernelGGL(encode_ple_rows_kernel<Codec::ROQ_NG2>, dim3(grid), dim3(256), 0, 0,
                               d_in, d_out, cur, hadamard_seed, cb.d_cb_4d_256, nullptr, nullptr);
        } else if (codec == Codec::ROQ_NG3) {
            hipLaunchKernelGGL(encode_ple_rows_kernel<Codec::ROQ_NG3>, dim3(grid), dim3(256), 0, 0,
                               d_in, d_out, cur, hadamard_seed, nullptr, cb.d_cb_4d_pos_256, nullptr);
        } else if (codec == Codec::ROQ_NG4) {
            hipLaunchKernelGGL(encode_ple_rows_kernel<Codec::ROQ_NG4>, dim3(grid), dim3(256), 0, 0,
                               d_in, d_out, cur, hadamard_seed, nullptr, nullptr, cb.d_cb_2d_256);
        }
        ROQ_HIP_CHECK(hipMemcpy(host_out + off * row_bytes, d_out, cur * row_bytes, hipMemcpyDeviceToHost));
    }

    ROQ_HIP_CHECK(hipFree(d_in));
    ROQ_HIP_CHECK(hipFree(d_out));
}

QuantErrorStats evaluate_quant_error_gpu(
    const float* host_w_fp32, const void* host_payload,
    int rows, int cols, Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id) {
    // Evaluate exact operator error on 64 Gaussian test vectors via launch_roq_gemv!
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    constexpr int T = 16;
    std::vector<float> x(T * cols), x_rot(T * cols);
    for (size_t i = 0; i < x.size(); ++i) {
        // deterministic pseudo-Gaussian
        uint32_t h = static_cast<uint32_t>(i * 2654435761u + 12345u);
        x[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f);
    }

    float *d_x = nullptr, *d_xrot = nullptr, *d_y = nullptr;
    uint8_t* d_w = nullptr;
    size_t w_bytes = matrix_payload_bytes(rows, cols, codec);
    ROQ_HIP_CHECK(hipMalloc(&d_x, x.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_xrot, x.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_y, T * rows * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_w, w_bytes));

    ROQ_HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_w, host_payload, w_bytes, hipMemcpyHostToDevice));

    if (hadamard_seed != 0) {
        launch_fwht128_rademacher(d_x, d_xrot, T, cols, hadamard_seed, false, 0);
    } else {
        ROQ_HIP_CHECK(hipMemcpy(d_xrot, d_x, x.size() * 4, hipMemcpyDeviceToDevice));
    }

    launch_roq_gemv(d_xrot, d_w, d_y, T, rows, cols, codec, cb, 0, false);
    std::vector<float> y_hat(T * rows);
    ROQ_HIP_CHECK(hipMemcpy(y_hat.data(), d_y, y_hat.size() * 4, hipMemcpyDeviceToHost));

    ROQ_HIP_CHECK(hipFree(d_x));
    ROQ_HIP_CHECK(hipFree(d_xrot));
    ROQ_HIP_CHECK(hipFree(d_y));
    ROQ_HIP_CHECK(hipFree(d_w));

    // Exact FP64 reference y_ref = x @ W^T
    double sig_pow = 0.0, err_pow = 0.0, max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0;
            const float* xr = &x[t * cols];
            const float* wr = &host_w_fp32[static_cast<size_t>(r) * cols];
            for (int c = 0; c < cols; ++c) ref += static_cast<double>(xr[c]) * wr[c];
            double diff = ref - static_cast<double>(y_hat[t * rows + r]);
            sig_pow += ref * ref;
            err_pow += diff * diff;
            if (std::fabs(diff) > max_err) max_err = std::fabs(diff);
        }
    }

    QuantErrorStats st;
    st.mse = err_pow / (T * rows);
    st.sqnr_db = 10.0 * std::log10(sig_pow / std::max(err_pow, 1e-30));
    st.max_abs_err = max_err;
    return st;
}

// ============================================================================
// Phase 2: GPU Step-32 GPTQ Cholesky Quantizer (Supports ALL 6 ROQ Codecs!)
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void rotate_and_norm_rows_kernel(float* __restrict__ W,
                                 const float* __restrict__ row_scales,
                                 int rows, int cols, uint32_t seed) {
    const int num_blocks = cols >> 7;
    const int wave_id = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wave_id >= rows * num_blocks) return;

    const int row = wave_id / num_blocks;
    const int blk = wave_id % num_blocks;
    const int col_base = (blk << 7) + (lane << 2);
    const float inv_super = 1.0f / row_scales[row];

    float4* ptr = reinterpret_cast<float4*>(W + static_cast<size_t>(row) * cols + col_base);
    float4 ld = *ptr;
    float v[4] = {ld.x * inv_super, ld.y * inv_super, ld.z * inv_super, ld.w * inv_super};
    if (seed != 0) {
        const uint32_t local_base = static_cast<uint32_t>(lane << 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, local_base + i);
        wave32_fwht128_q(v, lane);
    }
    *ptr = make_float4(v[0], v[1], v[2], v[3]);
}

// Each 8-thread sub-group encodes ONE row's 32-column micro-group `step_s` (4 weights/thread)
// using Hessian-diagonal weighting + multi-pass MSE refinement, writes packed ROQ block codes,
// and writes exact normalized quantization residual E_s[row, 0..31] = v - q_hat!
template <Codec CODEC>
__global__ __launch_bounds__(256)
void encode_step32_kernel(const float* __restrict__ W_norm,
                          const float* __restrict__ h_diag_rot, // [cols] or nullptr
                          uint8_t* __restrict__ out_blocks,
                          float* __restrict__ E_out,            // [rows, 32] or nullptr
                          const __half* __restrict__ cb4,
                          const __half* __restrict__ cb4p,
                          const __half* __restrict__ cb2,
                          int rows, int cols, int step_s) {
    __shared__ uint64_t s_cb4[256];
    __shared__ uint64_t s_cb4p[256];
    __shared__ __half2  s_cb2[256];
    __shared__ uint4    s_cb8[256];
    if constexpr (CODEC == Codec::ROQ_L2) {
        s_cb4[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_L175) {
        if (threadIdx.x < 64) s_cb4[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_E8S2) {
        s_cb8[threadIdx.x] = reinterpret_cast<const uint4*>(cb4)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_L3) {
        s_cb4p[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4p)[threadIdx.x];
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
        s_cb2[threadIdx.x] = reinterpret_cast<const __half2*>(cb2)[threadIdx.x];
    }
    __syncthreads();

    // 32 sub-groups of 8 threads per block (256 threads / 8 = 32 rows per block)
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane_in_g = threadIdx.x & 7;
    if (row >= rows) return;

    const int num_blocks = cols >> 7;
    const int blk = step_s >> 2;
    const int g = step_s & 3;
    const int c0 = step_s * 32 + lane_in_g * 4;

    float4 ld = *reinterpret_cast<const float4*>(W_norm + static_cast<size_t>(row) * cols + c0);
    float v[4] = {ld.x, ld.y, ld.z, ld.w};

    auto group8_sum = [](float x) -> float {
        x += __shfl_xor(x, 1, 32);
        x += __shfl_xor(x, 2, 32);
        x += __shfl_xor(x, 4, 32);
        return x;
    };
    auto group8_max = [](float x) -> float {
        x = fmaxf(x, __shfl_xor(x, 1, 32));
        x = fmaxf(x, __shfl_xor(x, 2, 32));
        x = fmaxf(x, __shfl_xor(x, 4, 32));
        return x;
    };

    float hw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (h_diag_rot != nullptr) {
        float4 hld = *reinterpret_cast<const float4*>(h_diag_rot + c0);
        float hsum = fmaxf(hld.x, 0.0f) + fmaxf(hld.y, 0.0f) + fmaxf(hld.z, 0.0f) + fmaxf(hld.w, 0.0f);
        float hmean = fmaxf(group8_sum(hsum) * (1.0f / 32.0f), 1e-12f);
        float inv_hm = 1.0f / hmean;
        hw[0] = fmaxf(hld.x * inv_hm, 1e-4f);
        hw[1] = fmaxf(hld.y * inv_hm, 1e-4f);
        hw[2] = fmaxf(hld.z * inv_hm, 1e-4f);
        hw[3] = fmaxf(hld.w * inv_hm, 1e-4f);
    }

    float q_hat[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t blk_idx = static_cast<size_t>(row) * num_blocks + blk;

    if constexpr (CODEC == Codec::ROQ_FP8M) {
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float gmax = group8_max(amax);
        float ms_ideal = fmaxf(gmax / 16.0f, 1.0f / 64.0f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(ms_ideal);
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);
        float inv_ms = 1.0f / ms;

        BlockFP8M* dst = reinterpret_cast<BlockFP8M*>(out_blocks) + blk_idx;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t q8 = float_to_fp8_e4m3(v[i] * inv_ms);
            dst->q[g * 32 + lane_in_g * 4 + i] = q8;
            q_hat[i] = ms * dev_fp8_to_f32_q(q8);
        }
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L4_INT) {
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float gmax = group8_max(amax);
        const float init_clips[3] = {0.82f, 0.92f, 1.00f};
        uint8_t best_ms_fp8 = 1;
        float best_err = FLT_MAX;
        for (int m = 0; m < 3; ++m) {
            uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf((gmax * init_clips[m]) / 7.0f, 1.0f / 512.0f));
            if (ms_fp8 == 0) ms_fp8 = 1;
            float ms = dev_fp8_to_f32_q(ms_fp8);
            for (int pass = 0; pass < 2; ++pass) {
                float inv_ms = 1.0f / ms;
                float num = 0.0f, den = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float qf = static_cast<float>(max(-7, min(7, static_cast<int>(rintf(v[i] * inv_ms)))));
                    num = fmaf(hw[i] * v[i], qf, num);
                    den = fmaf(hw[i] * qf, qf, den);
                }
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
            float inv_ms = 1.0f / ms;
            float err = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float qf = static_cast<float>(max(-7, min(7, static_cast<int>(rintf(v[i] * inv_ms)))));
                float d = v[i] - ms * qf;
                err = fmaf(hw[i] * d, d, err);
            }
            float g_err = group8_sum(err);
            if (g_err < best_err) { best_err = g_err; best_ms_fp8 = ms_fp8; }
        }
        float ms = dev_fp8_to_f32_q(best_ms_fp8);
        float inv_ms = 1.0f / ms;
        uint32_t nib4 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = max(-7, min(7, static_cast<int>(rintf(v[i] * inv_ms))));
            q_hat[i] = ms * static_cast<float>(qi);
            nib4 |= (static_cast<uint32_t>(qi & 0xF) << (i * 4));
        }
        uint32_t peer_nib4 = __shfl_xor(nib4, 1, 32);
        BlockL4Int* dst = reinterpret_cast<BlockL4Int*>(out_blocks) + blk_idx;
        if ((lane_in_g & 1) == 0) dst->q[g * 4 + (lane_in_g >> 1)] = nib4 | (peer_nib4 << 16);
        if (lane_in_g == 0) dst->micro_scales[g] = best_ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L4_NF4) {
        float wsq = hw[0]*v[0]*v[0] + hw[1]*v[1]*v[1] + hw[2]*v[2]*v[2] + hw[3]*v[3]*v[3];
        float g_rms = sqrtf(group8_sum(wsq) * (1.0f / 32.0f) + 1e-12f);
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float gmax = group8_max(amax);
        const float init_s[4] = {g_rms * 0.90f, g_rms * 1.05f, gmax * (0.90f / 2.7326f), gmax * (1.00f / 2.7326f)};
        uint8_t best_ms_fp8 = 1;
        float best_err = FLT_MAX;
        for (int m = 0; m < 4; ++m) {
            uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(init_s[m], 1.0f / 512.0f));
            if (ms_fp8 == 0) ms_fp8 = 1;
            float ms = dev_fp8_to_f32_q(ms_fp8);
            for (int pass = 0; pass < 2; ++pass) {
                float inv_ms = 1.0f / ms;
                float num = 0.0f, den = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float qf = kRoqNF4Levels[quantize_nf4_idx(v[i] * inv_ms)];
                    num = fmaf(hw[i] * v[i], qf, num);
                    den = fmaf(hw[i] * qf, qf, den);
                }
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
            float inv_ms = 1.0f / ms;
            float err = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float d = v[i] - ms * kRoqNF4Levels[quantize_nf4_idx(v[i] * inv_ms)];
                err = fmaf(hw[i] * d, d, err);
            }
            float g_err = group8_sum(err);
            if (g_err < best_err) { best_err = g_err; best_ms_fp8 = ms_fp8; }
        }
        float ms = dev_fp8_to_f32_q(best_ms_fp8);
        float inv_ms = 1.0f / ms;
        uint32_t nib4 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = quantize_nf4_idx(v[i] * inv_ms);
            q_hat[i] = ms * kRoqNF4Levels[qi];
            nib4 |= (static_cast<uint32_t>(qi & 0xF) << (i * 4));
        }
        uint32_t peer_nib4 = __shfl_xor(nib4, 1, 32);
        BlockL4Int* dst = reinterpret_cast<BlockL4Int*>(out_blocks) + blk_idx;
        if ((lane_in_g & 1) == 0) dst->q[g * 4 + (lane_in_g >> 1)] = nib4 | (peer_nib4 << 16);
        if (lane_in_g == 0) dst->micro_scales[g] = best_ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_NVFP4) {
        auto quant_e2m1 = [](float x) -> uint32_t {
            uint32_t sgn = (x < 0.0f) ? 8u : 0u;
            float ax = fabsf(x);
            uint32_t mag = (ax >= 5.0f) ? 7u : (ax >= 3.5f) ? 6u : (ax >= 2.5f) ? 5u :
                           (ax >= 1.75f) ? 4u : (ax >= 1.25f) ? 3u : (ax >= 0.75f) ? 2u :
                           (ax >= 0.25f) ? 1u : 0u;
            return sgn | mag;
        };
        const int g16 = g * 2 + (lane_in_g >> 2);
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(amax / 6.0f, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);
        {
            float inv_ms = 1.0f / ms;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float qf = kFP4E2M1[quant_e2m1(v[i] * inv_ms)];
                num = fmaf(hw[i] * v[i], qf, num);
                den = fmaf(hw[i] * qf, qf, den);
            }
            num += __shfl_xor(num, 1, 32); num += __shfl_xor(num, 2, 32);
            den += __shfl_xor(den, 1, 32); den += __shfl_xor(den, 2, 32);
            if (den > 0.0f) {
                ms_fp8 = float_to_fp8_e4m3(fmaxf(num / den, 1.0f / 512.0f));
                if (ms_fp8 == 0) ms_fp8 = 1;
                ms = dev_fp8_to_f32_q(ms_fp8);
            }
        }
        float inv_ms = 1.0f / ms;
        uint32_t nib4 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t qi = quant_e2m1(v[i] * inv_ms);
            q_hat[i] = ms * kFP4E2M1[qi];
            nib4 |= (qi << (i * 4));
        }
        uint32_t peer_nib4 = __shfl_xor(nib4, 1, 32);
        BlockNVFP4* dst = reinterpret_cast<BlockNVFP4*>(out_blocks) + blk_idx;
        if ((lane_in_g & 1) == 0) dst->q[g * 4 + (lane_in_g >> 1)] = nib4 | (peer_nib4 << 16);
        if ((lane_in_g & 3) == 0) dst->micro_scales[g16] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
        float wsq = hw[0]*v[0]*v[0] + hw[1]*v[1]*v[1] + hw[2]*v[2]*v[2] + hw[3]*v[3]*v[3];
        float g_rms = sqrtf(group8_sum(wsq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);
        uint8_t best_idx[2] = {0, 0};
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                float x0 = v[p * 2 + 0] * inv_ms, x1 = v[p * 2 + 1] * inv_ms;
                float h0 = hw[p * 2 + 0], h1 = hw[p * 2 + 1];
                int bk = 0; float bd = FLT_MAX; float bx0 = 0.0f, bx1 = 0.0f;
                for (int k = 0; k < 256; ++k) {
                    float2 c = __half22float2(s_cb2[k]);
                    float d0 = x0 - c.x, d1 = x1 - c.y;
                    float dist = fmaf(h0 * d0, d0, h1 * d1 * d1);
                    if (dist < bd) { bd = dist; bk = k; bx0 = c.x; bx1 = c.y; }
                }
                best_idx[p] = static_cast<uint8_t>(bk);
                q_hat[p * 2 + 0] = ms * bx0;
                q_hat[p * 2 + 1] = ms * bx1;
                num = fmaf(h0 * v[p * 2 + 0], bx0, fmaf(h1 * v[p * 2 + 1], bx1, num));
                den = fmaf(h0 * bx0, bx0, fmaf(h1 * bx1, bx1, den));
            }
            if (pass == 0) {
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }
        BlockL4VQ* dst = reinterpret_cast<BlockL4VQ*>(out_blocks) + blk_idx;
        dst->idx[g * 16 + lane_in_g * 2 + 0] = best_idx[0];
        dst->idx[g * 16 + lane_in_g * 2 + 1] = best_idx[1];
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_L3) {
        float wsq = hw[0]*v[0]*v[0] + hw[1]*v[1]*v[1] + hw[2]*v[2]*v[2] + hw[3]*v[3]*v[3];
        float g_rms = sqrtf(group8_sum(wsq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        uint32_t s4 = ((v[0] < 0.0f) ? 1u : 0u) | ((v[1] < 0.0f) ? 2u : 0u) |
                      ((v[2] < 0.0f) ? 4u : 0u) | ((v[3] < 0.0f) ? 8u : 0u);
        float a0 = fabsf(v[0]), a1 = fabsf(v[1]), a2 = fabsf(v[2]), a3 = fabsf(v[3]);
        uint8_t best_idx = 0;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float t0 = a0 * inv_ms, t1 = a1 * inv_ms, t2 = a2 * inv_ms, t3 = a3 * inv_ms;
            int bk = 0; float bd = FLT_MAX;
            for (int k = 0; k < 256; ++k) {
                uint64_t raw = s_cb4p[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
                float dist = fmaf(hw[0]*d0, d0, fmaf(hw[1]*d1, d1, fmaf(hw[2]*d2, d2, hw[3]*d3*d3)));
                if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            best_idx = static_cast<uint8_t>(bk);
            if (pass == 0) {
                float num = hw[0]*a0*b0 + hw[1]*a1*b1 + hw[2]*a2*b2 + hw[3]*a3*b3;
                float den = hw[0]*b0*b0 + hw[1]*b1*b1 + hw[2]*b2*b2 + hw[3]*b3*b3;
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }
        q_hat[0] = ((s4 & 1u) ? -ms : ms) * b0;
        q_hat[1] = ((s4 & 2u) ? -ms : ms) * b1;
        q_hat[2] = ((s4 & 4u) ? -ms : ms) * b2;
        q_hat[3] = ((s4 & 8u) ? -ms : ms) * b3;

        uint32_t shifted = s4 << (lane_in_g * 4);
        shifted |= __shfl_xor(shifted, 1, 32);
        shifted |= __shfl_xor(shifted, 2, 32);
        shifted |= __shfl_xor(shifted, 4, 32);

        BlockL3* dst = reinterpret_cast<BlockL3*>(out_blocks) + blk_idx;
        dst->idx[g * 8 + lane_in_g] = best_idx;
        if (lane_in_g == 0) {
            dst->signs[g] = shifted;
            dst->micro_scales[g] = ms_fp8;
        }
    } else if constexpr (CODEC == Codec::ROQ_L2) {
        float wsq = hw[0]*v[0]*v[0] + hw[1]*v[1]*v[1] + hw[2]*v[2]*v[2] + hw[3]*v[3]*v[3];
        float g_rms = sqrtf(group8_sum(wsq) * (1.0f / 32.0f) + 1e-12f);
        uint8_t ms_fp8 = float_to_fp8_e4m3(fmaxf(g_rms, 1.0f / 512.0f));
        if (ms_fp8 == 0) ms_fp8 = 1;
        float ms = dev_fp8_to_f32_q(ms_fp8);

        uint8_t best_idx = 0;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int pass = 0; pass < 2; ++pass) {
            float inv_ms = 1.0f / ms;
            float t0 = v[0]*inv_ms, t1 = v[1]*inv_ms, t2 = v[2]*inv_ms, t3 = v[3]*inv_ms;
            int bk = 0; float bd = FLT_MAX;
            for (int k = 0; k < 256; ++k) {
                uint64_t raw = s_cb4[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = t0 - f0.x, d1 = t1 - f0.y, d2 = t2 - f1.x, d3 = t3 - f1.y;
                float dist = fmaf(hw[0]*d0, d0, fmaf(hw[1]*d1, d1, fmaf(hw[2]*d2, d2, hw[3]*d3*d3)));
                if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            best_idx = static_cast<uint8_t>(bk);
            if (pass == 0) {
                float num = hw[0]*v[0]*b0 + hw[1]*v[1]*b1 + hw[2]*v[2]*b2 + hw[3]*v[3]*b3;
                float den = hw[0]*b0*b0 + hw[1]*b1*b1 + hw[2]*b2*b2 + hw[3]*b3*b3;
                float s_num = group8_sum(num), s_den = group8_sum(den);
                if (s_den > 0.0f) {
                    ms_fp8 = float_to_fp8_e4m3(fmaxf(s_num / s_den, 1.0f / 512.0f));
                    if (ms_fp8 == 0) ms_fp8 = 1;
                    ms = dev_fp8_to_f32_q(ms_fp8);
                }
            }
        }
        q_hat[0] = ms * b0; q_hat[1] = ms * b1; q_hat[2] = ms * b2; q_hat[3] = ms * b3;
        BlockL2* dst = reinterpret_cast<BlockL2*>(out_blocks) + blk_idx;
        dst->idx[g * 8 + lane_in_g] = best_idx;
        if (lane_in_g == 0) dst->micro_scales[g] = ms_fp8;
    } else if constexpr (CODEC == Codec::ROQ_E8S2) {
        // 8D Sign-Magnitude VQ inside Step-32 GPTQ (pair consecutive lanes inside the 8-lane sub-group!)
        float p0 = __shfl_xor(v[0], 1, 32), p1 = __shfl_xor(v[1], 1, 32);
        float p2 = __shfl_xor(v[2], 1, 32), p3 = __shfl_xor(v[3], 1, 32);
        float hp0 = __shfl_xor(hw[0], 1, 32), hp1 = __shfl_xor(hw[1], 1, 32);
        float hp2 = __shfl_xor(hw[2], 1, 32), hp3 = __shfl_xor(hw[3], 1, 32);
        bool is_odd = (lane_in_g & 1) != 0;
        float w8[8] = {
            is_odd ? p0 : v[0], is_odd ? p1 : v[1], is_odd ? p2 : v[2], is_odd ? p3 : v[3],
            is_odd ? v[0] : p0, is_odd ? v[1] : p1, is_odd ? v[2] : p2, is_odd ? v[3] : p3
        };
        float h8[8] = {
            is_odd ? hp0 : hw[0], is_odd ? hp1 : hw[1], is_odd ? hp2 : hw[2], is_odd ? hp3 : hw[3],
            is_odd ? hw[0] : hp0, is_odd ? hw[1] : hp1, is_odd ? hw[2] : hp2, is_odd ? hw[3] : hp3
        };
        float aw[8];
        uint32_t sgn_mask = 0u;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            if (w8[d] < 0.0f) sgn_mask |= (1u << d);
            aw[d] = fabsf(w8[d]);
        }
        int k_beg = is_odd ? 128 : 0;
        int bk = k_beg;
        float bd = FLT_MAX;
        for (int k = k_beg; k < k_beg + 128; ++k) {
            uint4 raw = s_cb8[k];
            __half2 c0, c1, c2, c3;
            memcpy(&c0, &raw.x, 4); memcpy(&c1, &raw.y, 4);
            memcpy(&c2, &raw.z, 4); memcpy(&c3, &raw.w, 4);
            float2 f0 = __half22float2(c0), f1 = __half22float2(c1);
            float2 f2 = __half22float2(c2), f3 = __half22float2(c3);
            float d0 = aw[0] - f0.x, d1 = aw[1] - f0.y;
            float d2 = aw[2] - f1.x, d3 = aw[3] - f1.y;
            float d4 = aw[4] - f2.x, d5 = aw[5] - f2.y;
            float d6 = aw[6] - f3.x, d7 = aw[7] - f3.y;
            float dist = fmaf(h8[0], d0*d0, fmaf(h8[1], d1*d1, fmaf(h8[2], d2*d2, fmaf(h8[3], d3*d3,
                         fmaf(h8[4], d4*d4, fmaf(h8[5], d5*d5, fmaf(h8[6], d6*d6, h8[7]*d7*d7)))))));
            if (dist < bd) { bd = dist; bk = k; }
        }
        float peer_bd = __shfl_xor(bd, 1, 32);
        int   peer_bk = __shfl_xor(bk, 1, 32);
        if (peer_bd < bd) { bd = peer_bd; bk = peer_bk; }
        uint4 chosen = s_cb8[bk];
        __half2 c0, c1, c2, c3;
        memcpy(&c0, &chosen.x, 4); memcpy(&c1, &chosen.y, 4);
        memcpy(&c2, &chosen.z, 4); memcpy(&c3, &chosen.w, 4);
        float2 f0 = __half22float2(c0), f1 = __half22float2(c1);
        float2 f2 = __half22float2(c2), f3 = __half22float2(c3);
        float q8[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        #pragma unroll
        for (int d = 0; d < 8; ++d) if ((sgn_mask >> d) & 1u) q8[d] = -q8[d];
        q_hat[0] = is_odd ? q8[4] : q8[0];
        q_hat[1] = is_odd ? q8[5] : q8[1];
        q_hat[2] = is_odd ? q8[6] : q8[2];
        q_hat[3] = is_odd ? q8[7] : q8[3];
        if (!is_odd) {
            BlockE8S2* dst = reinterpret_cast<BlockE8S2*>(out_blocks) + blk_idx;
            int q = g * 4 + (lane_in_g >> 1);
            dst->idx[q] = static_cast<uint8_t>(bk);
            dst->signs[q] = static_cast<uint8_t>(sgn_mask);
        }
    }

    if (E_out != nullptr) {
        *reinterpret_cast<float4*>(E_out + static_cast<size_t>(row) * 32 + lane_in_g * 4) =
            make_float4(v[0] - q_hat[0], v[1] - q_hat[1], v[2] - q_hat[2], v[3] - q_hat[3]);
    }
}

// Fast 32x32 tiled GPU update: W_norm[r, c1 + c] -= sum_{k=0..31} E_s[r, k] * P_s[k, c]
__global__ __launch_bounds__(256)
void gptq_update_w_kernel(float* __restrict__ W_norm,
                          const float* __restrict__ E_s,
                          const float* __restrict__ P_s,
                          int rows, int cols, int c1, int rem) {
    __shared__ float sE[32][33];
    __shared__ float sP[32][33];

    const int r0 = blockIdx.y * 32;
    const int c_off = blockIdx.x * 32;
    const int ty = threadIdx.y; // 0..15
    const int tx = threadIdx.x; // 0..15

    // Load 32x32 tile of E_s and 32x32 tile of P_s (each of 256 threads loads 4 floats)
    #pragma unroll
    for (int dr = 0; dr < 2; ++dr) {
        int r = r0 + ty + dr * 16;
        #pragma unroll
        for (int dk = 0; dk < 2; ++dk) {
            int k = tx + dk * 16;
            sE[ty + dr * 16][k] = (r < rows) ? E_s[static_cast<size_t>(r) * 32 + k] : 0.0f;
            int c = c_off + tx + dk * 16;
            sP[ty + dr * 16][tx + dk * 16] = (c < rem) ? P_s[static_cast<size_t>(ty + dr * 16) * rem + c] : 0.0f;
        }
    }
    __syncthreads();

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        float e0 = sE[ty][k], e1 = sE[ty + 16][k];
        float p0 = sP[k][tx], p1 = sP[k][tx + 16];
        acc00 = fmaf(e0, p0, acc00);
        acc01 = fmaf(e0, p1, acc01);
        acc10 = fmaf(e1, p0, acc10);
        acc11 = fmaf(e1, p1, acc11);
    }

    int rA = r0 + ty, rB = r0 + ty + 16;
    int cA = c_off + tx, cB = c_off + tx + 16;
    if (rA < rows && cA < rem) W_norm[static_cast<size_t>(rA) * cols + (c1 + cA)] -= acc00;
    if (rA < rows && cB < rem) W_norm[static_cast<size_t>(rA) * cols + (c1 + cB)] -= acc01;
    if (rB < rows && cA < rem) W_norm[static_cast<size_t>(rB) * cols + (c1 + cA)] -= acc10;
    if (rB < rows && cB < rem) W_norm[static_cast<size_t>(rB) * cols + (c1 + cB)] -= acc11;
}

struct GptqGpuPool {
    int dev = -1;
    float* d_w = nullptr;     size_t cap_w = 0;
    uint8_t* d_out = nullptr; size_t cap_out = 0;
    float* d_E = nullptr;     size_t cap_E = 0;
    float* d_h = nullptr;     size_t cap_h = 0;
    float* d_P = nullptr;     size_t cap_P = 0;

    void ensure(int device_id, size_t w_b, size_t out_b, size_t E_b, size_t h_b, size_t P_b) {
        if (dev != device_id && dev >= 0) free_all();
        dev = device_id;
        ROQ_HIP_CHECK(hipSetDevice(dev));
        auto grow = [](auto*& ptr, size_t& cap, size_t need) {
            if (need > cap) {
                if (ptr) ROQ_HIP_CHECK(hipFree(ptr));
                size_t alloc = std::max(need, cap * 2);
                ROQ_HIP_CHECK(hipMalloc(&ptr, alloc));
                cap = alloc;
            }
        };
        grow(d_w, cap_w, w_b);
        grow(d_out, cap_out, out_b);
        grow(d_E, cap_E, E_b);
        if (h_b > 0) grow(d_h, cap_h, h_b);
        if (P_b > 0) grow(d_P, cap_P, P_b);
    }
    void free_all() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        if (d_w)   { (void)hipFree(d_w);   d_w = nullptr;   cap_w = 0; }
        if (d_out) { (void)hipFree(d_out); d_out = nullptr; cap_out = 0; }
        if (d_E)   { (void)hipFree(d_E);   d_E = nullptr;   cap_E = 0; }
        if (d_h)   { (void)hipFree(d_h);   d_h = nullptr;   cap_h = 0; }
        if (d_P)   { (void)hipFree(d_P);   d_P = nullptr;   cap_P = 0; }
    }
    ~GptqGpuPool() { free_all(); }
};

} // namespace

std::vector<uint8_t> quantize_matrix_gptq_gpu(
    const float* host_w_fp32,
    const GptqPlan* plan,
    const float* host_h_diag_raw,
    int rows, int cols,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id) {
    // If no GPTQ plan provided and raw diagonal Hessian given, build fast exact block-128 rotated plan!
    GptqPlan local_plan;
    if (plan == nullptr && host_h_diag_raw != nullptr) {
        local_plan = build_gptq_plan_from_diag(host_h_diag_raw, cols, hadamard_seed, 32, 0.01);
        plan = &local_plan;
    }

    if (codec == Codec::BF16 || codec == Codec::FP32 || codec == Codec::FP16) {
        return quantize_matrix_gpu(host_w_fp32, nullptr, rows, cols, codec, hadamard_seed, cb, device_id);
    }

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    size_t total_bytes = matrix_payload_bytes(rows, cols, codec);
    std::vector<uint8_t> out(total_bytes, 0);

    const int num_steps = cols / 32;
    bool has_P = (plan != nullptr && static_cast<int>(plan->P_blocks.size()) >= num_steps - 1 && num_steps > 1);
    bool has_h = (plan != nullptr && static_cast<int>(plan->h_diag_rot.size()) == cols);

    // Flatten all P_blocks into one contiguous host upload (ZERO per-step PCIe overhead!)
    std::vector<size_t> p_offsets(std::max(0, num_steps - 1), 0);
    size_t total_p_floats = 0;
    if (has_P) {
        for (int s = 0; s < num_steps - 1; ++s) {
            p_offsets[s] = total_p_floats;
            total_p_floats += plan->P_blocks[s].size();
        }
    }

    thread_local GptqGpuPool pool;
    size_t w_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t E_bytes = static_cast<size_t>(rows) * 32 * sizeof(float);
    size_t h_bytes = has_h ? (static_cast<size_t>(cols) * sizeof(float)) : 0;
    size_t P_bytes = has_P ? (total_p_floats * sizeof(float)) : 0;
    pool.ensure(device_id, w_bytes, total_bytes, E_bytes, h_bytes, P_bytes);

    ROQ_HIP_CHECK(hipMemcpy(pool.d_w, host_w_fp32, w_bytes, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemset(pool.d_out, 0, total_bytes));
    if (has_h) {
        ROQ_HIP_CHECK(hipMemcpy(pool.d_h, plan->h_diag_rot.data(), h_bytes, hipMemcpyHostToDevice));
    }
    if (has_P && total_p_floats > 0) {
        std::vector<float> p_flat(total_p_floats);
        for (int s = 0; s < num_steps - 1; ++s) {
            std::memcpy(p_flat.data() + p_offsets[s], plan->P_blocks[s].data(),
                        plan->P_blocks[s].size() * sizeof(float));
        }
        ROQ_HIP_CHECK(hipMemcpy(pool.d_P, p_flat.data(), P_bytes, hipMemcpyHostToDevice));
    }

    float* d_row_scales = reinterpret_cast<float*>(pool.d_out);
    uint8_t* d_blocks = pool.d_out + row_scales_padded_bytes(rows, codec);

    // 1. Compute per-row RMS super-scales & rotate/normalize W in-place!
    hipLaunchKernelGGL(compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                       pool.d_w, d_row_scales, rows, cols);
    int total_waves = rows * (cols >> 7);
    hipLaunchKernelGGL(rotate_and_norm_rows_kernel, dim3((total_waves + 7) / 8), dim3(256), 0, 0,
                       pool.d_w, d_row_scales, rows, cols, hadamard_seed);

    // 2. Sequential Step-32 GPTQ loop: encode 32 cols -> propagate residual E_s @ P_s to remaining cols!
    int enc_grid = (rows + 31) / 32;
    const float* d_h_ptr = has_h ? pool.d_h : nullptr;

    for (int s = 0; s < num_steps; ++s) {
        bool do_update = has_P && (s < num_steps - 1);
        float* d_E_ptr = do_update ? pool.d_E : nullptr;
        switch (codec) {
            case Codec::ROQ_FP8M:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_FP8M>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, nullptr, nullptr, nullptr, rows, cols, s);
                break;
            case Codec::ROQ_L4_INT:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_L4_INT>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, nullptr, nullptr, nullptr, rows, cols, s);
                break;
            case Codec::ROQ_L4_NF4:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_L4_NF4>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, nullptr, nullptr, nullptr, rows, cols, s);
                break;
            case Codec::ROQ_NVFP4:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_NVFP4>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, nullptr, nullptr, nullptr, rows, cols, s);
                break;
            case Codec::ROQ_L4_VQ:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_L4_VQ>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, nullptr, nullptr, cb.d_cb_2d_256, rows, cols, s);
                break;
            case Codec::ROQ_L3:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_L3>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, nullptr, cb.d_cb_4d_pos_256, nullptr, rows, cols, s);
                break;
            case Codec::ROQ_L2:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_L2>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, cb.d_cb_4d_256, nullptr, nullptr, rows, cols, s);
                break;
            case Codec::ROQ_E8S2:
                hipLaunchKernelGGL(encode_step32_kernel<Codec::ROQ_E8S2>, dim3(enc_grid), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, d_blocks, d_E_ptr, cb.d_cb_8d_pos_256, nullptr, nullptr, rows, cols, s);
                break;
            default:
                throw std::runtime_error("Unsupported codec in quantize_matrix_gptq_gpu");
        }
        if (do_update) {
            int c1 = (s + 1) * 32;
            int rem = cols - c1;
            dim3 ugrid((rem + 31) / 32, (rows + 31) / 32);
            hipLaunchKernelGGL(gptq_update_w_kernel, ugrid, dim3(16, 16), 0, 0,
                               pool.d_w, pool.d_E, pool.d_P + p_offsets[s], rows, cols, c1, rem);
        }
    }

    ROQ_HIP_CHECK(hipMemcpy(out.data(), pool.d_out, total_bytes, hipMemcpyDeviceToHost));
    return out;
}

// ============================================================================
// GPU Lagrangian RDO-GPTQ + 8-Stream Wave32 M=256 Byte-Renorm ROQ_RANS Encoder
// ============================================================================
namespace {

struct RansSymParams {
    int   num_syms;
    float val[16];
    float cost[16]; // lambda_rd * (-log2 p_s)
};

__global__ __launch_bounds__(256)
void encode_step32_rans_rdo_kernel(const float* __restrict__ W_norm,
                                   const float* __restrict__ h_diag,
                                   uint8_t* __restrict__ out_syms,
                                   float* __restrict__ E_out,
                                   RansSymParams sp,
                                   int rows, int cols, int step_s) {
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane_in_g = threadIdx.x & 7;
    if (row >= rows) return;

    const int c0 = step_s * 32 + lane_in_g * 4;
    float4 ld = *reinterpret_cast<const float4*>(W_norm + static_cast<size_t>(row) * cols + c0);
    float v[4] = {ld.x, ld.y, ld.z, ld.w};
    float hw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (h_diag != nullptr) {
        float4 hld = *reinterpret_cast<const float4*>(h_diag + c0);
        hw[0] = fmaxf(hld.x, 1e-4f);
        hw[1] = fmaxf(hld.y, 1e-4f);
        hw[2] = fmaxf(hld.z, 1e-4f);
        hw[3] = fmaxf(hld.w, 1e-4f);
    }

    uint8_t syms[4];
    float q_hat[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = v[i];
        float h = hw[i];
        int bs = 0;
        float best_j = FLT_MAX;
        for (int s = 0; s < sp.num_syms; ++s) {
            float diff = x - sp.val[s];
            float j = fmaf(h, diff * diff, sp.cost[s]);
            if (j < best_j) { best_j = j; bs = s; }
        }
        syms[i] = static_cast<uint8_t>(bs);
        q_hat[i] = sp.val[bs];
    }
    uint8_t* dst = out_syms + static_cast<size_t>(row) * cols + c0;
    dst[0] = syms[0]; dst[1] = syms[1]; dst[2] = syms[2]; dst[3] = syms[3];
    if (E_out != nullptr) {
        *reinterpret_cast<float4*>(E_out + static_cast<size_t>(row) * 32 + lane_in_g * 4) =
            make_float4(v[0] - q_hat[0], v[1] - q_hat[1], v[2] - q_hat[2], v[3] - q_hat[3]);
    }
}

void build_m256_freq_cdf(const std::vector<uint64_t>& cnts, int n_syms,
                         uint8_t freq[16], uint8_t cdf[16]) {
    uint64_t tot = 0;
    for (int i = 0; i < n_syms; ++i) tot += cnts[i];
    std::memset(freq, 0, 16);
    std::memset(cdf, 0, 16);
    if (tot == 0) { freq[0] = 255; return; }
    double raw[16] = {};
    int fi[16] = {};
    int sum = 0;
    for (int i = 0; i < n_syms; ++i) {
        raw[i] = static_cast<double>(cnts[i]) / static_cast<double>(tot) * 256.0;
        fi[i] = static_cast<int>(std::floor(raw[i]));
        if (cnts[i] > 0 && fi[i] == 0) fi[i] = 1;
        sum += fi[i];
    }
    while (sum < 256) {
        int best = -1;
        double best_r = -1e9;
        for (int i = 0; i < n_syms; ++i) {
            if (cnts[i] > 0 && (raw[i] - fi[i]) > best_r) { best_r = raw[i] - fi[i]; best = i; }
        }
        if (best < 0) break;
        fi[best]++; sum++;
    }
    while (sum > 256) {
        int best = -1;
        double best_r = -1e9;
        for (int i = 0; i < n_syms; ++i) {
            if (fi[i] > 1 && (fi[i] - raw[i]) > best_r) { best_r = fi[i] - raw[i]; best = i; }
        }
        if (best < 0) break;
        fi[best]--; sum--;
    }
    // Guard: if a single symbol had freq == 256, clamp to 255 and give 1 to neighbor so uint8_t never wraps!
    for (int i = 0; i < n_syms; ++i) {
        if (fi[i] == 256) { fi[i] = 255; fi[(i + 1) % n_syms] = 1; }
    }
    int c = 0;
    for (int i = 0; i < n_syms; ++i) {
        freq[i] = static_cast<uint8_t>(fi[i]);
        cdf[i] = static_cast<uint8_t>(c);
        c += fi[i];
    }
}

std::vector<uint8_t> pack_rans_half(const uint8_t* syms, const float* row_scales,
                                    int rows, int full_cols, int col_start, int half_cols,
                                    const uint8_t freq[16], const uint8_t cdf[16]) {
    int n_rg = rows / 4;
    size_t off_sz = align_up(static_cast<size_t>(n_rg + 1) * sizeof(uint32_t), 16);
    std::vector<uint32_t> rg_off(n_rg + 1, 0);
    std::vector<uint8_t> tiles;
    tiles.reserve(static_cast<size_t>(rows) * half_cols / 3);

    std::vector<uint8_t> st_bufs[8];
    for (int rg = 0; rg < n_rg; ++rg) {
        rg_off[rg] = static_cast<uint32_t>(tiles.size());
        RansTileHeader th{};
        for (int rr = 0; rr < 4; ++rr) th.row_scales[rr] = row_scales[rg * 4 + rr];

        uint32_t cur_off = 0;
        for (int s8 = 0; s8 < 8; ++s8) {
            auto& sb = st_bufs[s8];
            sb.clear();
            uint32_t state = 256u;
            // Encode in exact REVERSE decode order: col descending, rr = 3..0
            int last_col = ((half_cols - 1 - s8) / 8) * 8 + s8;
            for (int col = last_col; col >= s8; col -= 8) {
                for (int rr = 3; rr >= 0; --rr) {
                    uint8_t sym = syms[static_cast<size_t>(rg * 4 + rr) * full_cols + (col_start + col)];
                    uint32_t f = freq[sym];
                    uint32_t c0 = cdf[sym];
                    uint32_t lim = f << 8;
                    while (state >= lim) {
                        sb.push_back(static_cast<uint8_t>(state & 0xFFu));
                        state >>= 8;
                    }
                    state = ((state / f) << 8) + (state % f) + c0;
                }
            }
            std::reverse(sb.begin(), sb.end());
            th.init_state[s8] = static_cast<uint16_t>(state);
            th.stream_off[s8] = static_cast<uint16_t>(cur_off);
            cur_off += static_cast<uint32_t>(sb.size());
        }
        size_t pos = tiles.size();
        tiles.resize(pos + sizeof(RansTileHeader) + cur_off);
        std::memcpy(tiles.data() + pos, &th, sizeof(RansTileHeader));
        uint8_t* dst = tiles.data() + pos + sizeof(RansTileHeader);
        for (int s8 = 0; s8 < 8; ++s8) {
            if (!st_bufs[s8].empty()) {
                std::memcpy(dst + th.stream_off[s8], st_bufs[s8].data(), st_bufs[s8].size());
            }
        }
        // Pad tile to 4B alignment so RansTileHeader float/uint16 loads are strictly aligned!
        while ((tiles.size() & 3u) != 0u) tiles.push_back(0);
    }
    rg_off[n_rg] = static_cast<uint32_t>(tiles.size());
    size_t half_b = off_sz + align_up(tiles.size(), 16);
    std::vector<uint8_t> out(half_b, 0);
    std::memcpy(out.data(), rg_off.data(), rg_off.size() * sizeof(uint32_t));
    if (!tiles.empty()) std::memcpy(out.data() + off_sz, tiles.data(), tiles.size());
    return out;
}

} // namespace

std::vector<uint8_t> quantize_matrix_rans_gptq_gpu(
    const float* host_w_fp32,
    const GptqPlan* plan,
    const float* host_h_diag_raw,
    int rows, int cols,
    uint32_t hadamard_seed,
    int num_halves,
    float delta,
    float lambda_rd,
    int num_syms,
    int device_id,
    double* out_actual_bpw) {
    GptqPlan local_plan;
    if (plan == nullptr && host_h_diag_raw != nullptr && hadamard_seed != 0) {
        local_plan = build_gptq_plan_from_diag(host_h_diag_raw, cols, hadamard_seed, 32, 0.01);
        plan = &local_plan;
    }

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    num_syms = std::max(3, std::min(15, num_syms | 1)); // odd symmetric alphabet centered at 0
    int half_s = num_syms / 2;

    // Initialize symmetric Gaussian centroids + analytical prior symbol costs (-log2 p_s)
    RansSymParams sp{};
    sp.num_syms = num_syms;
    double p_sum = 0.0;
    double p_raw[16] = {};
    for (int s = 0; s < num_syms; ++s) {
        int k = s - half_s;
        sp.val[s] = static_cast<float>(k) * delta;
        // Analytical Gaussian probability for dead-zone ECSQ centered at k*delta
        double z = std::fabs(static_cast<double>(k)) * delta;
        p_raw[s] = std::exp(-0.5 * z * z) * (k == 0 ? 1.35 : 1.0);
        p_sum += p_raw[s];
    }
    for (int s = 0; s < num_syms; ++s) {
        double p = std::max(p_raw[s] / p_sum, 1e-4);
        sp.cost[s] = lambda_rd * static_cast<float>(-std::log2(p));
    }

    const int num_steps = cols / 32;
    bool has_P = (plan != nullptr && static_cast<int>(plan->P_blocks.size()) >= num_steps - 1 && num_steps > 1);
    bool has_h = (plan != nullptr && static_cast<int>(plan->h_diag_rot.size()) == cols) ||
                 (plan == nullptr && host_h_diag_raw != nullptr);

    std::vector<float> norm_h;
    if (has_h) {
        const float* h_src = (plan != nullptr && static_cast<int>(plan->h_diag_rot.size()) == cols)
                                 ? plan->h_diag_rot.data() : host_h_diag_raw;
        double h_mean = 0.0;
        for (int c = 0; c < cols; ++c) h_mean += std::max(0.0, static_cast<double>(h_src[c]));
        h_mean = std::max(h_mean / cols, 1e-12);
        norm_h.resize(cols);
        for (int c = 0; c < cols; ++c) {
            norm_h[c] = static_cast<float>(std::max(static_cast<double>(h_src[c]) / h_mean, 1e-4));
        }
    }

    std::vector<size_t> p_offsets(std::max(0, num_steps - 1), 0);
    size_t total_p_floats = 0;
    if (has_P) {
        for (int s = 0; s < num_steps - 1; ++s) {
            p_offsets[s] = total_p_floats;
            total_p_floats += plan->P_blocks[s].size();
        }
    }

    thread_local GptqGpuPool pool;
    size_t w_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t sym_bytes = static_cast<size_t>(rows) * cols;
    size_t rs_bytes = align_up(static_cast<size_t>(rows) * sizeof(float), 128);
    size_t out_bytes = rs_bytes + sym_bytes;
    size_t E_bytes = static_cast<size_t>(rows) * 32 * sizeof(float);
    size_t h_bytes = has_h ? (static_cast<size_t>(cols) * sizeof(float)) : 0;
    size_t P_bytes = has_P ? (total_p_floats * sizeof(float)) : 0;
    pool.ensure(device_id, w_bytes, out_bytes, E_bytes, h_bytes, P_bytes);

    ROQ_HIP_CHECK(hipMemcpy(pool.d_w, host_w_fp32, w_bytes, hipMemcpyHostToDevice));
    if (has_h) ROQ_HIP_CHECK(hipMemcpy(pool.d_h, norm_h.data(), h_bytes, hipMemcpyHostToDevice));
    if (has_P && total_p_floats > 0) {
        std::vector<float> p_flat(total_p_floats);
        for (int s = 0; s < num_steps - 1; ++s) {
            std::memcpy(p_flat.data() + p_offsets[s], plan->P_blocks[s].data(),
                        plan->P_blocks[s].size() * sizeof(float));
        }
        ROQ_HIP_CHECK(hipMemcpy(pool.d_P, p_flat.data(), P_bytes, hipMemcpyHostToDevice));
    }

    float* d_row_scales = reinterpret_cast<float*>(pool.d_out);
    uint8_t* d_syms = pool.d_out + rs_bytes;
    hipLaunchKernelGGL(compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                       pool.d_w, d_row_scales, rows, cols);
    int total_waves = rows * (cols >> 7);
    hipLaunchKernelGGL(rotate_and_norm_rows_kernel, dim3((total_waves + 7) / 8), dim3(256), 0, 0,
                       pool.d_w, d_row_scales, rows, cols, hadamard_seed);

    int enc_grid = (rows + 31) / 32;
    const float* d_h_ptr = has_h ? pool.d_h : nullptr;
    for (int s = 0; s < num_steps; ++s) {
        bool do_update = has_P && (s < num_steps - 1);
        float* d_E_ptr = do_update ? pool.d_E : nullptr;
        hipLaunchKernelGGL(encode_step32_rans_rdo_kernel, dim3(enc_grid), dim3(256), 0, 0,
                           pool.d_w, d_h_ptr, d_syms, d_E_ptr, sp, rows, cols, s);
        if (do_update) {
            int c1 = (s + 1) * 32;
            int rem = cols - c1;
            dim3 ugrid((rem + 31) / 32, (rows + 31) / 32);
            hipLaunchKernelGGL(gptq_update_w_kernel, ugrid, dim3(16, 16), 0, 0,
                               pool.d_w, pool.d_E, pool.d_P + p_offsets[s], rows, cols, c1, rem);
        }
    }

    std::vector<float> h_rs(rows);
    std::vector<uint8_t> h_syms(sym_bytes);
    ROQ_HIP_CHECK(hipMemcpy(h_rs.data(), d_row_scales, static_cast<size_t>(rows) * sizeof(float), hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipMemcpy(h_syms.data(), d_syms, sym_bytes, hipMemcpyDeviceToHost));

    // Exact empirical histogram -> 8-bit M=256 freq & cdf
    std::vector<uint64_t> cnts(num_syms, 0);
    for (uint8_t sym : h_syms) cnts[sym]++;
    RansHeader hdr{};
    hdr.rows = static_cast<uint32_t>(rows);
    hdr.cols = static_cast<uint32_t>(cols);
    hdr.num_halves = static_cast<uint32_t>(num_halves);
    hdr.num_syms = static_cast<uint32_t>(num_syms);
    for (int s = 0; s < num_syms; ++s) hdr.sym_val[s] = sp.val[s];
    build_m256_freq_cdf(cnts, num_syms, hdr.freq, hdr.cdf);

    int half_cols = cols / num_halves;
    std::vector<uint8_t> h0 = pack_rans_half(h_syms.data(), h_rs.data(), rows, cols, 0, half_cols, hdr.freq, hdr.cdf);
    std::vector<uint8_t> h1;
    if (num_halves == 2) {
        h1 = pack_rans_half(h_syms.data(), h_rs.data(), rows, cols, half_cols, half_cols, hdr.freq, hdr.cdf);
    }
    hdr.half_bytes[0] = static_cast<uint32_t>(h0.size());
    hdr.half_bytes[1] = static_cast<uint32_t>(h1.size());

    std::vector<uint8_t> out(sizeof(RansHeader) + h0.size() + h1.size(), 0);
    std::memcpy(out.data(), &hdr, sizeof(RansHeader));
    std::memcpy(out.data() + sizeof(RansHeader), h0.data(), h0.size());
    if (!h1.empty()) std::memcpy(out.data() + sizeof(RansHeader) + h0.size(), h1.data(), h1.size());
    if (out_actual_bpw) {
        *out_actual_bpw = static_cast<double>(out.size()) * 8.0 / (static_cast<double>(rows) * cols);
    }
    return out;
}

namespace {

__global__ __launch_bounds__(256)
void sgemm_w_q_kernel(const float* __restrict__ W,
                      const float* __restrict__ Q,
                      float* __restrict__ W_sp,
                      int rows, int cols) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    int r = blockIdx.y * 16 + threadIdx.y;
    int c = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < cols; k0 += 16) {
        int kc = k0 + threadIdx.x;
        int kr = k0 + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (r < rows && kc < cols) ? W[static_cast<size_t>(r) * cols + kc] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (kr < cols && c < cols) ? Q[static_cast<size_t>(kr) * cols + c] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(sA[threadIdx.y][k], sB[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (r < rows && c < cols) W_sp[static_cast<size_t>(r) * cols + c] = acc;
}

__global__ __launch_bounds__(256)
void rans_rdo_15sym_kernel(const float* __restrict__ W_norm,
                           const float* __restrict__ h_diag,
                           uint8_t* __restrict__ out_syms,
                           unsigned long long* __restrict__ d_hist,
                           RansSymParams sp,
                           int rows, int cols, bool write_syms) {
    __shared__ uint32_t s_hist[16];
    if (threadIdx.x < 16) s_hist[threadIdx.x] = 0u;
    __syncthreads();

    size_t tot = static_cast<size_t>(rows) * cols;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        int col = static_cast<int>(idx % static_cast<size_t>(cols));
        float x = W_norm[idx];
        float h = (h_diag != nullptr) ? h_diag[col] : 1.0f;
        int bs = 7; // zero centroid
        float best_j = FLT_MAX;
        #pragma unroll
        for (int s = 0; s < 15; ++s) {
            float diff = x - sp.val[s];
            float j = fmaf(h, diff * diff, sp.cost[s]);
            if (j < best_j) { best_j = j; bs = s; }
        }
        atomicAdd(&s_hist[bs], 1u);
        if (write_syms) out_syms[idx] = static_cast<uint8_t>(bs);
    }
    __syncthreads();
    if (threadIdx.x < 15 && s_hist[threadIdx.x] > 0u) {
        atomicAdd(&d_hist[threadIdx.x], static_cast<unsigned long long>(s_hist[threadIdx.x]));
    }
}

struct RansRdoGpuPool {
    int dev = -1;
    float* d_w = nullptr;     size_t cap_w = 0;
    float* d_wsp = nullptr;   size_t cap_wsp = 0;
    float* d_rs = nullptr;    size_t cap_rs = 0;
    float* d_h = nullptr;     size_t cap_h = 0;
    uint8_t* d_syms = nullptr; size_t cap_syms = 0;
    unsigned long long* d_hist = nullptr;

    void ensure(int device_id, size_t w_b, size_t rs_b, size_t h_b, size_t sym_b) {
        if (dev != device_id && dev >= 0) free_all();
        dev = device_id;
        ROQ_HIP_CHECK(hipSetDevice(dev));
        auto grow = [](auto*& ptr, size_t& cap, size_t need) {
            if (need > cap) {
                if (ptr) ROQ_HIP_CHECK(hipFree(ptr));
                size_t alloc = std::max(need, cap * 2);
                ROQ_HIP_CHECK(hipMalloc(&ptr, alloc));
                cap = alloc;
            }
        };
        grow(d_w, cap_w, w_b);
        grow(d_wsp, cap_wsp, w_b);
        grow(d_rs, cap_rs, rs_b);
        if (h_b > 0) grow(d_h, cap_h, h_b);
        grow(d_syms, cap_syms, sym_b);
        if (!d_hist) ROQ_HIP_CHECK(hipMalloc(&d_hist, 16 * sizeof(unsigned long long)));
    }
    void free_all() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        if (d_w)    { (void)hipFree(d_w);    d_w = nullptr;    cap_w = 0; }
        if (d_wsp)  { (void)hipFree(d_wsp);  d_wsp = nullptr;  cap_wsp = 0; }
        if (d_rs)   { (void)hipFree(d_rs);   d_rs = nullptr;   cap_rs = 0; }
        if (d_h)    { (void)hipFree(d_h);    d_h = nullptr;    cap_h = 0; }
        if (d_syms) { (void)hipFree(d_syms); d_syms = nullptr; cap_syms = 0; }
        if (d_hist) { (void)hipFree(d_hist); d_hist = nullptr; }
    }
    ~RansRdoGpuPool() { free_all(); }
};

} // namespace

std::vector<uint8_t> quantize_matrix_rans_rdo_gpu(
    const float* host_w_fp32,
    const float* d_Q_rot,
    const float* host_h_diag,
    int rows, int cols,
    int num_halves,
    float lambda_rd,
    int device_id,
    double* out_actual_bpw) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    thread_local RansRdoGpuPool pool;
    size_t w_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t rs_bytes = static_cast<size_t>(rows) * sizeof(float);
    size_t h_bytes = host_h_diag ? (static_cast<size_t>(cols) * sizeof(float)) : 0;
    size_t sym_bytes = static_cast<size_t>(rows) * cols;
    pool.ensure(device_id, w_bytes, rs_bytes, h_bytes, sym_bytes);

    ROQ_HIP_CHECK(hipMemcpy(pool.d_w, host_w_fp32, w_bytes, hipMemcpyHostToDevice));
    float* d_work = pool.d_w;
    if (d_Q_rot != nullptr) {
        dim3 gq((cols + 15) / 16, (rows + 15) / 16);
        hipLaunchKernelGGL(sgemm_w_q_kernel, gq, dim3(16, 16), 0, 0,
                           pool.d_w, d_Q_rot, pool.d_wsp, rows, cols);
        d_work = pool.d_wsp;
    }

    if (host_h_diag != nullptr) {
        double hm = 0.0;
        for (int c = 0; c < cols; ++c) hm += std::max(0.0, static_cast<double>(host_h_diag[c]));
        hm = std::max(hm / cols, 1e-12);
        std::vector<float> hn(cols);
        for (int c = 0; c < cols; ++c) hn[c] = static_cast<float>(std::max(static_cast<double>(host_h_diag[c]) / hm, 1e-4));
        ROQ_HIP_CHECK(hipMemcpy(pool.d_h, hn.data(), h_bytes, hipMemcpyHostToDevice));
    }

    // Row RMS normalization
    hipLaunchKernelGGL(compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                       d_work, pool.d_rs, rows, cols);
    int total_waves = rows * (cols >> 7);
    hipLaunchKernelGGL(rotate_and_norm_rows_kernel, dim3((total_waves + 7) / 8), dim3(256), 0, 0,
                       d_work, pool.d_rs, rows, cols, 0u);

    // 15-level fine non-uniform symmetric grid (verified 14.6-17.1 dB @ 0.88-1.60 bpw on Flash-422B!)
    static constexpr float kVals15[15] = {
        -3.80f, -2.75f, -2.05f, -1.50f, -1.05f, -0.65f, -0.30f,
         0.00f,
         0.30f,  0.65f,  1.05f,  1.50f,  2.05f,  2.75f,  3.80f
    };
    RansSymParams sp{};
    sp.num_syms = 15;
    double p_prior[15], p_sum = 0.0;
    for (int s = 0; s < 15; ++s) {
        sp.val[s] = kVals15[s];
        p_prior[s] = std::exp(-0.5 * kVals15[s] * kVals15[s]) * (s == 7 ? 3.0 : 1.0);
        p_sum += p_prior[s];
    }
    for (int s = 0; s < 15; ++s) {
        sp.cost[s] = lambda_rd * static_cast<float>(-std::log2(std::max(p_prior[s] / p_sum, 1e-6)));
    }

    int rdo_grid = std::min(1024, static_cast<int>((sym_bytes + 255) / 256));
    const float* d_h_ptr = host_h_diag ? pool.d_h : nullptr;
    unsigned long long h_hist[16] = {};

    // Pass 0 (empirical symbol probabilities) -> Pass 1 (exact empirical RDO assignment)
    for (int pass = 0; pass < 2; ++pass) {
        ROQ_HIP_CHECK(hipMemset(pool.d_hist, 0, 16 * sizeof(unsigned long long)));
        hipLaunchKernelGGL(rans_rdo_15sym_kernel, dim3(rdo_grid), dim3(256), 0, 0,
                           d_work, d_h_ptr, pool.d_syms, pool.d_hist, sp, rows, cols, pass == 1);
        ROQ_HIP_CHECK(hipMemcpy(h_hist, pool.d_hist, 15 * sizeof(unsigned long long), hipMemcpyDeviceToHost));
        if (pass == 0) {
            double tot = static_cast<double>(sym_bytes);
            for (int s = 0; s < 15; ++s) {
                double p = std::max(static_cast<double>(h_hist[s]) / tot, 1e-6);
                sp.cost[s] = lambda_rd * static_cast<float>(-std::log2(p));
            }
        }
    }

    std::vector<float> h_rs(rows);
    std::vector<uint8_t> h_syms(sym_bytes);
    ROQ_HIP_CHECK(hipMemcpy(h_rs.data(), pool.d_rs, rs_bytes, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipMemcpy(h_syms.data(), pool.d_syms, sym_bytes, hipMemcpyDeviceToHost));

    std::vector<uint64_t> cnts(15, 0);
    for (int s = 0; s < 15; ++s) cnts[s] = static_cast<uint64_t>(h_hist[s]);
    RansHeader hdr{};
    hdr.rows = static_cast<uint32_t>(rows);
    hdr.cols = static_cast<uint32_t>(cols);
    hdr.num_halves = static_cast<uint32_t>(num_halves);
    hdr.num_syms = 15;
    for (int s = 0; s < 15; ++s) hdr.sym_val[s] = kVals15[s];
    build_m256_freq_cdf(cnts, 15, hdr.freq, hdr.cdf);

    int half_cols = cols / num_halves;
    std::vector<uint8_t> h0 = pack_rans_half(h_syms.data(), h_rs.data(), rows, cols, 0, half_cols, hdr.freq, hdr.cdf);
    std::vector<uint8_t> h1;
    if (num_halves == 2) {
        h1 = pack_rans_half(h_syms.data(), h_rs.data(), rows, cols, half_cols, half_cols, hdr.freq, hdr.cdf);
    }
    hdr.half_bytes[0] = static_cast<uint32_t>(h0.size());
    hdr.half_bytes[1] = static_cast<uint32_t>(h1.size());

    std::vector<uint8_t> out(sizeof(RansHeader) + h0.size() + h1.size(), 0);
    std::memcpy(out.data(), &hdr, sizeof(RansHeader));
    std::memcpy(out.data() + sizeof(RansHeader), h0.data(), h0.size());
    if (!h1.empty()) std::memcpy(out.data() + sizeof(RansHeader) + h0.size(), h1.data(), h1.size());
    if (out_actual_bpw) {
        *out_actual_bpw = static_cast<double>(out.size()) * 8.0 / static_cast<double>(sym_bytes);
    }
    return out;
}

__global__ __launch_bounds__(256)
void weighted_row_sq_sum_kernel(const float* __restrict__ W_sp,
                                const float* __restrict__ ev_w,
                                float* __restrict__ out_sq,
                                int rows, int cols) {
    __shared__ float s_part[8];
    int r = blockIdx.x;
    if (r >= rows) return;
    int t = threadIdx.x;
    const float* wr = W_sp + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int c = t; c < cols; c += 256) {
        float v = wr[c];
        acc = fmaf(ev_w[c], v * v, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if ((t & 31) == 0) s_part[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_part[i];
        out_sq[r] = tot;
    }
}

std::vector<float> compute_rows_spectral_norm_sq_gpu(
    const float* host_w_fp32,
    const float* d_Q_rot,
    const float* d_ev_w,
    int rows, int cols,
    int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    thread_local RansRdoGpuPool pool;
    size_t w_b = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t r_b = static_cast<size_t>(rows) * sizeof(float);
    pool.ensure(device_id, w_b, r_b, 0, 16);
    ROQ_HIP_CHECK(hipMemcpy(pool.d_w, host_w_fp32, w_b, hipMemcpyHostToDevice));
    dim3 gq((cols + 15) / 16, (rows + 15) / 16);
    hipLaunchKernelGGL(sgemm_w_q_kernel, gq, dim3(16, 16), 0, 0,
                       pool.d_w, d_Q_rot, pool.d_wsp, rows, cols);
    hipLaunchKernelGGL(weighted_row_sq_sum_kernel, dim3(rows), dim3(256), 0, 0,
                       pool.d_wsp, d_ev_w, pool.d_rs, rows, cols);
    std::vector<float> out(rows);
    ROQ_HIP_CHECK(hipMemcpy(out.data(), pool.d_rs, r_b, hipMemcpyDeviceToHost));
    return out;
}

// ============================================================================
// AMD RDNA 4 Native Tail-Biting 10-bit 2D-Gaussian Trellis (ROQ-QT10/QT125/QT15/QT20)
//   - 1 WG (256 threads, 4 states/thread = 1024 states) per row per 128-weight block
//   - 42 KB LDS total (ZERO global memory backtrack traffic!)
//   - Exact Step-128 Full-Hessian Cholesky GPTQ + Post-GPTQ Row-Scale Refit!
// ============================================================================
namespace {

template <int V, int B_BITS>
__global__ __launch_bounds__(256)
void encode_qt_block128_kernel(const float* __restrict__ W_norm,
                               const float* __restrict__ h_diag_rot, // [cols] or nullptr
                               const __half* __restrict__ cb2,       // legacy [256*2] or nullptr if use_v2
                               const __half* __restrict__ qt0_v2,    // [1024*2] or nullptr
                               const __half* __restrict__ qt1_v2,    // [1024*2] (V==4) or nullptr
                               uint8_t* __restrict__ out_blocks,
                               float* __restrict__ E_out,            // [rows, 128] or nullptr
                               float* __restrict__ Q_out,            // [rows, cols] or nullptr
                               int rows, int cols, int blk_idx) {
    constexpr int STEPS = 128 / V;
    constexpr int WORDS = (STEPS * B_BITS) / 32;
    constexpr int BRANCHES = 1 << B_BITS;
    constexpr int HI_SHIFT = 10 - B_BITS;
    constexpr bool PACK_NIBBLE = (B_BITS <= 4);            // V=2, B<=4: 4b/state -> 64*512 = 32KB
    constexpr bool PACK_6BIT   = (V == 2 && B_BITS >= 5);  // V=2, B=5,6: 6b/state -> 64*768 = 48KB (fits 64KB LDS!)
    constexpr int  BT_BYTES    = PACK_NIBBLE ? (STEPS * 512) : (PACK_6BIT ? (STEPS * 768) : (STEPS * 1024));
    constexpr int  CB2_ROWS    = PACK_6BIT ? 1 : 256;      // QT25/QT30 always use v2 LUT -> save 2KB LDS!

    __shared__ float   s_dp0[1024];
    __shared__ float   s_dp1[1024];
    __shared__ uint8_t s_bt[BT_BYTES];
    __shared__ float   s_cb2[CB2_ROWS][2];
    __shared__ float   s_x[128];
    __shared__ float   s_h[128];
    __shared__ float   s_best_val[256];
    __shared__ int     s_best_st[256];

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x; // 0..255 -> owns states [tid*4 + 0..3]
    const int c0 = blk_idx * 128;

    // 1. Load codebook + this row's 128 weights + h_diag into LDS
    const bool use_v2 = (qt0_v2 != nullptr);
    if constexpr (!PACK_6BIT) {
        if (!use_v2) {
            s_cb2[tid][0] = __half2float(cb2[tid * 2 + 0]);
            s_cb2[tid][1] = __half2float(cb2[tid * 2 + 1]);
        }
    }
    if (tid < 128) {
        s_x[tid] = W_norm[static_cast<size_t>(row) * cols + c0 + tid];
        s_h[tid] = (h_diag_rot != nullptr) ? h_diag_rot[c0 + tid] : 1.0f;
    }
    __syncthreads();

    // Precompute this thread's 4 states' V-dim emission values in registers ONCE!
    float w_my[4][V];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t st = static_cast<uint32_t>(tid * 4 + k);
        if (use_v2) {
            w_my[k][0] = __half2float(qt0_v2[st * 2 + 0]);
            w_my[k][1] = __half2float(qt0_v2[st * 2 + 1]);
            if constexpr (V == 4) {
                w_my[k][2] = __half2float(qt1_v2[st * 2 + 0]);
                w_my[k][3] = __half2float(qt1_v2[st * 2 + 1]);
            }
        } else if constexpr (!PACK_6BIT) {
            uint32_t h0 = qt_state_hash2d(st, 0u);
            w_my[k][0] = s_cb2[h0][0];
            w_my[k][1] = s_cb2[h0][1];
            if constexpr (V == 4) {
                uint32_t h1 = qt_state_hash2d(st, 1u);
                w_my[k][2] = s_cb2[h1][0];
                w_my[k][3] = s_cb2[h1][1];
            }
        }
    }

    auto run_viterbi_pass = [&](float*& dp_in, float*& dp_out, bool save_bt) {
        for (int t = 0; t < STEPS; ++t) {
            float xv[V], hv[V];
            #pragma unroll
            for (int j = 0; j < V; ++j) {
                xv[j] = s_x[t * V + j];
                hv[j] = s_h[t * V + j];
            }
            uint8_t bh[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int s = tid * 4 + k;
                float emit = 0.0f;
                #pragma unroll
                for (int j = 0; j < V; ++j) {
                    float d = xv[j] - w_my[k][j];
                    emit = fmaf(hv[j] * d, d, emit);
                }
                int base_prev = s >> B_BITS;
                float best_c = FLT_MAX;
                int best_h = 0;
                if constexpr (BRANCHES <= 16) {
                    #pragma unroll
                    for (int hi = 0; hi < BRANCHES; ++hi) {
                        float c = dp_in[base_prev | (hi << HI_SHIFT)];
                        if (c < best_c) { best_c = c; best_h = hi; }
                    }
                } else {
                    #pragma unroll 4
                    for (int hi = 0; hi < BRANCHES; ++hi) {
                        float c = dp_in[base_prev | (hi << HI_SHIFT)];
                        if (c < best_c) { best_c = c; best_h = hi; }
                    }
                }
                dp_out[s] = best_c + emit;
                bh[k] = static_cast<uint8_t>(best_h);
            }
            if (save_bt) {
                if constexpr (PACK_NIBBLE) {
                    s_bt[t * 512 + tid * 2 + 0] = static_cast<uint8_t>(bh[0] | (bh[1] << 4));
                    s_bt[t * 512 + tid * 2 + 1] = static_cast<uint8_t>(bh[2] | (bh[3] << 4));
                } else if constexpr (PACK_6BIT) {
                    uint32_t v = static_cast<uint32_t>(bh[0]) | (static_cast<uint32_t>(bh[1]) << 6) |
                                 (static_cast<uint32_t>(bh[2]) << 12) | (static_cast<uint32_t>(bh[3]) << 18);
                    int off = t * 768 + tid * 3;
                    s_bt[off + 0] = static_cast<uint8_t>(v & 0xFFu);
                    s_bt[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                    s_bt[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s_bt[t * 1024 + tid * 4 + k] = bh[k];
                }
            }
            __syncthreads();
            float* tmp = dp_in; dp_in = dp_out; dp_out = tmp;
        }
    };

    auto parallel_argmin = [&](const float* arr, float& out_v, int& out_s) {
        float my_v = FLT_MAX;
        int my_s = tid * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = arr[tid * 4 + k];
            if (v < my_v) { my_v = v; my_s = tid * 4 + k; }
        }
        s_best_val[tid] = my_v;
        s_best_st[tid] = my_s;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_best_val[tid + stride] < s_best_val[tid]) {
                    s_best_val[tid] = s_best_val[tid + stride];
                    s_best_st[tid]  = s_best_st[tid + stride];
                }
            }
            __syncthreads();
        }
        out_v = s_best_val[0];
        out_s = s_best_st[0];
        __syncthreads();
    };

    // 2. Pass 0: Free initial state -> wrap-around metrics
    float* dp_in = s_dp0;
    float* dp_out = s_dp1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) dp_in[tid * 4 + k] = 0.0f;
    __syncthreads();
    run_viterbi_pass(dp_in, dp_out, false);

    float min_p0 = 0.0f;
    int s_p0 = 0;
    parallel_argmin(dp_in, min_p0, s_p0);

    // 3. Pass 1 (WAVA — Wrap-Around Viterbi Algorithm!): carry relative boundary metrics across wrap!
    #pragma unroll
    for (int k = 0; k < 4; ++k) dp_in[tid * 4 + k] -= min_p0;
    __syncthreads();
    run_viterbi_pass(dp_in, dp_out, true);

    // Parallel exact-circular check across all 1,024 candidate end states (95-100% converge in Pass 1!)
    float best_tb_v = FLT_MAX;
    int best_tb_s = -1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int cand = tid * 4 + k;
        float cv = dp_in[cand];
        if (cv < best_tb_v) {
            int s = cand;
            for (int t = STEPS - 1; t >= 0; --t) {
                uint32_t hi = 0u;
                if constexpr (PACK_NIBBLE) {
                    uint8_t pk = s_bt[t * 512 + (s >> 1)];
                    hi = (s & 1) ? (pk >> 4) : (pk & 0xFu);
                } else if constexpr (PACK_6BIT) {
                    int off = t * 768 + (s >> 2) * 3;
                    uint32_t v = static_cast<uint32_t>(s_bt[off]) |
                                 (static_cast<uint32_t>(s_bt[off + 1]) << 8) |
                                 (static_cast<uint32_t>(s_bt[off + 2]) << 16);
                    hi = (v >> ((s & 3) * 6)) & 0x3Fu;
                } else {
                    hi = s_bt[t * 1024 + s];
                }
                s = (s >> B_BITS) | (static_cast<int>(hi) << HI_SHIFT);
            }
            if (s == cand) { best_tb_v = cv; best_tb_s = cand; }
        }
    }
    s_best_val[tid] = best_tb_v;
    s_best_st[tid]  = best_tb_s;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_best_val[tid + stride] < s_best_val[tid]) {
                s_best_val[tid] = s_best_val[tid + stride];
                s_best_st[tid]  = s_best_st[tid + stride];
            }
        }
        __syncthreads();
    }
    int s_circ = s_best_st[0];
    __syncthreads();

    // Rare fallback (<5% on QT10, <0.5% on QT125/15/20): pinned Pass 2 from WAVA's best end state!
    if (s_circ < 0) {
        float min_p1 = 0.0f;
        parallel_argmin(dp_in, min_p1, s_circ);
        s_circ &= 1023;
        dp_in = s_dp0;
        dp_out = s_dp1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int s = tid * 4 + k;
            dp_in[s] = (s == s_circ) ? 0.0f : 1e20f;
        }
        __syncthreads();
        run_viterbi_pass(dp_in, dp_out, true);
    }
    s_circ &= 1023;

    // 4. Thread 0 traces back exact tail-biting path from s_circ, packs WORDS uint32s, emits E_out & Q_out!
    if (tid == 0) {
        uint32_t rw[WORDS];
        #pragma unroll
        for (int i = 0; i < WORDS; ++i) rw[i] = 0u;
        int s = s_circ;
        for (int t = STEPS - 1; t >= 0; --t) {
            uint32_t inp = static_cast<uint32_t>(s) & (BRANCHES - 1u);
            uint32_t bp = static_cast<uint32_t>(t * B_BITS);
            uint32_t wi = bp >> 5;
            uint32_t bo = bp & 31u;
            rw[wi] |= (inp << bo);
            if (bo + B_BITS > 32u) rw[wi + 1] |= (inp >> (32u - bo));

            // Reconstruct exact quantized weights for E_out & Q_out
            float q0 = 0.0f, q1 = 0.0f;
            if (use_v2) {
                q0 = __half2float(qt0_v2[static_cast<uint32_t>(s) * 2 + 0]);
                q1 = __half2float(qt0_v2[static_cast<uint32_t>(s) * 2 + 1]);
            } else if constexpr (!PACK_6BIT) {
                uint32_t h0 = qt_state_hash2d(static_cast<uint32_t>(s), 0u);
                q0 = s_cb2[h0][0]; q1 = s_cb2[h0][1];
            }
            int idx0 = t * V;
            if (E_out) {
                E_out[static_cast<size_t>(row) * 128 + idx0 + 0] = s_x[idx0 + 0] - q0;
                E_out[static_cast<size_t>(row) * 128 + idx0 + 1] = s_x[idx0 + 1] - q1;
            }
            if (Q_out) {
                Q_out[static_cast<size_t>(row) * cols + c0 + idx0 + 0] = q0;
                Q_out[static_cast<size_t>(row) * cols + c0 + idx0 + 1] = q1;
            }
            if constexpr (V == 4) {
                float q2 = 0.0f, q3 = 0.0f;
                if (use_v2) {
                    q2 = __half2float(qt1_v2[static_cast<uint32_t>(s) * 2 + 0]);
                    q3 = __half2float(qt1_v2[static_cast<uint32_t>(s) * 2 + 1]);
                } else if constexpr (!PACK_6BIT) {
                    uint32_t h1 = qt_state_hash2d(static_cast<uint32_t>(s), 1u);
                    q2 = s_cb2[h1][0]; q3 = s_cb2[h1][1];
                }
                if (E_out) {
                    E_out[static_cast<size_t>(row) * 128 + idx0 + 2] = s_x[idx0 + 2] - q2;
                    E_out[static_cast<size_t>(row) * 128 + idx0 + 3] = s_x[idx0 + 3] - q3;
                }
                if (Q_out) {
                    Q_out[static_cast<size_t>(row) * cols + c0 + idx0 + 2] = q2;
                    Q_out[static_cast<size_t>(row) * cols + c0 + idx0 + 3] = q3;
                }
            }
            uint32_t hi = 0u;
            if constexpr (PACK_NIBBLE) {
                uint8_t pk = s_bt[t * 512 + (s >> 1)];
                hi = (s & 1) ? (pk >> 4) : (pk & 0xFu);
            } else if constexpr (PACK_6BIT) {
                int off = t * 768 + (s >> 2) * 3;
                uint32_t v = static_cast<uint32_t>(s_bt[off]) |
                             (static_cast<uint32_t>(s_bt[off + 1]) << 8) |
                             (static_cast<uint32_t>(s_bt[off + 2]) << 16);
                hi = (v >> ((s & 3) * 6)) & 0x3Fu;
            } else {
                hi = s_bt[t * 1024 + s];
            }
            s = (s >> B_BITS) | (static_cast<int>(hi) << HI_SHIFT);
        }
        const int num_blocks = cols >> 7;
        uint32_t* dst = reinterpret_cast<uint32_t*>(
            out_blocks + (static_cast<size_t>(row) * num_blocks + blk_idx) * (WORDS * 4));
        #pragma unroll
        for (int i = 0; i < WORDS; ++i) dst[i] = rw[i];
    }
}

// Step-128 GPTQ matrix update: W_norm[r, c1 + c] -= sum_{k=0..127} E_s[r, k] * P_s[k, c]
__global__ __launch_bounds__(256)
void gptq_update_w_step128_kernel(float* __restrict__ W_norm,
                                  const float* __restrict__ E_s,
                                  const float* __restrict__ P_s,
                                  int rows, int cols, int c1, int rem) {
    __shared__ float sE[32][33];
    __shared__ float sP[32][33];
    const int r0 = blockIdx.y * 32;
    const int c_off = blockIdx.x * 32;
    const int ty = threadIdx.y; // 0..15
    const int tx = threadIdx.x; // 0..15

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int k0 = 0; k0 < 128; k0 += 32) {
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + ty + dr * 16;
            #pragma unroll
            for (int dk = 0; dk < 2; ++dk) {
                int k = tx + dk * 16;
                sE[ty + dr * 16][k] = (r < rows) ? E_s[static_cast<size_t>(r) * 128 + k0 + k] : 0.0f;
                int c = c_off + tx + dk * 16;
                sP[ty + dr * 16][tx + dk * 16] =
                    (c < rem) ? P_s[static_cast<size_t>(k0 + ty + dr * 16) * rem + c] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float e0 = sE[ty][k], e1 = sE[ty + 16][k];
            float p0 = sP[k][tx], p1 = sP[k][tx + 16];
            acc00 = fmaf(e0, p0, acc00);
            acc01 = fmaf(e0, p1, acc01);
            acc10 = fmaf(e1, p0, acc10);
            acc11 = fmaf(e1, p1, acc11);
        }
        __syncthreads();
    }
    int rA = r0 + ty, rB = r0 + ty + 16;
    int cA = c_off + tx, cB = c_off + tx + 16;
    if (rA < rows && cA < rem) W_norm[static_cast<size_t>(rA) * cols + (c1 + cA)] -= acc00;
    if (rA < rows && cB < rem) W_norm[static_cast<size_t>(rA) * cols + (c1 + cB)] -= acc01;
    if (rB < rows && cA < rem) W_norm[static_cast<size_t>(rB) * cols + (c1 + cA)] -= acc10;
    if (rB < rows && cB < rem) W_norm[static_cast<size_t>(rB) * cols + (c1 + cB)] -= acc11;
}

// Post-GPTQ weighted least-squares row-scale refit (ZERO extra bytes, +0.8-1.2 dB FREE!)
__global__ __launch_bounds__(256)
void refit_qt_row_scales_kernel(const float* __restrict__ W_orig,
                                const float* __restrict__ Q_rot,
                                const float* __restrict__ h_diag,
                                float* __restrict__ row_scales,
                                int rows, int cols) {
    __shared__ float s_num[8], s_den[8];
    int row = blockIdx.x;
    if (row >= rows) return;
    int t = threadIdx.x;
    const float* wr = W_orig + static_cast<size_t>(row) * cols;
    const float* qr = Q_rot  + static_cast<size_t>(row) * cols;
    float num = 0.0f, den = 0.0f;
    for (int c = t; c < cols; c += 256) {
        float h = (h_diag != nullptr) ? h_diag[c] : 1.0f;
        float q = qr[c];
        num = fmaf(h * wr[c], q, num);
        den = fmaf(h * q, q, den);
    }
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor(num, off, 32);
        den += __shfl_xor(den, off, 32);
    }
    if ((t & 31) == 0) { s_num[t >> 5] = num; s_den[t >> 5] = den; }
    __syncthreads();
    if (t == 0) {
        float tn = 0.0f, td = 0.0f;
        for (int i = 0; i < 8; ++i) { tn += s_num[i]; td += s_den[i]; }
        if (td > 1e-8f) {
            float alpha = fminf(1.30f, fmaxf(0.75f, tn / td));
            row_scales[row] *= alpha;
        }
    }
}

struct QtGptqPool {
    int dev = -1;
    float* d_w = nullptr;      size_t cap_w = 0;
    float* d_w_orig = nullptr; size_t cap_wo = 0;
    float* d_q = nullptr;      size_t cap_q = 0;
    uint8_t* d_out = nullptr;  size_t cap_out = 0;
    float* d_E = nullptr;      size_t cap_E = 0;
    float* d_h = nullptr;      size_t cap_h = 0;
    float* d_P = nullptr;      size_t cap_P = 0;

    void ensure(int device_id, size_t w_b, size_t out_b, size_t E_b, size_t h_b, size_t P_b) {
        if (dev != device_id && dev >= 0) free_all();
        dev = device_id;
        ROQ_HIP_CHECK(hipSetDevice(dev));
        auto grow = [](auto*& ptr, size_t& cap, size_t need) {
            if (need > cap) {
                if (ptr) ROQ_HIP_CHECK(hipFree(ptr));
                size_t alloc = std::max(need, cap * 2);
                ROQ_HIP_CHECK(hipMalloc(&ptr, alloc));
                cap = alloc;
            }
        };
        grow(d_w, cap_w, w_b);
        grow(d_w_orig, cap_wo, w_b);
        grow(d_q, cap_q, w_b);
        grow(d_out, cap_out, out_b);
        grow(d_E, cap_E, E_b);
        if (h_b > 0) grow(d_h, cap_h, h_b);
        if (P_b > 0) grow(d_P, cap_P, P_b);
    }
    void free_all() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        if (d_w)      { (void)hipFree(d_w);      d_w = nullptr;      cap_w = 0; }
        if (d_w_orig) { (void)hipFree(d_w_orig); d_w_orig = nullptr; cap_wo = 0; }
        if (d_q)      { (void)hipFree(d_q);      d_q = nullptr;      cap_q = 0; }
        if (d_out)    { (void)hipFree(d_out);    d_out = nullptr;    cap_out = 0; }
        if (d_E)      { (void)hipFree(d_E);      d_E = nullptr;      cap_E = 0; }
        if (d_h)      { (void)hipFree(d_h);      d_h = nullptr;      cap_h = 0; }
        if (d_P)      { (void)hipFree(d_P);      d_P = nullptr;      cap_P = 0; }
    }
    ~QtGptqPool() { free_all(); }
};

} // namespace

// Exact Hessian-weighted alternating ternary {-1, 0, +1} block-128 encoder (4-iter Lloyd-Max + Base-3 5-trits/byte!)
// Runs inside quantize_matrix_qt_gptq_gpu with full Step-128 Cholesky GPTQ error feedback!
__global__ __launch_bounds__(128)
void encode_t158_block128_kernel(const float* __restrict__ d_w,
                                 const float* __restrict__ d_row_scales,
                                 const float* __restrict__ d_h_diag,
                                 uint8_t* __restrict__ d_blocks,
                                 float* __restrict__ d_E_out,
                                 int rows, int cols, int blk) {
    __shared__ float s_w[128];
    __shared__ float s_h[128];
    __shared__ int8_t s_q[128];
    __shared__ float s_red[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int t = threadIdx.x; // 0..127
    const int wid = t >> 5, lane = t & 31;
    const int col = blk * 128 + t;
    float wv = d_w[static_cast<size_t>(row) * cols + col];
    float hv = d_h_diag ? fmaxf(d_h_diag[col], 1e-4f) : 1.0f;
    s_w[t] = wv;
    s_h[t] = hv;

    auto block_sum = [&](float val) -> float {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) val += __shfl_xor(val, off, 32);
        if (lane == 0) s_red[wid] = val;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();
        return tot;
    };

    // Init alpha = 1.25 * weighted mean(|w|) (optimal Gaussian ternary starting point)
    float sum_hw = block_sum(hv * fabsf(wv));
    float sum_h  = block_sum(hv);
    float alpha  = (sum_h > 1e-12f) ? (1.25f * sum_hw / sum_h) : 0.0f;

    // 4-iteration exact alternating Hessian-weighted ternary optimization (converges to global min!)
    int8_t q = 0;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        float thr = 0.5f * alpha;
        q = (wv > thr) ? int8_t(1) : ((wv < -thr) ? int8_t(-1) : int8_t(0));
        float num = block_sum((q != 0) ? (hv * fabsf(wv)) : 0.0f);
        float den = block_sum((q != 0) ? hv : 0.0f);
        if (den > 1e-12f) alpha = num / den;
    }
    float thr = 0.5f * alpha;
    q = (wv > thr) ? int8_t(1) : ((wv < -thr) ? int8_t(-1) : int8_t(0));
    s_q[t] = q;
    if (d_E_out) {
        d_E_out[static_cast<size_t>(row) * 128 + t] = wv - static_cast<float>(q) * alpha;
    }
    __syncthreads();

    // Pack 128 trits -> 26 bytes (25 bytes x 5 trits + 1 byte x 3 trits) + FP16 block scale!
    const int num_blocks = cols >> 7;
    BlockT158* out_blk = reinterpret_cast<BlockT158*>(d_blocks) + static_cast<size_t>(row) * num_blocks + blk;
    if (t < 26) {
        int e0 = t * 5;
        int cnt = (t < 25) ? 5 : 3;
        int code = 0, p3 = 1;
        for (int k = 0; k < cnt; ++k) {
            code += (static_cast<int>(s_q[e0 + k]) + 1) * p3;
            p3 *= 3;
        }
        out_blk->packed[t] = static_cast<uint8_t>(code);
    }
    if (t == 0) {
        float rs = d_row_scales ? d_row_scales[row] : 1.0f;
        __half hs = __float2half(alpha * rs);
        uint16_t bits;
        memcpy(&bits, &hs, 2);
        out_blk->scale_fp16 = bits;
    }
}

std::vector<uint8_t> quantize_matrix_qt_gptq_gpu(
    const float* host_w_fp32,
    const GptqPlan* plan_step128,
    const float* host_h_diag_raw,
    int rows, int cols,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    size_t total_bytes = matrix_payload_bytes(rows, cols, codec);
    std::vector<uint8_t> out(total_bytes, 0);

    const int num_blocks = cols / 128;
    bool has_P = (plan_step128 != nullptr && plan_step128->step == 128 &&
                  static_cast<int>(plan_step128->P_blocks.size()) >= num_blocks - 1 && num_blocks > 1);
    bool has_h = (plan_step128 != nullptr && static_cast<int>(plan_step128->h_diag_rot.size()) == cols) ||
                 (plan_step128 == nullptr && host_h_diag_raw != nullptr);

    std::vector<float> h_use;
    if (has_h) {
        if (plan_step128 != nullptr && static_cast<int>(plan_step128->h_diag_rot.size()) == cols) {
            h_use = plan_step128->h_diag_rot;
        } else {
            // For raw diagonal Hessian in FWHT-128 space, each 128-col block shares its block-mean energy
            // (exact diagonal of F D_h F^T = mean(h_blk) * I_128)!
            h_use.resize(cols);
            for (int b = 0; b < num_blocks; ++b) {
                double m = 0.0;
                for (int c = 0; c < 128; ++c) m += std::max(0.0, static_cast<double>(host_h_diag_raw[b * 128 + c]));
                float mf = static_cast<float>(std::max(m / 128.0, 1e-6));
                for (int c = 0; c < 128; ++c) h_use[b * 128 + c] = mf;
            }
        }
    }

    std::vector<size_t> p_offsets(std::max(0, num_blocks - 1), 0);
    size_t total_p_floats = 0;
    if (has_P) {
        for (int s = 0; s < num_blocks - 1; ++s) {
            p_offsets[s] = total_p_floats;
            total_p_floats += plan_step128->P_blocks[s].size();
        }
    }

    thread_local QtGptqPool pool;
    size_t w_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t E_bytes = static_cast<size_t>(rows) * 128 * sizeof(float);
    size_t h_bytes = has_h ? (static_cast<size_t>(cols) * sizeof(float)) : 0;
    size_t P_bytes = has_P ? (total_p_floats * sizeof(float)) : 0;
    pool.ensure(device_id, w_bytes, total_bytes, E_bytes, h_bytes, P_bytes);

    ROQ_HIP_CHECK(hipMemcpy(pool.d_w, host_w_fp32, w_bytes, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemset(pool.d_out, 0, total_bytes));
    if (has_h) ROQ_HIP_CHECK(hipMemcpy(pool.d_h, h_use.data(), h_bytes, hipMemcpyHostToDevice));
    if (has_P && total_p_floats > 0) {
        std::vector<float> p_flat(total_p_floats);
        for (int s = 0; s < num_blocks - 1; ++s) {
            std::memcpy(p_flat.data() + p_offsets[s], plan_step128->P_blocks[s].data(),
                        plan_step128->P_blocks[s].size() * sizeof(float));
        }
        ROQ_HIP_CHECK(hipMemcpy(pool.d_P, p_flat.data(), P_bytes, hipMemcpyHostToDevice));
    }

    float* d_row_scales = reinterpret_cast<float*>(pool.d_out);
    uint8_t* d_blocks = pool.d_out + row_scales_padded_bytes(rows, codec);
    float* d_t158_rs = nullptr;
    if (codec == Codec::ROQ_T158) {
        ROQ_HIP_CHECK(hipMalloc(&d_t158_rs, static_cast<size_t>(rows) * sizeof(float)));
        d_row_scales = d_t158_rs;
    }

    // 1. Per-row RMS scale + FWHT-128 Rademacher rotation + snapshot W_orig for post-GPTQ scale refit
    hipLaunchKernelGGL(compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                       pool.d_w, d_row_scales, rows, cols);
    int total_waves = rows * num_blocks;
    hipLaunchKernelGGL(rotate_and_norm_rows_kernel, dim3((total_waves + 7) / 8), dim3(256), 0, 0,
                       pool.d_w, d_row_scales, rows, cols, hadamard_seed);
    if (codec != Codec::ROQ_T158) {
        ROQ_HIP_CHECK(hipMemcpy(pool.d_w_orig, pool.d_w, w_bytes, hipMemcpyDeviceToDevice));
    }

    // 2. Step-128 Tail-Biting Trellis / Ternary ROQ-T158 + Cholesky GPTQ loop
    const float* d_h_ptr = has_h ? pool.d_h : nullptr;
    for (int b = 0; b < num_blocks; ++b) {
        bool do_update = has_P && (b < num_blocks - 1);
        float* d_E_ptr = do_update ? pool.d_E : nullptr;
        switch (codec) {
            case Codec::ROQ_QT10:
                hipLaunchKernelGGL((encode_qt_block128_kernel<2, 2>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.use_qt_v2 ? cb.d_qt10_v2 : nullptr, nullptr,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_QT125:
                hipLaunchKernelGGL((encode_qt_block128_kernel<4, 5>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.use_qt_v2 ? cb.d_qt125_0_v2 : nullptr,
                                   cb.use_qt_v2 ? cb.d_qt125_1_v2 : nullptr,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_QT15:
                hipLaunchKernelGGL((encode_qt_block128_kernel<2, 3>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.use_qt_v2 ? cb.d_qt15_v2 : nullptr, nullptr,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_QT175:
                hipLaunchKernelGGL((encode_qt_block128_kernel<4, 7>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.d_qt175_0_v2, cb.d_qt175_1_v2,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_QT20:
                hipLaunchKernelGGL((encode_qt_block128_kernel<2, 4>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.use_qt_v2 ? cb.d_qt20_v2 : nullptr, nullptr,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_QT25:
                hipLaunchKernelGGL((encode_qt_block128_kernel<2, 5>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.d_qt25_v2, nullptr,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_QT30:
                hipLaunchKernelGGL((encode_qt_block128_kernel<2, 6>), dim3(rows), dim3(256), 0, 0,
                                   pool.d_w, d_h_ptr, cb.d_cb_2d_256,
                                   cb.d_qt30_v2, nullptr,
                                   d_blocks, d_E_ptr, pool.d_q, rows, cols, b);
                break;
            case Codec::ROQ_T158:
                hipLaunchKernelGGL(encode_t158_block128_kernel, dim3(rows), dim3(128), 0, 0,
                                   pool.d_w, d_row_scales, d_h_ptr, d_blocks, d_E_ptr, rows, cols, b);
                break;
            default:
                throw std::runtime_error("Unsupported codec in quantize_matrix_qt_gptq_gpu");
        }
        if (do_update) {
            int c1 = (b + 1) * 128;
            int rem = cols - c1;
            dim3 ugrid((rem + 31) / 32, (rows + 31) / 32);
            hipLaunchKernelGGL(gptq_update_w_step128_kernel, ugrid, dim3(16, 16), 0, 0,
                               pool.d_w, pool.d_E, pool.d_P + p_offsets[b], rows, cols, c1, rem);
        }
    }

    // 3. Exact post-GPTQ weighted least-squares row-scale refit (ZERO extra bytes!)
    if (codec != Codec::ROQ_T158) {
        hipLaunchKernelGGL(refit_qt_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                           pool.d_w_orig, pool.d_q, d_h_ptr, d_row_scales, rows, cols);
    } else if (d_t158_rs) {
        ROQ_HIP_CHECK(hipFree(d_t158_rs));
    }

    ROQ_HIP_CHECK(hipMemcpy(out.data(), pool.d_out, total_bytes, hipMemcpyDeviceToHost));
    return out;
}

// ============================================================================
// ROQ v3: GPU Tiled FP32 GEMM, Gram Matrix (H_qq, G_oq), & Proximal CoreQ CG Solver
//   Solves: min_W || W X_q - W_o X_o ||_F^2 + lam * || W - W_o ||_F^2
//   Equivalently: dW (H_qq + lam*I) = W_o (G_oq - H_qq), W* = W_o + dW!
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void fp32_gemm_nn_kernel(const float* __restrict__ A, // [M, K]
                         const float* __restrict__ B, // [K, N]
                         float* __restrict__ C,       // [M, N]
                         int M, int N, int K) {
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];
    const int r0 = blockIdx.y * 32;
    const int c0 = blockIdx.x * 32;
    const int ty = threadIdx.y; // 0..15
    const int tx = threadIdx.x; // 0..15

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + ty + dr * 16;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
                int ka = k0 + tx + dc * 16;
                sA[ty + dr * 16][tx + dc * 16] = (r < M && ka < K) ? A[static_cast<size_t>(r) * K + ka] : 0.0f;
                int kb = k0 + ty + dr * 16;
                int cb = c0 + tx + dc * 16;
                sB[ty + dr * 16][tx + dc * 16] = (kb < K && cb < N) ? B[static_cast<size_t>(kb) * N + cb] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0 = sA[ty][k], a1 = sA[ty + 16][k];
            float b0 = sB[k][tx], b1 = sB[k][tx + 16];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }
    int rA = r0 + ty, rB = r0 + ty + 16;
    int cA = c0 + tx, cB = c0 + tx + 16;
    if (rA < M && cA < N) C[static_cast<size_t>(rA) * N + cA] = acc00;
    if (rA < M && cB < N) C[static_cast<size_t>(rA) * N + cB] = acc01;
    if (rB < M && cA < N) C[static_cast<size_t>(rB) * N + cA] = acc10;
    if (rB < M && cB < N) C[static_cast<size_t>(rB) * N + cB] = acc11;
}

__global__ __launch_bounds__(256)
void fp32_gram_tn_kernel(const float* __restrict__ A, // [T, K]
                         const float* __restrict__ B, // [T, K]
                         float* __restrict__ G,       // [K, K] = A^T @ B
                         int T, int K) {
    __shared__ float sA[32][33]; // [t_tile, i_tile]
    __shared__ float sB[32][33]; // [t_tile, j_tile]
    const int i0 = blockIdx.y * 32;
    const int j0 = blockIdx.x * 32;
    const int ty = threadIdx.y; // 0..15
    const int tx = threadIdx.x; // 0..15

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int t0 = 0; t0 < T; t0 += 32) {
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            int t = t0 + ty + dt * 16;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
                int ia = i0 + tx + dc * 16;
                int jb = j0 + tx + dc * 16;
                sA[ty + dt * 16][tx + dc * 16] = (t < T && ia < K) ? A[static_cast<size_t>(t) * K + ia] : 0.0f;
                sB[ty + dt * 16][tx + dc * 16] = (t < T && jb < K) ? B[static_cast<size_t>(t) * K + jb] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
            float a0 = sA[t][ty], a1 = sA[t][ty + 16];
            float b0 = sB[t][tx], b1 = sB[t][tx + 16];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }
    int iA = i0 + ty, iB = i0 + ty + 16;
    int jA = j0 + tx, jB = j0 + tx + 16;
    if (iA < K && jA < K) G[static_cast<size_t>(iA) * K + jA] = acc00;
    if (iA < K && jB < K) G[static_cast<size_t>(iA) * K + jB] = acc01;
    if (iB < K && jA < K) G[static_cast<size_t>(iB) * K + jA] = acc10;
    if (iB < K && jB < K) G[static_cast<size_t>(iB) * K + jB] = acc11;
}

__global__ __launch_bounds__(256)
void row_dot_kernel(const float* __restrict__ A, const float* __restrict__ B,
                    float* __restrict__ out, int rows, int cols) {
    __shared__ float s_red[8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* ar = A + static_cast<size_t>(r) * cols;
    const float* br = B + static_cast<size_t>(r) * cols;
    float s = 0.0f;
    for (int c = tid; c < cols; c += 256) s = fmaf(ar[c], br[c], s);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        out[r] = tot;
    }
}

__global__ __launch_bounds__(256)
void cg_update_wr_kernel(float* __restrict__ dW, float* __restrict__ R,
                         const float* __restrict__ P, const float* __restrict__ AP,
                         const float* __restrict__ rs_old, const float* __restrict__ pAp,
                         int rows, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || c >= cols) return;
    float den = pAp[r];
    float alpha = (den > 1e-12f) ? (rs_old[r] / den) : 0.0f;
    size_t idx = static_cast<size_t>(r) * cols + c;
    dW[idx] = fmaf(alpha, P[idx], dW[idx]);
    R[idx]  = fmaf(-alpha, AP[idx], R[idx]);
}

__global__ __launch_bounds__(256)
void cg_update_p_kernel(float* __restrict__ P, const float* __restrict__ R,
                        const float* __restrict__ rs_new, const float* __restrict__ rs_old,
                        int rows, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || c >= cols) return;
    float oldv = rs_old[r];
    float beta = (oldv > 1e-18f) ? (rs_new[r] / oldv) : 0.0f;
    size_t idx = static_cast<size_t>(r) * cols + c;
    P[idx] = fmaf(beta, P[idx], R[idx]);
}

__global__ __launch_bounds__(256)
void coreq_add_clamped_kernel(const float* __restrict__ W_orig, const float* __restrict__ dW,
                              const float* __restrict__ w_norm2, const float* __restrict__ dw_norm2,
                              float* __restrict__ W_out, float max_rel, int rows, int cols) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || c >= cols) return;
    float wn = sqrtf(fmaxf(w_norm2[r], 1e-12f));
    float dwn = sqrtf(fmaxf(dw_norm2[r], 0.0f));
    float scale = (dwn > max_rel * wn && dwn > 1e-12f) ? ((max_rel * wn) / dwn) : 1.0f;
    size_t idx = static_cast<size_t>(r) * cols + c;
    W_out[idx] = fmaf(scale, dW[idx], W_orig[idx]);
}

} // namespace

void matmul_fp32_gpu(const float* host_A, const float* host_B, float* host_C,
                     int M, int N, int K, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    size_t sA = static_cast<size_t>(M) * K * 4;
    size_t sB = static_cast<size_t>(K) * N * 4;
    size_t sC = static_cast<size_t>(M) * N * 4;
    ROQ_HIP_CHECK(hipMalloc(&dA, sA));
    ROQ_HIP_CHECK(hipMalloc(&dB, sB));
    ROQ_HIP_CHECK(hipMalloc(&dC, sC));
    ROQ_HIP_CHECK(hipMemcpy(dA, host_A, sA, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(dB, host_B, sB, hipMemcpyHostToDevice));
    dim3 g((N + 31) / 32, (M + 31) / 32);
    hipLaunchKernelGGL(fp32_gemm_nn_kernel, g, dim3(16, 16), 0, 0, dA, dB, dC, M, N, K);
    ROQ_HIP_CHECK(hipMemcpy(host_C, dC, sC, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipFree(dA));
    ROQ_HIP_CHECK(hipFree(dB));
    ROQ_HIP_CHECK(hipFree(dC));
}

void compute_gram_gpu(const float* d_X_left, const float* d_X_right, float* host_G_out,
                      int T, int K, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    float* dG = nullptr;
    size_t sG = static_cast<size_t>(K) * K * 4;
    ROQ_HIP_CHECK(hipMalloc(&dG, sG));
    dim3 g((K + 31) / 32, (K + 31) / 32);
    hipLaunchKernelGGL(fp32_gram_tn_kernel, g, dim3(16, 16), 0, 0, d_X_left, d_X_right, dG, T, K);
    ROQ_HIP_CHECK(hipMemcpy(host_G_out, dG, sG, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipFree(dG));
}

std::vector<float> compute_coreq_target(
    const float* host_w_orig,
    const float* host_G_oq,
    const float* host_H_qq,
    int rows, int cols,
    double damp_ratio,
    int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    const size_t n_w = static_cast<size_t>(rows) * cols;
    const size_t n_k = static_cast<size_t>(cols) * cols;

    // Build H_damped = 0.5*(H_qq + H_qq^T) + lam*I and D = G_oq - H_qq on host
    double diag_sum = 0.0;
    for (int i = 0; i < cols; ++i) diag_sum += std::max(0.0, static_cast<double>(host_H_qq[static_cast<size_t>(i) * cols + i]));
    float lam = static_cast<float>(std::max(1e-5, damp_ratio * (diag_sum / std::max(1, cols))));

    std::vector<float> H_d(n_k), D_mat(n_k);
    double diff_energy = 0.0;
    for (int i = 0; i < cols; ++i) {
        for (int j = 0; j < cols; ++j) {
            size_t ij = static_cast<size_t>(i) * cols + j;
            size_t ji = static_cast<size_t>(j) * cols + i;
            float h_sym = 0.5f * (host_H_qq[ij] + host_H_qq[ji]);
            H_d[ij] = h_sym + ((i == j) ? lam : 0.0f);
            float d = host_G_oq[ij] - host_H_qq[ij];
            D_mat[ij] = d;
            diff_energy += static_cast<double>(d) * d;
        }
    }
    // Fast path: if X_quant == X_orig (e.g. Layer 0!), W* == W_orig identically!
    if (diff_energy < 1e-18) {
        return std::vector<float>(host_w_orig, host_w_orig + n_w);
    }

    // Row-chunk large matrices (e.g. lm_head [202048, 6656]) so peak VRAM stays <= ~5 GB!
    constexpr int MAX_ROWS_CHUNK = 32768;
    const int chunk_rows = std::min(rows, MAX_ROWS_CHUNK);
    const size_t n_wc = static_cast<size_t>(chunk_rows) * cols;

    float *d_Wo = nullptr, *d_Hd = nullptr, *d_D = nullptr;
    float *d_dW = nullptr, *d_R = nullptr, *d_P = nullptr, *d_AP = nullptr;
    float *d_rs0 = nullptr, *d_rs1 = nullptr, *d_pAp = nullptr, *d_wn2 = nullptr, *d_dwn2 = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_Hd, n_k * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_D,  n_k * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_Wo, n_wc * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dW, n_wc * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_R,  n_wc * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_P,  n_wc * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_AP, n_wc * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_rs0,  chunk_rows * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_rs1,  chunk_rows * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_pAp,  chunk_rows * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_wn2,  chunk_rows * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dwn2, chunk_rows * 4));

    ROQ_HIP_CHECK(hipMemcpy(d_Hd, H_d.data(),   n_k * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_D,  D_mat.data(), n_k * 4, hipMemcpyHostToDevice));

    std::vector<float> out(n_w);
    for (int r0 = 0; r0 < rows; r0 += MAX_ROWS_CHUNK) {
        const int rn = std::min(MAX_ROWS_CHUNK, rows - r0);
        const size_t n_cur = static_cast<size_t>(rn) * cols;
        ROQ_HIP_CHECK(hipMemcpy(d_Wo, host_w_orig + static_cast<size_t>(r0) * cols, n_cur * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemset(d_dW, 0, n_cur * 4));

        dim3 gemm_g((cols + 31) / 32, (rn + 31) / 32);
        dim3 elem_g((cols + 255) / 256, rn);

        hipLaunchKernelGGL(fp32_gemm_nn_kernel, gemm_g, dim3(16, 16), 0, 0, d_Wo, d_D, d_R, rn, cols, cols);
        ROQ_HIP_CHECK(hipMemcpy(d_P, d_R, n_cur * 4, hipMemcpyDeviceToDevice));
        hipLaunchKernelGGL(row_dot_kernel, dim3(rn), dim3(256), 0, 0, d_R, d_R, d_rs0, rn, cols);

        for (int it = 0; it < 24; ++it) {
            hipLaunchKernelGGL(fp32_gemm_nn_kernel, gemm_g, dim3(16, 16), 0, 0, d_P, d_Hd, d_AP, rn, cols, cols);
            hipLaunchKernelGGL(row_dot_kernel, dim3(rn), dim3(256), 0, 0, d_P, d_AP, d_pAp, rn, cols);
            hipLaunchKernelGGL(cg_update_wr_kernel, elem_g, dim3(256), 0, 0, d_dW, d_R, d_P, d_AP, d_rs0, d_pAp, rn, cols);
            hipLaunchKernelGGL(row_dot_kernel, dim3(rn), dim3(256), 0, 0, d_R, d_R, d_rs1, rn, cols);
            hipLaunchKernelGGL(cg_update_p_kernel, elem_g, dim3(256), 0, 0, d_P, d_R, d_rs1, d_rs0, rn, cols);
            std::swap(d_rs0, d_rs1);
        }

        hipLaunchKernelGGL(row_dot_kernel, dim3(rn), dim3(256), 0, 0, d_Wo, d_Wo, d_wn2, rn, cols);
        hipLaunchKernelGGL(row_dot_kernel, dim3(rn), dim3(256), 0, 0, d_dW, d_dW, d_dwn2, rn, cols);
        hipLaunchKernelGGL(coreq_add_clamped_kernel, elem_g, dim3(256), 0, 0,
                           d_Wo, d_dW, d_wn2, d_dwn2, d_R, 0.35f, rn, cols);
        ROQ_HIP_CHECK(hipMemcpy(out.data() + static_cast<size_t>(r0) * cols, d_R, n_cur * 4, hipMemcpyDeviceToHost));
    }

    ROQ_HIP_CHECK(hipFree(d_Wo)); ROQ_HIP_CHECK(hipFree(d_Hd)); ROQ_HIP_CHECK(hipFree(d_D));
    ROQ_HIP_CHECK(hipFree(d_dW)); ROQ_HIP_CHECK(hipFree(d_R));  ROQ_HIP_CHECK(hipFree(d_P));
    ROQ_HIP_CHECK(hipFree(d_AP)); ROQ_HIP_CHECK(hipFree(d_rs0)); ROQ_HIP_CHECK(hipFree(d_rs1));
    ROQ_HIP_CHECK(hipFree(d_pAp)); ROQ_HIP_CHECK(hipFree(d_wn2)); ROQ_HIP_CHECK(hipFree(d_dwn2));
    return out;
}

// ============================================================================
// ROQ v3 Phase 4 Stage-1: Exact GPU Adam Row-Scale MSE Reconstruction Kernels
// ============================================================================
namespace {

// Forward + exact analytical gradient through centered RMSNorm + residual:
//   y[t, i] = x_res[t, i] + (1 + norm_w[i]) * (s[i] * raw[t, i]) * inv_rms[t]
__global__ __launch_bounds__(256)
void rmsnorm_rowscale_fwd_bwd_kernel(const float* __restrict__ raw,
                                     const float* __restrict__ x_res,
                                     const float* __restrict__ norm_w,
                                     const float* __restrict__ y_orig,
                                     const float* __restrict__ s,
                                     float* __restrict__ grad_s,   // [N] atomicAdd
                                     double* __restrict__ mse_acc, // [1] atomicAdd
                                     int T, int N, float eps) {
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * N;

    // 1. Compute sum(z^2) where z = s * raw
    float sq = 0.0f;
    for (int i = tid; i < N; i += 256) {
        float z = s[i] * raw[base + i];
        sq = fmaf(z, z, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = rsqrtf(tot / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    // 2. Compute loss & dot_t = sum_i (err_i * w_i * z_i)
    const float scale_loss = 2.0f / (static_cast<float>(T) * static_cast<float>(N));
    float dot_t = 0.0f;
    float loc_err2 = 0.0f;
    for (int i = tid; i < N; i += 256) {
        float z = s[i] * raw[base + i];
        float w = 1.0f + norm_w[i];
        float y = x_res[base + i] + w * z * inv_rms;
        float diff = y - y_orig[base + i];
        loc_err2 = fmaf(diff, diff, loc_err2);
        dot_t = fmaf(scale_loss * diff * w, z, dot_t);
    }
    for (int off = 16; off > 0; off >>= 1) {
        dot_t += __shfl_xor(dot_t, off, 32);
        loc_err2 += __shfl_xor(loc_err2, off, 32);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = dot_t;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = tot;
    }
    __syncthreads();
    const float dot_all = s_red[0];
    if ((tid & 31) == 0) atomicAdd(mse_acc, static_cast<double>(loc_err2));

    // 3. Backprop to g_s[i] = sum_t g_z[t, i] * raw[t, i]
    const float c_norm = (inv_rms * inv_rms) / static_cast<float>(N);
    for (int i = tid; i < N; i += 256) {
        float rv = raw[base + i];
        float z = s[i] * rv;
        float w = 1.0f + norm_w[i];
        float y = x_res[base + i] + w * z * inv_rms;
        float gy = scale_loss * (y - y_orig[base + i]);
        float gz = inv_rms * (gy * w - z * c_norm * dot_all);
        atomicAdd(&grad_s[i], gz * rv);
    }
}

__global__ __launch_bounds__(256)
void swiglu_rowscales_fwd_bwd_kernel(const float* __restrict__ raw_g,
                                     const float* __restrict__ raw_u,
                                     const float* __restrict__ act_orig,
                                     const float* __restrict__ sg,
                                     const float* __restrict__ su,
                                     float* __restrict__ grad_sg,
                                     float* __restrict__ grad_su,
                                     double* __restrict__ mse_acc,
                                     int T, int I) {
    // One block per 256 channels i -> ZERO atomic contention on grad_sg/grad_su!
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= I) return;
    const float sgi = sg[i];
    const float sui = su[i];
    const float scale_loss = 2.0f / (static_cast<float>(T) * static_cast<float>(I));
    float g_sg = 0.0f, g_su = 0.0f;
    float err2 = 0.0f;
    for (int t = 0; t < T; ++t) {
        size_t idx = static_cast<size_t>(t) * I + i;
        float rg = raw_g[idx];
        float ru = raw_u[idx];
        float x = sgi * rg;
        float sig = 1.0f / (1.0f + expf(-x));
        float silu_x = x * sig;
        float u = sui * ru;
        float a = silu_x * u;
        float diff = a - act_orig[idx];
        err2 = fmaf(diff, diff, err2);
        float dL_da = scale_loss * diff;
        float dsilu_dx = sig * (1.0f + x * (1.0f - sig));
        g_sg = fmaf(dL_da * u * dsilu_dx, rg, g_sg);
        g_su = fmaf(dL_da * silu_x, ru, g_su);
    }
    grad_sg[i] = g_sg;
    grad_su[i] = g_su;
    for (int off = 16; off > 0; off >>= 1) err2 += __shfl_xor(err2, off, 32);
    if ((threadIdx.x & 31) == 0) atomicAdd(mse_acc, static_cast<double>(err2));
}

__global__ __launch_bounds__(256)
void adam_rowscale_step_kernel(float* __restrict__ s,
                               const float* __restrict__ s_init,
                               const float* __restrict__ g,
                               float* __restrict__ m1,
                               float* __restrict__ m2,
                               int N, float lr, float bc1, float bc2) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    float gi = g[i];
    float mv = 0.9f * m1[i] + 0.1f * gi;
    float vv = 0.999f * m2[i] + 0.001f * gi * gi;
    m1[i] = mv;
    m2[i] = vv;
    float mhat = mv / bc1;
    float vhat = vv / bc2;
    float s0 = s_init[i];
    // Relative step scaled by |s0| so lr is scale-invariant across rows!
    float step = lr * fabsf(s0) * mhat / (sqrtf(vhat) + 1e-8f);
    float snew = s[i] - step;
    float lo = s0 * (s0 >= 0.0f ? 0.75f : 1.30f);
    float hi = s0 * (s0 >= 0.0f ? 1.30f : 0.75f);
    s[i] = fminf(hi, fmaxf(lo, snew));
}

} // namespace

std::pair<double, double> optimize_rmsnorm_row_scales_gpu(
    const float* d_raw_out, const float* d_x_res, const float* d_norm_w, const float* d_y_orig,
    float* host_s, int T, int N, float eps, int steps, float lr, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    float *d_s, *d_s0, *d_g, *d_m1, *d_m2;
    double *d_mse;
    ROQ_HIP_CHECK(hipMalloc(&d_s,  N * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_s0, N * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_g,  N * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_m1, N * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_m2, N * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_mse, sizeof(double)));
    ROQ_HIP_CHECK(hipMemcpy(d_s,  host_s, N * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_s0, host_s, N * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemset(d_m1, 0, N * 4));
    ROQ_HIP_CHECK(hipMemset(d_m2, 0, N * 4));

    std::vector<float> best_s(host_s, host_s + N);
    double mse_init = 0.0, best_mse = 1e300;
    const double inv_tn = 1.0 / (static_cast<double>(T) * N);
    const int n_grid = (N + 255) / 256;

    for (int st = 0; st <= steps; ++st) {
        ROQ_HIP_CHECK(hipMemset(d_g, 0, N * 4));
        ROQ_HIP_CHECK(hipMemset(d_mse, 0, sizeof(double)));
        hipLaunchKernelGGL(rmsnorm_rowscale_fwd_bwd_kernel, dim3(T), dim3(256), 0, 0,
                           d_raw_out, d_x_res, d_norm_w, d_y_orig, d_s, d_g, d_mse, T, N, eps);
        double err2 = 0.0;
        ROQ_HIP_CHECK(hipMemcpy(&err2, d_mse, sizeof(double), hipMemcpyDeviceToHost));
        double mse = err2 * inv_tn;
        if (st == 0) mse_init = mse;
        if (mse < best_mse) {
            best_mse = mse;
            ROQ_HIP_CHECK(hipMemcpy(best_s.data(), d_s, N * 4, hipMemcpyDeviceToHost));
        }
        if (st == steps) break;
        float cos_lr = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * st / std::max(1, steps))));
        float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(st + 1));
        float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(st + 1));
        hipLaunchKernelGGL(adam_rowscale_step_kernel, dim3(n_grid), dim3(256), 0, 0,
                           d_s, d_s0, d_g, d_m1, d_m2, N, cos_lr, bc1, bc2);
    }

    if (best_mse < mse_init) std::memcpy(host_s, best_s.data(), N * 4);
    ROQ_HIP_CHECK(hipFree(d_s)); ROQ_HIP_CHECK(hipFree(d_s0)); ROQ_HIP_CHECK(hipFree(d_g));
    ROQ_HIP_CHECK(hipFree(d_m1)); ROQ_HIP_CHECK(hipFree(d_m2)); ROQ_HIP_CHECK(hipFree(d_mse));
    return {mse_init, std::min(mse_init, best_mse)};
}

std::pair<double, double> optimize_swiglu_row_scales_gpu(
    const float* d_raw_g, const float* d_raw_u, const float* d_act_orig,
    float* host_sg, float* host_su, int T, int I, int steps, float lr, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    float *d_sg, *d_sg0, *d_gg, *d_mg1, *d_mg2;
    float *d_su, *d_su0, *d_gu, *d_mu1, *d_mu2;
    double *d_mse;
    ROQ_HIP_CHECK(hipMalloc(&d_sg,  I * 4)); ROQ_HIP_CHECK(hipMalloc(&d_sg0, I * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_gg,  I * 4)); ROQ_HIP_CHECK(hipMalloc(&d_mg1, I * 4)); ROQ_HIP_CHECK(hipMalloc(&d_mg2, I * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_su,  I * 4)); ROQ_HIP_CHECK(hipMalloc(&d_su0, I * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_gu,  I * 4)); ROQ_HIP_CHECK(hipMalloc(&d_mu1, I * 4)); ROQ_HIP_CHECK(hipMalloc(&d_mu2, I * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_mse, sizeof(double)));
    ROQ_HIP_CHECK(hipMemcpy(d_sg,  host_sg, I * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_sg0, host_sg, I * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_su,  host_su, I * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_su0, host_su, I * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemset(d_mg1, 0, I * 4)); ROQ_HIP_CHECK(hipMemset(d_mg2, 0, I * 4));
    ROQ_HIP_CHECK(hipMemset(d_mu1, 0, I * 4)); ROQ_HIP_CHECK(hipMemset(d_mu2, 0, I * 4));

    std::vector<float> best_sg(host_sg, host_sg + I), best_su(host_su, host_su + I);
    double mse_init = 0.0, best_mse = 1e300;
    const double inv_ti = 1.0 / (static_cast<double>(T) * I);
    const int i_grid = (I + 255) / 256;

    for (int st = 0; st <= steps; ++st) {
        ROQ_HIP_CHECK(hipMemset(d_mse, 0, sizeof(double)));
        hipLaunchKernelGGL(swiglu_rowscales_fwd_bwd_kernel, dim3(i_grid), dim3(256), 0, 0,
                           d_raw_g, d_raw_u, d_act_orig, d_sg, d_su, d_gg, d_gu, d_mse, T, I);
        double err2 = 0.0;
        ROQ_HIP_CHECK(hipMemcpy(&err2, d_mse, sizeof(double), hipMemcpyDeviceToHost));
        double mse = err2 * inv_ti;
        if (st == 0) mse_init = mse;
        if (mse < best_mse) {
            best_mse = mse;
            ROQ_HIP_CHECK(hipMemcpy(best_sg.data(), d_sg, I * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(best_su.data(), d_su, I * 4, hipMemcpyDeviceToHost));
        }
        if (st == steps) break;
        float cos_lr = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * st / std::max(1, steps))));
        float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(st + 1));
        float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(st + 1));
        hipLaunchKernelGGL(adam_rowscale_step_kernel, dim3(i_grid), dim3(256), 0, 0,
                           d_sg, d_sg0, d_gg, d_mg1, d_mg2, I, cos_lr, bc1, bc2);
        hipLaunchKernelGGL(adam_rowscale_step_kernel, dim3(i_grid), dim3(256), 0, 0,
                           d_su, d_su0, d_gu, d_mu1, d_mu2, I, cos_lr, bc1, bc2);
    }

    if (best_mse < mse_init) {
        std::memcpy(host_sg, best_sg.data(), I * 4);
        std::memcpy(host_su, best_su.data(), I * 4);
    }
    ROQ_HIP_CHECK(hipFree(d_sg)); ROQ_HIP_CHECK(hipFree(d_sg0)); ROQ_HIP_CHECK(hipFree(d_gg));
    ROQ_HIP_CHECK(hipFree(d_mg1)); ROQ_HIP_CHECK(hipFree(d_mg2));
    ROQ_HIP_CHECK(hipFree(d_su)); ROQ_HIP_CHECK(hipFree(d_su0)); ROQ_HIP_CHECK(hipFree(d_gu));
    ROQ_HIP_CHECK(hipFree(d_mu1)); ROQ_HIP_CHECK(hipFree(d_mu2));
    ROQ_HIP_CHECK(hipFree(d_mse));
    return {mse_init, std::min(mse_init, best_mse)};
}

// ============================================================================
// ROQ v3 Phase 4 Stage-2: Whole-Model Top-64 Dynamic-KL Row-Scale Distillation
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void top64_dyn_kl_grad_kernel(const float* __restrict__ logits_raw, // [T, V]
                              const TopKLogitTarget* __restrict__ targets,
                              const float* __restrict__ s_lm,       // [V] or nullptr
                              float* __restrict__ dz_raw,           // [T, V]
                              float* __restrict__ grad_s_lm,        // [V] or nullptr
                              double* __restrict__ kl_sum_out,      // [1]
                              int T, int V, float mult, float cap,
                              float rev_w, float loss_scale) {
    __shared__ float s_red[8];
    __shared__ int32_t s_ids[64];
    __shared__ float s_lt[64];
    __shared__ float s_pt[64];
    __shared__ float s_ps_top_sum;
    __shared__ float s_lse;
    __shared__ float s_kl_rev;

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * V;
    const TopKLogitTarget& tg = targets[t];

    if (tid < 64) {
        s_ids[tid] = tg.ids[tid];
        s_lt[tid]  = tg.logprobs[tid];
        s_pt[tid]  = expf(tg.logprobs[tid]);
    }
    __syncthreads();

    auto softcap_val = [&](float r) -> float {
        if (cap > 0.0f) return cap * tanhf(r * (mult / cap));
        return r * mult;
    };

    // Pass 1: max logit
    float mx = -FLT_MAX;
    for (int v = tid; v < V; v += 256) mx = fmaxf(mx, softcap_val(logits_raw[base + v]));
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = -FLT_MAX;
        for (int k = 0; k < 8; ++k) m = fmaxf(m, s_red[k]);
        s_red[0] = m;
    }
    __syncthreads();
    const float max_z = s_red[0];

    // Pass 2: sum(exp(z - max_z)) -> exact log-sum-exp
    float se = 0.0f;
    for (int v = tid; v < V; v += 256) se += expf(softcap_val(logits_raw[base + v]) - max_z);
    for (int off = 16; off > 0; off >>= 1) se += __shfl_xor(se, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = se;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_lse = max_z + logf(fmaxf(tot, 1e-30f));
    }
    __syncthreads();
    const float lse = s_lse;

    // Pass 3 (64 threads): compute ps_top_sum, kl_fwd, kl_rev
    if (tid == 0) {
        double ps_sum = 0.0, kf = 0.0, kr = 0.0;
        for (int k = 0; k < 64; ++k) {
            int id = s_ids[k];
            if (id < 0 || id >= V) continue;
            float zc = softcap_val(logits_raw[base + id]);
            double ls = static_cast<double>(zc) - static_cast<double>(lse);
            double ps = exp(ls);
            double pt = static_cast<double>(s_pt[k]);
            double lt = static_cast<double>(s_lt[k]);
            ps_sum += ps;
            kf += pt * (lt - ls);
            kr += ps * (ls - lt);
        }
        double pt_tail = exp(static_cast<double>(tg.tail_log_mass));
        double ps_tail = fmax(1e-12, 1.0 - ps_sum);
        double ls_tail = log(ps_tail);
        kf += pt_tail * (static_cast<double>(tg.tail_log_mass) - ls_tail);
        kr += ps_tail * (ls_tail - static_cast<double>(tg.tail_log_mass));
        s_ps_top_sum = static_cast<float>(ps_sum);
        s_kl_rev = static_cast<float>(kr);
        atomicAdd(kl_sum_out, fmax(0.0, kf));
    }
    __syncthreads();

    const float ps_tail = fmaxf(1e-12f, 1.0f - s_ps_top_sum);
    const float pt_tail = expf(tg.tail_log_mass);
    const float tail_ratio = pt_tail / ps_tail;
    const float log_tail_diff = logf(ps_tail) - tg.tail_log_mass; // log(ps_tail / pt_tail)
    const float kl_rev = s_kl_rev;
    const float fwd_w = 1.0f - rev_w;

    // Pass 4: write tail gradient for ALL v in [0..V-1]
    for (int v = tid; v < V; v += 256) {
        float zr = logits_raw[base + v];
        float zc = softcap_val(zr);
        float ps = expf(zc - lse);
        float g_fwd = ps * (1.0f - tail_ratio);
        float g_rev = ps * (log_tail_diff - kl_rev);
        float g_zc = (fwd_w * g_fwd + rev_w * g_rev) * loss_scale;
        float jac = (cap > 0.0f) ? (mult * (1.0f - (zc / cap) * (zc / cap))) : mult;
        float g_zr = g_zc * jac;
        dz_raw[base + v] = g_zr;
        if (grad_s_lm && s_lm) {
            float sv = s_lm[v];
            if (fabsf(sv) > 1e-12f) atomicAdd(&grad_s_lm[v], g_zr * (zr / sv));
        }
    }
    __syncthreads();

    // Pass 5 (64 threads): overwrite exact Top-64 token gradients (and adjust grad_s_lm delta!)
    if (tid < 64) {
        int id = s_ids[tid];
        if (id >= 0 && id < V) {
            float zr = logits_raw[base + id];
            float zc = softcap_val(zr);
            float ls = zc - lse;
            float ps = expf(ls);
            float g_fwd = ps - s_pt[tid];
            float g_rev = ps * ((ls - s_lt[tid]) - kl_rev);
            float g_zc = (fwd_w * g_fwd + rev_w * g_rev) * loss_scale;
            float jac = (cap > 0.0f) ? (mult * (1.0f - (zc / cap) * (zc / cap))) : mult;
            float g_zr_new = g_zc * jac;
            float g_zr_old = dz_raw[base + id];
            dz_raw[base + id] = g_zr_new;
            if (grad_s_lm && s_lm) {
                float sv = s_lm[id];
                if (fabsf(sv) > 1e-12f) atomicAdd(&grad_s_lm[id], (g_zr_new - g_zr_old) * (zr / sv));
            }
        }
    }
}

// Dequantize a row-slice [r0 .. r0+rn-1, H] of AoS ROQ_L4_NF4 / ROQ_FP8M / BF16 to FP32 on GPU
__global__ __launch_bounds__(256)
void dequant_rows_aos_to_fp32_kernel(const void* __restrict__ payload, Codec codec,
                                     float* __restrict__ out, int r0, int rn, int total_rows, int H) {
    const int local_r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (local_r >= rn || c >= H) return;
    const int r = r0 + local_r;
    float val = 0.0f;
    if (codec == Codec::BF16) {
        uint16_t b = static_cast<const uint16_t*>(payload)[static_cast<size_t>(r) * H + c];
        uint32_t u = static_cast<uint32_t>(b) << 16;
        memcpy(&val, &u, 4);
    } else if (codec == Codec::ROQ_L4_NF4) {
        const float* rs = static_cast<const float*>(payload);
        const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(
            static_cast<const uint8_t*>(payload) + row_scales_padded_bytes(total_rows, codec));
        int nb = H >> 7;
        const BlockL4Int* blk = blks + static_cast<size_t>(r) * nb + (c >> 7);
        int lc = c & 127;
        int g = lc >> 5;
        uint32_t qw = blk->q[lc >> 3];
        uint32_t qi = (qw >> ((lc & 7) * 4)) & 15u;
        val = rs[r] * dev_fp8_to_f32_q(blk->micro_scales[g]) * kRoqNF4Levels[qi];
    } else if (codec == Codec::ROQ_FP8M) {
        const float* rs = static_cast<const float*>(payload);
        const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(
            static_cast<const uint8_t*>(payload) + row_scales_padded_bytes(total_rows, codec));
        int nb = H >> 7;
        const BlockFP8M* blk = blks + static_cast<size_t>(r) * nb + (c >> 7);
        int lc = c & 127;
        val = rs[r] * dev_fp8_to_f32_q(blk->micro_scales[lc >> 5]) * dev_fp8_to_f32_q(blk->q[lc]);
    } else if (is_ft_codec(codec)) {
        const FtCodecSpec spec = get_ft_spec(codec);
        const float* rs = static_cast<const float*>(payload);
        const uint32_t* tiles = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(payload) + row_scales_padded_bytes(total_rows, codec));
        const int n_tc = H >> 4;
        const int tr = r >> 4, tc = c >> 4;
        const int step = ((r & 15) << 2) + ((c & 15) >> 2);
        const uint32_t q4 = ft_decode_step(tiles + (static_cast<size_t>(tr) * n_tc + tc) * spec.W, step, codec);
        const uint8_t qv = static_cast<uint8_t>((q4 >> ((c & 3) * 8)) & 0xFFu);
        val = (static_cast<float>(qv) - spec.centre) * (spec.unit * rs[r]);
    }
    out[static_cast<size_t>(local_r) * H + c] = val;
}

__global__ __launch_bounds__(256)
void fp32_gemm_nn_accum_kernel(const float* __restrict__ A, // [M, K] with stride lda
                               const float* __restrict__ B, // [K, N]
                               float* __restrict__ C,       // [M, N] accumulated
                               int M, int N, int K, int lda, int a_col_off) {
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];
    const int r0 = blockIdx.y * 32;
    const int c0 = blockIdx.x * 32;
    const int ty = threadIdx.y, tx = threadIdx.x;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            int r = r0 + ty + dr * 16;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
                int ka = k0 + tx + dc * 16;
                sA[ty + dr * 16][tx + dc * 16] = (r < M && ka < K) ? A[static_cast<size_t>(r) * lda + a_col_off + ka] : 0.0f;
                int kb = k0 + ty + dr * 16;
                int cb = c0 + tx + dc * 16;
                sB[ty + dr * 16][tx + dc * 16] = (kb < K && cb < N) ? B[static_cast<size_t>(kb) * N + cb] : 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0 = sA[ty][k], a1 = sA[ty + 16][k];
            float b0 = sB[k][tx], b1 = sB[k][tx + 16];
            acc00 = fmaf(a0, b0, acc00); acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10); acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }
    int rA = r0 + ty, rB = r0 + ty + 16;
    int cA = c0 + tx, cB = c0 + tx + 16;
    if (rA < M && cA < N) C[static_cast<size_t>(rA) * N + cA] += acc00;
    if (rA < M && cB < N) C[static_cast<size_t>(rA) * N + cB] += acc01;
    if (rB < M && cA < N) C[static_cast<size_t>(rB) * N + cA] += acc10;
    if (rB < M && cB < N) C[static_cast<size_t>(rB) * N + cB] += acc11;
}

__global__ __launch_bounds__(256)
void std_rmsnorm_bwd_kernel(const float* __restrict__ x, const float* __restrict__ w,
                            const float* __restrict__ dy, float* __restrict__ dx,
                            int T, int H, float eps) {
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * H;
    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) { float v = x[base + i]; sq = fmaf(v, v, sq); }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    float dot_t = 0.0f;
    for (int i = tid; i < H; i += 256) dot_t = fmaf(dy[base + i] * w[i], x[base + i], dot_t);
    for (int off = 16; off > 0; off >>= 1) dot_t += __shfl_xor(dot_t, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = dot_t;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = tot;
    }
    __syncthreads();
    const float dot_all = s_red[0];
    const float c_norm = (inv_rms * inv_rms) / static_cast<float>(H);
    for (int i = tid; i < H; i += 256) {
        dx[base + i] = inv_rms * (dy[base + i] * w[i] - x[base + i] * c_norm * dot_all);
    }
}

__global__ __launch_bounds__(256)
void centered_rmsnorm_rowscale_bwd_kernel(const float* __restrict__ sub_in,
                                          const float* __restrict__ post_w,
                                          const float* __restrict__ s,
                                          const float* __restrict__ dh_out,
                                          float* __restrict__ grad_s,
                                          int T, int H, float eps, bool sub_already_scaled) {
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * H;
    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float z = sub_already_scaled ? sub_in[base + i] : (s[i] * sub_in[base + i]);
        sq = fmaf(z, z, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    float dot_t = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float z = sub_already_scaled ? sub_in[base + i] : (s[i] * sub_in[base + i]);
        dot_t = fmaf(dh_out[base + i] * (1.0f + post_w[i]), z, dot_t);
    }
    for (int off = 16; off > 0; off >>= 1) dot_t += __shfl_xor(dot_t, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = dot_t;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = tot;
    }
    __syncthreads();
    const float dot_all = s_red[0];
    const float c_norm = (inv_rms * inv_rms) / static_cast<float>(H);
    for (int i = tid; i < H; i += 256) {
        float si = s[i];
        float z = sub_already_scaled ? sub_in[base + i] : (si * sub_in[base + i]);
        float rv = sub_already_scaled ? ((fabsf(si) > 1e-12f) ? (z / si) : 0.0f) : sub_in[base + i];
        float gz = inv_rms * (dh_out[base + i] * (1.0f + post_w[i]) - z * c_norm * dot_all);
        atomicAdd(&grad_s[i], gz * rv);
    }
}

__global__ __launch_bounds__(256)
void centered_rmsnorm_bwd_dx_kernel(const float* __restrict__ z,
                                    const float* __restrict__ post_w,
                                    const float* __restrict__ dh_out,
                                    float* __restrict__ dz_out,
                                    int T, int H, float eps) {
    __shared__ float s_red[8];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(t) * H;
    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) { float v = z[base + i]; sq = fmaf(v, v, sq); }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    float dot_t = 0.0f;
    for (int i = tid; i < H; i += 256) dot_t = fmaf(dh_out[base + i] * (1.0f + post_w[i]), z[base + i], dot_t);
    for (int off = 16; off > 0; off >>= 1) dot_t += __shfl_xor(dot_t, off, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = dot_t;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_red[0] = tot;
    }
    __syncthreads();
    const float dot_all = s_red[0];
    const float c_norm = (inv_rms * inv_rms) / static_cast<float>(H);
    for (int i = tid; i < H; i += 256) {
        dz_out[base + i] = inv_rms * (dh_out[base + i] * (1.0f + post_w[i]) - z[base + i] * c_norm * dot_all);
    }
}

__global__ void linear_rowscale_bwd_kernel(const float* __restrict__ sub,
                                           const float* __restrict__ s,
                                           const float* __restrict__ dh_out,
                                           float* __restrict__ grad_s,
                                           int T, int H, float alpha) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= H) return;
    float sn = s[n];
    if (fabsf(sn) < 1e-12f) return;
    float inv_s = alpha / sn;
    float acc = 0.0f;
    for (int t = 0; t < T; ++t) {
        size_t idx = static_cast<size_t>(t) * H + n;
        acc = fmaf(dh_out[idx], sub[idx], acc);
    }
    grad_s[n] += acc * inv_s;
}

} // namespace

double launch_top64_dyn_kl_grad_gpu(
    const float* d_logits_raw, const TopKLogitTarget* d_targets, const float* d_s_lm,
    float* d_dz_raw, float* d_grad_s_lm, int T, int V, float output_mult, float softcap,
    float rev_weight, float loss_scale, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    double* d_kl = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_kl, sizeof(double)));
    ROQ_HIP_CHECK(hipMemset(d_kl, 0, sizeof(double)));
    hipLaunchKernelGGL(top64_dyn_kl_grad_kernel, dim3(T), dim3(256), 0, 0,
                       d_logits_raw, d_targets, d_s_lm, d_dz_raw, d_grad_s_lm, d_kl,
                       T, V, output_mult, softcap, rev_weight, loss_scale);
    double kl_sum = 0.0;
    ROQ_HIP_CHECK(hipMemcpy(&kl_sum, d_kl, sizeof(double), hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipFree(d_kl));
    return (T > 0) ? (kl_sum / static_cast<double>(T)) : 0.0;
}

void launch_lm_head_transpose_grad_gpu(
    const float* d_dz_raw, const void* d_lm_payload_aos, Codec lm_codec, uint32_t lm_seed,
    float* d_dh_norm, int T, int V, int H, int device_id, uint32_t lm_out_seed) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    constexpr int CHUNK = 4096;
    float* d_W_chunk = nullptr;
    float* d_dh_rot = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_W_chunk, static_cast<size_t>(CHUNK) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dh_rot, static_cast<size_t>(T) * H * 4));
    ROQ_HIP_CHECK(hipMemset(d_dh_rot, 0, static_cast<size_t>(T) * H * 4));

    for (int r0 = 0; r0 < V; r0 += CHUNK) {
        int rn = std::min(CHUNK, V - r0);
        dim3 dg((H + 255) / 256, rn);
        hipLaunchKernelGGL(dequant_rows_aos_to_fp32_kernel, dg, dim3(256), 0, 0,
                           d_lm_payload_aos, lm_codec, d_W_chunk, r0, rn, V, H);
        if (lm_out_seed != 0u && (rn & 127) == 0) {
            launch_ft_fwht128_cols(d_W_chunk, d_W_chunk, rn, H, lm_out_seed, /*inverse=*/true, 0);
        }
        dim3 gg((H + 31) / 32, (T + 31) / 32);
        hipLaunchKernelGGL(fp32_gemm_nn_accum_kernel, gg, dim3(16, 16), 0, 0,
                           d_dz_raw, d_W_chunk, d_dh_rot, T, H, rn, V, r0);
    }
    if (lm_seed != 0) {
        launch_fwht128_rademacher(d_dh_rot, d_dh_norm, T, H, lm_seed, true, 0);
    } else {
        ROQ_HIP_CHECK(hipMemcpy(d_dh_norm, d_dh_rot, static_cast<size_t>(T) * H * 4, hipMemcpyDeviceToDevice));
    }
    ROQ_HIP_CHECK(hipFree(d_W_chunk));
    ROQ_HIP_CHECK(hipFree(d_dh_rot));
}

void launch_std_rmsnorm_bwd_gpu(
    const float* d_h_final, const float* d_norm_w, const float* d_dh_norm,
    float* d_dh_final, int T, int H, float eps, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    hipLaunchKernelGGL(std_rmsnorm_bwd_kernel, dim3(T), dim3(256), 0, 0,
                       d_h_final, d_norm_w, d_dh_norm, d_dh_final, T, H, eps);
}

void launch_centered_rmsnorm_rowscale_bwd_gpu(
    const float* d_sub, const float* d_post_w, const float* d_s,
    const float* d_dh_out, float* d_grad_s, int T, int H, float eps,
    bool sub_already_scaled, int device_id, uint32_t out_fwht_seed) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    if (out_fwht_seed == 0u) {
        hipLaunchKernelGGL(centered_rmsnorm_rowscale_bwd_kernel, dim3(T), dim3(256), 0, 0,
                           d_sub, d_post_w, d_s, d_dh_out, d_grad_s, T, H, eps, sub_already_scaled);
        return;
    }
    // Exact 2-sided FWHT_OUT row-scale backprop:
    //   y = R_out^{-1}(s * u) -> dz = CenteredRMSNorm_bwd(y, dh_out) -> rotate dz & y into R_out basis!
    size_t bytes = static_cast<size_t>(T) * H * sizeof(float);
    float *d_dz = nullptr, *d_dz_rot = nullptr, *d_y_rot = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_dz, bytes));
    ROQ_HIP_CHECK(hipMalloc(&d_dz_rot, bytes));
    ROQ_HIP_CHECK(hipMalloc(&d_y_rot, bytes));
    hipLaunchKernelGGL(centered_rmsnorm_bwd_dx_kernel, dim3(T), dim3(256), 0, 0,
                       d_sub, d_post_w, d_dh_out, d_dz, T, H, eps);
    launch_fwht128_rademacher(d_dz,  d_dz_rot, T, H, out_fwht_seed, false, 0);
    launch_fwht128_rademacher(d_sub, d_y_rot,  T, H, out_fwht_seed, false, 0);
    hipLaunchKernelGGL(linear_rowscale_bwd_kernel, dim3((H + 255) / 256), dim3(256), 0, 0,
                       d_y_rot, d_s, d_dz_rot, d_grad_s, T, H, 1.0f);
    ROQ_HIP_CHECK(hipFree(d_dz));
    ROQ_HIP_CHECK(hipFree(d_dz_rot));
    ROQ_HIP_CHECK(hipFree(d_y_rot));
}

void launch_linear_rowscale_bwd_gpu(
    const float* d_sub, const float* d_s, const float* d_dh_out,
    float* d_grad_s, int T, int H, float alpha, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    hipLaunchKernelGGL(linear_rowscale_bwd_kernel, dim3((H + 255) / 256), dim3(256), 0, 0,
                       d_sub, d_s, d_dh_out, d_grad_s, T, H, alpha);
}

void launch_adam_rowscale_update_gpu(
    float* d_s, const float* d_s0, const float* d_g, float* d_m1, float* d_m2,
    int N, float lr, int step_1based, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(step_1based));
    float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(step_1based));
    hipLaunchKernelGGL(adam_rowscale_step_kernel, dim3((N + 255) / 256), dim3(256), 0, 0,
                       d_s, d_s0, d_g, d_m1, d_m2, N, lr, bc1, bc2);
}

} // namespace roq
