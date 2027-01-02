// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/kernels.h"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace roq {

namespace {

using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
using i32x8_t = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int32_t ft_sudot4_u8_i8(uint32_t q_u8, int32_t a_i8, int32_t acc) {
#if defined(__gfx1201__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(false, static_cast<int32_t>(q_u8), true, a_i8, acc, false);
#else
    int32_t s = acc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t wv = static_cast<int32_t>((q_u8 >> (i * 8)) & 0xFFu);
        int32_t av = static_cast<int8_t>((a_i8 >> (i * 8)) & 0xFF);
        s += wv * av;
    }
    return s;
#endif
}

__device__ __forceinline__ void wave32_fwht128_ft(float v[4], int lane) {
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

__device__ __forceinline__ float ft_round_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ float ft_dequant_dot(int32_t acc, float x_sum, float x_scale,
                                                float row_scale, float centre, float unit) {
    float diff = fmaf(-centre, x_sum, static_cast<float>(acc));
    float uxs  = unit * x_scale;
#if defined(__gfx1201__) || defined(__GFX12__)
    // Prevent -ffast-math from reassociating (row_scale * (unit * x_scale)) when unit is constexpr vs runtime!
    asm("" : "+v"(diff), "+v"(uxs));
    float sc = row_scale * uxs;
    asm("" : "+v"(sc));
    return diff * sc;
#else
    return diff * (row_scale * uxs);
#endif
}

__device__ __forceinline__ float ft_apply_epilogue(float val, float silu_scale) {
    if (silu_scale == 0.0f) return val;
    if (silu_scale < 0.0f) {
        // Negative sentinel encodes exact Mistral-5 soft-tanh BF16-rounded clamped_relu2
        if (val <= 0.0f) return 0.0f;
        float safe_cs = fmaxf(-silu_scale, 1e-6f);
        float c = ft_round_bf16(safe_cs * tanhf(fminf(val / safe_cs, 15.0f)));
        return ft_round_bf16(c * c);
    }
    float sig = 1.0f / (1.0f + __expf(-val));
    return val * sig * silu_scale;
}

// ============================================================================
// Per-device reusable scratch buffers for A8 dynamic activation quantization
// (32 MB upfront -> never re-allocates mid-TP2 P2P or HIP Graph capture!)
// ============================================================================
struct FtActScratch {
    int8_t*  d_x_i8        = nullptr;
    float*   d_x_scale     = nullptr;
    float*   d_x_sum       = nullptr;
    int32_t* d_split_i32   = nullptr; // Multi-block Split-K partials [max_kblocks * max_N]
    // Reusable Grouped-WMMA MoE prefill scratch (never aliases d_x_i8!)
    int8_t*  d_moe_x_i8    = nullptr;
    float*   d_moe_x_scale = nullptr;
    float*   d_moe_x_sum   = nullptr;
    float*   d_moe_gu      = nullptr;
    int32_t* d_moe_meta    = nullptr;
    size_t   cap_elems     = 0;
    size_t   cap_rows      = 0;
    size_t   cap_split     = 0;
    size_t   cap_moe_i8    = 0;
    size_t   cap_moe_rows  = 0;
    size_t   cap_moe_gu    = 0;
    size_t   cap_moe_meta  = 0;
    uint64_t gen           = 0;
};

static std::mutex g_ft_scratch_mtx[8];
static FtActScratch g_ft_scratch[8];

FtActScratch& get_ft_act_scratch(int dev, size_t need_elems, size_t need_rows, size_t need_split = 0) {
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(g_ft_scratch_mtx[dev]);
    auto& sc = g_ft_scratch[dev];
    if (need_elems > sc.cap_elems) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_x_i8) (void)hipFree(sc.d_x_i8);
        size_t alloc_e = std::max<size_t>(need_elems, sc.cap_elems * 2);
        alloc_e = std::max<size_t>(alloc_e, 64ull * 1024ull * 1024ull);
        ROQ_HIP_CHECK(hipMalloc(&sc.d_x_i8, alloc_e));
        sc.cap_elems = alloc_e;
        ++sc.gen;
    }
    if (need_rows > sc.cap_rows) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_x_scale) (void)hipFree(sc.d_x_scale);
        if (sc.d_x_sum)   (void)hipFree(sc.d_x_sum);
        size_t alloc_r = std::max<size_t>(need_rows, sc.cap_rows * 2);
        alloc_r = std::max<size_t>(alloc_r, 8192);
        ROQ_HIP_CHECK(hipMalloc(&sc.d_x_scale, alloc_r * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_x_sum,   alloc_r * sizeof(float)));
        sc.cap_rows = alloc_r;
        ++sc.gen;
    }
    if (need_split > sc.cap_split || sc.d_split_i32 == nullptr) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_split_i32) (void)hipFree(sc.d_split_i32);
        size_t alloc_s = std::max<size_t>(need_split, sc.cap_split * 2);
        alloc_s = std::max<size_t>(alloc_s, 4ull * 1024ull * 1024ull); // 16 MB upfront -> HIP Graph safe (M=16 Split-K!)
        ROQ_HIP_CHECK(hipMalloc(&sc.d_split_i32, alloc_s * sizeof(int32_t)));
        sc.cap_split = alloc_s;
        ++sc.gen;
    }
    return sc;
}

FtActScratch& get_ft_moe_grouped_scratch(int dev, size_t need_i8, size_t need_rows,
                                         size_t need_gu, size_t need_meta) {
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(g_ft_scratch_mtx[dev]);
    auto& sc = g_ft_scratch[dev];
    if (need_i8 > sc.cap_moe_i8) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_moe_x_i8) (void)hipFree(sc.d_moe_x_i8);
        size_t a = std::max<size_t>(need_i8, std::max<size_t>(sc.cap_moe_i8 * 2, 32ull * 1024ull * 1024ull));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_moe_x_i8, a));
        sc.cap_moe_i8 = a;
    }
    if (need_rows > sc.cap_moe_rows) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_moe_x_scale) (void)hipFree(sc.d_moe_x_scale);
        if (sc.d_moe_x_sum)   (void)hipFree(sc.d_moe_x_sum);
        size_t a = std::max<size_t>(need_rows, std::max<size_t>(sc.cap_moe_rows * 2, 32768));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_moe_x_scale, a * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_moe_x_sum,   a * sizeof(float)));
        sc.cap_moe_rows = a;
    }
    if (need_gu > sc.cap_moe_gu) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_moe_gu) (void)hipFree(sc.d_moe_gu);
        // Allocate full 32M-float chunk ceiling upfront so hipFree never fires mid-TP2 P2P!
        size_t a = std::max<size_t>(need_gu, std::max<size_t>(sc.cap_moe_gu * 2, 32ull * 1024ull * 1024ull));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_moe_gu, a * sizeof(float)));
        sc.cap_moe_gu = a;
    }
    if (need_meta > sc.cap_moe_meta) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (sc.d_moe_meta) (void)hipFree(sc.d_moe_meta);
        size_t a = std::max<size_t>(need_meta, std::max<size_t>(sc.cap_moe_meta * 2, 65536));
        ROQ_HIP_CHECK(hipMalloc(&sc.d_moe_meta, a * sizeof(int32_t)));
        sc.cap_moe_meta = a;
    }
    return sc;
}

// ============================================================================
// 1. Fused A8 Dynamic Activation Quantizer (+ optional inline FWHT-128)
//    Pure per-token INT8 (x_i8, x_scale, x_sum) -> enables pure INT32 inner loops
//    in BOTH GEMV (v_dot4_i32_iu8) AND WMMA (383 TOPS INT8 tensor cores)!
// ============================================================================
template <bool X_IS_FP16>
__global__ __launch_bounds__(256)
void ft_quantize_act_i8_kernel(const void* __restrict__ x_ptr,
                               int8_t* __restrict__ x_i8,
                               float* __restrict__ x_scale,
                               float* __restrict__ x_sum,
                               int M, int K, uint32_t in_fwht_seed) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_max[8];
    __shared__ int32_t s_sum[8];

    auto load4 = [&](int col) -> float4 {
        if constexpr (X_IS_FP16) {
            const __half* xp = reinterpret_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * K + col;
            uint64_t pk = *reinterpret_cast<const uint64_t*>(xp);
            __half h[4];
            memcpy(h, &pk, 8);
            return make_float4(__half2float(h[0]), __half2float(h[1]),
                               __half2float(h[2]), __half2float(h[3]));
        } else {
            const float* xp = reinterpret_cast<const float*>(x_ptr) + static_cast<size_t>(m) * K + col;
            return *reinterpret_cast<const float4*>(xp);
        }
    };

    float local_max = 0.0f;
    if (in_fwht_seed != 0u) {
        const int n_blk = K >> 7;
        for (int b = wid; b < n_blk; b += 8) {
            const int col = (b << 7) + (lane << 2);
            float4 ld = load4(col);
            const uint32_t lb = static_cast<uint32_t>(lane << 2);
            float v[4] = {
                ld.x * rademacher_sign(in_fwht_seed, lb + 0u),
                ld.y * rademacher_sign(in_fwht_seed, lb + 1u),
                ld.z * rademacher_sign(in_fwht_seed, lb + 2u),
                ld.w * rademacher_sign(in_fwht_seed, lb + 3u)
            };
            wave32_fwht128_ft(v, lane);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                               fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    } else {
        for (int col = tid << 2; col < K; col += blockDim.x << 2) {
            float4 ld = load4(col);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(ld.x), fabsf(ld.y)),
                                               fmaxf(fabsf(ld.z), fabsf(ld.w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_max[w]);
        s_max[0] = fmaxf(mx, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    const float sc = amax * (1.0f / 127.0f);

    int32_t local_sum = 0;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(x_i8 + static_cast<size_t>(m) * K);

    auto quant4_pack = [&](float v0, float v1, float v2, float v3) -> uint32_t {
        int32_t q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
        int32_t q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
        int32_t q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
        int32_t q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
        local_sum += (q0 + q1 + q2 + q3);
        return (static_cast<uint32_t>(q0 & 0xFF)) |
               (static_cast<uint32_t>(q1 & 0xFF) << 8) |
               (static_cast<uint32_t>(q2 & 0xFF) << 16) |
               (static_cast<uint32_t>(q3 & 0xFF) << 24);
    };

    if (in_fwht_seed != 0u) {
        const int n_blk = K >> 7;
        for (int b = wid; b < n_blk; b += 8) {
            const int col = (b << 7) + (lane << 2);
            float4 ld = load4(col);
            const uint32_t lb = static_cast<uint32_t>(lane << 2);
            float v[4] = {
                ld.x * rademacher_sign(in_fwht_seed, lb + 0u),
                ld.y * rademacher_sign(in_fwht_seed, lb + 1u),
                ld.z * rademacher_sign(in_fwht_seed, lb + 2u),
                ld.w * rademacher_sign(in_fwht_seed, lb + 3u)
            };
            wave32_fwht128_ft(v, lane);
            out_u32[col >> 2] = quant4_pack(v[0], v[1], v[2], v[3]);
        }
    } else {
        for (int col = tid << 2; col < K; col += blockDim.x << 2) {
            float4 ld = load4(col);
            out_u32[col >> 2] = quant4_pack(ld.x, ld.y, ld.z, ld.w);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor(local_sum, off, 32);
    }
    if (lane == 0) s_sum[wid] = local_sum;
    __syncthreads();
    if (tid == 0) {
        int32_t tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        x_scale[m] = sc;
        x_sum[m]   = static_cast<float>(tot);
    }
}

// ============================================================================
// 1b. Ultra-Fast Single-Pass Register-Resident A8 Quantizer (Grid(M), Block(512) = 16 waves)
//     For M <= 64 && K <= 16384: 1 global load, 1 FWHT-128, 16 waves parallel -> ~2 us!
// ============================================================================
template <bool X_IS_FP16>
__global__ __launch_bounds__(512)
void ft_quantize_act_i8_m1_kernel(const void* __restrict__ x_ptr,
                                  int8_t* __restrict__ x_i8,
                                  float* __restrict__ x_scale,
                                  float* __restrict__ x_sum,
                                  int K, uint32_t in_fwht_seed) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..15
    const int lane = tid & 31;

    __shared__ float s_max[16];
    __shared__ int32_t s_sum[16];

    auto load4 = [&](int col) -> float4 {
        if constexpr (X_IS_FP16) {
            const __half* xp = reinterpret_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * K + col;
            uint64_t pk = *reinterpret_cast<const uint64_t*>(xp);
            __half h[4];
            memcpy(h, &pk, 8);
            return make_float4(__half2float(h[0]), __half2float(h[1]),
                               __half2float(h[2]), __half2float(h[3]));
        } else {
            const float* xp = reinterpret_cast<const float*>(x_ptr) + static_cast<size_t>(m) * K + col;
            return *reinterpret_cast<const float4*>(xp);
        }
    };

    const int n_blk = K >> 7; // <= 128 -> <= 8 iters across 16 waves
    float reg[8][4];
    int cols[8];
    int n_it = 0;
    float local_max = 0.0f;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    for (int b = wid; b < n_blk; b += 16) {
        const int col = (b << 7) + (lane << 2);
        float4 ld = load4(col);
        float v[4] = {ld.x, ld.y, ld.z, ld.w};
        if (in_fwht_seed != 0u) {
            v[0] *= rademacher_sign(in_fwht_seed, lb + 0u);
            v[1] *= rademacher_sign(in_fwht_seed, lb + 1u);
            v[2] *= rademacher_sign(in_fwht_seed, lb + 2u);
            v[3] *= rademacher_sign(in_fwht_seed, lb + 3u);
            wave32_fwht128_ft(v, lane);
        }
        reg[n_it][0] = v[0]; reg[n_it][1] = v[1]; reg[n_it][2] = v[2]; reg[n_it][3] = v[3];
        cols[n_it] = col;
        ++n_it;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                           fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 16) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        if (lane == 0) s_max[0] = fmaxf(mx, 1e-8f);
    }
    __syncthreads();

    const float amax = s_max[0];
    const float inv_s = 127.0f / amax;
    const float sc = amax * (1.0f / 127.0f);

    int32_t local_sum = 0;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(x_i8 + static_cast<size_t>(m) * K);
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
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor(local_sum, off, 32);
    }
    if (lane == 0) s_sum[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        int32_t tot = (lane < 16) ? s_sum[lane] : 0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) {
            x_scale[m] = sc;
            x_sum[m]   = static_cast<float>(tot);
        }
    }
}

// ============================================================================
// 2. Zero-Memset, Zero-Atomic Intra-Block Split-K Coalesced-Shfl Decode GEMV
//    - 1..2 coalesced 128B warp loads per 16x16 tile + register-only __shfl decode!
//    - KSPLIT = 1 (256t), 2 (512t), or 4 (1024t) reduces in LDS -> ZERO hipMemsetAsync, ZERO atomicAdd!
//    - Supports arbitrary y_stride for zero-copy fused QKVG / GateUp writes!
// ============================================================================
template <Codec C, int MT, int KSPLIT>
__global__ __launch_bounds__(256 * KSPLIT)
void roq_ft_gemv_intra_kernel(const int8_t* __restrict__ x_i8,
                              const float* __restrict__ x_scale,
                              const float* __restrict__ x_sum,
                              const void* __restrict__ w_payload,
                              float* __restrict__ y,
                              int M, int N, int K, int y_stride,
                              bool accumulate, uint32_t out_fwht_seed,
                              float silu_scale) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;       // 0 .. 8*KSPLIT - 1
    const int tr_loc = wid & 7;        // 0..7 -> tile-row within 128-row block
    const int ks_id  = wid >> 3;       // 0..KSPLIT-1
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;

    const int step0 = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int block_n = blockIdx.x * 128;
    const int tr      = blockIdx.x * 8 + tr_loc;
    const int row     = tr * 16 + r_loc;
    const int m0      = blockIdx.y * MT;

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const int n_tc = K >> 4;
    const size_t k_u32 = static_cast<size_t>(K >> 2);
    const int tc_start = (n_tc * ks_id) / KSPLIT;
    const int tc_end   = (n_tc * (ks_id + 1)) / KSPLIT;

    int32_t acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0;

    if (tr * 16 < N) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        const int32_t* x_u32 = reinterpret_cast<const int32_t*>(x_i8);

        int tc = tc_start;
        for (; tc + 3 < tc_end; tc += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t x_off0 = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int m = m0 + t;
                if (m < M) {
                    const int32_t* xm = x_u32 + static_cast<size_t>(m) * k_u32 + x_off0;
                    acc[t] = ft_sudot4_u8_i8(q0[0], xm[0],  acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q1[0], xm[1],  acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q0[1], xm[4],  acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q1[1], xm[5],  acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q0[2], xm[8],  acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q1[2], xm[9],  acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q0[3], xm[12], acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q1[3], xm[13], acc[t]);
                }
            }
        }
        for (; tc < tc_end; ++tc) {
            const uint32_t* tile = tile_row + static_cast<size_t>(tc) * W;
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile, plan, lane, q0, q1);
            const size_t x_off = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int m = m0 + t;
                if (m < M) {
                    const int32_t* xm = x_u32 + static_cast<size_t>(m) * k_u32 + x_off;
                    acc[t] = ft_sudot4_u8_i8(q0, xm[0], acc[t]);
                    acc[t] = ft_sudot4_u8_i8(q1, xm[1], acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        acc[t] += __shfl_xor(acc[t], 16, 32);
    }

    __shared__ union {
        int32_t kred[KSPLIT][MT][128];
        float   out[MT][128];
    } smem;

    if constexpr (KSPLIT > 1) {
        if (k_half == 0) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                smem.kred[ks_id][t][tr_loc * 16 + r_loc] = acc[t];
            }
        }
        __syncthreads();
        if (ks_id == 0 && k_half == 0) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                int32_t tot = acc[t];
                #pragma unroll
                for (int k = 1; k < KSPLIT; ++k) tot += smem.kred[k][t][tr_loc * 16 + r_loc];
                acc[t] = tot;
            }
        }
        if (out_fwht_seed != 0u && block_n + 128 <= N) __syncthreads();
    }

    const float rs_raw = (row < N) ? row_scales[row] : 0.0f;

    if (out_fwht_seed == 0u || block_n + 128 > N) {
        if (ks_id == 0 && k_half == 0 && row < N) {
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int m = m0 + t;
                if (m < M) {
                    float val = ft_dequant_dot(acc[t], x_sum[m], x_scale[m], rs_raw, spec.centre, spec.unit);
                    val = ft_apply_epilogue(val, silu_scale);
                    float* dst = y + static_cast<size_t>(m) * y_stride + row;
                    if (accumulate) *dst += val;
                    else            *dst  = val;
                }
            }
        }
        return;
    }

    if (ks_id == 0 && k_half == 0) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int m = m0 + t;
            float val = 0.0f;
            if (m < M) {
                val = ft_dequant_dot(acc[t], x_sum[m], x_scale[m], rs_raw, spec.centre, spec.unit);
            }
            smem.out[t][tr_loc * 16 + r_loc] = val;
        }
    }
    __syncthreads();

    if (wid < MT) {
        const int m = m0 + wid;
        if (m < M) {
            const int lb = lane << 2;
            float v[4] = {
                smem.out[wid][lb + 0], smem.out[wid][lb + 1],
                smem.out[wid][lb + 2], smem.out[wid][lb + 3]
            };
            wave32_fwht128_ft(v, lane);
            float* dst = y + static_cast<size_t>(m) * y_stride + block_n + lb;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float val = v[i] * rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
                val = ft_apply_epilogue(val, silu_scale);
                if (accumulate) dst[i] += val;
                else            dst[i]  = val;
            }
        }
    }
}

// ============================================================================
// 2a-fast. Multi-Block Split-K Decode GEMV (M=1, small N <= 6144 -> saturates ALL 64 R9700 CUs!)
//   Stage 1: Grid(gx, KBLOCKS), Block(256) — zero LDS, zero __syncthreads(), 2x unrolled decode!
//   Stage 2: Grid(gx), Block(32) — 1 Wave32 per 128 rows, zero LDS, zero __syncthreads(),
//            register-only wave32_fwht128_ft + float4 output!
// ============================================================================
template <Codec C>
__global__ __launch_bounds__(256)
void roq_ft_gemv_splitk_s1_m1_kernel(const int8_t* __restrict__ x_i8,
                                     const void* __restrict__ w_payload,
                                     int32_t* __restrict__ split_i32,
                                     int N, int K, int kblocks) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;   // 0..7
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int kb     = blockIdx.y;

    const int step0 = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int tr  = blockIdx.x * 8 + wid;
    const int row = tr * 16 + r_loc;
    if (tr * 16 >= N) return;

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const int n_tc = K >> 4;
    const int tc_start = (n_tc * kb) / kblocks;
    const int tc_end   = (n_tc * (kb + 1)) / kblocks;

    const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
    const int32_t* x_u32 = reinterpret_cast<const int32_t*>(x_i8);

    int32_t acc = 0;
    int tc = tc_start;
    for (; tc + 3 < tc_end; tc += 4) {
        uint32_t q0[4], q1[4];
        ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
        const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
        acc = ft_sudot4_u8_i8(q0[0], x_u32[xo + 0],  acc);
        acc = ft_sudot4_u8_i8(q1[0], x_u32[xo + 1],  acc);
        acc = ft_sudot4_u8_i8(q0[1], x_u32[xo + 4],  acc);
        acc = ft_sudot4_u8_i8(q1[1], x_u32[xo + 5],  acc);
        acc = ft_sudot4_u8_i8(q0[2], x_u32[xo + 8],  acc);
        acc = ft_sudot4_u8_i8(q1[2], x_u32[xo + 9],  acc);
        acc = ft_sudot4_u8_i8(q0[3], x_u32[xo + 12], acc);
        acc = ft_sudot4_u8_i8(q1[3], x_u32[xo + 13], acc);
    }
    for (; tc < tc_end; ++tc) {
        const uint32_t* tile = tile_row + static_cast<size_t>(tc) * W;
        uint32_t q0, q1;
        ft_decode_pair_shfl<C>(tile, plan, lane, q0, q1);
        const size_t x_off = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
        acc = ft_sudot4_u8_i8(q0, x_u32[x_off + 0], acc);
        acc = ft_sudot4_u8_i8(q1, x_u32[x_off + 1], acc);
    }
    acc += __shfl_xor(acc, 16, 32);
    if (k_half == 0 && row < N) {
        split_i32[static_cast<size_t>(kb) * N + row] = acc;
    }
}

__global__ __launch_bounds__(32)
void roq_ft_gemv_splitk_s2_m1_kernel(const int32_t* __restrict__ split_i32,
                                     const float* __restrict__ row_scales,
                                     const float* __restrict__ x_scale,
                                     const float* __restrict__ x_sum,
                                     float* __restrict__ y,
                                     int N, int kblocks,
                                     float centre, float unit,
                                     bool accumulate, uint32_t out_fwht_seed,
                                     float silu_scale) {
    const int block_n = blockIdx.x * 128;
    const int lane    = threadIdx.x; // 0..31
    const int lb      = lane << 2;
    const int col     = block_n + lb;
    const float xsc   = x_scale[0];
    const float xsm   = x_sum[0];

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (col + 4 <= N && (N & 3) == 0) {
        int4 tot = make_int4(0, 0, 0, 0);
        for (int kb = 0; kb < kblocks; ++kb) {
            int4 p = *reinterpret_cast<const int4*>(split_i32 + static_cast<size_t>(kb) * N + col);
            tot.x += p.x; tot.y += p.y; tot.z += p.z; tot.w += p.w;
        }
        float4 rs = *reinterpret_cast<const float4*>(row_scales + col);
        v[0] = ft_dequant_dot(tot.x, xsm, xsc, rs.x, centre, unit);
        v[1] = ft_dequant_dot(tot.y, xsm, xsc, rs.y, centre, unit);
        v[2] = ft_dequant_dot(tot.z, xsm, xsc, rs.z, centre, unit);
        v[3] = ft_dequant_dot(tot.w, xsm, xsc, rs.w, centre, unit);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = col + i;
            if (r < N) {
                int32_t tot = 0;
                for (int kb = 0; kb < kblocks; ++kb) tot += split_i32[static_cast<size_t>(kb) * N + r];
                v[i] = ft_dequant_dot(tot, xsm, xsc, row_scales[r], centre, unit);
            }
        }
    }
    if (out_fwht_seed != 0u && block_n + 128 <= N) {
        wave32_fwht128_ft(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
        }
    }
    if (col + 4 <= N && !accumulate && silu_scale == 0.0f) {
        *reinterpret_cast<float4*>(y + col) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        float* dst = y + col;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (col + i < N) {
                float val = ft_apply_epilogue(v[i], silu_scale);
                if (accumulate) dst[i] += val;
                else            dst[i]  = val;
            }
        }
    }
}

// Fused Stage-2 Split-K Reduce + out_fwht128 + [post_norm] + res_add + next_norm + [d_norm_out] + next INT8 quant!
// Coalesced int4 split_i32 loads + float4 row_scales + MAX_IT template (MAX_IT=1 for H==2048 -> ~30 VGPRs!)
template <int MAX_IT>
__global__ __launch_bounds__(512)
void roq_ft_splitk_s2_postnorm_nextnorm_quant_m1_kernel(const int32_t* __restrict__ split_i32,
                                                        const float* __restrict__ row_scales,
                                                        const float* x_scale,
                                                        const float* x_sum,
                                                        int H, int kblocks,
                                                        float centre, float unit,
                                                        uint32_t out_fwht_seed,
                                                        float* __restrict__ d_res,
                                                        const float* __restrict__ d_post_w,
                                                        const float* __restrict__ d_next_w,
                                                        float* __restrict__ d_norm_out,
                                                        int8_t* __restrict__ next_x_i8,
                                                        float* next_x_scale,
                                                        float* next_x_sum,
                                                        float eps, uint32_t next_in_fwht_seed) {
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_blk = H >> 7;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    const float xs_u = x_scale[0] * unit;
    const float xsm  = centre * x_sum[0];

    __shared__ float   s_buf[16];
    __shared__ float   s_inv_p;
    __shared__ float   s_inv_n;
    __shared__ float   s_amax;
    __shared__ int32_t s_sum[16];

    float sub[MAX_IT][4];
    int cols[MAX_IT];
    int n_it = 0;
    float s_sum2 = 0.0f;

    for (int b = wid; b < n_blk; b += 16) {
        const int col = (b << 7) + (lane << 2);
        int4 tot = make_int4(0, 0, 0, 0);
        for (int kb = 0; kb < kblocks; ++kb) {
            int4 p = *reinterpret_cast<const int4*>(split_i32 + static_cast<size_t>(kb) * H + col);
            tot.x += p.x; tot.y += p.y; tot.z += p.z; tot.w += p.w;
        }
        float4 rs = *reinterpret_cast<const float4*>(row_scales + col);
        float v[4] = {
            (static_cast<float>(tot.x) - xsm) * (rs.x * xs_u),
            (static_cast<float>(tot.y) - xsm) * (rs.y * xs_u),
            (static_cast<float>(tot.z) - xsm) * (rs.z * xs_u),
            (static_cast<float>(tot.w) - xsm) * (rs.w * xs_u)
        };
        if (out_fwht_seed != 0u) {
            wave32_fwht128_ft(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(out_fwht_seed, lb + static_cast<uint32_t>(i));
        }
        sub[n_it][0] = v[0]; sub[n_it][1] = v[1]; sub[n_it][2] = v[2]; sub[n_it][3] = v[3];
        cols[n_it] = col;
        ++n_it;
        if (d_post_w) s_sum2 += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    }

    float inv_p = 1.0f;
    if (d_post_w) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s_sum2 += __shfl_xor(s_sum2, off, 32);
        if (lane == 0) s_buf[wid] = s_sum2;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_buf[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
            if (lane == 0) s_inv_p = rsqrtf(tot / static_cast<float>(H) + eps);
        }
        __syncthreads();
        inv_p = s_inv_p;
    }

    float r_sum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_IT; ++i) {
        if (i >= n_it) break;
        float4 r4 = *reinterpret_cast<const float4*>(d_res + cols[i]);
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
        *reinterpret_cast<float4*>(d_res + cols[i]) = make_float4(sub[i][0], sub[i][1], sub[i][2], sub[i][3]);
        r_sum2 += sub[i][0] * sub[i][0] + sub[i][1] * sub[i][1] +
                  sub[i][2] * sub[i][2] + sub[i][3] * sub[i][3];
    }
    if (!d_next_w) return;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) r_sum2 += __shfl_xor(r_sum2, off, 32);
    if (lane == 0) s_buf[wid] = r_sum2;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 16) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) s_inv_n = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv_n = s_inv_n;
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_IT; ++i) {
        if (i >= n_it) break;
        float4 nw4 = *reinterpret_cast<const float4*>(d_next_w + cols[i]);
        float v[4] = {
            sub[i][0] * inv_n * nw4.x, sub[i][1] * inv_n * nw4.y,
            sub[i][2] * inv_n * nw4.z, sub[i][3] * inv_n * nw4.w
        };
        if (d_norm_out) {
            *reinterpret_cast<float4*>(d_norm_out + cols[i]) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (next_x_i8) {
            if (next_in_fwht_seed != 0u) {
                v[0] *= rademacher_sign(next_in_fwht_seed, lb + 0u);
                v[1] *= rademacher_sign(next_in_fwht_seed, lb + 1u);
                v[2] *= rademacher_sign(next_in_fwht_seed, lb + 2u);
                v[3] *= rademacher_sign(next_in_fwht_seed, lb + 3u);
                wave32_fwht128_ft(v, lane);
            }
            sub[i][0] = v[0]; sub[i][1] = v[1]; sub[i][2] = v[2]; sub[i][3] = v[3];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                               fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    }
    if (!next_x_i8) return;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 16) ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) s_amax = (m > 1e-8f) ? m : 1e-8f;
    }
    __syncthreads();

    const float amax  = s_amax;
    const float inv_s = 127.0f / amax;
    const float sc    = amax * (1.0f / 127.0f);
    int32_t local_sum = 0;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(next_x_i8);
    #pragma unroll
    for (int i = 0; i < MAX_IT; ++i) {
        if (i >= n_it) break;
        int32_t q0 = max(-127, min(127, __float2int_rn(sub[i][0] * inv_s)));
        int32_t q1 = max(-127, min(127, __float2int_rn(sub[i][1] * inv_s)));
        int32_t q2 = max(-127, min(127, __float2int_rn(sub[i][2] * inv_s)));
        int32_t q3 = max(-127, min(127, __float2int_rn(sub[i][3] * inv_s)));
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
            next_x_scale[0] = sc;
            next_x_sum[0]   = static_cast<float>(tot);
        }
    }
}

// Fused Stage-2 Split-K Reduce (Gate + Up) + out_fwht128 + SwiGLU + in_fwht128 + INT8 Quant!
// 1024 threads (32 warps) -> half the VGPRs, 2x memory parallelism, zero d_mlp_gu write/read!
__global__ __launch_bounds__(1024)
void roq_ft_splitk_s2_swiglu_quant_m1_kernel(const int32_t* __restrict__ split_i32,
                                             const float* __restrict__ row_scales,
                                             const float* x_scale,
                                             const float* x_sum,
                                             int I, int kblocks,
                                             float centre, float unit,
                                             uint32_t gu_out_fwht_seed,
                                             int8_t* __restrict__ out_x_i8,
                                             float* out_x_scale,
                                             float* out_x_sum,
                                             uint32_t w2_in_fwht_seed) {
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..31
    const int lane  = tid & 31;
    const int n_blk = I >> 7;
    const int N2    = 2 * I;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    const float xs_u = x_scale[0] * unit;
    const float xsm  = centre * x_sum[0];

    __shared__ float   s_buf[32];
    __shared__ int32_t s_sum[32];

    float reg[4][4];
    int cols[4];
    int n_it = 0;
    float local_max = 0.0f;

    for (int b = wid; b < n_blk; b += 32) {
        const int col = (b << 7) + (lane << 2);
        int4 tg = make_int4(0, 0, 0, 0);
        int4 tu = make_int4(0, 0, 0, 0);
        for (int kb = 0; kb < kblocks; ++kb) {
            const int32_t* base = split_i32 + static_cast<size_t>(kb) * N2;
            int4 pg = *reinterpret_cast<const int4*>(base + col);
            int4 pu = *reinterpret_cast<const int4*>(base + I + col);
            tg.x += pg.x; tg.y += pg.y; tg.z += pg.z; tg.w += pg.w;
            tu.x += pu.x; tu.y += pu.y; tu.z += pu.z; tu.w += pu.w;
        }
        float4 rsg = *reinterpret_cast<const float4*>(row_scales + col);
        float4 rsu = *reinterpret_cast<const float4*>(row_scales + I + col);
        float g[4] = {
            (static_cast<float>(tg.x) - xsm) * (rsg.x * xs_u),
            (static_cast<float>(tg.y) - xsm) * (rsg.y * xs_u),
            (static_cast<float>(tg.z) - xsm) * (rsg.z * xs_u),
            (static_cast<float>(tg.w) - xsm) * (rsg.w * xs_u)
        };
        float u[4] = {
            (static_cast<float>(tu.x) - xsm) * (rsu.x * xs_u),
            (static_cast<float>(tu.y) - xsm) * (rsu.y * xs_u),
            (static_cast<float>(tu.z) - xsm) * (rsu.z * xs_u),
            (static_cast<float>(tu.w) - xsm) * (rsu.w * xs_u)
        };
        if (gu_out_fwht_seed != 0u) {
            wave32_fwht128_ft(g, lane);
            wave32_fwht128_ft(u, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float sgn = rademacher_sign(gu_out_fwht_seed, lb + static_cast<uint32_t>(i));
                g[i] *= sgn;
                u[i] *= sgn;
            }
        }
        float v[4] = {
            (g[0] / (1.0f + __expf(-g[0]))) * u[0],
            (g[1] / (1.0f + __expf(-g[1]))) * u[1],
            (g[2] / (1.0f + __expf(-g[2]))) * u[2],
            (g[3] / (1.0f + __expf(-g[3]))) * u[3]
        };
        if (w2_in_fwht_seed != 0u) {
            v[0] *= rademacher_sign(w2_in_fwht_seed, lb + 0u);
            v[1] *= rademacher_sign(w2_in_fwht_seed, lb + 1u);
            v[2] *= rademacher_sign(w2_in_fwht_seed, lb + 2u);
            v[3] *= rademacher_sign(w2_in_fwht_seed, lb + 3u);
            wave32_fwht128_ft(v, lane);
        }
        reg[n_it][0] = v[0]; reg[n_it][1] = v[1]; reg[n_it][2] = v[2]; reg[n_it][3] = v[3];
        cols[n_it] = col;
        ++n_it;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                           fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = s_buf[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) s_buf[0] = (m > 1e-8f) ? m : 1e-8f;
    }
    __syncthreads();

    const float amax  = s_buf[0];
    const float inv_s = 127.0f / amax;
    const float sc    = amax * (1.0f / 127.0f);
    int32_t local_sum = 0;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_x_i8);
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
        int32_t tot = s_sum[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
        if (lane == 0) {
            out_x_scale[0] = sc;
            out_x_sum[0]   = static_cast<float>(tot);
        }
    }
}

// ============================================================================
// 2a. Single-Launch Fused Q + KV + G Decode GEMV (M=1, KSPLIT=2, 56 blocks -> 896 waves!)
//     Executes wq, wkv, wg concurrently across all 56 CUs in ONE launch (0 memset, 0 atomic!)
// ============================================================================
template <Codec C, int KSPLIT>
__device__ __forceinline__ void roq_ft_gemv_m1_body(const int8_t* __restrict__ x_i8,
                                                    const float* __restrict__ x_scale,
                                                    const float* __restrict__ x_sum,
                                                    const void* __restrict__ w_payload,
                                                    float* __restrict__ y_out,
                                                    int blk_loc, int N, int K,
                                                    uint32_t out_fwht_seed) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int tr_loc = wid & 7;
    const int ks_id  = wid >> 3;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;

    const int step0 = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int block_n = blk_loc * 128;
    const int tr      = blk_loc * 8 + tr_loc;
    const int row     = tr * 16 + r_loc;

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const int n_tc = K >> 4;
    const int tc_start = (n_tc * ks_id) / KSPLIT;
    const int tc_end   = (n_tc * (ks_id + 1)) / KSPLIT;
    const int32_t* x_u32 = reinterpret_cast<const int32_t*>(x_i8);

    int32_t acc = 0;
    if (tr * 16 < N) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc = tc_start;
        for (; tc + 1 < tc_end; tc += 2) {
            const uint32_t* t0 = tile_row + static_cast<size_t>(tc) * W;
            const uint32_t* t1 = t0 + W;
            uint32_t q0a, q1a, q0b, q1b;
            ft_decode_pair_shfl<C>(t0, plan, lane, q0a, q1a);
            ft_decode_pair_shfl<C>(t1, plan, lane, q0b, q1b);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            acc = ft_sudot4_u8_i8(q0a, x_u32[xo + 0], acc);
            acc = ft_sudot4_u8_i8(q1a, x_u32[xo + 1], acc);
            acc = ft_sudot4_u8_i8(q0b, x_u32[xo + 4], acc);
            acc = ft_sudot4_u8_i8(q1b, x_u32[xo + 5], acc);
        }
        if (tc < tc_end) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            acc = ft_sudot4_u8_i8(q0, x_u32[xo + 0], acc);
            acc = ft_sudot4_u8_i8(q1, x_u32[xo + 1], acc);
        }
    }
    acc += __shfl_xor(acc, 16, 32);

    __shared__ union {
        int32_t kred[KSPLIT][128];
        float   out[128];
    } smem;

    if constexpr (KSPLIT > 1) {
        if (k_half == 0) smem.kred[ks_id][tr_loc * 16 + r_loc] = acc;
        __syncthreads();
        if (ks_id == 0 && k_half == 0) {
            int32_t tot = acc;
            #pragma unroll
            for (int k = 1; k < KSPLIT; ++k) tot += smem.kred[k][tr_loc * 16 + r_loc];
            acc = tot;
        }
        if (out_fwht_seed != 0u && block_n + 128 <= N) __syncthreads();
    }

    const float rs_raw = (row < N) ? row_scales[row] : 0.0f;
    if (out_fwht_seed == 0u || block_n + 128 > N) {
        if (ks_id == 0 && k_half == 0 && row < N) {
            y_out[row] = ft_dequant_dot(acc, x_sum[0], x_scale[0], rs_raw, spec.centre, spec.unit);
        }
        return;
    }

    if (ks_id == 0 && k_half == 0) {
        smem.out[tr_loc * 16 + r_loc] = ft_dequant_dot(acc, x_sum[0], x_scale[0], rs_raw, spec.centre, spec.unit);
    }
    __syncthreads();
    if (wid == 0) {
        const int lb = lane << 2;
        float v[4] = {smem.out[lb + 0], smem.out[lb + 1], smem.out[lb + 2], smem.out[lb + 3]};
        wave32_fwht128_ft(v, lane);
        float* dst = y_out + block_n + lb;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i] = v[i] * rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
        }
    }
}

template <Codec C_QG, Codec C_KV, int KSPLIT>
__global__ __launch_bounds__(256 * KSPLIT)
void roq_ft_qkvg_fused_m1_kernel(const int8_t* __restrict__ x_i8,
                                 const float* __restrict__ x_scale,
                                 const float* __restrict__ x_sum,
                                 const void* __restrict__ wq, int nq, uint32_t oq,
                                 const void* __restrict__ wkv, int nkv, uint32_t okv,
                                 const void* __restrict__ wg, int ng, uint32_t og,
                                 float* __restrict__ y_qkvg, int K) {
    const int bq  = (nq + 127) >> 7;
    const int bkv = (nkv + 127) >> 7;
    const int bx  = blockIdx.x;
    if (bx < bq) {
        roq_ft_gemv_m1_body<C_QG, KSPLIT>(x_i8, x_scale, x_sum, wq, y_qkvg, bx, nq, K, oq);
    } else if (bx < bq + bkv) {
        roq_ft_gemv_m1_body<C_KV, KSPLIT>(x_i8, x_scale, x_sum, wkv, y_qkvg + nq, bx - bq, nkv, K, okv);
    } else {
        roq_ft_gemv_m1_body<C_QG, KSPLIT>(x_i8, x_scale, x_sum, wg, y_qkvg + nq + nkv, bx - bq - bkv, ng, K, og);
    }
}

template <Codec C, int KSPLIT>
__global__ __launch_bounds__(256 * KSPLIT)
void roq_ft_3proj_fused_m1_kernel(const int8_t* __restrict__ x_i8,
                                  const float* __restrict__ x_scale,
                                  const float* __restrict__ x_sum,
                                  const void* __restrict__ w0, int n0, uint32_t o0, float* __restrict__ y0,
                                  const void* __restrict__ w1, int n1, uint32_t o1, float* __restrict__ y1,
                                  const void* __restrict__ w2, int n2, uint32_t o2, float* __restrict__ y2,
                                  int K) {
    const int b0 = (n0 + 127) >> 7;
    const int b1 = (n1 + 127) >> 7;
    const int bx = blockIdx.x;
    if (bx < b0) {
        roq_ft_gemv_m1_body<C, KSPLIT>(x_i8, x_scale, x_sum, w0, y0, bx, n0, K, o0);
    } else if (bx < b0 + b1) {
        roq_ft_gemv_m1_body<C, KSPLIT>(x_i8, x_scale, x_sum, w1, y1, bx - b0, n1, K, o1);
    } else {
        roq_ft_gemv_m1_body<C, KSPLIT>(x_i8, x_scale, x_sum, w2, y2, bx - b0 - b1, n2, K, o2);
    }
}

// ============================================================================
// 2b. Fused ROQ-FT lm_head + Argmax (Single-Weight-Read Batched MT=1..5 for MTP!)
//     - Reads the entire LM head ONCE across MT=1..5 MTP draft tokens (4x faster MTP verify!)
//     - First MT warps run inverse FWHT-128 + warp-32 argmax IN PARALLEL!
// ============================================================================
template <Codec C, int MT>
__global__ __launch_bounds__(256)
void roq_ft_lm_head_argmax_stage1_kernel(const int8_t* __restrict__ x_i8,
                                         const float* __restrict__ x_scale,
                                         const float* __restrict__ x_sum,
                                         const void* __restrict__ w_payload,
                                         float* __restrict__ blk_vals,
                                         int32_t* __restrict__ blk_idx,
                                         int M, int V, int K,
                                         uint32_t out_fwht_seed) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;       // 0..7
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;

    const int step0 = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int block_n = blockIdx.x * 128;
    const int tr      = blockIdx.x * 8 + wid;
    const int row     = tr * 16 + r_loc;
    const int m0      = blockIdx.y * MT;
    if (m0 >= M) return;

    const size_t rs_bytes = row_scales_padded_bytes(V, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const int n_tc = K >> 4;
    const size_t k_u32 = static_cast<size_t>(K >> 2);
    const int32_t* x_all = reinterpret_cast<const int32_t*>(x_i8);

    const int32_t* x_ptrs[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = (m0 + t < M) ? (m0 + t) : (M - 1);
        x_ptrs[t] = x_all + static_cast<size_t>(m) * k_u32;
    }

    int32_t acc[MT];
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0;

    if (tr * 16 < V) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc = 0;
        for (; tc + 3 < n_tc; tc += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int32_t* xp = x_ptrs[t];
                acc[t] = ft_sudot4_u8_i8(q0[0], xp[xo + 0],  acc[t]);
                acc[t] = ft_sudot4_u8_i8(q1[0], xp[xo + 1],  acc[t]);
                acc[t] = ft_sudot4_u8_i8(q0[1], xp[xo + 4],  acc[t]);
                acc[t] = ft_sudot4_u8_i8(q1[1], xp[xo + 5],  acc[t]);
                acc[t] = ft_sudot4_u8_i8(q0[2], xp[xo + 8],  acc[t]);
                acc[t] = ft_sudot4_u8_i8(q1[2], xp[xo + 9],  acc[t]);
                acc[t] = ft_sudot4_u8_i8(q0[3], xp[xo + 12], acc[t]);
                acc[t] = ft_sudot4_u8_i8(q1[3], xp[xo + 13], acc[t]);
            }
        }
        for (; tc < n_tc; ++tc) {
            const uint32_t* tile = tile_row + static_cast<size_t>(tc) * W;
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile, plan, lane, q0, q1);
            const size_t x_off = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            #pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int32_t* xp = x_ptrs[t];
                acc[t] = ft_sudot4_u8_i8(q0, xp[x_off + 0], acc[t]);
                acc[t] = ft_sudot4_u8_i8(q1, xp[x_off + 1], acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] += __shfl_xor(acc[t], 16, 32);

    const float rs_raw = (row < V) ? row_scales[row] : 0.0f;

    __shared__ float s_out[MT][128];
    if (k_half == 0) {
        #pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int m = m0 + t;
            float val = 0.0f;
            if (row < V && m < M) {
                val = ft_dequant_dot(acc[t], x_sum[m], x_scale[m], rs_raw, spec.centre, spec.unit);
            }
            s_out[t][wid * 16 + r_loc] = val;
        }
    }
    __syncthreads();

    if (wid < MT) {
        const int m = m0 + wid;
        if (m < M) {
            const int lb = lane << 2;
            float v[4] = {
                s_out[wid][lb + 0], s_out[wid][lb + 1],
                s_out[wid][lb + 2], s_out[wid][lb + 3]
            };
            if (out_fwht_seed != 0u && block_n + 128 <= V) {
                wave32_fwht128_ft(v, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[i] *= rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
                }
            }
            float bval = -1e30f;
            int32_t bidx = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gidx = block_n + lb + i;
                if (gidx < V && v[i] > bval) {
                    bval = v[i];
                    bidx = gidx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bval, off, 32);
                int32_t oi = __shfl_xor(bidx, off, 32);
                if (ov > bval || (ov == bval && oi < bidx)) {
                    bval = ov;
                    bidx = oi;
                }
            }
            if (lane == 0) {
                const size_t out_off = static_cast<size_t>(m) * gridDim.x + blockIdx.x;
                blk_vals[out_off] = bval;
                blk_idx[out_off]  = bidx;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void roq_ft_argmax_stage2_kernel(const float* __restrict__ blk_vals,
                                 const int32_t* __restrict__ blk_idx,
                                 float* __restrict__ out_val,
                                 int32_t* __restrict__ out_idx,
                                 int num_blks) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* bv = blk_vals + static_cast<size_t>(m) * num_blks;
    const int32_t* bi = blk_idx + static_cast<size_t>(m) * num_blks;

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < num_blks; i += 256) {
        float v = bv[i];
        int32_t idx = bi[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_val[m] = v;
            out_idx[m] = idx;
        }
    }
}

// ============================================================================
// 3. Native gfx1201 Cooperative-LDS Zero-Spill INT8 WMMA Prefill GEMM
//    - 8 warps cooperatively decode 8 B-tiles (1 tile/warp -> HALF the weight loads & ALU!)
//    - Bank-conflict-free sB0[2][8][32] + sB1[2][8][32] (4 KB) + sA[BM][36] (2.3 KB) = 6.3 KB LDS!
//    - IM_COUNT = 1 (BM=32, low TTFT) or 2 (BM=64, high prefill TOPS, ZERO VGPR spill!)
// ============================================================================
template <Codec C, int IM_COUNT>
__global__ __launch_bounds__(256)
void roq_ft_gemm_wmma_tpl_kernel(const int8_t* __restrict__ x_i8,
                                 const float* __restrict__ x_scale,
                                 const float* __restrict__ x_sum,
                                 const void* __restrict__ w_payload,
                                 float* __restrict__ y,
                                 int M, int N, int K, int y_stride,
                                 bool accumulate, uint32_t out_fwht_seed,
                                 float silu_scale) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W  = spec.W;
    constexpr int BM = 32 * IM_COUNT; // 32 (IM=1) or 64 (IM=2) -> ZERO spilling!
    constexpr int BN = 128;

    __shared__ union {
        struct {
            int8_t  sA[BM][68];
            int32_t sB0[4][8][32];
            int32_t sB1[4][8][32];
        } ab;
        float sOut[16][BN];
    } smem;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int warp_m    = wid >> 2; // 0..1 -> M rows [warp_m*(16*IM_COUNT) ..]
    const int warp_n    = wid & 3;  // 0..3 -> N cols [warp_n*32 .. +31]

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    const int step0 = (lane_row << 2) + (lane_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const int n_tc    = K >> 4;
    const int tr_coop = (block_n >> 4) + wid;

    i32x8_t acc[IM_COUNT][2];
    #pragma unroll
    for (int im = 0; im < IM_COUNT; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int tc0 = 0; tc0 < n_tc; tc0 += 4) {
        const int bk = tc0 << 4;
        const int ks_end = min(4, n_tc - tc0);
        // 1. Cooperative uint4 (16B) load of sA[BM][64] (1 pass for BM<=64, 2 passes for BM=128)
        #pragma unroll
        for (int idx = tid; idx < BM * 4; idx += 256) {
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (block_m + r < M && bk + c < K) {
                v = *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(block_m + r) * K + bk + c);
            }
            *reinterpret_cast<uint4*>(&smem.ab.sA[r][c]) = v;
        }
        // 2. Cooperative 4-tile full-cache-line burst B decode (8 warps -> 32 tiles, 100% 128B bursts!)
        if ((tr_coop << 4) < N) {
            if (ks_end == 4) {
                const uint32_t* tiles4 = tiles_base + (static_cast<size_t>(tr_coop) * n_tc + tc0) * W;
                uint32_t q0[4], q1[4];
                ft_decode_4tiles_shfl<C>(tiles4, plan, lane, q0, q1);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    smem.ab.sB0[ks][wid][lane] = static_cast<int32_t>(q0[ks]);
                    smem.ab.sB1[ks][wid][lane] = static_cast<int32_t>(q1[ks]);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks < ks_end) {
                        const uint32_t* tile = tiles_base + (static_cast<size_t>(tr_coop) * n_tc + (tc0 + ks)) * W;
                        uint32_t q0, q1;
                        ft_decode_pair_shfl<C>(tile, plan, lane, q0, q1);
                        smem.ab.sB0[ks][wid][lane] = static_cast<int32_t>(q0);
                        smem.ab.sB1[ks][wid][lane] = static_cast<int32_t>(q1);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                smem.ab.sB0[ks][wid][lane] = 0;
                smem.ab.sB1[ks][wid][lane] = 0;
            }
        }
        __syncthreads();

        // 3. Pure WMMA from conflict-free LDS (4 K-steps per barrier = 2x fewer barriers!)
        //    Load b_frag[2] once per K-step and stream a_frag per im -> zero VGPR spills even at BM=128!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks >= ks_end) break;
            const int k_off = (ks << 4) + (lane_half << 3);
#if defined(__gfx1201__) || defined(__GFX12__)
            i32x2_t b_frag[2];
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int bn_tile = (warp_n << 1) + in;
                b_frag[in] = {smem.ab.sB0[ks][bn_tile][lane], smem.ab.sB1[ks][bn_tile][lane]};
            }
            #pragma unroll
            for (int im = 0; im < IM_COUNT; ++im) {
                const int8_t* ptr = &smem.ab.sA[warp_m * (16 * IM_COUNT) + im * 16 + lane_row][k_off];
                i32x2_t a_frag = {*reinterpret_cast<const int32_t*>(ptr),
                                  *reinterpret_cast<const int32_t*>(ptr + 4)};
                acc[im][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_frag, false, b_frag[0], acc[im][0], false);
                acc[im][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, a_frag, false, b_frag[1], acc[im][1], false);
            }
#else
            (void)k_off;
#endif
        }
        __syncthreads();
    }

    float rs_raw[2];
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
        rs_raw[in] = (gn < N) ? row_scales[gn] : 0.0f;
    }

    if (out_fwht_seed == 0u || block_n + 128 > N) {
        #pragma unroll
        for (int im = 0; im < IM_COUNT; ++im) {
            const int gm_base = block_m + warp_m * (16 * IM_COUNT) + im * 16;
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
                if (gn < N) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int gm = gm_base + lane_half * 8 + i;
                        if (gm < M) {
                            float val = ft_dequant_dot(acc[im][in][i], x_sum[gm], x_scale[gm], rs_raw[in], spec.centre, spec.unit);
                            val = ft_apply_epilogue(val, silu_scale);
                            float* dst = y + static_cast<size_t>(gm) * y_stride + gn;
                            if (accumulate) *dst += val;
                            else            *dst  = val;
                        }
                    }
                }
            }
        }
        return;
    }

    // Fused inverse FWHT-128 output epilogue: 2*IM_COUNT chunks of 16 M-rows each.
    // Compile-time target_im keeps acc[IM_COUNT][2] 100% in VGPRs (SCR=0B even at BM=128!).
    auto emit_fwht_chunk = [&](int target_wm, const i32x8_t acc_tile[2], int chunk_idx) {
        const int chunk_m0 = block_m + chunk_idx * 16;
        if (chunk_m0 >= M) return;

        if (warp_m == target_wm) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int ln = warp_n * 32 + in * 16 + lane_row;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lm = lane_half * 8 + i;
                    const int gm = chunk_m0 + lm;
                    float val = 0.0f;
                    if (gm < M) {
                        val = ft_dequant_dot(acc_tile[in][i], x_sum[gm], x_scale[gm], rs_raw[in], spec.centre, spec.unit);
                    }
                    smem.sOut[lm][ln] = val;
                }
            }
        }
        __syncthreads();

        const int lb = lane << 2;
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int lm = wid * 2 + dr;
            const int gm = chunk_m0 + lm;
            if (gm < M) {
                float v[4] = {
                    smem.sOut[lm][lb + 0], smem.sOut[lm][lb + 1],
                    smem.sOut[lm][lb + 2], smem.sOut[lm][lb + 3]
                };
                wave32_fwht128_ft(v, lane);
                float* dst = y + static_cast<size_t>(gm) * y_stride + block_n + lb;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float val = v[i] * rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
                    val = ft_apply_epilogue(val, silu_scale);
                    if (accumulate) dst[i] += val;
                    else            dst[i]  = val;
                }
            }
        }
        __syncthreads();
    };
    #pragma unroll
    for (int target_wm = 0; target_wm < 2; ++target_wm) {
        emit_fwht_chunk(target_wm, acc[0], target_wm * IM_COUNT + 0);
        if constexpr (IM_COUNT > 1) emit_fwht_chunk(target_wm, acc[1], target_wm * IM_COUNT + 1);
        if constexpr (IM_COUNT > 2) emit_fwht_chunk(target_wm, acc[2], target_wm * IM_COUNT + 2);
        if constexpr (IM_COUNT > 3) emit_fwht_chunk(target_wm, acc[3], target_wm * IM_COUNT + 3);
    }
}

// ============================================================================
// 3b. Dedicated gfx1201 BM=16 Register-Direct + Split-K INT8 WMMA (M = 5..16)
//     - Eliminates 50% wasted warps (BM=32 -> BM=16) AND eliminates sB0/sB1 LDS!
//     - Each of the 8 warps decodes its OWN 16-col N-tile directly into VGPRs -> WMMA!
//     - Split-K (KS=2,4,8) saturates all 64 R9700 CUs on narrow projections (wq/wkv/wg/wo/down/dflash)!
// ============================================================================
template <Codec C>
__global__ __launch_bounds__(256)
void roq_ft_gemm_wmma_m16_direct_kernel(const int8_t* __restrict__ x_i8,
                                        const float* __restrict__ x_scale,
                                        const float* __restrict__ x_sum,
                                        const void* __restrict__ w_payload,
                                        float* __restrict__ y,
                                        int M, int N, int K, int y_stride,
                                        bool accumulate, uint32_t out_fwht_seed,
                                        float silu_scale) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    __shared__ float sOut[16][128]; // Used ONLY after K-loop for fused inverse FWHT-128

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..7 -> N-tile [block_n + wid*16 .. +15]
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int block_n   = blockIdx.x * 128;
    const int block_m   = blockIdx.y * 16;
    const int tr        = (block_n >> 4) + wid;

    const int step0 = (lane_row << 2) + (lane_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const int n_tc = K >> 4;
    const bool tr_valid = ((tr << 4) < N);
    const int gm_load   = block_m + lane_row;
    const bool m_ok     = (gm_load < M);
    const int32_t* x_row = reinterpret_cast<const int32_t*>(
        x_i8 + static_cast<size_t>(m_ok ? gm_load : 0) * K) + (lane_half << 1);

    i32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    // ZERO __syncthreads() in entire K-loop! Direct L1-cached x_i8 reads + register-direct WMMA!
    if (tr_valid) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc0 = 0;
        for (; tc0 + 3 < n_tc; tc0 += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc0) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc0) << 2;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                i32x2_t a_frag = {0, 0};
                if (m_ok) {
                    a_frag[0] = x_row[xo + (ks << 2) + 0];
                    a_frag[1] = x_row[xo + (ks << 2) + 1];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                i32x2_t b_frag = {static_cast<int32_t>(q0[ks]), static_cast<int32_t>(q1[ks])};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, false, b_frag, acc, false);
#endif
            }
        }
        for (; tc0 < n_tc; ++tc0) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc0) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc0) << 2;
            i32x2_t a_frag = {0, 0};
            if (m_ok) {
                a_frag[0] = x_row[xo + 0];
                a_frag[1] = x_row[xo + 1];
            }
#if defined(__gfx1201__) || defined(__GFX12__)
            i32x2_t b_frag = {static_cast<int32_t>(q0), static_cast<int32_t>(q1)};
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, false, b_frag, acc, false);
#endif
        }
    }

    const int gn = block_n + wid * 16 + lane_row;
    const float rs_raw = (gn < N) ? row_scales[gn] : 0.0f;

    if (out_fwht_seed == 0u || block_n + 128 > N) {
        if (gn < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = block_m + lane_half * 8 + i;
                if (gm < M) {
                    float val = ft_dequant_dot(acc[i], x_sum[gm], x_scale[gm], rs_raw, spec.centre, spec.unit);
                    val = ft_apply_epilogue(val, silu_scale);
                    float* dst = y + static_cast<size_t>(gm) * y_stride + gn;
                    if (accumulate) *dst += val;
                    else            *dst  = val;
                }
            }
        }
        return;
    }

    const int ln = wid * 16 + lane_row;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lm = lane_half * 8 + i;
        const int gm = block_m + lm;
        float val = 0.0f;
        if (gm < M) {
            val = ft_dequant_dot(acc[i], x_sum[gm], x_scale[gm], rs_raw, spec.centre, spec.unit);
        }
        sOut[lm][ln] = val;
    }
    __syncthreads();

    const int lb = lane << 2;
    #pragma unroll
    for (int dr = 0; dr < 2; ++dr) {
        const int lm = wid * 2 + dr;
        const int gm = block_m + lm;
        if (gm < M) {
            float v[4] = {
                sOut[lm][lb + 0], sOut[lm][lb + 1],
                sOut[lm][lb + 2], sOut[lm][lb + 3]
            };
            wave32_fwht128_ft(v, lane);
            float* dst = y + static_cast<size_t>(gm) * y_stride + block_n + lb;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float val = v[i] * rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
                val = ft_apply_epilogue(val, silu_scale);
                if (accumulate) dst[i] += val;
                else            dst[i]  = val;
            }
        }
    }
}

template <Codec C>
__global__ __launch_bounds__(256)
void roq_ft_gemm_wmma_m16_splitk_s1_kernel(const int8_t* __restrict__ x_i8,
                                           const void* __restrict__ w_payload,
                                           int32_t* __restrict__ split_i32,
                                           int M, int N, int K, int kblocks) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    // ZERO LDS! ZERO __syncthreads()! Maximum wave occupancy on gfx1201!
    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int block_n   = blockIdx.x * 128;
    const int ks_id     = blockIdx.y;
    const int tr        = (block_n >> 4) + wid;

    const int step0 = (lane_row << 2) + (lane_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const int n_tc     = K >> 4;
    const int tc_chunk = (((n_tc + kblocks - 1) / kblocks) + 3) & ~3;
    const int tc_start = ks_id * tc_chunk;
    const int tc_end   = min(n_tc, tc_start + tc_chunk);
    const bool tr_valid = ((tr << 4) < N);
    const bool m_ok     = (lane_row < M);
    const int32_t* x_row = reinterpret_cast<const int32_t*>(
        x_i8 + static_cast<size_t>(m_ok ? lane_row : 0) * K) + (lane_half << 1);

    i32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    if (tr_valid) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc0 = tc_start;
        for (; tc0 + 3 < tc_end; tc0 += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc0) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc0) << 2;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                i32x2_t a_frag = {0, 0};
                if (m_ok) {
                    a_frag[0] = x_row[xo + (ks << 2) + 0];
                    a_frag[1] = x_row[xo + (ks << 2) + 1];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                i32x2_t b_frag = {static_cast<int32_t>(q0[ks]), static_cast<int32_t>(q1[ks])};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, false, b_frag, acc, false);
#endif
            }
        }
        for (; tc0 < tc_end; ++tc0) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc0) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc0) << 2;
            i32x2_t a_frag = {0, 0};
            if (m_ok) {
                a_frag[0] = x_row[xo + 0];
                a_frag[1] = x_row[xo + 1];
            }
#if defined(__gfx1201__) || defined(__GFX12__)
            i32x2_t b_frag = {static_cast<int32_t>(q0), static_cast<int32_t>(q1)};
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, false, b_frag, acc, false);
#endif
        }
    }

    const int gn = block_n + wid * 16 + lane_row;
    if (gn < N) {
        const size_t ks_base = static_cast<size_t>(ks_id) * M * N;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = lane_half * 8 + i;
            if (gm < M) {
                split_i32[ks_base + static_cast<size_t>(gm) * N + gn] = acc[i];
            }
        }
    }
}

__global__ __launch_bounds__(32)
void roq_ft_gemm_wmma_m16_splitk_s2_kernel(const int32_t* __restrict__ split_i32,
                                           const float* __restrict__ row_scales,
                                           const float* __restrict__ x_scale,
                                           const float* __restrict__ x_sum,
                                           float* __restrict__ y,
                                           int M, int N, int y_stride, int kblocks,
                                           float centre, float unit,
                                           bool accumulate, uint32_t out_fwht_seed,
                                           float silu_scale) {
    const int block_n = blockIdx.x * 128;
    const int m       = blockIdx.y;
    if (m >= M) return;
    const int lane = threadIdx.x; // 0..31
    const int lb   = lane << 2;
    const int gn   = block_n + lb;
    const float xsc = x_scale[m];
    const float xsm = x_sum[m];
    const size_t row_step = static_cast<size_t>(M) * N;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (gn + 3 < N) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const size_t base = static_cast<size_t>(m) * N + gn;
        for (int ks = 0; ks < kblocks; ++ks) {
            const int4 p = *reinterpret_cast<const int4*>(split_i32 + static_cast<size_t>(ks) * row_step + base);
            s0 += p.x; s1 += p.y; s2 += p.z; s3 += p.w;
        }
        const float4 rs = *reinterpret_cast<const float4*>(row_scales + gn);
        v[0] = ft_dequant_dot(s0, xsm, xsc, rs.x, centre, unit);
        v[1] = ft_dequant_dot(s1, xsm, xsc, rs.y, centre, unit);
        v[2] = ft_dequant_dot(s2, xsm, xsc, rs.z, centre, unit);
        v[3] = ft_dequant_dot(s3, xsm, xsc, rs.w, centre, unit);
    } else {
        for (int i = 0; i < 4; ++i) {
            if (gn + i < N) {
                int32_t s = 0;
                const size_t base = static_cast<size_t>(m) * N + gn + i;
                for (int ks = 0; ks < kblocks; ++ks) s += split_i32[static_cast<size_t>(ks) * row_step + base];
                v[i] = ft_dequant_dot(s, xsm, xsc, row_scales[gn + i], centre, unit);
            }
        }
    }

    if (out_fwht_seed != 0u && block_n + 128 <= N) {
        wave32_fwht128_ft(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
        }
    }

    float* dst = y + static_cast<size_t>(m) * y_stride + gn;
    if (gn + 3 < N) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = ft_apply_epilogue(v[i], silu_scale);
        if (accumulate) {
            float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v[0], cur.y + v[1], cur.z + v[2], cur.w + v[3]);
        } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            if (gn + i < N) {
                float val = ft_apply_epilogue(v[i], silu_scale);
                if (accumulate) dst[i] += val;
                else            dst[i]  = val;
            }
        }
    }
}

// 3c. Fused Q+KV+G Split-K INT8 WMMA (M = 5..16, SCR=0B, bit-exact with M=1!)
//     Runs wq, wkv, wg concurrently in 1 Stage-1 + 1 Stage-2 launch (6 -> 2 launches/layer!)
template <Codec C>
__device__ __forceinline__ void roq_ft_wmma_m16_splitk_s1_body(const int8_t* __restrict__ x_i8,
                                                               const void* __restrict__ w_payload,
                                                               int32_t* __restrict__ split_i32,
                                                               int blk_loc, int col_off, int N_loc, int N_tot,
                                                               int M, int K, int kblocks, int ks_id) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int tr        = blk_loc * 8 + wid;

    const int step0 = (lane_row << 2) + (lane_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const size_t rs_bytes = row_scales_padded_bytes(N_loc, C);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);
    const int n_tc     = K >> 4;
    const int tc_chunk = (((n_tc + kblocks - 1) / kblocks) + 3) & ~3;
    const int tc_start = ks_id * tc_chunk;
    const int tc_end   = min(n_tc, tc_start + tc_chunk);
    const bool tr_valid = ((tr << 4) < N_loc);
    const bool m_ok     = (lane_row < M);
    const int32_t* x_row = reinterpret_cast<const int32_t*>(
        x_i8 + static_cast<size_t>(m_ok ? lane_row : 0) * K) + (lane_half << 1);

    i32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    if (tr_valid) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc0 = tc_start;
        for (; tc0 + 3 < tc_end; tc0 += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc0) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc0) << 2;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                i32x2_t a_frag = {0, 0};
                if (m_ok) {
                    a_frag[0] = x_row[xo + (ks << 2) + 0];
                    a_frag[1] = x_row[xo + (ks << 2) + 1];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                i32x2_t b_frag = {static_cast<int32_t>(q0[ks]), static_cast<int32_t>(q1[ks])};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, false, b_frag, acc, false);
#endif
            }
        }
        for (; tc0 < tc_end; ++tc0) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc0) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc0) << 2;
            i32x2_t a_frag = {0, 0};
            if (m_ok) {
                a_frag[0] = x_row[xo + 0];
                a_frag[1] = x_row[xo + 1];
            }
#if defined(__gfx1201__) || defined(__GFX12__)
            i32x2_t b_frag = {static_cast<int32_t>(q0), static_cast<int32_t>(q1)};
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, false, b_frag, acc, false);
#endif
        }
    }

    const int gn_loc = blk_loc * 128 + wid * 16 + lane_row;
    if (gn_loc < N_loc) {
        const size_t ks_base = static_cast<size_t>(ks_id) * M * N_tot;
        const int gn_tot = col_off + gn_loc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = lane_half * 8 + i;
            if (gm < M) {
                split_i32[ks_base + static_cast<size_t>(gm) * N_tot + gn_tot] = acc[i];
            }
        }
    }
}

template <Codec C_QG, Codec C_KV>
__global__ __launch_bounds__(256)
void roq_ft_qkvg_fused_wmma_m16_s1_kernel(const int8_t* __restrict__ x_i8,
                                          const void* __restrict__ wq, int nq,
                                          const void* __restrict__ wkv, int nkv,
                                          const void* __restrict__ wg, int ng,
                                          int32_t* __restrict__ split_i32,
                                          int M, int K, int kblocks) {
    const int bq    = (nq + 127) >> 7;
    const int bkv   = (nkv + 127) >> 7;
    const int N_tot = nq + nkv + ng;
    const int bx    = blockIdx.x;
    const int ks_id = blockIdx.y;
    if (bx < bq) {
        roq_ft_wmma_m16_splitk_s1_body<C_QG>(x_i8, wq, split_i32, bx, 0, nq, N_tot, M, K, kblocks, ks_id);
    } else if (bx < bq + bkv) {
        roq_ft_wmma_m16_splitk_s1_body<C_KV>(x_i8, wkv, split_i32, bx - bq, nq, nkv, N_tot, M, K, kblocks, ks_id);
    } else {
        roq_ft_wmma_m16_splitk_s1_body<C_QG>(x_i8, wg, split_i32, bx - bq - bkv, nq + nkv, ng, N_tot, M, K, kblocks, ks_id);
    }
}

__global__ __launch_bounds__(32)
void roq_ft_qkvg_fused_wmma_m16_s2_kernel(const int32_t* __restrict__ split_i32,
                                          const float* __restrict__ x_scale,
                                          const float* __restrict__ x_sum,
                                          const float* __restrict__ rsq, int nq, float cq_ctr, float cq_unit, uint32_t oq,
                                          const float* __restrict__ rskv, int nkv, float ckv_ctr, float ckv_unit, uint32_t okv,
                                          const float* __restrict__ rsg, int ng, uint32_t og,
                                          float* __restrict__ y_qkvg,
                                          int M, int kblocks) {
    const int bq    = (nq + 127) >> 7;
    const int bkv   = (nkv + 127) >> 7;
    const int N_tot = nq + nkv + ng;
    const int bx    = blockIdx.x;
    const int m     = blockIdx.y;
    if (m >= M) return;

    int blk_loc, col_off, N_loc;
    const float* row_scales;
    float centre, unit;
    uint32_t out_fwht_seed;
    if (bx < bq) {
        blk_loc = bx; col_off = 0; N_loc = nq;
        row_scales = rsq; centre = cq_ctr; unit = cq_unit; out_fwht_seed = oq;
    } else if (bx < bq + bkv) {
        blk_loc = bx - bq; col_off = nq; N_loc = nkv;
        row_scales = rskv; centre = ckv_ctr; unit = ckv_unit; out_fwht_seed = okv;
    } else {
        blk_loc = bx - bq - bkv; col_off = nq + nkv; N_loc = ng;
        row_scales = rsg; centre = cq_ctr; unit = cq_unit; out_fwht_seed = og;
    }

    const int lane   = threadIdx.x;
    const int lb     = lane << 2;
    const int block_n = blk_loc * 128;
    const int gn_loc = block_n + lb;
    const int gn_tot = col_off + gn_loc;
    const float xsc  = x_scale[m];
    const float xsm  = x_sum[m];
    const size_t row_step = static_cast<size_t>(M) * N_tot;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (gn_loc + 3 < N_loc) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const size_t base = static_cast<size_t>(m) * N_tot + gn_tot;
        for (int ks = 0; ks < kblocks; ++ks) {
            const int4 p = *reinterpret_cast<const int4*>(split_i32 + static_cast<size_t>(ks) * row_step + base);
            s0 += p.x; s1 += p.y; s2 += p.z; s3 += p.w;
        }
        const float4 rs = *reinterpret_cast<const float4*>(row_scales + gn_loc);
        v[0] = ft_dequant_dot(s0, xsm, xsc, rs.x, centre, unit);
        v[1] = ft_dequant_dot(s1, xsm, xsc, rs.y, centre, unit);
        v[2] = ft_dequant_dot(s2, xsm, xsc, rs.z, centre, unit);
        v[3] = ft_dequant_dot(s3, xsm, xsc, rs.w, centre, unit);
    } else {
        for (int i = 0; i < 4; ++i) {
            if (gn_loc + i < N_loc) {
                int32_t s = 0;
                const size_t base = static_cast<size_t>(m) * N_tot + gn_tot + i;
                for (int ks = 0; ks < kblocks; ++ks) s += split_i32[static_cast<size_t>(ks) * row_step + base];
                v[i] = ft_dequant_dot(s, xsm, xsc, row_scales[gn_loc + i], centre, unit);
            }
        }
    }

    if (out_fwht_seed != 0u && block_n + 128 <= N_loc) {
        wave32_fwht128_ft(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
        }
    }

    float* dst = y_qkvg + static_cast<size_t>(m) * N_tot + gn_tot;
    if (gn_loc + 3 < N_loc) {
        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        for (int i = 0; i < 4; ++i) {
            if (gn_loc + i < N_loc) dst[i] = v[i];
        }
    }
}

// ============================================================================
// 4. Direct GPU Dequantizer & Column FWHT-128
// ============================================================================
template <Codec C>
__global__ __launch_bounds__(256)
void ft_dequant_rotated_kernel(const void* __restrict__ w_payload,
                               float* __restrict__ out_fp32,
                               int N, int K) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int n_tr = N >> 4;
    const int n_tc = K >> 4;
    const int tile_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tile_idx >= n_tr * n_tc) return;

    const int lane   = threadIdx.x & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const int step1  = step0 + 1;

    const int tr = tile_idx / n_tc;
    const int tc = tile_idx % n_tc;

    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tile = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes) + static_cast<size_t>(tile_idx) * W;

    const int row = (tr << 4) + r_loc;
    const int col = (tc << 4) + (k_half << 3);
    const float s = row_scales[row] * spec.unit;

    const uint32_t q0 = ft_decode_step_tpl<C>(tile, step0);
    const uint32_t q1 = ft_decode_step_tpl<C>(tile, step1);

    float* dst = out_fp32 + static_cast<size_t>(row) * K + col;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i]     = (static_cast<float>((q0 >> (i * 8)) & 0xFFu) - spec.centre) * s;
        dst[i + 4] = (static_cast<float>((q1 >> (i * 8)) & 0xFFu) - spec.centre) * s;
    }
}

__global__ __launch_bounds__(256)
void ft_fwht128_cols_kernel(const float* __restrict__ in_w,
                            float* __restrict__ out_w,
                            int N, int K, uint32_t out_seed, bool inverse) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int rb  = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (col >= K || (rb << 7) >= N) return;

    const int r0 = (rb << 7) + (lane << 2);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = in_w[static_cast<size_t>(r0 + i) * K + col];
    }
    const uint32_t lb = static_cast<uint32_t>(lane << 2);
    if (!inverse) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(out_seed, lb + static_cast<uint32_t>(i));
    }
    wave32_fwht128_ft(v, lane);
    if (inverse) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(out_seed, lb + static_cast<uint32_t>(i));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_w[static_cast<size_t>(r0 + i) * K + col] = v[i];
    }
}

template <typename Fn>
void dispatch_ft_codec(Codec c, Fn&& fn) {
    switch (c) {
        case Codec::ROQ_FT15:   fn(std::integral_constant<Codec, Codec::ROQ_FT15>{});   break;
        case Codec::ROQ_FT175:  fn(std::integral_constant<Codec, Codec::ROQ_FT175>{});  break;
        case Codec::ROQ_FT20:   fn(std::integral_constant<Codec, Codec::ROQ_FT20>{});   break;
        case Codec::ROQ_FT25:   fn(std::integral_constant<Codec, Codec::ROQ_FT25>{});   break;
        case Codec::ROQ_FT30:   fn(std::integral_constant<Codec, Codec::ROQ_FT30>{});   break;
        case Codec::ROQ_FT35:   fn(std::integral_constant<Codec, Codec::ROQ_FT35>{});   break;
        case Codec::ROQ_FT40:   fn(std::integral_constant<Codec, Codec::ROQ_FT40>{});   break;
        case Codec::ROQ_FT50:   fn(std::integral_constant<Codec, Codec::ROQ_FT50>{});   break;
        case Codec::ROQ_FT60:   fn(std::integral_constant<Codec, Codec::ROQ_FT60>{});   break;
        case Codec::ROQ_PLAIN8: fn(std::integral_constant<Codec, Codec::ROQ_PLAIN8>{}); break;
        default: throw std::runtime_error("Unsupported codec in ROQ-FT dispatch");
    }
}

} // namespace

void get_ft_act_scratch_ptrs(int dev, size_t need_elems, size_t need_rows,
                             int8_t*& out_x_i8, float*& out_x_scale, float*& out_x_sum) {
    auto& sc = get_ft_act_scratch(dev, need_elems, need_rows);
    out_x_i8    = sc.d_x_i8;
    out_x_scale = sc.d_x_scale;
    out_x_sum   = sc.d_x_sum;
}

uint64_t get_ft_act_scratch_gen(int dev) {
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(g_ft_scratch_mtx[dev]);
    return g_ft_scratch[dev].gen;
}

void launch_ft_quantize_act_i8(const void* x, int8_t* x_i8, float* x_scale, float* x_sum,
                               int M, int K, uint32_t in_fwht_seed, bool x_is_fp16,
                               hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    if (M <= 64 && K <= 16384 && (K & 127) == 0) {
        if (x_is_fp16) {
            hipLaunchKernelGGL((ft_quantize_act_i8_m1_kernel<true>), dim3(static_cast<uint32_t>(M)), dim3(512), 0, stream,
                               x, x_i8, x_scale, x_sum, K, in_fwht_seed);
        } else {
            hipLaunchKernelGGL((ft_quantize_act_i8_m1_kernel<false>), dim3(static_cast<uint32_t>(M)), dim3(512), 0, stream,
                               x, x_i8, x_scale, x_sum, K, in_fwht_seed);
        }
        return;
    }
    if (x_is_fp16) {
        hipLaunchKernelGGL((ft_quantize_act_i8_kernel<true>), dim3(M), dim3(256), 0, stream,
                           x, x_i8, x_scale, x_sum, M, K, in_fwht_seed);
    } else {
        hipLaunchKernelGGL((ft_quantize_act_i8_kernel<false>), dim3(M), dim3(256), 0, stream,
                           x, x_i8, x_scale, x_sum, M, K, in_fwht_seed);
    }
}

void launch_roq_ft_gemv_m1_fused_postnorm_quant(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                                                const void* w_payload, int H, int K, Codec codec,
                                                uint32_t out_fwht_seed,
                                                float* d_res, const float* d_post_w, const float* d_next_w,
                                                float* d_norm_out,
                                                int8_t* next_x_i8, float* next_x_scale, float* next_x_sum,
                                                float eps, uint32_t next_in_fwht_seed,
                                                hipStream_t stream) {
    const uint32_t gx = static_cast<uint32_t>((H + 127) / 128);
    const int n_tc = K >> 4;
    // kblocks=4 (64 blocks = all 64 CUs!) for small K <= 2048 so split_i32 fits 100% in 32 KB L0!
    // kblocks=8 (128 blocks = 2 waves/CU) for large K > 2048 (e.g. mlp_w2 K=7680)!
    int kblocks = (gx <= 24) ? 4 : 2;
    if (gx <= 16 && n_tc >= 256) kblocks = 8;
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, 0, 0, static_cast<size_t>(kblocks) * H);
    const FtCodecSpec spec = get_ft_spec(codec);
    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        hipLaunchKernelGGL((roq_ft_gemv_splitk_s1_m1_kernel<C>),
                           dim3(gx, static_cast<uint32_t>(kblocks)), dim3(256), 0, stream,
                           x_i8, w_payload, sc.d_split_i32, H, K, kblocks);
    });
    if (H <= 2048) {
        hipLaunchKernelGGL((roq_ft_splitk_s2_postnorm_nextnorm_quant_m1_kernel<1>),
                           dim3(1), dim3(512), 0, stream,
                           sc.d_split_i32, static_cast<const float*>(w_payload), x_scale, x_sum,
                           H, kblocks, spec.centre, spec.unit, out_fwht_seed,
                           d_res, d_post_w, d_next_w, d_norm_out,
                           next_x_i8, next_x_scale, next_x_sum, eps, next_in_fwht_seed);
    } else {
        hipLaunchKernelGGL((roq_ft_splitk_s2_postnorm_nextnorm_quant_m1_kernel<8>),
                           dim3(1), dim3(512), 0, stream,
                           sc.d_split_i32, static_cast<const float*>(w_payload), x_scale, x_sum,
                           H, kblocks, spec.centre, spec.unit, out_fwht_seed,
                           d_res, d_post_w, d_next_w, d_norm_out,
                           next_x_i8, next_x_scale, next_x_sum, eps, next_in_fwht_seed);
    }
}

void launch_roq_ft_gemv_m1_fused_swiglu_quant(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                                              const void* w_gu_payload, int I, int K, Codec codec,
                                              uint32_t gu_out_fwht_seed,
                                              int8_t* out_x_i8, float* out_x_scale, float* out_x_sum,
                                              uint32_t w2_in_fwht_seed, hipStream_t stream) {
    const int N2 = 2 * I;
    const uint32_t gx = static_cast<uint32_t>((N2 + 127) / 128);
    const int n_tc = K >> 4;
    int kblocks = (gx <= 64 && n_tc >= 64) ? 4 : 2;
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, 0, 0, static_cast<size_t>(kblocks) * N2);
    const FtCodecSpec spec = get_ft_spec(codec);
    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        hipLaunchKernelGGL((roq_ft_gemv_splitk_s1_m1_kernel<C>),
                           dim3(gx, static_cast<uint32_t>(kblocks)), dim3(256), 0, stream,
                           x_i8, w_gu_payload, sc.d_split_i32, N2, K, kblocks);
    });
    hipLaunchKernelGGL(roq_ft_splitk_s2_swiglu_quant_m1_kernel,
                       dim3(1), dim3(1024), 0, stream,
                       sc.d_split_i32, static_cast<const float*>(w_gu_payload), x_scale, x_sum,
                       I, kblocks, spec.centre, spec.unit, gu_out_fwht_seed,
                       out_x_i8, out_x_scale, out_x_sum, w2_in_fwht_seed);
}

void launch_roq_ft_gemv_i8(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                           const void* w_payload, float* y,
                           int M, int N, int K, Codec codec, hipStream_t stream,
                           bool accumulate, uint32_t out_fwht_seed, float epilogue_silu_scale,
                           int y_stride) {
    const int ld_y = (y_stride > 0) ? y_stride : N;
    const uint32_t gx = static_cast<uint32_t>((N + 127) / 128);
    const int n_tc = K >> 4;

    // Multi-Block Split-K for M==1 & small N <= 6144 (gx <= 48): ZERO LDS, saturates all 64 R9700 CUs!
    // Larger N (gx > 48) already fills >= 52 CUs in 1 launch via intra-block Split-K (avoiding Stage-2 launch overhead).
    // Note: for M==1 only row 0 is written (y + col), so y_stride/ld_y does not restrict Stage-2!
    if (M == 1 && gx <= 48 && n_tc >= 32) {
        int kblocks = (gx <= 24) ? 4 : 2;
        if (gx <= 8 && n_tc >= 64)       kblocks = 16; // tiny wk/wv (gx=2..8) -> 32..128 blocks across all CUs!
        else if (gx <= 16 && n_tc >= 64) kblocks = 8;  // 16 x 8 = 128 blocks -> 2 full waves on 64 CUs!
        int dev = 0;
        (void)hipGetDevice(&dev);
        auto& sc = get_ft_act_scratch(dev, 0, 0, static_cast<size_t>(kblocks) * N);
        const FtCodecSpec spec = get_ft_spec(codec);
        dispatch_ft_codec(codec, [&](auto c_tag) {
            constexpr Codec C = decltype(c_tag)::value;
            hipLaunchKernelGGL((roq_ft_gemv_splitk_s1_m1_kernel<C>),
                               dim3(gx, static_cast<uint32_t>(kblocks)), dim3(256), 0, stream,
                               x_i8, w_payload, sc.d_split_i32, N, K, kblocks);
        });
        hipLaunchKernelGGL(roq_ft_gemv_splitk_s2_m1_kernel,
                           dim3(gx), dim3(32), 0, stream,
                           sc.d_split_i32, static_cast<const float*>(w_payload), x_scale, x_sum, y,
                           N, kblocks, spec.centre, spec.unit, accumulate, out_fwht_seed, epilogue_silu_scale);
        return;
    }

    // Intra-block Split-K for M > 1 or medium-to-large N (including mlp_gate_up gx=120 -> 16 waves/CU!)
    int ksplit = 1;
    if (gx <= 64 && n_tc >= 16)       ksplit = 4;
    else if (gx <= 128 && n_tc >= 16) ksplit = 2;

    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        auto run_mt_ks = [&](auto mt_tag, auto ks_tag) {
            constexpr int MT = decltype(mt_tag)::value;
            constexpr int KS = decltype(ks_tag)::value;
            uint32_t gy = static_cast<uint32_t>((M + MT - 1) / MT);
            dim3 grid(gx, gy);
            hipLaunchKernelGGL((roq_ft_gemv_intra_kernel<C, MT, KS>), grid, dim3(256 * KS), 0, stream,
                               x_i8, x_scale, x_sum, w_payload, y, M, N, K, ld_y,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
        };
        auto run_mt = [&](auto mt_tag) {
            if (ksplit == 4)      run_mt_ks(mt_tag, std::integral_constant<int, 4>{});
            else if (ksplit == 2) run_mt_ks(mt_tag, std::integral_constant<int, 2>{});
            else                  run_mt_ks(mt_tag, std::integral_constant<int, 1>{});
        };
        if (M == 1)      run_mt(std::integral_constant<int, 1>{});
        else if (M == 2) run_mt(std::integral_constant<int, 2>{});
        else             run_mt(std::integral_constant<int, 4>{});
    });
}

void launch_roq_ft_gemm_wmma_i8(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                                const void* w_payload, float* y,
                                int M, int N, int K, Codec codec, hipStream_t stream,
                                bool accumulate, uint32_t out_fwht_seed, float epilogue_silu_scale,
                                int y_stride) {
    const int ld_y = (y_stride > 0) ? y_stride : N;
    const uint32_t gx = static_cast<uint32_t>((N + 127) / 128);
    const int n_tc = K >> 4;
    // Fast BM=16 register-direct (+ Split-K) WMMA for M = 5..16 (zero sB LDS, zero wasted warps, 64/64 CU saturation!)
    if (M <= 16) {
        if (M <= 4) {
            launch_roq_ft_gemv_i8(x_i8, x_scale, x_sum, w_payload, y, M, N, K, codec, stream,
                                  accumulate, out_fwht_seed, epilogue_silu_scale, ld_y);
            return;
        }
        int kblocks = 1;
        if (gx <= 24)                      kblocks = 8;
        else if (gx <= 44)                 kblocks = 4;
        else if (gx <= 64 && n_tc > 128)   kblocks = 2; // gx=52 K=2048 (wo) stays direct (zero split_i32 traffic!)
        else if (gx <= 96 && n_tc > 256)   kblocks = 2;
        while (kblocks > 1 && n_tc < kblocks * 4) kblocks >>= 1;
        while (kblocks > 1 && static_cast<size_t>(kblocks) * M * N > 4ull * 1024ull * 1024ull) kblocks >>= 1;

        if (kblocks > 1) {
            int dev = 0;
            (void)hipGetDevice(&dev);
            auto& sc = get_ft_act_scratch(dev, 0, 0, static_cast<size_t>(kblocks) * M * N);
            const FtCodecSpec spec = get_ft_spec(codec);
            dispatch_ft_codec(codec, [&](auto c_tag) {
                constexpr Codec C = decltype(c_tag)::value;
                hipLaunchKernelGGL((roq_ft_gemm_wmma_m16_splitk_s1_kernel<C>),
                                   dim3(gx, static_cast<uint32_t>(kblocks)), dim3(256), 0, stream,
                                   x_i8, w_payload, sc.d_split_i32, M, N, K, kblocks);
            });
            hipLaunchKernelGGL(roq_ft_gemm_wmma_m16_splitk_s2_kernel,
                               dim3(gx, static_cast<uint32_t>(M)), dim3(32), 0, stream,
                               sc.d_split_i32, static_cast<const float*>(w_payload), x_scale, x_sum, y,
                               M, N, ld_y, kblocks, spec.centre, spec.unit,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
            return;
        }
        dispatch_ft_codec(codec, [&](auto c_tag) {
            constexpr Codec C = decltype(c_tag)::value;
            hipLaunchKernelGGL((roq_ft_gemm_wmma_m16_direct_kernel<C>), dim3(gx, 1), dim3(256), 0, stream,
                               x_i8, x_scale, x_sum, w_payload, y, M, N, K, ld_y,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
        });
        return;
    }
    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        const uint32_t gy128 = static_cast<uint32_t>((M + 127) / 128);
        const uint32_t gy64  = static_cast<uint32_t>((M + 63) / 64);
        const uint32_t gy32  = static_cast<uint32_t>((M + 31) / 32);
        const uint32_t gy16  = static_cast<uint32_t>((M + 15) / 16);
        if (M >= 96 && static_cast<size_t>(gx) * gy128 >= 128) {
            // BM=128 cooperative-sB WMMA: 2x fewer weight loads & >= 2 WGs/CU (SCR=0B)!
            const dim3 grid(gx, gy128);
            hipLaunchKernelGGL((roq_ft_gemm_wmma_tpl_kernel<C, 4>), grid, dim3(256), 0, stream,
                               x_i8, x_scale, x_sum, w_payload, y, M, N, K, ld_y,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
        } else if (M > 48 && static_cast<size_t>(gx) * gy64 >= 64) {
            // BM=64 cooperative-sB WMMA: balanced CU saturation on TP=2 wq/wg at M=512 (128 blocks)!
            const dim3 grid(gx, gy64);
            hipLaunchKernelGGL((roq_ft_gemm_wmma_tpl_kernel<C, 2>), grid, dim3(256), 0, stream,
                               x_i8, x_scale, x_sum, w_payload, y, M, N, K, ld_y,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
        } else if (gx <= 4 && static_cast<size_t>(gx) * gy32 < 64 && gy16 >= 4) {
            // Narrow-N prefill (e.g. TP=2 wkv N=256, M=512): BM=16 register-direct doubles CU saturation (32 -> 64 blocks)!
            const dim3 grid(gx, gy16);
            hipLaunchKernelGGL((roq_ft_gemm_wmma_m16_direct_kernel<C>), grid, dim3(256), 0, stream,
                               x_i8, x_scale, x_sum, w_payload, y, M, N, K, ld_y,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
        } else {
            const dim3 grid(gx, gy32);
            hipLaunchKernelGGL((roq_ft_gemm_wmma_tpl_kernel<C, 1>), grid, dim3(256), 0, stream,
                               x_i8, x_scale, x_sum, w_payload, y, M, N, K, ld_y,
                               accumulate, out_fwht_seed, epilogue_silu_scale);
        }
    });
}

void launch_roq_ft_linear(const void* x, const void* w_payload, float* y,
                          int M, int N, int K, Codec codec, hipStream_t stream,
                          bool accumulate, uint32_t in_fwht_seed, uint32_t out_fwht_seed,
                          bool x_is_fp16, float epilogue_silu_scale, int y_stride) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, static_cast<size_t>(M) * K, static_cast<size_t>(M));
    launch_ft_quantize_act_i8(x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                              M, K, in_fwht_seed, x_is_fp16, stream);
    if (M <= 4) {
        launch_roq_ft_gemv_i8(sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, w_payload, y,
                              M, N, K, codec, stream, accumulate, out_fwht_seed, epilogue_silu_scale, y_stride);
    } else {
        launch_roq_ft_gemm_wmma_i8(sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, w_payload, y,
                                   M, N, K, codec, stream, accumulate, out_fwht_seed, epilogue_silu_scale, y_stride);
    }
}

void launch_roq_ft_linear_reuse(const void* x, int M, int K, uint32_t in_fwht_seed,
                                int num_projs,
                                const void* const* w_payloads,
                                float* const* y_outs,
                                const int* N_outs,
                                const Codec* codecs,
                                const uint32_t* out_fwht_seeds,
                                hipStream_t stream,
                                int y_stride) {
    if (num_projs <= 0 || M <= 0) return;
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, static_cast<size_t>(M) * K, static_cast<size_t>(M));
    launch_ft_quantize_act_i8(x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                              M, K, in_fwht_seed, false, stream);
    for (int i = 0; i < num_projs; ++i) {
        if (M <= 4) {
            launch_roq_ft_gemv_i8(sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, w_payloads[i], y_outs[i],
                                  M, N_outs[i], K, codecs[i], stream, false, out_fwht_seeds[i], 0.0f, y_stride);
        } else {
            launch_roq_ft_gemm_wmma_i8(sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, w_payloads[i], y_outs[i],
                                       M, N_outs[i], K, codecs[i], stream, false, out_fwht_seeds[i], 0.0f, y_stride);
        }
    }
}

void launch_roq_ft_qkvg_fused_m1(const float* x, int K, uint32_t in_fwht_seed,
                                 const void* wq, int nq, Codec cq, uint32_t oq,
                                 const void* wkv, int nkv, Codec ckv, uint32_t okv,
                                 const void* wg, int ng, Codec cg, uint32_t og,
                                 float* y_qkvg, hipStream_t stream) {
    if (cq != cg || (ckv != Codec::ROQ_PLAIN8 && ckv != Codec::ROQ_FT60 && ckv != Codec::ROQ_FT50 && ckv != Codec::ROQ_FT40)) {
        const void* ws[3] = {wq, wkv, wg};
        float* ys[3]      = {y_qkvg, y_qkvg + nq, y_qkvg + nq + nkv};
        const int ns[3]   = {nq, nkv, ng};
        const Codec cs[3] = {cq, ckv, cg};
        const uint32_t os[3] = {oq, okv, og};
        launch_roq_ft_linear_reuse(x, 1, K, in_fwht_seed, 3, ws, ys, ns, cs, os, stream, nq + nkv + ng);
        return;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, static_cast<size_t>(K), 1);
    launch_ft_quantize_act_i8(x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, 1, K, in_fwht_seed, false, stream);
    const uint32_t tot_blks = static_cast<uint32_t>(((nq + 127) >> 7) + ((nkv + 127) >> 7) + ((ng + 127) >> 7));
    dispatch_ft_codec(cq, [&](auto c_tag) {
        constexpr Codec CQG = decltype(c_tag)::value;
        auto run_kv = [&](auto kv_tag) {
            constexpr Codec CKV = decltype(kv_tag)::value;
            hipLaunchKernelGGL((roq_ft_qkvg_fused_m1_kernel<CQG, CKV, 4>),
                               dim3(tot_blks), dim3(1024), 0, stream,
                               sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                               wq, nq, oq, wkv, nkv, okv, wg, ng, og, y_qkvg, K);
        };
        if (ckv == Codec::ROQ_PLAIN8)    run_kv(std::integral_constant<Codec, Codec::ROQ_PLAIN8>{});
        else if (ckv == Codec::ROQ_FT60) run_kv(std::integral_constant<Codec, Codec::ROQ_FT60>{});
        else if (ckv == Codec::ROQ_FT50) run_kv(std::integral_constant<Codec, Codec::ROQ_FT50>{});
        else                             run_kv(std::integral_constant<Codec, Codec::ROQ_FT40>{});
    });
}

void launch_roq_ft_qkvg_fused_wmma_m16(const float* x, int M, int K, uint32_t in_fwht_seed,
                                       const void* wq, int nq, Codec cq, uint32_t oq,
                                       const void* wkv, int nkv, Codec ckv, uint32_t okv,
                                       const void* wg, int ng, Codec cg, uint32_t og,
                                       float* y_qkvg, hipStream_t stream) {
    if (M < 5 || M > 16 || cq != cg ||
        (ckv != Codec::ROQ_PLAIN8 && ckv != Codec::ROQ_FT60 && ckv != Codec::ROQ_FT50 && ckv != Codec::ROQ_FT40)) {
        const void* ws[3]    = {wq, wkv, wg};
        float* ys[3]         = {y_qkvg, y_qkvg + nq, y_qkvg + nq + nkv};
        const int ns[3]      = {nq, nkv, ng};
        const Codec cs[3]    = {cq, ckv, cg};
        const uint32_t os[3] = {oq, okv, og};
        launch_roq_ft_linear_reuse(x, M, K, in_fwht_seed, 3, ws, ys, ns, cs, os, stream, nq + nkv + ng);
        return;
    }
    const uint32_t tot_blks = static_cast<uint32_t>(((nq + 127) >> 7) + ((nkv + 127) >> 7) + ((ng + 127) >> 7));
    const int N_tot = nq + nkv + ng;
    const int n_tc  = K >> 4;
    int kblocks = (tot_blks <= 48) ? 4 : 2;
    while (kblocks > 1 && n_tc < kblocks * 4) kblocks >>= 1;
    while (kblocks > 1 && static_cast<size_t>(kblocks) * M * N_tot > 4ull * 1024ull * 1024ull) kblocks >>= 1;

    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, static_cast<size_t>(M) * K, static_cast<size_t>(M),
                                  static_cast<size_t>(kblocks) * M * N_tot);
    launch_ft_quantize_act_i8(x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, M, K, in_fwht_seed, false, stream);

    const FtCodecSpec sqg = get_ft_spec(cq);
    const FtCodecSpec skv = get_ft_spec(ckv);
    dispatch_ft_codec(cq, [&](auto c_tag) {
        constexpr Codec CQG = decltype(c_tag)::value;
        auto run_kv = [&](auto kv_tag) {
            constexpr Codec CKV = decltype(kv_tag)::value;
            hipLaunchKernelGGL((roq_ft_qkvg_fused_wmma_m16_s1_kernel<CQG, CKV>),
                               dim3(tot_blks, static_cast<uint32_t>(kblocks)), dim3(256), 0, stream,
                               sc.d_x_i8, wq, nq, wkv, nkv, wg, ng, sc.d_split_i32, M, K, kblocks);
        };
        if (ckv == Codec::ROQ_PLAIN8)    run_kv(std::integral_constant<Codec, Codec::ROQ_PLAIN8>{});
        else if (ckv == Codec::ROQ_FT60) run_kv(std::integral_constant<Codec, Codec::ROQ_FT60>{});
        else if (ckv == Codec::ROQ_FT50) run_kv(std::integral_constant<Codec, Codec::ROQ_FT50>{});
        else                             run_kv(std::integral_constant<Codec, Codec::ROQ_FT40>{});
    });
    hipLaunchKernelGGL(roq_ft_qkvg_fused_wmma_m16_s2_kernel,
                       dim3(tot_blks, static_cast<uint32_t>(M)), dim3(32), 0, stream,
                       sc.d_split_i32, sc.d_x_scale, sc.d_x_sum,
                       static_cast<const float*>(wq), nq, sqg.centre, sqg.unit, oq,
                       static_cast<const float*>(wkv), nkv, skv.centre, skv.unit, okv,
                       static_cast<const float*>(wg), ng, og,
                       y_qkvg, M, kblocks);
}

void launch_roq_ft_3proj_fused_m1(const float* x, int K, uint32_t in_fwht_seed,
                                  const void* w0, int n0, Codec c0, uint32_t o0, float* y0,
                                  const void* w1, int n1, Codec c1, uint32_t o1, float* y1,
                                  const void* w2, int n2, Codec c2, uint32_t o2, float* y2,
                                  hipStream_t stream) {
    if (c0 != c1 || c0 != c2 || !is_ft_codec(c0) || (K & 63) != 0) {
        const void* ws[3] = {w0, w1, w2};
        float* ys[3]      = {y0, y1, y2};
        const int ns[3]   = {n0, n1, n2};
        const Codec cs[3] = {c0, c1, c2};
        const uint32_t os[3] = {o0, o1, o2};
        launch_roq_ft_linear_reuse(x, 1, K, in_fwht_seed, 3, ws, ys, ns, cs, os, stream);
        return;
    }
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, static_cast<size_t>(K), 1);
    launch_ft_quantize_act_i8(x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, 1, K, in_fwht_seed, false, stream);
    const uint32_t tot_blks = static_cast<uint32_t>(((n0 + 127) >> 7) + ((n1 + 127) >> 7) + ((n2 + 127) >> 7));
    dispatch_ft_codec(c0, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        if (tot_blks <= 96) {
            hipLaunchKernelGGL((roq_ft_3proj_fused_m1_kernel<C, 4>),
                               dim3(tot_blks), dim3(1024), 0, stream,
                               sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                               w0, n0, o0, y0, w1, n1, o1, y1, w2, n2, o2, y2, K);
        } else {
            hipLaunchKernelGGL((roq_ft_3proj_fused_m1_kernel<C, 2>),
                               dim3(tot_blks), dim3(512), 0, stream,
                               sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                               w0, n0, o0, y0, w1, n1, o1, y1, w2, n2, o2, y2, K);
        }
    });
}

void launch_roq_ft_lm_head_argmax(const float* x, const void* w_payload, Codec codec,
                                  uint32_t in_fwht_seed, uint32_t out_fwht_seed,
                                  int M, int V, int K,
                                  float* d_blk_vals, int32_t* d_blk_idx,
                                  float* d_out_val, int32_t* d_out_idx,
                                  hipStream_t stream) {
    if (M <= 0 || V <= 0) return;
    int dev = 0;
    (void)hipGetDevice(&dev);
    auto& sc = get_ft_act_scratch(dev, static_cast<size_t>(M) * K, static_cast<size_t>(M));
    launch_ft_quantize_act_i8(x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                              M, K, in_fwht_seed, false, stream);
    const int num_blks = (V + 127) / 128;
    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        auto run_mt = [&](auto mt_tag) {
            constexpr int MT = decltype(mt_tag)::value;
            const dim3 grid(static_cast<uint32_t>(num_blks), static_cast<uint32_t>((M + MT - 1) / MT));
            hipLaunchKernelGGL((roq_ft_lm_head_argmax_stage1_kernel<C, MT>), grid, dim3(256), 0, stream,
                               sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, w_payload,
                               d_blk_vals, d_blk_idx, M, V, K, out_fwht_seed);
        };
        if (M == 1)      run_mt(std::integral_constant<int, 1>{});
        else if (M == 2) run_mt(std::integral_constant<int, 2>{});
        else if (M == 3) run_mt(std::integral_constant<int, 3>{});
        else if (M == 4 || M == 8) run_mt(std::integral_constant<int, 4>{});
        else             run_mt(std::integral_constant<int, 5>{});
    });
    hipLaunchKernelGGL(roq_ft_argmax_stage2_kernel, dim3(static_cast<uint32_t>(M)), dim3(256), 0, stream,
                       d_blk_vals, d_blk_idx, d_out_val, d_out_idx, num_blks);
}

void launch_ft_fwht128_cols(const float* in_w, float* out_w, int N, int K,
                            uint32_t out_seed, bool inverse, hipStream_t stream) {
    const int N128 = N & ~127;
    if (out_seed == 0u || N128 <= 0) return;
    dim3 grid(static_cast<uint32_t>((K + 7) / 8), static_cast<uint32_t>(N128 >> 7));
    hipLaunchKernelGGL(ft_fwht128_cols_kernel, grid, dim3(256), 0, stream,
                       in_w, out_w, N128, K, out_seed, inverse);
    if (in_w != out_w && N > N128) {
        ROQ_HIP_CHECK(hipMemcpyAsync(out_w + static_cast<size_t>(N128) * K,
                                     in_w + static_cast<size_t>(N128) * K,
                                     static_cast<size_t>(N - N128) * K * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream));
    }
}

void launch_ft_dequant_to_f32(const void* w_payload, float* out_fp32,
                              int N, int K, Codec codec,
                              uint32_t in_fwht_seed, uint32_t out_fwht_seed,
                              hipStream_t stream) {
    const int n_tiles = (N >> 4) * (K >> 4);
    dim3 grid(static_cast<uint32_t>((n_tiles + 7) / 8));
    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        hipLaunchKernelGGL((ft_dequant_rotated_kernel<C>), grid, dim3(256), 0, stream,
                           w_payload, out_fp32, N, K);
    });
    if (out_fwht_seed != 0u) {
        launch_ft_fwht128_cols(out_fp32, out_fp32, N, K, out_fwht_seed, /*inverse=*/true, stream);
    }
    if (in_fwht_seed != 0u) {
        launch_fwht128_rademacher(out_fp32, out_fp32, N, K, in_fwht_seed, /*inverse=*/true, stream);
    }
}

// ============================================================================
// 5. Universal ROQ v4 Algebraic Trellis MoE Kernels (All 4 Architectures + DeepSeek-V4.1!)
//    - Supports SWIGLU (Qwen4), RELU2_CLAMP (Mistral5), SITU (Inkling2), SWIGLU_CLAMP (DeepSeek-V4.1)
//    - Supports homogeneous ROQ-FT15..FT60/PLAIN8 AND EXPERT_MIXED (per-expert ExpertSlice table)
//    - Uses coalesced 1..2 warp-load + __shfl decode + v_dot4_i32_iu8 + optional 2-sided FWHT-128!
// ============================================================================
namespace {

__device__ __forceinline__ float ft_safe_tanh(float x) {
    float c = fmaxf(-15.0f, fminf(15.0f, x));
    return tanhf(c);
}

__device__ __forceinline__ float ft_apply_moe_act(float g, float u, FtMoeAct act, float p0, float p1) {
    if (act == FtMoeAct::SWIGLU) {
        float sig = 1.0f / (1.0f + __expf(-g));
        return (g * sig) * u;
    } else if (act == FtMoeAct::RELU2_CLAMP) {
        float v = fmaxf(0.0f, g);
        if (p0 > 0.0f) v = fminf(v, p0);
        return v * v;
    } else if (act == FtMoeAct::SITU) {
        float sig = 1.0f / (1.0f + __expf(-g));
        float g_term = p0 * ft_safe_tanh(g / p0) * sig;
        float u_term = p1 * ft_safe_tanh(u / p1);
        return g_term * u_term;
    } else { // SWIGLU_CLAMP (DeepSeek-V4.1: limit = 10.0)
        float gc = (p0 > 0.0f) ? fminf(g, p0) : g;
        float uc = (p0 > 0.0f) ? fmaxf(-p0, fminf(u, p0)) : u;
        float sig = 1.0f / (1.0f + __expf(-gc));
        return (gc * sig) * uc;
    }
}

template <Codec C>
__device__ __forceinline__ void ft_moe_stage1_compute(const int8_t* __restrict__ x_i8,
                                                      float x_sc, float x_sm,
                                                      const void* __restrict__ w_pay,
                                                      float* __restrict__ act_out_row,
                                                      int blk_n, int rows_total, int I, int K,
                                                      uint32_t out_seed,
                                                      FtMoeAct act, float p0, float p1) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int n_tc = K >> 4;
    const size_t rs_bytes = row_scales_padded_bytes(rows_total, C);
    const float* row_scales = static_cast<const float*>(w_pay);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_pay) + rs_bytes);
    const int32_t* x_u32 = reinterpret_cast<const int32_t*>(x_i8);

    const bool dual_gu = (act != FtMoeAct::RELU2_CLAMP);
    const int block_n = blk_n * 128;
    const int tr_g    = blk_n * 8 + wid;
    const int row_g   = tr_g * 16 + r_loc;
    const int tr_u    = (I >> 4) + tr_g;
    const int row_u   = I + row_g;

    int32_t acc_g = 0, acc_u = 0;
    if (tr_g * 16 < I) {
        const uint32_t* trow_g = tiles_base + static_cast<size_t>(tr_g) * n_tc * W;
        const uint32_t* trow_u = dual_gu ? (tiles_base + static_cast<size_t>(tr_u) * n_tc * W) : nullptr;
        for (int tc = 0; tc < n_tc; ++tc) {
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            const int32_t xv0 = x_u32[xo + 0];
            const int32_t xv1 = x_u32[xo + 1];
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(trow_g + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            acc_g = ft_sudot4_u8_i8(q0, xv0, acc_g);
            acc_g = ft_sudot4_u8_i8(q1, xv1, acc_g);
            if (dual_gu) {
                ft_decode_pair_shfl<C>(trow_u + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
                acc_u = ft_sudot4_u8_i8(q0, xv0, acc_u);
                acc_u = ft_sudot4_u8_i8(q1, xv1, acc_u);
            }
        }
    }
    acc_g += __shfl_xor(acc_g, 16, 32);
    if (dual_gu) acc_u += __shfl_xor(acc_u, 16, 32);

    const float rsg = (row_g < I) ? (row_scales[row_g] * spec.unit * x_sc) : 0.0f;
    const float rsu = (dual_gu && row_g < I) ? (row_scales[row_u] * spec.unit * x_sc) : 0.0f;
    const float vg = (static_cast<float>(acc_g) - spec.centre * x_sm) * rsg;
    const float vu = dual_gu ? ((static_cast<float>(acc_u) - spec.centre * x_sm) * rsu) : 0.0f;

    if (out_seed == 0u || block_n + 128 > I) {
        if (k_half == 0 && row_g < I) {
            act_out_row[row_g] = ft_apply_moe_act(vg, vu, act, p0, p1);
        }
        return;
    }

    __shared__ float s_g[128];
    __shared__ float s_u[128];
    if (k_half == 0) {
        s_g[wid * 16 + r_loc] = vg;
        if (dual_gu) s_u[wid * 16 + r_loc] = vu;
    }
    __syncthreads();

    if (wid == 0) {
        const int lb = lane << 2;
        float g4[4] = {s_g[lb + 0], s_g[lb + 1], s_g[lb + 2], s_g[lb + 3]};
        wave32_fwht128_ft(g4, lane);
        float u4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (dual_gu) {
            u4[0] = s_u[lb + 0]; u4[1] = s_u[lb + 1]; u4[2] = s_u[lb + 2]; u4[3] = s_u[lb + 3];
            wave32_fwht128_ft(u4, lane);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sgn = rademacher_sign(out_seed, static_cast<uint32_t>(lb + i));
            act_out_row[block_n + lb + i] = ft_apply_moe_act(g4[i] * sgn, u4[i] * sgn, act, p0, p1);
        }
    }
}

template <Codec C>
__device__ __forceinline__ void ft_moe_stage2_compute(const int8_t* __restrict__ act_i8,
                                                      float a_sc, float a_sm,
                                                      const void* __restrict__ w2_pay,
                                                      float* __restrict__ y_tok_out,
                                                      float weight,
                                                      int blk_n, int N_out, int I,
                                                      uint32_t out_seed) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int n_tc = I >> 4;
    const size_t rs_bytes = row_scales_padded_bytes(N_out, C);
    const float* row_scales = static_cast<const float*>(w2_pay);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w2_pay) + rs_bytes);
    const int32_t* a_u32 = reinterpret_cast<const int32_t*>(act_i8);

    const int block_n = blk_n * 128;
    const int tr      = blk_n * 8 + wid;
    const int row     = tr * 16 + r_loc;

    int32_t acc = 0;
    if (tr * 16 < N_out) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        for (int tc = 0; tc < n_tc; ++tc) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            acc = ft_sudot4_u8_i8(q0, a_u32[xo + 0], acc);
            acc = ft_sudot4_u8_i8(q1, a_u32[xo + 1], acc);
        }
    }
    acc += __shfl_xor(acc, 16, 32);

    const float rs_u = (row < N_out) ? (row_scales[row] * spec.unit * a_sc * weight) : 0.0f;
    const float val = (static_cast<float>(acc) - spec.centre * a_sm) * rs_u;

    if (out_seed == 0u || block_n + 128 > N_out) {
        if (k_half == 0 && row < N_out) {
            atomicAdd(y_tok_out + row, val);
        }
        return;
    }

    __shared__ float s_out[128];
    if (k_half == 0) s_out[wid * 16 + r_loc] = val;
    __syncthreads();

    if (wid == 0) {
        const int lb = lane << 2;
        float v4[4] = {s_out[lb + 0], s_out[lb + 1], s_out[lb + 2], s_out[lb + 3]};
        wave32_fwht128_ft(v4, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            atomicAdd(y_tok_out + block_n + lb + i, v4[i] * rademacher_sign(out_seed, static_cast<uint32_t>(lb + i)));
        }
    }
}

__device__ __forceinline__ void ft_moe_resolve_expert(const void* payload, Codec top_codec,
                                                      int local_e, int rows, int cols,
                                                      const void*& out_ptr, Codec& out_codec) {
    if (top_codec != Codec::EXPERT_MIXED) {
        size_t eb = matrix_payload_bytes(rows, cols, top_codec);
        out_ptr = static_cast<const uint8_t*>(payload) + static_cast<size_t>(local_e) * eb;
        out_codec = top_codec;
        return;
    }
    const ExpertSlice* slices = reinterpret_cast<const ExpertSlice*>(payload);
    out_ptr = static_cast<const uint8_t*>(payload) + slices[local_e].rel_offset;
    out_codec = static_cast<Codec>(slices[local_e].codec);
}

__global__ __launch_bounds__(256)
void roq_ft_moe_stage1_kernel(const int8_t* __restrict__ x_i8,
                              const float* __restrict__ x_scale,
                              const float* __restrict__ x_sum,
                              const int32_t* __restrict__ topk_ids,
                              const void* __restrict__ w1_payload,
                              Codec w1_codec,
                              float* __restrict__ act_out,
                              int T, int K, int I,
                              int expert_start, int local_experts, int top_k,
                              uint32_t out_seed, FtMoeAct act, float p0, float p1) {
    const int tk = blockIdx.y;
    if (tk >= T * top_k) return;
    const int t = tk / top_k;
    const int eid = topk_ids[tk];
    const int le = eid - expert_start;
    if (le < 0 || le >= local_experts) return;

    const int rows_w1 = (act == FtMoeAct::RELU2_CLAMP) ? I : (2 * I);
    const void* w_ptr = nullptr;
    Codec ec = Codec::ROQ_FT25;
    ft_moe_resolve_expert(w1_payload, w1_codec, le, rows_w1, K, w_ptr, ec);

    const int8_t* x_row = x_i8 + static_cast<size_t>(t) * K;
    float* dst_row = act_out + static_cast<size_t>(tk) * I;
    const int blk_n = blockIdx.x;
    const float xs = x_scale[t];
    const float xm = x_sum[t];

    switch (ec) {
        case Codec::ROQ_FT15:   ft_moe_stage1_compute<Codec::ROQ_FT15>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT175:  ft_moe_stage1_compute<Codec::ROQ_FT175>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT20:   ft_moe_stage1_compute<Codec::ROQ_FT20>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT25:   ft_moe_stage1_compute<Codec::ROQ_FT25>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT30:   ft_moe_stage1_compute<Codec::ROQ_FT30>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT35:   ft_moe_stage1_compute<Codec::ROQ_FT35>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT40:   ft_moe_stage1_compute<Codec::ROQ_FT40>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT50:   ft_moe_stage1_compute<Codec::ROQ_FT50>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_FT60:   ft_moe_stage1_compute<Codec::ROQ_FT60>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        case Codec::ROQ_PLAIN8: ft_moe_stage1_compute<Codec::ROQ_PLAIN8>(x_row, xs, xm, w_ptr, dst_row, blk_n, rows_w1, I, K, out_seed, act, p0, p1); break;
        default: break;
    }
}

__global__ __launch_bounds__(256)
void roq_ft_moe_stage2_kernel(const int8_t* __restrict__ act_i8,
                              const float* __restrict__ act_scale,
                              const float* __restrict__ act_sum,
                              const int32_t* __restrict__ topk_ids,
                              const float* __restrict__ topk_weights,
                              const void* __restrict__ w2_payload,
                              Codec w2_codec,
                              float* __restrict__ y_out,
                              int T, int N_out, int I,
                              int expert_start, int local_experts, int top_k,
                              uint32_t out_seed) {
    const int tk = blockIdx.y;
    if (tk >= T * top_k) return;
    const int t = tk / top_k;
    const int eid = topk_ids[tk];
    const int le = eid - expert_start;
    if (le < 0 || le >= local_experts) return;

    const void* w_ptr = nullptr;
    Codec ec = Codec::ROQ_FT25;
    ft_moe_resolve_expert(w2_payload, w2_codec, le, N_out, I, w_ptr, ec);

    const int8_t* a_row = act_i8 + static_cast<size_t>(tk) * I;
    float* y_row = y_out + static_cast<size_t>(t) * N_out;
    const int blk_n = blockIdx.x;
    const float as = act_scale[tk];
    const float am = act_sum[tk];
    const float w = topk_weights[tk];

    switch (ec) {
        case Codec::ROQ_FT15:   ft_moe_stage2_compute<Codec::ROQ_FT15>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT175:  ft_moe_stage2_compute<Codec::ROQ_FT175>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT20:   ft_moe_stage2_compute<Codec::ROQ_FT20>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT25:   ft_moe_stage2_compute<Codec::ROQ_FT25>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT30:   ft_moe_stage2_compute<Codec::ROQ_FT30>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT35:   ft_moe_stage2_compute<Codec::ROQ_FT35>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT40:   ft_moe_stage2_compute<Codec::ROQ_FT40>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT50:   ft_moe_stage2_compute<Codec::ROQ_FT50>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_FT60:   ft_moe_stage2_compute<Codec::ROQ_FT60>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        case Codec::ROQ_PLAIN8: ft_moe_stage2_compute<Codec::ROQ_PLAIN8>(a_row, as, am, w_ptr, y_row, w, blk_n, N_out, I, out_seed); break;
        default: break;
    }
}

template <Codec C>
__global__ __launch_bounds__(256)
void ft_embed_lookup_kernel(const int32_t* __restrict__ tokens,
                            const void* __restrict__ w_payload,
                            int vocab_size, float* __restrict__ out,
                            int T, int H, uint32_t in_fwht_seed) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int t = blockIdx.x;
    if (t >= T) return;
    int tok = tokens[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const size_t rs_bytes = row_scales_padded_bytes(vocab_size, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const float sc = row_scales[tok] * spec.unit;
    const int tr = tok >> 4;
    const int r_loc = tok & 15;
    const int n_tc = H >> 4;
    const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
    float* dst = out + static_cast<size_t>(t) * H;

    const int n_blk = H >> 7; // 128-dim blocks
    for (int b = wid; b < n_blk; b += 8) {
        const int tc = (b << 3) + (lane >> 2);
        const int step = (r_loc << 2) + (lane & 3);
        const uint32_t q = ft_decode_step_tpl<C>(tile_row + static_cast<size_t>(tc) * W, step);
        float v[4] = {
            (static_cast<float>((q >>  0) & 0xFFu) - spec.centre) * sc,
            (static_cast<float>((q >>  8) & 0xFFu) - spec.centre) * sc,
            (static_cast<float>((q >> 16) & 0xFFu) - spec.centre) * sc,
            (static_cast<float>((q >> 24) & 0xFFu) - spec.centre) * sc
        };
        if (in_fwht_seed != 0u) {
            wave32_fwht128_ft(v, lane);
            const uint32_t lb = static_cast<uint32_t>(lane << 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(in_fwht_seed, lb + static_cast<uint32_t>(i));
        }
        const int col = (b << 7) + (lane << 2);
        *reinterpret_cast<float4*>(dst + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

} // namespace

// Single-codec specialized MoE Stage 1 with KSPLIT (2x occupancy for T==1!) & 4-tile burst prefetch!
template <Codec C, int KSPLIT>
__global__ __launch_bounds__(256 * KSPLIT)
void roq_ft_moe_stage1_tpl_kernel(const int8_t* __restrict__ x_i8,
                                  const float* __restrict__ x_scale,
                                  const float* __restrict__ x_sum,
                                  const int32_t* __restrict__ topk_ids,
                                  const void* __restrict__ w1_payload,
                                  float* __restrict__ act_out,
                                  int T, int K, int I,
                                  int expert_start, int local_experts, int top_k,
                                  uint32_t out_seed, FtMoeAct act, float p0, float p1) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int tk = blockIdx.y;
    if (tk >= T * top_k) return;
    const int t = tk / top_k;
    const int eid = topk_ids[tk];
    const int le = eid - expert_start;
    if (le < 0 || le >= local_experts) return;

    const bool dual_gu = (act != FtMoeAct::RELU2_CLAMP);
    const int rows_total = dual_gu ? (2 * I) : I;
    const size_t eb = matrix_payload_bytes(rows_total, K, C);
    const void* w_pay = static_cast<const uint8_t*>(w1_payload) + static_cast<size_t>(le) * eb;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int tr_loc = wid & 7;
    const int ks_id  = wid >> 3;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int n_tc = K >> 4;
    const int tc_start = (n_tc * ks_id) / KSPLIT;
    const int tc_end   = (n_tc * (ks_id + 1)) / KSPLIT;
    const size_t rs_bytes = row_scales_padded_bytes(rows_total, C);
    const float* row_scales = static_cast<const float*>(w_pay);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_pay) + rs_bytes);
    const int32_t* x_u32 = reinterpret_cast<const int32_t*>(x_i8 + static_cast<size_t>(t) * K);

    const int blk_n   = blockIdx.x;
    const int block_n = blk_n * 128;
    const int tr_g    = blk_n * 8 + tr_loc;
    const int row_g   = tr_g * 16 + r_loc;
    const int tr_u    = (I >> 4) + tr_g;
    const int row_u   = I + row_g;

    int32_t acc_g = 0, acc_u = 0;
    if (tr_g * 16 < I) {
        const uint32_t* trow_g = tiles_base + static_cast<size_t>(tr_g) * n_tc * W;
        const uint32_t* trow_u = dual_gu ? (tiles_base + static_cast<size_t>(tr_u) * n_tc * W) : nullptr;
        int tc = tc_start;
        for (; tc + 3 < tc_end; tc += 4) {
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            const int32_t x0 = x_u32[xo + 0],  x1 = x_u32[xo + 1];
            const int32_t x2 = x_u32[xo + 4],  x3 = x_u32[xo + 5];
            const int32_t x4 = x_u32[xo + 8],  x5 = x_u32[xo + 9];
            const int32_t x6 = x_u32[xo + 12], x7 = x_u32[xo + 13];
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(trow_g + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            acc_g = ft_sudot4_u8_i8(q0[0], x0, acc_g); acc_g = ft_sudot4_u8_i8(q1[0], x1, acc_g);
            acc_g = ft_sudot4_u8_i8(q0[1], x2, acc_g); acc_g = ft_sudot4_u8_i8(q1[1], x3, acc_g);
            acc_g = ft_sudot4_u8_i8(q0[2], x4, acc_g); acc_g = ft_sudot4_u8_i8(q1[2], x5, acc_g);
            acc_g = ft_sudot4_u8_i8(q0[3], x6, acc_g); acc_g = ft_sudot4_u8_i8(q1[3], x7, acc_g);
            if (dual_gu) {
                ft_decode_4tiles_shfl<C>(trow_u + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
                acc_u = ft_sudot4_u8_i8(q0[0], x0, acc_u); acc_u = ft_sudot4_u8_i8(q1[0], x1, acc_u);
                acc_u = ft_sudot4_u8_i8(q0[1], x2, acc_u); acc_u = ft_sudot4_u8_i8(q1[1], x3, acc_u);
                acc_u = ft_sudot4_u8_i8(q0[2], x4, acc_u); acc_u = ft_sudot4_u8_i8(q1[2], x5, acc_u);
                acc_u = ft_sudot4_u8_i8(q0[3], x6, acc_u); acc_u = ft_sudot4_u8_i8(q1[3], x7, acc_u);
            }
        }
        for (; tc < tc_end; ++tc) {
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            const int32_t xv0 = x_u32[xo + 0];
            const int32_t xv1 = x_u32[xo + 1];
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(trow_g + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            acc_g = ft_sudot4_u8_i8(q0, xv0, acc_g);
            acc_g = ft_sudot4_u8_i8(q1, xv1, acc_g);
            if (dual_gu) {
                ft_decode_pair_shfl<C>(trow_u + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
                acc_u = ft_sudot4_u8_i8(q0, xv0, acc_u);
                acc_u = ft_sudot4_u8_i8(q1, xv1, acc_u);
            }
        }
    }
    acc_g += __shfl_xor(acc_g, 16, 32);
    if (dual_gu) acc_u += __shfl_xor(acc_u, 16, 32);

    __shared__ union {
        struct { int32_t kg[KSPLIT][128]; int32_t ku[KSPLIT][128]; } k;
        struct { float   sg[128];         float   su[128];         } f;
    } smem;

    if constexpr (KSPLIT > 1) {
        if (k_half == 0) {
            smem.k.kg[ks_id][tr_loc * 16 + r_loc] = acc_g;
            if (dual_gu) smem.k.ku[ks_id][tr_loc * 16 + r_loc] = acc_u;
        }
        __syncthreads();
        if (ks_id == 0 && k_half == 0) {
            int32_t tg = acc_g, tu = acc_u;
            #pragma unroll
            for (int k = 1; k < KSPLIT; ++k) {
                tg += smem.k.kg[k][tr_loc * 16 + r_loc];
                if (dual_gu) tu += smem.k.ku[k][tr_loc * 16 + r_loc];
            }
            acc_g = tg; acc_u = tu;
        }
        if (out_seed != 0u && block_n + 128 <= I) __syncthreads();
    }

    const float x_sc = x_scale[t];
    const float x_sm = x_sum[t];
    const float rsg = (row_g < I) ? (row_scales[row_g] * spec.unit * x_sc) : 0.0f;
    const float rsu = (dual_gu && row_g < I) ? (row_scales[row_u] * spec.unit * x_sc) : 0.0f;
    const float vg = (static_cast<float>(acc_g) - spec.centre * x_sm) * rsg;
    const float vu = dual_gu ? ((static_cast<float>(acc_u) - spec.centre * x_sm) * rsu) : 0.0f;
    float* act_out_row = act_out + static_cast<size_t>(tk) * I;

    if (out_seed == 0u || block_n + 128 > I) {
        if (ks_id == 0 && k_half == 0 && row_g < I) {
            act_out_row[row_g] = ft_apply_moe_act(vg, vu, act, p0, p1);
        }
        return;
    }

    if (ks_id == 0 && k_half == 0) {
        smem.f.sg[tr_loc * 16 + r_loc] = vg;
        if (dual_gu) smem.f.su[tr_loc * 16 + r_loc] = vu;
    }
    __syncthreads();

    if (wid == 0) {
        const int lb = lane << 2;
        float g4[4] = {smem.f.sg[lb + 0], smem.f.sg[lb + 1], smem.f.sg[lb + 2], smem.f.sg[lb + 3]};
        wave32_fwht128_ft(g4, lane);
        float u4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (dual_gu) {
            u4[0] = smem.f.su[lb + 0]; u4[1] = smem.f.su[lb + 1];
            u4[2] = smem.f.su[lb + 2]; u4[3] = smem.f.su[lb + 3];
            wave32_fwht128_ft(u4, lane);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sgn = rademacher_sign(out_seed, static_cast<uint32_t>(lb + i));
            act_out_row[block_n + lb + i] = ft_apply_moe_act(g4[i] * sgn, u4[i] * sgn, act, p0, p1);
        }
    }
}

// Single-codec specialized MoE Stage 2 with KSPLIT (2x occupancy for T==1!) & 4-tile burst prefetch!
template <Codec C, int KSPLIT>
__global__ __launch_bounds__(256 * KSPLIT)
void roq_ft_moe_stage2_tpl_kernel(const int8_t* __restrict__ act_i8,
                                  const float* __restrict__ act_scale,
                                  const float* __restrict__ act_sum,
                                  const int32_t* __restrict__ topk_ids,
                                  const float* __restrict__ topk_weights,
                                  const void* __restrict__ w2_payload,
                                  float* __restrict__ y_out,
                                  int T, int N_out, int I,
                                  int expert_start, int local_experts, int top_k,
                                  uint32_t out_seed) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int tk = blockIdx.y;
    if (tk >= T * top_k) return;
    const int t = tk / top_k;
    const int eid = topk_ids[tk];
    const int le = eid - expert_start;
    if (le < 0 || le >= local_experts) return;

    const size_t eb = matrix_payload_bytes(N_out, I, C);
    const void* w2_pay = static_cast<const uint8_t*>(w2_payload) + static_cast<size_t>(le) * eb;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int tr_loc = wid & 7;
    const int ks_id  = wid >> 3;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int n_tc = I >> 4;
    const int tc_start = (n_tc * ks_id) / KSPLIT;
    const int tc_end   = (n_tc * (ks_id + 1)) / KSPLIT;
    const size_t rs_bytes = row_scales_padded_bytes(N_out, C);
    const float* row_scales = static_cast<const float*>(w2_pay);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w2_pay) + rs_bytes);
    const int32_t* a_u32 = reinterpret_cast<const int32_t*>(act_i8 + static_cast<size_t>(tk) * I);

    const int blk_n   = blockIdx.x;
    const int block_n = blk_n * 128;
    const int tr      = blk_n * 8 + tr_loc;
    const int row     = tr * 16 + r_loc;

    int32_t acc = 0;
    if (tr * 16 < N_out) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc = tc_start;
        for (; tc + 3 < tc_end; tc += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            acc = ft_sudot4_u8_i8(q0[0], a_u32[xo + 0],  acc);
            acc = ft_sudot4_u8_i8(q1[0], a_u32[xo + 1],  acc);
            acc = ft_sudot4_u8_i8(q0[1], a_u32[xo + 4],  acc);
            acc = ft_sudot4_u8_i8(q1[1], a_u32[xo + 5],  acc);
            acc = ft_sudot4_u8_i8(q0[2], a_u32[xo + 8],  acc);
            acc = ft_sudot4_u8_i8(q1[2], a_u32[xo + 9],  acc);
            acc = ft_sudot4_u8_i8(q0[3], a_u32[xo + 12], acc);
            acc = ft_sudot4_u8_i8(q1[3], a_u32[xo + 13], acc);
        }
        for (; tc < tc_end; ++tc) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            acc = ft_sudot4_u8_i8(q0, a_u32[xo + 0], acc);
            acc = ft_sudot4_u8_i8(q1, a_u32[xo + 1], acc);
        }
    }
    acc += __shfl_xor(acc, 16, 32);

    __shared__ union {
        int32_t kred[KSPLIT][128];
        float   out[128];
    } smem;

    if constexpr (KSPLIT > 1) {
        if (k_half == 0) smem.kred[ks_id][tr_loc * 16 + r_loc] = acc;
        __syncthreads();
        if (ks_id == 0 && k_half == 0) {
            int32_t tot = acc;
            #pragma unroll
            for (int k = 1; k < KSPLIT; ++k) tot += smem.kred[k][tr_loc * 16 + r_loc];
            acc = tot;
        }
        if (out_seed != 0u && block_n + 128 <= N_out) __syncthreads();
    }

    const float rs_u = (row < N_out) ? (row_scales[row] * spec.unit * act_scale[tk] * topk_weights[tk]) : 0.0f;
    const float val  = (static_cast<float>(acc) - spec.centre * act_sum[tk]) * rs_u;
    float* y_tok_out = y_out + static_cast<size_t>(t) * N_out;

    if (out_seed == 0u || block_n + 128 > N_out) {
        if (ks_id == 0 && k_half == 0 && row < N_out) {
            atomicAdd(y_tok_out + row, val);
        }
        return;
    }

    if (ks_id == 0 && k_half == 0) smem.out[tr_loc * 16 + r_loc] = val;
    __syncthreads();

    if (wid == 0) {
        const int lb = lane << 2;
        float v4[4] = {smem.out[lb + 0], smem.out[lb + 1], smem.out[lb + 2], smem.out[lb + 3]};
        wave32_fwht128_ft(v4, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            atomicAdd(y_tok_out + block_n + lb + i, v4[i] * rademacher_sign(out_seed, static_cast<uint32_t>(lb + i)));
        }
    }
}

// ============================================================================
// 5b. 100% GPU-Resident Grouped INT8 WMMA MoE Prefill Pipeline (Zero Host Sync!)
//     - Buckets tokens by expert on GPU, builds a flat M-tile schedule across all
//       local experts, and executes ALL experts concurrently in ONE Cooperative-LDS
//       INT8 WMMA launch per stage + single-pass fused Activation+FWHT+INT8 Quant!
// ============================================================================
__global__ __launch_bounds__(256)
void ft_moe_build_groups_kernel(const int32_t* __restrict__ topk_ids,
                                int n_tk, int expert_start, int local_experts, int BM,
                                int32_t* __restrict__ d_offsets,
                                int32_t* __restrict__ d_cursors,
                                int32_t* __restrict__ d_tile_expert,
                                int32_t* __restrict__ d_tile_m0,
                                int32_t* __restrict__ d_total_tiles) {
    __shared__ int32_t s_cnt[1024];
    __shared__ int32_t s_off[1025];
    __shared__ int32_t s_toff[1025];
    const int tid = threadIdx.x;
    for (int e = tid; e < local_experts; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int tk = tid; tk < n_tk; tk += 256) {
        const int le = topk_ids[tk] - expert_start;
        if (le >= 0 && le < local_experts) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0, t_acc = 0;
        for (int e = 0; e < local_experts; ++e) {
            s_off[e]  = acc;
            s_toff[e] = t_acc;
            const int32_t c = s_cnt[e];
            acc += c;
            if (c > 0) t_acc += (c + BM - 1) / BM;
        }
        s_off[local_experts]  = acc;
        s_toff[local_experts] = t_acc;
        d_total_tiles[0]      = t_acc;
    }
    __syncthreads();

    for (int e = tid; e <= local_experts; e += 256) {
        d_offsets[e] = s_off[e];
        if (e < local_experts) d_cursors[e] = s_off[e];
    }
    for (int e = tid; e < local_experts; e += 256) {
        const int32_t c  = s_cnt[e];
        const int32_t tb = s_toff[e];
        const int32_t nt = (c > 0) ? ((c + BM - 1) / BM) : 0;
        for (int ti = 0; ti < nt; ++ti) {
            d_tile_expert[tb + ti] = e;
            d_tile_m0[tb + ti]     = ti * BM;
        }
    }
}

__global__ __launch_bounds__(256)
void ft_moe_gather_x_i8_kernel(const int8_t* __restrict__ x_i8,
                               const float* __restrict__ x_scale,
                               const float* __restrict__ x_sum,
                               const int32_t* __restrict__ topk_ids,
                               int32_t* __restrict__ d_cursors,
                               int32_t* __restrict__ d_perm_tk,
                               int8_t* __restrict__ x_i8_grp,
                               float* __restrict__ x_scale_grp,
                               float* __restrict__ x_sum_grp,
                               int n_tk, int K, int top_k,
                               int expert_start, int local_experts) {
    const int tk = blockIdx.x;
    if (tk >= n_tk) return;
    const int le = topk_ids[tk] - expert_start;
    if (le < 0 || le >= local_experts) return;

    const int t = tk / top_k;
    __shared__ int32_t s_pos;
    if (threadIdx.x == 0) {
        const int32_t pos = atomicAdd(&d_cursors[le], 1);
        s_pos              = pos;
        d_perm_tk[pos]     = tk;
        x_scale_grp[pos]   = x_scale[t];
        x_sum_grp[pos]     = x_sum[t];
    }
    __syncthreads();

    const int32_t pos = s_pos;
    const uint4* src = reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(t) * K);
    uint4*       dst = reinterpret_cast<uint4*>(x_i8_grp + static_cast<size_t>(pos) * K);
    const int k16 = K >> 4;
    for (int i = threadIdx.x; i < k16; i += 256) {
        dst[i] = src[i];
    }
}

template <Codec C, int IM_COUNT, bool IS_STAGE2>
__global__ __launch_bounds__(256)
void roq_ft_moe_grouped_wmma_kernel(const int8_t* __restrict__ x_i8_grp,
                                    const float* __restrict__ x_scale_grp,
                                    const float* __restrict__ x_sum_grp,
                                    const void* __restrict__ w_all_payload,
                                    float* __restrict__ y,
                                    const int32_t* __restrict__ d_offsets,
                                    const int32_t* __restrict__ d_tile_expert,
                                    const int32_t* __restrict__ d_tile_m0,
                                    const int32_t* __restrict__ d_total_tiles,
                                    const int32_t* __restrict__ d_perm_tk,
                                    const float* __restrict__ d_topk_weights,
                                    int N, int K, int top_k, uint32_t out_fwht_seed) {
    const int tile_id = blockIdx.y;
    if (tile_id >= d_total_tiles[0]) return;

    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W  = spec.W;
    constexpr int BM = 32 * IM_COUNT;
    constexpr int BN = 128;

    const int le          = d_tile_expert[tile_id];
    const int local_m0    = d_tile_m0[tile_id];
    const int e_start     = d_offsets[le];
    const int e_end       = d_offsets[le + 1];
    const int block_m_rem = e_end - e_start - local_m0;
    if (block_m_rem <= 0) return;
    const int row_base    = e_start + local_m0;

    __shared__ union {
        struct {
            int8_t  sA[BM][68];
            int32_t sB0[4][8][32];
            int32_t sB1[4][8][32];
        } ab;
        float sOut[16][BN];
    } smem;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int warp_m    = wid >> 2;
    const int warp_n    = wid & 3;
    const int block_n   = blockIdx.x * BN;

    const int step0 = (lane_row << 2) + (lane_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const size_t e_bytes = matrix_payload_bytes(N, K, C);
    const void* w_payload = static_cast<const uint8_t*>(w_all_payload) + static_cast<size_t>(le) * e_bytes;
    const size_t rs_bytes = row_scales_padded_bytes(N, C);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_payload) + rs_bytes);

    const int n_tc    = K >> 4;
    const int tr_coop = (block_n >> 4) + wid;

    i32x8_t acc[IM_COUNT][2];
    #pragma unroll
    for (int im = 0; im < IM_COUNT; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int tc0 = 0; tc0 < n_tc; tc0 += 4) {
        const int bk = tc0 << 4;
        const int ks_end = min(4, n_tc - tc0);
        if (tid < BM * 4) {
            const int r = tid >> 2;
            const int c = (tid & 3) << 4;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < block_m_rem && bk + c < K) {
                v = *reinterpret_cast<const uint4*>(x_i8_grp + static_cast<size_t>(row_base + r) * K + bk + c);
            }
            *reinterpret_cast<uint4*>(&smem.ab.sA[r][c]) = v;
        }
        if ((tr_coop << 4) < N) {
            if (ks_end == 4) {
                const uint32_t* tiles4 = tiles_base + (static_cast<size_t>(tr_coop) * n_tc + tc0) * W;
                uint32_t q0[4], q1[4];
                ft_decode_4tiles_shfl<C>(tiles4, plan, lane, q0, q1);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    smem.ab.sB0[ks][wid][lane] = static_cast<int32_t>(q0[ks]);
                    smem.ab.sB1[ks][wid][lane] = static_cast<int32_t>(q1[ks]);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks < ks_end) {
                        const uint32_t* tile = tiles_base + (static_cast<size_t>(tr_coop) * n_tc + (tc0 + ks)) * W;
                        uint32_t q0, q1;
                        ft_decode_pair_shfl<C>(tile, plan, lane, q0, q1);
                        smem.ab.sB0[ks][wid][lane] = static_cast<int32_t>(q0);
                        smem.ab.sB1[ks][wid][lane] = static_cast<int32_t>(q1);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                smem.ab.sB0[ks][wid][lane] = 0;
                smem.ab.sB1[ks][wid][lane] = 0;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks >= ks_end) break;
            const int k_off = (ks << 4) + (lane_half << 3);
            i32x2_t a_frag[IM_COUNT];
            #pragma unroll
            for (int im = 0; im < IM_COUNT; ++im) {
                const int8_t* ptr = &smem.ab.sA[warp_m * (16 * IM_COUNT) + im * 16 + lane_row][k_off];
                a_frag[im][0] = *reinterpret_cast<const int32_t*>(ptr);
                a_frag[im][1] = *reinterpret_cast<const int32_t*>(ptr + 4);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int bn_tile = (warp_n << 1) + in;
#if defined(__gfx1201__) || defined(__GFX12__)
                i32x2_t b_frag = {smem.ab.sB0[ks][bn_tile][lane], smem.ab.sB1[ks][bn_tile][lane]};
                #pragma unroll
                for (int im = 0; im < IM_COUNT; ++im) {
                    acc[im][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a_frag[im], false, b_frag, acc[im][in], false);
                }
#else
                (void)bn_tile;
#endif
            }
        }
        __syncthreads();
    }

    float rs_u[2];
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
        rs_u[in] = (gn < N) ? (row_scales[gn] * spec.unit) : 0.0f;
    }

    if (out_fwht_seed == 0u || block_n + 128 > N) {
        #pragma unroll
        for (int im = 0; im < IM_COUNT; ++im) {
            const int lm_base = warp_m * (16 * IM_COUNT) + im * 16;
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
                if (gn < N) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int lm = lm_base + lane_half * 8 + i;
                        if (lm < block_m_rem) {
                            const int gm = row_base + lm;
                            float val = (static_cast<float>(acc[im][in][i]) - spec.centre * x_sum_grp[gm]) *
                                        (rs_u[in] * x_scale_grp[gm]);
                            if constexpr (IS_STAGE2) {
                                const int tk = d_perm_tk[gm];
                                const int t  = tk / top_k;
                                atomicAdd(y + static_cast<size_t>(t) * N + gn, val * d_topk_weights[tk]);
                            } else {
                                y[static_cast<size_t>(gm) * N + gn] = val;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    for (int chunk = 0; chunk < 2 * IM_COUNT; ++chunk) {
        const int target_wm = chunk / IM_COUNT;
        const int target_im = chunk % IM_COUNT;
        const int chunk_lm0 = chunk * 16;
        if (chunk_lm0 >= block_m_rem) break;

        if (warp_m == target_wm) {
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int ln = warp_n * 32 + in * 16 + lane_row;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lm = lane_half * 8 + i;
                    float val = 0.0f;
                    if (chunk_lm0 + lm < block_m_rem) {
                        const int gm = row_base + chunk_lm0 + lm;
                        val = (static_cast<float>(acc[target_im][in][i]) - spec.centre * x_sum_grp[gm]) *
                              (rs_u[in] * x_scale_grp[gm]);
                        if constexpr (IS_STAGE2) {
                            val *= d_topk_weights[d_perm_tk[gm]];
                        }
                    }
                    smem.sOut[lm][ln] = val;
                }
            }
        }
        __syncthreads();

        const int lb = lane << 2;
        #pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int lm = wid * 2 + dr;
            if (chunk_lm0 + lm < block_m_rem) {
                const int gm = row_base + chunk_lm0 + lm;
                float v[4] = {
                    smem.sOut[lm][lb + 0], smem.sOut[lm][lb + 1],
                    smem.sOut[lm][lb + 2], smem.sOut[lm][lb + 3]
                };
                wave32_fwht128_ft(v, lane);
                if constexpr (IS_STAGE2) {
                    const int tk = d_perm_tk[gm];
                    const int t  = tk / top_k;
                    float* dst = y + static_cast<size_t>(t) * N + block_n + lb;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        atomicAdd(dst + i, v[i] * rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i)));
                    }
                } else {
                    float* dst = y + static_cast<size_t>(gm) * N + block_n + lb;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[i] = v[i] * rademacher_sign(out_fwht_seed, static_cast<uint32_t>(lb + i));
                    }
                }
            }
        }
        __syncthreads();
    }
}


template <int MAX_IT>
__global__ __launch_bounds__(512)
void ft_moe_act_quant_i8_fast_kernel(const float* __restrict__ d_moe_gu,
                                     const int32_t* __restrict__ d_total_rows,
                                     int8_t* __restrict__ d_act_i8,
                                     float* __restrict__ d_act_scale,
                                     float* __restrict__ d_act_sum,
                                     int I, uint32_t w2_in_seed,
                                     FtMoeAct act, float p0, float p1) {
    const int p = blockIdx.x;
    if (p >= d_total_rows[0]) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const bool dual_gu = (act != FtMoeAct::RELU2_CLAMP);
    const size_t row_stride = dual_gu ? static_cast<size_t>(2 * I) : static_cast<size_t>(I);
    const float* g_row = d_moe_gu + static_cast<size_t>(p) * row_stride;
    const float* u_row = dual_gu ? (g_row + I) : nullptr;
    const int n_blk = I >> 7;

    float regs[MAX_IT][4];
    float local_max = 0.0f;
    const uint32_t lb = static_cast<uint32_t>(lane << 2);

    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int b = wid + it * 16;
        if (b < n_blk) {
            const int col = (b << 7) + (lane << 2);
            const float4 gv = *reinterpret_cast<const float4*>(g_row + col);
            const float4 uv = dual_gu ? *reinterpret_cast<const float4*>(u_row + col)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float v[4] = {
                ft_apply_moe_act(gv.x, uv.x, act, p0, p1),
                ft_apply_moe_act(gv.y, uv.y, act, p0, p1),
                ft_apply_moe_act(gv.z, uv.z, act, p0, p1),
                ft_apply_moe_act(gv.w, uv.w, act, p0, p1)
            };
            if (w2_in_seed != 0u) {
                v[0] *= rademacher_sign(w2_in_seed, lb + 0u);
                v[1] *= rademacher_sign(w2_in_seed, lb + 1u);
                v[2] *= rademacher_sign(w2_in_seed, lb + 2u);
                v[3] *= rademacher_sign(w2_in_seed, lb + 3u);
                wave32_fwht128_ft(v, lane);
            }
            regs[it][0] = v[0]; regs[it][1] = v[1]; regs[it][2] = v[2]; regs[it][3] = v[3];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                                               fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    __shared__ float   s_max[16];
    __shared__ int32_t s_sum[16];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 16) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        if (lane == 0) s_max[0] = fmaxf(mx, 1e-8f);
    }
    __syncthreads();

    const float amax  = s_max[0];
    const float inv_s = 127.0f / amax;
    const float sc    = amax * (1.0f / 127.0f);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(d_act_i8 + static_cast<size_t>(p) * I);
    int32_t local_sum = 0;

    #pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int b = wid + it * 16;
        if (b < n_blk) {
            const int col = (b << 7) + (lane << 2);
            const int32_t q0 = max(-127, min(127, __float2int_rn(regs[it][0] * inv_s)));
            const int32_t q1 = max(-127, min(127, __float2int_rn(regs[it][1] * inv_s)));
            const int32_t q2 = max(-127, min(127, __float2int_rn(regs[it][2] * inv_s)));
            const int32_t q3 = max(-127, min(127, __float2int_rn(regs[it][3] * inv_s)));
            local_sum += (q0 + q1 + q2 + q3);
            out_u32[col >> 2] = (static_cast<uint32_t>(q0 & 0xFF)) |
                                (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                (static_cast<uint32_t>(q3 & 0xFF) << 24);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor(local_sum, off, 32);
    }
    if (lane == 0) s_sum[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        int32_t sm = (lane < 16) ? s_sum[lane] : 0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor(sm, off, 32);
        if (lane == 0) {
            d_act_scale[p] = sc;
            d_act_sum[p]   = static_cast<float>(sm);
        }
    }
}

// ============================================================================
// T=2..5 Batched / MTP Expert Deduplication for ROQ-FT MoE (100% GPU, HIP-Graph Safe!)
// Reads & decodes each unique active expert's 16x16 trellis tiles ONCE across up to 5 tokens!
// ============================================================================
__global__ __launch_bounds__(256)
void ft_moe_dedup_small_kernel(const int32_t* __restrict__ topk_ids,
                               int32_t* __restrict__ dedup_exp,
                               int32_t* __restrict__ dedup_cnt,
                               int32_t* __restrict__ dedup_tok,
                               int32_t* __restrict__ dedup_slot,
                               int32_t* __restrict__ dedup_num_u,
                               int T, int top_k, int expert_start, int local_experts) {
    __shared__ int32_t s_map[1024];
    for (int i = threadIdx.x; i < local_experts; i += 256) s_map[i] = -1;
    __syncthreads();

    if (threadIdx.x == 0) {
        const int n_tk = T * top_k;
        int num_u = 0;
        for (int tk = 0; tk < n_tk; ++tk) {
            const int le = topk_ids[tk] - expert_start;
            if (le < 0 || le >= local_experts) continue;
            int u = s_map[le];
            if (u < 0 || dedup_cnt[u] >= 5) {
                u = num_u++;
                s_map[le] = u;
                dedup_exp[u] = le;
                dedup_cnt[u] = 0;
            }
            const int c = dedup_cnt[u]++;
            dedup_tok[u * 5 + c]  = tk / top_k;
            dedup_slot[u * 5 + c] = tk;
        }
        dedup_num_u[0] = num_u;
    }
}

template <Codec C>
__global__ __launch_bounds__(256)
void roq_ft_moe_dedup_stage1_kernel(const int8_t* __restrict__ x_i8,
                                    const float* __restrict__ x_scale,
                                    const float* __restrict__ x_sum,
                                    const int32_t* __restrict__ dedup_exp,
                                    const int32_t* __restrict__ dedup_cnt,
                                    const int32_t* __restrict__ dedup_tok,
                                    const int32_t* __restrict__ dedup_slot,
                                    const int32_t* __restrict__ dedup_num_u,
                                    const void* __restrict__ w1_payload,
                                    float* __restrict__ act_out,
                                    int K, int I, uint32_t out_seed,
                                    FtMoeAct act, float p0, float p1) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int u = blockIdx.y;
    if (u >= dedup_num_u[0]) return;

    const int le  = dedup_exp[u];
    const int cnt = dedup_cnt[u];
    const bool dual_gu = (act != FtMoeAct::RELU2_CLAMP);
    const int rows_total = dual_gu ? (2 * I) : I;
    const size_t eb = matrix_payload_bytes(rows_total, K, C);
    const void* w_pay = static_cast<const uint8_t*>(w1_payload) + static_cast<size_t>(le) * eb;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int n_tc = K >> 4;
    const size_t rs_bytes = row_scales_padded_bytes(rows_total, C);
    const float* row_scales = static_cast<const float*>(w_pay);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w_pay) + rs_bytes);

    const int32_t* x_ptrs[5];
    int toks[5], slots[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        toks[c]  = (c < cnt) ? dedup_tok[u * 5 + c]  : 0;
        slots[c] = (c < cnt) ? dedup_slot[u * 5 + c] : 0;
        x_ptrs[c] = reinterpret_cast<const int32_t*>(x_i8 + static_cast<size_t>(toks[c]) * K);
    }

    const int blk_n   = blockIdx.x;
    const int block_n = blk_n * 128;
    const int tr_g    = blk_n * 8 + wid;
    const int row_g   = tr_g * 16 + r_loc;
    const int tr_u    = (I >> 4) + tr_g;
    const int row_u   = I + row_g;

    int32_t acc_g[5] = {0, 0, 0, 0, 0};
    int32_t acc_u[5] = {0, 0, 0, 0, 0};

    if (tr_g * 16 < I) {
        const uint32_t* trow_g = tiles_base + static_cast<size_t>(tr_g) * n_tc * W;
        const uint32_t* trow_u = dual_gu ? (tiles_base + static_cast<size_t>(tr_u) * n_tc * W) : nullptr;
        int tc = 0;
        for (; tc + 3 < n_tc; tc += 4) {
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            uint32_t qg0[4], qg1[4];
            ft_decode_4tiles_shfl<C>(trow_g + static_cast<size_t>(tc) * W, plan, lane, qg0, qg1);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                if (c < cnt) {
                    const int32_t* xp = x_ptrs[c] + xo;
                    acc_g[c] = ft_sudot4_u8_i8(qg0[0], xp[0],  acc_g[c]); acc_g[c] = ft_sudot4_u8_i8(qg1[0], xp[1],  acc_g[c]);
                    acc_g[c] = ft_sudot4_u8_i8(qg0[1], xp[4],  acc_g[c]); acc_g[c] = ft_sudot4_u8_i8(qg1[1], xp[5],  acc_g[c]);
                    acc_g[c] = ft_sudot4_u8_i8(qg0[2], xp[8],  acc_g[c]); acc_g[c] = ft_sudot4_u8_i8(qg1[2], xp[9],  acc_g[c]);
                    acc_g[c] = ft_sudot4_u8_i8(qg0[3], xp[12], acc_g[c]); acc_g[c] = ft_sudot4_u8_i8(qg1[3], xp[13], acc_g[c]);
                }
            }
            if (dual_gu) {
                uint32_t qu0[4], qu1[4];
                ft_decode_4tiles_shfl<C>(trow_u + static_cast<size_t>(tc) * W, plan, lane, qu0, qu1);
                #pragma unroll
                for (int c = 0; c < 5; ++c) {
                    if (c < cnt) {
                        const int32_t* xp = x_ptrs[c] + xo;
                        acc_u[c] = ft_sudot4_u8_i8(qu0[0], xp[0],  acc_u[c]); acc_u[c] = ft_sudot4_u8_i8(qu1[0], xp[1],  acc_u[c]);
                        acc_u[c] = ft_sudot4_u8_i8(qu0[1], xp[4],  acc_u[c]); acc_u[c] = ft_sudot4_u8_i8(qu1[1], xp[5],  acc_u[c]);
                        acc_u[c] = ft_sudot4_u8_i8(qu0[2], xp[8],  acc_u[c]); acc_u[c] = ft_sudot4_u8_i8(qu1[2], xp[9],  acc_u[c]);
                        acc_u[c] = ft_sudot4_u8_i8(qu0[3], xp[12], acc_u[c]); acc_u[c] = ft_sudot4_u8_i8(qu1[3], xp[13], acc_u[c]);
                    }
                }
            }
        }
        for (; tc < n_tc; ++tc) {
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            uint32_t qg0, qg1;
            ft_decode_pair_shfl<C>(trow_g + static_cast<size_t>(tc) * W, plan, lane, qg0, qg1);
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                if (c < cnt) {
                    const int32_t* xp = x_ptrs[c] + xo;
                    acc_g[c] = ft_sudot4_u8_i8(qg0, xp[0], acc_g[c]);
                    acc_g[c] = ft_sudot4_u8_i8(qg1, xp[1], acc_g[c]);
                }
            }
            if (dual_gu) {
                uint32_t qu0, qu1;
                ft_decode_pair_shfl<C>(trow_u + static_cast<size_t>(tc) * W, plan, lane, qu0, qu1);
                #pragma unroll
                for (int c = 0; c < 5; ++c) {
                    if (c < cnt) {
                        const int32_t* xp = x_ptrs[c] + xo;
                        acc_u[c] = ft_sudot4_u8_i8(qu0, xp[0], acc_u[c]);
                        acc_u[c] = ft_sudot4_u8_i8(qu1, xp[1], acc_u[c]);
                    }
                }
            }
        }
    }

    const float rsg_base = (row_g < I) ? (row_scales[row_g] * spec.unit) : 0.0f;
    const float rsu_base = (dual_gu && row_g < I) ? (row_scales[row_u] * spec.unit) : 0.0f;

    __shared__ float s_g[128];
    __shared__ float s_u[128];

    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        if (c >= cnt) break;
        const int32_t ag = acc_g[c] + __shfl_xor(acc_g[c], 16, 32);
        const int32_t au = dual_gu ? (acc_u[c] + __shfl_xor(acc_u[c], 16, 32)) : 0;
        const float x_sc = x_scale[toks[c]];
        const float x_sm = x_sum[toks[c]];
        const float vg = (static_cast<float>(ag) - spec.centre * x_sm) * (rsg_base * x_sc);
        const float vu = dual_gu ? ((static_cast<float>(au) - spec.centre * x_sm) * (rsu_base * x_sc)) : 0.0f;
        float* act_out_row = act_out + static_cast<size_t>(slots[c]) * I;

        if (out_seed == 0u || block_n + 128 > I) {
            if (k_half == 0 && row_g < I) {
                act_out_row[row_g] = ft_apply_moe_act(vg, vu, act, p0, p1);
            }
        } else {
            if (k_half == 0) {
                s_g[wid * 16 + r_loc] = vg;
                if (dual_gu) s_u[wid * 16 + r_loc] = vu;
            }
            __syncthreads();
            if (wid == 0) {
                const int lb = lane << 2;
                float g4[4] = {s_g[lb + 0], s_g[lb + 1], s_g[lb + 2], s_g[lb + 3]};
                wave32_fwht128_ft(g4, lane);
                float u4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (dual_gu) {
                    u4[0] = s_u[lb + 0]; u4[1] = s_u[lb + 1];
                    u4[2] = s_u[lb + 2]; u4[3] = s_u[lb + 3];
                    wave32_fwht128_ft(u4, lane);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float sgn = rademacher_sign(out_seed, static_cast<uint32_t>(lb + i));
                    act_out_row[block_n + lb + i] = ft_apply_moe_act(g4[i] * sgn, u4[i] * sgn, act, p0, p1);
                }
            }
            __syncthreads();
        }
    }
}

template <Codec C>
__global__ __launch_bounds__(256)
void roq_ft_moe_dedup_stage2_kernel(const int8_t* __restrict__ act_i8,
                                    const float* __restrict__ act_scale,
                                    const float* __restrict__ act_sum,
                                    const float* __restrict__ topk_weights,
                                    const int32_t* __restrict__ dedup_exp,
                                    const int32_t* __restrict__ dedup_cnt,
                                    const int32_t* __restrict__ dedup_tok,
                                    const int32_t* __restrict__ dedup_slot,
                                    const int32_t* __restrict__ dedup_num_u,
                                    const void* __restrict__ w2_payload,
                                    float* __restrict__ y_out,
                                    int N_out, int I, uint32_t out_seed) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int u = blockIdx.y;
    if (u >= dedup_num_u[0]) return;

    const int le  = dedup_exp[u];
    const int cnt = dedup_cnt[u];
    const size_t eb = matrix_payload_bytes(N_out, I, C);
    const void* w2_pay = static_cast<const uint8_t*>(w2_payload) + static_cast<size_t>(le) * eb;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const FtLanePlan plan = make_ft_lane_plan<C>(step0);

    const int n_tc = I >> 4;
    const size_t rs_bytes = row_scales_padded_bytes(N_out, C);
    const float* row_scales = static_cast<const float*>(w2_pay);
    const uint32_t* tiles_base = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(w2_pay) + rs_bytes);

    const int32_t* a_ptrs[5];
    int toks[5], slots[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        toks[c]  = (c < cnt) ? dedup_tok[u * 5 + c]  : 0;
        slots[c] = (c < cnt) ? dedup_slot[u * 5 + c] : 0;
        a_ptrs[c] = reinterpret_cast<const int32_t*>(act_i8 + static_cast<size_t>(slots[c]) * I);
    }

    const int blk_n   = blockIdx.x;
    const int block_n = blk_n * 128;
    const int tr      = blk_n * 8 + wid;
    const int row     = tr * 16 + r_loc;

    int32_t acc[5] = {0, 0, 0, 0, 0};
    if (tr * 16 < N_out) {
        const uint32_t* tile_row = tiles_base + static_cast<size_t>(tr) * n_tc * W;
        int tc = 0;
        for (; tc + 3 < n_tc; tc += 4) {
            uint32_t q0[4], q1[4];
            ft_decode_4tiles_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                if (c < cnt) {
                    const int32_t* ap = a_ptrs[c] + xo;
                    acc[c] = ft_sudot4_u8_i8(q0[0], ap[0],  acc[c]); acc[c] = ft_sudot4_u8_i8(q1[0], ap[1],  acc[c]);
                    acc[c] = ft_sudot4_u8_i8(q0[1], ap[4],  acc[c]); acc[c] = ft_sudot4_u8_i8(q1[1], ap[5],  acc[c]);
                    acc[c] = ft_sudot4_u8_i8(q0[2], ap[8],  acc[c]); acc[c] = ft_sudot4_u8_i8(q1[2], ap[9],  acc[c]);
                    acc[c] = ft_sudot4_u8_i8(q0[3], ap[12], acc[c]); acc[c] = ft_sudot4_u8_i8(q1[3], ap[13], acc[c]);
                }
            }
        }
        for (; tc < n_tc; ++tc) {
            uint32_t q0, q1;
            ft_decode_pair_shfl<C>(tile_row + static_cast<size_t>(tc) * W, plan, lane, q0, q1);
            const size_t xo = static_cast<size_t>(tc) * 4 + static_cast<size_t>(k_half) * 2;
            #pragma unroll
            for (int c = 0; c < 5; ++c) {
                if (c < cnt) {
                    const int32_t* ap = a_ptrs[c] + xo;
                    acc[c] = ft_sudot4_u8_i8(q0, ap[0], acc[c]);
                    acc[c] = ft_sudot4_u8_i8(q1, ap[1], acc[c]);
                }
            }
        }
    }

    const float rs_base = (row < N_out) ? (row_scales[row] * spec.unit) : 0.0f;
    __shared__ float s_out[128];

    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        if (c >= cnt) break;
        const int32_t a_tot = acc[c] + __shfl_xor(acc[c], 16, 32);
        const int slot = slots[c];
        const int tok  = toks[c];
        const float w_tok = topk_weights[slot];
        const float val = (static_cast<float>(a_tot) - spec.centre * act_sum[slot]) *
                          (rs_base * act_scale[slot] * w_tok);
        float* y_row = y_out + static_cast<size_t>(tok) * N_out;
        if (out_seed == 0u || block_n + 128 > N_out) {
            if (k_half == 0 && row < N_out) atomicAdd(&y_row[row], val);
        } else {
            if (k_half == 0) s_out[wid * 16 + r_loc] = val;
            __syncthreads();
            if (wid == 0) {
                const int lb = lane << 2;
                float v4[4] = {s_out[lb + 0], s_out[lb + 1], s_out[lb + 2], s_out[lb + 3]};
                wave32_fwht128_ft(v4, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    atomicAdd(&y_row[block_n + lb + i],
                              v4[i] * rademacher_sign(out_seed, static_cast<uint32_t>(lb + i)));
                }
            }
            __syncthreads();
        }
    }
}

void launch_roq_ft_moe_forward_i8(const int8_t* d_x_i8,
                                  const float* d_x_scale,
                                  const float* d_x_sum,
                                  const int32_t* d_topk_ids,
                                  const float* d_topk_weights,
                                  const void* d_w1_payload,
                                  const void* d_w2_payload,
                                  Codec w1_codec, Codec w2_codec,
                                  uint32_t w1_out_seed,
                                  uint32_t w2_in_seed, uint32_t w2_out_seed,
                                  float* d_act_scratch,
                                  float* d_out,
                                  int T, int K, int I, int N_out,
                                  int expert_start, int local_experts, int top_k,
                                  FtMoeAct act, float param0, float param1,
                                  bool accumulate, hipStream_t stream) {
    if (T <= 0 || top_k <= 0) return;
    int dev = 0;
    (void)hipGetDevice(&dev);

    // 1. Batched T=2..5 (or T=6..8 on 128+ local experts like Hy4.1 DFly verify!) Expert Deduplication
    const bool use_dedup =
        ((T >= 2 && T <= 5 && T * top_k <= 80) ||
         (T >= 6 && T <= 8 && local_experts >= 128 && T * top_k <= 128)) &&
        top_k <= 16 && local_experts > 0 && local_experts <= 1024 &&
        w1_codec != Codec::EXPERT_MIXED && w2_codec != Codec::EXPERT_MIXED &&
        (K & 15) == 0 && (I & 15) == 0 && (N_out & 15) == 0;
    if (use_dedup) {
        const int n_tk = T * top_k;
        const size_t need_e = std::max(static_cast<size_t>(T) * K, static_cast<size_t>(n_tk) * I);
        const size_t need_r = static_cast<size_t>(std::max(T, n_tk));
        auto& sc_a = get_ft_act_scratch(dev, need_e, need_r);
        const size_t off_exp   = 0;
        const size_t off_cnt   = off_exp  + static_cast<size_t>(n_tk);
        const size_t off_tok   = off_cnt  + static_cast<size_t>(n_tk);
        const size_t off_slot  = off_tok  + static_cast<size_t>(n_tk) * 5;
        const size_t off_num_u = off_slot + static_cast<size_t>(n_tk) * 5;
        auto& sc_g = get_ft_moe_grouped_scratch(dev, 0, 0, 0, off_num_u + 1);
        int32_t* d_exp   = sc_g.d_moe_meta + off_exp;
        int32_t* d_cnt   = sc_g.d_moe_meta + off_cnt;
        int32_t* d_tok   = sc_g.d_moe_meta + off_tok;
        int32_t* d_slot  = sc_g.d_moe_meta + off_slot;
        int32_t* d_num_u = sc_g.d_moe_meta + off_num_u;

        hipLaunchKernelGGL(ft_moe_dedup_small_kernel, dim3(1), dim3(256), 0, stream,
                           d_topk_ids, d_exp, d_cnt, d_tok, d_slot, d_num_u,
                           T, top_k, expert_start, local_experts);

        const dim3 g1(static_cast<uint32_t>((I + 127) / 128), static_cast<uint32_t>(n_tk));
        dispatch_ft_codec(w1_codec, [&](auto c_tag) {
            constexpr Codec C = decltype(c_tag)::value;
            hipLaunchKernelGGL((roq_ft_moe_dedup_stage1_kernel<C>), g1, dim3(256), 0, stream,
                               d_x_i8, d_x_scale, d_x_sum,
                               d_exp, d_cnt, d_tok, d_slot, d_num_u,
                               d_w1_payload, d_act_scratch,
                               K, I, w1_out_seed, act, param0, param1);
        });

        if (!accumulate) {
            ROQ_HIP_CHECK(hipMemsetAsync(d_out, 0, static_cast<size_t>(T) * N_out * sizeof(float), stream));
        }
        launch_ft_quantize_act_i8(d_act_scratch, sc_a.d_x_i8, sc_a.d_x_scale, sc_a.d_x_sum,
                                  n_tk, I, w2_in_seed, false, stream);

        const dim3 g2(static_cast<uint32_t>((N_out + 127) / 128), static_cast<uint32_t>(n_tk));
        dispatch_ft_codec(w2_codec, [&](auto c_tag) {
            constexpr Codec C = decltype(c_tag)::value;
            hipLaunchKernelGGL((roq_ft_moe_dedup_stage2_kernel<C>), g2, dim3(256), 0, stream,
                               sc_a.d_x_i8, sc_a.d_x_scale, sc_a.d_x_sum, d_topk_weights,
                               d_exp, d_cnt, d_tok, d_slot, d_num_u,
                               d_w2_payload, d_out, N_out, I, w2_out_seed);
        });
        return;
    }

    // 2. 100% GPU-Resident Grouped INT8 WMMA Prefill Path (T >= 6!):
    // Reuses each expert's trellis weights across up to 64 tokens per block (zero host sync!)
    const bool can_grouped_wmma =
        (T >= 6) &&
        (local_experts > 0 && local_experts <= 1024) &&
        (w1_codec != Codec::EXPERT_MIXED && w2_codec != Codec::EXPERT_MIXED) &&
        ((K & 15) == 0 && (I & 127) == 0 && I <= 16384 && (N_out & 15) == 0);

    if (can_grouped_wmma) {
        if (!accumulate) {
            ROQ_HIP_CHECK(hipMemsetAsync(d_out, 0, static_cast<size_t>(T) * N_out * sizeof(float), stream));
        }
        const bool dual_gu = (act != FtMoeAct::RELU2_CLAMP);
        const int rows_w1  = dual_gu ? (2 * I) : I;
        // Cap d_moe_gu at <= 128 MB (32M floats) via T-chunking for huge T/top_k models
        const size_t floats_per_tok = static_cast<size_t>(top_k) * rows_w1;
        const int max_t_chunk = std::max(16, static_cast<int>((32ull * 1024ull * 1024ull) / std::max<size_t>(1, floats_per_tok)));

        for (int t0 = 0; t0 < T; t0 += max_t_chunk) {
            const int ct    = std::min(max_t_chunk, T - t0);
            const int cn_tk = ct * top_k;
            const int avg_e = cn_tk / local_experts;
            const int im_cnt = (avg_e > 24) ? 2 : 1;
            const int BM     = 32 * im_cnt;
            const int max_tiles = (cn_tk / BM) + std::min(local_experts, cn_tk);

            const size_t off_offsets     = 0;
            const size_t off_cursors     = off_offsets + static_cast<size_t>(local_experts + 1);
            const size_t off_perm_tk     = off_cursors + static_cast<size_t>(local_experts);
            const size_t off_tile_expert = off_perm_tk + static_cast<size_t>(cn_tk);
            const size_t off_tile_m0     = off_tile_expert + static_cast<size_t>(max_tiles);
            const size_t off_total_tiles = off_tile_m0 + static_cast<size_t>(max_tiles);
            const size_t need_meta       = off_total_tiles + 1;

            const size_t need_i8 = static_cast<size_t>(cn_tk) * static_cast<size_t>(std::max(K, I));
            const size_t need_gu = static_cast<size_t>(cn_tk) * static_cast<size_t>(rows_w1);
            auto& sc = get_ft_moe_grouped_scratch(dev, need_i8, static_cast<size_t>(cn_tk), need_gu, need_meta);

            int32_t* d_offsets     = sc.d_moe_meta + off_offsets;
            int32_t* d_cursors     = sc.d_moe_meta + off_cursors;
            int32_t* d_perm_tk     = sc.d_moe_meta + off_perm_tk;
            int32_t* d_tile_expert = sc.d_moe_meta + off_tile_expert;
            int32_t* d_tile_m0     = sc.d_moe_meta + off_tile_m0;
            int32_t* d_total_tiles = sc.d_moe_meta + off_total_tiles;

            const int8_t*  cx_i8 = d_x_i8    + static_cast<size_t>(t0) * K;
            const float*   cx_sc = d_x_scale + t0;
            const float*   cx_sm = d_x_sum   + t0;
            const int32_t* cids  = d_topk_ids     + static_cast<size_t>(t0) * top_k;
            const float*   cwts  = d_topk_weights + static_cast<size_t>(t0) * top_k;
            float*         cout  = d_out     + static_cast<size_t>(t0) * N_out;

            // 1. GPU histogram + prefix sum + flat M-tile schedule
            hipLaunchKernelGGL(ft_moe_build_groups_kernel, dim3(1), dim3(256), 0, stream,
                               cids, cn_tk, expert_start, local_experts, BM,
                               d_offsets, d_cursors, d_tile_expert, d_tile_m0, d_total_tiles);

            // 2. Coalesced 16B gather into expert-grouped d_moe_x_i8
            hipLaunchKernelGGL(ft_moe_gather_x_i8_kernel, dim3(static_cast<uint32_t>(cn_tk)), dim3(256), 0, stream,
                               cx_i8, cx_sc, cx_sm, cids, d_cursors, d_perm_tk,
                               sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                               cn_tk, K, top_k, expert_start, local_experts);

            // 3. Stage 1 Grouped INT8 WMMA: W1 [local_E, rows_w1, K] -> d_moe_gu [total_local_tk, rows_w1]
            const dim3 g1(static_cast<uint32_t>((rows_w1 + 127) / 128), static_cast<uint32_t>(max_tiles));
            dispatch_ft_codec(w1_codec, [&](auto c_tag) {
                constexpr Codec C = decltype(c_tag)::value;
                if (im_cnt == 2) {
                    hipLaunchKernelGGL((roq_ft_moe_grouped_wmma_kernel<C, 2, false>), g1, dim3(256), 0, stream,
                                       sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                                       d_w1_payload, sc.d_moe_gu,
                                       d_offsets, d_tile_expert, d_tile_m0, d_total_tiles,
                                       d_perm_tk, cwts, rows_w1, K, top_k, w1_out_seed);
                } else {
                    hipLaunchKernelGGL((roq_ft_moe_grouped_wmma_kernel<C, 1, false>), g1, dim3(256), 0, stream,
                                       sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                                       d_w1_payload, sc.d_moe_gu,
                                       d_offsets, d_tile_expert, d_tile_m0, d_total_tiles,
                                       d_perm_tk, cwts, rows_w1, K, top_k, w1_out_seed);
                }
            });

            // 4. Fused MoE Activation + optional FWHT-128 + INT8 Quantization -> reuse d_moe_x_i8
            if (I <= 2048) {
                hipLaunchKernelGGL((ft_moe_act_quant_i8_fast_kernel<1>),
                                   dim3(static_cast<uint32_t>(cn_tk)), dim3(512), 0, stream,
                                   sc.d_moe_gu, d_offsets + local_experts,
                                   sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                                   I, w2_in_seed, act, param0, param1);
            } else {
                hipLaunchKernelGGL((ft_moe_act_quant_i8_fast_kernel<8>),
                                   dim3(static_cast<uint32_t>(cn_tk)), dim3(512), 0, stream,
                                   sc.d_moe_gu, d_offsets + local_experts,
                                   sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                                   I, w2_in_seed, act, param0, param1);
            }

            // 5. Stage 2 Grouped INT8 WMMA + fused weighted scatter-add -> cout [ct, N_out]
            const dim3 g2(static_cast<uint32_t>((N_out + 127) / 128), static_cast<uint32_t>(max_tiles));
            dispatch_ft_codec(w2_codec, [&](auto c_tag) {
                constexpr Codec C = decltype(c_tag)::value;
                if (im_cnt == 2) {
                    hipLaunchKernelGGL((roq_ft_moe_grouped_wmma_kernel<C, 2, true>), g2, dim3(256), 0, stream,
                                       sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                                       d_w2_payload, cout,
                                       d_offsets, d_tile_expert, d_tile_m0, d_total_tiles,
                                       d_perm_tk, cwts, N_out, I, top_k, w2_out_seed);
                } else {
                    hipLaunchKernelGGL((roq_ft_moe_grouped_wmma_kernel<C, 1, true>), g2, dim3(256), 0, stream,
                                       sc.d_moe_x_i8, sc.d_moe_x_scale, sc.d_moe_x_sum,
                                       d_w2_payload, cout,
                                       d_offsets, d_tile_expert, d_tile_m0, d_total_tiles,
                                       d_perm_tk, cwts, N_out, I, top_k, w2_out_seed);
                }
            });
        }
        return;
    }

    const int n_tk = T * top_k;
    const size_t need_e = std::max(static_cast<size_t>(T) * K, static_cast<size_t>(n_tk) * I);
    const size_t need_r = static_cast<size_t>(std::max(T, n_tk));
    auto& sc = get_ft_act_scratch(dev, need_e, need_r);

    // Stage 1: W1 + activation -> d_act_scratch [T*top_k, I]
    const int b1 = (I + 127) / 128;
    dim3 g1(static_cast<uint32_t>(b1), static_cast<uint32_t>(n_tk));
    if (w1_codec != Codec::EXPERT_MIXED) {
        const int ks1 = (T == 1 && b1 * n_tk <= 64 && (K >> 4) >= 64) ? 4
                      : ((T <= 2 && (K >> 4) >= 32) ? 2 : 1);
        dispatch_ft_codec(w1_codec, [&](auto c_tag) {
            constexpr Codec C = decltype(c_tag)::value;
            if (ks1 == 4) {
                hipLaunchKernelGGL((roq_ft_moe_stage1_tpl_kernel<C, 4>), g1, dim3(1024), 0, stream,
                                   d_x_i8, d_x_scale, d_x_sum, d_topk_ids,
                                   d_w1_payload, d_act_scratch,
                                   T, K, I, expert_start, local_experts, top_k,
                                   w1_out_seed, act, param0, param1);
            } else if (ks1 == 2) {
                hipLaunchKernelGGL((roq_ft_moe_stage1_tpl_kernel<C, 2>), g1, dim3(512), 0, stream,
                                   d_x_i8, d_x_scale, d_x_sum, d_topk_ids,
                                   d_w1_payload, d_act_scratch,
                                   T, K, I, expert_start, local_experts, top_k,
                                   w1_out_seed, act, param0, param1);
            } else {
                hipLaunchKernelGGL((roq_ft_moe_stage1_tpl_kernel<C, 1>), g1, dim3(256), 0, stream,
                                   d_x_i8, d_x_scale, d_x_sum, d_topk_ids,
                                   d_w1_payload, d_act_scratch,
                                   T, K, I, expert_start, local_experts, top_k,
                                   w1_out_seed, act, param0, param1);
            }
        });
    } else {
        hipLaunchKernelGGL(roq_ft_moe_stage1_kernel, g1, dim3(256), 0, stream,
                           d_x_i8, d_x_scale, d_x_sum, d_topk_ids,
                           d_w1_payload, w1_codec, d_act_scratch,
                           T, K, I, expert_start, local_experts, top_k,
                           w1_out_seed, act, param0, param1);
    }

    // Stage 2: quantize d_act_scratch [T*top_k, I] -> A8 -> W2 weighted accumulate -> d_out [T, N_out]
    if (!accumulate) {
        ROQ_HIP_CHECK(hipMemsetAsync(d_out, 0, static_cast<size_t>(T) * N_out * sizeof(float), stream));
    }
    launch_ft_quantize_act_i8(d_act_scratch, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, n_tk, I, w2_in_seed, false, stream);
    const int b2 = (N_out + 127) / 128;
    dim3 g2(static_cast<uint32_t>(b2), static_cast<uint32_t>(n_tk));
    if (w2_codec != Codec::EXPERT_MIXED) {
        const int ks2 = (T == 1 && b2 * n_tk <= 64 && (I >> 4) >= 64) ? 4
                      : ((T <= 2 && (I >> 4) >= 32) ? 2 : 1);
        dispatch_ft_codec(w2_codec, [&](auto c_tag) {
            constexpr Codec C = decltype(c_tag)::value;
            if (ks2 == 4) {
                hipLaunchKernelGGL((roq_ft_moe_stage2_tpl_kernel<C, 4>), g2, dim3(1024), 0, stream,
                                   sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, d_topk_ids, d_topk_weights,
                                   d_w2_payload, d_out,
                                   T, N_out, I, expert_start, local_experts, top_k, w2_out_seed);
            } else if (ks2 == 2) {
                hipLaunchKernelGGL((roq_ft_moe_stage2_tpl_kernel<C, 2>), g2, dim3(512), 0, stream,
                                   sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, d_topk_ids, d_topk_weights,
                                   d_w2_payload, d_out,
                                   T, N_out, I, expert_start, local_experts, top_k, w2_out_seed);
            } else {
                hipLaunchKernelGGL((roq_ft_moe_stage2_tpl_kernel<C, 1>), g2, dim3(256), 0, stream,
                                   sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, d_topk_ids, d_topk_weights,
                                   d_w2_payload, d_out,
                                   T, N_out, I, expert_start, local_experts, top_k, w2_out_seed);
            }
        });
    } else {
        hipLaunchKernelGGL(roq_ft_moe_stage2_kernel, g2, dim3(256), 0, stream,
                           sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, d_topk_ids, d_topk_weights,
                           d_w2_payload, w2_codec, d_out,
                           T, N_out, I, expert_start, local_experts, top_k, w2_out_seed);
    }
}

void launch_roq_ft_moe_forward(const float* d_x,
                               const int32_t* d_topk_ids,
                               const float* d_topk_weights,
                               const void* d_w1_payload,
                               const void* d_w2_payload,
                               Codec w1_codec, Codec w2_codec,
                               uint32_t w1_in_seed, uint32_t w1_out_seed,
                               uint32_t w2_in_seed, uint32_t w2_out_seed,
                               float* d_act_scratch,
                               float* d_out,
                               int T, int K, int I, int N_out,
                               int expert_start, int local_experts, int top_k,
                               FtMoeAct act, float param0, float param1,
                               bool accumulate, hipStream_t stream) {
    if (T <= 0 || top_k <= 0) return;
    int dev = 0;
    (void)hipGetDevice(&dev);
    const int n_tk = T * top_k;
    const size_t need_e = std::max(static_cast<size_t>(T) * K, static_cast<size_t>(n_tk) * I);
    const size_t need_r = static_cast<size_t>(std::max(T, n_tk));
    auto& sc = get_ft_act_scratch(dev, need_e, need_r);
    launch_ft_quantize_act_i8(d_x, sc.d_x_i8, sc.d_x_scale, sc.d_x_sum, T, K, w1_in_seed, false, stream);
    launch_roq_ft_moe_forward_i8(sc.d_x_i8, sc.d_x_scale, sc.d_x_sum,
                                 d_topk_ids, d_topk_weights, d_w1_payload, d_w2_payload,
                                 w1_codec, w2_codec, w1_out_seed, w2_in_seed, w2_out_seed,
                                 d_act_scratch, d_out, T, K, I, N_out,
                                 expert_start, local_experts, top_k, act, param0, param1,
                                 accumulate, stream);
}

void launch_ft_embed_lookup(const int32_t* d_tokens, const void* w_payload, Codec codec,
                            int vocab_size, float* out, int T, int H,
                            uint32_t in_fwht_seed, hipStream_t stream) {
    if (T <= 0 || H <= 0) return;
    dispatch_ft_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        hipLaunchKernelGGL((ft_embed_lookup_kernel<C>), dim3(static_cast<uint32_t>(T)), dim3(256), 0, stream,
                           d_tokens, w_payload, vocab_size, out, T, H, in_fwht_seed);
    });
}

} // namespace roq
