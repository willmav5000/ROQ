// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include <cstdlib>

namespace roq {

// ============================================================================
// AMD RDNA 4 (gfx1201) Native Wave32 WMMA Prefill GEMM
// Exploits:
//   - v_wmma_f32_16x16x16_fp8_fp8  (383 TFLOPS/GPU FP8 WMMA!)
//   - v_wmma_i32_16x16x32_iu4      (765 TOPS/GPU double-rate INT4 WMMA!)
//   - v_wmma_f32_16x16x16_f16      (96 TFLOPS/GPU FP16 WMMA for fused dequant!)
//
// In RDNA 4 (gfx1201) Wave32 WMMA 16x16x16:
//   - A fragment (16x16): lane l holds 8 elements of row (l & 15),
//     half = (l >> 4) -> K indices [half*8 .. half*8 + 7]!
//   - B fragment (16x16): lane l holds 8 elements of col (l & 15),
//     half = (l >> 4) -> K indices [half*8 .. half*8 + 7]!
//   - C/D fragment (16x16 FP32): lane l holds 8 FP32 outputs at
//     col = (l & 15), rows = (l >> 4) * 8 + [0..7]!
//     (Note: gfx1201 packs 8 consecutive rows per lane-half vs gfx11 interleaved!
//      We verify exact fragment mapping in tests/test_codecs.hip!)
// ============================================================================

using fp32x8_t = float    __attribute__((ext_vector_type(8)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using i32x8_t  = int32_t  __attribute__((ext_vector_type(8)));
using i32x2_t  = int32_t  __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float wmma_clamp_fp8(float v) {
    return fminf(fmaxf(v, -448.0f), 448.0f);
}

// Helper: pack 8 floats into 2x uint32 (8x FP8 E4M3FN) using native gfx1201 v_cvt_pk_fp8_f32
__device__ __forceinline__ i32x2_t pack8_f32_to_fp8(const float f[8]) {
    uint32_t w0 = 0, w1 = 0;
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t p0, p1, p2, p3;
    float c0 = wmma_clamp_fp8(f[0]), c1 = wmma_clamp_fp8(f[1]);
    float c2 = wmma_clamp_fp8(f[2]), c3 = wmma_clamp_fp8(f[3]);
    float c4 = wmma_clamp_fp8(f[4]), c5 = wmma_clamp_fp8(f[5]);
    float c6 = wmma_clamp_fp8(f[6]), c7 = wmma_clamp_fp8(f[7]);
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p0) : "v"(c0), "v"(c1));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p1) : "v"(c2), "v"(c3));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p2) : "v"(c4), "v"(c5));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p3) : "v"(c6), "v"(c7));
    w0 = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
    w1 = (p2 & 0xFFFFu) | ((p3 & 0xFFFFu) << 16);
#else
    for (int i = 0; i < 4; ++i) w0 |= static_cast<uint32_t>(float_to_fp8_e4m3(f[i])) << (i * 8);
    for (int i = 0; i < 4; ++i) w1 |= static_cast<uint32_t>(float_to_fp8_e4m3(f[4 + i])) << (i * 8);
#endif
    i32x2_t res;
    res[0] = static_cast<int32_t>(w0);
    res[1] = static_cast<int32_t>(w1);
    return res;
}

__device__ __forceinline__ float dev_fp8_to_f32(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v;
    float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

// ============================================================================
// Native gfx1201 FP8 WMMA Peak Roofline Kernel (64x64x32 tile, 4x2=8 waves)
// Computes C[M, N] = A_fp8[M, K] @ B_fp8[N, K]^T using v_wmma_f32_16x16x16_fp8_fp8
// ============================================================================
__global__ __launch_bounds__(256)
void wmma_fp8_gemm_kernel(const uint8_t* __restrict__ A,
                          const uint8_t* __restrict__ B,
                          float* __restrict__ C,
                          int M, int N, int K) {
    // Macro-tile: 64(M) x 64(N), K-step = 32
    // 8 Wave32 warps arranged as 2(M) x 4(N), each warp computes 32x16 = 2x1 WMMA tiles
    // Better: 4(M) x 2(N) warps, each warp computes 16(M) x 32(N) = 1x2 WMMA tiles (2x8=16 acc regs)
    // Even higher compute density: 128(M) x 64(N) -> 4x2 warps, each 32x32 = 2x2 WMMA tiles (32 acc regs!)
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 32;

    __shared__ uint8_t sA[BM][BK + 4]; // +4 pad avoids LDS bank conflicts
    __shared__ uint8_t sB[BN][BK + 4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> rows [warp_m*32 .. warp_m*32+31]
    const int warp_n = wid & 1;  // 0..1 -> cols [warp_n*32 .. warp_n*32+31]

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    fp32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int lane_row = lane & 15;
    const int lane_half = lane >> 4; // 0 or 1

    for (int bk = 0; bk < K; bk += BK) {
        // Cooperative coalesced 16-byte loads into LDS:
        // sA: 128 * 32 = 4096 bytes -> 256 threads * 16 bytes!
        {
            int r = tid >> 1;            // 0..127
            int c = (tid & 1) << 4;      // 0 or 16
            uint4 val = make_uint4(0, 0, 0, 0);
            if (block_m + r < M && bk + c < K) {
                val = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(block_m + r) * K + bk + c);
            }
            *reinterpret_cast<uint4*>(&sA[r][c]) = val;
        }
        // sB: 64 * 32 = 2048 bytes -> 128 threads * 16 bytes
        if (tid < 128) {
            int r = tid >> 1;            // 0..63
            int c = (tid & 1) << 4;      // 0 or 16
            uint4 val = make_uint4(0, 0, 0, 0);
            if (block_n + r < N && bk + c < K) {
                val = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(block_n + r) * K + bk + c);
            }
            *reinterpret_cast<uint4*>(&sB[r][c]) = val;
        }
        __syncthreads();

        // 2 K-substeps of 16
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            i32x2_t a_frag[2];
            i32x2_t b_frag[2];

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint8_t* ptr = &sA[warp_m * 32 + im * 16 + lane_row][k_off];
                a_frag[im][0] = *reinterpret_cast<const int32_t*>(ptr);
                a_frag[im][1] = *reinterpret_cast<const int32_t*>(ptr + 4);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint8_t* ptr = &sB[warp_n * 32 + in * 16 + lane_row][k_off];
                b_frag[in][0] = *reinterpret_cast<const int32_t*>(ptr);
                b_frag[in][1] = *reinterpret_cast<const int32_t*>(ptr + 4);
            }

            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
#if defined(__gfx1201__) || defined(__GFX12__)
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
#endif
                }
            }
        }
        __syncthreads();
    }

    // Store C[128, 64] — in gfx1201 Wave32 WMMA, lane l holds col=(l&15) and 8 rows at (l>>4)*8 + i
    // Wait: let's match gfx1201 exact D-matrix lane layout!
    // In gfx1201 Wave32 WMMA 16x16:
    //   VGPR[i] (i=0..7) corresponds to row = lane_half * 8 + i, col = lane_row (A is 16x16 M×K, B is 16x16 K×N -> D is MxN)
    //   Specifically for D = A(M,K) * B(K,N): lane_row selects N-column (or M-row depending on operand order)!
    //   In AMD gfx12 ISA: A is row-indexed by (lane & 15) = M, B is col-indexed by (lane & 15) = N,
    //   and D element i in lane l is at row = (l >> 4) * 8 + i, col = (l & 15) -> that means B is rows(N), A is cols(M)
    //   if we swap (b_frag, a_frag) so D[row_m, col_n] = (lane_half*8+i, lane_row)!
    //   We verify exact layout in test_codecs.hip!
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int gm_base = block_m + warp_m * 32 + im * 16;
            const int gn_base = block_n + warp_n * 32 + in * 16;
            const int col = gn_base + lane_row;
            if (col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = gm_base + lane_half * 8 + i;
                    if (row < M) {
                        C[static_cast<size_t>(row) * N + col] = acc[im][in][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Native gfx1201 Double-Rate INT4 WMMA Peak Roofline Kernel (v_wmma_i32_16x16x32_iu4)
// Computes C_i32[M, N] = A_iu4[M, K] @ B_iu4[N, K]^T (K in INT4 elements, 8 per uint32)
// ============================================================================
__global__ __launch_bounds__(256)
void wmma_iu4_gemm_kernel(const uint32_t* __restrict__ A,
                          const uint32_t* __restrict__ B,
                          int32_t* __restrict__ C,
                          int M, int N, int K) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK_WORDS = 8; // 8 uint32 = 64 INT4 elements per K-tile!

    __shared__ uint32_t sA[BM][BK_WORDS + 1];
    __shared__ uint32_t sB[BN][BK_WORDS + 1];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int K_words = K >> 3;

    i32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    for (int bkw = 0; bkw < K_words; bkw += BK_WORDS) {
        // Load sA[128][8] (4096B = 256 threads * 16B)
        {
            int r = tid >> 1;
            int c = (tid & 1) << 2;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (block_m + r < M && bkw + c < K_words) {
                val = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(block_m + r) * K_words + bkw + c);
            }
            *reinterpret_cast<uint4*>(&sA[r][c]) = val;
        }
        // Load sB[64][8] (2048B = 128 threads * 16B)
        if (tid < 128) {
            int r = tid >> 1;
            int c = (tid & 1) << 2;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (block_n + r < N && bkw + c < K_words) {
                val = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(block_n + r) * K_words + bkw + c);
            }
            *reinterpret_cast<uint4*>(&sB[r][c]) = val;
        }
        __syncthreads();

        // 2 K-substeps of 32 INT4 elements (4 uint32s each; each lane-half reads 2 uint32s = 16 INT4!)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kw_off = ks * 4 + lane_half * 2;
            i32x2_t a_frag[2];
            i32x2_t b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t* p = &sA[warp_m * 32 + im * 16 + lane_row][kw_off];
                a_frag[im][0] = static_cast<int32_t>(p[0]);
                a_frag[im][1] = static_cast<int32_t>(p[1]);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t* p = &sB[warp_n * 32 + in * 16 + lane_row][kw_off];
                b_frag[in][0] = static_cast<int32_t>(p[0]);
                b_frag[in][1] = static_cast<int32_t>(p[1]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
#if defined(__gfx1201__) || defined(__GFX12__)
                    acc[im][in] = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                        true, a_frag[im], true, b_frag[in], acc[im][in], false);
#endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int gm_base = block_m + warp_m * 32 + im * 16;
            const int gn_base = block_n + warp_n * 32 + in * 16;
            const int col = gn_base + lane_row;
            if (col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = gm_base + lane_half * 8 + i;
                    if (row < M) {
                        C[static_cast<size_t>(row) * N + col] = acc[im][in][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Fused Dequant + gfx1201 FP16 WMMA Prefill GEMM for ALL ROQ Codecs (M >= 16)
// Phase 3 Rocket: Macro-tile 128(M) x 64(N) x 32(K), 4x2 = 8 Wave32 warps!
// Each warp executes 2x2 = 4 WMMA instructions per K-step (2x weight reuse!).
// Uses 256-entry half2 NF4-pair LUT in LDS for ultra-fast NF4 dequantization!
// ============================================================================
template <Codec C>
constexpr int qt_codec_v() {
    return (C == Codec::ROQ_QT125 || C == Codec::ROQ_QT175) ? 4 : 2;
}
template <Codec C>
constexpr int qt_codec_b() {
    if constexpr (C == Codec::ROQ_QT10)  return 2;
    if constexpr (C == Codec::ROQ_QT125) return 5;
    if constexpr (C == Codec::ROQ_QT15)  return 3;
    if constexpr (C == Codec::ROQ_QT175) return 7;
    if constexpr (C == Codec::ROQ_QT20)  return 4;
    if constexpr (C == Codec::ROQ_QT25)  return 5;
    if constexpr (C == Codec::ROQ_QT30)  return 6;
    return 4;
}

template <Codec CODEC, bool IS_SOA = false, int BM = 128>
__global__ __launch_bounds__(256)
void roq_gemm_wmma_f16_kernel(const float* __restrict__ X,
                              const void* __restrict__ w_payload,
                              const __half* __restrict__ cb_ptr,
                              float* __restrict__ Y,
                              int M, int N, int K, bool accumulate,
                              bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f,
                              const __half* __restrict__ cb_ptr2 = nullptr) {
    constexpr int BN = 64;
    constexpr int BK = 32; // Exact 1 micro-scale group of 32 weights!
    constexpr int M_TILES = BM / 64; // 1 (BM=64, ~56 VGPRs 2x occ!) or 2 (BM=128)
    constexpr bool IS_QT = is_qt_codec(CODEC);
    constexpr bool IS_QT_V4 = IS_QT && (qt_codec_v<CODEC>() == 4);
    constexpr int  CB64_N = IS_QT_V4 ? 1024 : (IS_QT ? 512 : 256);

    __shared__ _Float16 sA[BM][40]; // +8 pad = 16B-aligned ds_read_b128 + zero bank conflicts!
    __shared__ _Float16 sB[BN][40];
    __shared__ uint64_t s_cb64[CB64_N]; // 2KB (4KB for V=2 QT, 8KB for V=4 QT)

    const int tid = threadIdx.x;
    if constexpr (CODEC == Codec::ROQ_L2 || CODEC == Codec::ROQ_L3) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_ptr)[tid];
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
        reinterpret_cast<uint32_t*>(s_cb64)[tid] = reinterpret_cast<const uint32_t*>(cb_ptr)[tid];
    } else if constexpr (IS_QT) {
        if constexpr (IS_SOA) {
            // IS_SOA reused for QT to denote 1024-state v2/v3 LUT!
            reinterpret_cast<uint4*>(s_cb64)[tid] = reinterpret_cast<const uint4*>(cb_ptr)[tid];
            if constexpr (IS_QT_V4) {
                reinterpret_cast<uint4*>(s_cb64 + 512)[tid] = reinterpret_cast<const uint4*>(cb_ptr2)[tid];
            }
        } else {
            const uint32_t* cb2 = reinterpret_cast<const uint32_t*>(cb_ptr);
            uint32_t* dst = reinterpret_cast<uint32_t*>(s_cb64);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t st = static_cast<uint32_t>(tid + k * 256);
                dst[st] = cb2[qt_state_hash2d(st, 0u)];
            }
        }
    } else if constexpr (CODEC == Codec::ROQ_NVFP4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kFP4E2M1[tid & 15]),
                           __float2half(kFP4E2M1[(tid >> 4) & 15]));
    } else if constexpr (CODEC == Codec::ROQ_T158) {
        if (tid < 243) {
            int v = tid;
            uint64_t pk = 0;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                int8_t tr = static_cast<int8_t>((v % 3) - 1);
                v /= 3;
                pk |= (static_cast<uint64_t>(static_cast<uint8_t>(tr)) << (k * 8));
            }
            s_cb64[tid] = pk;
        }
    } else if constexpr (CODEC == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else if constexpr (CODEC == Codec::ROQ_L4_INT && IS_SOA) {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(static_cast<float>(v0)),
                           __float2half(static_cast<float>(v1)));
    } else if constexpr (CODEC == Codec::ROQ_FP8M) {
        __half h = __float2half(dev_fp8_to_f32(static_cast<uint8_t>(tid)));
        uint16_t bits;
        memcpy(&bits, &h, 2);
        reinterpret_cast<uint16_t*>(s_cb64)[tid] = bits;
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> 32 rows each (2 WMMA M-tiles!)
    const int warp_n = wid & 1;  // 0..1 -> 32 cols each (2 WMMA N-tiles!)

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int num_blocks_k = K >> 7;

    const size_t rs_bytes = row_scales_padded_bytes(N, CODEC);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;

    fp32x8_t acc[M_TILES][2];
    #pragma unroll
    for (int im = 0; im < M_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Load & convert A tile [BM, 32] FP32 -> FP16 into sA
        {
            const int r0 = tid >> 2;        // 0..63
            const int c  = (tid & 3) << 3;  // 0, 8, 16, 24
            #pragma unroll
            for (int half_m = 0; half_m < M_TILES; ++half_m) {
                const int r = r0 + half_m * 64;
                if (block_m + r < M && bk + c < K) {
                    if (x_is_fp16) {
                        const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(block_m + r) * K + bk + c;
                        *reinterpret_cast<uint4*>(&sA[r][c]) = *reinterpret_cast<const uint4*>(xh);
                    } else {
                        const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + c;
                        float4 x0 = *reinterpret_cast<const float4*>(xp);
                        float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                        sA[r][c + 0] = static_cast<_Float16>(x0.x);
                        sA[r][c + 1] = static_cast<_Float16>(x0.y);
                        sA[r][c + 2] = static_cast<_Float16>(x0.z);
                        sA[r][c + 3] = static_cast<_Float16>(x0.w);
                        sA[r][c + 4] = static_cast<_Float16>(x1.x);
                        sA[r][c + 5] = static_cast<_Float16>(x1.y);
                        sA[r][c + 6] = static_cast<_Float16>(x1.z);
                        sA[r][c + 7] = static_cast<_Float16>(x1.w);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sA[r][c + i] = static_cast<_Float16>(0.0f);
                }
            }
        }

        // 2. Dequantize B tile [64, 32] directly into sB (FP16) — exact 1 micro-group per 32!
        {
            const int r = tid >> 2;        // 0..63 (N-row in tile)
            const int c = (tid & 3) << 3;  // 0, 8, 16, 24 (8 weights per thread!)
            const int gn = block_n + r;
            const int blk_idx = bk >> 7;
            const int g = (bk >> 5) & 3;   // micro-scale group 0..3

            if (gn < N && bk + c < K) {
                if constexpr (CODEC == Codec::ROQ_L4_INT) {
                    if constexpr (IS_SOA) {
                        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
                        const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
                        const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(ms_base[static_cast<size_t>(gn) * (K >> 5) + (bk >> 5)])));
                        const __half2* lut = reinterpret_cast<const __half2*>(s_cb64);
                        uint32_t qw = q_u32[static_cast<size_t>(gn) * (K >> 3) + ((bk + c) >> 3)];
                        __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                        dst2[0] = __hmul2(lut[(qw      ) & 0xFFu], ms2);
                        dst2[1] = __hmul2(lut[(qw >>  8) & 0xFFu], ms2);
                        dst2[2] = __hmul2(lut[(qw >> 16) & 0xFFu], ms2);
                        dst2[3] = __hmul2(lut[(qw >> 24) & 0xFFu], ms2);
                    } else {
                        const BlockL4Int* blk = reinterpret_cast<const BlockL4Int*>(blk_base) +
                                                static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        float ms = dev_fp8_to_f32(blk->micro_scales[g]);
                        uint32_t qw = blk->q[g * 4 + (c >> 3)];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int32_t w = static_cast<int32_t>(qw << (28 - i * 4)) >> 28;
                            sB[r][c + i] = static_cast<_Float16>(static_cast<float>(w) * ms);
                        }
                    }
                } else if constexpr (CODEC == Codec::ROQ_L4_NF4) {
                    uint32_t qw;
                    uint8_t ms_b;
                    if constexpr (IS_SOA) {
                        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
                        const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
                        qw = q_u32[static_cast<size_t>(gn) * (K >> 3) + ((bk + c) >> 3)];
                        ms_b = ms_base[static_cast<size_t>(gn) * (K >> 5) + (bk >> 5)];
                    } else {
                        const BlockL4Int* blk = reinterpret_cast<const BlockL4Int*>(blk_base) +
                                                static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        qw = blk->q[g * 4 + (c >> 3)];
                        ms_b = blk->micro_scales[g];
                    }
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(ms_b)));
                    const __half2* nf4_p = reinterpret_cast<const __half2*>(s_cb64);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                    dst2[0] = __hmul2(nf4_p[(qw      ) & 0xFFu], ms2);
                    dst2[1] = __hmul2(nf4_p[(qw >>  8) & 0xFFu], ms2);
                    dst2[2] = __hmul2(nf4_p[(qw >> 16) & 0xFFu], ms2);
                    dst2[3] = __hmul2(nf4_p[(qw >> 24) & 0xFFu], ms2);
                } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
                    const BlockL4VQ* blk = reinterpret_cast<const BlockL4VQ*>(blk_base) +
                                           static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(blk->micro_scales[g])));
                    const __half2* cb2 = reinterpret_cast<const __half2*>(s_cb64);
                    const int p0 = (g * 16) + (c >> 1);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        dst2[p] = __hmul2(cb2[blk->idx[p0 + p]], ms2);
                    }
                } else if constexpr (CODEC == Codec::ROQ_L3) {
                    const BlockL3* blk = reinterpret_cast<const BlockL3*>(blk_base) +
                                         static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(blk->micro_scales[g])));
                    uint32_t sign_word = blk->signs[g];
                    const int q0 = (g * 8) + (c >> 2);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        uint64_t raw = s_cb64[blk->idx[q0 + q]];
                        uint32_t s4 = (sign_word >> (c + q * 4)) & 0xFu;
                        uint64_t smask = ((uint64_t)(s4 & 1u) << 15) |
                                         ((uint64_t)((s4 >> 1) & 1u) << 31) |
                                         ((uint64_t)((s4 >> 2) & 1u) << 47) |
                                         ((uint64_t)((s4 >> 3) & 1u) << 63);
                        raw ^= smask;
                        __half2 h0, h1;
                        uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                        memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                        dst2[q * 2 + 0] = __hmul2(h0, ms2);
                        dst2[q * 2 + 1] = __hmul2(h1, ms2);
                    }
                } else if constexpr (CODEC == Codec::ROQ_L2) {
                    const BlockL2* blk = reinterpret_cast<const BlockL2*>(blk_base) +
                                         static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(blk->micro_scales[g])));
                    const int q0 = (g * 8) + (c >> 2);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        uint64_t raw = s_cb64[blk->idx[q0 + q]];
                        __half2 h0, h1;
                        uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                        memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                        dst2[q * 2 + 0] = __hmul2(h0, ms2);
                        dst2[q * 2 + 1] = __hmul2(h1, ms2);
                    }
                } else if constexpr (IS_QT) {
                    constexpr int QV = qt_codec_v<CODEC>();
                    constexpr int QB = qt_codec_b<CODEC>();
                    constexpr int QSTEPS = 128 / QV;
                    constexpr int QINIT = (10 + QB - 1) / QB;
                    constexpr uint32_t QMASK = (1u << QB) - 1u;
                    constexpr size_t QBYTES = block_bytes_for_codec(CODEC);
                    const uint32_t* rw = reinterpret_cast<const uint32_t*>(
                        blk_base + (static_cast<size_t>(gn) * num_blocks_k + blk_idx) * QBYTES);
                    const uint32_t* cb0 = reinterpret_cast<const uint32_t*>(s_cb64);
                    auto get_inp = [&](int idx) -> uint32_t {
                        int m = idx & (QSTEPS - 1);
                        uint32_t bp = static_cast<uint32_t>(m * QB);
                        uint32_t wi = bp >> 5, bo = bp & 31u;
                        uint32_t v = rw[wi] >> bo;
                        if (bo + QB > 32u) v |= rw[wi + 1] << (32u - bo);
                        return v & QMASK;
                    };
                    uint32_t* dst2 = reinterpret_cast<uint32_t*>(&sB[r][c]);
                    if constexpr (QV == 2) {
                        const int p0 = g * 16 + (c >> 1);
                        uint32_t st = 0u;
                        #pragma unroll
                        for (int k = QINIT; k >= 1; --k) st = ((st << QB) | get_inp(p0 - k)) & 1023u;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            st = ((st << QB) | get_inp(p0 + q)) & 1023u;
                            dst2[q] = cb0[st];
                        }
                    } else {
                        const uint32_t* cb1 = reinterpret_cast<const uint32_t*>(s_cb64 + 512);
                        const int p0 = g * 8 + (c >> 2);
                        uint32_t st = 0u;
                        #pragma unroll
                        for (int k = QINIT; k >= 1; --k) st = ((st << QB) | get_inp(p0 - k)) & 1023u;
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            st = ((st << QB) | get_inp(p0 + q)) & 1023u;
                            dst2[q * 2 + 0] = cb0[st];
                            dst2[q * 2 + 1] = cb1[st];
                        }
                    }
                } else if constexpr (CODEC == Codec::ROQ_NVFP4) {
                    const BlockNVFP4* blk = reinterpret_cast<const BlockNVFP4*>(blk_base) +
                                            static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                    uint32_t qw = blk->q[g * 4 + (c >> 3)];
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(blk->micro_scales[g * 2 + (c >> 4)])));
                    const __half2* lut = reinterpret_cast<const __half2*>(s_cb64);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                    dst2[0] = __hmul2(lut[(qw      ) & 0xFFu], ms2);
                    dst2[1] = __hmul2(lut[(qw >>  8) & 0xFFu], ms2);
                    dst2[2] = __hmul2(lut[(qw >> 16) & 0xFFu], ms2);
                    dst2[3] = __hmul2(lut[(qw >> 24) & 0xFFu], ms2);
                } else if constexpr (CODEC == Codec::ROQ_T158) {
                    const BlockT158* blk = reinterpret_cast<const BlockT158*>(blk_base) +
                                           static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                    const float sc = __half2float(*reinterpret_cast<const __half*>(&blk->scale_fp16));
                    const int e0 = g * 32 + c;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int e = e0 + i;
                        int bi = e / 5, rem = e - bi * 5;
                        int8_t tr = static_cast<int8_t>((s_cb64[blk->packed[bi]] >> (rem * 8)) & 0xFFu);
                        sB[r][c + i] = static_cast<_Float16>(static_cast<float>(tr) * sc);
                    }
                } else if constexpr (CODEC == Codec::ROQ_FP8M) {
                    uint64_t q8;
                    uint8_t ms_b;
                    if constexpr (IS_SOA) {
                        const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * K;
                        q8 = *reinterpret_cast<const uint64_t*>(blk_base + static_cast<size_t>(gn) * K + bk + c);
                        ms_b = ms_base[static_cast<size_t>(gn) * (K >> 5) + (bk >> 5)];
                    } else {
                        const BlockFP8M* blk = reinterpret_cast<const BlockFP8M*>(blk_base) +
                                               static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        q8 = *reinterpret_cast<const uint64_t*>(blk->q + (g * 32) + c);
                        ms_b = blk->micro_scales[g];
                    }
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(ms_b)));
                    const uint16_t* fp8_lut = reinterpret_cast<const uint16_t*>(s_cb64);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB[r][c]);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t b2 = static_cast<uint32_t>((q8 >> (p * 16)) & 0xFFFFu);
                        uint32_t h2u = static_cast<uint32_t>(fp8_lut[b2 & 0xFFu]) |
                                      (static_cast<uint32_t>(fp8_lut[b2 >> 8]) << 16);
                        __half2 h2;
                        memcpy(&h2, &h2u, 4);
                        dst2[p] = __hmul2(h2, ms2);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sB[r][c + i] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        // 3. Execute 2 K-substeps of 16 via M_TILESx2 native gfx1201 FP16 WMMA using 16B ds_read_b128!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            fp16x8_t a_frag[M_TILES], b_frag[2];

            #pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                uint4 v = *reinterpret_cast<const uint4*>(&sA[warp_m * (M_TILES * 16) + im * 16 + lane_row][k_off]);
                memcpy(&a_frag[im], &v, 16);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                uint4 v = *reinterpret_cast<const uint4*>(&sB[warp_n * 32 + in * 16 + lane_row][k_off]);
                memcpy(&b_frag[in], &v, 16);
            }
            #pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
#if defined(__gfx1201__) || defined(__GFX12__)
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
#endif
                }
            }
        }
        __syncthreads();
    }

    // Store Y[M, N] with per-row super_scale applied!
    #pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
        const int gm_base = block_m + warp_m * (M_TILES * 16) + im * 16;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
            if (gn < N) {
                const float super_scale = (CODEC == Codec::ROQ_T158) ? 1.0f : row_scales[gn];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float val = acc[im][in][i] * super_scale;
                        if (epilogue_silu_scale > 0.0f) {
                            float s = val * epilogue_silu_scale;
                            val = s / (1.0f + __expf(-s));
                        }
                        if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                        else            Y[static_cast<size_t>(gm) * N + gn]  = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Fast BF16 Weight WMMA Prefill GEMM (M >= 16): accelerates moe_router,
// hc.inject, gdn_a, gdn_b, idx_qk by 15-20x during prefill!
// ============================================================================
__global__ __launch_bounds__(256)
void bf16_gemm_wmma_f16_kernel(const float* __restrict__ X,
                               const uint16_t* __restrict__ W_bf16,
                               float* __restrict__ Y,
                               int M, int N, int K, bool accumulate) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;

    __shared__ _Float16 sA[BM][40]; // +8 pad = 16B-aligned ds_read_b128 + zero bank conflicts!
    __shared__ _Float16 sB[BN][40];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    fp32x8_t acc[2];
    acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int bk = 0; bk < K; bk += BK) {
        const int r = tid >> 2;
        const int c = (tid & 3) << 3;
        if (block_m + r < M && bk + c < K) {
            const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + c;
            float4 x0 = *reinterpret_cast<const float4*>(xp);
            float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            sA[r][c + 0] = static_cast<_Float16>(x0.x); sA[r][c + 1] = static_cast<_Float16>(x0.y);
            sA[r][c + 2] = static_cast<_Float16>(x0.z); sA[r][c + 3] = static_cast<_Float16>(x0.w);
            sA[r][c + 4] = static_cast<_Float16>(x1.x); sA[r][c + 5] = static_cast<_Float16>(x1.y);
            sA[r][c + 6] = static_cast<_Float16>(x1.z); sA[r][c + 7] = static_cast<_Float16>(x1.w);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sA[r][c + i] = static_cast<_Float16>(0.0f);
        }
        const int gn = block_n + r;
        if (gn < N && bk + c < K) {
            const uint16_t* wp = W_bf16 + static_cast<size_t>(gn) * K + bk + c;
            uint64_t w0 = *reinterpret_cast<const uint64_t*>(wp);
            uint64_t w1 = *reinterpret_cast<const uint64_t*>(wp + 4);
            auto b2h = [](uint16_t b) -> _Float16 {
                uint32_t u = static_cast<uint32_t>(b) << 16;
                float f; memcpy(&f, &u, 4);
                return static_cast<_Float16>(f);
            };
            sB[r][c + 0] = b2h(static_cast<uint16_t>(w0));
            sB[r][c + 1] = b2h(static_cast<uint16_t>(w0 >> 16));
            sB[r][c + 2] = b2h(static_cast<uint16_t>(w0 >> 32));
            sB[r][c + 3] = b2h(static_cast<uint16_t>(w0 >> 48));
            sB[r][c + 4] = b2h(static_cast<uint16_t>(w1));
            sB[r][c + 5] = b2h(static_cast<uint16_t>(w1 >> 16));
            sB[r][c + 6] = b2h(static_cast<uint16_t>(w1 >> 32));
            sB[r][c + 7] = b2h(static_cast<uint16_t>(w1 >> 48));
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sB[r][c + i] = static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            fp16x8_t af, bf[2];
            uint4 va = *reinterpret_cast<const uint4*>(&sA[warp_m * 16 + lane_row][k_off]);
            memcpy(&af, &va, 16);
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                uint4 vb = *reinterpret_cast<const uint4*>(&sB[warp_n * 32 + in * 16 + lane_row][k_off]);
                memcpy(&bf[in], &vb, 16);
#if defined(__gfx1201__) || defined(__GFX12__)
                acc[in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf[in], acc[in]);
#endif
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int gm_base = block_m + warp_m * 16;
        const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
        if (gn < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = gm_base + lane_half * 8 + i;
                if (gm < M) {
                    if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += acc[in][i];
                    else            Y[static_cast<size_t>(gm) * N + gn]  = acc[in][i];
                }
            }
        }
    }
}

// ============================================================================
// Phase 3 Rocket: Native gfx1201 FP8 WMMA Prefill GEMM (128x128x32, 2x FLOPS!)
// Uses v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 + v_cvt_pk_fp8_f32 + ds_read_b64!
// Each warp executes 2x4 = 8 FP8 WMMAs per K-substep (2x activation & weight reuse)!
// ============================================================================
__device__ __forceinline__ uint64_t pack8_f32_to_fp8_u64(float f0, float f1, float f2, float f3,
                                                         float f4, float f5, float f6, float f7) {
#if defined(__gfx1201__) || defined(__GFX12__)
    f0 = wmma_clamp_fp8(f0); f1 = wmma_clamp_fp8(f1); f2 = wmma_clamp_fp8(f2); f3 = wmma_clamp_fp8(f3);
    f4 = wmma_clamp_fp8(f4); f5 = wmma_clamp_fp8(f5); f6 = wmma_clamp_fp8(f6); f7 = wmma_clamp_fp8(f7);
    uint32_t p0, p1, p2, p3;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p0) : "v"(f0), "v"(f1));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p1) : "v"(f2), "v"(f3));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p2) : "v"(f4), "v"(f5));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p3) : "v"(f6), "v"(f7));
    uint32_t w0 = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
    uint32_t w1 = (p2 & 0xFFFFu) | ((p3 & 0xFFFFu) << 16);
    return static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
#else
    float f[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
    i32x2_t r = pack8_f32_to_fp8(f);
    return static_cast<uint64_t>(static_cast<uint32_t>(r[0])) |
           (static_cast<uint64_t>(static_cast<uint32_t>(r[1])) << 32);
#endif
}

template <Codec CODEC, bool IS_SOA = false, int BM = 128>
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8_kernel(const float* __restrict__ X,
                              const void* __restrict__ w_payload,
                              const void* __restrict__ cb_ptr,
                              float* __restrict__ Y,
                              int M, int N, int K, bool accumulate,
                              bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f) {
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int M_TILES = BM / 64; // 1 (BM=64, ~64 VGPRs -> 2-3x occ!) or 2 (BM=128)
    constexpr float kBScale = (CODEC == Codec::ROQ_FP8M) ? 1.0f : ((CODEC == Codec::ROQ_L4_INT) ? 8.0f : 16.0f);
    constexpr float kInvBScale = 1.0f / kBScale;
    constexpr bool IS_QT = is_qt_codec(CODEC);
    constexpr bool IS_QT_V4 = IS_QT && (qt_codec_v<CODEC>() == 4);
    // Direct-to-FP8 WMMA LUT: ONLY 2 KB (256 u64s) for V=2 QT, 4 KB (512 u64s) for V=4 QT or legacy v1 QT20!
    constexpr int CB64_N = ((IS_QT && !IS_SOA) || IS_QT_V4) ? 512 : 256;

    __shared__ uint8_t  sA[BM][40]; // 5 KB, 8B-aligned, zero bank conflicts!
    __shared__ uint8_t  sB[BN][40]; // 5 KB, 8B-aligned, zero bank conflicts!
    __shared__ uint64_t s_cb64[CB64_N];

    const int tid = threadIdx.x;
    if constexpr (CODEC == Codec::ROQ_L2 || CODEC == Codec::ROQ_L3) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_ptr)[tid];
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
        reinterpret_cast<uint32_t*>(s_cb64)[tid] = reinterpret_cast<const uint32_t*>(cb_ptr)[tid];
    } else if constexpr (IS_QT) {
        if constexpr (IS_SOA) {
            // AMD RDNA 4 Direct-to-FP8 WMMA LUT (cb_ptr = uint16_t* d_qt*_fp8 pre-scaled by kBScale=16.0f!)
            if constexpr (IS_QT_V4) {
                reinterpret_cast<uint4*>(s_cb64)[tid] = reinterpret_cast<const uint4*>(cb_ptr)[tid]; // 256 x 16B = 4 KB (2048 u16s)
            } else {
                s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_ptr)[tid]; // 256 x 8B = 2 KB (1024 u16s)!
            }
        } else {
            const uint32_t* cb2 = reinterpret_cast<const uint32_t*>(cb_ptr);
            uint32_t* dst = reinterpret_cast<uint32_t*>(s_cb64);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t st = static_cast<uint32_t>(tid + k * 256);
                dst[st] = cb2[qt_state_hash2d(st, 0u)];
            }
        }
    } else if constexpr (CODEC == Codec::ROQ_NVFP4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kFP4E2M1[tid & 15]),
                           __float2half(kFP4E2M1[(tid >> 4) & 15]));
    } else if constexpr (CODEC == Codec::ROQ_T158) {
        if (tid < 243) {
            int v = tid;
            uint64_t pk = 0;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                int8_t tr = static_cast<int8_t>((v % 3) - 1);
                v /= 3;
                pk |= (static_cast<uint64_t>(static_cast<uint8_t>(tr)) << (k * 8));
            }
            s_cb64[tid] = pk;
        }
    } else if constexpr (CODEC == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else if constexpr (CODEC == Codec::ROQ_L4_INT) {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(static_cast<float>(v0)),
                           __float2half(static_cast<float>(v1)));
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> 32 rows each (2 WMMA M-tiles!)
    const int warp_n = wid & 1;  // 0..1 -> 64 cols each (4 WMMA N-tiles!)
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int num_blocks_k = K >> 7;

    const size_t rs_bytes = row_scales_padded_bytes(N, CODEC);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;

    fp32x8_t acc[M_TILES][4];
    #pragma unroll
    for (int im = 0; im < M_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Load & convert A tile [BM, 32] FP32 -> FP8 into sA
        {
            const int r0 = tid >> 2;        // 0..63
            const int c  = (tid & 3) << 3;  // 0, 8, 16, 24
            #pragma unroll
            for (int half_m = 0; half_m < M_TILES; ++half_m) {
                const int r = r0 + half_m * 64;
                uint64_t pk = 0ull;
                if (block_m + r < M && bk + c < K) {
                    if (x_is_fp16) {
                        const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(block_m + r) * K + bk + c;
                        uint4 v = *reinterpret_cast<const uint4*>(xh);
                        __half2 h0, h1, h2, h3;
                        memcpy(&h0, &v.x, 4); memcpy(&h1, &v.y, 4);
                        memcpy(&h2, &v.z, 4); memcpy(&h3, &v.w, 4);
                        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                        float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                        pk = pack8_f32_to_fp8_u64(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
                    } else {
                        const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + c;
                        float4 x0 = *reinterpret_cast<const float4*>(xp);
                        float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                        pk = pack8_f32_to_fp8_u64(x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
                    }
                }
                *reinterpret_cast<uint64_t*>(&sA[r][c]) = pk;
            }
        }

        // 2. Dequantize B tile [128, 32] -> FP8 into sB (2 rows per 4-thread group)
        {
            const int r0 = tid >> 2;        // 0..63
            const int c  = (tid & 3) << 3;  // 0, 8, 16, 24
            const int blk_idx = bk >> 7;
            const int g = (bk >> 5) & 3;
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const int r = r0 + half_n * 64;
                const int gn = block_n + r;
                uint64_t pk = 0ull;
                if (gn < N && bk + c < K) {
                    if constexpr (CODEC == Codec::ROQ_L4_NF4 || CODEC == Codec::ROQ_L4_INT) {
                        uint32_t qw;
                        uint8_t ms_b;
                        if constexpr (IS_SOA) {
                            const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
                            const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
                            qw = q_u32[static_cast<size_t>(gn) * (K >> 3) + ((bk + c) >> 3)];
                            ms_b = ms_base[static_cast<size_t>(gn) * (K >> 5) + (bk >> 5)];
                        } else {
                            const BlockL4Int* blk = reinterpret_cast<const BlockL4Int*>(blk_base) +
                                                    static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                            qw = blk->q[g * 4 + (c >> 3)];
                            ms_b = blk->micro_scales[g];
                        }
                        const float ms = dev_fp8_to_f32(ms_b) * kBScale;
                        const __half2* lut = reinterpret_cast<const __half2*>(s_cb64);
                        float2 f0 = __half22float2(lut[(qw      ) & 0xFFu]);
                        float2 f1 = __half22float2(lut[(qw >>  8) & 0xFFu]);
                        float2 f2 = __half22float2(lut[(qw >> 16) & 0xFFu]);
                        float2 f3 = __half22float2(lut[(qw >> 24) & 0xFFu]);
                        pk = pack8_f32_to_fp8_u64(f0.x * ms, f0.y * ms, f1.x * ms, f1.y * ms,
                                                  f2.x * ms, f2.y * ms, f3.x * ms, f3.y * ms);
                    } else if constexpr (IS_QT) {
                        constexpr int QV = qt_codec_v<CODEC>();
                        constexpr int QB = qt_codec_b<CODEC>();
                        constexpr int QSTEPS = 128 / QV;
                        constexpr int QINIT = (10 + QB - 1) / QB;
                        constexpr uint32_t QMASK = (1u << QB) - 1u;
                        constexpr size_t QBYTES = block_bytes_for_codec(CODEC);
                        const uint32_t* rw = reinterpret_cast<const uint32_t*>(
                            blk_base + (static_cast<size_t>(gn) * num_blocks_k + blk_idx) * QBYTES);
                        auto get_inp = [&](int idx) -> uint32_t {
                            int m = idx & (QSTEPS - 1);
                            uint32_t bp = static_cast<uint32_t>(m * QB);
                            uint32_t wi = bp >> 5, bo = bp & 31u;
                            uint32_t v = rw[wi] >> bo;
                            if (bo + QB > 32u) v |= rw[wi + 1] << (32u - bo);
                            return v & QMASK;
                        };
                        if constexpr (IS_SOA) {
                            // Direct-to-FP8 WMMA: 1 ds_read_u16 per 2 weights, ZERO f16->f32->mul->fp8 ALU!
                            const uint16_t* lut0 = reinterpret_cast<const uint16_t*>(s_cb64);
                            if constexpr (QV == 2) {
                                const int p0 = g * 16 + (c >> 1);
                                uint32_t st = 0u;
                                #pragma unroll
                                for (int k = QINIT; k >= 1; --k) st = ((st << QB) | get_inp(p0 - k)) & 1023u;
                                uint64_t p = 0ull;
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    st = ((st << QB) | get_inp(p0 + q)) & 1023u;
                                    p |= static_cast<uint64_t>(lut0[st]) << (q * 16);
                                }
                                pk = p;
                            } else {
                                const uint16_t* lut1 = lut0 + 1024;
                                const int p0 = g * 8 + (c >> 2);
                                uint32_t st = 0u;
                                #pragma unroll
                                for (int k = QINIT; k >= 1; --k) st = ((st << QB) | get_inp(p0 - k)) & 1023u;
                                uint64_t p = 0ull;
                                #pragma unroll
                                for (int q = 0; q < 2; ++q) {
                                    st = ((st << QB) | get_inp(p0 + q)) & 1023u;
                                    p |= static_cast<uint64_t>(lut0[st]) << (q * 32);
                                    p |= static_cast<uint64_t>(lut1[st]) << (q * 32 + 16);
                                }
                                pk = p;
                            }
                        } else {
                            // Legacy v1 QT20 path
                            const __half2* cb2 = reinterpret_cast<const __half2*>(s_cb64);
                            const int p0 = g * 16 + (c >> 1);
                            uint32_t st = 0u;
                            #pragma unroll
                            for (int k = QINIT; k >= 1; --k) st = ((st << QB) | get_inp(p0 - k)) & 1023u;
                            float f[8];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                st = ((st << QB) | get_inp(p0 + q)) & 1023u;
                                float2 fv = __half22float2(cb2[st]);
                                f[q * 2 + 0] = fv.x * kBScale;
                                f[q * 2 + 1] = fv.y * kBScale;
                            }
                            pk = pack8_f32_to_fp8_u64(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                        }
                    } else if constexpr (CODEC == Codec::ROQ_NVFP4) {
                        const BlockNVFP4* blk = reinterpret_cast<const BlockNVFP4*>(blk_base) +
                                                static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        uint32_t qw = blk->q[g * 4 + (c >> 3)];
                        const float ms = dev_fp8_to_f32(blk->micro_scales[g * 2 + (c >> 4)]) * kBScale;
                        const __half2* lut = reinterpret_cast<const __half2*>(s_cb64);
                        float2 f0 = __half22float2(lut[(qw      ) & 0xFFu]);
                        float2 f1 = __half22float2(lut[(qw >>  8) & 0xFFu]);
                        float2 f2 = __half22float2(lut[(qw >> 16) & 0xFFu]);
                        float2 f3 = __half22float2(lut[(qw >> 24) & 0xFFu]);
                        pk = pack8_f32_to_fp8_u64(f0.x * ms, f0.y * ms, f1.x * ms, f1.y * ms,
                                                  f2.x * ms, f2.y * ms, f3.x * ms, f3.y * ms);
                    } else if constexpr (CODEC == Codec::ROQ_T158) {
                        const BlockT158* blk = reinterpret_cast<const BlockT158*>(blk_base) +
                                               static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        const float sc = __half2float(*reinterpret_cast<const __half*>(&blk->scale_fp16)) * kBScale;
                        const int e0 = g * 32 + c;
                        float f[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int e = e0 + i;
                            int bi = e / 5, rem = e - bi * 5;
                            int8_t tr = static_cast<int8_t>((s_cb64[blk->packed[bi]] >> (rem * 8)) & 0xFFu);
                            f[i] = static_cast<float>(tr) * sc;
                        }
                        pk = pack8_f32_to_fp8_u64(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                    } else if constexpr (CODEC == Codec::ROQ_FP8M) {
                        uint64_t q8;
                        uint8_t ms_b;
                        if constexpr (IS_SOA) {
                            const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * K;
                            q8 = *reinterpret_cast<const uint64_t*>(blk_base + static_cast<size_t>(gn) * K + bk + c);
                            ms_b = ms_base[static_cast<size_t>(gn) * (K >> 5) + (bk >> 5)];
                        } else {
                            const BlockFP8M* blk = reinterpret_cast<const BlockFP8M*>(blk_base) +
                                                   static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                            q8 = *reinterpret_cast<const uint64_t*>(blk->q + (g * 32) + c);
                            ms_b = blk->micro_scales[g];
                        }
                        const float ms = dev_fp8_to_f32(ms_b) * kBScale;
                        pk = pack8_f32_to_fp8_u64(
                            dev_fp8_to_f32(static_cast<uint8_t>(q8      )) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >>  8)) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >> 16)) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >> 24)) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >> 32)) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >> 40)) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >> 48)) * ms,
                            dev_fp8_to_f32(static_cast<uint8_t>(q8 >> 56)) * ms);
                    } else if constexpr (CODEC == Codec::ROQ_L4_VQ) {
                        const BlockL4VQ* blk = reinterpret_cast<const BlockL4VQ*>(blk_base) +
                                               static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        const float ms = dev_fp8_to_f32(blk->micro_scales[g]) * kBScale;
                        const __half2* cb2 = reinterpret_cast<const __half2*>(s_cb64);
                        const int p0 = (g * 16) + (c >> 1);
                        float2 f0 = __half22float2(cb2[blk->idx[p0 + 0]]);
                        float2 f1 = __half22float2(cb2[blk->idx[p0 + 1]]);
                        float2 f2 = __half22float2(cb2[blk->idx[p0 + 2]]);
                        float2 f3 = __half22float2(cb2[blk->idx[p0 + 3]]);
                        pk = pack8_f32_to_fp8_u64(f0.x * ms, f0.y * ms, f1.x * ms, f1.y * ms,
                                                  f2.x * ms, f2.y * ms, f3.x * ms, f3.y * ms);
                    } else if constexpr (CODEC == Codec::ROQ_L3) {
                        const BlockL3* blk = reinterpret_cast<const BlockL3*>(blk_base) +
                                             static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        const float ms = dev_fp8_to_f32(blk->micro_scales[g]) * kBScale;
                        uint32_t sw = blk->signs[g];
                        const int q0 = (g * 8) + (c >> 2);
                        float f[8];
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            uint64_t raw = s_cb64[blk->idx[q0 + q]];
                            uint32_t s4 = (sw >> (c + q * 4)) & 0xFu;
                            uint64_t sm = ((uint64_t)(s4 & 1u) << 15) | ((uint64_t)((s4 >> 1) & 1u) << 31) |
                                          ((uint64_t)((s4 >> 2) & 1u) << 47) | ((uint64_t)((s4 >> 3) & 1u) << 63);
                            raw ^= sm;
                            __half2 h0, h1;
                            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                            float2 a0 = __half22float2(h0), a1 = __half22float2(h1);
                            f[q * 4 + 0] = a0.x * ms; f[q * 4 + 1] = a0.y * ms;
                            f[q * 4 + 2] = a1.x * ms; f[q * 4 + 3] = a1.y * ms;
                        }
                        pk = pack8_f32_to_fp8_u64(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                    } else if constexpr (CODEC == Codec::ROQ_L2) {
                        const BlockL2* blk = reinterpret_cast<const BlockL2*>(blk_base) +
                                             static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        const float ms = dev_fp8_to_f32(blk->micro_scales[g]) * kBScale;
                        const int q0 = (g * 8) + (c >> 2);
                        float f[8];
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            uint64_t raw = s_cb64[blk->idx[q0 + q]];
                            __half2 h0, h1;
                            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                            float2 a0 = __half22float2(h0), a1 = __half22float2(h1);
                            f[q * 4 + 0] = a0.x * ms; f[q * 4 + 1] = a0.y * ms;
                            f[q * 4 + 2] = a1.x * ms; f[q * 4 + 3] = a1.y * ms;
                        }
                        pk = pack8_f32_to_fp8_u64(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                    }
                }
                *reinterpret_cast<uint64_t*>(&sB[r][c]) = pk;
            }
        }
        __syncthreads();

        // 3. Execute 2 K-substeps of 16 via M_TILESx4 native gfx1201 FP8 WMMA (ds_read_b64!)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            i32x2_t a_frag[M_TILES], b_frag[4];
            #pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                uint64_t v = *reinterpret_cast<const uint64_t*>(&sA[warp_m * (M_TILES * 16) + im * 16 + lane_row][k_off]);
                a_frag[im][0] = static_cast<int32_t>(v);
                a_frag[im][1] = static_cast<int32_t>(v >> 32);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                uint64_t v = *reinterpret_cast<const uint64_t*>(&sB[warp_n * 64 + in * 16 + lane_row][k_off]);
                b_frag[in][0] = static_cast<int32_t>(v);
                b_frag[in][1] = static_cast<int32_t>(v >> 32);
            }
            #pragma unroll
            for (int im = 0; im < M_TILES; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
#if defined(__gfx1201__) || defined(__GFX12__)
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
#endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
        const int gm_base = block_m + warp_m * (M_TILES * 16) + im * 16;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int gn = block_n + warp_n * 64 + in * 16 + lane_row;
            if (gn < N) {
                const float super_scale = ((CODEC == Codec::ROQ_T158) ? 1.0f : row_scales[gn]) * kInvBScale;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float val = acc[im][in][i] * super_scale;
                        if (epilogue_silu_scale > 0.0f) {
                            float s = val * epilogue_silu_scale;
                            val = s / (1.0f + __expf(-s));
                        }
                        if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                        else            Y[static_cast<size_t>(gm) * N + gn]  = val;
                    }
                }
            }
        }
    }
}

// Phase 4D: Ultra-Lean BM=16, BN=128, BK=32 FP8 WMMA for B=7..16 Continuous Batching & Short Prompts!
// 8 warps x (1 M-tile x 1 N-tile of 16) = ONLY 8 accumulator VGPRs -> ~40 VGPRs, 7.7 KB LDS, 100% 32-waves/CU!
template <Codec CODEC, bool IS_SOA = false>
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8_bm16_kernel(const float* __restrict__ X,
                                   const void* __restrict__ w_payload,
                                   const __half* __restrict__ cb_ptr,
                                   float* __restrict__ Y,
                                   int M, int N, int K, bool accumulate,
                                   bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f) {
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr float kBScale = (CODEC == Codec::ROQ_L4_INT) ? 8.0f : 16.0f;
    constexpr float kInvBScale = 1.0f / kBScale;

    __shared__ uint8_t  sA[BM][40];  // 0.6 KB
    __shared__ uint8_t  sB[BN][40];  // 5.1 KB
    __shared__ uint64_t s_cb64[256]; // 2.0 KB -> 7.7 KB total (8 WGs/CU = 32 waves/CU!)

    const int tid = threadIdx.x;
    if constexpr (CODEC == Codec::ROQ_L2 || CODEC == Codec::ROQ_L3) {
        s_cb64[tid] = reinterpret_cast<const uint64_t*>(cb_ptr)[tid];
    } else if constexpr (CODEC == Codec::ROQ_L4_VQ || CODEC == Codec::ROQ_QT20) {
        reinterpret_cast<uint32_t*>(s_cb64)[tid] = reinterpret_cast<const uint32_t*>(cb_ptr)[tid];
    } else if constexpr (CODEC == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else if constexpr (CODEC == Codec::ROQ_L4_INT) {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(static_cast<float>(v0)),
                           __float2half(static_cast<float>(v1)));
    }
    __syncthreads();

    const int wid = tid >> 5;   // 0..7 -> 8 N-tiles of 16 = 128 cols!
    const int lane = tid & 31;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int block_n = blockIdx.x * BN;
    const int num_blocks_k = K >> 7;

    const size_t rs_bytes = row_scales_padded_bytes(N, CODEC);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;

    fp32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Load A [16, 32] -> sA (first 64 threads load 8 floats each)
        if (tid < 64) {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            uint64_t pk = 0ull;
            if (r < M && bk + c < K) {
                if (x_is_fp16) {
                    const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(r) * K + bk + c;
                    uint4 v = *reinterpret_cast<const uint4*>(xh);
                    __half2 h0, h1, h2, h3;
                    memcpy(&h0, &v.x, 4); memcpy(&h1, &v.y, 4);
                    memcpy(&h2, &v.z, 4); memcpy(&h3, &v.w, 4);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                    pk = pack8_f32_to_fp8_u64(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
                } else {
                    const float* xp = X + static_cast<size_t>(r) * K + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    pk = pack8_f32_to_fp8_u64(x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
                }
            }
            *reinterpret_cast<uint64_t*>(&sA[r][c]) = pk;
        }

        // 2. Dequantize B [128, 32] -> sB (2 rows per 4-thread group)
        {
            const int r0 = tid >> 2;
            const int c  = (tid & 3) << 3;
            const int blk_idx = bk >> 7;
            const int g = (bk >> 5) & 3;
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const int r = r0 + half_n * 64;
                const int gn = block_n + r;
                uint64_t pk = 0ull;
                if (gn < N && bk + c < K) {
                    if constexpr (CODEC == Codec::ROQ_L4_NF4 || CODEC == Codec::ROQ_L4_INT) {
                        uint32_t qw;
                        uint8_t ms_b;
                        if constexpr (IS_SOA) {
                            const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
                            const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
                            qw = q_u32[static_cast<size_t>(gn) * (K >> 3) + ((bk + c) >> 3)];
                            ms_b = ms_base[static_cast<size_t>(gn) * (K >> 5) + (bk >> 5)];
                        } else {
                            const BlockL4Int* blk = reinterpret_cast<const BlockL4Int*>(blk_base) +
                                                    static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                            qw = blk->q[g * 4 + (c >> 3)];
                            ms_b = blk->micro_scales[g];
                        }
                        const float ms = dev_fp8_to_f32(ms_b) * kBScale;
                        const __half2* lut = reinterpret_cast<const __half2*>(s_cb64);
                        float2 f0 = __half22float2(lut[(qw      ) & 0xFFu]);
                        float2 f1 = __half22float2(lut[(qw >>  8) & 0xFFu]);
                        float2 f2 = __half22float2(lut[(qw >> 16) & 0xFFu]);
                        float2 f3 = __half22float2(lut[(qw >> 24) & 0xFFu]);
                        pk = pack8_f32_to_fp8_u64(f0.x * ms, f0.y * ms, f1.x * ms, f1.y * ms,
                                                  f2.x * ms, f2.y * ms, f3.x * ms, f3.y * ms);
                    } else if constexpr (CODEC == Codec::ROQ_L3) {
                        const BlockL3* blk = reinterpret_cast<const BlockL3*>(blk_base) +
                                             static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        const float ms = dev_fp8_to_f32(blk->micro_scales[g]) * kBScale;
                        uint32_t sw = blk->signs[g];
                        const int q0 = (g * 8) + (c >> 2);
                        float f[8];
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            uint64_t raw = s_cb64[blk->idx[q0 + q]];
                            uint32_t s4 = (sw >> (c + q * 4)) & 0xFu;
                            uint64_t sm = ((uint64_t)(s4 & 1u) << 15) | ((uint64_t)((s4 >> 1) & 1u) << 31) |
                                          ((uint64_t)((s4 >> 2) & 1u) << 47) | ((uint64_t)((s4 >> 3) & 1u) << 63);
                            raw ^= sm;
                            __half2 h0, h1;
                            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                            float2 a0 = __half22float2(h0), a1 = __half22float2(h1);
                            f[q * 4 + 0] = a0.x * ms; f[q * 4 + 1] = a0.y * ms;
                            f[q * 4 + 2] = a1.x * ms; f[q * 4 + 3] = a1.y * ms;
                        }
                        pk = pack8_f32_to_fp8_u64(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                    } else if constexpr (CODEC == Codec::ROQ_L2) {
                        const BlockL2* blk = reinterpret_cast<const BlockL2*>(blk_base) +
                                             static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        const float ms = dev_fp8_to_f32(blk->micro_scales[g]) * kBScale;
                        const int q0 = (g * 8) + (c >> 2);
                        float f[8];
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            uint64_t raw = s_cb64[blk->idx[q0 + q]];
                            __half2 h0, h1;
                            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                            float2 a0 = __half22float2(h0), a1 = __half22float2(h1);
                            f[q * 4 + 0] = a0.x * ms; f[q * 4 + 1] = a0.y * ms;
                            f[q * 4 + 2] = a1.x * ms; f[q * 4 + 3] = a1.y * ms;
                        }
                        pk = pack8_f32_to_fp8_u64(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                    }
                }
                *reinterpret_cast<uint64_t*>(&sB[r][c]) = pk;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            uint64_t va = *reinterpret_cast<const uint64_t*>(&sA[lane_row][k_off]);
            uint64_t vb = *reinterpret_cast<const uint64_t*>(&sB[wid * 16 + lane_row][k_off]);
            i32x2_t af = {static_cast<int32_t>(va), static_cast<int32_t>(va >> 32)};
            i32x2_t bf = {static_cast<int32_t>(vb), static_cast<int32_t>(vb >> 32)};
#if defined(__gfx1201__) || defined(__GFX12__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, bf, acc);
#else
            (void)af; (void)bf;
#endif
        }
        __syncthreads();
    }

    const int gn = block_n + wid * 16 + lane_row;
    if (gn < N) {
        const float super_scale = row_scales[gn] * kInvBScale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = lane_half * 8 + i;
            if (gm < M) {
                float val = acc[i] * super_scale;
                if (epilogue_silu_scale > 0.0f) {
                    float s = val * epilogue_silu_scale;
                    val = s / (1.0f + __expf(-s));
                }
                if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                else            Y[static_cast<size_t>(gm) * N + gn]  = val;
            }
        }
    }
}

// Phase 4C: 100%-Cacheline-Coalesced BK=128 FP8 WMMA for ROQ-L4 SoA (BM=128, BN=64, BK=128!)
// 16 consecutive threads load ONE FULL 64B cacheline of 4-bit weights (100% GDDR6 efficiency vs 25% with BK=32!),
// 4x fewer __syncthreads() barriers, and acc[2][2] (~64 VGPRs = 2x occupancy vs 120 VGPRs!)
template <Codec CODEC>
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8_bk128_l4_soa_kernel(const float* __restrict__ X,
                                           const void* __restrict__ w_payload,
                                           float* __restrict__ Y,
                                           int M, int N, int K, bool accumulate,
                                           bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr float kBScale = (CODEC == Codec::ROQ_L4_INT) ? 8.0f : 16.0f;
    constexpr float kInvBScale = 1.0f / kBScale;

    __shared__ uint8_t  sA[BM][136];  // 17.4 KB, 8B-aligned, zero bank conflicts
    __shared__ uint8_t  sB[BN][136];  //  8.7 KB, 8B-aligned, zero bank conflicts
    __shared__ uint64_t s_cb64[256];  //  2.0 KB LUT -> 28.1 KB total (2 WGs/CU = 16 waves/CU!)

    const int tid = threadIdx.x;
    if constexpr (CODEC == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        reinterpret_cast<__half2*>(s_cb64)[tid] =
            __halves2half2(__float2half(static_cast<float>(v0)),
                           __float2half(static_cast<float>(v1)));
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> 32 rows each (2 WMMA M-tiles)
    const int warp_n = wid & 1;  // 0..1 -> 32 cols each (2 WMMA N-tiles)
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    const size_t rs_bytes = row_scales_padded_bytes(N, CODEC);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
    const uint8_t* ms_base = blk_base + static_cast<size_t>(N) * (K >> 1);
    const __half2* lut = reinterpret_cast<const __half2*>(s_cb64);

    fp32x8_t acc[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Thread mapping for BK=128: 16 threads/row x 16 rows/pass = 256 threads!
    // Each thread loads 8 elements = 4 bytes of 4-bit weights -> 16 contiguous threads = ONE FULL 64B CACHELINE!
    const int tr = tid >> 4;        // 0..15
    const int tc = (tid & 15) << 3; // 0, 8, ..., 120

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Load A [128, 128] -> sA (8 passes of 16 rows)
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = tr + p * 16;
            uint64_t pk = 0ull;
            if (block_m + r < M) {
                if (x_is_fp16) {
                    const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(block_m + r) * K + bk + tc;
                    uint4 v = *reinterpret_cast<const uint4*>(xh);
                    __half2 h0, h1, h2, h3;
                    memcpy(&h0, &v.x, 4); memcpy(&h1, &v.y, 4);
                    memcpy(&h2, &v.z, 4); memcpy(&h3, &v.w, 4);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                    pk = pack8_f32_to_fp8_u64(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
                } else {
                    const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + tc;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    pk = pack8_f32_to_fp8_u64(x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w);
                }
            }
            *reinterpret_cast<uint64_t*>(&sA[r][tc]) = pk;
        }

        // 2. Load & Dequantize B [64, 128] -> sB (4 passes of 16 rows, 100% 64B cacheline coalesced!)
        const int col_u32 = (bk + tc) >> 3;
        const int col_ms  = (bk + tc) >> 5;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = tr + p * 16;
            const int gn = block_n + r;
            uint64_t pk = 0ull;
            if (gn < N) {
                uint32_t qw = q_u32[static_cast<size_t>(gn) * (K >> 3) + col_u32];
                float ms = dev_fp8_to_f32(ms_base[static_cast<size_t>(gn) * (K >> 5) + col_ms]) * kBScale;
                float2 f0 = __half22float2(lut[(qw      ) & 0xFFu]);
                float2 f1 = __half22float2(lut[(qw >>  8) & 0xFFu]);
                float2 f2 = __half22float2(lut[(qw >> 16) & 0xFFu]);
                float2 f3 = __half22float2(lut[(qw >> 24) & 0xFFu]);
                pk = pack8_f32_to_fp8_u64(f0.x * ms, f0.y * ms, f1.x * ms, f1.y * ms,
                                          f2.x * ms, f2.y * ms, f3.x * ms, f3.y * ms);
            }
            *reinterpret_cast<uint64_t*>(&sB[r][tc]) = pk;
        }
        __syncthreads();

        // 3. Execute 8 K-substeps of 16 via 2x2 native gfx1201 FP8 WMMA!
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            i32x2_t a_frag[2], b_frag[2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                uint64_t v = *reinterpret_cast<const uint64_t*>(&sA[warp_m * 32 + im * 16 + lane_row][k_off]);
                a_frag[im][0] = static_cast<int32_t>(v);
                a_frag[im][1] = static_cast<int32_t>(v >> 32);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                uint64_t v = *reinterpret_cast<const uint64_t*>(&sB[warp_n * 32 + in * 16 + lane_row][k_off]);
                b_frag[in][0] = static_cast<int32_t>(v);
                b_frag[in][1] = static_cast<int32_t>(v >> 32);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
#if defined(__gfx1201__) || defined(__GFX12__)
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        a_frag[im], b_frag[in], acc[im][in]);
#endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int gm_base = block_m + warp_m * 32 + im * 16;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
            if (gn < N) {
                const float super_scale = row_scales[gn] * kInvBScale;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float val = acc[im][in][i] * super_scale;
                        if (epilogue_silu_scale > 0.0f) {
                            float s = val * epilogue_silu_scale;
                            val = s / (1.0f + __expf(-s));
                        }
                        if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                        else            Y[static_cast<size_t>(gm) * N + gn]  = val;
                    }
                }
            }
        }
    }
}

// Fast LDS-Weight-Cached Small-N BF16 Prefill GEMM (N <= 16: hc.inject N=4, gdn_a/b N=16, shared_e_gate N=1!)
// Caches W_bf16[N, 128] ONCE in 4KB LDS across 32 tokens/block -> 32x W reuse AND 1x X read!
template <int MAX_N>
__global__ __launch_bounds__(256)
void bf16_gemm_smalln_lds_tpl(const float* __restrict__ X,
                              const uint16_t* __restrict__ W_bf16,
                              float* __restrict__ Y,
                              int M, int N, int K, bool accumulate) {
    __shared__ uint16_t sW[MAX_N][128]; // 1..4 KB LDS!
    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int m0 = blockIdx.x * 32 + wid * 4;

    float acc[4][MAX_N];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (int n = 0; n < MAX_N; ++n)
            acc[t][n] = 0.0f;

    const int n_eff = (N < MAX_N) ? N : MAX_N;
    for (int bk = 0; bk < K; bk += 128) {
        const int tot_u64 = n_eff * 32;
        for (int i = tid; i < tot_u64; i += 256) {
            int rn = i >> 5;
            int c4 = (i & 31) << 2;
            *reinterpret_cast<uint64_t*>(&sW[rn][c4]) =
                *reinterpret_cast<const uint64_t*>(W_bf16 + static_cast<size_t>(rn) * K + bk + c4);
        }
        __syncthreads();

        const int kl = lane << 2;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int gm = m0 + t;
            if (gm < M) {
                float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(gm) * K + bk + kl);
                #pragma unroll
                for (int n = 0; n < MAX_N; ++n) {
                    if (n < N) {
                        uint64_t w4 = *reinterpret_cast<const uint64_t*>(&sW[n][kl]);
                        float w0 = __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(w4      )) << 16);
                        float w1 = __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(w4 >> 16)) << 16);
                        float w2 = __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(w4 >> 32)) << 16);
                        float w3 = __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(w4 >> 48)) << 16);
                        acc[t][n] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t][n]))));
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int gm = m0 + t;
        if (gm < M) {
            #pragma unroll
            for (int n = 0; n < MAX_N; ++n) {
                if (n < N) {
                    float v = acc[t][n];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
                    if (lane == 0) {
                        if (accumulate) Y[static_cast<size_t>(gm) * N + n] += v;
                        else            Y[static_cast<size_t>(gm) * N + n]  = v;
                    }
                }
            }
        }
    }
}

// Inline Wave32 Rademacher + FWHT-128 for fused HC-Up WMMA prefill
__device__ __forceinline__ float4 wmma_wave32_fwht128(float4 xv, int lane, uint32_t seed) {
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t lb = lane << 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lb + i);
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
    constexpr float kInv = 0.08838834764831845f;
    return make_float4(v[0] * kInv, v[1] * kInv, v[2] * kInv, v[3] * kInv);
}

// Phase 3 Rocket: Fused Prefill HC-Up FP16 WMMA + Inline FWHT-128 + Sigmoid-Mix!
// Exact FP16 WMMA (BM=32, BN=128, 29 KB LDS -> 2x occupancy, ds_read_b128, ZERO FP8 clipping!)
// Eliminates 81 x 67MB d_hc_up VRAM writes + 81 x 67MB reads + 81 hc_mix_epilogue + 81 fwht128 launches!
template <Codec UP_CODEC>
__global__ __launch_bounds__(256)
void hc_up_and_mix_wmma_kernel(const float* __restrict__ down_in,
                               const float* __restrict__ hyper_normed,
                               const void* __restrict__ up_payload, uint32_t up_fwht_seed,
                               const float* __restrict__ inject_logits,
                               float* __restrict__ mixed_out,
                               float* __restrict__ inject_weights,
                               int M, int hidden_size,
                               bool hyper_is_fp16 = false, bool inject_is_part = false) {
    constexpr int BM = 32;
    constexpr int BN = 128; // 32 hidden channels x 4 HC branches!
    constexpr int K_DOWN = 256;

    __shared__ _Float16 sA_f16[BM][264]; // 16.9 KB, 16B-aligned ds_read_b128!
    __shared__ _Float16 sB_f16[BN][40];  // 10.2 KB, 16B-aligned ds_read_b128!
    __shared__ uint64_t s_lut[256];      // 2.0 KB -> 29.1 KB total (2 blocks/CU!)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int N_up = 4 * hidden_size;

    if constexpr (UP_CODEC == Codec::ROQ_L4_NF4) {
        reinterpret_cast<__half2*>(s_lut)[tid] =
            __halves2half2(__float2half(kRoqNF4Levels[tid & 15]),
                           __float2half(kRoqNF4Levels[(tid >> 4) & 15]));
    } else if constexpr (UP_CODEC == Codec::ROQ_L4_INT) {
        int v0 = static_cast<int32_t>((tid & 15) << 28) >> 28;
        int v1 = static_cast<int32_t>(((tid >> 4) & 15) << 28) >> 28;
        reinterpret_cast<__half2*>(s_lut)[tid] =
            __halves2half2(__float2half(static_cast<float>(v0)),
                           __float2half(static_cast<float>(v1)));
    } else {
        __half h = __float2half(dev_fp8_to_f32(static_cast<uint8_t>(tid)));
        uint16_t bits; memcpy(&bits, &h, 2);
        reinterpret_cast<uint16_t*>(s_lut)[tid] = bits;
    }

    // Load & inline-FWHT-128 BM=32 rows x 2 blocks of 128 = 64 wave-blocks (8 iters/warp)
    for (int wb = wid; wb < 64; wb += 8) {
        const int r = wb >> 1;
        const int b = wb & 1;
        const int col = (b << 7) + (lane << 2);
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (block_m + r < M) {
            xv = *reinterpret_cast<const float4*>(down_in + static_cast<size_t>(block_m + r) * K_DOWN + col);
            if (up_fwht_seed != 0) xv = wmma_wave32_fwht128(xv, lane, up_fwht_seed);
        }
        sA_f16[r][col + 0] = static_cast<_Float16>(xv.x);
        sA_f16[r][col + 1] = static_cast<_Float16>(xv.y);
        sA_f16[r][col + 2] = static_cast<_Float16>(xv.z);
        sA_f16[r][col + 3] = static_cast<_Float16>(xv.w);
    }
    if (inject_logits && inject_weights && blockIdx.x == 0 && tid < BM * 4) {
        int r = tid >> 2;
        int c = tid & 3;
        if (block_m + r < M) {
            float l;
            if (inject_is_part) {
                const float* p = inject_logits + static_cast<size_t>(block_m + r) * 16 + c * 4;
                l = (p[0] + p[1] + p[2] + p[3]) * 0.25f;
            } else {
                l = inject_logits[(block_m + r) * 4 + c] * 0.25f;
            }
            inject_weights[(block_m + r) * 4 + c] = 2.0f / (1.0f + __expf(-l));
        }
    }
    __syncthreads();

    const int warp_m = wid >> 2; // 0..1 -> 16 rows each
    const int warp_n = wid & 3;  // 0..3 -> 32 cols each (2 WMMA N-tiles)
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    const size_t rs_bytes = row_scales_padded_bytes(N_up, UP_CODEC);
    const float* row_scales = static_cast<const float*>(up_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(up_payload) + rs_bytes;

    fp32x8_t acc[2];
    acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int bk = 0; bk < K_DOWN; bk += 32) {
        const int r0 = tid >> 2;       // 0..63
        const int c  = (tid & 3) << 3; // 0, 8, 16, 24
        #pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int r = r0 + hn * 64;
            const int gn = block_n + r;
            if (gn < N_up) {
                if constexpr (UP_CODEC == Codec::ROQ_L4_NF4 || UP_CODEC == Codec::ROQ_L4_INT) {
                    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk_base);
                    const uint8_t* ms_base = blk_base + static_cast<size_t>(N_up) * (K_DOWN >> 1);
                    uint32_t qw = q_u32[static_cast<size_t>(gn) * (K_DOWN >> 3) + ((bk + c) >> 3)];
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(ms_base[static_cast<size_t>(gn) * (K_DOWN >> 5) + (bk >> 5)])));
                    const __half2* lut = reinterpret_cast<const __half2*>(s_lut);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB_f16[r][c]);
                    dst2[0] = __hmul2(lut[(qw      ) & 0xFFu], ms2);
                    dst2[1] = __hmul2(lut[(qw >>  8) & 0xFFu], ms2);
                    dst2[2] = __hmul2(lut[(qw >> 16) & 0xFFu], ms2);
                    dst2[3] = __hmul2(lut[(qw >> 24) & 0xFFu], ms2);
                } else {
                    const uint8_t* ms_base = blk_base + static_cast<size_t>(N_up) * K_DOWN;
                    uint64_t q8 = *reinterpret_cast<const uint64_t*>(blk_base + static_cast<size_t>(gn) * K_DOWN + bk + c);
                    const __half2 ms2 = __half2half2(__float2half(dev_fp8_to_f32(ms_base[static_cast<size_t>(gn) * (K_DOWN >> 5) + (bk >> 5)])));
                    const uint16_t* fp8_lut = reinterpret_cast<const uint16_t*>(s_lut);
                    __half2* dst2 = reinterpret_cast<__half2*>(&sB_f16[r][c]);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t b2 = static_cast<uint32_t>((q8 >> (p * 16)) & 0xFFFFu);
                        uint32_t h2u = static_cast<uint32_t>(fp8_lut[b2 & 0xFFu]) | (static_cast<uint32_t>(fp8_lut[b2 >> 8]) << 16);
                        __half2 h2; memcpy(&h2, &h2u, 4);
                        dst2[p] = __hmul2(h2, ms2);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sB_f16[r][c + i] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            fp16x8_t af, bf;
            uint4 va = *reinterpret_cast<const uint4*>(&sA_f16[warp_m * 16 + lane_row][bk + k_off]);
            memcpy(&af, &va, 16);
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                uint4 vb = *reinterpret_cast<const uint4*>(&sB_f16[warp_n * 32 + in * 16 + lane_row][k_off]);
                memcpy(&bf, &vb, 16);
#if defined(__gfx1201__) || defined(__GFX12__)
                acc[in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc[in]);
#endif
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int gn = block_n + warp_n * 32 + in * 16 + lane_row;
        const int d  = gn >> 2;
        const int c  = gn & 3;
        const float ss = (gn < N_up) ? row_scales[gn] : 0.0f;
        const int gm_base = block_m + warp_m * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = gm_base + lane_half * 8 + i;
            float term = 0.0f;
            if (gm < M && gn < N_up) {
                float logit = acc[in][i] * ss;
                float w = 1.0f / (1.0f + __expf(-logit));
                const size_t h_off = static_cast<size_t>(gm) * N_up + static_cast<size_t>(c) * hidden_size + d;
                float hv = hyper_is_fp16 ? __half2float(reinterpret_cast<const __half*>(hyper_normed)[h_off])
                                         : hyper_normed[h_off];
                term = w * hv;
            }
            term += __shfl_xor(term, 1, 32);
            term += __shfl_xor(term, 2, 32);
            if (c == 0 && gm < M && d < hidden_size) {
                mixed_out[static_cast<size_t>(gm) * hidden_size + d] = term * 0.25f;
            }
        }
    }
}

void launch_hc_up_and_mix_wmma(const float* down_in, const float* hyper_normed,
                               const void* up_payload, Codec up_codec, uint32_t up_fwht_seed,
                               const float* inject_logits, float* mixed_out, float* inject_weights,
                               int M, int /*hc_count*/, int hidden_size, int /*K_down*/,
                               hipStream_t stream, bool /*is_soa*/,
                               bool hyper_is_fp16, bool inject_is_part) {
    dim3 grid((4 * hidden_size + 127) / 128, (M + 31) / 32);
    if (up_codec == Codec::ROQ_L4_NF4) {
        hipLaunchKernelGGL(hc_up_and_mix_wmma_kernel<Codec::ROQ_L4_NF4>, grid, dim3(256), 0, stream,
                           down_in, hyper_normed, up_payload, up_fwht_seed,
                           inject_logits, mixed_out, inject_weights, M, hidden_size, hyper_is_fp16, inject_is_part);
    } else if (up_codec == Codec::ROQ_L4_INT) {
        hipLaunchKernelGGL(hc_up_and_mix_wmma_kernel<Codec::ROQ_L4_INT>, grid, dim3(256), 0, stream,
                           down_in, hyper_normed, up_payload, up_fwht_seed,
                           inject_logits, mixed_out, inject_weights, M, hidden_size, hyper_is_fp16, inject_is_part);
    } else {
        hipLaunchKernelGGL(hc_up_and_mix_wmma_kernel<Codec::ROQ_FP8M>, grid, dim3(256), 0, stream,
                           down_in, hyper_normed, up_payload, up_fwht_seed,
                           inject_logits, mixed_out, inject_weights, M, hidden_size, hyper_is_fp16, inject_is_part);
    }
}

// ============================================================================
// Phase 5: Native Zero-Dequant 383-TFLOPS FP8 WMMA for ROQ_FP8M (ALL Architectures!)
//   - Raw ROQ_FP8M weights are ALREADY FP8 E4M3FN -> 0 weight-dequant ALU!
//   - Dynamic per-row per-32-K activation scaling prevents FP8 overflow & underflow!
//   - BK=32 matches ROQ_FP8M's exact 32-element microscale group -> exact FP32 scaled accumulate!
//   - Covers BM=16 (short prompts / B=7..16), BM=64 (medium), and BM=128 (long prefill)!
// ============================================================================
template <bool IS_SOA, int BM_V>
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8m_native_kernel(const float* __restrict__ X,
                                      const void* __restrict__ w_payload,
                                      float* __restrict__ Y,
                                      int M, int N, int K, bool accumulate,
                                      bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f) {
    constexpr int BM = BM_V;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int M_TILES = BM / 64; // 1 for BM=64, 2 for BM=128

    __shared__ uint8_t sA[BM][40]; // 2.5 KB (BM=64) or 5.1 KB (BM=128)
    __shared__ uint8_t sB[BN][40]; // 5.1 KB
    __shared__ float   s_xs[BM];   // 0.25-0.5 KB dynamic A scales for current BK=32 tile
    __shared__ float   s_ms[BN];   // 0.5 KB B microscales for current BK=32 tile

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> M_TILES*16 rows each
    const int warp_n = wid & 1;  // 0..1 -> 64 cols each (4 WMMA N-tiles)
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int num_blocks_k = K >> 7;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;
    const uint8_t* ms_soa_base = blk_base + static_cast<size_t>(N) * K;

    fp32x8_t acc[M_TILES][4];
    #pragma unroll
    for (int im = 0; im < M_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int r0 = tid >> 2;        // 0..63
    const int c  = (tid & 3) << 3;  // 0, 8, 16, 24

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Load A [BM, 32] -> dynamic 4-lane row amax -> FP8 into sA + scale into s_xs
        #pragma unroll
        for (int half_m = 0; half_m < M_TILES; ++half_m) {
            const int r = r0 + half_m * 64;
            float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (block_m + r < M && bk + c < K) {
                if (x_is_fp16) {
                    const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(block_m + r) * K + bk + c;
                    uint4 v = *reinterpret_cast<const uint4*>(xh);
                    __half2 h0, h1, h2, h3;
                    memcpy(&h0, &v.x, 4); memcpy(&h1, &v.y, 4);
                    memcpy(&h2, &v.z, 4); memcpy(&h3, &v.w, 4);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
                    f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
                } else {
                    const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    f[0] = x0.x; f[1] = x0.y; f[2] = x0.z; f[3] = x0.w;
                    f[4] = x1.x; f[5] = x1.y; f[6] = x1.z; f[7] = x1.w;
                }
            }
            float am = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                             fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            float xs = (am > 1e-12f) ? (am * (1.0f / 448.0f)) : 1.0f;
            float inv_xs = (am > 1e-12f) ? (448.0f / am) : 0.0f;
            if ((tid & 3) == 0) s_xs[r] = xs;
            uint64_t pk = pack8_f32_to_fp8_u64(f[0] * inv_xs, f[1] * inv_xs, f[2] * inv_xs, f[3] * inv_xs,
                                               f[4] * inv_xs, f[5] * inv_xs, f[6] * inv_xs, f[7] * inv_xs);
            *reinterpret_cast<uint64_t*>(&sA[r][c]) = pk;
        }

        // 2. Direct copy raw FP8 B [128, 32] into sB + microscales into s_ms (ZERO dequant ALU!)
        {
            const int blk_idx = bk >> 7;
            const int g = (bk >> 5) & 3;
            const int g_soa = bk >> 5;
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const int r = r0 + half_n * 64;
                const int gn = block_n + r;
                uint64_t pk = 0ull;
                if (gn < N && bk + c < K) {
                    if constexpr (IS_SOA) {
                        pk = *reinterpret_cast<const uint64_t*>(blk_base + static_cast<size_t>(gn) * K + bk + c);
                        if ((tid & 3) == 0) s_ms[r] = dev_fp8_to_f32(ms_soa_base[static_cast<size_t>(gn) * (K >> 5) + g_soa]);
                    } else {
                        const BlockFP8M* blk = reinterpret_cast<const BlockFP8M*>(blk_base) +
                                               static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        pk = *reinterpret_cast<const uint64_t*>(blk->q + (g * 32) + c);
                        if ((tid & 3) == 0) s_ms[r] = dev_fp8_to_f32(blk->micro_scales[g]);
                    }
                } else if ((tid & 3) == 0) {
                    s_ms[r] = 0.0f;
                }
                *reinterpret_cast<uint64_t*>(&sB[r][c]) = pk;
            }
        }
        __syncthreads();

        // 3. Native gfx1201 FP8 WMMA (2 K-substeps of 16) + exact per-32-K scaled accumulate!
        i32x2_t a_frag[M_TILES][2];
        i32x2_t b_frag[4][2];
        float   xsc[M_TILES][8];
        float   wms[4];
        #pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int mr_base = warp_m * (M_TILES * 16) + im * 16;
            uint64_t v0 = *reinterpret_cast<const uint64_t*>(&sA[mr_base + lane_row][lane_half * 8]);
            uint64_t v1 = *reinterpret_cast<const uint64_t*>(&sA[mr_base + lane_row][16 + lane_half * 8]);
            a_frag[im][0] = {static_cast<int32_t>(v0), static_cast<int32_t>(v0 >> 32)};
            a_frag[im][1] = {static_cast<int32_t>(v1), static_cast<int32_t>(v1 >> 32)};
            #pragma unroll
            for (int i = 0; i < 8; ++i) xsc[im][i] = s_xs[mr_base + lane_half * 8 + i];
        }
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int nr = warp_n * 64 + in * 16 + lane_row;
            uint64_t v0 = *reinterpret_cast<const uint64_t*>(&sB[nr][lane_half * 8]);
            uint64_t v1 = *reinterpret_cast<const uint64_t*>(&sB[nr][16 + lane_half * 8]);
            b_frag[in][0] = {static_cast<int32_t>(v0), static_cast<int32_t>(v0 >> 32)};
            b_frag[in][1] = {static_cast<int32_t>(v1), static_cast<int32_t>(v1 >> 32)};
            wms[in] = s_ms[nr];
        }
        #pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                fp32x8_t t_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1201__) || defined(__GFX12__)
                t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag[im][0], b_frag[in][0], t_acc);
                t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag[im][1], b_frag[in][1], t_acc);
#endif
                const float wm = wms[in];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[im][in][i] = fmaf(t_acc[i], wm * xsc[im][i], acc[im][in][i]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
        const int gm_base = block_m + warp_m * (M_TILES * 16) + im * 16;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int gn = block_n + warp_n * 64 + in * 16 + lane_row;
            if (gn < N) {
                const float super_scale = row_scales[gn];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float val = acc[im][in][i] * super_scale;
                        if (epilogue_silu_scale > 0.0f) {
                            float s = val * epilogue_silu_scale;
                            val = s / (1.0f + __expf(-s));
                        }
                        if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                        else            Y[static_cast<size_t>(gm) * N + gn]  = val;
                    }
                }
            }
        }
    }
}

template <bool IS_SOA>
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8m_native_bm16_kernel(const float* __restrict__ X,
                                           const void* __restrict__ w_payload,
                                           float* __restrict__ Y,
                                           int M, int N, int K, bool accumulate,
                                           bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f) {
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 32;

    __shared__ uint8_t sA[BM][40]; // 0.64 KB
    __shared__ uint8_t sB[BN][40]; // 5.12 KB
    __shared__ float   s_xs[BM];   // 64 B
    __shared__ float   s_ms[BN];   // 512 B -> 6.3 KB total (8 WGs/CU = 100% occupancy!)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int num_blocks_k = K >> 7;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;
    const uint8_t* ms_soa_base = blk_base + static_cast<size_t>(N) * K;

    fp32x8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int bk = 0; bk < K; bk += BK) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int c = (tid & 3) << 3;
            float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (block_m + r < M && bk + c < K) {
                if (x_is_fp16) {
                    const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(block_m + r) * K + bk + c;
                    uint4 v = *reinterpret_cast<const uint4*>(xh);
                    __half2 h0, h1, h2, h3;
                    memcpy(&h0, &v.x, 4); memcpy(&h1, &v.y, 4);
                    memcpy(&h2, &v.z, 4); memcpy(&h3, &v.w, 4);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                    float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
                    f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
                } else {
                    const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    f[0] = x0.x; f[1] = x0.y; f[2] = x0.z; f[3] = x0.w;
                    f[4] = x1.x; f[5] = x1.y; f[6] = x1.z; f[7] = x1.w;
                }
            }
            float am = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                             fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            float xs = (am > 1e-12f) ? (am * (1.0f / 448.0f)) : 1.0f;
            float inv_xs = (am > 1e-12f) ? (448.0f / am) : 0.0f;
            if ((tid & 3) == 0) s_xs[r] = xs;
            *reinterpret_cast<uint64_t*>(&sA[r][c]) = pack8_f32_to_fp8_u64(
                f[0] * inv_xs, f[1] * inv_xs, f[2] * inv_xs, f[3] * inv_xs,
                f[4] * inv_xs, f[5] * inv_xs, f[6] * inv_xs, f[7] * inv_xs);
        }

        {
            const int r0 = tid >> 2;
            const int c  = (tid & 3) << 3;
            const int blk_idx = bk >> 7;
            const int g = (bk >> 5) & 3;
            const int g_soa = bk >> 5;
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const int r = r0 + half_n * 64;
                const int gn = block_n + r;
                uint64_t pk = 0ull;
                if (gn < N && bk + c < K) {
                    if constexpr (IS_SOA) {
                        pk = *reinterpret_cast<const uint64_t*>(blk_base + static_cast<size_t>(gn) * K + bk + c);
                        if ((tid & 3) == 0) s_ms[r] = dev_fp8_to_f32(ms_soa_base[static_cast<size_t>(gn) * (K >> 5) + g_soa]);
                    } else {
                        const BlockFP8M* blk = reinterpret_cast<const BlockFP8M*>(blk_base) +
                                               static_cast<size_t>(gn) * num_blocks_k + blk_idx;
                        pk = *reinterpret_cast<const uint64_t*>(blk->q + (g * 32) + c);
                        if ((tid & 3) == 0) s_ms[r] = dev_fp8_to_f32(blk->micro_scales[g]);
                    }
                } else if ((tid & 3) == 0) {
                    s_ms[r] = 0.0f;
                }
                *reinterpret_cast<uint64_t*>(&sB[r][c]) = pk;
            }
        }
        __syncthreads();

        fp32x8_t t_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + lane_half * 8;
            uint64_t va = *reinterpret_cast<const uint64_t*>(&sA[lane_row][k_off]);
            uint64_t vb = *reinterpret_cast<const uint64_t*>(&sB[wid * 16 + lane_row][k_off]);
            i32x2_t af = {static_cast<int32_t>(va), static_cast<int32_t>(va >> 32)};
            i32x2_t bf = {static_cast<int32_t>(vb), static_cast<int32_t>(vb >> 32)};
#if defined(__gfx1201__) || defined(__GFX12__)
            t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, bf, t_acc);
#else
            (void)af; (void)bf;
#endif
        }
        const float wm = s_ms[wid * 16 + lane_row];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(t_acc[i], wm * s_xs[lane_half * 8 + i], acc[i]);
        }
        __syncthreads();
    }

    const int gn = block_n + wid * 16 + lane_row;
    if (gn < N) {
        const float super_scale = row_scales[gn];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = block_m + lane_half * 8 + i;
            if (gm < M) {
                float val = acc[i] * super_scale;
                if (epilogue_silu_scale > 0.0f) {
                    float s = val * epilogue_silu_scale;
                    val = s / (1.0f + __expf(-s));
                }
                if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                else            Y[static_cast<size_t>(gm) * N + gn]  = val;
            }
        }
    }
}

// 100%-Cacheline-Coalesced BK=64 Native FP8 WMMA for ROQ_FP8M SoA (BM=128, BN=128, BK=64)
// - 4 consecutive threads read 64B (1 EXACT GDDR6 L2 cacheline!) via uint4 -> 2x better B coalescing!
// - BN=128 gives 2x higher A-reuse (half X traffic & FP8 quant work vs BN=64) + 21.0 KB LDS (2 WGs/CU!)
// - Zero-spill (#pragma nounroll on pass & g loops, streaming im/in fragments -> scr=0!)
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8m_bk64_soa_kernel(const float* __restrict__ X,
                                        const void* __restrict__ w_payload,
                                        float* __restrict__ Y,
                                        int M, int N, int K, bool accumulate,
                                        bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;

    __shared__ alignas(16) uint8_t sA[BM][BK + 8];  //  9.22 KB (72B stride: 8B-aligned!)
    __shared__ alignas(16) uint8_t sB[BN][BK + 16]; // 10.24 KB (80B stride: 16B-aligned for uint4!)
    __shared__ float s_xs[BM][2];                   //  1.02 KB
    __shared__ float s_ms[BN][2];                   //  1.02 KB -> 21.5 KB total (2 WGs/CU = 16 waves/CU!)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> 32 M-rows/warp (2 tiles)
    const int warp_n = wid & 1;  // 0..1 -> 64 N-cols/warp (4 tiles)
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;
    const uint8_t* ms_soa_base = blk_base + static_cast<size_t>(N) * K;
    const int ms_stride = K >> 5;

    fp32x8_t acc[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int grp_base = tid >> 2;        // 0..63
    const int sub_lane = tid & 3;         // 0..3
    const int br0      = tid >> 2;        // 0..63
    const int bc16     = (tid & 3) << 4;  // 0, 16, 32, 48

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Load & per-32-K scale A[128, 64] -> sA (4 passes x 64 groups = 256 groups of 32; nounroll -> 0 spill!)
        #pragma nounroll
        for (int pass = 0; pass < 4; ++pass) {
            const int gidx = pass * 64 + grp_base;
            const int r = gidx >> 1; // 0..127
            const int g = gidx & 1;  // 0..1
            const int c = (g << 5) + (sub_lane << 3);
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
            if (block_m + r < M && bk + c < K) {
                if (x_is_fp16) {
                    const __half* xh = reinterpret_cast<const __half*>(X) + static_cast<size_t>(block_m + r) * K + bk + c;
                    uint4 v = *reinterpret_cast<const uint4*>(xh);
                    __half2 h0, h1, h2, h3;
                    memcpy(&h0, &v.x, 4); memcpy(&h1, &v.y, 4);
                    memcpy(&h2, &v.z, 4); memcpy(&h3, &v.w, 4);
                    float2 p0 = __half22float2(h0), p1 = __half22float2(h1);
                    float2 p2 = __half22float2(h2), p3 = __half22float2(h3);
                    f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
                    f4 = p2.x; f5 = p2.y; f6 = p3.x; f7 = p3.y;
                } else {
                    const float* xp = X + static_cast<size_t>(block_m + r) * K + bk + c;
                    float4 x0 = *reinterpret_cast<const float4*>(xp);
                    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    f0 = x0.x; f1 = x0.y; f2 = x0.z; f3 = x0.w;
                    f4 = x1.x; f5 = x1.y; f6 = x1.z; f7 = x1.w;
                }
            }
            float am = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                             fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            float xs = (am > 1e-12f) ? (am * (1.0f / 448.0f)) : 1.0f;
            float inv_xs = (am > 1e-12f) ? (448.0f / am) : 0.0f;
            if (sub_lane == 0) s_xs[r][g] = xs;
            *reinterpret_cast<uint64_t*>(&sA[r][c]) = pack8_f32_to_fp8_u64(
                f0 * inv_xs, f1 * inv_xs, f2 * inv_xs, f3 * inv_xs,
                f4 * inv_xs, f5 * inv_xs, f6 * inv_xs, f7 * inv_xs);
        }

        // 2. 100%-cacheline-coalesced uint4 load of sB[128, 64] (4 threads = 64B = 1 GDDR6 cacheline!)
        const int g_base = bk >> 5;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = br0 + p * 64;
            const int gn = block_n + r;
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (gn < N && bk + bc16 < K) {
                qv = *reinterpret_cast<const uint4*>(blk_base + static_cast<size_t>(gn) * K + bk + bc16);
                if (sub_lane == 0) {
                    const uint8_t* mp = ms_soa_base + static_cast<size_t>(gn) * ms_stride + g_base;
                    s_ms[r][0] = dev_fp8_to_f32(mp[0]);
                    s_ms[r][1] = dev_fp8_to_f32(mp[1]);
                }
            } else if (sub_lane == 0) {
                s_ms[r][0] = 0.0f;
                s_ms[r][1] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sB[r][bc16]) = qv;
        }
        __syncthreads();

        // 3. 2 K-groups of 32 (32 FP8 WMMAs per warp per single barrier; streaming im/in -> ZERO VGPR spill!)
        #pragma nounroll
        for (int g = 0; g < 2; ++g) {
            const int goff = g << 5;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mr_base = warp_m * 32 + im * 16;
                uint64_t va0 = *reinterpret_cast<const uint64_t*>(&sA[mr_base + lane_row][goff + lane_half * 8]);
                uint64_t va1 = *reinterpret_cast<const uint64_t*>(&sA[mr_base + lane_row][goff + 16 + lane_half * 8]);
                i32x2_t af0 = {static_cast<int32_t>(va0), static_cast<int32_t>(va0 >> 32)};
                i32x2_t af1 = {static_cast<int32_t>(va1), static_cast<int32_t>(va1 >> 32)};
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int nr = warp_n * 64 + in * 16 + lane_row;
                    uint64_t vb0 = *reinterpret_cast<const uint64_t*>(&sB[nr][goff + lane_half * 8]);
                    uint64_t vb1 = *reinterpret_cast<const uint64_t*>(&sB[nr][goff + 16 + lane_half * 8]);
                    i32x2_t bf0 = {static_cast<int32_t>(vb0), static_cast<int32_t>(vb0 >> 32)};
                    i32x2_t bf1 = {static_cast<int32_t>(vb1), static_cast<int32_t>(vb1 >> 32)};
                    fp32x8_t t_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1201__) || defined(__GFX12__)
                    t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, bf0, t_acc);
                    t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, bf1, t_acc);
#else
                    (void)af0; (void)af1; (void)bf0; (void)bf1;
#endif
                    const float wm = s_ms[nr][g];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[im][in][i] = fmaf(t_acc[i], wm * s_xs[mr_base + lane_half * 8 + i][g], acc[im][in][i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int gm_base = block_m + warp_m * 32 + im * 16;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int gn = block_n + warp_n * 64 + in * 16 + lane_row;
            if (gn < N) {
                const float super_scale = row_scales[gn];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float val = acc[im][in][i] * super_scale;
                        if (epilogue_silu_scale > 0.0f) {
                            float s = val * epilogue_silu_scale;
                            val = s / (1.0f + __expf(-s));
                        }
                        if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                        else            Y[static_cast<size_t>(gm) * N + gn]  = val;
                    }
                }
            }
        }
    }
}

// Zero-Quant Pre-FP8 BK=64 Native FP8 WMMA for ROQ_FP8M SoA (BM=128, BN=128, BK=64)
// - Reads pre-quantized FP8 X_fp8 + per-32 X_scales via 100%-coalesced 64B uint4 loads (4x less A traffic!)
// - ZERO FP32->FP8 divisions/packs inside K-loop + hoisted xs[8] per im (4x fewer LDS scale reads!)
// - 22.5 KB LDS (2 WGs/CU = 16 waves/CU!), ZERO VGPR register spills!
__global__ __launch_bounds__(256)
void roq_gemm_wmma_fp8m_bk64_fp8in_soa_kernel(const uint8_t* __restrict__ X_fp8,
                                              const float* __restrict__ X_scales,
                                              const void* __restrict__ w_payload,
                                              float* __restrict__ Y,
                                              int M, int N, int K, bool accumulate,
                                              float epilogue_silu_scale = 0.0f) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;

    __shared__ alignas(16) uint8_t sA[BM][BK + 16]; // 10.24 KB (80B stride: 16B-aligned for uint4!)
    __shared__ alignas(16) uint8_t sB[BN][BK + 16]; // 10.24 KB
    __shared__ float s_xs[BM][2];                   //  1.02 KB
    __shared__ float s_ms[BN][2];                   //  1.02 KB -> 22.5 KB total (2 WGs/CU = 16 waves/CU!)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid >> 1; // 0..3 -> 32 M-rows/warp (2 tiles)
    const int warp_n = wid & 1;  // 0..1 -> 64 N-cols/warp (4 tiles)
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;

    const size_t rs_bytes = row_scales_padded_bytes(N, Codec::ROQ_FP8M);
    const float* row_scales = static_cast<const float*>(w_payload);
    const uint8_t* blk_base = static_cast<const uint8_t*>(w_payload) + rs_bytes;
    const uint8_t* ms_soa_base = blk_base + static_cast<size_t>(N) * K;
    const int ms_stride = K >> 5;

    fp32x8_t acc[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int r0   = tid >> 2;        // 0..63
    const int sub  = tid & 3;         // 0..3
    const int bc16 = sub << 4;        // 0, 16, 32, 48

    for (int bk = 0; bk < K; bk += BK) {
        const int g_base = bk >> 5;

        // 1. 100%-coalesced uint4 load of sA[128, 64] + per-32 scales (2 passes, ZERO FP32->FP8 math!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0 + p * 64;
            const int gm = block_m + r;
            uint4 av = make_uint4(0, 0, 0, 0);
            if (gm < M && bk + bc16 < K) {
                av = *reinterpret_cast<const uint4*>(X_fp8 + static_cast<size_t>(gm) * K + bk + bc16);
                if (sub < 2) {
                    s_xs[r][sub] = X_scales[static_cast<size_t>(gm) * ms_stride + g_base + sub];
                }
            } else if (sub < 2) {
                s_xs[r][sub] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sA[r][bc16]) = av;
        }

        // 2. 100%-coalesced uint4 load of sB[128, 64] + micro-scales
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0 + p * 64;
            const int gn = block_n + r;
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (gn < N && bk + bc16 < K) {
                qv = *reinterpret_cast<const uint4*>(blk_base + static_cast<size_t>(gn) * K + bk + bc16);
                if (sub < 2) {
                    s_ms[r][sub] = dev_fp8_to_f32(ms_soa_base[static_cast<size_t>(gn) * ms_stride + g_base + sub]);
                }
            } else if (sub < 2) {
                s_ms[r][sub] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&sB[r][bc16]) = qv;
        }
        __syncthreads();

        // 3. 2 K-groups of 32 (32 FP8 WMMAs/warp per barrier; hoisted xs[8] per im -> 4x fewer LDS reads!)
        #pragma nounroll
        for (int g = 0; g < 2; ++g) {
            const int goff = g << 5;
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int mr_base = warp_m * 32 + im * 16;
                uint64_t va0 = *reinterpret_cast<const uint64_t*>(&sA[mr_base + lane_row][goff + lane_half * 8]);
                uint64_t va1 = *reinterpret_cast<const uint64_t*>(&sA[mr_base + lane_row][goff + 16 + lane_half * 8]);
                i32x2_t af0 = {static_cast<int32_t>(va0), static_cast<int32_t>(va0 >> 32)};
                i32x2_t af1 = {static_cast<int32_t>(va1), static_cast<int32_t>(va1 >> 32)};
                const int rxs = mr_base + lane_half * 8;
                const float xs0 = s_xs[rxs + 0][g], xs1 = s_xs[rxs + 1][g];
                const float xs2 = s_xs[rxs + 2][g], xs3 = s_xs[rxs + 3][g];
                const float xs4 = s_xs[rxs + 4][g], xs5 = s_xs[rxs + 5][g];
                const float xs6 = s_xs[rxs + 6][g], xs7 = s_xs[rxs + 7][g];
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    const int nr = warp_n * 64 + in * 16 + lane_row;
                    uint64_t vb0 = *reinterpret_cast<const uint64_t*>(&sB[nr][goff + lane_half * 8]);
                    uint64_t vb1 = *reinterpret_cast<const uint64_t*>(&sB[nr][goff + 16 + lane_half * 8]);
                    i32x2_t bf0 = {static_cast<int32_t>(vb0), static_cast<int32_t>(vb0 >> 32)};
                    i32x2_t bf1 = {static_cast<int32_t>(vb1), static_cast<int32_t>(vb1 >> 32)};
                    fp32x8_t t_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__gfx1201__) || defined(__GFX12__)
                    t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, bf0, t_acc);
                    t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, bf1, t_acc);
#else
                    (void)af0; (void)af1; (void)bf0; (void)bf1;
#endif
                    const float wm = s_ms[nr][g];
                    acc[im][in][0] = fmaf(t_acc[0], wm * xs0, acc[im][in][0]);
                    acc[im][in][1] = fmaf(t_acc[1], wm * xs1, acc[im][in][1]);
                    acc[im][in][2] = fmaf(t_acc[2], wm * xs2, acc[im][in][2]);
                    acc[im][in][3] = fmaf(t_acc[3], wm * xs3, acc[im][in][3]);
                    acc[im][in][4] = fmaf(t_acc[4], wm * xs4, acc[im][in][4]);
                    acc[im][in][5] = fmaf(t_acc[5], wm * xs5, acc[im][in][5]);
                    acc[im][in][6] = fmaf(t_acc[6], wm * xs6, acc[im][in][6]);
                    acc[im][in][7] = fmaf(t_acc[7], wm * xs7, acc[im][in][7]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const int gm_base = block_m + warp_m * 32 + im * 16;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            const int gn = block_n + warp_n * 64 + in * 16 + lane_row;
            if (gn < N) {
                const float super_scale = row_scales[gn];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = gm_base + lane_half * 8 + i;
                    if (gm < M) {
                        float val = acc[im][in][i] * super_scale;
                        if (epilogue_silu_scale > 0.0f) {
                            float s = val * epilogue_silu_scale;
                            val = s / (1.0f + __expf(-s));
                        }
                        if (accumulate) Y[static_cast<size_t>(gm) * N + gn] += val;
                        else            Y[static_cast<size_t>(gm) * N + gn]  = val;
                    }
                }
            }
        }
    }
}

void launch_roq_gemm_wmma_fp8in(const uint8_t* x_fp8, const float* x_scales,
                                const void* w_payload, float* y,
                                int M, int N, int K, hipStream_t stream,
                                bool accumulate, float epilogue_silu_scale) {
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    hipLaunchKernelGGL(roq_gemm_wmma_fp8m_bk64_fp8in_soa_kernel, grid, dim3(256), 0, stream,
                       x_fp8, x_scales, w_payload, y, M, N, K, accumulate, epilogue_silu_scale);
}

void launch_roq_gemm_wmma(const float* x, const void* w_payload, float* y,
                          int M, int N, int K, Codec codec,
                          const DeviceCodebooks& cb, hipStream_t stream,
                          bool accumulate, bool is_soa,
                          bool x_is_fp16, float epilogue_silu_scale,
                          uint32_t out_fwht_seed) {
    if (is_ft_codec(codec)) {
        launch_roq_ft_linear(x, w_payload, y, M, N, K, codec, stream,
                             accumulate, 0u, out_fwht_seed, x_is_fp16, epilogue_silu_scale);
        return;
    }
    if (M <= 6 && !x_is_fp16) {
        launch_roq_gemv(x, w_payload, y, M, N, K, codec, cb, stream, accumulate, 0u, epilogue_silu_scale, is_soa, out_fwht_seed);
        return;
    }
    static const bool use_fp8_wmma = (std::getenv("ROQ_NO_FP8_WMMA") == nullptr);
    if (codec == Codec::BF16) {
        if (M >= 16 && N <= 4 && (K & 127) == 0) {
            hipLaunchKernelGGL(bf16_gemm_smalln_lds_tpl<4>, dim3((M + 31) / 32), dim3(256), 0, stream,
                               x, static_cast<const uint16_t*>(w_payload), y, M, N, K, accumulate);
        } else if (M >= 16 && N <= 16 && (K & 127) == 0) {
            hipLaunchKernelGGL(bf16_gemm_smalln_lds_tpl<16>, dim3((M + 31) / 32), dim3(256), 0, stream,
                               x, static_cast<const uint16_t*>(w_payload), y, M, N, K, accumulate);
        } else if (M >= 16 && (K & 31) == 0) {
            const dim3 grid((N + 63) / 64, (M + 63) / 64);
            hipLaunchKernelGGL(bf16_gemm_wmma_f16_kernel, grid, dim3(256), 0, stream,
                               x, static_cast<const uint16_t*>(w_payload), y, M, N, K, accumulate);
        } else {
            launch_roq_gemv(x, w_payload, y, M, N, K, codec, cb, stream, accumulate);
        }
        return;
    }
    if (use_fp8_wmma && codec == Codec::ROQ_FP8M && M >= 7 && N >= 64 && (K & 31) == 0) {
        if (M <= 16 || (M <= 32 && N <= 4096)) {
            const dim3 grid((N + 127) / 128, (M + 15) / 16);
            if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8m_native_bm16_kernel<true>),  grid, dim3(256), 0, stream, x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            else        hipLaunchKernelGGL((roq_gemm_wmma_fp8m_native_bm16_kernel<false>), grid, dim3(256), 0, stream, x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            return;
        }
        if (is_soa && M > 64 && (K & 63) == 0) {
            const dim3 grid((N + 127) / 128, (M + 127) / 128);
            hipLaunchKernelGGL(roq_gemm_wmma_fp8m_bk64_soa_kernel, grid, dim3(256), 0, stream,
                               x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            return;
        }
        const bool use_bm64 = (M <= 64);
        const dim3 grid((N + 127) / 128, use_bm64 ? ((M + 63) / 64) : ((M + 127) / 128));
        if (use_bm64) {
            if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8m_native_kernel<true,  64>), grid, dim3(256), 0, stream, x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            else        hipLaunchKernelGGL((roq_gemm_wmma_fp8m_native_kernel<false, 64>), grid, dim3(256), 0, stream, x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
        } else {
            if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8m_native_kernel<true,  128>), grid, dim3(256), 0, stream, x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            else        hipLaunchKernelGGL((roq_gemm_wmma_fp8m_native_kernel<false, 128>), grid, dim3(256), 0, stream, x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
        }
        return;
    }
    if (use_fp8_wmma && M >= 7 && M <= 16 && N >= 64 && (K & 31) == 0 &&
        (codec == Codec::ROQ_L4_NF4 || codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_L3 || codec == Codec::ROQ_L2)) {
        const dim3 grid((N + 127) / 128, 1);
        const dim3 block(256);
        if (codec == Codec::ROQ_L4_NF4) {
            if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8_bm16_kernel<Codec::ROQ_L4_NF4, true>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            else        hipLaunchKernelGGL((roq_gemm_wmma_fp8_bm16_kernel<Codec::ROQ_L4_NF4, false>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            return;
        } else if (codec == Codec::ROQ_L4_INT) {
            if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8_bm16_kernel<Codec::ROQ_L4_INT, true>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            else        hipLaunchKernelGGL((roq_gemm_wmma_fp8_bm16_kernel<Codec::ROQ_L4_INT, false>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            return;
        } else if (codec == Codec::ROQ_L3) {
            hipLaunchKernelGGL((roq_gemm_wmma_fp8_bm16_kernel<Codec::ROQ_L3, false>), grid, block, 0, stream, x, w_payload, cb.d_cb_4d_pos_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            return;
        } else {
            hipLaunchKernelGGL((roq_gemm_wmma_fp8_bm16_kernel<Codec::ROQ_L2, false>), grid, block, 0, stream, x, w_payload, cb.d_cb_4d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            return;
        }
    }
    if (use_fp8_wmma && M >= 16 && N >= 64 && (K & 31) == 0 && codec != Codec::ROQ_FP8M) {
        // 100%-cacheline-coalesced BK=128 FP8 WMMA for L4 SoA when M > 64 (4x better B coalescing + 4x fewer barriers + 2x occ!)
        if (is_soa && M > 64 && (K & 127) == 0 && (codec == Codec::ROQ_L4_NF4 || codec == Codec::ROQ_L4_INT)) {
            const dim3 grid((N + 63) / 64, (M + 127) / 128);
            if (codec == Codec::ROQ_L4_NF4) {
                hipLaunchKernelGGL((roq_gemm_wmma_fp8_bk128_l4_soa_kernel<Codec::ROQ_L4_NF4>), grid, dim3(256), 0, stream,
                                   x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            } else {
                hipLaunchKernelGGL((roq_gemm_wmma_fp8_bk128_l4_soa_kernel<Codec::ROQ_L4_INT>), grid, dim3(256), 0, stream,
                                   x, w_payload, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
            }
            return;
        }
        // Low-VGPR BM=64 strictly for M <= 64 (zero extra B reads!), BM=128 for M > 64!
        const bool use_bm64 = (M <= 64);
        const dim3 grid((N + 127) / 128, use_bm64 ? ((M + 63) / 64) : ((M + 127) / 128));
        const dim3 block(256);
        auto disp_fp8 = [&](auto bm_tag) {
            constexpr int BM_V = decltype(bm_tag)::value;
            switch (codec) {
                case Codec::ROQ_L4_INT:
                    if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L4_INT, true, BM_V>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    else        hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L4_INT, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_L4_NF4:
                    if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L4_NF4, true, BM_V>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    else        hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L4_NF4, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_L4_VQ:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L4_VQ, false, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_cb_2d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_L3:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L3, false, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_cb_4d_pos_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_L2:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_L2, false, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_cb_4d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT10:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT10,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt10_fp8,  y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT125:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT125, true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt125_fp8, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT15:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT15,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt15_fp8,  y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT175:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT175, true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt175_fp8, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT20:
                    if (cb.use_qt_v2) hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT20, true,  BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt20_fp8,  y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    else              hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT20, false, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_cb_2d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT25:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT25,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt25_fp8,  y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_QT30:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_QT30,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt30_fp8,  y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_NVFP4:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_NVFP4, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                case Codec::ROQ_T158:
                    hipLaunchKernelGGL((roq_gemm_wmma_fp8_kernel<Codec::ROQ_T158, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                    return true;
                default: return false;
            }
        };
        if (use_bm64 ? disp_fp8(std::integral_constant<int, 64>{}) : disp_fp8(std::integral_constant<int, 128>{})) return;
    }
    const bool use_f16_bm64 = (M <= 64);
    const dim3 grid((N + 63) / 64, use_f16_bm64 ? ((M + 63) / 64) : ((M + 127) / 128));
    const dim3 block(256);
    auto disp_f16 = [&](auto bm_tag) {
        constexpr int BM_V = decltype(bm_tag)::value;
        switch (codec) {
            case Codec::ROQ_L4_INT:
                if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L4_INT, true, BM_V>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                else        hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L4_INT, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            case Codec::ROQ_L4_NF4:
                if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L4_NF4, true, BM_V>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                else        hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L4_NF4, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            case Codec::ROQ_L4_VQ:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L4_VQ, false, BM_V>), grid, block, 0, stream,
                                   x, w_payload, cb.d_cb_2d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            case Codec::ROQ_L3:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L3, false, BM_V>), grid, block, 0, stream,
                                   x, w_payload, cb.d_cb_4d_pos_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            case Codec::ROQ_L2:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_L2, false, BM_V>), grid, block, 0, stream,
                                   x, w_payload, cb.d_cb_4d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            case Codec::ROQ_QT10:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT10,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt10_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                break;
            case Codec::ROQ_QT125:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT125, true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt125_0_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, cb.d_qt125_1_v2);
                break;
            case Codec::ROQ_QT15:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT15,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt15_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                break;
            case Codec::ROQ_QT175:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT175, true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt175_0_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, cb.d_qt175_1_v2);
                break;
            case Codec::ROQ_QT20:
                if (cb.use_qt_v2) hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT20, true,  BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt20_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                else              hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT20, false, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_cb_2d_256, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                break;
            case Codec::ROQ_QT25:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT25,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt25_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                break;
            case Codec::ROQ_QT30:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_QT30,  true, BM_V>), grid, block, 0, stream, x, w_payload, cb.d_qt30_v2, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                break;
            case Codec::ROQ_NVFP4:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_NVFP4, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale, nullptr);
                break;
            case Codec::ROQ_T158:
                hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_T158, false, BM_V>), grid, block, 0, stream,
                                   x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            case Codec::ROQ_FP8M:
                if (is_soa) hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_FP8M, true, BM_V>),  grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                else        hipLaunchKernelGGL((roq_gemm_wmma_f16_kernel<Codec::ROQ_FP8M, false, BM_V>), grid, block, 0, stream, x, w_payload, nullptr, y, M, N, K, accumulate, x_is_fp16, epilogue_silu_scale);
                break;
            default:
                throw std::runtime_error("Unsupported codec in launch_roq_gemm_wmma");
        }
    };
    if (use_f16_bm64) disp_f16(std::integral_constant<int, 64>{});
    else              disp_f16(std::integral_constant<int, 128>{});
}

void launch_wmma_fp8_bench(const uint8_t* A_fp8, const uint8_t* B_fp8, float* C,
                           int M, int N, int K, hipStream_t stream) {
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    hipLaunchKernelGGL(wmma_fp8_gemm_kernel, grid, dim3(256), 0, stream, A_fp8, B_fp8, C, M, N, K);
}

void launch_wmma_iu4_bench(const uint32_t* A_iu4, const uint32_t* B_iu4, int32_t* C,
                           int M, int N, int K, hipStream_t stream) {
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    hipLaunchKernelGGL(wmma_iu4_gemm_kernel, grid, dim3(256), 0, stream, A_iu4, B_iu4, C, M, N, K);
}

} // namespace roq
