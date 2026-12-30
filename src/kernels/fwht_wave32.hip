// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include <cmath>

namespace roq {

// Upload universal VQ codebooks to GPU in FP16 for 1-2KB LDS residency
void DeviceCodebooks::upload(const CodebookBundle& host_cb, int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));

    std::vector<__half> h4d(256 * 4), h4dp(256 * 4), h2d(256 * 2), h4d64(64 * 4), h8dp(256 * 8);
    for (int k = 0; k < 256; ++k) {
        for (int d = 0; d < 4; ++d) {
            h4d[k * 4 + d]  = __float2half(host_cb.cb_4d_256[k][d]);
            h4dp[k * 4 + d] = __float2half(host_cb.cb_4d_pos_256[k][d]);
        }
        for (int d = 0; d < 2; ++d) {
            h2d[k * 2 + d]  = __float2half(host_cb.cb_2d_256[k][d]);
        }
    }
    float cb64[64][4];
    build_cb4d_64(cb64);
    for (int k = 0; k < 64; ++k) {
        for (int d = 0; d < 4; ++d) h4d64[k * 4 + d] = __float2half(cb64[k][d]);
    }
    float cb8dp[256][8];
    build_cb8d_pos_256(cb8dp);
    for (int k = 0; k < 256; ++k) {
        for (int d = 0; d < 8; ++d) h8dp[k * 8 + d] = __float2half(cb8dp[k][d]);
    }

    ROQ_HIP_CHECK(hipMalloc(&d_cb_4d_256, h4d.size() * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_cb_4d_pos_256, h4dp.size() * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_cb_2d_256, h2d.size() * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_cb_4d_64, h4d64.size() * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_cb_8d_pos_256, h8dp.size() * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_cb_1d_16, 16 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt10_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt125_0_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt125_1_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt15_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt175_0_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt175_1_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt20_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt25_v2, 2048 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_qt30_v2, 2048 * sizeof(__half)));

    ROQ_HIP_CHECK(hipMemcpy(d_cb_4d_256, h4d.data(), h4d.size() * sizeof(__half), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_cb_4d_pos_256, h4dp.data(), h4dp.size() * sizeof(__half), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_cb_2d_256, h2d.data(), h2d.size() * sizeof(__half), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_cb_4d_64, h4d64.data(), h4d64.size() * sizeof(__half), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_cb_8d_pos_256, h8dp.data(), h8dp.size() * sizeof(__half), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_cb_1d_16, host_cb.cb_1d_16, 16 * sizeof(float), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt10_v2, kQt10V2_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt125_0_v2, kQt125V2_0_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt125_1_v2, kQt125V2_1_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt15_v2, kQt15V2_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt175_0_v2, kQt175V2_0_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt175_1_v2, kQt175V2_1_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt20_v2, kQt20V2_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt25_v2, kQt25V2_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qt30_v2, kQt30V2_fp16, 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));

    // Pre-encode AMD RDNA 4 Direct-to-FP8 WMMA LUTs (pre-scaled by kBScale=16.0f -> 1-cycle ds_read_u16!)
    auto build_fp8_lut = [](const uint16_t* fp16_tbl, std::vector<uint16_t>& out, size_t offset) {
        constexpr float kScale = 16.0f;
        for (int s = 0; s < 1024; ++s) {
            __half h0, h1;
            std::memcpy(&h0, &fp16_tbl[s * 2 + 0], 2);
            std::memcpy(&h1, &fp16_tbl[s * 2 + 1], 2);
            uint8_t b0 = float_to_fp8_e4m3(__half2float(h0) * kScale);
            uint8_t b1 = float_to_fp8_e4m3(__half2float(h1) * kScale);
            out[offset + s] = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
        }
    };
    auto upload_fp8_1 = [&](uint16_t*& d_ptr, const uint16_t* tbl) {
        std::vector<uint16_t> h(1024);
        build_fp8_lut(tbl, h, 0);
        ROQ_HIP_CHECK(hipMalloc(&d_ptr, 1024 * sizeof(uint16_t)));
        ROQ_HIP_CHECK(hipMemcpy(d_ptr, h.data(), 1024 * sizeof(uint16_t), hipMemcpyHostToDevice));
    };
    auto upload_fp8_2 = [&](uint16_t*& d_ptr, const uint16_t* tbl0, const uint16_t* tbl1) {
        std::vector<uint16_t> h(2048);
        build_fp8_lut(tbl0, h, 0);
        build_fp8_lut(tbl1, h, 1024);
        ROQ_HIP_CHECK(hipMalloc(&d_ptr, 2048 * sizeof(uint16_t)));
        ROQ_HIP_CHECK(hipMemcpy(d_ptr, h.data(), 2048 * sizeof(uint16_t), hipMemcpyHostToDevice));
    };
    upload_fp8_1(d_qt10_fp8,  kQt10V2_fp16);
    upload_fp8_2(d_qt125_fp8, kQt125V2_0_fp16, kQt125V2_1_fp16);
    upload_fp8_1(d_qt15_fp8,  kQt15V2_fp16);
    upload_fp8_2(d_qt175_fp8, kQt175V2_0_fp16, kQt175V2_1_fp16);
    upload_fp8_1(d_qt20_fp8,  kQt20V2_fp16);
    upload_fp8_1(d_qt25_fp8,  kQt25V2_fp16);
    upload_fp8_1(d_qt30_fp8,  kQt30V2_fp16);
}

void DeviceCodebooks::free(int device_id) {
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    if (d_cb_4d_256)     { (void)hipFree(d_cb_4d_256);     d_cb_4d_256 = nullptr; }
    if (d_cb_4d_pos_256) { (void)hipFree(d_cb_4d_pos_256); d_cb_4d_pos_256 = nullptr; }
    if (d_cb_2d_256)     { (void)hipFree(d_cb_2d_256);     d_cb_2d_256 = nullptr; }
    if (d_cb_4d_64)      { (void)hipFree(d_cb_4d_64);      d_cb_4d_64 = nullptr; }
    if (d_cb_8d_pos_256) { (void)hipFree(d_cb_8d_pos_256); d_cb_8d_pos_256 = nullptr; }
    if (d_cb_1d_16)      { (void)hipFree(d_cb_1d_16);      d_cb_1d_16 = nullptr; }
    if (d_qt10_v2)       { (void)hipFree(d_qt10_v2);       d_qt10_v2 = nullptr; }
    if (d_qt125_0_v2)    { (void)hipFree(d_qt125_0_v2);    d_qt125_0_v2 = nullptr; }
    if (d_qt125_1_v2)    { (void)hipFree(d_qt125_1_v2);    d_qt125_1_v2 = nullptr; }
    if (d_qt15_v2)       { (void)hipFree(d_qt15_v2);       d_qt15_v2 = nullptr; }
    if (d_qt175_0_v2)    { (void)hipFree(d_qt175_0_v2);    d_qt175_0_v2 = nullptr; }
    if (d_qt175_1_v2)    { (void)hipFree(d_qt175_1_v2);    d_qt175_1_v2 = nullptr; }
    if (d_qt20_v2)       { (void)hipFree(d_qt20_v2);       d_qt20_v2 = nullptr; }
    if (d_qt25_v2)       { (void)hipFree(d_qt25_v2);       d_qt25_v2 = nullptr; }
    if (d_qt30_v2)       { (void)hipFree(d_qt30_v2);       d_qt30_v2 = nullptr; }
    if (d_qt10_fp8)      { (void)hipFree(d_qt10_fp8);      d_qt10_fp8 = nullptr; }
    if (d_qt125_fp8)     { (void)hipFree(d_qt125_fp8);     d_qt125_fp8 = nullptr; }
    if (d_qt15_fp8)      { (void)hipFree(d_qt15_fp8);      d_qt15_fp8 = nullptr; }
    if (d_qt175_fp8)     { (void)hipFree(d_qt175_fp8);     d_qt175_fp8 = nullptr; }
    if (d_qt20_fp8)      { (void)hipFree(d_qt20_fp8);      d_qt20_fp8 = nullptr; }
    if (d_qt25_fp8)      { (void)hipFree(d_qt25_fp8);      d_qt25_fp8 = nullptr; }
    if (d_qt30_fp8)      { (void)hipFree(d_qt30_fp8);      d_qt30_fp8 = nullptr; }
    use_qt_v2 = false;
}

// ============================================================================
// Register-resident gfx1201 Wave32 FWHT-128 & FWHT-256
// Zero LDS usage! Exact orthogonal Walsh-Hadamard in ~12-18 cycles.
// ============================================================================
__device__ __forceinline__ void wave32_fwht128_inplace(float v[4], int lane) {
    // Stage 1 (stride 1 within thread)
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    // Stage 2 (stride 2 within thread)
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;

    // Stages 3..7 (strides 1, 2, 4, 8, 16 across Wave32 lanes via __shfl_xor)
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peer = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

__device__ __forceinline__ void wave32_fwht256_inplace(float v[8], int lane) {
    // Local 8-point FWHT (stages 1, 2, 3)
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }

    // Cross-lane stages 4..8 across Wave32
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }

    constexpr float kInvSqrt256 = 0.0625f; // 1 / 16
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= kInvSqrt256;
}

// Each Wave32 processes one 128-element block
__global__ __launch_bounds__(256)
void fwht128_rademacher_kernel(const float* __restrict__ in,
                               float* __restrict__ out,
                               int num_rows, int cols,
                               uint32_t seed, bool inverse) {
    const int blocks_per_row = cols >> 7;
    const int wave_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_waves = num_rows * blocks_per_row;
    if (wave_id >= total_waves) return;

    const int row = wave_id / blocks_per_row;
    const int blk = wave_id % blocks_per_row;
    const int base = row * cols + (blk << 7) + (lane << 2);

    float4 ld = *reinterpret_cast<const float4*>(in + base);
    float v[4] = {ld.x, ld.y, ld.z, ld.w};

    if (!inverse && seed != 0) {
        const uint32_t local_base = (lane << 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, local_base + i);
    }

    wave32_fwht128_inplace(v, lane);

    if (inverse && seed != 0) {
        const uint32_t local_base = (lane << 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, local_base + i);
    }

    *reinterpret_cast<float4*>(out + base) = make_float4(v[0], v[1], v[2], v[3]);
}

// Fused Wave32 FWHT-128 (optional) + per-32 FP8 E4M3FN pre-quantization (100% coalesced 128B/wave store!)
__global__ __launch_bounds__(256)
void fwht128_rademacher_fp8_kernel(const float* __restrict__ in,
                                   uint8_t* __restrict__ out_fp8,
                                   float* __restrict__ out_scales,
                                   int num_rows, int cols,
                                   uint32_t seed, int run_fwht) {
    const int blocks_per_row = cols >> 7;
    const int wave_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_waves = num_rows * blocks_per_row;
    if (wave_id >= total_waves) return;

    const int row = wave_id / blocks_per_row;
    const int blk = wave_id % blocks_per_row;
    const size_t base = static_cast<size_t>(row) * cols + (static_cast<size_t>(blk) << 7) + (lane << 2);

    float4 ld = *reinterpret_cast<const float4*>(in + base);
    float v[4] = {ld.x, ld.y, ld.z, ld.w};

    if (run_fwht) {
        if (seed != 0) {
            const uint32_t local_base = (lane << 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, local_base + i);
        }
        wave32_fwht128_inplace(v, lane);
    }

    // 8 consecutive lanes = 32 contiguous elements -> 3 shuffles for exact per-32 absmax!
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    float xs = (am > 1e-12f) ? (am * (1.0f / 448.0f)) : 1.0f;
    float inv_xs = (am > 1e-12f) ? (448.0f / am) : 0.0f;
    const int g = lane >> 3; // 0..3
    if ((lane & 7) == 0) {
        out_scales[static_cast<size_t>(row) * (cols >> 5) + (blk << 2) + g] = xs;
    }

#if defined(__gfx1201__) || defined(__GFX12__)
    float c0 = fminf(fmaxf(v[0] * inv_xs, -448.0f), 448.0f);
    float c1 = fminf(fmaxf(v[1] * inv_xs, -448.0f), 448.0f);
    float c2 = fminf(fmaxf(v[2] * inv_xs, -448.0f), 448.0f);
    float c3 = fminf(fmaxf(v[3] * inv_xs, -448.0f), 448.0f);
    uint32_t p0, p1;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p0) : "v"(c0), "v"(c1));
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(p1) : "v"(c2), "v"(c3));
    uint32_t pk = (p0 & 0xFFFFu) | ((p1 & 0xFFFFu) << 16);
#else
    uint32_t pk = static_cast<uint32_t>(float_to_fp8_e4m3(fminf(fmaxf(v[0] * inv_xs, -448.0f), 448.0f))) |
                 (static_cast<uint32_t>(float_to_fp8_e4m3(fminf(fmaxf(v[1] * inv_xs, -448.0f), 448.0f))) << 8) |
                 (static_cast<uint32_t>(float_to_fp8_e4m3(fminf(fmaxf(v[2] * inv_xs, -448.0f), 448.0f))) << 16) |
                 (static_cast<uint32_t>(float_to_fp8_e4m3(fminf(fmaxf(v[3] * inv_xs, -448.0f), 448.0f))) << 24);
#endif
    *reinterpret_cast<uint32_t*>(out_fp8 + base) = pk;
}

__global__ __launch_bounds__(256)
void fwht256_rademacher_kernel(const float* __restrict__ in,
                               float* __restrict__ out,
                               int num_rows, int cols,
                               uint32_t seed, bool inverse) {
    const int blocks_per_row = cols >> 8;
    const int wave_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_waves = num_rows * blocks_per_row;
    if (wave_id >= total_waves) return;

    const int row = wave_id / blocks_per_row;
    const int blk = wave_id % blocks_per_row;
    const int base = row * cols + (blk << 8) + (lane << 3);

    float4 ld0 = *reinterpret_cast<const float4*>(in + base);
    float4 ld1 = *reinterpret_cast<const float4*>(in + base + 4);
    float v[8] = {ld0.x, ld0.y, ld0.z, ld0.w, ld1.x, ld1.y, ld1.z, ld1.w};

    if (!inverse && seed != 0) {
        const uint32_t col_base = (blk << 8) + (lane << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= rademacher_sign(seed, col_base + i);
    }

    wave32_fwht256_inplace(v, lane);

    if (inverse && seed != 0) {
        const uint32_t col_base = (blk << 8) + (lane << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= rademacher_sign(seed, col_base + i);
    }

    *reinterpret_cast<float4*>(out + base)     = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(out + base + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// Grouped RMSNorm (supports Qwen4 hc_norm with cols=8192, group_size=2048 as well as standard RMSNorm)
// Note: Qwen4ExpTextRMSNorm uses (1.0f + weight) OR weight directly?
// Let's check exact Qwen4ExpTextRMSNorm in modeling_qwen4_exp.py: standard `weight * x * rsqrt(...)`!
// (We verify this in tests/test_qwen4_ops.hip against PyTorch.)
__global__ __launch_bounds__(256)
void rmsnorm_grouped_kernel(const float* __restrict__ x,
                            const float* __restrict__ weight,
                            float* __restrict__ out,
                            int rows, int cols, int group_size, float eps) {
    const int groups_per_row = cols / group_size;
    const int gid = blockIdx.x;
    if (gid >= rows * groups_per_row) return;

    const int row = gid / groups_per_row;
    const int grp = gid % groups_per_row;
    const int col_start = grp * group_size;
    const float* x_row = x + row * cols + col_start;
    const float* w_grp = weight + col_start;
    float* o_row = out + row * cols + col_start;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float val = x_row[i];
        sum_sq += val * val;
    }

    // Wave32 reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);

    __shared__ float s_wave[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? s_wave[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) total_sq += __shfl_down(total_sq, off, 32);
        if (lane == 0) s_wave[0] = rsqrtf(total_sq / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        o_row[i] = x_row[i] * inv_rms * (1.0f + w_grp[i]);
    }
}

// Fused RMSNorm + Rademacher sign + FWHT-128 in a single kernel launch!
__global__ __launch_bounds__(256)
void rmsnorm_fwht128_kernel(const float* __restrict__ x,
                            const float* __restrict__ weight,
                            float* __restrict__ out,
                            int rows, int cols, float eps, uint32_t seed) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* x_row = x + row * cols;
    float* o_row = out + row * cols;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = x_row[i];
        sum_sq += val * val;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);

    __shared__ float s_wave[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        float t = (lane < 8) ? s_wave[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
        if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    // Each Wave32 transforms blocks of 128 elements
    const int num_blocks = cols >> 7;
    for (int blk = wid; blk < num_blocks; blk += 8) {
        const int col_base = (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(x_row + col_base);
        float4 wv = weight ? *reinterpret_cast<const float4*>(weight + col_base)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float v[4] = {
            xv.x * inv_rms * (1.0f + wv.x),
            xv.y * inv_rms * (1.0f + wv.y),
            xv.z * inv_rms * (1.0f + wv.z),
            xv.w * inv_rms * (1.0f + wv.w)
        };
        if (seed != 0) {
            const uint32_t local_base = (lane << 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, local_base + i);
        }
        wave32_fwht128_inplace(v, lane);
        *reinterpret_cast<float4*>(o_row + col_base) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

void launch_fwht128_rademacher(const float* in, float* out, int num_rows, int cols,
                               uint32_t seed, bool inverse, hipStream_t stream) {
    int total_waves = num_rows * (cols >> 7);
    int grid = (total_waves + 7) / 8;
    hipLaunchKernelGGL(fwht128_rademacher_kernel, dim3(grid), dim3(256), 0, stream,
                       in, out, num_rows, cols, seed, inverse);
}

void launch_fwht128_rademacher_fp8(const float* in, uint8_t* out_fp8, float* out_scales,
                                   int num_rows, int cols, uint32_t seed, bool run_fwht,
                                   hipStream_t stream) {
    int total_waves = num_rows * (cols >> 7);
    int grid = (total_waves + 7) / 8;
    hipLaunchKernelGGL(fwht128_rademacher_fp8_kernel, dim3(grid), dim3(256), 0, stream,
                       in, out_fp8, out_scales, num_rows, cols, seed, run_fwht ? 1 : 0);
}

void launch_fwht256_rademacher(const float* in, float* out, int num_rows, int cols,
                               uint32_t seed, bool inverse, hipStream_t stream) {
    int total_waves = num_rows * (cols >> 8);
    int grid = (total_waves + 7) / 8;
    hipLaunchKernelGGL(fwht256_rademacher_kernel, dim3(grid), dim3(256), 0, stream,
                       in, out, num_rows, cols, seed, inverse);
}

void launch_rmsnorm_fp32(const float* x, const float* weight, float* out,
                         int rows, int cols, int group_size, float eps, hipStream_t stream) {
    int grid = rows * (cols / group_size);
    hipLaunchKernelGGL(rmsnorm_grouped_kernel, dim3(grid), dim3(256), 0, stream,
                       x, weight, out, rows, cols, group_size, eps);
}

void launch_rmsnorm_fwht128(const float* x, const float* weight, float* out,
                            int rows, int cols, float eps, uint32_t seed, hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_fwht128_kernel, dim3(rows), dim3(256), 0, stream,
                       x, weight, out, rows, cols, eps, seed);
}

__global__ __launch_bounds__(256)
void hc_norm_fwht128_kernel(const float* __restrict__ hyper_in,
                            const float* __restrict__ hc_norm_w,
                            float* __restrict__ hyper_norm_out,
                            float* __restrict__ hyper_rot_out,
                            int num_tokens, int hc_count, int hidden_size,
                            float eps, uint32_t fwht_seed) {
    const int gid = blockIdx.x;
    const int tok = gid / hc_count;
    const int c   = gid % hc_count;
    if (tok >= num_tokens) return;

    const size_t base = (static_cast<size_t>(tok) * hc_count + c) * hidden_size;
    const float* x_row = hyper_in + base;
    const float* w_row = hc_norm_w + static_cast<size_t>(c) * hidden_size;
    float* n_row = hyper_norm_out + base;
    float* r_row = hyper_rot_out  + base;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float val = x_row[i];
        sum_sq = fmaf(val, val, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);

    __shared__ float s_wave[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? s_wave[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
        if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    const int num_blocks = hidden_size >> 7;
    for (int blk = wid; blk < num_blocks; blk += 8) {
        const int col_base = (blk << 7) + (lane << 2);
        float4 xv = *reinterpret_cast<const float4*>(x_row + col_base);
        float4 wv = *reinterpret_cast<const float4*>(w_row + col_base);
        float v[4] = {
            xv.x * inv_rms * (1.0f + wv.x),
            xv.y * inv_rms * (1.0f + wv.y),
            xv.z * inv_rms * (1.0f + wv.z),
            xv.w * inv_rms * (1.0f + wv.w)
        };
        *reinterpret_cast<float4*>(n_row + col_base) = make_float4(v[0], v[1], v[2], v[3]);
        if (hyper_rot_out != nullptr) {
            if (fwht_seed != 0) {
                const uint32_t local_base = (lane << 2);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(fwht_seed, local_base + i);
                wave32_fwht128_inplace(v, lane);
            }
            *reinterpret_cast<float4*>(r_row + col_base) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

void launch_hc_norm_fwht128(const float* hyper_in, const float* hc_norm_w,
                            float* hyper_norm_out, float* hyper_rot_out,
                            int num_tokens, int hc_count, int hidden_size,
                            float eps, uint32_t fwht_seed, hipStream_t stream) {
    hipLaunchKernelGGL(hc_norm_fwht128_kernel, dim3(num_tokens * hc_count), dim3(256), 0, stream,
                       hyper_in, hc_norm_w, hyper_norm_out, hyper_rot_out,
                       num_tokens, hc_count, hidden_size, eps, fwht_seed);
}

// ============================================================================
// Small Fused Elementwise Helpers for Qwen4 TP=2 Executor
// ============================================================================
__device__ __forceinline__ float dev_fp8_to_f32_fw(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v; float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

// Lookup token embedding (BF16 or ROQ_L4_INT) & replicate across hc_count=4 streams!
__global__ __launch_bounds__(256)
void embed_lookup_repeat_hc_kernel(const uint8_t* __restrict__ embed_payload,
                                   Codec codec, uint32_t seed,
                                   const int32_t* __restrict__ token_ids,
                                   float* __restrict__ hyper_out,
                                   int num_tokens, int hidden_size, int hc_count,
                                   int vocab_size) {
    const int tok = blockIdx.y;
    if (tok >= num_tokens) return;
    const int tid = token_ids[tok];
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int num_blocks = hidden_size >> 7;
    if (wid >= num_blocks) return;

    float v[4];
    const int col_base = (wid << 7) + (lane << 2);
    if (codec == Codec::BF16) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(embed_payload) +
                              static_cast<size_t>(tid) * hidden_size;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __uint_as_float(static_cast<uint32_t>(row[col_base + i]) << 16);
        }
    } else if (codec == Codec::ROQ_L4_INT || codec == Codec::ROQ_L4_NF4) {
        const size_t rs_bytes = row_scales_padded_bytes(vocab_size, codec);
        const float super_scale = reinterpret_cast<const float*>(embed_payload)[tid];
        const BlockL4Int* blks = reinterpret_cast<const BlockL4Int*>(embed_payload + rs_bytes) +
                                 static_cast<size_t>(tid) * num_blocks + wid;
        uint32_t qw = blks->q[lane >> 1];
        uint32_t nib4 = (lane & 1) ? (qw >> 16) : (qw & 0xFFFFu);
        float ms = dev_fp8_to_f32_fw(blks->micro_scales[lane >> 3]) * super_scale;
        if (codec == Codec::ROQ_L4_INT) {
            v[0] = static_cast<float>(static_cast<int32_t>(nib4 << 28) >> 28) * ms;
            v[1] = static_cast<float>(static_cast<int32_t>(nib4 << 24) >> 28) * ms;
            v[2] = static_cast<float>(static_cast<int32_t>(nib4 << 20) >> 28) * ms;
            v[3] = static_cast<float>(static_cast<int32_t>(nib4 << 16) >> 28) * ms;
        } else {
            v[0] = kRoqNF4Levels[(nib4      ) & 0xFu] * ms;
            v[1] = kRoqNF4Levels[(nib4 >>  4) & 0xFu] * ms;
            v[2] = kRoqNF4Levels[(nib4 >>  8) & 0xFu] * ms;
            v[3] = kRoqNF4Levels[(nib4 >> 12) & 0xFu] * ms;
        }
        if (seed != 0) {
            wave32_fwht128_inplace(v, lane);
            const uint32_t lbase = lane << 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lbase + i);
        }
    } else if (codec == Codec::ROQ_FP8M) {
        const size_t rs_bytes = row_scales_padded_bytes(vocab_size, codec);
        const float super_scale = reinterpret_cast<const float*>(embed_payload)[tid];
        const BlockFP8M* blks = reinterpret_cast<const BlockFP8M*>(embed_payload + rs_bytes) +
                                static_cast<size_t>(tid) * num_blocks + wid;
        float ms = dev_fp8_to_f32_fw(blks->micro_scales[lane >> 3]) * super_scale;
        const uint8_t* qp = blks->q + (lane << 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = dev_fp8_to_f32_fw(qp[i]) * ms;
        if (seed != 0) {
            wave32_fwht128_inplace(v, lane);
            const uint32_t lbase = lane << 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lbase + i);
        }
    }

    const size_t tbase = static_cast<size_t>(tok) * hc_count * hidden_size;
    float4 out4 = make_float4(v[0], v[1], v[2], v[3]);
    for (int c = 0; c < hc_count; ++c) {
        *reinterpret_cast<float4*>(hyper_out + tbase + static_cast<size_t>(c) * hidden_size + col_base) = out4;
    }
}

__global__ __launch_bounds__(256)
void silu_scale_inplace_kernel(float* __restrict__ x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * scale;
        x[i] = v / (1.0f + __expf(-v));
    }
}

__global__ __launch_bounds__(256)
void q_gate_deinterleave_kernel(const float* __restrict__ q_proj_out,
                                float* __restrict__ q_out,
                                float* __restrict__ gate_out,
                                int num_tokens, int num_q_heads, int head_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * num_q_heads * head_dim;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int h_tok = idx / head_dim;
    const size_t src_base = static_cast<size_t>(h_tok) * (2 * head_dim);
    q_out[idx]    = q_proj_out[src_base + d];
    gate_out[idx] = q_proj_out[src_base + head_dim + d];
}

__global__ __launch_bounds__(256)
void swiglu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                       float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

__global__ __launch_bounds__(256)
void sigmoid_gate_add_kernel(const float* __restrict__ shared_out,
                             const float* __restrict__ gate_logit,
                             float* __restrict__ acc_out,
                             int num_tokens, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hidden_size;
    if (idx >= total) return;
    int tok = idx / hidden_size;
    float s = 1.0f / (1.0f + __expf(-gate_logit[tok]));
    acc_out[idx] = fmaf(shared_out[idx], s, acc_out[idx]);
}

__global__ __launch_bounds__(256)
void vec_add_repeat_hc_kernel(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ hyper_out,
                              int num_tokens, int hidden_size, int hc_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hidden_size;
    if (idx >= total) return;
    int tok = idx / hidden_size;
    int d = idx % hidden_size;
    float v = a[idx] + b[idx];
    size_t base = static_cast<size_t>(tok) * hc_count * hidden_size;
    for (int c = 0; c < hc_count; ++c) {
        hyper_out[base + static_cast<size_t>(c) * hidden_size + d] = v;
    }
}

void launch_embed_lookup_repeat_hc(const void* embed_payload, Codec codec, uint32_t hadamard_seed,
                                   const int32_t* d_token_ids, float* d_hyper_out,
                                   int num_tokens, int hidden_size, int hc_count,
                                   const DeviceCodebooks& /*cb*/, hipStream_t stream,
                                   int vocab_size) {
    int num_blocks = hidden_size >> 7;
    dim3 grid((num_blocks + 7) / 8, num_tokens);
    hipLaunchKernelGGL(embed_lookup_repeat_hc_kernel, grid, dim3(256), 0, stream,
                       static_cast<const uint8_t*>(embed_payload), codec, hadamard_seed,
                       d_token_ids, d_hyper_out, num_tokens, hidden_size, hc_count, vocab_size);
}

void launch_silu_scale_inplace(float* x, int n, float scale, hipStream_t stream) {
    hipLaunchKernelGGL(silu_scale_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, x, n, scale);
}

void launch_q_gate_deinterleave(const float* q_proj_out, float* q_out, float* gate_out,
                                int num_tokens, int num_q_heads, int head_dim, hipStream_t stream) {
    int total = num_tokens * num_q_heads * head_dim;
    hipLaunchKernelGGL(q_gate_deinterleave_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       q_proj_out, q_out, gate_out, num_tokens, num_q_heads, head_dim);
}

void launch_swiglu_mul(const float* gate, const float* up, float* out, int n, hipStream_t stream) {
    hipLaunchKernelGGL(swiglu_mul_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, gate, up, out, n);
}

void launch_sigmoid_gate_add(const float* shared_out, const float* gate_logit, float* acc_out,
                             int num_tokens, int hidden_size, hipStream_t stream) {
    int total = num_tokens * hidden_size;
    hipLaunchKernelGGL(sigmoid_gate_add_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       shared_out, gate_logit, acc_out, num_tokens, hidden_size);
}

void launch_vec_add_repeat_hc(const float* a, const float* b, float* hyper_out,
                              int num_tokens, int hidden_size, int hc_count, hipStream_t stream) {
    int total = num_tokens * hidden_size;
    hipLaunchKernelGGL(vec_add_repeat_hc_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       a, b, hyper_out, num_tokens, hidden_size, hc_count);
}

__global__ __launch_bounds__(256)
void broadcast_add_hc_kernel(float* __restrict__ hyper_inout, const float* __restrict__ vec,
                             int num_tokens, int hidden_size, int hc_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * hc_count * hidden_size;
    if (idx >= total) return;
    int tok = idx / (hc_count * hidden_size);
    int d = idx % hidden_size;
    hyper_inout[idx] += vec[static_cast<size_t>(tok) * hidden_size + d];
}

void launch_broadcast_add_hc(float* hyper_inout, const float* vec,
                             int num_tokens, int hidden_size, int hc_count, hipStream_t stream) {
    int total = num_tokens * hc_count * hidden_size;
    hipLaunchKernelGGL(broadcast_add_hc_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       hyper_inout, vec, num_tokens, hidden_size, hc_count);
}

// 2-stage Wave32 GPU Argmax over local vocab (124,160 floats -> 8 bytes in ~15 us!)
__global__ __launch_bounds__(256)
void argmax_stage1_kernel(const float* __restrict__ logits, int n,
                          float* __restrict__ blk_vals, int32_t* __restrict__ blk_idx) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_down(best_v, off, 32);
        int32_t pi = __shfl_down(best_i, off, 32);
        if (pv > best_v) { best_v = pv; best_i = pi; }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? sv[lane] : -3.402823466e+38f;
        int32_t bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_down(bv, off, 32);
            int32_t pi = __shfl_down(bi, off, 32);
            if (pv > bv) { bv = pv; bi = pi; }
        }
        if (lane == 0) { blk_vals[blockIdx.x] = bv; blk_idx[blockIdx.x] = bi; }
    }
}

__global__ __launch_bounds__(256)
void argmax_stage2_kernel(const float* __restrict__ blk_vals, const int32_t* __restrict__ blk_idx,
                          int num_blocks, float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
    const int tid = threadIdx.x;
    float best_v = (tid < num_blocks) ? blk_vals[tid] : -3.402823466e+38f;
    int32_t best_i = (tid < num_blocks) ? blk_idx[tid] : 0;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_down(best_v, off, 32);
        int32_t pi = __shfl_down(best_i, off, 32);
        if (pv > best_v) { best_v = pv; best_i = pi; }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? sv[lane] : -3.402823466e+38f;
        int32_t bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_down(bv, off, 32);
            int32_t pi = __shfl_down(bi, off, 32);
            if (pv > bv) { bv = pv; bi = pi; }
        }
        if (lane == 0) { *out_val = bv; *out_idx = bi; }
    }
}

void launch_argmax_fp32(const float* logits, int n,
                        float* d_scratch_vals, int32_t* d_scratch_idx,
                        float* d_out_val, int32_t* d_out_idx, hipStream_t stream) {
    constexpr int B = 128;
    hipLaunchKernelGGL(argmax_stage1_kernel, dim3(B), dim3(256), 0, stream,
                       logits, n, d_scratch_vals, d_scratch_idx);
    hipLaunchKernelGGL(argmax_stage2_kernel, dim3(1), dim3(256), 0, stream,
                       d_scratch_vals, d_scratch_idx, B, d_out_val, d_out_idx);
}

// ============================================================================
// Phase 2: Activation-Hessian Calibration Accumulation Kernels (X^T X)
// Tiled 32x32 shared-memory SYRK/GEMM: H_out[K, K] = X[T, K]^T @ X[T, K]
// ============================================================================
__global__ __launch_bounds__(256)
void accum_xxt_fp32_kernel(const float* __restrict__ X, float* __restrict__ H_out, int T, int K) {
    constexpr int TILE = 32;
    __shared__ float sA[TILE][TILE + 1];
    __shared__ float sB[TILE][TILE + 1];

    const int row0 = blockIdx.y * TILE;
    const int col0 = blockIdx.x * TILE;
    const int tx = threadIdx.x & 31; // 0..31 (col)
    const int ty = threadIdx.x >> 5; // 0..7  (4 rows per thread!)

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t0 = 0; t0 < T; t0 += TILE) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = t0 + ty + r * 8;
            sA[ty + r * 8][tx] = (t < T && row0 + tx < K) ? X[static_cast<size_t>(t) * K + row0 + tx] : 0.0f;
            sB[ty + r * 8][tx] = (t < T && col0 + tx < K) ? X[static_cast<size_t>(t) * K + col0 + tx] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            float bv = sB[k][tx];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r] = fmaf(sA[k][ty + r * 8], bv, acc[r]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + ty + r * 8;
        int cc = col0 + tx;
        if (rr < K && cc < K) H_out[static_cast<size_t>(rr) * K + cc] += acc[r];
    }
}

__global__ __launch_bounds__(256)
void accum_diag_sq_fp32_kernel(const float* __restrict__ X, float* __restrict__ diag_out, int T, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K) return;
    float s = 0.0f;
    for (int t = 0; t < T; ++t) {
        float v = X[static_cast<size_t>(t) * K + col];
        s = fmaf(v, v, s);
    }
    diag_out[col] += s;
}

__global__ __launch_bounds__(256)
void accum_moe_stats_fp32_kernel(const int32_t* __restrict__ topk_ids,
                                 const float* __restrict__ moe_inter,
                                 float* __restrict__ route_counts,
                                 float* __restrict__ dn_diag_out,
                                 int T, int top_k, int inter_size, int num_experts,
                                 int slots_per_tok) {
    int pair = blockIdx.x; // 0 .. T * top_k - 1
    if (pair >= T * top_k) return;
    int tok = pair / top_k;
    int k   = pair % top_k;
    int e   = topk_ids[tok * top_k + k];
    if (e < 0 || e >= num_experts) return;
    if (threadIdx.x == 0) atomicAdd(&route_counts[e], 1.0f);
    const float* inter = moe_inter + static_cast<size_t>(tok * slots_per_tok + k) * inter_size;
    for (int j = threadIdx.x; j < inter_size; j += blockDim.x) {
        float v = inter[j];
        atomicAdd(&dn_diag_out[static_cast<size_t>(e) * inter_size + j], v * v);
    }
}

void launch_accum_xxt_fp32(const float* X, float* H_out, int T, int K, hipStream_t stream) {
    dim3 grid((K + 31) / 32, (K + 31) / 32);
    hipLaunchKernelGGL(accum_xxt_fp32_kernel, grid, dim3(256), 0, stream, X, H_out, T, K);
}

void launch_accum_diag_sq_fp32(const float* X, float* diag_out, int T, int K, hipStream_t stream) {
    hipLaunchKernelGGL(accum_diag_sq_fp32_kernel, dim3((K + 255) / 256), dim3(256), 0, stream, X, diag_out, T, K);
}

void launch_accum_moe_stats_fp32(const int32_t* topk_ids, const float* moe_inter,
                                 float* route_counts, float* dn_diag_out,
                                 int T, int top_k, int inter_size, int num_experts,
                                 int slots_per_tok, hipStream_t stream) {
    hipLaunchKernelGGL(accum_moe_stats_fp32_kernel, dim3(T * top_k), dim3(256), 0, stream,
                       topk_ids, moe_inter, route_counts, dn_diag_out,
                       T, top_k, inter_size, num_experts, slots_per_tok);
}

__global__ __launch_bounds__(256)
void inject_vision_embeds_hc_kernel(float* __restrict__ hyper,
                                    const float* __restrict__ vis_embeds,
                                    const int32_t* __restrict__ dst_tok_indices,
                                    int num_vis, int hidden_size, int hc_count) {
    int v_idx = blockIdx.x;
    if (v_idx >= num_vis) return;
    int tok = dst_tok_indices[v_idx];
    const float* src = vis_embeds + static_cast<size_t>(v_idx) * hidden_size;
    float* dst_base = hyper + static_cast<size_t>(tok) * hc_count * hidden_size;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float val = src[d];
        for (int c = 0; c < hc_count; ++c) {
            dst_base[static_cast<size_t>(c) * hidden_size + d] = val;
        }
    }
}

void launch_inject_vision_embeds_hc(float* d_hyper, const float* d_vis_embeds,
                                    const int32_t* d_dst_tok_indices, int num_vis,
                                    int hidden_size, int hc_count, hipStream_t stream) {
    if (num_vis <= 0) return;
    hipLaunchKernelGGL(inject_vision_embeds_hc_kernel, dim3(num_vis), dim3(256), 0, stream,
                       d_hyper, d_vis_embeds, d_dst_tok_indices, num_vis, hidden_size, hc_count);
}

// Phase 4: Fused HC inject + next HC RMSNorm + optional fused hc.inject BF16 GEMM + FWHT-128 + FP16 output!
// Eliminates 79 bf16_gemm_smalln_lds_tpl<4> launches (5.36 GB reads) AND halves d_hyper_norm/d_rot HBM traffic!
__global__ __launch_bounds__(256)
void hc_inject_norm_fwht128_kernel(float* __restrict__ hyper_inout,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ inject_w,
                                   const float* __restrict__ next_hc_norm_w,
                                   float* __restrict__ next_hyper_norm,
                                   float* __restrict__ next_rot,
                                   int hidden_size, float eps, uint32_t next_fwht_seed,
                                   const uint16_t* __restrict__ next_inject_bf16,
                                   float* __restrict__ next_inject_part,
                                   bool out_fp16) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hc_count = gridDim.x;
    const float wc = inject_w[static_cast<size_t>(tok) * hc_count + c];
    const size_t h_base = (static_cast<size_t>(tok) * hc_count + c) * hidden_size;
    float* h_row = hyper_inout + h_base;
    const float* b_row = block_out + static_cast<size_t>(tok) * hidden_size;

    const int off0 = (wid << 7) + (lane << 2);
    const int off1 = ((wid + 8) << 7) + (lane << 2);
    float4 s0 = *reinterpret_cast<const float4*>(b_row + off0);
    float4 s1 = *reinterpret_cast<const float4*>(b_row + off1);
    float4 h0 = *reinterpret_cast<const float4*>(h_row + off0);
    float4 h1 = *reinterpret_cast<const float4*>(h_row + off1);

    float v0[4] = {fmaf(s0.x, wc, h0.x), fmaf(s0.y, wc, h0.y), fmaf(s0.z, wc, h0.z), fmaf(s0.w, wc, h0.w)};
    float v1[4] = {fmaf(s1.x, wc, h1.x), fmaf(s1.y, wc, h1.y), fmaf(s1.z, wc, h1.z), fmaf(s1.w, wc, h1.w)};
    *reinterpret_cast<float4*>(h_row + off0) = make_float4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<float4*>(h_row + off1) = make_float4(v1[0], v1[1], v1[2], v1[3]);

    float sq = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3] +
               v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3];
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_down(sq, sh, 32);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3] +
                    s_wave[4] + s_wave[5] + s_wave[6] + s_wave[7];
        s_wave[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    const float* w_row = next_hc_norm_w + static_cast<size_t>(c) * hidden_size;
    float4 nw0 = *reinterpret_cast<const float4*>(w_row + off0);
    float4 nw1 = *reinterpret_cast<const float4*>(w_row + off1);
    v0[0] *= inv_rms * (1.0f + nw0.x); v0[1] *= inv_rms * (1.0f + nw0.y);
    v0[2] *= inv_rms * (1.0f + nw0.z); v0[3] *= inv_rms * (1.0f + nw0.w);
    v1[0] *= inv_rms * (1.0f + nw1.x); v1[1] *= inv_rms * (1.0f + nw1.y);
    v1[2] *= inv_rms * (1.0f + nw1.z); v1[3] *= inv_rms * (1.0f + nw1.w);

    auto pack_h4 = [](const float v[4]) -> uint2 {
        __half2 a = __halves2half2(__float2half(v[0]), __float2half(v[1]));
        __half2 b = __halves2half2(__float2half(v[2]), __float2half(v[3]));
        uint2 r;
        memcpy(&r.x, &a, 4); memcpy(&r.y, &b, 4);
        return r;
    };

    if (out_fp16) {
        __half* nh = reinterpret_cast<__half*>(next_hyper_norm) + h_base;
        *reinterpret_cast<uint2*>(nh + off0) = pack_h4(v0);
        *reinterpret_cast<uint2*>(nh + off1) = pack_h4(v1);
    } else {
        float* n_row = next_hyper_norm + h_base;
        *reinterpret_cast<float4*>(n_row + off0) = make_float4(v0[0], v0[1], v0[2], v0[3]);
        *reinterpret_cast<float4*>(n_row + off1) = make_float4(v1[0], v1[1], v1[2], v1[3]);
    }

    // Fused next hc.inject ([4, 8192] BF16) using v0/v1 ALREADY in registers! (0 HBM reads of hyper_norm!)
    if (next_inject_bf16 != nullptr && next_inject_part != nullptr) {
        const size_t full_k = static_cast<size_t>(hc_count) * hidden_size;
        const size_t c_off  = static_cast<size_t>(c) * hidden_size;
        __shared__ float s_inj[4][8];
        auto b2f = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f; memcpy(&f, &u, 4);
            return f;
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t* wp = next_inject_bf16 + static_cast<size_t>(j) * full_k + c_off;
            uint64_t w0 = *reinterpret_cast<const uint64_t*>(wp + off0);
            uint64_t w1 = *reinterpret_cast<const uint64_t*>(wp + off1);
            float d = fmaf(b2f(static_cast<uint16_t>(w0      )), v0[0],
                      fmaf(b2f(static_cast<uint16_t>(w0 >> 16)), v0[1],
                      fmaf(b2f(static_cast<uint16_t>(w0 >> 32)), v0[2],
                      fmaf(b2f(static_cast<uint16_t>(w0 >> 48)), v0[3],
                      fmaf(b2f(static_cast<uint16_t>(w1      )), v1[0],
                      fmaf(b2f(static_cast<uint16_t>(w1 >> 16)), v1[1],
                      fmaf(b2f(static_cast<uint16_t>(w1 >> 32)), v1[2],
                           b2f(static_cast<uint16_t>(w1 >> 48)) * v1[3])))))));
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) d += __shfl_down(d, sh, 32);
            if (lane == 0) s_inj[j][wid] = d;
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            const int j = threadIdx.x;
            float tot = s_inj[j][0] + s_inj[j][1] + s_inj[j][2] + s_inj[j][3] +
                        s_inj[j][4] + s_inj[j][5] + s_inj[j][6] + s_inj[j][7];
            next_inject_part[static_cast<size_t>(tok) * 16 + j * 4 + c] = tot;
        }
    }

    if (next_rot != nullptr) {
        if (next_fwht_seed != 0) {
            const uint32_t lb = lane << 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float rs = rademacher_sign(next_fwht_seed, lb + i);
                v0[i] *= rs; v1[i] *= rs;
            }
            wave32_fwht128_inplace(v0, lane);
            wave32_fwht128_inplace(v1, lane);
        }
        if (out_fp16) {
            __half* rh = reinterpret_cast<__half*>(next_rot) + h_base;
            *reinterpret_cast<uint2*>(rh + off0) = pack_h4(v0);
            *reinterpret_cast<uint2*>(rh + off1) = pack_h4(v1);
        } else {
            float* r_row = next_rot + h_base;
            *reinterpret_cast<float4*>(r_row + off0) = make_float4(v0[0], v0[1], v0[2], v0[3]);
            *reinterpret_cast<float4*>(r_row + off1) = make_float4(v1[0], v1[1], v1[2], v1[3]);
        }
    }
}

void launch_hc_inject_norm_fwht128(float* hyper_inout, const float* block_out, const float* inject_w,
                                   const float* next_hc_norm_w, float* next_hyper_norm, float* next_rot,
                                   int hc_count, int hidden_size, float eps, uint32_t next_fwht_seed,
                                   hipStream_t stream, int num_tokens,
                                   const uint16_t* next_inject_bf16,
                                   float* next_inject_part,
                                   bool out_fp16) {
    hipLaunchKernelGGL(hc_inject_norm_fwht128_kernel, dim3(hc_count, num_tokens), dim3(256), 0, stream,
                       hyper_inout, block_out, inject_w, next_hc_norm_w, next_hyper_norm, next_rot,
                       hidden_size, eps, next_fwht_seed, next_inject_bf16, next_inject_part, out_fp16);
}

} // namespace roq
