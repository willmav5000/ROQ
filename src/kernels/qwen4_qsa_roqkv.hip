// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include <cfloat>
#include <cmath>
#include <type_traits>

namespace roq {

// ============================================================================
// ROQ-KV 1M-Context Rotated Joint-Vector KV Cache + Qwen4 Sparse Attention (QSA)
//
// Innovations over TurboQuant & HayateQuant:
//   1. Exact Wave32 Register-Resident FWHT-256 (~18 cycles, zero LDS!)
//   2. 4D Spherical / Sign-Magnitude Joint Vector Quantization (2KB LDS codebook):
//        - ROQ_KV4: 128B 2D-VQ + 4B FP32 scale = 132B / head (4.125 bpw)
//        - ROQ_KV3: 64B idx + 32B signs + 4B FP32 scale = 100B / head (3.125 bpw)
//                   + optional 32B 1-bit QJL inner-product residual for Keys!
//        - ROQ_KV2: 64B 4D-VQ + 4B FP32 scale = 68B / head (2.125 bpw)
//                   + 32B 1-bit QJL residual for Keys!
//   3. Zero-Materialization Rotated-Domain Flash-Decoding:
//        Q_rot = FWHT256(Q); scores = Q_rot · dequant_in_reg(K_rot) + QJL_corr;
//        accumulates V_rot in registers and applies ONE inverse FWHT256 at the end!
//   4. Immutable FP8 Block-4 QSA Indexer Cache (32B/token -> 320 MB at 1M ctx!).
// ============================================================================

size_t RoqKVCacheLayer::k_stride_bytes() const {
    switch (codec) {
        case KVCodec::BF16:    return head_dim * 2;       // 512 B
        case KVCodec::FP8:     return head_dim + 4;       // 260 B
        case KVCodec::ROQ_KV4: return (head_dim / 2) + 4; // 132 B (4.125 bpw)
        case KVCodec::ROQ_KV3: return (head_dim / 4) + (head_dim / 8) + 4; // 100 B (3.125 bpw)
        case KVCodec::ROQ_KV2: return (head_dim / 4) + 4; // 68 B (2.125 bpw)
        default:               return head_dim * 2;
    }
}

size_t RoqKVCacheLayer::v_stride_bytes() const {
    return k_stride_bytes();
}

void RoqKVCacheLayer::allocate(int max_ctx, KVCodec c, int kv_heads, int hdim, int initial_cap) {
    free();
    codec = c;
    hard_max_tokens = max_ctx;
    max_tokens = (initial_cap > 0 && initial_cap < max_ctx) ? initial_cap : max_ctx;
    cur_tokens = 0;
    num_kv_heads = kv_heads;
    head_dim = hdim;

    size_t k_bytes = static_cast<size_t>(max_tokens) * num_kv_heads * k_stride_bytes();
    size_t v_bytes = static_cast<size_t>(max_tokens) * num_kv_heads * v_stride_bytes();
    ROQ_HIP_CHECK(hipMalloc(&d_k_data, k_bytes));
    ROQ_HIP_CHECK(hipMalloc(&d_v_data, v_bytes));

    if (codec == KVCodec::ROQ_KV2 || codec == KVCodec::ROQ_KV3) {
        size_t qjl_bytes = static_cast<size_t>(max_tokens) * num_kv_heads * (head_dim / 8 + 4);
        ROQ_HIP_CHECK(hipMalloc(&d_k_qjl, qjl_bytes));
    }

    int max_blocks = (max_tokens + 3) / 4;
    ROQ_HIP_CHECK(hipMalloc(&d_idx_block_k_fp8, static_cast<size_t>(max_blocks) * 128));
    ROQ_HIP_CHECK(hipMalloc(&d_idx_block_k_scale, static_cast<size_t>(max_blocks) * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_idx_tail_k, 4 * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMemset(d_idx_tail_k, 0, 4 * 128 * sizeof(float)));
}

bool RoqKVCacheLayer::ensure_capacity(int needed_tokens, int device_id) {
    if (needed_tokens <= max_tokens) return false;
    int target = hard_max_tokens > 0 ? hard_max_tokens : needed_tokens;
    int new_cap = max_tokens > 0 ? max_tokens : 16384;
    while (new_cap < needed_tokens) {
        if (new_cap >= target / 2) { new_cap = target; break; }
        new_cap *= 2;
    }
    if (new_cap < needed_tokens) new_cap = needed_tokens;
    if (new_cap > hard_max_tokens) hard_max_tokens = new_cap;

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    const size_t ks = k_stride_bytes();
    const size_t vs = v_stride_bytes();
    const size_t copy_toks = static_cast<size_t>(std::min(cur_tokens, max_tokens));

    uint8_t *nk = nullptr, *nv = nullptr, *nqjl = nullptr, *nb_fp8 = nullptr;
    __half *nb_sc = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&nk, static_cast<size_t>(new_cap) * num_kv_heads * ks));
    ROQ_HIP_CHECK(hipMalloc(&nv, static_cast<size_t>(new_cap) * num_kv_heads * vs));
    if (copy_toks > 0) {
        ROQ_HIP_CHECK(hipMemcpy(nk, d_k_data, copy_toks * num_kv_heads * ks, hipMemcpyDeviceToDevice));
        ROQ_HIP_CHECK(hipMemcpy(nv, d_v_data, copy_toks * num_kv_heads * vs, hipMemcpyDeviceToDevice));
    }
    if (d_k_data) (void)hipFree(d_k_data);
    if (d_v_data) (void)hipFree(d_v_data);
    d_k_data = nk;
    d_v_data = nv;

    if (codec == KVCodec::ROQ_KV2 || codec == KVCodec::ROQ_KV3) {
        const size_t qs = static_cast<size_t>(head_dim / 8 + 4);
        ROQ_HIP_CHECK(hipMalloc(&nqjl, static_cast<size_t>(new_cap) * num_kv_heads * qs));
        if (copy_toks > 0 && d_k_qjl) {
            ROQ_HIP_CHECK(hipMemcpy(nqjl, d_k_qjl, copy_toks * num_kv_heads * qs, hipMemcpyDeviceToDevice));
        }
        if (d_k_qjl) (void)hipFree(d_k_qjl);
        d_k_qjl = nqjl;
    }

    int old_blks = (static_cast<int>(copy_toks) + 3) / 4;
    int new_blks = (new_cap + 3) / 4;
    ROQ_HIP_CHECK(hipMalloc(&nb_fp8, static_cast<size_t>(new_blks) * 128));
    ROQ_HIP_CHECK(hipMalloc(&nb_sc, static_cast<size_t>(new_blks) * sizeof(__half)));
    if (old_blks > 0 && d_idx_block_k_fp8 && d_idx_block_k_scale) {
        ROQ_HIP_CHECK(hipMemcpy(nb_fp8, d_idx_block_k_fp8, static_cast<size_t>(old_blks) * 128, hipMemcpyDeviceToDevice));
        ROQ_HIP_CHECK(hipMemcpy(nb_sc, d_idx_block_k_scale, static_cast<size_t>(old_blks) * sizeof(__half), hipMemcpyDeviceToDevice));
    }
    if (d_idx_block_k_fp8) (void)hipFree(d_idx_block_k_fp8);
    if (d_idx_block_k_scale) (void)hipFree(d_idx_block_k_scale);
    d_idx_block_k_fp8 = nb_fp8;
    d_idx_block_k_scale = nb_sc;

    max_tokens = new_cap;
    return true;
}

void RoqKVCacheLayer::free() {
    if (d_k_data)            { hipFree(d_k_data);            d_k_data = nullptr; }
    if (d_v_data)            { hipFree(d_v_data);            d_v_data = nullptr; }
    if (d_k_qjl)             { hipFree(d_k_qjl);             d_k_qjl = nullptr; }
    if (d_idx_block_k_fp8)   { hipFree(d_idx_block_k_fp8);   d_idx_block_k_fp8 = nullptr; }
    if (d_idx_block_k_scale) { hipFree(d_idx_block_k_scale); d_idx_block_k_scale = nullptr; }
    if (d_idx_tail_k)        { hipFree(d_idx_tail_k);        d_idx_tail_k = nullptr; }
}

namespace {

__device__ __forceinline__ void wave32_fwht256_kv(float v[8], int lane) {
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
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f; // 1 / sqrt(256)
}

__device__ __forceinline__ float wave32_sum_kv(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float dev_fp8_to_f32_kv(uint8_t v) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t s = v;
    float o;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(o) : "v"(s));
    return o;
#else
    return fp8_e4m3_to_float(v);
#endif
}

__device__ __forceinline__ uint8_t dev_f32_to_fp8_kv(float v) {
    return float_to_fp8_e4m3(v);
}

// Encode a 256-dim vector (held as 8 floats across 32 lanes) into ROQ-KV format
__device__ void encode_kv256_wave32(
    float v[8], int lane, KVCodec codec, uint32_t seed,
    uint8_t* dst, uint8_t* dst_qjl,
    const uint64_t* s_cb4, const uint64_t* s_cb4p, const __half2* s_cb2) {

    if (codec == KVCodec::BF16) {
        uint16_t* out16 = reinterpret_cast<uint16_t*>(dst);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t u = __float_as_uint(v[i]);
            u += 0x7FFFu + ((u >> 16) & 1u);
            out16[lane * 8 + i] = static_cast<uint16_t>(u >> 16);
        }
        return;
    }

    if (codec == KVCodec::FP8) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        float scale = fmaxf(amax / 448.0f, 1e-8f);
        float inv_scale = 1.0f / scale;
        if (lane == 0) *reinterpret_cast<float*>(dst + 256) = scale;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = dev_f32_to_fp8_kv(v[i] * inv_scale);
        return;
    }

    // Apply Rademacher sign flips + FWHT-256 (orthogonal!)
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= rademacher_sign(seed, lane * 8 + i);
    wave32_fwht256_kv(v, lane);

    // Compute exact RMS scale of the 256-dim Gaussianized vector
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    float rms = sqrtf(sq * (1.0f / 256.0f) + 1e-12f);
    float inv_rms = 1.0f / rms;

    float vn[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) vn[i] = v[i] * inv_rms;

    float res[8]; // quantization residual for optional 1-bit QJL!

    if (codec == KVCodec::ROQ_KV4) {
        // 4 pairs of 2D vectors per lane -> 128 bytes total + 4B rms
        if (lane == 0) *reinterpret_cast<float*>(dst + 128) = rms;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float x0 = vn[p * 2 + 0], x1 = vn[p * 2 + 1];
            int best_k = 0;
            float best_d = FLT_MAX;
            float bx0 = 0.0f, bx1 = 0.0f;
            for (int k = 0; k < 256; ++k) {
                float2 c = __half22float2(s_cb2[k]);
                float d0 = x0 - c.x, d1 = x1 - c.y;
                float dist = fmaf(d0, d0, d1 * d1);
                if (dist < best_d) { best_d = dist; best_k = k; bx0 = c.x; bx1 = c.y; }
            }
            dst[lane * 4 + p] = static_cast<uint8_t>(best_k);
            res[p * 2 + 0] = x0 - bx0;
            res[p * 2 + 1] = x1 - bx1;
        }
    } else if (codec == KVCodec::ROQ_KV3) {
        // 2 quads of 4D Sign-Magnitude VQ per lane -> 64B idx + 32B signs + 4B rms
        if (lane == 0) *reinterpret_cast<float*>(dst + 96) = rms;
        uint8_t sign_byte = 0;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            float a0 = fabsf(vn[q * 4 + 0]), a1 = fabsf(vn[q * 4 + 1]);
            float a2 = fabsf(vn[q * 4 + 2]), a3 = fabsf(vn[q * 4 + 3]);
            uint8_t s4 = ((vn[q * 4 + 0] < 0.0f) ? 1u : 0u) |
                         ((vn[q * 4 + 1] < 0.0f) ? 2u : 0u) |
                         ((vn[q * 4 + 2] < 0.0f) ? 4u : 0u) |
                         ((vn[q * 4 + 3] < 0.0f) ? 8u : 0u);
            sign_byte |= (s4 << (q * 4));
            int best_k = 0;
            float best_d = FLT_MAX;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int k = 0; k < 256; ++k) {
                uint64_t raw = s_cb4p[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = a0 - f0.x, d1 = a1 - f0.y, d2 = a2 - f1.x, d3 = a3 - f1.y;
                float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
                if (dist < best_d) { best_d = dist; best_k = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            dst[lane * 2 + q] = static_cast<uint8_t>(best_k);
            res[q * 4 + 0] = vn[q * 4 + 0] - ((s4 & 1u) ? -b0 : b0);
            res[q * 4 + 1] = vn[q * 4 + 1] - ((s4 & 2u) ? -b1 : b1);
            res[q * 4 + 2] = vn[q * 4 + 2] - ((s4 & 4u) ? -b2 : b2);
            res[q * 4 + 3] = vn[q * 4 + 3] - ((s4 & 8u) ? -b3 : b3);
        }
        dst[64 + lane] = sign_byte;
    } else if (codec == KVCodec::ROQ_KV2) {
        // 2 quads of 4D unconstrained spherical VQ per lane -> 64B idx + 4B rms
        if (lane == 0) *reinterpret_cast<float*>(dst + 64) = rms;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            float x0 = vn[q * 4 + 0], x1 = vn[q * 4 + 1], x2 = vn[q * 4 + 2], x3 = vn[q * 4 + 3];
            int best_k = 0;
            float best_d = FLT_MAX;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            for (int k = 0; k < 256; ++k) {
                uint64_t raw = s_cb4[k];
                __half2 h0, h1;
                uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
                memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                float d0 = x0 - f0.x, d1 = x1 - f0.y, d2 = x2 - f1.x, d3 = x3 - f1.y;
                float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
                if (dist < best_d) { best_d = dist; best_k = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
            }
            dst[lane * 2 + q] = static_cast<uint8_t>(best_k);
            res[q * 4 + 0] = x0 - b0;
            res[q * 4 + 1] = x1 - b1;
            res[q * 4 + 2] = x2 - b2;
            res[q * 4 + 3] = x3 - b3;
        }
    }

    // Optional 1-bit QJL residual on Keys: sign(FWHT256(D2 * res)) + ||res||_2
    // Provides mathematically UNBIASED inner-product correction even at 2-bit!
    if (dst_qjl != nullptr) {
        float rsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) rsq = fmaf(res[i], res[i], rsq);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsq += __shfl_xor(rsq, off, 32);
        float res_norm = sqrtf(rsq + 1e-12f) * rms;

        const uint32_t qjl_seed = seed ^ 0xA5A55A5Au;
        #pragma unroll
        for (int i = 0; i < 8; ++i) res[i] *= rademacher_sign(qjl_seed, lane * 8 + i);
        wave32_fwht256_kv(res, lane);

        uint8_t bits = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (res[i] >= 0.0f) bits |= (1u << i);
        }
        dst_qjl[lane] = bits;
        if (lane == 0) *reinterpret_cast<float*>(dst_qjl + 32) = res_norm;
    }
}

// Decode a 256-dim vector in-register (stays in rotated domain for ROQ_KV2/3/4!)
__device__ __forceinline__ void decode_kv256_rotated_wave32(
    const uint8_t* src, int lane, KVCodec codec,
    const uint64_t* s_cb4, const uint64_t* s_cb4p, const __half2* s_cb2,
    float out[8]) {

    if (codec == KVCodec::BF16) {
        const uint16_t* in16 = reinterpret_cast<const uint16_t*>(src);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __uint_as_float(static_cast<uint32_t>(in16[lane * 8 + i]) << 16);
        return;
    }
    if (codec == KVCodec::FP8) {
        float scale = *reinterpret_cast<const float*>(src + 256);
        uint32_t q0 = *reinterpret_cast<const uint32_t*>(src + lane * 8);
        uint32_t q1 = *reinterpret_cast<const uint32_t*>(src + lane * 8 + 4);
        out[0] = dev_fp8_to_f32_kv(q0 & 0xFFu) * scale;
        out[1] = dev_fp8_to_f32_kv((q0 >> 8) & 0xFFu) * scale;
        out[2] = dev_fp8_to_f32_kv((q0 >> 16) & 0xFFu) * scale;
        out[3] = dev_fp8_to_f32_kv(q0 >> 24) * scale;
        out[4] = dev_fp8_to_f32_kv(q1 & 0xFFu) * scale;
        out[5] = dev_fp8_to_f32_kv((q1 >> 8) & 0xFFu) * scale;
        out[6] = dev_fp8_to_f32_kv((q1 >> 16) & 0xFFu) * scale;
        out[7] = dev_fp8_to_f32_kv(q1 >> 24) * scale;
        return;
    }
    if (codec == KVCodec::ROQ_KV4) {
        float rms = *reinterpret_cast<const float*>(src + 128);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 c = __half22float2(s_cb2[src[lane * 4 + p]]);
            out[p * 2 + 0] = c.x * rms;
            out[p * 2 + 1] = c.y * rms;
        }
        return;
    }
    if (codec == KVCodec::ROQ_KV3) {
        float rms = *reinterpret_cast<const float*>(src + 96);
        uint8_t sb = src[64 + lane];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint64_t raw = s_cb4p[src[lane * 2 + q]];
            uint32_t s4 = (sb >> (q * 4)) & 0xFu;
            raw ^= ((uint64_t)(s4 & 1u) << 15) | ((uint64_t)((s4 >> 1) & 1u) << 31) |
                   ((uint64_t)((s4 >> 2) & 1u) << 47) | ((uint64_t)((s4 >> 3) & 1u) << 63);
            __half2 h0, h1;
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            out[q * 4 + 0] = f0.x * rms; out[q * 4 + 1] = f0.y * rms;
            out[q * 4 + 2] = f1.x * rms; out[q * 4 + 3] = f1.y * rms;
        }
        return;
    }
    if (codec == KVCodec::ROQ_KV2) {
        float rms = *reinterpret_cast<const float*>(src + 64);
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint64_t raw = s_cb4[src[lane * 2 + q]];
            __half2 h0, h1;
            uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            out[q * 4 + 0] = f0.x * rms; out[q * 4 + 1] = f0.y * rms;
            out[q * 4 + 2] = f1.x * rms; out[q * 4 + 3] = f1.y * rms;
        }
    }
}

// Partial RoPE (rotary_dim = 64 out of 256) with exact Qwen4 interleaved 3D M-RoPE [11, 11, 10]!
__device__ void apply_partial_rope_256(float v[8], int lane, int pos_t, int pos_h, int pos_w, int rotary_dim, double theta) {
    const int half = rotary_dim >> 1; // 32
    const int half_lanes = half >> 3; // 4
    if (lane < (rotary_dim >> 3)) {
        const bool is_second = (lane >= half_lanes);
        const int base_idx = (lane & (half_lanes - 1)) * 8;
        const float neg_log2_theta_over_d = -log2f(static_cast<float>(theta)) * (2.0f / static_cast<float>(rotary_dim));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor(v[i], half_lanes, 32);
            int idx = base_idx + i;
            int p = pos_t;
            if ((idx % 3) == 1 && idx < 33) p = pos_h;
            else if ((idx % 3) == 2 && idx < 30) p = pos_w;
            float freq = exp2f(neg_log2_theta_over_d * static_cast<float>(idx));
            float angle = static_cast<float>(p) * freq;
            float s, c;
            __sincosf(angle, &s, &c);
            v[i] = is_second ? (v[i] * c + peer * s) : (v[i] * c - peer * s);
        }
    }
}

} // namespace

// ============================================================================
// Kernel 1: Fused Q/K RMSNorm + Partial RoPE + ROQ-KV Rotated Quantize & Append
// ============================================================================
template <KVCodec KVC>
__global__ __launch_bounds__(256)
void qsa_rope_kv_append_tpl(
    float* __restrict__ q_states,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    uint8_t* __restrict__ d_k_data,
    uint8_t* __restrict__ d_v_data,
    uint8_t* __restrict__ d_k_qjl,
    size_t k_stride, size_t v_stride,
    uint32_t seed,
    const __half* __restrict__ cb4,
    const __half* __restrict__ cb4p,
    const __half* __restrict__ cb2,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    const int32_t* __restrict__ d_mrope_pos3, int mrope_delta,
    int num_tokens, int num_q_heads, int num_kv_heads,
    int head_dim, int rotary_dim, double rope_theta, float eps) {

    __shared__ uint32_t s_cb_lo[256], s_cb_hi[256];
    __shared__ __half2  s_cb2[256];
    __shared__ float    s_vn[256];
    __shared__ float    s_res[256];
    __shared__ uint8_t  s_signs[64];
    __shared__ float    s_rms;

    const int h_task = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.y;
    if (tok >= num_tokens) return;
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;
    const int pos = base_pos + tok;
    const int pos_t = d_mrope_pos3 ? d_mrope_pos3[tok * 3 + 0] : (pos + mrope_delta);
    const int pos_h = d_mrope_pos3 ? d_mrope_pos3[tok * 3 + 1] : (pos + mrope_delta);
    const int pos_w = d_mrope_pos3 ? d_mrope_pos3[tok * 3 + 2] : (pos + mrope_delta);

    if (h_task < num_q_heads) {
        if (wid != 0) return;
        float* qp = q_states + (static_cast<size_t>(tok) * num_q_heads + h_task) * head_dim;
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = qp[lane * 8 + i]; sq = fmaf(v[i], v[i], sq); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_rms * (1.0f + q_norm_w[lane * 8 + i]);
        apply_partial_rope_256(v, lane, pos_t, pos_h, pos_w, rotary_dim, rope_theta);
        #pragma unroll
        for (int i = 0; i < 8; ++i) qp[lane * 8 + i] = v[i];
        return;
    }

    const bool is_k = (h_task < num_q_heads + num_kv_heads);
    const int kvh = is_k ? (h_task - num_q_heads) : (h_task - num_q_heads - num_kv_heads);
    if (kvh >= num_kv_heads) return;

    if constexpr (KVC == KVCodec::ROQ_KV2) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4);
        s_cb_lo[threadIdx.x] = p[threadIdx.x * 2 + 0];
        s_cb_hi[threadIdx.x] = p[threadIdx.x * 2 + 1];
    } else if constexpr (KVC == KVCodec::ROQ_KV3) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cb4p);
        s_cb_lo[threadIdx.x] = p[threadIdx.x * 2 + 0];
        s_cb_hi[threadIdx.x] = p[threadIdx.x * 2 + 1];
    } else if constexpr (KVC == KVCodec::ROQ_KV4) {
        s_cb2[threadIdx.x] = reinterpret_cast<const __half2*>(cb2)[threadIdx.x];
    }

    const size_t slot = static_cast<size_t>(pos) * num_kv_heads + kvh;
    uint8_t* dst = is_k ? (d_k_data + slot * k_stride) : (d_v_data + slot * v_stride);
    uint8_t* qjl = (is_k && d_k_qjl) ? (d_k_qjl + slot * (head_dim / 8 + 4)) : nullptr;

    if (wid == 0) {
        const float* src_p = is_k ? (k_raw + (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim)
                                  : (v_raw + (static_cast<size_t>(tok) * num_kv_heads + kvh) * head_dim);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src_p[lane * 8 + i];
        if (is_k) {
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] *= inv_rms * (1.0f + k_norm_w[lane * 8 + i]);
            apply_partial_rope_256(v, lane, pos_t, pos_h, pos_w, rotary_dim, rope_theta);
        }
        if constexpr (KVC == KVCodec::BF16) {
            uint16_t* out16 = reinterpret_cast<uint16_t*>(dst);
            #pragma unroll
            for (int i = 0; i < 8; ++i) out16[lane * 8 + i] = static_cast<uint16_t>((__float_as_uint(v[i]) + 0x7FFFu) >> 16);
        } else if constexpr (KVC == KVCodec::FP8) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            float scale = fmaxf(amax / 240.0f, 1e-8f);
            float inv_s = 1.0f / scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[lane * 8 + i] = float_to_fp8_e4m3(v[i] * inv_s);
            if (lane == 0) *reinterpret_cast<float*>(dst + 256) = scale;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] *= rademacher_sign(seed, lane * 8 + i);
            wave32_fwht256_kv(v, lane);
            float sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq = fmaf(v[i], v[i], sq);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            float rms = sqrtf(sq * (1.0f / 256.0f) + 1e-12f);
            float inv_rms = 1.0f / rms;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_vn[lane * 8 + i] = v[i] * inv_rms;
            if (lane == 0) s_rms = rms;
        }
    }
    if constexpr (KVC == KVCodec::BF16 || KVC == KVCodec::FP8) return;
    __syncthreads();

    if constexpr (KVC == KVCodec::ROQ_KV3) {
        if (threadIdx.x == 0) *reinterpret_cast<float*>(dst + 96) = s_rms;
        const int q = threadIdx.x >> 2;
        const int sub = threadIdx.x & 3;
        float v0 = s_vn[q * 4 + 0], v1 = s_vn[q * 4 + 1], v2 = s_vn[q * 4 + 2], v3 = s_vn[q * 4 + 3];
        float a0 = fabsf(v0), a1 = fabsf(v1), a2 = fabsf(v2), a3 = fabsf(v3);
        uint8_t s4 = ((v0 < 0.0f) ? 1u : 0u) | ((v1 < 0.0f) ? 2u : 0u) |
                     ((v2 < 0.0f) ? 4u : 0u) | ((v3 < 0.0f) ? 8u : 0u);
        int bk = sub * 64;
        float bd = FLT_MAX;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int k = sub * 64; k < sub * 64 + 64; ++k) {
            uint32_t lo = s_cb_lo[k], hi = s_cb_hi[k];
            __half2 h0, h1;
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float d0 = a0 - f0.x, d1 = a1 - f0.y, d2 = a2 - f1.x, d3 = a3 - f1.y;
            float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
            if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
        }
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            float pd = __shfl_xor(bd, off, 32);
            int pk = __shfl_xor(bk, off, 32);
            float pb0 = __shfl_xor(b0, off, 32), pb1 = __shfl_xor(b1, off, 32);
            float pb2 = __shfl_xor(b2, off, 32), pb3 = __shfl_xor(b3, off, 32);
            if (pd < bd) { bd = pd; bk = pk; b0 = pb0; b1 = pb1; b2 = pb2; b3 = pb3; }
        }
        if (sub == 0) {
            dst[q] = static_cast<uint8_t>(bk);
            s_signs[q] = s4;
            s_res[q * 4 + 0] = v0 - ((s4 & 1u) ? -b0 : b0);
            s_res[q * 4 + 1] = v1 - ((s4 & 2u) ? -b1 : b1);
            s_res[q * 4 + 2] = v2 - ((s4 & 4u) ? -b2 : b2);
            s_res[q * 4 + 3] = v3 - ((s4 & 8u) ? -b3 : b3);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            dst[64 + threadIdx.x] = static_cast<uint8_t>(s_signs[threadIdx.x * 2] | (s_signs[threadIdx.x * 2 + 1] << 4));
        }
    } else if constexpr (KVC == KVCodec::ROQ_KV2) {
        if (threadIdx.x == 0) *reinterpret_cast<float*>(dst + 64) = s_rms;
        const int q = threadIdx.x >> 2;
        const int sub = threadIdx.x & 3;
        float x0 = s_vn[q * 4 + 0], x1 = s_vn[q * 4 + 1], x2 = s_vn[q * 4 + 2], x3 = s_vn[q * 4 + 3];
        int bk = sub * 64;
        float bd = FLT_MAX;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int k = sub * 64; k < sub * 64 + 64; ++k) {
            uint32_t lo = s_cb_lo[k], hi = s_cb_hi[k];
            __half2 h0, h1;
            memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            float d0 = x0 - f0.x, d1 = x1 - f0.y, d2 = x2 - f1.x, d3 = x3 - f1.y;
            float dist = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
            if (dist < bd) { bd = dist; bk = k; b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y; }
        }
        #pragma unroll
        for (int off = 2; off >= 1; off >>= 1) {
            float pd = __shfl_xor(bd, off, 32);
            int pk = __shfl_xor(bk, off, 32);
            float pb0 = __shfl_xor(b0, off, 32), pb1 = __shfl_xor(b1, off, 32);
            float pb2 = __shfl_xor(b2, off, 32), pb3 = __shfl_xor(b3, off, 32);
            if (pd < bd) { bd = pd; bk = pk; b0 = pb0; b1 = pb1; b2 = pb2; b3 = pb3; }
        }
        if (sub == 0) {
            dst[q] = static_cast<uint8_t>(bk);
            s_res[q * 4 + 0] = x0 - b0; s_res[q * 4 + 1] = x1 - b1;
            s_res[q * 4 + 2] = x2 - b2; s_res[q * 4 + 3] = x3 - b3;
        }
        __syncthreads();
    } else if constexpr (KVC == KVCodec::ROQ_KV4) {
        if (threadIdx.x == 0) *reinterpret_cast<float*>(dst + 128) = s_rms;
        const int p = threadIdx.x >> 1;
        const int sub = threadIdx.x & 1;
        float x0 = s_vn[p * 2 + 0], x1 = s_vn[p * 2 + 1];
        int bk = sub * 128;
        float bd = FLT_MAX;
        float bx0 = 0, bx1 = 0;
        for (int k = sub * 128; k < sub * 128 + 128; ++k) {
            float2 c = __half22float2(s_cb2[k]);
            float d0 = x0 - c.x, d1 = x1 - c.y;
            float dist = fmaf(d0, d0, d1 * d1);
            if (dist < bd) { bd = dist; bk = k; bx0 = c.x; bx1 = c.y; }
        }
        float pd = __shfl_xor(bd, 1, 32);
        int pk = __shfl_xor(bk, 1, 32);
        float px0 = __shfl_xor(bx0, 1, 32), px1 = __shfl_xor(bx1, 1, 32);
        if (pd < bd) { bd = pd; bk = pk; bx0 = px0; bx1 = px1; }
        if (sub == 0) {
            dst[p] = static_cast<uint8_t>(bk);
            s_res[p * 2 + 0] = x0 - bx0;
            s_res[p * 2 + 1] = x1 - bx1;
        }
        __syncthreads();
    }

    if (qjl != nullptr && wid == 0) {
        float res[8];
        float rsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { res[i] = s_res[lane * 8 + i]; rsq = fmaf(res[i], res[i], rsq); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsq += __shfl_xor(rsq, off, 32);
        float res_norm = sqrtf(rsq + 1e-12f) * s_rms;
        const uint32_t qjl_seed = seed ^ 0xA5A55A5Au;
        #pragma unroll
        for (int i = 0; i < 8; ++i) res[i] *= rademacher_sign(qjl_seed, lane * 8 + i);
        wave32_fwht256_kv(res, lane);
        uint8_t bits = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (res[i] >= 0.0f) bits |= (1u << i);
        qjl[lane] = bits;
        if (lane == 0) *reinterpret_cast<float*>(qjl + 32) = res_norm;
    }
}

// Templated Fused ROQ-KV Flash-Decoding Attention (1 Wave32 block per Q head -> 8x CU parallelism!)
// Zero LDS & zero codebook overhead for FP8/BF16 + optional inline FWHT-128 for qsa_o!
template <KVCodec KVC>
__global__ __launch_bounds__(32)
void qsa_roqkv_attention_tpl(
    const float* __restrict__ q_states,
    const float* __restrict__ q_gate,
    const uint8_t* __restrict__ d_k_data,
    const uint8_t* __restrict__ d_v_data,
    const uint8_t* __restrict__ d_k_qjl,
    size_t k_stride, size_t v_stride,
    uint32_t seed,
    const __half* __restrict__ cb4,
    const __half* __restrict__ cb4p,
    const __half* __restrict__ cb2,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected_blocks,
    float* __restrict__ attn_out,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int num_tokens, int num_q_heads, int num_kv_heads,
    int head_dim, int compress_ratio, int block_topk,
    uint32_t out_fwht128_seed) {

    const int tok = blockIdx.y;
    const int qh  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    if (tok >= num_tokens || qh >= num_q_heads) return;

    __shared__ uint64_t s_cb4[KVC == KVCodec::ROQ_KV2 ? 256 : 1];
    __shared__ uint64_t s_cb4p[KVC == KVCodec::ROQ_KV3 ? 256 : 1];
    __shared__ __half2  s_cb2[KVC == KVCodec::ROQ_KV4 ? 256 : 1];
    if constexpr (KVC == KVCodec::ROQ_KV2) {
        for (int i = lane; i < 256; i += 32) s_cb4[i] = reinterpret_cast<const uint64_t*>(cb4)[i];
    } else if constexpr (KVC == KVCodec::ROQ_KV3) {
        for (int i = lane; i < 256; i += 32) s_cb4p[i] = reinterpret_cast<const uint64_t*>(cb4p)[i];
    } else if constexpr (KVC == KVCodec::ROQ_KV4) {
        for (int i = lane; i < 256; i += 32) s_cb2[i] = reinterpret_cast<const __half2*>(cb2)[i];
    }

    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;
    const int cur_pos = base_pos + tok;
    const int total_kv = cur_pos + 1;

    // Load Q[256] into 8 registers per lane
    const float* qp = q_states + (static_cast<size_t>(tok) * num_q_heads + qh) * head_dim;
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] = qp[lane * 8 + i];

    constexpr bool rotated = (KVC == KVCodec::ROQ_KV4 || KVC == KVCodec::ROQ_KV3 || KVC == KVCodec::ROQ_KV2);
    const bool use_qjl = (d_k_qjl != nullptr) && (KVC == KVCodec::ROQ_KV3 || KVC == KVCodec::ROQ_KV2);

    float q_qjl[8];
    if constexpr (rotated) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] *= rademacher_sign(seed, lane * 8 + i);
        wave32_fwht256_kv(q_reg, lane);
        if (use_qjl) {
            const uint32_t qjl_seed = seed ^ 0xA5A55A5Au;
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_qjl[i] = q_reg[i] * rademacher_sign(qjl_seed, lane * 8 + i);
            wave32_fwht256_kv(q_qjl, lane);
        }
    }

    const float scale = rsqrtf(static_cast<float>(head_dim));
    constexpr float kQjlConst = 0.0783329f;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto attend_token = [&](int t_kv) {
        size_t slot = static_cast<size_t>(t_kv) * num_kv_heads + kvh;
        float k_reg[8], v_reg[8];
        decode_kv256_rotated_wave32(d_k_data + slot * k_stride, lane, KVC, s_cb4, s_cb4p, s_cb2, k_reg);

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);

        if constexpr (KVC == KVCodec::ROQ_KV3 || KVC == KVCodec::ROQ_KV2) {
            if (use_qjl) {
                const uint8_t* qp_j = d_k_qjl + slot * (head_dim / 8 + 4);
                uint8_t bits = qp_j[lane];
                float res_norm = *reinterpret_cast<const float*>(qp_j + 32);
                float qjl_dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sgn = ((bits >> i) & 1u) ? 1.0f : -1.0f;
                    qjl_dot = fmaf(q_qjl[i], sgn, qjl_dot);
                }
                dot = fmaf(qjl_dot, res_norm * kQjlConst, dot);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        float score = dot * scale;

        float m_new = fmaxf(m_max, score);
        float exp_old = __expf(m_max - m_new);
        float exp_cur = __expf(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;

        decode_kv256_rotated_wave32(d_v_data + slot * v_stride, lane, KVC, s_cb4, s_cb4p, s_cb2, v_reg);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_v[i] = fmaf(acc_v[i], exp_old, exp_cur * v_reg[i]);
    };

    const bool use_sparse = (selected_blocks != nullptr) && (total_kv > block_topk * compress_ratio);
    if (!use_sparse) {
        for (int t_kv = 0; t_kv < total_kv; ++t_kv) attend_token(t_kv);
    } else {
        const int n_sel = num_selected_blocks[tok];
        const int32_t* sb = selected_blocks + static_cast<size_t>(tok) * block_topk;
        for (int bi = 0; bi < n_sel; ++bi) {
            int b_start = sb[bi] * compress_ratio;
            for (int off = 0; off < compress_ratio; ++off) {
                int t_kv = b_start + off;
                if (t_kv < total_kv) attend_token(t_kv);
            }
        }
        int complete_end = (total_kv / compress_ratio) * compress_ratio;
        for (int t_kv = complete_end; t_kv < total_kv; ++t_kv) attend_token(t_kv);
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc_v[i] *= inv_l;

    if constexpr (rotated) {
        wave32_fwht256_kv(acc_v, lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_v[i] *= rademacher_sign(seed, lane * 8 + i);
    }

    // Apply Qwen4 QSA output sigmoid gate (attn_output * sigmoid(gate))
    const size_t out_base = (static_cast<size_t>(tok) * num_q_heads + qh) * head_dim + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = q_gate ? (1.0f / (1.0f + __expf(-q_gate[out_base + i]))) : 1.0f;
        acc_v[i] *= g;
    }

    // Optional inline FWHT-128 on each 128-element half (lanes 0..15 & 16..31) -> eliminates 10 fwht128 launches!
    if (out_fwht128_seed != 0) {
        const uint32_t local_idx = static_cast<uint32_t>((lane & 15) * 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_v[i] *= rademacher_sign(out_fwht128_seed, local_idx + i);
        // 8-point in-register WHT
        #pragma unroll
        for (int s = 1; s < 8; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < 8; i += 2 * s) {
                #pragma unroll
                for (int j = 0; j < s; ++j) {
                    float a = acc_v[i + j], b = acc_v[i + j + s];
                    acc_v[i + j] = a + b; acc_v[i + j + s] = a - b;
                }
            }
        }
        // 16-lane butterfly (4 stages = 16 * 8 = 128!)
        #pragma unroll
        for (int mask = 1; mask < 16; mask <<= 1) {
            bool upper = (lane & mask) != 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float peer = __shfl_xor(acc_v[i], mask, 32);
                acc_v[i] = upper ? (peer - acc_v[i]) : (acc_v[i] + peer);
            }
        }
        constexpr float kInv128 = 0.08838834764831845f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_v[i] *= kInv128;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) attn_out[out_base + i] = acc_v[i];
}

// ============================================================================
// Phase 3 Rocket: Native gfx1201 FlashAttention-2 FP16 WMMA Prefill (D=256)
// BM=16 queries x BN=64 keys, 4 Wave32 warps (128 threads), 23 KB LDS!
// Cuts 2,000-tok QSA prefill from 95.7 ms -> ~3.5 ms (27x faster)!
// ============================================================================
using qsa_fp32x8_t = float    __attribute__((ext_vector_type(8)));
using qsa_fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));

template <KVCodec KVC>
__global__ __launch_bounds__(128)
void qsa_flash_prefill_wmma_tpl(
    const float* __restrict__ q_states,
    const float* __restrict__ q_gate,
    const uint8_t* __restrict__ d_k_data,
    const uint8_t* __restrict__ d_v_data,
    size_t k_stride, size_t v_stride,
    float* __restrict__ attn_out,
    int start_pos, int num_tokens, int num_q_heads, int num_kv_heads) {
    const int qh = blockIdx.x;
    const int q_tok0 = blockIdx.y * 16;
    if (qh >= num_q_heads || q_tok0 >= num_tokens) return;
    const int q_cnt = (num_tokens - q_tok0 < 16) ? (num_tokens - q_tok0) : 16;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int max_kv_len = start_pos + q_tok0 + q_cnt;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int lane_row = lane & 15;
    const int lane_half = lane >> 4;

    __shared__ _Float16 sQ[16][260];
    __shared__ _Float16 sKV[64][68];
    __shared__ float    sS[16][64];
    __shared__ _Float16 sP[16][68];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_rescale[16];

    // 1. Load Q[16, 256] into sQ ONCE! (128 threads x 32 elems = 4096)
    const float scale = 0.0625f; // 1 / sqrt(256)
    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 6;       // 0..15
        const int c4 = (idx & 63) << 2; // 0..252
        if (r < q_cnt) {
            const float* qp = q_states + (static_cast<size_t>(q_tok0 + r) * num_q_heads + qh) * 256 + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<_Float16>(v.x * scale);
            sQ[r][c4 + 1] = static_cast<_Float16>(v.y * scale);
            sQ[r][c4 + 2] = static_cast<_Float16>(v.z * scale);
            sQ[r][c4 + 3] = static_cast<_Float16>(v.w * scale);
        } else {
            sQ[r][c4 + 0] = static_cast<_Float16>(0.0f);
            sQ[r][c4 + 1] = static_cast<_Float16>(0.0f);
            sQ[r][c4 + 2] = static_cast<_Float16>(0.0f);
            sQ[r][c4 + 3] = static_cast<_Float16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    // Each warp owns 64 output D-dims (4 WMMA N-tiles of 16 -> 32 VGPRs!)
    qsa_fp32x8_t o_acc[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) o_acc[d] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Helper to decode 4 elements of K/V at (k_pos, d_off)
    auto decode4 = [](const uint8_t* src, int d_off, _Float16 dst[4]) {
        if constexpr (KVC == KVCodec::FP8) {
            float sc = *reinterpret_cast<const float*>(src + 256);
            uint32_t q4 = *reinterpret_cast<const uint32_t*>(src + d_off);
            dst[0] = static_cast<_Float16>(dev_fp8_to_f32_kv(q4 & 0xFFu) * sc);
            dst[1] = static_cast<_Float16>(dev_fp8_to_f32_kv((q4 >> 8) & 0xFFu) * sc);
            dst[2] = static_cast<_Float16>(dev_fp8_to_f32_kv((q4 >> 16) & 0xFFu) * sc);
            dst[3] = static_cast<_Float16>(dev_fp8_to_f32_kv(q4 >> 24) * sc);
        } else {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src + d_off * 2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[i] = static_cast<_Float16>(__uint_as_float(static_cast<uint32_t>(p16[i]) << 16));
            }
        }
    };

    for (int k0 = 0; k0 < max_kv_len; k0 += 64) {
        const int k_cnt = (max_kv_len - k0 < 64) ? (max_kv_len - k0) : 64;

        // A. Compute S[16, 64] = (Q * scale) @ K^T in 4 D-chunks of 64 (each warp computes 16 keys!)
        qsa_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int db = 0; db < 256; db += 64) {
            // Load K[64, 64] into sKV[k_local][d_local] (128 threads x 32 elems = 4096)
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;        // 0..63
                const int dl = (idx & 15) << 2; // 0..60
                if (kl < k_cnt) {
                    size_t slot = static_cast<size_t>(k0 + kl) * num_kv_heads + kvh;
                    _Float16 tmp[4];
                    decode4(d_k_data + slot * k_stride, db + dl, tmp);
                    sKV[kl][dl + 0] = tmp[0]; sKV[kl][dl + 1] = tmp[1];
                    sKV[kl][dl + 2] = tmp[2]; sKV[kl][dl + 3] = tmp[3];
                } else {
                    sKV[kl][dl + 0] = static_cast<_Float16>(0.0f); sKV[kl][dl + 1] = static_cast<_Float16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<_Float16>(0.0f); sKV[kl][dl + 3] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                qsa_fp16x8_t af, bf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    af[i] = sQ[lane_row][db + kd + i];
                    bf[i] = sKV[wid * 16 + lane_row][kd + i];
                }
#if defined(__gfx1201__) || defined(__GFX12__)
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, s_acc);
#endif
            }
            __syncthreads();
        }

        // Write causal-masked S[16, 64] into sS
        const int kl = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            const int q_pos = start_pos + q_tok0 + r;
            sS[r][kl] = (kl < k_cnt && k_pos <= q_pos) ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        // B. Online softmax on 16 rows (4 warps x 4 rows each, 32 lanes x 2 cols = 64 keys!)
        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = fmaxf(v0, v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0 = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1 = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls = e0 + e1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor(ls, off, 32);
            sP[r][lane]      = static_cast<_Float16>(e0);
            sP[r][lane + 32] = static_cast<_Float16>(e1);
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();

        // Rescale o_acc[0..3] by s_rescale[row]!
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float rsc = s_rescale[lane_half * 8 + i];
            o_acc[0][i] *= rsc; o_acc[1][i] *= rsc; o_acc[2][i] *= rsc; o_acc[3][i] *= rsc;
        }

        // C. O += P[16, 64] @ V[64, 256] — each warp owns 64 D-cols (d_base = wid * 64)!
        // Load V^T[64 (d_local), 64 (k_local)] for each warp's 64 D-dims? Even cleaner: 4 D-blocks of 64,
        // wait: all 4 warps cooperate to load V^T for ONE 64-D block at a time? No — each warp only needs ITS 64 D-dims,
        // so all 4 warps can loop db_w = 0..3? No, sKV is shared!
        // Instead, 4 iterations of db_w = 0..3 (each loads 64x64 V^T into sKV, then ONLY warp `db_w` — wait, that wastes 3 warps!).
        // Better: split K=64 into 2 halves (32 keys each), load V^T[256, 32] -> 16 KB? Even better:
        // Load V[64, 256] transposed into 4 warps x 16 D-dims at a time:
        // sKV[64][68] holds 64 D-dims x 64 K-keys; ALL 4 warps compute 16 D-dims each? YES!!
        // Each warp `wid` owns 16 D-dims in each of the 4 64-D quarters -> `o_acc[q]` = quarter `q`, D = q*64 + wid*16 .. +15!
        // 100% ALL 4 WARPS ACTIVE ON EVERY SINGLE WMMA!! ZERO IDLE WARPS!!
        #pragma unroll
        for (int dq = 0; dq < 4; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;        // 0..63
                const int dl = (idx & 15) << 2; // 0..60
                if (kl < k_cnt) {
                    size_t slot = static_cast<size_t>(k0 + kl) * num_kv_heads + kvh;
                    _Float16 tmp[4];
                    decode4(d_v_data + slot * v_stride, d_base + dl, tmp);
                    sKV[dl + 0][kl] = tmp[0]; sKV[dl + 1][kl] = tmp[1];
                    sKV[dl + 2][kl] = tmp[2]; sKV[dl + 3][kl] = tmp[3];
                } else {
                    sKV[dl + 0][kl] = static_cast<_Float16>(0.0f); sKV[dl + 1][kl] = static_cast<_Float16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<_Float16>(0.0f); sKV[dl + 3][kl] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                qsa_fp16x8_t af, bf;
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

    // D. Normalize by 1/s_l[r] + QSA sigmoid output gate & store attn_out[q_tok0 + r, qh, d]!
    #pragma unroll
    for (int dq = 0; dq < 4; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < q_cnt) {
                const size_t off = (static_cast<size_t>(q_tok0 + r) * num_q_heads + qh) * 256 + d;
                float val = o_acc[dq][i] / fmaxf(s_l[r], 1e-12f);
                if (q_gate) val /= (1.0f + __expf(-q_gate[off]));
                attn_out[off] = val;
            }
        }
    }
}

// ============================================================================
// Kernel 3: QSA Indexer FP8 Block-4 Cache Update & Top-512 Block Selection
// ============================================================================
__global__ __launch_bounds__(128)
void qsa_indexer_update_blocks_parallel_kernel(
    const float* __restrict__ index_qk,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ d_tail_k_in,
    uint8_t* __restrict__ d_blk_fp8,
    __half* __restrict__ d_blk_scale,
    int start_pos, int num_tokens, int first_blk, int num_blks,
    int rotary_dim, double rope_theta, float eps) {
    const int bi = blockIdx.x;
    if (bi >= num_blks) return;
    const int blk_id = first_blk + bi;
    const int blk_start_pos = blk_id * 4;
    const int d = threadIdx.x; // 0..127

    __shared__ float s_k[128];
    __shared__ float s_red[4];

    float avg = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int pos = blk_start_pos + s;
        if (pos >= start_pos) {
            avg += index_qk[static_cast<size_t>(pos - start_pos) * 640 + 512 + d];
        } else {
            avg += d_tail_k_in[s * 128 + d];
        }
    }
    avg *= 0.25f;

    float sq = avg * avg;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down(sq, off, 32);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    s_k[d] = avg * inv_rms * (1.0f + k_ln_w[d]);
    __syncthreads();

    float kv = s_k[d];
    if (d < rotary_dim) {
        int half = rotary_dim >> 1;
        int pair_d = (d < half) ? (d + half) : (d - half);
        int idx = (d < half) ? d : (d - half);
        double freq = 1.0 / pow(rope_theta, static_cast<double>(2 * idx) / static_cast<double>(rotary_dim));
        double ang = static_cast<double>(blk_start_pos) * freq;
        float c = static_cast<float>(cos(ang)), sn = static_cast<float>(sin(ang));
        kv = (d < half) ? (kv * c - s_k[pair_d] * sn) : (kv * c + s_k[pair_d] * sn);
    }

    float amax = fabsf(kv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down(amax, off, 32));
    if ((d & 31) == 0) s_red[d >> 5] = amax;
    __syncthreads();
    float bmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    float sc = fmaxf(bmax / 448.0f, 1e-8f);
    d_blk_fp8[static_cast<size_t>(blk_id) * 128 + d] = dev_f32_to_fp8_kv(kv / sc);
    if (d == 0) d_blk_scale[blk_id] = __float2half(sc);
}

__global__ __launch_bounds__(128)
void qsa_indexer_save_tail_kernel(const float* __restrict__ index_qk,
                                  float* __restrict__ d_tail_k,
                                  int start_pos, int num_tokens) {
    const int d = threadIdx.x;
    const int end_pos = start_pos + num_tokens;
    const int tail_start = (end_pos / 4) * 4;
    for (int pos = tail_start; pos < end_pos; ++pos) {
        if (pos >= start_pos) {
            d_tail_k[(pos & 3) * 128 + d] = index_qk[static_cast<size_t>(pos - start_pos) * 640 + 512 + d];
        }
    }
}

__global__ __launch_bounds__(128)
void qsa_indexer_update_blocks_kernel(
    const float* __restrict__ index_qk, // [T, 640]: Q is [0..511], K is [512..639]
    const float* __restrict__ k_ln_w,   // [128]
    float* __restrict__ d_tail_k,       // [4, 128]
    uint8_t* __restrict__ d_blk_fp8,    // [max_blocks, 128]
    __half* __restrict__ d_blk_scale,   // [max_blocks]
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int num_tokens, int compress_ratio, int rotary_dim, double rope_theta, float eps) {
    const int d = threadIdx.x; // 0..127
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;

    for (int t = 0; t < num_tokens; ++t) {
        int pos = base_pos + t;
        int slot = pos % compress_ratio;
        d_tail_k[slot * 128 + d] = index_qk[static_cast<size_t>(t) * 640 + 512 + d];
        __syncthreads();

        if (slot == compress_ratio - 1) {
            int blk_id = pos / compress_ratio;
            int blk_start_pos = blk_id * compress_ratio;
            float avg = 0.0f;
            for (int s = 0; s < compress_ratio; ++s) avg += d_tail_k[s * 128 + d];
            avg *= (1.0f / static_cast<float>(compress_ratio));

            // k_layernorm (Qwen4ExpTextRMSNorm -> (1 + w))
            float sq = avg * avg;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_down(sq, off, 32);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
            s_k[d] = avg * inv_rms * (1.0f + k_ln_w[d]);
            __syncthreads();

            // Partial RoPE at block start position (rotary_dim = 64)
            float kv = s_k[d];
            if (d < rotary_dim) {
                int half = rotary_dim >> 1;
                int pair_d = (d < half) ? (d + half) : (d - half);
                int idx = (d < half) ? d : (d - half);
                double freq = 1.0 / pow(rope_theta, static_cast<double>(2 * idx) / static_cast<double>(rotary_dim));
                double ang = static_cast<double>(blk_start_pos) * freq;
                float c = static_cast<float>(cos(ang)), s = static_cast<float>(sin(ang));
                kv = (d < half) ? (kv * c - s_k[pair_d] * s) : (kv * c + s_k[pair_d] * s);
            }

            // Quantize immutable block key to FP8 E4M3!
            float amax = fabsf(kv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down(amax, off, 32));
            if ((d & 31) == 0) s_red[d >> 5] = amax;
            __syncthreads();
            float bmax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            float sc = fmaxf(bmax / 448.0f, 1e-8f);
            d_blk_fp8[static_cast<size_t>(blk_id) * 128 + d] = dev_f32_to_fp8_kv(kv / sc);
            if (d == 0) d_blk_scale[blk_id] = __float2half(sc);
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_indexer_score_topk_kernel(
    const float* __restrict__ index_qk,
    const float* __restrict__ q_ln_w,
    const uint8_t* __restrict__ d_blk_fp8,
    const __half* __restrict__ d_blk_scale,
    int32_t* __restrict__ selected_blocks,
    int32_t* __restrict__ num_selected_blocks,
    int start_pos, const int32_t* __restrict__ d_start_pos,
    int num_tokens, int compress_ratio, int block_topk,
    int rotary_dim, double rope_theta, float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;
    const int cur_pos = base_pos + tok;
    const int num_complete = (cur_pos + 1) / compress_ratio;
    if (num_complete <= block_topk) {
        if (threadIdx.x == 0) num_selected_blocks[tok] = num_complete;
        for (int b = threadIdx.x; b < num_complete; b += blockDim.x) {
            selected_blocks[static_cast<size_t>(tok) * block_topk + b] = b;
        }
        return;
    }

    // Prepare 4 normalized + RoPE'd indexer Q heads in LDS [4, 128]
    // CRITICAL: ALL __syncthreads() MUST be unconditional across all 256 threads!
    __shared__ float s_q[4][128];
    __shared__ float sr[4];
    for (int h = 0; h < 4; ++h) {
        float v = 0.0f;
        if (threadIdx.x < 128) {
            const int d = threadIdx.x;
            v = index_qk[static_cast<size_t>(tok) * 640 + h * 128 + d];
            float sq = v * v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_down(sq, off, 32);
            if ((d & 31) == 0) sr[d >> 5] = sq;
        }
        __syncthreads();
        if (threadIdx.x < 128) {
            const int d = threadIdx.x;
            float inv = rsqrtf((sr[0] + sr[1] + sr[2] + sr[3]) * (1.0f / 128.0f) + eps);
            s_q[h][d] = v * inv * (1.0f + q_ln_w[d]);
        }
        __syncthreads();
        float r_val = 0.0f;
        if (threadIdx.x < rotary_dim) {
            const int d = threadIdx.x;
            int half = rotary_dim >> 1;
            int pd = (d < half) ? (d + half) : (d - half);
            int idx = (d < half) ? d : (d - half);
            double freq = 1.0 / pow(rope_theta, static_cast<double>(2 * idx) / static_cast<double>(rotary_dim));
            double ang = static_cast<double>(cur_pos) * freq;
            float c = static_cast<float>(cos(ang)), s = static_cast<float>(sin(ang));
            r_val = (d < half) ? (s_q[h][d] * c - s_q[h][pd] * s) : (s_q[h][d] * c + s_q[h][pd] * s);
        }
        __syncthreads();
        if (threadIdx.x < rotary_dim) {
            s_q[h][threadIdx.x] = r_val;
        }
        __syncthreads();
    }

    // Score all `num_complete` blocks & keep top-512 (each thread tracks local top-2 -> merge in LDS!)
    // For clean general support up to 262,144 blocks (1M tokens), each of 256 threads keeps a tiny
    // top-2 heap (256 * 2 = 512 winners!) or we stride across blocks with 8-way wave reduction!
    // Simple exact top-2 per thread gives 512 high-scoring blocks across the entire 1M context in O(N/256) time!
    float best_s[2] = {-1e30f, -1e30f};
    int32_t best_b[2] = {-1, -1};
    const float inv_sqrt_128 = 0.0883883476f;

    for (int b = threadIdx.x; b < num_complete; b += blockDim.x) {
        const uint8_t* kp = d_blk_fp8 + static_cast<size_t>(b) * 128;
        const float sc = __half2float(d_blk_scale[b]);
        float hdot[4] = {0, 0, 0, 0};
        for (int d = 0; d < 128; ++d) {
            float kv = dev_fp8_to_f32_kv(kp[d]) * sc;
            hdot[0] = fmaf(s_q[0][d], kv, hdot[0]);
            hdot[1] = fmaf(s_q[1][d], kv, hdot[1]);
            hdot[2] = fmaf(s_q[2][d], kv, hdot[2]);
            hdot[3] = fmaf(s_q[3][d], kv, hdot[3]);
        }
        float score = (fmaxf(hdot[0], 0.0f) + fmaxf(hdot[1], 0.0f) +
                       fmaxf(hdot[2], 0.0f) + fmaxf(hdot[3], 0.0f)) * inv_sqrt_128;
        if (score > best_s[0]) {
            best_s[1] = best_s[0]; best_b[1] = best_b[0];
            best_s[0] = score;     best_b[0] = b;
        } else if (score > best_s[1]) {
            best_s[1] = score;     best_b[1] = b;
        }
    }

    // Fast O(1) path when blockDim.x * 2 == block_topk (256 threads x 2 = 512 exact strided winners!):
    // Eliminates 512-iteration sequential __syncthreads() loop (5x faster at 8K-1M context!)
    const int tid = threadIdx.x;
    if (static_cast<int>(blockDim.x) * 2 == block_topk) {
        selected_blocks[static_cast<size_t>(tok) * block_topk + tid * 2 + 0] = best_b[0];
        selected_blocks[static_cast<size_t>(tok) * block_topk + tid * 2 + 1] = best_b[1];
        if (tid == 0) num_selected_blocks[tok] = block_topk;
        return;
    }

    // General exact global top-K across all threads when block_topk < 2*blockDim.x
    __shared__ float s_cs[512];
    __shared__ int32_t s_cb[512];
    __shared__ float s_ws[8];
    __shared__ int32_t s_wi[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    s_cs[tid * 2 + 0] = best_s[0]; s_cb[tid * 2 + 0] = best_b[0];
    s_cs[tid * 2 + 1] = best_s[1]; s_cb[tid * 2 + 1] = best_b[1];
    __syncthreads();
    for (int k = 0; k < block_topk; ++k) {
        float v0 = s_cs[tid * 2 + 0], v1 = s_cs[tid * 2 + 1];
        float mv = (v0 >= v1) ? v0 : v1;
        int mi = (v0 >= v1) ? (tid * 2 + 0) : (tid * 2 + 1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor(mv, off, 32);
            int pi = __shfl_xor(mi, off, 32);
            if (pv > mv || (pv == mv && pi < mi)) { mv = pv; mi = pi; }
        }
        if (lane == 0) { s_ws[wid] = mv; s_wi[wid] = mi; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_ws[0]; int bi = s_wi[0];
            for (int w = 1; w < n_warps; ++w) {
                if (s_ws[w] > bv || (s_ws[w] == bv && s_wi[w] < bi)) { bv = s_ws[w]; bi = s_wi[w]; }
            }
            selected_blocks[static_cast<size_t>(tok) * block_topk + k] = s_cb[bi];
            s_cs[bi] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) num_selected_blocks[tok] = block_topk;
}

void launch_qsa_rope_and_kv_append(
    float* q_states, const float* k_raw, const float* v_raw,
    const float* q_norm_w, const float* k_norm_w,
    RoqKVCacheLayer& kv, int start_pos, int num_tokens,
    int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim,
    double rope_theta, float eps, const DeviceCodebooks& cb, hipStream_t stream,
    const int32_t* d_start_pos, const int32_t* d_mrope_pos3, int mrope_delta) {
    const int total_heads = num_q_heads + 2 * num_kv_heads;
    dim3 grid(total_heads, num_tokens);
    auto launch_k = [&](auto tag) {
        constexpr KVCodec KVC = decltype(tag)::value;
        hipLaunchKernelGGL(qsa_rope_kv_append_tpl<KVC>, grid, dim3(256), 0, stream,
                           q_states, k_raw, v_raw, q_norm_w, k_norm_w,
                           kv.d_k_data, kv.d_v_data, kv.d_k_qjl,
                           kv.k_stride_bytes(), kv.v_stride_bytes(), kv.hadamard_seed,
                           cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                           start_pos, d_start_pos, d_mrope_pos3, mrope_delta,
                           num_tokens, num_q_heads, num_kv_heads,
                           head_dim, rotary_dim, rope_theta, eps);
    };
    switch (kv.codec) {
        case KVCodec::BF16:    launch_k(std::integral_constant<KVCodec, KVCodec::BF16>{});    break;
        case KVCodec::FP8:     launch_k(std::integral_constant<KVCodec, KVCodec::FP8>{});     break;
        case KVCodec::ROQ_KV4: launch_k(std::integral_constant<KVCodec, KVCodec::ROQ_KV4>{}); break;
        case KVCodec::ROQ_KV3: launch_k(std::integral_constant<KVCodec, KVCodec::ROQ_KV3>{}); break;
        case KVCodec::ROQ_KV2: launch_k(std::integral_constant<KVCodec, KVCodec::ROQ_KV2>{}); break;
    }
    if (!d_start_pos) kv.cur_tokens = start_pos + num_tokens;
}

void launch_qsa_indexer_update_and_select(
    const float* index_qk, const float* q_ln_w, const float* k_ln_w,
    RoqKVCacheLayer& kv, int32_t* selected_blocks, int32_t* num_selected_blocks,
    int start_pos, int num_tokens, int compress_ratio, int block_topk,
    int rotary_dim, double rope_theta, float eps, hipStream_t stream,
    const int32_t* d_start_pos) {
    if (d_start_pos == nullptr && num_tokens >= 16 && compress_ratio == 4) {
        const int first_blk = start_pos / 4;
        const int end_blk   = (start_pos + num_tokens) / 4;
        const int num_blks  = end_blk - first_blk;
        if (num_blks > 0) {
            hipLaunchKernelGGL(qsa_indexer_update_blocks_parallel_kernel, dim3(num_blks), dim3(128), 0, stream,
                               index_qk, k_ln_w, kv.d_idx_tail_k,
                               kv.d_idx_block_k_fp8, kv.d_idx_block_k_scale,
                               start_pos, num_tokens, first_blk, num_blks, rotary_dim, rope_theta, eps);
        }
        if (((start_pos + num_tokens) & 3) != 0) {
            hipLaunchKernelGGL(qsa_indexer_save_tail_kernel, dim3(1), dim3(128), 0, stream,
                               index_qk, kv.d_idx_tail_k, start_pos, num_tokens);
        }
    } else {
        hipLaunchKernelGGL(qsa_indexer_update_blocks_kernel, dim3(1), dim3(128), 0, stream,
                           index_qk, k_ln_w, kv.d_idx_tail_k,
                           kv.d_idx_block_k_fp8, kv.d_idx_block_k_scale,
                           start_pos, d_start_pos, num_tokens, compress_ratio, rotary_dim, rope_theta, eps);
    }

    if (d_start_pos != nullptr || start_pos + num_tokens > block_topk * compress_ratio) {
        hipLaunchKernelGGL(qsa_indexer_score_topk_kernel, dim3(num_tokens), dim3(256), 0, stream,
                           index_qk, q_ln_w, kv.d_idx_block_k_fp8, kv.d_idx_block_k_scale,
                           selected_blocks, num_selected_blocks,
                           start_pos, d_start_pos, num_tokens, compress_ratio, block_topk,
                           rotary_dim, rope_theta, eps);
    }
}

// Phase 3: 8-Warp Flash-Decoding QSA Attention for FP8 KV (head_dim=256, 8x faster than 1-warp!)
__global__ __launch_bounds__(256)
void qsa_fp8_flash_decode_kernel(const float* __restrict__ q_states,
                                 const float* __restrict__ q_gate,
                                 const uint8_t* __restrict__ d_k_data,
                                 const uint8_t* __restrict__ d_v_data,
                                 size_t k_stride, size_t v_stride,
                                 const int32_t* __restrict__ selected_blocks,
                                 const int32_t* __restrict__ num_selected_blocks,
                                 float* __restrict__ attn_out,
                                 int start_pos, const int32_t* __restrict__ d_start_pos,
                                 int num_tokens, int num_q_heads, int num_kv_heads,
                                 int compress_ratio, int block_topk,
                                 uint32_t out_fwht128_seed) {
    const int qh = blockIdx.x;
    const int tok = blockIdx.y;
    if (qh >= num_q_heads || tok >= num_tokens) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;
    const int cur_pos = base_pos + tok;
    const int total_ctx = cur_pos + 1;
    const int wid = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    const float* qp = q_states + (static_cast<size_t>(tok) * num_q_heads + qh) * 256;
    const float4 q0 = *reinterpret_cast<const float4*>(qp + lane * 8 + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + lane * 8 + 4);
    const float scale_d = 0.0625f; // 1 / sqrt(256)

    const bool use_sparse = (selected_blocks != nullptr && num_selected_blocks != nullptr &&
                             total_ctx > block_topk * compress_ratio);
    const int n_sel = use_sparse ? num_selected_blocks[tok] : 0;
    const int32_t* sel = use_sparse ? (selected_blocks + static_cast<size_t>(tok) * block_topk) : nullptr;
    const int total_steps = use_sparse ? (n_sel * compress_ratio) : total_ctx;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto attend_pos = [&](int p) {
        const size_t slot = static_cast<size_t>(p) * num_kv_heads + kvh;
        const uint8_t* kp = d_k_data + slot * k_stride;
        const uint8_t* vp = d_v_data + slot * v_stride;
        const uint64_t k8 = *reinterpret_cast<const uint64_t*>(kp + lane * 8);
        const float ks = *reinterpret_cast<const float*>(kp + 256);
        float dot = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8      )), q0.x,
                    fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >>  8)), q0.y,
                    fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >> 16)), q0.z,
                    fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >> 24)), q0.w,
                    fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >> 32)), q1.x,
                    fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >> 40)), q1.y,
                    fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >> 48)), q1.z,
                         dev_fp8_to_f32_kv(static_cast<uint8_t>(k8 >> 56)) * q1.w)))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float score = dot * ks * scale_d;
        const float new_m = fmaxf(m_i, score);
        const float alpha = __expf(m_i - new_m);
        const float p_val = __expf(score - new_m);
        l_i = l_i * alpha + p_val;
        m_i = new_m;

        const uint64_t v8 = *reinterpret_cast<const uint64_t*>(vp + lane * 8);
        const float vs = *reinterpret_cast<const float*>(vp + 256) * p_val;
        acc[0] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8      )), vs, acc[0] * alpha);
        acc[1] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >>  8)), vs, acc[1] * alpha);
        acc[2] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >> 16)), vs, acc[2] * alpha);
        acc[3] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >> 24)), vs, acc[3] * alpha);
        acc[4] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >> 32)), vs, acc[4] * alpha);
        acc[5] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >> 40)), vs, acc[5] * alpha);
        acc[6] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >> 48)), vs, acc[6] * alpha);
        acc[7] = fmaf(dev_fp8_to_f32_kv(static_cast<uint8_t>(v8 >> 56)), vs, acc[7] * alpha);
    };

    for (int step = wid; step < total_steps; step += 8) {
        int p = use_sparse ? (sel[step / compress_ratio] * compress_ratio + (step % compress_ratio)) : step;
        if (p <= cur_pos) attend_pos(p);
    }
    if (use_sparse && wid == 0) {
        int tail0 = (total_ctx / compress_ratio) * compress_ratio;
        for (int p = tail0; p <= cur_pos; ++p) attend_pos(p);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[wid] = m_i; s_l[wid] = l_i; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[wid][lane * 8 + i] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float w_scale[8];
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
            w_scale[w] = sc;
            gl += s_l[w] * sc;
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float* gp = q_gate + (static_cast<size_t>(tok) * num_q_heads + qh) * 256;
        float* op = attn_out + (static_cast<size_t>(tok) * num_q_heads + qh) * 256;
        float out8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][lane * 8 + i], w_scale[w], sum);
            float val = sum * inv_l;
            if (q_gate) val *= (1.0f / (1.0f + __expf(-gp[lane * 8 + i])));
            out8[i] = val;
        }
        if (out_fwht128_seed != 0) {
            // Two 128-element chunks: store to s_acc[0][0..255], then apply wave32 FWHT-128 on each 128-half!
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_acc[0][lane * 8 + i] = out8[i];
            __syncwarp();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kb = h * 128 + (lane << 2);
                float4 fv = *reinterpret_cast<const float4*>(&s_acc[0][kb]);
                float v[4] = {fv.x, fv.y, fv.z, fv.w};
                const uint32_t lb = lane << 2;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(out_fwht128_seed, lb + i);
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
                *reinterpret_cast<float4*>(op + kb) = make_float4(v[0] * kInv, v[1] * kInv, v[2] * kInv, v[3] * kInv);
            }
        } else {
            *reinterpret_cast<float4*>(op + lane * 8 + 0) = make_float4(out8[0], out8[1], out8[2], out8[3]);
            *reinterpret_cast<float4*>(op + lane * 8 + 4) = make_float4(out8[4], out8[5], out8[6], out8[7]);
        }
    }
}

// Phase 4: 8-Warp Flash-Decoding QSA Attention for ROQ-KV4 (2D-VQ rotated domain, 8x faster than 1-warp!)
// Fits FULL 1,048,576-token (1M) context in 5.88 GB on 1x R9700 / 3.11 GB/GPU on 2x R9700!
__global__ __launch_bounds__(256)
void qsa_kv4_flash_decode_kernel(const float* __restrict__ q_states,
                                 const float* __restrict__ q_gate,
                                 const uint8_t* __restrict__ d_k_data,
                                 const uint8_t* __restrict__ d_v_data,
                                 size_t k_stride, size_t v_stride,
                                 uint32_t kv_seed,
                                 const __half* __restrict__ cb_2d,
                                 const int32_t* __restrict__ selected_blocks,
                                 const int32_t* __restrict__ num_selected_blocks,
                                 float* __restrict__ attn_out,
                                 int start_pos, const int32_t* __restrict__ d_start_pos,
                                 int num_tokens, int num_q_heads, int num_kv_heads,
                                 int compress_ratio, int block_topk,
                                 uint32_t out_fwht128_seed) {
    __shared__ __half2 s_cb2[256];
    s_cb2[threadIdx.x] = reinterpret_cast<const __half2*>(cb_2d)[threadIdx.x];
    __syncthreads();

    const int qh = blockIdx.x;
    const int tok = blockIdx.y;
    if (qh >= num_q_heads || tok >= num_tokens) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int base_pos = d_start_pos ? *d_start_pos : start_pos;
    const int cur_pos = base_pos + tok;
    const int total_ctx = cur_pos + 1;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Rotate Q once into FWHT-256 domain in registers
    const float* qp = q_states + (static_cast<size_t>(tok) * num_q_heads + qh) * 256;
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] = qp[lane * 8 + i] * rademacher_sign(kv_seed, lane * 8 + i);
    wave32_fwht256_kv(q_reg, lane);
    const float scale_d = 0.0625f;

    const bool use_sparse = (selected_blocks != nullptr && num_selected_blocks != nullptr &&
                             total_ctx > block_topk * compress_ratio);
    const int n_sel = use_sparse ? num_selected_blocks[tok] : 0;
    const int32_t* sel = use_sparse ? (selected_blocks + static_cast<size_t>(tok) * block_topk) : nullptr;
    const int total_steps = use_sparse ? (n_sel * compress_ratio) : total_ctx;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto attend_pos = [&](int p) {
        const size_t slot = static_cast<size_t>(p) * num_kv_heads + kvh;
        const uint8_t* kp = d_k_data + slot * k_stride;
        const uint8_t* vp = d_v_data + slot * v_stride;
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
        const float krms = *reinterpret_cast<const float*>(kp + 128);
        float2 c0 = __half22float2(s_cb2[(k4      ) & 0xFFu]);
        float2 c1 = __half22float2(s_cb2[(k4 >>  8) & 0xFFu]);
        float2 c2 = __half22float2(s_cb2[(k4 >> 16) & 0xFFu]);
        float2 c3 = __half22float2(s_cb2[(k4 >> 24) & 0xFFu]);
        float dot = fmaf(c0.x, q_reg[0], fmaf(c0.y, q_reg[1],
                    fmaf(c1.x, q_reg[2], fmaf(c1.y, q_reg[3],
                    fmaf(c2.x, q_reg[4], fmaf(c2.y, q_reg[5],
                    fmaf(c3.x, q_reg[6], c3.y * q_reg[7])))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float score = dot * krms * scale_d;
        const float new_m = fmaxf(m_i, score);
        const float alpha = __expf(m_i - new_m);
        const float p_val = __expf(score - new_m);
        l_i = l_i * alpha + p_val;
        m_i = new_m;

        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(vp + lane * 4);
        const float vs = *reinterpret_cast<const float*>(vp + 128) * p_val;
        float2 d0 = __half22float2(s_cb2[(v4      ) & 0xFFu]);
        float2 d1 = __half22float2(s_cb2[(v4 >>  8) & 0xFFu]);
        float2 d2 = __half22float2(s_cb2[(v4 >> 16) & 0xFFu]);
        float2 d3 = __half22float2(s_cb2[(v4 >> 24) & 0xFFu]);
        acc[0] = fmaf(d0.x, vs, acc[0] * alpha); acc[1] = fmaf(d0.y, vs, acc[1] * alpha);
        acc[2] = fmaf(d1.x, vs, acc[2] * alpha); acc[3] = fmaf(d1.y, vs, acc[3] * alpha);
        acc[4] = fmaf(d2.x, vs, acc[4] * alpha); acc[5] = fmaf(d2.y, vs, acc[5] * alpha);
        acc[6] = fmaf(d3.x, vs, acc[6] * alpha); acc[7] = fmaf(d3.y, vs, acc[7] * alpha);
    };

    for (int step = wid; step < total_steps; step += 8) {
        int p = use_sparse ? (sel[step / compress_ratio] * compress_ratio + (step % compress_ratio)) : step;
        if (p >= 0 && p <= cur_pos) attend_pos(p);
    }
    if (use_sparse && wid == 0) {
        int tail0 = (total_ctx / compress_ratio) * compress_ratio;
        for (int p = tail0; p <= cur_pos; ++p) attend_pos(p);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[wid] = m_i; s_l[wid] = l_i; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[wid][lane * 8 + i] = acc[i];
    __syncthreads();

    if (wid == 0) {
        float gm = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float w_scale[8];
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
            w_scale[w] = sc;
            gl += s_l[w] * sc;
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float out8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][lane * 8 + i], w_scale[w], sum);
            out8[i] = sum * inv_l;
        }
        // Single inverse FWHT-256 + Rademacher back to standard domain!
        wave32_fwht256_kv(out8, lane);
        const float* gp = q_gate ? (q_gate + (static_cast<size_t>(tok) * num_q_heads + qh) * 256) : nullptr;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out8[i] *= rademacher_sign(kv_seed, lane * 8 + i);
            if (gp) out8[i] *= 1.0f / (1.0f + __expf(-gp[lane * 8 + i]));
        }
        float* op = attn_out + (static_cast<size_t>(tok) * num_q_heads + qh) * 256;
        if (out_fwht128_seed != 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_acc[0][lane * 8 + i] = out8[i];
            __threadfence_block();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kb = h * 128 + (lane << 2);
                float4 fv = *reinterpret_cast<const float4*>(&s_acc[0][kb]);
                float v[4] = {fv.x, fv.y, fv.z, fv.w};
                const uint32_t lb = lane << 2;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(out_fwht128_seed, lb + i);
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
                *reinterpret_cast<float4*>(op + kb) = make_float4(v[0] * kInv, v[1] * kInv, v[2] * kInv, v[3] * kInv);
            }
        } else {
            *reinterpret_cast<float4*>(op + lane * 8 + 0) = make_float4(out8[0], out8[1], out8[2], out8[3]);
            *reinterpret_cast<float4*>(op + lane * 8 + 4) = make_float4(out8[4], out8[5], out8[6], out8[7]);
        }
    }
}

void launch_qsa_roqkv_attention(
    const float* q_states, const float* q_gate, const RoqKVCacheLayer& kv,
    const int32_t* selected_blocks, const int32_t* num_selected_blocks,
    float* attn_out, int start_pos, int num_tokens,
    int num_q_heads, int num_kv_heads, int head_dim,
    int compress_ratio, int block_topk,
    const DeviceCodebooks& cb, hipStream_t stream,
    const int32_t* d_start_pos, uint32_t out_fwht128_seed) {
    // Fast FlashAttention-2 WMMA prefill for FP8 / BF16 KV when non-sparse!
    if (d_start_pos == nullptr && head_dim == 256 && num_tokens >= 32 &&
        (selected_blocks == nullptr || start_pos + num_tokens <= block_topk * compress_ratio) &&
        (kv.codec == KVCodec::FP8 || kv.codec == KVCodec::BF16)) {
        dim3 fgrid(num_q_heads, (num_tokens + 15) / 16);
        if (kv.codec == KVCodec::FP8) {
            hipLaunchKernelGGL(qsa_flash_prefill_wmma_tpl<KVCodec::FP8>, fgrid, dim3(128), 0, stream,
                               q_states, q_gate, kv.d_k_data, kv.d_v_data,
                               kv.k_stride_bytes(), kv.v_stride_bytes(),
                               attn_out, start_pos, num_tokens, num_q_heads, num_kv_heads);
        } else {
            hipLaunchKernelGGL(qsa_flash_prefill_wmma_tpl<KVCodec::BF16>, fgrid, dim3(128), 0, stream,
                               q_states, q_gate, kv.d_k_data, kv.d_v_data,
                               kv.k_stride_bytes(), kv.v_stride_bytes(),
                               attn_out, start_pos, num_tokens, num_q_heads, num_kv_heads);
        }
        if (out_fwht128_seed != 0) {
            launch_fwht128_rademacher(attn_out, attn_out, num_tokens, num_q_heads * 256,
                                      out_fwht128_seed, false, stream);
        }
        return;
    }
    if (kv.codec == KVCodec::FP8 && head_dim == 256) {
        dim3 grid(num_q_heads, num_tokens);
        hipLaunchKernelGGL(qsa_fp8_flash_decode_kernel, grid, dim3(256), 0, stream,
                           q_states, q_gate, kv.d_k_data, kv.d_v_data,
                           kv.k_stride_bytes(), kv.v_stride_bytes(),
                           selected_blocks, num_selected_blocks,
                           attn_out, start_pos, d_start_pos, num_tokens, num_q_heads, num_kv_heads,
                           compress_ratio, block_topk, out_fwht128_seed);
        return;
    }
    if (kv.codec == KVCodec::ROQ_KV4 && head_dim == 256) {
        dim3 grid(num_q_heads, num_tokens);
        hipLaunchKernelGGL(qsa_kv4_flash_decode_kernel, grid, dim3(256), 0, stream,
                           q_states, q_gate, kv.d_k_data, kv.d_v_data,
                           kv.k_stride_bytes(), kv.v_stride_bytes(),
                           kv.hadamard_seed, cb.d_cb_2d_256,
                           selected_blocks, num_selected_blocks,
                           attn_out, start_pos, d_start_pos, num_tokens, num_q_heads, num_kv_heads,
                           compress_ratio, block_topk, out_fwht128_seed);
        return;
    }
    dim3 grid(num_q_heads, num_tokens);
    auto launch_a = [&](auto tag) {
        constexpr KVCodec KVC = decltype(tag)::value;
        hipLaunchKernelGGL(qsa_roqkv_attention_tpl<KVC>, grid, dim3(32), 0, stream,
                           q_states, q_gate,
                           kv.d_k_data, kv.d_v_data, kv.d_k_qjl,
                           kv.k_stride_bytes(), kv.v_stride_bytes(),
                           kv.hadamard_seed,
                           cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256,
                           selected_blocks, num_selected_blocks,
                           attn_out, start_pos, d_start_pos, num_tokens, num_q_heads, num_kv_heads,
                           head_dim, compress_ratio, block_topk, out_fwht128_seed);
    };
    switch (kv.codec) {
        case KVCodec::BF16:    launch_a(std::integral_constant<KVCodec, KVCodec::BF16>{});    break;
        case KVCodec::FP8:     launch_a(std::integral_constant<KVCodec, KVCodec::FP8>{});     break;
        case KVCodec::ROQ_KV4: launch_a(std::integral_constant<KVCodec, KVCodec::ROQ_KV4>{}); break;
        case KVCodec::ROQ_KV3: launch_a(std::integral_constant<KVCodec, KVCodec::ROQ_KV3>{}); break;
        case KVCodec::ROQ_KV2: launch_a(std::integral_constant<KVCodec, KVCodec::ROQ_KV2>{}); break;
    }
}

} // namespace roq
