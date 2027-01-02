// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/muse_glimmer_kernels.h"
#include "roq/codecs.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace roq {

namespace {

using mg_bf16x8_t = __bf16   __attribute__((ext_vector_type(8)));
using mg_fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using mg_fp32x8_t = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ _Float16 mg_f32_to_f16_clamped(float x) {
    return static_cast<_Float16>(fmaxf(-65504.0f, fminf(65504.0f, x)));
}

__device__ __forceinline__ int mg_ring_slot(int p, int is_local, int kv_cap, int kv_mask) {
    if (!is_local) return p;
    return kv_mask ? (p & kv_mask) : (p % kv_cap);
}

__device__ __forceinline__ float mg_round_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mg_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t mg_f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float mg_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float mg_wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float mg_fp8_to_f32(uint8_t b) {
#if defined(__gfx1201__) || defined(__GFX12__)
    uint32_t src = static_cast<uint32_t>(b);
    float out;
    asm volatile("v_cvt_f32_fp8_e32 %0, %1" : "=v"(out) : "v"(src));
    return out;
#else
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 0) {
        if (m == 0) return s ? -0.0f : 0.0f;
        float val = ldexpf(static_cast<float>(m), -9);
        return s ? -val : val;
    }
    if (e == 15 && m == 7) return 0.0f;
    uint32_t f_exp = (e + 120u) << 23;
    uint32_t f_man = m << 20;
    return __uint_as_float((s << 31) | f_exp | f_man);
#endif
}

__device__ __forceinline__ float2 mg_fp8x2_to_f32x2(uint16_t packed2) {
#if defined(__gfx1201__) || defined(__GFX12__)
    // Use word_sel=true (e64/op_sel high-word form): v_cvt_pk_f32_fp8_e32 can only encode
    // src VGPRs v0..v127 and fails assembly at >128 VGPR pressure on gfx12 (llvm#224032).
    // e64 assembles across the full v0..v255 range with bit-identical OCP-E4M3FN->FP32 semantics.
    const uint32_t src = static_cast<uint32_t>(packed2) << 16;
    const auto r = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(src), true);
    float2 out;
    out.x = r[0];
    out.y = r[1];
    return out;
#else
    return make_float2(mg_fp8_to_f32(packed2 & 0xFFu), mg_fp8_to_f32((packed2 >> 8) & 0xFFu));
#endif
}

// 16-byte-aligned LDS load of 8 contiguous __bf16 into a vector (single ds_read_b128)
__device__ __forceinline__ mg_bf16x8_t mg_lds_bf16x8(const __bf16* __restrict__ p) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __bf16* h = reinterpret_cast<const __bf16*>(&raw);
    mg_bf16x8_t v;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = h[i];
    return v;
}

// Collaborative load of 8 contiguous dims from a 128-dim KV head into float dst[8] (coalesced 8B/16B loads + hw FP8!)
__device__ __forceinline__ void mg_load_kv_8elems(const uint8_t* __restrict__ kv_base,
                                                  const __half* __restrict__ sc_base,
                                                  int slot, int h_kv, int local_kv, KVCodec kvc,
                                                  int c8, float* __restrict__ dst8) {
    size_t idx = static_cast<size_t>(slot) * local_kv + h_kv;
    if (kvc == KVCodec::BF16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(kv_base) + idx * 128 + c8);
        dst8[0] = mg_bf16_to_f32(static_cast<uint16_t>(raw.x));
        dst8[1] = mg_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        dst8[2] = mg_bf16_to_f32(static_cast<uint16_t>(raw.y));
        dst8[3] = mg_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
        dst8[4] = mg_bf16_to_f32(static_cast<uint16_t>(raw.z));
        dst8[5] = mg_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16));
        dst8[6] = mg_bf16_to_f32(static_cast<uint16_t>(raw.w));
        dst8[7] = mg_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16));
    } else {
        const float sc = __half2float(sc_base[idx]);
        const uint64_t q8 = *reinterpret_cast<const uint64_t*>(kv_base + idx * 128 + c8);
        float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(q8));
        float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(q8 >> 16));
        float2 p2 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(q8 >> 32));
        float2 p3 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(q8 >> 48));
        dst8[0] = p0.x * sc; dst8[1] = p0.y * sc;
        dst8[2] = p1.x * sc; dst8[3] = p1.y * sc;
        dst8[4] = p2.x * sc; dst8[5] = p2.y * sc;
        dst8[6] = p3.x * sc; dst8[7] = p3.y * sc;
    }
}

__device__ __forceinline__ uint8_t mg_f32_to_fp8(float x) {
    if (isnan(x)) return 0;
    uint32_t sign = (x < 0.0f) ? 1u : 0u;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.953125e-3f) return static_cast<uint8_t>(sign << 7);
    uint32_t bits = __float_as_uint(ax);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t man = bits & 0x7FFFFFu;
    int e4 = exp + 7;
    if (e4 <= 0) {
        float scaled = ax * 512.0f;
        int q = static_cast<int>(rintf(scaled));
        if (q <= 0) return static_cast<uint8_t>(sign << 7);
        if (q >= 8) return static_cast<uint8_t>((sign << 7) | (1u << 3));
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(q));
    }
    uint32_t qm = (man + 0x7FFFFu + ((man >> 20) & 1u)) >> 20;
    if (qm >= 8u) { qm = 0u; e4 += 1; }
    if (e4 >= 15) { e4 = 15; qm = 6u; }
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(e4) << 3) | (qm & 7u));
}

__constant__ float kMgNF4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// 1. Embedding + Weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
__device__ __forceinline__ void mg_wave32_fwht128(float v[4], int lane) {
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
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInv;
}

template <bool APPLY_NORM>
__global__ void mg_embed_norm_kernel(const int32_t* __restrict__ tokens,
                                     const uint8_t* __restrict__ body,
                                     const float* __restrict__ row_scales,
                                     Codec codec, int vocab_size,
                                     float* __restrict__ out,
                                     int T, int H, float eps, float scale, uint32_t emb_seed) {
    __shared__ float part[8];
    int r = blockIdx.x;
    if (r >= T) return;
    int t = threadIdx.x;
    int sg = t >> 5, lane = t & 31;

    int tok = tokens[r];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    float* dst = out + static_cast<size_t>(r) * H;
    float ss = 0.0f;

    if (codec == Codec::BF16) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(body) + static_cast<size_t>(tok) * H;
        for (int d = t; d < H; d += 256) {
            float v = mg_bf16_to_f32(row[d]);
            if constexpr (!APPLY_NORM) {
                dst[d] = (scale == 1.0f) ? v : mg_round_bf16(v * scale);
            } else {
                dst[d] = v;
                ss = fmaf(v, v, ss);
            }
        }
    } else if (is_ft_codec(codec)) {
        const FtCodecSpec spec = get_ft_spec(codec);
        const int n_tc = H >> 4;
        const int tr = tok >> 4;
        const int r_loc = tok & 15;
        const uint32_t* trow = reinterpret_cast<const uint32_t*>(body) + static_cast<size_t>(tr) * n_tc * spec.W;
        const float rsc = (row_scales ? row_scales[tok] : 1.0f) * spec.unit;
        const int n_blk128 = H >> 7;
        for (int b = sg; b < n_blk128; b += 8) {
            const int d = (b << 7) + (lane << 2);
            const int tc = d >> 4;
            const int c_loc = d & 15;
            const int step = (r_loc << 2) + (c_loc >> 2);
            const uint32_t q4 = ft_decode_step(trow + static_cast<size_t>(tc) * spec.W, step, codec);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = (static_cast<float>((q4 >> (i * 8)) & 0xFFu) - spec.centre) * rsc;
            }
            if (emb_seed != 0u) {
                mg_wave32_fwht128(v, lane);
                const uint32_t lb = static_cast<uint32_t>(lane << 2);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(emb_seed, lb + static_cast<uint32_t>(i));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float val = mg_round_bf16(v[i]);
                if constexpr (!APPLY_NORM) {
                    dst[d + i] = (scale == 1.0f) ? val : mg_round_bf16(val * scale);
                } else {
                    dst[d + i] = val;
                    ss = fmaf(val, val, ss);
                }
            }
        }
    } else {
        int nb = H >> 7;
        size_t blk_b = block_bytes_for_codec(codec);
        const uint8_t* row = body + static_cast<size_t>(tok) * nb * blk_b;
        float rsc = row_scales ? row_scales[tok] : 1.0f;
        for (int d = t; d < H; d += 256) {
            int b = d >> 7, off = d & 127, g = off >> 5;
            const uint8_t* bp = row + b * blk_b;
            float v = 0.0f;
            if (codec == Codec::ROQ_FP8M) {
                v = mg_fp8_to_f32(bp[off]) * (rsc * mg_fp8_to_f32(bp[128 + g]));
            } else if (codec == Codec::ROQ_L4_NF4) {
                uint8_t byte = bp[off >> 1];
                uint8_t nib = (off & 1) ? (byte >> 4) : (byte & 0xF);
                v = kMgNF4[nib] * (rsc * mg_fp8_to_f32(bp[64 + g]));
            }
            v = mg_round_bf16(v);
            if constexpr (!APPLY_NORM) {
                dst[d] = (scale == 1.0f) ? v : mg_round_bf16(v * scale);
            } else {
                dst[d] = v;
                ss = fmaf(v, v, ss);
            }
        }
    }

    if constexpr (APPLY_NORM) {
        ss = mg_wave32_sum(ss);
        if (lane == 0) part[sg] = ss;
        __syncthreads();
        float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
        float rstd = rsqrtf(tot / static_cast<float>(H) + eps);

        for (int d = t; d < H; d += 256) {
            dst[d] = mg_round_bf16(dst[d] * rstd);
        }
    }
}

// 2. Centered (add_one=1) or Standard (add_one=0) RMSNorm
template <int ADD_ONE>
__global__ void mg_rmsnorm_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  int T, int H, float eps) {
    __shared__ float part[8];
    int r = blockIdx.x;
    if (r >= T) return;
    int t = threadIdx.x;
    int sg = t >> 5, lane = t & 31;
    const float* xr = x + static_cast<size_t>(r) * H;
    float* orow = out + static_cast<size_t>(r) * H;

    float ss = 0.0f;
    for (int d = t; d < H; d += 256) {
        float v = mg_round_bf16(xr[d]);
        ss = fmaf(v, v, ss);
    }
    ss = mg_wave32_sum(ss);
    if (lane == 0) part[sg] = ss;
    __syncthreads();
    float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    float rstd = rsqrtf(tot / static_cast<float>(H) + eps);

    for (int d = t; d < H; d += 256) {
        float v = mg_round_bf16(xr[d]);
        float sc = ADD_ONE ? (1.0f + w[d]) : w[d];
        orow[d] = mg_round_bf16(v * rstd * sc);
    }
}

// 3. Fused Post-Norm + Residual Add + Optional Next Pre-Norm (2 passes over H in 1 launch!)
__global__ void mg_postnorm_add_prenorm_kernel(float* __restrict__ res,
                                               const float* __restrict__ sub,
                                               const float* __restrict__ post_w, float post_eps,
                                               const float* __restrict__ next_w, float next_eps,
                                               float* __restrict__ next_out,
                                               int T, int H) {
    __shared__ float part1[8];
    __shared__ float part2[8];
    int r = blockIdx.x;
    if (r >= T) return;
    int t = threadIdx.x;
    int sg = t >> 5, lane = t & 31;

    float* rr = res + static_cast<size_t>(r) * H;
    const float* sr = sub + static_cast<size_t>(r) * H;

    // Pass 1: post_norm(sub)
    float ss1 = 0.0f;
    for (int d = t; d < H; d += 256) {
        float v = mg_round_bf16(sr[d]);
        ss1 = fmaf(v, v, ss1);
    }
    ss1 = mg_wave32_sum(ss1);
    if (lane == 0) part1[sg] = ss1;
    __syncthreads();
    float rstd1 = rsqrtf((part1[0] + part1[1] + part1[2] + part1[3] + part1[4] + part1[5] + part1[6] + part1[7]) / static_cast<float>(H) + post_eps);

    float ss2 = 0.0f;
    for (int d = t; d < H; d += 256) {
        float sv = mg_round_bf16(sr[d]);
        float pn = mg_round_bf16(sv * rstd1 * (1.0f + post_w[d]));
        float rv = mg_round_bf16(mg_round_bf16(rr[d]) + pn);
        rr[d] = rv;
        if (next_out != nullptr) ss2 = fmaf(rv, rv, ss2);
    }
    if (next_out == nullptr) return;

    ss2 = mg_wave32_sum(ss2);
    if (lane == 0) part2[sg] = ss2;
    __syncthreads();
    float rstd2 = rsqrtf((part2[0] + part2[1] + part2[2] + part2[3] + part2[4] + part2[5] + part2[6] + part2[7]) / static_cast<float>(H) + next_eps);

    float* nr = next_out + static_cast<size_t>(r) * H;
    for (int d = t; d < H; d += 256) {
        nr[d] = mg_round_bf16(rr[d] * rstd2 * (1.0f + next_w[d]));
    }
}

// Helper: normalize 128-dim head in Wave32 (4 floats/lane) + optional scale + optional half-split RoPE
__device__ __forceinline__ void mg_head128_norm_rope(float* head_ptr, int lane,
                                                     float rms_eps, float scale,
                                                     float rope_theta, int pos,
                                                     float out4[4]) {
    // Lane i owns dims: i, i+32, i+64, i+96 -> exact half-split pairs (i, i+64) and (i+32, i+96)!
    float v0 = mg_round_bf16(head_ptr[lane]);
    float v1 = mg_round_bf16(head_ptr[lane + 32]);
    float v2 = mg_round_bf16(head_ptr[lane + 64]);
    float v3 = mg_round_bf16(head_ptr[lane + 96]);

    float ss = mg_wave32_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
    v0 = mg_round_bf16(v0 * rstd) * scale;
    v1 = mg_round_bf16(v1 * rstd) * scale;
    v2 = mg_round_bf16(v2 * rstd) * scale;
    v3 = mg_round_bf16(v3 * rstd) * scale;

    if (rope_theta > 0.0f) {
        float f0 = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(lane * 2) / 128.0f);
        float f1 = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>((lane + 32) * 2) / 128.0f);
        float c0, s0, c1, s1;
        __sincosf(f0, &s0, &c0);
        __sincosf(f1, &s1, &c1);
        float nv0 = mg_round_bf16(v0 * c0 - v2 * s0);
        float nv2 = mg_round_bf16(v2 * c0 + v0 * s0);
        float nv1 = mg_round_bf16(v1 * c1 - v3 * s1);
        float nv3 = mg_round_bf16(v3 * c1 + v1 * s1);
        v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
    } else {
        v0 = mg_round_bf16(v0); v1 = mg_round_bf16(v1);
        v2 = mg_round_bf16(v2); v3 = mg_round_bf16(v3);
    }
    out4[0] = v0; out4[1] = v1; out4[2] = v2; out4[3] = v3;
}

__device__ __forceinline__ void mg_write_kv_head128(const float vals[4], int lane,
                                                    uint8_t* kv_base, __half* sc_base,
                                                    int slot, int h_kv, int local_kv, KVCodec kvc) {
    size_t idx = (static_cast<size_t>(slot) * local_kv + h_kv);
    if (kvc == KVCodec::BF16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(kv_base) + idx * 128;
        dst[lane]      = mg_f32_to_bf16(vals[0]);
        dst[lane + 32] = mg_f32_to_bf16(vals[1]);
        dst[lane + 64] = mg_f32_to_bf16(vals[2]);
        dst[lane + 96] = mg_f32_to_bf16(vals[3]);
    } else {
        float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
        float hmax = mg_wave32_max(amax);
        float sc = (hmax > 1e-12f) ? (hmax / 448.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (lane == 0) sc_base[idx] = __float2half(sc);
        uint8_t* dst = kv_base + idx * 128;
        dst[lane]      = mg_f32_to_fp8(vals[0] * inv_sc);
        dst[lane + 32] = mg_f32_to_fp8(vals[1] * inv_sc);
        dst[lane + 64] = mg_f32_to_fp8(vals[2] * inv_sc);
        dst[lane + 96] = mg_f32_to_fp8(vals[3] * inv_sc);
    }
}

// 5. Fused QK-Norm + RoPE + KV Cache Write (1 WG = 1 token, 4 Wave32s = 128 threads)
__global__ void mg_qkv_prep_kv_write_kernel(float* __restrict__ qkvg,
                                            uint8_t* __restrict__ k_data,
                                            uint8_t* __restrict__ v_data,
                                            __half* __restrict__ k_scale,
                                            __half* __restrict__ v_scale,
                                            KVCodec kvc, int kv_cap, int is_local,
                                            int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                            int local_q, int local_kv,
                                            float rms_eps, float qk_scale, float rope_theta) {
    int r = blockIdx.x;
    if (r >= T) return;
    int tid = threadIdx.x;
    int sg = tid >> 5, lane = tid & 31;

    int pos = (d_pos_ptr ? d_pos_ptr[0] : pos_start) + r;
    int kv_mask = ((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0;
    int slot = mg_ring_slot(pos, is_local, kv_cap, kv_mask);
    int stride = (local_q * 2 + local_kv * 2) * 128;
    float* row = qkvg + static_cast<size_t>(r) * stride;
    float* q_base = row;
    float* k_base = row + local_q * 128;
    float* v_base = k_base + local_kv * 128;

    // Q heads (distributed across 4 waves)
    for (int h = sg; h < local_q; h += 4) {
        float q4[4];
        float* qp = q_base + h * 128;
        mg_head128_norm_rope(qp, lane, rms_eps, qk_scale, rope_theta, pos, q4);
        qp[lane]      = q4[0];
        qp[lane + 32] = q4[1];
        qp[lane + 64] = q4[2];
        qp[lane + 96] = q4[3];
    }

    // K heads -> norm + RoPE + write KV cache
    for (int h = sg; h < local_kv; h += 4) {
        float k4[4];
        mg_head128_norm_rope(k_base + h * 128, lane, rms_eps, 1.0f, rope_theta, pos, k4);
        mg_write_kv_head128(k4, lane, k_data, k_scale, slot, h, local_kv, kvc);
    }

    // V heads -> BF16-round + write KV cache
    for (int h = sg; h < local_kv; h += 4) {
        float* vp = v_base + h * 128;
        float v4[4] = {mg_round_bf16(vp[lane]), mg_round_bf16(vp[lane + 32]),
                       mg_round_bf16(vp[lane + 64]), mg_round_bf16(vp[lane + 96])};
        mg_write_kv_head128(v4, lane, v_data, v_scale, slot, h, local_kv, kvc);
    }
}

__global__ void mg_qkv_prep_kv_write_batch_kernel(float* __restrict__ qkvg,
                                                  uint8_t* const* __restrict__ k_ptrs,
                                                  uint8_t* const* __restrict__ v_ptrs,
                                                  __half* const* __restrict__ ks_ptrs,
                                                  __half* const* __restrict__ vs_ptrs,
                                                  const int32_t* __restrict__ pos_arr,
                                                  const int32_t* __restrict__ cap_arr,
                                                  KVCodec kvc, int is_local,
                                                  int B, int local_q, int local_kv,
                                                  float rms_eps, float qk_scale, float rope_theta) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int sg = tid >> 5, lane = tid & 31;

    int pos = pos_arr[b];
    int cap = cap_arr[b];
    int kv_mask = ((cap & (cap - 1)) == 0) ? (cap - 1) : 0;
    int slot = mg_ring_slot(pos, is_local, cap, kv_mask);
    int stride = (local_q * 2 + local_kv * 2) * 128;
    float* row = qkvg + static_cast<size_t>(b) * stride;
    float* q_base = row;
    float* k_base = row + local_q * 128;
    float* v_base = k_base + local_kv * 128;

    for (int h = sg; h < local_q; h += 4) {
        float q4[4];
        float* qp = q_base + h * 128;
        mg_head128_norm_rope(qp, lane, rms_eps, qk_scale, rope_theta, pos, q4);
        qp[lane]      = q4[0];
        qp[lane + 32] = q4[1];
        qp[lane + 64] = q4[2];
        qp[lane + 96] = q4[3];
    }
    for (int h = sg; h < local_kv; h += 4) {
        float k4[4];
        mg_head128_norm_rope(k_base + h * 128, lane, rms_eps, 1.0f, rope_theta, pos, k4);
        mg_write_kv_head128(k4, lane, k_ptrs[b], ks_ptrs[b], slot, h, local_kv, kvc);
    }
    for (int h = sg; h < local_kv; h += 4) {
        float* vp = v_base + h * 128;
        float v4[4] = {mg_round_bf16(vp[lane]), mg_round_bf16(vp[lane + 32]),
                       mg_round_bf16(vp[lane + 64]), mg_round_bf16(vp[lane + 96])};
        mg_write_kv_head128(v4, lane, v_ptrs[b], vs_ptrs[b], slot, h, local_kv, kvc);
    }
}

// Helper: load one 128-dim KV head vector into registers (4 floats/lane)
__device__ __forceinline__ void mg_load_kv_head128(const uint8_t* kv_base, const __half* sc_base,
                                                   int slot, int h_kv, int local_kv, KVCodec kvc,
                                                   int lane, float out4[4]) {
    size_t idx = static_cast<size_t>(slot) * local_kv + h_kv;
    if (kvc == KVCodec::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(kv_base) + idx * 128;
        out4[0] = mg_bf16_to_f32(p[lane]);
        out4[1] = mg_bf16_to_f32(p[lane + 32]);
        out4[2] = mg_bf16_to_f32(p[lane + 64]);
        out4[3] = mg_bf16_to_f32(p[lane + 96]);
    } else {
        float sc = __half2float(sc_base[idx]);
        const uint8_t* p = kv_base + idx * 128;
        out4[0] = mg_fp8_to_f32(p[lane])      * sc;
        out4[1] = mg_fp8_to_f32(p[lane + 32]) * sc;
        out4[2] = mg_fp8_to_f32(p[lane + 64]) * sc;
        out4[3] = mg_fp8_to_f32(p[lane + 96]) * sc;
    }
}

// 6A. Direct GQA Attention + Fused Sigmoid(Gate) (Grid: (local_q, T, 1), Block: 32 — 1 Wave32 per Q head!)
__global__ void mg_gqa_direct_gate_kernel(const float* __restrict__ qkvg,
                                          const uint8_t* __restrict__ k_data,
                                          const uint8_t* __restrict__ v_data,
                                          const __half* __restrict__ k_scale,
                                          const __half* __restrict__ v_scale,
                                          KVCodec kvc, int kv_cap, int is_local, int sliding_window,
                                          float* __restrict__ out,
                                          int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                          int local_q, int local_kv) {
    int h = blockIdx.x;
    int r = blockIdx.y;
    if (h >= local_q || r >= T) return;
    int lane = threadIdx.x; // 0..31

    int pos = (d_pos_ptr ? d_pos_ptr[0] : pos_start) + r;
    int k_start = (is_local && sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    int k_end = pos + 1;
    int gqa_ratio = local_q / local_kv;
    int h_kv = h / gqa_ratio;

    int stride = (local_q * 2 + local_kv * 2) * 128;
    const float* row = qkvg + static_cast<size_t>(r) * stride;
    const float* qp = row + h * 128;
    const float* gp = row + (local_q + local_kv * 2 + h) * 128;

    float q0 = qp[lane], q1 = qp[lane + 32], q2 = qp[lane + 64], q3 = qp[lane + 96];
    constexpr float ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int kv_mask = ((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0;

    for (int p = k_start; p < k_end; ++p) {
        int slot = mg_ring_slot(p, is_local, kv_cap, kv_mask);
        float k4[4], v4[4];
        mg_load_kv_head128(k_data, k_scale, slot, h_kv, local_kv, kvc, lane, k4);
        float dot = mg_wave32_sum(fmaf(q0, k4[0], fmaf(q1, k4[1], fmaf(q2, k4[2], q3 * k4[3])))) * ATTN_SCALE;
        float m_new = fmaxf(m_max, dot);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float prob  = expf(dot - m_new);
        l_sum = fmaf(l_sum, alpha, prob);
        mg_load_kv_head128(v_data, v_scale, slot, h_kv, local_kv, kvc, lane, v4);
        o0 = fmaf(o0, alpha, prob * v4[0]);
        o1 = fmaf(o1, alpha, prob * v4[1]);
        o2 = fmaf(o2, alpha, prob * v4[2]);
        o3 = fmaf(o3, alpha, prob * v4[3]);
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    float* dst = out + static_cast<size_t>(r) * local_q * 128 + h * 128;
    dst[lane]      = mg_round_bf16(mg_round_bf16(o0 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane]))));
    dst[lane + 32] = mg_round_bf16(mg_round_bf16(o1 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane + 32]))));
    dst[lane + 64] = mg_round_bf16(mg_round_bf16(o2 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane + 64]))));
    dst[lane + 96] = mg_round_bf16(mg_round_bf16(o3 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane + 96]))));
}

// 6B. Split-K GQA Attention (for long global contexts > 2048 up to 1,048,576!)
// Stage 1: Grid (local_q, num_splits, T), Block 32
__global__ void mg_gqa_splitk_stage1_kernel(const float* __restrict__ qkvg,
                                            const uint8_t* __restrict__ k_data,
                                            const uint8_t* __restrict__ v_data,
                                            const __half* __restrict__ k_scale,
                                            const __half* __restrict__ v_scale,
                                            KVCodec kvc,
                                            float* __restrict__ partial, // [T, local_q, num_splits, 130]
                                            int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                            int local_q, int local_kv, int num_splits) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int r = blockIdx.z;
    if (h >= local_q || s >= num_splits || r >= T) return;
    int lane = threadIdx.x;

    int pos = (d_pos_ptr ? d_pos_ptr[0] : pos_start) + r;
    int k_end = pos + 1;
    int chunk = (k_end + num_splits - 1) / num_splits;
    int p0 = s * chunk;
    int p1 = min(k_end, p0 + chunk);

    float* pbuf = partial + ((static_cast<size_t>(r) * local_q + h) * num_splits + s) * 130;
    if (p0 >= p1) {
        if (lane == 0) { pbuf[128] = -FLT_MAX; pbuf[129] = 0.0f; }
        return;
    }

    int h_kv = h / (local_q / local_kv);
    int stride = (local_q * 2 + local_kv * 2) * 128;
    const float* qp = qkvg + static_cast<size_t>(r) * stride + h * 128;
    float q0 = qp[lane], q1 = qp[lane + 32], q2 = qp[lane + 64], q3 = qp[lane + 96];
    constexpr float ATTN_SCALE = 0.08838834764831845f;

    float m_max = -FLT_MAX, l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int p = p0; p < p1; ++p) {
        float k4[4], v4[4];
        mg_load_kv_head128(k_data, k_scale, p, h_kv, local_kv, kvc, lane, k4);
        float dot = mg_wave32_sum(fmaf(q0, k4[0], fmaf(q1, k4[1], fmaf(q2, k4[2], q3 * k4[3])))) * ATTN_SCALE;
        float m_new = fmaxf(m_max, dot);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        float prob  = expf(dot - m_new);
        l_sum = fmaf(l_sum, alpha, prob);
        mg_load_kv_head128(v_data, v_scale, p, h_kv, local_kv, kvc, lane, v4);
        o0 = fmaf(o0, alpha, prob * v4[0]);
        o1 = fmaf(o1, alpha, prob * v4[1]);
        o2 = fmaf(o2, alpha, prob * v4[2]);
        o3 = fmaf(o3, alpha, prob * v4[3]);
        m_max = m_new;
    }
    pbuf[lane]      = o0;
    pbuf[lane + 32] = o1;
    pbuf[lane + 64] = o2;
    pbuf[lane + 96] = o3;
    if (lane == 0) { pbuf[128] = m_max; pbuf[129] = l_sum; }
}

// Stage 2: Combine splits + Fused Sigmoid(Gate) (Grid: (local_q, T), Block: 32)
__global__ void mg_gqa_splitk_stage2_kernel(const float* __restrict__ qkvg,
                                            const float* __restrict__ partial,
                                            float* __restrict__ out,
                                            int T, int local_q, int local_kv, int num_splits) {
    int h = blockIdx.x;
    int r = blockIdx.y;
    if (h >= local_q || r >= T) return;
    int lane = threadIdx.x;

    const float* base = partial + (static_cast<size_t>(r) * local_q + h) * num_splits * 130;
    float g_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) g_max = fmaxf(g_max, base[s * 130 + 128]);

    float g_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* pb = base + s * 130;
        float ms = pb[128], ls = pb[129];
        if (ls <= 0.0f) continue;
        float w = __expf(ms - g_max);
        g_sum = fmaf(ls, w, g_sum);
        o0 = fmaf(pb[lane],      w, o0);
        o1 = fmaf(pb[lane + 32], w, o1);
        o2 = fmaf(pb[lane + 64], w, o2);
        o3 = fmaf(pb[lane + 96], w, o3);
    }
    float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    int stride = (local_q * 2 + local_kv * 2) * 128;
    const float* gp = qkvg + static_cast<size_t>(r) * stride + (local_q + local_kv * 2 + h) * 128;
    auto sig = [](float x) { return 1.0f / (1.0f + __expf(-x)); };
    float* dst = out + static_cast<size_t>(r) * local_q * 128 + h * 128;
    dst[lane]      = mg_round_bf16(mg_round_bf16(o0 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane]))));
    dst[lane + 32] = mg_round_bf16(mg_round_bf16(o1 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane + 32]))));
    dst[lane + 64] = mg_round_bf16(mg_round_bf16(o2 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane + 64]))));
    dst[lane + 96] = mg_round_bf16(mg_round_bf16(o3 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gp[lane + 96]))));
}

// 6C. RDNA 4 GQA-Shared Split-K FlashDecoding (T=1, works inside static HIP Graph via d_pos_ptr for BOTH SWA & global!)
// Grid: (local_q / 8, num_splits), Block: 256 (8 Wave32s = 8 Q heads sharing ONE KV head!) -> 8x less KV reads, 64/64 CUs!
__global__ __launch_bounds__(256)
void mg_gqa_decode_splitk_s1_kernel(const float* __restrict__ qkvg,
                                    const uint8_t* __restrict__ k_data,
                                    const uint8_t* __restrict__ v_data,
                                    const __half* __restrict__ k_scale,
                                    const __half* __restrict__ v_scale,
                                    KVCodec kvc, int kv_cap, int is_local, int sliding_window,
                                    float* __restrict__ partial, // [local_q, num_splits, 130]
                                    int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                    int local_q, int local_kv, int num_splits) {
    constexpr int TILE_K = 16;
    __shared__ float sK[TILE_K][128]; // 8 KB LDS
    __shared__ float sV[TILE_K][128]; // 8 KB LDS -> 16 KB total (4 WGs/CU = 32 waves/CU!)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 -> Q head offset within group of 8
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + wid;
    const int s = blockIdx.y;

    const int pos = (d_pos_ptr ? d_pos_ptr[0] : pos_start);
    const int k_start = (is_local && sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_end = pos + 1;
    const int k_len = k_end - k_start;
    const int chunk = (k_len + num_splits - 1) / num_splits;
    const int p0 = k_start + s * chunk;
    const int p1 = min(k_end, p0 + chunk);

    float* pbuf = partial + (static_cast<size_t>(h) * num_splits + s) * 130;
    if (p0 >= p1) {
        if (h < local_q && lane == 0) { pbuf[128] = -FLT_MAX; pbuf[129] = 0.0f; }
        return;
    }

    const int h_kv = (blockIdx.x * 8) / (local_q / local_kv);
    const float* qp = qkvg + static_cast<size_t>(h) * 128;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (h < local_q) {
        q0 = qp[lane]; q1 = qp[lane + 32]; q2 = qp[lane + 64]; q3 = qp[lane + 96];
    }
    constexpr float ATTN_SCALE = 0.08838834764831845f;

    float m_max = -FLT_MAX, l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int load_tk = tid >> 4;       // 0..15
    const int load_c8 = (tid & 15) << 3; // 0, 8, ..., 120
    const int kv_mask = ((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0;

    for (int base = p0; base < p1; base += TILE_K) {
        const int n_tile = min(TILE_K, p1 - base);
        if (load_tk < n_tile) {
            const int p = base + load_tk;
            const int slot = mg_ring_slot(p, is_local, kv_cap, kv_mask);
            mg_load_kv_8elems(k_data, k_scale, slot, h_kv, local_kv, kvc, load_c8, &sK[load_tk][load_c8]);
            mg_load_kv_8elems(v_data, v_scale, slot, h_kv, local_kv, kvc, load_c8, &sV[load_tk][load_c8]);
        }
        __syncthreads();

        if (h < local_q) {
            for (int tk = 0; tk < n_tile; ++tk) {
                const float* kr = sK[tk];
                float dot = mg_wave32_sum(fmaf(q0, kr[lane], fmaf(q1, kr[lane + 32],
                                          fmaf(q2, kr[lane + 64], q3 * kr[lane + 96])))) * ATTN_SCALE;
                float m_new = fmaxf(m_max, dot);
                float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
                float prob  = __expf(dot - m_new);
                l_sum = fmaf(l_sum, alpha, prob);
                const float* vr = sV[tk];
                o0 = fmaf(o0, alpha, prob * vr[lane]);
                o1 = fmaf(o1, alpha, prob * vr[lane + 32]);
                o2 = fmaf(o2, alpha, prob * vr[lane + 64]);
                o3 = fmaf(o3, alpha, prob * vr[lane + 96]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (h < local_q) {
        pbuf[lane]      = o0;
        pbuf[lane + 32] = o1;
        pbuf[lane + 64] = o2;
        pbuf[lane + 96] = o3;
        if (lane == 0) { pbuf[128] = m_max; pbuf[129] = l_sum; }
    }
}

// 6C2. RDNA 4 GQA-16 Packed Split-K FP16->FP32 WMMA FlashDecoding (T = 1..16, HD = 128, SCR = 0B!)
//      - Packs all 16 Q heads sharing 1 KV head as the M=16 WMMA dimension -> 16x fewer KV reads & FP8 dequants!
//      - Uses 10-bit FP16->FP32 WMMA (8x finer softmax precision than BF16 WMMA) across identical Split-K chunks!
//      - 100% BIT-FOR-BIT IDENTICAL between T=1 decode and T=2..16 speculative verify (exact global ctx up to 1M)!
template <bool IS_FP8, bool IS_LOCAL, bool POW2_CAP>
__global__ __launch_bounds__(128)
void mg_gqa16_splitk_wmma_s1_kernel(const float* __restrict__ qkvg,
                                    const uint8_t* __restrict__ k_data,
                                    const uint8_t* __restrict__ v_data,
                                    const __half* __restrict__ k_scale,
                                    const __half* __restrict__ v_scale,
                                    int kv_cap, int kv_mask, int sliding_window,
                                    float* __restrict__ partial, // [T, local_q, num_splits, 130]
                                    int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                    int local_q, int local_kv, int num_splits) {
    const int h0 = blockIdx.x * 16;
    const int s  = blockIdx.y;
    const int r  = blockIdx.z;
    if (h0 >= local_q || s >= num_splits || r >= T) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15; // 0..15 -> Q head offset within 16-head GQA group
    const int lane_half = lane >> 4; // 0..1
    const int h_kv      = h0 / (local_q / local_kv);
    const int stride    = (local_q * 2 + local_kv * 2) * 128;

    const int pos     = (d_pos_ptr ? d_pos_ptr[0] : pos_start) + r;
    const int k_start = (IS_LOCAL && sliding_window > 0 && pos >= sliding_window)
                        ? (pos - sliding_window + 1) : 0;
    const int k_end   = pos + 1;
    const int k_len   = k_end - k_start;
    const int chunk   = (k_len + num_splits - 1) / num_splits;
    const int p0      = k_start + s * chunk;
    const int p1      = min(k_end, p0 + chunk);

    if (p0 >= p1) {
        if (tid < 16) {
            float* pb = partial + ((static_cast<size_t>(r) * local_q + (h0 + tid)) * num_splits + s) * 130;
            pb[128] = -FLT_MAX;
            pb[129] = 0.0f;
        }
        return;
    }

    __shared__ _Float16 sQ[16][128];  // 4,096 B
    __shared__ _Float16 sKV[64][68];  // 8,704 B
    __shared__ _Float16 sP[16][68];   // 2,176 B
    __shared__ float    sS[16][64];   // 4,096 B
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ float    s_rescale[16];

    // 1. Load Q[16 heads, 128] * (1/sqrt(128)) for token r into sQ once
    constexpr float ATTN_SCALE = 0.08838834764831845f;
    const float* q_row_base = qkvg + static_cast<size_t>(r) * stride + static_cast<size_t>(h0) * 128;
    for (int idx = tid; idx < 512; idx += 128) {
        const int qh = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const float4 v = *reinterpret_cast<const float4*>(q_row_base + static_cast<size_t>(qh) * 128 + c4);
        sQ[qh][c4 + 0] = mg_f32_to_f16_clamped(v.x * ATTN_SCALE);
        sQ[qh][c4 + 1] = mg_f32_to_f16_clamped(v.y * ATTN_SCALE);
        sQ[qh][c4 + 2] = mg_f32_to_f16_clamped(v.z * ATTN_SCALE);
        sQ[qh][c4 + 3] = mg_f32_to_f16_clamped(v.w * ATTN_SCALE);
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    mg_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = p0; k0 < p1; k0 += 64) {
        const int k_cnt = min(64, p1 - k0);

        // A. S[16 heads, 64 keys] = (Q * scale) @ K^T via gfx1201 FP16->FP32 WMMA
        mg_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = IS_LOCAL ? (POW2_CAP ? (p & kv_mask) : (p % kv_cap)) : p;
                    const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                    if constexpr (IS_FP8) {
                        const float k_sc = __half2float(k_scale[hs]);
                        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_data + hs * 128 + d_base + dl);
                        float2 f0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                        float2 f1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                        sKV[kl][dl + 0] = mg_f32_to_f16_clamped(f0.x * k_sc);
                        sKV[kl][dl + 1] = mg_f32_to_f16_clamped(f0.y * k_sc);
                        sKV[kl][dl + 2] = mg_f32_to_f16_clamped(f1.x * k_sc);
                        sKV[kl][dl + 3] = mg_f32_to_f16_clamped(f1.y * k_sc);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(k_data) + hs * 128 + d_base + dl);
                        sKV[kl][dl + 0] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(k4.x)));
                        sKV[kl][dl + 1] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(k4.x >> 16)));
                        sKV[kl][dl + 2] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(k4.y)));
                        sKV[kl][dl + 3] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(k4.y >> 16)));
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
                mg_fp16x8_t af, bf;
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

        const int kl = wid * 16 + lane_row;
        const bool ok = (kl < k_cnt);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sS[lane_half * 8 + i][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        // B. Online Softmax across 16 Q heads
        for (int qh = wid; qh < 16; qh += 4) {
            float v0 = sS[qh][lane];
            float v1 = sS[qh][lane + 32];
            float mx = mg_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[qh];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mg_wave32_sum(e0 + e1);
            sP[qh][lane]      = static_cast<_Float16>(e0);
            sP[qh][lane + 32] = static_cast<_Float16>(e1);
            if (lane == 0) {
                s_m[qh] = m_new;
                s_l[qh] = s_l[qh] * rsc + ls;
                s_rescale[qh] = rsc;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = s_rescale[lane_half * 8 + i];
            o_acc[0][i] *= rsc;
            o_acc[1][i] *= rsc;
        }

        // C. O[16 heads, 128] += P[16, 64] @ V[64, 128] via gfx1201 FP16->FP32 WMMA
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = IS_LOCAL ? (POW2_CAP ? (p & kv_mask) : (p % kv_cap)) : p;
                    const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                    if constexpr (IS_FP8) {
                        const float v_sc = __half2float(v_scale[hs]);
                        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_data + hs * 128 + d_base + dl);
                        float2 f0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4));
                        float2 f1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4 >> 16));
                        sKV[dl + 0][kl] = mg_f32_to_f16_clamped(f0.x * v_sc);
                        sKV[dl + 1][kl] = mg_f32_to_f16_clamped(f0.y * v_sc);
                        sKV[dl + 2][kl] = mg_f32_to_f16_clamped(f1.x * v_sc);
                        sKV[dl + 3][kl] = mg_f32_to_f16_clamped(f1.y * v_sc);
                    } else {
                        const uint2 v4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(v_data) + hs * 128 + d_base + dl);
                        sKV[dl + 0][kl] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(v4.x)));
                        sKV[dl + 1][kl] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(v4.x >> 16)));
                        sKV[dl + 2][kl] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(v4.y)));
                        sKV[dl + 3][kl] = mg_f32_to_f16_clamped(mg_bf16_to_f32(static_cast<uint16_t>(v4.y >> 16)));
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
                mg_fp16x8_t af, bf;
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

    // D. Write partial [T, local_q, num_splits, 130] for mg_gqa_splitk_stage2_kernel
    #pragma unroll
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qh = lane_half * 8 + i;
            float* pb = partial + ((static_cast<size_t>(r) * local_q + (h0 + qh)) * num_splits + s) * 130;
            pb[d] = o_acc[dq][i];
        }
    }
    if (tid < 16) {
        float* pb = partial + ((static_cast<size_t>(r) * local_q + (h0 + tid)) * num_splits + s) * 130;
        pb[128] = s_m[tid];
        pb[129] = s_l[tid];
    }
}

// 6D. Native gfx1201 BF16->FP32 WMMA FlashAttention-2 Prefill (T >= 16, HD=128):
//     Grid: (local_q, ceil(T / 16)), Block: 128 (4 waves), ~19.1 KB LDS, 0 B scratch!
//     Fuses Q@K^T + SWA/causal mask + P@V + exact BF16-rounded Sigmoid(Gate) + hw v_cvt_pk_f32_fp8_e32!
template <bool IS_FP8, bool IS_LOCAL, bool POW2_CAP>
__global__ __launch_bounds__(128)
void mg_gqa_prefill_wmma_kernel(const float* __restrict__ qkvg,
                                const uint8_t* __restrict__ k_data,
                                const uint8_t* __restrict__ v_data,
                                const __half* __restrict__ k_scale,
                                const __half* __restrict__ v_scale,
                                int kv_cap, int kv_mask, int sliding_window,
                                float* __restrict__ out,
                                int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                int local_q, int local_kv) {
    const int h      = blockIdx.x;
    const int q_tok0 = blockIdx.y * 16;
    const int q_cnt  = min(16, T - q_tok0);
    if (h >= local_q || q_cnt <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;  // 0..3
    const int lane      = tid & 31;
    const int lane_row  = lane & 15; // 0..15
    const int lane_half = lane >> 4; // 0..1
    const int h_kv      = h / (local_q / local_kv);
    const int stride    = (local_q * 2 + local_kv * 2) * 128;

    const int base_pos    = d_pos_ptr ? d_pos_ptr[0] : pos_start;
    const int pos_first   = base_pos + q_tok0;
    const int pos_last    = pos_first + q_cnt - 1;
    const int blk_k_start = (IS_LOCAL && sliding_window > 0 && pos_first >= sliding_window)
                            ? (pos_first - sliding_window + 1) : 0;
    const int blk_k_end   = pos_last + 1;

    __shared__ __bf16 sQ[16][128];  // 4,096 B
    __shared__ __bf16 sKV[64][68];  // 8,704 B
    __shared__ __bf16 sP[16][68];   // 2,176 B
    __shared__ float  sS[16][64];   // 4,096 B
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    // 1. Load Q[16, 128] * (1/sqrt(128)) into sQ once
    constexpr float ATTN_SCALE = 0.08838834764831845f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int r  = idx >> 5;
        const int c4 = (idx & 31) << 2;
        if (r < q_cnt) {
            const float* qp = qkvg + static_cast<size_t>(q_tok0 + r) * stride + h * 128 + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<__bf16>(v.x * ATTN_SCALE);
            sQ[r][c4 + 1] = static_cast<__bf16>(v.y * ATTN_SCALE);
            sQ[r][c4 + 2] = static_cast<__bf16>(v.z * ATTN_SCALE);
            sQ[r][c4 + 3] = static_cast<__bf16>(v.w * ATTN_SCALE);
        } else {
            sQ[r][c4 + 0] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 1] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 2] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    mg_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        // A. S[16, 64] = (Q * scale) @ K^T via gfx1201 BF16->FP32 WMMA!
        mg_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = IS_LOCAL ? (POW2_CAP ? (p & kv_mask) : (p % kv_cap)) : p;
                    const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                    if constexpr (IS_FP8) {
                        const float k_sc = __half2float(k_scale[hs]);
                        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_data + hs * 128 + d_base + dl);
                        float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                        float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                        sKV[kl][dl + 0] = static_cast<__bf16>(p0.x * k_sc);
                        sKV[kl][dl + 1] = static_cast<__bf16>(p0.y * k_sc);
                        sKV[kl][dl + 2] = static_cast<__bf16>(p1.x * k_sc);
                        sKV[kl][dl + 3] = static_cast<__bf16>(p1.y * k_sc);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(k_data) + hs * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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

        // Causal + SWA mask -> sS[16, 64]
        const int kl    = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r     = lane_half * 8 + i;
            const int q_pos = pos_first + r;
            const int q_k0  = (IS_LOCAL && sliding_window > 0 && q_pos >= sliding_window)
                              ? (q_pos - sliding_window + 1) : 0;
            const bool ok   = (r < q_cnt) && (kl < k_cnt) && (k_pos <= q_pos) && (!IS_LOCAL || k_pos >= q_k0);
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        // B. Online Softmax across 16 rows
        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = mg_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mg_wave32_sum(e0 + e1);
            sP[r][lane]      = static_cast<__bf16>(e0);
            sP[r][lane + 32] = static_cast<__bf16>(e1);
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

        // C. O += P[16, 64] @ V[64, 128] via gfx1201 BF16->FP32 WMMA!
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = IS_LOCAL ? (POW2_CAP ? (p & kv_mask) : (p % kv_cap)) : p;
                    const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                    if constexpr (IS_FP8) {
                        const float v_sc = __half2float(v_scale[hs]);
                        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_data + hs * 128 + d_base + dl);
                        float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4));
                        float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4 >> 16));
                        sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * v_sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * v_sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * v_sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * v_sc);
                    } else {
                        const __bf16* vp = reinterpret_cast<const __bf16*>(v_data) + hs * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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

    // D. Normalize by 1/s_l[r] + exact BF16-rounded Sigmoid(Gate) & store!
    #pragma unroll
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < q_cnt) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                const float g = qkvg[static_cast<size_t>(q_tok0 + r) * stride +
                                     (local_q + local_kv * 2 + h) * 128 + d];
                const float sig_g = 1.0f / (1.0f + __expf(-mg_round_bf16(g)));
                out[static_cast<size_t>(q_tok0 + r) * local_q * 128 + h * 128 + d] =
                    mg_round_bf16(mg_round_bf16(o_acc[dq][i] * inv_l) * mg_round_bf16(sig_g));
            }
        }
    }
}

// 6E. Token-Major GQA-16 Grouped BF16->FP32 WMMA FlashAttention-2 Prefill
//     Grid: (local_kv, ceil(T / 4)), Block: 128 (4 waves = 4 Q-tokens x 16 Q-heads = 64 rows)
//     Stages KV once per 16-head group, keeps Q resident in VGPRs, uses uint4 LDS fragment loads,
//     and preserves exact bit-parity with mg_gqa_prefill_wmma_kernel by replicating its 16-token-block
//     KV tile boundaries (q_tok0 & ~15) and identical WMMA/softmax reduction order.
//     Credit: contributed by sameoldfred.
template <bool IS_FP8, bool IS_LOCAL, bool POW2_CAP>
__global__ __launch_bounds__(128)
void mg_gqa_prefill_grouped_wmma_kernel(const float* __restrict__ qkvg,
                                        const uint8_t* __restrict__ k_data,
                                        const uint8_t* __restrict__ v_data,
                                        const __half* __restrict__ k_scale,
                                        const __half* __restrict__ v_scale,
                                        int kv_cap, int kv_mask, int sliding_window,
                                        float* __restrict__ out,
                                        int T, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                        int local_q, int local_kv) {
    const int g      = blockIdx.x;       // KV head group [0 .. local_kv - 1]
    const int q_tok0 = blockIdx.y * 4;   // 4 consecutive Q-tokens per block
    if (g >= local_kv || q_tok0 >= T) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;      // 0..3 (token offset within 4-token block)
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;     // 0..15 (local Q-head index within group)
    const int lane_half = lane >> 4;     // 0..1  (8-elem K-half of 16x16x16 WMMA)
    const int stride    = (local_q * 2 + local_kv * 2) * 128;

    const int base_pos  = d_pos_ptr ? d_pos_ptr[0] : pos_start;
    const int q_tok     = q_tok0 + wid;
    const bool valid_q  = (q_tok < T);
    const int q_pos     = base_pos + q_tok;

    // Replicate mg_gqa_prefill_wmma_kernel's 16-token-block KV tile bounds for bit-exact
    // online-softmax tile partitioning (crucial on SWA layers where blk_k_start is not 64-aligned).
    const int q_tok16     = q_tok0 & ~15;
    const int pos_first   = base_pos + q_tok16;
    const int q_cnt16     = min(16, T - q_tok16);
    const int blk_k_start = (IS_LOCAL && sliding_window > 0 && pos_first >= sliding_window)
                            ? (pos_first - sliding_window + 1) : 0;
    const int blk_k_end   = pos_first + q_cnt16;

    // Stride 72 (__bf16) = 144 B = 9 * 16 B -> 16-byte aligned rows + odd-bank skew (~34.75 KB LDS)
    __shared__ __bf16 sKV[64][72];
    __shared__ float  sS[64][64];
    __shared__ __bf16 sP[64][72];
    __shared__ float  s_m[64];
    __shared__ float  s_l[64];
    __shared__ float  s_rescale[64];

    // 1. Load Q[4 tokens x 16 heads, 128] * (1/sqrt(128)) into VGPR A-fragments (32 VGPRs/lane)
    constexpr float ATTN_SCALE = 0.08838834764831845f;
    mg_bf16x8_t q_frag[2][4];
    if (valid_q) {
        const int h_global = g * 16 + lane_row;
        const float* qp_base = qkvg + static_cast<size_t>(q_tok) * stride + h_global * 128;
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = dq * 64 + ks * 16 + lane_half * 8;
                const float4 v0 = *reinterpret_cast<const float4*>(qp_base + kd + 0);
                const float4 v1 = *reinterpret_cast<const float4*>(qp_base + kd + 4);
                q_frag[dq][ks][0] = static_cast<__bf16>(v0.x * ATTN_SCALE);
                q_frag[dq][ks][1] = static_cast<__bf16>(v0.y * ATTN_SCALE);
                q_frag[dq][ks][2] = static_cast<__bf16>(v0.z * ATTN_SCALE);
                q_frag[dq][ks][3] = static_cast<__bf16>(v0.w * ATTN_SCALE);
                q_frag[dq][ks][4] = static_cast<__bf16>(v1.x * ATTN_SCALE);
                q_frag[dq][ks][5] = static_cast<__bf16>(v1.y * ATTN_SCALE);
                q_frag[dq][ks][6] = static_cast<__bf16>(v1.z * ATTN_SCALE);
                q_frag[dq][ks][7] = static_cast<__bf16>(v1.w * ATTN_SCALE);
            }
        }
    } else {
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) q_frag[dq][ks][i] = static_cast<__bf16>(0.0f);
            }
        }
    }

    if (tid < 64) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    // Row-major ownership: warp w owns token w's 16 head-rows across all 8 d-tiles (64 VGPRs/lane)
    mg_fp32x8_t o_acc[2][4];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int b = 0; b < 4; ++b) o_acc[a][b] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int warp_q_k0 = (IS_LOCAL && sliding_window > 0 && q_pos >= sliding_window)
                          ? (q_pos - sliding_window + 1) : 0;

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        // A. S[64, 64] = (Q * scale) @ K^T — K staged once for all 16 Q-heads
        mg_fp32x8_t s_acc[4];
        #pragma unroll
        for (int a = 0; a < 4; ++a) s_acc[a] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = IS_LOCAL ? (POW2_CAP ? (p & kv_mask) : (p % kv_cap)) : p;
                    const size_t hs = static_cast<size_t>(slot) * local_kv + g;
                    if constexpr (IS_FP8) {
                        const float k_sc = __half2float(k_scale[hs]);
                        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_data + hs * 128 + d_base + dl);
                        const float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                        const float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                        __bf16 tmp[4];
                        tmp[0] = static_cast<__bf16>(p0.x * k_sc);
                        tmp[1] = static_cast<__bf16>(p0.y * k_sc);
                        tmp[2] = static_cast<__bf16>(p1.x * k_sc);
                        tmp[3] = static_cast<__bf16>(p1.y * k_sc);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = *reinterpret_cast<const uint2*>(tmp);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(k_data) + hs * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    }
                } else {
                    *reinterpret_cast<uint2*>(&sKV[kl][dl]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kd = ks * 16 + lane_half * 8;
                    mg_bf16x8_t bf = mg_lds_bf16x8(&sKV[kb * 16 + lane_row][kd]);
#if defined(__gfx1201__) || defined(__GFX12__)
                    s_acc[kb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q_frag[dq][ks], bf, s_acc[kb]);
#else
                    (void)bf;
#endif
                }
            }
            __syncthreads();
        }

        // Scalar per-warp causal + SWA mask -> sS[64, 64]
        const int row_base = wid * 16 + lane_half * 8;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int kl     = kb * 16 + lane_row;
            const int k_pos  = k0 + kl;
            const bool k_ok  = valid_q && (kl < k_cnt) && (k_pos <= q_pos) && (!IS_LOCAL || k_pos >= warp_q_k0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sS[row_base + i][kl] = k_ok ? s_acc[kb][i] : -1e30f;
            }
        }
        __syncthreads();

        // B. Exact wave32 online softmax across all 64 rows (16 rows per warp, identical reduction tree)
        for (int r = wid; r < 64; r += 4) {
            const float v0 = sS[r][lane];
            const float v1 = sS[r][lane + 32];
            const float mx = mg_wave32_max(fmaxf(v0, v1));
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, mx);
            const float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            const float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            const float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            const float ls  = mg_wave32_sum(e0 + e1);
            sP[r][lane]      = static_cast<__bf16>(e0);
            sP[r][lane + 32] = static_cast<__bf16>(e1);
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * rsc + ls;
                s_rescale[r] = rsc;
            }
        }
        __syncthreads();

        // Rescale warp's 16 rows across all 8 d-tiles
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = s_rescale[row_base + i];
            #pragma unroll
            for (int dq = 0; dq < 2; ++dq)
                #pragma unroll
                for (int db = 0; db < 4; ++db) o_acc[dq][db][i] *= rsc;
        }

        // C. O += P[64, 64] @ V[64, 128] — V staged transposed once for all 16 Q-heads
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = IS_LOCAL ? (POW2_CAP ? (p & kv_mask) : (p % kv_cap)) : p;
                    const size_t hs = static_cast<size_t>(slot) * local_kv + g;
                    if constexpr (IS_FP8) {
                        const float v_sc = __half2float(v_scale[hs]);
                        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_data + hs * 128 + d_base + dl);
                        const float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4));
                        const float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4 >> 16));
                        sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * v_sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * v_sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * v_sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * v_sc);
                    } else {
                        const __bf16* vp = reinterpret_cast<const __bf16*>(v_data) + hs * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int db = 0; db < 4; ++db) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int kk = ks * 16 + lane_half * 8;
                    mg_bf16x8_t af = mg_lds_bf16x8(&sP[wid * 16 + lane_row][kk]);
                    mg_bf16x8_t bf = mg_lds_bf16x8(&sKV[db * 16 + lane_row][kk]);
#if defined(__gfx1201__) || defined(__GFX12__)
                    o_acc[dq][db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, o_acc[dq][db]);
#else
                    (void)af; (void)bf;
#endif
                }
            }
            __syncthreads();
        }
    }

    // D. Normalize by 1/s_l[r] + exact BF16-rounded Sigmoid(Gate) & store
    if (valid_q) {
        const size_t tok_qkvg_off = static_cast<size_t>(q_tok) * stride;
        const size_t tok_out_off  = static_cast<size_t>(q_tok) * local_q * 128;
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            #pragma unroll
            for (int db = 0; db < 4; ++db) {
                const int d = dq * 64 + db * 16 + lane_row;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h_local  = lane_half * 8 + i;
                    const int h_global = g * 16 + h_local;
                    const int r        = wid * 16 + h_local;
                    const float inv_l  = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                    const float g_val  = qkvg[tok_qkvg_off + (local_q + local_kv * 2 + h_global) * 128 + d];
                    const float sig_g  = 1.0f / (1.0f + __expf(-mg_round_bf16(g_val)));
                    out[tok_out_off + h_global * 128 + d] =
                        mg_round_bf16(mg_round_bf16(o_acc[dq][db][i] * inv_l) * mg_round_bf16(sig_g));
                }
            }
        }
    }
}

// 7. Continuous-Batched 8-Warp Cooperative GQA Attention + Fused Sigmoid(Gate)
//    Grid: (local_q, B), Block: 256 (8 Wave32s cooperating across KV positions -> 6-8x faster long-ctx batch decode!)
__global__ __launch_bounds__(256)
void mg_gqa_direct_gate_batch_kernel(const float* __restrict__ qkvg,
                                     uint8_t* const* __restrict__ k_ptrs,
                                     uint8_t* const* __restrict__ v_ptrs,
                                     __half* const* __restrict__ ks_ptrs,
                                     __half* const* __restrict__ vs_ptrs,
                                     const int32_t* __restrict__ pos_arr,
                                     const int32_t* __restrict__ cap_arr,
                                     KVCodec kvc, int is_local, int sliding_window,
                                     float* __restrict__ out,
                                     int B, int local_q, int local_kv) {
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    if (h >= local_q || b >= B) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    const int pos = pos_arr[b];
    const int cap = cap_arr[b];
    const int kv_mask = ((cap & (cap - 1)) == 0) ? (cap - 1) : 0;
    const int k_start = (is_local && sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_end   = pos + 1;
    const int h_kv    = h / (local_q / local_kv);

    const int stride = (local_q * 2 + local_kv * 2) * 128;
    const float* row = qkvg + static_cast<size_t>(b) * stride;
    const float* qp  = row + h * 128;
    const float* gp  = row + (local_q + local_kv * 2 + h) * 128;

    const int d0 = lane << 2;
    const float4 qv = *reinterpret_cast<const float4*>(qp + d0);
    constexpr float ATTN_SCALE = 0.08838834764831845f;
    const float q0 = qv.x * ATTN_SCALE, q1 = qv.y * ATTN_SCALE;
    const float q2 = qv.z * ATTN_SCALE, q3 = qv.w * ATTN_SCALE;

    const uint8_t* kd = k_ptrs[b];
    const uint8_t* vd = v_ptrs[b];
    const __half* ks  = ks_ptrs[b];
    const __half* vs  = vs_ptrs[b];

    float m_max = -FLT_MAX, l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int p = k_start + wid; p < k_end; p += 8) {
        const int slot = mg_ring_slot(p, is_local, cap, kv_mask);
        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (kvc == KVCodec::BF16) {
            const uint2 kr = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(kd) + hs * 128 + d0);
            const uint2 vr = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(vd) + hs * 128 + d0);
            k0 = mg_bf16_to_f32(static_cast<uint16_t>(kr.x));
            k1 = mg_bf16_to_f32(static_cast<uint16_t>(kr.x >> 16));
            k2 = mg_bf16_to_f32(static_cast<uint16_t>(kr.y));
            k3 = mg_bf16_to_f32(static_cast<uint16_t>(kr.y >> 16));
            v0 = mg_bf16_to_f32(static_cast<uint16_t>(vr.x));
            v1 = mg_bf16_to_f32(static_cast<uint16_t>(vr.x >> 16));
            v2 = mg_bf16_to_f32(static_cast<uint16_t>(vr.y));
            v3 = mg_bf16_to_f32(static_cast<uint16_t>(vr.y >> 16));
        } else {
            const float ksc = __half2float(ks[hs]);
            const float vsc = __half2float(vs[hs]);
            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(kd + hs * 128 + d0);
            const uint32_t v4 = *reinterpret_cast<const uint32_t*>(vd + hs * 128 + d0);
            float2 kp0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
            float2 kp1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
            float2 vp0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4));
            float2 vp1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4 >> 16));
            k0 = kp0.x * ksc; k1 = kp0.y * ksc; k2 = kp1.x * ksc; k3 = kp1.y * ksc;
            v0 = vp0.x * vsc; v1 = vp0.y * vsc; v2 = vp1.x * vsc; v3 = vp1.y * vsc;
        }
        float dot = mg_wave32_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
        float m_new = fmaxf(m_max, dot);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
        float prob  = __expf(dot - m_new);
        l_sum = fmaf(l_sum, alpha, prob);
        o0 = fmaf(o0, alpha, prob * v0);
        o1 = fmaf(o1, alpha, prob * v1);
        o2 = fmaf(o2, alpha, prob * v2);
        o3 = fmaf(o3, alpha, prob * v3);
        m_max = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][128];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    *reinterpret_cast<float4*>(&s_o[wid][d0]) = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (wid == 0) {
        float gm = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float wl = s_l[w];
            if (wl > 0.0f) {
                float sc = __expf(s_m[w] - gm);
                gl = fmaf(wl, sc, gl);
                float4 wo = *reinterpret_cast<const float4*>(&s_o[w][d0]);
                fo0 = fmaf(wo.x, sc, fo0);
                fo1 = fmaf(wo.y, sc, fo1);
                fo2 = fmaf(wo.z, sc, fo2);
                fo3 = fmaf(wo.w, sc, fo3);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float4 gv = *reinterpret_cast<const float4*>(gp + d0);
        auto sig = [](float x) { return 1.0f / (1.0f + __expf(-x)); };
        float* dst = out + static_cast<size_t>(b) * local_q * 128 + h * 128;
        *reinterpret_cast<float4*>(dst + d0) = make_float4(
            mg_round_bf16(mg_round_bf16(fo0 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gv.x)))),
            mg_round_bf16(mg_round_bf16(fo1 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gv.y)))),
            mg_round_bf16(mg_round_bf16(fo2 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gv.z)))),
            mg_round_bf16(mg_round_bf16(fo3 * inv_l) * mg_round_bf16(sig(mg_round_bf16(gv.w)))));
    }
}

// 8. Fused SwiGLU (float4 vectorized!)
__global__ void mg_swiglu_kernel(const float* __restrict__ gate_up,
                                 float* __restrict__ act,
                                 int T, int I_local) {
    int i4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    int r = blockIdx.y;
    if (i4 >= I_local || r >= T) return;
    const float* row = gate_up + static_cast<size_t>(r) * (2 * I_local);
    float* dst = act + static_cast<size_t>(r) * I_local;
    if (i4 + 3 < I_local) {
        float4 g4 = *reinterpret_cast<const float4*>(row + i4);
        float4 u4 = *reinterpret_cast<const float4*>(row + I_local + i4);
        auto sw = [](float g, float u) {
            g = mg_round_bf16(g); u = mg_round_bf16(u);
            float s = mg_round_bf16(g / (1.0f + __expf(-g)));
            return mg_round_bf16(s * u);
        };
        *reinterpret_cast<float4*>(dst + i4) = make_float4(
            sw(g4.x, u4.x), sw(g4.y, u4.y), sw(g4.z, u4.z), sw(g4.w, u4.w));
    } else {
        for (int k = 0; i4 + k < I_local; ++k) {
            float g = mg_round_bf16(row[i4 + k]);
            float u = mg_round_bf16(row[I_local + i4 + k]);
            float s = mg_round_bf16(g / (1.0f + __expf(-g)));
            dst[i4 + k] = mg_round_bf16(s * u);
        }
    }
}

// 9. Logit Pre-Scaled Softcap
__global__ void mg_logit_softcap_kernel(float* __restrict__ logits,
                                        int T, int V_local,
                                        float inv_ratio, float softcap) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(T) * V_local;
    if (idx >= tot) return;
    float v = mg_round_bf16(logits[idx]);
    logits[idx] = softcap * tanhf(v * inv_ratio);
}

// 10. Fast FP32 Argmax (val + idx) over [T, V_local]
__global__ void mg_argmax_kernel(const float* __restrict__ logits,
                                 int T, int V_local,
                                 float* __restrict__ out_val,
                                 int32_t* __restrict__ out_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int r = blockIdx.x;
    if (r >= T) return;
    int t = threadIdx.x;
    int sg = t >> 5, lane = t & 31;
    const float* row = logits + static_cast<size_t>(r) * V_local;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = t; i < V_local; i += 256) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor(bv, off, 32);
        int32_t pi = __shfl_xor(bi, off, 32);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    if (lane == 0) { s_val[sg] = bv; s_idx[sg] = bi; }
    __syncthreads();
    if (t == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
        }
        out_val[r] = fv;
        out_idx[r] = fi;
    }
}

} // namespace

// ============================================================================
// MuseGlimmerLayerKVCache Implementation
// ============================================================================
void MuseGlimmerLayerKVCache::allocate(int init_cap, int max_cap, int n_kv, bool local_ring, KVCodec kvc, int dev) {
    free_all(dev);
    local_kv = n_kv;
    is_local = local_ring;
    kv_codec = (kvc == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;
    hard_max = local_ring ? init_cap : max_cap;
    capacity = std::min(init_cap, hard_max);

    ROQ_HIP_CHECK(hipSetDevice(dev));
    size_t elem_b = (kv_codec == KVCodec::BF16) ? 2 : 1;
    size_t kv_bytes = static_cast<size_t>(capacity) * local_kv * 128 * elem_b;
    size_t sc_bytes = (kv_codec == KVCodec::BF16) ? 0 : (static_cast<size_t>(capacity) * local_kv * sizeof(__half));

    hipError_t e1 = hipMalloc(&d_k_data, kv_bytes);
    hipError_t e2 = (e1 == hipSuccess) ? hipMalloc(&d_v_data, kv_bytes) : e1;
    hipError_t e3 = (e2 == hipSuccess && sc_bytes > 0) ? hipMalloc(&d_k_scale, sc_bytes) : e2;
    hipError_t e4 = (e3 == hipSuccess && sc_bytes > 0) ? hipMalloc(&d_v_scale, sc_bytes) : e3;
    if (e4 != hipSuccess) {
        (void)hipGetLastError();
        if (d_k_data)  { (void)hipFree(d_k_data);  d_k_data = nullptr; }
        if (d_v_data)  { (void)hipFree(d_v_data);  d_v_data = nullptr; }
        if (d_k_scale) { (void)hipFree(d_k_scale); d_k_scale = nullptr; }
        if (d_v_scale) { (void)hipFree(d_v_scale); d_v_scale = nullptr; }
        in_gtt = true;
        ROQ_HIP_CHECK(hipHostMalloc(&d_k_data, kv_bytes, hipHostMallocMapped));
        ROQ_HIP_CHECK(hipHostMalloc(&d_v_data, kv_bytes, hipHostMallocMapped));
        if (sc_bytes > 0) {
            ROQ_HIP_CHECK(hipHostMalloc(&d_k_scale, sc_bytes, hipHostMallocMapped));
            ROQ_HIP_CHECK(hipHostMalloc(&d_v_scale, sc_bytes, hipHostMallocMapped));
        }
    } else {
        in_gtt = false;
    }
    clear(dev);
}

bool MuseGlimmerLayerKVCache::ensure_capacity(int needed, int dev) {
    if (is_local || needed <= capacity) return false;
    int new_cap = capacity;
    while (new_cap < needed && new_cap < hard_max) {
        new_cap = std::min(hard_max, new_cap * 2);
    }
    if (new_cap <= capacity) return false;

    ROQ_HIP_CHECK(hipSetDevice(dev));
    size_t elem_b = (kv_codec == KVCodec::BF16) ? 2 : 1;
    size_t old_kv = static_cast<size_t>(capacity) * local_kv * 128 * elem_b;
    size_t new_kv = static_cast<size_t>(new_cap)  * local_kv * 128 * elem_b;
    size_t old_sc = (kv_codec == KVCodec::BF16) ? 0 : (static_cast<size_t>(capacity) * local_kv * sizeof(__half));
    size_t new_sc = (kv_codec == KVCodec::BF16) ? 0 : (static_cast<size_t>(new_cap)  * local_kv * sizeof(__half));

    uint8_t *nk = nullptr, *nv = nullptr;
    __half *nks = nullptr, *nvs = nullptr;
    bool next_gtt = false;

    hipError_t e1 = hipMalloc(&nk, new_kv);
    hipError_t e2 = (e1 == hipSuccess) ? hipMalloc(&nv, new_kv) : e1;
    hipError_t e3 = (e2 == hipSuccess && new_sc > 0) ? hipMalloc(&nks, new_sc) : e2;
    hipError_t e4 = (e3 == hipSuccess && new_sc > 0) ? hipMalloc(&nvs, new_sc) : e3;
    if (e4 != hipSuccess) {
        (void)hipGetLastError();
        if (nk)  (void)hipFree(nk);
        if (nv)  (void)hipFree(nv);
        if (nks) (void)hipFree(nks);
        if (nvs) (void)hipFree(nvs);
        nk = nv = nullptr; nks = nvs = nullptr;
        next_gtt = true;
        ROQ_HIP_CHECK(hipHostMalloc(&nk, new_kv, hipHostMallocMapped));
        ROQ_HIP_CHECK(hipHostMalloc(&nv, new_kv, hipHostMallocMapped));
        if (new_sc > 0) {
            ROQ_HIP_CHECK(hipHostMalloc(&nks, new_sc, hipHostMallocMapped));
            ROQ_HIP_CHECK(hipHostMalloc(&nvs, new_sc, hipHostMallocMapped));
        }
    }

    ROQ_HIP_CHECK(hipMemcpy(nk, d_k_data, old_kv, hipMemcpyDefault));
    ROQ_HIP_CHECK(hipMemcpy(nv, d_v_data, old_kv, hipMemcpyDefault));
    ROQ_HIP_CHECK(hipMemset(nk + old_kv, 0, new_kv - old_kv));
    ROQ_HIP_CHECK(hipMemset(nv + old_kv, 0, new_kv - old_kv));
    if (new_sc > 0) {
        ROQ_HIP_CHECK(hipMemcpy(nks, d_k_scale, old_sc, hipMemcpyDefault));
        ROQ_HIP_CHECK(hipMemcpy(nvs, d_v_scale, old_sc, hipMemcpyDefault));
        ROQ_HIP_CHECK(hipMemset(nks + capacity * local_kv, 0, new_sc - old_sc));
        ROQ_HIP_CHECK(hipMemset(nvs + capacity * local_kv, 0, new_sc - old_sc));
    }

    free_all(dev);
    d_k_data = nk; d_v_data = nv; d_k_scale = nks; d_v_scale = nvs;
    capacity = new_cap;
    in_gtt = next_gtt;
    return true;
}

void MuseGlimmerLayerKVCache::clear(int dev) {
    if (!d_k_data) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    size_t elem_b = (kv_codec == KVCodec::BF16) ? 2 : 1;
    size_t kv_bytes = static_cast<size_t>(capacity) * local_kv * 128 * elem_b;
    ROQ_HIP_CHECK(hipMemset(d_k_data, 0, kv_bytes));
    ROQ_HIP_CHECK(hipMemset(d_v_data, 0, kv_bytes));
    if (d_k_scale) {
        size_t sc_bytes = static_cast<size_t>(capacity) * local_kv * sizeof(__half);
        ROQ_HIP_CHECK(hipMemset(d_k_scale, 0, sc_bytes));
        ROQ_HIP_CHECK(hipMemset(d_v_scale, 0, sc_bytes));
    }
}

void MuseGlimmerLayerKVCache::free_all(int dev) {
    if (!d_k_data) return;
    (void)hipSetDevice(dev);
    if (in_gtt) {
        (void)hipHostFree(d_k_data);
        if (d_v_data)  (void)hipHostFree(d_v_data);
        if (d_k_scale) (void)hipHostFree(d_k_scale);
        if (d_v_scale) (void)hipHostFree(d_v_scale);
    } else {
        (void)hipFree(d_k_data);
        if (d_v_data)  (void)hipFree(d_v_data);
        if (d_k_scale) (void)hipFree(d_k_scale);
        if (d_v_scale) (void)hipFree(d_v_scale);
    }
    d_k_data = d_v_data = nullptr;
    d_k_scale = d_v_scale = nullptr;
    in_gtt = false;
}

// ============================================================================
// Launch Wrappers
// ============================================================================
void launch_mg_embed_norm(const int32_t* d_tokens, const void* d_embed_payload,
                          Codec emb_codec, int vocab_size,
                          float* d_out, int T, int H, float eps, hipStream_t stream,
                          uint32_t emb_seed) {
    size_t hdr = row_scales_padded_bytes(vocab_size, emb_codec);
    const float* rscales = (hdr > 0) ? reinterpret_cast<const float*>(d_embed_payload) : nullptr;
    const uint8_t* body = reinterpret_cast<const uint8_t*>(d_embed_payload) + hdr;
    hipLaunchKernelGGL((mg_embed_norm_kernel<true>), dim3(T), dim3(256), 0, stream,
                       d_tokens, body, rscales, emb_codec, vocab_size, d_out, T, H, eps, 1.0f, emb_seed);
}

void launch_mg_embed_raw(const int32_t* d_tokens, const void* d_embed_payload,
                         Codec emb_codec, int vocab_size,
                         float* d_out, int T, int H, float scale, hipStream_t stream,
                         uint32_t emb_seed) {
    size_t hdr = row_scales_padded_bytes(vocab_size, emb_codec);
    const float* rscales = (hdr > 0) ? reinterpret_cast<const float*>(d_embed_payload) : nullptr;
    const uint8_t* body = reinterpret_cast<const uint8_t*>(d_embed_payload) + hdr;
    hipLaunchKernelGGL((mg_embed_norm_kernel<false>), dim3(T), dim3(256), 0, stream,
                       d_tokens, body, rscales, emb_codec, vocab_size, d_out, T, H, 1e-5f, scale, emb_seed);
}

void launch_mg_centered_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                                int T, int H, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(mg_rmsnorm_kernel<1>, dim3(T), dim3(256), 0, stream,
                       d_x, d_w, d_out, T, H, eps);
}

void launch_mg_postnorm_add_prenorm(float* d_res, const float* d_sub,
                                    const float* d_post_w, float post_eps,
                                    const float* d_next_w, float next_eps,
                                    float* d_next_out,
                                    int T, int H, hipStream_t stream) {
    hipLaunchKernelGGL(mg_postnorm_add_prenorm_kernel, dim3(T), dim3(256), 0, stream,
                       d_res, d_sub, d_post_w, post_eps, d_next_w, next_eps, d_next_out, T, H);
}

void launch_mg_std_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                           int T, int H, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(mg_rmsnorm_kernel<0>, dim3(T), dim3(256), 0, stream,
                       d_x, d_w, d_out, T, H, eps);
}

void launch_mg_qkv_prep_and_kv_write(float* d_qkvg,
                                     MuseGlimmerLayerKVCache& kv,
                                     int T, int pos_start, const int32_t* d_pos_ptr,
                                     int local_q, int local_kv,
                                     float rms_eps, float qk_scale, float rope_theta,
                                     hipStream_t stream) {
    hipLaunchKernelGGL(mg_qkv_prep_kv_write_kernel, dim3(T), dim3(128), 0, stream,
                       d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                       kv.kv_codec, kv.capacity, kv.is_local ? 1 : 0,
                       T, pos_start, d_pos_ptr, local_q, local_kv, rms_eps, qk_scale, rope_theta);
}

void launch_mg_gqa_attn_gate(const float* d_qkvg,
                             const MuseGlimmerLayerKVCache& kv,
                             float* d_out, float* d_split_scratch,
                             int T, int pos_start, const int32_t* d_pos_ptr,
                             int local_q, int local_kv, int sliding_window,
                             hipStream_t stream) {
    const int gqa_ratio = local_q / local_kv;
    // Unified RDNA 4 GQA-16 Packed Split-K FP16->FP32 WMMA FlashDecoding for T = 1..16:
    //   - 10x faster 16K speculative verify (48.7ms -> 2.8ms@T8 / 4.6ms@T16) & 2x faster T=1 decode (3.1ms -> 1.55ms)!
    //   - IDENTICAL num_splits (16 SWA / 64 Global) for ALL T = 1..16 -> 100% BIT-EXACT T=1 == T=8 == T=16 parity!
    if (T >= 1 && T <= 16 && d_split_scratch != nullptr && gqa_ratio >= 16 && (gqa_ratio % 16 == 0)) {
        const bool is_fp8   = (kv.kv_codec == KVCodec::FP8);
        const bool pow2     = (kv.capacity > 0) && ((kv.capacity & (kv.capacity - 1)) == 0);
        const int  kmask    = pow2 ? (kv.capacity - 1) : 0;
        const int  n_splits = kv.is_local ? 16 : 64;
        const dim3 grid(static_cast<uint32_t>(local_q / 16),
                        static_cast<uint32_t>(n_splits),
                        static_cast<uint32_t>(T));
        auto launch = [&](auto fp8_tag, auto loc_tag, auto p2_tag) {
            hipLaunchKernelGGL((mg_gqa16_splitk_wmma_s1_kernel<decltype(fp8_tag)::value,
                                                               decltype(loc_tag)::value,
                                                               decltype(p2_tag)::value>),
                               grid, dim3(128), 0, stream,
                               d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                               kv.capacity, kmask, sliding_window, d_split_scratch,
                               T, pos_start, d_pos_ptr, local_q, local_kv, n_splits);
        };
        if (is_fp8) {
            if (kv.is_local) {
                if (pow2) launch(std::true_type{}, std::true_type{}, std::true_type{});
                else      launch(std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                launch(std::true_type{}, std::false_type{}, std::true_type{});
            }
        } else {
            if (kv.is_local) {
                if (pow2) launch(std::false_type{}, std::true_type{}, std::true_type{});
                else      launch(std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                launch(std::false_type{}, std::false_type{}, std::true_type{});
            }
        }
        hipLaunchKernelGGL(mg_gqa_splitk_stage2_kernel,
                           dim3(static_cast<uint32_t>(local_q), static_cast<uint32_t>(T)),
                           dim3(32), 0, stream,
                           d_qkvg, d_split_scratch, d_out, T, local_q, local_kv, n_splits);
        return;
    }
    // Fast GQA-8 Shared Split-K FlashDecoding fallback for T == 1 when gqa_ratio is a multiple of 8 (not 16)
    if (T == 1 && d_split_scratch != nullptr && gqa_ratio >= 8 && (gqa_ratio % 8 == 0)) {
        const int n_splits = (d_pos_ptr != nullptr) ? 16 : ((pos_start >= 16384) ? 64 : 16);
        hipLaunchKernelGGL(mg_gqa_decode_splitk_s1_kernel, dim3(local_q / 8, n_splits), dim3(256), 0, stream,
                           d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                           kv.kv_codec, kv.capacity, kv.is_local ? 1 : 0, sliding_window,
                           d_split_scratch, pos_start, d_pos_ptr, local_q, local_kv, n_splits);
        hipLaunchKernelGGL(mg_gqa_splitk_stage2_kernel, dim3(local_q, 1), dim3(32), 0, stream,
                           d_qkvg, d_split_scratch, d_out, 1, local_q, local_kv, n_splits);
        return;
    }
    // Native gfx1201 BF16->FP32 WMMA FlashAttention-2 Prefill & Static-Graph T=16 DFlash Verify (T >= 16)!
    if (T >= 16) {
        const bool is_fp8 = (kv.kv_codec == KVCodec::FP8);
        const bool pow2   = (kv.capacity > 0) && ((kv.capacity & (kv.capacity - 1)) == 0);
        const int  kmask  = pow2 ? (kv.capacity - 1) : 0;
        // Token-major grouped GQA-16 prefill (stages KV once per 16-head group, bit-identical to legacy).
        // Dispatch once grid saturates all 64 RDNA 4 CUs (T >= 128 for TP=1/2KV, T >= 256 for TP=2/1KV).
        // ROQ_MG_GQA_GROUPED=0 disables grouped dispatch for A/B parity & profiling.
        static const bool grouped_ok = [] {
            const char* e = std::getenv("ROQ_MG_GQA_GROUPED");
            return !(e != nullptr && e[0] == '0');
        }();
        if (grouped_ok && local_kv > 0 && local_q == local_kv * 16 &&
            local_kv * ((T + 3) / 4) >= 64) {
            const dim3 grid(local_kv, (T + 3) / 4);
            auto launch = [&](auto fp8_tag, auto loc_tag, auto p2_tag) {
                hipLaunchKernelGGL((mg_gqa_prefill_grouped_wmma_kernel<decltype(fp8_tag)::value,
                                                                       decltype(loc_tag)::value,
                                                                       decltype(p2_tag)::value>),
                                   grid, dim3(128), 0, stream,
                                   d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                                   kv.capacity, kmask, sliding_window,
                                   d_out, T, pos_start, d_pos_ptr, local_q, local_kv);
            };
            if (is_fp8) {
                if (kv.is_local) {
                    if (pow2) launch(std::true_type{}, std::true_type{}, std::true_type{});
                    else      launch(std::true_type{}, std::true_type{}, std::false_type{});
                } else {
                    launch(std::true_type{}, std::false_type{}, std::true_type{});
                }
            } else {
                if (kv.is_local) {
                    if (pow2) launch(std::false_type{}, std::true_type{}, std::true_type{});
                    else      launch(std::false_type{}, std::true_type{}, std::false_type{});
                } else {
                    launch(std::false_type{}, std::false_type{}, std::true_type{});
                }
            }
            return;
        }
        const dim3 grid(local_q, (T + 15) / 16);
        auto launch = [&](auto fp8_tag, auto loc_tag, auto p2_tag) {
            hipLaunchKernelGGL((mg_gqa_prefill_wmma_kernel<decltype(fp8_tag)::value,
                                                           decltype(loc_tag)::value,
                                                           decltype(p2_tag)::value>),
                               grid, dim3(128), 0, stream,
                               d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                               kv.capacity, kmask, sliding_window,
                               d_out, T, pos_start, d_pos_ptr, local_q, local_kv);
        };
        if (is_fp8) {
            if (kv.is_local) {
                if (pow2) launch(std::true_type{}, std::true_type{}, std::true_type{});
                else      launch(std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                launch(std::true_type{}, std::false_type{}, std::true_type{});
            }
        } else {
            if (kv.is_local) {
                if (pow2) launch(std::false_type{}, std::true_type{}, std::true_type{});
                else      launch(std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                launch(std::false_type{}, std::false_type{}, std::true_type{});
            }
        }
        return;
    }
    // General Split-K on long global contexts (T <= 4 and pos >= 2048)
    int est_pos = pos_start + T - 1;
    if (!kv.is_local && d_split_scratch != nullptr && T <= 4 && est_pos >= 2048 && d_pos_ptr == nullptr) {
        int n_splits = (est_pos >= 65536) ? 64 : ((est_pos >= 16384) ? 32 : 16);
        hipLaunchKernelGGL(mg_gqa_splitk_stage1_kernel, dim3(local_q, n_splits, T), dim3(32), 0, stream,
                           d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                           kv.kv_codec, d_split_scratch, T, pos_start, nullptr, local_q, local_kv, n_splits);
        hipLaunchKernelGGL(mg_gqa_splitk_stage2_kernel, dim3(local_q, T), dim3(32), 0, stream,
                           d_qkvg, d_split_scratch, d_out, T, local_q, local_kv, n_splits);
        return;
    }
    hipLaunchKernelGGL(mg_gqa_direct_gate_kernel, dim3(local_q, T), dim3(32), 0, stream,
                       d_qkvg, kv.d_k_data, kv.d_v_data, kv.d_k_scale, kv.d_v_scale,
                       kv.kv_codec, kv.capacity, kv.is_local ? 1 : 0, sliding_window,
                       d_out, T, pos_start, d_pos_ptr, local_q, local_kv);
}

void launch_mg_qkv_prep_kv_write_batch(float* d_qkvg,
                                       uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                       __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                       const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                       KVCodec kvc, bool is_local,
                                       int B, int local_q, int local_kv,
                                       float rms_eps, float qk_scale, float rope_theta,
                                       hipStream_t stream) {
    hipLaunchKernelGGL(mg_qkv_prep_kv_write_batch_kernel, dim3(B), dim3(128), 0, stream,
                       d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                       kvc, is_local ? 1 : 0, B, local_q, local_kv, rms_eps, qk_scale, rope_theta);
}

void launch_mg_gqa_attn_gate_batch(const float* d_qkvg,
                                   uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                   __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                   const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                   KVCodec kvc, bool is_local, int sliding_window,
                                   float* d_out, int B, int local_q, int local_kv,
                                   hipStream_t stream) {
    hipLaunchKernelGGL(mg_gqa_direct_gate_batch_kernel, dim3(local_q, B), dim3(256), 0, stream,
                       d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                       kvc, is_local ? 1 : 0, sliding_window, d_out, B, local_q, local_kv);
}

void launch_mg_swiglu(const float* d_gate_up, float* d_act, int T, int I_local, hipStream_t stream) {
    dim3 grid(((I_local + 3) / 4 + 255) / 256, T);
    hipLaunchKernelGGL(mg_swiglu_kernel, grid, dim3(256), 0, stream, d_gate_up, d_act, T, I_local);
}

void launch_mg_logit_softcap(float* d_logits, int T, int V_local,
                             float output_multiplier, float softcap, hipStream_t stream) {
    size_t tot = static_cast<size_t>(T) * V_local;
    int blocks = static_cast<int>((tot + 255) / 256);
    hipLaunchKernelGGL(mg_logit_softcap_kernel, dim3(blocks), dim3(256), 0, stream,
                       d_logits, T, V_local, output_multiplier / softcap, softcap);
}

void launch_mg_argmax(const float* d_logits, int T, int V_local,
                      float* d_out_val, int32_t* d_out_idx, hipStream_t stream) {
    hipLaunchKernelGGL(mg_argmax_kernel, dim3(T), dim3(256), 0, stream,
                       d_logits, T, V_local, d_out_val, d_out_idx);
}

__global__ void mg_copy_rows_strided_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int T, int cols, int src_stride,
                                            int dst_stride, int dst_col_off) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (t < T && c < cols) {
        dst[static_cast<size_t>(t) * dst_stride + dst_col_off + c] =
            src[static_cast<size_t>(t) * src_stride + c];
    }
}

void launch_mg_copy_rows_strided(const float* d_src, float* d_dst,
                                 int T, int cols, int dst_stride, int dst_col_off,
                                 hipStream_t stream, int src_stride) {
    if (T <= 0 || cols <= 0) return;
    int ss = (src_stride > 0) ? src_stride : cols;
    dim3 g(static_cast<uint32_t>((cols + 255) / 256), static_cast<uint32_t>(T));
    hipLaunchKernelGGL(mg_copy_rows_strided_kernel, g, dim3(256), 0, stream,
                       d_src, d_dst, T, cols, ss, dst_stride, dst_col_off);
}

// ============================================================================
// 12. DFlash-2 Block-16 Speculative Drafting Kernels (AMD gfx1201, SCR=0B)
// ============================================================================
namespace {

__device__ __forceinline__ void mg_dflash_weighted_head128_norm_rope(const float* head_ptr,
                                                                     const float* w_norm,
                                                                     int lane, float rms_eps,
                                                                     float rope_theta, int pos,
                                                                     float out4[4]) {
    float v0 = mg_round_bf16(head_ptr[lane]);
    float v1 = mg_round_bf16(head_ptr[lane + 32]);
    float v2 = mg_round_bf16(head_ptr[lane + 64]);
    float v3 = mg_round_bf16(head_ptr[lane + 96]);

    float ss = mg_wave32_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float rstd = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
    v0 = mg_round_bf16(v0 * rstd * w_norm[lane]);
    v1 = mg_round_bf16(v1 * rstd * w_norm[lane + 32]);
    v2 = mg_round_bf16(v2 * rstd * w_norm[lane + 64]);
    v3 = mg_round_bf16(v3 * rstd * w_norm[lane + 96]);

    if (rope_theta > 0.0f) {
        float f0 = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(lane * 2) / 128.0f);
        float f1 = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>((lane + 32) * 2) / 128.0f);
        float c0, s0, c1, s1;
        __sincosf(f0, &s0, &c0);
        __sincosf(f1, &s1, &c1);
        float nv0 = mg_round_bf16(v0 * c0 - v2 * s0);
        float nv2 = mg_round_bf16(v2 * c0 + v0 * s0);
        float nv1 = mg_round_bf16(v1 * c1 - v3 * s1);
        float nv3 = mg_round_bf16(v3 * c1 + v1 * s1);
        v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
    }
    out4[0] = v0; out4[1] = v1; out4[2] = v2; out4[3] = v3;
}

__global__ __launch_bounds__(256)
void mg_dflash_res_add_std_rmsnorm_kernel(float* __restrict__ res,
                                          const float* __restrict__ sub,
                                          const float* __restrict__ w,
                                          float* __restrict__ out,
                                          int T, int H, float eps) {
    __shared__ float part[8];
    const int r = blockIdx.x;
    if (r >= T) return;
    const int t = threadIdx.x;
    const int sg = t >> 5, lane = t & 31;

    float* rr = res + static_cast<size_t>(r) * H;
    const float* sr = sub + static_cast<size_t>(r) * H;
    float* orow = out + static_cast<size_t>(r) * H;

    float ss = 0.0f;
    for (int d = t; d < H; d += 256) {
        float rv = mg_round_bf16(mg_round_bf16(rr[d]) + mg_round_bf16(sr[d]));
        rr[d] = rv;
        ss = fmaf(rv, rv, ss);
    }
    ss = mg_wave32_sum(ss);
    if (lane == 0) part[sg] = ss;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    const float rstd = rsqrtf(tot / static_cast<float>(H) + eps);

    for (int d = t; d < H; d += 256) {
        orow[d] = mg_round_bf16(rr[d] * rstd * w[d]);
    }
}

__global__ __launch_bounds__(256)
void mg_dflash_grouped_conv_kernel(const float* __restrict__ x,
                                   const float* __restrict__ coeff,
                                   const float* __restrict__ base_kernel,
                                   float* __restrict__ out,
                                   int side, int T, int H, int group_size, int block_size) {
    const int c4 = (blockIdx.x * 256 + threadIdx.x) << 2;
    const int r = blockIdx.y;
    if (c4 >= H || r >= T) return;

    const int G = H / group_size;
    const int g = c4 / group_size;
    const int pos_in_blk = ((block_size & (block_size - 1)) == 0)
                           ? (r & (block_size - 1)) : (r % block_size);

    const float* b0p = base_kernel + static_cast<size_t>(side * 2 + 0) * H + c4;
    const float* b1p = base_kernel + static_cast<size_t>(side * 2 + 1) * H + c4;
    const float d0 = coeff[(static_cast<size_t>(r) * 4 + side * 2 + 0) * G + g];
    const float d1 = coeff[(static_cast<size_t>(r) * 4 + side * 2 + 1) * G + g];

    const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * H + c4);
    const float4 b0 = *reinterpret_cast<const float4*>(b0p);
    float o0 = (b0.x + d0) * xv.x;
    float o1 = (b0.y + d0) * xv.y;
    float o2 = (b0.z + d0) * xv.z;
    float o3 = (b0.w + d0) * xv.w;

    if (pos_in_blk >= 1) {
        const float4 xp = *reinterpret_cast<const float4*>(x + static_cast<size_t>(r - 1) * H + c4);
        const float4 b1 = *reinterpret_cast<const float4*>(b1p);
        o0 = fmaf(b1.x + d1, xp.x, o0);
        o1 = fmaf(b1.y + d1, xp.y, o1);
        o2 = fmaf(b1.z + d1, xp.z, o2);
        o3 = fmaf(b1.w + d1, xp.w, o3);
    }

    *reinterpret_cast<float4*>(out + static_cast<size_t>(r) * H + c4) =
        make_float4(mg_round_bf16(o0), mg_round_bf16(o1), mg_round_bf16(o2), mg_round_bf16(o3));
}

__global__ __launch_bounds__(256)
void mg_dflash_ctx_kv_store_kernel(const float* __restrict__ ctx_kv,
                                   const float* __restrict__ k_norms_packed,
                                   uint16_t* __restrict__ k_ring,
                                   uint16_t* __restrict__ v_ring,
                                   int num_layers, int ring_cap, int T_ctx,
                                   int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                   int local_kv, float rms_eps, float rope_theta) {
    const int l = blockIdx.x;
    const int r = blockIdx.y;
    if (l >= num_layers || r >= T_ctx) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (wid >= local_kv) return;

    const int pos = (d_pos_ptr ? d_pos_ptr[0] : pos_start) + r;
    const int slot = pos & (ring_cap - 1);
    const size_t row_stride = static_cast<size_t>(num_layers) * 2 * local_kv * 128;
    const float* layer_row = ctx_kv + static_cast<size_t>(r) * row_stride
                           + static_cast<size_t>(l) * (2 * local_kv * 128);
    const float* k_src = layer_row + static_cast<size_t>(wid) * 128;
    const float* v_src = layer_row + static_cast<size_t>(local_kv + wid) * 128;
    const float* kn_w  = k_norms_packed + static_cast<size_t>(l) * 128;

    float k4[4];
    mg_dflash_weighted_head128_norm_rope(k_src, kn_w, lane, rms_eps, rope_theta, pos, k4);

    const size_t dst_off = ((static_cast<size_t>(l) * ring_cap + slot) * local_kv + wid) * 128;
    uint16_t* kd = k_ring + dst_off;
    uint16_t* vd = v_ring + dst_off;
    kd[lane]      = mg_f32_to_bf16(k4[0]);
    kd[lane + 32] = mg_f32_to_bf16(k4[1]);
    kd[lane + 64] = mg_f32_to_bf16(k4[2]);
    kd[lane + 96] = mg_f32_to_bf16(k4[3]);

    vd[lane]      = mg_f32_to_bf16(v_src[lane]);
    vd[lane + 32] = mg_f32_to_bf16(v_src[lane + 32]);
    vd[lane + 64] = mg_f32_to_bf16(v_src[lane + 64]);
    vd[lane + 96] = mg_f32_to_bf16(v_src[lane + 96]);
}

__global__ __launch_bounds__(256)
void mg_dflash_qkv_norm_rope_kernel(float* __restrict__ qkv,
                                    const float* __restrict__ q_norm,
                                    const float* __restrict__ k_norm,
                                    int T_q, int pos_start, const int32_t* __restrict__ d_pos_ptr,
                                    int local_q, int local_kv, float rms_eps, float rope_theta) {
    const int r = blockIdx.x;
    if (r >= T_q) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int pos = (d_pos_ptr ? d_pos_ptr[0] : pos_start) + r;
    const size_t stride = static_cast<size_t>(local_q + 2 * local_kv) * 128;
    float* row = qkv + static_cast<size_t>(r) * stride;
    float* q_base = row;
    float* k_base = row + static_cast<size_t>(local_q) * 128;
    float* v_base = k_base + static_cast<size_t>(local_kv) * 128;

    for (int h = wid; h < local_q; h += 8) {
        float q4[4];
        float* qp = q_base + static_cast<size_t>(h) * 128;
        mg_dflash_weighted_head128_norm_rope(qp, q_norm, lane, rms_eps, rope_theta, pos, q4);
        qp[lane]      = q4[0];
        qp[lane + 32] = q4[1];
        qp[lane + 64] = q4[2];
        qp[lane + 96] = q4[3];
    }
    for (int h = wid; h < local_kv; h += 8) {
        float k4[4];
        float* kp = k_base + static_cast<size_t>(h) * 128;
        mg_dflash_weighted_head128_norm_rope(kp, k_norm, lane, rms_eps, rope_theta, pos, k4);
        kp[lane]      = k4[0];
        kp[lane + 32] = k4[1];
        kp[lane + 64] = k4[2];
        kp[lane + 96] = k4[3];
    }
    for (int h = wid; h < local_kv; h += 8) {
        float* vp = v_base + static_cast<size_t>(h) * 128;
        vp[lane]      = mg_round_bf16(vp[lane]);
        vp[lane + 32] = mg_round_bf16(vp[lane + 32]);
        vp[lane + 64] = mg_round_bf16(vp[lane + 64]);
        vp[lane + 96] = mg_round_bf16(vp[lane + 96]);
    }
}

__global__ __launch_bounds__(128)
void mg_dflash_attn_wmma_kernel(const float* __restrict__ qkv,
                                const uint16_t* __restrict__ k_ring,
                                const uint16_t* __restrict__ v_ring,
                                float* __restrict__ out,
                                int ring_mask, int sliding_window,
                                int T_q, int ctx_len_static, const int32_t* __restrict__ d_ctx_len_ptr,
                                int local_q, int local_kv) {
    const int h = blockIdx.x;
    if (h >= local_q || T_q <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int h_kv      = h / (local_q / local_kv);
    const size_t stride = static_cast<size_t>(local_q + 2 * local_kv) * 128;

    const int ctx_len     = d_ctx_len_ptr ? d_ctx_len_ptr[0] : ctx_len_static;
    const int blk_k_start = (sliding_window > 0 && ctx_len >= sliding_window)
                            ? (ctx_len - sliding_window + 1) : 0;
    const int blk_k_end   = ctx_len + T_q;

    __shared__ __bf16 sQ[16][128];
    __shared__ __bf16 sKV[64][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  sS[16][64];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    constexpr float ATTN_SCALE = 0.08838834764831845f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int r  = idx >> 5;
        const int c4 = (idx & 31) << 2;
        if (r < T_q) {
            const float* qp = qkv + static_cast<size_t>(r) * stride + static_cast<size_t>(h) * 128 + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<__bf16>(v.x * ATTN_SCALE);
            sQ[r][c4 + 1] = static_cast<__bf16>(v.y * ATTN_SCALE);
            sQ[r][c4 + 2] = static_cast<__bf16>(v.z * ATTN_SCALE);
            sQ[r][c4 + 3] = static_cast<__bf16>(v.w * ATTN_SCALE);
        } else {
            sQ[r][c4 + 0] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 1] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 2] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    mg_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        mg_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    if (p < ctx_len) {
                        const int slot = p & ring_mask;
                        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                        const uint2 k4 = *reinterpret_cast<const uint2*>(k_ring + hs * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    } else {
                        const int qr = p - ctx_len;
                        const float* kp = qkv + static_cast<size_t>(qr) * stride
                                        + static_cast<size_t>(local_q + h_kv) * 128 + d_base + dl;
                        float4 kv = *reinterpret_cast<const float4*>(kp);
                        sKV[kl][dl + 0] = static_cast<__bf16>(kv.x);
                        sKV[kl][dl + 1] = static_cast<__bf16>(kv.y);
                        sKV[kl][dl + 2] = static_cast<__bf16>(kv.z);
                        sKV[kl][dl + 3] = static_cast<__bf16>(kv.w);
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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

        // Non-causal Sliding-2048 mask (every query attends to [max(0, q_pos - sw + 1) .. ctx_len + T_q - 1])
        const int kl    = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r     = lane_half * 8 + i;
            const int q_pos = ctx_len + r;
            const int q_k0  = (sliding_window > 0 && q_pos >= sliding_window)
                              ? (q_pos - sliding_window + 1) : 0;
            const bool ok   = (r < T_q) && (kl < k_cnt) && (k_pos >= q_k0);
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = mg_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mg_wave32_sum(e0 + e1);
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

        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    if (p < ctx_len) {
                        const int slot = p & ring_mask;
                        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                        const __bf16* vp = reinterpret_cast<const __bf16*>(v_ring) + hs * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    } else {
                        const int qr = p - ctx_len;
                        const float* vp = qkv + static_cast<size_t>(qr) * stride
                                        + static_cast<size_t>(local_q + local_kv + h_kv) * 128 + d_base + dl;
                        float4 vv = *reinterpret_cast<const float4*>(vp);
                        sKV[dl + 0][kl] = static_cast<__bf16>(vv.x);
                        sKV[dl + 1][kl] = static_cast<__bf16>(vv.y);
                        sKV[dl + 2][kl] = static_cast<__bf16>(vv.z);
                        sKV[dl + 3][kl] = static_cast<__bf16>(vv.w);
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < T_q) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                out[static_cast<size_t>(r) * local_q * 128 + static_cast<size_t>(h) * 128 + d] =
                    mg_round_bf16(o_acc[dq][i] * inv_l);
            }
        }
    }
}

// 12e-SplitK: 128-Block Split-K BF16->FP32 WMMA Non-Causal Sliding-2048 GQA Attention for DFlash-2 (SCR=0B)
// Saturates all 64 R9700 CUs on TP=2 (16 heads x 8 splits = 128 blocks) and TP=1 (32 heads x 4 splits = 128 blocks)!
__global__ __launch_bounds__(128)
void mg_dflash_attn_wmma_splitk_s1_kernel(const float* __restrict__ qkv,
                                          const uint16_t* __restrict__ k_ring,
                                          const uint16_t* __restrict__ v_ring,
                                          float* __restrict__ partial, // [T_q, local_q, num_splits, 130]
                                          int ring_mask, int sliding_window,
                                          int T_q, int ctx_len_static, const int32_t* __restrict__ d_ctx_len_ptr,
                                          int local_q, int local_kv, int num_splits) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    if (h >= local_q || s >= num_splits || T_q <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int h_kv      = h / (local_q / local_kv);
    const size_t stride = static_cast<size_t>(local_q + 2 * local_kv) * 128;

    const int ctx_len     = d_ctx_len_ptr ? d_ctx_len_ptr[0] : ctx_len_static;
    const int blk_k_start = (sliding_window > 0 && ctx_len >= sliding_window)
                            ? (ctx_len - sliding_window + 1) : 0;
    const int blk_k_end   = ctx_len + T_q;
    const int k_len       = blk_k_end - blk_k_start;
    const int chunk       = (k_len + num_splits - 1) / num_splits;
    const int p0          = blk_k_start + s * chunk;
    const int p1          = min(blk_k_end, p0 + chunk);

    if (p0 >= p1) {
        if (tid < T_q) {
            float* pb = partial + ((static_cast<size_t>(tid) * local_q + h) * num_splits + s) * 130;
            pb[128] = -FLT_MAX;
            pb[129] = 0.0f;
        }
        return;
    }

    __shared__ __bf16 sQ[16][128];
    __shared__ __bf16 sKV[64][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  sS[16][64];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    constexpr float ATTN_SCALE = 0.08838834764831845f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int r  = idx >> 5;
        const int c4 = (idx & 31) << 2;
        if (r < T_q) {
            const float* qp = qkv + static_cast<size_t>(r) * stride + static_cast<size_t>(h) * 128 + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<__bf16>(v.x * ATTN_SCALE);
            sQ[r][c4 + 1] = static_cast<__bf16>(v.y * ATTN_SCALE);
            sQ[r][c4 + 2] = static_cast<__bf16>(v.z * ATTN_SCALE);
            sQ[r][c4 + 3] = static_cast<__bf16>(v.w * ATTN_SCALE);
        } else {
            sQ[r][c4 + 0] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 1] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 2] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    mg_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = p0; k0 < p1; k0 += 64) {
        const int k_cnt = min(64, p1 - k0);

        mg_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    if (p < ctx_len) {
                        const int slot = p & ring_mask;
                        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                        const uint2 k4 = *reinterpret_cast<const uint2*>(k_ring + hs * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    } else {
                        const int qr = p - ctx_len;
                        const float* kp = qkv + static_cast<size_t>(qr) * stride
                                        + static_cast<size_t>(local_q + h_kv) * 128 + d_base + dl;
                        float4 kv = *reinterpret_cast<const float4*>(kp);
                        sKV[kl][dl + 0] = static_cast<__bf16>(kv.x);
                        sKV[kl][dl + 1] = static_cast<__bf16>(kv.y);
                        sKV[kl][dl + 2] = static_cast<__bf16>(kv.z);
                        sKV[kl][dl + 3] = static_cast<__bf16>(kv.w);
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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

        const int kl    = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r     = lane_half * 8 + i;
            const int q_pos = ctx_len + r;
            const int q_k0  = (sliding_window > 0 && q_pos >= sliding_window)
                              ? (q_pos - sliding_window + 1) : 0;
            const bool ok   = (r < T_q) && (kl < k_cnt) && (k_pos >= q_k0);
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = mg_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mg_wave32_sum(e0 + e1);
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

        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    if (p < ctx_len) {
                        const int slot = p & ring_mask;
                        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                        const __bf16* vp = reinterpret_cast<const __bf16*>(v_ring) + hs * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    } else {
                        const int qr = p - ctx_len;
                        const float* vp = qkv + static_cast<size_t>(qr) * stride
                                        + static_cast<size_t>(local_q + local_kv + h_kv) * 128 + d_base + dl;
                        float4 vv = *reinterpret_cast<const float4*>(vp);
                        sKV[dl + 0][kl] = static_cast<__bf16>(vv.x);
                        sKV[dl + 1][kl] = static_cast<__bf16>(vv.y);
                        sKV[dl + 2][kl] = static_cast<__bf16>(vv.z);
                        sKV[dl + 3][kl] = static_cast<__bf16>(vv.w);
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < T_q) {
                float* pb = partial + ((static_cast<size_t>(r) * local_q + h) * num_splits + s) * 130;
                pb[d] = o_acc[dq][i];
            }
        }
    }
    if (tid < T_q) {
        float* pb = partial + ((static_cast<size_t>(tid) * local_q + h) * num_splits + s) * 130;
        pb[128] = (s_l[tid] > 0.0f) ? s_m[tid] : -FLT_MAX;
        pb[129] = s_l[tid];
    }
}

__global__ __launch_bounds__(32)
void mg_dflash_attn_splitk_s2_kernel(const float* __restrict__ partial,
                                     float* __restrict__ out,
                                     int T_q, int local_q, int num_splits) {
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    if (h >= local_q || r >= T_q) return;
    const int lane = threadIdx.x;

    const float* base = partial + (static_cast<size_t>(r) * local_q + h) * num_splits * 130;
    float g_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) g_max = fmaxf(g_max, base[s * 130 + 128]);

    float g_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* pb = base + s * 130;
        const float ms = pb[128], ls = pb[129];
        if (ls <= 0.0f) continue;
        const float w = __expf(ms - g_max);
        g_sum = fmaf(ls, w, g_sum);
        o0 = fmaf(pb[lane],      w, o0);
        o1 = fmaf(pb[lane + 32], w, o1);
        o2 = fmaf(pb[lane + 64], w, o2);
        o3 = fmaf(pb[lane + 96], w, o3);
    }
    const float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = out + static_cast<size_t>(r) * local_q * 128 + static_cast<size_t>(h) * 128;
    dst[lane]      = mg_round_bf16(o0 * inv_l);
    dst[lane + 32] = mg_round_bf16(o1 * inv_l);
    dst[lane + 64] = mg_round_bf16(o2 * inv_l);
    dst[lane + 96] = mg_round_bf16(o3 * inv_l);
}

__global__ __launch_bounds__(256)
void mg_logits_topk16_stage1_kernel(const float* __restrict__ logits,
                                    int M, int V_local,
                                    float* __restrict__ blk_vals,
                                    int32_t* __restrict__ blk_idx) {
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_t[8];
    __shared__ int32_t s_win_t;

    const int b = blockIdx.x; // 0..31
    const int m = blockIdx.y; // 0..M-1
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (V_local + 31) / 32;
    const int v0 = b * chunk;
    const int v1 = min(V_local, v0 + chunk);
    const float* row = logits + static_cast<size_t>(m) * V_local;

    float   v_top0 = -FLT_MAX, v_top1 = -FLT_MAX, v_top2 = -FLT_MAX, v_top3 = -FLT_MAX;
    int32_t i_top0 = -1,       i_top1 = -1,       i_top2 = -1,       i_top3 = -1;

    for (int i = v0 + tid; i < v1; i += 256) {
        float val = row[i];
        if (val > v_top3) {
            if (val > v_top0) {
                v_top3 = v_top2; i_top3 = i_top2;
                v_top2 = v_top1; i_top2 = i_top1;
                v_top1 = v_top0; i_top1 = i_top0;
                v_top0 = val;    i_top0 = i;
            } else if (val > v_top1) {
                v_top3 = v_top2; i_top3 = i_top2;
                v_top2 = v_top1; i_top2 = i_top1;
                v_top1 = val;    i_top1 = i;
            } else if (val > v_top2) {
                v_top3 = v_top2; i_top3 = i_top2;
                v_top2 = val;    i_top2 = i;
            } else {
                v_top3 = val;    i_top3 = i;
            }
        }
    }

    float* out_v = blk_vals + (static_cast<size_t>(m) * 32 + b) * 16;
    int32_t* out_i = blk_idx + (static_cast<size_t>(m) * 32 + b) * 16;

    #pragma nounroll
    for (int k = 0; k < 16; ++k) {
        float wv = v_top0;
        int32_t wi = i_top0;
        int32_t wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(wv, off, 32);
            int32_t pi = __shfl_down(wi, off, 32);
            int32_t pt = __shfl_down(wt, off, 32);
            if (pv > wv || (pv == wv && pi >= 0 && (wi < 0 || pi < wi))) { wv = pv; wi = pi; wt = pt; }
        }
        if (lane == 0) { s_v[wid] = wv; s_i[wid] = wi; s_t[wid] = wt; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_v[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_i[lane] : -1;
            int32_t bt = (lane < 8) ? s_t[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                int32_t pt = __shfl_down(bt, off, 32);
                if (pv > bv || (pv == bv && pi >= 0 && (bi < 0 || pi < bi))) { bv = pv; bi = pi; bt = pt; }
            }
            if (lane == 0) {
                out_v[k] = bv;
                out_i[k] = bi;
                s_win_t = bt;
            }
        }
        __syncthreads();
        if (tid == s_win_t) {
            v_top0 = v_top1; i_top0 = i_top1;
            v_top1 = v_top2; i_top1 = i_top2;
            v_top2 = v_top3; i_top2 = i_top3;
            v_top3 = -FLT_MAX; i_top3 = -1;
        }
    }
}

__global__ __launch_bounds__(256)
void mg_logits_topk16_stage2_kernel(const float* __restrict__ blk_vals,
                                    const int32_t* __restrict__ blk_idx,
                                    int M,
                                    float* __restrict__ out_vals,
                                    int32_t* __restrict__ out_idx) {
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_t[8];
    __shared__ int32_t s_win_t;

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const float* iv = blk_vals + static_cast<size_t>(m) * 512;
    const int32_t* ii = blk_idx + static_cast<size_t>(m) * 512;
    float   v0 = iv[tid],       v1 = iv[tid + 256];
    int32_t i0 = ii[tid],       i1 = ii[tid + 256];
    if (v1 > v0 || (v1 == v0 && i1 >= 0 && (i0 < 0 || i1 < i0))) {
        float tv = v0; v0 = v1; v1 = tv;
        int32_t ti = i0; i0 = i1; i1 = ti;
    }

    float* ov = out_vals + static_cast<size_t>(m) * 16;
    int32_t* oi = out_idx + static_cast<size_t>(m) * 16;

    #pragma nounroll
    for (int k = 0; k < 16; ++k) {
        float wv = v0;
        int32_t wi = i0;
        int32_t wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down(wv, off, 32);
            int32_t pi = __shfl_down(wi, off, 32);
            int32_t pt = __shfl_down(wt, off, 32);
            if (pv > wv || (pv == wv && pi >= 0 && (wi < 0 || pi < wi))) { wv = pv; wi = pi; wt = pt; }
        }
        if (lane == 0) { s_v[wid] = wv; s_i[wid] = wi; s_t[wid] = wt; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_v[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_i[lane] : -1;
            int32_t bt = (lane < 8) ? s_t[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_down(bv, off, 32);
                int32_t pi = __shfl_down(bi, off, 32);
                int32_t pt = __shfl_down(bt, off, 32);
                if (pv > bv || (pv == bv && pi >= 0 && (bi < 0 || pi < bi))) { bv = pv; bi = pi; bt = pt; }
            }
            if (lane == 0) {
                ov[k] = bv;
                oi[k] = bi;
                s_win_t = bt;
            }
        }
        __syncthreads();
        if (tid == s_win_t) {
            v0 = v1; i0 = i1;
            v1 = -FLT_MAX; i1 = -1;
        }
    }
}

__device__ __forceinline__ float mg_splitmix64_u01(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(512)
void mg_dflash2_selector_walk_kernel(const int32_t* __restrict__ cand_ids,
                                     const float* __restrict__ unary_logits,
                                     const float* __restrict__ hidden_proj,
                                     const uint16_t* __restrict__ pred_cb,
                                     const uint16_t* __restrict__ succ_cb,
                                     int32_t anchor_token, const int32_t* __restrict__ d_anchor_ptr,
                                     int num_steps, int top_k, int rank, int vocab_size,
                                     float temperature, uint64_t rng_seed,
                                     int32_t* __restrict__ draft_tokens,
                                     float* __restrict__ realized_scores) {
    __shared__ float   s_pred_h[256];
    __shared__ float   s_scores[16];
    __shared__ int32_t s_prev_tok;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..15 -> candidate c
    const int lane = tid & 31;  // 0..31 -> 8 dims each for rank=256

    if (tid == 0) {
        int32_t a = d_anchor_ptr ? d_anchor_ptr[0] : anchor_token;
        if (a < 0) a = 0;
        if (a >= vocab_size) a = vocab_size - 1;
        s_prev_tok = a;
    }

    for (int s = 0; s < num_steps; ++s) {
        __syncthreads();
        const int32_t prev = s_prev_tok;

        // 1. Load predecessor_codebook[prev] * hidden_proj[s] (rounded to BF16 per vLLM DFlash2 spec)
        if (tid < rank) {
            const float pv = mg_bf16_to_f32(pred_cb[static_cast<size_t>(prev) * rank + tid]);
            const float hv = hidden_proj[static_cast<size_t>(s) * rank + tid];
            s_pred_h[tid] = mg_round_bf16(pv * hv);
        }
        __syncthreads();

        // 2. Each Wave32 (wid = 0..top_k-1) scores candidate c = wid via coalesced uint4 (8x BF16) loads
        if (wid < top_k) {
            int32_t ctok = cand_ids[static_cast<size_t>(s) * top_k + wid];
            if (ctok < 0) ctok = 0;
            if (ctok >= vocab_size) ctok = vocab_size - 1;

            float acc = 0.0f;
            for (int d0 = lane * 8; d0 < rank; d0 += 256) {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(ctok) * rank + d0);
                acc = fmaf(s_pred_h[d0 + 0], mg_bf16_to_f32(static_cast<uint16_t>(raw.x)),       acc);
                acc = fmaf(s_pred_h[d0 + 1], mg_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 2], mg_bf16_to_f32(static_cast<uint16_t>(raw.y)),       acc);
                acc = fmaf(s_pred_h[d0 + 3], mg_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 4], mg_bf16_to_f32(static_cast<uint16_t>(raw.z)),       acc);
                acc = fmaf(s_pred_h[d0 + 5], mg_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 6], mg_bf16_to_f32(static_cast<uint16_t>(raw.w)),       acc);
                acc = fmaf(s_pred_h[d0 + 7], mg_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), acc);
            }
            acc = mg_wave32_sum(acc);
            if (lane == 0) {
                const float sc = unary_logits[static_cast<size_t>(s) * top_k + wid] + acc;
                s_scores[wid] = sc;
                if (realized_scores) realized_scores[static_cast<size_t>(s) * top_k + wid] = sc;
            }
        }
        __syncthreads();

        // 3. Pick best candidate (exact greedy or temperature-softmax stochastic)
        if (tid == 0) {
            int best_c = 0;
            if (temperature <= 1e-6f) {
                float best_v = s_scores[0];
                for (int c = 1; c < top_k; ++c) {
                    if (s_scores[c] > best_v) { best_v = s_scores[c]; best_c = c; }
                }
            } else {
                float mx = s_scores[0];
                for (int c = 1; c < top_k; ++c) mx = fmaxf(mx, s_scores[c]);
                const float inv_t = 1.0f / temperature;
                float sum = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    float e = __expf((s_scores[c] - mx) * inv_t);
                    s_scores[c] = e;
                    sum += e;
                }
                const float u = mg_splitmix64_u01(rng_seed ^ (static_cast<uint64_t>(s) * 0xD1B54A32D192ED03ULL)) * sum;
                float cum = 0.0f;
                best_c = top_k - 1;
                for (int c = 0; c < top_k; ++c) {
                    cum += s_scores[c];
                    if (u <= cum) { best_c = c; break; }
                }
            }
            int32_t chosen = cand_ids[static_cast<size_t>(s) * top_k + best_c];
            draft_tokens[s] = chosen;
            if (chosen < 0) chosen = 0;
            if (chosen >= vocab_size) chosen = vocab_size - 1;
            s_prev_tok = chosen;
        }
    }
}

__global__ __launch_bounds__(256)
void mg_dflash2_tp2_push_topk_kernel(const float* __restrict__ src_vals,
                                     const int32_t* __restrict__ src_idx,
                                     float* __restrict__ peer_vals_base,
                                     int32_t* __restrict__ peer_idx_base,
                                     uint32_t* __restrict__ peer_flag,
                                     uint32_t* __restrict__ my_seq,
                                     int count, int slot_stride) {
    __shared__ uint32_t s_seq;
    const int tid = threadIdx.x;
    if (tid == 0) {
        uint32_t nxt = *my_seq + 1u;
        *my_seq = nxt;
        s_seq = nxt;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    float* pv   = peer_vals_base + off;
    int32_t* pi = peer_idx_base  + off;
    for (int i = tid; i < count; i += 256) {
        pv[i] = src_vals[i];
        pi[i] = src_idx[i];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(512)
void mg_dflash2_tp2_merge_selector_walk_kernel(const float* __restrict__ v0,
                                               const int32_t* __restrict__ i0,
                                               int vocab_start0,
                                               const float* __restrict__ peer_v_base,
                                               const int32_t* __restrict__ peer_i_base,
                                               int vocab_start1,
                                               const uint32_t* __restrict__ local_flag,
                                               uint32_t* __restrict__ my_seq,
                                               int slot_stride,
                                               const float* __restrict__ hidden_proj,
                                               const uint16_t* __restrict__ pred_cb,
                                               const uint16_t* __restrict__ succ_cb,
                                               int32_t anchor_token,
                                               int num_steps, int top_k, int rank, int vocab_size,
                                               float temperature, uint64_t rng_seed,
                                               int32_t* __restrict__ draft_tokens,
                                               int32_t* __restrict__ out_cand_ids,
                                               float* __restrict__ realized_scores) {
    __shared__ uint32_t s_seq;
    __shared__ float    s_merged_v[15][16];
    __shared__ int32_t  s_merged_i[15][16];
    __shared__ float    s_pred_h[256];
    __shared__ float    s_scores[16];
    __shared__ int32_t  s_prev_tok;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // 1. Wait for Rank 1's P2P push of its [num_steps, top_k] top-k shards (<= 1.9 KB)
    if (tid == 0) {
        uint32_t seq = *my_seq + 1u;
        *my_seq = seq;
        s_seq = seq;
        while (__hip_atomic_load(local_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
        int32_t a = anchor_token;
        if (a < 0) a = 0;
        if (a >= vocab_size) a = vocab_size - 1;
        s_prev_tok = a;
    }
    __syncthreads();

    const size_t off = static_cast<size_t>(s_seq & 1u) * static_cast<size_t>(slot_stride);
    const float*   v1 = peer_v_base + off;
    const int32_t* i1 = peer_i_base + off;

    // 2. Parallel merge of all num_steps (1 thread per step s = 0..num_steps-1 -> 16-iter merge in ~0.3 us!)
    if (tid < num_steps) {
        const int s = tid;
        const float*   av = v0 + static_cast<size_t>(s) * top_k;
        const int32_t* ai = i0 + static_cast<size_t>(s) * top_k;
        const float*   bv = v1 + static_cast<size_t>(s) * top_k;
        const int32_t* bi = i1 + static_cast<size_t>(s) * top_k;
        int pa = 0, pb = 0;
        for (int k = 0; k < top_k; ++k) {
            if (pb >= top_k || (pa < top_k && av[pa] >= bv[pb])) {
                s_merged_v[s][k] = av[pa];
                s_merged_i[s][k] = vocab_start0 + ai[pa];
                ++pa;
            } else {
                s_merged_v[s][k] = bv[pb];
                s_merged_i[s][k] = vocab_start1 + bi[pb];
                ++pb;
            }
            if (out_cand_ids) {
                out_cand_ids[static_cast<size_t>(s) * top_k + k] = s_merged_i[s][k];
            }
        }
    }

    // 3. Sequential Rank-256 candidate selector walk over LDS-cached merged top-16!
    for (int s = 0; s < num_steps; ++s) {
        __syncthreads();
        const int32_t prev = s_prev_tok;

        if (tid < rank) {
            const float pv = mg_bf16_to_f32(pred_cb[static_cast<size_t>(prev) * rank + tid]);
            const float hv = hidden_proj[static_cast<size_t>(s) * rank + tid];
            s_pred_h[tid] = mg_round_bf16(pv * hv);
        }
        __syncthreads();

        if (wid < top_k) {
            int32_t ctok = s_merged_i[s][wid];
            if (ctok < 0) ctok = 0;
            if (ctok >= vocab_size) ctok = vocab_size - 1;

            float acc = 0.0f;
            for (int d0 = lane * 8; d0 < rank; d0 += 256) {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(ctok) * rank + d0);
                acc = fmaf(s_pred_h[d0 + 0], mg_bf16_to_f32(static_cast<uint16_t>(raw.x)),       acc);
                acc = fmaf(s_pred_h[d0 + 1], mg_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 2], mg_bf16_to_f32(static_cast<uint16_t>(raw.y)),       acc);
                acc = fmaf(s_pred_h[d0 + 3], mg_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 4], mg_bf16_to_f32(static_cast<uint16_t>(raw.z)),       acc);
                acc = fmaf(s_pred_h[d0 + 5], mg_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 6], mg_bf16_to_f32(static_cast<uint16_t>(raw.w)),       acc);
                acc = fmaf(s_pred_h[d0 + 7], mg_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), acc);
            }
            acc = mg_wave32_sum(acc);
            if (lane == 0) {
                const float sc = s_merged_v[s][wid] + acc;
                s_scores[wid] = sc;
                if (realized_scores) realized_scores[static_cast<size_t>(s) * top_k + wid] = sc;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_c = 0;
            if (temperature <= 1e-6f) {
                float best_v = s_scores[0];
                for (int c = 1; c < top_k; ++c) {
                    if (s_scores[c] > best_v) { best_v = s_scores[c]; best_c = c; }
                }
            } else {
                float mx = s_scores[0];
                for (int c = 1; c < top_k; ++c) mx = fmaxf(mx, s_scores[c]);
                const float inv_t = 1.0f / temperature;
                float sum = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    float e = __expf((s_scores[c] - mx) * inv_t);
                    s_scores[c] = e;
                    sum += e;
                }
                const float u = mg_splitmix64_u01(rng_seed ^ (static_cast<uint64_t>(s) * 0xD1B54A32D192ED03ULL)) * sum;
                float cum = 0.0f;
                best_c = top_k - 1;
                for (int c = 0; c < top_k; ++c) {
                    cum += s_scores[c];
                    if (u <= cum) { best_c = c; break; }
                }
            }
            int32_t chosen = s_merged_i[s][best_c];
            draft_tokens[s] = chosen;
            if (chosen < 0) chosen = 0;
            if (chosen >= vocab_size) chosen = vocab_size - 1;
            s_prev_tok = chosen;
        }
    }
}

} // namespace

void launch_mg_dflash_res_add_std_rmsnorm(float* d_res, const float* d_sub,
                                          const float* d_w, float* d_out,
                                          int T, int H, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(mg_dflash_res_add_std_rmsnorm_kernel, dim3(T), dim3(256), 0, stream,
                       d_res, d_sub, d_w, d_out, T, H, eps);
}

void launch_mg_dflash_grouped_conv(const float* d_x, const float* d_coeff,
                                   const float* d_base_kernel, float* d_out,
                                   int side, int T, int H, int group_size, int block_size,
                                   hipStream_t stream) {
    if (T <= 0 || H <= 0) return;
    dim3 grid(static_cast<uint32_t>(((H >> 2) + 255) / 256), static_cast<uint32_t>(T));
    hipLaunchKernelGGL(mg_dflash_grouped_conv_kernel, grid, dim3(256), 0, stream,
                       d_x, d_coeff, d_base_kernel, d_out, side, T, H, group_size, block_size);
}

void launch_mg_dflash_ctx_kv_store(const float* d_ctx_kv, const float* d_k_norms_packed,
                                   uint16_t* d_k_ring, uint16_t* d_v_ring,
                                   int num_layers, int ring_cap, int T_ctx,
                                   int pos_start, const int32_t* d_pos_ptr,
                                   int local_kv, float rms_eps, float rope_theta,
                                   hipStream_t stream) {
    if (T_ctx <= 0 || num_layers <= 0) return;
    dim3 grid(static_cast<uint32_t>(num_layers), static_cast<uint32_t>(T_ctx));
    hipLaunchKernelGGL(mg_dflash_ctx_kv_store_kernel, grid, dim3(256), 0, stream,
                       d_ctx_kv, d_k_norms_packed, d_k_ring, d_v_ring,
                       num_layers, ring_cap, T_ctx, pos_start, d_pos_ptr,
                       local_kv, rms_eps, rope_theta);
}

void launch_mg_dflash_qkv_norm_rope(float* d_qkv,
                                    const float* d_q_norm, const float* d_k_norm,
                                    int T_q, int pos_start, const int32_t* d_pos_ptr,
                                    int local_q, int local_kv, float rms_eps, float rope_theta,
                                    hipStream_t stream) {
    if (T_q <= 0) return;
    hipLaunchKernelGGL(mg_dflash_qkv_norm_rope_kernel, dim3(T_q), dim3(256), 0, stream,
                       d_qkv, d_q_norm, d_k_norm, T_q, pos_start, d_pos_ptr,
                       local_q, local_kv, rms_eps, rope_theta);
}

void launch_mg_dflash_attn_wmma(const float* d_qkv,
                                const uint16_t* d_k_ring_layer, const uint16_t* d_v_ring_layer,
                                float* d_out, int ring_cap, int sliding_window,
                                int T_q, int ctx_len_static, const int32_t* d_ctx_len_ptr,
                                int local_q, int local_kv, hipStream_t stream,
                                float* d_split_scratch) {
    if (T_q <= 0 || local_q <= 0) return;
    if (d_split_scratch != nullptr && T_q <= 16) {
        const int n_splits = (local_q <= 16) ? 8 : 4;
        hipLaunchKernelGGL(mg_dflash_attn_wmma_splitk_s1_kernel,
                           dim3(static_cast<uint32_t>(local_q), static_cast<uint32_t>(n_splits)),
                           dim3(128), 0, stream,
                           d_qkv, d_k_ring_layer, d_v_ring_layer, d_split_scratch,
                           ring_cap - 1, sliding_window, T_q, ctx_len_static, d_ctx_len_ptr,
                           local_q, local_kv, n_splits);
        hipLaunchKernelGGL(mg_dflash_attn_splitk_s2_kernel,
                           dim3(static_cast<uint32_t>(local_q), static_cast<uint32_t>(T_q)),
                           dim3(32), 0, stream,
                           d_split_scratch, d_out, T_q, local_q, n_splits);
        return;
    }
    hipLaunchKernelGGL(mg_dflash_attn_wmma_kernel, dim3(local_q), dim3(128), 0, stream,
                       d_qkv, d_k_ring_layer, d_v_ring_layer, d_out,
                       ring_cap - 1, sliding_window, T_q, ctx_len_static, d_ctx_len_ptr,
                       local_q, local_kv);
}

void launch_mg_logits_topk16(const float* d_logits, int M, int V_local,
                             float* d_blk_vals, int32_t* d_blk_idx,
                             float* d_out_vals, int32_t* d_out_idx,
                             hipStream_t stream) {
    if (M <= 0 || V_local <= 0) return;
    hipLaunchKernelGGL(mg_logits_topk16_stage1_kernel, dim3(32, M), dim3(256), 0, stream,
                       d_logits, M, V_local, d_blk_vals, d_blk_idx);
    hipLaunchKernelGGL(mg_logits_topk16_stage2_kernel, dim3(M), dim3(256), 0, stream,
                       d_blk_vals, d_blk_idx, M, d_out_vals, d_out_idx);
}

void launch_mg_dflash2_selector_walk(const int32_t* d_cand_ids,
                                     const float* d_unary_logits,
                                     const float* d_hidden_proj,
                                     const uint16_t* d_pred_cb,
                                     const uint16_t* d_succ_cb,
                                     int32_t anchor_token, const int32_t* d_anchor_ptr,
                                     int num_steps, int top_k, int rank, int vocab_size,
                                     float temperature, uint64_t rng_seed,
                                     int32_t* d_draft_tokens,
                                     float* d_realized_scores,
                                     hipStream_t stream) {
    if (num_steps <= 0 || top_k <= 0) return;
    hipLaunchKernelGGL(mg_dflash2_selector_walk_kernel, dim3(1), dim3(512), 0, stream,
                       d_cand_ids, d_unary_logits, d_hidden_proj, d_pred_cb, d_succ_cb,
                       anchor_token, d_anchor_ptr, num_steps, top_k, rank, vocab_size,
                       temperature, rng_seed, d_draft_tokens, d_realized_scores);
}

void launch_mg_dflash2_tp2_push_topk(const float* d_src_vals, const int32_t* d_src_idx,
                                     float* d_peer_vals_base, int32_t* d_peer_idx_base,
                                     uint32_t* d_peer_flag, uint32_t* d_my_seq,
                                     int num_steps, int top_k, int slot_stride,
                                     hipStream_t stream) {
    if (num_steps <= 0 || top_k <= 0) return;
    hipLaunchKernelGGL(mg_dflash2_tp2_push_topk_kernel, dim3(1), dim3(256), 0, stream,
                       d_src_vals, d_src_idx, d_peer_vals_base, d_peer_idx_base,
                       d_peer_flag, d_my_seq, num_steps * top_k, slot_stride);
}

void launch_mg_dflash2_tp2_merge_selector_walk(const float* d_v0, const int32_t* d_i0, int vocab_start0,
                                               const float* d_peer_v_base, const int32_t* d_peer_i_base, int vocab_start1,
                                               const uint32_t* d_local_flag, uint32_t* d_my_seq, int slot_stride,
                                               const float* d_hidden_proj,
                                               const uint16_t* d_pred_cb, const uint16_t* d_succ_cb,
                                               int32_t anchor_token,
                                               int num_steps, int top_k, int rank, int vocab_size,
                                               float temperature, uint64_t rng_seed,
                                               int32_t* d_draft_tokens,
                                               int32_t* d_out_cand_ids,
                                               float* d_realized_scores,
                                               hipStream_t stream) {
    if (num_steps <= 0 || top_k <= 0) return;
    hipLaunchKernelGGL(mg_dflash2_tp2_merge_selector_walk_kernel, dim3(1), dim3(512), 0, stream,
                       d_v0, d_i0, vocab_start0, d_peer_v_base, d_peer_i_base, vocab_start1,
                       d_local_flag, d_my_seq, slot_stride, d_hidden_proj, d_pred_cb, d_succ_cb,
                       anchor_token, num_steps, top_k, rank, vocab_size, temperature, rng_seed,
                       d_draft_tokens, d_out_cand_ids, d_realized_scores);
}

// ============================================================================
// 13. Batched Speculative DFlash-2 Kernels (B = 1..8 concurrent sequences, SCR=0B)
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void mg_gather_rows_f32_kernel(const float* __restrict__ src,
                               float* __restrict__ dst,
                               const int32_t* __restrict__ src_rows,
                               int n_rows, int cols) {
    const int c4 = (blockIdx.x * 256 + threadIdx.x) << 2;
    const int r  = blockIdx.y;
    if (r >= n_rows || c4 >= cols) return;
    const int sr = src_rows[r];
    if (c4 + 3 < cols) {
        *reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * cols + c4) =
            *reinterpret_cast<const float4*>(src + static_cast<size_t>(sr) * cols + c4);
    } else {
        for (int k = 0; c4 + k < cols; ++k) {
            dst[static_cast<size_t>(r) * cols + c4 + k] = src[static_cast<size_t>(sr) * cols + c4 + k];
        }
    }
}

__global__ __launch_bounds__(128)
void mg_qkv_prep_kv_write_spec_batch_kernel(float* __restrict__ qkvg,
                                            uint8_t* const* __restrict__ k_ptrs,
                                            uint8_t* const* __restrict__ v_ptrs,
                                            __half* const* __restrict__ ks_ptrs,
                                            __half* const* __restrict__ vs_ptrs,
                                            const int32_t* __restrict__ pos_arr,
                                            const int32_t* __restrict__ cap_arr,
                                            KVCodec kvc, int is_local,
                                            int B, int V, int local_q, int local_kv,
                                            float rms_eps, float qk_scale, float rope_theta) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    if (t >= V || b >= B) return;
    const int tid = threadIdx.x;
    const int sg = tid >> 5, lane = tid & 31;

    const int pos = pos_arr[b] + t;
    const int cap = cap_arr[b];
    const int kv_mask = ((cap & (cap - 1)) == 0) ? (cap - 1) : 0;
    const int slot = mg_ring_slot(pos, is_local, cap, kv_mask);
    const int stride = (local_q * 2 + local_kv * 2) * 128;
    const int row_idx = b * V + t;
    float* row = qkvg + static_cast<size_t>(row_idx) * stride;
    float* q_base = row;
    float* k_base = row + local_q * 128;
    float* v_base = k_base + local_kv * 128;

    uint8_t* kd = k_ptrs[b];
    uint8_t* vd = v_ptrs[b];
    __half* ks  = ks_ptrs[b];
    __half* vs  = vs_ptrs[b];

    for (int h = sg; h < local_q; h += 4) {
        float q4[4];
        float* qp = q_base + h * 128;
        mg_head128_norm_rope(qp, lane, rms_eps, qk_scale, rope_theta, pos, q4);
        qp[lane]      = q4[0];
        qp[lane + 32] = q4[1];
        qp[lane + 64] = q4[2];
        qp[lane + 96] = q4[3];
    }
    for (int h = sg; h < local_kv; h += 4) {
        float k4[4];
        mg_head128_norm_rope(k_base + h * 128, lane, rms_eps, 1.0f, rope_theta, pos, k4);
        mg_write_kv_head128(k4, lane, kd, ks, slot, h, local_kv, kvc);
    }
    for (int h = sg; h < local_kv; h += 4) {
        float* vp = v_base + h * 128;
        float v4[4] = {mg_round_bf16(vp[lane]), mg_round_bf16(vp[lane + 32]),
                       mg_round_bf16(vp[lane + 64]), mg_round_bf16(vp[lane + 96])};
        mg_write_kv_head128(v4, lane, vd, vs, slot, h, local_kv, kvc);
    }
}

template <bool IS_FP8, bool IS_LOCAL>
__global__ __launch_bounds__(128)
void mg_gqa_spec_batch_wmma_kernel(const float* __restrict__ qkvg,
                                   uint8_t* const* __restrict__ k_ptrs,
                                   uint8_t* const* __restrict__ v_ptrs,
                                   __half* const* __restrict__ ks_ptrs,
                                   __half* const* __restrict__ vs_ptrs,
                                   const int32_t* __restrict__ pos_arr,
                                   const int32_t* __restrict__ cap_arr,
                                   int sliding_window,
                                   float* __restrict__ out,
                                   int B, int V, int local_q, int local_kv) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= local_q || b >= B || V <= 0) return;

    const int q_tok0    = b * V;
    const int q_cnt     = V;
    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int h_kv      = h / (local_q / local_kv);
    const int stride    = (local_q * 2 + local_kv * 2) * 128;

    const int pos_first   = pos_arr[b];
    const int pos_last    = pos_first + q_cnt - 1;
    const int kv_cap      = cap_arr[b];
    const int kv_mask     = ((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0;
    const int blk_k_start = (IS_LOCAL && sliding_window > 0 && pos_first >= sliding_window)
                            ? (pos_first - sliding_window + 1) : 0;
    const int blk_k_end   = pos_last + 1;

    const uint8_t* k_data = k_ptrs[b];
    const uint8_t* v_data = v_ptrs[b];
    const __half* k_scale = ks_ptrs[b];
    const __half* v_scale = vs_ptrs[b];

    __shared__ __bf16 sQ[16][128];
    __shared__ __bf16 sKV[64][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  sS[16][64];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    constexpr float ATTN_SCALE = 0.08838834764831845f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int r  = idx >> 5;
        const int c4 = (idx & 31) << 2;
        if (r < q_cnt) {
            const float* qp = qkvg + static_cast<size_t>(q_tok0 + r) * stride + h * 128 + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<__bf16>(v.x * ATTN_SCALE);
            sQ[r][c4 + 1] = static_cast<__bf16>(v.y * ATTN_SCALE);
            sQ[r][c4 + 2] = static_cast<__bf16>(v.z * ATTN_SCALE);
            sQ[r][c4 + 3] = static_cast<__bf16>(v.w * ATTN_SCALE);
        } else {
            sQ[r][c4 + 0] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 1] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 2] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    mg_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        mg_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = mg_ring_slot(p, IS_LOCAL ? 1 : 0, kv_cap, kv_mask);
                    const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                    if constexpr (IS_FP8) {
                        const float k_sc = __half2float(k_scale[hs]);
                        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_data + hs * 128 + d_base + dl);
                        float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4));
                        float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(k4 >> 16));
                        sKV[kl][dl + 0] = static_cast<__bf16>(p0.x * k_sc);
                        sKV[kl][dl + 1] = static_cast<__bf16>(p0.y * k_sc);
                        sKV[kl][dl + 2] = static_cast<__bf16>(p1.x * k_sc);
                        sKV[kl][dl + 3] = static_cast<__bf16>(p1.y * k_sc);
                    } else {
                        const uint2 k4 = *reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint16_t*>(k_data) + hs * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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

        const int kl    = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r     = lane_half * 8 + i;
            const int q_pos = pos_first + r;
            const int q_k0  = (IS_LOCAL && sliding_window > 0 && q_pos >= sliding_window)
                              ? (q_pos - sliding_window + 1) : 0;
            const bool ok   = (r < q_cnt) && (kl < k_cnt) && (k_pos <= q_pos) && (!IS_LOCAL || k_pos >= q_k0);
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = mg_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mg_wave32_sum(e0 + e1);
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

        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    const int slot = mg_ring_slot(p, IS_LOCAL ? 1 : 0, kv_cap, kv_mask);
                    const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                    if constexpr (IS_FP8) {
                        const float v_sc = __half2float(v_scale[hs]);
                        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_data + hs * 128 + d_base + dl);
                        float2 p0 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4));
                        float2 p1 = mg_fp8x2_to_f32x2(static_cast<uint16_t>(v4 >> 16));
                        sKV[dl + 0][kl] = static_cast<__bf16>(p0.x * v_sc);
                        sKV[dl + 1][kl] = static_cast<__bf16>(p0.y * v_sc);
                        sKV[dl + 2][kl] = static_cast<__bf16>(p1.x * v_sc);
                        sKV[dl + 3][kl] = static_cast<__bf16>(p1.y * v_sc);
                    } else {
                        const __bf16* vp = reinterpret_cast<const __bf16*>(v_data) + hs * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < q_cnt) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                const float g = qkvg[static_cast<size_t>(q_tok0 + r) * stride +
                                     (local_q + local_kv * 2 + h) * 128 + d];
                const float sig_g = 1.0f / (1.0f + __expf(-mg_round_bf16(g)));
                out[static_cast<size_t>(q_tok0 + r) * local_q * 128 + h * 128 + d] =
                    mg_round_bf16(mg_round_bf16(o_acc[dq][i] * inv_l) * mg_round_bf16(sig_g));
            }
        }
    }
}

__global__ __launch_bounds__(256)
void mg_dflash_ctx_kv_store_batch_kernel(const float* __restrict__ ctx_kv,
                                         const float* __restrict__ k_norms_packed,
                                         uint16_t* const* __restrict__ k_ring_ptrs,
                                         uint16_t* const* __restrict__ v_ring_ptrs,
                                         const int32_t* __restrict__ seq_arr,
                                         const int32_t* __restrict__ pos_arr,
                                         int num_layers, int ring_cap, int tot_rows,
                                         int local_kv, float rms_eps, float rope_theta) {
    const int l = blockIdx.x;
    const int r = blockIdx.y;
    if (l >= num_layers || r >= tot_rows) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (wid >= local_kv) return;

    const int b    = seq_arr[r];
    const int pos  = pos_arr[r];
    const int slot = pos & (ring_cap - 1);
    const size_t row_stride = static_cast<size_t>(num_layers) * 2 * local_kv * 128;
    const float* layer_row = ctx_kv + static_cast<size_t>(r) * row_stride
                           + static_cast<size_t>(l) * (2 * local_kv * 128);
    const float* k_src = layer_row + static_cast<size_t>(wid) * 128;
    const float* v_src = layer_row + static_cast<size_t>(local_kv + wid) * 128;
    const float* kn_w  = k_norms_packed + static_cast<size_t>(l) * 128;

    float k4[4];
    mg_dflash_weighted_head128_norm_rope(k_src, kn_w, lane, rms_eps, rope_theta, pos, k4);

    const size_t dst_off = ((static_cast<size_t>(l) * ring_cap + slot) * local_kv + wid) * 128;
    uint16_t* kd = k_ring_ptrs[b] + dst_off;
    uint16_t* vd = v_ring_ptrs[b] + dst_off;
    kd[lane]      = mg_f32_to_bf16(k4[0]);
    kd[lane + 32] = mg_f32_to_bf16(k4[1]);
    kd[lane + 64] = mg_f32_to_bf16(k4[2]);
    kd[lane + 96] = mg_f32_to_bf16(k4[3]);

    vd[lane]      = mg_f32_to_bf16(v_src[lane]);
    vd[lane + 32] = mg_f32_to_bf16(v_src[lane + 32]);
    vd[lane + 64] = mg_f32_to_bf16(v_src[lane + 64]);
    vd[lane + 96] = mg_f32_to_bf16(v_src[lane + 96]);
}

__global__ __launch_bounds__(256)
void mg_dflash_qkv_norm_rope_batch_kernel(float* __restrict__ qkv,
                                          const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm,
                                          int B, int V, const int32_t* __restrict__ ctx_len_arr,
                                          int local_q, int local_kv, float rms_eps, float rope_theta) {
    const int t = blockIdx.x;
    const int b = blockIdx.y;
    if (t >= V || b >= B) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int r = b * V + t;
    const int pos = ctx_len_arr[b] + t;
    const size_t stride = static_cast<size_t>(local_q + 2 * local_kv) * 128;
    float* row = qkv + static_cast<size_t>(r) * stride;
    float* q_base = row;
    float* k_base = row + static_cast<size_t>(local_q) * 128;
    float* v_base = k_base + static_cast<size_t>(local_kv) * 128;

    for (int h = wid; h < local_q; h += 8) {
        float q4[4];
        float* qp = q_base + static_cast<size_t>(h) * 128;
        mg_dflash_weighted_head128_norm_rope(qp, q_norm, lane, rms_eps, rope_theta, pos, q4);
        qp[lane]      = q4[0];
        qp[lane + 32] = q4[1];
        qp[lane + 64] = q4[2];
        qp[lane + 96] = q4[3];
    }
    for (int h = wid; h < local_kv; h += 8) {
        float k4[4];
        float* kp = k_base + static_cast<size_t>(h) * 128;
        mg_dflash_weighted_head128_norm_rope(kp, k_norm, lane, rms_eps, rope_theta, pos, k4);
        kp[lane]      = k4[0];
        kp[lane + 32] = k4[1];
        kp[lane + 64] = k4[2];
        kp[lane + 96] = k4[3];
    }
    for (int h = wid; h < local_kv; h += 8) {
        float* vp = v_base + static_cast<size_t>(h) * 128;
        vp[lane]      = mg_round_bf16(vp[lane]);
        vp[lane + 32] = mg_round_bf16(vp[lane + 32]);
        vp[lane + 64] = mg_round_bf16(vp[lane + 64]);
        vp[lane + 96] = mg_round_bf16(vp[lane + 96]);
    }
}

__global__ __launch_bounds__(128)
void mg_dflash_attn_wmma_batch_kernel(const float* __restrict__ qkv_all,
                                      uint16_t* const* __restrict__ k_ring_ptrs,
                                      uint16_t* const* __restrict__ v_ring_ptrs,
                                      size_t layer_elem_off,
                                      float* __restrict__ out_all,
                                      int ring_mask, int sliding_window,
                                      int B, int T_q, const int32_t* __restrict__ ctx_len_arr,
                                      int local_q, int local_kv) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= local_q || b >= B || T_q <= 0) return;

    const int tid       = threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int lane_row  = lane & 15;
    const int lane_half = lane >> 4;
    const int h_kv      = h / (local_q / local_kv);
    const size_t stride = static_cast<size_t>(local_q + 2 * local_kv) * 128;

    const float*    qkv    = qkv_all + static_cast<size_t>(b) * T_q * stride;
    float*          out    = out_all + static_cast<size_t>(b) * T_q * local_q * 128;
    const uint16_t* k_ring = k_ring_ptrs[b] + layer_elem_off;
    const uint16_t* v_ring = v_ring_ptrs[b] + layer_elem_off;

    const int ctx_len     = ctx_len_arr[b];
    const int blk_k_start = (sliding_window > 0 && ctx_len >= sliding_window)
                            ? (ctx_len - sliding_window + 1) : 0;
    const int blk_k_end   = ctx_len + T_q;

    __shared__ __bf16 sQ[16][128];
    __shared__ __bf16 sKV[64][68];
    __shared__ __bf16 sP[16][68];
    __shared__ float  sS[16][64];
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_rescale[16];

    constexpr float ATTN_SCALE = 0.08838834764831845f;
    for (int idx = tid; idx < 512; idx += 128) {
        const int r  = idx >> 5;
        const int c4 = (idx & 31) << 2;
        if (r < T_q) {
            const float* qp = qkv + static_cast<size_t>(r) * stride + static_cast<size_t>(h) * 128 + c4;
            float4 v = *reinterpret_cast<const float4*>(qp);
            sQ[r][c4 + 0] = static_cast<__bf16>(v.x * ATTN_SCALE);
            sQ[r][c4 + 1] = static_cast<__bf16>(v.y * ATTN_SCALE);
            sQ[r][c4 + 2] = static_cast<__bf16>(v.z * ATTN_SCALE);
            sQ[r][c4 + 3] = static_cast<__bf16>(v.w * ATTN_SCALE);
        } else {
            sQ[r][c4 + 0] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 1] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 2] = static_cast<__bf16>(0.0f);
            sQ[r][c4 + 3] = static_cast<__bf16>(0.0f);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    mg_fp32x8_t o_acc[2];
    o_acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    o_acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = blk_k_start; k0 < blk_k_end; k0 += 64) {
        const int k_cnt = min(64, blk_k_end - k0);

        mg_fp32x8_t s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    if (p < ctx_len) {
                        const int slot = p & ring_mask;
                        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                        const uint2 k4 = *reinterpret_cast<const uint2*>(k_ring + hs * 128 + d_base + dl);
                        *reinterpret_cast<uint2*>(&sKV[kl][dl]) = k4;
                    } else {
                        const int qr = p - ctx_len;
                        const float* kp = qkv + static_cast<size_t>(qr) * stride
                                        + static_cast<size_t>(local_q + h_kv) * 128 + d_base + dl;
                        float4 kv = *reinterpret_cast<const float4*>(kp);
                        sKV[kl][dl + 0] = static_cast<__bf16>(kv.x);
                        sKV[kl][dl + 1] = static_cast<__bf16>(kv.y);
                        sKV[kl][dl + 2] = static_cast<__bf16>(kv.z);
                        sKV[kl][dl + 3] = static_cast<__bf16>(kv.w);
                    }
                } else {
                    sKV[kl][dl + 0] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 1] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 2] = static_cast<__bf16>(0.0f);
                    sKV[kl][dl + 3] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kd = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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

        const int kl    = wid * 16 + lane_row;
        const int k_pos = k0 + kl;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r     = lane_half * 8 + i;
            const int q_pos = ctx_len + r;
            const int q_k0  = (sliding_window > 0 && q_pos >= sliding_window)
                              ? (q_pos - sliding_window + 1) : 0;
            const bool ok   = (r < T_q) && (kl < k_cnt) && (k_pos >= q_k0);
            sS[r][kl] = ok ? s_acc[i] : -1e30f;
        }
        __syncthreads();

        for (int r = wid; r < 16; r += 4) {
            float v0 = sS[r][lane];
            float v1 = sS[r][lane + 32];
            float mx = mg_wave32_max(fmaxf(v0, v1));
            float m_old = s_m[r];
            float m_new = fmaxf(m_old, mx);
            float rsc = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float e0  = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
            float e1  = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
            float ls  = mg_wave32_sum(e0 + e1);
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

        #pragma unroll
        for (int dq = 0; dq < 2; ++dq) {
            const int d_base = dq * 64;
            for (int idx = tid; idx < 1024; idx += 128) {
                const int kl = idx >> 4;
                const int dl = (idx & 15) << 2;
                if (kl < k_cnt) {
                    const int p = k0 + kl;
                    if (p < ctx_len) {
                        const int slot = p & ring_mask;
                        const size_t hs = static_cast<size_t>(slot) * local_kv + h_kv;
                        const __bf16* vp = reinterpret_cast<const __bf16*>(v_ring) + hs * 128 + d_base + dl;
                        sKV[dl + 0][kl] = vp[0];
                        sKV[dl + 1][kl] = vp[1];
                        sKV[dl + 2][kl] = vp[2];
                        sKV[dl + 3][kl] = vp[3];
                    } else {
                        const int qr = p - ctx_len;
                        const float* vp = qkv + static_cast<size_t>(qr) * stride
                                        + static_cast<size_t>(local_q + local_kv + h_kv) * 128 + d_base + dl;
                        float4 vv = *reinterpret_cast<const float4*>(vp);
                        sKV[dl + 0][kl] = static_cast<__bf16>(vv.x);
                        sKV[dl + 1][kl] = static_cast<__bf16>(vv.y);
                        sKV[dl + 2][kl] = static_cast<__bf16>(vv.z);
                        sKV[dl + 3][kl] = static_cast<__bf16>(vv.w);
                    }
                } else {
                    sKV[dl + 0][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 1][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 2][kl] = static_cast<__bf16>(0.0f);
                    sKV[dl + 3][kl] = static_cast<__bf16>(0.0f);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kk = ks * 16 + lane_half * 8;
                mg_bf16x8_t af, bf;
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
    for (int dq = 0; dq < 2; ++dq) {
        const int d = dq * 64 + wid * 16 + lane_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = lane_half * 8 + i;
            if (r < T_q) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                out[static_cast<size_t>(r) * local_q * 128 + static_cast<size_t>(h) * 128 + d] =
                    mg_round_bf16(o_acc[dq][i] * inv_l);
            }
        }
    }
}

__global__ __launch_bounds__(512)
void mg_dflash2_selector_walk_batch_kernel(const int32_t* __restrict__ cand_ids_all,
                                           const float* __restrict__ unary_logits_all,
                                           const float* __restrict__ hidden_proj_all,
                                           const uint16_t* __restrict__ pred_cb,
                                           const uint16_t* __restrict__ succ_cb,
                                           const int32_t* __restrict__ anchor_arr,
                                           const float* __restrict__ temp_arr,
                                           const uint64_t* __restrict__ seed_arr,
                                           int B, int num_steps, int top_k, int rank, int vocab_size,
                                           int32_t* __restrict__ draft_tokens_all,
                                           float* __restrict__ realized_scores_all) {
    const int b = blockIdx.x;
    if (b >= B) return;

    __shared__ float   s_pred_h[256];
    __shared__ float   s_scores[16];
    __shared__ int32_t s_prev_tok;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const size_t sk = static_cast<size_t>(num_steps) * top_k;
    const int32_t* cand_ids    = cand_ids_all + static_cast<size_t>(b) * sk;
    const float*   unary_logits = unary_logits_all + static_cast<size_t>(b) * sk;
    const float*   hidden_proj = hidden_proj_all + static_cast<size_t>(b) * num_steps * rank;
    int32_t*       draft_tokens = draft_tokens_all + static_cast<size_t>(b) * num_steps;
    float*         realized_scores = realized_scores_all ? (realized_scores_all + static_cast<size_t>(b) * sk) : nullptr;
    const float    temperature = temp_arr[b];
    const uint64_t rng_seed    = seed_arr[b];

    if (tid == 0) {
        int32_t a = anchor_arr[b];
        if (a < 0) a = 0;
        if (a >= vocab_size) a = vocab_size - 1;
        s_prev_tok = a;
    }

    for (int s = 0; s < num_steps; ++s) {
        __syncthreads();
        const int32_t prev = s_prev_tok;

        if (tid < rank) {
            const float pv = mg_bf16_to_f32(pred_cb[static_cast<size_t>(prev) * rank + tid]);
            const float hv = hidden_proj[static_cast<size_t>(s) * rank + tid];
            s_pred_h[tid] = mg_round_bf16(pv * hv);
        }
        __syncthreads();

        if (wid < top_k) {
            int32_t ctok = cand_ids[static_cast<size_t>(s) * top_k + wid];
            if (ctok < 0) ctok = 0;
            if (ctok >= vocab_size) ctok = vocab_size - 1;

            float acc = 0.0f;
            for (int d0 = lane * 8; d0 < rank; d0 += 256) {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(ctok) * rank + d0);
                acc = fmaf(s_pred_h[d0 + 0], mg_bf16_to_f32(static_cast<uint16_t>(raw.x)),       acc);
                acc = fmaf(s_pred_h[d0 + 1], mg_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 2], mg_bf16_to_f32(static_cast<uint16_t>(raw.y)),       acc);
                acc = fmaf(s_pred_h[d0 + 3], mg_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 4], mg_bf16_to_f32(static_cast<uint16_t>(raw.z)),       acc);
                acc = fmaf(s_pred_h[d0 + 5], mg_bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)), acc);
                acc = fmaf(s_pred_h[d0 + 6], mg_bf16_to_f32(static_cast<uint16_t>(raw.w)),       acc);
                acc = fmaf(s_pred_h[d0 + 7], mg_bf16_to_f32(static_cast<uint16_t>(raw.w >> 16)), acc);
            }
            acc = mg_wave32_sum(acc);
            if (lane == 0) {
                const float sc = unary_logits[static_cast<size_t>(s) * top_k + wid] + acc;
                s_scores[wid] = sc;
                if (realized_scores) realized_scores[static_cast<size_t>(s) * top_k + wid] = sc;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_c = 0;
            if (temperature <= 1e-6f) {
                float best_v = s_scores[0];
                for (int c = 1; c < top_k; ++c) {
                    if (s_scores[c] > best_v) { best_v = s_scores[c]; best_c = c; }
                }
            } else {
                float mx = s_scores[0];
                for (int c = 1; c < top_k; ++c) mx = fmaxf(mx, s_scores[c]);
                const float inv_t = 1.0f / temperature;
                float sum = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    float e = __expf((s_scores[c] - mx) * inv_t);
                    s_scores[c] = e;
                    sum += e;
                }
                const float u = mg_splitmix64_u01(rng_seed ^ (static_cast<uint64_t>(s) * 0xD1B54A32D192ED03ULL)) * sum;
                float cum = 0.0f;
                best_c = top_k - 1;
                for (int c = 0; c < top_k; ++c) {
                    cum += s_scores[c];
                    if (u <= cum) { best_c = c; break; }
                }
            }
            int32_t chosen = cand_ids[static_cast<size_t>(s) * top_k + best_c];
            draft_tokens[s] = chosen;
            if (chosen < 0) chosen = 0;
            if (chosen >= vocab_size) chosen = vocab_size - 1;
            s_prev_tok = chosen;
        }
    }
}

} // namespace

void launch_mg_gather_rows_f32(const float* d_src, float* d_dst,
                               const int32_t* d_src_rows, int n_rows, int cols,
                               hipStream_t stream) {
    if (n_rows <= 0 || cols <= 0) return;
    dim3 g(static_cast<uint32_t>(((cols + 3) / 4 + 255) / 256), static_cast<uint32_t>(n_rows));
    hipLaunchKernelGGL(mg_gather_rows_f32_kernel, g, dim3(256), 0, stream,
                       d_src, d_dst, d_src_rows, n_rows, cols);
}

void launch_mg_qkv_prep_kv_write_spec_batch(float* d_qkvg,
                                            uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                            __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                            const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                            KVCodec kvc, bool is_local,
                                            int B, int V, int local_q, int local_kv,
                                            float rms_eps, float qk_scale, float rope_theta,
                                            hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(mg_qkv_prep_kv_write_spec_batch_kernel, dim3(V, B), dim3(128), 0, stream,
                       d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                       kvc, is_local ? 1 : 0, B, V, local_q, local_kv, rms_eps, qk_scale, rope_theta);
}

void launch_mg_gqa_attn_gate_spec_batch(const float* d_qkvg,
                                        uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                        __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                        const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                        KVCodec kvc, bool is_local, int sliding_window,
                                        float* d_out, int B, int V, int local_q, int local_kv,
                                        hipStream_t stream) {
    if (B <= 0 || V <= 0 || local_q <= 0) return;
    const bool is_fp8 = (kvc == KVCodec::FP8);
    const dim3 grid(static_cast<uint32_t>(local_q), static_cast<uint32_t>(B));
    if (is_fp8) {
        if (is_local) {
            hipLaunchKernelGGL((mg_gqa_spec_batch_wmma_kernel<true, true>), grid, dim3(128), 0, stream,
                               d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                               sliding_window, d_out, B, V, local_q, local_kv);
        } else {
            hipLaunchKernelGGL((mg_gqa_spec_batch_wmma_kernel<true, false>), grid, dim3(128), 0, stream,
                               d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                               sliding_window, d_out, B, V, local_q, local_kv);
        }
    } else {
        if (is_local) {
            hipLaunchKernelGGL((mg_gqa_spec_batch_wmma_kernel<false, true>), grid, dim3(128), 0, stream,
                               d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                               sliding_window, d_out, B, V, local_q, local_kv);
        } else {
            hipLaunchKernelGGL((mg_gqa_spec_batch_wmma_kernel<false, false>), grid, dim3(128), 0, stream,
                               d_qkvg, d_k_ptrs, d_v_ptrs, d_ks_ptrs, d_vs_ptrs, d_pos_arr, d_cap_arr,
                               sliding_window, d_out, B, V, local_q, local_kv);
        }
    }
}

void launch_mg_dflash_ctx_kv_store_batch(const float* d_ctx_kv, const float* d_k_norms_packed,
                                         uint16_t* const* d_k_ring_ptrs, uint16_t* const* d_v_ring_ptrs,
                                         const int32_t* d_seq_arr, const int32_t* d_pos_arr,
                                         int num_layers, int ring_cap, int tot_rows,
                                         int local_kv, float rms_eps, float rope_theta,
                                         hipStream_t stream) {
    if (tot_rows <= 0 || num_layers <= 0) return;
    dim3 grid(static_cast<uint32_t>(num_layers), static_cast<uint32_t>(tot_rows));
    hipLaunchKernelGGL(mg_dflash_ctx_kv_store_batch_kernel, grid, dim3(256), 0, stream,
                       d_ctx_kv, d_k_norms_packed, d_k_ring_ptrs, d_v_ring_ptrs,
                       d_seq_arr, d_pos_arr, num_layers, ring_cap, tot_rows,
                       local_kv, rms_eps, rope_theta);
}

void launch_mg_dflash_qkv_norm_rope_batch(float* d_qkv,
                                          const float* d_q_norm, const float* d_k_norm,
                                          int B, int V, const int32_t* d_ctx_len_arr,
                                          int local_q, int local_kv, float rms_eps, float rope_theta,
                                          hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(mg_dflash_qkv_norm_rope_batch_kernel, dim3(V, B), dim3(256), 0, stream,
                       d_qkv, d_q_norm, d_k_norm, B, V, d_ctx_len_arr,
                       local_q, local_kv, rms_eps, rope_theta);
}

void launch_mg_dflash_attn_wmma_batch(const float* d_qkv,
                                      uint16_t* const* d_k_ring_ptrs, uint16_t* const* d_v_ring_ptrs,
                                      size_t layer_elem_off, float* d_out,
                                      int ring_cap, int sliding_window,
                                      int B, int T_q, const int32_t* d_ctx_len_arr,
                                      int local_q, int local_kv, hipStream_t stream) {
    if (B <= 0 || T_q <= 0 || local_q <= 0) return;
    hipLaunchKernelGGL(mg_dflash_attn_wmma_batch_kernel, dim3(local_q, B), dim3(128), 0, stream,
                       d_qkv, d_k_ring_ptrs, d_v_ring_ptrs, layer_elem_off, d_out,
                       ring_cap - 1, sliding_window, B, T_q, d_ctx_len_arr, local_q, local_kv);
}

void launch_mg_dflash2_selector_walk_batch(const int32_t* d_cand_ids,
                                           const float* d_unary_logits,
                                           const float* d_hidden_proj,
                                           const uint16_t* d_pred_cb,
                                           const uint16_t* d_succ_cb,
                                           const int32_t* d_anchor_arr,
                                           const float* d_temp_arr,
                                           const uint64_t* d_seed_arr,
                                           int B, int num_steps, int top_k, int rank, int vocab_size,
                                           int32_t* d_draft_tokens,
                                           float* d_realized_scores,
                                           hipStream_t stream) {
    if (B <= 0 || num_steps <= 0 || top_k <= 0) return;
    hipLaunchKernelGGL(mg_dflash2_selector_walk_batch_kernel, dim3(B), dim3(512), 0, stream,
                       d_cand_ids, d_unary_logits, d_hidden_proj, d_pred_cb, d_succ_cb,
                       d_anchor_arr, d_temp_arr, d_seed_arr, B, num_steps, top_k, rank, vocab_size,
                       d_draft_tokens, d_realized_scores);
}

} // namespace roq
