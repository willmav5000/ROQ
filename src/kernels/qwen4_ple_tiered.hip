// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"

namespace roq {

// ============================================================================
// Qwen4 Tiered PLE (Per-Layer N-gram Embedding) gfx1201 Kernels
//
// 1. launch_ple_dequant_rows:
//      Unpacks 16 gathered 128-dim n-gram rows per token (ROQ_NG2=34B, ROQ_NG3=50B,
//      ROQ_NG4=66B, or BF16=256B) in Wave32 registers + applies exact inverse FWHT-128!
// 2. launch_ple_gate_and_dilated_conv:
//      Exact match to modeling_qwen4_exp.py lines 1242-1255:
//        key_normed   = norm_key(key_proj(emb)).view(4, 2048)
//        query_normed = norm_query(hidden).view(4, 2048)
//        gate         = sum_d(key_normed * query_normed) / sqrt(2048)
//        gate         = sqrt(max(|gate|, 1e-6)) * sign(gate)
//        gated_val    = sigmoid(gate) * value
//        gated_norm   = norm_conv(gated_val)
//        out_residual = gated_val + silu(dilated_conv1d(gated_norm, k=4, d=3))
// ============================================================================

namespace {

__device__ __forceinline__ void wave32_fwht128_ple(float v[4], int lane) {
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

__device__ __forceinline__ float silu_ple(float x) {
    return x / (1.0f + __expf(-x));
}

} // namespace

// One Wave32 per 128-dim n-gram row (16 waves per token -> 2 blocks of 256 threads/token!)
__global__ __launch_bounds__(256)
void ple_dequant_rows_kernel(const uint8_t* __restrict__ raw_rows,
                             float* __restrict__ out_embed,
                             int total_rows, Codec codec, uint32_t seed,
                             const __half* __restrict__ cb4,
                             const __half* __restrict__ cb4p,
                             const __half* __restrict__ cb2) {
    __shared__ uint64_t s_cb4[256];
    __shared__ uint64_t s_cb4p[256];
    __shared__ __half2  s_cb2[256];
    if (codec == Codec::ROQ_NG2 && cb4)  s_cb4[threadIdx.x]  = reinterpret_cast<const uint64_t*>(cb4)[threadIdx.x];
    if (codec == Codec::ROQ_NG3 && cb4p) s_cb4p[threadIdx.x] = reinterpret_cast<const uint64_t*>(cb4p)[threadIdx.x];
    if (codec == Codec::ROQ_NG4 && cb2)  s_cb2[threadIdx.x]  = reinterpret_cast<const __half2*>(cb2)[threadIdx.x];
    __syncthreads();

    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (wid >= total_rows) return;

    float v[4];
    if (codec == Codec::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw_rows + static_cast<size_t>(wid) * 256);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(static_cast<uint32_t>(src[lane * 4 + i]) << 16);
    } else if (codec == Codec::ROQ_NG2) {
        const BlockNG2* blk = reinterpret_cast<const BlockNG2*>(raw_rows + static_cast<size_t>(wid) * sizeof(BlockNG2));
        __half hs;
        memcpy(&hs, &blk->scale_fp16, 2);
        float sc = __half2float(hs);
        uint64_t raw = s_cb4[blk->idx[lane]];
        __half2 h0, h1;
        uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
        memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        v[0] = f0.x * sc; v[1] = f0.y * sc; v[2] = f1.x * sc; v[3] = f1.y * sc;
        wave32_fwht128_ple(v, lane);
        if (seed != 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lane * 4 + i);
        }
    } else if (codec == Codec::ROQ_NG3) {
        const BlockNG3* blk = reinterpret_cast<const BlockNG3*>(raw_rows + static_cast<size_t>(wid) * sizeof(BlockNG3));
        __half hs;
        memcpy(&hs, &blk->scale_fp16, 2);
        float sc = __half2float(hs);
        const int g = lane >> 3;
        const int sign_shift = (lane & 7) << 2;
        uint64_t raw = s_cb4p[blk->idx[lane]];
        uint32_t s4 = (blk->signs[g] >> sign_shift) & 0xFu;
        raw ^= ((uint64_t)(s4 & 1u) << 15) | ((uint64_t)((s4 >> 1) & 1u) << 31) |
               ((uint64_t)((s4 >> 2) & 1u) << 47) | ((uint64_t)((s4 >> 3) & 1u) << 63);
        __half2 h0, h1;
        uint32_t lo = static_cast<uint32_t>(raw), hi = static_cast<uint32_t>(raw >> 32);
        memcpy(&h0, &lo, 4); memcpy(&h1, &hi, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        v[0] = f0.x * sc; v[1] = f0.y * sc; v[2] = f1.x * sc; v[3] = f1.y * sc;
        wave32_fwht128_ple(v, lane);
        if (seed != 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lane * 4 + i);
        }
    } else if (codec == Codec::ROQ_NG4) {
        const BlockNG4* blk = reinterpret_cast<const BlockNG4*>(raw_rows + static_cast<size_t>(wid) * sizeof(BlockNG4));
        __half hs;
        memcpy(&hs, &blk->scale_fp16, 2);
        float sc = __half2float(hs);
        float2 f0 = __half22float2(s_cb2[blk->idx[lane * 2 + 0]]);
        float2 f1 = __half22float2(s_cb2[blk->idx[lane * 2 + 1]]);
        v[0] = f0.x * sc; v[1] = f0.y * sc; v[2] = f1.x * sc; v[3] = f1.y * sc;
        wave32_fwht128_ple(v, lane);
        if (seed != 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lane * 4 + i);
        }
    }

    *reinterpret_cast<float4*>(out_embed + static_cast<size_t>(wid) * 128 + lane * 4) =
        make_float4(v[0], v[1], v[2], v[3]);
}

// Fused PLE gate computation (per token, per hc branch 0..3):
// Computes gated_val[T, 4, 2048] and gated_norm[T, 4, 2048] in one pass!
__global__ __launch_bounds__(256)
void ple_gate_kernel(const float* __restrict__ hidden_states,
                     const float* __restrict__ ple_key,
                     const float* __restrict__ ple_val,
                     const float* __restrict__ norm_key_w,
                     const float* __restrict__ norm_query_w,
                     const float* __restrict__ norm_conv_w,
                     float* __restrict__ gated_val_out,
                     float* __restrict__ gated_norm_out,
                     int num_tokens, int hc_count, int hidden_size, float eps) {
    const int tok = blockIdx.y;
    const int c = blockIdx.x; // 0..3
    if (tok >= num_tokens || c >= hc_count) return;

    const size_t base = (static_cast<size_t>(tok) * hc_count + c) * hidden_size;
    const size_t vbase = static_cast<size_t>(tok) * hidden_size;
    const float* wk = norm_key_w + c * hidden_size;
    const float* wq = norm_query_w + c * hidden_size;
    const float* wc = norm_conv_w + c * hidden_size;

    // 1. RMS of key and query for branch c
    float ksq = 0.0f, qsq = 0.0f;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float kv = ple_key[base + d];
        float qv = hidden_states[base + d];
        ksq = fmaf(kv, kv, ksq);
        qsq = fmaf(qv, qv, qsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ksq += __shfl_down(ksq, off, 32);
        qsq += __shfl_down(qsq, off, 32);
    }
    __shared__ float s_k[8], s_q[8], s_dot[8], s_v[8];
    __shared__ float s_inv_k, s_inv_q, s_sig, s_inv_gv;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_k[wid] = ksq; s_q[wid] = qsq; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { tk += s_k[i]; tq += s_q[i]; }
        s_inv_k = rsqrtf(tk / static_cast<float>(hidden_size) + eps);
        s_inv_q = rsqrtf(tq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_k = s_inv_k, inv_q = s_inv_q;

    // 2. Dot product of normalized key and query + RMS of value
    float dot = 0.0f, vsq = 0.0f;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float kn = ple_key[base + d] * inv_k * (1.0f + wk[d]);
        float qn = hidden_states[base + d] * inv_q * (1.0f + wq[d]);
        dot = fmaf(kn, qn, dot);
        float vv = ple_val[vbase + d];
        vsq = fmaf(vv, vv, vsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down(dot, off, 32);
        vsq += __shfl_down(vsq, off, 32);
    }
    if (lane == 0) { s_dot[wid] = dot; s_v[wid] = vsq; }
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float td = 0.0f, tv = 0.0f;
        for (int i = 0; i < 8; ++i) { td += s_dot[i]; tv += s_v[i]; }
        float g = td * rsqrtf(static_cast<float>(hidden_size));
        float signed_sqrt = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g < 0.0f ? -1.0f : (g > 0.0f ? 1.0f : 0.0f));
        float sig = 1.0f / (1.0f + __expf(-signed_sqrt));
        s_sig = sig;
        // norm_conv RMS of (sig * val)
        s_inv_gv = rsqrtf((tv * sig * sig) / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float sig = s_sig;
    const float inv_gv = s_inv_gv;

    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float gv = sig * ple_val[vbase + d];
        gated_val_out[base + d] = gv;
        gated_norm_out[base + d] = gv * inv_gv * (1.0f + wc[d]);
    }
}

// Dilated causal depthwise conv1d (k=4, dilation=3 -> state_len = 9) + SiLU + residual add
__global__ __launch_bounds__(256)
void ple_dilated_conv_add_kernel(const float* __restrict__ gated_val,
                                 const float* __restrict__ gated_norm,
                                 const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state,
                                 float* __restrict__ out_residual,
                                 int num_tokens, int channels, int kernel_size, int dilation,
                                 float* __restrict__ conv_snaps) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;

    const int state_len = (kernel_size - 1) * dilation; // 9
    float ring[10]; // ring[0..8] = past 9 samples, ring[9] = current
    for (int i = 0; i < state_len; ++i) ring[i] = conv_state[ch * state_len + i];

    float w[4];
    for (int k = 0; k < kernel_size; ++k) w[k] = conv_w[ch * kernel_size + k];

    for (int t = 0; t < num_tokens; ++t) {
        const size_t off = static_cast<size_t>(t) * channels + ch;
        ring[state_len] = gated_norm[off];
        // Dilated taps: t - 9, t - 6, t - 3, t -> ring[0], ring[3], ring[6], ring[9]
        float acc = 0.0f;
        for (int k = 0; k < kernel_size; ++k) {
            acc = fmaf(ring[k * dilation], w[k], acc);
        }
        out_residual[off] += gated_val[off] + silu_ple(acc);
        // Shift state by 1
        for (int i = 0; i < state_len; ++i) ring[i] = ring[i + 1];
        if (conv_snaps != nullptr) {
            float* dst = conv_snaps + static_cast<size_t>(t) * channels * state_len + ch * state_len;
            for (int i = 0; i < state_len; ++i) dst[i] = ring[i];
        }
    }

    for (int i = 0; i < state_len; ++i) conv_state[ch * state_len + i] = ring[i];
}

void launch_ple_dequant_rows(const uint8_t* raw_rows, float* out_embed,
                             int num_tokens, int num_heads, int head_dim,
                             Codec codec, uint32_t hadamard_seed,
                             const DeviceCodebooks& cb, hipStream_t stream) {
    int total_rows = num_tokens * num_heads;
    int grid = (total_rows + 7) / 8;
    hipLaunchKernelGGL(ple_dequant_rows_kernel, dim3(grid), dim3(256), 0, stream,
                       raw_rows, out_embed, total_rows, codec, hadamard_seed,
                       cb.d_cb_4d_256, cb.d_cb_4d_pos_256, cb.d_cb_2d_256);
}

void launch_ple_gate_and_dilated_conv(
    const float* hidden_states, const float* ple_key, const float* ple_val,
    const float* norm_key_w, const float* norm_query_w, const float* norm_conv_w,
    const float* conv_w, float* conv_state, float* out_residual,
    float* scratch_gv, float* scratch_gn,
    int num_tokens, int hc_count, int hidden_size, int kernel_size, int dilation,
    float eps, hipStream_t stream, float* conv_snaps) {
    const int channels = hc_count * hidden_size;
    hipLaunchKernelGGL(ple_gate_kernel, dim3(hc_count, num_tokens), dim3(256), 0, stream,
                       hidden_states, ple_key, ple_val, norm_key_w, norm_query_w, norm_conv_w,
                       scratch_gv, scratch_gn, num_tokens, hc_count, hidden_size, eps);

    hipLaunchKernelGGL(ple_dilated_conv_add_kernel, dim3((channels + 255) / 256), dim3(256), 0, stream,
                       scratch_gv, scratch_gn, conv_w, conv_state, out_residual,
                       num_tokens, channels, kernel_size, dilation, conv_snaps);
}

} // namespace roq
