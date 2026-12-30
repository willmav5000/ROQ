// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace roq {

// Dynamic KV cache for one LFM attention layer (supports both BF16 and FP8, sliding ring-buffer or 1M global)
struct LfmLayerKVCache {
    bool      is_sliding = false;
    int       sliding_window = 0;   // > 0 for LFM3 sliding_attention layers (ring capacity >= sliding_window)
    int       capacity = 0;         // Allocated slots per head
    int       num_kv_heads = 0;
    int       head_dim = 0;
    KVCodec   kv_codec = KVCodec::FP8;

    uint8_t*  d_k = nullptr;        // [capacity, num_kv_heads, head_dim * elem_bytes] (2B BF16 or 1B FP8)
    uint8_t*  d_v = nullptr;
    __half*   d_k_scales = nullptr; // [capacity, num_kv_heads] (FP8 only)
    __half*   d_v_scales = nullptr;

    void allocate(int cap, int n_kv, int hd, KVCodec kvc, bool sliding, int win, int dev);
    void grow_to(int new_cap, int cur_pos, int dev, hipStream_t stream);
    void free_all(int dev);
};

// ============================================================================
// Core LFM2 / LFM3 Backbone Wave32 HIP Kernels (gfx1201 native)
// ============================================================================

// Standard uncentered RMSNorm: y = weight * (x * rsqrt(mean(x^2) + eps))
void launch_lfm_rmsnorm(const float* d_x, const float* d_w, float* d_y,
                        int T, int H, float eps, hipStream_t stream);

// Fused sandwich post-norm + residual add: res += weight * (x * rsqrt(mean(x^2) + eps))
void launch_lfm_rmsnorm_add(float* d_res, const float* d_x, const float* d_w,
                            int T, int H, float eps, hipStream_t stream);

// Simple residual add: res += x
void launch_lfm_residual_add(float* d_res, const float* d_x, int N, hipStream_t stream);

// Fused RMSNorm (+ optional d_norm_out) + FWHT128 + dynamic INT8 quantization (T >= 1: decode & prefill!)
void launch_lfm_rmsnorm_ft_quant_i8(const float* d_res, const float* d_w,
                                    float* d_norm_out,
                                    int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                    int T, int H, float eps, uint32_t in_fwht_seed,
                                    hipStream_t stream);

// Fused [optional post_norm(sub_out)] + res+=sub_out + [optional next_norm(res) + FWHT128 + INT8 quant] (T >= 1!)
// Collapses 3 kernels (post_norm_add + next_norm + ft_quant_i8) into 1 single register-resident launch!
void launch_lfm_postnorm_nextnorm_ft_quant_i8(float* d_res, const float* d_sub_out,
                                              const float* d_post_w, const float* d_next_w,
                                              float* d_norm_out,
                                              int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                              int T, int H, float eps, uint32_t next_in_fwht_seed,
                                              hipStream_t stream);

// Fused M=1 ShortConv decode + FWHT128 + dynamic INT8 quantization (coalesced tap-major state [K-1, C]!)
void launch_lfm_shortconv_decode_ft_quant_i8_m1(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                                float* d_conv_state,
                                                int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                                int C, int K, uint32_t in_fwht_seed,
                                                hipStream_t stream);

// Fused SwiGLU packed + FWHT128 + dynamic INT8 quantization (T >= 1: zero intermediate d_mlp_act write/read!)
void launch_lfm_swiglu_packed_ft_quant_i8(const float* d_gu,
                                          int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                          int T, int I, uint32_t in_fwht_seed, hipStream_t stream);

// Fused ShortConv prefill (T >= 1):
//   bcx: [T, 3*C] -> B, C_gate, x -> bx = B*x -> causal depthwise conv1d (kernel K in 2..8) -> y = C_gate * conv_out
//   d_conv_state: [K-1, C] tap-major (coalesced!) updated in-place to hold the last K-1 values of bx
void launch_lfm_shortconv_prefill(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                  float* d_conv_state, float* d_out,
                                  int T, int C, int K, hipStream_t stream);

// Fused single-token ShortConv decode (Static HIP Graph safe, 1 launch):
//   bcx: [3*C], d_conv_state: [K-1, C] tap-major shifted & updated in-place, d_out: [C]
void launch_lfm_shortconv_decode(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                 float* d_conv_state, float* d_out,
                                 int C, int K, hipStream_t stream);

// Batched single-token ShortConv decode across B active requests
void launch_lfm_shortconv_decode_batch(const float* d_bcx, const float* d_w_conv, const float* d_b_conv,
                                       float* const* d_state_ptrs, float* d_out,
                                       int B, int C, int K, hipStream_t stream);

// Fused QK per-head RMSNorm + exact LFM zero-tail Partial/Full RoPE + KV Cache write (prefill T >= 1)
//   q: [T, n_q, hd], k: [T, n_kv, hd], v: [T, n_kv, hd]
//   rope_angles = int(partial_rotary_factor * hd) / 2  (d < rope_angles rotated; d >= rope_angles identity)
void launch_lfm_qk_rope_kv_write(float* d_q, float* d_k, const float* d_v,
                                 const float* d_q_norm, const float* d_k_norm,
                                 uint8_t* d_k_cache, uint8_t* d_v_cache,
                                 __half* d_ks, __half* d_vs,
                                 int T, int start_pos, const int32_t* d_pos_ptr,
                                 int n_q, int n_kv, int hd, int kv_cap, bool is_sliding,
                                 KVCodec kv_codec, float norm_eps,
                                 float rope_theta, int rope_angles, hipStream_t stream);

// Zero-copy strided QKV prefill variant: reads directly from interleaved [T, (n_q + 2*n_kv)*hd] d_qkv,
// writes RMSNorm+RoPE Q to contiguous d_q_out [T, n_q*hd], and writes K/V directly into KV cache!
void launch_lfm_qk_rope_kv_write_strided(const float* d_qkv, float* d_q_out,
                                         const float* d_q_norm, const float* d_k_norm,
                                         uint8_t* d_k_cache, uint8_t* d_v_cache,
                                         __half* d_ks, __half* d_vs,
                                         int T, int start_pos,
                                         int n_q, int n_kv, int hd, int kv_cap, bool is_sliding,
                                         KVCodec kv_codec, float norm_eps,
                                         float rope_theta, int rope_angles, hipStream_t stream);

// Batched decode QK-RMSNorm + RoPE + KV write across B requests
void launch_lfm_qk_rope_kv_write_batch(float* d_q, float* d_k, const float* d_v,
                                       const float* d_q_norm, const float* d_k_norm,
                                       uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                       __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                       const int32_t* d_positions, const int32_t* d_caps,
                                       int B, int n_q, int n_kv, int hd, bool is_sliding,
                                       KVCodec kv_codec, float norm_eps,
                                       float rope_theta, int rope_angles, hipStream_t stream);

// Causal / Sliding-Window GQA prefill (T >= 1) with optional fused per-head scalar sigmoid output gate
//   d_gate_logits: [T, n_q] (nullptr for LFM2; non-null for LFM3)
void launch_lfm_gqa_prefill(const float* d_q,
                            const uint8_t* d_k_cache, const uint8_t* d_v_cache,
                            const __half* d_ks, const __half* d_vs,
                            const float* d_gate_logits, float* d_out,
                            int T, int start_pos, int n_q, int n_kv, int hd,
                            int kv_cap, int sliding_window, KVCodec kv_codec,
                            hipStream_t stream);

// Single-token Split-K GQA decode (Static HIP Graph safe via d_pos_ptr) + optional per-head sigmoid gate
//   d_split_buf: [n_q * max_splits * (hd + 2)] floats
void launch_lfm_gqa_decode(const float* d_q,
                           const uint8_t* d_k_cache, const uint8_t* d_v_cache,
                           const __half* d_ks, const __half* d_vs,
                           const float* d_gate_logits, float* d_split_buf, float* d_out,
                           int pos_static, const int32_t* d_pos_ptr,
                           int n_q, int n_kv, int hd, int kv_cap, int sliding_window,
                           KVCodec kv_codec, hipStream_t stream);

// Single-token Split-K GQA decode + fused sigmoid gate + FWHT128 + INT8 quant directly for o_proj!
// Eliminates intermediate d_op_mid write/read AND separate ft_quantize_act_i8_m1 launch!
void launch_lfm_gqa_decode_ft_quant_i8_m1(const float* d_q,
                                          const uint8_t* d_k_cache, const uint8_t* d_v_cache,
                                          const __half* d_ks, const __half* d_vs,
                                          const float* d_gate_logits, float* d_split_buf,
                                          int8_t* d_x_i8, float* d_x_scale, float* d_x_sum,
                                          int pos_static, const int32_t* d_pos_ptr,
                                          int n_q, int n_kv, int hd, int kv_cap, int sliding_window,
                                          KVCodec kv_codec, uint32_t o_in_fwht_seed, hipStream_t stream);

// Batched GQA decode across B requests
void launch_lfm_gqa_decode_batch(const float* d_q,
                                 uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                 __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                 const int32_t* d_positions, const int32_t* d_caps,
                                 const float* d_gate_logits, float* d_out,
                                 int B, int n_q, int n_kv, int hd, int sliding_window,
                                 KVCodec kv_codec, hipStream_t stream);

// Fused SwiGLU activation: out[t, i] = silu(gu[t, i]) * gu[t, I + i]
void launch_lfm_swiglu_packed(const float* d_gu, float* d_out, int T, int I, hipStream_t stream);

// LFM2-MoE exact Sigmoid + ExpertBias Top-K router
void launch_lfm2_moe_route(const float* d_logits, const float* d_expert_bias,
                           int32_t* d_topk_idx, float* d_topk_w,
                           int T, int E, int K, bool use_bias, bool norm_topk,
                           float scaling_factor, hipStream_t stream);

// Scatter / gather helpers for multimodal injection and bias + activation
void launch_lfm_scatter_embeds(float* d_res, const float* d_mm_embeds, const int32_t* d_tok_idx,
                               int count, int H, hipStream_t stream);

// Bias + optional activation (act_kind: 0=none, 1=GELU erf, 2=GELU tanh, 3=SiLU)
void launch_lfm_bias_act(float* d_x, const float* d_bias, int T, int D, int act_kind, hipStream_t stream);

// ============================================================================
// LFM3-VL Vision, LFM3-Omni Audio Input & Speech Output, and SigLIP2 Kernels
// ============================================================================

// Extract LFM3-VL patches in exact [gh/2, gw/2, 2, 2, C=3, dt=2, 16, 16] merge-block order
//   If d_rgb1 == nullptr, duplicates d_rgb0 across dt=0 and dt=1 (still image).
void launch_lfm3_vis_extract_patches(const uint8_t* d_rgb0, const uint8_t* d_rgb1,
                                     float* d_patches, int H_px, int W_px,
                                     int patch_size, int merge_size, hipStream_t stream);

// Fused LFM3-VL Vision Conv2d over a single frame's merge-block tokens [gh*gw, H]:
//   bcx: [N, 3*H] -> B*x -> unmerge to (gh, gw) -> dw Conv2d(k=3, pad=1) -> remerge -> C * conv_out -> d_out [N, H]
void launch_lfm3_vis_conv2d(const float* d_bcx, const float* d_w_conv, float* d_out,
                            int gh, int gw, int merge_size, int H, hipStream_t stream);

// LFM3-VL Vision QK RMSNorm + Axial 2D RoPE on merge-block patch order [gh*gw, n_h, hd]
void launch_lfm3_vis_axial_rope_qk(float* d_q, float* d_k,
                                   const float* d_q_norm, const float* d_k_norm,
                                   int gh, int gw, int merge_size,
                                   int n_q, int n_kv, int hd, float norm_eps,
                                   float rope_theta, hipStream_t stream);

// Direct bidirectional/causal GQA attention on FP32 Q, K, V [T, n_h, hd] (used by Vision, Audio Enc, Depth Dec)
void launch_lfm_direct_gqa(const float* d_q, const float* d_k, const float* d_v,
                           const float* d_gate_logits, float* d_out,
                           int T, int n_q, int n_kv, int hd,
                           bool is_causal, int sliding_window, hipStream_t stream);

// LFM3-Omni Audio Downsampler Conv2d (stride 2, kernel 3, pad 1) + bias + optional SiLU + valid_len mask
//   Layout: [C, F, T] (channel-major, F = mel bins, T = frames)
void launch_lfm3_audio_conv2d_s2(const float* d_in, const float* d_w, const float* d_bias,
                                 float* d_out, int C_in, int C_out, bool depthwise,
                                 int F_in, int T_in, int valid_T_in, bool apply_silu,
                                 hipStream_t stream);

// Pointwise 1x1 Conv2d [C_in, F, T] -> [C_out, F, T] + bias + SiLU
void launch_lfm3_audio_pw_conv2d(const float* d_in, const float* d_w, const float* d_bias,
                                 float* d_out, int C_in, int C_out, int F, int T,
                                 bool apply_silu, hipStream_t stream);

// Transpose + flatten [C, F, T] -> [T, C*F] for lin_out GEMM
void launch_lfm3_audio_flatten_cft_to_tcf(const float* d_in, float* d_out,
                                          int C, int F, int T, hipStream_t stream);

// SigLIP2 (LFM2-VL) helpers: patch extract [gh*gw, 3*p*p], bilinear learned pos_embed add, 2x2 pixel unshuffle
void launch_siglip2_extract_patches(const uint8_t* d_rgb, float* d_patches,
                                    int H_px, int W_px, int patch_size, hipStream_t stream);
void launch_siglip2_add_pos_embed(float* d_x, const float* d_pos_table,
                                  int gh, int gw, int src_grid, int H, hipStream_t stream);
void launch_siglip2_pixel_unshuffle(const float* d_in, float* d_out,
                                    int gh, int gw, int factor, int H, hipStream_t stream);

} // namespace roq
