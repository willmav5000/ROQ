// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/kernels.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace roq {

// Per-layer GQA KV cache on a single GPU (local_kv = 1 for TP=2, 2 for TP=1; head_dim = 128)
// - Sliding-attention layers (39/52): fixed ring buffer of 2048 slots (only ~1 MB/layer!)
// - Global NoPE layers (13/52): dynamic 16K -> 1,048,576 (1M) slots (FP8 = 3.49 GB/GPU at 1M!)
struct MuseGlimmerLayerKVCache {
    uint8_t* d_k_data   = nullptr; // [capacity, local_kv, 128] (FP8: 1B/el; BF16: 2B/el)
    uint8_t* d_v_data   = nullptr; // [capacity, local_kv, 128]
    __half*  d_k_scale  = nullptr; // [capacity, local_kv] (FP8 per-head per-token scale)
    __half*  d_v_scale  = nullptr; // [capacity, local_kv]
    int      capacity   = 0;
    int      hard_max   = 0;
    int      local_kv   = 1;
    bool     is_local   = true;    // true => ring-buffered at sliding_window
    bool     in_gtt     = false;
    KVCodec  kv_codec   = KVCodec::FP8;

    void allocate(int init_cap, int max_cap, int n_kv, bool local_ring, KVCodec kvc, int dev);
    bool ensure_capacity(int needed, int dev);
    void clear(int dev);
    void free_all(int dev);
};

// 1. Embedding lookup + weightless RMSNorm (MuseGlimmerTextNormedEmbedding, eps = 1e-5)
void launch_mg_embed_norm(const int32_t* d_tokens, const void* d_embed_payload,
                          Codec emb_codec, int vocab_size,
                          float* d_out, int T, int H, float eps, hipStream_t stream,
                          uint32_t emb_seed = 0u);

// 2. Centered RMSNorm: out = RMSNorm(x, eps) * (1.0 + w)
void launch_mg_centered_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                                int T, int H, float eps, hipStream_t stream);

// 3. Fused Post-Norm + Residual Add + Optional Next Pre-Norm:
//      res[t] = res[t] + CenteredRMSNorm(sub[t], post_w, post_eps)
//      if (d_next_out != nullptr) next_out[t] = CenteredRMSNorm(res[t], next_w, next_eps)
void launch_mg_postnorm_add_prenorm(float* d_res, const float* d_sub,
                                    const float* d_post_w, float post_eps,
                                    const float* d_next_w, float next_eps,
                                    float* d_next_out,
                                    int T, int H, hipStream_t stream);

// 4. Standard Final RMSNorm (model.language_model.norm): out = RMSNorm(x, eps) * w  (NOT 1 + w!)
void launch_mg_std_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                           int T, int H, float eps, hipStream_t stream);

// 5. Fused Weightless QK-Norm (q *= qk_scale_factor) + Conditional Half-Split RoPE + KV Cache Write
//    Input d_qkvg layout per row: [Q (local_q*128), K (local_kv*128), V (local_kv*128), Gate (local_q*128)]
//    Modifies Q in-place (normed + scaled + RoPE'd) and writes normed/RoPE'd K and V into KV cache!
void launch_mg_qkv_prep_and_kv_write(float* d_qkvg,
                                     MuseGlimmerLayerKVCache& kv,
                                     int T, int pos_start, const int32_t* d_pos_ptr,
                                     int local_q, int local_kv,
                                     float rms_eps, float qk_scale, float rope_theta,
                                     hipStream_t stream);

// 6. GQA Attention (Sliding-2048 or Full Causal NoPE, Direct + Split-K for long ctx) FUSED with Sigmoid(Gate)!
void launch_mg_gqa_attn_gate(const float* d_qkvg,
                             const MuseGlimmerLayerKVCache& kv,
                             float* d_out, float* d_split_scratch,
                             int T, int pos_start, const int32_t* d_pos_ptr,
                             int local_q, int local_kv,
                             int sliding_window, // <= 0 for full causal attention
                             hipStream_t stream);

// 7. Continuous-Batched (B = 1..64) QK-Norm + RoPE + KV Write + GQA Attention + Sigmoid(Gate)
void launch_mg_qkv_prep_kv_write_batch(float* d_qkvg,
                                       uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                       __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                       const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                       KVCodec kvc, bool is_local,
                                       int B, int local_q, int local_kv,
                                       float rms_eps, float qk_scale, float rope_theta,
                                       hipStream_t stream);

void launch_mg_gqa_attn_gate_batch(const float* d_qkvg,
                                   uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                   __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                   const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                   KVCodec kvc, bool is_local, int sliding_window,
                                   float* d_out, int B, int local_q, int local_kv,
                                   hipStream_t stream);

// 8. Fused SwiGLU: out[t, i] = silu(gate_up[t, i]) * gate_up[t, I + i]
void launch_mg_swiglu(const float* d_gate_up, float* d_act, int T, int I_local, hipStream_t stream);

// 9. Pre-scaled Gemma-style logit softcap: logits = cap * tanh(logits * (mult / cap))
void launch_mg_logit_softcap(float* d_logits, int T, int V_local,
                             float output_multiplier, float softcap, hipStream_t stream);

// 10. Fast FP32 argmax (val + idx) over [T, V_local]
void launch_mg_argmax(const float* d_logits, int T, int V_local,
                      float* d_out_val, int32_t* d_out_idx, hipStream_t stream);

// 11. Strided 2D row copy: dst[t, dst_col_off .. +cols] = src[t, 0 .. +cols]
void launch_mg_copy_rows_strided(const float* d_src, float* d_dst,
                                 int T, int cols, int dst_stride, int dst_col_off,
                                 hipStream_t stream);

} // namespace roq
