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

// 1b. Raw unnormalized token embedding lookup (for DFlash-2 shared target embed_tokens)
void launch_mg_embed_raw(const int32_t* d_tokens, const void* d_embed_payload,
                         Codec emb_codec, int vocab_size,
                         float* d_out, int T, int H, float scale, hipStream_t stream,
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

// 11. Strided 2D row copy: dst[t, dst_col_off .. +cols] = src[t, 0 .. +cols] (src_stride=0 => cols)
void launch_mg_copy_rows_strided(const float* d_src, float* d_dst,
                                 int T, int cols, int dst_stride, int dst_col_off,
                                 hipStream_t stream, int src_stride = 0);

// ============================================================================
// 12. DFlash-2 Block-16 Speculative Drafting Kernels (AMD gfx1201, SCR=0B)
// ============================================================================

// 12a. Fused Residual Add + Standard Qwen3 RMSNorm: res += sub; out = RMSNorm(res, eps) * w
void launch_mg_dflash_res_add_std_rmsnorm(float* d_res, const float* d_sub,
                                          const float* d_w, float* d_out,
                                          int T, int H, float eps, hipStream_t stream);

// 12b. DFlash-2 Grouped Dynamic Causal Convolution (taps=2, group_size=16, block_size=16, side=0/1)
void launch_mg_dflash_grouped_conv(const float* d_x, const float* d_coeff,
                                   const float* d_base_kernel, float* d_out,
                                   int side, int T, int H, int group_size, int block_size,
                                   hipStream_t stream);

// 12c. Context KV Precomputation Store: reads fused [T_ctx, num_layers, 2, local_kv, 128],
//      applies per-layer Qwen3 k_norm[128] + NeoX RoPE (theta=500000) and stores BF16 into
//      contiguous [num_layers, ring_cap, local_kv, 128] power-of-2 ring cache.
void launch_mg_dflash_ctx_kv_store(const float* d_ctx_kv, const float* d_k_norms_packed,
                                   uint16_t* d_k_ring, uint16_t* d_v_ring,
                                   int num_layers, int ring_cap, int T_ctx,
                                   int pos_start, const int32_t* d_pos_ptr,
                                   int local_kv, float rms_eps, float rope_theta,
                                   hipStream_t stream);

// 12d. DFlash-2 Query QKV Norm (weighted q_norm/k_norm) + NeoX RoPE in-place on [T_q, (local_q + 2*local_kv)*128]
void launch_mg_dflash_qkv_norm_rope(float* d_qkv,
                                    const float* d_q_norm, const float* d_k_norm,
                                    int T_q, int pos_start, const int32_t* d_pos_ptr,
                                    int local_q, int local_kv, float rms_eps, float rope_theta,
                                    hipStream_t stream);

// 12e. Native gfx1201 BF16->FP32 WMMA Non-Causal Sliding-2048 GQA Attention for DFlash-2 (T_q <= 16, HD=128)
//      Attends to committed context KVs in [ring_cap] BF16 ring AND all T_q query KVs in d_qkv bidirectionally!
//      When d_split_scratch != nullptr, uses 128-block Split-K WMMA to saturate all 64 R9700 CUs!
void launch_mg_dflash_attn_wmma(const float* d_qkv,
                                const uint16_t* d_k_ring_layer, const uint16_t* d_v_ring_layer,
                                float* d_out, int ring_cap, int sliding_window,
                                int T_q, int ctx_len_static, const int32_t* d_ctx_len_ptr,
                                int local_q, int local_kv, hipStream_t stream,
                                float* d_split_scratch = nullptr);

// 12f. Exact 2-stage Descending Top-16 Extractor over [M, V_local] (zero expf, 32-block stage1 -> 1-block stage2)
//      d_blk_vals / d_blk_idx must hold at least M * 32 * 16 elements.
void launch_mg_logits_topk16(const float* d_logits, int M, int V_local,
                             float* d_blk_vals, int32_t* d_blk_idx,
                             float* d_out_vals, int32_t* d_out_idx,
                             hipStream_t stream);

// 12g. Single-Launch 512-Thread (16-Wave) Rank-256 Sequential 15-Step Candidate Selector Walk
//      temperature <= 0 -> exact greedy argmax; temperature > 0 -> softmax sampling + writes realized_scores[steps, 16]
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
                                     hipStream_t stream);

// 12h. Device-Side TP=2 P2P Top-16 Push (Rank 1, HIP-Graph-safe) + Fused Top-16 Merge & Selector Walk (Rank 0)
//      Eliminates Rank 1 host sync, CPU merge, and H2D round-trip between draft & selector!
void launch_mg_dflash2_tp2_push_topk(const float* d_src_vals, const int32_t* d_src_idx,
                                     float* d_peer_vals_base, int32_t* d_peer_idx_base,
                                     uint32_t* d_peer_flag, uint32_t* d_my_seq,
                                     int num_steps, int top_k, int slot_stride,
                                     hipStream_t stream);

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
                                               hipStream_t stream);

// ============================================================================
// 13. Batched Speculative DFlash-2 Kernels (B = 1..8 concurrent sequences, SCR=0B)
// ============================================================================

// Gather arbitrary FP32 rows: dst[r, 0..cols) = src[d_src_rows[r], 0..cols)
void launch_mg_gather_rows_f32(const float* d_src, float* d_dst,
                               const int32_t* d_src_rows, int n_rows, int cols,
                               hipStream_t stream);

// Speculative-batch (B seqs x V tokens) QK-Norm + RoPE + KV Cache Write
void launch_mg_qkv_prep_kv_write_spec_batch(float* d_qkvg,
                                            uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                            __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                            const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                            KVCodec kvc, bool is_local,
                                            int B, int V, int local_q, int local_kv,
                                            float rms_eps, float qk_scale, float rope_theta,
                                            hipStream_t stream);

// Speculative-batch (B seqs x V<=16 tokens) BF16->FP32 WMMA FlashAttention-2 + Sigmoid(Gate)
void launch_mg_gqa_attn_gate_spec_batch(const float* d_qkvg,
                                        uint8_t* const* d_k_ptrs, uint8_t* const* d_v_ptrs,
                                        __half* const* d_ks_ptrs, __half* const* d_vs_ptrs,
                                        const int32_t* d_pos_arr, const int32_t* d_cap_arr,
                                        KVCodec kvc, bool is_local, int sliding_window,
                                        float* d_out, int B, int V, int local_q, int local_kv,
                                        hipStream_t stream);

// Batched DFlash-2 Context KV Store (scatters compacted accepted rows into per-seq BF16 rings)
void launch_mg_dflash_ctx_kv_store_batch(const float* d_ctx_kv, const float* d_k_norms_packed,
                                         uint16_t* const* d_k_ring_ptrs, uint16_t* const* d_v_ring_ptrs,
                                         const int32_t* d_seq_arr, const int32_t* d_pos_arr,
                                         int num_layers, int ring_cap, int tot_rows,
                                         int local_kv, float rms_eps, float rope_theta,
                                         hipStream_t stream);

// Batched DFlash-2 Query QKV Weighted Norm + NeoX RoPE (B seqs x V tokens)
void launch_mg_dflash_qkv_norm_rope_batch(float* d_qkv,
                                          const float* d_q_norm, const float* d_k_norm,
                                          int B, int V, const int32_t* d_ctx_len_arr,
                                          int local_q, int local_kv, float rms_eps, float rope_theta,
                                          hipStream_t stream);

// Batched DFlash-2 BF16->FP32 WMMA Non-Causal Sliding-2048 GQA Attention (B seqs x T_q<=16)
void launch_mg_dflash_attn_wmma_batch(const float* d_qkv,
                                      uint16_t* const* d_k_ring_ptrs, uint16_t* const* d_v_ring_ptrs,
                                      size_t layer_elem_off, float* d_out,
                                      int ring_cap, int sliding_window,
                                      int B, int T_q, const int32_t* d_ctx_len_arr,
                                      int local_q, int local_kv, hipStream_t stream);

// Batched DFlash-2 Parallel 15-Step Candidate Selector Walk (dim3(B), per-seq anchor/temp/seed)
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
                                           hipStream_t stream);

} // namespace roq
