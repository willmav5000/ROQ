// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/kernels.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace roq {

struct WideScales {
    float rd[3] = {0.5f, 0.5f, 0.5f};
    float ww[3] = {1.0f, 1.0f, 1.0f};
    float rt[3] = {0.95f, 0.95f, 0.95f};
};

// Host helper to compute exact BF16-rounded Wide Residual scalar weights from 3x BF16 logits
void compute_wide_scales_from_bf16(const uint16_t* read_logit_bf16,
                                   const uint16_t* write_logit_bf16,
                                   const uint16_t* ret_logit_bf16,
                                   float max_forget,
                                   WideScales& out);

void compute_wide_read_from_bf16(const uint16_t* read_logit_bf16, float rd_out[3]);

// ============================================================================
// 1. Wide Residual (3-stream) & Embedding Kernels
// ============================================================================

// Lookup token embeddings (BF16 or quantized ROQ) and replicate into 3 wide streams [T, 3, H]
void launch_m5_embed_wide(const int32_t* d_tokens,
                          const void* d_tok_emb, Codec emb_codec,
                          const DeviceCodebooks& cb,
                          float* d_streams,
                          int T, int H, int num_streams,
                          hipStream_t stream);

// Single or dual Wide Read + RMSNorm (streams [T, 3, H] -> out1 [T, H], optional out2 [T, H])
void launch_m5_wide_read_norm(const float* d_streams,
                              const float rd1[3], const float* d_norm_w1, float* d_out1,
                              bool has_r2, const float rd2[3], const float* d_norm_w2, float* d_out2,
                              int T, int H, float eps, hipStream_t stream);

// Fused Wide Write (with optional extra_upd = routed + shared) + optional Next Read(s) + RMSNorm
void launch_m5_wide_write_read(float* d_streams,
                               const float* d_upd,
                               const float* d_extra_upd, // nullptr if none
                               const float ww[3], const float rt[3],
                               bool has_r1, const float rd1[3], const float* d_norm_w1, float* d_out1,
                               bool has_r2, const float rd2[3], const float* d_norm_w2, float* d_out2,
                               int T, int H, float eps, hipStream_t stream,
                               int max_blocks = 0);

// Standard LayerNorm with weight + bias (used by DSA indexer q_input_norm [H], eps=1e-6)
void launch_m5_layernorm(const float* d_x, const float* d_w, const float* d_b,
                         float* d_out, int T, int D, float eps, hipStream_t stream);

// Elementwise clamped squared ReLU: x > 0 ? round_bf16(scale * tanh(min(x/scale, 15)))^2 : 0
void launch_m5_clamped_relu2(float* d_x, int total_elems, float clamp_scale, hipStream_t stream);

// ============================================================================
// 2. Gated Delta Product (GDP, Householder-3, 24 heads, DK=128, DV=64, conv=4)
// ============================================================================
// qkvg layout per row (stride = local_h * (128 + 384 + 192 + 64 + 1 + 3) = local_h * 772):
//   [Q: local_h*128 | K: local_h*384 | V: local_h*192 | G: local_h*64 | D: local_h | B: local_h*3]
// S state:    [local_h, 64, 128] FP32
// conv state: [local_h, 3, 704]  FP32
void launch_m5_gdp_forward(const float* d_qkvg,
                           const float* d_conv_q,   // [local_h*128, 4]
                           const float* d_conv_k,   // [local_h*384, 4]
                           const float* d_conv_v,   // [local_h*192, 4]
                           const float* d_A_log,    // [local_h]
                           const float* d_dt_bias,  // [local_h]
                           const float* d_o_norm,   // [local_h*64]
                           float* d_S,              // [local_h, 64, 128]
                           float* d_conv_state,     // [local_h, 3, 704]
                           float* d_y_out,          // [T, local_h*64]
                           int T, int local_heads, float eps, float decay_lb,
                           bool commit,
                           hipStream_t stream,
                           float* d_S_snaps = nullptr,    // optional [T, local_h, 64, 128]
                           float* d_conv_snaps = nullptr);// optional [T, local_h, 3, 704]

// Zero-replay O(1) MTP GDP snapshot restore (1 kernel launch across all 32 GDP layers!)
void launch_m5_gdp_restore_all(float* const* d_S_ptrs,
                               float* const* d_S_snap_ptrs,
                               float* const* d_conv_ptrs,
                               float* const* d_conv_snap_ptrs,
                               int num_gdp, int local_heads, int snap_idx,
                               hipStream_t stream);

// Continuous-batched 1-step GDP forward across B independent sequences in ONE kernel launch!
void launch_m5_gdp_forward_batch(const float* d_qkvg,         // [B, local_h*772]
                                 const float* d_conv_q,
                                 const float* d_conv_k,
                                 const float* d_conv_v,
                                 const float* d_A_log,
                                 const float* d_dt_bias,
                                 const float* d_o_norm,
                                 float* const* d_S_ptrs,      // [B] per-seq S state ptrs
                                 float* const* d_conv_ptrs,   // [B] per-seq conv state ptrs
                                 float* d_y_out,              // [B, local_h*64]
                                 int B, int local_heads, float eps, float decay_lb,
                                 hipStream_t stream);

// Speculative-batched V-step GDP forward across B independent sequences with per-step O(1) snapshots!
void launch_m5_gdp_forward_spec_batch(const float* d_qkvg,          // [B * V, local_h*772]
                                      const float* d_conv_q,
                                      const float* d_conv_k,
                                      const float* d_conv_v,
                                      const float* d_A_log,
                                      const float* d_dt_bias,
                                      const float* d_o_norm,
                                      float* const* d_S_ptrs,       // [B] per-seq S state ptrs
                                      float* const* d_conv_ptrs,    // [B] per-seq conv state ptrs
                                      float* const* d_S_snap_ptrs,  // [B] per-seq S snapshot ptrs ([V, local_h, 64, 128])
                                      float* const* d_conv_snap_ptrs,// [B] per-seq conv snapshot ptrs ([V, local_h, 3, 704])
                                      float* d_y_out,               // [B * V, local_h*64]
                                      int B, int V, int local_heads, float eps, float decay_lb,
                                      hipStream_t stream);

// ============================================================================
// 3. NoPE DeepSeek Sparse Attention (DSA MQA: 16Q/1KV, head_dim=256) + Indexer
// ============================================================================
struct M5DsaKVCacheLayer {
    KVCodec codec = KVCodec::BF16; // BF16 (1024 B/tok) or FP8 (528 B/tok)
    int max_tokens = 0;
    int hard_max_tokens = 1048576;
    int cur_tokens = 0;
    int head_dim = 256;
    int ix_dim = 128;
    bool has_indexer = true;

    // KV cache: BF16 -> uint16_t [max_tokens, 512] (K[256] + V[256])
    //           FP8  -> uint8_t  [max_tokens, 512] + __half [max_tokens, 2] (k_scale, v_scale)
    uint8_t* d_kv_data = nullptr;
    __half*  d_kv_scales = nullptr; // only used when codec == KVCodec::FP8

    // Indexer K cache: exact BF16 [max_tokens, 128] (256 B/tok)
    uint16_t* d_ix_k_bf16 = nullptr;
    bool kv_on_gtt = false;
    bool ix_on_gtt = false;

    void allocate(int initial_cap, int hard_max, KVCodec kvc, bool with_ix, int device_id);
    bool ensure_capacity(int needed_tokens, int device_id, hipStream_t stream);
    void free_all(int device_id);
    size_t vram_bytes() const;
};

// Write K, V into cache and (if has_ix) LayerNorm(128, eps=1e-6) K_ix into ix_k_bf16
// When d_pos_ptr != nullptr, reads pos_start from *d_pos_ptr (enables static HIP Graph capture!)
void launch_m5_dsa_kv_write(const float* d_qkv, // [T, qkv_stride] (Q: local_q*256 | K: 256 | V: 256 | K_ix: 128)
                            const M5DsaKVCacheLayer& cache,
                            const float* d_k_norm_w, const float* d_k_norm_b,
                            int T, int pos_start, int local_q_heads, int qkv_stride,
                            float ix_eps, hipStream_t stream,
                            const int32_t* d_pos_ptr = nullptr);

// Score all cached indexer keys for each query row [T] and select top-K (2048) indices
// When d_pos_ptr != nullptr, reads pos_start from *d_pos_ptr with fixed max_grid_end (enables >2K static HIP Graphs!)
void launch_m5_dsa_indexer_topk(const float* d_q_ix,       // [T, ix_heads * 128]
                                const float* d_w_ix,       // [T, ix_heads]
                                const uint16_t* d_ix_k_bf16, // [ctx, 128]
                                float* d_scores_scratch,   // [T, scores_stride]
                                uint32_t* d_topk_idx,      // [T, topk]
                                int T, int pos_start, int ix_heads, int topk,
                                int scores_stride, hipStream_t stream,
                                const int32_t* d_pos_ptr = nullptr,
                                int max_grid_end = 0);

// NoPE MQA attention (exact dense when c_end <= topk, sparse top-2048 when c_end > topk, split-K for decode!)
// When d_pos_ptr != nullptr, reads pos_start from *d_pos_ptr and uses fixed force_splits (for HIP Graph!)
void launch_m5_dsa_mqa_attention(const float* d_qkv,       // [T, qkv_stride]
                                 const M5DsaKVCacheLayer& cache,
                                 const uint32_t* d_topk_idx, // [T, topk] (ignored when c_end <= topk)
                                 float* d_out,             // [T, local_q_heads * 256]
                                 float* d_split_partial,   // [T * splits * local_q_heads * (256 + 2)]
                                 int T, int pos_start, int local_q_heads, int qkv_stride,
                                 int topk, bool use_sparse, int max_splits,
                                 hipStream_t stream,
                                 const int32_t* d_pos_ptr = nullptr);

// Continuous-batched 1-step DSA KV write, indexer top-k, and MQA attention across B sequences!
void launch_m5_dsa_kv_write_batch(const float* d_qkv,
                                  uint8_t* const* d_kv_data_ptrs,
                                  __half* const* d_kv_scale_ptrs,
                                  uint16_t* const* d_ix_k_ptrs,
                                  const int32_t* d_pos_arr,
                                  KVCodec kv_codec, bool has_ix,
                                  const float* d_k_norm_w, const float* d_k_norm_b,
                                  int B, int local_q_heads, int qkv_stride,
                                  float ix_eps, hipStream_t stream);

void launch_m5_dsa_indexer_topk_batch(const float* d_q_ix,
                                      const float* d_w_ix,
                                      uint16_t* const* d_ix_k_ptrs,
                                      const int32_t* d_pos_arr,
                                      float* d_scores_scratch,
                                      uint32_t* d_topk_idx,
                                      int B, int max_pos_end, int ix_heads, int topk,
                                      int scores_stride, hipStream_t stream);

void launch_m5_dsa_mqa_attention_batch(const float* d_qkv,
                                       uint8_t* const* d_kv_data_ptrs,
                                       __half* const* d_kv_scale_ptrs,
                                       const int32_t* d_pos_arr,
                                       KVCodec kv_codec,
                                       const uint32_t* d_topk_idx,
                                       float* d_out,
                                       int B, int local_q_heads, int qkv_stride,
                                       int topk, bool use_sparse, hipStream_t stream);

// ============================================================================
// 4. 512E Latent Shortcut MoE (NORMALIZED_SIGMOID + MXFP4/ROQ + Clamped ReLU^2)
// ============================================================================
void launch_m5_router_topk(const float* d_logits,    // [T, E]
                           const float* d_bias,      // [E]
                           int32_t* d_topk_ids,      // [T, topk]
                           float* d_topk_weights,    // [T, topk]
                           int T, int num_experts, int topk,
                           float routed_scale, bool bias_on_logits,
                           hipStream_t stream);

// Routed latent experts forward:
//   z [T, L=768] -> topk experts (w1 [I_local, L] + clamped_relu2 + w2 [L, I_local]) -> weighted sum y [T, L]
// Supports Codec::ROQ_MXFP4 (native 64B E2M1 + 4B UE8M0), ROQ_L4_NF4, ROQ_L3, ROQ_L2, ROQ_FP8M, EXPERT_MIXED!
void launch_m5_latent_moe_experts(const float* d_z,              // [T, L] (raw if MXFP4/FP8M, FWHT-rotated if L2/L3/L4)
                                  const int32_t* d_topk_ids,     // [T, topk]
                                  const float* d_topk_weights,   // [T, topk]
                                  const void* d_w1_payload,      // stacked [E, I_local, L] or EXPERT_MIXED
                                  const void* d_w2_payload,      // stacked [E, L, I_local] or EXPERT_MIXED
                                  Codec w1_codec, Codec w2_codec,
                                  uint32_t w2_hadamard_seed,
                                  float* d_y_out,                // [T, L]
                                  float* d_act_scratch,          // [T * topk, I_local]
                                  int T, int L, int I_local,
                                  int num_experts, int topk,
                                  float clamp_scale,
                                  const DeviceCodebooks& cb,
                                  hipStream_t stream,
                                  bool w2_fast_qt_t158 = false,
                                  bool w2_all_qt10 = false,
                                  bool w1_all_qt10 = false,
                                  bool w1_all_mxfp4 = false,
                                  bool w1_fast_qt = false,
                                  bool w2_all_mxfp4 = false,
                                  bool allow_grouped = true,
                                  Codec w1_uniform_qt = Codec::FP32,
                                  Codec w2_uniform_qt = Codec::FP32);

// Weighted combine + BF16 round + RMSNorm on latent vector [T, L=768]
// (Used when y_out was reduced across TP=2 before applying routed_expert_norm)
void launch_m5_latent_rmsnorm(const float* d_y, const float* d_expert_norm_w,
                              float* d_y_norm_out, int T, int L, float eps,
                              hipStream_t stream, int max_blocks = 0);

// ============================================================================
// 5. Native MTP Helpers & Fast Argmax
// ============================================================================
// Fused MTP prep: embed(tok) -> rmsnorm(norm_e) concat rmsnorm(h, norm_h) -> [T, 2*H]
void launch_m5_mtp_prep(const int32_t* d_tokens,
                        const void* d_tok_emb, Codec emb_codec,
                        const DeviceCodebooks& cb,
                        const float* d_h,
                        const float* d_norm_e,
                        const float* d_norm_h,
                        float* d_cat_out, // [T, 2*H]
                        int T, int H, float eps, hipStream_t stream);

// Residual add (with optional extra) + RMSNorm for non-wide MTP layer
void launch_m5_add_rmsnorm(float* d_res,
                           const float* d_upd,
                           const float* d_extra, // nullptr if none
                           const float* d_norm_w,
                           float* d_y_out,
                           int T, int H, float eps, hipStream_t stream);

// Dual RMSNorm for MTP layer input (res -> x_mixer, x_shortcut)
void launch_m5_dual_rmsnorm(const float* d_x,
                            const float* d_w1, float* d_y1,
                            bool has_second, const float* d_w2, float* d_y2,
                            int T, int H, float eps, hipStream_t stream);

// Fast GPU argmax returning both max value and index per row (for zero-AllGather TP=2 greedy decode!)
void launch_m5_argmax_val_idx(const float* d_logits, int T, int V_local,
                              float* d_out_val, int32_t* d_out_idx,
                              hipStream_t stream);

// Pre-allocate Mistral-5 MoE dedup/grouped + GDP prefill scratch on device (HIP Graph & TP=2 P2P safe!)
void prealloc_m5_moe_scratch(int dev, int max_tok = 2048, int topk = 10,
                             int num_experts = 512, int latent_dim = 768,
                             int local_gdp_heads = 12);

// Native ROQ_MXFP4 GEMV / dequant helper (used by tests & quantizer)
void launch_mxfp4_dequant_to_fp32(const void* d_mxfp4_payload, float* d_out,
                                  int rows, int cols, hipStream_t stream);

// Pack SafeTensors split MXFP4 (weight [N, K/2] + weight_scale [N, K/32]) into ROQ_MXFP4 interleaved 68B/128-elem blocks
void pack_safetensors_mxfp4_to_roq(const uint8_t* st_weight, const uint8_t* st_scale,
                                   uint8_t* roq_out, int rows, int cols);

// Calibration hooks: accumulate H_z [L, L] += z^T z and per-expert neuron activation energy E[(w * act)^2]
void launch_m5_calib_accum_hz(const float* d_z, float* d_H_z, int T, int L, hipStream_t stream);
void launch_m5_calib_accum_act(const float* d_act, const int32_t* d_topk_ids, const float* d_topk_w,
                               float* d_neuron_act_sq, float* d_route_cnt, float* d_route_wsq,
                               int T, int topk, int I_local, bool accum_routes, hipStream_t stream);

} // namespace roq
