// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/kernels.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace roq {

// ============================================================================
// Inkling-2-Mini (thinkingmachines/Inkling-2-Mini) AMD RDNA 4 (gfx1201) Kernels
// ============================================================================

// Per-visit KV cache (either local SWA-1024 fixed ring buffer or global dynamic 16K -> 1M)
struct Ink2KVCacheVisit {
    KVCodec codec = KVCodec::FP8; // FP8 (1B/elem + FP16 per-head-token scale) or FP16 (2B/elem)
    bool is_global = false;
    int  ring_cap = 0;            // Allocated capacity (local: 1024 + chunk, global: 16K -> 1M)
    int  hard_max_tokens = 1048576;
    int  local_kv_heads = 8;
    int  head_dim = 128;

    // Layout: [local_kv_heads, ring_cap, head_dim]
    //   FP16: uint16_t* (2B/elem)
    //   FP8:  uint8_t*  (1B/elem) + __half* scale [local_kv_heads, ring_cap]
    uint8_t* d_k_data = nullptr;
    uint8_t* d_v_data = nullptr;
    __half*  d_k_scale = nullptr; // only used when codec == KVCodec::FP8
    __half*  d_v_scale = nullptr; // only used when codec == KVCodec::FP8

    void allocate(int initial_cap, int hard_max, int kv_heads, int hdim,
                  bool global, KVCodec kvc, int device_id);
    bool ensure_capacity(int needed_tokens, int cur_tokens, int device_id, hipStream_t stream);
    void free_all(int device_id);
    size_t vram_bytes() const;
};

// 1. Token embedding lookup + RMSNorm -> p_buf [T, H]
void launch_ink2_embed_norm(const int32_t* d_tokens,
                            const void* d_tok_emb, Codec emb_codec,
                            int vocab_size,
                            const DeviceCodebooks& cb,
                            const float* d_embed_norm_w,
                            float* d_out,
                            int T, int H, float eps, hipStream_t stream);

// 1b. Direct Inkling-2 RMSNorm: out = x * rsqrt(mean(x^2) + eps) * weight (NO 1+w offset!)
void launch_ink2_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                         int T, int H, float eps, hipStream_t stream);

// 2. Attention Residuals (n_queries = 1 for local/mlp/output, 3 for global q/k/v)
//    sources: blocks[row, 0..n_blocks-1, :] + partial[row, :]
//    out[q_idx * T + row, :] = (optional RMSNorm(norm_w[q_idx * norm_stride]))(sum_s alpha_s * inv_rms_s * src_s)
void launch_ink2_attn_res(const float* d_blocks,     // [T, num_blocks_max, H] (num_blocks_max = 4)
                          const float* d_partial,    // [T, H]
                          const float* d_queries,    // [n_queries, H]
                          const float* d_norm_w,     // nullptr if !apply_norm, else [n_queries, H]
                          float* d_out,              // [n_queries, T, H]
                          int T, int H, int n_blocks, int n_queries,
                          bool apply_norm, int norm_stride,
                          float eps, hipStream_t stream);

// 3. Cross-Pass Loop Messages (runs at visit 18 and visit 30)
//    Normalizes blocks[row, 2, :] -> bank0_norm, p_buf[row, :] -> bank1_norm,
//    computes 48 2-way softmax weights msg_weights[48, T, 2]
void launch_ink2_loop_messages(const float* d_blocks,         // [T, 4, H]
                               const float* d_p,              // [T, H]
                               const float* d_all_queries,    // [48, H]
                               float* d_bank0_norm,           // [T, H]
                               float* d_bank1_norm,           // [T, H]
                               float* d_msg_weights,          // [48, T, 2]
                               int T, int H, float eps, hipStream_t stream);

// 4. Multi-CU Parallel Loop Controller (splits 1-CU bottleneck across all 64 R9700 CUs!)
//    d_hm_scratch: [T, 2*H] FP32, d_zeta_scratch: [T, gate_rank] FP32
void launch_ink2_loop_control(const float* d_h,               // [T, H]
                              const float* d_bank0_norm,      // [T, H]
                              const float* d_bank1_norm,      // [T, H]
                              const float* d_msg_w,           // [T, 2]
                              const uint16_t* d_down_f16,     // [64, 2*H] FP16
                              const uint16_t* d_forget_f16,   // [H, 64] FP16
                              const uint16_t* d_gain_f16,     // [H, 64] FP16
                              const float* d_norm_w,          // [H] (nullptr if !apply_norm)
                              float* d_hm_scratch,            // [T, 2*H] (nullptr -> fallback single-block)
                              float* d_zeta_scratch,          // [T, 64]
                              float* d_out,                   // [T, H]
                              int T, int H, int gate_rank,
                              bool apply_norm, float eps, hipStream_t stream);

// 5. Short Convolution (kernel=4, residual 1+w3, optional per-KV-head dynamic taps)
//    conv_hist layout: [3, C] (h0 = t-3, h1 = t-2, h2 = t-1)
void launch_ink2_short_conv(const float* d_x,                 // [T, C]
                            const float* d_w,                 // [C, 4] (w0,w1,w2,w3)
                            const float* d_dyn,               // nullptr or [T, local_kv_heads * 4]
                            float* d_hist,                    // [3, C] updated in-place
                            float* d_out,                     // [T, C]
                            int T, int C, bool is_dyn, hipStream_t stream);

// Continuous-batched 1-step short conv across B independent sequences
void launch_ink2_short_conv_batch(const float* d_x,           // [B, C]
                                  const float* d_w,           // [C, 4]
                                  const float* d_dyn,         // nullptr or [B, local_kv_heads * 4]
                                  float* const* d_hist_ptrs,  // [B] each [3, C]
                                  float* d_out,               // [B, C]
                                  int B, int C, bool is_dyn, hipStream_t stream);

// 5b. Fused post-attn short conv + AttnRes boundary block write + partial_buf update
void launch_ink2_short_conv_attn_partial(const float* d_x,    // [T, H]
                                         const float* d_w,    // [H, 4]
                                         float* d_hist,       // [3, H]
                                         const float* d_p,    // [T, H]
                                         float* d_blocks,     // [T, 4, H]
                                         float* d_partial,    // [T, H]
                                         int T, int H, int boundary_slot,
                                         hipStream_t stream);

void launch_ink2_short_conv_attn_partial_batch(const float* d_x,
                                               const float* d_w,
                                               float* const* d_hist_ptrs,
                                               const float* d_p,
                                               float* d_blocks,
                                               float* d_partial,
                                               int B, int H, int boundary_slot,
                                               hipStream_t stream);

// 5c. Fused post-MLP short conv + p_buf = partial_buf + conv_out
void launch_ink2_short_conv_mlp_partial(const float* d_x,     // [T, H]
                                        const float* d_w,     // [H, 4]
                                        float* d_hist,        // [3, H]
                                        const float* d_partial, // [T, H]
                                        float* d_p,           // [T, H]
                                        int T, int H, hipStream_t stream);

void launch_ink2_short_conv_mlp_partial_batch(const float* d_x,
                                              const float* d_w,
                                              float* const* d_hist_ptrs,
                                              const float* d_partial,
                                              float* d_p,
                                              int B, int H, hipStream_t stream);

// 6. Attention Prep: Q/R L2-clip + global log scaling + K L2-clip + V RMSNorm (no gamma) + KV cache write
void launch_ink2_attn_prep(const float* d_qgrs,               // [T, qgrs_stride]
                           const float* d_k_conv,             // [T, local_kv * 128]
                           const float* d_v_conv,             // [T, local_kv * 128]
                           const float* d_q_clip,             // [local_q * 128]
                           const float* d_rel_clip,           // [local_q * 16]
                           __half* d_q_f16,                   // [T, local_q * 128]
                           __half* d_r_f16,                   // [T, local_q * 16]
                           const Ink2KVCacheVisit& kv,
                           int T, int pos_start,
                           int local_q_heads, int local_kv_heads, int qgrs_stride,
                           float qk_clip, float rel_clip,
                           float log_floor, float log_alpha, float eps,
                           hipStream_t stream,
                           const int32_t* d_pos_ptr = nullptr);

void launch_ink2_attn_prep_batch(const float* d_qgrs,
                                 const float* d_k_conv,
                                 const float* d_v_conv,
                                 const float* d_q_clip,
                                 const float* d_rel_clip,
                                 __half* d_q_f16,
                                 __half* d_r_f16,
                                 uint8_t* const* d_k_ptrs,
                                 uint8_t* const* d_v_ptrs,
                                 __half* const* d_ks_ptrs,
                                 __half* const* d_vs_ptrs,
                                 const int32_t* d_ring_caps,
                                 const int32_t* d_pos_arr,
                                 KVCodec kv_codec, bool is_global,
                                 int B, int local_q_heads, int local_kv_heads, int qgrs_stride,
                                 float qk_clip, float rel_clip,
                                 float log_floor, float log_alpha, float eps,
                                 hipStream_t stream);

// 7. NoPE Attention with 16D Relative Positional Bias + Attention Sink + Sigmoid Output Gate
//    Supports direct prefill, split-K decode (for long global context), and continuous-batched decode!
void launch_ink2_attention(const __half* d_q_f16,             // [T, local_q * 128]
                           const __half* d_r_f16,             // [T, local_q * 16]
                           const float* d_qgrs,               // [T, qgrs_stride] (for gate & sink!)
                           const __half* d_rel_bias,          // [1024, 16] FP16
                           const Ink2KVCacheVisit& kv,
                           float* d_out,                      // [T, local_q * 128]
                           float* d_split_partial,            // [T * max_splits * local_q * 130]
                           int T, int pos_start,
                           int local_q_heads, int local_kv_heads, int qgrs_stride,
                           int window, int max_splits,
                           hipStream_t stream,
                           const int32_t* d_pos_ptr = nullptr);

void launch_ink2_attention_batch(const __half* d_q_f16,
                                 const __half* d_r_f16,
                                 const float* d_qgrs,
                                 const __half* d_rel_bias,
                                 uint8_t* const* d_k_ptrs,
                                 uint8_t* const* d_v_ptrs,
                                 __half* const* d_ks_ptrs,
                                 __half* const* d_vs_ptrs,
                                 const int32_t* d_ring_caps,
                                 const int32_t* d_pos_arr,
                                 KVCodec kv_codec,
                                 float* d_out,
                                 int B, int local_q_heads, int local_kv_heads, int qgrs_stride,
                                 int window, hipStream_t stream);

// 8. 128E MoE Router Top-8 (sigmoid + bias, top-8 sorted ascending, weights = sig * route_scale / sum)
void launch_ink2_router_topk(const float* d_logits,           // [T, E]
                             const float* d_bias,             // [E]
                             int32_t* d_topk_ids,             // [T, top_k]
                             float* d_topk_weights,           // [T, top_k]
                             int T, int num_experts, int top_k, float route_scale,
                             hipStream_t stream);

// 9. 128E MoE Forward with SiTU Activation & EP Support (expert_start .. expert_start + local_experts - 1)
//    Supports Codec::ROQ_NVFP4, ROQ_FP8M, ROQ_L4_NF4, ROQ_L3, ROQ_L2, EXPERT_MIXED, BF16!
void launch_ink2_moe_forward(const float* d_x_raw,            // [T, H] (raw for NVFP4/FP8M/BF16)
                             const float* d_x_rot,            // [T, H] (FWHT-128 rotated for L2/L3/L4, or same as raw)
                             const int32_t* d_topk_ids,       // [T, top_k]
                             const float* d_topk_weights,     // [T, top_k]
                             const void* d_w13_payload,       // [local_E, 2*I, H] (de-interleaved: 0..I-1=gate, I..2I-1=up)
                             const void* d_w2_payload,        // [local_E, H, I]
                             Codec w13_codec, Codec w2_codec,
                             uint32_t w2_hadamard_seed,
                             float* d_act_scratch,            // [T * top_k, I]
                             float* d_out,                    // [T, H]
                             int T, int H, int I,
                             int expert_start, int local_experts, int top_k,
                             float gate_softcap, float up_softcap,
                             const DeviceCodebooks& cb,
                             hipStream_t stream);

// 10. Final Logit Softcap: x = cap * tanh(clamp(x / cap, -15, 15))
void launch_ink2_softcap(float* d_logits, int total_elems, float cap, hipStream_t stream);

// 11. Small FP16 linear projection (for k_conv_proj / v_conv_proj [local_kv*4, H] and router if FP16)
void launch_ink2_fp16_linear(const float* d_x, const uint16_t* d_w_f16, float* d_y,
                             int M, int N, int K, hipStream_t stream);

} // namespace roq
