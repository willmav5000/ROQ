// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/kernels.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace roq {

// ============================================================================
// Tencent Hy4.1-flash (iHC + Hybrid Gated MLA DSA/SWA + Compressed Indexer
//                      + LatentMoE 512E + Engram + 27L ViT)
// 100% AMD RDNA 4 (gfx1201) Native Wave32 HIP Kernels (SCR=0B, SPILL=0)
// ============================================================================

// Compressed MLA Latent KV Cache:
// Stores shared latent c_kv [512] + RoPE'd k_rot [64] per token.
//   - SWA layers (30): fixed 512-slot ring buffer (10 MB total across all 30 layers in FP8!)
//   - DSA layers (12): dynamic 16K -> 1M latent buffer (7.9 GB @ 1M in FP8, 120 MB @ 16K!)
struct Hy4LatentKVCache {
    bool     is_ring = false;
    bool     use_fp8 = true;       // true: FP8 E4M3 + UE8M0 per-32 for c_kv + BF16 k_rot; false: BF16 both
    int      capacity = 0;         // 512 for SWA ring, dynamic 16K..1M for DSA
    int      kv_lora_rank = 512;
    int      rope_dim = 64;

    uint8_t*  d_ckv_fp8   = nullptr; // [capacity, 512] E4M3FN (when use_fp8)
    uint8_t*  d_ckv_scale = nullptr; // [capacity, 16]  UE8M0  (when use_fp8)
    uint16_t* d_ckv_bf16  = nullptr; // [capacity, 512] BF16   (when !use_fp8)
    uint16_t* d_krot_bf16 = nullptr; // [capacity, 64]  BF16   (always BF16 for exact RoPE phase!)
};

// Compressed Lightning Indexer Group Key Cache (12 DSA layers, group_size = 4):
// Stores pooled & RoPE'd group keys [max_groups, 128] in BF16 (0.80 GB @ 1M ctx across all 12 layers!)
// Plus 4-slot tail buffer holding 0..3 incomplete token keys + first-token 3D position across steps!
struct Hy4IndexerKCache {
    int       capacity_groups = 0;   // dynamic 4K -> 262,144 groups (16K -> 1M tokens)
    int       head_dim = 128;
    int       group_size = 4;

    uint16_t* d_k_groups    = nullptr; // [capacity_groups, 128] BF16
    float*    d_tail_keys   = nullptr; // [4, 128] FP32 (incomplete group token keys)
    int32_t*  d_tail_pos3   = nullptr; // [3] int32 (pos_t, pos_h, pos_w of group's 1st token)
    // 16-slot ring of recent token keys & 3D positions for O(1) DFly2.1 rollback!
    float*    d_recent_keys = nullptr; // [16, 128] FP32 (optional, allocated by SequenceState)
    int32_t*  d_recent_pos3 = nullptr; // [16, 3]   int32
};

// 1. Token embedding lookup (BF16 or ROQ-FT) -> repeat across hc_mult=4 streams [T, 4, H]
void launch_hy4_embed_repeat_hc(const void* d_embed_w, Codec embed_codec, uint32_t embed_seed,
                                const int32_t* d_tokens, float* d_hc_streams,
                                int T, int H, int hc_mult, hipStream_t stream);

// 2. Standard RMSNorm (eps = 1e-5): y = x * rsqrt(mean(x^2) + eps) * (w ? w : 1)
void launch_hy4_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                        int T, int D, float eps, hipStream_t stream);

// 3. Identity Hyper-Connection Pre (FP32 exact):
//    Computes inv_rms = rsqrt(mean(flat^2) + rms_eps), mixes = (flat @ hc_fn^T) * inv_rms,
//    pre[k]  = sigmoid(mixes[k]   * scale[0] + base[k])   + hc_eps,
//    post[k] = hc_mag * sigmoid(mixes[4+k] * scale[1] + base[4+k]) + hc_eps,
//    and collapsed (+ optionally RMSNorm'd) sublayer input out[t, d] = rmsnorm(sum_k pre[k]*x[k,d]) * norm_w[d].
void launch_hy4_ihc_pre(const float* d_hc_streams, const float* d_hc_fn,
                        const float* d_hc_base, const float* d_hc_scale,
                        const float* d_norm_w,
                        float* d_post_out, float* d_sub_in_out,
                        int T, int H, int hc_mult, float hc_mag,
                        float rms_eps, float hc_eps, hipStream_t stream,
                        float* d_partials = nullptr);

// 4. Identity Hyper-Connection Post Residual Add (fused with optional post-sublayer sandwich RMSNorm!):
//    If d_post_norm_w != nullptr: sub = rmsnorm(d_sub_out, d_post_norm_w, rms_eps)
//    Then in-place: d_hc_streams[t, k, d] += d_post[t, k] * sub[t, d]
void launch_hy4_ihc_post_add(float* d_hc_streams, const float* d_sub_out,
                             const float* d_post, const float* d_post_norm_w,
                             int T, int H, int hc_mult, float rms_eps, hipStream_t stream);

// 5. Final Hyper-Head collapse + final RMSNorm (`model.hc_head` + `model.norm`):
//    pre[k] = sigmoid(((flat @ hc_head_fn^T) * inv_rms) * scale[0] + base[k]) + hc_eps
//    out = rmsnorm(sum_k pre[k] * x[k], d_final_norm_w, rms_eps)
void launch_hy4_hc_head_norm(const float* d_hc_streams, const float* d_hc_fn,
                             const float* d_hc_base, const float* d_hc_scale,
                             const float* d_final_norm_w, float* d_out,
                             int T, int H, int hc_mult,
                             float rms_eps, float hc_eps, hipStream_t stream);

// 6. Engram Per-Head RMSNorm:
//    In: d_raw [T, num_heads, head_dim] (16 x 96)
//    Weights: d_head_norms [num_heads, head_dim] FP32
//    Out: d_normed [T, num_heads * head_dim] (flattened 1536)
void launch_hy4_engram_head_norm(const float* d_raw, const float* d_head_norms,
                                 float* d_normed, int T, int num_heads, int head_dim,
                                 float eps, hipStream_t stream);

// 7. Add bias [D] to [T, D] in-place
void launch_hy4_add_bias_inplace(float* d_x, const float* d_bias, int T, int D, hipStream_t stream);

// 8. Engram Gated Residual Addition into 4 iHC Streams (exact HYV4FlashEngramLayer):
//    d_keys: [T, 4, H] (key_projs[hc](emb) + bias), d_val: [T, H] (value_proj(emb) + bias)
//    d_norm_key [4, H], d_norm_query [4, H], d_pre_gamma [H], d_hc_scales [4, H]
//    d_ple_mask: [T] uint8 (0 = masked visual/pad token -> add 0, 1 = active; nullptr = all active)
//    Updates d_hc_streams [T, 4, H] in-place!
void launch_hy4_engram_gate_add(float* d_hc_streams,
                                const float* d_keys, const float* d_val,
                                const float* d_norm_key, const float* d_norm_query,
                                const float* d_pre_gamma, const float* d_hc_scales,
                                const uint8_t* d_ple_mask,
                                int T, int H, int hc_mult, float eps, hipStream_t stream);

// 9. Exact Interleaved 3D MRoPE on trailing `rope_dim=64` channels of [T, n_heads, head_dim] in-place!
//    mrope_section = [12, 10, 10] (pairs j%3==1 && j<30 -> H, j%3==2 && j<30 -> W, else T).
//    - If d_pos3 != nullptr: reads [3, T] int32 positions (multimodal prefill!).
//    - Else if d_pos_ptr != nullptr: reads scalar *d_pos_ptr + t (Static HIP Graph text decode!).
//    - Else: uses start_pos + t (standard text prefill!).
void launch_hy4_mrope_interleaved(float* d_x, int T, int n_heads, int head_dim, int rope_dim,
                                  float rope_theta, int start_pos,
                                  const int32_t* d_pos3, const int32_t* d_pos_ptr,
                                  hipStream_t stream);

// 10. Write (c_kv [T, 512], k_rot [T, 64]) into Hy4LatentKVCache (SWA ring or DSA dynamic)
//     Note: For SWA prefill T > 1 where ring wrap could overwrite keys needed by earlier queries in the
//     same chunk, caller either runs chunk_size <= 512 or passes d_chunk_ckv_fp8/scale? Even simpler:
//     for SWA prefill T > 1, we write chunk to ring AFTER attention (or use separate chunk buffer when T > 1)!
//     When d_stage_ckv_bf16 != nullptr (SWA prefill T>1), writes ONLY to stage buffer; call commit after attn!
void launch_hy4_kv_latent_write(const float* d_ckv, const float* d_krot,
                                Hy4LatentKVCache& cache,
                                int T, int start_pos, const int32_t* d_pos_ptr,
                                hipStream_t stream);

// 10b. Fused MLA Prep Kernels (cuts 168 launches/tok + 84 intermediate buffers/tok!):
//      - split_q_mrope: q_full [T, H_loc, 256] -> q_nope [T, H_loc, 192] + MRoPE(q_rot [T, H_loc, 64])
//      - kv_norm_mrope_write: kv_raw [T, 576] -> RMSNorm(ckv, kv_a_norm) + MRoPE(krot) -> write KV cache!
void launch_hy4_split_q_mrope(const float* d_q_full, float* d_q_nope, float* d_q_rot,
                              int T, int local_h, int nope_dim, int rope_dim,
                              float rope_theta, int start_pos,
                              const int32_t* d_pos3, const int32_t* d_pos_ptr,
                              hipStream_t stream);

void launch_hy4_kv_norm_mrope_write(const float* d_kv_raw, const float* d_kv_a_norm,
                                    Hy4LatentKVCache& cache,
                                    int T, int start_pos,
                                    const int32_t* d_pos3, const int32_t* d_pos_ptr,
                                    float rope_theta, float rms_eps,
                                    hipStream_t stream, int rope_delta = 0);

// 11b. O(1) Compressed Indexer Tail Rollback (restores d_tail_keys/d_tail_pos3 from 16-slot ring after DFly verify!)
void launch_hy4_indexer_restore_tail(Hy4IndexerKCache& cache, int new_pos, hipStream_t stream);

// 11. Compressed Lightning Indexer Pooler (index_kpool = 4, exact FP32 gated softmax pooling):
//     Consumes d_tok_keys [T, 128] (already token_key_norm'd, pre-RoPE) at positions start_pos..start_pos+T-1,
//     maintains 0..3-token tail in cache.d_tail_keys / cache.d_tail_pos3,
//     for every completed 4-token group pools with (W_v, W_g, intra_group_ape, key_norm) in FP32,
//     applies Interleaved MRoPE (theta=1e7) at the group's first token's 3D position,
//     and stores BF16 result into cache.d_k_groups[g]!
void launch_hy4_indexer_pool_and_store(const float* d_tok_keys,
                                       const float* d_w_val,      // [128, 128] FP32
                                       const float* d_w_gate,     // [128, 128] FP32
                                       const float* d_pos_bias,   // [4, 128]   FP32
                                       const float* d_key_norm,   // [128]      FP32
                                       Hy4IndexerKCache& cache,
                                       int T, int start_pos,
                                       const int32_t* d_pos3, const int32_t* d_pos_ptr,
                                       float rope_theta, float rms_eps,
                                       hipStream_t stream,
                                       int rope_delta = 0);

// 12. Compressed Lightning Indexer Scoring + Top-K Group Selection -> Physical Token Indices [T, 2048]:
//     d_q_ix: [T, 16, 128] (already Interleaved MRoPE'd!), d_head_w: [T, 16] (raw head_weight_projection output)
//     d_scores_scratch: [T, max_groups_stride] FP32
//     Writes d_topk_tokens [T, index_topk] int32 (-1 for invalid/padding slots):
//       - top (index_topk/4 - 1 = 511) strictly earlier groups g < own_group expanded to 4 tokens each
//       - plus all causal tokens in own_group (4*own_group .. q_pos) unconditionally!
void launch_hy4_indexer_score_and_select(const float* d_q_ix,
                                         const float* d_head_w,
                                         const Hy4IndexerKCache& cache,
                                         float* d_scores_scratch,
                                         int32_t* d_topk_tokens,
                                         int T, int start_pos, const int32_t* d_pos_ptr,
                                         int n_heads, int head_dim, int index_topk,
                                         int max_groups_stride,
                                         hipStream_t stream);

// 13. Batched Per-Head MLA Absorption & Expansion Projections (BF16 or ROQ-FP8M SoA):
//     Absorb: q_nope [T, H_loc, 192] x W_UK [H_loc, 192, 512] -> q_abs [T, H_loc, 512]
//             (q_abs[t, h, r] = sum_d q_nope[t, h, d] * W_UK[h, d, r])
//     Expand: o_lat  [T, H_loc, 512] x W_UV [H_loc, 256, 512] -> o_out [T, H_loc, 256]
//             (o_out[t, h, v] = sum_r o_lat[t, h, r] * W_UV[h, v, r])
//             with optional fused elementwise sigmoid output gate: o_out *= sigmoid(d_gate)!
void launch_hy4_mla_absorb_q(const float* d_q_nope,
                             const void* d_w_uk, Codec w_codec,
                             float* d_q_abs,
                             int T, int local_heads, int nope_dim, int kv_lora_rank,
                             hipStream_t stream);

void launch_hy4_mla_expand_o_gated(const float* d_o_lat,
                                   const void* d_w_uv, Codec w_codec,
                                   const float* d_gate, // [T, local_heads * v_dim] (optional)
                                   float* d_o_out,      // [T, local_heads * v_dim]
                                   int T, int local_heads, int v_dim, int kv_lora_rank,
                                   hipStream_t stream);

// 14. Absorbed Gated MLA Attention (BOTH SWA-512 AND DSA-2048, with Learnable Sinks!):
//     d_q_abs:  [T, local_h, 512] FP32
//     d_q_rot:  [T, local_h, 64]  FP32 (already MRoPE'd)
//     d_sinks:  [local_h]         FP32
//     d_topk_tokens: nullptr for SWA (attends to max(0, q_pos-511)..q_pos),
//                    [T, index_topk] int32 for DSA (attends to recalled physical indices!)
//     d_split_scratch: [local_h, split_k, 514] FP32 for T==1 Split-K decode (nullptr allowed for T>1)
//     Out: d_o_lat [T, local_h, 512] FP32!
void launch_hy4_mla_absorbed_attn(const float* d_q_abs,
                                  const float* d_q_rot,
                                  const float* d_sinks,
                                  const Hy4LatentKVCache& cache,
                                  const int32_t* d_topk_tokens,
                                  int index_topk,
                                  float* d_o_lat,
                                  float* d_split_scratch,
                                  int T, int start_pos, const int32_t* d_pos_ptr,
                                  int local_h, int kv_lora_rank, int rope_dim,
                                  int sliding_window, float softmax_scale,
                                  hipStream_t stream,
                                  bool explicit_topk = false);

// 15. LatentMoE Router (FP32 exact): sigmoid + e_score_correction_bias -> global top-16 -> norm * 3.998
void launch_hy4_router_topk16(const float* d_x, const void* d_w_gate, Codec w_codec,
                              const float* d_bias, float* d_scores_scratch,
                              int32_t* d_topk_ids, float* d_topk_weights,
                              int T, int H, int n_experts, int topk,
                              float route_scale, hipStream_t stream);

// 16. Dense SwiGLU (Layer 0 & Shared Expert, NO clamp) and Clamped SwiGLU (Routed Experts, limit=10.0)
void launch_hy4_swiglu(const float* d_gate, const float* d_up, float* d_out,
                       int64_t n, hipStream_t stream);
void launch_hy4_swiglu_clamp_upper(const float* d_gate_up, float* d_out,
                                   int rows, int inter_size, float limit, hipStream_t stream);

// 17. BF16 Reference LatentMoE Forward (active-expert staged or contiguous [n_local, ...]):
//     For each token t and k in 0..topk-1 where expert_id in [expert_start, expert_start + n_local):
//       gate_up = W_gate_up[local_e] @ x_lat[t]  ([3072] = [gate 1536, up 1536])
//       mid     = silu(min(gate, 10.0)) * clamp(up, -10.0, 10.0)
//       out[t] += weight[t, k] * (W_down[local_e] @ mid)
void launch_hy4_bf16_moe_forward(const float* d_x_lat,          // [T, H_lat=1536]
                                 const int32_t* d_topk_ids,     // [T, topk] (already remapped to 0..n_local-1 or -1)
                                 const float* d_topk_weights,   // [T, topk]
                                 const uint16_t* d_w_gate_up,   // [n_staged, 2*I, H_lat] BF16
                                 const uint16_t* d_w_down,      // [n_staged, H_lat, I]   BF16
                                 float* d_out_lat,              // [T, H_lat]
                                 float* d_mid_scratch,          // [T * topk, I]
                                 int T, int topk, int H_lat, int I,
                                 float swiglu_limit, hipStream_t stream);

// 18. Utility BF16 / FP32 linear & vector add
void launch_hy4_vec_add_inplace(float* d_dst, const float* d_src, int64_t n, hipStream_t stream);
void launch_hy4_split_q_nope_rot(const float* d_q_full, float* d_q_nope, float* d_q_rot,
                                 int T, int local_h, int nope_dim, int rope_dim, hipStream_t stream);
void launch_hy4_split_kv_pass_rot(const float* d_kv_raw, float* d_kv_pass, float* d_k_rot,
                                  int T, int kv_lora_rank, int rope_dim, hipStream_t stream);

// 19. Hy4.1 27-Layer ViT helpers:
//     - Bilinear position embedding interpolation skipping index 0 (CLS),
//       with exact scale_factor = ((h + 0.1)/pos_edge, (w + 0.1)/pos_edge), align_corners=False
//     - Append learned `vit.perceive.image_newline [out_H]` at the end of every merged row
void launch_hy4_vit_pos_embed_add(float* d_hidden, const float* d_pos_table,
                                  int T_grid, int grid_h, int grid_w,
                                  int pos_edge, int hidden_size, hipStream_t stream);

void launch_hy4_vit_append_newline(const float* d_merged, const float* d_newline,
                                   float* d_out, int T_grid, int mh, int mw,
                                   int out_hidden_size, hipStream_t stream);

// ============================================================================
// 20. DFly2.1 Native Block-Parallel Speculative Drafting Kernels (SCR=0B, SPILL=0)
// ============================================================================

// 20a. mtp_fusion (`fuse012`) step 1: cat(RMSNorm(anchor_emb, enorm), RMSNorm(target_h, hnorm)) -> [6144]
void launch_hy4_dfly_fuse012_cat(const float* d_anchor_emb, const float* d_target_h,
                                 const float* d_enorm_w, const float* d_hnorm_w,
                                 float* d_cat6144, int H, float rms_eps, hipStream_t stream);

// 20b. mtp_fusion (`fuse012`) step 2: blocks[0] += gate*fused; blocks[1] += gate1*fused; blocks[2] += gate2*fused
void launch_hy4_dfly_fuse012_add(float* d_blocks, const float* d_fused,
                                 const float* d_gate, const float* d_gate1, const float* d_gate2,
                                 int query_width, int H, hipStream_t stream);

// 20c. Pack external sparse top-k for DFly2.1 layers:
//      out[l, j, :] = [valid entries of state_topk[l] (< anchor_pos), anchor_pos..anchor_pos+j, -1...]
void launch_hy4_dfly_build_topk(const int32_t* const* d_state_topk_arr, // host ptrs copied by value via 5-ptr overload
                                int32_t* const* d_out_topk_arr,
                                int num_layers, int query_width,
                                int target_topk, int draft_topk_stride,
                                int anchor_pos, const int32_t* d_pos_ptr,
                                hipStream_t stream);

// 20d. Single-stream residual add with optional post-RMSNorm: hidden[t] += post_norm(sub_out[t])
void launch_hy4_dfly_res_add_norm(float* d_hidden, const float* d_sub_out,
                                  const float* d_post_norm_w, int T, int H,
                                  float rms_eps, hipStream_t stream);

// 20e. LogitCorrection input prep: cat(RMSNorm(h_slot, hidden_norm), RMSNorm(prev_emb, embed_norm)) -> [6144]
//      (Order matches official SGLang/vLLM: HIDDEN FIRST, EMBED SECOND!)
void launch_hy4_dfly_lc_cat(const float* d_h_slot, const float* d_prev_emb,
                            const float* d_hidden_norm_w, const float* d_embed_norm_w,
                            float* d_cat6144, int H, float rms_eps, hipStream_t stream);

// 20f. Fused Rank-128 Logit Correction + Local Vocab-Shard Argmax:
//      corr[v] = base_logits[v] + dot(out_proj[v, 0..rank-1], low * slot_scale)
//      Finds exact local (max_val, max_idx) over [0..V_local-1] in 2 stages without writing corr to VRAM!
void launch_hy4_dfly_lc_add_argmax(const float* d_base_logits,
                                   const void* d_out_proj, Codec out_codec,
                                   const float* d_low, float slot_scale,
                                   int V_local, int rank,
                                   float* d_blk_vals, int32_t* d_blk_idx,
                                   float* d_out_val, int32_t* d_out_idx,
                                   hipStream_t stream);

// 20g. Confidence Head acceptance probability: sigmoid(dot(w, cat(h_slot, low * slot_scale)) + bias)
void launch_hy4_dfly_conf_score(const float* d_h_slot, const float* d_low, float slot_scale,
                                const float* d_conf_w, const float* d_conf_b,
                                float* d_out_prob, int H, int rank, hipStream_t stream);

// ============================================================================
// 21. Batched Decode & Batched DFly2.1 Speculative Kernels (B = 1..16, T = B*V <= 64)
//     100% AMD RDNA 4 (gfx1201) Native Wave32 / WMMA (SCR=0B, SPILL=0)
// ============================================================================

void launch_hy4_split_q_mrope_batch(const float* d_q_full, float* d_q_nope, float* d_q_rot,
                                    int B, int V, int local_h, int nope_dim, int rope_dim,
                                    float rope_theta, const int32_t* d_seq_rope_pos,
                                    hipStream_t stream);

void launch_hy4_mrope_interleaved_batch(float* d_x, int B, int V, int n_heads,
                                        int head_dim, int rope_dim, float rope_theta,
                                        const int32_t* d_seq_rope_pos, hipStream_t stream);

void launch_hy4_kv_norm_mrope_write_batch(const float* d_kv_raw, const float* d_kv_a_norm,
                                          uint8_t* const* d_ckv_fp8_ptrs,
                                          uint8_t* const* d_ckv_sc_ptrs,
                                          uint16_t* const* d_ckv_bf16_ptrs,
                                          uint16_t* const* d_krot_ptrs,
                                          const int32_t* d_seq_kv_cap,
                                          const int32_t* d_seq_kv_pos,
                                          const int32_t* d_seq_rope_pos,
                                          int B, int V, bool is_ring, bool use_fp8,
                                          int kv_lora_rank, int rope_dim,
                                          float rope_theta, float rms_eps,
                                          hipStream_t stream);

void launch_hy4_indexer_pool_and_store_batch(const float* d_tok_keys,
                                             const float* d_w_val,
                                             const float* d_w_gate,
                                             const float* d_pos_bias,
                                             const float* d_key_norm,
                                             uint16_t* const* d_k_groups_ptrs,
                                             float* const* d_tail_keys_ptrs,
                                             int32_t* const* d_tail_pos3_ptrs,
                                             float* const* d_recent_keys_ptrs,
                                             int32_t* const* d_recent_pos3_ptrs,
                                             const int32_t* d_cap_groups,
                                             const int32_t* d_seq_kv_pos,
                                             const int32_t* d_seq_rope_pos,
                                             int B, int V,
                                             float rope_theta, float rms_eps,
                                             hipStream_t stream);

void launch_hy4_indexer_restore_tail_batch(float* const* d_recent_keys_ptrs,
                                           int32_t* const* d_recent_pos3_ptrs,
                                           float* const* d_tail_keys_ptrs,
                                           int32_t* const* d_tail_pos3_ptrs,
                                           const int32_t* d_new_pos,
                                           int B, int num_dsa, hipStream_t stream);

void launch_hy4_indexer_score_and_select_batch(const float* d_q_ix,
                                               const float* d_head_w,
                                               const uint16_t* const* d_k_groups_ptrs,
                                               float* d_scores_scratch,
                                               int32_t* d_topk_tokens,
                                               const int32_t* d_seq_kv_pos,
                                               int B, int V, int max_groups_to_score,
                                               int n_heads, int head_dim, int index_topk,
                                               int max_groups_stride, hipStream_t stream);

void launch_hy4_mla_absorbed_attn_batch(const float* d_q_abs,
                                        const float* d_q_rot,
                                        const float* d_sinks,
                                        const uint8_t* const* d_ckv_fp8_ptrs,
                                        const uint8_t* const* d_ckv_sc_ptrs,
                                        const uint16_t* const* d_ckv_bf16_ptrs,
                                        const uint16_t* const* d_krot_ptrs,
                                        const int32_t* d_seq_kv_cap,
                                        const int32_t* d_seq_kv_pos,
                                        const int32_t* d_topk_tokens,
                                        int index_topk,
                                        float* d_o_lat,
                                        float* d_split_scratch,
                                        int B, int V, bool is_ring, bool use_fp8,
                                        int local_h, int kv_lora_rank, int rope_dim,
                                        int sliding_window, float softmax_scale,
                                        int max_q_pos, hipStream_t stream,
                                        bool explicit_topk = false);

void launch_hy4_dfly_fuse012_cat_batch(const float* d_dfly_hidden,
                                       const float* const* d_target_h_ptrs,
                                       const float* d_enorm_w, const float* d_hnorm_w,
                                       float* d_cat6144, int B, int query_width,
                                       int H, float rms_eps, hipStream_t stream);

void launch_hy4_dfly_fuse012_add_batch(float* d_dfly_hidden, const float* d_fused,
                                       const float* d_gate, const float* d_gate1, const float* d_gate2,
                                       int B, int query_width, int H, hipStream_t stream);

void launch_hy4_dfly_build_topk_batch(const int32_t* const* d_state_topk_ptrs,
                                      int32_t* d_out_topk_all,
                                      const int32_t* d_seq_kv_pos,
                                      int B, int num_layers, int query_width,
                                      int target_topk, int draft_topk_stride,
                                      hipStream_t stream);

void launch_hy4_dfly_lc_cat_batch(const float* d_dfly_hidden, const float* d_prev_emb,
                                  const float* d_hidden_norm_w, const float* d_embed_norm_w,
                                  float* d_cat6144, int B, int query_width, int step,
                                  int H, float rms_eps, hipStream_t stream);

void launch_hy4_dfly_lc_add_argmax_batch(const float* d_base_logits,
                                         const void* d_out_proj, Codec out_codec,
                                         const float* d_low, float slot_scale,
                                         int B, int query_width, int step,
                                         int V_local, int rank,
                                         float* d_blk_vals, int32_t* d_blk_idx,
                                         float* d_out_val, int32_t* d_out_idx,
                                         hipStream_t stream);

} // namespace roq
