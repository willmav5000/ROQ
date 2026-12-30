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
// DeepSeek-V4.1-Flash (CSA2 + mHC + Engram + 384E SwiGLU-Clamp MoE)
// 100% AMD RDNA 4 (gfx1201) Native Wave32 HIP Kernels
// ============================================================================

// Compact FP8 (E4M3) + UE8M0 (per-32) sliding-window KV ring buffer (128 slots x 512 dims)
// Bytes/slot = 512 + 16 = 528 bytes (~67.5 KB per layer, ~2.7 MB across all 40 layers!)
struct Dsv4WindowKVCache {
    uint8_t* d_fp8   = nullptr; // [window_size, head_dim] E4M3FN
    uint8_t* d_scale = nullptr; // [window_size, head_dim / 32] UE8M0
    int      window_size = 128;
    int      head_dim    = 512;
};

// Compact FP4 (E2M1 packed) + FP8-E4M3 (per-16) compressed KV cache (owned by kv_source layers {2,8,14,20})
// Matches official DeepSeek-V4.1 `fp4_act_quant(latent, 16, scale_dtype=e4m3fn)` bit-for-bit!
// Bytes/slot = 256 + 32 = 288 bytes -> at 1M ctx across 4 sources (3x512K + 1x1M = 2.5M slots) = 0.72 GB!
struct Dsv4CompressKVCache {
    uint8_t* d_fp4   = nullptr; // [capacity, head_dim / 2] E2M1x2
    uint8_t* d_scale = nullptr; // [capacity, head_dim / 16] E4M3FN
    int      capacity = 0;
    int      head_dim = 512;
    int      compress_ratio = 1;
    // Stateful ratio-2 compressor tail buffer (1 incomplete token waiting for pair completion)
    float*   d_kv_state    = nullptr; // [compress_ratio, head_dim] FP32
    float*   d_score_state = nullptr; // [compress_ratio, head_dim] FP32
};

// Compact FP4 (E2M1 packed) + UE8M0 (per-32) indexer K cache (owned by kv_source layers {2,8,14,20})
// Matches official `fp4_act_quant(k, 32, scale_dtype=e8m0)` bit-for-bit!
// Bytes/slot = 64 + 4 = 68 bytes -> at 1M ctx across 4 sources = 0.17 GB!
struct Dsv4IndexerKCache {
    uint8_t* d_fp4   = nullptr; // [capacity, index_head_dim / 2] E2M1x2
    uint8_t* d_scale = nullptr; // [capacity, index_head_dim / 32] UE8M0
    int      capacity = 0;
    int      head_dim = 128;
};

// 1. Token embedding lookup -> replicate across hc_mult streams [T, hc_mult, H]
//    and initialize identity pre_mix [T, hc_mult] = [1, 0, 0, 0]
void launch_dsv4_embed_repeat_hc(const void* d_embed_w, Codec embed_codec, uint32_t embed_seed,
                                 const int32_t* d_tokens, float* d_hc_streams, float* d_pre_mix,
                                 int T, int H, int hc_mult, hipStream_t stream);

// 2. Standard RMSNorm (non-centered, eps=1e-20): y = x * rsqrt(mean(x^2) + eps) * w
void launch_dsv4_rmsnorm(const float* d_x, const float* d_w, float* d_out,
                         int T, int D, float eps, hipStream_t stream);

// 3. mHC mixes projection + exact 20-iter Sinkhorn:
//    x_flat: [T, hc_mult * H], hc_fn: [mix_hc, hc_mult * H] (FP32),
//    hc_scale: [3] (FP32), hc_base: [mix_hc] (FP32)
//    -> out_pre [T, hc_mult], out_post [T, hc_mult], out_comb [T, hc_mult, hc_mult]
void launch_dsv4_hc_mixes_sinkhorn(const float* d_x_streams, const float* d_hc_fn,
                                   const float* d_hc_scale, const float* d_hc_base,
                                   float* d_pre, float* d_post, float* d_comb,
                                   int T, int H, int hc_mult, int sinkhorn_iters,
                                   float norm_eps, float hc_eps, hipStream_t stream);

// 4. mHC Pre collapse (+ optional fused RMSNorm):
//    If d_norm_w != nullptr: out[t, d] = rmsnorm(sum_j pre[t, j] * x[t, j, d]) * d_norm_w[d]
//    Else:                   out[t, d] = sum_j pre[t, j] * x[t, j, d]
void launch_dsv4_hc_pre(const float* d_x_streams, const float* d_pre,
                        const float* d_norm_w, float* d_out,
                        int T, int H, int hc_mult, float norm_eps, hipStream_t stream);

// 5. mHC Post expand + Sinkhorn residual mix:
//    out[t, j, d] = post[t, j] * sub[t, d] + sum_k comb[t, k, j] * res[t, k, d]
void launch_dsv4_hc_post(const float* d_sub, const float* d_res_streams,
                         const float* d_post, const float* d_comb,
                         float* d_out_streams,
                         int T, int H, int hc_mult, hipStream_t stream);

// 6. Engram gated residual addition into 4 HC streams:
//    kv: [T, (hc_mult + 1) * H] -> key [T, hc_mult, H], value [T, H]
//    q_weight, k_weight: [hc_mult, H] FP32
//    Updates d_x_streams [T, hc_mult, H] in-place.
void launch_dsv4_engram_gate_add(float* d_x_streams, const float* d_kv,
                                 const float* d_q_weight, const float* d_k_weight,
                                 int T, int H, int hc_mult, float norm_eps, hipStream_t stream);

// 7. Partial RoPE (last rope_dim=64 dims, adjacent complex pairs), forward or inverse.
//    d_cos, d_sin: [max_seq, rope_dim/2] FP32
//    d_x: [T, n_heads, head_dim] FP32 (in-place)
//    Positions: pos_t = start_pos + t * pos_stride
void launch_dsv4_rope_partial(float* d_x, const float* d_cos, const float* d_sin,
                              int T, int n_heads, int head_dim, int rope_dim,
                              int start_pos, int pos_stride, bool inverse, hipStream_t stream,
                              const int32_t* d_pos_ptr = nullptr, int pos_div = 1);

// 8. Pack FP32 [T, D] -> FP8 E4M3 + UE8M0 (per-32)
//    When d_chunk_fp8 == nullptr (decode T==1): writes directly to sliding-window ring buffer.
//    When d_chunk_fp8 != nullptr (prefill T>1): writes ONLY to d_chunk_fp8/scale (preserving existing ring buffer
//    for causal attention!), then call launch_dsv4_window_kv_commit AFTER attention to update the ring buffer!
void launch_dsv4_window_kv_pack(const float* d_kv_in,
                                Dsv4WindowKVCache& win_cache,
                                uint8_t* d_chunk_fp8, uint8_t* d_chunk_scale,
                                int T, int start_pos, hipStream_t stream,
                                const int32_t* d_pos_ptr = nullptr);
void launch_dsv4_window_kv_commit(const uint8_t* d_chunk_fp8, const uint8_t* d_chunk_scale,
                                  Dsv4WindowKVCache& win_cache,
                                  int T, int start_pos, hipStream_t stream);

// 9. Ratio-2 stateful softmax-gated compressor pooling:
//    d_kv_raw: [T, 512], d_score_raw: [T, 512], d_norm_w: [512]
//    Updates kv_state/score_state and writes n_new completed pre-RoPE normalized latents to d_latent_out [n_new, 512].
//    n_new = (start_pos + T) / 2 - start_pos / 2.
void launch_dsv4_compressor_ratio2(const float* d_kv_raw, const float* d_score_raw,
                                   const float* d_norm_w,
                                   float* d_kv_state, float* d_score_state,
                                   float* d_latent_out,
                                   int T, int start_pos, int head_dim, float norm_eps,
                                   hipStream_t stream,
                                   const int32_t* d_pos_ptr = nullptr, int graph_parity = -1);

// 10. Pack compressed latents [n_new, 512] (already RoPE'd!) -> FP4 E2M1 + E4M3 (per-16) into compress_kv_cache
void launch_dsv4_compress_kv_pack(const float* d_latent_roped,
                                  Dsv4CompressKVCache& comp_cache,
                                  int n_new, int start_comp_idx, hipStream_t stream,
                                  const int32_t* d_pos_ptr = nullptr, int ratio = 1);

// 11. Pack indexer keys [n_new, 128] (already RoPE'd!) -> FP4 E2M1 + UE8M0 (per-32) into indexer_k_cache
void launch_dsv4_indexer_k_pack(const float* d_k_roped,
                                Dsv4IndexerKCache& ix_cache,
                                int n_new, int start_comp_idx, hipStream_t stream,
                                const int32_t* d_pos_ptr = nullptr, int ratio = 1);

// 12. In-place FP4 E2M1 + UE8M0 (per-32) quant-dequant on indexer Q [T, local_h, 128]
//     and FP8 E4M3 + UE8M0 (per-32) quant-dequant on attention output O [T, local_h * 512]
void launch_dsv4_fp4_act_quant_inplace(float* d_x, int rows, int D, hipStream_t stream);
void launch_dsv4_fp8_act_quant_inplace(float* d_x, int rows, int D, hipStream_t stream);

// 13. Indexer local scores:
//     score[t, c] = sum_{h=0..local_h-1} relu(dot(q[t, h], dequant_fp4(k_cache[c]))) * (w[t, h] * scale)
//     Output: d_scores [T, score_stride] FP32 (caller AllReduces across TP ranks!)
void launch_dsv4_indexer_scores(const float* d_q, const float* d_weights,
                                const Dsv4IndexerKCache& k_cache,
                                float* d_scores,
                                int T, int local_heads, int head_dim,
                                int compress_len, float weight_scale, hipStream_t stream,
                                int score_stride = 0, const int32_t* d_pos_ptr = nullptr, int ratio = 1);

// 14. Causal mask + Level-1 candidate block selection (at layer 20) + Level-2 masking + Top-K selection:
//     - Applies causal mask `c >= (start_pos + t + 1) / ratio` -> -inf
//     - If is_candidate_source: writes bool mask d_cand_mask [T, score_stride] (2048 blocks x 8, pins last block)
//     - If uses_candidates: masks d_scores where !d_cand_mask -> -inf
//     - Writes d_topk_idxs [T, index_topk] sorted ascending (-1 for invalid/unreachable)
void launch_dsv4_indexer_select(float* d_scores,
                                uint8_t* d_cand_mask,
                                int32_t* d_topk_idxs,
                                int T, int start_pos, int ratio, int compress_len,
                                int index_topk,
                                bool is_candidate_source, bool uses_candidates,
                                int candidate_topk_blocks, int candidate_block_size,
                                hipStream_t stream,
                                int score_stride = 0, const int32_t* d_pos_ptr = nullptr,
                                float* d_cand_blk_scratch = nullptr);

// 15. Unified CSA2 Sparse Attention (MQA: local_q_heads=32, 1 shared KV head, head_dim=512)
//     Attends over sliding window (<=128 FP8+UE8M0 slots) + top-k compressed KV (<=512 FP4+E4M3 slots)
//     with learnable attn_sink[local_q_heads] AND fused inverse RoPE on last rope_dim=64 dims!
void launch_dsv4_csa2_sparse_attn(const float* d_q,              // [T, local_h, 512] (already RoPE'd)
                                  const float* d_attn_sink,      // [local_h] FP32
                                  const Dsv4WindowKVCache& win_cache,
                                  const uint8_t* d_chunk_fp8,    // optional [T, 512] when T > 1
                                  const uint8_t* d_chunk_scale,  // optional [T, 16] when T > 1
                                  const Dsv4CompressKVCache* comp_cache, // nullptr if compress_ratio == 0
                                  const int32_t* d_topk_idxs,    // [T, topk_stride] (nullptr if compress_ratio == 0)
                                  int topk,
                                  const float* d_cos, const float* d_sin, // for fused inverse RoPE
                                  float* d_out,                  // [T, local_h, 512]
                                  int T, int start_pos, int local_h, int head_dim, int rope_dim,
                                  float softmax_scale, hipStream_t stream,
                                  int topk_stride = 0,
                                  const int32_t* d_pos_ptr = nullptr,
                                  float* d_split_scratch = nullptr);

// 16. Grouped LoRA output projection wo_a:
//     o: [T, n_local_groups, group_in] (4 x 4096)
//     wo_a: [n_local_groups, o_lora_rank, group_in] (4 x 1024 x 4096) in BF16, FP8-b32, or ROQ-FT
//     out: [T, n_local_groups * o_lora_rank] (4096)
void launch_dsv4_grouped_wo_a(const float* d_o,
                              const void* d_wo_a, const uint8_t* d_wo_a_scale, Codec codec,
                              uint32_t hadamard_seed, uint32_t flags,
                              float* d_out, float* d_x_rot_scratch,
                              int T, int n_local_groups, int o_lora_rank, int group_in,
                              hipStream_t stream);

// 17. Router Gate: sqrt(softplus(x @ W^T / temp)), biased top-k, unbiased normalized weights * route_scale
void launch_dsv4_router_gate(const float* d_x, const void* d_w, Codec w_codec,
                             const float* d_bias,
                             int32_t* d_topk_ids, float* d_topk_weights,
                             int T, int H, int n_experts, int topk,
                             float gate_temp, float route_scale,
                             int score_func_id, // 0=sqrtsoftplus, 1=sigmoid, 2=softmax
                             hipStream_t stream,
                             float* d_rt_scores_scratch = nullptr);

// 18. Clamped SwiGLU: out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit)
void launch_dsv4_swiglu_clamp(const float* d_gate, const float* d_up, float* d_out,
                              int64_t n, float limit, hipStream_t stream);

// 19. Native block-32x32 FP8 (E4M3 + UE8M0) matrix multiply:
//     Y[M, N] = X[M, K] @ dequant_fp8_b32(W[N, K], S[ceil(N/32), ceil(K/32)])^T
void launch_dsv4_fp8_b32_matmul(const float* d_x,
                                const uint8_t* d_w_fp8, const uint8_t* d_w_scale,
                                float* d_out, int M, int N, int K,
                                bool fp8_act_quant, hipStream_t stream);

// 20. Native 1x32 FP4 (E2M1x2 + UE8M0) single-expert or batched MoE forward with SwiGLU-Clamp (limit=10.0)
//     Supports direct pointer arrays (VRAM or Zero-Copy Pinned Host GTT) for 384 routed experts!
void launch_dsv4_fp4_b32_moe_forward(const float* d_x,           // [T, H]
                                     const int32_t* d_topk_ids,  // [T, K]
                                     const float* d_topk_weights,// [T, K]
                                     const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w1_s_ptrs,
                                     const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_w3_s_ptrs,
                                     const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_w2_s_ptrs,
                                     float* d_out,               // [T, H] (accumulates or overwrites)
                                     float* d_mid,               // [T, K, I] scratch
                                     int T, int K, int H, int I,
                                     int expert_start, int n_local_experts,
                                     float swiglu_limit, hipStream_t stream);

// 21. Utility BF16/FP32 linear & elementwise vector add
void launch_dsv4_bf16_linear(const float* d_x, const uint16_t* d_w, float* d_out,
                             int M, int N, int K, bool accumulate, hipStream_t stream);
void launch_dsv4_fp32_linear(const float* d_x, const float* d_w, float* d_out,
                             int M, int N, int K, bool accumulate, hipStream_t stream);
void launch_dsv4_vec_add_inplace(float* d_dst, const float* d_src, int64_t n, hipStream_t stream);

// Utility: precompute RoPE cos/sin table on host (matches model.py precompute_freqs_cis exactly)
void build_dsv4_rope_tables(int rope_dim, int max_seq_len, int original_seq_len,
                            float base_theta, float factor, float beta_fast, float beta_slow,
                            std::vector<float>& out_cos, std::vector<float>& out_sin);

} // namespace roq
