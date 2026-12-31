// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/hip_utils.h"
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace roq {

// ============================================================================
// Model-Agnostic AMD RDNA 4 (gfx1201) Shared Sharding, Upload & Sampling Helpers
// Reused across ALL architecture plug-ins (Qwen4, Mistral-5, Inkling-2, Muse-Glimmer, DeepSeek-V4)
// ============================================================================

template <typename T>
inline T* upload_device_buf(const void* src, size_t bytes, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    T* d = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d, bytes));
    ROQ_HIP_CHECK(hipMemcpy(d, src, bytes, hipMemcpyHostToDevice));
    return d;
}

// Slice contiguous rows [row_start .. row_start + row_count) of a quantized ROQ 2D matrix directly in compressed bytes
std::vector<uint8_t> slice_roq_rows(const void* src_payload, int total_rows, int cols, Codec codec,
                                    int row_start, int row_count);

// Slice contiguous columns [col_start .. col_start + col_count) (multiples of 128) of a quantized ROQ 2D matrix
std::vector<uint8_t> slice_roq_cols(const void* src_payload, int rows, int total_cols, Codec codec,
                                    int col_start, int col_count);

// Slice EXPERT_MIXED [E, 2*inter, hidden] gate_up_proj along TP ranks (collapses to homogeneous codec when uniform!)
std::vector<uint8_t> slice_experts_gate_up(const void* src, int num_experts, int full_inter, int hidden,
                                           int rank, int tp_size, Codec& out_codec);

// Slice EXPERT_MIXED [E, hidden, inter] down_proj along columns for TP ranks
std::vector<uint8_t> slice_experts_down(const void* src, int num_experts, int hidden, int full_inter,
                                        int rank, int tp_size, Codec& out_codec);

// Standard greedy / top-p / temperature sampler over FP32 logits
int32_t sample_token_logits(const std::vector<float>& logits, float temperature, float top_p, std::mt19937& rng);

// Compact exact top-K/top-P probability distribution built from per-GPU Top-64 + exact (max, sumexp)!
// Enables Static HIP Graphs + 520 B D2H + 100% mathematically lossless stochastic MTP rejection sampling!
struct TopKDist {
    static constexpr int kPerShard = 64;
    static constexpr int kMaxCands = 128;
    int count = 0;
    int32_t ids[kMaxCands]{};
    float probs[kMaxCands]{};
};

void build_topk_dist_from_shards(int tp_size,
                                 const int vocab_starts[2],
                                 const float shard_max[2],
                                 const float shard_sumexp[2],
                                 const float shard_vals[2][64],
                                 const int32_t shard_idx[2][64],
                                 float temperature, float top_p,
                                 TopKDist& out, int top_k = 20);

int32_t sample_from_topk_dist(const TopKDist& dist, std::mt19937& rng);
float topk_dist_prob(const TopKDist& dist, int32_t tok);
int32_t sample_residual_topk_dist(const TopKDist& p, const TopKDist& q, std::mt19937& rng);

// Shared 1 KB per-GPU scratch for launch_roq_logits_topk_sumexp across all 5 ROQ architectures!
struct TopKScratchGPU {
    float*   d_blk_max  = nullptr; // [64]
    float*   d_blk_sum  = nullptr; // [64]
    float*   d_out_vals = nullptr; // [64]
    int32_t* d_out_idx  = nullptr; // [64]
    float*   d_out_max  = nullptr; // [1]
    float*   d_out_sum  = nullptr; // [1]
    float*   d_inv_temp = nullptr; // [1]

    void allocate(int dev) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        ROQ_HIP_CHECK(hipMalloc(&d_blk_max,  64 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_blk_sum,  64 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_out_vals, 64 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_out_idx,  64 * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_out_max,  sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_out_sum,  sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_inv_temp, sizeof(float)));
    }
    void free_all(int dev) {
        if (!d_blk_max) return;
        (void)hipSetDevice(dev);
        auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        ff(d_blk_max); ff(d_blk_sum); ff(d_out_vals); ff(d_out_idx);
        ff(d_out_max); ff(d_out_sum); ff(d_inv_temp);
    }
};

// ROQ v3 shared sensitivity / distillation helpers (model-agnostic across all IModelEngine plug-ins)
struct RolloutBundle;
struct DeviceMatrix;
struct DeviceCodebooks;
class IModelEngine;

// Select sequence indices covering up to max_resp_tokens response tokens
std::vector<size_t> select_rollout_probe_seqs(const RolloutBundle& bundle, int max_resp_tokens);

// Evaluate mean forward Top-64 KL on selected rollout sequences using any IModelEngine
double eval_rollout_kl_engine(IModelEngine& engine, const RolloutBundle& bundle,
                              const std::vector<size_t>& use_seqs,
                              int max_chunk, int max_ctx);

// Quantize a GPU BF16 DeviceMatrix to probe_codec on device `dev` (caller must hipFree returned d_ptr)
DeviceMatrix quantize_bf16_devmat_for_probe(const DeviceMatrix& orig, Codec probe_codec,
                                            uint32_t seed, const DeviceCodebooks& cb, int dev);

// TP-aware lm_head transpose backprop: computes d_dh_norm[T, H] = d_dz_raw[T, V] @ W_lm_aos[V, H] on GPU 0
// Works for both TP=1 and TP=2 (AoS full lm_head from .roq on GPU 0)!
void run_lm_head_bwd_full_aos(const float* d_dz_raw_gpu0, const void* d_lm_aos_gpu0,
                              Codec lm_codec, uint32_t lm_seed,
                              float* d_dh_norm_gpu0, int T, int V, int H);

// Turnkey --model-dir / --model <dir> auto-discovery for .roq, tokenizer, and optional drafter
void resolve_model_dir_args(std::string& model_path,
                            std::string& tok_path,
                            bool tok_explicit,
                            std::string& draft_from_dir,
                            std::string& vision_from_dir);

} // namespace roq
