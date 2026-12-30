// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace roq {

// Exact Qwen4-35B-A3B architectural parameters (verified from official config.json & modeling_qwen4_exp.py)
struct Qwen4Config {
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int vocab_size = 248320;
    int bos_token_id = 248044;
    int eos_token_id = 248044;
    float rms_norm_eps = 1e-6f;

    // Hyper-Connections (Gated Residual)
    int hc_count = 4;
    int hc_lowrank = 256;
    int hc_hidden_size() const { return hc_count * hidden_size; } // 8192

    // Hybrid layer schedule: 3x linear_attention + 1x full_attention, repeated 10x
    int full_attention_interval = 4;
    bool is_full_attention(int layer) const { return ((layer + 1) % full_attention_interval) == 0; }

    // Gated DeltaNet (30 linear_attention layers)
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;

    // Qwen Sparse Attention (10 full_attention layers)
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f;  // rotary_dim = 64
    int rotary_dim() const { return static_cast<int>(head_dim * partial_rotary_factor); }
    double rope_theta = 10000000.0;
    int max_position_embeddings = 1048576;

    // QSA Indexer
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;
    int indexer_budget = 2048;
    int indexer_block_topk() const { return indexer_budget / indexer_compress_ratio; } // 512

    // MoE
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;

    // PLE (Per-Layer N-gram Embedding)
    int ple_layer_id = 2; // 1-indexed in config -> layer_idx == 1!
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; } // 16
    int head_dim_per_ngram() const { return ple_embed_dim / ngram_heads(); } // 128
    int64_t ngram_vocab_size_base = 10000000;
    int make_ngram_vocab_size_divisible_by = 512;
    int split_ngram_parts = 128;
    uint64_t ple_seed = 42;

    // MTP
    int mtp_num_hidden_layers = 1;

    // Precomputed PLE prime sizes, offsets, and layer multipliers
    std::vector<int64_t> ple_head_vocab_sizes;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_layer_multipliers;
    int64_t ple_total_vocab_size = 0;
    int64_t ple_padded_vocab_size = 0;

    void init_ple_tables();
    // Exact Qwen4 SplitMix64 n-gram hashing matching modeling_qwen4_exp.py bit-for-bit
    void compute_ple_ngram_ids(const int32_t* token_ids, int seq_len,
                               const int32_t* prev_context, // [ngram_size - 1]
                               int64_t* out_ngram_ids) const; // [seq_len, 16]

    static Qwen4Config from_json_file(const std::string& path);
};

} // namespace roq
