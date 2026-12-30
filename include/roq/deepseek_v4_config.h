// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace roq {

struct DeepSeekV4Config {
    // Core dimensions (defaults match deepseek-ai/DeepSeek-V4.1-Flash-1214)
    std::string model_name = "DeepSeek-V4.1-Flash-1214";
    int vocab_size = 129280;
    int hidden_size = 5120;
    int moe_intermediate_size = 2304;
    int num_hidden_layers = 40;
    int num_attention_heads = 64;
    int num_key_value_heads = 1;
    int head_dim = 512;
    int qk_rope_head_dim = 64;
    int q_lora_rank = 1280;
    int o_lora_rank = 1024;
    int o_groups = 8;
    float swiglu_limit = 10.0f;
    float rms_norm_eps = 1e-20f;
    int max_position_embeddings = 1048576;

    // RoPE + YaRN (compressed layers use compress_rope_theta + YaRN; SWA-only layers use rope_theta, no YaRN)
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 16.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    int   original_max_position_embeddings = 65536;

    // MoE
    int   n_routed_experts = 384;
    int   n_shared_experts = 1;
    int   num_experts_per_tok = 6;
    std::string scoring_func = "sqrtsoftplus"; // "sqrtsoftplus" | "sigmoid" | "softmax"
    float gate_temp = 1.0f;
    bool  norm_topk_prob = true;
    float routed_scaling_factor = 1.5f;

    // Compressed Sparse Attention 2 (CSA2)
    int sliding_window = 128;
    std::vector<int> compress_ratios;        // length >= num_hidden_layers (40 + 3 MTP)
    std::vector<int> kv_source_layer_ids;    // e.g. {2, 8, 14, 20}
    std::vector<int> index_source_layer_ids; // e.g. {2, 8, 14, 20, 24, 28, 32, 36}
    int index_n_heads = 32;
    int index_head_dim = 128;
    int index_topk = 512;
    int candidate_source_layer_id = 20;
    int candidate_topk_blocks = 2048;
    int candidate_block_size = 8;

    // Manifold-Constrained Hyper-Connections (mHC)
    int   hc_mult = 4;
    int   hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;

    // Engram N-Gram Residual Tables
    std::vector<int>     engram_layer_ids;       // e.g. {1, 14}
    std::vector<int64_t> engram_num_embeddings;  // e.g. {384006168, 384016682}
    int engram_max_ngram_size = 4;
    int engram_vocab_size = 16000000;
    int engram_n_heads = 8;
    int engram_head_dim = 256;
    int engram_pad_token_id = 2;
    int engram_compressed_vocab_size = 99092;

    // DSpark / MTP Draft Head
    int num_nextn_predict_layers = 3;
    int dspark_block_size = 5;
    int dspark_noise_token_id = 128799;
    std::vector<int> dspark_target_layer_ids; // e.g. {37, 38, 39}
    int dspark_markov_rank = 256;
    int dspark_n_routed_experts = 128;
    int dspark_num_experts_per_tok = 3;

    // Special token IDs
    int32_t bos_token_id = 0;
    int32_t eos_token_id = 1;
    int32_t pad_token_id = 2;
    int32_t image_token_id = 129264;

    // Helpers
    int compress_ratio(int layer_id) const {
        if (layer_id >= 0 && layer_id < static_cast<int>(compress_ratios.size()))
            return compress_ratios[layer_id];
        return 0;
    }
    bool is_kv_source(int layer_id) const;
    bool is_index_source(int layer_id) const;
    int  kv_source_slot(int layer_id) const;       // 0..kv_source_layer_ids.size()-1 if source, else -1
    int  active_kv_source_slot(int layer_id) const; // most recent kv_source <= layer_id, else -1
    int  engram_slot(int layer_id) const;           // 0..engram_layer_ids.size()-1 if engram layer, else -1
    int  engram_n_hash_cols() const { return (engram_max_ngram_size - 1) * engram_n_heads; } // 24
    int  hc_mix_dim() const { return (2 + hc_mult) * hc_mult; } // 24

    static DeepSeekV4Config defaults_v41_flash();
    static DeepSeekV4Config from_config_json(const std::string& path);
    static DeepSeekV4Config from_json_string(const std::string& json_str);
};

} // namespace roq
