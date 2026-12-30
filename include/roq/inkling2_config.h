// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace roq {

// One execution visit in the 48-visit looped Inkling-2 schedule
struct Ink2VisitSpec {
    int  visit_idx          = 0;     // 0..47 (also KV cache & short-conv history slot)
    int  layer              = 0;     // physical layer 0..23
    int  pass               = 0;     // 0 = prelude/postlude, 1..3 = core loop pass
    bool gated              = false; // true on pass >= 2 (runs loop controllers!)
    bool is_global          = false; // true on physical layers 5, 11, 17, 23 (8 global visits)
    bool boundary           = false; // true when layer % n_layers_per_attn_res_block == 0
    int  blocks_in          = 0;     // number of completed AttnRes blocks entering attention
    int  mlp_sources_blocks = 0;     // number of completed AttnRes blocks entering MLP
};

struct Inkling2Config {
    std::string model_name = "Inkling-2-Mini";

    // Core text architecture
    int   hidden_size = 2304;
    int   num_hidden_layers = 24;
    int   vocab_size = 201024;
    int   unpadded_vocab_size = 200058;
    int   max_position_embeddings = 1048576; // 1M native context
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;

    // Attention (NoPE + 16D learned relative positional bias + sink + sigmoid output gate)
    int   num_attention_heads = 24;
    int   num_key_value_heads = 8;
    int   head_dim = 128;
    int   d_rel = 16;
    int   rel_extent = 1024;
    int   sliding_window_size = 1024;
    float qk_l2_clip_threshold = 22.627416997969522f; // 16 * sqrt(2)
    float rel_l2_clip_threshold = 8.0f;
    int   log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    bool  use_value_norm_no_gamma = true;
    int   sconv_kernel_size = 4;

    // Attention Residuals & Looped Core (48 total visits across 24 physical layers)
    int   n_layers_per_attn_res_block = 6;
    bool  attn_res_normalize_values = true;
    int   core_start = 6;
    int   core_end = 18;
    int   num_passes = 3;
    int   gate_rank = 64;
    bool  is_varloop = false;

    // 128E top-8 MoE with SiTU activation
    int   n_routed_experts = 128;
    int   num_experts_per_tok = 8;
    int   intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    bool  use_gate_bias = true;

    // Special token IDs
    int32_t eos_token_id = 200006; // <|content_model_end_sampling|>
    int32_t pad_token_id = 199999; // <|endoftext|>

    // Per-layer global flags (layers not in local_layer_ids: 5, 11, 17, 23)
    std::vector<bool> is_global_layer;
    std::vector<Ink2VisitSpec> visits;
    int num_global_visits = 0;
    int num_local_visits = 0;

    // Derived dimensions
    int q_dim() const { return num_attention_heads * head_dim; }          // 3072
    int kv_dim() const { return num_key_value_heads * head_dim; }         // 1024
    int rel_dim() const { return num_attention_heads * d_rel; }           // 384
    int qgrs_dim() const { return q_dim() * 2 + rel_dim() + num_attention_heads; } // 6552
    int dyn_conv_dim() const { return num_key_value_heads * sconv_kernel_size; }   // 32
    int core_layers() const { return core_end - core_start; }             // 12
    int num_visits() const { return static_cast<int>(visits.size()); }    // 48
    int num_attn_res_blocks() const { return num_hidden_layers / n_layers_per_attn_res_block; } // 4

    void build_schedule();

    static Inkling2Config from_config_json(const std::string& path);
    static Inkling2Config from_json_string(const std::string& json_str);
};

} // namespace roq
