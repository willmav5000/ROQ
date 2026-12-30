// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace roq {

enum class M5MixerKind : uint8_t {
    GDP = 0, // Gated Delta Product (M)
    DSA = 1, // NoPE DeepSeek Sparse Attention (*)
};

enum class M5FfnKind : uint8_t {
    NONE  = 0,
    DENSE = 1, // Dense squared-ReLU FFN (-)
    MOE   = 2, // 512E Latent Shortcut MoE (E)
};

struct M5BlockSpec {
    int         block_idx   = 0;
    int         mixer_sub   = 0; // sublayer index in SafeTensors ("layers.<mixer_sub>.*")
    int         ffn_sub     = 0; // sublayer index for FFN (== mixer_sub when fused *E / ME, or separate for M-)
    M5MixerKind mixer       = M5MixerKind::GDP;
    M5FfnKind   ffn         = M5FfnKind::NONE;
    int         gdp_idx     = -1; // 0..31 for GDP layers
    int         dsa_idx     = -1; // 0..7 for DSA layers
    bool        has_indexer = false;
    int         indexer_owner_dsa = -1; // dsa_idx owning the indexer when shared
};

struct Mistral5Config {
    // Core dims (defaults match NemoChonk-Nano-95B-A7B-Preview)
    std::string model_name = "NemoChonk-Nano-95B-A7B-Preview";
    int hidden_size = 3072;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;
    float clamp_scale = 16.0f; // squared_relu_tanh_clamp_scale
    bool unemb_logits_in_fp32 = true;

    // Wide residual (3-stream)
    int num_residuals = 3;
    float max_forget = 0.1f;

    // DSA (NoPE MQA + FP8 indexer)
    int n_heads = 16;
    int n_kv_heads = 1;
    int head_dim = 256;
    int ix_heads = 4;
    int ix_dim = 128;
    int ix_topk = 2048;
    float ix_norm_eps = 1e-6f;
    std::string dsa_sharing;

    // GDP (Gated Delta Product, Householder-3)
    int gdp_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_householder = 3;
    float gdp_decay_lb = -1e9f; // optional lower bound on log_g

    // FFN / 512E Latent Shortcut MoE
    int dense_inter = 12288;
    int num_experts = 512;
    int top_k = 10;
    int expert_latent_dim = 768;
    int expert_hidden_dim = 4096;
    int num_shared_experts = 1;
    float routed_scale = 3.16f;
    bool shortcut_moe = true;
    bool router_bias_on_logits = false; // false = NORMALIZED_SIGMOID (bias added to sigmoid scores)

    // Native MTP head
    bool has_mtp = true;
    int mtp_num_layers = 1;
    bool mtp_shortcut_moe = true;

    // Special token IDs (Tekken v15)
    int32_t bos_token_id = 1; // <s>
    int32_t eos_token_id = 2; // </s>

    // Parsed layer schedule
    std::string hybrid_layer_pattern;
    std::vector<M5BlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_layers = 0;

    // Derived dimensions
    int gdp_q_dim() const { return gdp_heads * gdp_qk_head_dim; }                          // 3072
    int gdp_k_dim() const { return gdp_heads * gdp_householder * gdp_qk_head_dim; }        // 9216
    int gdp_v_dim() const { return gdp_heads * gdp_householder * gdp_v_head_dim; }         // 4608
    int gdp_out_dim() const { return gdp_heads * gdp_v_head_dim; }                         // 1536
    int gdp_beta_dim() const { return gdp_heads * gdp_householder; }                       // 72
    int gdp_qkvg_dim() const {
        return gdp_q_dim() + gdp_k_dim() + gdp_v_dim() + gdp_out_dim() + gdp_heads + gdp_beta_dim();
    } // 18528
    int dsa_q_dim() const { return n_heads * head_dim; }                                   // 4096
    int dsa_kv_dim() const { return n_kv_heads * head_dim; }                               // 256
    int dsa_qkv_dim(bool with_ix) const {
        return dsa_q_dim() + 2 * dsa_kv_dim() + (with_ix ? ix_dim : 0);
    }

    static Mistral5Config from_params_json(const std::string& path);
    static Mistral5Config from_json_string(const std::string& json_str);
};

} // namespace roq
