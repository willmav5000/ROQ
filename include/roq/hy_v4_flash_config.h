// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace roq {

// Complete configuration for Tencent Hy4.1-flash (HYV4FlashForConditionalGeneration)
// 220B total (155.5B text backbone + 63.5B Engram + 0.43B 27L ViT + 0.85B DFly2.1), ~12B active
struct HyV4FlashConfig {
    std::string model_name = "Hy4.1-flash";

    // Core text backbone dimensions
    int   vocab_size = 120832;
    int   hidden_size = 3072;
    int   intermediate_size = 13824;          // Layer 0 dense SwiGLU
    int   num_hidden_layers = 42;
    int   max_position_embeddings = 1048576;  // 1M native context
    float rms_norm_eps = 1e-5f;
    bool  sandwich_norm = true;
    bool  enable_lm_head_fp32 = true;

    // Identity Hyper-Connections (iHC: 4 streams, no Sinkhorn)
    int   hc_mult = 4;
    float hc_magnitude = 2.0f;
    float hc_eps = 1e-6f;

    // Hybrid Gated MLA Attention: 12 DSA (32H) + 30 SWA-512 (64H)
    // layer_is_swa[l] == false => DSA (indexed_attention); true => SWA (sliding_attention)
    std::vector<bool> layer_is_swa;
    int   num_attention_heads = 32;           // DSA layers
    int   swa_num_attention_heads = 64;       // SWA layers
    int   q_lora_rank = 1024;
    int   kv_lora_rank = 512;
    int   qk_nope_head_dim = 192;
    int   qk_rope_head_dim = 64;
    int   v_head_dim = 256;
    int   sliding_window = 512;               // Causal window: 511 preceding + current
    bool  learnable_sink = true;

    // Interleaved 3D MRoPE
    float rope_theta_dsa = 10000000.0f;
    float rope_theta_swa = 10000.0f;
    std::array<int, 3> mrope_section = {12, 10, 10}; // sums to 32 pairs = 64 rope dims

    // Compressed Lightning Indexer (DSA layers only)
    int   index_kpool = 4;                    // 4 tokens pooled per compressed group
    int   index_topk = 2048;                  // Max recalled tokens (511 prior groups * 4 + own group)
    int   index_n_heads = 16;
    int   index_head_dim = 128;

    // LatentMoE (L0 dense, L1..41 sparse 512E top-16)
    std::vector<bool> layer_is_moe;
    int   n_routed_experts = 512;
    int   n_shared_experts = 1;
    int   num_experts_per_tok = 16;
    int   moe_hidden_size = 1536;             // Latent projection width
    int   moe_intermediate_size = 1536;       // Expert & shared FFN intermediate
    float routed_scaling_factor = 3.998f;
    bool  norm_topk_prob = true;
    float swiglu_limit = 10.0f;               // Upper clamp on gate, symmetric clamp on up

    // Engram / PLE N-Gram Residual Memory (1-based {2,12,22,32} -> 0-based {1,11,21,31})
    std::vector<int> engram_layer_ids_1based; // e.g. {2, 12, 22, 32}
    int   engram_max_ngram_size = 3;          // orders 2..3 (bigram + trigram)
    int   engram_n_head_per_ngram = 8;        // 16 total hash heads
    int   engram_n_embed_per_ngram = 768;     // 8 * 96
    int   engram_pad_id = 120002;
    int   engram_seed = 0;
    int   engram_lookup_table_size = 120818;
    // Per-engram-slot 16 prime vocab sizes (orders 2..3 flattened, 8 per order)
    std::vector<std::vector<int64_t>> engram_head_vocab_sizes;

    // 27-Layer SigLIP2-adapted ViT Vision Tower (`vit.*`)
    int   vit_depth = 27;
    int   vit_hidden_size = 1152;
    int   vit_intermediate_size = 4304;
    int   vit_num_heads = 16;
    int   vit_patch_size = 16;
    int   vit_spatial_merge_size = 2;
    int   vit_max_image_size = 2048;          // 128 x 128 position grid (+1 CLS = 16385)
    int   vit_out_hidden_size = 3072;
    float vit_rms_eps = 1e-5f;

    // Special Token IDs
    int32_t bos_token_id = 120000;            // <｜hy_start:opensource｜>
    int32_t pad_token_id = 120002;            // <｜hy_pad:opensource｜>
    int32_t eos_token_id = 120025;            // <｜hy_end:opensource｜>
    int32_t image_start_token_id = 120118;
    int32_t image_end_token_id = 120119;
    int32_t image_token_id = 120120;
    int32_t image_newline_token_id = 120121;
    int32_t video_start_token_id = 120122;
    int32_t video_end_token_id = 120123;
    int32_t video_token_id = 120124;

    // DFly2.1 Native Block-Parallel Speculative Draft Model (`model.dfly_layers.*`)
    bool  dfly_enabled = true;
    int   dfly_num_hidden_layers = 5;
    int   dfly_block_size = 8;                // 1 anchor + 7 speculative tokens
    int32_t dfly_mask_token_id = 120009;
    int   dfly_intermediate_size = 9216;
    float dfly_rms_norm_eps = 1e-5f;
    bool  dfly_attn_post_proj_norm = true;
    bool  dfly_sample_from_anchor = true;     // query_width = 7, verify_width = 8
    bool  dfly_use_fuse012 = true;            // mtp_fusion = "fuse012"
    bool  dfly_enable_logit_correction = true;
    int   dfly_logit_correction_rank = 128;
    int   dfly_logit_correction_intermediate_size = 3072;
    int   dfly_logit_correction_num_slots = 7;
    bool  dfly_enable_confidence_head = true;
    bool  dfly_confidence_head_with_lc = true;
    int   dfly_target_index_topk = 2048;
    std::vector<int> dfly_target_kv_layers = {25, 29, 33, 37, 41};
    std::vector<int> dfly_target_index_layers = {25, 29, 33, 37, 41};

    // Helpers
    int qk_head_dim() const { return qk_nope_head_dim + qk_rope_head_dim; } // 256
    int layer_num_heads(int l) const {
        return (l >= 0 && l < static_cast<int>(layer_is_swa.size()) && layer_is_swa[l])
                   ? swa_num_attention_heads : num_attention_heads;
    }
    bool is_swa(int l) const {
        return l >= 0 && l < static_cast<int>(layer_is_swa.size()) && layer_is_swa[l];
    }
    bool is_dsa(int l) const { return !is_swa(l); }
    bool is_moe(int l) const {
        return l >= 0 && l < static_cast<int>(layer_is_moe.size()) && layer_is_moe[l];
    }
    int dsa_slot(int layer_idx) const;        // 0..11 for DSA layers, -1 for SWA
    int swa_slot(int layer_idx) const;        // 0..29 for SWA layers, -1 for DSA
    int num_dsa_layers() const;
    int num_swa_layers() const;
    int engram_slot(int layer_idx) const;     // 0..3 for 0-based {1,11,21,31}, else -1
    int engram_num_heads() const { return (engram_max_ngram_size - 1) * engram_n_head_per_ngram; } // 16
    int engram_head_dim() const { return engram_n_embed_per_ngram / engram_n_head_per_ngram; }     // 96
    int engram_total_dim() const { return (engram_max_ngram_size - 1) * engram_n_embed_per_ngram; }// 1536
    int64_t engram_total_rows(int slot) const;
    int dfly_num_spec_tokens() const { return std::max(0, dfly_block_size - 1); }
    int dfly_query_width() const { return dfly_sample_from_anchor ? dfly_num_spec_tokens() : dfly_block_size; }
    int dfly_draft_topk_stride() const { return ((dfly_target_index_topk + dfly_block_size + 63) / 64) * 64; } // 2112
    int dfly_producer_slot(int layer_idx) const {
        for (size_t i = 0; i < dfly_target_index_layers.size(); ++i) {
            if (dfly_target_index_layers[i] == layer_idx) return static_cast<int>(i);
        }
        return -1;
    }

    static HyV4FlashConfig defaults_hy41_flash();
    static HyV4FlashConfig from_config_json(const std::string& path);
    static HyV4FlashConfig from_json_string(const std::string& json_str);
};

// Exact pure-C++20 NumPy `np.random.default_rng(seed + 10007 * layer_id_1based)` PCG64 multiplier draw!
// Matches `HYV4FlashEngramLayer.draw_hash_multipliers` bit-for-bit with zero Python dependency.
std::vector<int64_t> hy4_draw_hash_multipliers(int64_t seed, int layer_id_1based,
                                               int64_t compressed_vocab_size, int ngram_size);

} // namespace roq
