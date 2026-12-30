// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace roq {

enum class LfmLayerKind : uint8_t {
    CONV              = 0, // Gated depthwise causal ShortConv (L_cache=3 for LFM2, L_cache=7 for LFM3)
    FULL_ATTENTION    = 1, // Global causal GQA with QK-RMSNorm + RoPE (+ optional partial RoPE & per-head gate)
    SLIDING_ATTENTION = 2, // Sliding-window causal GQA (LFM3 W=256, full RoPE theta=10000, per-head gate)
};

// Vision encoder configuration (supports LFM3-VL 14L hybrid ViT AND LFM2-VL 27L SigLIP2 ViT)
struct LfmVisionConfig {
    bool        present = false;
    bool        is_lfm3_vl = false;        // true = lfm3_vl_vision (hybrid conv2d+attn), false = siglip2_vision_model
    int         hidden_size = 1024;
    int         intermediate_size = 2560;
    int         num_hidden_layers = 14;
    int         num_attention_heads = 16;
    int         num_key_value_heads = 8;
    int         head_dim = 64;
    int         patch_size = 16;
    int         spatial_merge_size = 2;    // downsample_factor
    int         temporal_patch_size = 2;   // 2 for LFM3-VL (image & native temporal-2 video), 1 for SigLIP2
    int         conv_kernel_size = 3;
    float       norm_eps = 1e-5f;
    float       rope_theta = 1000000.0f;
    std::vector<LfmLayerKind> layer_types;

    // Multimodal projector
    int         projector_hidden_size = 4096;
    bool        projector_bias = true;
    bool        projector_use_layernorm = true;
    float       projector_layer_norm_eps = 1e-6f;
    int         siglip_num_patches = 256;  // SigLIP2 learned pos-embed grid (16x16=256)

    // Special token IDs
    int32_t     image_token_id = 125030;
    int32_t     video_token_id = 125029;
    int32_t     vision_start_token_id = 125009;
    int32_t     vision_end_token_id = 125010;
};

// LFM3-Omni speech/audio input encoder configuration (128-mel STFT -> 3x stride-2 Conv2d -> 17L LFM2 -> GELU proj)
struct LfmAudioEncoderConfig {
    bool        present = false;
    int         num_mel_bins = 128;
    int         conv_channels = 256;
    int         hidden_size = 768;
    int         intermediate_size = 1792;  // Adjusted via block_auto_adjust_ff_dim on 2560 -> 1792
    int         num_hidden_layers = 17;
    int         num_attention_heads = 8;
    int         num_key_value_heads = 4;
    int         head_dim = 96;
    int         conv_L_cache = 3;
    int         sliding_window = 32;
    float       norm_eps = 1e-5f;
    float       rope_theta = 1000000.0f;
    std::vector<LfmLayerKind> layer_types;

    // Frontend STFT / Slaney mel parameters
    int         sampling_rate = 16000;
    int         n_fft = 400;
    int         hop_length = 160;
    int         win_length = 400;
    int         encoder_stride = 8;
    float       log_floor = -12.0f;
    float       norm_offset = 4.0f;
    float       norm_divisor = 4.0f;

    int32_t     audio_token_id = 125031;
};

// LFM3-Omni audio output (Depth Decoder + LiquidCodec 24 kHz neural audio codec)
struct LfmAudioOutConfig {
    bool        present = false;
    int         num_codebooks = 12;
    int         codebook_size = 2017;      // 8*7*6*6 = 2016 + 1 EOS code
    int         audio_eos_code = 2016;
    int         interleaved_n_text = 6;
    int         interleaved_n_audio = 12;
    int         maskgit_schedule[3] = {4, 4, 4};

    // Depth decoder 3-layer bidirectional LFM3
    int         depth_hidden_size = 1024;
    int         depth_intermediate_size = 2816;
    int         depth_num_layers = 3;
    int         depth_num_heads = 32;
    int         depth_num_kv_heads = 8;
    int         depth_head_dim = 32;
    float       depth_norm_eps = 1e-5f;
    float       depth_rope_theta = 1000000.0f;

    // LiquidCodec 24 kHz decoder parameters
    int         codec_sample_rate = 24000;
    int         codec_encoder_dim = 512;
    int         codec_quantizer_dim = 256;
    int         codec_decoder_window = 30;
    int         codec_stft_n_fft = 1280;
    int         codec_stft_hop = 320;
    int         codec_stft_frame_stack = 6;
    int         codec_fsq_levels[4] = {8, 7, 6, 6};

    int32_t     audio_start_token_id = 125012;
    int32_t     text_end_token_id = 125014;
    int32_t     mixed_start_token_id = 125015;
    int32_t     audio_out_token_id = 125032;
};

// Unified configuration covering ALL LFM3 (1.7B, VL-2B, Audio-2B, Omni-2B) and
// ALL LFM2 / LFM2.5 (Dense 350M-2.6B, MoE 8B-A1B & 24B-A2B, VL 450M-3B) checkpoints.
struct LfmConfig {
    bool        is_lfm3 = true;            // true = LFM3 family, false = LFM2 / LFM2.5 family
    std::string model_type = "lfm3_omni";  // lfm3, lfm3_vl, lfm3_audio, lfm3_omni, lfm2, lfm2_moe, lfm2_vl
    std::string model_name = "LFM3-Omni-2B";

    int         vocab_size = 128000;
    int         hidden_size = 2048;
    int         intermediate_size = 7680;
    int         num_hidden_layers = 24;
    int         num_attention_heads = 16;
    int         num_key_value_heads = 4;
    int         head_dim = 128;
    int         max_position_embeddings = 128000;
    float       norm_eps = 1e-5f;

    // Hybrid layer structure
    int         conv_L_cache = 7;          // 7 for LFM3, 3 for LFM2
    bool        conv_bias = false;
    int         sliding_window = 256;      // LFM3 sliding_attention window
    bool        use_sandwich_norm = true;  // true for LFM3, false for LFM2
    bool        has_attn_gate = true;      // true for LFM3 (per-head sigmoid gate_proj), false for LFM2
    bool        tie_word_embeddings = true;
    std::vector<LfmLayerKind> layer_types;

    // Per-layer-type RoPE parameters
    float       full_rope_theta = 1000000.0f;
    float       full_partial_rotary_factor = 0.5f;   // 0.5 for LFM3 full_attention, 1.0 for LFM2
    float       sliding_rope_theta = 10000.0f;
    float       sliding_partial_rotary_factor = 1.0f;

    // MoE fields (LFM2-MoE: LFM2.5-8B-A1B, LFM2.5-24B-A2B, LFM2-8B-A1B)
    bool        is_moe = false;
    int         num_experts = 0;
    int         num_experts_per_tok = 4;
    int         num_dense_layers = 2;
    int         moe_intermediate_size = 0;
    bool        use_expert_bias = true;
    bool        norm_topk_prob = true;
    float       routed_scaling_factor = 1.0f;

    // Special tokens
    int32_t     pad_token_id = 124893;
    int32_t     bos_token_id = 124894;
    int32_t     eos_token_id = 124900;

    // Multimodal sub-configurations
    LfmVisionConfig       vision;
    LfmAudioEncoderConfig audio_enc;
    LfmAudioOutConfig     audio_out;

    // Helpers
    int num_full_attn_layers() const {
        int c = 0;
        for (auto k : layer_types) if (k == LfmLayerKind::FULL_ATTENTION) ++c;
        return c;
    }
    int num_sliding_attn_layers() const {
        int c = 0;
        for (auto k : layer_types) if (k == LfmLayerKind::SLIDING_ATTENTION) ++c;
        return c;
    }
    int num_conv_layers() const {
        int c = 0;
        for (auto k : layer_types) if (k == LfmLayerKind::CONV) ++c;
        return c;
    }
    bool is_moe_layer(int layer_idx) const {
        return is_moe && num_experts > 0 && layer_idx >= num_dense_layers;
    }
    int full_rope_angles() const {
        return static_cast<int>(full_partial_rotary_factor * head_dim) / 2;
    }
    int sliding_rope_angles() const {
        return static_cast<int>(sliding_partial_rotary_factor * head_dim) / 2;
    }

    static LfmConfig from_json_str(const std::string& json_text);
    static LfmConfig from_json_file(const std::string& config_json_path);
    std::string to_metadata_json(const std::string& tier_name) const;
};

} // namespace roq
