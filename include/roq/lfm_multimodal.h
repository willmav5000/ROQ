// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/lfm_config.h"
#include "roq/lfm_kernels.h"
#include "roq/media.h"
#include "roq/runtime.h"
#include "roq/safetensors.h"
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace roq {

// ============================================================================
// 1. LFM3-VL / LFM3-Omni Vision Encoder (14L Hybrid Conv2d + Axial-RoPE GQA)
//    Supports BOTH images AND native temporal-2 videos on AMD RDNA 4 (ROQ-FP8M)
// ============================================================================
class Lfm3VisionEncoder {
public:
    Lfm3VisionEncoder() = default;
    ~Lfm3VisionEncoder() { free_all(); }

    void load_from_roq(const RoqReader& reader, const LfmVisionConfig& cfg, int device_id = 0);
    void load_from_safetensors(const SafeTensorsDir& st, const LfmVisionConfig& cfg,
                               int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool   is_loaded() const { return loaded_; }
    double vram_gb() const { return static_cast<double>(vram_bytes_) / 1e9; }

    // Encode a single RGB image (dimensions snapped to patch_size * spatial_merge_size = 32)
    // Returns [num_tokens, lm_hidden] FP32 embeddings on host
    void encode_image(const RgbImage& img, std::vector<float>& out_embeds, int& out_num_tokens,
                      hipStream_t stream = nullptr);

    // Encode a video clip with native temporal_patch_size=2 tubelets (pads odd frame count by repeating last)
    // Returns concatenated [sum(tokens), lm_hidden], per-temporal-group token counts, and midpoint timestamps
    void encode_video(const VideoClip& vc, std::vector<float>& out_embeds,
                      std::vector<int>& out_tokens_per_group,
                      std::vector<double>& out_timestamps,
                      hipStream_t stream = nullptr);

private:
    struct LayerGPU {
        bool         is_attn = false;
        float*       d_op_norm = nullptr;
        float*       d_ffn_norm = nullptr;
        // Conv2d layer
        DeviceMatrix conv_in_proj;
        float*       d_spatial_conv = nullptr; // [H, 3, 3] FP32
        DeviceMatrix conv_out_proj;
        // Bidirectional GQA layer
        DeviceMatrix q_proj, k_proj, v_proj, out_proj;
        float*       d_q_norm = nullptr;
        float*       d_k_norm = nullptr;
        // SwiGLU FFN
        DeviceMatrix w1, w3, w2;
    };

    void encode_patch_grid(const uint8_t* h_rgb0, const uint8_t* h_rgb1, int H_px, int W_px,
                           std::vector<float>& out_embeds, int& out_tokens, hipStream_t stream);

    LfmVisionConfig cfg_;
    int device_id_ = 0;
    bool loaded_ = false;
    size_t vram_bytes_ = 0;

    DeviceMatrix patchifier_;
    float*       d_embed_norm_ = nullptr;
    std::vector<LayerGPU> layers_;
    float*       d_proj_ln_w_ = nullptr;
    float*       d_proj_ln_b_ = nullptr;
    DeviceMatrix proj_lin1_, proj_lin2_;
    float*       d_proj_b1_ = nullptr;
    float*       d_proj_b2_ = nullptr;
    int          lm_hidden_ = 2048;
};

// ============================================================================
// 2. LFM3-Omni / LFM3-Audio Speech Input Encoder
//    16 kHz mono -> 128-mel Slaney STFT -> 3x stride-2 Conv2d -> 17L LFM2 (SWA-32) -> GELU Projector
// ============================================================================
class Lfm3AudioEncoder {
public:
    Lfm3AudioEncoder() = default;
    ~Lfm3AudioEncoder() { free_all(); }

    void load_from_roq(const RoqReader& reader, const LfmAudioEncoderConfig& cfg, int device_id = 0);
    void load_from_safetensors(const SafeTensorsDir& st, const LfmAudioEncoderConfig& cfg,
                               int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool   is_loaded() const { return loaded_; }
    double vram_gb() const { return static_cast<double>(vram_bytes_) / 1e9; }

    // Pure C++20 Slaney 128-mel log-mel spectrogram matching Lfm3OmniFeatureExtractor bit-for-bit
    // Output layout: [num_mel_bins=128, num_frames] row-major FP32
    static void compute_log_mel_slaney(const AudioClip& clip, const LfmAudioEncoderConfig& cfg,
                                       std::vector<float>& out_mel, int& out_frames);

    // Encode a 16 kHz mono AudioClip -> [num_audio_tokens, lm_hidden] FP32 embeddings on host
    void encode_audio(const AudioClip& clip, std::vector<float>& out_embeds, int& out_num_tokens,
                      hipStream_t stream = nullptr);

private:
    struct LayerGPU {
        bool         is_attn = false;
        float*       d_op_norm = nullptr;
        float*       d_ffn_norm = nullptr;
        // ShortConv (L_cache=3)
        DeviceMatrix conv_in_proj, conv_out_proj;
        float*       d_conv_w = nullptr; // [H, 3]
        // Causal SWA-32 GQA (8Q/4KV, hd=96)
        DeviceMatrix q_proj, k_proj, v_proj, out_proj;
        float*       d_q_norm = nullptr;
        float*       d_k_norm = nullptr;
        // SwiGLU FFN
        DeviceMatrix w1, w3, w2;
    };

    LfmAudioEncoderConfig cfg_;
    int device_id_ = 0;
    bool loaded_ = false;
    size_t vram_bytes_ = 0;
    int lm_hidden_ = 2048;

    // Downsampler Conv2d weights (FP32, ~2 MB total)
    float* d_conv_in_w_ = nullptr;  float* d_conv_in_b_ = nullptr;
    float* d_conv_mid_w_ = nullptr; float* d_conv_mid_b_ = nullptr;
    float* d_lin_mid_w_ = nullptr;  float* d_lin_mid_b_ = nullptr;
    float* d_conv_end_w_ = nullptr; float* d_conv_end_b_ = nullptr;
    float* d_lin_end_w_ = nullptr;  float* d_lin_end_b_ = nullptr;
    DeviceMatrix lin_out_w_;        float* d_lin_out_b_ = nullptr;

    // 17-layer LFM2 backbone
    std::vector<LayerGPU> layers_;
    float* d_embed_norm_ = nullptr;

    // Audio projector
    float* d_proj_ln_w_ = nullptr;  float* d_proj_ln_b_ = nullptr;
    DeviceMatrix proj_lin1_, proj_lin2_;
    float* d_proj_b1_ = nullptr;    float* d_proj_b2_ = nullptr;
};

// ============================================================================
// 3. LFM3-Omni Speech Output (Depth Decoder + LiquidCodec 24 kHz WAV Decoder)
// ============================================================================
class Lfm3SpeechDecoder {
public:
    Lfm3SpeechDecoder() = default;
    ~Lfm3SpeechDecoder() { free_all(); }

    void load_from_roq(const RoqReader& reader, const LfmAudioOutConfig& cfg, int device_id = 0);
    void load_from_safetensors(const SafeTensorsDir& st, const std::string& audio_tok_dir,
                               const LfmAudioOutConfig& cfg, int device_id = 0);
    void free_all();

    bool   is_loaded() const { return loaded_; }
    bool   has_codec() const { return codec_loaded_; }
    double vram_gb() const { return static_cast<double>(vram_bytes_) / 1e9; }

    // Sample 12 codebook IDs for one speech frame from LM hidden state [lm_hidden] (on GPU 0)
    // Uses 3-step MaskGIT schedule (4+4+4) through the 3-layer bidirectional LFM3 depth decoder
    void sample_audio_frame(const float* d_lm_hidden, std::array<int32_t, 12>& out_codes,
                            std::mt19937& rng, float temperature = 0.0f, int top_k = 0,
                            hipStream_t stream = nullptr);

    // Sum the 12 codebook embeddings into [lm_hidden] on host (or GPU) for feeding back into LM
    void embed_audio_frame_host(const std::array<int32_t, 12>& codes, std::vector<float>& out_embed) const;

    // Decode sequence of 12-codebook speech frames (12.5 Hz) into 24 kHz mono FP32 WAV AudioClip
    void decode_codes_to_wav(const std::vector<std::array<int32_t, 12>>& frames, AudioClip& out_clip,
                             hipStream_t stream = nullptr);

    // Write a 24 kHz (or any sample rate) mono FP32 AudioClip to 16-bit PCM WAV bytes / file
    static std::vector<uint8_t> encode_wav_pcm16(const AudioClip& clip);
    static void write_wav_file(const std::string& path, const AudioClip& clip);

private:
    struct DepthLayerGPU {
        float*       d_op_norm = nullptr;
        float*       d_ffn_norm = nullptr;
        DeviceMatrix q_proj, k_proj, v_proj, o_proj, gate_proj;
        float*       d_q_norm = nullptr;
        float*       d_k_norm = nullptr;
        DeviceMatrix w1, w3, w2;
    };

    struct CodecLayerGPU {
        bool         is_attn = false;
        float*       d_op_norm = nullptr;
        float*       d_post_op_norm = nullptr;
        float*       d_ffn_norm = nullptr;
        float*       d_post_ffn_norm = nullptr;
        DeviceMatrix conv_in_proj, conv_out_proj;
        float*       d_conv_w = nullptr; // [512, 7]
        DeviceMatrix q_proj, k_proj, v_proj, o_proj, gate_proj;
        float*       d_q_norm = nullptr;
        float*       d_k_norm = nullptr;
        DeviceMatrix w1, w3, w2;
    };

    LfmAudioOutConfig cfg_;
    int device_id_ = 0;
    int lm_hidden_ = 2048;
    bool loaded_ = false;
    bool codec_loaded_ = false;
    size_t vram_bytes_ = 0;

    // Host codebook embedding table [12 * 2017, 2048] (BF16 on host: 99 MB, O(1) lookup!)
    std::vector<uint16_t> h_codebook_embed_bf16_;

    // Depth decoder GPU weights
    DeviceMatrix depth_linear_;
    float*       d_depth_bias_ = nullptr;
    float*       d_mask_embed_ = nullptr;
    std::vector<DepthLayerGPU> depth_layers_;
    float*       d_depth_final_norm_ = nullptr;
    std::vector<DeviceMatrix> cb_emb_w_;   // 12x [2017, 1024] BF16
    std::vector<float*>       d_cb_norm_;  // 12x [1024] FP32

    // LiquidCodec 24 kHz decoder GPU weights
    DeviceMatrix codec_proj_out_;       float* d_codec_proj_out_b_ = nullptr;      // [256, 48]
    DeviceMatrix codec_from_quantizer_; float* d_codec_from_quantizer_b_ = nullptr;// [512, 256]
    std::vector<CodecLayerGPU> codec_layers_;                                       // 8L LFM3 H=512
    float* d_codec_final_norm_ = nullptr;
    DeviceMatrix codec_lin_;            float* d_codec_lin_b_ = nullptr;            // [1282, 512]
    std::vector<float> h_istft_window_;                                             // [1280] Hann
};

// ============================================================================
// 4. SigLIP2 Vision Encoder (for LFM2-VL / LFM2.5-VL-3B / LFM2.5-VL-1.6B)
// ============================================================================
class Siglip2VisionEncoder {
public:
    Siglip2VisionEncoder() = default;
    ~Siglip2VisionEncoder() { free_all(); }

    void load_from_roq(const RoqReader& reader, const LfmVisionConfig& cfg, int device_id = 0);
    void load_from_safetensors(const SafeTensorsDir& st, const LfmVisionConfig& cfg,
                               int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool   is_loaded() const { return loaded_; }
    double vram_gb() const { return static_cast<double>(vram_bytes_) / 1e9; }

    void encode_image(const RgbImage& img, std::vector<float>& out_embeds, int& out_num_tokens,
                      hipStream_t stream = nullptr);

private:
    struct LayerGPU {
        float*       d_ln1_w = nullptr; float* d_ln1_b = nullptr;
        float*       d_ln2_w = nullptr; float* d_ln2_b = nullptr;
        DeviceMatrix q_proj, k_proj, v_proj, out_proj;
        float*       d_qb = nullptr; float* d_kb = nullptr; float* d_vb = nullptr; float* d_ob = nullptr;
        DeviceMatrix fc1, fc2;
        float*       d_fc1_b = nullptr; float* d_fc2_b = nullptr;
    };

    LfmVisionConfig cfg_;
    int device_id_ = 0;
    int lm_hidden_ = 2048;
    int src_grid_ = 16;
    bool loaded_ = false;
    size_t vram_bytes_ = 0;

    DeviceMatrix patch_embed_w_; float* d_patch_embed_b_ = nullptr;
    float*       d_pos_embed_ = nullptr;
    std::vector<LayerGPU> layers_;
    float*       d_post_ln_w_ = nullptr; float* d_post_ln_b_ = nullptr;
    float*       d_proj_ln_w_ = nullptr; float* d_proj_ln_b_ = nullptr;
    DeviceMatrix proj_lin1_, proj_lin2_;
    float*       d_proj_b1_ = nullptr; float* d_proj_b2_ = nullptr;
};

} // namespace roq
