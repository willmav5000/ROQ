// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/media.h"
#include "roq/runtime.h"
#include "roq/safetensors.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace roq {

// ============================================================================
// Shared AMD RDNA 4 (gfx1201) Multimodal Vision Kernels
// Supports Pixtral (Mistral-5), ViT-G/14 + Native Video (Muse-Glimmer),
// and DeepSeek-V4.1 ViT + 3x3 Aligner.
// ============================================================================

enum class VisionRopeMode : int {
    PIXTRAL      = 0, // Interleaved inv_freq[0::2] for H, inv_freq[1::2] for W; full head_dim
    MUSE_GLIMMER = 1, // 1-indexed (w+1, h+1) axial, spatial_dim = head_dim / 2
    DEEPSEEK_V41 = 2, // 0-indexed (h, w) axial, rope_dim = head_dim / 2
};

// Extract RGB8 frame(s) into normalized FP32 patches [T_grid * grid_h * grid_w, temporal * 3 * p * p].
// For temporal == 1: d_rgb_pair0 is single image [H*W*3], d_rgb_pair1 unused; layout (c, py, px).
// For temporal == 2: d_rgb_frames holds [num_frames, H*W*3]; slice t pairs frame (2*t, min(2*t+1, num_frames-1))
//                    with layout (dt, c, py, px) matching MuseGlimmerImageProcessor.patchify!
void launch_mm_extract_patches_chw(
    const uint8_t* d_rgb_frames, float* d_patches_out,
    int num_frames, int T_grid, int height, int width,
    int grid_h, int grid_w, int patch_size, int temporal_size,
    float mean_r, float mean_g, float mean_b,
    float inv_std_r, float inv_std_g, float inv_std_b,
    hipStream_t stream);

// Exact RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (w ? w : 1)
void launch_mm_rmsnorm(
    const float* d_in, const float* d_w, float* d_out,
    int num_tokens, int dim, float eps, hipStream_t stream);

// Exact LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b
void launch_mm_layernorm(
    const float* d_in, const float* d_w, const float* d_b, float* d_out,
    int num_tokens, int dim, float eps, hipStream_t stream);

// Muse-Glimmer bilinear position embedding (align_corners=False, padding="zeros", table read at (w, h))
void launch_mm_pos_embed_bilinear_mg(
    float* d_hidden, const float* d_pos_table,
    int T_grid, int grid_h, int grid_w, int pos_side, int hidden_size,
    hipStream_t stream);

// Unpack Q, K, V (either separate [N_p, D] or packed [N_p, 3*D] when d_k_in == nullptr) + optional bias
// + exact 2D RoPE -> Q, K, V [num_heads, N_p, head_dim]
void launch_mm_2d_rope_qkv(
    const float* d_q_or_qkv, const float* d_k_in, const float* d_v_in,
    const float* d_bq_or_bqkv, const float* d_bk, const float* d_bv,
    float* d_q_out, float* d_k_out, float* d_v_out,
    int T_grid, int grid_h, int grid_w,
    int num_heads, int head_dim, float rope_theta,
    VisionRopeMode rope_mode, hipStream_t stream);

// Non-causal Flash Attention over [num_heads, N_p, head_dim] -> [N_p, num_heads * head_dim]
// Supports head_dim <= 128, full per-frame attention (win_size == 0) or 2D window attention (win_size > 0).
void launch_mm_flash_attn(
    const float* d_q, const float* d_k, const float* d_v, float* d_attn_out,
    int T_grid, int grid_h, int grid_w,
    int num_heads, int head_dim, int win_size, hipStream_t stream);

// SwiGLU:
//   If d_up != nullptr: out[t, i] = silu(d_gate[t, i]) * d_up[t, i]
//   If d_up == nullptr: d_gate is packed [T, 2*inter] -> silu(d_gate[t, i]) * d_gate[t, inter + i]
void launch_mm_swiglu(
    const float* d_gate, const float* d_up, float* d_out,
    int num_tokens, int inter_size, hipStream_t stream);

// Bias + Activation / Residual:
//   mode 0: out = in + bias
//   mode 1: out = gelu_tanh(in + bias)
//   mode 2: out = gelu_erf(in + bias)
//   mode 3: out += in + bias
void launch_mm_bias_act_residual(
    const float* d_in, const float* d_bias, float* d_out,
    int num_tokens, int dim, int mode, hipStream_t stream);

// Spatial channel-outer unfold matching PyTorch F.unfold(r, stride=r) with optional right/bottom zero-pad:
//   Input:  [T_grid * grid_h * grid_w, D]
//   Output: [T_grid * mh * mw, D * r * r] where mh=(grid_h+r-1)/r, mw=(grid_w+r-1)/r,
//           col index = d * (r * r) + dy * r + dx.
void launch_mm_spatial_unfold(
    const float* d_in, float* d_out,
    int T_grid, int grid_h, int grid_w, int dim, int r, hipStream_t stream);

// Assemble DeepSeek-V4.1 visual span [1 + mh*(mw+1) + 1, H] from features [mh*mw, H] + learned boundaries
void launch_mm_dsv4_build_span(
    const float* d_feat, const float* d_img_start, const float* d_img_newline, const float* d_img_end,
    float* d_span_out, int mh, int mw, int hidden_size, hipStream_t stream);

// Scatter visual embeddings [num_vis, H] into token embedding tensor [T, streams, H] at dst_tok_idx[0..num_vis-1]
void launch_mm_scatter_embeds(
    float* d_dst, const float* d_vis_embeds, const int32_t* d_dst_tok_idx,
    int num_vis, int hidden_size, int num_streams, hipStream_t stream);

// ============================================================================
// 1. Mistral-5 Pixtral-30L Vision Encoder (NemoChonk-Nano-95B & Flash-422B)
// ============================================================================
struct Mistral5VisionConfig {
    int   depth               = 30;
    int   hidden_size         = 2048;
    int   intermediate_size   = 6144;
    int   num_heads           = 16;
    int   head_dim            = 128;
    int   patch_size          = 14;
    int   spatial_merge_size  = 2;
    int   out_hidden_size     = 3072; // 3072 (Nano-95B) or 5632 (Flash-422B)
    int32_t image_token_id    = 10;   // [IMG]
    int32_t image_break_id    = 12;   // [IMG_BREAK]
    int32_t image_end_id      = 13;   // [IMG_END]
    float rope_theta          = 10000.0f;
    float rms_eps             = 1e-5f;
};

class Mistral5VisionEncoder {
public:
    Mistral5VisionEncoder() = default;
    ~Mistral5VisionEncoder() { free_all(); }

    bool load_from_roq(const RoqReader& reader, int device_id = 0);
    // Load from BF16 SafeTensors dir, optionally quantizing linear weights to ROQ_FP8M SoA (~1.72 GB VRAM!)
    bool load_from_safetensors(const SafeTensorsDir& st, int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool is_loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_bytes_; }
    const Mistral5VisionConfig& config() const { return cfg_; }

    // Encode one RGB image -> [mh * mw, out_hidden_size] FP32 host embeddings + merged (mh, mw)
    void encode_image(const RgbImage& raw_img,
                      const DeviceCodebooks& cb,
                      std::vector<float>& out_embeds,
                      int& out_mh, int& out_mw,
                      hipStream_t stream = 0) const;

private:
    struct BlockGPU {
        float* d_attn_norm = nullptr;
        DeviceMatrix wq, wk, wv, wo;
        float* d_ffn_norm  = nullptr;
        DeviceMatrix w1, w3, w2;
    };

    bool loaded_ = false;
    int  device_id_ = 0;
    size_t vram_bytes_ = 0;
    Mistral5VisionConfig cfg_;

    DeviceMatrix patch_conv_;     // [2048, 588] BF16
    float* d_ln_pre_ = nullptr;   // [2048] FP32
    std::vector<BlockGPU> blocks_;// [30]
    float* d_pre_mm_norm_ = nullptr; // [2048] FP32
    DeviceMatrix patch_merger_;   // [2048, 8192]
    DeviceMatrix adapter_in_;     // [H_lm, 2048]
    DeviceMatrix adapter_out_;    // [H_lm, H_lm]
};

// ============================================================================
// 2. Muse-Glimmer 50L ViT-G/14 Vision & Native Temporal-2 Video Encoder
// ============================================================================
struct MuseGlimmerVisionConfig {
    int   depth               = 50;
    int   hidden_size         = 1536;
    int   intermediate_size   = 8960;
    int   num_heads           = 16;
    int   head_dim            = 96;
    int   patch_size          = 14;
    int   temporal_patch_size = 2;
    int   merge_size          = 2;
    int   pos_grid_side       = 32;
    int   window_patches      = 32;
    int   adapter_hidden      = 4096;
    int   out_hidden_size     = 6656;
    int32_t image_token_id    = 200092; // <|patch|>
    int32_t video_token_id    = 200091; // <|video|>
    float rope_theta          = 10000.0f;
    float ln_eps              = 1e-5f;
    float rms_eps             = 1e-6f;
    std::vector<bool> layer_is_full;    // [50]: true on (i%4==3) || (i==49)
};

class MuseGlimmerVisionEncoder {
public:
    MuseGlimmerVisionEncoder() = default;
    ~MuseGlimmerVisionEncoder() { free_all(); }

    bool load_from_roq(const RoqReader& reader, int device_id = 0);
    bool load_from_safetensors(const SafeTensorsDir& st, int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool is_loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_bytes_; }
    const MuseGlimmerVisionConfig& config() const { return cfg_; }

    void encode_image(const RgbImage& raw_img,
                      const DeviceCodebooks& cb,
                      std::vector<float>& out_embeds,
                      int& out_n_vis,
                      hipStream_t stream = 0) const;

    // Native temporal-2 video encoding (pairs consecutive frames into tubelets -> 2x fewer tokens!)
    void encode_video(const std::vector<RgbImage>& raw_frames,
                      const DeviceCodebooks& cb,
                      std::vector<float>& out_embeds,
                      int& out_n_vis,
                      hipStream_t stream = 0) const;

private:
    struct BlockGPU {
        float *d_norm1_w = nullptr, *d_norm1_b = nullptr;
        DeviceMatrix q_w, k_w, v_w, proj_w;
        float *d_q_b = nullptr, *d_k_b = nullptr, *d_v_b = nullptr, *d_proj_b = nullptr;
        float *d_norm2_w = nullptr, *d_norm2_b = nullptr;
        DeviceMatrix fc1_w, fc2_w;
        float *d_fc1_b = nullptr, *d_fc2_b = nullptr;
    };

    void encode_frames_impl(const std::vector<RgbImage>& frames,
                            const DeviceCodebooks& cb,
                            std::vector<float>& out_embeds,
                            int& out_n_vis,
                            hipStream_t stream) const;

    bool loaded_ = false;
    int  device_id_ = 0;
    size_t vram_bytes_ = 0;
    MuseGlimmerVisionConfig cfg_;

    DeviceMatrix patch_embed_;      // [1536, 1176] BF16
    float* d_pos_table_ = nullptr;  // [1024, 1536] FP32
    float *d_ln_pre_w_ = nullptr, *d_ln_pre_b_ = nullptr;
    std::vector<BlockGPU> blocks_;  // [50]
    float *d_ln_post_w_ = nullptr, *d_ln_post_b_ = nullptr;
    DeviceMatrix adapter_fc1_;      // [4096, 6144]
    DeviceMatrix adapter_fc2_;      // [4096, 4096]
    DeviceMatrix vision_proj_;      // [6656, 4096]
};

// ============================================================================
// 3. DeepSeek-V4.1 32L ViT + 3x3 Aligner Vision Encoder
// ============================================================================
struct DeepSeekV4VisionConfig {
    int   depth             = 32;
    int   hidden_size       = 1024;
    int   intermediate_size = 2816;
    int   num_heads         = 16;
    int   head_dim          = 64;
    int   patch_size        = 14;
    int   downsample_ratio  = 3;
    int   out_hidden_size   = 5120;
    int32_t image_token_id  = 129264; // <｜deepseek_image｜>
    float rope_theta        = 10000.0f;
    float rms_eps           = 1e-6f;
};

class DeepSeekV4VisionEncoder {
public:
    DeepSeekV4VisionEncoder() = default;
    ~DeepSeekV4VisionEncoder() { free_all(); }

    bool load_from_roq(const RoqReader& reader, int device_id = 0);
    bool load_from_safetensors(const SafeTensorsDir& st, int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool is_loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_bytes_; }
    const DeepSeekV4VisionConfig& config() const { return cfg_; }

    // Encode one RGB image -> complete span [1 + mh*(mw+1) + 1, 5120] including image_start/newline/end!
    void encode_image(const RgbImage& raw_img,
                      const DeviceCodebooks& cb,
                      std::vector<float>& out_span_embeds,
                      int& out_span_len,
                      hipStream_t stream = 0) const;

private:
    struct BlockGPU {
        float* d_norm1 = nullptr;
        DeviceMatrix wqkv, wo;
        float *d_wqkv_b = nullptr, *d_wo_b = nullptr;
        float* d_norm2 = nullptr;
        DeviceMatrix mlp_w1, mlp_w2;
    };

    bool loaded_ = false;
    int  device_id_ = 0;
    size_t vram_bytes_ = 0;
    DeepSeekV4VisionConfig cfg_;

    DeviceMatrix patch_proj_;        // [1024, 588] BF16
    float* d_patch_bias_ = nullptr;  // [1024] FP32
    std::vector<BlockGPU> blocks_;   // [32]
    float* d_final_norm_ = nullptr;  // [1024] FP32
    DeviceMatrix aligner_w1_;        // [5120, 9216]
    float* d_aligner_b1_ = nullptr;  // [5120] FP32
    DeviceMatrix aligner_w2_;        // [5120, 5120]
    float* d_aligner_b2_ = nullptr;  // [5120] FP32
    float* d_img_start_   = nullptr; // [5120] FP32
    float* d_img_newline_ = nullptr; // [5120] FP32
    float* d_img_end_     = nullptr; // [5120] FP32
};

// Shared quantizer helpers to pack vision weights as ROQ_FP8M into .roq checkpoints
void write_mistral5_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                  const DeviceCodebooks& cb, int dev = 0);
void write_muse_glimmer_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                      const DeviceCodebooks& cb, int dev = 0);
void write_deepseek_v4_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                     const DeviceCodebooks& cb, int dev = 0);

} // namespace roq
