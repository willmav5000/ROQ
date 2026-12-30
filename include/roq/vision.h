// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/media.h"
#include "roq/runtime.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace roq {

struct VisionConfig {
    int   depth                = 27;
    int   hidden_size          = 1152;
    int   intermediate_size    = 4304;
    int   intermediate_padded  = 4352; // Multiple of 128 for ROQ-FP8M WMMA (48 zero-padded cols)
    int   num_heads            = 16;
    int   head_dim             = 72;   // 1152 / 16
    int   in_channels          = 3;
    int   patch_size           = 16;
    int   temporal_patch_size  = 2;
    int   spatial_merge_size   = 2;
    int   out_hidden_size      = 2048;
    int   num_pos_embed        = 2304; // 48 x 48 learned grid
    int   pos_grid_side        = 48;
    float rope_theta           = 10000.0f;
    float eps                  = 1e-6f;

    int merge_factor() const { return patch_size * spatial_merge_size; } // 32
    int merger_hidden() const { return hidden_size * spatial_merge_size * spatial_merge_size; } // 4608
};

// Image/Audio/Video structs and universal decoders are declared in "roq/media.h"

struct VisionBlockWeightsGPU {
    float*       d_norm1_w = nullptr; // [1152] FP32
    float*       d_norm1_b = nullptr; // [1152] FP32
    DeviceMatrix qkv_w;               // [3456, 1152] ROQ_FP8M or BF16
    float*       d_qkv_b   = nullptr; // [3456] FP32
    DeviceMatrix proj_w;              // [1152, 1152] ROQ_FP8M or BF16
    float*       d_proj_b  = nullptr; // [1152] FP32
    float*       d_norm2_w = nullptr; // [1152] FP32
    float*       d_norm2_b = nullptr; // [1152] FP32
    DeviceMatrix fc1_w;               // [4304, 1152] ROQ_FP8M or BF16
    float*       d_fc1_b   = nullptr; // [4304] FP32
    DeviceMatrix fc2_w;               // [1152, 4352 (ROQ_FP8M) or 4304 (BF16)]
    float*       d_fc2_b   = nullptr; // [1152] FP32
};

struct VisionWeightsGPU {
    bool present = false;
    int  device_id = 0;
    VisionConfig cfg;

    // Pre-summed across temporal_patch_size=2 for still images: [1152, 768] BF16
    DeviceMatrix patch_embed_w_sum;
    float*       d_patch_embed_b = nullptr; // [1152] FP32
    float*       d_pos_embed     = nullptr; // [2304, 1152] FP32

    std::vector<VisionBlockWeightsGPU> blocks; // [27]

    float*       d_merger_norm_w = nullptr; // [1152] FP32
    float*       d_merger_norm_b = nullptr; // [1152] FP32
    DeviceMatrix merger_fc1_w;              // [4608, 4608] ROQ_FP8M or BF16
    float*       d_merger_fc1_b  = nullptr; // [4608] FP32
    DeviceMatrix merger_fc2_w;              // [2048, 4608] ROQ_FP8M or BF16
    float*       d_merger_fc2_b  = nullptr; // [2048] FP32

    void free_all();
};

class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder();

    bool load_from_roq(const RoqReader& reader, int device_id = 0);
    bool load_from_bf16(const SafeTensorsDir& st, int device_id = 0);
    bool is_loaded() const { return weights_.present; }
    const VisionConfig& config() const { return weights_.cfg; }

    // Encode an RGB image on GPU -> returns [N_vis, 2048] FP32 visual embeddings on host,
    // plus patch grid dimensions (grid_h, grid_w) where N_vis = (grid_h/2) * (grid_w/2).
    void encode_image(const RgbImage& img,
                      const DeviceCodebooks& cb,
                      std::vector<float>& out_embeds,
                      int& out_grid_h, int& out_grid_w,
                      hipStream_t stream = 0);

private:
    VisionWeightsGPU weights_;
};

// ============================================================================
// gfx1201 Vision HIP Kernels (src/kernels/qwen4_vision.hip)
// ============================================================================
void launch_vision_extract_patches(
    const uint8_t* d_rgb, float* d_patches_out,
    int height, int width, int grid_h, int grid_w, int patch_size, int merge_size,
    hipStream_t stream);

void launch_vision_add_bias_and_pos_embed(
    float* d_hidden, const float* d_bias, const float* d_pos_embed,
    int grid_h, int grid_w, int pos_grid_side, int merge_size, int hidden_size,
    hipStream_t stream);

void launch_vision_layernorm(
    const float* d_in, const float* d_w, const float* d_b, float* d_out,
    int num_tokens, int dim, float eps, hipStream_t stream);

// mode: 0 = bias only, 1 = bias + gelu_pytorch_tanh (with zero-pad cols >= valid_cols),
//       2 = bias + exact erf GELU, 3 = residual += in + bias
void launch_vision_bias_act_residual(
    const float* d_in, const float* d_bias, float* d_out,
    int num_tokens, int in_stride, int out_stride, int valid_cols, int mode,
    hipStream_t stream);

void launch_vision_qkv_rope_and_attn(
    const float* d_qkv_raw, const float* d_qkv_bias,
    float* d_q, float* d_k, float* d_v, float* d_attn_out,
    int grid_h, int grid_w, int merge_size, int num_heads, int head_dim,
    float rope_theta, hipStream_t stream);

} // namespace roq
