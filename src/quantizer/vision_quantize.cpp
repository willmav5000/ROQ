// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/multimodal_vision.h"
#include "roq/quantizer.h"
#include <cstdio>
#include <string>
#include <vector>

namespace roq {

namespace {

void write_vis_fp32(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name) {
    const auto& ti = st.info(name);
    auto fp = st.read_as_fp32(name);
    std::vector<uint64_t> sh(ti.shape.begin(), ti.shape.end());
    writer.add_tensor(name, Codec::FP32, sh, fp.data(), fp.size() * sizeof(float), 0, TENSOR_FLAG_NONE);
}

void write_vis_fp8m_or_bf16(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name,
                            const DeviceCodebooks& cb, int dev,
                            int override_rows = 0, int override_cols = 0) {
    const auto& ti = st.info(name);
    int rows = (override_rows > 0) ? override_rows : static_cast<int>(ti.shape[0]);
    int cols = (override_cols > 0) ? override_cols : static_cast<int>(ti.shape[1]);
    if (cols % 128 == 0) {
        auto fp = st.read_as_fp32(name);
        auto payload = quantize_matrix_gpu(fp.data(), nullptr, rows, cols, Codec::ROQ_FP8M, 0, cb, dev);
        writer.add_tensor(name, Codec::ROQ_FP8M, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          payload.data(), payload.size(), 0, TENSOR_FLAG_NONE);
    } else {
        auto bf = st.read_as_bf16(name);
        writer.add_tensor(name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          bf.data(), bf.size() * sizeof(uint16_t), 0, TENSOR_FLAG_NONE);
    }
}

} // namespace

void write_mistral5_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                  const DeviceCodebooks& cb, int dev) {
    if (!st.has_tensor("vision_encoder.patch_conv.weight")) return;
    int depth = 0;
    while (st.has_tensor("vision_encoder.transformer.layers." + std::to_string(depth) + ".attention_norm.weight")) ++depth;
    if (depth <= 0) return;
    printf("  Quantizing Mistral-5 %d-layer Pixtral Vision Encoder (ROQ-FP8M)...\n", depth);
    fflush(stdout);

    write_vis_fp8m_or_bf16(writer, st, "vision_encoder.patch_conv.weight", cb, dev, 2048, 3 * 14 * 14);
    write_vis_fp32(writer, st, "vision_encoder.ln_pre.weight");
    for (int i = 0; i < depth; ++i) {
        std::string p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        write_vis_fp32(writer, st, p + "attention_norm.weight");
        write_vis_fp8m_or_bf16(writer, st, p + "attention.wq.weight", cb, dev);
        write_vis_fp8m_or_bf16(writer, st, p + "attention.wk.weight", cb, dev);
        write_vis_fp8m_or_bf16(writer, st, p + "attention.wv.weight", cb, dev);
        write_vis_fp8m_or_bf16(writer, st, p + "attention.wo.weight", cb, dev);
        write_vis_fp32(writer, st, p + "ffn_norm.weight");
        write_vis_fp8m_or_bf16(writer, st, p + "feed_forward.w1.weight", cb, dev);
        write_vis_fp8m_or_bf16(writer, st, p + "feed_forward.w3.weight", cb, dev);
        write_vis_fp8m_or_bf16(writer, st, p + "feed_forward.w2.weight", cb, dev);
    }
    write_vis_fp32(writer, st, "pre_mm_projector_norm.weight");
    write_vis_fp8m_or_bf16(writer, st, "patch_merger.merging_layer.weight", cb, dev);
    write_vis_fp8m_or_bf16(writer, st, "vision_language_adapter.w_in.weight", cb, dev);
    write_vis_fp8m_or_bf16(writer, st, "vision_language_adapter.w_out.weight", cb, dev);
}

void write_muse_glimmer_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                      const DeviceCodebooks& cb, int dev) {
    if (!st.has_tensor("model.vision_tower.patch_embedder.patch_embedding.weight")) return;
    int depth = 0;
    while (st.has_tensor("model.vision_tower.layers." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth <= 0) return;
    printf("  Quantizing Muse-Glimmer %d-layer ViT-G/14 Vision+Video Encoder (ROQ-FP8M)...\n", depth);
    fflush(stdout);

    write_vis_fp8m_or_bf16(writer, st, "model.vision_tower.patch_embedder.patch_embedding.weight", cb, dev);
    write_vis_fp32(writer, st, "model.vision_tower.patch_embedder.position_embedding_table.weight");
    write_vis_fp32(writer, st, "model.vision_tower.ln_pre.weight");
    write_vis_fp32(writer, st, "model.vision_tower.ln_pre.bias");
    for (int i = 0; i < depth; ++i) {
        std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        write_vis_fp32(writer, st, p + "norm1.weight");
        write_vis_fp32(writer, st, p + "norm1.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "attn.q_proj.weight", cb, dev);
        write_vis_fp32(writer, st, p + "attn.q_proj.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "attn.k_proj.weight", cb, dev);
        write_vis_fp32(writer, st, p + "attn.k_proj.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "attn.v_proj.weight", cb, dev);
        write_vis_fp32(writer, st, p + "attn.v_proj.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "attn.proj.weight", cb, dev);
        write_vis_fp32(writer, st, p + "attn.proj.bias");
        write_vis_fp32(writer, st, p + "norm2.weight");
        write_vis_fp32(writer, st, p + "norm2.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "mlp.fc1.weight", cb, dev);
        write_vis_fp32(writer, st, p + "mlp.fc1.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "mlp.fc2.weight", cb, dev);
        write_vis_fp32(writer, st, p + "mlp.fc2.bias");
    }
    write_vis_fp32(writer, st, "model.vision_tower.ln_post.weight");
    write_vis_fp32(writer, st, "model.vision_tower.ln_post.bias");
    write_vis_fp8m_or_bf16(writer, st, "model.vision_adapter.fc1.weight", cb, dev);
    write_vis_fp8m_or_bf16(writer, st, "model.vision_adapter.fc2.weight", cb, dev);
    write_vis_fp8m_or_bf16(writer, st, "model.vision_projection.weight", cb, dev);
}

void write_deepseek_v4_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                     const DeviceCodebooks& cb, int dev) {
    if (!st.has_tensor("vision.patch_embed.proj.weight")) return;
    int depth = 0;
    while (st.has_tensor("vision.blocks." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth <= 0) return;
    printf("  Quantizing DeepSeek-V4.1 %d-layer ViT + 3x3 Aligner Vision Encoder (ROQ-FP8M)...\n", depth);
    fflush(stdout);

    write_vis_fp8m_or_bf16(writer, st, "vision.patch_embed.proj.weight", cb, dev);
    write_vis_fp32(writer, st, "vision.patch_embed.proj.bias");
    for (int i = 0; i < depth; ++i) {
        std::string p = "vision.blocks." + std::to_string(i) + ".";
        write_vis_fp32(writer, st, p + "norm1.weight");
        write_vis_fp8m_or_bf16(writer, st, p + "attn.wqkv.weight", cb, dev);
        write_vis_fp32(writer, st, p + "attn.wqkv.bias");
        write_vis_fp8m_or_bf16(writer, st, p + "attn.wo.weight", cb, dev);
        write_vis_fp32(writer, st, p + "attn.wo.bias");
        write_vis_fp32(writer, st, p + "norm2.weight");
        write_vis_fp8m_or_bf16(writer, st, p + "mlp.w1.weight", cb, dev);
        write_vis_fp8m_or_bf16(writer, st, p + "mlp.w2.weight", cb, dev);
    }
    write_vis_fp32(writer, st, "vision.norm.weight");
    write_vis_fp8m_or_bf16(writer, st, "aligner.w1.weight", cb, dev);
    write_vis_fp32(writer, st, "aligner.w1.bias");
    write_vis_fp8m_or_bf16(writer, st, "aligner.w2.weight", cb, dev);
    write_vis_fp32(writer, st, "aligner.w2.bias");
    write_vis_fp32(writer, st, "image_start");
    write_vis_fp32(writer, st, "image_newline");
    write_vis_fp32(writer, st, "image_end");
}

} // namespace roq
