// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/lfm_config.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace roq {

namespace {

struct LfmTierRecipe {
    Tier        tier;
    std::string suffix;
    Codec       embed_codec;   // tied embed_tokens / lm_head
    Codec       attn_codec;    // Q/K/V/O
    Codec       conv_codec;    // ShortConv in_proj & out_proj
    Codec       ffn_edge;      // Dense edge layers (0, 1, L-2, L-1)
    Codec       ffn_mid;       // Dense middle layers
    Codec       moe_codec;     // Routed MoE experts (LFM2-MoE)
    bool        is_v4 = false;
};

LfmTierRecipe get_lfm_recipe(const std::string& name) {
    if (name == "v4-pro") {
        return {Tier::PRO, "v4-pro",
                Codec::ROQ_FT60, Codec::ROQ_FT50, Codec::ROQ_FT50,
                Codec::ROQ_FT50, Codec::ROQ_FT40, Codec::ROQ_FT40, true};
    } else if (name == "v4-turbo") {
        return {Tier::PRO, "v4-turbo",
                Codec::ROQ_FT50, Codec::ROQ_FT40, Codec::ROQ_FT40,
                Codec::ROQ_FT40, Codec::ROQ_FT35, Codec::ROQ_FT35, true};
    } else if (name == "v4-ultra") {
        return {Tier::ULTRA, "v4-ultra",
                Codec::ROQ_FT40, Codec::ROQ_FT35, Codec::ROQ_FT35,
                Codec::ROQ_FT35, Codec::ROQ_FT25, Codec::ROQ_FT20, true};
    } else if (name == "v4-nano") {
        return {Tier::ULTRA, "v4-nano",
                Codec::ROQ_FT35, Codec::ROQ_FT25, Codec::ROQ_FT25,
                Codec::ROQ_FT25, Codec::ROQ_FT20, Codec::ROQ_FT175, true};
    } else if (name == "max") {
        return {Tier::MAX, "max",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, false};
    } else if (name == "pro") {
        return {Tier::PRO, "pro",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4,
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L3, false};
    } else if (name == "turbo") {
        return {Tier::PRO, "turbo",
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, false};
    } else if (name == "ultra") {
        return {Tier::ULTRA, "ultra",
                Codec::ROQ_L4_NF4, Codec::ROQ_L3, Codec::ROQ_L3,
                Codec::ROQ_L3, Codec::ROQ_QT25, Codec::ROQ_QT20, false};
    }
    throw std::runtime_error("Unknown LFM tier: " + name +
                             " (expected v4-pro, v4-turbo, v4-ultra, v4-nano, max, pro, turbo, ultra)");
}

std::string slugify_lfm_name(const std::string& model_name) {
    std::string out;
    for (char c : model_name) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '.') {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        } else {
            if (!out.empty() && out.back() != '-') out.push_back('-');
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out;
}

std::vector<uint8_t> quantize_2d_lfm(const float* fp32, int rows, int cols, Codec codec,
                                     uint32_t seed, bool allow_out_rht,
                                     const DeviceCodebooks& dev_cb, int gpu_id,
                                     uint32_t& out_flags) {
    out_flags = TENSOR_FLAG_NONE;
    if (codec == Codec::BF16 || (cols % 128 != 0)) {
        std::vector<uint16_t> bf(static_cast<size_t>(rows) * cols);
        for (size_t i = 0; i < bf.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &fp32[i], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            bf[i] = static_cast<uint16_t>(u >> 16);
        }
        std::vector<uint8_t> bytes(bf.size() * 2);
        std::memcpy(bytes.data(), bf.data(), bytes.size());
        return bytes;
    }
    if (is_ft_codec(codec)) {
        uint32_t in_s = seed;
        uint32_t out_s = (allow_out_rht && seed != 0u && (rows % 128 == 0)) ? ft_out_seed(seed) : 0u;
        if (in_s != 0u) out_flags |= TENSOR_FLAG_FWHT_IN;
        if (out_s != 0u) out_flags |= TENSOR_FLAG_FWHT_OUT;
        return quantize_matrix_ft_fast_gpu(fp32, rows, cols, codec, in_s, out_s, gpu_id);
    }
    if (seed != 0u && codec != Codec::ROQ_FP8M) out_flags |= TENSOR_FLAG_FWHT_IN;
    uint32_t eff_seed = (codec == Codec::ROQ_FP8M) ? 0u : seed;
    if (is_qt_codec(codec) || codec == Codec::ROQ_T158) {
        return quantize_matrix_qt_gptq_gpu(fp32, nullptr, nullptr, rows, cols, codec, eff_seed, dev_cb, gpu_id);
    }
    return quantize_matrix_gpu(fp32, nullptr, rows, cols, codec, eff_seed, dev_cb, gpu_id);
}

void write_st_vec_fp32(RoqWriter& w, const SafeTensorsDir& st, const std::string& src_name,
                       const std::string& dst_name) {
    auto v = st.read_as_fp32(src_name);
    const auto& ti = st.info(src_name);
    std::vector<uint64_t> sh;
    for (auto d : ti.shape) sh.push_back(static_cast<uint64_t>(d));
    w.add_tensor(dst_name, Codec::FP32, sh, v.data(), v.size() * sizeof(float), 0, TENSOR_FLAG_NONE);
}

void write_st_mat_fp8m(RoqWriter& w, const SafeTensorsDir& st, const std::string& src_name,
                       const std::string& dst_name, const DeviceCodebooks& cb, int gpu_id,
                       int ov_rows = 0, int ov_cols = 0, bool force_bf16 = false) {
    const auto& ti = st.info(src_name);
    int rows = (ov_rows > 0) ? ov_rows : static_cast<int>(ti.shape[0]);
    int cols = (ov_cols > 0) ? ov_cols : static_cast<int>(ti.shape[1]);
    if (!force_bf16 && (cols % 128 == 0)) {
        auto fp = st.read_as_fp32(src_name);
        auto payload = quantize_matrix_gpu(fp.data(), nullptr, rows, cols, Codec::ROQ_FP8M, 0, cb, gpu_id);
        w.add_tensor(dst_name, Codec::ROQ_FP8M, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                     payload.data(), payload.size(), 0, TENSOR_FLAG_NONE);
    } else {
        auto bf = st.read_as_bf16(src_name);
        w.add_tensor(dst_name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                     bf.data(), bf.size() * sizeof(uint16_t), 0, TENSOR_FLAG_NONE);
    }
}

void pack_lfm3_vision(RoqWriter& w, const SafeTensorsDir& st, const LfmVisionConfig& vc,
                      const DeviceCodebooks& cb, int gpu_id) {
    printf("  Packing LFM3-VL 14L Vision Tower (ROQ-FP8M)...\n");
    write_st_mat_fp8m(w, st, "model.vision_tower.patchifier.weight", "model.vision_tower.patchifier.weight", cb, gpu_id);
    write_st_vec_fp32(w, st, "model.vision_tower.embedding_norm.weight", "model.vision_tower.embedding_norm.weight");
    for (int i = 0; i < vc.num_hidden_layers; ++i) {
        std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        bool is_attn = (i < static_cast<int>(vc.layer_types.size()) && vc.layer_types[i] != LfmLayerKind::CONV);
        write_st_vec_fp32(w, st, p + "operator_norm.weight", p + "operator_norm.weight");
        write_st_vec_fp32(w, st, p + "ffn_norm.weight", p + "ffn_norm.weight");
        if (is_attn) {
            write_st_mat_fp8m(w, st, p + "self_attn.q_proj.weight",   p + "self_attn.q_proj.weight",   cb, gpu_id);
            write_st_mat_fp8m(w, st, p + "self_attn.k_proj.weight",   p + "self_attn.k_proj.weight",   cb, gpu_id);
            write_st_mat_fp8m(w, st, p + "self_attn.v_proj.weight",   p + "self_attn.v_proj.weight",   cb, gpu_id);
            write_st_mat_fp8m(w, st, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.weight", cb, gpu_id);
            write_st_vec_fp32(w, st, p + "self_attn.q_layernorm.weight", p + "self_attn.q_layernorm.weight");
            write_st_vec_fp32(w, st, p + "self_attn.k_layernorm.weight", p + "self_attn.k_layernorm.weight");
        } else {
            write_st_mat_fp8m(w, st, p + "conv.in_proj.weight", p + "conv.in_proj.weight", cb, gpu_id);
            write_st_vec_fp32(w, st, p + "conv.spatial_conv.weight", p + "conv.spatial_conv.weight");
            write_st_mat_fp8m(w, st, p + "conv.out_proj.weight", p + "conv.out_proj.weight", cb, gpu_id);
        }
        write_st_mat_fp8m(w, st, p + "feed_forward.w1.weight", p + "feed_forward.w1.weight", cb, gpu_id);
        write_st_mat_fp8m(w, st, p + "feed_forward.w3.weight", p + "feed_forward.w3.weight", cb, gpu_id);
        write_st_mat_fp8m(w, st, p + "feed_forward.w2.weight", p + "feed_forward.w2.weight", cb, gpu_id);
    }
    write_st_vec_fp32(w, st, "model.multi_modal_projector.layer_norm.weight", "model.multi_modal_projector.layer_norm.weight");
    write_st_vec_fp32(w, st, "model.multi_modal_projector.layer_norm.bias",   "model.multi_modal_projector.layer_norm.bias");
    write_st_mat_fp8m(w, st, "model.multi_modal_projector.linear_1.weight",   "model.multi_modal_projector.linear_1.weight", cb, gpu_id);
    if (st.has_tensor("model.multi_modal_projector.linear_1.bias"))
        write_st_vec_fp32(w, st, "model.multi_modal_projector.linear_1.bias", "model.multi_modal_projector.linear_1.bias");
    write_st_mat_fp8m(w, st, "model.multi_modal_projector.linear_2.weight",   "model.multi_modal_projector.linear_2.weight", cb, gpu_id);
    if (st.has_tensor("model.multi_modal_projector.linear_2.bias"))
        write_st_vec_fp32(w, st, "model.multi_modal_projector.linear_2.bias", "model.multi_modal_projector.linear_2.bias");
}

void pack_siglip2_vision(RoqWriter& w, const SafeTensorsDir& st, const LfmVisionConfig& vc,
                         const DeviceCodebooks& cb, int gpu_id) {
    printf("  Packing SigLIP2 27L Vision Tower (ROQ-FP8M)...\n");
    int pdim = 3 * vc.patch_size * vc.patch_size;
    write_st_mat_fp8m(w, st, "model.vision_tower.vision_model.embeddings.patch_embedding.weight",
                      "model.vision_tower.vision_model.embeddings.patch_embedding.weight", cb, gpu_id, vc.hidden_size, pdim);
    if (st.has_tensor("model.vision_tower.vision_model.embeddings.patch_embedding.bias"))
        write_st_vec_fp32(w, st, "model.vision_tower.vision_model.embeddings.patch_embedding.bias",
                          "model.vision_tower.vision_model.embeddings.patch_embedding.bias");
    if (st.has_tensor("model.vision_tower.vision_model.embeddings.position_embedding.weight"))
        write_st_vec_fp32(w, st, "model.vision_tower.vision_model.embeddings.position_embedding.weight",
                          "model.vision_tower.vision_model.embeddings.position_embedding.weight");
    for (int i = 0; i < vc.num_hidden_layers; ++i) {
        std::string p = "model.vision_tower.vision_model.encoder.layers." + std::to_string(i) + ".";
        write_st_vec_fp32(w, st, p + "layer_norm1.weight", p + "layer_norm1.weight");
        write_st_vec_fp32(w, st, p + "layer_norm1.bias",   p + "layer_norm1.bias");
        write_st_vec_fp32(w, st, p + "layer_norm2.weight", p + "layer_norm2.weight");
        write_st_vec_fp32(w, st, p + "layer_norm2.bias",   p + "layer_norm2.bias");
        for (const char* k : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
            std::string base = p + k;
            bool force_bf16 = (std::string(k) == "mlp.fc2");
            write_st_mat_fp8m(w, st, base + ".weight", base + ".weight", cb, gpu_id, 0, 0, force_bf16);
            if (st.has_tensor(base + ".bias")) write_st_vec_fp32(w, st, base + ".bias", base + ".bias");
        }
    }
    write_st_vec_fp32(w, st, "model.vision_tower.vision_model.post_layernorm.weight", "model.vision_tower.vision_model.post_layernorm.weight");
    write_st_vec_fp32(w, st, "model.vision_tower.vision_model.post_layernorm.bias",   "model.vision_tower.vision_model.post_layernorm.bias");
    if (st.has_tensor("model.multi_modal_projector.layer_norm.weight")) {
        write_st_vec_fp32(w, st, "model.multi_modal_projector.layer_norm.weight", "model.multi_modal_projector.layer_norm.weight");
        write_st_vec_fp32(w, st, "model.multi_modal_projector.layer_norm.bias",   "model.multi_modal_projector.layer_norm.bias");
    }
    write_st_mat_fp8m(w, st, "model.multi_modal_projector.linear_1.weight", "model.multi_modal_projector.linear_1.weight", cb, gpu_id);
    if (st.has_tensor("model.multi_modal_projector.linear_1.bias"))
        write_st_vec_fp32(w, st, "model.multi_modal_projector.linear_1.bias", "model.multi_modal_projector.linear_1.bias");
    write_st_mat_fp8m(w, st, "model.multi_modal_projector.linear_2.weight", "model.multi_modal_projector.linear_2.weight", cb, gpu_id);
    if (st.has_tensor("model.multi_modal_projector.linear_2.bias"))
        write_st_vec_fp32(w, st, "model.multi_modal_projector.linear_2.bias", "model.multi_modal_projector.linear_2.bias");
}

void pack_lfm3_audio(RoqWriter& w, const SafeTensorsDir& st, const LfmAudioEncoderConfig& ac,
                     const DeviceCodebooks& cb, int gpu_id) {
    printf("  Packing LFM3-Omni Audio Input Encoder (17L LFM2 ROQ-FP8M)...\n");
    for (const char* k : {"conv_in.weight", "conv_in.bias", "conv_mid.weight", "conv_mid.bias",
                          "lin_mid.weight", "lin_mid.bias", "conv_end.weight", "conv_end.bias",
                          "lin_end.weight", "lin_end.bias", "lin_out.bias"}) {
        std::string n = std::string("model.audio_encoder.downsample.") + k;
        write_st_vec_fp32(w, st, n, n);
    }
    write_st_mat_fp8m(w, st, "model.audio_encoder.downsample.lin_out.weight",
                      "model.audio_encoder.downsample.lin_out.weight", cb, gpu_id,
                      ac.hidden_size, ac.conv_channels * (ac.num_mel_bins / 8));
    for (int i = 0; i < ac.num_hidden_layers; ++i) {
        std::string p = "model.audio_encoder.lfm.layers." + std::to_string(i) + ".";
        bool is_attn = (i < static_cast<int>(ac.layer_types.size()) && ac.layer_types[i] != LfmLayerKind::CONV);
        write_st_vec_fp32(w, st, p + "operator_norm.weight", p + "operator_norm.weight");
        write_st_vec_fp32(w, st, p + "ffn_norm.weight", p + "ffn_norm.weight");
        if (is_attn) {
            write_st_mat_fp8m(w, st, p + "self_attn.q_proj.weight",   p + "self_attn.q_proj.weight",   cb, gpu_id);
            write_st_mat_fp8m(w, st, p + "self_attn.k_proj.weight",   p + "self_attn.k_proj.weight",   cb, gpu_id);
            write_st_mat_fp8m(w, st, p + "self_attn.v_proj.weight",   p + "self_attn.v_proj.weight",   cb, gpu_id);
            write_st_mat_fp8m(w, st, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.weight", cb, gpu_id);
            write_st_vec_fp32(w, st, p + "self_attn.q_layernorm.weight", p + "self_attn.q_layernorm.weight");
            write_st_vec_fp32(w, st, p + "self_attn.k_layernorm.weight", p + "self_attn.k_layernorm.weight");
        } else {
            write_st_mat_fp8m(w, st, p + "conv.in_proj.weight", p + "conv.in_proj.weight", cb, gpu_id);
            write_st_vec_fp32(w, st, p + "conv.conv.weight", p + "conv.conv.weight");
            write_st_mat_fp8m(w, st, p + "conv.out_proj.weight", p + "conv.out_proj.weight", cb, gpu_id);
        }
        write_st_mat_fp8m(w, st, p + "feed_forward.w1.weight", p + "feed_forward.w1.weight", cb, gpu_id);
        write_st_mat_fp8m(w, st, p + "feed_forward.w3.weight", p + "feed_forward.w3.weight", cb, gpu_id);
        write_st_mat_fp8m(w, st, p + "feed_forward.w2.weight", p + "feed_forward.w2.weight", cb, gpu_id);
    }
    write_st_vec_fp32(w, st, "model.audio_encoder.lfm.embedding_norm.weight", "model.audio_encoder.lfm.embedding_norm.weight");
    write_st_vec_fp32(w, st, "model.audio_projector.layer_norm.weight", "model.audio_projector.layer_norm.weight");
    write_st_vec_fp32(w, st, "model.audio_projector.layer_norm.bias",   "model.audio_projector.layer_norm.bias");
    write_st_mat_fp8m(w, st, "model.audio_projector.linear_1.weight",   "model.audio_projector.linear_1.weight", cb, gpu_id);
    write_st_vec_fp32(w, st, "model.audio_projector.linear_1.bias",     "model.audio_projector.linear_1.bias");
    write_st_mat_fp8m(w, st, "model.audio_projector.linear_2.weight",   "model.audio_projector.linear_2.weight", cb, gpu_id);
    write_st_vec_fp32(w, st, "model.audio_projector.linear_2.bias",     "model.audio_projector.linear_2.bias");
}

void pack_lfm3_speech_out(RoqWriter& w, const SafeTensorsDir& st, const std::string& input_dir,
                          const LfmAudioOutConfig& ao, const DeviceCodebooks& cb, int gpu_id) {
    printf("  Packing LFM3-Omni Speech Output (Depth Decoder + LiquidCodec 24kHz)...\n");
    write_st_mat_fp8m(w, st, "model.codebook_embedding.weight", "model.codebook_embedding.weight", cb, gpu_id, 0, 0, true);
    write_st_mat_fp8m(w, st, "model.depth_decoder.depth_linear.weight", "model.depth_decoder.depth_linear.weight", cb, gpu_id, 0, 0, true);
    write_st_vec_fp32(w, st, "model.depth_decoder.depth_linear.bias",   "model.depth_decoder.depth_linear.bias");
    write_st_vec_fp32(w, st, "model.depth_decoder.mask_embedding",      "model.depth_decoder.mask_embedding");
    for (int i = 0; i < ao.depth_num_layers; ++i) {
        std::string p = "model.depth_decoder.model.layers." + std::to_string(i) + ".";
        write_st_vec_fp32(w, st, p + "operator_norm.weight", p + "operator_norm.weight");
        write_st_vec_fp32(w, st, p + "ffn_norm.weight",      p + "ffn_norm.weight");
        for (const char* k : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                              "self_attn.o_proj.weight", "self_attn.gate_proj.weight",
                              "feed_forward.w1.weight", "feed_forward.w3.weight", "feed_forward.w2.weight"}) {
            write_st_mat_fp8m(w, st, p + k, p + k, cb, gpu_id, 0, 0, true);
        }
        write_st_vec_fp32(w, st, p + "self_attn.q_norm.weight", p + "self_attn.q_norm.weight");
        write_st_vec_fp32(w, st, p + "self_attn.k_norm.weight", p + "self_attn.k_norm.weight");
    }
    write_st_vec_fp32(w, st, "model.depth_decoder.model.embedding_norm.weight", "model.depth_decoder.model.embedding_norm.weight");
    for (int c = 0; c < ao.num_codebooks; ++c) {
        std::string p = "model.depth_decoder.depth_embeddings." + std::to_string(c) + ".";
        write_st_mat_fp8m(w, st, p + "embedding.weight", p + "embedding.weight", cb, gpu_id, 0, 0, true);
        write_st_vec_fp32(w, st, p + "embedding_norm.weight", p + "embedding_norm.weight");
    }

    fs::path atok = fs::path(input_dir) / "audio_tokenizer";
    if (fs::exists(atok / "model.safetensors")) {
        SafeTensorsDir cst(atok.string());
        write_st_mat_fp8m(w, cst, "quantizer.project_out.weight", "audio_codec.quantizer.project_out.weight", cb, gpu_id, 0, 0, true);
        write_st_vec_fp32(w, cst, "quantizer.project_out.bias",   "audio_codec.quantizer.project_out.bias");
        write_st_mat_fp8m(w, cst, "from_quantizer.weight",        "audio_codec.from_quantizer.weight", cb, gpu_id, 0, 0, true);
        write_st_vec_fp32(w, cst, "from_quantizer.bias",          "audio_codec.from_quantizer.bias");
        for (int i = 0; i < 8; ++i) {
            std::string sp = "decoder.lfm.layers." + std::to_string(i) + ".";
            std::string dp = "audio_codec." + sp;
            bool is_attn = (i == 2 || i == 4 || i == 6);
            write_st_vec_fp32(w, cst, sp + "operator_norm.weight",      dp + "operator_norm.weight");
            write_st_vec_fp32(w, cst, sp + "post_operator_norm.weight", dp + "post_operator_norm.weight");
            write_st_vec_fp32(w, cst, sp + "ffn_norm.weight",           dp + "ffn_norm.weight");
            write_st_vec_fp32(w, cst, sp + "post_ffn_norm.weight",      dp + "post_ffn_norm.weight");
            if (is_attn) {
                for (const char* k : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                                      "self_attn.o_proj.weight", "self_attn.gate_proj.weight"}) {
                    write_st_mat_fp8m(w, cst, sp + k, dp + k, cb, gpu_id, 0, 0, true);
                }
                write_st_vec_fp32(w, cst, sp + "self_attn.q_norm.weight", dp + "self_attn.q_norm.weight");
                write_st_vec_fp32(w, cst, sp + "self_attn.k_norm.weight", dp + "self_attn.k_norm.weight");
            } else {
                write_st_mat_fp8m(w, cst, sp + "conv.in_proj.weight",  dp + "conv.in_proj.weight",  cb, gpu_id, 0, 0, true);
                write_st_vec_fp32(w, cst, sp + "conv.conv.weight",     dp + "conv.conv.weight");
                write_st_mat_fp8m(w, cst, sp + "conv.out_proj.weight", dp + "conv.out_proj.weight", cb, gpu_id, 0, 0, true);
            }
            for (const char* k : {"feed_forward.w1.weight", "feed_forward.w3.weight", "feed_forward.w2.weight"}) {
                write_st_mat_fp8m(w, cst, sp + k, dp + k, cb, gpu_id, 0, 0, true);
            }
        }
        write_st_vec_fp32(w, cst, "decoder.lfm.embedding_norm.weight", "audio_codec.decoder.lfm.embedding_norm.weight");
        write_st_mat_fp8m(w, cst, "decoder.lin.weight",                "audio_codec.decoder.lin.weight", cb, gpu_id, 0, 0, true);
        write_st_vec_fp32(w, cst, "decoder.lin.bias",                  "audio_codec.decoder.lin.bias");
        write_st_vec_fp32(w, cst, "decoder.istft.window",              "audio_codec.decoder.istft.window");
    }
}

} // namespace

int run_lfm_quantize(const std::string& input_dir, const std::string& output_dir,
                     const std::string& tiers_arg, int num_gpus,
                     bool include_vision) {
    auto t0 = std::chrono::steady_clock::now();
    LfmConfig cfg = LfmConfig::from_json_file(input_dir + "/config.json");
    SafeTensorsDir st(input_dir);
    std::string pfx = st.has_tensor("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    if (st.has_tensor(pfx + "layers.0.feed_forward.w1.weight")) {
        cfg.intermediate_size = static_cast<int>(st.info(pfx + "layers.0.feed_forward.w1.weight").shape[0]);
    }

    printf("=== ROQ LFM Multi-GPU Quantizer (%s | %s | L=%d H=%d I=%d%s) ===\n",
           cfg.is_lfm3 ? "LFM3" : "LFM2", cfg.model_name.c_str(),
           cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
           cfg.is_moe ? (" MoE " + std::to_string(cfg.num_experts) + "E").c_str() : " Dense");

    // Exact bitwise dead-neuron audit on MoE models (informational + lossless audit)
    if (cfg.is_moe && cfg.num_experts > 0) {
        size_t dead_neurons = 0, total_neurons = 0;
        int Im = cfg.moe_intermediate_size;
        for (int i = cfg.num_dense_layers; i < cfg.num_hidden_layers; ++i) {
            std::string lp = pfx + "layers." + std::to_string(i) + ".feed_forward.experts.";
            for (int e = 0; e < cfg.num_experts; ++e) {
                auto w1 = st.read_as_bf16(lp + std::to_string(e) + ".w1.weight");
                auto w3 = st.read_as_bf16(lp + std::to_string(e) + ".w3.weight");
                for (int r = 0; r < Im; ++r) {
                    bool z1 = true, z3 = true;
                    const uint16_t* p1 = w1.data() + static_cast<size_t>(r) * cfg.hidden_size;
                    const uint16_t* p3 = w3.data() + static_cast<size_t>(r) * cfg.hidden_size;
                    for (int c = 0; c < cfg.hidden_size; ++c) {
                        if ((p1[c] & 0x7FFFu) != 0) { z1 = false; break; }
                    }
                    for (int c = 0; c < cfg.hidden_size; ++c) {
                        if ((p3[c] & 0x7FFFu) != 0) { z3 = false; break; }
                    }
                    if (z1 || z3) ++dead_neurons;
                    ++total_neurons;
                }
            }
        }
        printf("Dead-neuron audit: %zu / %zu (%.3f%%)\n",
               dead_neurons, total_neurons, total_neurons ? (100.0 * dead_neurons / total_neurons) : 0.0);
    }

    CodebookBundle cb_host = build_universal_codebooks();
    DeviceCodebooks dev_cb[2];
    for (int g = 0; g < num_gpus; ++g) dev_cb[g].upload(cb_host, g);

    std::vector<std::string> tiers;
    {
        std::stringstream ss(tiers_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) tiers.push_back(tok);
    }

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int hd = cfg.head_dim;
    const std::string slug = slugify_lfm_name(cfg.model_name);

    for (const auto& tname : tiers) {
        auto rec = get_lfm_recipe(tname);
        std::string out_path = (fs::path(output_dir) / (slug + "-" + rec.suffix + ".roq")).string();
        printf("\n--- Quantizing tier '%s' -> %s ---\n", tname.c_str(), out_path.c_str());

        bool pack_vis = include_vision && cfg.vision.present &&
                        ((cfg.vision.is_lfm3_vl && st.has_tensor("model.vision_tower.patchifier.weight")) ||
                         (!cfg.vision.is_lfm3_vl && st.has_tensor("model.vision_tower.vision_model.embeddings.patch_embedding.weight")));
        bool pack_aud = include_vision && cfg.audio_enc.present &&
                        st.has_tensor("model.audio_encoder.downsample.conv_in.weight");
        bool pack_spk = include_vision && cfg.audio_out.present &&
                        st.has_tensor("model.depth_decoder.depth_linear.weight");

        uint32_t hdr_flags = ROQ_FLAG_GFX1201_SWIZZLED | ROQ_FLAG_HAS_CODEBOOKS | ROQ_FLAG_QT_V2;
        if (pack_vis) hdr_flags |= ROQ_FLAG_HAS_VISION;
        if (pack_aud) hdr_flags |= ROQ_FLAG_HAS_AUDIO;
        if (pack_spk) hdr_flags |= ROQ_FLAG_HAS_AUDIO_OUT;

        RoqWriter writer(out_path, rec.tier, hdr_flags);
        writer.set_metadata_json(cfg.to_metadata_json(rec.suffix));
        writer.set_codebooks(cb_host);

        // 1. Embeddings (tied lm_head) + final norm — parallelized across both GPUs by row-halves!
        {
            auto emb_fp = st.read_as_fp32(pfx + "embed_tokens.weight");
            uint32_t fl = 0;
            uint32_t seed = 0x1F3E0001u;
            // For tied embeddings, disable out_fwht_seed so embed_lookup reads raw rows directly!
            std::vector<uint8_t> payload;
            if (num_gpus >= 2 && (cfg.vocab_size % 256 == 0)) {
                int half = cfg.vocab_size / 2;
                std::vector<uint8_t> p0, p1;
                uint32_t fl0 = 0, fl1 = 0;
                std::thread t0([&]() { p0 = quantize_2d_lfm(emb_fp.data(), half, H, rec.embed_codec, seed, false, dev_cb[0], 0, fl0); });
                std::thread t1([&]() { p1 = quantize_2d_lfm(emb_fp.data() + static_cast<size_t>(half) * H, half, H, rec.embed_codec, seed, false, dev_cb[1], 1, fl1); });
                t0.join(); t1.join();
                fl = fl0;
                size_t hdr_h = row_scales_padded_bytes(half, rec.embed_codec);
                size_t hdr_f = row_scales_padded_bytes(cfg.vocab_size, rec.embed_codec);
                size_t b0 = p0.size() - hdr_h, b1 = p1.size() - hdr_h;
                payload.assign(hdr_f + b0 + b1, 0);
                if (hdr_f > 0) {
                    std::memcpy(payload.data(), p0.data(), static_cast<size_t>(half) * 4);
                    std::memcpy(payload.data() + static_cast<size_t>(half) * 4, p1.data(), static_cast<size_t>(half) * 4);
                }
                std::memcpy(payload.data() + hdr_f, p0.data() + hdr_h, b0);
                std::memcpy(payload.data() + hdr_f + b0, p1.data() + hdr_h, b1);
            } else {
                payload = quantize_2d_lfm(emb_fp.data(), cfg.vocab_size, H, rec.embed_codec, seed, false,
                                          dev_cb[0], 0, fl);
            }
            writer.add_tensor("model.embed_tokens.weight", rec.embed_codec,
                              {static_cast<uint64_t>(cfg.vocab_size), static_cast<uint64_t>(H)},
                              payload.data(), payload.size(), (rec.embed_codec == Codec::ROQ_FP8M) ? 0u : seed, fl);
            if (!cfg.tie_word_embeddings && st.has_tensor("lm_head.weight")) {
                auto lm_fp = st.read_as_fp32("lm_head.weight");
                uint32_t lfl = 0;
                uint32_t lseed = 0x1F3E0002u;
                auto lp = quantize_2d_lfm(lm_fp.data(), cfg.vocab_size, H, rec.embed_codec, lseed, true,
                                          dev_cb[0], 0, lfl);
                writer.add_tensor("lm_head.weight", rec.embed_codec,
                                  {static_cast<uint64_t>(cfg.vocab_size), static_cast<uint64_t>(H)},
                                  lp.data(), lp.size(), (rec.embed_codec == Codec::ROQ_FP8M) ? 0u : lseed, lfl);
            }
            write_st_vec_fp32(writer, st, pfx + "embedding_norm.weight", "model.embedding_norm.weight");
        }

        // 2. Backbone layers (0 .. L-1)
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string sp = pfx + "layers." + std::to_string(i) + ".";
            std::string dp = "model.layers." + std::to_string(i) + ".";
            bool is_edge = (i < 2 || i >= cfg.num_hidden_layers - 2);
            uint32_t base_s = 0x1F300000u + static_cast<uint32_t>(i) * 256u;

            write_st_vec_fp32(writer, st, sp + "operator_norm.weight", dp + "operator_norm.weight");
            write_st_vec_fp32(writer, st, sp + "ffn_norm.weight",      dp + "ffn_norm.weight");
            if (cfg.use_sandwich_norm && st.has_tensor(sp + "post_operator_norm.weight")) {
                write_st_vec_fp32(writer, st, sp + "post_operator_norm.weight", dp + "post_operator_norm.weight");
                write_st_vec_fp32(writer, st, sp + "post_ffn_norm.weight",      dp + "post_ffn_norm.weight");
            }

            if (cfg.layer_types[i] == LfmLayerKind::CONV) {
                uint32_t f1 = 0, f2 = 0;
                auto in_fp = st.read_as_fp32(sp + "conv.in_proj.weight");
                auto out_fp = st.read_as_fp32(sp + "conv.out_proj.weight");
                std::vector<uint8_t> p1, p2;
                if (num_gpus >= 2) {
                    std::thread t0([&]() { p1 = quantize_2d_lfm(in_fp.data(), 3 * H, H, rec.conv_codec, base_s + 1, true, dev_cb[0], 0, f1); });
                    std::thread t1([&]() { p2 = quantize_2d_lfm(out_fp.data(), H, H, rec.conv_codec, base_s + 2, true, dev_cb[1], 1, f2); });
                    t0.join(); t1.join();
                } else {
                    p1 = quantize_2d_lfm(in_fp.data(), 3 * H, H, rec.conv_codec, base_s + 1, true, dev_cb[0], 0, f1);
                    p2 = quantize_2d_lfm(out_fp.data(), H, H, rec.conv_codec, base_s + 2, true, dev_cb[0], 0, f2);
                }
                writer.add_tensor(dp + "conv.in_proj.weight", rec.conv_codec,
                                  {static_cast<uint64_t>(3 * H), static_cast<uint64_t>(H)},
                                  p1.data(), p1.size(), (rec.conv_codec == Codec::ROQ_FP8M) ? 0u : (base_s + 1), f1);

                write_st_vec_fp32(writer, st, sp + "conv.conv.weight", dp + "conv.conv.weight");
                if (cfg.conv_bias && st.has_tensor(sp + "conv.conv.bias")) {
                    write_st_vec_fp32(writer, st, sp + "conv.conv.bias", dp + "conv.conv.bias");
                }

                writer.add_tensor(dp + "conv.out_proj.weight", rec.conv_codec,
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(H)},
                                  p2.data(), p2.size(), (rec.conv_codec == Codec::ROQ_FP8M) ? 0u : (base_s + 2), f2);
            } else {
                // Share the same hadamard_seed for Q/K/V so load_roq fuses QKV cleanly!
                uint32_t qkv_s = base_s + 11;
                uint32_t fq = 0, fk = 0, fv = 0, fo = 0;
                int q_dim = cfg.num_attention_heads * hd;
                int kv_dim = cfg.num_key_value_heads * hd;

                std::string op_k = st.has_tensor(sp + "self_attn.o_proj.weight") ? "self_attn.o_proj.weight" : "self_attn.out_proj.weight";
                auto q_fp = st.read_as_fp32(sp + "self_attn.q_proj.weight");
                auto k_fp = st.read_as_fp32(sp + "self_attn.k_proj.weight");
                auto v_fp = st.read_as_fp32(sp + "self_attn.v_proj.weight");
                auto o_fp = st.read_as_fp32(sp + op_k);
                std::vector<uint8_t> pq, pk, pv, po;
                if (num_gpus >= 2) {
                    std::thread t0([&]() {
                        pq = quantize_2d_lfm(q_fp.data(), q_dim, H, rec.attn_codec, qkv_s, true, dev_cb[0], 0, fq);
                        pk = quantize_2d_lfm(k_fp.data(), kv_dim, H, rec.attn_codec, qkv_s, true, dev_cb[0], 0, fk);
                    });
                    std::thread t1([&]() {
                        pv = quantize_2d_lfm(v_fp.data(), kv_dim, H, rec.attn_codec, qkv_s, true, dev_cb[1], 1, fv);
                        po = quantize_2d_lfm(o_fp.data(), H, q_dim, rec.attn_codec, base_s + 14, true, dev_cb[1], 1, fo);
                    });
                    t0.join(); t1.join();
                } else {
                    pq = quantize_2d_lfm(q_fp.data(), q_dim, H, rec.attn_codec, qkv_s, true, dev_cb[0], 0, fq);
                    pk = quantize_2d_lfm(k_fp.data(), kv_dim, H, rec.attn_codec, qkv_s, true, dev_cb[0], 0, fk);
                    pv = quantize_2d_lfm(v_fp.data(), kv_dim, H, rec.attn_codec, qkv_s, true, dev_cb[0], 0, fv);
                    po = quantize_2d_lfm(o_fp.data(), H, q_dim, rec.attn_codec, base_s + 14, true, dev_cb[0], 0, fo);
                }
                uint32_t eff_qkv_s = (rec.attn_codec == Codec::ROQ_FP8M) ? 0u : qkv_s;
                writer.add_tensor(dp + "self_attn.q_proj.weight", rec.attn_codec,
                                  {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(H)}, pq.data(), pq.size(), eff_qkv_s, fq);
                writer.add_tensor(dp + "self_attn.k_proj.weight", rec.attn_codec,
                                  {static_cast<uint64_t>(kv_dim), static_cast<uint64_t>(H)}, pk.data(), pk.size(), eff_qkv_s, fk);
                writer.add_tensor(dp + "self_attn.v_proj.weight", rec.attn_codec,
                                  {static_cast<uint64_t>(kv_dim), static_cast<uint64_t>(H)}, pv.data(), pv.size(), eff_qkv_s, fv);

                std::string qn_k = st.has_tensor(sp + "self_attn.q_norm.weight") ? "self_attn.q_norm.weight" : "self_attn.q_layernorm.weight";
                std::string kn_k = st.has_tensor(sp + "self_attn.k_norm.weight") ? "self_attn.k_norm.weight" : "self_attn.k_layernorm.weight";
                write_st_vec_fp32(writer, st, sp + qn_k, dp + "self_attn.q_norm.weight");
                write_st_vec_fp32(writer, st, sp + kn_k, dp + "self_attn.k_norm.weight");

                if (st.has_tensor(sp + "self_attn.gate_proj.weight")) {
                    // Tiny [16, 2048] per-head gate -> keep exact BF16 (64 KB)
                    auto g_bf = st.read_as_bf16(sp + "self_attn.gate_proj.weight");
                    writer.add_tensor(dp + "self_attn.gate_proj.weight", Codec::BF16,
                                      {static_cast<uint64_t>(cfg.num_attention_heads), static_cast<uint64_t>(H)},
                                      g_bf.data(), g_bf.size() * 2, 0, TENSOR_FLAG_NONE);
                }

                writer.add_tensor(dp + "self_attn.o_proj.weight", rec.attn_codec,
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(q_dim)},
                                  po.data(), po.size(), (rec.attn_codec == Codec::ROQ_FP8M) ? 0u : (base_s + 14), fo);
            }

            if (cfg.is_moe_layer(i)) {
                // Router (tiny [E, H] BF16) + expert_bias (FP32)
                int E = cfg.num_experts;
                int Im = cfg.moe_intermediate_size;
                auto g_bf = st.read_as_bf16(sp + "feed_forward.gate.weight");
                writer.add_tensor(dp + "feed_forward.gate.weight", Codec::BF16,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(H)},
                                  g_bf.data(), g_bf.size() * 2, 0, TENSOR_FLAG_NONE);
                if (cfg.use_expert_bias && st.has_tensor(sp + "feed_forward.expert_bias")) {
                    write_st_vec_fp32(writer, st, sp + "feed_forward.expert_bias", dp + "feed_forward.expert_bias");
                }

                // Parallel dual-GPU expert quantization into stacked homogeneous [E, 2*Im, H] & [E, H, Im]
                Codec ec = rec.moe_codec;
                uint32_t gu_s = (ec == Codec::ROQ_FP8M) ? 0u : (base_s + 21);
                uint32_t dn_s = (ec == Codec::ROQ_FP8M) ? 0u : (base_s + 22);
                size_t per_gu = matrix_payload_bytes(2 * Im, H, ec);
                size_t per_dn = matrix_payload_bytes(H, Im, ec);
                std::vector<uint8_t> gu_all(static_cast<size_t>(E) * per_gu);
                std::vector<uint8_t> dn_all(static_cast<size_t>(E) * per_dn);
                uint32_t gu_flags = 0, dn_flags = 0;

                auto worker = [&](int gid) {
                    int e0 = (E * gid) / num_gpus;
                    int e1 = (E * (gid + 1)) / num_gpus;
                    std::vector<float> gu_fp(static_cast<size_t>(2 * Im) * H);
                    for (int e = e0; e < e1; ++e) {
                        std::string ep = sp + "feed_forward.experts." + std::to_string(e) + ".";
                        auto w1 = st.read_as_fp32(ep + "w1.weight");
                        auto w3 = st.read_as_fp32(ep + "w3.weight");
                        auto w2 = st.read_as_fp32(ep + "w2.weight");
                        std::memcpy(gu_fp.data(), w1.data(), w1.size() * sizeof(float));
                        std::memcpy(gu_fp.data() + w1.size(), w3.data(), w3.size() * sizeof(float));
                        uint32_t f_gu = 0, f_dn = 0;
                        auto q_gu = quantize_2d_lfm(gu_fp.data(), 2 * Im, H, ec, gu_s, true, dev_cb[gid], gid, f_gu);
                        auto q_dn = quantize_2d_lfm(w2.data(), H, Im, ec, dn_s, true, dev_cb[gid], gid, f_dn);
                        std::memcpy(gu_all.data() + static_cast<size_t>(e) * per_gu, q_gu.data(), q_gu.size());
                        std::memcpy(dn_all.data() + static_cast<size_t>(e) * per_dn, q_dn.data(), q_dn.size());
                        if (e == 0) { gu_flags = f_gu; dn_flags = f_dn; }
                    }
                };
                if (num_gpus >= 2) {
                    std::thread t0(worker, 0), t1(worker, 1);
                    t0.join(); t1.join();
                } else {
                    worker(0);
                }
                writer.add_tensor(dp + "feed_forward.experts.gate_up_proj", ec,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(2 * Im), static_cast<uint64_t>(H)},
                                  gu_all.data(), gu_all.size(), gu_s, gu_flags);
                writer.add_tensor(dp + "feed_forward.experts.down_proj", ec,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(H), static_cast<uint64_t>(Im)},
                                  dn_all.data(), dn_all.size(), dn_s, dn_flags);
            } else {
                Codec fc = is_edge ? rec.ffn_edge : rec.ffn_mid;
                uint32_t gu_s = base_s + 21;
                uint32_t dn_s = base_s + 22;
                uint32_t f1 = 0, f3 = 0, f2 = 0;
                auto w1 = st.read_as_fp32(sp + "feed_forward.w1.weight");
                auto w3 = st.read_as_fp32(sp + "feed_forward.w3.weight");
                auto w2 = st.read_as_fp32(sp + "feed_forward.w2.weight");
                std::vector<uint8_t> p1, p3, p2;
                if (num_gpus >= 2) {
                    std::thread t0([&]() {
                        p1 = quantize_2d_lfm(w1.data(), I, H, fc, gu_s, true, dev_cb[0], 0, f1);
                        p2 = quantize_2d_lfm(w2.data(), H, I, fc, dn_s, true, dev_cb[0], 0, f2);
                    });
                    std::thread t1([&]() {
                        p3 = quantize_2d_lfm(w3.data(), I, H, fc, gu_s, true, dev_cb[1], 1, f3);
                    });
                    t0.join(); t1.join();
                } else {
                    p1 = quantize_2d_lfm(w1.data(), I, H, fc, gu_s, true, dev_cb[0], 0, f1);
                    p3 = quantize_2d_lfm(w3.data(), I, H, fc, gu_s, true, dev_cb[0], 0, f3);
                    p2 = quantize_2d_lfm(w2.data(), H, I, fc, dn_s, true, dev_cb[0], 0, f2);
                }
                uint32_t eff_gu_s = (fc == Codec::ROQ_FP8M) ? 0u : gu_s;
                uint32_t eff_dn_s = (fc == Codec::ROQ_FP8M) ? 0u : dn_s;
                writer.add_tensor(dp + "feed_forward.w1.weight", fc, {static_cast<uint64_t>(I), static_cast<uint64_t>(H)},
                                  p1.data(), p1.size(), eff_gu_s, f1);
                writer.add_tensor(dp + "feed_forward.w3.weight", fc, {static_cast<uint64_t>(I), static_cast<uint64_t>(H)},
                                  p3.data(), p3.size(), eff_gu_s, f3);
                writer.add_tensor(dp + "feed_forward.w2.weight", fc, {static_cast<uint64_t>(H), static_cast<uint64_t>(I)},
                                  p2.data(), p2.size(), eff_dn_s, f2);
            }
            if ((i + 1) % 6 == 0 || i + 1 == cfg.num_hidden_layers) {
                printf("  Layer %d / %d quantized...\n", i + 1, cfg.num_hidden_layers);
            }
        }

        // 3. Optional Multimodal Packing (Vision, Audio Encoder, Speech Output + LiquidCodec)
        if (pack_vis) {
            if (cfg.vision.is_lfm3_vl) pack_lfm3_vision(writer, st, cfg.vision, dev_cb[0], 0);
            else                       pack_siglip2_vision(writer, st, cfg.vision, dev_cb[0], 0);
        }
        if (pack_aud) pack_lfm3_audio(writer, st, cfg.audio_enc, dev_cb[0], 0);
        if (pack_spk) pack_lfm3_speech_out(writer, st, input_dir, cfg.audio_out, dev_cb[0], 0);

        writer.finalize();
        double sz_gb = static_cast<double>(fs::file_size(out_path)) / 1e9;
        double sz_gib = static_cast<double>(fs::file_size(out_path)) / (1024.0 * 1024.0 * 1024.0);
        printf("  Wrote %s (%.2f GB / %.2f GiB)\n", out_path.c_str(), sz_gb, sz_gib);
    }

    for (int g = 0; g < num_gpus; ++g) dev_cb[g].free(g);
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("\nLFM quantization complete in %.1f s.\n", elapsed);
    return 0;
}

} // namespace roq
