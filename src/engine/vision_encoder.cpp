// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/vision.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace roq {

namespace {

float* upload_fp32_vec(const std::vector<float>& v, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* d = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d, v.size() * sizeof(float)));
    ROQ_HIP_CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    return d;
}

DeviceMatrix upload_raw_matrix(const void* ptr, size_t bytes, Codec codec, uint32_t seed, int rows, int cols, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.bytes = bytes;
    m.codec = codec;
    m.hadamard_seed = seed;
    m.rows = rows;
    m.cols = cols;
    ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, bytes));
    ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, ptr, bytes, hipMemcpyHostToDevice));
    return m;
}

} // namespace

void VisionWeightsGPU::free_all() {
    if (!present) return;
    (void)hipSetDevice(device_id);
    auto ff = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    patch_embed_w_sum.free_on(device_id);
    ff(d_patch_embed_b);
    ff(d_pos_embed);
    for (auto& b : blocks) {
        ff(b.d_norm1_w); ff(b.d_norm1_b);
        b.qkv_w.free_on(device_id); ff(b.d_qkv_b);
        b.proj_w.free_on(device_id); ff(b.d_proj_b);
        ff(b.d_norm2_w); ff(b.d_norm2_b);
        b.fc1_w.free_on(device_id); ff(b.d_fc1_b);
        b.fc2_w.free_on(device_id); ff(b.d_fc2_b);
    }
    blocks.clear();
    ff(d_merger_norm_w); ff(d_merger_norm_b);
    merger_fc1_w.free_on(device_id); ff(d_merger_fc1_b);
    merger_fc2_w.free_on(device_id); ff(d_merger_fc2_b);
    present = false;
}

VisionEncoder::~VisionEncoder() { weights_.free_all(); }

bool VisionEncoder::load_from_roq(const RoqReader& reader, int device_id) {
    weights_.free_all();
    if (!reader.find_tensor("model.visual.patch_embed.proj.weight")) return false;

    weights_.device_id = device_id;
    const auto& cfg = weights_.cfg;

    auto load_fp32_t = [&](const std::string& name) -> float* {
        const auto* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Missing vision tensor in .roq: " + name);
        const void* p = reader.tensor_ptr(*e);
        size_t n = 1;
        for (uint32_t d = 0; d < e->ndims; ++d) n *= e->shape[d];
        std::vector<float> tmp(n);
        if (static_cast<Codec>(e->codec) == Codec::FP32) {
            std::memcpy(tmp.data(), p, n * sizeof(float));
        } else if (static_cast<Codec>(e->codec) == Codec::BF16) {
            const uint16_t* b = static_cast<const uint16_t*>(p);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = uint32_t(b[i]) << 16;
                std::memcpy(&tmp[i], &u, 4);
            }
        }
        return upload_fp32_vec(tmp, device_id);
    };
    auto load_mat_t = [&](const std::string& name) -> DeviceMatrix {
        const auto* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Missing vision matrix in .roq: " + name);
        return upload_raw_matrix(reader.tensor_ptr(*e), e->data_bytes,
                                 static_cast<Codec>(e->codec), e->hadamard_seed,
                                 static_cast<int>(e->shape[0]), static_cast<int>(e->shape[1]), device_id);
    };

    // Patch embed pre-summed [1152, 768] BF16 (stored either already summed [1152, 768] or raw [1152, 3, 2, 16, 16])
    {
        const auto* pe = reader.find_tensor("model.visual.patch_embed.proj.weight");
        if (pe->ndims == 2 && pe->shape[0] == 1152 && pe->shape[1] == 768) {
            weights_.patch_embed_w_sum = load_mat_t("model.visual.patch_embed.proj.weight");
        } else {
            // Sum across temporal dim=2
            const uint16_t* src = static_cast<const uint16_t*>(reader.tensor_ptr(*pe));
            std::vector<uint16_t> wsum(1152 * 768);
            for (int oc = 0; oc < 1152; ++oc) {
                for (int ic = 0; ic < 3; ++ic) {
                    for (int hw = 0; hw < 256; ++hw) {
                        uint32_t u0 = uint32_t(src[(((oc * 3 + ic) * 2 + 0) * 256) + hw]) << 16;
                        uint32_t u1 = uint32_t(src[(((oc * 3 + ic) * 2 + 1) * 256) + hw]) << 16;
                        float f0, f1;
                        std::memcpy(&f0, &u0, 4); std::memcpy(&f1, &u1, 4);
                        float s = f0 + f1;
                        uint32_t us; std::memcpy(&us, &s, 4);
                        us += 0x7FFFu + ((us >> 16) & 1u);
                        wsum[oc * 768 + ic * 256 + hw] = static_cast<uint16_t>(us >> 16);
                    }
                }
            }
            weights_.patch_embed_w_sum = upload_raw_matrix(wsum.data(), wsum.size() * 2,
                                                           Codec::BF16, 0, 1152, 768, device_id);
        }
    }
    weights_.d_patch_embed_b = load_fp32_t("model.visual.patch_embed.proj.bias");
    weights_.d_pos_embed     = load_fp32_t("model.visual.pos_embed.weight");

    weights_.blocks.resize(cfg.depth);
    for (int i = 0; i < cfg.depth; ++i) {
        std::string p = "model.visual.blocks." + std::to_string(i) + ".";
        auto& b = weights_.blocks[i];
        b.d_norm1_w = load_fp32_t(p + "norm1.weight");
        b.d_norm1_b = load_fp32_t(p + "norm1.bias");
        b.qkv_w     = load_mat_t (p + "attn.qkv.weight");
        b.d_qkv_b   = load_fp32_t(p + "attn.qkv.bias");
        b.proj_w    = load_mat_t (p + "attn.proj.weight");
        b.d_proj_b  = load_fp32_t(p + "attn.proj.bias");
        b.d_norm2_w = load_fp32_t(p + "norm2.weight");
        b.d_norm2_b = load_fp32_t(p + "norm2.bias");
        b.fc1_w     = load_mat_t (p + "mlp.linear_fc1.weight");
        b.d_fc1_b   = load_fp32_t(p + "mlp.linear_fc1.bias");
        b.fc2_w     = load_mat_t (p + "mlp.linear_fc2.weight");
        b.d_fc2_b   = load_fp32_t(p + "mlp.linear_fc2.bias");
    }

    weights_.d_merger_norm_w = load_fp32_t("model.visual.merger.norm.weight");
    weights_.d_merger_norm_b = load_fp32_t("model.visual.merger.norm.bias");
    weights_.merger_fc1_w    = load_mat_t ("model.visual.merger.linear_fc1.weight");
    weights_.d_merger_fc1_b  = load_fp32_t("model.visual.merger.linear_fc1.bias");
    weights_.merger_fc2_w    = load_mat_t ("model.visual.merger.linear_fc2.weight");
    weights_.d_merger_fc2_b  = load_fp32_t("model.visual.merger.linear_fc2.bias");

    weights_.present = true;
    std::printf("[VisionEncoder] Loaded 27-layer Qwen4 ViT from .roq on GPU %d (codec=%s)\n",
                device_id, codec_name(weights_.blocks[0].qkv_w.codec));
    return true;
}

bool VisionEncoder::load_from_bf16(const SafeTensorsDir& st, int device_id) {
    weights_.free_all();
    if (!st.has_tensor("model.visual.patch_embed.proj.weight")) return false;

    weights_.device_id = device_id;
    const auto& cfg = weights_.cfg;

    auto load_fp32_st = [&](const std::string& name) -> float* {
        auto v = st.read_as_fp32(name);
        return upload_fp32_vec(v, device_id);
    };
    auto load_bf16_st = [&](const std::string& name) -> DeviceMatrix {
        const auto& meta = st.info(name);
        auto raw = st.read_as_bf16(name);
        return upload_raw_matrix(raw.data(), raw.size() * 2, Codec::BF16, 0,
                                 static_cast<int>(meta.shape[0]), static_cast<int>(meta.shape[1]), device_id);
    };

    // Pre-sum Conv3d [1152, 3, 2, 16, 16] across temporal_patch_size=2 -> [1152, 768] BF16
    {
        auto pe_f = st.read_as_fp32("model.visual.patch_embed.proj.weight");
        std::vector<uint16_t> wsum(1152 * 768);
        for (int oc = 0; oc < 1152; ++oc) {
            for (int ic = 0; ic < 3; ++ic) {
                for (int hw = 0; hw < 256; ++hw) {
                    float s = pe_f[(((oc * 3 + ic) * 2 + 0) * 256) + hw] +
                              pe_f[(((oc * 3 + ic) * 2 + 1) * 256) + hw];
                    uint32_t us; std::memcpy(&us, &s, 4);
                    us += 0x7FFFu + ((us >> 16) & 1u);
                    wsum[oc * 768 + ic * 256 + hw] = static_cast<uint16_t>(us >> 16);
                }
            }
        }
        weights_.patch_embed_w_sum = upload_raw_matrix(wsum.data(), wsum.size() * 2,
                                                       Codec::BF16, 0, 1152, 768, device_id);
    }
    weights_.d_patch_embed_b = load_fp32_st("model.visual.patch_embed.proj.bias");
    weights_.d_pos_embed     = load_fp32_st("model.visual.pos_embed.weight");

    weights_.blocks.resize(cfg.depth);
    for (int i = 0; i < cfg.depth; ++i) {
        std::string p = "model.visual.blocks." + std::to_string(i) + ".";
        auto& b = weights_.blocks[i];
        b.d_norm1_w = load_fp32_st(p + "norm1.weight");
        b.d_norm1_b = load_fp32_st(p + "norm1.bias");
        b.qkv_w     = load_bf16_st(p + "attn.qkv.weight");
        b.d_qkv_b   = load_fp32_st(p + "attn.qkv.bias");
        b.proj_w    = load_bf16_st(p + "attn.proj.weight");
        b.d_proj_b  = load_fp32_st(p + "attn.proj.bias");
        b.d_norm2_w = load_fp32_st(p + "norm2.weight");
        b.d_norm2_b = load_fp32_st(p + "norm2.bias");
        b.fc1_w     = load_bf16_st(p + "mlp.linear_fc1.weight");
        b.d_fc1_b   = load_fp32_st(p + "mlp.linear_fc1.bias");
        b.fc2_w     = load_bf16_st(p + "mlp.linear_fc2.weight");
        b.d_fc2_b   = load_fp32_st(p + "mlp.linear_fc2.bias");
    }

    weights_.d_merger_norm_w = load_fp32_st("model.visual.merger.norm.weight");
    weights_.d_merger_norm_b = load_fp32_st("model.visual.merger.norm.bias");
    weights_.merger_fc1_w    = load_bf16_st("model.visual.merger.linear_fc1.weight");
    weights_.d_merger_fc1_b  = load_fp32_st("model.visual.merger.linear_fc1.bias");
    weights_.merger_fc2_w    = load_bf16_st("model.visual.merger.linear_fc2.weight");
    weights_.d_merger_fc2_b  = load_fp32_st("model.visual.merger.linear_fc2.bias");

    weights_.present = true;
    std::printf("[VisionEncoder] Loaded 27-layer Qwen4 ViT from BF16 safetensors on GPU %d\n", device_id);
    return true;
}

void VisionEncoder::encode_image(const RgbImage& raw_img,
                                 const DeviceCodebooks& cb,
                                 std::vector<float>& out_embeds,
                                 int& out_grid_h, int& out_grid_w,
                                 hipStream_t stream) {
    if (!weights_.present) throw std::runtime_error("VisionEncoder not loaded!");
    const auto& cfg = weights_.cfg;
    ROQ_HIP_CHECK(hipSetDevice(weights_.device_id));

    RgbImage img = smart_resize_image(raw_img, 256 * 256, 768 * 768, cfg.merge_factor());
    out_grid_h = img.height / cfg.patch_size;
    out_grid_w = img.width  / cfg.patch_size;
    const int N_p   = out_grid_h * out_grid_w;
    const int N_vis = N_p / (cfg.spatial_merge_size * cfg.spatial_merge_size);
    const int D     = cfg.hidden_size; // 1152
    const int M_raw = cfg.intermediate_size; // 4304
    const int M_pad = weights_.blocks[0].fc2_w.cols; // 4352 (ROQ_FP8M) or 4304 (BF16)

    // Allocate transient GPU workspace (only ~35 MB for a 512x512 image -> freed right after!)
    uint8_t* d_rgb = nullptr;
    float *d_patches = nullptr, *d_h = nullptr, *d_norm = nullptr, *d_rot = nullptr;
    float *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr;
    float *d_proj = nullptr, *d_mlp_raw = nullptr, *d_mlp_act = nullptr;
    float *d_m_fc1 = nullptr, *d_m_out = nullptr;

    ROQ_HIP_CHECK(hipMalloc(&d_rgb,     img.rgb.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_patches, static_cast<size_t>(N_p) * 768 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_h,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_rot,     static_cast<size_t>(std::max(N_p * M_pad, N_vis * cfg.merger_hidden())) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_qkv,     static_cast<size_t>(N_p) * 3 * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_raw, static_cast<size_t>(N_p) * M_raw * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_act, static_cast<size_t>(N_p) * M_pad * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_m_fc1,   static_cast<size_t>(N_vis) * cfg.merger_hidden() * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_m_out,   static_cast<size_t>(N_vis) * cfg.out_hidden_size * sizeof(float)));

    auto run_vis_lin = [&](const DeviceMatrix& mat, const float* d_in, float* d_out, int T) {
        const float* x_src = d_in;
        if (mat.hadamard_seed != 0 && mat.codec != Codec::BF16) {
            launch_fwht128_rademacher(d_in, d_rot, T, mat.cols, mat.hadamard_seed, false, stream);
            x_src = d_rot;
        }
        if (T >= 16 && mat.codec != Codec::BF16) {
            launch_roq_gemm_wmma(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols, mat.codec, cb, stream, false);
        } else {
            launch_roq_gemv(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols, mat.codec, cb, stream, false);
        }
    };

    // 1. Upload RGB -> Extract patches in 2x2 merge order -> PatchEmbed -> + Bias + Bilinear PosEmbed
    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb, img.rgb.data(), img.rgb.size(), hipMemcpyHostToDevice, stream));
    launch_vision_extract_patches(d_rgb, d_patches, img.height, img.width,
                                  out_grid_h, out_grid_w, cfg.patch_size, cfg.spatial_merge_size, stream);
    run_vis_lin(weights_.patch_embed_w_sum, d_patches, d_h, N_p);
    launch_vision_add_bias_and_pos_embed(d_h, weights_.d_patch_embed_b, weights_.d_pos_embed,
                                         out_grid_h, out_grid_w, cfg.pos_grid_side,
                                         cfg.spatial_merge_size, D, stream);

    // 2. Run 27 ViT Transformer Blocks
    for (int i = 0; i < cfg.depth; ++i) {
        const auto& b = weights_.blocks[i];
        // Self-Attention
        launch_vision_layernorm(d_h, b.d_norm1_w, b.d_norm1_b, d_norm, N_p, D, cfg.eps, stream);
        run_vis_lin(b.qkv_w, d_norm, d_qkv, N_p);
        launch_vision_qkv_rope_and_attn(d_qkv, b.d_qkv_b, d_q, d_k, d_v, d_attn,
                                        out_grid_h, out_grid_w, cfg.spatial_merge_size,
                                        cfg.num_heads, cfg.head_dim, cfg.rope_theta, stream);
        run_vis_lin(b.proj_w, d_attn, d_proj, N_p);
        launch_vision_bias_act_residual(d_proj, b.d_proj_b, d_h, N_p, D, D, D, 3, stream);

        // MLP (fc1 -> gelu_pytorch_tanh + optional zero-pad 4304->4352 -> fc2 -> residual)
        launch_vision_layernorm(d_h, b.d_norm2_w, b.d_norm2_b, d_norm, N_p, D, cfg.eps, stream);
        run_vis_lin(b.fc1_w, d_norm, d_mlp_raw, N_p);
        launch_vision_bias_act_residual(d_mlp_raw, b.d_fc1_b, d_mlp_act, N_p, M_raw, M_pad, M_raw, 1, stream);
        run_vis_lin(b.fc2_w, d_mlp_act, d_proj, N_p);
        launch_vision_bias_act_residual(d_proj, b.d_fc2_b, d_h, N_p, D, D, D, 3, stream);
    }

    // 3. Patch Merger: LayerNorm(1152) -> view [N_vis, 4608] -> fc1 -> exact GELU -> fc2 -> [N_vis, 2048]
    launch_vision_layernorm(d_h, weights_.d_merger_norm_w, weights_.d_merger_norm_b, d_norm, N_p, D, cfg.eps, stream);
    // Notice d_norm [N_p, 1152] is ALREADY contiguous in 2x2 merge-block order -> literally [N_vis, 4608]!
    run_vis_lin(weights_.merger_fc1_w, d_norm, d_m_fc1, N_vis);
    launch_vision_bias_act_residual(d_m_fc1, weights_.d_merger_fc1_b, d_m_fc1,
                                    N_vis, cfg.merger_hidden(), cfg.merger_hidden(), cfg.merger_hidden(), 2, stream);
    run_vis_lin(weights_.merger_fc2_w, d_m_fc1, d_m_out, N_vis);
    launch_vision_bias_act_residual(d_m_out, weights_.d_merger_fc2_b, d_m_out,
                                    N_vis, cfg.out_hidden_size, cfg.out_hidden_size, cfg.out_hidden_size, 0, stream);

    out_embeds.resize(static_cast<size_t>(N_vis) * cfg.out_hidden_size);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data(), d_m_out, out_embeds.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb); (void)hipFree(d_patches); (void)hipFree(d_h); (void)hipFree(d_norm);
    (void)hipFree(d_rot); (void)hipFree(d_qkv); (void)hipFree(d_q); (void)hipFree(d_k);
    (void)hipFree(d_v); (void)hipFree(d_attn); (void)hipFree(d_proj); (void)hipFree(d_mlp_raw);
    (void)hipFree(d_mlp_act); (void)hipFree(d_m_fc1); (void)hipFree(d_m_out);
}

} // namespace roq
