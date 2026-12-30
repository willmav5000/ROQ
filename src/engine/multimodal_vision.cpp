// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/multimodal_vision.h"
#include "roq/fast_io.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace roq {

namespace {

float* upload_fp32_vec(const std::vector<float>& v, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* d = nullptr;
    size_t bytes = v.size() * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&d, bytes));
    ROQ_HIP_CHECK(hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return d;
}

struct VisionFastLoader {
    const RoqReader& reader;
    int dev = 0;
    size_t& vram;
    std::vector<DirectGpuTransfer> direct_xfers;
    struct CpuTask {
        const TensorEntry* te = nullptr;
        bool is_f32 = false;
        void* d_dst = nullptr;
        int rows = 0, cols = 0;
        Codec codec = Codec::FP32;
    };
    std::vector<CpuTask> cpu_tasks;
    std::vector<PrefetchJob> cpu_jobs;

    float* plan_fp32(const std::string& name) {
        const auto* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Missing vision tensor in .roq: " + name);
        size_t n = 1;
        for (uint32_t d = 0; d < e->ndims; ++d) n *= e->shape[d];
        ROQ_HIP_CHECK(hipSetDevice(dev));
        float* d = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d, n * sizeof(float)));
        vram += n * sizeof(float);
        Codec c = static_cast<Codec>(e->codec);
        if (c == Codec::FP32) {
            direct_xfers.push_back({e->data_offset, n * sizeof(float), d, nullptr, dev, dev, false, false});
        } else if (c == Codec::BF16) {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            cpu_tasks.push_back({e, true, d, static_cast<int>(n), 1, c});
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        } else {
            throw std::runtime_error("Unsupported 1D vision tensor codec in .roq: " + name);
        }
        return d;
    }

    DeviceMatrix plan_mat(const std::string& name, int override_rows = 0, int override_cols = 0) {
        const auto* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Missing vision matrix in .roq: " + name);
        int rows = (override_rows > 0) ? override_rows : static_cast<int>(e->shape[0]);
        int cols = (override_cols > 0) ? override_cols : static_cast<int>(e->shape[1]);
        Codec c = static_cast<Codec>(e->codec);
        ROQ_HIP_CHECK(hipSetDevice(dev));
        DeviceMatrix m;
        m.bytes = e->data_bytes; m.codec = c; m.hadamard_seed = e->hadamard_seed;
        m.rows = rows; m.cols = cols;
        m.is_soa = codec_supports_soa(c) && (cols % 128 == 0);
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        vram += m.bytes;
        if (m.is_soa) {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            cpu_tasks.push_back({e, false, m.d_ptr, rows, cols, c});
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        } else {
            direct_xfers.push_back({e->data_offset, e->data_bytes, m.d_ptr, nullptr, dev, dev, false, false});
        }
        return m;
    }

    void execute() {
        DualGpuAsyncUploader up(dev > 0 ? 2 : 1, 4, 32ULL * 1024 * 1024);
        if (!direct_xfers.empty()) {
            up.stream_batch(reader.fast_io(), std::move(direct_xfers));
        }
        if (!cpu_jobs.empty()) {
            RoqPrefetchPipeline::run(reader.fast_io(), std::move(cpu_jobs),
                [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                    const auto& t = cpu_tasks[j.tag];
                    if (t.is_f32) {
                        size_t n = static_cast<size_t>(t.rows);
                        std::vector<float> tmp(n);
                        const uint16_t* b = reinterpret_cast<const uint16_t*>(data);
                        for (size_t i = 0; i < n; ++i) {
                            uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                            std::memcpy(&tmp[i], &u, 4);
                        }
                        up.upload_host_async(dev, t.d_dst, tmp.data(), n * sizeof(float));
                    } else {
                        std::vector<uint8_t> soa(bytes);
                        parallel_memcpy(soa.data(), data, bytes);
                        repack_matrix_aos_to_soa(soa.data(), t.rows, t.cols, t.codec);
                        up.upload_host_async(dev, t.d_dst, soa.data(), bytes);
                    }
                }, 256ULL * 1024 * 1024, true);
            up.sync_all();
        }
    }
};

DeviceMatrix load_st_mat(const SafeTensorsDir& st, const std::string& name, int dev, size_t& vram,
                         bool quantize_fp8m, int override_rows = 0, int override_cols = 0) {
    const auto& ti = st.info(name);
    int rows = (override_rows > 0) ? override_rows : static_cast<int>(ti.shape[0]);
    int cols = (override_cols > 0) ? override_cols : static_cast<int>(ti.shape[1]);
    ROQ_HIP_CHECK(hipSetDevice(dev));

    DeviceMatrix m;
    m.rows = rows;
    m.cols = cols;
    if (quantize_fp8m && (cols % 128 == 0)) {
        auto fp = st.read_as_fp32(name);
        DeviceCodebooks empty_cb{};
        auto payload = quantize_matrix_gpu(fp.data(), nullptr, rows, cols, Codec::ROQ_FP8M, 0, empty_cb, dev);
        repack_matrix_aos_to_soa(payload.data(), rows, cols, Codec::ROQ_FP8M);
        m.codec = Codec::ROQ_FP8M;
        m.hadamard_seed = 0;
        m.is_soa = true;
        m.bytes = payload.size();
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, payload.data(), m.bytes, hipMemcpyHostToDevice));
    } else {
        auto bf = st.read_as_bf16(name);
        m.codec = Codec::BF16;
        m.hadamard_seed = 0;
        m.is_soa = false;
        m.bytes = bf.size() * sizeof(uint16_t);
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, bf.data(), m.bytes, hipMemcpyHostToDevice));
    }
    vram += m.bytes;
    return m;
}

void run_mm_linear(const DeviceMatrix& mat, const float* d_in, float* d_out, float* d_rot,
                   int T, const DeviceCodebooks& cb, hipStream_t stream) {
    if (mat.codec == Codec::BF16) {
        launch_bf16_linear(d_in, static_cast<const uint16_t*>(mat.d_ptr), d_out, T, mat.rows, mat.cols, stream, false);
        return;
    }
    const float* x_src = d_in;
    if (mat.hadamard_seed != 0 && d_rot != nullptr) {
        launch_fwht128_rademacher(d_in, d_rot, T, mat.cols, mat.hadamard_seed, false, stream);
        x_src = d_rot;
    }
    if (T >= 16) {
        launch_roq_gemm_wmma(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                             mat.codec, cb, stream, false, mat.is_soa);
    } else {
        launch_roq_gemv(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                        mat.codec, cb, stream, false, 0, 0.0f, mat.is_soa);
    }
}

} // namespace

// ============================================================================
// 1. Mistral-5 Pixtral-30L Vision Encoder
// ============================================================================
void Mistral5VisionEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    auto ff = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    patch_conv_.free_on(device_id_);
    ff(d_ln_pre_);
    for (auto& b : blocks_) {
        ff(b.d_attn_norm);
        b.wq.free_on(device_id_); b.wk.free_on(device_id_);
        b.wv.free_on(device_id_); b.wo.free_on(device_id_);
        ff(b.d_ffn_norm);
        b.w1.free_on(device_id_); b.w3.free_on(device_id_); b.w2.free_on(device_id_);
    }
    blocks_.clear();
    ff(d_pre_mm_norm_);
    patch_merger_.free_on(device_id_);
    adapter_in_.free_on(device_id_);
    adapter_out_.free_on(device_id_);
    vram_bytes_ = 0;
    loaded_ = false;
}

bool Mistral5VisionEncoder::load_from_roq(const RoqReader& reader, int device_id) {
    free_all();
    const auto* pe = reader.find_tensor("vision_encoder.patch_conv.weight");
    const auto* ain = reader.find_tensor("vision_language_adapter.w_in.weight");
    if (!pe || !ain) return false;

    device_id_ = device_id;
    cfg_ = Mistral5VisionConfig{};
    cfg_.out_hidden_size = static_cast<int>(ain->shape[0]);

    // Auto-detect depth in case future Pixtral variants change layer count
    int depth = 0;
    while (reader.find_tensor("vision_encoder.transformer.layers." + std::to_string(depth) + ".attention_norm.weight")) {
        ++depth;
    }
    if (depth <= 0) return false;
    cfg_.depth = depth;

    VisionFastLoader fl{reader, device_id, vram_bytes_, {}, {}, {}};
    patch_conv_ = fl.plan_mat("vision_encoder.patch_conv.weight",
                              cfg_.hidden_size, 3 * cfg_.patch_size * cfg_.patch_size);
    d_ln_pre_   = fl.plan_fp32("vision_encoder.ln_pre.weight");

    blocks_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        std::string p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_attn_norm = fl.plan_fp32(p + "attention_norm.weight");
        b.wq = fl.plan_mat(p + "attention.wq.weight");
        b.wk = fl.plan_mat(p + "attention.wk.weight");
        b.wv = fl.plan_mat(p + "attention.wv.weight");
        b.wo = fl.plan_mat(p + "attention.wo.weight");
        b.d_ffn_norm = fl.plan_fp32(p + "ffn_norm.weight");
        b.w1 = fl.plan_mat(p + "feed_forward.w1.weight");
        b.w3 = fl.plan_mat(p + "feed_forward.w3.weight");
        b.w2 = fl.plan_mat(p + "feed_forward.w2.weight");
    }

    d_pre_mm_norm_ = fl.plan_fp32("pre_mm_projector_norm.weight");
    patch_merger_  = fl.plan_mat("patch_merger.merging_layer.weight");
    adapter_in_    = fl.plan_mat("vision_language_adapter.w_in.weight");
    adapter_out_   = fl.plan_mat("vision_language_adapter.w_out.weight");
    fl.execute();

    loaded_ = true;
    printf("[Mistral5Vision] Loaded %d-layer Pixtral ViT from .roq on GPU %d (codec=%s, out_H=%d, VRAM=%.2f GB)\n",
           cfg_.depth, device_id, codec_name(blocks_[0].wq.codec), cfg_.out_hidden_size,
           vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

bool Mistral5VisionEncoder::load_from_safetensors(const SafeTensorsDir& st, int device_id, bool quantize_fp8m) {
    free_all();
    if (!st.has_tensor("vision_encoder.patch_conv.weight") ||
        !st.has_tensor("vision_language_adapter.w_in.weight")) {
        return false;
    }

    device_id_ = device_id;
    cfg_ = Mistral5VisionConfig{};
    cfg_.out_hidden_size = static_cast<int>(st.info("vision_language_adapter.w_in.weight").shape[0]);

    int depth = 0;
    while (st.has_tensor("vision_encoder.transformer.layers." + std::to_string(depth) + ".attention_norm.weight")) {
        ++depth;
    }
    if (depth <= 0) return false;
    cfg_.depth = depth;

    patch_conv_ = load_st_mat(st, "vision_encoder.patch_conv.weight", device_id, vram_bytes_, false,
                              cfg_.hidden_size, 3 * cfg_.patch_size * cfg_.patch_size);
    d_ln_pre_   = upload_fp32_vec(st.read_as_fp32("vision_encoder.ln_pre.weight"), device_id, vram_bytes_);

    blocks_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        std::string p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_attn_norm = upload_fp32_vec(st.read_as_fp32(p + "attention_norm.weight"), device_id, vram_bytes_);
        b.wq = load_st_mat(st, p + "attention.wq.weight", device_id, vram_bytes_, quantize_fp8m);
        b.wk = load_st_mat(st, p + "attention.wk.weight", device_id, vram_bytes_, quantize_fp8m);
        b.wv = load_st_mat(st, p + "attention.wv.weight", device_id, vram_bytes_, quantize_fp8m);
        b.wo = load_st_mat(st, p + "attention.wo.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_ffn_norm = upload_fp32_vec(st.read_as_fp32(p + "ffn_norm.weight"), device_id, vram_bytes_);
        b.w1 = load_st_mat(st, p + "feed_forward.w1.weight", device_id, vram_bytes_, quantize_fp8m);
        b.w3 = load_st_mat(st, p + "feed_forward.w3.weight", device_id, vram_bytes_, quantize_fp8m);
        b.w2 = load_st_mat(st, p + "feed_forward.w2.weight", device_id, vram_bytes_, quantize_fp8m);
    }

    d_pre_mm_norm_ = upload_fp32_vec(st.read_as_fp32("pre_mm_projector_norm.weight"), device_id, vram_bytes_);
    patch_merger_  = load_st_mat(st, "patch_merger.merging_layer.weight", device_id, vram_bytes_, quantize_fp8m);
    adapter_in_    = load_st_mat(st, "vision_language_adapter.w_in.weight", device_id, vram_bytes_, quantize_fp8m);
    adapter_out_   = load_st_mat(st, "vision_language_adapter.w_out.weight", device_id, vram_bytes_, quantize_fp8m);

    loaded_ = true;
    printf("[Mistral5Vision] Attached %d-layer Pixtral ViT on GPU %d (codec=%s, out_H=%d, VRAM=%.2f GB)\n",
           cfg_.depth, device_id, codec_name(blocks_[0].wq.codec), cfg_.out_hidden_size,
           vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

void Mistral5VisionEncoder::encode_image(const RgbImage& raw_img,
                                         const DeviceCodebooks& cb,
                                         std::vector<float>& out_embeds,
                                         int& out_mh, int& out_mw,
                                         hipStream_t stream) const {
    if (!loaded_) throw std::runtime_error("Mistral5VisionEncoder not loaded");
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    ImageSpec spec;
    spec.min_pixels = 256 * 256;
    spec.max_pixels = 896 * 896;
    spec.patch_factor = cfg_.patch_size * cfg_.spatial_merge_size; // 28
    spec.max_side = 1540;
    RgbImage img = adjust_image_for_model(raw_img, spec);

    const int gh = img.height / cfg_.patch_size;
    const int gw = img.width  / cfg_.patch_size;
    const int N_p = gh * gw;
    out_mh = gh / cfg_.spatial_merge_size;
    out_mw = gw / cfg_.spatial_merge_size;
    const int N_vis = out_mh * out_mw;
    const int D = cfg_.hidden_size;       // 2048
    const int I = cfg_.intermediate_size; // 6144
    const int H_lm = cfg_.out_hidden_size;
    const int patch_dim = 3 * cfg_.patch_size * cfg_.patch_size; // 588
    const int merge_in = D * cfg_.spatial_merge_size * cfg_.spatial_merge_size; // 8192

    uint8_t* d_rgb = nullptr;
    float *d_patches = nullptr, *d_h = nullptr, *d_norm = nullptr;
    float *d_qr = nullptr, *d_kr = nullptr, *d_vr = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_g = nullptr, *d_u = nullptr;
    float *d_unfold = nullptr, *d_merged = nullptr, *d_ad1 = nullptr, *d_out = nullptr;

    ROQ_HIP_CHECK(hipMalloc(&d_rgb,     img.rgb.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_patches, static_cast<size_t>(N_p) * patch_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_h,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_qr,      static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_kr,      static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_vr,      static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_g,       static_cast<size_t>(N_p) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_u,       static_cast<size_t>(N_p) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_unfold,  static_cast<size_t>(N_vis) * merge_in * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_merged,  static_cast<size_t>(N_vis) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ad1,     static_cast<size_t>(N_vis) * H_lm * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_out,     static_cast<size_t>(N_vis) * H_lm * sizeof(float)));

    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb, img.rgb.data(), img.rgb.size(), hipMemcpyHostToDevice, stream));

    // 1. CLIP-normalized patch extraction + patch_conv + ln_pre
    launch_mm_extract_patches_chw(d_rgb, d_patches, 1, 1, img.height, img.width, gh, gw,
                                  cfg_.patch_size, 1,
                                  0.48145466f, 0.4578275f, 0.40821073f,
                                  1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f,
                                  stream);
    run_mm_linear(patch_conv_, d_patches, d_h, nullptr, N_p, cb, stream);
    launch_mm_rmsnorm(d_h, d_ln_pre_, d_h, N_p, D, cfg_.rms_eps, stream);

    // 2. 30 Pixtral ViT Layers (RMSNorm + Axial 2D RoPE + Full Flash Attn + SwiGLU)
    for (int i = 0; i < cfg_.depth; ++i) {
        const auto& b = blocks_[i];
        launch_mm_rmsnorm(d_h, b.d_attn_norm, d_norm, N_p, D, cfg_.rms_eps, stream);
        run_mm_linear(b.wq, d_norm, d_qr, nullptr, N_p, cb, stream);
        run_mm_linear(b.wk, d_norm, d_kr, nullptr, N_p, cb, stream);
        run_mm_linear(b.wv, d_norm, d_vr, nullptr, N_p, cb, stream);
        launch_mm_2d_rope_qkv(d_qr, d_kr, d_vr, nullptr, nullptr, nullptr,
                              d_q, d_k, d_v, 1, gh, gw, cfg_.num_heads, cfg_.head_dim,
                              cfg_.rope_theta, VisionRopeMode::PIXTRAL, stream);
        launch_mm_flash_attn(d_q, d_k, d_v, d_attn, 1, gh, gw, cfg_.num_heads, cfg_.head_dim, 0, stream);
        run_mm_linear(b.wo, d_attn, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, nullptr, d_h, N_p, D, 3, stream);

        launch_mm_rmsnorm(d_h, b.d_ffn_norm, d_norm, N_p, D, cfg_.rms_eps, stream);
        run_mm_linear(b.w1, d_norm, d_g, nullptr, N_p, cb, stream);
        run_mm_linear(b.w3, d_norm, d_u, nullptr, N_p, cb, stream);
        launch_mm_swiglu(d_g, d_u, d_g, N_p, I, stream);
        run_mm_linear(b.w2, d_g, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, nullptr, d_h, N_p, D, 3, stream);
    }

    // 3. Pre-projector RMSNorm -> 2x2 Channel-Outer PatchMerger -> GELU-tanh Adapter
    launch_mm_rmsnorm(d_h, d_pre_mm_norm_, d_norm, N_p, D, cfg_.rms_eps, stream);
    launch_mm_spatial_unfold(d_norm, d_unfold, 1, gh, gw, D, cfg_.spatial_merge_size, stream);
    run_mm_linear(patch_merger_, d_unfold, d_merged, nullptr, N_vis, cb, stream);
    run_mm_linear(adapter_in_, d_merged, d_ad1, nullptr, N_vis, cb, stream);
    launch_mm_bias_act_residual(d_ad1, nullptr, d_ad1, N_vis, H_lm, 1, stream); // gelu_tanh
    run_mm_linear(adapter_out_, d_ad1, d_out, nullptr, N_vis, cb, stream);

    out_embeds.resize(static_cast<size_t>(N_vis) * H_lm);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data(), d_out, out_embeds.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb); (void)hipFree(d_patches); (void)hipFree(d_h); (void)hipFree(d_norm);
    (void)hipFree(d_qr); (void)hipFree(d_kr); (void)hipFree(d_vr);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_attn); (void)hipFree(d_proj); (void)hipFree(d_g); (void)hipFree(d_u);
    (void)hipFree(d_unfold); (void)hipFree(d_merged); (void)hipFree(d_ad1); (void)hipFree(d_out);
}

// ============================================================================
// 2. Muse-Glimmer 50L ViT-G/14 Vision & Native Video Encoder
// ============================================================================
void MuseGlimmerVisionEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    auto ff = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    patch_embed_.free_on(device_id_);
    ff(d_pos_table_);
    ff(d_ln_pre_w_); ff(d_ln_pre_b_);
    for (auto& b : blocks_) {
        ff(b.d_norm1_w); ff(b.d_norm1_b);
        b.q_w.free_on(device_id_); ff(b.d_q_b);
        b.k_w.free_on(device_id_); ff(b.d_k_b);
        b.v_w.free_on(device_id_); ff(b.d_v_b);
        b.proj_w.free_on(device_id_); ff(b.d_proj_b);
        ff(b.d_norm2_w); ff(b.d_norm2_b);
        b.fc1_w.free_on(device_id_); ff(b.d_fc1_b);
        b.fc2_w.free_on(device_id_); ff(b.d_fc2_b);
    }
    blocks_.clear();
    ff(d_ln_post_w_); ff(d_ln_post_b_);
    adapter_fc1_.free_on(device_id_);
    adapter_fc2_.free_on(device_id_);
    vision_proj_.free_on(device_id_);
    vram_bytes_ = 0;
    loaded_ = false;
}

static void init_mg_layer_types(MuseGlimmerVisionConfig& cfg) {
    cfg.layer_is_full.assign(cfg.depth, false);
    for (int i = 0; i < cfg.depth; ++i) {
        if ((i % 4 == 3) || (i == cfg.depth - 1)) cfg.layer_is_full[i] = true;
    }
}

bool MuseGlimmerVisionEncoder::load_from_roq(const RoqReader& reader, int device_id) {
    free_all();
    if (!reader.find_tensor("model.vision_tower.patch_embedder.patch_embedding.weight")) return false;

    device_id_ = device_id;
    cfg_ = MuseGlimmerVisionConfig{};
    int depth = 0;
    while (reader.find_tensor("model.vision_tower.layers." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth <= 0) return false;
    cfg_.depth = depth;
    init_mg_layer_types(cfg_);

    VisionFastLoader fl{reader, device_id, vram_bytes_, {}, {}, {}};
    patch_embed_ = fl.plan_mat("model.vision_tower.patch_embedder.patch_embedding.weight");
    d_pos_table_ = fl.plan_fp32("model.vision_tower.patch_embedder.position_embedding_table.weight");
    d_ln_pre_w_  = fl.plan_fp32("model.vision_tower.ln_pre.weight");
    d_ln_pre_b_  = fl.plan_fp32("model.vision_tower.ln_pre.bias");

    blocks_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_norm1_w = fl.plan_fp32(p + "norm1.weight");
        b.d_norm1_b = fl.plan_fp32(p + "norm1.bias");
        b.q_w       = fl.plan_mat(p + "attn.q_proj.weight");
        b.d_q_b     = fl.plan_fp32(p + "attn.q_proj.bias");
        b.k_w       = fl.plan_mat(p + "attn.k_proj.weight");
        b.d_k_b     = fl.plan_fp32(p + "attn.k_proj.bias");
        b.v_w       = fl.plan_mat(p + "attn.v_proj.weight");
        b.d_v_b     = fl.plan_fp32(p + "attn.v_proj.bias");
        b.proj_w    = fl.plan_mat(p + "attn.proj.weight");
        b.d_proj_b  = fl.plan_fp32(p + "attn.proj.bias");
        b.d_norm2_w = fl.plan_fp32(p + "norm2.weight");
        b.d_norm2_b = fl.plan_fp32(p + "norm2.bias");
        b.fc1_w     = fl.plan_mat(p + "mlp.fc1.weight");
        b.d_fc1_b   = fl.plan_fp32(p + "mlp.fc1.bias");
        b.fc2_w     = fl.plan_mat(p + "mlp.fc2.weight");
        b.d_fc2_b   = fl.plan_fp32(p + "mlp.fc2.bias");
    }

    d_ln_post_w_ = fl.plan_fp32("model.vision_tower.ln_post.weight");
    d_ln_post_b_ = fl.plan_fp32("model.vision_tower.ln_post.bias");
    adapter_fc1_ = fl.plan_mat("model.vision_adapter.fc1.weight");
    adapter_fc2_ = fl.plan_mat("model.vision_adapter.fc2.weight");
    vision_proj_ = fl.plan_mat("model.vision_projection.weight");
    fl.execute();
    cfg_.out_hidden_size = vision_proj_.rows;

    loaded_ = true;
    printf("[MuseGlimmerVision] Loaded %d-layer ViT-G/14 (image+video) from .roq on GPU %d (codec=%s, VRAM=%.2f GB)\n",
           cfg_.depth, device_id, codec_name(blocks_[0].q_w.codec), vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

bool MuseGlimmerVisionEncoder::load_from_safetensors(const SafeTensorsDir& st, int device_id, bool quantize_fp8m) {
    free_all();
    if (!st.has_tensor("model.vision_tower.patch_embedder.patch_embedding.weight")) return false;

    device_id_ = device_id;
    cfg_ = MuseGlimmerVisionConfig{};
    int depth = 0;
    while (st.has_tensor("model.vision_tower.layers." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth <= 0) return false;
    cfg_.depth = depth;
    init_mg_layer_types(cfg_);

    patch_embed_ = load_st_mat(st, "model.vision_tower.patch_embedder.patch_embedding.weight",
                               device_id, vram_bytes_, false);
    d_pos_table_ = upload_fp32_vec(st.read_as_fp32("model.vision_tower.patch_embedder.position_embedding_table.weight"),
                                   device_id, vram_bytes_);
    d_ln_pre_w_  = upload_fp32_vec(st.read_as_fp32("model.vision_tower.ln_pre.weight"), device_id, vram_bytes_);
    d_ln_pre_b_  = upload_fp32_vec(st.read_as_fp32("model.vision_tower.ln_pre.bias"), device_id, vram_bytes_);

    blocks_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_norm1_w = upload_fp32_vec(st.read_as_fp32(p + "norm1.weight"), device_id, vram_bytes_);
        b.d_norm1_b = upload_fp32_vec(st.read_as_fp32(p + "norm1.bias"), device_id, vram_bytes_);
        b.q_w       = load_st_mat(st, p + "attn.q_proj.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_q_b     = upload_fp32_vec(st.read_as_fp32(p + "attn.q_proj.bias"), device_id, vram_bytes_);
        b.k_w       = load_st_mat(st, p + "attn.k_proj.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_k_b     = upload_fp32_vec(st.read_as_fp32(p + "attn.k_proj.bias"), device_id, vram_bytes_);
        b.v_w       = load_st_mat(st, p + "attn.v_proj.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_v_b     = upload_fp32_vec(st.read_as_fp32(p + "attn.v_proj.bias"), device_id, vram_bytes_);
        b.proj_w    = load_st_mat(st, p + "attn.proj.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_proj_b  = upload_fp32_vec(st.read_as_fp32(p + "attn.proj.bias"), device_id, vram_bytes_);
        b.d_norm2_w = upload_fp32_vec(st.read_as_fp32(p + "norm2.weight"), device_id, vram_bytes_);
        b.d_norm2_b = upload_fp32_vec(st.read_as_fp32(p + "norm2.bias"), device_id, vram_bytes_);
        b.fc1_w     = load_st_mat(st, p + "mlp.fc1.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_fc1_b   = upload_fp32_vec(st.read_as_fp32(p + "mlp.fc1.bias"), device_id, vram_bytes_);
        b.fc2_w     = load_st_mat(st, p + "mlp.fc2.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_fc2_b   = upload_fp32_vec(st.read_as_fp32(p + "mlp.fc2.bias"), device_id, vram_bytes_);
    }

    d_ln_post_w_ = upload_fp32_vec(st.read_as_fp32("model.vision_tower.ln_post.weight"), device_id, vram_bytes_);
    d_ln_post_b_ = upload_fp32_vec(st.read_as_fp32("model.vision_tower.ln_post.bias"), device_id, vram_bytes_);
    adapter_fc1_ = load_st_mat(st, "model.vision_adapter.fc1.weight", device_id, vram_bytes_, quantize_fp8m);
    adapter_fc2_ = load_st_mat(st, "model.vision_adapter.fc2.weight", device_id, vram_bytes_, quantize_fp8m);
    vision_proj_ = load_st_mat(st, "model.vision_projection.weight", device_id, vram_bytes_, quantize_fp8m);
    cfg_.out_hidden_size = vision_proj_.rows;

    loaded_ = true;
    printf("[MuseGlimmerVision] Attached %d-layer ViT-G/14 (image+video) on GPU %d (codec=%s, VRAM=%.2f GB)\n",
           cfg_.depth, device_id, codec_name(blocks_[0].q_w.codec), vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

void MuseGlimmerVisionEncoder::encode_image(const RgbImage& raw_img,
                                            const DeviceCodebooks& cb,
                                            std::vector<float>& out_embeds,
                                            int& out_n_vis,
                                            hipStream_t stream) const {
    ImageSpec spec;
    spec.min_pixels = 256 * 256;
    spec.max_pixels = 896 * 896;
    spec.patch_factor = cfg_.patch_size * cfg_.merge_size; // 28
    std::vector<RgbImage> one = {adjust_image_for_model(raw_img, spec)};
    encode_frames_impl(one, cb, out_embeds, out_n_vis, stream);
}

void MuseGlimmerVisionEncoder::encode_video(const std::vector<RgbImage>& raw_frames,
                                            const DeviceCodebooks& cb,
                                            std::vector<float>& out_embeds,
                                            int& out_n_vis,
                                            hipStream_t stream) const {
    if (raw_frames.empty()) { out_embeds.clear(); out_n_vis = 0; return; }
    // Normalize all video frames to a uniform 28-aligned resolution (<= 448x448 = 256 tokens/tubelet!)
    ImageSpec vspec;
    vspec.min_pixels = 224 * 224;
    vspec.max_pixels = 448 * 448;
    vspec.patch_factor = cfg_.patch_size * cfg_.merge_size; // 28
    RgbImage ref0 = adjust_image_for_model(raw_frames[0], vspec);

    std::vector<RgbImage> norm_frames;
    norm_frames.reserve(raw_frames.size());
    for (const auto& rf : raw_frames) {
        if (rf.width == ref0.width && rf.height == ref0.height) {
            norm_frames.push_back(rf);
        } else {
            ImageSpec exact_spec = vspec;
            exact_spec.min_pixels = ref0.width * ref0.height;
            exact_spec.max_pixels = ref0.width * ref0.height;
            RgbImage adj = adjust_image_for_model(rf, exact_spec);
            if (adj.width != ref0.width || adj.height != ref0.height) {
                // Force exact identical H x W across every video frame
                RgbImage forced;
                forced.width = ref0.width;
                forced.height = ref0.height;
                forced.rgb.resize(static_cast<size_t>(ref0.width) * ref0.height * 3);
                for (int y = 0; y < ref0.height; ++y) {
                    int sy = std::min(rf.height - 1, (y * rf.height) / ref0.height);
                    for (int x = 0; x < ref0.width; ++x) {
                        int sx = std::min(rf.width - 1, (x * rf.width) / ref0.width);
                        for (int c = 0; c < 3; ++c) {
                            forced.rgb[(y * ref0.width + x) * 3 + c] = rf.rgb[(sy * rf.width + sx) * 3 + c];
                        }
                    }
                }
                norm_frames.push_back(std::move(forced));
            } else {
                norm_frames.push_back(std::move(adj));
            }
        }
    }
    encode_frames_impl(norm_frames, cb, out_embeds, out_n_vis, stream);
}

void MuseGlimmerVisionEncoder::encode_frames_impl(const std::vector<RgbImage>& frames,
                                                  const DeviceCodebooks& cb,
                                                  std::vector<float>& out_embeds,
                                                  int& out_n_vis,
                                                  hipStream_t stream) const {
    if (!loaded_) throw std::runtime_error("MuseGlimmerVisionEncoder not loaded");
    if (frames.empty()) { out_embeds.clear(); out_n_vis = 0; return; }
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    const int num_frames = static_cast<int>(frames.size());
    const int T_grid = (num_frames + cfg_.temporal_patch_size - 1) / cfg_.temporal_patch_size;
    const int H_img = frames[0].height;
    const int W_img = frames[0].width;
    const int gh = H_img / cfg_.patch_size;
    const int gw = W_img / cfg_.patch_size;
    const int N_p = T_grid * gh * gw;
    const int mh = gh / cfg_.merge_size;
    const int mw = gw / cfg_.merge_size;
    out_n_vis = T_grid * mh * mw;

    const int D = cfg_.hidden_size;        // 1536
    const int I = cfg_.intermediate_size;  // 8960
    const int patch_dim = cfg_.temporal_patch_size * 3 * cfg_.patch_size * cfg_.patch_size; // 1176
    const int merge_in = D * cfg_.merge_size * cfg_.merge_size; // 6144
    const int A = cfg_.adapter_hidden;     // 4096
    const int H_lm = cfg_.out_hidden_size; // 6656

    // Pack frames contiguously on host and upload once
    const size_t frame_bytes = static_cast<size_t>(H_img) * W_img * 3;
    std::vector<uint8_t> packed_rgb(static_cast<size_t>(num_frames) * frame_bytes);
    for (int f = 0; f < num_frames; ++f) {
        std::memcpy(packed_rgb.data() + static_cast<size_t>(f) * frame_bytes,
                    frames[f].rgb.data(), frame_bytes);
    }

    uint8_t* d_rgb = nullptr;
    float *d_patches = nullptr, *d_h = nullptr, *d_norm = nullptr;
    float *d_qr = nullptr, *d_kr = nullptr, *d_vr = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_mlp = nullptr;
    float *d_unfold = nullptr, *d_ad1 = nullptr, *d_ad2 = nullptr, *d_out = nullptr;

    ROQ_HIP_CHECK(hipMalloc(&d_rgb,     packed_rgb.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_patches, static_cast<size_t>(N_p) * patch_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_h,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_qr,      static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_kr,      static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_vr,      static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp,     static_cast<size_t>(N_p) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_unfold,  static_cast<size_t>(out_n_vis) * merge_in * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ad1,     static_cast<size_t>(out_n_vis) * A * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ad2,     static_cast<size_t>(out_n_vis) * A * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_out,     static_cast<size_t>(out_n_vis) * H_lm * sizeof(float)));

    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb, packed_rgb.data(), packed_rgb.size(), hipMemcpyHostToDevice, stream));

    // 1. Temporal-2 patchify (mean=0.5, std=0.5) -> patch_embedding -> bilinear pos_embed -> ln_pre
    launch_mm_extract_patches_chw(d_rgb, d_patches, num_frames, T_grid, H_img, W_img, gh, gw,
                                  cfg_.patch_size, cfg_.temporal_patch_size,
                                  0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, stream);
    run_mm_linear(patch_embed_, d_patches, d_h, nullptr, N_p, cb, stream);
    launch_mm_pos_embed_bilinear_mg(d_h, d_pos_table_, T_grid, gh, gw, cfg_.pos_grid_side, D, stream);
    launch_mm_layernorm(d_h, d_ln_pre_w_, d_ln_pre_b_, d_h, N_p, D, cfg_.ln_eps, stream);

    // 2. 50 ViT-G/14 Layers (3:1 Window/Full Attention + 1-indexed (w+1, h+1) 2D RoPE + GELU MLP)
    for (int i = 0; i < cfg_.depth; ++i) {
        const auto& b = blocks_[i];
        int win = cfg_.layer_is_full[i] ? 0 : cfg_.window_patches;

        launch_mm_layernorm(d_h, b.d_norm1_w, b.d_norm1_b, d_norm, N_p, D, cfg_.ln_eps, stream);
        run_mm_linear(b.q_w, d_norm, d_qr, nullptr, N_p, cb, stream);
        run_mm_linear(b.k_w, d_norm, d_kr, nullptr, N_p, cb, stream);
        run_mm_linear(b.v_w, d_norm, d_vr, nullptr, N_p, cb, stream);
        launch_mm_2d_rope_qkv(d_qr, d_kr, d_vr, b.d_q_b, b.d_k_b, b.d_v_b,
                              d_q, d_k, d_v, T_grid, gh, gw, cfg_.num_heads, cfg_.head_dim,
                              cfg_.rope_theta, VisionRopeMode::MUSE_GLIMMER, stream);
        launch_mm_flash_attn(d_q, d_k, d_v, d_attn, T_grid, gh, gw, cfg_.num_heads, cfg_.head_dim, win, stream);
        run_mm_linear(b.proj_w, d_attn, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, b.d_proj_b, d_h, N_p, D, 3, stream);

        launch_mm_layernorm(d_h, b.d_norm2_w, b.d_norm2_b, d_norm, N_p, D, cfg_.ln_eps, stream);
        run_mm_linear(b.fc1_w, d_norm, d_mlp, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_mlp, b.d_fc1_b, d_mlp, N_p, I, 2, stream); // exact GELU
        run_mm_linear(b.fc2_w, d_mlp, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, b.d_fc2_b, d_h, N_p, D, 3, stream);
    }

    // 3. ln_post -> 2x2 pixel_shuffle -> Dual-GELU Adapter -> Vision Projection -> unweighted perception_emb_norm
    launch_mm_layernorm(d_h, d_ln_post_w_, d_ln_post_b_, d_norm, N_p, D, cfg_.ln_eps, stream);
    launch_mm_spatial_unfold(d_norm, d_unfold, T_grid, gh, gw, D, cfg_.merge_size, stream);
    run_mm_linear(adapter_fc1_, d_unfold, d_ad1, nullptr, out_n_vis, cb, stream);
    launch_mm_bias_act_residual(d_ad1, nullptr, d_ad1, out_n_vis, A, 2, stream);
    run_mm_linear(adapter_fc2_, d_ad1, d_ad2, nullptr, out_n_vis, cb, stream);
    launch_mm_bias_act_residual(d_ad2, nullptr, d_ad2, out_n_vis, A, 2, stream);
    run_mm_linear(vision_proj_, d_ad2, d_out, nullptr, out_n_vis, cb, stream);
    launch_mm_rmsnorm(d_out, nullptr, d_out, out_n_vis, H_lm, cfg_.rms_eps, stream);

    out_embeds.resize(static_cast<size_t>(out_n_vis) * H_lm);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data(), d_out, out_embeds.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb); (void)hipFree(d_patches); (void)hipFree(d_h); (void)hipFree(d_norm);
    (void)hipFree(d_qr); (void)hipFree(d_kr); (void)hipFree(d_vr);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_attn); (void)hipFree(d_proj); (void)hipFree(d_mlp);
    (void)hipFree(d_unfold); (void)hipFree(d_ad1); (void)hipFree(d_ad2); (void)hipFree(d_out);
}

// ============================================================================
// 3. DeepSeek-V4.1 32L ViT + 3x3 Aligner Vision Encoder
// ============================================================================
void DeepSeekV4VisionEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    auto ff = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    patch_proj_.free_on(device_id_);
    ff(d_patch_bias_);
    for (auto& b : blocks_) {
        ff(b.d_norm1);
        b.wqkv.free_on(device_id_); ff(b.d_wqkv_b);
        b.wo.free_on(device_id_);   ff(b.d_wo_b);
        ff(b.d_norm2);
        b.mlp_w1.free_on(device_id_);
        b.mlp_w2.free_on(device_id_);
    }
    blocks_.clear();
    ff(d_final_norm_);
    aligner_w1_.free_on(device_id_); ff(d_aligner_b1_);
    aligner_w2_.free_on(device_id_); ff(d_aligner_b2_);
    ff(d_img_start_); ff(d_img_newline_); ff(d_img_end_);
    vram_bytes_ = 0;
    loaded_ = false;
}

bool DeepSeekV4VisionEncoder::load_from_roq(const RoqReader& reader, int device_id) {
    free_all();
    if (!reader.find_tensor("vision.patch_embed.proj.weight")) return false;

    device_id_ = device_id;
    cfg_ = DeepSeekV4VisionConfig{};
    int depth = 0;
    while (reader.find_tensor("vision.blocks." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth <= 0) return false;
    cfg_.depth = depth;

    VisionFastLoader fl{reader, device_id, vram_bytes_, {}, {}, {}};
    patch_proj_   = fl.plan_mat("vision.patch_embed.proj.weight");
    d_patch_bias_ = fl.plan_fp32("vision.patch_embed.proj.bias");

    blocks_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        std::string p = "vision.blocks." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_norm1  = fl.plan_fp32(p + "norm1.weight");
        b.wqkv     = fl.plan_mat(p + "attn.wqkv.weight");
        b.d_wqkv_b = fl.plan_fp32(p + "attn.wqkv.bias");
        b.wo       = fl.plan_mat(p + "attn.wo.weight");
        b.d_wo_b   = fl.plan_fp32(p + "attn.wo.bias");
        b.d_norm2  = fl.plan_fp32(p + "norm2.weight");
        b.mlp_w1   = fl.plan_mat(p + "mlp.w1.weight");
        b.mlp_w2   = fl.plan_mat(p + "mlp.w2.weight");
    }

    d_final_norm_  = fl.plan_fp32("vision.norm.weight");
    aligner_w1_    = fl.plan_mat("aligner.w1.weight");
    d_aligner_b1_  = fl.plan_fp32("aligner.w1.bias");
    aligner_w2_    = fl.plan_mat("aligner.w2.weight");
    d_aligner_b2_  = fl.plan_fp32("aligner.w2.bias");
    d_img_start_   = fl.plan_fp32("image_start");
    d_img_newline_ = fl.plan_fp32("image_newline");
    d_img_end_     = fl.plan_fp32("image_end");
    fl.execute();
    cfg_.out_hidden_size = aligner_w2_.rows;

    loaded_ = true;
    printf("[DeepSeekV4Vision] Loaded %d-layer ViT + 3x3 Aligner from .roq on GPU %d (codec=%s, VRAM=%.2f GB)\n",
           cfg_.depth, device_id, codec_name(blocks_[0].wqkv.codec), vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

bool DeepSeekV4VisionEncoder::load_from_safetensors(const SafeTensorsDir& st, int device_id, bool quantize_fp8m) {
    free_all();
    if (!st.has_tensor("vision.patch_embed.proj.weight")) return false;

    device_id_ = device_id;
    cfg_ = DeepSeekV4VisionConfig{};
    int depth = 0;
    while (st.has_tensor("vision.blocks." + std::to_string(depth) + ".norm1.weight")) ++depth;
    if (depth <= 0) return false;
    cfg_.depth = depth;

    patch_proj_   = load_st_mat(st, "vision.patch_embed.proj.weight", device_id, vram_bytes_, false);
    d_patch_bias_ = upload_fp32_vec(st.read_as_fp32("vision.patch_embed.proj.bias"), device_id, vram_bytes_);

    blocks_.resize(cfg_.depth);
    for (int i = 0; i < cfg_.depth; ++i) {
        std::string p = "vision.blocks." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_norm1  = upload_fp32_vec(st.read_as_fp32(p + "norm1.weight"), device_id, vram_bytes_);
        b.wqkv     = load_st_mat(st, p + "attn.wqkv.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_wqkv_b = upload_fp32_vec(st.read_as_fp32(p + "attn.wqkv.bias"), device_id, vram_bytes_);
        b.wo       = load_st_mat(st, p + "attn.wo.weight", device_id, vram_bytes_, quantize_fp8m);
        b.d_wo_b   = upload_fp32_vec(st.read_as_fp32(p + "attn.wo.bias"), device_id, vram_bytes_);
        b.d_norm2  = upload_fp32_vec(st.read_as_fp32(p + "norm2.weight"), device_id, vram_bytes_);
        b.mlp_w1   = load_st_mat(st, p + "mlp.w1.weight", device_id, vram_bytes_, quantize_fp8m);
        b.mlp_w2   = load_st_mat(st, p + "mlp.w2.weight", device_id, vram_bytes_, quantize_fp8m);
    }

    d_final_norm_  = upload_fp32_vec(st.read_as_fp32("vision.norm.weight"), device_id, vram_bytes_);
    aligner_w1_    = load_st_mat(st, "aligner.w1.weight", device_id, vram_bytes_, quantize_fp8m);
    d_aligner_b1_  = upload_fp32_vec(st.read_as_fp32("aligner.w1.bias"), device_id, vram_bytes_);
    aligner_w2_    = load_st_mat(st, "aligner.w2.weight", device_id, vram_bytes_, quantize_fp8m);
    d_aligner_b2_  = upload_fp32_vec(st.read_as_fp32("aligner.w2.bias"), device_id, vram_bytes_);
    d_img_start_   = upload_fp32_vec(st.read_as_fp32("image_start"), device_id, vram_bytes_);
    d_img_newline_ = upload_fp32_vec(st.read_as_fp32("image_newline"), device_id, vram_bytes_);
    d_img_end_     = upload_fp32_vec(st.read_as_fp32("image_end"), device_id, vram_bytes_);
    cfg_.out_hidden_size = aligner_w2_.rows;

    loaded_ = true;
    printf("[DeepSeekV4Vision] Attached %d-layer ViT + 3x3 Aligner on GPU %d (codec=%s, VRAM=%.2f GB)\n",
           cfg_.depth, device_id, codec_name(blocks_[0].wqkv.codec), vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

void DeepSeekV4VisionEncoder::encode_image(const RgbImage& raw_img,
                                           const DeviceCodebooks& cb,
                                           std::vector<float>& out_span_embeds,
                                           int& out_span_len,
                                           hipStream_t stream) const {
    if (!loaded_) throw std::runtime_error("DeepSeekV4VisionEncoder not loaded");
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    ImageSpec spec;
    spec.min_pixels = 295936;   // 544^2 (DeepSeek-V4.1 config.json vision_min_pixels)
    spec.max_pixels = 840 * 840;
    spec.patch_factor = cfg_.patch_size * cfg_.downsample_ratio; // 42
    RgbImage img = adjust_image_for_model(raw_img, spec);

    const int gh = img.height / cfg_.patch_size;
    const int gw = img.width  / cfg_.patch_size;
    const int N_p = gh * gw;
    const int r = cfg_.downsample_ratio; // 3
    const int mh = (gh + r - 1) / r;
    const int mw = (gw + r - 1) / r;
    const int N_feat = mh * mw;
    out_span_len = 1 + mh * (mw + 1) + 1;

    const int D = cfg_.hidden_size;       // 1024
    const int I = cfg_.intermediate_size; // 2816
    const int H_lm = cfg_.out_hidden_size;// 5120
    const int patch_dim = 3 * cfg_.patch_size * cfg_.patch_size; // 588
    const int al_in = D * r * r;          // 9216

    uint8_t* d_rgb = nullptr;
    float *d_patches = nullptr, *d_h = nullptr, *d_norm = nullptr;
    float *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_gu = nullptr, *d_act = nullptr;
    float *d_unfold = nullptr, *d_al = nullptr, *d_feat = nullptr, *d_span = nullptr;

    ROQ_HIP_CHECK(hipMalloc(&d_rgb,     img.rgb.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_patches, static_cast<size_t>(N_p) * patch_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_h,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_qkv,     static_cast<size_t>(N_p) * 3 * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj,    static_cast<size_t>(N_p) * D * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gu,      static_cast<size_t>(N_p) * 2 * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_act,     static_cast<size_t>(N_p) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_unfold,  static_cast<size_t>(N_feat) * al_in * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_al,      static_cast<size_t>(N_feat) * H_lm * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_feat,    static_cast<size_t>(N_feat) * H_lm * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_span,    static_cast<size_t>(out_span_len) * H_lm * sizeof(float)));

    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb, img.rgb.data(), img.rgb.size(), hipMemcpyHostToDevice, stream));

    // 1. Patch extract (mean=0.5, std=0.5) -> patch_embed.proj + bias
    launch_mm_extract_patches_chw(d_rgb, d_patches, 1, 1, img.height, img.width, gh, gw,
                                  cfg_.patch_size, 1, 0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, stream);
    run_mm_linear(patch_proj_, d_patches, d_h, nullptr, N_p, cb, stream);
    launch_mm_bias_act_residual(d_h, d_patch_bias_, d_h, N_p, D, 0, stream);

    // 2. 32 DeepSeek-V4.1 ViT Blocks (RMSNorm 1e-6 + 2D RoPE + Full Flash Attn + SwiGLU)
    for (int i = 0; i < cfg_.depth; ++i) {
        const auto& b = blocks_[i];
        launch_mm_rmsnorm(d_h, b.d_norm1, d_norm, N_p, D, cfg_.rms_eps, stream);
        run_mm_linear(b.wqkv, d_norm, d_qkv, nullptr, N_p, cb, stream);
        launch_mm_2d_rope_qkv(d_qkv, nullptr, nullptr, b.d_wqkv_b, nullptr, nullptr,
                              d_q, d_k, d_v, 1, gh, gw, cfg_.num_heads, cfg_.head_dim,
                              cfg_.rope_theta, VisionRopeMode::DEEPSEEK_V41, stream);
        launch_mm_flash_attn(d_q, d_k, d_v, d_attn, 1, gh, gw, cfg_.num_heads, cfg_.head_dim, 0, stream);
        run_mm_linear(b.wo, d_attn, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, b.d_wo_b, d_h, N_p, D, 3, stream);

        launch_mm_rmsnorm(d_h, b.d_norm2, d_norm, N_p, D, cfg_.rms_eps, stream);
        run_mm_linear(b.mlp_w1, d_norm, d_gu, nullptr, N_p, cb, stream);
        launch_mm_swiglu(d_gu, nullptr, d_act, N_p, I, stream);
        run_mm_linear(b.mlp_w2, d_act, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, nullptr, d_h, N_p, D, 3, stream);
    }

    // 3. vision.norm -> 3x3 Unfold (with right/bottom zero-pad) -> Aligner (GELU) -> Boundary Span
    launch_mm_rmsnorm(d_h, d_final_norm_, d_norm, N_p, D, cfg_.rms_eps, stream);
    launch_mm_spatial_unfold(d_norm, d_unfold, 1, gh, gw, D, r, stream);
    run_mm_linear(aligner_w1_, d_unfold, d_al, nullptr, N_feat, cb, stream);
    launch_mm_bias_act_residual(d_al, d_aligner_b1_, d_al, N_feat, H_lm, 2, stream); // exact GELU
    run_mm_linear(aligner_w2_, d_al, d_feat, nullptr, N_feat, cb, stream);
    launch_mm_bias_act_residual(d_feat, d_aligner_b2_, d_feat, N_feat, H_lm, 0, stream);
    launch_mm_dsv4_build_span(d_feat, d_img_start_, d_img_newline_, d_img_end_, d_span, mh, mw, H_lm, stream);

    out_span_embeds.resize(static_cast<size_t>(out_span_len) * H_lm);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_span_embeds.data(), d_span, out_span_embeds.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb); (void)hipFree(d_patches); (void)hipFree(d_h); (void)hipFree(d_norm);
    (void)hipFree(d_qkv); (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_attn); (void)hipFree(d_proj); (void)hipFree(d_gu); (void)hipFree(d_act);
    (void)hipFree(d_unfold); (void)hipFree(d_al); (void)hipFree(d_feat); (void)hipFree(d_span);
}

} // namespace roq
