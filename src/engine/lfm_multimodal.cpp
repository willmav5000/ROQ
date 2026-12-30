// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lfm_multimodal.h"
#include "roq/hip_utils.h"
#include "roq/multimodal_vision.h"
#include "roq/quantizer.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace fs = std::filesystem;

namespace roq {

namespace {

inline float bf16_to_f32_h(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float* upload_fp32(const std::vector<float>& v, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* d = nullptr;
    size_t bytes = v.size() * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&d, bytes));
    ROQ_HIP_CHECK(hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return d;
}

float* load_roq_vec(const RoqReader& reader, const std::string& name, int dev, size_t& vram, bool optional = false) {
    const auto* e = reader.find_tensor(name);
    if (!e) {
        if (optional) return nullptr;
        throw std::runtime_error("Missing LFM multimodal tensor in .roq: " + name);
    }
    size_t n = 1;
    for (uint32_t d = 0; d < e->ndims; ++d) n *= e->shape[d];
    std::vector<float> tmp(n);
    const void* p = reader.tensor_ptr(*e);
    Codec c = static_cast<Codec>(e->codec);
    if (c == Codec::FP32) {
        std::memcpy(tmp.data(), p, n * sizeof(float));
    } else if (c == Codec::BF16) {
        const uint16_t* b = static_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_to_f32_h(b[i]);
    } else {
        throw std::runtime_error("Unsupported 1D/conv codec in .roq: " + name);
    }
    return upload_fp32(tmp, dev, vram);
}

DeviceMatrix load_roq_mat(const RoqReader& reader, const std::string& name, int dev, size_t& vram,
                          int ov_rows = 0, int ov_cols = 0) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Missing LFM multimodal matrix in .roq: " + name);
    int rows = (ov_rows > 0) ? ov_rows : static_cast<int>(e->shape[0]);
    int cols = (ov_cols > 0) ? ov_cols : static_cast<int>(e->shape[1]);
    Codec c = static_cast<Codec>(e->codec);

    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.codec = c;
    m.hadamard_seed = e->hadamard_seed;
    m.bytes = e->data_bytes;
    if (codec_supports_soa(c) && (cols % 128 == 0)) {
        std::vector<uint8_t> soa(e->data_bytes);
        std::memcpy(soa.data(), reader.tensor_ptr(*e), e->data_bytes);
        repack_matrix_aos_to_soa(soa.data(), rows, cols, c);
        m.is_soa = true;
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, soa.data(), m.bytes, hipMemcpyHostToDevice));
    } else {
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, reader.tensor_ptr(*e), m.bytes, hipMemcpyHostToDevice));
    }
    vram += m.bytes;
    return m;
}

DeviceMatrix load_st_mat(const SafeTensorsDir& st, const std::string& name, int dev, size_t& vram,
                         bool quantize_fp8m, int ov_rows = 0, int ov_cols = 0) {
    const auto& ti = st.info(name);
    int rows = (ov_rows > 0) ? ov_rows : static_cast<int>(ti.shape[0]);
    int cols = (ov_cols > 0) ? ov_cols : static_cast<int>(ti.shape[1]);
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

void run_mat(const DeviceMatrix& mat, const float* d_in, float* d_out, int T, hipStream_t stream) {
    if (mat.codec == Codec::BF16) {
        launch_bf16_linear(d_in, static_cast<const uint16_t*>(mat.d_ptr), d_out, T, mat.rows, mat.cols, stream, false);
        return;
    }
    DeviceCodebooks empty_cb{};
    if (T >= 16) {
        launch_roq_gemm_wmma(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                             mat.codec, empty_cb, stream, false, mat.is_soa);
    } else {
        launch_roq_gemv(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                        mat.codec, empty_cb, stream, false, 0, 0.0f, mat.is_soa);
    }
}

void ff_ptr(float*& p) {
    if (p) { (void)hipFree(p); p = nullptr; }
}

// ============================================================================
// Slaney Mel Scale & Exact 128-bin Filterbank matching transformers.audio_utils.mel_filter_bank
// ============================================================================
double hz_to_mel_slaney(double freq) {
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = 15.0; // 1000 / (200/3)
    constexpr double logstep = 27.0 / std::log(6.4);
    if (freq >= min_log_hz) return min_log_mel + std::log(freq / min_log_hz) * logstep;
    return 3.0 * freq / 200.0;
}

double mel_to_hz_slaney(double mel) {
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = 15.0;
    constexpr double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * std::exp(logstep * (mel - min_log_mel));
    return 200.0 * mel / 3.0;
}

// Returns [n_mels, n_bins] row-major FP32 filterbank
std::vector<float> build_slaney_mel_filters(int n_bins, int n_mels, double f_min, double f_max, double sr) {
    std::vector<double> fft_freqs(n_bins);
    for (int i = 0; i < n_bins; ++i) fft_freqs[i] = (sr * 0.5) * i / (n_bins - 1);

    double mel_min = hz_to_mel_slaney(f_min);
    double mel_max = hz_to_mel_slaney(f_max);
    std::vector<double> filter_freqs(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        double m = mel_min + (mel_max - mel_min) * i / (n_mels + 1);
        filter_freqs[i] = mel_to_hz_slaney(m);
    }

    std::vector<float> fb(static_cast<size_t>(n_mels) * n_bins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        double f_left = filter_freqs[m];
        double f_center = filter_freqs[m + 1];
        double f_right = filter_freqs[m + 2];
        double enorm = 2.0 / (f_right - f_left);
        for (int b = 0; b < n_bins; ++b) {
            double f = fft_freqs[b];
            double down = (f - f_left) / (f_center - f_left);
            double up   = (f_right - f) / (f_right - f_center);
            double w = std::max(0.0, std::min(down, up)) * enorm;
            fb[static_cast<size_t>(m) * n_bins + b] = static_cast<float>(w);
        }
    }
    return fb;
}

} // namespace

// ============================================================================
// 1. Lfm3VisionEncoder
// ============================================================================
void Lfm3VisionEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    patchifier_.free_on(device_id_);
    ff_ptr(d_embed_norm_);
    for (auto& ly : layers_) {
        ff_ptr(ly.d_op_norm);
        ff_ptr(ly.d_ffn_norm);
        ly.conv_in_proj.free_on(device_id_);
        ff_ptr(ly.d_spatial_conv);
        ly.conv_out_proj.free_on(device_id_);
        ly.q_proj.free_on(device_id_);
        ly.k_proj.free_on(device_id_);
        ly.v_proj.free_on(device_id_);
        ly.out_proj.free_on(device_id_);
        ff_ptr(ly.d_q_norm);
        ff_ptr(ly.d_k_norm);
        ly.w1.free_on(device_id_);
        ly.w3.free_on(device_id_);
        ly.w2.free_on(device_id_);
    }
    layers_.clear();
    ff_ptr(d_proj_ln_w_);
    ff_ptr(d_proj_ln_b_);
    proj_lin1_.free_on(device_id_);
    proj_lin2_.free_on(device_id_);
    ff_ptr(d_proj_b1_);
    ff_ptr(d_proj_b2_);
    vram_bytes_ = 0;
    loaded_ = false;
}

void Lfm3VisionEncoder::load_from_roq(const RoqReader& reader, const LfmVisionConfig& cfg, int device_id) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    patchifier_ = load_roq_mat(reader, "model.vision_tower.patchifier.weight", device_id_, vram_bytes_);
    d_embed_norm_ = load_roq_vec(reader, "model.vision_tower.embedding_norm.weight", device_id_, vram_bytes_);

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& ly = layers_[i];
        std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        ly.is_attn = (i < static_cast<int>(cfg_.layer_types.size()) &&
                      cfg_.layer_types[i] != LfmLayerKind::CONV);
        ly.d_op_norm  = load_roq_vec(reader, p + "operator_norm.weight", device_id_, vram_bytes_);
        ly.d_ffn_norm = load_roq_vec(reader, p + "ffn_norm.weight", device_id_, vram_bytes_);
        if (ly.is_attn) {
            ly.q_proj   = load_roq_mat(reader, p + "self_attn.q_proj.weight", device_id_, vram_bytes_);
            ly.k_proj   = load_roq_mat(reader, p + "self_attn.k_proj.weight", device_id_, vram_bytes_);
            ly.v_proj   = load_roq_mat(reader, p + "self_attn.v_proj.weight", device_id_, vram_bytes_);
            ly.out_proj = load_roq_mat(reader, p + "self_attn.out_proj.weight", device_id_, vram_bytes_);
            ly.d_q_norm = load_roq_vec(reader, p + "self_attn.q_layernorm.weight", device_id_, vram_bytes_);
            ly.d_k_norm = load_roq_vec(reader, p + "self_attn.k_layernorm.weight", device_id_, vram_bytes_);
        } else {
            ly.conv_in_proj   = load_roq_mat(reader, p + "conv.in_proj.weight", device_id_, vram_bytes_);
            ly.d_spatial_conv = load_roq_vec(reader, p + "conv.spatial_conv.weight", device_id_, vram_bytes_);
            ly.conv_out_proj  = load_roq_mat(reader, p + "conv.out_proj.weight", device_id_, vram_bytes_);
        }
        ly.w1 = load_roq_mat(reader, p + "feed_forward.w1.weight", device_id_, vram_bytes_);
        ly.w3 = load_roq_mat(reader, p + "feed_forward.w3.weight", device_id_, vram_bytes_);
        ly.w2 = load_roq_mat(reader, p + "feed_forward.w2.weight", device_id_, vram_bytes_);
    }

    d_proj_ln_w_ = load_roq_vec(reader, "model.multi_modal_projector.layer_norm.weight", device_id_, vram_bytes_);
    d_proj_ln_b_ = load_roq_vec(reader, "model.multi_modal_projector.layer_norm.bias", device_id_, vram_bytes_);
    proj_lin1_   = load_roq_mat(reader, "model.multi_modal_projector.linear_1.weight", device_id_, vram_bytes_);
    d_proj_b1_   = load_roq_vec(reader, "model.multi_modal_projector.linear_1.bias", device_id_, vram_bytes_, true);
    proj_lin2_   = load_roq_mat(reader, "model.multi_modal_projector.linear_2.weight", device_id_, vram_bytes_);
    d_proj_b2_   = load_roq_vec(reader, "model.multi_modal_projector.linear_2.bias", device_id_, vram_bytes_, true);
    lm_hidden_   = proj_lin2_.rows;
    loaded_ = true;
}

void Lfm3VisionEncoder::load_from_safetensors(const SafeTensorsDir& st, const LfmVisionConfig& cfg,
                                              int device_id, bool quantize_fp8m) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    patchifier_   = load_st_mat(st, "model.vision_tower.patchifier.weight", device_id_, vram_bytes_, quantize_fp8m);
    d_embed_norm_ = upload_fp32(st.read_as_fp32("model.vision_tower.embedding_norm.weight"), device_id_, vram_bytes_);

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& ly = layers_[i];
        std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        ly.is_attn = (i < static_cast<int>(cfg_.layer_types.size()) &&
                      cfg_.layer_types[i] != LfmLayerKind::CONV);
        ly.d_op_norm  = upload_fp32(st.read_as_fp32(p + "operator_norm.weight"), device_id_, vram_bytes_);
        ly.d_ffn_norm = upload_fp32(st.read_as_fp32(p + "ffn_norm.weight"), device_id_, vram_bytes_);
        if (ly.is_attn) {
            ly.q_proj   = load_st_mat(st, p + "self_attn.q_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.k_proj   = load_st_mat(st, p + "self_attn.k_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.v_proj   = load_st_mat(st, p + "self_attn.v_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.out_proj = load_st_mat(st, p + "self_attn.out_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.d_q_norm = upload_fp32(st.read_as_fp32(p + "self_attn.q_layernorm.weight"), device_id_, vram_bytes_);
            ly.d_k_norm = upload_fp32(st.read_as_fp32(p + "self_attn.k_layernorm.weight"), device_id_, vram_bytes_);
        } else {
            ly.conv_in_proj   = load_st_mat(st, p + "conv.in_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.d_spatial_conv = upload_fp32(st.read_as_fp32(p + "conv.spatial_conv.weight"), device_id_, vram_bytes_);
            ly.conv_out_proj  = load_st_mat(st, p + "conv.out_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
        }
        ly.w1 = load_st_mat(st, p + "feed_forward.w1.weight", device_id_, vram_bytes_, quantize_fp8m);
        ly.w3 = load_st_mat(st, p + "feed_forward.w3.weight", device_id_, vram_bytes_, quantize_fp8m);
        ly.w2 = load_st_mat(st, p + "feed_forward.w2.weight", device_id_, vram_bytes_, quantize_fp8m);
    }

    d_proj_ln_w_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.layer_norm.weight"), device_id_, vram_bytes_);
    d_proj_ln_b_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.layer_norm.bias"), device_id_, vram_bytes_);
    proj_lin1_   = load_st_mat(st, "model.multi_modal_projector.linear_1.weight", device_id_, vram_bytes_, quantize_fp8m);
    if (st.has_tensor("model.multi_modal_projector.linear_1.bias")) {
        d_proj_b1_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.linear_1.bias"), device_id_, vram_bytes_);
    }
    proj_lin2_   = load_st_mat(st, "model.multi_modal_projector.linear_2.weight", device_id_, vram_bytes_, quantize_fp8m);
    if (st.has_tensor("model.multi_modal_projector.linear_2.bias")) {
        d_proj_b2_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.linear_2.bias"), device_id_, vram_bytes_);
    }
    lm_hidden_ = proj_lin2_.rows;
    loaded_ = true;
}

void Lfm3VisionEncoder::encode_patch_grid(const uint8_t* h_rgb0, const uint8_t* h_rgb1, int H_px, int W_px,
                                          std::vector<float>& out_embeds, int& out_tokens, hipStream_t stream) {
    ROQ_HIP_CHECK(hipSetDevice(device_id_));
    const int P = cfg_.patch_size;
    const int M = cfg_.spatial_merge_size;
    const int gh = H_px / P;
    const int gw = W_px / P;
    const int N = gh * gw;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int n_q = cfg_.num_attention_heads;
    const int n_kv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const int patch_dim = 3 * 2 * P * P;
    const int out_n = N / (M * M);
    const int proj_h = proj_lin1_.rows;

    size_t rgb_bytes = static_cast<size_t>(H_px) * W_px * 3;
    uint8_t* d_rgb0 = nullptr;
    uint8_t* d_rgb1 = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_rgb0, rgb_bytes));
    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb0, h_rgb0, rgb_bytes, hipMemcpyHostToDevice, stream));
    if (h_rgb1) {
        ROQ_HIP_CHECK(hipMalloc(&d_rgb1, rgb_bytes));
        ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb1, h_rgb1, rgb_bytes, hipMemcpyHostToDevice, stream));
    }

    float *d_patches = nullptr, *d_x = nullptr, *d_norm = nullptr, *d_tmp = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr;
    float *d_gu = nullptr, *d_act = nullptr, *d_proj1 = nullptr, *d_proj2 = nullptr;

    ROQ_HIP_CHECK(hipMalloc(&d_patches, static_cast<size_t>(N) * patch_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x,       static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tmp,     static_cast<size_t>(N) * std::max(3 * H, 2 * I) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(N) * n_q * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(N) * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(N) * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gu,      static_cast<size_t>(N) * 2 * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_act,     static_cast<size_t>(N) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj1,   static_cast<size_t>(out_n) * proj_h * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj2,   static_cast<size_t>(out_n) * lm_hidden_ * sizeof(float)));

    // 1. Patch extract -> linear patchifier -> embedding_norm
    launch_lfm3_vis_extract_patches(d_rgb0, d_rgb1, d_patches, H_px, W_px, P, M, stream);
    run_mat(patchifier_, d_patches, d_norm, N, stream);
    launch_lfm_rmsnorm(d_norm, d_embed_norm_, d_x, N, H, cfg_.norm_eps, stream);

    // 2. 14 hybrid Conv2d + Axial-RoPE GQA layers
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& ly = layers_[i];
        launch_lfm_rmsnorm(d_x, ly.d_op_norm, d_norm, N, H, cfg_.norm_eps, stream);
        if (ly.is_attn) {
            run_mat(ly.q_proj, d_norm, d_q, N, stream);
            run_mat(ly.k_proj, d_norm, d_k, N, stream);
            run_mat(ly.v_proj, d_norm, d_v, N, stream);
            launch_lfm3_vis_axial_rope_qk(d_q, d_k, ly.d_q_norm, ly.d_k_norm, gh, gw, M,
                                          n_q, n_kv, hd, cfg_.norm_eps, cfg_.rope_theta, stream);
            launch_lfm_direct_gqa(d_q, d_k, d_v, nullptr, d_attn, N, n_q, n_kv, hd, false, 0, stream);
            run_mat(ly.out_proj, d_attn, d_tmp, N, stream);
        } else {
            run_mat(ly.conv_in_proj, d_norm, d_tmp, N, stream);
            launch_lfm3_vis_conv2d(d_tmp, ly.d_spatial_conv, d_attn, gh, gw, M, H, stream);
            run_mat(ly.conv_out_proj, d_attn, d_tmp, N, stream);
        }
        launch_lfm_residual_add(d_x, d_tmp, N * H, stream);

        // SwiGLU FFN
        launch_lfm_rmsnorm(d_x, ly.d_ffn_norm, d_norm, N, H, cfg_.norm_eps, stream);
        run_mat(ly.w1, d_norm, d_gu, N, stream);
        run_mat(ly.w3, d_norm, d_act, N, stream);
        // Reuse mm_swiglu_sep (silu(w1)*w3)
        launch_swiglu_mul(d_gu, d_act, d_act, N * I, stream);
        run_mat(ly.w2, d_act, d_tmp, N, stream);
        launch_lfm_residual_add(d_x, d_tmp, N * H, stream);
    }

    // 3. Multimodal Projector: LayerNorm(1024, 1e-6) -> reshape(-1, 4096) -> linear_1 -> erf GELU -> linear_2
    launch_mm_layernorm(d_x, d_proj_ln_w_, d_proj_ln_b_, d_norm, N, H, cfg_.projector_layer_norm_eps, stream);
    run_mat(proj_lin1_, d_norm, d_proj1, out_n, stream);
    launch_lfm_bias_act(d_proj1, d_proj_b1_, out_n, proj_h, 1, stream); // exact erf GELU
    run_mat(proj_lin2_, d_proj1, d_proj2, out_n, stream);
    if (d_proj_b2_) launch_lfm_bias_act(d_proj2, d_proj_b2_, out_n, lm_hidden_, 0, stream);

    out_tokens = out_n;
    size_t prev_sz = out_embeds.size();
    out_embeds.resize(prev_sz + static_cast<size_t>(out_n) * lm_hidden_);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data() + prev_sz, d_proj2,
                                 static_cast<size_t>(out_n) * lm_hidden_ * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb0);
    if (d_rgb1) (void)hipFree(d_rgb1);
    (void)hipFree(d_patches); (void)hipFree(d_x); (void)hipFree(d_norm); (void)hipFree(d_tmp);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_attn);
    (void)hipFree(d_gu); (void)hipFree(d_act); (void)hipFree(d_proj1); (void)hipFree(d_proj2);
}

void Lfm3VisionEncoder::encode_image(const RgbImage& img, std::vector<float>& out_embeds, int& out_num_tokens,
                                     hipStream_t stream) {
    if (!loaded_) throw std::runtime_error("Lfm3VisionEncoder not loaded");
    int factor = cfg_.patch_size * cfg_.spatial_merge_size; // 32
    ImageSpec spec{65536, 1024 * 1024, factor, 0, true};
    RgbImage adj = ((img.width % factor) == 0 && (img.height % factor) == 0 &&
                    img.width >= factor && img.height >= factor)
                   ? img : adjust_image_for_model(img, spec);
    out_embeds.clear();
    encode_patch_grid(adj.rgb.data(), nullptr, adj.height, adj.width, out_embeds, out_num_tokens, stream);
}

void Lfm3VisionEncoder::encode_video(const VideoClip& vc, std::vector<float>& out_embeds,
                                     std::vector<int>& out_tokens_per_group,
                                     std::vector<double>& out_timestamps, hipStream_t stream) {
    if (!loaded_) throw std::runtime_error("Lfm3VisionEncoder not loaded");
    out_embeds.clear();
    out_tokens_per_group.clear();
    out_timestamps.clear();
    if (vc.frames.empty()) return;

    int factor = cfg_.patch_size * cfg_.spatial_merge_size;
    ImageSpec fspec{16384, 512 * 512, factor, 0, true};
    int nf = static_cast<int>(vc.frames.size());
    int n_groups = (nf + 1) / 2;
    for (int g = 0; g < n_groups; ++g) {
        int i0 = g * 2;
        int i1 = std::min(i0 + 1, nf - 1);
        RgbImage f0 = ((vc.frames[i0].width % factor) == 0 && (vc.frames[i0].height % factor) == 0)
                      ? vc.frames[i0] : adjust_image_for_model(vc.frames[i0], fspec);
        RgbImage f1 = (i1 == i0) ? f0 :
                      ((vc.frames[i1].width == f0.width && vc.frames[i1].height == f0.height)
                       ? vc.frames[i1] : adjust_image_for_model(vc.frames[i1], {f0.width * f0.height, f0.width * f0.height, factor, 0, true}));
        int ntok = 0;
        encode_patch_grid(f0.rgb.data(), f1.rgb.data(), f0.height, f0.width, out_embeds, ntok, stream);
        out_tokens_per_group.push_back(ntok);
        double t0 = (i0 < static_cast<int>(vc.timestamps_sec.size())) ? vc.timestamps_sec[i0] : (i0 * 0.5);
        double t1 = (i1 < static_cast<int>(vc.timestamps_sec.size())) ? vc.timestamps_sec[i1] : (i1 * 0.5);
        out_timestamps.push_back(0.5 * (t0 + t1));
    }
}

// ============================================================================
// 2. Lfm3AudioEncoder (128-mel Slaney STFT + Downsampler + 17L LFM2 + Projector)
// ============================================================================
void Lfm3AudioEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    ff_ptr(d_conv_in_w_);  ff_ptr(d_conv_in_b_);
    ff_ptr(d_conv_mid_w_); ff_ptr(d_conv_mid_b_);
    ff_ptr(d_lin_mid_w_);  ff_ptr(d_lin_mid_b_);
    ff_ptr(d_conv_end_w_); ff_ptr(d_conv_end_b_);
    ff_ptr(d_lin_end_w_);  ff_ptr(d_lin_end_b_);
    lin_out_w_.free_on(device_id_);
    ff_ptr(d_lin_out_b_);
    for (auto& ly : layers_) {
        ff_ptr(ly.d_op_norm);
        ff_ptr(ly.d_ffn_norm);
        ly.conv_in_proj.free_on(device_id_);
        ly.conv_out_proj.free_on(device_id_);
        ff_ptr(ly.d_conv_w);
        ly.q_proj.free_on(device_id_);
        ly.k_proj.free_on(device_id_);
        ly.v_proj.free_on(device_id_);
        ly.out_proj.free_on(device_id_);
        ff_ptr(ly.d_q_norm);
        ff_ptr(ly.d_k_norm);
        ly.w1.free_on(device_id_);
        ly.w3.free_on(device_id_);
        ly.w2.free_on(device_id_);
    }
    layers_.clear();
    ff_ptr(d_embed_norm_);
    ff_ptr(d_proj_ln_w_); ff_ptr(d_proj_ln_b_);
    proj_lin1_.free_on(device_id_);
    proj_lin2_.free_on(device_id_);
    ff_ptr(d_proj_b1_); ff_ptr(d_proj_b2_);
    vram_bytes_ = 0;
    loaded_ = false;
}

void Lfm3AudioEncoder::load_from_roq(const RoqReader& reader, const LfmAudioEncoderConfig& cfg, int device_id) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    d_conv_in_w_  = load_roq_vec(reader, "model.audio_encoder.downsample.conv_in.weight", device_id_, vram_bytes_);
    d_conv_in_b_  = load_roq_vec(reader, "model.audio_encoder.downsample.conv_in.bias", device_id_, vram_bytes_);
    d_conv_mid_w_ = load_roq_vec(reader, "model.audio_encoder.downsample.conv_mid.weight", device_id_, vram_bytes_);
    d_conv_mid_b_ = load_roq_vec(reader, "model.audio_encoder.downsample.conv_mid.bias", device_id_, vram_bytes_);
    d_lin_mid_w_  = load_roq_vec(reader, "model.audio_encoder.downsample.lin_mid.weight", device_id_, vram_bytes_);
    d_lin_mid_b_  = load_roq_vec(reader, "model.audio_encoder.downsample.lin_mid.bias", device_id_, vram_bytes_);
    d_conv_end_w_ = load_roq_vec(reader, "model.audio_encoder.downsample.conv_end.weight", device_id_, vram_bytes_);
    d_conv_end_b_ = load_roq_vec(reader, "model.audio_encoder.downsample.conv_end.bias", device_id_, vram_bytes_);
    d_lin_end_w_  = load_roq_vec(reader, "model.audio_encoder.downsample.lin_end.weight", device_id_, vram_bytes_);
    d_lin_end_b_  = load_roq_vec(reader, "model.audio_encoder.downsample.lin_end.bias", device_id_, vram_bytes_);
    lin_out_w_    = load_roq_mat(reader, "model.audio_encoder.downsample.lin_out.weight", device_id_, vram_bytes_,
                                 cfg_.hidden_size, cfg_.conv_channels * (cfg_.num_mel_bins / 8));
    d_lin_out_b_  = load_roq_vec(reader, "model.audio_encoder.downsample.lin_out.bias", device_id_, vram_bytes_);

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& ly = layers_[i];
        std::string p = "model.audio_encoder.lfm.layers." + std::to_string(i) + ".";
        ly.is_attn = (i < static_cast<int>(cfg_.layer_types.size()) &&
                      cfg_.layer_types[i] != LfmLayerKind::CONV);
        ly.d_op_norm  = load_roq_vec(reader, p + "operator_norm.weight", device_id_, vram_bytes_);
        ly.d_ffn_norm = load_roq_vec(reader, p + "ffn_norm.weight", device_id_, vram_bytes_);
        if (ly.is_attn) {
            ly.q_proj   = load_roq_mat(reader, p + "self_attn.q_proj.weight", device_id_, vram_bytes_);
            ly.k_proj   = load_roq_mat(reader, p + "self_attn.k_proj.weight", device_id_, vram_bytes_);
            ly.v_proj   = load_roq_mat(reader, p + "self_attn.v_proj.weight", device_id_, vram_bytes_);
            ly.out_proj = load_roq_mat(reader, p + "self_attn.out_proj.weight", device_id_, vram_bytes_);
            ly.d_q_norm = load_roq_vec(reader, p + "self_attn.q_layernorm.weight", device_id_, vram_bytes_);
            ly.d_k_norm = load_roq_vec(reader, p + "self_attn.k_layernorm.weight", device_id_, vram_bytes_);
        } else {
            ly.conv_in_proj  = load_roq_mat(reader, p + "conv.in_proj.weight", device_id_, vram_bytes_);
            ly.d_conv_w      = load_roq_vec(reader, p + "conv.conv.weight", device_id_, vram_bytes_);
            ly.conv_out_proj = load_roq_mat(reader, p + "conv.out_proj.weight", device_id_, vram_bytes_);
        }
        ly.w1 = load_roq_mat(reader, p + "feed_forward.w1.weight", device_id_, vram_bytes_);
        ly.w3 = load_roq_mat(reader, p + "feed_forward.w3.weight", device_id_, vram_bytes_);
        ly.w2 = load_roq_mat(reader, p + "feed_forward.w2.weight", device_id_, vram_bytes_);
    }
    d_embed_norm_ = load_roq_vec(reader, "model.audio_encoder.lfm.embedding_norm.weight", device_id_, vram_bytes_);

    d_proj_ln_w_ = load_roq_vec(reader, "model.audio_projector.layer_norm.weight", device_id_, vram_bytes_);
    d_proj_ln_b_ = load_roq_vec(reader, "model.audio_projector.layer_norm.bias", device_id_, vram_bytes_);
    proj_lin1_   = load_roq_mat(reader, "model.audio_projector.linear_1.weight", device_id_, vram_bytes_);
    d_proj_b1_   = load_roq_vec(reader, "model.audio_projector.linear_1.bias", device_id_, vram_bytes_);
    proj_lin2_   = load_roq_mat(reader, "model.audio_projector.linear_2.weight", device_id_, vram_bytes_);
    d_proj_b2_   = load_roq_vec(reader, "model.audio_projector.linear_2.bias", device_id_, vram_bytes_);
    lm_hidden_   = proj_lin2_.rows;
    loaded_ = true;
}

void Lfm3AudioEncoder::load_from_safetensors(const SafeTensorsDir& st, const LfmAudioEncoderConfig& cfg,
                                             int device_id, bool quantize_fp8m) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    d_conv_in_w_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.conv_in.weight"), device_id_, vram_bytes_);
    d_conv_in_b_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.conv_in.bias"), device_id_, vram_bytes_);
    d_conv_mid_w_ = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.conv_mid.weight"), device_id_, vram_bytes_);
    d_conv_mid_b_ = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.conv_mid.bias"), device_id_, vram_bytes_);
    d_lin_mid_w_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.lin_mid.weight"), device_id_, vram_bytes_);
    d_lin_mid_b_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.lin_mid.bias"), device_id_, vram_bytes_);
    d_conv_end_w_ = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.conv_end.weight"), device_id_, vram_bytes_);
    d_conv_end_b_ = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.conv_end.bias"), device_id_, vram_bytes_);
    d_lin_end_w_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.lin_end.weight"), device_id_, vram_bytes_);
    d_lin_end_b_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.lin_end.bias"), device_id_, vram_bytes_);
    lin_out_w_    = load_st_mat(st, "model.audio_encoder.downsample.lin_out.weight", device_id_, vram_bytes_,
                                quantize_fp8m, cfg_.hidden_size, cfg_.conv_channels * (cfg_.num_mel_bins / 8));
    d_lin_out_b_  = upload_fp32(st.read_as_fp32("model.audio_encoder.downsample.lin_out.bias"), device_id_, vram_bytes_);

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& ly = layers_[i];
        std::string p = "model.audio_encoder.lfm.layers." + std::to_string(i) + ".";
        ly.is_attn = (i < static_cast<int>(cfg_.layer_types.size()) &&
                      cfg_.layer_types[i] != LfmLayerKind::CONV);
        ly.d_op_norm  = upload_fp32(st.read_as_fp32(p + "operator_norm.weight"), device_id_, vram_bytes_);
        ly.d_ffn_norm = upload_fp32(st.read_as_fp32(p + "ffn_norm.weight"), device_id_, vram_bytes_);
        if (ly.is_attn) {
            ly.q_proj   = load_st_mat(st, p + "self_attn.q_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.k_proj   = load_st_mat(st, p + "self_attn.k_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.v_proj   = load_st_mat(st, p + "self_attn.v_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.out_proj = load_st_mat(st, p + "self_attn.out_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.d_q_norm = upload_fp32(st.read_as_fp32(p + "self_attn.q_layernorm.weight"), device_id_, vram_bytes_);
            ly.d_k_norm = upload_fp32(st.read_as_fp32(p + "self_attn.k_layernorm.weight"), device_id_, vram_bytes_);
        } else {
            ly.conv_in_proj  = load_st_mat(st, p + "conv.in_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
            ly.d_conv_w      = upload_fp32(st.read_as_fp32(p + "conv.conv.weight"), device_id_, vram_bytes_);
            ly.conv_out_proj = load_st_mat(st, p + "conv.out_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
        }
        ly.w1 = load_st_mat(st, p + "feed_forward.w1.weight", device_id_, vram_bytes_, quantize_fp8m);
        ly.w3 = load_st_mat(st, p + "feed_forward.w3.weight", device_id_, vram_bytes_, quantize_fp8m);
        ly.w2 = load_st_mat(st, p + "feed_forward.w2.weight", device_id_, vram_bytes_, quantize_fp8m);
    }
    d_embed_norm_ = upload_fp32(st.read_as_fp32("model.audio_encoder.lfm.embedding_norm.weight"), device_id_, vram_bytes_);

    d_proj_ln_w_ = upload_fp32(st.read_as_fp32("model.audio_projector.layer_norm.weight"), device_id_, vram_bytes_);
    d_proj_ln_b_ = upload_fp32(st.read_as_fp32("model.audio_projector.layer_norm.bias"), device_id_, vram_bytes_);
    proj_lin1_   = load_st_mat(st, "model.audio_projector.linear_1.weight", device_id_, vram_bytes_, quantize_fp8m);
    d_proj_b1_   = upload_fp32(st.read_as_fp32("model.audio_projector.linear_1.bias"), device_id_, vram_bytes_);
    proj_lin2_   = load_st_mat(st, "model.audio_projector.linear_2.weight", device_id_, vram_bytes_, quantize_fp8m);
    d_proj_b2_   = upload_fp32(st.read_as_fp32("model.audio_projector.linear_2.bias"), device_id_, vram_bytes_);
    lm_hidden_   = proj_lin2_.rows;
    loaded_ = true;
}

void Lfm3AudioEncoder::compute_log_mel_slaney(const AudioClip& clip, const LfmAudioEncoderConfig& cfg,
                                              std::vector<float>& out_mel, int& out_frames) {
    // Ensure 16 kHz mono
    AudioSpec spec{cfg.sampling_rate, 1, 300.0};
    AudioClip adj = (clip.sample_rate == cfg.sampling_rate && clip.channels == 1)
                    ? clip : adjust_audio_for_model(clip, spec);

    int n_fft = cfg.n_fft;
    int hop = cfg.hop_length;
    int n_bins = n_fft / 2 + 1;
    int n_mels = cfg.num_mel_bins;

    int raw_len = static_cast<int>(adj.pcm.size());
    int padded_len = (raw_len < n_fft) ? n_fft : (raw_len + ((hop - ((raw_len - n_fft) % hop)) % hop));
    std::vector<float> wav(padded_len, 0.0f);
    if (raw_len > 0) std::memcpy(wav.data(), adj.pcm.data(), static_cast<size_t>(raw_len) * sizeof(float));

    out_frames = 1 + (padded_len - n_fft) / hop;

    // Periodic Hann window matching torch.hann_window(400, periodic=True)
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    std::vector<float> win(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        win[i] = static_cast<float>(0.5 - 0.5 * std::cos(kTwoPi * i / n_fft));
    }

    // Precompute DFT cosine & sine tables [n_bins, n_fft] (201 * 400 = 80K floats = 320 KB, fits L2!)
    std::vector<float> cos_tab(static_cast<size_t>(n_bins) * n_fft);
    std::vector<float> sin_tab(static_cast<size_t>(n_bins) * n_fft);
    for (int k = 0; k < n_bins; ++k) {
        for (int n = 0; n < n_fft; ++n) {
            double ang = kTwoPi * k * n / n_fft;
            cos_tab[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::cos(ang));
            sin_tab[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::sin(ang));
        }
    }

    auto mel_fb = build_slaney_mel_filters(n_bins, n_mels, 0.0, cfg.sampling_rate * 0.5, cfg.sampling_rate);
    out_mel.assign(static_cast<size_t>(n_mels) * out_frames, 0.0f);

    std::vector<float> frame(n_fft);
    std::vector<float> power(n_bins);
    for (int t = 0; t < out_frames; ++t) {
        const float* src = wav.data() + t * hop;
        for (int n = 0; n < n_fft; ++n) frame[n] = src[n] * win[n];
        for (int k = 0; k < n_bins; ++k) {
            const float* ct = cos_tab.data() + static_cast<size_t>(k) * n_fft;
            const float* st = sin_tab.data() + static_cast<size_t>(k) * n_fft;
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < n_fft; ++n) {
                re += frame[n] * ct[n];
                im -= frame[n] * st[n];
            }
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mels; ++m) {
            const float* fb = mel_fb.data() + static_cast<size_t>(m) * n_bins;
            double s = 0.0;
            for (int k = 0; k < n_bins; ++k) s += fb[k] * power[k];
            float lm = (s > 0.0) ? static_cast<float>(std::log10(s)) : cfg.log_floor;
            if (lm < cfg.log_floor) lm = cfg.log_floor;
            out_mel[static_cast<size_t>(m) * out_frames + t] = (lm + cfg.norm_offset) / cfg.norm_divisor;
        }
    }
}

void Lfm3AudioEncoder::encode_audio(const AudioClip& clip, std::vector<float>& out_embeds, int& out_num_tokens,
                                    hipStream_t stream) {
    if (!loaded_) throw std::runtime_error("Lfm3AudioEncoder not loaded");
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    std::vector<float> h_mel;
    int T0 = 0;
    compute_log_mel_slaney(clip, cfg_, h_mel, T0);
    int F0 = cfg_.num_mel_bins; // 128
    int F1 = (F0 + 1) / 2, T1 = (T0 + 1) / 2;
    int F2 = (F1 + 1) / 2, T2 = (T1 + 1) / 2;
    int F3 = (F2 + 1) / 2, T3 = (T2 + 1) / 2;
    int C  = cfg_.conv_channels; // 256
    int H  = cfg_.hidden_size;   // 768
    int I  = cfg_.intermediate_size; // 1792
    int n_q = cfg_.num_attention_heads;
    int n_kv = cfg_.num_key_value_heads;
    int hd = cfg_.head_dim;

    float *d_m0 = nullptr, *d_c1 = nullptr, *d_c2a = nullptr, *d_c2b = nullptr;
    float *d_c3a = nullptr, *d_c3b = nullptr, *d_flat = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_m0,   static_cast<size_t>(F0) * T0 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_c1,   static_cast<size_t>(C) * F1 * T1 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_c2a,  static_cast<size_t>(C) * F2 * T2 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_c2b,  static_cast<size_t>(C) * F2 * T2 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_c3a,  static_cast<size_t>(C) * F3 * T3 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_c3b,  static_cast<size_t>(C) * F3 * T3 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_flat, static_cast<size_t>(T3) * (C * F3) * sizeof(float)));

    ROQ_HIP_CHECK(hipMemcpyAsync(d_m0, h_mel.data(), h_mel.size() * sizeof(float), hipMemcpyHostToDevice, stream));

    // 1. 3x Stride-2 Downsampler -> [T3, H=768]
    launch_lfm3_audio_conv2d_s2(d_m0,  d_conv_in_w_,  d_conv_in_b_,  d_c1,  1, C, false, F0, T0, T0, true,  stream);
    launch_lfm3_audio_conv2d_s2(d_c1,  d_conv_mid_w_, d_conv_mid_b_, d_c2a, C, C, true,  F1, T1, T1, false, stream);
    launch_lfm3_audio_pw_conv2d(d_c2a, d_lin_mid_w_,  d_lin_mid_b_,  d_c2b, C, C, F2, T2, true, stream);
    launch_lfm3_audio_conv2d_s2(d_c2b, d_conv_end_w_, d_conv_end_b_, d_c3a, C, C, true,  F2, T2, T2, false, stream);
    launch_lfm3_audio_pw_conv2d(d_c3a, d_lin_end_w_,  d_lin_end_b_,  d_c3b, C, C, F3, T3, true, stream);
    launch_lfm3_audio_flatten_cft_to_tcf(d_c3b, d_flat, C, F3, T3, stream);

    float *d_x = nullptr, *d_norm = nullptr, *d_tmp = nullptr, *d_conv_st = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr;
    float *d_gu = nullptr, *d_act = nullptr, *d_proj1 = nullptr, *d_proj2 = nullptr;

    ROQ_HIP_CHECK(hipMalloc(&d_x,       static_cast<size_t>(T3) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(T3) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tmp,     static_cast<size_t>(T3) * std::max(3 * H, I) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_conv_st, static_cast<size_t>(H) * (cfg_.conv_L_cache - 1) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(T3) * n_q * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(T3) * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(T3) * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(T3) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gu,      static_cast<size_t>(T3) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_act,     static_cast<size_t>(T3) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj1,   static_cast<size_t>(T3) * lm_hidden_ * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_proj2,   static_cast<size_t>(T3) * lm_hidden_ * sizeof(float)));

    run_mat(lin_out_w_, d_flat, d_x, T3, stream);
    launch_lfm_bias_act(d_x, d_lin_out_b_, T3, H, 0, stream);

    // 2. 17-layer LFM2 backbone with causal SWA-32 attention
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& ly = layers_[i];
        launch_lfm_rmsnorm(d_x, ly.d_op_norm, d_norm, T3, H, cfg_.norm_eps, stream);
        if (ly.is_attn) {
            run_mat(ly.q_proj, d_norm, d_q, T3, stream);
            run_mat(ly.k_proj, d_norm, d_k, T3, stream);
            run_mat(ly.v_proj, d_norm, d_v, T3, stream);
            // QK-RMSNorm + full RoPE in-place (pass dummy KV cache? No: write into a tiny temporary BF16/direct?
            // Use launch_lfm_qk_rope_kv_write with d_k_cache? Wait: we only need Q & K rotated in-place!)
            // Allocate tiny temp KV or apply direct? Let's use our BF16 KV cache on d_tmp? Even cleaner:
            // reuse launch_lfm_qk_rope_kv_write into a small BF16 cache of size T3!
            LfmLayerKVCache tmp_kv;
            tmp_kv.allocate(T3, n_kv, hd, KVCodec::BF16, false, 0, device_id_);
            launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                        tmp_kv.d_k, tmp_kv.d_v, nullptr, nullptr,
                                        T3, 0, nullptr, n_q, n_kv, hd, T3, false,
                                        KVCodec::BF16, cfg_.norm_eps, cfg_.rope_theta, hd / 2, stream);
            launch_lfm_direct_gqa(d_q, d_k, d_v, nullptr, d_attn, T3, n_q, n_kv, hd,
                                  true, cfg_.sliding_window, stream);
            run_mat(ly.out_proj, d_attn, d_tmp, T3, stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            tmp_kv.free_all(device_id_);
        } else {
            ROQ_HIP_CHECK(hipMemsetAsync(d_conv_st, 0, static_cast<size_t>(H) * (cfg_.conv_L_cache - 1) * sizeof(float), stream));
            run_mat(ly.conv_in_proj, d_norm, d_tmp, T3, stream);
            launch_lfm_shortconv_prefill(d_tmp, ly.d_conv_w, nullptr, d_conv_st, d_attn,
                                         T3, H, cfg_.conv_L_cache, stream);
            run_mat(ly.conv_out_proj, d_attn, d_tmp, T3, stream);
        }
        launch_lfm_residual_add(d_x, d_tmp, T3 * H, stream);

        launch_lfm_rmsnorm(d_x, ly.d_ffn_norm, d_norm, T3, H, cfg_.norm_eps, stream);
        run_mat(ly.w1, d_norm, d_gu, T3, stream);
        run_mat(ly.w3, d_norm, d_act, T3, stream);
        launch_swiglu_mul(d_gu, d_act, d_act, T3 * I, stream);
        run_mat(ly.w2, d_act, d_tmp, T3, stream);
        launch_lfm_residual_add(d_x, d_tmp, T3 * H, stream);
    }

    launch_lfm_rmsnorm(d_x, d_embed_norm_, d_norm, T3, H, cfg_.norm_eps, stream);

    // 3. Audio projector: LayerNorm(768, 1e-5) -> linear_1(768->2048) -> GELU -> linear_2(2048->2048)
    launch_mm_layernorm(d_norm, d_proj_ln_w_, d_proj_ln_b_, d_x, T3, H, 1e-5f, stream);
    run_mat(proj_lin1_, d_x, d_proj1, T3, stream);
    launch_lfm_bias_act(d_proj1, d_proj_b1_, T3, lm_hidden_, 1, stream); // exact erf GELU
    run_mat(proj_lin2_, d_proj1, d_proj2, T3, stream);
    launch_lfm_bias_act(d_proj2, d_proj_b2_, T3, lm_hidden_, 0, stream);

    out_num_tokens = T3;
    out_embeds.resize(static_cast<size_t>(T3) * lm_hidden_);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data(), d_proj2,
                                 out_embeds.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_m0); (void)hipFree(d_c1); (void)hipFree(d_c2a); (void)hipFree(d_c2b);
    (void)hipFree(d_c3a); (void)hipFree(d_c3b); (void)hipFree(d_flat);
    (void)hipFree(d_x); (void)hipFree(d_norm); (void)hipFree(d_tmp); (void)hipFree(d_conv_st);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_attn);
    (void)hipFree(d_gu); (void)hipFree(d_act); (void)hipFree(d_proj1); (void)hipFree(d_proj2);
}

// ============================================================================
// 3. Lfm3SpeechDecoder (Depth Decoder + LiquidCodec 24 kHz WAV Decoder)
// ============================================================================
void Lfm3SpeechDecoder::free_all() {
    if (!loaded_ && !codec_loaded_) return;
    (void)hipSetDevice(device_id_);
    h_codebook_embed_bf16_.clear();
    depth_linear_.free_on(device_id_);
    ff_ptr(d_depth_bias_);
    ff_ptr(d_mask_embed_);
    for (auto& ly : depth_layers_) {
        ff_ptr(ly.d_op_norm); ff_ptr(ly.d_ffn_norm);
        ly.q_proj.free_on(device_id_); ly.k_proj.free_on(device_id_);
        ly.v_proj.free_on(device_id_); ly.o_proj.free_on(device_id_);
        ly.gate_proj.free_on(device_id_);
        ff_ptr(ly.d_q_norm); ff_ptr(ly.d_k_norm);
        ly.w1.free_on(device_id_); ly.w3.free_on(device_id_); ly.w2.free_on(device_id_);
    }
    depth_layers_.clear();
    ff_ptr(d_depth_final_norm_);
    for (auto& m : cb_emb_w_) m.free_on(device_id_);
    cb_emb_w_.clear();
    for (auto& p : d_cb_norm_) ff_ptr(p);
    d_cb_norm_.clear();

    codec_proj_out_.free_on(device_id_); ff_ptr(d_codec_proj_out_b_);
    codec_from_quantizer_.free_on(device_id_); ff_ptr(d_codec_from_quantizer_b_);
    for (auto& ly : codec_layers_) {
        ff_ptr(ly.d_op_norm); ff_ptr(ly.d_post_op_norm);
        ff_ptr(ly.d_ffn_norm); ff_ptr(ly.d_post_ffn_norm);
        ly.conv_in_proj.free_on(device_id_); ly.conv_out_proj.free_on(device_id_);
        ff_ptr(ly.d_conv_w);
        ly.q_proj.free_on(device_id_); ly.k_proj.free_on(device_id_);
        ly.v_proj.free_on(device_id_); ly.o_proj.free_on(device_id_);
        ly.gate_proj.free_on(device_id_);
        ff_ptr(ly.d_q_norm); ff_ptr(ly.d_k_norm);
        ly.w1.free_on(device_id_); ly.w3.free_on(device_id_); ly.w2.free_on(device_id_);
    }
    codec_layers_.clear();
    ff_ptr(d_codec_final_norm_);
    codec_lin_.free_on(device_id_); ff_ptr(d_codec_lin_b_);
    h_istft_window_.clear();
    vram_bytes_ = 0;
    loaded_ = false;
    codec_loaded_ = false;
}

void Lfm3SpeechDecoder::load_from_roq(const RoqReader& reader, const LfmAudioOutConfig& cfg, int device_id) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    const auto* cbe = reader.find_tensor("model.codebook_embedding.weight");
    if (!cbe) return;
    lm_hidden_ = static_cast<int>(cbe->shape[1]);
    size_t cb_elems = static_cast<size_t>(cbe->shape[0]) * cbe->shape[1];
    h_codebook_embed_bf16_.resize(cb_elems);
    std::memcpy(h_codebook_embed_bf16_.data(), reader.tensor_ptr(*cbe), cb_elems * sizeof(uint16_t));

    depth_linear_ = load_roq_mat(reader, "model.depth_decoder.depth_linear.weight", device_id_, vram_bytes_);
    d_depth_bias_ = load_roq_vec(reader, "model.depth_decoder.depth_linear.bias", device_id_, vram_bytes_);
    d_mask_embed_ = load_roq_vec(reader, "model.depth_decoder.mask_embedding", device_id_, vram_bytes_);

    depth_layers_.resize(cfg_.depth_num_layers);
    for (int i = 0; i < cfg_.depth_num_layers; ++i) {
        auto& ly = depth_layers_[i];
        std::string p = "model.depth_decoder.model.layers." + std::to_string(i) + ".";
        ly.d_op_norm  = load_roq_vec(reader, p + "operator_norm.weight", device_id_, vram_bytes_);
        ly.d_ffn_norm = load_roq_vec(reader, p + "ffn_norm.weight", device_id_, vram_bytes_);
        ly.q_proj     = load_roq_mat(reader, p + "self_attn.q_proj.weight", device_id_, vram_bytes_);
        ly.k_proj     = load_roq_mat(reader, p + "self_attn.k_proj.weight", device_id_, vram_bytes_);
        ly.v_proj     = load_roq_mat(reader, p + "self_attn.v_proj.weight", device_id_, vram_bytes_);
        ly.o_proj     = load_roq_mat(reader, p + "self_attn.o_proj.weight", device_id_, vram_bytes_);
        ly.gate_proj  = load_roq_mat(reader, p + "self_attn.gate_proj.weight", device_id_, vram_bytes_);
        ly.d_q_norm   = load_roq_vec(reader, p + "self_attn.q_norm.weight", device_id_, vram_bytes_);
        ly.d_k_norm   = load_roq_vec(reader, p + "self_attn.k_norm.weight", device_id_, vram_bytes_);
        ly.w1         = load_roq_mat(reader, p + "feed_forward.w1.weight", device_id_, vram_bytes_);
        ly.w3         = load_roq_mat(reader, p + "feed_forward.w3.weight", device_id_, vram_bytes_);
        ly.w2         = load_roq_mat(reader, p + "feed_forward.w2.weight", device_id_, vram_bytes_);
    }
    d_depth_final_norm_ = load_roq_vec(reader, "model.depth_decoder.model.embedding_norm.weight", device_id_, vram_bytes_);
    cb_emb_w_.resize(cfg_.num_codebooks);
    d_cb_norm_.resize(cfg_.num_codebooks);
    for (int cb = 0; cb < cfg_.num_codebooks; ++cb) {
        std::string p = "model.depth_decoder.depth_embeddings." + std::to_string(cb) + ".";
        cb_emb_w_[cb]  = load_roq_mat(reader, p + "embedding.weight", device_id_, vram_bytes_);
        d_cb_norm_[cb] = load_roq_vec(reader, p + "embedding_norm.weight", device_id_, vram_bytes_);
    }
    loaded_ = true;

    // Load bundled LiquidCodec decoder if present in .roq
    if (reader.find_tensor("audio_codec.from_quantizer.weight") != nullptr) {
        codec_proj_out_       = load_roq_mat(reader, "audio_codec.quantizer.project_out.weight", device_id_, vram_bytes_);
        d_codec_proj_out_b_   = load_roq_vec(reader, "audio_codec.quantizer.project_out.bias", device_id_, vram_bytes_);
        codec_from_quantizer_ = load_roq_mat(reader, "audio_codec.from_quantizer.weight", device_id_, vram_bytes_);
        d_codec_from_quantizer_b_ = load_roq_vec(reader, "audio_codec.from_quantizer.bias", device_id_, vram_bytes_);
        codec_layers_.resize(8);
        for (int i = 0; i < 8; ++i) {
            auto& ly = codec_layers_[i];
            std::string p = "audio_codec.decoder.lfm.layers." + std::to_string(i) + ".";
            ly.is_attn = (i == 2 || i == 4 || i == 6);
            ly.d_op_norm       = load_roq_vec(reader, p + "operator_norm.weight", device_id_, vram_bytes_);
            ly.d_post_op_norm  = load_roq_vec(reader, p + "post_operator_norm.weight", device_id_, vram_bytes_);
            ly.d_ffn_norm      = load_roq_vec(reader, p + "ffn_norm.weight", device_id_, vram_bytes_);
            ly.d_post_ffn_norm = load_roq_vec(reader, p + "post_ffn_norm.weight", device_id_, vram_bytes_);
            if (ly.is_attn) {
                ly.q_proj    = load_roq_mat(reader, p + "self_attn.q_proj.weight", device_id_, vram_bytes_);
                ly.k_proj    = load_roq_mat(reader, p + "self_attn.k_proj.weight", device_id_, vram_bytes_);
                ly.v_proj    = load_roq_mat(reader, p + "self_attn.v_proj.weight", device_id_, vram_bytes_);
                ly.o_proj    = load_roq_mat(reader, p + "self_attn.o_proj.weight", device_id_, vram_bytes_);
                ly.gate_proj = load_roq_mat(reader, p + "self_attn.gate_proj.weight", device_id_, vram_bytes_);
                ly.d_q_norm  = load_roq_vec(reader, p + "self_attn.q_norm.weight", device_id_, vram_bytes_);
                ly.d_k_norm  = load_roq_vec(reader, p + "self_attn.k_norm.weight", device_id_, vram_bytes_);
            } else {
                ly.conv_in_proj  = load_roq_mat(reader, p + "conv.in_proj.weight", device_id_, vram_bytes_);
                ly.d_conv_w      = load_roq_vec(reader, p + "conv.conv.weight", device_id_, vram_bytes_);
                ly.conv_out_proj = load_roq_mat(reader, p + "conv.out_proj.weight", device_id_, vram_bytes_);
            }
            ly.w1 = load_roq_mat(reader, p + "feed_forward.w1.weight", device_id_, vram_bytes_);
            ly.w3 = load_roq_mat(reader, p + "feed_forward.w3.weight", device_id_, vram_bytes_);
            ly.w2 = load_roq_mat(reader, p + "feed_forward.w2.weight", device_id_, vram_bytes_);
        }
        d_codec_final_norm_ = load_roq_vec(reader, "audio_codec.decoder.lfm.embedding_norm.weight", device_id_, vram_bytes_);
        codec_lin_          = load_roq_mat(reader, "audio_codec.decoder.lin.weight", device_id_, vram_bytes_);
        d_codec_lin_b_      = load_roq_vec(reader, "audio_codec.decoder.lin.bias", device_id_, vram_bytes_);
        const auto* win_e   = reader.find_tensor("audio_codec.decoder.istft.window");
        if (win_e) {
            h_istft_window_.resize(cfg_.codec_stft_n_fft);
            std::memcpy(h_istft_window_.data(), reader.tensor_ptr(*win_e), h_istft_window_.size() * sizeof(float));
        } else {
            h_istft_window_.resize(cfg_.codec_stft_n_fft);
            for (int i = 0; i < cfg_.codec_stft_n_fft; ++i) {
                h_istft_window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(6.283185307179586 * i / cfg_.codec_stft_n_fft));
            }
        }
        codec_loaded_ = true;
    }
}

void Lfm3SpeechDecoder::load_from_safetensors(const SafeTensorsDir& st, const std::string& audio_tok_dir,
                                              const LfmAudioOutConfig& cfg, int device_id) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    if (!st.has_tensor("model.codebook_embedding.weight")) return;
    lm_hidden_ = static_cast<int>(st.info("model.codebook_embedding.weight").shape[1]);
    h_codebook_embed_bf16_ = st.read_as_bf16("model.codebook_embedding.weight");

    depth_linear_ = load_st_mat(st, "model.depth_decoder.depth_linear.weight", device_id_, vram_bytes_, false);
    d_depth_bias_ = upload_fp32(st.read_as_fp32("model.depth_decoder.depth_linear.bias"), device_id_, vram_bytes_);
    d_mask_embed_ = upload_fp32(st.read_as_fp32("model.depth_decoder.mask_embedding"), device_id_, vram_bytes_);

    depth_layers_.resize(cfg_.depth_num_layers);
    for (int i = 0; i < cfg_.depth_num_layers; ++i) {
        auto& ly = depth_layers_[i];
        std::string p = "model.depth_decoder.model.layers." + std::to_string(i) + ".";
        ly.d_op_norm  = upload_fp32(st.read_as_fp32(p + "operator_norm.weight"), device_id_, vram_bytes_);
        ly.d_ffn_norm = upload_fp32(st.read_as_fp32(p + "ffn_norm.weight"), device_id_, vram_bytes_);
        ly.q_proj     = load_st_mat(st, p + "self_attn.q_proj.weight", device_id_, vram_bytes_, false);
        ly.k_proj     = load_st_mat(st, p + "self_attn.k_proj.weight", device_id_, vram_bytes_, false);
        ly.v_proj     = load_st_mat(st, p + "self_attn.v_proj.weight", device_id_, vram_bytes_, false);
        ly.o_proj     = load_st_mat(st, p + "self_attn.o_proj.weight", device_id_, vram_bytes_, false);
        ly.gate_proj  = load_st_mat(st, p + "self_attn.gate_proj.weight", device_id_, vram_bytes_, false);
        ly.d_q_norm   = upload_fp32(st.read_as_fp32(p + "self_attn.q_norm.weight"), device_id_, vram_bytes_);
        ly.d_k_norm   = upload_fp32(st.read_as_fp32(p + "self_attn.k_norm.weight"), device_id_, vram_bytes_);
        ly.w1         = load_st_mat(st, p + "feed_forward.w1.weight", device_id_, vram_bytes_, false);
        ly.w3         = load_st_mat(st, p + "feed_forward.w3.weight", device_id_, vram_bytes_, false);
        ly.w2         = load_st_mat(st, p + "feed_forward.w2.weight", device_id_, vram_bytes_, false);
    }
    d_depth_final_norm_ = upload_fp32(st.read_as_fp32("model.depth_decoder.model.embedding_norm.weight"), device_id_, vram_bytes_);
    cb_emb_w_.resize(cfg_.num_codebooks);
    d_cb_norm_.resize(cfg_.num_codebooks);
    for (int cb = 0; cb < cfg_.num_codebooks; ++cb) {
        std::string p = "model.depth_decoder.depth_embeddings." + std::to_string(cb) + ".";
        cb_emb_w_[cb]  = load_st_mat(st, p + "embedding.weight", device_id_, vram_bytes_, false);
        d_cb_norm_[cb] = upload_fp32(st.read_as_fp32(p + "embedding_norm.weight"), device_id_, vram_bytes_);
    }
    loaded_ = true;

    if (!audio_tok_dir.empty() && fs::exists(fs::path(audio_tok_dir) / "model.safetensors")) {
        SafeTensorsDir cst(audio_tok_dir);
        codec_proj_out_       = load_st_mat(cst, "quantizer.project_out.weight", device_id_, vram_bytes_, false);
        d_codec_proj_out_b_   = upload_fp32(cst.read_as_fp32("quantizer.project_out.bias"), device_id_, vram_bytes_);
        codec_from_quantizer_ = load_st_mat(cst, "from_quantizer.weight", device_id_, vram_bytes_, false);
        d_codec_from_quantizer_b_ = upload_fp32(cst.read_as_fp32("from_quantizer.bias"), device_id_, vram_bytes_);
        codec_layers_.resize(8);
        for (int i = 0; i < 8; ++i) {
            auto& ly = codec_layers_[i];
            std::string p = "decoder.lfm.layers." + std::to_string(i) + ".";
            ly.is_attn = (i == 2 || i == 4 || i == 6);
            ly.d_op_norm       = upload_fp32(cst.read_as_fp32(p + "operator_norm.weight"), device_id_, vram_bytes_);
            ly.d_post_op_norm  = upload_fp32(cst.read_as_fp32(p + "post_operator_norm.weight"), device_id_, vram_bytes_);
            ly.d_ffn_norm      = upload_fp32(cst.read_as_fp32(p + "ffn_norm.weight"), device_id_, vram_bytes_);
            ly.d_post_ffn_norm = upload_fp32(cst.read_as_fp32(p + "post_ffn_norm.weight"), device_id_, vram_bytes_);
            if (ly.is_attn) {
                ly.q_proj    = load_st_mat(cst, p + "self_attn.q_proj.weight", device_id_, vram_bytes_, false);
                ly.k_proj    = load_st_mat(cst, p + "self_attn.k_proj.weight", device_id_, vram_bytes_, false);
                ly.v_proj    = load_st_mat(cst, p + "self_attn.v_proj.weight", device_id_, vram_bytes_, false);
                ly.o_proj    = load_st_mat(cst, p + "self_attn.o_proj.weight", device_id_, vram_bytes_, false);
                ly.gate_proj = load_st_mat(cst, p + "self_attn.gate_proj.weight", device_id_, vram_bytes_, false);
                ly.d_q_norm  = upload_fp32(cst.read_as_fp32(p + "self_attn.q_norm.weight"), device_id_, vram_bytes_);
                ly.d_k_norm  = upload_fp32(cst.read_as_fp32(p + "self_attn.k_norm.weight"), device_id_, vram_bytes_);
            } else {
                ly.conv_in_proj  = load_st_mat(cst, p + "conv.in_proj.weight", device_id_, vram_bytes_, false);
                ly.d_conv_w      = upload_fp32(cst.read_as_fp32(p + "conv.conv.weight"), device_id_, vram_bytes_);
                ly.conv_out_proj = load_st_mat(cst, p + "conv.out_proj.weight", device_id_, vram_bytes_, false);
            }
            ly.w1 = load_st_mat(cst, p + "feed_forward.w1.weight", device_id_, vram_bytes_, false);
            ly.w3 = load_st_mat(cst, p + "feed_forward.w3.weight", device_id_, vram_bytes_, false);
            ly.w2 = load_st_mat(cst, p + "feed_forward.w2.weight", device_id_, vram_bytes_, false);
        }
        d_codec_final_norm_ = upload_fp32(cst.read_as_fp32("decoder.lfm.embedding_norm.weight"), device_id_, vram_bytes_);
        codec_lin_          = load_st_mat(cst, "decoder.lin.weight", device_id_, vram_bytes_, false);
        d_codec_lin_b_      = upload_fp32(cst.read_as_fp32("decoder.lin.bias"), device_id_, vram_bytes_);
        h_istft_window_     = cst.read_as_fp32("decoder.istft.window");
        codec_loaded_ = true;
    }
}

void Lfm3SpeechDecoder::embed_audio_frame_host(const std::array<int32_t, 12>& codes,
                                               std::vector<float>& out_embed) const {
    out_embed.assign(lm_hidden_, 0.0f);
    for (int cb = 0; cb < cfg_.num_codebooks; ++cb) {
        int c = std::clamp(codes[cb], 0, cfg_.codebook_size - 1);
        int row = cb * cfg_.codebook_size + c;
        const uint16_t* src = h_codebook_embed_bf16_.data() + static_cast<size_t>(row) * lm_hidden_;
        for (int i = 0; i < lm_hidden_; ++i) out_embed[i] += bf16_to_f32_h(src[i]);
    }
}

void Lfm3SpeechDecoder::sample_audio_frame(const float* d_lm_hidden, std::array<int32_t, 12>& out_codes,
                                           std::mt19937& rng, float temperature, int top_k, hipStream_t stream) {
    ROQ_HIP_CHECK(hipSetDevice(device_id_));
    const int n_cb = cfg_.num_codebooks; // 12
    const int H = cfg_.depth_hidden_size; // 1024
    const int I = cfg_.depth_intermediate_size; // 2816
    const int n_q = cfg_.depth_num_heads; // 32
    const int n_kv = cfg_.depth_num_kv_heads; // 8
    const int hd = cfg_.depth_head_dim; // 32
    const int V = cfg_.codebook_size; // 2017

    float *d_base = nullptr, *d_x = nullptr, *d_norm = nullptr, *d_tmp = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr, *d_attn = nullptr;
    float *d_gu = nullptr, *d_act = nullptr, *d_logits = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_base,   n_cb * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x,      n_cb * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,   n_cb * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tmp,    n_cb * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,      n_cb * n_q * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,      n_cb * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,      n_cb * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gate,   n_cb * n_q * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,   n_cb * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gu,     n_cb * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_act,    n_cb * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_logits, V * sizeof(float)));

    // Project LM hidden [1, 2048] -> [12, 1024] + bias
    run_mat(depth_linear_, d_lm_hidden, d_base, 1, stream);
    launch_lfm_bias_act(d_base, d_depth_bias_, 1, n_cb * H, 0, stream);

    std::array<int, 12> order;
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    out_codes.fill(0);
    std::array<bool, 12> revealed{};
    revealed.fill(false);

    std::vector<float> h_logits(V);
    std::vector<float> h_slot_base(n_cb * H), h_mask(H), h_slot_in(n_cb * H);
    ROQ_HIP_CHECK(hipMemcpyAsync(h_slot_base.data(), d_base, n_cb * H * sizeof(float), hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipMemcpyAsync(h_mask.data(), d_mask_embed_, H * sizeof(float), hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    LfmLayerKVCache tmp_kv;
    tmp_kv.allocate(n_cb, n_kv, hd, KVCodec::BF16, false, 0, device_id_);

    int cursor = 0;
    for (int step = 0; step < 3; ++step) {
        int pick_n = cfg_.maskgit_schedule[step];
        // Build depth_in[cb] = base[cb] + (revealed[cb] ? cb_emb[cb][code] : mask_embed)
        for (int cb = 0; cb < n_cb; ++cb) {
            const float* bptr = h_slot_base.data() + cb * H;
            float* dptr = h_slot_in.data() + cb * H;
            if (!revealed[cb]) {
                for (int i = 0; i < H; ++i) dptr[i] = bptr[i] + h_mask[i];
            } else {
                std::vector<uint16_t> emb_bf16(H);
                const uint16_t* d_row = static_cast<const uint16_t*>(cb_emb_w_[cb].d_ptr) + static_cast<size_t>(out_codes[cb]) * H;
                ROQ_HIP_CHECK(hipMemcpy(emb_bf16.data(), d_row, H * sizeof(uint16_t), hipMemcpyDeviceToHost));
                for (int i = 0; i < H; ++i) dptr[i] = bptr[i] + bf16_to_f32_h(emb_bf16[i]);
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(d_x, h_slot_in.data(), n_cb * H * sizeof(float), hipMemcpyHostToDevice, stream));

        // 3-layer bidirectional LFM3 depth trunk
        for (int i = 0; i < cfg_.depth_num_layers; ++i) {
            const auto& ly = depth_layers_[i];
            launch_lfm_rmsnorm(d_x, ly.d_op_norm, d_norm, n_cb, H, cfg_.depth_norm_eps, stream);
            run_mat(ly.q_proj, d_norm, d_q, n_cb, stream);
            run_mat(ly.k_proj, d_norm, d_k, n_cb, stream);
            run_mat(ly.v_proj, d_norm, d_v, n_cb, stream);
            run_mat(ly.gate_proj, d_norm, d_gate, n_cb, stream);
            launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                        tmp_kv.d_k, tmp_kv.d_v, nullptr, nullptr,
                                        n_cb, 0, nullptr, n_q, n_kv, hd, n_cb, false,
                                        KVCodec::BF16, cfg_.depth_norm_eps, cfg_.depth_rope_theta, hd / 2, stream);
            launch_lfm_direct_gqa(d_q, d_k, d_v, d_gate, d_attn, n_cb, n_q, n_kv, hd, false, 0, stream);
            run_mat(ly.o_proj, d_attn, d_tmp, n_cb, stream);
            launch_lfm_residual_add(d_x, d_tmp, n_cb * H, stream);

            launch_lfm_rmsnorm(d_x, ly.d_ffn_norm, d_norm, n_cb, H, cfg_.depth_norm_eps, stream);
            run_mat(ly.w1, d_norm, d_gu, n_cb, stream);
            run_mat(ly.w3, d_norm, d_act, n_cb, stream);
            launch_swiglu_mul(d_gu, d_act, d_act, n_cb * I, stream);
            run_mat(ly.w2, d_act, d_tmp, n_cb, stream);
            launch_lfm_residual_add(d_x, d_tmp, n_cb * H, stream);
        }
        launch_lfm_rmsnorm(d_x, d_depth_final_norm_, d_norm, n_cb, H, cfg_.depth_norm_eps, stream);

        // Score & sample the `pick_n` unmasked codebooks for this MaskGIT pass
        for (int p = 0; p < pick_n && cursor < n_cb; ++p, ++cursor) {
            int cb = order[cursor];
            launch_lfm_rmsnorm(d_norm + cb * H, d_cb_norm_[cb], d_tmp, 1, H, cfg_.depth_norm_eps, stream);
            run_mat(cb_emb_w_[cb], d_tmp, d_logits, 1, stream);
            ROQ_HIP_CHECK(hipMemcpyAsync(h_logits.data(), d_logits, V * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));

            int chosen = 0;
            if (temperature <= 0.0f) {
                chosen = static_cast<int>(std::max_element(h_logits.begin(), h_logits.end()) - h_logits.begin());
            } else {
                std::vector<std::pair<float, int>> sc(V);
                for (int v = 0; v < V; ++v) sc[v] = {h_logits[v] / temperature, v};
                int k = (top_k > 0 && top_k < V) ? top_k : V;
                std::partial_sort(sc.begin(), sc.begin() + k, sc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                float mx = sc[0].first;
                double sum = 0.0;
                std::vector<double> probs(k);
                for (int i = 0; i < k; ++i) { probs[i] = std::exp(sc[i].first - mx); sum += probs[i]; }
                std::uniform_real_distribution<double> uni(0.0, sum);
                double r = uni(rng), acc = 0.0;
                chosen = sc[k - 1].second;
                for (int i = 0; i < k; ++i) {
                    acc += probs[i];
                    if (r <= acc) { chosen = sc[i].second; break; }
                }
            }
            out_codes[cb] = chosen;
            revealed[cb] = true;
        }
    }

    tmp_kv.free_all(device_id_);
    (void)hipFree(d_base); (void)hipFree(d_x); (void)hipFree(d_norm); (void)hipFree(d_tmp);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_gate);
    (void)hipFree(d_attn); (void)hipFree(d_gu); (void)hipFree(d_act); (void)hipFree(d_logits);
}

void Lfm3SpeechDecoder::decode_codes_to_wav(const std::vector<std::array<int32_t, 12>>& frames,
                                            AudioClip& out_clip, hipStream_t stream) {
    out_clip.sample_rate = cfg_.codec_sample_rate;
    out_clip.channels = 1;
    out_clip.pcm.clear();
    out_clip.duration_sec = 0.0;
    if (!codec_loaded_ || frames.empty()) return;

    ROQ_HIP_CHECK(hipSetDevice(device_id_));
    const int n_frames = static_cast<int>(frames.size());
    const int fstack = cfg_.codec_stft_frame_stack; // 6
    const int T = n_frames * fstack;
    const int H = cfg_.codec_encoder_dim;           // 512
    const int I = 2304;
    const int n_q = 8, n_kv = 2, hd = 64;
    const int n_fft = cfg_.codec_stft_n_fft;        // 1280
    const int hop = cfg_.codec_stft_hop;            // 320
    const int n_bins = n_fft / 2 + 1;               // 641

    // 1. FSQ decode [n_frames, 12] -> [n_frames, 48] FP32
    const int lv[4] = {8, 7, 6, 6};
    const int basis[4] = {1, 8, 56, 336};
    std::vector<float> h_lat48(static_cast<size_t>(n_frames) * 48);
    for (int f = 0; f < n_frames; ++f) {
        for (int cb = 0; cb < 12; ++cb) {
            int code = std::clamp(frames[f][cb], 0, 2015);
            for (int d = 0; d < 4; ++d) {
                int half_w = lv[d] / 2;
                int q = (code / basis[d]) % lv[d] - half_w;
                h_lat48[f * 48 + cb * 4 + d] = static_cast<float>(q) / static_cast<float>(half_w);
            }
        }
    }

    float *d_lat48 = nullptr, *d_q256 = nullptr, *d_emb512 = nullptr, *d_x = nullptr;
    float *d_norm = nullptr, *d_tmp = nullptr, *d_conv_st = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr, *d_attn = nullptr;
    float *d_gu = nullptr, *d_act = nullptr, *d_spec = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_lat48,   h_lat48.size() * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q256,    static_cast<size_t>(n_frames) * 256 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_emb512,  static_cast<size_t>(n_frames) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x,       static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,    static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tmp,     static_cast<size_t>(T) * std::max(3 * H, I) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_conv_st, static_cast<size_t>(H) * 6 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,       static_cast<size_t>(T) * n_q * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,       static_cast<size_t>(T) * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,       static_cast<size_t>(T) * n_kv * hd * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gate,    static_cast<size_t>(T) * n_q * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,    static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gu,      static_cast<size_t>(T) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_act,     static_cast<size_t>(T) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_spec,    static_cast<size_t>(T) * (2 * n_bins) * sizeof(float)));

    ROQ_HIP_CHECK(hipMemcpyAsync(d_lat48, h_lat48.data(), h_lat48.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    run_mat(codec_proj_out_, d_lat48, d_q256, n_frames, stream);
    launch_lfm_bias_act(d_q256, d_codec_proj_out_b_, n_frames, 256, 0, stream);
    run_mat(codec_from_quantizer_, d_q256, d_emb512, n_frames, stream);
    launch_lfm_bias_act(d_emb512, d_codec_from_quantizer_b_, n_frames, H, 0, stream);

    // 6x nearest-exact repeat on host (tiny: n_frames * 512 * 4B)
    std::vector<float> h_emb512(static_cast<size_t>(n_frames) * H), h_rep(static_cast<size_t>(T) * H);
    ROQ_HIP_CHECK(hipMemcpyAsync(h_emb512.data(), d_emb512, h_emb512.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    for (int f = 0; f < n_frames; ++f) {
        for (int r = 0; r < fstack; ++r) {
            std::memcpy(h_rep.data() + static_cast<size_t>(f * fstack + r) * H,
                        h_emb512.data() + static_cast<size_t>(f) * H, H * sizeof(float));
        }
    }
    ROQ_HIP_CHECK(hipMemcpyAsync(d_x, h_rep.data(), h_rep.size() * sizeof(float), hipMemcpyHostToDevice, stream));

    // 2. 8-layer LFM3 Decoder (sandwich norms, L_cache=7, SWA=30 causal attention)
    LfmLayerKVCache tmp_kv;
    tmp_kv.allocate(T, n_kv, hd, KVCodec::BF16, false, 0, device_id_);
    for (int i = 0; i < 8; ++i) {
        const auto& ly = codec_layers_[i];
        launch_lfm_rmsnorm(d_x, ly.d_op_norm, d_norm, T, H, 1e-5f, stream);
        if (ly.is_attn) {
            run_mat(ly.q_proj, d_norm, d_q, T, stream);
            run_mat(ly.k_proj, d_norm, d_k, T, stream);
            run_mat(ly.v_proj, d_norm, d_v, T, stream);
            run_mat(ly.gate_proj, d_norm, d_gate, T, stream);
            launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                        tmp_kv.d_k, tmp_kv.d_v, nullptr, nullptr,
                                        T, 0, nullptr, n_q, n_kv, hd, T, false,
                                        KVCodec::BF16, 1e-5f, 1000000.0f, hd / 2, stream);
            launch_lfm_direct_gqa(d_q, d_k, d_v, d_gate, d_attn, T, n_q, n_kv, hd,
                                  true, cfg_.codec_decoder_window, stream);
            run_mat(ly.o_proj, d_attn, d_tmp, T, stream);
        } else {
            ROQ_HIP_CHECK(hipMemsetAsync(d_conv_st, 0, static_cast<size_t>(H) * 6 * sizeof(float), stream));
            run_mat(ly.conv_in_proj, d_norm, d_tmp, T, stream);
            launch_lfm_shortconv_prefill(d_tmp, ly.d_conv_w, nullptr, d_conv_st, d_attn, T, H, 7, stream);
            run_mat(ly.conv_out_proj, d_attn, d_tmp, T, stream);
        }
        launch_lfm_rmsnorm_add(d_x, d_tmp, ly.d_post_op_norm, T, H, 1e-5f, stream);

        launch_lfm_rmsnorm(d_x, ly.d_ffn_norm, d_norm, T, H, 1e-5f, stream);
        run_mat(ly.w1, d_norm, d_gu, T, stream);
        run_mat(ly.w3, d_norm, d_act, T, stream);
        launch_swiglu_mul(d_gu, d_act, d_act, T * I, stream);
        run_mat(ly.w2, d_act, d_tmp, T, stream);
        launch_lfm_rmsnorm_add(d_x, d_tmp, ly.d_post_ffn_norm, T, H, 1e-5f, stream);
    }
    launch_lfm_rmsnorm(d_x, d_codec_final_norm_, d_norm, T, H, 1e-5f, stream);
    run_mat(codec_lin_, d_norm, d_spec, T, stream);
    launch_lfm_bias_act(d_spec, d_codec_lin_b_, T, 2 * n_bins, 0, stream);

    std::vector<float> h_spec(static_cast<size_t>(T) * 2 * n_bins);
    ROQ_HIP_CHECK(hipMemcpyAsync(h_spec.data(), d_spec, h_spec.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    tmp_kv.free_all(device_id_);
    (void)hipFree(d_lat48); (void)hipFree(d_q256); (void)hipFree(d_emb512); (void)hipFree(d_x);
    (void)hipFree(d_norm); (void)hipFree(d_tmp); (void)hipFree(d_conv_st);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_gate);
    (void)hipFree(d_attn); (void)hipFree(d_gu); (void)hipFree(d_act); (void)hipFree(d_spec);

    // 3. Exact 1280-pt IRFFT + Hann overlap-add synthesis matching LiquidCodecISTFT
    int out_size = (T - 1) * hop + n_fft;
    std::vector<double> audio(out_size, 0.0), env(out_size, 0.0);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    // Fast precomputed cosine/sine table for n_fft=1280 (641 x 1280 = 3.2 MB)
    std::vector<float> cos_t(static_cast<size_t>(n_bins) * n_fft);
    std::vector<float> sin_t(static_cast<size_t>(n_bins) * n_fft);
    for (int k = 0; k < n_bins; ++k) {
        for (int n = 0; n < n_fft; ++n) {
            double ang = kTwoPi * k * n / n_fft;
            cos_t[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::cos(ang));
            sin_t[static_cast<size_t>(k) * n_fft + n] = static_cast<float>(std::sin(ang));
        }
    }
    const double inv_n = 1.0 / n_fft;
    std::vector<float> re(n_bins), im(n_bins);
    for (int t = 0; t < T; ++t) {
        const float* row = h_spec.data() + static_cast<size_t>(t) * 2 * n_bins;
        for (int k = 0; k < n_bins; ++k) {
            float mag = std::exp(std::clamp(row[k], -20.0f, 12.0f));
            float ang = row[n_bins + k];
            float mult = (k == 0 || k == n_bins - 1) ? 1.0f : 2.0f;
            re[k] = mag * std::cos(ang) * mult;
            im[k] = mag * std::sin(ang) * mult;
        }
        int base = t * hop;
        for (int n = 0; n < n_fft; ++n) {
            double acc = 0.0;
            for (int k = 0; k < n_bins; ++k) {
                size_t idx = static_cast<size_t>(k) * n_fft + n;
                acc += re[k] * cos_t[idx] - im[k] * sin_t[idx];
            }
            double w = h_istft_window_[n];
            audio[base + n] += (acc * inv_n) * w;
            env[base + n]   += w * w;
        }
    }

    int trim = (n_fft - hop) / 2;
    int final_n = std::max(0, out_size - 2 * trim);
    out_clip.pcm.resize(final_n);
    for (int i = 0; i < final_n; ++i) {
        double e = env[trim + i];
        float s = (e > 1e-8) ? static_cast<float>(audio[trim + i] / e) : 0.0f;
        out_clip.pcm[i] = std::clamp(s, -1.0f, 1.0f);
    }
    out_clip.duration_sec = static_cast<double>(final_n) / cfg_.codec_sample_rate;
}

std::vector<uint8_t> Lfm3SpeechDecoder::encode_wav_pcm16(const AudioClip& clip) {
    uint32_t sr = static_cast<uint32_t>(clip.sample_rate > 0 ? clip.sample_rate : 24000);
    uint16_t ch = static_cast<uint16_t>(clip.channels > 0 ? clip.channels : 1);
    uint32_t data_bytes = static_cast<uint32_t>(clip.pcm.size() * sizeof(int16_t));
    uint32_t riff_size = 36 + data_bytes;
    uint32_t byte_rate = sr * ch * 2;
    uint16_t block_align = ch * 2;
    uint16_t bits = 16;

    std::vector<uint8_t> wav(44 + data_bytes);
    auto put32 = [&](size_t off, uint32_t v) { std::memcpy(wav.data() + off, &v, 4); };
    auto put16 = [&](size_t off, uint16_t v) { std::memcpy(wav.data() + off, &v, 2); };
    std::memcpy(wav.data() + 0, "RIFF", 4);
    put32(4, riff_size);
    std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1); // PCM
    put16(22, ch);
    put32(24, sr);
    put32(28, byte_rate);
    put16(32, block_align);
    put16(34, bits);
    std::memcpy(wav.data() + 36, "data", 4);
    put32(40, data_bytes);
    int16_t* dst = reinterpret_cast<int16_t*>(wav.data() + 44);
    for (size_t i = 0; i < clip.pcm.size(); ++i) {
        float s = std::clamp(clip.pcm[i], -1.0f, 1.0f);
        dst[i] = static_cast<int16_t>(std::lrint(s * 32767.0f));
    }
    return wav;
}

void Lfm3SpeechDecoder::write_wav_file(const std::string& path, const AudioClip& clip) {
    auto wav = encode_wav_pcm16(clip);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output WAV file: " + path);
    ofs.write(reinterpret_cast<const char*>(wav.data()), static_cast<std::streamsize>(wav.size()));
}

// ============================================================================
// 4. Siglip2VisionEncoder (LFM2-VL / LFM2.5-VL)
// ============================================================================
void Siglip2VisionEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    patch_embed_w_.free_on(device_id_); ff_ptr(d_patch_embed_b_);
    ff_ptr(d_pos_embed_);
    for (auto& ly : layers_) {
        ff_ptr(ly.d_ln1_w); ff_ptr(ly.d_ln1_b);
        ff_ptr(ly.d_ln2_w); ff_ptr(ly.d_ln2_b);
        ly.q_proj.free_on(device_id_); ly.k_proj.free_on(device_id_);
        ly.v_proj.free_on(device_id_); ly.out_proj.free_on(device_id_);
        ff_ptr(ly.d_qb); ff_ptr(ly.d_kb); ff_ptr(ly.d_vb); ff_ptr(ly.d_ob);
        ly.fc1.free_on(device_id_); ly.fc2.free_on(device_id_);
        ff_ptr(ly.d_fc1_b); ff_ptr(ly.d_fc2_b);
    }
    layers_.clear();
    ff_ptr(d_post_ln_w_); ff_ptr(d_post_ln_b_);
    ff_ptr(d_proj_ln_w_); ff_ptr(d_proj_ln_b_);
    proj_lin1_.free_on(device_id_); proj_lin2_.free_on(device_id_);
    ff_ptr(d_proj_b1_); ff_ptr(d_proj_b2_);
    vram_bytes_ = 0;
    loaded_ = false;
}

void Siglip2VisionEncoder::load_from_roq(const RoqReader& reader, const LfmVisionConfig& cfg, int device_id) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
    patch_embed_w_   = load_roq_mat(reader, "model.vision_tower.vision_model.embeddings.patch_embedding.weight",
                                    device_id_, vram_bytes_, cfg_.hidden_size, pdim);
    d_patch_embed_b_ = load_roq_vec(reader, "model.vision_tower.vision_model.embeddings.patch_embedding.bias",
                                    device_id_, vram_bytes_, true);
    const auto* pe = reader.find_tensor("model.vision_tower.vision_model.embeddings.position_embedding.weight");
    if (pe) {
        src_grid_ = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pe->shape[0]))));
        d_pos_embed_ = load_roq_vec(reader, "model.vision_tower.vision_model.embeddings.position_embedding.weight",
                                    device_id_, vram_bytes_);
    }

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& ly = layers_[i];
        std::string p = "model.vision_tower.vision_model.encoder.layers." + std::to_string(i) + ".";
        ly.d_ln1_w  = load_roq_vec(reader, p + "layer_norm1.weight", device_id_, vram_bytes_);
        ly.d_ln1_b  = load_roq_vec(reader, p + "layer_norm1.bias",   device_id_, vram_bytes_);
        ly.d_ln2_w  = load_roq_vec(reader, p + "layer_norm2.weight", device_id_, vram_bytes_);
        ly.d_ln2_b  = load_roq_vec(reader, p + "layer_norm2.bias",   device_id_, vram_bytes_);
        ly.q_proj   = load_roq_mat(reader, p + "self_attn.q_proj.weight",   device_id_, vram_bytes_);
        ly.d_qb     = load_roq_vec(reader, p + "self_attn.q_proj.bias",     device_id_, vram_bytes_, true);
        ly.k_proj   = load_roq_mat(reader, p + "self_attn.k_proj.weight",   device_id_, vram_bytes_);
        ly.d_kb     = load_roq_vec(reader, p + "self_attn.k_proj.bias",     device_id_, vram_bytes_, true);
        ly.v_proj   = load_roq_mat(reader, p + "self_attn.v_proj.weight",   device_id_, vram_bytes_);
        ly.d_vb     = load_roq_vec(reader, p + "self_attn.v_proj.bias",     device_id_, vram_bytes_, true);
        ly.out_proj = load_roq_mat(reader, p + "self_attn.out_proj.weight", device_id_, vram_bytes_);
        ly.d_ob     = load_roq_vec(reader, p + "self_attn.out_proj.bias",   device_id_, vram_bytes_, true);
        ly.fc1      = load_roq_mat(reader, p + "mlp.fc1.weight",            device_id_, vram_bytes_);
        ly.d_fc1_b  = load_roq_vec(reader, p + "mlp.fc1.bias",              device_id_, vram_bytes_, true);
        ly.fc2      = load_roq_mat(reader, p + "mlp.fc2.weight",            device_id_, vram_bytes_);
        ly.d_fc2_b  = load_roq_vec(reader, p + "mlp.fc2.bias",              device_id_, vram_bytes_, true);
    }
    d_post_ln_w_ = load_roq_vec(reader, "model.vision_tower.vision_model.post_layernorm.weight", device_id_, vram_bytes_);
    d_post_ln_b_ = load_roq_vec(reader, "model.vision_tower.vision_model.post_layernorm.bias",   device_id_, vram_bytes_);

    d_proj_ln_w_ = load_roq_vec(reader, "model.multi_modal_projector.layer_norm.weight", device_id_, vram_bytes_, true);
    d_proj_ln_b_ = load_roq_vec(reader, "model.multi_modal_projector.layer_norm.bias",   device_id_, vram_bytes_, true);
    proj_lin1_   = load_roq_mat(reader, "model.multi_modal_projector.linear_1.weight",   device_id_, vram_bytes_);
    d_proj_b1_   = load_roq_vec(reader, "model.multi_modal_projector.linear_1.bias",     device_id_, vram_bytes_, true);
    proj_lin2_   = load_roq_mat(reader, "model.multi_modal_projector.linear_2.weight",   device_id_, vram_bytes_);
    d_proj_b2_   = load_roq_vec(reader, "model.multi_modal_projector.linear_2.bias",     device_id_, vram_bytes_, true);
    lm_hidden_   = proj_lin2_.rows;
    loaded_ = true;
}

void Siglip2VisionEncoder::load_from_safetensors(const SafeTensorsDir& st, const LfmVisionConfig& cfg,
                                                 int device_id, bool quantize_fp8m) {
    free_all();
    cfg_ = cfg;
    device_id_ = device_id;
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
    patch_embed_w_ = load_st_mat(st, "model.vision_tower.vision_model.embeddings.patch_embedding.weight",
                                 device_id_, vram_bytes_, quantize_fp8m, cfg_.hidden_size, pdim);
    if (st.has_tensor("model.vision_tower.vision_model.embeddings.patch_embedding.bias")) {
        d_patch_embed_b_ = upload_fp32(st.read_as_fp32("model.vision_tower.vision_model.embeddings.patch_embedding.bias"),
                                       device_id_, vram_bytes_);
    }
    if (st.has_tensor("model.vision_tower.vision_model.embeddings.position_embedding.weight")) {
        const auto& ti = st.info("model.vision_tower.vision_model.embeddings.position_embedding.weight");
        src_grid_ = static_cast<int>(std::lround(std::sqrt(static_cast<double>(ti.shape[0]))));
        d_pos_embed_ = upload_fp32(st.read_as_fp32("model.vision_tower.vision_model.embeddings.position_embedding.weight"),
                                   device_id_, vram_bytes_);
    }

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& ly = layers_[i];
        std::string p = "model.vision_tower.vision_model.encoder.layers." + std::to_string(i) + ".";
        ly.d_ln1_w  = upload_fp32(st.read_as_fp32(p + "layer_norm1.weight"), device_id_, vram_bytes_);
        ly.d_ln1_b  = upload_fp32(st.read_as_fp32(p + "layer_norm1.bias"),   device_id_, vram_bytes_);
        ly.d_ln2_w  = upload_fp32(st.read_as_fp32(p + "layer_norm2.weight"), device_id_, vram_bytes_);
        ly.d_ln2_b  = upload_fp32(st.read_as_fp32(p + "layer_norm2.bias"),   device_id_, vram_bytes_);
        ly.q_proj   = load_st_mat(st, p + "self_attn.q_proj.weight",   device_id_, vram_bytes_, quantize_fp8m);
        ly.d_qb     = upload_fp32(st.read_as_fp32(p + "self_attn.q_proj.bias"),     device_id_, vram_bytes_);
        ly.k_proj   = load_st_mat(st, p + "self_attn.k_proj.weight",   device_id_, vram_bytes_, quantize_fp8m);
        ly.d_kb     = upload_fp32(st.read_as_fp32(p + "self_attn.k_proj.bias"),     device_id_, vram_bytes_);
        ly.v_proj   = load_st_mat(st, p + "self_attn.v_proj.weight",   device_id_, vram_bytes_, quantize_fp8m);
        ly.d_vb     = upload_fp32(st.read_as_fp32(p + "self_attn.v_proj.bias"),     device_id_, vram_bytes_);
        ly.out_proj = load_st_mat(st, p + "self_attn.out_proj.weight", device_id_, vram_bytes_, quantize_fp8m);
        ly.d_ob     = upload_fp32(st.read_as_fp32(p + "self_attn.out_proj.bias"),   device_id_, vram_bytes_);
        ly.fc1      = load_st_mat(st, p + "mlp.fc1.weight",            device_id_, vram_bytes_, quantize_fp8m);
        ly.d_fc1_b  = upload_fp32(st.read_as_fp32(p + "mlp.fc1.bias"),              device_id_, vram_bytes_);
        ly.fc2      = load_st_mat(st, p + "mlp.fc2.weight",            device_id_, vram_bytes_, false); // 4304 % 128 != 0
        ly.d_fc2_b  = upload_fp32(st.read_as_fp32(p + "mlp.fc2.bias"),              device_id_, vram_bytes_);
    }
    d_post_ln_w_ = upload_fp32(st.read_as_fp32("model.vision_tower.vision_model.post_layernorm.weight"), device_id_, vram_bytes_);
    d_post_ln_b_ = upload_fp32(st.read_as_fp32("model.vision_tower.vision_model.post_layernorm.bias"),   device_id_, vram_bytes_);

    if (st.has_tensor("model.multi_modal_projector.layer_norm.weight")) {
        d_proj_ln_w_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.layer_norm.weight"), device_id_, vram_bytes_);
        d_proj_ln_b_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.layer_norm.bias"),   device_id_, vram_bytes_);
    }
    proj_lin1_ = load_st_mat(st, "model.multi_modal_projector.linear_1.weight", device_id_, vram_bytes_, quantize_fp8m);
    if (st.has_tensor("model.multi_modal_projector.linear_1.bias")) {
        d_proj_b1_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.linear_1.bias"), device_id_, vram_bytes_);
    }
    proj_lin2_ = load_st_mat(st, "model.multi_modal_projector.linear_2.weight", device_id_, vram_bytes_, quantize_fp8m);
    if (st.has_tensor("model.multi_modal_projector.linear_2.bias")) {
        d_proj_b2_ = upload_fp32(st.read_as_fp32("model.multi_modal_projector.linear_2.bias"), device_id_, vram_bytes_);
    }
    lm_hidden_ = proj_lin2_.rows;
    loaded_ = true;
}

void Siglip2VisionEncoder::encode_image(const RgbImage& img, std::vector<float>& out_embeds, int& out_num_tokens,
                                        hipStream_t stream) {
    if (!loaded_) throw std::runtime_error("Siglip2VisionEncoder not loaded");
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    int P = cfg_.patch_size;
    int F = cfg_.spatial_merge_size;
    int factor = P * F;
    ImageSpec spec{65536, 512 * 512, factor, 512, true};
    RgbImage adj = ((img.width % factor) == 0 && (img.height % factor) == 0 && img.width <= 512 && img.height <= 512)
                   ? img : adjust_image_for_model(img, spec);

    int gh = adj.height / P;
    int gw = adj.width / P;
    int N = gh * gw;
    int H = cfg_.hidden_size;
    int I = cfg_.intermediate_size;
    int n_h = cfg_.num_attention_heads;
    int hd = cfg_.head_dim;
    int out_n = (gh / F) * (gw / F);
    int unshuf_dim = F * F * H;
    int proj_h = proj_lin1_.rows;

    uint8_t* d_rgb = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_rgb, adj.rgb.size()));
    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb, adj.rgb.data(), adj.rgb.size(), hipMemcpyHostToDevice, stream));

    float *d_p = nullptr, *d_x = nullptr, *d_norm = nullptr, *d_tmp = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_mlp = nullptr;
    float *d_unshuf = nullptr, *d_p1 = nullptr, *d_p2 = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_p,      static_cast<size_t>(N) * (3 * P * P) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x,      static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,   static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tmp,    static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q,      static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k,      static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v,      static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn,   static_cast<size_t>(N) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp,    static_cast<size_t>(N) * I * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_unshuf, static_cast<size_t>(out_n) * unshuf_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_p1,     static_cast<size_t>(out_n) * proj_h * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_p2,     static_cast<size_t>(out_n) * lm_hidden_ * sizeof(float)));

    launch_siglip2_extract_patches(d_rgb, d_p, adj.height, adj.width, P, stream);
    run_mat(patch_embed_w_, d_p, d_x, N, stream);
    if (d_patch_embed_b_) launch_lfm_bias_act(d_x, d_patch_embed_b_, N, H, 0, stream);
    if (d_pos_embed_) launch_siglip2_add_pos_embed(d_x, d_pos_embed_, gh, gw, src_grid_, H, stream);

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& ly = layers_[i];
        launch_mm_layernorm(d_x, ly.d_ln1_w, ly.d_ln1_b, d_norm, N, H, cfg_.norm_eps, stream);
        run_mat(ly.q_proj, d_norm, d_q, N, stream); if (ly.d_qb) launch_lfm_bias_act(d_q, ly.d_qb, N, H, 0, stream);
        run_mat(ly.k_proj, d_norm, d_k, N, stream); if (ly.d_kb) launch_lfm_bias_act(d_k, ly.d_kb, N, H, 0, stream);
        run_mat(ly.v_proj, d_norm, d_v, N, stream); if (ly.d_vb) launch_lfm_bias_act(d_v, ly.d_vb, N, H, 0, stream);
        launch_lfm_direct_gqa(d_q, d_k, d_v, nullptr, d_attn, N, n_h, n_h, hd, false, 0, stream);
        run_mat(ly.out_proj, d_attn, d_tmp, N, stream);
        if (ly.d_ob) launch_lfm_bias_act(d_tmp, ly.d_ob, N, H, 0, stream);
        launch_lfm_residual_add(d_x, d_tmp, N * H, stream);

        launch_mm_layernorm(d_x, ly.d_ln2_w, ly.d_ln2_b, d_norm, N, H, cfg_.norm_eps, stream);
        run_mat(ly.fc1, d_norm, d_mlp, N, stream);
        launch_lfm_bias_act(d_mlp, ly.d_fc1_b, N, I, 2, stream); // gelu_pytorch_tanh
        run_mat(ly.fc2, d_mlp, d_tmp, N, stream);
        if (ly.d_fc2_b) launch_lfm_bias_act(d_tmp, ly.d_fc2_b, N, H, 0, stream);
        launch_lfm_residual_add(d_x, d_tmp, N * H, stream);
    }

    launch_mm_layernorm(d_x, d_post_ln_w_, d_post_ln_b_, d_norm, N, H, cfg_.norm_eps, stream);
    launch_siglip2_pixel_unshuffle(d_norm, d_unshuf, gh, gw, F, H, stream);
    if (d_proj_ln_w_ && d_proj_ln_b_) {
        launch_mm_layernorm(d_unshuf, d_proj_ln_w_, d_proj_ln_b_, d_unshuf, out_n, unshuf_dim, 1e-5f, stream);
    }
    run_mat(proj_lin1_, d_unshuf, d_p1, out_n, stream);
    launch_lfm_bias_act(d_p1, d_proj_b1_, out_n, proj_h, 1, stream); // exact erf GELU
    run_mat(proj_lin2_, d_p1, d_p2, out_n, stream);
    if (d_proj_b2_) launch_lfm_bias_act(d_p2, d_proj_b2_, out_n, lm_hidden_, 0, stream);

    out_num_tokens = out_n;
    out_embeds.resize(static_cast<size_t>(out_n) * lm_hidden_);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data(), d_p2, out_embeds.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb); (void)hipFree(d_p); (void)hipFree(d_x); (void)hipFree(d_norm); (void)hipFree(d_tmp);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_attn); (void)hipFree(d_mlp);
    (void)hipFree(d_unshuf); (void)hipFree(d_p1); (void)hipFree(d_p2);
}

} // namespace roq
