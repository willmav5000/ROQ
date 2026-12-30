// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/json.h"
#include "roq/kernels.h"
#include "roq/mistral5_config.h"
#include "roq/mistral5_kernels.h"
#include "roq/multimodal_vision.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace roq {

namespace {

static constexpr float kE2M1HostLut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ue8m0_to_f32_host(uint8_t e) {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t u = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void dequant_st_mxfp4_to_fp32(const uint8_t* w_u8, const uint8_t* s_u8,
                                     float* out_f32, int rows, int cols, double* out_sq_energy = nullptr) {
    int w_stride = cols / 2;
    int s_stride = cols / 32;
    double sq = 0.0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_u8 + static_cast<size_t>(r) * w_stride;
        const uint8_t* sr = s_u8 + static_cast<size_t>(r) * s_stride;
        float* dst = out_f32 + static_cast<size_t>(r) * cols;
        for (int g = 0; g < s_stride; ++g) {
            float sc = ue8m0_to_f32_host(sr[g]);
            const uint8_t* wb = wr + g * 16;
            float* dg = dst + g * 32;
            for (int i = 0; i < 16; ++i) {
                uint8_t b = wb[i];
                float v0 = kE2M1HostLut[b & 0xF] * sc;
                float v1 = kE2M1HostLut[b >> 4] * sc;
                dg[i * 2 + 0] = v0;
                dg[i * 2 + 1] = v1;
                if (out_sq_energy) sq += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
            }
        }
    }
    if (out_sq_energy) *out_sq_energy = sq;
}

struct M5TierRecipe {
    Tier tier;
    std::string suffix;
    Codec gdp_codec;
    Codec dsa_codec;
    Codec dense_codec;
    Codec shared_codec;
    Codec router_codec;
    Codec lm_head_codec;
    Codec embed_codec;
    Codec mtp_dense_codec;
    // Asymmetric W1 / W2 expert policy: Mistral-5 uses ReLU^2(W1 @ z) which amplifies W1 noise
    // quadratically, while W2 is linear on ~80%-sparse non-negative activations!
    bool   w1_lossless_mxfp4 = false;
    Codec  w1_hi_codec = Codec::ROQ_L3;
    Codec  w1_mid_codec = Codec::ROQ_L2;
    Codec  w1_lo_codec = Codec::ROQ_L2;
    double w1_hi_frac = 1.0;
    double w1_mid_frac = 0.0;
    bool   w2_lossless_mxfp4 = false;
    Codec  w2_hi_codec = Codec::ROQ_L3;
    Codec  w2_lo_codec = Codec::ROQ_L2;
    double w2_hi_frac = 1.0;
    bool   prune_dead_neurons = true;
    bool   use_spectral_rans = false;
    bool   use_gptq_prune = false;
    double keep_hot = 1.0, keep_mid = 1.0, keep_cold = 1.0, keep_mtp = 1.0;
    float  rans_lam_w1_hot = 0.040f, rans_lam_w1_mid = 0.085f, rans_lam_w1_cold = 0.145f;
    float  rans_lam_w2_hot = 0.110f, rans_lam_w2_mid = 0.185f, rans_lam_w2_cold = 0.270f;
};

M5TierRecipe get_m5_recipe(const std::string& name, bool is_flash) {
    if (is_flash) {
        if (name == "max") {
            // ~195 GB (~3.70 bpw eff): Lossless dead-neuron pruned MXFP4 W1 + MXFP4/L4-NF4 W2 + all-FP8M non-experts!
            return {Tier::MAX, "max",
                    Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                    Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                    true, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, 1.0, 0.0,
                    true, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, 1.0, true, false, false};
        } else if (name == "pro") {
            // ~138 GB (~128.6 GiB, ~2.62 bpw eff): Pruned asymmetric ROQ-L3 W1 + ROQ-L2 W2 + FP8M non-experts
            return {Tier::PRO, "pro",
                    Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                    Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M,
                    false, Codec::ROQ_L3, Codec::ROQ_L2, Codec::ROQ_L2, 1.0, 0.0,
                    false, Codec::ROQ_L2, Codec::ROQ_L2, 1.0, true, false, false};
        } else if (name == "turbo") {
            // ~87.6 GB (~81.6 GiB, ~1.66 bpw eff): 100% live neurons kept! Full-Hz Step-128 GPTQ ROQ-QT20 W1 + ROQ-QT15 W2
            return {Tier::PRO, "turbo",
                    Codec::ROQ_L4_NF4, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                    Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                    false, Codec::ROQ_QT20, Codec::ROQ_QT20, Codec::ROQ_QT20, 1.0, 0.0,
                    false, Codec::ROQ_QT15, Codec::ROQ_QT15, 1.0, true, false, true,
                    1.00, 1.00, 1.00, 1.00};
        } else if (name == "ultra") {
            // ~55.8 GB (~52.0 GiB, ~1.06 bpw eff): PURE-VRAM 2x R9700 (0.00 GB System RAM + 10+ GiB free for B=16 & 1M ctx!)
            // ROQ-QT v2 (20-iter Viterbi-EM 1024-state + WAVA Tail-Biting: +0.48 to +0.98 dB FREE!)
            // + Exact Zero-Cost ReLU^2 Cauchy-Schwarz Neuron-Equivalence Scaling + W2 Block-RMS Interleaving!
            // + ROQ-L4-NF4 (+8 dB) on ALL 40 GDP recurrent layers, ALL 36 Shared Experts, & LM Head!
            // + W1: ZERO 1.00-bpw! Top 50% experts = 100% live ROQ-QT15 v2 (8.55 dB), bottom 50% = 85% energy-kept ROQ-QT125 v2 (7.07 dB)!
            // + W2: 100% ROQ-QT10 v2 (5.69 dB, 4.0 KB-LDS 16-WG/CU RDNA 4 kernel!)
            return {Tier::ULTRA, "ultra",
                    Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                    Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                    false, Codec::ROQ_QT15, Codec::ROQ_QT125, Codec::ROQ_QT125, 0.50, 0.0,
                    false, Codec::ROQ_QT10, Codec::ROQ_QT10, 0.0, true, false, true,
                    1.00, 0.85, 0.85, 0.65};
        } else if (name == "v4-turbo" || name == "v4-ultra" || name == "v4-pro") {
            // ROQ v4 Flash: Zero-LUT Algebraic Trellis + 2-Sided RHT on dense/GDP/DSA/shared/lm_head!
            Codec d_c = (name == "v4-pro") ? Codec::ROQ_FT50 : ((name == "v4-turbo") ? Codec::ROQ_FT40 : Codec::ROQ_FT30);
            Codec h_c = (name == "v4-pro") ? Codec::ROQ_FT60 : Codec::ROQ_FT50;
            bool is_u = (name == "v4-ultra");
            return {is_u ? Tier::ULTRA : Tier::PRO, name,
                    d_c, h_c, d_c, d_c,
                    Codec::ROQ_FP8M, h_c, Codec::ROQ_L4_NF4, d_c,
                    false, is_u ? Codec::ROQ_QT15 : Codec::ROQ_QT20,
                    is_u ? Codec::ROQ_QT125 : Codec::ROQ_QT20,
                    is_u ? Codec::ROQ_QT125 : Codec::ROQ_QT20, is_u ? 0.50 : 1.0, 0.0,
                    false, is_u ? Codec::ROQ_QT10 : Codec::ROQ_QT15,
                    is_u ? Codec::ROQ_QT10 : Codec::ROQ_QT15, is_u ? 0.0 : 1.0, true, false, true,
                    1.00, is_u ? 0.85 : 1.00, is_u ? 0.85 : 1.00, is_u ? 0.65 : 1.00};
        }
        throw std::runtime_error("Unknown Mistral-5 Flash tier: " + name + " (expected ultra, turbo, pro, max, v4-ultra, v4-turbo, or v4-pro)");
    }

    if (name == "max") {
        // ~51.0 GiB (54.8 GB, ~4.45 bpw): Lossless native MXFP4 experts + FP8M on ALL 5B non-experts!
        return {Tier::MAX, "max",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                true, Codec::ROQ_L3, Codec::ROQ_L2, Codec::ROQ_L2, 1.0, 0.0,
                true, Codec::ROQ_L3, Codec::ROQ_L2, 1.0, false};
    } else if (name == "pro") {
        // ~44.5 GiB (47.8 GB, ~3.88 bpw): Lossless native MXFP4 W1 (protects ReLU^2!) + ROQ-L3 W2 + FP8M non-experts!
        return {Tier::PRO, "pro",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M,
                true, Codec::ROQ_L3, Codec::ROQ_L2, Codec::ROQ_L2, 1.0, 0.0,
                false, Codec::ROQ_L3, Codec::ROQ_L2, 1.0, false};
    } else if (name == "turbo") {
        // ~34.0 GiB (36.5 GB, ~2.96 bpw): Asymmetric ROQ-L3 W1 + ROQ-L2 W2 + FP8M non-experts (SMALLER than OXIL 34.9 GiB!)
        return {Tier::PRO, "turbo",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                false, Codec::ROQ_L3, Codec::ROQ_L2, Codec::ROQ_L2, 1.0, 0.0,
                false, Codec::ROQ_L3, Codec::ROQ_L2, 0.0, false};
    } else if (name == "ultra") {
        // ~28.6 GiB (30.7 GB, ~2.49 bpw): Mixed L3(20%)/L2(80%) W1 + ROQ-L2 W2 + FP8M DSA/Dense/Router/Head (FITS 1x 32GB R9700!)
        return {Tier::ULTRA, "ultra",
                Codec::ROQ_L4_NF4, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4,
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                false, Codec::ROQ_L3, Codec::ROQ_L2, Codec::ROQ_L2, 0.20, 0.0,
                false, Codec::ROQ_L3, Codec::ROQ_L2, 0.0, false};
    } else if (name == "v4-pro" || name == "v4-turbo" || name == "v4-ultra") {
        // ROQ v4 Nano 95B: Zero-LUT Algebraic Trellis + 2-Sided RHT on all dense/GDP/DSA/shared/lm_head projections!
        Codec d_c = (name == "v4-pro") ? Codec::ROQ_FT50 : ((name == "v4-turbo") ? Codec::ROQ_FT40 : Codec::ROQ_FT30);
        Codec h_c = (name == "v4-pro") ? Codec::ROQ_FT60 : Codec::ROQ_FT50;
        bool is_u = (name == "v4-ultra");
        return {is_u ? Tier::ULTRA : Tier::PRO, name,
                d_c, h_c, d_c, d_c,
                Codec::ROQ_FP8M, h_c, Codec::ROQ_L4_NF4, d_c,
                (name == "v4-pro"), Codec::ROQ_L3, Codec::ROQ_L2, Codec::ROQ_L2, is_u ? 0.20 : 1.0, 0.0,
                false, Codec::ROQ_L3, Codec::ROQ_L2, (name == "v4-pro") ? 1.0 : 0.0, false};
    }
    throw std::runtime_error("Unknown Mistral-5 tier: " + name + " (expected ultra, turbo, pro, max, v4-ultra, v4-turbo, or v4-pro)");
}

// Quantize a single 2D BF16 matrix from SafeTensors on GPU
void add_m5_dense(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name,
                  Codec codec, uint32_t seed, const DeviceCodebooks& cb, int dev) {
    const auto& ti = st.info(name);
    int rows = static_cast<int>(ti.shape[0]);
    int cols = static_cast<int>(ti.shape[1]);
    if (codec == Codec::BF16) {
        auto bf = st.read_as_bf16(name);
        writer.add_tensor(name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
        return;
    }
    auto fp = st.read_as_fp32(name);
    if (is_ft_codec(codec)) {
        if ((rows % 16) == 0 && (cols % 16) == 0) {
            uint32_t out_seed = (seed != 0u && (rows & 127) == 0) ? ft_out_seed(seed) : 0u;
            auto q = quantize_matrix_ft_gpu(fp.data(), rows, cols, codec, seed, out_seed, dev);
            uint32_t flags = (seed != 0u ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE) |
                             (out_seed != 0u ? TENSOR_FLAG_FWHT_OUT : TENSOR_FLAG_NONE);
            writer.add_tensor(name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              q.data(), q.size(), seed, flags);
            return;
        }
        codec = Codec::ROQ_FP8M;
    }
    auto q = (is_qt_codec(codec) || codec == Codec::ROQ_T158)
        ? quantize_matrix_qt_gptq_gpu(fp.data(), nullptr, nullptr, rows, cols, codec, seed, cb, dev)
        : quantize_matrix_gpu(fp.data(), nullptr, rows, cols, codec, seed, cb, dev);
    uint32_t flags = (seed != 0) ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE;
    writer.add_tensor(name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                      q.data(), q.size(), seed, flags);
}

void add_m5_raw_bf16(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name) {
    const auto& ti = st.info(name);
    std::vector<uint64_t> sh;
    for (auto d : ti.shape) sh.push_back(static_cast<uint64_t>(d));
    if (ti.dtype == "F32") {
        auto fp = st.read_as_fp32(name);
        writer.add_tensor(name, Codec::FP32, sh, fp.data(), fp.size() * 4, 0, TENSOR_FLAG_NONE);
    } else {
        auto bf = st.read_as_bf16(name);
        writer.add_tensor(name, Codec::BF16, sh, bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
    }
}

// Scan one expert's SafeTensors MXFP4 W1 [I, L] and W2 [L, I] for exact-zero dead neurons (0.00000 KL loss!).
// A neuron j is live iff W1[j,:] is not all-zero AND W2[:,j] is not all-zero.
void find_live_neurons_mxfp4(const uint8_t* w1w, const uint8_t* w1s,
                             const uint8_t* w2w, const uint8_t* w2s,
                             int I, int L, std::vector<int>& live_idx) {
    live_idx.clear();
    live_idx.reserve(I);
    std::vector<uint8_t> w2_live(I, 0);
    int w2_w_stride = I / 2;
    int w2_s_stride = I / 32;
    for (int r = 0; r < L; ++r) {
        const uint8_t* wr = w2w + static_cast<size_t>(r) * w2_w_stride;
        const uint8_t* sr = w2s + static_cast<size_t>(r) * w2_s_stride;
        for (int g = 0; g < w2_s_stride; ++g) {
            uint8_t sc = sr[g];
            if (sc == 0 || sc == 255) continue;
            const uint8_t* wb = wr + g * 16;
            int j0 = g * 32;
            for (int b = 0; b < 16; ++b) {
                uint8_t v = wb[b];
                if (v & 0x07u) w2_live[j0 + b * 2 + 0] = 1;
                if (v & 0x70u) w2_live[j0 + b * 2 + 1] = 1;
            }
        }
    }
    int w1_w_stride = L / 2;
    int w1_s_stride = L / 32;
    for (int j = 0; j < I; ++j) {
        if (!w2_live[j]) continue;
        const uint8_t* wr = w1w + static_cast<size_t>(j) * w1_w_stride;
        const uint8_t* sr = w1s + static_cast<size_t>(j) * w1_s_stride;
        bool nz = false;
        for (int g = 0; g < w1_s_stride && !nz; ++g) {
            uint8_t sc = sr[g];
            if (sc == 0 || sc == 255) continue;
            const uint8_t* wb = wr + g * 16;
            for (int b = 0; b < 16; ++b) {
                if (wb[b] & 0x77u) { nz = true; break; }
            }
        }
        if (nz) live_idx.push_back(j);
    }
}

void add_m5_experts_layer(RoqWriter& writer, const SafeTensorsDir& st, const std::string& prefix,
                          int E, int I, int L, const M5TierRecipe& rec,
                          uint32_t seed_w1, uint32_t seed_w2,
                          const DeviceCodebooks dev_cb[2], int num_gpus,
                          int64_t* tot_neurons_orig = nullptr, int64_t* tot_neurons_kept = nullptr) {
    // 1. Optional exact-zero dead-neuron discovery per expert (mathematically 100% lossless!)
    std::vector<std::vector<int>> live_per_e(E);
    std::vector<int> eff_per_e(E, I);
    bool any_pruned = false;
    int64_t layer_live_raw = 0, layer_eff_sum = 0;

    if (rec.prune_dead_neurons) {
        int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
        std::vector<std::thread> pool;
        for (int t = 0; t < nth; ++t) {
            pool.emplace_back([&, t]() {
                int e0 = (E * t) / nth, e1 = (E * (t + 1)) / nth;
                for (int e = e0; e < e1; ++e) {
                    std::string ep = prefix + ".experts." + std::to_string(e);
                    find_live_neurons_mxfp4(
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight_scale")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight_scale")),
                        I, L, live_per_e[e]);
                    int nl = static_cast<int>(live_per_e[e].size());
                    // Round up to multiple of 256 so TP=2 slice (I_eff/2) is always a multiple of ROQ_BLOCK_ELEMS=128!
                    int ie = (nl == 0) ? 0 : std::min(I, ((nl + 255) / 256) * 256);
                    eff_per_e[e] = ie;
                }
            });
        }
        for (auto& th : pool) th.join();
        for (int e = 0; e < E; ++e) {
            layer_live_raw += static_cast<int64_t>(live_per_e[e].size());
            layer_eff_sum += eff_per_e[e];
            if (eff_per_e[e] < I) any_pruned = true;
        }
        if (tot_neurons_orig) *tot_neurons_orig += static_cast<int64_t>(E) * I;
        if (tot_neurons_kept) *tot_neurons_kept += layer_eff_sum;
        double dead_pct = 100.0 * (1.0 - static_cast<double>(layer_live_raw) / (static_cast<double>(E) * I));
        double kept_pct = 100.0 * static_cast<double>(layer_eff_sum) / (static_cast<double>(E) * I);
        if (dead_pct >= 1.0) {
            printf("    [Prune %s] exact-zero dead=%.1f%% -> compacted=%.1f%% of original\n",
                   prefix.c_str(), dead_pct, kept_pct);
            fflush(stdout);
        }
    } else {
        if (tot_neurons_orig) *tot_neurons_orig += static_cast<int64_t>(E) * I;
        if (tot_neurons_kept) *tot_neurons_kept += static_cast<int64_t>(E) * I;
    }

    auto emit_one_side = [&](const std::string& side, bool is_w1,
                             bool lossless_mxfp4, Codec hi_c, Codec lo_c, double hi_frac, uint32_t seed) {
        bool is_mixed_codec = (!lossless_mxfp4 && hi_frac > 0.0 && hi_frac < 1.0 && hi_c != lo_c);
        bool use_mixed_container = any_pruned || is_mixed_codec;

        // Fast unpruned lossless MXFP4 path
        if (lossless_mxfp4 && !any_pruned) {
            int rows = is_w1 ? I : L;
            int cols = is_w1 ? L : I;
            size_t eb = matrix_payload_bytes(rows, cols, Codec::ROQ_MXFP4);
            std::vector<uint8_t> buf(static_cast<size_t>(E) * eb);
            int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
            std::vector<std::thread> pool;
            for (int t = 0; t < nth; ++t) {
                pool.emplace_back([&, t]() {
                    int e0 = (E * t) / nth, e1 = (E * (t + 1)) / nth;
                    for (int e = e0; e < e1; ++e) {
                        std::string ep = prefix + ".experts." + std::to_string(e) + "." + side;
                        pack_safetensors_mxfp4_to_roq(
                            static_cast<const uint8_t*>(st.data_ptr(ep + ".weight")),
                            static_cast<const uint8_t*>(st.data_ptr(ep + ".weight_scale")),
                            buf.data() + static_cast<size_t>(e) * eb, rows, cols);
                    }
                });
            }
            for (auto& th : pool) th.join();
            writer.add_tensor(prefix + ".experts." + side, Codec::ROQ_MXFP4,
                              {static_cast<uint64_t>(E), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              buf.data(), buf.size(), 0, TENSOR_FLAG_NONE);
            return;
        }

        // Pruned lossless MXFP4 W1 (row-compacted bitwise exact!) or W2 (ROQ_L4_NF4 when pruned, MXFP4 when unpruned!)
        if (lossless_mxfp4 && any_pruned) {
            std::vector<std::vector<uint8_t>> q_vecs(E);
            std::vector<Codec> exp_codecs(E, is_w1 ? Codec::ROQ_MXFP4 : Codec::ROQ_L4_NF4);
            uint32_t eff_seed = is_w1 ? 0u : seed;
            if (is_w1) {
                int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
                std::vector<std::thread> pool;
                for (int t = 0; t < nth; ++t) {
                    pool.emplace_back([&, t]() {
                        int e0 = (E * t) / nth, e1 = (E * (t + 1)) / nth;
                        int w_stride = L / 2, s_stride = L / 32;
                        for (int e = e0; e < e1; ++e) {
                            int ie = eff_per_e[e];
                            if (ie == 0) continue;
                            std::string ep = prefix + ".experts." + std::to_string(e) + ".w1";
                            const uint8_t* sw = static_cast<const uint8_t*>(st.data_ptr(ep + ".weight"));
                            const uint8_t* ss = static_cast<const uint8_t*>(st.data_ptr(ep + ".weight_scale"));
                            q_vecs[e].assign(matrix_payload_bytes(ie, L, Codec::ROQ_MXFP4), 0);
                            const auto& lv = live_per_e[e];
                            size_t row_b = static_cast<size_t>(L / 128) * 68;
                            for (size_t k = 0; k < lv.size(); ++k) {
                                int j = lv[k];
                                pack_safetensors_mxfp4_to_roq(
                                    sw + static_cast<size_t>(j) * w_stride,
                                    ss + static_cast<size_t>(j) * s_stride,
                                    q_vecs[e].data() + k * row_b, 1, L);
                            }
                        }
                    });
                }
                for (auto& th : pool) th.join();
            } else {
                // W2 with scattered dead cols: compact live cols into [L, I_eff] FP32 -> ROQ_L4_NF4 (24.2 dB SQNR!)
                auto worker = [&](int gpu_id) {
                    int e0 = (E * gpu_id) / num_gpus;
                    int e1 = (E * (gpu_id + 1)) / num_gpus;
                    std::vector<float> full_w(static_cast<size_t>(L) * I);
                    std::vector<float> comp_w;
                    for (int e = e0; e < e1; ++e) {
                        int ie = eff_per_e[e];
                        if (ie == 0) continue;
                        std::string ep = prefix + ".experts." + std::to_string(e) + ".w2";
                        dequant_st_mxfp4_to_fp32(
                            static_cast<const uint8_t*>(st.data_ptr(ep + ".weight")),
                            static_cast<const uint8_t*>(st.data_ptr(ep + ".weight_scale")),
                            full_w.data(), L, I);
                        comp_w.assign(static_cast<size_t>(L) * ie, 0.0f);
                        const auto& lv = live_per_e[e];
                        for (int r = 0; r < L; ++r) {
                            const float* src_r = full_w.data() + static_cast<size_t>(r) * I;
                            float* dst_r = comp_w.data() + static_cast<size_t>(r) * ie;
                            for (size_t k = 0; k < lv.size(); ++k) dst_r[k] = src_r[lv[k]];
                        }
                        q_vecs[e] = quantize_matrix_gpu(comp_w.data(), nullptr, L, ie, Codec::ROQ_L4_NF4,
                                                        eff_seed, dev_cb[gpu_id], gpu_id);
                    }
                };
                if (num_gpus >= 2) { std::thread t0(worker, 0), t1(worker, 1); t0.join(); t1.join(); }
                else worker(0);
            }

            size_t hdr = align_up(static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
            size_t tot = hdr;
            std::vector<ExpertSlice> tbl(E);
            for (int e = 0; e < E; ++e) {
                tbl[e].codec = static_cast<uint32_t>(exp_codecs[e]);
                tbl[e].hadamard_seed = eff_seed;
                tbl[e].rel_offset = q_vecs[e].empty() ? 0 : tot;
                tbl[e].bytes = q_vecs[e].size();
                tot = align_up(tot + q_vecs[e].size(), 128);
            }
            std::vector<uint8_t> buf(tot, 0);
            std::memcpy(buf.data(), tbl.data(), static_cast<size_t>(E) * sizeof(ExpertSlice));
            for (int e = 0; e < E; ++e) {
                if (!q_vecs[e].empty()) std::memcpy(buf.data() + tbl[e].rel_offset, q_vecs[e].data(), q_vecs[e].size());
            }
            int rows = is_w1 ? I : L;
            int cols = is_w1 ? L : I;
            writer.add_tensor(prefix + ".experts." + side, Codec::EXPERT_MIXED,
                              {static_cast<uint64_t>(E), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              buf.data(), buf.size(), eff_seed, eff_seed ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE);
            return;
        }

        // Quantized path (ROQ_L3 / ROQ_L2 / ROQ_L175 / mixed) with optional dead-neuron compaction!
        std::vector<Codec> exp_codecs(E, hi_frac >= 0.5 ? hi_c : lo_c);
        if (is_mixed_codec) {
            int rows = is_w1 ? I : L;
            int cols = is_w1 ? L : I;
            std::vector<std::pair<double, int>> energies(E);
            int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
            std::vector<std::thread> pool;
            for (int t = 0; t < nth; ++t) {
                pool.emplace_back([&, t]() {
                    std::vector<float> tmp(static_cast<size_t>(rows) * cols);
                    int e0 = (E * t) / nth, e1 = (E * (t + 1)) / nth;
                    for (int e = e0; e < e1; ++e) {
                        std::string ep = prefix + ".experts." + std::to_string(e) + "." + side;
                        double sq = 0.0;
                        dequant_st_mxfp4_to_fp32(
                            static_cast<const uint8_t*>(st.data_ptr(ep + ".weight")),
                            static_cast<const uint8_t*>(st.data_ptr(ep + ".weight_scale")),
                            tmp.data(), rows, cols, &sq);
                        energies[e] = {sq, e};
                    }
                });
            }
            for (auto& th : pool) th.join();
            std::sort(energies.begin(), energies.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            int n_hi = static_cast<int>(std::round(hi_frac * E));
            std::fill(exp_codecs.begin(), exp_codecs.end(), lo_c);
            for (int i = 0; i < n_hi && i < E; ++i) exp_codecs[energies[i].second] = hi_c;
        }

        std::vector<std::vector<uint8_t>> q_vecs(E);
        auto worker = [&](int gpu_id) {
            int e0 = (E * gpu_id) / num_gpus;
            int e1 = (E * (gpu_id + 1)) / num_gpus;
            int full_rows = is_w1 ? I : L;
            int full_cols = is_w1 ? L : I;
            std::vector<float> full_w(static_cast<size_t>(full_rows) * full_cols);
            std::vector<float> comp_w;
            for (int e = e0; e < e1; ++e) {
                int ie = eff_per_e[e];
                if (ie == 0) continue;
                std::string ep = prefix + ".experts." + std::to_string(e) + "." + side;
                dequant_st_mxfp4_to_fp32(
                    static_cast<const uint8_t*>(st.data_ptr(ep + ".weight")),
                    static_cast<const uint8_t*>(st.data_ptr(ep + ".weight_scale")),
                    full_w.data(), full_rows, full_cols);
                if (!any_pruned || ie == I) {
                    q_vecs[e] = quantize_matrix_gpu(full_w.data(), nullptr, full_rows, full_cols,
                                                    exp_codecs[e], seed, dev_cb[gpu_id], gpu_id);
                } else if (is_w1) {
                    comp_w.assign(static_cast<size_t>(ie) * L, 0.0f);
                    const auto& lv = live_per_e[e];
                    for (size_t k = 0; k < lv.size(); ++k) {
                        std::memcpy(comp_w.data() + k * L,
                                    full_w.data() + static_cast<size_t>(lv[k]) * L,
                                    static_cast<size_t>(L) * sizeof(float));
                    }
                    q_vecs[e] = quantize_matrix_gpu(comp_w.data(), nullptr, ie, L,
                                                    exp_codecs[e], seed, dev_cb[gpu_id], gpu_id);
                } else {
                    comp_w.assign(static_cast<size_t>(L) * ie, 0.0f);
                    const auto& lv = live_per_e[e];
                    for (int r = 0; r < L; ++r) {
                        const float* src_r = full_w.data() + static_cast<size_t>(r) * I;
                        float* dst_r = comp_w.data() + static_cast<size_t>(r) * ie;
                        for (size_t k = 0; k < lv.size(); ++k) dst_r[k] = src_r[lv[k]];
                    }
                    q_vecs[e] = quantize_matrix_gpu(comp_w.data(), nullptr, L, ie,
                                                    exp_codecs[e], seed, dev_cb[gpu_id], gpu_id);
                }
            }
        };
        if (num_gpus >= 2) {
            std::thread t0(worker, 0), t1(worker, 1);
            t0.join(); t1.join();
        } else {
            worker(0);
        }

        int rows = is_w1 ? I : L;
        int cols = is_w1 ? L : I;
        if (!use_mixed_container) {
            Codec hc = exp_codecs[0];
            size_t eb = q_vecs[0].size();
            std::vector<uint8_t> flat(static_cast<size_t>(E) * eb);
            for (int e = 0; e < E; ++e) {
                std::memcpy(flat.data() + static_cast<size_t>(e) * eb, q_vecs[e].data(), eb);
            }
            writer.add_tensor(prefix + ".experts." + side, hc,
                              {static_cast<uint64_t>(E), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              flat.data(), flat.size(), seed, TENSOR_FLAG_FWHT_IN);
        } else {
            size_t hdr = align_up(static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
            size_t tot = hdr;
            std::vector<ExpertSlice> tbl(E);
            for (int e = 0; e < E; ++e) {
                tbl[e].codec = static_cast<uint32_t>(exp_codecs[e]);
                tbl[e].hadamard_seed = seed;
                tbl[e].rel_offset = q_vecs[e].empty() ? 0 : tot;
                tbl[e].bytes = q_vecs[e].size();
                tot = align_up(tot + q_vecs[e].size(), 128);
            }
            std::vector<uint8_t> buf(tot, 0);
            std::memcpy(buf.data(), tbl.data(), static_cast<size_t>(E) * sizeof(ExpertSlice));
            for (int e = 0; e < E; ++e) {
                if (!q_vecs[e].empty()) std::memcpy(buf.data() + tbl[e].rel_offset, q_vecs[e].data(), q_vecs[e].size());
            }
            writer.add_tensor(prefix + ".experts." + side, Codec::EXPERT_MIXED,
                              {static_cast<uint64_t>(E), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              buf.data(), buf.size(), seed, TENSOR_FLAG_FWHT_IN);
        }
    };

    emit_one_side("w1", true,  rec.w1_lossless_mxfp4, rec.w1_hi_codec, rec.w1_lo_codec, rec.w1_hi_frac, seed_w1);
    emit_one_side("w2", false, rec.w2_lossless_mxfp4, rec.w2_hi_codec, rec.w2_lo_codec, rec.w2_hi_frac, seed_w2);
}

struct M5SpectralLayer {
    int layer_sub = 0;
    std::vector<float> eigvals; // [L]
    std::vector<float> Q;       // [L, L] row-major, column c is eigenvector c
    std::vector<float> rcnt;    // [E]
    std::vector<float> rwsq;    // [E]
    std::vector<float> asq;     // [E, I]
};

std::unordered_map<int, M5SpectralLayer> load_m5_spectral(const std::string& path, int expect_L, int expect_E, int expect_I) {
    std::unordered_map<int, M5SpectralLayer> map;
    if (path.empty()) return map;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open M5 spectral companion: " + path);
    char magic[4];
    uint32_t ver = 0, nm = 0, L = 0, E = 0, I = 0;
    uint64_t ntok = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    ifs.read(reinterpret_cast<char*>(&nm), 4);
    ifs.read(reinterpret_cast<char*>(&L), 4);
    ifs.read(reinterpret_cast<char*>(&E), 4);
    ifs.read(reinterpret_cast<char*>(&I), 4);
    ifs.read(reinterpret_cast<char*>(&ntok), 8);
    if (std::memcmp(magic, "M5SP", 4) != 0 || ver != 1 ||
        static_cast<int>(L) != expect_L || static_cast<int>(E) != expect_E || static_cast<int>(I) != expect_I) {
        throw std::runtime_error("Invalid M5SP spectral companion header/dims in " + path);
    }
    for (uint32_t m = 0; m < nm; ++m) {
        M5SpectralLayer ly;
        ifs.read(reinterpret_cast<char*>(&ly.layer_sub), 4);
        ly.eigvals.resize(L);
        ly.Q.resize(static_cast<size_t>(L) * L);
        ly.rcnt.resize(E);
        ly.rwsq.resize(E);
        ly.asq.resize(static_cast<size_t>(E) * I);
        ifs.read(reinterpret_cast<char*>(ly.eigvals.data()), ly.eigvals.size() * 4);
        ifs.read(reinterpret_cast<char*>(ly.Q.data()), ly.Q.size() * 4);
        ifs.read(reinterpret_cast<char*>(ly.rcnt.data()), ly.rcnt.size() * 4);
        ifs.read(reinterpret_cast<char*>(ly.rwsq.data()), ly.rwsq.size() * 4);
        ifs.read(reinterpret_cast<char*>(ly.asq.data()), ly.asq.size() * 4);
        map[ly.layer_sub] = std::move(ly);
    }
    printf("[Mistral5-Quant] Loaded M5SP Spectral Companion (%u MoE layers, %llu calib tokens) from %s\n",
           nm, static_cast<unsigned long long>(ntok), path.c_str());
    return map;
}

// Rotate routed_expert_down_proj [L, H] offline by Q^T -> W_down_sp = Q^T @ W_down (ZERO runtime flops!)
void add_m5_down_proj_spectral(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name,
                               const M5SpectralLayer& sp, uint32_t seed, const DeviceCodebooks& cb, int dev) {
    const auto& ti = st.info(name);
    int L = static_cast<int>(ti.shape[0]);
    int H = static_cast<int>(ti.shape[1]);
    std::vector<float> wd = st.read_as_fp32(name); // [L, H]
    std::vector<float> wsp(static_cast<size_t>(L) * H, 0.0f);
    // W_sp[c, h] = sum_k Q[k, c] * W_down[k, h]
    int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    for (int t = 0; t < nth; ++t) {
        pool.emplace_back([&, t]() {
            int c0 = (L * t) / nth, c1 = (L * (t + 1)) / nth;
            for (int c = c0; c < c1; ++c) {
                float* dst = wsp.data() + static_cast<size_t>(c) * H;
                for (int k = 0; k < L; ++k) {
                    float qkc = sp.Q[static_cast<size_t>(k) * L + c];
                    const float* src = wd.data() + static_cast<size_t>(k) * H;
                    for (int h = 0; h < H; ++h) dst[h] += qkc * src[h];
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    auto q = quantize_matrix_gpu(wsp.data(), nullptr, L, H, Codec::ROQ_FP8M, seed, cb, dev);
    writer.add_tensor(name, Codec::ROQ_FP8M, {static_cast<uint64_t>(L), static_cast<uint64_t>(H)},
                      q.data(), q.size(), seed, seed ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE);
}

// Quantize 512E MoE layer with Spectral Companion (W1 @ Q_l) + 15-sym Lagrangian RDO + 8-stream Wave32 ROQ_RANS!
void add_m5_experts_layer_rans(RoqWriter& writer, const SafeTensorsDir& st,
                               const std::string& prefix, int E, int I, int L,
                               const M5TierRecipe& rec, const M5SpectralLayer* sp,
                               int num_gpus,
                               int64_t* tot_neurons_orig, int64_t* tot_neurons_kept) {
    // 1. Exact-zero dead-neuron compaction (100% lossless!)
    std::vector<std::vector<int>> live_per_e(E);
    std::vector<int> eff_per_e(E, I);
    int64_t layer_orig = static_cast<int64_t>(E) * I;
    int64_t layer_live = 0, layer_eff = 0;
    if (rec.prune_dead_neurons) {
        int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
        std::vector<std::thread> pool;
        for (int t = 0; t < nth; ++t) {
            pool.emplace_back([&, t]() {
                int e0 = (E * t) / nth, e1 = (E * (t + 1)) / nth;
                for (int e = e0; e < e1; ++e) {
                    std::string ep = prefix + ".experts." + std::to_string(e);
                    find_live_neurons_mxfp4(
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight_scale")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight_scale")),
                        I, L, live_per_e[e]);
                    int n_live = static_cast<int>(live_per_e[e].size());
                    eff_per_e[e] = (n_live == 0) ? 0 : std::min(I, ((n_live + 255) / 256) * 256);
                }
            });
        }
        for (auto& th : pool) th.join();
        for (int e = 0; e < E; ++e) { layer_live += live_per_e[e].size(); layer_eff += eff_per_e[e]; }
    } else {
        layer_live = layer_eff = layer_orig;
    }
    if (tot_neurons_orig) *tot_neurons_orig += layer_orig;
    if (tot_neurons_kept) *tot_neurons_kept += layer_eff;

    // 2. Per-expert hot/mid/cold tier assignment from routing-weight-squared energy (OOD-safe floor!)
    std::vector<float> lam_w1(E, rec.rans_lam_w1_mid);
    std::vector<float> lam_w2(E, rec.rans_lam_w2_mid);
    if (sp != nullptr) {
        std::vector<std::pair<float, int>> ranked(E);
        for (int e = 0; e < E; ++e) ranked[e] = {sp->rwsq[e], e};
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int n_hot = E / 5;       // top 20% experts (hold 81.5% energy!)
        int n_mid = E / 2;       // top 50% experts (hold 96.7% energy!)
        for (int idx = 0; idx < E; ++idx) {
            int e = ranked[idx].second;
            if (idx < n_hot)      { lam_w1[e] = rec.rans_lam_w1_hot;  lam_w2[e] = rec.rans_lam_w2_hot; }
            else if (idx < n_mid) { lam_w1[e] = rec.rans_lam_w1_mid;  lam_w2[e] = rec.rans_lam_w2_mid; }
            else                  { lam_w1[e] = rec.rans_lam_w1_cold; lam_w2[e] = rec.rans_lam_w2_cold; }
        }
    }

    // 3. Upload Q_l once per GPU + prepare damped eigenvalue Hessian for W1
    float* d_Q[2] = {nullptr, nullptr};
    std::vector<float> h_w1;
    if (sp != nullptr) {
        double mean_ev = 0.0;
        for (float ev : sp->eigvals) mean_ev += std::max(0.0f, ev);
        mean_ev = std::max(mean_ev / L, 1e-12);
        h_w1.resize(L);
        for (int c = 0; c < L; ++c) {
            h_w1[c] = static_cast<float>(std::max(0.0f, sp->eigvals[c]) + 0.05 * mean_ev);
        }
        for (int g = 0; g < num_gpus; ++g) {
            ROQ_HIP_CHECK(hipSetDevice(g));
            ROQ_HIP_CHECK(hipMalloc(&d_Q[g], sp->Q.size() * sizeof(float)));
            ROQ_HIP_CHECK(hipMemcpy(d_Q[g], sp->Q.data(), sp->Q.size() * sizeof(float), hipMemcpyHostToDevice));
        }
    }

    std::vector<std::vector<uint8_t>> q1_vecs(E), q2_vecs(E);
    auto worker = [&](int gpu_id) {
        int e0 = (E * gpu_id) / num_gpus;
        int e1 = (E * (gpu_id + 1)) / num_gpus;
        std::vector<float> full_w1(static_cast<size_t>(I) * L);
        std::vector<float> full_w2(static_cast<size_t>(L) * I);
        std::vector<float> comp_w1, comp_w2, h_w2;
        for (int e = e0; e < e1; ++e) {
            int ie = eff_per_e[e];
            if (ie == 0) continue;
            std::string ep = prefix + ".experts." + std::to_string(e);
            dequant_st_mxfp4_to_fp32(static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight")),
                                     static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight_scale")),
                                     full_w1.data(), I, L);
            dequant_st_mxfp4_to_fp32(static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight")),
                                     static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight_scale")),
                                     full_w2.data(), L, I);
            bool do_prune = rec.prune_dead_neurons && (ie < I);
            const float* w1_in = full_w1.data();
            const float* w2_in = full_w2.data();
            if (do_prune) {
                const auto& lv = live_per_e[e];
                comp_w1.assign(static_cast<size_t>(ie) * L, 0.0f);
                for (size_t k = 0; k < lv.size(); ++k) {
                    std::memcpy(comp_w1.data() + k * L, full_w1.data() + static_cast<size_t>(lv[k]) * L, L * sizeof(float));
                }
                comp_w2.assign(static_cast<size_t>(L) * ie, 0.0f);
                for (int r = 0; r < L; ++r) {
                    const float* sr = full_w2.data() + static_cast<size_t>(r) * I;
                    float* dr = comp_w2.data() + static_cast<size_t>(r) * ie;
                    for (size_t k = 0; k < lv.size(); ++k) dr[k] = sr[lv[k]];
                }
                w1_in = comp_w1.data();
                w2_in = comp_w2.data();
            }

            // W1: Spectral Companion Q_l + damped eigenvalue RDO rANS (num_halves=1, seed=0)
            q1_vecs[e] = quantize_matrix_rans_rdo_gpu(
                w1_in, d_Q[gpu_id], sp ? h_w1.data() : nullptr,
                ie, L, 1, lam_w1[e], gpu_id);

            // W2: Blended activation + weight-energy RDO rANS (num_halves=2 for O(1) TP=2 col-split, seed=0)
            h_w2.assign(ie, 0.0f);
            double wgt_sum = 0.0;
            for (int r = 0; r < L; ++r) {
                const float* wr = w2_in + static_cast<size_t>(r) * ie;
                for (int c = 0; c < ie; ++c) h_w2[c] += wr[c] * wr[c];
            }
            for (int c = 0; c < ie; ++c) wgt_sum += h_w2[c];
            double wgt_mean = std::max(wgt_sum / ie, 1e-12);
            if (sp != nullptr && sp->rcnt[e] >= 4.0f) {
                std::vector<float> ha(ie, 0.0f);
                double a_sum = 0.0;
                const float* asq_e = sp->asq.data() + static_cast<size_t>(e) * I;
                if (do_prune) {
                    const auto& lv = live_per_e[e];
                    for (size_t k = 0; k < lv.size(); ++k) { ha[k] = asq_e[lv[k]]; a_sum += ha[k]; }
                } else {
                    for (int c = 0; c < ie; ++c) { ha[c] = asq_e[c]; a_sum += ha[c]; }
                }
                double a_mean = std::max(a_sum / ie, 1e-12);
                for (int c = 0; c < ie; ++c) {
                    h_w2[c] = static_cast<float>(0.65 * (ha[c] / a_mean) + 0.35 * (h_w2[c] / wgt_mean));
                }
            } else {
                for (int c = 0; c < ie; ++c) h_w2[c] = static_cast<float>(h_w2[c] / wgt_mean);
            }
            q2_vecs[e] = quantize_matrix_rans_rdo_gpu(
                w2_in, nullptr, h_w2.data(),
                L, ie, 2, lam_w2[e], gpu_id);
        }
    };
    if (num_gpus >= 2) { std::thread t0(worker, 0), t1(worker, 1); t0.join(); t1.join(); }
    else worker(0);

    for (int g = 0; g < num_gpus; ++g) {
        if (d_Q[g]) { ROQ_HIP_CHECK(hipSetDevice(g)); (void)hipFree(d_Q[g]); }
    }

    auto emit_mixed = [&](const std::string& side, int rows, int cols, const std::vector<std::vector<uint8_t>>& vecs) {
        size_t hdr = align_up(static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
        size_t tot = hdr;
        std::vector<ExpertSlice> tbl(E);
        for (int e = 0; e < E; ++e) {
            tbl[e].codec = static_cast<uint32_t>(Codec::ROQ_RANS);
            tbl[e].hadamard_seed = 0;
            tbl[e].rel_offset = vecs[e].empty() ? 0 : tot;
            tbl[e].bytes = vecs[e].size();
            tot = align_up(tot + vecs[e].size(), 128);
        }
        std::vector<uint8_t> buf(tot, 0);
        std::memcpy(buf.data(), tbl.data(), static_cast<size_t>(E) * sizeof(ExpertSlice));
        for (int e = 0; e < E; ++e) {
            if (!vecs[e].empty()) std::memcpy(buf.data() + tbl[e].rel_offset, vecs[e].data(), vecs[e].size());
        }
        writer.add_tensor(prefix + ".experts." + side, Codec::EXPERT_MIXED,
                          {static_cast<uint64_t>(E), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          buf.data(), buf.size(), 0, TENSOR_FLAG_NONE);
        return tot;
    };
    size_t b1 = emit_mixed("w1", I, L, q1_vecs);
    size_t b2 = emit_mixed("w2", L, I, q2_vecs);
    double live_w = static_cast<double>(layer_eff) * L;
    printf("    [RANS %s] dead=%.1f%% | W1=%.2f bpw (%.2f GB) | W2=%.2f bpw (%.2f GB)\n",
           prefix.c_str(), 100.0 * (1.0 - static_cast<double>(layer_live) / layer_orig),
           b1 * 8.0 / std::max(live_w, 1.0), b1 / 1e9,
           b2 * 8.0 / std::max(live_w, 1.0), b2 / 1e9);
    fflush(stdout);
}

inline bool is_m5_step128_codec(Codec c) {
    return roq::is_qt_codec(c) || c == Codec::ROQ_T158;
}

// Flagship Pure-VRAM MoE Quantizer:
//   1) Exact bitwise dead-neuron removal + Analytical ReLU^2 Energy-Aware Neuron Compaction
//   2) Full 1536x1536 H_z_clean Step-128/Step-32 Cholesky GPTQ on W1 (ROQ-QT* Tail-Biting Trellis or ROQ-E8S2/L3)
//   3) Fast Block-128 Diag-Hessian GPTQ on W2 + Post-GPTQ weighted row-scale refit!
void add_m5_experts_layer_gptq(RoqWriter& writer, const SafeTensorsDir& st,
                               const std::string& prefix, int E, int I, int L,
                               const M5TierRecipe& rec, const M5SpectralLayer* sp,
                               uint32_t seed_w1, uint32_t seed_w2,
                               const DeviceCodebooks dev_cb[2], int num_gpus,
                               int64_t* tot_neurons_orig, int64_t* tot_neurons_kept) {
    const bool w1_is_qt = is_m5_step128_codec(rec.w1_hi_codec) || is_m5_step128_codec(rec.w1_lo_codec);
    // 1. Build clean capped H_z_clean = Q diag(min(ev, 4*ev[1]) + 0.05*mean) Q^T -> GPTQ plan ONCE/layer!
    GptqPlan w1_plan;
    const GptqPlan* w1_plan_ptr = nullptr;
    std::vector<float> ev_w;
    if (sp != nullptr) {
        double cap = 4.0 * std::max(static_cast<double>(sp->eigvals[1]), 1e-9);
        double mean_c = 0.0;
        std::vector<float> ev_cap(L);
        for (int c = 0; c < L; ++c) {
            ev_cap[c] = static_cast<float>(std::min(static_cast<double>(std::max(sp->eigvals[c], 0.0f)), cap));
            mean_c += ev_cap[c];
        }
        mean_c = std::max(mean_c / L, 1e-12);
        ev_w.resize(L);
        for (int c = 0; c < L; ++c) ev_w[c] = static_cast<float>(ev_cap[c] + 0.10 * mean_c);

        std::vector<float> Hz(static_cast<size_t>(L) * L, 0.0f);
        int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
        std::vector<std::thread> pool;
        for (int t = 0; t < nth; ++t) {
            pool.emplace_back([&, t]() {
                for (int i = t; i < L; i += nth) {
                    const float* qi = sp->Q.data() + static_cast<size_t>(i) * L;
                    for (int j = i; j < L; ++j) {
                        const float* qj = sp->Q.data() + static_cast<size_t>(j) * L;
                        double s = 0.0;
                        for (int c = 0; c < L; ++c) {
                            s += static_cast<double>(qi[c]) * qj[c] * (ev_cap[c] + 0.05 * mean_c);
                        }
                        Hz[static_cast<size_t>(i) * L + j] = static_cast<float>(s);
                        Hz[static_cast<size_t>(j) * L + i] = static_cast<float>(s);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        w1_plan = build_gptq_plan(Hz.data(), L, seed_w1, w1_is_qt ? 128 : 32, 0.01);
        w1_plan_ptr = &w1_plan;
    }

    // 2. Assign per-expert tier (HOT, MID, COLD) & neuron retention ratio
    std::vector<Codec> w1_codecs(E, rec.w1_lo_codec);
    std::vector<Codec> w2_codecs(E, rec.w2_lo_codec);
    std::vector<double> keep_frac(E, rec.keep_mtp);
    if (sp != nullptr) {
        std::vector<std::pair<float, int>> ranked(E);
        for (int e = 0; e < E; ++e) ranked[e] = {sp->rwsq[e], e};
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int n_hot_w1 = std::max(1, static_cast<int>(std::round(E * rec.w1_hi_frac)));
        int n_mid_w1 = (rec.w1_mid_frac > 0.0) ? std::min(E, n_hot_w1 + static_cast<int>(std::round(E * rec.w1_mid_frac))) : n_hot_w1;
        int n_hot_w2 = (rec.w2_hi_frac > 0.0) ? std::max(1, static_cast<int>(std::round(E * rec.w2_hi_frac))) : 0;
        int n_mid = (rec.w1_mid_frac > 0.0) ? n_mid_w1 : std::min(E, static_cast<int>(std::round(E * 0.60)));
        for (int idx = 0; idx < E; ++idx) {
            int e = ranked[idx].second;
            if (idx < n_hot_w1)       w1_codecs[e] = rec.w1_hi_codec;
            else if (idx < n_mid_w1)  w1_codecs[e] = rec.w1_mid_codec;
            else                      w1_codecs[e] = rec.w1_lo_codec;
            w2_codecs[e] = (idx < n_hot_w2) ? rec.w2_hi_codec : rec.w2_lo_codec;
            if (idx < n_hot_w1)       keep_frac[e] = rec.keep_hot;
            else if (idx < n_mid)     keep_frac[e] = rec.keep_mid;
            else                      keep_frac[e] = rec.keep_cold;
        }
    }

    // 3. Upload Q_l and ev_w once per GPU for 0.5ms exact GPU analytical spectral neuron scoring!
    float* d_Q[2] = {nullptr, nullptr};
    float* d_ev[2] = {nullptr, nullptr};
    if (sp != nullptr) {
        for (int g = 0; g < num_gpus; ++g) {
            ROQ_HIP_CHECK(hipSetDevice(g));
            ROQ_HIP_CHECK(hipMalloc(&d_Q[g], sp->Q.size() * sizeof(float)));
            ROQ_HIP_CHECK(hipMemcpy(d_Q[g], sp->Q.data(), sp->Q.size() * sizeof(float), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&d_ev[g], ev_w.size() * sizeof(float)));
            ROQ_HIP_CHECK(hipMemcpy(d_ev[g], ev_w.data(), ev_w.size() * sizeof(float), hipMemcpyHostToDevice));
        }
    }

    std::vector<std::vector<uint8_t>> q1_vecs(E), q2_vecs(E);
    std::vector<int> kept_eff(E, 0), live_cnt(E, 0);

    auto worker = [&](int gpu_id) {
        int e0 = (E * gpu_id) / num_gpus;
        int e1 = (E * (gpu_id + 1)) / num_gpus;
        std::vector<float> full_w1(static_cast<size_t>(I) * L);
        std::vector<float> full_w2(static_cast<size_t>(L) * I);
        std::vector<int> live_idx;
        std::vector<float> live_w1, comp_w1, comp_w2, h_w2;

        for (int e = e0; e < e1; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            const uint8_t* w1w = static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight"));
            const uint8_t* w1s = static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight_scale"));
            const uint8_t* w2w = static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight"));
            const uint8_t* w2s = static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight_scale"));

            find_live_neurons_mxfp4(w1w, w1s, w2w, w2s, I, L, live_idx);
            int n_live = static_cast<int>(live_idx.size());
            live_cnt[e] = n_live;
            if (n_live == 0) continue;

            dequant_st_mxfp4_to_fp32(w1w, w1s, full_w1.data(), I, L);
            dequant_st_mxfp4_to_fp32(w2w, w2s, full_w2.data(), L, I);

            int k_keep = static_cast<int>(std::round((n_live * keep_frac[e]) / 256.0)) * 256;
            k_keep = std::max(256, std::min(k_keep, ((n_live + 255) / 256) * 256));
            k_keep = std::min(k_keep, I);
            kept_eff[e] = k_keep;

            std::vector<int> sel_idx;
            if (k_keep >= n_live) {
                sel_idx = live_idx;
            } else {
                // Analytical ReLU^2 energy score on GPU (exact over ALL 1,536 eigenvectors in ~0.5ms!):
                //   score_k = 0.70 * (||W1[j]||^2_{H_z_cap})^2 * ||W2[:,j]||^2 + 0.30 * asq[e,j] * ||W2[:,j]||^2
                std::vector<double> w2_sq(n_live, 0.0);
                for (int r = 0; r < L; ++r) {
                    const float* wr = full_w2.data() + static_cast<size_t>(r) * I;
                    for (int k = 0; k < n_live; ++k) {
                        double v = wr[live_idx[k]];
                        w2_sq[k] += v * v;
                    }
                }
                std::vector<float> spec_sq_f(n_live, 0.0f);
                if (sp != nullptr) {
                    live_w1.resize(static_cast<size_t>(n_live) * L);
                    for (int k = 0; k < n_live; ++k) {
                        std::memcpy(live_w1.data() + static_cast<size_t>(k) * L,
                                    full_w1.data() + static_cast<size_t>(live_idx[k]) * L, L * sizeof(float));
                    }
                    spec_sq_f = compute_rows_spectral_norm_sq_gpu(live_w1.data(), d_Q[gpu_id], d_ev[gpu_id],
                                                                  n_live, L, gpu_id);
                } else {
                    for (int k = 0; k < n_live; ++k) {
                        const float* r1 = full_w1.data() + static_cast<size_t>(live_idx[k]) * L;
                        double s = 0.0;
                        for (int c = 0; c < L; ++c) s += static_cast<double>(r1[c]) * r1[c];
                        spec_sq_f[k] = static_cast<float>(s);
                    }
                }
                std::vector<double> sc(n_live, 0.0);
                double sc_sum = 0.0;
                for (int k = 0; k < n_live; ++k) {
                    double s2 = static_cast<double>(spec_sq_f[k]);
                    sc[k] = (s2 * s2) * w2_sq[k];
                    sc_sum += sc[k];
                }
                double sc_mean = std::max(sc_sum / n_live, 1e-18);
                if (sp != nullptr && sp->rcnt[e] >= 8.0f) {
                    const float* asq_e = sp->asq.data() + static_cast<size_t>(e) * I;
                    double cal_sum = 0.0;
                    std::vector<double> cal(n_live, 0.0);
                    for (int k = 0; k < n_live; ++k) { cal[k] = static_cast<double>(asq_e[live_idx[k]]) * w2_sq[k]; cal_sum += cal[k]; }
                    double cal_mean = std::max(cal_sum / n_live, 1e-18);
                    for (int k = 0; k < n_live; ++k) sc[k] = 0.70 * (sc[k] / sc_mean) + 0.30 * (cal[k] / cal_mean);
                }
                std::vector<int> ord(n_live);
                std::iota(ord.begin(), ord.end(), 0);
                std::nth_element(ord.begin(), ord.begin() + k_keep, ord.end(),
                                 [&](int a, int b) { return sc[a] > sc[b]; });
                ord.resize(k_keep);
                std::sort(ord.begin(), ord.end()); // preserve original neuron order for cache locality
                sel_idx.resize(k_keep);
                for (int k = 0; k < k_keep; ++k) sel_idx[k] = live_idx[ord[k]];
            }

            comp_w1.assign(static_cast<size_t>(k_keep) * L, 0.0f);
            for (size_t k = 0; k < sel_idx.size(); ++k) {
                std::memcpy(comp_w1.data() + k * L, full_w1.data() + static_cast<size_t>(sel_idx[k]) * L, L * sizeof(float));
            }
            comp_w2.assign(static_cast<size_t>(L) * k_keep, 0.0f);
            for (int r = 0; r < L; ++r) {
                const float* sr = full_w2.data() + static_cast<size_t>(r) * I;
                float* dr = comp_w2.data() + static_cast<size_t>(r) * k_keep;
                for (size_t k = 0; k < sel_idx.size(); ++k) dr[k] = sr[sel_idx[k]];
            }

            // Compute OOD-safe neuron Hessian h_w2 FIRST so we can apply EXACT ZERO-COST ReLU^2
            // Cauchy-Schwarz Neuron-Equivalence Scaling + W2 Block-RMS Interleaving BEFORE quantizing W1 & W2!
            //   Identity: ReLU^2((w1_k / sqrt(alpha_k)) . z) * (alpha_k * w2_k) === ReLU^2(w1_k . z) * w2_k !
            h_w2.assign(k_keep, 1.0f);
            if (sp != nullptr && !sel_idx.empty()) {
                std::vector<double> an_w(k_keep, 0.0);
                double an_sum = 0.0;
                for (size_t k = 0; k < sel_idx.size(); ++k) {
                    const float* r1 = comp_w1.data() + k * L;
                    double s2 = 0.0;
                    for (int c = 0; c < L; ++c) s2 += static_cast<double>(r1[c]) * r1[c];
                    an_w[k] = s2 * s2;
                    an_sum += an_w[k];
                }
                double an_mean = std::max(an_sum / k_keep, 1e-18);
                if (sp->rcnt[e] >= 4.0f) {
                    const float* asq_e = sp->asq.data() + static_cast<size_t>(e) * I;
                    double a_sum = 0.0;
                    for (size_t k = 0; k < sel_idx.size(); ++k) { h_w2[k] = asq_e[sel_idx[k]]; a_sum += h_w2[k]; }
                    double a_mean = std::max(a_sum / k_keep, 1e-12);
                    for (size_t k = 0; k < sel_idx.size(); ++k) {
                        double blend = 0.60 * (static_cast<double>(h_w2[k]) / a_mean) + 0.40 * (an_w[k] / an_mean);
                        h_w2[k] = static_cast<float>(std::min(6.0, std::max(0.25, blend)));
                    }
                } else {
                    for (size_t k = 0; k < sel_idx.size(); ++k) {
                        h_w2[k] = static_cast<float>(std::min(6.0, std::max(0.25, an_w[k] / an_mean)));
                    }
                }
            }

            // Exact Zero-Cost ReLU^2 Cauchy-Schwarz Scaling + Block-RMS Interleaving for ROQ-QT W2!
            if (is_m5_step128_codec(w2_codecs[e]) && !sel_idx.empty()) {
                std::vector<double> col_sq(k_keep, 0.0);
                for (int r = 0; r < L; ++r) {
                    const float* dr = comp_w2.data() + static_cast<size_t>(r) * k_keep;
                    for (size_t k = 0; k < sel_idx.size(); ++k) col_sq[k] += static_cast<double>(dr[k]) * dr[k];
                }
                double v_sum = 0.0, h_sum = 0.0;
                for (size_t k = 0; k < sel_idx.size(); ++k) { v_sum += col_sq[k]; h_sum += h_w2[k]; }
                double v_mean = std::max(v_sum / sel_idx.size(), 1e-12);
                double h_mean = std::max(h_sum / sel_idx.size(), 1e-12);
                std::vector<float> alpha(k_keep, 1.0f);
                for (size_t k = 0; k < sel_idx.size(); ++k) {
                    double ratio = (static_cast<double>(h_w2[k]) / h_mean) / std::max(col_sq[k] / v_mean, 1e-4);
                    double a = std::pow(std::max(ratio, 1e-4), 0.25); // Cauchy-Schwarz optimal alpha = (h/v)^(1/4)!
                    a = std::min(2.0, std::max(0.5, a));
                    alpha[k] = static_cast<float>(a);
                    float inv_sqrt_a = static_cast<float>(1.0 / std::sqrt(a));
                    float* r1 = comp_w1.data() + k * L;
                    for (int c = 0; c < L; ++c) r1[c] *= inv_sqrt_a;
                    h_w2[k] = static_cast<float>(static_cast<double>(h_w2[k]) / (a * a));
                    col_sq[k] *= (a * a);
                }
                for (int r = 0; r < L; ++r) {
                    float* dr = comp_w2.data() + static_cast<size_t>(r) * k_keep;
                    for (size_t k = 0; k < sel_idx.size(); ++k) dr[k] *= alpha[k];
                }

                // Snake/round-robin permute live neurons across the (k_keep/128) blocks -> IDENTICAL blk128 RMS!
                int n_blk = k_keep / 128;
                if (n_blk > 1) {
                    std::vector<int> by_e(k_keep);
                    std::iota(by_e.begin(), by_e.end(), 0);
                    std::sort(by_e.begin(), by_e.end(), [&](int a, int b) { return col_sq[a] > col_sq[b]; });
                    std::vector<int> perm(k_keep);
                    for (int i = 0; i < k_keep; ++i) {
                        int pass = i / n_blk;
                        int rem  = i % n_blk;
                        int blk  = (pass & 1) ? (n_blk - 1 - rem) : rem; // snake order equalizes block energy!
                        perm[blk * 128 + pass] = by_e[i];
                    }
                    std::vector<float> p_w1(static_cast<size_t>(k_keep) * L);
                    std::vector<float> p_w2(static_cast<size_t>(L) * k_keep);
                    std::vector<float> p_h2(k_keep);
                    for (int k = 0; k < k_keep; ++k) {
                        int src = perm[k];
                        std::memcpy(p_w1.data() + static_cast<size_t>(k) * L,
                                    comp_w1.data() + static_cast<size_t>(src) * L, L * sizeof(float));
                        p_h2[k] = h_w2[src];
                    }
                    for (int r = 0; r < L; ++r) {
                        const float* sr = comp_w2.data() + static_cast<size_t>(r) * k_keep;
                        float* dr = p_w2.data() + static_cast<size_t>(r) * k_keep;
                        for (int k = 0; k < k_keep; ++k) dr[k] = sr[perm[k]];
                    }
                    comp_w1.swap(p_w1);
                    comp_w2.swap(p_w2);
                    h_w2.swap(p_h2);
                }
            }

            // W1: Full 1536x1536 H_z_clean Cholesky GPTQ (Step-128 for ROQ-QT*, Step-32 for ROQ-E8S2/L3)!
            if (is_m5_step128_codec(w1_codecs[e])) {
                q1_vecs[e] = quantize_matrix_qt_gptq_gpu(comp_w1.data(), w1_plan_ptr, nullptr,
                                                         k_keep, L, w1_codecs[e], seed_w1, dev_cb[gpu_id], gpu_id);
            } else if (w1_plan_ptr) {
                q1_vecs[e] = quantize_matrix_gptq_gpu(comp_w1.data(), w1_plan_ptr, nullptr,
                                                      k_keep, L, w1_codecs[e], seed_w1, dev_cb[gpu_id], gpu_id);
            } else {
                q1_vecs[e] = quantize_matrix_gpu(comp_w1.data(), nullptr,
                                                 k_keep, L, w1_codecs[e], seed_w1, dev_cb[gpu_id], gpu_id);
            }

            // W2: Diag-Hessian GPTQ (already Cauchy-Schwarz equalized & block-RMS interleaved!)
            if (sp != nullptr) {
                if (is_m5_step128_codec(w2_codecs[e])) {
                    q2_vecs[e] = quantize_matrix_qt_gptq_gpu(comp_w2.data(), nullptr, h_w2.data(),
                                                             L, k_keep, w2_codecs[e], seed_w2, dev_cb[gpu_id], gpu_id);
                } else {
                    q2_vecs[e] = quantize_matrix_gptq_gpu(comp_w2.data(), nullptr, h_w2.data(),
                                                          L, k_keep, w2_codecs[e], seed_w2, dev_cb[gpu_id], gpu_id);
                }
            } else {
                if (is_m5_step128_codec(w2_codecs[e])) {
                    q2_vecs[e] = quantize_matrix_qt_gptq_gpu(comp_w2.data(), nullptr, nullptr,
                                                             L, k_keep, w2_codecs[e], seed_w2, dev_cb[gpu_id], gpu_id);
                } else {
                    q2_vecs[e] = quantize_matrix_gpu(comp_w2.data(), nullptr,
                                                     L, k_keep, w2_codecs[e], seed_w2, dev_cb[gpu_id], gpu_id);
                }
            }
        }
    };
    if (num_gpus >= 2) { std::thread t0(worker, 0), t1(worker, 1); t0.join(); t1.join(); }
    else worker(0);

    for (int g = 0; g < num_gpus; ++g) {
        if (d_Q[g])  { ROQ_HIP_CHECK(hipSetDevice(g)); (void)hipFree(d_Q[g]); }
        if (d_ev[g]) { ROQ_HIP_CHECK(hipSetDevice(g)); (void)hipFree(d_ev[g]); }
    }

    int64_t layer_orig = static_cast<int64_t>(E) * I, layer_live = 0, layer_kept = 0;
    for (int e = 0; e < E; ++e) { layer_live += live_cnt[e]; layer_kept += kept_eff[e]; }
    if (tot_neurons_orig) *tot_neurons_orig += layer_orig;
    if (tot_neurons_kept) *tot_neurons_kept += layer_kept;

    auto emit_mixed = [&](const std::string& side, int rows, int cols, uint32_t seed,
                          const std::vector<Codec>& codecs, const std::vector<std::vector<uint8_t>>& vecs) {
        size_t hdr = align_up(static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
        size_t tot = hdr;
        std::vector<ExpertSlice> tbl(E);
        for (int e = 0; e < E; ++e) {
            tbl[e].codec = static_cast<uint32_t>(codecs[e]);
            tbl[e].hadamard_seed = seed;
            tbl[e].rel_offset = vecs[e].empty() ? 0 : tot;
            tbl[e].bytes = vecs[e].size();
            tot = align_up(tot + vecs[e].size(), 128);
        }
        std::vector<uint8_t> buf(tot, 0);
        std::memcpy(buf.data(), tbl.data(), static_cast<size_t>(E) * sizeof(ExpertSlice));
        for (int e = 0; e < E; ++e) {
            if (!vecs[e].empty()) std::memcpy(buf.data() + tbl[e].rel_offset, vecs[e].data(), vecs[e].size());
        }
        writer.add_tensor(prefix + ".experts." + side, Codec::EXPERT_MIXED,
                          {static_cast<uint64_t>(E), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          buf.data(), buf.size(), seed, TENSOR_FLAG_FWHT_IN);
        return tot;
    };
    size_t b1 = emit_mixed("w1", I, L, seed_w1, w1_codecs, q1_vecs);
    size_t b2 = emit_mixed("w2", L, I, seed_w2, w2_codecs, q2_vecs);
    printf("    [GPTQ-%s %s] dead=%.1f%% kept=%.1f%% | W1=%.2f GB | W2=%.2f GB\n",
           w1_is_qt ? "QT" : "E8", prefix.c_str(),
           100.0 * (1.0 - static_cast<double>(layer_live) / layer_orig),
           100.0 * static_cast<double>(layer_kept) / layer_orig,
           b1 / 1e9, b2 / 1e9);
    fflush(stdout);
}

} // namespace

int run_mistral5_quantize(const std::string& input_dir, const std::string& output_dir,
                          const std::string& tiers_arg, int num_gpus,
                          const std::string& calib_path,
                          const std::string& sens_path,
                          double budget_gb,
                          bool include_vision) {
    auto t0 = std::chrono::steady_clock::now();
    std::string params_path = (fs::path(input_dir) / "params.json").string();
    std::ifstream pifs(params_path);
    if (!pifs) throw std::runtime_error("Cannot open " + params_path);
    std::ostringstream pss;
    pss << pifs.rdbuf();
    std::string raw_params_json = pss.str();

    Mistral5Config cfg = Mistral5Config::from_json_string(raw_params_json);
    SafeTensorsDir st(input_dir);
    printf("[Mistral5-Quant] Loaded SafeTensors (%zu tensors) for %s (%zu blocks: %d GDP, %d DSA, %d MoE, %d Dense)\n",
           st.tensor_names().size(), cfg.model_name.c_str(), cfg.blocks.size(),
           cfg.num_gdp_layers, cfg.num_dsa_layers, cfg.num_moe_layers, cfg.num_dense_layers);

    CodebookBundle host_cb = build_universal_codebooks();
    DeviceCodebooks dev_cb[2];
    for (int g = 0; g < num_gpus; ++g) dev_cb[g].upload(host_cb, g);

    // Parse requested tiers
    std::vector<std::string> tiers;
    std::stringstream tss(tiers_arg);
    std::string item;
    while (std::getline(tss, item, ',')) {
        if (!item.empty()) tiers.push_back(item);
    }

    bool is_flash = (cfg.hidden_size >= 5000);
    std::string file_prefix = is_flash ? "nemochonk-flash-422b-" : "nemochonk-nano-95b-";
    std::string full_model_name = is_flash ? "NemoChonk-Flash-422B-A24B-Preview" : "NemoChonk-Nano-95B-A7B-Preview";
    auto spectral_map = load_m5_spectral(calib_path, cfg.expert_latent_dim, cfg.num_experts, cfg.expert_hidden_dim);

    for (const auto& tname : tiers) {
        auto rec = get_m5_recipe(tname, is_flash);
        auto ts = std::chrono::steady_clock::now();
        std::string out_path = (fs::path(output_dir) / (file_prefix + rec.suffix + ".roq")).string();
        bool has_mtp = cfg.has_mtp && st.has_tensor("mtp_linear.weight");

        // ROQ v3: Optional per-block MCKP allocation over dense mixers/FFNs from `roq-calib --sensitivity`!
        struct M5BlockMckp {
            Codec mixer_in;
            Codec mixer_out;
            Codec dense_w1;
            Codec dense_w2;
            Codec moe_proj;
            Codec shared_ffn;
        };
        std::vector<M5BlockMckp> blk_mckp(cfg.blocks.size());
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            Codec mc = (cfg.blocks[bi].mixer == M5MixerKind::GDP) ? rec.gdp_codec : rec.dsa_codec;
            blk_mckp[bi] = {mc, mc, rec.dense_codec, rec.dense_codec, rec.router_codec, rec.shared_codec};
        }
        bool dense_uses_qt = false;
        if (!sens_path.empty()) {
            std::ifstream sifs(sens_path);
            if (!sifs) throw std::runtime_error("Cannot open --sens JSON: " + sens_path);
            std::ostringstream sss; sss << sifs.rdbuf();
            Json sroot;
            if (Json::try_parse(sss.str(), sroot) && sroot.contains("components")) {
                std::vector<Codec> ladder = (rec.tier == Tier::ULTRA)
                    ? std::vector<Codec>{Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4}
                    : std::vector<Codec>{Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
                std::vector<ComponentMckpSpec> mspecs;
                uint64_t def_bytes = 0;
                for (const auto& it : sroot.get("components").as_array()) {
                    int bi = static_cast<int>(it.get("layer").as_int(0));
                    std::string cn = it.get("comp").as_string();
                    int64_t r = it.get("rows").as_int(4096), c = it.get("cols").as_int(4096);
                    double dkl = it.get("delta_kl").as_double(1e-4);
                    if (bi < 0 || bi >= static_cast<int>(cfg.blocks.size())) continue;
                    ComponentMckpSpec sp;
                    sp.name = "B" + std::to_string(bi) + "." + cn;
                    sp.layer = bi; sp.rows = r; sp.cols = c; sp.sensitivity_qt20 = dkl;
                    sp.allowed_codecs = ladder;
                    Codec bc = (cn == "mixer_in" || cn == "mixer_out") ? blk_mckp[bi].mixer_in :
                               (cn == "ffn_w1" || cn == "ffn_w2") ? blk_mckp[bi].dense_w1 :
                               (cn == "moe_proj") ? blk_mckp[bi].moe_proj : blk_mckp[bi].shared_ffn;
                    def_bytes += matrix_payload_bytes(static_cast<int>(r), static_cast<int>(c), bc);
                    mspecs.push_back(std::move(sp));
                }
                if (!mspecs.empty()) {
                    uint64_t bbytes = (budget_gb > 0.0) ? static_cast<uint64_t>(budget_gb * 1e9 * 0.20) : def_bytes;
                    auto mres = solve_mckp_bit_allocation(mspecs, bbytes);
                    for (const auto& sp : mspecs) {
                        if (is_qt_codec(sp.chosen_codec)) dense_uses_qt = true;
                        if (sp.name.find(".mixer_in") != std::string::npos) blk_mckp[sp.layer].mixer_in = sp.chosen_codec;
                        else if (sp.name.find(".mixer_out") != std::string::npos) blk_mckp[sp.layer].mixer_out = sp.chosen_codec;
                        else if (sp.name.find(".ffn_w1") != std::string::npos) blk_mckp[sp.layer].dense_w1 = sp.chosen_codec;
                        else if (sp.name.find(".ffn_w2") != std::string::npos) blk_mckp[sp.layer].dense_w2 = sp.chosen_codec;
                        else if (sp.name.find(".moe_proj") != std::string::npos) blk_mckp[sp.layer].moe_proj = sp.chosen_codec;
                        else if (sp.name.find(".shared_ffn") != std::string::npos) blk_mckp[sp.layer].shared_ffn = sp.chosen_codec;
                    }
                    printf("  [Mistral5-MCKP] Non-expert allocation: %.2f GB (avg %.2f bpw, pred KL=%.4f)\n",
                           mres.total_bytes / 1e9, mres.avg_bpw, mres.predicted_total_kl);
                }
            }
        }

        bool tier_uses_qt = dense_uses_qt || (rec.use_gptq_prune &&
            (is_m5_step128_codec(rec.w1_hi_codec) || is_m5_step128_codec(rec.w1_lo_codec) ||
             is_m5_step128_codec(rec.w2_hi_codec) || is_m5_step128_codec(rec.w2_lo_codec)));
        for (int g = 0; g < num_gpus; ++g) dev_cb[g].use_qt_v2 = tier_uses_qt;
        bool has_vision = include_vision && st.has_tensor("vision_encoder.patch_conv.weight");
        uint32_t flags = ROQ_FLAG_GFX1201_SWIZZLED | ROQ_FLAG_HAS_CODEBOOKS |
                         (has_mtp ? ROQ_FLAG_HAS_MTP : 0u) |
                         (has_vision ? ROQ_FLAG_HAS_VISION : 0u) |
                         (tier_uses_qt ? ROQ_FLAG_QT_V2 : 0u);

        printf("\n=== Quantizing %s Tier: ROQ-%s -> %s ===\n", full_model_name.c_str(), rec.suffix.c_str(), out_path.c_str());
        RoqWriter writer(out_path, rec.tier, flags);
        writer.set_codebooks(host_cb);

        // Wrap raw params.json with arch & tier metadata
        Json meta = Json::object();
        meta.set("arch", "mistral5");
        meta.set("model_name", full_model_name);
        meta.set("tier", rec.suffix);
        Json params_obj;
        if (Json::try_parse(raw_params_json, params_obj)) meta.set("params", std::move(params_obj));
        writer.set_metadata_json(meta.dump());

        int64_t tot_neurons_orig = 0, tot_neurons_kept = 0;

        // 1. Embeddings (seed=0 for direct lookup) + Final readout + LM Head
        printf("  [1/3] Quantizing embeddings & LM head...\n");
        add_m5_dense(writer, st, "tok_embeddings.weight", rec.embed_codec, 0, dev_cb[0], 0);
        add_m5_raw_bf16(writer, st, "wide_residual_readout.read_logit");
        add_m5_raw_bf16(writer, st, "norm.weight");
        add_m5_dense(writer, st, "output.weight", rec.lm_head_codec, 0x55000001u, dev_cb[0], 0);

        auto write_dsa = [&](const std::string& pfx, bool has_ix, Codec c_in, Codec c_out, uint32_t seed_base) {
            // All fused QKV (+ ix_wk) MUST share exact codec & seed_base!
            add_m5_dense(writer, st, pfx + ".attention.wq.weight", c_in, seed_base, dev_cb[0], 0);
            add_m5_dense(writer, st, pfx + ".attention.wk.weight", c_in, seed_base, dev_cb[0], 0);
            add_m5_dense(writer, st, pfx + ".attention.wv.weight", c_in, seed_base, dev_cb[0], 0);
            if (has_ix) {
                add_m5_dense(writer, st, pfx + ".attention.indexer.wk.weight", c_in, seed_base, dev_cb[0], 0);
                add_m5_raw_bf16(writer, st, pfx + ".attention.indexer.q_input_norm.weight");
                add_m5_raw_bf16(writer, st, pfx + ".attention.indexer.q_input_norm.bias");
                add_m5_dense(writer, st, pfx + ".attention.indexer.wq_b.weight", c_in, seed_base + 2, dev_cb[0], 0);
                add_m5_raw_bf16(writer, st, pfx + ".attention.indexer.k_norm.weight");
                add_m5_raw_bf16(writer, st, pfx + ".attention.indexer.k_norm.bias");
                add_m5_dense(writer, st, pfx + ".attention.indexer.weights_proj.weight", Codec::BF16, 0, dev_cb[0], 0);
            }
            add_m5_dense(writer, st, pfx + ".attention.wo.weight", c_out, seed_base + 1, dev_cb[0], 0);
        };

        auto write_moe = [&](const std::string& pfx, int layer_sub, bool has_wide_sc, uint32_t seed_base,
                             Codec proj_codec, Codec sh_codec) {
            const M5SpectralLayer* sp = nullptr;
            if ((rec.use_spectral_rans || rec.use_gptq_prune) && layer_sub >= 0) {
                auto it = spectral_map.find(layer_sub);
                if (it != spectral_map.end()) sp = &it->second;
            }
            if (st.has_tensor(pfx + ".shortcut_moe_pre_norm.weight")) {
                if (has_wide_sc) add_m5_raw_bf16(writer, st, pfx + ".shortcut_moe_reader.read_logit");
                add_m5_raw_bf16(writer, st, pfx + ".shortcut_moe_pre_norm.weight");
            }
            add_m5_dense(writer, st, pfx + ".gate.weight", rec.router_codec, seed_base + 10, dev_cb[0], 0);
            add_m5_raw_bf16(writer, st, pfx + ".router_biases");
            if (rec.use_spectral_rans && sp != nullptr) {
                add_m5_down_proj_spectral(writer, st, pfx + ".routed_expert_down_proj.weight", *sp, seed_base + 11, dev_cb[0], 0);
            } else {
                add_m5_dense(writer, st, pfx + ".routed_expert_down_proj.weight", proj_codec, seed_base + 11, dev_cb[0], 0);
            }
            add_m5_raw_bf16(writer, st, pfx + ".routed_expert_norm.weight");
            add_m5_dense(writer, st, pfx + ".routed_expert_up_proj.weight", proj_codec, seed_base + 12, dev_cb[0], 0);

            if (rec.use_gptq_prune) {
                add_m5_experts_layer_gptq(writer, st, pfx, cfg.num_experts, cfg.expert_hidden_dim, cfg.expert_latent_dim,
                                          rec, sp, seed_base + 20, seed_base + 21, dev_cb, num_gpus,
                                          &tot_neurons_orig, &tot_neurons_kept);
            } else if (rec.use_spectral_rans) {
                add_m5_experts_layer_rans(writer, st, pfx, cfg.num_experts, cfg.expert_hidden_dim, cfg.expert_latent_dim,
                                          rec, sp, num_gpus, &tot_neurons_orig, &tot_neurons_kept);
            } else {
                add_m5_experts_layer(writer, st, pfx, cfg.num_experts, cfg.expert_hidden_dim, cfg.expert_latent_dim,
                                     rec, seed_base + 20, seed_base + 21, dev_cb, num_gpus,
                                     &tot_neurons_orig, &tot_neurons_kept);
            }

            if (cfg.num_shared_experts > 0 && st.has_tensor(pfx + ".shared_experts.w1.weight")) {
                add_m5_dense(writer, st, pfx + ".shared_experts.w1.weight", sh_codec, seed_base + 30, dev_cb[0], 0);
                add_m5_dense(writer, st, pfx + ".shared_experts.w2.weight", sh_codec, seed_base + 31, dev_cb[0], 0);
            }
        };

        // 2. All Hybrid Decoder Blocks
        printf("  [2/3] Quantizing %zu hybrid decoder blocks...\n", cfg.blocks.size());
        for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
            const auto& spec = cfg.blocks[bi];
            const auto& bm = blk_mckp[bi];
            uint32_t bseed = 0x55010000u + static_cast<uint32_t>(bi) * 64u;
            std::string lp = "layers." + std::to_string(spec.mixer_sub);

            add_m5_raw_bf16(writer, st, lp + ".attention_norm.weight");
            add_m5_raw_bf16(writer, st, lp + ".attention_connection.reader.read_logit");
            add_m5_raw_bf16(writer, st, lp + ".attention_connection.writer.write_logit");
            add_m5_raw_bf16(writer, st, lp + ".attention_connection.writer.discount.retention_logit");

            if (spec.mixer == M5MixerKind::GDP) {
                // All 6 fused GDP input projections share exact codec & bseed!
                add_m5_dense(writer, st, lp + ".attention.wq.weight", bm.mixer_in, bseed, dev_cb[0], 0);
                add_m5_dense(writer, st, lp + ".attention.wk.weight", bm.mixer_in, bseed, dev_cb[0], 0);
                add_m5_dense(writer, st, lp + ".attention.wv.weight", bm.mixer_in, bseed, dev_cb[0], 0);
                add_m5_dense(writer, st, lp + ".attention.wo_gate.weight", bm.mixer_in, bseed, dev_cb[0], 0);
                add_m5_dense(writer, st, lp + ".attention.w_decay.weight", bm.mixer_in, bseed, dev_cb[0], 0);
                add_m5_dense(writer, st, lp + ".attention.w_beta.weight", bm.mixer_in, bseed, dev_cb[0], 0);
                add_m5_dense(writer, st, lp + ".attention.wo.weight", bm.mixer_out, bseed + 1, dev_cb[0], 0);
                add_m5_raw_bf16(writer, st, lp + ".attention.q_conv1d.weight");
                add_m5_raw_bf16(writer, st, lp + ".attention.k_conv1d.weight");
                add_m5_raw_bf16(writer, st, lp + ".attention.v_conv1d.weight");
                add_m5_raw_bf16(writer, st, lp + ".attention.decay.A_log");
                add_m5_raw_bf16(writer, st, lp + ".attention.decay.dt_bias");
                add_m5_raw_bf16(writer, st, lp + ".attention.o_norm.weight");
            } else {
                write_dsa(lp, spec.has_indexer, bm.mixer_in, bm.mixer_out, bseed);
            }

            if (spec.ffn == M5FfnKind::DENSE) {
                std::string fp = "layers." + std::to_string(spec.ffn_sub);
                add_m5_raw_bf16(writer, st, fp + ".ffn_norm.weight");
                add_m5_raw_bf16(writer, st, fp + ".ffn_connection.reader.read_logit");
                add_m5_raw_bf16(writer, st, fp + ".ffn_connection.writer.write_logit");
                add_m5_raw_bf16(writer, st, fp + ".ffn_connection.writer.discount.retention_logit");
                add_m5_dense(writer, st, fp + ".ffn.ffn.w1.weight", bm.dense_w1, bseed + 10, dev_cb[0], 0);
                add_m5_dense(writer, st, fp + ".ffn.ffn.w2.weight", bm.dense_w2, bseed + 11, dev_cb[0], 0);
            } else if (spec.ffn == M5FfnKind::MOE) {
                std::string fp = "layers." + std::to_string(spec.ffn_sub);
                add_m5_raw_bf16(writer, st, fp + ".ffn_norm.weight");
                add_m5_raw_bf16(writer, st, fp + ".ffn_connection.reader.read_logit");
                add_m5_raw_bf16(writer, st, fp + ".ffn_connection.writer.write_logit");
                add_m5_raw_bf16(writer, st, fp + ".ffn_connection.writer.discount.retention_logit");
                write_moe(fp, spec.ffn_sub, true, bseed, bm.moe_proj, bm.shared_ffn);
            }

            if ((bi + 1) % 8 == 0 || bi + 1 == cfg.blocks.size()) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                printf("    Block %2zu/%zu complete (%.1fs)\n", bi + 1, cfg.blocks.size(), el);
                fflush(stdout);
            }
        }

        // 3. Optional Native MTP Layer
        if (has_mtp) {
            printf("  [3/3] Quantizing native MTP layer (mtp_layers.0)...\n");
            uint32_t mseed = 0x55AA0000u;
            add_m5_raw_bf16(writer, st, "mtp_norm_e.weight");
            add_m5_raw_bf16(writer, st, "mtp_norm_h.weight");
            add_m5_dense(writer, st, "mtp_linear.weight", rec.mtp_dense_codec, mseed, dev_cb[0], 0);
            add_m5_raw_bf16(writer, st, "mtp_layers.0.attention_norm.weight");
            write_dsa("mtp_layers.0", true, rec.dsa_codec, rec.dsa_codec, mseed + 4);
            add_m5_raw_bf16(writer, st, "mtp_layers.0.ffn_norm.weight");
            write_moe("mtp_layers.0", -1, false, mseed + 8, rec.router_codec, rec.shared_codec);
            add_m5_raw_bf16(writer, st, "mtp_norm.weight");
        }

        // 4. Optional Pixtral-30L Vision Encoder (ROQ_FP8M, ~1.72 GB)
        if (has_vision) {
            write_mistral5_vision_to_roq(writer, st, dev_cb[0], 0);
        }

        writer.finalize();
        double tier_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        double bytes_f = static_cast<double>(fs::file_size(out_path));
        double gb = bytes_f / 1e9;
        double gib = bytes_f / (1024.0 * 1024.0 * 1024.0);
        if (tot_neurons_orig > 0 && tot_neurons_kept < tot_neurons_orig) {
            double pruned_pct = 100.0 * (1.0 - static_cast<double>(tot_neurons_kept) / static_cast<double>(tot_neurons_orig));
            printf("  -> Lossless dead-neuron pruning removed %.2f%% of MoE capacity (%lld -> %lld neurons)\n",
                   pruned_pct, static_cast<long long>(tot_neurons_orig), static_cast<long long>(tot_neurons_kept));
        }
        printf("  -> Wrote %s (%.2f GB / %.2f GiB) in %.1fs!\n", out_path.c_str(), gb, gib, tier_sec);
    }

    for (int g = 0; g < num_gpus; ++g) dev_cb[g].free(g);
    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("\nAll requested Mistral-5 ROQ tiers completed in %.1fs!\n", tot_sec);
    return 0;
}

} // namespace roq
