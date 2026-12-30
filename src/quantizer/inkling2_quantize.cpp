// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/inkling2_config.h"
#include "roq/json.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include <hip/hip_fp16.h>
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
#include <vector>

namespace fs = std::filesystem;

namespace roq {

namespace {

inline uint16_t host_f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float host_ue8m0_to_f32(uint8_t e) {
    if (e == 255) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

inline void dequant_nvfp4_expert_to_fp32(const uint8_t* w_u8, const uint8_t* sc_fp8,
                                         float outer_scale, int N, int K,
                                         bool deinterleave_gu, float* out_f32,
                                         double* out_energy = nullptr) {
    const int I = N / 2;
    const size_t q_row_bytes = static_cast<size_t>(K) / 2;
    const size_t s_row_bytes = static_cast<size_t>(K) / 16;
    double sq = 0.0;

    for (int dst_r = 0; dst_r < N; ++dst_r) {
        int src_r = deinterleave_gu ? ((dst_r < I) ? (2 * dst_r) : (2 * (dst_r - I) + 1)) : dst_r;
        const uint8_t* sq_p = w_u8 + static_cast<size_t>(src_r) * q_row_bytes;
        const uint8_t* ss_p = sc_fp8 + static_cast<size_t>(src_r) * s_row_bytes;
        float* dr = out_f32 + static_cast<size_t>(dst_r) * K;
        for (int g = 0; g < K / 16; ++g) {
            float sc = fp8_e4m3_to_float(ss_p[g]) * outer_scale;
            const uint8_t* qb = sq_p + g * 8;
            float* dg = dr + g * 16;
            for (int i = 0; i < 8; ++i) {
                uint8_t b = qb[i];
                float v0 = kFP4E2M1[b & 0xFu] * sc;
                float v1 = kFP4E2M1[b >> 4] * sc;
                dg[i * 2 + 0] = v0;
                dg[i * 2 + 1] = v1;
                if (out_energy) sq += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
            }
        }
    }
    if (out_energy) *out_energy = sq;
}

inline void dequant_mxfp8_expert_to_fp32(const uint8_t* w_fp8, const uint8_t* sc_ue8m0,
                                         int N, int K, bool deinterleave_gu, float* out_f32,
                                         double* out_energy = nullptr) {
    const int I = N / 2;
    const int groups = K / 32;
    double sq = 0.0;
    for (int dst_r = 0; dst_r < N; ++dst_r) {
        int src_r = deinterleave_gu ? ((dst_r < I) ? (2 * dst_r) : (2 * (dst_r - I) + 1)) : dst_r;
        const uint8_t* sq_p = w_fp8 + static_cast<size_t>(src_r) * K;
        const uint8_t* ss_p = sc_ue8m0 + static_cast<size_t>(src_r) * groups;
        float* dr = out_f32 + static_cast<size_t>(dst_r) * K;
        for (int g = 0; g < groups; ++g) {
            float sc = host_ue8m0_to_f32(ss_p[g]);
            for (int j = 0; j < 32; ++j) {
                float v = fp8_e4m3_to_float(sq_p[g * 32 + j]) * sc;
                dr[g * 32 + j] = v;
                if (out_energy) sq += static_cast<double>(v) * v;
            }
        }
    }
    if (out_energy) *out_energy = sq;
}

// Lossless 1:1 passthrough of native ModelOpt NVFP4 experts [E, N, K] into ROQ_NVFP4
std::vector<uint8_t> pack_all_nvfp4_experts(const uint8_t* w_u8, const uint8_t* sc_fp8,
                                            const float* amax_arr, float outer_denom,
                                            int E, int N, int K, bool deinterleave_gu) {
    const int blocks_per_row = K / 128;
    const size_t row_hdr = row_scales_padded_bytes(N, Codec::ROQ_NVFP4);
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * sizeof(BlockNVFP4);
    const size_t exp_bytes = row_hdr + static_cast<size_t>(N) * row_bytes;
    std::vector<uint8_t> out(static_cast<size_t>(E) * exp_bytes, 0);

    const size_t q_row_bytes = static_cast<size_t>(K) / 2;
    const size_t s_row_bytes = static_cast<size_t>(K) / 16;
    const int I = N / 2;

    for (int e = 0; e < E; ++e) {
        float outer_sc = amax_arr[e] / outer_denom;
        uint8_t* dst_e = out.data() + static_cast<size_t>(e) * exp_bytes;
        float* dst_rscales = reinterpret_cast<float*>(dst_e);
        uint8_t* dst_body = dst_e + row_hdr;
        const uint8_t* src_q_e = w_u8 + static_cast<size_t>(e) * N * q_row_bytes;
        const uint8_t* src_s_e = sc_fp8 + static_cast<size_t>(e) * N * s_row_bytes;

        for (int dst_r = 0; dst_r < N; ++dst_r) {
            int src_r = deinterleave_gu ? ((dst_r < I) ? (2 * dst_r) : (2 * (dst_r - I) + 1)) : dst_r;
            dst_rscales[dst_r] = outer_sc;
            const uint8_t* sq = src_q_e + static_cast<size_t>(src_r) * q_row_bytes;
            const uint8_t* ss = src_s_e + static_cast<size_t>(src_r) * s_row_bytes;
            BlockNVFP4* db = reinterpret_cast<BlockNVFP4*>(dst_body + static_cast<size_t>(dst_r) * row_bytes);
            for (int b = 0; b < blocks_per_row; ++b) {
                std::memcpy(db[b].q, sq + static_cast<size_t>(b) * 64, 64);
                std::memcpy(db[b].micro_scales, ss + static_cast<size_t>(b) * 8, 8);
            }
        }
    }
    return out;
}

struct Ink2TierRecipe {
    Tier tier;
    std::string suffix;
    Codec attn_codec;
    Codec embed_codec;
    Codec unembed_codec;
    // Layers 0..19 (native NVFP4)
    bool   nv_w13_lossless = false;
    double nv_w13_l3_frac  = 1.0; // when !lossless: fraction of experts using L3 vs L2
    bool   nv_w2_lossless  = false;
    double nv_w2_l3_frac   = 1.0;
    // Layers 20..23 (native MXFP8 high-precision tail layers!)
    Codec  tail_w13_codec  = Codec::ROQ_FP8M;
    Codec  tail_w2_codec   = Codec::ROQ_FP8M;
};

Ink2TierRecipe get_ink2_recipe(const std::string& name) {
    if (name == "max") {
        // ~15.8 GB (~4.85 bpw): 100% lossless native NVFP4 (L0..19) + lossless FP8M (L20..23, attn, embed, head)
        return {Tier::MAX, "max",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                true, 1.0, true, 1.0,
                Codec::ROQ_FP8M, Codec::ROQ_FP8M};
    } else if (name == "pro") {
        // ~13.0 GB (~3.99 bpw): Lossless NVFP4 w13 (protects SiTU!) + ROQ-L3 w2 + L4-NF4 tail + FP8M dense/head
        return {Tier::PRO, "pro",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                true, 1.0, false, 1.0,
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4};
    } else if (name == "turbo") {
        // ~10.2 GB (~3.13 bpw): Asymmetric ROQ-L3 w13 + ROQ-L2 w2 + L4-NF4/L3 tail + FP8M dense/head (~2x smaller than native!)
        return {Tier::PRO, "turbo",
                Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M,
                false, 1.0, false, 0.0,
                Codec::ROQ_L4_NF4, Codec::ROQ_L3};
    } else if (name == "ultra") {
        // ~8.7 GB (~2.67 bpw): Mixed L3(25%)/L2(75%) w13 + ROQ-L2 w2 + L3/L2 tail + L4-NF4 attn/embed + FP8M head (>2.2x smaller!)
        return {Tier::ULTRA, "ultra",
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M,
                false, 0.25, false, 0.0,
                Codec::ROQ_L3, Codec::ROQ_L2};
    } else if (name == "v4-pro") {
        return {Tier::PRO, "v4-pro",
                Codec::ROQ_FT50, Codec::ROQ_FP8M, Codec::ROQ_FT60,
                true, 1.0, false, 1.0,
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4};
    } else if (name == "v4-turbo") {
        return {Tier::PRO, "v4-turbo",
                Codec::ROQ_FT40, Codec::ROQ_L4_NF4, Codec::ROQ_FT50,
                false, 1.0, false, 0.0,
                Codec::ROQ_L4_NF4, Codec::ROQ_L3};
    } else if (name == "v4-ultra") {
        return {Tier::ULTRA, "v4-ultra",
                Codec::ROQ_FT30, Codec::ROQ_L4_NF4, Codec::ROQ_FT40,
                false, 0.25, false, 0.0,
                Codec::ROQ_L3, Codec::ROQ_L2};
    }
    throw std::runtime_error("Unknown Inkling-2 tier: " + name + " (expected ultra, turbo, pro, max, v4-ultra, v4-turbo, or v4-pro)");
}

void add_dense_quant(RoqWriter& writer, const SafeTensorsDir& st, const std::string& st_name,
                     const std::string& roq_name, Codec codec, uint32_t seed,
                     const DeviceCodebooks& cb, int dev) {
    const auto& ti = st.info(st_name);
    int rows = static_cast<int>(ti.shape[0]);
    int cols = static_cast<int>(ti.shape[1]);
    if (codec == Codec::BF16) {
        auto bf = st.read_as_bf16(st_name);
        writer.add_tensor(roq_name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
        return;
    }
    auto fp = st.read_as_fp32(st_name);
    if (is_ft_codec(codec)) {
        // Keep QGRS projections (wq/wg/wr/ws) on 1D-block codec if ws rows are not 16-aligned; use ROQ-FT on all 16-aligned projections!
        if ((rows % 16) == 0 && (cols % 16) == 0 &&
            roq_name.find(".attn.wq") == std::string::npos &&
            roq_name.find(".attn.wg") == std::string::npos &&
            roq_name.find(".attn.wr") == std::string::npos &&
            roq_name.find(".attn.ws") == std::string::npos) {
            uint32_t out_seed = (seed != 0u && (rows & 127) == 0) ? ft_out_seed(seed) : 0u;
            auto q = quantize_matrix_ft_gpu(fp.data(), rows, cols, codec, seed, out_seed, dev);
            uint32_t fl = (seed != 0u ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE) |
                          (out_seed != 0u ? TENSOR_FLAG_FWHT_OUT : TENSOR_FLAG_NONE);
            writer.add_tensor(roq_name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              q.data(), q.size(), seed, fl);
            return;
        }
        codec = Codec::ROQ_FP8M;
    }
    uint32_t eff_seed = (codec == Codec::ROQ_FP8M || codec == Codec::ROQ_NVFP4) ? 0u : seed;
    auto q = (is_qt_codec(codec) || codec == Codec::ROQ_T158)
        ? quantize_matrix_qt_gptq_gpu(fp.data(), nullptr, nullptr, rows, cols, codec, eff_seed, cb, dev)
        : quantize_matrix_gpu(fp.data(), nullptr, rows, cols, codec, eff_seed, cb, dev);
    writer.add_tensor(roq_name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                      q.data(), q.size(), eff_seed,
                      (eff_seed != 0) ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE);
}

// Quantize all E experts on 1 or 2 GPUs in parallel (supports homogeneous Codec or EXPERT_MIXED!)
std::vector<uint8_t> quantize_ink2_experts_multi_gpu(
    const SafeTensorsDir& st, const std::string& w_name, bool is_nvfp4, bool deinterleave_gu,
    int E, int N, int K, const std::vector<Codec>& per_e_codec, uint32_t seed,
    const DeviceCodebooks dev_cb[2], int num_gpus, Codec& out_top_codec) {

    bool all_same = true;
    for (int e = 1; e < E; ++e) {
        if (per_e_codec[e] != per_e_codec[0]) { all_same = false; break; }
    }
    out_top_codec = all_same ? per_e_codec[0] : Codec::EXPERT_MIXED;

    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(st.data_ptr(w_name));
    const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(st.data_ptr(w_name + "_scale"));
    const float* amax_ptr = is_nvfp4 ? reinterpret_cast<const float*>(st.data_ptr(w_name + "_amax")) : nullptr;
    float denom = is_nvfp4 ? *reinterpret_cast<const float*>(st.data_ptr(w_name + "_outer_scale_denominator")) : 1.0f;

    std::vector<std::vector<uint8_t>> per_e(E);
    auto worker = [&](int gpu_id) {
        int e0 = (E * gpu_id) / num_gpus;
        int e1 = (E * (gpu_id + 1)) / num_gpus;
        std::vector<float> buf(static_cast<size_t>(N) * K);
        const size_t q_stride = is_nvfp4 ? (static_cast<size_t>(N) * K / 2) : (static_cast<size_t>(N) * K);
        const size_t s_stride = is_nvfp4 ? (static_cast<size_t>(N) * K / 16) : (static_cast<size_t>(N) * K / 32);

        for (int e = e0; e < e1; ++e) {
            if (is_nvfp4) {
                dequant_nvfp4_expert_to_fp32(w_ptr + e * q_stride, s_ptr + e * s_stride,
                                             amax_ptr[e] / denom, N, K, deinterleave_gu, buf.data());
            } else {
                dequant_mxfp8_expert_to_fp32(w_ptr + e * q_stride, s_ptr + e * s_stride,
                                             N, K, deinterleave_gu, buf.data());
            }
            Codec c = per_e_codec[e];
            uint32_t eseed = (c == Codec::ROQ_FP8M || c == Codec::ROQ_NVFP4 || c == Codec::BF16) ? 0u : seed;
            if (is_ft_codec(c)) {
                uint32_t os = (eseed != 0u && (N & 127) == 0) ? ft_out_seed(eseed) : 0u;
                per_e[e] = quantize_matrix_ft_gpu(buf.data(), N, K, c, eseed, os, gpu_id);
            } else {
                per_e[e] = (is_qt_codec(c) || c == Codec::ROQ_T158)
                    ? quantize_matrix_qt_gptq_gpu(buf.data(), nullptr, nullptr, N, K, c, eseed, dev_cb[gpu_id], gpu_id)
                    : quantize_matrix_gpu(buf.data(), nullptr, N, K, c, eseed, dev_cb[gpu_id], gpu_id);
            }
        }
    };

    if (num_gpus >= 2) {
        std::thread t0(worker, 0), t1(worker, 1);
        t0.join(); t1.join();
    } else {
        worker(0);
    }

    if (all_same) {
        size_t eb = per_e[0].size();
        std::vector<uint8_t> flat(static_cast<size_t>(E) * eb);
        for (int e = 0; e < E; ++e) std::memcpy(flat.data() + static_cast<size_t>(e) * eb, per_e[e].data(), eb);
        return flat;
    }

    // EXPERT_MIXED container
    size_t hdr = align_up(16 + static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
    size_t body = 0;
    for (int e = 0; e < E; ++e) body += align_up(per_e[e].size(), 128);
    std::vector<uint8_t> mixed(hdr + body, 0);
    uint32_t meta[4] = {static_cast<uint32_t>(E), static_cast<uint32_t>(N), static_cast<uint32_t>(K), 0u};
    std::memcpy(mixed.data(), meta, 16);
    ExpertSlice* slices = reinterpret_cast<ExpertSlice*>(mixed.data() + 16);
    uint64_t cur = hdr;
    for (int e = 0; e < E; ++e) {
        Codec c = per_e_codec[e];
        slices[e].codec = static_cast<uint32_t>(c);
        slices[e].hadamard_seed = (c == Codec::ROQ_FP8M || c == Codec::ROQ_NVFP4) ? 0u : seed;
        slices[e].rel_offset = cur;
        slices[e].bytes = per_e[e].size();
        std::memcpy(mixed.data() + cur, per_e[e].data(), per_e[e].size());
        cur += align_up(per_e[e].size(), 128);
    }
    return mixed;
}

} // namespace

int run_inkling2_quantize(const std::string& input_dir, const std::string& output_dir,
                          const std::string& tiers_arg, int num_gpus,
                          const std::string& sens_path,
                          double budget_gb) {
    fs::create_directories(output_dir);
    std::string cfg_path = input_dir + "/config.json";
    Inkling2Config cfg = Inkling2Config::from_config_json(cfg_path);

    std::ifstream cfs(cfg_path);
    std::ostringstream css;
    css << cfs.rdbuf();
    std::string raw_cfg_json = css.str();

    std::printf("================================================================\n");
    std::printf("ROQ Inkling-2-Mini Quantizer (AMD RDNA 4 gfx1201, %d GPUs)\n", num_gpus);
    std::printf("  Source : %s\n", input_dir.c_str());
    std::printf("  Model  : 24L (48 visits), H=%d, 128E top-8 MoE (I=%d), 1M ctx\n",
                cfg.hidden_size, cfg.intermediate_size);
    std::printf("  Tiers  : %s\n", tiers_arg.c_str());
    std::printf("================================================================\n");

    SafeTensorsDir st(input_dir);
    CodebookBundle host_cb = build_universal_codebooks();
    DeviceCodebooks dev_cb[2];
    for (int g = 0; g < num_gpus; ++g) dev_cb[g].upload(host_cb, g);

    std::vector<std::string> tiers;
    if (tiers_arg == "all") {
        tiers = {"max", "pro", "turbo", "ultra"};
    } else {
        std::stringstream ss(tiers_arg);
        std::string t;
        while (std::getline(ss, t, ',')) {
            if (!t.empty()) tiers.push_back(t);
        }
    }

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int E = cfg.n_routed_experts;
    const int L = cfg.num_hidden_layers;

    // Universal exact-zero dead-neuron audit across all 24 Inkling-2 MoE layers (NVFP4 & MXFP8)!
    {
        int64_t tot_neurons = static_cast<int64_t>(L) * E * I;
        std::vector<int64_t> dead_per_l(L, 0);
        int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
        std::vector<std::thread> dpool;
        for (int t = 0; t < nth; ++t) {
            dpool.emplace_back([&, t]() {
                for (int l = t; l < L; l += nth) {
                    std::string lp = "layers." + std::to_string(l);
                    std::string w13_st = lp + ".mlp.experts.w13_weight";
                    std::string w2_st  = lp + ".mlp.experts.w2_weight";
                    bool is_nvfp4 = st.has_tensor(w13_st + "_amax");
                    const uint8_t* w13 = reinterpret_cast<const uint8_t*>(st.data_ptr(w13_st));
                    const uint8_t* w2  = reinterpret_cast<const uint8_t*>(st.data_ptr(w2_st));
                    int64_t ldead = 0;
                    if (is_nvfp4) {
                        size_t q13_r = H / 2, q2_r = I / 2;
                        for (int e = 0; e < E; ++e) {
                            const uint8_t* e13 = w13 + static_cast<size_t>(e) * (2 * I) * q13_r;
                            const uint8_t* e2  = w2  + static_cast<size_t>(e) * H * q2_r;
                            std::vector<uint8_t> d2_live(I, 0);
                            for (int h = 0; h < H; ++h) {
                                const uint8_t* r2 = e2 + static_cast<size_t>(h) * q2_r;
                                for (size_t b = 0; b < q2_r; ++b) {
                                    if (r2[b] & 0x07u) d2_live[b * 2 + 0] = 1;
                                    if (r2[b] & 0x70u) d2_live[b * 2 + 1] = 1;
                                }
                            }
                            for (int j = 0; j < I; ++j) {
                                if (!d2_live[j]) { ++ldead; continue; }
                                const uint8_t* gr = e13 + static_cast<size_t>(2 * j) * q13_r;
                                const uint8_t* ur = e13 + static_cast<size_t>(2 * j + 1) * q13_r;
                                bool g_nz = false, u_nz = false;
                                for (size_t b = 0; b < q13_r; ++b) {
                                    if (gr[b] & 0x77u) g_nz = true;
                                    if (ur[b] & 0x77u) u_nz = true;
                                    if (g_nz && u_nz) break;
                                }
                                if (!g_nz || !u_nz) ++ldead;
                            }
                        }
                    } else {
                        for (int e = 0; e < E; ++e) {
                            const uint8_t* e13 = w13 + static_cast<size_t>(e) * (2 * I) * H;
                            const uint8_t* e2  = w2  + static_cast<size_t>(e) * H * I;
                            std::vector<uint8_t> d2_live(I, 0);
                            for (int h = 0; h < H; ++h) {
                                const uint8_t* r2 = e2 + static_cast<size_t>(h) * I;
                                for (int j = 0; j < I; ++j) if (r2[j] & 0x7Fu) d2_live[j] = 1;
                            }
                            for (int j = 0; j < I; ++j) {
                                if (!d2_live[j]) { ++ldead; continue; }
                                const uint8_t* gr = e13 + static_cast<size_t>(2 * j) * H;
                                const uint8_t* ur = e13 + static_cast<size_t>(2 * j + 1) * H;
                                bool g_nz = false, u_nz = false;
                                for (int h = 0; h < H; ++h) {
                                    if (gr[h] & 0x7Fu) g_nz = true;
                                    if (ur[h] & 0x7Fu) u_nz = true;
                                    if (g_nz && u_nz) break;
                                }
                                if (!g_nz || !u_nz) ++ldead;
                            }
                        }
                    }
                    dead_per_l[l] = ldead;
                }
            });
        }
        for (auto& th : dpool) th.join();
        int64_t tot_dead = 0;
        for (auto d : dead_per_l) tot_dead += d;
        std::printf("[Dead-Neuron Audit] Inkling-2 MoE (%dL x %dE x %dI): %lld / %lld exact-zero dead neurons (%.3f%%)\n",
                    L, E, I, static_cast<long long>(tot_dead), static_cast<long long>(tot_neurons),
                    100.0 * static_cast<double>(tot_dead) / std::max<int64_t>(tot_neurons, 1));
    }

    for (const auto& tname : tiers) {
        auto t0 = std::chrono::steady_clock::now();
        Ink2TierRecipe rec = get_ink2_recipe(tname);
        std::string out_path = output_dir + "/inkling2-mini-" + rec.suffix + ".roq";
        std::printf("\n[Inkling2] Building tier '%s' -> %s\n", tname.c_str(), out_path.c_str());
        std::fflush(stdout);

        // ROQ v3: Optional per-layer MCKP bit allocation from `roq-calib --sensitivity` JSON!
        struct Ink2LayerMckp {
            Codec attn_in;
            Codec attn_o;
            bool  override_w13 = false;
            Codec moe_w13 = Codec::ROQ_NVFP4;
            bool  override_w2 = false;
            Codec moe_w2 = Codec::ROQ_NVFP4;
        };
        std::vector<Ink2LayerMckp> layer_mckp(L, {rec.attn_codec, rec.attn_codec, false, Codec::ROQ_NVFP4, false, Codec::ROQ_NVFP4});
        bool any_qt_used = false;
        if (!sens_path.empty()) {
            std::ifstream sifs(sens_path);
            if (!sifs) throw std::runtime_error("Cannot open --sens JSON: " + sens_path);
            std::ostringstream sss; sss << sifs.rdbuf();
            Json sroot;
            if (Json::try_parse(sss.str(), sroot) && sroot.contains("components")) {
                std::vector<Codec> attn_lad = (rec.tier == Tier::ULTRA)
                    ? std::vector<Codec>{Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M}
                    : std::vector<Codec>{Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
                std::vector<Codec> moe_lad = (rec.tier == Tier::ULTRA)
                    ? std::vector<Codec>{Codec::ROQ_QT175, Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_NVFP4}
                    : ((rec.suffix == "turbo")
                        ? std::vector<Codec>{Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_NVFP4}
                        : std::vector<Codec>{Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_NVFP4, Codec::ROQ_FP8M});
                std::vector<ComponentMckpSpec> mspecs;
                for (const auto& it : sroot.get("components").as_array()) {
                    int l = static_cast<int>(it.get("layer").as_int(0));
                    std::string cn = it.get("comp").as_string();
                    int64_t r = it.get("rows").as_int(H), c = it.get("cols").as_int(H);
                    double dkl = it.get("delta_kl").as_double(1e-4);
                    if (l < 0 || l >= L) continue;
                    ComponentMckpSpec sp;
                    sp.name = "L" + std::to_string(l) + "." + cn;
                    sp.layer = l; sp.rows = r; sp.cols = c; sp.sensitivity_qt20 = dkl;
                    sp.allowed_codecs = (cn == "attn_in" || cn == "attn_o") ? attn_lad : moe_lad;
                    mspecs.push_back(std::move(sp));
                }
                if (!mspecs.empty()) {
                    double def_gb = (rec.suffix == "max") ? 17.0 : (rec.suffix == "pro") ? 14.0 : (rec.suffix == "turbo") ? 10.5 : 8.5;
                    double target_gb = (budget_gb > 0.0) ? budget_gb : def_gb;
                    uint64_t fixed_bytes = matrix_payload_bytes(cfg.vocab_size, H, rec.embed_codec) +
                                           matrix_payload_bytes(cfg.vocab_size, H, rec.unembed_codec) +
                                           80ULL * 1024 * 1024;
                    uint64_t bbytes = (static_cast<uint64_t>(target_gb * 1e9) > fixed_bytes)
                                          ? (static_cast<uint64_t>(target_gb * 1e9) - fixed_bytes) : (5ULL * 1024 * 1024 * 1024);
                    auto mres = solve_mckp_bit_allocation(mspecs, bbytes);
                    for (const auto& sp : mspecs) {
                        if (is_qt_codec(sp.chosen_codec)) any_qt_used = true;
                        if (sp.name.find(".attn_in") != std::string::npos) layer_mckp[sp.layer].attn_in = sp.chosen_codec;
                        else if (sp.name.find(".attn_o") != std::string::npos) layer_mckp[sp.layer].attn_o = sp.chosen_codec;
                        else if (sp.name.find(".moe_w13") != std::string::npos) { layer_mckp[sp.layer].override_w13 = true; layer_mckp[sp.layer].moe_w13 = sp.chosen_codec; }
                        else if (sp.name.find(".moe_w2") != std::string::npos)  { layer_mckp[sp.layer].override_w2 = true;  layer_mckp[sp.layer].moe_w2 = sp.chosen_codec; }
                    }
                    std::printf("  [Inkling2-MCKP] Total body: %.2f GB (avg %.2f bpw, pred KL=%.4f)\n",
                                mres.total_bytes / 1e9, mres.avg_bpw, mres.predicted_total_kl);
                }
            }
        }
        for (int g = 0; g < num_gpus; ++g) dev_cb[g].use_qt_v2 = any_qt_used;

        uint32_t flags = ROQ_FLAG_HAS_CODEBOOKS | (any_qt_used ? ROQ_FLAG_QT_V2 : 0u);
        RoqWriter writer(out_path, rec.tier, flags);
        std::string meta = "{\"arch\":\"inkling2\",\"model_name\":\"Inkling-2-Mini\",\"tier\":\"" +
                           rec.suffix + "\",\"config\":" + raw_cfg_json + "}";
        writer.set_metadata_json(meta);
        writer.set_codebooks(host_cb);

        // 1. Embeddings (NO FWHT seed so O(1) embed lookup works directly!), norms, output head
        add_dense_quant(writer, st, "model.llm.embed.weight", "model.llm.embed.weight", rec.embed_codec, 0u, dev_cb[0], 0);
        {
            auto en = st.read_as_fp32("model.llm.embed_norm.weight");
            writer.add_tensor("model.llm.embed_norm.weight", Codec::FP32, {static_cast<uint64_t>(H)}, en.data(), en.size() * 4);
            auto orq = st.read_as_fp32("model.llm.attn_res.output_query");
            writer.add_tensor("model.llm.attn_res.output_query", Codec::FP32, {static_cast<uint64_t>(H)}, orq.data(), orq.size() * 4);
            auto on = st.read_as_fp32("model.llm.norm.weight");
            writer.add_tensor("model.llm.norm.weight", Codec::FP32, {static_cast<uint64_t>(H)}, on.data(), on.size() * 4);

            // Pack 48 cross-pass loop message queries
            auto cp_q = st.read_as_fp32("model.llm.middle_cycle_cross_pass_queries");
            auto cp_kv = st.read_as_fp32("model.llm.middle_cycle_cross_pass_kv_queries");
            std::vector<float> all_lq(48ULL * H, 0.0f);
            for (int ci = 0; ci < 12; ++ci) {
                std::memcpy(all_lq.data() + (ci * 4 + 0) * H, cp_q.data()  + (ci * 2 + 0) * H, H * sizeof(float));
                std::memcpy(all_lq.data() + (ci * 4 + 1) * H, cp_kv.data() + (ci * 2 + 0) * H, H * sizeof(float));
                std::memcpy(all_lq.data() + (ci * 4 + 2) * H, cp_kv.data() + (ci * 2 + 1) * H, H * sizeof(float));
                std::memcpy(all_lq.data() + (ci * 4 + 3) * H, cp_q.data()  + (ci * 2 + 1) * H, H * sizeof(float));
            }
            writer.add_tensor("model.llm.all_loop_msg_queries", Codec::FP32, {48ULL, static_cast<uint64_t>(H)}, all_lq.data(), all_lq.size() * 4);
        }
        // Unembed (only need first unpadded_vocab_size rows, or store full and slice at load)
        add_dense_quant(writer, st, "model.llm.unembed.weight", "model.llm.unembed.weight", rec.unembed_codec, 0x524F5101u, dev_cb[0], 0);

        // 2. Loop controllers (core layers 6..17, exact FP16 — only 56 MB total!)
        const char* role_names[4] = {"attn", "k", "v", "mlp"};
        for (int ci = 0; ci < 12; ++ci) {
            int l = cfg.core_start + ci;
            for (int ri = 0; ri < 4; ++ri) {
                std::string pfx = "model.llm.layers." + std::to_string(l) + ".controllers." + role_names[ri];
                auto write_f16 = [&](const std::string& nm) {
                    const auto& ti = st.info(nm);
                    auto f = st.read_as_fp32(nm);
                    std::vector<uint16_t> h(f.size());
                    for (size_t i = 0; i < f.size(); ++i) h[i] = host_f32_to_f16(f[i]);
                    std::vector<uint64_t> sh(ti.shape.begin(), ti.shape.end());
                    writer.add_tensor(nm, Codec::FP16, sh, h.data(), h.size() * 2);
                };
                write_f16(pfx + ".down_weight");
                write_f16(pfx + ".forget_weight");
                write_f16(pfx + ".gain_weight");
            }
        }

        // 3. All 24 physical layers
        for (int l = 0; l < L; ++l) {
            const bool is_glob = cfg.is_global_layer[l];
            std::string lp = "model.llm.layers." + std::to_string(l);
            uint32_t seed_base = 0x494E4B00u ^ (static_cast<uint32_t>(l + 1) * 0x9E3779B9u);

            if (l >= 1) {
                auto arq = st.read_as_fp32("model.llm.attn_res.attn_queries." + std::to_string(l - 1));
                writer.add_tensor(lp + ".attn_res_q", Codec::FP32, {static_cast<uint64_t>(arq.size())}, arq.data(), arq.size() * 4);
            }
            {
                auto mrq = st.read_as_fp32("model.llm.attn_res.mlp_queries." + std::to_string(l));
                writer.add_tensor(lp + ".mlp_res_q", Codec::FP32, {static_cast<uint64_t>(H)}, mrq.data(), mrq.size() * 4);
                std::vector<float> qkn;
                if (is_glob) {
                    auto qn = st.read_as_fp32(lp + ".q_input_norm.weight");
                    auto kn = st.read_as_fp32(lp + ".k_input_norm.weight");
                    auto vn = st.read_as_fp32(lp + ".v_input_norm.weight");
                    qkn.insert(qkn.end(), qn.begin(), qn.end());
                    qkn.insert(qkn.end(), kn.begin(), kn.end());
                    qkn.insert(qkn.end(), vn.begin(), vn.end());
                } else {
                    qkn = st.read_as_fp32(lp + ".attn_norm.weight");
                }
                writer.add_tensor(lp + ".qkv_norms", Codec::FP32, {static_cast<uint64_t>(qkn.size())}, qkn.data(), qkn.size() * 4);
                auto mn = st.read_as_fp32(lp + ".mlp_norm.weight");
                writer.add_tensor(lp + ".mlp_norm", Codec::FP32, {static_cast<uint64_t>(H)}, mn.data(), mn.size() * 4);
            }

            // Attention projections (all 4 QGRS parts use same seed_base so they stitch cleanly!)
            const auto& lm = layer_mckp[l];
            add_dense_quant(writer, st, lp + ".attn.wq_du.weight", lp + ".attn.wq", lm.attn_in, seed_base + 1, dev_cb[0], 0);
            add_dense_quant(writer, st, lp + ".attn.gate_attn.weight", lp + ".attn.wg", lm.attn_in, seed_base + 1, dev_cb[0], 0);
            add_dense_quant(writer, st, lp + ".attn.wr_du.weight", lp + ".attn.wr", lm.attn_in, seed_base + 1, dev_cb[0], 0);
            add_dense_quant(writer, st, lp + ".attn.attn_sink_proj.weight", lp + ".attn.ws", lm.attn_in, seed_base + 1, dev_cb[0], 0);
            add_dense_quant(writer, st, lp + ".attn.wk_dv.weight", lp + ".attn.wk", lm.attn_in, seed_base + 2, dev_cb[0], 0);
            add_dense_quant(writer, st, lp + ".attn.wv_dv.weight", lp + ".attn.wv", lm.attn_in, seed_base + 3, dev_cb[0], 0);
            add_dense_quant(writer, st, lp + ".attn.wo_ud.weight", lp + ".attn.wo", lm.attn_o, seed_base + 4, dev_cb[0], 0);

            // Short convs + dynamic conv proj + clip + rel_bias + router
            {
                std::vector<float> k_sc(cfg.kv_dim() * 4), v_sc(cfg.kv_dim() * 4);
                if (is_glob) {
                    auto ksw = st.read_as_fp32(lp + ".attn.k_sconv.static_w");
                    auto vsw = st.read_as_fp32(lp + ".attn.v_sconv.static_w");
                    int kvd = cfg.kv_dim();
                    for (int c = 0; c < kvd; ++c) {
                        for (int t = 0; t < 4; ++t) {
                            k_sc[c * 4 + t] = ksw[(3 - t) * kvd + c];
                            v_sc[c * 4 + t] = vsw[(3 - t) * kvd + c];
                        }
                    }
                    auto kp = st.read_as_fp32(lp + ".attn.k_sconv.weight_proj");
                    auto vp = st.read_as_fp32(lp + ".attn.v_sconv.weight_proj");
                    std::vector<uint16_t> kh(kp.size()), vh(vp.size());
                    for (size_t i = 0; i < kp.size(); ++i) kh[i] = host_f32_to_f16(kp[i]);
                    for (size_t i = 0; i < vp.size(); ++i) vh[i] = host_f32_to_f16(vp[i]);
                    writer.add_tensor(lp + ".attn.k_conv_proj", Codec::FP16, {static_cast<uint64_t>(cfg.dyn_conv_dim()), static_cast<uint64_t>(H)}, kh.data(), kh.size() * 2);
                    writer.add_tensor(lp + ".attn.v_conv_proj", Codec::FP16, {static_cast<uint64_t>(cfg.dyn_conv_dim()), static_cast<uint64_t>(H)}, vh.data(), vh.size() * 2);
                } else {
                    k_sc = st.read_as_fp32(lp + ".attn.k_sconv.weight");
                    v_sc = st.read_as_fp32(lp + ".attn.v_sconv.weight");
                }
                writer.add_tensor(lp + ".attn.k_sconv", Codec::FP32, {static_cast<uint64_t>(cfg.kv_dim()), 4ULL}, k_sc.data(), k_sc.size() * 4);
                writer.add_tensor(lp + ".attn.v_sconv", Codec::FP32, {static_cast<uint64_t>(cfg.kv_dim()), 4ULL}, v_sc.data(), v_sc.size() * 4);
                auto asc = st.read_as_fp32(lp + ".attn_sconv.weight");
                auto msc = st.read_as_fp32(lp + ".mlp_sconv.weight");
                writer.add_tensor(lp + ".attn_sconv", Codec::FP32, {static_cast<uint64_t>(H), 4ULL}, asc.data(), asc.size() * 4);
                writer.add_tensor(lp + ".mlp_sconv", Codec::FP32, {static_cast<uint64_t>(H), 4ULL}, msc.data(), msc.size() * 4);

                auto qc = st.read_as_fp32(lp + ".attn.q_l2_clip.scale");
                auto rc = st.read_as_fp32(lp + ".attn.rel_l2_clip.scale");
                auto rr = st.read_as_fp32(lp + ".attn.rel_logits_proj.proj");
                std::vector<uint16_t> rb(static_cast<size_t>(cfg.rel_extent) * cfg.d_rel);
                for (int dlt = 0; dlt < cfg.rel_extent; ++dlt) {
                    for (int d = 0; d < cfg.d_rel; ++d) {
                        rb[dlt * cfg.d_rel + d] = host_f32_to_f16(rr[d * cfg.rel_extent + dlt]);
                    }
                }
                writer.add_tensor(lp + ".attn.q_clip", Codec::FP32, {static_cast<uint64_t>(qc.size())}, qc.data(), qc.size() * 4);
                writer.add_tensor(lp + ".attn.rel_clip", Codec::FP32, {static_cast<uint64_t>(rc.size())}, rc.data(), rc.size() * 4);
                writer.add_tensor(lp + ".attn.rel_bias", Codec::FP16, {static_cast<uint64_t>(cfg.rel_extent), static_cast<uint64_t>(cfg.d_rel)}, rb.data(), rb.size() * 2);

                auto rw = st.read_as_bf16(lp + ".mlp.gate.weight");
                auto rbias = st.read_as_fp32(lp + ".mlp.gate.bias");
                writer.add_tensor(lp + ".mlp.router_w", Codec::BF16, {static_cast<uint64_t>(E), static_cast<uint64_t>(H)}, rw.data(), rw.size() * 2);
                writer.add_tensor(lp + ".mlp.router_b", Codec::FP32, {static_cast<uint64_t>(E)}, rbias.data(), rbias.size() * 4);
            }

            // MoE Experts (w13 & w2)
            std::string w13_st = lp + ".mlp.experts.w13_weight";
            std::string w2_st  = lp + ".mlp.experts.w2_weight";
            bool is_nvfp4 = st.has_tensor(w13_st + "_amax");

            // w13 (exact lossless NVFP4 passthrough whenever chosen by recipe OR MCKP on native NVFP4 layers!)
            bool use_lossless_w13 = is_nvfp4 && (lm.override_w13 ? (lm.moe_w13 == Codec::ROQ_NVFP4) : rec.nv_w13_lossless);
            if (use_lossless_w13) {
                auto p13 = pack_all_nvfp4_experts(
                    reinterpret_cast<const uint8_t*>(st.data_ptr(w13_st)),
                    reinterpret_cast<const uint8_t*>(st.data_ptr(w13_st + "_scale")),
                    reinterpret_cast<const float*>(st.data_ptr(w13_st + "_amax")),
                    *reinterpret_cast<const float*>(st.data_ptr(w13_st + "_outer_scale_denominator")),
                    E, 2 * I, H, true);
                writer.add_tensor(lp + ".mlp.experts.w13", Codec::ROQ_NVFP4,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(2 * I), static_cast<uint64_t>(H)},
                                  p13.data(), p13.size(), 0u, TENSOR_FLAG_NONE);
            } else {
                std::vector<Codec> codecs(E, lm.override_w13 ? lm.moe_w13 : (is_nvfp4 ? Codec::ROQ_L3 : rec.tail_w13_codec));
                if (!lm.override_w13 && is_nvfp4) {
                    if (rec.nv_w13_l3_frac <= 0.0) {
                        std::fill(codecs.begin(), codecs.end(), Codec::ROQ_L2);
                    } else if (rec.nv_w13_l3_frac < 1.0) {
                        // Rank experts by Frobenius energy (amax) and assign top fraction to L3!
                        const float* amax = reinterpret_cast<const float*>(st.data_ptr(w13_st + "_amax"));
                        std::vector<int> order(E);
                        std::iota(order.begin(), order.end(), 0);
                        std::sort(order.begin(), order.end(), [&](int a, int b) { return amax[a] > amax[b]; });
                        int n_l3 = static_cast<int>(std::round(E * rec.nv_w13_l3_frac));
                        std::fill(codecs.begin(), codecs.end(), Codec::ROQ_L2);
                        for (int k = 0; k < n_l3; ++k) codecs[order[k]] = Codec::ROQ_L3;
                    }
                }
                Codec top_c = Codec::ROQ_L3;
                uint32_t s13 = seed_base + 11;
                auto q13 = quantize_ink2_experts_multi_gpu(st, w13_st, is_nvfp4, true, E, 2 * I, H, codecs, s13, dev_cb, num_gpus, top_c);
                uint32_t eff_s13 = (top_c == Codec::ROQ_FP8M || top_c == Codec::ROQ_NVFP4) ? 0u : s13;
                writer.add_tensor(lp + ".mlp.experts.w13", top_c,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(2 * I), static_cast<uint64_t>(H)},
                                  q13.data(), q13.size(), eff_s13, eff_s13 ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE);
            }

            // w2 (exact lossless NVFP4 passthrough whenever chosen by recipe OR MCKP on native NVFP4 layers!)
            bool use_lossless_w2 = is_nvfp4 && (lm.override_w2 ? (lm.moe_w2 == Codec::ROQ_NVFP4) : rec.nv_w2_lossless);
            if (use_lossless_w2) {
                auto p2 = pack_all_nvfp4_experts(
                    reinterpret_cast<const uint8_t*>(st.data_ptr(w2_st)),
                    reinterpret_cast<const uint8_t*>(st.data_ptr(w2_st + "_scale")),
                    reinterpret_cast<const float*>(st.data_ptr(w2_st + "_amax")),
                    *reinterpret_cast<const float*>(st.data_ptr(w2_st + "_outer_scale_denominator")),
                    E, H, I, false);
                writer.add_tensor(lp + ".mlp.experts.w2", Codec::ROQ_NVFP4,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(H), static_cast<uint64_t>(I)},
                                  p2.data(), p2.size(), 0u, TENSOR_FLAG_NONE);
            } else {
                std::vector<Codec> codecs(E, lm.override_w2 ? lm.moe_w2
                                                            : (is_nvfp4 ? (rec.nv_w2_l3_frac >= 0.5 ? Codec::ROQ_L3 : Codec::ROQ_L2)
                                                                        : rec.tail_w2_codec));
                Codec top_c = Codec::ROQ_L3;
                uint32_t s2 = seed_base + 17;
                auto q2 = quantize_ink2_experts_multi_gpu(st, w2_st, is_nvfp4, false, E, H, I, codecs, s2, dev_cb, num_gpus, top_c);
                uint32_t eff_s2 = (top_c == Codec::ROQ_FP8M || top_c == Codec::ROQ_NVFP4) ? 0u : s2;
                writer.add_tensor(lp + ".mlp.experts.w2", top_c,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(H), static_cast<uint64_t>(I)},
                                  q2.data(), q2.size(), eff_s2, eff_s2 ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE);
            }

            if ((l + 1) % 6 == 0 || l == L - 1) {
                std::printf("  [%s] Layer %2d / %d quantized\n", rec.suffix.c_str(), l + 1, L);
                std::fflush(stdout);
            }
        }

        writer.finalize();
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double gb = static_cast<double>(fs::file_size(out_path)) / 1e9;
        double bpw = (static_cast<double>(fs::file_size(out_path)) * 8.0) / 26.06e9;
        std::printf("  [DONE] %s: %.2f GB (%.2f bpw avg) in %.1fs\n", out_path.c_str(), gb, bpw, elapsed);
    }

    for (int g = 0; g < num_gpus; ++g) dev_cb[g].free(g);
    return 0;
}

} // namespace roq
