// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/hy_v4_flash_config.h"
#include "roq/hy_v4_flash_runtime.h"
#include "roq/json.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace roq {

namespace {

inline float q_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float q_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 5.877471754111438e-39f;
    if (u == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint8_t q_f32_to_ue8m0_ceil(float amax_scaled) {
    if (amax_scaled <= 5.877471754111438e-39f) return 0;
    uint32_t bits;
    std::memcpy(&bits, &amax_scaled, 4);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

inline uint8_t q_f32_to_fp8_e4m3(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = std::fabs(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.015625f) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return sign | 0x08u;
        return sign | static_cast<uint8_t>(m);
    }
    uint32_t abits;
    std::memcpy(&abits, &ax, 4);
    int exp = static_cast<int>((abits >> 23) & 0xFFu) - 120;
    uint32_t rem = abits & 0x7FFFFFu;
    uint32_t mant = rem >> 20;
    uint32_t tail = rem & 0xFFFFFu;
    if (tail > 0x80000u || (tail == 0x80000u && (mant & 1u))) {
        ++mant;
        if (mant == 8u) { mant = 0; ++exp; }
    }
    if (exp >= 15 && mant >= 7u) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((exp << 3) | mant);
}

inline uint8_t q_f32_to_fp4_e2m1(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = std::fabs(v);
    uint8_t code;
    if (a <= 0.25f)      code = 0u;
    else if (a < 0.75f)  code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f)  code = 3u;
    else if (a <= 2.50f) code = 4u;
    else if (a < 3.50f)  code = 5u;
    else if (a <= 5.00f) code = 6u;
    else                 code = 7u;
    return s | code;
}

struct Hy4TierRecipe {
    Tier        tier;
    std::string suffix;
    Codec       embed_codec;
    Codec       head_codec;
    Codec       attn_codec;
    Codec       dense_mlp_codec;
    Codec       shared_codec;
    Codec       engram_proj_codec;
    Codec       expert_codec;
    Codec       edge_expert_codec; // layers 1, 2, 40, 41
    bool        compress_engram_fp4 = true;
};

Hy4TierRecipe get_hy4_recipe(const std::string& name) {
    if (name == "v4-ultra" || name == "ultra") {
        // ~35 GB pure VRAM across 2x R9700 + 33.7 GB mmap FP4 Engram = ~69 GB (-84% vs 440.5 GB BF16!)
        return {Tier::ULTRA, "v4-ultra", Codec::BF16, Codec::ROQ_FT50, Codec::ROQ_FT30,
                Codec::ROQ_FT30, Codec::ROQ_FT30, Codec::ROQ_FT30, Codec::ROQ_FT15, Codec::ROQ_FT175, true};
    } else if (name == "v4-turbo" || name == "turbo") {
        // ~45 GB pure VRAM across 2x R9700 (19 GB free for 1M KV!) + 33.7 GB mmap FP4 Engram = ~79 GB (-82% vs 440.5 GB!)
        return {Tier::PRO, "v4-turbo", Codec::BF16, Codec::ROQ_FT60, Codec::ROQ_FT40,
                Codec::ROQ_FT40, Codec::ROQ_FT40, Codec::ROQ_FT40, Codec::ROQ_FT20, Codec::ROQ_FT25, true};
    } else if (name == "v4-pro" || name == "pro") {
        // ~54 GB pure VRAM across 2x R9700 + 66.0 GB lossless QAT-exact FP8 Engram = ~120 GB (-73% vs 440.5 GB!)
        return {Tier::MAX, "v4-pro", Codec::BF16, Codec::ROQ_FT60, Codec::ROQ_FT50,
                Codec::ROQ_FT50, Codec::ROQ_FT50, Codec::ROQ_FT40, Codec::ROQ_FT25, Codec::ROQ_FT30, false};
    }
    throw std::runtime_error("Unknown Hy4.1 tier: " + name + " (expected v4-ultra, v4-turbo, or v4-pro)");
}

// Exact bitwise BF16 dead-neuron audit across all 41 MoE layers x 512 experts x 1536 neurons = 32,243,712 neurons
void audit_hy4_dead_neurons(const SafeTensorsDir& st, const HyV4FlashConfig& cfg) {
    const int L = cfg.num_hidden_layers;
    const int E = cfg.n_routed_experts;
    const int H_lat = cfg.moe_hidden_size;
    const int I = cfg.moe_intermediate_size;
    std::vector<int64_t> dead_per_l(L, 0);

    int nth = std::min(32, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::atomic<int> next_l{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < nth; ++t) {
        pool.emplace_back([&]() {
            std::vector<uint8_t> d_live(I);
            while (true) {
                int l = next_l.fetch_add(1);
                if (l >= L) break;
                if (!cfg.is_moe(l)) continue;
                std::string lp = "model.layers." + std::to_string(l) + ".mlp.experts.";
                const uint16_t* gu_all = static_cast<const uint16_t*>(st.data_ptr(lp + "gate_up_proj"));
                const uint16_t* dn_all = static_cast<const uint16_t*>(st.data_ptr(lp + "down_proj"));
                int64_t ldead = 0;
                for (int e = 0; e < E; ++e) {
                    const uint16_t* gu = gu_all + static_cast<size_t>(e) * (2 * I) * H_lat;
                    const uint16_t* dn = dn_all + static_cast<size_t>(e) * H_lat * I;
                    std::fill(d_live.begin(), d_live.end(), 0);
                    for (int h = 0; h < H_lat; ++h) {
                        const uint16_t* row = dn + static_cast<size_t>(h) * I;
                        for (int j = 0; j < I; ++j) {
                            if ((row[j] & 0x7FFFu) != 0) d_live[j] = 1;
                        }
                    }
                    for (int j = 0; j < I; ++j) {
                        if (!d_live[j]) { ++ldead; continue; }
                        const uint16_t* rg = gu + static_cast<size_t>(j) * H_lat;
                        const uint16_t* ru = gu + static_cast<size_t>(I + j) * H_lat;
                        bool nzg = false, nzu = false;
                        for (int k = 0; k < H_lat; ++k) if ((rg[k] & 0x7FFFu) != 0) { nzg = true; break; }
                        if (nzg) {
                            for (int k = 0; k < H_lat; ++k) if ((ru[k] & 0x7FFFu) != 0) { nzu = true; break; }
                        }
                        if (!nzg || !nzu) ++ldead;
                    }
                }
                dead_per_l[l] = ldead;
            }
        });
    }
    for (auto& th : pool) th.join();

    int moe_l = 0;
    int64_t total_dead = 0;
    for (int l = 0; l < L; ++l) {
        if (cfg.is_moe(l)) { ++moe_l; total_dead += dead_per_l[l]; }
    }
    int64_t total_n = static_cast<int64_t>(moe_l) * E * I;
    printf("[Hy4.1-Quant] Exact bitwise dead-neuron audit (%dL x %dE x %dI = %lld neurons): %lld dead (%.5f%%)\n",
           moe_l, E, I, static_cast<long long>(total_n), static_cast<long long>(total_dead),
           100.0 * static_cast<double>(total_dead) / std::max<int64_t>(1, total_n));
    fflush(stdout);
}

void write_f32(RoqWriter& w, const SafeTensorsDir& st, const std::string& name) {
    const auto& ti = st.info(name);
    auto v = st.read_as_fp32(name);
    std::vector<uint64_t> shp(ti.shape.begin(), ti.shape.end());
    w.add_tensor(name, Codec::FP32, shp, v.data(), v.size() * sizeof(float), 0, TENSOR_FLAG_NONE);
}

void write_ft_mat(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name,
                  Codec codec, uint32_t seed, int dev) {
    const auto& ti = st.info(name);
    int rows = static_cast<int>(ti.shape[0]);
    int cols = static_cast<int>(ti.shape[1]);
    if (!is_ft_codec(codec) || (rows % 16 != 0) || (cols % 16 != 0)) {
        auto bf = st.read_as_bf16(name);
        writer.add_tensor(name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
        return;
    }
    auto fp = st.read_as_fp32(name);
    uint32_t in_seed  = ((cols & 127) == 0) ? seed : 0u;
    uint32_t out_seed = (in_seed != 0u && (rows & 127) == 0) ? ft_out_seed(in_seed) : 0u;
    auto payload = quantize_matrix_ft_gpu(fp.data(), rows, cols, codec, in_seed, out_seed, dev);
    uint32_t fl = (in_seed != 0u ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE) |
                  (out_seed != 0u ? TENSOR_FLAG_FWHT_OUT : TENSOR_FLAG_NONE);
    writer.add_tensor(name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                      payload.data(), payload.size(), in_seed, fl);
}

// Quantize a [H, R, C] float tensor into compact per-32 FP8 E4M3 + UE8M0 for absorbed MLA W_UK_T / W_UV
void write_per32_fp8_3d(RoqWriter& writer, const std::string& name,
                        const float* src, int H, int R, int C) {
    int k_blks = C / 32;
    size_t n_rows = static_cast<size_t>(H) * R;
    size_t fp8_b = n_rows * C;
    size_t sc_b  = n_rows * k_blks;
    std::vector<uint8_t> packed(fp8_b + sc_b);
    uint8_t* dst_fp8 = packed.data();
    uint8_t* dst_sc  = packed.data() + fp8_b;

    for (size_t row = 0; row < n_rows; ++row) {
        const float* rp = src + row * C;
        uint8_t* op = dst_fp8 + row * C;
        uint8_t* sp = dst_sc  + row * k_blks;
        for (int kb = 0; kb < k_blks; ++kb) {
            float amax = 448.0f * 1.17549435e-38f;
            for (int k = 0; k < 32; ++k) {
                float av = std::fabs(rp[kb * 32 + k]);
                if (av > amax) amax = av;
            }
            uint8_t sc_u8 = q_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
            float sc = q_ue8m0_to_f32(sc_u8);
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sp[kb] = sc_u8;
            for (int k = 0; k < 32; ++k) {
                op[kb * 32 + k] = q_f32_to_fp8_e4m3(rp[kb * 32 + k] * inv_sc);
            }
        }
    }
    writer.add_tensor(name, Codec::ROQ_FP8M,
                      {static_cast<uint64_t>(H), static_cast<uint64_t>(R), static_cast<uint64_t>(C)},
                      packed.data(), packed.size(), 0, TENSOR_FLAG_NONE);
}

// Stream-compress ~165M-row x 96-dim BF16 Engram table -> FP4 (51 B/row) or QAT-exact FP8 (100 B/row) with O(1) RAM!
void stream_write_hy4_engram(RoqWriter& writer, const SafeTensorsDir& st,
                             int layer_idx, int64_t num_rows, int head_dim, bool to_fp4) {
    std::string wp = "model.layers." + std::to_string(layer_idx) + ".engram_layer.multi_head_embedding.embedding.weight";
    const uint16_t* src_bf16 = static_cast<const uint16_t*>(st.data_ptr(wp));

    const int n_groups = head_dim / 32; // 3
    const size_t row_bytes = to_fp4 ? (static_cast<size_t>(head_dim / 2) + n_groups)   // 51 B/row
                                    : (static_cast<size_t>(head_dim) + sizeof(float)); // 100 B/row (QAT-exact!)
    const size_t total_bytes = static_cast<size_t>(num_rows) * row_bytes;
    std::string out_name = "model.layers." + std::to_string(layer_idx) + ".engram_layer.multi_head_embedding." +
                           (to_fp4 ? "fp4" : "fp8");

    printf("  [Engram L%d] Streaming %lld rows x %d -> %s (%.2f GB)...\n",
           layer_idx, static_cast<long long>(num_rows), head_dim, out_name.c_str(),
           total_bytes / 1e9);
    fflush(stdout);
    auto t0 = std::chrono::steady_clock::now();

    writer.begin_streaming_tensor(out_name, to_fp4 ? Codec::ROQ_MXFP4 : Codec::ROQ_FP8M,
                                  {static_cast<uint64_t>(num_rows), static_cast<uint64_t>(head_dim)},
                                  total_bytes, 0, TENSOR_FLAG_NONE);

    constexpr int64_t kChunkRows = 524288; // ~27-52 MB scratch buffer
    std::vector<uint8_t> buf(static_cast<size_t>(kChunkRows) * row_bytes);
    int nth = std::min(32, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));

    for (int64_t r0 = 0; r0 < num_rows; r0 += kChunkRows) {
        int64_t rcnt = std::min(kChunkRows, num_rows - r0);
        std::vector<std::thread> workers;
        for (int t = 0; t < nth; ++t) {
            workers.emplace_back([&, t]() {
                int64_t i0 = (rcnt * t) / nth;
                int64_t i1 = (rcnt * (t + 1)) / nth;
                for (int64_t i = i0; i < i1; ++i) {
                    const uint16_t* sp = src_bf16 + static_cast<size_t>(r0 + i) * head_dim;
                    uint8_t* dst = buf.data() + static_cast<size_t>(i) * row_bytes;
                    if (!to_fp4) {
                        // Exact QAT per-vector FP8 E4M3FN + FP32 scale!
                        float vals[128];
                        float amax = 0.0f;
                        for (int d = 0; d < head_dim; ++d) {
                            float v = q_bf16_to_f32(sp[d]);
                            vals[d] = v;
                            float av = std::fabs(v);
                            if (av > amax) amax = av;
                        }
                        float scale = std::max(amax, 1e-12f) / 448.0f;
                        float inv_sc = 1.0f / scale;
                        for (int d = 0; d < head_dim; ++d) {
                            float qv = std::max(-448.0f, std::min(448.0f, vals[d] * inv_sc));
                            dst[d] = q_f32_to_fp8_e4m3(qv);
                        }
                        std::memcpy(dst + head_dim, &scale, sizeof(float));
                    } else {
                        // Compact per-32 FP4 E2M1 + UE8M0 (51 B/row -> 33.7 GB total!)
                        uint8_t* dst_s = dst + (head_dim / 2);
                        for (int g = 0; g < n_groups; ++g) {
                            float vals[32];
                            float amax = 6.0f * 1.17549435e-38f;
                            for (int k = 0; k < 32; ++k) {
                                float v = q_bf16_to_f32(sp[g * 32 + k]);
                                vals[k] = v;
                                float av = std::fabs(v);
                                if (av > amax) amax = av;
                            }
                            uint8_t sc_u8 = q_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
                            float sc = q_ue8m0_to_f32(sc_u8);
                            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                            dst_s[g] = sc_u8;
                            uint8_t* op = dst + g * 16;
                            for (int k = 0; k < 16; ++k) {
                                uint8_t lo = q_f32_to_fp4_e2m1(vals[2 * k]     * inv_sc);
                                uint8_t hi = q_f32_to_fp4_e2m1(vals[2 * k + 1] * inv_sc);
                                op[k] = static_cast<uint8_t>(lo | (hi << 4));
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        writer.write_streaming_chunk(buf.data(), static_cast<size_t>(rcnt) * row_bytes);
    }
    writer.end_streaming_tensor();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("  [Engram L%d] Done in %.1fs (%.2f GB/s)\n", layer_idx, sec,
           (total_bytes / 1e9) / std::max(sec, 1e-6));
    fflush(stdout);
}

} // namespace

int run_hy_v4_flash_quantize(const std::string& input_dir, const std::string& output_dir,
                             const std::string& tiers_arg, int num_gpus,
                             bool include_vision) {
    printf("=== ROQ v4 Multi-GPU Tencent Hy4.1-flash Quantizer (AMD RDNA 4 gfx1201 x %d) ===\n", num_gpus);
    auto t_start = std::chrono::steady_clock::now();

    SafeTensorsDir st(input_dir);
    HyV4FlashConfig cfg = HyV4FlashConfig::from_config_json(input_dir + "/config.json");
    printf("[Hy4.1-Quant] Loaded SafeTensors (%zu tensors), %dL (%d DSA + %d SWA), H=%d, E=%d (lat=%d, I=%d)\n",
           st.tensor_names().size(), cfg.num_hidden_layers, cfg.num_dsa_layers(), cfg.num_swa_layers(),
           cfg.hidden_size, cfg.n_routed_experts, cfg.moe_hidden_size, cfg.moe_intermediate_size);

    audit_hy4_dead_neurons(st, cfg);

    std::string cfg_json;
    {
        std::ifstream ifs(input_dir + "/config.json");
        std::ostringstream ss; ss << ifs.rdbuf();
        cfg_json = ss.str();
    }

    std::vector<std::string> tier_names;
    {
        std::stringstream ss(tiers_arg);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) tier_names.push_back(item);
    }

    const int L = cfg.num_hidden_layers;
    const int E = cfg.n_routed_experts;
    const int H = cfg.hidden_size;
    const int H_lat = cfg.moe_hidden_size;
    const int I_moe = cfg.moe_intermediate_size;

    for (const auto& tname : tier_names) {
        Hy4TierRecipe rec = get_hy4_recipe(tname);
        std::string out_path = output_dir + "/hy4.1-flash-" + rec.suffix + ".roq";
        printf("\n====================================================================\n");
        printf("[Hy4.1 Tier: ROQ-%s] -> %s\n", rec.suffix.c_str(), out_path.c_str());
        printf("  Experts: %s (edge: %s), Attn/Shared: %s, Head: %s, Engram: %s\n",
               codec_name(rec.expert_codec), codec_name(rec.edge_expert_codec),
               codec_name(rec.attn_codec), codec_name(rec.head_codec),
               rec.compress_engram_fp4 ? "FP4-E2M1+UE8M0 (51B/row, 33.7 GB)" : "QAT-exact FP8-E4M3 (100B/row, 66.0 GB)");
        printf("====================================================================\n");
        fflush(stdout);

        bool has_vision = include_vision && st.has_tensor("vit.embeddings.patch_embedding.weight");
        bool has_dfly   = st.has_tensor("model.dfly_layers.final_norm.weight") &&
                          st.has_tensor("model.dfly_layers.0.self_attn.q_a_proj.weight");
        uint32_t flags = ROQ_FLAG_GFX1201_SWIZZLED |
                         (has_vision ? ROQ_FLAG_HAS_VISION : 0u) |
                         (has_dfly   ? ROQ_FLAG_HAS_MTP    : 0u);
        RoqWriter writer(out_path, rec.tier, flags);
        writer.set_metadata_json(cfg_json);

        // 1. Global embeddings, Hyper-Head, Final Norm, LM Head
        write_ft_mat(writer, st, "model.embed_tokens.weight", rec.embed_codec, 0xE3B41001u, 0);
        write_f32(writer, st, "model.hc_head.hc_head_fn");
        write_f32(writer, st, "model.hc_head.hc_head_base");
        write_f32(writer, st, "model.hc_head.hc_head_scale");
        write_f32(writer, st, "model.norm.weight");
        write_ft_mat(writer, st, "lm_head.weight", rec.head_codec, 0x1A4E4101u, 0);

        // 2. All 42 Decoder Layers
        for (int l = 0; l < L; ++l) {
            auto tl0 = std::chrono::steady_clock::now();
            std::string lp = "model.layers." + std::to_string(l) + ".";
            uint32_t lseed = 0x48590000u + static_cast<uint32_t>(l) * 131u;

            // 2a. Engram dense GPU weights + lookup_table (4 layers: 1, 11, 21, 31)
            if (cfg.engram_slot(l) >= 0) {
                std::string ep = lp + "engram_layer.";
                // lookup_table (int32)
                {
                    const auto& lti = st.info(ep + "lookup_table");
                    const void* lp_ptr = st.data_ptr(ep + "lookup_table");
                    writer.add_tensor(ep + "lookup_table", Codec::FP32,
                                      {static_cast<uint64_t>(lti.shape[0])},
                                      lp_ptr, lti.shape[0] * sizeof(int32_t), 0, TENSOR_FLAG_NONE);
                }
                // lookup_per_head_norms.{0..15}.weight -> concatenated [16, 96] FP32
                {
                    std::vector<float> hn(cfg.engram_total_dim());
                    for (int h = 0; h < cfg.engram_num_heads(); ++h) {
                        auto v = st.read_as_fp32(ep + "lookup_per_head_norms." + std::to_string(h) + ".weight");
                        std::memcpy(hn.data() + h * cfg.engram_head_dim(), v.data(), v.size() * 4);
                    }
                    writer.add_tensor(ep + "lookup_per_head_norms", Codec::FP32,
                                      {static_cast<uint64_t>(cfg.engram_num_heads()), static_cast<uint64_t>(cfg.engram_head_dim())},
                                      hn.data(), hn.size() * 4, 0, TENSOR_FLAG_NONE);
                }
                write_ft_mat(writer, st, ep + "value_proj.weight", rec.engram_proj_codec, lseed + 1, 0);
                write_f32(writer, st, ep + "value_proj.bias");

                // Concatenate key_projs.{0..3} -> [4*3072, 1536] ROQ-FT + bias + norm_key + norm_query + scales
                std::vector<float> kp_cat(static_cast<size_t>(cfg.hc_mult) * H * cfg.engram_total_dim());
                std::vector<float> kb_cat(static_cast<size_t>(cfg.hc_mult) * H);
                std::vector<float> nk_cat(static_cast<size_t>(cfg.hc_mult) * H);
                std::vector<float> nq_cat(static_cast<size_t>(cfg.hc_mult) * H);
                std::vector<float> sc_cat(static_cast<size_t>(cfg.hc_mult) * H);
                for (int hc = 0; hc < cfg.hc_mult; ++hc) {
                    std::string hcs = std::to_string(hc);
                    auto kw = st.read_as_fp32(ep + "key_projs." + hcs + ".weight");
                    auto kb = st.read_as_fp32(ep + "key_projs." + hcs + ".bias");
                    auto nk = st.read_as_fp32(ep + "norm_key." + hcs + ".weight");
                    auto nq = st.read_as_fp32(ep + "norm_query." + hcs + ".weight");
                    auto sc = st.read_as_fp32(ep + "unified_per_hc_scales." + hcs);
                    std::memcpy(kp_cat.data() + static_cast<size_t>(hc) * kw.size(), kw.data(), kw.size() * 4);
                    std::memcpy(kb_cat.data() + static_cast<size_t>(hc) * H, kb.data(), kb.size() * 4);
                    std::memcpy(nk_cat.data() + static_cast<size_t>(hc) * H, nk.data(), nk.size() * 4);
                    std::memcpy(nq_cat.data() + static_cast<size_t>(hc) * H, nq.data(), nq.size() * 4);
                    std::memcpy(sc_cat.data() + static_cast<size_t>(hc) * H, sc.data(), sc.size() * 4);
                }
                {
                    int krows = cfg.hc_mult * H;
                    int kcols = cfg.engram_total_dim();
                    // Align in_seed with value_proj (lseed + 1) for cross-projection FWHT+INT8 activation reuse!
                    uint32_t kseed = lseed + 1;
                    uint32_t kout  = ft_out_seed(kseed);
                    auto pay = quantize_matrix_ft_gpu(kp_cat.data(), krows, kcols, rec.engram_proj_codec, kseed, kout, 0);
                    writer.add_tensor(ep + "key_projs_cat.weight", rec.engram_proj_codec,
                                      {static_cast<uint64_t>(krows), static_cast<uint64_t>(kcols)},
                                      pay.data(), pay.size(), kseed, TENSOR_FLAG_FWHT_IN | TENSOR_FLAG_FWHT_OUT);
                }
                writer.add_tensor(ep + "key_projs_cat.bias", Codec::FP32, {static_cast<uint64_t>(kb_cat.size())},
                                  kb_cat.data(), kb_cat.size() * 4, 0, TENSOR_FLAG_NONE);
                writer.add_tensor(ep + "norm_key", Codec::FP32, {static_cast<uint64_t>(cfg.hc_mult), static_cast<uint64_t>(H)},
                                  nk_cat.data(), nk_cat.size() * 4, 0, TENSOR_FLAG_NONE);
                writer.add_tensor(ep + "norm_query", Codec::FP32, {static_cast<uint64_t>(cfg.hc_mult), static_cast<uint64_t>(H)},
                                  nq_cat.data(), nq_cat.size() * 4, 0, TENSOR_FLAG_NONE);
                write_f32(writer, st, ep + "unified_pre_gamma");
                writer.add_tensor(ep + "unified_per_hc_scales", Codec::FP32, {static_cast<uint64_t>(cfg.hc_mult), static_cast<uint64_t>(H)},
                                  sc_cat.data(), sc_cat.size() * 4, 0, TENSOR_FLAG_NONE);
            }

            // 2b. iHC FP32 weights
            write_f32(writer, st, lp + "hc_attn_layer.hc_pre.hc_fn");
            write_f32(writer, st, lp + "hc_attn_layer.hc_pre.hc_base");
            write_f32(writer, st, lp + "hc_attn_layer.hc_pre.hc_scale");
            write_f32(writer, st, lp + "hc_mlp_layer.hc_pre.hc_fn");
            write_f32(writer, st, lp + "hc_mlp_layer.hc_pre.hc_base");
            write_f32(writer, st, lp + "hc_mlp_layer.hc_pre.hc_scale");

            // 2c. Gated MLA Attention
            write_f32(writer, st, lp + "input_layernorm.weight");
            write_f32(writer, st, lp + "self_attn.post_proj_norm.weight");
            write_f32(writer, st, lp + "self_attn.q_a_layernorm.weight");
            write_f32(writer, st, lp + "self_attn.kv_a_layernorm.weight");
            write_f32(writer, st, lp + "self_attn.learnable_sink_param");
            // Align in_seed (lseed + 10) across q_a_proj, kv_a_proj, and linear_gate for cross-projection reuse!
            write_ft_mat(writer, st, lp + "self_attn.q_a_proj.weight",          rec.attn_codec, lseed + 10, 0);
            write_ft_mat(writer, st, lp + "self_attn.q_b_proj.weight",          rec.attn_codec, lseed + 11, 0);
            write_ft_mat(writer, st, lp + "self_attn.kv_a_proj_with_mqa.weight",rec.attn_codec, lseed + 10, 0);
            write_ft_mat(writer, st, lp + "self_attn.linear_gate.weight",       rec.attn_codec, lseed + 10, 0);
            write_ft_mat(writer, st, lp + "self_attn.o_proj.weight",            rec.attn_codec, lseed + 14, 0);

            // Split kv_b_proj into absorbed MLA W_UK_T [H_attn, 512, 192] & W_UV [H_attn, 256, 512] in per-32 FP8!
            {
                int nh = cfg.layer_num_heads(l);
                int nd = cfg.qk_nope_head_dim;
                int vd = cfg.v_head_dim;
                int kr = cfg.kv_lora_rank;
                auto kvb = st.read_as_fp32(lp + "self_attn.kv_b_proj.weight");
                std::vector<float> uk_t(static_cast<size_t>(nh) * kr * nd);
                std::vector<float> uv(static_cast<size_t>(nh) * vd * kr);
                for (int h = 0; h < nh; ++h) {
                    const float* hb = kvb.data() + static_cast<size_t>(h) * (nd + vd) * kr;
                    float* dst_uk = uk_t.data() + static_cast<size_t>(h) * kr * nd;
                    for (int d = 0; d < nd; ++d)
                        for (int r = 0; r < kr; ++r)
                            dst_uk[static_cast<size_t>(r) * nd + d] = hb[static_cast<size_t>(d) * kr + r];
                    std::memcpy(uv.data() + static_cast<size_t>(h) * vd * kr,
                                hb + static_cast<size_t>(nd) * kr, static_cast<size_t>(vd) * kr * 4);
                }
                write_per32_fp8_3d(writer, lp + "self_attn.kv_b_proj.uk_t", uk_t.data(), nh, kr, nd);
                write_per32_fp8_3d(writer, lp + "self_attn.kv_b_proj.uv",   uv.data(),   nh, vd, kr);
            }

            // Compressed Indexer (12 DSA layers)
            if (!cfg.is_swa(l)) {
                std::string ip = lp + "self_attn.compressed_indexer.";
                write_ft_mat(writer, st, ip + "query_projection.weight",       Codec::BF16, 0, 0);
                write_ft_mat(writer, st, ip + "token_key_projection.weight",   Codec::BF16, 0, 0);
                write_f32(writer, st,    ip + "token_key_norm.weight");
                write_f32(writer, st,    ip + "key_value_projection.weight");
                write_f32(writer, st,    ip + "key_gate_projection.weight");
                write_f32(writer, st,    ip + "intra_group_ape");
                write_f32(writer, st,    ip + "key_norm.weight");
                write_ft_mat(writer, st, ip + "head_weight_projection.weight", Codec::BF16, 0, 0);
            }

            // 2d. Dense MLP (L0) or LatentMoE (L1..41)
            write_f32(writer, st, lp + "post_attention_layernorm.weight");
            if (!cfg.is_moe(l)) {
                write_f32(writer, st, lp + "mlp.post_fc2_norm.weight");
                // Align in_seed (lseed + 20) across gate_proj & up_proj for cross-projection reuse!
                write_ft_mat(writer, st, lp + "mlp.gate_proj.weight", rec.dense_mlp_codec, lseed + 20, 0);
                write_ft_mat(writer, st, lp + "mlp.up_proj.weight",   rec.dense_mlp_codec, lseed + 20, 0);
                write_ft_mat(writer, st, lp + "mlp.down_proj.weight", rec.dense_mlp_codec, lseed + 22, 0);
            } else {
                write_f32(writer, st, lp + "mlp.combine_output_norm.weight");
                write_f32(writer, st, lp + "mlp.gate.weight"); // keep tiny [512, 3072] router in exact FP32!
                write_f32(writer, st, lp + "mlp.gate.e_score_correction_bias");
                // Align in_seed (lseed + 20) across routed_expert_down_proj, shared gate_proj & shared up_proj!
                write_ft_mat(writer, st, lp + "mlp.routed_expert_down_proj.weight", rec.shared_codec, lseed + 20, 0);
                write_ft_mat(writer, st, lp + "mlp.routed_expert_up_proj.weight",   rec.shared_codec, lseed + 24, 0);
                write_ft_mat(writer, st, lp + "mlp.shared_experts.gate_proj.weight", rec.shared_codec, lseed + 20, 0);
                write_ft_mat(writer, st, lp + "mlp.shared_experts.up_proj.weight",   rec.shared_codec, lseed + 20, 0);
                write_ft_mat(writer, st, lp + "mlp.shared_experts.down_proj.weight", rec.shared_codec, lseed + 27, 0);

                // Quantize 512 LatentMoE experts in parallel across 2x R9700 GPUs!
                bool is_edge = (l <= 2 || l >= L - 2);
                Codec ec = is_edge ? rec.edge_expert_codec : rec.expert_codec;
                uint32_t s13 = lseed + 30;
                uint32_t s2  = lseed + 31;
                uint32_t o13 = ft_out_seed(s13);
                uint32_t o2  = ft_out_seed(s2);

                const uint16_t* gu_all = static_cast<const uint16_t*>(st.data_ptr(lp + "mlp.experts.gate_up_proj"));
                const uint16_t* dn_all = static_cast<const uint16_t*>(st.data_ptr(lp + "mlp.experts.down_proj"));

                size_t e13_bytes = matrix_payload_bytes(2 * I_moe, H_lat, ec);
                size_t e2_bytes  = matrix_payload_bytes(H_lat, I_moe, ec);
                std::vector<uint8_t> packed_w13(static_cast<size_t>(E) * e13_bytes);
                std::vector<uint8_t> packed_w2(static_cast<size_t>(E) * e2_bytes);

                auto worker = [&](int dev) {
                    int e0 = (E * dev) / num_gpus;
                    int e1 = (E * (dev + 1)) / num_gpus;
                    std::vector<float> f13(static_cast<size_t>(2 * I_moe) * H_lat);
                    std::vector<float> f2(static_cast<size_t>(H_lat) * I_moe);
                    for (int e = e0; e < e1; ++e) {
                        const uint16_t* sg = gu_all + static_cast<size_t>(e) * f13.size();
                        for (size_t i = 0; i < f13.size(); ++i) f13[i] = q_bf16_to_f32(sg[i]);
                        auto p13 = quantize_matrix_ft_fast_gpu(f13.data(), 2 * I_moe, H_lat, ec, s13, o13, dev);
                        std::memcpy(packed_w13.data() + static_cast<size_t>(e) * e13_bytes, p13.data(), e13_bytes);

                        const uint16_t* sd = dn_all + static_cast<size_t>(e) * f2.size();
                        for (size_t i = 0; i < f2.size(); ++i) f2[i] = q_bf16_to_f32(sd[i]);
                        auto p2 = quantize_matrix_ft_fast_gpu(f2.data(), H_lat, I_moe, ec, s2, o2, dev);
                        std::memcpy(packed_w2.data() + static_cast<size_t>(e) * e2_bytes, p2.data(), e2_bytes);
                    }
                };
                if (num_gpus >= 2) {
                    std::thread g0(worker, 0), g1(worker, 1);
                    g0.join(); g1.join();
                } else {
                    worker(0);
                }

                writer.add_tensor(lp + "mlp.experts.gate_up_proj", ec,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(2 * I_moe), static_cast<uint64_t>(H_lat)},
                                  packed_w13.data(), packed_w13.size(), s13, TENSOR_FLAG_FWHT_IN | TENSOR_FLAG_FWHT_OUT);
                writer.add_tensor(lp + "mlp.experts.down_proj", ec,
                                  {static_cast<uint64_t>(E), static_cast<uint64_t>(H_lat), static_cast<uint64_t>(I_moe)},
                                  packed_w2.data(), packed_w2.size(), s2, TENSOR_FLAG_FWHT_IN | TENSOR_FLAG_FWHT_OUT);
            }

            double lsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            printf("  [Layer %2d/%2d %s %s] done in %.1fs\n",
                   l + 1, L, cfg.is_swa(l) ? "SWA-64H" : "DSA-32H",
                   cfg.is_moe(l) ? "512E-MoE" : "Dense   ", lsec);
            fflush(stdout);
        }

        // 3. Optional 27-Layer SigLIP2 ViT Vision Tower (`vit.*` -> ROQ-FP8M)
        if (has_vision) {
            write_hy_v4_flash_vision_to_roq(writer, st, cfg, 0);
        }

        // 3b. Optional 5-Layer DFly2.1 Native Block-Parallel Speculative Draft Model (`model.dfly_layers.*`)
        if (has_dfly) {
            write_hy_v4_flash_dfly_to_roq(writer, st, cfg, rec.attn_codec, 0);
        }

        // 4. Stream all 4 Engram Tables (~63.4B params -> 33.7 GB FP4 or 66.0 GB lossless FP8) with O(1) RAM!
        for (int slot = 0; slot < static_cast<int>(cfg.engram_layer_ids_1based.size()); ++slot) {
            int l0 = cfg.engram_layer_ids_1based[slot] - 1;
            int64_t nrows = cfg.engram_total_rows(slot);
            stream_write_hy4_engram(writer, st, l0, nrows, cfg.engram_head_dim(), rec.compress_engram_fp4);
        }

        writer.finalize();
        double tot_gb = static_cast<double>(fs::file_size(out_path)) / 1e9;
        double tot_min = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() / 60.0;
        printf("[Hy4.1 Tier: ROQ-%s] COMPLETE -> %s (%.2f GB, elapsed %.1f min)\n",
               rec.suffix.c_str(), out_path.c_str(), tot_gb, tot_min);
        fflush(stdout);
    }

    return 0;
}

void write_hy_v4_flash_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                     const HyV4FlashConfig& cfg, int dev) {
    if (!st.has_tensor("vit.embeddings.patch_embedding.weight")) return;
    printf("[Hy4Vision-Quant] Packing %dL SigLIP2 ViT into .roq (ROQ-FP8M)...\n", cfg.vit_depth);
    fflush(stdout);

    DeviceCodebooks empty_cb{};
    auto write_f32 = [&](const std::string& name) {
        const auto& ti = st.info(name);
        auto v = st.read_as_fp32(name);
        std::vector<uint64_t> shp(ti.shape.begin(), ti.shape.end());
        writer.add_tensor(name, Codec::FP32, shp, v.data(), v.size() * sizeof(float), 0, TENSOR_FLAG_NONE);
    };
    auto write_mat = [&](const std::string& name, bool q_ok, int ov_r = 0, int ov_c = 0) {
        const auto& ti = st.info(name);
        int rows = (ov_r > 0) ? ov_r : static_cast<int>(ti.shape[0]);
        int cols = (ov_c > 0) ? ov_c : static_cast<int>(ti.shape[1]);
        if (q_ok && (cols % 128 == 0)) {
            auto fp = st.read_as_fp32(name);
            auto pay = quantize_matrix_gpu(fp.data(), nullptr, rows, cols, Codec::ROQ_FP8M, 0, empty_cb, dev);
            writer.add_tensor(name, Codec::ROQ_FP8M, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              pay.data(), pay.size(), 0, TENSOR_FLAG_NONE);
        } else {
            auto bf = st.read_as_bf16(name);
            writer.add_tensor(name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
        }
    };

    const int D = cfg.vit_hidden_size;
    const int P = cfg.vit_patch_size;
    const int M = cfg.vit_spatial_merge_size;
    write_mat("vit.embeddings.patch_embedding.weight", false, D, 3 * P * P);
    write_f32("vit.embeddings.patch_embedding.bias");
    write_f32("vit.embeddings.position_embedding.weight");
    for (int i = 0; i < cfg.vit_depth; ++i) {
        std::string p = "vit.layers." + std::to_string(i) + ".";
        write_f32(p + "input_layernorm.weight"); write_f32(p + "input_layernorm.bias");
        write_mat(p + "self_attn.q_proj.weight", true); write_f32(p + "self_attn.q_proj.bias");
        write_mat(p + "self_attn.k_proj.weight", true); write_f32(p + "self_attn.k_proj.bias");
        write_mat(p + "self_attn.v_proj.weight", true); write_f32(p + "self_attn.v_proj.bias");
        write_mat(p + "self_attn.o_proj.weight", true); write_f32(p + "self_attn.o_proj.bias");
        write_f32(p + "post_attention_layernorm.weight"); write_f32(p + "post_attention_layernorm.bias");
        write_mat(p + "mlp.dense_h_to_4h.weight", true);  write_f32(p + "mlp.dense_h_to_4h.bias");
        write_mat(p + "mlp.dense_4h_to_h.weight", false); write_f32(p + "mlp.dense_4h_to_h.bias");
    }
    write_f32("vit.perceive.norm.weight");
    write_mat("vit.perceive.proj.0.weight", true, D * M * M, D * M * M);
    write_f32("vit.perceive.proj.0.bias");
    write_mat("vit.perceive.proj.2.weight", true, cfg.vit_out_hidden_size, D * M * M);
    write_f32("vit.perceive.proj.2.bias");
    write_f32("vit.perceive.image_newline");
}

bool write_hy_v4_flash_dfly_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                   const HyV4FlashConfig& cfg, Codec layer_codec, int dev) {
    if (!st.has_tensor("model.dfly_layers.final_norm.weight") ||
        !st.has_tensor("model.dfly_layers.0.self_attn.q_a_proj.weight")) {
        return false;
    }
    const int n_dfly = cfg.dfly_num_hidden_layers;
    printf("[Hy4DFly-Quant] Packing %dL DFly2.1 speculative draft model into .roq (codec=%s, kv_b=FP8M)...\n",
           n_dfly, codec_name(layer_codec));
    fflush(stdout);

    for (int i = 0; i < n_dfly; ++i) {
        std::string lp = "model.dfly_layers." + std::to_string(i) + ".";
        uint32_t dseed = 0xDF170000u + static_cast<uint32_t>(i) * 131u;

        write_f32(writer, st, lp + "input_layernorm.weight");
        if (st.has_tensor(lp + "self_attn.post_proj_norm.weight")) {
            write_f32(writer, st, lp + "self_attn.post_proj_norm.weight");
        }
        write_f32(writer, st, lp + "self_attn.q_a_layernorm.weight");
        write_f32(writer, st, lp + "self_attn.kv_a_layernorm.weight");
        write_f32(writer, st, lp + "self_attn.learnable_sink_param");

        // Align in_seed (dseed + 10) across q_a_proj, kv_a_proj, linear_gate for FWHT+INT8 reuse!
        write_ft_mat(writer, st, lp + "self_attn.q_a_proj.weight",           layer_codec, dseed + 10, dev);
        write_ft_mat(writer, st, lp + "self_attn.q_b_proj.weight",           layer_codec, dseed + 11, dev);
        write_ft_mat(writer, st, lp + "self_attn.kv_a_proj_with_mqa.weight", layer_codec, dseed + 10, dev);
        write_ft_mat(writer, st, lp + "self_attn.linear_gate.weight",        layer_codec, dseed + 10, dev);
        write_ft_mat(writer, st, lp + "self_attn.o_proj.weight",             layer_codec, dseed + 14, dev);

        // Split kv_b_proj -> W_UK_T [32, 512, 192] & W_UV [32, 256, 512] in per-32 FP8!
        {
            int nh = cfg.num_attention_heads;
            int nd = cfg.qk_nope_head_dim;
            int vd = cfg.v_head_dim;
            int kr = cfg.kv_lora_rank;
            auto kvb = st.read_as_fp32(lp + "self_attn.kv_b_proj.weight");
            std::vector<float> uk_t(static_cast<size_t>(nh) * kr * nd);
            std::vector<float> uv(static_cast<size_t>(nh) * vd * kr);
            for (int h = 0; h < nh; ++h) {
                const float* hb = kvb.data() + static_cast<size_t>(h) * (nd + vd) * kr;
                float* dst_uk = uk_t.data() + static_cast<size_t>(h) * kr * nd;
                for (int d = 0; d < nd; ++d)
                    for (int r = 0; r < kr; ++r)
                        dst_uk[static_cast<size_t>(r) * nd + d] = hb[static_cast<size_t>(d) * kr + r];
                std::memcpy(uv.data() + static_cast<size_t>(h) * vd * kr,
                            hb + static_cast<size_t>(nd) * kr, static_cast<size_t>(vd) * kr * 4);
            }
            write_per32_fp8_3d(writer, lp + "self_attn.kv_b_proj.uk_t", uk_t.data(), nh, kr, nd);
            write_per32_fp8_3d(writer, lp + "self_attn.kv_b_proj.uv",   uv.data(),   nh, vd, kr);
        }

        write_f32(writer, st, lp + "post_attention_layernorm.weight");
        write_ft_mat(writer, st, lp + "mlp.gate_proj.weight", layer_codec, dseed + 20, dev);
        write_ft_mat(writer, st, lp + "mlp.up_proj.weight",   layer_codec, dseed + 20, dev);
        write_ft_mat(writer, st, lp + "mlp.down_proj.weight", layer_codec, dseed + 22, dev);
    }

    write_f32(writer, st, "model.dfly_layers.final_norm.weight");
    write_f32(writer, st, "model.dfly_layers.mtp_fusion.enorm.weight");
    write_f32(writer, st, "model.dfly_layers.mtp_fusion.hnorm.weight");
    write_ft_mat(writer, st, "model.dfly_layers.mtp_fusion.eh_proj.weight", layer_codec, 0xDF17F001u, dev);
    write_f32(writer, st, "model.dfly_layers.mtp_fusion.gate");
    if (st.has_tensor("model.dfly_layers.mtp_fusion.gate1")) write_f32(writer, st, "model.dfly_layers.mtp_fusion.gate1");
    if (st.has_tensor("model.dfly_layers.mtp_fusion.gate2")) write_f32(writer, st, "model.dfly_layers.mtp_fusion.gate2");

    if (st.has_tensor("model.dfly_layers.logit_correction.out_proj.weight")) {
        write_f32(writer, st, "model.dfly_layers.logit_correction.hidden_norm.weight");
        write_f32(writer, st, "model.dfly_layers.logit_correction.embed_norm.weight");
        write_ft_mat(writer, st, "model.dfly_layers.logit_correction.gate_proj.weight", layer_codec, 0xDF17C010u, dev);
        write_ft_mat(writer, st, "model.dfly_layers.logit_correction.up_proj.weight",   layer_codec, 0xDF17C010u, dev);
        write_ft_mat(writer, st, "model.dfly_layers.logit_correction.down_proj.weight", Codec::BF16, 0, dev);
        write_ft_mat(writer, st, "model.dfly_layers.logit_correction.out_proj.weight",  Codec::BF16, 0, dev);
        if (st.has_tensor("model.dfly_layers.logit_correction.slot_scale")) {
            write_f32(writer, st, "model.dfly_layers.logit_correction.slot_scale");
        }
    }
    if (st.has_tensor("model.dfly_layers.confidence_head.proj.weight")) {
        write_f32(writer, st, "model.dfly_layers.confidence_head.proj.weight");
        write_f32(writer, st, "model.dfly_layers.confidence_head.proj.bias");
    }
    return true;
}

} // namespace roq
