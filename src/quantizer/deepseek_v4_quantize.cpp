// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/deepseek_v4_config.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/json.h"
#include "roq/kernels.h"
#include "roq/multimodal_vision.h"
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

inline float host_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 5.877471754111438e-39f;
    if (u == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint8_t host_f32_to_ue8m0_ceil(float amax_scaled) {
    if (amax_scaled <= 5.877471754111438e-39f) return 0;
    uint32_t bits;
    std::memcpy(&bits, &amax_scaled, 4);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

inline float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val;
    if (exp == 0) {
        val = static_cast<float>(mant) * 0.001953125f;
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        uint32_t f_bits = ((exp + 120u) << 23) | (mant << 20);
        std::memcpy(&val, &f_bits, 4);
    }
    return sign ? -val : val;
}

inline float host_fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

inline uint8_t host_f32_to_fp4_e2m1(float v) {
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

std::vector<float> dequant_st_matrix_to_f32(const SafeTensorsDir& st, const std::string& w_name,
                                            int& out_rows, int& out_cols) {
    const auto& wi = st.info(w_name);
    out_rows = static_cast<int>(wi.shape[0]);
    out_cols = static_cast<int>(wi.shape[1]);

    std::string s_name = w_name;
    auto pos = s_name.rfind(".weight");
    if (pos != std::string::npos) s_name.replace(pos, 7, ".scale");

    if (wi.dtype == "F8_E4M3" && st.has_tensor(s_name)) {
        const uint8_t* w = static_cast<const uint8_t*>(st.data_ptr(w_name));
        const uint8_t* s = static_cast<const uint8_t*>(st.data_ptr(s_name));
        const auto& si = st.info(s_name);
        int s_cols = static_cast<int>(si.shape[1]);
        std::vector<float> out(static_cast<size_t>(out_rows) * out_cols);
        for (int r = 0; r < out_rows; ++r) {
            const uint8_t* wr = w + static_cast<size_t>(r) * out_cols;
            const uint8_t* sr = s + static_cast<size_t>(r / 32) * s_cols;
            float* dr = out.data() + static_cast<size_t>(r) * out_cols;
            for (int cb = 0; cb < s_cols; ++cb) {
                float sc = host_ue8m0_to_f32(sr[cb]);
                int c0 = cb * 32;
                int c1 = std::min(c0 + 32, out_cols);
                for (int c = c0; c < c1; ++c) dr[c] = host_fp8_e4m3_to_f32(wr[c]) * sc;
            }
        }
        return out;
    }
    return st.read_as_fp32(w_name);
}

void dequant_fp4_b32_to_f32(const uint8_t* w_fp4, const uint8_t* w_scale,
                            int rows, int cols, float* dst) {
    int k_blks = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w_fp4   + static_cast<size_t>(r) * (cols / 2);
        const uint8_t* sr = w_scale + static_cast<size_t>(r) * k_blks;
        float* dr = dst + static_cast<size_t>(r) * cols;
        for (int kb = 0; kb < k_blks; ++kb) {
            float sc = host_ue8m0_to_f32(sr[kb]);
            const uint8_t* wp = wr + kb * 16;
            float* dp = dr + kb * 32;
            for (int i = 0; i < 16; ++i) {
                uint8_t b = wp[i];
                dp[2 * i]     = host_fp4_e2m1_to_f32(b & 0xFu) * sc;
                dp[2 * i + 1] = host_fp4_e2m1_to_f32(b >> 4)   * sc;
            }
        }
    }
}

struct Dsv4TierRecipe {
    Tier        tier;
    std::string suffix;
    Codec       embed_codec;
    Codec       head_codec;
    Codec       attn_codec;
    Codec       shared_codec;
    Codec       engram_wkv_codec;
    Codec       expert_codec;
    Codec       edge_expert_codec; // layers 0, 1, 38, 39
    bool        compress_engram_fp4 = true;
};

Dsv4TierRecipe get_dsv4_recipe(const std::string& name) {
    if (name == "v4-ultra" || name == "ultra") {
        // ~115 GB active (100% VRAM+GTT resident!) + 104 GB mmap Engram = ~219 GB (-57% vs 510 GB native)
        return {Tier::ULTRA, "v4-ultra", Codec::BF16, Codec::ROQ_FT50, Codec::ROQ_FT30,
                Codec::ROQ_FT30, Codec::ROQ_FT30, Codec::ROQ_FT15, Codec::ROQ_FT175, true};
    } else if (name == "v4-turbo" || name == "turbo") {
        // ~148 GB active (VRAM+GTT+light staging) + 104 GB mmap Engram = ~252 GB (-50.6% vs 510 GB native)
        // FT20 (10.6 dB) mid experts + FT25 (13.6 dB) edge layers 0,1,38,39 + FT40 attn/shared + FT60 head!
        return {Tier::PRO, "v4-turbo", Codec::BF16, Codec::ROQ_FT60, Codec::ROQ_FT40,
                Codec::ROQ_FT40, Codec::ROQ_FT40, Codec::ROQ_FT20, Codec::ROQ_FT25, true};
    } else if (name == "v4-pro" || name == "pro") {
        // ~153 GB active + 104 GB mmap Engram = ~257 GB (-49.6% vs 510 GB native)
        return {Tier::MAX, "v4-pro", Codec::BF16, Codec::ROQ_FT60, Codec::ROQ_FT50,
                Codec::ROQ_FT50, Codec::ROQ_FT40, Codec::ROQ_FT20, Codec::ROQ_FT25, true};
    }
    throw std::runtime_error("Unknown DeepSeek-V4 tier: " + name + " (expected v4-ultra, v4-turbo, or v4-pro)");
}

// Exact bitwise dead-neuron audit across all 40 x 384 x 2304 = 35,389,440 routed expert neurons
void audit_dsv4_dead_neurons(const SafeTensorsDir& st, const DeepSeekV4Config& cfg) {
    const int L = cfg.num_hidden_layers;
    const int E = cfg.n_routed_experts;
    const int H = cfg.hidden_size;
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
                int64_t ldead = 0;
                std::string lp = "layers." + std::to_string(l) + ".ffn.experts.";
                for (int e = 0; e < E; ++e) {
                    std::string ep = lp + std::to_string(e) + ".";
                    const uint8_t* w1 = static_cast<const uint8_t*>(st.data_ptr(ep + "w1.weight"));
                    const uint8_t* w3 = static_cast<const uint8_t*>(st.data_ptr(ep + "w3.weight"));
                    const uint8_t* w2 = static_cast<const uint8_t*>(st.data_ptr(ep + "w2.weight"));
                    std::fill(d_live.begin(), d_live.end(), 0);
                    for (int h = 0; h < H; ++h) {
                        const uint8_t* r2 = w2 + static_cast<size_t>(h) * (I / 2);
                        for (int j = 0; j < I / 2; ++j) {
                            uint8_t b = r2[j];
                            if (b & 0x07u) d_live[2 * j]     = 1;
                            if (b & 0x70u) d_live[2 * j + 1] = 1;
                        }
                    }
                    for (int j = 0; j < I; ++j) {
                        if (!d_live[j]) { ++ldead; continue; }
                        const uint8_t* r1 = w1 + static_cast<size_t>(j) * (H / 2);
                        const uint8_t* r3 = w3 + static_cast<size_t>(j) * (H / 2);
                        bool nz1 = false, nz3 = false;
                        for (int b = 0; b < H / 2; ++b) {
                            if (r1[b] & 0x77u) { nz1 = true; break; }
                        }
                        if (nz1) {
                            for (int b = 0; b < H / 2; ++b) {
                                if (r3[b] & 0x77u) { nz3 = true; break; }
                            }
                        }
                        if (!nz1 || !nz3) ++ldead;
                    }
                }
                dead_per_l[l] = ldead;
            }
        });
    }
    for (auto& th : pool) th.join();

    int64_t total_n = static_cast<int64_t>(L) * E * I;
    int64_t total_dead = 0;
    for (auto d : dead_per_l) total_dead += d;
    printf("[DeepSeekV4-Quant] Exact bitwise dead-neuron audit (%dL x %dE x %dI = %lld neurons): %lld dead (%.5f%%)\n",
           L, E, I, static_cast<long long>(total_n), static_cast<long long>(total_dead),
           100.0 * static_cast<double>(total_dead) / std::max<int64_t>(1, total_n));
    fflush(stdout);
}

void write_f32_tensor(RoqWriter& w, const SafeTensorsDir& st, const std::string& name) {
    const auto& ti = st.info(name);
    auto v = st.read_as_fp32(name);
    std::vector<uint64_t> shp(ti.shape.begin(), ti.shape.end());
    w.add_tensor(name, Codec::FP32, shp, v.data(), v.size() * sizeof(float), 0, TENSOR_FLAG_NONE);
}

void write_bf16_tensor(RoqWriter& w, const SafeTensorsDir& st, const std::string& name) {
    const auto& ti = st.info(name);
    auto v = st.read_as_bf16(name);
    std::vector<uint64_t> shp(ti.shape.begin(), ti.shape.end());
    w.add_tensor(name, Codec::BF16, shp, v.data(), v.size() * sizeof(uint16_t), 0, TENSOR_FLAG_NONE);
}

void write_ft_matrix(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name,
                     Codec codec, uint32_t seed, int dev) {
    int rows = 0, cols = 0;
    auto fp = dequant_st_matrix_to_f32(st, name, rows, cols);
    if (!is_ft_codec(codec)) {
        // Store BF16
        std::vector<uint16_t> bf(fp.size());
        for (size_t i = 0; i < fp.size(); ++i) {
            uint32_t u; std::memcpy(&u, &fp[i], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            bf[i] = static_cast<uint16_t>(u >> 16);
        }
        writer.add_tensor(name, Codec::BF16, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
        return;
    }
    uint32_t out_seed = (seed != 0u && (rows & 127) == 0) ? ft_out_seed(seed) : 0u;
    auto payload = quantize_matrix_ft_gpu(fp.data(), rows, cols, codec, seed, out_seed, dev);
    uint32_t fl = (seed != 0u ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE) |
                  (out_seed != 0u ? TENSOR_FLAG_FWHT_OUT : TENSOR_FLAG_NONE);
    writer.add_tensor(name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                      payload.data(), payload.size(), seed, fl);
}

// Stream-compress 384M-row Engram FP8+UE8M0 table -> row-interleaved FP4-E2M1+UE8M0 (136 B/row) with O(1) RAM!
void stream_write_engram_table(RoqWriter& writer, const SafeTensorsDir& st,
                               int layer_id, int64_t num_rows, int head_dim, bool to_fp4) {
    std::string wp = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    std::string sp = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    const uint8_t* w_src = static_cast<const uint8_t*>(st.data_ptr(wp));
    const uint8_t* s_src = static_cast<const uint8_t*>(st.data_ptr(sp));

    const int n_groups = head_dim / 32; // 8
    const size_t row_bytes = to_fp4 ? (static_cast<size_t>(head_dim / 2) + n_groups)
                                    : (static_cast<size_t>(head_dim) + n_groups);
    const size_t total_bytes = static_cast<size_t>(num_rows) * row_bytes;
    std::string out_name = "layers." + std::to_string(layer_id) +
                           (to_fp4 ? ".engram.embed.fp4" : ".engram.embed.fp8");

    printf("  [Engram L%d] Streaming %lld rows (%d dims) -> %s (%.2f GB)...\n",
           layer_id, static_cast<long long>(num_rows), head_dim, out_name.c_str(),
           total_bytes / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);
    auto t0 = std::chrono::steady_clock::now();

    writer.begin_streaming_tensor(out_name, to_fp4 ? Codec::ROQ_MXFP4 : Codec::ROQ_FP8M,
                                  {static_cast<uint64_t>(num_rows), static_cast<uint64_t>(head_dim)},
                                  total_bytes, 0, TENSOR_FLAG_NONE);

    constexpr int64_t kChunkRows = 524288; // ~71 MB buffer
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
                    int64_t gr = r0 + i;
                    const uint8_t* rp = w_src + static_cast<size_t>(gr) * head_dim;
                    const uint8_t* rs = s_src + static_cast<size_t>(gr) * n_groups;
                    uint8_t* dst = buf.data() + static_cast<size_t>(i) * row_bytes;
                    if (!to_fp4) {
                        std::memcpy(dst, rp, head_dim);
                        std::memcpy(dst + head_dim, rs, n_groups);
                    } else {
                        uint8_t* dst_s = dst + (head_dim / 2);
                        for (int g = 0; g < n_groups; ++g) {
                            float sc8 = host_ue8m0_to_f32(rs[g]);
                            float vals[32];
                            float amax = 6.0f * 1.17549435e-38f;
                            const uint8_t* gp = rp + g * 32;
                            for (int k = 0; k < 32; ++k) {
                                float v = host_fp8_e4m3_to_f32(gp[k]) * sc8;
                                vals[k] = v;
                                float av = std::fabs(v);
                                if (av > amax) amax = av;
                            }
                            uint8_t sc4_u8 = host_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
                            float sc4 = host_ue8m0_to_f32(sc4_u8);
                            float inv_sc4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
                            dst_s[g] = sc4_u8;
                            uint8_t* op = dst + g * 16;
                            for (int k = 0; k < 16; ++k) {
                                uint8_t lo = host_f32_to_fp4_e2m1(vals[2 * k]     * inv_sc4);
                                uint8_t hi = host_f32_to_fp4_e2m1(vals[2 * k + 1] * inv_sc4);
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
    printf("  [Engram L%d] Done in %.1fs (%.2f GB/s)\n", layer_id, sec,
           (total_bytes / 1e9) / std::max(sec, 1e-6));
    fflush(stdout);
}

} // namespace

int run_deepseek_v4_quantize(const std::string& input_dir, const std::string& output_dir,
                             const std::string& tiers_arg, int num_gpus,
                             bool include_vision) {
    printf("=== ROQ v4 Multi-GPU DeepSeek-V4.1 Quantizer (AMD RDNA 4 gfx1201 x %d) ===\n", num_gpus);
    auto t_start = std::chrono::steady_clock::now();

    SafeTensorsDir st(input_dir);
    DeepSeekV4Config cfg = DeepSeekV4Config::from_config_json(input_dir + "/config.json");
    printf("[DeepSeekV4-Quant] Loaded SafeTensors (%zu tensors), %dL, H=%d, E=%d, I=%d\n",
           st.tensor_names().size(), cfg.num_hidden_layers, cfg.hidden_size,
           cfg.n_routed_experts, cfg.moe_intermediate_size);

    audit_dsv4_dead_neurons(st, cfg);

    std::string cfg_json;
    {
        std::ifstream ifs(input_dir + "/config.json");
        std::ostringstream ss; ss << ifs.rdbuf();
        cfg_json = ss.str();
    }

    // Load exact engram_token_map.bin if present so .roq is 100% self-contained
    std::vector<int32_t> engram_tmap;
    fs::path tmap_path = fs::path(input_dir) / "engram_token_map.bin";
    if (fs::exists(tmap_path)) {
        engram_tmap.resize(cfg.vocab_size);
        std::ifstream ifs(tmap_path, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(engram_tmap.data()),
                 static_cast<std::streamsize>(cfg.vocab_size * sizeof(int32_t)));
        printf("[DeepSeekV4-Quant] Loaded exact engram_token_map.bin (%zu tokens)\n", engram_tmap.size());
    }

    std::vector<std::string> tier_names;
    {
        std::stringstream ss(tiers_arg);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) tier_names.push_back(item);
    }

    const int H = cfg.hidden_size;
    const int I = cfg.moe_intermediate_size;
    const int E = cfg.n_routed_experts;
    const int L = cfg.num_hidden_layers;

    for (const auto& tname : tier_names) {
        Dsv4TierRecipe rec = get_dsv4_recipe(tname);
        std::string out_path = output_dir + "/deepseek-v4.1-flash-" + rec.suffix + ".roq";
        printf("\n====================================================================\n");
        printf("[DeepSeekV4 Tier: ROQ-%s] -> %s\n", rec.suffix.c_str(), out_path.c_str());
        printf("  Experts: %s (edge: %s), Attn/Shared: %s, Head: %s, Engram: %s\n",
               codec_name(rec.expert_codec), codec_name(rec.edge_expert_codec),
               codec_name(rec.attn_codec), codec_name(rec.head_codec),
               rec.compress_engram_fp4 ? "FP4-E2M1+UE8M0 (136B/row)" : "FP8-E4M3+UE8M0");
        printf("====================================================================\n");
        fflush(stdout);

        bool has_vision = include_vision && st.has_tensor("vision.patch_embed.proj.weight");
        uint32_t flags = ROQ_FLAG_GFX1201_SWIZZLED | (has_vision ? ROQ_FLAG_HAS_VISION : 0u);
        RoqWriter writer(out_path, rec.tier, flags);
        writer.set_metadata_json(cfg_json);

        // 1. Embed, Final Norm, LM Head, Engram Token Map
        if (!engram_tmap.empty()) {
            writer.add_tensor("engram.token_map", Codec::FP32, {static_cast<uint64_t>(engram_tmap.size())},
                              engram_tmap.data(), engram_tmap.size() * sizeof(int32_t), 0, TENSOR_FLAG_NONE);
        }
        write_ft_matrix(writer, st, "embed.weight", rec.embed_codec, 0xE3B00001u, 0);
        write_f32_tensor(writer, st, "norm.weight");
        write_ft_matrix(writer, st, "head.weight", rec.head_codec, 0x1A4EAD01u, 0);

        // 2. All 40 Layers (dense + attn + shared + 384 routed experts on 2x R9700!)
        for (int l = 0; l < L; ++l) {
            auto tl0 = std::chrono::steady_clock::now();
            std::string lp = "layers." + std::to_string(l) + ".";
            uint32_t lseed = 0xD5400000u + static_cast<uint32_t>(l) * 97u;

            // mHC FP32 vectors/matrices
            write_f32_tensor(writer, st, lp + "hc_attn_fn");
            write_f32_tensor(writer, st, lp + "hc_attn_base");
            write_f32_tensor(writer, st, lp + "hc_attn_scale");
            write_f32_tensor(writer, st, lp + "hc_ffn_fn");
            write_f32_tensor(writer, st, lp + "hc_ffn_base");
            write_f32_tensor(writer, st, lp + "hc_ffn_scale");

            // Engram dense wkv + q/k weights
            if (cfg.engram_slot(l) >= 0) {
                write_ft_matrix(writer, st, lp + "engram.wkv.weight", rec.engram_wkv_codec, lseed + 1, 0);
                write_f32_tensor(writer, st, lp + "engram.q_weight");
                write_f32_tensor(writer, st, lp + "engram.k_weight");
            }

            // Attention
            write_f32_tensor(writer, st, lp + "attn_norm.weight");
            write_f32_tensor(writer, st, lp + "attn.attn_sink");
            write_ft_matrix(writer, st, lp + "attn.wq_a.weight", rec.attn_codec, lseed + 10, 0);
            write_f32_tensor(writer, st, lp + "attn.q_norm.weight");
            write_ft_matrix(writer, st, lp + "attn.wq_b.weight", rec.attn_codec, lseed + 11, 0);
            write_ft_matrix(writer, st, lp + "attn.wkv.weight",  rec.attn_codec, lseed + 10, 0);
            write_f32_tensor(writer, st, lp + "attn.kv_norm.weight");

            // Grouped wo_a: quantize each of the 8 groups [1024, 4096] independently into contiguous 3D tensor!
            {
                int rows = 0, cols = 0;
                auto fp = dequant_st_matrix_to_f32(st, lp + "attn.wo_a.weight", rows, cols);
                int G = cfg.o_groups;
                int gr = cfg.o_lora_rank;
                uint32_t gseed = lseed + 13;
                uint32_t oseed = ft_out_seed(gseed);
                size_t grp_b = matrix_payload_bytes(gr, cols, rec.attn_codec);
                std::vector<uint8_t> all_woa(static_cast<size_t>(G) * grp_b);
                for (int g = 0; g < G; ++g) {
                    auto p = quantize_matrix_ft_gpu(fp.data() + static_cast<size_t>(g) * gr * cols,
                                                    gr, cols, rec.attn_codec, gseed, oseed, g % num_gpus);
                    std::memcpy(all_woa.data() + static_cast<size_t>(g) * grp_b, p.data(), grp_b);
                }
                writer.add_tensor(lp + "attn.wo_a.weight", rec.attn_codec,
                                  {static_cast<uint64_t>(G), static_cast<uint64_t>(gr), static_cast<uint64_t>(cols)},
                                  all_woa.data(), all_woa.size(), gseed, TENSOR_FLAG_FWHT_IN | TENSOR_FLAG_FWHT_OUT);
            }
            write_ft_matrix(writer, st, lp + "attn.wo_b.weight", rec.attn_codec, lseed + 14, 0);

            // Compressor (keep exact FP32 / BF16 — tiny 2.6M params!)
            if (cfg.is_kv_source(l)) {
                write_f32_tensor(writer, st, lp + "attn.compressor.norm.weight");
                if (cfg.compress_ratio(l) > 1) {
                    write_f32_tensor(writer, st, lp + "attn.compressor.wkv.weight");
                    write_f32_tensor(writer, st, lp + "attn.compressor.wgate.weight");
                } else {
                    write_bf16_tensor(writer, st, lp + "attn.compressor.wkv.weight");
                }
            }
            // Indexer
            if (cfg.is_index_source(l)) {
                write_ft_matrix(writer, st, lp + "attn.indexer.wq_b.weight", rec.attn_codec, lseed + 11, 0);
                write_bf16_tensor(writer, st, lp + "attn.indexer.weights_proj.weight");
                if (cfg.is_kv_source(l)) {
                    write_bf16_tensor(writer, st, lp + "attn.indexer.wk.weight");
                    write_f32_tensor(writer, st, lp + "attn.indexer.k_norm.weight");
                }
            }

            // FFN norm + Router + Shared Expert
            write_f32_tensor(writer, st, lp + "ffn_norm.weight");
            write_f32_tensor(writer, st, lp + "ffn.gate.weight");
            write_f32_tensor(writer, st, lp + "ffn.gate.bias");
            write_ft_matrix(writer, st, lp + "ffn.shared_experts.w1.weight", rec.shared_codec, lseed + 30, 0);
            write_ft_matrix(writer, st, lp + "ffn.shared_experts.w3.weight", rec.shared_codec, lseed + 30, 0);
            write_ft_matrix(writer, st, lp + "ffn.shared_experts.w2.weight", rec.shared_codec, lseed + 32, 0);

            // Routed Experts: 384 experts split across 2x R9700 GPUs in parallel!
            bool is_edge = (l < 2 || l >= L - 2);
            Codec ec = is_edge ? rec.edge_expert_codec : rec.expert_codec;
            uint32_t s13 = lseed + 40;
            uint32_t s2  = lseed + 41;
            uint32_t o13 = ((2 * I) & 127) == 0 ? ft_out_seed(s13) : 0u;
            uint32_t o2  = (H & 127) == 0 ? ft_out_seed(s2) : 0u;

            size_t e13_b = matrix_payload_bytes(2 * I, H, ec);
            size_t e2_b  = matrix_payload_bytes(H, I, ec);
            std::vector<uint8_t> all_w13(static_cast<size_t>(E) * e13_b);
            std::vector<uint8_t> all_w2(static_cast<size_t>(E) * e2_b);

            auto exp_worker = [&](int gpu_id) {
                int e0 = (E * gpu_id) / num_gpus;
                int e1 = (E * (gpu_id + 1)) / num_gpus;
                std::vector<float> buf13(static_cast<size_t>(2 * I) * H);
                std::vector<float> buf2(static_cast<size_t>(H) * I);

                for (int e = e0; e < e1; ++e) {
                    std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
                    dequant_fp4_b32_to_f32(
                        static_cast<const uint8_t*>(st.data_ptr(ep + "w1.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + "w1.scale")),
                        I, H, buf13.data());
                    dequant_fp4_b32_to_f32(
                        static_cast<const uint8_t*>(st.data_ptr(ep + "w3.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + "w3.scale")),
                        I, H, buf13.data() + static_cast<size_t>(I) * H);
                    dequant_fp4_b32_to_f32(
                        static_cast<const uint8_t*>(st.data_ptr(ep + "w2.weight")),
                        static_cast<const uint8_t*>(st.data_ptr(ep + "w2.scale")),
                        H, I, buf2.data());

                    auto q13 = quantize_matrix_ft_fast_gpu(buf13.data(), 2 * I, H, ec, s13, o13, gpu_id);
                    auto q2  = quantize_matrix_ft_fast_gpu(buf2.data(),  H, I, ec, s2,  o2,  gpu_id);
                    std::memcpy(all_w13.data() + static_cast<size_t>(e) * e13_b, q13.data(), e13_b);
                    std::memcpy(all_w2.data()  + static_cast<size_t>(e) * e2_b,  q2.data(),  e2_b);
                }
            };

            if (num_gpus >= 2) {
                std::thread t0(exp_worker, 0), t1(exp_worker, 1);
                t0.join(); t1.join();
            } else {
                exp_worker(0);
            }

            uint32_t fl13 = TENSOR_FLAG_FWHT_IN | (o13 ? TENSOR_FLAG_FWHT_OUT : 0u);
            uint32_t fl2  = TENSOR_FLAG_FWHT_IN | (o2  ? TENSOR_FLAG_FWHT_OUT : 0u);
            writer.add_tensor(lp + "ffn.experts.w13", ec,
                              {static_cast<uint64_t>(E), static_cast<uint64_t>(2 * I), static_cast<uint64_t>(H)},
                              all_w13.data(), all_w13.size(), s13, fl13);
            writer.add_tensor(lp + "ffn.experts.w2", ec,
                              {static_cast<uint64_t>(E), static_cast<uint64_t>(H), static_cast<uint64_t>(I)},
                              all_w2.data(), all_w2.size(), s2, fl2);

            double lsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            printf("  [Layer %2d/%d] %s experts (%.2f GB) done in %.1fs\n",
                   l + 1, L, codec_name(ec), (all_w13.size() + all_w2.size()) / 1073741824.0, lsec);
            fflush(stdout);
        }

        // 3. Stream-compress the 2 Engram N-gram tables (384M rows each, O(1) RAM!)
        for (size_t ei = 0; ei < cfg.engram_layer_ids.size(); ++ei) {
            stream_write_engram_table(writer, st, cfg.engram_layer_ids[ei],
                                      cfg.engram_num_embeddings[ei], cfg.engram_head_dim,
                                      rec.compress_engram_fp4);
        }

        // 4. Optional DeepSeek-V4.1 32-layer Vision Encoder + 3x3 Aligner (ROQ_FP8M, ~0.50 GB)
        if (has_vision) {
            DeviceCodebooks empty_cb{};
            write_deepseek_v4_vision_to_roq(writer, st, empty_cb, 0);
        }

        writer.finalize();
        double tot_min = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() / 60.0;
        double fgb = static_cast<double>(fs::file_size(out_path)) / (1024.0 * 1024.0 * 1024.0);
        printf("[DeepSeekV4 Tier: ROQ-%s] COMPLETE: %.2f GiB written in %.1f min -> %s\n",
               rec.suffix.c_str(), fgb, tot_min, out_path.c_str());
        fflush(stdout);
    }
    return 0;
}

} // namespace roq
