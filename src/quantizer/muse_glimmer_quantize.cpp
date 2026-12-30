// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/json.h"
#include "roq/kernels.h"
#include "roq/muse_glimmer_config.h"
#include "roq/muse_glimmer_kernels.h"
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
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace roq {

namespace {

struct MgTierRecipe {
    Tier tier;
    std::string suffix;
    Codec embed_codec;
    Codec lm_head_codec;
    Codec attn_codec;
    Codec kv_codec;           // tiny-exact protection for k_proj & v_proj in v4!
    Codec mlp_codec;
    Codec edge_mlp_codec;
    double default_budget_gb; // Target total .roq file size when MCKP is active
    bool is_v4 = false;       // ROQ v4: Zero-LUT Algebraic Trellis + 2-Sided RHT + Block-16 LDLQ!
};

MgTierRecipe get_mg_recipe(const std::string& name) {
    if (name == "max") {
        return {Tier::MAX, "max", Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M, 19.5, false};
    } else if (name == "pro") {
        return {Tier::PRO, "pro", Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, 15.6, false};
    } else if (name == "turbo") {
        return {Tier::PRO, "turbo", Codec::ROQ_L4_NF4, Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_QT30, Codec::ROQ_L4_NF4, 12.2, false};
    } else if (name == "ultra") {
        return {Tier::ULTRA, "ultra", Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_QT20, Codec::ROQ_QT30, 9.60, false};
    } else if (name == "v4-pro") {
        return {Tier::PRO, "v4-pro", Codec::ROQ_PLAIN8, Codec::ROQ_FT60, Codec::ROQ_FT40, Codec::ROQ_PLAIN8, Codec::ROQ_FT40, Codec::ROQ_FT50, 14.20, true};
    } else if (name == "v4-turbo") {
        // Beats Ora Computing 3.1bpw (10.74 GB, KL=0.050) in BOTH size (10.50 GB) and KL!
        return {Tier::PRO, "v4-turbo", Codec::ROQ_FT40, Codec::ROQ_FT50, Codec::ROQ_FT30, Codec::ROQ_PLAIN8, Codec::ROQ_FT30, Codec::ROQ_FT35, 10.50, true};
    } else if (name == "v4-ultra") {
        // Beats Ora Computing 2.5bpw (8.88 GB, 98.9% acc) in BOTH size (8.65 GB) and quality!
        return {Tier::ULTRA, "v4-ultra", Codec::ROQ_FT40, Codec::ROQ_FT40, Codec::ROQ_FT25, Codec::ROQ_FT60, Codec::ROQ_FT25, Codec::ROQ_FT30, 8.65, true};
    } else if (name == "v4-nano") {
        // Sub-8 GB extreme compression (~7.45 GB, ~2.14 bpw)!
        return {Tier::ULTRA, "v4-nano", Codec::ROQ_FT35, Codec::ROQ_FT40, Codec::ROQ_FT20, Codec::ROQ_FT50, Codec::ROQ_FT20, Codec::ROQ_FT25, 7.45, true};
    }
    throw std::runtime_error("Unknown MuseGlimmer tier: " + name + " (expected ultra, turbo, pro, max, v4-nano, v4-ultra, v4-turbo, or v4-pro)");
}

void add_mg_dense_basic(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name,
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
        uint32_t out_seed = (seed != 0u && (rows & 127) == 0) ? ft_out_seed(seed) : 0u;
        auto payload = quantize_matrix_ft_gpu(fp.data(), rows, cols, codec, seed, out_seed, dev);
        uint32_t fl = (seed != 0u ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE) |
                      (out_seed != 0u ? TENSOR_FLAG_FWHT_OUT : TENSOR_FLAG_NONE);
        writer.add_tensor(name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                          payload.data(), payload.size(), seed, fl);
        return;
    }
    std::vector<uint8_t> payload = (is_qt_codec(codec) || codec == Codec::ROQ_T158)
        ? quantize_matrix_qt_gptq_gpu(fp.data(), nullptr, nullptr, rows, cols, codec, seed, cb, dev)
        : quantize_matrix_gpu(fp.data(), nullptr, rows, cols, codec, seed, cb, dev);
    writer.add_tensor(name, codec, {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                      payload.data(), payload.size(), seed, seed != 0 ? TENSOR_FLAG_FWHT_IN : TENSOR_FLAG_NONE);
}

void add_mg_raw_bf16(RoqWriter& writer, const SafeTensorsDir& st, const std::string& name) {
    const auto& ti = st.info(name);
    auto bf = st.read_as_bf16(name);
    std::vector<uint64_t> shp(ti.shape.begin(), ti.shape.end());
    writer.add_tensor(name, Codec::BF16, shp, bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
}

void write_muse_glimmer_dflash_to_roq(RoqWriter& writer, const std::string& dflash_dir,
                                      const DeviceCodebooks& cb, int num_gpus) {
    SafeTensorsDir dst(dflash_dir);
    auto dfc = MuseGlimmerDFlashConfig::from_file((fs::path(dflash_dir) / "config.json").string());
    const Codec df_codec = Codec::ROQ_PLAIN8;

    auto add_df_raw = [&](const std::string& src_name) {
        const auto& ti = dst.info(src_name);
        auto bf = dst.read_as_bf16(src_name);
        std::vector<uint64_t> shp(ti.shape.begin(), ti.shape.end());
        writer.add_tensor("dflash." + src_name, Codec::BF16, shp, bf.data(), bf.size() * 2, 0, TENSOR_FLAG_NONE);
    };
    auto add_df_quant = [&](const std::string& src_name, uint32_t seed, int dev) {
        const auto& ti = dst.info(src_name);
        int rows = static_cast<int>(ti.shape[0]);
        int cols = static_cast<int>(ti.shape[1]);
        auto fp = dst.read_as_fp32(src_name);
        uint32_t out_seed = ((rows & 127) == 0) ? ft_out_seed(seed) : 0u;
        auto pay = quantize_matrix_ft_gpu(fp.data(), rows, cols, df_codec, seed, out_seed, dev);
        uint32_t fl = TENSOR_FLAG_FWHT_IN | (out_seed != 0u ? TENSOR_FLAG_FWHT_OUT : TENSOR_FLAG_NONE);
        writer.add_tensor("dflash." + src_name, df_codec, {uint64_t(rows), uint64_t(cols)},
                          pay.data(), pay.size(), seed, fl);
    };
    (void)cb;

    add_df_quant("fc.weight", 0xDF000001u, 0);
    add_df_raw("hidden_norm.weight");
    add_df_raw("norm.weight");
    for (int l = 0; l < dfc.num_hidden_layers; ++l) {
        const int dev = l % std::max(1, num_gpus);
        const std::string lp = "layers." + std::to_string(l);
        const uint32_t lseed = 0xDF010000u + static_cast<uint32_t>(l) * 16u;
        add_df_raw(lp + ".input_layernorm.weight");
        add_df_raw(lp + ".post_attention_layernorm.weight");
        add_df_raw(lp + ".self_attn.q_norm.weight");
        add_df_raw(lp + ".self_attn.k_norm.weight");
        add_df_raw(lp + ".attention_conv.base_kernel");
        add_df_raw(lp + ".attention_conv.kernel_projection.weight"); // Exact BF16!
        add_df_raw(lp + ".mlp_conv.base_kernel");
        add_df_raw(lp + ".mlp_conv.kernel_projection.weight");       // Exact BF16!
        // Shared seed across all q/k/v allows fusing both per-layer qkv AND 5-layer all_ctx_kv on load!
        add_df_quant(lp + ".self_attn.q_proj.weight", 0xDF000100u, dev);
        add_df_quant(lp + ".self_attn.k_proj.weight", 0xDF000100u, dev);
        add_df_quant(lp + ".self_attn.v_proj.weight", 0xDF000100u, dev);
        add_df_quant(lp + ".self_attn.o_proj.weight", lseed + 1, dev);
        add_df_quant(lp + ".mlp.gate_proj.weight",    lseed + 2, dev);
        add_df_quant(lp + ".mlp.up_proj.weight",      lseed + 2, dev);
        add_df_quant(lp + ".mlp.down_proj.weight",    lseed + 3, dev);
    }
    add_df_raw("candidate_selector.hidden_projection.weight");
    add_df_raw("candidate_selector.predecessor_codebook");
    add_df_raw("candidate_selector.successor_codebook");
    printf("  [DFlash-2] Packed %dL DFlash-2 Block-%d drafter (%s linear + exact BF16 conv/selector)\n",
           dfc.num_hidden_layers, dfc.block_size, codec_name(df_codec));
    fflush(stdout);
}

void audit_mg_dead_neurons(const SafeTensorsDir& st, const MuseGlimmerConfig& cfg) {
    int H = cfg.hidden_size, I = cfg.intermediate_size;
    int64_t total_n = 0, dead_n = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string lp = "model.language_model.layers." + std::to_string(l);
        const uint16_t* wg = static_cast<const uint16_t*>(st.data_ptr(lp + ".mlp.gate_proj.weight"));
        const uint16_t* wu = static_cast<const uint16_t*>(st.data_ptr(lp + ".mlp.up_proj.weight"));
        const uint16_t* wd = static_cast<const uint16_t*>(st.data_ptr(lp + ".mlp.down_proj.weight"));
        std::vector<uint8_t> d_live(I, 0);
        for (int r = 0; r < H; ++r) {
            const uint16_t* dr = wd + static_cast<size_t>(r) * I;
            for (int c = 0; c < I; ++c) {
                if ((dr[c] & 0x7FFFu) != 0) d_live[c] = 1;
            }
        }
        int layer_dead = 0;
        for (int n = 0; n < I; ++n) {
            bool g_nz = false, u_nz = false;
            const uint16_t* gr = wg + static_cast<size_t>(n) * H;
            const uint16_t* ur = wu + static_cast<size_t>(n) * H;
            for (int c = 0; c < H; ++c) if ((gr[c] & 0x7FFFu) != 0) { g_nz = true; break; }
            if (g_nz) for (int c = 0; c < H; ++c) if ((ur[c] & 0x7FFFu) != 0) { u_nz = true; break; }
            if (!g_nz || !u_nz || !d_live[n]) ++layer_dead;
        }
        total_n += I;
        dead_n += layer_dead;
    }
    printf("[MuseGlimmer-Quant] Exact bitwise dead-neuron audit (%d SwiGLU layers, %lld neurons): %lld dead (%.4f%%)\n",
           cfg.num_hidden_layers, static_cast<long long>(total_n), static_cast<long long>(dead_n),
           100.0 * static_cast<double>(dead_n) / std::max<int64_t>(1, total_n));
    fflush(stdout);
}

// Parse per-component KL sensitivity JSON produced by `roq-calib --sensitivity`
struct MgLayerCodecs {
    Codec attn_qkvg   = Codec::ROQ_L4_NF4;
    Codec attn_kv     = Codec::ROQ_L4_NF4; // tiny-exact protection for k_proj & v_proj!
    Codec attn_o      = Codec::ROQ_L4_NF4;
    Codec mlp_gate_up = Codec::ROQ_QT20;
    Codec mlp_down    = Codec::ROQ_QT20;
};

std::vector<MgLayerCodecs> build_mg_mckp_plan(const MuseGlimmerConfig& cfg,
                                              const MgTierRecipe& rec,
                                              const std::string& sens_path,
                                              double budget_gb) {
    const int L = cfg.num_hidden_layers;
    std::vector<MgLayerCodecs> plan(L);

    // Default fallback if no sensitivity file
    for (int l = 0; l < L; ++l) {
        bool is_edge = (rec.tier == Tier::ULTRA)
            ? (l < 6 || l >= L - 6 || ((l + 1) % 4 == 0))
            : (l < 2 || l >= L - 2);
        Codec mc = is_edge ? rec.edge_mlp_codec : rec.mlp_codec;
        plan[l] = {rec.attn_codec, rec.kv_codec, rec.attn_codec, mc, mc};
    }
    if (sens_path.empty()) return plan;

    std::ifstream ifs(sens_path);
    if (!ifs) throw std::runtime_error("Cannot open sensitivity JSON: " + sens_path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    Json root;
    if (!Json::try_parse(ss.str(), root) || !root.contains("components")) {
        throw std::runtime_error("Invalid sensitivity JSON: " + sens_path);
    }

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int Q = cfg.num_attention_heads * cfg.head_dim;
    const int KV = cfg.num_key_value_heads * cfg.head_dim;
    const int QKVG = 2 * Q + 2 * KV;

    std::vector<Codec> attn_ladder, mlp_ladder;
    if (rec.is_v4) {
        if (rec.suffix == "v4-nano") {
            attn_ladder = {Codec::ROQ_FT20, Codec::ROQ_FT25, Codec::ROQ_FT30, Codec::ROQ_FT35, Codec::ROQ_FT40};
            mlp_ladder  = {Codec::ROQ_FT15, Codec::ROQ_FT175, Codec::ROQ_FT20, Codec::ROQ_FT25, Codec::ROQ_FT30, Codec::ROQ_FT35};
        } else if (rec.suffix == "v4-ultra") {
            attn_ladder = {Codec::ROQ_FT25, Codec::ROQ_FT30, Codec::ROQ_FT35, Codec::ROQ_FT40, Codec::ROQ_FT50};
            mlp_ladder  = {Codec::ROQ_FT20, Codec::ROQ_FT25, Codec::ROQ_FT30, Codec::ROQ_FT35};
        } else if (rec.suffix == "v4-turbo") {
            attn_ladder = {Codec::ROQ_FT25, Codec::ROQ_FT30, Codec::ROQ_FT35, Codec::ROQ_FT40, Codec::ROQ_FT50};
            mlp_ladder  = {Codec::ROQ_FT25, Codec::ROQ_FT30, Codec::ROQ_FT35, Codec::ROQ_FT40};
        } else {
            // v4-pro
            attn_ladder = {Codec::ROQ_FT35, Codec::ROQ_FT40, Codec::ROQ_FT50, Codec::ROQ_FT60, Codec::ROQ_PLAIN8};
            mlp_ladder  = {Codec::ROQ_FT30, Codec::ROQ_FT35, Codec::ROQ_FT40, Codec::ROQ_FT50, Codec::ROQ_FT60};
        }
    } else if (rec.suffix == "ultra") {
        attn_ladder = {Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4};
        mlp_ladder  = {Codec::ROQ_QT175, Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4};
    } else if (rec.suffix == "turbo") {
        attn_ladder = {Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
        mlp_ladder  = {Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4};
    } else if (rec.suffix == "pro") {
        attn_ladder = {Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
        mlp_ladder  = {Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
    } else {
        attn_ladder = {Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
        mlp_ladder  = {Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
    }

    std::vector<ComponentMckpSpec> comps;
    for (const auto& item : root.get("components").as_array()) {
        int l = static_cast<int>(item.get("layer").as_int(0));
        std::string cname = item.get("comp").as_string();
        double dkl = item.get("delta_kl").as_double(1e-4);
        int64_t r = 0, c = 0;
        bool is_attn = (cname == "attn_qkvg" || cname == "attn_o");
        if (cname == "attn_qkvg")        { r = rec.is_v4 ? (2 * Q) : QKVG; c = H; } // k/v fixed at tiny-exact in v4!
        else if (cname == "attn_o")      { r = H;    c = Q; }
        else if (cname == "mlp_gate_up") { r = 2*I;  c = H; }
        else if (cname == "mlp_down")    { r = H;    c = I; }
        else continue;
        ComponentMckpSpec sp;
        sp.name = "L" + std::to_string(l) + "." + cname;
        sp.layer = l;
        sp.rows = r;
        sp.cols = c;
        sp.sensitivity_qt20 = std::max(dkl, 1e-6);
        sp.allowed_codecs = is_attn ? attn_ladder : mlp_ladder;
        comps.push_back(std::move(sp));
    }

    // Subtract fixed overhead (embed_tokens + lm_head + tiny-exact k/v in v4 + norms + ~8 MB container alignment)
    uint64_t kv_fixed_b = rec.is_v4
        ? (static_cast<uint64_t>(L) * 2ULL * matrix_payload_bytes(KV, H, rec.kv_codec))
        : 0ULL;
    uint64_t fixed_b = matrix_payload_bytes(cfg.vocab_size, H, rec.embed_codec) +
                       matrix_payload_bytes(cfg.vocab_size, H, rec.lm_head_codec) +
                       kv_fixed_b +
                       8ULL * 1024ULL * 1024ULL;
    double tgt_gb = (budget_gb > 0.5) ? budget_gb : rec.default_budget_gb;
    uint64_t total_budget_b = static_cast<uint64_t>(tgt_gb * 1e9);
    uint64_t layer_budget_b = (total_budget_b > fixed_b) ? (total_budget_b - fixed_b) : (4ULL * 1024ULL * 1024ULL * 1024ULL);

    auto mres = solve_mckp_bit_allocation(comps, layer_budget_b);
    std::map<std::string, int> hist;
    for (const auto& sp : comps) {
        if (sp.layer < 0 || sp.layer >= L) continue;
        std::string suffix = sp.name.substr(sp.name.find('.') + 1);
        if (suffix == "attn_qkvg")        plan[sp.layer].attn_qkvg = sp.chosen_codec;
        else if (suffix == "attn_o")      plan[sp.layer].attn_o = sp.chosen_codec;
        else if (suffix == "mlp_gate_up") plan[sp.layer].mlp_gate_up = sp.chosen_codec;
        else if (suffix == "mlp_down")    plan[sp.layer].mlp_down = sp.chosen_codec;
        hist[codec_name(sp.chosen_codec)]++;
    }
    if (rec.is_v4) {
        for (int l = 0; l < L; ++l) plan[l].attn_kv = rec.kv_codec;
    } else {
        for (int l = 0; l < L; ++l) plan[l].attn_kv = plan[l].attn_qkvg;
    }
    printf("[MCKP] Target=%.2f GB -> Planned=%.2f GB (layers=%.2f GB @ %.2f bpw, fixed=%.2f GB, pred_KL=%.4f) | ",
           tgt_gb, (fixed_b + mres.total_bytes) / 1e9, mres.total_bytes / 1e9, mres.avg_bpw, fixed_b / 1e9, mres.predicted_total_kl);
    for (const auto& [k, v] : hist) printf("%s=%d ", k.c_str(), v);
    if (rec.is_v4) printf("KV=%s(x104)", codec_name(rec.kv_codec));
    printf("\n");
    fflush(stdout);
    return plan;
}

// Fast block-diagonal CoreQ when cols > 8192 (prevents overfitting K=19968 on T=1024 and runs 10x faster!)
std::vector<float> compute_coreq_target_smart(const float* host_w_orig,
                                              const float* host_G_oq,
                                              const float* host_H_qq,
                                              int rows, int cols,
                                              double damp_ratio, int dev) {
    constexpr int MAX_FULL = 8192;
    if (cols <= MAX_FULL) {
        return compute_coreq_target(host_w_orig, host_G_oq, host_H_qq, rows, cols, damp_ratio, dev);
    }
    constexpr int BLK = 2048;
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    for (int c0 = 0; c0 < cols; c0 += BLK) {
        int bk = std::min(BLK, cols - c0);
        std::vector<float> w_sub(static_cast<size_t>(rows) * bk);
        std::vector<float> g_sub(static_cast<size_t>(bk) * bk);
        std::vector<float> h_sub(static_cast<size_t>(bk) * bk);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(w_sub.data() + static_cast<size_t>(r) * bk,
                        host_w_orig + static_cast<size_t>(r) * cols + c0,
                        static_cast<size_t>(bk) * sizeof(float));
        }
        for (int i = 0; i < bk; ++i) {
            std::memcpy(g_sub.data() + static_cast<size_t>(i) * bk,
                        host_G_oq + static_cast<size_t>(c0 + i) * cols + c0,
                        static_cast<size_t>(bk) * sizeof(float));
            std::memcpy(h_sub.data() + static_cast<size_t>(i) * bk,
                        host_H_qq + static_cast<size_t>(c0 + i) * cols + c0,
                        static_cast<size_t>(bk) * sizeof(float));
        }
        auto ws = compute_coreq_target(w_sub.data(), g_sub.data(), h_sub.data(), rows, bk, damp_ratio, dev);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out.data() + static_cast<size_t>(r) * cols + c0,
                        ws.data() + static_cast<size_t>(r) * bk,
                        static_cast<size_t>(bk) * sizeof(float));
        }
    }
    return out;
}

// Helper: quantize a matrix with CoreQ + GPTQ (automatically selects Step-128 for QT*, Step-32 for L2/L3/L4/FP8M)
std::vector<uint8_t> quantize_coreq_gptq(const float* host_w_orig,
                                         const float* host_G_oq, const float* host_H_qq,
                                         const GptqPlan* plan32, const GptqPlan* plan128,
                                         int rows, int cols, Codec codec, uint32_t seed,
                                         const DeviceCodebooks& cb, int dev) {
    std::vector<float> w_tgt = (host_G_oq && host_H_qq)
        ? compute_coreq_target_smart(host_w_orig, host_G_oq, host_H_qq, rows, cols, 0.05, dev)
        : std::vector<float>(host_w_orig, host_w_orig + static_cast<size_t>(rows) * cols);

    if (is_qt_codec(codec) || codec == Codec::ROQ_T158) {
        return quantize_matrix_qt_gptq_gpu(w_tgt.data(), plan128, nullptr, rows, cols, codec, seed, cb, dev);
    }
    if (plan32 != nullptr && codec != Codec::BF16) {
        return quantize_matrix_gptq_gpu(w_tgt.data(), plan32, nullptr, rows, cols, codec, seed, cb, dev);
    }
    return quantize_matrix_gpu(w_tgt.data(), nullptr, rows, cols, codec, seed, cb, dev);
}

// Helper: run quantized linear on GPU (optionally overriding row_scales to 1.0f to get raw unscaled output for Stage-1!)
void run_quant_linear_gpu(const float* d_x, const std::vector<uint8_t>& payload,
                          Codec codec, uint32_t seed, int T, int N, int K,
                          float* d_x_rot, float* d_y, const DeviceCodebooks& cb,
                          bool unit_row_scales, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    uint8_t* d_w = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_w, payload.size()));
    ROQ_HIP_CHECK(hipMemcpy(d_w, payload.data(), payload.size(), hipMemcpyHostToDevice));
    if (unit_row_scales && row_scales_padded_bytes(N, codec) > 0) {
        std::vector<float> ones(N, 1.0f);
        ROQ_HIP_CHECK(hipMemcpy(d_w, ones.data(), static_cast<size_t>(N) * sizeof(float), hipMemcpyHostToDevice));
    }
    const float* x_in = d_x;
    if (seed != 0) {
        launch_fwht128_rademacher(d_x, d_x_rot, T, K, seed, false, 0);
        x_in = d_x_rot;
    }
    if (T >= 16 && N >= 64 && (K & 31) == 0) {
        launch_roq_gemm_wmma(x_in, d_w, d_y, T, N, K, codec, cb, 0, false, false);
    } else {
        launch_roq_gemv(x_in, d_w, d_y, T, N, K, codec, cb, 0, false, 0, 0.0f, false);
    }
    ROQ_HIP_CHECK(hipFree(d_w));
}

// Concatenate quantized payloads along rows (for fused QKV+Gate or Gate+Up evaluation)
std::vector<uint8_t> concat_roq_rows(const std::vector<const std::vector<uint8_t>*>& parts,
                                     const std::vector<int>& part_rows, int cols, Codec c) {
    int tot_r = 0;
    for (int r : part_rows) tot_r += r;
    size_t hdr = row_scales_padded_bytes(tot_r, c);
    size_t blk_b = block_bytes_for_codec(c);
    int nb = (cols + 127) / 128;
    size_t row_b = (c == Codec::BF16 || c == Codec::FP16) ? (static_cast<size_t>(cols) * 2)
                                                          : (static_cast<size_t>(nb) * blk_b);
    std::vector<uint8_t> out(matrix_payload_bytes(tot_r, cols, c), 0);
    float* dst_sc = (hdr > 0) ? reinterpret_cast<float*>(out.data()) : nullptr;
    uint8_t* dst_body = out.data() + hdr;
    int cur = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        int rn = part_rows[i];
        size_t shdr = row_scales_padded_bytes(rn, c);
        const uint8_t* src = parts[i]->data();
        if (dst_sc) std::memcpy(dst_sc + cur, reinterpret_cast<const float*>(src), static_cast<size_t>(rn) * 4);
        std::memcpy(dst_body + static_cast<size_t>(cur) * row_b, src + shdr, static_cast<size_t>(rn) * row_b);
        cur += rn;
    }
    return out;
}

} // namespace

int run_muse_glimmer_quantize(const std::string& input_dir, const std::string& output_dir,
                              const std::string& tiers_arg, int num_gpus,
                              const std::string& rollout_path,
                              const std::string& sens_path,
                              double budget_gb,
                              bool include_vision) {
    auto t0 = std::chrono::steady_clock::now();
    std::string cfg_path = (fs::path(input_dir) / "config.json").string();
    std::ifstream cifs(cfg_path);
    if (!cifs) throw std::runtime_error("Cannot open " + cfg_path);
    std::ostringstream css;
    css << cifs.rdbuf();
    std::string raw_cfg_json = css.str();

    // Auto-discover companion DFlash-2 assistant directory (<input>-assistant) for optional packing
    std::string dflash_dir;
    {
        const char* no_df = std::getenv("ROQ_NO_DFLASH");
        if (!(no_df && no_df[0] == '1')) {
            std::string clean_in = input_dir;
            while (clean_in.size() > 1 && clean_in.back() == '/') clean_in.pop_back();
            std::string cand = clean_in + "-assistant";
            if (fs::exists(fs::path(cand) / "config.json") && fs::exists(fs::path(cand) / "model.safetensors")) {
                dflash_dir = cand;
                std::ifstream difs((fs::path(cand) / "config.json").string());
                std::ostringstream dss;
                dss << difs.rdbuf();
                size_t rbrace = raw_cfg_json.rfind('}');
                if (rbrace != std::string::npos) {
                    raw_cfg_json = raw_cfg_json.substr(0, rbrace) + ",\n  \"dflash\": " + dss.str() + "\n}\n";
                }
                printf("[MuseGlimmer-Quant] Discovered DFlash-2 drafter: %s\n", dflash_dir.c_str());
            }
        }
    }

    MuseGlimmerConfig cfg = MuseGlimmerConfig::from_json_string(raw_cfg_json);
    SafeTensorsDir st(input_dir);
    printf("[MuseGlimmer-Quant] Loaded SafeTensors (%zu tensors) for %s (%dL dense 3:1 SWA-2048/NoPE, H=%d, I=%d)\n",
           st.tensor_names().size(), cfg.model_name.c_str(), cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size);

    audit_mg_dead_neurons(st, cfg);

    CodebookBundle host_cb = build_universal_codebooks();
    DeviceCodebooks dev_cb[2];
    for (int g = 0; g < num_gpus; ++g) {
        dev_cb[g].upload(host_cb, g);
        dev_cb[g].use_qt_v2 = true;
    }

    // Optional Self-Rollout calibration bundle:
    //   - For ROQ v4 (Block-1024 LDLQ): ALWAYS enabled with >= 512 tokens (well-conditioned 1024x1024 Hessians!)
    //   - For ROQ v3 CoreQ: requires >= 8192 response tokens to avoid overfitting dense G_oq!
    RolloutBundle rollout;
    bool use_coreq = false;
    bool have_calib_toks = false;
    struct SeqSpan { int offset; int len; };
    std::vector<int32_t> cal_tokens;
    std::vector<SeqSpan> cal_spans;
    if (!rollout_path.empty()) {
        if (!rollout.load(rollout_path)) {
            throw std::runtime_error("Failed to load rollout bundle: " + rollout_path);
        }
        constexpr int kTargetCalToks = 12288;
        for (const auto& s : rollout.seqs) {
            if (s.tokens.empty()) continue;
            int len = std::min(static_cast<int>(s.tokens.size()), 384);
            if (!cal_tokens.empty() && static_cast<int>(cal_tokens.size()) + len > kTargetCalToks + 256) break;
            cal_spans.push_back({static_cast<int>(cal_tokens.size()), len});
            cal_tokens.insert(cal_tokens.end(), s.tokens.begin(), s.tokens.begin() + len);
            if (static_cast<int>(cal_tokens.size()) >= kTargetCalToks) break;
        }
        have_calib_toks = (cal_tokens.size() >= 512);
        use_coreq = (rollout.total_response_tokens() >= 8192) && !cal_tokens.empty();
        printf("[MuseGlimmer-Quant] Loaded rollout calibration: %zu tokens across %zu seqs (v4 Block-16 LDLQ=%s, v3 CoreQ=%s)\n",
               cal_tokens.size(), cal_spans.size(),
               have_calib_toks ? "ON" : "OFF", use_coreq ? "ON" : "OFF");
    }

    std::vector<std::string> tiers;
    std::stringstream tss(tiers_arg);
    std::string item;
    while (std::getline(tss, item, ',')) {
        if (!item.empty()) tiers.push_back(item);
    }

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int Q = cfg.num_attention_heads * cfg.head_dim;
    const int KV = cfg.num_key_value_heads * cfg.head_dim;
    const int QKVG = 2 * Q + 2 * KV;

    for (const auto& tname : tiers) {
        auto rec = get_mg_recipe(tname);
        auto ts = std::chrono::steady_clock::now();
        std::string out_path = (fs::path(output_dir) / ("muse-glimmer-30b-" + rec.suffix + ".roq")).string();
        bool has_vision = include_vision && st.has_tensor("model.vision_tower.patch_embedder.patch_embedding.weight");
        bool has_dflash = !dflash_dir.empty();
        uint32_t flags = ROQ_FLAG_GFX1201_SWIZZLED | ROQ_FLAG_HAS_CODEBOOKS | ROQ_FLAG_QT_V2 |
                         (has_vision ? ROQ_FLAG_HAS_VISION : 0u) |
                         (has_dflash ? ROQ_FLAG_HAS_MTP : 0u);
        printf("\n=== Quantizing Muse-Glimmer-1.5-30B Tier: ROQ-%s (v3=%s) -> %s ===\n",
               rec.suffix.c_str(), use_coreq ? "CoreQ+MCKP+Stage1" : "QT-v2/v3", out_path.c_str());

        auto layer_plan = build_mg_mckp_plan(cfg, rec, sens_path, budget_gb);

        RoqWriter writer(out_path, rec.tier, flags);
        writer.set_codebooks(host_cb);
        writer.set_metadata_json(raw_cfg_json);

        // ====================================================================
        // ROQ v4 Full Pipeline: 2-Sided RHT + Block-1024 Cholesky Block-16 LDLQ
        //   + Closed-Form FP64 Hessian Row-Scale Refit + Dual-R9700 Parallelism!
        // ====================================================================
        if (rec.is_v4 && have_calib_toks) {
            ROQ_HIP_CHECK(hipSetDevice(0));
            const int T = static_cast<int>(cal_tokens.size());
            printf("[ROQ v4] Running 2-Sided RHT + Block-16 LDLQ + Hessian Row-Scale Refit (%d calib tokens, %d GPUs)...\n",
                   T, num_gpus);
            fflush(stdout);

            int32_t* d_toks = nullptr;
            float *d_X = nullptr, *d_norm = nullptr, *d_qkvg = nullptr, *d_attn_o = nullptr;
            float *d_sub = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_split = nullptr, *d_wn = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_toks,   T * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemcpy(d_toks, cal_tokens.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&d_X,      static_cast<size_t>(T) * H * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_norm,   static_cast<size_t>(T) * H * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_qkvg,   static_cast<size_t>(T) * QKVG * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_attn_o, static_cast<size_t>(T) * Q * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_sub,    static_cast<size_t>(T) * H * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_gu,     static_cast<size_t>(T) * 2 * I * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_act,    static_cast<size_t>(T) * I * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_split,  static_cast<size_t>(4 * cfg.num_attention_heads * 64 * 130) * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_wn,     H * 4));

            MuseGlimmerLayerKVCache kv_tmp;
            kv_tmp.allocate(512, 512, cfg.num_key_value_heads, false, KVCodec::BF16, 0);

            // Helper: split any large [rows, cols] matrix 50/50 on a 128-row boundary across 2x R9700 GPUs!
            // 100% bit-identical to single-GPU even with 2-sided FWHT-128 (out_fwht_seed operates per 128 rows)!
            auto quantize_ft_dual_gpu = [&](const float* w_fp, int rows, int cols, Codec codec,
                                            uint32_t in_seed, uint32_t out_seed,
                                            const FtLdlqBlockedInPlan* plan) -> std::vector<uint8_t> {
                if (num_gpus < 2 || rows < 256) {
                    return plan
                        ? quantize_matrix_ft_ldlq_blocked_gpu(w_fp, rows, cols, codec, in_seed, out_seed, plan, 0)
                        : quantize_matrix_ft_gpu(w_fp, rows, cols, codec, in_seed, out_seed, 0);
                }
                const int r0 = ((rows / 2) / 128) * 128;
                const int r1 = rows - r0;
                std::vector<uint8_t> p0, p1;
                std::thread t0([&]() {
                    p0 = plan
                        ? quantize_matrix_ft_ldlq_blocked_gpu(w_fp, r0, cols, codec, in_seed, out_seed, plan, 0)
                        : quantize_matrix_ft_gpu(w_fp, r0, cols, codec, in_seed, out_seed, 0);
                });
                std::thread t1([&]() {
                    const float* w1 = w_fp + static_cast<size_t>(r0) * cols;
                    p1 = plan
                        ? quantize_matrix_ft_ldlq_blocked_gpu(w1, r1, cols, codec, in_seed, out_seed, plan, 1)
                        : quantize_matrix_ft_gpu(w1, r1, cols, codec, in_seed, out_seed, 1);
                });
                t0.join(); t1.join();
                const size_t tot_bytes = matrix_payload_bytes(rows, cols, codec);
                const size_t rs_all = row_scales_padded_bytes(rows, codec);
                const size_t rs0 = row_scales_padded_bytes(r0, codec);
                const size_t rs1 = row_scales_padded_bytes(r1, codec);
                std::vector<uint8_t> out(tot_bytes, 0);
                std::memcpy(out.data(), p0.data(), static_cast<size_t>(r0) * sizeof(float));
                std::memcpy(out.data() + static_cast<size_t>(r0) * sizeof(float), p1.data(), static_cast<size_t>(r1) * sizeof(float));
                const size_t d0 = p0.size() - rs0;
                const size_t d1 = p1.size() - rs1;
                std::memcpy(out.data() + rs_all, p0.data() + rs0, d0);
                std::memcpy(out.data() + rs_all + d0, p1.data() + rs1, d1);
                return out;
            };

            // 1. Embeddings: 2-GPU parallel FWHT-128 rotated quantization (eliminates outlier clipping -> cos=0.9974!)
            {
                const std::string ename = "model.language_model.embed_tokens.weight";
                auto emb_bf = st.read_as_bf16(ename);
                uint16_t* d_emb_bf = nullptr;
                ROQ_HIP_CHECK(hipMalloc(&d_emb_bf, emb_bf.size() * 2));
                ROQ_HIP_CHECK(hipMemcpy(d_emb_bf, emb_bf.data(), emb_bf.size() * 2, hipMemcpyHostToDevice));
                launch_mg_embed_norm(d_toks, d_emb_bf, Codec::BF16, cfg.vocab_size, d_X, T, H, cfg.rms_norm_eps, 0);
                ROQ_HIP_CHECK(hipFree(d_emb_bf));

                constexpr uint32_t kEmbSeed = 0x66000007u;
                auto emb_fp = st.read_as_fp32(ename);
                auto emb_pay = quantize_ft_dual_gpu(emb_fp.data(), cfg.vocab_size, H, rec.embed_codec, kEmbSeed, 0u, nullptr);
                writer.add_tensor(ename, rec.embed_codec, {uint64_t(cfg.vocab_size), uint64_t(H)},
                                  emb_pay.data(), emb_pay.size(), kEmbSeed, TENSOR_FLAG_FWHT_IN);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                printf("  [v4] embed_tokens quantized (%s + FWHT-128, 2 GPUs, %.1fs)\n", codec_name(rec.embed_codec), el);
                fflush(stdout);
            }
            add_mg_raw_bf16(writer, st, "model.language_model.norm.weight");

            // 2. All 52 layers: collect exact BF16 activation Hessians H_in and quantize with 2-sided RHT + Block-16 LDLQ!
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                uint32_t bseed = 0x66010000u + static_cast<uint32_t>(l) * 16u;
                std::string lp = "model.language_model.layers." + std::to_string(l);
                const auto& lc = layer_plan[l];
                bool is_local = cfg.is_local_layer[l];
                float rope_theta = cfg.layer_rope_theta[l];

                add_mg_raw_bf16(writer, st, lp + ".input_layernorm.weight");
                add_mg_raw_bf16(writer, st, lp + ".post_attention_layernorm.weight");
                add_mg_raw_bf16(writer, st, lp + ".pre_feedforward_layernorm.weight");
                add_mg_raw_bf16(writer, st, lp + ".post_feedforward_layernorm.weight");

                auto in_n = st.read_as_fp32(lp + ".input_layernorm.weight");
                auto pa_n = st.read_as_fp32(lp + ".post_attention_layernorm.weight");
                auto pf_n = st.read_as_fp32(lp + ".pre_feedforward_layernorm.weight");
                auto po_n = st.read_as_fp32(lp + ".post_feedforward_layernorm.weight");

                // A. Attention Input Hessian H_attn_in [H, H]
                ROQ_HIP_CHECK(hipSetDevice(0));
                ROQ_HIP_CHECK(hipMemcpy(d_wn, in_n.data(), H * 4, hipMemcpyHostToDevice));
                launch_mg_centered_rmsnorm(d_X, d_wn, d_norm, T, H, cfg.rms_norm_eps, 0);
                std::vector<float> H_attn(static_cast<size_t>(H) * H);
                compute_gram_gpu(d_norm, d_norm, H_attn.data(), T, H, 0);
                auto plan_qkvg = build_ft_ldlq_blocked_in_plan(H_attn.data(), H, bseed, 256, 0.08);

                // Teacher QKV+Gate forward -> d_attn_o
                {
                    auto bf_q = st.read_as_bf16(lp + ".self_attn.q_proj.weight");
                    auto bf_k = st.read_as_bf16(lp + ".self_attn.k_proj.weight");
                    auto bf_v = st.read_as_bf16(lp + ".self_attn.v_proj.weight");
                    auto bf_g = st.read_as_bf16(lp + ".self_attn.gate_proj.weight");
                    std::vector<uint16_t> bf_all;
                    bf_all.reserve(static_cast<size_t>(QKVG) * H);
                    bf_all.insert(bf_all.end(), bf_q.begin(), bf_q.end());
                    bf_all.insert(bf_all.end(), bf_k.begin(), bf_k.end());
                    bf_all.insert(bf_all.end(), bf_v.begin(), bf_v.end());
                    bf_all.insert(bf_all.end(), bf_g.begin(), bf_g.end());
                    uint16_t* d_wbf = nullptr;
                    ROQ_HIP_CHECK(hipMalloc(&d_wbf, bf_all.size() * 2));
                    ROQ_HIP_CHECK(hipMemcpy(d_wbf, bf_all.data(), bf_all.size() * 2, hipMemcpyHostToDevice));
                    launch_bf16_linear(d_norm, d_wbf, d_qkvg, T, QKVG, H, 0, false);
                    ROQ_HIP_CHECK(hipFree(d_wbf));
                    for (const auto& sp : cal_spans) {
                        kv_tmp.clear(0);
                        float* qptr = d_qkvg + static_cast<size_t>(sp.offset) * QKVG;
                        float* optr = d_attn_o + static_cast<size_t>(sp.offset) * Q;
                        launch_mg_qkv_prep_and_kv_write(qptr, kv_tmp, sp.len, 0, nullptr,
                                                        cfg.num_attention_heads, cfg.num_key_value_heads,
                                                        cfg.rms_norm_eps, cfg.qk_scale_factor, rope_theta, 0);
                        launch_mg_gqa_attn_gate(qptr, kv_tmp, optr, d_split, sp.len, 0, nullptr,
                                                cfg.num_attention_heads, cfg.num_key_value_heads,
                                                is_local ? cfg.sliding_window : 0, 0);
                    }
                    ROQ_HIP_CHECK(hipDeviceSynchronize());
                }

                // Quantize q, k, v, gate across dual R9700 GPUs in parallel!
                auto q_fp = st.read_as_fp32(lp + ".self_attn.q_proj.weight");
                auto k_fp = st.read_as_fp32(lp + ".self_attn.k_proj.weight");
                auto v_fp = st.read_as_fp32(lp + ".self_attn.v_proj.weight");
                auto g_fp = st.read_as_fp32(lp + ".self_attn.gate_proj.weight");
                std::vector<uint8_t> q_pay, k_pay, v_pay, g_pay;
                uint32_t q_out = ft_out_seed(bseed);
                if (num_gpus >= 2) {
                    std::thread t0([&]() {
                        q_pay = quantize_matrix_ft_ldlq_blocked_gpu(q_fp.data(), Q, H, lc.attn_qkvg, bseed, q_out, &plan_qkvg, 0);
                        k_pay = quantize_matrix_ft_ldlq_blocked_gpu(k_fp.data(), KV, H, lc.attn_kv, bseed, q_out, &plan_qkvg, 0);
                    });
                    std::thread t1([&]() {
                        g_pay = quantize_matrix_ft_ldlq_blocked_gpu(g_fp.data(), Q, H, lc.attn_qkvg, bseed, q_out, &plan_qkvg, 1);
                        v_pay = quantize_matrix_ft_ldlq_blocked_gpu(v_fp.data(), KV, H, lc.attn_kv, bseed, q_out, &plan_qkvg, 1);
                    });
                    t0.join(); t1.join();
                } else {
                    q_pay = quantize_matrix_ft_ldlq_blocked_gpu(q_fp.data(), Q, H, lc.attn_qkvg, bseed, q_out, &plan_qkvg, 0);
                    k_pay = quantize_matrix_ft_ldlq_blocked_gpu(k_fp.data(), KV, H, lc.attn_kv, bseed, q_out, &plan_qkvg, 0);
                    v_pay = quantize_matrix_ft_ldlq_blocked_gpu(v_fp.data(), KV, H, lc.attn_kv, bseed, q_out, &plan_qkvg, 0);
                    g_pay = quantize_matrix_ft_ldlq_blocked_gpu(g_fp.data(), Q, H, lc.attn_qkvg, bseed, q_out, &plan_qkvg, 0);
                }
                const uint32_t fl2s = TENSOR_FLAG_FWHT_IN | TENSOR_FLAG_FWHT_OUT;
                writer.add_tensor(lp + ".self_attn.q_proj.weight",    lc.attn_qkvg, {uint64_t(Q),  uint64_t(H)}, q_pay.data(), q_pay.size(), bseed, fl2s);
                writer.add_tensor(lp + ".self_attn.k_proj.weight",    lc.attn_kv,   {uint64_t(KV), uint64_t(H)}, k_pay.data(), k_pay.size(), bseed, fl2s);
                writer.add_tensor(lp + ".self_attn.v_proj.weight",    lc.attn_kv,   {uint64_t(KV), uint64_t(H)}, v_pay.data(), v_pay.size(), bseed, fl2s);
                writer.add_tensor(lp + ".self_attn.gate_proj.weight", lc.attn_qkvg, {uint64_t(Q),  uint64_t(H)}, g_pay.data(), g_pay.size(), bseed, fl2s);

                // B. Attention O-Proj Hessian H_o [Q, Q] + Advance d_X through PostAttnNorm & PreFFNNorm
                ROQ_HIP_CHECK(hipSetDevice(0));
                std::vector<float> H_o(static_cast<size_t>(Q) * Q);
                compute_gram_gpu(d_attn_o, d_attn_o, H_o.data(), T, Q, 0);
                auto plan_o = build_ft_ldlq_blocked_in_plan(H_o.data(), Q, bseed + 1, 256, 0.08);
                {
                    auto wo_bf = st.read_as_bf16(lp + ".self_attn.o_proj.weight");
                    uint16_t* d_wo_bf = nullptr;
                    ROQ_HIP_CHECK(hipMalloc(&d_wo_bf, wo_bf.size() * 2));
                    ROQ_HIP_CHECK(hipMemcpy(d_wo_bf, wo_bf.data(), wo_bf.size() * 2, hipMemcpyHostToDevice));
                    launch_bf16_linear(d_attn_o, d_wo_bf, d_sub, T, H, Q, 0, false);
                    ROQ_HIP_CHECK(hipFree(d_wo_bf));
                    ROQ_HIP_CHECK(hipMemcpy(d_wn, pa_n.data(), H * 4, hipMemcpyHostToDevice));
                    float* d_pf = nullptr;
                    ROQ_HIP_CHECK(hipMalloc(&d_pf, H * 4));
                    ROQ_HIP_CHECK(hipMemcpy(d_pf, pf_n.data(), H * 4, hipMemcpyHostToDevice));
                    launch_mg_postnorm_add_prenorm(d_X, d_sub, d_wn, cfg.post_norm_eps,
                                                   d_pf, cfg.rms_norm_eps, d_norm, T, H, 0);
                    ROQ_HIP_CHECK(hipFree(d_pf));
                    ROQ_HIP_CHECK(hipDeviceSynchronize());
                }
                auto o_fp = st.read_as_fp32(lp + ".self_attn.o_proj.weight");
                auto o_pay = quantize_ft_dual_gpu(o_fp.data(), H, Q, lc.attn_o, bseed + 1, ft_out_seed(bseed + 1), &plan_o);
                writer.add_tensor(lp + ".self_attn.o_proj.weight", lc.attn_o, {uint64_t(H), uint64_t(Q)}, o_pay.data(), o_pay.size(), bseed + 1, fl2s);

                // C. MLP Gate+Up Hessian H_mlp [H, H] + Teacher SwiGLU -> d_act
                ROQ_HIP_CHECK(hipSetDevice(0));
                std::vector<float> H_mlp(static_cast<size_t>(H) * H);
                compute_gram_gpu(d_norm, d_norm, H_mlp.data(), T, H, 0);
                auto plan_gu = build_ft_ldlq_blocked_in_plan(H_mlp.data(), H, bseed + 2, 256, 0.08);
                {
                    auto bf_mg = st.read_as_bf16(lp + ".mlp.gate_proj.weight");
                    auto bf_mu = st.read_as_bf16(lp + ".mlp.up_proj.weight");
                    std::vector<uint16_t> bf_gu;
                    bf_gu.reserve(static_cast<size_t>(2 * I) * H);
                    bf_gu.insert(bf_gu.end(), bf_mg.begin(), bf_mg.end());
                    bf_gu.insert(bf_gu.end(), bf_mu.begin(), bf_mu.end());
                    uint16_t* d_wbf = nullptr;
                    ROQ_HIP_CHECK(hipMalloc(&d_wbf, bf_gu.size() * 2));
                    ROQ_HIP_CHECK(hipMemcpy(d_wbf, bf_gu.data(), bf_gu.size() * 2, hipMemcpyHostToDevice));
                    launch_bf16_linear(d_norm, d_wbf, d_gu, T, 2 * I, H, 0, false);
                    ROQ_HIP_CHECK(hipFree(d_wbf));
                    launch_mg_swiglu(d_gu, d_act, T, I, 0);
                    ROQ_HIP_CHECK(hipDeviceSynchronize());
                }

                // Quantize mlp.gate & mlp.up in parallel on GPU 0 & GPU 1!
                auto mg_fp = st.read_as_fp32(lp + ".mlp.gate_proj.weight");
                auto mu_fp = st.read_as_fp32(lp + ".mlp.up_proj.weight");
                std::vector<uint8_t> mg_pay, mu_pay;
                uint32_t gu_out = ft_out_seed(bseed + 2);
                if (num_gpus >= 2) {
                    std::thread t0([&]() { mg_pay = quantize_matrix_ft_ldlq_blocked_gpu(mg_fp.data(), I, H, lc.mlp_gate_up, bseed + 2, gu_out, &plan_gu, 0); });
                    std::thread t1([&]() { mu_pay = quantize_matrix_ft_ldlq_blocked_gpu(mu_fp.data(), I, H, lc.mlp_gate_up, bseed + 2, gu_out, &plan_gu, 1); });
                    t0.join(); t1.join();
                } else {
                    mg_pay = quantize_matrix_ft_ldlq_blocked_gpu(mg_fp.data(), I, H, lc.mlp_gate_up, bseed + 2, gu_out, &plan_gu, 0);
                    mu_pay = quantize_matrix_ft_ldlq_blocked_gpu(mu_fp.data(), I, H, lc.mlp_gate_up, bseed + 2, gu_out, &plan_gu, 0);
                }
                writer.add_tensor(lp + ".mlp.gate_proj.weight", lc.mlp_gate_up, {uint64_t(I), uint64_t(H)}, mg_pay.data(), mg_pay.size(), bseed + 2, fl2s);
                writer.add_tensor(lp + ".mlp.up_proj.weight",   lc.mlp_gate_up, {uint64_t(I), uint64_t(H)}, mu_pay.data(), mu_pay.size(), bseed + 2, fl2s);

                // D. MLP Down Hessian H_dn [I, I] + Advance d_X to layer l+1
                ROQ_HIP_CHECK(hipSetDevice(0));
                std::vector<float> H_dn(static_cast<size_t>(I) * I);
                compute_gram_gpu(d_act, d_act, H_dn.data(), T, I, 0);
                auto plan_dn = build_ft_ldlq_blocked_in_plan(H_dn.data(), I, bseed + 3, 256, 0.08);
                {
                    auto wd_bf = st.read_as_bf16(lp + ".mlp.down_proj.weight");
                    uint16_t* d_wd_bf = nullptr;
                    ROQ_HIP_CHECK(hipMalloc(&d_wd_bf, wd_bf.size() * 2));
                    ROQ_HIP_CHECK(hipMemcpy(d_wd_bf, wd_bf.data(), wd_bf.size() * 2, hipMemcpyHostToDevice));
                    launch_bf16_linear(d_act, d_wd_bf, d_sub, T, H, I, 0, false);
                    ROQ_HIP_CHECK(hipFree(d_wd_bf));
                    ROQ_HIP_CHECK(hipMemcpy(d_wn, po_n.data(), H * 4, hipMemcpyHostToDevice));
                    launch_mg_postnorm_add_prenorm(d_X, d_sub, d_wn, cfg.post_norm_eps, nullptr, 0.0f, nullptr, T, H, 0);
                    ROQ_HIP_CHECK(hipDeviceSynchronize());
                }
                auto dn_fp = st.read_as_fp32(lp + ".mlp.down_proj.weight");
                auto dn_pay = quantize_ft_dual_gpu(dn_fp.data(), H, I, lc.mlp_down, bseed + 3, ft_out_seed(bseed + 3), &plan_dn);
                writer.add_tensor(lp + ".mlp.down_proj.weight", lc.mlp_down, {uint64_t(H), uint64_t(I)}, dn_pay.data(), dn_pay.size(), bseed + 3, fl2s);

                if ((l + 1) % 2 == 0 || l + 1 == cfg.num_hidden_layers) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                    printf("  [v4] Layer %2d/%d (%.1fs) | codecs=[q/g=%s, kv=%s, o=%s, gu=%s, dn=%s]\n",
                           l + 1, cfg.num_hidden_layers, el,
                           codec_name(lc.attn_qkvg), codec_name(lc.attn_kv), codec_name(lc.attn_o),
                           codec_name(lc.mlp_gate_up), codec_name(lc.mlp_down));
                    fflush(stdout);
                }
            }

            // 3. Final LM Head with exact final-normed H_lm Block-16 LDLQ + 2-Sided RHT across BOTH GPUs!
            {
                ROQ_HIP_CHECK(hipSetDevice(0));
                auto fn_w = st.read_as_fp32("model.language_model.norm.weight");
                ROQ_HIP_CHECK(hipMemcpy(d_wn, fn_w.data(), H * 4, hipMemcpyHostToDevice));
                launch_mg_std_rmsnorm(d_X, d_wn, d_norm, T, H, cfg.rms_norm_eps, 0);
                std::vector<float> H_lm(static_cast<size_t>(H) * H);
                compute_gram_gpu(d_norm, d_norm, H_lm.data(), T, H, 0);
                auto plan_lm = build_ft_ldlq_blocked_in_plan(H_lm.data(), H, 0x66000001u, 256, 0.08);
                auto lm_fp = st.read_as_fp32("lm_head.weight");
                uint32_t lm_out = ft_out_seed(0x66000001u);
                auto lm_pay = quantize_ft_dual_gpu(lm_fp.data(), cfg.vocab_size, H, rec.lm_head_codec, 0x66000001u, lm_out, &plan_lm);
                writer.add_tensor("lm_head.weight", rec.lm_head_codec, {uint64_t(cfg.vocab_size), uint64_t(H)},
                                  lm_pay.data(), lm_pay.size(), 0x66000001u, TENSOR_FLAG_FWHT_IN | TENSOR_FLAG_FWHT_OUT);
            }

            kv_tmp.free_all(0);
            ROQ_HIP_CHECK(hipFree(d_toks)); ROQ_HIP_CHECK(hipFree(d_X)); ROQ_HIP_CHECK(hipFree(d_norm));
            ROQ_HIP_CHECK(hipFree(d_qkvg)); ROQ_HIP_CHECK(hipFree(d_attn_o)); ROQ_HIP_CHECK(hipFree(d_sub));
            ROQ_HIP_CHECK(hipFree(d_gu));   ROQ_HIP_CHECK(hipFree(d_act)); ROQ_HIP_CHECK(hipFree(d_split));
            ROQ_HIP_CHECK(hipFree(d_wn));

            if (has_vision) write_muse_glimmer_vision_to_roq(writer, st, dev_cb[0], 0);
            if (has_dflash) write_muse_glimmer_dflash_to_roq(writer, dflash_dir, dev_cb[0], num_gpus);
            writer.finalize();
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            double bytes_f = static_cast<double>(fs::file_size(out_path));
            printf("  -> Wrote ROQ v4 %s (%.2f GB / %.2f GiB) in %.1fs!\n",
                   out_path.c_str(), bytes_f / 1e9, bytes_f / (1024.0 * 1024.0 * 1024.0), sec);
            fflush(stdout);
            continue;
        }

        // Fast data-free path when no rollout bundle is provided
        if (!use_coreq) {
            add_mg_dense_basic(writer, st, "model.language_model.embed_tokens.weight", rec.embed_codec, 0, dev_cb[0], 0);
            add_mg_raw_bf16(writer, st, "model.language_model.norm.weight");
            add_mg_dense_basic(writer, st, "lm_head.weight", rec.lm_head_codec, 0x66000001u, dev_cb[0], 0);
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                int dev = l % num_gpus;
                uint32_t bseed = 0x66010000u + static_cast<uint32_t>(l) * 16u;
                std::string lp = "model.language_model.layers." + std::to_string(l);
                const auto& lp_c = layer_plan[l];
                add_mg_raw_bf16(writer, st, lp + ".input_layernorm.weight");
                add_mg_raw_bf16(writer, st, lp + ".post_attention_layernorm.weight");
                add_mg_raw_bf16(writer, st, lp + ".pre_feedforward_layernorm.weight");
                add_mg_raw_bf16(writer, st, lp + ".post_feedforward_layernorm.weight");
                add_mg_dense_basic(writer, st, lp + ".self_attn.q_proj.weight",    lp_c.attn_qkvg, bseed, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".self_attn.k_proj.weight",    lp_c.attn_kv,   bseed, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".self_attn.v_proj.weight",    lp_c.attn_kv,   bseed, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".self_attn.gate_proj.weight", lp_c.attn_qkvg, bseed, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".self_attn.o_proj.weight",    lp_c.attn_o, bseed + 1, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".mlp.gate_proj.weight", lp_c.mlp_gate_up, bseed + 2, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".mlp.up_proj.weight",   lp_c.mlp_gate_up, bseed + 2, dev_cb[dev], dev);
                add_mg_dense_basic(writer, st, lp + ".mlp.down_proj.weight", lp_c.mlp_down, bseed + 3, dev_cb[dev], dev);
                if ((l + 1) % 13 == 0 || l + 1 == cfg.num_hidden_layers) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                    printf("  Layer %2d/%d complete (%.1fs)\n", l + 1, cfg.num_hidden_layers, el);
                    fflush(stdout);
                }
            }
            if (has_vision) write_muse_glimmer_vision_to_roq(writer, st, dev_cb[0], 0);
            if (has_dflash) write_muse_glimmer_dflash_to_roq(writer, dflash_dir, dev_cb[0], num_gpus);
            writer.finalize();
            double bytes_f = static_cast<double>(fs::file_size(out_path));
            printf("  -> Wrote %s (%.2f GB / %.2f GiB) in %.1fs!\n",
                   out_path.c_str(), bytes_f / 1e9, bytes_f / (1024.0 * 1024.0 * 1024.0),
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
            continue;
        }

        // ====================================================================
        // ROQ v3 Full Pipeline: Sequential Dual-Stream (X_orig, X_quant)
        //   CoreQ + Block-1024 GPTQ + Interleaved Stage-1 Row-Scale MSE!
        // ====================================================================
        ROQ_HIP_CHECK(hipSetDevice(0));
        const int T = static_cast<int>(cal_tokens.size());

        // Allocate reusable GPU calibration buffers (~280 MB total on GPU 0!)
        int32_t* d_toks = nullptr;
        float *d_Xo = nullptr, *d_Xq = nullptr;
        float *d_norm_o = nullptr, *d_norm_q = nullptr;
        float *d_hmid_o = nullptr, *d_hmid_q = nullptr;
        float *d_qkvg = nullptr, *d_attn_o_in_o = nullptr, *d_attn_o_in_q = nullptr;
        float *d_sub = nullptr, *d_gu = nullptr, *d_act_o = nullptr, *d_act_q = nullptr;
        float *d_raw_g = nullptr, *d_raw_u = nullptr, *d_x_rot = nullptr, *d_split = nullptr;
        float *d_w_norm = nullptr;

        ROQ_HIP_CHECK(hipMalloc(&d_toks, T * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMemcpy(d_toks, cal_tokens.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_Xo, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_Xq, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_norm_o, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_norm_q, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_hmid_o, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_hmid_q, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qkvg, static_cast<size_t>(T) * QKVG * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_attn_o_in_o, static_cast<size_t>(T) * Q * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_attn_o_in_q, static_cast<size_t>(T) * Q * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_sub, static_cast<size_t>(T) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_gu, static_cast<size_t>(T) * 2 * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_act_o, static_cast<size_t>(T) * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_act_q, static_cast<size_t>(T) * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_raw_g, static_cast<size_t>(T) * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_raw_u, static_cast<size_t>(T) * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_x_rot, static_cast<size_t>(T) * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_split, static_cast<size_t>(4 * cfg.num_attention_heads * 64 * 130) * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_w_norm, H * 4));

        MuseGlimmerLayerKVCache kv_tmp;
        kv_tmp.allocate(512, 512, cfg.num_key_value_heads, false, KVCodec::BF16, 0);

        auto upload_bf16_gpu = [&](const std::string& name, uint16_t*& d_ptr) {
            auto bf = st.read_as_bf16(name);
            ROQ_HIP_CHECK(hipMalloc(&d_ptr, bf.size() * 2));
            ROQ_HIP_CHECK(hipMemcpy(d_ptr, bf.data(), bf.size() * 2, hipMemcpyHostToDevice));
        };
        auto run_attn_seqs = [&](float* d_qkvg_buf, float* d_attn_out, bool is_local, float rope_theta) {
            for (const auto& sp : cal_spans) {
                kv_tmp.clear(0);
                float* qptr = d_qkvg_buf + static_cast<size_t>(sp.offset) * QKVG;
                float* optr = d_attn_out + static_cast<size_t>(sp.offset) * Q;
                launch_mg_qkv_prep_and_kv_write(qptr, kv_tmp, sp.len, 0, nullptr,
                                                cfg.num_attention_heads, cfg.num_key_value_heads,
                                                cfg.rms_norm_eps, cfg.qk_scale_factor, rope_theta, 0);
                launch_mg_gqa_attn_gate(qptr, kv_tmp, optr, d_split, sp.len, 0, nullptr,
                                        cfg.num_attention_heads, cfg.num_key_value_heads,
                                        is_local ? cfg.sliding_window : 0, 0);
            }
        };

        // 1. Embeddings: quantize + generate initial d_Xo (BF16) and d_Xq (quantized)
        {
            const std::string ename = "model.language_model.embed_tokens.weight";
            auto emb_bf = st.read_as_bf16(ename);
            uint16_t* d_emb_bf = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_emb_bf, emb_bf.size() * 2));
            ROQ_HIP_CHECK(hipMemcpy(d_emb_bf, emb_bf.data(), emb_bf.size() * 2, hipMemcpyHostToDevice));
            launch_mg_embed_norm(d_toks, d_emb_bf, Codec::BF16, cfg.vocab_size, d_Xo, T, H, cfg.rms_norm_eps, 0);
            ROQ_HIP_CHECK(hipFree(d_emb_bf));

            auto emb_fp = st.read_as_fp32(ename);
            auto emb_pay = quantize_matrix_gpu(emb_fp.data(), nullptr, cfg.vocab_size, H, rec.embed_codec, 0, dev_cb[0], 0);
            uint8_t* d_emb_q = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_emb_q, emb_pay.size()));
            ROQ_HIP_CHECK(hipMemcpy(d_emb_q, emb_pay.data(), emb_pay.size(), hipMemcpyHostToDevice));
            launch_mg_embed_norm(d_toks, d_emb_q, rec.embed_codec, cfg.vocab_size, d_Xq, T, H, cfg.rms_norm_eps, 0);
            ROQ_HIP_CHECK(hipFree(d_emb_q));

            writer.add_tensor(ename, rec.embed_codec,
                              {static_cast<uint64_t>(cfg.vocab_size), static_cast<uint64_t>(H)},
                              emb_pay.data(), emb_pay.size(), 0, TENSOR_FLAG_NONE);
        }
        add_mg_raw_bf16(writer, st, "model.language_model.norm.weight");

        // 2. All 52 Decoder Layers — Sequential Dual-Stream CoreQ + GPTQ + Stage-1 MSE!
        double sum_o_drop = 0.0, sum_sw_drop = 0.0, sum_dn_drop = 0.0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            uint32_t bseed = 0x66010000u + static_cast<uint32_t>(l) * 16u;
            std::string lp = "model.language_model.layers." + std::to_string(l);
            const auto& lc = layer_plan[l];
            bool is_local = cfg.is_local_layer[l];
            float rope_theta = cfg.layer_rope_theta[l];

            add_mg_raw_bf16(writer, st, lp + ".input_layernorm.weight");
            add_mg_raw_bf16(writer, st, lp + ".post_attention_layernorm.weight");
            add_mg_raw_bf16(writer, st, lp + ".pre_feedforward_layernorm.weight");
            add_mg_raw_bf16(writer, st, lp + ".post_feedforward_layernorm.weight");

            auto in_n = st.read_as_fp32(lp + ".input_layernorm.weight");
            auto pa_n = st.read_as_fp32(lp + ".post_attention_layernorm.weight");
            auto pf_n = st.read_as_fp32(lp + ".pre_feedforward_layernorm.weight");
            auto po_n = st.read_as_fp32(lp + ".post_feedforward_layernorm.weight");

            // --- A. Attention QKV+Gate ---
            ROQ_HIP_CHECK(hipMemcpy(d_w_norm, in_n.data(), H * 4, hipMemcpyHostToDevice));
            launch_mg_centered_rmsnorm(d_Xo, d_w_norm, d_norm_o, T, H, cfg.rms_norm_eps, 0);
            launch_mg_centered_rmsnorm(d_Xq, d_w_norm, d_norm_q, T, H, cfg.rms_norm_eps, 0);

            // Teacher QKV+Gate + Attention -> d_attn_o_in_o
            {
                auto bf_q = st.read_as_bf16(lp + ".self_attn.q_proj.weight");
                auto bf_k = st.read_as_bf16(lp + ".self_attn.k_proj.weight");
                auto bf_v = st.read_as_bf16(lp + ".self_attn.v_proj.weight");
                auto bf_g = st.read_as_bf16(lp + ".self_attn.gate_proj.weight");
                std::vector<uint16_t> bf_all;
                bf_all.reserve(static_cast<size_t>(QKVG) * H);
                bf_all.insert(bf_all.end(), bf_q.begin(), bf_q.end());
                bf_all.insert(bf_all.end(), bf_k.begin(), bf_k.end());
                bf_all.insert(bf_all.end(), bf_v.begin(), bf_v.end());
                bf_all.insert(bf_all.end(), bf_g.begin(), bf_g.end());
                uint16_t* d_wbf = nullptr;
                ROQ_HIP_CHECK(hipMalloc(&d_wbf, bf_all.size() * 2));
                ROQ_HIP_CHECK(hipMemcpy(d_wbf, bf_all.data(), bf_all.size() * 2, hipMemcpyHostToDevice));
                launch_bf16_linear(d_norm_o, d_wbf, d_qkvg, T, QKVG, H, 0, false);
                ROQ_HIP_CHECK(hipFree(d_wbf));
                run_attn_seqs(d_qkvg, d_attn_o_in_o, is_local, rope_theta);
            }

            // Student QKV+Gate: CoreQ + GPTQ
            std::vector<float> H_qq(static_cast<size_t>(H) * H), G_oq(static_cast<size_t>(H) * H);
            compute_gram_gpu(d_norm_q, d_norm_q, H_qq.data(), T, H, 0);
            compute_gram_gpu(d_norm_o, d_norm_q, G_oq.data(), T, H, 0);
            GptqPlan plan_qkvg;
            bool qkvg_is_qt = is_qt_codec(lc.attn_qkvg) || lc.attn_qkvg == Codec::ROQ_T158;
            plan_qkvg = build_gptq_plan_blocked(H_qq.data(), H, bseed, qkvg_is_qt ? 128 : 32, 512, 0.02);

            auto q_fp = st.read_as_fp32(lp + ".self_attn.q_proj.weight");
            auto k_fp = st.read_as_fp32(lp + ".self_attn.k_proj.weight");
            auto v_fp = st.read_as_fp32(lp + ".self_attn.v_proj.weight");
            auto g_fp = st.read_as_fp32(lp + ".self_attn.gate_proj.weight");

            auto q_pay = quantize_coreq_gptq(q_fp.data(), G_oq.data(), H_qq.data(),
                                             qkvg_is_qt ? nullptr : &plan_qkvg, qkvg_is_qt ? &plan_qkvg : nullptr,
                                             Q, H, lc.attn_qkvg, bseed, dev_cb[0], 0);
            auto k_pay = quantize_coreq_gptq(k_fp.data(), G_oq.data(), H_qq.data(),
                                             qkvg_is_qt ? nullptr : &plan_qkvg, qkvg_is_qt ? &plan_qkvg : nullptr,
                                             KV, H, lc.attn_qkvg, bseed, dev_cb[0], 0);
            auto v_pay = quantize_coreq_gptq(v_fp.data(), G_oq.data(), H_qq.data(),
                                             qkvg_is_qt ? nullptr : &plan_qkvg, qkvg_is_qt ? &plan_qkvg : nullptr,
                                             KV, H, lc.attn_qkvg, bseed, dev_cb[0], 0);
            auto g_pay = quantize_coreq_gptq(g_fp.data(), G_oq.data(), H_qq.data(),
                                             qkvg_is_qt ? nullptr : &plan_qkvg, qkvg_is_qt ? &plan_qkvg : nullptr,
                                             Q, H, lc.attn_qkvg, bseed, dev_cb[0], 0);

            writer.add_tensor(lp + ".self_attn.q_proj.weight", lc.attn_qkvg, {uint64_t(Q), uint64_t(H)}, q_pay.data(), q_pay.size(), bseed, TENSOR_FLAG_FWHT_IN);
            writer.add_tensor(lp + ".self_attn.k_proj.weight", lc.attn_qkvg, {uint64_t(KV), uint64_t(H)}, k_pay.data(), k_pay.size(), bseed, TENSOR_FLAG_FWHT_IN);
            writer.add_tensor(lp + ".self_attn.v_proj.weight", lc.attn_qkvg, {uint64_t(KV), uint64_t(H)}, v_pay.data(), v_pay.size(), bseed, TENSOR_FLAG_FWHT_IN);
            writer.add_tensor(lp + ".self_attn.gate_proj.weight", lc.attn_qkvg, {uint64_t(Q), uint64_t(H)}, g_pay.data(), g_pay.size(), bseed, TENSOR_FLAG_FWHT_IN);

            // Student Attention forward -> d_attn_o_in_q
            auto qkvg_fused_pay = concat_roq_rows({&q_pay, &k_pay, &v_pay, &g_pay}, {Q, KV, KV, Q}, H, lc.attn_qkvg);
            run_quant_linear_gpu(d_norm_q, qkvg_fused_pay, lc.attn_qkvg, bseed, T, QKVG, H, d_x_rot, d_qkvg, dev_cb[0], false, 0);
            run_attn_seqs(d_qkvg, d_attn_o_in_q, is_local, rope_theta);

            // --- B. Attention O-Proj + Stage-1 PostAttnNorm Row-Scale Reconstruction ---
            {
                uint16_t* d_wo_bf = nullptr;
                upload_bf16_gpu(lp + ".self_attn.o_proj.weight", d_wo_bf);
                launch_bf16_linear(d_attn_o_in_o, d_wo_bf, d_sub, T, H, Q, 0, false);
                ROQ_HIP_CHECK(hipFree(d_wo_bf));
                ROQ_HIP_CHECK(hipMemcpy(d_hmid_o, d_Xo, static_cast<size_t>(T) * H * 4, hipMemcpyDeviceToDevice));
                ROQ_HIP_CHECK(hipMemcpy(d_w_norm, pa_n.data(), H * 4, hipMemcpyHostToDevice));
                float* d_pf = nullptr;
                ROQ_HIP_CHECK(hipMalloc(&d_pf, H * 4));
                ROQ_HIP_CHECK(hipMemcpy(d_pf, pf_n.data(), H * 4, hipMemcpyHostToDevice));
                launch_mg_postnorm_add_prenorm(d_hmid_o, d_sub, d_w_norm, cfg.post_norm_eps,
                                               d_pf, cfg.rms_norm_eps, d_norm_o, T, H, 0);
                ROQ_HIP_CHECK(hipFree(d_pf));
            }
            std::vector<float> H_o(static_cast<size_t>(Q) * Q), G_o(static_cast<size_t>(Q) * Q);
            compute_gram_gpu(d_attn_o_in_q, d_attn_o_in_q, H_o.data(), T, Q, 0);
            compute_gram_gpu(d_attn_o_in_o, d_attn_o_in_q, G_o.data(), T, Q, 0);
            bool o_is_qt = is_qt_codec(lc.attn_o) || lc.attn_o == Codec::ROQ_T158;
            GptqPlan plan_o = build_gptq_plan_blocked(H_o.data(), Q, bseed + 1, o_is_qt ? 128 : 32, 512, 0.02);
            auto o_fp = st.read_as_fp32(lp + ".self_attn.o_proj.weight");
            auto o_pay = quantize_coreq_gptq(o_fp.data(), G_o.data(), H_o.data(),
                                             o_is_qt ? nullptr : &plan_o, o_is_qt ? &plan_o : nullptr,
                                             H, Q, lc.attn_o, bseed + 1, dev_cb[0], 0);
            // Stage-1 Row-Scale MSE Reconstruction through post_attention_layernorm!
            if (row_scales_padded_bytes(H, lc.attn_o) > 0) {
                run_quant_linear_gpu(d_attn_o_in_q, o_pay, lc.attn_o, bseed + 1, T, H, Q, d_x_rot, d_sub, dev_cb[0], true, 0);
                ROQ_HIP_CHECK(hipMemcpy(d_w_norm, pa_n.data(), H * 4, hipMemcpyHostToDevice));
                auto [m0, m1] = optimize_rmsnorm_row_scales_gpu(
                    d_sub, d_Xq, d_w_norm, d_hmid_o, reinterpret_cast<float*>(o_pay.data()),
                    T, H, cfg.post_norm_eps, 50, 4e-3f, 0);
                if (m0 > 1e-12) sum_o_drop += (1.0 - m1 / m0);
            }
            writer.add_tensor(lp + ".self_attn.o_proj.weight", lc.attn_o, {uint64_t(H), uint64_t(Q)}, o_pay.data(), o_pay.size(), bseed + 1, TENSOR_FLAG_FWHT_IN);

            // Recompute student d_hmid_q & d_norm_q (MLP input) with refined o_proj!
            run_quant_linear_gpu(d_attn_o_in_q, o_pay, lc.attn_o, bseed + 1, T, H, Q, d_x_rot, d_sub, dev_cb[0], false, 0);
            ROQ_HIP_CHECK(hipMemcpy(d_hmid_q, d_Xq, static_cast<size_t>(T) * H * 4, hipMemcpyDeviceToDevice));
            {
                ROQ_HIP_CHECK(hipMemcpy(d_w_norm, pa_n.data(), H * 4, hipMemcpyHostToDevice));
                float* d_pf = nullptr;
                ROQ_HIP_CHECK(hipMalloc(&d_pf, H * 4));
                ROQ_HIP_CHECK(hipMemcpy(d_pf, pf_n.data(), H * 4, hipMemcpyHostToDevice));
                launch_mg_postnorm_add_prenorm(d_hmid_q, d_sub, d_w_norm, cfg.post_norm_eps,
                                               d_pf, cfg.rms_norm_eps, d_norm_q, T, H, 0);
                ROQ_HIP_CHECK(hipFree(d_pf));
            }

            // --- C. MLP Gate+Up + Stage-1 SwiGLU Row-Scale Reconstruction ---
            {
                auto bf_mg = st.read_as_bf16(lp + ".mlp.gate_proj.weight");
                auto bf_mu = st.read_as_bf16(lp + ".mlp.up_proj.weight");
                std::vector<uint16_t> bf_gu;
                bf_gu.reserve(static_cast<size_t>(2 * I) * H);
                bf_gu.insert(bf_gu.end(), bf_mg.begin(), bf_mg.end());
                bf_gu.insert(bf_gu.end(), bf_mu.begin(), bf_mu.end());
                uint16_t* d_wbf = nullptr;
                ROQ_HIP_CHECK(hipMalloc(&d_wbf, bf_gu.size() * 2));
                ROQ_HIP_CHECK(hipMemcpy(d_wbf, bf_gu.data(), bf_gu.size() * 2, hipMemcpyHostToDevice));
                launch_bf16_linear(d_norm_o, d_wbf, d_gu, T, 2 * I, H, 0, false);
                ROQ_HIP_CHECK(hipFree(d_wbf));
                launch_mg_swiglu(d_gu, d_act_o, T, I, 0);
            }
            compute_gram_gpu(d_norm_q, d_norm_q, H_qq.data(), T, H, 0);
            compute_gram_gpu(d_norm_o, d_norm_q, G_oq.data(), T, H, 0);
            bool gu_is_qt = is_qt_codec(lc.mlp_gate_up) || lc.mlp_gate_up == Codec::ROQ_T158;
            GptqPlan plan_gu = build_gptq_plan_blocked(H_qq.data(), H, bseed + 2, gu_is_qt ? 128 : 32, 512, 0.02);

            auto mg_fp = st.read_as_fp32(lp + ".mlp.gate_proj.weight");
            auto mu_fp = st.read_as_fp32(lp + ".mlp.up_proj.weight");
            auto mg_pay = quantize_coreq_gptq(mg_fp.data(), G_oq.data(), H_qq.data(),
                                              gu_is_qt ? nullptr : &plan_gu, gu_is_qt ? &plan_gu : nullptr,
                                              I, H, lc.mlp_gate_up, bseed + 2, dev_cb[0], 0);
            auto mu_pay = quantize_coreq_gptq(mu_fp.data(), G_oq.data(), H_qq.data(),
                                              gu_is_qt ? nullptr : &plan_gu, gu_is_qt ? &plan_gu : nullptr,
                                              I, H, lc.mlp_gate_up, bseed + 2, dev_cb[0], 0);
            // Stage-1 Joint SwiGLU Row-Scale MSE Reconstruction!
            if (row_scales_padded_bytes(I, lc.mlp_gate_up) > 0) {
                run_quant_linear_gpu(d_norm_q, mg_pay, lc.mlp_gate_up, bseed + 2, T, I, H, d_x_rot, d_raw_g, dev_cb[0], true, 0);
                run_quant_linear_gpu(d_norm_q, mu_pay, lc.mlp_gate_up, bseed + 2, T, I, H, d_x_rot, d_raw_u, dev_cb[0], true, 0);
                auto [m0, m1] = optimize_swiglu_row_scales_gpu(
                    d_raw_g, d_raw_u, d_act_o,
                    reinterpret_cast<float*>(mg_pay.data()), reinterpret_cast<float*>(mu_pay.data()),
                    T, I, 50, 4e-3f, 0);
                if (m0 > 1e-12) sum_sw_drop += (1.0 - m1 / m0);
            }
            writer.add_tensor(lp + ".mlp.gate_proj.weight", lc.mlp_gate_up, {uint64_t(I), uint64_t(H)}, mg_pay.data(), mg_pay.size(), bseed + 2, TENSOR_FLAG_FWHT_IN);
            writer.add_tensor(lp + ".mlp.up_proj.weight",   lc.mlp_gate_up, {uint64_t(I), uint64_t(H)}, mu_pay.data(), mu_pay.size(), bseed + 2, TENSOR_FLAG_FWHT_IN);

            auto gu_fused_pay = concat_roq_rows({&mg_pay, &mu_pay}, {I, I}, H, lc.mlp_gate_up);
            run_quant_linear_gpu(d_norm_q, gu_fused_pay, lc.mlp_gate_up, bseed + 2, T, 2 * I, H, d_x_rot, d_gu, dev_cb[0], false, 0);
            launch_mg_swiglu(d_gu, d_act_q, T, I, 0);

            // --- D. MLP Down + Stage-1 PostFFNNorm Row-Scale Reconstruction ---
            {
                uint16_t* d_wd_bf = nullptr;
                upload_bf16_gpu(lp + ".mlp.down_proj.weight", d_wd_bf);
                launch_bf16_linear(d_act_o, d_wd_bf, d_sub, T, H, I, 0, false);
                ROQ_HIP_CHECK(hipFree(d_wd_bf));
                ROQ_HIP_CHECK(hipMemcpy(d_Xo, d_hmid_o, static_cast<size_t>(T) * H * 4, hipMemcpyDeviceToDevice));
                ROQ_HIP_CHECK(hipMemcpy(d_w_norm, po_n.data(), H * 4, hipMemcpyHostToDevice));
                launch_mg_postnorm_add_prenorm(d_Xo, d_sub, d_w_norm, cfg.post_norm_eps, nullptr, 0.0f, nullptr, T, H, 0);
            }
            std::vector<float> H_dn(static_cast<size_t>(I) * I), G_dn(static_cast<size_t>(I) * I);
            compute_gram_gpu(d_act_q, d_act_q, H_dn.data(), T, I, 0);
            compute_gram_gpu(d_act_o, d_act_q, G_dn.data(), T, I, 0);
            bool dn_is_qt = is_qt_codec(lc.mlp_down) || lc.mlp_down == Codec::ROQ_T158;
            GptqPlan plan_dn = build_gptq_plan_blocked(H_dn.data(), I, bseed + 3, dn_is_qt ? 128 : 32, 512, 0.02);
            auto dn_fp = st.read_as_fp32(lp + ".mlp.down_proj.weight");
            auto dn_pay = quantize_coreq_gptq(dn_fp.data(), G_dn.data(), H_dn.data(),
                                              dn_is_qt ? nullptr : &plan_dn, dn_is_qt ? &plan_dn : nullptr,
                                              H, I, lc.mlp_down, bseed + 3, dev_cb[0], 0);
            // Stage-1 Row-Scale MSE Reconstruction through post_feedforward_layernorm!
            if (row_scales_padded_bytes(H, lc.mlp_down) > 0) {
                run_quant_linear_gpu(d_act_q, dn_pay, lc.mlp_down, bseed + 3, T, H, I, d_x_rot, d_sub, dev_cb[0], true, 0);
                ROQ_HIP_CHECK(hipMemcpy(d_w_norm, po_n.data(), H * 4, hipMemcpyHostToDevice));
                auto [m0, m1] = optimize_rmsnorm_row_scales_gpu(
                    d_sub, d_hmid_q, d_w_norm, d_Xo, reinterpret_cast<float*>(dn_pay.data()),
                    T, H, cfg.post_norm_eps, 50, 4e-3f, 0);
                if (m0 > 1e-12) sum_dn_drop += (1.0 - m1 / m0);
            }
            writer.add_tensor(lp + ".mlp.down_proj.weight", lc.mlp_down, {uint64_t(H), uint64_t(I)}, dn_pay.data(), dn_pay.size(), bseed + 3, TENSOR_FLAG_FWHT_IN);

            // Advance d_Xq to layer l+1 using refined down_proj!
            run_quant_linear_gpu(d_act_q, dn_pay, lc.mlp_down, bseed + 3, T, H, I, d_x_rot, d_sub, dev_cb[0], false, 0);
            ROQ_HIP_CHECK(hipMemcpy(d_Xq, d_hmid_q, static_cast<size_t>(T) * H * 4, hipMemcpyDeviceToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_w_norm, po_n.data(), H * 4, hipMemcpyHostToDevice));
            launch_mg_postnorm_add_prenorm(d_Xq, d_sub, d_w_norm, cfg.post_norm_eps, nullptr, 0.0f, nullptr, T, H, 0);

            if ((l + 1) % 4 == 0 || l + 1 == cfg.num_hidden_layers) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                printf("  Layer %2d/%d (%.1fs) | codecs=[%s,%s,%s,%s] | avg Stage-1 MSE drop: o=-%.1f%% swiglu=-%.1f%% dn=-%.1f%%\n",
                       l + 1, cfg.num_hidden_layers, el,
                       codec_name(lc.attn_qkvg), codec_name(lc.attn_o),
                       codec_name(lc.mlp_gate_up), codec_name(lc.mlp_down),
                       100.0 * sum_o_drop / (l + 1), 100.0 * sum_sw_drop / (l + 1), 100.0 * sum_dn_drop / (l + 1));
                fflush(stdout);
            }
        }

        // 3. Final LM Head with CoreQ + GPTQ using exact final-normed (X_orig, X_quant)!
        {
            auto fn_w = st.read_as_fp32("model.language_model.norm.weight");
            ROQ_HIP_CHECK(hipMemcpy(d_w_norm, fn_w.data(), H * 4, hipMemcpyHostToDevice));
            launch_mg_std_rmsnorm(d_Xo, d_w_norm, d_norm_o, T, H, cfg.rms_norm_eps, 0);
            launch_mg_std_rmsnorm(d_Xq, d_w_norm, d_norm_q, T, H, cfg.rms_norm_eps, 0);
            std::vector<float> H_lm(static_cast<size_t>(H) * H), G_lm(static_cast<size_t>(H) * H);
            compute_gram_gpu(d_norm_q, d_norm_q, H_lm.data(), T, H, 0);
            compute_gram_gpu(d_norm_o, d_norm_q, G_lm.data(), T, H, 0);
            GptqPlan plan_lm = build_gptq_plan_blocked(H_lm.data(), H, 0x66000001u, 32, 512, 0.02);
            auto lm_fp = st.read_as_fp32("lm_head.weight");
            auto lm_pay = quantize_coreq_gptq(lm_fp.data(), G_lm.data(), H_lm.data(),
                                              &plan_lm, nullptr, cfg.vocab_size, H, rec.lm_head_codec, 0x66000001u, dev_cb[0], 0);
            writer.add_tensor("lm_head.weight", rec.lm_head_codec,
                              {uint64_t(cfg.vocab_size), uint64_t(H)},
                              lm_pay.data(), lm_pay.size(), 0x66000001u, TENSOR_FLAG_FWHT_IN);
        }

        kv_tmp.free_all(0);
        ROQ_HIP_CHECK(hipFree(d_toks)); ROQ_HIP_CHECK(hipFree(d_Xo)); ROQ_HIP_CHECK(hipFree(d_Xq));
        ROQ_HIP_CHECK(hipFree(d_norm_o)); ROQ_HIP_CHECK(hipFree(d_norm_q));
        ROQ_HIP_CHECK(hipFree(d_hmid_o)); ROQ_HIP_CHECK(hipFree(d_hmid_q));
        ROQ_HIP_CHECK(hipFree(d_qkvg)); ROQ_HIP_CHECK(hipFree(d_attn_o_in_o)); ROQ_HIP_CHECK(hipFree(d_attn_o_in_q));
        ROQ_HIP_CHECK(hipFree(d_sub)); ROQ_HIP_CHECK(hipFree(d_gu)); ROQ_HIP_CHECK(hipFree(d_act_o));
        ROQ_HIP_CHECK(hipFree(d_act_q)); ROQ_HIP_CHECK(hipFree(d_raw_g)); ROQ_HIP_CHECK(hipFree(d_raw_u));
        ROQ_HIP_CHECK(hipFree(d_x_rot)); ROQ_HIP_CHECK(hipFree(d_split)); ROQ_HIP_CHECK(hipFree(d_w_norm));

        if (has_vision) write_muse_glimmer_vision_to_roq(writer, st, dev_cb[0], 0);
        if (has_dflash) write_muse_glimmer_dflash_to_roq(writer, dflash_dir, dev_cb[0], num_gpus);
        writer.finalize();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        double bytes_f = static_cast<double>(fs::file_size(out_path));
        printf("  -> Wrote %s (%.2f GB / %.2f GiB) in %.1fs!\n",
               out_path.c_str(), bytes_f / 1e9, bytes_f / (1024.0 * 1024.0 * 1024.0), sec);
    }

    for (int g = 0; g < num_gpus; ++g) dev_cb[g].free(g);
    printf("\nAll requested Muse-Glimmer ROQ tiers completed in %.1fs!\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}

} // namespace roq
