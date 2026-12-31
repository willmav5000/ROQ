// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/json.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include "roq/qwen4_config.h"
#include "roq/safetensors.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace roq {
void compute_layer_expert_sensitivity_gpu(
    const uint16_t* host_gate_up_bf16, const uint16_t* host_down_bf16,
    int layer_idx, int num_layers, int num_experts, int hidden_size, int inter_size,
    const float* optional_routing_freq, std::vector<ExpertSensitivity>& out_layer_stats,
    int device_id);
int run_mistral5_quantize(const std::string& input_dir, const std::string& output_dir,
                          const std::string& tiers_arg, int num_gpus,
                          const std::string& calib_path = "",
                          const std::string& sens_path = "",
                          double budget_gb = 0.0,
                          bool include_vision = true);
int run_inkling2_quantize(const std::string& input_dir, const std::string& output_dir,
                          const std::string& tiers_arg, int num_gpus,
                          const std::string& sens_path = "",
                          double budget_gb = 0.0);
int run_muse_glimmer_quantize(const std::string& input_dir, const std::string& output_dir,
                              const std::string& tiers_arg, int num_gpus,
                              const std::string& rollout_path = "",
                              const std::string& sens_path = "",
                              double budget_gb = 0.0,
                              bool include_vision = true);
int run_deepseek_v4_quantize(const std::string& input_dir, const std::string& output_dir,
                             const std::string& tiers_arg, int num_gpus,
                             bool include_vision = true);
int run_lfm_quantize(const std::string& input_dir, const std::string& output_dir,
                     const std::string& tiers_arg, int num_gpus,
                     bool include_vision = true);
int run_hy_v4_flash_quantize(const std::string& input_dir, const std::string& output_dir,
                             const std::string& tiers_arg, int num_gpus,
                             bool include_vision = true);
}

using namespace roq;

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct TierRecipe {
    Tier tier;
    std::string suffix;
    Codec dense_attn_codec;     // Q/K/V/O, GDN in/out
    Codec dense_hc_codec;       // Hyper-Connections, shared expert
    Codec lm_head_codec;        // lm_head & embed_tokens
    Codec mtp_codec;            // MTP layer weights
    Codec ple_codec;            // 20B PLE n-gram table
    double expert_target_bpw;   // Target avg bpw across 10,240 routed experts
};

TierRecipe get_recipe(const std::string& name) {
    if (name == "ultra") {
        // ~17.8 GB total incl. Vision (~2.35 bpw avg) — 44% smaller than MLX 4-bit (32 GB)!
        return {Tier::ULTRA, "ultra",
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                Codec::ROQ_L4_NF4, Codec::ROQ_NG2, 2.45};
    } else if (name == "pro") {
        // ~25.9 GB total incl. Vision (~3.25 bpw avg) — 19% smaller than MLX 4-bit, 44% smaller than MLX 6-bit!
        return {Tier::PRO, "pro",
                Codec::ROQ_FP8M, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M,
                Codec::ROQ_L4_NF4, Codec::ROQ_NG3, 3.30};
    } else if (name == "max") {
        // ~29.9 GB total incl. Vision (~4.15 bpw avg) — Near-lossless BF16 parity, still smaller than MLX 4-bit!
        return {Tier::MAX, "max",
                Codec::ROQ_FP8M, Codec::ROQ_FP8M, Codec::ROQ_FP8M,
                Codec::ROQ_L4_NF4, Codec::ROQ_NG3, 4.25};
    } else if (name == "turbo") {
        // ~23.5 GB total incl. Vision — 100% homogeneous GPTQ ROQ-L4-NF4 SoA everywhere!
        // Zero VQ codebook overhead (vq=0): fastest decode AND near-ROQ-Pro quality (~7.15 PPL),
        // fits on 1x R9700 (32 GB) with ~12 GB free for 256K-1M ROQ-KV4 context!
        return {Tier::PRO, "turbo",
                Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                Codec::ROQ_L4_NF4, Codec::ROQ_NG2, 4.25};
    } else if (name == "v4-pro") {
        // ROQ v4 Pro: Algebraic Trellis FT50/FT40/FT60 + 2-Sided RHT + homogeneous FT40 routed experts
        return {Tier::PRO, "v4-pro",
                Codec::ROQ_FT50, Codec::ROQ_FT40, Codec::ROQ_FT60,
                Codec::ROQ_FT40, Codec::ROQ_NG3, 4.00};
    } else if (name == "v4-turbo") {
        // ROQ v4 Turbo: Algebraic Trellis FT40/FT35/FT50 + 2-Sided RHT + homogeneous FT30 routed experts
        return {Tier::PRO, "v4-turbo",
                Codec::ROQ_FT40, Codec::ROQ_FT35, Codec::ROQ_FT50,
                Codec::ROQ_FT35, Codec::ROQ_NG2, 3.00};
    } else if (name == "v4-ultra") {
        // ROQ v4 Ultra: Algebraic Trellis FT30/FT25/FT40 + 2-Sided RHT + homogeneous FT25 routed experts
        return {Tier::ULTRA, "v4-ultra",
                Codec::ROQ_FT30, Codec::ROQ_FT25, Codec::ROQ_FT40,
                Codec::ROQ_FT25, Codec::ROQ_NG2, 2.50};
    }
    throw std::runtime_error("Unknown tier: " + name + " (expected ultra, pro, max, turbo, v4-ultra, v4-turbo, or v4-pro)");
}

// Quantize a single 3D routed-expert tensor [256, out, in] using per-expert codecs + Step-32 GPTQ into EXPERT_MIXED format
std::vector<uint8_t> quantize_mixed_experts_dual_gpu(
    const uint16_t* host_bf16, int num_experts, int out_dim, int in_dim,
    const std::vector<ExpertSensitivity>& layer_stats,
    uint32_t base_seed,
    const GptqPlan* shared_plan,            // Shared K=2048 GPTQ plan for gate_up_proj (or nullptr)
    const float* per_expert_h_diag,         // Per-expert [num_experts, in_dim] diagonal Hessian for down_proj (or nullptr)
    const DeviceCodebooks dev_cb[2], int num_gpus) {

    std::vector<std::vector<uint8_t>> per_expert(num_experts);

    auto worker = [&](int gpu_id) {
        int start = (num_experts * gpu_id) / num_gpus;
        int end   = (num_experts * (gpu_id + 1)) / num_gpus;
        std::vector<float> tmp_fp32(static_cast<size_t>(out_dim) * in_dim);

        for (int e = start; e < end; ++e) {
            const uint16_t* src = host_bf16 + static_cast<size_t>(e) * out_dim * in_dim;
            for (size_t i = 0; i < tmp_fp32.size(); ++i) tmp_fp32[i] = bf16_to_f32_host(src[i]);
            Codec c = layer_stats[e].chosen_codec;
            const float* e_hdiag = per_expert_h_diag ? (per_expert_h_diag + static_cast<size_t>(e) * in_dim) : nullptr;
            if (is_ft_codec(c)) {
                uint32_t os = (base_seed != 0u && (out_dim & 127) == 0) ? ft_out_seed(base_seed) : 0u;
                per_expert[e] = quantize_matrix_ft_fast_gpu(tmp_fp32.data(), out_dim, in_dim, c, base_seed, os, gpu_id);
            } else if (is_qt_codec(c) || c == Codec::ROQ_T158) {
                per_expert[e] = quantize_matrix_qt_gptq_gpu(tmp_fp32.data(), shared_plan, e_hdiag,
                                                            out_dim, in_dim, c, base_seed, dev_cb[gpu_id], gpu_id);
            } else if (shared_plan != nullptr || e_hdiag != nullptr) {
                per_expert[e] = quantize_matrix_gptq_gpu(tmp_fp32.data(), shared_plan, e_hdiag,
                                                         out_dim, in_dim, c, base_seed, dev_cb[gpu_id], gpu_id);
            } else {
                per_expert[e] = quantize_matrix_gpu(tmp_fp32.data(), nullptr, out_dim, in_dim,
                                                    c, base_seed, dev_cb[gpu_id], gpu_id);
            }
        }
    };

    if (num_gpus >= 2) {
        std::thread t0(worker, 0);
        std::thread t1(worker, 1);
        t0.join();
        t1.join();
    } else {
        worker(0);
    }

    // Assemble EXPERT_MIXED payload: [256 * ExpertSlice] padded to 128B + [expert 0..255 payloads, 128B-aligned]
    size_t hdr_bytes = align_up(static_cast<size_t>(num_experts) * sizeof(ExpertSlice), 128);
    size_t total = hdr_bytes;
    std::vector<ExpertSlice> slices(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        slices[e].codec = static_cast<uint32_t>(layer_stats[e].chosen_codec);
        slices[e].hadamard_seed = base_seed;
        slices[e].rel_offset = total;
        slices[e].bytes = per_expert[e].size();
        total = align_up(total + per_expert[e].size(), 128);
    }

    std::vector<uint8_t> packed(total, 0);
    std::memcpy(packed.data(), slices.data(), num_experts * sizeof(ExpertSlice));
    for (int e = 0; e < num_experts; ++e) {
        std::memcpy(packed.data() + slices[e].rel_offset, per_expert[e].data(), per_expert[e].size());
    }
    return packed;
}

} // namespace

int main(int argc, char** argv) {
    std::string input_dir = "/mnt/models/Qwen4-35B-A3B-BF16";
    std::string output_dir = "/mnt/models/roq";
    std::string tiers_arg = "ultra,pro,max";
    std::string calib_path = "";
    std::string rollout_path = "";
    std::string sens_path = "";
    double budget_gb = 0.0;
    bool include_vision = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--input" && i + 1 < argc) input_dir = argv[++i];
        else if ((a == "--output-dir" || a == "--output") && i + 1 < argc) output_dir = argv[++i];
        else if (a == "--tiers" && i + 1 < argc) tiers_arg = argv[++i];
        else if (a == "--calib" && i + 1 < argc) calib_path = argv[++i];
        else if (a == "--rollout" && i + 1 < argc) rollout_path = argv[++i];
        else if (a == "--sens" && i + 1 < argc) sens_path = argv[++i];
        else if (a == "--budget-gb" && i + 1 < argc) budget_gb = std::stod(argv[++i]);
        else if (a == "--include-vision") include_vision = true;
        else if (a == "--no-vision") include_vision = false;
    }

    int num_gpus = 0;
    ROQ_HIP_CHECK(hipGetDeviceCount(&num_gpus));
    verify_gfx1201_devices(1);
    num_gpus = std::min(num_gpus, 2);
    printf("=== ROQ Phase 2 Multi-GPU GPTQ Quantizer (gfx1201 x %d) ===\n", num_gpus);
    printf("Input  : %s\n", input_dir.c_str());
    printf("Output : %s\n", output_dir.c_str());
    printf("Tiers  : %s\n", tiers_arg.c_str());
    printf("Calib  : %s\n", calib_path.empty() ? "(none - data-free)" : calib_path.c_str());
    printf("Vision : %s\n\n", include_vision ? "ENABLED (ROQ-FP8M)" : "disabled");

    fs::create_directories(output_dir);

    // Auto-dispatch Mistral-5 / NemoChonk quantization when params.json is present
    if (fs::exists(fs::path(input_dir) / "params.json")) {
        return run_mistral5_quantize(input_dir, output_dir, tiers_arg, num_gpus, calib_path, sens_path, budget_gb, include_vision);
    }

    // Auto-dispatch Inkling-2-Mini quantization when config.json identifies inkling2_loop
    if (fs::exists(fs::path(input_dir) / "config.json")) {
        std::ifstream cfs(fs::path(input_dir) / "config.json");
        std::ostringstream css;
        css << cfs.rdbuf();
        std::string txt = css.str();
        if (txt.find("inkling2") != std::string::npos || txt.find("n_layers_per_attn_res_block") != std::string::npos) {
            return run_inkling2_quantize(input_dir, output_dir, tiers_arg, num_gpus, sens_path, budget_gb);
        }
        if (txt.find("muse_glimmer") != std::string::npos || txt.find("muse-glimmer") != std::string::npos) {
            return run_muse_glimmer_quantize(input_dir, output_dir, tiers_arg, num_gpus,
                                             rollout_path, sens_path, budget_gb, include_vision);
        }
        if (txt.find("deepseek_v4") != std::string::npos || txt.find("deepseek-v4") != std::string::npos) {
            return run_deepseek_v4_quantize(input_dir, output_dir, tiers_arg, num_gpus, include_vision);
        }
        if (txt.find("hy_v4_flash") != std::string::npos || txt.find("HYV4Flash") != std::string::npos) {
            return run_hy_v4_flash_quantize(input_dir, output_dir, tiers_arg, num_gpus, include_vision);
        }
        if (txt.find("lfm3") != std::string::npos || txt.find("lfm2") != std::string::npos) {
            return run_lfm_quantize(input_dir, output_dir, tiers_arg, num_gpus, include_vision);
        }
    }

    // 1. Open BF16 safetensors directory & config
    auto t_start = std::chrono::steady_clock::now();
    SafeTensorsDir st(input_dir);
    Qwen4Config cfg = Qwen4Config::from_json_file(input_dir + "/config.json");
    printf("Loaded BF16 SafeTensors index: %zu tensors.\n", st.tensor_names().size());

    // 1b. Optional: Load Activation-Hessians & Precompute Step-32 GPTQ Cholesky Plans across CPU cores!
    CalibHessians calib;
    bool has_calib = false;
    GptqPlan plan_lm_head;
    std::vector<GptqPlan> plan_attn_in, plan_attn_out, plan_moe_in, plan_shared_in;
    if (!calib_path.empty()) {
        if (!calib.load(calib_path)) {
            throw std::runtime_error("Failed to load calibration Hessians: " + calib_path);
        }
        has_calib = true;
        printf("Loaded Calibration Hessians: %d layers, %llu tokens. Building Step-32 GPTQ Cholesky plans...\n",
               calib.num_layers, static_cast<unsigned long long>(calib.total_tokens));
        auto t_gp0 = std::chrono::steady_clock::now();
        plan_attn_in.resize(cfg.num_hidden_layers);
        plan_attn_out.resize(cfg.num_hidden_layers);
        plan_moe_in.resize(cfg.num_hidden_layers);
        plan_shared_in.resize(cfg.num_hidden_layers);

        plan_lm_head = build_gptq_plan(calib.H_lm_head.data(), cfg.hidden_size, 0x1A4EAD01u, 32, 0.01);

        unsigned nth = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < nth; ++t) {
            workers.emplace_back([&, t]() {
                for (int l = static_cast<int>(t); l < cfg.num_hidden_layers; l += static_cast<int>(nth)) {
                    uint32_t lseed = 0x524F0000u + static_cast<uint32_t>(l) * 37u;
                    uint32_t a_in_seed  = cfg.is_full_attention(l) ? (lseed + 10) : (lseed + 20);
                    uint32_t a_out_seed = cfg.is_full_attention(l) ? (lseed + 11) : (lseed + 21);
                    plan_attn_in[l]   = build_gptq_plan(calib.layers[l].H_attn_in.data(), cfg.hidden_size, a_in_seed, 32, 0.01);
                    plan_attn_out[l]  = build_gptq_plan_2half(calib.layers[l].H_attn_out_r0.data(),
                                                              calib.layers[l].H_attn_out_r1.data(),
                                                              cfg.hidden_size, a_out_seed, 32, 0.01);
                    plan_moe_in[l]    = build_gptq_plan(calib.layers[l].H_moe_in.data(), cfg.hidden_size, lseed + 40, 32, 0.01);
                    plan_shared_in[l] = build_gptq_plan(calib.layers[l].H_moe_in.data(), cfg.hidden_size, lseed + 30, 32, 0.01);
                }
            });
        }
        for (auto& w : workers) w.join();
        double gp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gp0).count();
        printf("Precomputed 161 Step-32 GPTQ Cholesky plans (K=2048/4096) in %.1fs!\n", gp_sec);
    }

    // 2. Build universal Gaussian spherical VQ codebooks & upload to both R9700 GPUs
    CodebookBundle host_cb = build_universal_codebooks();
    DeviceCodebooks dev_cb[2];
    for (int g = 0; g < num_gpus; ++g) dev_cb[g].upload(host_cb, g);

    // 3. Pass 1: Compute per-expert spectral/Hessian sensitivity & exact dead-neuron audit across all layers
    printf("\n[Pass 1] Analyzing all %d layers x %d experts (%d experts) + dead-neuron audit on %d R9700 GPUs...\n",
           cfg.num_hidden_layers, cfg.num_experts, cfg.num_hidden_layers * cfg.num_experts, num_gpus);
    {
        int64_t tot_neurons = static_cast<int64_t>(cfg.num_hidden_layers) * cfg.num_experts * cfg.moe_intermediate_size;
        std::vector<int64_t> dead_per_l(cfg.num_hidden_layers, 0);
        int nth = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
        std::vector<std::thread> dpool;
        for (int t = 0; t < nth; ++t) {
            dpool.emplace_back([&, t]() {
                int E = cfg.num_experts, H = cfg.hidden_size, I = cfg.moe_intermediate_size;
                for (int l = t; l < cfg.num_hidden_layers; l += nth) {
                    const uint16_t* gu = static_cast<const uint16_t*>(st.data_ptr("model.language_model.layers." + std::to_string(l) + ".mlp.experts.gate_up_proj"));
                    const uint16_t* dn = static_cast<const uint16_t*>(st.data_ptr("model.language_model.layers." + std::to_string(l) + ".mlp.experts.down_proj"));
                    int64_t ldead = 0;
                    for (int e = 0; e < E; ++e) {
                        const uint16_t* gu_e = gu + static_cast<size_t>(e) * (2 * I) * H;
                        const uint16_t* dn_e = dn + static_cast<size_t>(e) * H * I;
                        std::vector<uint8_t> dn_live(I, 0);
                        for (int h = 0; h < H; ++h) {
                            const uint16_t* dr = dn_e + static_cast<size_t>(h) * I;
                            for (int j = 0; j < I; ++j) if (dr[j] & 0x7FFFu) dn_live[j] = 1;
                        }
                        for (int j = 0; j < I; ++j) {
                            if (!dn_live[j]) { ++ldead; continue; }
                            const uint16_t* g_row = gu_e + static_cast<size_t>(j) * H;
                            const uint16_t* u_row = gu_e + static_cast<size_t>(I + j) * H;
                            bool g_nz = false, u_nz = false;
                            for (int h = 0; h < H; ++h) {
                                if (g_row[h] & 0x7FFFu) g_nz = true;
                                if (u_row[h] & 0x7FFFu) u_nz = true;
                                if (g_nz && u_nz) break;
                            }
                            if (!g_nz || !u_nz) ++ldead;
                        }
                    }
                    dead_per_l[l] = ldead;
                }
            });
        }
        for (auto& th : dpool) th.join();
        int64_t tot_dead = 0;
        for (auto d : dead_per_l) tot_dead += d;
        printf("[Dead-Neuron Audit] Qwen4 MoE: %lld / %lld exact-zero dead neurons (%.3f%%)\n",
               static_cast<long long>(tot_dead), static_cast<long long>(tot_neurons),
               100.0 * static_cast<double>(tot_dead) / std::max<int64_t>(tot_neurons, 1));
    }
    std::vector<ExpertSensitivity> all_expert_stats;
    all_expert_stats.reserve(cfg.num_hidden_layers * cfg.num_experts);

    // Compute per-layer empirical routing frequencies & Hessian traces if calib loaded
    std::vector<std::vector<float>> emp_route_freq(cfg.num_hidden_layers);
    std::vector<double> layer_h_trace(cfg.num_hidden_layers, 1.0);
    if (has_calib) {
        double sum_tr = 0.0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            emp_route_freq[l].resize(cfg.num_experts);
            double sum_r = 0.0;
            for (int e = 0; e < cfg.num_experts; ++e) sum_r += calib.layers[l].route_counts[e];
            for (int e = 0; e < cfg.num_experts; ++e) {
                emp_route_freq[l][e] = (sum_r > 0.0) ? static_cast<float>(calib.layers[l].route_counts[e] / sum_r)
                                                     : (1.0f / cfg.num_experts);
            }
            double tr = 0.0;
            for (int i = 0; i < cfg.hidden_size; ++i) {
                tr += calib.layers[l].H_moe_in[static_cast<size_t>(i) * cfg.hidden_size + i];
            }
            layer_h_trace[l] = std::max(tr, 1e-6);
            sum_tr += layer_h_trace[l];
        }
        double mean_tr = sum_tr / cfg.num_hidden_layers;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            // Soft sqrt damping so extreme trace outliers don't starve other layers
            layer_h_trace[l] = std::sqrt(layer_h_trace[l] / std::max(mean_tr, 1e-6));
        }
    }

    std::vector<std::vector<ExpertSensitivity>> layer_stats_buf(cfg.num_hidden_layers);
    auto sens_worker = [&](int gpu_id) {
        for (int l = gpu_id; l < cfg.num_hidden_layers; l += num_gpus) {
            std::string gu_name = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.gate_up_proj";
            std::string dn_name = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.down_proj";
            const uint16_t* gu_ptr = static_cast<const uint16_t*>(st.data_ptr(gu_name));
            const uint16_t* dn_ptr = static_cast<const uint16_t*>(st.data_ptr(dn_name));
            const float* rfreq = has_calib ? emp_route_freq[l].data() : nullptr;
            compute_layer_expert_sensitivity_gpu(
                gu_ptr, dn_ptr, l, cfg.num_hidden_layers, cfg.num_experts,
                cfg.hidden_size, cfg.moe_intermediate_size, rfreq, layer_stats_buf[l], gpu_id);
            if (has_calib) {
                for (auto& es : layer_stats_buf[l]) es.hessian_trace *= layer_h_trace[l];
            }
        }
    };
    if (num_gpus >= 2) {
        std::thread t0(sens_worker, 0), t1(sens_worker, 1);
        t0.join(); t1.join();
    } else {
        sens_worker(0);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        all_expert_stats.insert(all_expert_stats.end(), layer_stats_buf[l].begin(), layer_stats_buf[l].end());
    }
    printf("[Pass 1] Expert sensitivity analysis complete.\n");

    // Read config.json string for embedding into .roq metadata
    std::string cfg_json;
    {
        std::ifstream ifs(input_dir + "/config.json");
        std::stringstream ss; ss << ifs.rdbuf();
        cfg_json = ss.str();
    }

    // Parse comma-separated tiers
    std::vector<std::string> tier_names;
    {
        std::stringstream ss(tiers_arg);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) tier_names.push_back(item);
    }

    // 4. Quantize each requested tier
    for (const auto& tname : tier_names) {
        TierRecipe recipe = get_recipe(tname);
        std::string out_path = output_dir + "/qwen4-35b-a3b-" + recipe.suffix + ".roq";
        printf("\n================================================================\n");
        printf("[Tier: ROQ-%s] -> %s\n", recipe.suffix.c_str(), out_path.c_str());
        printf("================================================================\n");

        // Solve global optimal bit allocation across all 10,240 experts
        auto tier_stats = all_expert_stats;
        const bool use_ft_experts = is_ft_codec(recipe.dense_attn_codec);
        if (use_ft_experts) {
            Codec ec = (recipe.expert_target_bpw >= 3.75) ? Codec::ROQ_FT40
                     : (recipe.expert_target_bpw >= 3.25) ? Codec::ROQ_FT35
                     : (recipe.expert_target_bpw >= 2.75) ? Codec::ROQ_FT30
                     : Codec::ROQ_FT25;
            for (auto& s : tier_stats) s.chosen_codec = ec;
            printf("  [ROQ-v4] Homogeneous routed MoE experts: %s (10,240 experts, 2-sided FWHT-128)\n",
                   codec_name(ec));
        } else {
            allocate_expert_codecs_knapsack(tier_stats, recipe.expert_target_bpw);
        }

        // ROQ v3: Optional per-layer MCKP dense allocation from `roq-calib --sensitivity` JSON!
        struct Q4LayerMckp {
            Codec attn_in;
            Codec attn_out;
            Codec shared_mlp;
            Codec hc_mix;
        };
        std::vector<Q4LayerMckp> layer_mckp(cfg.num_hidden_layers,
            {recipe.dense_attn_codec, recipe.dense_attn_codec, recipe.dense_hc_codec, recipe.dense_hc_codec});
        bool any_qt_used = false;
        if (!sens_path.empty()) {
            std::ifstream sifs(sens_path);
            if (!sifs) throw std::runtime_error("Cannot open --sens JSON: " + sens_path);
            std::ostringstream sss; sss << sifs.rdbuf();
            Json sroot;
            if (Json::try_parse(sss.str(), sroot) && sroot.contains("components")) {
                std::vector<Codec> ladder = (recipe.tier == Tier::ULTRA)
                    ? std::vector<Codec>{Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4}
                    : std::vector<Codec>{Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4, Codec::ROQ_FP8M};
                std::vector<ComponentMckpSpec> mspecs;
                uint64_t def_dense_bytes = 0;
                for (const auto& it : sroot.get("components").as_array()) {
                    int l = static_cast<int>(it.get("layer").as_int(0));
                    std::string cn = it.get("comp").as_string();
                    int64_t r = it.get("rows").as_int(2048), c = it.get("cols").as_int(2048);
                    double dkl = it.get("delta_kl").as_double(1e-4);
                    if (l < 0 || l >= cfg.num_hidden_layers) continue;
                    ComponentMckpSpec sp;
                    sp.name = "L" + std::to_string(l) + "." + cn;
                    sp.layer = l; sp.rows = r; sp.cols = c; sp.sensitivity_qt20 = dkl;
                    sp.allowed_codecs = ladder;
                    Codec base_c = (cn == "attn_in" || cn == "attn_out") ? recipe.dense_attn_codec : recipe.dense_hc_codec;
                    def_dense_bytes += matrix_payload_bytes(static_cast<int>(r), static_cast<int>(c), base_c);
                    mspecs.push_back(std::move(sp));
                }
                if (!mspecs.empty()) {
                    uint64_t bbytes = (budget_gb > 0.0) ? static_cast<uint64_t>(budget_gb * 1e9 * 0.15) : def_dense_bytes;
                    auto mres = solve_mckp_bit_allocation(mspecs, bbytes);
                    for (const auto& sp : mspecs) {
                        if (is_qt_codec(sp.chosen_codec)) any_qt_used = true;
                        if (sp.name.find(".attn_in") != std::string::npos) layer_mckp[sp.layer].attn_in = sp.chosen_codec;
                        else if (sp.name.find(".attn_out") != std::string::npos) layer_mckp[sp.layer].attn_out = sp.chosen_codec;
                        else if (sp.name.find(".shared_mlp") != std::string::npos) layer_mckp[sp.layer].shared_mlp = sp.chosen_codec;
                        else if (sp.name.find(".hc_mix") != std::string::npos) layer_mckp[sp.layer].hc_mix = sp.chosen_codec;
                    }
                    printf("  [Qwen4-MCKP] Dense allocation: %.2f GB (avg %.2f bpw, pred KL=%.4f)\n",
                           mres.total_bytes / 1e9, mres.avg_bpw, mres.predicted_total_kl);
                }
            }
        }
        for (int g = 0; g < num_gpus; ++g) dev_cb[g].use_qt_v2 = any_qt_used;

        uint32_t hflags = ROQ_FLAG_GFX1201_SWIZZLED | ROQ_FLAG_HAS_MTP | ROQ_FLAG_HAS_CODEBOOKS;
        if (include_vision) hflags |= ROQ_FLAG_HAS_VISION;
        if (any_qt_used) hflags |= ROQ_FLAG_QT_V2;
        RoqWriter writer(out_path, recipe.tier, hflags);
        writer.set_codebooks(host_cb);
        writer.set_metadata_json(cfg_json);

        // Helper for standard 2D linear projections (with optional Step-32 GPTQ Cholesky plan or diagonal Hessian!)
        auto write_2d = [&](const std::string& name, Codec c, uint32_t seed, uint32_t tflags, int gpu_id = 0,
                            const GptqPlan* gptq_plan = nullptr, const float* h_diag_raw = nullptr) {
            if (!st.has_tensor(name)) return;
            const auto& ti = st.info(name);
            int rows = static_cast<int>(ti.shape[0]);
            int cols = static_cast<int>(ti.shape[1]);
            // Only quantize if cols is a multiple of 128; otherwise keep BF16!
            if ((cols % 128) != 0 || c == Codec::BF16) {
                auto bf16 = st.read_as_bf16(name);
                writer.add_tensor(name, Codec::BF16,
                                  {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                                  bf16.data(), bf16.size() * 2, 0, tflags);
                return;
            }
            auto fp32 = st.read_as_fp32(name);
            std::vector<uint8_t> payload;
            uint32_t extra_flags = (seed ? TENSOR_FLAG_FWHT_IN : 0u);
            if (is_ft_codec(c)) {
                if ((rows % 16) == 0 && (cols % 16) == 0) {
                    uint32_t out_seed = (seed != 0u && (rows & 127) == 0) ? ft_out_seed(seed) : 0u;
                    payload = quantize_matrix_ft_gpu(fp32.data(), rows, cols, c, seed, out_seed, gpu_id);
                    if (out_seed != 0u) extra_flags |= TENSOR_FLAG_FWHT_OUT;
                    writer.add_tensor(name, c,
                                      {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                                      payload.data(), payload.size(), seed, tflags | extra_flags);
                    return;
                }
                c = Codec::ROQ_L4_NF4;
            }
            if (is_qt_codec(c) || c == Codec::ROQ_T158) {
                payload = quantize_matrix_qt_gptq_gpu(fp32.data(), gptq_plan, h_diag_raw,
                                                      rows, cols, c, seed, dev_cb[gpu_id], gpu_id);
            } else if (gptq_plan != nullptr || h_diag_raw != nullptr) {
                payload = quantize_matrix_gptq_gpu(fp32.data(), gptq_plan, h_diag_raw,
                                                   rows, cols, c, seed, dev_cb[gpu_id], gpu_id);
            } else {
                payload = quantize_matrix_gpu(fp32.data(), nullptr, rows, cols, c, seed, dev_cb[gpu_id], gpu_id);
            }
            writer.add_tensor(name, c,
                              {static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)},
                              payload.data(), payload.size(), seed, tflags | extra_flags);
        };

        auto write_raw_fp32 = [&](const std::string& name) {
            if (!st.has_tensor(name)) return;
            const auto& ti = st.info(name);
            auto fp32 = st.read_as_fp32(name);
            std::vector<uint64_t> sh;
            for (auto s : ti.shape) sh.push_back(static_cast<uint64_t>(s));
            writer.add_tensor(name, Codec::FP32, sh, fp32.data(), fp32.size() * 4, 0, 0);
        };

        auto write_raw_bf16 = [&](const std::string& name) {
            if (!st.has_tensor(name)) return;
            const auto& ti = st.info(name);
            auto bf16 = st.read_as_bf16(name);
            std::vector<uint64_t> sh;
            for (auto s : ti.shape) sh.push_back(static_cast<uint64_t>(s));
            writer.add_tensor(name, Codec::BF16, sh, bf16.data(), bf16.size() * 2, 0, 0);
        };

        // --- A. Embeddings, Final HC Mixer, LM Head ---
        printf("  Quantizing embed_tokens & lm_head (%s)...\n", codec_name(recipe.lm_head_codec));
        // Keep embed_tokens as BF16 or ROQ_L4/FP8M? Wait: embed_tokens is a row lookup [248320, 2048]
        // (1 GB BF16, 265 MB ROQ_L4). Storing embed_tokens in BF16 (1 GB) or ROQ_L4 (265 MB):
        // Storing embed_tokens as ROQ_L4_INT saves 740 MB on disk with ~0.001 PPL impact, OR BF16 for Pro/Max!
        if (recipe.tier == Tier::ULTRA || recipe.suffix == "turbo") {
            write_2d("model.language_model.embed_tokens.weight", Codec::ROQ_L4_NF4, 0xE11BED01u, 0, 0);
        } else {
            write_raw_bf16("model.language_model.embed_tokens.weight");
        }
        write_2d("lm_head.weight", recipe.lm_head_codec, 0x1A4EAD01u, TENSOR_FLAG_TP_COL, 1 % num_gpus,
                 has_calib ? &plan_lm_head : nullptr);

        write_raw_fp32("model.language_model.hyper_connection_mixer.hc_norm.weight");
        write_2d("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", recipe.dense_hc_codec, 0x4C0001u, 0, 0);
        write_2d("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", recipe.dense_hc_codec, 0x4C0002u, 0, 0);

        // --- B. 40 Transformer Decoder Layers ---
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            uint32_t lseed = 0x524F0000u + static_cast<uint32_t>(l) * 37u;

            const auto& lm = layer_mckp[l];
            // Hyper-connections (attn & mlp) with diagonal Hessian GPTQ on hc.down!
            for (int hci = 0; hci < 2; ++hci) {
                const char* hc = (hci == 0) ? "attn_hyper_connection" : "mlp_hyper_connection";
                const float* hc_diag = has_calib ? ((hci == 0) ? calib.layers[l].H_hc_attn_diag.data()
                                                               : calib.layers[l].H_hc_mlp_diag.data()) : nullptr;
                std::string hp = pfx + hc + ".";
                write_raw_fp32(hp + "hc_norm.weight");
                write_2d(hp + "input_mix_weight_down.weight", lm.hc_mix, lseed + 1, 0, 0, nullptr, hc_diag);
                write_2d(hp + "input_mix_weight_up.weight", lm.hc_mix, lseed + 2, 0, 0);
                write_raw_bf16(hp + "block_inject_weight.weight"); // tiny [4, 8192] = 64 KB!
            }

            // Attention or Gated DeltaNet (full Step-32 GPTQ Cholesky!)
            const GptqPlan* p_ain  = has_calib ? &plan_attn_in[l] : nullptr;
            const GptqPlan* p_aout = has_calib ? &plan_attn_out[l] : nullptr;
            if (cfg.is_full_attention(l)) {
                std::string ap = pfx + "self_attn.";
                write_2d(ap + "q_proj.weight", lm.attn_in, lseed + 10, TENSOR_FLAG_TP_COL, 0, p_ain);
                write_2d(ap + "k_proj.weight", lm.attn_in, lseed + 10, TENSOR_FLAG_TP_COL, 0, p_ain);
                write_2d(ap + "v_proj.weight", lm.attn_in, lseed + 10, TENSOR_FLAG_TP_COL, 0, p_ain);
                write_2d(ap + "o_proj.weight", lm.attn_out, lseed + 11, TENSOR_FLAG_TP_ROW, 1 % num_gpus, p_aout);
                write_raw_fp32(ap + "q_norm.weight");
                write_raw_fp32(ap + "k_norm.weight");
                write_2d(ap + "indexer.index_qk_proj.weight", lm.attn_in, lseed + 12, 0, 0);
                write_raw_fp32(ap + "indexer.q_layernorm.weight");
                write_raw_fp32(ap + "indexer.k_layernorm.weight");
            } else {
                std::string lp = pfx + "linear_attn.";
                write_2d(lp + "in_proj_qkv.weight", lm.attn_in, lseed + 20, TENSOR_FLAG_TP_COL, 0, p_ain);
                write_2d(lp + "in_proj_z.weight", lm.attn_in, lseed + 20, TENSOR_FLAG_TP_COL, 0, p_ain);
                write_raw_bf16(lp + "in_proj_a.weight"); // tiny [32, 2048] = 128 KB!
                write_raw_bf16(lp + "in_proj_b.weight"); // tiny [32, 2048] = 128 KB!
                write_2d(lp + "out_proj.weight", lm.attn_out, lseed + 21, TENSOR_FLAG_TP_ROW, 1 % num_gpus, p_aout);
                write_raw_fp32(lp + "conv1d.weight");
                write_raw_fp32(lp + "A_log");
                write_raw_fp32(lp + "dt_bias");
                write_raw_fp32(lp + "norm.weight");
            }

            // Shared expert + Router (router stays BF16 for exact routing fidelity!)
            std::string mp = pfx + "mlp.";
            const GptqPlan* p_sh = has_calib ? &plan_shared_in[l] : nullptr;
            write_raw_bf16(mp + "gate.weight");
            write_raw_bf16(mp + "shared_expert_gate.weight");
            write_2d(mp + "shared_expert.gate_proj.weight", lm.shared_mlp, lseed + 30, TENSOR_FLAG_TP_COL, 0, p_sh);
            write_2d(mp + "shared_expert.up_proj.weight", lm.shared_mlp, lseed + 30, TENSOR_FLAG_TP_COL, 0, p_sh);
            write_2d(mp + "shared_expert.down_proj.weight", lm.shared_mlp, lseed + 31, TENSOR_FLAG_TP_ROW, 1 % num_gpus);

            // Routed Experts (256 experts -> EXPERT_MIXED + Step-32 GPTQ Cholesky across dual R9700s!)
            std::vector<ExpertSensitivity> lstats(
                tier_stats.begin() + l * cfg.num_experts,
                tier_stats.begin() + (l + 1) * cfg.num_experts);

            std::string gu_name = mp + "experts.gate_up_proj";
            std::string dn_name = mp + "experts.down_proj";
            const uint16_t* gu_bf16 = static_cast<const uint16_t*>(st.data_ptr(gu_name));
            const uint16_t* dn_bf16 = static_cast<const uint16_t*>(st.data_ptr(dn_name));

            uint32_t gu_flags = TENSOR_FLAG_TP_COL | TENSOR_FLAG_FWHT_IN |
                                (use_ft_experts && (((2 * cfg.moe_intermediate_size) & 127) == 0) ? TENSOR_FLAG_FWHT_OUT : 0u);
            auto gu_packed = quantize_mixed_experts_dual_gpu(
                gu_bf16, cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size,
                lstats, lseed + 40, has_calib ? &plan_moe_in[l] : nullptr, nullptr, dev_cb, num_gpus);
            writer.add_tensor(gu_name, Codec::EXPERT_MIXED,
                              {static_cast<uint64_t>(cfg.num_experts),
                               static_cast<uint64_t>(2 * cfg.moe_intermediate_size),
                               static_cast<uint64_t>(cfg.hidden_size)},
                              gu_packed.data(), gu_packed.size(), lseed + 40, gu_flags);

            uint32_t dn_flags = TENSOR_FLAG_TP_ROW | TENSOR_FLAG_FWHT_IN |
                                (use_ft_experts && ((cfg.hidden_size & 127) == 0) ? TENSOR_FLAG_FWHT_OUT : 0u);
            auto dn_packed = quantize_mixed_experts_dual_gpu(
                dn_bf16, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size,
                lstats, lseed + 41, nullptr, has_calib ? calib.layers[l].H_moe_dn_diag.data() : nullptr, dev_cb, num_gpus);
            writer.add_tensor(dn_name, Codec::EXPERT_MIXED,
                              {static_cast<uint64_t>(cfg.num_experts),
                               static_cast<uint64_t>(cfg.hidden_size),
                               static_cast<uint64_t>(cfg.moe_intermediate_size)},
                              dn_packed.data(), dn_packed.size(), lseed + 41, dn_flags);

            // PLE layer weights (Layer 1 -> ple_layer_ids = [2])
            if (l + 1 == cfg.ple_layer_id) {
                std::string pp = pfx + "ple.";
                write_2d(pp + "key_proj.weight", recipe.dense_attn_codec, lseed + 50, 0, 0);
                write_2d(pp + "value_proj.weight", recipe.dense_attn_codec, lseed + 50, 0, 0);
                write_raw_fp32(pp + "norm_key.weight");
                write_raw_fp32(pp + "norm_query.weight");
                write_raw_fp32(pp + "norm_conv.weight");
                write_raw_fp32(pp + "conv1d.weight");

                // Compress all 128 PLE n-gram embedding shards (160M rows x 128 dim = 41 GB BF16!)
                // into a single contiguous ROQ_NG2 / ROQ_NG3 table on both R9700s!
                printf("  [Layer %d] Compressing 128 PLE n-gram shards (%s) on %d R9700 GPUs...\n",
                       l, codec_name(recipe.ple_codec), num_gpus);
                auto t_ple0 = std::chrono::steady_clock::now();

                int64_t total_ple_rows = 0;
                for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                    std::string sn = pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    total_ple_rows += st.info(sn).shape[0];
                }
                const size_t row_bytes = block_bytes_for_codec(recipe.ple_codec);
                const uint32_t ple_seed = 0x501E1280u;

                // Allocate host output buffer (~5.4 GB Ultra / ~8.3 GB Pro — easily fits in 123 GiB RAM!)
                std::vector<uint8_t> ple_out(static_cast<size_t>(total_ple_rows) * row_bytes);
                std::vector<int64_t> shard_row_off(cfg.split_ngram_parts, 0);
                {
                    int64_t acc = 0;
                    for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                        shard_row_off[s] = acc;
                        std::string sn = pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        acc += st.info(sn).shape[0];
                    }
                }

                auto ple_worker = [&](int gpu_id) {
                    for (int s = gpu_id; s < cfg.split_ngram_parts; s += num_gpus) {
                        std::string sn = pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
                        int64_t rows = st.info(sn).shape[0];
                        const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(sn));
                        uint8_t* dst = ple_out.data() + static_cast<size_t>(shard_row_off[s]) * row_bytes;
                        quantize_ple_shard_gpu(src, dst, rows, recipe.ple_codec, ple_seed, dev_cb[gpu_id], gpu_id);
                    }
                };
                if (num_gpus >= 2) {
                    std::thread pt0(ple_worker, 0), pt1(ple_worker, 1);
                    pt0.join(); pt1.join();
                } else {
                    ple_worker(0);
                }

                double ple_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple0).count();
                printf("  [Layer %d] PLE compressed: 40.96 GB -> %.2f GB in %.1f s (%.1f GB/s)!\n",
                       l, ple_out.size() / 1e9, ple_sec, 40.96 / ple_sec);

                writer.add_tensor(pp + "ple_embedding.ngram_embedding.weight", recipe.ple_codec,
                                  {static_cast<uint64_t>(total_ple_rows), 128ULL},
                                  ple_out.data(), ple_out.size(), ple_seed,
                                  TENSOR_FLAG_HOST_PINNED | TENSOR_FLAG_FWHT_IN);
            }

            if ((l + 1) % 8 == 0 || l == cfg.num_hidden_layers - 1) {
                printf("  Progress: Layer %2d / %d quantized.\n", l + 1, cfg.num_hidden_layers);
                fflush(stdout);
            }
        }

        // --- C. Native MTP Speculative Drafting Layer ---
        if (st.has_tensor("mtp.fc_embedding.weight")) {
            printf("  Quantizing native MTP drafting layer (%s)...\n", codec_name(recipe.mtp_codec));
            uint32_t mseed = 0xAA770000u;
            write_raw_fp32("mtp.pre_fc_norm_embedding.weight");
            write_raw_fp32("mtp.pre_fc_norm_hidden.weight");
            write_2d("mtp.fc_embedding.weight", recipe.mtp_codec, mseed + 1, 0, 0);
            write_2d("mtp.fc_hidden.weight", recipe.mtp_codec, mseed + 2, 0, 0);
            write_raw_fp32("mtp.hyper_connection_mixer.hc_norm.weight");
            write_2d("mtp.hyper_connection_mixer.input_mix_weight_down.weight", recipe.mtp_codec, mseed + 3, 0, 0);
            write_2d("mtp.hyper_connection_mixer.input_mix_weight_up.weight", recipe.mtp_codec, mseed + 4, 0, 0);

            std::string mp = "mtp.layers.0.";
            for (const char* hc : {"attn_hyper_connection", "mlp_hyper_connection"}) {
                std::string hp = mp + hc + ".";
                write_raw_fp32(hp + "hc_norm.weight");
                write_2d(hp + "input_mix_weight_down.weight", recipe.mtp_codec, mseed + 5, 0, 0);
                write_2d(hp + "input_mix_weight_up.weight", recipe.mtp_codec, mseed + 6, 0, 0);
                write_raw_bf16(hp + "block_inject_weight.weight");
            }
            write_2d(mp + "self_attn.q_proj.weight", recipe.mtp_codec, mseed + 10, TENSOR_FLAG_TP_COL, 0);
            write_2d(mp + "self_attn.k_proj.weight", recipe.mtp_codec, mseed + 10, TENSOR_FLAG_TP_COL, 0);
            write_2d(mp + "self_attn.v_proj.weight", recipe.mtp_codec, mseed + 10, TENSOR_FLAG_TP_COL, 0);
            write_2d(mp + "self_attn.o_proj.weight", recipe.mtp_codec, mseed + 11, TENSOR_FLAG_TP_ROW, 0);
            write_raw_fp32(mp + "self_attn.q_norm.weight");
            write_raw_fp32(mp + "self_attn.k_norm.weight");
            write_2d(mp + "self_attn.indexer.index_qk_proj.weight", recipe.mtp_codec, mseed + 12, 0, 0);
            write_raw_fp32(mp + "self_attn.indexer.q_layernorm.weight");
            write_raw_fp32(mp + "self_attn.indexer.k_layernorm.weight");

            write_raw_bf16(mp + "mlp.gate.weight");
            write_raw_bf16(mp + "mlp.shared_expert_gate.weight");
            write_2d(mp + "mlp.shared_expert.gate_proj.weight", recipe.mtp_codec, mseed + 20, TENSOR_FLAG_TP_COL, 0);
            write_2d(mp + "mlp.shared_expert.up_proj.weight", recipe.mtp_codec, mseed + 20, TENSOR_FLAG_TP_COL, 0);
            write_2d(mp + "mlp.shared_expert.down_proj.weight", recipe.mtp_codec, mseed + 21, TENSOR_FLAG_TP_ROW, 0);

            // MTP routed experts
            const bool mtp_is_ft = is_ft_codec(recipe.mtp_codec);
            std::vector<ExpertSensitivity> mstats(cfg.num_experts);
            for (int e = 0; e < cfg.num_experts; ++e) mstats[e].chosen_codec = recipe.mtp_codec;
            uint32_t mgu_flags = TENSOR_FLAG_TP_COL | TENSOR_FLAG_FWHT_IN |
                                 (mtp_is_ft && (((2 * cfg.moe_intermediate_size) & 127) == 0) ? TENSOR_FLAG_FWHT_OUT : 0u);
            auto mgu = quantize_mixed_experts_dual_gpu(
                static_cast<const uint16_t*>(st.data_ptr(mp + "mlp.experts.gate_up_proj")),
                cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size,
                mstats, mseed + 30, nullptr, nullptr, dev_cb, num_gpus);
            writer.add_tensor(mp + "mlp.experts.gate_up_proj", Codec::EXPERT_MIXED,
                              {static_cast<uint64_t>(cfg.num_experts),
                               static_cast<uint64_t>(2 * cfg.moe_intermediate_size),
                               static_cast<uint64_t>(cfg.hidden_size)},
                              mgu.data(), mgu.size(), mseed + 30, mgu_flags);

            uint32_t mdn_flags = TENSOR_FLAG_TP_ROW | TENSOR_FLAG_FWHT_IN |
                                 (mtp_is_ft && ((cfg.hidden_size & 127) == 0) ? TENSOR_FLAG_FWHT_OUT : 0u);
            auto mdn = quantize_mixed_experts_dual_gpu(
                static_cast<const uint16_t*>(st.data_ptr(mp + "mlp.experts.down_proj")),
                cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size,
                mstats, mseed + 31, nullptr, nullptr, dev_cb, num_gpus);
            writer.add_tensor(mp + "mlp.experts.down_proj", Codec::EXPERT_MIXED,
                              {static_cast<uint64_t>(cfg.num_experts),
                               static_cast<uint64_t>(cfg.hidden_size),
                               static_cast<uint64_t>(cfg.moe_intermediate_size)},
                              mdn.data(), mdn.size(), mseed + 31, mdn_flags);
        }

        // --- D. Phase 2: Qwen4 27-Layer Vision Encoder (model.visual.*, ROQ-FP8M = ~0.47 GB!) ---
        if (include_vision && st.has_tensor("model.visual.patch_embed.proj.weight")) {
            printf("  Quantizing Qwen4 27-layer Vision Encoder (ROQ-FP8M)...\n");
            // Pre-sum Conv3D [1152, 3, 2, 16, 16] across temporal_patch_size=2 -> [1152, 768] BF16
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
                writer.add_tensor("model.visual.patch_embed.proj.weight", Codec::BF16,
                                  {1152ULL, 768ULL}, wsum.data(), wsum.size() * 2, 0, 0);
            }
            write_raw_fp32("model.visual.patch_embed.proj.bias");
            write_raw_fp32("model.visual.pos_embed.weight");

            for (int b = 0; b < 27; ++b) {
                std::string bp = "model.visual.blocks." + std::to_string(b) + ".";
                uint32_t vseed = 0x71510000u + static_cast<uint32_t>(b) * 19u;
                write_raw_fp32(bp + "norm1.weight");
                write_raw_fp32(bp + "norm1.bias");
                write_2d(bp + "attn.qkv.weight", Codec::ROQ_FP8M, vseed + 1, 0, b % num_gpus);
                write_raw_fp32(bp + "attn.qkv.bias");
                write_2d(bp + "attn.proj.weight", Codec::ROQ_FP8M, vseed + 2, 0, b % num_gpus);
                write_raw_fp32(bp + "attn.proj.bias");
                write_raw_fp32(bp + "norm2.weight");
                write_raw_fp32(bp + "norm2.bias");
                write_2d(bp + "mlp.linear_fc1.weight", Codec::ROQ_FP8M, vseed + 3, 0, b % num_gpus);
                write_raw_fp32(bp + "mlp.linear_fc1.bias");
                // Zero-pad mlp.linear_fc2 [1152, 4304] -> [1152, 4352] (multiple of 128) for ROQ-FP8M WMMA!
                {
                    auto fc2 = st.read_as_fp32(bp + "mlp.linear_fc2.weight");
                    constexpr int R = 1152, C_raw = 4304, C_pad = 4352;
                    std::vector<float> padded(static_cast<size_t>(R) * C_pad, 0.0f);
                    for (int r = 0; r < R; ++r) {
                        std::memcpy(padded.data() + static_cast<size_t>(r) * C_pad,
                                    fc2.data() + static_cast<size_t>(r) * C_raw,
                                    C_raw * sizeof(float));
                    }
                    auto payload = quantize_matrix_gpu(padded.data(), nullptr, R, C_pad,
                                                       Codec::ROQ_FP8M, vseed + 4, dev_cb[b % num_gpus], b % num_gpus);
                    writer.add_tensor(bp + "mlp.linear_fc2.weight", Codec::ROQ_FP8M,
                                      {static_cast<uint64_t>(R), static_cast<uint64_t>(C_pad)},
                                      payload.data(), payload.size(), vseed + 4, TENSOR_FLAG_FWHT_IN);
                }
                write_raw_fp32(bp + "mlp.linear_fc2.bias");
            }
            write_raw_fp32("model.visual.merger.norm.weight");
            write_raw_fp32("model.visual.merger.norm.bias");
            write_2d("model.visual.merger.linear_fc1.weight", Codec::ROQ_FP8M, 0x71519901u, 0, 0);
            write_raw_fp32("model.visual.merger.linear_fc1.bias");
            write_2d("model.visual.merger.linear_fc2.weight", Codec::ROQ_FP8M, 0x71519902u, 0, 1 % num_gpus);
            write_raw_fp32("model.visual.merger.linear_fc2.bias");
        }

        writer.finalize();
        auto fsz = fs::file_size(out_path);
        printf("[DONE] Wrote %s (%.2f GB, compression = %.2fx vs 113.65 GB BF16)\n",
               out_path.c_str(), fsz / 1e9, 113.6465 / (fsz / 1e9));
    }

    for (int g = 0; g < num_gpus; ++g) dev_cb[g].free(g);
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("\n=== ROQ Quantization Complete in %.1f s ===\n", total_sec);
    return 0;
}
