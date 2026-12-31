// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/model_registry.h"
#include "roq/deepseek_v4_runtime.h"
#include "roq/hy_v4_flash_runtime.h"
#include "roq/inkling2_runtime.h"
#include "roq/lfm_runtime.h"
#include "roq/mistral5_runtime.h"
#include "roq/muse_glimmer_runtime.h"
#include "roq/runtime.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace roq {

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string read_small_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

} // namespace

const char* model_arch_name(ModelArch arch) {
    switch (arch) {
        case ModelArch::QWEN4:        return "qwen4";
        case ModelArch::MISTRAL5:     return "mistral5";
        case ModelArch::INKLING2:     return "inkling2";
        case ModelArch::MUSE_GLIMMER: return "muse_glimmer";
        case ModelArch::DEEPSEEK_V4:  return "deepseek_v4";
        case ModelArch::LFM3:         return "lfm3";
        case ModelArch::LFM2:         return "lfm2";
        case ModelArch::HY_V4_FLASH:  return "hy_v4_flash";
        default:                      return "unknown";
    }
}

ModelArch parse_model_arch(const std::string& name) {
    std::string k = to_lower(name);
    if (k == "qwen4" || k == "qwen4_exp" || k == "qwen4-35b-a3b") return ModelArch::QWEN4;
    if (k == "mistral5" || k == "nemochonk" || k == "mistral")    return ModelArch::MISTRAL5;
    if (k == "inkling2" || k == "inkling2_loop" || k == "inkling") return ModelArch::INKLING2;
    if (k == "muse_glimmer" || k == "muse-glimmer" || k == "muse") return ModelArch::MUSE_GLIMMER;
    if (k == "deepseek_v4" || k == "deepseek-v4" || k == "intellect4" || k == "intellect-4") return ModelArch::DEEPSEEK_V4;
    if (k == "lfm3" || k == "lfm3_omni" || k == "lfm3_vl" || k == "lfm3_audio" || k == "lfm3-omni") return ModelArch::LFM3;
    if (k == "lfm2" || k == "lfm2_moe" || k == "lfm2_vl" || k == "lfm2.5" || k == "lfm25") return ModelArch::LFM2;
    if (k == "hy_v4_flash" || k == "hy4.1-flash" || k == "hy41-flash" || k == "hy4-flash" || k == "hyv4flash") return ModelArch::HY_V4_FLASH;
    return ModelArch::UNKNOWN;
}

ModelRegistry::ModelRegistry() {
    register_builtin_architectures(*this);
}

ModelRegistry& ModelRegistry::instance() {
    static ModelRegistry reg;
    return reg;
}

void ModelRegistry::register_arch(ArchDescriptor desc) {
    for (auto& existing : archs_) {
        if (existing.arch == desc.arch) {
            existing = std::move(desc);
            return;
        }
    }
    archs_.push_back(std::move(desc));
}

const ArchDescriptor* ModelRegistry::find(ModelArch arch) const {
    for (const auto& d : archs_) {
        if (d.arch == arch) return &d;
    }
    return nullptr;
}

const ArchDescriptor* ModelRegistry::find(const std::string& name) const {
    ModelArch a = parse_model_arch(name);
    if (a != ModelArch::UNKNOWN) return find(a);
    std::string k = to_lower(name);
    for (const auto& d : archs_) {
        if (to_lower(d.name) == k) return &d;
    }
    return nullptr;
}

std::vector<ArchDescriptor> ModelRegistry::list() const {
    return archs_;
}

ModelArch ModelRegistry::detect_arch_from_json(const std::string& json_text) {
    if (json_text.empty()) return ModelArch::UNKNOWN;
    std::string low = to_lower(json_text);

    // 0. Tencent Hy4.1-flash (check BEFORE Qwen4/DeepSeek-V4 to avoid ple_layer_ids/engram overlap!)
    if (low.find("hy_v4_flash") != std::string::npos ||
        low.find("hyv4flash") != std::string::npos ||
        low.find("hy4.1-flash") != std::string::npos) {
        return ModelArch::HY_V4_FLASH;
    }

    // 1. Qwen4 (Qwen4Exp / Qwen4-35B-A3B: GDN + QSA + HC + PLE)
    if (low.find("qwen4") != std::string::npos ||
        low.find("hyper_connection") != std::string::npos ||
        low.find("ple_layer_ids") != std::string::npos) {
        return ModelArch::QWEN4;
    }

    // 2. Inkling-2-Mini (thinkingmachines/Inkling-2-Mini: inkling2_loop + attn_res + sconv)
    if (low.find("inkling2") != std::string::npos ||
        low.find("n_layers_per_attn_res_block") != std::string::npos ||
        low.find("sconv_kernel_size") != std::string::npos) {
        return ModelArch::INKLING2;
    }

    // 3. Mistral-5 / NemoChonk (params.json: dsa + expert_latent_dim / shortcut_moe_pos1 / mistral5)
    if (low.find("mistral5") != std::string::npos ||
        low.find("nemochonk") != std::string::npos ||
        (low.find("\"dsa\"") != std::string::npos && low.find("\"expert_latent_dim\"") != std::string::npos) ||
        low.find("shortcut_moe_pos1") != std::string::npos) {
        return ModelArch::MISTRAL5;
    }

    // 4. Meta Muse-Glimmer (muse_glimmer)
    if (low.find("muse_glimmer") != std::string::npos ||
        low.find("muse-glimmer") != std::string::npos) {
        return ModelArch::MUSE_GLIMMER;
    }

    // 5. DeepSeek-V4 / PrimeIntellect INTELLECT-4
    if (low.find("deepseek_v4") != std::string::npos ||
        low.find("deepseek-v4") != std::string::npos ||
        low.find("intellect-4") != std::string::npos ||
        low.find("intellect4") != std::string::npos) {
        return ModelArch::DEEPSEEK_V4;
    }

    // 6. LiquidAI LFM3 (check BEFORE LFM2 since LFM3-Omni nests an LFM2 audio encoder!)
    if (low.find("lfm3") != std::string::npos) {
        return ModelArch::LFM3;
    }

    // 7. LiquidAI LFM2 / LFM2.5 (Dense, MoE, VL)
    if (low.find("lfm2") != std::string::npos) {
        return ModelArch::LFM2;
    }

    return ModelArch::UNKNOWN;
}

ModelArch ModelRegistry::detect_arch_from_roq(const std::string& roq_path) {
    RoqReader reader(roq_path);
    ModelArch arch = detect_arch_from_json(reader.metadata_json());
    if (arch != ModelArch::UNKNOWN) return arch;

    // Fallback: inspect tensor name signatures for legacy .roq checkpoints
    if (reader.find_tensor("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight") != nullptr ||
        reader.find_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight") != nullptr) {
        return ModelArch::QWEN4;
    }
    return ModelArch::UNKNOWN;
}

ModelArch ModelRegistry::detect_arch_from_dir(const std::string& model_dir) {
    fs::path dir(model_dir);
    for (const char* fname : {"config.json", "params.json"}) {
        fs::path p = dir / fname;
        if (fs::exists(p)) {
            ModelArch arch = detect_arch_from_json(read_small_file(p.string()));
            if (arch != ModelArch::UNKNOWN) return arch;
        }
    }
    return ModelArch::UNKNOWN;
}

std::unique_ptr<IModelEngine> ModelRegistry::create_engine(ModelArch arch) const {
    const ArchDescriptor* d = find(arch);
    if (!d) {
        throw std::runtime_error(std::string("Unknown model architecture: ") + model_arch_name(arch));
    }
    if (!d->engine_ready || !d->create_engine) {
        throw std::runtime_error("Architecture '" + d->name + "' (" + d->display_name +
                                 ") is registered in ModelRegistry for auto-detection, "
                                 "but its gfx1201 inference plug-in is not yet implemented.");
    }
    return d->create_engine();
}

std::unique_ptr<IModelEngine> ModelRegistry::open_roq(const std::string& roq_path,
                                                      int tp_size, KVCodec kv_codec,
                                                      int max_ctx, int max_prefill_chunk,
                                                      ModelArch force_arch,
                                                      int pp_size) const {
    ModelArch arch = (force_arch != ModelArch::UNKNOWN) ? force_arch : detect_arch_from_roq(roq_path);
    if (arch == ModelArch::UNKNOWN) {
        throw std::runtime_error("Could not auto-detect model architecture from .roq file: " + roq_path +
                                 " (pass --arch <name> to override)");
    }
    auto eng = create_engine(arch);
    if (pp_size > 1) {
        if (tp_size > 1) {
            throw std::runtime_error("Cannot combine --tp " + std::to_string(tp_size) +
                                     " with --pp " + std::to_string(pp_size) +
                                     " yet; pass --tp 1 --pp " + std::to_string(pp_size) + " for layer splitting.");
        }
        eng->load_roq_pp(roq_path, pp_size, kv_codec, max_ctx, max_prefill_chunk);
    } else {
        eng->load_roq(roq_path, tp_size, kv_codec, max_ctx, max_prefill_chunk);
    }
    return eng;
}

std::unique_ptr<IModelEngine> ModelRegistry::open_bf16_reference(const std::string& model_dir,
                                                                 int tp_size, int max_ctx,
                                                                 int max_prefill_chunk,
                                                                 ModelArch force_arch) const {
    ModelArch arch = (force_arch != ModelArch::UNKNOWN) ? force_arch : detect_arch_from_dir(model_dir);
    if (arch == ModelArch::UNKNOWN) {
        throw std::runtime_error("Could not auto-detect model architecture from directory: " + model_dir);
    }
    auto eng = create_engine(arch);
    eng->load_bf16_reference(model_dir, tp_size, max_ctx, max_prefill_chunk);
    return eng;
}

void register_builtin_architectures(ModelRegistry& reg) {
    // 1. Qwen4 (Full AMD RDNA 4 gfx1201 Persistent Decode + MTP-3 + Vision + 1M ROQ-KV4 + Continuous Batching)
    reg.register_arch({
        ModelArch::QWEN4,
        "qwen4",
        "Qwen4-35B-A3B (Hybrid GDN + QSA + HC + 256E MoE + PLE + ViT)",
        "Production gfx1201 plug-in: 1-launch persistent decode, dynamic 1M ROQ-KV4, MTP-3, 27L ViT, B=1..64 batching",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<RoqEngine>(); }
    });

    // 2. Mistral-5 / NemoChonk (Full AMD RDNA 4 gfx1201 GDP + DSA + 512E Latent Shortcut MoE + Tekken v15 + MTP)
    reg.register_arch({
        ModelArch::MISTRAL5,
        "mistral5",
        "Mistral-5 / NemoChonk (Nano-95B-A7B & Flash-422B-A24B)",
        "Production gfx1201 plug-in: 3-stream Wide Residual, GDP Householder-3, DSA top-2048 1M ctx, 512E Latent MoE, Tekken v15, MTP",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<Mistral5Engine>(); }
    });

    // 3. Inkling-2-Mini (Full AMD RDNA 4 gfx1201 Looped AttnRes + SWA-1024 + sconv + 128E MoE)
    reg.register_arch({
        ModelArch::INKLING2,
        "inkling2",
        "ThinkingMachines Inkling-2-Mini (Looped AttnRes + SWA + 128E MoE)",
        "Production gfx1201 plug-in: 24L/48V looped core, AttnRes, SWA-1024 + 8 global 1M ctx, sconv, native NVFP4/ROQ 128E SiTU MoE",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<Inkling2Engine>(); }
    });

    // 4. Meta Muse-Glimmer-1.5-30B (Full AMD RDNA 4 gfx1201 Dense 3:1 SWA-2048/NoPE GQA + Sigmoid Gate + SwiGLU)
    reg.register_arch({
        ModelArch::MUSE_GLIMMER,
        "muse_glimmer",
        "Meta Muse-Glimmer-1.5-30B (Dense 3:1 SWA-2048/NoPE GQA + SwiGLU)",
        "Production gfx1201 plug-in: 52L dense SwiGLU (H=6656, I=19968, 32Q/2KV GQA, SWA-2048 + 13 NoPE 1M ctx, 3.87 QK-norm, softcap=20)",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<MuseGlimmerEngine>(); }
    });

    // 5. DeepSeek-V4.1-Flash (Full AMD RDNA 4 gfx1201 CSA2 + mHC + Engram + 384E SwiGLU-Clamp MoE)
    reg.register_arch({
        ModelArch::DEEPSEEK_V4,
        "deepseek_v4",
        "DeepSeek-V4.1-Flash-1214 (CSA2 + mHC + Engram + 384E MoE)",
        "Production gfx1201 plug-in: 40L CSA2 1M ctx (<0.9 GB KV), 4-stream Sinkhorn mHC, zero-VRAM mmap Engram, 3-tier ROQ v4 384E MoE",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<DeepSeekV4Engine>(); }
    });

    // 6. LiquidAI LFM3 (Tri-Hybrid ShortConv-7 + SWA-256 + Partial-RoPE GQA + Vision/Video + Audio Input & 24kHz Speech Output)
    reg.register_arch({
        ModelArch::LFM3,
        "lfm3",
        "LiquidAI LFM3 (LFM3-Omni-2B, LFM3-VL-2B, LFM3-Audio-2B, LFM3-1.7B)",
        "Production gfx1201 plug-in: 24L ShortConv-7 + SWA/GQA + sandwich norms + 14L hybrid ViT (img+video) + 17L audio enc + 24kHz speech out",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<LfmEngine>(true); }
    });

    // 7. LiquidAI LFM2 / LFM2.5 (Hybrid ShortConv-3 + GQA — Dense, 32E/64E Sigmoid-Biased MoE, SigLIP2 VL)
    reg.register_arch({
        ModelArch::LFM2,
        "lfm2",
        "LiquidAI LFM2 / LFM2.5 (Dense 1.2B-2.6B, MoE 8B-A1B & 24B-A2B, VL 1.6B-3B)",
        "Production gfx1201 plug-in: ShortConv-3 + QK-RMSNorm GQA + 32E/64E sigmoid-biased SwiGLU MoE + SigLIP2 ViT + 1M dynamic KV",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<LfmEngine>(false); }
    });

    // 8. Tencent Hy4.1-flash (42L iHC + Hybrid Gated MLA DSA/SWA + 512E LatentMoE + Engram + 27L SigLIP2 ViT)
    reg.register_arch({
        ModelArch::HY_V4_FLASH,
        "hy_v4_flash",
        "Tencent Hy4.1-flash (220B-A12B: iHC + Hybrid MLA DSA/SWA + 512E LatentMoE + Engram + 27L ViT)",
        "Production gfx1201 plug-in: 4-stream iHC, 12 DSA + 30 SWA-512 absorbed MLA 1M ctx, 512E LatentMoE, zero-VRAM mmap Engram, 27L ViT",
        true,
        []() -> std::unique_ptr<IModelEngine> { return std::make_unique<HyV4FlashEngine>(); }
    });
}

} // namespace roq
