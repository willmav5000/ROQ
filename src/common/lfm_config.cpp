// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lfm_config.h"
#include "roq/json.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

namespace {

int get_int_or(const Json& obj, const char* key, int def_val) {
    if (!obj.is_object() || !obj.contains(key)) return def_val;
    const Json& v = obj.get(key);
    if (v.is_null()) return def_val;
    if (v.is_int()) return static_cast<int>(v.as_int());
    if (v.is_number()) return static_cast<int>(v.as_double());
    return def_val;
}

float get_float_or(const Json& obj, const char* key, float def_val) {
    if (!obj.is_object() || !obj.contains(key)) return def_val;
    const Json& v = obj.get(key);
    if (v.is_null()) return def_val;
    if (v.is_number()) return static_cast<float>(v.as_double());
    return def_val;
}

bool get_bool_or(const Json& obj, const char* key, bool def_val) {
    if (!obj.is_object() || !obj.contains(key)) return def_val;
    const Json& v = obj.get(key);
    if (v.is_bool()) return v.as_bool();
    if (v.is_int()) return v.as_int() != 0;
    return def_val;
}

std::string get_str_or(const Json& obj, const char* key, const std::string& def_val) {
    if (!obj.is_object() || !obj.contains(key)) return def_val;
    const Json& v = obj.get(key);
    if (v.is_string()) return v.as_string();
    return def_val;
}

int adjust_lfm2_ff_dim(const Json& tc, int raw_inter) {
    bool auto_adj = get_bool_or(tc, "block_auto_adjust_ff_dim", false);
    if (!auto_adj) return raw_inter;
    int inter = static_cast<int>((2.0 * raw_inter) / 3.0);
    float mult = get_float_or(tc, "block_ffn_dim_multiplier", 1.0f);
    int mult_of = get_int_or(tc, "block_multiple_of", 256);
    if (mult_of <= 0) mult_of = 256;
    inter = static_cast<int>(mult * inter);
    inter = mult_of * ((inter + mult_of - 1) / mult_of);
    return inter;
}

std::vector<LfmLayerKind> parse_layer_types(const Json& tc, int num_layers) {
    std::vector<LfmLayerKind> out;
    if (tc.is_object() && tc.contains("layer_types") && tc.get("layer_types").is_array()) {
        for (const auto& item : tc.get("layer_types").as_array()) {
            std::string s = item.as_string();
            if (s == "full_attention")         out.push_back(LfmLayerKind::FULL_ATTENTION);
            else if (s == "sliding_attention") out.push_back(LfmLayerKind::SLIDING_ATTENTION);
            else                               out.push_back(LfmLayerKind::CONV);
        }
    } else if (tc.is_object() && tc.contains("full_attn_idxs") && tc.get("full_attn_idxs").is_array()) {
        out.assign(num_layers, LfmLayerKind::CONV);
        for (const auto& idx : tc.get("full_attn_idxs").as_array()) {
            int i = static_cast<int>(idx.as_int());
            if (i >= 0 && i < num_layers) out[i] = LfmLayerKind::FULL_ATTENTION;
        }
    }
    if (static_cast<int>(out.size()) < num_layers) {
        out.resize(num_layers, LfmLayerKind::FULL_ATTENTION);
    }
    return out;
}

} // namespace

LfmConfig LfmConfig::from_json_str(const std::string& json_text) {
    Json root;
    if (!Json::try_parse(json_text, root) || !root.is_object()) {
        throw std::runtime_error("LfmConfig: invalid JSON config");
    }

    LfmConfig cfg;
    // Handle ROQ .roq metadata wrapper {"arch":..., "config": {...}} if present
    const Json& j = (root.contains("config") && root.get("config").is_object()) ? root.get("config") : root;

    cfg.model_type = get_str_or(j, "model_type", "");
    std::string arch_str = get_str_or(root, "arch", "");

    // Text sub-config (LFM3-Omni, LFM3-VL, LFM2-VL nest backbone under text_config)
    const Json& tc = (j.contains("text_config") && j.get("text_config").is_object()) ? j.get("text_config") : j;
    std::string text_type = get_str_or(tc, "model_type", cfg.model_type);

    cfg.is_lfm3 = (cfg.model_type.find("lfm3") != std::string::npos ||
                   text_type.find("lfm3") != std::string::npos ||
                   arch_str == "lfm3");
    if (cfg.model_type.empty()) cfg.model_type = cfg.is_lfm3 ? "lfm3" : "lfm2";

    cfg.vocab_size = get_int_or(tc, "vocab_size", 128000);
    cfg.hidden_size = get_int_or(tc, "hidden_size", get_int_or(tc, "block_dim", 2048));
    int raw_inter = get_int_or(tc, "intermediate_size", get_int_or(tc, "block_ff_dim", 7680));
    cfg.intermediate_size = cfg.is_lfm3 ? raw_inter : adjust_lfm2_ff_dim(tc, raw_inter);
    cfg.num_hidden_layers = get_int_or(tc, "num_hidden_layers", 24);
    cfg.num_attention_heads = get_int_or(tc, "num_attention_heads", get_int_or(tc, "num_heads", cfg.is_lfm3 ? 16 : 32));
    cfg.num_key_value_heads = get_int_or(tc, "num_key_value_heads", cfg.is_lfm3 ? 4 : 8);
    cfg.head_dim = get_int_or(tc, "head_dim", cfg.hidden_size / std::max(1, cfg.num_attention_heads));
    cfg.max_position_embeddings = get_int_or(tc, "max_position_embeddings", 128000);
    cfg.norm_eps = get_float_or(tc, "norm_eps", get_float_or(tc, "block_norm_eps", 1e-5f));

    cfg.conv_L_cache = get_int_or(tc, "conv_L_cache", cfg.is_lfm3 ? 7 : 3);
    cfg.conv_bias = get_bool_or(tc, "conv_bias", false);
    cfg.sliding_window = get_int_or(tc, "sliding_window", 256);
    cfg.use_sandwich_norm = get_bool_or(tc, "use_sandwich_norm", cfg.is_lfm3);
    cfg.has_attn_gate = get_bool_or(tc, "has_attn_gate", cfg.is_lfm3);
    cfg.tie_word_embeddings = get_bool_or(j, "tie_word_embeddings",
                              get_bool_or(tc, "tie_word_embeddings",
                              get_bool_or(tc, "tie_embedding", true)));
    cfg.layer_types = parse_layer_types(tc, cfg.num_hidden_layers);

    // RoPE parameters: LFM3 nests under rope_parameters.{full_attention, sliding_attention};
    // LFM2 uses either rope_parameters.rope_theta or flat rope_theta.
    cfg.full_rope_theta = get_float_or(tc, "rope_theta", 1000000.0f);
    cfg.full_partial_rotary_factor = cfg.is_lfm3 ? 0.5f : 1.0f;
    cfg.sliding_rope_theta = 10000.0f;
    cfg.sliding_partial_rotary_factor = 1.0f;
    if (tc.contains("rope_parameters") && tc.get("rope_parameters").is_object()) {
        const Json& rp = tc.get("rope_parameters");
        if (rp.contains("rope_theta")) {
            cfg.full_rope_theta = get_float_or(rp, "rope_theta", cfg.full_rope_theta);
            cfg.full_partial_rotary_factor = get_float_or(rp, "partial_rotary_factor", cfg.full_partial_rotary_factor);
        }
        if (rp.contains("full_attention") && rp.get("full_attention").is_object()) {
            const Json& fa = rp.get("full_attention");
            cfg.full_rope_theta = get_float_or(fa, "rope_theta", cfg.full_rope_theta);
            cfg.full_partial_rotary_factor = get_float_or(fa, "partial_rotary_factor", 0.5f);
        }
        if (rp.contains("sliding_attention") && rp.get("sliding_attention").is_object()) {
            const Json& sa = rp.get("sliding_attention");
            cfg.sliding_rope_theta = get_float_or(sa, "rope_theta", 10000.0f);
            cfg.sliding_partial_rotary_factor = get_float_or(sa, "partial_rotary_factor", 1.0f);
        }
    }

    // MoE (LFM2-MoE)
    cfg.num_experts = get_int_or(tc, "num_experts", 0);
    cfg.is_moe = (cfg.num_experts > 0) || (cfg.model_type.find("moe") != std::string::npos);
    if (cfg.is_moe) {
        cfg.num_experts_per_tok = get_int_or(tc, "num_experts_per_tok", 4);
        cfg.num_dense_layers = get_int_or(tc, "num_dense_layers", 2);
        cfg.moe_intermediate_size = get_int_or(tc, "moe_intermediate_size", 1792);
        cfg.use_expert_bias = get_bool_or(tc, "use_expert_bias", true);
        cfg.norm_topk_prob = get_bool_or(tc, "norm_topk_prob", true);
        cfg.routed_scaling_factor = get_float_or(tc, "routed_scaling_factor", 1.0f);
    }

    // Special token IDs
    cfg.pad_token_id = get_int_or(tc, "pad_token_id", get_int_or(j, "pad_token_id", cfg.vocab_size >= 100000 ? 124893 : 0));
    cfg.bos_token_id = get_int_or(tc, "bos_token_id", get_int_or(j, "bos_token_id", cfg.vocab_size >= 100000 ? 124894 : 1));
    cfg.eos_token_id = get_int_or(tc, "eos_token_id", get_int_or(j, "eos_token_id", cfg.vocab_size >= 100000 ? 124900 : 7));

    // Vision sub-config (LFM3-VL / LFM3-Omni / LFM2-VL)
    if (j.contains("vision_config") && j.get("vision_config").is_object()) {
        const Json& vc = j.get("vision_config");
        cfg.vision.present = true;
        std::string vtype = get_str_or(vc, "model_type", "");
        cfg.vision.is_lfm3_vl = (vtype == "lfm3_vl_vision" || cfg.is_lfm3);
        cfg.vision.hidden_size = get_int_or(vc, "hidden_size", cfg.vision.is_lfm3_vl ? 1024 : 1152);
        cfg.vision.intermediate_size = get_int_or(vc, "intermediate_size", cfg.vision.is_lfm3_vl ? 2560 : 4304);
        cfg.vision.num_hidden_layers = get_int_or(vc, "num_hidden_layers", cfg.vision.is_lfm3_vl ? 14 : 27);
        cfg.vision.num_attention_heads = get_int_or(vc, "num_attention_heads", 16);
        cfg.vision.num_key_value_heads = get_int_or(vc, "num_key_value_heads",
                                         cfg.vision.is_lfm3_vl ? 8 : cfg.vision.num_attention_heads);
        cfg.vision.head_dim = cfg.vision.hidden_size / std::max(1, cfg.vision.num_attention_heads);
        cfg.vision.patch_size = get_int_or(vc, "patch_size", 16);
        cfg.vision.spatial_merge_size = get_int_or(vc, "spatial_merge_size", get_int_or(j, "downsample_factor", 2));
        cfg.vision.temporal_patch_size = get_int_or(vc, "temporal_patch_size", cfg.vision.is_lfm3_vl ? 2 : 1);
        cfg.vision.conv_kernel_size = get_int_or(vc, "conv_kernel_size", 3);
        cfg.vision.norm_eps = get_float_or(vc, "norm_eps", get_float_or(vc, "layer_norm_eps",
                                           cfg.vision.is_lfm3_vl ? 1e-5f : 1e-6f));
        if (vc.contains("rope_parameters") && vc.get("rope_parameters").is_object()) {
            cfg.vision.rope_theta = get_float_or(vc.get("rope_parameters"), "rope_theta", 1000000.0f);
        }
        cfg.vision.layer_types = parse_layer_types(vc, cfg.vision.num_hidden_layers);
        cfg.vision.projector_hidden_size = get_int_or(j, "projector_hidden_size", cfg.vision.is_lfm3_vl ? 4096 : 2048);
        cfg.vision.projector_bias = get_bool_or(j, "projector_bias", true);
        cfg.vision.projector_use_layernorm = get_bool_or(j, "projector_use_layernorm", cfg.vision.is_lfm3_vl);
        cfg.vision.projector_layer_norm_eps = get_float_or(j, "projector_layer_norm_eps", 1e-6f);
        cfg.vision.siglip_num_patches = get_int_or(vc, "num_patches", 256);
        cfg.vision.image_token_id = get_int_or(j, "image_token_id", cfg.vision.is_lfm3_vl ? 125030 : 124907);
        cfg.vision.video_token_id = get_int_or(j, "video_token_id", 125029);
    }

    // Audio input encoder sub-config (LFM3-Omni / LFM3-Audio)
    if (j.contains("audio_encoder_config") && j.get("audio_encoder_config").is_object()) {
        const Json& ac = j.get("audio_encoder_config");
        cfg.audio_enc.present = true;
        cfg.audio_enc.num_mel_bins = get_int_or(ac, "num_mel_bins", 128);
        cfg.audio_enc.conv_channels = get_int_or(ac, "conv_channels", 256);
        cfg.audio_enc.hidden_size = get_int_or(ac, "hidden_size", 768);
        cfg.audio_enc.sliding_window = get_int_or(ac, "sliding_window", 32);
        if (ac.contains("text_config") && ac.get("text_config").is_object()) {
            const Json& atc = ac.get("text_config");
            int raw_ai = get_int_or(atc, "intermediate_size", 2560);
            cfg.audio_enc.intermediate_size = adjust_lfm2_ff_dim(atc, raw_ai);
            cfg.audio_enc.num_hidden_layers = get_int_or(atc, "num_hidden_layers", 17);
            cfg.audio_enc.num_attention_heads = get_int_or(atc, "num_attention_heads", 8);
            cfg.audio_enc.num_key_value_heads = get_int_or(atc, "num_key_value_heads", 4);
            cfg.audio_enc.head_dim = cfg.audio_enc.hidden_size / std::max(1, cfg.audio_enc.num_attention_heads);
            cfg.audio_enc.conv_L_cache = get_int_or(atc, "conv_L_cache", 3);
            cfg.audio_enc.norm_eps = get_float_or(atc, "norm_eps", 1e-5f);
            if (atc.contains("rope_parameters") && atc.get("rope_parameters").is_object()) {
                cfg.audio_enc.rope_theta = get_float_or(atc.get("rope_parameters"), "rope_theta", 1000000.0f);
            }
            cfg.audio_enc.layer_types = parse_layer_types(atc, cfg.audio_enc.num_hidden_layers);
        }
        cfg.audio_enc.audio_token_id = get_int_or(j, "audio_token_id", 125031);
    }

    // Audio output (Depth Decoder + LiquidCodec)
    if (j.contains("depth_config") && j.get("depth_config").is_object()) {
        const Json& dc = j.get("depth_config");
        cfg.audio_out.present = true;
        cfg.audio_out.num_codebooks = get_int_or(j, "num_codebooks", 12);
        cfg.audio_out.codebook_size = get_int_or(j, "codebook_size", 2017);
        cfg.audio_out.audio_eos_code = get_int_or(j, "audio_eos_code", 2016);
        cfg.audio_out.interleaved_n_text = get_int_or(j, "interleaved_n_text", 6);
        cfg.audio_out.interleaved_n_audio = get_int_or(j, "interleaved_n_audio", 12);
        cfg.audio_out.depth_hidden_size = get_int_or(dc, "hidden_size", 1024);
        cfg.audio_out.depth_intermediate_size = get_int_or(dc, "intermediate_size", 2816);
        cfg.audio_out.depth_num_layers = get_int_or(dc, "num_hidden_layers", 3);
        cfg.audio_out.depth_num_heads = get_int_or(dc, "num_attention_heads", 32);
        cfg.audio_out.depth_num_kv_heads = get_int_or(dc, "num_key_value_heads", 8);
        cfg.audio_out.depth_head_dim = get_int_or(dc, "head_dim", 32);
        cfg.audio_out.depth_norm_eps = get_float_or(dc, "norm_eps", 1e-5f);
        cfg.audio_out.audio_start_token_id = get_int_or(j, "audio_start_token_id", 125012);
        cfg.audio_out.text_end_token_id = get_int_or(j, "text_end_token_id", 125014);
        cfg.audio_out.mixed_start_token_id = get_int_or(j, "mixed_start_token_id", 125015);
        cfg.audio_out.audio_out_token_id = get_int_or(j, "audio_out_token_id", 125032);
    }

    // Human-readable model name
    if (root.contains("model") && root.get("model").is_string()) {
        cfg.model_name = root.get("model").as_string();
    } else if (cfg.is_lfm3) {
        if (cfg.vision.present && cfg.audio_enc.present) cfg.model_name = "LFM3-Omni-2B";
        else if (cfg.vision.present)                     cfg.model_name = "LFM3-VL-2B";
        else if (cfg.audio_enc.present)                  cfg.model_name = "LFM3-Audio-2B";
        else                                             cfg.model_name = "LFM3-1.7B";
    } else {
        if (cfg.is_moe) {
            cfg.model_name = (cfg.num_experts >= 64) ? "LFM2.5-24B-A2B" : "LFM2.5-8B-A1B";
        } else if (cfg.vision.present) {
            cfg.model_name = (cfg.num_hidden_layers >= 28) ? "LFM2.5-VL-3B" : "LFM2.5-VL-1.6B";
        } else {
            cfg.model_name = (cfg.num_hidden_layers >= 28) ? "LFM2.5-2.6B" : "LFM2.5-1.2B";
        }
    }

    return cfg;
}

LfmConfig LfmConfig::from_json_file(const std::string& config_json_path) {
    std::ifstream ifs(config_json_path);
    if (!ifs) throw std::runtime_error("Cannot open LFM config.json: " + config_json_path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return from_json_str(ss.str());
}

std::string LfmConfig::to_metadata_json(const std::string& tier_name) const {
    auto layer_arr = [](const std::vector<LfmLayerKind>& lt) {
        Json a = Json::array();
        for (auto k : lt) {
            if (k == LfmLayerKind::FULL_ATTENTION)         a.push_back("full_attention");
            else if (k == LfmLayerKind::SLIDING_ATTENTION) a.push_back("sliding_attention");
            else                                           a.push_back("conv");
        }
        return a;
    };

    Json tc = Json::object();
    tc.set("model_type", is_lfm3 ? "lfm3" : (is_moe ? "lfm2_moe" : "lfm2"));
    tc.set("vocab_size", vocab_size);
    tc.set("hidden_size", hidden_size);
    tc.set("intermediate_size", intermediate_size);
    tc.set("block_auto_adjust_ff_dim", false); // already resolved!
    tc.set("num_hidden_layers", num_hidden_layers);
    tc.set("num_attention_heads", num_attention_heads);
    tc.set("num_key_value_heads", num_key_value_heads);
    tc.set("head_dim", head_dim);
    tc.set("max_position_embeddings", max_position_embeddings);
    tc.set("norm_eps", static_cast<double>(norm_eps));
    tc.set("conv_L_cache", conv_L_cache);
    tc.set("conv_bias", conv_bias);
    tc.set("sliding_window", sliding_window);
    tc.set("use_sandwich_norm", use_sandwich_norm);
    tc.set("has_attn_gate", has_attn_gate);
    tc.set("tie_word_embeddings", tie_word_embeddings);
    tc.set("layer_types", layer_arr(layer_types));

    Json rp = Json::object();
    Json fa = Json::object();
    fa.set("rope_theta", static_cast<double>(full_rope_theta));
    fa.set("partial_rotary_factor", static_cast<double>(full_partial_rotary_factor));
    rp.set("full_attention", std::move(fa));
    Json sa = Json::object();
    sa.set("rope_theta", static_cast<double>(sliding_rope_theta));
    sa.set("partial_rotary_factor", static_cast<double>(sliding_partial_rotary_factor));
    rp.set("sliding_attention", std::move(sa));
    tc.set("rope_parameters", std::move(rp));

    if (is_moe) {
        tc.set("num_experts", num_experts);
        tc.set("num_experts_per_tok", num_experts_per_tok);
        tc.set("num_dense_layers", num_dense_layers);
        tc.set("moe_intermediate_size", moe_intermediate_size);
        tc.set("use_expert_bias", use_expert_bias);
        tc.set("norm_topk_prob", norm_topk_prob);
        tc.set("routed_scaling_factor", static_cast<double>(routed_scaling_factor));
    }
    tc.set("pad_token_id", pad_token_id);
    tc.set("bos_token_id", bos_token_id);
    tc.set("eos_token_id", eos_token_id);

    Json cfg_j = Json::object();
    cfg_j.set("model_type", model_type);
    cfg_j.set("tie_word_embeddings", tie_word_embeddings);
    cfg_j.set("text_config", std::move(tc));

    if (vision.present) {
        Json vc = Json::object();
        vc.set("model_type", vision.is_lfm3_vl ? "lfm3_vl_vision" : "siglip2_vision_model");
        vc.set("hidden_size", vision.hidden_size);
        vc.set("intermediate_size", vision.intermediate_size);
        vc.set("num_hidden_layers", vision.num_hidden_layers);
        vc.set("num_attention_heads", vision.num_attention_heads);
        vc.set("num_key_value_heads", vision.num_key_value_heads);
        vc.set("patch_size", vision.patch_size);
        vc.set("spatial_merge_size", vision.spatial_merge_size);
        vc.set("temporal_patch_size", vision.temporal_patch_size);
        vc.set("conv_kernel_size", vision.conv_kernel_size);
        vc.set("norm_eps", static_cast<double>(vision.norm_eps));
        vc.set("num_patches", vision.siglip_num_patches);
        Json vrp = Json::object();
        vrp.set("rope_theta", static_cast<double>(vision.rope_theta));
        vc.set("rope_parameters", std::move(vrp));
        vc.set("layer_types", layer_arr(vision.layer_types));
        cfg_j.set("vision_config", std::move(vc));
        cfg_j.set("downsample_factor", vision.spatial_merge_size);
        cfg_j.set("projector_hidden_size", vision.projector_hidden_size);
        cfg_j.set("projector_bias", vision.projector_bias);
        cfg_j.set("projector_use_layernorm", vision.projector_use_layernorm);
        cfg_j.set("projector_layer_norm_eps", static_cast<double>(vision.projector_layer_norm_eps));
        cfg_j.set("image_token_id", vision.image_token_id);
        cfg_j.set("video_token_id", vision.video_token_id);
    }

    if (audio_enc.present) {
        Json ac = Json::object();
        ac.set("model_type", "lfm3_omni_encoder");
        ac.set("num_mel_bins", audio_enc.num_mel_bins);
        ac.set("conv_channels", audio_enc.conv_channels);
        ac.set("hidden_size", audio_enc.hidden_size);
        ac.set("sliding_window", audio_enc.sliding_window);
        Json atc = Json::object();
        atc.set("hidden_size", audio_enc.hidden_size);
        atc.set("intermediate_size", audio_enc.intermediate_size);
        atc.set("block_auto_adjust_ff_dim", false);
        atc.set("num_hidden_layers", audio_enc.num_hidden_layers);
        atc.set("num_attention_heads", audio_enc.num_attention_heads);
        atc.set("num_key_value_heads", audio_enc.num_key_value_heads);
        atc.set("conv_L_cache", audio_enc.conv_L_cache);
        atc.set("norm_eps", static_cast<double>(audio_enc.norm_eps));
        Json arp = Json::object();
        arp.set("rope_theta", static_cast<double>(audio_enc.rope_theta));
        atc.set("rope_parameters", std::move(arp));
        atc.set("layer_types", layer_arr(audio_enc.layer_types));
        ac.set("text_config", std::move(atc));
        cfg_j.set("audio_encoder_config", std::move(ac));
        cfg_j.set("audio_token_id", audio_enc.audio_token_id);
    }

    if (audio_out.present) {
        Json dc = Json::object();
        dc.set("hidden_size", audio_out.depth_hidden_size);
        dc.set("intermediate_size", audio_out.depth_intermediate_size);
        dc.set("num_hidden_layers", audio_out.depth_num_layers);
        dc.set("num_attention_heads", audio_out.depth_num_heads);
        dc.set("num_key_value_heads", audio_out.depth_num_kv_heads);
        dc.set("head_dim", audio_out.depth_head_dim);
        dc.set("norm_eps", static_cast<double>(audio_out.depth_norm_eps));
        cfg_j.set("depth_config", std::move(dc));
        cfg_j.set("num_codebooks", audio_out.num_codebooks);
        cfg_j.set("codebook_size", audio_out.codebook_size);
        cfg_j.set("audio_eos_code", audio_out.audio_eos_code);
        cfg_j.set("interleaved_n_text", audio_out.interleaved_n_text);
        cfg_j.set("interleaved_n_audio", audio_out.interleaved_n_audio);
        cfg_j.set("audio_start_token_id", audio_out.audio_start_token_id);
        cfg_j.set("text_end_token_id", audio_out.text_end_token_id);
        cfg_j.set("mixed_start_token_id", audio_out.mixed_start_token_id);
        cfg_j.set("audio_out_token_id", audio_out.audio_out_token_id);
    }

    Json root = Json::object();
    root.set("arch", is_lfm3 ? "lfm3" : "lfm2");
    root.set("model", model_name);
    root.set("tier", tier_name);
    root.set("config", std::move(cfg_j));
    return root.dump();
}

} // namespace roq
