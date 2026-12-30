// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/json.h"
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace roq {

struct MuseGlimmerDFlashConfig {
    bool  enabled = false;
    int   hidden_size = 6656;
    int   intermediate_size = 19968;
    int   num_hidden_layers = 5;
    int   num_attention_heads = 32;
    int   num_key_value_heads = 8;
    int   head_dim = 128;
    int   vocab_size = 202048;
    int   sliding_window = 2048;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;

    int     block_size = 16;
    int32_t mask_token_id = 201818;
    int     conv_kernel_size = 2;
    int     conv_group_size = 16;
    int     selector_rank = 256;
    int     selector_top_k = 16;
    float   input_embedding_scale = 1.0f;
    float   output_multiplier = 1.0f;
    float   final_logit_softcapping = 0.0f;
    std::vector<int> target_layer_ids = {1, 13, 25, 37, 49};

    int num_spec_tokens() const { return (block_size > 1) ? (block_size - 1) : 0; }
    int num_target_features() const { return static_cast<int>(target_layer_ids.size()); }
    int conv_num_groups() const { return (conv_group_size > 0) ? (hidden_size / conv_group_size) : 0; }

    static MuseGlimmerDFlashConfig from_json_object(const Json& root) {
        MuseGlimmerDFlashConfig d;
        if (!root.is_object()) return d;
        auto get_i = [](const Json& o, const char* k, int def) {
            return (o.contains(k) && !o.get(k).is_null()) ? static_cast<int>(o.get(k).as_int(def)) : def;
        };
        auto get_f = [](const Json& o, const char* k, float def) {
            return (o.contains(k) && !o.get(k).is_null()) ? static_cast<float>(o.get(k).as_double(def)) : def;
        };
        d.enabled             = true;
        d.hidden_size         = get_i(root, "hidden_size", d.hidden_size);
        d.intermediate_size   = get_i(root, "intermediate_size", d.intermediate_size);
        d.num_hidden_layers   = get_i(root, "num_hidden_layers", d.num_hidden_layers);
        d.num_attention_heads = get_i(root, "num_attention_heads", d.num_attention_heads);
        d.num_key_value_heads = get_i(root, "num_key_value_heads", d.num_key_value_heads);
        d.head_dim            = get_i(root, "head_dim", d.head_dim);
        d.vocab_size          = get_i(root, "vocab_size", d.vocab_size);
        d.sliding_window      = get_i(root, "sliding_window", d.sliding_window);
        d.rms_norm_eps        = get_f(root, "rms_norm_eps", d.rms_norm_eps);
        d.rope_theta          = get_f(root, "rope_theta", d.rope_theta);
        if (root.contains("rope_parameters") && root.get("rope_parameters").is_object()) {
            d.rope_theta = get_f(root.get("rope_parameters"), "rope_theta", d.rope_theta);
        }
        const Json* dc = &root;
        if (root.contains("dflash_config") && root.get("dflash_config").is_object()) {
            dc = &root.get("dflash_config");
        }
        d.block_size              = get_i(*dc, "block_size", d.block_size);
        d.mask_token_id           = get_i(*dc, "mask_token_id", d.mask_token_id);
        d.conv_kernel_size        = get_i(*dc, "conv_kernel_size", d.conv_kernel_size);
        d.conv_group_size         = get_i(*dc, "conv_group_size", d.conv_group_size);
        d.selector_rank           = get_i(*dc, "selector_rank", d.selector_rank);
        d.selector_top_k          = get_i(*dc, "selector_top_k", d.selector_top_k);
        d.input_embedding_scale   = get_f(*dc, "input_embedding_scale", d.input_embedding_scale);
        d.output_multiplier       = get_f(*dc, "output_multiplier", d.output_multiplier);
        d.final_logit_softcapping = get_f(*dc, "final_logit_softcapping", d.final_logit_softcapping);
        if (dc->contains("target_layer_ids") && dc->get("target_layer_ids").is_array()) {
            d.target_layer_ids.clear();
            for (const auto& v : dc->get("target_layer_ids").as_array()) {
                d.target_layer_ids.push_back(static_cast<int>(v.as_int(0)));
            }
        }
        return d;
    }

    static MuseGlimmerDFlashConfig from_json_string(const std::string& json_str) {
        Json root;
        if (!Json::try_parse(json_str, root) || !root.is_object()) {
            throw std::runtime_error("MuseGlimmerDFlashConfig: failed to parse config JSON");
        }
        return from_json_object(root);
    }

    static MuseGlimmerDFlashConfig from_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open MuseGlimmer DFlash-2 config: " + path);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return from_json_string(ss.str());
    }
};

struct MuseGlimmerConfig {
    std::string model_name = "Muse-Glimmer-1.5-30B";
    int vocab_size = 202048;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int max_position_embeddings = 1048576;
    int sliding_window = 2048;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float default_rope_theta = 500000.0f;

    int32_t bos_token_id = 200000;
    int32_t eos_token_id = 200001;
    int32_t eot_token_id = 200008;
    int32_t pad_token_id = 200018;

    std::vector<bool> is_local_layer;   // true = sliding_attention (2048), false = full_attention
    std::vector<float> layer_rope_theta; // >0 = RoPE, 0 = NoPE

    int num_local_layers = 0;
    int num_global_layers = 0;
    MuseGlimmerDFlashConfig dflash;

    static MuseGlimmerConfig from_json_string(const std::string& json_str) {
        Json root;
        if (!Json::try_parse(json_str, root) || !root.is_object()) {
            throw std::runtime_error("MuseGlimmerConfig: failed to parse config JSON");
        }
        const Json* tc = &root;
        if (root.contains("text_config") && root.get("text_config").is_object()) {
            tc = &root.get("text_config");
        }
        MuseGlimmerConfig c;
        if (root.contains("model_name") && root.get("model_name").is_string()) {
            c.model_name = root.get("model_name").as_string();
        }
        auto get_i = [](const Json& o, const char* k, int def) {
            return o.contains(k) ? static_cast<int>(o.get(k).as_int(def)) : def;
        };
        auto get_f = [](const Json& o, const char* k, float def) {
            return o.contains(k) ? static_cast<float>(o.get(k).as_double(def)) : def;
        };
        c.vocab_size = get_i(*tc, "vocab_size", c.vocab_size);
        c.hidden_size = get_i(*tc, "hidden_size", c.hidden_size);
        c.intermediate_size = get_i(*tc, "intermediate_size", c.intermediate_size);
        c.num_hidden_layers = get_i(*tc, "num_hidden_layers", c.num_hidden_layers);
        c.num_attention_heads = get_i(*tc, "num_attention_heads", c.num_attention_heads);
        c.num_key_value_heads = get_i(*tc, "num_key_value_heads", c.num_key_value_heads);
        c.head_dim = get_i(*tc, "head_dim", c.head_dim);
        c.max_position_embeddings = get_i(*tc, "max_position_embeddings", c.max_position_embeddings);
        c.sliding_window = get_i(*tc, "sliding_window", c.sliding_window);
        c.rms_norm_eps = get_f(*tc, "rms_norm_eps", c.rms_norm_eps);
        c.post_norm_eps = get_f(*tc, "post_norm_eps", c.post_norm_eps);
        c.qk_scale_factor = get_f(*tc, "qk_scale_factor", c.qk_scale_factor);
        c.output_multiplier = get_f(*tc, "output_multiplier", c.output_multiplier);
        c.final_logit_softcapping = get_f(*tc, "final_logit_softcapping", c.final_logit_softcapping);
        c.bos_token_id = get_i(*tc, "bos_token_id", c.bos_token_id);
        c.eos_token_id = get_i(*tc, "eos_token_id", c.eos_token_id);
        c.pad_token_id = get_i(*tc, "pad_token_id", c.pad_token_id);
        if (tc->contains("rope_parameters") && tc->get("rope_parameters").is_object()) {
            c.default_rope_theta = get_f(tc->get("rope_parameters"), "rope_theta", c.default_rope_theta);
        }

        c.is_local_layer.assign(c.num_hidden_layers, true);
        c.layer_rope_theta.assign(c.num_hidden_layers, c.default_rope_theta);
        if (tc->contains("layer_types") && tc->get("layer_types").is_array()) {
            const auto& arr = tc->get("layer_types").as_array();
            for (int i = 0; i < c.num_hidden_layers && i < static_cast<int>(arr.size()); ++i) {
                c.is_local_layer[i] = (arr[i].as_string() == "sliding_attention");
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) c.is_local_layer[i] = ((i % 4) != 3);
        }
        if (tc->contains("layer_rope_theta") && tc->get("layer_rope_theta").is_array()) {
            const auto& arr = tc->get("layer_rope_theta").as_array();
            for (int i = 0; i < c.num_hidden_layers && i < static_cast<int>(arr.size()); ++i) {
                c.layer_rope_theta[i] = static_cast<float>(arr[i].as_double(0.0));
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.layer_rope_theta[i] = c.is_local_layer[i] ? c.default_rope_theta : 0.0f;
            }
        }
        c.num_local_layers = 0;
        c.num_global_layers = 0;
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            if (c.is_local_layer[i]) ++c.num_local_layers;
            else ++c.num_global_layers;
        }
        if (root.contains("dflash") && root.get("dflash").is_object()) {
            c.dflash = MuseGlimmerDFlashConfig::from_json_object(root.get("dflash"));
        }
        return c;
    }

    static MuseGlimmerConfig from_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open MuseGlimmer config: " + path);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return from_json_string(ss.str());
    }
};

} // namespace roq
