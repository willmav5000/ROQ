// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/inkling2_config.h"
#include "roq/json.h"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

void Inkling2Config::build_schedule() {
    if (static_cast<int>(is_global_layer.size()) != num_hidden_layers) {
        is_global_layer.assign(num_hidden_layers, false);
        for (int l = 0; l < num_hidden_layers; ++l) {
            is_global_layer[l] = ((l % n_layers_per_attn_res_block) == (n_layers_per_attn_res_block - 1));
        }
    }

    const int n_core = core_end - core_start;
    const int n_post = num_hidden_layers - core_end;
    const int total_visits = core_start + n_core * num_passes + n_post;

    visits.clear();
    visits.reserve(total_visits);
    num_global_visits = 0;
    num_local_visits = 0;

    for (int vi = 0; vi < total_visits; ++vi) {
        Ink2VisitSpec v;
        v.visit_idx = vi;
        if (vi < core_start) {
            v.layer = vi;
            v.pass = 0;
        } else if (vi < core_start + n_core * num_passes) {
            int rel = vi - core_start;
            v.layer = core_start + (rel % n_core);
            v.pass = 1 + (rel / n_core);
        } else {
            v.layer = core_end + (vi - (core_start + n_core * num_passes));
            v.pass = 0;
        }
        v.gated = (v.pass >= 2);
        v.is_global = is_global_layer[v.layer];
        v.boundary = ((v.layer % n_layers_per_attn_res_block) == 0);
        v.blocks_in = (v.layer + n_layers_per_attn_res_block - 1) / n_layers_per_attn_res_block;
        v.mlp_sources_blocks = v.blocks_in + (v.boundary ? 1 : 0);

        if (v.is_global) ++num_global_visits;
        else ++num_local_visits;
        visits.push_back(v);
    }
}

Inkling2Config Inkling2Config::from_json_string(const std::string& json_str) {
    Json root;
    if (!Json::try_parse(json_str, root) || !root.is_object()) {
        throw std::runtime_error("Inkling2Config: failed to parse config.json");
    }

    // Support wrapped ROQ metadata JSON {"arch":"inkling2", "config":{...}} as well as HF config.json
    const Json& top = (root.contains("config") && root.get("config").is_object())
                          ? root.get("config")
                          : root;
    const Json& tc = (top.contains("text_config") && top.get("text_config").is_object())
                         ? top.get("text_config")
                         : top;

    Inkling2Config cfg;
    if (root.contains("model_name") && root.get("model_name").is_string()) {
        cfg.model_name = root.get("model_name").as_string();
    }
    if (top.contains("eos_token_id")) {
        cfg.eos_token_id = static_cast<int32_t>(top.get("eos_token_id").as_int(cfg.eos_token_id));
    }

    if (tc.contains("hidden_size")) cfg.hidden_size = static_cast<int>(tc.get("hidden_size").as_int(cfg.hidden_size));
    if (tc.contains("num_hidden_layers")) cfg.num_hidden_layers = static_cast<int>(tc.get("num_hidden_layers").as_int(cfg.num_hidden_layers));
    if (tc.contains("vocab_size")) cfg.vocab_size = static_cast<int>(tc.get("vocab_size").as_int(cfg.vocab_size));
    if (tc.contains("unpadded_vocab_size")) cfg.unpadded_vocab_size = static_cast<int>(tc.get("unpadded_vocab_size").as_int(cfg.unpadded_vocab_size));
    if (tc.contains("model_max_length")) cfg.max_position_embeddings = static_cast<int>(tc.get("model_max_length").as_int(cfg.max_position_embeddings));
    if (tc.contains("rms_norm_eps")) cfg.rms_norm_eps = static_cast<float>(tc.get("rms_norm_eps").as_double(cfg.rms_norm_eps));
    if (tc.contains("final_logit_softcapping")) cfg.final_logit_softcapping = static_cast<float>(tc.get("final_logit_softcapping").as_double(cfg.final_logit_softcapping));

    if (tc.contains("num_attention_heads")) cfg.num_attention_heads = static_cast<int>(tc.get("num_attention_heads").as_int(cfg.num_attention_heads));
    if (tc.contains("num_key_value_heads")) cfg.num_key_value_heads = static_cast<int>(tc.get("num_key_value_heads").as_int(cfg.num_key_value_heads));
    if (tc.contains("head_dim")) cfg.head_dim = static_cast<int>(tc.get("head_dim").as_int(cfg.head_dim));
    if (tc.contains("d_rel")) cfg.d_rel = static_cast<int>(tc.get("d_rel").as_int(cfg.d_rel));
    if (tc.contains("rel_extent")) cfg.rel_extent = static_cast<int>(tc.get("rel_extent").as_int(cfg.rel_extent));
    if (tc.contains("sliding_window_size")) cfg.sliding_window_size = static_cast<int>(tc.get("sliding_window_size").as_int(cfg.sliding_window_size));
    if (tc.contains("qk_l2_clip_threshold")) cfg.qk_l2_clip_threshold = static_cast<float>(tc.get("qk_l2_clip_threshold").as_double(cfg.qk_l2_clip_threshold));
    if (tc.contains("rel_l2_clip_threshold")) cfg.rel_l2_clip_threshold = static_cast<float>(tc.get("rel_l2_clip_threshold").as_double(cfg.rel_l2_clip_threshold));
    if (tc.contains("log_scaling_n_floor")) cfg.log_scaling_n_floor = static_cast<int>(tc.get("log_scaling_n_floor").as_int(cfg.log_scaling_n_floor));
    if (tc.contains("log_scaling_alpha")) cfg.log_scaling_alpha = static_cast<float>(tc.get("log_scaling_alpha").as_double(cfg.log_scaling_alpha));
    if (tc.contains("use_value_norm_no_gamma")) cfg.use_value_norm_no_gamma = tc.get("use_value_norm_no_gamma").as_bool(true);
    if (tc.contains("sconv_kernel_size")) cfg.sconv_kernel_size = static_cast<int>(tc.get("sconv_kernel_size").as_int(cfg.sconv_kernel_size));

    if (tc.contains("n_layers_per_attn_res_block")) cfg.n_layers_per_attn_res_block = static_cast<int>(tc.get("n_layers_per_attn_res_block").as_int(cfg.n_layers_per_attn_res_block));
    if (tc.contains("attn_res_normalize_values")) cfg.attn_res_normalize_values = tc.get("attn_res_normalize_values").as_bool(true);

    if (tc.contains("n_routed_experts")) cfg.n_routed_experts = static_cast<int>(tc.get("n_routed_experts").as_int(cfg.n_routed_experts));
    if (tc.contains("num_experts_per_tok")) cfg.num_experts_per_tok = static_cast<int>(tc.get("num_experts_per_tok").as_int(cfg.num_experts_per_tok));
    if (tc.contains("intermediate_size")) cfg.intermediate_size = static_cast<int>(tc.get("intermediate_size").as_int(cfg.intermediate_size));
    if (tc.contains("mlp_gate_softcap")) cfg.mlp_gate_softcap = static_cast<float>(tc.get("mlp_gate_softcap").as_double(cfg.mlp_gate_softcap));
    if (tc.contains("mlp_up_softcap")) cfg.mlp_up_softcap = static_cast<float>(tc.get("mlp_up_softcap").as_double(cfg.mlp_up_softcap));
    if (tc.contains("route_scale")) cfg.route_scale = static_cast<float>(tc.get("route_scale").as_double(cfg.route_scale));
    if (tc.contains("use_gate_bias")) cfg.use_gate_bias = tc.get("use_gate_bias").as_bool(true);

    if (tc.contains("loop_config") && tc.get("loop_config").is_object()) {
        const Json& lc = tc.get("loop_config");
        if (lc.contains("core_start")) cfg.core_start = static_cast<int>(lc.get("core_start").as_int(cfg.core_start));
        if (lc.contains("core_end")) cfg.core_end = static_cast<int>(lc.get("core_end").as_int(cfg.core_end));
        if (lc.contains("num_passes")) cfg.num_passes = static_cast<int>(lc.get("num_passes").as_int(cfg.num_passes));
        if (lc.contains("gate_rank")) cfg.gate_rank = static_cast<int>(lc.get("gate_rank").as_int(cfg.gate_rank));
        if (lc.contains("is_varloop")) cfg.is_varloop = lc.get("is_varloop").as_bool(false);
    }

    if (tc.contains("local_layer_ids") && tc.get("local_layer_ids").is_array()) {
        cfg.is_global_layer.assign(cfg.num_hidden_layers, true);
        for (const auto& el : tc.get("local_layer_ids").as_array()) {
            int lid = static_cast<int>(el.as_int(-1));
            if (lid >= 0 && lid < cfg.num_hidden_layers) {
                cfg.is_global_layer[lid] = false;
            }
        }
    }

    cfg.build_schedule();
    return cfg;
}

Inkling2Config Inkling2Config::from_config_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.good()) {
        throw std::runtime_error("Inkling2Config: cannot open " + path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return from_json_string(ss.str());
}

} // namespace roq
