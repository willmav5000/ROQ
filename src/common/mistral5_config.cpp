// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/mistral5_config.h"
#include "roq/json.h"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

static void parse_blocks(Mistral5Config& cfg) {
    cfg.blocks.clear();
    cfg.num_gdp_layers = 0;
    cfg.num_dsa_layers = 0;
    cfg.num_moe_layers = 0;
    cfg.num_dense_layers = 0;

    // Parse dsa_sharing tokens (comma or space separated, e.g. "full,full,full,...")
    std::vector<std::string> share_modes;
    if (!cfg.dsa_sharing.empty()) {
        std::string tok;
        for (char ch : cfg.dsa_sharing) {
            if (ch == ',' || ch == ' ' || ch == '\t' || ch == ';') {
                if (!tok.empty()) { share_modes.push_back(tok); tok.clear(); }
            } else {
                tok.push_back(ch);
            }
        }
        if (!tok.empty()) share_modes.push_back(tok);
    }

    const std::string& pat = cfg.hybrid_layer_pattern;
    int sub = 0;
    int last_ix_dsa = 0;
    size_t i = 0;
    while (i < pat.size()) {
        char ch = pat[i];
        if (ch != 'M' && ch != '*') {
            throw std::runtime_error(std::string("Mistral5Config: unexpected mixer char in hybrid_layer_pattern: ") + ch);
        }

        M5BlockSpec blk;
        blk.block_idx = static_cast<int>(cfg.blocks.size());
        blk.mixer_sub = sub;
        blk.mixer = (ch == 'M') ? M5MixerKind::GDP : M5MixerKind::DSA;

        if (blk.mixer == M5MixerKind::GDP) {
            blk.gdp_idx = cfg.num_gdp_layers++;
        } else {
            blk.dsa_idx = cfg.num_dsa_layers++;
            bool owns = true;
            if (blk.mixer_sub < static_cast<int>(share_modes.size())) {
                const std::string& sm = share_modes[blk.mixer_sub];
                if (sm == "shared" || sm == "share" || sm == "reuse" || sm == "off") {
                    owns = (sm == "full");
                }
            }
            blk.has_indexer = owns;
            if (owns) last_ix_dsa = blk.dsa_idx;
            blk.indexer_owner_dsa = last_ix_dsa;
        }

        ++i;
        if (i < pat.size() && pat[i] == '-') {
            // Separate dense FFN sublayer (sub + 1)
            blk.ffn = M5FfnKind::DENSE;
            blk.ffn_sub = sub + 1;
            cfg.num_dense_layers++;
            sub += 2;
            ++i;
        } else if (i < pat.size() && pat[i] == 'E') {
            // Fused MoE sharing the same sublayer index as the mixer (e.g., *E at i=5,6 -> layers.5.*, next i=7)
            blk.ffn = M5FfnKind::MOE;
            blk.ffn_sub = sub;
            cfg.num_moe_layers++;
            sub += 2;
            ++i;
        } else {
            // Mixer-only block (e.g., M followed immediately by M or *)
            blk.ffn = M5FfnKind::NONE;
            blk.ffn_sub = -1;
            sub += 1;
        }
        cfg.blocks.push_back(blk);
    }
}

Mistral5Config Mistral5Config::from_json_string(const std::string& json_str) {
    Json root;
    if (!Json::try_parse(json_str, root) || !root.is_object()) {
        throw std::runtime_error("Mistral5Config: failed to parse params.json");
    }

    // Handle wrapped ROQ metadata JSON {"arch":"mistral5", "params":{...}} as well as raw params.json
    const Json& j = root.contains("params") && root.get("params").is_object()
                        ? root.get("params")
                        : root;

    Mistral5Config cfg;
    if (j.contains("model_name") && j.get("model_name").is_string()) {
        cfg.model_name = j.get("model_name").as_string();
    } else if (root.contains("model_name") && root.get("model_name").is_string()) {
        cfg.model_name = root.get("model_name").as_string();
    }
    if (j.contains("dim")) cfg.hidden_size = static_cast<int>(j.get("dim").as_int(cfg.hidden_size));
    if (j.contains("vocab_size")) cfg.vocab_size = static_cast<int>(j.get("vocab_size").as_int(cfg.vocab_size));
    if (j.contains("max_position_embeddings")) {
        cfg.max_position_embeddings = static_cast<int>(j.get("max_position_embeddings").as_int(cfg.max_position_embeddings));
    }
    if (j.contains("norm_eps")) cfg.norm_eps = static_cast<float>(j.get("norm_eps").as_double(cfg.norm_eps));
    if (j.contains("hidden_dim")) cfg.dense_inter = static_cast<int>(j.get("hidden_dim").as_int(cfg.dense_inter));
    if (j.contains("n_heads")) cfg.n_heads = static_cast<int>(j.get("n_heads").as_int(cfg.n_heads));
    if (j.contains("n_kv_heads")) cfg.n_kv_heads = static_cast<int>(j.get("n_kv_heads").as_int(cfg.n_kv_heads));
    if (j.contains("head_dim")) cfg.head_dim = static_cast<int>(j.get("head_dim").as_int(cfg.head_dim));
    if (j.contains("squared_relu_tanh_clamp_scale")) {
        cfg.clamp_scale = static_cast<float>(j.get("squared_relu_tanh_clamp_scale").as_double(cfg.clamp_scale));
    }
    if (j.contains("unemb_logits_in_fp32")) {
        cfg.unemb_logits_in_fp32 = j.get("unemb_logits_in_fp32").as_bool(true);
    }

    // Wide residual (nested under residual.wide_residual or top-level wide_residual)
    const Json* wr_obj = nullptr;
    if (j.contains("residual") && j.get("residual").is_object() &&
        j.get("residual").get("wide_residual").is_object()) {
        wr_obj = &j.get("residual").get("wide_residual");
    } else if (j.contains("wide_residual") && j.get("wide_residual").is_object()) {
        wr_obj = &j.get("wide_residual");
    }
    if (wr_obj) {
        if (wr_obj->contains("num_residuals")) cfg.num_residuals = static_cast<int>(wr_obj->get("num_residuals").as_int(3));
        if (wr_obj->contains("max_forget")) cfg.max_forget = static_cast<float>(wr_obj->get("max_forget").as_double(0.1));
        if (wr_obj->contains("retention") && wr_obj->get("retention").is_object()) {
            const Json& ret = wr_obj->get("retention");
            if (ret.contains("max_forget")) cfg.max_forget = static_cast<float>(ret.get("max_forget").as_double(0.1));
        }
    } else if (j.contains("num_residuals")) {
        cfg.num_residuals = static_cast<int>(j.get("num_residuals").as_int(3));
    }

    // Hybrid pattern
    if (j.contains("hybrid_layer_pattern") && j.get("hybrid_layer_pattern").is_string()) {
        cfg.hybrid_layer_pattern = j.get("hybrid_layer_pattern").as_string();
    } else if (j.contains("hybrid") && j.get("hybrid").is_object()) {
        const Json& hyb = j.get("hybrid");
        if (hyb.contains("hybrid_layer_pattern")) cfg.hybrid_layer_pattern = hyb.get("hybrid_layer_pattern").as_string();
        if (hyb.contains("pattern")) cfg.hybrid_layer_pattern = hyb.get("pattern").as_string();
    }

    // DSA config
    if (j.contains("dsa") && j.get("dsa").is_object()) {
        const Json& dsa = j.get("dsa");
        if (dsa.contains("n_heads")) cfg.ix_heads = static_cast<int>(dsa.get("n_heads").as_int(cfg.ix_heads));
        if (dsa.contains("head_dim")) cfg.ix_dim = static_cast<int>(dsa.get("head_dim").as_int(cfg.ix_dim));
        if (dsa.contains("norm_eps")) cfg.ix_norm_eps = static_cast<float>(dsa.get("norm_eps").as_double(cfg.ix_norm_eps));
        if (dsa.contains("indexer_n_heads")) cfg.ix_heads = static_cast<int>(dsa.get("indexer_n_heads").as_int(cfg.ix_heads));
        if (dsa.contains("indexer_head_dim")) cfg.ix_dim = static_cast<int>(dsa.get("indexer_head_dim").as_int(cfg.ix_dim));
        if (dsa.contains("topk")) cfg.ix_topk = static_cast<int>(dsa.get("topk").as_int(cfg.ix_topk));
        if (dsa.contains("indexer_topk")) cfg.ix_topk = static_cast<int>(dsa.get("indexer_topk").as_int(cfg.ix_topk));
        if (dsa.contains("indexer_norm_eps")) cfg.ix_norm_eps = static_cast<float>(dsa.get("indexer_norm_eps").as_double(cfg.ix_norm_eps));
        if (dsa.contains("sharing") && dsa.get("sharing").is_string()) {
            cfg.dsa_sharing = dsa.get("sharing").as_string();
        }
        if (dsa.contains("indexer") && dsa.get("indexer").is_object()) {
            const Json& ix = dsa.get("indexer");
            if (ix.contains("n_heads")) cfg.ix_heads = static_cast<int>(ix.get("n_heads").as_int(cfg.ix_heads));
            if (ix.contains("head_dim")) cfg.ix_dim = static_cast<int>(ix.get("head_dim").as_int(cfg.ix_dim));
            if (ix.contains("topk")) cfg.ix_topk = static_cast<int>(ix.get("topk").as_int(cfg.ix_topk));
            if (ix.contains("norm_eps")) cfg.ix_norm_eps = static_cast<float>(ix.get("norm_eps").as_double(cfg.ix_norm_eps));
        }
    }

    // GDP config
    const Json* gdp_obj = nullptr;
    if (j.contains("gated_delta_product") && j.get("gated_delta_product").is_object()) {
        gdp_obj = &j.get("gated_delta_product");
    } else if (j.contains("gdp") && j.get("gdp").is_object()) {
        gdp_obj = &j.get("gdp");
    } else if (j.contains("linear_attention") && j.get("linear_attention").is_object()) {
        gdp_obj = &j.get("linear_attention");
    }
    if (gdp_obj) {
        if (gdp_obj->contains("n_qk_heads")) cfg.gdp_heads = static_cast<int>(gdp_obj->get("n_qk_heads").as_int(cfg.gdp_heads));
        if (gdp_obj->contains("n_v_heads")) cfg.gdp_heads = static_cast<int>(gdp_obj->get("n_v_heads").as_int(cfg.gdp_heads));
        if (gdp_obj->contains("qk_head_dim")) cfg.gdp_qk_head_dim = static_cast<int>(gdp_obj->get("qk_head_dim").as_int(cfg.gdp_qk_head_dim));
        if (gdp_obj->contains("v_head_dim")) cfg.gdp_v_head_dim = static_cast<int>(gdp_obj->get("v_head_dim").as_int(cfg.gdp_v_head_dim));
        if (gdp_obj->contains("conv_kernel_size")) cfg.gdp_conv_kernel = static_cast<int>(gdp_obj->get("conv_kernel_size").as_int(cfg.gdp_conv_kernel));
        if (gdp_obj->contains("num_householder")) cfg.gdp_householder = static_cast<int>(gdp_obj->get("num_householder").as_int(cfg.gdp_householder));
        if (gdp_obj->contains("decay") && gdp_obj->get("decay").is_object()) {
            const Json& dec = gdp_obj->get("decay");
            if (dec.contains("lower_bound") && dec.get("lower_bound").is_number()) {
                cfg.gdp_decay_lb = static_cast<float>(dec.get("lower_bound").as_double(cfg.gdp_decay_lb));
            }
        }
        if (gdp_obj->contains("decay_lower_bound") && gdp_obj->get("decay_lower_bound").is_number()) {
            cfg.gdp_decay_lb = static_cast<float>(gdp_obj->get("decay_lower_bound").as_double(cfg.gdp_decay_lb));
        }
        if (gdp_obj->contains("log_decay_lower_bound") && gdp_obj->get("log_decay_lower_bound").is_number()) {
            cfg.gdp_decay_lb = static_cast<float>(gdp_obj->get("log_decay_lower_bound").as_double(cfg.gdp_decay_lb));
        }
    }

    // MoE config
    if (j.contains("moe") && j.get("moe").is_object()) {
        const Json& moe = j.get("moe");
        if (moe.contains("num_experts")) cfg.num_experts = static_cast<int>(moe.get("num_experts").as_int(cfg.num_experts));
        if (moe.contains("num_experts_per_tok")) cfg.top_k = static_cast<int>(moe.get("num_experts_per_tok").as_int(cfg.top_k));
        if (moe.contains("topk")) cfg.top_k = static_cast<int>(moe.get("topk").as_int(cfg.top_k));
        if (moe.contains("expert_latent_dim")) cfg.expert_latent_dim = static_cast<int>(moe.get("expert_latent_dim").as_int(cfg.expert_latent_dim));
        if (moe.contains("expert_hidden_dim")) cfg.expert_hidden_dim = static_cast<int>(moe.get("expert_hidden_dim").as_int(cfg.expert_hidden_dim));
        if (moe.contains("num_shared_experts")) cfg.num_shared_experts = static_cast<int>(moe.get("num_shared_experts").as_int(cfg.num_shared_experts));
        if (moe.contains("routed_scale")) cfg.routed_scale = static_cast<float>(moe.get("routed_scale").as_double(cfg.routed_scale));
        if (moe.contains("route_scale")) cfg.routed_scale = static_cast<float>(moe.get("route_scale").as_double(cfg.routed_scale));
        if (moe.contains("shortcut_moe_pos1")) cfg.shortcut_moe = moe.get("shortcut_moe_pos1").as_bool(cfg.shortcut_moe);
        if (moe.contains("router_bias_on_logits")) cfg.router_bias_on_logits = moe.get("router_bias_on_logits").as_bool(false);
        if (moe.contains("router_bias_space") && moe.get("router_bias_space").is_string()) {
            const std::string& sp = moe.get("router_bias_space").as_string();
            cfg.router_bias_on_logits = (sp == "logit");
        }
    }

    // MTP config
    if (j.contains("mtp") && !j.get("mtp").is_null()) {
        cfg.has_mtp = true;
        if (j.get("mtp").is_object()) {
            const Json& mtp = j.get("mtp");
            if (mtp.contains("n_layers")) cfg.mtp_num_layers = static_cast<int>(mtp.get("n_layers").as_int(1));
            if (mtp.contains("num_layers")) cfg.mtp_num_layers = static_cast<int>(mtp.get("num_layers").as_int(1));
            if (mtp.contains("shortcut_moe")) cfg.mtp_shortcut_moe = mtp.get("shortcut_moe").as_bool(true);
            else if (mtp.contains("shortcut_moe_pos1")) cfg.mtp_shortcut_moe = mtp.get("shortcut_moe_pos1").as_bool(true);
            else cfg.mtp_shortcut_moe = cfg.shortcut_moe;
        }
    } else {
        cfg.has_mtp = false;
    }

    if (cfg.hybrid_layer_pattern.empty()) {
        throw std::runtime_error("Mistral5Config: missing hybrid_layer_pattern in params.json");
    }
    if (!j.contains("model_name") && !root.contains("model_name") && cfg.hidden_size >= 5000) {
        cfg.model_name = "NemoChonk-Flash-422B-A24B-Preview";
    }
    parse_blocks(cfg);
    return cfg;
}

Mistral5Config Mistral5Config::from_params_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Mistral5Config: failed to open " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return from_json_string(ss.str());
}

} // namespace roq
