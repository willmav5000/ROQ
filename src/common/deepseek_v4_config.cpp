// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/deepseek_v4_config.h"
#include "roq/json.h"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

bool DeepSeekV4Config::is_kv_source(int layer_id) const {
    return kv_source_slot(layer_id) >= 0;
}

bool DeepSeekV4Config::is_index_source(int layer_id) const {
    for (int id : index_source_layer_ids) {
        if (id == layer_id) return true;
    }
    return false;
}

int DeepSeekV4Config::kv_source_slot(int layer_id) const {
    for (size_t i = 0; i < kv_source_layer_ids.size(); ++i) {
        if (kv_source_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

int DeepSeekV4Config::active_kv_source_slot(int layer_id) const {
    int slot = -1;
    for (size_t i = 0; i < kv_source_layer_ids.size(); ++i) {
        if (kv_source_layer_ids[i] <= layer_id) slot = static_cast<int>(i);
    }
    return slot;
}

int DeepSeekV4Config::engram_slot(int layer_id) const {
    for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
        if (engram_layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

DeepSeekV4Config DeepSeekV4Config::defaults_v41_flash() {
    DeepSeekV4Config c;
    c.compress_ratios = {
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0
    };
    c.kv_source_layer_ids = {2, 8, 14, 20};
    c.index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    c.engram_layer_ids = {1, 14};
    c.engram_num_embeddings = {384006168LL, 384016682LL};
    c.dspark_target_layer_ids = {37, 38, 39};
    return c;
}

namespace {

void read_int_array(const Json& obj, const char* key, std::vector<int>& out) {
    if (!obj.contains(key)) return;
    const auto& arr = obj.get(key);
    if (!arr.is_array()) return;
    out.clear();
    out.reserve(arr.as_array().size());
    for (const auto& v : arr.as_array()) out.push_back(static_cast<int>(v.as_int()));
}

void read_i64_array(const Json& obj, const char* key, std::vector<int64_t>& out) {
    if (!obj.contains(key)) return;
    const auto& arr = obj.get(key);
    if (!arr.is_array()) return;
    out.clear();
    out.reserve(arr.as_array().size());
    for (const auto& v : arr.as_array()) out.push_back(v.as_int());
}

} // namespace

DeepSeekV4Config DeepSeekV4Config::from_json_string(const std::string& json_str) {
    DeepSeekV4Config c = defaults_v41_flash();
    Json root = Json::parse(json_str);
    const Json& cfg_root = root.contains("config") && root.get("config").is_object() ? root.get("config") : root;
    const Json& tc = (cfg_root.contains("text_config") && cfg_root.get("text_config").is_object())
                          ? cfg_root.get("text_config") : cfg_root;

    auto get_i = [&](const char* k, int def) -> int {
        if (tc.contains(k) && tc.get(k).is_number()) return static_cast<int>(tc.get(k).as_int());
        if (cfg_root.contains(k) && cfg_root.get(k).is_number()) return static_cast<int>(cfg_root.get(k).as_int());
        return def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        if (tc.contains(k) && tc.get(k).is_number()) return static_cast<float>(tc.get(k).as_double());
        if (cfg_root.contains(k) && cfg_root.get(k).is_number()) return static_cast<float>(cfg_root.get(k).as_double());
        return def;
    };
    auto get_b = [&](const char* k, bool def) -> bool {
        if (tc.contains(k) && tc.get(k).is_bool()) return tc.get(k).as_bool();
        if (cfg_root.contains(k) && cfg_root.get(k).is_bool()) return cfg_root.get(k).as_bool();
        return def;
    };
    auto get_s = [&](const char* k, const std::string& def) -> std::string {
        if (tc.contains(k) && tc.get(k).is_string()) return tc.get(k).as_string();
        if (cfg_root.contains(k) && cfg_root.get(k).is_string()) return cfg_root.get(k).as_string();
        return def;
    };

    if (root.contains("model_name") && root.get("model_name").is_string()) {
        c.model_name = root.get("model_name").as_string();
    } else if (cfg_root.contains("model_type") && cfg_root.get("model_type").is_string()) {
        c.model_name = cfg_root.get("model_type").as_string();
    }

    c.vocab_size              = get_i("vocab_size", c.vocab_size);
    c.hidden_size             = get_i("hidden_size", c.hidden_size);
    c.moe_intermediate_size   = get_i("moe_intermediate_size", c.moe_intermediate_size);
    c.num_hidden_layers       = get_i("num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads     = get_i("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads     = get_i("num_key_value_heads", c.num_key_value_heads);
    c.head_dim                = get_i("head_dim", c.head_dim);
    c.qk_rope_head_dim        = get_i("qk_rope_head_dim", c.qk_rope_head_dim);
    c.q_lora_rank             = get_i("q_lora_rank", c.q_lora_rank);
    c.o_lora_rank             = get_i("o_lora_rank", c.o_lora_rank);
    c.o_groups                = get_i("o_groups", c.o_groups);
    c.swiglu_limit            = get_f("swiglu_limit", c.swiglu_limit);
    c.rms_norm_eps            = get_f("rms_norm_eps", c.rms_norm_eps);
    c.max_position_embeddings = get_i("max_position_embeddings", c.max_position_embeddings);

    c.rope_theta              = get_f("rope_theta", c.rope_theta);
    c.compress_rope_theta     = get_f("compress_rope_theta", c.compress_rope_theta);
    if (tc.contains("rope_scaling") && tc.get("rope_scaling").is_object()) {
        const auto& rs = tc.get("rope_scaling");
        if (rs.contains("factor") && rs.get("factor").is_number()) c.rope_factor = static_cast<float>(rs.get("factor").as_double());
        if (rs.contains("beta_fast") && rs.get("beta_fast").is_number()) c.beta_fast = static_cast<float>(rs.get("beta_fast").as_double());
        if (rs.contains("beta_slow") && rs.get("beta_slow").is_number()) c.beta_slow = static_cast<float>(rs.get("beta_slow").as_double());
        if (rs.contains("original_max_position_embeddings") && rs.get("original_max_position_embeddings").is_number()) {
            c.original_max_position_embeddings = static_cast<int>(rs.get("original_max_position_embeddings").as_int());
        }
    }

    c.n_routed_experts        = get_i("n_routed_experts", c.n_routed_experts);
    c.n_shared_experts        = get_i("n_shared_experts", c.n_shared_experts);
    c.num_experts_per_tok     = get_i("num_experts_per_tok", c.num_experts_per_tok);
    c.scoring_func            = get_s("scoring_func", c.scoring_func);
    c.gate_temp               = get_f("gate_temp", c.gate_temp);
    c.norm_topk_prob          = get_b("norm_topk_prob", c.norm_topk_prob);
    c.routed_scaling_factor   = get_f("routed_scaling_factor", c.routed_scaling_factor);

    c.sliding_window          = get_i("sliding_window", c.sliding_window);
    read_int_array(tc, "compress_ratios", c.compress_ratios);
    read_int_array(tc, "kv_source_layer_ids", c.kv_source_layer_ids);
    read_int_array(tc, "index_source_layer_ids", c.index_source_layer_ids);
    c.index_n_heads           = get_i("index_n_heads", c.index_n_heads);
    c.index_head_dim          = get_i("index_head_dim", c.index_head_dim);
    c.index_topk              = get_i("index_topk", c.index_topk);
    c.candidate_source_layer_id = get_i("candidate_source_layer_id", c.candidate_source_layer_id);
    c.candidate_topk_blocks   = get_i("candidate_topk_blocks", c.candidate_topk_blocks);
    c.candidate_block_size    = get_i("candidate_block_size", c.candidate_block_size);

    c.hc_mult                 = get_i("hc_mult", c.hc_mult);
    c.hc_sinkhorn_iters       = get_i("hc_sinkhorn_iters", c.hc_sinkhorn_iters);
    c.hc_eps                  = get_f("hc_eps", c.hc_eps);

    read_int_array(tc, "engram_layer_ids", c.engram_layer_ids);
    read_i64_array(tc, "engram_num_embeddings", c.engram_num_embeddings);
    c.engram_max_ngram_size   = get_i("engram_max_ngram_size", c.engram_max_ngram_size);
    c.engram_vocab_size       = get_i("engram_vocab_size", c.engram_vocab_size);
    c.engram_n_heads          = get_i("engram_n_heads", c.engram_n_heads);
    c.engram_head_dim         = get_i("engram_head_dim", c.engram_head_dim);
    c.engram_pad_token_id     = get_i("engram_pad_token_id", c.engram_pad_token_id);
    c.engram_compressed_vocab_size = get_i("engram_compressed_vocab_size", c.engram_compressed_vocab_size);

    c.num_nextn_predict_layers   = get_i("num_nextn_predict_layers", c.num_nextn_predict_layers);
    c.dspark_block_size          = get_i("dspark_block_size", c.dspark_block_size);
    c.dspark_noise_token_id      = get_i("dspark_noise_token_id", c.dspark_noise_token_id);
    read_int_array(tc, "dspark_target_layer_ids", c.dspark_target_layer_ids);
    c.dspark_markov_rank         = get_i("dspark_markov_rank", c.dspark_markov_rank);
    c.dspark_n_routed_experts    = get_i("dspark_n_routed_experts", c.dspark_n_routed_experts);
    c.dspark_num_experts_per_tok = get_i("dspark_num_experts_per_tok", c.dspark_num_experts_per_tok);

    c.bos_token_id   = get_i("bos_token_id", c.bos_token_id);
    c.eos_token_id   = get_i("eos_token_id", c.eos_token_id);
    c.pad_token_id   = get_i("pad_token_id", c.pad_token_id);
    c.image_token_id = get_i("image_token_id", c.image_token_id);

    return c;
}

DeepSeekV4Config DeepSeekV4Config::from_config_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open DeepSeek-V4 config.json: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return from_json_string(ss.str());
}

} // namespace roq
