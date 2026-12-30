// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hy_v4_flash_config.h"
#include "roq/json.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

namespace {

// ============================================================================
// Exact pure-C++20 NumPy SeedSequence + PCG64 + Lemire bounded uint64
// Matches `np.random.default_rng(seed + 10007 * layer_id).integers(0, half_bound, size=n, dtype=np.int64)`
// bit-for-bit with zero Python runtime dependency.
// ============================================================================

struct NumpyPcg64 {
    using u128 = unsigned __int128;
    u128 state = 0;
    u128 inc   = 0;

    static constexpr uint32_t kInitA    = 0x43b0d7e5u;
    static constexpr uint32_t kMultA    = 0x931e8875u;
    static constexpr uint32_t kInitB    = 0x8b51f9ddu;
    static constexpr uint32_t kMultB    = 0x58f38dedu;
    static constexpr uint32_t kMixMultL = 0xca01f9ddu;
    static constexpr uint32_t kMixMultR = 0x4973f715u;
    static constexpr uint32_t kXShift   = 16u;

    static constexpr u128 kMult128 =
        (static_cast<u128>(2549297995355413924ULL) << 64) |
        static_cast<u128>(4865540595714422341ULL);

    static inline uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
        value ^= hash_const;
        hash_const *= kMultA;
        value *= hash_const;
        value ^= (value >> kXShift);
        return value;
    }

    static inline uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t res = kMixMultL * x - kMixMultR * y;
        res ^= (res >> kXShift);
        return res;
    }

    static inline uint64_t rotr64(uint64_t val, unsigned int rot) {
        rot &= 63u;
        return rot == 0 ? val : ((val >> rot) | (val << (64u - rot)));
    }

    inline void step() {
        state = state * kMult128 + inc;
    }

    inline uint64_t next_u64() {
        step();
        uint64_t hi = static_cast<uint64_t>(state >> 64);
        uint64_t lo = static_cast<uint64_t>(state);
        return rotr64(hi ^ lo, static_cast<unsigned int>(hi >> 58u));
    }

    void seed_from_u64(uint64_t entropy_val) {
        // 1. SeedSequence._int_to_uint32_array
        std::vector<uint32_t> entropy;
        if (entropy_val == 0) {
            entropy.push_back(0u);
        } else {
            uint64_t v = entropy_val;
            while (v > 0) {
                entropy.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFu));
                v >>= 32;
            }
        }

        // 2. SeedSequence.mix_entropy into DEFAULT_POOL_SIZE = 4 uint32s
        uint32_t pool[4] = {0, 0, 0, 0};
        uint32_t hash_const = kInitA;
        for (size_t i = 0; i < 4; ++i) {
            uint32_t e = (i < entropy.size()) ? entropy[i] : 0u;
            pool[i] = hashmix(e, hash_const);
        }
        for (size_t i_src = 0; i_src < 4; ++i_src) {
            for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src != i_dst) {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], hash_const));
                }
            }
        }
        for (size_t i_src = 4; i_src < entropy.size(); ++i_src) {
            for (size_t i_dst = 0; i_dst < 4; ++i_dst) {
                pool[i_dst] = mix(pool[i_dst], hashmix(entropy[i_src], hash_const));
            }
        }

        // 3. SeedSequence.generate_state(4, dtype=np.uint64) -> 8 uint32 words viewed little-endian as 4 uint64s
        uint32_t out32[8];
        uint32_t hc = kInitB;
        for (size_t i = 0; i < 8; ++i) {
            uint32_t d = pool[i & 3u];
            d ^= hc;
            hc *= kMultB;
            d *= hc;
            d ^= (d >> kXShift);
            out32[i] = d;
        }
        uint64_t val[4];
        for (size_t i = 0; i < 4; ++i) {
            val[i] = static_cast<uint64_t>(out32[2 * i]) |
                     (static_cast<uint64_t>(out32[2 * i + 1]) << 32);
        }

        // 4. pcg64_set_seed(val[0..1], val[2..3]) -> pcg_setseq_128_srandom_r
        u128 initstate = (static_cast<u128>(val[0]) << 64) | static_cast<u128>(val[1]);
        u128 initseq   = (static_cast<u128>(val[2]) << 64) | static_cast<u128>(val[3]);
        state = 0;
        inc   = (initseq << 1) | static_cast<u128>(1u);
        step();
        state += initstate;
        step();
    }

    // Exact NumPy random_bounded_uint64(off=0, rng=high-1, use_masked=false)
    uint64_t bounded_u64(uint64_t rng) {
        if (rng == 0) return 0;
        if (rng == UINT64_MAX) return next_u64();
        if (rng <= 0xFFFFFFFFULL) {
            // 32-bit Lemire path (note: PCG64 next_uint32 draws top 32 bits of next_u64 on first call,
            // buffered low 32 bits on second; for Hy4.1 half_bound is ~5e13 >> 2^32, so 64-bit path is always used)
            uint64_t rng_excl = rng + 1ULL;
            uint64_t r = next_u64() >> 32;
            uint64_t m = r * rng_excl;
            uint32_t leftover = static_cast<uint32_t>(m);
            if (leftover < static_cast<uint32_t>(rng_excl)) {
                uint32_t threshold = static_cast<uint32_t>((0xFFFFFFFFULL - rng) % rng_excl);
                while (leftover < threshold) {
                    r = next_u64() >> 32;
                    m = r * rng_excl;
                    leftover = static_cast<uint32_t>(m);
                }
            }
            return m >> 32;
        }
        const uint64_t rng_excl = rng + 1ULL;
        u128 m = static_cast<u128>(next_u64()) * static_cast<u128>(rng_excl);
        uint64_t leftover = static_cast<uint64_t>(m);
        if (leftover < rng_excl) {
            const uint64_t threshold = (UINT64_MAX - rng) % rng_excl;
            while (leftover < threshold) {
                m = static_cast<u128>(next_u64()) * static_cast<u128>(rng_excl);
                leftover = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }
};

} // namespace

std::vector<int64_t> hy4_draw_hash_multipliers(int64_t seed, int layer_id_1based,
                                               int64_t compressed_vocab_size, int ngram_size) {
    int64_t cv = std::max<int64_t>(1, compressed_vocab_size);
    int64_t half_bound = std::max<int64_t>(1, INT64_MAX / cv / 2);
    uint64_t rng_seed = static_cast<uint64_t>(seed + 10007LL * static_cast<int64_t>(layer_id_1based));
    NumpyPcg64 rng;
    rng.seed_from_u64(rng_seed);
    std::vector<int64_t> out(ngram_size);
    for (int i = 0; i < ngram_size; ++i) {
        uint64_t drawn = rng.bounded_u64(static_cast<uint64_t>(half_bound - 1));
        out[i] = static_cast<int64_t>(drawn) * 2LL + 1LL;
    }
    return out;
}

int HyV4FlashConfig::dsa_slot(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= num_hidden_layers || is_swa(layer_idx)) return -1;
    int slot = 0;
    for (int i = 0; i < layer_idx; ++i) {
        if (!is_swa(i)) ++slot;
    }
    return slot;
}

int HyV4FlashConfig::swa_slot(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= num_hidden_layers || !is_swa(layer_idx)) return -1;
    int slot = 0;
    for (int i = 0; i < layer_idx; ++i) {
        if (is_swa(i)) ++slot;
    }
    return slot;
}

int HyV4FlashConfig::num_dsa_layers() const {
    int c = 0;
    for (int i = 0; i < num_hidden_layers; ++i) if (!is_swa(i)) ++c;
    return c;
}

int HyV4FlashConfig::num_swa_layers() const {
    int c = 0;
    for (int i = 0; i < num_hidden_layers; ++i) if (is_swa(i)) ++c;
    return c;
}

int HyV4FlashConfig::engram_slot(int layer_idx) const {
    int id1 = layer_idx + 1; // config uses 1-based layer IDs: [2, 12, 22, 32] -> 0-based {1, 11, 21, 31}
    for (size_t s = 0; s < engram_layer_ids_1based.size(); ++s) {
        if (engram_layer_ids_1based[s] == id1) return static_cast<int>(s);
    }
    return -1;
}

int64_t HyV4FlashConfig::engram_total_rows(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(engram_head_vocab_sizes.size())) return 0;
    int64_t sum = 0;
    for (int64_t v : engram_head_vocab_sizes[slot]) sum += v;
    return sum;
}

HyV4FlashConfig HyV4FlashConfig::defaults_hy41_flash() {
    HyV4FlashConfig c;
    c.layer_is_swa.assign(c.num_hidden_layers, true);
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        // 2x Sparse -> 10x (3x SWA -> Sparse): DSA at {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
        c.layer_is_swa[l] = !(l < 2 || ((l - 1) % 4 == 0));
    }
    c.layer_is_moe.assign(c.num_hidden_layers, true);
    c.layer_is_moe[0] = false; // Layer 0 is dense SwiGLU (13824)

    c.engram_layer_ids_1based = {2, 12, 22, 32};
    c.engram_head_vocab_sizes = {
        {10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
         10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259},
        {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453,
         10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571},
        {10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747,
         10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903},
        {10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057,
         10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201},
    };
    return c;
}

HyV4FlashConfig HyV4FlashConfig::from_json_string(const std::string& json_str) {
    HyV4FlashConfig c = defaults_hy41_flash();
    Json root;
    if (!Json::try_parse(json_str, root) || !root.is_object()) {
        throw std::runtime_error("HyV4FlashConfig: failed to parse config.json");
    }

    auto gi = [](const Json& j, const char* k, int def) -> int {
        return j.contains(k) ? static_cast<int>(j.get(k).as_int(def)) : def;
    };
    auto gf = [](const Json& j, const char* k, float def) -> float {
        return j.contains(k) ? static_cast<float>(j.get(k).as_double(def)) : def;
    };
    auto gb = [](const Json& j, const char* k, bool def) -> bool {
        return j.contains(k) ? j.get(k).as_bool(def) : def;
    };

    // Top-level multimodal special token IDs
    c.image_start_token_id   = gi(root, "image_start_token_id",   c.image_start_token_id);
    c.image_end_token_id     = gi(root, "image_end_token_id",     c.image_end_token_id);
    c.image_token_id         = gi(root, "image_token_id",         c.image_token_id);
    c.image_newline_token_id = gi(root, "image_newline_token_id", c.image_newline_token_id);
    c.video_start_token_id   = gi(root, "video_start_token_id",   c.video_start_token_id);
    c.video_end_token_id     = gi(root, "video_end_token_id",     c.video_end_token_id);
    c.video_token_id         = gi(root, "video_token_id",         c.video_token_id);

    const Json& tc = (root.contains("text_config") && root.get("text_config").is_object())
                         ? root.get("text_config") : root;

    c.vocab_size               = gi(tc, "vocab_size", c.vocab_size);
    c.hidden_size              = gi(tc, "hidden_size", c.hidden_size);
    c.intermediate_size        = gi(tc, "intermediate_size", c.intermediate_size);
    c.num_hidden_layers        = gi(tc, "num_hidden_layers", c.num_hidden_layers);
    c.max_position_embeddings  = gi(tc, "max_position_embeddings", c.max_position_embeddings);
    c.rms_norm_eps             = gf(tc, "rms_norm_eps", c.rms_norm_eps);
    c.sandwich_norm            = gb(tc, "sandwich_norm", c.sandwich_norm);
    c.enable_lm_head_fp32      = gb(tc, "enable_lm_head_fp32", c.enable_lm_head_fp32);

    c.hc_mult      = gi(tc, "hc_mult", c.hc_mult);
    c.hc_magnitude = gf(tc, "hc_magnitude", c.hc_magnitude);
    c.hc_eps       = gf(tc, "hc_eps", c.hc_eps);

    c.num_attention_heads     = gi(tc, "num_attention_heads", c.num_attention_heads);
    c.swa_num_attention_heads = gi(tc, "swa_num_attention_heads", c.swa_num_attention_heads);
    c.q_lora_rank             = gi(tc, "q_lora_rank", c.q_lora_rank);
    c.kv_lora_rank            = gi(tc, "kv_lora_rank", c.kv_lora_rank);
    c.qk_nope_head_dim        = gi(tc, "qk_nope_head_dim", c.qk_nope_head_dim);
    c.qk_rope_head_dim        = gi(tc, "qk_rope_head_dim", c.qk_rope_head_dim);
    c.v_head_dim              = gi(tc, "v_head_dim", c.v_head_dim);
    c.sliding_window          = gi(tc, "sliding_window", c.sliding_window);
    c.learnable_sink          = gb(tc, "learnable_sink", c.learnable_sink);

    c.index_kpool    = gi(tc, "compressed_indexer_compress_ratio", gi(tc, "index_kpool", c.index_kpool));
    c.index_topk     = gi(tc, "index_topk", gi(tc, "compressed_indexer_candidate_topk", c.index_topk));
    c.index_n_heads  = gi(tc, "index_n_heads", gi(tc, "compressed_indexer_num_attention_heads", c.index_n_heads));
    c.index_head_dim = gi(tc, "index_head_dim", gi(tc, "compressed_indexer_head_dim", c.index_head_dim));

    // Layer types (DSA vs SWA)
    if (tc.contains("layer_types") && tc.get("layer_types").is_array()) {
        const auto& arr = tc.get("layer_types").as_array();
        c.layer_is_swa.resize(c.num_hidden_layers, false);
        for (int l = 0; l < c.num_hidden_layers && l < static_cast<int>(arr.size()); ++l) {
            std::string lt = arr[l].as_string();
            c.layer_is_swa[l] = (lt == "sliding_attention");
        }
    } else if (tc.contains("swa_pattern") && tc.get("swa_pattern").is_array()) {
        const auto& arr = tc.get("swa_pattern").as_array();
        c.layer_is_swa.resize(c.num_hidden_layers, false);
        for (int l = 0; l < c.num_hidden_layers && l < static_cast<int>(arr.size()); ++l) {
            c.layer_is_swa[l] = (arr[l].as_int(0) != 0);
        }
    }

    // RoPE parameters (DSA + SWA)
    if (tc.contains("rope_parameters") && tc.get("rope_parameters").is_object()) {
        const Json& rp = tc.get("rope_parameters");
        if (rp.contains("sliding_attention") && rp.get("sliding_attention").is_object()) {
            const Json& srp = rp.get("sliding_attention");
            c.rope_theta_swa = gf(srp, "rope_theta", c.rope_theta_swa);
            if (srp.contains("mrope_section") && srp.get("mrope_section").is_array() &&
                srp.get("mrope_section").as_array().size() == 3) {
                for (int i = 0; i < 3; ++i)
                    c.mrope_section[i] = static_cast<int>(srp.get("mrope_section").as_array()[i].as_int(c.mrope_section[i]));
            }
        }
        const char* dsa_k = rp.contains("deepseek_sparse_attention") ? "deepseek_sparse_attention"
                            : (rp.contains("indexed_attention") ? "indexed_attention" : nullptr);
        if (dsa_k && rp.get(dsa_k).is_object()) {
            c.rope_theta_dsa = gf(rp.get(dsa_k), "rope_theta", c.rope_theta_dsa);
        }
    }

    // MLP / LatentMoE
    if (tc.contains("mlp_layer_types") && tc.get("mlp_layer_types").is_array()) {
        const auto& arr = tc.get("mlp_layer_types").as_array();
        c.layer_is_moe.resize(c.num_hidden_layers, true);
        for (int l = 0; l < c.num_hidden_layers && l < static_cast<int>(arr.size()); ++l) {
            c.layer_is_moe[l] = (arr[l].as_string() == "sparse");
        }
    }
    c.n_routed_experts      = gi(tc, "n_routed_experts", gi(tc, "num_local_experts", c.n_routed_experts));
    c.n_shared_experts      = gi(tc, "n_shared_experts", c.n_shared_experts);
    c.num_experts_per_tok   = gi(tc, "num_experts_per_tok", c.num_experts_per_tok);
    c.moe_hidden_size       = gi(tc, "routed_expert_hidden_size", gi(tc, "moe_hidden_size", c.moe_hidden_size));
    c.moe_intermediate_size = gi(tc, "moe_intermediate_size", c.moe_intermediate_size);
    c.routed_scaling_factor = gf(tc, "routed_scaling_factor", c.routed_scaling_factor);
    c.norm_topk_prob        = gb(tc, "norm_topk_prob", c.norm_topk_prob);
    c.swiglu_limit          = gf(tc, "swiglu_limit", c.swiglu_limit);

    // Engram / PLE
    const char* lid_k = tc.contains("engram_layer_ids") ? "engram_layer_ids"
                        : (tc.contains("ple_layer_ids") ? "ple_layer_ids" : nullptr);
    if (lid_k && tc.get(lid_k).is_array()) {
        c.engram_layer_ids_1based.clear();
        for (const auto& v : tc.get(lid_k).as_array()) {
            c.engram_layer_ids_1based.push_back(static_cast<int>(v.as_int(0)));
        }
    }
    c.engram_max_ngram_size    = gi(tc, "engram_max_ngram_size", gi(tc, "ngram_size", c.engram_max_ngram_size));
    c.engram_n_head_per_ngram  = gi(tc, "engram_n_head_per_ngram", gi(tc, "heads_per_ngram", c.engram_n_head_per_ngram));
    c.engram_n_embed_per_ngram = gi(tc, "engram_n_embed_per_ngram", gi(tc, "ple_embed_dim_per_ngram", c.engram_n_embed_per_ngram));
    c.engram_pad_id            = gi(tc, "engram_pad_id", gi(tc, "ple_pad_id", c.engram_pad_id));
    c.engram_seed              = gi(tc, "engram_seed", gi(tc, "seed", c.engram_seed));
    c.engram_lookup_table_size = gi(tc, "engram_lookup_table_size", gi(tc, "ple_lookup_table_size", c.engram_lookup_table_size));

    const char* hvs_k = tc.contains("engram_layer_head_vocab_sizes") ? "engram_layer_head_vocab_sizes"
                        : (tc.contains("ple_layer_head_vocab_sizes") ? "ple_layer_head_vocab_sizes" : nullptr);
    if (hvs_k && tc.get(hvs_k).is_object()) {
        const Json& hvs = tc.get(hvs_k);
        c.engram_head_vocab_sizes.clear();
        for (int lid : c.engram_layer_ids_1based) {
            std::string sk = std::to_string(lid);
            std::vector<int64_t> flat;
            if (hvs.contains(sk) && hvs.get(sk).is_array()) {
                for (const auto& ord : hvs.get(sk).as_array()) {
                    if (ord.is_array()) {
                        for (const auto& sz : ord.as_array()) flat.push_back(sz.as_int(0));
                    }
                }
            }
            c.engram_head_vocab_sizes.push_back(std::move(flat));
        }
    }

    c.bos_token_id = gi(tc, "bos_token_id", c.bos_token_id);
    c.pad_token_id = gi(tc, "pad_token_id", c.pad_token_id);
    c.eos_token_id = gi(tc, "eos_token_id", c.eos_token_id);

    // Vision config
    if (root.contains("vision_config") && root.get("vision_config").is_object()) {
        const Json& vc = root.get("vision_config");
        c.vit_depth              = gi(vc, "num_hidden_layers", c.vit_depth);
        c.vit_hidden_size        = gi(vc, "hidden_size", c.vit_hidden_size);
        c.vit_intermediate_size  = gi(vc, "intermediate_size", c.vit_intermediate_size);
        c.vit_num_heads          = gi(vc, "num_attention_heads", c.vit_num_heads);
        c.vit_patch_size         = gi(vc, "patch_size", c.vit_patch_size);
        c.vit_spatial_merge_size = gi(vc, "spatial_merge_size", c.vit_spatial_merge_size);
        c.vit_max_image_size     = gi(vc, "max_image_size", c.vit_max_image_size);
        c.vit_out_hidden_size    = gi(vc, "out_hidden_size", gi(vc, "text_hidden_size", c.vit_out_hidden_size));
        c.vit_rms_eps            = gf(vc, "rms_norm_eps", c.vit_rms_eps);
    }

    // DFly2.1 native speculative block-drafting config (top-level or under text_config)
    auto gi_dfly = [&](const char* k, int def) -> int {
        if (root.contains(k) && !root.get(k).is_null()) return static_cast<int>(root.get(k).as_int(def));
        if (tc.contains(k) && !tc.get(k).is_null())     return static_cast<int>(tc.get(k).as_int(def));
        return def;
    };
    auto gf_dfly = [&](const char* k, float def) -> float {
        if (root.contains(k) && !root.get(k).is_null()) return static_cast<float>(root.get(k).as_double(def));
        if (tc.contains(k) && !tc.get(k).is_null())     return static_cast<float>(tc.get(k).as_double(def));
        return def;
    };
    auto gb_dfly = [&](const char* k, bool def) -> bool {
        if (root.contains(k) && !root.get(k).is_null()) return root.get(k).as_bool(def);
        if (tc.contains(k) && !tc.get(k).is_null())     return tc.get(k).as_bool(def);
        return def;
    };
    const Json* dfly_src = root.contains("dfly_num_hidden_layers") ? &root
                         : (tc.contains("dfly_num_hidden_layers") ? &tc : nullptr);
    if (dfly_src != nullptr) {
        c.dfly_num_hidden_layers = gi_dfly("dfly_num_hidden_layers", c.dfly_num_hidden_layers);
        c.dfly_enabled           = (c.dfly_num_hidden_layers > 0);
        c.dfly_block_size        = gi_dfly("dfly_block_size", c.dfly_block_size);
        c.dfly_mask_token_id     = gi_dfly("dfly_mask_token_id", c.dfly_mask_token_id);
        c.dfly_intermediate_size = gi_dfly("dfly_intermediate_size", c.dfly_intermediate_size);
        c.dfly_rms_norm_eps      = gf_dfly("dfly_rms_norm_eps", c.dfly_rms_norm_eps);
        c.dfly_attn_post_proj_norm = gb_dfly("dfly_attn_post_proj_norm", c.dfly_attn_post_proj_norm);
        c.dfly_sample_from_anchor  = gb_dfly("dfly_sample_from_anchor", c.dfly_sample_from_anchor);
        c.dfly_use_fuse012         = gb_dfly("dfly_use_mtp_fuse012", c.dfly_use_fuse012);
        if (dfly_src->contains("dfly_mtp_fusion") && dfly_src->get("dfly_mtp_fusion").is_string()) {
            c.dfly_use_fuse012 = (dfly_src->get("dfly_mtp_fusion").as_string() == "fuse012");
        }
        c.dfly_enable_logit_correction            = gb_dfly("dfly_enable_logit_correction", c.dfly_enable_logit_correction);
        c.dfly_logit_correction_rank              = gi_dfly("dfly_logit_correction_rank", c.dfly_logit_correction_rank);
        c.dfly_logit_correction_intermediate_size = gi_dfly("dfly_logit_correction_intermediate_size", c.dfly_logit_correction_intermediate_size);
        c.dfly_logit_correction_num_slots         = gi_dfly("dfly_logit_correction_num_slots", c.dfly_logit_correction_num_slots);
        c.dfly_enable_confidence_head             = gb_dfly("dfly_enable_confidence_head", c.dfly_enable_confidence_head);
        c.dfly_confidence_head_with_lc            = gb_dfly("dfly_confidence_head_with_lc", c.dfly_confidence_head_with_lc);
        c.dfly_target_index_topk                  = gi_dfly("dfly_target_index_topk", c.dfly_target_index_topk);
        if (dfly_src->contains("dfly_target_kv_layers") && dfly_src->get("dfly_target_kv_layers").is_array()) {
            c.dfly_target_kv_layers.clear();
            for (const auto& v : dfly_src->get("dfly_target_kv_layers").as_array())
                c.dfly_target_kv_layers.push_back(static_cast<int>(v.as_int(0)));
        }
        if (dfly_src->contains("dfly_target_index_layer") && dfly_src->get("dfly_target_index_layer").is_array()) {
            c.dfly_target_index_layers.clear();
            for (const auto& v : dfly_src->get("dfly_target_index_layer").as_array())
                c.dfly_target_index_layers.push_back(static_cast<int>(v.as_int(0)));
        }
    }

    return c;
}

HyV4FlashConfig HyV4FlashConfig::from_config_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("HyV4FlashConfig: cannot open " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return from_json_string(ss.str());
}

} // namespace roq
