// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/qwen4_config.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace roq {

namespace {
constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kSplitMixM1    = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kSplitMixM2    = 0x94D049BB133111EBULL;
constexpr uint64_t kPrime1        = 10007ULL;

inline uint64_t splitmix64(uint64_t v) {
    v += kSplitMixGamma;
    v = (v ^ (v >> 30)) * kSplitMixM1;
    v = (v ^ (v >> 27)) * kSplitMixM2;
    return v ^ (v >> 31);
}

bool is_prime_i64(int64_t v) {
    if (v < 2) return false;
    if ((v & 1) == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

int64_t find_nth_prime_after(int64_t start, int count) {
    int64_t p = start;
    for (int i = 0; i < count; ++i) {
        ++p;
        while (!is_prime_i64(p)) ++p;
    }
    return p;
}
} // namespace

void Qwen4Config::init_ple_tables() {
    const int n_heads = ngram_heads();
    ple_head_vocab_sizes.clear();
    ple_head_offsets.clear();
    ple_total_vocab_size = 0;

    // ple_layer_index = 0 (only one PLE layer at ple_layer_ids = [2])
    const int ple_layer_index = 0;
    for (int h = 0; h < n_heads; ++h) {
        int global_h = ple_layer_index * n_heads + h;
        int64_t sz = find_nth_prime_after(ngram_vocab_size_base - 1, global_h + 1);
        ple_head_vocab_sizes.push_back(sz);
        ple_head_offsets.push_back(ple_total_vocab_size);
        ple_total_vocab_size += sz;
    }
    ple_padded_vocab_size = ((ple_total_vocab_size + make_ngram_vocab_size_divisible_by - 1) /
                             make_ngram_vocab_size_divisible_by) * make_ngram_vocab_size_divisible_by;

    // Official Qwen/Qwen4-35B-A3B stored layer_multipliers (verified from BF16 checkpoint)
    ple_layer_multipliers = {23703573157769LL, 20109073645365LL, 8052911324071LL};
}

void Qwen4Config::compute_ple_ngram_ids(const int32_t* token_ids, int seq_len,
                                        const int32_t* prev_context,
                                        int64_t* out_ngram_ids) const {
    const int ctx = ngram_size - 1; // 2
    const int total_len = ctx + seq_len;
    std::vector<int64_t> hist(total_len);
    for (int i = 0; i < ctx; ++i) {
        hist[i] = prev_context ? static_cast<int64_t>(prev_context[i]) : static_cast<int64_t>(eos_token_id);
    }
    for (int i = 0; i < seq_len; ++i) {
        hist[ctx + i] = static_cast<int64_t>(token_ids[i]);
    }

    // Track last EOS position strictly before each index (matching _shift_right_ignore_eos)
    std::vector<int> prev_eos(total_len, -1);
    int last_eos = -1;
    for (int i = 0; i < total_len; ++i) {
        prev_eos[i] = last_eos;
        if (hist[i] == eos_token_id) last_eos = i;
    }

    auto get_shifted = [&](int pos, int shift) -> int64_t {
        if (shift == 0) return hist[pos];
        int seg_start = prev_eos[pos] + 1;
        int pos_in_seg = pos - seg_start;
        if (pos_in_seg >= shift && (pos - shift) >= 0) {
            return hist[pos - shift];
        }
        return static_cast<int64_t>(eos_token_id);
    };

    const int n_heads = ngram_heads();
    for (int t = 0; t < seq_len; ++t) {
        int pos = ctx + t;
        int64_t s0 = get_shifted(pos, 0);
        int64_t s1 = get_shifted(pos, 1);
        int64_t s2 = get_shifted(pos, 2);

        // Bigram (ngram = 2) -> heads 0..7
        int64_t mix2 = (s0 * ple_layer_multipliers[0]) ^ (s1 * ple_layer_multipliers[1]);
        // Trigram (ngram = 3) -> heads 8..15
        int64_t mix3 = mix2 ^ (s2 * ple_layer_multipliers[2]);

        int64_t* dst = out_ngram_ids + static_cast<size_t>(t) * n_heads;
        for (int h = 0; h < heads_per_ngram; ++h) {
            int64_t sz = ple_head_vocab_sizes[h];
            // Python/PyTorch torch.remainder (non-negative Euclidean modulo!)
            int64_t r = mix2 % sz;
            if (r < 0) r += sz;
            dst[h] = r + ple_head_offsets[h];
        }
        for (int h = heads_per_ngram; h < n_heads; ++h) {
            int64_t sz = ple_head_vocab_sizes[h];
            int64_t r = mix3 % sz;
            if (r < 0) r += sz;
            dst[h] = r + ple_head_offsets[h];
        }
    }
}

Qwen4Config Qwen4Config::from_json_file(const std::string& path) {
    // Default config matches official Qwen/Qwen4-35B-A3B config.json exactly.
    // To avoid matching nested "mtp" or "vision_config" keys, strip those sub-objects first!
    Qwen4Config cfg;
    std::ifstream ifs(path);
    if (ifs.good()) {
        std::stringstream ss;
        ss << ifs.rdbuf();
        std::string txt = ss.str();

        auto strip_block = [&](const std::string& key) {
            auto pos = txt.find("\"" + key + "\"");
            if (pos == std::string::npos) return;
            auto ob = txt.find('{', pos);
            if (ob == std::string::npos) return;
            int depth = 0;
            size_t end = ob;
            for (; end < txt.size(); ++end) {
                if (txt[end] == '{') ++depth;
                else if (txt[end] == '}') { if (--depth == 0) { ++end; break; } }
            }
            txt.erase(pos, end - pos);
        };
        strip_block("mtp");
        strip_block("vision_config");

        auto extract_int = [&](const std::string& key, int& target) {
            std::string needle = "\"" + key + "\"";
            auto pos = txt.find(needle);
            if (pos == std::string::npos) return;
            pos = txt.find(':', pos + needle.size());
            if (pos == std::string::npos) return;
            ++pos;
            while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t' || txt[pos] == '[')) ++pos;
            try { target = std::stoi(txt.substr(pos)); } catch (...) {}
        };
        extract_int("hidden_size", cfg.hidden_size);
        extract_int("num_hidden_layers", cfg.num_hidden_layers);
        extract_int("vocab_size", cfg.vocab_size);
        extract_int("num_experts", cfg.num_experts);
        extract_int("num_experts_per_tok", cfg.num_experts_per_tok);
        extract_int("moe_intermediate_size", cfg.moe_intermediate_size);
        extract_int("head_dim", cfg.head_dim);
        extract_int("num_attention_heads", cfg.num_attention_heads);
        extract_int("num_key_value_heads", cfg.num_key_value_heads);
    }
    cfg.init_ple_tables();
    return cfg;
}

} // namespace roq
