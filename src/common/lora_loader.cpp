// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lora.h"
#include "roq/hip_utils.h"
#include "roq/json.h"
#include "roq/runtime.h"
#include "roq/safetensors.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace roq {

namespace {

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() &&
           s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string& s, const std::string& pfx) {
    return s.size() >= pfx.size() && s.compare(0, pfx.size(), pfx) == 0;
}

std::string strip_peft_prefixes(std::string s) {
    bool changed = true;
    while (changed) {
        changed = false;
        for (const char* pfx : {"base_model.model.", "base_model."}) {
            size_t len = std::strlen(pfx);
            if (s.size() > len && s.compare(0, len, pfx) == 0) {
                s.erase(0, len);
                changed = true;
            }
        }
    }
    return s;
}

// Generate architecture-agnostic prefix aliases so both text-only PEFT
// ("model.layers.0...") and multimodal/Mistral PEFT ("model.language_model.layers.0..."
// or "layers.0...") match cleanly.
std::vector<std::string> expand_key_aliases(const std::string& raw) {
    std::string k = strip_peft_prefixes(raw);
    if (ends_with(k, ".weight")) k.resize(k.size() - 7);
    std::vector<std::string> out;
    auto push_unique = [&](const std::string& cand) {
        if (cand.empty()) return;
        for (const auto& e : out) if (e == cand) return;
        out.push_back(cand);
    };
    push_unique(k);
    if (starts_with(k, "model.language_model.")) {
        std::string rest = k.substr(std::strlen("model.language_model."));
        push_unique("model." + rest);
        push_unique(rest);
    } else if (starts_with(k, "model.")) {
        std::string rest = k.substr(std::strlen("model."));
        push_unique("model.language_model." + rest);
        push_unique(rest);
    } else {
        push_unique("model." + k);
        push_unique("model.language_model." + k);
    }
    return out;
}

template <typename T>
T* upload_dev_lora(const T* host_src, size_t count, int dev, size_t& vram_acc) {
    if (!host_src || count == 0) return nullptr;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    T* d_ptr = nullptr;
    const size_t bytes = count * sizeof(T);
    ROQ_HIP_CHECK(hipMalloc(&d_ptr, bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_ptr, host_src, bytes, hipMemcpyHostToDevice));
    vram_acc += bytes;
    return d_ptr;
}

} // namespace

// ============================================================================
// LoraAdapterHost
// ============================================================================

bool LoraAdapterHost::parse_peft_key(const std::string& raw_key,
                                     std::string& out_module,
                                     std::string& out_kind) {
    std::string k = strip_peft_prefixes(raw_key);
    out_module.clear();
    out_kind.clear();

    // Standard PEFT:
    //   <mod>.lora_A.weight
    //   <mod>.lora_A.<adapter_name>.weight
    //   <mod>.lora_B.weight
    //   <mod>.lora_B.<adapter_name>.weight
    //   <mod>.lora_magnitude_vector... (DoRA)
    //   <mod>.bias (optional when bias != "none")
    size_t pos_a = k.rfind(".lora_A.");
    if (pos_a != std::string::npos && ends_with(k, ".weight")) {
        out_module = k.substr(0, pos_a);
        out_kind = "lora_A";
        return true;
    }
    size_t pos_b = k.rfind(".lora_B.");
    if (pos_b != std::string::npos && ends_with(k, ".weight")) {
        out_module = k.substr(0, pos_b);
        out_kind = "lora_B";
        return true;
    }
    if (ends_with(k, ".lora_A")) {
        out_module = k.substr(0, k.size() - 7);
        out_kind = "lora_A";
        return true;
    }
    if (ends_with(k, ".lora_B")) {
        out_module = k.substr(0, k.size() - 7);
        out_kind = "lora_B";
        return true;
    }
    if (k.find(".lora_magnitude_vector") != std::string::npos) {
        out_module = k;
        out_kind = "dora_magnitude";
        return true;
    }
    if (ends_with(k, ".bias")) {
        out_module = k.substr(0, k.size() - 5);
        out_kind = "bias";
        return true;
    }
    return false;
}

float LoraAdapterHost::compute_scale(const LoraConfig& cfg,
                                     const std::string& module_name,
                                     int actual_rank) {
    int r = actual_rank > 0 ? actual_rank : cfg.r;
    if (r <= 0) return 1.0f;

    float alpha = (cfg.lora_alpha > 0.0f) ? cfg.lora_alpha : static_cast<float>(r);

    // Honor PEFT alpha_pattern (longest matching suffix/substring wins)
    size_t best_len = 0;
    for (const auto& kv : cfg.alpha_pattern) {
        if (!kv.first.empty() &&
            (ends_with(module_name, kv.first) || module_name.find(kv.first) != std::string::npos)) {
            if (kv.first.size() >= best_len) {
                best_len = kv.first.size();
                alpha = kv.second;
            }
        }
    }

    if (cfg.use_rslora) {
        return alpha / std::sqrt(static_cast<float>(r));
    }
    return alpha / static_cast<float>(r);
}

void LoraAdapterHost::load(const std::string& path) {
    cfg_ = LoraConfig{};
    projs_.clear();
    max_rank_ = 0;

    fs::path p(path);
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        throw std::runtime_error("LoRA path does not exist: " + path);
    }

    fs::path cfg_path;
    std::string st_path;
    if (fs::is_directory(p, ec)) {
        cfg_path = p / "adapter_config.json";
        fs::path def_st = p / "adapter_model.safetensors";
        if (fs::is_regular_file(def_st, ec)) {
            st_path = def_st.string();
        } else {
            st_path = p.string(); // Let SafeTensorsDir scan *.safetensors
        }
    } else {
        st_path = p.string();
        if (p.has_parent_path()) {
            fs::path sib = p.parent_path() / "adapter_config.json";
            if (fs::is_regular_file(sib, ec)) cfg_path = sib;
        }
    }

    // 1. Parse adapter_config.json if present
    if (!cfg_path.empty() && fs::is_regular_file(cfg_path, ec)) {
        std::ifstream ifs(cfg_path);
        if (!ifs) throw std::runtime_error("Failed to open " + cfg_path.string());
        std::ostringstream oss;
        oss << ifs.rdbuf();
        Json root;
        if (!Json::try_parse(oss.str(), root) || !root.is_object()) {
            throw std::runtime_error("Malformed JSON in " + cfg_path.string());
        }
        cfg_.r = static_cast<int>(root.get("r").as_int(0));
        cfg_.lora_alpha = static_cast<float>(root.get("lora_alpha").as_double(0.0));
        cfg_.use_rslora = root.get("use_rslora").as_bool(false);
        cfg_.use_dora = root.get("use_dora").as_bool(false);
        cfg_.bias = root.get("bias").is_string() ? root.get("bias").as_string() : "none";
        cfg_.peft_type = root.get("peft_type").is_string() ? root.get("peft_type").as_string() : "LORA";
        cfg_.base_model_name = root.get("base_model_name_or_path").is_string()
                                   ? root.get("base_model_name_or_path").as_string()
                                   : "";

        const auto& tp = root.get("target_parameters");
        if (tp.is_array()) {
            for (const auto& item : tp.as_array()) {
                if (item.is_string() && !item.as_string().empty()) {
                    cfg_.target_parameters.push_back(item.as_string());
                }
            }
        }
        const auto& rp = root.get("rank_pattern");
        if (rp.is_object()) {
            for (const auto& kv : rp.as_object()) {
                cfg_.rank_pattern[kv.first] = static_cast<int>(kv.second.as_int(0));
            }
        }
        const auto& ap = root.get("alpha_pattern");
        if (ap.is_object()) {
            for (const auto& kv : ap.as_object()) {
                cfg_.alpha_pattern[kv.first] = static_cast<float>(kv.second.as_double(0.0));
            }
        }
        if (cfg_.use_dora) {
            throw std::runtime_error(
                "DoRA adapters (use_dora=true) require base weight norm rescaling and are not yet supported; "
                "standard PEFT LoRA / rsLoRA adapters work unmodified.");
        }
    }

    // 2. Load SafeTensors weights
    SafeTensorsDir st(st_path);
    struct RawPair {
        std::string a_key;
        std::string b_key;
        std::string bias_key;
    };
    std::unordered_map<std::string, RawPair> raw_map;
    int ignored_tensors = 0;

    for (const auto& tname : st.tensor_names()) {
        std::string mod, kind;
        if (!parse_peft_key(tname, mod, kind)) {
            ++ignored_tensors;
            continue;
        }
        if (kind == "dora_magnitude") {
            throw std::runtime_error(
                "Detected DoRA magnitude tensor (" + tname +
                "); standard PEFT LoRA / rsLoRA adapters work unmodified, DoRA is not yet supported.");
        }
        auto& rp = raw_map[mod];
        if (kind == "lora_A") rp.a_key = tname;
        else if (kind == "lora_B") rp.b_key = tname;
        else if (kind == "bias") rp.bias_key = tname;
    }

    // Map PEFT 3D target_parameters parent module (e.g. "...mlp.experts") -> full param name ("...mlp.experts.down_proj")
    std::unordered_map<std::string, std::string> target_param_by_parent;
    for (const auto& tp_name : cfg_.target_parameters) {
        auto dot = tp_name.rfind('.');
        if (dot != std::string::npos && dot > 0) {
            std::string parent = tp_name.substr(0, dot);
            for (const auto& al : expand_key_aliases(parent)) {
                target_param_by_parent[al] = tp_name;
            }
        }
    }

    for (const auto& kv : raw_map) {
        const std::string& mod = kv.first;
        const RawPair& rp = kv.second;
        if (rp.a_key.empty() || rp.b_key.empty()) continue;

        const auto& ia = st.info(rp.a_key);
        const auto& ib = st.info(rp.b_key);
        if (ia.shape.size() != 2 || ib.shape.size() != 2) {
            throw std::runtime_error("LoRA tensors must be 2D for module: " + mod);
        }
        int rank_a = static_cast<int>(ia.shape[0]);
        int cols   = static_cast<int>(ia.shape[1]);
        int rows   = static_cast<int>(ib.shape[0]);
        int rank_b = static_cast<int>(ib.shape[1]);
        if (rank_a != rank_b || rank_a <= 0 || rows <= 0 || cols <= 0) {
            throw std::runtime_error("Mismatched LoRA A/B shapes for module " + mod +
                                     ": A=[" + std::to_string(rank_a) + "," + std::to_string(cols) +
                                     "], B=[" + std::to_string(rows) + "," + std::to_string(rank_b) + "]");
        }

        // Check if this module is a PEFT ParamWrapper 3D MoE target_parameter:
        //   A is [E * r, K] laid out as [E, r, K], B is [N, r * E] laid out as [N, r, E]!
        std::string tp_full_name;
        for (const auto& al : expand_key_aliases(mod)) {
            auto it = target_param_by_parent.find(al);
            if (it != target_param_by_parent.end()) {
                tp_full_name = it->second;
                break;
            }
        }

        LoraProjection proj;
        proj.rows = rows;
        proj.cols = cols;
        if (!tp_full_name.empty()) {
            int r_per_exp = cfg_.r;
            for (const auto& pkv : cfg_.rank_pattern) {
                if (pkv.second > 0 && tp_full_name.find(pkv.first) != std::string::npos) {
                    r_per_exp = pkv.second;
                    break;
                }
            }
            if (r_per_exp > 0 && rank_a > r_per_exp && (rank_a % r_per_exp) == 0) {
                const int E = rank_a / r_per_exp;
                proj.module_name = tp_full_name;
                proj.num_experts = E;
                proj.rank = r_per_exp;
                proj.scale = compute_scale(cfg_, tp_full_name, r_per_exp);
                proj.a_bf16 = st.read_as_bf16(rp.a_key); // Already [E, r, K]
                // Repack PEFT ParamWrapper B [N, r, E] -> contiguous per-expert [E, N, r]
                std::vector<uint16_t> b_raw = st.read_as_bf16(rp.b_key);
                proj.b_bf16.resize(b_raw.size());
                for (int e = 0; e < E; ++e) {
                    uint16_t* dst_e = proj.b_bf16.data() + static_cast<size_t>(e) * rows * r_per_exp;
                    for (int n = 0; n < rows; ++n) {
                        for (int rk = 0; rk < r_per_exp; ++rk) {
                            dst_e[static_cast<size_t>(n) * r_per_exp + rk] =
                                b_raw[(static_cast<size_t>(n) * r_per_exp + rk) * E + e];
                        }
                    }
                }
                max_rank_ = std::max(max_rank_, proj.rank);
                projs_[tp_full_name] = std::move(proj);
                continue;
            }
        }

        proj.module_name = mod;
        proj.num_experts = 1;
        proj.rank = rank_a;
        proj.scale = compute_scale(cfg_, mod, rank_a);
        proj.a_bf16 = st.read_as_bf16(rp.a_key);
        proj.b_bf16 = st.read_as_bf16(rp.b_key);
        if (!rp.bias_key.empty()) {
            proj.bias_fp32 = st.read_as_fp32(rp.bias_key);
            if (static_cast<int>(proj.bias_fp32.size()) != rows) {
                throw std::runtime_error("LoRA bias shape mismatch for module " + mod);
            }
        }
        max_rank_ = std::max(max_rank_, proj.rank);
        projs_[mod] = std::move(proj);
    }

    if (projs_.empty()) {
        throw std::runtime_error("No valid LoRA (lora_A / lora_B) tensor pairs found in: " + path);
    }
    if (ignored_tensors > 0) {
        std::printf("[LoRA] Note: skipped %d non-LoRA tensor(s) in %s\n", ignored_tensors, path.c_str());
    }
}

const LoraProjection* LoraAdapterHost::find(const std::string& key) const {
    for (const auto& alias : expand_key_aliases(key)) {
        auto it = projs_.find(alias);
        if (it != projs_.end()) return &it->second;
    }
    return nullptr;
}

const LoraProjection* LoraAdapterHost::find_any(const std::vector<std::string>& keys) const {
    for (const auto& k : keys) {
        if (const auto* p = find(k)) return p;
    }
    return nullptr;
}

// ============================================================================
// LoraSlot & LoraRegistry
// ============================================================================

void LoraSlot::free_gpu() {
    if (!d_A && !d_B && !d_bias) return;
    (void)hipSetDevice(device_id);
    if (d_A)    { (void)hipFree(d_A);    d_A = nullptr; }
    if (d_B)    { (void)hipFree(d_B);    d_B = nullptr; }
    if (d_bias) { (void)hipFree(d_bias); d_bias = nullptr; }
    rank = rows = cols = 0;
    vram_bytes = 0;
}

LoraSlot LoraRegistry::upload_full(const LoraProjection& p, int dev) {
    ensure_lora_scratch(dev, 4096, std::max(256, p.rank));
    LoraSlot s;
    s.rank = p.rank;
    s.rows = p.rows;
    s.cols = p.cols;
    s.base_scale = p.scale;
    s.scale = p.scale;
    s.device_id = dev;
    s.d_A = upload_dev_lora(p.a_bf16.data(), p.a_bf16.size(), dev, s.vram_bytes);
    s.d_B = upload_dev_lora(p.b_bf16.data(), p.b_bf16.size(), dev, s.vram_bytes);
    if (!p.bias_fp32.empty()) {
        s.d_bias = upload_dev_lora(p.bias_fp32.data(), p.bias_fp32.size(), dev, s.vram_bytes);
    }
    return s;
}

LoraSlot LoraRegistry::upload_col_split(const LoraProjection& p,
                                        int row_start, int local_rows, int dev) {
    if (row_start < 0 || local_rows <= 0 || row_start + local_rows > p.rows) {
        throw std::runtime_error("LoRA col_split out of bounds for " + p.module_name +
                                 ": rows=" + std::to_string(p.rows) +
                                 ", slice=[" + std::to_string(row_start) + "+" + std::to_string(local_rows) + "]");
    }
    ensure_lora_scratch(dev, 4096, std::max(256, p.rank));
    LoraSlot s;
    s.rank = p.rank;
    s.rows = local_rows;
    s.cols = p.cols;
    s.base_scale = p.scale;
    s.scale = p.scale;
    s.device_id = dev;
    s.d_A = upload_dev_lora(p.a_bf16.data(), p.a_bf16.size(), dev, s.vram_bytes);
    const uint16_t* b_slice = p.b_bf16.data() + static_cast<size_t>(row_start) * p.rank;
    s.d_B = upload_dev_lora(b_slice, static_cast<size_t>(local_rows) * p.rank, dev, s.vram_bytes);
    if (!p.bias_fp32.empty()) {
        const float* bias_slice = p.bias_fp32.data() + row_start;
        s.d_bias = upload_dev_lora(bias_slice, static_cast<size_t>(local_rows), dev, s.vram_bytes);
    }
    return s;
}

LoraSlot LoraRegistry::upload_row_split(const LoraProjection& p,
                                        int col_start, int local_cols, int dev) {
    if (col_start < 0 || local_cols <= 0 || col_start + local_cols > p.cols) {
        throw std::runtime_error("LoRA row_split out of bounds for " + p.module_name +
                                 ": cols=" + std::to_string(p.cols) +
                                 ", slice=[" + std::to_string(col_start) + "+" + std::to_string(local_cols) + "]");
    }
    ensure_lora_scratch(dev, 4096, std::max(256, p.rank));
    // Slice A [rank, full_cols] -> A_local [rank, local_cols]
    std::vector<uint16_t> a_slice(static_cast<size_t>(p.rank) * local_cols);
    for (int r = 0; r < p.rank; ++r) {
        std::memcpy(a_slice.data() + static_cast<size_t>(r) * local_cols,
                    p.a_bf16.data() + static_cast<size_t>(r) * p.cols + col_start,
                    static_cast<size_t>(local_cols) * sizeof(uint16_t));
    }
    LoraSlot s;
    s.rank = p.rank;
    s.rows = p.rows;
    s.cols = local_cols;
    s.base_scale = p.scale;
    s.scale = p.scale;
    s.device_id = dev;
    s.d_A = upload_dev_lora(a_slice.data(), a_slice.size(), dev, s.vram_bytes);
    s.d_B = upload_dev_lora(p.b_bf16.data(), p.b_bf16.size(), dev, s.vram_bytes);
    // Note: for row-parallel TP=2, bias (if any) must only be added once (only when col_start == 0)!
    if (!p.bias_fp32.empty() && col_start == 0) {
        s.d_bias = upload_dev_lora(p.bias_fp32.data(), p.bias_fp32.size(), dev, s.vram_bytes);
    }
    return s;
}

LoraSlot LoraRegistry::upload_moe_row_split(const LoraProjection& p,
                                            int col_start, int local_cols, int dev) {
    if (p.num_experts <= 0 || col_start < 0 || local_cols <= 0 || col_start + local_cols > p.cols) {
        throw std::runtime_error("LoRA moe_row_split out of bounds for " + p.module_name +
                                 ": E=" + std::to_string(p.num_experts) +
                                 ", cols=" + std::to_string(p.cols) +
                                 ", slice=[" + std::to_string(col_start) + "+" + std::to_string(local_cols) + "]");
    }
    ensure_lora_scratch(dev, 4096, std::max(256, 16 * p.rank));
    const int E = p.num_experts;
    const int R = p.rank;
    std::vector<uint16_t> a_slice(static_cast<size_t>(E) * R * local_cols);
    for (int e = 0; e < E; ++e) {
        for (int r = 0; r < R; ++r) {
            const size_t src_off = (static_cast<size_t>(e) * R + r) * p.cols + col_start;
            const size_t dst_off = (static_cast<size_t>(e) * R + r) * local_cols;
            std::memcpy(a_slice.data() + dst_off, p.a_bf16.data() + src_off,
                        static_cast<size_t>(local_cols) * sizeof(uint16_t));
        }
    }
    LoraSlot s;
    s.num_experts = E;
    s.rank = R;
    s.rows = p.rows;
    s.cols = local_cols;
    s.base_scale = p.scale;
    s.scale = p.scale;
    s.device_id = dev;
    s.d_A = upload_dev_lora(a_slice.data(), a_slice.size(), dev, s.vram_bytes);
    s.d_B = upload_dev_lora(p.b_bf16.data(), p.b_bf16.size(), dev, s.vram_bytes);
    return s;
}

LoraSlot LoraRegistry::upload_segments_col_split(
    const std::vector<const LoraProjection*>& segs,
    const std::vector<int>& seg_row_starts,
    const std::vector<int>& seg_local_rows,
    int dev) {
    const size_t nseg = segs.size();
    if (nseg == 0 || seg_row_starts.size() != nseg || seg_local_rows.size() != nseg) return {};

    int total_rows = 0;
    int total_rank = 0;
    int cols = 0;
    bool any_bias = false;

    for (size_t i = 0; i < nseg; ++i) {
        total_rows += seg_local_rows[i];
        if (!segs[i]) continue;
        const auto& p = *segs[i];
        if (cols == 0) cols = p.cols;
        else if (p.cols != cols) {
            throw std::runtime_error("LoRA fused segment input-dim mismatch on " + p.module_name);
        }
        if (seg_row_starts[i] < 0 || seg_local_rows[i] < 0 ||
            seg_row_starts[i] + seg_local_rows[i] > p.rows) {
            throw std::runtime_error("LoRA fused segment row slice out of bounds on " + p.module_name);
        }
        total_rank += p.rank;
        if (!p.bias_fp32.empty()) any_bias = true;
    }
    if (total_rank == 0 || total_rows == 0 || cols == 0) return {};

    // Stack A_i vertically -> [total_rank, cols]
    // Place B_i (pre-scaled by p.scale so combined slot uses scale = 1.0f!) into block-diagonal
    // rows [row_off .. row_off + local_rows_i), cols [rank_off .. rank_off + rank_i)!
    std::vector<uint16_t> comb_a(static_cast<size_t>(total_rank) * cols, 0);
    std::vector<uint16_t> comb_b(static_cast<size_t>(total_rows) * total_rank, 0);
    std::vector<float>    comb_bias(any_bias ? static_cast<size_t>(total_rows) : 0, 0.0f);

    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f; std::memcpy(&f, &u, 4); return f;
    };
    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t u; std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };

    int row_off = 0;
    int rank_off = 0;
    for (size_t i = 0; i < nseg; ++i) {
        const int lr = seg_local_rows[i];
        if (segs[i]) {
            const auto& p = *segs[i];
            std::memcpy(comb_a.data() + static_cast<size_t>(rank_off) * cols,
                        p.a_bf16.data(),
                        static_cast<size_t>(p.rank) * cols * sizeof(uint16_t));
            const int r0 = seg_row_starts[i];
            for (int r = 0; r < lr; ++r) {
                const uint16_t* src_row = p.b_bf16.data() + static_cast<size_t>(r0 + r) * p.rank;
                uint16_t* dst_row = comb_b.data() + static_cast<size_t>(row_off + r) * total_rank + rank_off;
                if (std::fabs(p.scale - 1.0f) < 1e-6f) {
                    std::memcpy(dst_row, src_row, static_cast<size_t>(p.rank) * sizeof(uint16_t));
                } else {
                    for (int k = 0; k < p.rank; ++k) {
                        dst_row[k] = f32_to_bf16(bf16_to_f32(src_row[k]) * p.scale);
                    }
                }
            }
            if (any_bias && !p.bias_fp32.empty()) {
                std::memcpy(comb_bias.data() + row_off,
                            p.bias_fp32.data() + r0,
                            static_cast<size_t>(lr) * sizeof(float));
            }
            rank_off += p.rank;
        }
        row_off += lr;
    }

    ensure_lora_scratch(dev, 4096, std::max(256, total_rank));
    LoraSlot s;
    s.rank = total_rank;
    s.rows = total_rows;
    s.cols = cols;
    s.base_scale = 1.0f; // Individual segment scales already folded into comb_b
    s.scale = 1.0f;
    s.device_id = dev;
    s.d_A = upload_dev_lora(comb_a.data(), comb_a.size(), dev, s.vram_bytes);
    s.d_B = upload_dev_lora(comb_b.data(), comb_b.size(), dev, s.vram_bytes);
    if (any_bias) {
        s.d_bias = upload_dev_lora(comb_bias.data(), comb_bias.size(), dev, s.vram_bytes);
    }
    return s;
}

void LoraRegistry::unbind_active() {
    if (active_name_.empty()) return;
    auto it = adapters_.find(active_name_);
    if (it != adapters_.end()) {
        for (auto& b : it->second.bindings) {
            if (b.mat) b.mat->lora = nullptr;
        }
    }
    active_name_.clear();
    active_scale_ = 1.0f;
}

void LoraRegistry::register_adapter(Adapter&& adapter) {
    if (adapter.name.empty()) {
        throw std::runtime_error("LoRA adapter name cannot be empty");
    }
    if (active_name_ == adapter.name) {
        unbind_active();
    }
    auto it = adapters_.find(adapter.name);
    if (it != adapters_.end()) {
        for (auto& b : it->second.bindings) {
            if (b.mat && b.mat->lora == &b.slot) b.mat->lora = nullptr;
            b.slot.free_gpu();
        }
        adapters_.erase(it);
    }
    adapters_.emplace(adapter.name, std::move(adapter));
}

bool LoraRegistry::set_active(const std::string& name, float scale_mul) {
    if (name.empty()) {
        unbind_active();
        return true;
    }
    auto it = adapters_.find(name);
    if (it == adapters_.end()) return false;
    if (active_name_ != name) {
        unbind_active();
    }
    auto& ad = it->second;
    const float eff_mul = scale_mul * ad.default_scale;
    for (auto& b : ad.bindings) {
        b.slot.scale = b.slot.base_scale * eff_mul;
        if (b.mat) b.mat->lora = &b.slot;
    }
    active_name_ = name;
    active_scale_ = scale_mul;
    return true;
}

std::vector<std::string> LoraRegistry::loaded_names() const {
    std::vector<std::string> out;
    out.reserve(adapters_.size());
    for (const auto& kv : adapters_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

double LoraRegistry::total_vram_gb() const {
    size_t tot = 0;
    for (const auto& kv : adapters_) tot += kv.second.vram_bytes;
    return static_cast<double>(tot) / 1e9;
}

void LoraRegistry::clear_all() {
    unbind_active();
    for (auto& kv : adapters_) {
        for (auto& b : kv.second.bindings) {
            if (b.mat) b.mat->lora = nullptr;
            b.slot.free_gpu();
        }
    }
    adapters_.clear();
}

} // namespace roq
