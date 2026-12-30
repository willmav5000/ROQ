// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/muse_glimmer_runtime.h"
#include "roq/engine_common.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

namespace roq {

namespace {

std::atomic<uint64_t> g_mg_state_id{1};

template <typename T>
void free_ptr_on(int dev, T*& p) {
    if (p) { (void)hipSetDevice(dev); (void)hipFree(p); p = nullptr; }
}

float* upload_fp32_mg(const float* data, size_t n, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* p = nullptr;
    size_t b = n * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&p, b));
    ROQ_HIP_CHECK(hipMemcpy(p, data, b, hipMemcpyHostToDevice));
    vram += b;
    return p;
}

DeviceMatrix upload_mat_mg(const void* data, size_t bytes, Codec c, uint32_t seed,
                           int rows, int cols, int dev, size_t& vram, bool allow_soa = true,
                           uint32_t out_seed = 0) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.codec = c; m.hadamard_seed = seed; m.out_fwht_seed = out_seed; m.rows = rows; m.cols = cols; m.bytes = bytes;
    if (allow_soa && codec_supports_soa(c) && (cols % 128 == 0)) {
        std::vector<uint8_t> soa(bytes);
        std::memcpy(soa.data(), data, bytes);
        repack_matrix_aos_to_soa(soa.data(), rows, cols, c);
        m.is_soa = true;
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, soa.data(), bytes, hipMemcpyHostToDevice));
    } else {
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, data, bytes, hipMemcpyHostToDevice));
    }
    vram += bytes;
    return m;
}

DeviceMatrix load_bf16_rows_mg(const SafeTensorsDir& st, const std::string& name,
                               int r0, int r_cnt, int cols, int dev, size_t& vram) {
    const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(name));
    size_t b = static_cast<size_t>(r_cnt) * cols * 2;
    return upload_mat_mg(src + static_cast<size_t>(r0) * cols, b, Codec::BF16, 0, r_cnt, cols, dev, vram, false);
}

DeviceMatrix load_bf16_cols_mg(const SafeTensorsDir& st, const std::string& name,
                               int rows, int full_cols, int c0, int c_cnt, int dev, size_t& vram) {
    const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(name));
    std::vector<uint16_t> buf(static_cast<size_t>(rows) * c_cnt);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * c_cnt,
                    src + static_cast<size_t>(r) * full_cols + c0,
                    static_cast<size_t>(c_cnt) * 2);
    }
    return upload_mat_mg(buf.data(), buf.size() * 2, Codec::BF16, 0, rows, c_cnt, dev, vram, false);
}

DeviceMatrix load_bf16_fused_mg(const SafeTensorsDir& st,
                                const std::vector<std::tuple<std::string, int, int>>& parts,
                                int cols, int dev, size_t& vram) {
    int tot_r = 0;
    for (const auto& p : parts) tot_r += std::get<2>(p);
    std::vector<uint16_t> buf(static_cast<size_t>(tot_r) * cols);
    size_t cur = 0;
    for (const auto& p : parts) {
        const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(std::get<0>(p)));
        int r0 = std::get<1>(p), rn = std::get<2>(p);
        std::memcpy(buf.data() + cur * cols, src + static_cast<size_t>(r0) * cols, static_cast<size_t>(rn) * cols * 2);
        cur += rn;
    }
    return upload_mat_mg(buf.data(), buf.size() * 2, Codec::BF16, 0, tot_r, cols, dev, vram, false);
}

DeviceMatrix load_roq_mat_mg(const RoqReader& rd, const std::string& name,
                             int rank, int tp, int split_mode /*0=rep, 1=row, 2=col*/,
                             int dev, size_t& vram, bool allow_soa = true) {
    const TensorEntry* te = rd.find_tensor(name);
    if (!te) throw std::runtime_error("MuseGlimmer .roq missing tensor: " + name);
    Codec c = static_cast<Codec>(te->codec);
    uint32_t out_seed = (te->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te->hadamard_seed) : 0u;
    int rows = static_cast<int>(te->shape[0]);
    int cols = static_cast<int>(te->shape[1]);
    const void* ptr = rd.tensor_ptr(*te);
    if (tp == 1 || split_mode == 0) {
        return upload_mat_mg(ptr, te->data_bytes, c, te->hadamard_seed, rows, cols, dev, vram, allow_soa, out_seed);
    } else if (split_mode == 1) {
        int rl = rows / tp;
        auto sl = slice_roq_rows(ptr, rows, cols, c, rank * rl, rl);
        return upload_mat_mg(sl.data(), sl.size(), c, te->hadamard_seed, rl, cols, dev, vram, allow_soa, out_seed);
    } else {
        int cl = cols / tp;
        auto sl = slice_roq_cols(ptr, rows, cols, c, rank * cl, cl);
        return upload_mat_mg(sl.data(), sl.size(), c, te->hadamard_seed, rows, cl, dev, vram, allow_soa, out_seed);
    }
}

DeviceMatrix load_roq_fused_mg(const RoqReader& rd,
                               const std::vector<std::tuple<std::string, int, int>>& parts,
                               int cols, int dev, size_t& vram) {
    const TensorEntry* te0 = rd.find_tensor(std::get<0>(parts[0]));
    if (!te0) throw std::runtime_error("MuseGlimmer .roq missing fused tensor: " + std::get<0>(parts[0]));
    Codec c = static_cast<Codec>(te0->codec);
    uint32_t seed = te0->hadamard_seed;
    uint32_t out_seed = (te0->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(seed) : 0u;
    int tot_r = 0;
    for (const auto& p : parts) tot_r += std::get<2>(p);

    size_t hdr = row_scales_padded_bytes(tot_r, c);
    std::vector<uint8_t> out(matrix_payload_bytes(tot_r, cols, c), 0);
    float* dst_sc = (hdr > 0) ? reinterpret_cast<float*>(out.data()) : nullptr;
    uint8_t* dst_body = out.data() + hdr;
    int cur = 0;

    if (is_ft_codec(c)) {
        size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(c);
        for (const auto& p : parts) {
            const TensorEntry* te = rd.find_tensor(std::get<0>(p));
            if (!te) throw std::runtime_error("MuseGlimmer .roq missing fused part: " + std::get<0>(p));
            int r0 = std::get<1>(p), rn = std::get<2>(p);
            int full_r = static_cast<int>(te->shape[0]);
            const uint8_t* src = static_cast<const uint8_t*>(rd.tensor_ptr(*te));
            size_t shdr = row_scales_padded_bytes(full_r, c);
            std::memcpy(dst_sc + cur, reinterpret_cast<const float*>(src) + r0, static_cast<size_t>(rn) * 4);
            std::memcpy(dst_body + static_cast<size_t>(cur / 16) * trow_b,
                        src + shdr + static_cast<size_t>(r0 / 16) * trow_b,
                        static_cast<size_t>(rn / 16) * trow_b);
            cur += rn;
        }
        return upload_mat_mg(out.data(), out.size(), c, seed, tot_r, cols, dev, vram, false, out_seed);
    }

    size_t blk_b = block_bytes_for_codec(c);
    int nb = (cols + 127) / 128;
    size_t row_b = (c == Codec::BF16 || c == Codec::FP16) ? (static_cast<size_t>(cols) * 2)
                                                          : (static_cast<size_t>(nb) * blk_b);
    for (const auto& p : parts) {
        const TensorEntry* te = rd.find_tensor(std::get<0>(p));
        if (!te) throw std::runtime_error("MuseGlimmer .roq missing fused part: " + std::get<0>(p));
        int r0 = std::get<1>(p), rn = std::get<2>(p);
        int full_r = static_cast<int>(te->shape[0]);
        const uint8_t* src = static_cast<const uint8_t*>(rd.tensor_ptr(*te));
        size_t shdr = row_scales_padded_bytes(full_r, c);
        if (dst_sc) std::memcpy(dst_sc + cur, reinterpret_cast<const float*>(src) + r0, static_cast<size_t>(rn) * 4);
        std::memcpy(dst_body + static_cast<size_t>(cur) * row_b, src + shdr + static_cast<size_t>(r0) * row_b, static_cast<size_t>(rn) * row_b);
        cur += rn;
    }
    return upload_mat_mg(out.data(), out.size(), c, seed, tot_r, cols, dev, vram, true, out_seed);
}

float* load_roq_vec_mg(const RoqReader& rd, const std::string& name, int cnt, int dev, size_t& vram) {
    const TensorEntry* te = rd.find_tensor(name);
    if (!te) throw std::runtime_error("MuseGlimmer .roq missing vector: " + name);
    Codec c = static_cast<Codec>(te->codec);
    const void* ptr = rd.tensor_ptr(*te);
    std::vector<float> tmp(cnt);
    if (c == Codec::FP32) {
        std::memcpy(tmp.data(), ptr, static_cast<size_t>(cnt) * 4);
    } else {
        const uint16_t* bp = static_cast<const uint16_t*>(ptr);
        for (int i = 0; i < cnt; ++i) {
            uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
            std::memcpy(&tmp[i], &u, 4);
        }
    }
    return upload_fp32_mg(tmp.data(), cnt, dev, vram);
}

} // namespace

// ============================================================================
// Scratch, RankState & SequenceState
// ============================================================================
void MgScratchGPU::allocate(const MuseGlimmerConfig& cfg, int tp, int max_tok, int dev) {
    free_all(dev);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    max_tokens = max_tok;
    int H = cfg.hidden_size;
    int local_q = cfg.num_attention_heads / tp;
    int local_kv = cfg.num_key_value_heads / tp;
    int I_local = cfg.intermediate_size / tp;
    const int v_split = (tp == 2) ? ((cfg.vocab_size / 2) & ~127) : cfg.vocab_size;
    const int V_local = (tp == 2) ? std::max(v_split, cfg.vocab_size - v_split) : cfg.vocab_size;
    int qkvg_dim = (local_q * 2 + local_kv * 2) * 128;
    int rot_dim = std::max({H, I_local, local_q * 128});

    ROQ_HIP_CHECK(hipMalloc(&d_tokens,     static_cast<size_t>(max_tok) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_pos,        sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_res,        static_cast<size_t>(max_tok) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,       static_cast<size_t>(max_tok) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_x_rot,      static_cast<size_t>(max_tok) * rot_dim * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_qkvg,       static_cast<size_t>(max_tok) * qkvg_dim * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_attn_out,   static_cast<size_t>(max_tok) * local_q * 128 * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_attn_split, static_cast<size_t>(4) * local_q * 64 * 130 * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_sub_out,    static_cast<size_t>(max_tok) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_gu,     static_cast<size_t>(max_tok) * 2 * I_local * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_act,    static_cast<size_t>(max_tok) * I_local * 4));

    logits_rows_max = std::min(max_tok, 64);
    ROQ_HIP_CHECK(hipMalloc(&d_logits,      static_cast<size_t>(logits_rows_max) * V_local * 4));
    const size_t lm_blk_cap = static_cast<size_t>(kMaxBatch) * std::max<size_t>(128, (V_local + 127) / 128);
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_vals, lm_blk_cap * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_idx,  lm_blk_cap * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_val,  kMaxBatch * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_idx,  kMaxBatch * sizeof(int32_t)));
    topk_sc.allocate(dev);

    size_t l_slots = static_cast<size_t>(cfg.num_hidden_layers) * kMaxBatch;
    ROQ_HIP_CHECK(hipMalloc(&d_b_k,   l_slots * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_v,   l_slots * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_ks,  l_slots * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_vs,  l_slots * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_pos, kMaxBatch * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_cap, l_slots * sizeof(int32_t)));
}

void MgScratchGPU::free_all(int dev) {
    free_ptr_on(dev, d_tokens);     free_ptr_on(dev, d_pos);
    free_ptr_on(dev, d_res);        free_ptr_on(dev, d_norm);
    free_ptr_on(dev, d_x_rot);      free_ptr_on(dev, d_qkvg);
    free_ptr_on(dev, d_attn_out);   free_ptr_on(dev, d_attn_split);
    free_ptr_on(dev, d_sub_out);    free_ptr_on(dev, d_mlp_gu);
    free_ptr_on(dev, d_mlp_act);    free_ptr_on(dev, d_logits);
    free_ptr_on(dev, d_lm_blk_vals); free_ptr_on(dev, d_lm_blk_idx);
    free_ptr_on(dev, d_argmax_val); free_ptr_on(dev, d_argmax_idx);
    topk_sc.free_all(dev);
    free_ptr_on(dev, d_b_k);        free_ptr_on(dev, d_b_v);
    free_ptr_on(dev, d_b_ks);       free_ptr_on(dev, d_b_vs);
    free_ptr_on(dev, d_b_pos);      free_ptr_on(dev, d_b_cap);
}

void MgRankState::free_all() {
    auto free_dm = [&](DeviceMatrix& m) {
        if (m.d_ptr) { (void)hipSetDevice(device_id); (void)hipFree(m.d_ptr); m.d_ptr = nullptr; }
    };
    scratch.free_all(device_id);
    for (auto& l : layers) {
        free_ptr_on(device_id, l.d_in_norm);
        free_ptr_on(device_id, l.d_post_attn_n);
        free_ptr_on(device_id, l.d_pre_ffn_n);
        free_ptr_on(device_id, l.d_post_ffn_n);
        free_dm(l.qkvg_fused); free_dm(l.wq); free_dm(l.wk); free_dm(l.wv); free_dm(l.wg); free_dm(l.wkv);
        free_dm(l.wo);
        free_dm(l.mlp_gate_up); free_dm(l.mlp_gate); free_dm(l.mlp_up);
        free_dm(l.mlp_down);
    }
    layers.clear();
    free_dm(tok_emb);
    free_ptr_on(device_id, d_final_norm);
    free_dm(lm_head);
    codebooks.free(device_id);
    if (stream) { (void)hipSetDevice(device_id); (void)hipStreamDestroy(stream); stream = nullptr; }
    vram_bytes = 0;
}

void MuseGlimmerSequenceState::allocate(const MuseGlimmerConfig& cfg, int tp, int max_ctx_tokens, KVCodec kvc, int prefill_chunk) {
    free_all();
    state_id = g_mg_state_id.fetch_add(1, std::memory_order_relaxed);
    tp_size = tp;
    num_layers = cfg.num_hidden_layers;
    sliding_window = cfg.sliding_window;
    local_kv = cfg.num_key_value_heads / tp;
    cur_pos = 0;
    max_ctx = max_ctx_tokens;
    kv_codec = (kvc == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;
    kv_capacity = std::min(max_ctx_tokens, std::max(16384, prefill_chunk * 2));
    int min_local = sliding_window + prefill_chunk;
    int pow2_local = 1;
    while (pow2_local < min_local && pow2_local < max_ctx_tokens) pow2_local <<= 1;
    int local_ring = std::min(max_ctx_tokens, pow2_local);

    for (int r = 0; r < tp_size; ++r) {
        ranks[r].kv.resize(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            bool loc = cfg.is_local_layer[l];
            int init_c = loc ? local_ring : kv_capacity;
            int max_c  = loc ? local_ring : max_ctx_tokens;
            ranks[r].kv[l].allocate(init_c, max_c, local_kv, loc, kv_codec, r);
        }
    }
}

void MuseGlimmerSequenceState::reset_state() {
    cur_pos = 0;
    for (int r = 0; r < tp_size; ++r) {
        for (auto& kv : ranks[r].kv) kv.clear(r);
    }
}

int MuseGlimmerSequenceState::best_reusable_prefix(int lcp, bool /*want_mtp*/) const {
    if (lcp <= 0 || cur_pos <= 0) return 0;
    int cand = std::min(lcp, cur_pos);
    int local_ring = 0;
    for (const auto& kv : ranks[0].kv) {
        if (kv.is_local) { local_ring = kv.capacity; break; }
    }
    if (local_ring > 0) {
        int oldest_needed = std::max(0, cand - sliding_window);
        if (cur_pos > oldest_needed + local_ring) return 0;
    }
    return cand;
}

bool MuseGlimmerSequenceState::truncate_to(int new_pos) {
    if (new_pos == cur_pos) return true;
    if (new_pos < 0 || new_pos > cur_pos) return false;
    int local_ring = 0;
    for (const auto& kv : ranks[0].kv) {
        if (kv.is_local) { local_ring = kv.capacity; break; }
    }
    if (local_ring > 0) {
        int oldest_needed = std::max(0, new_pos - sliding_window);
        if (cur_pos > oldest_needed + local_ring) return false;
    }
    cur_pos = new_pos;
    return true;
}

bool MuseGlimmerSequenceState::ensure_capacity(int needed_tokens) {
    if (needed_tokens <= kv_capacity) return false;
    bool grew = false;
    int new_cap = kv_capacity;
    for (int r = 0; r < tp_size; ++r) {
        for (auto& kv : ranks[r].kv) {
            if (!kv.is_local) {
                if (kv.ensure_capacity(needed_tokens, r)) {
                    grew = true;
                    new_cap = kv.capacity;
                }
            }
        }
    }
    if (grew) kv_capacity = new_cap;
    return grew;
}

void MuseGlimmerSequenceState::free_all() {
    for (int r = 0; r < tp_size; ++r) {
        for (auto& kv : ranks[r].kv) kv.free_all(r);
        ranks[r].kv.clear();
    }
}

void MuseGlimmerSequenceState::debug_populate_to_pos(int pos) {
    ensure_capacity(pos + 64);
    cur_pos = pos;
}

// ============================================================================
// Loader (Official BF16 Reference & ROQ Checkpoints, TP=1 or TP=2)
// ============================================================================
void MuseGlimmerEngine::load_bf16_reference(const std::string& model_dir, int tp_size,
                                            int max_ctx, int max_prefill_chunk) {
    free_all();
    tp_size_ = tp_size;
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = KVCodec::BF16;

    cfg_ = MuseGlimmerConfig::from_file((fs::path(model_dir) / "config.json").string());
    SafeTensorsDir st(model_dir);

    int H = cfg_.hidden_size;
    int I = cfg_.intermediate_size;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int I_local = I / tp_size_;
    int V_local = cfg_.vocab_size / tp_size_;

    printf("[MuseGlimmer] Loading Official BF16 reference (%dL dense 3:1 SWA-2048/NoPE, H=%d, I=%d, %dQ/%dKV, TP=%d)...\n",
           cfg_.num_hidden_layers, H, I, cfg_.num_attention_heads, cfg_.num_key_value_heads, tp_size_);

    auto host_cb = build_universal_codebooks();
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreate(&rs.stream));
        rs.codebooks.upload(host_cb, r);

        rs.tok_emb = load_bf16_rows_mg(st, "model.language_model.embed_tokens.weight", 0, cfg_.vocab_size, H, r, rs.vram_bytes);
        auto fn = st.read_as_fp32("model.language_model.norm.weight");
        rs.d_final_norm = upload_fp32_mg(fn.data(), H, r, rs.vram_bytes);
        rs.vocab_count = V_local;
        rs.vocab_start = r * V_local;
        rs.lm_head = load_bf16_rows_mg(st, "lm_head.weight", rs.vocab_start, V_local, H, r, rs.vram_bytes);

        rs.layers.resize(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& ly = rs.layers[l];
            ly.is_local = cfg_.is_local_layer[l];
            ly.rope_theta = cfg_.layer_rope_theta[l];
            std::string lp = "model.language_model.layers." + std::to_string(l);

            auto in_n = st.read_as_fp32(lp + ".input_layernorm.weight");
            auto pa_n = st.read_as_fp32(lp + ".post_attention_layernorm.weight");
            auto pf_n = st.read_as_fp32(lp + ".pre_feedforward_layernorm.weight");
            auto po_n = st.read_as_fp32(lp + ".post_feedforward_layernorm.weight");
            ly.d_in_norm     = upload_fp32_mg(in_n.data(), H, r, rs.vram_bytes);
            ly.d_post_attn_n = upload_fp32_mg(pa_n.data(), H, r, rs.vram_bytes);
            ly.d_pre_ffn_n   = upload_fp32_mg(pf_n.data(), H, r, rs.vram_bytes);
            ly.d_post_ffn_n  = upload_fp32_mg(po_n.data(), H, r, rs.vram_bytes);

            int q0 = r * local_q * 128, qn = local_q * 128;
            int kv0 = r * local_kv * 128, kvn = local_kv * 128;
            ly.qkvg_fused = load_bf16_fused_mg(st, {
                {lp + ".self_attn.q_proj.weight", q0, qn},
                {lp + ".self_attn.k_proj.weight", kv0, kvn},
                {lp + ".self_attn.v_proj.weight", kv0, kvn},
                {lp + ".self_attn.gate_proj.weight", q0, qn},
            }, H, r, rs.vram_bytes);
            ly.wo = load_bf16_cols_mg(st, lp + ".self_attn.o_proj.weight", H, cfg_.num_attention_heads * 128, q0, qn, r, rs.vram_bytes);

            int i0 = r * I_local;
            ly.mlp_gate_up = load_bf16_fused_mg(st, {
                {lp + ".mlp.gate_proj.weight", i0, I_local},
                {lp + ".mlp.up_proj.weight",   i0, I_local},
            }, H, r, rs.vram_bytes);
            ly.mlp_down = load_bf16_cols_mg(st, lp + ".mlp.down_proj.weight", H, I, i0, I_local, r, rs.vram_bytes);
        }

        rs.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
        printf("[MuseGlimmer] Rank %d loaded (%.2f GiB VRAM)\n", r, rs.vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    if (tp_size_ == 2) {
        comm_.init(static_cast<int>(static_cast<size_t>(max_prefill_chunk_) * H));
        runner_.start();
    }
    vision_.load_from_safetensors(st, 0, true);
    loaded_ = true;
}

void MuseGlimmerEngine::load_roq(const std::string& roq_path, int tp_size,
                                 KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    free_all();
    tp_size_ = tp_size;
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = (kv_codec == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;

    RoqReader rd(roq_path);
    cfg_ = MuseGlimmerConfig::from_json_string(rd.metadata_json());

    int H = cfg_.hidden_size;
    int I = cfg_.intermediate_size;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int I_local = I / tp_size_;

    double file_gb = static_cast<double>(fs::file_size(roq_path)) / 1e9;
    printf("[MuseGlimmer] Loading ROQ checkpoint %s (%.2f GB, TP=%d, max_ctx=%d)...\n",
           roq_path.c_str(), file_gb, tp_size_, max_ctx_);

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreate(&rs.stream));
        rs.codebooks.upload(rd.codebooks(), r);
        rs.codebooks.use_qt_v2 = (rd.header().flags & ROQ_FLAG_QT_V2) != 0;

        rs.tok_emb = load_roq_mat_mg(rd, "model.language_model.embed_tokens.weight", r, tp_size_, 0, r, rs.vram_bytes, false);
        rs.d_final_norm = load_roq_vec_mg(rd, "model.language_model.norm.weight", H, r, rs.vram_bytes);
        const int v_split = (tp_size_ == 2) ? ((cfg_.vocab_size / 2) & ~127) : cfg_.vocab_size;
        rs.vocab_start = (r == 0) ? 0 : v_split;
        rs.vocab_count = (r == 0) ? v_split : (cfg_.vocab_size - v_split);
        {
            const TensorEntry* te_lm = rd.find_tensor("lm_head.weight");
            if (!te_lm) throw std::runtime_error("MuseGlimmer .roq missing tensor: lm_head.weight");
            Codec lmc = static_cast<Codec>(te_lm->codec);
            uint32_t lm_out = (te_lm->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te_lm->hadamard_seed) : 0u;
            if (tp_size_ == 1) {
                rs.lm_head = upload_mat_mg(rd.tensor_ptr(*te_lm), te_lm->data_bytes, lmc, te_lm->hadamard_seed,
                                           cfg_.vocab_size, H, r, rs.vram_bytes, true, lm_out);
            } else {
                auto sl = slice_roq_rows(rd.tensor_ptr(*te_lm), cfg_.vocab_size, H, lmc, rs.vocab_start, rs.vocab_count);
                rs.lm_head = upload_mat_mg(sl.data(), sl.size(), lmc, te_lm->hadamard_seed,
                                           rs.vocab_count, H, r, rs.vram_bytes, true, lm_out);
            }
        }

        rs.layers.resize(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& ly = rs.layers[l];
            ly.is_local = cfg_.is_local_layer[l];
            ly.rope_theta = cfg_.layer_rope_theta[l];
            std::string lp = "model.language_model.layers." + std::to_string(l);

            ly.d_in_norm     = load_roq_vec_mg(rd, lp + ".input_layernorm.weight", H, r, rs.vram_bytes);
            ly.d_post_attn_n = load_roq_vec_mg(rd, lp + ".post_attention_layernorm.weight", H, r, rs.vram_bytes);
            ly.d_pre_ffn_n   = load_roq_vec_mg(rd, lp + ".pre_feedforward_layernorm.weight", H, r, rs.vram_bytes);
            ly.d_post_ffn_n  = load_roq_vec_mg(rd, lp + ".post_feedforward_layernorm.weight", H, r, rs.vram_bytes);

            int q0 = r * local_q * 128, qn = local_q * 128;
            int kv0 = r * local_kv * 128, kvn = local_kv * 128;
            const auto* te_q = rd.find_tensor(lp + ".self_attn.q_proj.weight");
            const auto* te_k = rd.find_tensor(lp + ".self_attn.k_proj.weight");
            const auto* te_v = rd.find_tensor(lp + ".self_attn.v_proj.weight");
            const auto* te_g = rd.find_tensor(lp + ".self_attn.gate_proj.weight");
            bool same_qkvg = te_q && te_k && te_v && te_g &&
                             te_q->codec == te_k->codec && te_q->codec == te_v->codec && te_q->codec == te_g->codec &&
                             te_q->hadamard_seed == te_k->hadamard_seed && te_q->hadamard_seed == te_v->hadamard_seed &&
                             te_q->hadamard_seed == te_g->hadamard_seed &&
                             ((te_q->flags & TENSOR_FLAG_FWHT_OUT) == (te_k->flags & TENSOR_FLAG_FWHT_OUT)) &&
                             ((te_q->flags & TENSOR_FLAG_FWHT_OUT) == (te_v->flags & TENSOR_FLAG_FWHT_OUT)) &&
                             ((te_q->flags & TENSOR_FLAG_FWHT_OUT) == (te_g->flags & TENSOR_FLAG_FWHT_OUT));
            if (same_qkvg) {
                ly.split_qkvg = false;
                ly.fused_kv_in_split = false;
                ly.qkvg_fused = load_roq_fused_mg(rd, {
                    {lp + ".self_attn.q_proj.weight", q0, qn},
                    {lp + ".self_attn.k_proj.weight", kv0, kvn},
                    {lp + ".self_attn.v_proj.weight", kv0, kvn},
                    {lp + ".self_attn.gate_proj.weight", q0, qn},
                }, H, r, rs.vram_bytes);
            } else {
                ly.split_qkvg = true;
                ly.wq = load_roq_mat_mg(rd, lp + ".self_attn.q_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true);
                bool same_kv = te_k && te_v && te_k->codec == te_v->codec &&
                               te_k->hadamard_seed == te_v->hadamard_seed &&
                               ((te_k->flags & TENSOR_FLAG_FWHT_OUT) == (te_v->flags & TENSOR_FLAG_FWHT_OUT));
                if (same_kv) {
                    ly.fused_kv_in_split = true;
                    ly.wkv = load_roq_fused_mg(rd, {
                        {lp + ".self_attn.k_proj.weight", kv0, kvn},
                        {lp + ".self_attn.v_proj.weight", kv0, kvn},
                    }, H, r, rs.vram_bytes);
                } else {
                    ly.fused_kv_in_split = false;
                    ly.wk = load_roq_mat_mg(rd, lp + ".self_attn.k_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true);
                    ly.wv = load_roq_mat_mg(rd, lp + ".self_attn.v_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true);
                }
                ly.wg = load_roq_mat_mg(rd, lp + ".self_attn.gate_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true);
            }
            ly.wo = load_roq_mat_mg(rd, lp + ".self_attn.o_proj.weight", r, tp_size_, 2, r, rs.vram_bytes, true);

            int i0 = r * I_local;
            const auto* te_mg = rd.find_tensor(lp + ".mlp.gate_proj.weight");
            const auto* te_mu = rd.find_tensor(lp + ".mlp.up_proj.weight");
            bool same_mlp = te_mg && te_mu && te_mg->codec == te_mu->codec &&
                            te_mg->hadamard_seed == te_mu->hadamard_seed &&
                            ((te_mg->flags & TENSOR_FLAG_FWHT_OUT) == (te_mu->flags & TENSOR_FLAG_FWHT_OUT));
            if (same_mlp) {
                ly.split_mlp_gu = false;
                ly.mlp_gate_up = load_roq_fused_mg(rd, {
                    {lp + ".mlp.gate_proj.weight", i0, I_local},
                    {lp + ".mlp.up_proj.weight",   i0, I_local},
                }, H, r, rs.vram_bytes);
            } else {
                ly.split_mlp_gu = true;
                ly.mlp_gate = load_roq_mat_mg(rd, lp + ".mlp.gate_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true);
                ly.mlp_up   = load_roq_mat_mg(rd, lp + ".mlp.up_proj.weight",   r, tp_size_, 1, r, rs.vram_bytes, true);
            }
            ly.mlp_down = load_roq_mat_mg(rd, lp + ".mlp.down_proj.weight", r, tp_size_, 2, r, rs.vram_bytes, true);
        }

        rs.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
        printf("[MuseGlimmer] Rank %d loaded (%.2f GiB VRAM)\n", r, rs.vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    if (tp_size_ == 2) {
        comm_.init(static_cast<int>(static_cast<size_t>(max_prefill_chunk_) * H));
        runner_.start();
    }
    vision_.load_from_roq(rd, 0);
    loaded_ = true;
}

bool MuseGlimmerEngine::attach_vision_from_dir(const std::string& model_dir) {
    if (vision_.is_loaded()) return true;
    if (!loaded_ || model_dir.empty()) return false;
    try {
        SafeTensorsDir st(model_dir);
        return vision_.load_from_safetensors(st, 0, true);
    } catch (...) {
        return false;
    }
}

void MuseGlimmerEngine::free_all() {
    if (!loaded_) return;
    destroy_decode_graphs();
    vision_.free_all();
    if (tp_size_ == 2) {
        runner_.stop();
        comm_.destroy();
    }
    for (int r = 0; r < tp_size_; ++r) ranks_[r].free_all();
    loaded_ = false;
}

ModelMetadata MuseGlimmerEngine::metadata() const {
    ModelMetadata m;
    m.arch = ModelArch::MUSE_GLIMMER;
    m.arch_name = "muse_glimmer";
    m.model_name = cfg_.model_name;
    m.vocab_size = cfg_.vocab_size;
    m.hidden_size = cfg_.hidden_size;
    m.num_layers = cfg_.num_hidden_layers;
    m.max_position_embeddings = cfg_.max_position_embeddings;
    m.num_attention_heads = cfg_.num_attention_heads;
    m.num_kv_heads = cfg_.num_key_value_heads;
    m.head_dim = cfg_.head_dim;
    m.eos_token_id = cfg_.eos_token_id;
    m.im_end_token_id = cfg_.eot_token_id;
    m.has_mtp = false;
    m.has_vision = vision_.is_loaded();
    return m;
}

double MuseGlimmerEngine::vram_used_gb() const {
    size_t tot = vision_.vram_bytes();
    for (int r = 0; r < tp_size_; ++r) tot += ranks_[r].vram_bytes;
    return static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0);
}

double MuseGlimmerEngine::estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const {
    size_t elem_b = (kvc == KVCodec::BF16) ? 2 : 1;
    size_t sc_b = (kvc == KVCodec::BF16) ? 0 : 2;
    size_t per_tok_head = 2 * (128 * elem_b + sc_b); // K + V
    size_t local_bytes = static_cast<size_t>(cfg_.num_local_layers) * cfg_.sliding_window * cfg_.num_key_value_heads * per_tok_head;
    size_t global_bytes = static_cast<size_t>(cfg_.num_global_layers) * target_ctx * cfg_.num_key_value_heads * per_tok_head;
    return static_cast<double>(local_bytes + global_bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::unique_ptr<ISequenceState> MuseGlimmerEngine::create_sequence_state(int max_ctx, KVCodec kvc) {
    int cap = (max_ctx > 0) ? max_ctx : max_ctx_;
    auto st = std::make_unique<MuseGlimmerSequenceState>();
    st->allocate(cfg_, tp_size_, cap, kvc, max_prefill_chunk_);
    return st;
}

// ============================================================================
// Executor (Prefill + Static HIP Graph Decode + Continuous Batching B=1..64)
// ============================================================================
void MuseGlimmerEngine::run_linear(int r, const float* d_x, const DeviceMatrix& W, float* d_y, int T, bool accumulate) {
    auto& rs = ranks_[r];
    hipStream_t st = rs.stream;
    if (W.codec == Codec::BF16) {
        launch_bf16_linear(d_x, reinterpret_cast<const uint16_t*>(W.d_ptr), d_y, T, W.rows, W.cols, st, accumulate);
        return;
    }
    if (is_ft_codec(W.codec)) {
        launch_roq_ft_linear(d_x, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, st,
                             accumulate, W.hadamard_seed, W.out_fwht_seed, false, 0.0f);
        return;
    }
    if (T <= 6) {
        const float* x_in = d_x;
        uint32_t seed_pass = W.hadamard_seed;
        bool supports_inline =
            (W.is_soa && (W.cols & 127) == 0 && (T == 1 || (T >= 2 && T <= 5)) &&
             (W.codec == Codec::ROQ_L4_NF4 || W.codec == Codec::ROQ_L4_INT || W.codec == Codec::ROQ_FP8M)) ||
            (T == 1 && (W.cols & 127) == 0 && (W.codec == Codec::ROQ_L3 || W.codec == Codec::ROQ_L2));
        bool need_prerot = (W.hadamard_seed != 0) && !supports_inline;
        if (need_prerot) {
            launch_fwht128_rademacher(d_x, rs.scratch.d_x_rot, T, W.cols, W.hadamard_seed, false, st);
            x_in = rs.scratch.d_x_rot;
            seed_pass = 0;
        }
        launch_roq_gemv(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks, st,
                        accumulate, seed_pass, 0.0f, W.is_soa, W.out_fwht_seed);
        return;
    }
    const float* x_in = d_x;
    if (W.hadamard_seed != 0 && W.codec != Codec::ROQ_MXFP4) {
        launch_fwht128_rademacher(d_x, rs.scratch.d_x_rot, T, W.cols, W.hadamard_seed, false, st);
        x_in = rs.scratch.d_x_rot;
    }
    launch_roq_gemm_wmma(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks, st,
                         accumulate, W.is_soa, false, 0.0f, W.out_fwht_seed);
}

void MuseGlimmerEngine::run_qkvg(int r, const float* d_x, const MgLayerWeightsGPU& ly, float* d_qkvg, int T) {
    if (!ly.split_qkvg) {
        run_linear(r, d_x, ly.qkvg_fused, d_qkvg, T, false);
        return;
    }
    const int qn = ly.wq.rows;
    const int kvn = ly.fused_kv_in_split ? (ly.wkv.rows / 2) : ly.wk.rows;
    const int stride = 2 * qn + 2 * kvn;

    // Fast ROQ-FT unified path for BOTH T==1 decode AND T>1 prefill:
    //   1x A8 activation quantize + direct strided writes into d_qkvg (ZERO strided copy kernels!)
    if (ly.fused_kv_in_split &&
        is_ft_codec(ly.wq.codec) && is_ft_codec(ly.wkv.codec) && is_ft_codec(ly.wg.codec) &&
        ly.wq.hadamard_seed == ly.wkv.hadamard_seed && ly.wq.hadamard_seed == ly.wg.hadamard_seed) {
        if (T == 1) {
            launch_roq_ft_qkvg_fused_m1(d_x, ly.wq.cols, ly.wq.hadamard_seed,
                                        ly.wq.d_ptr, qn, ly.wq.codec, ly.wq.out_fwht_seed,
                                        ly.wkv.d_ptr, 2 * kvn, ly.wkv.codec, ly.wkv.out_fwht_seed,
                                        ly.wg.d_ptr, qn, ly.wg.codec, ly.wg.out_fwht_seed,
                                        d_qkvg, ranks_[r].stream);
            return;
        }
        const void* ws[3] = {ly.wq.d_ptr, ly.wkv.d_ptr, ly.wg.d_ptr};
        float* ys[3]      = {d_qkvg, d_qkvg + qn, d_qkvg + qn + 2 * kvn};
        const int ns[3]   = {qn, 2 * kvn, qn};
        const Codec cs[3] = {ly.wq.codec, ly.wkv.codec, ly.wg.codec};
        const uint32_t os[3] = {ly.wq.out_fwht_seed, ly.wkv.out_fwht_seed, ly.wg.out_fwht_seed};
        launch_roq_ft_linear_reuse(d_x, T, ly.wq.cols, ly.wq.hadamard_seed, 3, ws, ys, ns, cs, os, ranks_[r].stream, stride);
        return;
    }
    if (!ly.fused_kv_in_split &&
        is_ft_codec(ly.wq.codec) && is_ft_codec(ly.wk.codec) &&
        is_ft_codec(ly.wv.codec) && is_ft_codec(ly.wg.codec) &&
        ly.wq.hadamard_seed == ly.wk.hadamard_seed &&
        ly.wq.hadamard_seed == ly.wv.hadamard_seed &&
        ly.wq.hadamard_seed == ly.wg.hadamard_seed) {
        const void* ws[4] = {ly.wq.d_ptr, ly.wk.d_ptr, ly.wv.d_ptr, ly.wg.d_ptr};
        float* ys[4]      = {d_qkvg, d_qkvg + qn, d_qkvg + qn + kvn, d_qkvg + qn + 2 * kvn};
        const int ns[4]   = {qn, kvn, kvn, qn};
        const Codec cs[4] = {ly.wq.codec, ly.wk.codec, ly.wv.codec, ly.wg.codec};
        const uint32_t os[4] = {ly.wq.out_fwht_seed, ly.wk.out_fwht_seed, ly.wv.out_fwht_seed, ly.wg.out_fwht_seed};
        launch_roq_ft_linear_reuse(d_x, T, ly.wq.cols, ly.wq.hadamard_seed, 4, ws, ys, ns, cs, os, ranks_[r].stream, stride);
        return;
    }

    if (T == 1) {
        run_linear(r, d_x, ly.wq, d_qkvg, 1, false);
        if (ly.fused_kv_in_split) {
            run_linear(r, d_x, ly.wkv, d_qkvg + qn, 1, false);
        } else {
            run_linear(r, d_x, ly.wk, d_qkvg + qn, 1, false);
            run_linear(r, d_x, ly.wv, d_qkvg + qn + kvn, 1, false);
        }
        run_linear(r, d_x, ly.wg, d_qkvg + qn + 2 * kvn, 1, false);
        return;
    }
    auto& rs = ranks_[r];
    float* tmp = rs.scratch.d_mlp_act; // [T, I_local], I_local >= qn
    run_linear(r, d_x, ly.wq, tmp, T, false);
    launch_mg_copy_rows_strided(tmp, d_qkvg, T, qn,  stride, 0, rs.stream);
    if (ly.fused_kv_in_split) {
        run_linear(r, d_x, ly.wkv, tmp, T, false);
        launch_mg_copy_rows_strided(tmp, d_qkvg, T, 2 * kvn, stride, qn, rs.stream);
    } else {
        run_linear(r, d_x, ly.wk, tmp, T, false);
        launch_mg_copy_rows_strided(tmp, d_qkvg, T, kvn, stride, qn, rs.stream);
        run_linear(r, d_x, ly.wv, tmp, T, false);
        launch_mg_copy_rows_strided(tmp, d_qkvg, T, kvn, stride, qn + kvn, rs.stream);
    }
    run_linear(r, d_x, ly.wg, tmp, T, false);
    launch_mg_copy_rows_strided(tmp, d_qkvg, T, qn,  stride, qn + 2 * kvn, rs.stream);
}

void MuseGlimmerEngine::run_mlp_gu(int r, const float* d_x, const MgLayerWeightsGPU& ly, float* d_mlp_gu, int T) {
    if (!ly.split_mlp_gu) {
        run_linear(r, d_x, ly.mlp_gate_up, d_mlp_gu, T, false);
        return;
    }
    const int in = ly.mlp_gate.rows;
    if (is_ft_codec(ly.mlp_gate.codec) && is_ft_codec(ly.mlp_up.codec) &&
        ly.mlp_gate.hadamard_seed == ly.mlp_up.hadamard_seed) {
        const void* ws[2]    = {ly.mlp_gate.d_ptr, ly.mlp_up.d_ptr};
        float* ys[2]         = {d_mlp_gu, d_mlp_gu + in};
        const int ns[2]      = {in, in};
        const Codec cs[2]    = {ly.mlp_gate.codec, ly.mlp_up.codec};
        const uint32_t os[2] = {ly.mlp_gate.out_fwht_seed, ly.mlp_up.out_fwht_seed};
        launch_roq_ft_linear_reuse(d_x, T, ly.mlp_gate.cols, ly.mlp_gate.hadamard_seed,
                                   2, ws, ys, ns, cs, os, ranks_[r].stream, 2 * in);
        return;
    }
    if (T == 1) {
        run_linear(r, d_x, ly.mlp_gate, d_mlp_gu, 1, false);
        run_linear(r, d_x, ly.mlp_up,   d_mlp_gu + in, 1, false);
        return;
    }
    auto& rs = ranks_[r];
    float* tmp = rs.scratch.d_mlp_act; // [T, I_local]
    run_linear(r, d_x, ly.mlp_gate, tmp, T, false);
    launch_mg_copy_rows_strided(tmp, d_mlp_gu, T, in, 2 * in, 0,  rs.stream);
    run_linear(r, d_x, ly.mlp_up, tmp, T, false);
    launch_mg_copy_rows_strided(tmp, d_mlp_gu, T, in, 2 * in, in, rs.stream);
}

void MuseGlimmerEngine::destroy_decode_graphs() {
    for (int r = 0; r < 2; ++r) {
        if (decode_graph_exec_[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(decode_graph_exec_[r]);
            decode_graph_exec_[r] = nullptr;
        }
        if (decode_sample_graph_exec_[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(decode_sample_graph_exec_[r]);
            decode_sample_graph_exec_[r] = nullptr;
        }
    }
    decode_graph_state_id_ = 0;
    decode_graph_kv_cap_ = 0;
    decode_sample_graph_state_id_ = 0;
    decode_sample_graph_kv_cap_ = 0;
}

void MuseGlimmerEngine::launch_decode_body_rank(int r, MuseGlimmerSequenceState& st,
                                                int pos_static, const int32_t* d_pos_ptr,
                                                bool topk_mode) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    hipStream_t stream = rs.stream;
    int H = cfg_.hidden_size;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int I_local = cfg_.intermediate_size / tp_size_;

    launch_mg_embed_norm(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                         sc.d_res, 1, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
    launch_mg_centered_rmsnorm(sc.d_res, rs.layers[0].d_in_norm, sc.d_norm, 1, H, cfg_.rms_norm_eps, stream);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& ly = rs.layers[l];
        auto& kv = st.ranks[r].kv[l];

        run_qkvg(r, sc.d_norm, ly, sc.d_qkvg, 1);
        launch_mg_qkv_prep_and_kv_write(sc.d_qkvg, kv, 1, pos_static, d_pos_ptr,
                                        local_q, local_kv, cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
        launch_mg_gqa_attn_gate(sc.d_qkvg, kv, sc.d_attn_out, sc.d_attn_split,
                                1, pos_static, d_pos_ptr, local_q, local_kv,
                                ly.is_local ? cfg_.sliding_window : 0, stream);
        run_linear(r, sc.d_attn_out, ly.wo, sc.d_sub_out, 1, false);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                    ly.d_post_attn_n, cfg_.post_norm_eps,
                                                    ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                    sc.d_norm, H, stream);
        } else {
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_attn_n, cfg_.post_norm_eps,
                                           ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                           sc.d_norm, 1, H, stream);
        }

        run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, 1);
        launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, 1, I_local, stream);
        run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, 1, false);
        bool has_next = (l + 1 < cfg_.num_hidden_layers);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                    ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                    has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                    has_next ? sc.d_norm : nullptr, H, stream);
        } else {
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_ffn_n, cfg_.post_norm_eps,
                                           has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                           has_next ? sc.d_norm : nullptr, 1, H, stream);
        }
    }

    launch_mg_std_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, 1, H, cfg_.rms_norm_eps, stream);
    if (topk_mode) {
        run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, 1, false);
        launch_mg_logit_softcap(sc.d_logits, 1, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
        launch_roq_logits_topk_sumexp(sc.d_logits, 1, rs.vocab_count, 1.0f, sc.topk_sc.d_inv_temp,
                                      sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                      sc.topk_sc.d_blk_max, sc.topk_sc.d_blk_sum,
                                      sc.topk_sc.d_out_vals, sc.topk_sc.d_out_idx,
                                      sc.topk_sc.d_out_max, sc.topk_sc.d_out_sum, stream);
    } else if (is_ft_codec(rs.lm_head.codec)) {
        launch_roq_ft_lm_head_argmax(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                     rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                     1, rs.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, stream);
    } else if (rs.lm_head.is_soa && H <= 8192 &&
        (rs.lm_head.codec == Codec::ROQ_L4_NF4 || rs.lm_head.codec == Codec::ROQ_L4_INT || rs.lm_head.codec == Codec::ROQ_FP8M)) {
        // Strictly monotonic softcap preserves argmax bit-exactly -> 1 fused launch, ZERO 404 KB logit writes!
        launch_roq_lm_head_argmax_batched(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                          rs.lm_head.hadamard_seed, 1, rs.vocab_count, H,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          sc.d_argmax_val, sc.d_argmax_idx, stream);
    } else {
        run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, 1, false);
        launch_mg_logit_softcap(sc.d_logits, 1, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
        launch_mg_argmax(sc.d_logits, 1, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
    }
}

void MuseGlimmerEngine::capture_decode_graphs(MuseGlimmerSequenceState& st) {
    for (int r = 0; r < 2; ++r) {
        if (decode_graph_exec_[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(decode_graph_exec_[r]);
            decode_graph_exec_[r] = nullptr;
        }
    }
    auto cap_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        launch_decode_body_rank(r, st, 0, ranks_[r].scratch.d_pos, false);
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamEndCapture(s, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&decode_graph_exec_[r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) {
        runner_.run_both([&](int r) { cap_rank(r); });
    } else {
        cap_rank(0);
    }
    decode_graph_state_id_ = st.state_id;
    decode_graph_kv_cap_ = st.kv_capacity;
}

void MuseGlimmerEngine::capture_decode_sample_graphs(MuseGlimmerSequenceState& st) {
    for (int r = 0; r < 2; ++r) {
        if (decode_sample_graph_exec_[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(decode_sample_graph_exec_[r]);
            decode_sample_graph_exec_[r] = nullptr;
        }
    }
    auto cap_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        launch_decode_body_rank(r, st, 0, ranks_[r].scratch.d_pos, true);
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamEndCapture(s, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&decode_sample_graph_exec_[r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) {
        runner_.run_both([&](int r) { cap_rank(r); });
    } else {
        cap_rank(0);
    }
    decode_sample_graph_state_id_ = st.state_id;
    decode_sample_graph_kv_cap_ = st.kv_capacity;
}

int32_t MuseGlimmerEngine::decode_step_sample(int32_t token_id, MuseGlimmerSequenceState& st,
                                              float temperature, float top_p, std::mt19937& rng) {
    int pos_start = st.cur_pos;
    if (st.ensure_capacity(pos_start + 1)) destroy_decode_graphs();
    if (decode_sample_graph_exec_[0] == nullptr ||
        decode_sample_graph_state_id_ != st.state_id ||
        decode_sample_graph_kv_cap_ != st.kv_capacity) {
        capture_decode_sample_graphs(st);
    }
    float inv_temp = 1.0f / std::max(temperature, 1e-5f);
    float shard_vals[2][64]{};
    int32_t shard_idx[2][64]{};
    float shard_max[2] = {-1e30f, -1e30f};
    float shard_sum[2] = {0.0f, 0.0f};
    auto step_r = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &token_id, 4, hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos_start, 4, hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &inv_temp, 4, hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipGraphLaunch(decode_sample_graph_exec_[r], s));
        ROQ_HIP_CHECK(hipMemcpyAsync(shard_vals[r], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(shard_idx[r],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(&shard_max[r], sc.topk_sc.d_out_max,  sizeof(float), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(&shard_sum[r], sc.topk_sc.d_out_sum,  sizeof(float), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };
    if (tp_size_ == 2) runner_.run_both(step_r);
    else step_r(0);

    st.cur_pos += 1;
    int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
    TopKDist dist;
    build_topk_dist_from_shards(tp_size_, vstarts, shard_max, shard_sum, shard_vals, shard_idx,
                                temperature, top_p, dist, 64);
    return sample_from_topk_dist(dist, rng);
}

void MuseGlimmerEngine::forward_chunk(const std::vector<int32_t>& tokens, MuseGlimmerSequenceState& st,
                                      std::vector<float>* out_logits, bool return_all_logits,
                                      int32_t* out_greedy_tok) {
    int T = static_cast<int>(tokens.size());
    int pos_start = st.cur_pos;
    if (st.ensure_capacity(pos_start + T)) destroy_decode_graphs();

    int H = cfg_.hidden_size;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int I_local = cfg_.intermediate_size / tp_size_;

    // Fast Static HIP Graph path for T == 1 greedy decode across ALL contexts up to 1M (dynamic Split-K inside graph!)
    if (T == 1 && out_greedy_tok != nullptr && out_logits == nullptr && mm_vis_count_ == 0) {
        if (decode_graph_exec_[0] == nullptr || decode_graph_state_id_ != st.state_id || decode_graph_kv_cap_ != st.kv_capacity) {
            capture_decode_graphs(st);
        }
        int32_t tok = tokens[0];
        float h_val[2] = {-1e30f, -1e30f};
        int32_t h_idx[2] = {0, 0};
        auto step_r = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& sc = ranks_[r].scratch;
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &tok, 4, hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos_start, 4, hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipGraphLaunch(decode_graph_exec_[r], s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_val[r], sc.d_argmax_val, 4, hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_idx[r], sc.d_argmax_idx, 4, hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        };
        if (tp_size_ == 2) runner_.run_both(step_r);
        else step_r(0);

        int best_r = (tp_size_ == 2 && h_val[1] > h_val[0]) ? 1 : 0;
        *out_greedy_tok = ranks_[best_r].vocab_start + h_idx[best_r];
        st.cur_pos += 1;
        return;
    }

    // General Prefill / Long-Ctx Split-K / Logit-Returning Path
    int out_rows = return_all_logits ? T : 1;
    if (out_logits) out_logits->resize(static_cast<size_t>(out_rows) * cfg_.vocab_size);
    float h_val[2] = {-1e30f, -1e30f};
    int32_t h_idx[2] = {0, 0};

    auto run_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        hipStream_t stream = rs.stream;

        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * 4, hipMemcpyHostToDevice, stream));
        launch_mg_embed_norm(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                             sc.d_res, T, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
        if (mm_vis_count_ > 0 && mm_vis_embeds_[r] && mm_vis_tok_idx_[r]) {
            launch_mm_scatter_embeds(sc.d_res, mm_vis_embeds_[r], mm_vis_tok_idx_[r],
                                     mm_vis_count_, H, 1, stream);
        }
        launch_mg_centered_rmsnorm(sc.d_res, rs.layers[0].d_in_norm, sc.d_norm, T, H, cfg_.rms_norm_eps, stream);

        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& ly = rs.layers[l];
            auto& kv = st.ranks[r].kv[l];

            run_qkvg(r, sc.d_norm, ly, sc.d_qkvg, T);
            launch_mg_qkv_prep_and_kv_write(sc.d_qkvg, kv, T, pos_start, nullptr,
                                            local_q, local_kv, cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
            launch_mg_gqa_attn_gate(sc.d_qkvg, kv, sc.d_attn_out, sc.d_attn_split,
                                    T, pos_start, nullptr, local_q, local_kv,
                                    ly.is_local ? cfg_.sliding_window : 0, stream);
            run_linear(r, sc.d_attn_out, ly.wo, sc.d_sub_out, T, false);
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_sub_out, static_cast<int>(static_cast<size_t>(T) * H), stream);
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_attn_n, cfg_.post_norm_eps,
                                           ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                           sc.d_norm, T, H, stream);

            run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, T);
            launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, T, I_local, stream);
            run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, T, false);
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_sub_out, static_cast<int>(static_cast<size_t>(T) * H), stream);
            bool has_next = (l + 1 < cfg_.num_hidden_layers);
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_ffn_n, cfg_.post_norm_eps,
                                           has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                           has_next ? sc.d_norm : nullptr, T, H, stream);
        }

        launch_mg_std_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, T, H, cfg_.rms_norm_eps, stream);

        if (out_logits) {
            if (!return_all_logits) {
                const float* last_h = sc.d_norm + static_cast<size_t>(T - 1) * H;
                run_linear(r, last_h, rs.lm_head, sc.d_logits, 1, false);
                launch_mg_logit_softcap(sc.d_logits, 1, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
                ROQ_HIP_CHECK(hipMemcpyAsync(out_logits->data() + rs.vocab_start, sc.d_logits,
                                             static_cast<size_t>(rs.vocab_count) * 4, hipMemcpyDeviceToHost, stream));
            } else {
                for (int t0 = 0; t0 < T; t0 += sc.logits_rows_max) {
                    int tc = std::min(sc.logits_rows_max, T - t0);
                    run_linear(r, sc.d_norm + static_cast<size_t>(t0) * H, rs.lm_head, sc.d_logits, tc, false);
                    launch_mg_logit_softcap(sc.d_logits, tc, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
                    std::vector<float> tmp(static_cast<size_t>(tc) * rs.vocab_count);
                    ROQ_HIP_CHECK(hipMemcpyAsync(tmp.data(), sc.d_logits, tmp.size() * 4, hipMemcpyDeviceToHost, stream));
                    ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                    for (int ti = 0; ti < tc; ++ti) {
                        std::memcpy(out_logits->data() + static_cast<size_t>(t0 + ti) * cfg_.vocab_size + rs.vocab_start,
                                    tmp.data() + static_cast<size_t>(ti) * rs.vocab_count,
                                    static_cast<size_t>(rs.vocab_count) * 4);
                    }
                }
            }
        } else if (out_greedy_tok) {
            const float* last_h = sc.d_norm + static_cast<size_t>(T - 1) * H;
            run_linear(r, last_h, rs.lm_head, sc.d_logits, 1, false);
            launch_mg_logit_softcap(sc.d_logits, 1, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
            launch_mg_argmax(sc.d_logits, 1, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_val[r], sc.d_argmax_val, 4, hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_idx[r], sc.d_argmax_idx, 4, hipMemcpyDeviceToHost, stream));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    };

    if (tp_size_ == 2) runner_.run_both(run_rank);
    else run_rank(0);

    if (out_greedy_tok) {
        int best_r = (tp_size_ == 2 && h_val[1] > h_val[0]) ? 1 : 0;
        *out_greedy_tok = ranks_[best_r].vocab_start + h_idx[best_r];
    }
    st.cur_pos += T;
}

void MuseGlimmerEngine::forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                                std::vector<float>& out_logits, bool return_all_logits) {
    auto& st = dynamic_cast<MuseGlimmerSequenceState&>(state);
    int n = static_cast<int>(tokens.size());
    if (n == 0) return;
    auto run_chunk_mm = [&](int off, int c, std::vector<float>* ol, bool all_l) {
        std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + c);
        float*   d_mm_emb[2] = {nullptr, nullptr};
        int32_t* d_mm_idx[2] = {nullptr, nullptr};
        if (mm_prompt_pos_ && mm_prompt_embeds_ && !mm_prompt_pos_->empty()) {
            const int H = cfg_.hidden_size;
            std::vector<int32_t> chunk_idx;
            std::vector<float>   chunk_emb;
            for (size_t vi = 0; vi < mm_prompt_pos_->size(); ++vi) {
                int gp = (*mm_prompt_pos_)[vi];
                if (gp >= off && gp < off + c) {
                    chunk_idx.push_back(gp - off);
                    const float* src = mm_prompt_embeds_->data() + vi * static_cast<size_t>(H);
                    chunk_emb.insert(chunk_emb.end(), src, src + H);
                }
            }
            if (!chunk_idx.empty()) {
                mm_vis_count_ = static_cast<int>(chunk_idx.size());
                for (int r = 0; r < tp_size_; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipMalloc(&d_mm_emb[r], chunk_emb.size() * sizeof(float)));
                    ROQ_HIP_CHECK(hipMalloc(&d_mm_idx[r], chunk_idx.size() * sizeof(int32_t)));
                    ROQ_HIP_CHECK(hipMemcpyAsync(d_mm_emb[r], chunk_emb.data(),
                                                 chunk_emb.size() * sizeof(float), hipMemcpyHostToDevice, ranks_[r].stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(d_mm_idx[r], chunk_idx.data(),
                                                 chunk_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice, ranks_[r].stream));
                    mm_vis_embeds_[r] = d_mm_emb[r];
                    mm_vis_tok_idx_[r] = d_mm_idx[r];
                }
            }
        }
        forward_chunk(chunk, st, ol, all_l, nullptr);
        if (mm_vis_count_ > 0) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (d_mm_emb[r]) (void)hipFree(d_mm_emb[r]);
                if (d_mm_idx[r]) (void)hipFree(d_mm_idx[r]);
                mm_vis_embeds_[r] = nullptr;
                mm_vis_tok_idx_[r] = nullptr;
            }
            mm_vis_count_ = 0;
        }
    };
    if (!return_all_logits) {
        for (int off = 0; off < n; off += max_prefill_chunk_) {
            int c = std::min(max_prefill_chunk_, n - off);
            bool is_last = (off + c == n);
            run_chunk_mm(off, c, is_last ? &out_logits : nullptr, false);
        }
        return;
    }
    out_logits.resize(static_cast<size_t>(n) * cfg_.vocab_size);
    for (int off = 0; off < n; off += max_prefill_chunk_) {
        int c = std::min(max_prefill_chunk_, n - off);
        std::vector<float> sub;
        run_chunk_mm(off, c, &sub, true);
        std::memcpy(out_logits.data() + static_cast<size_t>(off) * cfg_.vocab_size, sub.data(), sub.size() * 4);
    }
}

int32_t MuseGlimmerEngine::decode_step_greedy(int32_t token_id, ISequenceState& state) {
    auto& st = dynamic_cast<MuseGlimmerSequenceState&>(state);
    int32_t nxt = 0;
    forward_chunk({token_id}, st, nullptr, false, &nxt);
    return nxt;
}

void MuseGlimmerEngine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                            std::vector<ISequenceState*>& states,
                                            std::vector<int32_t>& out_next_tokens) {
    int B = static_cast<int>(tokens.size());
    out_next_tokens.resize(B);
    if (B == 0) return;
    if (B == 1) {
        out_next_tokens[0] = decode_step_greedy(tokens[0], *states[0]);
        return;
    }

    int L = cfg_.num_hidden_layers;
    int H = cfg_.hidden_size;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int I_local = cfg_.intermediate_size / tp_size_;

    std::vector<MuseGlimmerSequenceState*> msts(B);
    std::vector<int32_t> h_pos(B);
    for (int b = 0; b < B; ++b) {
        msts[b] = dynamic_cast<MuseGlimmerSequenceState*>(states[b]);
        msts[b]->ensure_capacity(msts[b]->cur_pos + 1);
        h_pos[b] = msts[b]->cur_pos;
    }
    KVCodec kvc = msts[0]->kv_codec;

    std::vector<float> h_val[2];
    std::vector<int32_t> h_idx[2];
    for (int r = 0; r < tp_size_; ++r) { h_val[r].resize(B); h_idx[r].resize(B); }

    auto run_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        hipStream_t stream = rs.stream;

        std::vector<uint8_t*> bk(L * B), bv(L * B);
        std::vector<__half*> bks(L * B), bvs(L * B);
        std::vector<int32_t> bcap(L * B);
        for (int l = 0; l < L; ++l) {
            for (int b = 0; b < B; ++b) {
                const auto& kv = msts[b]->ranks[r].kv[l];
                bk[l * B + b] = kv.d_k_data;
                bv[l * B + b] = kv.d_v_data;
                bks[l * B + b] = kv.d_k_scale;
                bvs[l * B + b] = kv.d_v_scale;
                bcap[l * B + b] = kv.capacity;
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), B * 4, hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_pos, h_pos.data(), B * 4, hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_k,   bk.data(),   bk.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_v,   bv.data(),   bv.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ks,  bks.data(),  bks.size() * sizeof(__half*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_vs,  bvs.data(),  bvs.size() * sizeof(__half*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_cap, bcap.data(), bcap.size() * 4, hipMemcpyHostToDevice, stream));

        launch_mg_embed_norm(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                             sc.d_res, B, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
        launch_mg_centered_rmsnorm(sc.d_res, rs.layers[0].d_in_norm, sc.d_norm, B, H, cfg_.rms_norm_eps, stream);

        for (int l = 0; l < L; ++l) {
            const auto& ly = rs.layers[l];
            run_qkvg(r, sc.d_norm, ly, sc.d_qkvg, B);
            launch_mg_qkv_prep_kv_write_batch(sc.d_qkvg,
                                              sc.d_b_k + l * B, sc.d_b_v + l * B,
                                              sc.d_b_ks + l * B, sc.d_b_vs + l * B,
                                              sc.d_b_pos, sc.d_b_cap + l * B,
                                              kvc, ly.is_local, B, local_q, local_kv,
                                              cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
            launch_mg_gqa_attn_gate_batch(sc.d_qkvg,
                                          sc.d_b_k + l * B, sc.d_b_v + l * B,
                                          sc.d_b_ks + l * B, sc.d_b_vs + l * B,
                                          sc.d_b_pos, sc.d_b_cap + l * B,
                                          kvc, ly.is_local, ly.is_local ? cfg_.sliding_window : 0,
                                          sc.d_attn_out, B, local_q, local_kv, stream);
            run_linear(r, sc.d_attn_out, ly.wo, sc.d_sub_out, B, false);
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_sub_out, static_cast<int>(static_cast<size_t>(B) * H), stream);
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_attn_n, cfg_.post_norm_eps,
                                           ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                           sc.d_norm, B, H, stream);

            run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, B);
            launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, B, I_local, stream);
            run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, B, false);
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_sub_out, static_cast<int>(static_cast<size_t>(B) * H), stream);
            bool has_next = (l + 1 < L);
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_ffn_n, cfg_.post_norm_eps,
                                           has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                           has_next ? sc.d_norm : nullptr, B, H, stream);
        }

        launch_mg_std_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, B, H, cfg_.rms_norm_eps, stream);
        if (B <= 5 && is_ft_codec(rs.lm_head.codec)) {
            launch_roq_ft_lm_head_argmax(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                         rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                         B, rs.vocab_count, H,
                                         sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else if (B <= 5 && rs.lm_head.is_soa && H <= 8192 &&
            (rs.lm_head.codec == Codec::ROQ_L4_NF4 || rs.lm_head.codec == Codec::ROQ_L4_INT || rs.lm_head.codec == Codec::ROQ_FP8M)) {
            launch_roq_lm_head_argmax_batched(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                              rs.lm_head.hadamard_seed, B, rs.vocab_count, H,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else {
            run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, B, false);
            launch_mg_logit_softcap(sc.d_logits, B, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
            launch_mg_argmax(sc.d_logits, B, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(h_val[r].data(), sc.d_argmax_val, B * 4, hipMemcpyDeviceToHost, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(h_idx[r].data(), sc.d_argmax_idx, B * 4, hipMemcpyDeviceToHost, stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    };

    if (tp_size_ == 2) runner_.run_both(run_rank);
    else run_rank(0);

    for (int b = 0; b < B; ++b) {
        int best_r = (tp_size_ == 2 && h_val[1][b] > h_val[0][b]) ? 1 : 0;
        out_next_tokens[b] = ranks_[best_r].vocab_start + h_idx[best_r][b];
        msts[b]->cur_pos += 1;
    }
}

std::vector<int32_t> MuseGlimmerEngine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                            ISequenceState& state_base,
                                                            int cached_prefix_len,
                                                            int max_new_tokens,
                                                            float temperature, float top_p,
                                                            bool /*use_mtp*/, int /*mtp_steps*/,
                                                            std::function<void(int32_t)> on_token,
                                                            GenMetrics* out_metrics,
                                                            std::vector<int32_t>* out_fed_tokens,
                                                            int /*checkpoint_pos*/) {
    if (prompt_ids.empty() || max_new_tokens <= 0) return {};
    int total = static_cast<int>(prompt_ids.size());
    int cached = std::max(0, std::min(cached_prefix_len, total - 1));
    if (cached != state_base.get_cur_pos()) {
        state_base.reset_state();
        cached = 0;
    }
    int prefill_toks = total - cached;

    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> suffix(prompt_ids.begin() + cached, prompt_ids.end());
    forward(suffix, state_base, logits, false);
    auto t1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::mt19937 rng(temperature > 1e-5f ? std::random_device{}() : 42u);
    auto sample = [&](const std::vector<float>& lg) -> int32_t {
        if (temperature <= 1e-5f) {
            return static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
        float mx = *std::max_element(lg.begin(), lg.end());
        std::vector<std::pair<float, int32_t>> ps;
        ps.reserve(256);
        double sum = 0.0;
        for (int i = 0; i < static_cast<int>(lg.size()); ++i) {
            float p = std::exp((lg[i] - mx) / temperature);
            sum += p;
            if (p > 1e-5f) ps.push_back({p, i});
        }
        std::sort(ps.begin(), ps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cum = 0.0, cut = top_p * sum;
        std::vector<double> w;
        for (const auto& kv : ps) { w.push_back(kv.first); cum += kv.first; if (cum >= cut) break; }
        std::discrete_distribution<size_t> dist(w.begin(), w.end());
        return ps[dist(rng)].second;
    };

    std::vector<int32_t> fed_tokens(prompt_ids.begin(), prompt_ids.end());
    std::vector<int32_t> gen;
    int32_t next_tok = sample(logits);
    gen.push_back(next_tok);
    if (on_token) on_token(next_tok);

    auto& mst = dynamic_cast<MuseGlimmerSequenceState&>(state_base);
    auto d0 = std::chrono::steady_clock::now();
    for (int step = 1; step < max_new_tokens; ++step) {
        if (next_tok == cfg_.eos_token_id || next_tok == cfg_.eot_token_id) break;
        fed_tokens.push_back(next_tok);
        if (temperature <= 1e-5f) {
            next_tok = decode_step_greedy(next_tok, state_base);
        } else {
            next_tok = decode_step_sample(next_tok, mst, temperature, top_p, rng);
        }
        gen.push_back(next_tok);
        if (on_token) on_token(next_tok);
    }
    auto d1 = std::chrono::steady_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();

    if (out_fed_tokens) *out_fed_tokens = std::move(fed_tokens);
    if (out_metrics) {
        out_metrics->prompt_tokens = total;
        out_metrics->cached_tokens = cached;
        out_metrics->prefill_tokens = prefill_toks;
        out_metrics->generated_tokens = static_cast<int>(gen.size());
        out_metrics->prefill_ms = prefill_ms;
        out_metrics->decode_ms = decode_ms;
        out_metrics->prefill_tok_s = (prefill_ms > 0.0) ? (prefill_toks * 1000.0 / prefill_ms) : 0.0;
        out_metrics->decode_tok_s = (decode_ms > 0.0 && gen.size() > 1) ? ((gen.size() - 1) * 1000.0 / decode_ms) : 0.0;
        out_metrics->mtp_enabled = false;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return gen;
}

std::vector<int32_t> MuseGlimmerEngine::generate(const std::vector<int32_t>& prompt_ids,
                                                 int max_new_tokens,
                                                 float temperature, float top_p,
                                                 bool use_mtp, int mtp_steps,
                                                 std::function<void(int32_t)> on_token,
                                                 GenMetrics* out_metrics) {
    auto state = create_sequence_state(max_ctx_, kv_codec_);
    return generate_with_state(prompt_ids, *state, 0, max_new_tokens, temperature, top_p,
                               use_mtp, mtp_steps, std::move(on_token), out_metrics, nullptr);
}

std::vector<int32_t> MuseGlimmerEngine::generate_multimodal_media(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<RgbImage>& images,
    const std::vector<VideoClip>& videos,
    int max_new_tokens, float temperature, float top_p,
    bool use_mtp, int mtp_steps,
    std::function<void(int32_t)> on_token,
    GenMetrics* out_metrics) {
    if ((images.empty() && videos.empty()) || !vision_.is_loaded()) {
        return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                        std::move(on_token), out_metrics);
    }

    auto t_enc0 = std::chrono::steady_clock::now();
    const int H = cfg_.hidden_size;
    const int32_t kImgTok = vision_.config().image_token_id; // 200092 (<|patch|>)
    const int32_t kVidTok = vision_.config().video_token_id; // 200091 (<|video|>)

    struct EncVis { std::vector<float> embeds; int n_vis = 0; };
    std::vector<EncVis> enc_imgs(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        vision_.encode_image(images[i], ranks_[0].codebooks, enc_imgs[i].embeds, enc_imgs[i].n_vis, ranks_[0].stream);
    }
    std::vector<EncVis> enc_vids(videos.size());
    for (size_t i = 0; i < videos.size(); ++i) {
        vision_.encode_video(videos[i].frames, ranks_[0].codebooks, enc_vids[i].embeds, enc_vids[i].n_vis, ranks_[0].stream);
    }
    double encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

    std::vector<int32_t> expanded;
    std::vector<float>   all_vis_embeds;
    std::vector<int32_t> all_vis_pos;

    auto emit_vis = [&](const EncVis& ev) {
        for (int k = 0; k < ev.n_vis; ++k) {
            all_vis_pos.push_back(static_cast<int32_t>(expanded.size()));
            const float* src = ev.embeds.data() + static_cast<size_t>(k) * H;
            all_vis_embeds.insert(all_vis_embeds.end(), src, src + H);
            expanded.push_back(0); // Safe dummy ID matching MuseGlimmerModel (llm_input_ids[multimodal_mask] = 0)
        }
    };

    bool has_ph = false;
    for (int32_t tid : prompt_ids) {
        if (tid == kImgTok || tid == kVidTok) { has_ph = true; break; }
    }
    size_t img_c = 0, vid_c = 0;
    if (has_ph) {
        for (int32_t tid : prompt_ids) {
            if (tid == kImgTok && img_c < enc_imgs.size()) {
                emit_vis(enc_imgs[img_c++]);
            } else if (tid == kVidTok && vid_c < enc_vids.size()) {
                emit_vis(enc_vids[vid_c++]);
            } else {
                expanded.push_back(tid);
            }
        }
    } else {
        while (img_c < enc_imgs.size()) emit_vis(enc_imgs[img_c++]);
        while (vid_c < enc_vids.size()) emit_vis(enc_vids[vid_c++]);
        expanded.insert(expanded.end(), prompt_ids.begin(), prompt_ids.end());
    }

    struct MmGuard {
        MuseGlimmerEngine* self;
        ~MmGuard() {
            self->mm_prompt_embeds_ = nullptr;
            self->mm_prompt_pos_ = nullptr;
        }
    } guard{this};
    mm_prompt_embeds_ = &all_vis_embeds;
    mm_prompt_pos_ = &all_vis_pos;

    auto state = create_sequence_state(max_ctx_, kv_codec_);
    auto out = generate_with_state(expanded, *state, 0, max_new_tokens, temperature, top_p,
                                   use_mtp, mtp_steps, std::move(on_token), out_metrics, nullptr);
    if (out_metrics) {
        out_metrics->prefill_ms += encode_ms;
        out_metrics->prefill_tok_s = (out_metrics->prefill_ms > 0.0)
            ? (out_metrics->prefill_tokens * 1000.0 / out_metrics->prefill_ms) : 0.0;
    }
    return out;
}

std::vector<int32_t> MuseGlimmerEngine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                            const std::vector<RgbImage>& images,
                                                            int max_new_tokens, float temperature, float top_p,
                                                            bool use_mtp, int mtp_steps,
                                                            std::function<void(int32_t)> on_token,
                                                            GenMetrics* out_metrics) {
    return generate_multimodal_media(prompt_ids, images, {}, max_new_tokens, temperature, top_p,
                                     use_mtp, mtp_steps, std::move(on_token), out_metrics);
}

std::vector<ComponentSensitivity>
MuseGlimmerEngine::probe_component_kl_sensitivity(const RolloutBundle& bundle, Codec probe_codec, int max_resp_tokens) {
    if (!loaded_) throw std::runtime_error("MuseGlimmerEngine::probe_component_kl_sensitivity called before load!");
    // Ensure v2/v3 codebooks are uploaded on every rank (BF16 reference loader doesn't upload them by default)
    CodebookBundle host_cb = build_universal_codebooks();
    for (int r = 0; r < tp_size_; ++r) {
        if (!ranks_[r].codebooks.d_qt20_v2) {
            ranks_[r].codebooks.upload(host_cb, r);
        }
        ranks_[r].codebooks.use_qt_v2 = true;
    }

    // Select prefix of sequences covering up to max_resp_tokens response tokens
    std::vector<size_t> use_seqs;
    int covered = 0;
    for (size_t si = 0; si < bundle.seqs.size(); ++si) {
        if (bundle.seqs[si].targets.empty()) continue;
        use_seqs.push_back(si);
        covered += static_cast<int>(bundle.seqs[si].targets.size());
        if (covered >= max_resp_tokens) break;
    }
    if (use_seqs.empty()) throw std::runtime_error("RolloutBundle has zero response tokens for sensitivity probe!");

    const int V = cfg_.vocab_size;
    auto state = create_sequence_state(max_ctx_, KVCodec::BF16);

    auto eval_kl = [&]() -> double {
        double kl_sum = 0.0;
        size_t n_tok = 0;
        std::vector<float> logits;
        for (size_t si : use_seqs) {
            const auto& seq = bundle.seqs[si];
            if (seq.tokens.size() < 2 || seq.prompt_len == 0) continue;
            state->reset_state();
            const int feed_len = static_cast<int>(seq.tokens.size()) - 1;
            const int p0 = static_cast<int>(seq.prompt_len) - 1;
            for (int off = 0; off < feed_len; off += max_prefill_chunk_) {
                int len = std::min(max_prefill_chunk_, feed_len - off);
                std::vector<int32_t> chunk(seq.tokens.begin() + off, seq.tokens.begin() + off + len);
                bool need_any = (off + len > p0);
                forward(chunk, *state, logits, need_any);
                if (need_any) {
                    int start_in_chunk = std::max(0, p0 - off);
                    for (int j = start_in_chunk; j < len; ++j) {
                        int tidx = (off + j) - p0;
                        if (tidx >= 0 && tidx < static_cast<int>(seq.targets.size())) {
                            kl_sum += compute_top64_kl(&logits[static_cast<size_t>(j) * V], V, seq.targets[tidx], 0.0f);
                            ++n_tok;
                        }
                    }
                }
            }
        }
        return (n_tok > 0) ? (kl_sum / static_cast<double>(n_tok)) : 0.0;
    };

    double base_kl = eval_kl();
    printf("[Sensitivity] Baseline BF16 KL on %d response tokens (%zu seqs) = %.6f | probing %s...\n",
           covered, use_seqs.size(), base_kl, codec_name(probe_codec));
    fflush(stdout);

    auto quantize_swap_rank = [&](int r, const DeviceMatrix& orig, uint32_t seed) -> DeviceMatrix {
        ROQ_HIP_CHECK(hipSetDevice(r));
        size_t n = static_cast<size_t>(orig.rows) * orig.cols;
        std::vector<uint16_t> h_bf16(n);
        ROQ_HIP_CHECK(hipMemcpy(h_bf16.data(), orig.d_ptr, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> h_fp32(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(h_bf16[i]) << 16;
            std::memcpy(&h_fp32[i], &u, 4);
        }
        auto payload = quantize_matrix_gpu(h_fp32.data(), nullptr, orig.rows, orig.cols,
                                           probe_codec, seed, ranks_[r].codebooks, r);
        size_t dummy_vram = 0;
        return upload_mat_mg(payload.data(), payload.size(), probe_codec, seed,
                             orig.rows, orig.cols, r, dummy_vram, true);
    };

    std::vector<ComponentSensitivity> results;
    results.reserve(cfg_.num_hidden_layers * 4);
    auto t0 = std::chrono::steady_clock::now();

    const char* comp_names[4] = {"attn_qkvg", "attn_o", "mlp_gate_up", "mlp_down"};
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        uint32_t bseed = 0x66010000u + static_cast<uint32_t>(l) * 16u;
        for (int ci = 0; ci < 4; ++ci) {
            uint32_t seed = (ci == 0) ? bseed : (ci == 1) ? (bseed + 1) : (ci == 2) ? (bseed + 2) : (bseed + 3);
            DeviceMatrix saved[2], temp[2];
            int64_t full_rows = 0, full_cols = 0;
            for (int r = 0; r < tp_size_; ++r) {
                auto& ly = ranks_[r].layers[l];
                DeviceMatrix* slot = (ci == 0) ? &ly.qkvg_fused :
                                     (ci == 1) ? &ly.wo :
                                     (ci == 2) ? &ly.mlp_gate_up : &ly.mlp_down;
                saved[r] = *slot;
                temp[r] = quantize_swap_rank(r, saved[r], seed);
                *slot = temp[r];
                if (r == 0) {
                    // TP col-split for qkvg/gate_up (rows split), TP row-split for wo/down (cols split)
                    full_rows = (ci == 0 || ci == 2) ? (static_cast<int64_t>(saved[r].rows) * tp_size_) : saved[r].rows;
                    full_cols = (ci == 1 || ci == 3) ? (static_cast<int64_t>(saved[r].cols) * tp_size_) : saved[r].cols;
                }
            }
            destroy_decode_graphs();
            double kl = eval_kl();
            double dkl = std::max(1e-7, kl - base_kl);
            results.push_back({l, comp_names[ci], full_rows, full_cols, dkl});

            for (int r = 0; r < tp_size_; ++r) {
                auto& ly = ranks_[r].layers[l];
                DeviceMatrix* slot = (ci == 0) ? &ly.qkvg_fused :
                                     (ci == 1) ? &ly.wo :
                                     (ci == 2) ? &ly.mlp_gate_up : &ly.mlp_down;
                *slot = saved[r];
                if (temp[r].d_ptr) { (void)hipSetDevice(r); (void)hipFree(temp[r].d_ptr); }
            }
        }
        if ((l + 1) % 4 == 0 || l + 1 == cfg_.num_hidden_layers) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& r0 = results[l * 4 + 0];
            const auto& r1 = results[l * 4 + 1];
            const auto& r2 = results[l * 4 + 2];
            const auto& r3 = results[l * 4 + 3];
            printf("  L%02d/%d (%5.1fs) | ΔKL: qkvg=%.5f o=%.5f gu=%.5f dn=%.5f\n",
                   l + 1, cfg_.num_hidden_layers, sec, r0.delta_kl, r1.delta_kl, r2.delta_kl, r3.delta_kl);
            fflush(stdout);
        }
    }
    return results;
}

void MuseGlimmerEngine::distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                                           int epochs, float lr) {
    // Load student .roq on TP=1 (GPU 0): 10-13 GB model fits easily in 32 GB R9700 VRAM with ~20 GB free!
    load_roq(roq_path, 1, KVCodec::BF16, 1024, 512);
    ROQ_HIP_CHECK(hipSetDevice(0));

    const int L = cfg_.num_hidden_layers;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int V = cfg_.vocab_size;
    const int n_q = cfg_.num_attention_heads;
    const int n_kv = cfg_.num_key_value_heads;
    auto& rs = ranks_[0];
    auto& sc = rs.scratch;

    // Also keep raw AoS copy of lm_head on GPU 0 for exact transpose backprop dL/dh_norm = dL/dz @ W_lm!
    RoqReader rd(roq_path);
    const TensorEntry* te_lm = rd.find_tensor("lm_head.weight");
    if (!te_lm) throw std::runtime_error("distill_row_scales: missing lm_head.weight");
    Codec lm_codec = static_cast<Codec>(te_lm->codec);
    uint32_t lm_seed = te_lm->hadamard_seed;
    uint32_t lm_out_seed = (te_lm->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(lm_seed) : 0u;
    void* d_lm_aos = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_lm_aos, te_lm->data_bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_lm_aos, rd.tensor_ptr(*te_lm), te_lm->data_bytes, hipMemcpyHostToDevice));

    // Train/Val split (80% train, 20% held-out val — minimum 1 val seq)
    std::vector<size_t> train_ids, val_ids;
    for (size_t i = 0; i < bundle.seqs.size(); ++i) {
        if (bundle.seqs[i].targets.empty() || bundle.seqs[i].tokens.size() > 512) continue;
        if ((i % 5) == 4) val_ids.push_back(i);
        else train_ids.push_back(i);
    }
    if (val_ids.empty() && train_ids.size() > 1) {
        val_ids.push_back(train_ids.back());
        train_ids.pop_back();
    }
    printf("[Distill] Loaded %s on GPU 0 (%.2f GiB) | train=%zu seqs, val=%zu seqs | epochs=%d, lr=%.2e\n",
           roq_path.c_str(), rs.vram_bytes / (1024.0 * 1024.0 * 1024.0),
           train_ids.size(), val_ids.size(), epochs, lr);
    fflush(stdout);

    // Allocate Adam state (s0, grad, m1, m2) for lm_head + 52 x (o_proj, mlp_down)
    struct ParamGroup {
        std::string name;
        float* d_s = nullptr;  // points directly to offset 0 of DeviceMatrix::d_ptr!
        float* d_s0 = nullptr;
        float* d_g = nullptr;
        float* d_m1 = nullptr;
        float* d_m2 = nullptr;
        int N = 0;
        std::vector<float> best_host;
    };
    std::vector<ParamGroup> params;
    auto add_param = [&](const std::string& name, DeviceMatrix& mat) {
        if (row_scales_padded_bytes(mat.rows, mat.codec) == 0) return;
        ParamGroup pg;
        pg.name = name;
        pg.N = mat.rows;
        pg.d_s = static_cast<float*>(mat.d_ptr);
        ROQ_HIP_CHECK(hipMalloc(&pg.d_s0, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_g,  pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m1, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m2, pg.N * 4));
        ROQ_HIP_CHECK(hipMemcpy(pg.d_s0, pg.d_s, pg.N * 4, hipMemcpyDeviceToDevice));
        ROQ_HIP_CHECK(hipMemset(pg.d_g,  0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m1, 0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m2, 0, pg.N * 4));
        pg.best_host.resize(pg.N);
        ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s, pg.N * 4, hipMemcpyDeviceToHost));
        params.push_back(std::move(pg));
    };

    // Freeze lm_head (202K scales) when rollout corpus < 50K tokens to prevent vocab-token overfitting!
    const bool tune_lm_head = (bundle.total_response_tokens() >= 50000);
    int idx_lm = -1;
    if (tune_lm_head) {
        idx_lm = static_cast<int>(params.size());
        add_param("lm_head.weight", rs.lm_head);
    }
    std::vector<int> idx_o(L, -1), idx_dn(L, -1);
    for (int l = 0; l < L; ++l) {
        std::string lp = "model.language_model.layers." + std::to_string(l);
        idx_o[l] = static_cast<int>(params.size());
        add_param(lp + ".self_attn.o_proj.weight", rs.layers[l].wo);
        idx_dn[l] = static_cast<int>(params.size());
        add_param(lp + ".mlp.down_proj.weight", rs.layers[l].mlp_down);
    }

    // Per-sequence response activation buffers (max 384 resp tokens -> 52*2*384*6656*4 = 1.06 GB)
    constexpr int MAX_RESP = 384;
    std::vector<float*> d_save_o(L, nullptr), d_save_dn(L, nullptr);
    for (int l = 0; l < L; ++l) {
        ROQ_HIP_CHECK(hipMalloc(&d_save_o[l],  static_cast<size_t>(MAX_RESP) * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_save_dn[l], static_cast<size_t>(MAX_RESP) * H * 4));
    }
    float *d_h_final = nullptr, *d_logits_raw = nullptr, *d_dz_raw = nullptr;
    float *d_dh_norm = nullptr, *d_dh_final = nullptr;
    TopKLogitTarget* d_targets = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_h_final,    static_cast<size_t>(MAX_RESP) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_logits_raw, static_cast<size_t>(MAX_RESP) * V * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dz_raw,     static_cast<size_t>(MAX_RESP) * V * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dh_norm,    static_cast<size_t>(MAX_RESP) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dh_final,   static_cast<size_t>(MAX_RESP) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_targets,    static_cast<size_t>(MAX_RESP) * sizeof(TopKLogitTarget)));

    auto state_up = create_sequence_state(1024, KVCodec::BF16);
    auto& st = *static_cast<MuseGlimmerSequenceState*>(state_up.get());

    // Run 1 sequence forward, optionally saving response sub-layer outputs & running backward!
    auto run_seq = [&](size_t si, bool do_backward, float rev_w, float loss_scale) -> std::pair<double, int> {
        const auto& seq = bundle.seqs[si];
        int feed_len = static_cast<int>(seq.tokens.size()) - 1;
        int p0 = static_cast<int>(seq.prompt_len) - 1;
        int T_resp = std::min(MAX_RESP, std::min(feed_len - p0, static_cast<int>(seq.targets.size())));
        if (T_resp <= 0 || feed_len > 512) return {0.0, 0};

        st.reset_state();
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, seq.tokens.data(), feed_len * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        launch_mg_embed_norm(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                             sc.d_res, feed_len, H, cfg_.rms_norm_eps, rs.stream, rs.tok_emb.hadamard_seed);

        for (int l = 0; l < L; ++l) {
            const auto& ly = rs.layers[l];
            auto& kv = st.ranks[0].kv[l];
            launch_mg_centered_rmsnorm(sc.d_res, ly.d_in_norm, sc.d_norm, feed_len, H, cfg_.rms_norm_eps, rs.stream);
            run_qkvg(0, sc.d_norm, ly, sc.d_qkvg, feed_len);
            launch_mg_qkv_prep_and_kv_write(sc.d_qkvg, kv, feed_len, 0, nullptr, n_q, n_kv,
                                            cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, rs.stream);
            launch_mg_gqa_attn_gate(sc.d_qkvg, kv, sc.d_attn_out, sc.d_attn_split, feed_len, 0, nullptr,
                                    n_q, n_kv, ly.is_local ? cfg_.sliding_window : 0, rs.stream);
            run_linear(0, sc.d_attn_out, ly.wo, sc.d_sub_out, feed_len, false);
            if (do_backward) {
                ROQ_HIP_CHECK(hipMemcpyAsync(d_save_o[l], sc.d_sub_out + static_cast<size_t>(p0) * H,
                                             static_cast<size_t>(T_resp) * H * 4, hipMemcpyDeviceToDevice, rs.stream));
            }
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out, ly.d_post_attn_n, cfg_.post_norm_eps,
                                           ly.d_pre_ffn_n, cfg_.rms_norm_eps, sc.d_norm, feed_len, H, rs.stream);
            run_mlp_gu(0, sc.d_norm, ly, sc.d_mlp_gu, feed_len);
            launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, feed_len, I, rs.stream);
            run_linear(0, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, feed_len, false);
            if (do_backward) {
                ROQ_HIP_CHECK(hipMemcpyAsync(d_save_dn[l], sc.d_sub_out + static_cast<size_t>(p0) * H,
                                             static_cast<size_t>(T_resp) * H * 4, hipMemcpyDeviceToDevice, rs.stream));
            }
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out, ly.d_post_ffn_n, cfg_.post_norm_eps,
                                           nullptr, 0.0f, nullptr, feed_len, H, rs.stream);
        }

        // Save response h_final, run final norm + lm_head (raw pre-softcap logits!)
        ROQ_HIP_CHECK(hipMemcpyAsync(d_h_final, sc.d_res + static_cast<size_t>(p0) * H,
                                     static_cast<size_t>(T_resp) * H * 4, hipMemcpyDeviceToDevice, rs.stream));
        launch_mg_std_rmsnorm(d_h_final, rs.d_final_norm, sc.d_norm, T_resp, H, cfg_.rms_norm_eps, rs.stream);
        run_linear(0, sc.d_norm, rs.lm_head, d_logits_raw, T_resp, false);
        ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));

        ROQ_HIP_CHECK(hipMemcpy(d_targets, seq.targets.data(), T_resp * sizeof(TopKLogitTarget), hipMemcpyHostToDevice));
        float* lm_s_ptr = (idx_lm >= 0) ? params[idx_lm].d_s : nullptr;
        float* lm_g_ptr = (do_backward && idx_lm >= 0) ? params[idx_lm].d_g : nullptr;

        double kl = launch_top64_dyn_kl_grad_gpu(
            d_logits_raw, d_targets, lm_s_ptr, d_dz_raw, lm_g_ptr,
            T_resp, V, cfg_.output_multiplier, cfg_.final_logit_softcapping,
            rev_w, do_backward ? loss_scale : 0.0f, 0);

        if (do_backward) {
            // Keep AoS lm_head row_scales synced before transpose backprop
            if (lm_s_ptr) ROQ_HIP_CHECK(hipMemcpy(d_lm_aos, lm_s_ptr, V * 4, hipMemcpyDeviceToDevice));
            launch_lm_head_transpose_grad_gpu(d_dz_raw, d_lm_aos, lm_codec, lm_seed, d_dh_norm, T_resp, V, H, 0, lm_out_seed);
            launch_std_rmsnorm_bwd_gpu(d_h_final, rs.d_final_norm, d_dh_norm, d_dh_final, T_resp, H, cfg_.rms_norm_eps, 0);
            for (int l = 0; l < L; ++l) {
                const auto& ly = rs.layers[l];
                if (idx_o[l] >= 0) {
                    launch_centered_rmsnorm_rowscale_bwd_gpu(
                        d_save_o[l], ly.d_post_attn_n, params[idx_o[l]].d_s,
                        d_dh_final, params[idx_o[l]].d_g, T_resp, H, cfg_.post_norm_eps, true, 0, ly.wo.out_fwht_seed);
                }
                if (idx_dn[l] >= 0) {
                    launch_centered_rmsnorm_rowscale_bwd_gpu(
                        d_save_dn[l], ly.d_post_ffn_n, params[idx_dn[l]].d_s,
                        d_dh_final, params[idx_dn[l]].d_g, T_resp, H, cfg_.post_norm_eps, true, 0, ly.mlp_down.out_fwht_seed);
                }
            }
        }
        return {kl * T_resp, T_resp};
    };

    auto eval_set = [&](const std::vector<size_t>& ids) -> double {
        double sum_kl = 0.0; int sum_t = 0;
        for (size_t si : ids) {
            auto [k, nt] = run_seq(si, false, 0.0f, 0.0f);
            sum_kl += k; sum_t += nt;
        }
        return (sum_t > 0) ? (sum_kl / sum_t) : 0.0;
    };

    auto t0 = std::chrono::steady_clock::now();
    double val_init = eval_set(val_ids);
    double best_val = val_init;
    printf("[Distill] Epoch 0 (init) | Val Top-64 KL = %.6f\n", val_init);
    fflush(stdout);

    int adam_step = 0;
    constexpr int BATCH_SEQS = 4;
    const int total_steps = std::max(1, epochs * static_cast<int>((train_ids.size() + BATCH_SEQS - 1) / BATCH_SEQS));

    for (int ep = 0; ep < epochs; ++ep) {
        // Right-On-Q Dynamic Forward -> Reverse KL ramp across epochs!
        float rev_w = (ep == 0) ? 0.0f : ((ep == 1) ? 0.25f : 0.50f);
        double ep_kl = 0.0; int ep_toks = 0;

        for (size_t bi = 0; bi < train_ids.size(); bi += BATCH_SEQS) {
            for (auto& pg : params) ROQ_HIP_CHECK(hipMemset(pg.d_g, 0, pg.N * 4));
            int batch_toks = 0;
            size_t b_end = std::min(train_ids.size(), bi + BATCH_SEQS);
            for (size_t j = bi; j < b_end; ++j) {
                batch_toks += std::min(MAX_RESP, static_cast<int>(bundle.seqs[train_ids[j]].targets.size()));
            }
            float lscale = 1.0f / static_cast<float>(std::max(1, batch_toks));
            for (size_t j = bi; j < b_end; ++j) {
                auto [k, nt] = run_seq(train_ids[j], true, rev_w, lscale);
                ep_kl += k; ep_toks += nt;
            }
            ++adam_step;
            float cos_lr = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * (adam_step - 1) / total_steps)));
            for (auto& pg : params) {
                launch_adam_rowscale_update_gpu(pg.d_s, pg.d_s0, pg.d_g, pg.d_m1, pg.d_m2, pg.N, cos_lr, adam_step, 0);
            }
        }
        double val_kl = eval_set(val_ids);
        double tr_kl = (ep_toks > 0) ? (ep_kl / ep_toks) : 0.0;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool improved = (val_kl < best_val);
        if (improved) {
            best_val = val_kl;
            for (auto& pg : params) {
                ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s, pg.N * 4, hipMemcpyDeviceToHost));
            }
        }
        printf("[Distill] Epoch %d/%d (rev_w=%.2f, %.1fs) | Train KL = %.6f | Val KL = %.6f (%+.2f%%)%s\n",
               ep + 1, epochs, rev_w, sec, tr_kl, val_kl,
               100.0 * (val_kl - val_init) / std::max(val_init, 1e-9),
               improved ? " [BEST]" : "");
        fflush(stdout);
    }

    // Cleanup GPU distillation buffers before patching disk file
    ROQ_HIP_CHECK(hipFree(d_lm_aos));
    for (int l = 0; l < L; ++l) { ROQ_HIP_CHECK(hipFree(d_save_o[l])); ROQ_HIP_CHECK(hipFree(d_save_dn[l])); }
    ROQ_HIP_CHECK(hipFree(d_h_final)); ROQ_HIP_CHECK(hipFree(d_logits_raw)); ROQ_HIP_CHECK(hipFree(d_dz_raw));
    ROQ_HIP_CHECK(hipFree(d_dh_norm)); ROQ_HIP_CHECK(hipFree(d_dh_final)); ROQ_HIP_CHECK(hipFree(d_targets));
    for (auto& pg : params) {
        ROQ_HIP_CHECK(hipFree(pg.d_s0)); ROQ_HIP_CHECK(hipFree(pg.d_g));
        ROQ_HIP_CHECK(hipFree(pg.d_m1)); ROQ_HIP_CHECK(hipFree(pg.d_m2));
    }

    if (best_val < val_init) {
        std::vector<std::pair<std::string, std::vector<float>>> patches;
        patches.reserve(params.size());
        for (auto& pg : params) patches.emplace_back(pg.name, std::move(pg.best_host));
        patch_roq_row_scales(roq_path, patches);
        printf("[Distill] Patched %zu tensors' FP32 row_scales in-place in %s! Val KL: %.6f -> %.6f (-%.2f%%, 0 extra bytes!)\n",
               patches.size(), roq_path.c_str(), val_init, best_val,
               100.0 * (1.0 - best_val / std::max(val_init, 1e-9)));
    } else {
        printf("[Distill] No val improvement over init (%.6f) — kept original row_scales.\n", val_init);
    }
    fflush(stdout);
}

} // namespace roq
