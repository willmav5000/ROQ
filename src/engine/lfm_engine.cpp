// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lfm_runtime.h"
#include "roq/engine_common.h"
#include "roq/fast_io.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <tuple>

namespace fs = std::filesystem;

namespace roq {

namespace {

std::atomic<uint64_t> g_lfm_state_id{1};

template <typename T>
void free_ptr_on(int dev, T*& p) {
    if (p) { (void)hipSetDevice(dev); (void)hipFree(p); p = nullptr; }
}

float* upload_fp32_lfm(const float* data, size_t n, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* p = nullptr;
    size_t b = n * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&p, b));
    ROQ_HIP_CHECK(hipMemcpy(p, data, b, hipMemcpyHostToDevice));
    vram += b;
    return p;
}

DeviceMatrix upload_mat_lfm(const void* data, size_t bytes, Codec c, uint32_t seed,
                            int rows, int cols, int dev, size_t& vram,
                            bool allow_soa = true, uint32_t out_seed = 0) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.codec = c; m.hadamard_seed = seed; m.out_fwht_seed = out_seed;
    m.rows = rows; m.cols = cols; m.bytes = bytes;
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

DeviceMatrix load_bf16_rows_lfm(const SafeTensorsDir& st, const std::string& name,
                                int r0, int rn, int cols, int dev, size_t& vram) {
    auto full = st.read_as_bf16(name);
    size_t b = static_cast<size_t>(rn) * cols * 2;
    return upload_mat_lfm(full.data() + static_cast<size_t>(r0) * cols, b, Codec::BF16, 0, rn, cols, dev, vram, false);
}

DeviceMatrix load_bf16_cols_lfm(const SafeTensorsDir& st, const std::string& name,
                                int rows, int full_cols, int c0, int cn, int dev, size_t& vram) {
    auto full = st.read_as_bf16(name);
    std::vector<uint16_t> buf(static_cast<size_t>(rows) * cn);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * cn,
                    full.data() + static_cast<size_t>(r) * full_cols + c0,
                    static_cast<size_t>(cn) * 2);
    }
    return upload_mat_lfm(buf.data(), buf.size() * 2, Codec::BF16, 0, rows, cn, dev, vram, false);
}

// Slice [3*H, H] conv.in_proj into rank r's [3*H_local, H] (B_r, C_r, x_r chunks)
DeviceMatrix load_bf16_shortconv_in_lfm(const SafeTensorsDir& st, const std::string& name,
                                        int H, int rank, int tp, int dev, size_t& vram) {
    auto full = st.read_as_bf16(name);
    if (tp == 1) {
        return upload_mat_lfm(full.data(), full.size() * 2, Codec::BF16, 0, 3 * H, H, dev, vram, false);
    }
    int hl = H / tp;
    std::vector<uint16_t> buf(static_cast<size_t>(3 * hl) * H);
    for (int part = 0; part < 3; ++part) {
        int src_r = part * H + rank * hl;
        std::memcpy(buf.data() + static_cast<size_t>(part * hl) * H,
                    full.data() + static_cast<size_t>(src_r) * H,
                    static_cast<size_t>(hl) * H * 2);
    }
    return upload_mat_lfm(buf.data(), buf.size() * 2, Codec::BF16, 0, 3 * hl, H, dev, vram, false);
}

DeviceMatrix load_roq_mat_lfm(const RoqReader& rd, const std::string& name,
                              int rank, int tp, int split_mode /*0=rep, 1=row, 2=col*/,
                              int dev, size_t& vram, bool allow_soa = true,
                              const RoqFilePreloader* pre = nullptr) {
    const TensorEntry* te = rd.find_tensor(name);
    if (!te) throw std::runtime_error("LFM .roq missing tensor: " + name);
    Codec c = static_cast<Codec>(te->codec);
    uint32_t out_seed = (te->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te->hadamard_seed) : 0u;
    int rows = static_cast<int>(te->shape[0]);
    int cols = static_cast<int>(te->shape[1]);
    const void* ptr = pre ? pre->ptr(rd, *te) : rd.tensor_ptr(*te);
    if (tp == 1 || split_mode == 0) {
        return upload_mat_lfm(ptr, te->data_bytes, c, te->hadamard_seed, rows, cols, dev, vram, allow_soa, out_seed);
    } else if (split_mode == 1) {
        int rl = rows / tp;
        auto sl = slice_roq_rows(ptr, rows, cols, c, rank * rl, rl);
        return upload_mat_lfm(sl.data(), sl.size(), c, te->hadamard_seed, rl, cols, dev, vram, allow_soa, out_seed);
    } else {
        int cl = cols / tp;
        auto sl = slice_roq_cols(ptr, rows, cols, c, rank * cl, cl);
        return upload_mat_lfm(sl.data(), sl.size(), c, te->hadamard_seed, rows, cl, dev, vram, allow_soa, out_seed);
    }
}

DeviceMatrix load_roq_fused_lfm(const RoqReader& rd,
                                const std::vector<std::tuple<std::string, int, int>>& parts,
                                int cols, int dev, size_t& vram,
                                const RoqFilePreloader* pre = nullptr) {
    const TensorEntry* te0 = rd.find_tensor(std::get<0>(parts[0]));
    if (!te0) throw std::runtime_error("LFM .roq missing fused tensor: " + std::get<0>(parts[0]));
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
            int r0 = std::get<1>(p), rn = std::get<2>(p);
            int full_r = static_cast<int>(te->shape[0]);
            const uint8_t* src = static_cast<const uint8_t*>(pre ? pre->ptr(rd, *te) : rd.tensor_ptr(*te));
            size_t shdr = row_scales_padded_bytes(full_r, c);
            std::memcpy(dst_sc + cur, reinterpret_cast<const float*>(src) + r0, static_cast<size_t>(rn) * 4);
            std::memcpy(dst_body + static_cast<size_t>(cur / 16) * trow_b,
                        src + shdr + static_cast<size_t>(r0 / 16) * trow_b,
                        static_cast<size_t>(rn / 16) * trow_b);
            cur += rn;
        }
        return upload_mat_lfm(out.data(), out.size(), c, seed, tot_r, cols, dev, vram, false, out_seed);
    }

    size_t blk_b = block_bytes_for_codec(c);
    int nb = (cols + 127) / 128;
    size_t row_b = (c == Codec::BF16 || c == Codec::FP16) ? (static_cast<size_t>(cols) * 2)
                                                          : (static_cast<size_t>(nb) * blk_b);
    for (const auto& p : parts) {
        const TensorEntry* te = rd.find_tensor(std::get<0>(p));
        int r0 = std::get<1>(p), rn = std::get<2>(p);
        int full_r = static_cast<int>(te->shape[0]);
        const uint8_t* src = static_cast<const uint8_t*>(pre ? pre->ptr(rd, *te) : rd.tensor_ptr(*te));
        size_t shdr = row_scales_padded_bytes(full_r, c);
        if (dst_sc) std::memcpy(dst_sc + cur, reinterpret_cast<const float*>(src) + r0, static_cast<size_t>(rn) * 4);
        std::memcpy(dst_body + static_cast<size_t>(cur) * row_b,
                    src + shdr + static_cast<size_t>(r0) * row_b,
                    static_cast<size_t>(rn) * row_b);
        cur += rn;
    }
    return upload_mat_lfm(out.data(), out.size(), c, seed, tot_r, cols, dev, vram, true, out_seed);
}

float* load_roq_vec_lfm(const RoqReader& rd, const std::string& name, int cnt, int dev, size_t& vram,
                        bool optional = false, const RoqFilePreloader* pre = nullptr) {
    const TensorEntry* te = rd.find_tensor(name);
    if (!te) {
        if (optional) return nullptr;
        throw std::runtime_error("LFM .roq missing vector: " + name);
    }
    Codec c = static_cast<Codec>(te->codec);
    const void* ptr = pre ? pre->ptr(rd, *te) : rd.tensor_ptr(*te);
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
    return upload_fp32_lfm(tmp.data(), cnt, dev, vram);
}

} // namespace

// ============================================================================
// Scratch, RankState & SequenceState
// ============================================================================
void LfmScratchGPU::allocate(const LfmConfig& cfg, int tp, int max_tok, int dev) {
    free_all(dev);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    max_tokens = max_tok;
    int H = cfg.hidden_size;
    int H_local = H / tp;
    int local_q = cfg.num_attention_heads / tp;
    int local_kv = cfg.num_key_value_heads / tp;
    int hd = cfg.head_dim;
    int I_local = cfg.intermediate_size / tp;
    int I_moe_local = cfg.is_moe ? (cfg.moe_intermediate_size / tp) : 0;
    const int v_split = (tp == 2) ? ((cfg.vocab_size / 2) & ~127) : cfg.vocab_size;
    const int V_local = (tp == 2) ? std::max(v_split, cfg.vocab_size - v_split) : cfg.vocab_size;

    int bcx_dim = std::max(3 * H_local, (local_q + 2 * local_kv) * hd);
    int op_mid_dim = std::max(H_local, local_q * hd);
    int rot_dim = std::max({H, I_local, I_moe_local, op_mid_dim});
    int act_dim = std::max(I_local, cfg.is_moe ? (cfg.num_experts_per_tok + 1) * I_moe_local : 0);

    ROQ_HIP_CHECK(hipMalloc(&d_tokens,     static_cast<size_t>(max_tok) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_pos,        sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_res,        static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm,       static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x_rot,      static_cast<size_t>(max_tok) * rot_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_bcx,        static_cast<size_t>(max_tok) * bcx_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_op_mid,     static_cast<size_t>(max_tok) * op_mid_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn_gate,  static_cast<size_t>(max_tok) * std::max(1, local_q) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn_split, static_cast<size_t>(local_q) * 32 * (hd + 2) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_sub_out,    static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_gu,     static_cast<size_t>(max_tok) * 2 * I_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_act,    static_cast<size_t>(max_tok) * act_dim * sizeof(float)));

    if (cfg.is_moe && cfg.num_experts > 0) {
        ROQ_HIP_CHECK(hipMalloc(&d_moe_logits, static_cast<size_t>(max_tok) * cfg.num_experts * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_topk_idx,   static_cast<size_t>(max_tok) * cfg.num_experts_per_tok * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_topk_w,     static_cast<size_t>(max_tok) * cfg.num_experts_per_tok * sizeof(float)));
    }

    logits_rows_max = std::min(max_tok, 64);
    ROQ_HIP_CHECK(hipMalloc(&d_logits, static_cast<size_t>(logits_rows_max) * V_local * sizeof(float)));
    const size_t lm_blk_cap = static_cast<size_t>(kMaxBatch) * std::max<size_t>(128, (V_local + 127) / 128);
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_vals, lm_blk_cap * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_idx,  lm_blk_cap * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_val,  kMaxBatch * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_idx,  kMaxBatch * sizeof(int32_t)));
    topk_sc.allocate(dev);

    size_t l_slots = static_cast<size_t>(cfg.num_hidden_layers) * kMaxBatch;
    ROQ_HIP_CHECK(hipMalloc(&d_b_k,       l_slots * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_v,       l_slots * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_ks,      l_slots * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_vs,      l_slots * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_conv_st, l_slots * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_pos,     kMaxBatch * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_b_cap,     l_slots * sizeof(int32_t)));
}

void LfmScratchGPU::free_all(int dev) {
    free_ptr_on(dev, d_tokens);     free_ptr_on(dev, d_pos);
    free_ptr_on(dev, d_res);        free_ptr_on(dev, d_norm);
    free_ptr_on(dev, d_x_rot);      free_ptr_on(dev, d_bcx);
    free_ptr_on(dev, d_op_mid);     free_ptr_on(dev, d_attn_gate);
    free_ptr_on(dev, d_attn_split); free_ptr_on(dev, d_sub_out);
    free_ptr_on(dev, d_mlp_gu);     free_ptr_on(dev, d_mlp_act);
    free_ptr_on(dev, d_moe_logits); free_ptr_on(dev, d_topk_idx); free_ptr_on(dev, d_topk_w);
    free_ptr_on(dev, d_logits);     free_ptr_on(dev, d_lm_blk_vals); free_ptr_on(dev, d_lm_blk_idx);
    free_ptr_on(dev, d_argmax_val); free_ptr_on(dev, d_argmax_idx);
    topk_sc.free_all(dev);
    free_ptr_on(dev, d_b_k);        free_ptr_on(dev, d_b_v);
    free_ptr_on(dev, d_b_ks);       free_ptr_on(dev, d_b_vs);
    free_ptr_on(dev, d_b_conv_st);  free_ptr_on(dev, d_b_pos); free_ptr_on(dev, d_b_cap);
}

void LfmRankState::free_all() {
    auto free_dm = [&](DeviceMatrix& m) { m.free_on(device_id); };
    scratch.free_all(device_id);
    for (auto& ly : layers) {
        free_ptr_on(device_id, ly.d_op_norm);
        free_ptr_on(device_id, ly.d_post_op_norm);
        free_ptr_on(device_id, ly.d_ffn_norm);
        free_ptr_on(device_id, ly.d_post_ffn_norm);
        free_dm(ly.conv_in_proj); free_ptr_on(device_id, ly.d_conv_w); free_ptr_on(device_id, ly.d_conv_b);
        free_dm(ly.conv_out_proj);
        free_dm(ly.q_proj); free_dm(ly.k_proj); free_dm(ly.v_proj); free_dm(ly.qkv_fused);
        free_ptr_on(device_id, ly.d_q_norm); free_ptr_on(device_id, ly.d_k_norm);
        free_dm(ly.gate_proj); free_dm(ly.o_proj);
        free_dm(ly.mlp_gate_up); free_dm(ly.mlp_w1); free_dm(ly.mlp_w3); free_dm(ly.mlp_w2);
        free_dm(ly.moe_router); free_ptr_on(device_id, ly.d_expert_bias);
        free_dm(ly.moe_gate_up); free_dm(ly.moe_down);
    }
    layers.clear();
    free_dm(tok_emb);
    free_ptr_on(device_id, d_final_norm);
    free_dm(lm_head);
    codebooks.free(device_id);
    if (stream) { (void)hipSetDevice(device_id); (void)hipStreamDestroy(stream); stream = nullptr; }
    vram_bytes = 0;
}

void LfmSequenceState::allocate(const LfmConfig& cfg, int tp, int max_ctx_tokens, KVCodec kvc, int prefill_chunk) {
    free_all();
    state_id = g_lfm_state_id.fetch_add(1);
    tp_size = tp;
    num_layers = cfg.num_hidden_layers;
    hidden_local = cfg.hidden_size / tp;
    conv_L_cache = cfg.conv_L_cache;
    cur_pos = 0;
    max_ctx = max_ctx_tokens;
    kv_codec = (kvc == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;
    layer_types = cfg.layer_types;

    int init_cap = std::min(max_ctx, std::max(16384, prefill_chunk * 2));
    kv_capacity = init_cap;
    int local_kv = cfg.num_key_value_heads / tp;
    int slide_cap = std::max(cfg.sliding_window + prefill_chunk, cfg.sliding_window * 2);

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ranks[r].kv.resize(num_layers);
        ranks[r].conv_states.assign(num_layers, nullptr);
        for (int i = 0; i < num_layers; ++i) {
            if (layer_types[i] == LfmLayerKind::CONV) {
                size_t bytes = static_cast<size_t>(hidden_local) * (conv_L_cache - 1) * sizeof(float);
                ROQ_HIP_CHECK(hipMalloc(&ranks[r].conv_states[i], bytes));
                ROQ_HIP_CHECK(hipMemset(ranks[r].conv_states[i], 0, bytes));
            } else if (layer_types[i] == LfmLayerKind::SLIDING_ATTENTION) {
                ranks[r].kv[i].allocate(slide_cap, local_kv, cfg.head_dim, kv_codec, true, cfg.sliding_window, r);
            } else {
                ranks[r].kv[i].allocate(init_cap, local_kv, cfg.head_dim, kv_codec, false, 0, r);
            }
        }
    }
}

void LfmSequenceState::reset_state() {
    cur_pos = 0;
    checkpoints.clear();
    size_t cbytes = static_cast<size_t>(hidden_local) * (conv_L_cache - 1) * sizeof(float);
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (int i = 0; i < num_layers; ++i) {
            if (ranks[r].conv_states[i]) {
                ROQ_HIP_CHECK(hipMemset(ranks[r].conv_states[i], 0, cbytes));
            }
        }
    }
}

void LfmSequenceState::save_checkpoint() {
    if (cur_pos <= 0) return;
    ConvCheckpoint ck;
    ck.pos = cur_pos;
    size_t elems = static_cast<size_t>(hidden_local) * (conv_L_cache - 1);
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ck.rank_conv[r].resize(num_layers);
        for (int i = 0; i < num_layers; ++i) {
            if (ranks[r].conv_states[i]) {
                ck.rank_conv[r][i].resize(elems);
                ROQ_HIP_CHECK(hipMemcpy(ck.rank_conv[r][i].data(), ranks[r].conv_states[i],
                                        elems * sizeof(float), hipMemcpyDeviceToHost));
            }
        }
    }
    if (checkpoints.size() >= 8) checkpoints.erase(checkpoints.begin());
    checkpoints.push_back(std::move(ck));
}

int LfmSequenceState::best_reusable_prefix(int lcp, bool /*want_mtp*/) const {
    if (cur_pos > 0 && lcp >= cur_pos) return cur_pos;
    int best = 0;
    for (const auto& ck : checkpoints) {
        if (ck.pos > best && ck.pos <= lcp) best = ck.pos;
    }
    return best;
}

bool LfmSequenceState::truncate_to(int new_pos) {
    if (new_pos == cur_pos) return true;
    if (new_pos == 0) { reset_state(); return true; }
    for (auto it = checkpoints.rbegin(); it != checkpoints.rend(); ++it) {
        if (it->pos == new_pos) {
            size_t elems = static_cast<size_t>(hidden_local) * (conv_L_cache - 1);
            for (int r = 0; r < tp_size; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                for (int i = 0; i < num_layers; ++i) {
                    if (ranks[r].conv_states[i] && !it->rank_conv[r][i].empty()) {
                        ROQ_HIP_CHECK(hipMemcpy(ranks[r].conv_states[i], it->rank_conv[r][i].data(),
                                                elems * sizeof(float), hipMemcpyHostToDevice));
                    }
                }
            }
            cur_pos = new_pos;
            return true;
        }
    }
    return false;
}

bool LfmSequenceState::ensure_capacity(int needed_tokens) {
    if (needed_tokens <= kv_capacity) return true;
    if (needed_tokens > max_ctx) return false;
    int new_cap = kv_capacity;
    while (new_cap < needed_tokens) new_cap = std::min(max_ctx, new_cap * 2);
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (int i = 0; i < num_layers; ++i) {
            if (layer_types[i] == LfmLayerKind::FULL_ATTENTION) {
                ranks[r].kv[i].grow_to(new_cap, cur_pos, r, nullptr);
            }
        }
    }
    kv_capacity = new_cap;
    return true;
}

void LfmSequenceState::free_all() {
    for (int r = 0; r < tp_size; ++r) {
        for (auto& kv : ranks[r].kv) kv.free_all(r);
        ranks[r].kv.clear();
        for (auto*& p : ranks[r].conv_states) free_ptr_on(r, p);
        ranks[r].conv_states.clear();
    }
    checkpoints.clear();
    kv_capacity = 0;
    cur_pos = 0;
}

void LfmSequenceState::debug_populate_to_pos(int pos) {
    if (!ensure_capacity(pos + 64)) {
        throw std::runtime_error("LfmSequenceState::debug_populate_to_pos exceeds max_ctx");
    }
    cur_pos = pos;
}

// ============================================================================
// LfmEngine Loading (ROQ & BF16 Reference)
// ============================================================================
void LfmEngine::free_all() {
    if (!loaded_) return;
    destroy_decode_graphs();
    lora_reg_.clear_all();
    lfm3_vision_.free_all();
    lfm3_audio_.free_all();
    lfm3_speech_.free_all();
    siglip2_vision_.free_all();
    if (tp_size_ == 2) {
        runner_.stop();
        comm_.destroy();
    }
    for (int r = 0; r < tp_size_; ++r) ranks_[r].free_all();
    loaded_ = false;
}

void LfmEngine::load_bf16_reference(const std::string& model_dir, int tp_size,
                                    int max_ctx, int max_prefill_chunk) {
    free_all();
    cfg_ = LfmConfig::from_json_file(model_dir + "/config.json");
    tp_size_ = std::clamp(tp_size, 1, 2);
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = KVCodec::BF16;

    SafeTensorsDir st(model_dir);
    std::string pfx = st.has_tensor("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";

    // Auto-verify actual FFN intermediate size from tensor 0 (handles any LFM2 auto-adjust edge case)
    if (st.has_tensor(pfx + "layers.0.feed_forward.w1.weight")) {
        cfg_.intermediate_size = static_cast<int>(st.info(pfx + "layers.0.feed_forward.w1.weight").shape[0]);
    }

    int H = cfg_.hidden_size;
    int H_local = H / tp_size_;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int hd = cfg_.head_dim;
    int I_local = cfg_.intermediate_size / tp_size_;
    int v_split = (tp_size_ == 2) ? ((cfg_.vocab_size / 2) & ~127) : cfg_.vocab_size;

    CodebookBundle cb_host = build_universal_codebooks();
    for (int r = 0; r < tp_size_; ++r) {
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamCreate(&rs.stream));
        rs.codebooks.upload(cb_host, r);

        // Embeddings + LM head (tied or separate)
        rs.tok_emb = load_bf16_rows_lfm(st, pfx + "embed_tokens.weight", 0, cfg_.vocab_size, H, r, rs.vram_bytes);
        auto fn = st.read_as_fp32(pfx + "embedding_norm.weight");
        rs.d_final_norm = upload_fp32_lfm(fn.data(), H, r, rs.vram_bytes);

        rs.vocab_start = (r == 0) ? 0 : v_split;
        rs.vocab_count = (tp_size_ == 1) ? cfg_.vocab_size : ((r == 0) ? v_split : (cfg_.vocab_size - v_split));
        std::string lm_name = (!cfg_.tie_word_embeddings && st.has_tensor("lm_head.weight"))
                              ? "lm_head.weight" : (pfx + "embed_tokens.weight");
        rs.lm_head = load_bf16_rows_lfm(st, lm_name, rs.vocab_start, rs.vocab_count, H, r, rs.vram_bytes);

        rs.layers.resize(cfg_.num_hidden_layers);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            auto& ly = rs.layers[i];
            std::string lp = pfx + "layers." + std::to_string(i) + ".";
            ly.kind = cfg_.layer_types[i];
            ly.is_moe = cfg_.is_moe_layer(i);
            ly.has_sandwich = cfg_.use_sandwich_norm && st.has_tensor(lp + "post_operator_norm.weight");
            ly.has_attn_gate = (ly.kind != LfmLayerKind::CONV) && st.has_tensor(lp + "self_attn.gate_proj.weight");
            ly.rope_theta = (ly.kind == LfmLayerKind::SLIDING_ATTENTION) ? cfg_.sliding_rope_theta : cfg_.full_rope_theta;
            ly.rope_angles = (ly.kind == LfmLayerKind::SLIDING_ATTENTION) ? cfg_.sliding_rope_angles() : cfg_.full_rope_angles();

            auto on = st.read_as_fp32(lp + "operator_norm.weight");
            ly.d_op_norm = upload_fp32_lfm(on.data(), H, r, rs.vram_bytes);
            auto ffn = st.read_as_fp32(lp + "ffn_norm.weight");
            ly.d_ffn_norm = upload_fp32_lfm(ffn.data(), H, r, rs.vram_bytes);
            if (ly.has_sandwich) {
                auto pon = st.read_as_fp32(lp + "post_operator_norm.weight");
                ly.d_post_op_norm = upload_fp32_lfm(pon.data(), H, r, rs.vram_bytes);
                auto pfn = st.read_as_fp32(lp + "post_ffn_norm.weight");
                ly.d_post_ffn_norm = upload_fp32_lfm(pfn.data(), H, r, rs.vram_bytes);
            }

            if (ly.kind == LfmLayerKind::CONV) {
                ly.conv_in_proj = load_bf16_shortconv_in_lfm(st, lp + "conv.in_proj.weight", H, r, tp_size_, r, rs.vram_bytes);
                auto cw = st.read_as_fp32(lp + "conv.conv.weight"); // [H, 1, K]
                ly.d_conv_w = upload_fp32_lfm(cw.data() + static_cast<size_t>(r * H_local) * cfg_.conv_L_cache,
                                              static_cast<size_t>(H_local) * cfg_.conv_L_cache, r, rs.vram_bytes);
                if (cfg_.conv_bias && st.has_tensor(lp + "conv.conv.bias")) {
                    auto cb = st.read_as_fp32(lp + "conv.conv.bias");
                    ly.d_conv_b = upload_fp32_lfm(cb.data() + r * H_local, H_local, r, rs.vram_bytes);
                }
                ly.conv_out_proj = load_bf16_cols_lfm(st, lp + "conv.out_proj.weight", H, H, r * H_local, H_local, r, rs.vram_bytes);
            } else {
                ly.q_proj = load_bf16_rows_lfm(st, lp + "self_attn.q_proj.weight", r * local_q * hd, local_q * hd, H, r, rs.vram_bytes);
                ly.k_proj = load_bf16_rows_lfm(st, lp + "self_attn.k_proj.weight", r * local_kv * hd, local_kv * hd, H, r, rs.vram_bytes);
                ly.v_proj = load_bf16_rows_lfm(st, lp + "self_attn.v_proj.weight", r * local_kv * hd, local_kv * hd, H, r, rs.vram_bytes);
                std::string qn_k = st.has_tensor(lp + "self_attn.q_norm.weight") ? "self_attn.q_norm.weight" : "self_attn.q_layernorm.weight";
                std::string kn_k = st.has_tensor(lp + "self_attn.k_norm.weight") ? "self_attn.k_norm.weight" : "self_attn.k_layernorm.weight";
                std::string op_k = st.has_tensor(lp + "self_attn.o_proj.weight") ? "self_attn.o_proj.weight" : "self_attn.out_proj.weight";
                auto qn = st.read_as_fp32(lp + qn_k);
                auto kn = st.read_as_fp32(lp + kn_k);
                ly.d_q_norm = upload_fp32_lfm(qn.data(), hd, r, rs.vram_bytes);
                ly.d_k_norm = upload_fp32_lfm(kn.data(), hd, r, rs.vram_bytes);
                if (ly.has_attn_gate) {
                    ly.gate_proj = load_bf16_rows_lfm(st, lp + "self_attn.gate_proj.weight", r * local_q, local_q, H, r, rs.vram_bytes);
                }
                ly.o_proj = load_bf16_cols_lfm(st, lp + op_k, H, cfg_.num_attention_heads * hd,
                                              r * local_q * hd, local_q * hd, r, rs.vram_bytes);
            }

            if (ly.is_moe) {
                int E = cfg_.num_experts;
                int Im = cfg_.moe_intermediate_size;
                int Im_local = Im / tp_size_;
                ly.moe_router = load_bf16_rows_lfm(st, lp + "feed_forward.gate.weight", 0, E, H, r, rs.vram_bytes);
                if (cfg_.use_expert_bias && st.has_tensor(lp + "feed_forward.expert_bias")) {
                    auto eb = st.read_as_fp32(lp + "feed_forward.expert_bias");
                    ly.d_expert_bias = upload_fp32_lfm(eb.data(), E, r, rs.vram_bytes);
                }
                // Stack experts [E, 2*Im_local, H] and [E, H, Im_local] in BF16
                std::vector<uint16_t> gu_stack(static_cast<size_t>(E) * 2 * Im_local * H);
                std::vector<uint16_t> dn_stack(static_cast<size_t>(E) * H * Im_local);
                for (int e = 0; e < E; ++e) {
                    std::string ep = lp + "feed_forward.experts." + std::to_string(e) + ".";
                    auto w1 = st.read_as_bf16(ep + "w1.weight");
                    auto w3 = st.read_as_bf16(ep + "w3.weight");
                    auto w2 = st.read_as_bf16(ep + "w2.weight");
                    uint16_t* dst_gu = gu_stack.data() + static_cast<size_t>(e) * 2 * Im_local * H;
                    std::memcpy(dst_gu, w1.data() + static_cast<size_t>(r * Im_local) * H, static_cast<size_t>(Im_local) * H * 2);
                    std::memcpy(dst_gu + static_cast<size_t>(Im_local) * H,
                                w3.data() + static_cast<size_t>(r * Im_local) * H, static_cast<size_t>(Im_local) * H * 2);
                    uint16_t* dst_dn = dn_stack.data() + static_cast<size_t>(e) * H * Im_local;
                    for (int row = 0; row < H; ++row) {
                        std::memcpy(dst_dn + static_cast<size_t>(row) * Im_local,
                                    w2.data() + static_cast<size_t>(row) * Im + r * Im_local,
                                    static_cast<size_t>(Im_local) * 2);
                    }
                }
                ly.moe_gate_up = upload_mat_lfm(gu_stack.data(), gu_stack.size() * 2, Codec::BF16, 0,
                                                2 * Im_local, H, r, rs.vram_bytes, false);
                ly.moe_down    = upload_mat_lfm(dn_stack.data(), dn_stack.size() * 2, Codec::BF16, 0,
                                                H, Im_local, r, rs.vram_bytes, false);
            } else {
                // Fuse w1 + w3 into [2*I_local, H]
                auto w1 = st.read_as_bf16(lp + "feed_forward.w1.weight");
                auto w3 = st.read_as_bf16(lp + "feed_forward.w3.weight");
                std::vector<uint16_t> gu(static_cast<size_t>(2 * I_local) * H);
                std::memcpy(gu.data(), w1.data() + static_cast<size_t>(r * I_local) * H, static_cast<size_t>(I_local) * H * 2);
                std::memcpy(gu.data() + static_cast<size_t>(I_local) * H,
                            w3.data() + static_cast<size_t>(r * I_local) * H, static_cast<size_t>(I_local) * H * 2);
                ly.mlp_gate_up = upload_mat_lfm(gu.data(), gu.size() * 2, Codec::BF16, 0, 2 * I_local, H, r, rs.vram_bytes, false);
                ly.split_mlp_gu = false;
                ly.mlp_w2 = load_bf16_cols_lfm(st, lp + "feed_forward.w2.weight", H, cfg_.intermediate_size,
                                               r * I_local, I_local, r, rs.vram_bytes);
            }
        }
        rs.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
        printf("[%s] BF16 Ref Rank %d loaded (%.2f GiB VRAM)\n",
               cfg_.model_name.c_str(), r, rs.vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    if (tp_size_ == 2) {
        comm_.init(static_cast<int>(static_cast<size_t>(max_prefill_chunk_) * H));
        runner_.start();
    }

    // Load native multimodal modules on GPU 0 if present in checkpoint
    if (cfg_.vision.present) {
        if (cfg_.vision.is_lfm3_vl && st.has_tensor("model.vision_tower.patchifier.weight")) {
            lfm3_vision_.load_from_safetensors(st, cfg_.vision, 0, false);
            printf("[%s] Vision Tower (LFM3-VL 14L) loaded (%.2f GB VRAM)\n", cfg_.model_name.c_str(), lfm3_vision_.vram_gb());
        } else if (!cfg_.vision.is_lfm3_vl && st.has_tensor("model.vision_tower.vision_model.embeddings.patch_embedding.weight")) {
            siglip2_vision_.load_from_safetensors(st, cfg_.vision, 0, false);
            printf("[%s] Vision Tower (SigLIP2 27L) loaded (%.2f GB VRAM)\n", cfg_.model_name.c_str(), siglip2_vision_.vram_gb());
        }
    }
    if (cfg_.audio_enc.present && st.has_tensor("model.audio_encoder.downsample.conv_in.weight")) {
        lfm3_audio_.load_from_safetensors(st, cfg_.audio_enc, 0, false);
        printf("[%s] Audio Encoder (17L LFM2) loaded (%.2f GB VRAM)\n", cfg_.model_name.c_str(), lfm3_audio_.vram_gb());
    }
    if (cfg_.audio_out.present && st.has_tensor("model.depth_decoder.depth_linear.weight")) {
        std::string atok_dir = (fs::path(model_dir) / "audio_tokenizer").string();
        lfm3_speech_.load_from_safetensors(st, atok_dir, cfg_.audio_out, 0);
        printf("[%s] Speech Output (DepthDec + LiquidCodec=%s) loaded (%.2f GB VRAM)\n",
               cfg_.model_name.c_str(), lfm3_speech_.has_codec() ? "ON" : "OFF", lfm3_speech_.vram_gb());
    }

    loaded_ = true;
}

void LfmEngine::load_roq(const std::string& roq_path, int tp_size,
                         KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    auto t_load0 = std::chrono::steady_clock::now();
    free_all();
    RoqReader rd(roq_path);
    cfg_ = LfmConfig::from_json_str(rd.metadata_json());
    tp_size_ = std::clamp(tp_size, 1, 2);
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = (kv_codec == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;

    // Read-Once FastIO preload (COLD: single sorted O_DIRECT io_uring sweep; WARM: cachestat mmap hit!)
    RoqFilePreloader pre;
    pre.preload(rd);
    const RoqFilePreloader* ppre = &pre;

    int H = cfg_.hidden_size;
    int H_local = H / tp_size_;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int hd = cfg_.head_dim;
    int I_local = cfg_.intermediate_size / tp_size_;
    int v_split = (tp_size_ == 2) ? ((cfg_.vocab_size / 2) & ~127) : cfg_.vocab_size;

    const std::string pfx = "model.";
    for (int r = 0; r < tp_size_; ++r) {
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamCreate(&rs.stream));
        rs.codebooks.upload(rd.codebooks(), r);

        // Embeddings (full replicated [V, H] in AoS for fast lookup) + sharded lm_head
        rs.tok_emb = load_roq_mat_lfm(rd, pfx + "embed_tokens.weight", r, tp_size_, 0, r, rs.vram_bytes, false, ppre);
        rs.d_final_norm = load_roq_vec_lfm(rd, pfx + "embedding_norm.weight", H, r, rs.vram_bytes, false, ppre);

        rs.vocab_start = (r == 0) ? 0 : v_split;
        rs.vocab_count = (tp_size_ == 1) ? cfg_.vocab_size : ((r == 0) ? v_split : (cfg_.vocab_size - v_split));
        std::string lm_name = (rd.find_tensor("lm_head.weight") != nullptr) ? "lm_head.weight" : (pfx + "embed_tokens.weight");
        const TensorEntry* te_lm = rd.find_tensor(lm_name);
        Codec lm_c = static_cast<Codec>(te_lm->codec);
        uint32_t lm_os = (te_lm->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te_lm->hadamard_seed) : 0u;
        const void* lm_ptr = pre.ptr(rd, *te_lm);
        if (tp_size_ == 1) {
            rs.lm_head = upload_mat_lfm(lm_ptr, te_lm->data_bytes, lm_c, te_lm->hadamard_seed,
                                        rs.vocab_count, H, r, rs.vram_bytes, true, lm_os);
        } else {
            auto sl = slice_roq_rows(lm_ptr, cfg_.vocab_size, H, lm_c, rs.vocab_start, rs.vocab_count);
            rs.lm_head = upload_mat_lfm(sl.data(), sl.size(), lm_c, te_lm->hadamard_seed,
                                        rs.vocab_count, H, r, rs.vram_bytes, true, lm_os);
        }

        rs.layers.resize(cfg_.num_hidden_layers);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            auto& ly = rs.layers[i];
            std::string lp = pfx + "layers." + std::to_string(i) + ".";
            ly.kind = cfg_.layer_types[i];
            ly.is_moe = cfg_.is_moe_layer(i);
            ly.has_sandwich = cfg_.use_sandwich_norm && (rd.find_tensor(lp + "post_operator_norm.weight") != nullptr);
            ly.has_attn_gate = (ly.kind != LfmLayerKind::CONV) && (rd.find_tensor(lp + "self_attn.gate_proj.weight") != nullptr);
            ly.rope_theta = (ly.kind == LfmLayerKind::SLIDING_ATTENTION) ? cfg_.sliding_rope_theta : cfg_.full_rope_theta;
            ly.rope_angles = (ly.kind == LfmLayerKind::SLIDING_ATTENTION) ? cfg_.sliding_rope_angles() : cfg_.full_rope_angles();

            ly.d_op_norm  = load_roq_vec_lfm(rd, lp + "operator_norm.weight", H, r, rs.vram_bytes, false, ppre);
            ly.d_ffn_norm = load_roq_vec_lfm(rd, lp + "ffn_norm.weight", H, r, rs.vram_bytes, false, ppre);
            if (ly.has_sandwich) {
                ly.d_post_op_norm  = load_roq_vec_lfm(rd, lp + "post_operator_norm.weight", H, r, rs.vram_bytes, false, ppre);
                ly.d_post_ffn_norm = load_roq_vec_lfm(rd, lp + "post_ffn_norm.weight", H, r, rs.vram_bytes, false, ppre);
            }

            if (ly.kind == LfmLayerKind::CONV) {
                if (tp_size_ == 1) {
                    ly.conv_in_proj = load_roq_mat_lfm(rd, lp + "conv.in_proj.weight", r, 1, 0, r, rs.vram_bytes, true, ppre);
                } else {
                    ly.conv_in_proj = load_roq_fused_lfm(rd, {
                        {lp + "conv.in_proj.weight", 0 * H + r * H_local, H_local},
                        {lp + "conv.in_proj.weight", 1 * H + r * H_local, H_local},
                        {lp + "conv.in_proj.weight", 2 * H + r * H_local, H_local},
                    }, H, r, rs.vram_bytes, ppre);
                }
                const TensorEntry* te_cw = rd.find_tensor(lp + "conv.conv.weight");
                const float* cwp = static_cast<const float*>(pre.ptr(rd, *te_cw));
                ly.d_conv_w = upload_fp32_lfm(cwp + static_cast<size_t>(r * H_local) * cfg_.conv_L_cache,
                                              static_cast<size_t>(H_local) * cfg_.conv_L_cache, r, rs.vram_bytes);
                if (const TensorEntry* te_cb = rd.find_tensor(lp + "conv.conv.bias")) {
                    const float* cbp = static_cast<const float*>(pre.ptr(rd, *te_cb));
                    ly.d_conv_b = upload_fp32_lfm(cbp + r * H_local, H_local, r, rs.vram_bytes);
                }
                ly.conv_out_proj = load_roq_mat_lfm(rd, lp + "conv.out_proj.weight", r, tp_size_, 2, r, rs.vram_bytes, true, ppre);
            } else {
                const auto* te_q = rd.find_tensor(lp + "self_attn.q_proj.weight");
                const auto* te_k = rd.find_tensor(lp + "self_attn.k_proj.weight");
                const auto* te_v = rd.find_tensor(lp + "self_attn.v_proj.weight");
                bool same_qkv = te_q && te_k && te_v &&
                                te_q->codec == te_k->codec && te_q->codec == te_v->codec &&
                                te_q->hadamard_seed == te_k->hadamard_seed && te_q->hadamard_seed == te_v->hadamard_seed &&
                                ((te_q->flags & TENSOR_FLAG_FWHT_OUT) == (te_k->flags & TENSOR_FLAG_FWHT_OUT)) &&
                                ((te_q->flags & TENSOR_FLAG_FWHT_OUT) == (te_v->flags & TENSOR_FLAG_FWHT_OUT));
                if (same_qkv) {
                    ly.has_fused_qkv = true;
                    ly.qkv_fused = load_roq_fused_lfm(rd, {
                        {lp + "self_attn.q_proj.weight", r * local_q * hd,  local_q * hd},
                        {lp + "self_attn.k_proj.weight", r * local_kv * hd, local_kv * hd},
                        {lp + "self_attn.v_proj.weight", r * local_kv * hd, local_kv * hd},
                    }, H, r, rs.vram_bytes, ppre);
                } else {
                    ly.has_fused_qkv = false;
                    ly.q_proj = load_roq_mat_lfm(rd, lp + "self_attn.q_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true, ppre);
                    ly.k_proj = load_roq_mat_lfm(rd, lp + "self_attn.k_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true, ppre);
                    ly.v_proj = load_roq_mat_lfm(rd, lp + "self_attn.v_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, true, ppre);
                }
                ly.d_q_norm = load_roq_vec_lfm(rd, lp + "self_attn.q_norm.weight", hd, r, rs.vram_bytes, false, ppre);
                ly.d_k_norm = load_roq_vec_lfm(rd, lp + "self_attn.k_norm.weight", hd, r, rs.vram_bytes, false, ppre);
                if (ly.has_attn_gate) {
                    ly.gate_proj = load_roq_mat_lfm(rd, lp + "self_attn.gate_proj.weight", r, tp_size_, 1, r, rs.vram_bytes, false, ppre);
                }
                ly.o_proj = load_roq_mat_lfm(rd, lp + "self_attn.o_proj.weight", r, tp_size_, 2, r, rs.vram_bytes, true, ppre);
            }

            if (ly.is_moe) {
                int E = cfg_.num_experts;
                int Im = cfg_.moe_intermediate_size;
                int Im_local = Im / tp_size_;
                ly.moe_router = load_roq_mat_lfm(rd, lp + "feed_forward.gate.weight", r, 1, 0, r, rs.vram_bytes, false, ppre);
                ly.d_expert_bias = load_roq_vec_lfm(rd, lp + "feed_forward.expert_bias", E, r, rs.vram_bytes, true, ppre);

                const auto* te_gu = rd.find_tensor(lp + "feed_forward.experts.gate_up_proj");
                const auto* te_dn = rd.find_tensor(lp + "feed_forward.experts.down_proj");
                Codec gu_c = static_cast<Codec>(te_gu->codec);
                Codec dn_c = static_cast<Codec>(te_dn->codec);
                uint32_t gu_os = (te_gu->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te_gu->hadamard_seed) : 0u;
                uint32_t dn_os = (te_dn->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te_dn->hadamard_seed) : 0u;
                const void* gu_ptr = pre.ptr(rd, *te_gu);
                const void* dn_ptr = pre.ptr(rd, *te_dn);
                if (gu_c == Codec::EXPERT_MIXED) {
                    Codec out_c = Codec::EXPERT_MIXED;
                    auto sl = slice_experts_gate_up(gu_ptr, E, Im, H, r, tp_size_, out_c);
                    ly.moe_gate_up = upload_mat_lfm(sl.data(), sl.size(), out_c, te_gu->hadamard_seed,
                                                    2 * Im_local, H, r, rs.vram_bytes, false, gu_os);
                } else if (tp_size_ == 1) {
                    ly.moe_gate_up = upload_mat_lfm(gu_ptr, te_gu->data_bytes, gu_c, te_gu->hadamard_seed,
                                                    2 * Im_local, H, r, rs.vram_bytes, false, gu_os);
                } else {
                    size_t per_e_src = matrix_payload_bytes(2 * Im, H, gu_c);
                    size_t per_e_dst = matrix_payload_bytes(2 * Im_local, H, gu_c);
                    std::vector<uint8_t> stacked(static_cast<size_t>(E) * per_e_dst);
                    const uint8_t* sp = static_cast<const uint8_t*>(gu_ptr);
                    for (int e = 0; e < E; ++e) {
                        const uint8_t* ep = sp + static_cast<size_t>(e) * per_e_src;
                        auto s1 = slice_roq_rows(ep, 2 * Im, H, gu_c, r * Im_local, Im_local);
                        auto s3 = slice_roq_rows(ep, 2 * Im, H, gu_c, Im + r * Im_local, Im_local);
                        // Pack s1 and s3 into single [2*Im_local, H]
                        size_t hdr1 = row_scales_padded_bytes(Im_local, gu_c);
                        size_t hdr2 = row_scales_padded_bytes(2 * Im_local, gu_c);
                        uint8_t* dp = stacked.data() + static_cast<size_t>(e) * per_e_dst;
                        if (hdr2 > 0) {
                            std::memcpy(dp, s1.data(), static_cast<size_t>(Im_local) * 4);
                            std::memcpy(dp + static_cast<size_t>(Im_local) * 4, s3.data(), static_cast<size_t>(Im_local) * 4);
                        }
                        size_t b1 = s1.size() - hdr1;
                        std::memcpy(dp + hdr2, s1.data() + hdr1, b1);
                        std::memcpy(dp + hdr2 + b1, s3.data() + hdr1, b1);
                    }
                    ly.moe_gate_up = upload_mat_lfm(stacked.data(), stacked.size(), gu_c, te_gu->hadamard_seed,
                                                    2 * Im_local, H, r, rs.vram_bytes, false, gu_os);
                }

                if (dn_c == Codec::EXPERT_MIXED) {
                    Codec out_c = Codec::EXPERT_MIXED;
                    auto sl = slice_experts_down(dn_ptr, E, H, Im, r, tp_size_, out_c);
                    ly.moe_down = upload_mat_lfm(sl.data(), sl.size(), out_c, te_dn->hadamard_seed,
                                                 H, Im_local, r, rs.vram_bytes, false, dn_os);
                } else if (tp_size_ == 1) {
                    ly.moe_down = upload_mat_lfm(dn_ptr, te_dn->data_bytes, dn_c, te_dn->hadamard_seed,
                                                 H, Im_local, r, rs.vram_bytes, false, dn_os);
                } else {
                    size_t per_e_src = matrix_payload_bytes(H, Im, dn_c);
                    size_t per_e_dst = matrix_payload_bytes(H, Im_local, dn_c);
                    std::vector<uint8_t> stacked(static_cast<size_t>(E) * per_e_dst);
                    const uint8_t* sp = static_cast<const uint8_t*>(dn_ptr);
                    for (int e = 0; e < E; ++e) {
                        auto sl = slice_roq_cols(sp + static_cast<size_t>(e) * per_e_src, H, Im, dn_c, r * Im_local, Im_local);
                        std::memcpy(stacked.data() + static_cast<size_t>(e) * per_e_dst, sl.data(), sl.size());
                    }
                    ly.moe_down = upload_mat_lfm(stacked.data(), stacked.size(), dn_c, te_dn->hadamard_seed,
                                                 H, Im_local, r, rs.vram_bytes, false, dn_os);
                }
            } else {
                const auto* te_w1 = rd.find_tensor(lp + "feed_forward.w1.weight");
                const auto* te_w3 = rd.find_tensor(lp + "feed_forward.w3.weight");
                bool same_mlp = te_w1 && te_w3 && te_w1->codec == te_w3->codec &&
                                te_w1->hadamard_seed == te_w3->hadamard_seed &&
                                ((te_w1->flags & TENSOR_FLAG_FWHT_OUT) == (te_w3->flags & TENSOR_FLAG_FWHT_OUT));
                if (same_mlp) {
                    ly.split_mlp_gu = false;
                    ly.mlp_gate_up = load_roq_fused_lfm(rd, {
                        {lp + "feed_forward.w1.weight", r * I_local, I_local},
                        {lp + "feed_forward.w3.weight", r * I_local, I_local},
                    }, H, r, rs.vram_bytes, ppre);
                } else {
                    ly.split_mlp_gu = true;
                    ly.mlp_w1 = load_roq_mat_lfm(rd, lp + "feed_forward.w1.weight", r, tp_size_, 1, r, rs.vram_bytes, true, ppre);
                    ly.mlp_w3 = load_roq_mat_lfm(rd, lp + "feed_forward.w3.weight", r, tp_size_, 1, r, rs.vram_bytes, true, ppre);
                }
                ly.mlp_w2 = load_roq_mat_lfm(rd, lp + "feed_forward.w2.weight", r, tp_size_, 2, r, rs.vram_bytes, true, ppre);
            }
        }
        rs.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
        printf("[%s] ROQ Rank %d loaded (%.2f GiB VRAM)\n",
               cfg_.model_name.c_str(), r, rs.vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    const auto st_pre = pre.stats();
    pre.release();
    double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    printf("[%s] FastIO load complete in %.2fs (%.2f GB/s %s)\n",
           cfg_.model_name.c_str(), load_sec,
           (st_pre.total_file_bytes / 1e9) / std::max(load_sec, 1e-6),
           st_pre.used_warm_cache ? "WARM-cache" : (st_pre.used_o_direct ? "COLD-uring-direct" : (st_pre.used_io_uring ? "COLD-uring" : "COLD-pread")));

    if (tp_size_ == 2) {
        comm_.init(static_cast<int>(static_cast<size_t>(max_prefill_chunk_) * H));
        runner_.start();
    }

    // Load bundled multimodal towers from .roq if packed
    const bool skip_vis = (std::getenv("ROQ_SKIP_VISION") && std::getenv("ROQ_SKIP_VISION")[0] == '1');
    if (!skip_vis && (rd.header().flags & ROQ_FLAG_HAS_VISION) && cfg_.vision.present) {
        if (cfg_.vision.is_lfm3_vl && rd.find_tensor("model.vision_tower.patchifier.weight")) {
            lfm3_vision_.load_from_roq(rd, cfg_.vision, 0);
            printf("[%s] Vision Tower (LFM3-VL ROQ-FP8M) loaded (%.2f GB VRAM)\n", cfg_.model_name.c_str(), lfm3_vision_.vram_gb());
        } else if (!cfg_.vision.is_lfm3_vl && rd.find_tensor("model.vision_tower.vision_model.embeddings.patch_embedding.weight")) {
            siglip2_vision_.load_from_roq(rd, cfg_.vision, 0);
            printf("[%s] Vision Tower (SigLIP2 ROQ-FP8M) loaded (%.2f GB VRAM)\n", cfg_.model_name.c_str(), siglip2_vision_.vram_gb());
        }
    }
    if ((rd.header().flags & ROQ_FLAG_HAS_AUDIO) && cfg_.audio_enc.present &&
        rd.find_tensor("model.audio_encoder.downsample.conv_in.weight")) {
        lfm3_audio_.load_from_roq(rd, cfg_.audio_enc, 0);
        printf("[%s] Audio Encoder (LFM3-Omni ROQ-FP8M) loaded (%.2f GB VRAM)\n", cfg_.model_name.c_str(), lfm3_audio_.vram_gb());
    }
    if ((rd.header().flags & ROQ_FLAG_HAS_AUDIO_OUT) && cfg_.audio_out.present &&
        rd.find_tensor("model.depth_decoder.depth_linear.weight")) {
        lfm3_speech_.load_from_roq(rd, cfg_.audio_out, 0);
        printf("[%s] Speech Output (DepthDec + LiquidCodec=%s) loaded (%.2f GB VRAM)\n",
               cfg_.model_name.c_str(), lfm3_speech_.has_codec() ? "ON" : "OFF", lfm3_speech_.vram_gb());
    }

    loaded_ = true;
}

bool LfmEngine::attach_vision_from_dir(const std::string& model_dir) {
    if (!loaded_ || model_dir.empty()) return has_vision();
    try {
        SafeTensorsDir st(model_dir);
        if (!has_vision() && cfg_.vision.present) {
            if (cfg_.vision.is_lfm3_vl && st.has_tensor("model.vision_tower.patchifier.weight")) {
                lfm3_vision_.load_from_safetensors(st, cfg_.vision, 0, true);
            } else if (!cfg_.vision.is_lfm3_vl && st.has_tensor("model.vision_tower.vision_model.embeddings.patch_embedding.weight")) {
                siglip2_vision_.load_from_safetensors(st, cfg_.vision, 0, true);
            }
        }
        if (!has_audio() && cfg_.audio_enc.present && st.has_tensor("model.audio_encoder.downsample.conv_in.weight")) {
            lfm3_audio_.load_from_safetensors(st, cfg_.audio_enc, 0, true);
        }
        if (!supports_audio_output() && cfg_.audio_out.present && st.has_tensor("model.depth_decoder.depth_linear.weight")) {
            std::string atok_dir = (fs::path(model_dir) / "audio_tokenizer").string();
            lfm3_speech_.load_from_safetensors(st, atok_dir, cfg_.audio_out, 0);
        }
    } catch (...) {}
    return has_vision() || has_audio();
}

ModelMetadata LfmEngine::metadata() const {
    ModelMetadata m;
    bool is3 = loaded_ ? cfg_.is_lfm3 : default_is_lfm3_;
    m.arch = is3 ? ModelArch::LFM3 : ModelArch::LFM2;
    m.arch_name = is3 ? "lfm3" : "lfm2";
    m.model_name = cfg_.model_name;
    m.vocab_size = cfg_.vocab_size;
    m.hidden_size = cfg_.hidden_size;
    m.num_layers = cfg_.num_hidden_layers;
    m.max_position_embeddings = max_ctx_;
    m.num_attention_heads = cfg_.num_attention_heads;
    m.num_kv_heads = cfg_.num_key_value_heads;
    m.head_dim = cfg_.head_dim;
    m.num_experts = cfg_.num_experts;
    m.experts_per_tok = cfg_.is_moe ? cfg_.num_experts_per_tok : 0;
    m.eos_token_id = cfg_.eos_token_id;
    m.im_end_token_id = cfg_.eos_token_id;
    m.has_mtp = false;
    m.has_vision = has_vision();
    m.has_audio = has_audio();
    m.has_audio_out = supports_audio_output();
    return m;
}

double LfmEngine::vram_used_gb() const {
    size_t tot = 0;
    for (int r = 0; r < tp_size_; ++r) tot += ranks_[r].vram_bytes;
    return static_cast<double>(tot) / 1e9 + lora_reg_.total_vram_gb() +
           lfm3_vision_.vram_gb() + lfm3_audio_.vram_gb() + lfm3_speech_.vram_gb() + siglip2_vision_.vram_gb();
}

int LfmEngine::load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale) {
    LoraAdapterHost host;
    host.load(adapter_path);

    LoraRegistry::Adapter ad;
    ad.name = name;
    ad.path = adapter_path;
    ad.default_scale = default_scale;
    ad.max_rank = host.max_rank();
    ad.total_adapter_modules = static_cast<int>(host.num_projections());

    int matched_logical = 0;
    const int H = cfg_.hidden_size;
    const int H_local = H / tp_size_;
    const int q_loc  = (cfg_.num_attention_heads / tp_size_) * cfg_.head_dim;
    const int kv_loc = (cfg_.num_key_value_heads / tp_size_) * cfg_.head_dim;

    if (const auto* p_lm = host.find("lm_head")) {
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            LoraSlot s = LoraRegistry::upload_col_split(*p_lm, ranks_[r].vocab_start, ranks_[r].vocab_count, r);
            ad.vram_bytes += s.vram_bytes;
            ad.bindings.push_back({&ranks_[r].lm_head, s});
        }
    }

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string lp = "model.layers." + std::to_string(l) + ".";
        bool is_conv = (ranks_[0].layers[l].kind == LfmLayerKind::CONV);
        if (is_conv) {
            if (const auto* p_in = host.find(lp + "conv.in_proj")) {
                ++matched_logical;
                for (int r = 0; r < tp_size_; ++r) {
                    if (tp_size_ == 1) {
                        LoraSlot s = LoraRegistry::upload_full(*p_in, r);
                        ad.vram_bytes += s.vram_bytes;
                        ad.bindings.push_back({&ranks_[r].layers[l].conv_in_proj, s});
                    } else {
                        // LFM ShortConv conv.in_proj [3*H, H] splits as [B_r, C_r, x_r] per rank
                        LoraProjection sl = *p_in;
                        sl.rows = 3 * H_local;
                        sl.b_bf16.resize(static_cast<size_t>(3 * H_local) * p_in->rank);
                        if (!p_in->bias_fp32.empty()) sl.bias_fp32.resize(3 * H_local);
                        const size_t rk = static_cast<size_t>(p_in->rank);
                        for (int seg = 0; seg < 3; ++seg) {
                            std::memcpy(sl.b_bf16.data() + static_cast<size_t>(seg * H_local) * rk,
                                        p_in->b_bf16.data() + static_cast<size_t>(seg * H + r * H_local) * rk,
                                        static_cast<size_t>(H_local) * rk * sizeof(uint16_t));
                            if (!p_in->bias_fp32.empty()) {
                                std::memcpy(sl.bias_fp32.data() + seg * H_local,
                                            p_in->bias_fp32.data() + seg * H + r * H_local,
                                            static_cast<size_t>(H_local) * sizeof(float));
                            }
                        }
                        LoraSlot s = LoraRegistry::upload_full(sl, r);
                        ad.vram_bytes += s.vram_bytes;
                        ad.bindings.push_back({&ranks_[r].layers[l].conv_in_proj, s});
                    }
                }
            }
            if (const auto* p_out = host.find(lp + "conv.out_proj")) {
                ++matched_logical;
                for (int r = 0; r < tp_size_; ++r) {
                    LoraSlot s = LoraRegistry::upload_row_split(*p_out, r * H_local, H_local, r);
                    ad.vram_bytes += s.vram_bytes;
                    ad.bindings.push_back({&ranks_[r].layers[l].conv_out_proj, s});
                }
            }
        } else {
            const auto* pq = host.find(lp + "self_attn.q_proj");
            const auto* pk = host.find(lp + "self_attn.k_proj");
            const auto* pv = host.find(lp + "self_attn.v_proj");
            const auto* po = host.find_any({lp + "self_attn.o_proj", lp + "self_attn.out_proj"});
            const auto* pg = ranks_[0].layers[l].has_attn_gate ? host.find(lp + "self_attn.gate_proj") : nullptr;
            if (pq) ++matched_logical;
            if (pk) ++matched_logical;
            if (pv) ++matched_logical;
            if (po) ++matched_logical;
            if (pg) ++matched_logical;
            for (int r = 0; r < tp_size_; ++r) {
                auto& ly = ranks_[r].layers[l];
                if (ly.has_fused_qkv) {
                    if (pq || pk || pv) {
                        LoraSlot s = LoraRegistry::upload_segments_col_split(
                            {pq, pk, pv}, {r * q_loc, r * kv_loc, r * kv_loc}, {q_loc, kv_loc, kv_loc}, r);
                        if (s.d_A) { ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.qkv_fused, s}); }
                    }
                } else {
                    if (pq) { LoraSlot s = LoraRegistry::upload_col_split(*pq, r * q_loc, q_loc, r); ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.q_proj, s}); }
                    if (pk) { LoraSlot s = LoraRegistry::upload_col_split(*pk, r * kv_loc, kv_loc, r); ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.k_proj, s}); }
                    if (pv) { LoraSlot s = LoraRegistry::upload_col_split(*pv, r * kv_loc, kv_loc, r); ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.v_proj, s}); }
                }
                if (pg && ly.gate_proj.d_ptr) {
                    LoraSlot s = LoraRegistry::upload_col_split(*pg, r * ly.gate_proj.rows, ly.gate_proj.rows, r);
                    ad.vram_bytes += s.vram_bytes;
                    ad.bindings.push_back({&ly.gate_proj, s});
                }
                if (po) {
                    LoraSlot s = LoraRegistry::upload_row_split(*po, r * q_loc, q_loc, r);
                    ad.vram_bytes += s.vram_bytes;
                    ad.bindings.push_back({&ly.o_proj, s});
                }
            }
        }

        if (!ranks_[0].layers[l].is_moe) {
            const auto* pw1 = host.find_any({lp + "feed_forward.w1", lp + "mlp.gate_proj"});
            const auto* pw3 = host.find_any({lp + "feed_forward.w3", lp + "mlp.up_proj"});
            const auto* pw2 = host.find_any({lp + "feed_forward.w2", lp + "mlp.down_proj"});
            if (pw1) ++matched_logical;
            if (pw3) ++matched_logical;
            if (pw2) ++matched_logical;
            const int I_loc = cfg_.intermediate_size / tp_size_;
            for (int r = 0; r < tp_size_; ++r) {
                auto& ly = ranks_[r].layers[l];
                if (ly.mlp_gate_up.d_ptr) {
                    if (pw1 || pw3) {
                        LoraSlot s = LoraRegistry::upload_segments_col_split({pw1, pw3}, {r * I_loc, r * I_loc}, {I_loc, I_loc}, r);
                        if (s.d_A) { ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_gate_up, s}); }
                    }
                } else {
                    if (pw1) { LoraSlot s = LoraRegistry::upload_col_split(*pw1, r * I_loc, I_loc, r); ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_w1, s}); }
                    if (pw3) { LoraSlot s = LoraRegistry::upload_col_split(*pw3, r * I_loc, I_loc, r); ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_w3, s}); }
                }
                if (pw2) {
                    LoraSlot s = LoraRegistry::upload_row_split(*pw2, r * I_loc, I_loc, r);
                    ad.vram_bytes += s.vram_bytes;
                    ad.bindings.push_back({&ly.mlp_w2, s});
                }
            }
        }
    }

    ad.matched_modules = matched_logical;
    const double mb = static_cast<double>(ad.vram_bytes) / (1024.0 * 1024.0);
    const int tot_mods = ad.total_adapter_modules;
    const int max_r = ad.max_rank;
    lora_reg_.register_adapter(std::move(ad));
    printf("[LFM][LoRA] Loaded '%s' from %s (%d/%d modules matched, max_rank=%d, %.1f MB VRAM across TP=%d)\n",
           name.c_str(), adapter_path.c_str(), matched_logical, tot_mods, max_r, mb, tp_size_);
    return matched_logical;
}

bool LfmEngine::set_active_lora(const std::string& name, float scale_mul) {
    if (lora_reg_.active_name() == name && std::fabs(lora_reg_.active_scale() - scale_mul) < 1e-6f) {
        return true;
    }
    if (!lora_reg_.set_active(name, scale_mul)) return false;
    destroy_decode_graphs();
    return true;
}

double LfmEngine::estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const {
    int n_global = cfg_.num_full_attn_layers();
    int n_slide  = cfg_.num_sliding_attn_layers();
    double elem_b = (kvc == KVCodec::BF16) ? 2.0 : 1.015625;
    double global_b = static_cast<double>(n_global) * 2.0 * target_ctx * cfg_.num_key_value_heads * cfg_.head_dim * elem_b;
    double slide_b  = static_cast<double>(n_slide)  * 2.0 * (cfg_.sliding_window * 2) * cfg_.num_key_value_heads * cfg_.head_dim * elem_b;
    return (global_b + slide_b) / 1e9;
}

std::unique_ptr<ISequenceState> LfmEngine::create_sequence_state(int max_ctx, KVCodec kvc) {
    auto st = std::make_unique<LfmSequenceState>();
    int eff_ctx = (max_ctx > 0) ? max_ctx : max_ctx_;
    st->allocate(cfg_, tp_size_, eff_ctx, (kvc == KVCodec::BF16) ? KVCodec::BF16 : kv_codec_, max_prefill_chunk_);
    return st;
}

bool LfmEngine::is_suppressed_text_token(int32_t tok) const {
    if (!cfg_.is_lfm3) return false;
    if (cfg_.vision.present && (tok == cfg_.vision.image_token_id || tok == cfg_.vision.video_token_id)) return true;
    if (cfg_.audio_enc.present && tok == cfg_.audio_enc.audio_token_id) return true;
    if (cfg_.audio_out.present &&
        (tok == cfg_.audio_out.audio_out_token_id ||
         tok == cfg_.audio_out.audio_start_token_id ||
         tok == cfg_.audio_out.mixed_start_token_id)) return true;
    return false;
}

// ============================================================================
// Core Forward / Decode Execution
// ============================================================================
void LfmEngine::run_linear(int r, const float* d_x, const DeviceMatrix& W, float* d_y, int T, bool accumulate) {
    auto& rs = ranks_[r];
    auto add_lora = [&]() {
        if (W.lora) launch_lora_add(d_x, *W.lora, d_y, T, W.rows, 0, rs.stream);
    };
    if (W.codec == Codec::BF16) {
        launch_bf16_linear(d_x, static_cast<const uint16_t*>(W.d_ptr), d_y, T, W.rows, W.cols, rs.stream, accumulate);
        add_lora();
        return;
    }
    if (is_ft_codec(W.codec)) {
        launch_roq_ft_linear(d_x, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.stream,
                             accumulate, W.hadamard_seed, W.out_fwht_seed, false);
        add_lora();
        return;
    }
    const float* x_in = d_x;
    if (W.hadamard_seed != 0 && (T > 8 || W.codec == Codec::ROQ_FP8M || W.codec == Codec::ROQ_MXFP4 || W.codec == Codec::ROQ_NVFP4)) {
        launch_fwht128_rademacher(d_x, rs.scratch.d_x_rot, T, W.cols, W.hadamard_seed, false, rs.stream);
        x_in = rs.scratch.d_x_rot;
    }
    if (T >= 7) {
        launch_roq_gemm_wmma(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks,
                             rs.stream, accumulate, W.is_soa, false, 0.0f, W.out_fwht_seed);
    } else {
        uint32_t inline_seed = (x_in == d_x) ? W.hadamard_seed : 0u;
        launch_roq_gemv(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks,
                        rs.stream, accumulate, inline_seed, 0.0f, W.is_soa, W.out_fwht_seed);
    }
    add_lora();
}

void LfmEngine::run_layer_rank(int r, int i, LfmSequenceState& st, int T, int start_pos,
                               const int32_t* d_pos_ptr, bool is_decode_single) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    const auto& ly = rs.layers[i];
    const int H = cfg_.hidden_size;
    const int H_local = H / tp_size_;
    const int local_q = cfg_.num_attention_heads / tp_size_;
    const int local_kv = cfg_.num_key_value_heads / tp_size_;
    const int hd = cfg_.head_dim;

    // 1. Operator sub-block (ShortConv OR GQA Attention)
    launch_lfm_rmsnorm(sc.d_res, ly.d_op_norm, sc.d_norm, T, H, cfg_.norm_eps, rs.stream);

    if (ly.kind == LfmLayerKind::CONV) {
        run_linear(r, sc.d_norm, ly.conv_in_proj, sc.d_bcx, T, false);
        if (is_decode_single) {
            launch_lfm_shortconv_decode(sc.d_bcx, ly.d_conv_w, ly.d_conv_b,
                                        st.ranks[r].conv_states[i], sc.d_op_mid,
                                        H_local, cfg_.conv_L_cache, rs.stream);
        } else {
            launch_lfm_shortconv_prefill(sc.d_bcx, ly.d_conv_w, ly.d_conv_b,
                                         st.ranks[r].conv_states[i], sc.d_op_mid,
                                         T, H_local, cfg_.conv_L_cache, rs.stream);
        }
        run_linear(r, sc.d_op_mid, ly.conv_out_proj, sc.d_sub_out, T, false);
    } else {
        int q_dim = local_q * hd;
        int kv_dim = local_kv * hd;
        float* d_q = sc.d_bcx;
        float* d_k = sc.d_bcx + static_cast<size_t>(T) * q_dim;
        float* d_v = d_k + static_cast<size_t>(T) * kv_dim;
        if (ly.has_fused_qkv && T == 1) {
            run_linear(r, sc.d_norm, ly.qkv_fused, sc.d_bcx, 1, false);
        } else if (ly.has_fused_qkv) {
            // Zero-copy strided QKV: compute [T, q_dim + 2*kv_dim] into d_mlp_gu and read directly
            // inside lfm_qk_rope_kv_write_strided (eliminates 3x hipMemcpy2DAsync per attention layer!)
            run_linear(r, sc.d_norm, ly.qkv_fused, sc.d_mlp_gu, T, false);
        } else {
            run_linear(r, sc.d_norm, ly.q_proj, d_q, T, false);
            run_linear(r, sc.d_norm, ly.k_proj, d_k, T, false);
            run_linear(r, sc.d_norm, ly.v_proj, d_v, T, false);
        }

        const float* d_gate_ptr = nullptr;
        if (ly.has_attn_gate) {
            run_linear(r, sc.d_norm, ly.gate_proj, sc.d_attn_gate, T, false);
            d_gate_ptr = sc.d_attn_gate;
        }

        auto& kv = st.ranks[r].kv[i];
        bool is_slide = (ly.kind == LfmLayerKind::SLIDING_ATTENTION);
        int win = is_slide ? cfg_.sliding_window : 0;
        if (ly.has_fused_qkv && T > 1) {
            launch_lfm_qk_rope_kv_write_strided(sc.d_mlp_gu, d_q, ly.d_q_norm, ly.d_k_norm,
                                                kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                                T, start_pos, local_q, local_kv, hd,
                                                kv.capacity, is_slide, kv.kv_codec,
                                                cfg_.norm_eps, ly.rope_theta, ly.rope_angles, rs.stream);
        } else {
            launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                        kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                        T, start_pos, d_pos_ptr, local_q, local_kv, hd,
                                        kv.capacity, is_slide, kv.kv_codec,
                                        cfg_.norm_eps, ly.rope_theta, ly.rope_angles, rs.stream);
        }

        if (is_decode_single) {
            launch_lfm_gqa_decode(d_q, kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                  d_gate_ptr, sc.d_attn_split, sc.d_op_mid,
                                  start_pos, d_pos_ptr, local_q, local_kv, hd,
                                  kv.capacity, win, kv.kv_codec, rs.stream);
        } else {
            launch_lfm_gqa_prefill(d_q, kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                   d_gate_ptr, sc.d_op_mid,
                                   T, start_pos, local_q, local_kv, hd,
                                   kv.capacity, win, kv.kv_codec, rs.stream);
        }
        run_linear(r, sc.d_op_mid, ly.o_proj, sc.d_sub_out, T, false);
    }

    if (tp_size_ == 2) {
        comm_.allreduce_sum(r, sc.d_sub_out, T * H, rs.stream);
    }
    if (ly.has_sandwich) {
        launch_lfm_rmsnorm_add(sc.d_res, sc.d_sub_out, ly.d_post_op_norm, T, H, cfg_.norm_eps, rs.stream);
    } else {
        launch_lfm_residual_add(sc.d_res, sc.d_sub_out, T * H, rs.stream);
    }

    // 2. FFN / MoE sub-block
    launch_lfm_rmsnorm(sc.d_res, ly.d_ffn_norm, sc.d_norm, T, H, cfg_.norm_eps, rs.stream);

    if (ly.is_moe) {
        int E = cfg_.num_experts;
        int K = cfg_.num_experts_per_tok;
        int Im_local = cfg_.moe_intermediate_size / tp_size_;
        run_linear(r, sc.d_norm, ly.moe_router, sc.d_moe_logits, T, false);
        launch_lfm2_moe_route(sc.d_moe_logits, ly.d_expert_bias, sc.d_topk_idx, sc.d_topk_w,
                              T, E, K, cfg_.use_expert_bias, cfg_.norm_topk_prob,
                              cfg_.routed_scaling_factor, rs.stream);
        if (is_ft_codec(ly.moe_gate_up.codec)) {
            launch_roq_ft_moe_forward(sc.d_norm, sc.d_topk_idx, sc.d_topk_w,
                                      ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                      ly.moe_gate_up.codec, ly.moe_down.codec,
                                      ly.moe_gate_up.hadamard_seed, ly.moe_gate_up.out_fwht_seed,
                                      ly.moe_down.hadamard_seed, ly.moe_down.out_fwht_seed,
                                      sc.d_mlp_act, sc.d_sub_out,
                                      T, H, Im_local, H, 0, E, K,
                                      FtMoeAct::SWIGLU, 0.0f, 0.0f, false, rs.stream);
        } else {
            const float* x_in = sc.d_norm;
            if (ly.moe_gate_up.hadamard_seed != 0) {
                launch_fwht128_rademacher(sc.d_norm, sc.d_x_rot, T, H, ly.moe_gate_up.hadamard_seed, false, rs.stream);
                x_in = sc.d_x_rot;
            }
            launch_roq_moe_forward(x_in, sc.d_topk_idx, sc.d_topk_w,
                                   ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                   ly.moe_gate_up.codec, ly.moe_down.codec,
                                   ly.moe_down.hadamard_seed,
                                   sc.d_sub_out, sc.d_mlp_act,
                                   T, H, Im_local, E, K, rs.codebooks, rs.stream, false);
        }
    } else {
        int I_local = cfg_.intermediate_size / tp_size_;
        if (!ly.split_mlp_gu) {
            run_linear(r, sc.d_norm, ly.mlp_gate_up, sc.d_mlp_gu, T, false);
            launch_lfm_swiglu_packed(sc.d_mlp_gu, sc.d_mlp_act, T, I_local, rs.stream);
        } else {
            run_linear(r, sc.d_norm, ly.mlp_w1, sc.d_mlp_gu, T, false);
            run_linear(r, sc.d_norm, ly.mlp_w3, sc.d_mlp_act, T, false);
            launch_swiglu_mul(sc.d_mlp_gu, sc.d_mlp_act, sc.d_mlp_act, T * I_local, rs.stream);
        }
        run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, T, false);
    }

    if (tp_size_ == 2) {
        comm_.allreduce_sum(r, sc.d_sub_out, T * H, rs.stream);
    }
    if (ly.has_sandwich) {
        launch_lfm_rmsnorm_add(sc.d_res, sc.d_sub_out, ly.d_post_ffn_norm, T, H, cfg_.norm_eps, rs.stream);
    } else {
        launch_lfm_residual_add(sc.d_res, sc.d_sub_out, T * H, rs.stream);
    }
}

void LfmEngine::forward_chunk(const std::vector<int32_t>& tokens, LfmSequenceState& st,
                              std::vector<float>* out_logits, bool return_all_logits,
                              int32_t* out_greedy_tok, const float* h_override_embed) {
    const int T = static_cast<int>(tokens.size());
    const int start_pos = st.cur_pos;
    const int H = cfg_.hidden_size;
    if (!st.ensure_capacity(start_pos + T + 64)) {
        throw std::runtime_error("LFM sequence exceeded max_ctx");
    }

    // Collect multimodal injections falling inside [start_pos, start_pos + T)
    std::vector<float> chunk_mm_emb;
    std::vector<int32_t> chunk_mm_idx;
    if (mm_prompt_embeds_ && mm_prompt_pos_) {
        for (size_t k = 0; k < mm_prompt_pos_->size(); ++k) {
            int p = (*mm_prompt_pos_)[k];
            if (p >= start_pos && p < start_pos + T) {
                chunk_mm_idx.push_back(p - start_pos);
                const float* src = mm_prompt_embeds_->data() + k * H;
                chunk_mm_emb.insert(chunk_mm_emb.end(), src, src + H);
            }
        }
    }

    float h_max_val[2] = {-1e30f, -1e30f};
    int32_t h_max_idx[2] = {0, 0};

    auto run_rank = [&](int r) {
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        ROQ_HIP_CHECK(hipSetDevice(r));

        if (h_override_embed != nullptr) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_res, h_override_embed,
                                         static_cast<size_t>(T) * H * sizeof(float),
                                         hipMemcpyHostToDevice, rs.stream));
        } else {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), T * sizeof(int32_t),
                                         hipMemcpyHostToDevice, rs.stream));
            if (is_ft_codec(rs.tok_emb.codec)) {
                launch_ft_embed_lookup(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec,
                                       cfg_.vocab_size, sc.d_res, T, H, rs.tok_emb.hadamard_seed, rs.stream);
            } else {
                launch_embed_lookup_repeat_hc(rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.tok_emb.hadamard_seed,
                                              sc.d_tokens, sc.d_res, T, H, 1, rs.codebooks, rs.stream, cfg_.vocab_size);
            }
        }

        if (!chunk_mm_idx.empty()) {
            float* d_mm = nullptr;
            int32_t* d_idx = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_mm, chunk_mm_emb.size() * sizeof(float)));
            ROQ_HIP_CHECK(hipMalloc(&d_idx, chunk_mm_idx.size() * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemcpyAsync(d_mm, chunk_mm_emb.data(), chunk_mm_emb.size() * sizeof(float), hipMemcpyHostToDevice, rs.stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(d_idx, chunk_mm_idx.data(), chunk_mm_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
            launch_lfm_scatter_embeds(sc.d_res, d_mm, d_idx, static_cast<int>(chunk_mm_idx.size()), H, rs.stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));
            (void)hipFree(d_mm);
            (void)hipFree(d_idx);
        }

        const int L = cfg_.num_hidden_layers;
        const int H_local = H / tp_size_;
        const int local_q = cfg_.num_attention_heads / tp_size_;
        const int local_kv = cfg_.num_key_value_heads / tp_size_;
        const int hd = cfg_.head_dim;
        const int I_local = cfg_.intermediate_size / tp_size_;
        const bool can_fuse_pf = ((H & 127) == 0 && H <= 16384 && !lora_reg_.has_active());

        if (!can_fuse_pf) {
            for (int i = 0; i < L; ++i) {
                run_layer_rank(r, i, st, T, start_pos, nullptr, false);
            }
        } else {
            int8_t* d_xi8 = nullptr;
            float*  d_xsc = nullptr;
            float*  d_xsm = nullptr;
            const size_t moe_e = (cfg_.num_experts > 0)
                ? static_cast<size_t>(T) * cfg_.num_experts_per_tok * (cfg_.moe_intermediate_size / tp_size_)
                : 0;
            const size_t moe_r = (cfg_.num_experts > 0)
                ? static_cast<size_t>(T) * cfg_.num_experts_per_tok
                : 0;
            get_ft_act_scratch_ptrs(r, std::max(static_cast<size_t>(T) * static_cast<size_t>(std::max(H, I_local)), moe_e),
                                    std::max(static_cast<size_t>(T), moe_r), d_xi8, d_xsc, d_xsm);

            auto op_quant_info = [&](int li, bool& use_ft, bool& need_fp32, uint32_t& seed) {
                const auto& ly = rs.layers[li];
                if (ly.kind == LfmLayerKind::CONV) {
                    use_ft = is_ft_codec(ly.conv_in_proj.codec);
                    need_fp32 = !use_ft;
                    seed = ly.conv_in_proj.hadamard_seed;
                } else {
                    use_ft = ly.has_fused_qkv && is_ft_codec(ly.qkv_fused.codec);
                    need_fp32 = !use_ft || ly.has_attn_gate;
                    seed = ly.qkv_fused.hadamard_seed;
                }
            };

            bool op_ft = false, op_fp32 = true;
            uint32_t op_seed = 0;
            op_quant_info(0, op_ft, op_fp32, op_seed);
            launch_lfm_rmsnorm_ft_quant_i8(sc.d_res, rs.layers[0].d_op_norm,
                                           op_fp32 ? sc.d_norm : nullptr,
                                           op_ft ? d_xi8 : nullptr, d_xsc, d_xsm,
                                           T, H, cfg_.norm_eps, op_seed, rs.stream);

            for (int i = 0; i < L; ++i) {
                const auto& ly = rs.layers[i];

                // 1. Operator sub-block (ShortConv OR GQA Attention)
                if (ly.kind == LfmLayerKind::CONV) {
                    if (op_ft) {
                        launch_roq_ft_gemm_wmma_i8(d_xi8, d_xsc, d_xsm, ly.conv_in_proj.d_ptr, sc.d_bcx,
                                                   T, ly.conv_in_proj.rows, H, ly.conv_in_proj.codec,
                                                   rs.stream, false, ly.conv_in_proj.out_fwht_seed);
                    } else {
                        run_linear(r, sc.d_norm, ly.conv_in_proj, sc.d_bcx, T, false);
                    }
                    launch_lfm_shortconv_prefill(sc.d_bcx, ly.d_conv_w, ly.d_conv_b,
                                                 st.ranks[r].conv_states[i], sc.d_op_mid,
                                                 T, H_local, cfg_.conv_L_cache, rs.stream);
                    run_linear(r, sc.d_op_mid, ly.conv_out_proj, sc.d_sub_out, T, false);
                } else {
                    int q_dim = local_q * hd;
                    int kv_dim = local_kv * hd;
                    float* d_q = sc.d_bcx;
                    float* d_k = sc.d_bcx + static_cast<size_t>(T) * q_dim;
                    float* d_v = d_k + static_cast<size_t>(T) * kv_dim;
                    if (ly.has_fused_qkv && T == 1) {
                        if (op_ft) {
                            launch_roq_ft_gemm_wmma_i8(d_xi8, d_xsc, d_xsm, ly.qkv_fused.d_ptr, sc.d_bcx,
                                                       1, ly.qkv_fused.rows, H, ly.qkv_fused.codec,
                                                       rs.stream, false, ly.qkv_fused.out_fwht_seed);
                        } else {
                            run_linear(r, sc.d_norm, ly.qkv_fused, sc.d_bcx, 1, false);
                        }
                    } else if (ly.has_fused_qkv) {
                        if (op_ft) {
                            launch_roq_ft_gemm_wmma_i8(d_xi8, d_xsc, d_xsm, ly.qkv_fused.d_ptr, sc.d_mlp_gu,
                                                       T, ly.qkv_fused.rows, H, ly.qkv_fused.codec,
                                                       rs.stream, false, ly.qkv_fused.out_fwht_seed);
                        } else {
                            run_linear(r, sc.d_norm, ly.qkv_fused, sc.d_mlp_gu, T, false);
                        }
                    } else {
                        run_linear(r, sc.d_norm, ly.q_proj, d_q, T, false);
                        run_linear(r, sc.d_norm, ly.k_proj, d_k, T, false);
                        run_linear(r, sc.d_norm, ly.v_proj, d_v, T, false);
                    }

                    const float* d_gate_ptr = nullptr;
                    if (ly.has_attn_gate) {
                        run_linear(r, sc.d_norm, ly.gate_proj, sc.d_attn_gate, T, false);
                        d_gate_ptr = sc.d_attn_gate;
                    }

                    auto& kv = st.ranks[r].kv[i];
                    bool is_slide = (ly.kind == LfmLayerKind::SLIDING_ATTENTION);
                    int win = is_slide ? cfg_.sliding_window : 0;
                    if (ly.has_fused_qkv && T > 1) {
                        launch_lfm_qk_rope_kv_write_strided(sc.d_mlp_gu, d_q, ly.d_q_norm, ly.d_k_norm,
                                                            kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                                            T, start_pos, local_q, local_kv, hd,
                                                            kv.capacity, is_slide, kv.kv_codec,
                                                            cfg_.norm_eps, ly.rope_theta, ly.rope_angles, rs.stream);
                    } else {
                        launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                                    kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                                    T, start_pos, nullptr, local_q, local_kv, hd,
                                                    kv.capacity, is_slide, kv.kv_codec,
                                                    cfg_.norm_eps, ly.rope_theta, ly.rope_angles, rs.stream);
                    }
                    launch_lfm_gqa_prefill(d_q, kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                           d_gate_ptr, sc.d_op_mid,
                                           T, start_pos, local_q, local_kv, hd,
                                           kv.capacity, win, kv.kv_codec, rs.stream);
                    run_linear(r, sc.d_op_mid, ly.o_proj, sc.d_sub_out, T, false);
                }

                if (tp_size_ == 2) {
                    comm_.allreduce_sum(r, sc.d_sub_out, T * H, rs.stream);
                }

                // Fused prefill: [post_op_norm] + res_add + ffn_norm + [INT8 quant for Dense OR MoE ROQ-FT]!
                bool moe_preq = (ly.is_moe && is_ft_codec(ly.moe_gate_up.codec) && !is_ft_codec(ly.moe_router.codec));
                bool ffn_ft = (!ly.is_moe && !ly.split_mlp_gu && is_ft_codec(ly.mlp_gate_up.codec));
                bool ffn_fp32 = !ffn_ft;
                uint32_t ffn_seed = ffn_ft ? ly.mlp_gate_up.hadamard_seed
                                  : (moe_preq ? ly.moe_gate_up.hadamard_seed : 0u);
                launch_lfm_postnorm_nextnorm_ft_quant_i8(
                    sc.d_res, sc.d_sub_out,
                    ly.has_sandwich ? ly.d_post_op_norm : nullptr,
                    ly.d_ffn_norm,
                    ffn_fp32 ? sc.d_norm : nullptr,
                    (ffn_ft || moe_preq) ? d_xi8 : nullptr, d_xsc, d_xsm,
                    T, H, cfg_.norm_eps, ffn_seed, rs.stream);

                // 2. FFN / MoE sub-block
                if (ly.is_moe) {
                    int E = cfg_.num_experts;
                    int K = cfg_.num_experts_per_tok;
                    int Im_local = cfg_.moe_intermediate_size / tp_size_;
                    run_linear(r, sc.d_norm, ly.moe_router, sc.d_moe_logits, T, false);
                    launch_lfm2_moe_route(sc.d_moe_logits, ly.d_expert_bias, sc.d_topk_idx, sc.d_topk_w,
                                          T, E, K, cfg_.use_expert_bias, cfg_.norm_topk_prob,
                                          cfg_.routed_scaling_factor, rs.stream);
                    if (moe_preq) {
                        launch_roq_ft_moe_forward_i8(d_xi8, d_xsc, d_xsm, sc.d_topk_idx, sc.d_topk_w,
                                                     ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                                     ly.moe_gate_up.codec, ly.moe_down.codec,
                                                     ly.moe_gate_up.out_fwht_seed,
                                                     ly.moe_down.hadamard_seed, ly.moe_down.out_fwht_seed,
                                                     sc.d_mlp_act, sc.d_sub_out,
                                                     T, H, Im_local, H, 0, E, K,
                                                     FtMoeAct::SWIGLU, 0.0f, 0.0f, false, rs.stream);
                    } else if (is_ft_codec(ly.moe_gate_up.codec)) {
                        launch_roq_ft_moe_forward(sc.d_norm, sc.d_topk_idx, sc.d_topk_w,
                                                  ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                                  ly.moe_gate_up.codec, ly.moe_down.codec,
                                                  ly.moe_gate_up.hadamard_seed, ly.moe_gate_up.out_fwht_seed,
                                                  ly.moe_down.hadamard_seed, ly.moe_down.out_fwht_seed,
                                                  sc.d_mlp_act, sc.d_sub_out,
                                                  T, H, Im_local, H, 0, E, K,
                                                  FtMoeAct::SWIGLU, 0.0f, 0.0f, false, rs.stream);
                    } else {
                        const float* x_in = sc.d_norm;
                        if (ly.moe_gate_up.hadamard_seed != 0) {
                            launch_fwht128_rademacher(sc.d_norm, sc.d_x_rot, T, H, ly.moe_gate_up.hadamard_seed, false, rs.stream);
                            x_in = sc.d_x_rot;
                        }
                        launch_roq_moe_forward(x_in, sc.d_topk_idx, sc.d_topk_w,
                                               ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                               ly.moe_gate_up.codec, ly.moe_down.codec,
                                               ly.moe_down.hadamard_seed,
                                               sc.d_sub_out, sc.d_mlp_act,
                                               T, H, Im_local, E, K, rs.codebooks, rs.stream, false);
                    }
                } else {
                    if (ffn_ft) {
                        launch_roq_ft_gemm_wmma_i8(d_xi8, d_xsc, d_xsm, ly.mlp_gate_up.d_ptr, sc.d_mlp_gu,
                                                   T, 2 * I_local, H, ly.mlp_gate_up.codec,
                                                   rs.stream, false, ly.mlp_gate_up.out_fwht_seed);
                        if (is_ft_codec(ly.mlp_w2.codec) && (I_local & 127) == 0 && I_local <= 16384) {
                            // Fused SwiGLU + FWHT128 + INT8 quant (zero intermediate d_mlp_act write/read!)
                            launch_lfm_swiglu_packed_ft_quant_i8(sc.d_mlp_gu, d_xi8, d_xsc, d_xsm,
                                                                 T, I_local, ly.mlp_w2.hadamard_seed, rs.stream);
                            launch_roq_ft_gemm_wmma_i8(d_xi8, d_xsc, d_xsm, ly.mlp_w2.d_ptr, sc.d_sub_out,
                                                       T, H, I_local, ly.mlp_w2.codec,
                                                       rs.stream, false, ly.mlp_w2.out_fwht_seed);
                        } else {
                            launch_lfm_swiglu_packed(sc.d_mlp_gu, sc.d_mlp_act, T, I_local, rs.stream);
                            run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, T, false);
                        }
                    } else if (!ly.split_mlp_gu) {
                        run_linear(r, sc.d_norm, ly.mlp_gate_up, sc.d_mlp_gu, T, false);
                        launch_lfm_swiglu_packed(sc.d_mlp_gu, sc.d_mlp_act, T, I_local, rs.stream);
                        run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, T, false);
                    } else {
                        run_linear(r, sc.d_norm, ly.mlp_w1, sc.d_mlp_gu, T, false);
                        run_linear(r, sc.d_norm, ly.mlp_w3, sc.d_mlp_act, T, false);
                        launch_swiglu_mul(sc.d_mlp_gu, sc.d_mlp_act, sc.d_mlp_act, T * I_local, rs.stream);
                        run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, T, false);
                    }
                }

                if (tp_size_ == 2) {
                    comm_.allreduce_sum(r, sc.d_sub_out, T * H, rs.stream);
                }

                // Fused prefill: [post_ffn_norm] + res_add + [next layer op_norm + INT8 quant]!
                if (i + 1 < L) {
                    op_quant_info(i + 1, op_ft, op_fp32, op_seed);
                    launch_lfm_postnorm_nextnorm_ft_quant_i8(
                        sc.d_res, sc.d_sub_out,
                        ly.has_sandwich ? ly.d_post_ffn_norm : nullptr,
                        rs.layers[i + 1].d_op_norm,
                        op_fp32 ? sc.d_norm : nullptr,
                        op_ft ? d_xi8 : nullptr, d_xsc, d_xsm,
                        T, H, cfg_.norm_eps, op_seed, rs.stream);
                } else {
                    launch_lfm_postnorm_nextnorm_ft_quant_i8(
                        sc.d_res, sc.d_sub_out,
                        ly.has_sandwich ? ly.d_post_ffn_norm : nullptr,
                        nullptr, nullptr, nullptr, d_xsc, d_xsm,
                        T, H, cfg_.norm_eps, 0u, rs.stream);
                }
            }
        }

        if (out_logits || out_greedy_tok) {
            if (out_logits && return_all_logits) {
                launch_lfm_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, T, H, cfg_.norm_eps, rs.stream);
                // Chunk lm_head rows to fit sc.logits_rows_max
                for (int t0 = 0; t0 < T; t0 += sc.logits_rows_max) {
                    int tc = std::min(sc.logits_rows_max, T - t0);
                    run_linear(r, sc.d_norm + static_cast<size_t>(t0) * H, rs.lm_head, sc.d_logits, tc, false);
                    std::vector<float> tmp(static_cast<size_t>(tc) * rs.vocab_count);
                    ROQ_HIP_CHECK(hipMemcpyAsync(tmp.data(), sc.d_logits, tmp.size() * sizeof(float), hipMemcpyDeviceToHost, rs.stream));
                    ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));
                    for (int k = 0; k < tc; ++k) {
                        std::memcpy(out_logits->data() + static_cast<size_t>(t0 + k) * cfg_.vocab_size + rs.vocab_start,
                                    tmp.data() + static_cast<size_t>(k) * rs.vocab_count,
                                    static_cast<size_t>(rs.vocab_count) * sizeof(float));
                    }
                }
            } else {
                const float* d_last = sc.d_res + static_cast<size_t>(T - 1) * H;
                launch_lfm_rmsnorm(d_last, rs.d_final_norm, sc.d_norm, 1, H, cfg_.norm_eps, rs.stream);
                run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, 1, false);
                if (out_logits) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(out_logits->data() + rs.vocab_start, sc.d_logits,
                                                 static_cast<size_t>(rs.vocab_count) * sizeof(float),
                                                 hipMemcpyDeviceToHost, rs.stream));
                }
                if (out_greedy_tok) {
                    launch_argmax_fp32(sc.d_logits, rs.vocab_count, sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                       sc.d_argmax_val, sc.d_argmax_idx, rs.stream);
                    ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_val[r], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, rs.stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_idx[r], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, rs.stream));
                }
            }
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));
    };

    if (out_logits) {
        out_logits->resize(static_cast<size_t>(return_all_logits ? T : 1) * cfg_.vocab_size);
    }

    if (tp_size_ == 2) {
        runner_.run_both(run_rank);
    } else {
        run_rank(0);
    }

    st.cur_pos += T;
    if (out_greedy_tok) {
        if (tp_size_ == 1 || h_max_val[0] >= h_max_val[1]) *out_greedy_tok = h_max_idx[0];
        else *out_greedy_tok = ranks_[1].vocab_start + h_max_idx[1];
    }
}

void LfmEngine::forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                        std::vector<float>& out_logits, bool return_all_logits) {
    auto& st = dynamic_cast<LfmSequenceState&>(state);
    int total = static_cast<int>(tokens.size());
    if (return_all_logits) {
        out_logits.resize(static_cast<size_t>(total) * cfg_.vocab_size);
        for (int off = 0; off < total; off += max_prefill_chunk_) {
            if (is_cancelled()) { out_logits.clear(); return; }
            int n = std::min(max_prefill_chunk_, total - off);
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + n);
            std::vector<float> cl;
            forward_chunk(chunk, st, &cl, true, nullptr);
            std::memcpy(out_logits.data() + static_cast<size_t>(off) * cfg_.vocab_size, cl.data(), cl.size() * sizeof(float));
        }
    } else {
        for (int off = 0; off < total; off += max_prefill_chunk_) {
            if (is_cancelled()) { out_logits.clear(); return; }
            int n = std::min(max_prefill_chunk_, total - off);
            bool is_last = (off + n == total);
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + n);
            forward_chunk(chunk, st, is_last ? &out_logits : nullptr, false, nullptr);
        }
    }
}

// ============================================================================
// Graphed Single-Token Decode (Greedy & Stochastic GPU Top-64)
// ============================================================================
void LfmEngine::destroy_decode_graphs() {
    for (int r = 0; r < 2; ++r) {
        if (decode_graph_exec_[r]) { (void)hipGraphExecDestroy(decode_graph_exec_[r]); decode_graph_exec_[r] = nullptr; }
        if (decode_sample_graph_exec_[r]) { (void)hipGraphExecDestroy(decode_sample_graph_exec_[r]); decode_sample_graph_exec_[r] = nullptr; }
    }
    decode_graph_state_id_ = 0; decode_graph_kv_cap_ = 0;
    decode_sample_graph_state_id_ = 0; decode_sample_graph_kv_cap_ = 0;
}

void LfmEngine::launch_decode_body_rank(int r, LfmSequenceState& st, int pos_static,
                                        const int32_t* d_pos_ptr, bool topk_mode) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    const int H = cfg_.hidden_size;
    const int H_local = H / tp_size_;
    const int local_q = cfg_.num_attention_heads / tp_size_;
    const int local_kv = cfg_.num_key_value_heads / tp_size_;
    const int hd = cfg_.head_dim;
    const int I_local = cfg_.intermediate_size / tp_size_;
    const int L = cfg_.num_hidden_layers;

    if (is_ft_codec(rs.tok_emb.codec)) {
        launch_ft_embed_lookup(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec,
                               cfg_.vocab_size, sc.d_res, 1, H, rs.tok_emb.hadamard_seed, rs.stream);
    } else {
        launch_embed_lookup_repeat_hc(rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.tok_emb.hadamard_seed,
                                      sc.d_tokens, sc.d_res, 1, H, 1, rs.codebooks, rs.stream, cfg_.vocab_size);
    }

    const bool can_fuse_m1 = ((H & 127) == 0 && H <= 16384 && !lora_reg_.has_active());
    if (!can_fuse_m1) {
        for (int i = 0; i < L; ++i) run_layer_rank(r, i, st, 1, pos_static, d_pos_ptr, true);
        launch_lfm_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, 1, H, cfg_.norm_eps, rs.stream);
    } else {
        int8_t* d_xi8 = nullptr;
        float*  d_xsc = nullptr;
        float*  d_xsm = nullptr;
        get_ft_act_scratch_ptrs(r, static_cast<size_t>(std::max(H, I_local)), 1, d_xi8, d_xsc, d_xsm);

        auto op_quant_info = [&](int li, bool& use_ft, bool& need_fp32, uint32_t& seed) {
            const auto& ly = rs.layers[li];
            if (ly.kind == LfmLayerKind::CONV) {
                use_ft = is_ft_codec(ly.conv_in_proj.codec);
                need_fp32 = !use_ft;
                seed = ly.conv_in_proj.hadamard_seed;
            } else {
                use_ft = ly.has_fused_qkv && is_ft_codec(ly.qkv_fused.codec);
                need_fp32 = !use_ft || ly.has_attn_gate;
                seed = ly.qkv_fused.hadamard_seed;
            }
        };

        auto can_fuse_out_postnorm = [&](const DeviceMatrix& W) -> bool {
            return (tp_size_ == 1 && is_ft_codec(W.codec) && ((H + 127) / 128) <= 48 && (W.cols >> 4) >= 32);
        };

        bool op_ft = false, op_fp32 = true;
        uint32_t op_seed = 0;
        op_quant_info(0, op_ft, op_fp32, op_seed);
        launch_lfm_rmsnorm_ft_quant_i8(sc.d_res, rs.layers[0].d_op_norm,
                                       op_fp32 ? sc.d_norm : nullptr,
                                       op_ft ? d_xi8 : nullptr, d_xsc, d_xsm,
                                       1, H, cfg_.norm_eps, op_seed, rs.stream);

        for (int i = 0; i < L; ++i) {
            const auto& ly = rs.layers[i];
            const bool moe_preq = (ly.is_moe && is_ft_codec(ly.moe_gate_up.codec) && !is_ft_codec(ly.moe_router.codec));
            const bool ffn_ft = (!ly.is_moe && !ly.split_mlp_gu && is_ft_codec(ly.mlp_gate_up.codec)) || moe_preq;
            const bool ffn_fp32 = (!ffn_ft) || ly.is_moe; // MoE router needs FP32 sc.d_norm too!
            const uint32_t ffn_seed = moe_preq
                                      ? ly.moe_gate_up.hadamard_seed
                                      : (ffn_ft ? ly.mlp_gate_up.hadamard_seed : 0u);
            bool op_post_done = false;

            // 1. Operator sub-block (ShortConv OR GQA Attention)
            if (ly.kind == LfmLayerKind::CONV) {
                if (op_ft) {
                    launch_roq_ft_gemv_i8(d_xi8, d_xsc, d_xsm, ly.conv_in_proj.d_ptr, sc.d_bcx,
                                          1, ly.conv_in_proj.rows, H, ly.conv_in_proj.codec,
                                          rs.stream, false, ly.conv_in_proj.out_fwht_seed);
                } else {
                    run_linear(r, sc.d_norm, ly.conv_in_proj, sc.d_bcx, 1, false);
                }

                if (is_ft_codec(ly.conv_out_proj.codec) && (H_local & 127) == 0 && H_local <= 16384) {
                    launch_lfm_shortconv_decode_ft_quant_i8_m1(sc.d_bcx, ly.d_conv_w, ly.d_conv_b,
                                                               st.ranks[r].conv_states[i],
                                                               d_xi8, d_xsc, d_xsm,
                                                               H_local, cfg_.conv_L_cache,
                                                               ly.conv_out_proj.hadamard_seed, rs.stream);
                    if (can_fuse_out_postnorm(ly.conv_out_proj)) {
                        launch_roq_ft_gemv_m1_fused_postnorm_quant(
                            d_xi8, d_xsc, d_xsm, ly.conv_out_proj.d_ptr, H, H_local,
                            ly.conv_out_proj.codec, ly.conv_out_proj.out_fwht_seed,
                            sc.d_res, ly.has_sandwich ? ly.d_post_op_norm : nullptr,
                            ly.d_ffn_norm, ffn_fp32 ? sc.d_norm : nullptr,
                            ffn_ft ? d_xi8 : nullptr, d_xsc, d_xsm,
                            cfg_.norm_eps, ffn_seed, rs.stream);
                        op_post_done = true;
                    } else {
                        launch_roq_ft_gemv_i8(d_xi8, d_xsc, d_xsm, ly.conv_out_proj.d_ptr, sc.d_sub_out,
                                              1, H, H_local, ly.conv_out_proj.codec,
                                              rs.stream, false, ly.conv_out_proj.out_fwht_seed);
                    }
                } else {
                    launch_lfm_shortconv_decode(sc.d_bcx, ly.d_conv_w, ly.d_conv_b,
                                                st.ranks[r].conv_states[i], sc.d_op_mid,
                                                H_local, cfg_.conv_L_cache, rs.stream);
                    run_linear(r, sc.d_op_mid, ly.conv_out_proj, sc.d_sub_out, 1, false);
                }
            } else {
                int q_dim = local_q * hd;
                int kv_dim = local_kv * hd;
                float* d_q = sc.d_bcx;
                float* d_k = sc.d_bcx + q_dim;
                float* d_v = d_k + kv_dim;
                if (op_ft) {
                    launch_roq_ft_gemv_i8(d_xi8, d_xsc, d_xsm, ly.qkv_fused.d_ptr, sc.d_bcx,
                                          1, ly.qkv_fused.rows, H, ly.qkv_fused.codec,
                                          rs.stream, false, ly.qkv_fused.out_fwht_seed);
                } else if (ly.has_fused_qkv) {
                    run_linear(r, sc.d_norm, ly.qkv_fused, sc.d_bcx, 1, false);
                } else {
                    run_linear(r, sc.d_norm, ly.q_proj, d_q, 1, false);
                    run_linear(r, sc.d_norm, ly.k_proj, d_k, 1, false);
                    run_linear(r, sc.d_norm, ly.v_proj, d_v, 1, false);
                }

                const float* d_gate_ptr = nullptr;
                if (ly.has_attn_gate) {
                    run_linear(r, sc.d_norm, ly.gate_proj, sc.d_attn_gate, 1, false);
                    d_gate_ptr = sc.d_attn_gate;
                }

                auto& kv = st.ranks[r].kv[i];
                bool is_slide = (ly.kind == LfmLayerKind::SLIDING_ATTENTION);
                int win = is_slide ? cfg_.sliding_window : 0;
                launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                            kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                            1, pos_static, d_pos_ptr, local_q, local_kv, hd,
                                            kv.capacity, is_slide, kv.kv_codec,
                                            cfg_.norm_eps, ly.rope_theta, ly.rope_angles, rs.stream);
                if (is_ft_codec(ly.o_proj.codec) && (hd == 128 || hd == 64) && (q_dim & 127) == 0 && q_dim <= 16384) {
                    // Fused GQA Split-K Reduce + Sigmoid Gate + FWHT128 + INT8 quant directly for o_proj!
                    launch_lfm_gqa_decode_ft_quant_i8_m1(d_q, kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                                         d_gate_ptr, sc.d_attn_split,
                                                         d_xi8, d_xsc, d_xsm,
                                                         pos_static, d_pos_ptr, local_q, local_kv, hd,
                                                         kv.capacity, win, kv.kv_codec,
                                                         ly.o_proj.hadamard_seed, rs.stream);
                    if (can_fuse_out_postnorm(ly.o_proj)) {
                        launch_roq_ft_gemv_m1_fused_postnorm_quant(
                            d_xi8, d_xsc, d_xsm, ly.o_proj.d_ptr, H, q_dim,
                            ly.o_proj.codec, ly.o_proj.out_fwht_seed,
                            sc.d_res, ly.has_sandwich ? ly.d_post_op_norm : nullptr,
                            ly.d_ffn_norm, ffn_fp32 ? sc.d_norm : nullptr,
                            ffn_ft ? d_xi8 : nullptr, d_xsc, d_xsm,
                            cfg_.norm_eps, ffn_seed, rs.stream);
                        op_post_done = true;
                    } else {
                        launch_roq_ft_gemv_i8(d_xi8, d_xsc, d_xsm, ly.o_proj.d_ptr, sc.d_sub_out,
                                              1, H, q_dim, ly.o_proj.codec,
                                              rs.stream, false, ly.o_proj.out_fwht_seed);
                    }
                } else {
                    launch_lfm_gqa_decode(d_q, kv.d_k, kv.d_v, kv.d_k_scales, kv.d_v_scales,
                                          d_gate_ptr, sc.d_attn_split, sc.d_op_mid,
                                          pos_static, d_pos_ptr, local_q, local_kv, hd,
                                          kv.capacity, win, kv.kv_codec, rs.stream);
                    run_linear(r, sc.d_op_mid, ly.o_proj, sc.d_sub_out, 1, false);
                }
            }

            if (!op_post_done) {
                if (tp_size_ == 2) {
                    comm_.allreduce_sum(r, sc.d_sub_out, H, rs.stream);
                }
                launch_lfm_postnorm_nextnorm_ft_quant_i8(
                    sc.d_res, sc.d_sub_out,
                    ly.has_sandwich ? ly.d_post_op_norm : nullptr,
                    ly.d_ffn_norm,
                    ffn_fp32 ? sc.d_norm : nullptr,
                    ffn_ft ? d_xi8 : nullptr, d_xsc, d_xsm,
                    1, H, cfg_.norm_eps, ffn_seed, rs.stream);
            }

            // Prepare next sub-block's norm/quant target before launching mlp_w2!
            const float* next_w = rs.d_final_norm;
            float* next_norm_out = sc.d_norm;
            int8_t* next_xi8 = nullptr;
            uint32_t next_seed = 0u;
            if (i + 1 < L) {
                op_quant_info(i + 1, op_ft, op_fp32, op_seed);
                next_w = rs.layers[i + 1].d_op_norm;
                next_norm_out = op_fp32 ? sc.d_norm : nullptr;
                next_xi8 = op_ft ? d_xi8 : nullptr;
                next_seed = op_seed;
            }
            bool ffn_post_done = false;

            // 2. FFN / MoE sub-block
            if (ly.is_moe) {
                int E = cfg_.num_experts;
                int K = cfg_.num_experts_per_tok;
                int Im_local = cfg_.moe_intermediate_size / tp_size_;
                run_linear(r, sc.d_norm, ly.moe_router, sc.d_moe_logits, 1, false);
                launch_lfm2_moe_route(sc.d_moe_logits, ly.d_expert_bias, sc.d_topk_idx, sc.d_topk_w,
                                      1, E, K, cfg_.use_expert_bias, cfg_.norm_topk_prob,
                                      cfg_.routed_scaling_factor, rs.stream);
                if (moe_preq) {
                    // Uses pre-quantized d_xi8 from fused postnorm_nextnorm_ft_quant_i8 (zero extra quant launch!)
                    launch_roq_ft_moe_forward_i8(d_xi8, d_xsc, d_xsm, sc.d_topk_idx, sc.d_topk_w,
                                                 ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                                 ly.moe_gate_up.codec, ly.moe_down.codec,
                                                 ly.moe_gate_up.out_fwht_seed,
                                                 ly.moe_down.hadamard_seed, ly.moe_down.out_fwht_seed,
                                                 sc.d_mlp_act, sc.d_sub_out,
                                                 1, H, Im_local, H, 0, E, K,
                                                 FtMoeAct::SWIGLU, 0.0f, 0.0f, false, rs.stream);
                } else if (is_ft_codec(ly.moe_gate_up.codec)) {
                    launch_roq_ft_moe_forward(sc.d_norm, sc.d_topk_idx, sc.d_topk_w,
                                              ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                              ly.moe_gate_up.codec, ly.moe_down.codec,
                                              ly.moe_gate_up.hadamard_seed, ly.moe_gate_up.out_fwht_seed,
                                              ly.moe_down.hadamard_seed, ly.moe_down.out_fwht_seed,
                                              sc.d_mlp_act, sc.d_sub_out,
                                              1, H, Im_local, H, 0, E, K,
                                              FtMoeAct::SWIGLU, 0.0f, 0.0f, false, rs.stream);
                } else {
                    const float* x_in = sc.d_norm;
                    if (ly.moe_gate_up.hadamard_seed != 0) {
                        launch_fwht128_rademacher(sc.d_norm, sc.d_x_rot, 1, H, ly.moe_gate_up.hadamard_seed, false, rs.stream);
                        x_in = sc.d_x_rot;
                    }
                    launch_roq_moe_forward(x_in, sc.d_topk_idx, sc.d_topk_w,
                                           ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                           ly.moe_gate_up.codec, ly.moe_down.codec,
                                           ly.moe_down.hadamard_seed,
                                           sc.d_sub_out, sc.d_mlp_act,
                                           1, H, Im_local, E, K, rs.codebooks, rs.stream, false);
                }
            } else {
                if (ffn_ft) {
                    if (is_ft_codec(ly.mlp_w2.codec) && (I_local & 127) == 0 && I_local <= 16384 && (H >> 4) >= 32) {
                        // Fused Multi-Block Split-K GateUp GEMV + SwiGLU + FWHT128 + INT8 quant (zero d_mlp_gu!)
                        launch_roq_ft_gemv_m1_fused_swiglu_quant(
                            d_xi8, d_xsc, d_xsm, ly.mlp_gate_up.d_ptr, I_local, H,
                            ly.mlp_gate_up.codec, ly.mlp_gate_up.out_fwht_seed,
                            d_xi8, d_xsc, d_xsm, ly.mlp_w2.hadamard_seed, rs.stream);
                        if (can_fuse_out_postnorm(ly.mlp_w2)) {
                            launch_roq_ft_gemv_m1_fused_postnorm_quant(
                                d_xi8, d_xsc, d_xsm, ly.mlp_w2.d_ptr, H, I_local,
                                ly.mlp_w2.codec, ly.mlp_w2.out_fwht_seed,
                                sc.d_res, ly.has_sandwich ? ly.d_post_ffn_norm : nullptr,
                                next_w, next_norm_out, next_xi8, d_xsc, d_xsm,
                                cfg_.norm_eps, next_seed, rs.stream);
                            ffn_post_done = true;
                        } else {
                            launch_roq_ft_gemv_i8(d_xi8, d_xsc, d_xsm, ly.mlp_w2.d_ptr, sc.d_sub_out,
                                                  1, H, I_local, ly.mlp_w2.codec,
                                                  rs.stream, false, ly.mlp_w2.out_fwht_seed);
                        }
                    } else {
                        launch_roq_ft_gemv_i8(d_xi8, d_xsc, d_xsm, ly.mlp_gate_up.d_ptr, sc.d_mlp_gu,
                                              1, 2 * I_local, H, ly.mlp_gate_up.codec,
                                              rs.stream, false, ly.mlp_gate_up.out_fwht_seed);
                        launch_lfm_swiglu_packed(sc.d_mlp_gu, sc.d_mlp_act, 1, I_local, rs.stream);
                        run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, 1, false);
                    }
                } else if (!ly.split_mlp_gu) {
                    run_linear(r, sc.d_norm, ly.mlp_gate_up, sc.d_mlp_gu, 1, false);
                    launch_lfm_swiglu_packed(sc.d_mlp_gu, sc.d_mlp_act, 1, I_local, rs.stream);
                    run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, 1, false);
                } else {
                    run_linear(r, sc.d_norm, ly.mlp_w1, sc.d_mlp_gu, 1, false);
                    run_linear(r, sc.d_norm, ly.mlp_w3, sc.d_mlp_act, 1, false);
                    launch_swiglu_mul(sc.d_mlp_gu, sc.d_mlp_act, sc.d_mlp_act, I_local, rs.stream);
                    run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, 1, false);
                }
            }

            if (!ffn_post_done) {
                if (tp_size_ == 2) {
                    comm_.allreduce_sum(r, sc.d_sub_out, H, rs.stream);
                }
                launch_lfm_postnorm_nextnorm_ft_quant_i8(
                    sc.d_res, sc.d_sub_out,
                    ly.has_sandwich ? ly.d_post_ffn_norm : nullptr,
                    next_w, next_norm_out, next_xi8, d_xsc, d_xsm,
                    1, H, cfg_.norm_eps, next_seed, rs.stream);
            }
        }
    }
    if (!topk_mode && !rs.lm_head.lora && is_ft_codec(rs.lm_head.codec)) {
        launch_roq_ft_lm_head_argmax(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                     rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                     1, rs.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, rs.stream);
    } else if (!topk_mode && !rs.lm_head.lora && rs.lm_head.is_soa &&
               (rs.lm_head.codec == Codec::ROQ_FP8M || rs.lm_head.codec == Codec::ROQ_L4_NF4)) {
        launch_roq_lm_head_argmax_batched(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                          rs.lm_head.hadamard_seed, 1, rs.vocab_count, H,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          sc.d_argmax_val, sc.d_argmax_idx, rs.stream);
    } else {
        run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, 1, false);
        if (topk_mode) {
            launch_roq_logits_topk_sumexp(sc.d_logits, 1, rs.vocab_count, 1.0f, sc.topk_sc.d_inv_temp,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          sc.topk_sc.d_blk_max, sc.topk_sc.d_blk_sum,
                                          sc.topk_sc.d_out_vals, sc.topk_sc.d_out_idx,
                                          sc.topk_sc.d_out_max, sc.topk_sc.d_out_sum, rs.stream);
        } else {
            launch_argmax_fp32(sc.d_logits, rs.vocab_count, sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                               sc.d_argmax_val, sc.d_argmax_idx, rs.stream);
        }
    }
}

void LfmEngine::capture_decode_graphs(LfmSequenceState& st) {
    for (int r = 0; r < tp_size_; ++r) {
        if (decode_graph_exec_[r]) { (void)hipGraphExecDestroy(decode_graph_exec_[r]); decode_graph_exec_[r] = nullptr; }
    }
    auto cap_rank = [&](int r) {
        auto& rs = ranks_[r];
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeRelaxed));
        launch_decode_body_rank(r, st, 0, rs.scratch.d_pos, false);
        ROQ_HIP_CHECK(hipStreamEndCapture(rs.stream, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&decode_graph_exec_[r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) runner_.run_both(cap_rank);
    else cap_rank(0);
    decode_graph_state_id_ = st.state_id;
    decode_graph_kv_cap_ = st.kv_capacity;
}

void LfmEngine::capture_decode_sample_graphs(LfmSequenceState& st) {
    for (int r = 0; r < tp_size_; ++r) {
        if (decode_sample_graph_exec_[r]) { (void)hipGraphExecDestroy(decode_sample_graph_exec_[r]); decode_sample_graph_exec_[r] = nullptr; }
    }
    auto cap_rank = [&](int r) {
        auto& rs = ranks_[r];
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeRelaxed));
        launch_decode_body_rank(r, st, 0, rs.scratch.d_pos, true);
        ROQ_HIP_CHECK(hipStreamEndCapture(rs.stream, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&decode_sample_graph_exec_[r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) runner_.run_both(cap_rank);
    else cap_rank(0);
    decode_sample_graph_state_id_ = st.state_id;
    decode_sample_graph_kv_cap_ = st.kv_capacity;
}

int32_t LfmEngine::decode_step_greedy(int32_t token_id, ISequenceState& state) {
    auto& st = dynamic_cast<LfmSequenceState&>(state);
    if (!st.ensure_capacity(st.cur_pos + 16)) throw std::runtime_error("LFM decode exceeded max_ctx");
    if (!decode_graph_exec_[0] || decode_graph_state_id_ != st.state_id || decode_graph_kv_cap_ != st.kv_capacity) {
        capture_decode_graphs(st);
    }

    int32_t pos = st.cur_pos;
    float h_val[2] = {-1e30f, -1e30f};
    int32_t h_idx[2] = {0, 0};

    auto step_rank = [&](int r) {
        auto& rs = ranks_[r];
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemcpyAsync(rs.scratch.d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(rs.scratch.d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipGraphLaunch(decode_graph_exec_[r], rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(&h_val[r], rs.scratch.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(&h_idx[r], rs.scratch.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));
    };
    if (tp_size_ == 2) runner_.run_both(step_rank);
    else step_rank(0);

    st.cur_pos += 1;
    int32_t tok = (tp_size_ == 1 || h_val[0] >= h_val[1]) ? h_idx[0] : (ranks_[1].vocab_start + h_idx[1]);
    if (is_suppressed_text_token(tok)) {
        // Rare: fallback to full logits from d_norm (already computed!) to pick best non-suppressed text token
        std::vector<float> logits(cfg_.vocab_size);
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            run_linear(r, ranks_[r].scratch.d_norm, ranks_[r].lm_head, ranks_[r].scratch.d_logits, 1, false);
            ROQ_HIP_CHECK(hipMemcpyAsync(logits.data() + ranks_[r].vocab_start, ranks_[r].scratch.d_logits,
                                         static_cast<size_t>(ranks_[r].vocab_count) * sizeof(float),
                                         hipMemcpyDeviceToHost, ranks_[r].stream));
            ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
        }
        for (int32_t v = 0; v < cfg_.vocab_size; ++v) if (is_suppressed_text_token(v)) logits[v] = -1e30f;
        tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    return tok;
}

int32_t LfmEngine::decode_step_sample(int32_t token_id, LfmSequenceState& st,
                                      float temperature, float top_p, std::mt19937& rng) {
    if (!st.ensure_capacity(st.cur_pos + 16)) throw std::runtime_error("LFM decode exceeded max_ctx");
    if (!decode_sample_graph_exec_[0] || decode_sample_graph_state_id_ != st.state_id ||
        decode_sample_graph_kv_cap_ != st.kv_capacity) {
        capture_decode_sample_graphs(st);
    }

    int32_t pos = st.cur_pos;
    float inv_temp = 1.0f / std::max(temperature, 1e-5f);
    int v_starts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
    float s_max[2] = {-1e30f, -1e30f};
    float s_sum[2] = {0.0f, 0.0f};
    float s_vals[2][64]{};
    int32_t s_idx[2][64]{};

    auto step_rank = [&](int r) {
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &inv_temp, sizeof(float), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipGraphLaunch(decode_sample_graph_exec_[r], rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(&s_max[r], sc.topk_sc.d_out_max, sizeof(float), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(&s_sum[r], sc.topk_sc.d_out_sum, sizeof(float), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(s_vals[r], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(s_idx[r],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));
    };
    if (tp_size_ == 2) runner_.run_both(step_rank);
    else step_rank(0);

    st.cur_pos += 1;
    // Mask any suppressed audio/placeholder token in the top-64 candidates before building distribution
    for (int r = 0; r < tp_size_; ++r) {
        for (int k = 0; k < 64; ++k) {
            if (is_suppressed_text_token(v_starts[r] + s_idx[r][k])) s_vals[r][k] = -1e30f;
        }
    }
    TopKDist dist;
    build_topk_dist_from_shards(tp_size_, v_starts, s_max, s_sum, s_vals, s_idx, temperature, top_p, dist, 64);
    return sample_from_topk_dist(dist, rng);
}

void LfmEngine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                    std::vector<ISequenceState*>& states,
                                    std::vector<int32_t>& out_next_tokens) {
    const int B = static_cast<int>(tokens.size());
    out_next_tokens.resize(B);
    if (B == 0) return;
    if (B == 1) {
        out_next_tokens[0] = decode_step_greedy(tokens[0], *states[0]);
        return;
    }

    const int H = cfg_.hidden_size;
    const int H_local = H / tp_size_;
    const int local_q = cfg_.num_attention_heads / tp_size_;
    const int local_kv = cfg_.num_key_value_heads / tp_size_;
    const int hd = cfg_.head_dim;

    std::vector<LfmSequenceState*> lstates(B);
    std::vector<int32_t> h_pos(B);
    for (int b = 0; b < B; ++b) {
        lstates[b] = dynamic_cast<LfmSequenceState*>(states[b]);
        if (!lstates[b]->ensure_capacity(lstates[b]->cur_pos + 16)) {
            throw std::runtime_error("LFM batched decode exceeded max_ctx");
        }
        h_pos[b] = lstates[b]->cur_pos;
    }

    float h_vals[2][LfmScratchGPU::kMaxBatch]{};
    int32_t h_idxs[2][LfmScratchGPU::kMaxBatch]{};

    auto batch_rank = [&](int r) {
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        ROQ_HIP_CHECK(hipSetDevice(r));

        int L = cfg_.num_hidden_layers;
        std::vector<uint8_t*> pk(L * B, nullptr), pv(L * B, nullptr);
        std::vector<__half*>  pks(L * B, nullptr), pvs(L * B, nullptr);
        std::vector<float*>   pcs(L * B, nullptr);
        std::vector<int32_t>  pcap(L * B, 0);
        for (int i = 0; i < L; ++i) {
            for (int b = 0; b < B; ++b) {
                if (cfg_.layer_types[i] == LfmLayerKind::CONV) {
                    pcs[i * B + b] = lstates[b]->ranks[r].conv_states[i];
                } else {
                    auto& kv = lstates[b]->ranks[r].kv[i];
                    pk[i * B + b]   = kv.d_k;
                    pv[i * B + b]   = kv.d_v;
                    pks[i * B + b]  = kv.d_k_scales;
                    pvs[i * B + b]  = kv.d_v_scales;
                    pcap[i * B + b] = kv.capacity;
                }
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens,    tokens.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_pos,     h_pos.data(),  B * sizeof(int32_t), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_k,       pk.data(),     L * B * sizeof(uint8_t*), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_v,       pv.data(),     L * B * sizeof(uint8_t*), hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ks,      pks.data(),    L * B * sizeof(__half*),  hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_vs,      pvs.data(),    L * B * sizeof(__half*),  hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_conv_st, pcs.data(),    L * B * sizeof(float*),   hipMemcpyHostToDevice, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_cap,     pcap.data(),   L * B * sizeof(int32_t),  hipMemcpyHostToDevice, rs.stream));

        if (is_ft_codec(rs.tok_emb.codec)) {
            launch_ft_embed_lookup(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec,
                                   cfg_.vocab_size, sc.d_res, B, H, rs.tok_emb.hadamard_seed, rs.stream);
        } else {
            launch_embed_lookup_repeat_hc(rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.tok_emb.hadamard_seed,
                                          sc.d_tokens, sc.d_res, B, H, 1, rs.codebooks, rs.stream, cfg_.vocab_size);
        }

        for (int i = 0; i < L; ++i) {
            const auto& ly = rs.layers[i];
            launch_lfm_rmsnorm(sc.d_res, ly.d_op_norm, sc.d_norm, B, H, cfg_.norm_eps, rs.stream);
            if (ly.kind == LfmLayerKind::CONV) {
                run_linear(r, sc.d_norm, ly.conv_in_proj, sc.d_bcx, B, false);
                launch_lfm_shortconv_decode_batch(sc.d_bcx, ly.d_conv_w, ly.d_conv_b,
                                                  sc.d_b_conv_st + i * B, sc.d_op_mid,
                                                  B, H_local, cfg_.conv_L_cache, rs.stream);
                run_linear(r, sc.d_op_mid, ly.conv_out_proj, sc.d_sub_out, B, false);
            } else {
                int q_dim = local_q * hd;
                int kv_dim = local_kv * hd;
                float* d_q = sc.d_bcx;
                float* d_k = d_q + static_cast<size_t>(B) * q_dim;
                float* d_v = d_k + static_cast<size_t>(B) * kv_dim;
                if (ly.has_fused_qkv) {
                    run_linear(r, sc.d_norm, ly.qkv_fused, sc.d_mlp_gu, B, false);
                    int stride = q_dim + 2 * kv_dim;
                    ROQ_HIP_CHECK(hipMemcpy2DAsync(d_q, q_dim * 4, sc.d_mlp_gu, stride * 4, q_dim * 4, B, hipMemcpyDeviceToDevice, rs.stream));
                    ROQ_HIP_CHECK(hipMemcpy2DAsync(d_k, kv_dim * 4, sc.d_mlp_gu + q_dim, stride * 4, kv_dim * 4, B, hipMemcpyDeviceToDevice, rs.stream));
                    ROQ_HIP_CHECK(hipMemcpy2DAsync(d_v, kv_dim * 4, sc.d_mlp_gu + q_dim + kv_dim, stride * 4, kv_dim * 4, B, hipMemcpyDeviceToDevice, rs.stream));
                } else {
                    run_linear(r, sc.d_norm, ly.q_proj, d_q, B, false);
                    run_linear(r, sc.d_norm, ly.k_proj, d_k, B, false);
                    run_linear(r, sc.d_norm, ly.v_proj, d_v, B, false);
                }
                const float* d_gate_ptr = nullptr;
                if (ly.has_attn_gate) {
                    run_linear(r, sc.d_norm, ly.gate_proj, sc.d_attn_gate, B, false);
                    d_gate_ptr = sc.d_attn_gate;
                }
                bool is_slide = (ly.kind == LfmLayerKind::SLIDING_ATTENTION);
                int win = is_slide ? cfg_.sliding_window : 0;
                KVCodec kvc = lstates[0]->kv_codec;
                launch_lfm_qk_rope_kv_write_batch(d_q, d_k, d_v, ly.d_q_norm, ly.d_k_norm,
                                                  sc.d_b_k + i * B, sc.d_b_v + i * B,
                                                  sc.d_b_ks + i * B, sc.d_b_vs + i * B,
                                                  sc.d_b_pos, sc.d_b_cap + i * B,
                                                  B, local_q, local_kv, hd, is_slide, kvc,
                                                  cfg_.norm_eps, ly.rope_theta, ly.rope_angles, rs.stream);
                launch_lfm_gqa_decode_batch(d_q, sc.d_b_k + i * B, sc.d_b_v + i * B,
                                            sc.d_b_ks + i * B, sc.d_b_vs + i * B,
                                            sc.d_b_pos, sc.d_b_cap + i * B,
                                            d_gate_ptr, sc.d_op_mid, B, local_q, local_kv, hd,
                                            win, kvc, rs.stream);
                run_linear(r, sc.d_op_mid, ly.o_proj, sc.d_sub_out, B, false);
            }
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_sub_out, B * H, rs.stream);
            if (ly.has_sandwich) launch_lfm_rmsnorm_add(sc.d_res, sc.d_sub_out, ly.d_post_op_norm, B, H, cfg_.norm_eps, rs.stream);
            else                 launch_lfm_residual_add(sc.d_res, sc.d_sub_out, B * H, rs.stream);

            launch_lfm_rmsnorm(sc.d_res, ly.d_ffn_norm, sc.d_norm, B, H, cfg_.norm_eps, rs.stream);
            if (ly.is_moe) {
                int E = cfg_.num_experts, K = cfg_.num_experts_per_tok, Im_local = cfg_.moe_intermediate_size / tp_size_;
                run_linear(r, sc.d_norm, ly.moe_router, sc.d_moe_logits, B, false);
                launch_lfm2_moe_route(sc.d_moe_logits, ly.d_expert_bias, sc.d_topk_idx, sc.d_topk_w,
                                      B, E, K, cfg_.use_expert_bias, cfg_.norm_topk_prob, cfg_.routed_scaling_factor, rs.stream);
                if (is_ft_codec(ly.moe_gate_up.codec)) {
                    launch_roq_ft_moe_forward(sc.d_norm, sc.d_topk_idx, sc.d_topk_w,
                                              ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                              ly.moe_gate_up.codec, ly.moe_down.codec,
                                              ly.moe_gate_up.hadamard_seed, ly.moe_gate_up.out_fwht_seed,
                                              ly.moe_down.hadamard_seed, ly.moe_down.out_fwht_seed,
                                              sc.d_mlp_act, sc.d_sub_out, B, H, Im_local, H, 0, E, K,
                                              FtMoeAct::SWIGLU, 0.0f, 0.0f, false, rs.stream);
                } else {
                    const float* x_in = sc.d_norm;
                    if (ly.moe_gate_up.hadamard_seed != 0) {
                        launch_fwht128_rademacher(sc.d_norm, sc.d_x_rot, B, H, ly.moe_gate_up.hadamard_seed, false, rs.stream);
                        x_in = sc.d_x_rot;
                    }
                    launch_roq_moe_forward(x_in, sc.d_topk_idx, sc.d_topk_w,
                                           ly.moe_gate_up.d_ptr, ly.moe_down.d_ptr,
                                           ly.moe_gate_up.codec, ly.moe_down.codec, ly.moe_down.hadamard_seed,
                                           sc.d_sub_out, sc.d_mlp_act, B, H, Im_local, E, K, rs.codebooks, rs.stream, false);
                }
            } else {
                int I_local = cfg_.intermediate_size / tp_size_;
                if (!ly.split_mlp_gu) {
                    run_linear(r, sc.d_norm, ly.mlp_gate_up, sc.d_mlp_gu, B, false);
                    launch_lfm_swiglu_packed(sc.d_mlp_gu, sc.d_mlp_act, B, I_local, rs.stream);
                } else {
                    run_linear(r, sc.d_norm, ly.mlp_w1, sc.d_mlp_gu, B, false);
                    run_linear(r, sc.d_norm, ly.mlp_w3, sc.d_mlp_act, B, false);
                    launch_swiglu_mul(sc.d_mlp_gu, sc.d_mlp_act, sc.d_mlp_act, B * I_local, rs.stream);
                }
                run_linear(r, sc.d_mlp_act, ly.mlp_w2, sc.d_sub_out, B, false);
            }
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_sub_out, B * H, rs.stream);
            if (ly.has_sandwich) launch_lfm_rmsnorm_add(sc.d_res, sc.d_sub_out, ly.d_post_ffn_norm, B, H, cfg_.norm_eps, rs.stream);
            else                 launch_lfm_residual_add(sc.d_res, sc.d_sub_out, B * H, rs.stream);
        }

        launch_lfm_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, B, H, cfg_.norm_eps, rs.stream);
        if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec) && B <= 5) {
            launch_roq_ft_lm_head_argmax(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                         rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                         B, rs.vocab_count, H,
                                         sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, rs.stream);
        } else if (!rs.lm_head.lora && rs.lm_head.is_soa && B <= 5 && H <= 8192) {
            launch_roq_lm_head_argmax_batched(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                              rs.lm_head.hadamard_seed, B, rs.vocab_count, H,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_argmax_val, sc.d_argmax_idx, rs.stream);
        } else {
            run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, B, false);
            for (int b = 0; b < B; ++b) {
                launch_argmax_fp32(sc.d_logits + static_cast<size_t>(b) * rs.vocab_count, rs.vocab_count,
                                   sc.d_lm_blk_vals, sc.d_lm_blk_idx, sc.d_argmax_val + b, sc.d_argmax_idx + b, rs.stream);
            }
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(h_vals[r], sc.d_argmax_val, B * sizeof(float), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(h_idxs[r], sc.d_argmax_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, rs.stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(rs.stream));
    };

    if (tp_size_ == 2) runner_.run_both(batch_rank);
    else batch_rank(0);

    for (int b = 0; b < B; ++b) {
        lstates[b]->cur_pos += 1;
        out_next_tokens[b] = (tp_size_ == 1 || h_vals[0][b] >= h_vals[1][b])
                             ? h_idxs[0][b] : (ranks_[1].vocab_start + h_idxs[1][b]);
    }
}

// ============================================================================
// High-Level Generation (Text, Prefix-Cached, Multimodal Vision/Video, Full Omni Audio I/O)
// ============================================================================
std::vector<int32_t> LfmEngine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                    ISequenceState& state, int cached_prefix_len,
                                                    int max_new_tokens, float temperature, float top_p,
                                                    bool /*use_mtp*/, int /*mtp_steps*/,
                                                    std::function<void(int32_t)> on_token,
                                                    GenMetrics* out_metrics,
                                                    std::vector<int32_t>* out_fed_tokens,
                                                    int checkpoint_pos) {
    auto& st = dynamic_cast<LfmSequenceState&>(state);
    if (cached_prefix_len <= 0) {
        st.reset_state();
        cached_prefix_len = 0;
    } else if (cached_prefix_len != st.cur_pos) {
        if (!st.truncate_to(cached_prefix_len)) {
            st.reset_state();
            cached_prefix_len = 0;
        }
    }

    int total_prompt = static_cast<int>(prompt_ids.size());
    int prefill_n = std::max(0, total_prompt - cached_prefix_len);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<float> logits;
    int32_t first_tok = cfg_.eos_token_id;
    std::mt19937 rng(std::random_device{}());

    if (prefill_n == 0 && total_prompt > 0) {
        // Re-evaluate last token if entire prompt was cached
        if (st.truncate_to(total_prompt - 1)) {
            cached_prefix_len = total_prompt - 1;
            prefill_n = 1;
        } else {
            st.reset_state();
            cached_prefix_len = 0;
            prefill_n = total_prompt;
        }
    }

    for (int off = cached_prefix_len; off < total_prompt; ) {
        int end = std::min(total_prompt, off + max_prefill_chunk_);
        if (checkpoint_pos > off && checkpoint_pos < end) end = checkpoint_pos;
        bool is_last = (end == total_prompt);
        std::vector<int32_t> chunk(prompt_ids.begin() + off, prompt_ids.begin() + end);
        if (is_last) {
            if (temperature <= 0.0f) {
                forward_chunk(chunk, st, nullptr, false, &first_tok);
                if (is_suppressed_text_token(first_tok)) {
                    // Re-read full logits from d_logits (already computed for last token!)
                    logits.resize(cfg_.vocab_size);
                    for (int r = 0; r < tp_size_; ++r) {
                        ROQ_HIP_CHECK(hipSetDevice(r));
                        ROQ_HIP_CHECK(hipMemcpy(logits.data() + ranks_[r].vocab_start, ranks_[r].scratch.d_logits,
                                                static_cast<size_t>(ranks_[r].vocab_count) * sizeof(float), hipMemcpyDeviceToHost));
                    }
                    for (int32_t v = 0; v < cfg_.vocab_size; ++v) if (is_suppressed_text_token(v)) logits[v] = -1e30f;
                    first_tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
                }
            } else {
                forward_chunk(chunk, st, &logits, false, nullptr);
                for (int32_t v = 0; v < cfg_.vocab_size; ++v) if (is_suppressed_text_token(v)) logits[v] = -1e30f;
                first_tok = sample_token_logits(logits, temperature, top_p, rng);
            }
        } else {
            forward_chunk(chunk, st, nullptr, false, nullptr);
        }
        if (end == checkpoint_pos) st.save_checkpoint();
        off = end;
    }

    auto t1 = std::chrono::steady_clock::now();
    std::vector<int32_t> generated;
    if (out_fed_tokens) *out_fed_tokens = prompt_ids;

    int32_t tok = first_tok;
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(tok);
        if (on_token) on_token(tok);
        if (tok == cfg_.eos_token_id) break;
        if (step + 1 == max_new_tokens) break;
        if (out_fed_tokens) out_fed_tokens->push_back(tok);
        if (temperature <= 0.0f) tok = decode_step_greedy(tok, st);
        else tok = decode_step_sample(tok, st, temperature, top_p, rng);
    }

    auto t2 = std::chrono::steady_clock::now();
    if (out_metrics) {
        double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dc_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        int gen_n = static_cast<int>(generated.size());
        out_metrics->prompt_tokens = total_prompt;
        out_metrics->cached_tokens = cached_prefix_len;
        out_metrics->prefill_tokens = prefill_n;
        out_metrics->generated_tokens = gen_n;
        out_metrics->prefill_ms = pf_ms;
        out_metrics->decode_ms = dc_ms;
        out_metrics->prefill_tok_s = (pf_ms > 0.0) ? (prefill_n * 1000.0 / pf_ms) : 0.0;
        out_metrics->decode_tok_s = (dc_ms > 0.0 && gen_n > 1) ? ((gen_n - 1) * 1000.0 / dc_ms) : 0.0;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

std::vector<int32_t> LfmEngine::generate(const std::vector<int32_t>& prompt_ids, int max_new_tokens,
                                         float temperature, float top_p, bool use_mtp, int mtp_steps,
                                         std::function<void(int32_t)> on_token, GenMetrics* out_metrics) {
    auto st = create_sequence_state(std::min(max_ctx_, std::max(16384, static_cast<int>(prompt_ids.size()) + max_new_tokens + 256)), kv_codec_);
    return generate_with_state(prompt_ids, *st, 0, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                               std::move(on_token), out_metrics);
}

std::vector<int32_t> LfmEngine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                    const std::vector<RgbImage>& images,
                                                    int max_new_tokens, float temperature, float top_p,
                                                    bool use_mtp, int mtp_steps,
                                                    std::function<void(int32_t)> on_token, GenMetrics* out_metrics) {
    return generate_omni(prompt_ids, images, {}, {}, max_new_tokens, temperature, top_p,
                         use_mtp, mtp_steps, std::move(on_token), out_metrics, false, nullptr);
}

std::vector<int32_t> LfmEngine::generate_multimodal_media(const std::vector<int32_t>& prompt_ids,
                                                          const std::vector<RgbImage>& images,
                                                          const std::vector<VideoClip>& videos,
                                                          int max_new_tokens, float temperature, float top_p,
                                                          bool use_mtp, int mtp_steps,
                                                          std::function<void(int32_t)> on_token, GenMetrics* out_metrics) {
    return generate_omni(prompt_ids, images, videos, {}, max_new_tokens, temperature, top_p,
                         use_mtp, mtp_steps, std::move(on_token), out_metrics, false, nullptr);
}

std::vector<int32_t> LfmEngine::generate_omni(const std::vector<int32_t>& prompt_ids,
                                              const std::vector<RgbImage>& images,
                                              const std::vector<VideoClip>& videos,
                                              const std::vector<AudioClip>& audios,
                                              int max_new_tokens, float temperature, float top_p,
                                              bool use_mtp, int mtp_steps,
                                              std::function<void(int32_t)> on_token,
                                              GenMetrics* out_metrics,
                                              bool want_audio_out, AudioClip* out_audio) {
    const int H = cfg_.hidden_size;
    // 1. Encode all images, videos, and audio clips on GPU 0
    std::vector<std::vector<float>> img_embeds(images.size());
    std::vector<int> img_ntoks(images.size(), 0);
    for (size_t i = 0; i < images.size(); ++i) {
        if (lfm3_vision_.is_loaded()) {
            lfm3_vision_.encode_image(images[i], img_embeds[i], img_ntoks[i], ranks_[0].stream);
        } else if (siglip2_vision_.is_loaded()) {
            siglip2_vision_.encode_image(images[i], img_embeds[i], img_ntoks[i], ranks_[0].stream);
        }
    }

    std::vector<std::vector<float>> vid_embeds(videos.size());
    std::vector<std::vector<int>>   vid_group_ntoks(videos.size());
    std::vector<std::vector<double>> vid_group_ts(videos.size());
    for (size_t i = 0; i < videos.size(); ++i) {
        if (lfm3_vision_.is_loaded()) {
            lfm3_vision_.encode_video(videos[i], vid_embeds[i], vid_group_ntoks[i], vid_group_ts[i], ranks_[0].stream);
        } else if (siglip2_vision_.is_loaded() && !videos[i].frames.empty()) {
            int nt = 0;
            siglip2_vision_.encode_image(videos[i].frames[0], vid_embeds[i], nt, ranks_[0].stream);
            vid_group_ntoks[i] = {nt};
        }
    }

    std::vector<std::vector<float>> aud_embeds(audios.size());
    std::vector<int> aud_ntoks(audios.size(), 0);
    for (size_t i = 0; i < audios.size(); ++i) {
        if (lfm3_audio_.is_loaded()) {
            lfm3_audio_.encode_audio(audios[i], aud_embeds[i], aud_ntoks[i], ranks_[0].stream);
        }
    }

    // 2. Expand single placeholder tokens in prompt_ids -> exact N-token spans + scatter positions
    std::vector<int32_t> expanded;
    expanded.reserve(prompt_ids.size() + 2048);
    std::vector<float> mm_all_embeds;
    std::vector<int32_t> mm_all_pos;
    size_t img_i = 0, vid_i = 0, aud_i = 0;

    for (size_t k = 0; k < prompt_ids.size(); ++k) {
        int32_t id = prompt_ids[k];
        if (cfg_.vision.present && id == cfg_.vision.image_token_id && img_i < images.size() && img_ntoks[img_i] > 0) {
            int nt = img_ntoks[img_i];
            int base_pos = static_cast<int>(expanded.size());
            for (int j = 0; j < nt; ++j) {
                expanded.push_back(id);
                mm_all_pos.push_back(base_pos + j);
            }
            mm_all_embeds.insert(mm_all_embeds.end(), img_embeds[img_i].begin(), img_embeds[img_i].end());
            ++img_i;
        } else if (cfg_.vision.present && id == cfg_.vision.video_token_id && vid_i < videos.size() && !vid_group_ntoks[vid_i].empty()) {
            size_t emb_off = 0;
            for (size_t g = 0; g < vid_group_ntoks[vid_i].size(); ++g) {
                if (g > 0 && cfg_.is_lfm3) {
                    expanded.push_back(cfg_.vision.vision_end_token_id);
                    expanded.push_back(cfg_.vision.vision_start_token_id);
                }
                int nt = vid_group_ntoks[vid_i][g];
                int base_pos = static_cast<int>(expanded.size());
                for (int j = 0; j < nt; ++j) {
                    expanded.push_back(id);
                    mm_all_pos.push_back(base_pos + j);
                }
                mm_all_embeds.insert(mm_all_embeds.end(),
                                     vid_embeds[vid_i].begin() + emb_off * H,
                                     vid_embeds[vid_i].begin() + (emb_off + nt) * H);
                emb_off += nt;
            }
            ++vid_i;
        } else if (cfg_.audio_enc.present && id == cfg_.audio_enc.audio_token_id && aud_i < audios.size() && aud_ntoks[aud_i] > 0) {
            int nt = aud_ntoks[aud_i];
            int base_pos = static_cast<int>(expanded.size());
            for (int j = 0; j < nt; ++j) {
                expanded.push_back(id);
                mm_all_pos.push_back(base_pos + j);
            }
            mm_all_embeds.insert(mm_all_embeds.end(), aud_embeds[aud_i].begin(), aud_embeds[aud_i].end());
            ++aud_i;
        } else {
            expanded.push_back(id);
        }
    }

    // 3. Standard text-output path (fast graphed decode!) when speech output is not requested
    if (!want_audio_out || !supports_audio_output()) {
        mm_prompt_embeds_ = mm_all_pos.empty() ? nullptr : &mm_all_embeds;
        mm_prompt_pos_    = mm_all_pos.empty() ? nullptr : &mm_all_pos;
        auto res = generate(expanded, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                            std::move(on_token), out_metrics);
        mm_prompt_embeds_ = nullptr;
        mm_prompt_pos_    = nullptr;
        return res;
    }

    // 4. Full LFM3-Omni Interleaved Text + Speech Output Path (Depth Decoder + LiquidCodec 24 kHz WAV)
    // Append <|mixed_start|> so LFM3-Omni emits interleaved 6-text / 12-audio blocks with transcript + WAV!
    if (expanded.empty() || (expanded.back() != cfg_.audio_out.mixed_start_token_id &&
                             expanded.back() != cfg_.audio_out.audio_start_token_id)) {
        expanded.push_back(cfg_.audio_out.mixed_start_token_id);
    }
    bool pure_audio_mode = (expanded.back() == cfg_.audio_out.audio_start_token_id);
    bool interleaved_mode = (expanded.back() == cfg_.audio_out.mixed_start_token_id);

    auto st_ptr = create_sequence_state(std::min(max_ctx_, std::max(16384, static_cast<int>(expanded.size()) + max_new_tokens + 256)), kv_codec_);
    auto& st = dynamic_cast<LfmSequenceState&>(*st_ptr);

    mm_prompt_embeds_ = mm_all_pos.empty() ? nullptr : &mm_all_embeds;
    mm_prompt_pos_    = mm_all_pos.empty() ? nullptr : &mm_all_pos;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    int total_p = static_cast<int>(expanded.size());
    for (int off = 0; off < total_p; off += max_prefill_chunk_) {
        int n = std::min(max_prefill_chunk_, total_p - off);
        bool is_last = (off + n == total_p);
        std::vector<int32_t> chunk(expanded.begin() + off, expanded.begin() + off + n);
        forward_chunk(chunk, st, is_last ? &logits : nullptr, false, nullptr);
    }
    mm_prompt_embeds_ = nullptr;
    mm_prompt_pos_    = nullptr;
    auto t1 = std::chrono::steady_clock::now();

    std::mt19937 rng(std::random_device{}());
    std::vector<int32_t> generated;
    std::vector<std::array<int32_t, 12>> speech_frames;
    int slots_left = cfg_.audio_out.interleaved_n_text;
    bool speaking = pure_audio_mode;
    bool text_done = pure_audio_mode;

    // d_norm on rank 0 holds the post-embedding_norm last hidden state [1, H] (matching Lfm3Model.last_hidden_state!)
    for (int step = 0; step < max_new_tokens; ++step) {
        if (speaking) {
            std::array<int32_t, 12> codes{};
            lfm3_speech_.sample_audio_frame(ranks_[0].scratch.d_norm, codes, rng,
                                            (temperature > 0.0f) ? temperature : 0.7f, 50, ranks_[0].stream);
            bool is_eos = false;
            for (int c : codes) if (c == cfg_.audio_out.audio_eos_code) is_eos = true;
            if (is_eos) {
                codes.fill(cfg_.audio_out.audio_eos_code);
                pure_audio_mode = false;
                interleaved_mode = false;
                speaking = false;
            } else {
                speech_frames.push_back(codes);
            }
            std::vector<float> frame_emb;
            lfm3_speech_.embed_audio_frame_host(codes, frame_emb);
            forward_chunk({cfg_.audio_out.audio_out_token_id}, st, &logits, false, nullptr, frame_emb.data());
        } else {
            // Suppress only placeholder IDs
            for (int32_t pid : {cfg_.vision.image_token_id, cfg_.vision.video_token_id,
                                cfg_.audio_enc.audio_token_id, cfg_.audio_out.audio_out_token_id}) {
                if (pid >= 0 && pid < cfg_.vocab_size) logits[pid] = -1e30f;
            }
            int32_t tok = (temperature <= 0.0f)
                ? static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin())
                : sample_token_logits(logits, temperature, top_p, rng);

            if (tok == cfg_.audio_out.text_end_token_id) {
                if (interleaved_mode) {
                    text_done = true;
                    speaking = true;
                } else {
                    break;
                }
            } else if (tok == cfg_.eos_token_id) {
                generated.push_back(tok);
                if (on_token) on_token(tok);
                break;
            } else {
                generated.push_back(tok);
                if (on_token) on_token(tok);
            }
            if (step + 1 == max_new_tokens) break;
            forward_chunk({tok}, st, &logits, false, nullptr);
        }

        if (interleaved_mode && !text_done) {
            --slots_left;
            if (slots_left == 0) {
                speaking = !speaking;
                slots_left = speaking ? cfg_.audio_out.interleaved_n_audio : cfg_.audio_out.interleaved_n_text;
            }
        }
    }

    if (out_audio && !speech_frames.empty()) {
        lfm3_speech_.decode_codes_to_wav(speech_frames, *out_audio, ranks_[0].stream);
    }

    auto t2 = std::chrono::steady_clock::now();
    if (out_metrics) {
        double pf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dc_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        int total_steps = static_cast<int>(generated.size() + speech_frames.size());
        out_metrics->prompt_tokens = total_p;
        out_metrics->prefill_tokens = total_p;
        out_metrics->generated_tokens = total_steps;
        out_metrics->prefill_ms = pf_ms;
        out_metrics->decode_ms = dc_ms;
        out_metrics->prefill_tok_s = (pf_ms > 0.0) ? (total_p * 1000.0 / pf_ms) : 0.0;
        out_metrics->decode_tok_s = (dc_ms > 0.0 && total_steps > 0) ? (total_steps * 1000.0 / dc_ms) : 0.0;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

} // namespace roq
