// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/muse_glimmer_runtime.h"
#include "roq/engine_common.h"
#include "roq/fast_io.h"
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
    ROQ_HIP_CHECK(hipMalloc(&d_attn_split, static_cast<size_t>(16) * local_q * 64 * 130 * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_sub_out,    static_cast<size_t>(max_tok) * H * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_gu,     static_cast<size_t>(max_tok) * 2 * I_local * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_mlp_act,    static_cast<size_t>(max_tok) * I_local * 4));

    logits_rows_max = std::min(max_tok, 128);
    ROQ_HIP_CHECK(hipMalloc(&d_logits,      static_cast<size_t>(logits_rows_max) * V_local * 4));
    const size_t lm_blk_cap = static_cast<size_t>(128) * std::max<size_t>(1024, (V_local + 127) / 128);
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_vals, lm_blk_cap * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_idx,  lm_blk_cap * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_val,  128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_idx,  128 * sizeof(int32_t)));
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

void MgDFlashWeightsGPU::free_all(int dev) {
    auto free_dm = [&](DeviceMatrix& m) {
        if (m.d_ptr) { (void)hipSetDevice(dev); (void)hipFree(m.d_ptr); m.d_ptr = nullptr; }
    };
    free_dm(fc);
    free_ptr_on(dev, d_hidden_norm);
    free_dm(all_ctx_kv);
    free_ptr_on(dev, d_k_norms_packed);
    for (auto& l : layers) {
        free_ptr_on(dev, l.d_in_norm);
        free_ptr_on(dev, l.d_post_attn_norm);
        free_ptr_on(dev, l.d_q_norm);
        free_ptr_on(dev, l.d_k_norm);
        free_ptr_on(dev, l.d_attn_conv_base);
        free_dm(l.attn_conv_proj);
        free_ptr_on(dev, l.d_mlp_conv_base);
        free_dm(l.mlp_conv_proj);
        free_dm(l.qkv);
        free_dm(l.wo);
        free_dm(l.mlp_gate_up);
        free_dm(l.mlp_down);
    }
    layers.clear();
    free_ptr_on(dev, d_final_norm);
    free_dm(sel_hidden_proj);
    free_ptr_on(dev, d_pred_cb);
    free_ptr_on(dev, d_succ_cb);
    loaded = false;
}

void MgDFlashScratchGPU::allocate(const MuseGlimmerConfig& cfg, const MuseGlimmerDFlashConfig& df,
                                  int tp, int max_tok, int dev, bool is_rank0) {
    free_all(dev);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    const int H = df.hidden_size;
    const int I_local = df.intermediate_size / tp;
    const int local_q = df.num_attention_heads / tp;
    const int local_kv = df.num_key_value_heads / tp;
    const int B = df.block_size;
    const int S = df.num_spec_tokens();
    const int K = df.selector_top_k;
    const int R = df.selector_rank;
    const int MB = kMaxSpecBatch;
    const int BT = MB * B; // 128
    const int ST = MB * S; // 120
    const int n_feat = df.num_target_features();
    const int full_fc_cols = n_feat * cfg.hidden_size;
    fc_cols = full_fc_cols / tp;
    max_aux_rows = std::max(max_tok, BT);

    ROQ_HIP_CHECK(hipMalloc(&d_df_tokens,     static_cast<size_t>(BT) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_pos,        static_cast<size_t>(MB) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_aux_cat,       static_cast<size_t>(max_aux_rows) * fc_cols * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_aux_compact,   static_cast<size_t>(BT) * fc_cols * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ctx_h,         static_cast<size_t>(kMaxCtxChunk) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ctx_norm,      static_cast<size_t>(kMaxCtxChunk) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ctx_kv,        static_cast<size_t>(kMaxCtxChunk) * df.num_hidden_layers * 2 * local_kv * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_res,        static_cast<size_t>(BT) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_norm,       static_cast<size_t>(BT) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_conv_in,    static_cast<size_t>(BT) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_conv_coeff, static_cast<size_t>(BT) * 4 * df.conv_num_groups() * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_qkv,        static_cast<size_t>(BT) * (local_q + 2 * local_kv) * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_attn_out,   static_cast<size_t>(BT) * local_q * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_sub,        static_cast<size_t>(BT) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_sub_conv,   static_cast<size_t>(BT) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_mlp_gu,     static_cast<size_t>(BT) * 2 * I_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_mlp_act,    static_cast<size_t>(BT) * I_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_topk_blk_v, static_cast<size_t>(ST) * 32 * K * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_topk_blk_i, static_cast<size_t>(ST) * 32 * K * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_topk_v,     static_cast<size_t>(ST) * K * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_topk_i,     static_cast<size_t>(ST) * K * sizeof(int32_t)));

    ROQ_HIP_CHECK(hipMalloc(&d_df_k_ring_ptrs,  static_cast<size_t>(MB) * sizeof(uint16_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_df_v_ring_ptrs,  static_cast<size_t>(MB) * sizeof(uint16_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_mask_gather_idx, static_cast<size_t>(ST) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_commit_src_idx,  static_cast<size_t>(BT) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_commit_seq_idx,  static_cast<size_t>(BT) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_commit_pos_arr,  static_cast<size_t>(BT) * sizeof(int32_t)));
    // Pre-populate static mask gather indices [b * 16 + 1 .. b * 16 + 15] ONCE!
    {
        std::vector<int32_t> h_mg(ST);
        for (int b = 0; b < MB; ++b) {
            for (int s = 0; s < S; ++s) h_mg[b * S + s] = b * B + 1 + s;
        }
        ROQ_HIP_CHECK(hipMemcpy(d_mask_gather_idx, h_mg.data(), h_mg.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    if (is_rank0) {
        ROQ_HIP_CHECK(hipMalloc(&d_sel_h_proj,     static_cast<size_t>(ST) * R * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_cand_ids,   static_cast<size_t>(ST) * K * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_unary,      static_cast<size_t>(ST) * K * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_draft_toks, static_cast<size_t>(ST) * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_scores,     static_cast<size_t>(ST) * K * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_anchors,    static_cast<size_t>(MB) * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_temps,      static_cast<size_t>(MB) * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_sel_seeds,      static_cast<size_t>(MB) * sizeof(uint64_t)));
        ROQ_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_peer_topk_v),
                                            2ull * kPeerTopkStride * sizeof(float), hipDeviceMallocFinegrained));
        ROQ_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_peer_topk_i),
                                            2ull * kPeerTopkStride * sizeof(int32_t), hipDeviceMallocFinegrained));
        ROQ_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_peer_topk_flag),
                                            64, hipDeviceMallocFinegrained));
        ROQ_HIP_CHECK(hipMemset(d_peer_topk_flag, 0, 64));
    }
    ROQ_HIP_CHECK(hipMalloc(&d_p2p_topk_seq, 64));
    ROQ_HIP_CHECK(hipMemset(d_p2p_topk_seq, 0, 64));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_blk_max,  static_cast<size_t>(BT) * 64 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_blk_sum,  static_cast<size_t>(BT) * 64 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_out_vals, static_cast<size_t>(BT) * 64 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_out_idx,  static_cast<size_t>(BT) * 64 * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_out_max,  static_cast<size_t>(BT) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_out_sum,  static_cast<size_t>(BT) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v16_inv_temp, static_cast<size_t>(BT) * sizeof(float)));
    allocated = true;
}

void MgDFlashScratchGPU::free_all(int dev) {
    if (!allocated) return;
    free_ptr_on(dev, d_df_tokens);     free_ptr_on(dev, d_df_pos);
    free_ptr_on(dev, d_aux_cat);       free_ptr_on(dev, d_aux_compact);
    free_ptr_on(dev, d_ctx_h);
    free_ptr_on(dev, d_ctx_norm);      free_ptr_on(dev, d_ctx_kv);
    free_ptr_on(dev, d_df_res);        free_ptr_on(dev, d_df_norm);
    free_ptr_on(dev, d_df_conv_in);    free_ptr_on(dev, d_df_conv_coeff);
    free_ptr_on(dev, d_df_qkv);        free_ptr_on(dev, d_df_attn_out);
    free_ptr_on(dev, d_df_sub);        free_ptr_on(dev, d_df_sub_conv);
    free_ptr_on(dev, d_df_mlp_gu);     free_ptr_on(dev, d_df_mlp_act);
    free_ptr_on(dev, d_df_topk_blk_v); free_ptr_on(dev, d_df_topk_blk_i);
    free_ptr_on(dev, d_df_topk_v);     free_ptr_on(dev, d_df_topk_i);
    free_ptr_on(dev, d_df_k_ring_ptrs); free_ptr_on(dev, d_df_v_ring_ptrs);
    free_ptr_on(dev, d_mask_gather_idx);
    free_ptr_on(dev, d_commit_src_idx); free_ptr_on(dev, d_commit_seq_idx); free_ptr_on(dev, d_commit_pos_arr);
    free_ptr_on(dev, d_sel_h_proj);    free_ptr_on(dev, d_sel_cand_ids);
    free_ptr_on(dev, d_sel_unary);     free_ptr_on(dev, d_sel_draft_toks);
    free_ptr_on(dev, d_sel_scores);    free_ptr_on(dev, d_sel_anchors);
    free_ptr_on(dev, d_sel_temps);     free_ptr_on(dev, d_sel_seeds);
    free_ptr_on(dev, d_peer_topk_v);   free_ptr_on(dev, d_peer_topk_i);
    free_ptr_on(dev, d_peer_topk_flag); free_ptr_on(dev, d_p2p_topk_seq);
    free_ptr_on(dev, d_v16_blk_max);   free_ptr_on(dev, d_v16_blk_sum);
    free_ptr_on(dev, d_v16_out_vals);  free_ptr_on(dev, d_v16_out_idx);
    free_ptr_on(dev, d_v16_out_max);   free_ptr_on(dev, d_v16_out_sum);
    free_ptr_on(dev, d_v16_inv_temp);
    allocated = false;
}

void MgRankState::free_all() {
    auto free_dm = [&](DeviceMatrix& m) {
        if (m.d_ptr) { (void)hipSetDevice(device_id); (void)hipFree(m.d_ptr); m.d_ptr = nullptr; }
    };
    df_scratch.free_all(device_id);
    dflash.free_all(device_id);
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
    if (comm_stream) { (void)hipSetDevice(device_id); (void)hipStreamDestroy(comm_stream); comm_stream = nullptr; }
    if (!ovl_events.empty()) {
        (void)hipSetDevice(device_id);
        for (hipEvent_t& ev : ovl_events) {
            if (ev) { (void)hipEventDestroy(ev); ev = nullptr; }
        }
        ovl_events.clear();
    }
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
    if (cfg.dflash.enabled) {
        ensure_dflash_kv(cfg.dflash);
    }
}

void MuseGlimmerSequenceState::ensure_dflash_kv(const MuseGlimmerDFlashConfig& df) {
    if (has_dflash_kv || !df.enabled) return;
    df_num_layers = df.num_hidden_layers;
    df_ring_cap   = 4096;
    df_local_kv   = df.num_key_value_heads / tp_size;
    const size_t bytes = static_cast<size_t>(df_num_layers) * df_ring_cap * df_local_kv * 128 * sizeof(uint16_t);
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMalloc(&ranks[r].d_df_k_ring, bytes));
        ROQ_HIP_CHECK(hipMalloc(&ranks[r].d_df_v_ring, bytes));
        ROQ_HIP_CHECK(hipMemset(ranks[r].d_df_k_ring, 0, bytes));
        ROQ_HIP_CHECK(hipMemset(ranks[r].d_df_v_ring, 0, bytes));
    }
    has_dflash_kv = true;
    dflash_synced_pos = 0;
}

void MuseGlimmerSequenceState::reset_state() {
    cur_pos = 0;
    dflash_synced_pos = 0;
    spec_cur_B = 8;
    spec_low_acc_streak = 0;
    spec_lookup_cooldown = 0;
    spec_hist.clear();
    spec_ngram4.clear();
    for (int r = 0; r < tp_size; ++r) {
        for (auto& kv : ranks[r].kv) kv.clear(r);
        if (has_dflash_kv && ranks[r].d_df_k_ring) {
            const size_t bytes = static_cast<size_t>(df_num_layers) * df_ring_cap * df_local_kv * 128 * sizeof(uint16_t);
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemset(ranks[r].d_df_k_ring, 0, bytes));
            ROQ_HIP_CHECK(hipMemset(ranks[r].d_df_v_ring, 0, bytes));
        }
    }
}

int MuseGlimmerSequenceState::best_reusable_prefix(int lcp, bool want_mtp) const {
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
    if (want_mtp) {
        if (!has_dflash_kv || dflash_synced_pos < cand) return 0;
        int oldest_needed = std::max(0, cand - sliding_window);
        if (cur_pos > oldest_needed + df_ring_cap) return 0;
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
    if (has_dflash_kv) {
        int oldest_needed = std::max(0, new_pos - sliding_window);
        if (dflash_synced_pos >= new_pos && cur_pos <= oldest_needed + df_ring_cap) {
            dflash_synced_pos = new_pos;
        } else {
            dflash_synced_pos = 0;
        }
    }
    cur_pos = new_pos;
    spec_cur_B = 8;
    spec_low_acc_streak = 0;
    spec_lookup_cooldown = 0;
    if (static_cast<int>(spec_hist.size()) > new_pos) {
        spec_hist.resize(static_cast<size_t>(new_pos));
        spec_ngram4.clear();
        const int n_h = static_cast<int>(spec_hist.size());
        const int i0 = std::max(3, n_h - 32768);
        for (int i = i0; i < n_h - 1; ++i) {
            uint64_t h = static_cast<uint32_t>(spec_hist[i - 3]);
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(spec_hist[i - 2]);
            h = (h * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint32_t>(spec_hist[i - 1]);
            h = (h * 0x94D049BB133111EBULL) ^ static_cast<uint32_t>(spec_hist[i]);
            spec_ngram4[h ^ (h >> 31)] = i;
        }
    }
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
        free_ptr_on(r, ranks[r].d_df_k_ring);
        free_ptr_on(r, ranks[r].d_df_v_ring);
    }
    has_dflash_kv = false;
    dflash_synced_pos = 0;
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
    bf16_ref_mode_ = true;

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
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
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
        init_tp2_overlap(H);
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
    bf16_ref_mode_ = false;

    RoqReader rd(roq_path);
    cfg_ = MuseGlimmerConfig::from_json_string(rd.metadata_json());

    int H = cfg_.hidden_size;
    int I = cfg_.intermediate_size;
    int local_q = cfg_.num_attention_heads / tp_size_;
    int local_kv = cfg_.num_key_value_heads / tp_size_;
    int I_local = I / tp_size_;

    auto t_load0 = std::chrono::steady_clock::now();
    double file_gb = static_cast<double>(fs::file_size(roq_path)) / 1e9;
    printf("[MuseGlimmer] Loading ROQ checkpoint %s (%.2f GB, TP=%d, max_ctx=%d)...\n",
           roq_path.c_str(), file_gb, tp_size_, max_ctx_);

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
        rs.codebooks.upload(rd.codebooks(), r);
        rs.codebooks.use_qt_v2 = (rd.header().flags & ROQ_FLAG_QT_V2) != 0;
        const int v_split = (tp_size_ == 2) ? ((cfg_.vocab_size / 2) & ~127) : cfg_.vocab_size;
        rs.vocab_start = (r == 0) ? 0 : v_split;
        rs.vocab_count = (r == 0) ? v_split : (cfg_.vocab_size - v_split);
        rs.layers.resize(cfg_.num_hidden_layers);
    }

    // Plan ALL direct zero-copy transfers (replicated + ROQ-FT row-sliced/fused) & Read-Once CPU-sliced tasks!
    enum class MgCpuKind : uint8_t { VEC_BF16_REP, MAT_ROW_SLICE, MAT_COL_SLICE, MAT_SOA_REP };
    struct MgCpuTask {
        const TensorEntry* te = nullptr;
        MgCpuKind kind = MgCpuKind::MAT_COL_SLICE;
        void* d_dst[2] = {nullptr, nullptr};
        int start[2]   = {0, 0};
        int count[2]   = {0, 0};
        int rows = 0, cols = 0;
        Codec codec = Codec::FP32;
        bool needs_soa = false;
    };
    std::vector<DirectGpuTransfer> direct_xfers;
    direct_xfers.reserve(2048);
    std::vector<MgCpuTask> cpu_tasks;
    std::vector<PrefetchJob> cpu_jobs;
    cpu_tasks.reserve(512);
    cpu_jobs.reserve(512);

    auto req_te = [&](const std::string& name) -> const TensorEntry* {
        const TensorEntry* te = rd.find_tensor(name);
        if (!te) throw std::runtime_error("MuseGlimmer .roq missing tensor: " + name);
        return te;
    };

    auto plan_vec_rep = [&](const std::string& name, int cnt, float*& out0, float** out1) {
        const TensorEntry* te = req_te(name);
        size_t b = static_cast<size_t>(cnt) * sizeof(float);
        float* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMalloc(&dp[r], b));
            ranks_[r].vram_bytes += b;
        }
        out0 = dp[0];
        if (out1 && tp_size_ == 2) *out1 = dp[1];
        if (static_cast<Codec>(te->codec) == Codec::FP32) {
            direct_xfers.push_back({te->data_offset, b, dp[0], (tp_size_ == 2 ? dp[1] : nullptr), 0, 1, false, false});
        } else {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            MgCpuTask t;
            t.te = te; t.kind = MgCpuKind::VEC_BF16_REP;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1]; t.count[0] = cnt;
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({te->data_offset, te->data_bytes, tag});
        }
    };

    auto plan_mat_rep = [&](const std::string& name, DeviceMatrix& m0, DeviceMatrix* m1, bool allow_soa) {
        const TensorEntry* te = req_te(name);
        Codec c = static_cast<Codec>(te->codec);
        int rows = static_cast<int>(te->shape[0]), cols = static_cast<int>(te->shape[1]);
        uint32_t out_seed = (te->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te->hadamard_seed) : 0u;
        bool soa = allow_soa && codec_supports_soa(c) && (cols % 128 == 0);
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.codec = c; dst.hadamard_seed = te->hadamard_seed; dst.out_fwht_seed = out_seed;
            dst.rows = rows; dst.cols = cols; dst.bytes = te->data_bytes; dst.is_soa = soa;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, dst.bytes));
            dp[r] = dst.d_ptr;
            ranks_[r].vram_bytes += dst.bytes;
        }
        if (!soa) {
            direct_xfers.push_back({te->data_offset, te->data_bytes, dp[0], (tp_size_ == 2 ? dp[1] : nullptr), 0, 1, false, false});
        } else {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            MgCpuTask t;
            t.te = te; t.kind = MgCpuKind::MAT_SOA_REP;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1]; t.rows = rows; t.cols = cols; t.codec = c; t.needs_soa = true;
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({te->data_offset, te->data_bytes, tag});
        }
    };

    auto plan_mat_row_split = [&](const std::string& name, int st0, int cnt0, int st1, int cnt1,
                                  DeviceMatrix& m0, DeviceMatrix* m1, bool allow_soa) {
        const TensorEntry* te = req_te(name);
        Codec c = static_cast<Codec>(te->codec);
        int full_r = static_cast<int>(te->shape[0]), cols = static_cast<int>(te->shape[1]);
        if (tp_size_ == 1 && st0 == 0 && cnt0 == full_r) {
            plan_mat_rep(name, m0, nullptr, allow_soa);
            return;
        }
        uint32_t out_seed = (te->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te->hadamard_seed) : 0u;
        bool soa = allow_soa && codec_supports_soa(c) && (cols % 128 == 0);
        bool direct_ok = !soa && (c == Codec::BF16 || c == Codec::FP32 || is_ft_codec(c));
        int sts[2] = {st0, st1}, cnts[2] = {cnt0, cnt1};
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.codec = c; dst.hadamard_seed = te->hadamard_seed; dst.out_fwht_seed = out_seed;
            dst.rows = cnts[r]; dst.cols = cols;
            dst.bytes = matrix_payload_bytes(cnts[r], cols, c);
            dst.is_soa = soa;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, dst.bytes));
            dp[r] = dst.d_ptr;
            ranks_[r].vram_bytes += dst.bytes;
            if (direct_ok) {
                if (c == Codec::BF16 || c == Codec::FP32) {
                    size_t eb = (c == Codec::BF16) ? 2u : 4u;
                    direct_xfers.push_back({te->data_offset + static_cast<uint64_t>(sts[r]) * cols * eb,
                                            static_cast<size_t>(cnts[r]) * cols * eb, dp[r], nullptr, r, 1, false, false});
                } else {
                    size_t src_rs = row_scales_padded_bytes(full_r, c);
                    size_t dst_rs = row_scales_padded_bytes(cnts[r], c);
                    size_t sc_b   = static_cast<size_t>(cnts[r]) * sizeof(float);
                    if (sc_b < dst_rs) {
                        ROQ_HIP_CHECK(hipMemset(static_cast<uint8_t*>(dp[r]) + sc_b, 0, dst_rs - sc_b));
                    }
                    size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(c);
                    direct_xfers.push_back({te->data_offset + static_cast<uint64_t>(sts[r]) * sizeof(float),
                                            sc_b, dp[r], nullptr, r, 1, false, false});
                    direct_xfers.push_back({te->data_offset + src_rs + static_cast<size_t>(sts[r] / 16) * trow_b,
                                            static_cast<size_t>(cnts[r] / 16) * trow_b,
                                            static_cast<uint8_t*>(dp[r]) + dst_rs, nullptr, r, 1, false, false});
                }
            }
        }
        if (!direct_ok) {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            MgCpuTask t;
            t.te = te; t.kind = MgCpuKind::MAT_ROW_SLICE;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
            t.start[0] = st0; t.count[0] = cnt0; t.start[1] = st1; t.count[1] = cnt1;
            t.rows = full_r; t.cols = cols; t.codec = c; t.needs_soa = soa;
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({te->data_offset, te->data_bytes, tag});
        }
    };

    auto plan_mat_col_split = [&](const std::string& name, DeviceMatrix& m0, DeviceMatrix* m1, bool allow_soa) {
        const TensorEntry* te = req_te(name);
        Codec c = static_cast<Codec>(te->codec);
        int rows = static_cast<int>(te->shape[0]), full_c = static_cast<int>(te->shape[1]);
        if (tp_size_ == 1) {
            plan_mat_rep(name, m0, nullptr, allow_soa);
            return;
        }
        int cl = full_c / tp_size_;
        uint32_t out_seed = (te->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te->hadamard_seed) : 0u;
        bool soa = allow_soa && codec_supports_soa(c) && (cl % 128 == 0);
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.codec = c; dst.hadamard_seed = te->hadamard_seed; dst.out_fwht_seed = out_seed;
            dst.rows = rows; dst.cols = cl;
            dst.bytes = matrix_payload_bytes(rows, cl, c);
            dst.is_soa = soa;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, dst.bytes));
            dp[r] = dst.d_ptr;
            ranks_[r].vram_bytes += dst.bytes;
        }
        uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
        MgCpuTask t;
        t.te = te; t.kind = MgCpuKind::MAT_COL_SLICE;
        t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
        t.start[0] = 0; t.count[0] = cl; t.start[1] = cl; t.count[1] = cl;
        t.rows = rows; t.cols = full_c; t.codec = c; t.needs_soa = soa;
        cpu_tasks.push_back(t);
        cpu_jobs.push_back({te->data_offset, te->data_bytes, tag});
    };

    // Zero-CPU-copy fused row planner for ROQ-FT (falls back cleanly to load_roq_fused_mg for legacy v3)
    auto plan_fused_rows = [&](const std::vector<std::tuple<std::string, int, int>>& parts_r0,
                               const std::vector<std::tuple<std::string, int, int>>& parts_r1,
                               int cols, DeviceMatrix& m0, DeviceMatrix* m1) {
        const TensorEntry* te0 = req_te(std::get<0>(parts_r0[0]));
        Codec c = static_cast<Codec>(te0->codec);
        if (!is_ft_codec(c)) {
            m0 = load_roq_fused_mg(rd, parts_r0, cols, 0, ranks_[0].vram_bytes);
            if (m1 && tp_size_ == 2) *m1 = load_roq_fused_mg(rd, parts_r1, cols, 1, ranks_[1].vram_bytes);
            return;
        }
        uint32_t seed = te0->hadamard_seed;
        uint32_t out_seed = (te0->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(seed) : 0u;
        size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(c);
        for (int r = 0; r < tp_size_; ++r) {
            const auto& parts = (r == 0) ? parts_r0 : parts_r1;
            int tot_r = 0;
            for (const auto& p : parts) tot_r += std::get<2>(p);
            size_t dst_rs = row_scales_padded_bytes(tot_r, c);
            size_t total_b = matrix_payload_bytes(tot_r, cols, c);
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.codec = c; dst.hadamard_seed = seed; dst.out_fwht_seed = out_seed;
            dst.rows = tot_r; dst.cols = cols; dst.bytes = total_b; dst.is_soa = false;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, total_b));
            ranks_[r].vram_bytes += total_b;
            if (static_cast<size_t>(tot_r) * sizeof(float) < dst_rs) {
                ROQ_HIP_CHECK(hipMemset(static_cast<uint8_t*>(dst.d_ptr) + static_cast<size_t>(tot_r) * sizeof(float),
                                        0, dst_rs - static_cast<size_t>(tot_r) * sizeof(float)));
            }
            int cur_r = 0;
            for (const auto& p : parts) {
                const TensorEntry* te = req_te(std::get<0>(p));
                int r0 = std::get<1>(p), rn = std::get<2>(p);
                int full_r = static_cast<int>(te->shape[0]);
                size_t src_rs = row_scales_padded_bytes(full_r, c);
                direct_xfers.push_back({te->data_offset + static_cast<uint64_t>(r0) * sizeof(float),
                                        static_cast<size_t>(rn) * sizeof(float),
                                        static_cast<uint8_t*>(dst.d_ptr) + static_cast<size_t>(cur_r) * sizeof(float),
                                        nullptr, r, 1, false, false});
                direct_xfers.push_back({te->data_offset + src_rs + static_cast<size_t>(r0 / 16) * trow_b,
                                        static_cast<size_t>(rn / 16) * trow_b,
                                        static_cast<uint8_t*>(dst.d_ptr) + dst_rs + static_cast<size_t>(cur_r / 16) * trow_b,
                                        nullptr, r, 1, false, false});
                cur_r += rn;
            }
        }
    };

    auto* rk1 = (tp_size_ == 2) ? &ranks_[1] : nullptr;
    plan_mat_rep("model.language_model.embed_tokens.weight", ranks_[0].tok_emb, rk1 ? &rk1->tok_emb : nullptr, false);
    plan_vec_rep("model.language_model.norm.weight", H, ranks_[0].d_final_norm, rk1 ? &rk1->d_final_norm : nullptr);
    plan_mat_row_split("lm_head.weight",
                       ranks_[0].vocab_start, ranks_[0].vocab_count,
                       rk1 ? rk1->vocab_start : 0, rk1 ? rk1->vocab_count : 0,
                       ranks_[0].lm_head, rk1 ? &rk1->lm_head : nullptr, true);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string lp = "model.language_model.layers." + std::to_string(l);
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r].layers[l].is_local = cfg_.is_local_layer[l];
            ranks_[r].layers[l].rope_theta = cfg_.layer_rope_theta[l];
        }
        auto& ly0 = ranks_[0].layers[l];
        auto* ly1 = rk1 ? &rk1->layers[l] : nullptr;

        plan_vec_rep(lp + ".input_layernorm.weight",            H, ly0.d_in_norm,     ly1 ? &ly1->d_in_norm : nullptr);
        plan_vec_rep(lp + ".post_attention_layernorm.weight",   H, ly0.d_post_attn_n, ly1 ? &ly1->d_post_attn_n : nullptr);
        plan_vec_rep(lp + ".pre_feedforward_layernorm.weight",  H, ly0.d_pre_ffn_n,   ly1 ? &ly1->d_pre_ffn_n : nullptr);
        plan_vec_rep(lp + ".post_feedforward_layernorm.weight", H, ly0.d_post_ffn_n,  ly1 ? &ly1->d_post_ffn_n : nullptr);

        int qn = local_q * 128, kvn = local_kv * 128;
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
            ly0.split_qkvg = false; ly0.fused_kv_in_split = false;
            if (ly1) { ly1->split_qkvg = false; ly1->fused_kv_in_split = false; }
            plan_fused_rows(
                {{lp + ".self_attn.q_proj.weight", 0, qn}, {lp + ".self_attn.k_proj.weight", 0, kvn},
                 {lp + ".self_attn.v_proj.weight", 0, kvn}, {lp + ".self_attn.gate_proj.weight", 0, qn}},
                {{lp + ".self_attn.q_proj.weight", qn, qn}, {lp + ".self_attn.k_proj.weight", kvn, kvn},
                 {lp + ".self_attn.v_proj.weight", kvn, kvn}, {lp + ".self_attn.gate_proj.weight", qn, qn}},
                H, ly0.qkvg_fused, ly1 ? &ly1->qkvg_fused : nullptr);
        } else {
            ly0.split_qkvg = true; if (ly1) ly1->split_qkvg = true;
            plan_mat_row_split(lp + ".self_attn.q_proj.weight", 0, qn, qn, qn, ly0.wq, ly1 ? &ly1->wq : nullptr, true);
            bool same_kv = te_k && te_v && te_k->codec == te_v->codec &&
                           te_k->hadamard_seed == te_v->hadamard_seed &&
                           ((te_k->flags & TENSOR_FLAG_FWHT_OUT) == (te_v->flags & TENSOR_FLAG_FWHT_OUT));
            if (same_kv) {
                ly0.fused_kv_in_split = true; if (ly1) ly1->fused_kv_in_split = true;
                plan_fused_rows(
                    {{lp + ".self_attn.k_proj.weight", 0, kvn}, {lp + ".self_attn.v_proj.weight", 0, kvn}},
                    {{lp + ".self_attn.k_proj.weight", kvn, kvn}, {lp + ".self_attn.v_proj.weight", kvn, kvn}},
                    H, ly0.wkv, ly1 ? &ly1->wkv : nullptr);
            } else {
                ly0.fused_kv_in_split = false; if (ly1) ly1->fused_kv_in_split = false;
                plan_mat_row_split(lp + ".self_attn.k_proj.weight", 0, kvn, kvn, kvn, ly0.wk, ly1 ? &ly1->wk : nullptr, true);
                plan_mat_row_split(lp + ".self_attn.v_proj.weight", 0, kvn, kvn, kvn, ly0.wv, ly1 ? &ly1->wv : nullptr, true);
            }
            plan_mat_row_split(lp + ".self_attn.gate_proj.weight", 0, qn, qn, qn, ly0.wg, ly1 ? &ly1->wg : nullptr, true);
        }
        plan_mat_col_split(lp + ".self_attn.o_proj.weight", ly0.wo, ly1 ? &ly1->wo : nullptr, true);

        const auto* te_mg = rd.find_tensor(lp + ".mlp.gate_proj.weight");
        const auto* te_mu = rd.find_tensor(lp + ".mlp.up_proj.weight");
        bool same_mlp = te_mg && te_mu && te_mg->codec == te_mu->codec &&
                        te_mg->hadamard_seed == te_mu->hadamard_seed &&
                        ((te_mg->flags & TENSOR_FLAG_FWHT_OUT) == (te_mu->flags & TENSOR_FLAG_FWHT_OUT));
        if (same_mlp) {
            ly0.split_mlp_gu = false; if (ly1) ly1->split_mlp_gu = false;
            plan_fused_rows(
                {{lp + ".mlp.gate_proj.weight", 0, I_local}, {lp + ".mlp.up_proj.weight", 0, I_local}},
                {{lp + ".mlp.gate_proj.weight", I_local, I_local}, {lp + ".mlp.up_proj.weight", I_local, I_local}},
                H, ly0.mlp_gate_up, ly1 ? &ly1->mlp_gate_up : nullptr);
        } else {
            ly0.split_mlp_gu = true; if (ly1) ly1->split_mlp_gu = true;
            plan_mat_row_split(lp + ".mlp.gate_proj.weight", 0, I_local, I_local, I_local, ly0.mlp_gate, ly1 ? &ly1->mlp_gate : nullptr, true);
            plan_mat_row_split(lp + ".mlp.up_proj.weight",   0, I_local, I_local, I_local, ly0.mlp_up,   ly1 ? &ly1->mlp_up : nullptr, true);
        }
        plan_mat_col_split(lp + ".mlp.down_proj.weight", ly0.mlp_down, ly1 ? &ly1->mlp_down : nullptr, true);
    }

    // Execute Stage A (Zero-Copy Zero-Drain Direct NVMe -> Dual-GPU) & Stage B (Read-Once Col-Sliced)!
    DualGpuAsyncUploader uploader(tp_size_);
    TransferStats st_direct = uploader.stream_batch(rd.fast_io(), std::move(direct_xfers));
    TransferStats st_cpu{};
    if (!cpu_jobs.empty()) {
        st_cpu = RoqPrefetchPipeline::run(rd.fast_io(), std::move(cpu_jobs),
            [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                const auto& t = cpu_tasks[j.tag];
                if (t.kind == MgCpuKind::VEC_BF16_REP) {
                    std::vector<float> tmp(static_cast<size_t>(t.count[0]));
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(data);
                    for (int k = 0; k < t.count[0]; ++k) {
                        uint32_t u = static_cast<uint32_t>(bp[k]) << 16;
                        std::memcpy(&tmp[k], &u, 4);
                    }
                    uploader.upload_host_replicated_async(t.d_dst[0], t.d_dst[1], tmp.data(), tmp.size() * 4);
                } else if (t.kind == MgCpuKind::MAT_SOA_REP) {
                    std::vector<uint8_t> soa(bytes);
                    parallel_memcpy(soa.data(), data, bytes);
                    repack_matrix_aos_to_soa(soa.data(), t.rows, t.cols, t.codec);
                    uploader.upload_host_replicated_async(t.d_dst[0], t.d_dst[1], soa.data(), bytes);
                } else if (t.kind == MgCpuKind::MAT_ROW_SLICE) {
                    for (int r = 0; r < tp_size_; ++r) {
                        auto sl = slice_roq_rows(data, t.rows, t.cols, t.codec, t.start[r], t.count[r]);
                        if (t.needs_soa) repack_matrix_aos_to_soa(sl.data(), t.count[r], t.cols, t.codec);
                        uploader.upload_host_async(r, t.d_dst[r], sl.data(), sl.size());
                    }
                } else if (t.kind == MgCpuKind::MAT_COL_SLICE) {
                    // Slice BOTH Rank 0 & Rank 1 concurrently from the SINGLE prefetched tensor, then interleave DMA!
                    std::vector<uint8_t> sl0, sl1;
                    if (tp_size_ == 2) {
                        std::thread th1([&]() {
                            sl1 = slice_roq_cols(data, t.rows, t.cols, t.codec, t.start[1], t.count[1]);
                            if (t.needs_soa) repack_matrix_aos_to_soa(sl1.data(), t.rows, t.count[1], t.codec);
                        });
                        sl0 = slice_roq_cols(data, t.rows, t.cols, t.codec, t.start[0], t.count[0]);
                        if (t.needs_soa) repack_matrix_aos_to_soa(sl0.data(), t.rows, t.count[0], t.codec);
                        th1.join();
                        uploader.upload_host_pair_async(t.d_dst[0], sl0.data(), sl0.size(),
                                                        t.d_dst[1], sl1.data(), sl1.size());
                    } else {
                        sl0 = slice_roq_cols(data, t.rows, t.cols, t.codec, t.start[0], t.count[0]);
                        if (t.needs_soa) repack_matrix_aos_to_soa(sl0.data(), t.rows, t.count[0], t.codec);
                        uploader.upload_host_async(0, t.d_dst[0], sl0.data(), sl0.size());
                    }
                }
            }, 256ULL * 1024 * 1024, true);
        uploader.sync_all();
    }

    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
        printf("[MuseGlimmer] Rank %d loaded (%.2f GiB VRAM)\n", r, ranks_[r].vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    {
        double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        double io_gb = static_cast<double>(st_direct.total_file_bytes + st_cpu.total_file_bytes) / 1e9;
        printf("[MuseGlimmer] FastIO: %.2f GB in %.2fs (%.2f GB/s %s)\n",
               io_gb, tot_sec, io_gb / std::max(tot_sec, 1e-6),
               st_direct.used_warm_cache ? "WARM-cache" : (st_direct.used_o_direct ? "COLD-uring-direct" : (st_direct.used_io_uring ? "COLD-uring" : "COLD-pread")));
        fflush(stdout);
    }

    if (tp_size_ == 2) {
        comm_.init(static_cast<int>(static_cast<size_t>(max_prefill_chunk_) * H));
        init_tp2_overlap(H);
        runner_.start();
    }
    if (const char* sv = std::getenv("ROQ_SKIP_VISION"); sv && sv[0] == '1') {
        printf("[MuseGlimmerVision] Skipped (ROQ_SKIP_VISION=1, text-only mode, -2.00 GB VRAM)\n");
    } else {
        vision_.load_from_roq(rd, 0);
    }
    load_dflash_from_roq(rd);
    loaded_ = true;
}

bool MuseGlimmerEngine::load_dflash_from_roq(const RoqReader& rd) {
    if (has_dflash_) return true;
    if (!cfg_.dflash.enabled || !rd.find_tensor("dflash.fc.weight")) return false;
    const auto& dfc = cfg_.dflash;
    const int H = dfc.hidden_size;
    const int I_local = dfc.intermediate_size / tp_size_;
    const int local_q = dfc.num_attention_heads / tp_size_;
    const int local_kv = dfc.num_key_value_heads / tp_size_;
    const int L = dfc.num_hidden_layers;
    const int full_fc_cols = dfc.num_target_features() * cfg_.hidden_size;
    const int fc_cols = full_fc_cols / tp_size_;

    size_t df_vram[2] = {0, 0};
    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& df = rs.dflash;
        const size_t before = rs.vram_bytes;
        df.fc_col_start = r * fc_cols;
        df.fc_col_count = fc_cols;
        df.fc = load_roq_mat_mg(rd, "dflash.fc.weight", r, tp_size_, 2, r, rs.vram_bytes, true);
        df.d_hidden_norm = load_roq_vec_mg(rd, "dflash.hidden_norm.weight", H, r, rs.vram_bytes);
        df.d_final_norm  = load_roq_vec_mg(rd, "dflash.norm.weight", H, r, rs.vram_bytes);

        std::vector<std::tuple<std::string, int, int>> ctx_parts;
        std::vector<float> k_norms_all(static_cast<size_t>(L) * 128, 1.0f);
        df.layers.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& dl = df.layers[l];
            std::string lp = "dflash.layers." + std::to_string(l);
            dl.d_in_norm        = load_roq_vec_mg(rd, lp + ".input_layernorm.weight", H, r, rs.vram_bytes);
            dl.d_post_attn_norm = load_roq_vec_mg(rd, lp + ".post_attention_layernorm.weight", H, r, rs.vram_bytes);
            dl.d_q_norm         = load_roq_vec_mg(rd, lp + ".self_attn.q_norm.weight", 128, r, rs.vram_bytes);
            dl.d_k_norm         = load_roq_vec_mg(rd, lp + ".self_attn.k_norm.weight", 128, r, rs.vram_bytes);
            ROQ_HIP_CHECK(hipMemcpy(k_norms_all.data() + static_cast<size_t>(l) * 128, dl.d_k_norm, 128 * sizeof(float), hipMemcpyDeviceToHost));
            dl.d_attn_conv_base = load_roq_vec_mg(rd, lp + ".attention_conv.base_kernel", 4 * H, r, rs.vram_bytes);
            dl.attn_conv_proj   = load_roq_mat_mg(rd, lp + ".attention_conv.kernel_projection.weight", r, tp_size_, 0, r, rs.vram_bytes, false);
            dl.d_mlp_conv_base  = load_roq_vec_mg(rd, lp + ".mlp_conv.base_kernel", 4 * H, r, rs.vram_bytes);
            dl.mlp_conv_proj    = load_roq_mat_mg(rd, lp + ".mlp_conv.kernel_projection.weight", r, tp_size_, 0, r, rs.vram_bytes, false);

            int q0 = r * local_q * 128, qn = local_q * 128;
            int kv0 = r * local_kv * 128, kvn = local_kv * 128;
            dl.qkv = load_roq_fused_mg(rd, {
                {lp + ".self_attn.q_proj.weight", q0, qn},
                {lp + ".self_attn.k_proj.weight", kv0, kvn},
                {lp + ".self_attn.v_proj.weight", kv0, kvn},
            }, H, r, rs.vram_bytes);
            ctx_parts.push_back({lp + ".self_attn.k_proj.weight", kv0, kvn});
            ctx_parts.push_back({lp + ".self_attn.v_proj.weight", kv0, kvn});
            dl.wo = load_roq_mat_mg(rd, lp + ".self_attn.o_proj.weight", r, tp_size_, 2, r, rs.vram_bytes, true);
            int i0 = r * I_local;
            dl.mlp_gate_up = load_roq_fused_mg(rd, {
                {lp + ".mlp.gate_proj.weight", i0, I_local},
                {lp + ".mlp.up_proj.weight",   i0, I_local},
            }, H, r, rs.vram_bytes);
            dl.mlp_down = load_roq_mat_mg(rd, lp + ".mlp.down_proj.weight", r, tp_size_, 2, r, rs.vram_bytes, true);
        }
        df.all_ctx_kv = load_roq_fused_mg(rd, ctx_parts, H, r, rs.vram_bytes);
        df.d_k_norms_packed = upload_fp32_mg(k_norms_all.data(), k_norms_all.size(), r, rs.vram_bytes);

        if (r == 0) {
            df.sel_hidden_proj = load_roq_mat_mg(rd, "dflash.candidate_selector.hidden_projection.weight", 0, 1, 0, r, rs.vram_bytes, false);
            const auto* te_p = rd.find_tensor("dflash.candidate_selector.predecessor_codebook");
            const auto* te_s = rd.find_tensor("dflash.candidate_selector.successor_codebook");
            if (!te_p || !te_s) throw std::runtime_error("MuseGlimmer .roq missing DFlash-2 selector codebooks");
            ROQ_HIP_CHECK(hipMalloc(&df.d_pred_cb, te_p->data_bytes));
            ROQ_HIP_CHECK(hipMemcpy(df.d_pred_cb, rd.tensor_ptr(*te_p), te_p->data_bytes, hipMemcpyHostToDevice));
            rs.vram_bytes += te_p->data_bytes;
            ROQ_HIP_CHECK(hipMalloc(&df.d_succ_cb, te_s->data_bytes));
            ROQ_HIP_CHECK(hipMemcpy(df.d_succ_cb, rd.tensor_ptr(*te_s), te_s->data_bytes, hipMemcpyHostToDevice));
            rs.vram_bytes += te_s->data_bytes;
        }
        rs.df_scratch.allocate(cfg_, dfc, tp_size_, max_prefill_chunk_, r, r == 0);
        df.loaded = true;
        df_vram[r] = rs.vram_bytes - before;
    };
    if (tp_size_ == 2) runner_.run_both(load_rank);
    else load_rank(0);

    has_dflash_ = true;
    printf("[MuseGlimmer-DFlash2] Loaded %dL DFlash-2 Block-%d drafter from .roq (k=%d, %s, VRAM=+%.2f GB)\n",
           L, dfc.block_size, dfc.num_spec_tokens(),
           codec_name(ranks_[0].dflash.fc.codec),
           static_cast<double>(df_vram[0] + df_vram[1]) / 1e9);
    fflush(stdout);
    return true;
}

bool MuseGlimmerEngine::load_dflash_from_safetensors(const std::string& dir, bool quantize_ft) {
    if (has_dflash_) return true;
    fs::path cfg_p = fs::path(dir) / "config.json";
    if (!fs::exists(cfg_p)) return false;
    MuseGlimmerDFlashConfig dfc = MuseGlimmerDFlashConfig::from_file(cfg_p.string());
    SafeTensorsDir st(dir);
    if (!st.has_tensor("fc.weight") || !st.has_tensor("candidate_selector.predecessor_codebook")) {
        return false;
    }

    Codec df_codec = Codec::BF16;
    if (quantize_ft) {
        // Default to ROQ-PLAIN8 for on-the-fly SafeTensors attach: ~4s load, +3.3 GB VRAM, exact BF16 acceptance!
        df_codec = Codec::ROQ_PLAIN8;
        if (const char* env = std::getenv("ROQ_DFLASH_BF16"); env && env[0] == '1') {
            df_codec = Codec::BF16;
        } else if (const char* cenv = std::getenv("ROQ_DFLASH_CODEC")) {
            std::string cs(cenv);
            if (cs == "bf16")        df_codec = Codec::BF16;
            else if (cs == "plain8") df_codec = Codec::ROQ_PLAIN8;
            else if (cs == "ft60")   df_codec = Codec::ROQ_FT60;
            else if (cs == "ft50")   df_codec = Codec::ROQ_FT50;
            else if (cs == "ft40")   df_codec = Codec::ROQ_FT40;
            else if (cs == "ft35")   df_codec = Codec::ROQ_FT35;
            else if (cs == "ft30")   df_codec = Codec::ROQ_FT30;
        }
    }

    const int H = dfc.hidden_size;
    const int I_local = dfc.intermediate_size / tp_size_;
    const int local_q = dfc.num_attention_heads / tp_size_;
    const int local_kv = dfc.num_key_value_heads / tp_size_;
    const int L = dfc.num_hidden_layers;
    const int full_fc_cols = dfc.num_target_features() * cfg_.hidden_size;
    const int fc_cols = full_fc_cols / tp_size_;
    const bool use_ft = is_ft_codec(df_codec);

    auto build_mat_from_fp32 = [&](const std::vector<float>& fp, int rows, int cols,
                                   uint32_t seed, int dev, size_t& vram) -> DeviceMatrix {
        if (!use_ft) {
            std::vector<uint16_t> bf(fp.size());
            for (size_t i = 0; i < fp.size(); ++i) {
                uint32_t b; std::memcpy(&b, &fp[i], 4);
                bf[i] = static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
            }
            return upload_mat_mg(bf.data(), bf.size() * 2, Codec::BF16, 0, rows, cols, dev, vram, false);
        }
        uint32_t out_seed = ((rows & 127) == 0) ? ft_out_seed(seed) : 0u;
        auto pay = quantize_matrix_ft_gpu(fp.data(), rows, cols, df_codec, seed, out_seed, dev);
        return upload_mat_mg(pay.data(), pay.size(), df_codec, seed, rows, cols, dev, vram, false, out_seed);
    };

    auto slice_cols_fp32 = [&](const std::string& name, int rows, int full_cols, int c0, int c_cnt) {
        const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(name));
        std::vector<float> fp(static_cast<size_t>(rows) * c_cnt);
        for (int row = 0; row < rows; ++row) {
            const uint16_t* srow = src + static_cast<size_t>(row) * full_cols + c0;
            float* drow = fp.data() + static_cast<size_t>(row) * c_cnt;
            for (int c = 0; c < c_cnt; ++c) {
                uint32_t u = static_cast<uint32_t>(srow[c]) << 16;
                std::memcpy(&drow[c], &u, 4);
            }
        }
        return fp;
    };

    auto fuse_rows_fp32 = [&](const std::vector<std::tuple<std::string, int, int>>& parts, int cols) {
        int tot_r = 0;
        for (const auto& p : parts) tot_r += std::get<2>(p);
        std::vector<float> fp(static_cast<size_t>(tot_r) * cols);
        size_t cur = 0;
        for (const auto& p : parts) {
            const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(std::get<0>(p)));
            int r0 = std::get<1>(p), rn = std::get<2>(p);
            const uint16_t* s = src + static_cast<size_t>(r0) * cols;
            float* d = fp.data() + cur * cols;
            const size_t cnt = static_cast<size_t>(rn) * cols;
            for (size_t i = 0; i < cnt; ++i) {
                uint32_t u = static_cast<uint32_t>(s[i]) << 16;
                std::memcpy(&d[i], &u, 4);
            }
            cur += rn;
        }
        return fp;
    };

    auto t0 = std::chrono::steady_clock::now();
    size_t df_vram[2] = {0, 0};
    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& df = rs.dflash;
        const size_t before = rs.vram_bytes;
        df.fc_col_start = r * fc_cols;
        df.fc_col_count = fc_cols;

        auto fc_fp = slice_cols_fp32("fc.weight", H, full_fc_cols, df.fc_col_start, fc_cols);
        df.fc = build_mat_from_fp32(fc_fp, H, fc_cols, 0xDF000001u, r, rs.vram_bytes);

        auto hn = st.read_as_fp32("hidden_norm.weight");
        df.d_hidden_norm = upload_fp32_mg(hn.data(), H, r, rs.vram_bytes);
        auto fn = st.read_as_fp32("norm.weight");
        df.d_final_norm = upload_fp32_mg(fn.data(), H, r, rs.vram_bytes);

        std::vector<std::tuple<std::string, int, int>> ctx_parts;
        std::vector<float> k_norms_all(static_cast<size_t>(L) * 128, 1.0f);
        df.layers.resize(L);
        for (int l = 0; l < L; ++l) {
            auto& dl = df.layers[l];
            std::string lp = "layers." + std::to_string(l);
            const uint32_t lseed = 0xDF010000u + static_cast<uint32_t>(l) * 16u;

            auto in_n = st.read_as_fp32(lp + ".input_layernorm.weight");
            auto pa_n = st.read_as_fp32(lp + ".post_attention_layernorm.weight");
            auto qn_w = st.read_as_fp32(lp + ".self_attn.q_norm.weight");
            auto kn_w = st.read_as_fp32(lp + ".self_attn.k_norm.weight");
            dl.d_in_norm        = upload_fp32_mg(in_n.data(), H, r, rs.vram_bytes);
            dl.d_post_attn_norm = upload_fp32_mg(pa_n.data(), H, r, rs.vram_bytes);
            dl.d_q_norm         = upload_fp32_mg(qn_w.data(), 128, r, rs.vram_bytes);
            dl.d_k_norm         = upload_fp32_mg(kn_w.data(), 128, r, rs.vram_bytes);
            std::memcpy(k_norms_all.data() + static_cast<size_t>(l) * 128, kn_w.data(), 128 * sizeof(float));

            auto ab = st.read_as_fp32(lp + ".attention_conv.base_kernel");
            auto mb = st.read_as_fp32(lp + ".mlp_conv.base_kernel");
            dl.d_attn_conv_base = upload_fp32_mg(ab.data(), 4 * H, r, rs.vram_bytes);
            dl.d_mlp_conv_base  = upload_fp32_mg(mb.data(), 4 * H, r, rs.vram_bytes);
            // CRITICAL: Dynamic conv kernel_projection MUST stay exact BF16!
            const int conv_rows = 4 * dfc.conv_num_groups();
            dl.attn_conv_proj = load_bf16_rows_mg(st, lp + ".attention_conv.kernel_projection.weight", 0, conv_rows, H, r, rs.vram_bytes);
            dl.mlp_conv_proj  = load_bf16_rows_mg(st, lp + ".mlp_conv.kernel_projection.weight", 0, conv_rows, H, r, rs.vram_bytes);

            int q0 = r * local_q * 128, qn = local_q * 128;
            int kv0 = r * local_kv * 128, kvn = local_kv * 128;
            auto qkv_fp = fuse_rows_fp32({
                {lp + ".self_attn.q_proj.weight", q0, qn},
                {lp + ".self_attn.k_proj.weight", kv0, kvn},
                {lp + ".self_attn.v_proj.weight", kv0, kvn},
            }, H);
            dl.qkv = build_mat_from_fp32(qkv_fp, qn + 2 * kvn, H, lseed, r, rs.vram_bytes);
            ctx_parts.push_back({lp + ".self_attn.k_proj.weight", kv0, kvn});
            ctx_parts.push_back({lp + ".self_attn.v_proj.weight", kv0, kvn});

            auto wo_fp = slice_cols_fp32(lp + ".self_attn.o_proj.weight", H, dfc.num_attention_heads * 128, q0, qn);
            dl.wo = build_mat_from_fp32(wo_fp, H, qn, lseed + 1, r, rs.vram_bytes);

            int i0 = r * I_local;
            auto gu_fp = fuse_rows_fp32({
                {lp + ".mlp.gate_proj.weight", i0, I_local},
                {lp + ".mlp.up_proj.weight",   i0, I_local},
            }, H);
            dl.mlp_gate_up = build_mat_from_fp32(gu_fp, 2 * I_local, H, lseed + 2, r, rs.vram_bytes);

            auto dn_fp = slice_cols_fp32(lp + ".mlp.down_proj.weight", H, dfc.intermediate_size, i0, I_local);
            dl.mlp_down = build_mat_from_fp32(dn_fp, H, I_local, lseed + 3, r, rs.vram_bytes);
        }
        auto ctx_fp = fuse_rows_fp32(ctx_parts, H);
        df.all_ctx_kv = build_mat_from_fp32(ctx_fp, L * 2 * local_kv * 128, H, 0xDF000100u, r, rs.vram_bytes);
        df.d_k_norms_packed = upload_fp32_mg(k_norms_all.data(), k_norms_all.size(), r, rs.vram_bytes);

        if (r == 0) {
            df.sel_hidden_proj = load_bf16_rows_mg(st, "candidate_selector.hidden_projection.weight",
                                                   0, dfc.selector_rank, H, r, rs.vram_bytes);
            const auto& tp = st.info("candidate_selector.predecessor_codebook");
            const auto& ts_info = st.info("candidate_selector.successor_codebook");
            const size_t pbytes = tp.data_bytes;
            const size_t sbytes = ts_info.data_bytes;
            ROQ_HIP_CHECK(hipMalloc(&df.d_pred_cb, pbytes));
            ROQ_HIP_CHECK(hipMemcpy(df.d_pred_cb, st.data_ptr("candidate_selector.predecessor_codebook"), pbytes, hipMemcpyHostToDevice));
            rs.vram_bytes += pbytes;
            ROQ_HIP_CHECK(hipMalloc(&df.d_succ_cb, sbytes));
            ROQ_HIP_CHECK(hipMemcpy(df.d_succ_cb, st.data_ptr("candidate_selector.successor_codebook"), sbytes, hipMemcpyHostToDevice));
            rs.vram_bytes += sbytes;
        }
        rs.df_scratch.allocate(cfg_, dfc, tp_size_, max_prefill_chunk_, r, r == 0);
        df.loaded = true;
        df_vram[r] = rs.vram_bytes - before;
    };
    if (tp_size_ == 2) runner_.run_both(load_rank);
    else load_rank(0);

    // Release one-time on-the-fly quantizer staging scratch (~1.1 GB VRAM) so TP=1 + MTP fits 16 GB GPUs
    for (int r = 0; r < tp_size_; ++r) roq_ft_release_scratch_cache(r);

    cfg_.dflash = dfc;
    has_dflash_ = true;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[MuseGlimmer-DFlash2] Attached %dL %s DFlash-2 Block-%d drafter from %s (k=%d, VRAM=+%.2f GB, %.1fs)\n",
           L, codec_name(df_codec), dfc.block_size, dir.c_str(), dfc.num_spec_tokens(),
           static_cast<double>(df_vram[0] + df_vram[1]) / 1e9, sec);
    fflush(stdout);
    return true;
}

bool MuseGlimmerEngine::attach_mtp_from_dir(const std::string& model_dir) {
    if (has_dflash_) return true;
    if (!loaded_) return false;
    std::vector<std::string> candidates;
    if (const char* env = std::getenv("ROQ_DFLASH_DIR"); env && env[0] != '\0') {
        candidates.emplace_back(env);
    }
    if (!model_dir.empty()) {
        std::string clean = model_dir;
        while (clean.size() > 1 && clean.back() == '/') clean.pop_back();
        candidates.push_back(clean);
        candidates.push_back(clean + "-assistant");
        candidates.push_back((fs::path(clean) / "assistant").string());
    }
    for (const auto& cand : candidates) {
        std::error_code ec;
        if (!fs::is_directory(cand, ec)) continue;
        if (!fs::exists(fs::path(cand) / "config.json", ec)) continue;
        try {
            if (load_dflash_from_safetensors(cand, /*quantize_ft=*/!bf16_ref_mode_)) {
                return true;
            }
        } catch (const std::exception& e) {
            fprintf(stderr, "[MuseGlimmer-DFlash2] Skip candidate %s: %s\n", cand.c_str(), e.what());
        } catch (...) {
        }
    }
    return false;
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
    lora_reg_.clear_all();
    vision_.free_all();
    if (tp_size_ == 2) {
        runner_.stop();
        comm_.destroy();
        comm_b_.destroy();
        tp2_overlap_ = false;
    }
    for (int r = 0; r < tp_size_; ++r) ranks_[r].free_all();
    has_dflash_ = false;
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
    m.has_mtp = has_dflash_;
    m.has_vision = vision_.is_loaded();
    return m;
}

double MuseGlimmerEngine::vram_used_gb() const {
    size_t tot = vision_.vram_bytes();
    for (int r = 0; r < tp_size_; ++r) tot += ranks_[r].vram_bytes;
    return static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0) + lora_reg_.total_vram_gb();
}

int MuseGlimmerEngine::load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale) {
    LoraAdapterHost host;
    host.load(adapter_path);

    LoraRegistry::Adapter ad;
    ad.name = name;
    ad.path = adapter_path;
    ad.default_scale = default_scale;
    ad.max_rank = host.max_rank();
    ad.total_adapter_modules = static_cast<int>(host.num_projections());

    int matched_logical = 0;
    const int qn_loc  = (cfg_.num_attention_heads / tp_size_) * 128;
    const int kvn_loc = (cfg_.num_key_value_heads / tp_size_) * 128;
    const int I_loc   = cfg_.intermediate_size / tp_size_;

    // LM head
    if (const auto* p_lm = host.find("lm_head")) {
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            auto& rs = ranks_[r];
            LoraSlot slot = LoraRegistry::upload_col_split(*p_lm, rs.vocab_start, rs.vocab_count, r);
            ad.vram_bytes += slot.vram_bytes;
            ad.bindings.push_back({&rs.lm_head, slot});
        }
    }

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string lp = "model.layers." + std::to_string(l);
        const auto* pq = host.find_any({lp + ".self_attn.q_proj"});
        const auto* pk = host.find_any({lp + ".self_attn.k_proj"});
        const auto* pv = host.find_any({lp + ".self_attn.v_proj"});
        const auto* pg = host.find_any({lp + ".self_attn.gate_proj", lp + ".self_attn.g_proj"});
        const auto* po = host.find_any({lp + ".self_attn.o_proj"});
        const auto* pm_g = host.find_any({lp + ".mlp.gate_proj"});
        const auto* pm_u = host.find_any({lp + ".mlp.up_proj"});
        const auto* pm_d = host.find_any({lp + ".mlp.down_proj"});

        if (pq) ++matched_logical;
        if (pk) ++matched_logical;
        if (pv) ++matched_logical;
        if (pg) ++matched_logical;
        if (po) ++matched_logical;
        if (pm_g) ++matched_logical;
        if (pm_u) ++matched_logical;
        if (pm_d) ++matched_logical;

        for (int r = 0; r < tp_size_; ++r) {
            auto& ly = ranks_[r].layers[l];
            const int q0  = r * qn_loc;
            const int kv0 = r * kvn_loc;
            const int i0  = r * I_loc;

            if (!ly.split_qkvg) {
                if (pq || pk || pv || pg) {
                    LoraSlot slot = LoraRegistry::upload_segments_col_split(
                        {pq, pk, pv, pg}, {q0, kv0, kv0, q0}, {qn_loc, kvn_loc, kvn_loc, qn_loc}, r);
                    if (slot.d_A) { ad.vram_bytes += slot.vram_bytes; ad.bindings.push_back({&ly.qkvg_fused, slot}); }
                }
            } else {
                if (pq) {
                    LoraSlot s = LoraRegistry::upload_col_split(*pq, q0, qn_loc, r);
                    ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.wq, s});
                }
                if (ly.fused_kv_in_split) {
                    if (pk || pv) {
                        LoraSlot s = LoraRegistry::upload_segments_col_split({pk, pv}, {kv0, kv0}, {kvn_loc, kvn_loc}, r);
                        if (s.d_A) { ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.wkv, s}); }
                    }
                } else {
                    if (pk) {
                        LoraSlot s = LoraRegistry::upload_col_split(*pk, kv0, kvn_loc, r);
                        ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.wk, s});
                    }
                    if (pv) {
                        LoraSlot s = LoraRegistry::upload_col_split(*pv, kv0, kvn_loc, r);
                        ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.wv, s});
                    }
                }
                if (pg) {
                    LoraSlot s = LoraRegistry::upload_col_split(*pg, q0, qn_loc, r);
                    ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.wg, s});
                }
            }
            if (po) {
                LoraSlot s = LoraRegistry::upload_row_split(*po, q0, qn_loc, r);
                ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.wo, s});
            }

            if (!ly.split_mlp_gu) {
                if (pm_g || pm_u) {
                    LoraSlot s = LoraRegistry::upload_segments_col_split({pm_g, pm_u}, {i0, i0}, {I_loc, I_loc}, r);
                    if (s.d_A) { ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_gate_up, s}); }
                }
            } else {
                if (pm_g) {
                    LoraSlot s = LoraRegistry::upload_col_split(*pm_g, i0, I_loc, r);
                    ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_gate, s});
                }
                if (pm_u) {
                    LoraSlot s = LoraRegistry::upload_col_split(*pm_u, i0, I_loc, r);
                    ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_up, s});
                }
            }
            if (pm_d) {
                LoraSlot s = LoraRegistry::upload_row_split(*pm_d, i0, I_loc, r);
                ad.vram_bytes += s.vram_bytes; ad.bindings.push_back({&ly.mlp_down, s});
            }
        }
    }

    ad.matched_modules = matched_logical;
    const double mb = static_cast<double>(ad.vram_bytes) / (1024.0 * 1024.0);
    const int tot_mods = ad.total_adapter_modules;
    const int max_r = ad.max_rank;
    lora_reg_.register_adapter(std::move(ad));
    printf("[MuseGlimmer][LoRA] Loaded '%s' from %s (%d/%d modules matched, max_rank=%d, %.1f MB VRAM across TP=%d)\n",
           name.c_str(), adapter_path.c_str(), matched_logical, tot_mods, max_r, mb, tp_size_);
    return matched_logical;
}

bool MuseGlimmerEngine::set_active_lora(const std::string& name, float scale_mul) {
    if (lora_reg_.active_name() == name && std::fabs(lora_reg_.active_scale() - scale_mul) < 1e-6f) {
        return true;
    }
    if (!lora_reg_.set_active(name, scale_mul)) return false;
    destroy_decode_graphs();
    return true;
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
    auto add_lora = [&]() {
        if (W.lora) launch_lora_add(d_x, *W.lora, d_y, T, W.rows, 0, st);
    };
    if (W.codec == Codec::BF16) {
        launch_bf16_linear(d_x, reinterpret_cast<const uint16_t*>(W.d_ptr), d_y, T, W.rows, W.cols, st, accumulate);
        add_lora();
        return;
    }
    if (is_ft_codec(W.codec)) {
        launch_roq_ft_linear(d_x, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, st,
                             accumulate, W.hadamard_seed, W.out_fwht_seed, false, 0.0f);
        add_lora();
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
        add_lora();
        return;
    }
    const float* x_in = d_x;
    if (W.hadamard_seed != 0 && W.codec != Codec::ROQ_MXFP4) {
        launch_fwht128_rademacher(d_x, rs.scratch.d_x_rot, T, W.cols, W.hadamard_seed, false, st);
        x_in = rs.scratch.d_x_rot;
    }
    launch_roq_gemm_wmma(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks, st,
                         accumulate, W.is_soa, false, 0.0f, W.out_fwht_seed);
    add_lora();
}

void MuseGlimmerEngine::run_qkvg(int r, const float* d_x, const MgLayerWeightsGPU& ly, float* d_qkvg, int T) {
    if (!ly.split_qkvg) {
        run_linear(r, d_x, ly.qkvg_fused, d_qkvg, T, false);
        return;
    }
    const int qn = ly.wq.rows;
    const int kvn = ly.fused_kv_in_split ? (ly.wkv.rows / 2) : ly.wk.rows;
    const int stride = 2 * qn + 2 * kvn;
    auto apply_qkvg_lora = [&]() {
        hipStream_t st = ranks_[r].stream;
        if (ly.wq.lora) launch_lora_add(d_x, *ly.wq.lora, d_qkvg, T, stride, 0, st);
        if (ly.fused_kv_in_split) {
            if (ly.wkv.lora) launch_lora_add(d_x, *ly.wkv.lora, d_qkvg, T, stride, qn, st);
        } else {
            if (ly.wk.lora) launch_lora_add(d_x, *ly.wk.lora, d_qkvg, T, stride, qn, st);
            if (ly.wv.lora) launch_lora_add(d_x, *ly.wv.lora, d_qkvg, T, stride, qn + kvn, st);
        }
        if (ly.wg.lora) launch_lora_add(d_x, *ly.wg.lora, d_qkvg, T, stride, qn + 2 * kvn, st);
    };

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
            apply_qkvg_lora();
            return;
        }
        if (T >= 5 && T <= 16) {
            launch_roq_ft_qkvg_fused_wmma_m16(d_x, T, ly.wq.cols, ly.wq.hadamard_seed,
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
        apply_qkvg_lora();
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
        apply_qkvg_lora();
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
        if (ly.mlp_gate.lora) launch_lora_add(d_x, *ly.mlp_gate.lora, d_mlp_gu, T, 2 * in, 0, ranks_[r].stream);
        if (ly.mlp_up.lora)   launch_lora_add(d_x, *ly.mlp_up.lora,   d_mlp_gu, T, 2 * in, in, ranks_[r].stream);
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
        for (int sl = 0; sl < 2; ++sl) {
            if (dflash_draft_graph_exec_[sl][r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(dflash_draft_graph_exec_[sl][r]);
                dflash_draft_graph_exec_[sl][r] = nullptr;
            }
            if (dflash_verify_graph_exec_[sl][r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(dflash_verify_graph_exec_[sl][r]);
                dflash_verify_graph_exec_[sl][r] = nullptr;
            }
            if (dflash_verify_sample_graph_exec_[sl][r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(dflash_verify_sample_graph_exec_[sl][r]);
                dflash_verify_sample_graph_exec_[sl][r] = nullptr;
            }
        }
    }
    decode_graph_state_id_ = 0;
    decode_graph_kv_cap_ = 0;
    ft_scratch_gen_captured_ = 0;
    decode_sample_graph_state_id_ = 0;
    decode_sample_graph_kv_cap_ = 0;
    for (int sl = 0; sl < 2; ++sl) {
        dflash_draft_graph_state_id_[sl] = 0;
        dflash_verify_graph_state_id_[sl] = 0;
        dflash_verify_graph_kv_cap_[sl] = 0;
        dflash_verify_sample_graph_state_id_[sl] = 0;
        dflash_verify_sample_graph_kv_cap_[sl] = 0;
    }
}

// ============================================================================
// TP=2 Prefill Compute/Comm Overlap Init (High-Priority ACE Stream + Bounded-CU P2P)
// ============================================================================
void MuseGlimmerEngine::init_tp2_overlap(int H) {
    tp2_overlap_ = false;
    if (tp_size_ != 2) return;
    if (const char* env = std::getenv("ROQ_TP2_OVERLAP"); env && env[0] == '0') {
        printf("[MuseGlimmer] TP=2 prefill overlap DISABLED (ROQ_TP2_OVERLAP=0)\n");
        return;
    }
    tp2_ovl_min_t_ = 640;
    tp2_ovl_pb_    = 2;
    tp2_ovl_rb_    = 16;
    if (const char* e = std::getenv("ROQ_TP2_OVL_MIN_T")) tp2_ovl_min_t_ = std::max(128, std::atoi(e));
    if (const char* e = std::getenv("ROQ_TP2_OVL_PB"))    tp2_ovl_pb_    = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("ROQ_TP2_OVL_RB"))    tp2_ovl_rb_    = std::max(0, std::atoi(e));

    const int b_max = max_prefill_chunk_ / 2 + 64;
    comm_b_.init(static_cast<int>(static_cast<size_t>(b_max) * H));

    auto cleanup = [&]() {
        for (int q = 0; q < 2; ++q) {
            auto& rq = ranks_[q];
            (void)hipSetDevice(rq.device_id);
            if (rq.comm_stream) { (void)hipStreamDestroy(rq.comm_stream); rq.comm_stream = nullptr; }
            for (hipEvent_t& ev : rq.ovl_events) {
                if (ev) { (void)hipEventDestroy(ev); ev = nullptr; }
            }
            rq.ovl_events.clear();
        }
        comm_b_.destroy();
    };

    const size_t n_ev = static_cast<size_t>(cfg_.num_hidden_layers) * MG_EV_PER_LAYER;
    for (int r = 0; r < 2; ++r) {
        auto& rs = ranks_[r];
        ROQ_HIP_CHECK(hipSetDevice(rs.device_id));
        int least_p = 0, greatest_p = 0;
        (void)hipDeviceGetStreamPriorityRange(&least_p, &greatest_p);
        bool ok = (hipStreamCreateWithPriority(&rs.comm_stream, hipStreamNonBlocking, greatest_p) == hipSuccess);
        rs.ovl_events.assign(n_ev, nullptr);
        for (size_t i = 0; ok && i < n_ev; ++i) {
            ok = (hipEventCreateWithFlags(&rs.ovl_events[i], hipEventDisableTiming) == hipSuccess);
        }
        if (!ok) {
            fprintf(stderr, "[MuseGlimmer] TP=2 overlap stream/event init failed on rank %d; using serial prefill\n", r);
            cleanup();
            return;
        }
    }
    tp2_overlap_ = true;
    printf("[MuseGlimmer] TP=2 prefill overlap ENABLED (hi-prio comm stream, pb=%d, rb=%d, min_T=%d, %zu events/rank, comm_b=%.1f MiB/GPU)\n",
           tp2_ovl_pb_, tp2_ovl_rb_, tp2_ovl_min_t_, n_ev,
           2.0 * static_cast<double>(b_max) * H * sizeof(float) / (1024.0 * 1024.0));
}

// ============================================================================
// DFlash-2 Block-16 Speculative Drafting & Static-Graph Verification
// ============================================================================
void MuseGlimmerEngine::capture_aux_hidden_rank(int r, int layer_idx, const float* d_res, int T,
                                                int row_off, hipStream_t stream_override) {
    int feat_idx = -1;
    const auto& tids = cfg_.dflash.target_layer_ids;
    for (int i = 0; i < static_cast<int>(tids.size()); ++i) {
        if (tids[i] == layer_idx) { feat_idx = i; break; }
    }
    if (feat_idx < 0) return;
    const int H = cfg_.hidden_size;
    const auto& df = ranks_[r].dflash;
    const auto& df_sc = ranks_[r].df_scratch;
    const int f0 = feat_idx * H;
    const int f1 = f0 + H;
    const int ov_lo = std::max(f0, df.fc_col_start);
    const int ov_hi = std::min(f1, df.fc_col_start + df.fc_col_count);
    if (ov_lo < ov_hi) {
        float* d_dst = df_sc.d_aux_cat + static_cast<size_t>(row_off) * df.fc_col_count;
        hipStream_t st_use = stream_override ? stream_override : ranks_[r].stream;
        launch_mg_copy_rows_strided(d_res + (ov_lo - f0), d_dst,
                                    T, ov_hi - ov_lo, df.fc_col_count,
                                    ov_lo - df.fc_col_start, st_use, H);
    }
}

void MuseGlimmerEngine::commit_dflash_ctx_kv_rank(int r, MuseGlimmerSequenceState& st,
                                                  int pos_start, int n_tok) {
    if (n_tok <= 0 || !has_dflash_ || !st.has_dflash_kv) return;
    auto& rs = ranks_[r];
    const auto& df = rs.dflash;
    auto& df_sc = rs.df_scratch;
    hipStream_t stream = rs.stream;
    const auto& dfc = cfg_.dflash;
    const int H = dfc.hidden_size;
    const int L = dfc.num_hidden_layers;
    const int local_kv = dfc.num_key_value_heads / tp_size_;

    const int t_skip = (n_tok > st.df_ring_cap) ? (n_tok - st.df_ring_cap) : 0;
    for (int t0 = t_skip; t0 < n_tok; t0 += MgDFlashScratchGPU::kMaxCtxChunk) {
        const int tc = std::min(MgDFlashScratchGPU::kMaxCtxChunk, n_tok - t0);
        const float* aux_ptr = df_sc.d_aux_cat + static_cast<size_t>(t0) * df.fc_col_count;
        run_linear(r, aux_ptr, df.fc, df_sc.d_ctx_h, tc, false);
        if (tp_size_ == 2) {
            if (tc <= 16) {
                comm_.allreduce_sum_bf16_rmsnorm(r, df_sc.d_ctx_h, df.d_hidden_norm,
                                                 df_sc.d_ctx_norm, tc, H, dfc.rms_norm_eps, stream);
            } else {
                comm_.allreduce_sum(r, df_sc.d_ctx_h, tc * H, stream);
                launch_mg_std_rmsnorm(df_sc.d_ctx_h, df.d_hidden_norm, df_sc.d_ctx_norm,
                                      tc, H, dfc.rms_norm_eps, stream);
            }
        } else {
            launch_mg_std_rmsnorm(df_sc.d_ctx_h, df.d_hidden_norm, df_sc.d_ctx_norm,
                                  tc, H, dfc.rms_norm_eps, stream);
        }
        run_linear(r, df_sc.d_ctx_norm, df.all_ctx_kv, df_sc.d_ctx_kv, tc, false);
        launch_mg_dflash_ctx_kv_store(df_sc.d_ctx_kv, df.d_k_norms_packed,
                                      st.ranks[r].d_df_k_ring, st.ranks[r].d_df_v_ring,
                                      L, st.df_ring_cap, tc, pos_start + t0, nullptr,
                                      local_kv, dfc.rms_norm_eps, dfc.rope_theta, stream);
    }
}

void MuseGlimmerEngine::commit_dflash_ctx_kv(MuseGlimmerSequenceState& st,
                                             int pos_start, int n_tok, bool sync) {
    if (n_tok <= 0 || !has_dflash_ || !st.has_dflash_kv) return;
    auto run_r = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        commit_dflash_ctx_kv_rank(r, st, pos_start, n_tok);
        if (sync) ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
    };
    if (tp_size_ == 2) runner_.run_both(run_r);
    else run_r(0);
    st.dflash_synced_pos = pos_start + n_tok;
}

void MuseGlimmerEngine::launch_dflash_draft_rank(int r, MuseGlimmerSequenceState& st, int B_eff) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    const auto& df = rs.dflash;
    auto& df_sc = rs.df_scratch;
    hipStream_t stream = rs.stream;
    const auto& dfc = cfg_.dflash;

    const int B = B_eff;                 // 8 or 16
    const int S = B_eff - 1;             // 7 or 15
    const int H = dfc.hidden_size;
    const int I_local = dfc.intermediate_size / tp_size_;
    const int local_q = dfc.num_attention_heads / tp_size_;
    const int local_kv = dfc.num_key_value_heads / tp_size_;
    const int L = dfc.num_hidden_layers;
    const size_t ring_layer_elems = static_cast<size_t>(st.df_ring_cap) * local_kv * 128;

    static const bool norm_embed = []() {
        const char* env = std::getenv("ROQ_DFLASH_NORM_EMBED");
        return (env && env[0] == '1');
    }();
    static const bool force_softcap = []() {
        const char* env = std::getenv("ROQ_DFLASH_SOFTCAP");
        return (env && env[0] == '1');
    }();

    if (norm_embed) {
        launch_mg_embed_norm(df_sc.d_df_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                             df_sc.d_df_res, B, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
    } else {
        launch_mg_embed_raw(df_sc.d_df_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                            df_sc.d_df_res, B, H, dfc.input_embedding_scale, stream, rs.tok_emb.hadamard_seed);
    }
    launch_mg_std_rmsnorm(df_sc.d_df_res, df.layers[0].d_in_norm, df_sc.d_df_norm, B, H, dfc.rms_norm_eps, stream);

    for (int l = 0; l < L; ++l) {
        const auto& dl = df.layers[l];
        // Attention block with grouped dynamic conv wrapper
        run_linear(r, df_sc.d_df_norm, dl.attn_conv_proj, df_sc.d_df_conv_coeff, B, false);
        launch_mg_dflash_grouped_conv(df_sc.d_df_norm, df_sc.d_df_conv_coeff, dl.d_attn_conv_base,
                                      df_sc.d_df_conv_in, 0, B, H, dfc.conv_group_size, B, stream);
        run_linear(r, df_sc.d_df_conv_in, dl.qkv, df_sc.d_df_qkv, B, false);
        launch_mg_dflash_qkv_norm_rope(df_sc.d_df_qkv, dl.d_q_norm, dl.d_k_norm,
                                       B, 0, df_sc.d_df_pos, local_q, local_kv,
                                       dfc.rms_norm_eps, dfc.rope_theta, stream);
        launch_mg_dflash_attn_wmma(df_sc.d_df_qkv,
                                   st.ranks[r].d_df_k_ring + static_cast<size_t>(l) * ring_layer_elems,
                                   st.ranks[r].d_df_v_ring + static_cast<size_t>(l) * ring_layer_elems,
                                   df_sc.d_df_attn_out, st.df_ring_cap, dfc.sliding_window,
                                   B, 0, df_sc.d_df_pos, local_q, local_kv, stream, sc.d_attn_split);
        run_linear(r, df_sc.d_df_attn_out, dl.wo, df_sc.d_df_sub, B, false);
        if (tp_size_ == 2) comm_.allreduce_sum(r, df_sc.d_df_sub, B * H, stream);
        launch_mg_dflash_grouped_conv(df_sc.d_df_sub, df_sc.d_df_conv_coeff, dl.d_attn_conv_base,
                                      df_sc.d_df_sub_conv, 1, B, H, dfc.conv_group_size, B, stream);
        launch_mg_dflash_res_add_std_rmsnorm(df_sc.d_df_res, df_sc.d_df_sub_conv,
                                             dl.d_post_attn_norm, df_sc.d_df_norm, B, H, dfc.rms_norm_eps, stream);

        // MLP block with grouped dynamic conv wrapper
        run_linear(r, df_sc.d_df_norm, dl.mlp_conv_proj, df_sc.d_df_conv_coeff, B, false);
        launch_mg_dflash_grouped_conv(df_sc.d_df_norm, df_sc.d_df_conv_coeff, dl.d_mlp_conv_base,
                                      df_sc.d_df_conv_in, 0, B, H, dfc.conv_group_size, B, stream);
        run_linear(r, df_sc.d_df_conv_in, dl.mlp_gate_up, df_sc.d_df_mlp_gu, B, false);
        launch_mg_swiglu(df_sc.d_df_mlp_gu, df_sc.d_df_mlp_act, B, I_local, stream);
        run_linear(r, df_sc.d_df_mlp_act, dl.mlp_down, df_sc.d_df_sub, B, false);
        if (tp_size_ == 2) comm_.allreduce_sum(r, df_sc.d_df_sub, B * H, stream);
        launch_mg_dflash_grouped_conv(df_sc.d_df_sub, df_sc.d_df_conv_coeff, dl.d_mlp_conv_base,
                                      df_sc.d_df_sub_conv, 1, B, H, dfc.conv_group_size, B, stream);
        const float* next_w = (l + 1 < L) ? df.layers[l + 1].d_in_norm : df.d_final_norm;
        launch_mg_dflash_res_add_std_rmsnorm(df_sc.d_df_res, df_sc.d_df_sub_conv,
                                             next_w, df_sc.d_df_norm, B, H, dfc.rms_norm_eps, stream);
    }

    // Mask slots 1..S -> shared target lm_head + exact Top-16 + Rank-0 selector hidden_projection
    const float* H_mask = df_sc.d_df_norm + static_cast<size_t>(H);
    run_linear(r, H_mask, rs.lm_head, sc.d_logits, S, false);
    if (dfc.final_logit_softcapping > 0.0f) {
        launch_mg_logit_softcap(sc.d_logits, S, rs.vocab_count, dfc.output_multiplier, dfc.final_logit_softcapping, stream);
    } else if (force_softcap) {
        launch_mg_logit_softcap(sc.d_logits, S, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
    }
    launch_mg_logits_topk16(sc.d_logits, S, rs.vocab_count,
                            df_sc.d_df_topk_blk_v, df_sc.d_df_topk_blk_i,
                            df_sc.d_df_topk_v, df_sc.d_df_topk_i, stream);
    if (r == 0) {
        run_linear(0, H_mask, df.sel_hidden_proj, df_sc.d_sel_h_proj, S, false);
    } else if (tp_size_ == 2 && comm_.p2p_direct) {
        // Device-side P2P push of Rank 1's [S, 16] top-k straight to GPU 0's fine-grained VRAM (zero host sync!)
        auto& sc0 = ranks_[0].df_scratch;
        launch_mg_dflash2_tp2_push_topk(df_sc.d_df_topk_v, df_sc.d_df_topk_i,
                                        sc0.d_peer_topk_v, sc0.d_peer_topk_i,
                                        sc0.d_peer_topk_flag, df_sc.d_p2p_topk_seq,
                                        S, dfc.selector_top_k, MgDFlashScratchGPU::kPeerTopkStride, stream);
    }
}

void MuseGlimmerEngine::launch_dflash_verify_rank(int r, MuseGlimmerSequenceState& st, bool topk_mode, int B_eff) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    auto& df_sc = rs.df_scratch;
    hipStream_t stream = rs.stream;
    const int B = B_eff; // 8 or 16
    const int H = cfg_.hidden_size;
    const int local_q = cfg_.num_attention_heads / tp_size_;
    const int local_kv = cfg_.num_key_value_heads / tp_size_;
    const int I_local = cfg_.intermediate_size / tp_size_;

    launch_mg_embed_norm(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                         sc.d_res, B, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
    launch_mg_centered_rmsnorm(sc.d_res, rs.layers[0].d_in_norm, sc.d_norm, B, H, cfg_.rms_norm_eps, stream);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& ly = rs.layers[l];
        auto& kv = st.ranks[r].kv[l];

        run_qkvg(r, sc.d_norm, ly, sc.d_qkvg, B);
        launch_mg_qkv_prep_and_kv_write(sc.d_qkvg, kv, B, 0, sc.d_pos,
                                        local_q, local_kv, cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
        launch_mg_gqa_attn_gate(sc.d_qkvg, kv, sc.d_attn_out, sc.d_attn_split,
                                B, 0, sc.d_pos, local_q, local_kv,
                                ly.is_local ? cfg_.sliding_window : 0, stream);
        run_linear(r, sc.d_attn_out, ly.wo, sc.d_sub_out, B, false);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                    ly.d_post_attn_n, cfg_.post_norm_eps,
                                                    ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                    sc.d_norm, H, stream, B);
        } else {
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_attn_n, cfg_.post_norm_eps,
                                           ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                           sc.d_norm, B, H, stream);
        }

        run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, B);
        launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, B, I_local, stream);
        run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, B, false);
        const bool has_next = (l + 1 < cfg_.num_hidden_layers);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                    ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                    has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                    has_next ? sc.d_norm : nullptr, H, stream, B);
        } else {
            launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                           ly.d_post_ffn_n, cfg_.post_norm_eps,
                                           has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                           has_next ? sc.d_norm : nullptr, B, H, stream);
        }
        // Capture target aux hidden states after layers {1, 13, 25, 37, 49}
        capture_aux_hidden_rank(r, l, sc.d_res, B);
    }

    launch_mg_std_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, B, H, cfg_.rms_norm_eps, stream);
    // Single WMMA pass over lm_head for all B verify rows (reads lm_head 1x!)
    run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, B, false);
    if (topk_mode) {
        launch_mg_logit_softcap(sc.d_logits, B, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
        launch_roq_logits_topk_sumexp(sc.d_logits, B, rs.vocab_count, 1.0f, sc.topk_sc.d_inv_temp,
                                      sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                      df_sc.d_v16_blk_max, df_sc.d_v16_blk_sum,
                                      df_sc.d_v16_out_vals, df_sc.d_v16_out_idx,
                                      df_sc.d_v16_out_max, df_sc.d_v16_out_sum, stream);
    } else {
        // Monotonic softcap preserves argmax bit-exactly -> skip softcap on greedy verify!
        launch_mg_argmax(sc.d_logits, B, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
    }
}

void MuseGlimmerEngine::capture_dflash_draft_graphs(MuseGlimmerSequenceState& st, int B_eff) {
    const int sl = (B_eff <= 8) ? 0 : 1;
    for (int r = 0; r < 2; ++r) {
        if (dflash_draft_graph_exec_[sl][r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(dflash_draft_graph_exec_[sl][r]);
            dflash_draft_graph_exec_[sl][r] = nullptr;
        }
    }
    auto cap_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
        ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        launch_dflash_draft_rank(r, st, B_eff);
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamEndCapture(s, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&dflash_draft_graph_exec_[sl][r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) runner_.run_both(cap_rank);
    else cap_rank(0);
    dflash_draft_graph_state_id_[sl] = st.state_id;
    ft_scratch_gen_captured_ = get_ft_act_scratch_gen(0) + (tp_size_ == 2 ? get_ft_act_scratch_gen(1) : 0);
}

void MuseGlimmerEngine::capture_dflash_verify_graphs(MuseGlimmerSequenceState& st, bool topk_mode, int B_eff) {
    const int sl = (B_eff <= 8) ? 0 : 1;
    hipGraphExec_t* dst = topk_mode ? dflash_verify_sample_graph_exec_[sl] : dflash_verify_graph_exec_[sl];
    for (int r = 0; r < 2; ++r) {
        if (dst[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(dst[r]);
            dst[r] = nullptr;
        }
    }
    auto cap_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
        ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        launch_dflash_verify_rank(r, st, topk_mode, B_eff);
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamEndCapture(s, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&dst[r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) runner_.run_both(cap_rank);
    else cap_rank(0);
    if (topk_mode) {
        dflash_verify_sample_graph_state_id_[sl] = st.state_id;
        dflash_verify_sample_graph_kv_cap_[sl] = st.kv_capacity;
    } else {
        dflash_verify_graph_state_id_[sl] = st.state_id;
        dflash_verify_graph_kv_cap_[sl] = st.kv_capacity;
    }
    ft_scratch_gen_captured_ = get_ft_act_scratch_gen(0) + (tp_size_ == 2 ? get_ft_act_scratch_gen(1) : 0);
}

void MuseGlimmerEngine::run_dflash_draft_step(int32_t anchor_tok, MuseGlimmerSequenceState& st,
                                              float temperature, uint64_t rng_seed, int B_eff,
                                              int32_t out_drafts[15],
                                              int32_t out_cand_ids[15][16],
                                              float out_realized_scores[15][16]) {
    static const bool use_graph = []() {
        const char* env = std::getenv("ROQ_GRAPH");
        return !(env && env[0] == '0');
    }();
    const auto& dfc = cfg_.dflash;
    const int B = B_eff;                 // 8 or 16
    const int S = B_eff - 1;             // 7 or 15
    const int sl = (B_eff <= 8) ? 0 : 1;
    const int K = dfc.selector_top_k;    // 16
    const int ctx_len = st.cur_pos;

    int32_t h_query[16];
    h_query[0] = anchor_tok;
    for (int i = 1; i < B; ++i) h_query[i] = dfc.mask_token_id;

    const uint64_t cur_ft_gen = get_ft_act_scratch_gen(0) + (tp_size_ == 2 ? get_ft_act_scratch_gen(1) : 0);
    if (ft_scratch_gen_captured_ != 0 && cur_ft_gen != ft_scratch_gen_captured_) {
        destroy_decode_graphs();
    }
    if (use_graph && (dflash_draft_graph_exec_[sl][0] == nullptr || dflash_draft_graph_state_id_[sl] != st.state_id)) {
        capture_dflash_draft_graphs(st, B_eff);
    }

    if (tp_size_ == 1) {
        ROQ_HIP_CHECK(hipSetDevice(0));
        auto& rs = ranks_[0];
        auto& df = rs.dflash;
        auto& df_sc = rs.df_scratch;
        hipStream_t s = rs.stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_tokens, h_query, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_pos, &ctx_len, sizeof(int32_t), hipMemcpyHostToDevice, s));
        if (use_graph) ROQ_HIP_CHECK(hipGraphLaunch(dflash_draft_graph_exec_[sl][0], s));
        else launch_dflash_draft_rank(0, st, B_eff);

        const bool want_scores = (temperature > 1e-5f);
        launch_mg_dflash2_selector_walk(df_sc.d_df_topk_i, df_sc.d_df_topk_v, df_sc.d_sel_h_proj,
                                        df.d_pred_cb, df.d_succ_cb, anchor_tok, nullptr,
                                        S, K, dfc.selector_rank, cfg_.vocab_size,
                                        temperature, rng_seed, df_sc.d_sel_draft_toks,
                                        want_scores ? df_sc.d_sel_scores : nullptr, s);
        ROQ_HIP_CHECK(hipMemcpyAsync(out_drafts, df_sc.d_sel_draft_toks, S * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        if (want_scores) {
            ROQ_HIP_CHECK(hipMemcpyAsync(out_cand_ids, df_sc.d_df_topk_i, static_cast<size_t>(S) * K * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(out_realized_scores, df_sc.d_sel_scores, static_cast<size_t>(S) * K * sizeof(float), hipMemcpyDeviceToHost, s));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
        return;
    }

    // TP=2 Fast Path (p2p_direct): 100% device-side P2P Top-16 merge + selector walk -> ONE host sync!
    if (comm_.p2p_direct) {
        const bool want_scores = (temperature > 1e-5f);
        auto step_r = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            auto& df_sc = rs.df_scratch;
            hipStream_t s = rs.stream;
            ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_tokens, h_query, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_pos, &ctx_len, sizeof(int32_t), hipMemcpyHostToDevice, s));
            if (use_graph) ROQ_HIP_CHECK(hipGraphLaunch(dflash_draft_graph_exec_[sl][r], s));
            else launch_dflash_draft_rank(r, st, B_eff);
            if (r == 0) {
                auto& df0 = rs.dflash;
                launch_mg_dflash2_tp2_merge_selector_walk(
                    df_sc.d_df_topk_v, df_sc.d_df_topk_i, ranks_[0].vocab_start,
                    df_sc.d_peer_topk_v, df_sc.d_peer_topk_i, ranks_[1].vocab_start,
                    df_sc.d_peer_topk_flag, df_sc.d_p2p_topk_seq, MgDFlashScratchGPU::kPeerTopkStride,
                    df_sc.d_sel_h_proj, df0.d_pred_cb, df0.d_succ_cb, anchor_tok,
                    S, K, dfc.selector_rank, cfg_.vocab_size, temperature, rng_seed,
                    df_sc.d_sel_draft_toks,
                    want_scores ? df_sc.d_sel_cand_ids : nullptr,
                    want_scores ? df_sc.d_sel_scores   : nullptr, s);
                ROQ_HIP_CHECK(hipMemcpyAsync(out_drafts, df_sc.d_sel_draft_toks, S * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                if (want_scores) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(out_cand_ids, df_sc.d_sel_cand_ids, static_cast<size_t>(S) * K * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    ROQ_HIP_CHECK(hipMemcpyAsync(out_realized_scores, df_sc.d_sel_scores, static_cast<size_t>(S) * K * sizeof(float), hipMemcpyDeviceToHost, s));
                }
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
            }
            // Rank 1 needs zero host sync here: GPU 0's acquire on d_peer_topk_flag proves Rank 1 finished draft!
        };
        runner_.run_both(step_r);
        return;
    }

    // TP=2 Fallback (!p2p_direct): host merge
    float   h_v[2][15][16]{};
    int32_t h_i[2][15][16]{};
    auto step_r = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& df_sc = rs.df_scratch;
        hipStream_t s = rs.stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_tokens, h_query, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_pos, &ctx_len, sizeof(int32_t), hipMemcpyHostToDevice, s));
        if (use_graph) ROQ_HIP_CHECK(hipGraphLaunch(dflash_draft_graph_exec_[sl][r], s));
        else launch_dflash_draft_rank(r, st, B_eff);
        ROQ_HIP_CHECK(hipMemcpyAsync(h_v[r], df_sc.d_df_topk_v, static_cast<size_t>(S) * K * sizeof(float), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(h_i[r], df_sc.d_df_topk_i, static_cast<size_t>(S) * K * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };
    runner_.run_both(step_r);

    float   merged_v[15][16]{};
    int32_t merged_i[15][16]{};
    const int vs0 = ranks_[0].vocab_start;
    const int vs1 = ranks_[1].vocab_start;
    for (int step = 0; step < S; ++step) {
        int a = 0, b = 0;
        for (int k = 0; k < K; ++k) {
            if (b >= K || (a < K && h_v[0][step][a] >= h_v[1][step][b])) {
                merged_v[step][k] = h_v[0][step][a];
                merged_i[step][k] = vs0 + h_i[0][step][a];
                ++a;
            } else {
                merged_v[step][k] = h_v[1][step][b];
                merged_i[step][k] = vs1 + h_i[1][step][b];
                ++b;
            }
        }
    }

    const bool want_scores = (temperature > 1e-5f);
    if (want_scores) {
        std::memcpy(out_cand_ids, merged_i, static_cast<size_t>(S) * K * sizeof(int32_t));
    }

    ROQ_HIP_CHECK(hipSetDevice(0));
    auto& df0 = ranks_[0].dflash;
    auto& sc0 = ranks_[0].df_scratch;
    hipStream_t s0 = ranks_[0].stream;
    ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_cand_ids, merged_i, static_cast<size_t>(S) * K * sizeof(int32_t), hipMemcpyHostToDevice, s0));
    ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_unary,    merged_v, static_cast<size_t>(S) * K * sizeof(float),   hipMemcpyHostToDevice, s0));
    launch_mg_dflash2_selector_walk(sc0.d_sel_cand_ids, sc0.d_sel_unary, sc0.d_sel_h_proj,
                                    df0.d_pred_cb, df0.d_succ_cb, anchor_tok, nullptr,
                                    S, K, dfc.selector_rank, cfg_.vocab_size,
                                    temperature, rng_seed, sc0.d_sel_draft_toks,
                                    want_scores ? sc0.d_sel_scores : nullptr, s0);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_drafts, sc0.d_sel_draft_toks, S * sizeof(int32_t), hipMemcpyDeviceToHost, s0));
    if (want_scores) {
        ROQ_HIP_CHECK(hipMemcpyAsync(out_realized_scores, sc0.d_sel_scores, static_cast<size_t>(S) * K * sizeof(float), hipMemcpyDeviceToHost, s0));
    }
    ROQ_HIP_CHECK(hipStreamSynchronize(s0));
}

void MuseGlimmerEngine::run_dflash_verify_step(const int32_t verify_ids[16], int n_drafts, int B_eff,
                                               MuseGlimmerSequenceState& st,
                                               float temperature, float top_p, std::mt19937& rng,
                                               const int32_t cand_ids[15][16],
                                               const float realized_scores[15][16],
                                               int& out_n_acc, int32_t& out_bonus_next) {
    static const bool use_graph = []() {
        const char* env = std::getenv("ROQ_GRAPH");
        return !(env && env[0] == '0');
    }();
    const int B = B_eff; // 8 or 16
    const int sl = (B_eff <= 8) ? 0 : 1;
    const int K = cfg_.dflash.selector_top_k;
    const int pos = st.cur_pos;
    if (st.ensure_capacity(pos + B)) destroy_decode_graphs();

    const uint64_t cur_ft_gen = get_ft_act_scratch_gen(0) + (tp_size_ == 2 ? get_ft_act_scratch_gen(1) : 0);
    if (ft_scratch_gen_captured_ != 0 && cur_ft_gen != ft_scratch_gen_captured_) {
        destroy_decode_graphs();
    }

    const bool topk_mode = (temperature > 1e-5f);
    if (use_graph) {
        if (topk_mode) {
            if (dflash_verify_sample_graph_exec_[sl][0] == nullptr ||
                dflash_verify_sample_graph_state_id_[sl] != st.state_id ||
                dflash_verify_sample_graph_kv_cap_[sl] != st.kv_capacity) {
                capture_dflash_verify_graphs(st, true, B_eff);
            }
        } else {
            if (dflash_verify_graph_exec_[sl][0] == nullptr ||
                dflash_verify_graph_state_id_[sl] != st.state_id ||
                dflash_verify_graph_kv_cap_[sl] != st.kv_capacity) {
                capture_dflash_verify_graphs(st, false, B_eff);
            }
        }
    }

    const float inv_temp = topk_mode ? (1.0f / temperature) : 1.0f;
    float   h_val[2][16]{};
    int32_t h_idx[2][16]{};
    float   h_tk_vals[2][16][64]{};
    int32_t h_tk_idx[2][16][64]{};
    float   h_tk_max[2][16]{};
    float   h_tk_sum[2][16]{};

    auto exec_r = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        auto& df_sc = ranks_[r].df_scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, verify_ids, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, s));
        if (topk_mode) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &inv_temp, sizeof(float), hipMemcpyHostToDevice, s));
        }
        if (use_graph) {
            ROQ_HIP_CHECK(hipGraphLaunch(topk_mode ? dflash_verify_sample_graph_exec_[sl][r] : dflash_verify_graph_exec_[sl][r], s));
        } else {
            launch_dflash_verify_rank(r, st, topk_mode, B_eff);
        }
        if (!topk_mode) {
            ROQ_HIP_CHECK(hipMemcpyAsync(h_val[r], sc.d_argmax_val, B * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_idx[r], sc.d_argmax_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        } else {
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_vals[r], df_sc.d_v16_out_vals, static_cast<size_t>(B) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_idx[r],  df_sc.d_v16_out_idx,  static_cast<size_t>(B) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[r],  df_sc.d_v16_out_max,  B * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[r],  df_sc.d_v16_out_sum,  B * sizeof(float), hipMemcpyDeviceToHost, s));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };
    if (tp_size_ == 2) runner_.run_both(exec_r);
    else exec_r(0);

    // Exact Lossless Verification (Bit-Exact Greedy OR Exact Speculative Rejection Sampling)
    int n_acc = 0;
    int32_t bonus_next = 0;
    if (!topk_mode) {
        int32_t pred[16]{};
        for (int k = 0; k < B; ++k) {
            int br = (tp_size_ == 2 && h_val[1][k] > h_val[0][k]) ? 1 : 0;
            pred[k] = ranks_[br].vocab_start + h_idx[br][k];
        }
        while (n_acc < n_drafts && pred[n_acc] == verify_ids[n_acc + 1]) ++n_acc;
        bonus_next = pred[n_acc];
    } else {
        int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        bool rejected = false;
        for (int k = 0; k < n_drafts; ++k) {
            float smax[2] = {h_tk_max[0][k], (tp_size_ == 2) ? h_tk_max[1][k] : -1e30f};
            float ssum[2] = {h_tk_sum[0][k], (tp_size_ == 2) ? h_tk_sum[1][k] : 0.0f};
            float svals[2][64]{};
            int32_t sidx[2][64]{};
            std::memcpy(svals[0], h_tk_vals[0][k], 64 * sizeof(float));
            std::memcpy(sidx[0],  h_tk_idx[0][k],  64 * sizeof(int32_t));
            if (tp_size_ == 2) {
                std::memcpy(svals[1], h_tk_vals[1][k], 64 * sizeof(float));
                std::memcpy(sidx[1],  h_tk_idx[1][k],  64 * sizeof(int32_t));
            }
            TopKDist p_dist;
            build_topk_dist_from_shards(tp_size_, vstarts, smax, ssum, svals, sidx,
                                        temperature, top_p, p_dist, 64);

            // Build exact draft distribution q_dist over the K=16 candidates from realized selector scores
            TopKDist q_dist;
            q_dist.count = K;
            float q_mx = realized_scores[k][0];
            for (int c = 1; c < K; ++c) q_mx = std::max(q_mx, realized_scores[k][c]);
            double q_sum = 0.0;
            for (int c = 0; c < K; ++c) {
                q_dist.ids[c] = cand_ids[k][c];
                float e = std::exp((realized_scores[k][c] - q_mx) * inv_temp);
                q_dist.probs[c] = e;
                q_sum += e;
            }
            float inv_qs = (q_sum > 0.0) ? static_cast<float>(1.0 / q_sum) : (1.0f / K);
            for (int c = 0; c < K; ++c) q_dist.probs[c] *= inv_qs;

            const int32_t draft_tok = verify_ids[k + 1];
            const float p_tok = topk_dist_prob(p_dist, draft_tok);
            const float q_tok = topk_dist_prob(q_dist, draft_tok);
            const float accept_prob = (q_tok > 1e-12f) ? std::min(1.0f, p_tok / q_tok) : ((p_tok > 0.0f) ? 1.0f : 0.0f);
            if (u01(rng) <= accept_prob) {
                ++n_acc;
            } else {
                bonus_next = sample_residual_topk_dist(p_dist, q_dist, rng);
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            const int k = n_drafts;
            float smax[2] = {h_tk_max[0][k], (tp_size_ == 2) ? h_tk_max[1][k] : -1e30f};
            float ssum[2] = {h_tk_sum[0][k], (tp_size_ == 2) ? h_tk_sum[1][k] : 0.0f};
            float svals[2][64]{};
            int32_t sidx[2][64]{};
            std::memcpy(svals[0], h_tk_vals[0][k], 64 * sizeof(float));
            std::memcpy(sidx[0],  h_tk_idx[0][k],  64 * sizeof(int32_t));
            if (tp_size_ == 2) {
                std::memcpy(svals[1], h_tk_vals[1][k], 64 * sizeof(float));
                std::memcpy(sidx[1],  h_tk_idx[1][k],  64 * sizeof(int32_t));
            }
            TopKDist p_dist;
            build_topk_dist_from_shards(tp_size_, vstarts, smax, ssum, svals, sidx,
                                        temperature, top_p, p_dist, 64);
            bonus_next = sample_from_topk_dist(p_dist, rng);
        }
    }
    out_n_acc = n_acc;
    out_bonus_next = bonus_next;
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
    } else if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec)) {
        launch_roq_ft_lm_head_argmax(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                     rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                     1, rs.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, stream);
    } else if (!rs.lm_head.lora && rs.lm_head.is_soa && H <= 8192 &&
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
    ft_scratch_gen_captured_ = get_ft_act_scratch_gen(0) + (tp_size_ == 2 ? get_ft_act_scratch_gen(1) : 0);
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
    if (T == 1 && out_greedy_tok != nullptr && out_logits == nullptr && mm_vis_count_ == 0 && !capture_dflash_on_prefill_) {
        const uint64_t cur_ft_gen = get_ft_act_scratch_gen(0) + (tp_size_ == 2 ? get_ft_act_scratch_gen(1) : 0);
        if (ft_scratch_gen_captured_ != 0 && cur_ft_gen != ft_scratch_gen_captured_) {
            destroy_decode_graphs();
        }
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

    const bool do_dflash_ctx = capture_dflash_on_prefill_ && has_dflash_ && st.has_dflash_kv;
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

        // Clean zero-whitelist TP=2 prefill compute/comm overlap:
        //   - Splits tokens A=[0, T_a), B=[T_a, T) with 64-aligned T_a (preserves 16-token GQA blocks!)
        //   - Main stream runs A/B GEMMs + Attention serialized (bit-exact with serial prefill!)
        //   - High-priority comm_stream runs bounded-CU P2P push/sync/postnorm (pb=2, rb=16) so 75-97%
        //     of R9700 CUs stay dedicated to main-stream WMMA while PCIe 5.0 x16 P2P runs at line rate!
        //   - Dedicated per-layer event pool (zero intra-chunk handle reuse) + hardened fine-grained P2P
        //     + WAR-free s_rstd1/s_rstd2 LDS slots in p2p_large_mg_postnorm_prenorm_kernel.
        const bool use_overlap = tp2_overlap_ && (tp_size_ == 2) &&
                                 (T >= tp2_ovl_min_t_) && (rs.comm_stream != nullptr);
        if (use_overlap) {
            const int T_a = (T / 2) & ~63;
            const int T_b = T - T_a;
            const int sq_stride = (2 * local_q + 2 * local_kv) * 128;
            const int sa_stride = local_q * 128;
            const int pos_b = pos_start + T_a;
            hipStream_t cs = rs.comm_stream;

            float* d_res_b  = sc.d_res      + static_cast<size_t>(T_a) * H;
            float* d_norm_b = sc.d_norm     + static_cast<size_t>(T_a) * H;
            float* d_sub_b  = sc.d_sub_out  + static_cast<size_t>(T_a) * H;
            float* d_qkvg_b = sc.d_qkvg     + static_cast<size_t>(T_a) * sq_stride;
            float* d_attn_b = sc.d_attn_out + static_cast<size_t>(T_a) * sa_stride;
            float* d_gu_b   = sc.d_mlp_gu   + static_cast<size_t>(T_a) * 2 * I_local;
            float* d_act_b  = sc.d_mlp_act  + static_cast<size_t>(T_a) * I_local;

            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& ly = rs.layers[l];
                auto& kv = st.ranks[r].kv[l];
                const bool has_next = (l + 1 < cfg_.num_hidden_layers);

                const hipEvent_t ev_a_wo  = rs.ovl_ev(l, MG_EV_A_WO);
                const hipEvent_t ev_b_wo  = rs.ovl_ev(l, MG_EV_B_WO);
                const hipEvent_t ev_a_ffn = rs.ovl_ev(l, MG_EV_A_FFN);
                const hipEvent_t ev_b_ffn = rs.ovl_ev(l, MG_EV_B_FFN);
                const hipEvent_t ev_a_ar1 = rs.ovl_ev(l, MG_EV_A_AR1);
                const hipEvent_t ev_b_ar1 = rs.ovl_ev(l, MG_EV_B_AR1);
                const hipEvent_t ev_a_ar2 = rs.ovl_ev(l, MG_EV_A_AR2);
                const hipEvent_t ev_b_ar2 = rs.ovl_ev(l, MG_EV_B_AR2);

                // A-half attention (main stream)
                if (l > 0) ROQ_HIP_CHECK(hipStreamWaitEvent(stream, rs.ovl_ev(l - 1, MG_EV_A_AR2), 0));
                run_qkvg(r, sc.d_norm, ly, sc.d_qkvg, T_a);
                launch_mg_qkv_prep_and_kv_write(sc.d_qkvg, kv, T_a, pos_start, nullptr,
                                                local_q, local_kv, cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
                launch_mg_gqa_attn_gate(sc.d_qkvg, kv, sc.d_attn_out, sc.d_attn_split,
                                        T_a, pos_start, nullptr, local_q, local_kv,
                                        ly.is_local ? cfg_.sliding_window : 0, stream);
                run_linear(r, sc.d_attn_out, ly.wo, sc.d_sub_out, T_a, false);
                ROQ_HIP_CHECK(hipEventRecord(ev_a_wo, stream));

                // B-half attention (main stream, overlaps ar1(A) on comm_stream)
                if (l > 0) ROQ_HIP_CHECK(hipStreamWaitEvent(stream, rs.ovl_ev(l - 1, MG_EV_B_AR2), 0));
                run_qkvg(r, d_norm_b, ly, d_qkvg_b, T_b);
                launch_mg_qkv_prep_and_kv_write(d_qkvg_b, kv, T_b, pos_b, nullptr,
                                                local_q, local_kv, cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
                launch_mg_gqa_attn_gate(d_qkvg_b, kv, d_attn_b, sc.d_attn_split,
                                        T_b, pos_b, nullptr, local_q, local_kv,
                                        ly.is_local ? cfg_.sliding_window : 0, stream);
                run_linear(r, d_attn_b, ly.wo, d_sub_b, T_b, false);
                ROQ_HIP_CHECK(hipEventRecord(ev_b_wo, stream));

                // ar1(A) & ar1(B) on high-priority comm_stream
                ROQ_HIP_CHECK(hipStreamWaitEvent(cs, ev_a_wo, 0));
                comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                        ly.d_post_attn_n, cfg_.post_norm_eps,
                                                        ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                        sc.d_norm, H, cs, T_a, tp2_ovl_pb_, tp2_ovl_rb_);
                ROQ_HIP_CHECK(hipEventRecord(ev_a_ar1, cs));

                ROQ_HIP_CHECK(hipStreamWaitEvent(cs, ev_b_wo, 0));
                comm_b_.allreduce_sum_mg_postnorm_prenorm(r, d_res_b, d_sub_b,
                                                          ly.d_post_attn_n, cfg_.post_norm_eps,
                                                          ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                          d_norm_b, H, cs, T_b, tp2_ovl_pb_, tp2_ovl_rb_);
                ROQ_HIP_CHECK(hipEventRecord(ev_b_ar1, cs));

                // A-half FFN (main stream, overlaps ar1(B) on comm_stream)
                ROQ_HIP_CHECK(hipStreamWaitEvent(stream, ev_a_ar1, 0));
                run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, T_a);
                launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, T_a, I_local, stream);
                run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, T_a, false);
                ROQ_HIP_CHECK(hipEventRecord(ev_a_ffn, stream));

                // B-half FFN (main stream, overlaps ar2(A) on comm_stream)
                ROQ_HIP_CHECK(hipStreamWaitEvent(stream, ev_b_ar1, 0));
                run_mlp_gu(r, d_norm_b, ly, d_gu_b, T_b);
                launch_mg_swiglu(d_gu_b, d_act_b, T_b, I_local, stream);
                run_linear(r, d_act_b, ly.mlp_down, d_sub_b, T_b, false);
                ROQ_HIP_CHECK(hipEventRecord(ev_b_ffn, stream));

                // ar2(A) & ar2(B) (+ optional DFlash aux capture directly on comm_stream, zero main stalls!)
                ROQ_HIP_CHECK(hipStreamWaitEvent(cs, ev_a_ffn, 0));
                comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                        ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                        has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                        has_next ? sc.d_norm : nullptr, H, cs, T_a, tp2_ovl_pb_, tp2_ovl_rb_);
                if (do_dflash_ctx) capture_aux_hidden_rank(r, l, sc.d_res, T_a, 0, cs);
                ROQ_HIP_CHECK(hipEventRecord(ev_a_ar2, cs));

                ROQ_HIP_CHECK(hipStreamWaitEvent(cs, ev_b_ffn, 0));
                comm_b_.allreduce_sum_mg_postnorm_prenorm(r, d_res_b, d_sub_b,
                                                          ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                          has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                          has_next ? d_norm_b : nullptr, H, cs, T_b, tp2_ovl_pb_, tp2_ovl_rb_);
                if (do_dflash_ctx) capture_aux_hidden_rank(r, l, d_res_b, T_b, T_a, cs);
                ROQ_HIP_CHECK(hipEventRecord(ev_b_ar2, cs));
            }
            // Drain both comm halves onto main stream before DFlash commit / final norm / epilogue.
            ROQ_HIP_CHECK(hipStreamWaitEvent(stream, rs.ovl_ev(cfg_.num_hidden_layers - 1, MG_EV_A_AR2), 0));
            ROQ_HIP_CHECK(hipStreamWaitEvent(stream, rs.ovl_ev(cfg_.num_hidden_layers - 1, MG_EV_B_AR2), 0));
        } else {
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
                if (tp_size_ == 2) {
                    comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                            ly.d_post_attn_n, cfg_.post_norm_eps,
                                                            ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                            sc.d_norm, H, stream, T);
                } else {
                    launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                                   ly.d_post_attn_n, cfg_.post_norm_eps,
                                                   ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                   sc.d_norm, T, H, stream);
                }

                run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, T);
                launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, T, I_local, stream);
                run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, T, false);
                bool has_next = (l + 1 < cfg_.num_hidden_layers);
                if (tp_size_ == 2) {
                    comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                            ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                            has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                            has_next ? sc.d_norm : nullptr, H, stream, T);
                } else {
                    launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                                   ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                   has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                   has_next ? sc.d_norm : nullptr, T, H, stream);
                }
                if (do_dflash_ctx) capture_aux_hidden_rank(r, l, sc.d_res, T);
            }
        }

        if (do_dflash_ctx) {
            commit_dflash_ctx_kv_rank(r, st, pos_start, T);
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
            if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec)) {
                launch_roq_ft_lm_head_argmax(last_h, rs.lm_head.d_ptr, rs.lm_head.codec,
                                             rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                             1, rs.vocab_count, H,
                                             sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                             sc.d_argmax_val, sc.d_argmax_idx, stream);
            } else {
                run_linear(r, last_h, rs.lm_head, sc.d_logits, 1, false);
                launch_mg_logit_softcap(sc.d_logits, 1, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
                launch_mg_argmax(sc.d_logits, 1, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
            }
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
    if (do_dflash_ctx) st.dflash_synced_pos = st.cur_pos;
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
            if (is_cancelled()) { out_logits.clear(); return; }
            int c = std::min(max_prefill_chunk_, n - off);
            bool is_last = (off + c == n);
            run_chunk_mm(off, c, is_last ? &out_logits : nullptr, false);
        }
        return;
    }
    out_logits.resize(static_cast<size_t>(n) * cfg_.vocab_size);
    for (int off = 0; off < n; off += max_prefill_chunk_) {
        if (is_cancelled()) { out_logits.clear(); return; }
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
            if (tp_size_ == 2) {
                comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                        ly.d_post_attn_n, cfg_.post_norm_eps,
                                                        ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                        sc.d_norm, H, stream, B);
            } else {
                launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                               ly.d_post_attn_n, cfg_.post_norm_eps,
                                               ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                               sc.d_norm, B, H, stream);
            }

            run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, B);
            launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, B, I_local, stream);
            run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, B, false);
            bool has_next = (l + 1 < L);
            if (tp_size_ == 2) {
                comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                        ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                        has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                        has_next ? sc.d_norm : nullptr, H, stream, B);
            } else {
                launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                               ly.d_post_ffn_n, cfg_.post_norm_eps,
                                               has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                               has_next ? sc.d_norm : nullptr, B, H, stream);
            }
        }

        launch_mg_std_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, B, H, cfg_.rms_norm_eps, stream);
        if (!rs.lm_head.lora && B <= 5 && is_ft_codec(rs.lm_head.codec)) {
            launch_roq_ft_lm_head_argmax(sc.d_norm, rs.lm_head.d_ptr, rs.lm_head.codec,
                                         rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                         B, rs.vocab_count, H,
                                         sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else if (!rs.lm_head.lora && B <= 5 && rs.lm_head.is_soa && H <= 8192 &&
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

void MuseGlimmerEngine::prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                                         ISequenceState& state,
                                         std::vector<float>& out_logits,
                                         int /*checkpoint_rel_pos*/) {
    auto& mst = dynamic_cast<MuseGlimmerSequenceState&>(state);
    if (has_dflash_) mst.ensure_dflash_kv(cfg_.dflash);
    const int prev_pos = mst.cur_pos;
    struct CapGuard {
        bool& flag;
        bool prev;
        ~CapGuard() { flag = prev; }
    } cap_g{capture_dflash_on_prefill_, capture_dflash_on_prefill_};
    capture_dflash_on_prefill_ = has_dflash_;
    forward(suffix_tokens, state, out_logits, false);
    if (has_dflash_) {
        if (static_cast<int>(mst.spec_hist.size()) != prev_pos) {
            mst.spec_hist.clear();
            mst.spec_ngram4.clear();
        }
        if (static_cast<int>(mst.spec_hist.size()) == prev_pos) {
            const int old_sz = static_cast<int>(mst.spec_hist.size());
            mst.spec_hist.insert(mst.spec_hist.end(), suffix_tokens.begin(), suffix_tokens.end());
            const int new_sz = static_cast<int>(mst.spec_hist.size());
            const int i0 = std::max(3, std::max(old_sz - 1, new_sz - 32768));
            if (mst.spec_ngram4.size() > 65536) mst.spec_ngram4.clear();
            for (int i = i0; i < new_sz - 1; ++i) {
                uint64_t h = static_cast<uint32_t>(mst.spec_hist[i - 3]);
                h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(mst.spec_hist[i - 2]);
                h = (h * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint32_t>(mst.spec_hist[i - 1]);
                h = (h * 0x94D049BB133111EBULL) ^ static_cast<uint32_t>(mst.spec_hist[i]);
                mst.spec_ngram4[h ^ (h >> 31)] = i;
            }
        }
        mst.spec_cur_B = 8;
        mst.spec_low_acc_streak = 0;
        mst.spec_lookup_cooldown = 0;
    }
}

void MuseGlimmerEngine::decode_batch_spec(const std::vector<SpecBatchSeqInput>& inputs,
                                          int mtp_steps,
                                          std::vector<SpecBatchSeqResult>& out_results) {
    const int B = static_cast<int>(inputs.size());
    out_results.clear();
    out_results.resize(B);
    if (B == 0) return;
    if (!has_dflash_ || mtp_steps <= 0) {
        throw std::runtime_error("MuseGlimmerEngine::decode_batch_spec called without DFlash-2 loaded");
    }
    if (B > MgDFlashScratchGPU::kMaxSpecBatch) {
        throw std::runtime_error("MuseGlimmerEngine::decode_batch_spec supports B <= 8");
    }

    const auto& dfc = cfg_.dflash;
    const int V = dfc.block_size;        // 16
    const int S = dfc.num_spec_tokens(); // 15
    const int K = dfc.selector_top_k;    // 16
    const int max_spec = std::min(mtp_steps, S);

    // Fast B == 1 path: Adaptive B=8 <-> B=16 Static-HIP-Graph DFlash-2 + zero-cost Prompt 4-gram Lookup!
    if (B == 1) {
        const auto& in = inputs[0];
        auto& mst = *dynamic_cast<MuseGlimmerSequenceState*>(in.state);
        mst.ensure_dflash_kv(dfc);
        static const int env_fixed_b = []() {
            const char* env = std::getenv("ROQ_DFLASH_FIXED_B");
            if (!env) return 0;
            int v = std::atoi(env);
            return (v == 8 || v == 16) ? v : 0;
        }();
        static const bool allow_lookup = []() {
            const char* env = std::getenv("ROQ_DFLASH_NO_LOOKUP");
            return !(env && env[0] == '1');
        }();
        auto hash4 = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
            uint64_t h = static_cast<uint32_t>(a);
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(b);
            h = (h * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint32_t>(c);
            h = (h * 0x94D049BB133111EBULL) ^ static_cast<uint32_t>(d);
            return h ^ (h >> 31);
        };

        int step_B = (env_fixed_b != 0) ? env_fixed_b : ((max_spec <= 7 || in.max_emit <= 7) ? 8 : mst.spec_cur_B);
        int k_draft = std::min({max_spec, step_B - 1, std::max(1, in.max_emit)});
        int32_t drafts[15]{};
        int32_t verify_ids[16]{};
        int32_t cand_ids[15][16]{};
        float   realized_scores[15][16]{};
        bool used_lookup = false;

        const bool use_lookup = allow_lookup && (in.temperature <= 1e-5f) &&
                                (static_cast<int>(mst.spec_hist.size()) == mst.cur_pos) &&
                                (mst.spec_hist.size() >= 4) && (in.max_emit >= 3);
        if (use_lookup && mst.spec_lookup_cooldown == 0) {
            const int n_fed = static_cast<int>(mst.spec_hist.size());
            const int32_t q0 = mst.spec_hist[n_fed - 3];
            const int32_t q1 = mst.spec_hist[n_fed - 2];
            const int32_t q2 = mst.spec_hist[n_fed - 1];
            const int32_t q3 = in.last_tok;
            auto it = mst.spec_ngram4.find(hash4(q0, q1, q2, q3));
            if (it != mst.spec_ngram4.end()) {
                const int mp = it->second;
                if (mp >= 3 && mp + 3 < n_fed &&
                    mst.spec_hist[mp - 3] == q0 && mst.spec_hist[mp - 2] == q1 &&
                    mst.spec_hist[mp - 1] == q2 && mst.spec_hist[mp] == q3) {
                    const int lk_cap = std::min({max_spec, 7, in.max_emit, n_fed - 1 - mp});
                    if (lk_cap >= 3) {
                        step_B = 8;
                        k_draft = lk_cap;
                        for (int i = 0; i < lk_cap; ++i) drafts[i] = mst.spec_hist[mp + 1 + i];
                        for (int i = lk_cap; i < 7; ++i) drafts[i] = drafts[lk_cap - 1];
                        used_lookup = true;
                    }
                }
            }
        }
        if (!used_lookup) {
            if (mst.spec_lookup_cooldown > 0) --mst.spec_lookup_cooldown;
            run_dflash_draft_step(in.last_tok, mst, in.temperature, in.rng_seed, step_B, drafts, cand_ids, realized_scores);
        }

        verify_ids[0] = in.last_tok;
        for (int i = 0; i < step_B - 1; ++i) verify_ids[i + 1] = drafts[i];

        const int verify_pos = mst.cur_pos;
        std::mt19937 rng(static_cast<uint32_t>(in.rng_seed ^ (in.rng_seed >> 32)));
        int n_acc = 0;
        int32_t bonus_next = 0;
        run_dflash_verify_step(verify_ids, k_draft, step_B, mst, in.temperature, in.top_p, rng,
                               cand_ids, realized_scores, n_acc, bonus_next);

        if (used_lookup) {
            if (n_acc == 0) mst.spec_lookup_cooldown = 2;
        } else if (env_fixed_b == 0 && max_spec > 7) {
            if (step_B == 8 && n_acc >= 5) {
                mst.spec_cur_B = 16;
                mst.spec_low_acc_streak = 0;
            } else if (step_B == 16) {
                if (n_acc <= 3) {
                    if (++mst.spec_low_acc_streak >= 2) { mst.spec_cur_B = 8; mst.spec_low_acc_streak = 0; }
                } else {
                    mst.spec_low_acc_streak = 0;
                }
            }
        }

        auto& res = out_results[0];
        res.drafted = k_draft;
        res.accepted = n_acc;
        res.fed_tokens.push_back(in.last_tok);
        auto push_hist = [&](int32_t tok) {
            if (static_cast<int>(mst.spec_hist.size()) != mst.cur_pos) return;
            mst.spec_hist.push_back(tok);
            if (mst.spec_hist.size() >= 5) {
                const int i = static_cast<int>(mst.spec_hist.size()) - 2;
                mst.spec_ngram4[hash4(mst.spec_hist[i - 3], mst.spec_hist[i - 2],
                                      mst.spec_hist[i - 1], mst.spec_hist[i])] = i;
            }
        };
        const bool hist_synced = (static_cast<int>(mst.spec_hist.size()) == verify_pos);
        if (hist_synced) push_hist(in.last_tok);
        int n_commit = 1;
        bool stopped = false;
        for (int i = 0; i < n_acc; ++i) {
            const int32_t dt = drafts[i];
            res.tokens.push_back(dt);
            if (dt == cfg_.eos_token_id || dt == cfg_.eot_token_id ||
                (in.eos_id >= 0 && dt == in.eos_id) ||
                static_cast<int>(res.tokens.size()) >= in.max_emit) {
                stopped = true;
                break;
            }
            res.fed_tokens.push_back(dt);
            if (hist_synced) {
                mst.spec_hist.push_back(dt);
                if (mst.spec_hist.size() >= 5) {
                    const int idx = static_cast<int>(mst.spec_hist.size()) - 2;
                    mst.spec_ngram4[hash4(mst.spec_hist[idx - 3], mst.spec_hist[idx - 2],
                                          mst.spec_hist[idx - 1], mst.spec_hist[idx])] = idx;
                }
            }
            n_commit = 2 + i;
        }
        if (!stopped) {
            res.tokens.push_back(bonus_next);
        }
        mst.cur_pos = verify_pos + n_commit;
        commit_dflash_ctx_kv(mst, verify_pos, n_commit, /*sync=*/true);
        return;
    }

    // =========================================================================
    // Native Batched Speculative DFlash-2 (B = 2..8):
    //   Adaptive block width V_eff for dense 30B compute efficiency:
    //     B=1 uses full Block-16 (T=16, Static HIP Graph);
    //     B>=2 defaults to Block-8 (k=7 -> T=16 at B=2 hits Split-K M=16 WMMA,
    //     T=32 at B=4, T=64 at B=8 -> 2x fewer dense FLOPs while capturing ~95%
    //     of accepted draft length!). Override via ROQ_DFLASH_BATCH_V=2..16.
    //   1. ONE batched 5-layer DFlash draft pass (T = B * V_eff) + 1 parallel selector launch
    //   2. ONE batched 52-layer Target verify pass (T = B * V_eff) w/ WMMA FA2
    //   3. Per-sequence exact greedy / speculative rejection sampling + O(1) KV rollback
    //   4. ONE compacted batched DFlash context KV commit pass (only accepted rows!)
    // =========================================================================
    static const int env_batch_v = []() {
        const char* env = std::getenv("ROQ_DFLASH_BATCH_V");
        return env ? std::atoi(env) : 8;
    }();
    const int V_eff = std::max(2, std::min({V, max_spec + 1, (env_batch_v > 0 ? env_batch_v : V)}));
    const int S_eff = V_eff - 1;
    const int T_tot = B * V_eff; // 16 at B=2, 32 at B=4, 64 at B=8
    const int M_tot = B * S_eff; // 14 at B=2, 28 at B=4, 56 at B=8
    const int H = cfg_.hidden_size;
    const int local_q = cfg_.num_attention_heads / tp_size_;
    const int local_kv = cfg_.num_key_value_heads / tp_size_;
    const int I_local = cfg_.intermediate_size / tp_size_;
    const int df_L = dfc.num_hidden_layers;
    const int df_local_q = dfc.num_attention_heads / tp_size_;
    const int df_local_kv = dfc.num_key_value_heads / tp_size_;
    const int df_I_local = dfc.intermediate_size / tp_size_;

    std::vector<MuseGlimmerSequenceState*> msts(B);
    std::vector<int32_t> h_pos(B);
    std::vector<int32_t> h_query(T_tot);
    std::vector<int32_t> h_mask_gather(M_tot);
    std::vector<int32_t> h_anchors(B);
    std::vector<float>   h_temps(B);
    std::vector<uint64_t> h_seeds(B);
    bool any_stochastic = false;

    for (int b = 0; b < B; ++b) {
        msts[b] = dynamic_cast<MuseGlimmerSequenceState*>(inputs[b].state);
        msts[b]->ensure_dflash_kv(dfc);
        if (msts[b]->ensure_capacity(msts[b]->cur_pos + V_eff)) destroy_decode_graphs();
        h_pos[b]     = msts[b]->cur_pos;
        h_anchors[b] = inputs[b].last_tok;
        h_temps[b]   = inputs[b].temperature;
        h_seeds[b]   = inputs[b].rng_seed;
        if (inputs[b].temperature > 1e-5f) any_stochastic = true;
        h_query[b * V_eff + 0] = inputs[b].last_tok;
        for (int j = 1; j < V_eff; ++j) h_query[b * V_eff + j] = dfc.mask_token_id;
        for (int s = 0; s < S_eff; ++s) h_mask_gather[b * S_eff + s] = b * V_eff + 1 + s;
    }
    const int df_ring_cap = msts[0]->df_ring_cap;
    const size_t df_ring_layer_elems = static_cast<size_t>(df_ring_cap) * df_local_kv * 128;
    const KVCodec kvc = msts[0]->kv_codec;

    static const bool norm_embed = []() {
        const char* env = std::getenv("ROQ_DFLASH_NORM_EMBED");
        return (env && env[0] == '1');
    }();
    static const bool force_softcap = []() {
        const char* env = std::getenv("ROQ_DFLASH_SOFTCAP");
        return (env && env[0] == '1');
    }();

    // --- STAGE 1: Batched 5-Layer DFlash-2 Draft (T = B * V_eff in ONE pass!) ---
    std::vector<float>     h_df_v[2];
    std::vector<int32_t>   h_df_i[2];
    std::vector<uint16_t*> h_kr[2], h_vr[2];
    for (int r = 0; r < tp_size_; ++r) {
        h_kr[r].resize(B);
        h_vr[r].resize(B);
        for (int b = 0; b < B; ++b) {
            h_kr[r][b] = msts[b]->ranks[r].d_df_k_ring;
            h_vr[r][b] = msts[b]->ranks[r].d_df_v_ring;
        }
        if (tp_size_ == 2) {
            h_df_v[r].resize(static_cast<size_t>(M_tot) * K);
            h_df_i[r].resize(static_cast<size_t>(M_tot) * K);
        }
    }

    auto run_draft_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        const auto& df = rs.dflash;
        auto& df_sc = rs.df_scratch;
        hipStream_t stream = rs.stream;

        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_tokens, h_query.data(), T_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_pos, h_pos.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_k_ring_ptrs, h_kr[r].data(), B * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_df_v_ring_ptrs, h_vr[r].data(), B * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_mask_gather_idx, h_mask_gather.data(), M_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream));

        if (norm_embed) {
            launch_mg_embed_norm(df_sc.d_df_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                                 df_sc.d_df_res, T_tot, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
        } else {
            launch_mg_embed_raw(df_sc.d_df_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                                df_sc.d_df_res, T_tot, H, dfc.input_embedding_scale, stream, rs.tok_emb.hadamard_seed);
        }
        launch_mg_std_rmsnorm(df_sc.d_df_res, df.layers[0].d_in_norm, df_sc.d_df_norm, T_tot, H, dfc.rms_norm_eps, stream);

        for (int l = 0; l < df_L; ++l) {
            const auto& dl = df.layers[l];
            run_linear(r, df_sc.d_df_norm, dl.attn_conv_proj, df_sc.d_df_conv_coeff, T_tot, false);
            launch_mg_dflash_grouped_conv(df_sc.d_df_norm, df_sc.d_df_conv_coeff, dl.d_attn_conv_base,
                                          df_sc.d_df_conv_in, 0, T_tot, H, dfc.conv_group_size, V_eff, stream);
            run_linear(r, df_sc.d_df_conv_in, dl.qkv, df_sc.d_df_qkv, T_tot, false);
            launch_mg_dflash_qkv_norm_rope_batch(df_sc.d_df_qkv, dl.d_q_norm, dl.d_k_norm,
                                                 B, V_eff, df_sc.d_df_pos, df_local_q, df_local_kv,
                                                 dfc.rms_norm_eps, dfc.rope_theta, stream);
            launch_mg_dflash_attn_wmma_batch(df_sc.d_df_qkv,
                                             df_sc.d_df_k_ring_ptrs, df_sc.d_df_v_ring_ptrs,
                                             static_cast<size_t>(l) * df_ring_layer_elems,
                                             df_sc.d_df_attn_out, df_ring_cap, dfc.sliding_window,
                                             B, V_eff, df_sc.d_df_pos, df_local_q, df_local_kv, stream);
            run_linear(r, df_sc.d_df_attn_out, dl.wo, df_sc.d_df_sub, T_tot, false);
            if (tp_size_ == 2) comm_.allreduce_sum(r, df_sc.d_df_sub, T_tot * H, stream);
            launch_mg_dflash_grouped_conv(df_sc.d_df_sub, df_sc.d_df_conv_coeff, dl.d_attn_conv_base,
                                          df_sc.d_df_sub_conv, 1, T_tot, H, dfc.conv_group_size, V_eff, stream);
            launch_mg_dflash_res_add_std_rmsnorm(df_sc.d_df_res, df_sc.d_df_sub_conv,
                                                 dl.d_post_attn_norm, df_sc.d_df_norm, T_tot, H, dfc.rms_norm_eps, stream);

            run_linear(r, df_sc.d_df_norm, dl.mlp_conv_proj, df_sc.d_df_conv_coeff, T_tot, false);
            launch_mg_dflash_grouped_conv(df_sc.d_df_norm, df_sc.d_df_conv_coeff, dl.d_mlp_conv_base,
                                          df_sc.d_df_conv_in, 0, T_tot, H, dfc.conv_group_size, V_eff, stream);
            run_linear(r, df_sc.d_df_conv_in, dl.mlp_gate_up, df_sc.d_df_mlp_gu, T_tot, false);
            launch_mg_swiglu(df_sc.d_df_mlp_gu, df_sc.d_df_mlp_act, T_tot, df_I_local, stream);
            run_linear(r, df_sc.d_df_mlp_act, dl.mlp_down, df_sc.d_df_sub, T_tot, false);
            if (tp_size_ == 2) comm_.allreduce_sum(r, df_sc.d_df_sub, T_tot * H, stream);
            launch_mg_dflash_grouped_conv(df_sc.d_df_sub, df_sc.d_df_conv_coeff, dl.d_mlp_conv_base,
                                          df_sc.d_df_sub_conv, 1, T_tot, H, dfc.conv_group_size, V_eff, stream);
            const float* next_w = (l + 1 < df_L) ? df.layers[l + 1].d_in_norm : df.d_final_norm;
            launch_mg_dflash_res_add_std_rmsnorm(df_sc.d_df_res, df_sc.d_df_sub_conv,
                                                 next_w, df_sc.d_df_norm, T_tot, H, dfc.rms_norm_eps, stream);
        }

        // Gather all B * S_eff mask slots cleanly into df_sc.d_df_sub -> 1 lm_head GEMM + Top-16 + sel_hidden_proj!
        launch_mg_gather_rows_f32(df_sc.d_df_norm, df_sc.d_df_sub, df_sc.d_mask_gather_idx, M_tot, H, stream);
        run_linear(r, df_sc.d_df_sub, rs.lm_head, sc.d_logits, M_tot, false);
        if (dfc.final_logit_softcapping > 0.0f) {
            launch_mg_logit_softcap(sc.d_logits, M_tot, rs.vocab_count, dfc.output_multiplier, dfc.final_logit_softcapping, stream);
        } else if (force_softcap) {
            launch_mg_logit_softcap(sc.d_logits, M_tot, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
        }
        launch_mg_logits_topk16(sc.d_logits, M_tot, rs.vocab_count,
                                df_sc.d_df_topk_blk_v, df_sc.d_df_topk_blk_i,
                                df_sc.d_df_topk_v, df_sc.d_df_topk_i, stream);
        if (r == 0) {
            run_linear(0, df_sc.d_df_sub, df.sel_hidden_proj, df_sc.d_sel_h_proj, M_tot, false);
        }
        if (tp_size_ == 2) {
            ROQ_HIP_CHECK(hipMemcpyAsync(h_df_v[r].data(), df_sc.d_df_topk_v, static_cast<size_t>(M_tot) * K * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_df_i[r].data(), df_sc.d_df_topk_i, static_cast<size_t>(M_tot) * K * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        }
    };

    if (tp_size_ == 2) runner_.run_both(run_draft_rank);
    else run_draft_rank(0);

    // Parallel S_eff-step Candidate Selector Walk on GPU 0 (1 launch for all B sequences!)
    std::vector<int32_t> h_drafts(M_tot);
    std::vector<int32_t> h_cand_ids(static_cast<size_t>(M_tot) * K);
    std::vector<float>   h_realized_scores(any_stochastic ? (static_cast<size_t>(M_tot) * K) : 0);

    {
        ROQ_HIP_CHECK(hipSetDevice(0));
        auto& df0 = ranks_[0].dflash;
        auto& sc0 = ranks_[0].df_scratch;
        hipStream_t s0 = ranks_[0].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_anchors, h_anchors.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, s0));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_temps,   h_temps.data(),   B * sizeof(float),   hipMemcpyHostToDevice, s0));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_seeds,   h_seeds.data(),   B * sizeof(uint64_t), hipMemcpyHostToDevice, s0));

        const int32_t* d_cids = sc0.d_df_topk_i;
        const float*   d_un   = sc0.d_df_topk_v;
        if (tp_size_ == 2) {
            std::vector<float> merged_v(static_cast<size_t>(M_tot) * K);
            const int vs0 = ranks_[0].vocab_start;
            const int vs1 = ranks_[1].vocab_start;
            for (int m = 0; m < M_tot; ++m) {
                int a = 0, c = 0;
                const float*   v0 = h_df_v[0].data() + static_cast<size_t>(m) * K;
                const float*   v1 = h_df_v[1].data() + static_cast<size_t>(m) * K;
                const int32_t* i0 = h_df_i[0].data() + static_cast<size_t>(m) * K;
                const int32_t* i1 = h_df_i[1].data() + static_cast<size_t>(m) * K;
                float*   mv = merged_v.data()   + static_cast<size_t>(m) * K;
                int32_t* mi = h_cand_ids.data() + static_cast<size_t>(m) * K;
                for (int k = 0; k < K; ++k) {
                    if (c >= K || (a < K && v0[a] >= v1[c])) {
                        mv[k] = v0[a]; mi[k] = vs0 + i0[a]; ++a;
                    } else {
                        mv[k] = v1[c]; mi[k] = vs1 + i1[c]; ++c;
                    }
                }
            }
            ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_cand_ids, h_cand_ids.data(), h_cand_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice, s0));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc0.d_sel_unary,    merged_v.data(),   merged_v.size()   * sizeof(float),   hipMemcpyHostToDevice, s0));
            d_cids = sc0.d_sel_cand_ids;
            d_un   = sc0.d_sel_unary;
        }

        launch_mg_dflash2_selector_walk_batch(d_cids, d_un, sc0.d_sel_h_proj,
                                              df0.d_pred_cb, df0.d_succ_cb,
                                              sc0.d_sel_anchors, sc0.d_sel_temps, sc0.d_sel_seeds,
                                              B, S_eff, K, dfc.selector_rank, cfg_.vocab_size,
                                              sc0.d_sel_draft_toks,
                                              any_stochastic ? sc0.d_sel_scores : nullptr, s0);
        ROQ_HIP_CHECK(hipMemcpyAsync(h_drafts.data(), sc0.d_sel_draft_toks, M_tot * sizeof(int32_t), hipMemcpyDeviceToHost, s0));
        if (any_stochastic) {
            if (tp_size_ == 1) {
                ROQ_HIP_CHECK(hipMemcpyAsync(h_cand_ids.data(), sc0.d_df_topk_i, h_cand_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost, s0));
            }
            ROQ_HIP_CHECK(hipMemcpyAsync(h_realized_scores.data(), sc0.d_sel_scores, h_realized_scores.size() * sizeof(float), hipMemcpyDeviceToHost, s0));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s0));
    }

    // --- STAGE 2: Batched 52-Layer Target Verify (T = B * V_eff in ONE shared weight pass!) ---
    std::vector<int32_t> h_verify_ids(T_tot);
    std::vector<float>   h_row_inv_temp(any_stochastic ? T_tot : 0);
    for (int b = 0; b < B; ++b) {
        h_verify_ids[b * V_eff + 0] = inputs[b].last_tok;
        for (int s = 0; s < S_eff; ++s) h_verify_ids[b * V_eff + 1 + s] = h_drafts[b * S_eff + s];
        if (any_stochastic) {
            float it = (inputs[b].temperature > 1e-5f) ? (1.0f / inputs[b].temperature) : 1.0f;
            for (int j = 0; j < V_eff; ++j) h_row_inv_temp[b * V_eff + j] = it;
        }
    }

    std::vector<float>   h_val[2], h_tk_vals[2], h_tk_max[2], h_tk_sum[2];
    std::vector<int32_t> h_idx[2], h_tk_idx[2];
    for (int r = 0; r < tp_size_; ++r) {
        if (!any_stochastic) {
            h_val[r].resize(T_tot);
            h_idx[r].resize(T_tot);
        } else {
            h_tk_vals[r].resize(static_cast<size_t>(T_tot) * 64);
            h_tk_idx[r].resize(static_cast<size_t>(T_tot) * 64);
            h_tk_max[r].resize(T_tot);
            h_tk_sum[r].resize(T_tot);
        }
    }

    const int L = cfg_.num_hidden_layers;
    auto run_verify_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        auto& df_sc = rs.df_scratch;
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
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, h_verify_ids.data(), T_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_pos, h_pos.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_k,   bk.data(),   bk.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_v,   bv.data(),   bv.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ks,  bks.data(),  bks.size() * sizeof(__half*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_vs,  bvs.data(),  bvs.size() * sizeof(__half*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_cap, bcap.data(), bcap.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (any_stochastic) {
            ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_v16_inv_temp, h_row_inv_temp.data(), T_tot * sizeof(float), hipMemcpyHostToDevice, stream));
        }

        launch_mg_embed_norm(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, cfg_.vocab_size,
                             sc.d_res, T_tot, H, cfg_.rms_norm_eps, stream, rs.tok_emb.hadamard_seed);
        launch_mg_centered_rmsnorm(sc.d_res, rs.layers[0].d_in_norm, sc.d_norm, T_tot, H, cfg_.rms_norm_eps, stream);

        for (int l = 0; l < L; ++l) {
            const auto& ly = rs.layers[l];
            run_qkvg(r, sc.d_norm, ly, sc.d_qkvg, T_tot);
            launch_mg_qkv_prep_kv_write_spec_batch(sc.d_qkvg,
                                                   sc.d_b_k + l * B, sc.d_b_v + l * B,
                                                   sc.d_b_ks + l * B, sc.d_b_vs + l * B,
                                                   sc.d_b_pos, sc.d_b_cap + l * B,
                                                   kvc, ly.is_local, B, V_eff, local_q, local_kv,
                                                   cfg_.rms_norm_eps, cfg_.qk_scale_factor, ly.rope_theta, stream);
            launch_mg_gqa_attn_gate_spec_batch(sc.d_qkvg,
                                               sc.d_b_k + l * B, sc.d_b_v + l * B,
                                               sc.d_b_ks + l * B, sc.d_b_vs + l * B,
                                               sc.d_b_pos, sc.d_b_cap + l * B,
                                               kvc, ly.is_local, ly.is_local ? cfg_.sliding_window : 0,
                                               sc.d_attn_out, B, V_eff, local_q, local_kv, stream);
            run_linear(r, sc.d_attn_out, ly.wo, sc.d_sub_out, T_tot, false);
            if (tp_size_ == 2) {
                comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                        ly.d_post_attn_n, cfg_.post_norm_eps,
                                                        ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                                        sc.d_norm, H, stream, T_tot);
            } else {
                launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                               ly.d_post_attn_n, cfg_.post_norm_eps,
                                               ly.d_pre_ffn_n, cfg_.rms_norm_eps,
                                               sc.d_norm, T_tot, H, stream);
            }

            run_mlp_gu(r, sc.d_norm, ly, sc.d_mlp_gu, T_tot);
            launch_mg_swiglu(sc.d_mlp_gu, sc.d_mlp_act, T_tot, I_local, stream);
            run_linear(r, sc.d_mlp_act, ly.mlp_down, sc.d_sub_out, T_tot, false);
            bool has_next = (l + 1 < L);
            if (tp_size_ == 2) {
                comm_.allreduce_sum_mg_postnorm_prenorm(r, sc.d_res, sc.d_sub_out,
                                                        ly.d_post_ffn_n, cfg_.post_norm_eps,
                                                        has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                                        has_next ? sc.d_norm : nullptr, H, stream, T_tot);
            } else {
                launch_mg_postnorm_add_prenorm(sc.d_res, sc.d_sub_out,
                                               ly.d_post_ffn_n, cfg_.post_norm_eps,
                                               has_next ? rs.layers[l + 1].d_in_norm : nullptr, cfg_.rms_norm_eps,
                                               has_next ? sc.d_norm : nullptr, T_tot, H, stream);
            }
            capture_aux_hidden_rank(r, l, sc.d_res, T_tot);
        }

        launch_mg_std_rmsnorm(sc.d_res, rs.d_final_norm, sc.d_norm, T_tot, H, cfg_.rms_norm_eps, stream);
        run_linear(r, sc.d_norm, rs.lm_head, sc.d_logits, T_tot, false);
        if (!any_stochastic) {
            launch_mg_argmax(sc.d_logits, T_tot, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
            ROQ_HIP_CHECK(hipMemcpyAsync(h_val[r].data(), sc.d_argmax_val, T_tot * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_idx[r].data(), sc.d_argmax_idx, T_tot * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        } else {
            launch_mg_logit_softcap(sc.d_logits, T_tot, rs.vocab_count, cfg_.output_multiplier, cfg_.final_logit_softcapping, stream);
            launch_roq_logits_topk_sumexp(sc.d_logits, T_tot, rs.vocab_count, 1.0f, df_sc.d_v16_inv_temp,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          df_sc.d_v16_blk_max, df_sc.d_v16_blk_sum,
                                          df_sc.d_v16_out_vals, df_sc.d_v16_out_idx,
                                          df_sc.d_v16_out_max, df_sc.d_v16_out_sum, stream,
                                          /*per_row_inv_temp=*/true);
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_vals[r].data(), df_sc.d_v16_out_vals, h_tk_vals[r].size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_idx[r].data(),  df_sc.d_v16_out_idx,  h_tk_idx[r].size()  * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[r].data(),  df_sc.d_v16_out_max,  T_tot * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[r].data(),  df_sc.d_v16_out_sum,  T_tot * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    };

    if (tp_size_ == 2) runner_.run_both(run_verify_rank);
    else run_verify_rank(0);

    // --- STAGE 3: Exact Per-Sequence Verification (Greedy or Speculative Rejection Sampling!) ---
    int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
    std::vector<int32_t> h_commit_src, h_commit_seq, h_commit_pos;
    h_commit_src.reserve(T_tot);
    h_commit_seq.reserve(T_tot);
    h_commit_pos.reserve(T_tot);

    for (int b = 0; b < B; ++b) {
        const auto& in = inputs[b];
        auto& res = out_results[b];
        const int k_draft = std::min(S_eff, std::max(1, in.max_emit));
        const int row0 = b * V_eff;
        const bool seq_greedy = (in.temperature <= 1e-5f);

        int n_acc = 0;
        int32_t bonus_next = 0;
        if (seq_greedy) {
            int32_t pred[16]{};
            for (int k = 0; k < V_eff; ++k) {
                int r_idx = row0 + k;
                if (!any_stochastic) {
                    int br = (tp_size_ == 2 && h_val[1][r_idx] > h_val[0][r_idx]) ? 1 : 0;
                    pred[k] = vstarts[br] + h_idx[br][r_idx];
                } else {
                    int br = (tp_size_ == 2 && h_tk_vals[1][r_idx * 64] > h_tk_vals[0][r_idx * 64]) ? 1 : 0;
                    pred[k] = vstarts[br] + h_tk_idx[br][r_idx * 64];
                }
            }
            while (n_acc < k_draft && pred[n_acc] == h_verify_ids[row0 + n_acc + 1]) ++n_acc;
            bonus_next = pred[n_acc];
        } else {
            std::mt19937 rng(static_cast<uint32_t>(in.rng_seed ^ (in.rng_seed >> 32)));
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            const float inv_t = 1.0f / in.temperature;
            bool rejected = false;
            auto build_p = [&](int r_idx, TopKDist& p_dist) {
                float smax[2] = {h_tk_max[0][r_idx], (tp_size_ == 2) ? h_tk_max[1][r_idx] : -1e30f};
                float ssum[2] = {h_tk_sum[0][r_idx], (tp_size_ == 2) ? h_tk_sum[1][r_idx] : 0.0f};
                float svals[2][64]{};
                int32_t sidx[2][64]{};
                std::memcpy(svals[0], h_tk_vals[0].data() + static_cast<size_t>(r_idx) * 64, 64 * sizeof(float));
                std::memcpy(sidx[0],  h_tk_idx[0].data()  + static_cast<size_t>(r_idx) * 64, 64 * sizeof(int32_t));
                if (tp_size_ == 2) {
                    std::memcpy(svals[1], h_tk_vals[1].data() + static_cast<size_t>(r_idx) * 64, 64 * sizeof(float));
                    std::memcpy(sidx[1],  h_tk_idx[1].data()  + static_cast<size_t>(r_idx) * 64, 64 * sizeof(int32_t));
                }
                build_topk_dist_from_shards(tp_size_, vstarts, smax, ssum, svals, sidx,
                                            in.temperature, in.top_p, p_dist, 64);
            };
            for (int k = 0; k < k_draft; ++k) {
                TopKDist p_dist;
                build_p(row0 + k, p_dist);
                const size_t q_off = static_cast<size_t>(b * S_eff + k) * K;
                TopKDist q_dist;
                q_dist.count = K;
                float q_mx = h_realized_scores[q_off];
                for (int c = 1; c < K; ++c) q_mx = std::max(q_mx, h_realized_scores[q_off + c]);
                double q_sum = 0.0;
                for (int c = 0; c < K; ++c) {
                    q_dist.ids[c] = h_cand_ids[q_off + c];
                    float e = std::exp((h_realized_scores[q_off + c] - q_mx) * inv_t);
                    q_dist.probs[c] = e;
                    q_sum += e;
                }
                float inv_qs = (q_sum > 0.0) ? static_cast<float>(1.0 / q_sum) : (1.0f / K);
                for (int c = 0; c < K; ++c) q_dist.probs[c] *= inv_qs;

                const int32_t draft_tok = h_verify_ids[row0 + k + 1];
                const float p_tok = topk_dist_prob(p_dist, draft_tok);
                const float q_tok = topk_dist_prob(q_dist, draft_tok);
                const float accept_prob = (q_tok > 1e-12f) ? std::min(1.0f, p_tok / q_tok) : ((p_tok > 0.0f) ? 1.0f : 0.0f);
                if (u01(rng) <= accept_prob) {
                    ++n_acc;
                } else {
                    bonus_next = sample_residual_topk_dist(p_dist, q_dist, rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                TopKDist p_dist;
                build_p(row0 + k_draft, p_dist);
                bonus_next = sample_from_topk_dist(p_dist, rng);
            }
        }

        res.drafted = k_draft;
        res.accepted = n_acc;
        res.fed_tokens.push_back(in.last_tok);
        int n_commit = 1;
        bool stopped = false;
        for (int i = 0; i < n_acc; ++i) {
            const int32_t dt = h_verify_ids[row0 + 1 + i];
            res.tokens.push_back(dt);
            if (dt == cfg_.eos_token_id || dt == cfg_.eot_token_id ||
                (in.eos_id >= 0 && dt == in.eos_id) ||
                static_cast<int>(res.tokens.size()) >= in.max_emit) {
                stopped = true;
                break;
            }
            res.fed_tokens.push_back(dt);
            n_commit = 2 + i;
        }
        if (!stopped) {
            res.tokens.push_back(bonus_next);
        }
        // O(1) Target KV Rollback + schedule compacted DFlash ctx KV commit!
        const int vpos = h_pos[b];
        msts[b]->cur_pos = vpos + n_commit;
        msts[b]->dflash_synced_pos = vpos + n_commit;
        for (int j = 0; j < n_commit; ++j) {
            h_commit_src.push_back(row0 + j);
            h_commit_seq.push_back(b);
            h_commit_pos.push_back(vpos + j);
        }
    }

    // --- STAGE 4: Compacted Batched DFlash Context KV Commit (1 pass for all accepted rows!) ---
    const int tot_commit = static_cast<int>(h_commit_src.size());
    if (tot_commit > 0) {
        auto run_commit_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            const auto& df = rs.dflash;
            auto& df_sc = rs.df_scratch;
            hipStream_t stream = rs.stream;

            ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_commit_src_idx, h_commit_src.data(), tot_commit * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_commit_seq_idx, h_commit_seq.data(), tot_commit * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(df_sc.d_commit_pos_arr, h_commit_pos.data(), tot_commit * sizeof(int32_t), hipMemcpyHostToDevice, stream));

            launch_mg_gather_rows_f32(df_sc.d_aux_cat, df_sc.d_aux_compact, df_sc.d_commit_src_idx, tot_commit, df.fc_col_count, stream);
            run_linear(r, df_sc.d_aux_compact, df.fc, df_sc.d_ctx_h, tot_commit, false);
            if (tp_size_ == 2) {
                if (tot_commit <= 16) {
                    comm_.allreduce_sum_bf16_rmsnorm(r, df_sc.d_ctx_h, df.d_hidden_norm,
                                                     df_sc.d_ctx_norm, tot_commit, H, dfc.rms_norm_eps, stream);
                } else {
                    comm_.allreduce_sum(r, df_sc.d_ctx_h, tot_commit * H, stream);
                    launch_mg_std_rmsnorm(df_sc.d_ctx_h, df.d_hidden_norm, df_sc.d_ctx_norm,
                                          tot_commit, H, dfc.rms_norm_eps, stream);
                }
            } else {
                launch_mg_std_rmsnorm(df_sc.d_ctx_h, df.d_hidden_norm, df_sc.d_ctx_norm,
                                      tot_commit, H, dfc.rms_norm_eps, stream);
            }
            run_linear(r, df_sc.d_ctx_norm, df.all_ctx_kv, df_sc.d_ctx_kv, tot_commit, false);
            launch_mg_dflash_ctx_kv_store_batch(df_sc.d_ctx_kv, df.d_k_norms_packed,
                                                df_sc.d_df_k_ring_ptrs, df_sc.d_df_v_ring_ptrs,
                                                df_sc.d_commit_seq_idx, df_sc.d_commit_pos_arr,
                                                df_L, df_ring_cap, tot_commit, df_local_kv,
                                                dfc.rms_norm_eps, dfc.rope_theta, stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        };
        if (tp_size_ == 2) runner_.run_both(run_commit_rank);
        else run_commit_rank(0);
    }
}

std::vector<int32_t> MuseGlimmerEngine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                            ISequenceState& state_base,
                                                            int cached_prefix_len,
                                                            int max_new_tokens,
                                                            float temperature, float top_p,
                                                            bool use_mtp, int mtp_steps,
                                                            std::function<void(int32_t)> on_token,
                                                            GenMetrics* out_metrics,
                                                            std::vector<int32_t>* out_fed_tokens,
                                                            int /*checkpoint_pos*/) {
    if (prompt_ids.empty() || max_new_tokens <= 0) return {};
    auto& mst = dynamic_cast<MuseGlimmerSequenceState&>(state_base);
    const bool do_dflash = use_mtp && has_dflash_ && (mtp_steps > 0) && (max_new_tokens > 1);
    if (do_dflash) mst.ensure_dflash_kv(cfg_.dflash);

    int total = static_cast<int>(prompt_ids.size());
    int cached = std::max(0, std::min(cached_prefix_len, total - 1));
    if (cached != state_base.get_cur_pos() || (do_dflash && cached > 0 && mst.dflash_synced_pos != cached)) {
        state_base.reset_state();
        cached = 0;
    }
    int prefill_toks = total - cached;

    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> suffix(prompt_ids.begin() + cached, prompt_ids.end());
    {
        struct CapGuard {
            bool& flag;
            bool prev;
            ~CapGuard() { flag = prev; }
        } cap_g{capture_dflash_on_prefill_, capture_dflash_on_prefill_};
        capture_dflash_on_prefill_ = do_dflash;
        forward(suffix, state_base, logits, false);
    }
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

    int mtp_drafted = 0, mtp_accepted = 0, mtp_verify_steps = 0;
    static const bool df_prof = []() {
        const char* env = std::getenv("ROQ_DFLASH_PROFILE");
        return (env && env[0] == '1');
    }();
    double prof_draft_ms = 0.0, prof_verify_ms = 0.0, prof_commit_ms = 0.0;
    auto d0 = std::chrono::steady_clock::now();
    if (do_dflash) {
        const int max_spec = std::min(mtp_steps, cfg_.dflash.num_spec_tokens());
        static const int env_fixed_b = []() {
            const char* env = std::getenv("ROQ_DFLASH_FIXED_B");
            if (!env) return 0;
            int v = std::atoi(env);
            return (v == 8 || v == 16) ? v : 0;
        }();
        static const bool allow_lookup = []() {
            const char* env = std::getenv("ROQ_DFLASH_NO_LOOKUP");
            return !(env && env[0] == '1');
        }();

        // Lightweight O(1) Prompt/History 4-gram lookup table (greedy mode only -> 0.00ms draft, 100% bit-exact!)
        auto hash4 = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
            uint64_t h = static_cast<uint32_t>(a);
            h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint32_t>(b);
            h = (h * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint32_t>(c);
            h = (h * 0x94D049BB133111EBULL) ^ static_cast<uint32_t>(d);
            return h ^ (h >> 31);
        };
        std::unordered_map<uint64_t, int> ngram4_last;
        const bool use_lookup = allow_lookup && (temperature <= 1e-5f);
        if (use_lookup && fed_tokens.size() >= 8) {
            const int n_fed = static_cast<int>(fed_tokens.size());
            const int i_start = std::max(3, n_fed - 32768);
            ngram4_last.reserve(static_cast<size_t>(n_fed - i_start));
            for (int i = i_start; i < n_fed - 1; ++i) {
                ngram4_last[hash4(fed_tokens[i - 3], fed_tokens[i - 2], fed_tokens[i - 1], fed_tokens[i])] = i;
            }
        }
        auto index_last_fed = [&]() {
            if (!use_lookup || fed_tokens.size() < 5) return;
            // Index the 4-gram ending at fed_tokens[sz - 2] (guaranteed to have >= 1 continuation token at sz - 1)
            const int i = static_cast<int>(fed_tokens.size()) - 2;
            ngram4_last[hash4(fed_tokens[i - 3], fed_tokens[i - 2], fed_tokens[i - 1], fed_tokens[i])] = i;
        };

        int cur_B = (env_fixed_b != 0) ? env_fixed_b : 8; // Start at fast B=8 (k=7); promote to B=16 when accept >= 5!
        if (max_spec <= 7) cur_B = 8;
        int low_acc_streak = 0;
        int lookup_cooldown = 0;
        int lookup_steps = 0;

        int32_t drafts[15]{};
        int32_t verify_ids[16]{};
        int32_t cand_ids[15][16]{};
        float   realized_scores[15][16]{};
        uint64_t step_seed = (temperature > 1e-5f)
            ? (static_cast<uint64_t>(rng()) << 32 | static_cast<uint64_t>(rng())) : 42ULL;

        while (static_cast<int>(gen.size()) < max_new_tokens) {
            if (next_tok == cfg_.eos_token_id || next_tok == cfg_.eot_token_id) break;
            const int remaining = max_new_tokens - static_cast<int>(gen.size());

            // Try O(1) Prompt 4-gram Lookup Draft (0.00 ms GPU draft, verified via B=8 target graph!)
            int step_B = cur_B;
            int k_draft = std::min({max_spec, step_B - 1, remaining});
            bool used_lookup = false;
            auto tp0 = df_prof ? std::chrono::steady_clock::now() : d0;
            if (use_lookup && lookup_cooldown == 0 && fed_tokens.size() >= 4 && remaining >= 3) {
                const int n_fed = static_cast<int>(fed_tokens.size());
                const int32_t q0 = fed_tokens[n_fed - 3];
                const int32_t q1 = fed_tokens[n_fed - 2];
                const int32_t q2 = fed_tokens[n_fed - 1];
                const int32_t q3 = next_tok;
                auto it = ngram4_last.find(hash4(q0, q1, q2, q3));
                if (it != ngram4_last.end()) {
                    const int mp = it->second;
                    if (mp >= 3 && mp + 3 < n_fed &&
                        fed_tokens[mp - 3] == q0 && fed_tokens[mp - 2] == q1 &&
                        fed_tokens[mp - 1] == q2 && fed_tokens[mp] == q3) {
                        const int lk_cap = std::min({max_spec, 7, remaining, n_fed - 1 - mp});
                        if (lk_cap >= 3) {
                            step_B = 8;
                            k_draft = lk_cap;
                            for (int i = 0; i < lk_cap; ++i) drafts[i] = fed_tokens[mp + 1 + i];
                            for (int i = lk_cap; i < 7; ++i) drafts[i] = drafts[lk_cap - 1];
                            used_lookup = true;
                            ++lookup_steps;
                        }
                    }
                }
            }
            if (!used_lookup) {
                if (lookup_cooldown > 0) --lookup_cooldown;
                step_seed = step_seed * 6364136223846793005ULL + 1442695040888963407ULL;
                run_dflash_draft_step(next_tok, mst, temperature, step_seed, step_B, drafts, cand_ids, realized_scores);
            }
            auto tp1 = df_prof ? std::chrono::steady_clock::now() : d0;

            verify_ids[0] = next_tok;
            for (int i = 0; i < step_B - 1; ++i) verify_ids[i + 1] = drafts[i];

            const int verify_pos = mst.cur_pos;
            int n_acc = 0;
            int32_t bonus_next = 0;
            run_dflash_verify_step(verify_ids, k_draft, step_B, mst, temperature, top_p, rng,
                                   cand_ids, realized_scores, n_acc, bonus_next);
            auto tp2 = df_prof ? std::chrono::steady_clock::now() : d0;

            mtp_drafted += k_draft;
            mtp_accepted += n_acc;
            mtp_verify_steps += 1;

            if (used_lookup) {
                if (n_acc == 0) lookup_cooldown = 2;
            } else if (env_fixed_b == 0 && max_spec > 7) {
                if (step_B == 8 && n_acc >= 5) {
                    cur_B = 16;
                    low_acc_streak = 0;
                } else if (step_B == 16) {
                    if (n_acc <= 3) {
                        if (++low_acc_streak >= 2) { cur_B = 8; low_acc_streak = 0; }
                    } else {
                        low_acc_streak = 0;
                    }
                }
            }

            fed_tokens.push_back(next_tok);
            index_last_fed();
            int n_commit = 1;
            bool stopped = false;
            for (int i = 0; i < n_acc; ++i) {
                const int32_t dt = drafts[i];
                gen.push_back(dt);
                if (on_token) on_token(dt);
                if (dt == cfg_.eos_token_id || dt == cfg_.eot_token_id ||
                    static_cast<int>(gen.size()) >= max_new_tokens) {
                    stopped = true;
                    break;
                }
                fed_tokens.push_back(dt);
                index_last_fed();
                n_commit = 2 + i;
            }
            if (!stopped) {
                gen.push_back(bonus_next);
                if (on_token) on_token(bonus_next);
                next_tok = bonus_next;
                if (bonus_next == cfg_.eos_token_id || bonus_next == cfg_.eot_token_id ||
                    static_cast<int>(gen.size()) >= max_new_tokens) {
                    stopped = true;
                }
            }
            // O(1) Target KV rollback + commit ONLY the n_commit accepted aux hidden states to DFlash KV ring!
            mst.cur_pos = verify_pos + n_commit;
            commit_dflash_ctx_kv(mst, verify_pos, n_commit, /*sync=*/stopped || df_prof);
            if (df_prof) {
                auto tp3 = std::chrono::steady_clock::now();
                if (mtp_verify_steps > 1) { // exclude step 1 cold graph capture
                    prof_draft_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_verify_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_commit_ms += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                }
            }
            if (stopped) break;
        }
        if (df_prof && mtp_verify_steps > 1) {
            const int n = mtp_verify_steps - 1;
            fprintf(stderr, "[DFlash2-Prof] warm steps=%d (lookup=%d) | avg draft=%.2f ms | avg verify=%.2f ms | avg commit=%.2f ms | total=%.2f ms/step\n",
                    n, lookup_steps, prof_draft_ms / n, prof_verify_ms / n, prof_commit_ms / n,
                    (prof_draft_ms + prof_verify_ms + prof_commit_ms) / n);
        }
    } else {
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
        out_metrics->mtp_enabled = do_dflash;
        out_metrics->mtp_drafted = mtp_drafted;
        out_metrics->mtp_accepted = mtp_accepted;
        out_metrics->mtp_verify_steps = mtp_verify_steps;
        out_metrics->mtp_accept_rate = (mtp_drafted > 0) ? (static_cast<double>(mtp_accepted) / mtp_drafted) : 0.0;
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
