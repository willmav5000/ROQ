// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/inkling2_runtime.h"
#include "roq/codecs.h"
#include "roq/engine_common.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/safetensors.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace roq {

namespace {

inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t host_f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float host_ue8m0_to_f32(uint8_t e) {
    if (e == 255) return 0.0f;
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

float* upload_f32_vec(const float* src, size_t n, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* ptr = nullptr;
    size_t bytes = n * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&ptr, bytes));
    ROQ_HIP_CHECK(hipMemcpy(ptr, src, bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return ptr;
}

uint16_t* upload_u16_vec(const uint16_t* src, size_t n, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    uint16_t* ptr = nullptr;
    size_t bytes = n * sizeof(uint16_t);
    ROQ_HIP_CHECK(hipMalloc(&ptr, bytes));
    ROQ_HIP_CHECK(hipMemcpy(ptr, src, bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return ptr;
}

DeviceMatrix upload_bf16_matrix(const uint16_t* src, int rows, int cols, int dev, size_t& vram) {
    DeviceMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.codec = Codec::BF16;
    m.bytes = static_cast<size_t>(rows) * cols * 2;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
    ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, src, m.bytes, hipMemcpyHostToDevice));
    vram += m.bytes;
    return m;
}

DeviceMatrix upload_raw_matrix(const void* src, size_t bytes, int rows, int cols,
                               Codec codec, uint32_t seed, int dev, size_t& vram,
                               uint32_t out_seed = 0) {
    DeviceMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.codec = codec;
    m.hadamard_seed = seed;
    m.out_fwht_seed = out_seed;
    m.bytes = bytes;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, bytes));
    ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, src, bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return m;
}

// Slice rows [row_start .. row_start + row_count) from a 2D ROQ or BF16 matrix
std::vector<uint8_t> slice_matrix_rows(const uint8_t* src, Codec codec,
                                       int total_rows, int cols,
                                       int row_start, int row_count) {
    if (is_ft_codec(codec)) {
        return slice_roq_rows(src, total_rows, cols, codec, row_start, row_count);
    }
    if (codec == Codec::BF16 || codec == Codec::FP16) {
        size_t row_b = static_cast<size_t>(cols) * 2;
        std::vector<uint8_t> out(static_cast<size_t>(row_count) * row_b);
        std::memcpy(out.data(), src + static_cast<size_t>(row_start) * row_b, out.size());
        return out;
    }
    size_t src_hdr = row_scales_padded_bytes(total_rows, codec);
    size_t dst_hdr = row_scales_padded_bytes(row_count, codec);
    size_t blocks_per_row = (static_cast<size_t>(cols) + ROQ_BLOCK_ELEMS - 1) / ROQ_BLOCK_ELEMS;
    size_t row_b = blocks_per_row * block_bytes_for_codec(codec);
    std::vector<uint8_t> out(dst_hdr + static_cast<size_t>(row_count) * row_b, 0);
    if (dst_hdr > 0 && src_hdr > 0) {
        std::memcpy(out.data(),
                    src + static_cast<size_t>(row_start) * sizeof(float),
                    static_cast<size_t>(row_count) * sizeof(float));
    }
    std::memcpy(out.data() + dst_hdr,
                src + src_hdr + static_cast<size_t>(row_start) * row_b,
                static_cast<size_t>(row_count) * row_b);
    return out;
}

// Slice columns [col_start .. col_start + col_count) from a 2D ROQ or BF16 matrix (col_start/col_count % 128 == 0)
std::vector<uint8_t> slice_matrix_cols(const uint8_t* src, Codec codec,
                                       int rows, int total_cols,
                                       int col_start, int col_count) {
    if (is_ft_codec(codec)) {
        return slice_roq_cols(src, rows, total_cols, codec, col_start, col_count);
    }
    if (codec == Codec::BF16 || codec == Codec::FP16) {
        std::vector<uint8_t> out(static_cast<size_t>(rows) * col_count * 2);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(out.data() + static_cast<size_t>(r) * col_count * 2,
                        src + (static_cast<size_t>(r) * total_cols + col_start) * 2,
                        static_cast<size_t>(col_count) * 2);
        }
        return out;
    }
    size_t hdr = row_scales_padded_bytes(rows, codec);
    size_t src_bpr = static_cast<size_t>(total_cols) / ROQ_BLOCK_ELEMS;
    size_t dst_bpr = static_cast<size_t>(col_count) / ROQ_BLOCK_ELEMS;
    size_t blk_b = block_bytes_for_codec(codec);
    size_t blk_start = static_cast<size_t>(col_start) / ROQ_BLOCK_ELEMS;
    std::vector<uint8_t> out(hdr + static_cast<size_t>(rows) * dst_bpr * blk_b, 0);
    if (hdr > 0) std::memcpy(out.data(), src, hdr);
    const uint8_t* sbody = src + hdr;
    uint8_t* dbody = out.data() + hdr;
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dbody + static_cast<size_t>(r) * dst_bpr * blk_b,
                    sbody + (static_cast<size_t>(r) * src_bpr + blk_start) * blk_b,
                    dst_bpr * blk_b);
    }
    return out;
}

// Slice experts [e_start .. e_start + e_count) from a stacked [E, rows, cols] or EXPERT_MIXED tensor!
std::vector<uint8_t> slice_experts(const uint8_t* src, Codec codec,
                                   int total_e, int rows, int cols,
                                   int e_start, int e_count) {
    if (codec == Codec::EXPERT_MIXED) {
        const ExpertSlice* in_slices = reinterpret_cast<const ExpertSlice*>(src + 16);
        size_t hdr_bytes = align_up(16 + static_cast<size_t>(e_count) * sizeof(ExpertSlice), 128);
        size_t total_body = 0;
        for (int i = 0; i < e_count; ++i) {
            total_body += align_up(in_slices[e_start + i].bytes, 128);
        }
        std::vector<uint8_t> out(hdr_bytes + total_body, 0);
        uint32_t meta[4] = {static_cast<uint32_t>(e_count), static_cast<uint32_t>(rows),
                            static_cast<uint32_t>(cols), 0u};
        std::memcpy(out.data(), meta, 16);
        ExpertSlice* out_slices = reinterpret_cast<ExpertSlice*>(out.data() + 16);
        uint64_t cur = hdr_bytes;
        for (int i = 0; i < e_count; ++i) {
            const ExpertSlice& sl = in_slices[e_start + i];
            out_slices[i] = sl;
            out_slices[i].rel_offset = cur;
            std::memcpy(out.data() + cur, src + sl.rel_offset, sl.bytes);
            cur += align_up(sl.bytes, 128);
        }
        return out;
    } else {
        size_t e_bytes = matrix_payload_bytes(rows, cols, codec);
        std::vector<uint8_t> out(static_cast<size_t>(e_count) * e_bytes);
        std::memcpy(out.data(), src + static_cast<size_t>(e_start) * e_bytes, out.size());
        (void)total_e;
        return out;
    }
}

// Pack native ModelOpt NVFP4 expert tensor [E, N, K/2] + scales [E, N, K/16] + amax [E] / denom
// into exact lossless ROQ_NVFP4 stacked [e_count, N, K], optionally de-interleaving w13 (2*i=gate, 2*i+1=up)!
std::vector<uint8_t> pack_native_nvfp4_experts(const uint8_t* w_u8,
                                               const uint8_t* sc_fp8,
                                               const float* amax_arr,
                                               float outer_denom,
                                               int N, int K,
                                               int e_start, int e_count,
                                               bool deinterleave_gu) {
    const int blocks_per_row = K / 128;
    const size_t row_hdr = row_scales_padded_bytes(N, Codec::ROQ_NVFP4);
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * sizeof(BlockNVFP4);
    const size_t exp_bytes = row_hdr + static_cast<size_t>(N) * row_bytes;
    std::vector<uint8_t> out(static_cast<size_t>(e_count) * exp_bytes, 0);

    const size_t st_row_q_bytes = static_cast<size_t>(K) / 2;
    const size_t st_row_sc_bytes = static_cast<size_t>(K) / 16;
    const int I = N / 2;

    for (int le = 0; le < e_count; ++le) {
        int e = e_start + le;
        float outer_sc = amax_arr[e] / outer_denom;
        uint8_t* dst_e = out.data() + static_cast<size_t>(le) * exp_bytes;
        float* dst_rscales = reinterpret_cast<float*>(dst_e);
        uint8_t* dst_body = dst_e + row_hdr;

        const uint8_t* src_q_e = w_u8 + static_cast<size_t>(e) * N * st_row_q_bytes;
        const uint8_t* src_s_e = sc_fp8 + static_cast<size_t>(e) * N * st_row_sc_bytes;

        for (int dst_r = 0; dst_r < N; ++dst_r) {
            int src_r = dst_r;
            if (deinterleave_gu) {
                src_r = (dst_r < I) ? (2 * dst_r) : (2 * (dst_r - I) + 1);
            }
            dst_rscales[dst_r] = outer_sc;
            const uint8_t* sq = src_q_e + static_cast<size_t>(src_r) * st_row_q_bytes;
            const uint8_t* ss = src_s_e + static_cast<size_t>(src_r) * st_row_sc_bytes;
            BlockNVFP4* db = reinterpret_cast<BlockNVFP4*>(dst_body + static_cast<size_t>(dst_r) * row_bytes);
            for (int b = 0; b < blocks_per_row; ++b) {
                std::memcpy(db[b].q, sq + static_cast<size_t>(b) * 64, 64);
                std::memcpy(db[b].micro_scales, ss + static_cast<size_t>(b) * 8, 8);
            }
        }
    }
    return out;
}

// Convert native MXFP8 expert tensor (layers 20..23: F8_E4M3 [E, N, K] + U8 UE8M0 [E, N, K/32])
// to exact BF16 stacked [e_count, N, K], optionally de-interleaving w13 (2*i=gate, 2*i+1=up)!
std::vector<uint8_t> unpack_native_mxfp8_experts_to_bf16(const uint8_t* w_fp8,
                                                         const uint8_t* sc_ue8m0,
                                                         int N, int K,
                                                         int e_start, int e_count,
                                                         bool deinterleave_gu) {
    const size_t exp_elems = static_cast<size_t>(N) * K;
    std::vector<uint8_t> out(static_cast<size_t>(e_count) * exp_elems * 2);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
    const int groups_per_row = K / 32;
    const int I = N / 2;

    for (int le = 0; le < e_count; ++le) {
        int e = e_start + le;
        const uint8_t* sq_e = w_fp8 + static_cast<size_t>(e) * N * K;
        const uint8_t* ss_e = sc_ue8m0 + static_cast<size_t>(e) * N * groups_per_row;
        uint16_t* dst_e = dst + static_cast<size_t>(le) * exp_elems;

        for (int dst_r = 0; dst_r < N; ++dst_r) {
            int src_r = dst_r;
            if (deinterleave_gu) {
                src_r = (dst_r < I) ? (2 * dst_r) : (2 * (dst_r - I) + 1);
            }
            const uint8_t* sq = sq_e + static_cast<size_t>(src_r) * K;
            const uint8_t* ss = ss_e + static_cast<size_t>(src_r) * groups_per_row;
            uint16_t* dr = dst_e + static_cast<size_t>(dst_r) * K;
            for (int g = 0; g < groups_per_row; ++g) {
                float sc = host_ue8m0_to_f32(ss[g]);
                for (int j = 0; j < 32; ++j) {
                    float v = fp8_e4m3_to_float(sq[g * 32 + j]) * sc;
                    dr[g * 32 + j] = host_f32_to_bf16(v);
                }
            }
        }
    }
    return out;
}

} // namespace

// ============================================================================
// Ink2RankState::free_all
// ============================================================================
void Ink2RankState::free_all() {
    (void)hipSetDevice(device_id);
    tok_emb.free_on(device_id);
    if (d_embed_norm) { (void)hipFree(d_embed_norm); d_embed_norm = nullptr; }
    if (d_output_res_q) { (void)hipFree(d_output_res_q); d_output_res_q = nullptr; }
    if (d_output_norm) { (void)hipFree(d_output_norm); d_output_norm = nullptr; }
    if (d_all_loop_msg_q) { (void)hipFree(d_all_loop_msg_q); d_all_loop_msg_q = nullptr; }
    lm_head.free_on(device_id);

    for (int ci = 0; ci < 12; ++ci) {
        for (int ri = 0; ri < 4; ++ri) {
            if (loop_ctrls[ci][ri].d_down_f16) { (void)hipFree(loop_ctrls[ci][ri].d_down_f16); loop_ctrls[ci][ri].d_down_f16 = nullptr; }
            if (loop_ctrls[ci][ri].d_forget_f16) { (void)hipFree(loop_ctrls[ci][ri].d_forget_f16); loop_ctrls[ci][ri].d_forget_f16 = nullptr; }
            if (loop_ctrls[ci][ri].d_gain_f16) { (void)hipFree(loop_ctrls[ci][ri].d_gain_f16); loop_ctrls[ci][ri].d_gain_f16 = nullptr; }
        }
    }
    for (auto& lw : layers) {
        if (lw.d_attn_res_q) (void)hipFree(lw.d_attn_res_q);
        if (lw.d_mlp_res_q) (void)hipFree(lw.d_mlp_res_q);
        if (lw.d_qkv_norms) (void)hipFree(lw.d_qkv_norms);
        if (lw.d_mlp_norm) (void)hipFree(lw.d_mlp_norm);
        lw.qgrs.free_on(device_id);
        lw.wk.free_on(device_id);
        lw.wv.free_on(device_id);
        lw.wo.free_on(device_id);
        if (lw.d_k_sconv) (void)hipFree(lw.d_k_sconv);
        if (lw.d_v_sconv) (void)hipFree(lw.d_v_sconv);
        if (lw.d_attn_sconv) (void)hipFree(lw.d_attn_sconv);
        if (lw.d_mlp_sconv) (void)hipFree(lw.d_mlp_sconv);
        if (lw.d_k_conv_proj) (void)hipFree(lw.d_k_conv_proj);
        if (lw.d_v_conv_proj) (void)hipFree(lw.d_v_conv_proj);
        if (lw.d_q_clip) (void)hipFree(lw.d_q_clip);
        if (lw.d_rel_clip) (void)hipFree(lw.d_rel_clip);
        if (lw.d_rel_bias) (void)hipFree(lw.d_rel_bias);
        if (lw.d_router_w_bf16) (void)hipFree(lw.d_router_w_bf16);
        if (lw.d_router_bias) (void)hipFree(lw.d_router_bias);
        lw.w13_experts.free_on(device_id);
        lw.w2_experts.free_on(device_id);
    }
    layers.clear();
    scratch.free_all(device_id);
    codebooks.free(device_id);
    if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
    vram_bytes = 0;
}

// ============================================================================
// Ink2ScratchGPU::allocate / free_all
// ============================================================================
void Ink2ScratchGPU::allocate(const Inkling2Config& cfg, int tp_size, int max_tok, int dev) {
    free_all(dev);
    max_tokens = max_tok;
    ROQ_HIP_CHECK(hipSetDevice(dev));

    const int H = cfg.hidden_size;
    const int local_q = cfg.num_attention_heads / tp_size;
    const int local_kv = cfg.num_key_value_heads / tp_size;
    const int local_qgrs = local_q * (128 + 128 + 16 + 1);
    const int V_local = (cfg.unpadded_vocab_size + tp_size - 1) / tp_size;
    const int T = max_tok;

    ROQ_HIP_CHECK(hipMalloc(&d_tokens, T * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_p, static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_partial, static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_prelude, static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_blocks, static_cast<size_t>(T) * 4 * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_bank0, static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_bank1, static_cast<size_t>(T) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_msg_w, static_cast<size_t>(48) * T * 2 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_hm_norm, static_cast<size_t>(T) * 2 * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_zeta, static_cast<size_t>(T) * cfg.gate_rank * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ar, static_cast<size_t>(3) * T * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_norm, static_cast<size_t>(3) * T * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x_rot, static_cast<size_t>(3) * T * std::max(H, local_q * 128) * sizeof(float)));

    ROQ_HIP_CHECK(hipMalloc(&d_qgrs, static_cast<size_t>(T) * local_qgrs * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k_raw, static_cast<size_t>(T) * local_kv * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v_raw, static_cast<size_t>(T) * local_kv * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k_conv, static_cast<size_t>(T) * local_kv * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v_conv, static_cast<size_t>(T) * local_kv * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_k_dyn, static_cast<size_t>(T) * local_kv * 4 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_v_dyn, static_cast<size_t>(T) * local_kv * 4 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_q_f16, static_cast<size_t>(T) * local_q * 128 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_r_f16, static_cast<size_t>(T) * local_q * 16 * sizeof(__half)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn_split, static_cast<size_t>(4) * 16 * local_q * 130 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_attn_out, static_cast<size_t>(T) * local_q * 128 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_dense_out, static_cast<size_t>(T) * H * sizeof(float)));

    ROQ_HIP_CHECK(hipMalloc(&d_router_logits, static_cast<size_t>(T) * cfg.n_routed_experts * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_topk_ids, static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_topk_w, static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_moe_act, static_cast<size_t>(T) * cfg.num_experts_per_tok * cfg.intermediate_size * sizeof(float)));

    logits_rows_max = std::min(T, 256);
    ROQ_HIP_CHECK(hipMalloc(&d_logits, static_cast<size_t>(logits_rows_max) * V_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_s_val, 16 * 2048 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_s_idx, 16 * 2048 * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_val, kMaxBatch * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_idx, kMaxBatch * sizeof(int32_t)));
    topk_sc.allocate(dev);

    size_t v_batch = static_cast<size_t>(cfg.num_visits()) * kMaxBatch;
    ROQ_HIP_CHECK(hipMalloc(&d_batch_hist_k, v_batch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_hist_v, v_batch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_hist_attn, v_batch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_hist_mlp, v_batch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_k_data, v_batch * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_v_data, v_batch * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_k_scale, v_batch * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_v_scale, v_batch * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_ring_caps, v_batch * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_pos, kMaxBatch * sizeof(int32_t)));
}

void Ink2ScratchGPU::free_all(int dev) {
    if (!d_tokens) return;
    (void)hipSetDevice(dev);
    auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    ff(d_tokens); ff(d_pos); ff(d_p); ff(d_partial); ff(d_prelude); ff(d_blocks);
    ff(d_bank0); ff(d_bank1); ff(d_msg_w); ff(d_hm_norm); ff(d_zeta); ff(d_ar); ff(d_norm); ff(d_x_rot);
    ff(d_qgrs); ff(d_k_raw); ff(d_v_raw); ff(d_k_conv); ff(d_v_conv);
    ff(d_k_dyn); ff(d_v_dyn); ff(d_q_f16); ff(d_r_f16); ff(d_attn_split);
    ff(d_attn_out); ff(d_dense_out);
    ff(d_router_logits); ff(d_topk_ids); ff(d_topk_w); ff(d_moe_act);
    ff(d_logits); ff(d_argmax_s_val); ff(d_argmax_s_idx); ff(d_argmax_val); ff(d_argmax_idx);
    topk_sc.free_all(dev);
    ff(d_batch_hist_k); ff(d_batch_hist_v); ff(d_batch_hist_attn); ff(d_batch_hist_mlp);
    ff(d_batch_k_data); ff(d_batch_v_data); ff(d_batch_k_scale); ff(d_batch_v_scale);
    ff(d_batch_ring_caps); ff(d_batch_pos);
    max_tokens = 0;
    logits_rows_max = 0;
}

// ============================================================================
// Inkling2Engine::load_bf16_reference (Official 19.53 GB NVFP4+MXFP8+BF16)
// ============================================================================
void Inkling2Engine::load_bf16_reference(const std::string& model_dir, int tp_size,
                                         int max_ctx, int max_prefill_chunk) {
    shutdown();
    tp_size_ = (tp_size >= 2) ? 2 : 1;
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = KVCodec::BF16; // exact FP16 KV for reference mode

    cfg_ = Inkling2Config::from_config_json(model_dir + "/config.json");
    SafeTensorsDir st(model_dir);

    init_ranks_and_p2p();
    CodebookBundle host_cb = build_universal_codebooks();

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int L = cfg_.num_hidden_layers;
    const int V = cfg_.vocab_size;
    const int V_unpad = cfg_.unpadded_vocab_size;

    std::printf("[Inkling2] Loading Official Reference from %s (TP=%d, 24L/48V, 128E MoE, max_ctx=%d)...\n",
                model_dir.c_str(), tp_size_, max_ctx_);
    std::fflush(stdout);

    auto emb_bf16 = st.read_as_bf16("model.llm.embed.weight");
    auto emb_norm = st.read_as_fp32("model.llm.embed_norm.weight");
    auto out_res_q = st.read_as_fp32("model.llm.attn_res.output_query");
    auto out_norm = st.read_as_fp32("model.llm.norm.weight");
    auto unemb_bf16 = st.read_as_bf16("model.llm.unembed.weight");

    // Pack middle_cycle_cross_pass_queries [24, H] & kv_queries [24, H] -> [48, H]
    auto cp_q = st.read_as_fp32("model.llm.middle_cycle_cross_pass_queries");
    auto cp_kv = st.read_as_fp32("model.llm.middle_cycle_cross_pass_kv_queries");
    std::vector<float> all_loop_q(48ULL * H, 0.0f);
    for (int ci = 0; ci < 12; ++ci) {
        std::memcpy(all_loop_q.data() + (ci * 4 + 0) * H, cp_q.data()  + (ci * 2 + 0) * H, H * sizeof(float));
        std::memcpy(all_loop_q.data() + (ci * 4 + 1) * H, cp_kv.data() + (ci * 2 + 0) * H, H * sizeof(float));
        std::memcpy(all_loop_q.data() + (ci * 4 + 2) * H, cp_kv.data() + (ci * 2 + 1) * H, H * sizeof(float));
        std::memcpy(all_loop_q.data() + (ci * 4 + 3) * H, cp_q.data()  + (ci * 2 + 1) * H, H * sizeof(float));
    }

    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        rk.codebooks.upload(host_cb, rk.device_id);
        rk.codebooks.use_qt_v2 = true;
        rk.local_q_heads = cfg_.num_attention_heads / tp_size_;
        rk.local_kv_heads = cfg_.num_key_value_heads / tp_size_;
        rk.local_experts = E / tp_size_;
        rk.expert_start = r * rk.local_experts;

        int v_split = (tp_size_ == 2) ? ((V_unpad / 2) & ~127) : V_unpad;
        rk.vocab_start = (r == 0) ? 0 : v_split;
        rk.vocab_count = (r == 0) ? v_split : (V_unpad - v_split);

        rk.tok_emb = upload_bf16_matrix(emb_bf16.data(), V, H, rk.device_id, rk.vram_bytes);
        rk.d_embed_norm = upload_f32_vec(emb_norm.data(), H, rk.device_id, rk.vram_bytes);
        rk.d_output_res_q = upload_f32_vec(out_res_q.data(), H, rk.device_id, rk.vram_bytes);
        rk.d_output_norm = upload_f32_vec(out_norm.data(), H, rk.device_id, rk.vram_bytes);
        rk.d_all_loop_msg_q = upload_f32_vec(all_loop_q.data(), 48ULL * H, rk.device_id, rk.vram_bytes);

        rk.lm_head = upload_bf16_matrix(unemb_bf16.data() + static_cast<size_t>(rk.vocab_start) * H,
                                        rk.vocab_count, H, rk.device_id, rk.vram_bytes);
        rk.layers.resize(L);
    }

    // Load loop controllers for core layers 6..17
    const char* role_names[4] = {"attn", "k", "v", "mlp"};
    for (int ci = 0; ci < 12; ++ci) {
        int l = cfg_.core_start + ci;
        for (int ri = 0; ri < 4; ++ri) {
            std::string pfx = "model.llm.layers." + std::to_string(l) + ".controllers." + role_names[ri];
            auto read_f16 = [&](const std::string& name) {
                auto f = st.read_as_fp32(name);
                std::vector<uint16_t> h(f.size());
                for (size_t i = 0; i < f.size(); ++i) h[i] = host_f32_to_f16(f[i]);
                return h;
            };
            auto down = read_f16(pfx + ".down_weight");
            auto fg = read_f16(pfx + ".forget_weight");
            auto gn = read_f16(pfx + ".gain_weight");
            for (int r = 0; r < tp_size_; ++r) {
                auto& c = ranks_[r].loop_ctrls[ci][ri];
                c.d_down_f16 = upload_u16_vec(down.data(), down.size(), ranks_[r].device_id, ranks_[r].vram_bytes);
                c.d_forget_f16 = upload_u16_vec(fg.data(), fg.size(), ranks_[r].device_id, ranks_[r].vram_bytes);
                c.d_gain_f16 = upload_u16_vec(gn.data(), gn.size(), ranks_[r].device_id, ranks_[r].vram_bytes);
            }
        }
    }

    // Load all 24 physical layers
    for (int l = 0; l < L; ++l) {
        const bool is_glob = cfg_.is_global_layer[l];
        std::string lp = "model.llm.layers." + std::to_string(l);

        std::vector<float> attn_res_q;
        if (l >= 1) attn_res_q = st.read_as_fp32("model.llm.attn_res.attn_queries." + std::to_string(l - 1));
        auto mlp_res_q = st.read_as_fp32("model.llm.attn_res.mlp_queries." + std::to_string(l));

        std::vector<float> qkv_norms;
        if (is_glob) {
            auto qn = st.read_as_fp32(lp + ".q_input_norm.weight");
            auto kn = st.read_as_fp32(lp + ".k_input_norm.weight");
            auto vn = st.read_as_fp32(lp + ".v_input_norm.weight");
            qkv_norms.reserve(3 * H);
            qkv_norms.insert(qkv_norms.end(), qn.begin(), qn.end());
            qkv_norms.insert(qkv_norms.end(), kn.begin(), kn.end());
            qkv_norms.insert(qkv_norms.end(), vn.begin(), vn.end());
        } else {
            qkv_norms = st.read_as_fp32(lp + ".attn_norm.weight");
        }
        auto mlp_norm = st.read_as_fp32(lp + ".mlp_norm.weight");

        // Attention projections
        auto wq = st.read_as_bf16(lp + ".attn.wq_du.weight");
        auto wg = st.read_as_bf16(lp + ".attn.gate_attn.weight");
        auto wr = st.read_as_bf16(lp + ".attn.wr_du.weight");
        auto ws = st.read_as_bf16(lp + ".attn.attn_sink_proj.weight");
        auto wk = st.read_as_bf16(lp + ".attn.wk_dv.weight");
        auto wv = st.read_as_bf16(lp + ".attn.wv_dv.weight");
        auto wo = st.read_as_bf16(lp + ".attn.wo_ud.weight");

        // Short convs (global static_w [4, 1024] -> transpose AND reverse tap order!)
        std::vector<float> k_sc(cfg_.kv_dim() * 4), v_sc(cfg_.kv_dim() * 4);
        std::vector<uint16_t> k_cproj, v_cproj;
        if (is_glob) {
            auto ksw = st.read_as_fp32(lp + ".attn.k_sconv.static_w");
            auto vsw = st.read_as_fp32(lp + ".attn.v_sconv.static_w");
            int kv_d = cfg_.kv_dim();
            for (int c = 0; c < kv_d; ++c) {
                for (int t = 0; t < 4; ++t) {
                    k_sc[c * 4 + t] = ksw[(3 - t) * kv_d + c];
                    v_sc[c * 4 + t] = vsw[(3 - t) * kv_d + c];
                }
            }
            auto kp = st.read_as_fp32(lp + ".attn.k_sconv.weight_proj");
            auto vp = st.read_as_fp32(lp + ".attn.v_sconv.weight_proj");
            k_cproj.resize(kp.size()); v_cproj.resize(vp.size());
            for (size_t i = 0; i < kp.size(); ++i) k_cproj[i] = host_f32_to_f16(kp[i]);
            for (size_t i = 0; i < vp.size(); ++i) v_cproj[i] = host_f32_to_f16(vp[i]);
        } else {
            k_sc = st.read_as_fp32(lp + ".attn.k_sconv.weight");
            v_sc = st.read_as_fp32(lp + ".attn.v_sconv.weight");
        }
        auto attn_sc = st.read_as_fp32(lp + ".attn_sconv.weight");
        auto mlp_sc = st.read_as_fp32(lp + ".mlp_sconv.weight");

        // Clip scales & rel bias (transpose [16, 1024] -> [1024, 16] FP16!)
        auto q_clip = st.read_as_fp32(lp + ".attn.q_l2_clip.scale");
        auto r_clip = st.read_as_fp32(lp + ".attn.rel_l2_clip.scale");
        auto rel_raw = st.read_as_fp32(lp + ".attn.rel_logits_proj.proj");
        std::vector<uint16_t> rel_f16(static_cast<size_t>(cfg_.rel_extent) * cfg_.d_rel);
        for (int delta = 0; delta < cfg_.rel_extent; ++delta) {
            for (int d = 0; d < cfg_.d_rel; ++d) {
                rel_f16[delta * cfg_.d_rel + d] = host_f32_to_f16(rel_raw[d * cfg_.rel_extent + delta]);
            }
        }

        // Router
        auto router_w = st.read_as_bf16(lp + ".mlp.gate.weight");
        auto router_b = st.read_as_fp32(lp + ".mlp.gate.bias");

        // MoE experts: layers 0..19 are native NVFP4, layers 20..23 are native MXFP8!
        std::string w13_name = lp + ".mlp.experts.w13_weight";
        std::string w2_name  = lp + ".mlp.experts.w2_weight";
        bool is_nvfp4 = st.has_tensor(w13_name + "_amax");

        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& lw = rk.layers[l];
            lw.is_global = is_glob;
            const int lq = rk.local_q_heads;
            const int lkv = rk.local_kv_heads;
            const int q0 = r * lq;
            const int kv0 = r * lkv;

            if (l >= 1) lw.d_attn_res_q = upload_f32_vec(attn_res_q.data(), attn_res_q.size(), rk.device_id, rk.vram_bytes);
            lw.d_mlp_res_q = upload_f32_vec(mlp_res_q.data(), mlp_res_q.size(), rk.device_id, rk.vram_bytes);
            lw.d_qkv_norms = upload_f32_vec(qkv_norms.data(), qkv_norms.size(), rk.device_id, rk.vram_bytes);
            lw.d_mlp_norm = upload_f32_vec(mlp_norm.data(), mlp_norm.size(), rk.device_id, rk.vram_bytes);

            // Fused local QGRS [lq*128 | lq*128 | lq*16 | lq]
            int qgrs_rows = lq * (128 + 128 + 16 + 1);
            std::vector<uint16_t> qgrs_local;
            qgrs_local.reserve(static_cast<size_t>(qgrs_rows) * H);
            qgrs_local.insert(qgrs_local.end(), wq.begin() + static_cast<size_t>(q0 * 128) * H,
                              wq.begin() + static_cast<size_t>((q0 + lq) * 128) * H);
            qgrs_local.insert(qgrs_local.end(), wg.begin() + static_cast<size_t>(q0 * 128) * H,
                              wg.begin() + static_cast<size_t>((q0 + lq) * 128) * H);
            qgrs_local.insert(qgrs_local.end(), wr.begin() + static_cast<size_t>(q0 * 16) * H,
                              wr.begin() + static_cast<size_t>((q0 + lq) * 16) * H);
            qgrs_local.insert(qgrs_local.end(), ws.begin() + static_cast<size_t>(q0) * H,
                              ws.begin() + static_cast<size_t>(q0 + lq) * H);
            lw.qgrs = upload_bf16_matrix(qgrs_local.data(), qgrs_rows, H, rk.device_id, rk.vram_bytes);

            lw.wk = upload_bf16_matrix(wk.data() + static_cast<size_t>(kv0 * 128) * H, lkv * 128, H, rk.device_id, rk.vram_bytes);
            lw.wv = upload_bf16_matrix(wv.data() + static_cast<size_t>(kv0 * 128) * H, lkv * 128, H, rk.device_id, rk.vram_bytes);

            // Slice wo columns [q0*128 .. (q0+lq)*128)
            std::vector<uint16_t> wo_local(static_cast<size_t>(H) * lq * 128);
            for (int row = 0; row < H; ++row) {
                std::memcpy(wo_local.data() + static_cast<size_t>(row) * lq * 128,
                            wo.data() + static_cast<size_t>(row) * cfg_.q_dim() + q0 * 128,
                            static_cast<size_t>(lq * 128) * 2);
            }
            lw.wo = upload_bf16_matrix(wo_local.data(), H, lq * 128, rk.device_id, rk.vram_bytes);

            lw.d_k_sconv = upload_f32_vec(k_sc.data() + static_cast<size_t>(kv0 * 128) * 4, lkv * 128 * 4, rk.device_id, rk.vram_bytes);
            lw.d_v_sconv = upload_f32_vec(v_sc.data() + static_cast<size_t>(kv0 * 128) * 4, lkv * 128 * 4, rk.device_id, rk.vram_bytes);
            lw.d_attn_sconv = upload_f32_vec(attn_sc.data(), attn_sc.size(), rk.device_id, rk.vram_bytes);
            lw.d_mlp_sconv = upload_f32_vec(mlp_sc.data(), mlp_sc.size(), rk.device_id, rk.vram_bytes);
            if (is_glob) {
                lw.d_k_conv_proj = upload_u16_vec(k_cproj.data() + static_cast<size_t>(kv0 * 4) * H, lkv * 4 * H, rk.device_id, rk.vram_bytes);
                lw.d_v_conv_proj = upload_u16_vec(v_cproj.data() + static_cast<size_t>(kv0 * 4) * H, lkv * 4 * H, rk.device_id, rk.vram_bytes);
            }

            lw.d_q_clip = upload_f32_vec(q_clip.data() + q0 * 128, lq * 128, rk.device_id, rk.vram_bytes);
            lw.d_rel_clip = upload_f32_vec(r_clip.data() + q0 * 16, lq * 16, rk.device_id, rk.vram_bytes);
            lw.d_rel_bias = reinterpret_cast<__half*>(upload_u16_vec(rel_f16.data(), rel_f16.size(), rk.device_id, rk.vram_bytes));

            lw.d_router_w_bf16 = upload_u16_vec(router_w.data(), router_w.size(), rk.device_id, rk.vram_bytes);
            lw.d_router_bias = upload_f32_vec(router_b.data(), router_b.size(), rk.device_id, rk.vram_bytes);

            if (is_nvfp4) {
                const uint8_t* w13_q = reinterpret_cast<const uint8_t*>(st.data_ptr(w13_name));
                const uint8_t* w13_s = reinterpret_cast<const uint8_t*>(st.data_ptr(w13_name + "_scale"));
                const float* w13_am  = reinterpret_cast<const float*>(st.data_ptr(w13_name + "_amax"));
                float w13_den = *reinterpret_cast<const float*>(st.data_ptr(w13_name + "_outer_scale_denominator"));
                auto p13 = pack_native_nvfp4_experts(w13_q, w13_s, w13_am, w13_den, 2 * I, H, rk.expert_start, rk.local_experts, true);
                lw.w13_experts = upload_raw_matrix(p13.data(), p13.size(), rk.local_experts * 2 * I, H, Codec::ROQ_NVFP4, 0, rk.device_id, rk.vram_bytes);

                const uint8_t* w2_q = reinterpret_cast<const uint8_t*>(st.data_ptr(w2_name));
                const uint8_t* w2_s = reinterpret_cast<const uint8_t*>(st.data_ptr(w2_name + "_scale"));
                const float* w2_am  = reinterpret_cast<const float*>(st.data_ptr(w2_name + "_amax"));
                float w2_den = *reinterpret_cast<const float*>(st.data_ptr(w2_name + "_outer_scale_denominator"));
                auto p2 = pack_native_nvfp4_experts(w2_q, w2_s, w2_am, w2_den, H, I, rk.expert_start, rk.local_experts, false);
                lw.w2_experts = upload_raw_matrix(p2.data(), p2.size(), rk.local_experts * H, I, Codec::ROQ_NVFP4, 0, rk.device_id, rk.vram_bytes);
            } else {
                const uint8_t* w13_q = reinterpret_cast<const uint8_t*>(st.data_ptr(w13_name));
                const uint8_t* w13_s = reinterpret_cast<const uint8_t*>(st.data_ptr(w13_name + "_scale"));
                auto b13 = unpack_native_mxfp8_experts_to_bf16(w13_q, w13_s, 2 * I, H, rk.expert_start, rk.local_experts, true);
                lw.w13_experts = upload_raw_matrix(b13.data(), b13.size(), rk.local_experts * 2 * I, H, Codec::BF16, 0, rk.device_id, rk.vram_bytes);

                const uint8_t* w2_q = reinterpret_cast<const uint8_t*>(st.data_ptr(w2_name));
                const uint8_t* w2_s = reinterpret_cast<const uint8_t*>(st.data_ptr(w2_name + "_scale"));
                auto b2 = unpack_native_mxfp8_experts_to_bf16(w2_q, w2_s, H, I, rk.expert_start, rk.local_experts, false);
                lw.w2_experts = upload_raw_matrix(b2.data(), b2.size(), rk.local_experts * H, I, Codec::BF16, 0, rk.device_id, rk.vram_bytes);
            }
        }
    }

    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, ranks_[r].device_id);
        std::printf("[Inkling2] Rank %d loaded (%.2f GB VRAM)\n", r, ranks_[r].vram_bytes / 1e9);
    }
    loaded_ = true;
}

// ============================================================================
// Inkling2Engine::load_roq (.roq quantized checkpoint on TP=1 or TP=2)
// ============================================================================
void Inkling2Engine::load_roq(const std::string& roq_path, int tp_size,
                              KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    shutdown();
    tp_size_ = (tp_size >= 2) ? 2 : 1;
    kv_codec_ = (kv_codec == KVCodec::BF16) ? KVCodec::BF16 : KVCodec::FP8;
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;

    RoqReader reader(roq_path);
    cfg_ = Inkling2Config::from_json_string(reader.metadata_json());

    init_ranks_and_p2p();
    const CodebookBundle& cb = reader.codebooks();

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int E = cfg_.n_routed_experts;
    const int L = cfg_.num_hidden_layers;
    const int V = cfg_.vocab_size;
    const int V_unpad = cfg_.unpadded_vocab_size;

    std::printf("[Inkling2] Loading ROQ checkpoint %s (TP=%d, KV=%s, max_ctx=%d)...\n",
                roq_path.c_str(), tp_size_, kv_codec_ == KVCodec::FP8 ? "FP8" : "FP16", max_ctx_);
    std::fflush(stdout);

    auto req = [&](const std::string& name) -> const TensorEntry& {
        const TensorEntry* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Inkling2 load_roq: missing tensor " + name);
        return *e;
    };

    const auto& e_emb   = req("model.llm.embed.weight");
    const auto& e_enorm = req("model.llm.embed_norm.weight");
    const auto& e_orq   = req("model.llm.attn_res.output_query");
    const auto& e_onorm = req("model.llm.norm.weight");
    const auto& e_unemb = req("model.llm.unembed.weight");
    const auto& e_lmsg  = req("model.llm.all_loop_msg_queries");

    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        rk.codebooks.upload(cb, rk.device_id);
        rk.codebooks.use_qt_v2 = (reader.header().flags & ROQ_FLAG_QT_V2) != 0;
        rk.local_q_heads = cfg_.num_attention_heads / tp_size_;
        rk.local_kv_heads = cfg_.num_key_value_heads / tp_size_;
        rk.local_experts = E / tp_size_;
        rk.expert_start = r * rk.local_experts;

        int v_split = (tp_size_ == 2) ? ((V_unpad / 2) & ~127) : V_unpad;
        rk.vocab_start = (r == 0) ? 0 : v_split;
        rk.vocab_count = (r == 0) ? v_split : (V_unpad - v_split);

        rk.tok_emb = upload_raw_matrix(reader.tensor_ptr(e_emb), e_emb.data_bytes, V, H,
                                       static_cast<Codec>(e_emb.codec), e_emb.hadamard_seed,
                                       rk.device_id, rk.vram_bytes);
        rk.d_embed_norm = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_enorm)), H, rk.device_id, rk.vram_bytes);
        rk.d_output_res_q = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_orq)), H, rk.device_id, rk.vram_bytes);
        rk.d_output_norm = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_onorm)), H, rk.device_id, rk.vram_bytes);
        rk.d_all_loop_msg_q = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_lmsg)), 48ULL * H, rk.device_id, rk.vram_bytes);

        auto lm_slice = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_unemb)),
                                          static_cast<Codec>(e_unemb.codec),
                                          static_cast<int>(e_unemb.shape[0]), H,
                                          rk.vocab_start, rk.vocab_count);
        rk.lm_head = upload_raw_matrix(lm_slice.data(), lm_slice.size(), rk.vocab_count, H,
                                       static_cast<Codec>(e_unemb.codec), e_unemb.hadamard_seed,
                                       rk.device_id, rk.vram_bytes,
                                       (e_unemb.flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e_unemb.hadamard_seed) : 0u);
        rk.layers.resize(L);
    }

    const char* role_names[4] = {"attn", "k", "v", "mlp"};
    for (int ci = 0; ci < 12; ++ci) {
        int l = cfg_.core_start + ci;
        for (int ri = 0; ri < 4; ++ri) {
            std::string pfx = "model.llm.layers." + std::to_string(l) + ".controllers." + role_names[ri];
            const auto& ed = req(pfx + ".down_weight");
            const auto& ef = req(pfx + ".forget_weight");
            const auto& eg = req(pfx + ".gain_weight");
            for (int r = 0; r < tp_size_; ++r) {
                auto& c = ranks_[r].loop_ctrls[ci][ri];
                c.d_down_f16 = upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(ed)), ed.data_bytes / 2, ranks_[r].device_id, ranks_[r].vram_bytes);
                c.d_forget_f16 = upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(ef)), ef.data_bytes / 2, ranks_[r].device_id, ranks_[r].vram_bytes);
                c.d_gain_f16 = upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(eg)), eg.data_bytes / 2, ranks_[r].device_id, ranks_[r].vram_bytes);
            }
        }
    }

    for (int l = 0; l < L; ++l) {
        const bool is_glob = cfg_.is_global_layer[l];
        std::string lp = "model.llm.layers." + std::to_string(l);

        const TensorEntry* e_arq = (l >= 1) ? &req(lp + ".attn_res_q") : nullptr;
        const auto& e_mrq = req(lp + ".mlp_res_q");
        const auto& e_qkn = req(lp + ".qkv_norms");
        const auto& e_mn  = req(lp + ".mlp_norm");

        const auto& e_wq = req(lp + ".attn.wq");
        const auto& e_wg = req(lp + ".attn.wg");
        const auto& e_wr = req(lp + ".attn.wr");
        const auto& e_ws = req(lp + ".attn.ws");
        const auto& e_wk = req(lp + ".attn.wk");
        const auto& e_wv = req(lp + ".attn.wv");
        const auto& e_wo = req(lp + ".attn.wo");

        const auto& e_ksc = req(lp + ".attn.k_sconv");
        const auto& e_vsc = req(lp + ".attn.v_sconv");
        const auto& e_asc = req(lp + ".attn_sconv");
        const auto& e_msc = req(lp + ".mlp_sconv");
        const TensorEntry* e_kcp = is_glob ? &req(lp + ".attn.k_conv_proj") : nullptr;
        const TensorEntry* e_vcp = is_glob ? &req(lp + ".attn.v_conv_proj") : nullptr;

        const auto& e_qc  = req(lp + ".attn.q_clip");
        const auto& e_rc  = req(lp + ".attn.rel_clip");
        const auto& e_rb  = req(lp + ".attn.rel_bias");

        const auto& e_rw  = req(lp + ".mlp.router_w");
        const auto& e_rb2 = req(lp + ".mlp.router_b");
        const auto& e_w13 = req(lp + ".mlp.experts.w13");
        const auto& e_w2  = req(lp + ".mlp.experts.w2");

        // All 4 QGRS parts share the same codec & seed!
        Codec qgrs_codec = static_cast<Codec>(e_wq.codec);
        uint32_t qgrs_seed = e_wq.hadamard_seed;

        for (int r = 0; r < tp_size_; ++r) {
            auto& rk = ranks_[r];
            auto& lw = rk.layers[l];
            lw.is_global = is_glob;
            const int lq = rk.local_q_heads;
            const int lkv = rk.local_kv_heads;
            const int q0 = r * lq;
            const int kv0 = r * lkv;

            if (e_arq) lw.d_attn_res_q = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(*e_arq)), e_arq->data_bytes / 4, rk.device_id, rk.vram_bytes);
            lw.d_mlp_res_q = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_mrq)), e_mrq.data_bytes / 4, rk.device_id, rk.vram_bytes);
            lw.d_qkv_norms = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_qkn)), e_qkn.data_bytes / 4, rk.device_id, rk.vram_bytes);
            lw.d_mlp_norm = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_mn)), e_mn.data_bytes / 4, rk.device_id, rk.vram_bytes);

            // Stitch sliced wq, wg, wr, ws into a single local QGRS DeviceMatrix!
            auto sq = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_wq)), qgrs_codec, cfg_.q_dim(), H, q0 * 128, lq * 128);
            auto sg = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_wg)), qgrs_codec, cfg_.q_dim(), H, q0 * 128, lq * 128);
            auto sr = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_wr)), qgrs_codec, cfg_.rel_dim(), H, q0 * 16, lq * 16);
            auto ss = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_ws)), qgrs_codec, cfg_.num_attention_heads, H, q0, lq);

            int qgrs_rows = lq * (128 + 128 + 16 + 1);
            size_t q_hdr = row_scales_padded_bytes(qgrs_rows, qgrs_codec);
            size_t bpr = static_cast<size_t>(H) / ROQ_BLOCK_ELEMS;
            size_t rb_bytes = (qgrs_codec == Codec::BF16) ? static_cast<size_t>(H) * 2 : bpr * block_bytes_for_codec(qgrs_codec);
            std::vector<uint8_t> qgrs_buf(q_hdr + static_cast<size_t>(qgrs_rows) * rb_bytes, 0);

            int counts[4] = {lq * 128, lq * 128, lq * 16, lq};
            const std::vector<uint8_t>* parts[4] = {&sq, &sg, &sr, &ss};
            int row_off = 0;
            for (int p = 0; p < 4; ++p) {
                size_t phdr = row_scales_padded_bytes(counts[p], qgrs_codec);
                if (q_hdr > 0 && phdr > 0) {
                    std::memcpy(qgrs_buf.data() + static_cast<size_t>(row_off) * sizeof(float),
                                parts[p]->data(), static_cast<size_t>(counts[p]) * sizeof(float));
                }
                std::memcpy(qgrs_buf.data() + q_hdr + static_cast<size_t>(row_off) * rb_bytes,
                            parts[p]->data() + phdr, static_cast<size_t>(counts[p]) * rb_bytes);
                row_off += counts[p];
            }
            lw.qgrs = upload_raw_matrix(qgrs_buf.data(), qgrs_buf.size(), qgrs_rows, H, qgrs_codec, qgrs_seed, rk.device_id, rk.vram_bytes);

            auto sk = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_wk)), static_cast<Codec>(e_wk.codec), cfg_.kv_dim(), H, kv0 * 128, lkv * 128);
            auto sv = slice_matrix_rows(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_wv)), static_cast<Codec>(e_wv.codec), cfg_.kv_dim(), H, kv0 * 128, lkv * 128);
            auto so = slice_matrix_cols(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_wo)), static_cast<Codec>(e_wo.codec), H, cfg_.q_dim(), q0 * 128, lq * 128);

            lw.wk = upload_raw_matrix(sk.data(), sk.size(), lkv * 128, H, static_cast<Codec>(e_wk.codec), e_wk.hadamard_seed, rk.device_id, rk.vram_bytes, (e_wk.flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e_wk.hadamard_seed) : 0u);
            lw.wv = upload_raw_matrix(sv.data(), sv.size(), lkv * 128, H, static_cast<Codec>(e_wv.codec), e_wv.hadamard_seed, rk.device_id, rk.vram_bytes, (e_wv.flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e_wv.hadamard_seed) : 0u);
            lw.wo = upload_raw_matrix(so.data(), so.size(), H, lq * 128, static_cast<Codec>(e_wo.codec), e_wo.hadamard_seed, rk.device_id, rk.vram_bytes, (e_wo.flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e_wo.hadamard_seed) : 0u);

            lw.d_k_sconv = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_ksc)) + static_cast<size_t>(kv0 * 128) * 4, lkv * 128 * 4, rk.device_id, rk.vram_bytes);
            lw.d_v_sconv = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_vsc)) + static_cast<size_t>(kv0 * 128) * 4, lkv * 128 * 4, rk.device_id, rk.vram_bytes);
            lw.d_attn_sconv = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_asc)), e_asc.data_bytes / 4, rk.device_id, rk.vram_bytes);
            lw.d_mlp_sconv = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_msc)), e_msc.data_bytes / 4, rk.device_id, rk.vram_bytes);
            if (is_glob) {
                lw.d_k_conv_proj = upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(*e_kcp)) + static_cast<size_t>(kv0 * 4) * H, lkv * 4 * H, rk.device_id, rk.vram_bytes);
                lw.d_v_conv_proj = upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(*e_vcp)) + static_cast<size_t>(kv0 * 4) * H, lkv * 4 * H, rk.device_id, rk.vram_bytes);
            }

            lw.d_q_clip = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_qc)) + q0 * 128, lq * 128, rk.device_id, rk.vram_bytes);
            lw.d_rel_clip = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_rc)) + q0 * 16, lq * 16, rk.device_id, rk.vram_bytes);
            lw.d_rel_bias = reinterpret_cast<__half*>(upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(e_rb)), e_rb.data_bytes / 2, rk.device_id, rk.vram_bytes));

            lw.d_router_w_bf16 = upload_u16_vec(reinterpret_cast<const uint16_t*>(reader.tensor_ptr(e_rw)), e_rw.data_bytes / 2, rk.device_id, rk.vram_bytes);
            lw.d_router_bias = upload_f32_vec(reinterpret_cast<const float*>(reader.tensor_ptr(e_rb2)), e_rb2.data_bytes / 4, rk.device_id, rk.vram_bytes);

            auto s13 = slice_experts(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_w13)), static_cast<Codec>(e_w13.codec), E, 2 * I, H, rk.expert_start, rk.local_experts);
            auto s2  = slice_experts(reinterpret_cast<const uint8_t*>(reader.tensor_ptr(e_w2)),  static_cast<Codec>(e_w2.codec),  E, H, I,     rk.expert_start, rk.local_experts);
            lw.w13_experts = upload_raw_matrix(s13.data(), s13.size(), rk.local_experts * 2 * I, H, static_cast<Codec>(e_w13.codec), e_w13.hadamard_seed, rk.device_id, rk.vram_bytes);
            lw.w2_experts  = upload_raw_matrix(s2.data(),  s2.size(),  rk.local_experts * H,     I, static_cast<Codec>(e_w2.codec),  e_w2.hadamard_seed,  rk.device_id, rk.vram_bytes);
        }
    }

    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, ranks_[r].device_id);
        std::printf("[Inkling2] Rank %d loaded (%.2f GB VRAM)\n", r, ranks_[r].vram_bytes / 1e9);
    }
    loaded_ = true;
}

} // namespace roq
