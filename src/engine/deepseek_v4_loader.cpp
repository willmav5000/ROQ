// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/deepseek_v4_runtime.h"
#include "roq/engine_common.h"
#include "roq/fast_io.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace roq {

namespace {

inline float host_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 5.877471754111438e-39f;
    if (u == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val;
    if (exp == 0) {
        val = static_cast<float>(mant) * 0.001953125f;
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        uint32_t f_bits = ((exp + 120u) << 23) | (mant << 20);
        std::memcpy(&val, &f_bits, 4);
    }
    return sign ? -val : val;
}

inline float host_fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

// Deterministic prime checker (matches sympy.isprime for 16M-range integers)
bool is_prime_i64(int64_t n) {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if ((n & 1) == 0 || n % 3 == 0) return false;
    for (int64_t i = 5; i * i <= n; i += 6) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
    }
    return true;
}

int64_t find_next_prime_i64(int64_t start, std::unordered_set<int64_t>& seen) {
    int64_t c = start + 1;
    while (!is_prime_i64(c) || seen.count(c)) ++c;
    seen.insert(c);
    return c;
}

float* upload_f32(const float* src, size_t n, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* d = nullptr;
    size_t bytes = n * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&d, bytes));
    ROQ_HIP_CHECK(hipMemcpy(d, src, bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return d;
}

Dsv4MatrixGPU upload_st_linear(const SafeTensorsDir& st, const std::string& w_name,
                               int row_start, int row_count, int col_start, int col_count,
                               int dev, size_t& vram, bool force_fp32 = false) {
    Dsv4MatrixGPU out;
    out.dev_id = dev;
    const auto& wi = st.info(w_name);
    int full_rows = static_cast<int>(wi.shape[0]);
    int full_cols = static_cast<int>(wi.shape[1]);
    if (row_count <= 0) row_count = full_rows;
    if (col_count <= 0) col_count = full_cols;

    out.mat.rows = row_count;
    out.mat.cols = col_count;
    ROQ_HIP_CHECK(hipSetDevice(dev));

    std::string s_name = w_name;
    auto pos = s_name.rfind(".weight");
    if (pos != std::string::npos) s_name.replace(pos, 7, ".scale");

    if (wi.dtype == "F8_E4M3" && st.has_tensor(s_name)) {
        // Native block-32x32 FP8 (E4M3 + UE8M0)
        const uint8_t* w_src = static_cast<const uint8_t*>(st.data_ptr(w_name));
        const uint8_t* s_src = static_cast<const uint8_t*>(st.data_ptr(s_name));
        const auto& si = st.info(s_name);
        int s_full_cols = static_cast<int>(si.shape[1]);

        size_t w_bytes = static_cast<size_t>(row_count) * col_count;
        int s_r0 = row_start / 32;
        int s_rn = (row_count + 31) / 32;
        int s_c0 = col_start / 32;
        int s_cn = (col_count + 31) / 32;
        size_t s_bytes = static_cast<size_t>(s_rn) * s_cn;

        std::vector<uint8_t> w_buf(w_bytes);
        if (col_start == 0 && col_count == full_cols) {
            std::memcpy(w_buf.data(), w_src + static_cast<size_t>(row_start) * full_cols, w_bytes);
        } else {
            for (int r = 0; r < row_count; ++r) {
                std::memcpy(w_buf.data() + static_cast<size_t>(r) * col_count,
                            w_src + static_cast<size_t>(row_start + r) * full_cols + col_start,
                            col_count);
            }
        }
        std::vector<uint8_t> s_buf(s_bytes);
        for (int r = 0; r < s_rn; ++r) {
            std::memcpy(s_buf.data() + static_cast<size_t>(r) * s_cn,
                        s_src + static_cast<size_t>(s_r0 + r) * s_full_cols + s_c0,
                        s_cn);
        }

        out.mat.codec = Codec::ROQ_FP8M; // sentinel; d_fp8_scale != nullptr distinguishes native block-32x32 FP8
        out.mat.bytes = w_bytes;
        ROQ_HIP_CHECK(hipMalloc(&out.mat.d_ptr, w_bytes));
        ROQ_HIP_CHECK(hipMemcpy(out.mat.d_ptr, w_buf.data(), w_bytes, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&out.d_fp8_scale, s_bytes));
        ROQ_HIP_CHECK(hipMemcpy(out.d_fp8_scale, s_buf.data(), s_bytes, hipMemcpyHostToDevice));
        vram += w_bytes + s_bytes;
        return out;
    }

    if (force_fp32 || wi.dtype == "F32") {
        auto full = st.read_as_fp32(w_name);
        std::vector<float> buf(static_cast<size_t>(row_count) * col_count);
        for (int r = 0; r < row_count; ++r) {
            std::memcpy(buf.data() + static_cast<size_t>(r) * col_count,
                        full.data() + static_cast<size_t>(row_start + r) * full_cols + col_start,
                        static_cast<size_t>(col_count) * 4);
        }
        out.mat.codec = Codec::FP32;
        out.mat.bytes = buf.size() * 4;
        ROQ_HIP_CHECK(hipMalloc(&out.mat.d_ptr, out.mat.bytes));
        ROQ_HIP_CHECK(hipMemcpy(out.mat.d_ptr, buf.data(), out.mat.bytes, hipMemcpyHostToDevice));
        vram += out.mat.bytes;
        return out;
    }

    // BF16
    auto full = st.read_as_bf16(w_name);
    std::vector<uint16_t> buf(static_cast<size_t>(row_count) * col_count);
    for (int r = 0; r < row_count; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * col_count,
                    full.data() + static_cast<size_t>(row_start + r) * full_cols + col_start,
                    static_cast<size_t>(col_count) * 2);
    }
    out.mat.codec = Codec::BF16;
    out.mat.bytes = buf.size() * 2;
    ROQ_HIP_CHECK(hipMalloc(&out.mat.d_ptr, out.mat.bytes));
    ROQ_HIP_CHECK(hipMemcpy(out.mat.d_ptr, buf.data(), out.mat.bytes, hipMemcpyHostToDevice));
    vram += out.mat.bytes;
    return out;
}

Dsv4MatrixGPU upload_roq_linear(const RoqReader& rr, const std::string& name,
                                int row_start, int row_count, int col_start, int col_count,
                                int dev, size_t& vram) {
    Dsv4MatrixGPU out;
    out.dev_id = dev;
    const TensorEntry* te = rr.find_tensor(name);
    if (!te) throw std::runtime_error("Missing tensor in DeepSeek-V4 .roq: " + name);
    Codec codec = static_cast<Codec>(te->codec);
    int full_rows = static_cast<int>(te->shape[0]);
    int full_cols = static_cast<int>(te->shape[1]);
    if (row_count <= 0) row_count = full_rows;
    if (col_count <= 0) col_count = full_cols;

    const void* raw = rr.tensor_ptr(*te);
    std::vector<uint8_t> sliced;
    const void* upload_ptr = raw;
    size_t upload_bytes = te->data_bytes;

    if (row_start != 0 || row_count != full_rows) {
        sliced = slice_roq_rows(raw, full_rows, full_cols, codec, row_start, row_count);
        upload_ptr = sliced.data();
        upload_bytes = sliced.size();
    } else if (col_start != 0 || col_count != full_cols) {
        sliced = slice_roq_cols(raw, full_rows, full_cols, codec, col_start, col_count);
        upload_ptr = sliced.data();
        upload_bytes = sliced.size();
    }

    out.mat.rows = row_count;
    out.mat.cols = col_count;
    out.mat.codec = codec;
    out.mat.hadamard_seed = te->hadamard_seed;
    out.mat.out_fwht_seed = ((te->flags & TENSOR_FLAG_FWHT_OUT) && is_ft_codec(codec))
                                ? ft_out_seed(te->hadamard_seed) : 0u;
    out.mat.bytes = upload_bytes;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    ROQ_HIP_CHECK(hipMalloc(&out.mat.d_ptr, upload_bytes));
    ROQ_HIP_CHECK(hipMemcpy(out.mat.d_ptr, upload_ptr, upload_bytes, hipMemcpyHostToDevice));
    vram += upload_bytes;
    return out;
}

float* upload_roq_f32(const RoqReader& rr, const std::string& name, int start, int count, int dev, size_t& vram) {
    const TensorEntry* te = rr.find_tensor(name);
    if (!te) throw std::runtime_error("Missing FP32/BF16 vector in DeepSeek-V4 .roq: " + name);
    Codec c = static_cast<Codec>(te->codec);
    int64_t total = 1;
    for (uint32_t i = 0; i < te->ndims; ++i) total *= static_cast<int64_t>(te->shape[i]);
    if (count <= 0) count = static_cast<int>(total);
    std::vector<float> buf(count);
    if (c == Codec::FP32) {
        const float* p = static_cast<const float*>(rr.tensor_ptr(*te));
        std::memcpy(buf.data(), p + start, static_cast<size_t>(count) * 4);
    } else if (c == Codec::BF16) {
        const uint16_t* p = static_cast<const uint16_t*>(rr.tensor_ptr(*te));
        for (int i = 0; i < count; ++i) {
            uint32_t u = static_cast<uint32_t>(p[start + i]) << 16;
            std::memcpy(&buf[i], &u, 4);
        }
    } else {
        throw std::runtime_error("Unexpected codec for vector " + name);
    }
    return upload_f32(buf.data(), count, dev, vram);
}

// Compute exact byte offset and size of a single expert inside a [E, rows, cols] ROQ-FT tensor
inline size_t ft_expert_bytes(Codec codec, int rows, int cols) {
    return matrix_payload_bytes(rows, cols, codec);
}

} // namespace

// ============================================================================
// Engram Host Lookup (Zero VRAM, O(1) mmap read: 24 rows/token!)
// ============================================================================

void Dsv4EngramHostTable::lookup_rows(const int64_t* hash_ids, int T, float* out_fp32) const {
    const int n_cols = 24;
    const int D = head_dim; // 256
    const int n_groups = D / 32; // 8

    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < n_cols; ++c) {
            int64_t row = hash_ids[static_cast<int64_t>(t) * n_cols + c];
            float* dst = out_fp32 + (static_cast<int64_t>(t) * n_cols + c) * D;
            if (row < 0 || row >= num_embeddings || !h_weight) {
                std::memset(dst, 0, static_cast<size_t>(D) * sizeof(float));
                continue;
            }
            if (is_fp4) {
                // Row-interleaved: 128B packed FP4 (E2M1x2) + 8B UE8M0 scales = 136B/row!
                const size_t row_bytes = static_cast<size_t>(D / 2) + n_groups;
                const uint8_t* p = h_weight + static_cast<size_t>(row) * row_bytes;
                const uint8_t* s = p + (D / 2);
                for (int g = 0; g < n_groups; ++g) {
                    float sc = host_ue8m0_to_f32(s[g]);
                    const uint8_t* gp = p + g * 16;
                    float* gd = dst + g * 32;
                    for (int i = 0; i < 16; ++i) {
                        uint8_t b = gp[i];
                        gd[2 * i]     = host_fp4_e2m1_to_f32(b & 0xFu) * sc;
                        gd[2 * i + 1] = host_fp4_e2m1_to_f32(b >> 4)   * sc;
                    }
                }
            } else {
                // Native FP8 (E4M3) + UE8M0 (per-32)
                const uint8_t* p;
                const uint8_t* s;
                if (interleaved_rows) {
                    const size_t row_bytes = static_cast<size_t>(D) + n_groups;
                    p = h_weight + static_cast<size_t>(row) * row_bytes;
                    s = p + D;
                } else {
                    p = h_weight + static_cast<size_t>(row) * D;
                    s = h_scale  + static_cast<size_t>(row) * n_groups;
                }
                for (int g = 0; g < n_groups; ++g) {
                    float sc = host_ue8m0_to_f32(s[g]);
                    const uint8_t* gp = p + g * 32;
                    float* gd = dst + g * 32;
                    for (int i = 0; i < 32; ++i) {
                        gd[i] = host_fp8_e4m3_to_f32(gp[i]) * sc;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Scratch Allocation & Cleanup
// ============================================================================

void Dsv4ScratchGPU::allocate(const DeepSeekV4Config& cfg, int tp, int max_tok, bool need_fp4_staging, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    max_tokens = max_tok;
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int local_h = cfg.num_attention_heads / tp;
    const int local_groups = cfg.o_groups / tp;
    const int local_ix_h = cfg.index_n_heads / tp;
    const int I = cfg.moe_intermediate_size;
    const int K = cfg.num_experts_per_tok;

    auto alloc = [](auto*& ptr, size_t count) {
        ROQ_HIP_CHECK(hipMalloc(&ptr, count * sizeof(*ptr)));
    };
    alloc(d_tokens, max_tok);
    alloc(d_hc_streams, static_cast<size_t>(max_tok) * hc * H);
    alloc(d_hc_res,     static_cast<size_t>(max_tok) * hc * H);
    alloc(d_hc_pre,     static_cast<size_t>(max_tok) * hc);
    alloc(d_hc_post,    static_cast<size_t>(max_tok) * hc);
    alloc(d_hc_comb,    static_cast<size_t>(max_tok) * hc * hc);
    alloc(d_hc_next_pre,static_cast<size_t>(max_tok) * hc);
    alloc(d_x_sub,      static_cast<size_t>(max_tok) * H);
    alloc(d_sub_out,    static_cast<size_t>(max_tok) * H);

    int eng_in = cfg.engram_n_hash_cols() * cfg.engram_head_dim; // 6144
    alloc(d_pos, 1);
    alloc(d_engram_in,  static_cast<size_t>(max_tok) * eng_in);
    alloc(d_engram_slots[0], eng_in);
    alloc(d_engram_slots[1], eng_in);
    alloc(d_engram_kv,  static_cast<size_t>(max_tok) * (hc + 1) * H);
    const size_t n_eng_slots = std::max<size_t>(2, cfg.engram_layer_ids.size());
    ROQ_HIP_CHECK(hipHostMalloc(&h_engram_pin, n_eng_slots * static_cast<size_t>(max_tok) * eng_in * sizeof(float), 0));

    alloc(d_qr,          static_cast<size_t>(max_tok) * cfg.q_lora_rank);
    alloc(d_q,           static_cast<size_t>(max_tok) * local_h * cfg.head_dim);
    alloc(d_kv,          static_cast<size_t>(max_tok) * cfg.head_dim);
    alloc(d_chunk_fp8,   static_cast<size_t>(max_tok) * cfg.head_dim);
    alloc(d_chunk_scale, static_cast<size_t>(max_tok) * (cfg.head_dim / 32));
    alloc(d_comp_kv_raw, static_cast<size_t>(max_tok) * cfg.head_dim);
    alloc(d_comp_sc_raw, static_cast<size_t>(max_tok) * cfg.head_dim);
    alloc(d_comp_latent, static_cast<size_t>(max_tok) * cfg.head_dim);
    alloc(d_ix_q,        static_cast<size_t>(max_tok) * local_ix_h * cfg.index_head_dim);
    alloc(d_ix_k,        static_cast<size_t>(max_tok) * cfg.index_head_dim);
    alloc(d_ix_w,        static_cast<size_t>(max_tok) * local_ix_h);
    alloc(d_topk_idxs,   static_cast<size_t>(max_tok) * cfg.index_topk);
    alloc(d_attn_out,    static_cast<size_t>(max_tok) * local_h * cfg.head_dim);
    alloc(d_csa2_split,  static_cast<size_t>(local_h) * 10 * 514);
    alloc(d_wo_a_out,    static_cast<size_t>(max_tok) * local_groups * cfg.o_lora_rank);

    alloc(d_router_sc,   static_cast<size_t>(max_tok) * cfg.n_routed_experts);
    alloc(d_router_ids,  static_cast<size_t>(max_tok) * K);
    alloc(d_router_w,    static_cast<size_t>(max_tok) * K);
    alloc(d_moe_mid,     static_cast<size_t>(max_tok) * K * I);
    alloc(d_shared_g,    static_cast<size_t>(max_tok) * I);
    alloc(d_shared_u,    static_cast<size_t>(max_tok) * I);
    alloc(d_shared_act,  static_cast<size_t>(max_tok) * I);

    alloc(d_st_remap_ids, static_cast<size_t>(max_tok) * K);

    if (need_fp4_staging) {
        size_t w13_e = static_cast<size_t>(I) * (H / 2);
        size_t s13_e = static_cast<size_t>(I) * (H / 32);
        size_t w2_e  = static_cast<size_t>(H) * (I / 2);
        size_t s2_e  = static_cast<size_t>(H) * (I / 32);
        alloc(d_st_w1,   kMaxStageExperts * w13_e);
        alloc(d_st_w1_s, kMaxStageExperts * s13_e);
        alloc(d_st_w3,   kMaxStageExperts * w13_e);
        alloc(d_st_w3_s, kMaxStageExperts * s13_e);
        alloc(d_st_w2,   kMaxStageExperts * w2_e);
        alloc(d_st_w2_s, kMaxStageExperts * s2_e);
        alloc(d_st_w1_ptrs,   kMaxStageExperts);
        alloc(d_st_w1_s_ptrs, kMaxStageExperts);
        alloc(d_st_w3_ptrs,   kMaxStageExperts);
        alloc(d_st_w3_s_ptrs, kMaxStageExperts);
        alloc(d_st_w2_ptrs,   kMaxStageExperts);
        alloc(d_st_w2_s_ptrs, kMaxStageExperts);

        std::vector<const uint8_t*> p1(kMaxStageExperts), p1s(kMaxStageExperts),
                                    p3(kMaxStageExperts), p3s(kMaxStageExperts),
                                    p2(kMaxStageExperts), p2s(kMaxStageExperts);
        for (int s = 0; s < kMaxStageExperts; ++s) {
            p1[s]  = d_st_w1   + s * w13_e;
            p1s[s] = d_st_w1_s + s * s13_e;
            p3[s]  = d_st_w3   + s * w13_e;
            p3s[s] = d_st_w3_s + s * s13_e;
            p2[s]  = d_st_w2   + s * w2_e;
            p2s[s] = d_st_w2_s + s * s2_e;
        }
        ROQ_HIP_CHECK(hipMemcpy(d_st_w1_ptrs,   p1.data(),  kMaxStageExperts * sizeof(void*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_st_w1_s_ptrs, p1s.data(), kMaxStageExperts * sizeof(void*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_st_w3_ptrs,   p3.data(),  kMaxStageExperts * sizeof(void*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_st_w3_s_ptrs, p3s.data(), kMaxStageExperts * sizeof(void*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_st_w2_ptrs,   p2.data(),  kMaxStageExperts * sizeof(void*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_st_w2_s_ptrs, p2s.data(), kMaxStageExperts * sizeof(void*), hipMemcpyHostToDevice));
    }

    logits_rows_max = std::min(max_tok, 256);
    int v_local = ((cfg.vocab_size / tp) + 127) & ~127;
    alloc(d_logits,      static_cast<size_t>(logits_rows_max) * v_local);
    alloc(d_lm_blk_vals, 16 * 2048);
    alloc(d_lm_blk_idx,  16 * 2048);
    alloc(d_argmax_val,  64);
    alloc(d_argmax_idx,  64);
    topk_sc.allocate(dev);
}

void Dsv4ScratchGPU::ensure_ix_buffers(int rows, int compress_len, int dev) {
    if (rows <= ix_scores_rows && compress_len <= ix_scores_cap) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (d_ix_scores)   { (void)hipFree(d_ix_scores);   d_ix_scores = nullptr; }
    if (d_cand_mask)   { (void)hipFree(d_cand_mask);   d_cand_mask = nullptr; }
    if (d_cand_blk_sc) { (void)hipFree(d_cand_blk_sc); d_cand_blk_sc = nullptr; }
    ix_scores_rows = std::max(rows, ix_scores_rows);
    ix_scores_cap  = std::max(compress_len, std::max(16384, ix_scores_cap * 2));
    ROQ_HIP_CHECK(hipMalloc(&d_ix_scores, static_cast<size_t>(ix_scores_rows) * ix_scores_cap * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_cand_mask, static_cast<size_t>(ix_scores_rows) * ix_scores_cap));
    size_t blk_cap = static_cast<size_t>(ix_scores_rows) * static_cast<size_t>((ix_scores_cap + 7) / 8);
    ROQ_HIP_CHECK(hipMalloc(&d_cand_blk_sc, std::max<size_t>(blk_cap, 4096) * sizeof(float)));
}

void Dsv4ScratchGPU::ensure_roq_stage(size_t w13_bytes, size_t w2_bytes, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (w13_bytes > st_roq_w13_cap) {
        if (d_st_roq_w13) (void)hipFree(d_st_roq_w13);
        ROQ_HIP_CHECK(hipMalloc(&d_st_roq_w13, w13_bytes));
        st_roq_w13_cap = w13_bytes;
    }
    if (w2_bytes > st_roq_w2_cap) {
        if (d_st_roq_w2) (void)hipFree(d_st_roq_w2);
        ROQ_HIP_CHECK(hipMalloc(&d_st_roq_w2, w2_bytes));
        st_roq_w2_cap = w2_bytes;
    }
}

void Dsv4ScratchGPU::ensure_host_pin(size_t bytes, int dev) {
    if (bytes <= h_st_pin_cap && h_st_pin) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (h_st_pin) { (void)hipHostFree(h_st_pin); h_st_pin = nullptr; }
    size_t alloc_b = std::max<size_t>(bytes, 32ull * 1024 * 1024);
    ROQ_HIP_CHECK(hipHostMalloc(&h_st_pin, alloc_b, hipHostMallocDefault));
    h_st_pin_cap = alloc_b;
}

void Dsv4ScratchGPU::free_all(int dev) {
    (void)hipSetDevice(dev);
    auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    ff(d_tokens); ff(d_pos); ff(d_hc_streams); ff(d_hc_res); ff(d_hc_pre); ff(d_hc_post);
    ff(d_hc_comb); ff(d_hc_next_pre); ff(d_x_sub); ff(d_sub_out);
    ff(d_engram_in); ff(d_engram_slots[0]); ff(d_engram_slots[1]); ff(d_engram_kv);
    if (h_engram_pin) { (void)hipHostFree(h_engram_pin); h_engram_pin = nullptr; }
    if (h_st_pin)     { (void)hipHostFree(h_st_pin);     h_st_pin = nullptr; }
    h_st_pin_cap = 0;
    ff(d_qr); ff(d_q); ff(d_kv); ff(d_chunk_fp8); ff(d_chunk_scale);
    ff(d_comp_kv_raw); ff(d_comp_sc_raw); ff(d_comp_latent);
    ff(d_ix_q); ff(d_ix_k); ff(d_ix_w); ff(d_ix_scores); ff(d_cand_mask); ff(d_cand_blk_sc);
    ff(d_topk_idxs); ff(d_attn_out); ff(d_csa2_split); ff(d_wo_a_out);
    ff(d_router_sc); ff(d_router_ids); ff(d_router_w); ff(d_moe_mid);
    ff(d_shared_g); ff(d_shared_u); ff(d_shared_act);
    ff(d_st_w1); ff(d_st_w1_s); ff(d_st_w3); ff(d_st_w3_s); ff(d_st_w2); ff(d_st_w2_s);
    ff(d_st_w1_ptrs); ff(d_st_w1_s_ptrs); ff(d_st_w3_ptrs); ff(d_st_w3_s_ptrs); ff(d_st_w2_ptrs); ff(d_st_w2_s_ptrs);
    ff(d_st_remap_ids); ff(d_st_roq_w13); ff(d_st_roq_w2);
    ff(d_logits); ff(d_lm_blk_vals); ff(d_lm_blk_idx); ff(d_argmax_val); ff(d_argmax_idx);
    topk_sc.free_all(dev);
    ix_scores_rows = ix_scores_cap = 0;
    st_roq_w13_cap = st_roq_w2_cap = 0;
}

void Dsv4RankState::free_all() {
    (void)hipSetDevice(device_id);
    auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    ff(d_rope_cos_base); ff(d_rope_sin_base); ff(d_rope_cos_comp); ff(d_rope_sin_comp);
    tok_emb.free_on(device_id);
    ff(d_final_norm);
    lm_head.free_on(device_id);
    for (auto& lw : layers) {
        ff(lw.d_hc_attn_fn); ff(lw.d_hc_attn_base); ff(lw.d_hc_attn_scale);
        ff(lw.d_hc_ffn_fn);  ff(lw.d_hc_ffn_base);  ff(lw.d_hc_ffn_scale);
        lw.engram.wkv.free_on(device_id); ff(lw.engram.d_q_weight); ff(lw.engram.d_k_weight);
        ff(lw.d_attn_norm); ff(lw.d_attn_sink);
        lw.wq_a.free_on(device_id); ff(lw.d_q_norm); lw.wq_b.free_on(device_id);
        lw.wkv.free_on(device_id);  ff(lw.d_kv_norm);
        lw.wo_a.free_on(device_id); lw.wo_b.free_on(device_id);
        ff(lw.d_comp_norm); lw.comp_wkv.free_on(device_id); lw.comp_wgate.free_on(device_id);
        lw.ix_wq_b.free_on(device_id); lw.ix_weights_proj.free_on(device_id);
        lw.ix_wk.free_on(device_id); ff(lw.d_ix_k_norm);
        ff(lw.d_ffn_norm); lw.router_gate.free_on(device_id); ff(lw.d_router_bias);
        lw.shared_w1.free_on(device_id); lw.shared_w3.free_on(device_id); lw.shared_w2.free_on(device_id);
        if (!lw.experts_from_pool) {
            lw.experts_w13.free_on(device_id);
            lw.experts_w2.free_on(device_id);
        } else {
            lw.experts_w13.d_ptr = nullptr;
            lw.experts_w2.d_ptr  = nullptr;
        }
    }
    layers.clear();
    if (d_gtt_pool) { (void)hipHostFree(d_gtt_pool); d_gtt_pool = nullptr; }
    scratch.free_all(device_id);
    if (comm_stream) { (void)hipStreamDestroy(comm_stream); comm_stream = nullptr; }
    for (hipEvent_t ev : ovl_events) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ovl_events.clear();
    if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
    vram_bytes = gtt_bytes = 0;
}

// ============================================================================
// Sequence State (Dynamic 16K -> 1,048,576 CSA2 FP4+FP8 KV Cache: <0.9 GB at 1M!)
// ============================================================================

void DeepSeekV4SequenceState::allocate(const DeepSeekV4Config& cfg, int tp, int max_ctx_tokens, KVCodec kvc) {
    tp_size = tp;
    num_layers = cfg.num_hidden_layers;
    max_ctx = std::min(max_ctx_tokens, cfg.max_position_embeddings);
    kv_capacity = std::min(max_ctx, 16384);
    kv_codec = kvc;
    cur_pos = 0;
    head_dim = cfg.head_dim;
    index_head_dim = cfg.index_head_dim;
    sliding_window = cfg.sliding_window;
    compress_ratios_per_source.clear();
    for (int lid : cfg.kv_source_layer_ids) compress_ratios_per_source.push_back(cfg.compress_ratio(lid));

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ranks[r].win_kv.resize(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            auto& wc = ranks[r].win_kv[l];
            wc.window_size = sliding_window;
            wc.head_dim = head_dim;
            ROQ_HIP_CHECK(hipMalloc(&wc.d_fp8,   static_cast<size_t>(sliding_window) * head_dim));
            ROQ_HIP_CHECK(hipMalloc(&wc.d_scale, static_cast<size_t>(sliding_window) * (head_dim / 32)));
        }
        size_t ns = compress_ratios_per_source.size();
        ranks[r].comp_kv.resize(ns);
        ranks[r].ix_k.resize(ns);
        for (size_t s = 0; s < ns; ++s) {
            int ratio = std::max(1, compress_ratios_per_source[s]);
            int cap_s = std::max(1, (kv_capacity + ratio - 1) / ratio);
            auto& cc = ranks[r].comp_kv[s];
            cc.capacity = cap_s;
            cc.head_dim = head_dim;
            cc.compress_ratio = ratio;
            ROQ_HIP_CHECK(hipMalloc(&cc.d_fp4,   static_cast<size_t>(cap_s) * (head_dim / 2)));
            ROQ_HIP_CHECK(hipMalloc(&cc.d_scale, static_cast<size_t>(cap_s) * (head_dim / 16)));
            if (ratio > 1) {
                ROQ_HIP_CHECK(hipMalloc(&cc.d_kv_state,    static_cast<size_t>(ratio) * head_dim * sizeof(float)));
                ROQ_HIP_CHECK(hipMalloc(&cc.d_score_state, static_cast<size_t>(ratio) * head_dim * sizeof(float)));
            }
            auto& ik = ranks[r].ix_k[s];
            ik.capacity = cap_s;
            ik.head_dim = index_head_dim;
            ROQ_HIP_CHECK(hipMalloc(&ik.d_fp4,   static_cast<size_t>(cap_s) * (index_head_dim / 2)));
            ROQ_HIP_CHECK(hipMalloc(&ik.d_scale, static_cast<size_t>(cap_s) * (index_head_dim / 32)));
        }
    }
    reset_state();
}

void DeepSeekV4SequenceState::reset_state() {
    cur_pos = 0;
    engram_tok_history.clear();
    for (int r = 0; r < tp_size; ++r) {
        (void)hipSetDevice(r);
        for (auto& wc : ranks[r].win_kv) {
            if (wc.d_fp8)   (void)hipMemset(wc.d_fp8, 0, static_cast<size_t>(wc.window_size) * wc.head_dim);
            if (wc.d_scale) (void)hipMemset(wc.d_scale, 0, static_cast<size_t>(wc.window_size) * (wc.head_dim / 32));
        }
        for (auto& cc : ranks[r].comp_kv) {
            if (cc.d_kv_state)    (void)hipMemset(cc.d_kv_state, 0, static_cast<size_t>(cc.compress_ratio) * cc.head_dim * 4);
            if (cc.d_score_state) (void)hipMemset(cc.d_score_state, 0, static_cast<size_t>(cc.compress_ratio) * cc.head_dim * 4);
        }
    }
}

bool DeepSeekV4SequenceState::ensure_capacity(int needed_tokens) {
    if (needed_tokens <= kv_capacity) return true;
    if (needed_tokens > max_ctx) return false;
    int new_cap = kv_capacity;
    while (new_cap < needed_tokens) new_cap = std::min(max_ctx, new_cap * 2);

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (size_t s = 0; s < ranks[r].comp_kv.size(); ++s) {
            int ratio = std::max(1, compress_ratios_per_source[s]);
            int old_s = ranks[r].comp_kv[s].capacity;
            int new_s = std::max(1, (new_cap + ratio - 1) / ratio);
            auto grow = [&](uint8_t*& ptr, size_t elem_bytes) {
                uint8_t* np = nullptr;
                ROQ_HIP_CHECK(hipMalloc(&np, static_cast<size_t>(new_s) * elem_bytes));
                if (ptr && old_s > 0) {
                    ROQ_HIP_CHECK(hipMemcpy(np, ptr, static_cast<size_t>(old_s) * elem_bytes, hipMemcpyDeviceToDevice));
                    (void)hipFree(ptr);
                }
                ptr = np;
            };
            grow(ranks[r].comp_kv[s].d_fp4,   head_dim / 2);
            grow(ranks[r].comp_kv[s].d_scale, head_dim / 16);
            ranks[r].comp_kv[s].capacity = new_s;
            grow(ranks[r].ix_k[s].d_fp4,   index_head_dim / 2);
            grow(ranks[r].ix_k[s].d_scale, index_head_dim / 32);
            ranks[r].ix_k[s].capacity = new_s;
        }
    }
    kv_capacity = new_cap;
    return true;
}

void DeepSeekV4SequenceState::debug_populate_to_pos(int pos) {
    ensure_capacity(pos + 64);
    cur_pos = pos;
    engram_tok_history.assign(pos, 2);
}

void DeepSeekV4SequenceState::free_all() {
    for (int r = 0; r < tp_size; ++r) {
        (void)hipSetDevice(r);
        for (auto& wc : ranks[r].win_kv) {
            if (wc.d_fp8)   (void)hipFree(wc.d_fp8);
            if (wc.d_scale) (void)hipFree(wc.d_scale);
        }
        for (auto& cc : ranks[r].comp_kv) {
            if (cc.d_fp4)         (void)hipFree(cc.d_fp4);
            if (cc.d_scale)       (void)hipFree(cc.d_scale);
            if (cc.d_kv_state)    (void)hipFree(cc.d_kv_state);
            if (cc.d_score_state) (void)hipFree(cc.d_score_state);
        }
        for (auto& ik : ranks[r].ix_k) {
            if (ik.d_fp4)   (void)hipFree(ik.d_fp4);
            if (ik.d_scale) (void)hipFree(ik.d_scale);
        }
        ranks[r].win_kv.clear();
        ranks[r].comp_kv.clear();
        ranks[r].ix_k.clear();
    }
}

// ============================================================================
// Engram Layout & Token Map Init
// ============================================================================

void DeepSeekV4Engine::init_engram_layout_and_map(const std::string& dir_or_roq, const RoqReader* roq_reader) {
    engram_token_map_.assign(cfg_.vocab_size, 0);
    for (int i = 0; i < cfg_.vocab_size; ++i) engram_token_map_[i] = i % std::max(1, cfg_.engram_compressed_vocab_size);

    bool loaded_map = false;
    if (roq_reader) {
        if (const TensorEntry* te = roq_reader->find_tensor("engram.token_map")) {
            size_t n = std::min<size_t>(cfg_.vocab_size, te->data_bytes / sizeof(int32_t));
            std::memcpy(engram_token_map_.data(), roq_reader->tensor_ptr(*te), n * sizeof(int32_t));
            loaded_map = true;
        }
    }
    if (!loaded_map) {
        fs::path p(dir_or_roq);
        fs::path cand = fs::is_directory(p) ? (p / "engram_token_map.bin") : (p.parent_path() / "engram_token_map.bin");
        if (fs::exists(cand)) {
            std::ifstream ifs(cand, std::ios::binary);
            ifs.read(reinterpret_cast<char*>(engram_token_map_.data()),
                     static_cast<std::streamsize>(cfg_.vocab_size * sizeof(int32_t)));
            if (ifs.good() || ifs.gcount() == static_cast<std::streamsize>(cfg_.vocab_size * sizeof(int32_t))) {
                loaded_map = true;
            }
        }
    }
    engram_compressed_pad_id_ = (cfg_.engram_pad_token_id >= 0 && cfg_.engram_pad_token_id < cfg_.vocab_size)
                                ? engram_token_map_[cfg_.engram_pad_token_id] : 2;
    if (!loaded_map) {
        fprintf(stderr, "[DeepSeekV4] Warning: engram_token_map.bin not found; using identity mod fallback\n");
    }

    // Build exact prime bucket layout & PCG64 multipliers (verified bit-exact against engram.py!)
    engram_tables_.clear();
    std::unordered_set<int64_t> seen_primes;
    // Verified numpy PCG64 multipliers for DeepSeek-V4.1 (vocab=99092, layers 1 & 14)
    static constexpr int64_t kMultL1[4]  = {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL};
    static constexpr int64_t kMultL14[4] = {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL};

    for (size_t ei = 0; ei < cfg_.engram_layer_ids.size(); ++ei) {
        Dsv4EngramHostTable tbl;
        tbl.layer_id = cfg_.engram_layer_ids[ei];
        tbl.num_embeddings = (ei < cfg_.engram_num_embeddings.size()) ? cfg_.engram_num_embeddings[ei] : 0;
        tbl.head_dim = cfg_.engram_head_dim;
        for (int k = 0; k < 4; ++k) {
            tbl.multipliers[k] = (tbl.layer_id == 1) ? kMultL1[k] : kMultL14[k];
        }
        int col = 0;
        int64_t running_off = 0;
        for (int ng = 0; ng < cfg_.engram_max_ngram_size - 1; ++ng) {
            int64_t cur = static_cast<int64_t>(cfg_.engram_vocab_size) - 1;
            for (int h = 0; h < cfg_.engram_n_heads; ++h) {
                cur = find_next_prime_i64(cur, seen_primes);
                tbl.primes[col] = cur;
                tbl.offsets[col] = running_off;
                running_off += cur;
                ++col;
            }
        }
        engram_tables_.push_back(tbl);
    }
}

void DeepSeekV4Engine::init_rope_tables(int r) {
    auto& rk = ranks_[r];
    rk.rope_max_len = max_ctx_;
    std::vector<float> cb, sb, cc, sc;
    build_dsv4_rope_tables(cfg_.qk_rope_head_dim, max_ctx_, 0,
                           cfg_.rope_theta, 1.0f, cfg_.beta_fast, cfg_.beta_slow, cb, sb);
    build_dsv4_rope_tables(cfg_.qk_rope_head_dim, max_ctx_, cfg_.original_max_position_embeddings,
                           cfg_.compress_rope_theta, cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow, cc, sc);
    rk.d_rope_cos_base = upload_f32(cb.data(), cb.size(), r, rk.vram_bytes);
    rk.d_rope_sin_base = upload_f32(sb.data(), sb.size(), r, rk.vram_bytes);
    rk.d_rope_cos_comp = upload_f32(cc.data(), cc.size(), r, rk.vram_bytes);
    rk.d_rope_sin_comp = upload_f32(sc.data(), sc.size(), r, rk.vram_bytes);
}

// ============================================================================
// Load Native Reference (SafeTensors: block-32x32 FP8 + 1x32 FP4 staged + Engram mmap)
// ============================================================================

void DeepSeekV4Engine::load_bf16_reference(const std::string& model_dir, int tp_size,
                                           int max_ctx, int max_prefill_chunk) {
    free_all();
    tp_size_ = std::max(1, std::min(tp_size, 2));
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    is_reference_mode_ = true;

    fs::path dir(model_dir);
    cfg_ = DeepSeekV4Config::from_config_json((dir / "config.json").string());
    kept_st_ref_ = std::make_unique<SafeTensorsDir>(model_dir);
    const auto& st = *kept_st_ref_;

    init_engram_layout_and_map(model_dir, nullptr);
    for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
        int lid = engram_tables_[ei].layer_id;
        std::string wp = "layers." + std::to_string(lid) + ".engram.embed.weight";
        std::string sp = "layers." + std::to_string(lid) + ".engram.embed.scale";
        if (st.has_tensor(wp) && st.has_tensor(sp)) {
            engram_tables_[ei].is_fp4 = false;
            engram_tables_[ei].interleaved_rows = false;
            engram_tables_[ei].h_weight = static_cast<const uint8_t*>(st.data_ptr(wp));
            engram_tables_[ei].h_scale  = static_cast<const uint8_t*>(st.data_ptr(sp));
        }
    }

    if (tp_size_ == 2) {
        comm_.init(1 << 20);
        rank_runner_.start();
    }

    const int H = cfg_.hidden_size;
    const int local_h = cfg_.num_attention_heads / tp_size_;
    const int local_groups = cfg_.o_groups / tp_size_;
    const int local_ix_h = cfg_.index_n_heads / tp_size_;
    const int local_experts = cfg_.n_routed_experts / tp_size_;

    fprintf(stderr, "[DeepSeekV4] Loading Native Reference from %s (TP=%d, max_ctx=%d)...\n",
            model_dir.c_str(), tp_size_, max_ctx_);

    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        rk.device_id = r;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rk.stream, hipStreamNonBlocking));
        if (tp_size_ == 2) {
            int least_p = 0, greatest_p = 0;
            ROQ_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_p, &greatest_p));
            ROQ_HIP_CHECK(hipStreamCreateWithPriority(&rk.comm_stream, hipStreamNonBlocking, greatest_p));
            rk.ovl_events.resize(static_cast<size_t>(cfg_.num_hidden_layers) * 2, nullptr);
            for (hipEvent_t& ev : rk.ovl_events) {
                ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
        }
        init_rope_tables(r);

        // Embeddings & Head (replicated embed, TP-col 128-row-aligned head)
        auto emb_mat = upload_st_linear(st, "embed.weight", 0, cfg_.vocab_size, 0, H, r, rk.vram_bytes);
        rk.tok_emb = emb_mat.mat;

        auto fn_vec = st.read_as_fp32("norm.weight");
        rk.d_final_norm = upload_f32(fn_vec.data(), fn_vec.size(), r, rk.vram_bytes);

        int v_part = (cfg_.vocab_size / tp_size_) & ~127;
        rk.vocab_start = r * v_part;
        rk.vocab_count = (r == tp_size_ - 1) ? (cfg_.vocab_size - rk.vocab_start) : v_part;
        auto head_mat = upload_st_linear(st, "head.weight", rk.vocab_start, rk.vocab_count, 0, H, r, rk.vram_bytes);
        rk.lm_head = head_mat.mat;

        rk.layers.resize(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& lw = rk.layers[l];
            std::string lp = "layers." + std::to_string(l) + ".";
            lw.layer_id = l;
            lw.compress_ratio = cfg_.compress_ratio(l);
            lw.is_kv_source = cfg_.is_kv_source(l);
            lw.is_index_source = cfg_.is_index_source(l);
            lw.is_candidate_source = (l == cfg_.candidate_source_layer_id);
            lw.uses_candidates = (cfg_.candidate_source_layer_id >= 0 && l > cfg_.candidate_source_layer_id);
            lw.kv_source_slot = cfg_.kv_source_slot(l);
            lw.active_kv_source_slot = cfg_.active_kv_source_slot(l);

            // mHC (FP32)
            auto up_v = [&](const std::string& nm) {
                auto v = st.read_as_fp32(nm);
                return upload_f32(v.data(), v.size(), r, rk.vram_bytes);
            };
            lw.d_hc_attn_fn    = up_v(lp + "hc_attn_fn");
            lw.d_hc_attn_base  = up_v(lp + "hc_attn_base");
            lw.d_hc_attn_scale = up_v(lp + "hc_attn_scale");
            lw.d_hc_ffn_fn     = up_v(lp + "hc_ffn_fn");
            lw.d_hc_ffn_base   = up_v(lp + "hc_ffn_base");
            lw.d_hc_ffn_scale  = up_v(lp + "hc_ffn_scale");

            // Engram projection (layers 1 & 14)
            int eslot = cfg_.engram_slot(l);
            if (eslot >= 0) {
                lw.engram.present = true;
                lw.engram.engram_slot = eslot;
                lw.engram.wkv = upload_st_linear(st, lp + "engram.wkv.weight", 0, 0, 0, 0, r, rk.vram_bytes);
                lw.engram.d_q_weight = up_v(lp + "engram.q_weight");
                lw.engram.d_k_weight = up_v(lp + "engram.k_weight");
            }

            // Attention
            lw.d_attn_norm = up_v(lp + "attn_norm.weight");
            {
                auto sink = st.read_as_fp32(lp + "attn.attn_sink");
                lw.d_attn_sink = upload_f32(sink.data() + r * local_h, local_h, r, rk.vram_bytes);
            }
            lw.wq_a     = upload_st_linear(st, lp + "attn.wq_a.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.d_q_norm = up_v(lp + "attn.q_norm.weight");
            lw.wq_b     = upload_st_linear(st, lp + "attn.wq_b.weight",
                                           r * local_h * cfg_.head_dim, local_h * cfg_.head_dim,
                                           0, cfg_.q_lora_rank, r, rk.vram_bytes);
            lw.wkv      = upload_st_linear(st, lp + "attn.wkv.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.d_kv_norm = up_v(lp + "attn.kv_norm.weight");
            lw.wo_a     = upload_st_linear(st, lp + "attn.wo_a.weight",
                                           r * local_groups * cfg_.o_lora_rank, local_groups * cfg_.o_lora_rank,
                                           0, (cfg_.num_attention_heads / cfg_.o_groups) * cfg_.head_dim,
                                           r, rk.vram_bytes);
            lw.wo_b     = upload_st_linear(st, lp + "attn.wo_b.weight",
                                           0, H,
                                           r * local_groups * cfg_.o_lora_rank, local_groups * cfg_.o_lora_rank,
                                           r, rk.vram_bytes);

            // Compressor
            if (lw.is_kv_source) {
                lw.d_comp_norm = up_v(lp + "attn.compressor.norm.weight");
                lw.comp_wkv    = upload_st_linear(st, lp + "attn.compressor.wkv.weight",
                                                  0, 0, 0, 0, r, rk.vram_bytes, lw.compress_ratio > 1);
                if (lw.compress_ratio > 1) {
                    lw.comp_wgate = upload_st_linear(st, lp + "attn.compressor.wgate.weight",
                                                     0, 0, 0, 0, r, rk.vram_bytes, true);
                }
            }
            // Indexer
            if (lw.is_index_source) {
                lw.ix_wq_b = upload_st_linear(st, lp + "attn.indexer.wq_b.weight",
                                              r * local_ix_h * cfg_.index_head_dim, local_ix_h * cfg_.index_head_dim,
                                              0, cfg_.q_lora_rank, r, rk.vram_bytes);
                lw.ix_weights_proj = upload_st_linear(st, lp + "attn.indexer.weights_proj.weight",
                                                      r * local_ix_h, local_ix_h, 0, H, r, rk.vram_bytes);
                if (lw.is_kv_source) {
                    lw.ix_wk = upload_st_linear(st, lp + "attn.indexer.wk.weight", 0, 0, 0, 0, r, rk.vram_bytes);
                    lw.d_ix_k_norm = up_v(lp + "attn.indexer.k_norm.weight");
                }
            }

            // FFN / MoE
            lw.d_ffn_norm    = up_v(lp + "ffn_norm.weight");
            lw.router_gate   = upload_st_linear(st, lp + "ffn.gate.weight", 0, 0, 0, 0, r, rk.vram_bytes, true);
            lw.d_router_bias = up_v(lp + "ffn.gate.bias");
            lw.shared_w1     = upload_st_linear(st, lp + "ffn.shared_experts.w1.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.shared_w3     = upload_st_linear(st, lp + "ffn.shared_experts.w3.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.shared_w2     = upload_st_linear(st, lp + "ffn.shared_experts.w2.weight", 0, 0, 0, 0, r, rk.vram_bytes);

            // Routed experts: zero-copy mmap pointers into SafeTensors shards (EP-sharded!)
            lw.is_native_fp4_staged = true;
            lw.h_fp4_w1.resize(local_experts);   lw.h_fp4_w1_s.resize(local_experts);
            lw.h_fp4_w3.resize(local_experts);   lw.h_fp4_w3_s.resize(local_experts);
            lw.h_fp4_w2.resize(local_experts);   lw.h_fp4_w2_s.resize(local_experts);
            int e0 = r * local_experts;
            for (int le = 0; le < local_experts; ++le) {
                std::string ep = lp + "ffn.experts." + std::to_string(e0 + le) + ".";
                lw.h_fp4_w1[le]   = static_cast<const uint8_t*>(st.data_ptr(ep + "w1.weight"));
                lw.h_fp4_w1_s[le] = static_cast<const uint8_t*>(st.data_ptr(ep + "w1.scale"));
                lw.h_fp4_w3[le]   = static_cast<const uint8_t*>(st.data_ptr(ep + "w3.weight"));
                lw.h_fp4_w3_s[le] = static_cast<const uint8_t*>(st.data_ptr(ep + "w3.scale"));
                lw.h_fp4_w2[le]   = static_cast<const uint8_t*>(st.data_ptr(ep + "w2.weight"));
                lw.h_fp4_w2_s[le] = static_cast<const uint8_t*>(st.data_ptr(ep + "w2.scale"));
            }
        }

        rk.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, true, r);
        fprintf(stderr, "[DeepSeekV4] Rank %d reference loaded (%.2f GB VRAM + zero-copy mmap experts & Engram)\n",
                r, rk.vram_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    vision_.load_from_safetensors(st, 0, true);
}

// ============================================================================
// Load ROQ v4 Checkpoint (3-Tier VRAM + Zero-Copy Pinned GTT + mmap Staging)
// ============================================================================

void DeepSeekV4Engine::load_roq(const std::string& roq_path, int tp_size,
                                KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    free_all();
    tp_size_ = std::max(1, std::min(tp_size, 2));
    kv_codec_ = kv_codec;
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    is_reference_mode_ = false;

    kept_roq_reader_ = std::make_unique<RoqReader>(roq_path);
    const auto& rr = *kept_roq_reader_;
    cfg_ = DeepSeekV4Config::from_json_string(rr.metadata_json());

    init_engram_layout_and_map(roq_path, &rr);
    for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
        int lid = engram_tables_[ei].layer_id;
        std::string fp4_nm = "layers." + std::to_string(lid) + ".engram.embed.fp4";
        std::string fp8_nm = "layers." + std::to_string(lid) + ".engram.embed.fp8";
        if (const TensorEntry* te = rr.find_tensor(fp4_nm)) {
            engram_tables_[ei].is_fp4 = true;
            engram_tables_[ei].interleaved_rows = true;
            rr.advise_random(*te);
            engram_tables_[ei].h_weight = static_cast<const uint8_t*>(rr.tensor_ptr(*te));
        } else if (const TensorEntry* te8 = rr.find_tensor(fp8_nm)) {
            engram_tables_[ei].is_fp4 = false;
            engram_tables_[ei].interleaved_rows = true;
            rr.advise_random(*te8);
            engram_tables_[ei].h_weight = static_cast<const uint8_t*>(rr.tensor_ptr(*te8));
        }
    }

    if (tp_size_ == 2) {
        comm_.init(1 << 20);
        rank_runner_.start();
    }

    const int H = cfg_.hidden_size;
    const int local_h = cfg_.num_attention_heads / tp_size_;
    const int local_groups = cfg_.o_groups / tp_size_;
    const int local_ix_h = cfg_.index_n_heads / tp_size_;
    const int local_experts = cfg_.n_routed_experts / tp_size_;

    // Budget per GPU: reserve 2.5 GiB headroom (1M CSA2 KV cache is <0.9 GB/GPU!)
    // Total amdgpu GTT limit on 128 GB host is 61.68 GiB -> cap pinned GTT at 54 GiB total (27 GiB/rank)!
    constexpr size_t kVramHeadroom   = 2684354560ULL; // 2.5 GiB
    constexpr size_t kGttBudgetTotal = 54ULL * 1024ULL * 1024ULL * 1024ULL;
    size_t gtt_budget_per_rank = kGttBudgetTotal / static_cast<size_t>(tp_size_);
    auto evict_mmap = [](const void* ptr, size_t len) {
        uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t p0 = p & ~static_cast<uintptr_t>(4095);
        size_t sz = (p - p0) + len;
        (void)::madvise(reinterpret_cast<void*>(p0), sz, MADV_DONTNEED);
    };

    fprintf(stderr, "[DeepSeekV4] Loading ROQ v4 checkpoint %s (TP=%d, max_ctx=%d)...\n",
            roq_path.c_str(), tp_size_, max_ctx_);

    for (int r = 0; r < tp_size_; ++r) {
        auto& rk = ranks_[r];
        rk.device_id = r;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rk.stream, hipStreamNonBlocking));
        if (tp_size_ == 2) {
            int least_p = 0, greatest_p = 0;
            ROQ_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_p, &greatest_p));
            ROQ_HIP_CHECK(hipStreamCreateWithPriority(&rk.comm_stream, hipStreamNonBlocking, greatest_p));
            rk.ovl_events.resize(static_cast<size_t>(cfg_.num_hidden_layers) * 2, nullptr);
            for (hipEvent_t& ev : rk.ovl_events) {
                ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
        }
        init_rope_tables(r);

        auto emb_mat = upload_roq_linear(rr, "embed.weight", 0, cfg_.vocab_size, 0, H, r, rk.vram_bytes);
        rk.tok_emb = emb_mat.mat;
        rk.d_final_norm = upload_roq_f32(rr, "norm.weight", 0, H, r, rk.vram_bytes);

        int v_part = (cfg_.vocab_size / tp_size_) & ~127;
        rk.vocab_start = r * v_part;
        rk.vocab_count = (r == tp_size_ - 1) ? (cfg_.vocab_size - rk.vocab_start) : v_part;
        auto head_mat = upload_roq_linear(rr, "head.weight", rk.vocab_start, rk.vocab_count, 0, H, r, rk.vram_bytes);
        rk.lm_head = head_mat.mat;

        rk.layers.resize(cfg_.num_hidden_layers);
        // Pass 1: load all dense/attn/shared/engram weights into VRAM first!
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& lw = rk.layers[l];
            std::string lp = "layers." + std::to_string(l) + ".";
            lw.layer_id = l;
            lw.compress_ratio = cfg_.compress_ratio(l);
            lw.is_kv_source = cfg_.is_kv_source(l);
            lw.is_index_source = cfg_.is_index_source(l);
            lw.is_candidate_source = (l == cfg_.candidate_source_layer_id);
            lw.uses_candidates = (cfg_.candidate_source_layer_id >= 0 && l > cfg_.candidate_source_layer_id);
            lw.kv_source_slot = cfg_.kv_source_slot(l);
            lw.active_kv_source_slot = cfg_.active_kv_source_slot(l);

            lw.d_hc_attn_fn    = upload_roq_f32(rr, lp + "hc_attn_fn", 0, 0, r, rk.vram_bytes);
            lw.d_hc_attn_base  = upload_roq_f32(rr, lp + "hc_attn_base", 0, 0, r, rk.vram_bytes);
            lw.d_hc_attn_scale = upload_roq_f32(rr, lp + "hc_attn_scale", 0, 0, r, rk.vram_bytes);
            lw.d_hc_ffn_fn     = upload_roq_f32(rr, lp + "hc_ffn_fn", 0, 0, r, rk.vram_bytes);
            lw.d_hc_ffn_base   = upload_roq_f32(rr, lp + "hc_ffn_base", 0, 0, r, rk.vram_bytes);
            lw.d_hc_ffn_scale  = upload_roq_f32(rr, lp + "hc_ffn_scale", 0, 0, r, rk.vram_bytes);

            int eslot = cfg_.engram_slot(l);
            if (eslot >= 0) {
                lw.engram.present = true;
                lw.engram.engram_slot = eslot;
                lw.engram.wkv = upload_roq_linear(rr, lp + "engram.wkv.weight", 0, 0, 0, 0, r, rk.vram_bytes);
                lw.engram.d_q_weight = upload_roq_f32(rr, lp + "engram.q_weight", 0, 0, r, rk.vram_bytes);
                lw.engram.d_k_weight = upload_roq_f32(rr, lp + "engram.k_weight", 0, 0, r, rk.vram_bytes);
            }

            lw.d_attn_norm = upload_roq_f32(rr, lp + "attn_norm.weight", 0, 0, r, rk.vram_bytes);
            lw.d_attn_sink = upload_roq_f32(rr, lp + "attn.attn_sink", r * local_h, local_h, r, rk.vram_bytes);
            lw.wq_a     = upload_roq_linear(rr, lp + "attn.wq_a.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.d_q_norm = upload_roq_f32(rr, lp + "attn.q_norm.weight", 0, 0, r, rk.vram_bytes);
            lw.wq_b     = upload_roq_linear(rr, lp + "attn.wq_b.weight",
                                            r * local_h * cfg_.head_dim, local_h * cfg_.head_dim,
                                            0, cfg_.q_lora_rank, r, rk.vram_bytes);
            lw.wkv      = upload_roq_linear(rr, lp + "attn.wkv.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.d_kv_norm = upload_roq_f32(rr, lp + "attn.kv_norm.weight", 0, 0, r, rk.vram_bytes);
            // wo_a is stored as 3D [o_groups, o_lora_rank, group_in] of contiguous ROQ-FT group matrices
            {
                const TensorEntry* te_woa = rr.find_tensor(lp + "attn.wo_a.weight");
                if (!te_woa) throw std::runtime_error("Missing " + lp + "attn.wo_a.weight");
                Codec c_woa = static_cast<Codec>(te_woa->codec);
                int grp_in = (cfg_.num_attention_heads / cfg_.o_groups) * cfg_.head_dim;
                if (te_woa->ndims == 3 && is_ft_codec(c_woa)) {
                    size_t grp_b = matrix_payload_bytes(cfg_.o_lora_rank, grp_in, c_woa);
                    size_t loc_b = static_cast<size_t>(local_groups) * grp_b;
                    const uint8_t* src = static_cast<const uint8_t*>(rr.tensor_ptr(*te_woa)) +
                                         static_cast<size_t>(r) * loc_b;
                    lw.wo_a.dev_id = r;
                    lw.wo_a.mat.rows = local_groups * cfg_.o_lora_rank;
                    lw.wo_a.mat.cols = grp_in;
                    lw.wo_a.mat.codec = c_woa;
                    lw.wo_a.mat.hadamard_seed = te_woa->hadamard_seed;
                    lw.wo_a.mat.out_fwht_seed = (te_woa->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te_woa->hadamard_seed) : 0u;
                    lw.wo_a.mat.bytes = loc_b;
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipMalloc(&lw.wo_a.mat.d_ptr, loc_b));
                    ROQ_HIP_CHECK(hipMemcpy(lw.wo_a.mat.d_ptr, src, loc_b, hipMemcpyHostToDevice));
                    rk.vram_bytes += loc_b;
                } else {
                    lw.wo_a = upload_roq_linear(rr, lp + "attn.wo_a.weight",
                                                r * local_groups * cfg_.o_lora_rank, local_groups * cfg_.o_lora_rank,
                                                0, grp_in, r, rk.vram_bytes);
                }
            }
            lw.wo_b     = upload_roq_linear(rr, lp + "attn.wo_b.weight",
                                            0, H,
                                            r * local_groups * cfg_.o_lora_rank, local_groups * cfg_.o_lora_rank,
                                            r, rk.vram_bytes);

            if (lw.is_kv_source) {
                lw.d_comp_norm = upload_roq_f32(rr, lp + "attn.compressor.norm.weight", 0, 0, r, rk.vram_bytes);
                lw.comp_wkv    = upload_roq_linear(rr, lp + "attn.compressor.wkv.weight", 0, 0, 0, 0, r, rk.vram_bytes);
                if (lw.compress_ratio > 1) {
                    lw.comp_wgate = upload_roq_linear(rr, lp + "attn.compressor.wgate.weight", 0, 0, 0, 0, r, rk.vram_bytes);
                }
            }
            if (lw.is_index_source) {
                lw.ix_wq_b = upload_roq_linear(rr, lp + "attn.indexer.wq_b.weight",
                                               r * local_ix_h * cfg_.index_head_dim, local_ix_h * cfg_.index_head_dim,
                                               0, cfg_.q_lora_rank, r, rk.vram_bytes);
                lw.ix_weights_proj = upload_roq_linear(rr, lp + "attn.indexer.weights_proj.weight",
                                                       r * local_ix_h, local_ix_h, 0, H, r, rk.vram_bytes);
                if (lw.is_kv_source) {
                    lw.ix_wk = upload_roq_linear(rr, lp + "attn.indexer.wk.weight", 0, 0, 0, 0, r, rk.vram_bytes);
                    lw.d_ix_k_norm = upload_roq_f32(rr, lp + "attn.indexer.k_norm.weight", 0, 0, r, rk.vram_bytes);
                }
            }

            lw.d_ffn_norm    = upload_roq_f32(rr, lp + "ffn_norm.weight", 0, 0, r, rk.vram_bytes);
            lw.router_gate   = upload_roq_linear(rr, lp + "ffn.gate.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.d_router_bias = upload_roq_f32(rr, lp + "ffn.gate.bias", 0, 0, r, rk.vram_bytes);
            lw.shared_w1     = upload_roq_linear(rr, lp + "ffn.shared_experts.w1.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.shared_w3     = upload_roq_linear(rr, lp + "ffn.shared_experts.w3.weight", 0, 0, 0, 0, r, rk.vram_bytes);
            lw.shared_w2     = upload_roq_linear(rr, lp + "ffn.shared_experts.w2.weight", 0, 0, 0, 0, r, rk.vram_bytes);
        }

        // Allocate scratch before measuring remaining VRAM for Tier-A experts
        rk.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, false, r);

        size_t free_vram = 0, total_vram = 0;
        ROQ_HIP_CHECK(hipMemGetInfo(&free_vram, &total_vram));
        size_t vram_budget = (free_vram > kVramHeadroom) ? (free_vram - kVramHeadroom) : 0;
        size_t rank_gtt_rem = gtt_budget_per_rank;

        // Pass 2a: Plan exact 3-tier placement for all 40 layers FIRST so we allocate ONE single contiguous GTT slab!
        enum class ExpTier : uint8_t { VRAM = 0, GTT = 1, STAGED = 2 };
        struct LayerPlan {
            ExpTier tier = ExpTier::STAGED;
            const TensorEntry* te13 = nullptr;
            const TensorEntry* te2  = nullptr;
            Codec c13 = Codec::ROQ_FT15, c2 = Codec::ROQ_FT15;
            int inter = 2304;
            size_t loc13_b = 0, loc2_b = 0;
            size_t gtt_off13 = 0, gtt_off2 = 0;
        };
        std::vector<LayerPlan> plans(cfg_.num_hidden_layers);
        size_t total_gtt_need = 0;
        size_t max_vram_buf = 0;
        int n_vram = 0, n_gtt = 0, n_staged = 0;

        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& pl = plans[l];
            std::string lp = "layers." + std::to_string(l) + ".";
            pl.te13 = rr.find_tensor(lp + "ffn.experts.w13");
            pl.te2  = rr.find_tensor(lp + "ffn.experts.w2");
            if (!pl.te13 || !pl.te2) throw std::runtime_error("Missing routed expert tensors for layer " + std::to_string(l));
            pl.c13 = static_cast<Codec>(pl.te13->codec);
            pl.c2  = static_cast<Codec>(pl.te2->codec);
            pl.inter = static_cast<int>(pl.te2->shape[2]);
            pl.loc13_b = static_cast<size_t>(local_experts) * ft_expert_bytes(pl.c13, 2 * pl.inter, H);
            pl.loc2_b  = static_cast<size_t>(local_experts) * ft_expert_bytes(pl.c2, H, pl.inter);
            size_t layer_b = pl.loc13_b + pl.loc2_b;
            size_t layer_gtt_b = align_up(pl.loc13_b, 4096) + align_up(pl.loc2_b, 4096);

            if (layer_b <= vram_budget) {
                pl.tier = ExpTier::VRAM;
                vram_budget -= layer_b;
                max_vram_buf = std::max(max_vram_buf, std::max(pl.loc13_b, pl.loc2_b));
                ++n_vram;
            } else if (layer_gtt_b <= rank_gtt_rem) {
                pl.tier = ExpTier::GTT;
                pl.gtt_off13 = total_gtt_need;
                total_gtt_need += align_up(pl.loc13_b, 4096);
                pl.gtt_off2  = total_gtt_need;
                total_gtt_need += align_up(pl.loc2_b, 4096);
                rank_gtt_rem -= layer_gtt_b;
                ++n_gtt;
            } else {
                pl.tier = ExpTier::STAGED;
                ++n_staged;
            }
        }

        // Allocate ONE contiguous hipHostMallocMapped slab for all GTT layers on this rank!
        if (total_gtt_need > 0) {
            fprintf(stderr, "[DeepSeekV4] Rank %d: allocating single %.2f GiB contiguous GTT slab...\n",
                    r, total_gtt_need / 1073741824.0);
            ROQ_HIP_CHECK(hipHostMalloc(&rk.d_gtt_pool, total_gtt_need, hipHostMallocMapped));
            rk.gtt_bytes = total_gtt_need;
        }

        // Pass 2b: Allocate VRAM expert buffers & stream ALL VRAM + GTT experts via Zero-Drain io_uring O_DIRECT!
        std::vector<DirectGpuTransfer> exp_xfers;
        exp_xfers.reserve(static_cast<size_t>(cfg_.num_hidden_layers) * 2);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& pl = plans[l];
            auto& lw = rk.layers[l];
            lw.roq_expert_inter = pl.inter;

            uint64_t off13 = pl.te13->data_offset + static_cast<uint64_t>(r) * pl.loc13_b;
            uint64_t off2  = pl.te2->data_offset  + static_cast<uint64_t>(r) * pl.loc2_b;
            uint32_t out13 = ((pl.te13->flags & TENSOR_FLAG_FWHT_OUT) && is_ft_codec(pl.c13)) ? ft_out_seed(pl.te13->hadamard_seed) : 0u;
            uint32_t out2  = ((pl.te2->flags  & TENSOR_FLAG_FWHT_OUT) && is_ft_codec(pl.c2))  ? ft_out_seed(pl.te2->hadamard_seed)  : 0u;

            if (pl.tier == ExpTier::VRAM) {
                lw.experts_w13.codec = pl.c13; lw.experts_w13.rows = 2 * pl.inter; lw.experts_w13.cols = H;
                lw.experts_w13.bytes = pl.loc13_b; lw.experts_w13.hadamard_seed = pl.te13->hadamard_seed; lw.experts_w13.out_fwht_seed = out13;
                ROQ_HIP_CHECK(hipMalloc(&lw.experts_w13.d_ptr, pl.loc13_b));
                exp_xfers.push_back({off13, pl.loc13_b, lw.experts_w13.d_ptr, nullptr, r, 1, false, false});

                lw.experts_w2.codec = pl.c2; lw.experts_w2.rows = H; lw.experts_w2.cols = pl.inter;
                lw.experts_w2.bytes = pl.loc2_b; lw.experts_w2.hadamard_seed = pl.te2->hadamard_seed; lw.experts_w2.out_fwht_seed = out2;
                ROQ_HIP_CHECK(hipMalloc(&lw.experts_w2.d_ptr, pl.loc2_b));
                exp_xfers.push_back({off2, pl.loc2_b, lw.experts_w2.d_ptr, nullptr, r, 1, false, false});

                rk.vram_bytes += pl.loc13_b + pl.loc2_b;
            } else if (pl.tier == ExpTier::GTT) {
                uint8_t* pool_base = static_cast<uint8_t*>(rk.d_gtt_pool);
                lw.experts_from_pool = true;

                lw.experts_w13.codec = pl.c13; lw.experts_w13.rows = 2 * pl.inter; lw.experts_w13.cols = H;
                lw.experts_w13.bytes = pl.loc13_b; lw.experts_w13.hadamard_seed = pl.te13->hadamard_seed; lw.experts_w13.out_fwht_seed = out13;
                lw.experts_w13.is_host_pinned = true;
                lw.experts_w13.d_ptr = pool_base + pl.gtt_off13;
                exp_xfers.push_back({off13, pl.loc13_b, lw.experts_w13.d_ptr, nullptr, r, 1, true, false});

                lw.experts_w2.codec = pl.c2; lw.experts_w2.rows = H; lw.experts_w2.cols = pl.inter;
                lw.experts_w2.bytes = pl.loc2_b; lw.experts_w2.hadamard_seed = pl.te2->hadamard_seed; lw.experts_w2.out_fwht_seed = out2;
                lw.experts_w2.is_host_pinned = true;
                lw.experts_w2.d_ptr = pool_base + pl.gtt_off2;
                exp_xfers.push_back({off2, pl.loc2_b, lw.experts_w2.d_ptr, nullptr, r, 1, true, false});
            } else {
                lw.is_roq_host_staged = true;
                lw.h_roq_w13_src   = static_cast<const uint8_t*>(rr.tensor_ptr(*pl.te13)) + static_cast<size_t>(r) * pl.loc13_b;
                lw.h_roq_w2_src    = static_cast<const uint8_t*>(rr.tensor_ptr(*pl.te2))  + static_cast<size_t>(r) * pl.loc2_b;
                lw.h_roq_w13_codec = pl.c13;
                lw.h_roq_w2_codec  = pl.c2;
                lw.h_roq_w13_seed  = pl.te13->hadamard_seed;
                lw.h_roq_w2_seed   = pl.te2->hadamard_seed;
                lw.experts_w13.out_fwht_seed = out13;
                lw.experts_w2.out_fwht_seed  = out2;
            }
        }
        (void)max_vram_buf;
        {
            DualGpuAsyncUploader exp_up(tp_size_);
            auto st_exp = exp_up.stream_batch(rr.fast_io(), std::move(exp_xfers));
            fprintf(stderr, "[DeepSeekV4] Rank %d FastIO experts: %.2f GB in %.2fs (%.2f GB/s %s)\n",
                    r, st_exp.total_file_bytes / 1e9, st_exp.elapsed_sec,
                    (st_exp.total_file_bytes / 1e9) / std::max(st_exp.elapsed_sec, 1e-6),
                    st_exp.used_warm_cache ? "WARM-cache" : (st_exp.used_o_direct ? "COLD-uring-direct" : (st_exp.used_io_uring ? "COLD-uring" : "COLD-pread")));
        }
        (void)evict_mmap;

        if (n_staged > 0) has_host_staged_layers_ = true;
        fprintf(stderr, "[DeepSeekV4] Rank %d loaded: %.2f GB VRAM + %.2f GB GTT (experts: %d VRAM, %d GTT, %d staged)\n",
                r, rk.vram_bytes / 1073741824.0, rk.gtt_bytes / 1073741824.0, n_vram, n_gtt, n_staged);
    }
    const char* env_g = std::getenv("ROQ_GRAPH");
    graph_enabled_ = (!env_g || std::strcmp(env_g, "0") != 0);
    if (const char* sv = std::getenv("ROQ_SKIP_VISION"); sv && sv[0] == '1') {
        fprintf(stderr, "[DeepSeekV4Vision] Skipped (ROQ_SKIP_VISION=1, text-only mode)\n");
    } else {
        vision_.load_from_roq(rr, 0);
    }
}

bool DeepSeekV4Engine::attach_vision_from_dir(const std::string& model_dir) {
    if (vision_.is_loaded()) return true;
    if (model_dir.empty()) return false;
    try {
        SafeTensorsDir st(model_dir);
        return vision_.load_from_safetensors(st, 0, true);
    } catch (...) {
        return false;
    }
}

void DeepSeekV4Engine::free_all() {
    destroy_decode_graphs();
    lora_reg_.clear_all();
    has_host_staged_layers_ = false;
    vision_.free_all();
    for (int r = 0; r < tp_size_; ++r) ranks_[r].free_all();
    if (tp_size_ == 2) {
        rank_runner_.stop();
        comm_.destroy();
    }
    kept_st_ref_.reset();
    kept_roq_reader_.reset();
    engram_tables_.clear();
}

int DeepSeekV4Engine::load_lora_adapter(const std::string& name, const std::string& adapter_path,
                                        float default_scale) {
    LoraAdapterHost host;
    host.load(adapter_path);

    LoraRegistry::Adapter ad;
    ad.name = name;
    ad.path = adapter_path;
    ad.default_scale = default_scale;
    ad.max_rank = host.max_rank();
    ad.total_adapter_modules = static_cast<int>(host.num_projections());

    int matched_logical = 0;

    if (const auto* p_lm = host.find_any({"head", "lm_head"})) {
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            LoraSlot s = LoraRegistry::upload_col_split(*p_lm, ranks_[r].vocab_start, ranks_[r].vocab_count, r);
            ad.vram_bytes += s.vram_bytes;
            ad.bindings.push_back({&ranks_[r].lm_head, s});
        }
    }

    auto bind_full = [&](const LoraProjection* p, auto getter) {
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            DeviceMatrix* dm = getter(r);
            if (!dm || !dm->d_ptr) continue;
            LoraSlot s = LoraRegistry::upload_full(*p, r);
            ad.vram_bytes += s.vram_bytes;
            ad.bindings.push_back({dm, s});
        }
    };
    auto bind_col = [&](const LoraProjection* p, auto getter) {
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            DeviceMatrix* dm = getter(r);
            if (!dm || !dm->d_ptr) continue;
            LoraSlot s = LoraRegistry::upload_col_split(*p, r * dm->rows, dm->rows, r);
            ad.vram_bytes += s.vram_bytes;
            ad.bindings.push_back({dm, s});
        }
    };
    auto bind_row = [&](const LoraProjection* p, auto getter) {
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            DeviceMatrix* dm = getter(r);
            if (!dm || !dm->d_ptr) continue;
            LoraSlot s = LoraRegistry::upload_row_split(*p, r * dm->cols, dm->cols, r);
            ad.vram_bytes += s.vram_bytes;
            ad.bindings.push_back({dm, s});
        }
    };

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string lp = "layers." + std::to_string(l) + ".";
        if (ranks_[0].layers[l].engram.present) {
            bind_full(host.find(lp + "engram.wkv"), [&](int r) { return &ranks_[r].layers[l].engram.wkv.mat; });
        }
        bind_full(host.find(lp + "attn.wq_a"), [&](int r) { return &ranks_[r].layers[l].wq_a.mat; });
        bind_col (host.find(lp + "attn.wq_b"), [&](int r) { return &ranks_[r].layers[l].wq_b.mat; });
        bind_full(host.find(lp + "attn.wkv"),  [&](int r) { return &ranks_[r].layers[l].wkv.mat; });
        bind_row (host.find(lp + "attn.wo_b"), [&](int r) { return &ranks_[r].layers[l].wo_b.mat; });
        if (ranks_[0].layers[l].is_kv_source) {
            bind_full(host.find(lp + "attn.compressor.wkv"), [&](int r) { return &ranks_[r].layers[l].comp_wkv.mat; });
            if (ranks_[0].layers[l].compress_ratio > 1) {
                bind_full(host.find(lp + "attn.compressor.wgate"), [&](int r) { return &ranks_[r].layers[l].comp_wgate.mat; });
            }
        }
        if (ranks_[0].layers[l].is_index_source) {
            bind_col (host.find(lp + "attn.indexer.wq_b"),         [&](int r) { return &ranks_[r].layers[l].ix_wq_b.mat; });
            bind_col (host.find(lp + "attn.indexer.weights_proj"), [&](int r) { return &ranks_[r].layers[l].ix_weights_proj.mat; });
            if (ranks_[0].layers[l].is_kv_source) {
                bind_full(host.find(lp + "attn.indexer.wk"), [&](int r) { return &ranks_[r].layers[l].ix_wk.mat; });
            }
        }
        bind_full(host.find(lp + "ffn.shared_experts.w1"), [&](int r) { return &ranks_[r].layers[l].shared_w1.mat; });
        bind_full(host.find(lp + "ffn.shared_experts.w3"), [&](int r) { return &ranks_[r].layers[l].shared_w3.mat; });
        bind_full(host.find(lp + "ffn.shared_experts.w2"), [&](int r) { return &ranks_[r].layers[l].shared_w2.mat; });
    }

    ad.matched_modules = matched_logical;
    const double mb = static_cast<double>(ad.vram_bytes) / (1024.0 * 1024.0);
    const int tot_mods = ad.total_adapter_modules;
    const int max_r = ad.max_rank;
    lora_reg_.register_adapter(std::move(ad));
    printf("[DeepSeekV4][LoRA] Loaded '%s' from %s (%d/%d modules matched, max_rank=%d, %.2f MB VRAM across TP=%d)\n",
           name.c_str(), adapter_path.c_str(), matched_logical, tot_mods, max_r, mb, tp_size_);
    fflush(stdout);
    return matched_logical;
}

bool DeepSeekV4Engine::set_active_lora(const std::string& name, float scale_mul) {
    if (lora_reg_.active_name() == name && std::fabs(lora_reg_.active_scale() - scale_mul) < 1e-6f) {
        return true;
    }
    if (!lora_reg_.set_active(name, scale_mul)) return false;
    destroy_decode_graphs();
    return true;
}

} // namespace roq
