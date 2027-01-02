// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hy_v4_flash_runtime.h"
#include "roq/fast_io.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace roq {

namespace {

inline float h_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t h_f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float h_ue8m0_to_f32(uint8_t u) {
    if (u == 0) return 5.877471754111438e-39f;
    if (u == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint8_t h_f32_to_ue8m0_ceil(float amax_scaled) {
    if (amax_scaled <= 5.877471754111438e-39f) return 0;
    uint32_t bits;
    std::memcpy(&bits, &amax_scaled, 4);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

inline float h_fp8_e4m3_to_f32(uint8_t b) {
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

inline uint8_t h_f32_to_fp8_e4m3(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = std::fabs(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.015625f) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return sign | 0x08u;
        return sign | static_cast<uint8_t>(m);
    }
    uint32_t abits;
    std::memcpy(&abits, &ax, 4);
    int exp = static_cast<int>((abits >> 23) & 0xFFu) - 120;
    uint32_t rem = abits & 0x7FFFFFu;
    uint32_t mant = rem >> 20;
    uint32_t tail = rem & 0xFFFFFu;
    if (tail > 0x80000u || (tail == 0x80000u && (mant & 1u))) {
        ++mant;
        if (mant == 8u) { mant = 0; ++exp; }
    }
    if (exp >= 15 && mant >= 7u) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((exp << 3) | mant);
}

inline float h_fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

float* upload_f32_vec(const std::vector<float>& v, int dev, size_t& vram) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* d = nullptr;
    size_t bytes = v.size() * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&d, bytes));
    ROQ_HIP_CHECK(hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice));
    vram += bytes;
    return d;
}

float* load_roq_f32(const RoqReader& reader, const std::string& name, int dev, size_t& vram) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Hy4.1 missing tensor in .roq: " + name);
    size_t n = 1;
    for (uint32_t d = 0; d < e->ndims; ++d) n *= e->shape[d];
    std::vector<float> tmp(n);
    const void* p = reader.tensor_ptr(*e);
    Codec c = static_cast<Codec>(e->codec);
    if (c == Codec::FP32) {
        std::memcpy(tmp.data(), p, n * sizeof(float));
    } else if (c == Codec::BF16) {
        const uint16_t* b = static_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) tmp[i] = h_bf16_to_f32(b[i]);
    } else {
        throw std::runtime_error("Hy4.1 unsupported 1D codec in .roq: " + name);
    }
    return upload_f32_vec(tmp, dev, vram);
}

float* load_roq_f32_slice(const RoqReader& reader, const std::string& name,
                          size_t start, size_t count, int dev, size_t& vram) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Hy4.1 missing tensor in .roq: " + name);
    std::vector<float> tmp(count);
    const void* p = reader.tensor_ptr(*e);
    Codec c = static_cast<Codec>(e->codec);
    if (c == Codec::FP32) {
        std::memcpy(tmp.data(), static_cast<const float*>(p) + start, count * sizeof(float));
    } else if (c == Codec::BF16) {
        const uint16_t* b = static_cast<const uint16_t*>(p) + start;
        for (size_t i = 0; i < count; ++i) tmp[i] = h_bf16_to_f32(b[i]);
    } else {
        throw std::runtime_error("Hy4.1 unsupported 1D slice codec in .roq: " + name);
    }
    return upload_f32_vec(tmp, dev, vram);
}

DeviceMatrix load_roq_matrix_full(const RoqReader& reader, const std::string& name,
                                  int dev, size_t& vram, int ov_r = 0, int ov_c = 0) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Hy4.1 missing matrix in .roq: " + name);
    int rows = (ov_r > 0) ? ov_r : static_cast<int>(e->shape[0]);
    int cols = (ov_c > 0) ? ov_c : static_cast<int>(e->shape[1]);
    Codec c = static_cast<Codec>(e->codec);

    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.codec = c;
    m.hadamard_seed = e->hadamard_seed;
    m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
    m.bytes = e->data_bytes;

    if (codec_supports_soa(c) && (cols % 128 == 0)) {
        std::vector<uint8_t> soa(e->data_bytes);
        std::memcpy(soa.data(), reader.tensor_ptr(*e), e->data_bytes);
        repack_matrix_aos_to_soa(soa.data(), rows, cols, c);
        m.is_soa = true;
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, soa.data(), m.bytes, hipMemcpyHostToDevice));
    } else {
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, reader.tensor_ptr(*e), m.bytes, hipMemcpyHostToDevice));
    }
    vram += m.bytes;
    return m;
}

DeviceMatrix load_roq_matrix_row_slice(const RoqReader& reader, const std::string& name,
                                       int row_start, int row_count, int dev, size_t& vram) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Hy4.1 missing matrix in .roq: " + name);
    int rows = static_cast<int>(e->shape[0]);
    int cols = static_cast<int>(e->shape[1]);
    Codec c = static_cast<Codec>(e->codec);
    const void* src = reader.tensor_ptr(*e);

    if (row_start == 0 && row_count == rows) {
        return load_roq_matrix_full(reader, name, dev, vram);
    }

    std::vector<uint8_t> sliced;
    if (c == Codec::BF16) {
        size_t nb = static_cast<size_t>(row_count) * cols * 2;
        sliced.resize(nb);
        std::memcpy(sliced.data(), static_cast<const uint8_t*>(src) + static_cast<size_t>(row_start) * cols * 2, nb);
    } else if (c == Codec::FP32) {
        size_t nb = static_cast<size_t>(row_count) * cols * 4;
        sliced.resize(nb);
        std::memcpy(sliced.data(), static_cast<const uint8_t*>(src) + static_cast<size_t>(row_start) * cols * 4, nb);
    } else {
        sliced = slice_roq_rows(src, rows, cols, c, row_start, row_count);
    }

    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.rows = row_count;
    m.cols = cols;
    m.codec = c;
    m.hadamard_seed = e->hadamard_seed;
    m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
    m.bytes = sliced.size();
    if (codec_supports_soa(c) && (cols % 128 == 0)) {
        repack_matrix_aos_to_soa(sliced.data(), row_count, cols, c);
        m.is_soa = true;
    }
    ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
    ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, sliced.data(), m.bytes, hipMemcpyHostToDevice));
    vram += m.bytes;
    return m;
}

DeviceMatrix load_roq_matrix_col_slice(const RoqReader& reader, const std::string& name,
                                       int col_start, int col_count, int dev, size_t& vram) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Hy4.1 missing matrix in .roq: " + name);
    int rows = static_cast<int>(e->shape[0]);
    int cols = static_cast<int>(e->shape[1]);
    Codec c = static_cast<Codec>(e->codec);
    const void* src = reader.tensor_ptr(*e);

    if (col_start == 0 && col_count == cols) {
        return load_roq_matrix_full(reader, name, dev, vram);
    }

    std::vector<uint8_t> sliced;
    if (c == Codec::BF16) {
        sliced.resize(static_cast<size_t>(rows) * col_count * 2);
        const uint16_t* sb = static_cast<const uint16_t*>(src);
        uint16_t* db = reinterpret_cast<uint16_t*>(sliced.data());
        for (int r = 0; r < rows; ++r) {
            std::memcpy(db + static_cast<size_t>(r) * col_count,
                        sb + static_cast<size_t>(r) * cols + col_start,
                        static_cast<size_t>(col_count) * 2);
        }
    } else {
        sliced = slice_roq_cols(src, rows, cols, c, col_start, col_count);
    }

    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.rows = rows;
    m.cols = col_count;
    m.codec = c;
    m.hadamard_seed = e->hadamard_seed;
    m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
    m.bytes = sliced.size();
    if (codec_supports_soa(c) && (col_count % 128 == 0)) {
        repack_matrix_aos_to_soa(sliced.data(), rows, col_count, c);
        m.is_soa = true;
    }
    ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
    ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, sliced.data(), m.bytes, hipMemcpyHostToDevice));
    vram += m.bytes;
    return m;
}

DeviceMatrix load_st_bf16_mat(const SafeTensorsDir& st, const std::string& name,
                              int dev, size_t& vram, int row_start = 0, int row_count = -1,
                              int col_start = 0, int col_count = -1,
                              int ov_rows = 0, int ov_cols = 0) {
    const auto& ti = st.info(name);
    int rows = (ov_rows > 0) ? ov_rows : static_cast<int>(ti.shape[0]);
    int cols = (ov_cols > 0) ? ov_cols : static_cast<int>(ti.shape[1]);
    if (row_count < 0) row_count = rows - row_start;
    if (col_count < 0) col_count = cols - col_start;

    auto bf = st.read_as_bf16(name);
    std::vector<uint16_t> sub(static_cast<size_t>(row_count) * col_count);
    if (col_start == 0 && col_count == cols) {
        std::memcpy(sub.data(), bf.data() + static_cast<size_t>(row_start) * cols, sub.size() * 2);
    } else {
        for (int r = 0; r < row_count; ++r) {
            std::memcpy(sub.data() + static_cast<size_t>(r) * col_count,
                        bf.data() + static_cast<size_t>(row_start + r) * cols + col_start,
                        static_cast<size_t>(col_count) * 2);
        }
    }

    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.rows = row_count;
    m.cols = col_count;
    m.codec = Codec::BF16;
    m.bytes = sub.size() * 2;
    ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
    ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, sub.data(), m.bytes, hipMemcpyHostToDevice));
    vram += m.bytes;
    return m;
}

// Allocate & upload per-head split of kv_b_proj from SafeTensors BF16 -> W_UK_T [loc_h, 512, 192] + W_UV [loc_h, 256, 512]
void load_st_kv_b_absorbed(const SafeTensorsDir& st, const std::string& name,
                           int h_start, int local_h, int nope_dim, int v_dim, int kv_rank,
                           int dev, size_t& vram, void*& d_uk_t, void*& d_uv, Codec& out_codec) {
    auto bf = st.read_as_bf16(name); // [H_all * (nope_dim + v_dim), kv_rank]
    int head_rows = nope_dim + v_dim;
    std::vector<uint16_t> uk_t(static_cast<size_t>(local_h) * kv_rank * nope_dim);
    std::vector<uint16_t> uv(static_cast<size_t>(local_h) * v_dim * kv_rank);

    for (int hl = 0; hl < local_h; ++hl) {
        int h = h_start + hl;
        const uint16_t* h_base = bf.data() + static_cast<size_t>(h) * head_rows * kv_rank;
        // Transpose W_UK[h] [192, 512] -> W_UK_T[hl] [512, 192]
        uint16_t* dst_uk = uk_t.data() + static_cast<size_t>(hl) * kv_rank * nope_dim;
        for (int d = 0; d < nope_dim; ++d) {
            for (int r = 0; r < kv_rank; ++r) {
                dst_uk[static_cast<size_t>(r) * nope_dim + d] = h_base[static_cast<size_t>(d) * kv_rank + r];
            }
        }
        // Copy W_UV[h] [256, 512] directly
        const uint16_t* src_uv = h_base + static_cast<size_t>(nope_dim) * kv_rank;
        uint16_t* dst_uv = uv.data() + static_cast<size_t>(hl) * v_dim * kv_rank;
        std::memcpy(dst_uv, src_uv, static_cast<size_t>(v_dim) * kv_rank * 2);
    }

    ROQ_HIP_CHECK(hipSetDevice(dev));
    size_t b_uk = uk_t.size() * 2;
    size_t b_uv = uv.size() * 2;
    ROQ_HIP_CHECK(hipMalloc(&d_uk_t, b_uk));
    ROQ_HIP_CHECK(hipMemcpy(d_uk_t, uk_t.data(), b_uk, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMalloc(&d_uv, b_uv));
    ROQ_HIP_CHECK(hipMemcpy(d_uv, uv.data(), b_uv, hipMemcpyHostToDevice));
    vram += b_uk + b_uv;
    out_codec = Codec::BF16;
}

// Load pre-split W_UK_T / W_UV from .roq (supports BF16 and per-32 FP8+UE8M0!)
void load_roq_kv_b_head_slice(const RoqReader& reader, const std::string& name,
                              int h_start, int local_h, int rows_per_h, int cols,
                              int dev, size_t& vram, void*& d_out, Codec& out_codec) {
    const auto* e = reader.find_tensor(name);
    if (!e) throw std::runtime_error("Hy4.1 missing kv_b split tensor in .roq: " + name);
    Codec c = static_cast<Codec>(e->codec);
    out_codec = c;
    const uint8_t* src = static_cast<const uint8_t*>(reader.tensor_ptr(*e));

    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (c == Codec::BF16) {
        size_t head_bytes = static_cast<size_t>(rows_per_h) * cols * 2;
        size_t bytes = static_cast<size_t>(local_h) * head_bytes;
        ROQ_HIP_CHECK(hipMalloc(&d_out, bytes));
        ROQ_HIP_CHECK(hipMemcpy(d_out, src + static_cast<size_t>(h_start) * head_bytes, bytes, hipMemcpyHostToDevice));
        vram += bytes;
    } else if (c == Codec::ROQ_FP8M) {
        // Stored per head: total_h * rows_per_h * cols (fp8) followed by total_h * rows_per_h * (cols/32) (ue8m0)
        int total_h = static_cast<int>(e->shape[0]);
        int k_blks = cols / 32;
        size_t fp8_per_h = static_cast<size_t>(rows_per_h) * cols;
        size_t sc_per_h  = static_cast<size_t>(rows_per_h) * k_blks;
        const uint8_t* src_fp8 = src;
        const uint8_t* src_sc  = src + static_cast<size_t>(total_h) * fp8_per_h;
        size_t dst_fp8_b = static_cast<size_t>(local_h) * fp8_per_h;
        size_t dst_sc_b  = static_cast<size_t>(local_h) * sc_per_h;
        std::vector<uint8_t> packed(dst_fp8_b + dst_sc_b);
        std::memcpy(packed.data(), src_fp8 + static_cast<size_t>(h_start) * fp8_per_h, dst_fp8_b);
        std::memcpy(packed.data() + dst_fp8_b, src_sc + static_cast<size_t>(h_start) * sc_per_h, dst_sc_b);
        ROQ_HIP_CHECK(hipMalloc(&d_out, packed.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_out, packed.data(), packed.size(), hipMemcpyHostToDevice));
        vram += packed.size();
    } else {
        throw std::runtime_error("Hy4.1 unsupported kv_b codec in .roq: " + name);
    }
}

void run_vit_linear(const DeviceMatrix& mat, const float* d_in, float* d_out, float* d_rot,
                    int T, const DeviceCodebooks& cb, hipStream_t stream) {
    if (mat.codec == Codec::BF16) {
        launch_bf16_linear(d_in, static_cast<const uint16_t*>(mat.d_ptr), d_out, T, mat.rows, mat.cols, stream, false);
        return;
    }
    const float* x_src = d_in;
    if (mat.hadamard_seed != 0 && d_rot != nullptr) {
        launch_fwht128_rademacher(d_in, d_rot, T, mat.cols, mat.hadamard_seed, false, stream);
        x_src = d_rot;
    }
    if (T >= 16) {
        launch_roq_gemm_wmma(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                             mat.codec, cb, stream, false, mat.is_soa);
    } else {
        launch_roq_gemv(x_src, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                        mat.codec, cb, stream, false, 0, 0.0f, mat.is_soa);
    }
}

} // namespace

// ============================================================================
// 1. Zero-VRAM mmap'd Engram Host Table Lookup
// ============================================================================

void Hy4EngramHostTable::lookup_rows(const int32_t* ngram_tok_ids, int T, float* out_fp32) const {
    if (T <= 0 || !h_data || lookup_table.empty()) return;
    const int32_t tsize = static_cast<int32_t>(lookup_table.size());
    const int32_t pad_mapped = (pad_id >= 0 && pad_id < tsize) ? lookup_table[pad_id] : 0;
    const int D = head_dim; // 96
    const int H = num_heads; // 16

    for (int t = 0; t < T; ++t) {
        const int32_t* ng = ngram_tok_ids + static_cast<size_t>(t) * ngram_size;
        int64_t mixed[4] = {0, 0, 0, 0};
        for (int k = 0; k < ngram_size; ++k) {
            int32_t tid = ng[k];
            int32_t comp = (tid >= 0 && tid < tsize) ? lookup_table[tid] : pad_mapped;
            mixed[k] = static_cast<int64_t>(comp) * multipliers[k];
        }

        int h_idx = 0;
        for (int order = 2; order <= ngram_size; ++order) {
            int64_t mix = mixed[0];
            for (int off = 1; off < order; ++off) mix ^= mixed[off];
            for (int hh = 0; hh < heads_per_ngram; ++hh, ++h_idx) {
                int64_t mod = head_vocab_sizes[h_idx];
                int64_t hid = mix % mod;
                if (hid < 0) hid += mod;
                int64_t row = head_offsets[h_idx] + hid;
                float* dst = out_fp32 + static_cast<size_t>(t * H + h_idx) * D;

                if (storage_mode == 0) {
                    // Native BF16 + exact QAT per-vector FP8 E4M3FN round-trip!
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(h_data) + static_cast<size_t>(row) * D;
                    float amax = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        float v = h_bf16_to_f32(src[d]);
                        dst[d] = v;
                        float av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    float scale = std::max(amax, 1e-12f) / 448.0f;
                    float inv_sc = 1.0f / scale;
                    for (int d = 0; d < D; ++d) {
                        float qv = std::max(-448.0f, std::min(448.0f, dst[d] * inv_sc));
                        uint8_t fp8 = h_f32_to_fp8_e4m3(qv);
                        dst[d] = h_fp8_e4m3_to_f32(fp8) * scale;
                    }
                } else if (storage_mode == 1) {
                    // Lossless row-interleaved FP8 E4M3FN + FP32 scale (D + 4 = 100 B/row)
                    const uint8_t* rp = h_data + static_cast<size_t>(row) * (D + 4);
                    float scale = 0.0f;
                    std::memcpy(&scale, rp + D, 4);
                    for (int d = 0; d < D; ++d) dst[d] = h_fp8_e4m3_to_f32(rp[d]) * scale;
                } else {
                    // Compact row-interleaved FP4 E2M1 + per-32 UE8M0 (D/2 + D/32 = 51 B/row)
                    const int ng32 = D / 32;
                    const size_t rb = static_cast<size_t>(D / 2) + ng32;
                    const uint8_t* rp = h_data + static_cast<size_t>(row) * rb;
                    const uint8_t* sp = rp + (D / 2);
                    for (int g = 0; g < ng32; ++g) {
                        float sc = h_ue8m0_to_f32(sp[g]);
                        const uint8_t* gp = rp + g * 16;
                        float* dp = dst + g * 32;
                        for (int i = 0; i < 16; ++i) {
                            uint8_t b = gp[i];
                            dp[2 * i]     = h_fp4_e2m1_to_f32(b & 0xFu) * sc;
                            dp[2 * i + 1] = h_fp4_e2m1_to_f32(b >> 4)   * sc;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Scratch & Sequence State Memory Management
// ============================================================================

void Hy4ScratchGPU::allocate(const HyV4FlashConfig& cfg, int tp, int max_tok,
                             bool need_bf16_staging, int dev) {
    free_all(dev);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    max_tokens = max_tok;

    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int max_loc_h = std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads) / tp;
    const int dense_i_loc = cfg.intermediate_size / tp;
    const int engram_dim = cfg.engram_total_dim(); // 1536
    const int v_loc = align_up(cfg.vocab_size / tp + 128, 128);

    auto alloc = [](auto*& ptr, size_t count) {
        ROQ_HIP_CHECK(hipMalloc(&ptr, count * sizeof(*ptr)));
    };

    alloc(d_tokens,       max_tok);
    alloc(d_pos,          2);
    alloc(d_pos3,         3 * max_tok);
    alloc(d_hc_streams,   static_cast<size_t>(max_tok) * hc * H);
    alloc(d_hc_post,      static_cast<size_t>(max_tok) * hc);
    alloc(d_ihc_partials, static_cast<size_t>(8) * 9 * 8);
    alloc(d_x_sub,        static_cast<size_t>(max_tok) * H);
    alloc(d_sub_out,      static_cast<size_t>(max_tok) * H);

    alloc(d_engram_raw,   static_cast<size_t>(max_tok) * engram_dim);
    alloc(d_engram_norm,  static_cast<size_t>(max_tok) * engram_dim);
    alloc(d_engram_keys,  static_cast<size_t>(max_tok) * hc * H);
    alloc(d_engram_val,   static_cast<size_t>(max_tok) * H);
    alloc(d_ple_mask,     static_cast<size_t>(max_tok));
    alloc(d_engram_t1_all, static_cast<size_t>(4) * 64 * engram_dim);
    for (int s = 0; s < 4; ++s) d_engram_t1_slots[s] = d_engram_t1_all + static_cast<size_t>(s) * 64 * engram_dim;
    ROQ_HIP_CHECK(hipHostMalloc(&h_engram_pin, static_cast<size_t>(4) * std::max(max_tok, 64) * engram_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipHostMalloc(&h_io_pin, sizeof(Hy4DecodeIoPin)));
    std::memset(h_io_pin, 0, sizeof(Hy4DecodeIoPin));
    ROQ_HIP_CHECK(hipHostMalloc(&h_batch_pin, sizeof(Hy4BatchIoPin)));
    std::memset(h_batch_pin, 0, sizeof(Hy4BatchIoPin));

    alloc(d_q_resid,     static_cast<size_t>(max_tok) * cfg.q_lora_rank);
    alloc(d_q_full,      static_cast<size_t>(max_tok) * max_loc_h * cfg.qk_head_dim());
    alloc(d_q_nope,      static_cast<size_t>(max_tok) * max_loc_h * cfg.qk_nope_head_dim);
    alloc(d_q_rot,       static_cast<size_t>(max_tok) * max_loc_h * cfg.qk_rope_head_dim);
    alloc(d_q_abs,       static_cast<size_t>(max_tok) * max_loc_h * cfg.kv_lora_rank);
    alloc(d_kv_raw,      static_cast<size_t>(max_tok) * (cfg.kv_lora_rank + cfg.qk_rope_head_dim));
    alloc(d_ckv,         static_cast<size_t>(max_tok) * cfg.kv_lora_rank);
    alloc(d_krot,        static_cast<size_t>(max_tok) * cfg.qk_rope_head_dim);
    alloc(d_gate,        static_cast<size_t>(max_tok) * max_loc_h * cfg.v_head_dim);
    alloc(d_o_lat,       static_cast<size_t>(max_tok) * max_loc_h * cfg.kv_lora_rank);
    alloc(d_attn_out,    static_cast<size_t>(max_tok) * max_loc_h * cfg.v_head_dim);
    alloc(d_mla_split,   static_cast<size_t>(8) * max_loc_h * 8 * 514);

    alloc(d_ix_q,        static_cast<size_t>(max_tok) * cfg.index_n_heads * cfg.index_head_dim);
    alloc(d_ix_k,        static_cast<size_t>(max_tok) * cfg.index_head_dim);
    alloc(d_ix_w,        static_cast<size_t>(max_tok) * cfg.index_n_heads);
    alloc(d_topk_tokens, static_cast<size_t>(max_tok) * cfg.index_topk);
    ensure_ix_scores(max_tok, 4096, dev);

    alloc(d_dense_g,     static_cast<size_t>(max_tok) * dense_i_loc);
    alloc(d_dense_u,     static_cast<size_t>(max_tok) * dense_i_loc);
    alloc(d_router_sc,   static_cast<size_t>(max_tok) * cfg.n_routed_experts);
    alloc(d_router_ids,  static_cast<size_t>(max_tok) * cfg.num_experts_per_tok);
    alloc(d_router_w,    static_cast<size_t>(max_tok) * cfg.num_experts_per_tok);
    alloc(d_routed_in,   static_cast<size_t>(max_tok) * cfg.moe_hidden_size);
    alloc(d_routed_out,  static_cast<size_t>(max_tok) * cfg.moe_hidden_size);
    alloc(d_moe_mid,     static_cast<size_t>(max_tok) * cfg.num_experts_per_tok * cfg.moe_intermediate_size);
    alloc(d_shared_out,  static_cast<size_t>(max_tok) * H);

    if (need_bf16_staging) {
        size_t w13_e = static_cast<size_t>(2 * cfg.moe_intermediate_size) * cfg.moe_hidden_size;
        size_t w2_e  = static_cast<size_t>(cfg.moe_hidden_size) * cfg.moe_intermediate_size;
        alloc(d_st_w13,   static_cast<size_t>(kMaxStageExperts) * w13_e);
        alloc(d_st_w2,    static_cast<size_t>(kMaxStageExperts) * w2_e);
        alloc(d_st_remap, static_cast<size_t>(max_tok) * cfg.num_experts_per_tok);
        h_st_pin_cap = static_cast<size_t>(kMaxStageExperts) * (w13_e + w2_e) * 2;
        ROQ_HIP_CHECK(hipHostMalloc(&h_st_pin, h_st_pin_cap));
    }

    logits_rows_max = std::min(max_tok, 64);
    alloc(d_logits,      static_cast<size_t>(logits_rows_max) * v_loc);
    alloc(d_lm_blk_vals, static_cast<size_t>(64) * 2048);
    alloc(d_lm_blk_idx,  static_cast<size_t>(64) * 2048);
    alloc(d_argmax_val,  64);
    alloc(d_argmax_idx,  64);
    topk_sc.allocate(dev);
    alloc(d_v_inv_temp,      64);
    alloc(d_v_topk_blk_max,  static_cast<size_t>(64) * 64);
    alloc(d_v_topk_blk_sum,  static_cast<size_t>(64) * 64);
    alloc(d_v_topk_out_vals, static_cast<size_t>(64) * 64);
    alloc(d_v_topk_out_idx,  static_cast<size_t>(64) * 64);
    alloc(d_v_topk_out_max,  64);
    alloc(d_v_topk_out_sum,  64);

    // DFly2.1 Speculative Block-Drafting & Batched Verify Capture scratch (B = 1..8, T <= 64)
    const int n_prod = std::max(1, std::min(5, cfg.dfly_num_hidden_layers));
    const int qw     = std::max(1, cfg.dfly_query_width());
    const int dst_k  = cfg.dfly_draft_topk_stride();
    alloc(d_dfly_hidden,          static_cast<size_t>(64) * H);
    alloc(d_dfly_cat6144,         static_cast<size_t>(8) * 2 * H);
    alloc(d_dfly_fused,           static_cast<size_t>(8) * H);
    alloc(d_dfly_lc_g,            static_cast<size_t>(8) * std::max(1, cfg.dfly_logit_correction_intermediate_size));
    alloc(d_dfly_lc_u,            static_cast<size_t>(8) * std::max(1, cfg.dfly_logit_correction_intermediate_size));
    alloc(d_dfly_lc_low,          static_cast<size_t>(8) * std::max(256, cfg.dfly_logit_correction_rank));
    alloc(d_dfly_prev_emb,        static_cast<size_t>(8) * H);
    alloc(d_dfly_target_h_all,    static_cast<size_t>(64) * H);
    alloc(d_dfly_conf_prob,       8);
    alloc(d_dfly_verify_topk_all, static_cast<size_t>(n_prod) * 64 * cfg.index_topk);
    alloc(d_dfly_draft_topk_all,  static_cast<size_t>(n_prod) * 8 * qw * dst_k);
    for (int i = 0; i < 5; ++i) {
        d_dfly_verify_topk[i] = (i < n_prod) ? (d_dfly_verify_topk_all + static_cast<size_t>(i) * 64 * cfg.index_topk) : nullptr;
        d_dfly_draft_topk[i]  = (i < n_prod) ? (d_dfly_draft_topk_all  + static_cast<size_t>(i) * 8 * qw * dst_k) : nullptr;
    }

    // Batched decode / batched DFly2.1 pointer tables & per-sequence metadata
    alloc(d_b_seq_kv_pos,           Hy4BatchIoPin::kMaxB);
    alloc(d_b_seq_rope_pos,         Hy4BatchIoPin::kMaxB);
    alloc(d_b_seq_kv_cap,           Hy4BatchIoPin::kMaxB);
    alloc(d_b_seq_swa_cap,          Hy4BatchIoPin::kMaxB);
    alloc(d_b_seq_ix_cap,           Hy4BatchIoPin::kMaxB);
    alloc(d_b_new_pos,              Hy4BatchIoPin::kMaxB);
    alloc(d_b_ckv_fp8_ptrs,         Hy4BatchIoPin::kMaxLayers * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ckv_sc_ptrs,          Hy4BatchIoPin::kMaxLayers * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ckv_bf16_ptrs,        Hy4BatchIoPin::kMaxLayers * Hy4BatchIoPin::kMaxB);
    alloc(d_b_krot_ptrs,            Hy4BatchIoPin::kMaxLayers * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ix_kg_ptrs,           Hy4BatchIoPin::kMaxDsa * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ix_tk_ptrs,           Hy4BatchIoPin::kMaxDsa * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ix_tp_ptrs,           Hy4BatchIoPin::kMaxDsa * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ix_rk_ptrs,           Hy4BatchIoPin::kMaxDsa * Hy4BatchIoPin::kMaxB);
    alloc(d_b_ix_rp_ptrs,           Hy4BatchIoPin::kMaxDsa * Hy4BatchIoPin::kMaxB);
    alloc(d_b_dfly_target_h_ptrs,   Hy4BatchIoPin::kMaxSpecB);
    alloc(d_b_dfly_state_topk_ptrs, Hy4BatchIoPin::kMaxProd * Hy4BatchIoPin::kMaxSpecB);
}

void Hy4ScratchGPU::ensure_ix_scores(int rows, int max_groups, int dev) {
    int need_cap = std::max(4096, max_groups);
    if (d_ix_scores && ix_scores_rows >= rows && ix_scores_cap >= need_cap) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (d_ix_scores) { (void)hipFree(d_ix_scores); d_ix_scores = nullptr; }
    ix_scores_rows = std::max(rows, ix_scores_rows);
    ix_scores_cap  = need_cap;
    ROQ_HIP_CHECK(hipMalloc(&d_ix_scores, static_cast<size_t>(ix_scores_rows) * ix_scores_cap * sizeof(float)));
}

void Hy4ScratchGPU::free_all(int dev) {
    (void)hipSetDevice(dev);
    auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    ff(d_tokens); ff(d_pos); ff(d_pos3);
    ff(d_hc_streams); ff(d_hc_post); ff(d_ihc_partials); ff(d_x_sub); ff(d_sub_out);
    ff(d_engram_raw); ff(d_engram_norm); ff(d_engram_keys); ff(d_engram_val); ff(d_ple_mask);
    ff(d_engram_t1_all);
    for (int s = 0; s < 4; ++s) d_engram_t1_slots[s] = nullptr;
    if (h_engram_pin) { (void)hipHostFree(h_engram_pin); h_engram_pin = nullptr; }
    if (h_io_pin)     { (void)hipHostFree(h_io_pin);     h_io_pin     = nullptr; }
    if (h_batch_pin)  { (void)hipHostFree(h_batch_pin);  h_batch_pin  = nullptr; }
    ff(d_q_resid); ff(d_q_full); ff(d_q_nope); ff(d_q_rot); ff(d_q_abs);
    ff(d_kv_raw); ff(d_ckv); ff(d_krot); ff(d_gate); ff(d_o_lat); ff(d_attn_out); ff(d_mla_split);
    ff(d_ix_q); ff(d_ix_k); ff(d_ix_w); ff(d_ix_scores); ff(d_topk_tokens);
    ff(d_dense_g); ff(d_dense_u); ff(d_router_sc); ff(d_router_ids); ff(d_router_w);
    ff(d_routed_in); ff(d_routed_out); ff(d_moe_mid); ff(d_shared_out);
    ff(d_st_w13); ff(d_st_w2); ff(d_st_remap);
    if (h_st_pin) { (void)hipHostFree(h_st_pin); h_st_pin = nullptr; h_st_pin_cap = 0; }
    ff(d_logits); ff(d_lm_blk_vals); ff(d_lm_blk_idx); ff(d_argmax_val); ff(d_argmax_idx);
    topk_sc.free_all(dev);
    ff(d_v_inv_temp);
    ff(d_v_topk_blk_max); ff(d_v_topk_blk_sum); ff(d_v_topk_out_vals); ff(d_v_topk_out_idx);
    ff(d_v_topk_out_max); ff(d_v_topk_out_sum);
    ff(d_dfly_hidden); ff(d_dfly_cat6144); ff(d_dfly_fused);
    ff(d_dfly_lc_g); ff(d_dfly_lc_u); ff(d_dfly_lc_low); ff(d_dfly_prev_emb);
    ff(d_dfly_target_h_all); ff(d_dfly_conf_prob);
    ff(d_dfly_verify_topk_all); ff(d_dfly_draft_topk_all);
    for (int i = 0; i < 5; ++i) { d_dfly_verify_topk[i] = nullptr; d_dfly_draft_topk[i] = nullptr; }
    ff(d_b_seq_kv_pos); ff(d_b_seq_rope_pos); ff(d_b_seq_kv_cap); ff(d_b_seq_swa_cap); ff(d_b_seq_ix_cap); ff(d_b_new_pos);
    ff(d_b_ckv_fp8_ptrs); ff(d_b_ckv_sc_ptrs); ff(d_b_ckv_bf16_ptrs); ff(d_b_krot_ptrs);
    ff(d_b_ix_kg_ptrs); ff(d_b_ix_tk_ptrs); ff(d_b_ix_tp_ptrs); ff(d_b_ix_rk_ptrs); ff(d_b_ix_rp_ptrs);
    ff(d_b_dfly_target_h_ptrs); ff(d_b_dfly_state_topk_ptrs);
    max_tokens = ix_scores_rows = ix_scores_cap = logits_rows_max = 0;
}

void Hy4DFlyWeightsGPU::free_on(int dev) {
    if (!loaded && layers.empty()) return;
    (void)hipSetDevice(dev);
    auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    for (auto& dl : layers) {
        ff(dl.d_input_norm); ff(dl.d_post_attn_norm); ff(dl.d_q_a_norm); ff(dl.d_kv_a_norm); ff(dl.d_sinks);
        dl.q_a_proj.free_on(dev); dl.q_b_proj.free_on(dev); dl.kv_a_proj.free_on(dev);
        ff(dl.d_w_uk_t); ff(dl.d_w_uv);
        dl.gate_proj.free_on(dev); dl.o_proj.free_on(dev);
        ff(dl.d_post_attn_ln);
        dl.mlp_gate.free_on(dev); dl.mlp_up.free_on(dev); dl.mlp_down.free_on(dev);
    }
    layers.clear();
    ff(d_final_norm);
    ff(d_enorm); ff(d_hnorm); eh_proj.free_on(dev);
    ff(d_gate); ff(d_gate1); ff(d_gate2);
    ff(d_lc_hidden_norm); ff(d_lc_embed_norm);
    lc_gate.free_on(dev); lc_up.free_on(dev); lc_down.free_on(dev); lc_out_proj.free_on(dev);
    h_slot_scale.clear();
    ff(d_conf_w); ff(d_conf_b);
    has_lc = false;
    loaded = false;
}

void Hy4RankState::free_all() {
    (void)hipSetDevice(device_id);
    auto ff = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    tok_emb.free_on(device_id);
    ff(d_hc_head_fn); ff(d_hc_head_base); ff(d_hc_head_scale); ff(d_final_norm);
    lm_head.free_on(device_id);
    for (auto& L : layers) {
        if (L.engram.present) {
            ff(L.engram.d_head_norms); L.engram.value_proj.free_on(device_id); ff(L.engram.d_value_bias);
            L.engram.key_projs_cat.free_on(device_id); ff(L.engram.d_key_bias_cat);
            ff(L.engram.d_norm_key); ff(L.engram.d_norm_query);
            ff(L.engram.d_pre_gamma); ff(L.engram.d_hc_scales);
        }
        ff(L.d_hc_attn_fn); ff(L.d_hc_attn_base); ff(L.d_hc_attn_scale);
        ff(L.d_hc_mlp_fn);  ff(L.d_hc_mlp_base);  ff(L.d_hc_mlp_scale);
        ff(L.d_input_norm); ff(L.d_post_attn_norm); ff(L.d_q_a_norm); ff(L.d_kv_a_norm); ff(L.d_sinks);
        L.q_a_proj.free_on(device_id); L.q_b_proj.free_on(device_id); L.kv_a_proj.free_on(device_id);
        ff(L.d_w_uk_t); ff(L.d_w_uv);
        L.gate_proj.free_on(device_id); L.o_proj.free_on(device_id);
        L.ix_wq_b.free_on(device_id); L.ix_wk.free_on(device_id);
        ff(L.d_ix_tok_k_norm); ff(L.d_ix_w_val); ff(L.d_ix_w_gate); ff(L.d_ix_pos_bias); ff(L.d_ix_key_norm);
        L.ix_head_w_proj.free_on(device_id);
        ff(L.d_post_attn_ln); ff(L.d_post_mlp_norm);
        L.dense_gate.free_on(device_id); L.dense_up.free_on(device_id); L.dense_down.free_on(device_id);
        L.router_gate.free_on(device_id); ff(L.d_router_bias);
        L.pre_expert_proj.free_on(device_id); L.post_expert_proj.free_on(device_id);
        L.shared_gate.free_on(device_id); L.shared_up.free_on(device_id); L.shared_down.free_on(device_id);
        if (!L.experts_from_pool) {
            L.experts_w13.free_on(device_id);
            L.experts_w2.free_on(device_id);
        } else {
            L.experts_w13.d_ptr = nullptr;
            L.experts_w2.d_ptr  = nullptr;
        }
    }
    layers.clear();
    dfly.free_on(device_id);
    scratch.free_all(device_id);
    if (d_gtt_pool) { (void)hipHostFree(d_gtt_pool); d_gtt_pool = nullptr; }
    if (comm_stream) { (void)hipStreamDestroy(comm_stream); comm_stream = nullptr; }
    for (hipEvent_t ev : ovl_events) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ovl_events.clear();
    if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
    vram_bytes = gtt_bytes = 0;
}

static void alloc_latent_kv(Hy4LatentKVCache& kv, bool is_ring, bool use_fp8, int cap, int rank, int rdim, int dev) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    kv.is_ring = is_ring;
    kv.use_fp8 = use_fp8;
    kv.capacity = cap;
    kv.kv_lora_rank = rank;
    kv.rope_dim = rdim;
    if (use_fp8) {
        ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_fp8,   static_cast<size_t>(cap) * rank));
        ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_scale, static_cast<size_t>(cap) * (rank / 32)));
        kv.d_ckv_bf16 = nullptr;
    } else {
        ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_bf16,  static_cast<size_t>(cap) * rank * 2));
        kv.d_ckv_fp8 = nullptr; kv.d_ckv_scale = nullptr;
    }
    ROQ_HIP_CHECK(hipMalloc(&kv.d_krot_bf16, static_cast<size_t>(cap) * rdim * 2));
}

static void free_latent_kv(Hy4LatentKVCache& kv, int dev) {
    (void)hipSetDevice(dev);
    if (kv.d_ckv_fp8)   { (void)hipFree(kv.d_ckv_fp8);   kv.d_ckv_fp8 = nullptr; }
    if (kv.d_ckv_scale) { (void)hipFree(kv.d_ckv_scale); kv.d_ckv_scale = nullptr; }
    if (kv.d_ckv_bf16)  { (void)hipFree(kv.d_ckv_bf16);  kv.d_ckv_bf16 = nullptr; }
    if (kv.d_krot_bf16) { (void)hipFree(kv.d_krot_bf16); kv.d_krot_bf16 = nullptr; }
    kv.capacity = 0;
}

void HyV4FlashSequenceState::allocate(const HyV4FlashConfig& cfg, int tp, int max_ctx_tokens, KVCodec kvc) {
    free_all();
    tp_size        = tp;
    num_dsa        = cfg.num_dsa_layers();
    num_swa        = cfg.num_swa_layers();
    max_ctx        = std::min(max_ctx_tokens, cfg.max_position_embeddings);
    kv_capacity    = std::min(16384, max_ctx);
    kv_codec       = kvc;
    kv_lora_rank   = cfg.kv_lora_rank;
    rope_dim       = cfg.qk_rope_head_dim;
    sliding_window = cfg.sliding_window;
    index_head_dim = cfg.index_head_dim;
    index_kpool    = cfg.index_kpool;
    cur_pos        = 0;
    rope_delta     = 0;
    tok_history.clear();
    dfly_state_valid   = false;
    dfly_num_producers = std::max(1, std::min(5, cfg.dfly_num_hidden_layers));
    dfly_target_topk   = cfg.index_topk;
    hidden_size        = cfg.hidden_size;

    bool use_fp8 = (kvc != KVCodec::BF16);
    int swa_ring_cap = 1024; // >= 512 + 512 so prefill chunk T<=512 never overwrites causal window!
    int ix_cap = (kv_capacity + index_kpool - 1) / index_kpool;

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMalloc(&ranks[r].d_dfly_target_hidden, static_cast<size_t>(hidden_size) * sizeof(float)));
        ROQ_HIP_CHECK(hipMemset(ranks[r].d_dfly_target_hidden, 0, static_cast<size_t>(hidden_size) * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&ranks[r].d_dfly_state_topk_all, static_cast<size_t>(dfly_num_producers) * dfly_target_topk * sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMemset(ranks[r].d_dfly_state_topk_all, 0xFF, static_cast<size_t>(dfly_num_producers) * dfly_target_topk * sizeof(int32_t)));
        for (int i = 0; i < 5; ++i) {
            ranks[r].d_dfly_state_topk[i] = (i < dfly_num_producers)
                ? (ranks[r].d_dfly_state_topk_all + static_cast<size_t>(i) * dfly_target_topk) : nullptr;
        }
        ranks[r].swa_kv.resize(num_swa);
        for (int s = 0; s < num_swa; ++s) {
            alloc_latent_kv(ranks[r].swa_kv[s], true, use_fp8, swa_ring_cap, kv_lora_rank, rope_dim, r);
        }
        ranks[r].dsa_kv.resize(num_dsa);
        ranks[r].ix_k.resize(num_dsa);
        for (int d = 0; d < num_dsa; ++d) {
            alloc_latent_kv(ranks[r].dsa_kv[d], false, use_fp8, kv_capacity, kv_lora_rank, rope_dim, r);
            auto& ix = ranks[r].ix_k[d];
            ix.capacity_groups = ix_cap;
            ix.head_dim = index_head_dim;
            ix.group_size = index_kpool;
            ROQ_HIP_CHECK(hipMalloc(&ix.d_k_groups,    static_cast<size_t>(ix_cap) * index_head_dim * 2));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_tail_keys,   static_cast<size_t>(4) * index_head_dim * sizeof(float)));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_tail_pos3,   3 * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_recent_keys, static_cast<size_t>(16) * index_head_dim * sizeof(float)));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_recent_pos3, static_cast<size_t>(16) * 3 * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemset(ix.d_tail_keys,   0, static_cast<size_t>(4) * index_head_dim * sizeof(float)));
            ROQ_HIP_CHECK(hipMemset(ix.d_tail_pos3,   0, 3 * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemset(ix.d_recent_keys, 0, static_cast<size_t>(16) * index_head_dim * sizeof(float)));
            ROQ_HIP_CHECK(hipMemset(ix.d_recent_pos3, 0, static_cast<size_t>(16) * 3 * sizeof(int32_t)));
        }
    }
}

void HyV4FlashSequenceState::reset_state() {
    cur_pos = 0;
    rope_delta = 0;
    tok_history.clear();
    dfly_state_valid = false;
    for (int r = 0; r < tp_size; ++r) {
        (void)hipSetDevice(r);
        for (auto& ix : ranks[r].ix_k) {
            if (ix.d_tail_keys) (void)hipMemset(ix.d_tail_keys, 0, static_cast<size_t>(4) * index_head_dim * sizeof(float));
            if (ix.d_tail_pos3) (void)hipMemset(ix.d_tail_pos3, 0, 3 * sizeof(int32_t));
        }
    }
}

bool HyV4FlashSequenceState::ensure_capacity(int needed_tokens) {
    if (needed_tokens <= kv_capacity) return true;
    if (needed_tokens > max_ctx) return false;
    int new_cap = kv_capacity;
    while (new_cap < needed_tokens) {
        new_cap = std::min(max_ctx, new_cap * 2);
    }
    int new_ix_cap = (new_cap + index_kpool - 1) / index_kpool;
    int used_g = cur_pos / index_kpool;
    bool use_fp8 = (kv_codec != KVCodec::BF16);

    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (int d = 0; d < num_dsa; ++d) {
            Hy4LatentKVCache nkv;
            alloc_latent_kv(nkv, false, use_fp8, new_cap, kv_lora_rank, rope_dim, r);
            auto& okv = ranks[r].dsa_kv[d];
            if (cur_pos > 0) {
                if (use_fp8) {
                    ROQ_HIP_CHECK(hipMemcpy(nkv.d_ckv_fp8, okv.d_ckv_fp8, static_cast<size_t>(cur_pos) * kv_lora_rank, hipMemcpyDeviceToDevice));
                    ROQ_HIP_CHECK(hipMemcpy(nkv.d_ckv_scale, okv.d_ckv_scale, static_cast<size_t>(cur_pos) * (kv_lora_rank / 32), hipMemcpyDeviceToDevice));
                } else {
                    ROQ_HIP_CHECK(hipMemcpy(nkv.d_ckv_bf16, okv.d_ckv_bf16, static_cast<size_t>(cur_pos) * kv_lora_rank * 2, hipMemcpyDeviceToDevice));
                }
                ROQ_HIP_CHECK(hipMemcpy(nkv.d_krot_bf16, okv.d_krot_bf16, static_cast<size_t>(cur_pos) * rope_dim * 2, hipMemcpyDeviceToDevice));
            }
            free_latent_kv(okv, r);
            okv = nkv;

            auto& ix = ranks[r].ix_k[d];
            uint16_t* n_kg = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&n_kg, static_cast<size_t>(new_ix_cap) * index_head_dim * 2));
            if (used_g > 0) {
                ROQ_HIP_CHECK(hipMemcpy(n_kg, ix.d_k_groups, static_cast<size_t>(used_g) * index_head_dim * 2, hipMemcpyDeviceToDevice));
            }
            (void)hipFree(ix.d_k_groups);
            ix.d_k_groups = n_kg;
            ix.capacity_groups = new_ix_cap;
        }
    }
    kv_capacity = new_cap;
    return true;
}

void HyV4FlashSequenceState::free_all() {
    for (int r = 0; r < tp_size; ++r) {
        (void)hipSetDevice(r);
        for (auto& kv : ranks[r].swa_kv) free_latent_kv(kv, r);
        for (auto& kv : ranks[r].dsa_kv) free_latent_kv(kv, r);
        for (auto& ix : ranks[r].ix_k) {
            if (ix.d_k_groups)    { (void)hipFree(ix.d_k_groups);    ix.d_k_groups    = nullptr; }
            if (ix.d_tail_keys)   { (void)hipFree(ix.d_tail_keys);   ix.d_tail_keys   = nullptr; }
            if (ix.d_tail_pos3)   { (void)hipFree(ix.d_tail_pos3);   ix.d_tail_pos3   = nullptr; }
            if (ix.d_recent_keys) { (void)hipFree(ix.d_recent_keys); ix.d_recent_keys = nullptr; }
            if (ix.d_recent_pos3) { (void)hipFree(ix.d_recent_pos3); ix.d_recent_pos3 = nullptr; }
        }
        ranks[r].swa_kv.clear();
        ranks[r].dsa_kv.clear();
        ranks[r].ix_k.clear();
        if (ranks[r].d_dfly_target_hidden)  { (void)hipFree(ranks[r].d_dfly_target_hidden);  ranks[r].d_dfly_target_hidden  = nullptr; }
        if (ranks[r].d_dfly_state_topk_all) { (void)hipFree(ranks[r].d_dfly_state_topk_all); ranks[r].d_dfly_state_topk_all = nullptr; }
        for (int i = 0; i < 5; ++i) ranks[r].d_dfly_state_topk[i] = nullptr;
    }
    cur_pos = 0;
    kv_capacity = 0;
    dfly_state_valid = false;
    tok_history.clear();
}

void HyV4FlashSequenceState::debug_populate_to_pos(int pos) {
    if (!ensure_capacity(pos + 64)) {
        throw std::runtime_error("HyV4FlashSequenceState::debug_populate_to_pos OOM at pos=" + std::to_string(pos));
    }
    cur_pos = pos;
    tok_history.assign(pos, 1);
}

// ============================================================================
// 3. 27-Layer SigLIP2-adapted ViT Vision Encoder (`vit.*`)
// ============================================================================

void Hy4VisionEncoder::free_all() {
    if (!loaded_) return;
    (void)hipSetDevice(device_id_);
    auto ff = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    patch_embed_.free_on(device_id_);
    ff(d_patch_bias_); ff(d_pos_embed_);
    for (auto& b : blocks_) {
        ff(b.d_ln1_w); ff(b.d_ln1_b);
        b.q_w.free_on(device_id_); b.k_w.free_on(device_id_);
        b.v_w.free_on(device_id_); b.o_w.free_on(device_id_);
        ff(b.d_q_b); ff(b.d_k_b); ff(b.d_v_b); ff(b.d_o_b);
        ff(b.d_ln2_w); ff(b.d_ln2_b);
        b.fc1_w.free_on(device_id_); b.fc2_w.free_on(device_id_);
        ff(b.d_fc1_b); ff(b.d_fc2_b);
    }
    blocks_.clear();
    ff(d_perc_norm_);
    perc_conv_.free_on(device_id_); ff(d_perc_b0_);
    perc_out_.free_on(device_id_);  ff(d_perc_b2_);
    ff(d_img_newline_);
    vram_bytes_ = 0;
    loaded_ = false;
}

bool Hy4VisionEncoder::load_from_roq(const RoqReader& reader, const HyV4FlashConfig& cfg, int device_id) {
    free_all();
    if (!reader.find_tensor("vit.embeddings.patch_embedding.weight") ||
        !reader.find_tensor("vit.perceive.proj.2.weight")) return false;
    device_id_ = device_id;
    cfg_ = cfg;
    const int D = cfg_.vit_hidden_size;
    const int P = cfg_.vit_patch_size;
    const int M = cfg_.vit_spatial_merge_size;

    DualGpuAsyncUploader uploader(1, 4, 16ULL * 1024 * 1024);
    std::vector<DirectGpuTransfer> direct_xfers;
    struct VitCpuTask {
        const TensorEntry* te = nullptr;
        bool is_f32 = false;
        void* d_dst = nullptr;
        int rows = 0, cols = 0;
        Codec codec = Codec::FP32;
        bool needs_soa = false;
    };
    std::vector<VitCpuTask> cpu_tasks;
    std::vector<PrefetchJob> cpu_jobs;

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    auto plan_f32 = [&](const std::string& name) -> float* {
        const auto* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Hy4Vision missing tensor in .roq: " + name);
        size_t n = 1;
        for (uint32_t d = 0; d < e->ndims; ++d) n *= e->shape[d];
        float* d_ptr = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_ptr, n * sizeof(float)));
        vram_bytes_ += n * sizeof(float);
        if (static_cast<Codec>(e->codec) == Codec::FP32) {
            direct_xfers.push_back({e->data_offset, n * sizeof(float), d_ptr, nullptr, device_id, device_id, false, false});
        } else {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            cpu_tasks.push_back({e, true, d_ptr, static_cast<int>(n), 1, static_cast<Codec>(e->codec), false});
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        }
        return d_ptr;
    };

    auto plan_mat = [&](const std::string& name, int ov_r = 0, int ov_c = 0) -> DeviceMatrix {
        const auto* e = reader.find_tensor(name);
        if (!e) throw std::runtime_error("Hy4Vision missing matrix in .roq: " + name);
        int rows = (ov_r > 0) ? ov_r : static_cast<int>(e->shape[0]);
        int cols = (ov_c > 0) ? ov_c : static_cast<int>(e->shape[1]);
        Codec c = static_cast<Codec>(e->codec);
        DeviceMatrix m;
        m.rows = rows; m.cols = cols; m.codec = c;
        m.hadamard_seed = e->hadamard_seed;
        m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
        m.bytes = e->data_bytes;
        m.is_soa = codec_supports_soa(c) && (cols % 128 == 0);
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        vram_bytes_ += m.bytes;
        if (m.is_soa) {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            cpu_tasks.push_back({e, false, m.d_ptr, rows, cols, c, true});
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        } else {
            direct_xfers.push_back({e->data_offset, e->data_bytes, m.d_ptr, nullptr, device_id, device_id, false, false});
        }
        return m;
    };

    patch_embed_  = plan_mat("vit.embeddings.patch_embedding.weight", D, 3 * P * P);
    d_patch_bias_ = plan_f32("vit.embeddings.patch_embedding.bias");
    d_pos_embed_  = plan_f32("vit.embeddings.position_embedding.weight");

    blocks_.resize(cfg_.vit_depth);
    for (int i = 0; i < cfg_.vit_depth; ++i) {
        std::string p = "vit.layers." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_ln1_w = plan_f32(p + "input_layernorm.weight");
        b.d_ln1_b = plan_f32(p + "input_layernorm.bias");
        b.q_w     = plan_mat(p + "self_attn.q_proj.weight");
        b.k_w     = plan_mat(p + "self_attn.k_proj.weight");
        b.v_w     = plan_mat(p + "self_attn.v_proj.weight");
        b.o_w     = plan_mat(p + "self_attn.o_proj.weight");
        b.d_q_b   = plan_f32(p + "self_attn.q_proj.bias");
        b.d_k_b   = plan_f32(p + "self_attn.k_proj.bias");
        b.d_v_b   = plan_f32(p + "self_attn.v_proj.bias");
        b.d_o_b   = plan_f32(p + "self_attn.o_proj.bias");
        b.d_ln2_w = plan_f32(p + "post_attention_layernorm.weight");
        b.d_ln2_b = plan_f32(p + "post_attention_layernorm.bias");
        b.fc1_w   = plan_mat(p + "mlp.dense_h_to_4h.weight");
        b.fc2_w   = plan_mat(p + "mlp.dense_4h_to_h.weight");
        b.d_fc1_b = plan_f32(p + "mlp.dense_h_to_4h.bias");
        b.d_fc2_b = plan_f32(p + "mlp.dense_4h_to_h.bias");
    }

    d_perc_norm_   = plan_f32("vit.perceive.norm.weight");
    perc_conv_     = plan_mat("vit.perceive.proj.0.weight", D * M * M, D * M * M);
    d_perc_b0_     = plan_f32("vit.perceive.proj.0.bias");
    perc_out_      = plan_mat("vit.perceive.proj.2.weight", cfg_.vit_out_hidden_size, D * M * M);
    d_perc_b2_     = plan_f32("vit.perceive.proj.2.bias");
    d_img_newline_ = plan_f32("vit.perceive.image_newline");

    if (!direct_xfers.empty()) {
        uploader.stream_batch(reader.fast_io(), std::move(direct_xfers));
    }
    if (!cpu_jobs.empty()) {
        RoqPrefetchPipeline::run(reader.fast_io(), std::move(cpu_jobs),
            [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                const auto& t = cpu_tasks[j.tag];
                if (t.is_f32) {
                    size_t n = static_cast<size_t>(t.rows);
                    std::vector<float> tmp(n);
                    const uint16_t* b = reinterpret_cast<const uint16_t*>(data);
                    for (size_t k = 0; k < n; ++k) tmp[k] = h_bf16_to_f32(b[k]);
                    uploader.upload_host_async(device_id, t.d_dst, tmp.data(), n * sizeof(float));
                } else if (t.needs_soa) {
                    std::vector<uint8_t> soa(bytes);
                    std::memcpy(soa.data(), data, bytes);
                    repack_matrix_aos_to_soa(soa.data(), t.rows, t.cols, t.codec);
                    uploader.upload_host_async(device_id, t.d_dst, soa.data(), bytes);
                }
            }, 128ULL * 1024 * 1024, true);
        uploader.sync_all();
    }

    loaded_ = true;
    printf("[Hy4Vision] Loaded %dL SigLIP2 ViT from .roq on GPU %d (VRAM=%.2f GB)\n",
           cfg_.vit_depth, device_id, vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

bool Hy4VisionEncoder::load_from_safetensors(const SafeTensorsDir& st, const HyV4FlashConfig& cfg,
                                             int device_id, bool quantize_fp8m) {
    free_all();
    if (!st.has_tensor("vit.embeddings.patch_embedding.weight") ||
        !st.has_tensor("vit.perceive.proj.2.weight")) return false;
    device_id_ = device_id;
    cfg_ = cfg;
    const int D = cfg_.vit_hidden_size;
    const int P = cfg_.vit_patch_size;
    const int M = cfg_.vit_spatial_merge_size;

    auto load_mat = [&](const std::string& name, bool q_ok, int ov_r = 0, int ov_c = 0) -> DeviceMatrix {
        const auto& ti = st.info(name);
        int rows = (ov_r > 0) ? ov_r : static_cast<int>(ti.shape[0]);
        int cols = (ov_c > 0) ? ov_c : static_cast<int>(ti.shape[1]);
        ROQ_HIP_CHECK(hipSetDevice(device_id));
        DeviceMatrix m;
        m.rows = rows; m.cols = cols;
        if (quantize_fp8m && q_ok && (cols % 128 == 0)) {
            auto fp = st.read_as_fp32(name);
            DeviceCodebooks empty_cb{};
            auto pay = quantize_matrix_gpu(fp.data(), nullptr, rows, cols, Codec::ROQ_FP8M, 0, empty_cb, device_id);
            repack_matrix_aos_to_soa(pay.data(), rows, cols, Codec::ROQ_FP8M);
            m.codec = Codec::ROQ_FP8M;
            m.is_soa = true;
            m.bytes = pay.size();
            ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
            ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, pay.data(), m.bytes, hipMemcpyHostToDevice));
        } else {
            auto bf = st.read_as_bf16(name);
            m.codec = Codec::BF16;
            m.bytes = bf.size() * 2;
            ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
            ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, bf.data(), m.bytes, hipMemcpyHostToDevice));
        }
        vram_bytes_ += m.bytes;
        return m;
    };

    patch_embed_  = load_mat("vit.embeddings.patch_embedding.weight", false, D, 3 * P * P);
    d_patch_bias_ = upload_f32_vec(st.read_as_fp32("vit.embeddings.patch_embedding.bias"), device_id, vram_bytes_);
    d_pos_embed_  = upload_f32_vec(st.read_as_fp32("vit.embeddings.position_embedding.weight"), device_id, vram_bytes_);

    blocks_.resize(cfg_.vit_depth);
    for (int i = 0; i < cfg_.vit_depth; ++i) {
        std::string p = "vit.layers." + std::to_string(i) + ".";
        auto& b = blocks_[i];
        b.d_ln1_w = upload_f32_vec(st.read_as_fp32(p + "input_layernorm.weight"), device_id, vram_bytes_);
        b.d_ln1_b = upload_f32_vec(st.read_as_fp32(p + "input_layernorm.bias"), device_id, vram_bytes_);
        b.q_w     = load_mat(p + "self_attn.q_proj.weight", true);
        b.k_w     = load_mat(p + "self_attn.k_proj.weight", true);
        b.v_w     = load_mat(p + "self_attn.v_proj.weight", true);
        b.o_w     = load_mat(p + "self_attn.o_proj.weight", true);
        b.d_q_b   = upload_f32_vec(st.read_as_fp32(p + "self_attn.q_proj.bias"), device_id, vram_bytes_);
        b.d_k_b   = upload_f32_vec(st.read_as_fp32(p + "self_attn.k_proj.bias"), device_id, vram_bytes_);
        b.d_v_b   = upload_f32_vec(st.read_as_fp32(p + "self_attn.v_proj.bias"), device_id, vram_bytes_);
        b.d_o_b   = upload_f32_vec(st.read_as_fp32(p + "self_attn.o_proj.bias"), device_id, vram_bytes_);
        b.d_ln2_w = upload_f32_vec(st.read_as_fp32(p + "post_attention_layernorm.weight"), device_id, vram_bytes_);
        b.d_ln2_b = upload_f32_vec(st.read_as_fp32(p + "post_attention_layernorm.bias"), device_id, vram_bytes_);
        b.fc1_w   = load_mat(p + "mlp.dense_h_to_4h.weight", true);
        b.fc2_w   = load_mat(p + "mlp.dense_4h_to_h.weight", false); // 4304 not % 128 -> BF16
        b.d_fc1_b = upload_f32_vec(st.read_as_fp32(p + "mlp.dense_h_to_4h.bias"), device_id, vram_bytes_);
        b.d_fc2_b = upload_f32_vec(st.read_as_fp32(p + "mlp.dense_4h_to_h.bias"), device_id, vram_bytes_);
    }

    d_perc_norm_   = upload_f32_vec(st.read_as_fp32("vit.perceive.norm.weight"), device_id, vram_bytes_);
    perc_conv_     = load_mat("vit.perceive.proj.0.weight", true, D * M * M, D * M * M);
    d_perc_b0_     = upload_f32_vec(st.read_as_fp32("vit.perceive.proj.0.bias"), device_id, vram_bytes_);
    perc_out_      = load_mat("vit.perceive.proj.2.weight", true, cfg_.vit_out_hidden_size, D * M * M);
    d_perc_b2_     = upload_f32_vec(st.read_as_fp32("vit.perceive.proj.2.bias"), device_id, vram_bytes_);
    d_img_newline_ = upload_f32_vec(st.read_as_fp32("vit.perceive.image_newline"), device_id, vram_bytes_);

    loaded_ = true;
    printf("[Hy4Vision] Attached %dL SigLIP2 ViT on GPU %d (VRAM=%.2f GB)\n",
           cfg_.vit_depth, device_id, vram_bytes_ / 1e9);
    fflush(stdout);
    return true;
}

void Hy4VisionEncoder::encode_frames(const std::vector<RgbImage>& frames,
                                     const DeviceCodebooks& cb,
                                     std::vector<float>& out_embeds,
                                     int& out_t, int& out_gh, int& out_gw,
                                     hipStream_t stream) const {
    if (!loaded_ || frames.empty()) throw std::runtime_error("Hy4VisionEncoder::encode_frames invalid state");
    ROQ_HIP_CHECK(hipSetDevice(device_id_));

    const int P = cfg_.vit_patch_size;         // 16
    const int M = cfg_.vit_spatial_merge_size; // 2
    const int D = cfg_.vit_hidden_size;        // 1152
    const int I = cfg_.vit_intermediate_size;  // 4304
    const int n_h = cfg_.vit_num_heads;        // 16
    const int hd = D / n_h;                    // 72
    const int out_H = cfg_.vit_out_hidden_size;// 3072
    const int pos_edge = cfg_.vit_max_image_size / P; // 128

    ImageSpec spec{4096, frames.size() > 1 ? 512 * 512 : 1024 * 1024, P * M, 2048, false};
    RgbImage f0 = adjust_image_for_model(frames[0], spec);
    const int H_img = f0.height;
    const int W_img = f0.width;
    const int T_grid = static_cast<int>(frames.size());
    const int gh = H_img / P;
    const int gw = W_img / P;
    const int mh = gh / M;
    const int mw = gw / M;
    const int N_p = T_grid * gh * gw;
    const int N_m = T_grid * mh * mw;
    const int N_out = T_grid * mh * (mw + 1);
    out_t = T_grid; out_gh = gh; out_gw = gw;

    std::vector<uint8_t> flat_rgb(static_cast<size_t>(T_grid) * H_img * W_img * 3);
    std::memcpy(flat_rgb.data(), f0.rgb.data(), f0.rgb.size());
    auto resize_rgb_exact = [](const RgbImage& src, int dw, int dh) -> RgbImage {
        RgbImage dst;
        dst.width = dw;
        dst.height = dh;
        dst.rgb.resize(static_cast<size_t>(dw) * dh * 3);
        const float sy = static_cast<float>(src.height) / static_cast<float>(dh);
        const float sx = static_cast<float>(src.width)  / static_cast<float>(dw);
        for (int y = 0; y < dh; ++y) {
            float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src.height - 1));
            int y0 = static_cast<int>(std::floor(fy));
            int y1 = std::min(y0 + 1, src.height - 1);
            float wy = fy - y0;
            for (int x = 0; x < dw; ++x) {
                float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src.width - 1));
                int x0 = static_cast<int>(std::floor(fx));
                int x1 = std::min(x0 + 1, src.width - 1);
                float wx = fx - x0;
                const uint8_t* p00 = src.rgb.data() + (static_cast<size_t>(y0) * src.width + x0) * 3;
                const uint8_t* p01 = src.rgb.data() + (static_cast<size_t>(y0) * src.width + x1) * 3;
                const uint8_t* p10 = src.rgb.data() + (static_cast<size_t>(y1) * src.width + x0) * 3;
                const uint8_t* p11 = src.rgb.data() + (static_cast<size_t>(y1) * src.width + x1) * 3;
                uint8_t* out = dst.rgb.data() + (static_cast<size_t>(y) * dw + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    float v = (1.0f - wy) * ((1.0f - wx) * p00[c] + wx * p01[c])
                            + wy * ((1.0f - wx) * p10[c] + wx * p11[c]);
                    out[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
                }
            }
        }
        return dst;
    };
    for (int f = 1; f < T_grid; ++f) {
        RgbImage fi = (frames[f].width == W_img && frames[f].height == H_img)
                          ? frames[f] : resize_rgb_exact(frames[f], W_img, H_img);
        std::memcpy(flat_rgb.data() + static_cast<size_t>(f) * H_img * W_img * 3, fi.rgb.data(), fi.rgb.size());
    }

    uint8_t* d_rgb = nullptr;
    float *d_patches = nullptr, *d_h = nullptr, *d_norm = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_qt = nullptr, *d_kt = nullptr, *d_vt = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_fc1 = nullptr;
    float *d_unfold = nullptr, *d_p0 = nullptr, *d_p2 = nullptr, *d_final = nullptr;

    auto alc = [](auto*& p, size_t n) { ROQ_HIP_CHECK(hipMalloc(&p, n * sizeof(*p))); };
    alc(d_rgb,     flat_rgb.size());
    alc(d_patches, static_cast<size_t>(N_p) * 3 * P * P);
    alc(d_h,       static_cast<size_t>(N_p) * D);
    alc(d_norm,    static_cast<size_t>(N_p) * D);
    alc(d_q,       static_cast<size_t>(N_p) * D);
    alc(d_k,       static_cast<size_t>(N_p) * D);
    alc(d_v,       static_cast<size_t>(N_p) * D);
    alc(d_qt,      static_cast<size_t>(N_p) * D);
    alc(d_kt,      static_cast<size_t>(N_p) * D);
    alc(d_vt,      static_cast<size_t>(N_p) * D);
    alc(d_attn,    static_cast<size_t>(N_p) * D);
    alc(d_proj,    static_cast<size_t>(N_p) * D);
    alc(d_fc1,     static_cast<size_t>(N_p) * I);
    alc(d_unfold,  static_cast<size_t>(N_m) * D * M * M);
    alc(d_p0,      static_cast<size_t>(N_m) * D * M * M);
    alc(d_p2,      static_cast<size_t>(N_m) * out_H);
    alc(d_final,   static_cast<size_t>(N_out) * out_H);

    ROQ_HIP_CHECK(hipMemcpyAsync(d_rgb, flat_rgb.data(), flat_rgb.size(), hipMemcpyHostToDevice, stream));

    // 1. Patch extract (mean=0.5, std=0.5 -> inv_std=2.0) + patch Conv2d + bias + bilinear pos_embed
    launch_mm_extract_patches_chw(d_rgb, d_patches, T_grid, T_grid, H_img, W_img, gh, gw, P, 1,
                                  0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, stream);
    run_vit_linear(patch_embed_, d_patches, d_h, nullptr, N_p, cb, stream);
    launch_mm_bias_act_residual(d_h, d_patch_bias_, d_h, N_p, D, 0, stream);
    launch_hy4_vit_pos_embed_add(d_h, d_pos_embed_, T_grid, gh, gw, pos_edge, D, stream);

    // 2. 27 ViT Blocks (Pre-LayerNorm + Bidirectional Attention (no RoPE!) + GELU MLP)
    for (int i = 0; i < cfg_.vit_depth; ++i) {
        const auto& b = blocks_[i];
        launch_mm_layernorm(d_h, b.d_ln1_w, b.d_ln1_b, d_norm, N_p, D, cfg_.vit_rms_eps, stream);
        run_vit_linear(b.q_w, d_norm, d_q, nullptr, N_p, cb, stream);
        run_vit_linear(b.k_w, d_norm, d_k, nullptr, N_p, cb, stream);
        run_vit_linear(b.v_w, d_norm, d_v, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_q, b.d_q_b, d_q, N_p, D, 0, stream);
        launch_mm_bias_act_residual(d_k, b.d_k_b, d_k, N_p, D, 0, stream);
        launch_mm_bias_act_residual(d_v, b.d_v_b, d_v, N_p, D, 0, stream);
        // Transpose [N_p, n_h, hd] -> [n_h, N_p, hd] without RoPE using theta=0 sentinel? No, transpose cleanly on host/kernel!
        // Use launch_mm_2d_rope_qkv with rope_theta? Wait: no RoPE in HYV4VLVisionAttention!
        // Use a lightweight direct transpose via launch_mm_spatial_unfold? Better: copy per-frame transpose via simple kernel or loop?
        // Actually, launch_mm_flash_attn takes [n_h, N_p, hd]! Let's transpose [N_p, n_h, hd] -> [n_h, N_p, hd] cleanly via hipMemcpy2D? No, N_p can be 1024; let's use a 1-line helper!
        // Wait: we can use launch_mm_2d_rope_qkv? No, that applies RoPE! Let's check: does Hy4Vision need a tiny transpose helper?
        // Even better: let's add a tiny transpose in launch_mm_flash_attn or right here? We can't launch a __global__ from a .cpp file!
        // Wait: hipMemcpy2DAsync per head (n_h = 16 heads only!) is literally 16 async DMA copies on GPU!
        // Source: [N_p, n_h * hd] (src_pitch = D * 4, width = hd * 4, height = N_p), Dst: [n_h, N_p, hd] (dst_pitch = hd * 4)!
        // 16 async GPU DMA ops -> ZERO custom kernel needed, 100% exact!
        for (int h = 0; h < n_h; ++h) {
            ROQ_HIP_CHECK(hipMemcpy2DAsync(d_qt + static_cast<size_t>(h) * N_p * hd, hd * sizeof(float),
                                           d_q + h * hd, D * sizeof(float), hd * sizeof(float), N_p,
                                           hipMemcpyDeviceToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpy2DAsync(d_kt + static_cast<size_t>(h) * N_p * hd, hd * sizeof(float),
                                           d_k + h * hd, D * sizeof(float), hd * sizeof(float), N_p,
                                           hipMemcpyDeviceToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpy2DAsync(d_vt + static_cast<size_t>(h) * N_p * hd, hd * sizeof(float),
                                           d_v + h * hd, D * sizeof(float), hd * sizeof(float), N_p,
                                           hipMemcpyDeviceToDevice, stream));
        }
        launch_mm_flash_attn(d_qt, d_kt, d_vt, d_attn, T_grid, gh, gw, n_h, hd, 0, stream);
        run_vit_linear(b.o_w, d_attn, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, b.d_o_b, d_h, N_p, D, 3, stream);

        launch_mm_layernorm(d_h, b.d_ln2_w, b.d_ln2_b, d_norm, N_p, D, cfg_.vit_rms_eps, stream);
        run_vit_linear(b.fc1_w, d_norm, d_fc1, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_fc1, b.d_fc1_b, d_fc1, N_p, I, 2, stream); // exact erf GELU!
        run_vit_linear(b.fc2_w, d_fc1, d_proj, nullptr, N_p, cb, stream);
        launch_mm_bias_act_residual(d_proj, b.d_fc2_b, d_h, N_p, D, 3, stream);
    }

    // 3. Patch Merger (`vit.perceive`): RMSNorm -> 2x2 Conv2d unfold -> proj.0 + GELU -> proj.2 -> append image_newline
    launch_mm_rmsnorm(d_h, d_perc_norm_, d_norm, N_p, D, cfg_.vit_rms_eps, stream);
    launch_mm_spatial_unfold(d_norm, d_unfold, T_grid, gh, gw, D, M, stream);
    run_vit_linear(perc_conv_, d_unfold, d_p0, nullptr, N_m, cb, stream);
    launch_mm_bias_act_residual(d_p0, d_perc_b0_, d_p0, N_m, D * M * M, 2, stream); // exact GELU
    run_vit_linear(perc_out_, d_p0, d_p2, nullptr, N_m, cb, stream);
    launch_mm_bias_act_residual(d_p2, d_perc_b2_, d_p2, N_m, out_H, 0, stream);
    launch_hy4_vit_append_newline(d_p2, d_img_newline_, d_final, T_grid, mh, mw, out_H, stream);

    out_embeds.resize(static_cast<size_t>(N_out) * out_H);
    ROQ_HIP_CHECK(hipMemcpyAsync(out_embeds.data(), d_final, out_embeds.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    (void)hipFree(d_rgb); (void)hipFree(d_patches); (void)hipFree(d_h); (void)hipFree(d_norm);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_qt); (void)hipFree(d_kt); (void)hipFree(d_vt);
    (void)hipFree(d_attn); (void)hipFree(d_proj); (void)hipFree(d_fc1);
    (void)hipFree(d_unfold); (void)hipFree(d_p0); (void)hipFree(d_p2); (void)hipFree(d_final);
}

// ============================================================================
// 4. HyV4FlashEngine Loaders (.roq & --bf16-ref SafeTensors)
// ============================================================================

void HyV4FlashEngine::free_all() {
    destroy_decode_graphs();
    lora_reg_.clear_all();
    tp2_runner_.stop();
    if (tp_size_ == 2) comm_.destroy();
    vision_.free_all();
    for (int r = 0; r < 2; ++r) {
        if (ranks_[r].stream != nullptr || !ranks_[r].layers.empty()) ranks_[r].free_all();
        dev_cb_[r].free(r);
    }
    engram_tables_.clear();
    roq_reader_.reset();
    st_ref_.reset();
    has_mtp_ = false;
    loaded_ = false;
}

bool HyV4FlashEngine::load_dfly_from_roq() {
    if (!roq_reader_ || !cfg_.dfly_enabled) return false;
    if (!roq_reader_->find_tensor("model.dfly_layers.final_norm.weight") ||
        !roq_reader_->find_tensor("model.dfly_layers.0.self_attn.q_a_proj.weight")) {
        return false;
    }
    const int n_dfly = cfg_.dfly_num_hidden_layers;
    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& df = rs.dfly;
        df.free_on(r);
        size_t before_vram = rs.vram_bytes;

        df.layers.resize(n_dfly);
        const int n_heads = cfg_.num_attention_heads; // 32
        const int loc_h   = n_heads / tp_size_;       // 16
        const int h_start = r * loc_h;
        const int i_loc   = cfg_.dfly_intermediate_size / tp_size_; // 4608
        const int i_start = r * i_loc;

        for (int i = 0; i < n_dfly; ++i) {
            auto& dl = df.layers[i];
            dl.layer_id        = i;
            int tl             = (i < static_cast<int>(cfg_.dfly_target_kv_layers.size()))
                                     ? cfg_.dfly_target_kv_layers[i] : (25 + 4 * i);
            dl.target_dsa_slot = cfg_.dsa_slot(tl);
            dl.local_heads     = loc_h;
            std::string lp     = "model.dfly_layers." + std::to_string(i) + ".";

            dl.d_input_norm = load_roq_f32(*roq_reader_, lp + "input_layernorm.weight", r, rs.vram_bytes);
            if (roq_reader_->find_tensor(lp + "self_attn.post_proj_norm.weight")) {
                dl.d_post_attn_norm = load_roq_f32(*roq_reader_, lp + "self_attn.post_proj_norm.weight", r, rs.vram_bytes);
            }
            dl.d_q_a_norm  = load_roq_f32(*roq_reader_, lp + "self_attn.q_a_layernorm.weight", r, rs.vram_bytes);
            dl.d_kv_a_norm = load_roq_f32(*roq_reader_, lp + "self_attn.kv_a_layernorm.weight", r, rs.vram_bytes);
            dl.d_sinks     = load_roq_f32_slice(*roq_reader_, lp + "self_attn.learnable_sink_param",
                                                h_start, loc_h, r, rs.vram_bytes);

            dl.q_a_proj  = load_roq_matrix_full(*roq_reader_, lp + "self_attn.q_a_proj.weight", r, rs.vram_bytes);
            dl.q_b_proj  = load_roq_matrix_row_slice(*roq_reader_, lp + "self_attn.q_b_proj.weight",
                                                     h_start * cfg_.qk_head_dim(), loc_h * cfg_.qk_head_dim(), r, rs.vram_bytes);
            dl.kv_a_proj = load_roq_matrix_full(*roq_reader_, lp + "self_attn.kv_a_proj_with_mqa.weight", r, rs.vram_bytes);
            load_roq_kv_b_head_slice(*roq_reader_, lp + "self_attn.kv_b_proj.uk_t",
                                     h_start, loc_h, cfg_.kv_lora_rank, cfg_.qk_nope_head_dim,
                                     r, rs.vram_bytes, dl.d_w_uk_t, dl.kv_b_codec);
            load_roq_kv_b_head_slice(*roq_reader_, lp + "self_attn.kv_b_proj.uv",
                                     h_start, loc_h, cfg_.v_head_dim, cfg_.kv_lora_rank,
                                     r, rs.vram_bytes, dl.d_w_uv, dl.kv_b_codec);
            dl.gate_proj = load_roq_matrix_row_slice(*roq_reader_, lp + "self_attn.linear_gate.weight",
                                                     h_start * cfg_.v_head_dim, loc_h * cfg_.v_head_dim, r, rs.vram_bytes);
            dl.o_proj    = load_roq_matrix_col_slice(*roq_reader_, lp + "self_attn.o_proj.weight",
                                                     h_start * cfg_.v_head_dim, loc_h * cfg_.v_head_dim, r, rs.vram_bytes);

            dl.d_post_attn_ln = load_roq_f32(*roq_reader_, lp + "post_attention_layernorm.weight", r, rs.vram_bytes);
            dl.mlp_gate       = load_roq_matrix_row_slice(*roq_reader_, lp + "mlp.gate_proj.weight", i_start, i_loc, r, rs.vram_bytes);
            dl.mlp_up         = load_roq_matrix_row_slice(*roq_reader_, lp + "mlp.up_proj.weight",   i_start, i_loc, r, rs.vram_bytes);
            dl.mlp_down       = load_roq_matrix_col_slice(*roq_reader_, lp + "mlp.down_proj.weight", i_start, i_loc, r, rs.vram_bytes);
        }

        df.d_final_norm = load_roq_f32(*roq_reader_, "model.dfly_layers.final_norm.weight", r, rs.vram_bytes);
        df.d_enorm      = load_roq_f32(*roq_reader_, "model.dfly_layers.mtp_fusion.enorm.weight", r, rs.vram_bytes);
        df.d_hnorm      = load_roq_f32(*roq_reader_, "model.dfly_layers.mtp_fusion.hnorm.weight", r, rs.vram_bytes);
        df.eh_proj      = load_roq_matrix_full(*roq_reader_, "model.dfly_layers.mtp_fusion.eh_proj.weight", r, rs.vram_bytes);
        df.d_gate       = load_roq_f32(*roq_reader_, "model.dfly_layers.mtp_fusion.gate", r, rs.vram_bytes);
        if (roq_reader_->find_tensor("model.dfly_layers.mtp_fusion.gate1")) {
            df.d_gate1 = load_roq_f32(*roq_reader_, "model.dfly_layers.mtp_fusion.gate1", r, rs.vram_bytes);
        }
        if (roq_reader_->find_tensor("model.dfly_layers.mtp_fusion.gate2")) {
            df.d_gate2 = load_roq_f32(*roq_reader_, "model.dfly_layers.mtp_fusion.gate2", r, rs.vram_bytes);
        }

        if (roq_reader_->find_tensor("model.dfly_layers.logit_correction.out_proj.weight")) {
            df.has_lc = true;
            const int lc_i_loc = cfg_.dfly_logit_correction_intermediate_size / tp_size_;
            const int lc_i_st  = r * lc_i_loc;
            df.d_lc_hidden_norm = load_roq_f32(*roq_reader_, "model.dfly_layers.logit_correction.hidden_norm.weight", r, rs.vram_bytes);
            df.d_lc_embed_norm  = load_roq_f32(*roq_reader_, "model.dfly_layers.logit_correction.embed_norm.weight",  r, rs.vram_bytes);
            df.lc_gate          = load_roq_matrix_row_slice(*roq_reader_, "model.dfly_layers.logit_correction.gate_proj.weight", lc_i_st, lc_i_loc, r, rs.vram_bytes);
            df.lc_up            = load_roq_matrix_row_slice(*roq_reader_, "model.dfly_layers.logit_correction.up_proj.weight",   lc_i_st, lc_i_loc, r, rs.vram_bytes);
            df.lc_down          = load_roq_matrix_col_slice(*roq_reader_, "model.dfly_layers.logit_correction.down_proj.weight", lc_i_st, lc_i_loc, r, rs.vram_bytes);
            df.lc_out_proj      = load_roq_matrix_row_slice(*roq_reader_, "model.dfly_layers.logit_correction.out_proj.weight",
                                                            rs.vocab_start, rs.vocab_count, r, rs.vram_bytes);
            const auto* ss_e = roq_reader_->find_tensor("model.dfly_layers.logit_correction.slot_scale");
            if (ss_e) {
                size_t n_ss = ss_e->shape[0];
                df.h_slot_scale.resize(n_ss);
                const void* p = roq_reader_->tensor_ptr(*ss_e);
                if (static_cast<Codec>(ss_e->codec) == Codec::FP32) {
                    std::memcpy(df.h_slot_scale.data(), p, n_ss * sizeof(float));
                } else {
                    const uint16_t* b = static_cast<const uint16_t*>(p);
                    for (size_t k = 0; k < n_ss; ++k) df.h_slot_scale[k] = h_bf16_to_f32(b[k]);
                }
            } else {
                df.h_slot_scale.assign(cfg_.dfly_num_spec_tokens(), 1.0f);
            }
        }
        if (roq_reader_->find_tensor("model.dfly_layers.confidence_head.proj.weight")) {
            df.d_conf_w = load_roq_f32(*roq_reader_, "model.dfly_layers.confidence_head.proj.weight", r, rs.vram_bytes);
            df.d_conf_b = load_roq_f32(*roq_reader_, "model.dfly_layers.confidence_head.proj.bias",   r, rs.vram_bytes);
        }
        df.loaded = true;
        (void)before_vram;
    };

    if (tp_size_ == 2) {
        std::thread t0(load_rank, 0);
        std::thread t1(load_rank, 1);
        t0.join();
        t1.join();
    } else {
        load_rank(0);
    }
    for (int r = 0; r < tp_size_; ++r) roq_ft_release_scratch_cache(r);
    has_mtp_ = true;
    printf("[Hy4DFly] Loaded %dL DFly2.1 speculative draft model from .roq (block=%d, k=%d, LC=%s)\n",
           n_dfly, cfg_.dfly_block_size, cfg_.dfly_num_spec_tokens(),
           ranks_[0].dfly.has_lc ? "ON" : "OFF");
    fflush(stdout);
    return true;
}

bool HyV4FlashEngine::load_dfly_from_safetensors(const SafeTensorsDir& st, bool quantize_ft) {
    if (!cfg_.dfly_enabled) return false;
    if (!st.has_tensor("model.dfly_layers.final_norm.weight") ||
        !st.has_tensor("model.dfly_layers.0.self_attn.q_a_proj.weight")) {
        return false;
    }
    const int n_dfly = cfg_.dfly_num_hidden_layers;
    size_t dfly_vram_r[2] = {0, 0};

    // Quantize sliced SafeTensors matrix to lossless ROQ-PLAIN8 (0.1s 1-pass GPU encode, 2x smaller than BF16,
    // aligned FWHT seeds + native gfx1201 INT8 WMMA!)
    auto load_dfly_mat = [&](const std::string& name, int r, size_t& vram,
                             uint32_t seed, int row_start = 0, int row_count = -1,
                             int col_start = 0, int col_count = -1) -> DeviceMatrix {
        if (!quantize_ft) {
            return load_st_bf16_mat(st, name, r, vram, row_start, row_count, col_start, col_count);
        }
        const auto& ti = st.info(name);
        int rows = static_cast<int>(ti.shape[0]);
        int cols = static_cast<int>(ti.shape[1]);
        if (row_count < 0) row_count = rows - row_start;
        if (col_count < 0) col_count = cols - col_start;
        if ((row_count & 15) != 0 || (col_count & 15) != 0) {
            return load_st_bf16_mat(st, name, r, vram, row_start, row_count, col_start, col_count);
        }
        auto bf = st.read_as_bf16(name);
        std::vector<float> fp(static_cast<size_t>(row_count) * col_count);
        for (int rr = 0; rr < row_count; ++rr) {
            const uint16_t* sp = bf.data() + static_cast<size_t>(row_start + rr) * cols + col_start;
            float* dp = fp.data() + static_cast<size_t>(rr) * col_count;
            for (int cc = 0; cc < col_count; ++cc) dp[cc] = h_bf16_to_f32(sp[cc]);
        }
        uint32_t in_seed  = ((col_count & 127) == 0) ? seed : 0u;
        uint32_t out_seed = (in_seed != 0u && (row_count & 127) == 0) ? ft_out_seed(in_seed) : 0u;
        auto pay = quantize_matrix_ft_gpu(fp.data(), row_count, col_count, Codec::ROQ_PLAIN8, in_seed, out_seed, r);
        ROQ_HIP_CHECK(hipSetDevice(r));
        DeviceMatrix m;
        m.rows = row_count;
        m.cols = col_count;
        m.codec = Codec::ROQ_PLAIN8;
        m.hadamard_seed = in_seed;
        m.out_fwht_seed = out_seed;
        m.bytes = pay.size();
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, pay.data(), m.bytes, hipMemcpyHostToDevice));
        vram += m.bytes;
        return m;
    };

    // Split kv_b_proj into per-32 FP8M W_UK_T & W_UV (2x less bandwidth than BF16!)
    auto load_dfly_kv_b = [&](const std::string& name, int h_start, int local_h, int r, size_t& vram,
                              void*& d_uk_t, void*& d_uv, Codec& out_codec) {
        if (!quantize_ft) {
            load_st_kv_b_absorbed(st, name, h_start, local_h, cfg_.qk_nope_head_dim, cfg_.v_head_dim,
                                  cfg_.kv_lora_rank, r, vram, d_uk_t, d_uv, out_codec);
            return;
        }
        auto bf = st.read_as_bf16(name);
        const int nd = cfg_.qk_nope_head_dim, vd = cfg_.v_head_dim, kr = cfg_.kv_lora_rank;
        const int head_rows = nd + vd;
        auto pack_fp8 = [&](const std::vector<float>& src, int R_h, int C_h) -> void* {
            int k_blks = C_h / 32;
            size_t n_rows = static_cast<size_t>(local_h) * R_h;
            size_t fp8_b = n_rows * C_h;
            size_t sc_b  = n_rows * k_blks;
            std::vector<uint8_t> packed(fp8_b + sc_b);
            uint8_t* dst_fp8 = packed.data();
            uint8_t* dst_sc  = packed.data() + fp8_b;
            for (size_t row = 0; row < n_rows; ++row) {
                const float* rp = src.data() + row * C_h;
                uint8_t* op = dst_fp8 + row * C_h;
                uint8_t* sp = dst_sc  + row * k_blks;
                for (int kb = 0; kb < k_blks; ++kb) {
                    float amax = 448.0f * 1.17549435e-38f;
                    for (int k = 0; k < 32; ++k) {
                        float av = std::fabs(rp[kb * 32 + k]);
                        if (av > amax) amax = av;
                    }
                    uint8_t su = h_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
                    float sc = h_ue8m0_to_f32(su);
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    sp[kb] = su;
                    for (int k = 0; k < 32; ++k) op[kb * 32 + k] = h_f32_to_fp8_e4m3(rp[kb * 32 + k] * inv_sc);
                }
            }
            ROQ_HIP_CHECK(hipSetDevice(r));
            void* d_p = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_p, packed.size()));
            ROQ_HIP_CHECK(hipMemcpy(d_p, packed.data(), packed.size(), hipMemcpyHostToDevice));
            vram += packed.size();
            return d_p;
        };
        std::vector<float> uk_t(static_cast<size_t>(local_h) * kr * nd);
        std::vector<float> uv(static_cast<size_t>(local_h) * vd * kr);
        for (int hl = 0; hl < local_h; ++hl) {
            const uint16_t* hb = bf.data() + static_cast<size_t>(h_start + hl) * head_rows * kr;
            float* duk = uk_t.data() + static_cast<size_t>(hl) * kr * nd;
            for (int d = 0; d < nd; ++d)
                for (int rr = 0; rr < kr; ++rr)
                    duk[static_cast<size_t>(rr) * nd + d] = h_bf16_to_f32(hb[static_cast<size_t>(d) * kr + rr]);
            float* duv = uv.data() + static_cast<size_t>(hl) * vd * kr;
            const uint16_t* suv = hb + static_cast<size_t>(nd) * kr;
            for (size_t i = 0; i < static_cast<size_t>(vd) * kr; ++i) duv[i] = h_bf16_to_f32(suv[i]);
        }
        d_uk_t = pack_fp8(uk_t, kr, nd);
        d_uv   = pack_fp8(uv,   vd, kr);
        out_codec = Codec::ROQ_FP8M;
    };

    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& df = rs.dfly;
        df.free_on(r);
        size_t before = rs.vram_bytes;

        df.layers.resize(n_dfly);
        const int n_heads = cfg_.num_attention_heads; // 32
        const int loc_h   = n_heads / tp_size_;       // 16
        const int h_start = r * loc_h;
        const int i_loc   = cfg_.dfly_intermediate_size / tp_size_; // 4608
        const int i_start = r * i_loc;

        for (int i = 0; i < n_dfly; ++i) {
            auto& dl = df.layers[i];
            dl.layer_id        = i;
            int tl             = (i < static_cast<int>(cfg_.dfly_target_kv_layers.size()))
                                     ? cfg_.dfly_target_kv_layers[i] : (25 + 4 * i);
            dl.target_dsa_slot = cfg_.dsa_slot(tl);
            dl.local_heads     = loc_h;
            std::string lp     = "model.dfly_layers." + std::to_string(i) + ".";
            uint32_t dseed     = 0xDF170000u + static_cast<uint32_t>(i) * 131u;

            dl.d_input_norm = upload_f32_vec(st.read_as_fp32(lp + "input_layernorm.weight"), r, rs.vram_bytes);
            if (st.has_tensor(lp + "self_attn.post_proj_norm.weight")) {
                dl.d_post_attn_norm = upload_f32_vec(st.read_as_fp32(lp + "self_attn.post_proj_norm.weight"), r, rs.vram_bytes);
            }
            dl.d_q_a_norm  = upload_f32_vec(st.read_as_fp32(lp + "self_attn.q_a_layernorm.weight"), r, rs.vram_bytes);
            dl.d_kv_a_norm = upload_f32_vec(st.read_as_fp32(lp + "self_attn.kv_a_layernorm.weight"), r, rs.vram_bytes);
            {
                auto sk = st.read_as_fp32(lp + "self_attn.learnable_sink_param");
                std::vector<float> sub(sk.begin() + h_start, sk.begin() + h_start + loc_h);
                dl.d_sinks = upload_f32_vec(sub, r, rs.vram_bytes);
            }

            // Aligned seed (dseed + 10) across q_a, kv_a, linear_gate for cross-projection FWHT+INT8 reuse!
            dl.q_a_proj  = load_dfly_mat(lp + "self_attn.q_a_proj.weight", r, rs.vram_bytes, dseed + 10);
            dl.q_b_proj  = load_dfly_mat(lp + "self_attn.q_b_proj.weight", r, rs.vram_bytes, dseed + 11,
                                         h_start * cfg_.qk_head_dim(), loc_h * cfg_.qk_head_dim());
            dl.kv_a_proj = load_dfly_mat(lp + "self_attn.kv_a_proj_with_mqa.weight", r, rs.vram_bytes, dseed + 10);
            load_dfly_kv_b(lp + "self_attn.kv_b_proj.weight", h_start, loc_h, r, rs.vram_bytes,
                           dl.d_w_uk_t, dl.d_w_uv, dl.kv_b_codec);
            dl.gate_proj = load_dfly_mat(lp + "self_attn.linear_gate.weight", r, rs.vram_bytes, dseed + 10,
                                         h_start * cfg_.v_head_dim, loc_h * cfg_.v_head_dim);
            dl.o_proj    = load_dfly_mat(lp + "self_attn.o_proj.weight", r, rs.vram_bytes, dseed + 14,
                                         0, -1, h_start * cfg_.v_head_dim, loc_h * cfg_.v_head_dim);

            dl.d_post_attn_ln = upload_f32_vec(st.read_as_fp32(lp + "post_attention_layernorm.weight"), r, rs.vram_bytes);
            dl.mlp_gate       = load_dfly_mat(lp + "mlp.gate_proj.weight", r, rs.vram_bytes, dseed + 20, i_start, i_loc);
            dl.mlp_up         = load_dfly_mat(lp + "mlp.up_proj.weight",   r, rs.vram_bytes, dseed + 20, i_start, i_loc);
            dl.mlp_down       = load_dfly_mat(lp + "mlp.down_proj.weight", r, rs.vram_bytes, dseed + 22, 0, -1, i_start, i_loc);
        }

        df.d_final_norm = upload_f32_vec(st.read_as_fp32("model.dfly_layers.final_norm.weight"), r, rs.vram_bytes);
        df.d_enorm      = upload_f32_vec(st.read_as_fp32("model.dfly_layers.mtp_fusion.enorm.weight"), r, rs.vram_bytes);
        df.d_hnorm      = upload_f32_vec(st.read_as_fp32("model.dfly_layers.mtp_fusion.hnorm.weight"), r, rs.vram_bytes);
        df.eh_proj      = load_dfly_mat("model.dfly_layers.mtp_fusion.eh_proj.weight", r, rs.vram_bytes, 0xDF17F001u);
        df.d_gate       = upload_f32_vec(st.read_as_fp32("model.dfly_layers.mtp_fusion.gate"), r, rs.vram_bytes);
        if (st.has_tensor("model.dfly_layers.mtp_fusion.gate1")) {
            df.d_gate1 = upload_f32_vec(st.read_as_fp32("model.dfly_layers.mtp_fusion.gate1"), r, rs.vram_bytes);
        }
        if (st.has_tensor("model.dfly_layers.mtp_fusion.gate2")) {
            df.d_gate2 = upload_f32_vec(st.read_as_fp32("model.dfly_layers.mtp_fusion.gate2"), r, rs.vram_bytes);
        }

        if (st.has_tensor("model.dfly_layers.logit_correction.out_proj.weight")) {
            df.has_lc = true;
            const int lc_i_loc = cfg_.dfly_logit_correction_intermediate_size / tp_size_;
            const int lc_i_st  = r * lc_i_loc;
            df.d_lc_hidden_norm = upload_f32_vec(st.read_as_fp32("model.dfly_layers.logit_correction.hidden_norm.weight"), r, rs.vram_bytes);
            df.d_lc_embed_norm  = upload_f32_vec(st.read_as_fp32("model.dfly_layers.logit_correction.embed_norm.weight"),  r, rs.vram_bytes);
            df.lc_gate          = load_dfly_mat("model.dfly_layers.logit_correction.gate_proj.weight", r, rs.vram_bytes, 0xDF17C010u, lc_i_st, lc_i_loc);
            df.lc_up            = load_dfly_mat("model.dfly_layers.logit_correction.up_proj.weight",   r, rs.vram_bytes, 0xDF17C010u, lc_i_st, lc_i_loc);
            df.lc_down          = load_st_bf16_mat(st, "model.dfly_layers.logit_correction.down_proj.weight", r, rs.vram_bytes, 0, -1, lc_i_st, lc_i_loc);
            df.lc_out_proj      = load_st_bf16_mat(st, "model.dfly_layers.logit_correction.out_proj.weight",  r, rs.vram_bytes, rs.vocab_start, rs.vocab_count);
            if (st.has_tensor("model.dfly_layers.logit_correction.slot_scale")) {
                df.h_slot_scale = st.read_as_fp32("model.dfly_layers.logit_correction.slot_scale");
            } else {
                df.h_slot_scale.assign(cfg_.dfly_num_spec_tokens(), 1.0f);
            }
        }
        if (st.has_tensor("model.dfly_layers.confidence_head.proj.weight")) {
            df.d_conf_w = upload_f32_vec(st.read_as_fp32("model.dfly_layers.confidence_head.proj.weight"), r, rs.vram_bytes);
            df.d_conf_b = upload_f32_vec(st.read_as_fp32("model.dfly_layers.confidence_head.proj.bias"),   r, rs.vram_bytes);
        }
        df.loaded = true;
        dfly_vram_r[r] = rs.vram_bytes - before;
    };

    if (tp_size_ == 2) {
        std::thread t0(load_rank, 0);
        std::thread t1(load_rank, 1);
        t0.join();
        t1.join();
    } else {
        load_rank(0);
    }
    for (int r = 0; r < tp_size_; ++r) roq_ft_release_scratch_cache(r);
    has_mtp_ = true;
    printf("[Hy4DFly] Attached %dL %s DFly2.1 speculative draft model (block=%d, k=%d, LC=%s, VRAM=+%.2f GB)\n",
           n_dfly, quantize_ft ? "ROQ-PLAIN8" : "BF16",
           cfg_.dfly_block_size, cfg_.dfly_num_spec_tokens(),
           ranks_[0].dfly.has_lc ? "ON" : "OFF",
           static_cast<double>(dfly_vram_r[0] + dfly_vram_r[1]) / 1e9);
    fflush(stdout);
    return true;
}

bool HyV4FlashEngine::attach_mtp_from_dir(const std::string& model_dir) {
    if (has_mtp_) return true;
    try {
        SafeTensorsDir st(model_dir);
        return load_dfly_from_safetensors(st, /*quantize_ft=*/true);
    } catch (...) {
        return false;
    }
}

bool HyV4FlashEngine::attach_vision_from_dir(const std::string& model_dir) {
    if (vision_.is_loaded()) return true;
    try {
        SafeTensorsDir st(model_dir);
        return vision_.load_from_safetensors(st, cfg_, 0, true);
    } catch (...) {
        return false;
    }
}

void HyV4FlashEngine::load_roq(const std::string& roq_path, int tp_size,
                               KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    auto t_load0 = std::chrono::steady_clock::now();
    free_all();
    verify_gfx1201_devices(tp_size);
    tp_size_ = tp_size;
    kv_codec_ = kv_codec;
    max_prefill_chunk_ = std::min(max_prefill_chunk, 512);
    bf16_ref_mode_ = false;

    roq_reader_ = std::make_unique<RoqReader>(roq_path);
    const RoqReader& rd = *roq_reader_;
    cfg_ = HyV4FlashConfig::from_json_string(rd.metadata_json());
    max_ctx_ = std::min(max_ctx, cfg_.max_position_embeddings);

    if (tp_size_ == 2) {
        comm_.init();
        tp2_runner_.start();
    }

    // 1. Mount zero-VRAM mmap'd Engram tables [4] (MADV_RANDOM ONLY on Engram tables!)
    engram_tables_.clear();
    for (int slot = 0; slot < static_cast<int>(cfg_.engram_layer_ids_1based.size()); ++slot) {
        int lid1 = cfg_.engram_layer_ids_1based[slot];
        int l0   = lid1 - 1;
        std::string lp = "model.layers." + std::to_string(l0) + ".engram_layer.";
        const auto* lt_e  = rd.find_tensor(lp + "lookup_table");
        const auto* e_fp4 = rd.find_tensor(lp + "multi_head_embedding.fp4");
        const auto* e_fp8 = rd.find_tensor(lp + "multi_head_embedding.fp8");
        if (!lt_e || (!e_fp4 && !e_fp8)) continue;

        Hy4EngramHostTable tab;
        tab.layer_idx       = l0;
        tab.layer_id_1based = lid1;
        tab.num_heads       = cfg_.engram_num_heads();
        tab.head_dim        = cfg_.engram_head_dim();
        tab.ngram_size      = cfg_.engram_max_ngram_size;
        tab.heads_per_ngram = cfg_.engram_n_head_per_ngram;
        tab.pad_id          = cfg_.engram_pad_id;
        tab.head_vocab_sizes = cfg_.engram_head_vocab_sizes[slot];
        tab.head_offsets.resize(tab.num_heads, 0);
        int64_t off = 0;
        for (int h = 0; h < tab.num_heads; ++h) {
            tab.head_offsets[h] = off;
            off += tab.head_vocab_sizes[h];
        }
        tab.num_embeddings = off;

        size_t lt_n = lt_e->shape[0];
        tab.lookup_table.resize(lt_n);
        rd.read_tensor(*lt_e, tab.lookup_table.data(), false);
        int32_t max_comp = 0;
        for (int32_t v : tab.lookup_table) if (v > max_comp) max_comp = v;
        tab.multipliers = hy4_draw_hash_multipliers(cfg_.engram_seed, lid1, max_comp + 1, tab.ngram_size);

        if (e_fp4) {
            tab.storage_mode = 2;
            rd.advise_random(*e_fp4);
            tab.h_data = static_cast<const uint8_t*>(rd.tensor_ptr(*e_fp4));
        } else {
            tab.storage_mode = 1;
            rd.advise_random(*e_fp8);
            tab.h_data = static_cast<const uint8_t*>(rd.tensor_ptr(*e_fp8));
        }
        engram_tables_.push_back(std::move(tab));
    }
    printf("[Hy4.1] Mounted %zu zero-VRAM mmap Engram tables (%s)\n",
           engram_tables_.size(),
           (!engram_tables_.empty() && engram_tables_[0].storage_mode == 2) ? "ROQ-MXFP4 51B/row" : "Lossless FP8 100B/row");
    fflush(stdout);

    // 2. Plan & allocate ALL rank GPU/GTT buffers upfront, then execute ONE Read-Once
    //    Zero-Drain io_uring O_DIRECT (cold) / cachestat parallel mmap (warm) streaming pass!
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
        if (tp_size_ == 2) {
            int least_p = 0, greatest_p = 0;
            ROQ_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_p, &greatest_p));
            ROQ_HIP_CHECK(hipStreamCreateWithPriority(&rs.comm_stream, hipStreamNonBlocking, greatest_p));
            rs.ovl_events.resize(static_cast<size_t>(cfg_.num_hidden_layers) * 4, nullptr);
            for (hipEvent_t& ev : rs.ovl_events) {
                ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
        }
        CodebookBundle hcb = build_universal_codebooks();
        dev_cb_[r].upload(hcb, r);
        int v_half = align_up(cfg_.vocab_size / tp_size_, 128);
        rs.vocab_start = (r == 0) ? 0 : v_half;
        rs.vocab_count = (r == 0) ? std::min(v_half, cfg_.vocab_size) : (cfg_.vocab_size - rs.vocab_start);
        rs.layers.resize(cfg_.num_hidden_layers);
    }

    enum class CpuKind : uint8_t {
        F32_FULL_REP,
        F32_SLICE_TP,
        MAT_FULL_SOA_REP,
        MAT_ROW_SLICE_TP,
        MAT_COL_SLICE_TP,
        ROUTER_F32_TO_BF16_REP,
    };
    struct CpuTask {
        const TensorEntry* te = nullptr;
        CpuKind kind = CpuKind::F32_FULL_REP;
        void* d_dst[2] = {nullptr, nullptr};
        int start[2]   = {0, 0};
        int count[2]   = {0, 0};
        int rows = 0, cols = 0;
        Codec codec = Codec::FP32;
        bool needs_soa = false;
    };

    std::vector<DirectGpuTransfer> direct_xfers;
    direct_xfers.reserve(1024);
    std::vector<CpuTask> cpu_tasks;
    std::vector<PrefetchJob> cpu_jobs;
    cpu_tasks.reserve(512);
    cpu_jobs.reserve(512);

    auto req_tensor = [&](const std::string& name) -> const TensorEntry* {
        const auto* e = rd.find_tensor(name);
        if (!e) throw std::runtime_error("Hy4.1 missing tensor in .roq: " + name);
        return e;
    };

    // Replicated 1D FP32/BF16 vector across all TP ranks (Read-Once!)
    auto plan_f32_rep = [&](const std::string& name, float*& out0, float** out1) {
        const auto* e = req_tensor(name);
        size_t n = 1;
        for (uint32_t d = 0; d < e->ndims; ++d) n *= e->shape[d];
        size_t b = n * sizeof(float);
        float* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMalloc(&dp[r], b));
            ranks_[r].vram_bytes += b;
        }
        out0 = dp[0];
        if (out1 && tp_size_ == 2) *out1 = dp[1];
        if (static_cast<Codec>(e->codec) == Codec::FP32) {
            direct_xfers.push_back({e->data_offset, b, dp[0], (tp_size_ == 2 ? dp[1] : nullptr), 0, 1, false, false});
        } else {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            CpuTask t;
            t.te = e; t.kind = CpuKind::F32_FULL_REP;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
            t.count[0] = static_cast<int>(n); t.codec = static_cast<Codec>(e->codec);
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        }
    };

    // TP-sliced 1D FP32/BF16 vector (e.g. learnable_sink_param)
    auto plan_f32_slice_tp = [&](const std::string& name, int st0, int cnt0, int st1, int cnt1,
                                 float*& out0, float** out1) {
        const auto* e = req_tensor(name);
        Codec c = static_cast<Codec>(e->codec);
        float* dp[2] = {nullptr, nullptr};
        int sts[2] = {st0, st1}, cnts[2] = {cnt0, cnt1};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            size_t b = static_cast<size_t>(cnts[r]) * sizeof(float);
            ROQ_HIP_CHECK(hipMalloc(&dp[r], b));
            ranks_[r].vram_bytes += b;
        }
        out0 = dp[0];
        if (out1 && tp_size_ == 2) *out1 = dp[1];
        if (c == Codec::FP32) {
            for (int r = 0; r < tp_size_; ++r) {
                direct_xfers.push_back({e->data_offset + static_cast<uint64_t>(sts[r]) * sizeof(float),
                                        static_cast<size_t>(cnts[r]) * sizeof(float),
                                        dp[r], nullptr, r, 1, false, false});
            }
        } else {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            CpuTask t;
            t.te = e; t.kind = CpuKind::F32_SLICE_TP;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
            t.start[0] = st0; t.count[0] = cnt0; t.start[1] = st1; t.count[1] = cnt1;
            t.codec = c;
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        }
    };

    // Replicated full matrix across TP ranks (Read-Once -> simultaneous GPU 0 & GPU 1 DMA!)
    auto plan_mat_rep = [&](const std::string& name, DeviceMatrix& m0, DeviceMatrix* m1,
                            int ov_r = 0, int ov_c = 0) {
        const auto* e = req_tensor(name);
        int rows = (ov_r > 0) ? ov_r : static_cast<int>(e->shape[0]);
        int cols = (ov_c > 0) ? ov_c : static_cast<int>(e->shape[1]);
        Codec c = static_cast<Codec>(e->codec);
        bool soa = codec_supports_soa(c) && (cols % 128 == 0);
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.rows = rows; dst.cols = cols; dst.codec = c;
            dst.hadamard_seed = e->hadamard_seed;
            dst.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
            dst.bytes = e->data_bytes;
            dst.is_soa = soa;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, dst.bytes));
            dp[r] = dst.d_ptr;
            ranks_[r].vram_bytes += dst.bytes;
        }
        if (!soa) {
            direct_xfers.push_back({e->data_offset, e->data_bytes, dp[0], (tp_size_ == 2 ? dp[1] : nullptr), 0, 1, false, false});
        } else {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            CpuTask t;
            t.te = e; t.kind = CpuKind::MAT_FULL_SOA_REP;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
            t.rows = rows; t.cols = cols; t.codec = c; t.needs_soa = true;
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        }
    };

    // Row-sliced matrix across TP ranks (zero-CPU-copy DirectGpuTransfer for BF16/FP32/ROQ-FT!)
    auto plan_mat_row_tp = [&](const std::string& name, int st0, int cnt0, int st1, int cnt1,
                               DeviceMatrix& m0, DeviceMatrix* m1) {
        const auto* e = req_tensor(name);
        int full_rows = static_cast<int>(e->shape[0]);
        int cols = static_cast<int>(e->shape[1]);
        Codec c = static_cast<Codec>(e->codec);
        bool soa = codec_supports_soa(c) && (cols % 128 == 0);
        int sts[2] = {st0, st1}, cnts[2] = {cnt0, cnt1};

        if (tp_size_ == 1 && st0 == 0 && cnt0 == full_rows) {
            plan_mat_rep(name, m0, nullptr);
            return;
        }

        const bool direct_ok = !soa && (c == Codec::BF16 || c == Codec::FP32 || is_ft_codec(c));
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.rows = cnts[r]; dst.cols = cols; dst.codec = c;
            dst.hadamard_seed = e->hadamard_seed;
            dst.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
            dst.bytes = matrix_payload_bytes(cnts[r], cols, c);
            dst.is_soa = soa;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, dst.bytes));
            dp[r] = dst.d_ptr;
            ranks_[r].vram_bytes += dst.bytes;

            if (direct_ok) {
                if (c == Codec::BF16 || c == Codec::FP32) {
                    size_t eb = (c == Codec::BF16) ? 2u : 4u;
                    direct_xfers.push_back({e->data_offset + static_cast<uint64_t>(sts[r]) * cols * eb,
                                            static_cast<size_t>(cnts[r]) * cols * eb,
                                            dp[r], nullptr, r, 1, false, false});
                } else {
                    // ROQ-FT: 2 contiguous ranges (row_scales header + 16x16 tile body)!
                    size_t src_rs = row_scales_padded_bytes(full_rows, c);
                    size_t dst_rs = row_scales_padded_bytes(cnts[r], c);
                    size_t sc_b   = static_cast<size_t>(cnts[r]) * sizeof(float);
                    if (sc_b < dst_rs) {
                        ROQ_HIP_CHECK(hipMemset(static_cast<uint8_t*>(dp[r]) + sc_b, 0, dst_rs - sc_b));
                    }
                    size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(c);
                    size_t tile_off = src_rs + static_cast<size_t>(sts[r] / 16) * trow_b;
                    size_t tile_b   = static_cast<size_t>(cnts[r] / 16) * trow_b;
                    direct_xfers.push_back({e->data_offset + static_cast<uint64_t>(sts[r]) * sizeof(float),
                                            sc_b, dp[r], nullptr, r, 1, false, false});
                    direct_xfers.push_back({e->data_offset + tile_off, tile_b,
                                            static_cast<uint8_t*>(dp[r]) + dst_rs, nullptr, r, 1, false, false});
                }
            }
        }
        if (!direct_ok) {
            uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
            CpuTask t;
            t.te = e; t.kind = CpuKind::MAT_ROW_SLICE_TP;
            t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
            t.start[0] = st0; t.count[0] = cnt0; t.start[1] = st1; t.count[1] = cnt1;
            t.rows = full_rows; t.cols = cols; t.codec = c; t.needs_soa = soa;
            cpu_tasks.push_back(t);
            cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
        }
    };

    // Col-sliced matrix across TP ranks (Read-Once via RoqPrefetchPipeline -> slice BOTH ranks!)
    auto plan_mat_col_tp = [&](const std::string& name, int st0, int cnt0, int st1, int cnt1,
                               DeviceMatrix& m0, DeviceMatrix* m1) {
        const auto* e = req_tensor(name);
        int rows = static_cast<int>(e->shape[0]);
        int full_cols = static_cast<int>(e->shape[1]);
        Codec c = static_cast<Codec>(e->codec);
        if (tp_size_ == 1 && st0 == 0 && cnt0 == full_cols) {
            plan_mat_rep(name, m0, nullptr);
            return;
        }
        int cnts[2] = {cnt0, cnt1};
        bool soa = codec_supports_soa(c) && (cnt0 % 128 == 0);
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            DeviceMatrix& dst = (r == 0) ? m0 : *m1;
            dst.rows = rows; dst.cols = cnts[r]; dst.codec = c;
            dst.hadamard_seed = e->hadamard_seed;
            dst.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
            dst.bytes = matrix_payload_bytes(rows, cnts[r], c);
            dst.is_soa = soa;
            ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, dst.bytes));
            dp[r] = dst.d_ptr;
            ranks_[r].vram_bytes += dst.bytes;
        }
        uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
        CpuTask t;
        t.te = e; t.kind = CpuKind::MAT_COL_SLICE_TP;
        t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1];
        t.start[0] = st0; t.count[0] = cnt0; t.start[1] = st1; t.count[1] = cnt1;
        t.rows = rows; t.cols = full_cols; t.codec = c; t.needs_soa = soa;
        cpu_tasks.push_back(t);
        cpu_jobs.push_back({e->data_offset, e->data_bytes, tag});
    };

    // Per-head kv_b_proj split (100% zero-CPU-copy DirectGpuTransfer for BOTH BF16 and ROQ_FP8M!)
    auto plan_kv_b_tp = [&](const std::string& name, int local_h, int rows_per_h, int cols,
                            void*& d_out0, Codec& c0, void** d_out1, Codec* c1) {
        const auto* e = req_tensor(name);
        Codec c = static_cast<Codec>(e->codec);
        c0 = c;
        if (c1) *c1 = c;
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            int h_start = r * local_h;
            void*& dout = (r == 0) ? d_out0 : *d_out1;
            if (c == Codec::BF16) {
                size_t head_b = static_cast<size_t>(rows_per_h) * cols * 2;
                size_t bytes = static_cast<size_t>(local_h) * head_b;
                ROQ_HIP_CHECK(hipMalloc(&dout, bytes));
                ranks_[r].vram_bytes += bytes;
                direct_xfers.push_back({e->data_offset + static_cast<uint64_t>(h_start) * head_b,
                                        bytes, dout, nullptr, r, 1, false, false});
            } else if (c == Codec::ROQ_FP8M) {
                int total_h = static_cast<int>(e->shape[0]);
                int k_blks = cols / 32;
                size_t fp8_per_h = static_cast<size_t>(rows_per_h) * cols;
                size_t sc_per_h  = static_cast<size_t>(rows_per_h) * k_blks;
                size_t dst_fp8_b = static_cast<size_t>(local_h) * fp8_per_h;
                size_t dst_sc_b  = static_cast<size_t>(local_h) * sc_per_h;
                ROQ_HIP_CHECK(hipMalloc(&dout, dst_fp8_b + dst_sc_b));
                ranks_[r].vram_bytes += dst_fp8_b + dst_sc_b;
                direct_xfers.push_back({e->data_offset + static_cast<uint64_t>(h_start) * fp8_per_h,
                                        dst_fp8_b, dout, nullptr, r, 1, false, false});
                direct_xfers.push_back({e->data_offset + static_cast<uint64_t>(total_h) * fp8_per_h +
                                            static_cast<uint64_t>(h_start) * sc_per_h,
                                        dst_sc_b, static_cast<uint8_t*>(dout) + dst_fp8_b, nullptr, r, 1, false, false});
            } else {
                throw std::runtime_error("Hy4.1 unsupported kv_b codec in .roq: " + name);
            }
        }
    };

    // Global weights (Read-Once!)
    auto* rk1 = (tp_size_ == 2) ? &ranks_[1] : nullptr;
    plan_mat_rep("model.embed_tokens.weight", ranks_[0].tok_emb, rk1 ? &rk1->tok_emb : nullptr);
    plan_f32_rep("model.hc_head.hc_head_fn",    ranks_[0].d_hc_head_fn,    rk1 ? &rk1->d_hc_head_fn : nullptr);
    plan_f32_rep("model.hc_head.hc_head_base",  ranks_[0].d_hc_head_base,  rk1 ? &rk1->d_hc_head_base : nullptr);
    plan_f32_rep("model.hc_head.hc_head_scale", ranks_[0].d_hc_head_scale, rk1 ? &rk1->d_hc_head_scale : nullptr);
    plan_f32_rep("model.norm.weight",           ranks_[0].d_final_norm,    rk1 ? &rk1->d_final_norm : nullptr);
    plan_mat_row_tp("lm_head.weight",
                    ranks_[0].vocab_start, ranks_[0].vocab_count,
                    rk1 ? rk1->vocab_start : 0, rk1 ? rk1->vocab_count : 0,
                    ranks_[0].lm_head, rk1 ? &rk1->lm_head : nullptr);

    // Compute per-layer VRAM vs GTT expert placement (exact same 6 GiB headroom policy)
    ROQ_HIP_CHECK(hipSetDevice(0));
    size_t free_vram = 0, total_vram = 0;
    ROQ_HIP_CHECK(hipMemGetInfo(&free_vram, &total_vram));
    size_t vram_exp_budget = (free_vram > (6ULL << 30)) ? (free_vram - (6ULL << 30)) : 0;

    const int local_E = cfg_.n_routed_experts / tp_size_;
    std::vector<bool> exp_in_vram(cfg_.num_hidden_layers, true);
    size_t used_exp_vram = 0;
    size_t need_gtt_per_rank = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (!cfg_.is_moe(l)) continue;
        std::string lp = "model.layers." + std::to_string(l) + ".";
        const auto* e13 = rd.find_tensor(lp + "mlp.experts.gate_up_proj");
        const auto* e2  = rd.find_tensor(lp + "mlp.experts.down_proj");
        size_t b13 = e13 ? (e13->data_bytes / tp_size_) : 0;
        size_t b2  = e2  ? (e2->data_bytes  / tp_size_) : 0;
        if (used_exp_vram + b13 + b2 <= vram_exp_budget) {
            exp_in_vram[l] = true;
            used_exp_vram += b13 + b2;
        } else {
            exp_in_vram[l] = false;
            need_gtt_per_rank += align_up(b13, 4096) + align_up(b2, 4096);
        }
    }
    size_t gtt_cursor[2] = {0, 0};
    if (need_gtt_per_rank > 0) {
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipHostMalloc(&ranks_[r].d_gtt_pool, need_gtt_per_rank, hipHostMallocMapped));
            ranks_[r].gtt_bytes = need_gtt_per_rank;
        }
    }

    // Plan all 42 layers across both ranks in ONE pass!
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        int n_heads = cfg_.layer_num_heads(l);
        int local_h = n_heads / tp_size_;
        std::string lp = "model.layers." + std::to_string(l) + ".";

        for (int r = 0; r < tp_size_; ++r) {
            auto& L = ranks_[r].layers[l];
            L.layer_id    = l;
            L.is_swa      = cfg_.is_swa(l);
            L.is_moe      = cfg_.is_moe(l);
            L.dsa_slot    = cfg_.dsa_slot(l);
            L.swa_slot    = cfg_.swa_slot(l);
            L.local_heads = local_h;
        }
        auto& L0 = ranks_[0].layers[l];
        auto* L1 = rk1 ? &rk1->layers[l] : nullptr;

        int eslot = cfg_.engram_slot(l);
        if (eslot >= 0) {
            std::string ep = lp + "engram_layer.";
            L0.engram.present = true; L0.engram.engram_slot = eslot;
            if (L1) { L1->engram.present = true; L1->engram.engram_slot = eslot; }
            plan_f32_rep(ep + "lookup_per_head_norms", L0.engram.d_head_norms,   L1 ? &L1->engram.d_head_norms : nullptr);
            plan_mat_rep(ep + "value_proj.weight",     L0.engram.value_proj,     L1 ? &L1->engram.value_proj : nullptr);
            plan_f32_rep(ep + "value_proj.bias",       L0.engram.d_value_bias,   L1 ? &L1->engram.d_value_bias : nullptr);
            plan_mat_rep(ep + "key_projs_cat.weight",  L0.engram.key_projs_cat,  L1 ? &L1->engram.key_projs_cat : nullptr);
            plan_f32_rep(ep + "key_projs_cat.bias",    L0.engram.d_key_bias_cat, L1 ? &L1->engram.d_key_bias_cat : nullptr);
            plan_f32_rep(ep + "norm_key",              L0.engram.d_norm_key,     L1 ? &L1->engram.d_norm_key : nullptr);
            plan_f32_rep(ep + "norm_query",            L0.engram.d_norm_query,   L1 ? &L1->engram.d_norm_query : nullptr);
            plan_f32_rep(ep + "unified_pre_gamma",     L0.engram.d_pre_gamma,    L1 ? &L1->engram.d_pre_gamma : nullptr);
            plan_f32_rep(ep + "unified_per_hc_scales", L0.engram.d_hc_scales,    L1 ? &L1->engram.d_hc_scales : nullptr);
        }

        plan_f32_rep(lp + "hc_attn_layer.hc_pre.hc_fn",    L0.d_hc_attn_fn,    L1 ? &L1->d_hc_attn_fn : nullptr);
        plan_f32_rep(lp + "hc_attn_layer.hc_pre.hc_base",  L0.d_hc_attn_base,  L1 ? &L1->d_hc_attn_base : nullptr);
        plan_f32_rep(lp + "hc_attn_layer.hc_pre.hc_scale", L0.d_hc_attn_scale, L1 ? &L1->d_hc_attn_scale : nullptr);
        plan_f32_rep(lp + "hc_mlp_layer.hc_pre.hc_fn",     L0.d_hc_mlp_fn,     L1 ? &L1->d_hc_mlp_fn : nullptr);
        plan_f32_rep(lp + "hc_mlp_layer.hc_pre.hc_base",   L0.d_hc_mlp_base,   L1 ? &L1->d_hc_mlp_base : nullptr);
        plan_f32_rep(lp + "hc_mlp_layer.hc_pre.hc_scale",  L0.d_hc_mlp_scale,  L1 ? &L1->d_hc_mlp_scale : nullptr);

        plan_f32_rep(lp + "input_layernorm.weight",        L0.d_input_norm,     L1 ? &L1->d_input_norm : nullptr);
        plan_f32_rep(lp + "self_attn.post_proj_norm.weight", L0.d_post_attn_norm, L1 ? &L1->d_post_attn_norm : nullptr);
        plan_f32_rep(lp + "self_attn.q_a_layernorm.weight",  L0.d_q_a_norm,     L1 ? &L1->d_q_a_norm : nullptr);
        plan_f32_rep(lp + "self_attn.kv_a_layernorm.weight", L0.d_kv_a_norm,    L1 ? &L1->d_kv_a_norm : nullptr);
        plan_f32_slice_tp(lp + "self_attn.learnable_sink_param", 0, local_h, local_h, local_h,
                          L0.d_sinks, L1 ? &L1->d_sinks : nullptr);

        plan_mat_rep(lp + "self_attn.q_a_proj.weight", L0.q_a_proj, L1 ? &L1->q_a_proj : nullptr);
        int qk_loc = local_h * cfg_.qk_head_dim();
        plan_mat_row_tp(lp + "self_attn.q_b_proj.weight", 0, qk_loc, qk_loc, qk_loc,
                        L0.q_b_proj, L1 ? &L1->q_b_proj : nullptr);
        plan_mat_rep(lp + "self_attn.kv_a_proj_with_mqa.weight", L0.kv_a_proj, L1 ? &L1->kv_a_proj : nullptr);
        plan_kv_b_tp(lp + "self_attn.kv_b_proj.uk_t", local_h, cfg_.kv_lora_rank, cfg_.qk_nope_head_dim,
                     L0.d_w_uk_t, L0.kv_b_codec, L1 ? &L1->d_w_uk_t : nullptr, L1 ? &L1->kv_b_codec : nullptr);
        plan_kv_b_tp(lp + "self_attn.kv_b_proj.uv", local_h, cfg_.v_head_dim, cfg_.kv_lora_rank,
                     L0.d_w_uv, L0.kv_b_codec, L1 ? &L1->d_w_uv : nullptr, L1 ? &L1->kv_b_codec : nullptr);
        int v_loc = local_h * cfg_.v_head_dim;
        plan_mat_row_tp(lp + "self_attn.linear_gate.weight", 0, v_loc, v_loc, v_loc,
                        L0.gate_proj, L1 ? &L1->gate_proj : nullptr);
        plan_mat_col_tp(lp + "self_attn.o_proj.weight", 0, v_loc, v_loc, v_loc,
                        L0.o_proj, L1 ? &L1->o_proj : nullptr);

        if (!L0.is_swa) {
            std::string ip = lp + "self_attn.compressed_indexer.";
            plan_mat_rep(ip + "query_projection.weight",      L0.ix_wq_b,        L1 ? &L1->ix_wq_b : nullptr);
            plan_mat_rep(ip + "token_key_projection.weight",  L0.ix_wk,          L1 ? &L1->ix_wk : nullptr);
            plan_f32_rep(ip + "token_key_norm.weight",        L0.d_ix_tok_k_norm, L1 ? &L1->d_ix_tok_k_norm : nullptr);
            plan_f32_rep(ip + "key_value_projection.weight",  L0.d_ix_w_val,     L1 ? &L1->d_ix_w_val : nullptr);
            plan_f32_rep(ip + "key_gate_projection.weight",   L0.d_ix_w_gate,    L1 ? &L1->d_ix_w_gate : nullptr);
            plan_f32_rep(ip + "intra_group_ape",              L0.d_ix_pos_bias,  L1 ? &L1->d_ix_pos_bias : nullptr);
            plan_f32_rep(ip + "key_norm.weight",              L0.d_ix_key_norm,  L1 ? &L1->d_ix_key_norm : nullptr);
            plan_mat_rep(ip + "head_weight_projection.weight", L0.ix_head_w_proj, L1 ? &L1->ix_head_w_proj : nullptr);
        }

        plan_f32_rep(lp + "post_attention_layernorm.weight", L0.d_post_attn_ln, L1 ? &L1->d_post_attn_ln : nullptr);
        if (!L0.is_moe) {
            int i_loc = cfg_.intermediate_size / tp_size_;
            plan_f32_rep(lp + "mlp.post_fc2_norm.weight", L0.d_post_mlp_norm, L1 ? &L1->d_post_mlp_norm : nullptr);
            plan_mat_row_tp(lp + "mlp.gate_proj.weight", 0, i_loc, i_loc, i_loc, L0.dense_gate, L1 ? &L1->dense_gate : nullptr);
            plan_mat_row_tp(lp + "mlp.up_proj.weight",   0, i_loc, i_loc, i_loc, L0.dense_up,   L1 ? &L1->dense_up : nullptr);
            plan_mat_col_tp(lp + "mlp.down_proj.weight", 0, i_loc, i_loc, i_loc, L0.dense_down, L1 ? &L1->dense_down : nullptr);
        } else {
            int sh_loc = (cfg_.moe_intermediate_size * cfg_.n_shared_experts) / tp_size_;
            plan_f32_rep(lp + "mlp.combine_output_norm.weight", L0.d_post_mlp_norm, L1 ? &L1->d_post_mlp_norm : nullptr);
            const auto* rg_e = req_tensor(lp + "mlp.gate.weight");
            if (static_cast<Codec>(rg_e->codec) == Codec::FP32) {
                int rg_r = static_cast<int>(rg_e->shape[0]), rg_c = static_cast<int>(rg_e->shape[1]);
                size_t nb = static_cast<size_t>(rg_r) * rg_c * 2;
                void* dp[2] = {nullptr, nullptr};
                for (int r = 0; r < tp_size_; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    auto& rg = ranks_[r].layers[l].router_gate;
                    rg.rows = rg_r; rg.cols = rg_c; rg.codec = Codec::BF16; rg.bytes = nb;
                    ROQ_HIP_CHECK(hipMalloc(&rg.d_ptr, nb));
                    dp[r] = rg.d_ptr;
                    ranks_[r].vram_bytes += nb;
                }
                uint32_t tag = static_cast<uint32_t>(cpu_tasks.size());
                CpuTask t;
                t.te = rg_e; t.kind = CpuKind::ROUTER_F32_TO_BF16_REP;
                t.d_dst[0] = dp[0]; t.d_dst[1] = dp[1]; t.rows = rg_r; t.cols = rg_c;
                cpu_tasks.push_back(t);
                cpu_jobs.push_back({rg_e->data_offset, rg_e->data_bytes, tag});
            } else {
                plan_mat_rep(lp + "mlp.gate.weight", L0.router_gate, L1 ? &L1->router_gate : nullptr);
            }
            plan_f32_rep(lp + "mlp.gate.e_score_correction_bias", L0.d_router_bias, L1 ? &L1->d_router_bias : nullptr);
            plan_mat_rep(lp + "mlp.routed_expert_down_proj.weight", L0.pre_expert_proj, L1 ? &L1->pre_expert_proj : nullptr);
            plan_mat_rep(lp + "mlp.routed_expert_up_proj.weight",   L0.post_expert_proj, L1 ? &L1->post_expert_proj : nullptr);
            plan_mat_row_tp(lp + "mlp.shared_experts.gate_proj.weight", 0, sh_loc, sh_loc, sh_loc, L0.shared_gate, L1 ? &L1->shared_gate : nullptr);
            plan_mat_row_tp(lp + "mlp.shared_experts.up_proj.weight",   0, sh_loc, sh_loc, sh_loc, L0.shared_up,   L1 ? &L1->shared_up : nullptr);
            plan_mat_col_tp(lp + "mlp.shared_experts.down_proj.weight", 0, sh_loc, sh_loc, sh_loc, L0.shared_down, L1 ? &L1->shared_down : nullptr);

            auto plan_exp = [&](const std::string& tname, int e_rows, int e_cols, bool is_w13) {
                const auto* e = req_tensor(tname);
                Codec c = static_cast<Codec>(e->codec);
                size_t per_e = e->data_bytes / cfg_.n_routed_experts;
                size_t slice_b = static_cast<size_t>(local_E) * per_e;
                for (int r = 0; r < tp_size_; ++r) {
                    auto& L = ranks_[r].layers[l];
                    DeviceMatrix& dst = is_w13 ? L.experts_w13 : L.experts_w2;
                    dst.rows = e_rows; dst.cols = e_cols; dst.codec = c;
                    dst.hadamard_seed = e->hadamard_seed;
                    dst.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
                    dst.bytes = slice_b;
                    uint64_t foff = e->data_offset + static_cast<uint64_t>(r * local_E) * per_e;
                    if (exp_in_vram[l]) {
                        ROQ_HIP_CHECK(hipSetDevice(r));
                        ROQ_HIP_CHECK(hipMalloc(&dst.d_ptr, slice_b));
                        ranks_[r].vram_bytes += slice_b;
                        L.experts_from_pool = false;
                        direct_xfers.push_back({foff, slice_b, dst.d_ptr, nullptr, r, 1, false, false});
                    } else {
                        uint8_t* slot_ptr = static_cast<uint8_t*>(ranks_[r].d_gtt_pool) + gtt_cursor[r];
                        dst.d_ptr = slot_ptr;
                        dst.is_host_pinned = true;
                        gtt_cursor[r] += align_up(slice_b, 4096);
                        L.experts_from_pool = true;
                        direct_xfers.push_back({foff, slice_b, slot_ptr, nullptr, r, 1, true, false});
                    }
                }
            };
            plan_exp(lp + "mlp.experts.gate_up_proj", 2 * cfg_.moe_intermediate_size, cfg_.moe_hidden_size, true);
            plan_exp(lp + "mlp.experts.down_proj",    cfg_.moe_hidden_size, cfg_.moe_intermediate_size,     false);
        }
    }

    // Execute Stage A: Zero-Copy Zero-Drain Direct NVMe -> Pinned Ring -> Dual-GPU H2D / GTT!
    DualGpuAsyncUploader uploader(tp_size_);
    TransferStats st_direct = uploader.stream_batch(rd.fast_io(), std::move(direct_xfers));

    // Execute Stage B: Read-Once Prefetch Pipeline for CPU-transformed / col-sliced tensors!
    TransferStats st_cpu{};
    if (!cpu_jobs.empty()) {
        st_cpu = RoqPrefetchPipeline::run(rd.fast_io(), std::move(cpu_jobs),
            [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                const auto& t = cpu_tasks[j.tag];
                switch (t.kind) {
                    case CpuKind::F32_FULL_REP: {
                        size_t n = static_cast<size_t>(t.count[0]);
                        std::vector<float> tmp(n);
                        const uint16_t* b = reinterpret_cast<const uint16_t*>(data);
                        for (size_t k = 0; k < n; ++k) tmp[k] = h_bf16_to_f32(b[k]);
                        uploader.upload_host_replicated_async(t.d_dst[0], t.d_dst[1], tmp.data(), n * sizeof(float));
                        break;
                    }
                    case CpuKind::F32_SLICE_TP: {
                        const uint16_t* b = reinterpret_cast<const uint16_t*>(data);
                        for (int r = 0; r < tp_size_; ++r) {
                            std::vector<float> tmp(static_cast<size_t>(t.count[r]));
                            for (int k = 0; k < t.count[r]; ++k) tmp[k] = h_bf16_to_f32(b[t.start[r] + k]);
                            uploader.upload_host_async(r, t.d_dst[r], tmp.data(), tmp.size() * sizeof(float));
                        }
                        break;
                    }
                    case CpuKind::MAT_FULL_SOA_REP: {
                        std::vector<uint8_t> soa(bytes);
                        parallel_memcpy(soa.data(), data, bytes);
                        repack_matrix_aos_to_soa(soa.data(), t.rows, t.cols, t.codec);
                        uploader.upload_host_replicated_async(t.d_dst[0], t.d_dst[1], soa.data(), bytes);
                        break;
                    }
                    case CpuKind::MAT_ROW_SLICE_TP: {
                        for (int r = 0; r < tp_size_; ++r) {
                            auto sl = slice_roq_rows(data, t.rows, t.cols, t.codec, t.start[r], t.count[r]);
                            if (t.needs_soa) repack_matrix_aos_to_soa(sl.data(), t.count[r], t.cols, t.codec);
                            uploader.upload_host_async(r, t.d_dst[r], sl.data(), sl.size());
                        }
                        break;
                    }
                    case CpuKind::MAT_COL_SLICE_TP: {
                        for (int r = 0; r < tp_size_; ++r) {
                            std::vector<uint8_t> sl;
                            if (t.codec == Codec::BF16) {
                                sl.resize(static_cast<size_t>(t.rows) * t.count[r] * 2);
                                const uint16_t* sb = reinterpret_cast<const uint16_t*>(data);
                                uint16_t* db = reinterpret_cast<uint16_t*>(sl.data());
                                for (int row = 0; row < t.rows; ++row) {
                                    std::memcpy(db + static_cast<size_t>(row) * t.count[r],
                                                sb + static_cast<size_t>(row) * t.cols + t.start[r],
                                                static_cast<size_t>(t.count[r]) * 2);
                                }
                            } else {
                                sl = slice_roq_cols(data, t.rows, t.cols, t.codec, t.start[r], t.count[r]);
                            }
                            if (t.needs_soa) repack_matrix_aos_to_soa(sl.data(), t.rows, t.count[r], t.codec);
                            uploader.upload_host_async(r, t.d_dst[r], sl.data(), sl.size());
                        }
                        break;
                    }
                    case CpuKind::ROUTER_F32_TO_BF16_REP: {
                        size_t n_el = static_cast<size_t>(t.rows) * t.cols;
                        const float* fp = reinterpret_cast<const float*>(data);
                        std::vector<uint16_t> bf(n_el);
                        for (size_t k = 0; k < n_el; ++k) bf[k] = h_f32_to_bf16(fp[k]);
                        uploader.upload_host_replicated_async(t.d_dst[0], t.d_dst[1], bf.data(), n_el * 2);
                        break;
                    }
                }
            }, 256ULL * 1024 * 1024, true);
        uploader.sync_all();
    }

    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, false, r);
    }

    // 3. Load embedded 27L ViT and DFly2.1 speculative draft model if present in .roq
    if (const char* sv = std::getenv("ROQ_SKIP_VISION"); sv && sv[0] == '1') {
        printf("[Hy4Vision] Skipped (ROQ_SKIP_VISION=1, text-only mode)\n");
    } else {
        vision_.load_from_roq(*roq_reader_, cfg_, 0);
    }
    load_dfly_from_roq();
    loaded_ = true;

    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    double io_gb = static_cast<double>(st_direct.total_file_bytes + st_cpu.total_file_bytes) / 1e9;
    printf("[Hy4.1] Loaded ROQ checkpoint in %.2fs (%.2f GB/s %s | TP=%d, VRAM=%.2f GB, GTT=%.2f GB, DFly2.1=%s, Vision=%s)\n",
           tot_sec, io_gb / std::max(tot_sec, 1e-6),
           st_direct.used_warm_cache ? "WARM-cache" : (st_direct.used_o_direct ? "COLD-uring-direct" : (st_direct.used_io_uring ? "COLD-uring" : "COLD-pread")),
           tp_size_, vram_used_gb(),
           (ranks_[0].gtt_bytes + (tp_size_ == 2 ? ranks_[1].gtt_bytes : 0)) / 1e9,
           has_mtp_ ? "ON" : "OFF",
           vision_.is_loaded() ? "ON" : "OFF");
    fflush(stdout);
}

void HyV4FlashEngine::load_bf16_reference(const std::string& model_dir, int tp_size,
                                          int max_ctx, int max_prefill_chunk) {
    free_all();
    verify_gfx1201_devices(tp_size);
    tp_size_ = tp_size;
    kv_codec_ = KVCodec::BF16;
    max_prefill_chunk_ = std::min(max_prefill_chunk, 256);
    bf16_ref_mode_ = true;

    cfg_ = HyV4FlashConfig::from_config_json(model_dir + "/config.json");
    max_ctx_ = std::min(max_ctx, cfg_.max_position_embeddings);
    st_ref_ = std::make_unique<SafeTensorsDir>(model_dir);

    if (tp_size_ == 2) {
        comm_.init();
        tp2_runner_.start();
    }

    // 1. Mount zero-VRAM mmap'd native BF16 Engram tables [4] (exact _fp8_round_trip on lookup!)
    engram_tables_.clear();
    for (int slot = 0; slot < static_cast<int>(cfg_.engram_layer_ids_1based.size()); ++slot) {
        int lid1 = cfg_.engram_layer_ids_1based[slot];
        int l0   = lid1 - 1;
        std::string lp = "model.layers." + std::to_string(l0) + ".engram_layer.";
        if (!st_ref_->has_tensor(lp + "lookup_table") ||
            !st_ref_->has_tensor(lp + "multi_head_embedding.embedding.weight")) continue;

        Hy4EngramHostTable tab;
        tab.layer_idx       = l0;
        tab.layer_id_1based = lid1;
        tab.num_heads       = cfg_.engram_num_heads();
        tab.head_dim        = cfg_.engram_head_dim();
        tab.ngram_size      = cfg_.engram_max_ngram_size;
        tab.heads_per_ngram = cfg_.engram_n_head_per_ngram;
        tab.pad_id          = cfg_.engram_pad_id;
        tab.head_vocab_sizes = cfg_.engram_head_vocab_sizes[slot];
        tab.head_offsets.resize(tab.num_heads, 0);
        int64_t off = 0;
        for (int h = 0; h < tab.num_heads; ++h) {
            tab.head_offsets[h] = off;
            off += tab.head_vocab_sizes[h];
        }
        tab.num_embeddings = off;

        const auto& lti = st_ref_->info(lp + "lookup_table");
        size_t lt_n = static_cast<size_t>(lti.shape[0]);
        tab.lookup_table.resize(lt_n);
        std::memcpy(tab.lookup_table.data(), st_ref_->data_ptr(lp + "lookup_table"), lt_n * sizeof(int32_t));
        int32_t max_comp = 0;
        for (int32_t v : tab.lookup_table) if (v > max_comp) max_comp = v;
        tab.multipliers = hy4_draw_hash_multipliers(cfg_.engram_seed, lid1, max_comp + 1, tab.ngram_size);
        tab.storage_mode = 0; // Native BF16 + exact FP8 round-trip!
        tab.h_data = static_cast<const uint8_t*>(st_ref_->data_ptr(lp + "multi_head_embedding.embedding.weight"));
        engram_tables_.push_back(std::move(tab));
    }

    // 2. Load non-expert weights to VRAM + mount host-mmap pointers for 512 BF16 experts
    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
        if (tp_size_ == 2) {
            int least_p = 0, greatest_p = 0;
            ROQ_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_p, &greatest_p));
            ROQ_HIP_CHECK(hipStreamCreateWithPriority(&rs.comm_stream, hipStreamNonBlocking, greatest_p));
            rs.ovl_events.resize(static_cast<size_t>(cfg_.num_hidden_layers) * 4, nullptr);
            for (hipEvent_t& ev : rs.ovl_events) {
                ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
        }

        CodebookBundle hcb = build_universal_codebooks();
        dev_cb_[r].upload(hcb, r);

        int v_half = align_up(cfg_.vocab_size / tp_size_, 128);
        rs.vocab_start = (r == 0) ? 0 : v_half;
        rs.vocab_count = (r == 0) ? std::min(v_half, cfg_.vocab_size) : (cfg_.vocab_size - rs.vocab_start);

        rs.tok_emb         = load_st_bf16_mat(*st_ref_, "model.embed_tokens.weight", r, rs.vram_bytes);
        rs.d_hc_head_fn    = upload_f32_vec(st_ref_->read_as_fp32("model.hc_head.hc_head_fn"),    r, rs.vram_bytes);
        rs.d_hc_head_base  = upload_f32_vec(st_ref_->read_as_fp32("model.hc_head.hc_head_base"),  r, rs.vram_bytes);
        rs.d_hc_head_scale = upload_f32_vec(st_ref_->read_as_fp32("model.hc_head.hc_head_scale"), r, rs.vram_bytes);
        rs.d_final_norm    = upload_f32_vec(st_ref_->read_as_fp32("model.norm.weight"),           r, rs.vram_bytes);
        rs.lm_head         = load_st_bf16_mat(*st_ref_, "lm_head.weight", r, rs.vram_bytes, rs.vocab_start, rs.vocab_count);

        rs.layers.resize(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& L = rs.layers[l];
            L.layer_id    = l;
            L.is_swa      = cfg_.is_swa(l);
            L.is_moe      = cfg_.is_moe(l);
            L.dsa_slot    = cfg_.dsa_slot(l);
            L.swa_slot    = cfg_.swa_slot(l);
            int n_heads   = cfg_.layer_num_heads(l);
            L.local_heads = n_heads / tp_size_;
            int h_start   = r * L.local_heads;
            std::string lp = "model.layers." + std::to_string(l) + ".";

            int eslot = cfg_.engram_slot(l);
            if (eslot >= 0) {
                std::string ep = lp + "engram_layer.";
                L.engram.present = true;
                L.engram.engram_slot = eslot;
                std::vector<float> hn(cfg_.engram_total_dim());
                for (int h = 0; h < cfg_.engram_num_heads(); ++h) {
                    auto v = st_ref_->read_as_fp32(ep + "lookup_per_head_norms." + std::to_string(h) + ".weight");
                    std::memcpy(hn.data() + h * cfg_.engram_head_dim(), v.data(), v.size() * sizeof(float));
                }
                L.engram.d_head_norms = upload_f32_vec(hn, r, rs.vram_bytes);
                L.engram.value_proj   = load_st_bf16_mat(*st_ref_, ep + "value_proj.weight", r, rs.vram_bytes);
                L.engram.d_value_bias = upload_f32_vec(st_ref_->read_as_fp32(ep + "value_proj.bias"), r, rs.vram_bytes);

                // Concatenate key_projs.{0..3} into one [4*3072, 1536] matrix!
                std::vector<uint16_t> kp_cat(static_cast<size_t>(cfg_.hc_mult) * cfg_.hidden_size * cfg_.engram_total_dim());
                std::vector<float>    kb_cat(static_cast<size_t>(cfg_.hc_mult) * cfg_.hidden_size);
                std::vector<float>    nk_cat(static_cast<size_t>(cfg_.hc_mult) * cfg_.hidden_size);
                std::vector<float>    nq_cat(static_cast<size_t>(cfg_.hc_mult) * cfg_.hidden_size);
                std::vector<float>    sc_cat(static_cast<size_t>(cfg_.hc_mult) * cfg_.hidden_size);
                for (int hc = 0; hc < cfg_.hc_mult; ++hc) {
                    std::string hcs = std::to_string(hc);
                    auto kw = st_ref_->read_as_bf16(ep + "key_projs." + hcs + ".weight");
                    auto kb = st_ref_->read_as_fp32(ep + "key_projs." + hcs + ".bias");
                    auto nk = st_ref_->read_as_fp32(ep + "norm_key." + hcs + ".weight");
                    auto nq = st_ref_->read_as_fp32(ep + "norm_query." + hcs + ".weight");
                    auto sc = st_ref_->read_as_fp32(ep + "unified_per_hc_scales." + hcs);
                    std::memcpy(kp_cat.data() + static_cast<size_t>(hc) * kw.size(), kw.data(), kw.size() * 2);
                    std::memcpy(kb_cat.data() + static_cast<size_t>(hc) * cfg_.hidden_size, kb.data(), kb.size() * 4);
                    std::memcpy(nk_cat.data() + static_cast<size_t>(hc) * cfg_.hidden_size, nk.data(), nk.size() * 4);
                    std::memcpy(nq_cat.data() + static_cast<size_t>(hc) * cfg_.hidden_size, nq.data(), nq.size() * 4);
                    std::memcpy(sc_cat.data() + static_cast<size_t>(hc) * cfg_.hidden_size, sc.data(), sc.size() * 4);
                }
                L.engram.key_projs_cat.rows  = cfg_.hc_mult * cfg_.hidden_size;
                L.engram.key_projs_cat.cols  = cfg_.engram_total_dim();
                L.engram.key_projs_cat.codec = Codec::BF16;
                L.engram.key_projs_cat.bytes = kp_cat.size() * 2;
                ROQ_HIP_CHECK(hipMalloc(&L.engram.key_projs_cat.d_ptr, L.engram.key_projs_cat.bytes));
                ROQ_HIP_CHECK(hipMemcpy(L.engram.key_projs_cat.d_ptr, kp_cat.data(), L.engram.key_projs_cat.bytes, hipMemcpyHostToDevice));
                rs.vram_bytes += L.engram.key_projs_cat.bytes;
                L.engram.d_key_bias_cat = upload_f32_vec(kb_cat, r, rs.vram_bytes);
                L.engram.d_norm_key     = upload_f32_vec(nk_cat, r, rs.vram_bytes);
                L.engram.d_norm_query   = upload_f32_vec(nq_cat, r, rs.vram_bytes);
                L.engram.d_pre_gamma    = upload_f32_vec(st_ref_->read_as_fp32(ep + "unified_pre_gamma"), r, rs.vram_bytes);
                L.engram.d_hc_scales    = upload_f32_vec(sc_cat, r, rs.vram_bytes);
            }

            L.d_hc_attn_fn    = upload_f32_vec(st_ref_->read_as_fp32(lp + "hc_attn_layer.hc_pre.hc_fn"),    r, rs.vram_bytes);
            L.d_hc_attn_base  = upload_f32_vec(st_ref_->read_as_fp32(lp + "hc_attn_layer.hc_pre.hc_base"),  r, rs.vram_bytes);
            L.d_hc_attn_scale = upload_f32_vec(st_ref_->read_as_fp32(lp + "hc_attn_layer.hc_pre.hc_scale"), r, rs.vram_bytes);
            L.d_hc_mlp_fn     = upload_f32_vec(st_ref_->read_as_fp32(lp + "hc_mlp_layer.hc_pre.hc_fn"),     r, rs.vram_bytes);
            L.d_hc_mlp_base   = upload_f32_vec(st_ref_->read_as_fp32(lp + "hc_mlp_layer.hc_pre.hc_base"),   r, rs.vram_bytes);
            L.d_hc_mlp_scale  = upload_f32_vec(st_ref_->read_as_fp32(lp + "hc_mlp_layer.hc_pre.hc_scale"),  r, rs.vram_bytes);

            L.d_input_norm     = upload_f32_vec(st_ref_->read_as_fp32(lp + "input_layernorm.weight"), r, rs.vram_bytes);
            L.d_post_attn_norm = upload_f32_vec(st_ref_->read_as_fp32(lp + "self_attn.post_proj_norm.weight"), r, rs.vram_bytes);
            L.d_q_a_norm       = upload_f32_vec(st_ref_->read_as_fp32(lp + "self_attn.q_a_layernorm.weight"), r, rs.vram_bytes);
            L.d_kv_a_norm      = upload_f32_vec(st_ref_->read_as_fp32(lp + "self_attn.kv_a_layernorm.weight"), r, rs.vram_bytes);
            {
                auto sk = st_ref_->read_as_fp32(lp + "self_attn.learnable_sink_param");
                std::vector<float> sub(sk.begin() + h_start, sk.begin() + h_start + L.local_heads);
                L.d_sinks = upload_f32_vec(sub, r, rs.vram_bytes);
            }
            L.q_a_proj  = load_st_bf16_mat(*st_ref_, lp + "self_attn.q_a_proj.weight", r, rs.vram_bytes);
            L.q_b_proj  = load_st_bf16_mat(*st_ref_, lp + "self_attn.q_b_proj.weight", r, rs.vram_bytes,
                                           h_start * cfg_.qk_head_dim(), L.local_heads * cfg_.qk_head_dim());
            L.kv_a_proj = load_st_bf16_mat(*st_ref_, lp + "self_attn.kv_a_proj_with_mqa.weight", r, rs.vram_bytes);
            load_st_kv_b_absorbed(*st_ref_, lp + "self_attn.kv_b_proj.weight",
                                  h_start, L.local_heads, cfg_.qk_nope_head_dim, cfg_.v_head_dim, cfg_.kv_lora_rank,
                                  r, rs.vram_bytes, L.d_w_uk_t, L.d_w_uv, L.kv_b_codec);
            L.gate_proj = load_st_bf16_mat(*st_ref_, lp + "self_attn.linear_gate.weight", r, rs.vram_bytes,
                                           h_start * cfg_.v_head_dim, L.local_heads * cfg_.v_head_dim);
            L.o_proj    = load_st_bf16_mat(*st_ref_, lp + "self_attn.o_proj.weight", r, rs.vram_bytes,
                                           0, -1, h_start * cfg_.v_head_dim, L.local_heads * cfg_.v_head_dim);

            if (!L.is_swa) {
                std::string ip = lp + "self_attn.compressed_indexer.";
                L.ix_wq_b         = load_st_bf16_mat(*st_ref_, ip + "query_projection.weight", r, rs.vram_bytes);
                L.ix_wk           = load_st_bf16_mat(*st_ref_, ip + "token_key_projection.weight", r, rs.vram_bytes);
                L.d_ix_tok_k_norm = upload_f32_vec(st_ref_->read_as_fp32(ip + "token_key_norm.weight"), r, rs.vram_bytes);
                L.d_ix_w_val      = upload_f32_vec(st_ref_->read_as_fp32(ip + "key_value_projection.weight"), r, rs.vram_bytes);
                L.d_ix_w_gate     = upload_f32_vec(st_ref_->read_as_fp32(ip + "key_gate_projection.weight"), r, rs.vram_bytes);
                L.d_ix_pos_bias   = upload_f32_vec(st_ref_->read_as_fp32(ip + "intra_group_ape"), r, rs.vram_bytes);
                L.d_ix_key_norm   = upload_f32_vec(st_ref_->read_as_fp32(ip + "key_norm.weight"), r, rs.vram_bytes);
                L.ix_head_w_proj  = load_st_bf16_mat(*st_ref_, ip + "head_weight_projection.weight", r, rs.vram_bytes);
            }

            L.d_post_attn_ln = upload_f32_vec(st_ref_->read_as_fp32(lp + "post_attention_layernorm.weight"), r, rs.vram_bytes);
            if (!L.is_moe) {
                int i_loc = cfg_.intermediate_size / tp_size_;
                int i_st  = r * i_loc;
                L.d_post_mlp_norm = upload_f32_vec(st_ref_->read_as_fp32(lp + "mlp.post_fc2_norm.weight"), r, rs.vram_bytes);
                L.dense_gate = load_st_bf16_mat(*st_ref_, lp + "mlp.gate_proj.weight", r, rs.vram_bytes, i_st, i_loc);
                L.dense_up   = load_st_bf16_mat(*st_ref_, lp + "mlp.up_proj.weight",   r, rs.vram_bytes, i_st, i_loc);
                L.dense_down = load_st_bf16_mat(*st_ref_, lp + "mlp.down_proj.weight", r, rs.vram_bytes, 0, -1, i_st, i_loc);
            } else {
                int sh_loc = (cfg_.moe_intermediate_size * cfg_.n_shared_experts) / tp_size_;
                int sh_st  = r * sh_loc;
                L.d_post_mlp_norm  = upload_f32_vec(st_ref_->read_as_fp32(lp + "mlp.combine_output_norm.weight"), r, rs.vram_bytes);
                L.router_gate      = load_st_bf16_mat(*st_ref_, lp + "mlp.gate.weight", r, rs.vram_bytes);
                L.d_router_bias    = upload_f32_vec(st_ref_->read_as_fp32(lp + "mlp.gate.e_score_correction_bias"), r, rs.vram_bytes);
                L.pre_expert_proj  = load_st_bf16_mat(*st_ref_, lp + "mlp.routed_expert_down_proj.weight", r, rs.vram_bytes);
                L.post_expert_proj = load_st_bf16_mat(*st_ref_, lp + "mlp.routed_expert_up_proj.weight", r, rs.vram_bytes);
                L.shared_gate      = load_st_bf16_mat(*st_ref_, lp + "mlp.shared_experts.gate_proj.weight", r, rs.vram_bytes, sh_st, sh_loc);
                L.shared_up        = load_st_bf16_mat(*st_ref_, lp + "mlp.shared_experts.up_proj.weight",   r, rs.vram_bytes, sh_st, sh_loc);
                L.shared_down      = load_st_bf16_mat(*st_ref_, lp + "mlp.shared_experts.down_proj.weight", r, rs.vram_bytes, 0, -1, sh_st, sh_loc);

                // Host-mmap active-expert staging (zero extra RAM/VRAM for 512 BF16 experts!)
                L.is_bf16_staged = true;
                L.h_bf16_w13_src = static_cast<const uint16_t*>(st_ref_->data_ptr(lp + "mlp.experts.gate_up_proj"));
                L.h_bf16_w2_src  = static_cast<const uint16_t*>(st_ref_->data_ptr(lp + "mlp.experts.down_proj"));
            }
        }

        rs.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, true, r);
    };

    if (tp_size_ == 2) {
        std::thread t0(load_rank, 0);
        std::thread t1(load_rank, 1);
        t0.join();
        t1.join();
    } else {
        load_rank(0);
    }

    vision_.load_from_safetensors(*st_ref_, cfg_, 0, false);
    load_dfly_from_safetensors(*st_ref_, /*quantize_ft=*/false);
    loaded_ = true;
    printf("[Hy4.1] Loaded BF16 SafeTensors reference (TP=%d, VRAM=%.2f GB, Active-Expert Host-Staged, Engram=%zu mmap, DFly2.1=%s, Vision=%s)\n",
           tp_size_, vram_used_gb(), engram_tables_.size(),
           has_mtp_ ? "ON" : "OFF", vision_.is_loaded() ? "ON" : "OFF");
    fflush(stdout);
}

ModelMetadata HyV4FlashEngine::metadata() const {
    ModelMetadata m;
    m.arch = ModelArch::HY_V4_FLASH;
    m.arch_name = "hy_v4_flash";
    m.model_name = cfg_.model_name;
    m.vocab_size = cfg_.vocab_size;
    m.hidden_size = cfg_.hidden_size;
    m.num_layers = cfg_.num_hidden_layers;
    m.max_position_embeddings = cfg_.max_position_embeddings;
    m.num_attention_heads = cfg_.num_attention_heads;
    m.num_kv_heads = 1; // MLA shared latent
    m.head_dim = cfg_.qk_head_dim();
    m.num_experts = cfg_.n_routed_experts;
    m.experts_per_tok = cfg_.num_experts_per_tok;
    m.eos_token_id = cfg_.eos_token_id;
    m.im_end_token_id = cfg_.eos_token_id;
    m.has_mtp = has_mtp_;
    m.has_vision = vision_.is_loaded();
    return m;
}

double HyV4FlashEngine::vram_used_gb() const {
    size_t tot = ranks_[0].vram_bytes + (tp_size_ == 2 ? ranks_[1].vram_bytes : 0) + vision_.vram_bytes();
    return static_cast<double>(tot) / 1e9 + lora_reg_.total_vram_gb();
}

int HyV4FlashEngine::load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale) {
    LoraAdapterHost host;
    host.load(adapter_path);

    LoraRegistry::Adapter ad;
    ad.name = name;
    ad.path = adapter_path;
    ad.default_scale = default_scale;
    ad.max_rank = host.max_rank();
    ad.total_adapter_modules = static_cast<int>(host.num_projections());

    int matched_logical = 0;

    if (const auto* p_lm = host.find("lm_head")) {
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
        std::string lp = "model.layers." + std::to_string(l) + ".";
        bind_full(host.find(lp + "self_attn.q_a_proj"),           [&](int r) { return &ranks_[r].layers[l].q_a_proj; });
        bind_col (host.find(lp + "self_attn.q_b_proj"),           [&](int r) { return &ranks_[r].layers[l].q_b_proj; });
        bind_full(host.find(lp + "self_attn.kv_a_proj_with_mqa"), [&](int r) { return &ranks_[r].layers[l].kv_a_proj; });
        bind_col (host.find_any({lp + "self_attn.linear_gate", lp + "self_attn.gate_proj"}),
                  [&](int r) { return &ranks_[r].layers[l].gate_proj; });
        bind_row (host.find(lp + "self_attn.o_proj"),             [&](int r) { return &ranks_[r].layers[l].o_proj; });

        if (!ranks_[0].layers[l].is_moe) {
            bind_col(host.find(lp + "mlp.gate_proj"), [&](int r) { return &ranks_[r].layers[l].dense_gate; });
            bind_col(host.find(lp + "mlp.up_proj"),   [&](int r) { return &ranks_[r].layers[l].dense_up; });
            bind_row(host.find(lp + "mlp.down_proj"), [&](int r) { return &ranks_[r].layers[l].dense_down; });
        } else {
            bind_full(host.find_any({lp + "mlp.routed_expert_down_proj", lp + "mlp.pre_expert_proj"}),
                      [&](int r) { return &ranks_[r].layers[l].pre_expert_proj; });
            bind_full(host.find_any({lp + "mlp.routed_expert_up_proj", lp + "mlp.post_expert_proj"}),
                      [&](int r) { return &ranks_[r].layers[l].post_expert_proj; });
            bind_col(host.find(lp + "mlp.shared_experts.gate_proj"), [&](int r) { return &ranks_[r].layers[l].shared_gate; });
            bind_col(host.find(lp + "mlp.shared_experts.up_proj"),   [&](int r) { return &ranks_[r].layers[l].shared_up; });
            bind_row(host.find(lp + "mlp.shared_experts.down_proj"), [&](int r) { return &ranks_[r].layers[l].shared_down; });
        }
    }

    ad.matched_modules = matched_logical;
    const double mb = static_cast<double>(ad.vram_bytes) / (1024.0 * 1024.0);
    const int tot_mods = ad.total_adapter_modules;
    const int max_r = ad.max_rank;
    lora_reg_.register_adapter(std::move(ad));
    printf("[Hy4.1-flash][LoRA] Loaded '%s' from %s (%d/%d modules matched, max_rank=%d, %.1f MB VRAM across TP=%d)\n",
           name.c_str(), adapter_path.c_str(), matched_logical, tot_mods, max_r, mb, tp_size_);
    return matched_logical;
}

bool HyV4FlashEngine::set_active_lora(const std::string& name, float scale_mul) {
    if (lora_reg_.active_name() == name && std::fabs(lora_reg_.active_scale() - scale_mul) < 1e-6f) {
        return true;
    }
    if (!lora_reg_.set_active(name, scale_mul)) return false;
    destroy_decode_graphs();
    return true;
}

double HyV4FlashEngine::estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const {
    // 30 SWA layers: fixed 1024-slot ring; 12 DSA layers: target_ctx latent slots + target_ctx/4 indexer groups
    bool use_fp8 = (kvc != KVCodec::BF16);
    size_t bytes_per_slot = use_fp8 ? (cfg_.kv_lora_rank + cfg_.kv_lora_rank / 32 + cfg_.qk_rope_head_dim * 2)
                                    : ((cfg_.kv_lora_rank + cfg_.qk_rope_head_dim) * 2);
    size_t swa_b = static_cast<size_t>(cfg_.num_swa_layers()) * 1024 * bytes_per_slot;
    size_t dsa_b = static_cast<size_t>(cfg_.num_dsa_layers()) * target_ctx * bytes_per_slot;
    size_t ix_b  = static_cast<size_t>(cfg_.num_dsa_layers()) * ((target_ctx + 3) / 4) * cfg_.index_head_dim * 2;
    return static_cast<double>((swa_b + dsa_b + ix_b) * tp_size_) / 1e9;
}

std::unique_ptr<ISequenceState> HyV4FlashEngine::create_sequence_state(int max_ctx, KVCodec kvc) {
    auto st = std::make_unique<HyV4FlashSequenceState>();
    int ctx = (max_ctx > 0) ? std::min(max_ctx, max_ctx_) : max_ctx_;
    st->allocate(cfg_, tp_size_, ctx, kvc);
    return st;
}

} // namespace roq
