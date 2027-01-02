// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/fast_io.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/mistral5_runtime.h"
#include "roq/safetensors.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace fs = std::filesystem;

namespace roq {

namespace {

std::atomic<uint64_t> g_m5_state_id_counter{1};

float* upload_fp32(const float* data, size_t n, int dev, size_t& vram, DualGpuAsyncUploader* up = nullptr) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    float* ptr = nullptr;
    size_t bytes = n * sizeof(float);
    ROQ_HIP_CHECK(hipMalloc(&ptr, bytes));
    if (up) {
        up->upload_host_async(dev, ptr, data, bytes);
    } else {
        ROQ_HIP_CHECK(hipMemcpy(ptr, data, bytes, hipMemcpyHostToDevice));
    }
    vram += bytes;
    return ptr;
}

float* upload_fp32_vec(const std::vector<float>& v, int dev, size_t& vram, DualGpuAsyncUploader* up = nullptr) {
    return upload_fp32(v.data(), v.size(), dev, vram, up);
}

DeviceMatrix upload_matrix_raw(const void* data, size_t bytes, Codec codec,
                               uint32_t seed, int rows, int cols,
                               int dev, size_t& vram, bool allow_soa = true,
                               bool to_gtt = false, size_t* gtt_out = nullptr,
                               uint32_t out_seed = 0, DualGpuAsyncUploader* up = nullptr) {
    ROQ_HIP_CHECK(hipSetDevice(dev));
    DeviceMatrix m;
    m.codec = codec;
    m.hadamard_seed = seed;
    m.out_fwht_seed = out_seed;
    m.rows = rows;
    m.cols = cols;
    m.bytes = bytes;
    m.is_host_pinned = to_gtt;

    if (to_gtt) {
        ROQ_HIP_CHECK(hipHostMalloc(&m.d_ptr, m.bytes, hipHostMallocMapped));
        parallel_memcpy(m.d_ptr, data, m.bytes);
        if (gtt_out) *gtt_out += m.bytes;
        return m;
    }

    if (allow_soa && codec_supports_soa(codec) && (cols % 128 == 0)) {
        std::vector<uint8_t> soa(bytes);
        parallel_memcpy(soa.data(), data, bytes);
        repack_matrix_aos_to_soa(soa.data(), rows, cols, codec);
        m.is_soa = true;
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        if (up) up->upload_host_async(dev, m.d_ptr, soa.data(), m.bytes);
        else ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, soa.data(), m.bytes, hipMemcpyHostToDevice));
    } else {
        ROQ_HIP_CHECK(hipMalloc(&m.d_ptr, m.bytes));
        if (up) up->upload_host_async(dev, m.d_ptr, data, m.bytes);
        else ROQ_HIP_CHECK(hipMemcpy(m.d_ptr, data, m.bytes, hipMemcpyHostToDevice));
    }
    vram += m.bytes;
    return m;
}

DeviceMatrix upload_bf16_slice_rows(const SafeTensorsDir& st, const std::string& name,
                                    int r0, int r_cnt, int cols, int dev, size_t& vram) {
    const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(name));
    size_t bytes = static_cast<size_t>(r_cnt) * cols * sizeof(uint16_t);
    return upload_matrix_raw(src + static_cast<size_t>(r0) * cols, bytes, Codec::BF16,
                             0, r_cnt, cols, dev, vram, false);
}

DeviceMatrix upload_bf16_slice_cols(const SafeTensorsDir& st, const std::string& name,
                                    int rows, int full_cols, int c0, int c_cnt, int dev, size_t& vram) {
    const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(name));
    std::vector<uint16_t> buf(static_cast<size_t>(rows) * c_cnt);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * c_cnt,
                    src + static_cast<size_t>(r) * full_cols + c0,
                    static_cast<size_t>(c_cnt) * sizeof(uint16_t));
    }
    return upload_matrix_raw(buf.data(), buf.size() * sizeof(uint16_t), Codec::BF16,
                             0, rows, c_cnt, dev, vram, false);
}

// Fuse multiple BF16 row-sliced matrices into one contiguous [sum(rows), K] matrix
DeviceMatrix upload_bf16_fused(const SafeTensorsDir& st,
                               const std::vector<std::tuple<std::string, int, int>>& parts,
                               int cols, int dev, size_t& vram) {
    int total_rows = 0;
    for (const auto& p : parts) total_rows += std::get<2>(p);
    std::vector<uint16_t> buf(static_cast<size_t>(total_rows) * cols);
    size_t dst_row = 0;
    for (const auto& p : parts) {
        const std::string& name = std::get<0>(p);
        int r0 = std::get<1>(p);
        int r_cnt = std::get<2>(p);
        const uint16_t* src = static_cast<const uint16_t*>(st.data_ptr(name));
        std::memcpy(buf.data() + dst_row * cols,
                    src + static_cast<size_t>(r0) * cols,
                    static_cast<size_t>(r_cnt) * cols * sizeof(uint16_t));
        dst_row += r_cnt;
    }
    return upload_matrix_raw(buf.data(), buf.size() * sizeof(uint16_t), Codec::BF16,
                             0, total_rows, cols, dev, vram, false);
}

// Load stacked 512E routed experts from SafeTensors MXFP4 with TP sharding along I -> I_local
void load_st_mxfp4_experts(const SafeTensorsDir& st, const std::string& prefix,
                           int E, int I, int L, int rank, int tp,
                           int dev, size_t& vram,
                           DeviceMatrix& out_w1, DeviceMatrix& out_w2,
                           bool to_gtt = false, size_t* gtt_out = nullptr) {
    int I_local = I / tp;
    int i0 = rank * I_local;

    size_t w1_exp_bytes = matrix_payload_bytes(I_local, L, Codec::ROQ_MXFP4);
    size_t w2_exp_bytes = matrix_payload_bytes(L, I_local, Codec::ROQ_MXFP4);

    // For GTT placement, write directly into pinned host buffer (avoids 2x peak RAM!)
    std::vector<uint8_t> h_w1_vec, h_w2_vec;
    uint8_t* p_w1 = nullptr;
    uint8_t* p_w2 = nullptr;
    size_t tot_w1 = static_cast<size_t>(E) * w1_exp_bytes;
    size_t tot_w2 = static_cast<size_t>(E) * w2_exp_bytes;
    if (to_gtt) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        ROQ_HIP_CHECK(hipHostMalloc(&p_w1, tot_w1, hipHostMallocMapped));
        ROQ_HIP_CHECK(hipHostMalloc(&p_w2, tot_w2, hipHostMallocMapped));
    } else {
        h_w1_vec.resize(tot_w1);
        h_w2_vec.resize(tot_w2);
        p_w1 = h_w1_vec.data();
        p_w2 = h_w2_vec.data();
    }

    int w1_st_w_stride = L / 2;
    int w1_st_s_stride = L / 32;
    int w2_st_w_stride = I / 2;
    int w2_st_s_stride = I / 32;
    int w2_col_blocks = I_local / 128;
    int w2_b0 = i0 / 128;

    int nthreads = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            int e0 = (E * t) / nthreads;
            int e1 = (E * (t + 1)) / nthreads;
            for (int e = e0; e < e1; ++e) {
                std::string p1w = prefix + ".experts." + std::to_string(e) + ".w1.weight";
                std::string p1s = prefix + ".experts." + std::to_string(e) + ".w1.weight_scale";
                std::string p2w = prefix + ".experts." + std::to_string(e) + ".w2.weight";
                std::string p2s = prefix + ".experts." + std::to_string(e) + ".w2.weight_scale";

                const uint8_t* s1w = static_cast<const uint8_t*>(st.data_ptr(p1w));
                const uint8_t* s1s = static_cast<const uint8_t*>(st.data_ptr(p1s));
                pack_safetensors_mxfp4_to_roq(
                    s1w + static_cast<size_t>(i0) * w1_st_w_stride,
                    s1s + static_cast<size_t>(i0) * w1_st_s_stride,
                    p_w1 + static_cast<size_t>(e) * w1_exp_bytes,
                    I_local, L);

                const uint8_t* s2w = static_cast<const uint8_t*>(st.data_ptr(p2w));
                const uint8_t* s2s = static_cast<const uint8_t*>(st.data_ptr(p2s));
                uint8_t* dst2 = p_w2 + static_cast<size_t>(e) * w2_exp_bytes;
                for (int r = 0; r < L; ++r) {
                    const uint8_t* wr = s2w + static_cast<size_t>(r) * w2_st_w_stride;
                    const uint8_t* sr = s2s + static_cast<size_t>(r) * w2_st_s_stride;
                    uint8_t* dr = dst2 + static_cast<size_t>(r) * w2_col_blocks * 68;
                    for (int b = 0; b < w2_col_blocks; ++b) {
                        int sb = w2_b0 + b;
                        std::memcpy(dr + b * 68, wr + sb * 64, 64);
                        std::memcpy(dr + b * 68 + 64, sr + sb * 4, 4);
                    }
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    if (to_gtt) {
        out_w1 = DeviceMatrix{p_w1, tot_w1, Codec::ROQ_MXFP4, 0, I_local, L, true, false};
        out_w2 = DeviceMatrix{p_w2, tot_w2, Codec::ROQ_MXFP4, 0, L, I_local, true, false};
        if (gtt_out) *gtt_out += tot_w1 + tot_w2;
    } else {
        out_w1 = upload_matrix_raw(p_w1, tot_w1, Codec::ROQ_MXFP4, 0, I_local, L, dev, vram, false);
        out_w2 = upload_matrix_raw(p_w2, tot_w2, Codec::ROQ_MXFP4, 0, L, I_local, dev, vram, false);
    }
}

// Fast Read-Once batch view over a small group of tensors (e.g. one Mistral-5 block):
// - WARM (cachestat): returns direct mmap pointers (zero extra RAM copy!)
// - COLD            : fetches all tensors in ONE sorted io_uring O_DIRECT batch into a single 4096-aligned slab!
struct M5FastTensorView {
    std::unordered_map<const TensorEntry*, const uint8_t*> ptrs;
    AlignedHostBuf slab;

    void prefetch(const RoqReader& rd, const std::vector<const TensorEntry*>& tes) {
        ptrs.clear();
        std::vector<const TensorEntry*> uniq;
        uniq.reserve(tes.size());
        for (const TensorEntry* te : tes) {
            if (!te || te->data_bytes == 0) continue;
            if (ptrs.find(te) == ptrs.end()) {
                ptrs[te] = nullptr;
                uniq.push_back(te);
            }
        }
        if (uniq.empty()) return;
        std::sort(uniq.begin(), uniq.end(),
                  [](const TensorEntry* a, const TensorEntry* b) { return a->data_offset < b->data_offset; });

        uint64_t min_off = uniq.front()->data_offset;
        uint64_t max_end = 0;
        for (const TensorEntry* te : uniq) max_end = std::max(max_end, te->data_offset + te->data_bytes);

        if (rd.fast_io().is_warm(min_off, max_end - min_off)) {
            for (const TensorEntry* te : uniq) {
                ptrs[te] = static_cast<const uint8_t*>(rd.tensor_ptr(*te));
            }
            return;
        }

        size_t tot = 0;
        std::vector<size_t> offs(uniq.size(), 0);
        std::vector<size_t> alens(uniq.size(), 0);
        for (size_t i = 0; i < uniq.size(); ++i) {
            offs[i] = tot;
            size_t alen = std::min<size_t>(rd.file_size() - uniq[i]->data_offset,
                                           align_up(uniq[i]->data_bytes, 4096));
            alens[i] = alen;
            tot += align_up(alen, 4096);
        }
        slab.allocate(tot, false);
        std::vector<ReadRange> ranges;
        ranges.reserve(uniq.size());
        for (size_t i = 0; i < uniq.size(); ++i) {
            ptrs[uniq[i]] = slab.ptr + offs[i];
            ranges.push_back({uniq[i]->data_offset, slab.ptr + offs[i], alens[i]});
        }
        rd.fast_io().read_batch_smart(ranges, true, FastIOMode::URING);
    }

    const void* get(const RoqReader& rd, const TensorEntry* te) const {
        auto it = ptrs.find(te);
        if (it != ptrs.end() && it->second != nullptr) return it->second;
        return rd.tensor_ptr(*te);
    }
};

// Helper for .roq loading: load a matrix tensor with optional row or col sharding
DeviceMatrix load_roq_matrix(const RoqReader& rd, const std::string& name,
                             int rank, int tp, int split_mode /*0=rep, 1=row, 2=col*/,
                             int dev, size_t& vram, bool allow_soa = true,
                             const M5FastTensorView* tv = nullptr, DualGpuAsyncUploader* up = nullptr) {
    const TensorEntry* te = rd.find_tensor(name);
    if (!te) throw std::runtime_error("Mistral5 .roq missing tensor: " + name);
    Codec c = static_cast<Codec>(te->codec);
    int rows = static_cast<int>(te->shape[0]);
    int cols = static_cast<int>(te->shape[1]);
    const void* ptr = tv ? tv->get(rd, te) : rd.tensor_ptr(*te);
    uint32_t out_seed = (te->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(te->hadamard_seed) : 0u;

    if (tp == 1 || split_mode == 0) {
        return upload_matrix_raw(ptr, te->data_bytes, c, te->hadamard_seed, rows, cols, dev, vram, allow_soa, false, nullptr, out_seed, up);
    } else if (split_mode == 1) {
        int r_local = rows / tp;
        auto sl = slice_roq_rows(ptr, rows, cols, c, rank * r_local, r_local);
        return upload_matrix_raw(sl.data(), sl.size(), c, te->hadamard_seed, r_local, cols, dev, vram, allow_soa, false, nullptr, out_seed, up);
    } else {
        int c_local = cols / tp;
        auto sl = slice_roq_cols(ptr, rows, cols, c, rank * c_local, c_local);
        return upload_matrix_raw(sl.data(), sl.size(), c, te->hadamard_seed, rows, c_local, dev, vram, allow_soa, false, nullptr, out_seed, up);
    }
}

// Helper for .roq loading: fuse multiple ROQ matrices that share the same codec & seed (or slice rows per part)
DeviceMatrix load_roq_fused_rows(const RoqReader& rd,
                                 const std::vector<std::tuple<std::string, int, int>>& parts,
                                 int cols, int dev, size_t& vram,
                                 const M5FastTensorView* tv = nullptr, DualGpuAsyncUploader* up = nullptr) {
    // Check codec & seed of first part; all fused parts in Mistral-5 share the same dense codec & seed!
    const TensorEntry* te0 = rd.find_tensor(std::get<0>(parts[0]));
    if (!te0) throw std::runtime_error("Mistral5 .roq missing fused tensor: " + std::get<0>(parts[0]));
    Codec c = static_cast<Codec>(te0->codec);
    uint32_t seed = te0->hadamard_seed;
    uint32_t out_seed = (te0->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(seed) : 0u;

    int total_rows = 0;
    for (const auto& p : parts) total_rows += std::get<2>(p);

    size_t scale_hdr = row_scales_padded_bytes(total_rows, c);
    std::vector<uint8_t> out(matrix_payload_bytes(total_rows, cols, c), 0);
    float* dst_scales = (scale_hdr > 0) ? reinterpret_cast<float*>(out.data()) : nullptr;
    uint8_t* dst_body = out.data() + scale_hdr;

    if (is_ft_codec(c)) {
        size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(c);
        int cur_r = 0;
        for (const auto& p : parts) {
            const std::string& name = std::get<0>(p);
            int r0 = std::get<1>(p), r_cnt = std::get<2>(p);
            const TensorEntry* te = rd.find_tensor(name);
            if (!te) throw std::runtime_error("Mistral5 .roq missing fused part: " + name);
            int full_rows = static_cast<int>(te->shape[0]);
            const uint8_t* src = static_cast<const uint8_t*>(tv ? tv->get(rd, te) : rd.tensor_ptr(*te));
            size_t src_hdr = row_scales_padded_bytes(full_rows, c);
            if (dst_scales) {
                std::memcpy(dst_scales + cur_r, reinterpret_cast<const float*>(src) + r0, static_cast<size_t>(r_cnt) * sizeof(float));
            }
            std::memcpy(dst_body + static_cast<size_t>(cur_r / 16) * trow_b,
                        src + src_hdr + static_cast<size_t>(r0 / 16) * trow_b,
                        static_cast<size_t>(r_cnt / 16) * trow_b);
            cur_r += r_cnt;
        }
        return upload_matrix_raw(out.data(), out.size(), c, seed, total_rows, cols, dev, vram, false, false, nullptr, out_seed, up);
    }

    size_t blk_bytes = block_bytes_for_codec(c);
    int blocks_per_row = (cols + static_cast<int>(ROQ_BLOCK_ELEMS) - 1) / static_cast<int>(ROQ_BLOCK_ELEMS);
    size_t row_body_bytes = (c == Codec::BF16 || c == Codec::FP16)
                                ? (static_cast<size_t>(cols) * 2)
                                : (c == Codec::FP32 ? static_cast<size_t>(cols) * 4
                                                    : static_cast<size_t>(blocks_per_row) * blk_bytes);

    int cur_r = 0;
    for (const auto& p : parts) {
        const std::string& name = std::get<0>(p);
        int r0 = std::get<1>(p);
        int r_cnt = std::get<2>(p);
        const TensorEntry* te = rd.find_tensor(name);
        if (!te) throw std::runtime_error("Mistral5 .roq missing fused part: " + name);
        if (static_cast<Codec>(te->codec) != c) {
            throw std::runtime_error("Mistral5 .roq fused codec mismatch on " + name);
        }
        int full_rows = static_cast<int>(te->shape[0]);
        const uint8_t* src = static_cast<const uint8_t*>(tv ? tv->get(rd, te) : rd.tensor_ptr(*te));
        size_t src_hdr = row_scales_padded_bytes(full_rows, c);
        if (dst_scales) {
            const float* ss = reinterpret_cast<const float*>(src);
            std::memcpy(dst_scales + cur_r, ss + r0, static_cast<size_t>(r_cnt) * sizeof(float));
        }
        std::memcpy(dst_body + static_cast<size_t>(cur_r) * row_body_bytes,
                    src + src_hdr + static_cast<size_t>(r0) * row_body_bytes,
                    static_cast<size_t>(r_cnt) * row_body_bytes);
        cur_r += r_cnt;
    }
    return upload_matrix_raw(out.data(), out.size(), c, seed, total_rows, cols, dev, vram, true, false, nullptr, out_seed, up);
}

// Helper: infer variable pruned expert height/width from ExpertSlice::bytes
inline int infer_expert_eff_dim(size_t slice_bytes, Codec ec, int fixed_dim, bool is_w1) {
    if (slice_bytes == 0) return 0;
    size_t blk_b = block_bytes_for_codec(ec);
    if (blk_b == 0) return 0;
    if (is_w1) {
        size_t row_body = (static_cast<size_t>(fixed_dim) / 128) * blk_b;
        size_t per_row = row_body + (row_scales_padded_bytes(128, ec) > 0 ? 4u : 0u);
        return static_cast<int>(slice_bytes / per_row);
    } else {
        size_t hdr = row_scales_padded_bytes(fixed_dim, ec);
        if (slice_bytes <= hdr) return 0;
        return static_cast<int>(((slice_bytes - hdr) / (static_cast<size_t>(fixed_dim) * blk_b)) * 128);
    }
}

// Zero-allocation direct-write row/col slicers for non-rANS codecs (eliminates 1000+ std::vector page faults/layer!)
inline void slice_roq_rows_into(const uint8_t* src, uint8_t* dst, int total_rows, int cols,
                                Codec codec, int row_start, int row_count) {
    if (codec == Codec::BF16) {
        std::memcpy(dst, src + static_cast<size_t>(row_start) * cols * 2,
                    static_cast<size_t>(row_count) * cols * 2);
        return;
    }
    if (is_ft_codec(codec)) {
        size_t src_rs = row_scales_padded_bytes(total_rows, codec);
        size_t dst_rs = row_scales_padded_bytes(row_count, codec);
        size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(codec);
        size_t sc_b   = static_cast<size_t>(row_count) * sizeof(float);
        std::memcpy(dst, src + static_cast<size_t>(row_start) * sizeof(float), sc_b);
        if (sc_b < dst_rs) std::memset(dst + sc_b, 0, dst_rs - sc_b);
        std::memcpy(dst + dst_rs, src + src_rs + static_cast<size_t>(row_start / 16) * trow_b,
                    static_cast<size_t>(row_count / 16) * trow_b);
        return;
    }
    size_t src_rs = row_scales_padded_bytes(total_rows, codec);
    size_t dst_rs = row_scales_padded_bytes(row_count, codec);
    size_t row_b  = static_cast<size_t>(cols / ROQ_BLOCK_ELEMS) * block_bytes_for_codec(codec);
    if (dst_rs > 0) {
        size_t sc_b = static_cast<size_t>(row_count) * sizeof(float);
        std::memcpy(dst, src + static_cast<size_t>(row_start) * sizeof(float), sc_b);
        if (sc_b < dst_rs) std::memset(dst + sc_b, 0, dst_rs - sc_b);
    }
    std::memcpy(dst + dst_rs, src + src_rs + static_cast<size_t>(row_start) * row_b,
                static_cast<size_t>(row_count) * row_b);
}

inline void slice_roq_cols_into(const uint8_t* src, uint8_t* dst, int rows, int total_cols,
                                Codec codec, int col_start, int col_count) {
    if (codec == Codec::BF16) {
        for (int r = 0; r < rows; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * col_count * 2,
                        src + (static_cast<size_t>(r) * total_cols + col_start) * 2,
                        static_cast<size_t>(col_count) * 2);
        }
        return;
    }
    if (is_ft_codec(codec)) {
        size_t rs_b  = row_scales_padded_bytes(rows, codec);
        size_t tb    = ft_tile_bytes(codec);
        size_t src_tr = static_cast<size_t>(total_cols / 16) * tb;
        size_t dst_tr = static_cast<size_t>(col_count / 16) * tb;
        size_t coff   = static_cast<size_t>(col_start / 16) * tb;
        size_t sc_b   = static_cast<size_t>(rows) * sizeof(float);
        std::memcpy(dst, src, sc_b);
        if (sc_b < rs_b) std::memset(dst + sc_b, 0, rs_b - sc_b);
        int n_tr = rows / 16;
        const uint8_t* sp = src + rs_b;
        uint8_t* dp = dst + rs_b;
        for (int tr = 0; tr < n_tr; ++tr) {
            std::memcpy(dp + static_cast<size_t>(tr) * dst_tr,
                        sp + static_cast<size_t>(tr) * src_tr + coff, dst_tr);
        }
        return;
    }
    size_t rs_b = row_scales_padded_bytes(rows, codec);
    size_t bsz  = block_bytes_for_codec(codec);
    size_t src_rb = static_cast<size_t>(total_cols / ROQ_BLOCK_ELEMS) * bsz;
    size_t dst_rb = static_cast<size_t>(col_count / ROQ_BLOCK_ELEMS) * bsz;
    size_t coff   = static_cast<size_t>(col_start / ROQ_BLOCK_ELEMS) * bsz;
    if (rs_b > 0) {
        size_t sc_b = static_cast<size_t>(rows) * sizeof(float);
        std::memcpy(dst, src, sc_b);
        if (sc_b < rs_b) std::memset(dst + sc_b, 0, rs_b - sc_b);
    }
    const uint8_t* sp = src + rs_b;
    uint8_t* dp = dst + rs_b;
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dp + static_cast<size_t>(r) * dst_rb,
                    sp + static_cast<size_t>(r) * src_rb + coff, dst_rb);
    }
}

// Read-Once Zero-Allocation Direct-Write Dual-Rank 3D Expert Slicer & Async Uploader:
// Slices BOTH Rank 0 & Rank 1 simultaneously in ONE 24-thread pass directly into reusable buffers
// (or directly into hipHostMallocMapped GTT) with ZERO per-expert heap allocations!
void slice_and_upload_roq_experts_both_ranks(const TensorEntry* te, const uint8_t* src,
                                             int tp, bool split_rows, bool to_gtt,
                                             DualGpuAsyncUploader& up,
                                             AlignedHostBuf reuse_buf[2],
                                             DeviceMatrix out_mats[2],
                                             size_t vram_bytes[2], size_t gtt_bytes[2]) {
    Codec c = static_cast<Codec>(te->codec);
    int E = static_cast<int>(te->shape[0]);
    int rows = static_cast<int>(te->shape[1]);
    int cols = static_cast<int>(te->shape[2]);
    int out_rows = split_rows ? (rows / tp) : rows;
    int out_cols = split_rows ? cols : (cols / tp);

    if (tp == 1) {
        out_mats[0] = upload_matrix_raw(src, te->data_bytes, c, te->hadamard_seed, out_rows, out_cols,
                                        0, vram_bytes[0], false, to_gtt, &gtt_bytes[0], 0, &up);
        return;
    }

    int nthreads = std::min(24, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    if (c == Codec::EXPERT_MIXED) {
        const ExpertSlice* in_tbl = reinterpret_cast<const ExpertSlice*>(src);
        bool has_rans = false;
        for (int e = 0; e < E; ++e) {
            if (in_tbl[e].bytes > 0 && static_cast<Codec>(in_tbl[e].codec) == Codec::ROQ_RANS) {
                has_rans = true;
                break;
            }
        }

        size_t tbl_bytes = align_up(static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
        if (!has_rans) {
            // Fast zero-allocation direct-write path (100% of MXFP4 / QT / FT / T158 / L* checkpoints!)
            std::vector<int> e_effs(E, 0);
            std::vector<ExpertSlice> out_tbl(E);
            size_t total = tbl_bytes;
            for (int e = 0; e < E; ++e) {
                out_tbl[e].codec = in_tbl[e].codec;
                out_tbl[e].hadamard_seed = in_tbl[e].hadamard_seed;
                if (in_tbl[e].bytes == 0) {
                    out_tbl[e].rel_offset = 0;
                    out_tbl[e].bytes = 0;
                    continue;
                }
                Codec ec = static_cast<Codec>(in_tbl[e].codec);
                int e_eff = infer_expert_eff_dim(in_tbl[e].bytes, ec, split_rows ? cols : rows, split_rows);
                int local_eff = e_eff / tp;
                e_effs[e] = e_eff;
                if (local_eff <= 0) {
                    out_tbl[e].rel_offset = 0;
                    out_tbl[e].bytes = 0;
                    continue;
                }
                size_t b = split_rows ? matrix_payload_bytes(local_eff, cols, ec)
                                      : matrix_payload_bytes(rows, local_eff, ec);
                out_tbl[e].rel_offset = total;
                out_tbl[e].bytes = b;
                total += align_up(b, 128);
            }

            uint8_t* dst_buf[2] = {nullptr, nullptr};
            for (int r = 0; r < 2; ++r) {
                if (to_gtt) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipHostMalloc(&dst_buf[r], total, hipHostMallocMapped));
                } else {
                    reuse_buf[r].allocate(total, false);
                    dst_buf[r] = reuse_buf[r].ptr;
                }
                std::memset(dst_buf[r], 0, tbl_bytes);
                std::memcpy(dst_buf[r], out_tbl.data(), static_cast<size_t>(E) * sizeof(ExpertSlice));
            }

            std::vector<std::thread> pool;
            pool.reserve(nthreads);
            for (int t = 0; t < nthreads; ++t) {
                pool.emplace_back([&, t]() {
                    int e0 = (E * t) / nthreads, e1 = (E * (t + 1)) / nthreads;
                    for (int e = e0; e < e1; ++e) {
                        if (out_tbl[e].bytes == 0) continue;
                        Codec ec = static_cast<Codec>(in_tbl[e].codec);
                        const uint8_t* esrc = src + in_tbl[e].rel_offset;
                        int e_eff = e_effs[e];
                        int local_eff = e_eff / tp;
                        uint8_t* d0 = dst_buf[0] + out_tbl[e].rel_offset;
                        uint8_t* d1 = dst_buf[1] + out_tbl[e].rel_offset;
                        if (split_rows) {
                            slice_roq_rows_into(esrc, d0, e_eff, cols, ec, 0, local_eff);
                            slice_roq_rows_into(esrc, d1, e_eff, cols, ec, local_eff, local_eff);
                        } else {
                            slice_roq_cols_into(esrc, d0, rows, e_eff, ec, 0, local_eff);
                            slice_roq_cols_into(esrc, d1, rows, e_eff, ec, local_eff, local_eff);
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();

            if (to_gtt) {
                for (int r = 0; r < 2; ++r) {
                    gtt_bytes[r] += total;
                    out_mats[r] = DeviceMatrix{dst_buf[r], total, Codec::EXPERT_MIXED, te->hadamard_seed, out_rows, out_cols, true, false};
                }
            } else {
                void* dp[2] = {nullptr, nullptr};
                for (int r = 0; r < 2; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipMalloc(&dp[r], total));
                    vram_bytes[r] += total;
                    out_mats[r] = DeviceMatrix{dp[r], total, Codec::EXPERT_MIXED, te->hadamard_seed, out_rows, out_cols, false, false};
                }
                up.upload_host_pair_async(dp[0], dst_buf[0], total, dp[1], dst_buf[1], total);
            }
            return;
        }

        // Variable-length rANS fallback path
        std::vector<std::vector<uint8_t>> sliced0(E), sliced1(E);
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                int e0 = (E * t) / nthreads, e1 = (E * (t + 1)) / nthreads;
                for (int e = e0; e < e1; ++e) {
                    if (in_tbl[e].bytes == 0) continue;
                    Codec ec = static_cast<Codec>(in_tbl[e].codec);
                    const uint8_t* esrc = src + in_tbl[e].rel_offset;
                    int e_eff = (ec == Codec::ROQ_RANS)
                                    ? static_cast<int>(split_rows ? reinterpret_cast<const RansHeader*>(esrc)->rows
                                                                  : reinterpret_cast<const RansHeader*>(esrc)->cols)
                                    : infer_expert_eff_dim(in_tbl[e].bytes, ec, split_rows ? cols : rows, split_rows);
                    int local_eff = e_eff / tp;
                    if (local_eff <= 0) continue;
                    if (split_rows) {
                        sliced0[e] = slice_roq_rows(esrc, e_eff, cols, ec, 0, local_eff);
                        sliced1[e] = slice_roq_rows(esrc, e_eff, cols, ec, local_eff, local_eff);
                    } else {
                        sliced0[e] = slice_roq_cols(esrc, rows, e_eff, ec, 0, local_eff);
                        sliced1[e] = slice_roq_cols(esrc, rows, e_eff, ec, local_eff, local_eff);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        uint8_t* dst_buf[2] = {nullptr, nullptr};
        size_t totals[2] = {0, 0};
        for (int r = 0; r < 2; ++r) {
            auto& sl_vec = (r == 0) ? sliced0 : sliced1;
            std::vector<ExpertSlice> out_tbl(E);
            size_t total = tbl_bytes;
            for (int e = 0; e < E; ++e) {
                size_t b = sl_vec[e].size();
                out_tbl[e].codec = in_tbl[e].codec;
                out_tbl[e].hadamard_seed = in_tbl[e].hadamard_seed;
                out_tbl[e].rel_offset = (b > 0) ? total : 0;
                out_tbl[e].bytes = b;
                total += align_up(b, 128);
            }
            totals[r] = total;
            if (to_gtt) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipHostMalloc(&dst_buf[r], total, hipHostMallocMapped));
            } else {
                reuse_buf[r].allocate(total, false);
                dst_buf[r] = reuse_buf[r].ptr;
            }
            std::memset(dst_buf[r], 0, tbl_bytes);
            std::memcpy(dst_buf[r], out_tbl.data(), static_cast<size_t>(E) * sizeof(ExpertSlice));
            for (int e = 0; e < E; ++e) {
                if (!sl_vec[e].empty()) {
                    std::memcpy(dst_buf[r] + out_tbl[e].rel_offset, sl_vec[e].data(), sl_vec[e].size());
                }
            }
        }
        if (to_gtt) {
            for (int r = 0; r < 2; ++r) {
                gtt_bytes[r] += totals[r];
                out_mats[r] = DeviceMatrix{dst_buf[r], totals[r], Codec::EXPERT_MIXED, te->hadamard_seed, out_rows, out_cols, true, false};
            }
        } else {
            void* dp[2] = {nullptr, nullptr};
            for (int r = 0; r < 2; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipMalloc(&dp[r], totals[r]));
                vram_bytes[r] += totals[r];
                out_mats[r] = DeviceMatrix{dp[r], totals[r], Codec::EXPERT_MIXED, te->hadamard_seed, out_rows, out_cols, false, false};
            }
            up.upload_host_pair_async(dp[0], dst_buf[0], totals[0], dp[1], dst_buf[1], totals[1]);
        }
        return;
    }

    // Uniform-codec 3D experts: zero-allocation direct-write into reuse_buf[0..1] or GTT!
    size_t in_exp_bytes = matrix_payload_bytes(rows, cols, c);
    size_t out_exp_bytes = matrix_payload_bytes(out_rows, out_cols, c);
    size_t total = static_cast<size_t>(E) * out_exp_bytes;
    uint8_t* dst_buf[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        if (to_gtt) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipHostMalloc(&dst_buf[r], total, hipHostMallocMapped));
        } else {
            reuse_buf[r].allocate(total, false);
            dst_buf[r] = reuse_buf[r].ptr;
        }
    }
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            int e0 = (E * t) / nthreads, e1 = (E * (t + 1)) / nthreads;
            for (int e = e0; e < e1; ++e) {
                const uint8_t* esrc = src + static_cast<size_t>(e) * in_exp_bytes;
                uint8_t* d0 = dst_buf[0] + static_cast<size_t>(e) * out_exp_bytes;
                uint8_t* d1 = dst_buf[1] + static_cast<size_t>(e) * out_exp_bytes;
                if (split_rows) {
                    slice_roq_rows_into(esrc, d0, rows, cols, c, 0, out_rows);
                    slice_roq_rows_into(esrc, d1, rows, cols, c, out_rows, out_rows);
                } else {
                    slice_roq_cols_into(esrc, d0, rows, cols, c, 0, out_cols);
                    slice_roq_cols_into(esrc, d1, rows, cols, c, out_cols, out_cols);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    if (to_gtt) {
        for (int r = 0; r < 2; ++r) {
            gtt_bytes[r] += total;
            out_mats[r] = DeviceMatrix{dst_buf[r], total, c, te->hadamard_seed, out_rows, out_cols, true, false};
        }
    } else {
        void* dp[2] = {nullptr, nullptr};
        for (int r = 0; r < 2; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMalloc(&dp[r], total));
            vram_bytes[r] += total;
            out_mats[r] = DeviceMatrix{dp[r], total, c, te->hadamard_seed, out_rows, out_cols, false, false};
        }
        up.upload_host_pair_async(dp[0], dst_buf[0], total, dp[1], dst_buf[1], total);
    }
}

float* load_roq_fp32_vec(const RoqReader& rd, const std::string& name,
                         int off, int cnt, int dev, size_t& vram,
                         const M5FastTensorView* tv = nullptr, DualGpuAsyncUploader* up = nullptr) {
    const TensorEntry* te = rd.find_tensor(name);
    if (!te) throw std::runtime_error("Mistral5 .roq missing vector: " + name);
    Codec c = static_cast<Codec>(te->codec);
    const void* ptr = tv ? tv->get(rd, te) : rd.tensor_ptr(*te);
    std::vector<float> tmp(cnt);
    if (c == Codec::FP32) {
        std::memcpy(tmp.data(), static_cast<const float*>(ptr) + off, static_cast<size_t>(cnt) * 4);
    } else if (c == Codec::BF16) {
        const uint16_t* bp = static_cast<const uint16_t*>(ptr) + off;
        for (int i = 0; i < cnt; ++i) {
            uint32_t u = static_cast<uint32_t>(bp[i]) << 16;
            std::memcpy(&tmp[i], &u, 4);
        }
    } else {
        throw std::runtime_error("Unsupported vector codec in .roq: " + name);
    }
    return upload_fp32_vec(tmp, dev, vram, up);
}

void read_roq_wide_scales(const RoqReader& rd, int sub, const std::string& kind,
                          float max_forget, WideScales& ws, const M5FastTensorView* tv = nullptr) {
    auto get_bf16_3 = [&](const std::string& nm, uint16_t out[3]) {
        const TensorEntry* te = rd.find_tensor(nm);
        if (!te) throw std::runtime_error("Mistral5 .roq missing wide logit: " + nm);
        const void* ptr = tv ? tv->get(rd, te) : rd.tensor_ptr(*te);
        if (static_cast<Codec>(te->codec) == Codec::BF16) {
            std::memcpy(out, ptr, 6);
        } else {
            const float* fp = static_cast<const float*>(ptr);
            for (int s = 0; s < 3; ++s) {
                uint32_t u;
                std::memcpy(&u, &fp[s], 4);
                u += 0x7FFFu + ((u >> 16) & 1u);
                out[s] = static_cast<uint16_t>(u >> 16);
            }
        }
    };
    uint16_t rl[3], wl[3], rtl[3];
    std::string p = "layers." + std::to_string(sub) + "." + kind + "_connection.";
    get_bf16_3(p + "reader.read_logit", rl);
    get_bf16_3(p + "writer.write_logit", wl);
    get_bf16_3(p + "writer.discount.retention_logit", rtl);
    compute_wide_scales_from_bf16(rl, wl, rtl, max_forget, ws);
}

void read_roq_wide_read(const RoqReader& rd, const std::string& nm, float rd_out[3],
                        const M5FastTensorView* tv = nullptr) {
    const TensorEntry* te = rd.find_tensor(nm);
    if (!te) throw std::runtime_error("Mistral5 .roq missing wide read_logit: " + nm);
    const void* ptr = tv ? tv->get(rd, te) : rd.tensor_ptr(*te);
    uint16_t rl[3];
    if (static_cast<Codec>(te->codec) == Codec::BF16) {
        std::memcpy(rl, ptr, 6);
    } else {
        const float* fp = static_cast<const float*>(ptr);
        for (int s = 0; s < 3; ++s) {
            uint32_t u;
            std::memcpy(&u, &fp[s], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            rl[s] = static_cast<uint16_t>(u >> 16);
        }
    }
    compute_wide_read_from_bf16(rl, rd_out);
}

template <typename T>
void free_typed_on(int dev, T*& p) {
    if (!p) return;
    (void)hipSetDevice(dev);
    (void)hipFree(p);
    p = nullptr;
}

} // namespace

// ============================================================================
// M5ScratchGPU & M5RankState Lifecycle
// ============================================================================
void M5ScratchGPU::allocate(const Mistral5Config& cfg, int tp_size, int max_tok, int dev) {
    free_all(dev);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    max_tokens = max_tok;

    int H = cfg.hidden_size;
    int local_h = cfg.gdp_heads / tp_size;
    int local_q = cfg.n_heads / tp_size;
    int dense_local = cfg.dense_inter / tp_size;
    int I_local = cfg.expert_hidden_dim / tp_size;
    int L = cfg.expert_latent_dim;
    int V_local = cfg.vocab_size / tp_size;

    int qkvg_dim = local_h * 772;
    int dsa_qkv_dim = local_q * 256 + 512 + cfg.ix_dim;
    int rot_dim = std::max({H, dense_local, local_q * 256, 2 * H, I_local});

    ROQ_HIP_CHECK(hipMalloc(&d_tokens, static_cast<size_t>(max_tok) * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_streams, static_cast<size_t>(max_tok) * 3 * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x_mixer, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x_shortcut, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x_ffn, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_x_rot, static_cast<size_t>(max_tok) * rot_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_m_out, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_f_out, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_s_out, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_h_final, static_cast<size_t>(max_tok) * H * sizeof(float)));

    ROQ_HIP_CHECK(hipMalloc(&d_gdp_qkvg, static_cast<size_t>(max_tok) * qkvg_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_gdp_y, static_cast<size_t>(max_tok) * local_h * 64 * sizeof(float)));

    ROQ_HIP_CHECK(hipMalloc(&d_dsa_qkv, static_cast<size_t>(max_tok) * dsa_qkv_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_dsa_y, static_cast<size_t>(max_tok) * local_q * 256 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_dsa_partial, static_cast<size_t>(8) * 32 * local_q * 258 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ix_qn, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ix_q, static_cast<size_t>(max_tok) * cfg.ix_heads * cfg.ix_dim * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_ix_w, static_cast<size_t>(max_tok) * cfg.ix_heads * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_topk_idx, static_cast<size_t>(max_tok) * cfg.ix_topk * sizeof(uint32_t)));
    ix_scores_rows = 0;
    ix_scores_stride = 0;

    ROQ_HIP_CHECK(hipMalloc(&d_dense_act, static_cast<size_t>(max_tok) * dense_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_router_logits, static_cast<size_t>(max_tok) * cfg.num_experts * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_topk_ids, static_cast<size_t>(max_tok) * cfg.top_k * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_topk_w, static_cast<size_t>(max_tok) * cfg.top_k * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_moe_z, static_cast<size_t>(max_tok) * L * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_moe_act, static_cast<size_t>(max_tok) * cfg.top_k * I_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_moe_y, static_cast<size_t>(max_tok) * L * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_moe_ynorm, static_cast<size_t>(max_tok) * L * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_shared_act, static_cast<size_t>(max_tok) * I_local * sizeof(float)));

    ROQ_HIP_CHECK(hipMalloc(&d_mtp_cat, static_cast<size_t>(max_tok) * 2 * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mtp_res, static_cast<size_t>(max_tok) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mtp_h_out, static_cast<size_t>(max_tok) * H * sizeof(float)));

    logits_rows_max = std::min(max_tok, 64);
    ROQ_HIP_CHECK(hipMalloc(&d_logits, static_cast<size_t>(logits_rows_max) * V_local * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_vals, static_cast<size_t>(kMaxBatch) * 2048 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_lm_blk_idx, static_cast<size_t>(kMaxBatch) * 2048 * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_val, kMaxBatch * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_argmax_idx, kMaxBatch * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_inv_temp, kMaxBatch * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tk_blk_max, static_cast<size_t>(kMaxBatch) * 64 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tk_blk_sum, static_cast<size_t>(kMaxBatch) * 64 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tk_out_vals, static_cast<size_t>(kMaxBatch) * 64 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tk_out_idx, static_cast<size_t>(kMaxBatch) * 64 * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_tk_out_max, kMaxBatch * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_tk_out_sum, kMaxBatch * sizeof(float)));
    prealloc_m5_moe_scratch(dev, max_tok, cfg.top_k, cfg.num_experts, L, local_h);

    int n_gdp = std::max(1, cfg.num_gdp_layers);
    int n_dsa = std::max(1, cfg.num_dsa_layers);
    ROQ_HIP_CHECK(hipMalloc(&d_batch_gdp_S, static_cast<size_t>(n_gdp) * kMaxBatch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_gdp_conv, static_cast<size_t>(n_gdp) * kMaxBatch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_gdp_S_snap, static_cast<size_t>(n_gdp) * kMaxBatch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_gdp_conv_snap, static_cast<size_t>(n_gdp) * kMaxBatch * sizeof(float*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_kv_data, static_cast<size_t>(n_dsa) * kMaxBatch * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_kv_scales, static_cast<size_t>(n_dsa) * kMaxBatch * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_ix_k, static_cast<size_t>(n_dsa) * kMaxBatch * sizeof(uint16_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_batch_pos, kMaxBatch * sizeof(int32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_mtp_h_in, static_cast<size_t>(kMaxBatch) * H * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mtp_kv_data, kMaxBatch * sizeof(uint8_t*)));
    ROQ_HIP_CHECK(hipMalloc(&d_mtp_kv_scales, kMaxBatch * sizeof(__half*)));
    ROQ_HIP_CHECK(hipMalloc(&d_mtp_ix_k, kMaxBatch * sizeof(uint16_t*)));
}

void M5ScratchGPU::ensure_ix_scores(int rows, int needed_len, int dev) {
    int want_rows = std::max(rows, 1);
    int want_stride = (needed_len + 255) & ~255;
    if (d_ix_scores && ix_scores_rows >= want_rows && ix_scores_stride >= want_stride) return;
    ROQ_HIP_CHECK(hipSetDevice(dev));
    if (d_ix_scores) {
        if (ix_scores_in_gtt) (void)hipHostFree(d_ix_scores);
        else                  (void)hipFree(d_ix_scores);
        d_ix_scores = nullptr;
        ix_scores_in_gtt = false;
    }
    int new_rows = (want_stride > 524288) ? want_rows : std::max(want_rows, std::min(ix_scores_rows, 64));
    int new_stride = std::max(want_stride, ix_scores_stride);
    size_t bytes = static_cast<size_t>(new_rows) * static_cast<size_t>(new_stride) * sizeof(float);
    constexpr size_t kVramHeadroom = 512ULL << 20;
    size_t free_b = 0, tot_b = 0;
    (void)hipMemGetInfo(&free_b, &tot_b);
    if (free_b <= bytes + kVramHeadroom || hipMalloc(&d_ix_scores, bytes) != hipSuccess) {
        (void)hipGetLastError();
        ROQ_HIP_CHECK(hipHostMalloc(&d_ix_scores, bytes, hipHostMallocMapped));
        ix_scores_in_gtt = true;
    }
    ix_scores_rows = new_rows;
    ix_scores_stride = new_stride;
}

void M5ScratchGPU::free_all(int dev) {
    free_typed_on(dev, d_tokens);
    free_typed_on(dev, d_pos);
    free_typed_on(dev, d_streams);
    free_typed_on(dev, d_x_mixer);
    free_typed_on(dev, d_x_shortcut);
    free_typed_on(dev, d_x_ffn);
    free_typed_on(dev, d_x_rot);
    free_typed_on(dev, d_m_out);
    free_typed_on(dev, d_f_out);
    free_typed_on(dev, d_s_out);
    free_typed_on(dev, d_h_final);
    free_typed_on(dev, d_gdp_qkvg);
    free_typed_on(dev, d_gdp_y);
    free_typed_on(dev, d_dsa_qkv);
    free_typed_on(dev, d_dsa_y);
    free_typed_on(dev, d_dsa_partial);
    free_typed_on(dev, d_ix_qn);
    free_typed_on(dev, d_ix_q);
    free_typed_on(dev, d_ix_w);
    if (d_ix_scores) {
        ROQ_HIP_CHECK(hipSetDevice(dev));
        if (ix_scores_in_gtt) (void)hipHostFree(d_ix_scores);
        else                  (void)hipFree(d_ix_scores);
        d_ix_scores = nullptr;
        ix_scores_in_gtt = false;
    }
    free_typed_on(dev, d_topk_idx);
    free_typed_on(dev, d_dense_act);
    free_typed_on(dev, d_router_logits);
    free_typed_on(dev, d_topk_ids);
    free_typed_on(dev, d_topk_w);
    free_typed_on(dev, d_moe_z);
    free_typed_on(dev, d_moe_act);
    free_typed_on(dev, d_moe_y);
    free_typed_on(dev, d_moe_ynorm);
    free_typed_on(dev, d_shared_act);
    free_typed_on(dev, d_mtp_cat);
    free_typed_on(dev, d_mtp_res);
    free_typed_on(dev, d_mtp_h_out);
    free_typed_on(dev, d_logits);
    free_typed_on(dev, d_lm_blk_vals);
    free_typed_on(dev, d_lm_blk_idx);
    free_typed_on(dev, d_argmax_val);
    free_typed_on(dev, d_argmax_idx);
    free_typed_on(dev, d_inv_temp);
    free_typed_on(dev, d_tk_blk_max);
    free_typed_on(dev, d_tk_blk_sum);
    free_typed_on(dev, d_tk_out_vals);
    free_typed_on(dev, d_tk_out_idx);
    free_typed_on(dev, d_tk_out_max);
    free_typed_on(dev, d_tk_out_sum);
    free_typed_on(dev, d_batch_gdp_S);
    free_typed_on(dev, d_batch_gdp_conv);
    free_typed_on(dev, d_batch_gdp_S_snap);
    free_typed_on(dev, d_batch_gdp_conv_snap);
    free_typed_on(dev, d_batch_kv_data);
    free_typed_on(dev, d_batch_kv_scales);
    free_typed_on(dev, d_batch_ix_k);
    free_typed_on(dev, d_batch_pos);
    free_typed_on(dev, d_mtp_h_in);
    free_typed_on(dev, d_mtp_kv_data);
    free_typed_on(dev, d_mtp_kv_scales);
    free_typed_on(dev, d_mtp_ix_k);
    max_tokens = 0;
    ix_scores_rows = 0;
    ix_scores_stride = 0;
    logits_rows_max = 0;
}

void M5RankState::free_all() {
    int dev = device_id;
    tok_emb.free_on(dev);
    free_typed_on(dev, d_final_norm);
    lm_head.free_on(dev);

    auto free_dsa = [&](M5DsaWeightsGPU& d) {
        d.qkv_fused.free_on(dev);
        d.wo.free_on(dev);
        free_typed_on(dev, d.d_q_input_norm_w);
        free_typed_on(dev, d.d_q_input_norm_b);
        d.ix_wq_b.free_on(dev);
        free_typed_on(dev, d.d_k_norm_w);
        free_typed_on(dev, d.d_k_norm_b);
        d.ix_weights_proj.free_on(dev);
    };
    auto free_moe = [&](M5MoeWeightsGPU& m) {
        free_typed_on(dev, m.d_shortcut_norm);
        m.gate.free_on(dev);
        free_typed_on(dev, m.d_router_biases);
        m.down_proj.free_on(dev);
        free_typed_on(dev, m.d_expert_norm);
        m.up_proj.free_on(dev);
        m.experts_w1.free_on(dev);
        m.experts_w2.free_on(dev);
        m.shared_w1.free_on(dev);
        m.shared_w2.free_on(dev);
    };

    for (auto& blk : blocks) {
        free_typed_on(dev, blk.d_attn_norm);
        blk.gdp.qkvg_fused.free_on(dev);
        blk.gdp.db_fused.free_on(dev);
        blk.gdp.wo.free_on(dev);
        free_typed_on(dev, blk.gdp.d_conv_q);
        free_typed_on(dev, blk.gdp.d_conv_k);
        free_typed_on(dev, blk.gdp.d_conv_v);
        free_typed_on(dev, blk.gdp.d_A_log);
        free_typed_on(dev, blk.gdp.d_dt_bias);
        free_typed_on(dev, blk.gdp.d_o_norm);
        free_dsa(blk.dsa);
        free_typed_on(dev, blk.d_ffn_norm);
        blk.dense.w1.free_on(dev);
        blk.dense.w2.free_on(dev);
        free_moe(blk.moe);
    }
    blocks.clear();

    if (mtp.present) {
        free_typed_on(dev, mtp.d_norm_e);
        free_typed_on(dev, mtp.d_norm_h);
        mtp.linear.free_on(dev);
        free_typed_on(dev, mtp.d_attn_norm);
        free_dsa(mtp.dsa);
        free_typed_on(dev, mtp.d_ffn_norm);
        free_moe(mtp.moe);
        free_typed_on(dev, mtp.d_final_norm);
        mtp.present = false;
    }

    scratch.free_all(dev);
    codebooks.free(dev);
    if (h_stage_w1) { (void)hipHostFree(h_stage_w1); h_stage_w1 = nullptr; }
    if (h_stage_w2) { (void)hipHostFree(h_stage_w2); h_stage_w2 = nullptr; }
    free_typed_on(dev, d_stage_topk_ids);
    stage_w1_cap = 0;
    stage_w2_cap = 0;
    stage_max_experts = 0;
    if (comm_stream) {
        (void)hipSetDevice(dev);
        (void)hipStreamDestroy(comm_stream);
        comm_stream = nullptr;
    }
    if (!ovl_events.empty()) {
        (void)hipSetDevice(dev);
        for (hipEvent_t ev : ovl_events) {
            if (ev) (void)hipEventDestroy(ev);
        }
        ovl_events.clear();
    }
    if (stream) {
        (void)hipSetDevice(dev);
        (void)hipStreamDestroy(stream);
        stream = nullptr;
    }
    vram_bytes = 0;
    gtt_bytes = 0;
}

// ============================================================================
// Exact DP Contiguous Block Partitioner (minimizes max VRAM across pp_size GPUs)
// ============================================================================
void compute_pp_partition(const std::vector<size_t>& block_bytes,
                          size_t stage0_extra_bytes,
                          size_t last_stage_extra_bytes,
                          int pp_size,
                          std::vector<int>& out_stage_start,
                          std::vector<int>& out_stage_end) {
    const int n = static_cast<int>(block_bytes.size());
    const int P = std::max(1, std::min(pp_size, std::max(1, n)));
    out_stage_start.assign(P, 0);
    out_stage_end.assign(P, 0);
    if (P == 1) {
        out_stage_start[0] = 0;
        out_stage_end[0] = n;
        return;
    }

    std::vector<size_t> pref(n + 1, 0);
    for (int i = 0; i < n; ++i) pref[i + 1] = pref[i] + block_bytes[i];

    constexpr size_t kInf = ~size_t(0) / 2;
    std::vector<std::vector<size_t>> dp(P + 1, std::vector<size_t>(n + 1, kInf));
    std::vector<std::vector<int>> split(P + 1, std::vector<int>(n + 1, 0));

    // Stage 0 covers [0 .. i)
    for (int i = 1; i <= n - (P - 1); ++i) {
        dp[1][i] = pref[i] + stage0_extra_bytes;
        split[1][i] = 0;
    }
    for (int s = 2; s <= P; ++s) {
        const size_t extra = (s == P) ? last_stage_extra_bytes : 0;
        const int i_min = s;
        const int i_max = (s == P) ? n : (n - (P - s));
        for (int i = i_min; i <= i_max; ++i) {
            for (int j = s - 1; j < i; ++j) {
                size_t seg = (pref[i] - pref[j]) + extra;
                size_t cand = std::max(dp[s - 1][j], seg);
                if (cand < dp[s][i]) {
                    dp[s][i] = cand;
                    split[s][i] = j;
                }
            }
        }
    }

    int cur = n;
    for (int s = P; s >= 1; --s) {
        int prev = split[s][cur];
        out_stage_start[s - 1] = prev;
        out_stage_end[s - 1] = cur;
        cur = prev;
    }
}

// ============================================================================
// Mistral5SequenceState
// ============================================================================
void Mistral5SequenceState::allocate(const Mistral5Config& cfg, int tp, int max_ctx_tokens,
                                     KVCodec kvc, bool with_mtp,
                                     int pp, const std::vector<int>* gdp_owners,
                                     const std::vector<int>* dsa_owners) {
    free_all();
    state_id = g_m5_state_id_counter.fetch_add(1, std::memory_order_relaxed);
    tp_size = tp;
    pp_size = std::max(1, pp);
    num_ranks = (pp_size > 1) ? pp_size : tp_size;
    cur_pos = 0;
    max_ctx = max_ctx_tokens;
    kv_codec = kvc;
    num_gdp = cfg.num_gdp_layers;
    num_dsa = cfg.num_dsa_layers;
    gdp_local_heads = cfg.gdp_heads / tp;
    has_mtp = with_mtp;
    gdp_owner = (pp_size > 1 && gdp_owners) ? *gdp_owners : std::vector<int>{};
    dsa_owner = (pp_size > 1 && dsa_owners) ? *dsa_owners : std::vector<int>{};

    int initial_cap = std::min(max_ctx_tokens, 16384);
    kv_capacity = initial_cap;

    for (int r = 0; r < num_ranks; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& pr = ranks[r];
        pr.d_gdp_S.assign(num_gdp, nullptr);
        pr.d_gdp_conv.assign(num_gdp, nullptr);
        pr.gdp_S_gtt.assign(num_gdp, false);
        pr.gdp_conv_gtt.assign(num_gdp, false);
        pr.owned_gdp_count = 0;
        constexpr size_t kVramHeadroom = 512ULL << 20;
        size_t s_bytes = static_cast<size_t>(gdp_local_heads) * 64 * 128 * sizeof(float);
        size_t c_bytes = static_cast<size_t>(gdp_local_heads) * 3 * 704 * sizeof(float);
        auto alloc_with_headroom = [&](float*& ptr, size_t bytes, bool& is_gtt) {
            size_t free_b = 0, tot_b = 0;
            (void)hipMemGetInfo(&free_b, &tot_b);
            if (free_b > bytes + kVramHeadroom && hipMalloc(&ptr, bytes) == hipSuccess) {
                is_gtt = false;
                return;
            }
            (void)hipGetLastError();
            ROQ_HIP_CHECK(hipHostMalloc(&ptr, bytes, hipHostMallocMapped));
            is_gtt = true;
        };
        for (int g = 0; g < num_gdp; ++g) {
            if (pp_size > 1 && g < static_cast<int>(gdp_owner.size()) && gdp_owner[g] != r) continue;
            bool sg = false, cg = false;
            alloc_with_headroom(pr.d_gdp_S[g], s_bytes, sg);
            alloc_with_headroom(pr.d_gdp_conv[g], c_bytes, cg);
            pr.gdp_S_gtt[g] = sg;
            pr.gdp_conv_gtt[g] = cg;
            ROQ_HIP_CHECK(hipMemset(pr.d_gdp_S[g], 0, s_bytes));
            ROQ_HIP_CHECK(hipMemset(pr.d_gdp_conv[g], 0, c_bytes));
            ++pr.owned_gdp_count;
        }
        pr.dsa_kv.resize(num_dsa);
        for (int d = 0; d < num_dsa; ++d) {
            if (pp_size > 1 && d < static_cast<int>(dsa_owner.size()) && dsa_owner[d] != r) continue;
            pr.dsa_kv[d].allocate(initial_cap, max_ctx_tokens, kv_codec, true, r);
        }
        const bool owns_mtp = (pp_size == 1) || (r == pp_size - 1);
        if (has_mtp && owns_mtp) {
            pr.mtp_dsa_kv.allocate(initial_cap, max_ctx_tokens, kv_codec, true, r);
            pr.mtp_pos = 0;
        }
    }
}

void Mistral5SequenceState::ensure_mtp_backup() {
    constexpr size_t kVramHeadroom = 512ULL << 20;
    const size_t s_snap_bytes = static_cast<size_t>(5) * gdp_local_heads * 64 * 128 * sizeof(float);
    const size_t c_snap_bytes = static_cast<size_t>(5) * gdp_local_heads * 3 * 704 * sizeof(float);
    for (int r = 0; r < num_ranks; ++r) {
        auto& pr = ranks[r];
        if (!pr.d_gdp_S_snap.empty()) continue;
        ROQ_HIP_CHECK(hipSetDevice(r));
        pr.d_gdp_S_snap.assign(num_gdp, nullptr);
        pr.d_gdp_conv_snap.assign(num_gdp, nullptr);
        pr.gdp_S_snap_gtt.assign(num_gdp, false);
        pr.gdp_conv_snap_gtt.assign(num_gdp, false);
        auto alloc_with_headroom = [&](float*& ptr, size_t bytes, bool& is_gtt) {
            size_t free_b = 0, tot_b = 0;
            (void)hipMemGetInfo(&free_b, &tot_b);
            if (free_b > bytes + kVramHeadroom && hipMalloc(&ptr, bytes) == hipSuccess) {
                is_gtt = false;
                return;
            }
            (void)hipGetLastError();
            ROQ_HIP_CHECK(hipHostMalloc(&ptr, bytes, hipHostMallocMapped));
            is_gtt = true;
        };
        std::vector<float*> s_ptrs, s_snap_ptrs, c_ptrs, c_snap_ptrs;
        s_ptrs.reserve(num_gdp); s_snap_ptrs.reserve(num_gdp);
        c_ptrs.reserve(num_gdp); c_snap_ptrs.reserve(num_gdp);
        for (int g = 0; g < num_gdp; ++g) {
            if (!pr.d_gdp_S[g]) continue;
            bool sg = false, cg = false;
            alloc_with_headroom(pr.d_gdp_S_snap[g], s_snap_bytes, sg);
            alloc_with_headroom(pr.d_gdp_conv_snap[g], c_snap_bytes, cg);
            pr.gdp_S_snap_gtt[g] = sg;
            pr.gdp_conv_snap_gtt[g] = cg;
            s_ptrs.push_back(pr.d_gdp_S[g]);
            s_snap_ptrs.push_back(pr.d_gdp_S_snap[g]);
            c_ptrs.push_back(pr.d_gdp_conv[g]);
            c_snap_ptrs.push_back(pr.d_gdp_conv_snap[g]);
        }
        pr.owned_gdp_count = static_cast<int>(s_ptrs.size());
        if (pr.owned_gdp_count > 0) {
            size_t pb = static_cast<size_t>(pr.owned_gdp_count) * sizeof(float*);
            ROQ_HIP_CHECK(hipMalloc(&pr.d_gdp_S_ptr_arr, pb));
            ROQ_HIP_CHECK(hipMalloc(&pr.d_gdp_S_snap_ptr_arr, pb));
            ROQ_HIP_CHECK(hipMalloc(&pr.d_gdp_conv_ptr_arr, pb));
            ROQ_HIP_CHECK(hipMalloc(&pr.d_gdp_conv_snap_ptr_arr, pb));
            ROQ_HIP_CHECK(hipMemcpy(pr.d_gdp_S_ptr_arr, s_ptrs.data(), pb, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(pr.d_gdp_S_snap_ptr_arr, s_snap_ptrs.data(), pb, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(pr.d_gdp_conv_ptr_arr, c_ptrs.data(), pb, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(pr.d_gdp_conv_snap_ptr_arr, c_snap_ptrs.data(), pb, hipMemcpyHostToDevice));
        }
    }
}

bool Mistral5SequenceState::ensure_capacity(int needed_tokens) {
    if (needed_tokens <= kv_capacity) return true;
    if (needed_tokens > max_ctx) return false;
    int new_cap = kv_capacity;
    for (int r = 0; r < num_ranks; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        for (auto& kv : ranks[r].dsa_kv) {
            if (!kv.d_kv_data) continue;
            if (!kv.ensure_capacity(needed_tokens, r, nullptr)) return false;
            new_cap = kv.max_tokens;
        }
        if (has_mtp && ranks[r].mtp_dsa_kv.d_kv_data) {
            if (!ranks[r].mtp_dsa_kv.ensure_capacity(needed_tokens, r, nullptr)) return false;
        }
    }
    kv_capacity = new_cap;
    return true;
}

void Mistral5SequenceState::reset_state() {
    cur_pos = 0;
    mtp_synced = false;
    snap_pos = -1;
    snap_mtp_synced = false;
    for (int r = 0; r < num_ranks; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& pr = ranks[r];
        for (int g = 0; g < num_gdp; ++g) {
            if (!pr.d_gdp_S[g]) continue;
            ROQ_HIP_CHECK(hipMemset(pr.d_gdp_S[g], 0, static_cast<size_t>(gdp_local_heads) * 64 * 128 * sizeof(float)));
            ROQ_HIP_CHECK(hipMemset(pr.d_gdp_conv[g], 0, static_cast<size_t>(gdp_local_heads) * 3 * 704 * sizeof(float)));
        }
        for (auto& kv : pr.dsa_kv) kv.cur_tokens = 0;
        pr.mtp_dsa_kv.cur_tokens = 0;
        pr.mtp_pos = 0;
        pr.mtp_last_h.clear();
        pr.snap_mtp_last_h.clear();
    }
}

void Mistral5SequenceState::save_prefill_checkpoint(int hidden_size, const float* d_h_r0, const float* d_h_r1, bool mtp_ok) {
    if (cur_pos <= 0) return;
    const size_t s_elems = static_cast<size_t>(gdp_local_heads) * 64 * 128;
    const size_t c_elems = static_cast<size_t>(gdp_local_heads) * 3 * 704;
    const int head_r = (pp_size > 1) ? (pp_size - 1) : 0;
    for (int r = 0; r < num_ranks; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& pr = ranks[r];
        pr.snap_gdp_S.resize(static_cast<size_t>(num_gdp) * s_elems);
        pr.snap_gdp_conv.resize(static_cast<size_t>(num_gdp) * c_elems);
        for (int g = 0; g < num_gdp; ++g) {
            if (!pr.d_gdp_S[g]) continue;
            ROQ_HIP_CHECK(hipMemcpy(pr.snap_gdp_S.data() + static_cast<size_t>(g) * s_elems,
                                    pr.d_gdp_S[g], s_elems * sizeof(float), hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(pr.snap_gdp_conv.data() + static_cast<size_t>(g) * c_elems,
                                    pr.d_gdp_conv[g], c_elems * sizeof(float), hipMemcpyDeviceToHost));
        }
        const float* d_hr = (pp_size > 1)
                                ? ((r == head_r) ? d_h_r0 : nullptr)
                                : ((r == 0) ? d_h_r0 : d_h_r1);
        if (mtp_ok && hidden_size > 0 && d_hr != nullptr) {
            pr.snap_mtp_last_h.resize(hidden_size);
            ROQ_HIP_CHECK(hipMemcpy(pr.snap_mtp_last_h.data(), d_hr,
                                    static_cast<size_t>(hidden_size) * sizeof(float), hipMemcpyDeviceToHost));
        } else {
            pr.snap_mtp_last_h.clear();
        }
    }
    snap_pos = cur_pos;
    snap_mtp_synced = (mtp_ok && hidden_size > 0 && d_h_r0 != nullptr);
}

int Mistral5SequenceState::best_reusable_prefix(int lcp, bool want_mtp) const {
    if (cur_pos > 0 && lcp >= cur_pos && (!want_mtp || mtp_synced)) {
        return cur_pos;
    }
    if (snap_pos > 0 && lcp >= snap_pos && (!want_mtp || snap_mtp_synced)) {
        return snap_pos;
    }
    return 0;
}

bool Mistral5SequenceState::truncate_to(int new_pos) {
    if (new_pos == cur_pos) return true;
    if (new_pos == snap_pos && snap_pos > 0) {
        const size_t s_elems = static_cast<size_t>(gdp_local_heads) * 64 * 128;
        const size_t c_elems = static_cast<size_t>(gdp_local_heads) * 3 * 704;
        for (int r = 0; r < num_ranks; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& pr = ranks[r];
            for (int g = 0; g < num_gdp; ++g) {
                if (!pr.d_gdp_S[g]) continue;
                ROQ_HIP_CHECK(hipMemcpy(pr.d_gdp_S[g],
                                        pr.snap_gdp_S.data() + static_cast<size_t>(g) * s_elems,
                                        s_elems * sizeof(float), hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(pr.d_gdp_conv[g],
                                        pr.snap_gdp_conv.data() + static_cast<size_t>(g) * c_elems,
                                        c_elems * sizeof(float), hipMemcpyHostToDevice));
            }
            for (auto& kv : pr.dsa_kv) kv.cur_tokens = snap_pos;
            if (snap_mtp_synced && !pr.snap_mtp_last_h.empty()) {
                pr.mtp_pos = snap_pos - 1;
                pr.mtp_dsa_kv.cur_tokens = snap_pos - 1;
                pr.mtp_last_h = pr.snap_mtp_last_h;
            } else {
                pr.mtp_pos = 0;
                pr.mtp_dsa_kv.cur_tokens = 0;
                pr.mtp_last_h.clear();
            }
        }
        cur_pos = snap_pos;
        mtp_synced = snap_mtp_synced;
        return true;
    }
    return false;
}

void Mistral5SequenceState::debug_populate_to_pos(int pos) {
    if (!ensure_capacity(pos)) {
        throw std::runtime_error("Mistral5SequenceState::debug_populate_to_pos OOM at pos=" + std::to_string(pos));
    }
    cur_pos = pos;
    for (int r = 0; r < num_ranks; ++r) {
        for (auto& kv : ranks[r].dsa_kv) kv.cur_tokens = pos;
        ranks[r].mtp_dsa_kv.cur_tokens = pos;
        ranks[r].mtp_pos = pos;
    }
}

void Mistral5SequenceState::free_all() {
    for (int r = 0; r < num_ranks; ++r) {
        auto& pr = ranks[r];
        for (size_t g = 0; g < pr.d_gdp_S.size(); ++g) {
            if (!pr.d_gdp_S[g]) continue;
            if (g < pr.gdp_S_gtt.size() && pr.gdp_S_gtt[g]) { (void)hipHostFree(pr.d_gdp_S[g]); pr.d_gdp_S[g] = nullptr; }
            else free_typed_on(r, pr.d_gdp_S[g]);
        }
        for (size_t g = 0; g < pr.d_gdp_conv.size(); ++g) {
            if (!pr.d_gdp_conv[g]) continue;
            if (g < pr.gdp_conv_gtt.size() && pr.gdp_conv_gtt[g]) { (void)hipHostFree(pr.d_gdp_conv[g]); pr.d_gdp_conv[g] = nullptr; }
            else free_typed_on(r, pr.d_gdp_conv[g]);
        }
        pr.gdp_S_gtt.clear();
        pr.gdp_conv_gtt.clear();
        for (size_t g = 0; g < pr.d_gdp_S_snap.size(); ++g) {
            if (!pr.d_gdp_S_snap[g]) continue;
            if (g < pr.gdp_S_snap_gtt.size() && pr.gdp_S_snap_gtt[g]) {
                (void)hipHostFree(pr.d_gdp_S_snap[g]);
                pr.d_gdp_S_snap[g] = nullptr;
            } else {
                free_typed_on(r, pr.d_gdp_S_snap[g]);
            }
        }
        for (size_t g = 0; g < pr.d_gdp_conv_snap.size(); ++g) {
            if (!pr.d_gdp_conv_snap[g]) continue;
            if (g < pr.gdp_conv_snap_gtt.size() && pr.gdp_conv_snap_gtt[g]) {
                (void)hipHostFree(pr.d_gdp_conv_snap[g]);
                pr.d_gdp_conv_snap[g] = nullptr;
            } else {
                free_typed_on(r, pr.d_gdp_conv_snap[g]);
            }
        }
        pr.gdp_S_snap_gtt.clear();
        pr.gdp_conv_snap_gtt.clear();
        free_typed_on(r, pr.d_gdp_S_ptr_arr);
        free_typed_on(r, pr.d_gdp_S_snap_ptr_arr);
        free_typed_on(r, pr.d_gdp_conv_ptr_arr);
        free_typed_on(r, pr.d_gdp_conv_snap_ptr_arr);
        pr.d_gdp_S.clear();
        pr.d_gdp_conv.clear();
        pr.d_gdp_S_snap.clear();
        pr.d_gdp_conv_snap.clear();
        pr.owned_gdp_count = 0;
        for (auto& kv : pr.dsa_kv) kv.free_all(r);
        pr.dsa_kv.clear();
        pr.mtp_dsa_kv.free_all(r);
    }
    cur_pos = 0;
    kv_capacity = 0;
}

// ============================================================================
// Load Native SafeTensors Reference (59 GB MXFP4 + BF16 across 2x R9700)
// ============================================================================
void Mistral5Engine::load_bf16_reference(const std::string& model_dir, int tp_size,
                                         int max_ctx, int max_prefill_chunk) {
    free_all();
    verify_gfx1201_devices(tp_size);
    tp_size_ = tp_size;
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = KVCodec::BF16; // Exact BF16 KV for reference evaluation!
    has_mtp_ = false;
    has_host_staged_layers_ = false;

    cfg_ = Mistral5Config::from_params_json((fs::path(model_dir) / "params.json").string());
    auto st_ptr = std::make_unique<SafeTensorsDir>(model_dir);
    const SafeTensorsDir& st = *st_ptr;

    auto host_cb = build_universal_codebooks();
    int H = cfg_.hidden_size;
    int local_h = cfg_.gdp_heads / tp_size_;
    int local_q = cfg_.n_heads / tp_size_;
    int dense_local = cfg_.dense_inter / tp_size_;
    int I_local = cfg_.expert_hidden_dim / tp_size_;
    int L = cfg_.expert_latent_dim;
    int E = cfg_.num_experts;

    // Allocate tok_embeddings once in pinned host RAM (zero VRAM cost, 1 row = 6-11 KB!)
    void* pinned_emb = nullptr;
    size_t emb_bytes = static_cast<size_t>(cfg_.vocab_size) * H * sizeof(uint16_t);
    ROQ_HIP_CHECK(hipSetDevice(0));
    ROQ_HIP_CHECK(hipHostMalloc(&pinned_emb, emb_bytes, hipHostMallocMapped));
    std::memcpy(pinned_emb, st.data_ptr("tok_embeddings.weight"), emb_bytes);

    printf("[Mistral5] Loading native MXFP4/BF16 reference (%d blocks: %d GDP + %d DSA + %d MoE + %d Dense) on TP=%d...\n",
           static_cast<int>(cfg_.blocks.size()), cfg_.num_gdp_layers, cfg_.num_dsa_layers,
           cfg_.num_moe_layers, cfg_.num_dense_layers, tp_size_);

    // Pass 1: Load all non-expert weights + scratch into VRAM first so we know exact free VRAM for MoE experts!
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
        if (tp_size_ == 2) {
            int least_p = 0, greatest_p = 0;
            ROQ_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_p, &greatest_p));
            ROQ_HIP_CHECK(hipStreamCreateWithPriority(&rs.comm_stream, hipStreamNonBlocking, greatest_p));
            rs.ovl_events.resize(cfg_.blocks.size() * 6, nullptr);
            for (hipEvent_t& ev : rs.ovl_events) {
                ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
        }
        rs.codebooks.upload(host_cb, r);

        rs.tok_emb.d_ptr = pinned_emb;
        rs.tok_emb.bytes = emb_bytes;
        rs.tok_emb.codec = Codec::BF16;
        rs.tok_emb.rows = cfg_.vocab_size;
        rs.tok_emb.cols = H;
        rs.tok_emb.is_host_pinned = (r == 0);
        if (r == 0) rs.gtt_bytes += emb_bytes;

        compute_wide_read_from_bf16(
            static_cast<const uint16_t*>(st.data_ptr("wide_residual_readout.read_logit")), rs.final_rd);
        rs.d_final_norm = upload_fp32_vec(st.read_as_fp32("norm.weight"), r, rs.vram_bytes);
        rs.vocab_count = cfg_.vocab_size / tp_size_;
        rs.vocab_start = r * rs.vocab_count;
        rs.lm_head = upload_bf16_slice_rows(st, "output.weight", rs.vocab_start, rs.vocab_count, H, r, rs.vram_bytes);

        rs.blocks.resize(cfg_.blocks.size());
        for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
            const auto& spec = cfg_.blocks[bi];
            auto& blk = rs.blocks[bi];
            blk.spec = spec;
            int sub = spec.mixer_sub;
            std::string lp = "layers." + std::to_string(sub);

            blk.d_attn_norm = upload_fp32_vec(st.read_as_fp32(lp + ".attention_norm.weight"), r, rs.vram_bytes);
            compute_wide_scales_from_bf16(
                static_cast<const uint16_t*>(st.data_ptr(lp + ".attention_connection.reader.read_logit")),
                static_cast<const uint16_t*>(st.data_ptr(lp + ".attention_connection.writer.write_logit")),
                static_cast<const uint16_t*>(st.data_ptr(lp + ".attention_connection.writer.discount.retention_logit")),
                cfg_.max_forget, blk.attn_ws);

            if (spec.mixer == M5MixerKind::GDP) {
                int q0 = r * local_h * 128, qn = local_h * 128;
                int k0 = r * local_h * 384, kn = local_h * 384;
                int v0 = r * local_h * 192, vn = local_h * 192;
                int g0 = r * local_h * 64,  gn = local_h * 64;
                int d0 = r * local_h,       dn = local_h;
                int b0 = r * local_h * 3,   bn = local_h * 3;
                blk.gdp.qkvg_fused = upload_bf16_fused(st, {
                    {lp + ".attention.wq.weight", q0, qn},
                    {lp + ".attention.wk.weight", k0, kn},
                    {lp + ".attention.wv.weight", v0, vn},
                    {lp + ".attention.wo_gate.weight", g0, gn},
                    {lp + ".attention.w_decay.weight", d0, dn},
                    {lp + ".attention.w_beta.weight", b0, bn},
                }, H, r, rs.vram_bytes);
                blk.gdp.wo = upload_bf16_slice_cols(st, lp + ".attention.wo.weight", H, cfg_.gdp_out_dim(), g0, gn, r, rs.vram_bytes);

                auto cq = st.read_as_fp32(lp + ".attention.q_conv1d.weight");
                auto ck = st.read_as_fp32(lp + ".attention.k_conv1d.weight");
                auto cv = st.read_as_fp32(lp + ".attention.v_conv1d.weight");
                auto al = st.read_as_fp32(lp + ".attention.decay.A_log");
                auto dt = st.read_as_fp32(lp + ".attention.decay.dt_bias");
                auto on = st.read_as_fp32(lp + ".attention.o_norm.weight");
                blk.gdp.d_conv_q = upload_fp32(cq.data() + q0 * 4, qn * 4, r, rs.vram_bytes);
                blk.gdp.d_conv_k = upload_fp32(ck.data() + k0 * 4, kn * 4, r, rs.vram_bytes);
                blk.gdp.d_conv_v = upload_fp32(cv.data() + v0 * 4, vn * 4, r, rs.vram_bytes);
                blk.gdp.d_A_log = upload_fp32(al.data() + d0, dn, r, rs.vram_bytes);
                blk.gdp.d_dt_bias = upload_fp32(dt.data() + d0, dn, r, rs.vram_bytes);
                blk.gdp.d_o_norm = upload_fp32(on.data() + g0, gn, r, rs.vram_bytes);
            } else {
                int q0 = r * local_q * 256, qn = local_q * 256;
                std::vector<std::tuple<std::string, int, int>> parts = {
                    {lp + ".attention.wq.weight", q0, qn},
                    {lp + ".attention.wk.weight", 0, 256},
                    {lp + ".attention.wv.weight", 0, 256},
                };
                blk.dsa.has_indexer = spec.has_indexer;
                if (spec.has_indexer) {
                    parts.emplace_back(lp + ".attention.indexer.wk.weight", 0, cfg_.ix_dim);
                    blk.dsa.d_q_input_norm_w = upload_fp32_vec(st.read_as_fp32(lp + ".attention.indexer.q_input_norm.weight"), r, rs.vram_bytes);
                    blk.dsa.d_q_input_norm_b = upload_fp32_vec(st.read_as_fp32(lp + ".attention.indexer.q_input_norm.bias"), r, rs.vram_bytes);
                    blk.dsa.ix_wq_b = upload_bf16_slice_rows(st, lp + ".attention.indexer.wq_b.weight", 0, cfg_.ix_heads * cfg_.ix_dim, H, r, rs.vram_bytes);
                    blk.dsa.d_k_norm_w = upload_fp32_vec(st.read_as_fp32(lp + ".attention.indexer.k_norm.weight"), r, rs.vram_bytes);
                    blk.dsa.d_k_norm_b = upload_fp32_vec(st.read_as_fp32(lp + ".attention.indexer.k_norm.bias"), r, rs.vram_bytes);
                    blk.dsa.ix_weights_proj = upload_bf16_slice_rows(st, lp + ".attention.indexer.weights_proj.weight", 0, cfg_.ix_heads, H, r, rs.vram_bytes);
                }
                blk.dsa.qkv_fused = upload_bf16_fused(st, parts, H, r, rs.vram_bytes);
                blk.dsa.wo = upload_bf16_slice_cols(st, lp + ".attention.wo.weight", H, cfg_.dsa_q_dim(), q0, qn, r, rs.vram_bytes);
            }

            if (spec.ffn == M5FfnKind::DENSE) {
                blk.has_ffn = true;
                std::string fp = "layers." + std::to_string(spec.ffn_sub);
                blk.d_ffn_norm = upload_fp32_vec(st.read_as_fp32(fp + ".ffn_norm.weight"), r, rs.vram_bytes);
                compute_wide_scales_from_bf16(
                    static_cast<const uint16_t*>(st.data_ptr(fp + ".ffn_connection.reader.read_logit")),
                    static_cast<const uint16_t*>(st.data_ptr(fp + ".ffn_connection.writer.write_logit")),
                    static_cast<const uint16_t*>(st.data_ptr(fp + ".ffn_connection.writer.discount.retention_logit")),
                    cfg_.max_forget, blk.ffn_ws);
                blk.dense.w1 = upload_bf16_slice_rows(st, fp + ".ffn.ffn.w1.weight", r * dense_local, dense_local, H, r, rs.vram_bytes);
                blk.dense.w2 = upload_bf16_slice_cols(st, fp + ".ffn.ffn.w2.weight", H, cfg_.dense_inter, r * dense_local, dense_local, r, rs.vram_bytes);
            } else if (spec.ffn == M5FfnKind::MOE) {
                blk.has_ffn = true;
                std::string fp = "layers." + std::to_string(spec.ffn_sub);
                blk.d_ffn_norm = upload_fp32_vec(st.read_as_fp32(fp + ".ffn_norm.weight"), r, rs.vram_bytes);
                compute_wide_scales_from_bf16(
                    static_cast<const uint16_t*>(st.data_ptr(fp + ".ffn_connection.reader.read_logit")),
                    static_cast<const uint16_t*>(st.data_ptr(fp + ".ffn_connection.writer.write_logit")),
                    static_cast<const uint16_t*>(st.data_ptr(fp + ".ffn_connection.writer.discount.retention_logit")),
                    cfg_.max_forget, blk.ffn_ws);

                blk.moe.has_shortcut = cfg_.shortcut_moe && st.has_tensor(fp + ".shortcut_moe_pre_norm.weight");
                if (blk.moe.has_shortcut) {
                    compute_wide_read_from_bf16(
                        static_cast<const uint16_t*>(st.data_ptr(fp + ".shortcut_moe_reader.read_logit")),
                        blk.moe.shortcut_rd);
                    blk.moe.d_shortcut_norm = upload_fp32_vec(st.read_as_fp32(fp + ".shortcut_moe_pre_norm.weight"), r, rs.vram_bytes);
                }
                blk.moe.gate = upload_bf16_slice_rows(st, fp + ".gate.weight", 0, E, H, r, rs.vram_bytes);
                blk.moe.d_router_biases = upload_fp32_vec(st.read_as_fp32(fp + ".router_biases"), r, rs.vram_bytes);
                blk.moe.down_proj = upload_bf16_slice_rows(st, fp + ".routed_expert_down_proj.weight", 0, L, H, r, rs.vram_bytes);
                blk.moe.d_expert_norm = upload_fp32_vec(st.read_as_fp32(fp + ".routed_expert_norm.weight"), r, rs.vram_bytes);
                blk.moe.up_proj = upload_bf16_slice_rows(st, fp + ".routed_expert_up_proj.weight", 0, H, L, r, rs.vram_bytes);

                blk.moe.has_shared = (cfg_.num_shared_experts > 0);
                if (blk.moe.has_shared) {
                    blk.moe.shared_w1 = upload_bf16_slice_rows(st, fp + ".shared_experts.w1.weight", r * I_local, I_local, H, r, rs.vram_bytes);
                    blk.moe.shared_w2 = upload_bf16_slice_cols(st, fp + ".shared_experts.w2.weight", H, cfg_.expert_hidden_dim, r * I_local, I_local, r, rs.vram_bytes);
                }
            }
        }
        rs.scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
    }

    // Pass 2: Place MoE routed experts across 3 tiers: VRAM -> Pinned GTT Zero-Copy -> SafeTensors mmap Host-Staged
    size_t vram_free0 = 0, vram_tot0 = 0;
    ROQ_HIP_CHECK(hipSetDevice(0));
    ROQ_HIP_CHECK(hipMemGetInfo(&vram_free0, &vram_tot0));
    size_t per_exp_layer_rank = static_cast<size_t>(E) * (matrix_payload_bytes(I_local, L, Codec::ROQ_MXFP4) +
                                                          matrix_payload_bytes(L, I_local, Codec::ROQ_MXFP4));
    size_t total_moe_per_rank = per_exp_layer_rank * cfg_.num_moe_layers;
    size_t vram_reserve = (total_moe_per_rank > vram_free0) ? (3500ULL * 1024 * 1024) : (1200ULL * 1024 * 1024);
    size_t vram_budget = (vram_free0 > vram_reserve) ? (vram_free0 - vram_reserve) : 0;
    // Leave ample room inside 61.68 GiB system GTT pool (52 GiB total minus tok_emb)
    size_t gtt_total_budget = (52ULL * 1024 * 1024 * 1024 > emb_bytes)
                                  ? (52ULL * 1024 * 1024 * 1024 - emb_bytes) : 0;
    size_t gtt_budget_per_rank = gtt_total_budget / static_cast<size_t>(tp_size_);

    int n_vram = 0, n_gtt = 0, n_staged = 0;
    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        if (cfg_.blocks[bi].ffn != M5FfnKind::MOE) continue;
        std::string fp = "layers." + std::to_string(cfg_.blocks[bi].ffn_sub);
        bool to_vram = (per_exp_layer_rank <= vram_budget);
        bool to_gtt = (!to_vram && per_exp_layer_rank <= gtt_budget_per_rank);
        if (to_vram) { vram_budget -= per_exp_layer_rank; ++n_vram; }
        else if (to_gtt) { gtt_budget_per_rank -= per_exp_layer_rank; ++n_gtt; }
        else { ++n_staged; has_host_staged_layers_ = true; }

        for (int r = 0; r < tp_size_; ++r) {
            auto& rs = ranks_[r];
            auto& moe = rs.blocks[bi].moe;
            if (to_vram || to_gtt) {
                load_st_mxfp4_experts(st, fp, E, cfg_.expert_hidden_dim, L, r, tp_size_, r, rs.vram_bytes,
                                      moe.experts_w1, moe.experts_w2, to_gtt, &rs.gtt_bytes);
            } else {
                moe.is_host_staged = true;
                moe.h_w1_codec = Codec::ROQ_MXFP4;
                moe.h_w2_codec = Codec::ROQ_MXFP4;
                moe.h_w1_seed = 0;
                moe.h_w2_seed = 0;
                moe.h_full_E = E;
                moe.h_full_I = cfg_.expert_hidden_dim;
                moe.h_full_L = L;
                moe.st_layer_prefix = fp;
            }
        }
    }

    if (has_host_staged_layers_) {
        kept_st_ref_ = std::move(st_ptr);
        int max_se = std::min(cfg_.num_experts, 256); // greedy unique-expert micro-batching (~1.5 GB/GPU pinned!)
        size_t tbl_b = align_up(static_cast<size_t>(max_se) * sizeof(ExpertSlice), 128);
        size_t w1_cap = tbl_b + static_cast<size_t>(max_se) * align_up(matrix_payload_bytes(I_local, L, Codec::ROQ_MXFP4), 128);
        size_t w2_cap = tbl_b + static_cast<size_t>(max_se) * align_up(matrix_payload_bytes(L, I_local, Codec::ROQ_MXFP4), 128);
        size_t ids_cap = static_cast<size_t>(std::max(max_prefill_chunk_, 256)) * cfg_.top_k;
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            rs.stage_max_experts = max_se;
            rs.stage_w1_cap = w1_cap;
            rs.stage_w2_cap = w2_cap;
            ROQ_HIP_CHECK(hipHostMalloc(&rs.h_stage_w1, w1_cap, hipHostMallocMapped));
            ROQ_HIP_CHECK(hipHostMalloc(&rs.h_stage_w2, w2_cap, hipHostMallocMapped));
            ROQ_HIP_CHECK(hipMalloc(&rs.d_stage_topk_ids, ids_cap * sizeof(int32_t)));
        }
    }

    for (int r = 0; r < tp_size_; ++r) {
        printf("[Mistral5] Rank %d loaded (%.2f GB VRAM, %.2f GB Pinned GTT)\n",
               r, ranks_[r].vram_bytes / (1024.0 * 1024.0 * 1024.0),
               ranks_[r].gtt_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    printf("[Mistral5] MoE placement: %d/%d VRAM, %d/%d Pinned GTT Zero-Copy, %d/%d Host-Staged | HIP Graph: %s\n",
           n_vram, cfg_.num_moe_layers, n_gtt, cfg_.num_moe_layers, n_staged, cfg_.num_moe_layers,
           has_host_staged_layers_ ? "OFF (staged)" : "ON");

    if (tp_size_ == 2) {
        comm_.init(static_cast<size_t>(max_prefill_chunk_) * H);
        runner_.start();
    }
    vision_.load_from_safetensors(st, 0, true);
    loaded_ = true;
}

// ============================================================================
// Load Quantized .roq Checkpoint (TP=1/2 or PP=2..8 Layer Splitting + MTP!)
// ============================================================================
void Mistral5Engine::load_roq(const std::string& roq_path, int tp_size,
                              KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    load_roq_impl(roq_path, tp_size, 1, kv_codec, max_ctx, max_prefill_chunk);
}

void Mistral5Engine::load_roq_pp(const std::string& roq_path, int pp_size,
                                 KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    if (pp_size < 1 || pp_size > kMaxStages) {
        throw std::runtime_error("Mistral5Engine::load_roq_pp: pp_size must be in 1.." + std::to_string(kMaxStages));
    }
    load_roq_impl(roq_path, 1, pp_size, kv_codec, max_ctx, max_prefill_chunk);
}

void Mistral5Engine::load_roq_impl(const std::string& roq_path, int tp_size, int pp_size,
                                   KVCodec kv_codec, int max_ctx, int max_prefill_chunk) {
    free_all();
    const int n_gpus = (pp_size > 1) ? pp_size : tp_size;
    verify_gfx1201_devices(n_gpus);
    tp_size_ = (pp_size > 1) ? 1 : tp_size;
    pp_size_ = std::max(1, pp_size);
    max_ctx_ = max_ctx;
    max_prefill_chunk_ = max_prefill_chunk;
    kv_codec_ = kv_codec;
    has_host_staged_layers_ = false;

    auto rd_ptr = std::make_unique<RoqReader>(roq_path);
    const RoqReader& rd = *rd_ptr;
    cfg_ = Mistral5Config::from_json_string(rd.metadata_json());
    has_mtp_ = ((rd.header().flags & ROQ_FLAG_HAS_MTP) != 0) &&
               (rd.find_tensor("mtp_linear.weight") != nullptr);

    int H = cfg_.hidden_size;
    int local_h = cfg_.gdp_heads / tp_size_;
    int local_q = cfg_.n_heads / tp_size_;
    int I_local = cfg_.expert_hidden_dim / tp_size_;
    int L = cfg_.expert_latent_dim;
    bool large_model = (rd.header().total_file_bytes > 64ULL * 1024 * 1024 * 1024);

    // Compute exact VRAM-balanced contiguous block partition across pp_size_ GPUs
    const int n_blk = static_cast<int>(cfg_.blocks.size());
    block_to_stage_.assign(n_blk, 0);
    gdp_owner_stage_.assign(cfg_.num_gdp_layers, 0);
    dsa_owner_stage_.assign(cfg_.num_dsa_layers, 0);
    for (int s = 0; s < kMaxStages; ++s) { stage_block_start_[s] = 0; stage_block_end_[s] = 0; }

    const TensorEntry* emb_te = rd.find_tensor("tok_embeddings.weight");
    if (!emb_te) throw std::runtime_error("Mistral5 .roq missing tok_embeddings.weight");
    bool pin_emb = large_model || (pp_size_ > 1) || (tp_size_ == 1 && static_cast<Codec>(emb_te->codec) == Codec::BF16);

    if (pp_size_ > 1) {
        auto te_bytes = [&](const std::string& nm) -> size_t {
            const auto* te = rd.find_tensor(nm);
            return te ? te->data_bytes : 0;
        };
        std::vector<size_t> blk_b(n_blk, 0);
        for (int bi = 0; bi < n_blk; ++bi) {
            const auto& sp = cfg_.blocks[bi];
            std::string lp = "layers." + std::to_string(sp.mixer_sub);
            size_t bsz = te_bytes(lp + ".attention.wq.weight") + te_bytes(lp + ".attention.wk.weight") +
                         te_bytes(lp + ".attention.wv.weight") + te_bytes(lp + ".attention.wo.weight") +
                         te_bytes(lp + ".attention.wo_gate.weight") + te_bytes(lp + ".attention.indexer.wq_b.weight");
            if (sp.ffn == M5FfnKind::DENSE) {
                std::string fp = "layers." + std::to_string(sp.ffn_sub);
                bsz += te_bytes(fp + ".ffn.ffn.w1.weight") + te_bytes(fp + ".ffn.ffn.w2.weight");
            } else if (sp.ffn == M5FfnKind::MOE) {
                std::string fp = "layers." + std::to_string(sp.ffn_sub);
                bsz += te_bytes(fp + ".experts.w1") + te_bytes(fp + ".experts.w2") +
                       te_bytes(fp + ".shared_experts.w1.weight") + te_bytes(fp + ".shared_experts.w2.weight") +
                       te_bytes(fp + ".routed_expert_down_proj.weight") + te_bytes(fp + ".routed_expert_up_proj.weight");
            }
            blk_b[bi] = std::max<size_t>(bsz, 1ULL << 20);
        }
        size_t s0_extra = pin_emb ? 0 : emb_te->data_bytes;
        size_t last_extra = te_bytes("output.weight");
        if (has_mtp_) {
            last_extra += te_bytes("mtp_linear.weight") + te_bytes("mtp_layers.0.experts.w1") +
                          te_bytes("mtp_layers.0.experts.w2") + te_bytes("mtp_layers.0.shared_experts.w1.weight") +
                          te_bytes("mtp_layers.0.shared_experts.w2.weight");
        }
        std::vector<int> starts, ends;
        compute_pp_partition(blk_b, s0_extra, last_extra, pp_size_, starts, ends);
        for (int s = 0; s < pp_size_; ++s) {
            stage_block_start_[s] = starts[s];
            stage_block_end_[s] = ends[s];
            for (int bi = starts[s]; bi < ends[s]; ++bi) {
                block_to_stage_[bi] = s;
                if (cfg_.blocks[bi].mixer == M5MixerKind::GDP) gdp_owner_stage_[cfg_.blocks[bi].gdp_idx] = s;
                else dsa_owner_stage_[cfg_.blocks[bi].dsa_idx] = s;
            }
        }
    } else {
        stage_block_start_[0] = 0;
        stage_block_end_[0] = n_blk;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    if (pp_size_ > 1) {
        printf("[Mistral5] Loading ROQ checkpoint %s (%.2f GB, PP=%d GPUs, MTP=%s, max_ctx=%d)...\n",
               roq_path.c_str(), rd.header().total_file_bytes / 1e9, pp_size_,
               has_mtp_ ? "ON" : "OFF", max_ctx_);
        printf("[Mistral5] Optimal DP stage partition:");
        for (int s = 0; s < pp_size_; ++s) {
            printf(" GPU%d=[%d..%d]", s, stage_block_start_[s], stage_block_end_[s] - 1);
        }
        printf("\n");
    } else {
        printf("[Mistral5] Loading ROQ checkpoint %s (%.2f GB, TP=%d, MTP=%s, max_ctx=%d)...\n",
               roq_path.c_str(), rd.header().total_file_bytes / 1e9, tp_size_,
               has_mtp_ ? "ON" : "OFF", max_ctx_);
    }

    DualGpuAsyncUploader uploader(tp_size_);
    DualGpuAsyncUploader* up_ptr = (pp_size_ > 1) ? nullptr : &uploader;

    // Pin tok_embeddings once in shared GTT on large models or PP>1 (saves 0.8-3.0 GB VRAM/GPU at 0 speed cost!)
    void* pinned_emb = nullptr;
    if (pin_emb) {
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipHostMalloc(&pinned_emb, emb_te->data_bytes, hipHostMallocMapped));
        rd.read_tensor(*emb_te, pinned_emb, true);
    }

    auto load_dsa_roq = [&](const std::string& prefix, bool has_ix, int tp_r, int dev, size_t& vram,
                            M5DsaWeightsGPU& dsa, const M5FastTensorView* tv) {
        int q0 = tp_r * local_q * 256, qn = local_q * 256;
        std::vector<std::tuple<std::string, int, int>> parts = {
            {prefix + ".attention.wq.weight", q0, qn},
            {prefix + ".attention.wk.weight", 0, 256},
            {prefix + ".attention.wv.weight", 0, 256},
        };
        dsa.has_indexer = has_ix;
        if (has_ix) {
            parts.emplace_back(prefix + ".attention.indexer.wk.weight", 0, cfg_.ix_dim);
            dsa.d_q_input_norm_w = load_roq_fp32_vec(rd, prefix + ".attention.indexer.q_input_norm.weight", 0, H, dev, vram, tv, up_ptr);
            dsa.d_q_input_norm_b = load_roq_fp32_vec(rd, prefix + ".attention.indexer.q_input_norm.bias", 0, H, dev, vram, tv, up_ptr);
            dsa.ix_wq_b = load_roq_matrix(rd, prefix + ".attention.indexer.wq_b.weight", tp_r, tp_size_, 0, dev, vram, true, tv, up_ptr);
            dsa.d_k_norm_w = load_roq_fp32_vec(rd, prefix + ".attention.indexer.k_norm.weight", 0, cfg_.ix_dim, dev, vram, tv, up_ptr);
            dsa.d_k_norm_b = load_roq_fp32_vec(rd, prefix + ".attention.indexer.k_norm.bias", 0, cfg_.ix_dim, dev, vram, tv, up_ptr);
            dsa.ix_weights_proj = load_roq_matrix(rd, prefix + ".attention.indexer.weights_proj.weight", tp_r, tp_size_, 0, dev, vram, false, tv, up_ptr);
        }
        dsa.qkv_fused = load_roq_fused_rows(rd, parts, H, dev, vram, tv, up_ptr);
        dsa.wo = load_roq_matrix(rd, prefix + ".attention.wo.weight", tp_r, tp_size_, 2, dev, vram, true, tv, up_ptr);
    };

    auto load_moe_meta_roq = [&](const std::string& prefix, bool has_wide_sc, int tp_r, int dev, size_t& vram,
                                 M5MoeWeightsGPU& moe, const M5FastTensorView* tv) {
        moe.has_shortcut = (rd.find_tensor(prefix + ".shortcut_moe_pre_norm.weight") != nullptr);
        if (moe.has_shortcut) {
            if (has_wide_sc) {
                read_roq_wide_read(rd, prefix + ".shortcut_moe_reader.read_logit", moe.shortcut_rd, tv);
            }
            moe.d_shortcut_norm = load_roq_fp32_vec(rd, prefix + ".shortcut_moe_pre_norm.weight", 0, H, dev, vram, tv, up_ptr);
        }
        moe.gate = load_roq_matrix(rd, prefix + ".gate.weight", tp_r, tp_size_, 0, dev, vram, true, tv, up_ptr);
        moe.d_router_biases = load_roq_fp32_vec(rd, prefix + ".router_biases", 0, cfg_.num_experts, dev, vram, tv, up_ptr);
        moe.down_proj = load_roq_matrix(rd, prefix + ".routed_expert_down_proj.weight", tp_r, tp_size_, 0, dev, vram, true, tv, up_ptr);
        moe.d_expert_norm = load_roq_fp32_vec(rd, prefix + ".routed_expert_norm.weight", 0, cfg_.expert_latent_dim, dev, vram, tv, up_ptr);
        moe.up_proj = load_roq_matrix(rd, prefix + ".routed_expert_up_proj.weight", tp_r, tp_size_, 0, dev, vram, true, tv, up_ptr);

        moe.has_shared = (cfg_.num_shared_experts > 0) && (rd.find_tensor(prefix + ".shared_experts.w1.weight") != nullptr);
        if (moe.has_shared) {
            moe.shared_w1 = load_roq_matrix(rd, prefix + ".shared_experts.w1.weight", tp_r, tp_size_, 1, dev, vram, true, tv, up_ptr);
            moe.shared_w2 = load_roq_matrix(rd, prefix + ".shared_experts.w2.weight", tp_r, tp_size_, 2, dev, vram, true, tv, up_ptr);
        }
    };

    // Helper: inspect EXPERT_MIXED flags reading ONLY the tiny ExpertSlice header (12 KB, zero GB page faults!)
    struct M5ExpertFlags {
        bool w2_fast_qt_t158 = false, w2_all_qt10 = false, w2_all_mxfp4 = false;
        bool w1_all_qt10 = false, w1_fast_qt = false, w1_all_mxfp4 = false;
        Codec w1_uniform_qt = Codec::FP32, w2_uniform_qt = Codec::FP32;
    };
    auto inspect_expert_flags = [&](const TensorEntry* w1_te, const TensorEntry* w2_te) -> M5ExpertFlags {
        M5ExpertFlags f{};
        auto is_q = [](Codec c) { return roq::is_qt_codec(c) || c == Codec::ROQ_T158; };
        auto is_qt_only = [](Codec c) { return roq::is_qt_codec(c); };
        auto read_tbl = [&](const TensorEntry* te) {
            int E_cnt = static_cast<int>(te->shape[0]);
            std::vector<ExpertSlice> tbl(E_cnt);
            rd.read_at(te->data_offset, tbl.data(), static_cast<size_t>(E_cnt) * sizeof(ExpertSlice), false);
            return tbl;
        };
        if (w2_te) {
            Codec tc = static_cast<Codec>(w2_te->codec);
            if (is_q(tc)) {
                f.w2_fast_qt_t158 = true;
                f.w2_all_qt10 = (tc == Codec::ROQ_QT10);
                if (is_qt_only(tc)) f.w2_uniform_qt = tc;
            } else if (tc == Codec::ROQ_MXFP4) {
                f.w2_all_mxfp4 = true;
            } else if (tc == Codec::EXPERT_MIXED) {
                auto tbl = read_tbl(w2_te);
                f.w2_fast_qt_t158 = true; f.w2_all_qt10 = true; f.w2_all_mxfp4 = true;
                bool uqt_ok = true;
                Codec first_qt = Codec::FP32;
                for (const auto& sl : tbl) {
                    if (sl.bytes == 0) continue;
                    Codec ec = static_cast<Codec>(sl.codec);
                    if (!is_q(ec)) f.w2_fast_qt_t158 = false;
                    if (ec != Codec::ROQ_QT10) f.w2_all_qt10 = false;
                    if (ec != Codec::ROQ_MXFP4) f.w2_all_mxfp4 = false;
                    if (!is_qt_only(ec)) uqt_ok = false;
                    else if (first_qt == Codec::FP32) first_qt = ec;
                    else if (ec != first_qt) uqt_ok = false;
                }
                if (uqt_ok && first_qt != Codec::FP32) f.w2_uniform_qt = first_qt;
            }
        }
        if (w1_te) {
            Codec tc1 = static_cast<Codec>(w1_te->codec);
            if (is_qt_only(tc1)) { f.w1_fast_qt = true; f.w1_all_qt10 = (tc1 == Codec::ROQ_QT10); f.w1_uniform_qt = tc1; }
            else if (tc1 == Codec::ROQ_MXFP4) { f.w1_all_mxfp4 = true; }
            else if (tc1 == Codec::EXPERT_MIXED) {
                auto tbl = read_tbl(w1_te);
                f.w1_all_qt10 = true; f.w1_fast_qt = true; f.w1_all_mxfp4 = true;
                bool uqt_ok = true;
                Codec first_qt = Codec::FP32;
                for (const auto& sl : tbl) {
                    if (sl.bytes == 0) continue;
                    Codec ec = static_cast<Codec>(sl.codec);
                    if (ec != Codec::ROQ_QT10) f.w1_all_qt10 = false;
                    if (!is_qt_only(ec)) { f.w1_fast_qt = false; uqt_ok = false; }
                    else if (first_qt == Codec::FP32) first_qt = ec;
                    else if (ec != first_qt) uqt_ok = false;
                    if (ec != Codec::ROQ_MXFP4) f.w1_all_mxfp4 = false;
                }
                if (uqt_ok && first_qt != Codec::FP32) f.w1_uniform_qt = first_qt;
            }
        }
        return f;
    };

    // Pass 1: Initialize ranks/stages + load ALL non-expert weights + MTP in Read-Once block-batched io_uring order!
    const int n_ranks = active_ranks();
    const int head_r  = head_rank();
    for (int r = 0; r < n_ranks; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        rs.device_id = r;
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&rs.stream, hipStreamNonBlocking));
        if (tp_size_ == 2 && pp_size_ == 1) {
            int least_p = 0, greatest_p = 0;
            ROQ_HIP_CHECK(hipDeviceGetStreamPriorityRange(&least_p, &greatest_p));
            ROQ_HIP_CHECK(hipStreamCreateWithPriority(&rs.comm_stream, hipStreamNonBlocking, greatest_p));
            rs.ovl_events.resize(cfg_.blocks.size() * 6, nullptr);
            for (hipEvent_t& ev : rs.ovl_events) {
                ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            }
        }
        rs.codebooks.upload(rd.codebooks(), r);
        rs.codebooks.use_qt_v2 = (rd.header().flags & ROQ_FLAG_QT_V2) != 0;
        rs.vocab_count = cfg_.vocab_size / tp_size_;
        rs.vocab_start = (pp_size_ > 1) ? 0 : (r * rs.vocab_count);
        rs.blocks.resize(cfg_.blocks.size());
    }

    // Global tensors (Read-Once!)
    {
        M5FastTensorView tv_glob;
        std::vector<const TensorEntry*> gtes = {
            rd.find_tensor("wide_residual_readout.read_logit"),
            rd.find_tensor("norm.weight"),
            rd.find_tensor("output.weight"),
        };
        if (!pin_emb) gtes.push_back(emb_te);
        tv_glob.prefetch(rd, gtes);

        for (int r = 0; r < n_ranks; ++r) {
            auto& rs = ranks_[r];
            const bool needs_emb  = (pp_size_ == 1) || (r == 0) || (r == head_r && has_mtp_);
            const bool needs_head = (pp_size_ == 1) || (r == head_r);
            const int tp_r = (pp_size_ > 1) ? 0 : r;
            if (needs_emb) {
                if (pin_emb) {
                    rs.tok_emb.d_ptr = pinned_emb;
                    rs.tok_emb.bytes = emb_te->data_bytes;
                    rs.tok_emb.codec = static_cast<Codec>(emb_te->codec);
                    rs.tok_emb.rows = cfg_.vocab_size;
                    rs.tok_emb.cols = H;
                    rs.tok_emb.is_host_pinned = (r == 0);
                    if (r == 0) rs.gtt_bytes += emb_te->data_bytes;
                } else {
                    rs.tok_emb = load_roq_matrix(rd, "tok_embeddings.weight", tp_r, tp_size_, 0, r, rs.vram_bytes, false, &tv_glob, up_ptr);
                }
            }
            if (needs_head) {
                read_roq_wide_read(rd, "wide_residual_readout.read_logit", rs.final_rd, &tv_glob);
                rs.d_final_norm = load_roq_fp32_vec(rd, "norm.weight", 0, H, r, rs.vram_bytes, &tv_glob, up_ptr);
                rs.lm_head = load_roq_matrix(rd, "output.weight", tp_r, tp_size_, 1, r, rs.vram_bytes, true, &tv_glob, up_ptr);
            }
        }
    }

    auto collect_dsa_tes = [&](const std::string& pfx, bool has_ix, std::vector<const TensorEntry*>& out) {
        out.push_back(rd.find_tensor(pfx + ".attention.wq.weight"));
        out.push_back(rd.find_tensor(pfx + ".attention.wk.weight"));
        out.push_back(rd.find_tensor(pfx + ".attention.wv.weight"));
        out.push_back(rd.find_tensor(pfx + ".attention.wo.weight"));
        if (has_ix) {
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.wk.weight"));
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.q_input_norm.weight"));
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.q_input_norm.bias"));
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.wq_b.weight"));
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.k_norm.weight"));
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.k_norm.bias"));
            out.push_back(rd.find_tensor(pfx + ".attention.indexer.weights_proj.weight"));
        }
    };
    auto collect_moe_meta_tes = [&](const std::string& pfx, bool has_wide, std::vector<const TensorEntry*>& out) {
        if (has_wide) out.push_back(rd.find_tensor(pfx + ".shortcut_moe_reader.read_logit"));
        out.push_back(rd.find_tensor(pfx + ".shortcut_moe_pre_norm.weight"));
        out.push_back(rd.find_tensor(pfx + ".gate.weight"));
        out.push_back(rd.find_tensor(pfx + ".router_biases"));
        out.push_back(rd.find_tensor(pfx + ".routed_expert_down_proj.weight"));
        out.push_back(rd.find_tensor(pfx + ".routed_expert_norm.weight"));
        out.push_back(rd.find_tensor(pfx + ".routed_expert_up_proj.weight"));
        out.push_back(rd.find_tensor(pfx + ".shared_experts.w1.weight"));
        out.push_back(rd.find_tensor(pfx + ".shared_experts.w2.weight"));
    };

    M5FastTensorView tv_blk;
    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& spec = cfg_.blocks[bi];
        int sub = spec.mixer_sub;
        std::string lp = "layers." + std::to_string(sub);
        std::vector<const TensorEntry*> btes;
        btes.reserve(32);
        btes.push_back(rd.find_tensor(lp + ".attention_norm.weight"));
        btes.push_back(rd.find_tensor(lp + ".attention_connection.reader.read_logit"));
        btes.push_back(rd.find_tensor(lp + ".attention_connection.writer.write_logit"));
        btes.push_back(rd.find_tensor(lp + ".attention_connection.writer.discount.retention_logit"));
        if (spec.mixer == M5MixerKind::GDP) {
            btes.push_back(rd.find_tensor(lp + ".attention.wq.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.wk.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.wv.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.wo_gate.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.w_decay.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.w_beta.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.wo.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.q_conv1d.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.k_conv1d.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.v_conv1d.weight"));
            btes.push_back(rd.find_tensor(lp + ".attention.decay.A_log"));
            btes.push_back(rd.find_tensor(lp + ".attention.decay.dt_bias"));
            btes.push_back(rd.find_tensor(lp + ".attention.o_norm.weight"));
        } else {
            collect_dsa_tes(lp, spec.has_indexer, btes);
        }
        if (spec.ffn == M5FfnKind::DENSE || spec.ffn == M5FfnKind::MOE) {
            std::string fp = "layers." + std::to_string(spec.ffn_sub);
            btes.push_back(rd.find_tensor(fp + ".ffn_norm.weight"));
            btes.push_back(rd.find_tensor(fp + ".ffn_connection.reader.read_logit"));
            btes.push_back(rd.find_tensor(fp + ".ffn_connection.writer.write_logit"));
            btes.push_back(rd.find_tensor(fp + ".ffn_connection.writer.discount.retention_logit"));
            if (spec.ffn == M5FfnKind::DENSE) {
                btes.push_back(rd.find_tensor(fp + ".ffn.ffn.w1.weight"));
                btes.push_back(rd.find_tensor(fp + ".ffn.ffn.w2.weight"));
            } else {
                collect_moe_meta_tes(fp, true, btes);
            }
        }
        tv_blk.prefetch(rd, btes);

        const int r_begin = (pp_size_ > 1) ? block_to_stage_[bi] : 0;
        const int r_end   = (pp_size_ > 1) ? (r_begin + 1) : tp_size_;
        for (int r = r_begin; r < r_end; ++r) {
            const int tp_r = (pp_size_ > 1) ? 0 : r;
            auto& rs = ranks_[r];
            auto& blk = rs.blocks[bi];
            blk.spec = spec;
            blk.d_attn_norm = load_roq_fp32_vec(rd, lp + ".attention_norm.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
            read_roq_wide_scales(rd, sub, "attention", cfg_.max_forget, blk.attn_ws, &tv_blk);

            if (spec.mixer == M5MixerKind::GDP) {
                int q0 = tp_r * local_h * 128, qn = local_h * 128;
                int k0 = tp_r * local_h * 384, kn = local_h * 384;
                int v0 = tp_r * local_h * 192, vn = local_h * 192;
                int g0 = tp_r * local_h * 64,  gn = local_h * 64;
                int d0 = tp_r * local_h,       dn = local_h;
                int b0 = tp_r * local_h * 3,   bn = local_h * 3;
                const TensorEntry* te_q = rd.find_tensor(lp + ".attention.wq.weight");
                const TensorEntry* te_d = rd.find_tensor(lp + ".attention.w_decay.weight");
                const TensorEntry* te_b = rd.find_tensor(lp + ".attention.w_beta.weight");
                const bool split_db = (te_q && te_d && te_b) &&
                    (te_q->codec != te_d->codec || te_q->codec != te_b->codec ||
                     (is_ft_codec(static_cast<Codec>(te_q->codec)) &&
                      (((te_q->flags & TENSOR_FLAG_FWHT_OUT) != (te_d->flags & TENSOR_FLAG_FWHT_OUT)) ||
                       ((dn & 127) != 0) || ((bn & 127) != 0))));
                if (split_db) {
                    blk.gdp.qkvg_fused = load_roq_fused_rows(rd, {
                        {lp + ".attention.wq.weight", q0, qn},
                        {lp + ".attention.wk.weight", k0, kn},
                        {lp + ".attention.wv.weight", v0, vn},
                        {lp + ".attention.wo_gate.weight", g0, gn},
                    }, H, r, rs.vram_bytes, &tv_blk, up_ptr);
                    blk.gdp.db_fused = load_roq_fused_rows(rd, {
                        {lp + ".attention.w_decay.weight", d0, dn},
                        {lp + ".attention.w_beta.weight", b0, bn},
                    }, H, r, rs.vram_bytes, &tv_blk, up_ptr);
                } else {
                    blk.gdp.qkvg_fused = load_roq_fused_rows(rd, {
                        {lp + ".attention.wq.weight", q0, qn},
                        {lp + ".attention.wk.weight", k0, kn},
                        {lp + ".attention.wv.weight", v0, vn},
                        {lp + ".attention.wo_gate.weight", g0, gn},
                        {lp + ".attention.w_decay.weight", d0, dn},
                        {lp + ".attention.w_beta.weight", b0, bn},
                    }, H, r, rs.vram_bytes, &tv_blk, up_ptr);
                }
                blk.gdp.wo = load_roq_matrix(rd, lp + ".attention.wo.weight", tp_r, tp_size_, 2, r, rs.vram_bytes, true, &tv_blk, up_ptr);
                blk.gdp.d_conv_q = load_roq_fp32_vec(rd, lp + ".attention.q_conv1d.weight", q0 * 4, qn * 4, r, rs.vram_bytes, &tv_blk, up_ptr);
                blk.gdp.d_conv_k = load_roq_fp32_vec(rd, lp + ".attention.k_conv1d.weight", k0 * 4, kn * 4, r, rs.vram_bytes, &tv_blk, up_ptr);
                blk.gdp.d_conv_v = load_roq_fp32_vec(rd, lp + ".attention.v_conv1d.weight", v0 * 4, vn * 4, r, rs.vram_bytes, &tv_blk, up_ptr);
                blk.gdp.d_A_log = load_roq_fp32_vec(rd, lp + ".attention.decay.A_log", d0, dn, r, rs.vram_bytes, &tv_blk, up_ptr);
                blk.gdp.d_dt_bias = load_roq_fp32_vec(rd, lp + ".attention.decay.dt_bias", d0, dn, r, rs.vram_bytes, &tv_blk, up_ptr);
                blk.gdp.d_o_norm = load_roq_fp32_vec(rd, lp + ".attention.o_norm.weight", g0, gn, r, rs.vram_bytes, &tv_blk, up_ptr);
            } else {
                load_dsa_roq(lp, spec.has_indexer, tp_r, r, rs.vram_bytes, blk.dsa, &tv_blk);
            }

            if (spec.ffn == M5FfnKind::DENSE) {
                blk.has_ffn = true;
                std::string fp = "layers." + std::to_string(spec.ffn_sub);
                blk.d_ffn_norm = load_roq_fp32_vec(rd, fp + ".ffn_norm.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
                read_roq_wide_scales(rd, spec.ffn_sub, "ffn", cfg_.max_forget, blk.ffn_ws, &tv_blk);
                blk.dense.w1 = load_roq_matrix(rd, fp + ".ffn.ffn.w1.weight", tp_r, tp_size_, 1, r, rs.vram_bytes, true, &tv_blk, up_ptr);
                blk.dense.w2 = load_roq_matrix(rd, fp + ".ffn.ffn.w2.weight", tp_r, tp_size_, 2, r, rs.vram_bytes, true, &tv_blk, up_ptr);
            } else if (spec.ffn == M5FfnKind::MOE) {
                blk.has_ffn = true;
                std::string fp = "layers." + std::to_string(spec.ffn_sub);
                blk.d_ffn_norm = load_roq_fp32_vec(rd, fp + ".ffn_norm.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
                read_roq_wide_scales(rd, spec.ffn_sub, "ffn", cfg_.max_forget, blk.ffn_ws, &tv_blk);
                load_moe_meta_roq(fp, true, tp_r, r, rs.vram_bytes, blk.moe, &tv_blk);
            }
        }
    }
    tv_blk.slab.release();

    if (has_mtp_) {
        std::vector<const TensorEntry*> mtes = {
            rd.find_tensor("mtp_norm_e.weight"),
            rd.find_tensor("mtp_norm_h.weight"),
            rd.find_tensor("mtp_linear.weight"),
            rd.find_tensor("mtp_layers.0.attention_norm.weight"),
            rd.find_tensor("mtp_layers.0.ffn_norm.weight"),
            rd.find_tensor("mtp_norm.weight"),
        };
        collect_dsa_tes("mtp_layers.0", true, mtes);
        collect_moe_meta_tes("mtp_layers.0", false, mtes);
        tv_blk.prefetch(rd, mtes);

        const TensorEntry* w1m = rd.find_tensor("mtp_layers.0.experts.w1");
        const TensorEntry* w2m = rd.find_tensor("mtp_layers.0.experts.w2");
        M5ExpertFlags mf = inspect_expert_flags(w1m, w2m);

        const int mr_begin = (pp_size_ > 1) ? head_r : 0;
        const int mr_end   = (pp_size_ > 1) ? (head_r + 1) : tp_size_;
        for (int r = mr_begin; r < mr_end; ++r) {
            const int tp_r = (pp_size_ > 1) ? 0 : r;
            auto& rs = ranks_[r];
            rs.mtp.present = true;
            rs.mtp.d_norm_e = load_roq_fp32_vec(rd, "mtp_norm_e.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
            rs.mtp.d_norm_h = load_roq_fp32_vec(rd, "mtp_norm_h.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
            rs.mtp.linear = load_roq_matrix(rd, "mtp_linear.weight", tp_r, tp_size_, 0, r, rs.vram_bytes, true, &tv_blk, up_ptr);
            rs.mtp.d_attn_norm = load_roq_fp32_vec(rd, "mtp_layers.0.attention_norm.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
            load_dsa_roq("mtp_layers.0", true, tp_r, r, rs.vram_bytes, rs.mtp.dsa, &tv_blk);
            rs.mtp.d_ffn_norm = load_roq_fp32_vec(rd, "mtp_layers.0.ffn_norm.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
            load_moe_meta_roq("mtp_layers.0", false, tp_r, r, rs.vram_bytes, rs.mtp.moe, &tv_blk);
            rs.mtp.d_final_norm = load_roq_fp32_vec(rd, "mtp_norm.weight", 0, H, r, rs.vram_bytes, &tv_blk, up_ptr);
            rs.mtp.moe.w2_fast_qt_t158 = mf.w2_fast_qt_t158;
            rs.mtp.moe.w2_all_qt10     = mf.w2_all_qt10;
            rs.mtp.moe.w2_all_mxfp4    = mf.w2_all_mxfp4;
            rs.mtp.moe.w1_all_qt10     = mf.w1_all_qt10;
            rs.mtp.moe.w1_fast_qt      = mf.w1_fast_qt;
            rs.mtp.moe.w1_all_mxfp4    = mf.w1_all_mxfp4;
            rs.mtp.moe.w1_uniform_qt   = mf.w1_uniform_qt;
            rs.mtp.moe.w2_uniform_qt   = mf.w2_uniform_qt;
        }
        tv_blk.slab.release();

        // Read-Once MTP experts into VRAM via RoqPrefetchPipeline!
        if (w1m && w2m) {
            std::vector<PrefetchJob> mjobs = {
                {w1m->data_offset, w1m->data_bytes, 0},
                {w2m->data_offset, w2m->data_bytes, 1},
            };
            if (pp_size_ > 1) {
                RoqPrefetchPipeline::run(rd.fast_io(), std::move(mjobs),
                    [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                        const TensorEntry* te = (j.tag == 0) ? w1m : w2m;
                        DeviceMatrix dm;
                        dm.codec = static_cast<Codec>(te->codec);
                        dm.hadamard_seed = te->hadamard_seed;
                        dm.rows = static_cast<int>(te->shape[1]);
                        dm.cols = static_cast<int>(te->shape[2]);
                        dm.bytes = bytes;
                        ROQ_HIP_CHECK(hipSetDevice(head_r));
                        ROQ_HIP_CHECK(hipMalloc(&dm.d_ptr, bytes));
                        ROQ_HIP_CHECK(hipMemcpy(dm.d_ptr, data, bytes, hipMemcpyHostToDevice));
                        ranks_[head_r].vram_bytes += bytes;
                        if (j.tag == 0) ranks_[head_r].mtp.moe.experts_w1 = dm;
                        else            ranks_[head_r].mtp.moe.experts_w2 = dm;
                    }, 2ULL * 1024 * 1024 * 1024, true);
            } else {
                size_t vram_arr[2] = {ranks_[0].vram_bytes, tp_size_ == 2 ? ranks_[1].vram_bytes : 0};
                size_t gtt_arr[2]  = {ranks_[0].gtt_bytes,  tp_size_ == 2 ? ranks_[1].gtt_bytes  : 0};
                AlignedHostBuf mtp_reuse[2];
                RoqPrefetchPipeline::run(rd.fast_io(), std::move(mjobs),
                    [&](const PrefetchJob& j, const uint8_t* data, size_t /*bytes*/) {
                        DeviceMatrix out_m[2];
                        const TensorEntry* te = (j.tag == 0) ? w1m : w2m;
                        slice_and_upload_roq_experts_both_ranks(te, data, tp_size_, j.tag == 0, false,
                                                                uploader, mtp_reuse, out_m, vram_arr, gtt_arr);
                        for (int r = 0; r < tp_size_; ++r) {
                            if (j.tag == 0) ranks_[r].mtp.moe.experts_w1 = out_m[r];
                            else            ranks_[r].mtp.moe.experts_w2 = out_m[r];
                        }
                    }, 2ULL * 1024 * 1024 * 1024, true);
                for (int r = 0; r < tp_size_; ++r) ranks_[r].vram_bytes = vram_arr[r];
            }
        }
    }

    if (up_ptr) uploader.sync_all();
    for (int r = 0; r < n_ranks; ++r) {
        ranks_[r].scratch.allocate(cfg_, tp_size_, max_prefill_chunk_, r);
    }

    // Pass 2: Plan exact 3-tier placement for all MoE routed experts upfront (per-GPU VRAM budgets for PP>1!),
    // then stream ALL VRAM + GTT experts in ONE Read-Once ascending-file-offset io_uring O_DIRECT PrefetchPipeline!
    size_t vram_reserve = large_model ? ((pp_size_ > 1) ? (2200ULL * 1024 * 1024) : (3500ULL * 1024 * 1024))
                                      : ((cfg_.hidden_size >= 5000) ? (1000ULL * 1024 * 1024)
                                                                    : (1200ULL * 1024 * 1024));
    size_t stage_vram_budget[kMaxStages]{};
    for (int r = 0; r < n_ranks; ++r) {
        size_t vf = 0, vt = 0;
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMemGetInfo(&vf, &vt));
        stage_vram_budget[r] = (vf > vram_reserve) ? (vf - vram_reserve) : 0;
    }
    size_t vram_budget = stage_vram_budget[0];
    size_t used_emb_gtt = pin_emb ? emb_te->data_bytes : 0;
    size_t gtt_total_budget = (54ULL * 1024 * 1024 * 1024 > used_emb_gtt)
                                  ? (54ULL * 1024 * 1024 * 1024 - used_emb_gtt) : 0;
    size_t gtt_budget_per_rank = gtt_total_budget / static_cast<size_t>(tp_size_);

    struct M5ExpJobMeta {
        size_t bi = 0;
        int owner_stage = 0;
        bool is_w1 = true;
        bool to_gtt = false;
        const TensorEntry* te = nullptr;
    };
    std::vector<M5ExpJobMeta> exp_metas;
    std::vector<PrefetchJob> exp_jobs;
    std::vector<DirectGpuTransfer> tp1_direct_xfers;

    int n_vram = 0, n_gtt = 0, n_staged = 0;
    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        if (cfg_.blocks[bi].ffn != M5FfnKind::MOE) continue;
        std::string fp = "layers." + std::to_string(cfg_.blocks[bi].ffn_sub);
        const TensorEntry* w1_te = rd.find_tensor(fp + ".experts.w1");
        const TensorEntry* w2_te = rd.find_tensor(fp + ".experts.w2");
        if (!w1_te || !w2_te) throw std::runtime_error("Mistral5 .roq missing experts for " + fp);

        const int owner = (pp_size_ > 1) ? block_to_stage_[bi] : 0;
        size_t est_rank_bytes = (w1_te->data_bytes + w2_te->data_bytes + static_cast<size_t>(tp_size_) * 65536) /
                                static_cast<size_t>(tp_size_);
        size_t& cur_vb = (pp_size_ > 1) ? stage_vram_budget[owner] : vram_budget;
        bool to_vram = (est_rank_bytes <= cur_vb);
        bool to_gtt = (!to_vram && est_rank_bytes <= gtt_budget_per_rank);
        if (to_vram) { ++n_vram; cur_vb = (cur_vb > est_rank_bytes) ? (cur_vb - est_rank_bytes) : 0; }
        else if (to_gtt) { ++n_gtt; gtt_budget_per_rank = (gtt_budget_per_rank > est_rank_bytes) ? (gtt_budget_per_rank - est_rank_bytes) : 0; }
        else { ++n_staged; has_host_staged_layers_ = true; }

        M5ExpertFlags fl = inspect_expert_flags(w1_te, w2_te);
        const int er_begin = (pp_size_ > 1) ? owner : 0;
        const int er_end   = (pp_size_ > 1) ? (owner + 1) : tp_size_;
        for (int r = er_begin; r < er_end; ++r) {
            auto& moe = ranks_[r].blocks[bi].moe;
            moe.w2_fast_qt_t158 = fl.w2_fast_qt_t158;
            moe.w2_all_qt10     = fl.w2_all_qt10;
            moe.w2_all_mxfp4    = fl.w2_all_mxfp4;
            moe.w1_all_qt10     = fl.w1_all_qt10;
            moe.w1_fast_qt      = fl.w1_fast_qt;
            moe.w1_all_mxfp4    = fl.w1_all_mxfp4;
            moe.w1_uniform_qt   = fl.w1_uniform_qt;
            moe.w2_uniform_qt   = fl.w2_uniform_qt;
        }

        if (to_vram || to_gtt) {
            if (pp_size_ > 1) {
                uint32_t t1 = static_cast<uint32_t>(exp_metas.size());
                exp_metas.push_back({bi, owner, true, to_gtt, w1_te});
                exp_jobs.push_back({w1_te->data_offset, w1_te->data_bytes, t1});
                uint32_t t2 = static_cast<uint32_t>(exp_metas.size());
                exp_metas.push_back({bi, owner, false, to_gtt, w2_te});
                exp_jobs.push_back({w2_te->data_offset, w2_te->data_bytes, t2});
            } else if (tp_size_ == 1) {
                auto plan_tp1 = [&](const TensorEntry* te, bool is_w1) {
                    DeviceMatrix& dm = is_w1 ? ranks_[0].blocks[bi].moe.experts_w1 : ranks_[0].blocks[bi].moe.experts_w2;
                    dm.codec = static_cast<Codec>(te->codec);
                    dm.hadamard_seed = te->hadamard_seed;
                    dm.rows = static_cast<int>(te->shape[1]);
                    dm.cols = static_cast<int>(te->shape[2]);
                    dm.bytes = te->data_bytes;
                    dm.is_host_pinned = to_gtt;
                    ROQ_HIP_CHECK(hipSetDevice(0));
                    if (to_gtt) {
                        ROQ_HIP_CHECK(hipHostMalloc(&dm.d_ptr, dm.bytes, hipHostMallocMapped));
                        ranks_[0].gtt_bytes += dm.bytes;
                    } else {
                        ROQ_HIP_CHECK(hipMalloc(&dm.d_ptr, dm.bytes));
                        ranks_[0].vram_bytes += dm.bytes;
                    }
                    tp1_direct_xfers.push_back({te->data_offset, te->data_bytes, dm.d_ptr, nullptr, 0, 1, to_gtt, false});
                };
                plan_tp1(w1_te, true);
                plan_tp1(w2_te, false);
            } else {
                uint32_t t1 = static_cast<uint32_t>(exp_metas.size());
                exp_metas.push_back({bi, 0, true, to_gtt, w1_te});
                exp_jobs.push_back({w1_te->data_offset, w1_te->data_bytes, t1});
                uint32_t t2 = static_cast<uint32_t>(exp_metas.size());
                exp_metas.push_back({bi, 0, false, to_gtt, w2_te});
                exp_jobs.push_back({w2_te->data_offset, w2_te->data_bytes, t2});
            }
        } else {
            rd.advise_random(*w1_te);
            rd.advise_random(*w2_te);
            for (int r = er_begin; r < er_end; ++r) {
                auto& moe = ranks_[r].blocks[bi].moe;
                moe.is_host_staged = true;
                moe.h_w1_src = rd.tensor_ptr(*w1_te);
                moe.h_w2_src = rd.tensor_ptr(*w2_te);
                moe.h_w1_codec = static_cast<Codec>(w1_te->codec);
                moe.h_w2_codec = static_cast<Codec>(w2_te->codec);
                moe.h_w1_seed = w1_te->hadamard_seed;
                moe.h_w2_seed = w2_te->hadamard_seed;
                moe.h_full_E = static_cast<int>(w1_te->shape[0]);
                moe.h_full_I = static_cast<int>(w1_te->shape[1]);
                moe.h_full_L = static_cast<int>(w1_te->shape[2]);
            }
        }
    }

    TransferStats exp_st{};
    if (!tp1_direct_xfers.empty()) {
        exp_st = uploader.stream_batch(rd.fast_io(), std::move(tp1_direct_xfers));
    } else if (!exp_jobs.empty() && pp_size_ > 1) {
        exp_st = RoqPrefetchPipeline::run(rd.fast_io(), std::move(exp_jobs),
            [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                const auto& m = exp_metas[j.tag];
                const int dev = m.owner_stage;
                DeviceMatrix dm;
                dm.codec = static_cast<Codec>(m.te->codec);
                dm.hadamard_seed = m.te->hadamard_seed;
                dm.rows = static_cast<int>(m.te->shape[1]);
                dm.cols = static_cast<int>(m.te->shape[2]);
                dm.bytes = bytes;
                dm.is_host_pinned = m.to_gtt;
                ROQ_HIP_CHECK(hipSetDevice(dev));
                if (m.to_gtt) {
                    ROQ_HIP_CHECK(hipHostMalloc(&dm.d_ptr, bytes, hipHostMallocMapped));
                    parallel_memcpy(dm.d_ptr, data, bytes);
                    ranks_[dev].gtt_bytes += bytes;
                } else {
                    ROQ_HIP_CHECK(hipMalloc(&dm.d_ptr, bytes));
                    ROQ_HIP_CHECK(hipMemcpy(dm.d_ptr, data, bytes, hipMemcpyHostToDevice));
                    ranks_[dev].vram_bytes += bytes;
                }
                if (m.is_w1) ranks_[dev].blocks[m.bi].moe.experts_w1 = dm;
                else         ranks_[dev].blocks[m.bi].moe.experts_w2 = dm;
            }, 2ULL * 1024 * 1024 * 1024, true);
    } else if (!exp_jobs.empty()) {
        size_t vram_arr[2] = {ranks_[0].vram_bytes, ranks_[1].vram_bytes};
        size_t gtt_arr[2]  = {ranks_[0].gtt_bytes,  ranks_[1].gtt_bytes};
        AlignedHostBuf exp_reuse[2];
        exp_st = RoqPrefetchPipeline::run(rd.fast_io(), std::move(exp_jobs),
            [&](const PrefetchJob& j, const uint8_t* data, size_t /*bytes*/) {
                const auto& m = exp_metas[j.tag];
                DeviceMatrix out_m[2];
                slice_and_upload_roq_experts_both_ranks(m.te, data, tp_size_, m.is_w1, m.to_gtt,
                                                        uploader, exp_reuse, out_m, vram_arr, gtt_arr);
                for (int r = 0; r < tp_size_; ++r) {
                    if (m.is_w1) ranks_[r].blocks[m.bi].moe.experts_w1 = out_m[r];
                    else         ranks_[r].blocks[m.bi].moe.experts_w2 = out_m[r];
                }
            }, 2ULL * 1024 * 1024 * 1024, true);
        uploader.sync_all();
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r].vram_bytes = vram_arr[r];
            ranks_[r].gtt_bytes  = gtt_arr[r];
        }
    }

    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    printf("[Mistral5] FastIO load: %.2fs (experts %.2f GB @ %.2f GB/s %s)\n",
           tot_sec, exp_st.total_file_bytes / 1e9,
           (exp_st.total_file_bytes / 1e9) / std::max(exp_st.elapsed_sec, 1e-6),
           exp_st.used_warm_cache ? "WARM-cache" : (exp_st.used_o_direct ? "COLD-uring-direct" : (exp_st.used_io_uring ? "COLD-uring" : "COLD-pread")));
    fflush(stdout);

    if (has_host_staged_layers_) {
        kept_roq_reader_ = std::move(rd_ptr);
        int max_se = std::min(cfg_.num_experts, 256);
        size_t tbl_b = align_up(static_cast<size_t>(max_se) * sizeof(ExpertSlice), 128);
        size_t max_w1_e = align_up(matrix_payload_bytes(I_local, L, Codec::ROQ_MXFP4), 128);
        size_t max_w2_e = align_up(matrix_payload_bytes(L, I_local, Codec::ROQ_MXFP4), 128);
        size_t w1_cap = tbl_b + static_cast<size_t>(max_se) * max_w1_e;
        size_t w2_cap = tbl_b + static_cast<size_t>(max_se) * max_w2_e;
        size_t ids_cap = static_cast<size_t>(std::max(max_prefill_chunk_, 256)) * cfg_.top_k;
        for (int r = 0; r < n_ranks; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            rs.stage_max_experts = max_se;
            rs.stage_w1_cap = w1_cap;
            rs.stage_w2_cap = w2_cap;
            ROQ_HIP_CHECK(hipHostMalloc(&rs.h_stage_w1, w1_cap, hipHostMallocMapped));
            ROQ_HIP_CHECK(hipHostMalloc(&rs.h_stage_w2, w2_cap, hipHostMallocMapped));
            ROQ_HIP_CHECK(hipMalloc(&rs.d_stage_topk_ids, ids_cap * sizeof(int32_t)));
        }
    }

    for (int r = 0; r < n_ranks; ++r) {
        if (pp_size_ > 1) {
            printf("[Mistral5] Stage %d (GPU %d, blocks %d..%d) loaded (%.2f GB VRAM, %.2f GB Pinned GTT)\n",
                   r, r, stage_block_start_[r], stage_block_end_[r] - 1,
                   ranks_[r].vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   ranks_[r].gtt_bytes / (1024.0 * 1024.0 * 1024.0));
        } else {
            printf("[Mistral5] Rank %d loaded (%.2f GB VRAM, %.2f GB Pinned GTT)\n",
                   r, ranks_[r].vram_bytes / (1024.0 * 1024.0 * 1024.0),
                   ranks_[r].gtt_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }
    if (n_gtt > 0 || n_staged > 0 || pp_size_ > 1) {
        printf("[Mistral5] MoE placement: %d/%d VRAM, %d/%d Pinned GTT Zero-Copy, %d/%d Host-Staged | HIP Graph: %s\n",
               n_vram, cfg_.num_moe_layers, n_gtt, cfg_.num_moe_layers, n_staged, cfg_.num_moe_layers,
               has_host_staged_layers_ ? "OFF (staged)" : "ON");
    }

    if (pp_size_ > 1) {
        pp_comm_.init(pp_size_, nullptr, static_cast<size_t>(max_prefill_chunk_) * cfg_.num_residuals * H);
    } else if (tp_size_ == 2) {
        comm_.init(static_cast<size_t>(max_prefill_chunk_) * H);
        runner_.start();
    }
    if (const char* sv = std::getenv("ROQ_SKIP_VISION"); sv && sv[0] == '1') {
        printf("[Mistral5Vision] Skipped (ROQ_SKIP_VISION=1, text-only mode)\n");
    } else {
        vision_.load_from_roq(rd, 0);
    }
    loaded_ = true;
}

bool Mistral5Engine::attach_vision_from_dir(const std::string& model_dir) {
    if (vision_.is_loaded()) return true;
    if (!loaded_ || model_dir.empty()) return false;
    try {
        SafeTensorsDir st(model_dir);
        return vision_.load_from_safetensors(st, 0, true);
    } catch (...) {
        return false;
    }
}

void Mistral5Engine::free_all() {
    if (!loaded_) return;
    destroy_decode_graphs();
    lora_reg_.clear_all();
    vision_.free_all();
    if (pp_size_ > 1) {
        pp_comm_.destroy();
    } else if (tp_size_ == 2) {
        runner_.stop();
        comm_.destroy();
    }
    const int n_ranks = active_ranks();
    void* shared_emb = ranks_[0].tok_emb.is_host_pinned ? ranks_[0].tok_emb.d_ptr : nullptr;
    for (int r = 1; r < n_ranks; ++r) {
        if (shared_emb && ranks_[r].tok_emb.d_ptr == shared_emb) {
            ranks_[r].tok_emb.d_ptr = nullptr;
            ranks_[r].tok_emb.is_host_pinned = false;
        }
    }
    for (int r = 0; r < n_ranks; ++r) ranks_[r].free_all();
    kept_roq_reader_.reset();
    kept_st_ref_.reset();
    has_host_staged_layers_ = false;
    pp_size_ = 1;
    loaded_ = false;
}

ModelMetadata Mistral5Engine::metadata() const {
    ModelMetadata m;
    m.arch = ModelArch::MISTRAL5;
    m.arch_name = "mistral5";
    m.model_name = cfg_.model_name;
    m.vocab_size = cfg_.vocab_size;
    m.hidden_size = cfg_.hidden_size;
    m.num_layers = static_cast<int>(cfg_.blocks.size());
    m.max_position_embeddings = cfg_.max_position_embeddings;
    m.num_attention_heads = cfg_.n_heads;
    m.num_kv_heads = cfg_.n_kv_heads;
    m.head_dim = cfg_.head_dim;
    m.num_experts = cfg_.num_experts;
    m.experts_per_tok = cfg_.top_k;
    m.eos_token_id = cfg_.eos_token_id;
    m.im_end_token_id = cfg_.eos_token_id;
    m.has_mtp = has_mtp_;
    m.has_vision = vision_.is_loaded();
    return m;
}

double Mistral5Engine::vram_used_gb() const {
    size_t tot = vision_.vram_bytes();
    const int n_ranks = active_ranks();
    for (int r = 0; r < n_ranks; ++r) tot += ranks_[r].vram_bytes;
    return static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0) + lora_reg_.total_vram_gb();
}

int Mistral5Engine::load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale) {
    LoraAdapterHost host;
    host.load(adapter_path);

    LoraRegistry::Adapter ad;
    ad.name = name;
    ad.path = adapter_path;
    ad.default_scale = default_scale;
    ad.max_rank = host.max_rank();
    ad.total_adapter_modules = static_cast<int>(host.num_projections());

    int matched_logical = 0;
    const int n_ranks = active_ranks();
    const int head_r = head_rank();

    // LM Head (on head_r in PP mode, sharded across TP ranks in TP mode)
    if (const auto* p_lm = host.find_any({"output", "lm_head"})) {
        ++matched_logical;
        if (pp_size_ > 1) {
            LoraSlot s = LoraRegistry::upload_col_split(*p_lm, ranks_[head_r].vocab_start, ranks_[head_r].vocab_count, head_r);
            ad.vram_bytes += s.vram_bytes;
            ad.bindings.push_back({&ranks_[head_r].lm_head, s});
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                LoraSlot s = LoraRegistry::upload_col_split(*p_lm, ranks_[r].vocab_start, ranks_[r].vocab_count, r);
                ad.vram_bytes += s.vram_bytes;
                ad.bindings.push_back({&ranks_[r].lm_head, s});
            }
        }
    }

    const int n_blks = static_cast<int>(cfg_.blocks.size());
    for (int l = 0; l < n_blks; ++l) {
        const auto& bspec = cfg_.blocks[l];
        std::string mpfx = "layers." + std::to_string(bspec.mixer_sub) + ".";
        std::string fpfx = "layers." + std::to_string(bspec.ffn_sub) + ".";

        // Collect all ranks that own block l (all tp_size_ ranks in TP mode; single stage in PP mode)
        std::vector<int> owners;
        if (pp_size_ > 1) {
            if (l < static_cast<int>(block_to_stage_.size())) owners.push_back(block_to_stage_[l]);
        } else {
            for (int r = 0; r < n_ranks; ++r) owners.push_back(r);
        }
        if (owners.empty()) continue;

        auto bind_col_blk = [&](const LoraProjection* p, auto getter) {
            if (!p) return;
            ++matched_logical;
            for (int r : owners) {
                DeviceMatrix* dm = getter(ranks_[r].blocks[l]);
                if (!dm || !dm->d_ptr) continue;
                int local_r = dm->rows;
                int row0 = (pp_size_ > 1) ? 0 : (r * local_r);
                LoraSlot s = LoraRegistry::upload_col_split(*p, row0, local_r, r);
                ad.vram_bytes += s.vram_bytes;
                ad.bindings.push_back({dm, s});
            }
        };
        auto bind_row_blk = [&](const LoraProjection* p, auto getter) {
            if (!p) return;
            ++matched_logical;
            for (int r : owners) {
                DeviceMatrix* dm = getter(ranks_[r].blocks[l]);
                if (!dm || !dm->d_ptr) continue;
                int local_c = dm->cols;
                int col0 = (pp_size_ > 1) ? 0 : (r * local_c);
                LoraSlot s = LoraRegistry::upload_row_split(*p, col0, local_c, r);
                ad.vram_bytes += s.vram_bytes;
                ad.bindings.push_back({dm, s});
            }
        };
        auto bind_full_blk = [&](const LoraProjection* p, auto getter) {
            if (!p) return;
            ++matched_logical;
            for (int r : owners) {
                DeviceMatrix* dm = getter(ranks_[r].blocks[l]);
                if (!dm || !dm->d_ptr) continue;
                LoraSlot s = LoraRegistry::upload_full(*p, r);
                ad.vram_bytes += s.vram_bytes;
                ad.bindings.push_back({dm, s});
            }
        };

        if (bspec.mixer == M5MixerKind::GDP) {
            const auto* pqkvg = host.find_any({mpfx + "attention.wqkvg", mpfx + "self_attn.qkvg_proj"});
            if (pqkvg) {
                bind_col_blk(pqkvg, [](M5BlockWeightsGPU& b) { return &b.gdp.qkvg_fused; });
            } else {
                const auto* pq = host.find_any({mpfx + "attention.wq", mpfx + "self_attn.q_proj"});
                const auto* pk = host.find_any({mpfx + "attention.wk", mpfx + "self_attn.k_proj"});
                const auto* pv = host.find_any({mpfx + "attention.wv", mpfx + "self_attn.v_proj"});
                const auto* pg = host.find_any({mpfx + "attention.wo_gate", mpfx + "attention.wg",
                                                mpfx + "self_attn.g_proj", mpfx + "self_attn.gate_proj"});
                const auto* pd = host.find_any({mpfx + "attention.w_decay"});
                const auto* pb = host.find_any({mpfx + "attention.w_beta"});
                if (pq || pk || pv || pg || pd || pb) {
                    if (pq) ++matched_logical;
                    if (pk) ++matched_logical;
                    if (pv) ++matched_logical;
                    if (pg) ++matched_logical;
                    if (pd) ++matched_logical;
                    if (pb) ++matched_logical;
                    const int local_h = cfg_.gdp_heads / tp_size_;
                    const int q_loc = local_h * cfg_.gdp_qk_head_dim;
                    const int k_loc = local_h * cfg_.gdp_householder * cfg_.gdp_qk_head_dim;
                    const int v_loc = local_h * cfg_.gdp_householder * cfg_.gdp_v_head_dim;
                    const int g_loc = local_h * cfg_.gdp_v_head_dim;
                    const int d_loc = local_h;
                    const int b_loc = local_h * cfg_.gdp_householder;
                    for (int r : owners) {
                        int rk = (pp_size_ > 1) ? 0 : r;
                        auto& gdp = ranks_[r].blocks[l].gdp;
                        if (gdp.db_fused.d_ptr != nullptr) {
                            if (pq || pk || pv || pg) {
                                LoraSlot s = LoraRegistry::upload_segments_col_split(
                                    {pq, pk, pv, pg},
                                    {rk * q_loc, rk * k_loc, rk * v_loc, rk * g_loc},
                                    {q_loc, k_loc, v_loc, g_loc}, r);
                                if (s.d_A) {
                                    ad.vram_bytes += s.vram_bytes;
                                    ad.bindings.push_back({&gdp.qkvg_fused, s});
                                }
                            }
                            if (pd || pb) {
                                LoraSlot s = LoraRegistry::upload_segments_col_split(
                                    {pd, pb}, {rk * d_loc, rk * b_loc}, {d_loc, b_loc}, r);
                                if (s.d_A) {
                                    ad.vram_bytes += s.vram_bytes;
                                    ad.bindings.push_back({&gdp.db_fused, s});
                                }
                            }
                        } else {
                            LoraSlot s = LoraRegistry::upload_segments_col_split(
                                {pq, pk, pv, pg, pd, pb},
                                {rk * q_loc, rk * k_loc, rk * v_loc, rk * g_loc, rk * d_loc, rk * b_loc},
                                {q_loc, k_loc, v_loc, g_loc, d_loc, b_loc}, r);
                            if (s.d_A) {
                                ad.vram_bytes += s.vram_bytes;
                                ad.bindings.push_back({&gdp.qkvg_fused, s});
                            }
                        }
                    }
                }
            }
            bind_row_blk(host.find_any({mpfx + "attention.wo", mpfx + "self_attn.o_proj"}),
                         [](M5BlockWeightsGPU& b) { return &b.gdp.wo; });
        } else {
            const auto* pqkv = host.find_any({mpfx + "attention.wqkv", mpfx + "self_attn.qkv_proj"});
            if (pqkv) {
                bind_col_blk(pqkv, [](M5BlockWeightsGPU& b) { return &b.dsa.qkv_fused; });
            } else {
                const auto* pq = host.find_any({mpfx + "attention.wq", mpfx + "self_attn.q_proj"});
                const auto* pk = host.find_any({mpfx + "attention.wk", mpfx + "self_attn.k_proj"});
                const auto* pv = host.find_any({mpfx + "attention.wv", mpfx + "self_attn.v_proj"});
                const auto* pix = host.find_any({mpfx + "attention.indexer.wk"});
                if (pq || pk || pv || pix) {
                    if (pq) ++matched_logical;
                    if (pk) ++matched_logical;
                    if (pv) ++matched_logical;
                    if (pix) ++matched_logical;
                    const int q_loc  = (cfg_.n_heads / tp_size_) * cfg_.head_dim;
                    const int kv_loc = cfg_.dsa_kv_dim(); // MQA (n_kv_heads=1) replicated on each TP rank
                    for (int r : owners) {
                        int rk = (pp_size_ > 1) ? 0 : r;
                        auto& dsa = ranks_[r].blocks[l].dsa;
                        std::vector<const LoraProjection*> segs = {pq, pk, pv};
                        std::vector<int> r0s = {rk * q_loc, 0, 0};
                        std::vector<int> lrs = {q_loc, kv_loc, kv_loc};
                        if (dsa.has_indexer) {
                            segs.push_back(pix);
                            r0s.push_back(0);
                            lrs.push_back(cfg_.ix_dim);
                        }
                        LoraSlot s = LoraRegistry::upload_segments_col_split(segs, r0s, lrs, r);
                        if (s.d_A) {
                            ad.vram_bytes += s.vram_bytes;
                            ad.bindings.push_back({&dsa.qkv_fused, s});
                        }
                    }
                }
            }
            bind_row_blk(host.find_any({mpfx + "attention.wo", mpfx + "self_attn.o_proj"}),
                         [](M5BlockWeightsGPU& b) { return &b.dsa.wo; });
        }

        if (bspec.ffn == M5FfnKind::DENSE) {
            bind_col_blk(host.find_any({fpfx + "feed_forward.w1", fpfx + "mlp.w1", fpfx + "mlp.up_proj"}),
                         [](M5BlockWeightsGPU& b) { return &b.dense.w1; });
            bind_row_blk(host.find_any({fpfx + "feed_forward.w2", fpfx + "mlp.w2", fpfx + "mlp.down_proj"}),
                         [](M5BlockWeightsGPU& b) { return &b.dense.w2; });
        } else if (bspec.ffn == M5FfnKind::MOE) {
            bind_full_blk(host.find_any({fpfx + "feed_forward.gate", fpfx + "mlp.gate"}),
                          [](M5BlockWeightsGPU& b) { return &b.moe.gate; });
            bind_full_blk(host.find_any({fpfx + "feed_forward.down_proj", fpfx + "mlp.down_proj"}),
                          [](M5BlockWeightsGPU& b) { return &b.moe.down_proj; });
            bind_full_blk(host.find_any({fpfx + "feed_forward.up_proj", fpfx + "mlp.up_proj"}),
                          [](M5BlockWeightsGPU& b) { return &b.moe.up_proj; });
            bind_col_blk(host.find_any({fpfx + "feed_forward.shared_experts.w1", fpfx + "mlp.shared_experts.w1"}),
                         [](M5BlockWeightsGPU& b) { return &b.moe.shared_w1; });
            bind_row_blk(host.find_any({fpfx + "feed_forward.shared_experts.w2", fpfx + "mlp.shared_experts.w2"}),
                         [](M5BlockWeightsGPU& b) { return &b.moe.shared_w2; });
        }
    }

    ad.matched_modules = matched_logical;
    const double mb = static_cast<double>(ad.vram_bytes) / (1024.0 * 1024.0);
    const int tot_mods = ad.total_adapter_modules;
    const int max_r = ad.max_rank;
    lora_reg_.register_adapter(std::move(ad));
    printf("[Mistral5][LoRA] Loaded '%s' from %s (%d/%d modules matched, max_rank=%d, %.1f MB VRAM across %s=%d)\n",
           name.c_str(), adapter_path.c_str(), matched_logical, tot_mods, max_r, mb,
           pp_size_ > 1 ? "PP" : "TP", pp_size_ > 1 ? pp_size_ : tp_size_);
    return matched_logical;
}

bool Mistral5Engine::set_active_lora(const std::string& name, float scale_mul) {
    if (lora_reg_.active_name() == name && std::fabs(lora_reg_.active_scale() - scale_mul) < 1e-6f) {
        return true;
    }
    if (!lora_reg_.set_active(name, scale_mul)) return false;
    destroy_decode_graphs();
    return true;
}

std::unique_ptr<ISequenceState> Mistral5Engine::create_sequence_state(int max_ctx, KVCodec kvc) {
    int cap = (max_ctx > 0) ? max_ctx : max_ctx_;
    auto st = std::make_unique<Mistral5SequenceState>();
    st->allocate(cfg_, tp_size_, cap, kvc, has_mtp_, pp_size_,
                 (pp_size_ > 1) ? &gdp_owner_stage_ : nullptr,
                 (pp_size_ > 1) ? &dsa_owner_stage_ : nullptr);
    return st;
}

double Mistral5Engine::estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const {
    int n_dsa = cfg_.num_dsa_layers + (has_mtp_ ? 1 : 0);
    size_t kv_row = (kvc == KVCodec::BF16) ? 1024 : 516;
    size_t ix_row = static_cast<size_t>(cfg_.ix_dim) * 2; // 256 B/tok BF16
    size_t per_rank = static_cast<size_t>(n_dsa) * static_cast<size_t>(target_ctx) * (kv_row + ix_row);
    // Plus fixed GDP state (24.6 MB total)
    size_t gdp_fixed = static_cast<size_t>(cfg_.num_gdp_layers) * cfg_.gdp_heads * (64 * 128 * 4 + 3 * 704 * 4);
    return static_cast<double>(per_rank * tp_size_ + gdp_fixed) / (1024.0 * 1024.0 * 1024.0);
}

} // namespace roq
