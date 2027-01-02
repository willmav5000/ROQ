// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/runtime.h"
#include "roq/engine_common.h"
#include "roq/fast_io.h"
#include "roq/ft_codecs.h"
#include "roq/vision.h"
#include "roq/hip_utils.h"
#include "roq/safetensors.h"
#include "roq/soa_repack.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace roq {

void DeviceMatrix::free_on(int dev) {
    if (d_ptr) {
        if (is_host_pinned) {
            (void)hipHostFree(d_ptr);
        } else {
            (void)hipSetDevice(dev);
            (void)hipFree(d_ptr);
        }
        d_ptr = nullptr;
        bytes = 0;
        is_host_pinned = false;
    }
}

void TieredPLETable::init_staging(size_t max_batch_tokens, int tp_size) {
    staging_cap_tokens = max_batch_tokens;
    size_t bytes = max_batch_tokens * 16 * row_bytes;
    ROQ_HIP_CHECK(hipHostMalloc(&h_staging, bytes, hipHostMallocDefault));
    for (int r = 0; r < tp_size; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipMalloc(&d_staging[r], bytes));
    }
}

void TieredPLETable::gather_to_staging(const int64_t* ngram_ids, int num_tokens) {
    const int total = num_tokens * 16;
    total_lookups += static_cast<uint64_t>(total);
    if (!bf16_shards.empty()) {
        // Multi-shard BF16 reference lookup
        const int nshards = static_cast<int>(bf16_shards.size());
        for (int i = 0; i < total; ++i) {
            int64_t row = ngram_ids[i];
            auto it = std::upper_bound(bf16_shard_offsets.begin(), bf16_shard_offsets.end(), row);
            int s = static_cast<int>(it - bf16_shard_offsets.begin()) - 1;
            if (s < 0) s = 0;
            if (s >= nshards) s = nshards - 1;
            int64_t local_row = row - bf16_shard_offsets[s];
            std::memcpy(h_staging + static_cast<size_t>(i) * row_bytes,
                        bf16_shards[s] + static_cast<size_t>(local_row) * row_bytes,
                        row_bytes);
        }
    } else {
        // Contiguous compressed ROQ_NG2 / ROQ_NG3 table lookup (only 34B or 52B per row!)
        for (int i = 0; i < total; ++i) {
            int64_t row = ngram_ids[i];
            if (row < 0 || row >= num_rows) row = 0;
            std::memcpy(h_staging + static_cast<size_t>(i) * row_bytes,
                        host_table_ptr + static_cast<size_t>(row) * row_bytes,
                        row_bytes);
        }
    }
}

void TieredPLETable::free_all(int tp_size) {
    if (h_staging) { (void)hipHostFree(h_staging); h_staging = nullptr; }
    for (int r = 0; r < tp_size; ++r) {
        if (d_staging[r]) {
            (void)hipSetDevice(r);
            (void)hipFree(d_staging[r]);
            d_staging[r] = nullptr;
        }
    }
    if (owns_host_buf && owned_host_buf) {
        delete[] owned_host_buf;
        owned_host_buf = nullptr;
    }
}

namespace {

template <typename T>
T* upload_buf(const void* src, size_t bytes, int dev) {
    return upload_device_buf<T>(src, bytes, dev);
}

// Slice Qwen4 GDN in_proj_qkv [8192 = Q(2048)+K(2048)+V(4096), 2048] cleanly for TP rank r of tp!
std::vector<uint8_t> slice_gdn_qkv(const void* src, int cols, Codec codec, int r, int tp) {
    if (tp == 1) {
        size_t bytes = matrix_payload_bytes(8192, cols, codec);
        std::vector<uint8_t> out(bytes);
        std::memcpy(out.data(), src, bytes);
        return out;
    }
    int q_rows = 2048 / tp, k_rows = 2048 / tp, v_rows = 4096 / tp;
    int out_rows = q_rows + k_rows + v_rows; // 4096
    auto sq = slice_roq_rows(src, 8192, cols, codec, r * q_rows, q_rows);
    auto sk = slice_roq_rows(src, 8192, cols, codec, 2048 + r * k_rows, k_rows);
    auto sv = slice_roq_rows(src, 8192, cols, codec, 4096 + r * v_rows, v_rows);

    if (codec == Codec::BF16) {
        std::vector<uint8_t> out;
        out.reserve(sq.size() + sk.size() + sv.size());
        out.insert(out.end(), sq.begin(), sq.end());
        out.insert(out.end(), sk.begin(), sk.end());
        out.insert(out.end(), sv.begin(), sv.end());
        return out;
    }

    if (is_ft_codec(codec)) {
        size_t dst_rs = row_scales_padded_bytes(out_rows, codec);
        size_t trow_b = static_cast<size_t>(cols / 16) * ft_tile_bytes(codec);
        std::vector<uint8_t> out(matrix_payload_bytes(out_rows, cols, codec), 0);
        float* d_rs = reinterpret_cast<float*>(out.data());
        std::memcpy(d_rs, sq.data(), q_rows * 4);
        std::memcpy(d_rs + q_rows, sk.data(), k_rows * 4);
        std::memcpy(d_rs + q_rows + k_rows, sv.data(), v_rows * 4);
        size_t sq_rs = row_scales_padded_bytes(q_rows, codec);
        size_t sk_rs = row_scales_padded_bytes(k_rows, codec);
        size_t sv_rs = row_scales_padded_bytes(v_rows, codec);
        uint8_t* dst = out.data() + dst_rs;
        std::memcpy(dst, sq.data() + sq_rs, static_cast<size_t>(q_rows / 16) * trow_b);
        std::memcpy(dst + static_cast<size_t>(q_rows / 16) * trow_b, sk.data() + sk_rs, static_cast<size_t>(k_rows / 16) * trow_b);
        std::memcpy(dst + static_cast<size_t>((q_rows + k_rows) / 16) * trow_b, sv.data() + sv_rs, static_cast<size_t>(v_rows / 16) * trow_b);
        return out;
    }

    size_t dst_rs = row_scales_padded_bytes(out_rows, codec);
    size_t row_b = static_cast<size_t>(cols / ROQ_BLOCK_ELEMS) * block_bytes_for_codec(codec);
    std::vector<uint8_t> out(dst_rs + static_cast<size_t>(out_rows) * row_b, 0);

    // Combine row super-scales
    float* d_rs = reinterpret_cast<float*>(out.data());
    std::memcpy(d_rs, sq.data(), q_rows * 4);
    std::memcpy(d_rs + q_rows, sk.data(), k_rows * 4);
    std::memcpy(d_rs + q_rows + k_rows, sv.data(), v_rows * 4);

    // Combine blocks
    uint8_t* d_blks = out.data() + dst_rs;
    size_t q_rs = row_scales_padded_bytes(q_rows, codec);
    size_t k_rs = row_scales_padded_bytes(k_rows, codec);
    size_t v_rs = row_scales_padded_bytes(v_rows, codec);
    std::memcpy(d_blks, sq.data() + q_rs, q_rows * row_b);
    std::memcpy(d_blks + q_rows * row_b, sk.data() + k_rs, k_rows * row_b);
    std::memcpy(d_blks + (q_rows + k_rows) * row_b, sv.data() + v_rs, v_rows * row_b);
    return out;
}

// Reorder HC up matrix rows from [hc_count, hidden_size, cols] -> [hidden_size, hc_count, cols]
// so each warp's 4 HC branches are contiguous in VRAM (eliminates 278KB 4-way DRAM bank conflicts!)
std::vector<uint8_t> interleave_hc_up(const void* src_payload, Codec codec,
                                      int hc_count, int hidden_size, int cols) {
    const int total_rows = hc_count * hidden_size;
    if (codec == Codec::BF16) {
        size_t row_b = static_cast<size_t>(cols) * 2;
        std::vector<uint8_t> out(static_cast<size_t>(total_rows) * row_b);
        const uint8_t* sp = static_cast<const uint8_t*>(src_payload);
        for (int d = 0; d < hidden_size; ++d) {
            for (int c = 0; c < hc_count; ++c) {
                int src_r = c * hidden_size + d;
                int dst_r = d * hc_count + c;
                std::memcpy(out.data() + static_cast<size_t>(dst_r) * row_b,
                            sp + static_cast<size_t>(src_r) * row_b, row_b);
            }
        }
        return out;
    }
    size_t rs_bytes = row_scales_padded_bytes(total_rows, codec);
    size_t row_b = static_cast<size_t>(cols / ROQ_BLOCK_ELEMS) * block_bytes_for_codec(codec);
    std::vector<uint8_t> out(rs_bytes + static_cast<size_t>(total_rows) * row_b, 0);
    const float* src_rs = static_cast<const float*>(src_payload);
    float* dst_rs = reinterpret_cast<float*>(out.data());
    const uint8_t* src_blks = static_cast<const uint8_t*>(src_payload) + rs_bytes;
    uint8_t* dst_blks = out.data() + rs_bytes;
    for (int d = 0; d < hidden_size; ++d) {
        for (int c = 0; c < hc_count; ++c) {
            int src_r = c * hidden_size + d;
            int dst_r = d * hc_count + c;
            dst_rs[dst_r] = src_rs[src_r];
            std::memcpy(dst_blks + static_cast<size_t>(dst_r) * row_b,
                        src_blks + static_cast<size_t>(src_r) * row_b, row_b);
        }
    }
    return out;
}

} // namespace

void RoqEngine::load_roq(const std::string& roq_path, int tp_size, KVCodec kv_codec,
                         int max_ctx, int max_prefill_chunk) {
    verify_gfx1201_devices(tp_size);
    tp_size_ = tp_size;
    default_kv_codec_ = kv_codec;
    default_max_ctx_ = max_ctx;
    max_chunk_ = max_prefill_chunk;
    is_bf16_ref_ = false;

    roq_reader_ = std::make_unique<RoqReader>(roq_path);
    cfg_.init_ple_tables();

    printf("[RoqEngine] Loading %s (%.2f GB, TP=%d on gfx1201, KV=%d)...\n",
           roq_path.c_str(), roq_reader_->header().total_file_bytes / 1e9,
           tp_size_, static_cast<int>(kv_codec));

    // Read-Once O_DIRECT io_uring preload of all non-PLE GPU weights (zero double-reads across TP ranks!)
    RoqFilePreloader preloader;
    preloader.preload(*roq_reader_, "ple_embedding");
    auto tptr = [&](const TensorEntry& e) -> const void* { return preloader.ptr(*roq_reader_, e); };

    if (tp_size_ == 2) {
        comm_.init(max_chunk_ * cfg_.hidden_size * 4);
        dual_runner_.start();
    }

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        dev_cb_[r].upload(roq_reader_->codebooks(), r);
        dev_cb_[r].use_qt_v2 = (roq_reader_->header().flags & ROQ_FLAG_QT_V2) != 0;
        ROQ_HIP_CHECK(hipStreamCreate(&stream_[r]));
        ROQ_HIP_CHECK(hipStreamCreate(&ple_stream_[r]));
        ROQ_HIP_CHECK(hipEventCreateWithFlags(&ple_ready_[r], hipEventDisableTiming));
    }

    auto load_mat_full = [&](int r, const std::string& name, bool allow_soa = true) -> DeviceMatrix {
        const TensorEntry* e = roq_reader_->find_tensor(name);
        if (!e) throw std::runtime_error("Missing tensor in .roq: " + name);
        DeviceMatrix m;
        m.codec = static_cast<Codec>(e->codec);
        m.hadamard_seed = e->hadamard_seed;
        m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
        m.rows = static_cast<int>(e->shape[0]);
        m.cols = static_cast<int>(e->shape[1]);
        m.bytes = e->data_bytes;
        if (allow_soa && codec_supports_soa(m.codec)) {
            std::vector<uint8_t> tmp(e->data_bytes);
            std::memcpy(tmp.data(), tptr(*e), e->data_bytes);
            repack_matrix_aos_to_soa(tmp.data(), m.rows, m.cols, m.codec);
            m.d_ptr = upload_buf<uint8_t>(tmp.data(), tmp.size(), r);
            m.is_soa = true;
        } else {
            m.d_ptr = upload_buf<uint8_t>(tptr(*e), e->data_bytes, r);
        }
        return m;
    };

    auto load_mat_col_split = [&](int r, const std::string& name) -> DeviceMatrix {
        const TensorEntry* e = roq_reader_->find_tensor(name);
        if (!e) throw std::runtime_error("Missing tensor in .roq: " + name);
        int full_rows = static_cast<int>(e->shape[0]);
        int cols = static_cast<int>(e->shape[1]);
        int local_rows = full_rows / tp_size_;
        auto sliced = slice_roq_rows(tptr(*e), full_rows, cols,
                                     static_cast<Codec>(e->codec), r * local_rows, local_rows);
        DeviceMatrix m;
        m.codec = static_cast<Codec>(e->codec);
        m.hadamard_seed = e->hadamard_seed;
        m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
        m.rows = local_rows;
        m.cols = cols;
        m.bytes = sliced.size();
        if (codec_supports_soa(m.codec)) {
            repack_matrix_aos_to_soa(sliced.data(), m.rows, m.cols, m.codec);
            m.is_soa = true;
        }
        m.d_ptr = upload_buf<uint8_t>(sliced.data(), sliced.size(), r);
        return m;
    };

    auto load_mat_row_split = [&](int r, const std::string& name) -> DeviceMatrix {
        const TensorEntry* e = roq_reader_->find_tensor(name);
        if (!e) throw std::runtime_error("Missing tensor in .roq: " + name);
        int rows = static_cast<int>(e->shape[0]);
        int full_cols = static_cast<int>(e->shape[1]);
        int local_cols = full_cols / tp_size_;
        auto sliced = slice_roq_cols(tptr(*e), rows, full_cols,
                                     static_cast<Codec>(e->codec), r * local_cols, local_cols);
        DeviceMatrix m;
        m.codec = static_cast<Codec>(e->codec);
        m.hadamard_seed = e->hadamard_seed;
        m.out_fwht_seed = (e->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(e->hadamard_seed) : 0u;
        m.rows = rows;
        m.cols = local_cols;
        m.bytes = sliced.size();
        if (codec_supports_soa(m.codec)) {
            repack_matrix_aos_to_soa(sliced.data(), m.rows, m.cols, m.codec);
            m.is_soa = true;
        }
        m.d_ptr = upload_buf<uint8_t>(sliced.data(), sliced.size(), r);
        return m;
    };

    auto load_fp32 = [&](int r, const std::string& name) -> float* {
        const TensorEntry* e = roq_reader_->find_tensor(name);
        if (!e) throw std::runtime_error("Missing FP32 tensor in .roq: " + name);
        return upload_buf<float>(tptr(*e), e->data_bytes, r);
    };

    auto load_hc = [&](int r, const std::string& pfx, bool has_inject) -> HCWeightsGPU {
        HCWeightsGPU hc;
        hc.d_hc_norm = load_fp32(r, pfx + "hc_norm.weight");
        hc.down = load_mat_full(r, pfx + "input_mix_weight_down.weight");
        const TensorEntry* ue = roq_reader_->find_tensor(pfx + "input_mix_weight_up.weight");
        if (!ue) throw std::runtime_error("Missing tensor in .roq: " + pfx + "input_mix_weight_up.weight");
        Codec uc = static_cast<Codec>(ue->codec);
        if (is_ft_codec(uc)) {
            hc.up = load_mat_full(r, pfx + "input_mix_weight_up.weight", false);
            hc.up_interleaved = false;
        } else {
            auto up_inter = interleave_hc_up(tptr(*ue), uc, cfg_.hc_count, cfg_.hidden_size,
                                             static_cast<int>(ue->shape[1]));
            bool up_soa = codec_supports_soa(uc);
            if (up_soa) repack_matrix_aos_to_soa(up_inter.data(), static_cast<size_t>(ue->shape[0]), static_cast<size_t>(ue->shape[1]), uc);
            hc.up = {upload_buf<uint8_t>(up_inter.data(), up_inter.size(), r), up_inter.size(),
                     uc, ue->hadamard_seed, static_cast<int>(ue->shape[0]), static_cast<int>(ue->shape[1]), false, up_soa};
            hc.up_interleaved = true;
        }
        if (has_inject) hc.inject = load_mat_full(r, pfx + "block_inject_weight.weight");
        return hc;
    };

    // Load both GPUs in parallel threads!
    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        embed_tokens_[r] = load_mat_full(r, "model.language_model.embed_tokens.weight", false);
        lm_head_[r] = load_mat_col_split(r, "lm_head.weight");
        local_vocab_[r] = lm_head_[r].rows;
        vocab_offset_[r] = r * local_vocab_[r];
        final_mixer_[r] = load_hc(r, "model.language_model.hyper_connection_mixer.", false);

        layers_[r].resize(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = layers_[r][l];
            lw.is_full_attn = cfg_.is_full_attention(l);
            lw.has_ple = (l + 1 == cfg_.ple_layer_id);
            lw.attn_hc = load_hc(r, pfx + "attn_hyper_connection.", true);
            lw.mlp_hc  = load_hc(r, pfx + "mlp_hyper_connection.", true);

            if (lw.is_full_attn) {
                std::string ap = pfx + "self_attn.";
                lw.qsa_q = load_mat_col_split(r, ap + "q_proj.weight");
                lw.qsa_k = load_mat_col_split(r, ap + "k_proj.weight");
                lw.qsa_v = load_mat_col_split(r, ap + "v_proj.weight");
                lw.qsa_o = load_mat_row_split(r, ap + "o_proj.weight");
                lw.d_qsa_q_norm = load_fp32(r, ap + "q_norm.weight");
                lw.d_qsa_k_norm = load_fp32(r, ap + "k_norm.weight");
                lw.idx_qk = load_mat_full(r, ap + "indexer.index_qk_proj.weight");
                lw.d_idx_q_ln = load_fp32(r, ap + "indexer.q_layernorm.weight");
                lw.d_idx_k_ln = load_fp32(r, ap + "indexer.k_layernorm.weight");
            } else {
                std::string lp = pfx + "linear_attn.";
                const TensorEntry* qe = roq_reader_->find_tensor(lp + "in_proj_qkv.weight");
                Codec qc = static_cast<Codec>(qe->codec);
                auto qkv_s = slice_gdn_qkv(tptr(*qe), cfg_.hidden_size, qc, r, tp_size_);
                bool qkv_soa = codec_supports_soa(qc);
                if (qkv_soa) repack_matrix_aos_to_soa(qkv_s.data(), 8192 / tp_size_, cfg_.hidden_size, qc);
                lw.gdn_qkv = {upload_buf<uint8_t>(qkv_s.data(), qkv_s.size(), r), qkv_s.size(),
                              qc, qe->hadamard_seed, 8192 / tp_size_, cfg_.hidden_size, false, qkv_soa,
                              (qe->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(qe->hadamard_seed) : 0u};
                lw.gdn_z = load_mat_col_split(r, lp + "in_proj_z.weight");
                lw.gdn_a = load_mat_col_split(r, lp + "in_proj_a.weight");
                lw.gdn_b = load_mat_col_split(r, lp + "in_proj_b.weight");
                lw.gdn_out = load_mat_row_split(r, lp + "out_proj.weight");

                // Slice conv1d [8192, 4] matching Q/K/V split!
                const TensorEntry* ce = roq_reader_->find_tensor(lp + "conv1d.weight");
                const float* cf = static_cast<const float*>(tptr(*ce));
                int q_r = 2048 / tp_size_, k_r = 2048 / tp_size_, v_r = 4096 / tp_size_;
                std::vector<float> lc((q_r + k_r + v_r) * 4);
                std::memcpy(lc.data(), cf + (r * q_r) * 4, q_r * 4 * 4);
                std::memcpy(lc.data() + q_r * 4, cf + (2048 + r * k_r) * 4, k_r * 4 * 4);
                std::memcpy(lc.data() + (q_r + k_r) * 4, cf + (4096 + r * v_r) * 4, v_r * 4 * 4);
                lw.d_gdn_conv = upload_buf<float>(lc.data(), lc.size() * 4, r);

                int lvh = cfg_.linear_num_value_heads / tp_size_;
                const float* al = static_cast<const float*>(tptr(*roq_reader_->find_tensor(lp + "A_log")));
                const float* dt = static_cast<const float*>(tptr(*roq_reader_->find_tensor(lp + "dt_bias")));
                lw.d_gdn_A_log = upload_buf<float>(al + r * lvh, lvh * 4, r);
                lw.d_gdn_dt_bias = upload_buf<float>(dt + r * lvh, lvh * 4, r);
                lw.d_gdn_norm = load_fp32(r, lp + "norm.weight");
            }

            // MoE
            std::string mp = pfx + "mlp.";
            lw.moe_router = load_mat_full(r, mp + "gate.weight");
            lw.shared_e_gate = load_mat_full(r, mp + "shared_expert_gate.weight");
            lw.shared_gate = load_mat_col_split(r, mp + "shared_expert.gate_proj.weight");
            lw.shared_up   = load_mat_col_split(r, mp + "shared_expert.up_proj.weight");
            lw.shared_down = load_mat_row_split(r, mp + "shared_expert.down_proj.weight");

            const TensorEntry* gue = roq_reader_->find_tensor(mp + "experts.gate_up_proj");
            Codec gu_codec = Codec::EXPERT_MIXED;
            auto gus = slice_experts_gate_up(tptr(*gue), cfg_.num_experts,
                                             cfg_.moe_intermediate_size, cfg_.hidden_size, r, tp_size_, gu_codec);
            repack_experts_aos_to_soa(gus.data(), cfg_.num_experts,
                                      2 * (cfg_.moe_intermediate_size / tp_size_), cfg_.hidden_size, gu_codec);
            uint32_t gu_out_seed = (gue->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(gue->hadamard_seed) : 0u;
            lw.moe_experts_gu = {upload_buf<uint8_t>(gus.data(), gus.size(), r), gus.size(),
                                 gu_codec, gue->hadamard_seed,
                                 2 * (cfg_.moe_intermediate_size / tp_size_), cfg_.hidden_size, false,
                                 !is_ft_codec(gu_codec), gu_out_seed};

            const TensorEntry* dne = roq_reader_->find_tensor(mp + "experts.down_proj");
            Codec dn_codec = Codec::EXPERT_MIXED;
            auto dns = slice_experts_down(tptr(*dne), cfg_.num_experts,
                                          cfg_.hidden_size, cfg_.moe_intermediate_size, r, tp_size_, dn_codec);
            repack_experts_aos_to_soa(dns.data(), cfg_.num_experts,
                                      cfg_.hidden_size, cfg_.moe_intermediate_size / tp_size_, dn_codec);
            uint32_t dn_out_seed = (dne->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(dne->hadamard_seed) : 0u;
            lw.moe_experts_dn = {upload_buf<uint8_t>(dns.data(), dns.size(), r), dns.size(),
                                 dn_codec, dne->hadamard_seed,
                                 cfg_.hidden_size, cfg_.moe_intermediate_size / tp_size_, false,
                                 !is_ft_codec(dn_codec), dn_out_seed};

            if (lw.has_ple) {
                std::string pp = pfx + "ple.";
                lw.ple_key_proj = load_mat_full(r, pp + "key_proj.weight");
                lw.ple_val_proj = load_mat_full(r, pp + "value_proj.weight");
                lw.d_ple_norm_k = load_fp32(r, pp + "norm_key.weight");
                lw.d_ple_norm_q = load_fp32(r, pp + "norm_query.weight");
                lw.d_ple_norm_c = load_fp32(r, pp + "norm_conv.weight");
                lw.d_ple_conv   = load_fp32(r, pp + "conv1d.weight");
            }
        }

        // Load native MTP drafting layer if present
        if (roq_reader_->find_tensor("mtp.fc_embedding.weight")) {
            auto& m = mtp_[r];
            m.present = true;
            m.d_pre_norm_emb = load_fp32(r, "mtp.pre_fc_norm_embedding.weight");
            m.d_pre_norm_hid = load_fp32(r, "mtp.pre_fc_norm_hidden.weight");
            m.fc_emb = load_mat_full(r, "mtp.fc_embedding.weight");
            m.fc_hid = load_mat_full(r, "mtp.fc_hidden.weight");
            m.final_mixer = load_hc(r, "mtp.hyper_connection_mixer.", false);

            std::string mp = "mtp.layers.0.";
            m.layer0.is_full_attn = true;
            m.layer0.attn_hc = load_hc(r, mp + "attn_hyper_connection.", true);
            m.layer0.mlp_hc  = load_hc(r, mp + "mlp_hyper_connection.", true);
            m.layer0.qsa_q = load_mat_col_split(r, mp + "self_attn.q_proj.weight");
            m.layer0.qsa_k = load_mat_col_split(r, mp + "self_attn.k_proj.weight");
            m.layer0.qsa_v = load_mat_col_split(r, mp + "self_attn.v_proj.weight");
            m.layer0.qsa_o = load_mat_row_split(r, mp + "self_attn.o_proj.weight");
            m.layer0.d_qsa_q_norm = load_fp32(r, mp + "self_attn.q_norm.weight");
            m.layer0.d_qsa_k_norm = load_fp32(r, mp + "self_attn.k_norm.weight");
            m.layer0.idx_qk = load_mat_full(r, mp + "self_attn.indexer.index_qk_proj.weight");
            m.layer0.d_idx_q_ln = load_fp32(r, mp + "self_attn.indexer.q_layernorm.weight");
            m.layer0.d_idx_k_ln = load_fp32(r, mp + "self_attn.indexer.k_layernorm.weight");
            m.layer0.moe_router = load_mat_full(r, mp + "mlp.gate.weight");
            m.layer0.shared_e_gate = load_mat_full(r, mp + "mlp.shared_expert_gate.weight");
            m.layer0.shared_gate = load_mat_col_split(r, mp + "mlp.shared_expert.gate_proj.weight");
            m.layer0.shared_up   = load_mat_col_split(r, mp + "mlp.shared_expert.up_proj.weight");
            m.layer0.shared_down = load_mat_row_split(r, mp + "mlp.shared_expert.down_proj.weight");

            const TensorEntry* gue = roq_reader_->find_tensor(mp + "mlp.experts.gate_up_proj");
            Codec gu_codec = Codec::EXPERT_MIXED;
            auto gus = slice_experts_gate_up(tptr(*gue), cfg_.num_experts,
                                             cfg_.moe_intermediate_size, cfg_.hidden_size, r, tp_size_, gu_codec);
            repack_experts_aos_to_soa(gus.data(), cfg_.num_experts,
                                      2 * (cfg_.moe_intermediate_size / tp_size_), cfg_.hidden_size, gu_codec);
            uint32_t mgu_out_seed = (gue->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(gue->hadamard_seed) : 0u;
            m.layer0.moe_experts_gu = {upload_buf<uint8_t>(gus.data(), gus.size(), r), gus.size(),
                                       gu_codec, gue->hadamard_seed,
                                       2 * (cfg_.moe_intermediate_size / tp_size_), cfg_.hidden_size, false,
                                       !is_ft_codec(gu_codec), mgu_out_seed};
            const TensorEntry* dne = roq_reader_->find_tensor(mp + "mlp.experts.down_proj");
            Codec dn_codec = Codec::EXPERT_MIXED;
            auto dns = slice_experts_down(tptr(*dne), cfg_.num_experts,
                                          cfg_.hidden_size, cfg_.moe_intermediate_size, r, tp_size_, dn_codec);
            repack_experts_aos_to_soa(dns.data(), cfg_.num_experts,
                                      cfg_.hidden_size, cfg_.moe_intermediate_size / tp_size_, dn_codec);
            uint32_t mdn_out_seed = (dne->flags & TENSOR_FLAG_FWHT_OUT) ? ft_out_seed(dne->hadamard_seed) : 0u;
            m.layer0.moe_experts_dn = {upload_buf<uint8_t>(dns.data(), dns.size(), r), dns.size(),
                                       dn_codec, dne->hadamard_seed,
                                       cfg_.hidden_size, cfg_.moe_intermediate_size / tp_size_, false,
                                       !is_ft_codec(dn_codec), mdn_out_seed};
        }

        ws_[r].allocate(max_chunk_, local_vocab_[r], r);
        prealloc_gdn_chunk_scratch(r);
        prealloc_moe_grouped_scratch(r);
    };

    if (tp_size_ == 2) {
        std::thread t0(load_rank, 0), t1(load_rank, 1);
        t0.join(); t1.join();
    } else {
        load_rank(0);
    }
    preloader.release();

    // Bind zero-copy host-pinned PLE n-gram table (stays in 123 GiB RAM -> 0 GB VRAM!)
    std::string ple_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight";
    const TensorEntry* pe = roq_reader_->find_tensor(ple_name);
    if (pe) {
        roq_reader_->advise_random(*pe);
        ple_table_.host_table_ptr = static_cast<const uint8_t*>(roq_reader_->tensor_ptr(*pe));
        ple_table_.host_bytes = pe->data_bytes;
        ple_table_.num_rows = static_cast<int64_t>(pe->shape[0]);
        ple_table_.codec = static_cast<Codec>(pe->codec);
        ple_table_.row_bytes = block_bytes_for_codec(ple_table_.codec);
        ple_table_.hadamard_seed = pe->hadamard_seed;
        ple_table_.init_staging(max_chunk_, tp_size_);
    }

    // Load Qwen4 27-layer Vision Encoder if embedded in .roq (~0.47 GB on GPU 0)
    if (const char* sv = std::getenv("ROQ_SKIP_VISION"); sv && sv[0] == '1') {
        printf("[Qwen4Vision] Skipped (ROQ_SKIP_VISION=1, text-only mode)\n");
    } else {
        vision_ = std::make_unique<VisionEncoder>();
        if (!vision_->load_from_roq(*roq_reader_, 0)) {
            vision_.reset();
        }
    }

    // Pre-warm persistent kernel code objects so token 1 incurs zero fatbin cold-load latency
    if (can_use_persistent_decode()) {
        bool use_vq = false;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            Codec mc = layers_[0][l].moe_experts_dn.codec;
            if (mc == Codec::EXPERT_MIXED || mc == Codec::ROQ_L2 || mc == Codec::ROQ_L3 || mc == Codec::ROQ_L4_VQ) {
                use_vq = true;
                break;
            }
        }
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            (void)persistent_decode_grid_size(use_vq, default_kv_codec_);
            (void)persistent_verify_grid_size(use_vq, default_kv_codec_);
            if (has_mtp()) {
                Codec mc = mtp_[0].layer0.moe_experts_dn.codec;
                bool mvq = (mc == Codec::EXPERT_MIXED || mc == Codec::ROQ_L2 || mc == Codec::ROQ_L3 || mc == Codec::ROQ_L4_VQ);
                (void)persistent_mtp_grid_size(mvq);
            }
        }
    }

    printf("[RoqEngine] Loaded cleanly! VRAM used across %d GPUs: %.2f GB (PLE %.2f GB zero-copy host-pinned, Vision=%s)\n",
           tp_size_, vram_used_gb(), ple_table_.host_bytes / 1e9, vision_ ? "ON" : "OFF");
}

void RoqEngine::load_bf16_reference(const std::string& bf16_dir, int tp_size,
                                    int max_ctx, int max_prefill_chunk) {
    // BF16 reference mode: uses host-pinned unified/zero-copy memory for overflow layers
    // (since BF16 core = 70 GB > 64 GB VRAM on 2x R9700) so we get EXACT BF16 logits & WikiText-2 PPL!
    verify_gfx1201_devices(tp_size);
    tp_size_ = tp_size;
    default_kv_codec_ = KVCodec::BF16;
    default_max_ctx_ = max_ctx;
    max_chunk_ = max_prefill_chunk;
    is_bf16_ref_ = true;

    bf16_st_ = std::make_unique<SafeTensorsDir>(bf16_dir);
    cfg_ = Qwen4Config::from_json_file(bf16_dir + "/config.json");

    auto& st = *bf16_st_;
    CodebookBundle host_cb = build_universal_codebooks();

    if (tp_size_ == 2) {
        comm_.init(max_chunk_ * cfg_.hidden_size * 4);
        dual_runner_.start();
    }
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        dev_cb_[r].upload(host_cb, r);
        dev_cb_[r].use_qt_v2 = true;
        ROQ_HIP_CHECK(hipStreamCreate(&stream_[r]));
        ROQ_HIP_CHECK(hipStreamCreate(&ple_stream_[r]));
        ROQ_HIP_CHECK(hipEventCreateWithFlags(&ple_ready_[r], hipEventDisableTiming));
    }

    // Helper: upload to VRAM for layers 0..31 (54 GB total across 2 GPUs),
    // and hipHostRegister/hipHostMalloc zero-copy pinned RAM for layers 32..39 (14 GB) -> fits 64GB VRAM with headroom!
    auto alloc_bf16 = [&](int r, const void* src, size_t bytes, bool pin_host) -> void* {
        ROQ_HIP_CHECK(hipSetDevice(r));
        void* p = nullptr;
        if (pin_host) {
            ROQ_HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocMapped));
            std::memcpy(p, src, bytes);
        } else {
            ROQ_HIP_CHECK(hipMalloc(&p, bytes));
            ROQ_HIP_CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
        }
        return p;
    };

    auto load_bf16_full = [&](int r, const std::string& name, bool pin) -> DeviceMatrix {
        const auto& ti = st.info(name);
        auto buf = st.read_as_bf16(name);
        return {alloc_bf16(r, buf.data(), buf.size() * 2, pin), buf.size() * 2,
                Codec::BF16, 0, static_cast<int>(ti.shape[0]), static_cast<int>(ti.shape[1]), pin};
    };
    auto load_bf16_col = [&](int r, const std::string& name, bool pin) -> DeviceMatrix {
        const auto& ti = st.info(name);
        int fr = static_cast<int>(ti.shape[0]), c = static_cast<int>(ti.shape[1]);
        int lr = fr / tp_size_;
        auto sliced = slice_roq_rows(st.data_ptr(name), fr, c, Codec::BF16, r * lr, lr);
        return {alloc_bf16(r, sliced.data(), sliced.size(), pin), sliced.size(),
                Codec::BF16, 0, lr, c, pin};
    };
    auto load_bf16_row = [&](int r, const std::string& name, bool pin) -> DeviceMatrix {
        const auto& ti = st.info(name);
        int rows = static_cast<int>(ti.shape[0]), fc = static_cast<int>(ti.shape[1]);
        int lc = fc / tp_size_;
        auto sliced = slice_roq_cols(st.data_ptr(name), rows, fc, Codec::BF16, r * lc, lc);
        return {alloc_bf16(r, sliced.data(), sliced.size(), pin), sliced.size(),
                Codec::BF16, 0, rows, lc, pin};
    };
    auto load_f32 = [&](int r, const std::string& name) -> float* {
        auto v = st.read_as_fp32(name);
        return upload_buf<float>(v.data(), v.size() * 4, r);
    };
    auto load_hc = [&](int r, const std::string& pfx, bool has_inj) -> HCWeightsGPU {
        HCWeightsGPU hc;
        hc.d_hc_norm = load_f32(r, pfx + "hc_norm.weight");
        hc.down = load_bf16_full(r, pfx + "input_mix_weight_down.weight", false);
        hc.up   = load_bf16_full(r, pfx + "input_mix_weight_up.weight", false);
        if (has_inj) hc.inject = load_bf16_full(r, pfx + "block_inject_weight.weight", false);
        return hc;
    };

    printf("[RoqEngine] Loading official BF16 reference from %s (TP=%d, layers 0..31 VRAM + 32..39 zero-copy pinned)...\n",
           bf16_dir.c_str(), tp_size_);

    auto load_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        embed_tokens_[r] = load_bf16_full(r, "model.language_model.embed_tokens.weight", true);
        lm_head_[r] = load_bf16_col(r, "lm_head.weight", false);
        local_vocab_[r] = lm_head_[r].rows;
        vocab_offset_[r] = r * local_vocab_[r];
        final_mixer_[r] = load_hc(r, "model.language_model.hyper_connection_mixer.", false);

        layers_[r].resize(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            bool pin_experts = (l >= 32); // Keep 32 layers in VRAM (~26GB/GPU), last 8 in zero-copy pinned RAM!
            std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = layers_[r][l];
            lw.is_full_attn = cfg_.is_full_attention(l);
            lw.has_ple = (l + 1 == cfg_.ple_layer_id);
            lw.attn_hc = load_hc(r, pfx + "attn_hyper_connection.", true);
            lw.mlp_hc  = load_hc(r, pfx + "mlp_hyper_connection.", true);

            if (lw.is_full_attn) {
                std::string ap = pfx + "self_attn.";
                lw.qsa_q = load_bf16_col(r, ap + "q_proj.weight", false);
                lw.qsa_k = load_bf16_col(r, ap + "k_proj.weight", false);
                lw.qsa_v = load_bf16_col(r, ap + "v_proj.weight", false);
                lw.qsa_o = load_bf16_row(r, ap + "o_proj.weight", false);
                lw.d_qsa_q_norm = load_f32(r, ap + "q_norm.weight");
                lw.d_qsa_k_norm = load_f32(r, ap + "k_norm.weight");
                lw.idx_qk = load_bf16_full(r, ap + "indexer.index_qk_proj.weight", false);
                lw.d_idx_q_ln = load_f32(r, ap + "indexer.q_layernorm.weight");
                lw.d_idx_k_ln = load_f32(r, ap + "indexer.k_layernorm.weight");
            } else {
                std::string lp = pfx + "linear_attn.";
                auto qkv_s = slice_gdn_qkv(st.data_ptr(lp + "in_proj_qkv.weight"), cfg_.hidden_size, Codec::BF16, r, tp_size_);
                lw.gdn_qkv = {alloc_bf16(r, qkv_s.data(), qkv_s.size(), false), qkv_s.size(),
                              Codec::BF16, 0, 8192 / tp_size_, cfg_.hidden_size};
                lw.gdn_z = load_bf16_col(r, lp + "in_proj_z.weight", false);
                lw.gdn_a = load_bf16_col(r, lp + "in_proj_a.weight", false);
                lw.gdn_b = load_bf16_col(r, lp + "in_proj_b.weight", false);
                lw.gdn_out = load_bf16_row(r, lp + "out_proj.weight", false);

                auto cf = st.read_as_fp32(lp + "conv1d.weight");
                int q_r = 2048 / tp_size_, k_r = 2048 / tp_size_, v_r = 4096 / tp_size_;
                std::vector<float> lc((q_r + k_r + v_r) * 4);
                std::memcpy(lc.data(), cf.data() + (r * q_r) * 4, q_r * 4 * 4);
                std::memcpy(lc.data() + q_r * 4, cf.data() + (2048 + r * k_r) * 4, k_r * 4 * 4);
                std::memcpy(lc.data() + (q_r + k_r) * 4, cf.data() + (4096 + r * v_r) * 4, v_r * 4 * 4);
                lw.d_gdn_conv = upload_buf<float>(lc.data(), lc.size() * 4, r);

                int lvh = cfg_.linear_num_value_heads / tp_size_;
                auto al = st.read_as_fp32(lp + "A_log");
                auto dt = st.read_as_fp32(lp + "dt_bias");
                lw.d_gdn_A_log = upload_buf<float>(al.data() + r * lvh, lvh * 4, r);
                lw.d_gdn_dt_bias = upload_buf<float>(dt.data() + r * lvh, lvh * 4, r);
                lw.d_gdn_norm = load_f32(r, lp + "norm.weight");
            }

            std::string mp = pfx + "mlp.";
            lw.moe_router = load_bf16_full(r, mp + "gate.weight", false);
            lw.shared_e_gate = load_bf16_full(r, mp + "shared_expert_gate.weight", false);
            lw.shared_gate = load_bf16_col(r, mp + "shared_expert.gate_proj.weight", false);
            lw.shared_up   = load_bf16_col(r, mp + "shared_expert.up_proj.weight", false);
            lw.shared_down = load_bf16_row(r, mp + "shared_expert.down_proj.weight", false);

            // Slice BF16 routed experts cleanly across TP=2
            int li = cfg_.moe_intermediate_size / tp_size_;
            const uint8_t* gu_src = static_cast<const uint8_t*>(st.data_ptr(mp + "experts.gate_up_proj"));
            size_t e_gu_in = static_cast<size_t>(2 * cfg_.moe_intermediate_size) * cfg_.hidden_size * 2;
            size_t e_gu_out = static_cast<size_t>(2 * li) * cfg_.hidden_size * 2;
            std::vector<uint8_t> gu_buf(static_cast<size_t>(cfg_.num_experts) * e_gu_out);
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint8_t* ep = gu_src + e * e_gu_in;
                uint8_t* dp = gu_buf.data() + e * e_gu_out;
                size_t half_b = static_cast<size_t>(li) * cfg_.hidden_size * 2;
                std::memcpy(dp, ep + static_cast<size_t>(r * li) * cfg_.hidden_size * 2, half_b);
                std::memcpy(dp + half_b, ep + static_cast<size_t>(cfg_.moe_intermediate_size + r * li) * cfg_.hidden_size * 2, half_b);
            }
            lw.moe_experts_gu = {alloc_bf16(r, gu_buf.data(), gu_buf.size(), pin_experts), gu_buf.size(),
                                 Codec::BF16, 0, 2 * li, cfg_.hidden_size, pin_experts};

            const uint8_t* dn_src = static_cast<const uint8_t*>(st.data_ptr(mp + "experts.down_proj"));
            size_t e_dn_in = static_cast<size_t>(cfg_.hidden_size) * cfg_.moe_intermediate_size * 2;
            size_t e_dn_out = static_cast<size_t>(cfg_.hidden_size) * li * 2;
            std::vector<uint8_t> dn_buf(static_cast<size_t>(cfg_.num_experts) * e_dn_out);
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint8_t* ep = dn_src + e * e_dn_in;
                uint8_t* dp = dn_buf.data() + e * e_dn_out;
                for (int row = 0; row < cfg_.hidden_size; ++row) {
                    std::memcpy(dp + static_cast<size_t>(row) * li * 2,
                                ep + (static_cast<size_t>(row) * cfg_.moe_intermediate_size + r * li) * 2,
                                static_cast<size_t>(li) * 2);
                }
            }
            lw.moe_experts_dn = {alloc_bf16(r, dn_buf.data(), dn_buf.size(), pin_experts), dn_buf.size(),
                                 Codec::BF16, 0, cfg_.hidden_size, li, pin_experts};

            if (lw.has_ple) {
                std::string pp = pfx + "ple.";
                lw.ple_key_proj = load_bf16_full(r, pp + "key_proj.weight", false);
                lw.ple_val_proj = load_bf16_full(r, pp + "value_proj.weight", false);
                lw.d_ple_norm_k = load_f32(r, pp + "norm_key.weight");
                lw.d_ple_norm_q = load_f32(r, pp + "norm_query.weight");
                lw.d_ple_norm_c = load_f32(r, pp + "norm_conv.weight");
                lw.d_ple_conv   = load_f32(r, pp + "conv1d.weight");
            }
        }
        ws_[r].allocate(max_chunk_, local_vocab_[r], r);
        prealloc_gdn_chunk_scratch(r);
        prealloc_moe_grouped_scratch(r);
    };

    if (tp_size_ == 2) {
        std::thread t0(load_rank, 0), t1(load_rank, 1);
        t0.join(); t1.join();
    } else {
        load_rank(0);
    }

    // Bind 128 mmap'd BF16 PLE shards directly in host RAM!
    ple_table_.codec = Codec::BF16;
    ple_table_.row_bytes = 256; // 128 * BF16
    ple_table_.bf16_shards.resize(cfg_.split_ngram_parts);
    ple_table_.bf16_shard_offsets.resize(cfg_.split_ngram_parts);
    int64_t off = 0;
    for (int s = 0; s < cfg_.split_ngram_parts; ++s) {
        std::string sn = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
        ple_table_.bf16_shard_offsets[s] = off;
        ple_table_.bf16_shards[s] = static_cast<const uint8_t*>(st.data_ptr(sn));
        off += st.info(sn).shape[0];
    }
    ple_table_.num_rows = off;
    ple_table_.init_staging(max_chunk_, tp_size_);
    printf("[RoqEngine] BF16 reference loaded! VRAM used: %.2f GB\n", vram_used_gb());
}

// ============================================================================
// Unmodified Hugging Face PEFT LoRA / rsLoRA Adapter Support (Qwen4-35B-A3B)
// ============================================================================
int RoqEngine::load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale) {
    LoraAdapterHost host;
    host.load(adapter_path);

    LoraRegistry::Adapter ad;
    ad.name = name;
    ad.path = adapter_path;
    ad.default_scale = default_scale;
    ad.max_rank = host.max_rank();
    ad.total_adapter_modules = static_cast<int>(host.num_projections());

    int matched_logical = 0;

    auto bind_full = [&](const std::vector<std::string>& keys, auto mat_getter) {
        const auto* p = host.find_any(keys);
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            DeviceMatrix* dm = mat_getter(r);
            if (!dm || !dm->d_ptr) continue;
            if (p->rows != dm->rows || p->cols != dm->cols) {
                throw std::runtime_error("LoRA shape mismatch on " + p->module_name +
                                         ": expected [" + std::to_string(dm->rows) + "," + std::to_string(dm->cols) +
                                         "], got [" + std::to_string(p->rows) + "," + std::to_string(p->cols) + "]");
            }
            LoraSlot slot = LoraRegistry::upload_full(*p, r);
            ad.vram_bytes += slot.vram_bytes;
            ad.bindings.push_back({dm, slot});
        }
    };

    auto bind_col_split = [&](const std::vector<std::string>& keys, auto mat_getter) {
        const auto* p = host.find_any(keys);
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            DeviceMatrix* dm = mat_getter(r);
            if (!dm || !dm->d_ptr) continue;
            int local_rows = dm->rows;
            int full_rows  = local_rows * tp_size_;
            if (p->rows != full_rows || p->cols != dm->cols) {
                throw std::runtime_error("LoRA col-split shape mismatch on " + p->module_name +
                                         ": expected [" + std::to_string(full_rows) + "," + std::to_string(dm->cols) +
                                         "], got [" + std::to_string(p->rows) + "," + std::to_string(p->cols) + "]");
            }
            LoraSlot slot = LoraRegistry::upload_col_split(*p, r * local_rows, local_rows, r);
            ad.vram_bytes += slot.vram_bytes;
            ad.bindings.push_back({dm, slot});
        }
    };

    auto bind_row_split = [&](const std::vector<std::string>& keys, auto mat_getter) {
        const auto* p = host.find_any(keys);
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            DeviceMatrix* dm = mat_getter(r);
            if (!dm || !dm->d_ptr) continue;
            int local_cols = dm->cols;
            int full_cols  = local_cols * tp_size_;
            if (p->rows != dm->rows || p->cols != full_cols) {
                throw std::runtime_error("LoRA row-split shape mismatch on " + p->module_name +
                                         ": expected [" + std::to_string(dm->rows) + "," + std::to_string(full_cols) +
                                         "], got [" + std::to_string(p->rows) + "," + std::to_string(p->cols) + "]");
            }
            LoraSlot slot = LoraRegistry::upload_row_split(*p, r * local_cols, local_cols, r);
            ad.vram_bytes += slot.vram_bytes;
            ad.bindings.push_back({dm, slot});
        }
    };

    auto bind_hc_up = [&](const std::vector<std::string>& keys, auto hc_getter) {
        const auto* p = host.find_any(keys);
        if (!p) return;
        ++matched_logical;
        for (int r = 0; r < tp_size_; ++r) {
            HCWeightsGPU* hc = hc_getter(r);
            if (!hc || !hc->up.d_ptr) continue;
            if (p->rows != hc->up.rows || p->cols != hc->up.cols) {
                throw std::runtime_error("LoRA HC-up shape mismatch on " + p->module_name);
            }
            if (!hc->up_interleaved) {
                LoraSlot slot = LoraRegistry::upload_full(*p, r);
                ad.vram_bytes += slot.vram_bytes;
                ad.bindings.push_back({&hc->up, slot});
            } else {
                // Reorder B rows from [hc_count, hidden_size, rank] -> [hidden_size, hc_count, rank]
                LoraProjection reord = *p;
                const int hc_cnt = cfg_.hc_count;
                const int H = cfg_.hidden_size;
                for (int d = 0; d < H; ++d) {
                    for (int c = 0; c < hc_cnt; ++c) {
                        int src_r = c * H + d;
                        int dst_r = d * hc_cnt + c;
                        std::memcpy(reord.b_bf16.data() + static_cast<size_t>(dst_r) * p->rank,
                                    p->b_bf16.data() + static_cast<size_t>(src_r) * p->rank,
                                    static_cast<size_t>(p->rank) * sizeof(uint16_t));
                        if (!p->bias_fp32.empty()) reord.bias_fp32[dst_r] = p->bias_fp32[src_r];
                    }
                }
                LoraSlot slot = LoraRegistry::upload_full(reord, r);
                ad.vram_bytes += slot.vram_bytes;
                ad.bindings.push_back({&hc->up, slot});
            }
        }
    };

    // LM Head & Final HC Mixer
    bind_col_split({"lm_head"}, [&](int r) { return &lm_head_[r]; });
    bind_full({"model.language_model.hyper_connection_mixer.input_mix_weight_down"},
              [&](int r) { return &final_mixer_[r].down; });
    bind_hc_up({"model.language_model.hyper_connection_mixer.input_mix_weight_up"},
               [&](int r) { return &final_mixer_[r]; });

    // 40 Decoder Layers
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        bind_full({pfx + "attn_hyper_connection.input_mix_weight_down"},
                  [&](int r) { return &layers_[r][l].attn_hc.down; });
        bind_hc_up({pfx + "attn_hyper_connection.input_mix_weight_up"},
                   [&](int r) { return &layers_[r][l].attn_hc; });
        bind_full({pfx + "mlp_hyper_connection.input_mix_weight_down"},
                  [&](int r) { return &layers_[r][l].mlp_hc.down; });
        bind_hc_up({pfx + "mlp_hyper_connection.input_mix_weight_up"},
                   [&](int r) { return &layers_[r][l].mlp_hc; });

        if (cfg_.is_full_attention(l)) {
            std::string ap = pfx + "self_attn.";
            bind_col_split({ap + "q_proj"}, [&](int r) { return &layers_[r][l].qsa_q; });
            bind_col_split({ap + "k_proj"}, [&](int r) { return &layers_[r][l].qsa_k; });
            bind_col_split({ap + "v_proj"}, [&](int r) { return &layers_[r][l].qsa_v; });
            bind_row_split({ap + "o_proj"}, [&](int r) { return &layers_[r][l].qsa_o; });
            bind_full({ap + "indexer.index_qk_proj"}, [&](int r) { return &layers_[r][l].idx_qk; });
        } else {
            std::string lp = pfx + "linear_attn.";
            // Qwen4 GDN in_proj_qkv [8192 = Q(2048)+K(2048)+V(4096), 2048] splits Q, K, V independently per TP rank!
            if (const auto* p_qkv = host.find(lp + "in_proj_qkv")) {
                if (p_qkv->rows != 8192 || p_qkv->cols != cfg_.hidden_size) {
                    throw std::runtime_error("LoRA shape mismatch on " + p_qkv->module_name);
                }
                ++matched_logical;
                for (int r = 0; r < tp_size_; ++r) {
                    DeviceMatrix* dm = &layers_[r][l].gdn_qkv;
                    if (tp_size_ == 1) {
                        LoraSlot slot = LoraRegistry::upload_full(*p_qkv, r);
                        ad.vram_bytes += slot.vram_bytes;
                        ad.bindings.push_back({dm, slot});
                    } else {
                        int qr = 2048 / tp_size_, kr = 2048 / tp_size_, vr = 4096 / tp_size_;
                        int out_r = qr + kr + vr;
                        LoraProjection sl;
                        sl.module_name = p_qkv->module_name;
                        sl.rank = p_qkv->rank;
                        sl.rows = out_r;
                        sl.cols = p_qkv->cols;
                        sl.scale = p_qkv->scale;
                        sl.a_bf16 = p_qkv->a_bf16;
                        sl.b_bf16.resize(static_cast<size_t>(out_r) * sl.rank);
                        const size_t rk = static_cast<size_t>(sl.rank);
                        std::memcpy(sl.b_bf16.data(),
                                    p_qkv->b_bf16.data() + static_cast<size_t>(r * qr) * rk,
                                    static_cast<size_t>(qr) * rk * sizeof(uint16_t));
                        std::memcpy(sl.b_bf16.data() + static_cast<size_t>(qr) * rk,
                                    p_qkv->b_bf16.data() + static_cast<size_t>(2048 + r * kr) * rk,
                                    static_cast<size_t>(kr) * rk * sizeof(uint16_t));
                        std::memcpy(sl.b_bf16.data() + static_cast<size_t>(qr + kr) * rk,
                                    p_qkv->b_bf16.data() + static_cast<size_t>(4096 + r * vr) * rk,
                                    static_cast<size_t>(vr) * rk * sizeof(uint16_t));
                        if (!p_qkv->bias_fp32.empty()) {
                            sl.bias_fp32.resize(out_r);
                            std::memcpy(sl.bias_fp32.data(), p_qkv->bias_fp32.data() + r * qr, qr * 4);
                            std::memcpy(sl.bias_fp32.data() + qr, p_qkv->bias_fp32.data() + 2048 + r * kr, kr * 4);
                            std::memcpy(sl.bias_fp32.data() + qr + kr, p_qkv->bias_fp32.data() + 4096 + r * vr, vr * 4);
                        }
                        LoraSlot slot = LoraRegistry::upload_full(sl, r);
                        ad.vram_bytes += slot.vram_bytes;
                        ad.bindings.push_back({dm, slot});
                    }
                }
            }
            bind_col_split({lp + "in_proj_z"}, [&](int r) { return &layers_[r][l].gdn_z; });
            bind_col_split({lp + "in_proj_a"}, [&](int r) { return &layers_[r][l].gdn_a; });
            bind_col_split({lp + "in_proj_b"}, [&](int r) { return &layers_[r][l].gdn_b; });
            bind_row_split({lp + "out_proj"},  [&](int r) { return &layers_[r][l].gdn_out; });
        }

        std::string mp = pfx + "mlp.";
        bind_full({mp + "gate"}, [&](int r) { return &layers_[r][l].moe_router; });
        bind_col_split({mp + "shared_expert.gate_proj"}, [&](int r) { return &layers_[r][l].shared_gate; });
        bind_col_split({mp + "shared_expert.up_proj"},   [&](int r) { return &layers_[r][l].shared_up; });
        bind_row_split({mp + "shared_expert.down_proj"}, [&](int r) { return &layers_[r][l].shared_down; });
        if (const auto* p_ex_dn = host.find_any({mp + "experts.down_proj"})) {
            if (p_ex_dn->num_experts == cfg_.num_experts &&
                p_ex_dn->rows == cfg_.hidden_size &&
                p_ex_dn->cols == cfg_.moe_intermediate_size) {
                ++matched_logical;
                const int local_inter = cfg_.moe_intermediate_size / tp_size_;
                for (int r = 0; r < tp_size_; ++r) {
                    LoraSlot slot = LoraRegistry::upload_moe_row_split(*p_ex_dn, r * local_inter, local_inter, r);
                    ad.vram_bytes += slot.vram_bytes;
                    ad.bindings.push_back({&layers_[r][l].moe_experts_dn, slot});
                }
            }
        }

        if (l + 1 == cfg_.ple_layer_id) {
            bind_full({pfx + "ple.key_proj"},   [&](int r) { return &layers_[r][l].ple_key_proj; });
            bind_full({pfx + "ple.value_proj"}, [&](int r) { return &layers_[r][l].ple_val_proj; });
        }
    }

    ad.matched_modules = matched_logical;
    const double mb = static_cast<double>(ad.vram_bytes) / (1024.0 * 1024.0);
    const int tot_mods = ad.total_adapter_modules;
    const int max_r = ad.max_rank;
    lora_reg_.register_adapter(std::move(ad));
    printf("[Qwen4][LoRA] Loaded '%s' from %s (%d/%d modules matched, max_rank=%d, %.1f MB VRAM across TP=%d)\n",
           name.c_str(), adapter_path.c_str(), matched_logical, tot_mods, max_r, mb, tp_size_);
    return matched_logical;
}

bool RoqEngine::set_active_lora(const std::string& name, float scale_mul) {
    if (lora_reg_.active_name() == name && std::fabs(lora_reg_.active_scale() - scale_mul) < 1e-6f) {
        return true;
    }
    if (!lora_reg_.set_active(name, scale_mul)) return false;
    destroy_decode_graphs();
    pers_state_id_ = 0;
    pers_mtp_state_id_ = 0;
    return true;
}

} // namespace roq
