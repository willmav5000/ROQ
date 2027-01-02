// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/hip_utils.h"
#include "roq/mistral5_runtime.h"
#include "roq/quantizer.h"
#include "roq/safetensors.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace roq {

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

void Mistral5Engine::run_linear(int r, const float* d_x, const DeviceMatrix& W, float* d_y,
                                int T, bool accumulate, float relu2_clamp) {
    auto& rs = ranks_[r];
    hipStream_t st = rs.stream;
    const bool apply_r2 = (relu2_clamp > 0.0f);
    const bool has_lora = (W.lora != nullptr);
    auto finish_lora_r2 = [&]() {
        if (has_lora) launch_lora_add(d_x, *W.lora, d_y, T, W.rows, 0, st);
        if (apply_r2) launch_m5_clamped_relu2(d_y, T * W.rows, relu2_clamp, st);
    };
    if (W.codec == Codec::BF16) {
        launch_bf16_linear(d_x, reinterpret_cast<const uint16_t*>(W.d_ptr), d_y,
                           T, W.rows, W.cols, st, accumulate);
        finish_lora_r2();
        return;
    }
    if (is_ft_codec(W.codec)) {
        // Negative sentinel fuses exact Mistral-5 soft-tanh BF16-rounded clamped_relu2 (-40 launches/step!)
        float epi = (apply_r2 && !has_lora) ? (-relu2_clamp) : 0.0f;
        launch_roq_ft_linear(d_x, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, st,
                             accumulate, W.hadamard_seed, W.out_fwht_seed, false, epi);
        if (has_lora) finish_lora_r2();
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
        // Negative epilogue_silu_scale fuses exact Mistral-5 clamped squared ReLU inside roq_gemv (-32 launches/tok!)
        float epi = (apply_r2 && !has_lora) ? (-relu2_clamp) : 0.0f;
        launch_roq_gemv(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks, st,
                        accumulate, seed_pass, epi, W.is_soa);
        if (has_lora) finish_lora_r2();
        return;
    }
    // Pre-quantized FP8 path for large ROQ_FP8M SoA prefill (4x less A VRAM traffic, 0 redundant FP32->FP8 quant!)
    if (T > 64 && W.is_soa && W.codec == Codec::ROQ_FP8M && (W.cols & 63) == 0 && (W.cols & 127) == 0 && !accumulate) {
        auto* x_fp8 = reinterpret_cast<uint8_t*>(rs.scratch.d_x_rot);
        size_t fp8_bytes = (static_cast<size_t>(T) * W.cols + 255u) & ~size_t(255u);
        auto* x_sc  = reinterpret_cast<float*>(x_fp8 + fp8_bytes);
        launch_fwht128_rademacher_fp8(d_x, x_fp8, x_sc, T, W.cols, W.hadamard_seed, W.hadamard_seed != 0, st);
        launch_roq_gemm_wmma_fp8in(x_fp8, x_sc, W.d_ptr, d_y, T, W.rows, W.cols, st, false, 0.0f);
        finish_lora_r2();
        return;
    }
    const float* x_in = d_x;
    if (W.hadamard_seed != 0 && W.codec != Codec::ROQ_MXFP4) {
        launch_fwht128_rademacher(d_x, rs.scratch.d_x_rot, T, W.cols, W.hadamard_seed, false, st);
        x_in = rs.scratch.d_x_rot;
    }
    launch_roq_gemm_wmma(x_in, W.d_ptr, d_y, T, W.rows, W.cols, W.codec, rs.codebooks, st,
                         accumulate, W.is_soa, false, 0.0f);
    finish_lora_r2();
}

void Mistral5Engine::run_moe_experts(int r, const M5MoeWeightsGPU& moe,
                                     const float* d_z, const int32_t* d_topk_ids, const float* d_topk_w,
                                     float* d_y_out, int T, int moe_idx) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    hipStream_t stream = rs.stream;
    int I_local = cfg_.expert_hidden_dim / tp_size_;
    int L = cfg_.expert_latent_dim;
    int topk = cfg_.top_k;

    if (calib_active_ && moe_idx >= 0 && r == 0) {
        launch_m5_calib_accum_hz(d_z, calib_h_Hz_[moe_idx], T, L, stream);
    }

    if (!moe.is_host_staged) {
        if (is_ft_codec(moe.experts_w1.codec) && is_ft_codec(moe.experts_w2.codec)) {
            launch_roq_ft_moe_forward(d_z, d_topk_ids, d_topk_w,
                                      moe.experts_w1.d_ptr, moe.experts_w2.d_ptr,
                                      moe.experts_w1.codec, moe.experts_w2.codec,
                                      moe.experts_w1.hadamard_seed, moe.experts_w1.out_fwht_seed,
                                      moe.experts_w2.hadamard_seed, moe.experts_w2.out_fwht_seed,
                                      sc.d_moe_act, d_y_out,
                                      T, L, I_local, L, 0, cfg_.num_experts, topk,
                                      FtMoeAct::RELU2_CLAMP, cfg_.clamp_scale, 0.0f, false, stream);
            return;
        }
        const float* z_in = d_z;
        if (moe.experts_w1.hadamard_seed != 0 && moe.experts_w1.codec != Codec::ROQ_MXFP4) {
            launch_fwht128_rademacher(d_z, sc.d_x_rot, T, L, moe.experts_w1.hadamard_seed, false, stream);
            z_in = sc.d_x_rot;
        }
        launch_m5_latent_moe_experts(z_in, d_topk_ids, d_topk_w,
                                     moe.experts_w1.d_ptr, moe.experts_w2.d_ptr,
                                     moe.experts_w1.codec, moe.experts_w2.codec,
                                     moe.experts_w2.hadamard_seed,
                                     d_y_out, sc.d_moe_act,
                                     T, L, I_local, cfg_.num_experts, topk,
                                     cfg_.clamp_scale, rs.codebooks, stream,
                                     moe.w2_fast_qt_t158, moe.w2_all_qt10,
                                     moe.w1_all_qt10, moe.w1_all_mxfp4, moe.w1_fast_qt,
                                     moe.w2_all_mxfp4, !calib_active_,
                                     moe.w1_uniform_qt, moe.w2_uniform_qt);
        if (calib_active_ && moe_idx >= 0) {
            launch_m5_calib_accum_act(sc.d_moe_act, d_topk_ids, d_topk_w,
                                      calib_h_act_sq_[r][moe_idx],
                                      (r == 0) ? calib_h_rcnt_[moe_idx] : nullptr,
                                      (r == 0) ? calib_h_rwsq_[moe_idx] : nullptr,
                                      T, topk, I_local, r == 0, stream);
        }
        return;
    }

    // Tier C: Host mmap -> stage ONLY unique active experts per micro-batch into pinned GTT staging buffer!
    const float* z_in_all = d_z;
    if (moe.h_w1_seed != 0 && moe.h_w1_codec != Codec::ROQ_MXFP4) {
        launch_fwht128_rademacher(d_z, sc.d_x_rot, T, L, moe.h_w1_seed, false, stream);
        z_in_all = sc.d_x_rot;
    }

    std::vector<int32_t> h_ids(static_cast<size_t>(T) * topk);
    ROQ_HIP_CHECK(hipMemcpyAsync(h_ids.data(), d_topk_ids, h_ids.size() * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream));
    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

    auto infer_eff = [](size_t sb, Codec ec, int fixed_d, bool is_w1) -> int {
        if (sb == 0) return 0;
        size_t bb = block_bytes_for_codec(ec);
        if (bb == 0) return 0;
        if (is_w1) {
            size_t per_r = (static_cast<size_t>(fixed_d) / 128) * bb + (row_scales_padded_bytes(128, ec) > 0 ? 4u : 0u);
            return static_cast<int>(sb / per_r);
        }
        size_t hdr = row_scales_padded_bytes(fixed_d, ec);
        return (sb > hdr) ? static_cast<int>(((sb - hdr) / (static_cast<size_t>(fixed_d) * bb)) * 128) : 0;
    };

    for (int t0 = 0; t0 < T; ) {
        std::vector<int32_t> uniq_e;
        std::unordered_map<int32_t, int32_t> e_to_slot;
        int tb = 0;
        while (t0 + tb < T) {
            int new_needed = 0;
            for (int k = 0; k < topk; ++k) {
                int32_t e = h_ids[static_cast<size_t>(t0 + tb) * topk + k];
                if (e_to_slot.find(e) == e_to_slot.end()) ++new_needed;
            }
            if (tb > 0 && static_cast<int>(uniq_e.size()) + new_needed > rs.stage_max_experts) break;
            for (int k = 0; k < topk; ++k) {
                int32_t e = h_ids[static_cast<size_t>(t0 + tb) * topk + k];
                if (e_to_slot.find(e) == e_to_slot.end()) {
                    int32_t slot = static_cast<int32_t>(uniq_e.size());
                    e_to_slot[e] = slot;
                    uniq_e.push_back(e);
                }
            }
            ++tb;
        }
        std::vector<int32_t> remapped(static_cast<size_t>(tb) * topk);
        for (int i = 0; i < tb * topk; ++i) {
            remapped[i] = e_to_slot[h_ids[static_cast<size_t>(t0) * topk + i]];
        }
        int M = static_cast<int>(uniq_e.size());
        size_t tbl_b = align_up(static_cast<size_t>(M) * sizeof(ExpertSlice), 128);
        uint8_t* dst1 = static_cast<uint8_t*>(rs.h_stage_w1);
        uint8_t* dst2 = static_cast<uint8_t*>(rs.h_stage_w2);
        auto* tbl1 = reinterpret_cast<ExpertSlice*>(dst1);
        auto* tbl2 = reinterpret_cast<ExpertSlice*>(dst2);
        std::memset(dst1, 0, tbl_b);
        std::memset(dst2, 0, tbl_b);

        if (!moe.st_layer_prefix.empty() && kept_st_ref_) {
            // Stage directly from Official SafeTensors MXFP4 mmap!
            const SafeTensorsDir& st = *kept_st_ref_;
            int i0 = r * I_local;
            size_t w1_eb = matrix_payload_bytes(I_local, L, Codec::ROQ_MXFP4);
            size_t w2_eb = matrix_payload_bytes(L, I_local, Codec::ROQ_MXFP4);
            size_t w1_step = align_up(w1_eb, 128);
            size_t w2_step = align_up(w2_eb, 128);
            for (int u = 0; u < M; ++u) {
                tbl1[u] = {static_cast<uint32_t>(Codec::ROQ_MXFP4), 0, tbl_b + u * w1_step, w1_eb};
                tbl2[u] = {static_cast<uint32_t>(Codec::ROQ_MXFP4), 0, tbl_b + u * w2_step, w2_eb};
            }
            int w1_st_w = L / 2, w1_st_s = L / 32;
            int w2_st_w = moe.h_full_I / 2, w2_st_s = moe.h_full_I / 32;
            int w2_cb = I_local / 128, w2_b0 = i0 / 128;
            int nth = std::min(M, 8);
            std::vector<std::thread> pool;
            for (int th = 0; th < nth; ++th) {
                pool.emplace_back([&, th]() {
                    for (int u = th; u < M; u += nth) {
                        int e = uniq_e[u];
                        std::string ep = moe.st_layer_prefix + ".experts." + std::to_string(e);
                        const uint8_t* s1w = static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight"));
                        const uint8_t* s1s = static_cast<const uint8_t*>(st.data_ptr(ep + ".w1.weight_scale"));
                        pack_safetensors_mxfp4_to_roq(
                            s1w + static_cast<size_t>(i0) * w1_st_w,
                            s1s + static_cast<size_t>(i0) * w1_st_s,
                            dst1 + tbl1[u].rel_offset, I_local, L);

                        const uint8_t* s2w = static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight"));
                        const uint8_t* s2s = static_cast<const uint8_t*>(st.data_ptr(ep + ".w2.weight_scale"));
                        uint8_t* d2 = dst2 + tbl2[u].rel_offset;
                        for (int row = 0; row < L; ++row) {
                            const uint8_t* wr = s2w + static_cast<size_t>(row) * w2_st_w;
                            const uint8_t* sr = s2s + static_cast<size_t>(row) * w2_st_s;
                            uint8_t* dr = d2 + static_cast<size_t>(row) * w2_cb * 68;
                            for (int b = 0; b < w2_cb; ++b) {
                                int sb = w2_b0 + b;
                                std::memcpy(dr + b * 68, wr + sb * 64, 64);
                                std::memcpy(dr + b * 68 + 64, sr + sb * 4, 4);
                            }
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        } else {
            // Stage directly from .roq mmap (supports both homogeneous stacked and pruned EXPERT_MIXED!)
            const uint8_t* s1 = static_cast<const uint8_t*>(moe.h_w1_src);
            const uint8_t* s2 = static_cast<const uint8_t*>(moe.h_w2_src);
            std::vector<int> e_eff1(M, moe.h_full_I), e_eff2(M, moe.h_full_I);
            size_t off1 = tbl_b, off2 = tbl_b;
            for (int u = 0; u < M; ++u) {
                int e = uniq_e[u];
                Codec c1 = moe.h_w1_codec;
                Codec c2 = moe.h_w2_codec;
                if (moe.h_w1_codec == Codec::EXPERT_MIXED) {
                    const auto& sl = reinterpret_cast<const ExpertSlice*>(s1)[e];
                    c1 = static_cast<Codec>(sl.codec);
                    e_eff1[u] = infer_eff(sl.bytes, c1, L, true);
                }
                if (moe.h_w2_codec == Codec::EXPERT_MIXED) {
                    const auto& sl = reinterpret_cast<const ExpertSlice*>(s2)[e];
                    c2 = static_cast<Codec>(sl.codec);
                    e_eff2[u] = infer_eff(sl.bytes, c2, L, false);
                }
                int loc1 = e_eff1[u] / tp_size_;
                int loc2 = e_eff2[u] / tp_size_;
                size_t b1 = (loc1 > 0) ? matrix_payload_bytes(loc1, L, c1) : 0;
                size_t b2 = (loc2 > 0) ? matrix_payload_bytes(L, loc2, c2) : 0;
                tbl1[u] = {static_cast<uint32_t>(c1), moe.h_w1_seed, b1 ? off1 : 0, b1};
                tbl2[u] = {static_cast<uint32_t>(c2), moe.h_w2_seed, b2 ? off2 : 0, b2};
                off1 += align_up(b1, 128);
                off2 += align_up(b2, 128);
            }
            size_t full_eb1 = (moe.h_w1_codec != Codec::EXPERT_MIXED) ? matrix_payload_bytes(moe.h_full_I, L, moe.h_w1_codec) : 0;
            size_t full_eb2 = (moe.h_w2_codec != Codec::EXPERT_MIXED) ? matrix_payload_bytes(L, moe.h_full_I, moe.h_w2_codec) : 0;
            int nth = std::min(M, 8);
            std::vector<std::thread> pool;
            for (int th = 0; th < nth; ++th) {
                pool.emplace_back([&, th]() {
                    for (int u = th; u < M; u += nth) {
                        int e = uniq_e[u];
                        if (tbl1[u].bytes > 0) {
                            const uint8_t* es = (moe.h_w1_codec == Codec::EXPERT_MIXED)
                                                    ? (s1 + reinterpret_cast<const ExpertSlice*>(s1)[e].rel_offset)
                                                    : (s1 + static_cast<size_t>(e) * full_eb1);
                            Codec c1 = static_cast<Codec>(tbl1[u].codec);
                            if (tp_size_ == 1) {
                                std::memcpy(dst1 + tbl1[u].rel_offset, es, tbl1[u].bytes);
                            } else {
                                int loc1 = e_eff1[u] / tp_size_;
                                auto sl = slice_roq_rows(es, e_eff1[u], L, c1, r * loc1, loc1);
                                std::memcpy(dst1 + tbl1[u].rel_offset, sl.data(), sl.size());
                            }
                        }
                        if (tbl2[u].bytes > 0) {
                            const uint8_t* es = (moe.h_w2_codec == Codec::EXPERT_MIXED)
                                                    ? (s2 + reinterpret_cast<const ExpertSlice*>(s2)[e].rel_offset)
                                                    : (s2 + static_cast<size_t>(e) * full_eb2);
                            Codec c2 = static_cast<Codec>(tbl2[u].codec);
                            if (tp_size_ == 1) {
                                std::memcpy(dst2 + tbl2[u].rel_offset, es, tbl2[u].bytes);
                            } else {
                                int loc2 = e_eff2[u] / tp_size_;
                                auto sl = slice_roq_cols(es, L, e_eff2[u], c2, r * loc2, loc2);
                                std::memcpy(dst2 + tbl2[u].rel_offset, sl.data(), sl.size());
                            }
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        ROQ_HIP_CHECK(hipMemcpy(rs.d_stage_topk_ids, remapped.data(),
                                remapped.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        launch_m5_latent_moe_experts(z_in_all + static_cast<size_t>(t0) * L,
                                     rs.d_stage_topk_ids,
                                     d_topk_w + static_cast<size_t>(t0) * topk,
                                     rs.h_stage_w1, rs.h_stage_w2,
                                     Codec::EXPERT_MIXED, Codec::EXPERT_MIXED,
                                     moe.h_w2_seed,
                                     d_y_out + static_cast<size_t>(t0) * L,
                                     sc.d_moe_act,
                                     tb, L, I_local, M, topk,
                                     cfg_.clamp_scale, rs.codebooks, stream);
        if (calib_active_ && moe_idx >= 0) {
            launch_m5_calib_accum_act(sc.d_moe_act,
                                      d_topk_ids + static_cast<size_t>(t0) * topk,
                                      d_topk_w + static_cast<size_t>(t0) * topk,
                                      calib_h_act_sq_[r][moe_idx],
                                      (r == 0) ? calib_h_rcnt_[moe_idx] : nullptr,
                                      (r == 0) ? calib_h_rwsq_[moe_idx] : nullptr,
                                      tb, topk, I_local, r == 0, stream);
        }
        if (t0 + tb < T) {
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        }
        t0 += tb;
    }
}

void Mistral5Engine::restore_gdp_snap(Mistral5SequenceState& st, int snap_idx) {
    auto fn = [&](int r) {
        auto& pr = st.ranks[r];
        if (pr.owned_gdp_count <= 0) return;
        ROQ_HIP_CHECK(hipSetDevice(r));
        launch_m5_gdp_restore_all(pr.d_gdp_S_ptr_arr, pr.d_gdp_S_snap_ptr_arr,
                                  pr.d_gdp_conv_ptr_arr, pr.d_gdp_conv_snap_ptr_arr,
                                  pr.owned_gdp_count, st.gdp_local_heads, snap_idx, ranks_[r].stream);
    };
    if (pp_size_ > 1) {
        for (int s = 0; s < pp_size_; ++s) fn(s);
    } else if (tp_size_ == 2) {
        runner_.run_both(fn);
    } else {
        fn(0);
    }
}

void Mistral5Engine::destroy_decode_graphs() {
    for (int m = 0; m < 2; ++m) {
        for (int r = 0; r < kMaxStages; ++r) {
            if (decode_graph_exec_[m][r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(decode_graph_exec_[m][r]);
                decode_graph_exec_[m][r] = nullptr;
            }
            for (int t = 0; t < 6; ++t) {
                if (verify_graph_exec_[m][t][r]) {
                    (void)hipSetDevice(r);
                    (void)hipGraphExecDestroy(verify_graph_exec_[m][t][r]);
                    verify_graph_exec_[m][t][r] = nullptr;
                }
            }
            for (int s = 0; s < 8; ++s) {
                if (mtp_graph_exec_[m][s][r]) {
                    (void)hipSetDevice(r);
                    (void)hipGraphExecDestroy(mtp_graph_exec_[m][s][r]);
                    mtp_graph_exec_[m][s][r] = nullptr;
                }
            }
        }
        decode_graph_state_id_[m] = 0;
        decode_graph_kv_cap_[m] = 0;
        decode_graph_ix_cap_[m] = 0;
        decode_graph_ix_ptr_[m] = nullptr;
        for (int t = 0; t < 6; ++t) {
            verify_graph_state_id_[m][t] = 0;
            verify_graph_kv_cap_[m][t] = 0;
            verify_graph_ix_cap_[m][t] = 0;
            verify_graph_ix_ptr_[m][t] = nullptr;
        }
        for (int s = 0; s < 8; ++s) {
            mtp_graph_state_id_[m][s] = 0;
            mtp_graph_kv_cap_[m][s] = 0;
            mtp_graph_ix_cap_[m][s] = 0;
            mtp_graph_ix_ptr_[m][s] = nullptr;
        }
    }
}

namespace {
inline int compute_sparse_ix_bucket(int active_end, int ix_topk, int kv_cap) {
    if (active_end <= ix_topk) return 0;
    int cap = 4096;
    while (cap < active_end && cap < kv_cap) {
        if (cap < 32768) cap += 4096;
        else cap <<= 1;
    }
    if (cap > kv_cap) cap = kv_cap;
    if (cap < active_end) cap = active_end;
    return cap;
}
} // namespace

void Mistral5Engine::record_target_body_on_rank(int r, Mistral5SequenceState& st, int T, int pos_start,
                                                bool compute_logits, bool all_logits, bool argmax_only,
                                                bool commit_state, bool capture_gdp_snaps,
                                                const int32_t* d_pos_ptr, int sparse_ix_cap,
                                                bool topk_mode, float topk_inv_temp) {
    auto& rs = ranks_[r];
    auto& sc = rs.scratch;
    auto& pr = st.ranks[r];
    hipStream_t stream = rs.stream;

    int H = cfg_.hidden_size;
    int local_h = cfg_.gdp_heads / tp_size_;
    int local_q = cfg_.n_heads / tp_size_;
    int L = cfg_.expert_latent_dim;
    int lr = compute_logits ? (all_logits ? T : 1) : 0;

    const bool is_first = (pp_size_ == 1 || r == 0);
    const bool is_last  = (pp_size_ == 1 || r == pp_size_ - 1);
    const size_t bi_start = (pp_size_ > 1) ? static_cast<size_t>(stage_block_start_[r]) : 0;
    const size_t bi_end   = (pp_size_ > 1) ? static_cast<size_t>(stage_block_end_[r])   : rs.blocks.size();

    // 1. Embed -> 3 wide residual streams [T, 3, H] (+ optional multimodal vision scatter!)
    if (is_first) {
        launch_m5_embed_wide(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.codebooks,
                             sc.d_streams, T, H, cfg_.num_residuals, stream);
        if (mm_vis_count_ > 0 && r < 2 && mm_vis_embeds_[r] && mm_vis_tok_idx_[r]) {
            launch_mm_scatter_embeds(sc.d_streams, mm_vis_embeds_[r], mm_vis_tok_idx_[r],
                                     mm_vis_count_, H, cfg_.num_residuals, stream);
        }
    }

    // 2. Initial read + RMSNorm for this stage's first block
    if (bi_start < bi_end) {
        const auto& b0 = rs.blocks[bi_start];
        bool b0_sc = (b0.spec.ffn == M5FfnKind::MOE && b0.moe.has_shortcut);
        launch_m5_wide_read_norm(sc.d_streams,
                                 b0.attn_ws.rd, b0.d_attn_norm, sc.d_x_mixer,
                                 b0_sc, b0.moe.shortcut_rd, b0.moe.d_shortcut_norm, sc.d_x_shortcut,
                                 T, H, cfg_.norm_eps, stream);
    }

    // 3. Hybrid Decoder Blocks owned by this stage/rank
    const bool fuse_m5_ar = (tp_size_ == 2 && !distill_cap_ && T <= 5 && H <= 8192);
    // Zero-split branch-parallel TP=2 prefill overlap on shortcut-MoE blocks:
    //   1) AR(d_m_out) + wide_write_read(-> d_x_ffn)  ||  Routed MoE(d_x_shortcut -> d_moe_y)
    //   2) AR(d_moe_y) + latent_rmsnorm(-> d_moe_ynorm) || Shared FFN(d_x_ffn -> d_s_out)
    //   3) AR(d_s_out)                                ||  up_proj(d_moe_ynorm -> d_f_out)
    // Runs at FULL batch T (zero duplicate 512E expert reads, 100% bit-exact vs serial)!
    const char* ovl_env = std::getenv("ROQ_TP2_OVERLAP");
    const bool ovl_enabled = !(ovl_env && ovl_env[0] == '0');
    const bool use_m5_ovl = (ovl_enabled && tp_size_ == 2 && pp_size_ == 1 && !distill_cap_ &&
                             !calib_active_ && !has_host_staged_layers_ && d_pos_ptr == nullptr &&
                             T >= 32 && rs.comm_stream != nullptr &&
                             rs.ovl_events.size() >= rs.blocks.size() * 6);
    int ovl_pb = 2, ovl_rb = 16;
    if (use_m5_ovl) {
        if (const char* s = std::getenv("ROQ_TP2_OVL_PB")) { int v = std::atoi(s); if (v > 0) ovl_pb = v; }
        if (const char* s = std::getenv("ROQ_TP2_OVL_RB")) { int v = std::atoi(s); if (v > 0) ovl_rb = v; }
    }

    for (size_t bi = bi_start; bi < bi_end; ++bi) {
        const auto& blk = rs.blocks[bi];
        const bool blk_ovl = (use_m5_ovl && blk.spec.ffn == M5FfnKind::MOE && blk.moe.has_shortcut);

        // --- Mixer: GDP or DSA ---
        bool m_out_needs_ar = false;
        if (blk.spec.mixer == M5MixerKind::GDP) {
            if (blk.gdp.db_fused.d_ptr == nullptr) {
                run_linear(r, sc.d_x_mixer, blk.gdp.qkvg_fused, sc.d_gdp_qkvg, T);
            } else {
                const int qkvg_cols = local_h * 768;
                const int db_cols   = local_h * 4;
                const int tot_cols  = local_h * 772;
                if (is_ft_codec(blk.gdp.qkvg_fused.codec)) {
                    launch_roq_ft_linear(sc.d_x_mixer, blk.gdp.qkvg_fused.d_ptr, sc.d_gdp_qkvg,
                                         T, qkvg_cols, H, blk.gdp.qkvg_fused.codec, stream,
                                         false, blk.gdp.qkvg_fused.hadamard_seed,
                                         blk.gdp.qkvg_fused.out_fwht_seed, false, 0.0f, tot_cols);
                    if (blk.gdp.qkvg_fused.lora) {
                        launch_lora_add(sc.d_x_mixer, *blk.gdp.qkvg_fused.lora, sc.d_gdp_qkvg, T, tot_cols, 0, stream);
                    }
                } else {
                    run_linear(r, sc.d_x_mixer, blk.gdp.qkvg_fused, sc.d_gdp_qkvg, T);
                }
                if (T == 1) {
                    run_linear(r, sc.d_x_mixer, blk.gdp.db_fused, sc.d_gdp_qkvg + qkvg_cols, 1);
                } else {
                    run_linear(r, sc.d_x_mixer, blk.gdp.db_fused, sc.d_gdp_y, T);
                    ROQ_HIP_CHECK(hipMemcpy2DAsync(sc.d_gdp_qkvg + qkvg_cols, static_cast<size_t>(tot_cols) * sizeof(float),
                                                   sc.d_gdp_y, static_cast<size_t>(db_cols) * sizeof(float),
                                                   static_cast<size_t>(db_cols) * sizeof(float), T,
                                                   hipMemcpyDeviceToDevice, stream));
                }
            }
            float* s_sn = (capture_gdp_snaps && !pr.d_gdp_S_snap.empty()) ? pr.d_gdp_S_snap[blk.spec.gdp_idx] : nullptr;
            float* c_sn = (capture_gdp_snaps && !pr.d_gdp_conv_snap.empty()) ? pr.d_gdp_conv_snap[blk.spec.gdp_idx] : nullptr;
            launch_m5_gdp_forward(sc.d_gdp_qkvg,
                                  blk.gdp.d_conv_q, blk.gdp.d_conv_k, blk.gdp.d_conv_v,
                                  blk.gdp.d_A_log, blk.gdp.d_dt_bias, blk.gdp.d_o_norm,
                                  pr.d_gdp_S[blk.spec.gdp_idx], pr.d_gdp_conv[blk.spec.gdp_idx],
                                  sc.d_gdp_y, T, local_h, cfg_.norm_eps, cfg_.gdp_decay_lb,
                                  commit_state, stream, s_sn, c_sn);
            run_linear(r, sc.d_gdp_y, blk.gdp.wo, sc.d_m_out, T);
            if (fuse_m5_ar) {
                m_out_needs_ar = true;
            } else if (!blk_ovl) {
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, T * H, stream);
                if (distill_cap_ && r == 0 && (*distill_cap_->d_save_m)[bi]) {
                    ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_m)[bi],
                                                 sc.d_m_out + static_cast<size_t>(distill_cap_->p0) * H,
                                                 static_cast<size_t>(distill_cap_->T_resp) * H * 4,
                                                 hipMemcpyDeviceToDevice, stream));
                }
            }
        } else {
            int dsa_idx = blk.spec.dsa_idx;
            int qkv_stride = local_q * 256 + 512 + (blk.dsa.has_indexer ? cfg_.ix_dim : 0);
            bool sparse_active = blk.dsa.has_indexer &&
                ((d_pos_ptr != nullptr) ? (sparse_ix_cap > 0) : (pos_start + T > cfg_.ix_topk));

            run_linear(r, sc.d_x_mixer, blk.dsa.qkv_fused, sc.d_dsa_qkv, T);
            launch_m5_dsa_kv_write(sc.d_dsa_qkv, pr.dsa_kv[dsa_idx],
                                   blk.dsa.d_k_norm_w, blk.dsa.d_k_norm_b,
                                   T, pos_start, local_q, qkv_stride, cfg_.ix_norm_eps, stream, d_pos_ptr);

            if (sparse_active) {
                launch_m5_layernorm(sc.d_x_mixer, blk.dsa.d_q_input_norm_w, blk.dsa.d_q_input_norm_b,
                                    sc.d_ix_qn, T, H, cfg_.ix_norm_eps, stream);
                run_linear(r, sc.d_ix_qn, blk.dsa.ix_wq_b, sc.d_ix_q, T);
                run_linear(r, sc.d_x_mixer, blk.dsa.ix_weights_proj, sc.d_ix_w, T);
                int s_stride = sc.ix_scores_stride;
                if (d_pos_ptr != nullptr) {
                    launch_m5_dsa_indexer_topk(sc.d_ix_q, sc.d_ix_w,
                                               pr.dsa_kv[dsa_idx].d_ix_k_bf16,
                                               sc.d_ix_scores, sc.d_topk_idx,
                                               T, pos_start, cfg_.ix_heads, cfg_.ix_topk, s_stride, stream,
                                               d_pos_ptr, sparse_ix_cap);
                } else {
                    const int row_batch = std::min(T, std::max(1, std::min(sc.ix_scores_rows, 64)));
                    for (int rb = 0; rb < T; rb += row_batch) {
                        int sub_r = std::min(row_batch, T - rb);
                        launch_m5_dsa_indexer_topk(
                            sc.d_ix_q + static_cast<size_t>(rb) * cfg_.ix_heads * cfg_.ix_dim,
                            sc.d_ix_w + static_cast<size_t>(rb) * cfg_.ix_heads,
                            pr.dsa_kv[dsa_idx].d_ix_k_bf16,
                            sc.d_ix_scores,
                            sc.d_topk_idx + static_cast<size_t>(rb) * cfg_.ix_topk,
                            sub_r, pos_start + rb, cfg_.ix_heads, cfg_.ix_topk, s_stride, stream);
                    }
                }
            }

            launch_m5_dsa_mqa_attention(sc.d_dsa_qkv, pr.dsa_kv[dsa_idx], sc.d_topk_idx,
                                        sc.d_dsa_y, sc.d_dsa_partial,
                                        T, pos_start, local_q, qkv_stride,
                                        cfg_.ix_topk, sparse_active, 32, stream, d_pos_ptr);
            run_linear(r, sc.d_dsa_y, blk.dsa.wo, sc.d_m_out, T);
            if (fuse_m5_ar) {
                m_out_needs_ar = true;
            } else if (!blk_ovl) {
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, T * H, stream);
                if (distill_cap_ && r == 0 && (*distill_cap_->d_save_m)[bi]) {
                    ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_m)[bi],
                                                 sc.d_m_out + static_cast<size_t>(distill_cap_->p0) * H,
                                                 static_cast<size_t>(distill_cap_->T_resp) * H * 4,
                                                 hipMemcpyDeviceToDevice, stream));
                }
            }
        }

        // --- FFN: NONE, DENSE, or 512E LATENT SHORTCUT MOE ---
        const float* last_upd = sc.d_m_out;
        const float* last_extra = nullptr;
        const WideScales* last_ws = &blk.attn_ws;
        bool last_upd_needs_ar = m_out_needs_ar;
        const float* last_ar_sub = m_out_needs_ar ? sc.d_m_out : nullptr;
        const float* last_rep_extra = nullptr;

        if (blk.spec.ffn == M5FfnKind::DENSE) {
            if (m_out_needs_ar) {
                comm_.allreduce_sum_m5_wide_write_read(r, sc.d_streams, sc.d_m_out, nullptr,
                                                       blk.attn_ws.ww, blk.attn_ws.rt,
                                                       true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                                       false, blk.ffn_ws.rd, nullptr, nullptr,
                                                       T, H, cfg_.norm_eps, stream);
            } else {
                launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                          blk.attn_ws.ww, blk.attn_ws.rt,
                                          true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                          false, blk.ffn_ws.rd, nullptr, nullptr,
                                          T, H, cfg_.norm_eps, stream);
            }
            run_linear(r, sc.d_x_ffn, blk.dense.w1, sc.d_dense_act, T, false, cfg_.clamp_scale);
            run_linear(r, sc.d_dense_act, blk.dense.w2, sc.d_f_out, T);
            if (fuse_m5_ar) {
                last_upd_needs_ar = true;
                last_ar_sub = sc.d_f_out;
                last_rep_extra = nullptr;
            } else {
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_f_out, T * H, stream);
                if (distill_cap_ && r == 0 && (*distill_cap_->d_save_f)[bi]) {
                    ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_f)[bi],
                                                 sc.d_f_out + static_cast<size_t>(distill_cap_->p0) * H,
                                                 static_cast<size_t>(distill_cap_->T_resp) * H * 4,
                                                 hipMemcpyDeviceToDevice, stream));
                }
                last_upd_needs_ar = false;
            }
            last_upd = sc.d_f_out;
            last_extra = nullptr;
            last_ws = &blk.ffn_ws;
        } else if (blk.spec.ffn == M5FfnKind::MOE && blk_ovl) {
            hipStream_t cstream = rs.comm_stream;
            hipEvent_t ev_m_ready     = rs.ovl_events[bi * 6 + 0];
            hipEvent_t ev_m_done      = rs.ovl_events[bi * 6 + 1];
            hipEvent_t ev_moe_y_ready = rs.ovl_events[bi * 6 + 2];
            hipEvent_t ev_moe_y_done  = rs.ovl_events[bi * 6 + 3];
            hipEvent_t ev_s_ready     = rs.ovl_events[bi * 6 + 4];
            hipEvent_t ev_s_done      = rs.ovl_events[bi * 6 + 5];

            // Overlap 1: comm_stream runs AR(d_m_out) + wide_write_read(-> d_x_ffn) while main runs FULL-T Routed MoE!
            ROQ_HIP_CHECK(hipEventRecord(ev_m_ready, stream));
            ROQ_HIP_CHECK(hipStreamWaitEvent(cstream, ev_m_ready, 0));
            comm_.allreduce_sum(r, sc.d_m_out, T * H, cstream, ovl_pb, ovl_rb);
            launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                      blk.attn_ws.ww, blk.attn_ws.rt,
                                      true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                      false, blk.ffn_ws.rd, nullptr, nullptr,
                                      T, H, cfg_.norm_eps, cstream, ovl_rb);
            ROQ_HIP_CHECK(hipEventRecord(ev_m_done, cstream));

            const float* x_routed = sc.d_x_shortcut;
            run_linear(r, x_routed, blk.moe.gate, sc.d_router_logits, T);
            launch_m5_router_topk(sc.d_router_logits, blk.moe.d_router_biases,
                                  sc.d_topk_ids, sc.d_topk_w, T, cfg_.num_experts, cfg_.top_k,
                                  cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
            run_linear(r, x_routed, blk.moe.down_proj, sc.d_moe_z, T);
            run_moe_experts(r, blk.moe, sc.d_moe_z, sc.d_topk_ids, sc.d_topk_w, sc.d_moe_y, T, -1);

            // Overlap 2: comm_stream runs AR(d_moe_y) + latent_rmsnorm while main runs FULL-T Shared FFN!
            ROQ_HIP_CHECK(hipEventRecord(ev_moe_y_ready, stream));
            ROQ_HIP_CHECK(hipStreamWaitEvent(cstream, ev_moe_y_ready, 0));
            comm_.allreduce_sum(r, sc.d_moe_y, T * L, cstream, ovl_pb, ovl_rb);
            launch_m5_latent_rmsnorm(sc.d_moe_y, blk.moe.d_expert_norm, sc.d_moe_ynorm,
                                     T, L, cfg_.norm_eps, cstream, ovl_rb);
            ROQ_HIP_CHECK(hipEventRecord(ev_moe_y_done, cstream));

            // Ensure sc.d_streams & sc.d_x_ffn are finished before Shared FFN / end-of-block wide write!
            ROQ_HIP_CHECK(hipStreamWaitEvent(stream, ev_m_done, 0));
            last_upd_needs_ar = false;
            if (blk.moe.has_shared) {
                run_linear(r, sc.d_x_ffn, blk.moe.shared_w1, sc.d_shared_act, T, false, cfg_.clamp_scale);
                run_linear(r, sc.d_shared_act, blk.moe.shared_w2, sc.d_s_out, T);
                // Overlap 3: comm_stream runs AR(d_s_out) while main runs up_proj(d_moe_ynorm -> d_f_out)!
                ROQ_HIP_CHECK(hipEventRecord(ev_s_ready, stream));
                ROQ_HIP_CHECK(hipStreamWaitEvent(cstream, ev_s_ready, 0));
                comm_.allreduce_sum(r, sc.d_s_out, T * H, cstream, ovl_pb, ovl_rb);
                ROQ_HIP_CHECK(hipEventRecord(ev_s_done, cstream));
                last_extra = sc.d_s_out;
            }
            ROQ_HIP_CHECK(hipStreamWaitEvent(stream, ev_moe_y_done, 0));
            run_linear(r, sc.d_moe_ynorm, blk.moe.up_proj, sc.d_f_out, T);
            if (blk.moe.has_shared) {
                ROQ_HIP_CHECK(hipStreamWaitEvent(stream, ev_s_done, 0));
            }
            last_upd = sc.d_f_out;
            last_ws = &blk.ffn_ws;
        } else if (blk.spec.ffn == M5FfnKind::MOE) {
            if (m_out_needs_ar) {
                comm_.allreduce_sum_m5_wide_write_read(r, sc.d_streams, sc.d_m_out, nullptr,
                                                       blk.attn_ws.ww, blk.attn_ws.rt,
                                                       true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                                       false, blk.ffn_ws.rd, nullptr, nullptr,
                                                       T, H, cfg_.norm_eps, stream);
            } else {
                launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                          blk.attn_ws.ww, blk.attn_ws.rt,
                                          true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                          false, blk.ffn_ws.rd, nullptr, nullptr,
                                          T, H, cfg_.norm_eps, stream);
            }

            const float* x_routed = blk.moe.has_shortcut ? sc.d_x_shortcut : sc.d_x_ffn;

            const bool fuse_gd = (T >= 1 && T <= 5 && (H & 127) == 0 && H <= 4096 &&
                                  (T == 1 || H <= 3072) &&
                                  !blk.moe.gate.lora && !blk.moe.down_proj.lora &&
                                  blk.moe.gate.is_soa && blk.moe.down_proj.is_soa &&
                                  blk.moe.gate.codec == Codec::ROQ_FP8M && blk.moe.down_proj.codec == Codec::ROQ_FP8M);
            if (fuse_gd) {
                launch_roq_gemv_dual_soa_fp8m(x_routed,
                                              blk.moe.gate.d_ptr, sc.d_router_logits, blk.moe.gate.rows, blk.moe.gate.hadamard_seed,
                                              blk.moe.down_proj.d_ptr, sc.d_moe_z, blk.moe.down_proj.rows, blk.moe.down_proj.hadamard_seed,
                                              T, H, stream);
                launch_m5_router_topk(sc.d_router_logits, blk.moe.d_router_biases,
                                      sc.d_topk_ids, sc.d_topk_w, T, cfg_.num_experts, cfg_.top_k,
                                      cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
            } else {
                run_linear(r, x_routed, blk.moe.gate, sc.d_router_logits, T);
                launch_m5_router_topk(sc.d_router_logits, blk.moe.d_router_biases,
                                      sc.d_topk_ids, sc.d_topk_w, T, cfg_.num_experts, cfg_.top_k,
                                      cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
                run_linear(r, x_routed, blk.moe.down_proj, sc.d_moe_z, T);
            }
            int midx = calib_active_ ? calib_moe_block_to_idx_[bi] : -1;
            run_moe_experts(r, blk.moe, sc.d_moe_z, sc.d_topk_ids, sc.d_topk_w, sc.d_moe_y, T, midx);
            if (fuse_m5_ar) {
                comm_.allreduce_sum_bf16_rmsnorm(r, sc.d_moe_y, blk.moe.d_expert_norm, sc.d_moe_ynorm,
                                                 T, L, cfg_.norm_eps, stream);
            } else {
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_moe_y, T * L, stream);
                launch_m5_latent_rmsnorm(sc.d_moe_y, blk.moe.d_expert_norm, sc.d_moe_ynorm,
                                         T, L, cfg_.norm_eps, stream);
            }
            run_linear(r, sc.d_moe_ynorm, blk.moe.up_proj, sc.d_f_out, T);
            if (distill_cap_ && r == 0 && (*distill_cap_->d_save_f)[bi]) {
                ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_f)[bi],
                                             sc.d_f_out + static_cast<size_t>(distill_cap_->p0) * H,
                                             static_cast<size_t>(distill_cap_->T_resp) * H * 4,
                                             hipMemcpyDeviceToDevice, stream));
            }

            last_upd_needs_ar = false;
            if (blk.moe.has_shared) {
                run_linear(r, sc.d_x_ffn, blk.moe.shared_w1, sc.d_shared_act, T, false, cfg_.clamp_scale);
                run_linear(r, sc.d_shared_act, blk.moe.shared_w2, sc.d_s_out, T);
                if (fuse_m5_ar) {
                    last_upd_needs_ar = true;
                    last_ar_sub = sc.d_s_out;
                    last_rep_extra = sc.d_f_out;
                } else {
                    if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_s_out, T * H, stream);
                    if (distill_cap_ && r == 0 && (*distill_cap_->d_save_s)[bi]) {
                        ROQ_HIP_CHECK(hipMemcpyAsync((*distill_cap_->d_save_s)[bi],
                                                     sc.d_s_out + static_cast<size_t>(distill_cap_->p0) * H,
                                                     static_cast<size_t>(distill_cap_->T_resp) * H * 4,
                                                     hipMemcpyDeviceToDevice, stream));
                    }
                    last_extra = sc.d_s_out;
                }
            }
            last_upd = sc.d_f_out;
            last_ws = &blk.ffn_ws;
        }

        // --- Fused Wide Write + Next Block Read (or Stage Handoff / Final Readout) ---
        if (bi + 1 < bi_end) {
            const auto& nxt = rs.blocks[bi + 1];
            bool nxt_sc = (nxt.spec.ffn == M5FfnKind::MOE && nxt.moe.has_shortcut);
            if (last_upd_needs_ar) {
                comm_.allreduce_sum_m5_wide_write_read(r, sc.d_streams, last_ar_sub, last_rep_extra,
                                                       last_ws->ww, last_ws->rt,
                                                       true, nxt.attn_ws.rd, nxt.d_attn_norm, sc.d_x_mixer,
                                                       nxt_sc, nxt.moe.shortcut_rd, nxt.moe.d_shortcut_norm, sc.d_x_shortcut,
                                                       T, H, cfg_.norm_eps, stream);
            } else {
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          true, nxt.attn_ws.rd, nxt.d_attn_norm, sc.d_x_mixer,
                                          nxt_sc, nxt.moe.shortcut_rd, nxt.moe.d_shortcut_norm, sc.d_x_shortcut,
                                          T, H, cfg_.norm_eps, stream);
            }
        } else if (!is_last) {
            // Final block on intermediate PP stage: update sc.d_streams in place for P2P handoff to stage r+1!
            launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                      last_ws->ww, last_ws->rt,
                                      false, last_ws->rd, nullptr, nullptr,
                                      false, last_ws->rd, nullptr, nullptr,
                                      T, H, cfg_.norm_eps, stream);
        } else {
            if (last_upd_needs_ar) {
                comm_.allreduce_sum_m5_wide_write_read(r, sc.d_streams, last_ar_sub, last_rep_extra,
                                                       last_ws->ww, last_ws->rt,
                                                       true, rs.final_rd, rs.d_final_norm, sc.d_h_final,
                                                       false, rs.final_rd, nullptr, nullptr,
                                                       T, H, cfg_.norm_eps, stream);
            } else {
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          true, rs.final_rd, rs.d_final_norm, sc.d_h_final,
                                          false, rs.final_rd, nullptr, nullptr,
                                          T, H, cfg_.norm_eps, stream);
            }
        }
    }

    // 4. LM Head + Argmax OR GPU Top-64+SumExp (only on last PP stage; graph-capture safe!)
    if (!is_last) return;
    if (lr > 0 && topk_mode && lr <= 8) {
        int row0 = T - lr;
        const float* h_ptr = sc.d_h_final + static_cast<size_t>(row0) * H;
        run_linear(r, h_ptr, rs.lm_head, sc.d_logits, lr);
        launch_roq_logits_topk_sumexp(sc.d_logits, lr, rs.vocab_count,
                                      topk_inv_temp, (d_pos_ptr != nullptr) ? sc.d_inv_temp : nullptr,
                                      sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                      sc.d_tk_blk_max, sc.d_tk_blk_sum,
                                      sc.d_tk_out_vals, sc.d_tk_out_idx,
                                      sc.d_tk_out_max, sc.d_tk_out_sum, stream);
    } else if (lr > 0 && argmax_only && lr <= 16) {
        int row0 = T - lr;
        const float* h_ptr = sc.d_h_final + static_cast<size_t>(row0) * H;
        if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec) && lr <= 8) {
            launch_roq_ft_lm_head_argmax(h_ptr, rs.lm_head.d_ptr, rs.lm_head.codec,
                                         rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                         lr, rs.vocab_count, H,
                                         sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else if (!rs.lm_head.lora && rs.lm_head.is_soa && lr <= 5 && H <= 8192) {
            launch_roq_lm_head_argmax_batched(h_ptr, rs.lm_head.d_ptr, rs.lm_head.codec,
                                              rs.lm_head.hadamard_seed, lr, rs.vocab_count, H,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else {
            run_linear(r, h_ptr, rs.lm_head, sc.d_logits, lr);
            launch_m5_argmax_val_idx(sc.d_logits, lr, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
        }
    }
}

void Mistral5Engine::forward_chunk_impl(const std::vector<int32_t>& tokens, Mistral5SequenceState& st,
                                        bool compute_logits, bool all_logits, bool argmax_only,
                                        std::vector<float>* out_logits, std::vector<int32_t>* out_argmax,
                                        bool commit_state, bool capture_gdp_snaps,
                                        float topk_inv_temp, std::vector<TopKDist>* out_topk,
                                        float top_p) {
    int T = static_cast<int>(tokens.size());
    if (T <= 0) return;
    if (T > max_prefill_chunk_) {
        throw std::runtime_error("Mistral5Engine::forward_chunk_impl T > max_prefill_chunk");
    }
    if (!st.ensure_capacity(st.cur_pos + T)) {
        throw std::runtime_error("Mistral5Engine: context length exceeded max_ctx=" + std::to_string(st.max_ctx));
    }

    int pos_start = st.cur_pos;
    if (calib_active_) calib_tokens_ += static_cast<uint64_t>(T);
    int H = cfg_.hidden_size;
    int lr = compute_logits ? (all_logits ? T : 1) : 0;
    const bool topk_mode = (out_topk != nullptr && lr > 0 && lr <= 8 && topk_inv_temp > 0.0f);
    const int gmode = topk_mode ? 1 : 0;

    const int n_ranks = active_ranks();
    const int head_r  = head_rank();
    int active_end = pos_start + T;
    int sparse_ix_cap = compute_sparse_ix_bucket(active_end, cfg_.ix_topk, st.kv_capacity);
    if (active_end > cfg_.ix_topk) {
        int need_len = std::max(active_end, sparse_ix_cap);
        int score_rows = std::min(T, (need_len <= 524288) ? 64 : 32);
        for (int r = 0; r < n_ranks; ++r) {
            ranks_[r].scratch.ensure_ix_scores(score_rows, need_len, r);
        }
    }

    float h_max_val[2][16]{};
    int32_t h_max_idx[2][16]{};
    float h_tk_vals[2][8][64]{};
    int32_t h_tk_idx[2][8][64]{};
    float h_tk_max[2][8]{};
    float h_tk_sum[2][8]{};

    // Fast static HIP Graph path for T=1 decode & T=2..5 MTP verify across FULL 0 -> 1,048,576 context
    // for BOTH greedy (gmode=0) AND stochastic temperature>0 (gmode=1) — works on TP=1/2 AND PP=2..8!
    bool graph_head_ok = (argmax_only || topk_mode) && (mm_vis_count_ == 0);
    bool use_dec_graph = !has_host_staged_layers_ &&
                         (T == 1 && compute_logits && graph_head_ok && commit_state && !capture_gdp_snaps);
    bool use_ver_graph = !has_host_staged_layers_ &&
                         (T >= 2 && T <= 5 && compute_logits && all_logits && graph_head_ok &&
                          commit_state && capture_gdp_snaps);

    if (use_dec_graph || use_ver_graph) {
        hipGraphExec_t* exec_arr = use_dec_graph ? decode_graph_exec_[gmode] : verify_graph_exec_[gmode][T];
        const float* cur_ix_ptr = (sparse_ix_cap > 0) ? ranks_[head_r].scratch.d_ix_scores : nullptr;
        bool need_capture = use_dec_graph
            ? (!decode_graph_exec_[gmode][0] || decode_graph_state_id_[gmode] != st.state_id ||
               decode_graph_kv_cap_[gmode] != st.kv_capacity || decode_graph_ix_cap_[gmode] != sparse_ix_cap ||
               decode_graph_ix_ptr_[gmode] != cur_ix_ptr)
            : (!verify_graph_exec_[gmode][T][0] || verify_graph_state_id_[gmode][T] != st.state_id ||
               verify_graph_kv_cap_[gmode][T] != st.kv_capacity || verify_graph_ix_cap_[gmode][T] != sparse_ix_cap ||
               verify_graph_ix_ptr_[gmode][T] != cur_ix_ptr);

        if (need_capture) {
            for (int r = 0; r < n_ranks; ++r) {
                if (exec_arr[r]) {
                    (void)hipSetDevice(r);
                    (void)hipGraphExecDestroy(exec_arr[r]);
                    exec_arr[r] = nullptr;
                }
            }
            for (int r = 0; r < n_ranks; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& rs = ranks_[r];
                hipGraph_t g = nullptr;
                ROQ_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeThreadLocal));
                record_target_body_on_rank(r, st, T, pos_start, true, all_logits, argmax_only,
                                           commit_state, capture_gdp_snaps, rs.scratch.d_pos, sparse_ix_cap,
                                           topk_mode, topk_inv_temp);
                ROQ_HIP_CHECK(hipStreamEndCapture(rs.stream, &g));
                ROQ_HIP_CHECK(hipGraphInstantiate(&exec_arr[r], g, nullptr, nullptr, 0));
                ROQ_HIP_CHECK(hipGraphDestroy(g));
            }
            if (use_dec_graph) {
                decode_graph_state_id_[gmode] = st.state_id;
                decode_graph_kv_cap_[gmode] = st.kv_capacity;
                decode_graph_ix_cap_[gmode] = sparse_ix_cap;
                decode_graph_ix_ptr_[gmode] = cur_ix_ptr;
            } else {
                verify_graph_state_id_[gmode][T] = st.state_id;
                verify_graph_kv_cap_[gmode][T] = st.kv_capacity;
                verify_graph_ix_cap_[gmode][T] = sparse_ix_cap;
                verify_graph_ix_ptr_[gmode][T] = cur_ix_ptr;
            }
        }

        if (pp_size_ > 1) {
            const size_t handoff_floats = static_cast<size_t>(T) * cfg_.num_residuals * H;
            int32_t pos_val = pos_start;
            for (int s = 0; s < pp_size_; ++s) {
                ROQ_HIP_CHECK(hipSetDevice(s));
                auto& rs = ranks_[s];
                auto& sc = rs.scratch;
                hipStream_t stream = rs.stream;
                if (s == 0) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                                                 hipMemcpyHostToDevice, stream));
                }
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                if (s == head_r && topk_mode) {
                    float it_val = topk_inv_temp;
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_inv_temp, &it_val, sizeof(float), hipMemcpyHostToDevice, stream));
                }
                ROQ_HIP_CHECK(hipGraphLaunch(exec_arr[s], stream));
                if (s + 1 < pp_size_) {
                    pp_comm_.send_async(s, s + 1, sc.d_streams, ranks_[s + 1].scratch.d_streams,
                                        handoff_floats, stream, ranks_[s + 1].stream);
                }
            }
            ROQ_HIP_CHECK(hipSetDevice(head_r));
            auto& hsc = ranks_[head_r].scratch;
            hipStream_t hstream = ranks_[head_r].stream;
            if (topk_mode) {
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_vals[0][0][0], hsc.d_tk_out_vals, static_cast<size_t>(lr) * 64 * sizeof(float), hipMemcpyDeviceToHost, hstream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_idx[0][0][0], hsc.d_tk_out_idx, static_cast<size_t>(lr) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, hstream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[0], hsc.d_tk_out_max, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, hstream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[0], hsc.d_tk_out_sum, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, hstream));
            } else {
                ROQ_HIP_CHECK(hipMemcpyAsync(h_max_val[0], hsc.d_argmax_val, lr * sizeof(float), hipMemcpyDeviceToHost, hstream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_max_idx[0], hsc.d_argmax_idx, lr * sizeof(int32_t), hipMemcpyDeviceToHost, hstream));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(hstream));
        } else {
            auto launch_rank = [&](int r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& rs = ranks_[r];
                auto& sc = rs.scratch;
                hipStream_t stream = rs.stream;
                int32_t pos_val = pos_start;
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                if (topk_mode) {
                    float it_val = topk_inv_temp;
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_inv_temp, &it_val, sizeof(float), hipMemcpyHostToDevice, stream));
                }
                ROQ_HIP_CHECK(hipGraphLaunch(exec_arr[r], stream));
                if (topk_mode) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_vals[r][0][0], sc.d_tk_out_vals, static_cast<size_t>(lr) * 64 * sizeof(float), hipMemcpyDeviceToHost, stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_idx[r][0][0], sc.d_tk_out_idx, static_cast<size_t>(lr) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[r], sc.d_tk_out_max, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[r], sc.d_tk_out_sum, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, stream));
                } else {
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_max_val[r], sc.d_argmax_val, lr * sizeof(float), hipMemcpyDeviceToHost, stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_max_idx[r], sc.d_argmax_idx, lr * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                }
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            };
            if (tp_size_ == 2) runner_.run_both(launch_rank);
            else launch_rank(0);
        }
    } else {
        if (out_logits && lr > 0 && !argmax_only && !topk_mode) {
            out_logits->resize(static_cast<size_t>(lr) * cfg_.vocab_size);
        }
        if (pp_size_ > 1) {
            const size_t handoff_floats = static_cast<size_t>(T) * cfg_.num_residuals * H;
            for (int s = 0; s < pp_size_; ++s) {
                ROQ_HIP_CHECK(hipSetDevice(s));
                auto& rs = ranks_[s];
                auto& sc = rs.scratch;
                hipStream_t stream = rs.stream;
                if (s == 0) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                                                 hipMemcpyHostToDevice, stream));
                }
                record_target_body_on_rank(s, st, T, pos_start, compute_logits, all_logits, argmax_only,
                                           commit_state, capture_gdp_snaps, nullptr, 0, topk_mode, topk_inv_temp);
                if (s + 1 < pp_size_) {
                    pp_comm_.send_async(s, s + 1, sc.d_streams, ranks_[s + 1].scratch.d_streams,
                                        handoff_floats, stream, ranks_[s + 1].stream);
                }
            }
            ROQ_HIP_CHECK(hipSetDevice(head_r));
            auto& hrs = ranks_[head_r];
            auto& hsc = hrs.scratch;
            hipStream_t hstream = hrs.stream;
            if (lr > 0) {
                int row0 = T - lr;
                const float* h_ptr = hsc.d_h_final + static_cast<size_t>(row0) * H;
                if (topk_mode) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_vals[0][0][0], hsc.d_tk_out_vals, static_cast<size_t>(lr) * 64 * sizeof(float), hipMemcpyDeviceToHost, hstream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_idx[0][0][0], hsc.d_tk_out_idx, static_cast<size_t>(lr) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, hstream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[0], hsc.d_tk_out_max, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, hstream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[0], hsc.d_tk_out_sum, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, hstream));
                } else if (argmax_only && lr <= 16) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_max_val[0], hsc.d_argmax_val, lr * sizeof(float), hipMemcpyDeviceToHost, hstream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(h_max_idx[0], hsc.d_argmax_idx, lr * sizeof(int32_t), hipMemcpyDeviceToHost, hstream));
                } else if (out_logits) {
                    for (int off = 0; off < lr; off += hsc.logits_rows_max) {
                        int sub = std::min(hsc.logits_rows_max, lr - off);
                        run_linear(head_r, h_ptr + static_cast<size_t>(off) * H, hrs.lm_head, hsc.d_logits, sub);
                        ROQ_HIP_CHECK(hipStreamSynchronize(hstream));
                        for (int row = 0; row < sub; ++row) {
                            float* dst = out_logits->data() + static_cast<size_t>(off + row) * cfg_.vocab_size;
                            ROQ_HIP_CHECK(hipMemcpy(dst, hsc.d_logits + static_cast<size_t>(row) * hrs.vocab_count,
                                                    static_cast<size_t>(hrs.vocab_count) * sizeof(float), hipMemcpyDeviceToHost));
                        }
                    }
                }
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(hstream));
        } else {
            auto run_rank = [&](int r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& rs = ranks_[r];
                auto& sc = rs.scratch;
                hipStream_t stream = rs.stream;

                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, stream));
                record_target_body_on_rank(r, st, T, pos_start, compute_logits, all_logits, argmax_only,
                                           commit_state, capture_gdp_snaps, nullptr, 0, topk_mode, topk_inv_temp);

                if (lr > 0) {
                    int row0 = T - lr;
                    const float* h_ptr = sc.d_h_final + static_cast<size_t>(row0) * H;
                    if (topk_mode) {
                        ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_vals[r][0][0], sc.d_tk_out_vals, static_cast<size_t>(lr) * 64 * sizeof(float), hipMemcpyDeviceToHost, stream));
                        ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_idx[r][0][0], sc.d_tk_out_idx, static_cast<size_t>(lr) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                        ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[r], sc.d_tk_out_max, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, stream));
                        ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[r], sc.d_tk_out_sum, static_cast<size_t>(lr) * sizeof(float), hipMemcpyDeviceToHost, stream));
                    } else if (argmax_only && lr <= 16) {
                        ROQ_HIP_CHECK(hipMemcpyAsync(h_max_val[r], sc.d_argmax_val, lr * sizeof(float), hipMemcpyDeviceToHost, stream));
                        ROQ_HIP_CHECK(hipMemcpyAsync(h_max_idx[r], sc.d_argmax_idx, lr * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                    } else if (out_logits) {
                        for (int off = 0; off < lr; off += sc.logits_rows_max) {
                            int sub = std::min(sc.logits_rows_max, lr - off);
                            run_linear(r, h_ptr + static_cast<size_t>(off) * H, rs.lm_head, sc.d_logits, sub);
                            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                            for (int row = 0; row < sub; ++row) {
                                float* dst = out_logits->data() + static_cast<size_t>(off + row) * cfg_.vocab_size + rs.vocab_start;
                                ROQ_HIP_CHECK(hipMemcpy(dst, sc.d_logits + static_cast<size_t>(row) * rs.vocab_count,
                                                        static_cast<size_t>(rs.vocab_count) * sizeof(float), hipMemcpyDeviceToHost));
                            }
                        }
                    }
                }
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            };
            if (tp_size_ == 2) runner_.run_both(run_rank);
            else run_rank(0);
        }
    }

    if (commit_state) {
        st.cur_pos += T;
        for (int r = 0; r < n_ranks; ++r) {
            for (auto& kv : st.ranks[r].dsa_kv) kv.cur_tokens = st.cur_pos;
        }
    }

    if (topk_mode && out_topk) {
        out_topk->resize(lr);
        int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
        float temp = 1.0f / topk_inv_temp;
        for (int i = 0; i < lr; ++i) {
            float smax[2] = {h_tk_max[0][i], (tp_size_ == 2) ? h_tk_max[1][i] : -1e30f};
            float ssum[2] = {h_tk_sum[0][i], (tp_size_ == 2) ? h_tk_sum[1][i] : 0.0f};
            float svals[2][64];
            int32_t sidx[2][64];
            std::memcpy(svals[0], h_tk_vals[0][i], 64 * sizeof(float));
            std::memcpy(sidx[0], h_tk_idx[0][i], 64 * sizeof(int32_t));
            if (tp_size_ == 2) {
                std::memcpy(svals[1], h_tk_vals[1][i], 64 * sizeof(float));
                std::memcpy(sidx[1], h_tk_idx[1][i], 64 * sizeof(int32_t));
            }
            build_topk_dist_from_shards(tp_size_, vstarts, smax, ssum, svals, sidx,
                                        temp, top_p, (*out_topk)[i]);
        }
    } else if (argmax_only && out_argmax && lr > 0) {
        out_argmax->resize(lr);
        for (int i = 0; i < lr; ++i) {
            float bv = h_max_val[0][i];
            int32_t bi = ranks_[0].vocab_start + h_max_idx[0][i];
            if (tp_size_ == 2) {
                float v1 = h_max_val[1][i];
                int32_t i1 = ranks_[1].vocab_start + h_max_idx[1][i];
                if (v1 > bv) { bv = v1; bi = i1; }
            }
            (*out_argmax)[i] = bi;
        }
    }
}

int32_t Mistral5Engine::run_mtp_step(const std::vector<int32_t>& tokens, Mistral5SequenceState& st,
                                     const float* d_h_in_r0, const float* d_h_in_r1,
                                     bool use_mtp_h_out_as_in,
                                     float topk_inv_temp, float top_p,
                                     TopKDist* out_dist) {
    if (!has_mtp_) return cfg_.eos_token_id;
    int T = static_cast<int>(tokens.size());
    int H = cfg_.hidden_size;
    int local_q = cfg_.n_heads / tp_size_;
    int I_local = cfg_.expert_hidden_dim / tp_size_;
    int L = cfg_.expert_latent_dim;
    const int head_r = head_rank();
    const int mr_begin = (pp_size_ > 1) ? head_r : 0;
    const int mr_end   = (pp_size_ > 1) ? (head_r + 1) : tp_size_;
    int pos_start = st.ranks[head_r].mtp_pos;
    if (!st.ensure_capacity(pos_start + T)) return cfg_.eos_token_id;

    const bool topk_mode = (out_dist != nullptr && topk_inv_temp > 0.0f);
    const int gmode = topk_mode ? 1 : 0;

    int active_end = pos_start + T;
    int sparse_ix_cap = compute_sparse_ix_bucket(active_end, cfg_.ix_topk, st.kv_capacity);
    if (active_end > cfg_.ix_topk) {
        int need_len = std::max(active_end, sparse_ix_cap);
        int score_rows = std::min(T, (need_len <= 524288) ? 64 : 32);
        for (int r = mr_begin; r < mr_end; ++r) ranks_[r].scratch.ensure_ix_scores(score_rows, need_len, r);
    }

    float h_max_val[2] = {-1e30f, -1e30f};
    int32_t h_max_idx[2] = {0, 0};
    float h_tk_vals[2][64]{};
    int32_t h_tk_idx[2][64]{};
    float h_tk_max[2] = {-1e30f, -1e30f};
    float h_tk_sum[2] = {0.0f, 0.0f};

    auto record_mtp_body = [&](int r, const int32_t* d_pos_ptr) {
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        auto& mtp = rs.mtp;
        auto& m_kv = st.ranks[r].mtp_dsa_kv;
        hipStream_t stream = rs.stream;

        const float* d_h_in = use_mtp_h_out_as_in ? sc.d_mtp_h_out : ((pp_size_ > 1 || r == 0) ? d_h_in_r0 : d_h_in_r1);

        // 1. MTP prep: concat(RMSNorm(embed(tok), norm_e), RMSNorm(h, norm_h)) -> mtp_linear -> d_mtp_res
        launch_m5_mtp_prep(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.codebooks,
                           d_h_in, mtp.d_norm_e, mtp.d_norm_h, sc.d_mtp_cat, T, H, cfg_.norm_eps, stream);
        run_linear(r, sc.d_mtp_cat, mtp.linear, sc.d_mtp_res, T);

        // 2. Pre-norm -> DSA
        bool has_sc = mtp.moe.has_shortcut;
        launch_m5_dual_rmsnorm(sc.d_mtp_res, mtp.d_attn_norm, sc.d_x_mixer,
                               has_sc, mtp.moe.d_shortcut_norm, sc.d_x_shortcut,
                               T, H, cfg_.norm_eps, stream);

        int qkv_stride = local_q * 256 + 512 + cfg_.ix_dim;
        bool sparse_active = (d_pos_ptr != nullptr) ? (sparse_ix_cap > 0) : (pos_start + T > cfg_.ix_topk);
        run_linear(r, sc.d_x_mixer, mtp.dsa.qkv_fused, sc.d_dsa_qkv, T);
        launch_m5_dsa_kv_write(sc.d_dsa_qkv, m_kv, mtp.dsa.d_k_norm_w, mtp.dsa.d_k_norm_b,
                               T, pos_start, local_q, qkv_stride, cfg_.ix_norm_eps, stream, d_pos_ptr);
        if (sparse_active) {
            launch_m5_layernorm(sc.d_x_mixer, mtp.dsa.d_q_input_norm_w, mtp.dsa.d_q_input_norm_b,
                                sc.d_ix_qn, T, H, cfg_.ix_norm_eps, stream);
            run_linear(r, sc.d_ix_qn, mtp.dsa.ix_wq_b, sc.d_ix_q, T);
            run_linear(r, sc.d_x_mixer, mtp.dsa.ix_weights_proj, sc.d_ix_w, T);
            int s_stride = sc.ix_scores_stride;
            if (d_pos_ptr != nullptr) {
                launch_m5_dsa_indexer_topk(sc.d_ix_q, sc.d_ix_w,
                                           m_kv.d_ix_k_bf16, sc.d_ix_scores, sc.d_topk_idx,
                                           T, pos_start, cfg_.ix_heads, cfg_.ix_topk, s_stride, stream,
                                           d_pos_ptr, sparse_ix_cap);
            } else {
                const int row_batch = std::min(T, std::max(1, std::min(sc.ix_scores_rows, 64)));
                for (int rb = 0; rb < T; rb += row_batch) {
                    int sub_r = std::min(row_batch, T - rb);
                    launch_m5_dsa_indexer_topk(
                        sc.d_ix_q + static_cast<size_t>(rb) * cfg_.ix_heads * cfg_.ix_dim,
                        sc.d_ix_w + static_cast<size_t>(rb) * cfg_.ix_heads,
                        m_kv.d_ix_k_bf16,
                        sc.d_ix_scores,
                        sc.d_topk_idx + static_cast<size_t>(rb) * cfg_.ix_topk,
                        sub_r, pos_start + rb, cfg_.ix_heads, cfg_.ix_topk, s_stride, stream);
                }
            }
        }
        launch_m5_dsa_mqa_attention(sc.d_dsa_qkv, m_kv, sc.d_topk_idx, sc.d_dsa_y, sc.d_dsa_partial,
                                    T, pos_start, local_q, qkv_stride, cfg_.ix_topk, sparse_active, 32, stream, d_pos_ptr);
        run_linear(r, sc.d_dsa_y, mtp.dsa.wo, sc.d_m_out, T);

        // 3. Fused BF16-Push P2P AllReduce + Residual add + FFN norm
        if (tp_size_ == 2 && T <= 5 && H <= 8192) {
            comm_.allreduce_sum_bf16_add_rmsnorm(r, sc.d_mtp_res, sc.d_m_out, nullptr,
                                                mtp.d_ffn_norm, sc.d_x_ffn, T, H, cfg_.norm_eps, stream);
        } else {
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, T * H, stream);
            launch_m5_add_rmsnorm(sc.d_mtp_res, sc.d_m_out, nullptr, mtp.d_ffn_norm, sc.d_x_ffn, T, H, cfg_.norm_eps, stream);
        }

        // 4. MTP MoE
        const float* x_routed = has_sc ? sc.d_x_shortcut : sc.d_x_ffn;
        const bool fuse_mtp_gd = (T >= 1 && T <= 5 && (H & 127) == 0 && H <= 4096 &&
                                  (T == 1 || H <= 3072) &&
                                  !mtp.moe.gate.lora && !mtp.moe.down_proj.lora &&
                                  mtp.moe.gate.is_soa && mtp.moe.down_proj.is_soa &&
                                  mtp.moe.gate.codec == Codec::ROQ_FP8M && mtp.moe.down_proj.codec == Codec::ROQ_FP8M);
        if (fuse_mtp_gd) {
            launch_roq_gemv_dual_soa_fp8m(x_routed,
                                          mtp.moe.gate.d_ptr, sc.d_router_logits, mtp.moe.gate.rows, mtp.moe.gate.hadamard_seed,
                                          mtp.moe.down_proj.d_ptr, sc.d_moe_z, mtp.moe.down_proj.rows, mtp.moe.down_proj.hadamard_seed,
                                          T, H, stream);
            launch_m5_router_topk(sc.d_router_logits, mtp.moe.d_router_biases,
                                  sc.d_topk_ids, sc.d_topk_w, T, cfg_.num_experts, cfg_.top_k,
                                  cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
        } else {
            run_linear(r, x_routed, mtp.moe.gate, sc.d_router_logits, T);
            launch_m5_router_topk(sc.d_router_logits, mtp.moe.d_router_biases,
                                  sc.d_topk_ids, sc.d_topk_w, T, cfg_.num_experts, cfg_.top_k,
                                  cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
            run_linear(r, x_routed, mtp.moe.down_proj, sc.d_moe_z, T);
        }
        const float* z_in = sc.d_moe_z;
        if (mtp.moe.experts_w1.hadamard_seed != 0 && mtp.moe.experts_w1.codec != Codec::ROQ_MXFP4) {
            launch_fwht128_rademacher(sc.d_moe_z, sc.d_x_rot, T, L, mtp.moe.experts_w1.hadamard_seed, false, stream);
            z_in = sc.d_x_rot;
        }
        launch_m5_latent_moe_experts(z_in, sc.d_topk_ids, sc.d_topk_w,
                                     mtp.moe.experts_w1.d_ptr, mtp.moe.experts_w2.d_ptr,
                                     mtp.moe.experts_w1.codec, mtp.moe.experts_w2.codec,
                                     mtp.moe.experts_w2.hadamard_seed,
                                     sc.d_moe_y, sc.d_moe_act,
                                     T, L, I_local, cfg_.num_experts, cfg_.top_k,
                                     cfg_.clamp_scale, rs.codebooks, stream,
                                     mtp.moe.w2_fast_qt_t158, mtp.moe.w2_all_qt10,
                                     mtp.moe.w1_all_qt10, mtp.moe.w1_all_mxfp4, mtp.moe.w1_fast_qt,
                                     mtp.moe.w2_all_mxfp4);
        if (tp_size_ == 2 && T <= 5 && L <= 8192) {
            comm_.allreduce_sum_bf16_rmsnorm(r, sc.d_moe_y, mtp.moe.d_expert_norm, sc.d_moe_ynorm,
                                             T, L, cfg_.norm_eps, stream);
        } else {
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_moe_y, T * L, stream);
            launch_m5_latent_rmsnorm(sc.d_moe_y, mtp.moe.d_expert_norm, sc.d_moe_ynorm, T, L, cfg_.norm_eps, stream);
        }
        run_linear(r, sc.d_moe_ynorm, mtp.moe.up_proj, sc.d_f_out, T);

        bool fused_mtp_final = false;
        const float* extra = nullptr;
        if (mtp.moe.has_shared) {
            run_linear(r, sc.d_x_ffn, mtp.moe.shared_w1, sc.d_shared_act, T, false, cfg_.clamp_scale);
            run_linear(r, sc.d_shared_act, mtp.moe.shared_w2, sc.d_s_out, T);
            if (tp_size_ == 2 && T <= 5 && H <= 8192) {
                comm_.allreduce_sum_bf16_add_rmsnorm(r, sc.d_mtp_res, sc.d_s_out, sc.d_f_out,
                                                    mtp.d_final_norm, sc.d_mtp_h_out, T, H, cfg_.norm_eps, stream);
                fused_mtp_final = true;
            } else {
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_s_out, T * H, stream);
                extra = sc.d_s_out;
            }
        }

        // 5. Residual add + mtp_norm -> d_mtp_h_out
        if (!fused_mtp_final) {
            launch_m5_add_rmsnorm(sc.d_mtp_res, sc.d_f_out, extra, mtp.d_final_norm, sc.d_mtp_h_out, T, H, cfg_.norm_eps, stream);
        }

        // 6. Last-row LM head + argmax OR GPU Top-64+SumExp (100% full-vocab exact MTP draft!)
        const float* h_last = sc.d_mtp_h_out + static_cast<size_t>(T - 1) * H;
        if (topk_mode) {
            run_linear(r, h_last, rs.lm_head, sc.d_logits, 1);
            launch_roq_logits_topk_sumexp(sc.d_logits, 1, rs.vocab_count,
                                          topk_inv_temp, (d_pos_ptr != nullptr) ? sc.d_inv_temp : nullptr,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          sc.d_tk_blk_max, sc.d_tk_blk_sum,
                                          sc.d_tk_out_vals, sc.d_tk_out_idx,
                                          sc.d_tk_out_max, sc.d_tk_out_sum, stream);
        } else if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec)) {
            launch_roq_ft_lm_head_argmax(h_last, rs.lm_head.d_ptr, rs.lm_head.codec,
                                         rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                         1, rs.vocab_count, H,
                                         sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else if (!rs.lm_head.lora && rs.lm_head.is_soa && H <= 8192) {
            launch_roq_lm_head_argmax_batched(h_last, rs.lm_head.d_ptr, rs.lm_head.codec,
                                              rs.lm_head.hadamard_seed, 1, rs.vocab_count, H,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else {
            run_linear(r, h_last, rs.lm_head, sc.d_logits, 1);
            launch_m5_argmax_val_idx(sc.d_logits, 1, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
        }
        if (T > 1) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_h_out, h_last, static_cast<size_t>(H) * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream));
        }
    };

    bool can_graph = (T >= 1 && T <= 3 &&
                      (use_mtp_h_out_as_in || d_h_in_r0 == ranks_[head_r].scratch.d_h_final));
    if (can_graph) {
        int slot = (use_mtp_h_out_as_in ? 4 : 0) + T;
        const float* cur_ix_ptr = (sparse_ix_cap > 0) ? ranks_[head_r].scratch.d_ix_scores : nullptr;
        bool need_cap = (!mtp_graph_exec_[gmode][slot][head_r] ||
                         mtp_graph_state_id_[gmode][slot] != st.state_id ||
                         mtp_graph_kv_cap_[gmode][slot] != st.kv_capacity ||
                         mtp_graph_ix_cap_[gmode][slot] != sparse_ix_cap ||
                         mtp_graph_ix_ptr_[gmode][slot] != cur_ix_ptr);
        if (need_cap) {
            for (int r = mr_begin; r < mr_end; ++r) {
                if (mtp_graph_exec_[gmode][slot][r]) {
                    (void)hipSetDevice(r);
                    (void)hipGraphExecDestroy(mtp_graph_exec_[gmode][slot][r]);
                    mtp_graph_exec_[gmode][slot][r] = nullptr;
                }
            }
            bool cap_ok = true;
            for (int r = mr_begin; r < mr_end; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& rs = ranks_[r];
                hipGraph_t g = nullptr;
                ROQ_HIP_CHECK(hipStreamBeginCapture(rs.stream, hipStreamCaptureModeThreadLocal));
                record_mtp_body(r, rs.scratch.d_pos);
                ROQ_HIP_CHECK(hipStreamEndCapture(rs.stream, &g));
                hipError_t ie = hipGraphInstantiate(&mtp_graph_exec_[gmode][slot][r], g, nullptr, nullptr, 0);
                ROQ_HIP_CHECK(hipGraphDestroy(g));
                if (ie != hipSuccess) {
                    (void)hipGetLastError();
                    cap_ok = false;
                    break;
                }
            }
            if (!cap_ok) {
                for (int r = mr_begin; r < mr_end; ++r) {
                    if (mtp_graph_exec_[gmode][slot][r]) {
                        (void)hipSetDevice(r);
                        (void)hipGraphExecDestroy(mtp_graph_exec_[gmode][slot][r]);
                        mtp_graph_exec_[gmode][slot][r] = nullptr;
                    }
                }
                can_graph = false;
            } else {
                mtp_graph_state_id_[gmode][slot] = st.state_id;
                mtp_graph_kv_cap_[gmode][slot] = st.kv_capacity;
                mtp_graph_ix_cap_[gmode][slot] = sparse_ix_cap;
                mtp_graph_ix_ptr_[gmode][slot] = cur_ix_ptr;
            }
        }
    }
    if (can_graph) {
        int slot = (use_mtp_h_out_as_in ? 4 : 0) + T;
        auto launch_rank = [&](int r) {
            const int hslot = (pp_size_ > 1) ? 0 : r;
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            auto& sc = rs.scratch;
            hipStream_t stream = rs.stream;
            int32_t pos_val = pos_start;
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos_val, sizeof(int32_t), hipMemcpyHostToDevice, stream));
            if (topk_mode) {
                float it_val = topk_inv_temp;
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_inv_temp, &it_val, sizeof(float), hipMemcpyHostToDevice, stream));
            }
            ROQ_HIP_CHECK(hipGraphLaunch(mtp_graph_exec_[gmode][slot][r], stream));
            if (topk_mode) {
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_vals[hslot], sc.d_tk_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_idx[hslot], sc.d_tk_out_idx, 64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_max[hslot], sc.d_tk_out_max, sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_sum[hslot], sc.d_tk_out_sum, sizeof(float), hipMemcpyDeviceToHost, stream));
            } else {
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_val[hslot], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_idx[hslot], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        };
        if (tp_size_ == 2) runner_.run_both(launch_rank);
        else launch_rank(head_r);
    } else {
        auto run_rank = [&](int r) {
            const int hslot = (pp_size_ > 1) ? 0 : r;
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            auto& sc = rs.scratch;
            hipStream_t stream = rs.stream;
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(T) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream));
            record_mtp_body(r, nullptr);
            if (topk_mode) {
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_vals[hslot], sc.d_tk_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_idx[hslot], sc.d_tk_out_idx, 64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_max[hslot], sc.d_tk_out_max, sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_tk_sum[hslot], sc.d_tk_out_sum, sizeof(float), hipMemcpyDeviceToHost, stream));
            } else {
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_val[hslot], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_idx[hslot], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        };
        if (tp_size_ == 2) runner_.run_both(run_rank);
        else run_rank(head_r);
    }

    for (int r = mr_begin; r < mr_end; ++r) {
        st.ranks[r].mtp_pos += T;
        st.ranks[r].mtp_dsa_kv.cur_tokens = st.ranks[r].mtp_pos;
    }

    if (topk_mode && out_dist) {
        int vstarts[2] = {ranks_[head_r].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
        build_topk_dist_from_shards(tp_size_, vstarts, h_tk_max, h_tk_sum, h_tk_vals, h_tk_idx,
                                    1.0f / topk_inv_temp, top_p, *out_dist);
        return out_dist->ids[0];
    }

    int32_t tok = ranks_[head_r].vocab_start + h_max_idx[0];
    if (tp_size_ == 2 && h_max_val[1] > h_max_val[0]) {
        tok = ranks_[1].vocab_start + h_max_idx[1];
    }
    return tok;
}

// ============================================================================
// Public IModelEngine Methods
// ============================================================================
void Mistral5Engine::forward(const std::vector<int32_t>& tokens, ISequenceState& state_base,
                             std::vector<float>& out_logits, bool return_all_logits) {
    auto& st = dynamic_cast<Mistral5SequenceState&>(state_base);
    int total = static_cast<int>(tokens.size());
    if (total == 0) return;

    if (return_all_logits) {
        out_logits.clear();
        out_logits.reserve(static_cast<size_t>(total) * cfg_.vocab_size);
        for (int off = 0; off < total; off += max_prefill_chunk_) {
            if (is_cancelled()) { out_logits.clear(); return; }
            int sub = std::min(max_prefill_chunk_, total - off);
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + sub);
            std::vector<float> sub_logits;
            forward_chunk_impl(chunk, st, true, true, false, &sub_logits, nullptr, true);
            out_logits.insert(out_logits.end(), sub_logits.begin(), sub_logits.end());
        }
    } else {
        for (int off = 0; off < total; off += max_prefill_chunk_) {
            if (is_cancelled()) { out_logits.clear(); return; }
            int sub = std::min(max_prefill_chunk_, total - off);
            bool is_last = (off + sub == total);
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + sub);
            forward_chunk_impl(chunk, st, is_last, false, false, is_last ? &out_logits : nullptr, nullptr, true);
        }
    }
}

int32_t Mistral5Engine::decode_step_greedy(int32_t token_id, ISequenceState& state_base) {
    auto& st = dynamic_cast<Mistral5SequenceState&>(state_base);
    std::vector<int32_t> tok = {token_id};
    std::vector<int32_t> argmax_out;
    forward_chunk_impl(tok, st, true, false, true, nullptr, &argmax_out, true);
    return argmax_out.empty() ? cfg_.eos_token_id : argmax_out[0];
}

void Mistral5Engine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                         std::vector<ISequenceState*>& states,
                                         std::vector<int32_t>& out_next_tokens) {
    int B = static_cast<int>(tokens.size());
    out_next_tokens.resize(B);
    if (B == 0) return;
    if (B == 1) {
        out_next_tokens[0] = decode_step_greedy(tokens[0], *states[0]);
        return;
    }
    if (B > M5ScratchGPU::kMaxBatch || B > max_prefill_chunk_) {
        for (int i = 0; i < B; ++i) out_next_tokens[i] = decode_step_greedy(tokens[i], *states[i]);
        return;
    }

    // Ensure KV capacity for all B sequences & gather host pointer tables
    std::vector<Mistral5SequenceState*> m5s(B);
    std::vector<int32_t> h_pos(B);
    int max_pos_end = 0;
    for (int b = 0; b < B; ++b) {
        m5s[b] = dynamic_cast<Mistral5SequenceState*>(states[b]);
        if (!m5s[b]->ensure_capacity(m5s[b]->cur_pos + 1)) {
            throw std::runtime_error("Mistral5Engine::decode_batch_greedy: max_ctx exceeded");
        }
        h_pos[b] = m5s[b]->cur_pos;
        max_pos_end = std::max(max_pos_end, h_pos[b] + 1);
    }

    int H = cfg_.hidden_size;
    int local_h = cfg_.gdp_heads / tp_size_;
    int local_q = cfg_.n_heads / tp_size_;
    int L = cfg_.expert_latent_dim;
    int n_gdp = cfg_.num_gdp_layers;
    int n_dsa = cfg_.num_dsa_layers;
    KVCodec kvc = m5s[0]->kv_codec;

    const int n_ranks = active_ranks();
    const int head_r  = head_rank();
    if (max_pos_end > cfg_.ix_topk) {
        for (int r = 0; r < n_ranks; ++r) ranks_[r].scratch.ensure_ix_scores(B, max_pos_end, r);
    }

    // Build flat [n_gdp * B] and [n_dsa * B] pointer tables per rank/stage
    std::vector<float*> h_gdp_S[kMaxStages], h_gdp_conv[kMaxStages];
    std::vector<uint8_t*> h_kv_data[kMaxStages];
    std::vector<__half*> h_kv_sc[kMaxStages];
    std::vector<uint16_t*> h_ix_k[kMaxStages];
    for (int r = 0; r < n_ranks; ++r) {
        h_gdp_S[r].resize(static_cast<size_t>(n_gdp) * B);
        h_gdp_conv[r].resize(static_cast<size_t>(n_gdp) * B);
        h_kv_data[r].resize(static_cast<size_t>(n_dsa) * B);
        h_kv_sc[r].resize(static_cast<size_t>(n_dsa) * B);
        h_ix_k[r].resize(static_cast<size_t>(n_dsa) * B);
        for (int g = 0; g < n_gdp; ++g) {
            for (int b = 0; b < B; ++b) {
                h_gdp_S[r][static_cast<size_t>(g) * B + b] = m5s[b]->ranks[r].d_gdp_S[g];
                h_gdp_conv[r][static_cast<size_t>(g) * B + b] = m5s[b]->ranks[r].d_gdp_conv[g];
            }
        }
        for (int d = 0; d < n_dsa; ++d) {
            for (int b = 0; b < B; ++b) {
                h_kv_data[r][static_cast<size_t>(d) * B + b] = m5s[b]->ranks[r].dsa_kv[d].d_kv_data;
                h_kv_sc[r][static_cast<size_t>(d) * B + b] = m5s[b]->ranks[r].dsa_kv[d].d_kv_scales;
                h_ix_k[r][static_cast<size_t>(d) * B + b] = m5s[b]->ranks[r].dsa_kv[d].d_ix_k_bf16;
            }
        }
    }

    float h_max_val[2][M5ScratchGPU::kMaxBatch]{};
    int32_t h_max_idx[2][M5ScratchGPU::kMaxBatch]{};

    auto run_rank = [&](int r) {
        const bool is_first = (pp_size_ == 1 || r == 0);
        const bool is_last  = (pp_size_ == 1 || r == pp_size_ - 1);
        const size_t bi_start = (pp_size_ > 1) ? static_cast<size_t>(stage_block_start_[r]) : 0;
        const size_t bi_end   = (pp_size_ > 1) ? static_cast<size_t>(stage_block_end_[r])   : ranks_[r].blocks.size();
        const int hslot = (pp_size_ > 1) ? 0 : r;

        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        hipStream_t stream = rs.stream;

        // Upload tokens (first stage), positions, and layer state pointers ONCE!
        if (is_first) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), static_cast<size_t>(B) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream));
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_pos, h_pos.data(), static_cast<size_t>(B) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_gdp_S, h_gdp_S[r].data(), h_gdp_S[r].size() * sizeof(float*),
                                     hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_gdp_conv, h_gdp_conv[r].data(), h_gdp_conv[r].size() * sizeof(float*),
                                     hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_kv_data, h_kv_data[r].data(), h_kv_data[r].size() * sizeof(uint8_t*),
                                     hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_kv_scales, h_kv_sc[r].data(), h_kv_sc[r].size() * sizeof(__half*),
                                     hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_ix_k, h_ix_k[r].data(), h_ix_k[r].size() * sizeof(uint16_t*),
                                     hipMemcpyHostToDevice, stream));

        // 1. Embed -> 3 wide residual streams [B, 3, H]
        if (is_first) {
            launch_m5_embed_wide(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.codebooks,
                                 sc.d_streams, B, H, cfg_.num_residuals, stream);
        }

        // 2. Initial read + RMSNorm for stage's first block
        if (bi_start < bi_end) {
            const auto& b0 = rs.blocks[bi_start];
            bool b0_sc = (b0.spec.ffn == M5FfnKind::MOE && b0.moe.has_shortcut);
            launch_m5_wide_read_norm(sc.d_streams,
                                     b0.attn_ws.rd, b0.d_attn_norm, sc.d_x_mixer,
                                     b0_sc, b0.moe.shortcut_rd, b0.moe.d_shortcut_norm, sc.d_x_shortcut,
                                     B, H, cfg_.norm_eps, stream);
        }

        // 3. Hybrid Decoder Blocks owned by this stage/rank
        for (size_t bi = bi_start; bi < bi_end; ++bi) {
            const auto& blk = rs.blocks[bi];
            if (blk.spec.mixer == M5MixerKind::GDP) {
                if (blk.gdp.db_fused.d_ptr == nullptr) {
                    run_linear(r, sc.d_x_mixer, blk.gdp.qkvg_fused, sc.d_gdp_qkvg, B);
                } else {
                    const int qkvg_cols = local_h * 768;
                    const int db_cols   = local_h * 4;
                    const int tot_cols  = local_h * 772;
                    if (is_ft_codec(blk.gdp.qkvg_fused.codec)) {
                        launch_roq_ft_linear(sc.d_x_mixer, blk.gdp.qkvg_fused.d_ptr, sc.d_gdp_qkvg,
                                             B, qkvg_cols, H, blk.gdp.qkvg_fused.codec, stream,
                                             false, blk.gdp.qkvg_fused.hadamard_seed,
                                             blk.gdp.qkvg_fused.out_fwht_seed, false, 0.0f, tot_cols);
                        if (blk.gdp.qkvg_fused.lora) {
                            launch_lora_add(sc.d_x_mixer, *blk.gdp.qkvg_fused.lora, sc.d_gdp_qkvg, B, tot_cols, 0, stream);
                        }
                    } else {
                        run_linear(r, sc.d_x_mixer, blk.gdp.qkvg_fused, sc.d_gdp_qkvg, B);
                    }
                    if (B == 1) {
                        run_linear(r, sc.d_x_mixer, blk.gdp.db_fused, sc.d_gdp_qkvg + qkvg_cols, 1);
                    } else {
                        run_linear(r, sc.d_x_mixer, blk.gdp.db_fused, sc.d_gdp_y, B);
                        ROQ_HIP_CHECK(hipMemcpy2DAsync(sc.d_gdp_qkvg + qkvg_cols, static_cast<size_t>(tot_cols) * sizeof(float),
                                                       sc.d_gdp_y, static_cast<size_t>(db_cols) * sizeof(float),
                                                       static_cast<size_t>(db_cols) * sizeof(float), B,
                                                       hipMemcpyDeviceToDevice, stream));
                    }
                }
                int g_off = blk.spec.gdp_idx * B;
                launch_m5_gdp_forward_batch(sc.d_gdp_qkvg,
                                            blk.gdp.d_conv_q, blk.gdp.d_conv_k, blk.gdp.d_conv_v,
                                            blk.gdp.d_A_log, blk.gdp.d_dt_bias, blk.gdp.d_o_norm,
                                            sc.d_batch_gdp_S + g_off, sc.d_batch_gdp_conv + g_off,
                                            sc.d_gdp_y, B, local_h, cfg_.norm_eps, cfg_.gdp_decay_lb, stream);
                run_linear(r, sc.d_gdp_y, blk.gdp.wo, sc.d_m_out, B);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, B * H, stream);
            } else {
                int dsa_idx = blk.spec.dsa_idx;
                int d_off = dsa_idx * B;
                int qkv_stride = local_q * 256 + 512 + (blk.dsa.has_indexer ? cfg_.ix_dim : 0);
                bool sparse_active = blk.dsa.has_indexer && (max_pos_end > cfg_.ix_topk);
                run_linear(r, sc.d_x_mixer, blk.dsa.qkv_fused, sc.d_dsa_qkv, B);
                launch_m5_dsa_kv_write_batch(sc.d_dsa_qkv,
                                             sc.d_batch_kv_data + d_off, sc.d_batch_kv_scales + d_off,
                                             sc.d_batch_ix_k + d_off, sc.d_batch_pos,
                                             kvc, blk.dsa.has_indexer,
                                             blk.dsa.d_k_norm_w, blk.dsa.d_k_norm_b,
                                             B, local_q, qkv_stride, cfg_.ix_norm_eps, stream);
                if (sparse_active) {
                    launch_m5_layernorm(sc.d_x_mixer, blk.dsa.d_q_input_norm_w, blk.dsa.d_q_input_norm_b,
                                        sc.d_ix_qn, B, H, cfg_.ix_norm_eps, stream);
                    run_linear(r, sc.d_ix_qn, blk.dsa.ix_wq_b, sc.d_ix_q, B);
                    run_linear(r, sc.d_x_mixer, blk.dsa.ix_weights_proj, sc.d_ix_w, B);
                    launch_m5_dsa_indexer_topk_batch(sc.d_ix_q, sc.d_ix_w,
                                                     sc.d_batch_ix_k + d_off, sc.d_batch_pos,
                                                     sc.d_ix_scores, sc.d_topk_idx,
                                                     B, max_pos_end, cfg_.ix_heads, cfg_.ix_topk,
                                                     sc.ix_scores_stride, stream);
                }
                launch_m5_dsa_mqa_attention_batch(sc.d_dsa_qkv,
                                                  sc.d_batch_kv_data + d_off, sc.d_batch_kv_scales + d_off,
                                                  sc.d_batch_pos, kvc, sc.d_topk_idx, sc.d_dsa_y,
                                                  B, local_q, qkv_stride, cfg_.ix_topk, sparse_active, stream);
                run_linear(r, sc.d_dsa_y, blk.dsa.wo, sc.d_m_out, B);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, B * H, stream);
            }

            const float* last_upd = sc.d_m_out;
            const float* last_extra = nullptr;
            const WideScales* last_ws = &blk.attn_ws;

            if (blk.spec.ffn == M5FfnKind::DENSE) {
                launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                          blk.attn_ws.ww, blk.attn_ws.rt,
                                          true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                          false, blk.ffn_ws.rd, nullptr, nullptr,
                                          B, H, cfg_.norm_eps, stream);
                run_linear(r, sc.d_x_ffn, blk.dense.w1, sc.d_dense_act, B, false, cfg_.clamp_scale);
                run_linear(r, sc.d_dense_act, blk.dense.w2, sc.d_f_out, B);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_f_out, B * H, stream);
                last_upd = sc.d_f_out;
                last_ws = &blk.ffn_ws;
            } else if (blk.spec.ffn == M5FfnKind::MOE) {
                launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                          blk.attn_ws.ww, blk.attn_ws.rt,
                                          true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                          false, blk.ffn_ws.rd, nullptr, nullptr,
                                          B, H, cfg_.norm_eps, stream);
                const float* x_routed = blk.moe.has_shortcut ? sc.d_x_shortcut : sc.d_x_ffn;
                run_linear(r, x_routed, blk.moe.gate, sc.d_router_logits, B);
                launch_m5_router_topk(sc.d_router_logits, blk.moe.d_router_biases,
                                      sc.d_topk_ids, sc.d_topk_w, B, cfg_.num_experts, cfg_.top_k,
                                      cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
                run_linear(r, x_routed, blk.moe.down_proj, sc.d_moe_z, B);
                run_moe_experts(r, blk.moe, sc.d_moe_z, sc.d_topk_ids, sc.d_topk_w, sc.d_moe_y, B);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_moe_y, B * L, stream);
                launch_m5_latent_rmsnorm(sc.d_moe_y, blk.moe.d_expert_norm, sc.d_moe_ynorm, B, L, cfg_.norm_eps, stream);
                run_linear(r, sc.d_moe_ynorm, blk.moe.up_proj, sc.d_f_out, B);
                if (blk.moe.has_shared) {
                    run_linear(r, sc.d_x_ffn, blk.moe.shared_w1, sc.d_shared_act, B, false, cfg_.clamp_scale);
                    run_linear(r, sc.d_shared_act, blk.moe.shared_w2, sc.d_s_out, B);
                    if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_s_out, B * H, stream);
                    last_extra = sc.d_s_out;
                }
                last_upd = sc.d_f_out;
                last_ws = &blk.ffn_ws;
            }

            if (bi + 1 < bi_end) {
                const auto& nxt = rs.blocks[bi + 1];
                bool nxt_sc = (nxt.spec.ffn == M5FfnKind::MOE && nxt.moe.has_shortcut);
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          true, nxt.attn_ws.rd, nxt.d_attn_norm, sc.d_x_mixer,
                                          nxt_sc, nxt.moe.shortcut_rd, nxt.moe.d_shortcut_norm, sc.d_x_shortcut,
                                          B, H, cfg_.norm_eps, stream);
            } else if (!is_last) {
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          false, last_ws->rd, nullptr, nullptr,
                                          false, last_ws->rd, nullptr, nullptr,
                                          B, H, cfg_.norm_eps, stream);
            } else {
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          true, rs.final_rd, rs.d_final_norm, sc.d_h_final,
                                          false, rs.final_rd, nullptr, nullptr,
                                          B, H, cfg_.norm_eps, stream);
            }
        }

        if (!is_last) {
            pp_comm_.send_async(r, r + 1, sc.d_streams, ranks_[r + 1].scratch.d_streams,
                                static_cast<size_t>(B) * cfg_.num_residuals * H, stream, ranks_[r + 1].stream);
            return;
        }

        // 4. Batched LM Head + Argmax
        if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec) && B <= 5) {
            launch_roq_ft_lm_head_argmax(sc.d_h_final, rs.lm_head.d_ptr, rs.lm_head.codec,
                                         rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                         B, rs.vocab_count, H,
                                         sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                         sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else if (!rs.lm_head.lora && rs.lm_head.is_soa && B <= 5 && H <= 8192) {
            launch_roq_lm_head_argmax_batched(sc.d_h_final, rs.lm_head.d_ptr, rs.lm_head.codec,
                                              rs.lm_head.hadamard_seed, B, rs.vocab_count, H,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_argmax_val, sc.d_argmax_idx, stream);
        } else {
            run_linear(r, sc.d_h_final, rs.lm_head, sc.d_logits, B);
            launch_m5_argmax_val_idx(sc.d_logits, B, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(h_max_val[hslot], sc.d_argmax_val, static_cast<size_t>(B) * sizeof(float),
                                     hipMemcpyDeviceToHost, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(h_max_idx[hslot], sc.d_argmax_idx, static_cast<size_t>(B) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    };

    if (pp_size_ > 1) {
        for (int s = 0; s < pp_size_; ++s) run_rank(s);
    } else if (tp_size_ == 2) {
        runner_.run_both(run_rank);
    } else {
        run_rank(0);
    }

    for (int b = 0; b < B; ++b) {
        m5s[b]->cur_pos += 1;
        for (int r = 0; r < n_ranks; ++r) {
            for (auto& kv : m5s[b]->ranks[r].dsa_kv) kv.cur_tokens = m5s[b]->cur_pos;
        }
        float bv = h_max_val[0][b];
        int32_t bi = ranks_[head_r].vocab_start + h_max_idx[0][b];
        if (tp_size_ == 2 && h_max_val[1][b] > bv) {
            bi = ranks_[1].vocab_start + h_max_idx[1][b];
        }
        out_next_tokens[b] = bi;
    }
}

void Mistral5Engine::prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                                      ISequenceState& state_base,
                                      std::vector<float>& out_logits,
                                      int checkpoint_rel_pos) {
    auto& st = dynamic_cast<Mistral5SequenceState&>(state_base);
    const int S = static_cast<int>(suffix_tokens.size());
    if (S == 0) return;
    if (!has_mtp_) {
        forward(suffix_tokens, state_base, out_logits, false);
        return;
    }

    const int H = cfg_.hidden_size;
    st.ensure_mtp_backup();
    if (st.cur_pos > 0 && !st.mtp_synced) {
        st.reset_state();
    }
    // Close prefix-cache boundary (h[cur_pos - 1], suffix_tokens[0]) if resuming a synced prefix!
    if (st.cur_pos > 0 && st.mtp_synced && static_cast<int>(st.ranks[0].mtp_last_h.size()) == H) {
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpy(ranks_[r].scratch.d_h_final, st.ranks[r].mtp_last_h.data(),
                                    static_cast<size_t>(H) * sizeof(float), hipMemcpyHostToDevice));
        }
        const float* h0 = ranks_[0].scratch.d_h_final;
        const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
        (void)run_mtp_step({suffix_tokens[0]}, st, h0, h1, false);
    }

    const int cp_rel = (checkpoint_rel_pos > 0 && checkpoint_rel_pos <= S) ? checkpoint_rel_pos : S;
    for (int off = 0; off < S; ) {
        if (is_cancelled()) { out_logits.clear(); return; }
        int step_end = std::min(S, off + max_prefill_chunk_);
        if (off < cp_rel && step_end > cp_rel) step_end = cp_rel;
        int sub = step_end - off;
        bool is_last = (step_end == S);
        std::vector<int32_t> chunk(suffix_tokens.begin() + off, suffix_tokens.begin() + step_end);

        forward_chunk_impl(chunk, st, is_last, false, false, is_last ? &out_logits : nullptr, nullptr, true);

        if (!is_last) {
            std::vector<int32_t> mtp_toks(sub);
            for (int i = 0; i < sub; ++i) mtp_toks[i] = suffix_tokens[off + i + 1];
            const float* h0 = ranks_[0].scratch.d_h_final;
            const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
            (void)run_mtp_step(mtp_toks, st, h0, h1, false);
        } else if (sub > 1) {
            std::vector<int32_t> mtp_toks(sub - 1);
            for (int i = 0; i < sub - 1; ++i) mtp_toks[i] = suffix_tokens[off + i + 1];
            const float* h0 = ranks_[0].scratch.d_h_final;
            const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
            (void)run_mtp_step(mtp_toks, st, h0, h1, false);
        }

        if (step_end == cp_rel) {
            const float* h0 = ranks_[0].scratch.d_h_final + static_cast<size_t>(sub - 1) * H;
            const float* h1 = (tp_size_ == 2) ? (ranks_[1].scratch.d_h_final + static_cast<size_t>(sub - 1) * H) : nullptr;
            st.save_prefill_checkpoint(H, h0, h1, true);
        }
        if (is_last) {
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                st.ranks[r].mtp_last_h.resize(H);
                const float* src = ranks_[r].scratch.d_h_final + static_cast<size_t>(sub - 1) * H;
                ROQ_HIP_CHECK(hipMemcpy(st.ranks[r].mtp_last_h.data(), src,
                                        static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToHost));
                st.ranks[r].mtp_pos = st.cur_pos - 1;
                st.ranks[r].mtp_dsa_kv.cur_tokens = st.cur_pos - 1;
            }
            st.mtp_synced = true;
        }
        off = step_end;
    }
}

void Mistral5Engine::decode_batch_spec(const std::vector<SpecBatchSeqInput>& inputs,
                                       int mtp_steps,
                                       std::vector<SpecBatchSeqResult>& out_results) {
    const int B = static_cast<int>(inputs.size());
    out_results.clear();
    out_results.resize(B);
    if (B == 0) return;
    if (!has_mtp_ || mtp_steps <= 0) {
        throw std::runtime_error("Mistral5Engine::decode_batch_spec called without MTP loaded");
    }
    if (B > M5ScratchGPU::kMaxSpecBatch) {
        throw std::runtime_error("Mistral5Engine::decode_batch_spec supports B <= 8");
    }

    const int K = std::clamp(mtp_steps, 1, 4);
    const int H = cfg_.hidden_size;
    const int local_h = cfg_.gdp_heads / tp_size_;
    const int local_q = cfg_.n_heads / tp_size_;
    const int L = cfg_.expert_latent_dim;
    const int n_gdp = cfg_.num_gdp_layers;
    const int n_dsa = cfg_.num_dsa_layers;

    // Fast B == 1 path: uses Static HIP Graphs (run_mtp_step + forward_chunk_impl + restore_gdp_snap)!
    if (B == 1) {
        const auto& in = inputs[0];
        auto& st = *dynamic_cast<Mistral5SequenceState*>(in.state);
        st.ensure_mtp_backup();
        const int k_use = std::min(K, std::max(1, in.max_emit));
        const bool greedy = (in.temperature <= 1e-4f);
        const float inv_t = greedy ? 0.0f : (1.0f / in.temperature);
        std::mt19937 rng(static_cast<uint32_t>(in.rng_seed ^ (in.rng_seed >> 32)));
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        // Upload saved anchor h_final[cur_pos - 1] -> d_h_final[0] for step 0 draft (closes mtp_pos = saved_pos - 1!)
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpy(ranks_[r].scratch.d_h_final, st.ranks[r].mtp_last_h.data(),
                                    static_cast<size_t>(H) * sizeof(float), hipMemcpyHostToDevice));
        }
        const float* h0 = ranks_[0].scratch.d_h_final;
        const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;

        std::vector<int32_t> drafts(k_use);
        std::vector<TopKDist> q_dists(greedy ? 0 : k_use);
        if (greedy) {
            drafts[0] = run_mtp_step({in.last_tok}, st, h0, h1, false);
            for (int s = 1; s < k_use; ++s) drafts[s] = run_mtp_step({drafts[s - 1]}, st, nullptr, nullptr, true);
        } else {
            (void)run_mtp_step({in.last_tok}, st, h0, h1, false, inv_t, in.top_p, &q_dists[0]);
            drafts[0] = sample_from_topk_dist(q_dists[0], rng);
            for (int s = 1; s < k_use; ++s) {
                (void)run_mtp_step({drafts[s - 1]}, st, nullptr, nullptr, true, inv_t, in.top_p, &q_dists[s]);
                drafts[s] = sample_from_topk_dist(q_dists[s], rng);
            }
        }

        const int saved_pos = st.cur_pos;
        std::vector<int32_t> verify_in(k_use + 1);
        verify_in[0] = in.last_tok;
        for (int s = 0; s < k_use; ++s) verify_in[s + 1] = drafts[s];

        int acc = 0;
        int32_t bonus = cfg_.eos_token_id;
        if (greedy) {
            std::vector<int32_t> target_out;
            forward_chunk_impl(verify_in, st, true, true, true, nullptr, &target_out, true, true);
            while (acc < k_use && target_out[acc] == drafts[acc]) ++acc;
            bonus = target_out[acc];
        } else {
            std::vector<TopKDist> p_dists;
            forward_chunk_impl(verify_in, st, true, true, false, nullptr, nullptr, true, true,
                               inv_t, &p_dists, in.top_p);
            while (acc < k_use) {
                float px = topk_dist_prob(p_dists[acc], drafts[acc]);
                float qx = topk_dist_prob(q_dists[acc], drafts[acc]);
                if (qx <= 0.0f) break;
                if (px >= qx || u01(rng) * qx <= px) ++acc;
                else break;
            }
            bonus = (acc < k_use) ? sample_residual_topk_dist(p_dists[acc], q_dists[acc], rng)
                                  : sample_from_topk_dist(p_dists[k_use], rng);
        }

        auto& res = out_results[0];
        res.drafted = k_use;
        res.accepted = acc;
        bool stopped = false;
        int snap_idx = 0;
        for (int s = 0; s < acc; ++s) {
            res.tokens.push_back(drafts[s]);
            if (drafts[s] == cfg_.eos_token_id || (in.eos_id >= 0 && drafts[s] == in.eos_id) ||
                static_cast<int>(res.tokens.size()) >= in.max_emit) {
                stopped = true;
                break;
            }
            ++snap_idx;
        }
        if (!stopped) res.tokens.push_back(bonus);
        for (int i = 0; i <= snap_idx; ++i) res.fed_tokens.push_back(verify_in[i]);

        const int new_pos = saved_pos + snap_idx + 1;
        if (snap_idx < k_use) {
            restore_gdp_snap(st, snap_idx);
            st.cur_pos = new_pos;
            for (int r = 0; r < tp_size_; ++r) {
                for (auto& kv : st.ranks[r].dsa_kv) kv.cur_tokens = new_pos;
            }
        }
        // Save h_final[snap_idx] into st.mtp_last_h & sync MTP KV slots [saved_pos .. saved_pos + snap_idx - 1]!
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            st.ranks[r].mtp_last_h.resize(H);
            const float* src = ranks_[r].scratch.d_h_final + static_cast<size_t>(snap_idx) * H;
            ROQ_HIP_CHECK(hipMemcpy(st.ranks[r].mtp_last_h.data(), src,
                                    static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToHost));
            st.ranks[r].mtp_pos = saved_pos;
            st.ranks[r].mtp_dsa_kv.cur_tokens = saved_pos;
        }
        if (snap_idx > 0) {
            std::vector<int32_t> sync_toks(verify_in.begin() + 1, verify_in.begin() + 1 + snap_idx);
            (void)run_mtp_step(sync_toks, st, h0, h1, false);
        }
        st.mtp_synced = true;
        return;
    }

    // =========================================================================
    // Native Batched Speculative MTP (B = 2..8):
    //   Adaptive draft depth K_b for optimal 512E MoE bandwidth & MTP overhead:
    //     B=1 uses full requested K (Static HIP Graph);
    //     B>=2 uses K_b = min(K, 2) on all-VRAM MoE (and K_b = 1 for B>=5 with GTT MoE
    //     to avoid 512E PCIe thrashing). Override via ROQ_M5_BATCH_K=1..4.
    //   Stage 1: K_b batched MTP draft steps (M = B) sharing ONE MTP weight pass per step
    //   Stage 2: ONE batched Target verify pass (T = B * V_b) w/ GDP snapshots
    //   Stage 3: Exact per-sequence greedy / Leviathan-Chen rejection sampling + O(1) GDP rollback
    //   Stage 4: ONE lightweight batched MTP KV sync pass (only QKV write, NO MoE/LM-head!)
    // =========================================================================
    static const int env_m5_bk = []() {
        const char* env = std::getenv("ROQ_M5_BATCH_K");
        return env ? std::atoi(env) : 0;
    }();
    const bool has_gtt_moe = (ranks_[0].gtt_bytes > (2ull << 30));
    const int k_cap = (env_m5_bk > 0) ? env_m5_bk : ((has_gtt_moe && B >= 5) ? 1 : 2);
    const int K_b   = std::clamp(std::min(K, k_cap), 1, 4);
    const int V_b   = K_b + 1;
    const int T_tot = B * V_b; // <= 40
    std::vector<Mistral5SequenceState*> m5s(B);
    std::vector<int32_t> saved_pos(B);
    int max_pos_end = 0;
    bool any_stochastic = false;
    for (int b = 0; b < B; ++b) {
        m5s[b] = dynamic_cast<Mistral5SequenceState*>(inputs[b].state);
        m5s[b]->ensure_mtp_backup();
        if (!m5s[b]->ensure_capacity(m5s[b]->cur_pos + V_b)) {
            throw std::runtime_error("Mistral5Engine::decode_batch_spec: max_ctx exceeded");
        }
        saved_pos[b] = m5s[b]->cur_pos;
        max_pos_end = std::max(max_pos_end, saved_pos[b] + V_b);
        if (inputs[b].temperature > 1e-4f) any_stochastic = true;
    }
    const KVCodec kvc = m5s[0]->kv_codec;
    if (max_pos_end > cfg_.ix_topk) {
        for (int r = 0; r < tp_size_; ++r) ranks_[r].scratch.ensure_ix_scores(T_tot, max_pos_end, r);
    }

    // Upload per-seq anchor hidden states + MTP KV pointers ONCE
    std::vector<float> h_inv_temp_b(B, 1.0f);
    for (int b = 0; b < B; ++b) {
        if (inputs[b].temperature > 1e-4f) h_inv_temp_b[b] = 1.0f / inputs[b].temperature;
    }
    int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};

    // --- STAGE 1: K_b Batched MTP Draft Steps (M = B) ---
    std::vector<std::vector<int32_t>> drafts(B, std::vector<int32_t>(K_b, cfg_.eos_token_id));
    std::vector<std::vector<TopKDist>> q_dists(B);
    std::vector<std::mt19937> rngs(B);
    for (int b = 0; b < B; ++b) {
        rngs[b].seed(static_cast<uint32_t>(inputs[b].rng_seed ^ (inputs[b].rng_seed >> 32)));
        if (inputs[b].temperature > 1e-4f) q_dists[b].resize(K_b);
    }

    std::vector<int32_t> step_in_toks(B);
    for (int b = 0; b < B; ++b) step_in_toks[b] = inputs[b].last_tok;

    std::vector<float>   h_m_val[2], h_m_tk_v[2], h_m_tk_max[2], h_m_tk_sum[2];
    std::vector<int32_t> h_m_idx[2], h_m_tk_i[2];
    for (int r = 0; r < tp_size_; ++r) {
        if (!any_stochastic) { h_m_val[r].resize(B); h_m_idx[r].resize(B); }
        else {
            h_m_tk_v[r].resize(static_cast<size_t>(B) * 64);
            h_m_tk_i[r].resize(static_cast<size_t>(B) * 64);
            h_m_tk_max[r].resize(B);
            h_m_tk_sum[r].resize(B);
        }
    }

    for (int step = 0; step < K_b; ++step) {
        std::vector<int32_t> mtp_pos_b(B);
        int max_mtp_end = 0;
        for (int b = 0; b < B; ++b) {
            mtp_pos_b[b] = saved_pos[b] - 1 + step;
            max_mtp_end = std::max(max_mtp_end, mtp_pos_b[b] + 1);
        }
        auto run_mtp_b = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rs = ranks_[r];
            auto& sc = rs.scratch;
            auto& mtp = rs.mtp;
            hipStream_t stream = rs.stream;

            if (step == 0) {
                std::vector<uint8_t*> mkd(B);
                std::vector<__half*> mks(B);
                std::vector<uint16_t*> mik(B);
                for (int b = 0; b < B; ++b) {
                    mkd[b] = m5s[b]->ranks[r].mtp_dsa_kv.d_kv_data;
                    mks[b] = m5s[b]->ranks[r].mtp_dsa_kv.d_kv_scales;
                    mik[b] = m5s[b]->ranks[r].mtp_dsa_kv.d_ix_k_bf16;
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_h_in + static_cast<size_t>(b) * H,
                                                 m5s[b]->ranks[r].mtp_last_h.data(),
                                                 static_cast<size_t>(H) * sizeof(float),
                                                 hipMemcpyHostToDevice, stream));
                }
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_kv_data, mkd.data(), B * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_kv_scales, mks.data(), B * sizeof(__half*), hipMemcpyHostToDevice, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_ix_k, mik.data(), B * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
                if (any_stochastic) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_inv_temp, h_inv_temp_b.data(), B * sizeof(float), hipMemcpyHostToDevice, stream));
                }
            }

            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, step_in_toks.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_pos, mtp_pos_b.data(), B * sizeof(int32_t), hipMemcpyHostToDevice, stream));

            const float* d_h_src = (step == 0) ? sc.d_mtp_h_in : sc.d_mtp_h_out;
            launch_m5_mtp_prep(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.codebooks,
                               d_h_src, mtp.d_norm_e, mtp.d_norm_h, sc.d_mtp_cat, B, H, cfg_.norm_eps, stream);
            run_linear(r, sc.d_mtp_cat, mtp.linear, sc.d_mtp_res, B);

            bool has_sc = mtp.moe.has_shortcut;
            launch_m5_dual_rmsnorm(sc.d_mtp_res, mtp.d_attn_norm, sc.d_x_mixer,
                                   has_sc, mtp.moe.d_shortcut_norm, sc.d_x_shortcut,
                                   B, H, cfg_.norm_eps, stream);

            int qkv_stride = local_q * 256 + 512 + cfg_.ix_dim;
            bool sparse_active = (max_mtp_end > cfg_.ix_topk);
            run_linear(r, sc.d_x_mixer, mtp.dsa.qkv_fused, sc.d_dsa_qkv, B);
            launch_m5_dsa_kv_write_batch(sc.d_dsa_qkv, sc.d_mtp_kv_data, sc.d_mtp_kv_scales, sc.d_mtp_ix_k,
                                         sc.d_batch_pos, kvc, true, mtp.dsa.d_k_norm_w, mtp.dsa.d_k_norm_b,
                                         B, local_q, qkv_stride, cfg_.ix_norm_eps, stream);
            if (sparse_active) {
                launch_m5_layernorm(sc.d_x_mixer, mtp.dsa.d_q_input_norm_w, mtp.dsa.d_q_input_norm_b,
                                    sc.d_ix_qn, B, H, cfg_.ix_norm_eps, stream);
                run_linear(r, sc.d_ix_qn, mtp.dsa.ix_wq_b, sc.d_ix_q, B);
                run_linear(r, sc.d_x_mixer, mtp.dsa.ix_weights_proj, sc.d_ix_w, B);
                launch_m5_dsa_indexer_topk_batch(sc.d_ix_q, sc.d_ix_w, sc.d_mtp_ix_k, sc.d_batch_pos,
                                                 sc.d_ix_scores, sc.d_topk_idx,
                                                 B, max_mtp_end, cfg_.ix_heads, cfg_.ix_topk,
                                                 sc.ix_scores_stride, stream);
            }
            launch_m5_dsa_mqa_attention_batch(sc.d_dsa_qkv, sc.d_mtp_kv_data, sc.d_mtp_kv_scales,
                                              sc.d_batch_pos, kvc, sc.d_topk_idx, sc.d_dsa_y,
                                              B, local_q, qkv_stride, cfg_.ix_topk, sparse_active, stream);
            run_linear(r, sc.d_dsa_y, mtp.dsa.wo, sc.d_m_out, B);
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, B * H, stream);
            launch_m5_add_rmsnorm(sc.d_mtp_res, sc.d_m_out, nullptr, mtp.d_ffn_norm, sc.d_x_ffn, B, H, cfg_.norm_eps, stream);

            const float* x_routed = has_sc ? sc.d_x_shortcut : sc.d_x_ffn;
            run_linear(r, x_routed, mtp.moe.gate, sc.d_router_logits, B);
            launch_m5_router_topk(sc.d_router_logits, mtp.moe.d_router_biases,
                                  sc.d_topk_ids, sc.d_topk_w, B, cfg_.num_experts, cfg_.top_k,
                                  cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
            run_linear(r, x_routed, mtp.moe.down_proj, sc.d_moe_z, B);
            run_moe_experts(r, mtp.moe, sc.d_moe_z, sc.d_topk_ids, sc.d_topk_w, sc.d_moe_y, B);
            if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_moe_y, B * L, stream);
            launch_m5_latent_rmsnorm(sc.d_moe_y, mtp.moe.d_expert_norm, sc.d_moe_ynorm, B, L, cfg_.norm_eps, stream);
            run_linear(r, sc.d_moe_ynorm, mtp.moe.up_proj, sc.d_f_out, B);

            const float* extra = nullptr;
            if (mtp.moe.has_shared) {
                run_linear(r, sc.d_x_ffn, mtp.moe.shared_w1, sc.d_shared_act, B, false, cfg_.clamp_scale);
                run_linear(r, sc.d_shared_act, mtp.moe.shared_w2, sc.d_s_out, B);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_s_out, B * H, stream);
                extra = sc.d_s_out;
            }
            launch_m5_add_rmsnorm(sc.d_mtp_res, sc.d_f_out, extra, mtp.d_final_norm, sc.d_mtp_h_out, B, H, cfg_.norm_eps, stream);

            if (!any_stochastic) {
                if (!rs.lm_head.lora && is_ft_codec(rs.lm_head.codec) && B <= 5) {
                    launch_roq_ft_lm_head_argmax(sc.d_mtp_h_out, rs.lm_head.d_ptr, rs.lm_head.codec,
                                                 rs.lm_head.hadamard_seed, rs.lm_head.out_fwht_seed,
                                                 B, rs.vocab_count, H, sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                                 sc.d_argmax_val, sc.d_argmax_idx, stream);
                } else {
                    run_linear(r, sc.d_mtp_h_out, rs.lm_head, sc.d_logits, B);
                    launch_m5_argmax_val_idx(sc.d_logits, B, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
                }
                ROQ_HIP_CHECK(hipMemcpyAsync(h_m_val[r].data(), sc.d_argmax_val, B * sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_m_idx[r].data(), sc.d_argmax_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            } else {
                run_linear(r, sc.d_mtp_h_out, rs.lm_head, sc.d_logits, B);
                launch_roq_logits_topk_sumexp(sc.d_logits, B, rs.vocab_count, 1.0f, sc.d_inv_temp,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_tk_blk_max, sc.d_tk_blk_sum,
                                              sc.d_tk_out_vals, sc.d_tk_out_idx,
                                              sc.d_tk_out_max, sc.d_tk_out_sum, stream,
                                              /*per_row_inv_temp=*/true);
                ROQ_HIP_CHECK(hipMemcpyAsync(h_m_tk_v[r].data(), sc.d_tk_out_vals, h_m_tk_v[r].size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_m_tk_i[r].data(), sc.d_tk_out_idx,  h_m_tk_i[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_m_tk_max[r].data(), sc.d_tk_out_max, B * sizeof(float), hipMemcpyDeviceToHost, stream));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_m_tk_sum[r].data(), sc.d_tk_out_sum, B * sizeof(float), hipMemcpyDeviceToHost, stream));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        };
        if (tp_size_ == 2) runner_.run_both(run_mtp_b);
        else run_mtp_b(0);

        for (int b = 0; b < B; ++b) {
            if (inputs[b].temperature <= 1e-4f) {
                int br = 0;
                if (!any_stochastic) {
                    if (tp_size_ == 2 && h_m_val[1][b] > h_m_val[0][b]) br = 1;
                    drafts[b][step] = vstarts[br] + h_m_idx[br][b];
                } else {
                    if (tp_size_ == 2 && h_m_tk_v[1][b * 64] > h_m_tk_v[0][b * 64]) br = 1;
                    drafts[b][step] = vstarts[br] + h_m_tk_i[br][b * 64];
                }
            } else {
                float smax[2] = {h_m_tk_max[0][b], (tp_size_ == 2) ? h_m_tk_max[1][b] : -1e30f};
                float ssum[2] = {h_m_tk_sum[0][b], (tp_size_ == 2) ? h_m_tk_sum[1][b] : 0.0f};
                float svals[2][64]{};
                int32_t sidx[2][64]{};
                std::memcpy(svals[0], h_m_tk_v[0].data() + static_cast<size_t>(b) * 64, 64 * sizeof(float));
                std::memcpy(sidx[0],  h_m_tk_i[0].data() + static_cast<size_t>(b) * 64, 64 * sizeof(int32_t));
                if (tp_size_ == 2) {
                    std::memcpy(svals[1], h_m_tk_v[1].data() + static_cast<size_t>(b) * 64, 64 * sizeof(float));
                    std::memcpy(sidx[1],  h_m_tk_i[1].data() + static_cast<size_t>(b) * 64, 64 * sizeof(int32_t));
                }
                build_topk_dist_from_shards(tp_size_, vstarts, smax, ssum, svals, sidx,
                                            inputs[b].temperature, inputs[b].top_p, q_dists[b][step]);
                drafts[b][step] = sample_from_topk_dist(q_dists[b][step], rngs[b]);
            }
            step_in_toks[b] = drafts[b][step];
        }
    }

    // --- STAGE 2: ONE Batched Target Verify Pass (T = B * V_b tokens across all 40/52 blocks!) ---
    std::vector<int32_t> h_verify_toks(T_tot);
    std::vector<int32_t> h_verify_pos(T_tot);
    std::vector<float>   h_verify_inv_t(any_stochastic ? T_tot : 0, 1.0f);
    for (int b = 0; b < B; ++b) {
        h_verify_toks[b * V_b + 0] = inputs[b].last_tok;
        h_verify_pos[b * V_b + 0]  = saved_pos[b];
        for (int s = 0; s < K_b; ++s) {
            h_verify_toks[b * V_b + 1 + s] = drafts[b][s];
            h_verify_pos[b * V_b + 1 + s]  = saved_pos[b] + 1 + s;
        }
        if (any_stochastic) {
            float it = (inputs[b].temperature > 1e-4f) ? (1.0f / inputs[b].temperature) : 1.0f;
            for (int j = 0; j < V_b; ++j) h_verify_inv_t[b * V_b + j] = it;
        }
    }

    std::vector<float*>    h_gdp_S[2], h_gdp_conv[2], h_gdp_Ss[2], h_gdp_cs[2];
    std::vector<uint8_t*>  h_kv_data[2];
    std::vector<__half*>   h_kv_sc[2];
    std::vector<uint16_t*> h_ix_k[2];
    for (int r = 0; r < tp_size_; ++r) {
        h_gdp_S[r].resize(static_cast<size_t>(n_gdp) * B);
        h_gdp_conv[r].resize(static_cast<size_t>(n_gdp) * B);
        h_gdp_Ss[r].resize(static_cast<size_t>(n_gdp) * B);
        h_gdp_cs[r].resize(static_cast<size_t>(n_gdp) * B);
        for (int g = 0; g < n_gdp; ++g) {
            for (int b = 0; b < B; ++b) {
                h_gdp_S[r][g * B + b]    = m5s[b]->ranks[r].d_gdp_S[g];
                h_gdp_conv[r][g * B + b] = m5s[b]->ranks[r].d_gdp_conv[g];
                h_gdp_Ss[r][g * B + b]   = m5s[b]->ranks[r].d_gdp_S_snap[g];
                h_gdp_cs[r][g * B + b]   = m5s[b]->ranks[r].d_gdp_conv_snap[g];
            }
        }
        h_kv_data[r].resize(static_cast<size_t>(n_dsa) * T_tot);
        h_kv_sc[r].resize(static_cast<size_t>(n_dsa) * T_tot);
        h_ix_k[r].resize(static_cast<size_t>(n_dsa) * T_tot);
        for (int d = 0; d < n_dsa; ++d) {
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < V_b; ++t) {
                    size_t idx = static_cast<size_t>(d) * T_tot + b * V_b + t;
                    h_kv_data[r][idx] = m5s[b]->ranks[r].dsa_kv[d].d_kv_data;
                    h_kv_sc[r][idx]   = m5s[b]->ranks[r].dsa_kv[d].d_kv_scales;
                    h_ix_k[r][idx]    = m5s[b]->ranks[r].dsa_kv[d].d_ix_k_bf16;
                }
            }
        }
    }

    std::vector<float>   h_v_val[2], h_v_tk_v[2], h_v_tk_max[2], h_v_tk_sum[2];
    std::vector<int32_t> h_v_idx[2], h_v_tk_i[2];
    for (int r = 0; r < tp_size_; ++r) {
        if (!any_stochastic) { h_v_val[r].resize(T_tot); h_v_idx[r].resize(T_tot); }
        else {
            h_v_tk_v[r].resize(static_cast<size_t>(T_tot) * 64);
            h_v_tk_i[r].resize(static_cast<size_t>(T_tot) * 64);
            h_v_tk_max[r].resize(T_tot);
            h_v_tk_sum[r].resize(T_tot);
        }
    }

    auto run_verify_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        hipStream_t stream = rs.stream;

        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, h_verify_toks.data(), T_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_pos, h_verify_pos.data(), T_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_gdp_S, h_gdp_S[r].data(), h_gdp_S[r].size() * sizeof(float*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_gdp_conv, h_gdp_conv[r].data(), h_gdp_conv[r].size() * sizeof(float*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_gdp_S_snap, h_gdp_Ss[r].data(), h_gdp_Ss[r].size() * sizeof(float*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_gdp_conv_snap, h_gdp_cs[r].data(), h_gdp_cs[r].size() * sizeof(float*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_kv_data, h_kv_data[r].data(), h_kv_data[r].size() * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_kv_scales, h_kv_sc[r].data(), h_kv_sc[r].size() * sizeof(__half*), hipMemcpyHostToDevice, stream));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_ix_k, h_ix_k[r].data(), h_ix_k[r].size() * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
        if (any_stochastic) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_inv_temp, h_verify_inv_t.data(), T_tot * sizeof(float), hipMemcpyHostToDevice, stream));
        }

        launch_m5_embed_wide(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.codebooks,
                             sc.d_streams, T_tot, H, cfg_.num_residuals, stream);
        {
            const auto& b0 = rs.blocks[0];
            bool b0_sc = (b0.spec.ffn == M5FfnKind::MOE && b0.moe.has_shortcut);
            launch_m5_wide_read_norm(sc.d_streams, b0.attn_ws.rd, b0.d_attn_norm, sc.d_x_mixer,
                                     b0_sc, b0.moe.shortcut_rd, b0.moe.d_shortcut_norm, sc.d_x_shortcut,
                                     T_tot, H, cfg_.norm_eps, stream);
        }

        for (size_t bi = 0; bi < rs.blocks.size(); ++bi) {
            const auto& blk = rs.blocks[bi];
            if (blk.spec.mixer == M5MixerKind::GDP) {
                if (blk.gdp.db_fused.d_ptr == nullptr) {
                    run_linear(r, sc.d_x_mixer, blk.gdp.qkvg_fused, sc.d_gdp_qkvg, T_tot);
                } else {
                    const int qkvg_cols = local_h * 768;
                    const int db_cols   = local_h * 4;
                    const int tot_cols  = local_h * 772;
                    if (is_ft_codec(blk.gdp.qkvg_fused.codec)) {
                        launch_roq_ft_linear(sc.d_x_mixer, blk.gdp.qkvg_fused.d_ptr, sc.d_gdp_qkvg,
                                             T_tot, qkvg_cols, H, blk.gdp.qkvg_fused.codec, stream,
                                             false, blk.gdp.qkvg_fused.hadamard_seed,
                                             blk.gdp.qkvg_fused.out_fwht_seed, false, 0.0f, tot_cols);
                        if (blk.gdp.qkvg_fused.lora) {
                            launch_lora_add(sc.d_x_mixer, *blk.gdp.qkvg_fused.lora, sc.d_gdp_qkvg, T_tot, tot_cols, 0, stream);
                        }
                    } else {
                        run_linear(r, sc.d_x_mixer, blk.gdp.qkvg_fused, sc.d_gdp_qkvg, T_tot);
                    }
                    run_linear(r, sc.d_x_mixer, blk.gdp.db_fused, sc.d_gdp_y, T_tot);
                    ROQ_HIP_CHECK(hipMemcpy2DAsync(sc.d_gdp_qkvg + qkvg_cols, static_cast<size_t>(tot_cols) * sizeof(float),
                                                   sc.d_gdp_y, static_cast<size_t>(db_cols) * sizeof(float),
                                                   static_cast<size_t>(db_cols) * sizeof(float), T_tot,
                                                   hipMemcpyDeviceToDevice, stream));
                }
                int g_off = blk.spec.gdp_idx * B;
                launch_m5_gdp_forward_spec_batch(sc.d_gdp_qkvg,
                                                 blk.gdp.d_conv_q, blk.gdp.d_conv_k, blk.gdp.d_conv_v,
                                                 blk.gdp.d_A_log, blk.gdp.d_dt_bias, blk.gdp.d_o_norm,
                                                 sc.d_batch_gdp_S + g_off, sc.d_batch_gdp_conv + g_off,
                                                 sc.d_batch_gdp_S_snap + g_off, sc.d_batch_gdp_conv_snap + g_off,
                                                 sc.d_gdp_y, B, V_b, local_h, cfg_.norm_eps, cfg_.gdp_decay_lb, stream);
                run_linear(r, sc.d_gdp_y, blk.gdp.wo, sc.d_m_out, T_tot);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, T_tot * H, stream);
            } else {
                int d_off = blk.spec.dsa_idx * T_tot;
                int qkv_stride = local_q * 256 + 512 + (blk.dsa.has_indexer ? cfg_.ix_dim : 0);
                bool sparse_active = blk.dsa.has_indexer && (max_pos_end > cfg_.ix_topk);
                run_linear(r, sc.d_x_mixer, blk.dsa.qkv_fused, sc.d_dsa_qkv, T_tot);
                launch_m5_dsa_kv_write_batch(sc.d_dsa_qkv,
                                             sc.d_batch_kv_data + d_off, sc.d_batch_kv_scales + d_off,
                                             sc.d_batch_ix_k + d_off, sc.d_batch_pos,
                                             kvc, blk.dsa.has_indexer,
                                             blk.dsa.d_k_norm_w, blk.dsa.d_k_norm_b,
                                             T_tot, local_q, qkv_stride, cfg_.ix_norm_eps, stream);
                if (sparse_active) {
                    launch_m5_layernorm(sc.d_x_mixer, blk.dsa.d_q_input_norm_w, blk.dsa.d_q_input_norm_b,
                                        sc.d_ix_qn, T_tot, H, cfg_.ix_norm_eps, stream);
                    run_linear(r, sc.d_ix_qn, blk.dsa.ix_wq_b, sc.d_ix_q, T_tot);
                    run_linear(r, sc.d_x_mixer, blk.dsa.ix_weights_proj, sc.d_ix_w, T_tot);
                    launch_m5_dsa_indexer_topk_batch(sc.d_ix_q, sc.d_ix_w,
                                                     sc.d_batch_ix_k + d_off, sc.d_batch_pos,
                                                     sc.d_ix_scores, sc.d_topk_idx,
                                                     T_tot, max_pos_end, cfg_.ix_heads, cfg_.ix_topk,
                                                     sc.ix_scores_stride, stream);
                }
                launch_m5_dsa_mqa_attention_batch(sc.d_dsa_qkv,
                                                  sc.d_batch_kv_data + d_off, sc.d_batch_kv_scales + d_off,
                                                  sc.d_batch_pos, kvc, sc.d_topk_idx, sc.d_dsa_y,
                                                  T_tot, local_q, qkv_stride, cfg_.ix_topk, sparse_active, stream);
                run_linear(r, sc.d_dsa_y, blk.dsa.wo, sc.d_m_out, T_tot);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_m_out, T_tot * H, stream);
            }

            const float* last_upd = sc.d_m_out;
            const float* last_extra = nullptr;
            const WideScales* last_ws = &blk.attn_ws;

            if (blk.spec.ffn == M5FfnKind::DENSE) {
                launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                          blk.attn_ws.ww, blk.attn_ws.rt,
                                          true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                          false, blk.ffn_ws.rd, nullptr, nullptr,
                                          T_tot, H, cfg_.norm_eps, stream);
                run_linear(r, sc.d_x_ffn, blk.dense.w1, sc.d_dense_act, T_tot, false, cfg_.clamp_scale);
                run_linear(r, sc.d_dense_act, blk.dense.w2, sc.d_f_out, T_tot);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_f_out, T_tot * H, stream);
                last_upd = sc.d_f_out;
                last_ws = &blk.ffn_ws;
            } else if (blk.spec.ffn == M5FfnKind::MOE) {
                launch_m5_wide_write_read(sc.d_streams, sc.d_m_out, nullptr,
                                          blk.attn_ws.ww, blk.attn_ws.rt,
                                          true, blk.ffn_ws.rd, blk.d_ffn_norm, sc.d_x_ffn,
                                          false, blk.ffn_ws.rd, nullptr, nullptr,
                                          T_tot, H, cfg_.norm_eps, stream);
                const float* x_routed = blk.moe.has_shortcut ? sc.d_x_shortcut : sc.d_x_ffn;
                run_linear(r, x_routed, blk.moe.gate, sc.d_router_logits, T_tot);
                launch_m5_router_topk(sc.d_router_logits, blk.moe.d_router_biases,
                                      sc.d_topk_ids, sc.d_topk_w, T_tot, cfg_.num_experts, cfg_.top_k,
                                      cfg_.routed_scale, cfg_.router_bias_on_logits, stream);
                run_linear(r, x_routed, blk.moe.down_proj, sc.d_moe_z, T_tot);
                run_moe_experts(r, blk.moe, sc.d_moe_z, sc.d_topk_ids, sc.d_topk_w, sc.d_moe_y, T_tot);
                if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_moe_y, T_tot * L, stream);
                launch_m5_latent_rmsnorm(sc.d_moe_y, blk.moe.d_expert_norm, sc.d_moe_ynorm, T_tot, L, cfg_.norm_eps, stream);
                run_linear(r, sc.d_moe_ynorm, blk.moe.up_proj, sc.d_f_out, T_tot);
                if (blk.moe.has_shared) {
                    run_linear(r, sc.d_x_ffn, blk.moe.shared_w1, sc.d_shared_act, T_tot, false, cfg_.clamp_scale);
                    run_linear(r, sc.d_shared_act, blk.moe.shared_w2, sc.d_s_out, T_tot);
                    if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_s_out, T_tot * H, stream);
                    last_extra = sc.d_s_out;
                }
                last_upd = sc.d_f_out;
                last_ws = &blk.ffn_ws;
            }

            if (bi + 1 < rs.blocks.size()) {
                const auto& nxt = rs.blocks[bi + 1];
                bool nxt_sc = (nxt.spec.ffn == M5FfnKind::MOE && nxt.moe.has_shortcut);
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          true, nxt.attn_ws.rd, nxt.d_attn_norm, sc.d_x_mixer,
                                          nxt_sc, nxt.moe.shortcut_rd, nxt.moe.d_shortcut_norm, sc.d_x_shortcut,
                                          T_tot, H, cfg_.norm_eps, stream);
            } else {
                launch_m5_wide_write_read(sc.d_streams, last_upd, last_extra,
                                          last_ws->ww, last_ws->rt,
                                          true, rs.final_rd, rs.d_final_norm, sc.d_h_final,
                                          false, rs.final_rd, nullptr, nullptr,
                                          T_tot, H, cfg_.norm_eps, stream);
            }
        }

        run_linear(r, sc.d_h_final, rs.lm_head, sc.d_logits, T_tot);
        if (!any_stochastic) {
            launch_m5_argmax_val_idx(sc.d_logits, T_tot, rs.vocab_count, sc.d_argmax_val, sc.d_argmax_idx, stream);
            ROQ_HIP_CHECK(hipMemcpyAsync(h_v_val[r].data(), sc.d_argmax_val, T_tot * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_v_idx[r].data(), sc.d_argmax_idx, T_tot * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        } else {
            launch_roq_logits_topk_sumexp(sc.d_logits, T_tot, rs.vocab_count, 1.0f, sc.d_inv_temp,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          sc.d_tk_blk_max, sc.d_tk_blk_sum,
                                          sc.d_tk_out_vals, sc.d_tk_out_idx,
                                          sc.d_tk_out_max, sc.d_tk_out_sum, stream,
                                          /*per_row_inv_temp=*/true);
            ROQ_HIP_CHECK(hipMemcpyAsync(h_v_tk_v[r].data(), sc.d_tk_out_vals, h_v_tk_v[r].size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_v_tk_i[r].data(), sc.d_tk_out_idx,  h_v_tk_i[r].size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_v_tk_max[r].data(), sc.d_tk_out_max, T_tot * sizeof(float), hipMemcpyDeviceToHost, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(h_v_tk_sum[r].data(), sc.d_tk_out_sum, T_tot * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    };

    if (tp_size_ == 2) runner_.run_both(run_verify_rank);
    else run_verify_rank(0);

    // --- STAGE 3: Exact Per-Sequence Verification + O(1) GDP Rollback + Pack MTP Sync ---
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<int> snap_idxs(B, 0);
    std::vector<int32_t> sync_toks;
    std::vector<int32_t> sync_pos;
    std::vector<int> sync_seq;
    std::vector<int> sync_h_row;

    for (int b = 0; b < B; ++b) {
        const auto& in = inputs[b];
        auto& res = out_results[b];
        const int k_use = std::min(K_b, std::max(1, in.max_emit));
        const int row0 = b * V_b;
        int acc = 0;
        int32_t bonus = cfg_.eos_token_id;

        if (in.temperature <= 1e-4f) {
            int32_t pred[5]{};
            for (int j = 0; j <= k_use; ++j) {
                int r_idx = row0 + j;
                int br = 0;
                if (!any_stochastic) {
                    if (tp_size_ == 2 && h_v_val[1][r_idx] > h_v_val[0][r_idx]) br = 1;
                    pred[j] = vstarts[br] + h_v_idx[br][r_idx];
                } else {
                    if (tp_size_ == 2 && h_v_tk_v[1][r_idx * 64] > h_v_tk_v[0][r_idx * 64]) br = 1;
                    pred[j] = vstarts[br] + h_v_tk_i[br][r_idx * 64];
                }
            }
            while (acc < k_use && pred[acc] == drafts[b][acc]) ++acc;
            bonus = pred[acc];
        } else {
            auto build_p = [&](int r_idx, TopKDist& pd) {
                float smax[2] = {h_v_tk_max[0][r_idx], (tp_size_ == 2) ? h_v_tk_max[1][r_idx] : -1e30f};
                float ssum[2] = {h_v_tk_sum[0][r_idx], (tp_size_ == 2) ? h_v_tk_sum[1][r_idx] : 0.0f};
                float svals[2][64]{};
                int32_t sidx[2][64]{};
                std::memcpy(svals[0], h_v_tk_v[0].data() + static_cast<size_t>(r_idx) * 64, 64 * sizeof(float));
                std::memcpy(sidx[0],  h_v_tk_i[0].data() + static_cast<size_t>(r_idx) * 64, 64 * sizeof(int32_t));
                if (tp_size_ == 2) {
                    std::memcpy(svals[1], h_v_tk_v[1].data() + static_cast<size_t>(r_idx) * 64, 64 * sizeof(float));
                    std::memcpy(sidx[1],  h_v_tk_i[1].data() + static_cast<size_t>(r_idx) * 64, 64 * sizeof(int32_t));
                }
                build_topk_dist_from_shards(tp_size_, vstarts, smax, ssum, svals, sidx,
                                            in.temperature, in.top_p, pd);
            };
            TopKDist p_rej;
            while (acc < k_use) {
                build_p(row0 + acc, p_rej);
                float px = topk_dist_prob(p_rej, drafts[b][acc]);
                float qx = topk_dist_prob(q_dists[b][acc], drafts[b][acc]);
                if (qx <= 0.0f) break;
                if (px >= qx || u01(rngs[b]) * qx <= px) ++acc;
                else break;
            }
            if (acc < k_use) {
                bonus = sample_residual_topk_dist(p_rej, q_dists[b][acc], rngs[b]);
            } else {
                TopKDist p_bon;
                build_p(row0 + k_use, p_bon);
                bonus = sample_from_topk_dist(p_bon, rngs[b]);
            }
        }

        res.drafted = k_use;
        res.accepted = acc;
        bool stopped = false;
        int snap_idx = 0;
        for (int s = 0; s < acc; ++s) {
            res.tokens.push_back(drafts[b][s]);
            if (drafts[b][s] == cfg_.eos_token_id || (in.eos_id >= 0 && drafts[b][s] == in.eos_id) ||
                static_cast<int>(res.tokens.size()) >= in.max_emit) {
                stopped = true;
                break;
            }
            ++snap_idx;
        }
        if (!stopped) res.tokens.push_back(bonus);
        for (int i = 0; i <= snap_idx; ++i) res.fed_tokens.push_back(h_verify_toks[row0 + i]);
        snap_idxs[b] = snap_idx;

        const int new_pos = saved_pos[b] + snap_idx + 1;
        if (snap_idx < K_b) {
            restore_gdp_snap(*m5s[b], snap_idx);
        }
        m5s[b]->cur_pos = new_pos;
        for (int r = 0; r < tp_size_; ++r) {
            for (auto& kv : m5s[b]->ranks[r].dsa_kv) kv.cur_tokens = new_pos;
            m5s[b]->ranks[r].mtp_pos = new_pos - 1;
            m5s[b]->ranks[r].mtp_dsa_kv.cur_tokens = new_pos - 1;
        }
        m5s[b]->mtp_synced = true;

        // Schedule exact MTP KV sync rows [saved_pos[b] .. saved_pos[b] + snap_idx - 1]
        for (int j = 0; j < snap_idx; ++j) {
            sync_toks.push_back(h_verify_toks[row0 + 1 + j]);
            sync_pos.push_back(saved_pos[b] + j);
            sync_seq.push_back(b);
            sync_h_row.push_back(row0 + j);
        }
    }

    // --- STAGE 4: Save next anchor mtp_last_h + Lightweight Batched MTP KV Sync (NO MoE/LM-head!) ---
    const int M_sync = static_cast<int>(sync_toks.size());
    auto run_sync_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rs = ranks_[r];
        auto& sc = rs.scratch;
        auto& mtp = rs.mtp;
        hipStream_t stream = rs.stream;

        for (int b = 0; b < B; ++b) {
            m5s[b]->ranks[r].mtp_last_h.resize(H);
            const float* src = sc.d_h_final + static_cast<size_t>(b * V_b + snap_idxs[b]) * H;
            ROQ_HIP_CHECK(hipMemcpyAsync(m5s[b]->ranks[r].mtp_last_h.data(), src,
                                         static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToHost, stream));
        }

        if (M_sync > 0) {
            std::vector<uint8_t*> skd(M_sync);
            std::vector<__half*>  sks(M_sync);
            std::vector<uint16_t*> sik(M_sync);
            for (int i = 0; i < M_sync; ++i) {
                int b = sync_seq[i];
                skd[i] = m5s[b]->ranks[r].mtp_dsa_kv.d_kv_data;
                sks[i] = m5s[b]->ranks[r].mtp_dsa_kv.d_kv_scales;
                sik[i] = m5s[b]->ranks[r].mtp_dsa_kv.d_ix_k_bf16;
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_h_in + static_cast<size_t>(i) * H,
                                             sc.d_h_final + static_cast<size_t>(sync_h_row[i]) * H,
                                             static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToDevice, stream));
            }
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, sync_toks.data(), M_sync * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_batch_pos, sync_pos.data(), M_sync * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_kv_data, skd.data(), M_sync * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_kv_scales, sks.data(), M_sync * sizeof(__half*), hipMemcpyHostToDevice, stream));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_mtp_ix_k, sik.data(), M_sync * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));

            launch_m5_mtp_prep(sc.d_tokens, rs.tok_emb.d_ptr, rs.tok_emb.codec, rs.codebooks,
                               sc.d_mtp_h_in, mtp.d_norm_e, mtp.d_norm_h, sc.d_mtp_cat, M_sync, H, cfg_.norm_eps, stream);
            run_linear(r, sc.d_mtp_cat, mtp.linear, sc.d_mtp_res, M_sync);
            launch_m5_dual_rmsnorm(sc.d_mtp_res, mtp.d_attn_norm, sc.d_x_mixer,
                                   false, nullptr, nullptr, M_sync, H, cfg_.norm_eps, stream);
            int qkv_stride = local_q * 256 + 512 + cfg_.ix_dim;
            run_linear(r, sc.d_x_mixer, mtp.dsa.qkv_fused, sc.d_dsa_qkv, M_sync);
            launch_m5_dsa_kv_write_batch(sc.d_dsa_qkv, sc.d_mtp_kv_data, sc.d_mtp_kv_scales, sc.d_mtp_ix_k,
                                         sc.d_batch_pos, kvc, true, mtp.dsa.d_k_norm_w, mtp.dsa.d_k_norm_b,
                                         M_sync, local_q, qkv_stride, cfg_.ix_norm_eps, stream);
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
    };
    if (tp_size_ == 2) runner_.run_both(run_sync_rank);
    else run_sync_rank(0);
}

std::vector<int32_t> Mistral5Engine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                         ISequenceState& state_base,
                                                         int cached_prefix_len,
                                                         int max_new_tokens,
                                                         float temperature,
                                                         float top_p,
                                                         bool use_mtp,
                                                         int mtp_steps,
                                                         std::function<void(int32_t)> on_token,
                                                         GenMetrics* out_metrics,
                                                         std::vector<int32_t>* out_fed_tokens,
                                                         int checkpoint_pos) {
    std::vector<int32_t> generated;
    if (prompt_ids.empty() || max_new_tokens <= 0) return generated;

    auto& st = dynamic_cast<Mistral5SequenceState&>(state_base);
    int total = static_cast<int>(prompt_ids.size());
    int cached = std::max(0, std::min(cached_prefix_len, total - 1));
    if (cached != st.cur_pos) {
        st.reset_state();
        cached = 0;
    }
    int prefill_toks = total - cached;
    int cp_pos = (checkpoint_pos > cached && checkpoint_pos <= total) ? checkpoint_pos : total;

    const int n_ranks = active_ranks();
    const int head_r  = head_rank();
    const int mr_begin = (pp_size_ > 1) ? head_r : 0;
    const int mr_end   = (pp_size_ > 1) ? (head_r + 1) : tp_size_;

    std::mt19937 rng(std::random_device{}());
    auto save_mtp_last_h = [&](int row_idx) {
        const int H = cfg_.hidden_size;
        for (int r = mr_begin; r < mr_end; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            st.ranks[r].mtp_last_h.resize(H);
            const float* src = ranks_[r].scratch.d_h_final + static_cast<size_t>(row_idx) * H;
            ROQ_HIP_CHECK(hipMemcpy(st.ranks[r].mtp_last_h.data(), src,
                                    static_cast<size_t>(H) * sizeof(float), hipMemcpyDeviceToHost));
        }
    };

    auto t_pf0 = std::chrono::steady_clock::now();
    int32_t next_tok = cfg_.eos_token_id;
    bool greedy = (temperature <= 1e-4f);
    float inv_t = greedy ? 0.0f : (1.0f / temperature);
    bool mtp_active = use_mtp && has_mtp_ && mtp_steps > 0;
    if (mtp_active && cached > 0 && !st.mtp_synced) {
        mtp_active = false;
    }
    if (!mtp_active) st.mtp_synced = false;
    int32_t mtp_d0 = cfg_.eos_token_id;
    TopKDist mtp_q0{};
    int last_chunk_off = cached;
    int last_chunk_sub = 1;
    bool defer_last_cp = false;

    // If resuming from a prefix-cached MTP state, close the boundary (h[cached-1], prompt_ids[cached]) first!
    if (mtp_active && cached > 0) {
        const int H = cfg_.hidden_size;
        for (int r = mr_begin; r < mr_end; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpy(ranks_[r].scratch.d_h_final, st.ranks[r].mtp_last_h.data(),
                                    static_cast<size_t>(H) * sizeof(float), hipMemcpyHostToDevice));
        }
        const float* h0 = ranks_[head_r].scratch.d_h_final;
        const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
        (void)run_mtp_step({prompt_ids[cached]}, st, h0, h1, false);
    }

    for (int off = cached; off < total; ) {
        if (is_cancelled()) return {};
        int step_end = std::min(total, off + max_prefill_chunk_);
        if (off < cp_pos && step_end > cp_pos) step_end = cp_pos;
        int sub = step_end - off;
        bool is_last = (step_end == total);
        last_chunk_off = off;
        last_chunk_sub = sub;
        std::vector<int32_t> chunk(prompt_ids.begin() + off, prompt_ids.begin() + step_end);

        // Optional multimodal visual embedding slice for tokens in [off, step_end)
        float*   d_mm_emb[2] = {nullptr, nullptr};
        int32_t* d_mm_idx[2] = {nullptr, nullptr};
        if (mm_prompt_pos_ && mm_prompt_embeds_ && !mm_prompt_pos_->empty()) {
            const int H = cfg_.hidden_size;
            std::vector<int32_t> chunk_vis_idx;
            std::vector<float>   chunk_vis_emb;
            for (size_t vi = 0; vi < mm_prompt_pos_->size(); ++vi) {
                int gp = (*mm_prompt_pos_)[vi];
                if (gp >= off && gp < step_end) {
                    chunk_vis_idx.push_back(gp - off);
                    const float* src = mm_prompt_embeds_->data() + vi * static_cast<size_t>(H);
                    chunk_vis_emb.insert(chunk_vis_emb.end(), src, src + H);
                }
            }
            if (!chunk_vis_idx.empty()) {
                mm_vis_count_ = static_cast<int>(chunk_vis_idx.size());
                for (int r = 0; r < tp_size_; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipMalloc(&d_mm_emb[r], chunk_vis_emb.size() * sizeof(float)));
                    ROQ_HIP_CHECK(hipMalloc(&d_mm_idx[r], chunk_vis_idx.size() * sizeof(int32_t)));
                    ROQ_HIP_CHECK(hipMemcpyAsync(d_mm_emb[r], chunk_vis_emb.data(),
                                                 chunk_vis_emb.size() * sizeof(float), hipMemcpyHostToDevice, ranks_[r].stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(d_mm_idx[r], chunk_vis_idx.data(),
                                                 chunk_vis_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice, ranks_[r].stream));
                    mm_vis_embeds_[r] = d_mm_emb[r];
                    mm_vis_tok_idx_[r] = d_mm_idx[r];
                }
            }
        }
        auto clear_mm_chunk = [&]() {
            if (mm_vis_count_ > 0) {
                for (int r = 0; r < tp_size_; ++r) {
                    (void)hipSetDevice(r);
                    if (d_mm_emb[r]) { (void)hipFree(d_mm_emb[r]); d_mm_emb[r] = nullptr; }
                    if (d_mm_idx[r]) { (void)hipFree(d_mm_idx[r]); d_mm_idx[r] = nullptr; }
                    mm_vis_embeds_[r] = nullptr;
                    mm_vis_tok_idx_[r] = nullptr;
                }
                mm_vis_count_ = 0;
            }
        };

        if (is_last) {
            if (greedy) {
                std::vector<int32_t> am;
                forward_chunk_impl(chunk, st, true, false, true, nullptr, &am, true);
                next_tok = am.empty() ? cfg_.eos_token_id : am[0];
            } else {
                std::vector<TopKDist> pf_tk;
                forward_chunk_impl(chunk, st, true, false, false, nullptr, nullptr, true, false,
                                   inv_t, &pf_tk, top_p);
                next_tok = pf_tk.empty() ? cfg_.eos_token_id : sample_from_topk_dist(pf_tk[0], rng);
            }
            clear_mm_chunk();
            if (step_end == cp_pos) defer_last_cp = true;
            // Defer last chunk's MTP prime + prefill checkpoint until AFTER streaming first token for instant TTFT!
        } else {
            forward_chunk_impl(chunk, st, false, false, true, nullptr, nullptr, true);
            clear_mm_chunk();
            if (mtp_active) {
                std::vector<int32_t> mtp_toks(sub);
                for (int i = 0; i < sub; ++i) mtp_toks[i] = prompt_ids[off + i + 1];
                const float* h0 = ranks_[head_r].scratch.d_h_final;
                const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
                (void)run_mtp_step(mtp_toks, st, h0, h1, false);
            }
            if (step_end == cp_pos) {
                const int H = cfg_.hidden_size;
                const float* h0 = mtp_active ? (ranks_[head_r].scratch.d_h_final + static_cast<size_t>(sub - 1) * H) : nullptr;
                const float* h1 = (mtp_active && tp_size_ == 2)
                                      ? (ranks_[1].scratch.d_h_final + static_cast<size_t>(sub - 1) * H)
                                      : nullptr;
                st.save_prefill_checkpoint(H, h0, h1, mtp_active);
            }
        }
        off = step_end;
    }

    // Stream first token IMMEDIATELY before post-prefill MTP prime & GDP checkpoint copy (cuts TTFT by 20-45 ms!)
    double prefill_ms = elapsed_ms(t_pf0);
    std::vector<int32_t> fed_tokens(prompt_ids.begin(), prompt_ids.end());

    generated.push_back(next_tok);
    if (on_token) on_token(next_tok);

    if (next_tok == cfg_.eos_token_id || static_cast<int>(generated.size()) >= max_new_tokens) {
        if (mtp_active && last_chunk_sub > 1) {
            std::vector<int32_t> mtp_toks(last_chunk_sub - 1);
            for (int i = 0; i < last_chunk_sub - 1; ++i) mtp_toks[i] = prompt_ids[last_chunk_off + i + 1];
            const float* h0 = ranks_[head_r].scratch.d_h_final;
            const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
            (void)run_mtp_step(mtp_toks, st, h0, h1, false);
        }
        if (defer_last_cp) {
            const int H = cfg_.hidden_size;
            const float* h0 = mtp_active ? (ranks_[head_r].scratch.d_h_final + static_cast<size_t>(last_chunk_sub - 1) * H) : nullptr;
            const float* h1 = (mtp_active && tp_size_ == 2)
                                  ? (ranks_[1].scratch.d_h_final + static_cast<size_t>(last_chunk_sub - 1) * H)
                                  : nullptr;
            st.save_prefill_checkpoint(H, h0, h1, mtp_active);
        }
        if (mtp_active) {
            for (int r = mr_begin; r < mr_end; ++r) {
                st.ranks[r].mtp_pos = total - 1;
                st.ranks[r].mtp_dsa_kv.cur_tokens = total - 1;
            }
            save_mtp_last_h(last_chunk_sub - 1);
            st.mtp_synced = true;
        }
        if (out_fed_tokens) *out_fed_tokens = std::move(fed_tokens);
        if (out_metrics) {
            out_metrics->prompt_tokens = total;
            out_metrics->cached_tokens = cached;
            out_metrics->prefill_tokens = prefill_toks;
            out_metrics->generated_tokens = static_cast<int>(generated.size());
            out_metrics->prefill_ms = prefill_ms;
            out_metrics->decode_ms = 0.0;
            out_metrics->prefill_tok_s = prefill_toks / std::max(prefill_ms / 1000.0, 1e-6);
            out_metrics->decode_tok_s = 0.0;
            out_metrics->mtp_enabled = mtp_active;
            out_metrics->mtp_drafted = 0;
            out_metrics->mtp_accepted = 0;
            out_metrics->mtp_verify_steps = 0;
            out_metrics->mtp_accept_rate = 0.0;
            out_metrics->vram_used_gb = vram_used_gb();
        }
        return generated;
    }

    auto t_dec0 = std::chrono::steady_clock::now();
    // Run deferred last-chunk MTP prime & prefill checkpoint now that token 0 is already streamed!
    if (mtp_active) {
        std::vector<int32_t> mtp_toks(last_chunk_sub);
        for (int i = 0; i < last_chunk_sub; ++i) {
            int next_idx = last_chunk_off + i + 1;
            mtp_toks[i] = (next_idx < total) ? prompt_ids[next_idx] : next_tok;
        }
        const float* h0 = ranks_[head_r].scratch.d_h_final;
        const float* h1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
        if (greedy) {
            mtp_d0 = run_mtp_step(mtp_toks, st, h0, h1, false);
        } else {
            (void)run_mtp_step(mtp_toks, st, h0, h1, false, inv_t, top_p, &mtp_q0);
            mtp_d0 = sample_from_topk_dist(mtp_q0, rng);
        }
    }
    if (defer_last_cp) {
        const int H = cfg_.hidden_size;
        const float* h0 = mtp_active ? (ranks_[head_r].scratch.d_h_final + static_cast<size_t>(last_chunk_sub - 1) * H) : nullptr;
        const float* h1 = (mtp_active && tp_size_ == 2)
                              ? (ranks_[1].scratch.d_h_final + static_cast<size_t>(last_chunk_sub - 1) * H)
                              : nullptr;
        st.save_prefill_checkpoint(H, h0, h1, mtp_active);
    }

    int mtp_drafted_total = 0;
    int mtp_accepted_total = 0;
    int mtp_verify_steps = 0;
    int32_t cur_tok = next_tok;

    if (mtp_active) {
        st.ensure_mtp_backup();
        int32_t d0 = mtp_d0;
        TopKDist q0 = mtp_q0;
        int K = std::min(mtp_steps, 4);

        // History buffer for zero-cost lossless N-gram copy drafting (greedy mode only!)
        std::vector<int32_t> hist(prompt_ids.begin(), prompt_ids.end());
        hist.push_back(cur_tok);
        auto propose_copy_draft = [&](std::vector<int32_t>& out_draft, int max_k) -> int {
            int n = static_cast<int>(hist.size());
            if (n < 6 || max_k < 2) return 0;
            int a = hist[n - 3], b = hist[n - 2], c = hist[n - 1];
            int lim = std::max(0, n - 1024);
            for (int p = n - 4; p >= lim; --p) {
                if (hist[p] == a && hist[p + 1] == b && hist[p + 2] == c) {
                    int avail = std::min(max_k, (n - 1) - (p + 3));
                    if (avail >= 2) {
                        out_draft.resize(avail);
                        for (int j = 0; j < avail; ++j) out_draft[j] = hist[p + 3 + j];
                        return avail;
                    }
                }
            }
            return 0;
        };

        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        while (static_cast<int>(generated.size()) < max_new_tokens) {
            if (is_cancelled()) break;
            int rem = max_new_tokens - static_cast<int>(generated.size());
            int k_max = std::min(4, std::max(1, rem - 1));

            // 1. Draft k_use tokens (greedy: copy-draft + argmax MTP; stochastic: exact Top-K/Top-P MTP q_s!)
            std::vector<int32_t> drafts;
            std::vector<TopKDist> q_dists;
            int k_use = greedy ? propose_copy_draft(drafts, k_max) : 0;
            if (k_use == 0) {
                k_use = std::min(K, k_max);
                drafts.resize(k_use);
                if (greedy) {
                    drafts[0] = d0;
                    for (int s = 1; s < k_use; ++s) {
                        drafts[s] = run_mtp_step({drafts[s - 1]}, st, nullptr, nullptr, true);
                    }
                } else {
                    q_dists.resize(k_use);
                    q_dists[0] = q0;
                    drafts[0] = d0;
                    for (int s = 1; s < k_use; ++s) {
                        (void)run_mtp_step({drafts[s - 1]}, st, nullptr, nullptr, true, inv_t, top_p, &q_dists[s]);
                        drafts[s] = sample_from_topk_dist(q_dists[s], rng);
                    }
                }
            }
            mtp_drafted_total += k_use;
            ++mtp_verify_steps;

            // 2. Verify [cur_tok, drafts[0..k_use-1]] in ONE target pass (Static HIP Graph!) with GDP snapshots!
            int saved_pos = st.cur_pos;
            std::vector<int32_t> verify_in;
            verify_in.reserve(k_use + 1);
            verify_in.push_back(cur_tok);
            for (int s = 0; s < k_use; ++s) verify_in.push_back(drafts[s]);

            int acc = 0;
            int32_t bonus = cfg_.eos_token_id;
            if (greedy) {
                std::vector<int32_t> target_out;
                forward_chunk_impl(verify_in, st, true, true, true, nullptr, &target_out, true, true);
                while (acc < k_use && target_out[acc] == drafts[acc]) ++acc;
                bonus = target_out[acc];
            } else {
                // 100% mathematically lossless Leviathan/Chen stochastic speculative rejection sampling!
                std::vector<TopKDist> p_dists;
                forward_chunk_impl(verify_in, st, true, true, false, nullptr, nullptr, true, true,
                                   inv_t, &p_dists, top_p);
                while (acc < k_use) {
                    float px = topk_dist_prob(p_dists[acc], drafts[acc]);
                    float qx = topk_dist_prob(q_dists[acc], drafts[acc]);
                    if (qx <= 0.0f) break;
                    if (px >= qx || u01(rng) * qx <= px) {
                        ++acc;
                    } else {
                        break;
                    }
                }
                if (acc < k_use) {
                    bonus = sample_residual_topk_dist(p_dists[acc], q_dists[acc], rng);
                } else {
                    bonus = sample_from_topk_dist(p_dists[k_use], rng);
                }
            }
            mtp_accepted_total += acc;

            bool hit_eos = false;
            int emitted_non_eos_drafts = 0;
            for (int s = 0; s < acc && static_cast<int>(generated.size()) < max_new_tokens; ++s) {
                generated.push_back(drafts[s]);
                hist.push_back(drafts[s]);
                if (on_token) on_token(drafts[s]);
                if (drafts[s] == cfg_.eos_token_id) { hit_eos = true; break; }
                ++emitted_non_eos_drafts;
            }
            if (!hit_eos && static_cast<int>(generated.size()) < max_new_tokens) {
                generated.push_back(bonus);
                hist.push_back(bonus);
                if (on_token) on_token(bonus);
                if (bonus == cfg_.eos_token_id) hit_eos = true;
            }
            if (hit_eos || static_cast<int>(generated.size()) >= max_new_tokens) {
                // Keep state + MTP KV 100% synced at exact last non-EOS fed token for multi-turn prefix caching!
                int snap_idx = emitted_non_eos_drafts;
                int new_pos = saved_pos + snap_idx + 1;
                if (snap_idx < k_use) {
                    restore_gdp_snap(st, snap_idx);
                    st.cur_pos = new_pos;
                    for (int r = 0; r < n_ranks; ++r) {
                        for (auto& kv : st.ranks[r].dsa_kv) kv.cur_tokens = new_pos;
                    }
                }
                for (int i = 0; i <= snap_idx; ++i) fed_tokens.push_back(verify_in[i]);
                for (int r = mr_begin; r < mr_end; ++r) {
                    st.ranks[r].mtp_pos = saved_pos;
                    st.ranks[r].mtp_dsa_kv.cur_tokens = saved_pos;
                }
                if (snap_idx > 0) {
                    std::vector<int32_t> sync_toks(verify_in.begin() + 1, verify_in.begin() + 1 + snap_idx);
                    const float* hp0 = ranks_[head_r].scratch.d_h_final;
                    const float* hp1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
                    (void)run_mtp_step(sync_toks, st, hp0, hp1, false);
                }
                save_mtp_last_h(snap_idx);
                st.mtp_synced = true;
                break;
            }

            // 4. O(1) ZERO-REPLAY rollback if partial reject!
            int new_pos = saved_pos + acc + 1;
            if (acc < k_use) {
                restore_gdp_snap(st, acc);
                st.cur_pos = new_pos;
                for (int r = 0; r < n_ranks; ++r) {
                    for (auto& kv : st.ranks[r].dsa_kv) kv.cur_tokens = new_pos;
                }
            }
            for (int i = 0; i <= acc; ++i) fed_tokens.push_back(verify_in[i]);

            // Rewind MTP pos to saved_pos (syncing all acc+1 accepted tokens with exact target h_final[0..acc]!)
            for (int r = mr_begin; r < mr_end; ++r) {
                st.ranks[r].mtp_pos = saved_pos;
                st.ranks[r].mtp_dsa_kv.cur_tokens = saved_pos;
            }
            std::vector<int32_t> mtp_sync_toks;
            mtp_sync_toks.reserve(acc + 1);
            for (int s = 0; s < acc; ++s) mtp_sync_toks.push_back(drafts[s]);
            mtp_sync_toks.push_back(bonus);
            const float* hp0 = ranks_[head_r].scratch.d_h_final;
            const float* hp1 = (tp_size_ == 2) ? ranks_[1].scratch.d_h_final : nullptr;
            cur_tok = bonus;
            if (greedy) {
                d0 = run_mtp_step(mtp_sync_toks, st, hp0, hp1, false);
            } else {
                (void)run_mtp_step(mtp_sync_toks, st, hp0, hp1, false, inv_t, top_p, &q0);
                d0 = sample_from_topk_dist(q0, rng);
            }
        }
    } else {
        while (static_cast<int>(generated.size()) < max_new_tokens) {
            if (is_cancelled()) break;
            fed_tokens.push_back(cur_tok);
            if (greedy) {
                cur_tok = decode_step_greedy(cur_tok, st);
            } else {
                // Fast Static HIP Graph + GPU Top-64+SumExp (520 B D2H, zero CPU vocab sort!)
                std::vector<TopKDist> tk;
                forward_chunk_impl({cur_tok}, st, true, false, false, nullptr, nullptr, true, false,
                                   inv_t, &tk, top_p);
                cur_tok = tk.empty() ? cfg_.eos_token_id : sample_from_topk_dist(tk[0], rng);
            }
            generated.push_back(cur_tok);
            if (on_token) on_token(cur_tok);
            if (cur_tok == cfg_.eos_token_id) break;
        }
    }

    double decode_ms = elapsed_ms(t_dec0);
    int dec_toks = std::max(0, static_cast<int>(generated.size()) - 1);
    if (out_fed_tokens) *out_fed_tokens = std::move(fed_tokens);
    if (out_metrics) {
        out_metrics->prompt_tokens = total;
        out_metrics->cached_tokens = cached;
        out_metrics->prefill_tokens = prefill_toks;
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms = prefill_ms;
        out_metrics->decode_ms = decode_ms;
        out_metrics->prefill_tok_s = prefill_toks / std::max(prefill_ms / 1000.0, 1e-6);
        out_metrics->decode_tok_s = dec_toks / std::max(decode_ms / 1000.0, 1e-6);
        out_metrics->mtp_enabled = mtp_active;
        out_metrics->mtp_drafted = mtp_drafted_total;
        out_metrics->mtp_accepted = mtp_accepted_total;
        out_metrics->mtp_verify_steps = mtp_verify_steps;
        out_metrics->mtp_accept_rate = (mtp_drafted_total > 0)
                                           ? (static_cast<double>(mtp_accepted_total) / mtp_drafted_total)
                                           : 0.0;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

std::vector<int32_t> Mistral5Engine::generate(const std::vector<int32_t>& prompt_ids,
                                              int max_new_tokens,
                                              float temperature,
                                              float top_p,
                                              bool use_mtp,
                                              int mtp_steps,
                                              std::function<void(int32_t)> on_token,
                                              GenMetrics* out_metrics) {
    auto state_ptr = create_sequence_state(max_ctx_, kv_codec_);
    return generate_with_state(prompt_ids, *state_ptr, 0, max_new_tokens, temperature, top_p,
                               use_mtp, mtp_steps, std::move(on_token), out_metrics, nullptr);
}

std::vector<int32_t> Mistral5Engine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                         const std::vector<RgbImage>& images,
                                                         int max_new_tokens,
                                                         float temperature,
                                                         float top_p,
                                                         bool use_mtp,
                                                         int mtp_steps,
                                                         std::function<void(int32_t)> on_token,
                                                         GenMetrics* out_metrics) {
    if (images.empty() || !vision_.is_loaded()) {
        return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                        std::move(on_token), out_metrics);
    }

    auto t_enc0 = std::chrono::steady_clock::now();
    const int H = cfg_.hidden_size;
    const auto& vcfg = vision_.config();
    const int32_t kImgTok = vcfg.image_token_id;   // 10 ([IMG])
    const int32_t kBrkTok = vcfg.image_break_id;   // 12 ([IMG_BREAK])
    const int32_t kEndTok = vcfg.image_end_id;     // 13 ([IMG_END])

    struct EncodedImg {
        std::vector<float> embeds;
        int mh = 0, mw = 0;
    };
    std::vector<EncodedImg> enc(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        vision_.encode_image(images[i], ranks_[0].codebooks, enc[i].embeds, enc[i].mh, enc[i].mw, ranks_[0].stream);
    }
    double encode_ms = elapsed_ms(t_enc0);

    std::vector<int32_t> expanded;
    std::vector<float>   all_vis_embeds;
    std::vector<int32_t> all_vis_pos;

    auto emit_image = [&](size_t idx) {
        const auto& e = enc[idx];
        for (int r = 0; r < e.mh; ++r) {
            for (int c = 0; c < e.mw; ++c) {
                all_vis_pos.push_back(static_cast<int32_t>(expanded.size()));
                const float* src = e.embeds.data() + static_cast<size_t>(r * e.mw + c) * H;
                all_vis_embeds.insert(all_vis_embeds.end(), src, src + H);
                expanded.push_back(kImgTok);
            }
            expanded.push_back((r + 1 < e.mh) ? kBrkTok : kEndTok);
        }
    };

    bool has_placeholder = std::find(prompt_ids.begin(), prompt_ids.end(), kImgTok) != prompt_ids.end();
    size_t img_cursor = 0;
    if (has_placeholder) {
        for (int32_t tid : prompt_ids) {
            if (tid == kImgTok && img_cursor < enc.size()) {
                emit_image(img_cursor++);
            } else {
                expanded.push_back(tid);
            }
        }
    } else {
        // Auto-inject images right after the last [INST] (id=3) token so CLI --image works with plain prompts!
        int insert_after = -1;
        for (int i = static_cast<int>(prompt_ids.size()) - 1; i >= 0; --i) {
            if (prompt_ids[i] == 3) { insert_after = i; break; }
        }
        for (int i = 0; i < static_cast<int>(prompt_ids.size()); ++i) {
            expanded.push_back(prompt_ids[i]);
            if (i == insert_after) {
                while (img_cursor < enc.size()) emit_image(img_cursor++);
            }
        }
        if (insert_after < 0) {
            // Prepend before prompt if no [INST]
            std::vector<int32_t> prefix;
            std::vector<float>   pre_emb;
            std::vector<int32_t> pre_pos;
            for (size_t i = 0; i < enc.size(); ++i) {
                for (int r = 0; r < enc[i].mh; ++r) {
                    for (int c = 0; c < enc[i].mw; ++c) {
                        pre_pos.push_back(static_cast<int32_t>(prefix.size()));
                        const float* src = enc[i].embeds.data() + static_cast<size_t>(r * enc[i].mw + c) * H;
                        pre_emb.insert(pre_emb.end(), src, src + H);
                        prefix.push_back(kImgTok);
                    }
                    prefix.push_back((r + 1 < enc[i].mh) ? kBrkTok : kEndTok);
                }
            }
            prefix.insert(prefix.end(), expanded.begin(), expanded.end());
            expanded = std::move(prefix);
            all_vis_embeds = std::move(pre_emb);
            all_vis_pos = std::move(pre_pos);
        }
    }

    struct MmGuard {
        Mistral5Engine* self;
        ~MmGuard() {
            self->mm_prompt_embeds_ = nullptr;
            self->mm_prompt_pos_ = nullptr;
        }
    } guard{this};
    mm_prompt_embeds_ = &all_vis_embeds;
    mm_prompt_pos_ = &all_vis_pos;

    auto state_ptr = create_sequence_state(max_ctx_, kv_codec_);
    auto out = generate_with_state(expanded, *state_ptr, 0, max_new_tokens, temperature, top_p,
                                   use_mtp, mtp_steps, std::move(on_token), out_metrics, nullptr);
    if (out_metrics) {
        out_metrics->prefill_ms += encode_ms;
        out_metrics->prefill_tok_s = out_metrics->prefill_tokens / std::max(out_metrics->prefill_ms / 1000.0, 1e-6);
    }
    return out;
}

void Mistral5Engine::start_calib_collection() {
    calib_active_ = true;
    calib_tokens_ = 0;
    calib_moe_block_to_idx_.assign(cfg_.blocks.size(), -1);
    int nm = 0;
    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        if (cfg_.blocks[bi].ffn == M5FfnKind::MOE) calib_moe_block_to_idx_[bi] = nm++;
    }
    int L = cfg_.expert_latent_dim;
    int E = cfg_.num_experts;
    int I_local = cfg_.expert_hidden_dim / tp_size_;
    calib_h_Hz_.assign(nm, nullptr);
    calib_h_rcnt_.assign(nm, nullptr);
    calib_h_rwsq_.assign(nm, nullptr);
    for (int r = 0; r < tp_size_; ++r) calib_h_act_sq_[r].assign(nm, nullptr);

    ROQ_HIP_CHECK(hipSetDevice(0));
    for (int m = 0; m < nm; ++m) {
        size_t hz_b = static_cast<size_t>(L) * L * sizeof(float);
        ROQ_HIP_CHECK(hipHostMalloc(&calib_h_Hz_[m], hz_b, hipHostMallocMapped));
        std::memset(calib_h_Hz_[m], 0, hz_b);
        ROQ_HIP_CHECK(hipHostMalloc(&calib_h_rcnt_[m], static_cast<size_t>(E) * sizeof(float), hipHostMallocMapped));
        std::memset(calib_h_rcnt_[m], 0, static_cast<size_t>(E) * sizeof(float));
        ROQ_HIP_CHECK(hipHostMalloc(&calib_h_rwsq_[m], static_cast<size_t>(E) * sizeof(float), hipHostMallocMapped));
        std::memset(calib_h_rwsq_[m], 0, static_cast<size_t>(E) * sizeof(float));
    }
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        size_t ab = static_cast<size_t>(E) * I_local * sizeof(float);
        for (int m = 0; m < nm; ++m) {
            ROQ_HIP_CHECK(hipHostMalloc(&calib_h_act_sq_[r][m], ab, hipHostMallocMapped));
            std::memset(calib_h_act_sq_[r][m], 0, ab);
        }
    }
}

void Mistral5Engine::finish_calib_collection(M5CalibBundle& out) {
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
    }
    int L = cfg_.expert_latent_dim;
    int E = cfg_.num_experts;
    int I = cfg_.expert_hidden_dim;
    int I_local = I / tp_size_;
    int nm = static_cast<int>(calib_h_Hz_.size());

    out.num_moe_layers = nm;
    out.L = L;
    out.E = E;
    out.I = I;
    out.total_tokens = calib_tokens_;
    out.layers.resize(nm);

    int m_idx = 0;
    double inv_tok = (calib_tokens_ > 0) ? (1.0 / static_cast<double>(calib_tokens_)) : 1.0;
    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        if (cfg_.blocks[bi].ffn != M5FfnKind::MOE) continue;
        auto& ly = out.layers[m_idx];
        ly.layer_sub = cfg_.blocks[bi].ffn_sub;
        ly.H_z.resize(static_cast<size_t>(L) * L);
        for (size_t i = 0; i < ly.H_z.size(); ++i) {
            ly.H_z[i] = static_cast<float>(calib_h_Hz_[m_idx][i] * inv_tok);
        }
        ly.route_cnt.assign(calib_h_rcnt_[m_idx], calib_h_rcnt_[m_idx] + E);
        ly.route_wsq.assign(calib_h_rwsq_[m_idx], calib_h_rwsq_[m_idx] + E);
        ly.neuron_act_sq.assign(static_cast<size_t>(E) * I, 0.0f);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < tp_size_; ++r) {
                std::memcpy(ly.neuron_act_sq.data() + static_cast<size_t>(e) * I + r * I_local,
                            calib_h_act_sq_[r][m_idx] + static_cast<size_t>(e) * I_local,
                            static_cast<size_t>(I_local) * sizeof(float));
            }
        }
        ++m_idx;
    }

    for (auto* p : calib_h_Hz_) if (p) (void)hipHostFree(p);
    for (auto* p : calib_h_rcnt_) if (p) (void)hipHostFree(p);
    for (auto* p : calib_h_rwsq_) if (p) (void)hipHostFree(p);
    for (int r = 0; r < tp_size_; ++r) {
        for (auto* p : calib_h_act_sq_[r]) if (p) (void)hipHostFree(p);
        calib_h_act_sq_[r].clear();
    }
    calib_h_Hz_.clear();
    calib_h_rcnt_.clear();
    calib_h_rwsq_.clear();
    calib_active_ = false;
}

void Mistral5Engine::M5CalibBundle::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open M5CalibBundle for write: " + path);
    const char magic[4] = {'M', '5', 'C', 'B'};
    uint32_t ver = 1;
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&ver), 4);
    ofs.write(reinterpret_cast<const char*>(&num_moe_layers), 4);
    ofs.write(reinterpret_cast<const char*>(&L), 4);
    ofs.write(reinterpret_cast<const char*>(&E), 4);
    ofs.write(reinterpret_cast<const char*>(&I), 4);
    ofs.write(reinterpret_cast<const char*>(&total_tokens), 8);
    for (const auto& ly : layers) {
        ofs.write(reinterpret_cast<const char*>(&ly.layer_sub), 4);
        ofs.write(reinterpret_cast<const char*>(ly.H_z.data()), ly.H_z.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(ly.route_cnt.data()), ly.route_cnt.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(ly.route_wsq.data()), ly.route_wsq.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(ly.neuron_act_sq.data()), ly.neuron_act_sq.size() * sizeof(float));
    }
}

Mistral5Engine::M5CalibBundle Mistral5Engine::M5CalibBundle::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open M5CalibBundle: " + path);
    char magic[4];
    uint32_t ver = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&ver), 4);
    if (std::memcmp(magic, "M5CB", 4) != 0 || ver != 1) {
        throw std::runtime_error("Invalid M5CalibBundle header: " + path);
    }
    M5CalibBundle b;
    ifs.read(reinterpret_cast<char*>(&b.num_moe_layers), 4);
    ifs.read(reinterpret_cast<char*>(&b.L), 4);
    ifs.read(reinterpret_cast<char*>(&b.E), 4);
    ifs.read(reinterpret_cast<char*>(&b.I), 4);
    ifs.read(reinterpret_cast<char*>(&b.total_tokens), 8);
    b.layers.resize(b.num_moe_layers);
    for (auto& ly : b.layers) {
        ifs.read(reinterpret_cast<char*>(&ly.layer_sub), 4);
        ly.H_z.resize(static_cast<size_t>(b.L) * b.L);
        ly.route_cnt.resize(b.E);
        ly.route_wsq.resize(b.E);
        ly.neuron_act_sq.resize(static_cast<size_t>(b.E) * b.I);
        ifs.read(reinterpret_cast<char*>(ly.H_z.data()), ly.H_z.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(ly.route_cnt.data()), ly.route_cnt.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(ly.route_wsq.data()), ly.route_wsq.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(ly.neuron_act_sq.data()), ly.neuron_act_sq.size() * sizeof(float));
    }
    return b;
}

std::vector<ComponentSensitivity> Mistral5Engine::probe_component_kl_sensitivity(
    const RolloutBundle& bundle, Codec probe_codec, int max_resp_tokens) {
    if (!loaded_) throw std::runtime_error("Mistral5Engine::probe_component_kl_sensitivity called before load!");
    CodebookBundle host_cb = build_universal_codebooks();
    for (int r = 0; r < tp_size_; ++r) {
        if (!ranks_[r].codebooks.d_qt20_v2) ranks_[r].codebooks.upload(host_cb, r);
        ranks_[r].codebooks.use_qt_v2 = true;
    }

    auto use_seqs = select_rollout_probe_seqs(bundle, max_resp_tokens);
    double base_kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_prefill_chunk_, max_ctx_);
    printf("[Mistral5-Sensitivity] Baseline KL on %zu seqs = %.6f | probing %s across %zu blocks...\n",
           use_seqs.size(), base_kl, codec_name(probe_codec), cfg_.blocks.size());
    fflush(stdout);

    auto probe_group = [&](int bi, const std::string& cname,
                           const std::function<std::vector<DeviceMatrix*>(int)>& get_mats,
                           uint32_t seed_base, bool row_tp_split, bool col_tp_split) -> ComponentSensitivity {
        std::vector<DeviceMatrix> saved[2], temp[2];
        int64_t tot_rows = 0, tot_cols = 0;
        bool any_swapped = false;
        for (int r = 0; r < tp_size_; ++r) {
            auto ptrs = get_mats(r);
            saved[r].resize(ptrs.size());
            temp[r].resize(ptrs.size());
            for (size_t k = 0; k < ptrs.size(); ++k) {
                saved[r][k] = *ptrs[k];
                if (saved[r][k].d_ptr && saved[r][k].codec == Codec::BF16 && (saved[r][k].cols % 128) == 0) {
                    temp[r][k] = quantize_bf16_devmat_for_probe(
                        saved[r][k], probe_codec, seed_base + static_cast<uint32_t>(k), ranks_[r].codebooks, r);
                    *ptrs[k] = temp[r][k];
                    any_swapped = true;
                }
                if (r == 0) {
                    tot_rows += col_tp_split ? (static_cast<int64_t>(saved[r][k].rows) * tp_size_) : saved[r][k].rows;
                    tot_cols = std::max<int64_t>(tot_cols,
                        row_tp_split ? (static_cast<int64_t>(saved[r][k].cols) * tp_size_) : saved[r][k].cols);
                }
            }
        }
        double dkl = 1e-4;
        if (any_swapped) {
            destroy_decode_graphs();
            double kl = eval_rollout_kl_engine(*this, bundle, use_seqs, max_prefill_chunk_, max_ctx_);
            dkl = std::max(1e-7, kl - base_kl);
        }
        for (int r = 0; r < tp_size_; ++r) {
            auto ptrs = get_mats(r);
            for (size_t k = 0; k < ptrs.size(); ++k) {
                *ptrs[k] = saved[r][k];
                if (temp[r][k].d_ptr) { (void)hipSetDevice(r); (void)hipFree(temp[r][k].d_ptr); }
            }
        }
        return {bi, cname, tot_rows, tot_cols, dkl};
    };

    std::vector<ComponentSensitivity> results;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
        const auto& spec = cfg_.blocks[bi];
        uint32_t bseed = 0x55010000u + static_cast<uint32_t>(bi) * 64u;
        results.push_back(probe_group(static_cast<int>(bi), "mixer_in", [&](int r) {
            auto& b = ranks_[r].blocks[bi];
            return std::vector<DeviceMatrix*>{(spec.mixer == M5MixerKind::GDP) ? &b.gdp.qkvg_fused : &b.dsa.qkv_fused};
        }, bseed, false, true));
        results.push_back(probe_group(static_cast<int>(bi), "mixer_out", [&](int r) {
            auto& b = ranks_[r].blocks[bi];
            return std::vector<DeviceMatrix*>{(spec.mixer == M5MixerKind::GDP) ? &b.gdp.wo : &b.dsa.wo};
        }, bseed + 1, true, false));

        if (spec.ffn == M5FfnKind::DENSE) {
            results.push_back(probe_group(static_cast<int>(bi), "ffn_w1", [&](int r) {
                return std::vector<DeviceMatrix*>{&ranks_[r].blocks[bi].dense.w1};
            }, bseed + 10, false, true));
            results.push_back(probe_group(static_cast<int>(bi), "ffn_w2", [&](int r) {
                return std::vector<DeviceMatrix*>{&ranks_[r].blocks[bi].dense.w2};
            }, bseed + 11, true, false));
        } else if (spec.ffn == M5FfnKind::MOE) {
            results.push_back(probe_group(static_cast<int>(bi), "moe_proj", [&](int r) {
                auto& m = ranks_[r].blocks[bi].moe;
                return std::vector<DeviceMatrix*>{&m.down_proj, &m.up_proj};
            }, bseed + 12, false, false));
            if (ranks_[0].blocks[bi].moe.has_shared) {
                results.push_back(probe_group(static_cast<int>(bi), "shared_ffn", [&](int r) {
                    auto& m = ranks_[r].blocks[bi].moe;
                    return std::vector<DeviceMatrix*>{&m.shared_w1, &m.shared_w2};
                }, bseed + 30, false, false));
            }
        }
        if ((bi + 1) % 4 == 0 || bi + 1 == cfg_.blocks.size()) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  Block %2zu/%zu (%5.1fs) probed (%zu entries)\n",
                   bi + 1, cfg_.blocks.size(), sec, results.size());
            fflush(stdout);
        }
    }
    return results;
}

void Mistral5Engine::distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                                        int epochs, float lr) {
    namespace fs = std::filesystem;
    size_t fsz = fs::file_size(roq_path);
    int use_tp = (fsz < 24ULL * 1024 * 1024 * 1024) ? 1 : 2;
    load_roq(roq_path, use_tp, KVCodec::BF16, 1024, 512);
    ROQ_HIP_CHECK(hipSetDevice(0));

    const int B_cnt = static_cast<int>(cfg_.blocks.size());
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;

    // Upload AoS lm_head ("output.weight") onto GPU 0 (or pinned mapped if tight VRAM on 422B!)
    RoqReader rd(roq_path);
    const TensorEntry* te_lm = rd.find_tensor("output.weight");
    if (!te_lm) throw std::runtime_error("Mistral5Engine::distill_row_scales: missing output.weight");
    Codec lm_codec = static_cast<Codec>(te_lm->codec);
    uint32_t lm_seed = te_lm->hadamard_seed;
    size_t free_b = 0, tot_b = 0;
    ROQ_HIP_CHECK(hipMemGetInfo(&free_b, &tot_b));
    bool use_pinned_scratch = (free_b < 5ULL * 1024 * 1024 * 1024);
    auto alloc_buf = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (use_pinned_scratch) ROQ_HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocMapped));
        else ROQ_HIP_CHECK(hipMalloc(&p, bytes));
        return p;
    };
    auto free_buf = [&](void* p) {
        if (!p) return;
        if (use_pinned_scratch) (void)hipHostFree(p);
        else (void)hipFree(p);
    };

    void* d_lm_aos = alloc_buf(te_lm->data_bytes);
    ROQ_HIP_CHECK(hipMemcpy(d_lm_aos, rd.tensor_ptr(*te_lm), te_lm->data_bytes, hipMemcpyHostToDevice));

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

    struct ParamGroup {
        std::string name;
        float* d_s_r0 = nullptr;
        float* d_s_r1 = nullptr;
        float* d_s0 = nullptr;
        float* d_g = nullptr;
        float* d_m1 = nullptr;
        float* d_m2 = nullptr;
        int N = 0;
        float alpha = 1.0f;
        std::vector<float> best_host;
    };
    std::vector<ParamGroup> params;
    auto add_param = [&](const std::string& name, DeviceMatrix& m0, DeviceMatrix* m1, float alpha) -> int {
        if (!m0.d_ptr || row_scales_padded_bytes(m0.rows, m0.codec) == 0 || m0.rows != H) return -1;
        ParamGroup pg;
        pg.name = name;
        pg.N = m0.rows;
        pg.alpha = alpha;
        pg.d_s_r0 = static_cast<float*>(m0.d_ptr);
        pg.d_s_r1 = (use_tp == 2 && m1 && m1->d_ptr) ? static_cast<float*>(m1->d_ptr) : nullptr;
        ROQ_HIP_CHECK(hipMalloc(&pg.d_s0, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_g,  pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m1, pg.N * 4));
        ROQ_HIP_CHECK(hipMalloc(&pg.d_m2, pg.N * 4));
        ROQ_HIP_CHECK(hipMemcpy(pg.d_s0, pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToDevice));
        ROQ_HIP_CHECK(hipMemset(pg.d_g,  0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m1, 0, pg.N * 4));
        ROQ_HIP_CHECK(hipMemset(pg.d_m2, 0, pg.N * 4));
        pg.best_host.resize(pg.N);
        ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToHost));
        int idx = static_cast<int>(params.size());
        params.push_back(std::move(pg));
        return idx;
    };

    const float* frd = ranks_[0].final_rd;
    auto wide_alpha = [&](const float ww[3]) -> float {
        float a = ww[0] * frd[0] + ww[1] * frd[1] + ww[2] * frd[2];
        return (std::fabs(a) > 1e-4f) ? a : 0.5f;
    };

    std::vector<int> idx_m(B_cnt, -1), idx_f(B_cnt, -1), idx_s(B_cnt, -1);
    for (int bi = 0; bi < B_cnt; ++bi) {
        auto& b0 = ranks_[0].blocks[bi];
        auto* b1 = (use_tp == 2) ? &ranks_[1].blocks[bi] : nullptr;
        std::string mp = "layers." + std::to_string(b0.spec.mixer_sub);
        float am = wide_alpha(b0.attn_ws.ww);
        if (b0.spec.mixer == M5MixerKind::GDP) {
            idx_m[bi] = add_param(mp + ".attention.wo.weight", b0.gdp.wo, b1 ? &b1->gdp.wo : nullptr, am);
        } else {
            idx_m[bi] = add_param(mp + ".attention.wo.weight", b0.dsa.wo, b1 ? &b1->dsa.wo : nullptr, am);
        }
        if (b0.spec.ffn == M5FfnKind::DENSE) {
            std::string fp = "layers." + std::to_string(b0.spec.ffn_sub);
            idx_f[bi] = add_param(fp + ".ffn.ffn.w2.weight", b0.dense.w2, b1 ? &b1->dense.w2 : nullptr, wide_alpha(b0.ffn_ws.ww));
        } else if (b0.spec.ffn == M5FfnKind::MOE) {
            std::string fp = "layers." + std::to_string(b0.spec.ffn_sub);
            float af = wide_alpha(b0.ffn_ws.ww);
            idx_f[bi] = add_param(fp + ".routed_expert_up_proj.weight", b0.moe.up_proj, b1 ? &b1->moe.up_proj : nullptr, af);
            if (b0.moe.has_shared) {
                idx_s[bi] = add_param(fp + ".shared_experts.w2.weight", b0.moe.shared_w2, b1 ? &b1->moe.shared_w2 : nullptr, af);
            }
        }
    }

    const int MAX_RESP = (H >= 5000) ? 128 : 256;
    std::vector<float*> d_save_m(B_cnt, nullptr), d_save_f(B_cnt, nullptr), d_save_s(B_cnt, nullptr);
    for (int bi = 0; bi < B_cnt; ++bi) {
        if (idx_m[bi] >= 0) d_save_m[bi] = static_cast<float*>(alloc_buf(static_cast<size_t>(MAX_RESP) * H * 4));
        if (idx_f[bi] >= 0) d_save_f[bi] = static_cast<float*>(alloc_buf(static_cast<size_t>(MAX_RESP) * H * 4));
        if (idx_s[bi] >= 0) d_save_s[bi] = static_cast<float*>(alloc_buf(static_cast<size_t>(MAX_RESP) * H * 4));
    }
    float* d_logits_raw = static_cast<float*>(alloc_buf(static_cast<size_t>(MAX_RESP) * V * 4));
    float* d_dz_raw     = static_cast<float*>(alloc_buf(static_cast<size_t>(MAX_RESP) * V * 4));
    float* d_dh_norm    = static_cast<float*>(alloc_buf(static_cast<size_t>(MAX_RESP) * H * 4));
    TopKLogitTarget* d_targets = static_cast<TopKLogitTarget*>(alloc_buf(static_cast<size_t>(MAX_RESP) * sizeof(TopKLogitTarget)));

    printf("[Mistral5-Distill] Loaded %s (TP=%d, %zu tunable tensors, pinned=%d) | train=%zu, val=%zu | epochs=%d, lr=%.2e\n",
           roq_path.c_str(), use_tp, params.size(), use_pinned_scratch ? 1 : 0,
           train_ids.size(), val_ids.size(), epochs, lr);
    fflush(stdout);

    auto state_up = create_sequence_state(1024, KVCodec::BF16);
    std::vector<float> h_logits;

    auto run_seq = [&](size_t si, bool do_backward, float rev_w, float loss_scale) -> std::pair<double, int> {
        const auto& seq = bundle.seqs[si];
        int feed_len = static_cast<int>(seq.tokens.size()) - 1;
        int p0 = static_cast<int>(seq.prompt_len) - 1;
        int T_resp = std::min(MAX_RESP, std::min(feed_len - p0, static_cast<int>(seq.targets.size())));
        if (T_resp <= 0 || feed_len > 512) return {0.0, 0};

        state_up->reset_state();
        M5DistillCapture cap{p0, T_resp, &d_save_m, &d_save_f, &d_save_s};
        distill_cap_ = do_backward ? &cap : nullptr;
        std::vector<int32_t> chunk(seq.tokens.begin(), seq.tokens.begin() + feed_len);
        forward(chunk, *state_up, h_logits, true);
        distill_cap_ = nullptr;

        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpy(d_logits_raw, h_logits.data() + static_cast<size_t>(p0) * V,
                                static_cast<size_t>(T_resp) * V * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_targets, seq.targets.data(), T_resp * sizeof(TopKLogitTarget), hipMemcpyHostToDevice));

        double kl = launch_top64_dyn_kl_grad_gpu(
            d_logits_raw, d_targets, nullptr, d_dz_raw, nullptr,
            T_resp, V, 1.0f, 0.0f, rev_w, do_backward ? loss_scale : 0.0f, 0);

        if (do_backward) {
            run_lm_head_bwd_full_aos(d_dz_raw, d_lm_aos, lm_codec, lm_seed, d_dh_norm, T_resp, V, H);
            for (int bi = 0; bi < B_cnt; ++bi) {
                if (idx_m[bi] >= 0) {
                    auto& pg = params[idx_m[bi]];
                    launch_linear_rowscale_bwd_gpu(d_save_m[bi], pg.d_s_r0, d_dh_norm, pg.d_g, T_resp, H, pg.alpha, 0);
                }
                if (idx_f[bi] >= 0) {
                    auto& pg = params[idx_f[bi]];
                    launch_linear_rowscale_bwd_gpu(d_save_f[bi], pg.d_s_r0, d_dh_norm, pg.d_g, T_resp, H, pg.alpha, 0);
                }
                if (idx_s[bi] >= 0) {
                    auto& pg = params[idx_s[bi]];
                    launch_linear_rowscale_bwd_gpu(d_save_s[bi], pg.d_s_r0, d_dh_norm, pg.d_g, T_resp, H, pg.alpha, 0);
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
    printf("[Mistral5-Distill] Epoch 0 (init) | Val Top-64 KL = %.6f\n", val_init);
    fflush(stdout);

    int adam_step = 0;
    constexpr int BATCH_SEQS = 4;
    const int total_steps = std::max(1, epochs * static_cast<int>((train_ids.size() + BATCH_SEQS - 1) / BATCH_SEQS));
    std::vector<float> h_sync(H);

    for (int ep = 0; ep < epochs; ++ep) {
        float rev_w = (ep == 0) ? 0.0f : ((ep == 1) ? 0.25f : 0.50f);
        double ep_kl = 0.0; int ep_toks = 0;
        for (size_t bi = 0; bi < train_ids.size(); bi += BATCH_SEQS) {
            ROQ_HIP_CHECK(hipSetDevice(0));
            for (auto& pg : params) ROQ_HIP_CHECK(hipMemset(pg.d_g, 0, pg.N * 4));
            int batch_toks = 0;
            size_t b_end = std::min(train_ids.size(), bi + BATCH_SEQS);
            for (size_t j = bi; j < b_end; ++j)
                batch_toks += std::min(MAX_RESP, static_cast<int>(bundle.seqs[train_ids[j]].targets.size()));
            float lscale = 1.0f / static_cast<float>(std::max(1, batch_toks));
            for (size_t j = bi; j < b_end; ++j) {
                auto [k, nt] = run_seq(train_ids[j], true, rev_w, lscale);
                ep_kl += k; ep_toks += nt;
            }
            ++adam_step;
            float cos_lr = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * (adam_step - 1) / total_steps)));
            for (auto& pg : params) {
                launch_adam_rowscale_update_gpu(pg.d_s_r0, pg.d_s0, pg.d_g, pg.d_m1, pg.d_m2, pg.N, cos_lr, adam_step, 0);
                if (pg.d_s_r1) {
                    ROQ_HIP_CHECK(hipSetDevice(0));
                    ROQ_HIP_CHECK(hipMemcpy(h_sync.data(), pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToHost));
                    ROQ_HIP_CHECK(hipSetDevice(1));
                    ROQ_HIP_CHECK(hipMemcpy(pg.d_s_r1, h_sync.data(), pg.N * 4, hipMemcpyHostToDevice));
                }
            }
        }
        double val_kl = eval_set(val_ids);
        double tr_kl = (ep_toks > 0) ? (ep_kl / ep_toks) : 0.0;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool improved = (val_kl < best_val);
        if (improved) {
            best_val = val_kl;
            ROQ_HIP_CHECK(hipSetDevice(0));
            for (auto& pg : params) ROQ_HIP_CHECK(hipMemcpy(pg.best_host.data(), pg.d_s_r0, pg.N * 4, hipMemcpyDeviceToHost));
        }
        printf("[Mistral5-Distill] Epoch %d/%d (rev_w=%.2f, %.1fs) | Train KL = %.6f | Val KL = %.6f (%+.2f%%)%s\n",
               ep + 1, epochs, rev_w, sec, tr_kl, val_kl,
               100.0 * (val_kl - val_init) / std::max(val_init, 1e-9), improved ? " [BEST]" : "");
        fflush(stdout);
    }

    ROQ_HIP_CHECK(hipSetDevice(0));
    free_buf(d_lm_aos);
    for (int bi = 0; bi < B_cnt; ++bi) { free_buf(d_save_m[bi]); free_buf(d_save_f[bi]); free_buf(d_save_s[bi]); }
    free_buf(d_logits_raw); free_buf(d_dz_raw); free_buf(d_dh_norm); free_buf(d_targets);
    for (auto& pg : params) {
        (void)hipFree(pg.d_s0); (void)hipFree(pg.d_g); (void)hipFree(pg.d_m1); (void)hipFree(pg.d_m2);
    }

    if (best_val < val_init) {
        std::vector<std::pair<std::string, std::vector<float>>> patches;
        patches.reserve(params.size());
        for (auto& pg : params) patches.emplace_back(pg.name, std::move(pg.best_host));
        patch_roq_row_scales(roq_path, patches);
        printf("[Mistral5-Distill] Patched %zu tensors' FP32 row_scales in-place in %s! Val KL: %.6f -> %.6f (-%.2f%%, 0 extra bytes!)\n",
               patches.size(), roq_path.c_str(), val_init, best_val,
               100.0 * (1.0 - best_val / std::max(val_init, 1e-9)));
    } else {
        printf("[Mistral5-Distill] No val improvement over init (%.6f) — kept original row_scales.\n", val_init);
    }
    fflush(stdout);
}

} // namespace roq
