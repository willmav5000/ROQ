// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hy_v4_flash_runtime.h"
#include "roq/engine_common.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace roq {

namespace {

void allreduce_chunked(DualR9700Comm& comm, int r, float* d_ptr, int64_t total_elems, hipStream_t s) {
    int64_t off = 0;
    int64_t max_c = comm.max_elems;
    while (off < total_elems) {
        int chunk = static_cast<int>(std::min<int64_t>(max_c, total_elems - off));
        comm.allreduce_sum(r, d_ptr + off, chunk, s);
        off += chunk;
    }
}

int pick_ix_bucket(int own_group) {
    static constexpr int kBuckets[] = {1024, 4096, 16384, 65536, 262144};
    for (int b : kBuckets) {
        if (own_group + 64 <= b) return b;
    }
    return 262144;
}

bool hy4_graphs_enabled() {
    const char* env = std::getenv("ROQ_GRAPH");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

void build_ngram_window(const std::vector<int32_t>& history, int start_pos, int T,
                        int ngram_size, int32_t pad_id,
                        int32_t image_tok, int32_t video_tok,
                        std::vector<int32_t>& out_ngrams,
                        std::vector<uint8_t>& out_mask) {
    out_ngrams.resize(static_cast<size_t>(T) * ngram_size);
    out_mask.resize(T);
    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        int32_t cur = history[pos];
        out_mask[t] = (cur != image_tok && cur != video_tok && cur != pad_id) ? 1u : 0u;
        for (int off = 0; off < ngram_size; ++off) {
            out_ngrams[static_cast<size_t>(t) * ngram_size + off] =
                (pos >= off) ? history[pos - off] : pad_id;
        }
    }
}

} // namespace

void HyV4FlashEngine::destroy_decode_graphs() {
    if (!graph_cache_.valid) return;
    for (int r = 0; r < tp_size_; ++r) {
        (void)hipSetDevice(r);
        if (graph_cache_.exec[r])  { (void)hipGraphExecDestroy(graph_cache_.exec[r]);  graph_cache_.exec[r]  = nullptr; }
        if (graph_cache_.graph[r]) { (void)hipGraphDestroy(graph_cache_.graph[r]);     graph_cache_.graph[r] = nullptr; }
    }
    graph_cache_.valid = false;
    graph_cache_.bound_state = nullptr;
    graph_cache_.bound_kv_cap = 0;
    graph_cache_.bound_ix_bucket = 0;
}

void HyV4FlashEngine::run_linear(int r, const DeviceMatrix& mat, const float* d_in, float* d_out,
                                 int T, bool accumulate) {
    hipStream_t s = ranks_[r].stream;
    if (is_ft_codec(mat.codec)) {
        launch_roq_ft_linear(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols, mat.codec, s,
                             accumulate, mat.hadamard_seed, mat.out_fwht_seed);
    } else if (mat.codec == Codec::BF16) {
        launch_bf16_linear(d_in, static_cast<const uint16_t*>(mat.d_ptr), d_out,
                           T, mat.rows, mat.cols, s, accumulate);
    } else if (mat.codec == Codec::ROQ_FP8M) {
        if (T >= 16) {
            launch_roq_gemm_wmma(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                                 mat.codec, dev_cb_[r], s, accumulate, mat.is_soa);
        } else {
            launch_roq_gemv(d_in, mat.d_ptr, d_out, T, mat.rows, mat.cols,
                            mat.codec, dev_cb_[r], s, accumulate, 0, 0.0f, mat.is_soa);
        }
    } else {
        throw std::runtime_error(std::string("Hy4.1 unsupported linear codec: ") + codec_name(mat.codec));
    }
}

void HyV4FlashEngine::run_linear_reuse(int r, const float* d_in, int T, int num_projs,
                                       const DeviceMatrix* const* mats, float* const* d_outs) {
    if (num_projs <= 0 || T <= 0) return;
    bool can_reuse = (num_projs >= 2) && is_ft_codec(mats[0]->codec);
    const uint32_t seed0 = mats[0]->hadamard_seed;
    const int K0 = mats[0]->cols;
    for (int i = 1; i < num_projs && can_reuse; ++i) {
        if (!is_ft_codec(mats[i]->codec) || mats[i]->hadamard_seed != seed0 || mats[i]->cols != K0) {
            can_reuse = false;
        }
    }
    if (can_reuse) {
        const void* ws[4];
        int ns[4];
        Codec cs[4];
        uint32_t os[4];
        for (int i = 0; i < num_projs; ++i) {
            ws[i] = mats[i]->d_ptr;
            ns[i] = mats[i]->rows;
            cs[i] = mats[i]->codec;
            os[i] = mats[i]->out_fwht_seed;
        }
        launch_roq_ft_linear_reuse(d_in, T, K0, seed0, num_projs, ws, d_outs, ns, cs, os, ranks_[r].stream);
        return;
    }
    for (int i = 0; i < num_projs; ++i) {
        run_linear(r, *mats[i], d_in, d_outs[i], T, false);
    }
}

// ============================================================================
// Prefill / Eager Chunk Forward (T >= 1, supports text & 3D MRoPE multimodal)
// ============================================================================

void HyV4FlashEngine::run_prefill_chunk(const std::vector<int32_t>& tokens,
                                        HyV4FlashSequenceState& st,
                                        const std::vector<int32_t>* opt_pos3,
                                        const std::vector<float>* opt_vis_embeds,
                                        const std::vector<int32_t>* opt_vis_tok_idxs,
                                        bool compute_all_logits,
                                        std::vector<float>* out_logits) {
    const int T = static_cast<int>(tokens.size());
    if (T <= 0) return;
    const int start_pos = st.cur_pos;
    if (!st.ensure_capacity(start_pos + T)) {
        throw std::runtime_error("Hy4.1 sequence exceeded max_ctx=" + std::to_string(st.max_ctx));
    }

    // Update token history for exact Engram n-grams
    st.tok_history.resize(start_pos + T);
    for (int t = 0; t < T; ++t) st.tok_history[start_pos + t] = tokens[t];

    std::vector<int32_t> ng_ids;
    std::vector<uint8_t> ple_mask;
    build_ngram_window(st.tok_history, start_pos, T, cfg_.engram_max_ngram_size,
                       cfg_.engram_pad_id, cfg_.image_token_id, cfg_.video_token_id,
                       ng_ids, ple_mask);

    // Precompute Engram host lookups for all 4 slots (0 VRAM, ~40us/tok)
    const int engram_dim = cfg_.engram_total_dim(); // 1536
    std::vector<std::vector<float>> engram_vals(engram_tables_.size());
    for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
        engram_vals[s_idx].resize(static_cast<size_t>(T) * engram_dim);
        engram_tables_[s_idx].lookup_rows(ng_ids.data(), T, engram_vals[s_idx].data());
    }

    const int H = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int K_top = cfg_.num_experts_per_tok;
    const int H_lat = cfg_.moe_hidden_size;
    const int I_moe = cfg_.moe_intermediate_size;
    const int local_E = cfg_.n_routed_experts / tp_size_;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));
    const int max_g_needed = std::max(1, ((start_pos + T) >> 2) + 8);
    const bool do_trace = (std::getenv("ROQ_HY4_TRACE") != nullptr);

    // Optional visual embeddings upload on each rank
    float* d_vis_emb[2] = {nullptr, nullptr};
    int32_t* d_vis_idx[2] = {nullptr, nullptr};
    int n_vis = (opt_vis_tok_idxs != nullptr) ? static_cast<int>(opt_vis_tok_idxs->size()) : 0;
    if (n_vis > 0 && opt_vis_embeds != nullptr) {
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMalloc(&d_vis_emb[r], opt_vis_embeds->size() * sizeof(float)));
            ROQ_HIP_CHECK(hipMemcpy(d_vis_emb[r], opt_vis_embeds->data(),
                                    opt_vis_embeds->size() * sizeof(float), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&d_vis_idx[r], opt_vis_tok_idxs->size() * sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemcpy(d_vis_idx[r], opt_vis_tok_idxs->data(),
                                    opt_vis_tok_idxs->size() * sizeof(int32_t), hipMemcpyHostToDevice));
        }
    }

    auto run_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& rk = ranks_[r];
        auto& sc = rk.scratch;
        hipStream_t s = rk.stream;

        sc.ensure_ix_scores(T, max_g_needed, r);

        // 1. Upload tokens, ple_mask, optional 3D pos_ids -> embed -> [T, 4, H]
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, tokens.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_ple_mask, ple_mask.data(), T, hipMemcpyHostToDevice, s));
        const int32_t* d_pos3_ptr = nullptr;
        if (opt_pos3 != nullptr) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos3, opt_pos3->data(), 3 * T * sizeof(int32_t), hipMemcpyHostToDevice, s));
            d_pos3_ptr = sc.d_pos3;
        }
        int rope_start = start_pos + st.rope_delta;

        launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                   sc.d_tokens, sc.d_hc_streams, T, H, hc, s);
        if (n_vis > 0) {
            launch_mm_scatter_embeds(sc.d_hc_streams, d_vis_emb[r], d_vis_idx[r], n_vis, H, hc, s);
        }

        // 2. 42 Decoder Layers
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = rk.layers[l];

            // 2a. Optional Engram N-Gram Residual (layers 1, 11, 21, 31)
            if (lw.engram.present && lw.engram.engram_slot < static_cast<int>(engram_vals.size())) {
                const auto& ev = engram_vals[lw.engram.engram_slot];
                float* pin_dst = sc.h_engram_pin + static_cast<size_t>(lw.engram.engram_slot) * sc.max_tokens * engram_dim;
                std::memcpy(pin_dst, ev.data(), ev.size() * sizeof(float));
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_raw, pin_dst, ev.size() * sizeof(float), hipMemcpyHostToDevice, s));
                launch_hy4_engram_head_norm(sc.d_engram_raw, lw.engram.d_head_norms, sc.d_engram_norm,
                                            T, cfg_.engram_num_heads(), cfg_.engram_head_dim(), cfg_.rms_norm_eps, s);
                {
                    const DeviceMatrix* ems[2] = {&lw.engram.key_projs_cat, &lw.engram.value_proj};
                    float* eos[2]              = {sc.d_engram_keys, sc.d_engram_val};
                    run_linear_reuse(r, sc.d_engram_norm, T, 2, ems, eos);
                }
                launch_hy4_add_bias_inplace(sc.d_engram_keys, lw.engram.d_key_bias_cat, T, hc * H, s);
                launch_hy4_add_bias_inplace(sc.d_engram_val, lw.engram.d_value_bias, T, H, s);
                launch_hy4_engram_gate_add(sc.d_hc_streams, sc.d_engram_keys, sc.d_engram_val,
                                           lw.engram.d_norm_key, lw.engram.d_norm_query,
                                           lw.engram.d_pre_gamma, lw.engram.d_hc_scales,
                                           sc.d_ple_mask, T, H, hc, cfg_.rms_norm_eps, s);
            }

            // 2b. Attention iHC Pre + input_layernorm
            launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_attn_fn, lw.d_hc_attn_base, lw.d_hc_attn_scale,
                               lw.d_input_norm, sc.d_hc_post, sc.d_x_sub,
                               T, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s);

            // 2c. Gated MLA Projections: gate_proj, q_a_proj, kv_a_proj (fused input-FWHT reuse!)
            {
                const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
                float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
                run_linear_reuse(r, sc.d_x_sub, T, 3, ams, aos);
            }
            launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, T, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
            run_linear(r, lw.q_b_proj,  sc.d_q_resid, sc.d_q_full, T, false);
            launch_hy4_split_q_nope_rot(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                        T, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, s);

            launch_hy4_split_kv_pass_rot(sc.d_kv_raw, sc.d_ckv, sc.d_krot,
                                         T, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, s);
            launch_hy4_rmsnorm(sc.d_ckv, lw.d_kv_a_norm, sc.d_ckv, T, cfg_.kv_lora_rank, cfg_.rms_norm_eps, s);

            // Interleaved 3D MRoPE on q_rot [T, loc_h, 64] and k_rot [T, 1, 64]
            float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
            launch_hy4_mrope_interleaved(sc.d_q_rot, T, lw.local_heads, cfg_.qk_rope_head_dim, cfg_.qk_rope_head_dim,
                                         theta, rope_start, d_pos3_ptr, nullptr, s);
            launch_hy4_mrope_interleaved(sc.d_krot,  T, 1, cfg_.qk_rope_head_dim, cfg_.qk_rope_head_dim,
                                         theta, rope_start, d_pos3_ptr, nullptr, s);

            // Store compressed latent (c_kv, k_rot) into SWA ring (1024 slots) or DSA dynamic cache
            Hy4LatentKVCache& kv_cache = lw.is_swa ? st.ranks[r].swa_kv[lw.swa_slot]
                                                   : st.ranks[r].dsa_kv[lw.dsa_slot];
            launch_hy4_kv_latent_write(sc.d_ckv, sc.d_krot, kv_cache, T, start_pos, nullptr, s);

            // 2d. Compressed Lightning Indexer (12 DSA layers)
            const int32_t* topk_ptr = nullptr;
            if (!lw.is_swa) {
                auto& ix_cache = st.ranks[r].ix_k[lw.dsa_slot];
                run_linear(r, lw.ix_wq_b, sc.d_q_resid, sc.d_ix_q, T, false);
                launch_hy4_mrope_interleaved(sc.d_ix_q, T, cfg_.index_n_heads, cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                             cfg_.rope_theta_dsa, rope_start, d_pos3_ptr, nullptr, s);
                run_linear(r, lw.ix_wk, sc.d_x_sub, sc.d_ix_k, T, false);
                launch_hy4_rmsnorm(sc.d_ix_k, lw.d_ix_tok_k_norm, sc.d_ix_k, T, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
                launch_hy4_indexer_pool_and_store(sc.d_ix_k, lw.d_ix_w_val, lw.d_ix_w_gate,
                                                  lw.d_ix_pos_bias, lw.d_ix_key_norm, ix_cache,
                                                  T, start_pos, d_pos3_ptr, nullptr,
                                                  cfg_.rope_theta_dsa, cfg_.rms_norm_eps, s, st.rope_delta);
                run_linear(r, lw.ix_head_w_proj, sc.d_x_sub, sc.d_ix_w, T, false);
                launch_hy4_indexer_score_and_select(sc.d_ix_q, sc.d_ix_w, ix_cache,
                                                    sc.d_ix_scores, sc.d_topk_tokens,
                                                    T, start_pos, nullptr,
                                                    cfg_.index_n_heads, cfg_.index_head_dim,
                                                    cfg_.index_topk, sc.ix_scores_cap, s);
                topk_ptr = sc.d_topk_tokens;
            }

            // 2e. Absorbed MLA Attention + Sinks + W_UV Expansion + Sigmoid Output Gate + O-Proj + AllReduce
            launch_hy4_mla_absorb_q(sc.d_q_nope, lw.d_w_uk_t, lw.kv_b_codec, sc.d_q_abs,
                                    T, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
            launch_hy4_mla_absorbed_attn(sc.d_q_abs, sc.d_q_rot, lw.d_sinks, kv_cache,
                                         topk_ptr, cfg_.index_topk, sc.d_o_lat,
                                         (T == 1) ? sc.d_mla_split : nullptr,
                                         T, start_pos, nullptr, lw.local_heads, cfg_.kv_lora_rank,
                                         cfg_.qk_rope_head_dim, cfg_.sliding_window, attn_scale, s);
            launch_hy4_mla_expand_o_gated(sc.d_o_lat, lw.d_w_uv, lw.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                          T, lw.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
            run_linear(r, lw.o_proj, sc.d_attn_out, sc.d_sub_out, T, false);
            if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);

            // Attention Sandwich Norm (`post_proj_norm`) + iHC Post Residual Add
            launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                    T, H, hc, cfg_.rms_norm_eps, s);

            // 2f. MLP / LatentMoE iHC Pre + post_attention_layernorm
            launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                               lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                               T, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s);

            if (!lw.is_moe) {
                // Layer 0 Dense SwiGLU (13824, NO clamp!) — fused input-FWHT reuse across gate & up!
                const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
                float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
                run_linear_reuse(r, sc.d_x_sub, T, 2, dms, dos);
                launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                  static_cast<int64_t>(T) * lw.dense_gate.rows, s);
                run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, T, false);
                if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
            } else {
                // Layers 1..41 LatentMoE (512E, top-16, H_lat=1536, I=1536, clamped SwiGLU limit=10.0)
                launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                         lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                         T, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
                // Fused input-FWHT reuse across pre_expert_proj, shared_gate, and shared_up!
                {
                    const DeviceMatrix* mms[3] = {&lw.pre_expert_proj, &lw.shared_gate, &lw.shared_up};
                    float* mos[3]              = {sc.d_routed_in, sc.d_dense_g, sc.d_dense_u};
                    run_linear_reuse(r, sc.d_x_sub, T, 3, mms, mos);
                }

                const int e0 = r * local_E;
                if (lw.is_bf16_staged) {
                    // --bf16-ref mode: stage ONLY active local experts via pinned host bounce buffer!
                    size_t ids_b = static_cast<size_t>(T) * K_top * sizeof(int32_t);
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.h_st_pin, sc.d_router_ids, ids_b, hipMemcpyDeviceToHost, s));
                    ROQ_HIP_CHECK(hipStreamSynchronize(s));
                    std::vector<int32_t> h_ids(static_cast<size_t>(T) * K_top);
                    std::memcpy(h_ids.data(), sc.h_st_pin, ids_b);

                    std::unordered_map<int, int> act_map;
                    std::vector<int> act_list;
                    std::vector<int32_t> remapped(h_ids.size(), -1);
                    for (size_t i = 0; i < h_ids.size(); ++i) {
                        int ge = h_ids[i];
                        if (ge >= e0 && ge < e0 + local_E) {
                            auto it = act_map.find(ge);
                            if (it == act_map.end()) {
                                int slot = static_cast<int>(act_list.size());
                                act_map[ge] = slot;
                                act_list.push_back(ge);
                                remapped[i] = slot;
                            } else {
                                remapped[i] = it->second;
                            }
                        }
                    }

                    ROQ_HIP_CHECK(hipMemsetAsync(sc.d_routed_out, 0, static_cast<size_t>(T) * H_lat * 4, s));
                    size_t w13_elems = static_cast<size_t>(2 * I_moe) * H_lat;
                    size_t w2_elems  = static_cast<size_t>(H_lat) * I_moe;
                    size_t w13_b = w13_elems * 2;
                    size_t w2_b  = w2_elems * 2;

                    for (size_t b0 = 0; b0 < act_list.size(); b0 += Hy4ScratchGPU::kMaxStageExperts) {
                        int bcnt = static_cast<int>(std::min<size_t>(Hy4ScratchGPU::kMaxStageExperts, act_list.size() - b0));
                        uint8_t* pin_w13 = sc.h_st_pin;
                        uint8_t* pin_w2  = sc.h_st_pin + static_cast<size_t>(bcnt) * w13_b;
                        for (int si = 0; si < bcnt; ++si) {
                            int ge = act_list[b0 + si];
                            std::memcpy(pin_w13 + si * w13_b, lw.h_bf16_w13_src + static_cast<size_t>(ge) * w13_elems, w13_b);
                            std::memcpy(pin_w2  + si * w2_b,  lw.h_bf16_w2_src  + static_cast<size_t>(ge) * w2_elems,  w2_b);
                        }
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w13, pin_w13, static_cast<size_t>(bcnt) * w13_b, hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w2,  pin_w2,  static_cast<size_t>(bcnt) * w2_b,  hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipStreamSynchronize(s));

                        std::vector<int32_t> batch_ids(h_ids.size(), -1);
                        for (size_t i = 0; i < h_ids.size(); ++i) {
                            int rm = remapped[i];
                            if (rm >= static_cast<int>(b0) && rm < static_cast<int>(b0 + bcnt)) {
                                batch_ids[i] = rm - static_cast<int>(b0);
                            }
                        }
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_remap, batch_ids.data(), ids_b, hipMemcpyHostToDevice, s));
                        float* dst_p = (b0 == 0) ? sc.d_routed_out : sc.d_engram_raw; // reuse unused d_engram_raw [T, 1536]
                        launch_hy4_bf16_moe_forward(sc.d_routed_in, sc.d_st_remap, sc.d_router_w,
                                                    sc.d_st_w13, sc.d_st_w2, dst_p, sc.d_moe_mid,
                                                    T, K_top, H_lat, I_moe, cfg_.swiglu_limit, s);
                        if (b0 > 0) launch_hy4_vec_add_inplace(sc.d_routed_out, dst_p, static_cast<int64_t>(T) * H_lat, s);
                        ROQ_HIP_CHECK(hipStreamSynchronize(s));
                    }
                } else {
                    // ROQ v4 VRAM / GTT direct GPU LatentMoE kernel!
                    launch_roq_ft_moe_forward(sc.d_routed_in, sc.d_router_ids, sc.d_router_w,
                                              lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                              lw.experts_w13.codec, lw.experts_w2.codec,
                                              lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                              lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                              sc.d_moe_mid, sc.d_routed_out,
                                              T, H_lat, I_moe, H_lat, e0, local_E, K_top,
                                              FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
                }

                // Project local routed latent [T, 1536] -> [T, 3072], add local TP shared expert, then ONE AllReduce!
                run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, T, false);

                launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                  static_cast<int64_t>(T) * lw.shared_gate.rows, s);
                run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_sub_out, T, true); // accumulate!

                if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
            }

            // MLP Sandwich Norm (`post_fc2_norm` / `combine_output_norm`) + iHC Post Residual Add
            launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                    T, H, hc, cfg_.rms_norm_eps, s);

            if (do_trace && r == 0 && (l < 3 || l == 11 || l == 41)) {
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
                std::vector<float> tmp(H);
                ROQ_HIP_CHECK(hipMemcpy(tmp.data(), sc.d_hc_streams + static_cast<size_t>(T - 1) * hc * H,
                                        H * sizeof(float), hipMemcpyDeviceToHost));
                double sq = 0; int nans = 0;
                for (float v : tmp) { if (!std::isfinite(v)) ++nans; else sq += double(v) * v; }
                fprintf(stderr, "[Hy4.1 TRACE L%02d] s0_norm=%.4f nans=%d v0..3=%.4f,%.4f,%.4f,%.4f\n",
                        l, std::sqrt(sq), nans, tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }

        // 3. Final Hyper-Head collapse + model.norm + LM Head (FP32 logits)
        if (out_logits != nullptr) {
            if (compute_all_logits) {
                launch_hy4_hc_head_norm(sc.d_hc_streams, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                                        rk.d_final_norm, sc.d_x_sub, T, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);
                // Compute logits in slices of sc.logits_rows_max
                for (int r0 = 0; r0 < T; r0 += sc.logits_rows_max) {
                    int rc = std::min(sc.logits_rows_max, T - r0);
                    run_linear(r, rk.lm_head, sc.d_x_sub + static_cast<size_t>(r0) * H, sc.d_logits, rc, false);
                    ROQ_HIP_CHECK(hipStreamSynchronize(s));
                    std::vector<float> shard(static_cast<size_t>(rc) * rk.vocab_count);
                    ROQ_HIP_CHECK(hipMemcpy(shard.data(), sc.d_logits, shard.size() * sizeof(float), hipMemcpyDeviceToHost));
                    for (int i = 0; i < rc; ++i) {
                        std::memcpy(out_logits->data() + static_cast<size_t>(r0 + i) * cfg_.vocab_size + rk.vocab_start,
                                    shard.data() + static_cast<size_t>(i) * rk.vocab_count,
                                    static_cast<size_t>(rk.vocab_count) * sizeof(float));
                    }
                }
            } else {
                const float* last_hc = sc.d_hc_streams + static_cast<size_t>(T - 1) * hc * H;
                launch_hy4_hc_head_norm(last_hc, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                                        rk.d_final_norm, sc.d_x_sub, 1, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);
                run_linear(r, rk.lm_head, sc.d_x_sub, sc.d_logits, 1, false);
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
                ROQ_HIP_CHECK(hipMemcpy(out_logits->data() + rk.vocab_start, sc.d_logits,
                                        static_cast<size_t>(rk.vocab_count) * sizeof(float), hipMemcpyDeviceToHost));
            }
        } else {
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        }
    };

    if (out_logits != nullptr) {
        out_logits->resize(static_cast<size_t>(compute_all_logits ? T : 1) * cfg_.vocab_size);
    }

    if (tp_size_ == 2) {
        tp2_runner_.run_both(run_rank);
    } else {
        run_rank(0);
    }

    if (n_vis > 0) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (d_vis_emb[r]) (void)hipFree(d_vis_emb[r]);
            if (d_vis_idx[r]) (void)hipFree(d_vis_idx[r]);
        }
    }

    st.cur_pos += T;
}

// ============================================================================
// Static HIP Graph Recording for T=1 Decode (Zero Launch Overhead on gfx1201!)
// ============================================================================

void HyV4FlashEngine::record_decode_rank(int r, HyV4FlashSequenceState& st, int ix_bucket, bool want_topk) {
    auto& rk = ranks_[r];
    auto& sc = rk.scratch;
    hipStream_t s = rk.stream;
    const int H = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int K_top = cfg_.num_experts_per_tok;
    const int H_lat = cfg_.moe_hidden_size;
    const int I_moe = cfg_.moe_intermediate_size;
    const int local_E = cfg_.n_routed_experts / tp_size_;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));

    const int32_t* d_kv_pos   = sc.d_pos;
    const int32_t* d_rope_pos = sc.d_pos + 1;

    launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                               sc.d_tokens, sc.d_hc_streams, 1, H, hc, s);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = rk.layers[l];

        if (lw.engram.present) {
            int es = lw.engram.engram_slot;
            launch_hy4_engram_head_norm(sc.d_engram_t1_slots[es], lw.engram.d_head_norms, sc.d_engram_norm,
                                        1, cfg_.engram_num_heads(), cfg_.engram_head_dim(), cfg_.rms_norm_eps, s);
            {
                const DeviceMatrix* ems[2] = {&lw.engram.key_projs_cat, &lw.engram.value_proj};
                float* eos[2]              = {sc.d_engram_keys, sc.d_engram_val};
                run_linear_reuse(r, sc.d_engram_norm, 1, 2, ems, eos);
            }
            launch_hy4_add_bias_inplace(sc.d_engram_keys, lw.engram.d_key_bias_cat, 1, hc * H, s);
            launch_hy4_add_bias_inplace(sc.d_engram_val, lw.engram.d_value_bias, 1, H, s);
            launch_hy4_engram_gate_add(sc.d_hc_streams, sc.d_engram_keys, sc.d_engram_val,
                                       lw.engram.d_norm_key, lw.engram.d_norm_query,
                                       lw.engram.d_pre_gamma, lw.engram.d_hc_scales,
                                       sc.d_ple_mask, 1, H, hc, cfg_.rms_norm_eps, s);
        }

        launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_attn_fn, lw.d_hc_attn_base, lw.d_hc_attn_scale,
                           lw.d_input_norm, sc.d_hc_post, sc.d_x_sub,
                           1, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s);

        {
            const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
            float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
            run_linear_reuse(r, sc.d_x_sub, 1, 3, ams, aos);
        }
        launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, 1, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
        run_linear(r, lw.q_b_proj,  sc.d_q_resid, sc.d_q_full, 1, false);
        launch_hy4_split_q_nope_rot(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                    1, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim, s);

        launch_hy4_split_kv_pass_rot(sc.d_kv_raw, sc.d_ckv, sc.d_krot,
                                     1, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim, s);
        launch_hy4_rmsnorm(sc.d_ckv, lw.d_kv_a_norm, sc.d_ckv, 1, cfg_.kv_lora_rank, cfg_.rms_norm_eps, s);

        float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
        launch_hy4_mrope_interleaved(sc.d_q_rot, 1, lw.local_heads, cfg_.qk_rope_head_dim, cfg_.qk_rope_head_dim,
                                     theta, 0, nullptr, d_rope_pos, s);
        launch_hy4_mrope_interleaved(sc.d_krot,  1, 1, cfg_.qk_rope_head_dim, cfg_.qk_rope_head_dim,
                                     theta, 0, nullptr, d_rope_pos, s);

        Hy4LatentKVCache& kv_cache = lw.is_swa ? st.ranks[r].swa_kv[lw.swa_slot]
                                               : st.ranks[r].dsa_kv[lw.dsa_slot];
        launch_hy4_kv_latent_write(sc.d_ckv, sc.d_krot, kv_cache, 1, 0, d_kv_pos, s);

        const int32_t* topk_ptr = nullptr;
        if (!lw.is_swa) {
            auto& ix_cache = st.ranks[r].ix_k[lw.dsa_slot];
            run_linear(r, lw.ix_wq_b, sc.d_q_resid, sc.d_ix_q, 1, false);
            launch_hy4_mrope_interleaved(sc.d_ix_q, 1, cfg_.index_n_heads, cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                         cfg_.rope_theta_dsa, 0, nullptr, d_rope_pos, s);
            run_linear(r, lw.ix_wk, sc.d_x_sub, sc.d_ix_k, 1, false);
            launch_hy4_rmsnorm(sc.d_ix_k, lw.d_ix_tok_k_norm, sc.d_ix_k, 1, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
            launch_hy4_indexer_pool_and_store(sc.d_ix_k, lw.d_ix_w_val, lw.d_ix_w_gate,
                                              lw.d_ix_pos_bias, lw.d_ix_key_norm, ix_cache,
                                              1, 0, nullptr, d_kv_pos,
                                              cfg_.rope_theta_dsa, cfg_.rms_norm_eps, s);
            run_linear(r, lw.ix_head_w_proj, sc.d_x_sub, sc.d_ix_w, 1, false);
            launch_hy4_indexer_score_and_select(sc.d_ix_q, sc.d_ix_w, ix_cache,
                                                sc.d_ix_scores, sc.d_topk_tokens,
                                                1, 0, d_kv_pos,
                                                cfg_.index_n_heads, cfg_.index_head_dim,
                                                cfg_.index_topk, ix_bucket, s);
            topk_ptr = sc.d_topk_tokens;
        }

        launch_hy4_mla_absorb_q(sc.d_q_nope, lw.d_w_uk_t, lw.kv_b_codec, sc.d_q_abs,
                                1, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
        launch_hy4_mla_absorbed_attn(sc.d_q_abs, sc.d_q_rot, lw.d_sinks, kv_cache,
                                     topk_ptr, cfg_.index_topk, sc.d_o_lat, sc.d_mla_split,
                                     1, 0, d_kv_pos, lw.local_heads, cfg_.kv_lora_rank,
                                     cfg_.qk_rope_head_dim, cfg_.sliding_window, attn_scale, s);
        launch_hy4_mla_expand_o_gated(sc.d_o_lat, lw.d_w_uv, lw.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                      1, lw.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
        run_linear(r, lw.o_proj, sc.d_attn_out, sc.d_sub_out, 1, false);
        if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, H, s);

        launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                1, H, hc, cfg_.rms_norm_eps, s);

        launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                           lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                           1, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s);

        if (!lw.is_moe) {
            const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
            float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
            run_linear_reuse(r, sc.d_x_sub, 1, 2, dms, dos);
            launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g, lw.dense_gate.rows, s);
            run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, 1, false);
            if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, H, s);
        } else {
            launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                     lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                     1, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
            {
                const DeviceMatrix* mms[3] = {&lw.pre_expert_proj, &lw.shared_gate, &lw.shared_up};
                float* mos[3]              = {sc.d_routed_in, sc.d_dense_g, sc.d_dense_u};
                run_linear_reuse(r, sc.d_x_sub, 1, 3, mms, mos);
            }
            const int e0 = r * local_E;
            launch_roq_ft_moe_forward(sc.d_routed_in, sc.d_router_ids, sc.d_router_w,
                                      lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                      lw.experts_w13.codec, lw.experts_w2.codec,
                                      lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                      lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                      sc.d_moe_mid, sc.d_routed_out,
                                      1, H_lat, I_moe, H_lat, e0, local_E, K_top,
                                      FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
            run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, 1, false);

            launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g, lw.shared_gate.rows, s);
            run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_sub_out, 1, true);
            if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, H, s);
        }

        launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                1, H, hc, cfg_.rms_norm_eps, s);
    }

    launch_hy4_hc_head_norm(sc.d_hc_streams, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                            rk.d_final_norm, sc.d_x_sub, 1, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);

    if (!want_topk && is_ft_codec(rk.lm_head.codec)) {
        launch_roq_ft_lm_head_argmax(sc.d_x_sub, rk.lm_head.d_ptr, rk.lm_head.codec,
                                     rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                     1, rk.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, s);
    } else {
        run_linear(r, rk.lm_head, sc.d_x_sub, sc.d_logits, 1, false);
        launch_roq_logits_topk_sumexp(sc.d_logits, 1, rk.vocab_count,
                                      1.0f, sc.topk_sc.d_inv_temp,
                                      sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                      sc.topk_sc.d_blk_max, sc.topk_sc.d_blk_sum,
                                      sc.topk_sc.d_out_vals, sc.topk_sc.d_out_idx,
                                      sc.topk_sc.d_out_max, sc.topk_sc.d_out_sum, s);
    }
}

int32_t HyV4FlashEngine::run_decode_step(int32_t token_id, HyV4FlashSequenceState& st,
                                         float temperature, float top_p, uint64_t& rng_state) {
    // Fallback to eager path for --bf16-ref (host-staged experts) or when ROQ_GRAPH=0
    if (bf16_ref_mode_ || !hy4_graphs_enabled()) {
        std::vector<float> logits;
        run_prefill_chunk({token_id}, st, nullptr, nullptr, nullptr, false, &logits);
        std::mt19937 rng(static_cast<uint32_t>(rng_state));
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        return sample_token_logits(logits, temperature, top_p, rng);
    }

    const int pos = st.cur_pos;
    if (!st.ensure_capacity(pos + 1)) {
        throw std::runtime_error("Hy4.1 decode exceeded max_ctx=" + std::to_string(st.max_ctx));
    }

    // Update token history & compute T=1 Engram lookups on host
    st.tok_history.push_back(token_id);
    std::vector<int32_t> ng_ids;
    std::vector<uint8_t> ple_mask;
    build_ngram_window(st.tok_history, pos, 1, cfg_.engram_max_ngram_size,
                       cfg_.engram_pad_id, cfg_.image_token_id, cfg_.video_token_id,
                       ng_ids, ple_mask);

    const int engram_dim = cfg_.engram_total_dim();
    std::vector<float> engram_t1(engram_tables_.size() * engram_dim);
    for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
        engram_tables_[s_idx].lookup_rows(ng_ids.data(), 1, engram_t1.data() + s_idx * engram_dim);
    }

    const int ix_bucket = pick_ix_bucket(pos >> 2);
    const bool want_topk = (temperature > 1e-6f) || !is_ft_codec(ranks_[0].lm_head.codec);

    // Ensure ix_scores buffer is large enough BEFORE graph capture!
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].scratch.ensure_ix_scores(1, ix_bucket, r);
    }

    // Respect ROQ_GRAPH=0 for eager vs Static HIP Graph parity verification
    static const bool use_graph = []() {
        const char* env = std::getenv("ROQ_GRAPH");
        return !(env && env[0] == '0');
    }();

    // Capture or reuse Static HIP Graph (invalidated cleanly on KV-cap, bucket, state, or mode change!)
    bool need_capture = use_graph && (
                        !graph_cache_.valid ||
                        graph_cache_.bound_state != &st ||
                        graph_cache_.bound_kv_cap != st.kv_capacity ||
                        graph_cache_.bound_ix_bucket != ix_bucket ||
                        graph_cache_.want_topk != want_topk);

    int32_t h_pos2[2] = {pos, pos + st.rope_delta};
    float inv_temp = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    auto upload_inputs = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, h_pos2, 2 * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_ple_mask, ple_mask.data(), 1, hipMemcpyHostToDevice, s));
        if (want_topk) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &inv_temp, sizeof(float), hipMemcpyHostToDevice, s));
        }
        for (size_t es = 0; es < engram_tables_.size(); ++es) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_t1_slots[es], engram_t1.data() + es * engram_dim,
                                         engram_dim * sizeof(float), hipMemcpyHostToDevice, s));
        }
    };

    if (need_capture) {
        destroy_decode_graphs();
        for (int r = 0; r < tp_size_; ++r) upload_inputs(r);
        auto capture_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            record_decode_rank(r, st, ix_bucket, want_topk);
            ROQ_HIP_CHECK(hipStreamEndCapture(s, &graph_cache_.graph[r]));
            ROQ_HIP_CHECK(hipGraphInstantiate(&graph_cache_.exec[r], graph_cache_.graph[r], nullptr, nullptr, 0));
        };
        if (tp_size_ == 2) tp2_runner_.run_both(capture_rank);
        else capture_rank(0);
        graph_cache_.valid           = true;
        graph_cache_.bound_state     = &st;
        graph_cache_.bound_kv_cap    = st.kv_capacity;
        graph_cache_.bound_ix_bucket = ix_bucket;
        graph_cache_.want_topk       = want_topk;
    }

    // Launch captured graph (or eager path when ROQ_GRAPH=0) on both GPUs simultaneously (<1us skew via DualRankRunner!)
    float h_max_val[2] = {-1e30f, -1e30f};
    int32_t h_max_idx[2] = {0, 0};
    float shard_max[2] = {0.0f, 0.0f}, shard_sum[2] = {0.0f, 0.0f};
    float shard_vals[2][64]{};
    int32_t shard_idx[2][64]{};

    auto exec_rank = [&](int r) {
        upload_inputs(r);
        hipStream_t s = ranks_[r].stream;
        auto& sc = ranks_[r].scratch;
        if (use_graph) {
            ROQ_HIP_CHECK(hipGraphLaunch(graph_cache_.exec[r], s));
        } else {
            record_decode_rank(r, st, ix_bucket, want_topk);
        }
        if (!want_topk) {
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_val[r], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_max_idx[r], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        } else {
            ROQ_HIP_CHECK(hipMemcpyAsync(&shard_max[r], sc.topk_sc.d_out_max, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&shard_sum[r], sc.topk_sc.d_out_sum, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(shard_vals[r], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(shard_idx[r],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };

    if (tp_size_ == 2) tp2_runner_.run_both(exec_rank);
    else exec_rank(0);

    st.cur_pos = pos + 1;

    if (!want_topk) {
        int best_r = (tp_size_ == 2 && h_max_val[1] > h_max_val[0]) ? 1 : 0;
        return ranks_[best_r].vocab_start + h_max_idx[best_r];
    }

    int v_starts[2] = {ranks_[0].vocab_start, tp_size_ == 2 ? ranks_[1].vocab_start : 0};
    if (temperature <= 1e-6f) {
        int best_r = 0;
        float best_v = shard_vals[0][0];
        if (tp_size_ == 2 && shard_vals[1][0] > best_v) best_r = 1;
        return v_starts[best_r] + shard_idx[best_r][0];
    }
    TopKDist dist;
    build_topk_dist_from_shards(tp_size_, v_starts, shard_max, shard_sum, shard_vals, shard_idx,
                                temperature, top_p, dist, 64);
    std::mt19937 rng(static_cast<uint32_t>(rng_state));
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return sample_from_topk_dist(dist, rng);
}

// ============================================================================
// Public IModelEngine Entry Points
// ============================================================================

void HyV4FlashEngine::forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                              std::vector<float>& out_logits, bool return_all_logits) {
    auto& st = dynamic_cast<HyV4FlashSequenceState&>(state);
    if (tokens.empty()) return;
    if (return_all_logits) {
        out_logits.resize(tokens.size() * cfg_.vocab_size);
        for (size_t off = 0; off < tokens.size(); off += max_prefill_chunk_) {
            size_t len = std::min<size_t>(max_prefill_chunk_, tokens.size() - off);
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + len);
            std::vector<float> sub;
            run_prefill_chunk(chunk, st, nullptr, nullptr, nullptr, true, &sub);
            std::memcpy(out_logits.data() + off * cfg_.vocab_size, sub.data(), sub.size() * sizeof(float));
        }
    } else {
        for (size_t off = 0; off < tokens.size(); off += max_prefill_chunk_) {
            size_t len = std::min<size_t>(max_prefill_chunk_, tokens.size() - off);
            bool last = (off + len == tokens.size());
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + len);
            run_prefill_chunk(chunk, st, nullptr, nullptr, nullptr, false, last ? &out_logits : nullptr);
        }
    }
}

int32_t HyV4FlashEngine::decode_step_greedy(int32_t token_id, ISequenceState& state) {
    auto& st = dynamic_cast<HyV4FlashSequenceState&>(state);
    uint64_t dummy = 42;
    return run_decode_step(token_id, st, 0.0f, 1.0f, dummy);
}

void HyV4FlashEngine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                          std::vector<ISequenceState*>& states,
                                          std::vector<int32_t>& out_next_tokens) {
    out_next_tokens.resize(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        out_next_tokens[i] = decode_step_greedy(tokens[i], *states[i]);
    }
}

std::vector<int32_t> HyV4FlashEngine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                          ISequenceState& state,
                                                          int cached_prefix_len,
                                                          int max_new_tokens,
                                                          float temperature, float top_p,
                                                          bool /*use_mtp*/, int /*mtp_steps*/,
                                                          std::function<void(int32_t)> on_token,
                                                          GenMetrics* out_metrics,
                                                          std::vector<int32_t>* out_fed_tokens,
                                                          int /*checkpoint_pos*/) {
    auto& st = dynamic_cast<HyV4FlashSequenceState&>(state);
    const int n_prompt = static_cast<int>(prompt_ids.size());
    int prefix = std::max(0, std::min(cached_prefix_len, std::min(n_prompt - 1, st.cur_pos)));
    // Align prefix down to kpool=4 boundary so compressed indexer tail is empty,
    // and ensure discarded tokens did not wrap over the 512-token SWA window inside the 1024-slot ring!
    prefix &= ~3;
    if (prefix <= 0 || (st.cur_pos - prefix) > (1024 - cfg_.sliding_window)) {
        prefix = 0;
        st.reset_state();
    } else {
        st.cur_pos = prefix;
        st.tok_history.resize(prefix);
    }

    std::vector<int32_t> to_prefill(prompt_ids.begin() + prefix, prompt_ids.end());
    auto t_pf0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    forward(to_prefill, st, logits, false);
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    uint64_t rng_state = 0x5EED123456789ABCULL;
    std::mt19937 rng0(42);
    int32_t next_tok = sample_token_logits(logits, temperature, top_p, rng0);

    std::vector<int32_t> generated;
    if (out_fed_tokens) *out_fed_tokens = prompt_ids;

    auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
        if (next_tok == cfg_.eos_token_id) break;
        if (step + 1 >= max_new_tokens) break;
        if (out_fed_tokens) out_fed_tokens->push_back(next_tok);
        next_tok = run_decode_step(next_tok, st, temperature, top_p, rng_state);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

    if (out_metrics) {
        out_metrics->prompt_tokens    = n_prompt;
        out_metrics->cached_tokens    = prefix;
        out_metrics->prefill_tokens   = static_cast<int>(to_prefill.size());
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms       = pf_ms;
        out_metrics->decode_ms        = dec_ms;
        out_metrics->prefill_tok_s    = (pf_ms > 1e-6) ? (1000.0 * to_prefill.size() / pf_ms) : 0.0;
        out_metrics->decode_tok_s     = (dec_ms > 1e-6 && generated.size() > 1)
                                            ? (1000.0 * (generated.size() - 1) / dec_ms) : 0.0;
        out_metrics->vram_used_gb     = vram_used_gb();
    }
    return generated;
}

std::vector<int32_t> HyV4FlashEngine::generate(const std::vector<int32_t>& prompt_ids,
                                               int max_new_tokens,
                                               float temperature, float top_p,
                                               bool use_mtp, int mtp_steps,
                                               std::function<void(int32_t)> on_token,
                                               GenMetrics* out_metrics) {
    auto st = create_sequence_state(max_ctx_, kv_codec_);
    return generate_with_state(prompt_ids, *st, 0, max_new_tokens, temperature, top_p,
                               use_mtp, mtp_steps, std::move(on_token), out_metrics);
}

std::vector<int32_t> HyV4FlashEngine::generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                          const std::vector<RgbImage>& images,
                                                          int max_new_tokens,
                                                          float temperature, float top_p,
                                                          bool use_mtp, int mtp_steps,
                                                          std::function<void(int32_t)> on_token,
                                                          GenMetrics* out_metrics) {
    return generate_multimodal_media(prompt_ids, images, {}, max_new_tokens, temperature, top_p,
                                     use_mtp, mtp_steps, std::move(on_token), out_metrics);
}

std::vector<int32_t> HyV4FlashEngine::generate_multimodal_media(const std::vector<int32_t>& prompt_ids,
                                                                const std::vector<RgbImage>& images,
                                                                const std::vector<VideoClip>& videos,
                                                                int max_new_tokens,
                                                                float temperature, float top_p,
                                                                bool use_mtp, int mtp_steps,
                                                                std::function<void(int32_t)> on_token,
                                                                GenMetrics* out_metrics) {
    if (!vision_.is_loaded() || (images.empty() && videos.empty())) {
        return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                        std::move(on_token), out_metrics);
    }

    const int H = cfg_.hidden_size;
    const int M = cfg_.vit_spatial_merge_size;

    struct EncodedMedia {
        std::vector<float> embeds;
        int grid_t = 1, grid_h = 0, grid_w = 0;
        int n_tokens = 0;
    };

    auto t_pf0 = std::chrono::steady_clock::now();
    std::vector<EncodedMedia> enc_imgs(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        vision_.encode_frames({images[i]}, dev_cb_[0], enc_imgs[i].embeds,
                              enc_imgs[i].grid_t, enc_imgs[i].grid_h, enc_imgs[i].grid_w, ranks_[0].stream);
        enc_imgs[i].n_tokens = static_cast<int>(enc_imgs[i].embeds.size() / H);
    }
    std::vector<EncodedMedia> enc_vids(videos.size());
    for (size_t i = 0; i < videos.size(); ++i) {
        vision_.encode_frames(videos[i].frames, dev_cb_[0], enc_vids[i].embeds,
                              enc_vids[i].grid_t, enc_vids[i].grid_h, enc_vids[i].grid_w, ranks_[0].stream);
        enc_vids[i].n_tokens = static_cast<int>(enc_vids[i].embeds.size() / H);
    }

    // Expand image_token_id & video_token_id placeholders + build exact 3D MRoPE positions!
    std::vector<int32_t> expanded;
    std::vector<int32_t> pos_t, pos_h, pos_w;
    std::vector<float>   all_vis_embeds;
    std::vector<int32_t> all_vis_idxs;

    size_t img_i = 0, vid_i = 0;
    int cur_mrope = 0;
    auto push_media = [&](const EncodedMedia& em, int32_t tok_id) {
        int mh = em.grid_h / M;
        int mw = em.grid_w / M;
        int block_span = std::max(mh, mw + 1);
        int max_p = cur_mrope;
        for (int f = 0; f < em.grid_t; ++f) {
            int f_off = f * block_span;
            for (int r = 0; r < mh; ++r) {
                for (int c = 0; c < mw + 1; ++c) {
                    int idx = static_cast<int>(expanded.size());
                    expanded.push_back(tok_id);
                    all_vis_idxs.push_back(idx);
                    int pt = cur_mrope + f_off;
                    int ph = cur_mrope + f_off + r;
                    int pw = cur_mrope + f_off + c;
                    pos_t.push_back(pt);
                    pos_h.push_back(ph);
                    pos_w.push_back(pw);
                    max_p = std::max(max_p, std::max(pt, std::max(ph, pw)));
                }
            }
        }
        all_vis_embeds.insert(all_vis_embeds.end(), em.embeds.begin(), em.embeds.end());
        cur_mrope = max_p + 1;
    };

    for (int32_t tid : prompt_ids) {
        if (tid == cfg_.image_token_id && img_i < enc_imgs.size()) {
            push_media(enc_imgs[img_i++], cfg_.image_token_id);
        } else if (tid == cfg_.video_token_id && vid_i < enc_vids.size()) {
            push_media(enc_vids[vid_i++], cfg_.video_token_id);
        } else {
            expanded.push_back(tid);
            pos_t.push_back(cur_mrope);
            pos_h.push_back(cur_mrope);
            pos_w.push_back(cur_mrope);
            ++cur_mrope;
        }
    }

    auto state_ptr = create_sequence_state(max_ctx_, kv_codec_);
    auto& st = dynamic_cast<HyV4FlashSequenceState&>(*state_ptr);
    st.rope_delta = cur_mrope - static_cast<int>(expanded.size());

    // Prefill in chunks preserving exact 3D MRoPE + visual embedding scatter!
    std::vector<float> logits;
    size_t vis_cursor = 0;
    for (size_t off = 0; off < expanded.size(); off += max_prefill_chunk_) {
        size_t len = std::min<size_t>(max_prefill_chunk_, expanded.size() - off);
        bool last = (off + len == expanded.size());
        std::vector<int32_t> chunk(expanded.begin() + off, expanded.begin() + off + len);
        std::vector<int32_t> chunk_pos3(3 * len);
        for (size_t k = 0; k < len; ++k) {
            chunk_pos3[k]           = pos_t[off + k];
            chunk_pos3[len + k]     = pos_h[off + k];
            chunk_pos3[2 * len + k] = pos_w[off + k];
        }
        std::vector<float>   chunk_vis_e;
        std::vector<int32_t> chunk_vis_i;
        while (vis_cursor < all_vis_idxs.size() &&
               static_cast<size_t>(all_vis_idxs[vis_cursor]) < off + len) {
            int local_idx = all_vis_idxs[vis_cursor] - static_cast<int>(off);
            chunk_vis_i.push_back(local_idx);
            chunk_vis_e.insert(chunk_vis_e.end(),
                               all_vis_embeds.begin() + vis_cursor * H,
                               all_vis_embeds.begin() + (vis_cursor + 1) * H);
            ++vis_cursor;
        }
        run_prefill_chunk(chunk, st, &chunk_pos3,
                          chunk_vis_i.empty() ? nullptr : &chunk_vis_e,
                          chunk_vis_i.empty() ? nullptr : &chunk_vis_i,
                          false, last ? &logits : nullptr);
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    uint64_t rng_state = 0x5EED123456789ABCULL;
    std::mt19937 rng0(42);
    int32_t next_tok = sample_token_logits(logits, temperature, top_p, rng0);

    std::vector<int32_t> generated;
    auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
        if (next_tok == cfg_.eos_token_id) break;
        if (step + 1 >= max_new_tokens) break;
        next_tok = run_decode_step(next_tok, st, temperature, top_p, rng_state);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

    if (out_metrics) {
        out_metrics->prompt_tokens    = static_cast<int>(expanded.size());
        out_metrics->prefill_tokens   = static_cast<int>(expanded.size());
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms       = pf_ms;
        out_metrics->decode_ms        = dec_ms;
        out_metrics->prefill_tok_s    = (pf_ms > 1e-6) ? (1000.0 * expanded.size() / pf_ms) : 0.0;
        out_metrics->decode_tok_s     = (dec_ms > 1e-6 && generated.size() > 1)
                                            ? (1000.0 * (generated.size() - 1) / dec_ms) : 0.0;
        out_metrics->vram_used_gb     = vram_used_gb();
    }
    return generated;
}

} // namespace roq
