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
#include <thread>
#include <unordered_map>

namespace roq {

namespace {

void allreduce_chunked(DualR9700Comm& comm, int r, float* d_ptr, int64_t total_elems, hipStream_t s,
                       int pb = 0, int rb = 0) {
    int64_t off = 0;
    int64_t max_c = comm.max_elems;
    while (off < total_elems) {
        int chunk = static_cast<int>(std::min<int64_t>(max_c, total_elems - off));
        comm.allreduce_sum(r, d_ptr + off, chunk, s, pb, rb);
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
    auto kill_pair = [&](hipGraph_t (&g)[2], hipGraphExec_t (&e)[2]) {
        for (int r = 0; r < tp_size_; ++r) {
            (void)hipSetDevice(r);
            if (e[r]) { (void)hipGraphExecDestroy(e[r]); e[r] = nullptr; }
            if (g[r]) { (void)hipGraphDestroy(g[r]);     g[r] = nullptr; }
        }
    };
    for (int m = 0; m < 2; ++m) {
        if (graph_cache_[m].valid) {
            kill_pair(graph_cache_[m].graph, graph_cache_[m].exec);
            graph_cache_[m].valid = false;
            graph_cache_[m].bound_state = nullptr;
            graph_cache_[m].bound_kv_cap = 0;
            graph_cache_[m].bound_ix_bucket = 0;
        }
        if (dfly_verify_graph_[m].valid) {
            kill_pair(dfly_verify_graph_[m].graph, dfly_verify_graph_[m].exec);
            dfly_verify_graph_[m].valid = false;
            dfly_verify_graph_[m].bound_state = nullptr;
            dfly_verify_graph_[m].bound_kv_cap = 0;
            dfly_verify_graph_[m].bound_ix_bucket = 0;
            dfly_verify_graph_[m].bound_V = 0;
        }
    }
    if (dfly_draft_graph_.valid) {
        kill_pair(dfly_draft_graph_.graph, dfly_draft_graph_.exec);
        dfly_draft_graph_.valid = false;
        dfly_draft_graph_.bound_state = nullptr;
        dfly_draft_graph_.bound_kv_cap = 0;
    }
    if (dfly_lc_graph_.valid) {
        for (int step = 0; step < 7; ++step) {
            kill_pair(dfly_lc_graph_.graph[step], dfly_lc_graph_.exec[step]);
        }
        dfly_lc_graph_.valid = false;
    }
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
    if (mat.lora) {
        launch_lora_add(d_in, *mat.lora, d_out, T, mat.rows, 0, s);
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
        const void* ws[4]{};
        int ns[4]{};
        Codec cs[4]{};
        uint32_t os[4]{};
        for (int i = 0; i < num_projs; ++i) {
            ws[i] = mats[i]->d_ptr;
            ns[i] = mats[i]->rows;
            cs[i] = mats[i]->codec;
            os[i] = mats[i]->out_fwht_seed;
        }
        launch_roq_ft_linear_reuse(d_in, T, K0, seed0, num_projs, ws, d_outs, ns, cs, os, ranks_[r].stream);
        for (int i = 0; i < num_projs; ++i) {
            if (mats[i]->lora) {
                launch_lora_add(d_in, *mats[i]->lora, d_outs[i], T, mats[i]->rows, 0, ranks_[r].stream);
            }
        }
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

    // Precompute Engram host lookups for all 4 slots (parallelized across tables when T >= 16!)
    const int engram_dim = cfg_.engram_total_dim(); // 1536
    std::vector<std::vector<float>> engram_vals(engram_tables_.size());
    for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
        engram_vals[s_idx].resize(static_cast<size_t>(T) * engram_dim);
    }
    if (T >= 16 && engram_tables_.size() >= 2) {
        std::vector<std::thread> eth;
        eth.reserve(engram_tables_.size());
        for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
            eth.emplace_back([&, s_idx]() {
                engram_tables_[s_idx].lookup_rows(ng_ids.data(), T, engram_vals[s_idx].data());
            });
        }
        for (auto& th : eth) th.join();
    } else {
        for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
            engram_tables_[s_idx].lookup_rows(ng_ids.data(), T, engram_vals[s_idx].data());
        }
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
        const char* ovl_env = std::getenv("ROQ_TP2_OVERLAP");
        const bool ovl_enabled = !(ovl_env && ovl_env[0] == '0');
        const bool use_hy4_ovl = (ovl_enabled && tp_size_ == 2 && T >= 32 && rk.comm_stream != nullptr &&
                                  rk.ovl_events.size() >= static_cast<size_t>(cfg_.num_hidden_layers) * 4);
        int ovl_pb = 2, ovl_rb = 16;
        if (use_hy4_ovl) {
            if (const char* ps = std::getenv("ROQ_TP2_OVL_PB")) { int v = std::atoi(ps); if (v > 0) ovl_pb = v; }
            if (const char* rs = std::getenv("ROQ_TP2_OVL_RB")) { int v = std::atoi(rs); if (v > 0) ovl_rb = v; }
        }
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

            // 2b. Attention iHC Pre + input_layernorm (64-CU Split-K for T<=8!)
            launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_attn_fn, lw.d_hc_attn_base, lw.d_hc_attn_scale,
                               lw.d_input_norm, sc.d_hc_post, sc.d_x_sub,
                               T, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

            // 2c. Gated MLA Projections: gate_proj, q_a_proj, kv_a_proj (fused input-FWHT reuse!)
            if (T == 1 && is_ft_codec(lw.gate_proj.codec) &&
                lw.gate_proj.codec == lw.q_a_proj.codec && lw.gate_proj.codec == lw.kv_a_proj.codec &&
                lw.gate_proj.hadamard_seed == lw.q_a_proj.hadamard_seed &&
                lw.gate_proj.hadamard_seed == lw.kv_a_proj.hadamard_seed) {
                launch_roq_ft_3proj_fused_m1(
                    sc.d_x_sub, H, lw.gate_proj.hadamard_seed,
                    lw.gate_proj.d_ptr, lw.gate_proj.rows, lw.gate_proj.codec, lw.gate_proj.out_fwht_seed, sc.d_gate,
                    lw.q_a_proj.d_ptr,  lw.q_a_proj.rows,  lw.q_a_proj.codec,  lw.q_a_proj.out_fwht_seed,  sc.d_q_resid,
                    lw.kv_a_proj.d_ptr, lw.kv_a_proj.rows, lw.kv_a_proj.codec, lw.kv_a_proj.out_fwht_seed, sc.d_kv_raw, s);
                if (lw.gate_proj.lora) launch_lora_add(sc.d_x_sub, *lw.gate_proj.lora, sc.d_gate,    1, lw.gate_proj.rows, 0, s);
                if (lw.q_a_proj.lora)  launch_lora_add(sc.d_x_sub, *lw.q_a_proj.lora,  sc.d_q_resid, 1, lw.q_a_proj.rows,  0, s);
                if (lw.kv_a_proj.lora) launch_lora_add(sc.d_x_sub, *lw.kv_a_proj.lora, sc.d_kv_raw,  1, lw.kv_a_proj.rows, 0, s);
            } else {
                const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
                float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
                run_linear_reuse(r, sc.d_x_sub, T, 3, ams, aos);
            }
            launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, T, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
            run_linear(r, lw.q_b_proj,  sc.d_q_resid, sc.d_q_full, T, false);

            // Fused Q split + Interleaved 3D MRoPE, and fused KV split + RMSNorm + MRoPE + KV Cache write!
            float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
            launch_hy4_split_q_mrope(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                     T, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                     theta, rope_start, d_pos3_ptr, nullptr, s);
            Hy4LatentKVCache& kv_cache = lw.is_swa ? st.ranks[r].swa_kv[lw.swa_slot]
                                                   : st.ranks[r].dsa_kv[lw.dsa_slot];
            launch_hy4_kv_norm_mrope_write(sc.d_kv_raw, lw.d_kv_a_norm, kv_cache,
                                           T, start_pos, d_pos3_ptr, nullptr,
                                           theta, cfg_.rms_norm_eps, s, st.rope_delta);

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
                if (has_mtp_ && out_logits != nullptr) {
                    int pslot = cfg_.dfly_producer_slot(l);
                    if (pslot >= 0 && st.ranks[r].d_dfly_state_topk[pslot] != nullptr) {
                        ROQ_HIP_CHECK(hipMemcpyAsync(
                            st.ranks[r].d_dfly_state_topk[pslot],
                            sc.d_topk_tokens + static_cast<size_t>(T - 1) * cfg_.index_topk,
                            static_cast<size_t>(cfg_.index_topk) * sizeof(int32_t),
                            hipMemcpyDeviceToDevice, s));
                    }
                }
            }

            // 2e. Absorbed MLA Attention + Sinks + W_UV Expansion + Sigmoid Output Gate + O-Proj + AllReduce
            launch_hy4_mla_absorb_q(sc.d_q_nope, lw.d_w_uk_t, lw.kv_b_codec, sc.d_q_abs,
                                    T, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
            launch_hy4_mla_absorbed_attn(sc.d_q_abs, sc.d_q_rot, lw.d_sinks, kv_cache,
                                         topk_ptr, cfg_.index_topk, sc.d_o_lat,
                                         (T <= 8) ? sc.d_mla_split : nullptr,
                                         T, start_pos, nullptr, lw.local_heads, cfg_.kv_lora_rank,
                                         cfg_.qk_rope_head_dim, cfg_.sliding_window, attn_scale, s);
            launch_hy4_mla_expand_o_gated(sc.d_o_lat, lw.d_w_uv, lw.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                          T, lw.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
            run_linear(r, lw.o_proj, sc.d_attn_out, sc.d_sub_out, T, false);
            if (tp_size_ == 2 && T <= 8) {
                comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                             T, H, hc, cfg_.rms_norm_eps, s);
            } else {
                if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
                launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                        T, H, hc, cfg_.rms_norm_eps, s);
            }

            // 2f. MLP / LatentMoE iHC Pre + post_attention_layernorm (64-CU Split-K for T<=8!)
            launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                               lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                               T, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

            if (!lw.is_moe) {
                // Layer 0 Dense SwiGLU (13824, NO clamp!) — fused input-FWHT reuse across gate & up!
                const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
                float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
                run_linear_reuse(r, sc.d_x_sub, T, 2, dms, dos);
                launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                  static_cast<int64_t>(T) * lw.dense_gate.rows, s);
                run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, T, false);
            } else {
                // Layers 1..41 LatentMoE (512E, top-16, H_lat=1536, I=1536, clamped SwiGLU limit=10.0)
                launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                         lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                         T, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
                // Fused input-FWHT reuse across pre_expert_proj, shared_gate, and shared_up!
                if (T == 1 && is_ft_codec(lw.pre_expert_proj.codec) &&
                    lw.pre_expert_proj.codec == lw.shared_gate.codec &&
                    lw.pre_expert_proj.codec == lw.shared_up.codec &&
                    lw.pre_expert_proj.hadamard_seed == lw.shared_gate.hadamard_seed &&
                    lw.pre_expert_proj.hadamard_seed == lw.shared_up.hadamard_seed) {
                    launch_roq_ft_3proj_fused_m1(
                        sc.d_x_sub, H, lw.pre_expert_proj.hadamard_seed,
                        lw.pre_expert_proj.d_ptr, lw.pre_expert_proj.rows, lw.pre_expert_proj.codec, lw.pre_expert_proj.out_fwht_seed, sc.d_routed_in,
                        lw.shared_gate.d_ptr,     lw.shared_gate.rows,     lw.shared_gate.codec,     lw.shared_gate.out_fwht_seed,     sc.d_dense_g,
                        lw.shared_up.d_ptr,       lw.shared_up.rows,       lw.shared_up.codec,       lw.shared_up.out_fwht_seed,       sc.d_dense_u, s);
                    if (lw.pre_expert_proj.lora) launch_lora_add(sc.d_x_sub, *lw.pre_expert_proj.lora, sc.d_routed_in, 1, lw.pre_expert_proj.rows, 0, s);
                    if (lw.shared_gate.lora)     launch_lora_add(sc.d_x_sub, *lw.shared_gate.lora,     sc.d_dense_g,   1, lw.shared_gate.rows,     0, s);
                    if (lw.shared_up.lora)       launch_lora_add(sc.d_x_sub, *lw.shared_up.lora,       sc.d_dense_u,   1, lw.shared_up.rows,       0, s);
                } else {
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

                // Zero-split branch-parallel TP=2 overlap on LatentMoE layers (T >= 32):
                //   1) AR(d_routed_out, T*1536) on comm_stream  ||  Shared Expert (SwiGLU + shared_down -> d_shared_out) on main
                //   2) AR(d_shared_out, T*3072) on comm_stream  ||  post_expert_proj(d_routed_out -> d_sub_out) on main
                // Runs at FULL batch T (zero duplicate 512E expert reads, zero extra VRAM)!
                bool did_moe_ar = false;
                if (use_hy4_ovl && !lw.is_bf16_staged) {
                    hipStream_t cstream = rk.comm_stream;
                    hipEvent_t ev_rt_ready = rk.ovl_events[static_cast<size_t>(l) * 4 + 0];
                    hipEvent_t ev_rt_done  = rk.ovl_events[static_cast<size_t>(l) * 4 + 1];
                    hipEvent_t ev_sh_ready = rk.ovl_events[static_cast<size_t>(l) * 4 + 2];
                    hipEvent_t ev_sh_done  = rk.ovl_events[static_cast<size_t>(l) * 4 + 3];

                    ROQ_HIP_CHECK(hipEventRecord(ev_rt_ready, s));
                    ROQ_HIP_CHECK(hipStreamWaitEvent(cstream, ev_rt_ready, 0));
                    allreduce_chunked(comm_, r, sc.d_routed_out, static_cast<int64_t>(T) * H_lat, cstream, ovl_pb, ovl_rb);
                    ROQ_HIP_CHECK(hipEventRecord(ev_rt_done, cstream));

                    launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                      static_cast<int64_t>(T) * lw.shared_gate.rows, s);
                    run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_shared_out, T, false);

                    ROQ_HIP_CHECK(hipEventRecord(ev_sh_ready, s));
                    ROQ_HIP_CHECK(hipStreamWaitEvent(cstream, ev_sh_ready, 0));
                    allreduce_chunked(comm_, r, sc.d_shared_out, static_cast<int64_t>(T) * H, cstream, ovl_pb, ovl_rb);
                    ROQ_HIP_CHECK(hipEventRecord(ev_sh_done, cstream));

                    ROQ_HIP_CHECK(hipStreamWaitEvent(s, ev_rt_done, 0));
                    run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, T, false);

                    ROQ_HIP_CHECK(hipStreamWaitEvent(s, ev_sh_done, 0));
                    launch_hy4_vec_add_inplace(sc.d_sub_out, sc.d_shared_out, static_cast<int64_t>(T) * H, s);
                    did_moe_ar = true;
                } else {
                    // Project local routed latent [T, 1536] -> [T, 3072], add local TP shared expert, then ONE AllReduce!
                    run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, T, false);

                    launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                      static_cast<int64_t>(T) * lw.shared_gate.rows, s);
                    run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_sub_out, T, true); // accumulate!
                }

                // MLP Sandwich Norm (`post_fc2_norm` / `combine_output_norm`) + iHC Post Residual Add
                if (did_moe_ar) {
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                            T, H, hc, cfg_.rms_norm_eps, s);
                } else if (tp_size_ == 2 && T <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                                 T, H, hc, cfg_.rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                            T, H, hc, cfg_.rms_norm_eps, s);
                }
            }

            if (!lw.is_moe) {
                // Dense Layer 0 Sandwich Norm + iHC Post Residual Add
                if (tp_size_ == 2 && T <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                                 T, H, hc, cfg_.rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                            T, H, hc, cfg_.rms_norm_eps, s);
                }
            }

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
                if (has_mtp_ && st.ranks[r].d_dfly_target_hidden != nullptr) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(
                        st.ranks[r].d_dfly_target_hidden,
                        sc.d_x_sub + static_cast<size_t>(T - 1) * H,
                        static_cast<size_t>(H) * sizeof(float),
                        hipMemcpyDeviceToDevice, s));
                }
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
                if (has_mtp_ && st.ranks[r].d_dfly_target_hidden != nullptr) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(
                        st.ranks[r].d_dfly_target_hidden,
                        sc.d_x_sub,
                        static_cast<size_t>(H) * sizeof(float),
                        hipMemcpyDeviceToDevice, s));
                }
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
    st.dfly_state_valid = (has_mtp_ && out_logits != nullptr);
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
                           1, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

        if (is_ft_codec(lw.gate_proj.codec) &&
            lw.gate_proj.codec == lw.q_a_proj.codec && lw.gate_proj.codec == lw.kv_a_proj.codec &&
            lw.gate_proj.hadamard_seed == lw.q_a_proj.hadamard_seed &&
            lw.gate_proj.hadamard_seed == lw.kv_a_proj.hadamard_seed) {
            launch_roq_ft_3proj_fused_m1(
                sc.d_x_sub, H, lw.gate_proj.hadamard_seed,
                lw.gate_proj.d_ptr, lw.gate_proj.rows, lw.gate_proj.codec, lw.gate_proj.out_fwht_seed, sc.d_gate,
                lw.q_a_proj.d_ptr,  lw.q_a_proj.rows,  lw.q_a_proj.codec,  lw.q_a_proj.out_fwht_seed,  sc.d_q_resid,
                lw.kv_a_proj.d_ptr, lw.kv_a_proj.rows, lw.kv_a_proj.codec, lw.kv_a_proj.out_fwht_seed, sc.d_kv_raw, s);
            if (lw.gate_proj.lora) launch_lora_add(sc.d_x_sub, *lw.gate_proj.lora, sc.d_gate,    1, lw.gate_proj.rows, 0, s);
            if (lw.q_a_proj.lora)  launch_lora_add(sc.d_x_sub, *lw.q_a_proj.lora,  sc.d_q_resid, 1, lw.q_a_proj.rows,  0, s);
            if (lw.kv_a_proj.lora) launch_lora_add(sc.d_x_sub, *lw.kv_a_proj.lora, sc.d_kv_raw,  1, lw.kv_a_proj.rows, 0, s);
        } else {
            const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
            float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
            run_linear_reuse(r, sc.d_x_sub, 1, 3, ams, aos);
        }
        launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, 1, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
        run_linear(r, lw.q_b_proj,  sc.d_q_resid, sc.d_q_full, 1, false);

        float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
        launch_hy4_split_q_mrope(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                 1, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                 theta, 0, nullptr, d_rope_pos, s);

        Hy4LatentKVCache& kv_cache = lw.is_swa ? st.ranks[r].swa_kv[lw.swa_slot]
                                               : st.ranks[r].dsa_kv[lw.dsa_slot];
        launch_hy4_kv_norm_mrope_write(sc.d_kv_raw, lw.d_kv_a_norm, kv_cache,
                                       1, 0, nullptr, d_kv_pos,
                                       theta, cfg_.rms_norm_eps, s);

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
        if (tp_size_ == 2) {
            comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                         1, H, hc, cfg_.rms_norm_eps, s);
        } else {
            launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                    1, H, hc, cfg_.rms_norm_eps, s);
        }

        launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                           lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                           1, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

        if (!lw.is_moe) {
            const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
            float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
            run_linear_reuse(r, sc.d_x_sub, 1, 2, dms, dos);
            launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g, lw.dense_gate.rows, s);
            run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, 1, false);
        } else {
            launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                     lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                     1, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
            if (is_ft_codec(lw.pre_expert_proj.codec) &&
                lw.pre_expert_proj.codec == lw.shared_gate.codec &&
                lw.pre_expert_proj.codec == lw.shared_up.codec &&
                lw.pre_expert_proj.hadamard_seed == lw.shared_gate.hadamard_seed &&
                lw.pre_expert_proj.hadamard_seed == lw.shared_up.hadamard_seed) {
                launch_roq_ft_3proj_fused_m1(
                    sc.d_x_sub, H, lw.pre_expert_proj.hadamard_seed,
                    lw.pre_expert_proj.d_ptr, lw.pre_expert_proj.rows, lw.pre_expert_proj.codec, lw.pre_expert_proj.out_fwht_seed, sc.d_routed_in,
                    lw.shared_gate.d_ptr,     lw.shared_gate.rows,     lw.shared_gate.codec,     lw.shared_gate.out_fwht_seed,     sc.d_dense_g,
                    lw.shared_up.d_ptr,       lw.shared_up.rows,       lw.shared_up.codec,       lw.shared_up.out_fwht_seed,       sc.d_dense_u, s);
                if (lw.pre_expert_proj.lora) launch_lora_add(sc.d_x_sub, *lw.pre_expert_proj.lora, sc.d_routed_in, 1, lw.pre_expert_proj.rows, 0, s);
                if (lw.shared_gate.lora)     launch_lora_add(sc.d_x_sub, *lw.shared_gate.lora,     sc.d_dense_g,   1, lw.shared_gate.rows,     0, s);
                if (lw.shared_up.lora)       launch_lora_add(sc.d_x_sub, *lw.shared_up.lora,       sc.d_dense_u,   1, lw.shared_up.rows,       0, s);
            } else {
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
        }

        if (tp_size_ == 2) {
            comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                         1, H, hc, cfg_.rms_norm_eps, s);
        } else {
            launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                    1, H, hc, cfg_.rms_norm_eps, s);
        }
    }

    launch_hy4_hc_head_norm(sc.d_hc_streams, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                            rk.d_final_norm, sc.d_x_sub, 1, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);

    if (!want_topk && !rk.lm_head.lora && is_ft_codec(rk.lm_head.codec)) {
        launch_roq_ft_lm_head_argmax(sc.d_x_sub, rk.lm_head.d_ptr, rk.lm_head.codec,
                                     rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                     1, rk.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, s);
    } else if (!want_topk) {
        run_linear(r, rk.lm_head, sc.d_x_sub, sc.d_logits, 1, false);
        launch_argmax_fp32(sc.d_logits, rk.vocab_count, sc.d_lm_blk_vals, sc.d_lm_blk_idx,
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
    // Fallback to eager prefill path ONLY for --bf16-ref (host-staged experts);
    // ROQ_GRAPH=0 runs record_decode_rank() eagerly for 100% bit-exact graph parity!
    if (bf16_ref_mode_) {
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
    // Stage all T=1 inputs directly into pinned host memory (ZERO pageable DMA stalls!)
    auto* pin0 = ranks_[0].scratch.h_io_pin;
    pin0->tokens[0]   = token_id;
    pin0->pos2[0]     = pos;
    pin0->pos2[1]     = pos + st.rope_delta;
    pin0->ple_mask[0] = ple_mask[0];
    pin0->inv_temp    = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
    for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
        engram_tables_[s_idx].lookup_rows(ng_ids.data(), 1, pin0->engram_slots + s_idx * 8 * engram_dim);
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

    // Capture or reuse Static HIP Graph (2 independent slots: [0]=greedy, [1]=topk)
    auto& gc = graph_cache_[want_topk ? 1 : 0];
    bool need_capture = use_graph && (
                        !gc.valid ||
                        gc.bound_state != &st ||
                        gc.bound_kv_cap != st.kv_capacity ||
                        gc.bound_ix_bucket != ix_bucket ||
                        gc.want_topk != want_topk);

    auto upload_inputs = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &pin0->tokens[0], sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, pin0->pos2, 2 * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_ple_mask, &pin0->ple_mask[0], 1, hipMemcpyHostToDevice, s));
        if (want_topk) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &pin0->inv_temp, sizeof(float), hipMemcpyHostToDevice, s));
        }
        for (size_t es = 0; es < engram_tables_.size(); ++es) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_t1_slots[es],
                                         pin0->engram_slots + es * 8 * engram_dim,
                                         engram_dim * sizeof(float), hipMemcpyHostToDevice, s));
        }
    };

    if (need_capture) {
        if (gc.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (gc.exec[r])  { (void)hipGraphExecDestroy(gc.exec[r]);  gc.exec[r]  = nullptr; }
                if (gc.graph[r]) { (void)hipGraphDestroy(gc.graph[r]);     gc.graph[r] = nullptr; }
            }
            gc.valid = false;
        }
        for (int r = 0; r < tp_size_; ++r) upload_inputs(r);
        auto capture_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            record_decode_rank(r, st, ix_bucket, want_topk);
            ROQ_HIP_CHECK(hipStreamEndCapture(s, &gc.graph[r]));
            ROQ_HIP_CHECK(hipGraphInstantiate(&gc.exec[r], gc.graph[r], nullptr, nullptr, 0));
        };
        if (tp_size_ == 2) tp2_runner_.run_both(capture_rank);
        else capture_rank(0);
        gc.valid           = true;
        gc.bound_state     = &st;
        gc.bound_kv_cap    = st.kv_capacity;
        gc.bound_ix_bucket = ix_bucket;
        gc.want_topk       = want_topk;
    }

    // Launch captured graph (or eager path when ROQ_GRAPH=0) on both GPUs simultaneously (<1us skew via DualRankRunner!)
    auto exec_rank = [&](int r) {
        upload_inputs(r);
        hipStream_t s = ranks_[r].stream;
        auto& sc = ranks_[r].scratch;
        auto* pin = sc.h_io_pin;
        if (use_graph) {
            ROQ_HIP_CHECK(hipGraphLaunch(gc.exec[r], s));
        } else {
            record_decode_rank(r, st, ix_bucket, want_topk);
        }
        if (!want_topk) {
            ROQ_HIP_CHECK(hipMemcpyAsync(&pin->argmax_val[0], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&pin->argmax_idx[0], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        } else {
            ROQ_HIP_CHECK(hipMemcpyAsync(&pin->topk_max[0],  sc.topk_sc.d_out_max, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&pin->topk_sum[0],  sc.topk_sc.d_out_sum, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&pin->topk_vals[0], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&pin->topk_idx[0],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };

    if (tp_size_ == 2) tp2_runner_.run_both(exec_rank);
    else exec_rank(0);

    st.cur_pos = pos + 1;
    st.dfly_state_valid = false;

    if (!want_topk) {
        int best_r = (tp_size_ == 2 &&
                      ranks_[1].scratch.h_io_pin->argmax_val[0] > ranks_[0].scratch.h_io_pin->argmax_val[0]) ? 1 : 0;
        return ranks_[best_r].vocab_start + ranks_[best_r].scratch.h_io_pin->argmax_idx[0];
    }

    float shard_max[2] = {ranks_[0].scratch.h_io_pin->topk_max[0],
                          tp_size_ == 2 ? ranks_[1].scratch.h_io_pin->topk_max[0] : 0.0f};
    float shard_sum[2] = {ranks_[0].scratch.h_io_pin->topk_sum[0],
                          tp_size_ == 2 ? ranks_[1].scratch.h_io_pin->topk_sum[0] : 0.0f};
    float shard_vals[2][64]{};
    int32_t shard_idx[2][64]{};
    for (int r = 0; r < tp_size_; ++r) {
        std::memcpy(shard_vals[r], ranks_[r].scratch.h_io_pin->topk_vals, 64 * sizeof(float));
        std::memcpy(shard_idx[r],  ranks_[r].scratch.h_io_pin->topk_idx,  64 * sizeof(int32_t));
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
// Native DFly2.1 Block-Parallel Speculative Drafting & T=8 Target Verification
// ============================================================================

void HyV4FlashEngine::record_dfly_draft_rank(int r, HyV4FlashSequenceState& st) {
    auto& rk = ranks_[r];
    auto& sc = rk.scratch;
    const auto& df = rk.dfly;
    hipStream_t s = rk.stream;

    const int H = cfg_.hidden_size;
    const int Q_W = cfg_.dfly_query_width(); // 7
    const int n_dfly = cfg_.dfly_num_hidden_layers; // 5
    const int draft_topk_stride = cfg_.dfly_draft_topk_stride(); // 2112
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));
    const int32_t* d_kv_pos   = sc.d_pos;
    const int32_t* d_rope_pos = sc.d_pos + 1;

    // 1. Embed block [bonus_token, mask x 6] -> d_dfly_hidden [7, H]
    launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                               sc.d_tokens, sc.d_dfly_hidden, Q_W, H, 1, s);

    // 2. mtp_fusion (`fuse012`): cat(enorm(blocks[0]), hnorm(target_hidden)) -> eh_proj -> gate/gate1/gate2
    launch_hy4_dfly_fuse012_cat(sc.d_dfly_hidden, st.ranks[r].d_dfly_target_hidden,
                                df.d_enorm, df.d_hnorm, sc.d_dfly_cat6144, H, cfg_.dfly_rms_norm_eps, s);
    run_linear(r, df.eh_proj, sc.d_dfly_cat6144, sc.d_dfly_fused, 1, false);
    launch_hy4_dfly_fuse012_add(sc.d_dfly_hidden, sc.d_dfly_fused,
                                df.d_gate, df.d_gate1, df.d_gate2, Q_W, H, s);

    // 3. Build external causal sparse top-k rows for all 5 DFly layers from producer layers {25,29,33,37,41}
    const int32_t* st_ptrs[5];
    int32_t* out_ptrs[5];
    for (int i = 0; i < n_dfly; ++i) {
        st_ptrs[i]  = st.ranks[r].d_dfly_state_topk[i];
        out_ptrs[i] = sc.d_dfly_draft_topk[i];
    }
    launch_hy4_dfly_build_topk(st_ptrs, out_ptrs, n_dfly, Q_W,
                               cfg_.dfly_target_index_topk, draft_topk_stride,
                               0, d_kv_pos, s);

    // 4. 5 Dense DFly Layers (single-stream residual, Gated Absorbed MLA sharing target DSA KV, 9216 SwiGLU)
    for (int i = 0; i < n_dfly; ++i) {
        const auto& dl = df.layers[i];
        launch_hy4_rmsnorm(sc.d_dfly_hidden, dl.d_input_norm, sc.d_x_sub, Q_W, H, cfg_.dfly_rms_norm_eps, s);
        {
            const DeviceMatrix* ams[3] = {&dl.gate_proj, &dl.q_a_proj, &dl.kv_a_proj};
            float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
            run_linear_reuse(r, sc.d_x_sub, Q_W, 3, ams, aos);
        }
        launch_hy4_rmsnorm(sc.d_q_resid, dl.d_q_a_norm, sc.d_q_resid, Q_W, cfg_.q_lora_rank, cfg_.dfly_rms_norm_eps, s);
        run_linear(r, dl.q_b_proj, sc.d_q_resid, sc.d_q_full, Q_W, false);

        launch_hy4_split_q_mrope(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                 Q_W, dl.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                 cfg_.rope_theta_dsa, 0, nullptr, d_rope_pos, s);
        Hy4LatentKVCache& kv_cache = st.ranks[r].dsa_kv[dl.target_dsa_slot];
        launch_hy4_kv_norm_mrope_write(sc.d_kv_raw, dl.d_kv_a_norm, kv_cache,
                                       Q_W, 0, nullptr, d_kv_pos,
                                       cfg_.rope_theta_dsa, cfg_.dfly_rms_norm_eps, s);

        launch_hy4_mla_absorb_q(sc.d_q_nope, dl.d_w_uk_t, dl.kv_b_codec, sc.d_q_abs,
                                Q_W, dl.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
        launch_hy4_mla_absorbed_attn(sc.d_q_abs, sc.d_q_rot, dl.d_sinks, kv_cache,
                                     sc.d_dfly_draft_topk[i], draft_topk_stride, sc.d_o_lat, sc.d_mla_split,
                                     Q_W, 0, d_kv_pos, dl.local_heads, cfg_.kv_lora_rank,
                                     cfg_.qk_rope_head_dim, cfg_.sliding_window, attn_scale, s,
                                     /*explicit_topk=*/true);
        launch_hy4_mla_expand_o_gated(sc.d_o_lat, dl.d_w_uv, dl.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                      Q_W, dl.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
        run_linear(r, dl.o_proj, sc.d_attn_out, sc.d_sub_out, Q_W, false);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_hy4_post(r, sc.d_dfly_hidden, sc.d_sub_out, nullptr, dl.d_post_attn_norm,
                                         Q_W, H, 1, cfg_.dfly_rms_norm_eps, s);
        } else {
            launch_hy4_dfly_res_add_norm(sc.d_dfly_hidden, sc.d_sub_out, dl.d_post_attn_norm,
                                         Q_W, H, cfg_.dfly_rms_norm_eps, s);
        }

        launch_hy4_rmsnorm(sc.d_dfly_hidden, dl.d_post_attn_ln, sc.d_x_sub, Q_W, H, cfg_.dfly_rms_norm_eps, s);
        {
            const DeviceMatrix* dms[2] = {&dl.mlp_gate, &dl.mlp_up};
            float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
            run_linear_reuse(r, sc.d_x_sub, Q_W, 2, dms, dos);
        }
        launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                          static_cast<int64_t>(Q_W) * dl.mlp_gate.rows, s);
        run_linear(r, dl.mlp_down, sc.d_dense_g, sc.d_sub_out, Q_W, false);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_hy4_post(r, sc.d_dfly_hidden, sc.d_sub_out, nullptr, nullptr,
                                         Q_W, H, 1, cfg_.dfly_rms_norm_eps, s);
        } else {
            launch_hy4_vec_add_inplace(sc.d_dfly_hidden, sc.d_sub_out, static_cast<int64_t>(Q_W) * H, s);
        }
    }

    // 5. Final DFly RMSNorm + Batched M=7 projection through shared target lm_head -> sc.d_logits [7, V_local]
    launch_hy4_rmsnorm(sc.d_dfly_hidden, df.d_final_norm, sc.d_dfly_hidden, Q_W, H, cfg_.dfly_rms_norm_eps, s);
    run_linear(r, rk.lm_head, sc.d_dfly_hidden, sc.d_logits, Q_W, false);
}

void HyV4FlashEngine::record_dfly_lc_step_rank(int r, int step) {
    auto& rk = ranks_[r];
    auto& sc = rk.scratch;
    const auto& df = rk.dfly;
    hipStream_t s = rk.stream;
    const int H = cfg_.hidden_size;
    const int rank = cfg_.dfly_logit_correction_rank;
    const float slot_sc = (step < static_cast<int>(df.h_slot_scale.size())) ? df.h_slot_scale[step] : 1.0f;

    launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                               sc.d_tokens, sc.d_dfly_prev_emb, 1, H, 1, s);
    launch_hy4_dfly_lc_cat(sc.d_dfly_hidden + static_cast<size_t>(step) * H,
                           sc.d_dfly_prev_emb, df.d_lc_hidden_norm, df.d_lc_embed_norm,
                           sc.d_dfly_cat6144, H, cfg_.dfly_rms_norm_eps, s);
    {
        const DeviceMatrix* lms[2] = {&df.lc_gate, &df.lc_up};
        float* los[2]              = {sc.d_dfly_lc_g, sc.d_dfly_lc_u};
        run_linear_reuse(r, sc.d_dfly_cat6144, 1, 2, lms, los);
    }
    launch_hy4_swiglu(sc.d_dfly_lc_g, sc.d_dfly_lc_u, sc.d_dfly_lc_g, df.lc_gate.rows, s);
    run_linear(r, df.lc_down, sc.d_dfly_lc_g, sc.d_dfly_lc_low, 1, false);
    if (tp_size_ == 2) {
        comm_.allreduce_sum(r, sc.d_dfly_lc_low, rank, s);
    }
    launch_hy4_dfly_lc_add_argmax(sc.d_logits + static_cast<size_t>(step) * rk.vocab_count,
                                  df.lc_out_proj.d_ptr, df.lc_out_proj.codec,
                                  sc.d_dfly_lc_low, slot_sc, rk.vocab_count, rank,
                                  sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                  sc.d_argmax_val, sc.d_argmax_idx, s);
}

void HyV4FlashEngine::run_dfly_draft_step(int32_t bonus_token, HyV4FlashSequenceState& st,
                                          int n_drafts, std::vector<int32_t>& out_drafts) {
    const int Q_W = cfg_.dfly_query_width(); // 7
    const int n_steps = std::clamp(n_drafts, 1, cfg_.dfly_num_spec_tokens());
    const int pos = st.cur_pos;

    static const bool use_graph = []() {
        const char* env = std::getenv("ROQ_GRAPH");
        return !(env && env[0] == '0');
    }();

    auto* pin0 = ranks_[0].scratch.h_io_pin;
    pin0->tokens[0] = bonus_token;
    for (int j = 1; j < Q_W; ++j) pin0->tokens[j] = cfg_.dfly_mask_token_id;
    pin0->pos2[0] = pos;
    pin0->pos2[1] = pos + st.rope_delta;

    // 1. Capture or launch 5-layer DFly block + M=7 target lm_head graph
    bool need_draft_cap = use_graph && (
        !dfly_draft_graph_.valid ||
        dfly_draft_graph_.bound_state != &st ||
        dfly_draft_graph_.bound_kv_cap != st.kv_capacity);

    auto upload_block = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, pin0->tokens, Q_W * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, pin0->pos2, 2 * sizeof(int32_t), hipMemcpyHostToDevice, s));
    };

    if (need_draft_cap) {
        if (dfly_draft_graph_.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (dfly_draft_graph_.exec[r])  { (void)hipGraphExecDestroy(dfly_draft_graph_.exec[r]);  dfly_draft_graph_.exec[r]  = nullptr; }
                if (dfly_draft_graph_.graph[r]) { (void)hipGraphDestroy(dfly_draft_graph_.graph[r]);     dfly_draft_graph_.graph[r] = nullptr; }
            }
            dfly_draft_graph_.valid = false;
        }
        for (int r = 0; r < tp_size_; ++r) upload_block(r);
        auto cap = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            record_dfly_draft_rank(r, st);
            ROQ_HIP_CHECK(hipStreamEndCapture(s, &dfly_draft_graph_.graph[r]));
            ROQ_HIP_CHECK(hipGraphInstantiate(&dfly_draft_graph_.exec[r], dfly_draft_graph_.graph[r], nullptr, nullptr, 0));
        };
        if (tp_size_ == 2) tp2_runner_.run_both(cap);
        else cap(0);
        dfly_draft_graph_.valid        = true;
        dfly_draft_graph_.bound_state  = &st;
        dfly_draft_graph_.bound_kv_cap = st.kv_capacity;
    }

    if (use_graph && ranks_[0].dfly.has_lc && !dfly_lc_graph_.valid) {
        const int max_lc = std::min(7, cfg_.dfly_num_spec_tokens());
        auto cap_lc = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            for (int step = 0; step < max_lc; ++step) {
                ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
                record_dfly_lc_step_rank(r, step);
                ROQ_HIP_CHECK(hipStreamEndCapture(s, &dfly_lc_graph_.graph[step][r]));
                ROQ_HIP_CHECK(hipGraphInstantiate(&dfly_lc_graph_.exec[step][r], dfly_lc_graph_.graph[step][r], nullptr, nullptr, 0));
            }
        };
        if (tp_size_ == 2) tp2_runner_.run_both(cap_lc);
        else cap_lc(0);
        dfly_lc_graph_.valid = true;
    }

    auto run_block = [&](int r) {
        upload_block(r);
        hipStream_t s = ranks_[r].stream;
        if (use_graph) {
            ROQ_HIP_CHECK(hipGraphLaunch(dfly_draft_graph_.exec[r], s));
        } else {
            record_dfly_draft_rank(r, st);
        }
    };
    if (tp_size_ == 2) tp2_runner_.run_both(run_block);
    else run_block(0);

    // 2. Autoregressive Rank-128 Logit Correction (7 steps, ~0.6 ms total via Static HIP Graphs!)
    out_drafts.resize(n_steps);
    int32_t prev_tok = bonus_token;

    if (ranks_[0].dfly.has_lc) {
        for (int step = 0; step < n_steps; ++step) {
            pin0->tokens[0] = prev_tok;
            auto run_lc = [&](int r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& sc = ranks_[r].scratch;
                hipStream_t s = ranks_[r].stream;
                auto* pin = sc.h_io_pin;
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &pin0->tokens[0], sizeof(int32_t), hipMemcpyHostToDevice, s));
                if (use_graph && dfly_lc_graph_.valid) {
                    ROQ_HIP_CHECK(hipGraphLaunch(dfly_lc_graph_.exec[step][r], s));
                } else {
                    record_dfly_lc_step_rank(r, step);
                }
                ROQ_HIP_CHECK(hipMemcpyAsync(&pin->argmax_val[0], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(&pin->argmax_idx[0], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
            };
            if (tp_size_ == 2) tp2_runner_.run_both(run_lc);
            else run_lc(0);

            int best_r = (tp_size_ == 2 &&
                          ranks_[1].scratch.h_io_pin->argmax_val[0] > ranks_[0].scratch.h_io_pin->argmax_val[0]) ? 1 : 0;
            prev_tok = ranks_[best_r].vocab_start + ranks_[best_r].scratch.h_io_pin->argmax_idx[0];
            out_drafts[step] = prev_tok;
        }
    } else {
        // Fallback if logit_correction absent: direct argmax over base_logits[0..n_steps-1]
        auto run_am = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            hipStream_t s = rk.stream;
            auto* pin = sc.h_io_pin;
            launch_roq_logits_topk_sumexp(sc.d_logits, n_steps, rk.vocab_count,
                                          1.0f, nullptr,
                                          sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                          sc.d_v_topk_blk_max, sc.d_v_topk_blk_sum,
                                          sc.d_v_topk_out_vals, sc.d_v_topk_out_idx,
                                          sc.d_v_topk_out_max, sc.d_v_topk_out_sum, s);
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->topk_vals, sc.d_v_topk_out_vals, static_cast<size_t>(n_steps) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->topk_idx,  sc.d_v_topk_out_idx,  static_cast<size_t>(n_steps) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        };
        if (tp_size_ == 2) tp2_runner_.run_both(run_am);
        else run_am(0);
        for (int step = 0; step < n_steps; ++step) {
            int best_r = (tp_size_ == 2 &&
                          ranks_[1].scratch.h_io_pin->topk_vals[step * 64] > ranks_[0].scratch.h_io_pin->topk_vals[step * 64]) ? 1 : 0;
            out_drafts[step] = ranks_[best_r].vocab_start + ranks_[best_r].scratch.h_io_pin->topk_idx[step * 64];
        }
    }
}

void HyV4FlashEngine::record_verify_rank(int r, HyV4FlashSequenceState& st,
                                         int V, int ix_bucket, bool want_topk) {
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
                               sc.d_tokens, sc.d_hc_streams, V, H, hc, s);

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = rk.layers[l];

        if (lw.engram.present) {
            int es = lw.engram.engram_slot;
            launch_hy4_engram_head_norm(sc.d_engram_t1_slots[es], lw.engram.d_head_norms, sc.d_engram_norm,
                                        V, cfg_.engram_num_heads(), cfg_.engram_head_dim(), cfg_.rms_norm_eps, s);
            {
                const DeviceMatrix* ems[2] = {&lw.engram.key_projs_cat, &lw.engram.value_proj};
                float* eos[2]              = {sc.d_engram_keys, sc.d_engram_val};
                run_linear_reuse(r, sc.d_engram_norm, V, 2, ems, eos);
            }
            launch_hy4_add_bias_inplace(sc.d_engram_keys, lw.engram.d_key_bias_cat, V, hc * H, s);
            launch_hy4_add_bias_inplace(sc.d_engram_val, lw.engram.d_value_bias, V, H, s);
            launch_hy4_engram_gate_add(sc.d_hc_streams, sc.d_engram_keys, sc.d_engram_val,
                                       lw.engram.d_norm_key, lw.engram.d_norm_query,
                                       lw.engram.d_pre_gamma, lw.engram.d_hc_scales,
                                       sc.d_ple_mask, V, H, hc, cfg_.rms_norm_eps, s);
        }

        launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_attn_fn, lw.d_hc_attn_base, lw.d_hc_attn_scale,
                           lw.d_input_norm, sc.d_hc_post, sc.d_x_sub,
                           V, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

        {
            const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
            float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
            run_linear_reuse(r, sc.d_x_sub, V, 3, ams, aos);
        }
        launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, V, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
        run_linear(r, lw.q_b_proj, sc.d_q_resid, sc.d_q_full, V, false);

        float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
        launch_hy4_split_q_mrope(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                 V, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                 theta, 0, nullptr, d_rope_pos, s);

        Hy4LatentKVCache& kv_cache = lw.is_swa ? st.ranks[r].swa_kv[lw.swa_slot]
                                               : st.ranks[r].dsa_kv[lw.dsa_slot];
        launch_hy4_kv_norm_mrope_write(sc.d_kv_raw, lw.d_kv_a_norm, kv_cache,
                                       V, 0, nullptr, d_kv_pos,
                                       theta, cfg_.rms_norm_eps, s);

        const int32_t* topk_ptr = nullptr;
        if (!lw.is_swa) {
            auto& ix_cache = st.ranks[r].ix_k[lw.dsa_slot];
            run_linear(r, lw.ix_wq_b, sc.d_q_resid, sc.d_ix_q, V, false);
            launch_hy4_mrope_interleaved(sc.d_ix_q, V, cfg_.index_n_heads, cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                         cfg_.rope_theta_dsa, 0, nullptr, d_rope_pos, s);
            run_linear(r, lw.ix_wk, sc.d_x_sub, sc.d_ix_k, V, false);
            launch_hy4_rmsnorm(sc.d_ix_k, lw.d_ix_tok_k_norm, sc.d_ix_k, V, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
            launch_hy4_indexer_pool_and_store(sc.d_ix_k, lw.d_ix_w_val, lw.d_ix_w_gate,
                                              lw.d_ix_pos_bias, lw.d_ix_key_norm, ix_cache,
                                              V, 0, nullptr, d_kv_pos,
                                              cfg_.rope_theta_dsa, cfg_.rms_norm_eps, s);
            run_linear(r, lw.ix_head_w_proj, sc.d_x_sub, sc.d_ix_w, V, false);
            launch_hy4_indexer_score_and_select(sc.d_ix_q, sc.d_ix_w, ix_cache,
                                                sc.d_ix_scores, sc.d_topk_tokens,
                                                V, 0, d_kv_pos,
                                                cfg_.index_n_heads, cfg_.index_head_dim,
                                                cfg_.index_topk, ix_bucket, s);
            topk_ptr = sc.d_topk_tokens;
            int pslot = cfg_.dfly_producer_slot(l);
            if (pslot >= 0 && sc.d_dfly_verify_topk[pslot] != nullptr) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_dfly_verify_topk[pslot], sc.d_topk_tokens,
                                             static_cast<size_t>(V) * cfg_.index_topk * sizeof(int32_t),
                                             hipMemcpyDeviceToDevice, s));
            }
        }

        launch_hy4_mla_absorb_q(sc.d_q_nope, lw.d_w_uk_t, lw.kv_b_codec, sc.d_q_abs,
                                V, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
        launch_hy4_mla_absorbed_attn(sc.d_q_abs, sc.d_q_rot, lw.d_sinks, kv_cache,
                                     topk_ptr, cfg_.index_topk, sc.d_o_lat, sc.d_mla_split,
                                     V, 0, d_kv_pos, lw.local_heads, cfg_.kv_lora_rank,
                                     cfg_.qk_rope_head_dim, cfg_.sliding_window, attn_scale, s);
        launch_hy4_mla_expand_o_gated(sc.d_o_lat, lw.d_w_uv, lw.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                      V, lw.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
        run_linear(r, lw.o_proj, sc.d_attn_out, sc.d_sub_out, V, false);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                         V, H, hc, cfg_.rms_norm_eps, s);
        } else {
            launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                    V, H, hc, cfg_.rms_norm_eps, s);
        }

        launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                           lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                           V, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

        if (!lw.is_moe) {
            const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
            float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
            run_linear_reuse(r, sc.d_x_sub, V, 2, dms, dos);
            launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                              static_cast<int64_t>(V) * lw.dense_gate.rows, s);
            run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, V, false);
        } else {
            launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                     lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                     V, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
            {
                const DeviceMatrix* mms[3] = {&lw.pre_expert_proj, &lw.shared_gate, &lw.shared_up};
                float* mos[3]              = {sc.d_routed_in, sc.d_dense_g, sc.d_dense_u};
                run_linear_reuse(r, sc.d_x_sub, V, 3, mms, mos);
            }
            const int e0 = r * local_E;
            launch_roq_ft_moe_forward(sc.d_routed_in, sc.d_router_ids, sc.d_router_w,
                                      lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                      lw.experts_w13.codec, lw.experts_w2.codec,
                                      lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                      lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                      sc.d_moe_mid, sc.d_routed_out,
                                      V, H_lat, I_moe, H_lat, e0, local_E, K_top,
                                      FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
            run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, V, false);

            launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                              static_cast<int64_t>(V) * lw.shared_gate.rows, s);
            run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_sub_out, V, true);
        }

        if (tp_size_ == 2) {
            comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                         V, H, hc, cfg_.rms_norm_eps, s);
        } else {
            launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                    V, H, hc, cfg_.rms_norm_eps, s);
        }
    }

    // Final Hyper-Head + model.norm for all V verify rows -> sc.d_dfly_target_h_all [V, H]
    launch_hy4_hc_head_norm(sc.d_hc_streams, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                            rk.d_final_norm, sc.d_dfly_target_h_all, V, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);

    if (!want_topk && !rk.lm_head.lora && is_ft_codec(rk.lm_head.codec)) {
        launch_roq_ft_lm_head_argmax(sc.d_dfly_target_h_all, rk.lm_head.d_ptr, rk.lm_head.codec,
                                     rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                     V, rk.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, s);
    } else {
        run_linear(r, rk.lm_head, sc.d_dfly_target_h_all, sc.d_logits, V, false);
        launch_roq_logits_topk_sumexp(sc.d_logits, V, rk.vocab_count,
                                      1.0f, sc.topk_sc.d_inv_temp,
                                      sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                      sc.d_v_topk_blk_max, sc.d_v_topk_blk_sum,
                                      sc.d_v_topk_out_vals, sc.d_v_topk_out_idx,
                                      sc.d_v_topk_out_max, sc.d_v_topk_out_sum, s);
    }
}

void HyV4FlashEngine::run_dfly_verify_step(const std::vector<int32_t>& verify_ids,
                                           HyV4FlashSequenceState& st,
                                           float temperature, float top_p, uint64_t& rng_state,
                                           int& out_n_acc, int32_t& out_bonus_next,
                                           int max_emit_tokens) {
    const int V = static_cast<int>(verify_ids.size());
    const int n_drafts = V - 1;
    const int pos = st.cur_pos;

    // 1. Temporarily append verify_ids for exact V-token Engram lookup
    st.tok_history.resize(pos + V);
    for (int i = 0; i < V; ++i) st.tok_history[pos + i] = verify_ids[i];

    std::vector<int32_t> ng_ids;
    std::vector<uint8_t> ple_mask;
    build_ngram_window(st.tok_history, pos, V, cfg_.engram_max_ngram_size,
                       cfg_.engram_pad_id, cfg_.image_token_id, cfg_.video_token_id,
                       ng_ids, ple_mask);

    const int engram_dim = cfg_.engram_total_dim();
    auto* pin0 = ranks_[0].scratch.h_io_pin;
    for (int i = 0; i < V; ++i) {
        pin0->tokens[i]   = verify_ids[i];
        pin0->ple_mask[i] = ple_mask[i];
    }
    pin0->pos2[0]  = pos;
    pin0->pos2[1]  = pos + st.rope_delta;
    pin0->inv_temp = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    for (size_t s_idx = 0; s_idx < engram_tables_.size(); ++s_idx) {
        engram_tables_[s_idx].lookup_rows(ng_ids.data(), V, pin0->engram_slots + s_idx * 8 * engram_dim);
    }

    const int ix_bucket = pick_ix_bucket((pos + V - 1) >> 2);
    const bool want_topk = (temperature > 1e-6f) || !is_ft_codec(ranks_[0].lm_head.codec) || (ranks_[0].lm_head.lora != nullptr);

    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r].scratch.ensure_ix_scores(V, ix_bucket, r);
    }

    static const bool use_graph = []() {
        const char* env = std::getenv("ROQ_GRAPH");
        return !(env && env[0] == '0');
    }();

    auto& vg = dfly_verify_graph_[want_topk ? 1 : 0];
    bool need_cap = use_graph && (
        !vg.valid ||
        vg.bound_state != &st ||
        vg.bound_kv_cap != st.kv_capacity ||
        vg.bound_ix_bucket != ix_bucket ||
        vg.bound_V != V ||
        vg.want_topk != want_topk);

    auto upload_inputs = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, pin0->tokens, V * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, pin0->pos2, 2 * sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_ple_mask, pin0->ple_mask, V, hipMemcpyHostToDevice, s));
        if (want_topk) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &pin0->inv_temp, sizeof(float), hipMemcpyHostToDevice, s));
        }
        for (size_t es = 0; es < engram_tables_.size(); ++es) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_t1_slots[es],
                                         pin0->engram_slots + es * 8 * engram_dim,
                                         static_cast<size_t>(V) * engram_dim * sizeof(float),
                                         hipMemcpyHostToDevice, s));
        }
    };

    if (need_cap) {
        if (vg.valid) {
            for (int r = 0; r < tp_size_; ++r) {
                (void)hipSetDevice(r);
                if (vg.exec[r])  { (void)hipGraphExecDestroy(vg.exec[r]);  vg.exec[r]  = nullptr; }
                if (vg.graph[r]) { (void)hipGraphDestroy(vg.graph[r]);     vg.graph[r] = nullptr; }
            }
            vg.valid = false;
        }
        for (int r = 0; r < tp_size_; ++r) upload_inputs(r);
        auto cap = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            record_verify_rank(r, st, V, ix_bucket, want_topk);
            ROQ_HIP_CHECK(hipStreamEndCapture(s, &vg.graph[r]));
            ROQ_HIP_CHECK(hipGraphInstantiate(&vg.exec[r], vg.graph[r], nullptr, nullptr, 0));
        };
        if (tp_size_ == 2) tp2_runner_.run_both(cap);
        else cap(0);
        vg.valid           = true;
        vg.bound_state     = &st;
        vg.bound_kv_cap    = st.kv_capacity;
        vg.bound_ix_bucket = ix_bucket;
        vg.bound_V         = V;
        vg.want_topk       = want_topk;
    }

    auto exec_rank = [&](int r) {
        upload_inputs(r);
        hipStream_t s = ranks_[r].stream;
        auto& sc = ranks_[r].scratch;
        auto* pin = sc.h_io_pin;
        if (use_graph) {
            ROQ_HIP_CHECK(hipGraphLaunch(vg.exec[r], s));
        } else {
            record_verify_rank(r, st, V, ix_bucket, want_topk);
        }
        if (!want_topk) {
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->argmax_val, sc.d_argmax_val, V * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->argmax_idx, sc.d_argmax_idx, V * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        } else {
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->topk_max,  sc.d_v_topk_out_max,  V * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->topk_sum,  sc.d_v_topk_out_sum,  V * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->topk_vals, sc.d_v_topk_out_vals, static_cast<size_t>(V) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(pin->topk_idx,  sc.d_v_topk_out_idx,  static_cast<size_t>(V) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };
    if (tp_size_ == 2) tp2_runner_.run_both(exec_rank);
    else exec_rank(0);

    // 2. Lossless Target Verification (Exact Greedy or Exact Speculative Rejection Sampling!)
    int n_acc = 0;
    int32_t bonus_next = 0;
    if (temperature <= 1e-6f) {
        int32_t pred[8]{};
        if (!want_topk) {
            for (int k = 0; k < V; ++k) {
                int br = (tp_size_ == 2 &&
                          ranks_[1].scratch.h_io_pin->argmax_val[k] > ranks_[0].scratch.h_io_pin->argmax_val[k]) ? 1 : 0;
                pred[k] = ranks_[br].vocab_start + ranks_[br].scratch.h_io_pin->argmax_idx[k];
            }
        } else {
            for (int k = 0; k < V; ++k) {
                int br = (tp_size_ == 2 &&
                          ranks_[1].scratch.h_io_pin->topk_vals[k * 64] > ranks_[0].scratch.h_io_pin->topk_vals[k * 64]) ? 1 : 0;
                pred[k] = ranks_[br].vocab_start + ranks_[br].scratch.h_io_pin->topk_idx[k * 64];
            }
        }
        while (n_acc < n_drafts && pred[n_acc] == verify_ids[n_acc + 1]) ++n_acc;
        bonus_next = pred[n_acc];
    } else {
        int v_starts[2] = {ranks_[0].vocab_start, tp_size_ == 2 ? ranks_[1].vocab_start : 0};
        std::mt19937 rng(static_cast<uint32_t>(rng_state));
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        for (int k = 0; k <= n_drafts; ++k) {
            float smax[2] = {ranks_[0].scratch.h_io_pin->topk_max[k],
                             tp_size_ == 2 ? ranks_[1].scratch.h_io_pin->topk_max[k] : 0.0f};
            float ssum[2] = {ranks_[0].scratch.h_io_pin->topk_sum[k],
                             tp_size_ == 2 ? ranks_[1].scratch.h_io_pin->topk_sum[k] : 0.0f};
            float svals[2][64]{};
            int32_t sidx[2][64]{};
            for (int r = 0; r < tp_size_; ++r) {
                std::memcpy(svals[r], ranks_[r].scratch.h_io_pin->topk_vals + k * 64, 64 * sizeof(float));
                std::memcpy(sidx[r],  ranks_[r].scratch.h_io_pin->topk_idx  + k * 64, 64 * sizeof(int32_t));
            }
            TopKDist dist;
            build_topk_dist_from_shards(tp_size_, v_starts, smax, ssum, svals, sidx,
                                        temperature, top_p, dist, 64);
            if (k == n_drafts) {
                bonus_next = sample_from_topk_dist(dist, rng);
                break;
            }
            int32_t d = verify_ids[k + 1];
            float p_d = topk_dist_prob(dist, d);
            if (u01(rng) < p_d) {
                ++n_acc;
            } else {
                TopKDist q_dirac;
                q_dirac.count = 1;
                q_dirac.ids[0] = d;
                q_dirac.probs[0] = 1.0f;
                bonus_next = sample_residual_topk_dist(dist, q_dirac, rng);
                break;
            }
        }
    }

    // 3. Determine exact KV commit length accounting for EOS & max_emit_tokens
    int commit_len = n_acc + 1;
    for (int k = 0; k < n_acc; ++k) {
        if (verify_ids[k + 1] == cfg_.eos_token_id || (k + 1) >= max_emit_tokens) {
            commit_len = k + 1;
            break;
        }
    }
    const int new_pos = pos + commit_len;
    const int src_row = commit_len - 1;
    st.cur_pos = new_pos;
    st.tok_history.resize(new_pos);

    // 4. O(1) Compressed Indexer Tail Rollback + Commit Next DFly Target State (async on GPU stream!)
    const int H = cfg_.hidden_size;
    const int n_prod = std::min(5, cfg_.dfly_num_hidden_layers);
    auto commit_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        for (int d = 0; d < st.num_dsa; ++d) {
            launch_hy4_indexer_restore_tail(st.ranks[r].ix_k[d], new_pos, s);
        }
        ROQ_HIP_CHECK(hipMemcpyAsync(st.ranks[r].d_dfly_target_hidden,
                                     sc.d_dfly_target_h_all + static_cast<size_t>(src_row) * H,
                                     static_cast<size_t>(H) * sizeof(float),
                                     hipMemcpyDeviceToDevice, s));
        for (int ps = 0; ps < n_prod; ++ps) {
            ROQ_HIP_CHECK(hipMemcpyAsync(st.ranks[r].d_dfly_state_topk[ps],
                                         sc.d_dfly_verify_topk[ps] + static_cast<size_t>(src_row) * cfg_.index_topk,
                                         static_cast<size_t>(cfg_.index_topk) * sizeof(int32_t),
                                         hipMemcpyDeviceToDevice, s));
        }
    };
    if (tp_size_ == 2) tp2_runner_.run_both(commit_rank);
    else commit_rank(0);

    st.dfly_state_valid = true;
    out_n_acc = n_acc;
    out_bonus_next = bonus_next;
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
            if (is_cancelled()) { out_logits.clear(); return; }
            size_t len = std::min<size_t>(max_prefill_chunk_, tokens.size() - off);
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + len);
            std::vector<float> sub;
            run_prefill_chunk(chunk, st, nullptr, nullptr, nullptr, true, &sub);
            std::memcpy(out_logits.data() + off * cfg_.vocab_size, sub.data(), sub.size() * sizeof(float));
        }
    } else {
        for (size_t off = 0; off < tokens.size(); off += max_prefill_chunk_) {
            if (is_cancelled()) { out_logits.clear(); return; }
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
    const int N = static_cast<int>(tokens.size());
    out_next_tokens.resize(N);
    if (N == 0) return;
    if (N == 1 || bf16_ref_mode_) {
        for (int i = 0; i < N; ++i) out_next_tokens[i] = decode_step_greedy(tokens[i], *states[i]);
        return;
    }

    // True batched decode on AMD gfx1201 in chunks of <= kMaxB (16): shares all 42 layers' weights!
    const int H = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int K_top = cfg_.num_experts_per_tok;
    const int H_lat = cfg_.moe_hidden_size;
    const int I_moe = cfg_.moe_intermediate_size;
    const int local_E = cfg_.n_routed_experts / tp_size_;
    const int engram_dim = cfg_.engram_total_dim();
    const int num_layers = cfg_.num_hidden_layers;
    const int num_dsa = cfg_.num_dsa_layers();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));

    for (int off = 0; off < N; off += Hy4BatchIoPin::kMaxB) {
        const int B = std::min(Hy4BatchIoPin::kMaxB, N - off);
        if (B == 1) {
            out_next_tokens[off] = decode_step_greedy(tokens[off], *states[off]);
            continue;
        }
        std::vector<HyV4FlashSequenceState*> hst(B);
        int max_pos = 0;
        for (int b = 0; b < B; ++b) {
            hst[b] = dynamic_cast<HyV4FlashSequenceState*>(states[off + b]);
            if (!hst[b]->ensure_capacity(hst[b]->cur_pos + 1)) {
                throw std::runtime_error("Hy4.1 decode_batch_greedy exceeded max_ctx=" + std::to_string(hst[b]->max_ctx));
            }
            max_pos = std::max(max_pos, hst[b]->cur_pos);
        }

        // 1. Update token history & compute Engram lookups for all B sequences
        auto* bp0 = ranks_[0].scratch.h_batch_pin;
        std::vector<int32_t> ng_ids;
        std::vector<uint8_t> ple_mask;
        for (int b = 0; b < B; ++b) {
            const int pos = hst[b]->cur_pos;
            hst[b]->tok_history.push_back(tokens[off + b]);
            build_ngram_window(hst[b]->tok_history, pos, 1, cfg_.engram_max_ngram_size,
                               cfg_.engram_pad_id, cfg_.image_token_id, cfg_.video_token_id,
                               ng_ids, ple_mask);
            bp0->tokens[b]       = tokens[off + b];
            bp0->ple_mask[b]     = ple_mask[0];
            bp0->seq_kv_pos[b]   = pos;
            bp0->seq_rope_pos[b] = pos + hst[b]->rope_delta;
            bp0->seq_kv_cap[b]   = hst[b]->kv_capacity;
            bp0->seq_swa_cap[b]  = hst[b]->ranks[0].swa_kv[0].capacity;
            bp0->seq_ix_cap[b]   = hst[b]->ranks[0].ix_k[0].capacity_groups;
            for (size_t es = 0; es < engram_tables_.size(); ++es) {
                engram_tables_[es].lookup_rows(ng_ids.data(), 1,
                    ranks_[0].scratch.h_engram_pin + (es * B + b) * engram_dim);
            }
        }

        const int max_g = max_pos >> 2;
        const int ix_stride = std::max(4096, max_g + 16);
        const bool use_fp8 = (hst[0]->kv_codec != KVCodec::BF16);
        const bool ft_lm = is_ft_codec(ranks_[0].lm_head.codec) && !ranks_[0].lm_head.lora;

        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r].scratch.ensure_ix_scores(B, ix_stride, r);
        }

        auto run_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            auto* bp = sc.h_batch_pin;
            hipStream_t s = rk.stream;

            // Stage rank-specific KV/Indexer pointer tables into pinned memory
            for (int l = 0; l < num_layers; ++l) {
                const auto& lw = rk.layers[l];
                for (int b = 0; b < B; ++b) {
                    const auto& kv = lw.is_swa ? hst[b]->ranks[r].swa_kv[lw.swa_slot]
                                               : hst[b]->ranks[r].dsa_kv[lw.dsa_slot];
                    const int idx = l * B + b;
                    bp->ckv_fp8_ptrs[idx]  = kv.d_ckv_fp8;
                    bp->ckv_sc_ptrs[idx]   = kv.d_ckv_scale;
                    bp->ckv_bf16_ptrs[idx] = kv.d_ckv_bf16;
                    bp->krot_ptrs[idx]     = kv.d_krot_bf16;
                }
            }
            for (int d = 0; d < num_dsa; ++d) {
                for (int b = 0; b < B; ++b) {
                    const auto& ix = hst[b]->ranks[r].ix_k[d];
                    const int idx = d * B + b;
                    bp->ix_kg_ptrs[idx] = ix.d_k_groups;
                    bp->ix_tk_ptrs[idx] = ix.d_tail_keys;
                    bp->ix_tp_ptrs[idx] = ix.d_tail_pos3;
                    bp->ix_rk_ptrs[idx] = ix.d_recent_keys;
                    bp->ix_rp_ptrs[idx] = ix.d_recent_pos3;
                }
            }

            // Bulk async H2D uploads before layer loop
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, bp0->tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_ple_mask, bp0->ple_mask, B, hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_kv_pos,   bp0->seq_kv_pos,   B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_rope_pos, bp0->seq_rope_pos, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_kv_cap,   bp0->seq_kv_cap,   B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_swa_cap,  bp0->seq_swa_cap,  B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_ix_cap,   bp0->seq_ix_cap,   B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            const size_t n_kvp = static_cast<size_t>(num_layers) * B;
            const size_t n_ixp = static_cast<size_t>(num_dsa) * B;
            if (use_fp8) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ckv_fp8_ptrs, bp->ckv_fp8_ptrs, n_kvp * sizeof(uint8_t*), hipMemcpyHostToDevice, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ckv_sc_ptrs,  bp->ckv_sc_ptrs,  n_kvp * sizeof(uint8_t*), hipMemcpyHostToDevice, s));
            } else {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ckv_bf16_ptrs, bp->ckv_bf16_ptrs, n_kvp * sizeof(uint16_t*), hipMemcpyHostToDevice, s));
            }
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_krot_ptrs,  bp->krot_ptrs,  n_kvp * sizeof(uint16_t*), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_kg_ptrs, bp->ix_kg_ptrs, n_ixp * sizeof(uint16_t*), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_tk_ptrs, bp->ix_tk_ptrs, n_ixp * sizeof(float*),    hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_tp_ptrs, bp->ix_tp_ptrs, n_ixp * sizeof(int32_t*),  hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_rk_ptrs, bp->ix_rk_ptrs, n_ixp * sizeof(float*),    hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_rp_ptrs, bp->ix_rp_ptrs, n_ixp * sizeof(int32_t*),  hipMemcpyHostToDevice, s));
            for (size_t es = 0; es < engram_tables_.size(); ++es) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_t1_slots[es],
                                             ranks_[0].scratch.h_engram_pin + es * B * engram_dim,
                                             static_cast<size_t>(B) * engram_dim * sizeof(float),
                                             hipMemcpyHostToDevice, s));
            }

            launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                       sc.d_tokens, sc.d_hc_streams, B, H, hc, s);

            for (int l = 0; l < num_layers; ++l) {
                const auto& lw = rk.layers[l];
                if (lw.engram.present) {
                    const int es = lw.engram.engram_slot;
                    launch_hy4_engram_head_norm(sc.d_engram_t1_slots[es], lw.engram.d_head_norms, sc.d_engram_norm,
                                                B, cfg_.engram_num_heads(), cfg_.engram_head_dim(), cfg_.rms_norm_eps, s);
                    const DeviceMatrix* ems[2] = {&lw.engram.key_projs_cat, &lw.engram.value_proj};
                    float* eos[2]              = {sc.d_engram_keys, sc.d_engram_val};
                    run_linear_reuse(r, sc.d_engram_norm, B, 2, ems, eos);
                    launch_hy4_add_bias_inplace(sc.d_engram_keys, lw.engram.d_key_bias_cat, B, hc * H, s);
                    launch_hy4_add_bias_inplace(sc.d_engram_val, lw.engram.d_value_bias, B, H, s);
                    launch_hy4_engram_gate_add(sc.d_hc_streams, sc.d_engram_keys, sc.d_engram_val,
                                               lw.engram.d_norm_key, lw.engram.d_norm_query,
                                               lw.engram.d_pre_gamma, lw.engram.d_hc_scales,
                                               sc.d_ple_mask, B, H, hc, cfg_.rms_norm_eps, s);
                }

                launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_attn_fn, lw.d_hc_attn_base, lw.d_hc_attn_scale,
                                   lw.d_input_norm, sc.d_hc_post, sc.d_x_sub,
                                   B, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

                {
                    const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
                    float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
                    run_linear_reuse(r, sc.d_x_sub, B, 3, ams, aos);
                }
                launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, B, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
                run_linear(r, lw.q_b_proj, sc.d_q_resid, sc.d_q_full, B, false);

                const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
                launch_hy4_split_q_mrope_batch(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                               B, 1, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                               theta, sc.d_b_seq_rope_pos, s);

                const int kv_off = l * B;
                const int32_t* cap_arr = lw.is_swa ? sc.d_b_seq_swa_cap : sc.d_b_seq_kv_cap;
                launch_hy4_kv_norm_mrope_write_batch(sc.d_kv_raw, lw.d_kv_a_norm,
                                                     sc.d_b_ckv_fp8_ptrs + kv_off, sc.d_b_ckv_sc_ptrs + kv_off,
                                                     sc.d_b_ckv_bf16_ptrs + kv_off, sc.d_b_krot_ptrs + kv_off,
                                                     cap_arr, sc.d_b_seq_kv_pos, sc.d_b_seq_rope_pos,
                                                     B, 1, lw.is_swa, use_fp8, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                                     theta, cfg_.rms_norm_eps, s);

                const int32_t* topk_ptr = nullptr;
                if (!lw.is_swa) {
                    const int ix_off = lw.dsa_slot * B;
                    run_linear(r, lw.ix_wq_b, sc.d_q_resid, sc.d_ix_q, B, false);
                    launch_hy4_mrope_interleaved_batch(sc.d_ix_q, B, 1, cfg_.index_n_heads, cfg_.index_head_dim,
                                                       cfg_.qk_rope_head_dim, cfg_.rope_theta_dsa, sc.d_b_seq_rope_pos, s);
                    run_linear(r, lw.ix_wk, sc.d_x_sub, sc.d_ix_k, B, false);
                    launch_hy4_rmsnorm(sc.d_ix_k, lw.d_ix_tok_k_norm, sc.d_ix_k, B, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
                    launch_hy4_indexer_pool_and_store_batch(sc.d_ix_k, lw.d_ix_w_val, lw.d_ix_w_gate,
                                                            lw.d_ix_pos_bias, lw.d_ix_key_norm,
                                                            sc.d_b_ix_kg_ptrs + ix_off, sc.d_b_ix_tk_ptrs + ix_off,
                                                            sc.d_b_ix_tp_ptrs + ix_off, sc.d_b_ix_rk_ptrs + ix_off,
                                                            sc.d_b_ix_rp_ptrs + ix_off, sc.d_b_seq_ix_cap,
                                                            sc.d_b_seq_kv_pos, sc.d_b_seq_rope_pos,
                                                            B, 1, cfg_.rope_theta_dsa, cfg_.rms_norm_eps, s);
                    run_linear(r, lw.ix_head_w_proj, sc.d_x_sub, sc.d_ix_w, B, false);
                    launch_hy4_indexer_score_and_select_batch(sc.d_ix_q, sc.d_ix_w,
                                                              sc.d_b_ix_kg_ptrs + ix_off,
                                                              sc.d_ix_scores, sc.d_topk_tokens,
                                                              sc.d_b_seq_kv_pos, B, 1, max_g,
                                                              cfg_.index_n_heads, cfg_.index_head_dim,
                                                              cfg_.index_topk, sc.ix_scores_cap, s);
                    topk_ptr = sc.d_topk_tokens;
                }

                launch_hy4_mla_absorb_q(sc.d_q_nope, lw.d_w_uk_t, lw.kv_b_codec, sc.d_q_abs,
                                        B, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
                launch_hy4_mla_absorbed_attn_batch(sc.d_q_abs, sc.d_q_rot, lw.d_sinks,
                                                   sc.d_b_ckv_fp8_ptrs + kv_off, sc.d_b_ckv_sc_ptrs + kv_off,
                                                   sc.d_b_ckv_bf16_ptrs + kv_off, sc.d_b_krot_ptrs + kv_off,
                                                   cap_arr, sc.d_b_seq_kv_pos, topk_ptr, cfg_.index_topk,
                                                   sc.d_o_lat, sc.d_mla_split, B, 1, lw.is_swa, use_fp8,
                                                   lw.local_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                                   cfg_.sliding_window, attn_scale, max_pos, s, false);
                launch_hy4_mla_expand_o_gated(sc.d_o_lat, lw.d_w_uv, lw.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                              B, lw.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
                run_linear(r, lw.o_proj, sc.d_attn_out, sc.d_sub_out, B, false);
                if (tp_size_ == 2 && B <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                                 B, H, hc, cfg_.rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(B) * H, s);
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                            B, H, hc, cfg_.rms_norm_eps, s);
                }

                launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                                   lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                                   B, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

                if (!lw.is_moe) {
                    const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
                    float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
                    run_linear_reuse(r, sc.d_x_sub, B, 2, dms, dos);
                    launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                      static_cast<int64_t>(B) * lw.dense_gate.rows, s);
                    run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, B, false);
                } else {
                    launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                             lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                             B, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
                    const DeviceMatrix* mms[3] = {&lw.pre_expert_proj, &lw.shared_gate, &lw.shared_up};
                    float* mos[3]              = {sc.d_routed_in, sc.d_dense_g, sc.d_dense_u};
                    run_linear_reuse(r, sc.d_x_sub, B, 3, mms, mos);
                    const int e0 = r * local_E;
                    launch_roq_ft_moe_forward(sc.d_routed_in, sc.d_router_ids, sc.d_router_w,
                                              lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                              lw.experts_w13.codec, lw.experts_w2.codec,
                                              lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                              lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                              sc.d_moe_mid, sc.d_routed_out,
                                              B, H_lat, I_moe, H_lat, e0, local_E, K_top,
                                              FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
                    run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, B, false);
                    launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                      static_cast<int64_t>(B) * lw.shared_gate.rows, s);
                    run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_sub_out, B, true);
                }

                if (tp_size_ == 2 && B <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                                 B, H, hc, cfg_.rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(B) * H, s);
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                            B, H, hc, cfg_.rms_norm_eps, s);
                }
            }

            launch_hy4_hc_head_norm(sc.d_hc_streams, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                                    rk.d_final_norm, sc.d_x_sub, B, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);

            if (ft_lm) {
                launch_roq_ft_lm_head_argmax(sc.d_x_sub, rk.lm_head.d_ptr, rk.lm_head.codec,
                                             rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                             B, rk.vocab_count, H,
                                             sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                             sc.d_argmax_val, sc.d_argmax_idx, s);
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->argmax_val, sc.d_argmax_val, B * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->argmax_idx, sc.d_argmax_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            } else {
                run_linear(r, rk.lm_head, sc.d_x_sub, sc.d_logits, B, false);
                launch_roq_logits_topk_sumexp(sc.d_logits, B, rk.vocab_count,
                                              1.0f, nullptr,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_v_topk_blk_max, sc.d_v_topk_blk_sum,
                                              sc.d_v_topk_out_vals, sc.d_v_topk_out_idx,
                                              sc.d_v_topk_out_max, sc.d_v_topk_out_sum, s);
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_vals, sc.d_v_topk_out_vals, static_cast<size_t>(B) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_idx,  sc.d_v_topk_out_idx,  static_cast<size_t>(B) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        };

        if (tp_size_ == 2) tp2_runner_.run_both(run_rank);
        else run_rank(0);

        for (int b = 0; b < B; ++b) {
            hst[b]->cur_pos += 1;
            hst[b]->dfly_state_valid = false;
            if (ft_lm) {
                int br = (tp_size_ == 2 &&
                          ranks_[1].scratch.h_batch_pin->argmax_val[b] > ranks_[0].scratch.h_batch_pin->argmax_val[b]) ? 1 : 0;
                out_next_tokens[off + b] = ranks_[br].vocab_start + ranks_[br].scratch.h_batch_pin->argmax_idx[b];
            } else {
                int br = (tp_size_ == 2 &&
                          ranks_[1].scratch.h_batch_pin->topk_vals[b * 64] > ranks_[0].scratch.h_batch_pin->topk_vals[b * 64]) ? 1 : 0;
                out_next_tokens[off + b] = ranks_[br].vocab_start + ranks_[br].scratch.h_batch_pin->topk_idx[b * 64];
            }
        }
    }
}

void HyV4FlashEngine::prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                                       ISequenceState& state,
                                       std::vector<float>& out_logits,
                                       int /*checkpoint_rel_pos*/) {
    forward(suffix_tokens, state, out_logits, false);
}

void HyV4FlashEngine::decode_batch_spec(const std::vector<SpecBatchSeqInput>& seqs,
                                        int mtp_steps,
                                        std::vector<SpecBatchSeqResult>& out_results) {
    const int B_in = static_cast<int>(seqs.size());
    out_results.assign(B_in, SpecBatchSeqResult{});
    if (B_in == 0) return;

    const int Q_W = cfg_.dfly_query_width(); // 7
    const int n_drafts = std::clamp(mtp_steps > 0 ? mtp_steps : cfg_.dfly_num_spec_tokens(),
                                    1, cfg_.dfly_num_spec_tokens());
    const int V = n_drafts + 1;
    const int need_span = std::max(V, Q_W);

    // Helper for 1-token fallback when DFly is unavailable or near max_ctx ceiling
    auto fallback_one = [&](int idx) {
        const auto& sq = seqs[idx];
        auto* st = dynamic_cast<HyV4FlashSequenceState*>(sq.state);
        uint64_t rng_s = sq.rng_seed;
        int32_t next_tok = run_decode_step(sq.last_tok, *st, sq.temperature, sq.top_p, rng_s);
        auto& res = out_results[idx];
        res.tokens = {next_tok};
        res.fed_tokens = {sq.last_tok};
        res.drafted = 0;
        res.accepted = 0;
    };

    if (!has_mtp_ || bf16_ref_mode_) {
        for (int i = 0; i < B_in; ++i) fallback_one(i);
        return;
    }

    // B == 1 Fast Path: exact Static HIP Graph DFly2.1 (ZERO regression vs solo!)
    if (B_in == 1) {
        const auto& sq = seqs[0];
        auto* st = dynamic_cast<HyV4FlashSequenceState*>(sq.state);
        const int32_t eos_id = (sq.eos_id >= 0) ? sq.eos_id : cfg_.eos_token_id;
        if (!st->dfly_state_valid || st->cur_pos + need_span > st->max_ctx ||
            !st->ensure_capacity(st->cur_pos + need_span) || eos_id != cfg_.eos_token_id) {
            if (!st->dfly_state_valid || st->cur_pos + need_span > st->max_ctx ||
                !st->ensure_capacity(st->cur_pos + need_span)) {
                fallback_one(0);
                return;
            }
        } else {
            std::vector<int32_t> drafts;
            run_dfly_draft_step(sq.last_tok, *st, n_drafts, drafts);
            std::vector<int32_t> verify_ids(V);
            verify_ids[0] = sq.last_tok;
            for (int k = 0; k < n_drafts; ++k) verify_ids[k + 1] = drafts[k];

            uint64_t rng_s = sq.rng_seed;
            int n_acc = 0;
            int32_t bonus_next = 0;
            const int max_emit = std::max(1, sq.max_emit);
            run_dfly_verify_step(verify_ids, *st, sq.temperature, sq.top_p, rng_s, n_acc, bonus_next, max_emit);

            auto& res = out_results[0];
            res.drafted = n_drafts;
            res.accepted = n_acc;
            bool stopped = false;
            for (int k = 0; k < n_acc; ++k) {
                res.fed_tokens.push_back(verify_ids[k]);
                int32_t dt = verify_ids[k + 1];
                res.tokens.push_back(dt);
                if (dt == eos_id || static_cast<int>(res.tokens.size()) >= max_emit) {
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                res.fed_tokens.push_back(verify_ids[n_acc]);
                res.tokens.push_back(bonus_next);
            }
            return;
        }
    }

    // Partition active sequences into DFly-ready batches (<= 8) vs rare fallback sequences
    std::vector<int> ready_idxs;
    ready_idxs.reserve(B_in);
    for (int i = 0; i < B_in; ++i) {
        auto* st = dynamic_cast<HyV4FlashSequenceState*>(seqs[i].state);
        if (!st->dfly_state_valid || st->cur_pos + need_span > st->max_ctx ||
            !st->ensure_capacity(st->cur_pos + need_span)) {
            fallback_one(i);
        } else {
            ready_idxs.push_back(i);
        }
    }
    if (ready_idxs.empty()) return;

    const int H = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int K_top = cfg_.num_experts_per_tok;
    const int H_lat = cfg_.moe_hidden_size;
    const int I_moe = cfg_.moe_intermediate_size;
    const int local_E = cfg_.n_routed_experts / tp_size_;
    const int engram_dim = cfg_.engram_total_dim();
    const int num_layers = cfg_.num_hidden_layers;
    const int num_dsa = cfg_.num_dsa_layers();
    const int n_dfly = cfg_.dfly_num_hidden_layers; // 5
    const int draft_topk_stride = cfg_.dfly_draft_topk_stride(); // 2112
    const int lc_rank = cfg_.dfly_logit_correction_rank;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.qk_head_dim()));

    // Map dsa_slot -> full layer index (for DFly shared target DSA KV lookup!)
    int dsa_to_layer[12]{};
    for (int l = 0; l < num_layers; ++l) {
        if (!ranks_[0].layers[l].is_swa) dsa_to_layer[ranks_[0].layers[l].dsa_slot] = l;
    }

    for (size_t off = 0; off < ready_idxs.size(); off += Hy4BatchIoPin::kMaxSpecB) {
        const int B = static_cast<int>(std::min<size_t>(Hy4BatchIoPin::kMaxSpecB, ready_idxs.size() - off));
        // Adaptive draft depth for 512E (top_k=16) MoE bandwidth optimality when B >= 2:
        //   DFly2.1 attention is strictly causal across query slots, so truncating Q_W_eff
        //   to max(3, n_drafts_eff) produces identical logits on drafted slots while cutting
        //   Stage-1 DFly FLOPs 2.3x, LC syncs 2.3-3.5x, and Stage-2 512E MoE reads ~2x!
        static const int env_dfly_bk = []() {
            const char* env = std::getenv("ROQ_DFLY_BATCH_K");
            return env ? std::atoi(env) : 0;
        }();
        const int k_cap = (env_dfly_bk > 0) ? env_dfly_bk : ((B >= 5) ? 2 : 3);
        const int n_drafts_b = (B >= 2) ? std::max(1, std::min(n_drafts, k_cap)) : n_drafts;
        const int V_b        = n_drafts_b + 1;
        const int Q_W_b      = (B >= 2) ? std::min(Q_W, std::max(3, n_drafts_b)) : Q_W;
        const int T_draft    = B * Q_W_b;
        const int T_ver      = B * V_b;

        std::vector<HyV4FlashSequenceState*> hst(B);
        std::vector<int> saved_pos(B);
        bool any_stoch = false;
        int max_pos_end = 0;
        for (int b = 0; b < B; ++b) {
            const auto& sq = seqs[ready_idxs[off + b]];
            hst[b] = dynamic_cast<HyV4FlashSequenceState*>(sq.state);
            saved_pos[b] = hst[b]->cur_pos;
            max_pos_end = std::max(max_pos_end, saved_pos[b] + std::max(V_b, Q_W_b) - 1);
            if (sq.temperature > 1e-6f) any_stoch = true;
        }

        const bool use_fp8 = (hst[0]->kv_codec != KVCodec::BF16);
        const bool ft_lm = is_ft_codec(ranks_[0].lm_head.codec) && !ranks_[0].lm_head.lora;
        // For T_ver > 8, ALWAYS use WMMA lm_head + top-k (1 weight pass) instead of GEMV lm_head_argmax!
        const bool want_topk = any_stoch || !ft_lm || (T_ver > 8);
        const int max_g = max_pos_end >> 2;
        const int ix_stride = std::max(4096, max_g + 16);
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r].scratch.ensure_ix_scores(T_ver, ix_stride, r);
        }

        auto* bp0 = ranks_[0].scratch.h_batch_pin;
        for (int b = 0; b < B; ++b) {
            const auto& sq = seqs[ready_idxs[off + b]];
            bp0->tokens[b * Q_W_b] = sq.last_tok;
            for (int j = 1; j < Q_W_b; ++j) bp0->tokens[b * Q_W_b + j] = cfg_.dfly_mask_token_id;
            bp0->seq_kv_pos[b]   = saved_pos[b];
            bp0->seq_rope_pos[b] = saved_pos[b] + hst[b]->rope_delta;
            bp0->seq_kv_cap[b]   = hst[b]->kv_capacity;
            bp0->seq_swa_cap[b]  = hst[b]->ranks[0].swa_kv[0].capacity;
            bp0->seq_ix_cap[b]   = hst[b]->ranks[0].ix_k[0].capacity_groups;
        }

        // ====================================================================
        // STAGE 1: Batched 5-Layer DFly2.1 Draft Block (T_draft = B * 7 <= 56)
        //          + Batched Rank-128 Logit Correction (n_drafts steps of B)
        // ====================================================================
        auto run_draft_block = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            const auto& df = rk.dfly;
            auto* bp = sc.h_batch_pin;
            hipStream_t s = rk.stream;

            // Stage ALL 42 layers' KV pointers + 12 DSA indexer pointers + DFly target_h & topk pointers ONCE!
            for (int l = 0; l < num_layers; ++l) {
                const auto& lw = rk.layers[l];
                for (int b = 0; b < B; ++b) {
                    const auto& kv = lw.is_swa ? hst[b]->ranks[r].swa_kv[lw.swa_slot]
                                               : hst[b]->ranks[r].dsa_kv[lw.dsa_slot];
                    const int idx = l * B + b;
                    bp->ckv_fp8_ptrs[idx]  = kv.d_ckv_fp8;
                    bp->ckv_sc_ptrs[idx]   = kv.d_ckv_scale;
                    bp->ckv_bf16_ptrs[idx] = kv.d_ckv_bf16;
                    bp->krot_ptrs[idx]     = kv.d_krot_bf16;
                }
            }
            for (int d = 0; d < num_dsa; ++d) {
                for (int b = 0; b < B; ++b) {
                    const auto& ix = hst[b]->ranks[r].ix_k[d];
                    const int idx = d * B + b;
                    bp->ix_kg_ptrs[idx] = ix.d_k_groups;
                    bp->ix_tk_ptrs[idx] = ix.d_tail_keys;
                    bp->ix_tp_ptrs[idx] = ix.d_tail_pos3;
                    bp->ix_rk_ptrs[idx] = ix.d_recent_keys;
                    bp->ix_rp_ptrs[idx] = ix.d_recent_pos3;
                }
            }
            for (int b = 0; b < B; ++b) {
                bp->dfly_target_h_ptrs[b] = hst[b]->ranks[r].d_dfly_target_hidden;
                for (int l = 0; l < n_dfly; ++l) {
                    bp->dfly_state_topk_ptrs[l * B + b] = hst[b]->ranks[r].d_dfly_state_topk[l];
                }
            }

            const size_t n_kvp = static_cast<size_t>(num_layers) * B;
            const size_t n_ixp = static_cast<size_t>(num_dsa) * B;
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, bp0->tokens, T_draft * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_kv_pos,   bp0->seq_kv_pos,   B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_rope_pos, bp0->seq_rope_pos, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_kv_cap,   bp0->seq_kv_cap,   B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_swa_cap,  bp0->seq_swa_cap,  B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_seq_ix_cap,   bp0->seq_ix_cap,   B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            if (use_fp8) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ckv_fp8_ptrs, bp->ckv_fp8_ptrs, n_kvp * sizeof(uint8_t*), hipMemcpyHostToDevice, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ckv_sc_ptrs,  bp->ckv_sc_ptrs,  n_kvp * sizeof(uint8_t*), hipMemcpyHostToDevice, s));
            } else {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ckv_bf16_ptrs, bp->ckv_bf16_ptrs, n_kvp * sizeof(uint16_t*), hipMemcpyHostToDevice, s));
            }
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_krot_ptrs,  bp->krot_ptrs,  n_kvp * sizeof(uint16_t*), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_kg_ptrs, bp->ix_kg_ptrs, n_ixp * sizeof(uint16_t*), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_tk_ptrs, bp->ix_tk_ptrs, n_ixp * sizeof(float*),    hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_tp_ptrs, bp->ix_tp_ptrs, n_ixp * sizeof(int32_t*),  hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_rk_ptrs, bp->ix_rk_ptrs, n_ixp * sizeof(float*),    hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_ix_rp_ptrs, bp->ix_rp_ptrs, n_ixp * sizeof(int32_t*),  hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_dfly_target_h_ptrs,   bp->dfly_target_h_ptrs,
                                         B * sizeof(const float*), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_dfly_state_topk_ptrs, bp->dfly_state_topk_ptrs,
                                         static_cast<size_t>(n_dfly) * B * sizeof(const int32_t*), hipMemcpyHostToDevice, s));

            // 1. Embed [B * Q_W] -> d_dfly_hidden [B * Q_W, H]
            launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                       sc.d_tokens, sc.d_dfly_hidden, T_draft, H, 1, s);

            // 2. mtp_fusion (`fuse012`) batched across B sequences
            launch_hy4_dfly_fuse012_cat_batch(sc.d_dfly_hidden, sc.d_b_dfly_target_h_ptrs,
                                              df.d_enorm, df.d_hnorm, sc.d_dfly_cat6144,
                                              B, Q_W_b, H, cfg_.dfly_rms_norm_eps, s);
            run_linear(r, df.eh_proj, sc.d_dfly_cat6144, sc.d_dfly_fused, B, false);
            launch_hy4_dfly_fuse012_add_batch(sc.d_dfly_hidden, sc.d_dfly_fused,
                                              df.d_gate, df.d_gate1, df.d_gate2, B, Q_W_b, H, s);

            // 3. Build external causal sparse top-k for all (5 layers x B seqs x Q_W_b slots) in ONE launch!
            launch_hy4_dfly_build_topk_batch(sc.d_b_dfly_state_topk_ptrs, sc.d_dfly_draft_topk_all,
                                             sc.d_b_seq_kv_pos, B, n_dfly, Q_W_b,
                                             cfg_.dfly_target_index_topk, draft_topk_stride, s);

            // 4. 5 Dense DFly Layers (T_draft = B * Q_W_b -> full WMMA GEMM across all B sequences!)
            for (int i = 0; i < n_dfly; ++i) {
                const auto& dl = df.layers[i];
                const int kv_off = dsa_to_layer[dl.target_dsa_slot] * B;
                const int32_t* layer_topk = sc.d_dfly_draft_topk_all +
                    static_cast<size_t>(i) * T_draft * draft_topk_stride;

                launch_hy4_rmsnorm(sc.d_dfly_hidden, dl.d_input_norm, sc.d_x_sub, T_draft, H, cfg_.dfly_rms_norm_eps, s);
                {
                    const DeviceMatrix* ams[3] = {&dl.gate_proj, &dl.q_a_proj, &dl.kv_a_proj};
                    float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
                    run_linear_reuse(r, sc.d_x_sub, T_draft, 3, ams, aos);
                }
                launch_hy4_rmsnorm(sc.d_q_resid, dl.d_q_a_norm, sc.d_q_resid, T_draft, cfg_.q_lora_rank, cfg_.dfly_rms_norm_eps, s);
                run_linear(r, dl.q_b_proj, sc.d_q_resid, sc.d_q_full, T_draft, false);

                launch_hy4_split_q_mrope_batch(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                               B, Q_W_b, dl.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                               cfg_.rope_theta_dsa, sc.d_b_seq_rope_pos, s);
                launch_hy4_kv_norm_mrope_write_batch(sc.d_kv_raw, dl.d_kv_a_norm,
                                                     sc.d_b_ckv_fp8_ptrs + kv_off, sc.d_b_ckv_sc_ptrs + kv_off,
                                                     sc.d_b_ckv_bf16_ptrs + kv_off, sc.d_b_krot_ptrs + kv_off,
                                                     sc.d_b_seq_kv_cap, sc.d_b_seq_kv_pos, sc.d_b_seq_rope_pos,
                                                     B, Q_W_b, false, use_fp8, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                                     cfg_.rope_theta_dsa, cfg_.dfly_rms_norm_eps, s);

                launch_hy4_mla_absorb_q(sc.d_q_nope, dl.d_w_uk_t, dl.kv_b_codec, sc.d_q_abs,
                                        T_draft, dl.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
                launch_hy4_mla_absorbed_attn_batch(sc.d_q_abs, sc.d_q_rot, dl.d_sinks,
                                                   sc.d_b_ckv_fp8_ptrs + kv_off, sc.d_b_ckv_sc_ptrs + kv_off,
                                                   sc.d_b_ckv_bf16_ptrs + kv_off, sc.d_b_krot_ptrs + kv_off,
                                                   sc.d_b_seq_kv_cap, sc.d_b_seq_kv_pos, layer_topk, draft_topk_stride,
                                                   sc.d_o_lat, sc.d_mla_split, B, Q_W_b, false, use_fp8,
                                                   dl.local_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                                   cfg_.sliding_window, attn_scale, max_pos_end, s, /*explicit_topk=*/true);
                launch_hy4_mla_expand_o_gated(sc.d_o_lat, dl.d_w_uv, dl.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                              T_draft, dl.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
                run_linear(r, dl.o_proj, sc.d_attn_out, sc.d_sub_out, T_draft, false);
                if (tp_size_ == 2 && T_draft <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_dfly_hidden, sc.d_sub_out, nullptr, dl.d_post_attn_norm,
                                                 T_draft, H, 1, cfg_.dfly_rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T_draft) * H, s);
                    launch_hy4_dfly_res_add_norm(sc.d_dfly_hidden, sc.d_sub_out, dl.d_post_attn_norm,
                                                 T_draft, H, cfg_.dfly_rms_norm_eps, s);
                }

                launch_hy4_rmsnorm(sc.d_dfly_hidden, dl.d_post_attn_ln, sc.d_x_sub, T_draft, H, cfg_.dfly_rms_norm_eps, s);
                {
                    const DeviceMatrix* dms[2] = {&dl.mlp_gate, &dl.mlp_up};
                    float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
                    run_linear_reuse(r, sc.d_x_sub, T_draft, 2, dms, dos);
                }
                launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                  static_cast<int64_t>(T_draft) * dl.mlp_gate.rows, s);
                run_linear(r, dl.mlp_down, sc.d_dense_g, sc.d_sub_out, T_draft, false);
                if (tp_size_ == 2 && T_draft <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_dfly_hidden, sc.d_sub_out, nullptr, nullptr,
                                                 T_draft, H, 1, cfg_.dfly_rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T_draft) * H, s);
                    launch_hy4_vec_add_inplace(sc.d_dfly_hidden, sc.d_sub_out, static_cast<int64_t>(T_draft) * H, s);
                }
            }

            // 5. Final DFly RMSNorm + Batched Target lm_head -> sc.d_logits [B * Q_W, V_local]
            launch_hy4_rmsnorm(sc.d_dfly_hidden, df.d_final_norm, sc.d_dfly_hidden, T_draft, H, cfg_.dfly_rms_norm_eps, s);
            run_linear(r, rk.lm_head, sc.d_dfly_hidden, sc.d_logits, T_draft, false);
        };
        if (tp_size_ == 2) tp2_runner_.run_both(run_draft_block);
        else run_draft_block(0);

        // Autoregressive Rank-128 Logit Correction (batched across all B sequences per step!)
        std::vector<int32_t> verify_ids(T_ver);
        std::vector<int32_t> prev_tok(B);
        for (int b = 0; b < B; ++b) {
            prev_tok[b] = seqs[ready_idxs[off + b]].last_tok;
            verify_ids[b * V_b] = prev_tok[b];
        }

        if (ranks_[0].dfly.has_lc) {
            for (int step = 0; step < n_drafts_b; ++step) {
                for (int b = 0; b < B; ++b) bp0->tokens[b] = prev_tok[b];
                auto run_lc = [&](int r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    auto& rk = ranks_[r];
                    auto& sc = rk.scratch;
                    const auto& df = rk.dfly;
                    auto* bp = sc.h_batch_pin;
                    hipStream_t s = rk.stream;
                    const float slot_sc = (step < static_cast<int>(df.h_slot_scale.size())) ? df.h_slot_scale[step] : 1.0f;

                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, bp0->tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
                    launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                               sc.d_tokens, sc.d_dfly_prev_emb, B, H, 1, s);
                    launch_hy4_dfly_lc_cat_batch(sc.d_dfly_hidden, sc.d_dfly_prev_emb,
                                                 df.d_lc_hidden_norm, df.d_lc_embed_norm, sc.d_dfly_cat6144,
                                                 B, Q_W_b, step, H, cfg_.dfly_rms_norm_eps, s);
                    {
                        const DeviceMatrix* lms[2] = {&df.lc_gate, &df.lc_up};
                        float* los[2]              = {sc.d_dfly_lc_g, sc.d_dfly_lc_u};
                        run_linear_reuse(r, sc.d_dfly_cat6144, B, 2, lms, los);
                    }
                    launch_hy4_swiglu(sc.d_dfly_lc_g, sc.d_dfly_lc_u, sc.d_dfly_lc_g,
                                      static_cast<int64_t>(B) * df.lc_gate.rows, s);
                    run_linear(r, df.lc_down, sc.d_dfly_lc_g, sc.d_dfly_lc_low, B, false);
                    if (tp_size_ == 2) comm_.allreduce_sum(r, sc.d_dfly_lc_low, B * lc_rank, s);
                    launch_hy4_dfly_lc_add_argmax_batch(sc.d_logits, df.lc_out_proj.d_ptr, df.lc_out_proj.codec,
                                                        sc.d_dfly_lc_low, slot_sc, B, Q_W_b, step,
                                                        rk.vocab_count, lc_rank,
                                                        sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                                        sc.d_argmax_val, sc.d_argmax_idx, s);
                    ROQ_HIP_CHECK(hipMemcpyAsync(bp->argmax_val, sc.d_argmax_val, B * sizeof(float), hipMemcpyDeviceToHost, s));
                    ROQ_HIP_CHECK(hipMemcpyAsync(bp->argmax_idx, sc.d_argmax_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    ROQ_HIP_CHECK(hipStreamSynchronize(s));
                };
                if (tp_size_ == 2) tp2_runner_.run_both(run_lc);
                else run_lc(0);

                for (int b = 0; b < B; ++b) {
                    int br = (tp_size_ == 2 &&
                              ranks_[1].scratch.h_batch_pin->argmax_val[b] > ranks_[0].scratch.h_batch_pin->argmax_val[b]) ? 1 : 0;
                    prev_tok[b] = ranks_[br].vocab_start + ranks_[br].scratch.h_batch_pin->argmax_idx[b];
                    verify_ids[b * V_b + step + 1] = prev_tok[b];
                }
            }
        } else {
            auto run_am = [&](int r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& rk = ranks_[r];
                auto& sc = rk.scratch;
                auto* bp = sc.h_batch_pin;
                hipStream_t s = rk.stream;
                launch_roq_logits_topk_sumexp(sc.d_logits, T_draft, rk.vocab_count,
                                              1.0f, nullptr,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_v_topk_blk_max, sc.d_v_topk_blk_sum,
                                              sc.d_v_topk_out_vals, sc.d_v_topk_out_idx,
                                              sc.d_v_topk_out_max, sc.d_v_topk_out_sum, s);
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_vals, sc.d_v_topk_out_vals,
                                             static_cast<size_t>(T_draft) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_idx, sc.d_v_topk_out_idx,
                                             static_cast<size_t>(T_draft) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
            };
            if (tp_size_ == 2) tp2_runner_.run_both(run_am);
            else run_am(0);
            for (int b = 0; b < B; ++b) {
                for (int step = 0; step < n_drafts_b; ++step) {
                    const int row = b * Q_W_b + step;
                    int br = (tp_size_ == 2 &&
                              ranks_[1].scratch.h_batch_pin->topk_vals[row * 64] > ranks_[0].scratch.h_batch_pin->topk_vals[row * 64]) ? 1 : 0;
                    verify_ids[b * V_b + step + 1] = ranks_[br].vocab_start + ranks_[br].scratch.h_batch_pin->topk_idx[row * 64];
                }
            }
        }

        // ====================================================================
        // STAGE 2: Batched 42-Layer Target Verify (T_ver = B * V_b <= 64)
        //          Full WMMA Dense/MLA/512E LatentMoE shared across all B seqs!
        // ====================================================================
        std::vector<int32_t> ng_ids;
        std::vector<uint8_t> ple_mask;
        for (int b = 0; b < B; ++b) {
            const auto& sq = seqs[ready_idxs[off + b]];
            const float inv_t = (sq.temperature > 1e-6f) ? (1.0f / sq.temperature) : 1.0f;
            hst[b]->tok_history.resize(saved_pos[b] + V_b);
            for (int k = 0; k < V_b; ++k) {
                hst[b]->tok_history[saved_pos[b] + k] = verify_ids[b * V_b + k];
                bp0->tokens[b * V_b + k]   = verify_ids[b * V_b + k];
                bp0->inv_temp[b * V_b + k] = inv_t;
            }
            build_ngram_window(hst[b]->tok_history, saved_pos[b], V_b, cfg_.engram_max_ngram_size,
                               cfg_.engram_pad_id, cfg_.image_token_id, cfg_.video_token_id,
                               ng_ids, ple_mask);
            for (int k = 0; k < V_b; ++k) bp0->ple_mask[b * V_b + k] = ple_mask[k];
            for (size_t es = 0; es < engram_tables_.size(); ++es) {
                engram_tables_[es].lookup_rows(ng_ids.data(), V_b,
                    ranks_[0].scratch.h_engram_pin + (es * T_ver + b * V_b) * engram_dim);
            }
        }

        auto run_verify = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& rk = ranks_[r];
            auto& sc = rk.scratch;
            auto* bp = sc.h_batch_pin;
            hipStream_t s = rk.stream;

            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, bp0->tokens, T_ver * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_ple_mask, bp0->ple_mask, T_ver, hipMemcpyHostToDevice, s));
            if (want_topk) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_v_inv_temp, bp0->inv_temp, T_ver * sizeof(float), hipMemcpyHostToDevice, s));
            }
            for (size_t es = 0; es < engram_tables_.size(); ++es) {
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_t1_slots[es],
                                             ranks_[0].scratch.h_engram_pin + es * T_ver * engram_dim,
                                             static_cast<size_t>(T_ver) * engram_dim * sizeof(float),
                                             hipMemcpyHostToDevice, s));
            }

            launch_hy4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                       sc.d_tokens, sc.d_hc_streams, T_ver, H, hc, s);

            for (int l = 0; l < num_layers; ++l) {
                const auto& lw = rk.layers[l];
                if (lw.engram.present) {
                    const int es = lw.engram.engram_slot;
                    launch_hy4_engram_head_norm(sc.d_engram_t1_slots[es], lw.engram.d_head_norms, sc.d_engram_norm,
                                                T_ver, cfg_.engram_num_heads(), cfg_.engram_head_dim(), cfg_.rms_norm_eps, s);
                    const DeviceMatrix* ems[2] = {&lw.engram.key_projs_cat, &lw.engram.value_proj};
                    float* eos[2]              = {sc.d_engram_keys, sc.d_engram_val};
                    run_linear_reuse(r, sc.d_engram_norm, T_ver, 2, ems, eos);
                    launch_hy4_add_bias_inplace(sc.d_engram_keys, lw.engram.d_key_bias_cat, T_ver, hc * H, s);
                    launch_hy4_add_bias_inplace(sc.d_engram_val, lw.engram.d_value_bias, T_ver, H, s);
                    launch_hy4_engram_gate_add(sc.d_hc_streams, sc.d_engram_keys, sc.d_engram_val,
                                               lw.engram.d_norm_key, lw.engram.d_norm_query,
                                               lw.engram.d_pre_gamma, lw.engram.d_hc_scales,
                                               sc.d_ple_mask, T_ver, H, hc, cfg_.rms_norm_eps, s);
                }

                launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_attn_fn, lw.d_hc_attn_base, lw.d_hc_attn_scale,
                                   lw.d_input_norm, sc.d_hc_post, sc.d_x_sub,
                                   T_ver, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

                {
                    const DeviceMatrix* ams[3] = {&lw.gate_proj, &lw.q_a_proj, &lw.kv_a_proj};
                    float* aos[3]              = {sc.d_gate, sc.d_q_resid, sc.d_kv_raw};
                    run_linear_reuse(r, sc.d_x_sub, T_ver, 3, ams, aos);
                }
                launch_hy4_rmsnorm(sc.d_q_resid, lw.d_q_a_norm, sc.d_q_resid, T_ver, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
                run_linear(r, lw.q_b_proj, sc.d_q_resid, sc.d_q_full, T_ver, false);

                const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta_dsa;
                launch_hy4_split_q_mrope_batch(sc.d_q_full, sc.d_q_nope, sc.d_q_rot,
                                               B, V_b, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.qk_rope_head_dim,
                                               theta, sc.d_b_seq_rope_pos, s);

                const int kv_off = l * B;
                const int32_t* cap_arr = lw.is_swa ? sc.d_b_seq_swa_cap : sc.d_b_seq_kv_cap;
                launch_hy4_kv_norm_mrope_write_batch(sc.d_kv_raw, lw.d_kv_a_norm,
                                                     sc.d_b_ckv_fp8_ptrs + kv_off, sc.d_b_ckv_sc_ptrs + kv_off,
                                                     sc.d_b_ckv_bf16_ptrs + kv_off, sc.d_b_krot_ptrs + kv_off,
                                                     cap_arr, sc.d_b_seq_kv_pos, sc.d_b_seq_rope_pos,
                                                     B, V_b, lw.is_swa, use_fp8, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                                     theta, cfg_.rms_norm_eps, s);

                const int32_t* topk_ptr = nullptr;
                if (!lw.is_swa) {
                    const int ix_off = lw.dsa_slot * B;
                    run_linear(r, lw.ix_wq_b, sc.d_q_resid, sc.d_ix_q, T_ver, false);
                    launch_hy4_mrope_interleaved_batch(sc.d_ix_q, B, V_b, cfg_.index_n_heads, cfg_.index_head_dim,
                                                       cfg_.qk_rope_head_dim, cfg_.rope_theta_dsa, sc.d_b_seq_rope_pos, s);
                    run_linear(r, lw.ix_wk, sc.d_x_sub, sc.d_ix_k, T_ver, false);
                    launch_hy4_rmsnorm(sc.d_ix_k, lw.d_ix_tok_k_norm, sc.d_ix_k, T_ver, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
                    launch_hy4_indexer_pool_and_store_batch(sc.d_ix_k, lw.d_ix_w_val, lw.d_ix_w_gate,
                                                            lw.d_ix_pos_bias, lw.d_ix_key_norm,
                                                            sc.d_b_ix_kg_ptrs + ix_off, sc.d_b_ix_tk_ptrs + ix_off,
                                                            sc.d_b_ix_tp_ptrs + ix_off, sc.d_b_ix_rk_ptrs + ix_off,
                                                            sc.d_b_ix_rp_ptrs + ix_off, sc.d_b_seq_ix_cap,
                                                            sc.d_b_seq_kv_pos, sc.d_b_seq_rope_pos,
                                                            B, V_b, cfg_.rope_theta_dsa, cfg_.rms_norm_eps, s);
                    run_linear(r, lw.ix_head_w_proj, sc.d_x_sub, sc.d_ix_w, T_ver, false);
                    launch_hy4_indexer_score_and_select_batch(sc.d_ix_q, sc.d_ix_w,
                                                              sc.d_b_ix_kg_ptrs + ix_off,
                                                              sc.d_ix_scores, sc.d_topk_tokens,
                                                              sc.d_b_seq_kv_pos, B, V_b, max_g,
                                                              cfg_.index_n_heads, cfg_.index_head_dim,
                                                              cfg_.index_topk, sc.ix_scores_cap, s);
                    topk_ptr = sc.d_topk_tokens;
                    const int pslot = cfg_.dfly_producer_slot(l);
                    if (pslot >= 0 && sc.d_dfly_verify_topk[pslot] != nullptr) {
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_dfly_verify_topk[pslot], sc.d_topk_tokens,
                                                     static_cast<size_t>(T_ver) * cfg_.index_topk * sizeof(int32_t),
                                                     hipMemcpyDeviceToDevice, s));
                    }
                }

                launch_hy4_mla_absorb_q(sc.d_q_nope, lw.d_w_uk_t, lw.kv_b_codec, sc.d_q_abs,
                                        T_ver, lw.local_heads, cfg_.qk_nope_head_dim, cfg_.kv_lora_rank, s);
                launch_hy4_mla_absorbed_attn_batch(sc.d_q_abs, sc.d_q_rot, lw.d_sinks,
                                                   sc.d_b_ckv_fp8_ptrs + kv_off, sc.d_b_ckv_sc_ptrs + kv_off,
                                                   sc.d_b_ckv_bf16_ptrs + kv_off, sc.d_b_krot_ptrs + kv_off,
                                                   cap_arr, sc.d_b_seq_kv_pos, topk_ptr, cfg_.index_topk,
                                                   sc.d_o_lat, sc.d_mla_split, B, V_b, lw.is_swa, use_fp8,
                                                   lw.local_heads, cfg_.kv_lora_rank, cfg_.qk_rope_head_dim,
                                                   cfg_.sliding_window, attn_scale, max_pos_end, s, false);
                launch_hy4_mla_expand_o_gated(sc.d_o_lat, lw.d_w_uv, lw.kv_b_codec, sc.d_gate, sc.d_attn_out,
                                              T_ver, lw.local_heads, cfg_.v_head_dim, cfg_.kv_lora_rank, s);
                run_linear(r, lw.o_proj, sc.d_attn_out, sc.d_sub_out, T_ver, false);
                if (tp_size_ == 2 && T_ver <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                                 T_ver, H, hc, cfg_.rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T_ver) * H, s);
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_attn_norm,
                                            T_ver, H, hc, cfg_.rms_norm_eps, s);
                }

                launch_hy4_ihc_pre(sc.d_hc_streams, lw.d_hc_mlp_fn, lw.d_hc_mlp_base, lw.d_hc_mlp_scale,
                                   lw.d_post_attn_ln, sc.d_hc_post, sc.d_x_sub,
                                   T_ver, H, hc, cfg_.hc_magnitude, cfg_.rms_norm_eps, cfg_.hc_eps, s, sc.d_ihc_partials);

                if (!lw.is_moe) {
                    const DeviceMatrix* dms[2] = {&lw.dense_gate, &lw.dense_up};
                    float* dos[2]              = {sc.d_dense_g, sc.d_dense_u};
                    run_linear_reuse(r, sc.d_x_sub, T_ver, 2, dms, dos);
                    launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                      static_cast<int64_t>(T_ver) * lw.dense_gate.rows, s);
                    run_linear(r, lw.dense_down, sc.d_dense_g, sc.d_sub_out, T_ver, false);
                } else {
                    launch_hy4_router_topk16(sc.d_x_sub, lw.router_gate.d_ptr, lw.router_gate.codec,
                                             lw.d_router_bias, sc.d_router_sc, sc.d_router_ids, sc.d_router_w,
                                             T_ver, H, cfg_.n_routed_experts, K_top, cfg_.routed_scaling_factor, s);
                    const DeviceMatrix* mms[3] = {&lw.pre_expert_proj, &lw.shared_gate, &lw.shared_up};
                    float* mos[3]              = {sc.d_routed_in, sc.d_dense_g, sc.d_dense_u};
                    run_linear_reuse(r, sc.d_x_sub, T_ver, 3, mms, mos);
                    const int e0 = r * local_E;
                    launch_roq_ft_moe_forward(sc.d_routed_in, sc.d_router_ids, sc.d_router_w,
                                              lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                              lw.experts_w13.codec, lw.experts_w2.codec,
                                              lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                              lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                              sc.d_moe_mid, sc.d_routed_out,
                                              T_ver, H_lat, I_moe, H_lat, e0, local_E, K_top,
                                              FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
                    run_linear(r, lw.post_expert_proj, sc.d_routed_out, sc.d_sub_out, T_ver, false);
                    launch_hy4_swiglu(sc.d_dense_g, sc.d_dense_u, sc.d_dense_g,
                                      static_cast<int64_t>(T_ver) * lw.shared_gate.rows, s);
                    run_linear(r, lw.shared_down, sc.d_dense_g, sc.d_sub_out, T_ver, true);
                }

                if (tp_size_ == 2 && T_ver <= 8) {
                    comm_.allreduce_sum_hy4_post(r, sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                                 T_ver, H, hc, cfg_.rms_norm_eps, s);
                } else {
                    if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T_ver) * H, s);
                    launch_hy4_ihc_post_add(sc.d_hc_streams, sc.d_sub_out, sc.d_hc_post, lw.d_post_mlp_norm,
                                            T_ver, H, hc, cfg_.rms_norm_eps, s);
                }
            }

            launch_hy4_hc_head_norm(sc.d_hc_streams, rk.d_hc_head_fn, rk.d_hc_head_base, rk.d_hc_head_scale,
                                    rk.d_final_norm, sc.d_dfly_target_h_all, T_ver, H, hc, cfg_.rms_norm_eps, cfg_.hc_eps, s);

            if (!want_topk) {
                launch_roq_ft_lm_head_argmax(sc.d_dfly_target_h_all, rk.lm_head.d_ptr, rk.lm_head.codec,
                                             rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                             T_ver, rk.vocab_count, H,
                                             sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                             sc.d_argmax_val, sc.d_argmax_idx, s);
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->argmax_val, sc.d_argmax_val, T_ver * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->argmax_idx, sc.d_argmax_idx, T_ver * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            } else {
                run_linear(r, rk.lm_head, sc.d_dfly_target_h_all, sc.d_logits, T_ver, false);
                launch_roq_logits_topk_sumexp(sc.d_logits, T_ver, rk.vocab_count,
                                              1.0f, sc.d_v_inv_temp,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.d_v_topk_blk_max, sc.d_v_topk_blk_sum,
                                              sc.d_v_topk_out_vals, sc.d_v_topk_out_idx,
                                              sc.d_v_topk_out_max, sc.d_v_topk_out_sum, s,
                                              /*per_row_inv_temp=*/true);
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_max,  sc.d_v_topk_out_max,  T_ver * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_sum,  sc.d_v_topk_out_sum,  T_ver * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_vals, sc.d_v_topk_out_vals, static_cast<size_t>(T_ver) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(bp->topk_idx,  sc.d_v_topk_out_idx,  static_cast<size_t>(T_ver) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        };
        if (tp_size_ == 2) tp2_runner_.run_both(run_verify);
        else run_verify(0);

        // ====================================================================
        // STAGE 3: Exact Per-Sequence Verification (Greedy or Stochastic)
        //          + O(1) Batched Indexer Tail Rollback + Next DFly State Commit
        // ====================================================================
        int v_starts[2] = {ranks_[0].vocab_start, tp_size_ == 2 ? ranks_[1].vocab_start : 0};
        std::vector<int> src_row_per_b(B, 0);

        for (int b = 0; b < B; ++b) {
            const int orig_i = ready_idxs[off + b];
            const auto& sq = seqs[orig_i];
            auto& res = out_results[orig_i];
            const int32_t eos_id = (sq.eos_id >= 0) ? sq.eos_id : cfg_.eos_token_id;
            const int max_emit = std::max(1, sq.max_emit);
            uint64_t rng_s = sq.rng_seed;

            int n_acc = 0;
            int32_t bonus_next = 0;
            if (sq.temperature <= 1e-6f) {
                int32_t pred[8]{};
                if (!want_topk) {
                    for (int k = 0; k < V_b; ++k) {
                        const int row = b * V_b + k;
                        int br = (tp_size_ == 2 &&
                                  ranks_[1].scratch.h_batch_pin->argmax_val[row] > ranks_[0].scratch.h_batch_pin->argmax_val[row]) ? 1 : 0;
                        pred[k] = ranks_[br].vocab_start + ranks_[br].scratch.h_batch_pin->argmax_idx[row];
                    }
                } else {
                    for (int k = 0; k < V_b; ++k) {
                        const int row = b * V_b + k;
                        int br = (tp_size_ == 2 &&
                                  ranks_[1].scratch.h_batch_pin->topk_vals[row * 64] > ranks_[0].scratch.h_batch_pin->topk_vals[row * 64]) ? 1 : 0;
                        pred[k] = ranks_[br].vocab_start + ranks_[br].scratch.h_batch_pin->topk_idx[row * 64];
                    }
                }
                while (n_acc < n_drafts_b && pred[n_acc] == verify_ids[b * V_b + n_acc + 1]) ++n_acc;
                bonus_next = pred[n_acc];
            } else {
                std::mt19937 rng(static_cast<uint32_t>(rng_s));
                rng_s = rng_s * 6364136223846793005ULL + 1442695040888963407ULL;
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                for (int k = 0; k <= n_drafts_b; ++k) {
                    const int row = b * V_b + k;
                    float smax[2] = {ranks_[0].scratch.h_batch_pin->topk_max[row],
                                     tp_size_ == 2 ? ranks_[1].scratch.h_batch_pin->topk_max[row] : 0.0f};
                    float ssum[2] = {ranks_[0].scratch.h_batch_pin->topk_sum[row],
                                     tp_size_ == 2 ? ranks_[1].scratch.h_batch_pin->topk_sum[row] : 0.0f};
                    float svals[2][64]{};
                    int32_t sidx[2][64]{};
                    for (int r = 0; r < tp_size_; ++r) {
                        std::memcpy(svals[r], ranks_[r].scratch.h_batch_pin->topk_vals + row * 64, 64 * sizeof(float));
                        std::memcpy(sidx[r],  ranks_[r].scratch.h_batch_pin->topk_idx  + row * 64, 64 * sizeof(int32_t));
                    }
                    TopKDist dist;
                    build_topk_dist_from_shards(tp_size_, v_starts, smax, ssum, svals, sidx,
                                                sq.temperature, sq.top_p, dist, 64);
                    if (k == n_drafts_b) {
                        bonus_next = sample_from_topk_dist(dist, rng);
                        break;
                    }
                    const int32_t d = verify_ids[b * V_b + k + 1];
                    const float p_d = topk_dist_prob(dist, d);
                    if (u01(rng) < p_d) {
                        ++n_acc;
                    } else {
                        TopKDist q_dirac;
                        q_dirac.count = 1;
                        q_dirac.ids[0] = d;
                        q_dirac.probs[0] = 1.0f;
                        bonus_next = sample_residual_topk_dist(dist, q_dirac, rng);
                        break;
                    }
                }
            }

            int commit_len = n_acc + 1;
            bool stopped = false;
            for (int k = 0; k < n_acc; ++k) {
                res.fed_tokens.push_back(verify_ids[b * V_b + k]);
                const int32_t dt = verify_ids[b * V_b + k + 1];
                res.tokens.push_back(dt);
                if (dt == eos_id || static_cast<int>(res.tokens.size()) >= max_emit) {
                    commit_len = k + 1;
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                res.fed_tokens.push_back(verify_ids[b * V_b + n_acc]);
                res.tokens.push_back(bonus_next);
            }
            res.drafted = n_drafts_b;
            res.accepted = n_acc;

            const int new_pos = saved_pos[b] + commit_len;
            hst[b]->cur_pos = new_pos;
            hst[b]->tok_history.resize(new_pos);
            hst[b]->dfly_state_valid = true;
            bp0->new_pos[b] = new_pos;
            src_row_per_b[b] = b * V_b + commit_len - 1;
        }

        // Batched O(1) Compressed Indexer Tail Rollback + Async DFly State Commit!
        auto commit_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& sc = ranks_[r].scratch;
            hipStream_t s = ranks_[r].stream;
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_b_new_pos, bp0->new_pos, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
            launch_hy4_indexer_restore_tail_batch(sc.d_b_ix_rk_ptrs, sc.d_b_ix_rp_ptrs,
                                                  sc.d_b_ix_tk_ptrs, sc.d_b_ix_tp_ptrs,
                                                  sc.d_b_new_pos, B, num_dsa, s);
            for (int b = 0; b < B; ++b) {
                const int src_row = src_row_per_b[b];
                ROQ_HIP_CHECK(hipMemcpyAsync(hst[b]->ranks[r].d_dfly_target_hidden,
                                             sc.d_dfly_target_h_all + static_cast<size_t>(src_row) * H,
                                             static_cast<size_t>(H) * sizeof(float),
                                             hipMemcpyDeviceToDevice, s));
                for (int ps = 0; ps < n_dfly; ++ps) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(hst[b]->ranks[r].d_dfly_state_topk[ps],
                                                 sc.d_dfly_verify_topk[ps] + static_cast<size_t>(src_row) * cfg_.index_topk,
                                                 static_cast<size_t>(cfg_.index_topk) * sizeof(int32_t),
                                                 hipMemcpyDeviceToDevice, s));
                }
            }
        };
        if (tp_size_ == 2) tp2_runner_.run_both(commit_rank);
        else commit_rank(0);
    }
}

std::vector<int32_t> HyV4FlashEngine::generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                          ISequenceState& state,
                                                          int cached_prefix_len,
                                                          int max_new_tokens,
                                                          float temperature, float top_p,
                                                          bool use_mtp, int mtp_steps,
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
        st.dfly_state_valid = false;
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

    const bool do_dfly = use_mtp && has_mtp_ && !bf16_ref_mode_ && st.dfly_state_valid;
    const int n_drafts = do_dfly ? std::clamp(mtp_steps > 0 ? mtp_steps : cfg_.dfly_num_spec_tokens(),
                                              1, cfg_.dfly_num_spec_tokens()) : 0;
    const int V = n_drafts + 1;
    int mtp_drafted = 0, mtp_accepted = 0, mtp_steps_run = 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    if (max_new_tokens > 0) {
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
    }

    if (do_dfly && max_new_tokens > 1 && next_tok != cfg_.eos_token_id) {
        std::vector<int32_t> drafts;
        std::vector<int32_t> verify_ids(V);
        while (static_cast<int>(generated.size()) < max_new_tokens && next_tok != cfg_.eos_token_id) {
            if (st.cur_pos + V > st.max_ctx || !st.ensure_capacity(st.cur_pos + V)) {
                // Near max_ctx ceiling: finish cleanly with single-token decode
                if (out_fed_tokens) out_fed_tokens->push_back(next_tok);
                next_tok = run_decode_step(next_tok, st, temperature, top_p, rng_state);
                generated.push_back(next_tok);
                if (on_token) on_token(next_tok);
                continue;
            }
            int remaining = max_new_tokens - static_cast<int>(generated.size());
            run_dfly_draft_step(next_tok, st, n_drafts, drafts);
            verify_ids[0] = next_tok;
            for (int k = 0; k < n_drafts; ++k) verify_ids[k + 1] = drafts[k];

            int n_acc = 0;
            int32_t bonus_next = 0;
            run_dfly_verify_step(verify_ids, st, temperature, top_p, rng_state, n_acc, bonus_next, remaining);

            mtp_drafted += n_drafts;
            mtp_accepted += n_acc;
            mtp_steps_run += 1;

            bool stopped = false;
            for (int k = 0; k < n_acc; ++k) {
                if (out_fed_tokens) out_fed_tokens->push_back(verify_ids[k]);
                int32_t dt = verify_ids[k + 1];
                generated.push_back(dt);
                if (on_token) on_token(dt);
                if (dt == cfg_.eos_token_id || static_cast<int>(generated.size()) >= max_new_tokens) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) break;

            if (out_fed_tokens) out_fed_tokens->push_back(verify_ids[n_acc]);
            generated.push_back(bonus_next);
            if (on_token) on_token(bonus_next);
            next_tok = bonus_next;
        }
        // Synchronize async commit/rollback D2D ops before returning state to caller/prefix cache!
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
        }
    } else {
        while (static_cast<int>(generated.size()) < max_new_tokens && next_tok != cfg_.eos_token_id) {
            if (out_fed_tokens) out_fed_tokens->push_back(next_tok);
            next_tok = run_decode_step(next_tok, st, temperature, top_p, rng_state);
            generated.push_back(next_tok);
            if (on_token) on_token(next_tok);
        }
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
        out_metrics->mtp_enabled      = do_dfly;
        out_metrics->mtp_drafted      = mtp_drafted;
        out_metrics->mtp_accepted     = mtp_accepted;
        out_metrics->mtp_verify_steps = mtp_steps_run;
        out_metrics->mtp_accept_rate  = (mtp_drafted > 0) ? (static_cast<double>(mtp_accepted) / mtp_drafted) : 0.0;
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
    const bool do_dfly = use_mtp && has_mtp_ && !bf16_ref_mode_ && st.dfly_state_valid;
    const int n_drafts = do_dfly ? std::clamp(mtp_steps > 0 ? mtp_steps : cfg_.dfly_num_spec_tokens(),
                                              1, cfg_.dfly_num_spec_tokens()) : 0;
    const int V = n_drafts + 1;
    int mtp_drafted = 0, mtp_accepted = 0, mtp_steps_run = 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    if (max_new_tokens > 0) {
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
    }
    if (do_dfly && max_new_tokens > 1 && next_tok != cfg_.eos_token_id) {
        std::vector<int32_t> drafts;
        std::vector<int32_t> verify_ids(V);
        while (static_cast<int>(generated.size()) < max_new_tokens && next_tok != cfg_.eos_token_id) {
            if (st.cur_pos + V > st.max_ctx || !st.ensure_capacity(st.cur_pos + V)) {
                next_tok = run_decode_step(next_tok, st, temperature, top_p, rng_state);
                generated.push_back(next_tok);
                if (on_token) on_token(next_tok);
                continue;
            }
            int remaining = max_new_tokens - static_cast<int>(generated.size());
            run_dfly_draft_step(next_tok, st, n_drafts, drafts);
            verify_ids[0] = next_tok;
            for (int k = 0; k < n_drafts; ++k) verify_ids[k + 1] = drafts[k];

            int n_acc = 0;
            int32_t bonus_next = 0;
            run_dfly_verify_step(verify_ids, st, temperature, top_p, rng_state, n_acc, bonus_next, remaining);

            mtp_drafted += n_drafts;
            mtp_accepted += n_acc;
            mtp_steps_run += 1;

            bool stopped = false;
            for (int k = 0; k < n_acc; ++k) {
                int32_t dt = verify_ids[k + 1];
                generated.push_back(dt);
                if (on_token) on_token(dt);
                if (dt == cfg_.eos_token_id || static_cast<int>(generated.size()) >= max_new_tokens) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) break;
            generated.push_back(bonus_next);
            if (on_token) on_token(bonus_next);
            next_tok = bonus_next;
        }
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
        }
    } else {
        while (static_cast<int>(generated.size()) < max_new_tokens && next_tok != cfg_.eos_token_id) {
            next_tok = run_decode_step(next_tok, st, temperature, top_p, rng_state);
            generated.push_back(next_tok);
            if (on_token) on_token(next_tok);
        }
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
        out_metrics->mtp_enabled      = do_dfly;
        out_metrics->mtp_drafted      = mtp_drafted;
        out_metrics->mtp_accepted     = mtp_accepted;
        out_metrics->mtp_verify_steps = mtp_steps_run;
        out_metrics->mtp_accept_rate  = (mtp_drafted > 0) ? (static_cast<double>(mtp_accepted) / mtp_drafted) : 0.0;
    }
    return generated;
}

} // namespace roq
