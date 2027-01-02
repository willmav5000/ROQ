// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/deepseek_v4_runtime.h"
#include "roq/engine_common.h"
#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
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

} // namespace

// ============================================================================
// Metadata & Helpers
// ============================================================================

ModelMetadata DeepSeekV4Engine::metadata() const {
    ModelMetadata m;
    m.arch = ModelArch::DEEPSEEK_V4;
    m.arch_name = "deepseek_v4";
    m.model_name = cfg_.model_name;
    m.vocab_size = cfg_.vocab_size;
    m.hidden_size = cfg_.hidden_size;
    m.num_layers = cfg_.num_hidden_layers;
    m.max_position_embeddings = max_ctx_;
    m.num_attention_heads = cfg_.num_attention_heads;
    m.num_kv_heads = cfg_.num_key_value_heads;
    m.head_dim = cfg_.head_dim;
    m.num_experts = cfg_.n_routed_experts;
    m.experts_per_tok = cfg_.num_experts_per_tok;
    m.eos_token_id = cfg_.eos_token_id;
    m.im_end_token_id = cfg_.eos_token_id;
    m.has_mtp = false;
    m.has_vision = vision_.is_loaded();
    return m;
}

double DeepSeekV4Engine::vram_used_gb() const {
    size_t tot = vision_.vram_bytes();
    for (int r = 0; r < tp_size_; ++r) tot += ranks_[r].vram_bytes;
    return static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0) + lora_reg_.total_vram_gb();
}

double DeepSeekV4Engine::estimate_kv_vram_gb(int target_ctx, KVCodec /*kvc*/) const {
    // 40 sliding window caches (128 slots x 528B) + 4 compressed KV caches (288B/slot) + 4 indexer K caches (68B/slot)
    double per_rank = static_cast<double>(cfg_.num_hidden_layers) * cfg_.sliding_window * (cfg_.head_dim + cfg_.head_dim / 32);
    for (int lid : cfg_.kv_source_layer_ids) {
        int ratio = std::max(1, cfg_.compress_ratio(lid));
        double slots = static_cast<double>(target_ctx) / ratio;
        per_rank += slots * (cfg_.head_dim / 2 + cfg_.head_dim / 16);             // 288B compressed KV
        per_rank += slots * (cfg_.index_head_dim / 2 + cfg_.index_head_dim / 32); // 68B indexer K
    }
    return (per_rank * tp_size_) / (1024.0 * 1024.0 * 1024.0);
}

std::unique_ptr<ISequenceState> DeepSeekV4Engine::create_sequence_state(int max_ctx, KVCodec kvc) {
    auto st = std::make_unique<DeepSeekV4SequenceState>();
    int ctx = (max_ctx > 0) ? std::min(max_ctx, max_ctx_) : max_ctx_;
    st->allocate(cfg_, tp_size_, ctx, kvc);
    return st;
}

// ============================================================================
// Exact Engram N-Gram Hash Computation (matches engram.py:160-184 bit-for-bit!)
// ============================================================================

void DeepSeekV4Engine::compute_engram_hashes(const std::vector<int32_t>& tokens,
                                             DeepSeekV4SequenceState& st,
                                             int start_pos, int engram_slot,
                                             std::vector<int64_t>& out_hashes) const {
    const int T = static_cast<int>(tokens.size());
    const auto& tbl = engram_tables_[engram_slot];
    const int max_ng = cfg_.engram_max_ngram_size; // 4
    const int n_heads = cfg_.engram_n_heads;       // 8
    const int n_cols = (max_ng - 1) * n_heads;     // 24
    out_hashes.resize(static_cast<size_t>(T) * n_cols);

    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        int64_t prod[4];
        bool blocked = false;
        for (int shift = 0; shift < max_ng; ++shift) {
            int64_t tok_c;
            if (pos < shift) {
                blocked = true;
                tok_c = engram_compressed_pad_id_;
            } else {
                int32_t src = st.engram_tok_history[pos - shift];
                if (src < 0) {
                    blocked = true;
                    tok_c = engram_compressed_pad_id_;
                } else {
                    tok_c = blocked ? engram_compressed_pad_id_ : src;
                }
            }
            prod[shift] = tok_c * tbl.multipliers[shift];
        }
        int64_t rolling = prod[0];
        int col = 0;
        for (int ng = 1; ng < max_ng; ++ng) {
            rolling ^= prod[ng];
            for (int h = 0; h < n_heads; ++h) {
                int64_t mod = rolling % tbl.primes[col];
                if (mod < 0) mod += tbl.primes[col];
                out_hashes[static_cast<size_t>(t) * n_cols + col] = mod + tbl.offsets[col];
                ++col;
            }
        }
    }
}

// ============================================================================
// Unified Linear Dispatch (ROQ-FT*, native block-32x32 FP8, BF16, FP32)
// ============================================================================

void DeepSeekV4Engine::run_linear(int r, const float* d_x, const Dsv4MatrixGPU& W,
                                  float* d_out, int M, bool accumulate) const {
    hipStream_t s = ranks_[r].stream;
    int N = W.mat.rows;
    int K = W.mat.cols;
    if (is_ft_codec(W.mat.codec)) {
        launch_roq_ft_linear(d_x, W.mat.d_ptr, d_out, M, N, K, W.mat.codec, s,
                             accumulate, W.mat.hadamard_seed, W.mat.out_fwht_seed);
    } else if (W.is_native_fp8()) {
        if (!accumulate) {
            launch_dsv4_fp8_b32_matmul(d_x, static_cast<const uint8_t*>(W.mat.d_ptr), W.d_fp8_scale,
                                       d_out, M, N, K, is_reference_mode_, s);
        } else {
            // Use d_engram_kv? No, avoid aliasing! Allocate small temp only for shared_w2 accumulate in ref mode.
            // Better: caller handles accumulate cleanly by writing to d_x_sub (free during shared expert!) and adding!
            throw std::runtime_error("native FP8 linear accumulate should be done via explicit add");
        }
    } else if (W.mat.codec == Codec::FP32) {
        launch_dsv4_fp32_linear(d_x, static_cast<const float*>(W.mat.d_ptr), d_out, M, N, K, accumulate, s);
    } else {
        launch_dsv4_bf16_linear(d_x, static_cast<const uint16_t*>(W.mat.d_ptr), d_out, M, N, K, accumulate, s);
    }
    if (W.mat.lora != nullptr) {
        launch_lora_add(d_x, *W.mat.lora, d_out, M, N, 0, s);
    }
}

// ============================================================================
// Core Forward Chunk (Prefill T >= 1 and Single-Token Decode T == 1)
// ============================================================================

void DeepSeekV4Engine::forward_chunk(const std::vector<int32_t>& tokens, int offset, int T,
                                     DeepSeekV4SequenceState& st,
                                     bool compute_logits, bool all_logits, bool greedy_argmax,
                                     std::vector<float>* out_logits, int32_t* out_greedy_tok,
                                     bool topk_mode, float temperature, float top_p, std::mt19937* rng) {
    const int start_pos = st.cur_pos;
    if (!st.ensure_capacity(start_pos + T)) {
        throw std::runtime_error("DeepSeekV4 sequence exceeded max_ctx=" + std::to_string(st.max_ctx));
    }

    // Update compressed token history for Engram rolling 4-gram hashes
    std::vector<int32_t> chunk_toks(tokens.begin() + offset, tokens.begin() + offset + T);
    st.engram_tok_history.resize(start_pos + T);
    for (int t = 0; t < T; ++t) {
        int32_t tid = chunk_toks[t];
        int32_t c = (tid >= 0 && tid < cfg_.vocab_size) ? engram_token_map_[tid] : engram_compressed_pad_id_;
        if (tid == cfg_.image_token_id) c = -1; // DEAD for image spans
        st.engram_tok_history[start_pos + t] = c;
    }

    // Precompute Engram lookups on CPU for the chunk (zero VRAM, <40us/tok!)
    std::vector<std::vector<float>> engram_host_vals(engram_tables_.size());
    for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
        std::vector<int64_t> hashes;
        compute_engram_hashes(chunk_toks, st, start_pos, static_cast<int>(ei), hashes);
        engram_host_vals[ei].resize(static_cast<size_t>(T) * cfg_.engram_n_hash_cols() * cfg_.engram_head_dim);
        engram_tables_[ei].lookup_rows(hashes.data(), T, engram_host_vals[ei].data());
    }

    const int H = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int local_h = cfg_.num_attention_heads / tp_size_;
    const int local_groups = cfg_.o_groups / tp_size_;
    const int local_ix_h = cfg_.index_n_heads / tp_size_;
    const int local_experts = cfg_.n_routed_experts / tp_size_;
    const int I = cfg_.moe_intermediate_size;
    const int K_top = cfg_.num_experts_per_tok;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const float ix_weight_scale = (1.0f / std::sqrt(static_cast<float>(cfg_.index_head_dim))) *
                                  (1.0f / std::sqrt(static_cast<float>(cfg_.index_n_heads)));
    const int score_func_id = (cfg_.scoring_func == "sigmoid") ? 1 : (cfg_.scoring_func == "softmax" ? 2 : 0);
    const bool do_trace   = (std::getenv("ROQ_DSV4_TRACE") != nullptr);
    const bool do_profile = (std::getenv("ROQ_DSV4_PROFILE") != nullptr) && (T == 1);

    auto run_rank = [&](int r) {
        auto& rk = ranks_[r];
        auto& sc = rk.scratch;
        hipStream_t s = rk.stream;
        ROQ_HIP_CHECK(hipSetDevice(r));

        auto trace_vec = [&](const char* tag, int layer, const float* d_p, int n) {
            if (!do_trace || r != 0) return;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            std::vector<float> h(n);
            ROQ_HIP_CHECK(hipMemcpy(h.data(), d_p, n * sizeof(float), hipMemcpyDeviceToHost));
            double sq = 0; int nans = 0;
            for (float v : h) { if (!std::isfinite(v)) ++nans; else sq += double(v) * v; }
            fprintf(stderr, "[TRACE L%02d %-10s] norm=%8.4f nans=%d v0..3=%.4f,%.4f,%.4f,%.4f\n",
                    layer, tag, std::sqrt(sq), nans, h[0], h[1], h[2], h[3]);
        };

        double prof_engram = 0, prof_mhc = 0, prof_attn = 0, prof_wo = 0, prof_router = 0;
        double prof_moe_vram = 0, prof_moe_gtt = 0, prof_shared = 0, prof_ar = 0, prof_head = 0;
        auto tic = [&]() {
            if (!do_profile || r != 0) return std::chrono::steady_clock::time_point{};
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            return std::chrono::steady_clock::now();
        };
        auto toc = [&](std::chrono::steady_clock::time_point t0, double& acc) {
            if (!do_profile || r != 0) return;
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        // 1. Upload tokens & embed -> [T, 4, H] + identity pre_mix (+ optional multimodal vision scatter!)
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, chunk_toks.data(), T * sizeof(int32_t), hipMemcpyHostToDevice, s));
        launch_dsv4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                    sc.d_tokens, sc.d_hc_streams, sc.d_hc_pre, T, H, hc, s);
        if (mm_vis_count_ > 0 && mm_vis_embeds_[r] && mm_vis_tok_idx_[r]) {
            launch_mm_scatter_embeds(sc.d_hc_streams, mm_vis_embeds_[r], mm_vis_tok_idx_[r],
                                     mm_vis_count_, H, hc, s);
        }

        float* cur_hc   = sc.d_hc_streams;
        float* alt_hc   = sc.d_hc_res;
        float* cur_pre  = sc.d_hc_pre;
        float* next_pre = sc.d_hc_next_pre;

        // 2. 40 Transformer Layers
        const char* ovl_env = std::getenv("ROQ_TP2_OVERLAP");
        const bool ovl_enabled = !(ovl_env && ovl_env[0] == '0');
        const bool use_dsv4_ovl = (ovl_enabled && tp_size_ == 2 && !do_profile && T >= 32 &&
                                   rk.comm_stream != nullptr &&
                                   rk.ovl_events.size() >= static_cast<size_t>(cfg_.num_hidden_layers) * 2);
        int ovl_pb = 2, ovl_rb = 16;
        if (use_dsv4_ovl) {
            if (const char* ps = std::getenv("ROQ_TP2_OVL_PB")) { int v = std::atoi(ps); if (v > 0) ovl_pb = v; }
            if (const char* rs = std::getenv("ROQ_TP2_OVL_RB")) { int v = std::atoi(rs); if (v > 0) ovl_rb = v; }
        }
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = rk.layers[l];

            // 2a. Engram residual injection (layers 1 & 14)
            if (lw.engram.present && lw.engram.engram_slot >= 0) {
                auto tp0 = tic();
                int eslot = lw.engram.engram_slot;
                const size_t eng_elems = engram_host_vals[eslot].size();
                const size_t eng_bytes = eng_elems * sizeof(float);
                float* h_slot = sc.h_engram_pin + static_cast<size_t>(eslot) * static_cast<size_t>(sc.max_tokens) *
                                static_cast<size_t>(cfg_.engram_n_hash_cols() * cfg_.engram_head_dim);
                std::memcpy(h_slot, engram_host_vals[eslot].data(), eng_bytes);
                ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_in, h_slot, eng_bytes, hipMemcpyHostToDevice, s));
                run_linear(r, sc.d_engram_in, lw.engram.wkv, sc.d_engram_kv, T, false);
                launch_dsv4_engram_gate_add(cur_hc, sc.d_engram_kv,
                                            lw.engram.d_q_weight, lw.engram.d_k_weight,
                                            T, H, hc, cfg_.rms_norm_eps, s);
                toc(tp0, prof_engram);
                if (T > 1) trace_vec("engram_hc", l, cur_hc + static_cast<size_t>(T - 1) * hc * H, H);
            }

            // 2b. Attention mHC Pre + Mixes (zero-copy double-buffered hc streams!)
            auto tp_mhc1 = tic();
            launch_dsv4_hc_mixes_sinkhorn(cur_hc, lw.d_hc_attn_fn, lw.d_hc_attn_scale, lw.d_hc_attn_base,
                                          next_pre, sc.d_hc_post, sc.d_hc_comb,
                                          T, H, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, s);
            launch_dsv4_hc_pre(cur_hc, cur_pre, lw.d_attn_norm, sc.d_x_sub, T, H, hc, cfg_.rms_norm_eps, s);
            toc(tp_mhc1, prof_mhc);
            auto tp_attn = tic();

            // 2c. CSA2 Attention
            const float* rope_cos = (lw.compress_ratio > 0) ? rk.d_rope_cos_comp : rk.d_rope_cos_base;
            const float* rope_sin = (lw.compress_ratio > 0) ? rk.d_rope_sin_comp : rk.d_rope_sin_base;

            // Fused ROQ-FT input quantization reuse across all projections reading sc.d_x_sub!
            // Always: wq_a, wkv. Optionally: comp_wkv (+ comp_wgate if ratio>1), ix_weights_proj!
            const bool need_comp_kv = (lw.compress_ratio > 0 && lw.active_kv_source_slot >= 0 && lw.is_kv_source);
            const bool need_comp_gate = (need_comp_kv && lw.compress_ratio > 1);
            const int  comp_len_pre = (lw.compress_ratio > 0 && lw.active_kv_source_slot >= 0)
                                      ? ((start_pos + T) / lw.compress_ratio) : 0;
            const bool need_ix_w = (lw.compress_ratio > 0 && lw.active_kv_source_slot >= 0 &&
                                    lw.is_index_source && comp_len_pre > 0);

            bool did_xsub_reuse = false;
            if (is_ft_codec(lw.wq_a.mat.codec) && is_ft_codec(lw.wkv.mat.codec) &&
                lw.wq_a.mat.hadamard_seed == lw.wkv.mat.hadamard_seed &&
                lw.wq_a.mat.lora == nullptr && lw.wkv.mat.lora == nullptr) {
                const uint32_t sd = lw.wq_a.mat.hadamard_seed;
                bool ok = true;
                if (need_comp_kv   && (!is_ft_codec(lw.comp_wkv.mat.codec)   || lw.comp_wkv.mat.hadamard_seed   != sd || lw.comp_wkv.mat.lora != nullptr)) ok = false;
                if (need_comp_gate && (!is_ft_codec(lw.comp_wgate.mat.codec) || lw.comp_wgate.mat.hadamard_seed != sd || lw.comp_wgate.mat.lora != nullptr)) ok = false;
                if (need_ix_w      && (!is_ft_codec(lw.ix_weights_proj.mat.codec) || lw.ix_weights_proj.mat.hadamard_seed != sd || lw.ix_weights_proj.mat.lora != nullptr)) ok = false;
                if (ok) {
                    const void* ws[5];
                    float*      ys[5];
                    int         ns[5];
                    Codec       cs[5];
                    uint32_t    os[5];
                    int np = 0;
                    auto push_p = [&](const Dsv4MatrixGPU& m, float* y) {
                        ws[np] = m.mat.d_ptr; ys[np] = y; ns[np] = m.mat.rows;
                        cs[np] = m.mat.codec; os[np] = m.mat.out_fwht_seed; ++np;
                    };
                    push_p(lw.wq_a, sc.d_qr);
                    push_p(lw.wkv,  sc.d_kv);
                    if (need_comp_kv) {
                        push_p(lw.comp_wkv, (lw.compress_ratio == 1) ? sc.d_comp_latent : sc.d_comp_kv_raw);
                        if (need_comp_gate) push_p(lw.comp_wgate, sc.d_comp_sc_raw);
                    }
                    if (need_ix_w) push_p(lw.ix_weights_proj, sc.d_ix_w);
                    launch_roq_ft_linear_reuse(sc.d_x_sub, T, H, sd, np, ws, ys, ns, cs, os, s, 0);
                    did_xsub_reuse = true;
                }
            }

            // Q LoRA: wq_a -> q_norm -> wq_b (+ optional ix_wq_b reuse on d_qr!) -> RoPE
            if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.wq_a, sc.d_qr, T, false);
            launch_dsv4_rmsnorm(sc.d_qr, lw.d_q_norm, sc.d_qr, T, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
            bool did_qr_reuse = false;
            if (need_ix_w && is_ft_codec(lw.wq_b.mat.codec) && is_ft_codec(lw.ix_wq_b.mat.codec) &&
                lw.wq_b.mat.hadamard_seed == lw.ix_wq_b.mat.hadamard_seed &&
                lw.wq_b.mat.lora == nullptr && lw.ix_wq_b.mat.lora == nullptr) {
                const void* ws[2]    = {lw.wq_b.mat.d_ptr, lw.ix_wq_b.mat.d_ptr};
                float* ys[2]         = {sc.d_q, sc.d_ix_q};
                const int ns[2]      = {lw.wq_b.mat.rows, lw.ix_wq_b.mat.rows};
                const Codec cs[2]    = {lw.wq_b.mat.codec, lw.ix_wq_b.mat.codec};
                const uint32_t os[2] = {lw.wq_b.mat.out_fwht_seed, lw.ix_wq_b.mat.out_fwht_seed};
                launch_roq_ft_linear_reuse(sc.d_qr, T, cfg_.q_lora_rank, lw.wq_b.mat.hadamard_seed,
                                           2, ws, ys, ns, cs, os, s, 0);
                did_qr_reuse = true;
            } else {
                run_linear(r, sc.d_qr, lw.wq_b, sc.d_q, T, false);
            }
            launch_dsv4_rope_partial(sc.d_q, rope_cos, rope_sin, T, local_h, cfg_.head_dim,
                                     cfg_.qk_rope_head_dim, start_pos, 1, false, s);

            // Window KV: wkv -> kv_norm -> RoPE -> pack FP8+UE8M0 into ring buffer
            if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.wkv, sc.d_kv, T, false);
            launch_dsv4_rmsnorm(sc.d_kv, lw.d_kv_norm, sc.d_kv, T, cfg_.head_dim, cfg_.rms_norm_eps, s);
            launch_dsv4_rope_partial(sc.d_kv, rope_cos, rope_sin, T, 1, cfg_.head_dim,
                                     cfg_.qk_rope_head_dim, start_pos, 1, false, s);
            launch_dsv4_window_kv_pack(sc.d_kv, st.ranks[r].win_kv[l],
                                       (T > 1) ? sc.d_chunk_fp8 : nullptr,
                                       (T > 1) ? sc.d_chunk_scale : nullptr,
                                       T, start_pos, s);

            // Compressed KV + Two-Level Indexer
            Dsv4CompressKVCache* active_comp = nullptr;
            int32_t* active_topk = nullptr;
            int active_topk_k = 0;

            if (lw.compress_ratio > 0 && lw.active_kv_source_slot >= 0) {
                const int ratio = lw.compress_ratio;
                const int sslot = lw.active_kv_source_slot;
                auto& comp_cache = st.ranks[r].comp_kv[sslot];
                auto& ix_cache   = st.ranks[r].ix_k[sslot];
                const int comp_len = (start_pos + T) / ratio;
                const int start_comp_idx = start_pos / ratio;
                const int n_new = comp_len - start_comp_idx;

                // Produce pre-RoPE compressed latents if this layer is a kv_source
                if (lw.is_kv_source) {
                    if (ratio == 1) {
                        if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.comp_wkv, sc.d_comp_latent, T, false);
                        launch_dsv4_rmsnorm(sc.d_comp_latent, lw.d_comp_norm, sc.d_comp_latent,
                                            T, cfg_.head_dim, cfg_.rms_norm_eps, s);
                    } else {
                        if (!did_xsub_reuse) {
                            run_linear(r, sc.d_x_sub, lw.comp_wkv, sc.d_comp_kv_raw, T, false);
                            run_linear(r, sc.d_x_sub, lw.comp_wgate, sc.d_comp_sc_raw, T, false);
                        }
                        launch_dsv4_compressor_ratio2(sc.d_comp_kv_raw, sc.d_comp_sc_raw, lw.d_comp_norm,
                                                      comp_cache.d_kv_state, comp_cache.d_score_state,
                                                      sc.d_comp_latent, T, start_pos, cfg_.head_dim,
                                                      cfg_.rms_norm_eps, s);
                    }
                }

                // Run Indexer if this layer is an index_source (uses pre-RoPE latent!)
                if (lw.is_index_source) {
                    if (lw.is_kv_source && n_new > 0) {
                        run_linear(r, sc.d_comp_latent, lw.ix_wk, sc.d_ix_k, n_new, false);
                        launch_dsv4_rmsnorm(sc.d_ix_k, lw.d_ix_k_norm, sc.d_ix_k,
                                            n_new, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
                        launch_dsv4_rope_partial(sc.d_ix_k, rope_cos, rope_sin, n_new, 1,
                                                 cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                                 start_comp_idx * ratio, ratio, false, s);
                        launch_dsv4_indexer_k_pack(sc.d_ix_k, ix_cache, n_new, start_comp_idx, s);
                    }
                    if (comp_len > 0) {
                        sc.ensure_ix_buffers(T, comp_len, r);
                        if (!did_qr_reuse) run_linear(r, sc.d_qr, lw.ix_wq_b, sc.d_ix_q, T, false);
                        launch_dsv4_rope_partial(sc.d_ix_q, rope_cos, rope_sin, T, local_ix_h,
                                                 cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                                 start_pos, 1, false, s);
                        launch_dsv4_fp4_act_quant_inplace(sc.d_ix_q, T * local_ix_h, cfg_.index_head_dim, s);
                        if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.ix_weights_proj, sc.d_ix_w, T, false);

                        launch_dsv4_indexer_scores(sc.d_ix_q, sc.d_ix_w, ix_cache, sc.d_ix_scores,
                                                   T, local_ix_h, cfg_.index_head_dim, comp_len,
                                                   ix_weight_scale, s);
                        if (tp_size_ == 2) {
                            allreduce_chunked(comm_, r, sc.d_ix_scores,
                                              static_cast<int64_t>(T) * comp_len, s);
                        }
                        launch_dsv4_indexer_select(sc.d_ix_scores, sc.d_cand_mask, sc.d_topk_idxs,
                                                   T, start_pos, ratio, comp_len, cfg_.index_topk,
                                                   lw.is_candidate_source, lw.uses_candidates,
                                                   cfg_.candidate_topk_blocks, cfg_.candidate_block_size, s,
                                                   0, nullptr, sc.d_cand_blk_sc);
                    }
                }

                // Now rotate & pack compressed latents into comp_kv_cache (after indexer read pre-RoPE!)
                if (lw.is_kv_source && n_new > 0) {
                    launch_dsv4_rope_partial(sc.d_comp_latent, rope_cos, rope_sin, n_new, 1,
                                             cfg_.head_dim, cfg_.qk_rope_head_dim,
                                             start_comp_idx * ratio, ratio, false, s);
                    launch_dsv4_compress_kv_pack(sc.d_comp_latent, comp_cache, n_new, start_comp_idx, s);
                }

                if (comp_len > 0) {
                    active_comp   = &comp_cache;
                    active_topk   = sc.d_topk_idxs;
                    active_topk_k = std::min(cfg_.index_topk, comp_len);
                }
            }

            // Unified CSA2 Sparse Attention + attn_sink + Fused Inverse RoPE
            launch_dsv4_csa2_sparse_attn(sc.d_q, lw.d_attn_sink, st.ranks[r].win_kv[l],
                                         (T > 1) ? sc.d_chunk_fp8 : nullptr,
                                         (T > 1) ? sc.d_chunk_scale : nullptr,
                                         active_comp, active_topk, active_topk_k,
                                         rope_cos, rope_sin, sc.d_attn_out,
                                         T, start_pos, local_h, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                         attn_scale, s, cfg_.index_topk,
                                         nullptr, (T == 1) ? sc.d_csa2_split : nullptr);
            if (T > 1) {
                launch_dsv4_window_kv_commit(sc.d_chunk_fp8, sc.d_chunk_scale, st.ranks[r].win_kv[l],
                                             T, start_pos, s);
            }

            if (is_reference_mode_) {
                launch_dsv4_fp8_act_quant_inplace(sc.d_attn_out, T * local_groups,
                                                  (cfg_.num_attention_heads / cfg_.o_groups) * cfg_.head_dim, s);
            }
            toc(tp_attn, prof_attn);

            // Grouped LoRA Output Projection: wo_a -> wo_b -> P2P AllReduce
            auto tp_wo = tic();
            launch_dsv4_grouped_wo_a(sc.d_attn_out, lw.wo_a.mat.d_ptr, lw.wo_a.d_fp8_scale, lw.wo_a.mat.codec,
                                     lw.wo_a.mat.hadamard_seed,
                                     (lw.wo_a.mat.out_fwht_seed ? TENSOR_FLAG_FWHT_OUT : 0u),
                                     sc.d_wo_a_out, nullptr,
                                     T, local_groups, cfg_.o_lora_rank,
                                     (cfg_.num_attention_heads / cfg_.o_groups) * cfg_.head_dim, s);
            run_linear(r, sc.d_wo_a_out, lw.wo_b, sc.d_sub_out, T, false);
            toc(tp_wo, prof_wo);
            auto tp_ar1 = tic();
            if (tp_size_ == 2) {
                allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
            }
            toc(tp_ar1, prof_ar);
            if (T > 1 && (l < 4 || l == 14 || l == 19 || l == 20 || l == 39)) {
                trace_vec("attn_out", l, sc.d_sub_out + static_cast<size_t>(T - 1) * H, H);
            }

            // Attention mHC Post + swap cur_hc/alt_hc & pre_mix (zero memcpy!)
            auto tp_mhc2 = tic();
            launch_dsv4_hc_post(sc.d_sub_out, cur_hc, sc.d_hc_post, sc.d_hc_comb,
                                alt_hc, T, H, hc, s);
            std::swap(cur_hc, alt_hc);
            std::swap(cur_pre, next_pre);

            // 2d. FFN / MoE mHC Pre + Mixes
            launch_dsv4_hc_mixes_sinkhorn(cur_hc, lw.d_hc_ffn_fn, lw.d_hc_ffn_scale, lw.d_hc_ffn_base,
                                          next_pre, sc.d_hc_post, sc.d_hc_comb,
                                          T, H, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, s);
            launch_dsv4_hc_pre(cur_hc, cur_pre, lw.d_ffn_norm, sc.d_x_sub, T, H, hc, cfg_.rms_norm_eps, s);
            toc(tp_mhc2, prof_mhc);

            // Router Gate: sqrt(softplus) + biased top-6 + unbiased norm * 1.5
            auto tp_rt = tic();
            launch_dsv4_router_gate(sc.d_x_sub, lw.router_gate.mat.d_ptr, lw.router_gate.mat.codec,
                                    lw.d_router_bias, sc.d_router_ids, sc.d_router_w,
                                    T, H, cfg_.n_routed_experts, K_top,
                                    cfg_.gate_temp, cfg_.routed_scaling_factor, score_func_id, s,
                                    sc.d_router_sc);
            toc(tp_rt, prof_router);
            auto tp_moe = tic();

            // Routed Experts (EP-sharded across ranks: e0 = r * local_experts)
            const int e0 = r * local_experts;
            if (lw.is_native_fp4_staged) {
                // Native reference mode: stage ONLY active local experts via pinned bounce buffer
                // (avoids ROCm CLR unpinned staging pool deadlock under multi-GPU concurrent mmap copies!)
                size_t w13_e = static_cast<size_t>(I) * (H / 2);
                size_t s13_e = static_cast<size_t>(I) * (H / 32);
                size_t w2_e  = static_cast<size_t>(H) * (I / 2);
                size_t s2_e  = static_cast<size_t>(H) * (I / 32);
                size_t ids_bytes = static_cast<size_t>(T) * K_top * sizeof(int32_t);
                size_t one_exp_bytes = 2 * w13_e + 2 * s13_e + w2_e + s2_e;
                sc.ensure_host_pin(std::max(one_exp_bytes, ids_bytes), r);

                ROQ_HIP_CHECK(hipMemcpyAsync(sc.h_st_pin, sc.d_router_ids, ids_bytes, hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
                std::vector<int32_t> h_ids(static_cast<size_t>(T) * K_top);
                std::memcpy(h_ids.data(), sc.h_st_pin, ids_bytes);

                std::unordered_map<int, int> active_map;
                std::vector<int> active_list;
                std::vector<int32_t> remapped(h_ids.size(), -1);
                for (size_t i = 0; i < h_ids.size(); ++i) {
                    int le = h_ids[i] - e0;
                    if (le >= 0 && le < local_experts) {
                        auto it = active_map.find(le);
                        if (it == active_map.end()) {
                            int slot = static_cast<int>(active_list.size());
                            active_map[le] = slot;
                            active_list.push_back(le);
                            remapped[i] = slot;
                        } else {
                            remapped[i] = it->second;
                        }
                    }
                }

                // Process in batches of <= kMaxStageExperts (32) in case large prefill hits >32 unique experts
                ROQ_HIP_CHECK(hipMemsetAsync(sc.d_sub_out, 0, static_cast<size_t>(T) * H * 4, s));

                const size_t off_w1   = 0;
                const size_t off_w1_s = off_w1   + w13_e;
                const size_t off_w3   = off_w1_s + s13_e;
                const size_t off_w3_s = off_w3   + w13_e;
                const size_t off_w2   = off_w3_s + s13_e;
                const size_t off_w2_s = off_w2   + w2_e;

                for (size_t b0 = 0; b0 < active_list.size(); b0 += Dsv4ScratchGPU::kMaxStageExperts) {
                    int bcnt = static_cast<int>(std::min<size_t>(Dsv4ScratchGPU::kMaxStageExperts, active_list.size() - b0));
                    for (int si = 0; si < bcnt; ++si) {
                        int le = active_list[b0 + si];
                        std::memcpy(sc.h_st_pin + off_w1,   lw.h_fp4_w1[le],   w13_e);
                        std::memcpy(sc.h_st_pin + off_w1_s, lw.h_fp4_w1_s[le], s13_e);
                        std::memcpy(sc.h_st_pin + off_w3,   lw.h_fp4_w3[le],   w13_e);
                        std::memcpy(sc.h_st_pin + off_w3_s, lw.h_fp4_w3_s[le], s13_e);
                        std::memcpy(sc.h_st_pin + off_w2,   lw.h_fp4_w2[le],   w2_e);
                        std::memcpy(sc.h_st_pin + off_w2_s, lw.h_fp4_w2_s[le], s2_e);
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w1   + si * w13_e, sc.h_st_pin + off_w1,   w13_e, hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w1_s + si * s13_e, sc.h_st_pin + off_w1_s, s13_e, hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w3   + si * w13_e, sc.h_st_pin + off_w3,   w13_e, hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w3_s + si * s13_e, sc.h_st_pin + off_w3_s, s13_e, hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w2   + si * w2_e,  sc.h_st_pin + off_w2,   w2_e,  hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_w2_s + si * s2_e,  sc.h_st_pin + off_w2_s, s2_e,  hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipStreamSynchronize(s));
                    }
                    int32_t* p_batch_ids = reinterpret_cast<int32_t*>(sc.h_st_pin);
                    for (size_t i = 0; i < h_ids.size(); ++i) {
                        int rm = remapped[i];
                        p_batch_ids[i] = (rm >= static_cast<int>(b0) && rm < static_cast<int>(b0 + bcnt))
                                             ? (rm - static_cast<int>(b0)) : -1;
                    }
                    ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_remap_ids, p_batch_ids, ids_bytes, hipMemcpyHostToDevice, s));
                    ROQ_HIP_CHECK(hipStreamSynchronize(s));
                    // Accumulate into d_sub_out via d_engram_kv (unused here!) as temp if b0 > 0
                    float* dst_p = (b0 == 0) ? sc.d_sub_out : sc.d_engram_kv;
                    launch_dsv4_fp4_b32_moe_forward(sc.d_x_sub, sc.d_st_remap_ids, sc.d_router_w,
                                                    sc.d_st_w1_ptrs, sc.d_st_w1_s_ptrs,
                                                    sc.d_st_w3_ptrs, sc.d_st_w3_s_ptrs,
                                                    sc.d_st_w2_ptrs, sc.d_st_w2_s_ptrs,
                                                    dst_p, sc.d_moe_mid,
                                                    T, K_top, H, I, 0, bcnt, cfg_.swiglu_limit, s);
                    if (b0 > 0) {
                        int64_t n = static_cast<int64_t>(T) * H;
                        launch_dsv4_vec_add_inplace(sc.d_sub_out, dst_p, n, s);
                    }
                    ROQ_HIP_CHECK(hipStreamSynchronize(s));
                }
            } else if (lw.is_roq_host_staged) {
                // Tier C: ROQ v4 host-mmap active-expert staging via pinned bounce buffer
                int inter = lw.roq_expert_inter;
                size_t e13_b = matrix_payload_bytes(2 * inter, H, lw.h_roq_w13_codec);
                size_t e2_b  = matrix_payload_bytes(H, inter, lw.h_roq_w2_codec);
                size_t ids_bytes = static_cast<size_t>(T) * K_top * sizeof(int32_t);
                sc.ensure_host_pin(std::max(e13_b + e2_b, ids_bytes), r);

                ROQ_HIP_CHECK(hipMemcpyAsync(sc.h_st_pin, sc.d_router_ids, ids_bytes, hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
                std::vector<int32_t> h_ids(static_cast<size_t>(T) * K_top);
                std::memcpy(h_ids.data(), sc.h_st_pin, ids_bytes);

                std::unordered_map<int, int> active_map;
                std::vector<int> active_list;
                std::vector<int32_t> remapped(h_ids.size(), -1);
                for (size_t i = 0; i < h_ids.size(); ++i) {
                    int le = h_ids[i] - e0;
                    if (le >= 0 && le < local_experts) {
                        auto it = active_map.find(le);
                        if (it == active_map.end()) {
                            int slot = static_cast<int>(active_list.size());
                            active_map[le] = slot;
                            active_list.push_back(le);
                            remapped[i] = slot;
                        } else {
                            remapped[i] = it->second;
                        }
                    }
                }
                int n_act = static_cast<int>(active_list.size());
                if (n_act == 0) {
                    ROQ_HIP_CHECK(hipMemsetAsync(sc.d_sub_out, 0, static_cast<size_t>(T) * H * 4, s));
                } else {
                    const uint8_t* src13 = static_cast<const uint8_t*>(lw.h_roq_w13_src);
                    const uint8_t* src2  = static_cast<const uint8_t*>(lw.h_roq_w2_src);
                    constexpr int kMaxRoqStage = 32;
                    int stage_cap = std::min(n_act, kMaxRoqStage);
                    sc.ensure_roq_stage(static_cast<size_t>(stage_cap) * e13_b, static_cast<size_t>(stage_cap) * e2_b, r);
                    ROQ_HIP_CHECK(hipMemsetAsync(sc.d_sub_out, 0, static_cast<size_t>(T) * H * 4, s));

                    for (int b0 = 0; b0 < n_act; b0 += kMaxRoqStage) {
                        int bcnt = std::min(kMaxRoqStage, n_act - b0);
                        for (int si = 0; si < bcnt; ++si) {
                            int le = active_list[b0 + si];
                            std::memcpy(sc.h_st_pin,         src13 + static_cast<size_t>(le) * e13_b, e13_b);
                            std::memcpy(sc.h_st_pin + e13_b, src2  + static_cast<size_t>(le) * e2_b,  e2_b);
                            ROQ_HIP_CHECK(hipMemcpyAsync(static_cast<uint8_t*>(sc.d_st_roq_w13) + si * e13_b,
                                                         sc.h_st_pin, e13_b, hipMemcpyHostToDevice, s));
                            ROQ_HIP_CHECK(hipMemcpyAsync(static_cast<uint8_t*>(sc.d_st_roq_w2) + si * e2_b,
                                                         sc.h_st_pin + e13_b, e2_b, hipMemcpyHostToDevice, s));
                            ROQ_HIP_CHECK(hipStreamSynchronize(s));
                        }
                        int32_t* p_batch_ids = reinterpret_cast<int32_t*>(sc.h_st_pin);
                        for (size_t i = 0; i < h_ids.size(); ++i) {
                            int rm = remapped[i];
                            p_batch_ids[i] = (rm >= b0 && rm < b0 + bcnt) ? (rm - b0) : -1;
                        }
                        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_st_remap_ids, p_batch_ids, ids_bytes, hipMemcpyHostToDevice, s));
                        ROQ_HIP_CHECK(hipStreamSynchronize(s));
                        launch_roq_ft_moe_forward(sc.d_x_sub, sc.d_st_remap_ids, sc.d_router_w,
                                                  sc.d_st_roq_w13, sc.d_st_roq_w2,
                                                  lw.h_roq_w13_codec, lw.h_roq_w2_codec,
                                                  lw.h_roq_w13_seed, lw.experts_w13.out_fwht_seed,
                                                  lw.h_roq_w2_seed,  lw.experts_w2.out_fwht_seed,
                                                  sc.d_moe_mid, sc.d_sub_out,
                                                  T, H, inter, H, 0, bcnt, K_top,
                                                  FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, true, s);
                        ROQ_HIP_CHECK(hipStreamSynchronize(s));
                    }
                }
            } else {
                // Tier A (VRAM) & Tier B (Zero-Copy Pinned Host GTT): 100% direct GPU kernel, ZERO host sync!
                launch_roq_ft_moe_forward(sc.d_x_sub, sc.d_router_ids, sc.d_router_w,
                                          lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                          lw.experts_w13.codec, lw.experts_w2.codec,
                                          lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                          lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                          sc.d_moe_mid, sc.d_sub_out,
                                          T, H, lw.roq_expert_inter, H, e0, local_experts, K_top,
                                          FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
            }

            toc(tp_moe, lw.experts_w13.is_host_pinned ? prof_moe_gtt : prof_moe_vram);

            // Zero-split branch-parallel TP=2 overlap across all 40 layers (T >= 32):
            //   AR(sc.d_sub_out, T*H) on high-priority comm_stream  ||  Replicated Shared Expert on main stream!
            // Runs at FULL batch T (zero duplicate 384E expert reads, zero extra VRAM)!
            if (use_dsv4_ovl) {
                hipStream_t cstream = rk.comm_stream;
                hipEvent_t ev_moe_ready = rk.ovl_events[static_cast<size_t>(l) * 2 + 0];
                hipEvent_t ev_moe_done  = rk.ovl_events[static_cast<size_t>(l) * 2 + 1];

                ROQ_HIP_CHECK(hipEventRecord(ev_moe_ready, s));
                ROQ_HIP_CHECK(hipStreamWaitEvent(cstream, ev_moe_ready, 0));
                allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, cstream, ovl_pb, ovl_rb);
                ROQ_HIP_CHECK(hipEventRecord(ev_moe_done, cstream));

                if (is_ft_codec(lw.shared_w1.mat.codec) && is_ft_codec(lw.shared_w3.mat.codec) &&
                    lw.shared_w1.mat.hadamard_seed == lw.shared_w3.mat.hadamard_seed &&
                    lw.shared_w1.mat.lora == nullptr && lw.shared_w3.mat.lora == nullptr) {
                    const void* ws[2] = {lw.shared_w1.mat.d_ptr, lw.shared_w3.mat.d_ptr};
                    float* ys[2]      = {sc.d_shared_g, sc.d_shared_u};
                    const int ns[2]   = {lw.shared_w1.mat.rows, lw.shared_w3.mat.rows};
                    const Codec cs[2] = {lw.shared_w1.mat.codec, lw.shared_w3.mat.codec};
                    const uint32_t os[2] = {lw.shared_w1.mat.out_fwht_seed, lw.shared_w3.mat.out_fwht_seed};
                    launch_roq_ft_linear_reuse(sc.d_x_sub, T, H, lw.shared_w1.mat.hadamard_seed,
                                               2, ws, ys, ns, cs, os, s, 0);
                } else {
                    run_linear(r, sc.d_x_sub, lw.shared_w1, sc.d_shared_g, T, false);
                    run_linear(r, sc.d_x_sub, lw.shared_w3, sc.d_shared_u, T, false);
                }
                launch_dsv4_swiglu_clamp(sc.d_shared_g, sc.d_shared_u, sc.d_shared_act,
                                         static_cast<int64_t>(T) * I, cfg_.swiglu_limit, s);
                // Write shared_w2 into sc.d_x_sub (no longer needed after w1/w3), then add after AR finishes!
                run_linear(r, sc.d_shared_act, lw.shared_w2, sc.d_x_sub, T, false);
                ROQ_HIP_CHECK(hipStreamWaitEvent(s, ev_moe_done, 0));
                launch_dsv4_vec_add_inplace(sc.d_sub_out, sc.d_x_sub, static_cast<int64_t>(T) * H, s);
            } else {
                auto tp_ar2 = tic();
                if (tp_size_ == 2) {
                    allreduce_chunked(comm_, r, sc.d_sub_out, static_cast<int64_t>(T) * H, s);
                }
                toc(tp_ar2, prof_ar);
                if (T > 1 && (l < 4 || l == 14 || l == 19 || l == 20 || l == 39)) {
                    trace_vec("moe_routed", l, sc.d_sub_out + static_cast<size_t>(T - 1) * H, H);
                }

                // Shared Expert (replicated on both ranks): silu(min(w1(x), 10)) * clamp(w3(x), -10, 10) -> w2 + add!
                auto tp_sh = tic();
                if (is_ft_codec(lw.shared_w1.mat.codec) && is_ft_codec(lw.shared_w3.mat.codec) &&
                    lw.shared_w1.mat.hadamard_seed == lw.shared_w3.mat.hadamard_seed &&
                    lw.shared_w1.mat.lora == nullptr && lw.shared_w3.mat.lora == nullptr) {
                    const void* ws[2] = {lw.shared_w1.mat.d_ptr, lw.shared_w3.mat.d_ptr};
                    float* ys[2]      = {sc.d_shared_g, sc.d_shared_u};
                    const int ns[2]   = {lw.shared_w1.mat.rows, lw.shared_w3.mat.rows};
                    const Codec cs[2] = {lw.shared_w1.mat.codec, lw.shared_w3.mat.codec};
                    const uint32_t os[2] = {lw.shared_w1.mat.out_fwht_seed, lw.shared_w3.mat.out_fwht_seed};
                    launch_roq_ft_linear_reuse(sc.d_x_sub, T, H, lw.shared_w1.mat.hadamard_seed,
                                               2, ws, ys, ns, cs, os, s, 0);
                } else {
                    run_linear(r, sc.d_x_sub, lw.shared_w1, sc.d_shared_g, T, false);
                    run_linear(r, sc.d_x_sub, lw.shared_w3, sc.d_shared_u, T, false);
                }
                launch_dsv4_swiglu_clamp(sc.d_shared_g, sc.d_shared_u, sc.d_shared_act,
                                         static_cast<int64_t>(T) * I, cfg_.swiglu_limit, s);
                if (lw.shared_w2.is_native_fp8()) {
                    run_linear(r, sc.d_shared_act, lw.shared_w2, sc.d_x_sub, T, false);
                    launch_dsv4_vec_add_inplace(sc.d_sub_out, sc.d_x_sub, static_cast<int64_t>(T) * H, s);
                } else {
                    run_linear(r, sc.d_shared_act, lw.shared_w2, sc.d_sub_out, T, true);
                }
                toc(tp_sh, prof_shared);
            }
            if (T > 1 && (l < 4 || l == 14 || l == 19 || l == 20 || l == 39)) {
                trace_vec("ffn_total", l, sc.d_sub_out + static_cast<size_t>(T - 1) * H, H);
            }

            // FFN mHC Post + swap cur_hc/alt_hc & pre_mix
            auto tp_mhc3 = tic();
            launch_dsv4_hc_post(sc.d_sub_out, cur_hc, sc.d_hc_post, sc.d_hc_comb,
                                alt_hc, T, H, hc, s);
            std::swap(cur_hc, alt_hc);
            std::swap(cur_pre, next_pre);
            toc(tp_mhc3, prof_mhc);
            if (T > 1 && (l < 4 || l == 14 || l == 19 || l == 20 || l == 39)) {
                trace_vec("hc_out", l, cur_hc + static_cast<size_t>(T - 1) * hc * H, H);
            }
        }

        // 3. Final Collapse + Final RMSNorm + LM Head
        if (compute_logits) {
            auto tp_hd = tic();
            launch_dsv4_hc_pre(cur_hc, cur_pre, rk.d_final_norm, sc.d_x_sub, T, H, hc, cfg_.rms_norm_eps, s);
            if (T > 1) trace_vec("final_x", 40, sc.d_x_sub + static_cast<size_t>(T - 1) * H, H);
            int log_rows = all_logits ? T : 1;
            const float* x_lm = all_logits ? sc.d_x_sub : (sc.d_x_sub + static_cast<int64_t>(T - 1) * H);

            if (topk_mode && !all_logits) {
                Dsv4MatrixGPU lm_wrap;
                lm_wrap.mat = rk.lm_head;
                run_linear(r, x_lm, lm_wrap, sc.d_logits, 1, false);
                float inv_t = 1.0f / std::max(temperature, 1e-5f);
                launch_roq_logits_topk_sumexp(sc.d_logits, 1, rk.vocab_count, inv_t, nullptr,
                                              sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                              sc.topk_sc.d_blk_max, sc.topk_sc.d_blk_sum,
                                              sc.topk_sc.d_out_vals, sc.topk_sc.d_out_idx,
                                              sc.topk_sc.d_out_max, sc.topk_sc.d_out_sum, s);
            } else if (greedy_argmax && !all_logits && is_ft_codec(rk.lm_head.codec) &&
                       rk.lm_head.lora == nullptr && log_rows <= 8) {
                launch_roq_ft_lm_head_argmax(x_lm, rk.lm_head.d_ptr, rk.lm_head.codec,
                                             rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                             log_rows, rk.vocab_count, H,
                                             sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                             sc.d_argmax_val, sc.d_argmax_idx, s);
            } else {
                Dsv4MatrixGPU lm_wrap;
                lm_wrap.mat = rk.lm_head;
                run_linear(r, x_lm, lm_wrap, sc.d_logits, log_rows, false);
                if (greedy_argmax && !all_logits) {
                    launch_argmax_fp32(sc.d_logits, rk.vocab_count,
                                       sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                       sc.d_argmax_val, sc.d_argmax_idx, s);
                }
            }
            toc(tp_hd, prof_head);
        }
        if (do_profile && r == 0) {
            double tot = prof_engram + prof_mhc + prof_attn + prof_wo + prof_router +
                         prof_moe_vram + prof_moe_gtt + prof_shared + prof_ar + prof_head;
            fprintf(stderr,
                    "[PROFILE T=1] total=%.2fms | engram=%.2f mhc=%.2f attn=%.2f wo=%.2f router=%.2f "
                    "moe_vram=%.2f moe_gtt=%.2f shared=%.2f ar=%.2f head=%.2f\n",
                    tot, prof_engram, prof_mhc, prof_attn, prof_wo, prof_router,
                    prof_moe_vram, prof_moe_gtt, prof_shared, prof_ar, prof_head);
        }
    };

    if (tp_size_ == 2) {
        rank_runner_.run_both(run_rank);
    } else {
        run_rank(0);
    }

    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamSynchronize(ranks_[r].stream));
    }
    if (is_reference_mode_ && T > 8 && kept_st_ref_) {
        kept_st_ref_->evict_file_cache();
    }

    st.cur_pos += T;

    if (compute_logits) {
        if (topk_mode && !all_logits && out_greedy_tok && rng) {
            float shard_vals[2][64]{};
            int32_t shard_idx[2][64]{};
            float shard_max[2] = {-1e30f, -1e30f};
            float shard_sum[2] = {0.0f, 0.0f};
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& sc = ranks_[r].scratch;
                ROQ_HIP_CHECK(hipMemcpy(shard_vals[r], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(shard_idx[r],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(&shard_max[r], sc.topk_sc.d_out_max,  sizeof(float), hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(&shard_sum[r], sc.topk_sc.d_out_sum,  sizeof(float), hipMemcpyDeviceToHost));
            }
            int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
            TopKDist dist;
            build_topk_dist_from_shards(tp_size_, vstarts, shard_max, shard_sum, shard_vals, shard_idx,
                                        temperature, top_p, dist, 64);
            *out_greedy_tok = sample_from_topk_dist(dist, *rng);
        } else if (greedy_argmax && !all_logits && out_greedy_tok) {
            float best_val = -1e38f;
            int32_t best_id = 0;
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                float v = 0.0f;
                int32_t idx = 0;
                ROQ_HIP_CHECK(hipMemcpy(&v,   ranks_[r].scratch.d_argmax_val, 4, hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(&idx, ranks_[r].scratch.d_argmax_idx, 4, hipMemcpyDeviceToHost));
                if (v > best_val) {
                    best_val = v;
                    best_id  = ranks_[r].vocab_start + idx;
                }
            }
            *out_greedy_tok = best_id;
        } else if (out_logits) {
            int log_rows = all_logits ? T : 1;
            out_logits->assign(static_cast<size_t>(log_rows) * cfg_.vocab_size, 0.0f);
            for (int r = 0; r < tp_size_; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                std::vector<float> loc(static_cast<size_t>(log_rows) * ranks_[r].vocab_count);
                ROQ_HIP_CHECK(hipMemcpy(loc.data(), ranks_[r].scratch.d_logits,
                                        loc.size() * sizeof(float), hipMemcpyDeviceToHost));
                for (int row = 0; row < log_rows; ++row) {
                    std::memcpy(out_logits->data() + static_cast<size_t>(row) * cfg_.vocab_size + ranks_[r].vocab_start,
                                loc.data() + static_cast<size_t>(row) * ranks_[r].vocab_count,
                                static_cast<size_t>(ranks_[r].vocab_count) * sizeof(float));
                }
            }
        }
    }
}

// ============================================================================
// Public IModelEngine Interface
// ============================================================================

void DeepSeekV4Engine::forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                               std::vector<float>& out_logits, bool return_all_logits) {
    auto& st = dynamic_cast<DeepSeekV4SequenceState&>(state);
    int total = static_cast<int>(tokens.size());
    if (total == 0) return;

    if (return_all_logits) {
        out_logits.clear();
        out_logits.reserve(static_cast<size_t>(total) * cfg_.vocab_size);
        int step = std::min(max_prefill_chunk_, std::max(1, ranks_[0].scratch.logits_rows_max));
        for (int off = 0; off < total; off += step) {
            if (is_cancelled()) { out_logits.clear(); return; }
            int chunk = std::min(step, total - off);
            std::vector<float> part;
            forward_chunk(tokens, off, chunk, st, true, true, false, &part, nullptr);
            out_logits.insert(out_logits.end(), part.begin(), part.end());
        }
    } else {
        for (int off = 0; off < total; off += max_prefill_chunk_) {
            if (is_cancelled()) { out_logits.clear(); return; }
            int chunk = std::min(max_prefill_chunk_, total - off);
            bool last = (off + chunk == total);
            forward_chunk(tokens, off, chunk, st, last, false, false, last ? &out_logits : nullptr, nullptr);
        }
    }
}

// ============================================================================
// Dual-Parity Static HIP Graph Capture for T == 1 Decode (Greedy & Top-K!)
// ============================================================================

void DeepSeekV4Engine::destroy_decode_graphs() {
    for (int p = 0; p < 2; ++p) {
        for (int r = 0; r < 2; ++r) {
            if (decode_graph_exec_[p][r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(decode_graph_exec_[p][r]);
                decode_graph_exec_[p][r] = nullptr;
            }
            if (decode_sample_graph_exec_[p][r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(decode_sample_graph_exec_[p][r]);
                decode_sample_graph_exec_[p][r] = nullptr;
            }
        }
    }
    graph_state_     = nullptr;
    graph_kv_cap_    = 0;
    graph_ix_bucket_ = 0;
}

void DeepSeekV4Engine::record_decode_rank(int r, DeepSeekV4SequenceState& st,
                                          int parity, int ix_bucket, bool topk_mode) {
    auto& rk = ranks_[r];
    auto& sc = rk.scratch;
    hipStream_t s = rk.stream;
    ROQ_HIP_CHECK(hipSetDevice(r));

    const int H = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int local_h = cfg_.num_attention_heads / tp_size_;
    const int local_groups = cfg_.o_groups / tp_size_;
    const int local_ix_h = cfg_.index_n_heads / tp_size_;
    const int local_experts = cfg_.n_routed_experts / tp_size_;
    const int I = cfg_.moe_intermediate_size;
    const int K_top = cfg_.num_experts_per_tok;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const float ix_weight_scale = (1.0f / std::sqrt(static_cast<float>(cfg_.index_head_dim))) *
                                  (1.0f / std::sqrt(static_cast<float>(cfg_.index_n_heads)));
    const int score_func_id = (cfg_.scoring_func == "sigmoid") ? 1 : (cfg_.scoring_func == "softmax" ? 2 : 0);

    launch_dsv4_embed_repeat_hc(rk.tok_emb.d_ptr, rk.tok_emb.codec, rk.tok_emb.hadamard_seed,
                                sc.d_tokens, sc.d_hc_streams, sc.d_hc_pre, 1, H, hc, s);

    float* cur_hc   = sc.d_hc_streams;
    float* alt_hc   = sc.d_hc_res;
    float* cur_pre  = sc.d_hc_pre;
    float* next_pre = sc.d_hc_next_pre;

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = rk.layers[l];

        // 1. Engram residual injection (reads pre-uploaded d_engram_slots[eslot]!)
        if (lw.engram.present && lw.engram.engram_slot >= 0 && lw.engram.engram_slot < 2) {
            run_linear(r, sc.d_engram_slots[lw.engram.engram_slot], lw.engram.wkv, sc.d_engram_kv, 1, false);
            launch_dsv4_engram_gate_add(cur_hc, sc.d_engram_kv,
                                        lw.engram.d_q_weight, lw.engram.d_k_weight,
                                        1, H, hc, cfg_.rms_norm_eps, s);
        }

        // 2. Attention mHC Pre + Mixes
        launch_dsv4_hc_mixes_sinkhorn(cur_hc, lw.d_hc_attn_fn, lw.d_hc_attn_scale, lw.d_hc_attn_base,
                                      next_pre, sc.d_hc_post, sc.d_hc_comb,
                                      1, H, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, s);
        launch_dsv4_hc_pre(cur_hc, cur_pre, lw.d_attn_norm, sc.d_x_sub, 1, H, hc, cfg_.rms_norm_eps, s);

        // 3. CSA2 Attention (100% d_pos_ptr dynamic indexing!)
        const float* rope_cos = (lw.compress_ratio > 0) ? rk.d_rope_cos_comp : rk.d_rope_cos_base;
        const float* rope_sin = (lw.compress_ratio > 0) ? rk.d_rope_sin_comp : rk.d_rope_sin_base;

        const bool has_comp = (lw.compress_ratio > 0 && lw.active_kv_source_slot >= 0);
        const bool need_comp_kv   = has_comp && lw.is_kv_source;
        const bool need_comp_gate = need_comp_kv && (lw.compress_ratio > 1);
        const bool need_ix_w      = has_comp && lw.is_index_source;

        bool did_xsub_reuse = false;
        if (is_ft_codec(lw.wq_a.mat.codec) && is_ft_codec(lw.wkv.mat.codec) &&
            lw.wq_a.mat.hadamard_seed == lw.wkv.mat.hadamard_seed &&
            lw.wq_a.mat.lora == nullptr && lw.wkv.mat.lora == nullptr) {
            const uint32_t sd = lw.wq_a.mat.hadamard_seed;
            bool ok = true;
            if (need_comp_kv   && (!is_ft_codec(lw.comp_wkv.mat.codec)   || lw.comp_wkv.mat.hadamard_seed   != sd || lw.comp_wkv.mat.lora != nullptr)) ok = false;
            if (need_comp_gate && (!is_ft_codec(lw.comp_wgate.mat.codec) || lw.comp_wgate.mat.hadamard_seed != sd || lw.comp_wgate.mat.lora != nullptr)) ok = false;
            if (need_ix_w      && (!is_ft_codec(lw.ix_weights_proj.mat.codec) || lw.ix_weights_proj.mat.hadamard_seed != sd || lw.ix_weights_proj.mat.lora != nullptr)) ok = false;
            if (ok) {
                const void* ws[5]; float* ys[5]; int ns[5]; Codec cs[5]; uint32_t os[5];
                int np = 0;
                auto push_p = [&](const Dsv4MatrixGPU& m, float* y) {
                    ws[np] = m.mat.d_ptr; ys[np] = y; ns[np] = m.mat.rows;
                    cs[np] = m.mat.codec; os[np] = m.mat.out_fwht_seed; ++np;
                };
                push_p(lw.wq_a, sc.d_qr);
                push_p(lw.wkv,  sc.d_kv);
                if (need_comp_kv) {
                    push_p(lw.comp_wkv, (lw.compress_ratio == 1) ? sc.d_comp_latent : sc.d_comp_kv_raw);
                    if (need_comp_gate) push_p(lw.comp_wgate, sc.d_comp_sc_raw);
                }
                if (need_ix_w) push_p(lw.ix_weights_proj, sc.d_ix_w);
                launch_roq_ft_linear_reuse(sc.d_x_sub, 1, H, sd, np, ws, ys, ns, cs, os, s, 0);
                did_xsub_reuse = true;
            }
        }

        if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.wq_a, sc.d_qr, 1, false);
        launch_dsv4_rmsnorm(sc.d_qr, lw.d_q_norm, sc.d_qr, 1, cfg_.q_lora_rank, cfg_.rms_norm_eps, s);
        bool did_qr_reuse = false;
        if (need_ix_w && is_ft_codec(lw.wq_b.mat.codec) && is_ft_codec(lw.ix_wq_b.mat.codec) &&
            lw.wq_b.mat.hadamard_seed == lw.ix_wq_b.mat.hadamard_seed &&
            lw.wq_b.mat.lora == nullptr && lw.ix_wq_b.mat.lora == nullptr) {
            const void* ws[2]    = {lw.wq_b.mat.d_ptr, lw.ix_wq_b.mat.d_ptr};
            float* ys[2]         = {sc.d_q, sc.d_ix_q};
            const int ns[2]      = {lw.wq_b.mat.rows, lw.ix_wq_b.mat.rows};
            const Codec cs[2]    = {lw.wq_b.mat.codec, lw.ix_wq_b.mat.codec};
            const uint32_t os[2] = {lw.wq_b.mat.out_fwht_seed, lw.ix_wq_b.mat.out_fwht_seed};
            launch_roq_ft_linear_reuse(sc.d_qr, 1, cfg_.q_lora_rank, lw.wq_b.mat.hadamard_seed,
                                       2, ws, ys, ns, cs, os, s, 0);
            did_qr_reuse = true;
        } else {
            run_linear(r, sc.d_qr, lw.wq_b, sc.d_q, 1, false);
        }
        launch_dsv4_rope_partial(sc.d_q, rope_cos, rope_sin, 1, local_h, cfg_.head_dim,
                                 cfg_.qk_rope_head_dim, 0, 1, false, s, sc.d_pos, 1);

        if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.wkv, sc.d_kv, 1, false);
        launch_dsv4_rmsnorm(sc.d_kv, lw.d_kv_norm, sc.d_kv, 1, cfg_.head_dim, cfg_.rms_norm_eps, s);
        launch_dsv4_rope_partial(sc.d_kv, rope_cos, rope_sin, 1, 1, cfg_.head_dim,
                                 cfg_.qk_rope_head_dim, 0, 1, false, s, sc.d_pos, 1);
        launch_dsv4_window_kv_pack(sc.d_kv, st.ranks[r].win_kv[l], nullptr, nullptr, 1, 0, s, sc.d_pos);

        Dsv4CompressKVCache* active_comp = nullptr;
        int32_t* active_topk = nullptr;
        int active_topk_k = 0;

        if (has_comp) {
            const int ratio = lw.compress_ratio;
            const int sslot = lw.active_kv_source_slot;
            auto& comp_cache = st.ranks[r].comp_kv[sslot];
            auto& ix_cache   = st.ranks[r].ix_k[sslot];
            const bool emits_new = (ratio == 1) || (parity == 1);

            if (lw.is_kv_source) {
                if (ratio == 1) {
                    if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.comp_wkv, sc.d_comp_latent, 1, false);
                    launch_dsv4_rmsnorm(sc.d_comp_latent, lw.d_comp_norm, sc.d_comp_latent,
                                        1, cfg_.head_dim, cfg_.rms_norm_eps, s);
                } else {
                    if (!did_xsub_reuse) {
                        run_linear(r, sc.d_x_sub, lw.comp_wkv, sc.d_comp_kv_raw, 1, false);
                        run_linear(r, sc.d_x_sub, lw.comp_wgate, sc.d_comp_sc_raw, 1, false);
                    }
                    launch_dsv4_compressor_ratio2(sc.d_comp_kv_raw, sc.d_comp_sc_raw, lw.d_comp_norm,
                                                  comp_cache.d_kv_state, comp_cache.d_score_state,
                                                  sc.d_comp_latent, 1, 0, cfg_.head_dim,
                                                  cfg_.rms_norm_eps, s, sc.d_pos, parity);
                }
            }

            if (lw.is_index_source) {
                if (lw.is_kv_source && emits_new) {
                    run_linear(r, sc.d_comp_latent, lw.ix_wk, sc.d_ix_k, 1, false);
                    launch_dsv4_rmsnorm(sc.d_ix_k, lw.d_ix_k_norm, sc.d_ix_k,
                                        1, cfg_.index_head_dim, cfg_.rms_norm_eps, s);
                    launch_dsv4_rope_partial(sc.d_ix_k, rope_cos, rope_sin, 1, 1,
                                             cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                             0, ratio, false, s, sc.d_pos, ratio);
                    launch_dsv4_indexer_k_pack(sc.d_ix_k, ix_cache, 1, 0, s, sc.d_pos, ratio);
                }
                if (!did_qr_reuse) run_linear(r, sc.d_qr, lw.ix_wq_b, sc.d_ix_q, 1, false);
                launch_dsv4_rope_partial(sc.d_ix_q, rope_cos, rope_sin, 1, local_ix_h,
                                         cfg_.index_head_dim, cfg_.qk_rope_head_dim,
                                         0, 1, false, s, sc.d_pos, 1);
                launch_dsv4_fp4_act_quant_inplace(sc.d_ix_q, local_ix_h, cfg_.index_head_dim, s);
                if (!did_xsub_reuse) run_linear(r, sc.d_x_sub, lw.ix_weights_proj, sc.d_ix_w, 1, false);

                launch_dsv4_indexer_scores(sc.d_ix_q, sc.d_ix_w, ix_cache, sc.d_ix_scores,
                                           1, local_ix_h, cfg_.index_head_dim, ix_bucket,
                                           ix_weight_scale, s, ix_bucket, sc.d_pos, ratio);
                if (tp_size_ == 2) {
                    allreduce_chunked(comm_, r, sc.d_ix_scores, ix_bucket, s);
                }
                launch_dsv4_indexer_select(sc.d_ix_scores, sc.d_cand_mask, sc.d_topk_idxs,
                                           1, 0, ratio, ix_bucket, cfg_.index_topk,
                                           lw.is_candidate_source, lw.uses_candidates,
                                           cfg_.candidate_topk_blocks, cfg_.candidate_block_size, s,
                                           ix_bucket, sc.d_pos, sc.d_cand_blk_sc);
            }

            if (lw.is_kv_source && emits_new) {
                launch_dsv4_rope_partial(sc.d_comp_latent, rope_cos, rope_sin, 1, 1,
                                         cfg_.head_dim, cfg_.qk_rope_head_dim,
                                         0, ratio, false, s, sc.d_pos, ratio);
                launch_dsv4_compress_kv_pack(sc.d_comp_latent, comp_cache, 1, 0, s, sc.d_pos, ratio);
            }

            active_comp   = &comp_cache;
            active_topk   = sc.d_topk_idxs;
            active_topk_k = cfg_.index_topk;
        }

        launch_dsv4_csa2_sparse_attn(sc.d_q, lw.d_attn_sink, st.ranks[r].win_kv[l],
                                     nullptr, nullptr, active_comp, active_topk, active_topk_k,
                                     rope_cos, rope_sin, sc.d_attn_out,
                                     1, 0, local_h, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                     attn_scale, s, cfg_.index_topk, sc.d_pos, sc.d_csa2_split);

        launch_dsv4_grouped_wo_a(sc.d_attn_out, lw.wo_a.mat.d_ptr, lw.wo_a.d_fp8_scale, lw.wo_a.mat.codec,
                                 lw.wo_a.mat.hadamard_seed,
                                 (lw.wo_a.mat.out_fwht_seed ? TENSOR_FLAG_FWHT_OUT : 0u),
                                 sc.d_wo_a_out, nullptr,
                                 1, local_groups, cfg_.o_lora_rank,
                                 (cfg_.num_attention_heads / cfg_.o_groups) * cfg_.head_dim, s);
        run_linear(r, sc.d_wo_a_out, lw.wo_b, sc.d_sub_out, 1, false);
        if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, H, s);

        launch_dsv4_hc_post(sc.d_sub_out, cur_hc, sc.d_hc_post, sc.d_hc_comb, alt_hc, 1, H, hc, s);
        std::swap(cur_hc, alt_hc);
        std::swap(cur_pre, next_pre);

        // 4. FFN / MoE mHC Pre + Mixes + Router + Routed Experts + Shared Expert
        launch_dsv4_hc_mixes_sinkhorn(cur_hc, lw.d_hc_ffn_fn, lw.d_hc_ffn_scale, lw.d_hc_ffn_base,
                                      next_pre, sc.d_hc_post, sc.d_hc_comb,
                                      1, H, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, s);
        launch_dsv4_hc_pre(cur_hc, cur_pre, lw.d_ffn_norm, sc.d_x_sub, 1, H, hc, cfg_.rms_norm_eps, s);

        launch_dsv4_router_gate(sc.d_x_sub, lw.router_gate.mat.d_ptr, lw.router_gate.mat.codec,
                                lw.d_router_bias, sc.d_router_ids, sc.d_router_w,
                                1, H, cfg_.n_routed_experts, K_top,
                                cfg_.gate_temp, cfg_.routed_scaling_factor, score_func_id, s,
                                sc.d_router_sc);

        const int e0 = r * local_experts;
        launch_roq_ft_moe_forward(sc.d_x_sub, sc.d_router_ids, sc.d_router_w,
                                  lw.experts_w13.d_ptr, lw.experts_w2.d_ptr,
                                  lw.experts_w13.codec, lw.experts_w2.codec,
                                  lw.experts_w13.hadamard_seed, lw.experts_w13.out_fwht_seed,
                                  lw.experts_w2.hadamard_seed,  lw.experts_w2.out_fwht_seed,
                                  sc.d_moe_mid, sc.d_sub_out,
                                  1, H, lw.roq_expert_inter, H, e0, local_experts, K_top,
                                  FtMoeAct::SWIGLU_CLAMP, cfg_.swiglu_limit, 0.0f, false, s);
        if (tp_size_ == 2) allreduce_chunked(comm_, r, sc.d_sub_out, H, s);

        if (is_ft_codec(lw.shared_w1.mat.codec) && is_ft_codec(lw.shared_w3.mat.codec) &&
            lw.shared_w1.mat.hadamard_seed == lw.shared_w3.mat.hadamard_seed &&
            lw.shared_w1.mat.lora == nullptr && lw.shared_w3.mat.lora == nullptr) {
            const void* ws[2] = {lw.shared_w1.mat.d_ptr, lw.shared_w3.mat.d_ptr};
            float* ys[2]      = {sc.d_shared_g, sc.d_shared_u};
            const int ns[2]   = {lw.shared_w1.mat.rows, lw.shared_w3.mat.rows};
            const Codec cs[2] = {lw.shared_w1.mat.codec, lw.shared_w3.mat.codec};
            const uint32_t os[2] = {lw.shared_w1.mat.out_fwht_seed, lw.shared_w3.mat.out_fwht_seed};
            launch_roq_ft_linear_reuse(sc.d_x_sub, 1, H, lw.shared_w1.mat.hadamard_seed,
                                       2, ws, ys, ns, cs, os, s, 0);
        } else {
            run_linear(r, sc.d_x_sub, lw.shared_w1, sc.d_shared_g, 1, false);
            run_linear(r, sc.d_x_sub, lw.shared_w3, sc.d_shared_u, 1, false);
        }
        launch_dsv4_swiglu_clamp(sc.d_shared_g, sc.d_shared_u, sc.d_shared_act, I, cfg_.swiglu_limit, s);
        run_linear(r, sc.d_shared_act, lw.shared_w2, sc.d_sub_out, 1, true);

        launch_dsv4_hc_post(sc.d_sub_out, cur_hc, sc.d_hc_post, sc.d_hc_comb, alt_hc, 1, H, hc, s);
        std::swap(cur_hc, alt_hc);
        std::swap(cur_pre, next_pre);
    }

    // 5. Final Collapse + Final RMSNorm + LM Head + Argmax / Top-K
    launch_dsv4_hc_pre(cur_hc, cur_pre, rk.d_final_norm, sc.d_x_sub, 1, H, hc, cfg_.rms_norm_eps, s);
    if (topk_mode) {
        Dsv4MatrixGPU lm_wrap;
        lm_wrap.mat = rk.lm_head;
        run_linear(r, sc.d_x_sub, lm_wrap, sc.d_logits, 1, false);
        launch_roq_logits_topk_sumexp(sc.d_logits, 1, rk.vocab_count, 1.0f, sc.topk_sc.d_inv_temp,
                                      sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                      sc.topk_sc.d_blk_max, sc.topk_sc.d_blk_sum,
                                      sc.topk_sc.d_out_vals, sc.topk_sc.d_out_idx,
                                      sc.topk_sc.d_out_max, sc.topk_sc.d_out_sum, s);
    } else if (is_ft_codec(rk.lm_head.codec) && rk.lm_head.lora == nullptr) {
        launch_roq_ft_lm_head_argmax(sc.d_x_sub, rk.lm_head.d_ptr, rk.lm_head.codec,
                                     rk.lm_head.hadamard_seed, rk.lm_head.out_fwht_seed,
                                     1, rk.vocab_count, H,
                                     sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                                     sc.d_argmax_val, sc.d_argmax_idx, s);
    } else {
        Dsv4MatrixGPU lm_wrap;
        lm_wrap.mat = rk.lm_head;
        run_linear(r, sc.d_x_sub, lm_wrap, sc.d_logits, 1, false);
        launch_argmax_fp32(sc.d_logits, rk.vocab_count,
                           sc.d_lm_blk_vals, sc.d_lm_blk_idx,
                           sc.d_argmax_val, sc.d_argmax_idx, s);
    }
}

void DeepSeekV4Engine::capture_decode_graphs(DeepSeekV4SequenceState& st, int parity,
                                             int ix_bucket, bool topk_mode) {
    auto& slot = topk_mode ? decode_sample_graph_exec_[parity] : decode_graph_exec_[parity];
    for (int r = 0; r < tp_size_; ++r) {
        if (slot[r]) {
            (void)hipSetDevice(r);
            (void)hipGraphExecDestroy(slot[r]);
            slot[r] = nullptr;
        }
        ranks_[r].scratch.ensure_ix_buffers(1, ix_bucket, r);
    }
    auto cap = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
        ROQ_HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        record_decode_rank(r, st, parity, ix_bucket, topk_mode);
        hipGraph_t g = nullptr;
        ROQ_HIP_CHECK(hipStreamEndCapture(s, &g));
        ROQ_HIP_CHECK(hipGraphInstantiate(&slot[r], g, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphDestroy(g));
    };
    if (tp_size_ == 2) rank_runner_.run_both(cap);
    else               cap(0);
}

int32_t DeepSeekV4Engine::decode_step_graphed(int32_t token_id, DeepSeekV4SequenceState& st,
                                              bool topk_mode, float temperature, float top_p,
                                              std::mt19937* rng) {
    const int pos = st.cur_pos;
    if (!st.ensure_capacity(pos + 1)) {
        throw std::runtime_error("DeepSeekV4 sequence exceeded max_ctx=" + std::to_string(st.max_ctx));
    }
    int ix_bucket = 512;
    while (ix_bucket < pos + 1) ix_bucket <<= 1;

    if (graph_state_ != &st || graph_kv_cap_ != st.kv_capacity || graph_ix_bucket_ != ix_bucket) {
        destroy_decode_graphs();
        graph_state_     = &st;
        graph_kv_cap_    = st.kv_capacity;
        graph_ix_bucket_ = ix_bucket;
    }

    const int parity = pos & 1;
    auto& slot = topk_mode ? decode_sample_graph_exec_[parity] : decode_graph_exec_[parity];
    if (!slot[0]) {
        capture_decode_graphs(st, parity, ix_bucket, topk_mode);
    }

    // Update Engram rolling history & compute the 2 tiny 24-col lookups on CPU (<30 us!)
    std::vector<int32_t> one = {token_id};
    st.engram_tok_history.resize(pos + 1);
    int32_t c_tok = (token_id >= 0 && token_id < cfg_.vocab_size) ? engram_token_map_[token_id] : engram_compressed_pad_id_;
    if (token_id == cfg_.image_token_id) c_tok = -1;
    st.engram_tok_history[pos] = c_tok;

    const size_t eng_elems = static_cast<size_t>(cfg_.engram_n_hash_cols()) * cfg_.engram_head_dim;
    const size_t eng_bytes = eng_elems * sizeof(float);
    std::vector<std::vector<float>> eng_vals(engram_tables_.size());
    for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
        std::vector<int64_t> hashes;
        compute_engram_hashes(one, st, pos, static_cast<int>(ei), hashes);
        eng_vals[ei].resize(eng_elems);
        engram_tables_[ei].lookup_rows(hashes.data(), 1, eng_vals[ei].data());
    }

    float inv_temp = 1.0f / std::max(temperature, 1e-5f);
    float h_val[2] = {-1e38f, -1e38f};
    int32_t h_idx[2] = {0, 0};
    float shard_vals[2][64]{};
    int32_t shard_idx[2][64]{};
    float shard_max[2] = {-1e30f, -1e30f};
    float shard_sum[2] = {0.0f, 0.0f};

    auto step_r = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& sc = ranks_[r].scratch;
        hipStream_t s = ranks_[r].stream;
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_tokens, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, s));
        ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, s));
        for (size_t ei = 0; ei < eng_vals.size() && ei < 2; ++ei) {
            float* h_slot = sc.h_engram_pin + ei * static_cast<size_t>(sc.max_tokens) * eng_elems;
            std::memcpy(h_slot, eng_vals[ei].data(), eng_bytes);
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.d_engram_slots[ei], h_slot, eng_bytes, hipMemcpyHostToDevice, s));
        }
        if (topk_mode) {
            ROQ_HIP_CHECK(hipMemcpyAsync(sc.topk_sc.d_inv_temp, &inv_temp, sizeof(float), hipMemcpyHostToDevice, s));
        }
        ROQ_HIP_CHECK(hipGraphLaunch(slot[r], s));
        if (topk_mode) {
            ROQ_HIP_CHECK(hipMemcpyAsync(shard_vals[r], sc.topk_sc.d_out_vals, 64 * sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(shard_idx[r],  sc.topk_sc.d_out_idx,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&shard_max[r], sc.topk_sc.d_out_max,  sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&shard_sum[r], sc.topk_sc.d_out_sum,  sizeof(float), hipMemcpyDeviceToHost, s));
        } else {
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_val[r], sc.d_argmax_val, sizeof(float), hipMemcpyDeviceToHost, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(&h_idx[r], sc.d_argmax_idx, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(s));
    };

    if (tp_size_ == 2) rank_runner_.run_both(step_r);
    else               step_r(0);

    st.cur_pos += 1;

    if (topk_mode && rng) {
        int vstarts[2] = {ranks_[0].vocab_start, (tp_size_ == 2) ? ranks_[1].vocab_start : 0};
        TopKDist dist;
        build_topk_dist_from_shards(tp_size_, vstarts, shard_max, shard_sum, shard_vals, shard_idx,
                                    temperature, top_p, dist, 64);
        return sample_from_topk_dist(dist, *rng);
    }
    if (tp_size_ == 2 && h_val[1] > h_val[0]) return ranks_[1].vocab_start + h_idx[1];
    return ranks_[0].vocab_start + h_idx[0];
}

int32_t DeepSeekV4Engine::decode_step_greedy(int32_t token_id, ISequenceState& state) {
    auto& st = dynamic_cast<DeepSeekV4SequenceState&>(state);
    if (graph_enabled_ && !has_host_staged_layers_ && !is_reference_mode_ &&
        st.cur_pos >= 2 && std::getenv("ROQ_DSV4_PROFILE") == nullptr &&
        std::getenv("ROQ_DSV4_TRACE") == nullptr) {
        return decode_step_graphed(token_id, st, false, 0.0f, 1.0f, nullptr);
    }
    std::vector<int32_t> one = {token_id};
    int32_t next_tok = 0;
    forward_chunk(one, 0, 1, st, true, false, true, nullptr, &next_tok);
    return next_tok;
}

void DeepSeekV4Engine::decode_batch_greedy(const std::vector<int32_t>& tokens,
                                           std::vector<ISequenceState*>& states,
                                           std::vector<int32_t>& out_next_tokens) {
    out_next_tokens.resize(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        out_next_tokens[i] = decode_step_greedy(tokens[i], *states[i]);
    }
}

std::vector<int32_t> DeepSeekV4Engine::generate_with_state(
    const std::vector<int32_t>& prompt_ids, ISequenceState& state,
    int cached_prefix_len, int max_new_tokens,
    float temperature, float top_p,
    bool /*use_mtp*/, int /*mtp_steps*/,
    std::function<void(int32_t)> on_token, GenMetrics* out_metrics,
    std::vector<int32_t>* out_fed_tokens, int /*checkpoint_pos*/) {

    auto& st = dynamic_cast<DeepSeekV4SequenceState&>(state);
    if (cached_prefix_len == 0) st.reset_state();

    std::mt19937 rng(std::random_device{}());
    std::vector<int32_t> generated;
    if (prompt_ids.empty() || max_new_tokens <= 0) return generated;

    int prefill_start = std::min(cached_prefix_len, static_cast<int>(prompt_ids.size()) - 1);
    int prefill_len = static_cast<int>(prompt_ids.size()) - prefill_start;

    auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const bool greedy = (temperature <= 1e-5f);
    for (int off = prefill_start; off < static_cast<int>(prompt_ids.size()); off += max_prefill_chunk_) {
        int chunk = std::min(max_prefill_chunk_, static_cast<int>(prompt_ids.size()) - off);
        bool last = (off + chunk == static_cast<int>(prompt_ids.size()));

        float*   d_mm_emb[2] = {nullptr, nullptr};
        int32_t* d_mm_idx[2] = {nullptr, nullptr};
        if (mm_prompt_pos_ && mm_prompt_embeds_ && !mm_prompt_pos_->empty()) {
            const int H = cfg_.hidden_size;
            std::vector<int32_t> cidx;
            std::vector<float>   cemb;
            for (size_t vi = 0; vi < mm_prompt_pos_->size(); ++vi) {
                int gp = (*mm_prompt_pos_)[vi];
                if (gp >= off && gp < off + chunk) {
                    cidx.push_back(gp - off);
                    const float* src = mm_prompt_embeds_->data() + vi * static_cast<size_t>(H);
                    cemb.insert(cemb.end(), src, src + H);
                }
            }
            if (!cidx.empty()) {
                mm_vis_count_ = static_cast<int>(cidx.size());
                for (int r = 0; r < tp_size_; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipMalloc(&d_mm_emb[r], cemb.size() * sizeof(float)));
                    ROQ_HIP_CHECK(hipMalloc(&d_mm_idx[r], cidx.size() * sizeof(int32_t)));
                    ROQ_HIP_CHECK(hipMemcpyAsync(d_mm_emb[r], cemb.data(),
                                                 cemb.size() * sizeof(float), hipMemcpyHostToDevice, ranks_[r].stream));
                    ROQ_HIP_CHECK(hipMemcpyAsync(d_mm_idx[r], cidx.data(),
                                                 cidx.size() * sizeof(int32_t), hipMemcpyHostToDevice, ranks_[r].stream));
                    mm_vis_embeds_[r] = d_mm_emb[r];
                    mm_vis_tok_idx_[r] = d_mm_idx[r];
                }
            }
        }

        forward_chunk(prompt_ids, off, chunk, st, last, false, greedy && last,
                      nullptr, last ? &next_tok : nullptr,
                      !greedy && last, temperature, top_p, &rng);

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
    }
    auto t1 = std::chrono::steady_clock::now();

    if (out_fed_tokens) *out_fed_tokens = prompt_ids;

    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_tok);
        if (on_token) on_token(next_tok);
        if (next_tok == cfg_.eos_token_id) break;
        if (step + 1 >= max_new_tokens) break;
        if (out_fed_tokens) out_fed_tokens->push_back(next_tok);

        if (greedy) {
            next_tok = decode_step_greedy(next_tok, st);
        } else if (graph_enabled_ && !has_host_staged_layers_ && !is_reference_mode_ &&
                   st.cur_pos >= 2 && std::getenv("ROQ_DSV4_PROFILE") == nullptr &&
                   std::getenv("ROQ_DSV4_TRACE") == nullptr) {
            next_tok = decode_step_graphed(next_tok, st, true, temperature, top_p, &rng);
        } else {
            std::vector<int32_t> one = {next_tok};
            forward_chunk(one, 0, 1, st, true, false, false, nullptr, &next_tok,
                          true, temperature, top_p, &rng);
        }
    }
    auto td1 = std::chrono::steady_clock::now();

    if (out_metrics) {
        double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        out_metrics->prompt_tokens = static_cast<int>(prompt_ids.size());
        out_metrics->cached_tokens = prefill_start;
        out_metrics->prefill_tokens = prefill_len;
        out_metrics->generated_tokens = static_cast<int>(generated.size());
        out_metrics->prefill_ms = pre_ms;
        out_metrics->decode_ms = dec_ms;
        out_metrics->prefill_tok_s = (pre_ms > 0.0) ? (prefill_len * 1000.0 / pre_ms) : 0.0;
        out_metrics->decode_tok_s = (dec_ms > 0.0 && generated.size() > 1)
                                        ? ((generated.size() - 1) * 1000.0 / dec_ms) : 0.0;
        out_metrics->vram_used_gb = vram_used_gb();
    }
    return generated;
}

std::vector<int32_t> DeepSeekV4Engine::generate(
    const std::vector<int32_t>& prompt_ids, int max_new_tokens,
    float temperature, float top_p, bool use_mtp, int mtp_steps,
    std::function<void(int32_t)> on_token, GenMetrics* out_metrics) {
    auto st = create_sequence_state();
    return generate_with_state(prompt_ids, *st, 0, max_new_tokens,
                               temperature, top_p, use_mtp, mtp_steps,
                               std::move(on_token), out_metrics);
}

std::vector<int32_t> DeepSeekV4Engine::generate_multimodal(
    const std::vector<int32_t>& prompt_ids, const std::vector<RgbImage>& images,
    int max_new_tokens, float temperature, float top_p, bool use_mtp, int mtp_steps,
    std::function<void(int32_t)> on_token, GenMetrics* out_metrics) {
    if (images.empty() || !vision_.is_loaded()) {
        return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                        std::move(on_token), out_metrics);
    }

    auto t_enc0 = std::chrono::steady_clock::now();
    const int H = cfg_.hidden_size;
    const int32_t kImgTok = cfg_.image_token_id; // 129264 (<｜deepseek_image｜>)
    DeviceCodebooks empty_cb{};

    struct EncSpan { std::vector<float> embeds; int span_len = 0; };
    std::vector<EncSpan> enc(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        vision_.encode_image(images[i], empty_cb, enc[i].embeds, enc[i].span_len, ranks_[0].stream);
    }
    double encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();

    std::vector<int32_t> expanded;
    std::vector<float>   all_vis_embeds;
    std::vector<int32_t> all_vis_pos;

    auto emit_span = [&](const EncSpan& es) {
        for (int k = 0; k < es.span_len; ++k) {
            all_vis_pos.push_back(static_cast<int32_t>(expanded.size()));
            const float* src = es.embeds.data() + static_cast<size_t>(k) * H;
            all_vis_embeds.insert(all_vis_embeds.end(), src, src + H);
            expanded.push_back(kImgTok); // Keeps Engram hash blocked (-1) across the entire visual span!
        }
    };

    bool has_ph = std::find(prompt_ids.begin(), prompt_ids.end(), kImgTok) != prompt_ids.end();
    size_t img_c = 0;
    if (has_ph) {
        for (int32_t tid : prompt_ids) {
            if (tid == kImgTok && img_c < enc.size()) emit_span(enc[img_c++]);
            else expanded.push_back(tid);
        }
    } else {
        while (img_c < enc.size()) emit_span(enc[img_c++]);
        expanded.insert(expanded.end(), prompt_ids.begin(), prompt_ids.end());
    }

    struct MmGuard {
        DeepSeekV4Engine* self;
        ~MmGuard() {
            self->mm_prompt_embeds_ = nullptr;
            self->mm_prompt_pos_ = nullptr;
        }
    } guard{this};
    mm_prompt_embeds_ = &all_vis_embeds;
    mm_prompt_pos_ = &all_vis_pos;

    auto st = create_sequence_state();
    auto out = generate_with_state(expanded, *st, 0, max_new_tokens,
                                   temperature, top_p, use_mtp, mtp_steps,
                                   std::move(on_token), out_metrics);
    if (out_metrics) {
        out_metrics->prefill_ms += encode_ms;
        out_metrics->prefill_tok_s = (out_metrics->prefill_ms > 0.0)
            ? (out_metrics->prefill_tokens * 1000.0 / out_metrics->prefill_ms) : 0.0;
    }
    return out;
}

} // namespace roq
