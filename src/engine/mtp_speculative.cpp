// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/runtime.h"
#include "roq/engine_common.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

namespace roq {

// ============================================================================
// Native Qwen4 Multi-Token Prediction (MTP) Exact 4-Branch Hyper-Connection Drafter
//
// Matches Qwen4-35B-A3B checkpoint tensors bit-for-bit:
//   1. emb_norm   = RMSNorm(embed(tok[t+1]), mtp.pre_fc_norm_embedding [2048])
//   2. h_norm     = GroupedRMSNorm(h[t], mtp.pre_fc_norm_hidden [4 x 2048])
//   3. mtp_hyper  = fc_hidden(h_norm [4*T, 2048]) + broadcast_hc(fc_embedding(emb_norm [T, 2048]))
//   4. mtp_hyper  = mtp.layers.0(mtp_hyper, mtp_kv @ pos)    [QSA + MoE + TP=2 P2P]
//   5. next_hid   = mtp_hyper  (saved for chained drafting k+1!)
//   6. logits     = lm_head(mtp.hyper_connection_mixer(mtp_hyper)) -> GPU Argmax!
// ============================================================================

void RoqEngine::mtp_prefill_chunk(const int32_t* next_tokens, int T, int start_mtp_pos, SequenceState& state) {
    if (T <= 0 || !has_mtp()) return;
    const int local_qh  = cfg_.num_attention_heads / tp_size_;
    const int local_kvh = cfg_.num_key_value_heads / tp_size_;
    const int local_inter = cfg_.moe_intermediate_size / tp_size_;
    const int slice_max = std::max(1, max_chunk_ / cfg_.hc_count);

    for (int off = 0; off < T; off += slice_max) {
        const int cur = std::min(slice_max, T - off);
        const int pos = start_mtp_pos + off;

        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpy(ws_[r].d_idx_nsel, next_tokens + off,
                                    static_cast<size_t>(cur) * sizeof(int32_t), hipMemcpyHostToDevice));
        }

        auto enqueue_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& w = ws_[r];
            auto& m = mtp_[r];
            hipStream_t s = stream_[r];

            // 1. Contiguous [cur, 2048] token embeddings -> w.d_ple_v
            launch_embed_lookup_repeat_hc(embed_tokens_[r].d_ptr, embed_tokens_[r].codec,
                                          embed_tokens_[r].hadamard_seed, w.d_idx_nsel, w.d_ple_v,
                                          cur, cfg_.hidden_size, 1, dev_cb_[r], s);
            launch_rmsnorm_fp32(w.d_ple_v, m.d_pre_norm_emb, w.d_ple_emb,
                                cur, cfg_.hidden_size, cfg_.hidden_size, cfg_.rms_norm_eps, s);

            // 2. 4-branch pre-mixer hidden states [cur, 8192] -> grouped RMSNorm -> w.d_hyper_norm
            const float* h_src = w.d_last_hidden + static_cast<size_t>(off) * cfg_.hc_hidden_size();
            launch_rmsnorm_fp32(h_src, m.d_pre_norm_hid, w.d_hyper_norm,
                                cur, cfg_.hc_hidden_size(), cfg_.hidden_size, cfg_.rms_norm_eps, s);

            // 3. Parallel dual-branch projections + broadcast addition
            run_linear(r, m.fc_emb, w.d_ple_emb, w.d_ple_v, cur, false);
            run_linear(r, m.fc_hid, w.d_hyper_norm, w.d_hyper, cur * cfg_.hc_count, false);
            launch_broadcast_add_hc(w.d_hyper, w.d_ple_v, cur, cfg_.hidden_size, cfg_.hc_count, s);

            // 4. MTP Layer 0 (QSA -> updates mtp_kv[pos .. pos+cur-1], skip MoE/lm_head? No: keep full layer for exact KV!)
            //    Note: QSA only depends on attn_hc(w.d_hyper); for prompt priming we ONLY need mtp_kv populated!
            const auto& lw = m.layer0;
            run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, cur);

            auto& kv = state.rank[r].mtp_kv;
            if (pos + cur <= kv.max_tokens) {
                bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16);
                if (qsa_rot) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, cur, cfg_.hidden_size,
                                              lw.qsa_q.hadamard_seed, false, s);
                }
                const float* qkv_in = qsa_rot ? w.d_rot : w.d_mixed;
                run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   cur, false, qsa_rot);
                launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, cur, local_qh, cfg_.head_dim, s);
                run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, cur, false, qsa_rot);
                run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, cur, false, qsa_rot);

                launch_qsa_rope_and_kv_append(
                    w.d_qsa_q, w.d_qsa_k, w.d_qsa_v, lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
                    pos, cur, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
                    cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s);
                kv.cur_tokens = pos + cur;
            }
        };

        enqueue_rank(0);
        if (tp_size_ == 2) enqueue_rank(1);
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        }
    }
    (void)local_inter;
}

int32_t RoqEngine::mtp_draft_next(int32_t prev_token, int mtp_pos, SequenceState& state) {
    if (can_use_persistent_mtp()) {
        ensure_persistent_mtp(state);
        Codec mc = mtp_[0].layer0.moe_experts_dn.codec;
        bool use_vq = (mc == Codec::EXPERT_MIXED || mc == Codec::ROQ_L2 || mc == Codec::ROQ_L3 || mc == Codec::ROQ_L4_VQ);
        if (tp_size_ == 2) {
            std::atomic<int> ready{0};
            dual_runner_.run_both([&](int r) {
                *ws_[r].h_decode_tok = prev_token;
                *ws_[r].h_decode_pos = mtp_pos;
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 2) { __builtin_ia32_pause(); }
                launch_persistent_mtp_draft(d_pers_mtp_[r], use_vq, pers_mtp_grid_, stream_[r]);
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_val, ws_[r].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_idx, ws_[r].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
                ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
            });
        } else {
            *ws_[0].h_decode_tok = prev_token;
            *ws_[0].h_decode_pos = mtp_pos;
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_tok, ws_[0].h_decode_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_pos, ws_[0].h_decode_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
            launch_persistent_mtp_draft(d_pers_mtp_[0], use_vq, pers_mtp_grid_, stream_[0]);
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_val, ws_[0].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[0]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_idx, ws_[0].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[0]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[0]));
        }
        for (int r = 0; r < tp_size_; ++r) state.rank[r].mtp_kv.cur_tokens = mtp_pos + 1;
        if (tp_size_ == 1) return *ws_[0].h_out_idx;
        return (*ws_[0].h_out_val >= *ws_[1].h_out_val)
                   ? (*ws_[0].h_out_idx)
                   : (vocab_offset_[1] + *ws_[1].h_out_idx);
    }

    const int local_qh  = cfg_.num_attention_heads / tp_size_;
    const int local_kvh = cfg_.num_key_value_heads / tp_size_;
    const int local_inter = cfg_.moe_intermediate_size / tp_size_;

    auto enqueue_mtp_rank = [&](int r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        auto& w = ws_[r];
        auto& m = mtp_[r];
        hipStream_t s = stream_[r];
        const int32_t* d_pos = w.d_decode_pos;

        // 1. Embedding [1, 2048] + 4-branch pre-mixer hidden [1, 8192]
        launch_embed_lookup_repeat_hc(embed_tokens_[r].d_ptr, embed_tokens_[r].codec,
                                      embed_tokens_[r].hadamard_seed, w.d_decode_tok, w.d_ple_v,
                                      1, cfg_.hidden_size, 1, dev_cb_[r], s);
        launch_rmsnorm_fp32(w.d_ple_v, m.d_pre_norm_emb, w.d_ple_emb,
                            1, cfg_.hidden_size, cfg_.hidden_size, cfg_.rms_norm_eps, s);
        launch_rmsnorm_fp32(w.d_last_hidden, m.d_pre_norm_hid, w.d_hyper_norm,
                            1, cfg_.hc_hidden_size(), cfg_.hidden_size, cfg_.rms_norm_eps, s);

        // 2. Dual-branch linear projections + broadcast addition -> w.d_hyper [1, 8192]
        run_linear(r, m.fc_emb, w.d_ple_emb, w.d_ple_v, 1, false);
        run_linear(r, m.fc_hid, w.d_hyper_norm, w.d_hyper, cfg_.hc_count, false);
        launch_broadcast_add_hc(w.d_hyper, w.d_ple_v, 1, cfg_.hidden_size, cfg_.hc_count, s);

        // 3. MTP Layer 0 (Fused QSA + Fused MoE + Fused P2P!)
        const auto& lw = m.layer0;
        run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, 1);

        auto& kv = state.rank[r].mtp_kv;
        bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16);
        if (qsa_rot) {
            launch_fwht128_rademacher(w.d_mixed, w.d_rot, 1, cfg_.hidden_size,
                                      lw.qsa_q.hadamard_seed, false, s);
        }
        const float* qkv_in = qsa_rot ? w.d_rot : w.d_mixed;
        if ((lw.qsa_q.codec == Codec::ROQ_L4_INT || lw.qsa_q.codec == Codec::ROQ_L4_NF4 || lw.qsa_q.codec == Codec::ROQ_FP8M) &&
            (lw.qsa_k.codec == Codec::ROQ_L4_INT || lw.qsa_k.codec == Codec::ROQ_L4_NF4 || lw.qsa_k.codec == Codec::ROQ_FP8M) &&
            (lw.qsa_v.codec == Codec::ROQ_L4_INT || lw.qsa_v.codec == Codec::ROQ_L4_NF4 || lw.qsa_v.codec == Codec::ROQ_FP8M)) {
            launch_qsa_qkv_deinterleave_fused(qkv_in,
                                              lw.qsa_q.d_ptr, lw.qsa_q.codec, local_qh, cfg_.head_dim,
                                              lw.qsa_k.d_ptr, lw.qsa_k.codec, lw.qsa_k.rows,
                                              lw.qsa_v.d_ptr, lw.qsa_v.codec, lw.qsa_v.rows,
                                              w.d_qsa_q, w.d_qsa_gate, w.d_qsa_k, w.d_qsa_v,
                                              1, cfg_.hidden_size, s, 0u,
                                              lw.qsa_q.is_soa && lw.qsa_k.is_soa && lw.qsa_v.is_soa);
        } else {
            run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   1, false, qsa_rot);
            launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, 1, local_qh, cfg_.head_dim, s);
            run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, 1, false, qsa_rot);
            run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, 1, false, qsa_rot);
        }

        launch_qsa_rope_and_kv_append(
            w.d_qsa_q, w.d_qsa_k, w.d_qsa_v, lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
            0, 1, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
            cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s, d_pos);

        launch_qsa_roqkv_attention(
            w.d_qsa_q, w.d_qsa_gate, kv, nullptr, nullptr, w.d_attn_out,
            0, 1, local_qh, local_kvh, cfg_.head_dim,
            cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(), dev_cb_[r], s, d_pos);

        run_linear(r, lw.qsa_o, w.d_attn_out, w.d_block_out, 1, false);
        if (tp_size_ == 2) {
            comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w,
                                          1, cfg_.hidden_size, cfg_.hc_count, s);
        } else {
            launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                 1, cfg_.hc_count, cfg_.hidden_size, s);
        }

        run_hc_block(r, lw.mlp_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, 1);
        bool need_moe_rot = (lw.moe_experts_gu.hadamard_seed != 0 && lw.moe_experts_gu.codec != Codec::BF16);
        launch_moe_topk_router(w.d_mixed, static_cast<const uint16_t*>(lw.moe_router.d_ptr),
                               w.d_topk_ids, w.d_topk_w, 1, cfg_.hidden_size,
                               cfg_.num_experts, cfg_.num_experts_per_tok, s,
                               static_cast<const uint16_t*>(lw.shared_e_gate.d_ptr), w.d_shared_gate,
                               need_moe_rot ? w.d_rot : nullptr,
                               need_moe_rot ? lw.moe_experts_gu.hadamard_seed : 0u);
        if (is_ft_codec(lw.moe_experts_gu.codec) && is_ft_codec(lw.moe_experts_dn.codec)) {
            launch_roq_ft_moe_forward(w.d_mixed, w.d_topk_ids, w.d_topk_w,
                                      lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                      lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                      lw.moe_experts_gu.hadamard_seed, lw.moe_experts_gu.out_fwht_seed,
                                      lw.moe_experts_dn.hadamard_seed, lw.moe_experts_dn.out_fwht_seed,
                                      w.d_moe_inter, w.d_block_out,
                                      1, cfg_.hidden_size, local_inter, cfg_.hidden_size,
                                      0, cfg_.num_experts, cfg_.num_experts_per_tok,
                                      FtMoeAct::SWIGLU, 0.0f, 0.0f, false, s);
            if (lw.shared_gate.d_ptr != nullptr && lw.shared_up.d_ptr != nullptr && lw.shared_down.d_ptr != nullptr) {
                const int sh_inter = lw.shared_gate.rows;
                if (is_ft_codec(lw.shared_gate.codec) && is_ft_codec(lw.shared_up.codec) &&
                    lw.shared_gate.hadamard_seed == lw.shared_up.hadamard_seed) {
                    const void* ws[2]    = {lw.shared_gate.d_ptr, lw.shared_up.d_ptr};
                    float* ys[2]         = {w.d_qkv, w.d_z};
                    const int ns[2]      = {sh_inter, sh_inter};
                    const Codec cs[2]    = {lw.shared_gate.codec, lw.shared_up.codec};
                    const uint32_t os[2] = {lw.shared_gate.out_fwht_seed, lw.shared_up.out_fwht_seed};
                    launch_roq_ft_linear_reuse(w.d_mixed, 1, cfg_.hidden_size, lw.shared_gate.hadamard_seed,
                                               2, ws, ys, ns, cs, os, s, 0);
                } else {
                    run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, 1, false);
                    run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   1, false);
                }
                launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, sh_inter, s);
                run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, 1, false);
                launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, 1, cfg_.hidden_size, s);
            }
        } else {
            const float* moe_x = need_moe_rot ? w.d_rot : w.d_mixed;
            const bool moe_is_soa = lw.moe_experts_gu.is_soa && lw.moe_experts_dn.is_soa &&
                                    (!lw.shared_gate.d_ptr || (lw.shared_gate.is_soa && lw.shared_up.is_soa && lw.shared_down.is_soa));
            launch_roq_moe_forward(moe_x, w.d_topk_ids, w.d_topk_w,
                                   lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                   lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                   lw.moe_experts_dn.hadamard_seed, w.d_block_out, w.d_moe_inter,
                                   1, cfg_.hidden_size, local_inter, cfg_.num_experts,
                                   cfg_.num_experts_per_tok, dev_cb_[r], s, false,
                                   w.d_mixed, lw.shared_gate.d_ptr, lw.shared_up.d_ptr,
                                   lw.shared_down.d_ptr, lw.shared_gate.codec,
                                   lw.shared_gate.hadamard_seed, lw.shared_down.hadamard_seed,
                                   w.d_shared_gate, moe_is_soa);
        }

        if (tp_size_ == 2) {
            comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w,
                                          1, cfg_.hidden_size, cfg_.hc_count, s);
        } else {
            launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                 1, cfg_.hc_count, cfg_.hidden_size, s);
        }

        // 4. Save updated 4-branch hyper state [1, 8192] for next chained draft step!
        ROQ_HIP_CHECK(hipMemcpyAsync(w.d_last_hidden, w.d_hyper,
                                     cfg_.hc_hidden_size() * sizeof(float), hipMemcpyDeviceToDevice, s));

        // 5. Final MTP HC mixer -> shared lm_head -> GPU Argmax (8 bytes D2H!)
        run_hc_block(r, m.final_mixer, w.d_hyper, w.d_mixed, nullptr, 1);
        if (!lm_head_[r].lora && is_ft_codec(lm_head_[r].codec)) {
            launch_roq_ft_lm_head_argmax(w.d_mixed, lm_head_[r].d_ptr, lm_head_[r].codec,
                                         lm_head_[r].hadamard_seed, lm_head_[r].out_fwht_seed,
                                         1, local_vocab_[r], cfg_.hidden_size,
                                         w.d_argmax_vals, w.d_argmax_idx,
                                         w.d_out_val, w.d_out_idx, s);
        } else {
            run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, 1, false);
            launch_argmax_fp32(w.d_logits, local_vocab_[r], w.d_argmax_vals, w.d_argmax_idx,
                               w.d_out_val, w.d_out_idx, s);
        }
    };

    // Capture HIP Graph once per SequenceState!
    if (mtp_graph_state_id_ != state.state_id || mtp_graph_[0] == nullptr) {
        for (int r = 0; r < tp_size_; ++r) {
            if (mtp_graph_[r]) {
                (void)hipSetDevice(r);
                (void)hipGraphExecDestroy(mtp_graph_[r]);
                mtp_graph_[r] = nullptr;
            }
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamBeginCapture(stream_[r], hipStreamCaptureModeRelaxed));
            enqueue_mtp_rank(r);
            hipGraph_t g = nullptr;
            ROQ_HIP_CHECK(hipStreamEndCapture(stream_[r], &g));
            ROQ_HIP_CHECK(hipGraphInstantiate(&mtp_graph_[r], g, nullptr, nullptr, 0));
            ROQ_HIP_CHECK(hipGraphDestroy(g));
        }
        mtp_graph_state_id_ = state.state_id;
    }

    int clamped_pos = std::min(mtp_pos, state.rank[0].mtp_kv.max_tokens - 1);
    if (tp_size_ == 2) {
        std::atomic<int> ready{0};
        dual_runner_.run_both([&](int r) {
            *ws_[r].h_decode_tok = prev_token;
            *ws_[r].h_decode_pos = clamped_pos;
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_tok, ws_[r].h_decode_tok,
                                         sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_decode_pos, ws_[r].h_decode_pos,
                                         sizeof(int32_t), hipMemcpyHostToDevice, stream_[r]));
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (ready.load(std::memory_order_acquire) < 2) {}
            ROQ_HIP_CHECK(hipGraphLaunch(mtp_graph_[r], stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_val, ws_[r].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].h_out_idx, ws_[r].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
            state.rank[r].mtp_kv.cur_tokens = clamped_pos + 1;
        });
    } else {
        *ws_[0].h_decode_tok = prev_token;
        *ws_[0].h_decode_pos = clamped_pos;
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_tok, ws_[0].h_decode_tok,
                                     sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].d_decode_pos, ws_[0].h_decode_pos,
                                     sizeof(int32_t), hipMemcpyHostToDevice, stream_[0]));
        ROQ_HIP_CHECK(hipGraphLaunch(mtp_graph_[0], stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_val, ws_[0].d_out_val, sizeof(float), hipMemcpyDeviceToHost, stream_[0]));
        ROQ_HIP_CHECK(hipMemcpyAsync(ws_[0].h_out_idx, ws_[0].d_out_idx, sizeof(int32_t), hipMemcpyDeviceToHost, stream_[0]));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[0]));
        state.rank[0].mtp_kv.cur_tokens = clamped_pos + 1;
    }

    if (tp_size_ == 1) return *ws_[0].h_out_idx;
    return (*ws_[0].h_out_val >= *ws_[1].h_out_val)
               ? (*ws_[0].h_out_idx)
               : (vocab_offset_[1] + *ws_[1].h_out_idx);
}

// ============================================================================
// Continuous-Batched Speculative Decoding (B = 1..8, Greedy & Stochastic!)
// ============================================================================

void RoqEngine::prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                                 ISequenceState& state_base,
                                 std::vector<float>& out_logits,
                                 int /*checkpoint_rel_pos*/) {
    auto& state = dynamic_cast<SequenceState&>(state_base);
    if (suffix_tokens.empty()) return;

    const int cached = state.cur_pos;
    if (has_mtp() && cached > 0 && state.mtp_synced && !state.mtp_last_hidden[0].empty()) {
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpy(ws_[r].d_last_hidden, state.mtp_last_hidden[r].data(),
                                    static_cast<size_t>(cfg_.hc_hidden_size()) * sizeof(float),
                                    hipMemcpyHostToDevice));
        }
        mtp_prefill_chunk(&suffix_tokens[0], 1, cached - 1, state);
    }

    forward(suffix_tokens, state, out_logits, false);
    if (is_cancelled() || out_logits.empty()) { out_logits.clear(); return; }
    if (!has_mtp()) return;

    state.ensure_mtp_snapshots(cfg_);
    const int S = static_cast<int>(suffix_tokens.size());
    const int last_chunk_len = (S % max_chunk_ == 0) ? max_chunk_ : (S % max_chunk_);
    const int last_chunk_start = state.cur_pos - last_chunk_len;
    if (last_chunk_len > 1) {
        mtp_prefill_chunk(suffix_tokens.data() + (S - last_chunk_len) + 1,
                          last_chunk_len - 1, last_chunk_start, state);
    }

    const size_t hc_bytes = static_cast<size_t>(cfg_.hc_hidden_size()) * sizeof(float);
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        const float* src = ws_[r].d_last_hidden + static_cast<size_t>(last_chunk_len - 1) * cfg_.hc_hidden_size();
        ROQ_HIP_CHECK(hipMemcpyAsync(state.rank[r].d_mtp_last_hidden, src, hc_bytes, hipMemcpyDeviceToDevice, stream_[r]));
        state.mtp_last_hidden[r].resize(cfg_.hc_hidden_size());
        ROQ_HIP_CHECK(hipMemcpyAsync(state.mtp_last_hidden[r].data(), src, hc_bytes, hipMemcpyDeviceToHost, stream_[r]));
        ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        state.rank[r].mtp_kv.cur_tokens = state.cur_pos - 1;
    }
    state.mtp_synced = true;
}

void RoqEngine::decode_batch_spec(const std::vector<SpecBatchSeqInput>& seqs,
                                  int mtp_steps,
                                  std::vector<SpecBatchSeqResult>& out_results) {
    const int B_in = static_cast<int>(seqs.size());
    out_results.assign(B_in, SpecBatchSeqResult{});
    if (B_in == 0) return;

    const int K = std::clamp(mtp_steps > 0 ? mtp_steps : 3, 1, 4); // draft tokens per step
    const int V = K + 1;                                           // verify rows per sequence (<= 5)
    const int HC = cfg_.hc_hidden_size();
    const int local_kh    = cfg_.linear_num_key_heads / tp_size_;
    const int local_vh    = cfg_.linear_num_value_heads / tp_size_;
    const int local_qh    = cfg_.num_attention_heads / tp_size_;
    const int local_kvh   = cfg_.num_key_value_heads / tp_size_;
    const int local_inter = cfg_.moe_intermediate_size / tp_size_;
    const int local_qkv   = 8192 / tp_size_;
    const int q_stride    = local_qh * cfg_.head_dim;
    const int kv_stride   = local_kvh * cfg_.head_dim;

    auto fallback_one = [&](int idx) {
        const auto& sq = seqs[idx];
        auto* st = dynamic_cast<SequenceState*>(sq.state);
        int32_t nt = 0;
        if (sq.temperature <= 1e-5f) {
            nt = decode_step_greedy_graphed(sq.last_tok, *st);
        } else {
            std::mt19937 rng(static_cast<uint32_t>(sq.rng_seed));
            nt = decode_step_sample(sq.last_tok, *st, sq.temperature, sq.top_p, rng);
        }
        st->mtp_synced = false;
        out_results[idx].tokens = {nt};
        out_results[idx].fed_tokens = {sq.last_tok};
        out_results[idx].drafted = 0;
        out_results[idx].accepted = 0;
    };

    if (!has_mtp()) {
        for (int i = 0; i < B_in; ++i) fallback_one(i);
        return;
    }

    // B == 1 Greedy Fast Path: uses existing HIP-Graphed / Persistent MTP verify!
    if (B_in == 1 && seqs[0].temperature <= 1e-5f) {
        const auto& sq = seqs[0];
        auto* st = dynamic_cast<SequenceState*>(sq.state);
        if (!st->mtp_synced || st->cur_pos + V + 16 > st->max_ctx) {
            fallback_one(0);
            return;
        }
        st->ensure_mtp_snapshots(cfg_);
        if (st->ensure_capacity(st->cur_pos + V + 16)) {
            pers_state_id_ = 0;
            pers_mtp_state_id_ = 0;
            destroy_decode_graphs();
        }
        const int saved_pos = st->cur_pos;
        const int32_t saved_ple_prev[2] = {st->ple_prev_tokens[0], st->ple_prev_tokens[1]};
        const int32_t eos_id = (sq.eos_id >= 0) ? sq.eos_id : cfg_.eos_token_id;
        const int max_emit = std::max(1, sq.max_emit);

        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_last_hidden, st->rank[r].d_mtp_last_hidden,
                                         static_cast<size_t>(HC) * sizeof(float), hipMemcpyDeviceToDevice, stream_[r]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        }

        std::vector<int32_t> batch_tokens(V);
        batch_tokens[0] = sq.last_tok;
        int32_t cur_d = sq.last_tok;
        for (int d = 0; d < K; ++d) {
            cur_d = mtp_draft_next(cur_d, saved_pos - 1 + d, *st);
            batch_tokens[d + 1] = cur_d;
        }

        int32_t target_toks[SequenceState::MAX_MTP_VERIFY]{};
        verify_chunk_argmax_graphed(batch_tokens.data(), V, *st, target_toks);

        int n_acc = 0;
        while (n_acc < K && target_toks[n_acc] == batch_tokens[n_acc + 1]) ++n_acc;
        const int32_t bonus_next = target_toks[n_acc];

        auto& res = out_results[0];
        res.drafted = K;
        res.accepted = n_acc;
        int commit_len = n_acc + 1;
        bool stopped = false;
        for (int k = 0; k < n_acc; ++k) {
            res.fed_tokens.push_back(batch_tokens[k]);
            int32_t dt = batch_tokens[k + 1];
            res.tokens.push_back(dt);
            if (dt == eos_id || dt == 248046 || static_cast<int>(res.tokens.size()) >= max_emit) {
                commit_len = k + 1;
                stopped = true;
                break;
            }
        }
        if (!stopped) {
            res.fed_tokens.push_back(batch_tokens[n_acc]);
            res.tokens.push_back(bonus_next);
        }

        const int restore_idx = commit_len - 1;
        if (commit_len < V) {
            st->restore_mtp_snapshot(cfg_, restore_idx, stream_[0], stream_[1]);
        }
        if (restore_idx == 0) {
            st->ple_prev_tokens[0] = saved_ple_prev[1];
            st->ple_prev_tokens[1] = batch_tokens[0];
        } else {
            st->ple_prev_tokens[0] = batch_tokens[restore_idx - 1];
            st->ple_prev_tokens[1] = batch_tokens[restore_idx];
        }
        if (restore_idx > 0) {
            mtp_prefill_chunk(batch_tokens.data() + 1, restore_idx, saved_pos, *st);
        }
        st->cur_pos = saved_pos + commit_len;
        const size_t hc_bytes = static_cast<size_t>(HC) * sizeof(float);
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            for (auto& kv : st->rank[r].qsa_kv) kv.cur_tokens = st->cur_pos;
            st->rank[r].mtp_kv.cur_tokens = st->cur_pos - 1;
            const float* src = ws_[r].d_last_hidden + static_cast<size_t>(restore_idx) * HC;
            ROQ_HIP_CHECK(hipMemcpyAsync(st->rank[r].d_mtp_last_hidden, src, hc_bytes, hipMemcpyDeviceToDevice, stream_[r]));
            st->mtp_last_hidden[r].resize(HC);
            ROQ_HIP_CHECK(hipMemcpyAsync(st->mtp_last_hidden[r].data(), src, hc_bytes, hipMemcpyDeviceToHost, stream_[r]));
            ROQ_HIP_CHECK(hipStreamSynchronize(stream_[r]));
        }
        st->mtp_synced = true;
        return;
    }

    // Partition ready sequences into slices of <= 8
    std::vector<int> ready_idxs;
    ready_idxs.reserve(B_in);
    for (int i = 0; i < B_in; ++i) {
        auto* st = dynamic_cast<SequenceState*>(seqs[i].state);
        if (!st->mtp_synced || st->cur_pos + V + 16 > st->max_ctx) {
            fallback_one(i);
        } else {
            st->ensure_mtp_snapshots(cfg_);
            if (st->ensure_capacity(st->cur_pos + V + 16)) {
                pers_state_id_ = 0;
                pers_mtp_state_id_ = 0;
                destroy_decode_graphs();
            }
            ready_idxs.push_back(i);
        }
    }
    if (ready_idxs.empty()) return;

    auto can_fuse_hc = [&](const HCWeightsGPU& hc) {
        return ((hc.down.codec == Codec::ROQ_L4_INT || hc.down.codec == Codec::ROQ_L4_NF4 || hc.down.codec == Codec::ROQ_FP8M) &&
                (hc.up.codec == Codec::ROQ_L4_INT || hc.up.codec == Codec::ROQ_L4_NF4 || hc.up.codec == Codec::ROQ_FP8M));
    };

    for (size_t off = 0; off < ready_idxs.size(); off += 8) {
        const int B = static_cast<int>(std::min<size_t>(8, ready_idxs.size() - off));
        const int T_ver = B * V;

        std::vector<SequenceState*> qst(B);
        std::vector<int> saved_pos(B);
        std::vector<int32_t> saved_ple0(B), saved_ple1(B);
        std::vector<int32_t> verify_ids(T_ver);
        std::vector<int32_t> prev_tok(B);
        bool any_stoch = false;

        for (int b = 0; b < B; ++b) {
            const auto& sq = seqs[ready_idxs[off + b]];
            qst[b] = dynamic_cast<SequenceState*>(sq.state);
            saved_pos[b] = qst[b]->cur_pos;
            saved_ple0[b] = qst[b]->ple_prev_tokens[0];
            saved_ple1[b] = qst[b]->ple_prev_tokens[1];
            prev_tok[b] = sq.last_tok;
            verify_ids[b * V] = sq.last_tok;
            if (sq.temperature > 1e-5f) any_stoch = true;
        }

        // ====================================================================
        // STAGE 1: Batched M=B MTP Drafting (K steps, 1 shared weight pass/step!)
        // ====================================================================
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            for (int b = 0; b < B; ++b) {
                ROQ_HIP_CHECK(hipMemcpyAsync(ws_[r].d_mtp_h_batch + static_cast<size_t>(b) * HC,
                                             qst[b]->rank[r].d_mtp_last_hidden,
                                             static_cast<size_t>(HC) * sizeof(float),
                                             hipMemcpyDeviceToDevice, stream_[r]));
            }
        }

        for (int d = 0; d < K; ++d) {
            auto run_mtp_step = [&](int r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                auto& w = ws_[r];
                auto& m = mtp_[r];
                hipStream_t s = stream_[r];

                std::memcpy(w.h_decode_tok, prev_tok.data(), static_cast<size_t>(B) * sizeof(int32_t));
                ROQ_HIP_CHECK(hipMemcpyAsync(w.d_decode_tok, w.h_decode_tok,
                                             static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, s));

                launch_embed_lookup_repeat_hc(embed_tokens_[r].d_ptr, embed_tokens_[r].codec,
                                              embed_tokens_[r].hadamard_seed, w.d_decode_tok, w.d_ple_v,
                                              B, cfg_.hidden_size, 1, dev_cb_[r], s);
                launch_rmsnorm_fp32(w.d_ple_v, m.d_pre_norm_emb, w.d_ple_emb,
                                    B, cfg_.hidden_size, cfg_.hidden_size, cfg_.rms_norm_eps, s);
                launch_rmsnorm_fp32(w.d_mtp_h_batch, m.d_pre_norm_hid, w.d_hyper_norm,
                                    B, HC, cfg_.hidden_size, cfg_.rms_norm_eps, s);

                run_linear(r, m.fc_emb, w.d_ple_emb, w.d_ple_v, B, false);
                run_linear(r, m.fc_hid, w.d_hyper_norm, w.d_hyper, B * cfg_.hc_count, false);
                launch_broadcast_add_hc(w.d_hyper, w.d_ple_v, B, cfg_.hidden_size, cfg_.hc_count, s);

                const auto& lw = m.layer0;
                run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, B);

                bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16);
                if (qsa_rot) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, B, cfg_.hidden_size, lw.qsa_q.hadamard_seed, false, s);
                }
                const float* qkv_in = qsa_rot ? w.d_rot : w.d_mixed;
                run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   B, false, qsa_rot);
                launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, B, local_qh, cfg_.head_dim, s);
                run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, B, false, qsa_rot);
                run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, B, false, qsa_rot);

                for (int b = 0; b < B; ++b) {
                    auto& kv = qst[b]->rank[r].mtp_kv;
                    const int pos = std::min(saved_pos[b] - 1 + d, kv.max_tokens - 1);
                    launch_qsa_rope_and_kv_append(
                        w.d_qsa_q + static_cast<size_t>(b) * q_stride,
                        w.d_qsa_k + static_cast<size_t>(b) * kv_stride,
                        w.d_qsa_v + static_cast<size_t>(b) * kv_stride,
                        lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
                        pos, 1, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
                        cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s);
                    launch_qsa_roqkv_attention(
                        w.d_qsa_q + static_cast<size_t>(b) * q_stride,
                        w.d_qsa_gate + static_cast<size_t>(b) * q_stride,
                        kv, nullptr, nullptr,
                        w.d_attn_out + static_cast<size_t>(b) * q_stride,
                        pos, 1, local_qh, local_kvh, cfg_.head_dim,
                        cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(), dev_cb_[r], s);
                    kv.cur_tokens = pos + 1;
                }

                run_linear(r, lw.qsa_o, w.d_attn_out, w.d_block_out, B, false);
                if (tp_size_ == 2) {
                    if (B <= 6) comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w, B, cfg_.hidden_size, cfg_.hc_count, s);
                    else { comm_.allreduce_sum(r, w.d_block_out, B * cfg_.hidden_size, s); launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper, B, cfg_.hc_count, cfg_.hidden_size, s); }
                } else {
                    launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper, B, cfg_.hc_count, cfg_.hidden_size, s);
                }

                run_hc_block(r, lw.mlp_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, B);
                bool need_moe_rot = (lw.moe_experts_gu.hadamard_seed != 0 && lw.moe_experts_gu.codec != Codec::BF16);
                launch_moe_topk_router(w.d_mixed, static_cast<const uint16_t*>(lw.moe_router.d_ptr),
                                       w.d_topk_ids, w.d_topk_w, B, cfg_.hidden_size,
                                       cfg_.num_experts, cfg_.num_experts_per_tok, s,
                                       static_cast<const uint16_t*>(lw.shared_e_gate.d_ptr), w.d_shared_gate,
                                       need_moe_rot ? w.d_rot : nullptr,
                                       need_moe_rot ? lw.moe_experts_gu.hadamard_seed : 0u);
                if (is_ft_codec(lw.moe_experts_gu.codec) && is_ft_codec(lw.moe_experts_dn.codec)) {
                    launch_roq_ft_moe_forward(w.d_mixed, w.d_topk_ids, w.d_topk_w,
                                              lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                              lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                              lw.moe_experts_gu.hadamard_seed, lw.moe_experts_gu.out_fwht_seed,
                                              lw.moe_experts_dn.hadamard_seed, lw.moe_experts_dn.out_fwht_seed,
                                              w.d_moe_inter, w.d_block_out,
                                              B, cfg_.hidden_size, local_inter, cfg_.hidden_size,
                                              0, cfg_.num_experts, cfg_.num_experts_per_tok,
                                              FtMoeAct::SWIGLU, 0.0f, 0.0f, false, s);
                    if (lw.shared_gate.d_ptr != nullptr && lw.shared_up.d_ptr != nullptr && lw.shared_down.d_ptr != nullptr) {
                        const int sh_inter = lw.shared_gate.rows;
                        if (is_ft_codec(lw.shared_gate.codec) && is_ft_codec(lw.shared_up.codec) &&
                            lw.shared_gate.hadamard_seed == lw.shared_up.hadamard_seed) {
                            const void* ws[2]    = {lw.shared_gate.d_ptr, lw.shared_up.d_ptr};
                            float* ys[2]         = {w.d_qkv, w.d_z};
                            const int ns[2]      = {sh_inter, sh_inter};
                            const Codec cs[2]    = {lw.shared_gate.codec, lw.shared_up.codec};
                            const uint32_t os[2] = {lw.shared_gate.out_fwht_seed, lw.shared_up.out_fwht_seed};
                            launch_roq_ft_linear_reuse(w.d_mixed, B, cfg_.hidden_size, lw.shared_gate.hadamard_seed,
                                                       2, ws, ys, ns, cs, os, s, 0);
                        } else {
                            run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, B, false);
                            run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   B, false);
                        }
                        launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, B * sh_inter, s);
                        run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, B, false);
                        launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, B, cfg_.hidden_size, s);
                    }
                } else {
                    const float* moe_x = need_moe_rot ? w.d_rot : w.d_mixed;
                    const bool moe_is_soa = lw.moe_experts_gu.is_soa && lw.moe_experts_dn.is_soa &&
                                            (!lw.shared_gate.d_ptr || (lw.shared_gate.is_soa && lw.shared_up.is_soa && lw.shared_down.is_soa));
                    launch_roq_moe_forward(moe_x, w.d_topk_ids, w.d_topk_w,
                                           lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                           lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                           lw.moe_experts_dn.hadamard_seed, w.d_block_out, w.d_moe_inter,
                                           B, cfg_.hidden_size, local_inter, cfg_.num_experts,
                                           cfg_.num_experts_per_tok, dev_cb_[r], s, false,
                                           w.d_mixed, lw.shared_gate.d_ptr, lw.shared_up.d_ptr,
                                           lw.shared_down.d_ptr, lw.shared_gate.codec,
                                           lw.shared_gate.hadamard_seed, lw.shared_down.hadamard_seed,
                                           w.d_shared_gate, moe_is_soa);
                }

                if (tp_size_ == 2) {
                    if (B <= 6) comm_.allreduce_sum_hc_inject(r, w.d_block_out, w.d_hyper, w.d_hc_inj_w, B, cfg_.hidden_size, cfg_.hc_count, s);
                    else { comm_.allreduce_sum(r, w.d_block_out, B * cfg_.hidden_size, s); launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper, B, cfg_.hc_count, cfg_.hidden_size, s); }
                } else {
                    launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper, B, cfg_.hc_count, cfg_.hidden_size, s);
                }

                // Chain hidden state to step d+1
                ROQ_HIP_CHECK(hipMemcpyAsync(w.d_mtp_h_batch, w.d_hyper,
                                             static_cast<size_t>(B) * HC * sizeof(float), hipMemcpyDeviceToDevice, s));

                run_hc_block(r, m.final_mixer, w.d_hyper, w.d_mixed, nullptr, B);
                if (!lm_head_[r].lora && is_ft_codec(lm_head_[r].codec)) {
                    launch_roq_ft_lm_head_argmax(w.d_mixed, lm_head_[r].d_ptr, lm_head_[r].codec,
                                                 lm_head_[r].hadamard_seed, lm_head_[r].out_fwht_seed,
                                                 B, local_vocab_[r], cfg_.hidden_size,
                                                 w.d_argmax_vals, w.d_argmax_idx,
                                                 w.d_out_val, w.d_out_idx, s);
                } else {
                    run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, B, false);
                    for (int b = 0; b < B; ++b) {
                        launch_argmax_fp32(w.d_logits + static_cast<size_t>(b) * local_vocab_[r], local_vocab_[r],
                                           w.d_argmax_vals, w.d_argmax_idx, w.d_out_val + b, w.d_out_idx + b, s);
                    }
                }
                ROQ_HIP_CHECK(hipMemcpyAsync(w.h_out_val, w.d_out_val, B * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(w.h_out_idx, w.d_out_idx, B * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipStreamSynchronize(s));
            };
            if (tp_size_ == 2) dual_runner_.run_both(run_mtp_step);
            else run_mtp_step(0);

            for (int b = 0; b < B; ++b) {
                int32_t dt = (tp_size_ == 1 || ws_[0].h_out_val[b] >= ws_[1].h_out_val[b])
                                 ? ws_[0].h_out_idx[b]
                                 : (vocab_offset_[1] + ws_[1].h_out_idx[b]);
                prev_tok[b] = dt;
                verify_ids[b * V + d + 1] = dt;
            }
        }

        // ====================================================================
        // STAGE 2: Batched T_ver = B * V Target Verify across all 40 Layers!
        // ====================================================================
        std::vector<int64_t> ngram_ids(static_cast<size_t>(T_ver) * 16);
        std::vector<float> h_inv_temp(T_ver, 1.0f);
        for (int b = 0; b < B; ++b) {
            const auto& sq = seqs[ready_idxs[off + b]];
            const float inv_t = (sq.temperature > 1e-5f) ? (1.0f / sq.temperature) : 1.0f;
            cfg_.compute_ple_ngram_ids(&verify_ids[b * V], V, qst[b]->ple_prev_tokens,
                                       ngram_ids.data() + static_cast<size_t>(b * V) * 16);
            for (int k = 0; k < V; ++k) h_inv_temp[b * V + k] = inv_t;
        }
        ple_table_.gather_to_staging(ngram_ids.data(), T_ver);
        const size_t ple_bytes = static_cast<size_t>(T_ver) * 16 * ple_table_.row_bytes;

        std::vector<float>   h_tk_vals[2];
        std::vector<int32_t> h_tk_idx[2];
        std::vector<float>   h_tk_max[2];
        std::vector<float>   h_tk_sum[2];
        if (any_stoch) {
            for (int r = 0; r < tp_size_; ++r) {
                h_tk_vals[r].resize(static_cast<size_t>(T_ver) * 64);
                h_tk_idx[r].resize(static_cast<size_t>(T_ver) * 64);
                h_tk_max[r].resize(T_ver);
                h_tk_sum[r].resize(T_ver);
            }
        }

        auto run_verify = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& w = ws_[r];
            hipStream_t s = stream_[r];

            std::memcpy(w.h_decode_tok, verify_ids.data(), static_cast<size_t>(T_ver) * sizeof(int32_t));
            ROQ_HIP_CHECK(hipMemcpyAsync(w.d_decode_tok, w.h_decode_tok,
                                         static_cast<size_t>(T_ver) * sizeof(int32_t), hipMemcpyHostToDevice, s));
            ROQ_HIP_CHECK(hipMemcpyAsync(ple_table_.d_staging[r], ple_table_.h_staging,
                                         ple_bytes, hipMemcpyHostToDevice, s));
            if (any_stoch) {
                ROQ_HIP_CHECK(hipMemcpyAsync(w.d_spec_inv_temp, h_inv_temp.data(),
                                             static_cast<size_t>(T_ver) * sizeof(float), hipMemcpyHostToDevice, s));
            }

            lookup_embed_tokens(r, w.d_decode_tok, T_ver, w.d_hyper, true);
            bool next_hc_prefused = false;
            int gdn_idx = 0, qsa_idx = 0;

            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& lw = layers_[r][l];
                if (lw.has_ple) {
                    next_hc_prefused = false;
                    launch_ple_dequant_rows(ple_table_.d_staging[r], w.d_ple_emb, T_ver, 16, 128,
                                            ple_table_.codec, ple_table_.hadamard_seed, dev_cb_[r], s);
                    bool ple_rot = (lw.ple_key_proj.hadamard_seed != 0 && lw.ple_key_proj.codec != Codec::BF16 &&
                                    !lw.ple_key_proj.lora && !lw.ple_val_proj.lora);
                    if (ple_rot) {
                        launch_fwht128_rademacher(w.d_ple_emb, w.d_rot, T_ver, cfg_.ple_embed_dim,
                                                  lw.ple_key_proj.hadamard_seed, false, s);
                    }
                    run_linear(r, lw.ple_key_proj, ple_rot ? w.d_rot : w.d_ple_emb, w.d_ple_k, T_ver, false, ple_rot);
                    run_linear(r, lw.ple_val_proj, ple_rot ? w.d_rot : w.d_ple_emb, w.d_ple_v, T_ver, false, ple_rot);
                    for (int b = 0; b < B; ++b) {
                        const size_t row0 = static_cast<size_t>(b) * V;
                        launch_ple_gate_and_dilated_conv(
                            w.d_hyper + row0 * HC, w.d_ple_k + row0 * HC, w.d_ple_v + row0 * cfg_.hidden_size,
                            lw.d_ple_norm_k, lw.d_ple_norm_q, lw.d_ple_norm_c, lw.d_ple_conv,
                            qst[b]->rank[r].d_ple_conv, w.d_hyper + row0 * HC,
                            w.d_ple_gv + row0 * HC, w.d_ple_gn + row0 * HC,
                            V, cfg_.hc_count, cfg_.hidden_size, cfg_.ple_conv_kernel_size, cfg_.ngram_size,
                            cfg_.rms_norm_eps, s, qst[b]->rank[r].d_ple_conv_snaps);
                    }
                }

                run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, T_ver, next_hc_prefused);
                next_hc_prefused = false;

                if (!lw.is_full_attn) {
                    if (is_ft_codec(lw.gdn_qkv.codec) && is_ft_codec(lw.gdn_z.codec) &&
                        lw.gdn_qkv.hadamard_seed == lw.gdn_z.hadamard_seed) {
                        const void* ws[2]    = {lw.gdn_qkv.d_ptr, lw.gdn_z.d_ptr};
                        float* ys[2]         = {w.d_qkv, w.d_z};
                        const int ns[2]      = {lw.gdn_qkv.rows, lw.gdn_z.rows};
                        const Codec cs[2]    = {lw.gdn_qkv.codec, lw.gdn_z.codec};
                        const uint32_t os[2] = {lw.gdn_qkv.out_fwht_seed, lw.gdn_z.out_fwht_seed};
                        launch_roq_ft_linear_reuse(w.d_mixed, T_ver, cfg_.hidden_size, lw.gdn_qkv.hadamard_seed,
                                                   2, ws, ys, ns, cs, os, s, 0);
                        if (lw.gdn_qkv.lora) launch_lora_add(w.d_mixed, *lw.gdn_qkv.lora, w.d_qkv, T_ver, lw.gdn_qkv.rows, 0, s);
                        if (lw.gdn_z.lora)   launch_lora_add(w.d_mixed, *lw.gdn_z.lora,   w.d_z,   T_ver, lw.gdn_z.rows,   0, s);
                        run_linear(r, lw.gdn_a, w.d_mixed, w.d_a, T_ver, false);
                        run_linear(r, lw.gdn_b, w.d_mixed, w.d_b, T_ver, false);
                    } else {
                        bool gdn_rot = (lw.gdn_qkv.hadamard_seed != 0 && lw.gdn_qkv.codec != Codec::BF16 &&
                                        !lw.gdn_qkv.lora && !lw.gdn_z.lora);
                        if (gdn_rot) launch_fwht128_rademacher(w.d_mixed, w.d_rot, T_ver, cfg_.hidden_size, lw.gdn_qkv.hadamard_seed, false, s);
                        run_linear(r, lw.gdn_qkv, gdn_rot ? w.d_rot : w.d_mixed, w.d_qkv, T_ver, false, gdn_rot);
                        run_linear(r, lw.gdn_z,   gdn_rot ? w.d_rot : w.d_mixed, w.d_z,   T_ver, false, gdn_rot);
                        run_linear(r, lw.gdn_a,   w.d_mixed, w.d_a, T_ver, false);
                        run_linear(r, lw.gdn_b,   w.d_mixed, w.d_b, T_ver, false);
                    }
                    uint32_t out_seed = (lw.gdn_out.codec != Codec::BF16 && !lw.gdn_out.lora) ? lw.gdn_out.hadamard_seed : 0u;
                    for (int b = 0; b < B; ++b) {
                        const size_t row0 = static_cast<size_t>(b) * V;
                        launch_gdn_conv1d_silu(
                            w.d_qkv + row0 * local_qkv, lw.d_gdn_conv,
                            qst[b]->rank[r].d_gdn_conv[gdn_idx],
                            w.d_qkv_conv + row0 * local_qkv,
                            V, local_qkv, cfg_.linear_conv_kernel_dim, s,
                            qst[b]->rank[r].d_gdn_conv_snaps[gdn_idx]);
                        launch_gdn_recurrence_step(
                            w.d_qkv_conv + row0 * local_qkv,
                            w.d_a + row0 * local_vh, w.d_b + row0 * local_vh,
                            lw.d_gdn_A_log, lw.d_gdn_dt_bias,
                            qst[b]->rank[r].d_gdn_ssm[gdn_idx],
                            w.d_attn_out + row0 * (local_vh * cfg_.linear_key_head_dim),
                            V, local_kh, local_vh, cfg_.linear_key_head_dim, s,
                            qst[b]->rank[r].d_gdn_ssm_snaps[gdn_idx],
                            w.d_z + row0 * (local_vh * cfg_.linear_key_head_dim),
                            lw.d_gdn_norm, cfg_.rms_norm_eps, out_seed);
                    }
                    run_linear(r, lw.gdn_out, w.d_attn_out, w.d_block_out, T_ver, false, (out_seed != 0));
                    ++gdn_idx;
                } else {
                    run_linear(r, lw.idx_qk, w.d_mixed, w.d_idx_qk, T_ver, false);
                    bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16 &&
                                    !lw.qsa_q.lora && !lw.qsa_k.lora && !lw.qsa_v.lora);
                    if (qsa_rot) launch_fwht128_rademacher(w.d_mixed, w.d_rot, T_ver, cfg_.hidden_size, lw.qsa_q.hadamard_seed, false, s);
                    const float* qkv_in = qsa_rot ? w.d_rot : w.d_mixed;
                    run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   T_ver, false, qsa_rot);
                    launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, T_ver, local_qh, cfg_.head_dim, s);
                    run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, T_ver, false, qsa_rot);
                    run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, T_ver, false, qsa_rot);
                    uint32_t o_seed = (lw.qsa_o.codec != Codec::BF16 && !lw.qsa_o.lora) ? lw.qsa_o.hadamard_seed : 0u;
                    for (int b = 0; b < B; ++b) {
                        auto& kv = qst[b]->rank[r].qsa_kv[qsa_idx];
                        const int pos = saved_pos[b];
                        const size_t row0 = static_cast<size_t>(b) * V;
                        launch_qsa_indexer_update_and_select(
                            w.d_idx_qk + row0 * 640, lw.d_idx_q_ln, lw.d_idx_k_ln, kv,
                            w.d_idx_sel + row0 * 512, w.d_idx_nsel + row0,
                            pos, V, cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(),
                            cfg_.rotary_dim(), cfg_.rope_theta, cfg_.rms_norm_eps, s, nullptr);
                        launch_qsa_rope_and_kv_append(
                            w.d_qsa_q + row0 * q_stride, w.d_qsa_k + row0 * kv_stride, w.d_qsa_v + row0 * kv_stride,
                            lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
                            pos, V, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
                            cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s, nullptr, nullptr, qst[b]->mrope_delta);
                        bool pass_sparse = (pos + V > cfg_.indexer_budget);
                        launch_qsa_roqkv_attention(
                            w.d_qsa_q + row0 * q_stride, w.d_qsa_gate + row0 * q_stride, kv,
                            pass_sparse ? (w.d_idx_sel + row0 * 512) : nullptr,
                            pass_sparse ? (w.d_idx_nsel + row0) : nullptr,
                            w.d_attn_out + row0 * q_stride,
                            pos, V, local_qh, local_kvh, cfg_.head_dim,
                            cfg_.indexer_compress_ratio, cfg_.indexer_block_topk(), dev_cb_[r], s, nullptr, o_seed);
                    }
                    run_linear(r, lw.qsa_o, w.d_attn_out, w.d_block_out, T_ver, false, (o_seed != 0));
                    ++qsa_idx;
                }

                bool fuse_mlp_hc = can_fuse_hc(lw.mlp_hc);
                if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, T_ver * cfg_.hidden_size, s);
                if (fuse_mlp_hc) {
                    launch_hc_inject_norm_fwht128(w.d_hyper, w.d_block_out, w.d_hc_inj_w,
                                                  lw.mlp_hc.d_hc_norm, w.d_hyper_norm, w.d_rot,
                                                  cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                                  lw.mlp_hc.down.hadamard_seed, s, T_ver);
                } else {
                    launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                         T_ver, cfg_.hc_count, cfg_.hidden_size, s);
                }
                run_hc_block(r, lw.mlp_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, T_ver, fuse_mlp_hc);

                bool need_moe_rot = (lw.moe_experts_gu.hadamard_seed != 0 && lw.moe_experts_gu.codec != Codec::BF16);
                launch_moe_topk_router(w.d_mixed, static_cast<const uint16_t*>(lw.moe_router.d_ptr),
                                       w.d_topk_ids, w.d_topk_w,
                                       T_ver, cfg_.hidden_size, cfg_.num_experts, cfg_.num_experts_per_tok, s,
                                       static_cast<const uint16_t*>(lw.shared_e_gate.d_ptr), w.d_shared_gate,
                                       need_moe_rot ? w.d_rot : nullptr,
                                       need_moe_rot ? lw.moe_experts_gu.hadamard_seed : 0u);
                if (is_ft_codec(lw.moe_experts_gu.codec) && is_ft_codec(lw.moe_experts_dn.codec)) {
                    launch_roq_ft_moe_forward(w.d_mixed, w.d_topk_ids, w.d_topk_w,
                                              lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                              lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                              lw.moe_experts_gu.hadamard_seed, lw.moe_experts_gu.out_fwht_seed,
                                              lw.moe_experts_dn.hadamard_seed, lw.moe_experts_dn.out_fwht_seed,
                                              w.d_moe_inter, w.d_block_out,
                                              T_ver, cfg_.hidden_size, local_inter, cfg_.hidden_size,
                                              0, cfg_.num_experts, cfg_.num_experts_per_tok,
                                              FtMoeAct::SWIGLU, 0.0f, 0.0f, false, s);
                    if (lw.moe_experts_dn.lora) {
                        launch_lora_moe_down_add(w.d_moe_inter, nullptr, w.d_topk_ids, w.d_topk_w,
                                                 *lw.moe_experts_dn.lora, w.d_block_out,
                                                 T_ver, cfg_.num_experts_per_tok, cfg_.num_experts_per_tok, s);
                    }
                    if (lw.shared_gate.d_ptr != nullptr && lw.shared_up.d_ptr != nullptr && lw.shared_down.d_ptr != nullptr) {
                        const int sh_inter = lw.shared_gate.rows;
                        run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, T_ver, false);
                        run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   T_ver, false);
                        launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, T_ver * sh_inter, s);
                        run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, T_ver, false);
                        launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, T_ver, cfg_.hidden_size, s);
                    }
                } else {
                    const float* moe_x = need_moe_rot ? w.d_rot : w.d_mixed;
                    const bool sh_has_lora = (lw.shared_gate.lora || lw.shared_up.lora || lw.shared_down.lora);
                    const bool moe_is_soa = lw.moe_experts_gu.is_soa && lw.moe_experts_dn.is_soa &&
                                            (!lw.shared_gate.d_ptr || sh_has_lora || (lw.shared_gate.is_soa && lw.shared_up.is_soa && lw.shared_down.is_soa));
                    launch_roq_moe_forward(moe_x, w.d_topk_ids, w.d_topk_w,
                                           lw.moe_experts_gu.d_ptr, lw.moe_experts_dn.d_ptr,
                                           lw.moe_experts_gu.codec, lw.moe_experts_dn.codec,
                                           lw.moe_experts_dn.hadamard_seed, w.d_block_out, w.d_moe_inter,
                                           T_ver, cfg_.hidden_size, local_inter, cfg_.num_experts,
                                           cfg_.num_experts_per_tok, dev_cb_[r], s, false,
                                           sh_has_lora ? nullptr : w.d_mixed,
                                           sh_has_lora ? nullptr : lw.shared_gate.d_ptr,
                                           sh_has_lora ? nullptr : lw.shared_up.d_ptr,
                                           sh_has_lora ? nullptr : lw.shared_down.d_ptr,
                                           lw.shared_gate.codec,
                                           lw.shared_gate.hadamard_seed, lw.shared_down.hadamard_seed,
                                           sh_has_lora ? nullptr : w.d_shared_gate, moe_is_soa, w.d_dedup,
                                           lw.moe_experts_dn.lora);
                    if (sh_has_lora && lw.shared_gate.d_ptr && lw.shared_up.d_ptr && lw.shared_down.d_ptr) {
                        const int sh_inter = lw.shared_gate.rows;
                        run_linear(r, lw.shared_gate, w.d_mixed, w.d_qkv, T_ver, false);
                        run_linear(r, lw.shared_up,   w.d_mixed, w.d_z,   T_ver, false);
                        launch_swiglu_mul(w.d_qkv, w.d_z, w.d_qkv, T_ver * sh_inter, s);
                        run_linear(r, lw.shared_down, w.d_qkv, w.d_attn_out, T_ver, false);
                        launch_sigmoid_gate_add(w.d_attn_out, w.d_shared_gate, w.d_block_out, T_ver, cfg_.hidden_size, s);
                    }
                }

                const HCWeightsGPU* next_hc = nullptr;
                if (l + 1 < cfg_.num_hidden_layers) {
                    if (!layers_[r][l + 1].has_ple && can_fuse_hc(layers_[r][l + 1].attn_hc)) next_hc = &layers_[r][l + 1].attn_hc;
                } else if (can_fuse_hc(final_mixer_[r])) {
                    next_hc = &final_mixer_[r];
                }
                next_hc_prefused = (next_hc != nullptr);
                if (tp_size_ == 2) comm_.allreduce_sum(r, w.d_block_out, T_ver * cfg_.hidden_size, s);
                if (next_hc != nullptr) {
                    launch_hc_inject_norm_fwht128(w.d_hyper, w.d_block_out, w.d_hc_inj_w,
                                                  next_hc->d_hc_norm, w.d_hyper_norm, w.d_rot,
                                                  cfg_.hc_count, cfg_.hidden_size, cfg_.rms_norm_eps,
                                                  next_hc->down.hadamard_seed, s, T_ver);
                } else {
                    launch_hc_inject_add(w.d_hyper, w.d_block_out, w.d_hc_inj_w, w.d_hyper,
                                         T_ver, cfg_.hc_count, cfg_.hidden_size, s);
                    next_hc_prefused = false;
                }
            }

            // Capture all T_ver pre-mixer hidden states for MTP commit & KV refresh
            ROQ_HIP_CHECK(hipMemcpyAsync(w.d_last_hidden, w.d_hyper,
                                         static_cast<size_t>(T_ver) * HC * sizeof(float), hipMemcpyDeviceToDevice, s));

            run_hc_block(r, final_mixer_[r], w.d_hyper, w.d_mixed, nullptr, T_ver, next_hc_prefused);

            if (!any_stoch) {
                run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, T_ver, false);
                for (int row = 0; row < T_ver; ++row) {
                    launch_argmax_fp32(w.d_logits + static_cast<size_t>(row) * local_vocab_[r], local_vocab_[r],
                                       w.d_argmax_vals, w.d_argmax_idx, w.d_out_val + row, w.d_out_idx + row, s);
                }
                ROQ_HIP_CHECK(hipMemcpyAsync(w.h_out_val, w.d_out_val, T_ver * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(w.h_out_idx, w.d_out_idx, T_ver * sizeof(int32_t), hipMemcpyDeviceToHost, s));
            } else {
                run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, T_ver, false);
                launch_roq_logits_topk_sumexp(w.d_logits, T_ver, local_vocab_[r],
                                              1.0f, w.d_spec_inv_temp,
                                              w.d_argmax_vals, w.d_argmax_idx,
                                              w.d_spec_blk_max, w.d_spec_blk_sum,
                                              w.d_spec_out_vals, w.d_spec_out_idx,
                                              w.d_spec_out_max, w.d_spec_out_sum, s,
                                              /*per_row_inv_temp=*/true);
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_vals[r].data(), w.d_spec_out_vals,
                                             static_cast<size_t>(T_ver) * 64 * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_idx[r].data(), w.d_spec_out_idx,
                                             static_cast<size_t>(T_ver) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_max[r].data(), w.d_spec_out_max, T_ver * sizeof(float), hipMemcpyDeviceToHost, s));
                ROQ_HIP_CHECK(hipMemcpyAsync(h_tk_sum[r].data(), w.d_spec_out_sum, T_ver * sizeof(float), hipMemcpyDeviceToHost, s));
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        };
        if (tp_size_ == 2) dual_runner_.run_both(run_verify);
        else run_verify(0);

        // ====================================================================
        // STAGE 3: Exact Verification + O(1) Snapshot Rollback + MTP KV Refresh
        // ====================================================================
        std::vector<int> restore_idx_per_b(B, 0);
        std::vector<int> commit_len_per_b(B, 1);

        for (int b = 0; b < B; ++b) {
            const int orig_i = ready_idxs[off + b];
            const auto& sq = seqs[orig_i];
            auto& res = out_results[orig_i];
            const int32_t eos_id = (sq.eos_id >= 0) ? sq.eos_id : cfg_.eos_token_id;
            const int max_emit = std::max(1, sq.max_emit);

            int n_acc = 0;
            int32_t bonus_next = 0;
            if (sq.temperature <= 1e-5f) {
                int32_t pred[6]{};
                for (int k = 0; k < V; ++k) {
                    const int row = b * V + k;
                    if (!any_stoch) {
                        pred[k] = (tp_size_ == 1 || ws_[0].h_out_val[row] >= ws_[1].h_out_val[row])
                                      ? ws_[0].h_out_idx[row]
                                      : (vocab_offset_[1] + ws_[1].h_out_idx[row]);
                    } else {
                        pred[k] = (tp_size_ == 1 || h_tk_vals[0][row * 64] >= h_tk_vals[1][row * 64])
                                      ? h_tk_idx[0][row * 64]
                                      : (vocab_offset_[1] + h_tk_idx[1][row * 64]);
                    }
                }
                while (n_acc < K && pred[n_acc] == verify_ids[b * V + n_acc + 1]) ++n_acc;
                bonus_next = pred[n_acc];
            } else {
                std::mt19937 rng(static_cast<uint32_t>(sq.rng_seed));
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                for (int k = 0; k <= K; ++k) {
                    const int row = b * V + k;
                    float smax[2] = {h_tk_max[0][row], tp_size_ == 2 ? h_tk_max[1][row] : 0.0f};
                    float ssum[2] = {h_tk_sum[0][row], tp_size_ == 2 ? h_tk_sum[1][row] : 0.0f};
                    float svals[2][64]{};
                    int32_t sidx[2][64]{};
                    for (int r = 0; r < tp_size_; ++r) {
                        std::memcpy(svals[r], h_tk_vals[r].data() + row * 64, 64 * sizeof(float));
                        std::memcpy(sidx[r],  h_tk_idx[r].data()  + row * 64, 64 * sizeof(int32_t));
                    }
                    TopKDist dist;
                    build_topk_dist_from_shards(tp_size_, vocab_offset_, smax, ssum, svals, sidx,
                                                sq.temperature, sq.top_p, dist, 64);
                    if (k == K) {
                        bonus_next = sample_from_topk_dist(dist, rng);
                        break;
                    }
                    const int32_t dtok = verify_ids[b * V + k + 1];
                    const float p_d = topk_dist_prob(dist, dtok);
                    if (u01(rng) < p_d) {
                        ++n_acc;
                    } else {
                        TopKDist q_dirac;
                        q_dirac.count = 1;
                        q_dirac.ids[0] = dtok;
                        q_dirac.probs[0] = 1.0f;
                        bonus_next = sample_residual_topk_dist(dist, q_dirac, rng);
                        break;
                    }
                }
            }

            int commit_len = n_acc + 1;
            bool stopped = false;
            for (int k = 0; k < n_acc; ++k) {
                res.fed_tokens.push_back(verify_ids[b * V + k]);
                const int32_t dt = verify_ids[b * V + k + 1];
                res.tokens.push_back(dt);
                if (dt == eos_id || dt == 248046 || static_cast<int>(res.tokens.size()) >= max_emit) {
                    commit_len = k + 1;
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                res.fed_tokens.push_back(verify_ids[b * V + n_acc]);
                res.tokens.push_back(bonus_next);
            }
            res.drafted = K;
            res.accepted = n_acc;

            const int restore_idx = commit_len - 1;
            commit_len_per_b[b] = commit_len;
            restore_idx_per_b[b] = restore_idx;

            if (restore_idx == 0) {
                qst[b]->ple_prev_tokens[0] = saved_ple1[b];
                qst[b]->ple_prev_tokens[1] = verify_ids[b * V];
            } else {
                qst[b]->ple_prev_tokens[0] = verify_ids[b * V + restore_idx - 1];
                qst[b]->ple_prev_tokens[1] = verify_ids[b * V + restore_idx];
            }
            qst[b]->cur_pos = saved_pos[b] + commit_len;
        }

        // Batched rollback + MTP KV refresh (ONLY fc_emb/fc_hid/attn_hc/qsa_qkv — zero MoE/LM-head!)
        std::vector<int32_t> sync_toks;
        std::vector<int>     sync_b;
        std::vector<int>     sync_pos;
        std::vector<int>     sync_src_row;
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < restore_idx_per_b[b]; ++j) {
                sync_toks.push_back(verify_ids[b * V + j + 1]);
                sync_b.push_back(b);
                sync_pos.push_back(saved_pos[b] + j);
                sync_src_row.push_back(b * V + j);
            }
        }
        const int S_sync = static_cast<int>(sync_toks.size());

        auto commit_rank = [&](int r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            auto& w = ws_[r];
            auto& m = mtp_[r];
            hipStream_t s = stream_[r];

            // 1. O(1) GPU snapshot rollback + save next d_mtp_last_hidden
            for (int b = 0; b < B; ++b) {
                if (commit_len_per_b[b] < V) {
                    qst[b]->restore_mtp_snapshot_rank_async(r, cfg_, restore_idx_per_b[b], s);
                }
                const float* h_src = w.d_last_hidden + static_cast<size_t>(b * V + restore_idx_per_b[b]) * HC;
                ROQ_HIP_CHECK(hipMemcpyAsync(qst[b]->rank[r].d_mtp_last_hidden, h_src,
                                             static_cast<size_t>(HC) * sizeof(float), hipMemcpyDeviceToDevice, s));
                qst[b]->mtp_last_hidden[r].resize(HC);
                ROQ_HIP_CHECK(hipMemcpyAsync(qst[b]->mtp_last_hidden[r].data(), h_src,
                                             static_cast<size_t>(HC) * sizeof(float), hipMemcpyDeviceToHost, s));
                for (auto& kv : qst[b]->rank[r].qsa_kv) kv.cur_tokens = qst[b]->cur_pos;
                qst[b]->rank[r].mtp_kv.cur_tokens = qst[b]->cur_pos - 1;
            }

            // 2. Lightweight batched MTP KV sync (ONLY if at least 1 draft accepted!)
            if (S_sync > 0) {
                std::memcpy(w.h_decode_tok, sync_toks.data(), static_cast<size_t>(S_sync) * sizeof(int32_t));
                ROQ_HIP_CHECK(hipMemcpyAsync(w.d_decode_tok, w.h_decode_tok,
                                             static_cast<size_t>(S_sync) * sizeof(int32_t), hipMemcpyHostToDevice, s));
                for (int i = 0; i < S_sync; ++i) {
                    ROQ_HIP_CHECK(hipMemcpyAsync(w.d_hyper + static_cast<size_t>(i) * HC,
                                                 w.d_last_hidden + static_cast<size_t>(sync_src_row[i]) * HC,
                                                 static_cast<size_t>(HC) * sizeof(float), hipMemcpyDeviceToDevice, s));
                }
                launch_embed_lookup_repeat_hc(embed_tokens_[r].d_ptr, embed_tokens_[r].codec,
                                              embed_tokens_[r].hadamard_seed, w.d_decode_tok, w.d_ple_v,
                                              S_sync, cfg_.hidden_size, 1, dev_cb_[r], s);
                launch_rmsnorm_fp32(w.d_ple_v, m.d_pre_norm_emb, w.d_ple_emb,
                                    S_sync, cfg_.hidden_size, cfg_.hidden_size, cfg_.rms_norm_eps, s);
                launch_rmsnorm_fp32(w.d_hyper, m.d_pre_norm_hid, w.d_hyper_norm,
                                    S_sync, HC, cfg_.hidden_size, cfg_.rms_norm_eps, s);
                run_linear(r, m.fc_emb, w.d_ple_emb, w.d_ple_v, S_sync, false);
                run_linear(r, m.fc_hid, w.d_hyper_norm, w.d_hyper, S_sync * cfg_.hc_count, false);
                launch_broadcast_add_hc(w.d_hyper, w.d_ple_v, S_sync, cfg_.hidden_size, cfg_.hc_count, s);

                const auto& lw = m.layer0;
                run_hc_block(r, lw.attn_hc, w.d_hyper, w.d_mixed, w.d_hc_inj_w, S_sync);
                bool qsa_rot = (lw.qsa_q.hadamard_seed != 0 && lw.qsa_q.codec != Codec::BF16);
                if (qsa_rot) {
                    launch_fwht128_rademacher(w.d_mixed, w.d_rot, S_sync, cfg_.hidden_size, lw.qsa_q.hadamard_seed, false, s);
                }
                const float* qkv_in = qsa_rot ? w.d_rot : w.d_mixed;
                run_linear(r, lw.qsa_q, qkv_in, w.d_qkv,   S_sync, false, qsa_rot);
                launch_q_gate_deinterleave(w.d_qkv, w.d_qsa_q, w.d_qsa_gate, S_sync, local_qh, cfg_.head_dim, s);
                run_linear(r, lw.qsa_k, qkv_in, w.d_qsa_k, S_sync, false, qsa_rot);
                run_linear(r, lw.qsa_v, qkv_in, w.d_qsa_v, S_sync, false, qsa_rot);

                for (int i = 0; i < S_sync; ++i) {
                    auto& kv = qst[sync_b[i]]->rank[r].mtp_kv;
                    if (sync_pos[i] < kv.max_tokens) {
                        launch_qsa_rope_and_kv_append(
                            w.d_qsa_q + static_cast<size_t>(i) * q_stride,
                            w.d_qsa_k + static_cast<size_t>(i) * kv_stride,
                            w.d_qsa_v + static_cast<size_t>(i) * kv_stride,
                            lw.d_qsa_q_norm, lw.d_qsa_k_norm, kv,
                            sync_pos[i], 1, local_qh, local_kvh, cfg_.head_dim, cfg_.rotary_dim(),
                            cfg_.rope_theta, cfg_.rms_norm_eps, dev_cb_[r], s);
                    }
                }
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(s));
        };
        if (tp_size_ == 2) dual_runner_.run_both(commit_rank);
        else commit_rank(0);
    }
}

} // namespace roq
