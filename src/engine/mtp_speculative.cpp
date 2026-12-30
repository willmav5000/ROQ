// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/runtime.h"
#include "roq/hip_utils.h"
#include <algorithm>
#include <cstring>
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
        run_linear(r, lm_head_[r], w.d_mixed, w.d_logits, 1, false);
        launch_argmax_fp32(w.d_logits, local_vocab_[r], w.d_argmax_vals, w.d_argmax_idx,
                           w.d_out_val, w.d_out_idx, s);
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

} // namespace roq
