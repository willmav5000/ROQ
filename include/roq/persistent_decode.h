// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace roq {

// ============================================================================
// Phase 3 Step 3: gfx1201 Persistent Cooperative Decode Mega-Kernel Descriptor
//
// Executes ALL 40 layers + PLE + GDN + QSA (with Split-K) + MoE + Push-P2P +
// Final Mixer + Fused lm_head + Argmax inside ONE SINGLE KERNEL LAUNCH per GPU!
// Eliminates all 570 AQL dispatch gaps (~2.5-3.5 ms/tok) and keeps all
// intermediate states & LUTs hot in LDS + L2 + 64 MB Infinity Cache!
// ============================================================================

struct PersistentHCDesc {
    const float*    d_hc_norm = nullptr;
    const void*     down_ptr  = nullptr;
    Codec           down_codec = Codec::ROQ_L4_NF4;
    uint32_t        down_seed = 0;
    int             down_rows = 256;
    const void*     up_ptr    = nullptr;
    Codec           up_codec  = Codec::ROQ_L4_NF4;
    uint32_t        up_seed   = 0;
    bool            up_interleaved = true;
    const uint16_t* inject_bf16 = nullptr; // nullptr for final mixer
};

struct PersistentLayerDesc {
    bool is_full_attn = false;
    bool has_ple      = false;

    PersistentHCDesc attn_hc;
    PersistentHCDesc mlp_hc;

    // GDN weights & recurrent state pointers (30 layers)
    const void*     gdn_qkv_ptr   = nullptr;
    Codec           gdn_qkv_codec = Codec::ROQ_L4_NF4;
    uint32_t        gdn_qkv_seed  = 0;
    int             gdn_qkv_rows  = 0;
    const void*     gdn_z_ptr     = nullptr;
    Codec           gdn_z_codec   = Codec::ROQ_L4_NF4;
    int             gdn_z_rows    = 0;
    const uint16_t* gdn_a_bf16    = nullptr;
    int             gdn_a_rows    = 0;
    const uint16_t* gdn_b_bf16    = nullptr;
    int             gdn_b_rows    = 0;
    const void*     gdn_out_ptr   = nullptr;
    Codec           gdn_out_codec = Codec::ROQ_L4_NF4;
    uint32_t        gdn_out_seed  = 0;
    int             gdn_out_cols  = 0;
    const float*    d_gdn_conv    = nullptr;
    const float*    d_gdn_A_log   = nullptr;
    const float*    d_gdn_dt_bias = nullptr;
    const float*    d_gdn_norm    = nullptr;
    float*          d_gdn_conv_state = nullptr;
    float*          d_gdn_ssm_state  = nullptr;
    float*          d_gdn_conv_snaps = nullptr; // [MAX_MTP_VERIFY, 8192/tp, 3]
    float*          d_gdn_ssm_snaps  = nullptr; // [MAX_MTP_VERIFY, local_vh, 128, 128]

    // QSA weights & KV cache pointers (10 layers)
    const void*     idx_qk_ptr    = nullptr;
    Codec           idx_qk_codec  = Codec::ROQ_L4_NF4;
    uint32_t        idx_qk_seed   = 0;
    const float*    d_idx_q_ln    = nullptr;
    const float*    d_idx_k_ln    = nullptr;
    const void*     qsa_q_ptr     = nullptr;
    Codec           qsa_q_codec   = Codec::ROQ_L4_NF4;
    uint32_t        qsa_q_seed    = 0;
    const void*     qsa_k_ptr     = nullptr;
    Codec           qsa_k_codec   = Codec::ROQ_L4_NF4;
    int             qsa_k_rows    = 0;
    const void*     qsa_v_ptr     = nullptr;
    Codec           qsa_v_codec   = Codec::ROQ_L4_NF4;
    int             qsa_v_rows    = 0;
    const void*     qsa_o_ptr     = nullptr;
    Codec           qsa_o_codec   = Codec::ROQ_L4_NF4;
    uint32_t        qsa_o_seed    = 0;
    int             qsa_o_cols    = 0;
    const float*    d_qsa_q_norm  = nullptr;
    const float*    d_qsa_k_norm  = nullptr;

    // QSA KV state pointers
    uint8_t*        kv_k_data     = nullptr;
    uint8_t*        kv_v_data     = nullptr;
    uint8_t*        kv_k_qjl      = nullptr;
    size_t          kv_k_stride   = 0;
    size_t          kv_v_stride   = 0;
    uint32_t        kv_seed       = 0;
    uint8_t*        idx_blk_fp8   = nullptr;
    __half*         idx_blk_scale = nullptr;
    float*          idx_tail_k    = nullptr;

    // MoE weights
    const uint16_t* moe_router_bf16   = nullptr;
    const uint16_t* shared_egate_bf16 = nullptr;
    const void*     moe_gu_ptr        = nullptr;
    Codec           moe_gu_codec      = Codec::EXPERT_MIXED;
    uint32_t        moe_gu_seed       = 0;
    const void*     moe_dn_ptr        = nullptr;
    Codec           moe_dn_codec      = Codec::EXPERT_MIXED;
    uint32_t        moe_dn_seed       = 0;
    const void*     shared_gate_ptr   = nullptr;
    const void*     shared_up_ptr     = nullptr;
    const void*     shared_down_ptr   = nullptr;
    Codec           shared_codec      = Codec::ROQ_L4_NF4;
    uint32_t        shared_gu_seed    = 0;
    uint32_t        shared_dn_seed    = 0;

    // PLE projection weights (Layer 1 only)
    const void*     ple_key_ptr   = nullptr;
    Codec           ple_key_codec = Codec::ROQ_L4_NF4;
    uint32_t        ple_key_seed  = 0;
    const void*     ple_val_ptr   = nullptr;
    Codec           ple_val_codec = Codec::ROQ_L4_NF4;
    uint32_t        ple_val_seed  = 0;
    const float*    d_ple_norm_k  = nullptr;
    const float*    d_ple_norm_q  = nullptr;
    const float*    d_ple_norm_c  = nullptr;
    const float*    d_ple_conv_w  = nullptr;
    float*          d_ple_conv_st = nullptr;
    float*          d_ple_conv_snaps = nullptr; // [MAX_MTP_VERIFY, 8192, 9]
};

struct PersistentDecodeArgs {
    // Model hyperparams
    int      num_layers    = 40;
    int      hidden_size   = 2048;
    int      hc_count      = 4;
    int      local_kh      = 8;
    int      local_vh      = 16;
    int      local_qh      = 8;
    int      local_kvh     = 1;
    int      head_dim      = 256;
    int      rotary_dim    = 64;
    int      local_inter   = 256;
    int      num_experts   = 256;
    int      top_k         = 8;
    int      local_vocab   = 124160;
    int      full_vocab    = 248320;
    int      idx_compress  = 4;
    int      idx_topk      = 512;
    int      idx_budget    = 2048;
    int      tp_size       = 2;
    int      mrope_delta   = 0;
    float    rms_eps       = 1e-6f;
    double   rope_theta    = 10000000.0;
    KVCodec  kv_codec      = KVCodec::ROQ_KV3;
    bool     save_last_hidden = false;

    // Embedding, PLE table staging, Final Mixer, LM Head
    const uint8_t* embed_ptr   = nullptr;
    Codec          embed_codec = Codec::ROQ_L4_NF4;
    uint32_t       embed_seed  = 0;

    const uint8_t* ple_staging = nullptr;
    Codec          ple_codec   = Codec::ROQ_NG2;
    uint32_t       ple_seed    = 0;

    PersistentHCDesc final_mixer;

    const void*    lm_head_ptr   = nullptr;
    Codec          lm_head_codec = Codec::ROQ_L4_NF4;
    uint32_t       lm_head_seed  = 0;

    // Device codebooks
    const __half*  cb_4d     = nullptr;
    const __half*  cb_4d_pos = nullptr;
    const __half*  cb_2d     = nullptr;

    // Layers array (device pointer to [num_layers] PersistentLayerDesc)
    const PersistentLayerDesc* layers = nullptr;

    // Workspace scratch buffers
    const int32_t* d_tok_id     = nullptr;
    const int32_t* d_pos        = nullptr;
    float*         d_hyper      = nullptr;
    float*         d_hyper_norm = nullptr;
    float*         d_hc_down    = nullptr;
    float*         d_hc_inj_w   = nullptr;
    float*         d_mixed      = nullptr;
    float*         d_rot        = nullptr;
    float*         d_qkv        = nullptr; // also reused for Split-K QSA partial buffers!
    float*         d_qkv_conv   = nullptr;
    float*         d_z          = nullptr;
    float*         d_a          = nullptr;
    float*         d_b          = nullptr;
    float*         d_attn_out   = nullptr;
    float*         d_block_out  = nullptr;
    float*         d_qsa_q      = nullptr;
    float*         d_qsa_gate   = nullptr;
    float*         d_qsa_k      = nullptr;
    float*         d_qsa_v      = nullptr;
    float*         d_idx_qk     = nullptr;
    int32_t*       d_idx_sel    = nullptr;
    int32_t*       d_idx_nsel   = nullptr;
    float*         d_rlogits    = nullptr; // [256] router logits
    int32_t*       d_topk_ids   = nullptr;
    float*         d_topk_w     = nullptr;
    float*         d_moe_inter  = nullptr;
    float*         d_shared_gate = nullptr;
    float*         d_ple_emb    = nullptr;
    float*         d_ple_k      = nullptr;
    float*         d_ple_v      = nullptr;
    float*         d_ple_gv     = nullptr;
    float*         d_ple_gn     = nullptr;
    float*         d_last_hidden = nullptr;
    float*         d_argmax_vals = nullptr; // [256]
    int32_t*       d_argmax_idx  = nullptr; // [256]
    float*         d_out_val     = nullptr;
    int32_t*       d_out_idx     = nullptr;

    // Persistent cooperative grid barrier state (device uint32_t[2]: [0]=counter, [1]=sense)
    uint32_t*      d_grid_bar   = nullptr;
    uint64_t*      d_prof_ns    = nullptr; // optional [16] stage timings in 10ns ticks!
    int32_t*       d_dedup      = nullptr; // [1024] unique active expert dedup table for K-batch verify!
    int            rank         = 0;
    int            vocab_offset = 0;

    // Push-P2P AllReduce state (TP=2 only)
    float*         p2p_wbuf       = nullptr; // peer buf[peer] if direct else local buf[r]
    const float*   p2p_rbuf       = nullptr; // local buf[r] if direct else peer buf[peer]
    uint32_t*      p2p_peer_flag  = nullptr;
    uint32_t*      p2p_local_flag = nullptr;
    uint32_t*      p2p_seq_dev    = nullptr;
    int            p2p_slot_stride = 0;
};

// Returns guaranteed deadlock-free resident grid size (64..128 WGs of 256 threads) on gfx1201
int persistent_decode_grid_size(bool use_vq, KVCodec kv_codec = KVCodec::FP8);

// Launches ONE single cooperative persistent kernel executing the entire 40-layer token decode!
void launch_persistent_decode(const PersistentDecodeArgs* d_args, bool use_vq, KVCodec kv_codec,
                              int grid_blocks, hipStream_t stream);

// Phase 3 Step 4: Persistent Cooperative M=K (K=2..5) Expert-Deduplicated MTP Verify Mega-Kernel!
// d_pos[0]=cur_pos, d_pos[1]=K, d_pos[2]=restore_slot (-1 if none, else 0..K-2 for ZERO-COPY GDN/PLE rollback!)
int persistent_verify_grid_size(bool use_vq, KVCodec kv_codec = KVCodec::FP8);
void launch_persistent_verify(const PersistentDecodeArgs* d_args, bool use_vq, KVCodec kv_codec,
                              int grid_blocks, hipStream_t stream);

// Persistent 1-launch MTP Drafter (Step 4) — executes entire 1-layer MTP draft + lm_head + argmax!
struct PersistentMtpArgs {
    int            hidden_size = 2048;
    int            hc_count    = 4;
    int            local_qh    = 8;
    int            local_kvh   = 1;
    int            head_dim    = 256;
    int            rotary_dim  = 64;
    int            local_inter = 256;
    int            num_experts = 256;
    int            top_k       = 8;
    int            local_vocab = 124160;
    int            full_vocab  = 248320;
    int            tp_size     = 2;
    int            rank        = 0;
    int            vocab_offset = 0;
    float          rms_eps     = 1e-6f;
    double         rope_theta  = 10000000.0;
    KVCodec        kv_codec    = KVCodec::ROQ_KV3;

    const uint8_t* embed_ptr   = nullptr;
    Codec          embed_codec = Codec::ROQ_L4_NF4;
    uint32_t       embed_seed  = 0;

    const float*   d_pre_norm_emb = nullptr;
    const float*   d_pre_norm_hid = nullptr;
    const void*    fc_emb_ptr     = nullptr;
    Codec          fc_emb_codec   = Codec::ROQ_L4_NF4;
    uint32_t       fc_emb_seed    = 0;
    const void*    fc_hid_ptr     = nullptr;
    Codec          fc_hid_codec   = Codec::ROQ_L4_NF4;
    uint32_t       fc_hid_seed    = 0;

    PersistentLayerDesc layer0;
    PersistentHCDesc    final_mixer;

    const void*    lm_head_ptr   = nullptr;
    Codec          lm_head_codec = Codec::ROQ_L4_NF4;
    uint32_t       lm_head_seed  = 0;

    const __half*  cb_4d     = nullptr;
    const __half*  cb_4d_pos = nullptr;
    const __half*  cb_2d     = nullptr;

    // Workspace pointers
    const int32_t* d_tok_id     = nullptr;
    const int32_t* d_pos        = nullptr;
    float*         d_last_hidden = nullptr; // IN & OUT [8192]!
    float*         d_hyper      = nullptr;
    float*         d_hyper_norm = nullptr;
    float*         d_hc_down    = nullptr;
    float*         d_hc_inj_w   = nullptr;
    float*         d_mixed      = nullptr;
    float*         d_rot        = nullptr;
    float*         d_qkv        = nullptr;
    float*         d_attn_out   = nullptr;
    float*         d_block_out  = nullptr;
    float*         d_qsa_q      = nullptr;
    float*         d_qsa_gate   = nullptr;
    float*         d_qsa_k      = nullptr;
    float*         d_qsa_v      = nullptr;
    float*         d_rlogits    = nullptr;
    int32_t*       d_topk_ids   = nullptr;
    float*         d_topk_w     = nullptr;
    float*         d_moe_inter  = nullptr;
    float*         d_shared_gate = nullptr;
    float*         d_ple_emb    = nullptr;
    float*         d_ple_v      = nullptr;
    float*         d_argmax_vals = nullptr;
    int32_t*       d_argmax_idx  = nullptr;
    float*         d_out_val     = nullptr;
    int32_t*       d_out_idx     = nullptr;
    uint32_t*      d_grid_bar   = nullptr;

    float*         p2p_wbuf       = nullptr;
    const float*   p2p_rbuf       = nullptr;
    uint32_t*      p2p_peer_flag  = nullptr;
    uint32_t*      p2p_local_flag = nullptr;
    uint32_t*      p2p_seq_dev    = nullptr;
    int            p2p_slot_stride = 0;
};

int persistent_mtp_grid_size(bool use_vq);
void launch_persistent_mtp_draft(const PersistentMtpArgs* d_args, bool use_vq,
                                 int grid_blocks, hipStream_t stream);

// 1-Launch Chained MTP Drafter (inline mtp_kv refresh + ALL K-1 chained drafts + inline P2P argmax!)
// d_pos[0]=draft_pos0, d_pos[1]=draft_steps (1..4), d_pos[2]=refresh_count (0..4), d_pos[3]=refresh_pos0
// d_tok_id[0]=seed_tok, d_tok_id[1..refresh_count]=accepted tokens to refresh
// Output: d_out_idx[0..draft_steps-1] = drafted global token IDs!
int persistent_mtp_chain_grid_size(bool use_vq, KVCodec kv_codec = KVCodec::FP8);
void launch_persistent_mtp_chain(const PersistentMtpArgs* d_args, bool use_vq, KVCodec kv_codec,
                                 int grid_blocks, hipStream_t stream);

} // namespace roq
