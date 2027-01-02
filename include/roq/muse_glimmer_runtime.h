// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/engine_common.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/model_registry.h"
#include "roq/multimodal_vision.h"
#include "roq/muse_glimmer_config.h"
#include "roq/muse_glimmer_kernels.h"
#include "roq/runtime.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace roq {

struct MgLayerWeightsGPU {
    bool  is_local = true;
    float rope_theta = 500000.0f;

    float* d_in_norm       = nullptr; // [H] centered (+1)
    float* d_post_attn_n   = nullptr; // [H] centered (+1), eps=1e-8
    float* d_pre_ffn_n     = nullptr; // [H] centered (+1)
    float* d_post_ffn_n    = nullptr; // [H] centered (+1), eps=1e-8

    DeviceMatrix qkvg_fused;          // [(local_q + 2*local_kv + local_q)*128, H] (when all 4 share codec)
    bool         split_qkvg = false;
    bool         fused_kv_in_split = false;
    DeviceMatrix wq, wk, wv, wg, wkv; // split per-projection matrices (wkv fuses k+v when they share codec!)
    DeviceMatrix wo;                  // [H, local_q*128]
    DeviceMatrix mlp_gate_up;         // [2*I_local, H] (when gate & up share codec)
    bool         split_mlp_gu = false;
    DeviceMatrix mlp_gate, mlp_up;    // split per-projection matrices when codecs differ
    DeviceMatrix mlp_down;            // [H, I_local]
};

struct MgDFlashLayerGPU {
    float*       d_in_norm        = nullptr; // [H] standard Qwen3 RMSNorm
    float*       d_post_attn_norm = nullptr; // [H] standard Qwen3 RMSNorm
    float*       d_q_norm         = nullptr; // [128]
    float*       d_k_norm         = nullptr; // [128]
    float*       d_attn_conv_base = nullptr; // [2 * 2 * H] FP32
    DeviceMatrix attn_conv_proj;             // [2 * 2 * G, H] BF16 (exact!)
    float*       d_mlp_conv_base  = nullptr; // [2 * 2 * H] FP32
    DeviceMatrix mlp_conv_proj;              // [2 * 2 * G, H] BF16 (exact!)
    DeviceMatrix qkv;                        // [(local_q + 2*local_kv)*128, H]
    DeviceMatrix wo;                         // [H, local_q*128]
    DeviceMatrix mlp_gate_up;                // [2*I_local, H]
    DeviceMatrix mlp_down;                   // [H, I_local]
};

struct MgDFlashWeightsGPU {
    bool         loaded           = false;
    int          fc_col_start     = 0;
    int          fc_col_count     = 0;
    DeviceMatrix fc;                         // [H, fc_col_count] (col-split on TP=2)
    float*       d_hidden_norm    = nullptr; // [H] standard Qwen3 RMSNorm
    DeviceMatrix all_ctx_kv;                 // [num_layers * 2 * local_kv * 128, H]
    float*       d_k_norms_packed = nullptr; // [num_layers * 128] FP32
    std::vector<MgDFlashLayerGPU> layers;
    float*       d_final_norm     = nullptr; // [H] standard Qwen3 RMSNorm
    // Candidate selector (allocated on Rank 0 only!)
    DeviceMatrix sel_hidden_proj;            // [rank, H] BF16
    uint16_t*    d_pred_cb        = nullptr; // [vocab_size, rank] BF16
    uint16_t*    d_succ_cb        = nullptr; // [vocab_size, rank] BF16

    void free_all(int dev);
};

struct MgDFlashScratchGPU {
    bool allocated = false;
    static constexpr int kMaxCtxChunk  = 256;
    static constexpr int kMaxSpecBatch = 8;
    int max_aux_rows = 0;
    int fc_cols      = 0;

    int32_t* d_df_tokens     = nullptr; // [kMaxSpecBatch * 16]
    int32_t* d_df_pos        = nullptr; // [kMaxSpecBatch]
    float*   d_aux_cat       = nullptr; // [max_aux_rows, fc_cols]
    float*   d_aux_compact   = nullptr; // [kMaxSpecBatch * 16, fc_cols]
    float*   d_ctx_h         = nullptr; // [kMaxCtxChunk, H]
    float*   d_ctx_norm      = nullptr; // [kMaxCtxChunk, H]
    float*   d_ctx_kv        = nullptr; // [kMaxCtxChunk, num_layers * 2 * local_kv * 128]
    float*   d_df_res        = nullptr; // [kMaxSpecBatch * 16, H]
    float*   d_df_norm       = nullptr; // [kMaxSpecBatch * 16, H]
    float*   d_df_conv_in    = nullptr; // [kMaxSpecBatch * 16, H]
    float*   d_df_conv_coeff = nullptr; // [kMaxSpecBatch * 16, 4 * G]
    float*   d_df_qkv        = nullptr; // [kMaxSpecBatch * 16, (local_q + 2*local_kv)*128]
    float*   d_df_attn_out   = nullptr; // [kMaxSpecBatch * 16, local_q*128]
    float*   d_df_sub        = nullptr; // [kMaxSpecBatch * 16, H]
    float*   d_df_sub_conv   = nullptr; // [kMaxSpecBatch * 16, H]
    float*   d_df_mlp_gu     = nullptr; // [kMaxSpecBatch * 16, 2*I_local]
    float*   d_df_mlp_act    = nullptr; // [kMaxSpecBatch * 16, I_local]
    float*   d_df_topk_blk_v = nullptr; // [kMaxSpecBatch * 15 * 32 * 16]
    int32_t* d_df_topk_blk_i = nullptr; // [kMaxSpecBatch * 15 * 32 * 16]
    float*   d_df_topk_v     = nullptr; // [kMaxSpecBatch * 15 * 16]
    int32_t* d_df_topk_i     = nullptr; // [kMaxSpecBatch * 15 * 16]
    // Batched ring/gather staging (kMaxSpecBatch = 8)
    uint16_t** d_df_k_ring_ptrs = nullptr; // [kMaxSpecBatch]
    uint16_t** d_df_v_ring_ptrs = nullptr; // [kMaxSpecBatch]
    int32_t*   d_mask_gather_idx = nullptr; // [kMaxSpecBatch * 15]
    int32_t*   d_commit_src_idx  = nullptr; // [kMaxSpecBatch * 16]
    int32_t*   d_commit_seq_idx  = nullptr; // [kMaxSpecBatch * 16]
    int32_t*   d_commit_pos_arr  = nullptr; // [kMaxSpecBatch * 16]
    // Rank 0 candidate selector scratch
    float*    d_sel_h_proj     = nullptr; // [kMaxSpecBatch * 15, rank]
    int32_t*  d_sel_cand_ids   = nullptr; // [kMaxSpecBatch * 15 * 16]
    float*    d_sel_unary      = nullptr; // [kMaxSpecBatch * 15 * 16]
    int32_t*  d_sel_draft_toks = nullptr; // [kMaxSpecBatch * 15]
    float*    d_sel_scores     = nullptr; // [kMaxSpecBatch * 15 * 16]
    int32_t*  d_sel_anchors    = nullptr; // [kMaxSpecBatch]
    float*    d_sel_temps      = nullptr; // [kMaxSpecBatch]
    uint64_t* d_sel_seeds      = nullptr; // [kMaxSpecBatch]
    // Device-side TP=2 P2P top-16 staging (allocated fine-grained on Rank 0; seq on both ranks)
    static constexpr int kPeerTopkStride = 15 * 16;
    float*    d_peer_topk_v    = nullptr; // [2 * 15 * 16] fine-grained on Rank 0
    int32_t*  d_peer_topk_i    = nullptr; // [2 * 15 * 16] fine-grained on Rank 0
    uint32_t* d_peer_topk_flag = nullptr; // [1] fine-grained on Rank 0
    uint32_t* d_p2p_topk_seq   = nullptr; // [1] local VRAM on each rank
    // Verify stochastic Top-64 scratch (sized for kMaxSpecBatch * 16 = 128 rows!)
    float*   d_v16_blk_max   = nullptr; // [kMaxSpecBatch * 16 * 64]
    float*   d_v16_blk_sum   = nullptr; // [kMaxSpecBatch * 16 * 64]
    float*   d_v16_out_vals  = nullptr; // [kMaxSpecBatch * 16 * 64]
    int32_t* d_v16_out_idx   = nullptr; // [kMaxSpecBatch * 16 * 64]
    float*   d_v16_out_max   = nullptr; // [kMaxSpecBatch * 16]
    float*   d_v16_out_sum   = nullptr; // [kMaxSpecBatch * 16]
    float*   d_v16_inv_temp  = nullptr; // [kMaxSpecBatch * 16]

    void allocate(const MuseGlimmerConfig& cfg, const MuseGlimmerDFlashConfig& df,
                  int tp, int max_tok, int dev, bool is_rank0);
    void free_all(int dev);
};

struct MgScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens      = nullptr;
    int32_t* d_pos         = nullptr; // [1] for static HIP Graph capture
    float*   d_res         = nullptr; // [T, H]
    float*   d_norm        = nullptr; // [T, H]
    float*   d_x_rot       = nullptr; // [T, max(H, I_local, local_q*128)]
    float*   d_qkvg        = nullptr; // [T, (local_q*2 + local_kv*2)*128]
    float*   d_attn_out    = nullptr; // [T, local_q*128]
    float*   d_attn_split  = nullptr; // [4 * local_q * 64 * 130]
    float*   d_sub_out     = nullptr; // [T, H]
    float*   d_mlp_gu      = nullptr; // [T, 2*I_local]
    float*   d_mlp_act     = nullptr; // [T, I_local]

    float*   d_logits      = nullptr; // [logits_rows_max, V_local]
    int      logits_rows_max = 0;
    float*   d_argmax_val  = nullptr; // [64]
    int32_t* d_argmax_idx  = nullptr; // [64]
    float*   d_lm_blk_vals = nullptr; // [64 * 4096] fused lm_head+argmax stage-1
    int32_t* d_lm_blk_idx  = nullptr; // [64 * 4096]
    TopKScratchGPU topk_sc;           // 1 KB/GPU for graphed GPU top-64 + sumexp sampling

    static constexpr int kMaxBatch = 64;
    uint8_t** d_b_k   = nullptr; // [L * 64]
    uint8_t** d_b_v   = nullptr;
    __half**  d_b_ks  = nullptr;
    __half**  d_b_vs  = nullptr;
    int32_t*  d_b_pos = nullptr; // [64]
    int32_t*  d_b_cap = nullptr; // [L * 64]

    void allocate(const MuseGlimmerConfig& cfg, int tp, int max_tok, int dev);
    void free_all(int dev);
};

// Dedicated per-layer event slots for TP=2 compute/comm overlap (zero intra-chunk handle reuse).
enum MgOverlapEventSlot : int {
    MG_EV_A_WO      = 0,
    MG_EV_B_WO      = 1,
    MG_EV_A_FFN     = 2,
    MG_EV_B_FFN     = 3,
    MG_EV_A_AR1     = 4,
    MG_EV_B_AR1     = 5,
    MG_EV_A_AR2     = 6,
    MG_EV_B_AR2     = 7,
    MG_EV_PER_LAYER = 8
};

struct MgRankState {
    int device_id = 0;
    hipStream_t stream = nullptr;
    hipStream_t comm_stream = nullptr;
    std::vector<hipEvent_t> ovl_events; // num_hidden_layers * MG_EV_PER_LAYER
    hipEvent_t ovl_ev(int layer, int slot) const {
        return ovl_events[static_cast<size_t>(layer) * MG_EV_PER_LAYER + slot];
    }
    DeviceCodebooks codebooks;
    DeviceMatrix tok_emb;
    float* d_final_norm = nullptr;
    DeviceMatrix lm_head;
    int vocab_start = 0;
    int vocab_count = 0;
    std::vector<MgLayerWeightsGPU> layers;
    MgDFlashWeightsGPU dflash;
    MgScratchGPU scratch;
    MgDFlashScratchGPU df_scratch;
    size_t vram_bytes = 0;

    void free_all();
};

struct MuseGlimmerSequenceState : public ISequenceState {
    uint64_t state_id = 0;
    int tp_size = 2;
    int num_layers = 52;
    int sliding_window = 2048;
    int local_kv = 1;
    int cur_pos = 0;
    int max_ctx = 1048576;
    int kv_capacity = 16384;
    KVCodec kv_codec = KVCodec::FP8;

    bool has_dflash_kv = false;
    int  df_num_layers = 0;
    int  df_ring_cap   = 4096;
    int  df_local_kv   = 0;
    int  dflash_synced_pos = 0;

    // Adaptive DFlash-2 width (B=8 <-> B=16) & prompt 4-gram lookup state for roq-serve decode_batch_spec
    int  spec_cur_B = 8;
    int  spec_low_acc_streak = 0;
    int  spec_lookup_cooldown = 0;
    std::vector<int32_t> spec_hist;
    std::unordered_map<uint64_t, int> spec_ngram4;

    struct PerRank {
        std::vector<MuseGlimmerLayerKVCache> kv;
        uint16_t* d_df_k_ring = nullptr; // [df_num_layers, df_ring_cap, df_local_kv, 128] BF16
        uint16_t* d_df_v_ring = nullptr;
    };
    PerRank ranks[2];

    void allocate(const MuseGlimmerConfig& cfg, int tp, int max_ctx_tokens, KVCodec kvc, int prefill_chunk = 2048);
    void ensure_dflash_kv(const MuseGlimmerDFlashConfig& df);
    void reset_state() override;
    bool truncate_to(int new_pos) override;
    bool is_mtp_synced() const override { return has_dflash_kv && dflash_synced_pos == cur_pos; }
    int best_reusable_prefix(int lcp, bool want_mtp) const override;
    bool ensure_capacity(int needed_tokens) override;
    void free_all();
    ~MuseGlimmerSequenceState() override { free_all(); }

    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override { return kv_capacity; }
    KVCodec get_kv_codec() const override { return kv_codec; }
    void debug_populate_to_pos(int pos) override;
};

class MuseGlimmerEngine : public IModelEngine {
public:
    MuseGlimmerEngine() = default;
    ~MuseGlimmerEngine() override { free_all(); }

    void load_roq(const std::string& roq_path, int tp_size = 2,
                  KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                  int max_prefill_chunk = 2048) override;
    void load_bf16_reference(const std::string& model_dir, int tp_size = 2,
                             int max_ctx = 4096, int max_prefill_chunk = 256) override;
    void free_all();

    ModelMetadata metadata() const override;
    int tp_size() const override { return tp_size_; }
    bool has_mtp() const override { return has_dflash_; }
    int  default_mtp_steps() const override { return has_dflash_ ? cfg_.dflash.num_spec_tokens() : 0; }
    bool attach_mtp_from_dir(const std::string& model_dir) override;
    bool has_vision() const override { return vision_.is_loaded(); }
    bool supports_native_video() const override { return vision_.is_loaded(); }
    bool attach_vision_from_dir(const std::string& model_dir) override;
    std::string image_placeholder_text() const override { return "<|patch|>"; }
    std::string video_placeholder_text() const override { return "<|video|>"; }
    ImageSpec vision_image_spec() const override { return {256 * 256, 896 * 896, 28, 0, true}; }
    VideoSpec video_spec() const override { return {16, 2.0, 600.0, {224 * 224, 448 * 448, 28, 0, true}}; }
    double vram_used_gb() const override;
    int load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale = 1.0f) override;
    bool set_active_lora(const std::string& name, float scale_mul = 1.0f) override;
    std::string active_lora_name() const override { return lora_reg_.active_name(); }
    std::vector<std::string> loaded_lora_names() const override { return lora_reg_.loaded_names(); }
    double lora_vram_gb() const override { return lora_reg_.total_vram_gb(); }
    double estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const override;

    std::unique_ptr<ISequenceState> create_sequence_state(int max_ctx = -1,
                                                          KVCodec kvc = KVCodec::FP8) override;

    void forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                 std::vector<float>& out_logits, bool return_all_logits = false) override;

    int32_t decode_step_greedy(int32_t token_id, ISequenceState& state) override;
    void decode_batch_greedy(const std::vector<int32_t>& tokens,
                             std::vector<ISequenceState*>& states,
                             std::vector<int32_t>& out_next_tokens) override;
    void destroy_decode_graphs() override;

    int max_spec_batch_size() const override { return has_dflash_ ? MgDFlashScratchGPU::kMaxSpecBatch : 0; }
    void prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                          ISequenceState& state,
                          std::vector<float>& out_logits,
                          int checkpoint_rel_pos = -1) override;
    void decode_batch_spec(const std::vector<SpecBatchSeqInput>& inputs,
                           int mtp_steps,
                           std::vector<SpecBatchSeqResult>& out_results) override;

    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  int max_new_tokens,
                                  float temperature = 0.0f,
                                  float top_p = 0.95f,
                                  bool use_mtp = false,
                                  int mtp_steps = 3,
                                  std::function<void(int32_t)> on_token = nullptr,
                                  GenMetrics* out_metrics = nullptr) override;

    std::vector<int32_t> generate_with_state(const std::vector<int32_t>& prompt_ids,
                                             ISequenceState& state,
                                             int cached_prefix_len,
                                             int max_new_tokens,
                                             float temperature = 0.0f,
                                             float top_p = 0.95f,
                                             bool use_mtp = false,
                                             int mtp_steps = 3,
                                             std::function<void(int32_t)> on_token = nullptr,
                                             GenMetrics* out_metrics = nullptr,
                                             std::vector<int32_t>* out_fed_tokens = nullptr,
                                             int checkpoint_pos = -1) override;

    std::vector<int32_t> generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                             const std::vector<RgbImage>& images,
                                             int max_new_tokens,
                                             float temperature = 0.0f,
                                             float top_p = 0.95f,
                                             bool use_mtp = false,
                                             int mtp_steps = 3,
                                             std::function<void(int32_t)> on_token = nullptr,
                                             GenMetrics* out_metrics = nullptr) override;

    std::vector<int32_t> generate_multimodal_media(const std::vector<int32_t>& prompt_ids,
                                                   const std::vector<RgbImage>& images,
                                                   const std::vector<VideoClip>& videos,
                                                   int max_new_tokens,
                                                   float temperature = 0.0f,
                                                   float top_p = 0.95f,
                                                   bool use_mtp = false,
                                                   int mtp_steps = 3,
                                                   std::function<void(int32_t)> on_token = nullptr,
                                                   GenMetrics* out_metrics = nullptr) override;

    // ROQ v3: Per-Component Exact ΔKL Sensitivity Probing on BF16 reference using cached Top-64 teacher logprobs
    std::vector<ComponentSensitivity> probe_component_kl_sensitivity(
        const RolloutBundle& bundle, Codec probe_codec = Codec::ROQ_QT20, int max_resp_tokens = 512) override;

    // ROQ v3 Phase 4 Stage-2: Whole-Model Top-64 Dynamic Forward/Reverse KL Row-Scale Distillation (Right On Q)
    // Tunes ONLY existing FP32 row_scales (lm_head + all 52 layers' o_proj & mlp_down) and patches .roq in-place!
    void distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                            int epochs = 3, float lr = 2.5e-3f) override;

private:
    void run_linear(int r, const float* d_x, const DeviceMatrix& W, float* d_y, int T, bool accumulate = false);
    void run_qkvg(int r, const float* d_x, const MgLayerWeightsGPU& ly, float* d_qkvg, int T);
    void run_mlp_gu(int r, const float* d_x, const MgLayerWeightsGPU& ly, float* d_mlp_gu, int T);
    void forward_chunk(const std::vector<int32_t>& tokens, MuseGlimmerSequenceState& st,
                       std::vector<float>* out_logits, bool return_all_logits,
                       int32_t* out_greedy_tok = nullptr);
    void launch_decode_body_rank(int r, MuseGlimmerSequenceState& st, int pos_static, const int32_t* d_pos_ptr,
                                 bool topk_mode = false);
    void capture_decode_graphs(MuseGlimmerSequenceState& st);
    void capture_decode_sample_graphs(MuseGlimmerSequenceState& st);
    int32_t decode_step_sample(int32_t token_id, MuseGlimmerSequenceState& st,
                               float temperature, float top_p, std::mt19937& rng);

    // DFlash-2 Block-16 Speculative Drafting & Static-Graph Verify helpers
    bool load_dflash_from_roq(const RoqReader& rd);
    bool load_dflash_from_safetensors(const std::string& dir, bool quantize_ft);
    void init_tp2_overlap(int H);
    void capture_aux_hidden_rank(int r, int layer_idx, const float* d_res, int T,
                                 int row_off = 0, hipStream_t stream_override = nullptr);
    void commit_dflash_ctx_kv_rank(int r, MuseGlimmerSequenceState& st, int pos_start, int n_tok);
    void commit_dflash_ctx_kv(MuseGlimmerSequenceState& st, int pos_start, int n_tok, bool sync = false);
    void launch_dflash_draft_rank(int r, MuseGlimmerSequenceState& st, int B_eff);
    void launch_dflash_verify_rank(int r, MuseGlimmerSequenceState& st, bool topk_mode, int B_eff);
    void capture_dflash_draft_graphs(MuseGlimmerSequenceState& st, int B_eff);
    void capture_dflash_verify_graphs(MuseGlimmerSequenceState& st, bool topk_mode, int B_eff);
    void run_dflash_draft_step(int32_t anchor_tok, MuseGlimmerSequenceState& st,
                               float temperature, uint64_t rng_seed, int B_eff,
                               int32_t out_drafts[15],
                               int32_t out_cand_ids[15][16],
                               float out_realized_scores[15][16]);
    void run_dflash_verify_step(const int32_t verify_ids[16], int n_drafts, int B_eff,
                                MuseGlimmerSequenceState& st,
                                float temperature, float top_p, std::mt19937& rng,
                                const int32_t cand_ids[15][16],
                                const float realized_scores[15][16],
                                int& out_n_acc, int32_t& out_bonus_next);

    MuseGlimmerConfig cfg_;
    int tp_size_ = 2;
    int max_ctx_ = 1048576;
    int max_prefill_chunk_ = 2048;
    KVCodec kv_codec_ = KVCodec::FP8;
    bool loaded_ = false;
    bool bf16_ref_mode_ = false;
    bool has_dflash_ = false;
    bool capture_dflash_on_prefill_ = false;
    MgRankState ranks_[2];
    DualR9700Comm comm_;
    DualR9700Comm comm_b_;
    bool tp2_overlap_   = false;
    int  tp2_ovl_min_t_ = 640;
    int  tp2_ovl_pb_    = 2;
    int  tp2_ovl_rb_    = 16;
    DualRankRunner runner_;
    MuseGlimmerVisionEncoder vision_;

    // Transient per-chunk multimodal injection state (active ONLY during multimodal prefill)
    const float*   mm_vis_embeds_[2]  = {nullptr, nullptr};
    const int32_t* mm_vis_tok_idx_[2] = {nullptr, nullptr};
    int            mm_vis_count_      = 0;
    const std::vector<float>*   mm_prompt_embeds_ = nullptr;
    const std::vector<int32_t>* mm_prompt_pos_    = nullptr;

    hipGraphExec_t decode_graph_exec_[2] = {nullptr, nullptr};
    uint64_t decode_graph_state_id_ = 0;
    int decode_graph_kv_cap_ = 0;
    uint64_t ft_scratch_gen_captured_ = 0;

    hipGraphExec_t decode_sample_graph_exec_[2] = {nullptr, nullptr};
    uint64_t decode_sample_graph_state_id_ = 0;
    int decode_sample_graph_kv_cap_ = 0;

    // Dual-width Static HIP Graph slots: [0] = Block-8 (k=7), [1] = Block-16 (k=15)
    hipGraphExec_t dflash_draft_graph_exec_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint64_t dflash_draft_graph_state_id_[2] = {0, 0};

    hipGraphExec_t dflash_verify_graph_exec_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint64_t dflash_verify_graph_state_id_[2] = {0, 0};
    int dflash_verify_graph_kv_cap_[2] = {0, 0};

    hipGraphExec_t dflash_verify_sample_graph_exec_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint64_t dflash_verify_sample_graph_state_id_[2] = {0, 0};
    int dflash_verify_sample_graph_kv_cap_[2] = {0, 0};

    LoraRegistry lora_reg_;
};

} // namespace roq
