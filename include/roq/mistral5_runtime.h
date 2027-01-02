// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/mistral5_config.h"
#include "roq/mistral5_kernels.h"
#include "roq/model_registry.h"
#include "roq/multimodal_vision.h"
#include "roq/runtime.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace roq {

struct TopKDist;

struct M5GdpWeightsGPU {
    DeviceMatrix qkvg_fused;   // [local_h * 772, H] (or [local_h * 768, H] when db_fused is separate!)
    DeviceMatrix db_fused;     // Optional [local_h * 4, H] (w_decay + w_beta when codec differs from qkvg, e.g. ROQ v4!)
    DeviceMatrix wo;           // [H, local_h * 64]
    float* d_conv_q  = nullptr; // [local_h * 128 * 4]
    float* d_conv_k  = nullptr; // [local_h * 384 * 4]
    float* d_conv_v  = nullptr; // [local_h * 192 * 4]
    float* d_A_log   = nullptr; // [local_h]
    float* d_dt_bias = nullptr; // [local_h]
    float* d_o_norm  = nullptr; // [local_h * 64]
};

struct M5DsaWeightsGPU {
    DeviceMatrix qkv_fused;     // [local_q * 256 + 512 (+ 128 if has_ix), H]
    DeviceMatrix wo;            // [H, local_q * 256]
    bool has_indexer = false;
    float* d_q_input_norm_w = nullptr; // [H]
    float* d_q_input_norm_b = nullptr; // [H]
    DeviceMatrix ix_wq_b;              // [ix_heads * 128, H]
    float* d_k_norm_w = nullptr;       // [128]
    float* d_k_norm_b = nullptr;       // [128]
    DeviceMatrix ix_weights_proj;      // [ix_heads, H]
};

struct M5DenseFfnWeightsGPU {
    DeviceMatrix w1; // [dense_inter / tp, H]
    DeviceMatrix w2; // [H, dense_inter / tp]
};

struct M5MoeWeightsGPU {
    bool has_shortcut = false;
    float shortcut_rd[3] = {0.5f, 0.5f, 0.5f};
    float* d_shortcut_norm = nullptr;  // [H]

    DeviceMatrix gate;                 // [E, H] (replicated)
    float* d_router_biases = nullptr;  // [E] FP32
    DeviceMatrix down_proj;            // [L, H] (replicated)
    float* d_expert_norm = nullptr;    // [L]
    DeviceMatrix up_proj;              // [H, L] (replicated or TP-col)

    DeviceMatrix experts_w1;           // [E, I_local, L] (VRAM or Pinned GTT Zero-Copy)
    DeviceMatrix experts_w2;           // [E, L, I_local] (VRAM or Pinned GTT Zero-Copy)
    bool         w2_fast_qt_t158 = false; // true iff every live expert in W2 is ROQ-QT* or ROQ-T158 (enables 9.2KB-LDS 6-WG/CU kernel!)
    bool         w2_all_qt10     = false; // true iff every live expert in W2 is ROQ-QT10 (enables 4.0KB-LDS 16-WG/CU RDNA 4 kernel!)
    bool         w2_all_mxfp4    = false; // true iff every live expert in W2 is ROQ-MXFP4 (enables 5.0KB-LDS 12-wave/CU RDNA 4 kernel!)
    bool         w1_all_qt10     = false; // true iff every live expert in W1 is ROQ-QT10 (enables 7.0KB-LDS <56-VGPR RDNA 4 kernel!)
    bool         w1_fast_qt      = false; // true iff every live expert in W1 is ROQ-QT10/QT125/QT15/QT20 (enables 11KB-LDS <64-VGPR kernel!)
    bool         w1_all_mxfp4    = false; // true iff every live expert in W1 is ROQ-MXFP4 (enables 4.0KB-LDS <48-VGPR RDNA 4 kernel!)
    Codec        w1_uniform_qt   = Codec::FP32; // set if every live expert in W1 shares one exact ROQ-QT* codec (e.g. QT20)
    Codec        w2_uniform_qt   = Codec::FP32; // set if every live expert in W2 shares one exact ROQ-QT* codec (e.g. QT15/QT10)

    // Tier C: Host mmap + active-expert pinned staging (for 140GB-258GB checkpoints > VRAM+GTT)
    bool        is_host_staged = false;
    const void* h_w1_src = nullptr;    // non-owning pointer into kept_roq_reader_ mmap
    const void* h_w2_src = nullptr;
    Codec       h_w1_codec = Codec::ROQ_MXFP4;
    Codec       h_w2_codec = Codec::ROQ_MXFP4;
    uint32_t    h_w1_seed = 0;
    uint32_t    h_w2_seed = 0;
    int         h_full_E = 512;
    int         h_full_I = 0;
    int         h_full_L = 0;
    std::string st_layer_prefix;       // non-empty when staging directly from kept_st_ref_ SafeTensors

    bool has_shared = false;
    DeviceMatrix shared_w1;            // [I_local, H]
    DeviceMatrix shared_w2;            // [H, I_local]
};

struct M5BlockWeightsGPU {
    M5BlockSpec spec;
    WideScales attn_ws;
    float* d_attn_norm = nullptr; // [H]

    M5GdpWeightsGPU gdp;
    M5DsaWeightsGPU dsa;

    bool has_ffn = false;
    WideScales ffn_ws;
    float* d_ffn_norm = nullptr; // [H]
    M5DenseFfnWeightsGPU dense;
    M5MoeWeightsGPU moe;
};

struct M5MtpWeightsGPU {
    bool present = false;
    float* d_norm_e = nullptr;     // [H]
    float* d_norm_h = nullptr;     // [H]
    DeviceMatrix linear;           // [H, 2*H]
    float* d_attn_norm = nullptr;  // [H]
    M5DsaWeightsGPU dsa;
    float* d_ffn_norm = nullptr;   // [H]
    M5MoeWeightsGPU moe;
    float* d_final_norm = nullptr; // [H]
};

struct M5ScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;        // [1] device-resident pos_start for static HIP Graph capture!
    float* d_streams = nullptr;      // [T, 3, H]
    float* d_x_mixer = nullptr;      // [T, H]
    float* d_x_shortcut = nullptr;   // [T, H]
    float* d_x_ffn = nullptr;        // [T, H]
    float* d_x_rot = nullptr;        // [T, max(H, dense_inter, qkv)]
    float* d_m_out = nullptr;        // [T, H]
    float* d_f_out = nullptr;        // [T, H]
    float* d_s_out = nullptr;        // [T, H]
    float* d_h_final = nullptr;      // [T, H]

    // GDP scratch
    float* d_gdp_qkvg = nullptr;     // [T, local_h * 772]
    float* d_gdp_y = nullptr;        // [T, local_h * 64]

    // DSA scratch
    float* d_dsa_qkv = nullptr;      // [T, local_q * 256 + 640]
    float* d_dsa_y = nullptr;        // [T, local_q * 256]
    float* d_dsa_partial = nullptr;  // [4 * 16 * local_q * 258]
    float* d_ix_qn = nullptr;        // [T, H]
    float* d_ix_q = nullptr;         // [T, ix_heads * 128]
    float* d_ix_w = nullptr;         // [T, ix_heads]
    float* d_ix_scores = nullptr;    // [ix_scores_rows, ix_scores_stride]
    int    ix_scores_rows = 0;
    int    ix_scores_stride = 0;
    bool   ix_scores_in_gtt = false;
    uint32_t* d_topk_idx = nullptr;  // [T, 2048]

    // Dense & MoE scratch
    float* d_dense_act = nullptr;    // [T, dense_inter / tp]
    float* d_router_logits = nullptr;// [T, E]
    int32_t* d_topk_ids = nullptr;   // [T, topk]
    float* d_topk_w = nullptr;       // [T, topk]
    float* d_moe_z = nullptr;        // [T, L]
    float* d_moe_act = nullptr;      // [T * topk, I_local]
    float* d_moe_y = nullptr;        // [T, L]
    float* d_moe_ynorm = nullptr;    // [T, L]
    float* d_shared_act = nullptr;   // [T, I_local]

    // MTP scratch
    float* d_mtp_cat = nullptr;      // [8, 2 * H]
    float* d_mtp_res = nullptr;      // [8, H]
    float* d_mtp_h_out = nullptr;    // [8, H]

    // LM head, argmax & GPU Top-64+SumExp sampling scratch (graph-capture safe!)
    float* d_logits = nullptr;       // [T_logits_max, V_local]
    int    logits_rows_max = 0;
    float* d_lm_blk_vals = nullptr;  // [16 * 2048] fused LM-head argmax / topk stage-1 vals
    int32_t* d_lm_blk_idx = nullptr; // [16 * 2048] fused LM-head argmax / topk stage-1 idx
    float* d_argmax_val = nullptr;   // [64]
    int32_t* d_argmax_idx = nullptr; // [64]
    float* d_inv_temp = nullptr;     // [1] dynamic 1/temp inside Static HIP Graphs
    float* d_tk_blk_max = nullptr;   // [8 * 64]
    float* d_tk_blk_sum = nullptr;   // [8 * 64]
    float* d_tk_out_vals = nullptr;  // [8 * 64]
    int32_t* d_tk_out_idx = nullptr; // [8 * 64]
    float* d_tk_out_max = nullptr;   // [8]
    float* d_tk_out_sum = nullptr;   // [8]

    // Continuous-batching & batched-MTP pointer tables (max_batch = 64; uploaded ONCE per step!)
    static constexpr int kMaxBatch = 64;
    static constexpr int kMaxSpecBatch = 8;
    float**    d_batch_gdp_S = nullptr;         // [num_gdp * 64]
    float**    d_batch_gdp_conv = nullptr;      // [num_gdp * 64]
    float**    d_batch_gdp_S_snap = nullptr;    // [num_gdp * 64]
    float**    d_batch_gdp_conv_snap = nullptr; // [num_gdp * 64]
    uint8_t**  d_batch_kv_data = nullptr;       // [num_dsa * 64]
    __half**   d_batch_kv_scales = nullptr;     // [num_dsa * 64]
    uint16_t** d_batch_ix_k = nullptr;          // [num_dsa * 64]
    int32_t*   d_batch_pos = nullptr;           // [64]
    float*     d_mtp_h_in = nullptr;            // [64 * H]
    uint8_t**  d_mtp_kv_data = nullptr;         // [64]
    __half**   d_mtp_kv_scales = nullptr;       // [64]
    uint16_t** d_mtp_ix_k = nullptr;            // [64]

    void allocate(const Mistral5Config& cfg, int tp_size, int max_tok, int dev);
    void ensure_ix_scores(int rows, int needed_len, int dev);
    void free_all(int dev);
};

struct M5RankState {
    int device_id = 0;
    hipStream_t stream = nullptr;
    hipStream_t comm_stream = nullptr;       // High-priority stream for TP=2 compute/comm overlap
    std::vector<hipEvent_t> ovl_events;      // Dedicated per-block overlap events (6/block, zero intra-chunk reuse)
    DeviceCodebooks codebooks;
    DeviceMatrix tok_emb;            // [V, H] (host-pinned or VRAM)
    float final_rd[3] = {0.5f, 0.5f, 0.5f};
    float* d_final_norm = nullptr;   // [H]
    DeviceMatrix lm_head;            // [V_local, H]
    int vocab_start = 0;
    int vocab_count = 0;
    std::vector<M5BlockWeightsGPU> blocks;
    M5MtpWeightsGPU mtp;
    M5ScratchGPU scratch;
    size_t vram_bytes = 0;
    size_t gtt_bytes = 0;

    // Reusable pinned active-expert staging buffers (allocated only when has_host_staged_layers_ == true)
    void*    h_stage_w1 = nullptr;
    void*    h_stage_w2 = nullptr;
    size_t   stage_w1_cap = 0;
    size_t   stage_w2_cap = 0;
    int32_t* d_stage_topk_ids = nullptr;
    int      stage_max_experts = 0;

    void free_all();
};

class Mistral5SequenceState : public ISequenceState {
public:
    static constexpr int kMaxStages = PipelineStageComm::kMaxStages;

    uint64_t state_id = 0;
    int tp_size = 1;
    int pp_size = 1;
    int num_ranks = 1; // max(tp_size, pp_size)
    int cur_pos = 0;
    int max_ctx = 1048576;
    int kv_capacity = 0;
    KVCodec kv_codec = KVCodec::FP8;
    int num_gdp = 0;
    int num_dsa = 0;
    int gdp_local_heads = 0;
    bool has_mtp = false;
    std::vector<int> gdp_owner; // empty when pp_size==1; else [num_gdp] -> owning stage 0..pp_size-1
    std::vector<int> dsa_owner; // empty when pp_size==1; else [num_dsa] -> owning stage 0..pp_size-1

    // Per-rank GDP states ([num_gdp]) and DSA KV caches ([num_dsa]) + optional MTP DSA KV cache
    struct PerRank {
        std::vector<float*> d_gdp_S;      // each [local_h, 64, 128] FP32 (nullptr if not owned by this PP stage)
        std::vector<float*> d_gdp_conv;   // each [local_h, 3, 704] FP32
        std::vector<bool>   gdp_S_gtt;
        std::vector<bool>   gdp_conv_gtt;
        // MTP zero-replay per-step GDP snapshots (up to 5 steps: ~60-180 MB/GPU, auto-spills to GTT!)
        std::vector<float*> d_gdp_S_snap;
        std::vector<float*> d_gdp_conv_snap;
        std::vector<bool>   gdp_S_snap_gtt;
        std::vector<bool>   gdp_conv_snap_gtt;
        int     owned_gdp_count = 0;
        float** d_gdp_S_ptr_arr = nullptr;
        float** d_gdp_S_snap_ptr_arr = nullptr;
        float** d_gdp_conv_ptr_arr = nullptr;
        float** d_gdp_conv_snap_ptr_arr = nullptr;
        std::vector<M5DsaKVCacheLayer> dsa_kv;
        M5DsaKVCacheLayer mtp_dsa_kv;
        int mtp_pos = 0;
        std::vector<float> mtp_last_h;      // [H] cached hidden state at cur_pos - 1
        // Zero-VRAM host-RAM prefill checkpoint (~12 MB/rank) for bit-exact prefix reuse across stripped thinking!
        std::vector<float> snap_gdp_S;
        std::vector<float> snap_gdp_conv;
        std::vector<float> snap_mtp_last_h;
    };
    PerRank ranks[kMaxStages];
    bool mtp_synced = false;
    int  snap_pos = -1;
    bool snap_mtp_synced = false;

    Mistral5SequenceState() = default;
    ~Mistral5SequenceState() override { free_all(); }

    void allocate(const Mistral5Config& cfg, int tp, int max_ctx_tokens, KVCodec kvc, bool with_mtp,
                  int pp = 1, const std::vector<int>* gdp_owners = nullptr,
                  const std::vector<int>* dsa_owners = nullptr);
    void ensure_mtp_backup();
    void free_all();
    void save_prefill_checkpoint(int hidden_size, const float* d_h_r0, const float* d_h_r1, bool mtp_ok);

    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override { return kv_capacity; }
    KVCodec get_kv_codec() const override { return kv_codec; }
    bool ensure_capacity(int needed_tokens) override;
    void reset_state() override;
    bool truncate_to(int new_pos) override;
    bool is_mtp_synced() const override { return mtp_synced; }
    int best_reusable_prefix(int lcp, bool want_mtp) const override;
    bool needs_prefill_checkpoint() const override { return true; }
    void save_checkpoint() override { save_prefill_checkpoint(0, nullptr, nullptr, false); }
    void debug_populate_to_pos(int pos) override;
};

// Globally optimal DP contiguous block partitioner minimizing max GPU VRAM across pp_size stages
void compute_pp_partition(const std::vector<size_t>& block_bytes,
                          size_t stage0_extra_bytes,
                          size_t last_stage_extra_bytes,
                          int pp_size,
                          std::vector<int>& out_stage_start,
                          std::vector<int>& out_stage_end);

class Mistral5Engine : public IModelEngine {
public:
    static constexpr int kMaxStages = PipelineStageComm::kMaxStages;
    struct M5CalibLayer {
        int layer_sub = 0;
        std::vector<float> H_z;            // [L, L]
        std::vector<float> route_cnt;      // [E]
        std::vector<float> route_wsq;      // [E]
        std::vector<float> neuron_act_sq;  // [E, I]
    };
    struct M5CalibBundle {
        int num_moe_layers = 0;
        int L = 0;
        int E = 0;
        int I = 0;
        uint64_t total_tokens = 0;
        std::vector<M5CalibLayer> layers;
        void save(const std::string& path) const;
        static M5CalibBundle load(const std::string& path);
    };

    Mistral5Engine() = default;
    ~Mistral5Engine() override { free_all(); }

    void start_calib_collection();
    void finish_calib_collection(M5CalibBundle& out);

    void load_roq(const std::string& roq_path, int tp_size = 2,
                  KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                  int max_prefill_chunk = 512) override;

    void load_roq_pp(const std::string& roq_path, int pp_size,
                     KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                     int max_prefill_chunk = 512) override;

    void load_bf16_reference(const std::string& model_dir, int tp_size = 2,
                             int max_ctx = 4096, int max_prefill_chunk = 128) override;

    ModelMetadata metadata() const override;
    int tp_size() const override { return tp_size_; }
    int pp_size() const override { return pp_size_; }
    bool supports_pipeline_parallel() const override { return true; }
    bool has_mtp() const override { return has_mtp_; }
    bool has_vision() const override { return vision_.is_loaded(); }
    bool attach_vision_from_dir(const std::string& model_dir) override;
    std::string image_placeholder_text() const override { return "[IMG]"; }
    ImageSpec vision_image_spec() const override { return {256 * 256, 896 * 896, 28, 1540, true}; }
    double vram_used_gb() const override;
    int load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale = 1.0f) override;
    bool set_active_lora(const std::string& name, float scale_mul = 1.0f) override;
    std::string active_lora_name() const override { return lora_reg_.active_name(); }
    std::vector<std::string> loaded_lora_names() const override { return lora_reg_.loaded_names(); }
    double lora_vram_gb() const override { return lora_reg_.total_vram_gb(); }

    std::unique_ptr<ISequenceState> create_sequence_state(int max_ctx = -1,
                                                          KVCodec kvc = KVCodec::FP8) override;

    void forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                 std::vector<float>& out_logits, bool return_all_logits = false) override;

    int32_t decode_step_greedy(int32_t token_id, ISequenceState& state) override;

    void decode_batch_greedy(const std::vector<int32_t>& tokens,
                             std::vector<ISequenceState*>& states,
                             std::vector<int32_t>& out_next_tokens) override;

    void destroy_decode_graphs() override;

    int max_spec_batch_size() const override { return (has_mtp_ && pp_size_ == 1) ? M5ScratchGPU::kMaxSpecBatch : 0; }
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

    double estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const override;

    std::vector<ComponentSensitivity> probe_component_kl_sensitivity(
        const RolloutBundle& bundle, Codec probe_codec = Codec::ROQ_QT20, int max_resp_tokens = 512) override;
    void distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                            int epochs = 3, float lr = 2.5e-3f) override;

    void free_all();

private:
    Mistral5Config cfg_;
    int tp_size_ = 1;
    int pp_size_ = 1;
    int max_ctx_ = 1048576;
    int max_prefill_chunk_ = 512;
    KVCodec kv_codec_ = KVCodec::FP8;
    bool has_mtp_ = false;
    bool has_host_staged_layers_ = false;
    bool calib_active_ = false;
    uint64_t calib_tokens_ = 0;
    std::vector<int> calib_moe_block_to_idx_; // [blocks.size()] -> 0..num_moe-1 or -1
    std::vector<float*> calib_h_Hz_;          // [num_moe] pinned mapped [L, L] (rank 0)
    std::vector<float*> calib_h_rcnt_;        // [num_moe] pinned mapped [E] (rank 0)
    std::vector<float*> calib_h_rwsq_;        // [num_moe] pinned mapped [E] (rank 0)
    std::vector<float*> calib_h_act_sq_[2];   // [tp][num_moe] pinned mapped [E, I_local]
    bool loaded_ = false;

    std::unique_ptr<RoqReader> kept_roq_reader_;
    std::unique_ptr<SafeTensorsDir> kept_st_ref_;

    // Pipeline stage partition metadata (used when pp_size_ > 1; tp_size_ == 1)
    int stage_block_start_[kMaxStages]{};
    int stage_block_end_[kMaxStages]{};
    std::vector<int> block_to_stage_;  // [blocks.size()] -> 0..pp_size_-1
    std::vector<int> gdp_owner_stage_; // [num_gdp] -> 0..pp_size_-1
    std::vector<int> dsa_owner_stage_; // [num_dsa] -> 0..pp_size_-1

    int active_ranks() const { return (pp_size_ > 1) ? pp_size_ : tp_size_; }
    int head_rank() const { return (pp_size_ > 1) ? (pp_size_ - 1) : 0; }

    M5RankState ranks_[kMaxStages];
    DualR9700Comm comm_;
    PipelineStageComm pp_comm_;
    DualRankRunner runner_;
    Mistral5VisionEncoder vision_;

    // Transient per-chunk multimodal injection state (active ONLY during multimodal prefill)
    const float*   mm_vis_embeds_[2]  = {nullptr, nullptr};
    const int32_t* mm_vis_tok_idx_[2] = {nullptr, nullptr};
    int            mm_vis_count_      = 0;
    const std::vector<float>*   mm_prompt_embeds_ = nullptr;
    const std::vector<int32_t>* mm_prompt_pos_    = nullptr;

    // Static HIP Graph cache for T=1 decode & T=K+1 verify (0 -> 1,048,576 ctx; mode 0=argmax, 1=topk_sumexp)
    hipGraphExec_t decode_graph_exec_[2][kMaxStages] = {};
    uint64_t decode_graph_state_id_[2] = {};
    int decode_graph_kv_cap_[2] = {};
    int decode_graph_ix_cap_[2] = {};
    const float* decode_graph_ix_ptr_[2] = {};

    hipGraphExec_t verify_graph_exec_[2][6][kMaxStages] = {};
    uint64_t verify_graph_state_id_[2][6] = {};
    int verify_graph_kv_cap_[2][6] = {};
    int verify_graph_ix_cap_[2][6] = {};
    const float* verify_graph_ix_ptr_[2][6] = {};

    hipGraphExec_t mtp_graph_exec_[2][8][kMaxStages] = {};
    uint64_t mtp_graph_state_id_[2][8] = {};
    int mtp_graph_kv_cap_[2][8] = {};
    int mtp_graph_ix_cap_[2][8] = {};
    const float* mtp_graph_ix_ptr_[2][8] = {};

    void load_roq_impl(const std::string& roq_path, int tp_size, int pp_size,
                       KVCodec kv_codec, int max_ctx, int max_prefill_chunk);

    void record_target_body_on_rank(int r, Mistral5SequenceState& st, int T, int pos_start,
                                    bool compute_logits, bool all_logits, bool argmax_only,
                                    bool commit_state, bool capture_gdp_snaps,
                                    const int32_t* d_pos_ptr, int sparse_ix_cap = 0,
                                    bool topk_mode = false, float topk_inv_temp = 1.0f);

    void run_linear(int r, const float* d_x, const DeviceMatrix& W, float* d_y,
                    int T, bool accumulate = false, float relu2_clamp = 0.0f);

    void run_moe_experts(int r, const M5MoeWeightsGPU& moe,
                         const float* d_z, const int32_t* d_topk_ids, const float* d_topk_w,
                         float* d_y_out, int T, int moe_idx = -1);

    void forward_chunk_impl(const std::vector<int32_t>& tokens, Mistral5SequenceState& st,
                            bool compute_logits, bool all_logits, bool argmax_only,
                            std::vector<float>* out_logits, std::vector<int32_t>* out_argmax,
                            bool commit_state = true, bool capture_gdp_snaps = false,
                            float topk_inv_temp = 0.0f, std::vector<TopKDist>* out_topk = nullptr,
                            float top_p = 0.95f);

    // Run 1-layer MTP head on `tokens` + `d_h_in` -> next hidden state & greedy or top-K draft distribution
    int32_t run_mtp_step(const std::vector<int32_t>& tokens, Mistral5SequenceState& st,
                         const float* d_h_in_r0, const float* d_h_in_r1,
                         bool use_mtp_h_out_as_in = false,
                         float topk_inv_temp = 0.0f, float top_p = 0.95f,
                         TopKDist* out_dist = nullptr);

    void restore_gdp_snap(Mistral5SequenceState& st, int snap_idx);

    struct M5DistillCapture {
        int p0 = 0;
        int T_resp = 0;
        std::vector<float*>* d_save_m = nullptr;
        std::vector<float*>* d_save_f = nullptr;
        std::vector<float*>* d_save_s = nullptr;
    };
    M5DistillCapture* distill_cap_ = nullptr;
    LoraRegistry lora_reg_;
};

} // namespace roq
