// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/engine_common.h"
#include "roq/format.h"
#include "roq/inkling2_config.h"
#include "roq/inkling2_kernels.h"
#include "roq/kernels.h"
#include "roq/model_registry.h"
#include "roq/runtime.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace roq {

struct Ink2ControllerGPU {
    uint16_t* d_down_f16   = nullptr; // [64, 2*H] FP16
    uint16_t* d_forget_f16 = nullptr; // [H, 64] FP16
    uint16_t* d_gain_f16   = nullptr; // [H, 64] FP16
};

struct Ink2LayerWeightsGPU {
    bool is_global = false;

    // AttnRes & RMSNorm weights (FP32)
    float* d_attn_res_q = nullptr; // nullptr for layer 0; [H] local, [3*H] global
    float* d_mlp_res_q  = nullptr; // [H]
    float* d_qkv_norms  = nullptr; // [H] local (shared), [3*H] global (q, k, v contiguous!)
    float* d_mlp_norm   = nullptr; // [H]

    // Projections (TP-sharded along heads; wo sharded along input heads)
    DeviceMatrix qgrs;             // [local_q * (128 + 128 + 16 + 1), H]
    DeviceMatrix wk;               // [local_kv * 128, H]
    DeviceMatrix wv;               // [local_kv * 128, H]
    DeviceMatrix wo;               // [H, local_q * 128]

    // Short convolutions (FP32 [C, 4]) + dynamic conv proj on global layers (FP16 [local_kv*4, H])
    float*    d_k_sconv      = nullptr; // [local_kv * 128, 4]
    float*    d_v_sconv      = nullptr; // [local_kv * 128, 4]
    float*    d_attn_sconv   = nullptr; // [H, 4]
    float*    d_mlp_sconv    = nullptr; // [H, 4]
    uint16_t* d_k_conv_proj  = nullptr; // global only: [local_kv * 4, H] FP16
    uint16_t* d_v_conv_proj  = nullptr; // global only: [local_kv * 4, H] FP16

    // Attention clip scales & relative positional bias
    float*  d_q_clip   = nullptr; // [local_q * 128] FP32
    float*  d_rel_clip = nullptr; // [local_q * 16] FP32
    __half* d_rel_bias = nullptr; // [1024, 16] FP16 (transposed from [16, 1024]!)

    // 128E MoE (EP-sharded across TP ranks: local_experts = E / tp)
    uint16_t*    d_router_w_bf16 = nullptr; // [E, H] BF16 (replicated)
    float*       d_router_bias   = nullptr; // [E] FP32 (replicated)
    DeviceMatrix w13_experts;               // [local_E, 2*I, H] (de-interleaved gate/up!)
    DeviceMatrix w2_experts;                // [local_E, H, I]
};

struct Ink2ScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;            // [1] for static HIP Graph capture

    // Residual / AttnRes / Loop state buffers
    float* d_p          = nullptr;       // [T, H]
    float* d_partial    = nullptr;       // [T, H]
    float* d_prelude    = nullptr;       // [T, H]
    float* d_blocks     = nullptr;       // [T, 4, H]
    float* d_bank0      = nullptr;       // [T, H]
    float* d_bank1      = nullptr;       // [T, H]
    float* d_msg_w      = nullptr;       // [48, T, 2]
    float* d_hm_norm    = nullptr;       // [T, 2*H] parallel loop_ctrl scratch
    float* d_zeta       = nullptr;       // [T, 64]  parallel loop_ctrl scratch
    float* d_ar         = nullptr;       // [3, T, H]
    float* d_norm       = nullptr;       // [3, T, H]
    float* d_x_rot      = nullptr;       // [3, T, max(H, Q)]

    // Attention scratch
    float*  d_qgrs      = nullptr;       // [T, local_qgrs_stride]
    float*  d_k_raw     = nullptr;       // [T, local_kv * 128]
    float*  d_v_raw     = nullptr;       // [T, local_kv * 128]
    float*  d_k_conv    = nullptr;       // [T, local_kv * 128]
    float*  d_v_conv    = nullptr;       // [T, local_kv * 128]
    float*  d_k_dyn     = nullptr;       // [T, local_kv * 4]
    float*  d_v_dyn     = nullptr;       // [T, local_kv * 4]
    __half* d_q_f16     = nullptr;       // [T, local_q * 128]
    __half* d_r_f16     = nullptr;       // [T, local_q * 16]
    float*  d_attn_split = nullptr;      // [4 * 16 * local_q * 130]
    float*  d_attn_out  = nullptr;       // [T, local_q * 128]
    float*  d_dense_out = nullptr;       // [T, H]

    // MoE scratch
    float*   d_router_logits = nullptr;  // [T, E]
    int32_t* d_topk_ids      = nullptr;  // [T, top_k]
    float*   d_topk_w        = nullptr;  // [T, top_k]
    float*   d_moe_act       = nullptr;  // [T * top_k, I]

    // LM head & argmax
    float*   d_logits     = nullptr;     // [T_logits_max, V_local]
    int      logits_rows_max = 0;
    float*   d_argmax_s_val = nullptr;   // [256] argmax stage-1 scratch
    int32_t* d_argmax_s_idx = nullptr;   // [256]
    float*   d_argmax_val   = nullptr;   // [64]
    int32_t* d_argmax_idx   = nullptr;   // [64]
    TopKScratchGPU topk_sc;              // 1 KB/GPU for graphed GPU top-64 + sumexp sampling

    // Continuous-batching pointer tables (max_batch = 64)
    static constexpr int kMaxBatch = 64;
    float**   d_batch_hist_k    = nullptr; // [48 * 64]
    float**   d_batch_hist_v    = nullptr; // [48 * 64]
    float**   d_batch_hist_attn = nullptr; // [48 * 64]
    float**   d_batch_hist_mlp  = nullptr; // [48 * 64]
    uint8_t** d_batch_k_data    = nullptr; // [48 * 64]
    uint8_t** d_batch_v_data    = nullptr; // [48 * 64]
    __half**  d_batch_k_scale   = nullptr; // [48 * 64]
    __half**  d_batch_v_scale   = nullptr; // [48 * 64]
    int32_t*  d_batch_ring_caps = nullptr; // [48 * 64]
    int32_t*  d_batch_pos       = nullptr; // [64]

    void allocate(const Inkling2Config& cfg, int tp_size, int max_tok, int dev);
    void free_all(int dev);
};

struct Ink2RankState {
    int device_id = 0;
    hipStream_t stream = nullptr;
    DeviceCodebooks codebooks;

    DeviceMatrix tok_emb;                  // [vocab_size, H]
    float* d_embed_norm = nullptr;         // [H]
    float* d_output_res_q = nullptr;       // [H]
    float* d_output_norm = nullptr;        // [H]
    float* d_all_loop_msg_q = nullptr;     // [48, H]
    DeviceMatrix lm_head;                  // [V_local, H] (slices unpadded_vocab_size!)
    int vocab_start = 0;
    int vocab_count = 0;

    int local_q_heads = 24;
    int local_kv_heads = 8;
    int expert_start = 0;
    int local_experts = 128;

    Ink2ControllerGPU loop_ctrls[12][4];   // [core_layer 0..11][role 0=q,1=k,2=v,3=mlp]
    std::vector<Ink2LayerWeightsGPU> layers;
    Ink2ScratchGPU scratch;
    size_t vram_bytes = 0;

    void free_all();
};

class Inkling2SequenceState : public ISequenceState {
public:
    uint64_t state_id = 0;
    int tp_size = 1;
    int cur_pos = 0;
    int max_ctx = 1048576;
    int kv_capacity = 0;
    KVCodec kv_codec = KVCodec::FP8;
    int num_visits = 48;
    int local_kv_heads = 8;
    int hidden_size = 2304;
    int swa_ring_cap = 3072; // 1024 + 2048 prefill chunk

    struct PerRank {
        std::vector<Ink2KVCacheVisit> kv;   // [48] (40 fixed SWA ring + 8 dynamic global)
        float* d_conv_hist = nullptr;       // Contiguous [48 * (6*kv_dim + 6*H)] FP32
        size_t conv_visit_stride = 0;       // in floats
        size_t conv_off_k = 0;
        size_t conv_off_v = 0;
        size_t conv_off_attn = 0;
        size_t conv_off_mlp = 0;
    };
    PerRank ranks[2];

    Inkling2SequenceState() = default;
    ~Inkling2SequenceState() override { free_all(); }

    void init(const Inkling2Config& cfg, int tp, int max_context, KVCodec kvc,
              int prefill_chunk = 2048);
    bool ensure_capacity(int needed_tokens) override;
    void reset_state() override;
    void debug_populate_to_pos(int pos) override;
    void free_all();

    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override { return kv_capacity; }
    KVCodec get_kv_codec() const override { return kv_codec; }
};

class Inkling2Engine : public IModelEngine {
public:
    Inkling2Engine() = default;
    ~Inkling2Engine() override { shutdown(); }

    void load_roq(const std::string& roq_path, int tp_size = 2,
                  KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                  int max_prefill_chunk = 2048) override;

    void load_bf16_reference(const std::string& model_dir, int tp_size = 2,
                             int max_ctx = 4096, int max_prefill_chunk = 256) override;

    void shutdown();

    const Inkling2Config& config() const { return cfg_; }
    ModelMetadata metadata() const override;
    int tp_size() const override { return tp_size_; }
    bool has_mtp() const override { return false; }
    bool has_vision() const override { return false; }
    double vram_used_gb() const override;

    std::unique_ptr<ISequenceState> create_sequence_state(int max_ctx = -1,
                                                          KVCodec kvc = KVCodec::FP8) override;

    void forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                 std::vector<float>& out_logits, bool return_all_logits = false) override;

    int32_t decode_step_greedy(int32_t token_id, ISequenceState& state) override;

    void decode_batch_greedy(const std::vector<int32_t>& tokens,
                             std::vector<ISequenceState*>& states,
                             std::vector<int32_t>& out_next_tokens) override;

    void destroy_decode_graphs() override;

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

private:
    Inkling2Config cfg_;
    int tp_size_ = 2;

    struct Ink2DistillCapture {
        int p0 = 0;
        int T_resp = 0;
        std::vector<float*>* d_save_o = nullptr;
        float* d_logits_raw = nullptr;
    };
    Ink2DistillCapture* distill_cap_ = nullptr;
    KVCodec kv_codec_ = KVCodec::FP8;
    int max_ctx_ = 1048576;
    int max_prefill_chunk_ = 2048;
    bool loaded_ = false;
    bool p2p_ready_ = false;
    bool graph_enabled_ = false;

    Ink2RankState ranks_[2];
    DualR9700Comm comm_;

    // Static HIP Graph for 1-token greedy & stochastic decode
    hipGraphExec_t decode_graph_exec_[2] = {nullptr, nullptr};
    uint64_t decode_graph_state_id_ = 0;
    int decode_graph_kv_cap_ = 0;

    hipGraphExec_t decode_sample_graph_exec_[2] = {nullptr, nullptr};
    uint64_t decode_sample_graph_state_id_ = 0;
    int decode_sample_graph_kv_cap_ = 0;

    void init_ranks_and_p2p();
    void allreduce_sum(float* d_buf_r0, float* d_buf_r1, int count);
    void run_linear(int r, const float* d_x_raw, const DeviceMatrix& W, float* d_y,
                    int M, bool accumulate = false, float* d_x_rot_buf = nullptr);
    void record_rank_step(int r, Inkling2SequenceState& state, int T, int pos0,
                          bool compute_logits, bool all_logits, bool greedy_argmax,
                          const int32_t* d_pos_ptr, bool topk_mode = false);
    int32_t decode_step_sample(int32_t token_id, Inkling2SequenceState& state,
                               float temperature, float top_p, std::mt19937& rng);
    void forward_chunk(const std::vector<int32_t>& tokens, Inkling2SequenceState& state,
                       bool compute_logits, bool all_logits,
                       std::vector<float>* out_logits, int32_t* out_greedy_tok,
                       bool capture_graph = false);
};

} // namespace roq
