// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/engine_common.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/lfm_config.h"
#include "roq/lfm_kernels.h"
#include "roq/lfm_multimodal.h"
#include "roq/model_registry.h"
#include "roq/runtime.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace roq {

struct LfmLayerWeightsGPU {
    LfmLayerKind kind = LfmLayerKind::CONV;
    bool         is_moe = false;
    bool         has_sandwich = false;
    bool         has_attn_gate = false;
    float        rope_theta = 1000000.0f;
    int          rope_angles = 64;

    float* d_op_norm       = nullptr; // [H]
    float* d_post_op_norm  = nullptr; // [H] (LFM3 sandwich norm)
    float* d_ffn_norm      = nullptr; // [H]
    float* d_post_ffn_norm = nullptr; // [H] (LFM3 sandwich norm)

    // ShortConv weights (when kind == CONV)
    DeviceMatrix conv_in_proj;        // [3 * H_local, H] (sharded B, C, x slices per rank)
    float*       d_conv_w  = nullptr; // [H_local, K]
    float*       d_conv_b  = nullptr; // [H_local] optional
    DeviceMatrix conv_out_proj;       // [H, H_local]

    // Attention weights (when kind != CONV)
    DeviceMatrix q_proj, k_proj, v_proj; // [local_q*hd, H], [local_kv*hd, H], [local_kv*hd, H]
    DeviceMatrix qkv_fused;              // optional fused [(local_q + 2*local_kv)*hd, H]
    bool         has_fused_qkv = false;
    float*       d_q_norm = nullptr;     // [hd]
    float*       d_k_norm = nullptr;     // [hd]
    DeviceMatrix gate_proj;              // [local_q, H] (BF16, LFM3 only)
    DeviceMatrix o_proj;                 // [H, local_q*hd]

    // Dense SwiGLU FFN (when !is_moe)
    DeviceMatrix mlp_gate_up;            // [2 * I_local, H] (fused when w1 & w3 share codec)
    bool         split_mlp_gu = false;
    DeviceMatrix mlp_w1, mlp_w3;
    DeviceMatrix mlp_w2;                 // [H, I_local]

    // Sparse MoE FFN (LFM2-MoE: LFM2.5-8B-A1B, LFM2.5-24B-A2B, LFM2-8B-A1B)
    DeviceMatrix moe_router;             // [E, H] BF16
    float*       d_expert_bias = nullptr;// [E] FP32
    DeviceMatrix moe_gate_up;            // [E, 2 * I_moe_local, H]
    DeviceMatrix moe_down;               // [E, H, I_moe_local]
};

struct LfmScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens      = nullptr;
    int32_t* d_pos         = nullptr; // [1] for static HIP Graph capture
    float*   d_res         = nullptr; // [T, H]
    float*   d_norm        = nullptr; // [T, H]
    float*   d_x_rot       = nullptr; // [T, max(H, I_local, 3*H_local)]
    float*   d_bcx         = nullptr; // [T, max(3*H_local, (local_q + 2*local_kv)*hd)]
    float*   d_op_mid      = nullptr; // [T, max(H_local, local_q*hd)]
    float*   d_attn_gate   = nullptr; // [T, local_q]
    float*   d_attn_split  = nullptr; // [local_q * 32 * (hd + 2)]
    float*   d_sub_out     = nullptr; // [T, H]
    float*   d_mlp_gu      = nullptr; // [T, 2 * I_local]
    float*   d_mlp_act     = nullptr; // [T, max(I_local, top_k * I_moe_local)]

    // MoE scratch (allocated only when cfg.is_moe)
    float*   d_moe_logits  = nullptr; // [T, E]
    int32_t* d_topk_idx    = nullptr; // [T, top_k]
    float*   d_topk_w      = nullptr; // [T, top_k]

    // LM head + argmax + graphed Top-64 sampling scratch
    float*   d_logits      = nullptr; // [logits_rows_max, V_local]
    int      logits_rows_max = 0;
    float*   d_lm_blk_vals = nullptr;
    int32_t* d_lm_blk_idx  = nullptr;
    float*   d_argmax_val  = nullptr;
    int32_t* d_argmax_idx  = nullptr;
    TopKScratchGPU topk_sc;

    static constexpr int kMaxBatch = 64;
    uint8_t** d_b_k       = nullptr;
    uint8_t** d_b_v       = nullptr;
    __half**  d_b_ks      = nullptr;
    __half**  d_b_vs      = nullptr;
    float**   d_b_conv_st = nullptr;
    int32_t*  d_b_pos     = nullptr;
    int32_t*  d_b_cap     = nullptr;

    void allocate(const LfmConfig& cfg, int tp, int max_tok, int dev);
    void free_all(int dev);
};

struct LfmRankState {
    int device_id = 0;
    hipStream_t stream = nullptr;
    DeviceCodebooks codebooks;
    DeviceMatrix tok_emb;             // [V, H]
    float* d_final_norm = nullptr;    // [H]
    DeviceMatrix lm_head;             // [V_local, H]
    int vocab_start = 0;
    int vocab_count = 0;
    std::vector<LfmLayerWeightsGPU> layers;
    LfmScratchGPU scratch;
    size_t vram_bytes = 0;

    void free_all();
};

struct LfmSequenceState : public ISequenceState {
    uint64_t state_id = 0;
    int tp_size = 1;
    int num_layers = 24;
    int hidden_local = 2048;
    int conv_L_cache = 7;
    int cur_pos = 0;
    int max_ctx = 1048576;
    int kv_capacity = 16384;
    KVCodec kv_codec = KVCodec::FP8;
    std::vector<LfmLayerKind> layer_types;

    struct PerRank {
        std::vector<LfmLayerKVCache> kv;          // allocated for FULL_ATTENTION and SLIDING_ATTENTION layers
        std::vector<float*>          conv_states; // [H_local, K-1] allocated for CONV layers
    };
    PerRank ranks[2];

    // Lightweight host-RAM recurrent checkpoint for exact multi-turn prefix cache reuse (0 VRAM!)
    struct ConvCheckpoint {
        int pos = -1;
        std::vector<std::vector<float>> rank_conv[2]; // per rank, per conv layer
    };
    std::vector<ConvCheckpoint> checkpoints;

    void allocate(const LfmConfig& cfg, int tp, int max_ctx_tokens, KVCodec kvc, int prefill_chunk = 2048);
    void reset_state() override;
    bool truncate_to(int new_pos) override;
    int best_reusable_prefix(int lcp, bool want_mtp) const override;
    bool needs_prefill_checkpoint() const override { return true; }
    void save_checkpoint() override;
    bool ensure_capacity(int needed_tokens) override;
    void free_all();
    ~LfmSequenceState() override { free_all(); }

    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override { return kv_capacity; }
    KVCodec get_kv_codec() const override { return kv_codec; }
    void debug_populate_to_pos(int pos) override;
};

class LfmEngine : public IModelEngine {
public:
    explicit LfmEngine(bool default_is_lfm3 = true) : default_is_lfm3_(default_is_lfm3) {}
    ~LfmEngine() override { free_all(); }

    void load_roq(const std::string& roq_path, int tp_size = 1,
                  KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                  int max_prefill_chunk = 2048) override;
    void load_bf16_reference(const std::string& model_dir, int tp_size = 1,
                             int max_ctx = 4096, int max_prefill_chunk = 256) override;
    void free_all();

    ModelMetadata metadata() const override;
    int tp_size() const override { return tp_size_; }
    bool has_mtp() const override { return false; }
    bool has_vision() const override { return lfm3_vision_.is_loaded() || siglip2_vision_.is_loaded(); }
    bool has_audio() const override { return lfm3_audio_.is_loaded(); }
    bool supports_audio_output() const override { return lfm3_speech_.is_loaded() && lfm3_speech_.has_codec(); }
    bool supports_native_video() const override { return lfm3_vision_.is_loaded(); }
    bool attach_vision_from_dir(const std::string& model_dir) override;

    std::string image_placeholder_text() const override {
        return cfg_.is_lfm3 ? "<|vision_start|><|image|><|vision_end|>" : "<image>";
    }
    std::string video_placeholder_text() const override {
        return cfg_.is_lfm3 ? "<|vision_start|><|video|><|vision_end|>" : image_placeholder_text();
    }
    std::string audio_placeholder_text() const override {
        return "<|vision_start|><|audio|><|vision_end|>";
    }
    ImageSpec vision_image_spec() const override {
        if (cfg_.is_lfm3) return {65536, 1024 * 1024, 32, 0, true};
        return {65536, 512 * 512, 32, 512, true};
    }
    AudioSpec audio_spec() const override { return {16000, 1, 300.0}; }
    VideoSpec video_spec() const override { return {16, 2.0, 600.0, {16384, 512 * 512, 32, 0, true}}; }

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

    std::vector<int32_t> generate_omni(const std::vector<int32_t>& prompt_ids,
                                       const std::vector<RgbImage>& images,
                                       const std::vector<VideoClip>& videos,
                                       const std::vector<AudioClip>& audios,
                                       int max_new_tokens,
                                       float temperature = 0.0f,
                                       float top_p = 0.95f,
                                       bool use_mtp = false,
                                       int mtp_steps = 3,
                                       std::function<void(int32_t)> on_token = nullptr,
                                       GenMetrics* out_metrics = nullptr,
                                       bool want_audio_out = false,
                                       AudioClip* out_audio = nullptr) override;

private:
    bool is_suppressed_text_token(int32_t tok) const;
    void run_linear(int r, const float* d_x, const DeviceMatrix& W, float* d_y, int T, bool accumulate = false);
    void run_layer_rank(int r, int i, LfmSequenceState& st, int T, int start_pos, const int32_t* d_pos_ptr,
                        bool is_decode_single);
    void forward_chunk(const std::vector<int32_t>& tokens, LfmSequenceState& st,
                       std::vector<float>* out_logits, bool return_all_logits,
                       int32_t* out_greedy_tok = nullptr,
                       const float* h_override_embed = nullptr);
    void launch_decode_body_rank(int r, LfmSequenceState& st, int pos_static, const int32_t* d_pos_ptr,
                                 bool topk_mode = false);
    void capture_decode_graphs(LfmSequenceState& st);
    void capture_decode_sample_graphs(LfmSequenceState& st);
    int32_t decode_step_sample(int32_t token_id, LfmSequenceState& st,
                               float temperature, float top_p, std::mt19937& rng);

    bool default_is_lfm3_ = true;
    LfmConfig cfg_;
    int tp_size_ = 1;
    int max_ctx_ = 1048576;
    int max_prefill_chunk_ = 2048;
    KVCodec kv_codec_ = KVCodec::FP8;
    bool loaded_ = false;
    LfmRankState ranks_[2];
    DualR9700Comm comm_;
    DualRankRunner runner_;

    // Multimodal encoders & speech decoder (resident on GPU 0)
    Lfm3VisionEncoder   lfm3_vision_;
    Lfm3AudioEncoder    lfm3_audio_;
    Lfm3SpeechDecoder   lfm3_speech_;
    Siglip2VisionEncoder siglip2_vision_;

    // Transient multimodal injection state during chunked prefill
    const std::vector<float>*   mm_prompt_embeds_ = nullptr;
    const std::vector<int32_t>* mm_prompt_pos_    = nullptr;

    hipGraphExec_t decode_graph_exec_[2] = {nullptr, nullptr};
    uint64_t decode_graph_state_id_ = 0;
    int decode_graph_kv_cap_ = 0;

    hipGraphExec_t decode_sample_graph_exec_[2] = {nullptr, nullptr};
    uint64_t decode_sample_graph_state_id_ = 0;
    int decode_sample_graph_kv_cap_ = 0;

    LoraRegistry lora_reg_;
};

} // namespace roq
