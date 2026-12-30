// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/engine_common.h"
#include "roq/format.h"
#include "roq/hy_v4_flash_config.h"
#include "roq/hy_v4_flash_kernels.h"
#include "roq/kernels.h"
#include "roq/model_registry.h"
#include "roq/multimodal_vision.h"
#include "roq/runtime.h"
#include "roq/safetensors.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace roq {

// Zero-VRAM mmap'd Engram N-Gram table (supports native BF16+FP8-roundtrip, lossless FP8-E4M3, and ROQ-MXFP4!)
struct Hy4EngramHostTable {
    int     layer_idx = -1;            // 0-based: {1, 11, 21, 31}
    int     layer_id_1based = -1;      // 1-based: {2, 12, 22, 32}
    int64_t num_embeddings = 0;
    int     num_heads = 16;
    int     head_dim = 96;
    int     ngram_size = 3;
    int     heads_per_ngram = 8;
    int32_t pad_id = 120002;
    int     storage_mode = 0;          // 0=native BF16 (with FP8-E4M3 round-trip), 1=row-FP8+scale(98B), 2=row-FP4+UE8M0(51B)
    const uint8_t* h_data = nullptr;   // non-owning mmap pointer into SafeTensors or RoqReader

    std::vector<int32_t> lookup_table; // [120818] normalized token vocab map
    std::vector<int64_t> multipliers;  // [3] exact NumPy PCG64 multipliers
    std::vector<int64_t> head_vocab_sizes; // [16]
    std::vector<int64_t> head_offsets;     // [16]

    // Lookup and dequantize `T` tokens given shifted n-gram token IDs [T * ngram_size] -> float[T * 16 * 96]
    void lookup_rows(const int32_t* ngram_tok_ids, int T, float* out_fp32) const;
};

struct Hy4EngramWeightsGPU {
    bool         present = false;
    int          engram_slot = -1;        // 0..3
    float*       d_head_norms = nullptr;  // [16, 96] FP32
    DeviceMatrix value_proj;              // [3072, 1536]
    float*       d_value_bias = nullptr;  // [3072] FP32
    DeviceMatrix key_projs_cat;           // [4 * 3072 = 12288, 1536] (concatenated key_projs[0..3]!)
    float*       d_key_bias_cat = nullptr;// [4 * 3072 = 12288] FP32
    float*       d_norm_key = nullptr;    // [4, 3072] FP32
    float*       d_norm_query = nullptr;  // [4, 3072] FP32
    float*       d_pre_gamma = nullptr;   // [3072] FP32
    float*       d_hc_scales = nullptr;   // [4, 3072] FP32
};

struct Hy4LayerWeightsGPU {
    int  layer_id = 0;
    bool is_swa = false;
    bool is_moe = false;
    int  dsa_slot = -1;
    int  swa_slot = -1;
    int  local_heads = 0; // 16 (DSA TP=2) or 32 (SWA TP=2)

    // Engram (layers 1, 11, 21, 31)
    Hy4EngramWeightsGPU engram;

    // Identity Hyper-Connections (FP32 exact)
    float* d_hc_attn_fn    = nullptr; // [8, 12288]
    float* d_hc_attn_base  = nullptr; // [8]
    float* d_hc_attn_scale = nullptr; // [2]
    float* d_hc_mlp_fn     = nullptr; // [8, 12288]
    float* d_hc_mlp_base   = nullptr; // [8]
    float* d_hc_mlp_scale  = nullptr; // [2]

    // Hybrid Gated MLA Attention
    float*       d_input_norm     = nullptr; // [3072]
    float*       d_post_attn_norm = nullptr; // [3072] (sandwich norm: post_proj_norm)
    float*       d_q_a_norm       = nullptr; // [1024]
    float*       d_kv_a_norm      = nullptr; // [512]
    float*       d_sinks          = nullptr; // [local_heads] FP32

    DeviceMatrix q_a_proj;                   // [1024, 3072] (replicated)
    DeviceMatrix q_b_proj;                   // [local_heads * 256, 1024] (TP-col)
    DeviceMatrix kv_a_proj;                  // [576, 3072] (replicated)
    // Absorbed MLA split of kv_b_proj (TP-col by head!):
    //   w_uk_t: [local_heads, 512, 192] (BF16 or per-32 FP8+UE8M0)
    //   w_uv:   [local_heads, 256, 512] (BF16 or per-32 FP8+UE8M0)
    void*        d_w_uk_t = nullptr;
    void*        d_w_uv   = nullptr;
    Codec        kv_b_codec = Codec::BF16;
    DeviceMatrix gate_proj;                  // [local_heads * 256, 3072] (TP-col, linear_gate)
    DeviceMatrix o_proj;                     // [3072, local_heads * 256] (TP-row)

    // Compressed Lightning Indexer (12 DSA layers only, replicated across ranks!)
    DeviceMatrix ix_wq_b;                    // [2048, 1024]
    DeviceMatrix ix_wk;                      // [128, 3072]
    float*       d_ix_tok_k_norm = nullptr;  // [128] FP32
    float*       d_ix_w_val      = nullptr;  // [128, 128] FP32
    float*       d_ix_w_gate     = nullptr;  // [128, 128] FP32
    float*       d_ix_pos_bias   = nullptr;  // [4, 128] FP32
    float*       d_ix_key_norm   = nullptr;  // [128] FP32
    DeviceMatrix ix_head_w_proj;             // [16, 3072]

    // FFN / LatentMoE
    float*       d_post_attn_ln  = nullptr;  // [3072] (post_attention_layernorm)
    float*       d_post_mlp_norm = nullptr;  // [3072] (post_fc2_norm on L0, combine_output_norm on L1..41)

    // Dense MLP (Layer 0)
    DeviceMatrix dense_gate;                 // [I_local, 3072] (TP-col)
    DeviceMatrix dense_up;                   // [I_local, 3072] (TP-col)
    DeviceMatrix dense_down;                 // [3072, I_local] (TP-row)

    // Sparse LatentMoE (Layers 1..41)
    DeviceMatrix router_gate;                // [512, 3072] (FP32 or BF16)
    float*       d_router_bias = nullptr;    // [512] FP32
    DeviceMatrix pre_expert_proj;            // [1536, 3072] (routed_expert_down_proj, replicated)
    DeviceMatrix post_expert_proj;           // [3072, 1536] (routed_expert_up_proj, replicated)
    DeviceMatrix shared_gate;                // [I_shared_local, 3072] (TP-col)
    DeviceMatrix shared_up;                  // [I_shared_local, 3072] (TP-col)
    DeviceMatrix shared_down;                // [3072, I_shared_local] (TP-row)

    // Routed Experts (EP/TP-split: rank 0 owns [0..255], rank 1 owns [256..511])
    // Mode A (ROQ v4): packed [local_E, 3072, 1536] + [local_E, 1536, 1536] in VRAM or GTT
    DeviceMatrix experts_w13;
    DeviceMatrix experts_w2;
    bool         experts_from_pool = false;

    // Mode B (Host-mmap active-expert staging for --bf16-ref 440GB SafeTensors!)
    bool            is_bf16_staged = false;
    const uint16_t* h_bf16_w13_src = nullptr; // non-owning mmap pointer [512, 3072, 1536]
    const uint16_t* h_bf16_w2_src  = nullptr; // non-owning mmap pointer [512, 1536, 1536]
};

struct Hy4ScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens      = nullptr; // [T]
    int32_t* d_pos         = nullptr; // [1] dynamic decode pos for Static HIP Graph
    int32_t* d_pos3        = nullptr; // [3, T] 3D MRoPE positions for multimodal prefill
    float*   d_hc_streams  = nullptr; // [T, 4, 3072]
    float*   d_hc_post     = nullptr; // [T, 4]
    float*   d_x_sub       = nullptr; // [T, 3072]
    float*   d_sub_out     = nullptr; // [T, 3072]

    // Engram scratch
    float*   d_engram_raw  = nullptr; // [T, 1536]
    float*   d_engram_norm = nullptr; // [T, 1536]
    float*   d_engram_keys = nullptr; // [T, 12288]
    float*   d_engram_val  = nullptr; // [T, 3072]
    uint8_t* d_ple_mask    = nullptr; // [T]
    // Graph-safe pre-uploaded T=1 Engram buffers (4 slots)
    float*   d_engram_t1_slots[4] = {nullptr, nullptr, nullptr, nullptr};
    float*   h_engram_pin  = nullptr; // pinned host [4, T, 1536]

    // Attention + Indexer scratch (sized for max local_heads = 64 on TP=1, 32 on TP=2)
    float*   d_q_resid     = nullptr; // [T, 1024]
    float*   d_q_full      = nullptr; // [T, max_loc_h * 256]
    float*   d_q_nope      = nullptr; // [T, max_loc_h * 192]
    float*   d_q_rot       = nullptr; // [T, max_loc_h * 64]
    float*   d_q_abs       = nullptr; // [T, max_loc_h * 512]
    float*   d_kv_raw      = nullptr; // [T, 576]
    float*   d_ckv         = nullptr; // [T, 512]
    float*   d_krot        = nullptr; // [T, 64]
    float*   d_gate        = nullptr; // [T, max_loc_h * 256]
    float*   d_o_lat       = nullptr; // [T, max_loc_h * 512]
    float*   d_attn_out    = nullptr; // [T, max_loc_h * 256]
    float*   d_mla_split   = nullptr; // [max_loc_h, 8, 514]

    // Compressed Indexer scratch
    float*   d_ix_q        = nullptr; // [T, 16 * 128]
    float*   d_ix_k        = nullptr; // [T, 128]
    float*   d_ix_w        = nullptr; // [T, 16]
    float*   d_ix_scores   = nullptr; // [T, ix_scores_cap] (dynamically grown)
    int      ix_scores_rows = 0;
    int      ix_scores_cap  = 0;
    int32_t* d_topk_tokens = nullptr; // [T, 2048]

    // Dense + LatentMoE scratch
    float*   d_dense_g     = nullptr; // [T, I_dense_local]
    float*   d_dense_u     = nullptr; // [T, I_dense_local]
    float*   d_router_sc   = nullptr; // [T, 512]
    int32_t* d_router_ids  = nullptr; // [T, 16]
    float*   d_router_w    = nullptr; // [T, 16]
    float*   d_routed_in   = nullptr; // [T, 1536]
    float*   d_routed_out  = nullptr; // [T, 1536]
    float*   d_moe_mid     = nullptr; // [T * 16, 1536]
    float*   d_shared_out  = nullptr; // [T, 3072]

    // BF16 active-expert staging (for --bf16-ref mode only)
    static constexpr int kMaxStageExperts = 64;
    uint16_t* d_st_w13     = nullptr; // [kMaxStageExperts, 3072, 1536]
    uint16_t* d_st_w2      = nullptr; // [kMaxStageExperts, 1536, 1536]
    int32_t*  d_st_remap   = nullptr; // [T, 16]
    uint8_t*  h_st_pin     = nullptr; // pinned host bounce buffer
    size_t    h_st_pin_cap = 0;

    // LM Head & Argmax / Top-K
    float*   d_logits      = nullptr; // [logits_rows_max, V_local]
    int      logits_rows_max = 0;
    float*   d_lm_blk_vals = nullptr;
    int32_t* d_lm_blk_idx  = nullptr;
    float*   d_argmax_val  = nullptr;
    int32_t* d_argmax_idx  = nullptr;
    TopKScratchGPU topk_sc;

    void allocate(const HyV4FlashConfig& cfg, int tp, int max_tok, bool need_bf16_staging, int dev);
    void ensure_ix_scores(int rows, int max_groups, int dev);
    void free_all(int dev);
};

struct Hy4RankState {
    int device_id = 0;
    hipStream_t stream = nullptr;

    DeviceMatrix tok_emb;             // [120832, 3072]
    float*       d_hc_head_fn    = nullptr; // [4, 12288] FP32
    float*       d_hc_head_base  = nullptr; // [4] FP32
    float*       d_hc_head_scale = nullptr; // [1] FP32
    float*       d_final_norm    = nullptr; // [3072] FP32
    DeviceMatrix lm_head;             // [V_local, 3072] (TP-col, 128-row aligned)
    int vocab_start = 0;
    int vocab_count = 0;

    std::vector<Hy4LayerWeightsGPU> layers;
    Hy4ScratchGPU scratch;
    void*  d_gtt_pool = nullptr;
    size_t vram_bytes = 0;
    size_t gtt_bytes  = 0;

    void free_all();
};

// 27-Layer SigLIP2-adapted ViT Vision Tower (`vit.*` -> `vit.perceive.*`)
class Hy4VisionEncoder {
public:
    Hy4VisionEncoder() = default;
    ~Hy4VisionEncoder() { free_all(); }

    bool load_from_roq(const RoqReader& reader, const HyV4FlashConfig& cfg, int device_id = 0);
    bool load_from_safetensors(const SafeTensorsDir& st, const HyV4FlashConfig& cfg,
                               int device_id = 0, bool quantize_fp8m = true);
    void free_all();

    bool is_loaded() const { return loaded_; }
    size_t vram_bytes() const { return vram_bytes_; }

    // Encode 1 image (T=1) or video frames (T>=1) -> [T * mh * (mw + 1), 3072] FP32 + grid (t, gh, gw)
    void encode_frames(const std::vector<RgbImage>& frames,
                       const DeviceCodebooks& cb,
                       std::vector<float>& out_embeds,
                       int& out_t, int& out_gh, int& out_gw,
                       hipStream_t stream = 0) const;

private:
    struct BlockGPU {
        float *d_ln1_w = nullptr, *d_ln1_b = nullptr;
        DeviceMatrix q_w, k_w, v_w, o_w;
        float *d_q_b = nullptr, *d_k_b = nullptr, *d_v_b = nullptr, *d_o_b = nullptr;
        float *d_ln2_w = nullptr, *d_ln2_b = nullptr;
        DeviceMatrix fc1_w, fc2_w;
        float *d_fc1_b = nullptr, *d_fc2_b = nullptr;
    };

    bool loaded_ = false;
    int  device_id_ = 0;
    size_t vram_bytes_ = 0;
    HyV4FlashConfig cfg_;

    DeviceMatrix patch_embed_;       // [1152, 3*16*16=768] BF16
    float* d_patch_bias_   = nullptr;// [1152] FP32
    float* d_pos_embed_    = nullptr;// [16385, 1152] FP32
    std::vector<BlockGPU> blocks_;   // [27]
    float* d_perc_norm_    = nullptr;// [1152] FP32
    DeviceMatrix perc_conv_;         // [4608, 4608] (from [4608, 1152, 2, 2] unfolded)
    float* d_perc_b0_      = nullptr;// [4608] FP32
    DeviceMatrix perc_out_;          // [3072, 4608] (from [3072, 4608, 1, 1])
    float* d_perc_b2_      = nullptr;// [3072] FP32
    float* d_img_newline_  = nullptr;// [3072] FP32
};

struct HyV4FlashSequenceState : public ISequenceState {
    int tp_size = 2;
    int num_dsa = 12;
    int num_swa = 30;
    int cur_pos = 0;
    int rope_delta = 0; // offset for incremental 3D MRoPE decode after vision prompts
    int max_ctx = 1048576;
    int kv_capacity = 16384;
    KVCodec kv_codec = KVCodec::FP8;
    int kv_lora_rank = 512;
    int rope_dim = 64;
    int sliding_window = 512;
    int index_head_dim = 128;
    int index_kpool = 4;

    // Raw token ID history for exact Engram n-gram hashing across prefill & decode!
    std::vector<int32_t> tok_history;

    struct PerRank {
        std::vector<Hy4LatentKVCache> swa_kv;  // [30] fixed 512-slot ring
        std::vector<Hy4LatentKVCache> dsa_kv;  // [12] dynamic 16K..1M
        std::vector<Hy4IndexerKCache> ix_k;    // [12] dynamic 4K..262K groups
    };
    PerRank ranks[2];

    void allocate(const HyV4FlashConfig& cfg, int tp, int max_ctx_tokens, KVCodec kvc);
    void reset_state() override;
    bool ensure_capacity(int needed_tokens) override;
    void free_all();
    ~HyV4FlashSequenceState() override { free_all(); }

    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override { return kv_capacity; }
    KVCodec get_kv_codec() const override { return kv_codec; }
    int best_reusable_prefix(int lcp, bool /*want_mtp*/) const override {
        int p = std::min(lcp, cur_pos) & ~3;
        if (p <= 0 || (cur_pos - p) > 512) return 0;
        return p;
    }
    bool truncate_to(int new_pos) override {
        if (new_pos == cur_pos) return true;
        if ((new_pos & 3) != 0 || new_pos < 0 || new_pos > cur_pos || (cur_pos - new_pos) > 512) return false;
        cur_pos = new_pos;
        if (static_cast<int>(tok_history.size()) > new_pos) tok_history.resize(new_pos);
        return true;
    }
    void debug_populate_to_pos(int pos) override;
};

class HyV4FlashEngine : public IModelEngine {
public:
    HyV4FlashEngine() = default;
    ~HyV4FlashEngine() override { free_all(); }

    void load_roq(const std::string& roq_path, int tp_size = 2,
                  KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                  int max_prefill_chunk = 512) override;
    void load_bf16_reference(const std::string& model_dir, int tp_size = 2,
                             int max_ctx = 4096, int max_prefill_chunk = 256) override;
    void free_all();

    ModelMetadata metadata() const override;
    int tp_size() const override { return tp_size_; }
    bool has_mtp() const override { return false; }
    bool has_vision() const override { return vision_.is_loaded(); }
    bool supports_native_video() const override { return vision_.is_loaded(); }
    bool attach_vision_from_dir(const std::string& model_dir) override;
    std::string image_placeholder_text() const override {
        return "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>";
    }
    std::string video_placeholder_text() const override {
        return "<｜hy_video▁start:opensource｜><｜hy_video▁pad:opensource｜><｜hy_video▁end:opensource｜>";
    }
    ImageSpec vision_image_spec() const override { return {4096, 1024 * 1024, 32, 2048, false}; }
    VideoSpec video_spec() const override {
        VideoSpec vs;
        vs.max_frames = 16;
        vs.target_fps = 1.0f;
        vs.frame_spec = {16384, 512 * 512, 32, 768, false};
        return vs;
    }
    double vram_used_gb() const override;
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

    const HyV4FlashConfig& config() const { return cfg_; }

private:
    bool loaded_ = false;
    bool bf16_ref_mode_ = false;
    int  tp_size_ = 2;
    int  max_ctx_ = 1048576;
    int  max_prefill_chunk_ = 512;
    KVCodec kv_codec_ = KVCodec::FP8;

    HyV4FlashConfig cfg_;
    Hy4RankState    ranks_[2];
    DualR9700Comm   comm_;
    DualRankRunner  tp2_runner_;
    std::unique_ptr<RoqReader>      roq_reader_;
    std::unique_ptr<SafeTensorsDir> st_ref_;
    DeviceCodebooks dev_cb_[2];
    Hy4VisionEncoder vision_;

    // Zero-VRAM mmap'd Engram tables [4]
    std::vector<Hy4EngramHostTable> engram_tables_;

    // Static HIP Graph cache for T=1 decode (greedy & top-k, invalidated on KV/indexer-bucket growth!)
    struct DecodeGraphCache {
        bool valid = false;
        const HyV4FlashSequenceState* bound_state = nullptr;
        int  bound_kv_cap = 0;
        int  bound_ix_bucket = 0;
        bool want_topk = false;
        hipGraph_t     graph[2] = {nullptr, nullptr};
        hipGraphExec_t exec[2]  = {nullptr, nullptr};
    };
    DecodeGraphCache graph_cache_;

    void run_linear(int r, const DeviceMatrix& mat, const float* d_in, float* d_out, int T, bool accumulate = false);
    void run_linear_reuse(int r, const float* d_in, int T, int num_projs,
                          const DeviceMatrix* const* mats, float* const* d_outs);
    void run_prefill_chunk(const std::vector<int32_t>& tokens, HyV4FlashSequenceState& st,
                           const std::vector<int32_t>* opt_pos3,
                           const std::vector<float>* opt_vis_embeds,
                           const std::vector<int32_t>* opt_vis_tok_idxs,
                           bool compute_all_logits, std::vector<float>* out_logits);
    void record_decode_rank(int r, HyV4FlashSequenceState& st, int ix_bucket, bool want_topk);
    int32_t run_decode_step(int32_t token_id, HyV4FlashSequenceState& st,
                            float temperature, float top_p, uint64_t& rng_state);
};

// Vision quantizer helper to pack Hy4.1 27L ViT into .roq as ROQ-FP8M
void write_hy_v4_flash_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                     const HyV4FlashConfig& cfg, int dev = 0);

} // namespace roq
