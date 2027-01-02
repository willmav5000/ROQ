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

// DFly2.1 Native Block-Parallel Speculative Draft Model (`model.dfly_layers.*`, 5 dense layers)
struct Hy4DFlyLayerWeightsGPU {
    int layer_id = 0;         // 0..4
    int target_dsa_slot = 0;  // {7, 8, 9, 10, 11} for target layers {25, 29, 33, 37, 41}
    int local_heads = 0;      // 32 / tp = 16

    float*       d_input_norm     = nullptr; // [3072]
    float*       d_post_attn_norm = nullptr; // [3072] (post_proj_norm, optional)
    float*       d_q_a_norm       = nullptr; // [1024]
    float*       d_kv_a_norm      = nullptr; // [512]
    float*       d_sinks          = nullptr; // [local_heads] FP32

    DeviceMatrix q_a_proj;                   // [1024, 3072] (replicated)
    DeviceMatrix q_b_proj;                   // [local_heads * 256, 1024] (TP-col)
    DeviceMatrix kv_a_proj;                  // [576, 3072] (replicated)
    void*        d_w_uk_t = nullptr;         // [local_heads, 512, 192]
    void*        d_w_uv   = nullptr;         // [local_heads, 256, 512]
    Codec        kv_b_codec = Codec::BF16;
    DeviceMatrix gate_proj;                  // [local_heads * 256, 3072] (TP-col)
    DeviceMatrix o_proj;                     // [3072, local_heads * 256] (TP-row)

    float*       d_post_attn_ln   = nullptr; // [3072] (post_attention_layernorm)
    DeviceMatrix mlp_gate;                   // [I_dfly / tp = 4608, 3072] (TP-col)
    DeviceMatrix mlp_up;                     // [I_dfly / tp = 4608, 3072] (TP-col)
    DeviceMatrix mlp_down;                   // [3072, I_dfly / tp = 4608] (TP-row)
};

struct Hy4DFlyWeightsGPU {
    bool loaded = false;
    std::vector<Hy4DFlyLayerWeightsGPU> layers; // [5]
    float* d_final_norm = nullptr;              // [3072] FP32

    // mtp_fusion (`fuse012`)
    float*       d_enorm  = nullptr; // [3072]
    float*       d_hnorm  = nullptr; // [3072]
    DeviceMatrix eh_proj;            // [3072, 6144] (replicated)
    float*       d_gate   = nullptr; // [3072]
    float*       d_gate1  = nullptr; // [3072]
    float*       d_gate2  = nullptr; // [3072]

    // logit_correction (rank=128, I=3072, 7 slots)
    bool         has_lc = false;
    float*       d_lc_hidden_norm = nullptr; // [3072]
    float*       d_lc_embed_norm  = nullptr; // [3072]
    DeviceMatrix lc_gate;                    // [1536, 6144] (TP-col)
    DeviceMatrix lc_up;                      // [1536, 6144] (TP-col)
    DeviceMatrix lc_down;                    // [128, 1536]  (TP-row)
    DeviceMatrix lc_out_proj;                // [V_local, 128] (TP-col aligned with lm_head!)
    std::vector<float> h_slot_scale;         // [7] FP32 on host

    // confidence_head (optional, [3200] -> 1)
    float*       d_conf_w = nullptr;         // [3200] FP32
    float*       d_conf_b = nullptr;         // [1] FP32

    void free_on(int dev);
};

struct Hy4DecodeIoPin {
    int32_t tokens[8];
    int32_t pos2[2];
    uint8_t ple_mask[8];
    float   inv_temp;
    float   engram_slots[4 * 8 * 1536];
    float   argmax_val[8];
    int32_t argmax_idx[8];
    float   topk_max[8];
    float   topk_sum[8];
    float   topk_vals[8 * 64];
    int32_t topk_idx[8 * 64];
};

struct Hy4BatchIoPin {
    static constexpr int kMaxB = 16;
    static constexpr int kMaxSpecB = 8;
    static constexpr int kMaxRows = 64;
    static constexpr int kMaxLayers = 42;
    static constexpr int kMaxDsa = 12;
    static constexpr int kMaxProd = 5;

    int32_t tokens[kMaxRows];
    uint8_t ple_mask[kMaxRows];
    float   inv_temp[kMaxRows];
    int32_t seq_kv_pos[kMaxB];
    int32_t seq_rope_pos[kMaxB];
    int32_t seq_kv_cap[kMaxB];
    int32_t seq_swa_cap[kMaxB];
    int32_t seq_ix_cap[kMaxB];
    int32_t new_pos[kMaxB];

    float   argmax_val[kMaxRows];
    int32_t argmax_idx[kMaxRows];
    float   topk_max[kMaxRows];
    float   topk_sum[kMaxRows];
    float   topk_vals[kMaxRows * 64];
    int32_t topk_idx[kMaxRows * 64];

    // Pre-staged per-layer KV / Indexer / DFly pointer tables (1 H2D memcpy per step!)
    uint8_t*  ckv_fp8_ptrs[kMaxLayers * kMaxB];
    uint8_t*  ckv_sc_ptrs[kMaxLayers * kMaxB];
    uint16_t* ckv_bf16_ptrs[kMaxLayers * kMaxB];
    uint16_t* krot_ptrs[kMaxLayers * kMaxB];
    uint16_t* ix_kg_ptrs[kMaxDsa * kMaxB];
    float*    ix_tk_ptrs[kMaxDsa * kMaxB];
    int32_t*  ix_tp_ptrs[kMaxDsa * kMaxB];
    float*    ix_rk_ptrs[kMaxDsa * kMaxB];
    int32_t*  ix_rp_ptrs[kMaxDsa * kMaxB];
    const float*   dfly_target_h_ptrs[kMaxSpecB];
    const int32_t* dfly_state_topk_ptrs[kMaxProd * kMaxSpecB];
};

struct Hy4ScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens      = nullptr; // [T]
    int32_t* d_pos         = nullptr; // [2] dynamic decode pos + rope_pos for Static HIP Graph
    int32_t* d_pos3        = nullptr; // [3, T] 3D MRoPE positions for multimodal prefill
    float*   d_hc_streams  = nullptr; // [T, 4, 3072]
    float*   d_hc_post     = nullptr; // [T, 4]
    float*   d_ihc_partials = nullptr;// [8, 9 * 8] Split-K partials for 64-CU hy4_ihc_pre!
    float*   d_x_sub       = nullptr; // [T, 3072]
    float*   d_sub_out     = nullptr; // [T, 3072]

    // Engram scratch
    float*   d_engram_raw  = nullptr; // [T, 1536]
    float*   d_engram_norm = nullptr; // [T, 1536]
    float*   d_engram_keys = nullptr; // [T, 12288]
    float*   d_engram_val  = nullptr; // [T, 3072]
    uint8_t* d_ple_mask    = nullptr; // [T]
    // Graph-safe pre-uploaded Engram buffers (4 contiguous slots, up to 64 tokens each!)
    float*   d_engram_t1_all      = nullptr; // [4 * 64 * 1536]
    float*   d_engram_t1_slots[4] = {nullptr, nullptr, nullptr, nullptr};
    float*   h_engram_pin  = nullptr; // pinned host [4, T, 1536]
    Hy4DecodeIoPin* h_io_pin = nullptr; // pinned host decode/verify I/O (zero pageable DMA stalls!)
    Hy4BatchIoPin*  h_batch_pin = nullptr; // pinned host batched decode / batched DFly2.1 I/O!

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

    // LM Head & Argmax / Top-K (sized for M=1..64 batched verify!)
    float*   d_logits      = nullptr; // [logits_rows_max, V_local]
    int      logits_rows_max = 0;
    float*   d_lm_blk_vals = nullptr;
    int32_t* d_lm_blk_idx  = nullptr;
    float*   d_argmax_val  = nullptr;
    int32_t* d_argmax_idx  = nullptr;
    TopKScratchGPU topk_sc;
    float*   d_v_inv_temp      = nullptr; // [64] per-row inv_temp for mixed-temp batched verify!
    float*   d_v_topk_blk_max  = nullptr; // [64 * 64]
    float*   d_v_topk_blk_sum  = nullptr; // [64 * 64]
    float*   d_v_topk_out_vals = nullptr; // [64 * 64]
    int32_t* d_v_topk_out_idx  = nullptr; // [64 * 64]
    float*   d_v_topk_out_max  = nullptr; // [64]
    float*   d_v_topk_out_sum  = nullptr; // [64]

    // DFly2.1 Speculative Block-Drafting & Batched Verify Capture scratch (B = 1..8, T <= 64!)
    float*   d_dfly_hidden          = nullptr; // [64 * H]
    float*   d_dfly_cat6144         = nullptr; // [8 * 2 * H]
    float*   d_dfly_fused           = nullptr; // [8 * H]
    float*   d_dfly_lc_g            = nullptr; // [8 * lc_I]
    float*   d_dfly_lc_u            = nullptr; // [8 * lc_I]
    float*   d_dfly_lc_low          = nullptr; // [8 * max(256, rank)]
    float*   d_dfly_prev_emb        = nullptr; // [8 * H]
    float*   d_dfly_target_h_all    = nullptr; // [64 * H]
    float*   d_dfly_conf_prob       = nullptr; // [8]
    int32_t* d_dfly_verify_topk_all = nullptr; // [5 * 64 * 2048]
    int32_t* d_dfly_verify_topk[5]  = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int32_t* d_dfly_draft_topk_all  = nullptr; // [5 * 8 * 7 * 2112]
    int32_t* d_dfly_draft_topk[5]   = {nullptr, nullptr, nullptr, nullptr, nullptr};

    // Device pointer tables & per-sequence metadata for batched decode / batched DFly2.1
    int32_t*  d_b_seq_kv_pos    = nullptr; // [16]
    int32_t*  d_b_seq_rope_pos  = nullptr; // [16]
    int32_t*  d_b_seq_kv_cap    = nullptr; // [16]
    int32_t*  d_b_seq_swa_cap   = nullptr; // [16]
    int32_t*  d_b_seq_ix_cap    = nullptr; // [16]
    int32_t*  d_b_new_pos       = nullptr; // [16]
    uint8_t**  d_b_ckv_fp8_ptrs = nullptr; // [42 * 16]
    uint8_t**  d_b_ckv_sc_ptrs  = nullptr; // [42 * 16]
    uint16_t** d_b_ckv_bf16_ptrs= nullptr; // [42 * 16]
    uint16_t** d_b_krot_ptrs    = nullptr; // [42 * 16]
    uint16_t** d_b_ix_kg_ptrs   = nullptr; // [12 * 16]
    float**    d_b_ix_tk_ptrs   = nullptr; // [12 * 16]
    int32_t**  d_b_ix_tp_ptrs   = nullptr; // [12 * 16]
    float**    d_b_ix_rk_ptrs   = nullptr; // [12 * 16]
    int32_t**  d_b_ix_rp_ptrs   = nullptr; // [12 * 16]
    const float**   d_b_dfly_target_h_ptrs   = nullptr; // [8]
    const int32_t** d_b_dfly_state_topk_ptrs = nullptr; // [5 * 8]

    void allocate(const HyV4FlashConfig& cfg, int tp, int max_tok, bool need_bf16_staging, int dev);
    void ensure_ix_scores(int rows, int max_groups, int dev);
    void free_all(int dev);
};

struct Hy4RankState {
    int device_id = 0;
    hipStream_t stream = nullptr;
    hipStream_t comm_stream = nullptr;       // High-priority stream for TP=2 compute/comm overlap
    std::vector<hipEvent_t> ovl_events;      // Dedicated per-layer overlap events (4/layer, zero intra-chunk reuse)

    DeviceMatrix tok_emb;             // [120832, 3072]
    float*       d_hc_head_fn    = nullptr; // [4, 12288] FP32
    float*       d_hc_head_base  = nullptr; // [4] FP32
    float*       d_hc_head_scale = nullptr; // [1] FP32
    float*       d_final_norm    = nullptr; // [3072] FP32
    DeviceMatrix lm_head;             // [V_local, 3072] (TP-col, 128-row aligned)
    int vocab_start = 0;
    int vocab_count = 0;

    std::vector<Hy4LayerWeightsGPU> layers;
    Hy4DFlyWeightsGPU dfly;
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

    // DFly2.1 cached target state from last committed token (hidden [H] + 5 producer top-k [2048])
    bool dfly_state_valid = false;
    int  dfly_num_producers = 5;
    int  dfly_target_topk = 2048;
    int  hidden_size = 3072;

    struct PerRank {
        std::vector<Hy4LatentKVCache> swa_kv;  // [30] fixed 512-slot ring
        std::vector<Hy4LatentKVCache> dsa_kv;  // [12] dynamic 16K..1M
        std::vector<Hy4IndexerKCache> ix_k;    // [12] dynamic 4K..262K groups
        float*   d_dfly_target_hidden  = nullptr; // [H]
        int32_t* d_dfly_state_topk_all = nullptr; // [5 * 2048]
        int32_t* d_dfly_state_topk[5]  = {nullptr, nullptr, nullptr, nullptr, nullptr};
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
        dfly_state_valid = false;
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
    bool has_mtp() const override { return has_mtp_; }
    int default_mtp_steps() const override { return cfg_.dfly_num_spec_tokens(); }
    bool attach_mtp_from_dir(const std::string& model_dir) override;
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
    int max_spec_batch_size() const override { return (has_mtp_ && !bf16_ref_mode_) ? 8 : 0; }
    void prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                          ISequenceState& state,
                          std::vector<float>& out_logits,
                          int checkpoint_rel_pos = -1) override;
    void decode_batch_spec(const std::vector<SpecBatchSeqInput>& seqs,
                           int mtp_steps,
                           std::vector<SpecBatchSeqResult>& out_results) override;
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
    bool has_mtp_ = false;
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
    LoraRegistry                    lora_reg_;
    DeviceCodebooks dev_cb_[2];
    Hy4VisionEncoder vision_;

    // Zero-VRAM mmap'd Engram tables [4]
    std::vector<Hy4EngramHostTable> engram_tables_;

    // Static HIP Graph cache for T=1 decode (2 slots: [0]=greedy, [1]=topk)
    struct DecodeGraphCache {
        bool valid = false;
        const HyV4FlashSequenceState* bound_state = nullptr;
        int  bound_kv_cap = 0;
        int  bound_ix_bucket = 0;
        bool want_topk = false;
        hipGraph_t     graph[2] = {nullptr, nullptr};
        hipGraphExec_t exec[2]  = {nullptr, nullptr};
    };
    DecodeGraphCache graph_cache_[2];

    // Static HIP Graph caches for DFly2.1 T=7 draft, 7-step LC, and T=V target verify ([0]=greedy, [1]=topk)
    struct DFlyDraftGraphCache {
        bool valid = false;
        const HyV4FlashSequenceState* bound_state = nullptr;
        int  bound_kv_cap = 0;
        hipGraph_t     graph[2] = {nullptr, nullptr};
        hipGraphExec_t exec[2]  = {nullptr, nullptr};
    };
    DFlyDraftGraphCache dfly_draft_graph_;

    struct DFlyLcGraphCache {
        bool valid = false;
        hipGraph_t     graph[7][2] = {};
        hipGraphExec_t exec[7][2]  = {};
    };
    DFlyLcGraphCache dfly_lc_graph_;

    struct VerifyGraphCache {
        bool valid = false;
        const HyV4FlashSequenceState* bound_state = nullptr;
        int  bound_kv_cap = 0;
        int  bound_ix_bucket = 0;
        int  bound_V = 0;
        bool want_topk = false;
        hipGraph_t     graph[2] = {nullptr, nullptr};
        hipGraphExec_t exec[2]  = {nullptr, nullptr};
    };
    VerifyGraphCache dfly_verify_graph_[2];

    bool load_dfly_from_roq();
    bool load_dfly_from_safetensors(const SafeTensorsDir& st, bool quantize_ft = true);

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

    void record_dfly_draft_rank(int r, HyV4FlashSequenceState& st);
    void record_dfly_lc_step_rank(int r, int step);
    void run_dfly_draft_step(int32_t bonus_token, HyV4FlashSequenceState& st,
                             int n_drafts, std::vector<int32_t>& out_drafts);
    void record_verify_rank(int r, HyV4FlashSequenceState& st, int V, int ix_bucket, bool want_topk);
    void run_dfly_verify_step(const std::vector<int32_t>& verify_ids, HyV4FlashSequenceState& st,
                              float temperature, float top_p, uint64_t& rng_state,
                              int& out_n_acc, int32_t& out_bonus_next, int max_emit_tokens);
};

// Vision & DFly2.1 quantizer helpers
void write_hy_v4_flash_vision_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                     const HyV4FlashConfig& cfg, int dev = 0);
bool write_hy_v4_flash_dfly_to_roq(RoqWriter& writer, const SafeTensorsDir& st,
                                   const HyV4FlashConfig& cfg, Codec layer_codec, int dev = 0);

} // namespace roq
