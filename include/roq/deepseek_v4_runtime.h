// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/deepseek_v4_config.h"
#include "roq/deepseek_v4_kernels.h"
#include "roq/engine_common.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/lora.h"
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

// Unified GPU linear matrix: supports ROQ-FT*, BF16, FP32, and native block-32x32 FP8 (E4M3 + UE8M0)
struct Dsv4MatrixGPU {
    DeviceMatrix mat;                 // d_ptr, codec, rows, cols, hadamard_seed, flags, in_host_gtt
    uint8_t*     d_fp8_scale = nullptr; // non-null only for native block-32x32 FP8 [ceil(rows/32), ceil(cols/32)]
    int          dev_id = 0;

    bool valid() const { return mat.d_ptr != nullptr; }
    bool is_native_fp8() const { return d_fp8_scale != nullptr; }

    void free_on(int dev) {
        if (d_fp8_scale) {
            (void)hipSetDevice(dev);
            (void)hipFree(d_fp8_scale);
            d_fp8_scale = nullptr;
        }
        mat.free_on(dev);
    }
};

// Zero-VRAM mmap'd Engram N-Gram table (supports native FP8+UE8M0 and ROQ-compressed FP4+UE8M0!)
struct Dsv4EngramHostTable {
    int     layer_id = -1;
    int64_t num_embeddings = 0;
    int     head_dim = 256;
    bool    is_fp4 = false;            // false = native FP8 (256B + 8B/row), true = ROQ FP4 (128B + 8B/row)
    bool    interleaved_rows = false;  // true in .roq (row-interleaved data+scales for 1 page touch/row!)
    const uint8_t* h_weight = nullptr; // non-owning mmap pointer into SafeTensors or RoqReader
    const uint8_t* h_scale  = nullptr; // separate scale pointer when !interleaved_rows

    // Per-layer prime bucket layout (24 buckets = 3 n-gram sizes x 8 heads)
    int64_t multipliers[4] = {0, 0, 0, 0};
    int64_t primes[24]     = {0};
    int64_t offsets[24]    = {0};

    // Lookup and dequantize `T` tokens x 24 hash rows -> float[T * 24 * head_dim]
    void lookup_rows(const int64_t* hash_ids, int T, float* out_fp32) const;
};

struct Dsv4EngramWeightsGPU {
    bool         present = false;
    int          engram_slot = -1;     // 0 or 1
    Dsv4MatrixGPU wkv;                 // [(hc_mult+1)*H = 25600, 6144] (replicated)
    float*       d_q_weight = nullptr; // [hc_mult, H] FP32
    float*       d_k_weight = nullptr; // [hc_mult, H] FP32
};

struct Dsv4LayerWeightsGPU {
    int  layer_id = 0;
    int  compress_ratio = 0;
    bool is_kv_source = false;
    bool is_index_source = false;
    bool is_candidate_source = false;
    bool uses_candidates = false;
    int  kv_source_slot = -1;        // 0..3 if source
    int  active_kv_source_slot = -1; // 0..3 for any layer with compress_ratio > 0

    // mHC weights (FP32)
    float* d_hc_attn_fn    = nullptr; // [24, 4*H]
    float* d_hc_attn_base  = nullptr; // [24]
    float* d_hc_attn_scale = nullptr; // [3]
    float* d_hc_ffn_fn     = nullptr; // [24, 4*H]
    float* d_hc_ffn_base   = nullptr; // [24]
    float* d_hc_ffn_scale  = nullptr; // [3]

    // Engram (layers 1 & 14 only)
    Dsv4EngramWeightsGPU engram;

    // Attention
    float*       d_attn_norm = nullptr; // [H]
    float*       d_attn_sink = nullptr; // [local_h] FP32
    Dsv4MatrixGPU wq_a;                 // [q_lora_rank=1280, H]
    float*       d_q_norm = nullptr;    // [1280]
    Dsv4MatrixGPU wq_b;                 // [local_h * 512 = 16384, 1280] (TP-col)
    Dsv4MatrixGPU wkv;                  // [512, H]
    float*       d_kv_norm = nullptr;   // [512]
    Dsv4MatrixGPU wo_a;                 // [n_local_groups * 1024 = 4096, 4096] (grouped, TP-col)
    Dsv4MatrixGPU wo_b;                 // [H, n_local_groups * 1024 = 4096] (TP-row)

    // Compressor (kv_source layers {2,8,14,20} only)
    float*       d_comp_norm  = nullptr; // [512]
    Dsv4MatrixGPU comp_wkv;              // [512, H] (FP32 if ratio>1, BF16 if ratio==1)
    Dsv4MatrixGPU comp_wgate;            // [512, H] (FP32, ratio>1 only)

    // Indexer (index_source layers {2,8,14,20,24,28,32,36} only)
    Dsv4MatrixGPU ix_wq_b;               // [local_ix_h * 128 = 2048, 1280] (TP-col)
    Dsv4MatrixGPU ix_weights_proj;       // [local_ix_h = 16, H] (TP-col, BF16)
    Dsv4MatrixGPU ix_wk;                 // [128, 512] (kv_source only, BF16)
    float*       d_ix_k_norm = nullptr;  // [128] (kv_source only)

    // FFN / 384E SwiGLU-Clamp MoE + 1 Shared Expert
    float*       d_ffn_norm = nullptr;   // [H]
    Dsv4MatrixGPU router_gate;           // [384, H] (BF16 or FP32)
    float*       d_router_bias = nullptr;// [384] FP32

    // Shared expert (replicated or TP-split on intermediate dim)
    Dsv4MatrixGPU shared_w1;             // [I_shared_local, H]
    Dsv4MatrixGPU shared_w3;             // [I_shared_local, H]
    Dsv4MatrixGPU shared_w2;             // [H, I_shared_local]

    // Routed experts:
    // Mode A (ROQ v4): packed [local_E, 2*I, H] + [local_E, H, I] in VRAM or Zero-Copy Pinned Host GTT
    DeviceMatrix experts_w13;            // ROQ-FT* or EXPERT_MIXED (VRAM or GTT)
    DeviceMatrix experts_w2;             // ROQ-FT* or EXPERT_MIXED (VRAM or GTT)
    bool         experts_from_pool = false; // true when d_ptr is a non-owning slice of Dsv4RankState::d_gtt_pool

    // Mode B (Host-mmap active-expert staging: native SafeTensors FP4 OR huge ROQ file!)
    bool        is_native_fp4_staged = false;
    bool        is_roq_host_staged   = false;
    const void* h_roq_w13_src = nullptr;
    const void* h_roq_w2_src  = nullptr;
    Codec       h_roq_w13_codec = Codec::ROQ_FT15;
    Codec       h_roq_w2_codec  = Codec::ROQ_FT15;
    uint32_t    h_roq_w13_seed = 0;
    uint32_t    h_roq_w2_seed  = 0;
    int         roq_expert_inter = 2304;
    // Direct non-owning mmap pointers into SafeTensors shards for native FP4 experts [local_E]
    std::vector<const uint8_t*> h_fp4_w1, h_fp4_w1_s;
    std::vector<const uint8_t*> h_fp4_w3, h_fp4_w3_s;
    std::vector<const uint8_t*> h_fp4_w2, h_fp4_w2_s;
};

struct Dsv4ScratchGPU {
    int max_tokens = 0;
    int32_t* d_tokens      = nullptr; // [T]
    float*   d_hc_streams  = nullptr; // [T, 4, H]
    float*   d_hc_res      = nullptr; // [T, 4, H]
    float*   d_hc_pre      = nullptr; // [T, 4]
    float*   d_hc_post     = nullptr; // [T, 4]
    float*   d_hc_comb     = nullptr; // [T, 4, 4]
    float*   d_hc_next_pre = nullptr; // [T, 4]
    float*   d_x_sub       = nullptr; // [T, H]
    float*   d_sub_out     = nullptr; // [T, H]

    // Engram scratch
    int32_t* d_pos         = nullptr; // [1] dynamic decode position for Static HIP Graph
    float*   d_engram_in   = nullptr; // [T, 6144]
    float*   d_engram_slots[2] = {nullptr, nullptr}; // [2 x 6144] pre-uploaded T=1 Engram inputs for HIP Graph
    float*   d_engram_kv   = nullptr; // [T, 25600]
    float*   h_engram_pin  = nullptr; // pinned host [2, T, 6144]

    // Attention + Compressor + Indexer scratch
    float*   d_qr          = nullptr; // [T, 1280]
    float*   d_q           = nullptr; // [T, local_h * 512]
    float*   d_kv          = nullptr; // [T, 512]
    uint8_t* d_chunk_fp8   = nullptr; // [T, 512]
    uint8_t* d_chunk_scale = nullptr; // [T, 16]
    float*   d_comp_kv_raw = nullptr; // [T, 512]
    float*   d_comp_sc_raw = nullptr; // [T, 512]
    float*   d_comp_latent = nullptr; // [T, 512]
    float*   d_ix_q        = nullptr; // [T, local_ix_h * 128]
    float*   d_ix_k        = nullptr; // [T, 128]
    float*   d_ix_w        = nullptr; // [T, local_ix_h]
    float*   d_ix_scores   = nullptr; // [T_ix, ix_stride] (dynamically grown)
    uint8_t* d_cand_mask   = nullptr; // [T_ix, ix_stride]
    float*   d_cand_blk_sc = nullptr; // [T_ix, ceil(ix_stride / 8)] graph-safe L1 candidate block scores
    int      ix_scores_rows = 0;
    int      ix_scores_cap  = 0;
    int32_t* d_topk_idxs   = nullptr; // [T, 512]
    float*   d_attn_out    = nullptr; // [T, local_h * 512]
    float*   d_csa2_split  = nullptr; // [local_h, 10, 514] Split-K WMMA T=1 CSA2 scratch
    float*   d_wo_a_out    = nullptr; // [T, n_local_groups * 1024]

    // MoE scratch
    float*   d_router_sc   = nullptr; // [T, n_experts] graph-safe router score buffer
    int32_t* d_router_ids  = nullptr; // [T, 6]
    float*   d_router_w    = nullptr; // [T, 6]
    float*   d_moe_mid     = nullptr; // [T * 6, 2304]
    float*   d_shared_g    = nullptr; // [T, 2304]
    float*   d_shared_u    = nullptr; // [T, 2304]
    float*   d_shared_act  = nullptr; // [T, 2304]

    // Native FP4 / ROQ host-staged active-expert GPU staging buffer (holds up to 32 active experts!)
    static constexpr int kMaxStageExperts = 32;
    uint8_t*  d_st_w1   = nullptr;
    uint8_t*  d_st_w1_s = nullptr;
    uint8_t*  d_st_w3   = nullptr;
    uint8_t*  d_st_w3_s = nullptr;
    uint8_t*  d_st_w2   = nullptr;
    uint8_t*  d_st_w2_s = nullptr;
    const uint8_t** d_st_w1_ptrs   = nullptr;
    const uint8_t** d_st_w1_s_ptrs = nullptr;
    const uint8_t** d_st_w3_ptrs   = nullptr;
    const uint8_t** d_st_w3_s_ptrs = nullptr;
    const uint8_t** d_st_w2_ptrs   = nullptr;
    const uint8_t** d_st_w2_s_ptrs = nullptr;
    int32_t* d_st_remap_ids = nullptr; // [T, 6]
    void*    d_st_roq_w13   = nullptr; // for ROQ host-staged layers
    void*    d_st_roq_w2    = nullptr;
    size_t   st_roq_w13_cap = 0;
    size_t   st_roq_w2_cap  = 0;
    uint8_t* h_st_pin       = nullptr; // pinned host bounce buffer (avoids ROCm unpinned staging pool deadlock!)
    size_t   h_st_pin_cap   = 0;

    // LM Head & Argmax
    float*   d_logits      = nullptr; // [logits_rows_max, V_local]
    int      logits_rows_max = 0;
    float*   d_lm_blk_vals = nullptr; // [16 * 2048]
    int32_t* d_lm_blk_idx  = nullptr; // [16 * 2048]
    float*   d_argmax_val  = nullptr; // [64]
    int32_t* d_argmax_idx  = nullptr; // [64]
    TopKScratchGPU topk_sc;           // 1 KB/GPU for GPU top-64 + sumexp sampling

    void allocate(const DeepSeekV4Config& cfg, int tp, int max_tok, bool need_fp4_staging, int dev);
    void ensure_ix_buffers(int rows, int compress_len, int dev);
    void ensure_roq_stage(size_t w13_bytes, size_t w2_bytes, int dev);
    void ensure_host_pin(size_t bytes, int dev);
    void free_all(int dev);
};

struct Dsv4RankState {
    int device_id = 0;
    hipStream_t stream = nullptr;
    hipStream_t comm_stream = nullptr;       // High-priority stream for TP=2 compute/comm overlap
    std::vector<hipEvent_t> ovl_events;      // Dedicated per-layer overlap events (2/layer, zero intra-chunk reuse)

    // RoPE cos/sin tables: [0] = base (theta=10000, no YaRN), [1] = compressed (theta=160000, YaRN)
    float* d_rope_cos_base = nullptr;
    float* d_rope_sin_base = nullptr;
    float* d_rope_cos_comp = nullptr;
    float* d_rope_sin_comp = nullptr;
    int    rope_max_len = 0;

    DeviceMatrix tok_emb;          // [V, H] (replicated)
    float*       d_final_norm = nullptr; // [H]
    DeviceMatrix lm_head;          // [V_local, H] (TP-col, 128-row aligned)
    int vocab_start = 0;
    int vocab_count = 0;

    std::vector<Dsv4LayerWeightsGPU> layers;
    Dsv4ScratchGPU scratch;
    void*  d_gtt_pool = nullptr; // Single contiguous hipHostMallocMapped slab per rank!
    size_t vram_bytes = 0;
    size_t gtt_bytes  = 0;

    void free_all();
};

struct DeepSeekV4SequenceState : public ISequenceState {
    int tp_size = 2;
    int num_layers = 40;
    int cur_pos = 0;
    int max_ctx = 1048576;
    int kv_capacity = 16384;
    KVCodec kv_codec = KVCodec::FP8;
    std::vector<int> compress_ratios_per_source; // e.g. {2, 2, 2, 1}
    int head_dim = 512;
    int index_head_dim = 128;
    int sliding_window = 128;

    // Compressed token ID history for exact Engram N-gram hashing across prefill + decode!
    std::vector<int32_t> engram_tok_history;

    struct PerRank {
        std::vector<Dsv4WindowKVCache>   win_kv;   // [num_layers]
        std::vector<Dsv4CompressKVCache> comp_kv;  // [num_kv_sources = 4]
        std::vector<Dsv4IndexerKCache>   ix_k;     // [num_kv_sources = 4]
    };
    PerRank ranks[2];

    void allocate(const DeepSeekV4Config& cfg, int tp, int max_ctx_tokens, KVCodec kvc);
    void reset_state() override;
    bool ensure_capacity(int needed_tokens) override;
    void free_all();
    ~DeepSeekV4SequenceState() override { free_all(); }

    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override { return kv_capacity; }
    KVCodec get_kv_codec() const override { return kv_codec; }
    void debug_populate_to_pos(int pos) override;
};

class DeepSeekV4Engine : public IModelEngine {
public:
    DeepSeekV4Engine() = default;
    ~DeepSeekV4Engine() override { free_all(); }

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
    bool attach_vision_from_dir(const std::string& model_dir) override;
    std::string image_placeholder_text() const override { return "<｜deepseek_image｜>"; }
    ImageSpec vision_image_spec() const override { return {295936, 840 * 840, 42, 0, true}; }
    double vram_used_gb() const override;
    double estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const override;

    int load_lora_adapter(const std::string& name, const std::string& adapter_path,
                          float default_scale = 1.0f) override;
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

    const DeepSeekV4Config& config() const { return cfg_; }

private:
    DeepSeekV4Config cfg_;
    int tp_size_ = 2;
    int max_ctx_ = 1048576;
    int max_prefill_chunk_ = 512;
    KVCodec kv_codec_ = KVCodec::FP8;
    bool is_reference_mode_ = false;

    Dsv4RankState ranks_[2];
    DualR9700Comm comm_;
    DualRankRunner rank_runner_;
    DeepSeekV4VisionEncoder vision_;
    LoraRegistry lora_reg_;

    // Transient per-chunk multimodal injection state (active ONLY during multimodal prefill)
    const float*   mm_vis_embeds_[2]  = {nullptr, nullptr};
    const int32_t* mm_vis_tok_idx_[2] = {nullptr, nullptr};
    int            mm_vis_count_      = 0;
    const std::vector<float>*   mm_prompt_embeds_ = nullptr;
    const std::vector<int32_t>* mm_prompt_pos_    = nullptr;

    // Kept mmap readers for zero-copy Engram tables & host-staged MoE experts
    std::unique_ptr<SafeTensorsDir> kept_st_ref_;
    std::unique_ptr<RoqReader>      kept_roq_reader_;

    // Dual-parity (even/odd pos) Static HIP Graphs for T=1 decode (greedy & top-k sample!)
    // Enabled automatically whenever all layers are VRAM/GTT-resident (no host-staged bounce layers).
    hipGraphExec_t decode_graph_exec_[2][2]        = {{nullptr, nullptr}, {nullptr, nullptr}};
    hipGraphExec_t decode_sample_graph_exec_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    const DeepSeekV4SequenceState* graph_state_    = nullptr;
    int graph_kv_cap_                              = 0;
    int graph_ix_bucket_                           = 0;
    bool graph_enabled_                            = true;
    bool has_host_staged_layers_                   = false;

    void record_decode_rank(int r, DeepSeekV4SequenceState& st, int parity, int ix_bucket, bool topk_mode);
    void capture_decode_graphs(DeepSeekV4SequenceState& st, int parity, int ix_bucket, bool topk_mode);
    int32_t decode_step_graphed(int32_t token_id, DeepSeekV4SequenceState& st,
                                bool topk_mode, float temperature, float top_p, std::mt19937* rng);

    // Engram host state (shared across TP ranks, zero VRAM!)
    std::vector<int32_t> engram_token_map_; // [vocab_size] -> [0..99091]
    int32_t engram_compressed_pad_id_ = 2;
    std::vector<Dsv4EngramHostTable> engram_tables_;

    void init_engram_layout_and_map(const std::string& model_dir_or_roq, const RoqReader* roq_reader);
    void init_rope_tables(int r);
    void compute_engram_hashes(const std::vector<int32_t>& tokens, DeepSeekV4SequenceState& st,
                               int start_pos, int engram_slot, std::vector<int64_t>& out_hashes) const;

    void run_linear(int r, const float* d_x, const Dsv4MatrixGPU& W, float* d_out, int M,
                    bool accumulate = false) const;

    void forward_chunk(const std::vector<int32_t>& tokens, int offset, int T,
                       DeepSeekV4SequenceState& st,
                       bool compute_logits, bool all_logits, bool greedy_argmax,
                       std::vector<float>* out_logits, int32_t* out_greedy_tok,
                       bool topk_mode = false, float temperature = 0.0f,
                       float top_p = 0.95f, std::mt19937* rng = nullptr);
};

} // namespace roq
