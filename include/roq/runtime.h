// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/codecs.h"
#include "roq/engine_common.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/lora.h"
#include "roq/model_registry.h"
#include "roq/persistent_decode.h"
#include "roq/qwen4_config.h"
#include "roq/safetensors.h"
#include <hip/hip_runtime.h>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace roq {

struct DeviceMatrix {
    void*    d_ptr = nullptr;
    size_t   bytes = 0;
    Codec    codec = Codec::BF16;
    uint32_t hadamard_seed = 0;
    int      rows = 0;
    int      cols = 0;
    bool     is_host_pinned = false;
    bool     is_soa = false;
    uint32_t out_fwht_seed = 0;
    const LoraSlot* lora = nullptr;

    void free_on(int dev);
};

struct HCWeightsGPU {
    float*       d_hc_norm = nullptr;  // [8192] FP32
    DeviceMatrix down;                 // [256, 8192]
    DeviceMatrix up;                   // [8192, 256]
    DeviceMatrix inject;               // [4, 8192] BF16 (nullptr for final mixer)
    bool         up_interleaved = false; // true when up rows are reordered [2048, 4, 256]
};

// Persistent low-latency worker for Rank 1 so GPU 0 & GPU 1 launch HIP Graphs simultaneously (<1us skew!)
class DualRankRunner {
public:
    DualRankRunner() = default;
    ~DualRankRunner() { stop(); }
    DualRankRunner(const DualRankRunner&) = delete;
    DualRankRunner& operator=(const DualRankRunner&) = delete;

    void start();
    void stop();
    void run_both(const std::function<void(int)>& fn);

private:
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> job_gen_{0};
    std::atomic<uint64_t> done_gen_{0};
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> sleeping_{false};
    const std::function<void(int)>* cur_fn_ = nullptr;
    std::exception_ptr worker_exc_;
    bool started_ = false;
};

struct LayerWeightsGPU {
    bool is_full_attn = false;
    bool has_ple = false;

    HCWeightsGPU attn_hc;
    HCWeightsGPU mlp_hc;

    // GDN weights (TP-sharded: 8 K heads, 16 V heads per GPU when tp==2)
    DeviceMatrix gdn_qkv;        // [local_qkv, 2048]
    DeviceMatrix gdn_z;          // [local_v, 2048]
    DeviceMatrix gdn_a;          // [local_vh, 2048] BF16
    DeviceMatrix gdn_b;          // [local_vh, 2048] BF16
    DeviceMatrix gdn_out;        // [2048, local_v]
    float*       d_gdn_conv = nullptr;    // [local_qkv * 4]
    float*       d_gdn_A_log = nullptr;   // [local_vh]
    float*       d_gdn_dt_bias = nullptr; // [local_vh]
    float*       d_gdn_norm = nullptr;    // [128]

    // QSA weights (TP-sharded: 8 Q heads, 1 KV head per GPU when tp==2)
    DeviceMatrix qsa_q;          // [local_qh * 512, 2048] (Q + gate interleaved per head)
    DeviceMatrix qsa_k;          // [local_kvh * 256, 2048]
    DeviceMatrix qsa_v;          // [local_kvh * 256, 2048]
    DeviceMatrix qsa_o;          // [2048, local_qh * 256]
    float*       d_qsa_q_norm = nullptr;  // [256]
    float*       d_qsa_k_norm = nullptr;  // [256]
    // QSA Indexer (replicated, tiny!)
    DeviceMatrix idx_qk;         // [640, 2048]
    float*       d_idx_q_ln = nullptr;    // [128]
    float*       d_idx_k_ln = nullptr;    // [128]

    // MoE weights (TP-sharded: inter_local = 256 per GPU when tp==2)
    DeviceMatrix moe_router;     // [256, 2048] BF16 (replicated)
    DeviceMatrix moe_experts_gu; // EXPERT_MIXED or BF16 [256, 2*inter_local, 2048]
    DeviceMatrix moe_experts_dn; // EXPERT_MIXED or BF16 [256, 2048, inter_local]
    DeviceMatrix shared_gate;    // [inter_local, 2048]
    DeviceMatrix shared_up;      // [inter_local, 2048]
    DeviceMatrix shared_down;    // [2048, inter_local]
    DeviceMatrix shared_e_gate;  // [1, 2048] BF16 (replicated)

    // PLE projection weights (Layer 1 only, replicated)
    DeviceMatrix ple_key_proj;   // [8192, 2048]
    DeviceMatrix ple_val_proj;   // [2048, 2048]
    float*       d_ple_norm_k = nullptr;  // [8192]
    float*       d_ple_norm_q = nullptr;  // [8192]
    float*       d_ple_norm_c = nullptr;  // [8192]
    float*       d_ple_conv = nullptr;    // [8192 * 4]
};

struct MtpWeightsGPU {
    bool present = false;
    float*       d_pre_norm_emb = nullptr; // [2048]
    float*       d_pre_norm_hid = nullptr; // [2048]
    DeviceMatrix fc_emb;                   // [2048, 2048]
    DeviceMatrix fc_hid;                   // [2048, 2048]
    HCWeightsGPU final_mixer;
    LayerWeightsGPU layer0;                // Single QSA + MoE layer
};

// Host-pinned tiered PLE n-gram table with fast GPU/host row gather
struct TieredPLETable {
    const uint8_t* host_table_ptr = nullptr; // Points directly into mmap'd .roq or host buffer
    bool           owns_host_buf = false;
    uint8_t*       owned_host_buf = nullptr;
    size_t         host_bytes = 0;
    int64_t        num_rows = 0;
    size_t         row_bytes = 0;
    Codec          codec = Codec::ROQ_NG2;
    uint32_t       hadamard_seed = 0;

    // For BF16 safetensors reference mode (128 separate mmap'd shards)
    std::vector<const uint8_t*> bf16_shards;
    std::vector<int64_t>        bf16_shard_offsets;

    // Pinned staging buffer for async zero-stall DMA to both GPUs behind Layer 0!
    uint8_t*       h_staging = nullptr;
    size_t         staging_cap_tokens = 0;
    uint8_t*       d_staging[2] = {nullptr, nullptr};

    // Simple direct-mapped hot-row cache in host L3/RAM stats
    uint64_t       total_lookups = 0;

    void init_staging(size_t max_batch_tokens, int tp_size);
    void gather_to_staging(const int64_t* ngram_ids, int num_tokens);
    void free_all(int tp_size);
};

// Mutable per-sequence inference state across TP ranks
struct SequenceState : public ISequenceState {
    int tp_size = 2;
    int cur_pos = 0;
    int mrope_delta = 0;
    int max_ctx = 32768;
    KVCodec kv_codec = KVCodec::ROQ_KV3;
    const Qwen4Config* cfg_ref = nullptr;

    // ISequenceState overrides
    int get_cur_pos() const override { return cur_pos; }
    int get_max_ctx() const override { return max_ctx; }
    int get_kv_capacity() const override {
        return (!rank[0].qsa_kv.empty()) ? rank[0].qsa_kv[0].max_tokens : 0;
    }
    KVCodec get_kv_codec() const override { return kv_codec; }
    void reset_state() override { if (cfg_ref) reset(*cfg_ref); }
    void debug_populate_to_pos(int pos) override;

    // Per-rank recurrent & KV states
    static constexpr int MAX_MTP_VERIFY = 6;
    struct RankState {
        std::vector<float*> d_gdn_conv;     // [30] each [local_qkv * 3]
        std::vector<float*> d_gdn_ssm;      // [30] each [local_vh * 128 * 128] FP32
        std::vector<RoqKVCacheLayer> qsa_kv;// [10]
        float* d_ple_conv = nullptr;        // [8192 * 9]
        RoqKVCacheLayer mtp_kv;

        // Lazily allocated per-step rollback snapshots for exact lossless MTP verification
        bool mtp_snaps_allocated = false;
        std::vector<float*> d_gdn_conv_snaps; // [30] each [MAX_MTP_VERIFY, local_qkv * 3]
        std::vector<float*> d_gdn_ssm_snaps;  // [30] each [MAX_MTP_VERIFY, local_vh * 128 * 128]
        float* d_ple_conv_snaps = nullptr;    // [MAX_MTP_VERIFY, 8192 * 9]
        float** d_gdn_conv_ptrs = nullptr;
        float** d_gdn_conv_snap_ptrs = nullptr;
        float** d_gdn_ssm_ptrs = nullptr;
        float** d_gdn_ssm_snap_ptrs = nullptr;
        float*  d_mtp_last_hidden = nullptr; // [8192] GPU-resident pre-mixer hidden for batched MTP!
    };
    RankState rank[2];
    int32_t ple_prev_tokens[2] = {248044, 248044}; // eos_token_id
    bool mtp_synced = false;
    std::vector<float> mtp_last_hidden[2]; // [hc_hidden_size] cached at cur_pos - 1 for lossless MTP prefix reuse
    uint64_t kv_generation = 0;
    uint64_t state_id = next_state_id();

    bool is_mtp_synced() const override { return mtp_synced; }

    static uint64_t next_state_id() {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    void allocate(const Qwen4Config& cfg, int tp, KVCodec kvc, int max_context);
    bool ensure_capacity(int needed_tokens) override;
    void ensure_mtp_snapshots(const Qwen4Config& cfg);
    void restore_mtp_snapshot_rank_async(int r, const Qwen4Config& cfg, int snap_idx, hipStream_t s);
    void restore_mtp_snapshot(const Qwen4Config& cfg, int snap_idx, hipStream_t s0, hipStream_t s1);
    void reset(const Qwen4Config& cfg);
    void free_all();
    ~SequenceState() { free_all(); }
};

// Per-rank reusable scratch workspace (allocated once -> zero malloc during decode!)
struct RankWorkspace {
    int max_tokens = 0;
    float* d_hyper = nullptr;         // [T, 8192]
    float* d_hyper_norm = nullptr;    // [T, 8192]
    float* d_hc_down = nullptr;       // [T, 256]
    float* d_hc_up = nullptr;         // [T, 8192]
    float* d_hc_inj_logits = nullptr; // [T, 4]
    float* d_hc_inj_w = nullptr;      // [T, 4]
    float* d_mixed = nullptr;         // [T, 2048]
    float* d_rot = nullptr;           // [T, 8192] (reused for FWHT-128 rotated inputs!)
    float* d_qkv = nullptr;           // [T, 8192]
    float* d_qkv_conv = nullptr;      // [T, 8192]
    float* d_z = nullptr;             // [T, 4096]
    float* d_a = nullptr;             // [T, 32]
    float* d_b = nullptr;             // [T, 32]
    float* d_attn_v = nullptr;        // [T, 4096]
    float* d_attn_out = nullptr;      // [T, 4096]
    float* d_block_out = nullptr;     // [T, 2048]
    float* d_qsa_q = nullptr;         // [T, 4096]
    float* d_qsa_gate = nullptr;      // [T, 4096]
    float* d_qsa_k = nullptr;         // [T, 512]
    float* d_qsa_v = nullptr;         // [T, 512]
    float* d_idx_qk = nullptr;        // [T, 640]
    int32_t* d_idx_sel = nullptr;     // [T, 512]
    int32_t* d_idx_nsel = nullptr;    // [T]
    int32_t* d_topk_ids = nullptr;    // [T, 8]
    float* d_topk_w = nullptr;        // [T, 8]
    float* d_moe_inter = nullptr;     // [T * 8, 512]
    float* d_shared_g = nullptr;      // [T, 512]
    float* d_shared_u = nullptr;      // [T, 512]
    float* d_shared_gate = nullptr;   // [T, 1]
    float* d_ple_emb = nullptr;       // [T, 2048]
    float* d_ple_k = nullptr;         // [T, 8192]
    float* d_ple_v = nullptr;         // [T, 2048]
    float* d_ple_gv = nullptr;        // [T, 8192] pre-allocated PLE gate scratch (HIP Graph safe!)
    float* d_ple_gn = nullptr;        // [T, 8192] pre-allocated PLE norm scratch (HIP Graph safe!)
    float* d_logits = nullptr;        // [T, local_vocab]
    float* d_last_hidden = nullptr;   // [T, 8192] (4-branch pre-mixer hyper state for MTP!)

    // Fast GPU decode state & argmax buffers (8 bytes copied per GPU instead of 500 KB!)
    int32_t* d_decode_tok = nullptr;  // [8]
    int32_t* d_decode_pos = nullptr;  // [8] ([0]=pos, [1]=K/steps, [2]=restore/refresh_cnt, [3]=refresh_pos)
    float*   d_argmax_vals = nullptr; // [1024]
    int32_t* d_argmax_idx = nullptr;  // [1024]
    float*   d_rlogits = nullptr;     // [2048] (up to 8*256 router logits for persistent verify!)
    int32_t* d_dedup = nullptr;       // [1024] (unique expert dedup table for persistent verify!)
    uint32_t* d_grid_bar = nullptr;   // [4]   (for persistent mega-kernel barrier!)
    float*   d_out_val = nullptr;     // [8]
    int32_t* d_out_idx = nullptr;     // [8]
    float*   h_out_val = nullptr;     // pinned [8]
    int32_t* h_out_idx = nullptr;     // pinned [8]
    int32_t* h_decode_tok = nullptr;     // pinned [64] (100% async H2D!)
    int32_t* h_decode_pos = nullptr;     // pinned [64] (100% async H2D!)
    float**  d_batch_gdn_ptrs = nullptr; // [60 * 64] batched conv+ssm ptr table (30 KB)
    float**  h_batch_gdn_ptrs = nullptr; // pinned [60 * 64]
    TopKScratchGPU topk_sc;
    float*   d_mtp_h_batch    = nullptr; // [8 * 8192] batched MTP hidden state
    float*   d_spec_inv_temp  = nullptr; // [48] per-row inv_temp for batched MTP stochastic verify
    float*   d_spec_blk_max   = nullptr; // [48 * 64]
    float*   d_spec_blk_sum   = nullptr; // [48 * 64]
    float*   d_spec_out_vals  = nullptr; // [48 * 64]
    int32_t* d_spec_out_idx   = nullptr; // [48 * 64]
    float*   d_spec_out_max   = nullptr; // [48]
    float*   d_spec_out_sum   = nullptr; // [48]

    void allocate(int max_t, int local_vocab, int dev);
    void free_on(int dev);
};

struct CalibHessians;
class VisionEncoder;
struct RgbImage;

struct CalibGpuBuffers {
    bool active = false;
    uint64_t total_tokens = 0;
    int moe_in_rank = 0;
    std::vector<float*> d_H_attn_in;      // [40] on GPU 0: [2048, 2048]
    std::vector<float*> d_H_attn_out[2];  // [40] on GPU r: [2048, 2048]
    std::vector<float*> d_H_moe_in;       // [40] on GPU moe_in_rank: [2048, 2048]
    std::vector<float*> d_hc_attn_diag;   // [40] on GPU 0: [8192]
    std::vector<float*> d_hc_mlp_diag;    // [40] on GPU 0: [8192]
    std::vector<float*> d_route_counts[2];// [40] on GPU r: [256]
    std::vector<float*> d_moe_dn_diag[2]; // [40] on GPU r: [256 * local_inter]
    float* d_H_lm_head = nullptr;         // on GPU 0: [2048, 2048]
};

class RoqEngine : public IModelEngine {
public:
    RoqEngine();
    ~RoqEngine() override;

    void load_roq(const std::string& roq_path, int tp_size = 2,
                  KVCodec kv_codec = KVCodec::ROQ_KV3, int max_ctx = 32768,
                  int max_prefill_chunk = 2048) override;

    // Load official BF16 safetensors directly for exact BF16 reference PPL & logits!
    void load_bf16_reference(const std::string& bf16_dir, int tp_size = 2,
                             int max_ctx = 4096, int max_prefill_chunk = 256) override;

    ModelMetadata metadata() const override;
    const Qwen4Config& config() const { return cfg_; }
    int tp_size() const override { return tp_size_; }
    bool has_mtp() const override { return mtp_[0].present; }
    bool has_vision() const override;
    bool attach_vision_from_dir(const std::string& model_dir) override;
    VisionEncoder* vision() { return vision_.get(); }
    double vram_used_gb() const override;
    int load_lora_adapter(const std::string& name, const std::string& adapter_path, float default_scale = 1.0f) override;
    bool set_active_lora(const std::string& name, float scale_mul = 1.0f) override;
    std::string active_lora_name() const override { return lora_reg_.active_name(); }
    std::vector<std::string> loaded_lora_names() const override { return lora_reg_.loaded_names(); }
    double lora_vram_gb() const override { return lora_reg_.total_vram_gb(); }

    // Create a fresh sequence state (concrete Qwen4 helper + polymorphic IModelEngine override)
    std::unique_ptr<SequenceState> create_state(int max_ctx = -1, KVCodec kvc = KVCodec::ROQ_KV3);
    std::unique_ptr<ISequenceState> create_sequence_state(int max_ctx = -1, KVCodec kvc = KVCodec::FP8) override;

    // Forward tokens through all 40 layers + final mixer + lm_head.
    void forward(const std::vector<int32_t>& tokens, SequenceState& state,
                 std::vector<float>& out_logits, bool return_all_logits = false);
    void forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                 std::vector<float>& out_logits, bool return_all_logits = false) override;

    // Phase 2: On-GPU Activation-Hessian Collection for GPTQ Calibration!
    void start_calib_collection();
    void finish_calib_collection(CalibHessians& out);
    void free_calib_buffers();

    // Fast generation loop supporting both raw autoregressive & native MTP speculative decoding!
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

    // Phase 2: Multimodal Vision + Text Generation (pure C++20/HIP Qwen4 ViT + 3D M-RoPE!)
    std::vector<int32_t> generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                             const std::vector<RgbImage>& images,
                                             int max_new_tokens,
                                             float temperature = 0.0f,
                                             float top_p = 0.95f,
                                             bool use_mtp = false,
                                             int mtp_steps = 3,
                                             std::function<void(int32_t)> on_token = nullptr,
                                             GenMetrics* out_metrics = nullptr) override;

    // Single-token & continuous-batched (B=1..64) greedy decode & decode-graph cleanup
    int32_t decode_step_greedy_graphed(int32_t token_id, SequenceState& state);
    int32_t decode_step_greedy(int32_t token_id, ISequenceState& state) override;
    void decode_batch_greedy(const std::vector<int32_t>& tokens,
                             std::vector<SequenceState*>& states,
                             std::vector<int32_t>& out_next_tokens);
    void decode_batch_greedy(const std::vector<int32_t>& tokens,
                             std::vector<ISequenceState*>& states,
                             std::vector<int32_t>& out_next_tokens) override;
    int max_spec_batch_size() const override { return has_mtp() ? 8 : 0; }
    void prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                          ISequenceState& state,
                          std::vector<float>& out_logits,
                          int checkpoint_rel_pos = -1) override;
    void decode_batch_spec(const std::vector<SpecBatchSeqInput>& seqs,
                           int mtp_steps,
                           std::vector<SpecBatchSeqResult>& out_results) override;
    void destroy_decode_graphs() override;
    double estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const override;

    std::vector<ComponentSensitivity> probe_component_kl_sensitivity(
        const RolloutBundle& bundle, Codec probe_codec = Codec::ROQ_QT20, int max_resp_tokens = 512) override;
    void distill_row_scales(const std::string& roq_path, const RolloutBundle& bundle,
                            int epochs = 3, float lr = 2.5e-3f) override;

private:
    Qwen4Config cfg_;
    int tp_size_ = 2;
    KVCodec default_kv_codec_ = KVCodec::ROQ_KV3;
    int default_max_ctx_ = 32768;
    int max_chunk_ = 512;
    bool is_bf16_ref_ = false;

    std::unique_ptr<RoqReader> roq_reader_;
    std::unique_ptr<SafeTensorsDir> bf16_st_;

    DeviceCodebooks dev_cb_[2];
    DualR9700Comm comm_;
    DualRankRunner dual_runner_;
    hipStream_t stream_[2] = {nullptr, nullptr};
    hipStream_t ple_stream_[2] = {nullptr, nullptr};
    hipEvent_t  ple_ready_[2] = {nullptr, nullptr};

    // Per-rank model weights
    DeviceMatrix embed_tokens_[2]; // Replicated (or host-indexed in BF16 ref)
    DeviceMatrix lm_head_[2];      // TP-column split across vocab
    int local_vocab_[2] = {0, 0};
    int vocab_offset_[2] = {0, 0};
    HCWeightsGPU final_mixer_[2];
    std::vector<LayerWeightsGPU> layers_[2];
    MtpWeightsGPU mtp_[2];
    TieredPLETable ple_table_;

    RankWorkspace ws_[2];
    CalibGpuBuffers calib_;
    std::unique_ptr<VisionEncoder> vision_;

    // Transient per-chunk multimodal injection pointers (non-null ONLY during multimodal prefill!)
    const float*   mm_vis_embeds_[2] = {nullptr, nullptr};
    const int32_t* mm_vis_tok_idx_[2] = {nullptr, nullptr};
    int            mm_vis_count_ = 0;
    const int32_t* mm_mrope_pos3_[2] = {nullptr, nullptr};

    // Captured HIP Graphs for zero-overhead T=1 decode, K-step MTP verify, and MTP draft!
    hipGraphExec_t decode_graph_[2] = {nullptr, nullptr};
    uint64_t       decode_graph_state_id_ = 0;
    hipGraphExec_t verify_graph_[2] = {nullptr, nullptr};
    uint64_t       verify_graph_state_id_ = 0;
    int            verify_graph_K_ = 0;
    hipGraphExec_t mtp_graph_[2] = {nullptr, nullptr};
    uint64_t       mtp_graph_state_id_ = 0;

    // Phase 3: Persistent Cooperative Decode & MTP Mega-Kernel descriptors (1 launch / token!)
    PersistentDecodeArgs* d_pers_args_[2]   = {nullptr, nullptr};
    PersistentLayerDesc*  d_pers_layers_[2] = {nullptr, nullptr};
    uint64_t              pers_state_id_    = 0;
    int                   pers_mrope_delta_ = 0;
    uint64_t              pers_kv_gen_      = 0;
    KVCodec               pers_kv_codec_    = KVCodec::ROQ_KV3;
    int                   pers_grid_        = 64;
    bool                  pers_use_vq_      = false;
    PersistentMtpArgs*    d_pers_mtp_[2]    = {nullptr, nullptr};
    uint64_t              pers_mtp_state_id_ = 0;
    uint64_t              pers_mtp_kv_gen_  = 0;
    int                   pers_mtp_grid_    = 64;
    int                   pers_ver_grid_    = 64;
    int                   pers_mtp_chain_grid_ = 64;

    bool can_use_persistent_decode() const;
    void ensure_persistent_decode(SequenceState& state);
    bool can_use_persistent_mtp() const;
    void ensure_persistent_mtp(SequenceState& state);
    void mtp_chain_draft(int32_t seed_tok, int draft_pos0, int draft_steps,
                         const int32_t* refresh_toks, int refresh_count, int refresh_pos0,
                         SequenceState& state, int32_t* out_drafts);
    void verify_chunk_persistent(const int32_t* tokens, int K, int restore_slot,
                                 SequenceState& state, int32_t* out_argmax_tokens);

    // Internal helpers
    void run_chunk(const int32_t* tokens, int T, SequenceState& state,
                   float* out_logits_host, bool return_all_logits,
                   bool capture_last_hidden = false, bool save_mtp_snaps = false);
    int32_t decode_step_sample(int32_t token_id, SequenceState& state,
                               float temperature, float top_p, std::mt19937& rng);
    void enqueue_rank_chunk(int r, const int32_t* tokens, int T, SequenceState& state,
                            bool use_dev_tok_pos, bool gpu_argmax_only,
                            float* out_local_logits, bool return_all_logits,
                            bool capture_last_hidden, bool save_mtp_snaps = false);
    void verify_chunk_argmax_graphed(const int32_t* tokens, int K, SequenceState& state,
                                     int32_t* out_argmax_tokens, int restore_slot = -1);
    void run_hc_block(int r, const HCWeightsGPU& hc, const float* d_hyper_in,
                      float* d_mixed_out, float* d_inj_w_out, int T,
                      bool norm_rot_already_done = false, bool hc_is_fp16 = false, bool inject_is_part = false);
    void run_linear(int r, const DeviceMatrix& mat, const float* d_in, float* d_out,
                    int T, bool accumulate = false, bool input_already_rotated = false,
                    float epilogue_silu_scale = 0.0f, bool x_is_fp16 = false);
    void lookup_embed_tokens(int r, const int32_t* tokens, int T, float* d_out_hyper,
                             bool from_device_ptr = false);

    // MTP prompt priming & single-step GPU-argmax draft helpers
    void mtp_prefill_chunk(const int32_t* next_tokens, int T, int start_mtp_pos, SequenceState& state);
    int32_t mtp_draft_next(int32_t prev_token, int mtp_pos, SequenceState& state);

    struct Q4DistillCapture {
        int p0 = 0;
        int T_resp = 0;
        std::vector<float*>* d_save_attn = nullptr;
        std::vector<float*>* d_save_moe = nullptr;
    };
    Q4DistillCapture* distill_cap_ = nullptr;
    LoraRegistry lora_reg_;
};

} // namespace roq
