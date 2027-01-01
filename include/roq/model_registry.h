// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/format.h"
#include "roq/media.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace roq {

struct RolloutBundle;

// ROQ v3: Per-component exact ΔKL sensitivity entry returned by any IModelEngine
struct ComponentSensitivity {
    int         layer = 0;
    std::string comp;
    int64_t     rows = 0;
    int64_t     cols = 0;
    double      delta_kl = 0.0;
};

// Shared generation metrics reported by every architecture engine
struct GenMetrics {
    int    prompt_tokens = 0;
    int    cached_tokens = 0;
    int    prefill_tokens = 0;
    int    generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    bool   mtp_enabled = false;
    int    mtp_drafted = 0;
    int    mtp_accepted = 0;
    int    mtp_verify_steps = 0;
    double mtp_accept_rate = 0.0;
    double vram_used_gb = 0.0;
};

// Registered model architecture families (100% AMD RDNA 4 gfx1201 native)
enum class ModelArch : uint32_t {
    UNKNOWN       = 0,
    QWEN4         = 1, // Qwen/Qwen4-35B-A3B (Hybrid GDN + QSA + HC + 256E MoE + PLE + ViT + MTP)
    MISTRAL5      = 2, // mistralai/NemoChonk-{Nano-95B-A7B,Flash-422B-A24B} (DSA + 512E Latent MoE + Tekken + Pixtral)
    INKLING2      = 3, // thinkingmachines/Inkling-2-Mini (Looped AttnRes + SWA + sconv + 128E MoE)
    MUSE_GLIMMER  = 4, // meta-models/Muse-Glimmer-1.5-30B (Dense 3:1 SWA/Global GQA + SwiGLU + ViT-G/14)
    DEEPSEEK_V4   = 5, // deepseek-ai/DeepSeek-V4.1-Flash-1214 (CSA2 + mHC + Engram + 384E MoE + ViT)
    LFM3          = 6, // LiquidAI/LFM3-{Omni-2B,VL-2B,Audio-2B,1.7B} (Tri-Hybrid ShortConv-7 + SWA/GQA + Vision/Video + Audio I/O)
    LFM2          = 7, // LiquidAI/LFM2 & LFM2.5 (Dense, 32E/64E MoE, SigLIP2 VL — ShortConv-3 + GQA)
    HY_V4_FLASH   = 8, // tencent/Hy4.1-flash (42L iHC + Hybrid Gated MLA DSA/SWA + 512E LatentMoE + Engram + 27L ViT)
};

const char* model_arch_name(ModelArch arch);
ModelArch parse_model_arch(const std::string& name);

// Model-agnostic metadata exposed to CLI, HTTP server, and benchmark suite
struct ModelMetadata {
    ModelArch   arch = ModelArch::UNKNOWN;
    std::string arch_name = "unknown";
    std::string model_name;
    int         vocab_size = 0;
    int         hidden_size = 0;
    int         num_layers = 0;
    int         max_position_embeddings = 1048576;
    int         num_attention_heads = 0;
    int         num_kv_heads = 0;
    int         head_dim = 0;
    int         num_experts = 0;
    int         experts_per_tok = 0;
    int32_t     eos_token_id = 0;
    int32_t     im_end_token_id = 0;
    bool        has_mtp = false;
    bool        has_vision = false;
    bool        has_audio = false;
    bool        has_audio_out = false;
};

// Model-agnostic per-request state (KV caches, recurrent states, dynamic context growth)
class ISequenceState {
public:
    virtual ~ISequenceState() = default;

    virtual int get_cur_pos() const = 0;
    virtual int get_max_ctx() const = 0;
    virtual int get_kv_capacity() const = 0;
    virtual KVCodec get_kv_codec() const = 0;
    virtual bool ensure_capacity(int needed_tokens) = 0;
    virtual void reset_state() = 0;

    // Optional O(1) prefix-cache rollback (returns true only when bit-exact rollback is valid)
    virtual bool truncate_to(int new_pos) { return new_pos == get_cur_pos(); }
    // True when MTP auxiliary KV state is synced to cur_pos for lossless multi-turn MTP prefix reuse
    virtual bool is_mtp_synced() const { return false; }
    // Longest bit-exact reusable prefix length <= lcp (supports full match, prefill checkpoints, or pure-KV rewind)
    virtual int best_reusable_prefix(int lcp, bool want_mtp) const {
        int cur = get_cur_pos();
        if (cur > 0 && lcp >= cur && (!want_mtp || is_mtp_synced())) return cur;
        return 0;
    }
    // Save a lightweight host-RAM recurrent checkpoint at current cur_pos (0 VRAM) for partial-prefix reuse
    virtual bool needs_prefill_checkpoint() const { return false; }
    virtual void save_checkpoint() {}

    // Used by 256K -> 1M context stress tests to populate KV/indexer state cleanly
    virtual void debug_populate_to_pos(int pos) = 0;
};

// Per-sequence input descriptor for continuous-batched speculative decoding (B = 1..8)
struct SpecBatchSeqInput {
    ISequenceState* state       = nullptr;
    int32_t         last_tok    = 0;     // Anchor token (already emitted, not yet committed to KV)
    int             max_emit    = 1;     // Remaining token budget for this request
    float           temperature = 0.0f;  // <= 1e-5 => exact greedy; > 0 => lossless speculative rejection sampling
    float           top_p       = 0.95f;
    uint64_t        rng_seed    = 42ULL; // Advancing per-request RNG seed
    int32_t         eos_id      = -1;    // Optional primary EOS ID for exact KV commit truncation
};

// Per-sequence result returned from one batched speculative step
struct SpecBatchSeqResult {
    std::vector<int32_t> tokens;         // Accepted draft tokens + 1 bonus/corrected token (1..k+1)
    std::vector<int32_t> fed_tokens;     // Exact tokens committed into KV cache during this step
    int                  drafted  = 0;   // Draft tokens verified this step
    int                  accepted = 0;   // Draft tokens accepted this step
};

// Model-agnostic AMD gfx1201 inference engine interface implemented by each architecture plug-in
class IModelEngine {
public:
    virtual ~IModelEngine() = default;

    virtual void load_roq(const std::string& roq_path, int tp_size = 2,
                          KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                          int max_prefill_chunk = 2048) = 0;

    // Multi-GPU layer-split Pipeline Parallelism (--pp N, N = 1..8, e.g. 3x R9700 = 96 GB VRAM!)
    virtual void load_roq_pp(const std::string& roq_path, int pp_size,
                             KVCodec kv_codec = KVCodec::FP8, int max_ctx = 1048576,
                             int max_prefill_chunk = 2048) {
        if (pp_size <= 1) {
            load_roq(roq_path, 1, kv_codec, max_ctx, max_prefill_chunk);
            return;
        }
        throw std::runtime_error("Pipeline layer splitting (--pp " + std::to_string(pp_size) +
                                 ") is not yet implemented for architecture '" + metadata().arch_name + "'");
    }

    virtual void load_bf16_reference(const std::string& model_dir, int tp_size = 2,
                                     int max_ctx = 4096, int max_prefill_chunk = 256) = 0;

    virtual ModelMetadata metadata() const = 0;
    virtual int tp_size() const = 0;
    virtual int pp_size() const { return 1; }
    virtual bool supports_pipeline_parallel() const { return false; }
    virtual bool has_mtp() const = 0;
    virtual int  default_mtp_steps() const { return 3; }
    virtual bool attach_mtp_from_dir(const std::string& /*model_dir*/) { return has_mtp(); }
    virtual bool has_vision() const = 0;
    virtual bool has_audio() const { return false; }
    virtual bool supports_audio_output() const { return false; }
    virtual bool supports_native_video() const { return false; }
    // Attach vision/audio weights dynamically from a SafeTensors checkpoint directory (quantized to ROQ-FP8M on GPU 0)
    // so existing .roq checkpoints without embedded multimodal tensors gain vision/video/audio immediately!
    virtual bool attach_vision_from_dir(const std::string& /*model_dir*/) { return has_vision(); }
    virtual std::string image_placeholder_text() const { return "<|vision_start|><|image_pad|><|vision_end|>"; }
    virtual std::string video_placeholder_text() const { return image_placeholder_text(); }
    virtual std::string audio_placeholder_text() const { return "<|audio|>"; }
    virtual ImageSpec vision_image_spec() const { return {}; }
    virtual AudioSpec audio_spec() const { return {}; }
    virtual VideoSpec video_spec() const { return {}; }
    virtual double vram_used_gb() const = 0;

    // Unmodified Hugging Face PEFT LoRA / rsLoRA runtime adapter support (hot-swappable, 0 overhead when inactive)
    virtual int load_lora_adapter(const std::string& /*name*/, const std::string& /*adapter_path*/,
                                  float /*default_scale*/ = 1.0f) {
        throw std::runtime_error("LoRA adapters are not yet implemented for architecture '" +
                                 metadata().arch_name + "'");
    }
    virtual bool set_active_lora(const std::string& name, float /*scale_mul*/ = 1.0f) {
        return name.empty();
    }
    virtual std::string active_lora_name() const { return ""; }
    virtual std::vector<std::string> loaded_lora_names() const { return {}; }
    virtual bool has_active_lora() const { return !active_lora_name().empty(); }
    virtual double lora_vram_gb() const { return 0.0; }

    // Create a fresh per-request sequence state (dynamic 16K -> max_ctx KV allocation)
    virtual std::unique_ptr<ISequenceState> create_sequence_state(int max_ctx = -1,
                                                                  KVCodec kvc = KVCodec::FP8) = 0;

    // Prefill / chunked forward pass returning last-token [V] or all-token [T, V] logits
    virtual void forward(const std::vector<int32_t>& tokens, ISequenceState& state,
                         std::vector<float>& out_logits, bool return_all_logits = false) = 0;

    // Single-token & continuous-batched (B=1..64) greedy decode
    virtual int32_t decode_step_greedy(int32_t token_id, ISequenceState& state) = 0;
    virtual void decode_batch_greedy(const std::vector<int32_t>& tokens,
                                     std::vector<ISequenceState*>& states,
                                     std::vector<int32_t>& out_next_tokens) = 0;
    virtual void destroy_decode_graphs() = 0;

    // Continuous-batched speculative decoding (B = 1..8, greedy & stochastic!)
    // Returns 0 when this architecture does not support batched speculative decoding.
    virtual int max_spec_batch_size() const { return 0; }

    // Prefill suffix_tokens and initialize/sync auxiliary drafter state for speculative batch admission.
    // Returns last-token [V] logits in out_logits; optionally saves prefill checkpoint at checkpoint_rel_pos.
    virtual void prefill_for_spec(const std::vector<int32_t>& suffix_tokens,
                                  ISequenceState& state,
                                  std::vector<float>& out_logits,
                                  int /*checkpoint_rel_pos*/ = -1) {
        forward(suffix_tokens, state, out_logits, false);
    }

    // Step B concurrent sequences (1 <= B <= max_spec_batch_size()) through ONE shared-weight
    // speculative draft + batched target verify + O(1) rollback + drafter commit cycle!
    virtual void decode_batch_spec(const std::vector<SpecBatchSeqInput>& /*inputs*/,
                                   int /*mtp_steps*/,
                                   std::vector<SpecBatchSeqResult>& /*out_results*/) {
        throw std::runtime_error("decode_batch_spec not implemented for " + metadata().arch_name);
    }

    // End-to-end text and multimodal generation
    virtual std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                          int max_new_tokens,
                                          float temperature = 0.0f,
                                          float top_p = 0.95f,
                                          bool use_mtp = false,
                                          int mtp_steps = 3,
                                          std::function<void(int32_t)> on_token = nullptr,
                                          GenMetrics* out_metrics = nullptr) = 0;

    // Generation reusing a caller-owned sequence state (supports bit-exact prefix KV caching!)
    virtual std::vector<int32_t> generate_with_state(const std::vector<int32_t>& prompt_ids,
                                                     ISequenceState& /*state*/,
                                                     int /*cached_prefix_len*/,
                                                     int max_new_tokens,
                                                     float temperature = 0.0f,
                                                     float top_p = 0.95f,
                                                     bool use_mtp = false,
                                                     int mtp_steps = 3,
                                                     std::function<void(int32_t)> on_token = nullptr,
                                                     GenMetrics* out_metrics = nullptr,
                                                     std::vector<int32_t>* /*out_fed_tokens*/ = nullptr,
                                                     int /*checkpoint_pos*/ = -1) {
        return generate(prompt_ids, max_new_tokens, temperature, top_p, use_mtp, mtp_steps,
                        std::move(on_token), out_metrics);
    }

    virtual std::vector<int32_t> generate_multimodal(const std::vector<int32_t>& prompt_ids,
                                                     const std::vector<RgbImage>& images,
                                                     int max_new_tokens,
                                                     float temperature = 0.0f,
                                                     float top_p = 0.95f,
                                                     bool use_mtp = false,
                                                     int mtp_steps = 3,
                                                     std::function<void(int32_t)> on_token = nullptr,
                                                     GenMetrics* out_metrics = nullptr) = 0;

    // Multimodal generation with separate images and native video clips (temporal-2 tubelets where supported)
    virtual std::vector<int32_t> generate_multimodal_media(const std::vector<int32_t>& prompt_ids,
                                                           const std::vector<RgbImage>& images,
                                                           const std::vector<VideoClip>& videos,
                                                           int max_new_tokens,
                                                           float temperature = 0.0f,
                                                           float top_p = 0.95f,
                                                           bool use_mtp = false,
                                                           int mtp_steps = 3,
                                                           std::function<void(int32_t)> on_token = nullptr,
                                                           GenMetrics* out_metrics = nullptr) {
        if (videos.empty()) {
            return generate_multimodal(prompt_ids, images, max_new_tokens, temperature, top_p,
                                       use_mtp, mtp_steps, std::move(on_token), out_metrics);
        }
        std::vector<RgbImage> combined = images;
        for (const auto& vc : videos) {
            for (const auto& fr : vc.frames) combined.push_back(fr);
        }
        return generate_multimodal(prompt_ids, combined, max_new_tokens, temperature, top_p,
                                   use_mtp, mtp_steps, std::move(on_token), out_metrics);
    }

    // Full omni generation: text + images + videos + audio input -> text tokens (+ optional synthesized 24kHz audio output)
    virtual std::vector<int32_t> generate_omni(const std::vector<int32_t>& prompt_ids,
                                               const std::vector<RgbImage>& images,
                                               const std::vector<VideoClip>& videos,
                                               const std::vector<AudioClip>& /*audios*/,
                                               int max_new_tokens,
                                               float temperature = 0.0f,
                                               float top_p = 0.95f,
                                               bool use_mtp = false,
                                               int mtp_steps = 3,
                                               std::function<void(int32_t)> on_token = nullptr,
                                               GenMetrics* out_metrics = nullptr,
                                               bool /*want_audio_out*/ = false,
                                               AudioClip* /*out_audio*/ = nullptr) {
        if (images.empty() && videos.empty()) {
            return generate(prompt_ids, max_new_tokens, temperature, top_p,
                            use_mtp, mtp_steps, std::move(on_token), out_metrics);
        }
        return generate_multimodal_media(prompt_ids, images, videos, max_new_tokens, temperature, top_p,
                                         use_mtp, mtp_steps, std::move(on_token), out_metrics);
    }

    // Exact KV-cache footprint estimator in GB at target_ctx tokens
    virtual double estimate_kv_vram_gb(int target_ctx, KVCodec kvc) const = 0;

    // ROQ v3: Per-component exact ΔKL sensitivity probe on loaded reference engine
    virtual std::vector<ComponentSensitivity> probe_component_kl_sensitivity(
        const RolloutBundle& /*bundle*/, Codec /*probe_codec*/ = Codec::ROQ_QT20, int /*max_resp_tokens*/ = 512) {
        throw std::runtime_error("probe_component_kl_sensitivity not implemented for " + metadata().arch_name);
    }

    // ROQ v3 Stage-2: Whole-model Top-64 Dynamic-KL Row-Scale Distillation (patches .roq in-place, 0 extra bytes!)
    virtual void distill_row_scales(const std::string& /*roq_path*/, const RolloutBundle& /*bundle*/,
                                    int /*epochs*/ = 3, float /*lr*/ = 2.5e-3f) {
        throw std::runtime_error("distill_row_scales not implemented for " + metadata().arch_name);
    }

    // Cooperative request/shutdown cancellation check (polled between prefill chunks & decode steps)
    void set_cancel_check(std::function<bool()> fn) { cancel_check_ = std::move(fn); }
    bool is_cancelled() const { return cancel_check_ && cancel_check_(); }

protected:
    std::function<bool()> cancel_check_;
};

// Plug-in descriptor registered in ModelRegistry
struct ArchDescriptor {
    ModelArch   arch = ModelArch::UNKNOWN;
    std::string name;
    std::string display_name;
    std::string summary;
    bool        engine_ready = false;
    std::function<std::unique_ptr<IModelEngine>()> create_engine;
};

// Central multi-architecture registry with auto-detection from .roq headers & HF/Mistral configs
class ModelRegistry {
public:
    static ModelRegistry& instance();

    void register_arch(ArchDescriptor desc);
    const ArchDescriptor* find(ModelArch arch) const;
    const ArchDescriptor* find(const std::string& name) const;
    std::vector<ArchDescriptor> list() const;

    // Auto-detect model family from config.json / params.json text, a .roq file, or a model directory
    static ModelArch detect_arch_from_json(const std::string& json_text);
    static ModelArch detect_arch_from_roq(const std::string& roq_path);
    static ModelArch detect_arch_from_dir(const std::string& model_dir);

    // Construct an unloaded engine for `arch`
    std::unique_ptr<IModelEngine> create_engine(ModelArch arch) const;

    // Auto-detect architecture from `.roq` metadata and load cleanly on 1x..Nx AMD R9700 (TP or PP)
    std::unique_ptr<IModelEngine> open_roq(const std::string& roq_path,
                                           int tp_size = 2,
                                           KVCodec kv_codec = KVCodec::FP8,
                                           int max_ctx = 1048576,
                                           int max_prefill_chunk = 2048,
                                           ModelArch force_arch = ModelArch::UNKNOWN,
                                           int pp_size = 1) const;

    // Auto-detect architecture from a BF16/FP8 SafeTensors directory and load reference engine
    std::unique_ptr<IModelEngine> open_bf16_reference(const std::string& model_dir,
                                                      int tp_size = 2,
                                                      int max_ctx = 4096,
                                                      int max_prefill_chunk = 256,
                                                      ModelArch force_arch = ModelArch::UNKNOWN) const;

private:
    ModelRegistry();
    std::vector<ArchDescriptor> archs_;
};

// Built-in architecture registration entry point (linked unconditionally so static-lib plugins never get stripped)
void register_builtin_architectures(ModelRegistry& reg);

} // namespace roq
