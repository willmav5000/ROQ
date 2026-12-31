// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace roq {

struct DeviceMatrix;

// Parsed Hugging Face PEFT adapter_config.json
struct LoraConfig {
    int         r = 0;
    float       lora_alpha = 0.0f;
    bool        use_rslora = false;
    bool        use_dora = false;
    std::string bias = "none";
    std::string peft_type = "LORA";
    std::string base_model_name;
    std::vector<std::string> target_parameters;
    std::unordered_map<std::string, int>   rank_pattern;
    std::unordered_map<std::string, float> alpha_pattern;
};

// Host-resident unmodified PEFT LoRA weights for one linear projection W [rows, cols]
// OR one 3D MoE expert parameter W [num_experts, rows, cols] (PEFT target_parameters):
//   y = W x + scale * B (A x) [+ bias]
//   2D: A [rank, cols] BF16, B [rows, rank] BF16, bias (optional) [rows] FP32
//   3D MoE (num_experts > 1): A [num_experts, rank, cols] BF16, B [num_experts, rows, rank] BF16
struct LoraProjection {
    std::string           module_name; // Canonical name with "base_model.model." stripped
    int                   num_experts = 1; // 1 = standard 2D linear, >1 = PEFT 3D MoE expert parameter
    int                   rank = 0;        // per-expert rank when num_experts > 1
    int                   rows = 0;        // N (full output features)
    int                   cols = 0;        // K (full input features)
    float                 scale = 1.0f;
    std::vector<uint16_t> a_bf16;          // [num_experts * rank, cols]
    std::vector<uint16_t> b_bf16;          // [rows, rank] (2D) or [num_experts, rows, rank] (3D MoE)
    std::vector<float>    bias_fp32;       // empty or [rows]
};

// Unmodified Hugging Face PEFT LoRA loader (adapter_config.json + adapter_model.safetensors)
class LoraAdapterHost {
public:
    // Load from either a PEFT adapter directory or a single .safetensors file.
    // Throws std::runtime_error on unreadable files or unsupported adapter types (e.g. DoRA).
    void load(const std::string& path);

    const LoraConfig& config() const { return cfg_; }
    const std::unordered_map<std::string, LoraProjection>& projections() const { return projs_; }
    size_t num_projections() const { return projs_.size(); }
    int max_rank() const { return max_rank_; }

    // Lookup by exact canonical name or ordered candidate aliases
    // (automatically handles model.language_model.layers. <-> model.layers. <-> layers. variations)
    const LoraProjection* find(const std::string& key) const;
    const LoraProjection* find_any(const std::vector<std::string>& keys) const;

    // Normalize a raw safetensors key by stripping PEFT prefixes and returning (module_name, kind)
    // kind: "lora_A", "lora_B", "bias", or "" if unrecognized.
    static bool parse_peft_key(const std::string& raw_key, std::string& out_module, std::string& out_kind);

    // Resolve effective scaling factor for a module honoring rank_pattern, alpha_pattern, and use_rslora
    static float compute_scale(const LoraConfig& cfg, const std::string& module_name, int actual_rank);

private:
    LoraConfig cfg_;
    std::unordered_map<std::string, LoraProjection> projs_;
    int max_rank_ = 0;
};

// Per-GPU resident LoRA slot attached directly to a DeviceMatrix (zero overhead when DeviceMatrix::lora == nullptr)
struct LoraSlot {
    uint16_t* d_A = nullptr;      // [rank, cols] (2D) or [num_experts, rank, cols] (3D MoE) BF16
    uint16_t* d_B = nullptr;      // [rows, rank] (2D) or [num_experts, rows, rank] (3D MoE) BF16
    float*    d_bias = nullptr;   // optional [rows] FP32 on device_id
    int       num_experts = 1;    // 1 = standard 2D linear, >1 = PEFT 3D MoE expert parameter
    int       rank = 0;
    int       rows = 0;           // local N
    int       cols = 0;           // local K
    float     base_scale = 1.0f;  // alpha / r (or alpha / sqrt(r))
    float     scale = 1.0f;       // base_scale * active_scale_mul
    int       device_id = 0;
    size_t    vram_bytes = 0;

    void free_gpu();
};

// Per-engine multi-LoRA GPU registry supporting instant (<0.05 ms) adapter hot-swapping
// between base model ("") and any number of loaded adapters across 1..8 GPUs.
class LoraRegistry {
public:
    struct Binding {
        DeviceMatrix* mat = nullptr;
        LoraSlot      slot;
    };

    struct Adapter {
        std::string          name;
        std::string          path;
        float                default_scale = 1.0f;
        int                  max_rank = 0;
        size_t               vram_bytes = 0;
        int                  matched_modules = 0;
        int                  total_adapter_modules = 0;
        std::vector<Binding> bindings;
    };

    ~LoraRegistry() { clear_all(); }

    // Upload helpers (automatically call ensure_lora_scratch so HIP Graph capture never allocates!)
    static LoraSlot upload_full(const LoraProjection& p, int dev);
    static LoraSlot upload_col_split(const LoraProjection& p, int row_start, int local_rows, int dev);
    static LoraSlot upload_row_split(const LoraProjection& p, int col_start, int local_cols, int dev);
    static LoraSlot upload_moe_row_split(const LoraProjection& p, int col_start, int local_cols, int dev);

    // Combine multiple row-concatenated segments (e.g. q_proj + k_proj + v_proj -> qkv_fused,
    // or gate_proj + up_proj -> gate_up, or Qwen4 in_proj_qkv [Q_r, K_r, V_r]) into one LoraSlot.
    // Any seg[i] may be nullptr (meaning that segment has no LoRA delta).
    // Returns an empty slot (d_A == nullptr) if all segs are nullptr.
    static LoraSlot upload_segments_col_split(
        const std::vector<const LoraProjection*>& segs,
        const std::vector<int>& seg_row_starts,
        const std::vector<int>& seg_local_rows,
        int dev);

    // Register an already-uploaded adapter (replaces existing adapter with same name if present)
    void register_adapter(Adapter&& adapter);

    // Activate adapter by name ("" = disable LoRA and restore base model with zero overhead).
    // Returns false if name is non-empty and not loaded.
    bool set_active(const std::string& name, float scale_mul = 1.0f);

    const std::string& active_name() const { return active_name_; }
    float active_scale() const { return active_scale_; }
    bool has_active() const { return !active_name_.empty(); }
    std::vector<std::string> loaded_names() const;
    double total_vram_gb() const;

    // Free all GPU slots and clear all DeviceMatrix::lora pointers
    void clear_all();

private:
    std::unordered_map<std::string, Adapter> adapters_;
    std::string active_name_;
    float       active_scale_ = 1.0f;

    void unbind_active();
};

// ============================================================================
// AMD RDNA 4 (gfx1201) Wave32 LoRA HIP Kernel Launchers (SCR=0B, HIP-Graph safe)
// ============================================================================

// Pre-allocate per-device intermediate z=[max_T, max_rank] buffer outside HIP Graph capture.
void ensure_lora_scratch(int device_id, int max_T = 4096, int max_rank = 256);

// Accumulate unmodified PEFT LoRA delta directly into FP32 output y:
//   y[m * y_stride + y_col_offset + n] += (lora.scale * extra_scale) * (B[n] . (A x[m])) [+ bias[n]]
// Works for arbitrary T >= 1, rank >= 1, rows >= 1, cols >= 1, y_stride >= y_col_offset + rows.
// Automatically selects Wave32 decode kernels (T <= 8) or gfx1201 BF16 WMMA kernels (T > 8).
void launch_lora_add(const float* d_x, const LoraSlot& lora,
                     float* d_y, int T, int y_stride, int y_col_offset,
                     hipStream_t stream, float extra_scale = 1.0f);

// PEFT 3D target_parameters routed-MoE expert down-proj LoRA (SCR=0B, deterministic, HIP-Graph safe):
//   d_out[t, h] += sum_{k=0..top_k-1} topk_w[t,k] * scale * (B[e, h, :] . (A[e, :, :] @ d_inter[slot, :]))
// Split into stage1 (reads unrotated d_inter -> d_z) and stage2 (accumulates d_z @ B_e -> d_out)
// so callers that rotate d_inter in-place for down_proj can run stage1 before rotation and stage2 after!
void launch_lora_moe_down_stage1(const float* d_inter,
                                 const int32_t* d_slot_to_sorted, // nullptr if d_inter is [T, inter_slot_stride, K]
                                 const int32_t* d_topk_ids,
                                 const float* d_topk_w,
                                 const LoraSlot& lora,
                                 int T, int top_k, int inter_slot_stride,
                                 hipStream_t stream, float extra_scale = 1.0f);

void launch_lora_moe_down_stage2(const int32_t* d_topk_ids,
                                 const LoraSlot& lora,
                                 float* d_out,
                                 int T, int top_k,
                                 hipStream_t stream);

void launch_lora_moe_down_add(const float* d_inter,
                              const int32_t* d_slot_to_sorted,
                              const int32_t* d_topk_ids,
                              const float* d_topk_w,
                              const LoraSlot& lora,
                              float* d_out,
                              int T, int top_k, int inter_slot_stride,
                              hipStream_t stream, float extra_scale = 1.0f);

} // namespace roq
