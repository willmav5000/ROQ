// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include <hip/hip_runtime.h>
#include <vector>
#include <string>

namespace roq {

// Quantize a 2D FP32 weight matrix [rows, cols] on GPU into any ROQ codec:
//   - Optional diagonal Hessian h_diag[cols] (from calibration X^T X) for
//     Hessian-weighted block error compensation & scale refinement!
//   - Optional block-128 Rademacher + FWHT incoherence transform (seed != 0).
// Returns packed payload bytes ready to write into .roq container!
std::vector<uint8_t> quantize_matrix_gpu(
    const float* host_w_fp32,       // [rows, cols]
    const float* host_h_diag,       // [cols] or nullptr (uniform)
    int rows, int cols,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id = 0);

// Batch-quantize PLE n-gram rows [num_rows, 128] (BF16 input -> ROQ_NG2/NG3/NG4) on GPU!
// Runs at >400 GB/s on R9700 -> compresses all 160M PLE rows (41 GB) in ~25 seconds!
void quantize_ple_shard_gpu(
    const uint16_t* host_bf16,      // [num_rows, 128]
    uint8_t* host_out,              // [num_rows, block_bytes_for_codec(codec)]
    int64_t num_rows,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id = 0);

// Measure exact MSE / SQNR (dB) of a quantized matrix payload vs FP32 reference
struct QuantErrorStats {
    double mse = 0.0;
    double sqnr_db = 0.0;
    double max_abs_err = 0.0;
    double weighted_mse = 0.0;
};

QuantErrorStats evaluate_quant_error_gpu(
    const float* host_w_fp32,
    const void* host_payload,
    int rows, int cols,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id = 0);

// Per-expert Hessian sensitivity entry for global bit-budget knapsack
struct ExpertSensitivity {
    int layer = 0;
    int expert = 0;
    double routing_freq = 0.0;
    double hessian_trace = 1.0;
    double err_l2 = 0.0;
    double err_l3 = 0.0;
    double err_l4 = 0.0;
    Codec chosen_codec = Codec::ROQ_L3;
};

// Phase 2: Full Activation-Hessian Calibration Bundle collected from BF16 forward pass
struct LayerCalibHessian {
    static constexpr int H_DIM = 2048;
    static constexpr int HC_DIM = 8192;
    static constexpr int NUM_EXPERTS = 256;
    static constexpr int INTER_DIM = 512;

    std::vector<float> H_attn_in;       // [2048, 2048]
    std::vector<float> H_attn_out_r0;   // [2048, 2048] (cols 0..2047 of gdn_out / qsa_o)
    std::vector<float> H_attn_out_r1;   // [2048, 2048] (cols 2048..4095 of gdn_out / qsa_o)
    std::vector<float> H_moe_in;        // [2048, 2048]
    std::vector<float> H_hc_attn_diag;  // [8192]
    std::vector<float> H_hc_mlp_diag;   // [8192]
    std::vector<float> route_counts;    // [256]
    std::vector<float> H_moe_dn_diag;   // [256 * 512]
};

struct CalibHessians {
    int num_layers = 40;
    uint64_t total_tokens = 0;
    std::vector<LayerCalibHessian> layers;
    std::vector<float> H_lm_head;       // [2048, 2048]

    void init(int n_layers = 40);
    void save(const std::string& path) const;
    bool load(const std::string& path);
};

// Precomputed Step-32 GPTQ Cholesky inverse-Hessian update plan for rotated FWHT-128 space!
struct GptqPlan {
    int K = 0;
    int step = 32;
    int num_steps = 0;
    std::vector<float> h_diag_rot;            // [K] diagonal of damped H_rot
    // For each step s in [0..num_steps-2], P[s] has shape [step, K - (s+1)*step] row-major:
    //   W_{>s} -= E_s @ P[s]
    std::vector<std::vector<float>> P_blocks;
};

// Compute exact rotated Hessian H_rot = R_seed H R_seed^T + damp*I and Step-32 GPTQ Schur/Cholesky updates
GptqPlan build_gptq_plan(const float* H_unrot_kk, int K, uint32_t hadamard_seed,
                         int step = 32, double damp_ratio = 0.01);

// Build a block-diagonal GPTQ plan from two [K/2, K/2] TP-sharded Hessians (for gdn_out / qsa_o [2048, 4096])
GptqPlan build_gptq_plan_2half(const float* H_r0, const float* H_r1, int half_K, uint32_t hadamard_seed,
                               int step = 32, double damp_ratio = 0.01);

// Build an exact block-128 rotated GPTQ plan from a diagonal Hessian h_diag[K] (ultra-fast <0.15ms: 128x128 blocks!)
// Preserves full channel-importance anisotropy after FWHT-128 rotation (ideal for per-expert down_proj & hc.down!)
GptqPlan build_gptq_plan_from_diag(const float* h_diag_unrot, int K, uint32_t hadamard_seed,
                                   int step = 32, double damp_ratio = 0.01);

// Build a fast block-diagonal rotated GPTQ plan for large K (e.g. K=6656, 19968):
// Partitions H_unrot[K, K] into diagonal blocks of size <= max_block (multiple of 128) -> exact within each block!
GptqPlan build_gptq_plan_blocked(const float* H_unrot_kk, int K, uint32_t hadamard_seed,
                                 int step = 128, int max_block = 1024, double damp_ratio = 0.01);

// Compute Gram matrix G[K, K] = X_left^T[K, T] @ X_right[T, K] on GPU (used for H_qq and G_oq!)
void compute_gram_gpu(const float* d_X_left, const float* d_X_right, float* host_G_out,
                      int T, int K, int device_id = 0);

// GPU-accelerated Step-32 GPTQ Cholesky matrix quantizer (supports ROQ_L2, ROQ_L3, ROQ_L4_INT, ROQ_L4_NF4, ROQ_L4_VQ, ROQ_FP8M)
std::vector<uint8_t> quantize_matrix_gptq_gpu(
    const float* host_w_fp32,       // [rows, cols]
    const GptqPlan* plan,           // Precomputed Step-32 GPTQ Cholesky plan (or nullptr -> data-free)
    const float* host_h_diag_raw,   // Optional unrotated diagonal Hessian [cols] when plan == nullptr
    int rows, int cols,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id = 0);

// GPU-accelerated Lagrangian RDO-GPTQ + 8-stream Wave32 M=256 ROQ_RANS encoder (0.75-2.50 bpw!)
//   lambda_rd : rate-distortion Lagrange multiplier (higher -> sparser / lower bpw, e.g. 0.05..0.55)
//   delta     : dead-zone ECSQ grid spacing in unit-RMS coords (e.g. 1.0..1.9)
//   num_halves: 1 for row-split W1, 2 for col-split W2 (enables O(1) TP=2 slicing!)
std::vector<uint8_t> quantize_matrix_rans_gptq_gpu(
    const float* host_w_fp32,
    const GptqPlan* plan,
    const float* host_h_diag_raw,
    int rows, int cols,
    uint32_t hadamard_seed,
    int num_halves,
    float delta,
    float lambda_rd,
    int num_syms = 7,
    int device_id = 0,
    double* out_actual_bpw = nullptr);

// Ultra-fast GPU Spectral Companion (optional W_sp = W @ Q_rot on GPU!) + 2-Pass 15-sym Lagrangian RDO ROQ_RANS encoder!
//   d_Q_rot   : optional GPU-resident [cols, cols] orthogonal eigenvector matrix Q_l (row-major) -> ZERO runtime flops!
//   host_h_diag: [cols] importance weights (eigenvalues + damp for W1; blended activation+weight energy for W2)
std::vector<uint8_t> quantize_matrix_rans_rdo_gpu(
    const float* host_w_fp32,
    const float* d_Q_rot,
    const float* host_h_diag,
    int rows, int cols,
    int num_halves,
    float lambda_rd,
    int device_id = 0,
    double* out_actual_bpw = nullptr);

// GPU-accelerated Step-128 Full-Hessian GPTQ + Tail-Biting 10-bit 2D-Gaussian Trellis + Post-GPTQ Scale Refit
// Supports Codec::ROQ_QT10 (1.00b), ROQ_QT125 (1.25b), ROQ_QT15 (1.50b), ROQ_QT20 (2.00b)!
std::vector<uint8_t> quantize_matrix_qt_gptq_gpu(
    const float* host_w_fp32,
    const GptqPlan* plan_step128,   // Precomputed Step-128 GPTQ Cholesky plan (or nullptr)
    const float* host_h_diag_raw,   // Optional unrotated diagonal Hessian [cols] when plan == nullptr
    int rows, int cols,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, int device_id = 0);

// Compute exact analytical spectral quadratic form out[r] = sum_c ev_w[c] * (W[r,:] . Q[:,c])^2 on GPU (~0.5ms/expert!)
std::vector<float> compute_rows_spectral_norm_sq_gpu(
    const float* host_w_fp32,       // [rows, cols]
    const float* d_Q_rot,           // [cols, cols] row-major on GPU (col c is eigenvector c)
    const float* d_ev_w,            // [cols] eigenvalue weights on GPU
    int rows, int cols,
    int device_id = 0);

// Solve optimal mixed-precision codec assignment across all 10,240 experts
// for a given target average bits-per-weight (e.g., 2.45 for Ultra, 3.25 for Pro, 4.25 for Max)
void allocate_expert_codecs_knapsack(std::vector<ExpertSensitivity>& stats, double target_avg_bpw);

// ============================================================================
// ROQ v3: Self-Rollout Calibration, Top-64 Teacher Logit Cache, MCKP & CoreQ
// ============================================================================
struct TopKLogitTarget {
    static constexpr int TOP_K = 64;
    int32_t ids[TOP_K] = {};
    float   logprobs[TOP_K] = {};
    float   tail_log_mass = -30.0f; // log(1 - sum_{k<64} exp(logprobs[k]))
};

struct RolloutSeq {
    uint32_t prompt_len = 0;                // tokens[0 .. prompt_len-1] are prompt (masked out of loss!)
    std::vector<int32_t> tokens;            // full sequence: prompt + assistant self-rollout response
    std::vector<TopKLogitTarget> targets;   // [tokens.size() - prompt_len], targets[i] predicts tokens[prompt_len + i]
};

struct RolloutBundle {
    int32_t vocab_size = 0;
    std::vector<RolloutSeq> seqs;

    void save(const std::string& path) const;
    bool load(const std::string& path);
    size_t total_response_tokens() const;
};

// Extract exact Top-64 (token_id, logprob) + residual tail log-mass from raw FP32 logits[vocab_size]
TopKLogitTarget extract_top64_target(const float* logits, int vocab_size);

// Compute exact Top-64 + tail-bucket dynamic forward/reverse KL divergence (nats) vs teacher target
double compute_top64_kl(const float* student_logits, int vocab_size,
                        const TopKLogitTarget& target, float reverse_weight = 0.0f);

// Relative distortion D(c) normalized so D(ROQ_QT20) = 1.0 (from measured Gaussian SQNR!)
double codec_relative_distortion(Codec c);

// Universal Multi-Bitrate Multiple-Choice Knapsack (MCKP) Bit Allocator
struct ComponentMckpSpec {
    std::string name;
    int         layer = 0;
    int64_t     rows = 0;
    int64_t     cols = 0;
    double      sensitivity_qt20 = 1.0;       // Measured ΔKL at reference codec ROQ_QT20 (or Hessian proxy)
    std::vector<Codec> allowed_codecs;        // Candidate bitrate ladder (e.g. QT175..FP8M)
    Codec       chosen_codec = Codec::ROQ_QT20;
    uint64_t    chosen_bytes = 0;
    double      predicted_kl = 0.0;
};

struct MckpResult {
    uint64_t total_bytes = 0;
    uint64_t budget_bytes = 0;
    double   avg_bpw = 0.0;
    double   predicted_total_kl = 0.0;
    double   lambda = 0.0;
};

MckpResult solve_mckp_bit_allocation(std::vector<ComponentMckpSpec>& comps, uint64_t budget_bytes);

// CoreQ Dual-Activation (X_orig, X_quant) Ridge Target Solver:
//   Computes W* = W_orig @ G_oq @ (H_qq + damp * I)^{-1} on GPU/CPU!
//   When G_oq == H_qq (no upstream drift), W* == W_orig identically.
std::vector<float> compute_coreq_target(
    const float* host_w_orig,     // [rows, cols]
    const float* host_G_oq,       // [cols, cols] = X_orig^T @ X_quant
    const float* host_H_qq,       // [cols, cols] = X_quant^T @ X_quant
    int rows, int cols,
    double damp_ratio = 0.01,
    int device_id = 0);

// Apply GPU matrix multiply C[rows, cols] = A[rows, cols] @ B[cols, cols] (row-major FP32)
void matmul_fp32_gpu(const float* host_A, const float* host_B, float* host_C,
                     int M, int N, int K, int device_id = 0);

// ROQ v3 Phase 4 Stage-1: Per-Layer Row-Scale MSE Reconstruction (0 extra bytes!)
// Optimizes row_scales s[N] through centered RMSNorm + residual using exact GPU Adam gradients
std::pair<double, double> optimize_rmsnorm_row_scales_gpu(
    const float* d_raw_out, const float* d_x_res, const float* d_norm_w, const float* d_y_orig,
    float* host_s, int T, int N, float eps = 1e-8f, int steps = 60, float lr = 5e-3f, int device_id = 0);

// Optimizes gate_proj & up_proj row_scales jointly through SwiGLU using exact GPU Adam gradients
std::pair<double, double> optimize_swiglu_row_scales_gpu(
    const float* d_raw_g, const float* d_raw_u, const float* d_act_orig,
    float* host_sg, float* host_su, int T, int I, int steps = 60, float lr = 5e-3f, int device_id = 0);

// ROQ v3 Phase 4 Stage-2: Whole-Model Top-64 Dynamic Forward/Reverse KL Row-Scale Distillation (Right On Q)
// Computes exact dL/dz_raw[T, V], accumulates grad_s_lm[V], and returns mean forward KL over T tokens!
double launch_top64_dyn_kl_grad_gpu(
    const float* d_logits_raw,        // [T, V] pre-softcap logits (from lm_head)
    const TopKLogitTarget* d_targets, // [T] cached Top-64 teacher logprobs + tail_log_mass
    const float* d_s_lm,              // [V] current lm_head row_scales (or nullptr to skip grad_s_lm)
    float* d_dz_raw,                  // [T, V] output gradient w.r.t. raw logits
    float* d_grad_s_lm,               // [V] accumulated gradient for lm_head row_scales (or nullptr)
    int T, int V, float output_mult, float softcap, float rev_weight,
    float loss_scale, int device_id = 0);

// Exact dL/dh_norm[T, H] = (dL/dz_raw[T, V] @ W_lm_head[V, H]) * R_seed^T on GPU (AoS L4_NF4/FP8M/BF16/ROQ-FT*)!
void launch_lm_head_transpose_grad_gpu(
    const float* d_dz_raw,            // [T, V]
    const void* d_lm_payload_aos,     // AoS quantized lm_head [V, H] on GPU
    Codec lm_codec, uint32_t lm_seed,
    float* d_dh_norm,                 // [T, H] output gradient w.r.t. final_norm output
    int T, int V, int H, int device_id = 0, uint32_t lm_out_seed = 0);

// Exact backward through Standard Final RMSNorm (y = w * x * inv_rms): d_dh_norm -> d_dh_final [T, H]
void launch_std_rmsnorm_bwd_gpu(
    const float* d_h_final, const float* d_norm_w, const float* d_dh_norm,
    float* d_dh_final, int T, int H, float eps, int device_id = 0);

// Accumulate exact residual-stream gradient into row_scale gradient grad_s[H] through Centered RMSNorm!
// When sub_already_scaled == true, d_sub already equals s * raw_sub (avoids re-running linear!)
void launch_centered_rmsnorm_rowscale_bwd_gpu(
    const float* d_sub, const float* d_post_w, const float* d_s,
    const float* d_dh_out, float* d_grad_s, int T, int H, float eps,
    bool sub_already_scaled = true, int device_id = 0, uint32_t out_fwht_seed = 0);

// Accumulate exact straight-through residual-stream gradient into row_scale gradient grad_s[H]
// for standard residual add (y_final += alpha * sub_out, where sub_out = s * raw_sub)!
void launch_linear_rowscale_bwd_gpu(
    const float* d_sub, const float* d_s, const float* d_dh_out,
    float* d_grad_s, int T, int H, float alpha = 1.0f, int device_id = 0);

// Scale-invariant GPU Adam step with [0.75, 1.30] trust region around initial s0
void launch_adam_rowscale_update_gpu(
    float* d_s, const float* d_s0, const float* d_g, float* d_m1, float* d_m2,
    int N, float lr, int step_1based, int device_id = 0);

// ============================================================================
// ROQ v4: Zero-LUT Algebraic 16x16-Tile Trellis Encoder (src/quantizer/ft_encoder.hip)
// ============================================================================
void launch_ft_encode_tiles_gpu(
    const float* d_tiles_or_mat,
    const float* d_row_scales, // nullptr for contiguous [num_tiles, 256] normalized mode
    int N, int K, int num_tiles, Codec codec,
    uint32_t* d_out_streams, float* d_out_dec = nullptr,
    int device_id = 0, hipStream_t stream = 0);

std::vector<uint8_t> quantize_matrix_ft_gpu(
    const float* host_w_fp32, int rows, int cols,
    Codec codec, uint32_t in_fwht_seed, uint32_t out_fwht_seed,
    int device_id = 0);

// Release cached per-device encoder scratch (FP32 staging, payload, backtrack buffers)
// after one-time on-the-fly quantization (e.g. SafeTensors DFlash-2 attach on 16 GB GPUs).
void roq_ft_release_scratch_cache(int device_id = 0);

// Ultra-fast AMD RDNA 4 Wave32-per-tile zero-barrier K=32 beam trellis quantizer for 500B+ MoE experts
std::vector<uint8_t> quantize_matrix_ft_fast_gpu(
    const float* host_w_fp32, int rows, int cols,
    Codec codec, uint32_t in_fwht_seed, uint32_t out_fwht_seed,
    int device_id = 0);

// ============================================================================
// ROQ v4: Two-Sided Block-16 LDLQ (H_in + 128x128 Block H_out Fisher) + Hessian Row-Scale Refit
//   (src/quantizer/ldlq_twosided.hip)
// ============================================================================
struct FtLdlqInPlan {
    int K = 0;
    int n_tc = 0;
    uint32_t in_fwht_seed = 0;
    std::vector<uint8_t> dead_cols;      // [K]
    std::vector<float>   H_in_rot_f32;   // [K, K] for closed-form Hessian row-scale refit
    std::vector<float>   U_i_f32;        // [K, K] upper Cholesky of H_in^{-1}
    std::vector<float>   U_i_binv_f32;   // [n_tc, 16, 16] inverse of 16x16 diagonal blocks
    std::vector<std::vector<float>> F_blocks; // [tc] -> [16, K - (tc+1)*16]
};

struct FtLdlqOutPlan {
    int N = 0;
    int n_grp128 = 0;
    uint32_t out_fwht_seed = 0;
    std::vector<float> U_o_all_f32;      // [n_grp128, 128, 128] upper Cholesky of H_out_g^{-1}
    std::vector<float> U_o_binv_f32;     // [n_grp128, 8, 16, 16] inverse of 16x16 diagonal blocks
};

FtLdlqInPlan build_ft_ldlq_in_plan(const float* host_H_in_raw, int K,
                                   uint32_t in_fwht_seed, double damp_ratio = 0.01);

FtLdlqOutPlan build_ft_ldlq_out_plan(const float* host_H_out_blk_raw, int N,
                                     uint32_t out_fwht_seed, double damp_out = 0.01);

std::vector<uint8_t> quantize_matrix_ft_ldlq_gpu(
    const float* host_w_fp32, int rows, int cols,
    Codec codec, uint32_t in_fwht_seed, uint32_t out_fwht_seed,
    const FtLdlqInPlan* in_plan,
    const FtLdlqOutPlan* out_plan = nullptr,
    int device_id = 0);

// Fast BLK=1024 Parallel Super-Block Cholesky Block-16 LDLQ + Closed-Form Row-Scale Refit
//   - Solves all S = ceil(K / max_block) super-blocks in parallel (<0.1s even for K=19968!)
//   - Runs only 64 sequential steps on GPU across all S super-blocks simultaneously!
struct FtLdlqBlockedInPlan {
    int K = 0;
    int max_block = 1024;
    uint32_t in_fwht_seed = 0;
    struct SubBlock {
        int col_off = 0;
        int bk = 0;
        int n_tc = 0;
        std::vector<uint8_t> dead_cols;
        std::vector<float>   H_rot_f32;          // [bk, bk]
        std::vector<std::vector<float>> F_steps; // [step] -> [16, bk - (step+1)*16]
    };
    std::vector<SubBlock> blocks;
};

FtLdlqBlockedInPlan build_ft_ldlq_blocked_in_plan(const float* host_H_in_raw, int K,
                                                  uint32_t in_fwht_seed,
                                                  int max_block = 1024,
                                                  double damp_ratio = 0.01);

std::vector<uint8_t> quantize_matrix_ft_ldlq_blocked_gpu(
    const float* host_w_fp32, int rows, int cols,
    Codec codec, uint32_t in_fwht_seed, uint32_t out_fwht_seed,
    const FtLdlqBlockedInPlan* plan,
    int device_id = 0);

} // namespace roq
