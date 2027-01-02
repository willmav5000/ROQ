// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "roq/codecs.h"
#include "roq/format.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

namespace roq {

struct LoraSlot;

// Device-resident universal VQ codebooks (uploaded once per GPU, loaded into 1-2KB LDS)
struct DeviceCodebooks {
    __half* d_cb_4d_256 = nullptr;      // [256, 4] FP16 (2048 B)
    __half* d_cb_4d_pos_256 = nullptr;  // [256, 4] FP16 (2048 B)
    __half* d_cb_2d_256 = nullptr;      // [256, 2] FP16 (1024 B)
    __half* d_cb_4d_64 = nullptr;       // [64, 4] FP16 (512 B) for ROQ-L175 (1.75 bpw)
    __half* d_cb_8d_pos_256 = nullptr;  // [256, 8] FP16 (4096 B) for ROQ-E8S2 (2.00 bpw)
    float*  d_cb_1d_16 = nullptr;       // [16] FP32 (64 B)

    // ROQ-QT v2/v3: Viterbi-EM 1024-state FP16 tables (4 KB each, zero hash ALU!)
    __half* d_qt10_v2 = nullptr;        // [1024, 2] FP16 (4096 B)
    __half* d_qt125_0_v2 = nullptr;     // [1024, 2] FP16 (4096 B)
    __half* d_qt125_1_v2 = nullptr;     // [1024, 2] FP16 (4096 B)
    __half* d_qt15_v2 = nullptr;        // [1024, 2] FP16 (4096 B)
    __half* d_qt175_0_v2 = nullptr;     // [1024, 2] FP16 (4096 B)
    __half* d_qt175_1_v2 = nullptr;     // [1024, 2] FP16 (4096 B)
    __half* d_qt20_v2 = nullptr;        // [1024, 2] FP16 (4096 B)
    __half* d_qt25_v2 = nullptr;        // [1024, 2] FP16 (4096 B)
    __half* d_qt30_v2 = nullptr;        // [1024, 2] FP16 (4096 B)

    // ROQ v3 AMD RDNA 4 Direct-to-FP8 WMMA LUTs (2 KB each: 1024 x packed 2x FP8 E4M3FN pre-scaled by 16.0f!)
    // Allows 1-instruction ds_read_u16 straight into FP8 WMMA sB with zero f16->f32->mul->fp8 ALU!
    uint16_t* d_qt10_fp8 = nullptr;     // [1024] uint16_t (2048 B)
    uint16_t* d_qt125_fp8 = nullptr;    // [2048] uint16_t (4096 B: [0..1023]=pair0, [1024..2047]=pair1)
    uint16_t* d_qt15_fp8 = nullptr;     // [1024] uint16_t (2048 B)
    uint16_t* d_qt175_fp8 = nullptr;    // [2048] uint16_t (4096 B: [0..1023]=pair0, [1024..2047]=pair1)
    uint16_t* d_qt20_fp8 = nullptr;     // [1024] uint16_t (2048 B)
    uint16_t* d_qt25_fp8 = nullptr;     // [1024] uint16_t (2048 B)
    uint16_t* d_qt30_fp8 = nullptr;     // [1024] uint16_t (2048 B)
    bool    use_qt_v2 = false;          // true when checkpoint sets ROQ_FLAG_QT_V2

    void upload(const CodebookBundle& host_cb, int device_id);
    void free(int device_id);
};

// ============================================================================
// 1. Wave32 FWHT & Fused RMSNorm+FWHT (src/kernels/fwht_wave32.hip)
// ============================================================================
void launch_fwht128_rademacher(const float* in, float* out, int num_rows, int cols,
                               uint32_t seed, bool inverse, hipStream_t stream);

// Fused Wave32 FWHT-128 + per-32 FP8 E4M3FN pre-quantization (4x less VRAM traffic & zero redundant quant in WMMA!)
void launch_fwht128_rademacher_fp8(const float* in, uint8_t* out_fp8, float* out_scales,
                                   int num_rows, int cols, uint32_t seed, bool run_fwht,
                                   hipStream_t stream);

void launch_fwht256_rademacher(const float* in, float* out, int num_rows, int cols,
                               uint32_t seed, bool inverse, hipStream_t stream);

void launch_rmsnorm_fp32(const float* x, const float* weight, float* out,
                         int rows, int cols, int group_size, float eps, hipStream_t stream);

void launch_rmsnorm_fwht128(const float* x, const float* weight, float* out,
                            int rows, int cols, float eps, uint32_t seed, hipStream_t stream);

// Grouped RMSNorm that writes BOTH raw normed [T, hc*H] AND FWHT-128 rotated [T, hc*H] in 1 launch!
void launch_hc_norm_fwht128(const float* hyper_in, const float* hc_norm_w,
                            float* hyper_norm_out, float* hyper_rot_out,
                            int num_tokens, int hc_count, int hidden_size,
                            float eps, uint32_t fwht_seed, hipStream_t stream);

// ============================================================================
// 2. ROQ Decode GEMV (M = 1..8) (src/kernels/roq_gemv_decode.hip)
//    y[M, N] = x[M, K] @ W[N, K]^T
// ============================================================================
void launch_roq_gemv(const float* x, const void* w_payload, float* y,
                     int M, int N, int K, Codec codec,
                     const DeviceCodebooks& cb, hipStream_t stream,
                     bool accumulate = false, uint32_t inline_fwht_seed = 0,
                     float epilogue_silu_scale = 0.0f, bool is_soa = false,
                     uint32_t out_fwht_seed = 0);

// Fused dual ROQ_FP8M SoA GEMV sharing input x[M, K] (e.g. Mistral-5 moe.gate + moe.down_proj in 1 launch!)
void launch_roq_gemv_dual_soa_fp8m(const float* x,
                                   const void* w1_payload, float* y1, int N1, uint32_t seed1,
                                   const void* w2_payload, float* y2, int N2, uint32_t seed2,
                                   int M, int K, hipStream_t stream);

// BF16 reference GEMV/GEMM for exactness & unquantized layers (router, norms)
void launch_bf16_linear(const float* x, const uint16_t* w_bf16, float* y,
                        int M, int N, int K, hipStream_t stream,
                        bool accumulate = false);

// Fused HC mega-kernels (supports M=1..6 for both T=1 decode & K=4 MTP verification!)
void launch_hc_down_and_inject(const float* x_rot, const float* x_norm,
                               const void* down_payload, Codec down_codec,
                               const uint16_t* inject_bf16,
                               float* down_out, float* inject_w_out,
                               int M, int N_down, int K, int hc_count, hipStream_t stream,
                               bool is_soa = false);

void launch_hc_up_and_mix(const float* down_in, const float* hyper_normed,
                          const void* up_payload, Codec up_codec, uint32_t up_fwht_seed,
                          float* mixed_out, int M, int hc_count, int hidden_size, int K_down,
                          hipStream_t stream,
                          float* mixed_rot_out = nullptr, uint32_t next_fwht_seed = 0,
                          bool up_interleaved = false, bool is_soa = false);

// Fused GDN projections (qkv + optional conv1d_silu + z + a + b + optional inline FWHT-128 in ONE launch!)
void launch_gdn_qkvzab_fused(const float* x_rot, const float* x_raw,
                             const void* qkv_w, Codec qkv_codec, int N_qkv,
                             const void* z_w, Codec z_codec, int N_z,
                             const uint16_t* a_bf16, int N_a,
                             const uint16_t* b_bf16, int N_b,
                             float* out_qkv, float* out_z, float* out_a, float* out_b,
                             int M, int K, hipStream_t stream,
                             const float* conv_w = nullptr, float* conv_state = nullptr,
                             uint32_t inline_fwht_seed = 0, bool is_soa = false);

// Fused QSA projections (q + deinterleave + k + v + optional inline FWHT-128 in ONE launch!)
void launch_qsa_qkv_deinterleave_fused(const float* x_rot,
                                       const void* q_w, Codec q_codec, int local_qh, int head_dim,
                                       const void* k_w, Codec k_codec, int N_k,
                                       const void* v_w, Codec v_codec, int N_v,
                                       float* out_q, float* out_gate, float* out_k, float* out_v,
                                       int M, int K, hipStream_t stream,
                                       uint32_t inline_fwht_seed = 0, bool is_soa = false);

// ============================================================================
// 3. ROQ Prefill WMMA GEMM (M >= 16) (src/kernels/roq_gemm_wmma.hip)
//    Uses gfx1201 native Wave32 v_wmma_f32_16x16x16_fp8_fp8 / bf16 / iu4
// ============================================================================
void launch_roq_gemm_wmma(const float* x, const void* w_payload, float* y,
                          int M, int N, int K, Codec codec,
                          const DeviceCodebooks& cb, hipStream_t stream,
                          bool accumulate = false, bool is_soa = false,
                          bool x_is_fp16 = false, float epilogue_silu_scale = 0.0f,
                          uint32_t out_fwht_seed = 0);

// Zero-quant ROQ_FP8M SoA BK=64 WMMA reading pre-quantized FP8 + per-32 scales directly!
void launch_roq_gemm_wmma_fp8in(const uint8_t* x_fp8, const float* x_scales,
                                const void* w_payload, float* y,
                                int M, int N, int K, hipStream_t stream,
                                bool accumulate = false, float epilogue_silu_scale = 0.0f);

// ============================================================================
// 3b. ROQ v4 Zero-LUT Algebraic Trellis Kernels (src/kernels/roq_ft_kernels.hip)
//     Direct v_dot4_i32_iu8 (decode) & Zero-LDS v_wmma_i32_16x16x16_iu8 (prefill)
// ============================================================================
void launch_ft_quantize_act_i8(const void* x, int8_t* x_i8, float* x_scale, float* x_sum,
                               int M, int K, uint32_t in_fwht_seed, bool x_is_fp16,
                               hipStream_t stream);

// Reusable per-device A8 scratch buffers (HIP-Graph safe, 32 MB upfront) for fused Norm/Act + INT8 Quant
void get_ft_act_scratch_ptrs(int dev, size_t need_elems, size_t need_rows,
                             int8_t*& out_x_i8, float*& out_x_scale, float*& out_x_sum);
uint64_t get_ft_act_scratch_gen(int dev);

// Fused M=1 Multi-Block Split-K ROQ-FT GEMV + [post_norm] + residual_add + next_norm + [d_norm_out] + INT8 Quant
// Eliminates separate splitk_s2 AND postnorm_nextnorm_quant kernels (100% L2-resident partials!)
void launch_roq_ft_gemv_m1_fused_postnorm_quant(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                                                const void* w_payload, int H, int K, Codec codec,
                                                uint32_t out_fwht_seed,
                                                float* d_res, const float* d_post_w, const float* d_next_w,
                                                float* d_norm_out,
                                                int8_t* next_x_i8, float* next_x_scale, float* next_x_sum,
                                                float eps, uint32_t next_in_fwht_seed,
                                                hipStream_t stream);

// Fused M=1 Multi-Block Split-K ROQ-FT GateUp GEMV [2*I, K] + out_fwht + SwiGLU + in_fwht + INT8 Quant for W2!
// Saturates ALL 64 CUs with 256-thread blocks (ZERO wave-tail, ZERO d_mlp_gu write/read, ZERO separate SwiGLU!)
void launch_roq_ft_gemv_m1_fused_swiglu_quant(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                                              const void* w_gu_payload, int I, int K, Codec codec,
                                              uint32_t gu_out_fwht_seed,
                                              int8_t* out_x_i8, float* out_x_scale, float* out_x_sum,
                                              uint32_t w2_in_fwht_seed, hipStream_t stream);

void launch_roq_ft_gemv_i8(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                           const void* w_payload, float* y,
                           int M, int N, int K, Codec codec, hipStream_t stream,
                           bool accumulate = false, uint32_t out_fwht_seed = 0,
                           float epilogue_silu_scale = 0.0f, int y_stride = 0);

void launch_roq_ft_gemm_wmma_i8(const int8_t* x_i8, const float* x_scale, const float* x_sum,
                                const void* w_payload, float* y,
                                int M, int N, int K, Codec codec, hipStream_t stream,
                                bool accumulate = false, uint32_t out_fwht_seed = 0,
                                float epilogue_silu_scale = 0.0f, int y_stride = 0);

void launch_roq_ft_linear(const void* x, const void* w_payload, float* y,
                          int M, int N, int K, Codec codec, hipStream_t stream,
                          bool accumulate = false, uint32_t in_fwht_seed = 0,
                          uint32_t out_fwht_seed = 0, bool x_is_fp16 = false,
                          float epilogue_silu_scale = 0.0f, int y_stride = 0);

void launch_roq_ft_linear_reuse(const void* x, int M, int K, uint32_t in_fwht_seed,
                                int num_projs,
                                const void* const* w_payloads,
                                float* const* y_outs,
                                const int* N_outs,
                                const Codec* codecs,
                                const uint32_t* out_fwht_seeds,
                                hipStream_t stream,
                                int y_stride = 0);

void launch_roq_ft_qkvg_fused_m1(const float* x, int K, uint32_t in_fwht_seed,
                                 const void* wq, int nq, Codec cq, uint32_t oq,
                                 const void* wkv, int nkv, Codec ckv, uint32_t okv,
                                 const void* wg, int ng, Codec cg, uint32_t og,
                                 float* y_qkvg, hipStream_t stream);

// Single-pair Split-K WMMA fused Q+KV+G for M = 5..16 (Muse-Glimmer speculative verify: 6 launches -> 2 launches!)
void launch_roq_ft_qkvg_fused_wmma_m16(const float* x, int M, int K, uint32_t in_fwht_seed,
                                       const void* wq, int nq, Codec cq, uint32_t oq,
                                       const void* wkv, int nkv, Codec ckv, uint32_t okv,
                                       const void* wg, int ng, Codec cg, uint32_t og,
                                       float* y_qkvg, hipStream_t stream);

// Single-launch fused 3-projection M=1 ROQ-FT GEMV writing to 3 independent outputs (y0, y1, y2).
// Cuts 6 split-K launches + 2 redundant x_i8 reads -> 1 launch (used by Hy4.1-flash MLA & MoE!).
void launch_roq_ft_3proj_fused_m1(const float* x, int K, uint32_t in_fwht_seed,
                                  const void* w0, int n0, Codec c0, uint32_t o0, float* y0,
                                  const void* w1, int n1, Codec c1, uint32_t o1, float* y1,
                                  const void* w2, int n2, Codec c2, uint32_t o2, float* y2,
                                  hipStream_t stream);

void launch_roq_ft_lm_head_argmax(const float* x, const void* w_payload, Codec codec,
                                  uint32_t in_fwht_seed, uint32_t out_fwht_seed,
                                  int M, int V, int K,
                                  float* d_blk_vals, int32_t* d_blk_idx,
                                  float* d_out_val, int32_t* d_out_idx,
                                  hipStream_t stream);

enum class FtMoeAct : int {
    SWIGLU       = 0, // Qwen4: silu(gate) * up (W1 = [2*I, K])
    RELU2_CLAMP  = 1, // Mistral5: clamp(relu(x), 0, p0)^2 (W1 = [I, K])
    SITU         = 2, // Inkling2: p0*tanh(g/p0)*sigmoid(g) * p1*tanh(u/p1) (W1 = [2*I, K])
    SWIGLU_CLAMP = 3, // DeepSeek-V4.1: silu(min(g, p0)) * clamp(u, -p0, p0) (W1 = [2*I, K])
};

// Universal ROQ v4 Algebraic Trellis MoE Forward (supports homogeneous ROQ-FT* & EXPERT_MIXED, 2-sided RHT, EP!)
void launch_roq_ft_moe_forward(const float* d_x,              // [T, K] raw FP32 input
                               const int32_t* d_topk_ids,     // [T, top_k]
                               const float* d_topk_weights,   // [T, top_k]
                               const void* d_w1_payload,      // [local_E, (2*I or I), K] or EXPERT_MIXED
                               const void* d_w2_payload,      // [local_E, N_out, I] or EXPERT_MIXED
                               Codec w1_codec, Codec w2_codec,
                               uint32_t w1_in_seed, uint32_t w1_out_seed,
                               uint32_t w2_in_seed, uint32_t w2_out_seed,
                               float* d_act_scratch,          // [T * top_k, I]
                               float* d_out,                  // [T, N_out]
                               int T, int K, int I, int N_out,
                               int expert_start, int local_experts, int top_k,
                               FtMoeAct act, float param0, float param1,
                               bool accumulate, hipStream_t stream);

// Pre-quantized A8 input variant of ROQ v4 MoE Forward (skips redundant Stage-1 activation quant!)
void launch_roq_ft_moe_forward_i8(const int8_t* d_x_i8,
                                  const float* d_x_scale,
                                  const float* d_x_sum,
                                  const int32_t* d_topk_ids,
                                  const float* d_topk_weights,
                                  const void* d_w1_payload,
                                  const void* d_w2_payload,
                                  Codec w1_codec, Codec w2_codec,
                                  uint32_t w1_out_seed,
                                  uint32_t w2_in_seed, uint32_t w2_out_seed,
                                  float* d_act_scratch,
                                  float* d_out,
                                  int T, int K, int I, int N_out,
                                  int expert_start, int local_experts, int top_k,
                                  FtMoeAct act, float param0, float param1,
                                  bool accumulate, hipStream_t stream);

// Universal ROQ v4 Token Embedding Lookup (+ optional inline Wave32 inverse FWHT-128)
void launch_ft_embed_lookup(const int32_t* d_tokens, const void* w_payload, Codec codec,
                            int vocab_size, float* out, int T, int H,
                            uint32_t in_fwht_seed, hipStream_t stream);

void launch_ft_fwht128_cols(const float* in_w, float* out_w, int N, int K,
                            uint32_t out_seed, bool inverse, hipStream_t stream);

void launch_ft_dequant_to_f32(const void* w_payload, float* out_fp32,
                              int N, int K, Codec codec,
                              uint32_t in_fwht_seed, uint32_t out_fwht_seed,
                              hipStream_t stream);

// Phase 3/4: Fused Prefill HC-Up WMMA + inline FWHT-128 + Sigmoid-Mix (supports FP16 hyper_norm & fused inject partials!)
void launch_hc_up_and_mix_wmma(const float* down_in, const float* hyper_normed,
                               const void* up_payload, Codec up_codec, uint32_t up_fwht_seed,
                               const float* inject_logits, float* mixed_out, float* inject_weights,
                               int M, int hc_count, int hidden_size, int K_down,
                               hipStream_t stream, bool is_soa = true,
                               bool hyper_is_fp16 = false, bool inject_is_part = false);

// Direct microbenchmark entry for native gfx1201 FP8 & INT4 WMMA peak TFLOPS/TOPS
void launch_wmma_fp8_bench(const uint8_t* A_fp8, const uint8_t* B_fp8, float* C,
                           int M, int N, int K, hipStream_t stream);
void launch_wmma_iu4_bench(const uint32_t* A_iu4, const uint32_t* B_iu4, int32_t* C,
                           int M, int N, int K, hipStream_t stream);

// ============================================================================
// 4. Fused MoE Router + Grouped Experts (src/kernels/roq_moe_fused.hip)
// ============================================================================
void launch_moe_topk_router(const float* hidden, const uint16_t* gate_w_bf16,
                            int32_t* topk_ids, float* topk_weights,
                            int num_tokens, int hidden_size, int num_experts,
                            int top_k, hipStream_t stream,
                            const uint16_t* shared_egate_bf16 = nullptr,
                            float* shared_gate_out = nullptr,
                            float* out_hidden_rot = nullptr,
                            uint32_t rot_seed = 0);

// Fused SwiGLU active expert pass supporting homogeneous or EXPERT_MIXED tensors
// When shared_gate_w != nullptr, also fuses shared expert gate+up+SwiGLU+down+sigmoid_gate!
void launch_roq_moe_forward(const float* x_rot,            // [T, K] (FWHT-128 rotated if L2/L3/L4)
                            const int32_t* topk_ids,       // [T, top_k]
                            const float* topk_weights,     // [T, top_k]
                            const void* gate_up_payload,   // EXPERT_MIXED or stacked [E, 2*inter, hidden]
                            const void* down_payload,      // EXPERT_MIXED or stacked [E, hidden, inter]
                            Codec gate_up_codec, Codec down_codec,
                            uint32_t down_hadamard_seed,
                            float* out,                    // [T, hidden]
                            float* scratch_inter,          // [T * (top_k + 1), inter]
                            int num_tokens, int hidden_size, int inter_size,
                            int num_experts, int top_k,
                            const DeviceCodebooks& cb, hipStream_t stream,
                            bool accumulate = false,
                            const float* x_raw_for_shared = nullptr,
                            const void* shared_gate_w = nullptr, const void* shared_up_w = nullptr,
                            const void* shared_down_w = nullptr, Codec shared_codec = Codec::BF16,
                            uint32_t shared_gu_seed = 0, uint32_t shared_dn_seed = 0,
                            const float* shared_gate_logit = nullptr,
                            bool is_soa = false,
                            int32_t* d_dedup = nullptr,
                            const LoraSlot* down_lora = nullptr);

// ============================================================================
// 5. Qwen4 Hyper-Connections (src/kernels/qwen4_hc_fused.hip)
// ============================================================================
void launch_hc_pre_and_inject_weights(
    const float* hyper_input,    // [T, 4 * 2048]
    const float* hc_norm_w,      // [8192]
    const float* down_w_fp32_or_quant, // handled via roq_gemv + fused epilogue
    float* hyper_normed,         // [T, 8192]
    int num_tokens, int hc_count, int hidden_size, float eps, hipStream_t stream);

void launch_hc_mix_epilogue(
    const float* hyper_normed,   // [T, 4 * 2048]
    const float* mix_up_logits,  // [T, 4 * 2048] (or [T, 2048, 4] when up_interleaved)
    const float* inject_logits,  // [T, 4] (nullptr if use_combine==false)
    float* mixed_out,            // [T, 2048]
    float* inject_weights,       // [T, 4] (nullptr if use_combine==false)
    int num_tokens, int hc_count, int hidden_size, hipStream_t stream,
    bool up_interleaved = false);

void launch_hc_inject_add(
    const float* hyper_input,    // [T, 4 * 2048]
    const float* block_out,      // [T, 2048]
    const float* inject_weights, // [T, 4]
    float* hyper_out,            // [T, 4 * 2048]
    int num_tokens, int hc_count, int hidden_size, hipStream_t stream);

// ============================================================================
// 6. Qwen4 Gated DeltaNet (src/kernels/qwen4_gdn_fused.hip)
// ============================================================================
void launch_gdn_conv1d_silu(
    const float* qkv_in,         // [T, 8192]
    const float* conv_w,         // [8192, 4]
    float* conv_state,           // [8192, 3] (updated in-place)
    float* qkv_out,              // [T, 8192]
    int num_tokens, int channels, int kernel_size, hipStream_t stream,
    float* conv_snaps = nullptr);

void launch_gdn_recurrence_step(
    const float* qkv,            // [T, 8192] (Q: 2048, K: 2048, V: 4096)
    const float* a_proj,         // [T, 32]
    const float* b_proj,         // [T, 32]
    const float* A_log,          // [32]
    const float* dt_bias,        // [32]
    float* ssm_state,            // [32, 128, 128] FP32 (persistent in Infinity Cache)
    float* out_v,                // [T, 4096]
    int num_tokens, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* ssm_snaps = nullptr,
    const float* z_gate = nullptr, const float* norm_w = nullptr,
    float eps = 1e-6f, uint32_t out_fwht_seed = 0);

// Phase 4: 1-launch continuous-batched GDN conv1d + recurrence across B independent SequenceStates!
void launch_gdn_conv1d_silu_batched(
    const float* qkv_in, const float* conv_w, float* const* conv_state_ptrs,
    float* qkv_out, int batch_size, int channels, int kernel_size, hipStream_t stream);

void launch_gdn_recurrence_batched(
    const float* qkv, const float* a_proj, const float* b_proj,
    const float* A_log, const float* dt_bias, float* const* ssm_state_ptrs,
    float* out_v, int batch_size, int num_k_heads, int num_v_heads, int head_dim,
    const float* z_gate, const float* norm_w, float eps, uint32_t out_fwht_seed,
    hipStream_t stream);

void launch_rmsnorm_gated_silu(
    const float* x,              // [T, 4096]
    const float* z,              // [T, 4096]
    const float* norm_w,         // [128]
    float* out,                  // [T, 4096]
    int num_tokens, int num_v_heads, int head_dim, float eps, hipStream_t stream);

// ============================================================================
// 7. Qwen4 QSA + ROQ-KV 1M-Context Codec (src/kernels/qwen4_qsa_roqkv.hip)
// ============================================================================
struct RoqKVCacheLayer {
    KVCodec codec = KVCodec::ROQ_KV3;
    int max_tokens = 0;        // Currently allocated capacity in GPU VRAM (grows dynamically up to hard_max_tokens!)
    int hard_max_tokens = 0;   // Configured context limit (262,144 to 1,048,576)
    int cur_tokens = 0;
    int num_kv_heads = 2;
    int head_dim = 256;
    uint32_t hadamard_seed = 0x524F514Bu;

    // Quantized K/V storage per token, per KV head:
    //   BF16:    512 bytes/head
    //   FP8:     256 bytes/head + 2B scale
    //   ROQ_KV4: 128B 2D-VQ + 4B scale = 132B/head
    //   ROQ_KV3: 64B idx + 32B signs + 4B scale = 100B/head (+ 32B QJL optional for K)
    //   ROQ_KV2: 64B idx + 4B scale = 68B/head (+ 32B QJL for K)
    uint8_t* d_k_data = nullptr;
    uint8_t* d_v_data = nullptr;
    uint8_t* d_k_qjl  = nullptr;  // Optional 1-bit QJL residual [max_tokens, num_kv_heads, 32]

    // Immutable FP8 block-4 QSA indexer keys: [max_blocks, 128] FP8 + [max_blocks] FP16 scale
    uint8_t* d_idx_block_k_fp8 = nullptr;
    __half*  d_idx_block_k_scale = nullptr;
    // Partial tail (0..3 raw indexer keys before forming a complete block of 4)
    float*   d_idx_tail_k = nullptr; // [4, 128]

    size_t k_stride_bytes() const;
    size_t v_stride_bytes() const;
    void allocate(int max_ctx, KVCodec c, int kv_heads = 2, int hdim = 256, int initial_cap = 16384);
    bool ensure_capacity(int needed_tokens, int device_id);
    void free();
};

void launch_qsa_rope_and_kv_append(
    float* q_states,             // [T, 16, 256] (in-place norm + partial RoPE)
    const float* k_raw,          // [T, 2, 256]
    const float* v_raw,          // [T, 2, 256]
    const float* q_norm_w,       // [256]
    const float* k_norm_w,       // [256]
    RoqKVCacheLayer& kv,
    int start_pos, int num_tokens, int num_q_heads, int num_kv_heads,
    int head_dim, int rotary_dim, double rope_theta, float eps,
    const DeviceCodebooks& cb, hipStream_t stream,
    const int32_t* d_start_pos = nullptr,
    const int32_t* d_mrope_pos3 = nullptr,
    int mrope_delta = 0);

void launch_qsa_indexer_update_and_select(
    const float* index_qk,       // [T, 640] (4x128 Q + 1x128 K)
    const float* q_ln_w,         // [128]
    const float* k_ln_w,         // [128]
    RoqKVCacheLayer& kv,
    int32_t* selected_blocks,    // [T, 512]
    int32_t* num_selected_blocks,// [T]
    int start_pos, int num_tokens, int compress_ratio, int block_topk,
    int rotary_dim, double rope_theta, float eps, hipStream_t stream,
    const int32_t* d_start_pos = nullptr);

void launch_qsa_roqkv_attention(
    const float* q_states,       // [T, 16, 256]
    const float* q_gate,         // [T, 16, 256]
    const RoqKVCacheLayer& kv,
    const int32_t* selected_blocks,     // [T, 512] (or nullptr for dense causal if ctx <= budget)
    const int32_t* num_selected_blocks, // [T]
    float* attn_out,             // [T, 16 * 256]
    int start_pos, int num_tokens, int num_q_heads, int num_kv_heads,
    int head_dim, int compress_ratio, int block_topk,
    const DeviceCodebooks& cb, hipStream_t stream,
    const int32_t* d_start_pos = nullptr,
    uint32_t out_fwht128_seed = 0);

// ============================================================================
// 8. Qwen4 Tiered PLE Engine (src/kernels/qwen4_ple_tiered.hip)
// ============================================================================
void launch_ple_dequant_rows(
    const uint8_t* raw_rows,     // [T * 16, row_bytes] (ROQ_NG2 / NG3 / NG4 / BF16)
    float* out_embed,            // [T, 2048]
    int num_tokens, int num_heads, int head_dim,
    Codec codec, uint32_t hadamard_seed,
    const DeviceCodebooks& cb, hipStream_t stream);

void launch_ple_gate_and_dilated_conv(
    const float* hidden_states,  // [T, 8192]
    const float* ple_key,        // [T, 8192]
    const float* ple_val,        // [T, 2048]
    const float* norm_key_w,     // [8192]
    const float* norm_query_w,   // [8192]
    const float* norm_conv_w,    // [8192]
    const float* conv_w,         // [8192, 4]
    float* conv_state,           // [8192, 9] ((4-1)*3 = 9)
    float* out_residual,         // [T, 8192] (added to hidden_states)
    float* scratch_gv,           // [T, 8192] pre-allocated (HIP Graph safe!)
    float* scratch_gn,           // [T, 8192] pre-allocated (HIP Graph safe!)
    int num_tokens, int hc_count, int hidden_size, int kernel_size, int dilation,
    float eps, hipStream_t stream, float* conv_snaps = nullptr);

// ============================================================================
// 9. Sub-5us Dual-R9700 P2P All-Reduce (src/kernels/p2p_allreduce.hip)
// ============================================================================
struct DualR9700Comm {
    bool p2p_direct = false;
    int max_elems = 0;
    // Per-GPU exchange buffers (either P2P fine-grained VRAM or coherent pinned host memory)
    float* buf[2] = {nullptr, nullptr};
    // Per-GPU local VRAM peer-arrival flags (zero PCIe reads when p2p_direct!) + local seq counters
    uint32_t* gpu_flag[2] = {nullptr, nullptr};
    uint32_t* gpu_seq[2]  = {nullptr, nullptr};
    // Fallback host-pinned coherent flags when !p2p_direct
    uint32_t* flags = nullptr; // [4]
    uint32_t  seq[2] = {0, 0};

    void init(int max_elements = 1 << 20);
    void destroy();

    // Launch all-reduce sum on rank r (0 or 1): inout[count] = buf0 + buf1
    // Optional push_blocks_max / read_blocks_max cap CU occupancy for compute/comm overlap (0 = default 64).
    void allreduce_sum(int rank, float* d_inout, int count, hipStream_t stream,
                       int push_blocks_max = 0, int read_blocks_max = 0);

    // Fused All-Reduce + HC inject add (+ optional next HC RMSNorm + FWHT-128 for T=1 -> cuts 79 launches/tok!)
    void allreduce_sum_hc_inject(int rank, float* d_inout, float* d_hyper,
                                 const float* d_inject_w, int T, int hidden_size, int hc_count, hipStream_t stream,
                                 const float* next_hc_norm_w = nullptr, float* next_hyper_norm = nullptr,
                                 float* next_rot = nullptr, float eps = 1e-6f, uint32_t next_fwht_seed = 0);

    // Fused BF16-Push P2P All-Reduce + Centered PostNorm + ResidualAdd + Optional Next Centered PreNorm
    // (Muse-Glimmer T=1 decode, T=16 DFlash-2 verify, & overlapped prefill with optional CU-budget caps)
    void allreduce_sum_mg_postnorm_prenorm(int rank, float* d_res, const float* d_sub,
                                           const float* d_post_w, float post_eps,
                                           const float* d_next_w, float next_eps,
                                           float* d_next_out, int H, hipStream_t stream,
                                           int T = 1, int push_blocks_max = 0, int read_blocks_max = 0);

    // Fused BF16-Push P2P All-Reduce + RMSNorm (e.g. Mistral-5 MoE latent allreduce + latent_rmsnorm!)
    void allreduce_sum_bf16_rmsnorm(int rank, const float* d_sub, const float* d_norm_w,
                                    float* d_norm_out, int T, int D, float eps, hipStream_t stream);

    // Fused BF16-Push P2P All-Reduce + Residual Add (optional extra_rep) + RMSNorm (e.g. Mistral-5 MTP!)
    void allreduce_sum_bf16_add_rmsnorm(int rank, float* d_res, const float* d_ar_sub,
                                        const float* d_extra_rep, const float* d_norm_w,
                                        float* d_out, int T, int H, float eps, hipStream_t stream);

    // Fused BF16-Push P2P All-Reduce + Mistral-5 Wide-Residual Write + Next Read/RMSNorm (T=1..5, H<=8192)
    // Eliminates 72 launches & 72 VRAM round-trips/tok + 2x less PCIe traffic!
    void allreduce_sum_m5_wide_write_read(int rank, float* d_streams,
                                          const float* d_ar_sub, const float* d_extra_rep,
                                          const float ww[3], const float rt[3],
                                          bool has_r1, const float rd1[3], const float* d_nw1, float* d_out1,
                                          bool has_r2, const float rd2[3], const float* d_nw2, float* d_out2,
                                          int T, int H, float eps, hipStream_t stream);

    // Fused BF16-Push P2P All-Reduce + Optional Sandwich RMSNorm + Hy4.1 iHC (hc=4) / DFly (hc=1) Residual Add
    // Supports T=1..8, H<=8192; eliminates 84 kernel launches & 84 VRAM round-trips per token!
    void allreduce_sum_hy4_post(int rank, float* d_hc_streams, const float* d_sub_out,
                                const float* d_post, const float* d_post_norm_w,
                                int T, int H, int hc_mult, float rms_eps, hipStream_t stream);
};

// Multi-GPU Pipeline Parallelism (PP = 2..8, e.g. 3x R9700 = 96 GB / 4x R9700 = 128 GB pure VRAM!)
// Event-chained asynchronous P2P activation handoff (zero host sync between stages; pinned fallback if !P2P).
struct PipelineStageComm {
    static constexpr int kMaxStages = 8;
    int        num_stages = 1;
    int        device_ids[kMaxStages]{0, 1, 2, 3, 4, 5, 6, 7};
    bool       p2p_link[kMaxStages]{};
    hipEvent_t stage_ev[kMaxStages]{};
    float*     h_bounce = nullptr;
    size_t     h_bounce_cap = 0;

    void init(int pp_stages, const int* devs = nullptr, size_t max_bounce_floats = 0);
    void destroy();

    // Chain src_stream -> dst_stream and copy num_floats from d_src (src_stage) to d_dst (dst_stage)
    void send_async(int src_stage, int dst_stage,
                    const float* d_src, float* d_dst, size_t num_floats,
                    hipStream_t src_stream, hipStream_t dst_stream);
};

// ============================================================================
// 10. Small Fused Elementwise Helpers (src/kernels/fwht_wave32.hip)
// ============================================================================
void launch_embed_lookup_repeat_hc(const void* embed_payload, Codec codec, uint32_t hadamard_seed,
                                   const int32_t* d_token_ids, float* d_hyper_out,
                                   int num_tokens, int hidden_size, int hc_count,
                                   const DeviceCodebooks& cb, hipStream_t stream,
                                   int vocab_size = 248320);

void launch_silu_scale_inplace(float* x, int n, float scale, hipStream_t stream);

void launch_q_gate_deinterleave(const float* q_proj_out, float* q_out, float* gate_out,
                                int num_tokens, int num_q_heads, int head_dim, hipStream_t stream);

void launch_swiglu_mul(const float* gate, const float* up, float* out, int n, hipStream_t stream);

void launch_sigmoid_gate_add(const float* shared_out, const float* gate_logit, float* acc_out,
                             int num_tokens, int hidden_size, hipStream_t stream);

void launch_vec_add_repeat_hc(const float* a, const float* b, float* hyper_out,
                              int num_tokens, int hidden_size, int hc_count, hipStream_t stream);

// Broadcast-add vec[T, hidden_size] onto every HC branch of hyper_inout[T, hc_count, hidden_size]
void launch_broadcast_add_hc(float* hyper_inout, const float* vec,
                             int num_tokens, int hidden_size, int hc_count, hipStream_t stream);

// Fast 2-stage Wave32 GPU Argmax (avoids copying 1MB logits to host on every decode token!)
void launch_argmax_fp32(const float* logits, int n,
                        float* d_scratch_vals, int32_t* d_scratch_idx,
                        float* d_out_val, int32_t* d_out_idx, hipStream_t stream);

// Phase 3: Fused SoA LM-Head + Block-Argmax for M=1..5 (1x weight load, zero [M, V] VRAM write!)
void launch_roq_lm_head_argmax_batched(const float* x, const void* w_payload, Codec codec,
                                       uint32_t fwht_seed, int M, int N, int K,
                                       float* d_scratch_vals, int32_t* d_scratch_idx,
                                       float* d_out_val, int32_t* d_out_idx, hipStream_t stream);

// Ultra-fast 2-pass GPU Top-64 + Exact Online Softmax (shard_max, shard_sumexp) over d_logits [M, V_local]!
// Graph-capture safe: reads inv_temp from *d_inv_temp (or d_inv_temp[m] if per_row_inv_temp) if non-null, else inv_temp_val.
void launch_roq_logits_topk_sumexp(const float* d_logits, int M, int V_local,
                                   float inv_temp_val, const float* d_inv_temp,
                                   float* d_blk_vals, int32_t* d_blk_idx,
                                   float* d_blk_max, float* d_blk_sum,
                                   float* d_out_vals, int32_t* d_out_idx,
                                   float* d_out_max, float* d_out_sumexp,
                                   hipStream_t stream,
                                   bool per_row_inv_temp = false);

// Phase 3: 1-Launch GPU MTP Snapshot Rollback (replaces 61 hipMemcpyAsync calls!)
void launch_restore_mtp_snapshot_all(float* const* d_gdn_conv_ptrs,
                                     float* const* d_gdn_conv_snap_ptrs,
                                     float* const* d_gdn_ssm_ptrs,
                                     float* const* d_gdn_ssm_snap_ptrs,
                                     int num_gdn, size_t conv_elems, size_t ssm_elems,
                                     float* d_ple_conv, const float* d_ple_conv_snaps,
                                     size_t ple_elems, int snap_idx, hipStream_t stream);

// Phase 3: Pre-allocate prefill scratch buffers at model load (zero cold hipMalloc!)
void prealloc_gdn_chunk_scratch(int dev);
void prealloc_moe_grouped_scratch(int dev);

// Inject visual embeddings [N_vis, 2048] into d_hyper [T, hc_count, 2048] at target token indices!
void launch_inject_vision_embeds_hc(float* d_hyper, const float* d_vis_embeds,
                                    const int32_t* d_dst_tok_indices, int num_vis,
                                    int hidden_size, int hc_count, hipStream_t stream);

// Fused HC inject + next HC RMSNorm + FWHT-128 + optional fused hc.inject BF16 GEMM + FP16 activation output!
void launch_hc_inject_norm_fwht128(float* hyper_inout, const float* block_out, const float* inject_w,
                                   const float* next_hc_norm_w, float* next_hyper_norm, float* next_rot,
                                   int hc_count, int hidden_size, float eps, uint32_t next_fwht_seed,
                                   hipStream_t stream, int num_tokens = 1,
                                   const uint16_t* next_inject_bf16 = nullptr,
                                   float* next_inject_part = nullptr,
                                   bool out_fp16 = false);

// Phase 2: Activation-Hessian Calibration Accumulation Kernels (X^T X, diag(X^T X), MoE stats)
void launch_accum_xxt_fp32(const float* X, float* H_out, int T, int K, hipStream_t stream);
void launch_accum_diag_sq_fp32(const float* X, float* diag_out, int T, int K, hipStream_t stream);
void launch_accum_moe_stats_fp32(const int32_t* topk_ids, const float* moe_inter,
                                 float* route_counts, float* dn_diag_out,
                                 int T, int top_k, int inter_size, int num_experts,
                                 int slots_per_tok, hipStream_t stream);

} // namespace roq
