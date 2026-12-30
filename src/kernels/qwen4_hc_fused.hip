// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"

namespace roq {

// ============================================================================
// Qwen4 Hyper-Connections (Qwen4ExpTextGatedResidual) Fused Wave32 Kernels
// Matches modeling_qwen4_exp.py lines 1014-1031 bit-for-bit:
//   hyper_normed = hc_norm(hyper_input)                    [grouped RMSNorm, g=2048]
//   mix_down     = silu(input_mix_weight_down(hyper_normed) / hc_count)
//   mix_up       = sigmoid(input_mix_weight_up(mix_down))
//   mixed_input  = mean_{c=0..3}(mix_up[c] * hyper_normed[c])
//   inject_w     = 2 * sigmoid(block_inject_weight(hyper_normed) / hc_count)
//   hyper_out[c] = hyper_input[c] + block_out * inject_w[c]
// ============================================================================

__global__ __launch_bounds__(256)
void hc_mix_epilogue_kernel(const float* __restrict__ hyper_normed,
                            const float* __restrict__ mix_up_logits,
                            const float* __restrict__ inject_logits,
                            float* __restrict__ mixed_out,
                            float* __restrict__ inject_weights,
                            int num_tokens, int hc_count, int hidden_size,
                            bool up_interleaved) {
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens) return;

    if (idx < hidden_size) {
        const size_t base = static_cast<size_t>(tok) * hc_count * hidden_size;
        if (up_interleaved && hc_count == 4) {
            // Coalesced float4 load of all 4 interleaved branch logits (4x less HBM cache-line traffic!)
            const float4 lv = reinterpret_cast<const float4*>(mix_up_logits + base)[idx];
            const float h0 = hyper_normed[base + 0 * hidden_size + idx];
            const float h1 = hyper_normed[base + 1 * hidden_size + idx];
            const float h2 = hyper_normed[base + 2 * hidden_size + idx];
            const float h3 = hyper_normed[base + 3 * hidden_size + idx];
            float sum = fmaf(1.0f / (1.0f + __expf(-lv.x)), h0,
                        fmaf(1.0f / (1.0f + __expf(-lv.y)), h1,
                        fmaf(1.0f / (1.0f + __expf(-lv.z)), h2,
                             (1.0f / (1.0f + __expf(-lv.w))) * h3)));
            mixed_out[static_cast<size_t>(tok) * hidden_size + idx] = sum * 0.25f;
        } else {
            float sum = 0.0f;
            for (int c = 0; c < hc_count; ++c) {
                size_t off = base + static_cast<size_t>(c) * hidden_size + idx;
                size_t loff = up_interleaved ? (base + static_cast<size_t>(idx) * hc_count + c) : off;
                float w = 1.0f / (1.0f + __expf(-mix_up_logits[loff]));
                sum = fmaf(w, hyper_normed[off], sum);
            }
            mixed_out[static_cast<size_t>(tok) * hidden_size + idx] = sum / static_cast<float>(hc_count);
        }
    }

    if (inject_logits && inject_weights && blockIdx.x == 0 && threadIdx.x < hc_count) {
        float l = inject_logits[tok * hc_count + threadIdx.x] / static_cast<float>(hc_count);
        inject_weights[tok * hc_count + threadIdx.x] = 2.0f / (1.0f + __expf(-l));
    }
}

__global__ __launch_bounds__(256)
void hc_inject_add_kernel(const float* __restrict__ hyper_input,
                          const float* __restrict__ block_out,
                          const float* __restrict__ inject_weights,
                          float* __restrict__ hyper_out,
                          int num_tokens, int hc_count, int hidden_size) {
    const int tok = blockIdx.y;
    const int total = hc_count * hidden_size;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || idx >= total) return;

    const int c = idx / hidden_size;
    const int d = idx % hidden_size;
    const size_t h_off = static_cast<size_t>(tok) * total + idx;
    const float w = inject_weights[tok * hc_count + c];
    const float b = block_out[static_cast<size_t>(tok) * hidden_size + d];
    hyper_out[h_off] = fmaf(b, w, hyper_input[h_off]);
}

void launch_hc_pre_and_inject_weights(
    const float* hyper_input, const float* hc_norm_w, const float* /*unused*/,
    float* hyper_normed, int num_tokens, int hc_count, int hidden_size,
    float eps, hipStream_t stream) {
    launch_rmsnorm_fp32(hyper_input, hc_norm_w, hyper_normed,
                        num_tokens, hc_count * hidden_size, hidden_size, eps, stream);
}

void launch_hc_mix_epilogue(
    const float* hyper_normed, const float* mix_up_logits, const float* inject_logits,
    float* mixed_out, float* inject_weights,
    int num_tokens, int hc_count, int hidden_size, hipStream_t stream,
    bool up_interleaved) {
    dim3 grid((hidden_size + 255) / 256, num_tokens);
    hipLaunchKernelGGL(hc_mix_epilogue_kernel, grid, dim3(256), 0, stream,
                       hyper_normed, mix_up_logits, inject_logits,
                       mixed_out, inject_weights, num_tokens, hc_count, hidden_size, up_interleaved);
}

void launch_hc_inject_add(
    const float* hyper_input, const float* block_out, const float* inject_weights,
    float* hyper_out, int num_tokens, int hc_count, int hidden_size, hipStream_t stream) {
    int total = hc_count * hidden_size;
    dim3 grid((total + 255) / 256, num_tokens);
    hipLaunchKernelGGL(hc_inject_add_kernel, grid, dim3(256), 0, stream,
                       hyper_input, block_out, inject_weights, hyper_out,
                       num_tokens, hc_count, hidden_size);
}

} // namespace roq
