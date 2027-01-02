// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include <cstdio>

namespace roq {

// ============================================================================
// Sub-5us Lock-Free Dual-R9700 (gfx1201 x 2) One-Shot All-Reduce
//
// For batch=1 decode, Qwen4 all-reduces [1, 2048] FP32 = 8 KB (or 4 KB BF16)
// 80 times per token (40 attn + 40 MoE). Standard RCCL incurs ~20us launch/sync
// overhead (~1.6 ms/tok wasted!).
//
// This kernel uses:
//   - Direct PCIe P2P BAR mapping if hipDeviceCanAccessPeer == 1, OR
//   - Fine-grained coherent pinned host memory (hipHostMallocCoherent | hipHostMallocMapped)
//     for zero-copy PCIe 5.0 x16 coherent exchange across Threadripper root complex!
//   - System-scope atomic generation counters (__hip_atomic_store / __hip_atomic_load)
//     so BOTH GPUs execute asynchronously inside HIP Graphs with ZERO host sync!
// ============================================================================
__device__ __forceinline__ void p2p_wave32_fwht128(float v[4], int lane, uint32_t seed) {
    const uint32_t lb = lane << 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= rademacher_sign(seed, lb + i);
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peer = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float kInv = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInv;
}

__global__ __launch_bounds__(512)
void p2p_allreduce_oneshot_kernel(float* __restrict__ inout,
                                  float* __restrict__ write_buf_base,
                                  const float* __restrict__ read_buf_base,
                                  uint32_t* __restrict__ peer_flag_ptr,
                                  uint32_t* __restrict__ local_flag_ptr,
                                  uint32_t* __restrict__ my_seq_dev,
                                  int count, int slot_stride,
                                  float* __restrict__ hyper_inout,
                                  const float* __restrict__ inject_w,
                                  int hc_count,
                                  const float* __restrict__ next_hc_norm_w,
                                  float* __restrict__ next_hyper_norm,
                                  float* __restrict__ next_rot,
                                  float eps, uint32_t next_fwht_seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int count4 = count >> 2;

    // HIP-Graph-safe self-incrementing sequence counter in LOCAL VRAM (zero PCIe traffic!)
    // Double-buffered ping-pong slots (seq & 1): 1 barrier per reduce, ZERO PCIe reads when p2p_direct!
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t next_s = *my_seq_dev + 1u;
        *my_seq_dev = next_s;
        s_seq = next_s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    float* __restrict__ write_buf = write_buf_base + slot_off;
    const float* __restrict__ read_buf = read_buf_base + slot_off;

    // 1. PUSH exact FP32 local partial into peer's VRAM with explicit SCOPE_SYSTEM coherency (64-bit wide!)
    if ((count & 1) == 0) {
        const int count2 = count >> 1;
        uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf);
        const uint64_t* in64 = reinterpret_cast<const uint64_t*>(inout);
        for (int i = tid; i < count2; i += stride) {
            __hip_atomic_store(&w64[i], in64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    } else {
        uint32_t* w32 = reinterpret_cast<uint32_t*>(write_buf);
        const uint32_t* in32 = reinterpret_cast<const uint32_t*>(inout);
        for (int i = tid; i < count; i += stride) {
            __hip_atomic_store(&w32[i], in32[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // Single system-scope barrier: push seq to peer's local flag & poll MY OWN local flag!
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // 2. Read exact FP32 peer contribution from LOCAL VRAM (640 GB/s, ZERO PCIe reads!)
    if (hyper_inout != nullptr && inject_w != nullptr && next_hc_norm_w != nullptr && hc_count == 2048) {
        // Ultra-fused T=1..6 path: All-Reduce + HC inject + next RMSNorm + FWHT-128 in ONE launch!
        const int hidden_size = 2048;
        const int hidden4 = 512;
        const int T_tok = count / hidden_size;
        __shared__ float s_sum[2048];
        __shared__ float s_wave[16];
        const int wid = threadIdx.x >> 5;  // 0..15 (16 warps = 4 warps per HC branch!)
        const int lane = threadIdx.x & 31;
        const int c   = wid >> 2; // 0..3 (HC branch)
        const int sub = wid & 3;  // 0..3 (4 blocks of 128 floats each)
        const float* w_row = next_hc_norm_w + static_cast<size_t>(c) * hidden_size;

        for (int tok = 0; tok < T_tok; ++tok) {
            const float* in_tok = inout + static_cast<size_t>(tok) * hidden_size;
            const float* rd_tok = read_buf + static_cast<size_t>(tok) * hidden_size;
            for (int i = threadIdx.x; i < hidden4; i += 512) {
                float4 a = reinterpret_cast<const float4*>(in_tok)[i];
                float4 b = reinterpret_cast<const float4*>(rd_tok)[i];
                reinterpret_cast<float4*>(s_sum)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            }
            __syncthreads();

            const float wc = inject_w[tok * 4 + c];
            const size_t hc_off = (static_cast<size_t>(tok) * 4 + c) * hidden_size;
            float* h_row = hyper_inout + hc_off;

            float v[4][4];
            float sq = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int off = ((sub * 4 + bi) << 7) + (lane << 2);
                float4 sv = *reinterpret_cast<const float4*>(s_sum + off);
                float4 hv = *reinterpret_cast<const float4*>(h_row + off);
                v[bi][0] = fmaf(sv.x, wc, hv.x);
                v[bi][1] = fmaf(sv.y, wc, hv.y);
                v[bi][2] = fmaf(sv.z, wc, hv.z);
                v[bi][3] = fmaf(sv.w, wc, hv.w);
                *reinterpret_cast<float4*>(h_row + off) = make_float4(v[bi][0], v[bi][1], v[bi][2], v[bi][3]);
                sq = fmaf(v[bi][0], v[bi][0], fmaf(v[bi][1], v[bi][1], fmaf(v[bi][2], v[bi][2], fmaf(v[bi][3], v[bi][3], sq))));
            }
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_down(sq, sh, 32);
            if (lane == 0) s_wave[wid] = sq;
            __syncthreads();
            const float inv_rms = rsqrtf((s_wave[c * 4 + 0] + s_wave[c * 4 + 1] + s_wave[c * 4 + 2] + s_wave[c * 4 + 3]) /
                                         static_cast<float>(hidden_size) + eps);

            float* n_row = next_hyper_norm + hc_off;
            float* r_row = next_rot ? (next_rot + hc_off) : nullptr;
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int off = ((sub * 4 + bi) << 7) + (lane << 2);
                float4 nw = *reinterpret_cast<const float4*>(w_row + off);
                v[bi][0] *= inv_rms * (1.0f + nw.x);
                v[bi][1] *= inv_rms * (1.0f + nw.y);
                v[bi][2] *= inv_rms * (1.0f + nw.z);
                v[bi][3] *= inv_rms * (1.0f + nw.w);
                *reinterpret_cast<float4*>(n_row + off) = make_float4(v[bi][0], v[bi][1], v[bi][2], v[bi][3]);
                if (r_row != nullptr) {
                    if (next_fwht_seed != 0) p2p_wave32_fwht128(v[bi], lane, next_fwht_seed);
                    *reinterpret_cast<float4*>(r_row + off) = make_float4(v[bi][0], v[bi][1], v[bi][2], v[bi][3]);
                }
            }
            if (tok + 1 < T_tok) __syncthreads();
        }
    } else if (hyper_inout != nullptr && inject_w != nullptr) {
        const int H4 = (hc_count > 0) ? (count4 / (count / (hc_count > 0 ? hc_count : 1))) : count4;
        (void)H4;
        // count = T * hidden_size; hc_count = hidden_size passed when fused!
        const int hidden_size = hc_count;
        const int hidden4 = hidden_size >> 2;
        for (int i = tid; i < count4; i += stride) {
            int tok = i / hidden4;
            int d4  = i % hidden4;
            float w0 = inject_w[tok * 4 + 0], w1 = inject_w[tok * 4 + 1];
            float w2 = inject_w[tok * 4 + 2], w3 = inject_w[tok * 4 + 3];
            float4 a = reinterpret_cast<const float4*>(inout)[i];
            float4 b = reinterpret_cast<const float4*>(read_buf)[i];
            float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            float* hbase = hyper_inout + static_cast<size_t>(tok) * 4 * hidden_size;
            float4* h0 = reinterpret_cast<float4*>(hbase) + d4;
            float4* h1 = reinterpret_cast<float4*>(hbase + hidden_size) + d4;
            float4* h2 = reinterpret_cast<float4*>(hbase + 2 * hidden_size) + d4;
            float4* h3 = reinterpret_cast<float4*>(hbase + 3 * hidden_size) + d4;
            float4 v0 = *h0, v1 = *h1, v2 = *h2, v3 = *h3;
            *h0 = make_float4(fmaf(s.x, w0, v0.x), fmaf(s.y, w0, v0.y), fmaf(s.z, w0, v0.z), fmaf(s.w, w0, v0.w));
            *h1 = make_float4(fmaf(s.x, w1, v1.x), fmaf(s.y, w1, v1.y), fmaf(s.z, w1, v1.z), fmaf(s.w, w1, v1.w));
            *h2 = make_float4(fmaf(s.x, w2, v2.x), fmaf(s.y, w2, v2.y), fmaf(s.z, w2, v2.z), fmaf(s.w, w2, v2.w));
            *h3 = make_float4(fmaf(s.x, w3, v3.x), fmaf(s.y, w3, v3.y), fmaf(s.z, w3, v3.z), fmaf(s.w, w3, v3.w));
        }
    } else {
        if ((count & 1) == 0) {
            const int count2 = count >> 1;
            const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf);
            float2* io2 = reinterpret_cast<float2*>(inout);
            for (int i = tid; i < count2; i += stride) {
                uint64_t bits = __hip_atomic_load(&r64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float2 b;
                memcpy(&b, &bits, 8);
                float2 a = io2[i];
                io2[i] = make_float2(a.x + b.x, a.y + b.y);
            }
        } else {
            const uint32_t* r32 = reinterpret_cast<const uint32_t*>(read_buf);
            for (int i = tid; i < count; i += stride) {
                uint32_t bits = __hip_atomic_load(&r32[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float b;
                memcpy(&b, &bits, 4);
                inout[i] += b;
            }
        }
    }
    (void)hc_count;
}

void DualR9700Comm::init(int max_elements) {
    max_elems = max_elements;
    int count = 0;
    ROQ_HIP_CHECK(hipGetDeviceCount(&count));
    if (count < 2) {
        throw std::runtime_error("DualR9700Comm requires 2 GPUs");
    }

    int can01 = 0, can10 = 0;
    ROQ_HIP_CHECK(hipDeviceCanAccessPeer(&can01, 0, 1));
    ROQ_HIP_CHECK(hipDeviceCanAccessPeer(&can10, 1, 0));

    p2p_direct = false;
    if (can01 && can10) {
        ROQ_HIP_CHECK(hipSetDevice(0));
        hipError_t e0 = hipDeviceEnablePeerAccess(1, 0);
        ROQ_HIP_CHECK(hipSetDevice(1));
        hipError_t e1 = hipDeviceEnablePeerAccess(0, 0);
        if ((e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled) &&
            (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled)) {
            p2p_direct = true;
            (void)hipGetLastError();
        }
    }

    // Fallback host-pinned coherent flags when !p2p_direct
    ROQ_HIP_CHECK(hipHostMalloc(&flags, 64, hipHostMallocMapped | hipHostMallocCoherent));
    for (int i = 0; i < 4; ++i) flags[i] = 0;
    seq[0] = 0;
    seq[1] = 0;

    size_t bytes = 2ull * static_cast<size_t>(max_elems) * sizeof(float); // double-buffered ping-pong!
    if (p2p_direct) {
        // Allocate fine-grained (PCIe-coherent) VRAM buffers + local flags/seq on each GPU!
        // Enables ZERO-PCIe-READ PUSH-P2P: posted PCIe writes to peer VRAM, local reads from own VRAM!
        for (int r = 0; r < 2; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&buf[r]), bytes, hipDeviceMallocFinegrained));
            ROQ_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&gpu_flag[r]), 64, hipDeviceMallocFinegrained));
            ROQ_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&gpu_seq[r]), 64, hipDeviceMallocFinegrained));
            ROQ_HIP_CHECK(hipMemset(gpu_flag[r], 0, 64));
            ROQ_HIP_CHECK(hipMemset(gpu_seq[r], 0, 64));
        }
    } else {
        ROQ_HIP_CHECK(hipHostMalloc(&buf[0], bytes, hipHostMallocMapped | hipHostMallocCoherent));
        ROQ_HIP_CHECK(hipHostMalloc(&buf[1], bytes, hipHostMallocMapped | hipHostMallocCoherent));
        for (int r = 0; r < 2; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipMalloc(&gpu_seq[r], 64));
            ROQ_HIP_CHECK(hipMemset(gpu_seq[r], 0, 64));
        }
    }
}

void DualR9700Comm::destroy() {
    for (int r = 0; r < 2; ++r) {
        (void)hipSetDevice(r);
        if (gpu_seq[r])  { (void)hipFree(gpu_seq[r]);  gpu_seq[r]  = nullptr; }
        if (gpu_flag[r]) { (void)hipFree(gpu_flag[r]); gpu_flag[r] = nullptr; }
        if (buf[r]) {
            if (p2p_direct) (void)hipFree(buf[r]);
            else            (void)hipHostFree(buf[r]);
            buf[r] = nullptr;
        }
    }
    if (flags) { (void)hipHostFree(flags); flags = nullptr; }
}

// 64-CU Coherent Push-P2P Large AllReduce for prefill (count > 16384):
// - Packed 4x BF16 (uint64_t) when (count & 3) == 0 -> 2x less PCIe bandwidth (44.5ms -> ~22ms)!
// - Exact FP32 fallback when (count & 3) != 0 (and <=16384 stays exact FP32 oneshot for test_p2p!)
__device__ __forceinline__ uint16_t p2p_large_f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ float p2p_large_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__global__ __launch_bounds__(256)
void p2p_large_push_bf16_kernel(const float* __restrict__ inout,
                                float* __restrict__ write_buf_base,
                                uint32_t* __restrict__ my_seq_dev,
                                uint32_t* __restrict__ peer_flag,
                                int count, int slot_stride) {
    const uint32_t seq = (*my_seq_dev) + 1u;
    float* wbase = write_buf_base + static_cast<size_t>(seq & 1u) * slot_stride;
    const float4* in4 = reinterpret_cast<const float4*>(inout);
    const int stride = gridDim.x * blockDim.x;
    if ((count & 7) == 0) {
        // Explicit system-scope 64-bit stores (2x uint64_t = 8x BF16) guarantee peer BAR visibility
        // without relying on device-scope kernel-exit flushes.
        uint64_t* w64 = reinterpret_cast<uint64_t*>(wbase);
        const int count8 = count >> 3;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count8; i += stride) {
            const float4 a = in4[i * 2 + 0];
            const float4 b = in4[i * 2 + 1];
            uint64_t pk_lo = static_cast<uint64_t>(p2p_large_f32_to_bf16(a.x)) |
                             (static_cast<uint64_t>(p2p_large_f32_to_bf16(a.y)) << 16) |
                             (static_cast<uint64_t>(p2p_large_f32_to_bf16(a.z)) << 32) |
                             (static_cast<uint64_t>(p2p_large_f32_to_bf16(a.w)) << 48);
            uint64_t pk_hi = static_cast<uint64_t>(p2p_large_f32_to_bf16(b.x)) |
                             (static_cast<uint64_t>(p2p_large_f32_to_bf16(b.y)) << 16) |
                             (static_cast<uint64_t>(p2p_large_f32_to_bf16(b.z)) << 32) |
                             (static_cast<uint64_t>(p2p_large_f32_to_bf16(b.w)) << 48);
            __hip_atomic_store(&w64[i * 2 + 0], pk_lo, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&w64[i * 2 + 1], pk_hi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    } else {
        uint64_t* w64 = reinterpret_cast<uint64_t*>(wbase);
        const int count4 = count >> 2;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count4; i += stride) {
            float4 v = in4[i];
            uint64_t pk = static_cast<uint64_t>(p2p_large_f32_to_bf16(v.x)) |
                         (static_cast<uint64_t>(p2p_large_f32_to_bf16(v.y)) << 16) |
                         (static_cast<uint64_t>(p2p_large_f32_to_bf16(v.z)) << 32) |
                         (static_cast<uint64_t>(p2p_large_f32_to_bf16(v.w)) << 48);
            __hip_atomic_store(&w64[i], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    // Formal in-kernel last-block release chain: every block drains its system-scope writes,
    // synchronizes via device-scope ACQ_REL arrival counter in my_seq_dev[1], and only the
    // final block resets the counter and publishes peer_flag at RELEASE/SYSTEM scope.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* ctr = my_seq_dev + 1;
        uint32_t arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM) + 1u;
        if (arrived == gridDim.x) {
            __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(256)
void p2p_large_add_bf16_kernel(float* __restrict__ inout,
                               const float* __restrict__ read_buf_base,
                               uint32_t* __restrict__ local_flag_ptr,
                               const uint32_t* __restrict__ my_seq_dev,
                               int count, int slot_stride) {
    const uint32_t seq = *my_seq_dev;
    // Per-block system-scope acquire bridges peer's last-block release to every reader thread.
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    const float* rbase = read_buf_base + static_cast<size_t>(seq & 1u) * slot_stride;
    float4* io4 = reinterpret_cast<float4*>(inout);
    const int stride = gridDim.x * blockDim.x;
    if ((count & 7) == 0) {
        const uint64_t* r64 = reinterpret_cast<const uint64_t*>(rbase);
        const int count8 = count >> 3;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count8; i += stride) {
            const uint64_t pk_lo = __hip_atomic_load(&r64[i * 2 + 0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t pk_hi = __hip_atomic_load(&r64[i * 2 + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const float4 a0 = io4[i * 2 + 0];
            const float4 a1 = io4[i * 2 + 1];
            io4[i * 2 + 0] = make_float4(
                a0.x + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_lo)),
                a0.y + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_lo >> 16)),
                a0.z + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_lo >> 32)),
                a0.w + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_lo >> 48)));
            io4[i * 2 + 1] = make_float4(
                a1.x + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_hi)),
                a1.y + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_hi >> 16)),
                a1.z + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_hi >> 32)),
                a1.w + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk_hi >> 48)));
        }
    } else {
        const uint64_t* r64 = reinterpret_cast<const uint64_t*>(rbase);
        const int count4 = count >> 2;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count4; i += stride) {
            uint64_t pk = __hip_atomic_load(&r64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            float4 a = io4[i];
            io4[i] = make_float4(
                a.x + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk)),
                a.y + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk >> 16)),
                a.z + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk >> 32)),
                a.w + p2p_large_bf16_to_f32(static_cast<uint16_t>(pk >> 48)));
        }
    }
}

__global__ __launch_bounds__(256)
void p2p_large_push_fp32_kernel(const float* __restrict__ inout,
                                float* __restrict__ write_buf_base,
                                uint32_t* __restrict__ my_seq_dev,
                                uint32_t* __restrict__ peer_flag,
                                int count, int slot_stride) {
    const uint32_t seq = (*my_seq_dev) + 1u;
    uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf_base + static_cast<size_t>(seq & 1u) * slot_stride);
    const uint64_t* in64 = reinterpret_cast<const uint64_t*>(inout);
    const int count2 = count >> 1;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count2; i += stride) {
        __hip_atomic_store(&w64[i], in64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* ctr = my_seq_dev + 1;
        uint32_t arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM) + 1u;
        if (arrived == gridDim.x) {
            __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(peer_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(32)
void p2p_large_sync_kernel(uint32_t* __restrict__ local_flag_ptr,
                           uint32_t* __restrict__ my_seq_dev) {
    if (threadIdx.x == 0) {
        uint32_t seq = (*my_seq_dev) + 1u;
        *my_seq_dev = seq;
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
}

__global__ __launch_bounds__(256)
void p2p_large_add_fp32_kernel(float* __restrict__ inout,
                               const float* __restrict__ read_buf_base,
                               uint32_t* __restrict__ local_flag_ptr,
                               const uint32_t* __restrict__ my_seq_dev,
                               int count, int slot_stride) {
    const uint32_t seq = *my_seq_dev;
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf_base + static_cast<size_t>(seq & 1u) * slot_stride);
    float2* io2 = reinterpret_cast<float2*>(inout);
    const int count2 = count >> 1;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count2; i += stride) {
        uint64_t bits = __hip_atomic_load(&r64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        float2 b;
        memcpy(&b, &bits, 8);
        float2 a = io2[i];
        io2[i] = make_float2(a.x + b.x, a.y + b.y);
    }
}

void DualR9700Comm::allreduce_sum(int rank, float* d_inout, int count, hipStream_t stream,
                                  int push_blocks_max, int read_blocks_max) {
    const int peer = rank ^ 1;
    // When p2p_direct: PUSH to buf[peer] & gpu_flag[peer], READ from local buf[rank] & gpu_flag[rank]!
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    const int pb_cap = (push_blocks_max > 0) ? push_blocks_max : 64;
    const int rb_cap = (read_blocks_max > 0) ? read_blocks_max : 64;
    const int max_chunk = (max_elems > 0) ? (max_elems & ~3) : count;
    for (int off = 0; off < count; off += max_chunk) {
        int sub = (count - off > max_chunk) ? max_chunk : (count - off);
        float* ptr = d_inout + off;
        if (sub > 16384 && (sub & 3) == 0) {
            int elems = ((sub & 7) == 0) ? (sub / 8) : (sub / 4);
            int pblocks = (elems + 255) / 256;
            int rblocks = pblocks;
            if (pblocks > pb_cap) pblocks = pb_cap;
            if (rblocks > rb_cap) rblocks = rb_cap;
            hipLaunchKernelGGL(p2p_large_push_bf16_kernel, dim3(pblocks), dim3(256), 0, stream,
                               ptr, wbuf, gpu_seq[rank], pflg, sub, max_elems);
            hipLaunchKernelGGL(p2p_large_sync_kernel, dim3(1), dim3(32), 0, stream,
                               lflg, gpu_seq[rank]);
            hipLaunchKernelGGL(p2p_large_add_bf16_kernel, dim3(rblocks), dim3(256), 0, stream,
                               ptr, rbuf, lflg, gpu_seq[rank], sub, max_elems);
        } else if (sub > 16384 && (sub & 1) == 0) {
            int pblocks = (sub / 2 + 255) / 256;
            int rblocks = pblocks;
            if (pblocks > pb_cap) pblocks = pb_cap;
            if (rblocks > rb_cap) rblocks = rb_cap;
            hipLaunchKernelGGL(p2p_large_push_fp32_kernel, dim3(pblocks), dim3(256), 0, stream,
                               ptr, wbuf, gpu_seq[rank], pflg, sub, max_elems);
            hipLaunchKernelGGL(p2p_large_sync_kernel, dim3(1), dim3(32), 0, stream,
                               lflg, gpu_seq[rank]);
            hipLaunchKernelGGL(p2p_large_add_fp32_kernel, dim3(rblocks), dim3(256), 0, stream,
                               ptr, rbuf, lflg, gpu_seq[rank], sub, max_elems);
        } else {
            hipLaunchKernelGGL(p2p_allreduce_oneshot_kernel, dim3(1), dim3(512), 0, stream,
                               ptr, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                               sub, max_elems, nullptr, nullptr, 0,
                               nullptr, nullptr, nullptr, 1e-6f, 0u);
        }
    }
}

void DualR9700Comm::allreduce_sum_hc_inject(int rank, float* d_inout, float* d_hyper,
                                            const float* d_inject_w, int T, int hidden_size, int /*hc_count*/, hipStream_t stream,
                                            const float* next_hc_norm_w, float* next_hyper_norm,
                                            float* next_rot, float eps, uint32_t next_fwht_seed) {
    const int peer = rank ^ 1;
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    hipLaunchKernelGGL(p2p_allreduce_oneshot_kernel, dim3(1), dim3(512), 0, stream,
                       d_inout, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                       T * hidden_size, max_elems, d_hyper, d_inject_w, hidden_size,
                       next_hc_norm_w, next_hyper_norm, next_rot, eps, next_fwht_seed);
}

namespace {
__device__ __forceinline__ float p2p_round_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint16_t p2p_f32_to_bf16(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ float p2p_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}
} // namespace

// Fused BF16-Push P2P AllReduce + Muse-Glimmer PostNorm + ResidualAdd + Next PreNorm (1 launch, 2x less PCIe!)
__global__ __launch_bounds__(512)
void p2p_allreduce_mg_postnorm_prenorm_kernel(float* __restrict__ res,
                                              const float* __restrict__ sub,
                                              float* __restrict__ write_buf_base,
                                              const float* __restrict__ read_buf_base,
                                              uint32_t* __restrict__ peer_flag_ptr,
                                              uint32_t* __restrict__ local_flag_ptr,
                                              uint32_t* __restrict__ my_seq_dev,
                                              int H, int slot_stride,
                                              const float* __restrict__ post_w, float post_eps,
                                              const float* __restrict__ next_w, float next_eps,
                                              float* __restrict__ next_out) {
    __shared__ uint32_t s_seq;
    __shared__ float s_wave[16];
    __shared__ float s_rstd1;
    __shared__ float s_rstd2;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;

    if (tid == 0) {
        uint32_t next_s = *my_seq_dev + 1u;
        *my_seq_dev = next_s;
        s_seq = next_s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf_base + slot_off);
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf_base + slot_off);

    // 1. Push local partial as packed BF16 (2x less PCIe bytes: 13.3 KB for H=6656!)
    const float4* sub4 = reinterpret_cast<const float4*>(sub);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 512;
        if (i < H4) {
            float4 v = sub4[i];
            uint64_t pk = static_cast<uint64_t>(p2p_f32_to_bf16(v.x)) |
                         (static_cast<uint64_t>(p2p_f32_to_bf16(v.y)) << 16) |
                         (static_cast<uint64_t>(p2p_f32_to_bf16(v.z)) << 32) |
                         (static_cast<uint64_t>(p2p_f32_to_bf16(v.w)) << 48);
            __hip_atomic_store(&w64[i], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // 2. Read peer BF16 from LOCAL VRAM + sum + compute PostNorm RMS in registers (SCR=0B!)
    // Max H=8192 -> H4=2048 -> at most 4 float4s per thread!
    float4 s_loc[4];
    float ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 512;
        if (i < H4) {
            float4 a = sub4[i];
            uint64_t pk = __hip_atomic_load(&r64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            float4 sv = make_float4(
                p2p_round_bf16(a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk))),
                p2p_round_bf16(a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16))),
                p2p_round_bf16(a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32))),
                p2p_round_bf16(a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48))));
            s_loc[k] = sv;
            ss1 = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, ss1))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss1 += __shfl_down(ss1, off, 32);
    if (lane == 0) s_wave[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 16) ? s_wave[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
        if (lane == 0) s_rstd1 = rsqrtf(t / static_cast<float>(H) + post_eps);
    }
    __syncthreads();
    const float rstd1 = s_rstd1;

    // 3. Apply PostNorm + Residual Add + write res + compute Next PreNorm RMS!
    float4* res4 = reinterpret_cast<float4*>(res);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    float ss2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 512;
        if (i < H4) {
            float4 sv = s_loc[k];
            float4 pw = pw4[i];
            float4 rv0 = res4[i];
            float4 rv = make_float4(
                p2p_round_bf16(p2p_round_bf16(rv0.x) + p2p_round_bf16(sv.x * rstd1 * (1.0f + pw.x))),
                p2p_round_bf16(p2p_round_bf16(rv0.y) + p2p_round_bf16(sv.y * rstd1 * (1.0f + pw.y))),
                p2p_round_bf16(p2p_round_bf16(rv0.z) + p2p_round_bf16(sv.z * rstd1 * (1.0f + pw.z))),
                p2p_round_bf16(p2p_round_bf16(rv0.w) + p2p_round_bf16(sv.w * rstd1 * (1.0f + pw.w))));
            res4[i] = rv;
            s_loc[k] = rv;
            if (next_out != nullptr) {
                ss2 = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, ss2))));
            }
        }
    }
    if (next_out == nullptr) return;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss2 += __shfl_down(ss2, off, 32);
    if (lane == 0) s_wave[wid] = ss2;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 16) ? s_wave[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
        if (lane == 0) s_rstd2 = rsqrtf(t / static_cast<float>(H) + next_eps);
    }
    __syncthreads();
    const float rstd2 = s_rstd2;

    float4* no4 = reinterpret_cast<float4*>(next_out);
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 512;
        if (i < H4) {
            float4 rv = s_loc[k];
            float4 nw = nw4[i];
            no4[i] = make_float4(
                p2p_round_bf16(rv.x * rstd2 * (1.0f + nw.x)),
                p2p_round_bf16(rv.y * rstd2 * (1.0f + nw.y)),
                p2p_round_bf16(rv.z * rstd2 * (1.0f + nw.z)),
                p2p_round_bf16(rv.w * rstd2 * (1.0f + nw.w)));
        }
    }
}

// Multi-token (T=2..64) 16-CU Fused Coherent Read + Muse-Glimmer PostNorm + ResidualAdd + Next PreNorm
// Paired with 64-CU p2p_large_push_bf16_kernel + p2p_large_sync_kernel:
//   - Full 64-CU PCIe push + 16-CU parallel 1-pass register-cached PostNorm/Add/PreNorm (SCR=0B!)
//   - Reads peer fine-grained VRAM ONCE with __HIP_MEMORY_SCOPE_SYSTEM -> zero stale L0 cache lines!
__global__ __launch_bounds__(512)
void p2p_large_mg_postnorm_prenorm_kernel(float* __restrict__ res,
                                          const float* __restrict__ sub,
                                          const float* __restrict__ read_buf_base,
                                          uint32_t* __restrict__ local_flag_ptr,
                                          const uint32_t* __restrict__ my_seq_dev,
                                          int T, int H, int slot_stride,
                                          const float* __restrict__ post_w, float post_eps,
                                          const float* __restrict__ next_w, float next_eps,
                                          float* __restrict__ next_out) {
    // Dedicated s_rstd1/s_rstd2 prevent a WAR LDS race when Wave 0 writes s_wave[0] = ss2
    // before delayed waves on the peer CU of the WGP finish reading rstd1 under dual-stream contention!
    __shared__ float s_wave[16];
    __shared__ float s_rstd1;
    __shared__ float s_rstd2;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;

    const uint32_t seq = *my_seq_dev;
    // Per-block system-scope acquire bridges peer's last-block release to every reader thread.
    if (tid == 0) {
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    const uint64_t* r_base = reinterpret_cast<const uint64_t*>(read_buf_base + slot_off);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = next_w ? reinterpret_cast<const float4*>(next_w) : nullptr;

    // Grid-stride persistent token loop: when gridDim.x == T (serial) each block processes 1 token;
    // when gridDim.x < T (TP=2 compute/comm overlap) caps CU footprint so main-stream GEMMs never stall!
    for (int tok = blockIdx.x; tok < T; tok += gridDim.x) {
        const uint64_t* r_tok = r_base + static_cast<size_t>(tok) * H4;
        const float4* s_tok = reinterpret_cast<const float4*>(sub) + static_cast<size_t>(tok) * H4;
        float4* res_tok = reinterpret_cast<float4*>(res) + static_cast<size_t>(tok) * H4;

        // 1. Coalesced single-pass read of peer BF16 from fine-grained local VRAM + sum + PostNorm RMS (SCR=0B!)
        //    Uses identical tid + k*512 reduction order as T=1 p2p_allreduce_mg_postnorm_prenorm_kernel (100% bit-exact!)
        float4 s_loc[4];
        float ss1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 a = s_tok[i];
                uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float4 sv = make_float4(
                    p2p_round_bf16(a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk))),
                    p2p_round_bf16(a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16))),
                    p2p_round_bf16(a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32))),
                    p2p_round_bf16(a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48))));
                s_loc[k] = sv;
                ss1 = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, ss1))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss1 += __shfl_down(ss1, off, 32);
        if (lane == 0) s_wave[wid] = ss1;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 16) ? s_wave[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
            if (lane == 0) s_rstd1 = rsqrtf(t / static_cast<float>(H) + post_eps);
        }
        __syncthreads();
        const float rstd1 = s_rstd1;

        // 2. PostNorm + ResidualAdd + store res + Next PreNorm RMS
        float ss2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 sv = s_loc[k];
                float4 pw = pw4[i];
                float4 rv0 = res_tok[i];
                float4 rv = make_float4(
                    p2p_round_bf16(p2p_round_bf16(rv0.x) + p2p_round_bf16(sv.x * rstd1 * (1.0f + pw.x))),
                    p2p_round_bf16(p2p_round_bf16(rv0.y) + p2p_round_bf16(sv.y * rstd1 * (1.0f + pw.y))),
                    p2p_round_bf16(p2p_round_bf16(rv0.z) + p2p_round_bf16(sv.z * rstd1 * (1.0f + pw.z))),
                    p2p_round_bf16(p2p_round_bf16(rv0.w) + p2p_round_bf16(sv.w * rstd1 * (1.0f + pw.w))));
                res_tok[i] = rv;
                s_loc[k] = rv;
                if (next_out != nullptr) {
                    ss2 = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, ss2))));
                }
            }
        }
        if (next_out != nullptr) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss2 += __shfl_down(ss2, off, 32);
            if (lane == 0) s_wave[wid] = ss2;
            __syncthreads();
            if (wid == 0) {
                float t = (lane < 16) ? s_wave[lane] : 0.0f;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
                if (lane == 0) s_rstd2 = rsqrtf(t / static_cast<float>(H) + next_eps);
            }
            __syncthreads();
            const float rstd2 = s_rstd2;

            float4* no_tok = reinterpret_cast<float4*>(next_out) + static_cast<size_t>(tok) * H4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = tid + k * 512;
                if (i < H4) {
                    float4 rv = s_loc[k];
                    float4 nw = nw4[i];
                    no_tok[i] = make_float4(
                        p2p_round_bf16(rv.x * rstd2 * (1.0f + nw.x)),
                        p2p_round_bf16(rv.y * rstd2 * (1.0f + nw.y)),
                        p2p_round_bf16(rv.z * rstd2 * (1.0f + nw.z)),
                        p2p_round_bf16(rv.w * rstd2 * (1.0f + nw.w)));
                }
            }
        }
        if (tok + static_cast<int>(gridDim.x) < T) __syncthreads();
    }
}

void DualR9700Comm::allreduce_sum_mg_postnorm_prenorm(int rank, float* d_res, const float* d_sub,
                                                      const float* d_post_w, float post_eps,
                                                      const float* d_next_w, float next_eps,
                                                      float* d_next_out, int H, hipStream_t stream,
                                                      int T, int push_blocks_max, int read_blocks_max) {
    const int peer = rank ^ 1;
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    if (T == 1) {
        hipLaunchKernelGGL(p2p_allreduce_mg_postnorm_prenorm_kernel, dim3(1), dim3(512), 0, stream,
                           d_res, d_sub, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                           H, max_elems, d_post_w, post_eps, d_next_w, next_eps, d_next_out);
    } else {
        const int count = T * H;
        const int elems = ((count & 7) == 0) ? (count / 8) : (count / 4);
        int blocks = (elems + 255) / 256;
        const int pb_cap = (push_blocks_max > 0) ? push_blocks_max : 64;
        if (blocks > pb_cap) blocks = pb_cap;
        if (blocks < 1) blocks = 1;
        const int rblocks = (read_blocks_max > 0 && read_blocks_max < T) ? read_blocks_max : T;
        hipLaunchKernelGGL(p2p_large_push_bf16_kernel, dim3(blocks), dim3(256), 0, stream,
                           d_sub, wbuf, gpu_seq[rank], pflg, count, max_elems);
        hipLaunchKernelGGL(p2p_large_sync_kernel, dim3(1), dim3(32), 0, stream,
                           lflg, gpu_seq[rank]);
        hipLaunchKernelGGL(p2p_large_mg_postnorm_prenorm_kernel, dim3(rblocks), dim3(512), 0, stream,
                           d_res, d_sub, rbuf, lflg, gpu_seq[rank],
                           T, H, max_elems, d_post_w, post_eps, d_next_w, next_eps, d_next_out);
    }
}

// ============================================================================
// Fused BF16-Push P2P AllReduce + RMSNorm (e.g. Mistral-5 MoE Latent RMSNorm!)
// Single barrier for all T tokens (T=1..5, D<=8192): 2x less PCIe + -28 launches/tok!
// ============================================================================
__global__ __launch_bounds__(512)
void p2p_allreduce_bf16_rmsnorm_kernel(const float* __restrict__ sub,
                                       float* __restrict__ write_buf_base,
                                       const float* __restrict__ read_buf_base,
                                       uint32_t* __restrict__ peer_flag_ptr,
                                       uint32_t* __restrict__ local_flag_ptr,
                                       uint32_t* __restrict__ my_seq_dev,
                                       const float* __restrict__ norm_w,
                                       float* __restrict__ out,
                                       int T, int D, int slot_stride, float eps) {
    __shared__ uint32_t s_seq;
    __shared__ float s_wave[16];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int D4 = D >> 2;
    const int tot4 = T * D4;

    if (tid == 0) {
        uint32_t next_s = *my_seq_dev + 1u;
        *my_seq_dev = next_s;
        s_seq = next_s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf_base + slot_off);
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf_base + slot_off);

    // 1. Push all T*D values as packed 64-bit (4x BF16) with SCOPE_SYSTEM coherency
    const float4* sub4 = reinterpret_cast<const float4*>(sub);
    for (int i = tid; i < tot4; i += 512) {
        float4 v = sub4[i];
        uint64_t pk = static_cast<uint64_t>(p2p_f32_to_bf16(v.x)) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.y)) << 16) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.z)) << 32) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.w)) << 48);
        __hip_atomic_store(&w64[i], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // 2. Per-token sum + exact BF16-rounded RMSNorm in registers (D <= 8192 -> <= 4 float4/thread!)
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    for (int tok = 0; tok < T; ++tok) {
        const float4* s_tok = sub4 + static_cast<size_t>(tok) * D4;
        const uint64_t* r_tok = r64 + static_cast<size_t>(tok) * D4;
        float4* o_tok = reinterpret_cast<float4*>(out) + static_cast<size_t>(tok) * D4;

        float4 vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < D4) {
                float4 a = s_tok[i];
                uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float4 v = make_float4(
                    p2p_round_bf16(a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk))),
                    p2p_round_bf16(a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16))),
                    p2p_round_bf16(a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32))),
                    p2p_round_bf16(a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48))));
                vals[k] = v;
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
        if (lane == 0) s_wave[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 16) ? s_wave[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
            if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float rstd = s_wave[0];

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < D4) {
                float4 v = vals[k];
                float4 w = nw4[i];
                o_tok[i] = make_float4(
                    p2p_round_bf16(v.x * rstd * w.x),
                    p2p_round_bf16(v.y * rstd * w.y),
                    p2p_round_bf16(v.z * rstd * w.z),
                    p2p_round_bf16(v.w * rstd * w.w));
            }
        }
        if (tok + 1 < T) __syncthreads();
    }
}

void DualR9700Comm::allreduce_sum_bf16_rmsnorm(int rank, const float* d_sub, const float* d_norm_w,
                                               float* d_norm_out, int T, int D, float eps, hipStream_t stream) {
    const int peer = rank ^ 1;
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    hipLaunchKernelGGL(p2p_allreduce_bf16_rmsnorm_kernel, dim3(1), dim3(512), 0, stream,
                       d_sub, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                       d_norm_w, d_norm_out, T, D, max_elems, eps);
}

// ============================================================================
// Fused BF16-Push P2P AllReduce + Residual Add (optional extra_rep) + RMSNorm
// Used by Mistral-5 MTP (DSA wo + shared w2): 2x less PCIe + eliminates 2 launches/MTP step!
// ============================================================================
__global__ __launch_bounds__(512)
void p2p_allreduce_bf16_add_rmsnorm_kernel(float* __restrict__ res,
                                           const float* __restrict__ ar_sub,
                                           const float* __restrict__ extra_rep,
                                           float* __restrict__ write_buf_base,
                                           const float* __restrict__ read_buf_base,
                                           uint32_t* __restrict__ peer_flag_ptr,
                                           uint32_t* __restrict__ local_flag_ptr,
                                           uint32_t* __restrict__ my_seq_dev,
                                           const float* __restrict__ norm_w,
                                           float* __restrict__ out,
                                           int T, int H, int slot_stride, float eps) {
    __shared__ uint32_t s_seq;
    __shared__ float s_wave[16];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;
    const int tot4 = T * H4;

    if (tid == 0) {
        uint32_t next_s = *my_seq_dev + 1u;
        *my_seq_dev = next_s;
        s_seq = next_s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf_base + slot_off);
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf_base + slot_off);

    const float4* sub4 = reinterpret_cast<const float4*>(ar_sub);
    for (int i = tid; i < tot4; i += 512) {
        float4 v = sub4[i];
        uint64_t pk = static_cast<uint64_t>(p2p_f32_to_bf16(v.x)) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.y)) << 16) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.z)) << 32) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.w)) << 48);
        __hip_atomic_store(&w64[i], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    for (int tok = 0; tok < T; ++tok) {
        float4* res_tok = reinterpret_cast<float4*>(res) + static_cast<size_t>(tok) * H4;
        const float4* s_tok = sub4 + static_cast<size_t>(tok) * H4;
        const uint64_t* r_tok = r64 + static_cast<size_t>(tok) * H4;
        const float4* e_tok = extra_rep ? (reinterpret_cast<const float4*>(extra_rep) + static_cast<size_t>(tok) * H4) : nullptr;
        float4* o_tok = reinterpret_cast<float4*>(out) + static_cast<size_t>(tok) * H4;

        float4 vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 a = s_tok[i];
                uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float4 u = make_float4(
                    p2p_round_bf16(a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk))),
                    p2p_round_bf16(a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16))),
                    p2p_round_bf16(a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32))),
                    p2p_round_bf16(a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48))));
                if (e_tok != nullptr) {
                    float4 ev = e_tok[i];
                    u.x = p2p_round_bf16(p2p_round_bf16(ev.x) + u.x);
                    u.y = p2p_round_bf16(p2p_round_bf16(ev.y) + u.y);
                    u.z = p2p_round_bf16(p2p_round_bf16(ev.z) + u.z);
                    u.w = p2p_round_bf16(p2p_round_bf16(ev.w) + u.w);
                }
                float4 rv0 = res_tok[i];
                float4 nv = make_float4(
                    p2p_round_bf16(p2p_round_bf16(rv0.x) + u.x),
                    p2p_round_bf16(p2p_round_bf16(rv0.y) + u.y),
                    p2p_round_bf16(p2p_round_bf16(rv0.z) + u.z),
                    p2p_round_bf16(p2p_round_bf16(rv0.w) + u.w));
                res_tok[i] = nv;
                vals[k] = nv;
                ss = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, ss))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
        if (lane == 0) s_wave[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 16) ? s_wave[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) t += __shfl_down(t, off, 32);
            if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float rstd = s_wave[0];

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 nv = vals[k];
                float4 w = nw4[i];
                o_tok[i] = make_float4(
                    p2p_round_bf16(nv.x * rstd * w.x),
                    p2p_round_bf16(nv.y * rstd * w.y),
                    p2p_round_bf16(nv.z * rstd * w.z),
                    p2p_round_bf16(nv.w * rstd * w.w));
            }
        }
        if (tok + 1 < T) __syncthreads();
    }
}

void DualR9700Comm::allreduce_sum_bf16_add_rmsnorm(int rank, float* d_res, const float* d_ar_sub,
                                                   const float* d_extra_rep, const float* d_norm_w,
                                                   float* d_out, int T, int H, float eps, hipStream_t stream) {
    const int peer = rank ^ 1;
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    hipLaunchKernelGGL(p2p_allreduce_bf16_add_rmsnorm_kernel, dim3(1), dim3(512), 0, stream,
                       d_res, d_ar_sub, d_extra_rep, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                       d_norm_w, d_out, T, H, max_elems, eps);
}

// ============================================================================
// Fused BF16-Push P2P AllReduce + Mistral-5 Wide-Residual Write + Next Read/RMSNorm
// Single barrier for all T=1..5 tokens, H<=8192! Eliminates 72 launches & 72 VRAM passes/tok!
// ============================================================================
__global__ __launch_bounds__(512)
void p2p_allreduce_m5_wide_write_read_kernel(float* __restrict__ streams,
                                             const float* __restrict__ ar_sub,
                                             const float* __restrict__ extra_rep,
                                             float* __restrict__ write_buf_base,
                                             const float* __restrict__ read_buf_base,
                                             uint32_t* __restrict__ peer_flag_ptr,
                                             uint32_t* __restrict__ local_flag_ptr,
                                             uint32_t* __restrict__ my_seq_dev,
                                             float ww0, float ww1, float ww2,
                                             float rt0, float rt1, float rt2,
                                             int has_r1, float rd1_0, float rd1_1, float rd1_2,
                                             const float* __restrict__ nw1, float* __restrict__ out1,
                                             int has_r2, float rd2_0, float rd2_1, float rd2_2,
                                             const float* __restrict__ nw2, float* __restrict__ out2,
                                             int T, int H, int slot_stride, float eps) {
    __shared__ uint32_t s_seq;
    __shared__ float s_w1[16];
    __shared__ float s_w2[16];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int H4 = H >> 2;
    const int tot4 = T * H4;

    if (tid == 0) {
        uint32_t next_s = *my_seq_dev + 1u;
        *my_seq_dev = next_s;
        s_seq = next_s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf_base + slot_off);
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf_base + slot_off);

    // 1. Push all T*H local partials as packed 64-bit (4x BF16) with SCOPE_SYSTEM coherency
    const float4* sub4 = reinterpret_cast<const float4*>(ar_sub);
    for (int i = tid; i < tot4; i += 512) {
        float4 v = sub4[i];
        uint64_t pk = static_cast<uint64_t>(p2p_f32_to_bf16(v.x)) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.y)) << 16) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.z)) << 32) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.w)) << 48);
        __hip_atomic_store(&w64[i], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // 2. Fused Wide-Residual write + next Read + RMSNorm in registers (zero stream re-reads!)
    const float4* nw1_4 = has_r1 ? reinterpret_cast<const float4*>(nw1) : nullptr;
    const float4* nw2_4 = has_r2 ? reinterpret_cast<const float4*>(nw2) : nullptr;

    for (int tok = 0; tok < T; ++tok) {
        float4* s0 = reinterpret_cast<float4*>(streams + static_cast<size_t>(tok) * 3 * H);
        float4* s1 = s0 + H4;
        float4* s2 = s1 + H4;
        const float4* a_tok = sub4 + static_cast<size_t>(tok) * H4;
        const uint64_t* r_tok = r64 + static_cast<size_t>(tok) * H4;
        const float4* e_tok = extra_rep ? (reinterpret_cast<const float4*>(extra_rep) + static_cast<size_t>(tok) * H4) : nullptr;

        float4 m1_reg[4], m2_reg[4];
        float ss1 = 0.0f, ss2 = 0.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 a = a_tok[i];
                uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float4 u = make_float4(
                    p2p_round_bf16(a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk))),
                    p2p_round_bf16(a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16))),
                    p2p_round_bf16(a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32))),
                    p2p_round_bf16(a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48))));
                if (e_tok != nullptr) {
                    float4 ev = e_tok[i];
                    u.x = p2p_round_bf16(p2p_round_bf16(ev.x) + u.x);
                    u.y = p2p_round_bf16(p2p_round_bf16(ev.y) + u.y);
                    u.z = p2p_round_bf16(p2p_round_bf16(ev.z) + u.z);
                    u.w = p2p_round_bf16(p2p_round_bf16(ev.w) + u.w);
                }
                float4 v0 = s0[i], v1 = s1[i], v2 = s2[i];
                float4 ns0 = make_float4(
                    p2p_round_bf16(fmaf(u.x, ww0, v0.x * rt0)), p2p_round_bf16(fmaf(u.y, ww0, v0.y * rt0)),
                    p2p_round_bf16(fmaf(u.z, ww0, v0.z * rt0)), p2p_round_bf16(fmaf(u.w, ww0, v0.w * rt0)));
                float4 ns1 = make_float4(
                    p2p_round_bf16(fmaf(u.x, ww1, v1.x * rt1)), p2p_round_bf16(fmaf(u.y, ww1, v1.y * rt1)),
                    p2p_round_bf16(fmaf(u.z, ww1, v1.z * rt1)), p2p_round_bf16(fmaf(u.w, ww1, v1.w * rt1)));
                float4 ns2 = make_float4(
                    p2p_round_bf16(fmaf(u.x, ww2, v2.x * rt2)), p2p_round_bf16(fmaf(u.y, ww2, v2.y * rt2)),
                    p2p_round_bf16(fmaf(u.z, ww2, v2.z * rt2)), p2p_round_bf16(fmaf(u.w, ww2, v2.w * rt2)));
                s0[i] = ns0; s1[i] = ns1; s2[i] = ns2;

                if (has_r1) {
                    float4 m1 = make_float4(
                        p2p_round_bf16(fmaf(rd1_2, ns2.x, fmaf(rd1_1, ns1.x, rd1_0 * ns0.x))),
                        p2p_round_bf16(fmaf(rd1_2, ns2.y, fmaf(rd1_1, ns1.y, rd1_0 * ns0.y))),
                        p2p_round_bf16(fmaf(rd1_2, ns2.z, fmaf(rd1_1, ns1.z, rd1_0 * ns0.z))),
                        p2p_round_bf16(fmaf(rd1_2, ns2.w, fmaf(rd1_1, ns1.w, rd1_0 * ns0.w))));
                    m1_reg[k] = m1;
                    ss1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, ss1))));
                }
                if (has_r2) {
                    float4 m2 = make_float4(
                        p2p_round_bf16(fmaf(rd2_2, ns2.x, fmaf(rd2_1, ns1.x, rd2_0 * ns0.x))),
                        p2p_round_bf16(fmaf(rd2_2, ns2.y, fmaf(rd2_1, ns1.y, rd2_0 * ns0.y))),
                        p2p_round_bf16(fmaf(rd2_2, ns2.z, fmaf(rd2_1, ns1.z, rd2_0 * ns0.z))),
                        p2p_round_bf16(fmaf(rd2_2, ns2.w, fmaf(rd2_1, ns1.w, rd2_0 * ns0.w))));
                    m2_reg[k] = m2;
                    ss2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, ss2))));
                }
            }
        }

        if (!has_r1 && !has_r2) {
            if (tok + 1 < T) __syncthreads();
            continue;
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss1 += __shfl_down(ss1, off, 32);
            ss2 += __shfl_down(ss2, off, 32);
        }
        if (lane == 0) { s_w1[wid] = ss1; s_w2[wid] = ss2; }
        __syncthreads();
        if (wid == 0) {
            float t1 = (lane < 16) ? s_w1[lane] : 0.0f;
            float t2 = (lane < 16) ? s_w2[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                t1 += __shfl_down(t1, off, 32);
                t2 += __shfl_down(t2, off, 32);
            }
            if (lane == 0) {
                s_w1[0] = has_r1 ? rsqrtf(t1 / static_cast<float>(H) + eps) : 0.0f;
                s_w2[0] = has_r2 ? rsqrtf(t2 / static_cast<float>(H) + eps) : 0.0f;
            }
        }
        __syncthreads();
        const float rstd1 = s_w1[0];
        const float rstd2 = s_w2[0];

        float4* o1_tok = has_r1 ? (reinterpret_cast<float4*>(out1) + static_cast<size_t>(tok) * H4) : nullptr;
        float4* o2_tok = has_r2 ? (reinterpret_cast<float4*>(out2) + static_cast<size_t>(tok) * H4) : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                if (has_r1) {
                    float4 m1 = m1_reg[k];
                    float4 w1 = nw1_4[i];
                    o1_tok[i] = make_float4(
                        p2p_round_bf16(m1.x * rstd1 * w1.x), p2p_round_bf16(m1.y * rstd1 * w1.y),
                        p2p_round_bf16(m1.z * rstd1 * w1.z), p2p_round_bf16(m1.w * rstd1 * w1.w));
                }
                if (has_r2) {
                    float4 m2 = m2_reg[k];
                    float4 w2 = nw2_4[i];
                    o2_tok[i] = make_float4(
                        p2p_round_bf16(m2.x * rstd2 * w2.x), p2p_round_bf16(m2.y * rstd2 * w2.y),
                        p2p_round_bf16(m2.z * rstd2 * w2.z), p2p_round_bf16(m2.w * rstd2 * w2.w));
                }
            }
        }
        if (tok + 1 < T) __syncthreads();
    }
}

void DualR9700Comm::allreduce_sum_m5_wide_write_read(int rank, float* d_streams,
                                                     const float* d_ar_sub, const float* d_extra_rep,
                                                     const float ww[3], const float rt[3],
                                                     bool has_r1, const float rd1[3], const float* d_nw1, float* d_out1,
                                                     bool has_r2, const float rd2[3], const float* d_nw2, float* d_out2,
                                                     int T, int H, float eps, hipStream_t stream) {
    const int peer = rank ^ 1;
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    hipLaunchKernelGGL(p2p_allreduce_m5_wide_write_read_kernel, dim3(1), dim3(512), 0, stream,
                       d_streams, d_ar_sub, d_extra_rep, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                       ww[0], ww[1], ww[2], rt[0], rt[1], rt[2],
                       has_r1 ? 1 : 0, rd1[0], rd1[1], rd1[2], d_nw1, d_out1,
                       has_r2 ? 1 : 0, rd2[0], rd2[1], rd2[2], d_nw2, d_out2,
                       T, H, max_elems, eps);
}

// ============================================================================
// Fused BF16-Push P2P AllReduce + Optional Sandwich RMSNorm + Hy4.1 iHC (hc=4) / DFly (hc=1) Add
// Supports T=1..8, H<=8192 (H=3072 -> H4=768 -> only 2 float4 regs/thread, 64B LDS, SCR=0B!)
// ============================================================================
__global__ __launch_bounds__(512)
void p2p_allreduce_hy4_post_kernel(float* __restrict__ hc_streams,
                                   const float* __restrict__ sub_out,
                                   float* __restrict__ write_buf_base,
                                   const float* __restrict__ read_buf_base,
                                   uint32_t* __restrict__ peer_flag_ptr,
                                   uint32_t* __restrict__ local_flag_ptr,
                                   uint32_t* __restrict__ my_seq_dev,
                                   const float* __restrict__ post_w,
                                   const float* __restrict__ post_norm_w,
                                   int T, int H, int hc_mult, int slot_stride, float rms_eps) {
    __shared__ uint32_t s_seq;
    __shared__ float s_wave[16];
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int H4   = H >> 2;
    const int tot4 = T * H4;

    if (tid == 0) {
        uint32_t next_s = *my_seq_dev + 1u;
        *my_seq_dev = next_s;
        s_seq = next_s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = static_cast<size_t>(seq & 1u) * static_cast<size_t>(slot_stride);
    uint64_t* w64 = reinterpret_cast<uint64_t*>(write_buf_base + slot_off);
    const uint64_t* r64 = reinterpret_cast<const uint64_t*>(read_buf_base + slot_off);

    // 1. Push all T*H local partials as 4x BF16 (64-bit SCOPE_SYSTEM stores -> 2x less PCIe traffic!)
    const float4* sub4 = reinterpret_cast<const float4*>(sub_out);
    for (int i = tid; i < tot4; i += 512) {
        float4 v = sub4[i];
        uint64_t pk = static_cast<uint64_t>(p2p_f32_to_bf16(v.x)) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.y)) << 16) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.z)) << 32) |
                     (static_cast<uint64_t>(p2p_f32_to_bf16(v.w)) << 48);
        __hip_atomic_store(&w64[i], pk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag_ptr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(local_flag_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const float4* nw4 = post_norm_w ? reinterpret_cast<const float4*>(post_norm_w) : nullptr;

    // Fast parallel multi-token path (T = 2..8): 2 waves (64 threads) per token run ALL tokens concurrently
    // with only 1 barrier instead of 2*T serial barriers! Zero VGPR array (SCR=0B, SPILL=0)!
    if (T >= 2 && T <= 8) {
        const int tok = wid >> 1; // 0..7
        if (tok < T) {
            const int sw   = wid & 1; // 0..1
            const int ltid = (sw << 5) | lane; // 0..63
            const float4*   a_tok = sub4 + static_cast<size_t>(tok) * H4;
            const uint64_t* r_tok = r64  + static_cast<size_t>(tok) * H4;

            float rstd = 1.0f;
            if (nw4 != nullptr) {
                float ss = 0.0f;
                for (int i = ltid; i < H4; i += 64) {
                    float4 a = a_tok[i];
                    uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    float u0 = a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk));
                    float u1 = a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16));
                    float u2 = a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32));
                    float u3 = a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48));
                    ss = fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, fmaf(u3, u3, ss))));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
                if (lane == 0) s_wave[wid] = ss;
            }
            __syncthreads();
            if (nw4 != nullptr) {
                rstd = rsqrtf((s_wave[tok * 2] + s_wave[tok * 2 + 1]) / static_cast<float>(H) + rms_eps);
            }

            if (hc_mult == 4 && post_w != nullptr) {
                const float* po = post_w + static_cast<size_t>(tok) * 4;
                const float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];
                float4* s0 = reinterpret_cast<float4*>(hc_streams + static_cast<size_t>(tok) * 4 * H);
                float4* s1 = s0 + H4;
                float4* s2 = s1 + H4;
                float4* s3 = s2 + H4;
                for (int i = ltid; i < H4; i += 64) {
                    float4 a = a_tok[i];
                    uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    float4 u = make_float4(
                        a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk)),
                        a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16)),
                        a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32)),
                        a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48)));
                    if (nw4 != nullptr) {
                        float4 w = nw4[i];
                        u.x *= rstd * w.x; u.y *= rstd * w.y;
                        u.z *= rstd * w.z; u.w *= rstd * w.w;
                    }
                    float4 v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
                    s0[i] = make_float4(fmaf(p0, u.x, v0.x), fmaf(p0, u.y, v0.y), fmaf(p0, u.z, v0.z), fmaf(p0, u.w, v0.w));
                    s1[i] = make_float4(fmaf(p1, u.x, v1.x), fmaf(p1, u.y, v1.y), fmaf(p1, u.z, v1.z), fmaf(p1, u.w, v1.w));
                    s2[i] = make_float4(fmaf(p2, u.x, v2.x), fmaf(p2, u.y, v2.y), fmaf(p2, u.z, v2.z), fmaf(p2, u.w, v2.w));
                    s3[i] = make_float4(fmaf(p3, u.x, v3.x), fmaf(p3, u.y, v3.y), fmaf(p3, u.z, v3.z), fmaf(p3, u.w, v3.w));
                }
            } else {
                float4* s0 = reinterpret_cast<float4*>(hc_streams + static_cast<size_t>(tok) * H);
                for (int i = ltid; i < H4; i += 64) {
                    float4 a = a_tok[i];
                    uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    float4 u = make_float4(
                        a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk)),
                        a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16)),
                        a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32)),
                        a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48)));
                    if (nw4 != nullptr) {
                        float4 w = nw4[i];
                        u.x *= rstd * w.x; u.y *= rstd * w.y;
                        u.z *= rstd * w.z; u.w *= rstd * w.w;
                    }
                    float4 v0 = s0[i];
                    s0[i] = make_float4(v0.x + u.x, v0.y + u.y, v0.z + u.z, v0.w + u.w);
                }
            }
        } else {
            __syncthreads();
        }
        return;
    }

    for (int tok = 0; tok < T; ++tok) {
        const float4*   a_tok = sub4 + static_cast<size_t>(tok) * H4;
        const uint64_t* r_tok = r64  + static_cast<size_t>(tok) * H4;

        float4 vals[4];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 512;
            if (i < H4) {
                float4 a = a_tok[i];
                uint64_t pk = __hip_atomic_load(&r_tok[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                float4 u = make_float4(
                    a.x + p2p_bf16_to_f32(static_cast<uint16_t>(pk)),
                    a.y + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 16)),
                    a.z + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 32)),
                    a.w + p2p_bf16_to_f32(static_cast<uint16_t>(pk >> 48)));
                vals[k] = u;
                if (nw4 != nullptr) {
                    ss = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, ss))));
                }
            }
        }

        float rstd = 1.0f;
        if (nw4 != nullptr) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
            if (lane == 0) s_wave[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float s_tot = (lane < 16) ? s_wave[lane] : 0.0f;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) s_tot += __shfl_down(s_tot, off, 32);
                if (lane == 0) s_wave[0] = rsqrtf(s_tot / static_cast<float>(H) + rms_eps);
            }
            __syncthreads();
            rstd = s_wave[0];
        }

        if (hc_mult == 4 && post_w != nullptr) {
            const float* po = post_w + static_cast<size_t>(tok) * 4;
            const float p0 = po[0], p1 = po[1], p2 = po[2], p3 = po[3];
            float4* s0 = reinterpret_cast<float4*>(hc_streams + static_cast<size_t>(tok) * 4 * H);
            float4* s1 = s0 + H4;
            float4* s2 = s1 + H4;
            float4* s3 = s2 + H4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = tid + k * 512;
                if (i < H4) {
                    float4 u = vals[k];
                    if (nw4 != nullptr) {
                        float4 w = nw4[i];
                        u.x *= rstd * w.x; u.y *= rstd * w.y;
                        u.z *= rstd * w.z; u.w *= rstd * w.w;
                    }
                    float4 v0 = s0[i], v1 = s1[i], v2 = s2[i], v3 = s3[i];
                    s0[i] = make_float4(fmaf(p0, u.x, v0.x), fmaf(p0, u.y, v0.y), fmaf(p0, u.z, v0.z), fmaf(p0, u.w, v0.w));
                    s1[i] = make_float4(fmaf(p1, u.x, v1.x), fmaf(p1, u.y, v1.y), fmaf(p1, u.z, v1.z), fmaf(p1, u.w, v1.w));
                    s2[i] = make_float4(fmaf(p2, u.x, v2.x), fmaf(p2, u.y, v2.y), fmaf(p2, u.z, v2.z), fmaf(p2, u.w, v2.w));
                    s3[i] = make_float4(fmaf(p3, u.x, v3.x), fmaf(p3, u.y, v3.y), fmaf(p3, u.z, v3.z), fmaf(p3, u.w, v3.w));
                }
            }
        } else {
            // Single-stream residual add (DFly2.1 layers: hidden += post_norm(allreduce(sub_out)))
            float4* s0 = reinterpret_cast<float4*>(hc_streams + static_cast<size_t>(tok) * H);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = tid + k * 512;
                if (i < H4) {
                    float4 u = vals[k];
                    if (nw4 != nullptr) {
                        float4 w = nw4[i];
                        u.x *= rstd * w.x; u.y *= rstd * w.y;
                        u.z *= rstd * w.z; u.w *= rstd * w.w;
                    }
                    float4 v0 = s0[i];
                    s0[i] = make_float4(v0.x + u.x, v0.y + u.y, v0.z + u.z, v0.w + u.w);
                }
            }
        }
        if (tok + 1 < T) __syncthreads();
    }
}

void DualR9700Comm::allreduce_sum_hy4_post(int rank, float* d_hc_streams, const float* d_sub_out,
                                           const float* d_post, const float* d_post_norm_w,
                                           int T, int H, int hc_mult, float rms_eps, hipStream_t stream) {
    const int peer = rank ^ 1;
    float*    wbuf = p2p_direct ? buf[peer] : buf[rank];
    float*    rbuf = p2p_direct ? buf[rank] : buf[peer];
    uint32_t* pflg = p2p_direct ? gpu_flag[peer] : &flags[rank];
    uint32_t* lflg = p2p_direct ? gpu_flag[rank] : &flags[peer];
    hipLaunchKernelGGL(p2p_allreduce_hy4_post_kernel, dim3(1), dim3(512), 0, stream,
                       d_hc_streams, d_sub_out, wbuf, rbuf, pflg, lflg, gpu_seq[rank],
                       d_post, d_post_norm_w, T, H, hc_mult, max_elems, rms_eps);
}

// ============================================================================
// Multi-GPU Pipeline Stage Communicator (PP = 2..8, e.g. 3x/4x R9700)
// ============================================================================
void PipelineStageComm::init(int pp_stages, const int* devs, size_t max_bounce_floats) {
    destroy();
    num_stages = std::max(1, std::min(pp_stages, kMaxStages));
    for (int s = 0; s < num_stages; ++s) {
        device_ids[s] = devs ? devs[s] : s;
        p2p_link[s] = false;
        ROQ_HIP_CHECK(hipSetDevice(device_ids[s]));
        ROQ_HIP_CHECK(hipEventCreateWithFlags(&stage_ev[s], hipEventDisableTiming));
    }

    bool need_bounce = false;
    for (int s = 0; s + 1 < num_stages; ++s) {
        int d0 = device_ids[s];
        int d1 = device_ids[s + 1];
        int can01 = 0, can10 = 0;
        (void)hipDeviceCanAccessPeer(&can01, d0, d1);
        (void)hipDeviceCanAccessPeer(&can10, d1, d0);
        if (can01 && can10) {
            ROQ_HIP_CHECK(hipSetDevice(d0));
            hipError_t e0 = hipDeviceEnablePeerAccess(d1, 0);
            if (e0 != hipSuccess && e0 != hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            ROQ_HIP_CHECK(hipSetDevice(d1));
            hipError_t e1 = hipDeviceEnablePeerAccess(d0, 0);
            if (e1 != hipSuccess && e1 != hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            p2p_link[s] = (e0 == hipSuccess || e0 == hipErrorPeerAccessAlreadyEnabled) &&
                          (e1 == hipSuccess || e1 == hipErrorPeerAccessAlreadyEnabled);
        }
        if (!p2p_link[s]) need_bounce = true;
    }

    if (need_bounce) {
        h_bounce_cap = std::max<size_t>(max_bounce_floats, 4ULL * 1024 * 1024);
        ROQ_HIP_CHECK(hipSetDevice(device_ids[0]));
        ROQ_HIP_CHECK(hipHostMalloc(&h_bounce, h_bounce_cap * sizeof(float), hipHostMallocDefault));
    }
}

void PipelineStageComm::destroy() {
    for (int s = 0; s < kMaxStages; ++s) {
        if (stage_ev[s]) {
            (void)hipSetDevice(device_ids[s]);
            (void)hipEventDestroy(stage_ev[s]);
            stage_ev[s] = nullptr;
        }
        p2p_link[s] = false;
    }
    if (h_bounce) {
        (void)hipHostFree(h_bounce);
        h_bounce = nullptr;
        h_bounce_cap = 0;
    }
    num_stages = 1;
}

void PipelineStageComm::send_async(int src_stage, int dst_stage,
                                   const float* d_src, float* d_dst, size_t num_floats,
                                   hipStream_t src_stream, hipStream_t dst_stream) {
    if (num_floats == 0 || src_stage == dst_stage) return;
    const int src_dev = device_ids[src_stage];
    const int dst_dev = device_ids[dst_stage];
    const size_t bytes = num_floats * sizeof(float);

    if (dst_stage == src_stage + 1 && p2p_link[src_stage]) {
        ROQ_HIP_CHECK(hipSetDevice(src_dev));
        ROQ_HIP_CHECK(hipEventRecord(stage_ev[src_stage], src_stream));
        ROQ_HIP_CHECK(hipSetDevice(dst_dev));
        ROQ_HIP_CHECK(hipStreamWaitEvent(dst_stream, stage_ev[src_stage], 0));
        ROQ_HIP_CHECK(hipMemcpyPeerAsync(d_dst, dst_dev, d_src, src_dev, bytes, dst_stream));
        return;
    }

    // Fallback when direct P2P is unavailable on a pair: pinned host bounce (event-chained, 0 extra VRAM)
    if (num_floats > h_bounce_cap) {
        if (h_bounce) {
            (void)hipStreamSynchronize(src_stream);
            (void)hipStreamSynchronize(dst_stream);
            (void)hipHostFree(h_bounce);
        }
        h_bounce_cap = num_floats;
        ROQ_HIP_CHECK(hipSetDevice(src_dev));
        ROQ_HIP_CHECK(hipHostMalloc(&h_bounce, bytes, hipHostMallocDefault));
    }
    ROQ_HIP_CHECK(hipSetDevice(src_dev));
    ROQ_HIP_CHECK(hipMemcpyAsync(h_bounce, d_src, bytes, hipMemcpyDeviceToHost, src_stream));
    ROQ_HIP_CHECK(hipEventRecord(stage_ev[src_stage], src_stream));
    ROQ_HIP_CHECK(hipSetDevice(dst_dev));
    ROQ_HIP_CHECK(hipStreamWaitEvent(dst_stream, stage_ev[src_stage], 0));
    ROQ_HIP_CHECK(hipMemcpyAsync(d_dst, h_bounce, bytes, hipMemcpyHostToDevice, dst_stream));
}

} // namespace roq
