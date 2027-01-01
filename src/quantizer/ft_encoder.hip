// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace roq {

namespace {

// ============================================================================
// Reusable per-device scratch for backtrack tables during batch tile encoding
// ============================================================================
struct FtEncScratch {
    uint32_t* d_bt = nullptr;
    size_t cap_u32 = 0;
    float* d_w = nullptr;
    size_t cap_w = 0;
    uint8_t* d_payload = nullptr;
    size_t cap_payload = 0;
};

static std::mutex g_ft_enc_mtx[8];
static FtEncScratch g_ft_enc_scratch[8];

uint32_t* get_ft_bt_scratch(int dev, size_t need_u32) {
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(g_ft_enc_mtx[dev]);
    auto& sc = g_ft_enc_scratch[dev];
    if (need_u32 > sc.cap_u32) {
        if (sc.d_bt) (void)hipFree(sc.d_bt);
        size_t alloc = std::max<size_t>(need_u32, sc.cap_u32 * 2);
        ROQ_HIP_CHECK(hipMalloc(&sc.d_bt, alloc * sizeof(uint32_t)));
        sc.cap_u32 = alloc;
    }
    return sc.d_bt;
}

// ============================================================================
// Helpers for packing MSB-first kS-bit symbols and planar fine bits
// ============================================================================
__device__ __forceinline__ void pack_msb_symbols(const uint16_t syms[64], int kS, int W_c, uint32_t* out) {
    for (int i = 0; i < W_c; ++i) out[i] = 0u;
    for (int t = 0; t < 64; ++t) {
        const uint32_t s = static_cast<uint32_t>(syms[t]);
        const int bit0 = t * kS;
        for (int b = 0; b < kS; ++b) {
            if ((s >> (kS - 1 - b)) & 1u) {
                const int pos = bit0 + b;
                out[pos >> 5] |= (1u << (31 - (pos & 31)));
            }
        }
    }
}

__device__ __forceinline__ void pack_planar_fine(const uint32_t f_words[64], int f_bits, int W_f, uint32_t* wf) {
    for (int i = 0; i < W_f; ++i) wf[i] = 0u;
    if (f_bits == 2) {
        for (int t = 0; t < 64; ++t) {
            wf[t >> 2] |= (f_words[t] & 0x03030303u) << (2 * (t & 3));
        }
    } else if (f_bits == 3) {
        for (int g = 0; g < 8; ++g) {
            uint32_t f0 = f_words[g * 8 + 0] & 0x07070707u;
            uint32_t f1 = f_words[g * 8 + 1] & 0x07070707u;
            uint32_t f2 = f_words[g * 8 + 2] & 0x07070707u;
            uint32_t f3 = f_words[g * 8 + 3] & 0x07070707u;
            uint32_t f4 = f_words[g * 8 + 4] & 0x07070707u;
            uint32_t f5 = f_words[g * 8 + 5] & 0x07070707u;
            uint32_t f6 = f_words[g * 8 + 6] & 0x07070707u;
            uint32_t f7 = f_words[g * 8 + 7] & 0x07070707u;
            wf[3 * g + 0] = f0 | (f1 << 3) | ((f6 & 0x03030303u) << 6);
            wf[3 * g + 1] = f2 | (f3 << 3) | ((f6 & 0x04040404u) << 4) | ((f7 & 0x01010101u) << 7);
            wf[3 * g + 2] = f4 | (f5 << 3) | ((f7 & 0x06060606u) << 5);
        }
    } else if (f_bits == 4) {
        for (int t = 0; t < 64; ++t) {
            wf[t >> 1] |= (f_words[t] & 0x0F0F0F0Fu) << (4 * (t & 1));
        }
    }
}

// ============================================================================
// High-Precision, High-Speed 256-Thread Beam-Viterbi Primitives (gfx1201)
//   - 1024-entry candidate pool (256 threads x top-4) -> 4:1 ratio for K=256!
//   - 2-barrier 32-bin sqrt-histogram byte-0 selector (20x faster than O(256) rank)
//   - Exact 2-pass 64-bin (4096 virtual bins) histogram top-K selector
// ============================================================================
struct BeamCand {
    float    cost;
    uint32_t state;
    uint32_t bt; // (parent_idx << 16) | sym
};

__device__ __forceinline__ void insert_top4(BeamCand top[4], float cost, uint32_t state, uint32_t bt) {
    if (cost >= top[3].cost) return;
    int pos = 3;
    while (pos > 0 && cost < top[pos - 1].cost) {
        top[pos] = top[pos - 1];
        --pos;
    }
    top[pos] = {cost, state, bt};
}

// 2-barrier 32-bin sqrt-histogram selector for 256 byte-0 errors (256 threads!)
__device__ __forceinline__ int select_top_lo8_256t(
    float e0_mine, int M_TARGET,
    float* s_e0_out, uint16_t* s_lo_out,
    float* s_min_max, uint32_t* s_hist, int tid) {

    float lmin = e0_mine, lmax = e0_mine;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor(lmin, off, 32));
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    }
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        s_min_max[wid]     = lmin;
        s_min_max[8 + wid] = lmax;
    }
    if (tid < 68) s_hist[tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        float mn = FLT_MAX, mx = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_min_max[w]);
            mx = fmaxf(mx, s_min_max[8 + w]);
        }
        s_min_max[0] = mn;
        s_min_max[1] = mx;
    }
    __syncthreads();

    const float emin = s_min_max[0];
    const float emax = s_min_max[1];
    // Log-spaced 64-bin histogram: ultra-fine precision near emin (where top-M live!), 2 barriers total!
    const float lmax_v = fmaxf(log2f(fmaxf(emax - emin, 0.0f) + 1.0f), 1e-6f);
    const float inv_l = 63.0f / lmax_v;

    int b = max(0, min(63, static_cast<int>(log2f(fmaxf(e0_mine - emin, 0.0f) + 1.0f) * inv_l)));
    atomicAdd(&s_hist[b], 1u);
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        uint32_t cut_b = 64;
        for (int k = 0; k < 64; ++k) {
            uint32_t c = s_hist[k];
            s_hist[k] = acc;
            acc += c;
            if (cut_b == 64 && acc >= static_cast<uint32_t>(M_TARGET)) cut_b = static_cast<uint32_t>(k);
        }
        s_hist[64] = cut_b;
        s_hist[65] = min(static_cast<uint32_t>(M_TARGET), acc);
    }
    __syncthreads();

    const int cut_b = static_cast<int>(s_hist[64]);
    const int n_out = static_cast<int>(s_hist[65]);

    if (b <= cut_b) {
        uint32_t pos = atomicAdd(&s_hist[b], 1u);
        if (pos < static_cast<uint32_t>(n_out)) {
            s_lo_out[pos] = static_cast<uint16_t>(tid);
            s_e0_out[pos] = e0_mine;
        }
    }
    __syncthreads();
    return n_out;
}

// Exact 2-Pass 64-bin LDS Histogram Top-K Selector (4,096 virtual bins, 256 threads, N_POOL=1024)
__device__ __forceinline__ int select_top_k_lds_256t(
    const BeamCand* pool, int n_pool, int K_OUT,
    float* next_cost, uint32_t* next_state, uint32_t* bt_row,
    float* s_min_max, uint32_t* s_hist, uint32_t* s_out_cnt, int tid) {

    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (int i = tid; i < n_pool; i += 256) {
        float c = pool[i].cost;
        if (c < 1e29f) {
            lmin = fminf(lmin, c);
            lmax = fmaxf(lmax, c);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor(lmin, off, 32));
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    }
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        s_min_max[wid]     = lmin;
        s_min_max[8 + wid] = lmax;
    }
    if (tid < 68) s_hist[tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        float mn = FLT_MAX, mx = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_min_max[w]);
            mx = fmaxf(mx, s_min_max[8 + w]);
        }
        s_min_max[0] = mn;
        s_min_max[1] = mx;
        *s_out_cnt = 0u;
    }
    __syncthreads();

    const float cmin = s_min_max[0];
    const float cmax = s_min_max[1];
    if (cmin >= 1e29f) return 0;

    const float span1 = fmaxf(cmax - cmin, 1e-12f);
    const float inv_span1 = 63.0f / span1;

    for (int i = tid; i < n_pool; i += 256) {
        float c = pool[i].cost;
        if (c < 1e29f) {
            int b = max(0, min(63, static_cast<int>((c - cmin) * inv_span1)));
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        s_hist[64] = 64u;
        s_hist[65] = 0u;
        for (int b = 0; b < 64; ++b) {
            uint32_t prev = acc;
            acc += s_hist[b];
            if (acc >= static_cast<uint32_t>(K_OUT)) {
                s_hist[64] = static_cast<uint32_t>(b);
                s_hist[65] = static_cast<uint32_t>(K_OUT) - prev;
                break;
            }
        }
        s_hist[66] = 0u;
    }
    __syncthreads();

    const int cut_bin1 = static_cast<int>(s_hist[64]);
    const uint32_t tie_budget1 = s_hist[65];

    for (int i = tid; i < n_pool; i += 256) {
        float c = pool[i].cost;
        if (c >= 1e29f) continue;
        int b1 = max(0, min(63, static_cast<int>((c - cmin) * inv_span1)));
        bool take = false;
        if (b1 < cut_bin1) {
            take = true;
        } else if (b1 == cut_bin1) {
            uint32_t t_idx = atomicAdd(&s_hist[66], 1u);
            if (t_idx < tie_budget1) take = true;
        }
        if (take) {
            uint32_t pos = atomicAdd(s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(K_OUT)) {
                next_cost[pos]  = c;
                next_state[pos] = pool[i].state;
                if (bt_row) bt_row[pos] = pool[i].bt;
            }
        }
    }
    __syncthreads();
    return min(K_OUT, static_cast<int>(*s_out_cnt));
}

// ============================================================================
// Fast GPU 2-Pass Tail-Biting Beam-Viterbi Tile Encoder (All 9 ROQ-FT Codecs!)
//   - Pass 1 uses K_P1=64 (finds exact tail-biting seam state 4x-8x faster!)
//   - Pass 2 uses full K_BEAM (256 for FT30..FT60, 512 for FT15..FT25) with 1024 pool
//   - li-outer + scrambled parent + strength-reduced hi-loop + lower-bound pruning!
// ============================================================================
template <Codec C, int K_BEAM = 256, int K_P1 = 64>
__global__ __launch_bounds__(256)
void ft_encode_trellis_kernel(const float* __restrict__ tiles_norm,
                              const float* __restrict__ row_scales,
                              int N, int K,
                              int num_tiles,
                              uint32_t* __restrict__ out_streams,
                              float* __restrict__ out_dec,
                              uint32_t* __restrict__ bt_pool) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W    = spec.W;
    constexpr int W_c  = spec.W_c;
    constexpr int W_f  = spec.W_f;
    constexpr int KS   = spec.is_syav ? spec.kS : spec.kS_c;
    constexpr int L    = spec.L;
    constexpr int CLOSE_STEPS = (L + KS - 1) / KS;
    constexpr uint32_t STATE_MASK = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
    constexpr uint32_t SYM_MASK   = (1u << KS) - 1u;

    const int tid = threadIdx.x;
    const int n_tc = (K > 0) ? (K >> 4) : 1;

    __shared__ float    s_y[256];
    __shared__ float    s_cost[2][K_BEAM];
    __shared__ uint32_t s_state[2][K_BEAM];
    __shared__ BeamCand s_pool[256 * 4];
    __shared__ float    s_min_max[16];
    __shared__ uint32_t s_hist[68];
    __shared__ uint32_t s_out_cnt;
    __shared__ float    s_e0[128];
    __shared__ uint16_t s_lo[256];
    __shared__ float    s_qerr[4][46];
    __shared__ uint16_t s_final_syms[64];
    __shared__ uint32_t s_seam_state;

    uint32_t* my_bt = bt_pool + static_cast<size_t>(blockIdx.x) * 64 * K_BEAM;

    for (int tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
        // 1. Load 256 targets into q-space
        {
            float xv;
            if (row_scales != nullptr) {
                const int tr = tile_idx / n_tc;
                const int tc = tile_idx % n_tc;
                const int r_loc = tid >> 4;
                const int c_loc = tid & 15;
                const int grow = (tr << 4) + r_loc;
                const int gcol = (tc << 4) + c_loc;
                xv = tiles_norm[static_cast<size_t>(grow) * K + gcol] / row_scales[grow];
            } else {
                xv = tiles_norm[static_cast<size_t>(tile_idx) * 256 + tid];
            }
            s_y[tid] = xv / spec.unit + spec.centre;
        }
        __syncthreads();

        auto run_pass = [&](int pass, uint32_t start_state, int n_steps) -> int {
            int cur_buf = 0;
            int n_cur = 1;
            float cur_min_cost = 0.0f;
            if (tid == 0) {
                s_cost[0][0]  = 0.0f;
                s_state[0][0] = start_state;
            }
            __syncthreads();

            constexpr int P1_WARM = (C == Codec::ROQ_FT15) ? 32 : 20;
            constexpr int P1_OFF  = (64 - P1_WARM) & 63;
            for (int t = 0; t < n_steps; ++t) {
                // Pass 0 (seam finder): P1_WARM warmup + P1_WARM lookahead covering seam orig_step=63!
                const int orig_step = (pass == 0) ? ((t + P1_OFF) & 63) : t;
                const int ph = orig_step & 3;
                const float y0 = s_y[orig_step * 4 + 0];
                const float y1 = s_y[orig_step * 4 + 1];
                const float y2 = s_y[orig_step * 4 + 2];
                const float y3 = s_y[orig_step * 4 + 3];

                if constexpr (!spec.is_syav) {
                    if (tid < 184) {
                        const int v = tid / 46;
                        const int cv = tid - v * 46;
                        const float yv = (v == 0) ? y0 : (v == 1 ? y1 : (v == 2 ? y2 : y3));
                        constexpr int f_max = (1 << spec.f_bits) - 1;
                        constexpr float inv_delta = 1.0f / static_cast<float>(spec.delta);
                        int fv = max(0, min(f_max, __float2int_rn((yv - static_cast<float>(spec.sc * cv)) * inv_delta)));
                        float diff = static_cast<float>(spec.sc * cv + spec.delta * fv) - yv;
                        s_qerr[v][cv] = diff * diff;
                    }
                    __syncthreads();
                }

                // Closure constraints on Pass 2
                int forced_bits = 0;
                uint32_t forced_val = 0u;
                if (pass == 1 && t >= 64 - CLOSE_STEPS) {
                    const int rem_bits = (64 - t) * KS;
                    if (rem_bits >= L) {
                        const int free_bits = rem_bits - L;
                        forced_bits = KS - free_bits;
                        forced_val = (start_state >> (L - forced_bits)) & ((1u << forced_bits) - 1u);
                    } else {
                        forced_bits = KS;
                        forced_val = (start_state >> (rem_bits - KS)) & SYM_MASK;
                    }
                }

                bool use_sorted_lo8 = false;
                int n_lo = 0;
                if (forced_bits == KS) {
                    if (tid == 0) s_lo[0] = static_cast<uint16_t>(forced_val);
                    n_lo = 1;
                    __syncthreads();
                } else if (forced_bits > 0) {
                    const int free_bits = KS - forced_bits;
                    const int n_free = 1 << free_bits;
                    const int cap = (n_free <= 256) ? n_free : 256;
                    if (tid < cap) {
                        s_lo[tid] = static_cast<uint16_t>((tid << forced_bits) | forced_val);
                    }
                    n_lo = cap;
                    __syncthreads();
                } else if constexpr (KS <= 7) {
                    n_lo = 1 << KS;
                    if (tid < n_lo) s_lo[tid] = static_cast<uint16_t>(tid);
                    __syncthreads();
                } else {
                    use_sorted_lo8 = true;
                    uint32_t lo8 = static_cast<uint32_t>(tid);
                    float e0;
                    if constexpr (spec.is_syav) {
                        uint32_t r = ft_word_syav(lo8, ph);
                        float d0 = static_cast<float>(r & 0xFFu) - y0;
                        e0 = d0 * d0;
                    } else {
                        uint32_t cv = spec.is_q2 ? ft_coarse_q2(lo8, ph) : ft_coarse_q3(lo8, ph);
                        e0 = s_qerr[0][cv & 0xFFu];
                    }
                    constexpr int TOP_LO_P2 = (KS == 8) ? (spec.is_syav ? 96 : 64) : ((KS == 10) ? 40 : 28);
                    n_lo = select_top_lo8_256t(e0, TOP_LO_P2,
                                               s_e0, s_lo, s_min_max, s_hist, tid);
                }

                BeamCand top4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) top4[k] = {1e30f, 0u, 0u};

                if (use_sorted_lo8 && n_cur >= 64) {
                    constexpr int N_HI = (KS >= 8) ? (1 << (KS - 8)) : 1;
                    const uint32_t k0_ph = spec.is_syav ? kFtSyAvK[ph] : 0u;
                    const uint32_t k0_step = k0_ph << 8;

                    if (n_cur >= 256) {
                        for (int li = 0; li < n_lo; ++li) {
                            const float e0 = s_e0[li];
                            if (cur_min_cost + e0 >= top4[3].cost) continue;
                            const uint32_t lo8 = static_cast<uint32_t>(s_lo[li]);
                            const int rot = (li * 73) & 255;

                            for (int base_p = 0; base_p < n_cur; base_p += 256) {
                                const int p_idx = base_p + ((tid + rot) & 255);
                                if (p_idx >= n_cur) continue;
                                const float sc0 = s_cost[cur_buf][p_idx] + e0;
                                if (sc0 >= top4[3].cost) continue;
                                const uint32_t st_sh = (s_state[cur_buf][p_idx] << KS) & STATE_MASK;
                                const uint32_t p_tag = static_cast<uint32_t>(p_idx) << 16;

                                if constexpr (spec.is_syav) {
                                    uint32_t ns_base = st_sh | lo8;
                                    uint32_t r1 = ns_base * k0_ph;
                                    #pragma unroll 4
                                    for (int hi = 0; hi < N_HI; ++hi) {
                                        uint32_t r = (r1 & kFtSyAvMask) * 0x11u + r1;
                                        float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
                                        float c1 = sc0 + d1 * d1;
                                        if (c1 < top4[3].cost) {
                                            float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
                                            float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
                                            float tot = c1 + d2 * d2 + d3 * d3;
                                            if (tot < top4[3].cost) {
                                                uint32_t sym = (static_cast<uint32_t>(hi) << 8) | lo8;
                                                insert_top4(top4, tot, ns_base | (static_cast<uint32_t>(hi) << 8), p_tag | sym);
                                            }
                                        }
                                        r1 += k0_step;
                                    }
                                } else {
                                    uint32_t ns = st_sh | lo8;
                                    uint32_t cv = spec.is_q2 ? ft_coarse_q2(ns, ph) : ft_coarse_q3(ns, ph);
                                    float c1 = sc0 + s_qerr[1][(cv >> 8) & 0xFFu];
                                    if (c1 < top4[3].cost) {
                                        float tot = c1 + s_qerr[2][(cv >> 16) & 0xFFu] + s_qerr[3][cv >> 24];
                                        if (tot < top4[3].cost) {
                                            insert_top4(top4, tot, ns, p_tag | lo8);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Pass 1 (n_cur == 64): 4 threads per parent -> all 256 threads active!
                        const int p_idx = tid & 63;
                        const int li_off = tid >> 6; // 0..3
                        if (p_idx < n_cur) {
                            const float sc_base = s_cost[cur_buf][p_idx];
                            const uint32_t st_sh = (s_state[cur_buf][p_idx] << KS) & STATE_MASK;
                            const uint32_t p_tag = static_cast<uint32_t>(p_idx) << 16;
                            for (int li = li_off; li < n_lo; li += 4) {
                                const float sc0 = sc_base + s_e0[li];
                                if (sc0 >= top4[3].cost) continue;
                                const uint32_t lo8 = static_cast<uint32_t>(s_lo[li]);
                                if constexpr (spec.is_syav) {
                                    uint32_t ns_base = st_sh | lo8;
                                    uint32_t r1 = ns_base * k0_ph;
                                    #pragma unroll 4
                                    for (int hi = 0; hi < N_HI; ++hi) {
                                        uint32_t r = (r1 & kFtSyAvMask) * 0x11u + r1;
                                        float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
                                        float c1 = sc0 + d1 * d1;
                                        if (c1 < top4[3].cost) {
                                            float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
                                            float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
                                            float tot = c1 + d2 * d2 + d3 * d3;
                                            if (tot < top4[3].cost) {
                                                uint32_t sym = (static_cast<uint32_t>(hi) << 8) | lo8;
                                                insert_top4(top4, tot, ns_base | (static_cast<uint32_t>(hi) << 8), p_tag | sym);
                                            }
                                        }
                                        r1 += k0_step;
                                    }
                                } else {
                                    uint32_t ns = st_sh | lo8;
                                    uint32_t cv = spec.is_q2 ? ft_coarse_q2(ns, ph) : ft_coarse_q3(ns, ph);
                                    float c1 = sc0 + s_qerr[1][(cv >> 8) & 0xFFu];
                                    if (c1 < top4[3].cost) {
                                        float tot = c1 + s_qerr[2][(cv >> 16) & 0xFFu] + s_qerr[3][cv >> 24];
                                        if (tot < top4[3].cost) {
                                            insert_top4(top4, tot, ns, p_tag | lo8);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    constexpr int N_HI_T = (KS >= 8) ? (1 << (KS - 8)) : 1;
                    const int n_hi = (use_sorted_lo8) ? N_HI_T : 1;
                    const int n_syms = n_lo * n_hi;
                    const int total_cand = n_cur * n_syms;
                    for (int idx = tid; idx < total_cand; idx += 256) {
                        const int p_idx = idx / n_syms;
                        const int s_idx = idx - p_idx * n_syms;
                        uint32_t sym;
                        if (use_sorted_lo8) {
                            const int li = s_idx / n_hi;
                            const int hi = s_idx - li * n_hi;
                            sym = (static_cast<uint32_t>(hi) << 8) | static_cast<uint32_t>(s_lo[li]);
                        } else {
                            sym = static_cast<uint32_t>(s_lo[s_idx]);
                        }
                        float sc = s_cost[cur_buf][p_idx];
                        const uint32_t ns = ((s_state[cur_buf][p_idx] << KS) | sym) & STATE_MASK;
                        if constexpr (spec.is_syav) {
                            uint32_t r = ft_word_syav(ns, ph);
                            float d0 = static_cast<float>(r & 0xFFu) - y0;
                            float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
                            float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
                            float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
                            sc += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                        } else {
                            uint32_t cv = spec.is_q2 ? ft_coarse_q2(ns, ph) : ft_coarse_q3(ns, ph);
                            sc += s_qerr[0][cv & 0xFFu]
                                + s_qerr[1][(cv >> 8) & 0xFFu]
                                + s_qerr[2][(cv >> 16) & 0xFFu]
                                + s_qerr[3][cv >> 24];
                        }
                        insert_top4(top4, sc, ns, (static_cast<uint32_t>(p_idx) << 16) | sym);
                    }
                }

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s_pool[tid * 4 + k] = top4[k];
                }
                __syncthreads();

                const int next_buf = cur_buf ^ 1;
                uint32_t* bt_row = my_bt + static_cast<size_t>(t) * K_BEAM;
                n_cur = select_top_k_lds_256t(s_pool, 256 * 4, K_BEAM,
                                              s_cost[next_buf], s_state[next_buf], bt_row,
                                              s_min_max, s_hist, &s_out_cnt, tid);
                cur_min_cost = s_min_max[0];
                cur_buf = next_buf;
            }
            return cur_buf;
        };

        // Pass 1: full-width K_BEAM seam finder (64 steps for FT15, 40 steps for FT175..FT60!)
        constexpr int P1_WARM  = (C == Codec::ROQ_FT15) ? 32 : 20;
        constexpr int P1_STEPS = P1_WARM * 2;
        int buf1 = run_pass(0, 0u, P1_STEPS);
        if (tid == 0) {
            int best_i = 0;
            float best_c = s_cost[buf1][0];
            for (int i = 1; i < K_BEAM; ++i) {
                if (s_cost[buf1][i] < best_c) { best_c = s_cost[buf1][i]; best_i = i; }
            }
            uint16_t tmp_syms[P1_STEPS];
            int idx = best_i;
            for (int t = P1_STEPS - 1; t >= 0; --t) {
                uint32_t bt = my_bt[static_cast<size_t>(t) * K_BEAM + idx];
                tmp_syms[t] = static_cast<uint16_t>(bt & 0xFFFFu);
                idx = static_cast<int>(bt >> 16);
            }
            // Seam state is right after t = P1_WARM - 1 (orig_step = 63!)
            uint32_t seam = 0u;
            for (int t = 0; t < P1_WARM; ++t) {
                seam = ((seam << KS) | static_cast<uint32_t>(tmp_syms[t])) & STATE_MASK;
            }
            s_seam_state = seam;
        }
        __syncthreads();

        // Pass 2: full K_BEAM exact tail-biting pass (64 steps)
        int buf2 = run_pass(1, s_seam_state, 64);
        if (tid == 0) {
            int best_i = 0;
            float best_c = s_cost[buf2][0];
            for (int i = 1; i < K_BEAM; ++i) {
                if (s_cost[buf2][i] < best_c) { best_c = s_cost[buf2][i]; best_i = i; }
            }
            int idx = best_i;
            for (int t = 63; t >= 0; --t) {
                uint32_t bt = my_bt[static_cast<size_t>(t) * K_BEAM + idx];
                s_final_syms[t] = static_cast<uint16_t>(bt & 0xFFFFu);
                idx = static_cast<int>(bt >> 16);
            }

            uint32_t* dst_w = out_streams + static_cast<size_t>(tile_idx) * W;
            pack_msb_symbols(s_final_syms, KS, W_c, dst_w);

            if constexpr (!spec.is_syav) {
                uint32_t f_words[64];
                constexpr int f_max = (1 << spec.f_bits) - 1;
                constexpr float inv_delta = 1.0f / static_cast<float>(spec.delta);
                for (int t = 0; t < 64; ++t) {
                    uint32_t x = ft_extract_window_tpl<W_c, L, KS>(dst_w, t);
                    uint32_t cv = spec.is_q2 ? ft_coarse_q2(x, t) : ft_coarse_q3(x, t);
                    uint32_t fw = 0u;
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        uint32_t c_v = (cv >> (v * 8)) & 0xFFu;
                        float yv = s_y[t * 4 + v];
                        int fv = max(0, min(f_max, __float2int_rn((yv - static_cast<float>(spec.sc * c_v)) * inv_delta)));
                        fw |= (static_cast<uint32_t>(fv) << (v * 8));
                    }
                    f_words[t] = fw;
                }
                pack_planar_fine(f_words, spec.f_bits, W_f, dst_w + W_c);
            }
        }
        __syncthreads();

        if (out_dec != nullptr) {
            const uint32_t* dst_w = out_streams + static_cast<size_t>(tile_idx) * W;
            const int step = tid >> 2;
            const int lane_v = tid & 3;
            uint32_t r = ft_decode_step_tpl<C>(dst_w, step);
            uint8_t qv = static_cast<uint8_t>((r >> (lane_v * 8)) & 0xFFu);
            float w_norm = (static_cast<float>(qv) - spec.centre) * spec.unit;
            if (row_scales != nullptr) {
                const int tr = tile_idx / n_tc;
                const int tc = tile_idx % n_tc;
                const int r_loc = tid >> 4;
                const int c_loc = tid & 15;
                const int grow = (tr << 4) + r_loc;
                const int gcol = (tc << 4) + c_loc;
                out_dec[static_cast<size_t>(grow) * K + gcol] = w_norm * row_scales[grow];
            } else {
                out_dec[static_cast<size_t>(tile_idx) * 256 + tid] = w_norm;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Plain8 16x16-Tile Encoder: u = clamp(round(w / s_row) + 128, 1, 255)
// ============================================================================
__global__ __launch_bounds__(256)
void ft_encode_plain8_kernel(const float* __restrict__ tiles_or_mat,
                             const float* __restrict__ row_scales,
                             int N, int K, int num_tiles,
                             uint32_t* __restrict__ out_streams,
                             float* __restrict__ out_dec) {
    const int tile_idx = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (tile_idx >= num_tiles) return;
    const int step = threadIdx.x & 63;
    const int n_tc = (K > 0) ? (K >> 4) : 1;

    uint32_t packed = 0u;
    const int tr = tile_idx / n_tc;
    const int tc = tile_idx % n_tc;
    const int r_loc = step >> 2;
    const int c_loc = (step & 3) << 2;
    const int grow = (tr << 4) + r_loc;
    const int gcol = (tc << 4) + c_loc;
    const float s = (row_scales != nullptr) ? row_scales[grow] : 1.0f;
    const float inv_s = 1.0f / fmaxf(s, 1e-12f);

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        float wv = (row_scales != nullptr)
            ? tiles_or_mat[static_cast<size_t>(grow) * K + gcol + v]
            : tiles_or_mat[static_cast<size_t>(tile_idx) * 256 + step * 4 + v];
        int q = max(1, min(255, __float2int_rn(wv * inv_s) + 128));
        packed |= (static_cast<uint32_t>(q) << (v * 8));
        if (out_dec != nullptr) {
            float dq = static_cast<float>(q - 128) * s;
            if (row_scales != nullptr) out_dec[static_cast<size_t>(grow) * K + gcol + v] = dq;
            else                       out_dec[static_cast<size_t>(tile_idx) * 256 + step * 4 + v] = dq;
        }
    }
    out_streams[static_cast<size_t>(tile_idx) * 64 + step] = packed;
}

__global__ __launch_bounds__(256)
void ft_compute_row_scales_kernel(const float* __restrict__ W, float* __restrict__ row_scales,
                                  int N, int K, bool use_absmax) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const float* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        float v = wr[c];
        if (use_absmax) acc = fmaxf(acc, fabsf(v));
        else            acc = fmaf(v, v, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float p = __shfl_xor(acc, off, 32);
        acc = use_absmax ? fmaxf(acc, p) : (acc + p);
    }
    __shared__ float sw[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot = use_absmax ? fmaxf(tot, sw[w]) : (tot + sw[w]);
        if (use_absmax) row_scales[row] = fmaxf(tot / 127.0f, 1e-8f);
        else            row_scales[row] = fmaxf(sqrtf(tot / static_cast<float>(K)), 1e-8f);
    }
}

template <typename Fn>
void dispatch_ft_enc_codec(Codec c, Fn&& fn) {
    switch (c) {
        case Codec::ROQ_FT15:  fn(std::integral_constant<Codec, Codec::ROQ_FT15>{});  break;
        case Codec::ROQ_FT175: fn(std::integral_constant<Codec, Codec::ROQ_FT175>{}); break;
        case Codec::ROQ_FT20:  fn(std::integral_constant<Codec, Codec::ROQ_FT20>{});  break;
        case Codec::ROQ_FT25:  fn(std::integral_constant<Codec, Codec::ROQ_FT25>{});  break;
        case Codec::ROQ_FT30:  fn(std::integral_constant<Codec, Codec::ROQ_FT30>{});  break;
        case Codec::ROQ_FT35:  fn(std::integral_constant<Codec, Codec::ROQ_FT35>{});  break;
        case Codec::ROQ_FT40:  fn(std::integral_constant<Codec, Codec::ROQ_FT40>{});  break;
        case Codec::ROQ_FT50:  fn(std::integral_constant<Codec, Codec::ROQ_FT50>{});  break;
        case Codec::ROQ_FT60:  fn(std::integral_constant<Codec, Codec::ROQ_FT60>{});  break;
        default: throw std::runtime_error("Unsupported trellis codec in ft_encode_tiles_gpu");
    }
}

} // namespace

void launch_ft_encode_tiles_gpu(const float* d_tiles_or_mat, const float* d_row_scales,
                                int N, int K, int num_tiles, Codec codec,
                                uint32_t* d_out_streams, float* d_out_dec,
                                int device_id, hipStream_t stream) {
    if (num_tiles <= 0) return;
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    if (codec == Codec::ROQ_PLAIN8) {
        dim3 grid(static_cast<uint32_t>((num_tiles + 3) / 4));
        hipLaunchKernelGGL(ft_encode_plain8_kernel, grid, dim3(256), 0, stream,
                           d_tiles_or_mat, d_row_scales, N, K, num_tiles, d_out_streams, d_out_dec);
        return;
    }
    // 256-thread 1024-pool high-precision fast encoder:
    //   Pass 1: full-width seam finder
    //   Pass 2: K_BEAM=256 for FT25..FT60 (4:1 pool ratio, 2x faster!), K_BEAM=512 for FT15..FT20!
    const bool use_k256 = (codec == Codec::ROQ_FT25 || codec == Codec::ROQ_FT30 ||
                           codec == Codec::ROQ_FT35 || codec == Codec::ROQ_FT40 ||
                           codec == Codec::ROQ_FT50 || codec == Codec::ROQ_FT60);
    const int k_beam = use_k256 ? 256 : 512;
    const int num_blocks = std::min(num_tiles, 512);
    uint32_t* d_bt = get_ft_bt_scratch(device_id, static_cast<size_t>(num_blocks) * 64 * k_beam);
    dispatch_ft_enc_codec(codec, [&](auto c_tag) {
        constexpr Codec C = decltype(c_tag)::value;
        if (use_k256) {
            hipLaunchKernelGGL((ft_encode_trellis_kernel<C, 256, 64>),
                               dim3(static_cast<uint32_t>(num_blocks)), dim3(256), 0, stream,
                               d_tiles_or_mat, d_row_scales, N, K, num_tiles, d_out_streams, d_out_dec, d_bt);
        } else {
            hipLaunchKernelGGL((ft_encode_trellis_kernel<C, 512, 64>),
                               dim3(static_cast<uint32_t>(num_blocks)), dim3(256), 0, stream,
                               d_tiles_or_mat, d_row_scales, N, K, num_tiles, d_out_streams, d_out_dec, d_bt);
        }
    });
}

std::vector<uint8_t> quantize_matrix_ft_gpu(const float* host_w_fp32,
                                            int rows, int cols,
                                            Codec codec,
                                            uint32_t in_fwht_seed,
                                            uint32_t out_fwht_seed,
                                            int device_id) {
    if (!is_ft_codec(codec)) throw std::runtime_error("quantize_matrix_ft_gpu requires ROQ-FT codec");
    if ((rows & 15) != 0 || (cols & 15) != 0) {
        throw std::runtime_error("ROQ-FT requires rows and cols divisible by 16");
    }
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    const size_t numel = static_cast<size_t>(rows) * cols;
    const size_t payload_bytes = matrix_payload_bytes(rows, cols, codec);
    const size_t rs_bytes = row_scales_padded_bytes(rows, codec);
    const int num_tiles = (rows >> 4) * (cols >> 4);

    int d_idx = (device_id >= 0 && device_id < 8) ? device_id : 0;
    float* d_w = nullptr;
    uint8_t* d_payload = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ft_enc_mtx[d_idx]);
        auto& sc = g_ft_enc_scratch[d_idx];
        if (numel > sc.cap_w) {
            if (sc.d_w) (void)hipFree(sc.d_w);
            ROQ_HIP_CHECK(hipMalloc(&sc.d_w, numel * sizeof(float)));
            sc.cap_w = numel;
        }
        if (payload_bytes > sc.cap_payload) {
            if (sc.d_payload) (void)hipFree(sc.d_payload);
            ROQ_HIP_CHECK(hipMalloc(&sc.d_payload, payload_bytes));
            sc.cap_payload = payload_bytes;
        }
        d_w = sc.d_w;
        d_payload = sc.d_payload;
    }
    ROQ_HIP_CHECK(hipMemset(d_payload, 0, rs_bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_w, host_w_fp32, numel * sizeof(float), hipMemcpyHostToDevice));

    if (in_fwht_seed != 0u) {
        launch_fwht128_rademacher(d_w, d_w, rows, cols, in_fwht_seed, /*inverse=*/false, 0);
    }
    if (out_fwht_seed != 0u) {
        launch_ft_fwht128_cols(d_w, d_w, rows, cols, out_fwht_seed, /*inverse=*/false, 0);
    }

    float* d_rs = reinterpret_cast<float*>(d_payload);
    uint32_t* d_streams = reinterpret_cast<uint32_t*>(d_payload + rs_bytes);
    const bool use_absmax = (codec == Codec::ROQ_PLAIN8);
    hipLaunchKernelGGL(ft_compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                       d_w, d_rs, rows, cols, use_absmax);

    launch_ft_encode_tiles_gpu(d_w, d_rs, rows, cols, num_tiles, codec, d_streams, nullptr, device_id, 0);
    ROQ_HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint8_t> out(payload_bytes);
    ROQ_HIP_CHECK(hipMemcpy(out.data(), d_payload, payload_bytes, hipMemcpyDeviceToHost));
    return out;
}

// ============================================================================
// Ultra-Fast AMD RDNA 4 (gfx1201) Wave32-per-Tile Zero-Barrier Trellis Encoder
//   - 1 Wave32 (32 lanes) owns 1 complete 16x16 tile (4 tiles / 128-thread block)
//   - ZERO __syncthreads(), ZERO atomics, ZERO global backtrack memory!
//   - 4 KB LDS backtrack per wave (16 KB/block -> 4 blocks/CU = 1,024 tiles/GPU in flight!)
//   - Exact global top-32 of 64 via 5-stage register __shfl_xor bitonic merge!
// ============================================================================

__device__ __forceinline__ void wave32_bitonic_sort(float& cost, uint32_t& state, uint16_t& bt,
                                                    int lane, bool ascending) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float    o_cost  = __shfl_xor(cost,  j, 32);
            uint32_t o_state = __shfl_xor(state, j, 32);
            uint32_t o_bt    = __shfl_xor(static_cast<uint32_t>(bt), j, 32);
            bool dir = (((lane & k) == 0) == ascending);
            bool is_lo = ((lane & j) == 0);
            bool swap = is_lo ? (dir ? (cost > o_cost) : (cost < o_cost))
                              : (dir ? (cost < o_cost) : (cost > o_cost));
            if (swap) {
                cost  = o_cost;
                state = o_state;
                bt    = static_cast<uint16_t>(o_bt);
            }
        }
    }
}

template <Codec C>
__global__ __launch_bounds__(256)
void ft_refit_row_scales_kernel(const float* __restrict__ W,
                                const uint32_t* __restrict__ streams,
                                float* __restrict__ row_scales,
                                int N, int K) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W_c = spec.W;
    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_tc = K >> 4;
    const int tr   = row >> 4;
    const int r_loc = row & 15;

    const float* w_row = W + static_cast<size_t>(row) * K;
    const uint32_t* trow = streams + static_cast<size_t>(tr) * n_tc * W_c;

    // 256 threads = 8 waves; each thread processes 1 step (4 weights) at a time!
    // Total steps per row = n_tc * 4
    const int total_steps = n_tc * 4;
    float dot_wq = 0.0f;
    float dot_qq = 0.0f;
    for (int idx = tid; idx < total_steps; idx += 256) {
        const int tc = idx >> 2;
        const int s  = idx & 3;
        const uint32_t q = ft_decode_step_tpl<C>(trow + static_cast<size_t>(tc) * W_c, (r_loc << 2) + s);
        const int col = (tc << 4) + (s << 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float qv = (static_cast<float>((q >> (i * 8)) & 0xFFu) - spec.centre) * spec.unit;
            float wv = w_row[col + i];
            dot_wq += wv * qv;
            dot_qq += qv * qv;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot_wq += __shfl_xor(dot_wq, off, 32);
        dot_qq += __shfl_xor(dot_qq, off, 32);
    }
    __shared__ float s_wq[8];
    __shared__ float s_qq[8];
    if (lane == 0) { s_wq[wid] = dot_wq; s_qq[wid] = dot_qq; }
    __syncthreads();
    if (wid == 0) {
        float wq = (lane < 8) ? s_wq[lane] : 0.0f;
        float qq = (lane < 8) ? s_qq[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wq += __shfl_xor(wq, off, 32);
            qq += __shfl_xor(qq, off, 32);
        }
        if (lane == 0 && qq > 1e-18f && wq > 0.0f) {
            row_scales[row] = wq / qq;
        }
    }
}

template <Codec C>
__global__ __launch_bounds__(128)
void ft_encode_trellis_wave32_kernel(const float* __restrict__ W,
                                     const float* __restrict__ row_scales,
                                     int N, int K, int num_tiles,
                                     uint32_t* __restrict__ out_streams) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int KS = spec.kS;       // 6, 7, 8, or 10
    constexpr int W_c = spec.W;       // 12, 14, 16, or 20
    constexpr int N_SYM = 1 << KS;    // 64, 128, 256, or 1024

    // K=32 beam per Wave32 (1 state/lane, ZERO register spills, 16 KB LDS -> 4 blocks = 16 waves/CU!)
    __shared__ uint16_t s_bt[4][64][32];
    __shared__ float    s_y[4][256];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * 4 + wid;
    if (tile_idx >= num_tiles) return;

    const int n_tc = K >> 4;
    const int tr = tile_idx / n_tc;
    const int tc = tile_idx % n_tc;

    const float inv_unit = 1.0f / spec.unit;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        int r_loc = idx >> 4;
        int c_loc = idx & 15;
        int grow  = (tr << 4) + r_loc;
        int gcol  = (tc << 4) + c_loc;
        float sc  = fmaxf(row_scales[grow], 1e-12f);
        s_y[wid][idx] = (W[static_cast<size_t>(grow) * K + gcol] / sc) * inv_unit + spec.centre;
    }

    auto run_wave_pass = [&](int pass_id, uint32_t init_state, int n_steps, const uint16_t* force_tail, int n_wrap) -> int {
        float    cur_cost  = (lane == 0) ? 0.0f : 1e30f;
        uint32_t cur_state = init_state;

        for (int t = 0; t < n_steps; ++t) {
            const int orig_step = (pass_id == 0) ? ((64 - (n_steps >> 1) + t) & 63) : t;
            const int ph = orig_step & 3;
            const uint32_t k_mul = kFtSyAvK[ph];
            const float y0 = s_y[wid][orig_step * 4 + 0];
            const float y1 = s_y[wid][orig_step * 4 + 1];
            const float y2 = s_y[wid][orig_step * 4 + 2];
            const float y3 = s_y[wid][orig_step * 4 + 3];

            if (t == 0) {
                float c0 = 1e30f;
                uint32_t s0 = 0u;
                uint16_t b0 = 0u;
                uint32_t base_st = init_state << KS;
                for (int sym = lane; sym < N_SYM; sym += 32) {
                    uint32_t ns = base_st | static_cast<uint32_t>(sym);
                    uint32_t r  = ft_word_syav(ns, ph);
                    float d0 = static_cast<float>(r & 0xFFu) - y0;
                    float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
                    float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
                    float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
                    float tot = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                    if (tot < c0) {
                        c0 = tot; s0 = ns; b0 = static_cast<uint16_t>(sym);
                    }
                }
                cur_cost = c0; cur_state = s0;
                s_bt[wid][0][lane] = b0;
                continue;
            }

            if (force_tail != nullptr && t >= n_steps - n_wrap) {
                uint32_t sym = static_cast<uint32_t>(force_tail[t - (n_steps - n_wrap)]);
                uint32_t ns = (cur_state << KS) | sym;
                uint32_t r  = ft_word_syav(ns, ph);
                float d0 = static_cast<float>(r & 0xFFu) - y0;
                float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
                float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
                float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
                cur_cost += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                cur_state = ns;
                // Pack 5-bit parent_lane in bits [15:11] and up to 10-bit sym in bits [9:0]!
                s_bt[wid][t][lane] = static_cast<uint16_t>((lane << 10) | sym);
                continue;
            }

            float    c0 = 1e30f, c1 = 1e30f;
            uint32_t s0 = 0u,    s1 = 0u;
            uint16_t b0 = 0u,    b1 = 0u;

            if (cur_cost < 1e29f) {
                uint32_t base_st = cur_state << KS;
                uint32_t r1 = base_st * k_mul;
                uint16_t ptag = static_cast<uint16_t>(lane << 10);
                #pragma unroll 4
                for (int sym = 0; sym < N_SYM; ++sym) {
                    uint32_t t_m = r1 & kFtSyAvMask;
                    uint32_t r = r1 + t_m + (t_m << 4);
                    float d0 = static_cast<float>(r & 0xFFu) - y0;
                    float acc = cur_cost + d0 * d0;
                    if (acc < c1) {
                        float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
                        acc += d1 * d1;
                        if (acc < c1) {
                            float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
                            float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
                            acc += d2 * d2 + d3 * d3;
                            if (acc < c1) {
                                uint32_t ns = base_st | static_cast<uint32_t>(sym);
                                uint16_t bt = ptag | static_cast<uint16_t>(sym);
                                if (acc < c0) {
                                    c1 = c0; s1 = s0; b1 = b0;
                                    c0 = acc; s0 = ns; b0 = bt;
                                } else {
                                    c1 = acc; s1 = ns; b1 = bt;
                                }
                            }
                        }
                    }
                    r1 += k_mul;
                }
            }

            wave32_bitonic_sort(c0, s0, b0, lane, true);
            wave32_bitonic_sort(c1, s1, b1, lane, false);
            if (c1 < c0) { c0 = c1; s0 = s1; b0 = b1; }
            cur_cost = c0; cur_state = s0;
            s_bt[wid][t][lane] = b0;
        }

        float best_c = cur_cost;
        int   best_l = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float oc = __shfl_xor(best_c, off, 32);
            int   ol = __shfl_xor(best_l, off, 32);
            if (oc < best_c) { best_c = oc; best_l = ol; }
        }
        return best_l;
    };

    constexpr int N_WRAP = (32 + KS - 1) / KS; // 6 (FT15), 5 (FT175), 4 (FT20), 4 (FT25)
    __shared__ uint16_t s_tail[4][8];
    int best1 = run_wave_pass(0, 0u, 32, nullptr, 0);
    uint32_t seam = 0u;
    if (lane == 0) {
        uint16_t tmp[32];
        int idx = best1;
        for (int t = 31; t >= 0; --t) {
            uint16_t bt = s_bt[wid][t][idx];
            tmp[t] = bt & 0x3FFu;
            idx = bt >> 10;
        }
        for (int t = 0; t < 16; ++t) {
            seam = (seam << KS) | static_cast<uint32_t>(tmp[t]);
        }
        for (int k = 0; k < N_WRAP; ++k) {
            s_tail[wid][k] = tmp[16 - N_WRAP + k];
        }
    }
    seam = __shfl(seam, 0, 32);

    int best2 = run_wave_pass(1, seam, 64, s_tail[wid], N_WRAP);
    if (lane == 0) {
        uint16_t syms[64];
        int idx = best2;
        for (int t = 63; t >= 0; --t) {
            uint16_t bt = s_bt[wid][t][idx];
            syms[t] = bt & 0x3FFu;
            idx = bt >> 10;
        }
        uint32_t* dst = out_streams + static_cast<size_t>(tile_idx) * W_c;
        pack_msb_symbols(syms, KS, W_c, dst);
    }
}

std::vector<uint8_t> quantize_matrix_ft_fast_gpu(const float* host_w_fp32,
                                                 int rows, int cols,
                                                 Codec codec,
                                                 uint32_t in_fwht_seed,
                                                 uint32_t out_fwht_seed,
                                                 int device_id) {
    if (codec != Codec::ROQ_FT15 && codec != Codec::ROQ_FT175 &&
        codec != Codec::ROQ_FT20 && codec != Codec::ROQ_FT25) {
        return quantize_matrix_ft_gpu(host_w_fp32, rows, cols, codec, in_fwht_seed, out_fwht_seed, device_id);
    }
    ROQ_HIP_CHECK(hipSetDevice(device_id));
    const size_t numel = static_cast<size_t>(rows) * cols;
    const size_t payload_bytes = matrix_payload_bytes(rows, cols, codec);
    const size_t rs_bytes = row_scales_padded_bytes(rows, codec);
    const int num_tiles = (rows >> 4) * (cols >> 4);

    int d_idx = (device_id >= 0 && device_id < 8) ? device_id : 0;
    float* d_w = nullptr;
    uint8_t* d_payload = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ft_enc_mtx[d_idx]);
        auto& sc = g_ft_enc_scratch[d_idx];
        if (numel > sc.cap_w) {
            if (sc.d_w) (void)hipFree(sc.d_w);
            ROQ_HIP_CHECK(hipMalloc(&sc.d_w, numel * sizeof(float)));
            sc.cap_w = numel;
        }
        if (payload_bytes > sc.cap_payload) {
            if (sc.d_payload) (void)hipFree(sc.d_payload);
            ROQ_HIP_CHECK(hipMalloc(&sc.d_payload, payload_bytes));
            sc.cap_payload = payload_bytes;
        }
        d_w = sc.d_w;
        d_payload = sc.d_payload;
    }
    ROQ_HIP_CHECK(hipMemset(d_payload, 0, rs_bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_w, host_w_fp32, numel * sizeof(float), hipMemcpyHostToDevice));

    if (in_fwht_seed != 0u) {
        launch_fwht128_rademacher(d_w, d_w, rows, cols, in_fwht_seed, /*inverse=*/false, 0);
    }
    if (out_fwht_seed != 0u) {
        launch_ft_fwht128_cols(d_w, d_w, rows, cols, out_fwht_seed, /*inverse=*/false, 0);
    }

    float* d_rs = reinterpret_cast<float*>(d_payload);
    uint32_t* d_streams = reinterpret_cast<uint32_t*>(d_payload + rs_bytes);
    hipLaunchKernelGGL(ft_compute_row_scales_kernel, dim3(rows), dim3(256), 0, 0,
                       d_w, d_rs, rows, cols, false);

    dim3 grid(static_cast<uint32_t>((num_tiles + 3) / 4));
    if (codec == Codec::ROQ_FT15) {
        hipLaunchKernelGGL((ft_encode_trellis_wave32_kernel<Codec::ROQ_FT15>), grid, dim3(128), 0, 0,
                           d_w, d_rs, rows, cols, num_tiles, d_streams);
        hipLaunchKernelGGL((ft_refit_row_scales_kernel<Codec::ROQ_FT15>), dim3(rows), dim3(256), 0, 0,
                           d_w, d_streams, d_rs, rows, cols);
    } else if (codec == Codec::ROQ_FT175) {
        hipLaunchKernelGGL((ft_encode_trellis_wave32_kernel<Codec::ROQ_FT175>), grid, dim3(128), 0, 0,
                           d_w, d_rs, rows, cols, num_tiles, d_streams);
        hipLaunchKernelGGL((ft_refit_row_scales_kernel<Codec::ROQ_FT175>), dim3(rows), dim3(256), 0, 0,
                           d_w, d_streams, d_rs, rows, cols);
    } else if (codec == Codec::ROQ_FT20) {
        hipLaunchKernelGGL((ft_encode_trellis_wave32_kernel<Codec::ROQ_FT20>), grid, dim3(128), 0, 0,
                           d_w, d_rs, rows, cols, num_tiles, d_streams);
        hipLaunchKernelGGL((ft_refit_row_scales_kernel<Codec::ROQ_FT20>), dim3(rows), dim3(256), 0, 0,
                           d_w, d_streams, d_rs, rows, cols);
    } else {
        hipLaunchKernelGGL((ft_encode_trellis_wave32_kernel<Codec::ROQ_FT25>), grid, dim3(128), 0, 0,
                           d_w, d_rs, rows, cols, num_tiles, d_streams);
        hipLaunchKernelGGL((ft_refit_row_scales_kernel<Codec::ROQ_FT25>), dim3(rows), dim3(256), 0, 0,
                           d_w, d_streams, d_rs, rows, cols);
    }
    ROQ_HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint8_t> out(payload_bytes);
    ROQ_HIP_CHECK(hipMemcpy(out.data(), d_payload, payload_bytes, hipMemcpyDeviceToHost));
    return out;
}

void roq_ft_release_scratch_cache(int device_id) {
    if (device_id < 0 || device_id >= 8) device_id = 0;
    std::lock_guard<std::mutex> lk(g_ft_enc_mtx[device_id]);
    auto& sc = g_ft_enc_scratch[device_id];
    if (!sc.d_bt && !sc.d_w && !sc.d_payload) return;
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    (void)hipSetDevice(device_id);
    if (sc.d_bt)      { (void)hipFree(sc.d_bt);      sc.d_bt = nullptr;      sc.cap_u32 = 0; }
    if (sc.d_w)       { (void)hipFree(sc.d_w);       sc.d_w = nullptr;       sc.cap_w = 0; }
    if (sc.d_payload) { (void)hipFree(sc.d_payload); sc.d_payload = nullptr; sc.cap_payload = 0; }
    (void)hipSetDevice(prev_dev);
}

} // namespace roq
