// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace roq {

namespace {

// ============================================================================
// Exact FP64 Reverse Cholesky: H_inv = U^T U (U upper triangular)
//   Single-pass: L_rev = chol(J H J), U = J * inv(L_rev) * J
//   Mathematically identical to upper-Cholesky of H^-1 with ~1e-13 accuracy!
// ============================================================================
void compute_hinv_upper_chol_fp64(const double* H_in, int n, double damp_ratio,
                                  std::vector<double>& U_out, std::vector<uint8_t>& dead_out) {
    dead_out.assign(n, 0);
    std::vector<double> H(static_cast<size_t>(n) * n);
    double live_sum = 0.0;
    int live_cnt = 0;
    for (int i = 0; i < n; ++i) {
        double d = H_in[static_cast<size_t>(i) * n + i];
        if (!(d > 0.0) || d > 1e300) {
            dead_out[i] = 1;
        } else {
            live_sum += d;
            ++live_cnt;
        }
    }
    const double mean_live = (live_cnt > 0) ? (live_sum / live_cnt) : 1.0;
    const double damp_abs = damp_ratio * mean_live;

    // Build J * H_damped * J directly (reversed index: r = n - 1 - i)
    for (int i = 0; i < n; ++i) {
        const int ri = n - 1 - i;
        for (int j = 0; j <= i; ++j) {
            const int rj = n - 1 - j;
            double v = 0.0;
            if (!dead_out[i] && !dead_out[j]) {
                v = 0.5 * (H_in[static_cast<size_t>(i) * n + j] + H_in[static_cast<size_t>(j) * n + i]);
                if (i == j) v += damp_abs;
            } else if (i == j) {
                v = 1.0;
            }
            H[static_cast<size_t>(ri) * n + rj] = v;
            H[static_cast<size_t>(rj) * n + ri] = v;
        }
    }

    // Blocked lower Cholesky L_rev * L_rev^T = H_rev (in-place in lower triangle of H)
    auto try_chol = [&](std::vector<double>& A) -> bool {
        for (int j = 0; j < n; ++j) {
            double diag = A[static_cast<size_t>(j) * n + j];
            for (int k = 0; k < j; ++k) {
                double ljk = A[static_cast<size_t>(j) * n + k];
                diag -= ljk * ljk;
            }
            if (!(diag > 1e-18) || diag > 1e300) return false;
            double ljj = std::sqrt(diag);
            A[static_cast<size_t>(j) * n + j] = ljj;
            double inv_ljj = 1.0 / ljj;
            for (int i = j + 1; i < n; ++i) {
                double s = A[static_cast<size_t>(i) * n + j];
                const double* Ai = A.data() + static_cast<size_t>(i) * n;
                const double* Aj = A.data() + static_cast<size_t>(j) * n;
                for (int k = 0; k < j; ++k) s -= Ai[k] * Aj[k];
                A[static_cast<size_t>(i) * n + j] = s * inv_ljj;
            }
        }
        return true;
    };

    std::vector<double> L = H;
    double extra_damp = 0.0;
    while (!try_chol(L)) {
        extra_damp = (extra_damp == 0.0) ? std::max(damp_abs, 1e-4 * mean_live) : (extra_damp * 4.0);
        L = H;
        for (int i = 0; i < n; ++i) L[static_cast<size_t>(i) * n + i] += extra_damp;
        if (extra_damp > 1e4 * mean_live) {
            // Identity fallback (degenerate Hessian)
            U_out.assign(static_cast<size_t>(n) * n, 0.0);
            for (int i = 0; i < n; ++i) U_out[static_cast<size_t>(i) * n + i] = 1.0;
            return;
        }
    }

    // Invert lower-triangular L -> L_inv (lower triangular), then U[i, j] = L_inv[n-1-i, n-1-j] (upper!)
    std::vector<double> Linv(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        double inv_d = 1.0 / L[static_cast<size_t>(i) * n + i];
        Linv[static_cast<size_t>(i) * n + i] = inv_d;
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            const double* Li = L.data() + static_cast<size_t>(i) * n;
            for (int k = j; k < i; ++k) s -= Li[k] * Linv[static_cast<size_t>(k) * n + j];
            Linv[static_cast<size_t>(i) * n + j] = s * inv_d;
        }
    }

    U_out.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            U_out[static_cast<size_t>(i) * n + j] = Linv[static_cast<size_t>(n - 1 - i) * n + (n - 1 - j)];
        }
    }
}

// Invert a 16x16 upper triangular matrix U_bb -> U_bb_inv (16x16 upper triangular)
void invert_upper_16x16(const double* U, int ld, int b0, double inv16[16][16]) {
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) inv16[i][j] = 0.0;
    for (int i = 15; i >= 0; --i) {
        double d = U[static_cast<size_t>(b0 + i) * ld + (b0 + i)];
        double inv_d = (std::abs(d) > 1e-18) ? (1.0 / d) : 1.0;
        inv16[i][i] = inv_d;
        for (int j = i + 1; j < 16; ++j) {
            double s = 0.0;
            for (int k = i + 1; k <= j; ++k) {
                s -= U[static_cast<size_t>(b0 + i) * ld + (b0 + k)] * inv16[k][j];
            }
            inv16[i][j] = s * inv_d;
        }
    }
}

// Apply block-128 Rademacher + FWHT to symmetric [K, K] matrix: H_rot = R * H * R^T (on CPU in FP64)
void rotate_hessian_fwht128_fp64(const float* H_in, int K, uint32_t seed, std::vector<double>& H_rot) {
    H_rot.resize(static_cast<size_t>(K) * K);
    for (size_t i = 0; i < H_rot.size(); ++i) H_rot[i] = static_cast<double>(H_in[i]);
    if (seed == 0u || (K & 127) != 0) return;

    auto fwht128_d = [](double* v) {
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    double a = v[i + j], b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        constexpr double kInvSqrt128 = 0.08838834764831844298;
        for (int i = 0; i < 128; ++i) v[i] *= kInvSqrt128;
    };

    double signs[128];
    for (int i = 0; i < 128; ++i) signs[i] = static_cast<double>(rademacher_sign(seed, static_cast<uint32_t>(i)));

    // 1. Transform rows: H_tmp = H * R^T (each row gets signs then FWHT-128)
    for (int r = 0; r < K; ++r) {
        double* row = H_rot.data() + static_cast<size_t>(r) * K;
        for (int b = 0; b < K; b += 128) {
            for (int i = 0; i < 128; ++i) row[b + i] *= signs[i];
            fwht128_d(row + b);
        }
    }
    // 2. Transform columns: H_rot = R * H_tmp
    std::vector<double> col(128);
    for (int c = 0; c < K; ++c) {
        for (int b = 0; b < K; b += 128) {
            for (int i = 0; i < 128; ++i) col[i] = H_rot[static_cast<size_t>(b + i) * K + c] * signs[i];
            fwht128_d(col.data());
            for (int i = 0; i < 128; ++i) H_rot[static_cast<size_t>(b + i) * K + c] = col[i];
        }
    }
}

// GPU kernel: extract column block b [N, 16] normalized by row_scales into contiguous [N/16, 256] tiles
__global__ __launch_bounds__(256)
void ldlq_extract_colblock_kernel(const float* __restrict__ W,
                                  const float* __restrict__ row_scales,
                                  float* __restrict__ tiles_norm,
                                  int N, int K, int col0) {
    const int tr = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (tr << 4) + r_loc;
    if (row >= N) return;
    tiles_norm[static_cast<size_t>(tr) * 256 + tid] =
        W[static_cast<size_t>(row) * K + col0 + c_loc] / row_scales[row];
}

// GPU kernel: compute E_b[N, 16] = (W[:, col0..+15] - Q_b_dec * row_scales) and copy streams into tiled layout
__global__ __launch_bounds__(256)
void ldlq_finish_colblock_kernel(const float* __restrict__ W,
                                 const float* __restrict__ dec_norm,
                                 const float* __restrict__ row_scales,
                                 const uint32_t* __restrict__ blk_streams,
                                 uint32_t* __restrict__ mat_streams,
                                 float* __restrict__ E_b,
                                 int N, int K, int tc, int n_tc, int W_u32) {
    const int tr = blockIdx.x;
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (tr << 4) + r_loc;
    if (row < N) {
        const float qv = dec_norm[static_cast<size_t>(tr) * 256 + tid] * row_scales[row];
        const float wv = W[static_cast<size_t>(row) * K + (tc << 4) + c_loc];
        E_b[static_cast<size_t>(row) * 16 + c_loc] = wv - qv;
    }
    if (tid < W_u32) {
        mat_streams[(static_cast<size_t>(tr) * n_tc + tc) * W_u32 + tid] =
            blk_streams[static_cast<size_t>(tr) * W_u32 + tid];
    }
}

// GPU kernel: apply exact 1-sided LDLQ feedback W[:, col_start..K-1] -= E_b[N, 16] @ F_b[16, K_rem]
// High-throughput tiled matrix-multiply subtract on gfx1201!
__global__ __launch_bounds__(256)
void ldlq_update_rem_kernel(float* __restrict__ W,
                            const float* __restrict__ E_b,
                            const float* __restrict__ F_b,
                            int N, int K, int col_start) {
    const int K_rem = K - col_start;
    const int col_r = blockIdx.x * 32 + (threadIdx.x & 31);
    const int row0  = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (col_r >= K_rem) return;

    __shared__ float sF[16][32];
    if (threadIdx.x < 512) {
        // 256 threads x 2 loads -> load F_b[0..15][blockIdx.x*32 .. +31]
        const int r0 = threadIdx.x >> 5;       // 0..7
        const int c  = threadIdx.x & 31;
        const int gc = blockIdx.x * 32 + c;
        sF[r0][c]     = (gc < K_rem) ? F_b[static_cast<size_t>(r0) * K_rem + gc] : 0.0f;
        sF[r0 + 8][c] = (gc < K_rem) ? F_b[static_cast<size_t>(r0 + 8) * K_rem + gc] : 0.0f;
    }
    __syncthreads();

    if (row0 >= N) return;
    const float* er = E_b + static_cast<size_t>(row0) * 16;
    const int c_loc = threadIdx.x & 31;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        sum = fmaf(er[k], sF[k][c_loc], sum);
    }
    W[static_cast<size_t>(row0) * K + col_start + col_r] -= sum;
}

// GPU kernel: 2-sided block-128 output Fisher wavefront feedback for row-tile r -> r' > r!
// Given E_b[N, 16] (already left-multiplied by U_o_rr^{-T}!) and U_o_blk[N/128, 128, 128],
// updates W_cur[g*128 + r'*16 .., col_start..K-1] -= (U_o_r_r'^T @ E_r) @ U_i[tc*16..+15, col_start..K-1]!
// Even simpler & exact: pre-compute M_r'[g, 16, 16] = U_o[g, r, r']^T @ E_r[g] for r' = r+1..7,
// then apply to columns >= tc*16!
__global__ __launch_bounds__(256)
void ldlq_twosided_extract_wave_kernel(const float* __restrict__ W_cur,
                                       const float* __restrict__ row_scales,
                                       float* __restrict__ tiles_norm,
                                       int N, int K, int wave_s, int n_tc, int n_grp128) {
    // Each group g in [0..n_grp128-1] has up to 8 active tiles on wavefront s: r in [0..7], tc = s - r in [0..n_tc-1]
    const int r_min = max(0, wave_s - (n_tc - 1));
    const int r_max = min(7, wave_s);
    const int active_r = r_max - r_min + 1;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= n_grp128 * active_r) return;

    const int g = tile_idx / active_r;
    const int r = r_min + (tile_idx % active_r);
    const int tc = wave_s - r;

    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int grow = (g << 7) + (r << 4) + r_loc;
    const int gcol = (tc << 4) + c_loc;
    tiles_norm[static_cast<size_t>(tile_idx) * 256 + tid] =
        W_cur[static_cast<size_t>(grow) * K + gcol] / row_scales[grow];
}

// Compute E_norm[tile_idx, 16, 16] = U_o_rr^{-T} @ (W_cur - Q) @ U_i_cc^{-1} and store tile stream
__global__ __launch_bounds__(256)
void ldlq_twosided_finish_wave_kernel(const float* __restrict__ W_cur,
                                      const float* __restrict__ dec_norm,
                                      const float* __restrict__ row_scales,
                                      const float* __restrict__ U_o_binv, // [n_grp128, 8, 16, 16] (U_o_rr^{-1})
                                      const float* __restrict__ U_i_binv, // [n_tc, 16, 16] (U_i_cc^{-1})
                                      const uint32_t* __restrict__ wave_streams,
                                      uint32_t* __restrict__ mat_streams,
                                      float* __restrict__ E_wave,         // [n_grp128 * active_r, 16, 16]
                                      int N, int K, int wave_s, int n_tc, int n_grp128, int W_u32) {
    const int r_min = max(0, wave_s - (n_tc - 1));
    const int r_max = min(7, wave_s);
    const int active_r = r_max - r_min + 1;
    const int tile_idx = blockIdx.x;
    if (tile_idx >= n_grp128 * active_r) return;

    const int g  = tile_idx / active_r;
    const int r  = r_min + (tile_idx % active_r);
    const int tc = wave_s - r;
    const int tr = (g << 3) + r;
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;

    if (tid < W_u32) {
        mat_streams[(static_cast<size_t>(tr) * n_tc + tc) * W_u32 + tid] =
            wave_streams[static_cast<size_t>(tile_idx) * W_u32 + tid];
    }

    __shared__ float sD[16][16];   // D = W_cur - Q
    __shared__ float sTmp[16][16]; // Tmp = U_o_rr^{-T} @ D
    {
        const int grow = (tr << 4) + r_loc;
        const int gcol = (tc << 4) + c_loc;
        const float qv = dec_norm[static_cast<size_t>(tile_idx) * 256 + tid] * row_scales[grow];
        sD[r_loc][c_loc] = W_cur[static_cast<size_t>(grow) * K + gcol] - qv;
    }
    __syncthreads();

    // sTmp[r_loc][c_loc] = sum_k U_o_rr^{-1}[k, r_loc] * sD[k][c_loc]
    const float* uo_inv = U_o_binv + ((static_cast<size_t>(g) * 8 + r) * 256);
    float tsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        tsum = fmaf(uo_inv[k * 16 + r_loc], sD[k][c_loc], tsum);
    }
    sTmp[r_loc][c_loc] = tsum;
    __syncthreads();

    // E[r_loc][c_loc] = sum_k sTmp[r_loc][k] * U_i_cc^{-1}[k, c_loc]
    const float* ui_inv = U_i_binv + static_cast<size_t>(tc) * 256;
    float esum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        esum = fmaf(sTmp[r_loc][k], ui_inv[k * 16 + c_loc], esum);
    }
    E_wave[static_cast<size_t>(tile_idx) * 256 + tid] = esum;
}

// Apply 2-sided Kronecker feedback for every tile (r, tc) on wavefront s to all (r' >= r, c' >= tc), (r', c') != (r, tc)!
__global__ __launch_bounds__(256)
void ldlq_twosided_update_wave_kernel(float* __restrict__ W_cur,
                                      const float* __restrict__ E_wave,
                                      const float* __restrict__ U_o_all, // [n_grp128, 128, 128] upper triangular
                                      const float* __restrict__ U_i_all, // [K, K] upper triangular
                                      int N, int K, int wave_s, int n_tc, int n_grp128) {
    // Grid: x = col chunk (32 cols), y = group g (0..n_grp128-1), z = target row-tile r_dst (r_min..7)
    const int r_min = max(0, wave_s - (n_tc - 1));
    const int r_max = min(7, wave_s);
    const int active_r = r_max - r_min + 1;

    const int g = blockIdx.y;
    const int r_dst = r_min + blockIdx.z;
    if (g >= n_grp128 || r_dst > 7) return;

    const int col_g = blockIdx.x * 32 + (threadIdx.x & 31);
    const int rl_base = threadIdx.x >> 5; // 0..7 (each thread does 2 rows: rl_base and rl_base + 8!)
    if (col_g >= K) return;
    const int tc_dst = col_g >> 4;

    const float* Uo_g = U_o_all + static_cast<size_t>(g) * 128 * 128;

    float delta0 = 0.0f, delta1 = 0.0f;
    // Sum over all source tiles r_src on this wavefront with r_src <= r_dst and tc_src <= tc_dst, (r_src, tc_src) != (r_dst, tc_dst)
    for (int ri = 0; ri < active_r; ++ri) {
        const int r_src = r_min + ri;
        if (r_src > r_dst) break;
        const int tc_src = wave_s - r_src;
        if (tc_src > tc_dst) continue;
        if (r_src == r_dst && tc_src == tc_dst) continue;

        const float* E = E_wave + (static_cast<size_t>(g) * active_r + ri) * 256;
        // First compute v[k] = sum_m E[k, m] * U_i[tc_src*16 + m, col_g] for k = 0..15!
        float v[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] = 0.0f;
        const int c_src0 = tc_src << 4;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            float ui_v = U_i_all[static_cast<size_t>(c_src0 + m) * K + col_g];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                v[k] = fmaf(E[k * 16 + m], ui_v, v[k]);
            }
        }
        // Now multiply by U_o[r_src*16 + k, r_dst*16 + rl] (i.e. U_o^T[r_dst*16 + rl, r_src*16 + k])!
        const int row_s0 = r_src << 4;
        const int row_d0 = (r_dst << 4) + rl_base;
        const int row_d1 = row_d0 + 8;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            delta0 = fmaf(Uo_g[static_cast<size_t>(row_s0 + k) * 128 + row_d0], v[k], delta0);
            delta1 = fmaf(Uo_g[static_cast<size_t>(row_s0 + k) * 128 + row_d1], v[k], delta1);
        }
    }

    const int grow0 = (g << 7) + (r_dst << 4) + rl_base;
    const int grow1 = grow0 + 8;
    if (delta0 != 0.0f) W_cur[static_cast<size_t>(grow0) * K + col_g] -= delta0;
    if (delta1 != 0.0f) W_cur[static_cast<size_t>(grow1) * K + col_g] -= delta1;
}

// ============================================================================
// Closed-Form FP64 Hessian-Weighted Row-Scale Refit on Fixed Codes:
//   s_opt[r] = (q_r H_in w_r) / (q_r H_in q_r)
//   Strictly non-worsening weighted MSE, zero format change!
// ============================================================================
__global__ __launch_bounds__(256)
void refit_row_scales_from_qH_kernel(const float* __restrict__ W_rot,
                                     const float* __restrict__ Q_unit, // unscaled rotated codes: (q - centre) * unit
                                     const float* __restrict__ QH,     // Q_unit @ H_in_rot [N, K]
                                     float* __restrict__ row_scales,
                                     int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const float* wr  = W_rot + static_cast<size_t>(row) * K;
    const float* qr  = Q_unit + static_cast<size_t>(row) * K;
    const float* qhr = QH + static_cast<size_t>(row) * K;

    double num = 0.0, den = 0.0;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        double qhv = static_cast<double>(qhr[c]);
        num += qhv * static_cast<double>(wr[c]);
        den += qhv * static_cast<double>(qr[c]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        num += __shfl_xor(num, off, 32);
        den += __shfl_xor(den, off, 32);
    }
    __shared__ double s_num[8], s_den[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_num[wid] = num; s_den[wid] = den; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tn = 0.0, td = 0.0;
        for (int w = 0; w < 8; ++w) { tn += s_num[w]; td += s_den[w]; }
        if (td > 1e-24 && tn > 0.0) {
            double s_old = static_cast<double>(row_scales[row]);
            double s_new = tn / td;
            // Strictly non-worsening check: (s_new - s_old) * ((s_new + s_old)*td - 2*tn) <= 0
            double d_mse = (s_new - s_old) * ((s_new + s_old) * td - 2.0 * tn);
            if (std::isfinite(s_new) && s_new > 1e-8 && s_new < 1e4 && d_mse <= 0.0) {
                row_scales[row] = static_cast<float>(s_new);
            }
        }
    }
}

// Compute Q_unit[N, K] = (q - centre) * unit directly from tile streams (for row-scale refit!)
template <Codec C>
__global__ __launch_bounds__(256)
void ft_decode_unit_kernel(const uint32_t* __restrict__ streams, float* __restrict__ Q_unit, int N, int K) {
    constexpr FtCodecSpec spec = get_ft_spec(C);
    constexpr int W = spec.W;
    const int n_tr = N >> 4;
    const int n_tc = K >> 4;
    const int tile_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tile_idx >= n_tr * n_tc) return;
    const int lane   = threadIdx.x & 31;
    const int r_loc  = lane & 15;
    const int k_half = lane >> 4;
    const int step0  = (r_loc << 2) + (k_half << 1);
    const int tr = tile_idx / n_tc;
    const int tc = tile_idx % n_tc;
    const uint32_t* tile = streams + static_cast<size_t>(tile_idx) * W;
    uint32_t q0, q1;
    FtLanePlan plan = make_ft_lane_plan<C>(step0);
    ft_decode_pair_fast<C>(tile, plan, q0, q1);
    float* dst = Q_unit + static_cast<size_t>((tr << 4) + r_loc) * K + (tc << 4) + (k_half << 3);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i]     = (static_cast<float>((q0 >> (i * 8)) & 0xFFu) - spec.centre) * spec.unit;
        dst[i + 4] = (static_cast<float>((q1 >> (i * 8)) & 0xFFu) - spec.centre) * spec.unit;
    }
}

__global__ __launch_bounds__(256)
void compute_ft_row_scales_ldlq_kernel(const float* __restrict__ W, float* __restrict__ row_scales,
                                       int N, int K, bool use_absmax) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const float* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        float v = wr[c];
        acc = use_absmax ? fmaxf(acc, fabsf(v)) : fmaf(v, v, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float p = __shfl_xor(acc, off, 32);
        acc = use_absmax ? fmaxf(acc, p) : (acc + p);
    }
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot = use_absmax ? fmaxf(tot, sw[w]) : (tot + sw[w]);
        row_scales[row] = use_absmax ? fmaxf(tot / 127.0f, 1e-8f)
                                     : fmaxf(sqrtf(tot / static_cast<float>(K)), 1e-8f);
    }
}

// Zero dead input columns on GPU
__global__ __launch_bounds__(256)
void zero_dead_cols_kernel(float* __restrict__ W, const uint8_t* __restrict__ dead, int N, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c < K && r < N && dead[c]) W[static_cast<size_t>(r) * K + c] = 0.0f;
}

// Simple tiled FP32 GEMM C[N, K] = A[N, K] @ B[K, K] on GPU (for Q_unit @ H_in_rot during row-scale refit!)
__global__ __launch_bounds__(256)
void gemm_sq_fp32_kernel(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, int N, int K) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    float sum = 0.0f;
    for (int bk = 0; bk < K; bk += 16) {
        sA[ty][tx] = (row < N && bk + tx < K) ? A[static_cast<size_t>(row) * K + bk + tx] : 0.0f;
        sB[ty][tx] = (bk + ty < K && col < K) ? B[static_cast<size_t>(bk + ty) * K + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum = fmaf(sA[ty][k], sB[k][tx], sum);
        __syncthreads();
    }
    if (row < N && col < K) C[static_cast<size_t>(row) * K + col] = sum;
}

void launch_decode_unit_all(const uint32_t* d_streams, float* d_Q_unit, int N, int K, Codec c) {
    const int n_tiles = (N >> 4) * (K >> 4);
    dim3 g(static_cast<uint32_t>((n_tiles + 7) / 8));
    switch (c) {
        case Codec::ROQ_FT15:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT15>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT175:  hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT175>),  g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT20:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT20>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT25:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT25>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT30:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT30>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT35:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT35>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT40:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT40>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT50:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT50>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_FT60:   hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_FT60>),   g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        case Codec::ROQ_PLAIN8: hipLaunchKernelGGL((ft_decode_unit_kernel<Codec::ROQ_PLAIN8>), g, dim3(256), 0, 0, d_streams, d_Q_unit, N, K); break;
        default: break;
    }
}

} // namespace

// ============================================================================
// Precompute Reusable Input-Side Block-16 LDLQ Plan (shareable across q/k/v/gate or gate/up!)
// ============================================================================
FtLdlqInPlan build_ft_ldlq_in_plan(const float* host_H_in_raw, int K,
                                   uint32_t in_fwht_seed, double damp_ratio) {
    if ((K & 15) != 0) throw std::runtime_error("build_ft_ldlq_in_plan requires K divisible by 16");
    FtLdlqInPlan plan;
    plan.K = K;
    plan.n_tc = K >> 4;
    plan.in_fwht_seed = in_fwht_seed;

    std::vector<double> H_rot;
    rotate_hessian_fwht128_fp64(host_H_in_raw, K, in_fwht_seed, H_rot);

    // Store FP32 rotated Hessian for closed-form row-scale refit
    plan.H_in_rot_f32.resize(static_cast<size_t>(K) * K);
    for (size_t i = 0; i < H_rot.size(); ++i) plan.H_in_rot_f32[i] = static_cast<float>(H_rot[i]);

    std::vector<double> U_i;
    compute_hinv_upper_chol_fp64(H_rot.data(), K, damp_ratio, U_i, plan.dead_cols);

    plan.U_i_f32.resize(static_cast<size_t>(K) * K);
    for (size_t i = 0; i < U_i.size(); ++i) plan.U_i_f32[i] = static_cast<float>(U_i[i]);

    plan.U_i_binv_f32.resize(static_cast<size_t>(plan.n_tc) * 256);
    plan.F_blocks.resize(plan.n_tc);

    for (int tc = 0; tc < plan.n_tc; ++tc) {
        double inv16[16][16];
        invert_upper_16x16(U_i.data(), K, tc * 16, inv16);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                plan.U_i_binv_f32[static_cast<size_t>(tc) * 256 + r * 16 + c] = static_cast<float>(inv16[r][c]);

        const int col_start = (tc + 1) * 16;
        const int K_rem = K - col_start;
        if (K_rem > 0) {
            auto& F = plan.F_blocks[tc];
            F.resize(static_cast<size_t>(16) * K_rem);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < K_rem; ++c) {
                    double s = 0.0;
                    for (int k = r; k < 16; ++k) {
                        s += inv16[r][k] * U_i[static_cast<size_t>(tc * 16 + k) * K + col_start + c];
                    }
                    F[static_cast<size_t>(r) * K_rem + c] = static_cast<float>(s);
                }
            }
        }
    }
    return plan;
}

// ============================================================================
// Precompute Output-Side Block-128 Fisher LDLQ Plan (128x128 blocks in V-rotated basis!)
//   host_H_out_blk_raw: [N/128, 128, 128] FP32 unrotated diagonal 128x128 blocks of sum_t d_t d_t^T
// ============================================================================
FtLdlqOutPlan build_ft_ldlq_out_plan(const float* host_H_out_blk_raw, int N,
                                     uint32_t out_fwht_seed, double damp_out) {
    if ((N & 127) != 0) throw std::runtime_error("build_ft_ldlq_out_plan requires N divisible by 128");
    FtLdlqOutPlan plan;
    plan.N = N;
    plan.n_grp128 = N >> 7;
    plan.out_fwht_seed = out_fwht_seed;
    plan.U_o_all_f32.resize(static_cast<size_t>(plan.n_grp128) * 128 * 128);
    plan.U_o_binv_f32.resize(static_cast<size_t>(plan.n_grp128) * 8 * 256);

    for (int g = 0; g < plan.n_grp128; ++g) {
        const float* Hg = host_H_out_blk_raw + static_cast<size_t>(g) * 128 * 128;
        std::vector<double> H_rot;
        rotate_hessian_fwht128_fp64(Hg, 128, out_fwht_seed, H_rot);

        std::vector<double> U_o;
        std::vector<uint8_t> dead_o;
        compute_hinv_upper_chol_fp64(H_rot.data(), 128, damp_out, U_o, dead_o);

        float* uo_dst = plan.U_o_all_f32.data() + static_cast<size_t>(g) * 128 * 128;
        for (int i = 0; i < 128 * 128; ++i) uo_dst[i] = static_cast<float>(U_o[i]);

        for (int r = 0; r < 8; ++r) {
            double inv16[16][16];
            invert_upper_16x16(U_o.data(), 128, r * 16, inv16);
            float* inv_dst = plan.U_o_binv_f32.data() + (static_cast<size_t>(g) * 8 + r) * 256;
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j)
                    inv_dst[i * 16 + j] = static_cast<float>(inv16[i][j]);
        }
    }
    return plan;
}

// ============================================================================
// Full Two-Sided (or One-Sided) Block-16 LDLQ + ROQ-FT* + Closed-Form Row-Scale Refit!
// ============================================================================
std::vector<uint8_t> quantize_matrix_ft_ldlq_gpu(
    const float* host_w_fp32,
    int rows, int cols,
    Codec codec,
    uint32_t in_fwht_seed,
    uint32_t out_fwht_seed,
    const FtLdlqInPlan* in_plan,
    const FtLdlqOutPlan* out_plan,
    int device_id) {

    if (!is_ft_codec(codec)) throw std::runtime_error("quantize_matrix_ft_ldlq_gpu requires ROQ-FT codec");
    if (in_plan == nullptr) {
        return quantize_matrix_ft_gpu(host_w_fp32, rows, cols, codec, in_fwht_seed, out_fwht_seed, device_id);
    }

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    const size_t numel = static_cast<size_t>(rows) * cols;
    const size_t payload_bytes = matrix_payload_bytes(rows, cols, codec);
    const size_t rs_bytes = row_scales_padded_bytes(rows, codec);
    const int n_tr = rows >> 4;
    const int n_tc = cols >> 4;
    const int W_u32 = static_cast<int>(ft_tile_words(codec));

    float* d_W_orig_rot = nullptr;
    float* d_W_cur = nullptr;
    uint8_t* d_payload = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_W_orig_rot, numel * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_W_cur, numel * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_payload, payload_bytes));
    ROQ_HIP_CHECK(hipMemset(d_payload, 0, rs_bytes));
    ROQ_HIP_CHECK(hipMemcpy(d_W_orig_rot, host_w_fp32, numel * sizeof(float), hipMemcpyHostToDevice));

    // 1. Two-sided FWHT-128 rotation: W_rot = V * W * U^T
    if (in_fwht_seed != 0u) {
        launch_fwht128_rademacher(d_W_orig_rot, d_W_orig_rot, rows, cols, in_fwht_seed, /*inverse=*/false, 0);
    }
    if (out_fwht_seed != 0u) {
        launch_ft_fwht128_cols(d_W_orig_rot, d_W_orig_rot, rows, cols, out_fwht_seed, /*inverse=*/false, 0);
    }
    // Zero dead rotated columns
    if (!in_plan->dead_cols.empty()) {
        bool any_dead = false;
        for (uint8_t d : in_plan->dead_cols) if (d) { any_dead = true; break; }
        if (any_dead) {
            uint8_t* d_dead = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_dead, cols));
            ROQ_HIP_CHECK(hipMemcpy(d_dead, in_plan->dead_cols.data(), cols, hipMemcpyHostToDevice));
            hipLaunchKernelGGL(zero_dead_cols_kernel, dim3((cols + 255) / 256, rows), dim3(256), 0, 0,
                               d_W_orig_rot, d_dead, rows, cols);
            ROQ_HIP_CHECK(hipFree(d_dead));
        }
    }
    ROQ_HIP_CHECK(hipMemcpy(d_W_cur, d_W_orig_rot, numel * sizeof(float), hipMemcpyDeviceToDevice));

    // 2. Initial row scales (RMS for trellis, absmax/127 for PLAIN8)
    float* d_rs = reinterpret_cast<float*>(d_payload);
    uint32_t* d_mat_streams = reinterpret_cast<uint32_t*>(d_payload + rs_bytes);
    const bool use_absmax = (codec == Codec::ROQ_PLAIN8);
    hipLaunchKernelGGL(compute_ft_row_scales_ldlq_kernel, dim3(rows), dim3(256), 0, 0,
                       d_W_cur, d_rs, rows, cols, use_absmax);

    const bool two_sided = (out_plan != nullptr && out_plan->N == rows && (rows & 127) == 0);

    if (!two_sided) {
        // ====================================================================
        // 1-Sided Block-16 Cholesky LDLQ (column blocks tc = 0 .. n_tc - 1)
        // ====================================================================
        float* d_tiles_norm = nullptr;
        float* d_dec_norm   = nullptr;
        uint32_t* d_blk_streams = nullptr;
        float* d_Eb = nullptr;
        float* d_Fb = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_tiles_norm, static_cast<size_t>(n_tr) * 256 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_dec_norm,   static_cast<size_t>(n_tr) * 256 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_blk_streams, static_cast<size_t>(n_tr) * W_u32 * sizeof(uint32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_Eb, static_cast<size_t>(rows) * 16 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_Fb, static_cast<size_t>(16) * cols * sizeof(float)));

        for (int tc = 0; tc < n_tc; ++tc) {
            hipLaunchKernelGGL(ldlq_extract_colblock_kernel, dim3(n_tr), dim3(256), 0, 0,
                               d_W_cur, d_rs, d_tiles_norm, rows, cols, tc * 16);
            launch_ft_encode_tiles_gpu(d_tiles_norm, nullptr, 0, 0, n_tr, codec,
                                       d_blk_streams, d_dec_norm, device_id, 0);
            hipLaunchKernelGGL(ldlq_finish_colblock_kernel, dim3(n_tr), dim3(256), 0, 0,
                               d_W_cur, d_dec_norm, d_rs, d_blk_streams, d_mat_streams,
                               d_Eb, rows, cols, tc, n_tc, W_u32);
            const int col_start = (tc + 1) * 16;
            const int K_rem = cols - col_start;
            if (K_rem > 0) {
                ROQ_HIP_CHECK(hipMemcpyAsync(d_Fb, in_plan->F_blocks[tc].data(),
                                             in_plan->F_blocks[tc].size() * sizeof(float),
                                             hipMemcpyHostToDevice, 0));
                dim3 ug(static_cast<uint32_t>((K_rem + 31) / 32), static_cast<uint32_t>((rows + 7) / 8));
                hipLaunchKernelGGL(ldlq_update_rem_kernel, ug, dim3(256), 0, 0,
                                   d_W_cur, d_Eb, d_Fb, rows, cols, col_start);
            }
        }
        ROQ_HIP_CHECK(hipFree(d_tiles_norm));
        ROQ_HIP_CHECK(hipFree(d_dec_norm));
        ROQ_HIP_CHECK(hipFree(d_blk_streams));
        ROQ_HIP_CHECK(hipFree(d_Eb));
        ROQ_HIP_CHECK(hipFree(d_Fb));
    } else {
        // ====================================================================
        // 2-Sided Kronecker Block-16 LDLQ Wavefront (H_in + 128x128 Block H_out!)
        //   All N/128 output blocks run 100% in parallel on every anti-diagonal s!
        // ====================================================================
        const int n_grp128 = out_plan->n_grp128;
        const int max_wave_tiles = n_grp128 * 8;
        float* d_tiles_norm = nullptr;
        float* d_dec_norm   = nullptr;
        uint32_t* d_wave_streams = nullptr;
        float* d_E_wave = nullptr;
        float* d_Uo_all = nullptr;
        float* d_Uo_binv = nullptr;
        float* d_Ui_all = nullptr;
        float* d_Ui_binv = nullptr;

        ROQ_HIP_CHECK(hipMalloc(&d_tiles_norm,   static_cast<size_t>(max_wave_tiles) * 256 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_dec_norm,     static_cast<size_t>(max_wave_tiles) * 256 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_wave_streams, static_cast<size_t>(max_wave_tiles) * W_u32 * sizeof(uint32_t)));
        ROQ_HIP_CHECK(hipMalloc(&d_E_wave,       static_cast<size_t>(max_wave_tiles) * 256 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_Uo_all,       out_plan->U_o_all_f32.size() * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_Uo_binv,      out_plan->U_o_binv_f32.size() * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_Ui_all,       in_plan->U_i_f32.size() * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_Ui_binv,      in_plan->U_i_binv_f32.size() * sizeof(float)));

        ROQ_HIP_CHECK(hipMemcpy(d_Uo_all,  out_plan->U_o_all_f32.data(),  out_plan->U_o_all_f32.size() * sizeof(float),  hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_Uo_binv, out_plan->U_o_binv_f32.data(), out_plan->U_o_binv_f32.size() * sizeof(float), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_Ui_all,  in_plan->U_i_f32.data(),       in_plan->U_i_f32.size() * sizeof(float),       hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_Ui_binv, in_plan->U_i_binv_f32.data(),  in_plan->U_i_binv_f32.size() * sizeof(float),  hipMemcpyHostToDevice));

        const int total_waves = 8 + n_tc - 1;
        for (int s = 0; s < total_waves; ++s) {
            const int r_min = std::max(0, s - (n_tc - 1));
            const int r_max = std::min(7, s);
            const int active_r = r_max - r_min + 1;
            const int wave_tiles = n_grp128 * active_r;

            hipLaunchKernelGGL(ldlq_twosided_extract_wave_kernel, dim3(wave_tiles), dim3(256), 0, 0,
                               d_W_cur, d_rs, d_tiles_norm, rows, cols, s, n_tc, n_grp128);
            launch_ft_encode_tiles_gpu(d_tiles_norm, nullptr, 0, 0, wave_tiles, codec,
                                       d_wave_streams, d_dec_norm, device_id, 0);
            hipLaunchKernelGGL(ldlq_twosided_finish_wave_kernel, dim3(wave_tiles), dim3(256), 0, 0,
                               d_W_cur, d_dec_norm, d_rs, d_Uo_binv, d_Ui_binv,
                               d_wave_streams, d_mat_streams, d_E_wave,
                               rows, cols, s, n_tc, n_grp128, W_u32);
            if (s + 1 < total_waves) {
                const int num_r_dst = 8 - r_min;
                dim3 ug(static_cast<uint32_t>((cols + 31) / 32),
                        static_cast<uint32_t>(n_grp128),
                        static_cast<uint32_t>(num_r_dst));
                hipLaunchKernelGGL(ldlq_twosided_update_wave_kernel, ug, dim3(256), 0, 0,
                                   d_W_cur, d_E_wave, d_Uo_all, d_Ui_all,
                                   rows, cols, s, n_tc, n_grp128);
            }
        }
        ROQ_HIP_CHECK(hipFree(d_tiles_norm));
        ROQ_HIP_CHECK(hipFree(d_dec_norm));
        ROQ_HIP_CHECK(hipFree(d_wave_streams));
        ROQ_HIP_CHECK(hipFree(d_E_wave));
        ROQ_HIP_CHECK(hipFree(d_Uo_all));
        ROQ_HIP_CHECK(hipFree(d_Uo_binv));
        ROQ_HIP_CHECK(hipFree(d_Ui_all));
        ROQ_HIP_CHECK(hipFree(d_Ui_binv));
    }

    // 3. Closed-Form FP64 Hessian-Weighted Row-Scale Refit on Fixed Codes!
    //    s_opt[r] = (q_r H_in_rot w_r) / (q_r H_in_rot q_r)
    if (!in_plan->H_in_rot_f32.empty()) {
        float* d_Q_unit = nullptr;
        float* d_H_rot  = nullptr;
        float* d_QH     = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_Q_unit, numel * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_H_rot,  static_cast<size_t>(cols) * cols * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_QH,     numel * sizeof(float)));
        ROQ_HIP_CHECK(hipMemcpy(d_H_rot, in_plan->H_in_rot_f32.data(),
                                static_cast<size_t>(cols) * cols * sizeof(float), hipMemcpyHostToDevice));

        launch_decode_unit_all(d_mat_streams, d_Q_unit, rows, cols, codec);
        dim3 gg(static_cast<uint32_t>((cols + 15) / 16), static_cast<uint32_t>((rows + 15) / 16));
        hipLaunchKernelGGL(gemm_sq_fp32_kernel, gg, dim3(256), 0, 0, d_Q_unit, d_H_rot, d_QH, rows, cols);
        hipLaunchKernelGGL(refit_row_scales_from_qH_kernel, dim3(rows), dim3(256), 0, 0,
                           d_W_orig_rot, d_Q_unit, d_QH, d_rs, rows, cols);

        ROQ_HIP_CHECK(hipFree(d_Q_unit));
        ROQ_HIP_CHECK(hipFree(d_H_rot));
        ROQ_HIP_CHECK(hipFree(d_QH));
    }

    ROQ_HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint8_t> out(payload_bytes);
    ROQ_HIP_CHECK(hipMemcpy(out.data(), d_payload, payload_bytes, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipFree(d_W_orig_rot));
    ROQ_HIP_CHECK(hipFree(d_W_cur));
    ROQ_HIP_CHECK(hipFree(d_payload));
    return out;
}

// ============================================================================
// Fast BLK=1024 Parallel Super-Block Cholesky Block-16 LDLQ + Hessian Refit
// ============================================================================
namespace {

__global__ __launch_bounds__(256)
void ldlq_blk_extract_step_kernel(const float* __restrict__ W,
                                  const float* __restrict__ row_scales,
                                  float* __restrict__ tiles_norm,
                                  const int* __restrict__ active_col0, // [n_act] column start for this step
                                  int N, int K, int n_tr, int n_act) {
    const int tid_blk = blockIdx.x; // 0 .. n_act * n_tr - 1
    const int ai = tid_blk / n_tr;
    const int tr = tid_blk - ai * n_tr;
    const int col0 = active_col0[ai];
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (tr << 4) + r_loc;
    if (row >= N) return;
    tiles_norm[static_cast<size_t>(tid_blk) * 256 + tid] =
        W[static_cast<size_t>(row) * K + col0 + c_loc] / row_scales[row];
}

__global__ __launch_bounds__(256)
void ldlq_blk_finish_step_kernel(const float* __restrict__ W,
                                 const float* __restrict__ dec_norm,
                                 const float* __restrict__ row_scales,
                                 const uint32_t* __restrict__ blk_streams,
                                 uint32_t* __restrict__ mat_streams,
                                 float* __restrict__ E_all, // [n_act, N, 16]
                                 const int* __restrict__ active_col0,
                                 int N, int K, int n_tr, int n_tc, int n_act, int W_u32) {
    const int tid_blk = blockIdx.x;
    const int ai = tid_blk / n_tr;
    const int tr = tid_blk - ai * n_tr;
    const int col0 = active_col0[ai];
    const int tc = col0 >> 4;
    const int tid = threadIdx.x;
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int row = (tr << 4) + r_loc;
    if (row < N) {
        const float qv = dec_norm[static_cast<size_t>(tid_blk) * 256 + tid] * row_scales[row];
        const float wv = W[static_cast<size_t>(row) * K + col0 + c_loc];
        E_all[(static_cast<size_t>(ai) * N + row) * 16 + c_loc] = wv - qv;
    }
    if (tid < W_u32) {
        mat_streams[(static_cast<size_t>(tr) * n_tc + tc) * W_u32 + tid] =
            blk_streams[static_cast<size_t>(tid_blk) * W_u32 + tid];
    }
}

__global__ __launch_bounds__(256)
void ldlq_blk_update_rem_kernel(float* __restrict__ W,
                                const float* __restrict__ E_sub, // [N, 16]
                                const float* __restrict__ F_sub, // [16, bk_rem]
                                int N, int K, int col_start, int bk_rem) {
    const int col_r = blockIdx.x * 32 + (threadIdx.x & 31);
    const int row0  = blockIdx.y * 8 + (threadIdx.x >> 5);
    __shared__ float sF[16][32];
    {
        const int r0 = threadIdx.x >> 5;
        const int c  = threadIdx.x & 31;
        const int gc = blockIdx.x * 32 + c;
        sF[r0][c]     = (gc < bk_rem) ? F_sub[static_cast<size_t>(r0) * bk_rem + gc] : 0.0f;
        sF[r0 + 8][c] = (gc < bk_rem) ? F_sub[static_cast<size_t>(r0 + 8) * bk_rem + gc] : 0.0f;
    }
    __syncthreads();
    if (col_r >= bk_rem || row0 >= N) return;
    const float* er = E_sub + static_cast<size_t>(row0) * 16;
    const int c_loc = threadIdx.x & 31;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) sum = fmaf(er[k], sF[k][c_loc], sum);
    W[static_cast<size_t>(row0) * K + col_start + col_r] -= sum;
}

// Blocked FP32 GEMM slice: C[N, K][:, c0..c0+bk-1] = A[N, K][:, c0..c0+bk-1] @ B_sub[bk, bk]
__global__ __launch_bounds__(256)
void gemm_blk_slice_fp32_kernel(const float* __restrict__ A, const float* __restrict__ B_sub,
                                float* __restrict__ C, int N, int K, int c0, int bk) {
    __shared__ float sA[16][16];
    __shared__ float sB[16][16];
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    float sum = 0.0f;
    for (int k0 = 0; k0 < bk; k0 += 16) {
        sA[ty][tx] = (row < N && k0 + tx < bk) ? A[static_cast<size_t>(row) * K + c0 + k0 + tx] : 0.0f;
        sB[ty][tx] = (k0 + ty < bk && col < bk) ? B_sub[static_cast<size_t>(k0 + ty) * bk + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum = fmaf(sA[ty][k], sB[k][tx], sum);
        __syncthreads();
    }
    if (row < N && col < bk) C[static_cast<size_t>(row) * K + c0 + col] = sum;
}

} // namespace

FtLdlqBlockedInPlan build_ft_ldlq_blocked_in_plan(const float* host_H_in_raw, int K,
                                                  uint32_t in_fwht_seed,
                                                  int max_block, double damp_ratio) {
    if ((K & 127) != 0) throw std::runtime_error("build_ft_ldlq_blocked_in_plan requires K divisible by 128");
    max_block = std::max(128, (max_block / 128) * 128);
    FtLdlqBlockedInPlan plan;
    plan.K = K;
    plan.max_block = max_block;
    plan.in_fwht_seed = in_fwht_seed;

    int num_sub = (K + max_block - 1) / max_block;
    plan.blocks.resize(num_sub);
    for (int s = 0; s < num_sub; ++s) {
        plan.blocks[s].col_off = s * max_block;
        plan.blocks[s].bk = std::min(max_block, K - s * max_block);
        plan.blocks[s].n_tc = plan.blocks[s].bk >> 4;
    }

    auto solve_sub = [&](int s) {
        auto& sb = plan.blocks[s];
        const int bk = sb.bk;
        const int c0 = sb.col_off;
        std::vector<float> H_sub(static_cast<size_t>(bk) * bk);
        for (int i = 0; i < bk; ++i) {
            std::memcpy(H_sub.data() + static_cast<size_t>(i) * bk,
                        host_H_in_raw + static_cast<size_t>(c0 + i) * K + c0,
                        static_cast<size_t>(bk) * sizeof(float));
        }
        std::vector<double> H_rot;
        rotate_hessian_fwht128_fp64(H_sub.data(), bk, in_fwht_seed, H_rot);
        // Ledoit-Wolf shrinkage (0.15 toward diagonal) prevents nullspace overfitting on finite calib sets!
        constexpr double kShrink = 0.15;
        for (int r = 0; r < bk; ++r) {
            for (int c = 0; c < bk; ++c) {
                if (r != c) H_rot[static_cast<size_t>(r) * bk + c] *= (1.0 - kShrink);
            }
        }
        sb.H_rot_f32.resize(static_cast<size_t>(bk) * bk);
        for (size_t i = 0; i < H_rot.size(); ++i) sb.H_rot_f32[i] = static_cast<float>(H_rot[i]);

        std::vector<double> U_s;
        compute_hinv_upper_chol_fp64(H_rot.data(), bk, damp_ratio, U_s, sb.dead_cols);

        sb.F_steps.resize(sb.n_tc);
        for (int tc = 0; tc < sb.n_tc; ++tc) {
            const int rem = bk - (tc + 1) * 16;
            if (rem <= 0) continue;
            double inv16[16][16];
            invert_upper_16x16(U_s.data(), bk, tc * 16, inv16);
            auto& F = sb.F_steps[tc];
            F.resize(static_cast<size_t>(16) * rem);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < rem; ++c) {
                    double acc = 0.0;
                    for (int k = r; k < 16; ++k) {
                        acc += inv16[r][k] * U_s[static_cast<size_t>(tc * 16 + k) * bk + (tc + 1) * 16 + c];
                    }
                    F[static_cast<size_t>(r) * rem + c] = static_cast<float>(acc);
                }
            }
        }
    };

    // Solve all super-blocks in parallel across CPU threads (~0.04-0.10s even for K=19968!)
    int n_thr = std::min<int>(num_sub, 16);
    std::vector<std::thread> threads;
    threads.reserve(n_thr);
    for (int t = 0; t < n_thr; ++t) {
        threads.emplace_back([&, t]() {
            for (int s = t; s < num_sub; s += n_thr) solve_sub(s);
        });
    }
    for (auto& th : threads) th.join();
    return plan;
}

std::vector<uint8_t> quantize_matrix_ft_ldlq_blocked_gpu(
    const float* host_w_fp32, int rows, int cols,
    Codec codec, uint32_t in_fwht_seed, uint32_t out_fwht_seed,
    const FtLdlqBlockedInPlan* plan, int device_id) {

    if (!is_ft_codec(codec)) throw std::runtime_error("quantize_matrix_ft_ldlq_blocked_gpu requires ROQ-FT codec");
    if (plan == nullptr || plan->K != cols) {
        return quantize_matrix_ft_gpu(host_w_fp32, rows, cols, codec, in_fwht_seed, out_fwht_seed, device_id);
    }

    ROQ_HIP_CHECK(hipSetDevice(device_id));
    const size_t payload_bytes = matrix_payload_bytes(rows, cols, codec);
    const size_t rs_bytes = row_scales_padded_bytes(rows, codec);
    const int n_tc = cols >> 4;
    const int W_u32 = static_cast<int>(ft_tile_words(codec));
    const int num_sub = static_cast<int>(plan->blocks.size());
    int max_steps = 0;
    for (const auto& sb : plan->blocks) max_steps = std::max(max_steps, sb.n_tc);

    std::vector<uint8_t> out(payload_bytes, 0);
    float* h_rs_out = reinterpret_cast<float*>(out.data());
    uint32_t* h_streams_out = reinterpret_cast<uint32_t*>(out.data() + rs_bytes);

    // Chunk rows (multiple of 128 so FWHT_OUT stays exact!) to keep peak VRAM < 2 GB even for lm_head [202048, 6656]!
    constexpr int CHUNK_ROWS = 16384;
    const int chunk_n_max = std::min(rows, CHUNK_ROWS);

    float* d_W_orig = nullptr;
    float* d_W_cur  = nullptr;
    float* d_rs     = nullptr;
    uint32_t* d_mat_streams = nullptr;
    float* d_tiles_norm = nullptr;
    float* d_dec_norm   = nullptr;
    uint32_t* d_blk_streams = nullptr;
    float* d_E_all = nullptr;
    float* d_F_sub = nullptr;
    int*   d_act_col0 = nullptr;
    float* d_Q_unit = nullptr;
    float* d_QH     = nullptr;
    float* d_H_sub  = nullptr;

    const int max_tr = chunk_n_max >> 4;
    ROQ_HIP_CHECK(hipMalloc(&d_W_orig, static_cast<size_t>(chunk_n_max) * cols * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_W_cur,  static_cast<size_t>(chunk_n_max) * cols * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_rs,     static_cast<size_t>(chunk_n_max) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_mat_streams, static_cast<size_t>(max_tr) * n_tc * W_u32 * sizeof(uint32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_tiles_norm,  static_cast<size_t>(num_sub) * max_tr * 256 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_dec_norm,    static_cast<size_t>(num_sub) * max_tr * 256 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_blk_streams, static_cast<size_t>(num_sub) * max_tr * W_u32 * sizeof(uint32_t)));
    ROQ_HIP_CHECK(hipMalloc(&d_E_all,       static_cast<size_t>(num_sub) * chunk_n_max * 16 * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_F_sub,       static_cast<size_t>(16) * plan->max_block * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_act_col0,    static_cast<size_t>(num_sub) * sizeof(int)));
    ROQ_HIP_CHECK(hipMalloc(&d_Q_unit,      static_cast<size_t>(chunk_n_max) * cols * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_QH,          static_cast<size_t>(chunk_n_max) * cols * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_H_sub,       static_cast<size_t>(plan->max_block) * plan->max_block * sizeof(float)));

    // Build flat dead-cols mask once
    std::vector<uint8_t> dead_flat(cols, 0);
    bool any_dead = false;
    for (const auto& sb : plan->blocks) {
        for (int i = 0; i < sb.bk; ++i) {
            if (sb.dead_cols[i]) { dead_flat[sb.col_off + i] = 1; any_dead = true; }
        }
    }
    uint8_t* d_dead = nullptr;
    if (any_dead) {
        ROQ_HIP_CHECK(hipMalloc(&d_dead, cols));
        ROQ_HIP_CHECK(hipMemcpy(d_dead, dead_flat.data(), cols, hipMemcpyHostToDevice));
    }

    const bool use_absmax = (codec == Codec::ROQ_PLAIN8);

    for (int r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
        const int rn = std::min(CHUNK_ROWS, rows - r0);
        const int n_tr = rn >> 4;
        ROQ_HIP_CHECK(hipMemcpy(d_W_orig, host_w_fp32 + static_cast<size_t>(r0) * cols,
                                static_cast<size_t>(rn) * cols * sizeof(float), hipMemcpyHostToDevice));

        if (in_fwht_seed != 0u) {
            launch_fwht128_rademacher(d_W_orig, d_W_orig, rn, cols, in_fwht_seed, false, 0);
        }
        if (out_fwht_seed != 0u && rn >= 128) {
            launch_ft_fwht128_cols(d_W_orig, d_W_orig, rn, cols, out_fwht_seed, false, 0);
        }
        if (any_dead) {
            hipLaunchKernelGGL(zero_dead_cols_kernel, dim3((cols + 255) / 256, rn), dim3(256), 0, 0,
                               d_W_orig, d_dead, rn, cols);
        }
        ROQ_HIP_CHECK(hipMemcpy(d_W_cur, d_W_orig, static_cast<size_t>(rn) * cols * sizeof(float), hipMemcpyDeviceToDevice));

        hipLaunchKernelGGL(compute_ft_row_scales_ldlq_kernel, dim3(rn), dim3(256), 0, 0,
                           d_W_cur, d_rs, rn, cols, use_absmax);

        // Only 64 sequential steps across ALL super-blocks simultaneously!
        for (int step = 0; step < max_steps; ++step) {
            std::vector<int> act_s, act_col0;
            for (int s = 0; s < num_sub; ++s) {
                if (step < plan->blocks[s].n_tc) {
                    act_s.push_back(s);
                    act_col0.push_back(plan->blocks[s].col_off + step * 16);
                }
            }
            const int n_act = static_cast<int>(act_s.size());
            const int total_tiles = n_act * n_tr;
            ROQ_HIP_CHECK(hipMemcpyAsync(d_act_col0, act_col0.data(), n_act * sizeof(int), hipMemcpyHostToDevice, 0));

            hipLaunchKernelGGL(ldlq_blk_extract_step_kernel, dim3(total_tiles), dim3(256), 0, 0,
                               d_W_cur, d_rs, d_tiles_norm, d_act_col0, rn, cols, n_tr, n_act);
            launch_ft_encode_tiles_gpu(d_tiles_norm, nullptr, 0, 0, total_tiles, codec,
                                       d_blk_streams, d_dec_norm, device_id, 0);
            hipLaunchKernelGGL(ldlq_blk_finish_step_kernel, dim3(total_tiles), dim3(256), 0, 0,
                               d_W_cur, d_dec_norm, d_rs, d_blk_streams, d_mat_streams,
                               d_E_all, d_act_col0, rn, cols, n_tr, n_tc, n_act, W_u32);

            for (int ai = 0; ai < n_act; ++ai) {
                const auto& sb = plan->blocks[act_s[ai]];
                const int rem = sb.bk - (step + 1) * 16;
                if (rem <= 0) continue;
                const auto& F = sb.F_steps[step];
                ROQ_HIP_CHECK(hipMemcpyAsync(d_F_sub, F.data(), F.size() * sizeof(float), hipMemcpyHostToDevice, 0));
                dim3 ug(static_cast<uint32_t>((rem + 31) / 32), static_cast<uint32_t>((rn + 7) / 8));
                hipLaunchKernelGGL(ldlq_blk_update_rem_kernel, ug, dim3(256), 0, 0,
                                   d_W_cur, d_E_all + static_cast<size_t>(ai) * rn * 16,
                                   d_F_sub, rn, cols, sb.col_off + (step + 1) * 16, rem);
            }
        }

        // Closed-Form FP64 Hessian-Weighted Row-Scale Refit over all super-blocks!
        launch_decode_unit_all(d_mat_streams, d_Q_unit, rn, cols, codec);
        for (int s = 0; s < num_sub; ++s) {
            const auto& sb = plan->blocks[s];
            ROQ_HIP_CHECK(hipMemcpyAsync(d_H_sub, sb.H_rot_f32.data(),
                                         sb.H_rot_f32.size() * sizeof(float), hipMemcpyHostToDevice, 0));
            dim3 gg(static_cast<uint32_t>((sb.bk + 15) / 16), static_cast<uint32_t>((rn + 15) / 16));
            hipLaunchKernelGGL(gemm_blk_slice_fp32_kernel, gg, dim3(256), 0, 0,
                               d_Q_unit, d_H_sub, d_QH, rn, cols, sb.col_off, sb.bk);
        }
        hipLaunchKernelGGL(refit_row_scales_from_qH_kernel, dim3(rn), dim3(256), 0, 0,
                           d_W_orig, d_Q_unit, d_QH, d_rs, rn, cols);

        ROQ_HIP_CHECK(hipDeviceSynchronize());
        ROQ_HIP_CHECK(hipMemcpy(h_rs_out + r0, d_rs, static_cast<size_t>(rn) * sizeof(float), hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(h_streams_out + static_cast<size_t>(r0 >> 4) * n_tc * W_u32,
                                d_mat_streams,
                                static_cast<size_t>(n_tr) * n_tc * W_u32 * sizeof(uint32_t),
                                hipMemcpyDeviceToHost));
    }

    if (d_dead) ROQ_HIP_CHECK(hipFree(d_dead));
    ROQ_HIP_CHECK(hipFree(d_W_orig));      ROQ_HIP_CHECK(hipFree(d_W_cur));
    ROQ_HIP_CHECK(hipFree(d_rs));          ROQ_HIP_CHECK(hipFree(d_mat_streams));
    ROQ_HIP_CHECK(hipFree(d_tiles_norm));  ROQ_HIP_CHECK(hipFree(d_dec_norm));
    ROQ_HIP_CHECK(hipFree(d_blk_streams)); ROQ_HIP_CHECK(hipFree(d_E_all));
    ROQ_HIP_CHECK(hipFree(d_F_sub));       ROQ_HIP_CHECK(hipFree(d_act_col0));
    ROQ_HIP_CHECK(hipFree(d_Q_unit));      ROQ_HIP_CHECK(hipFree(d_QH));
    ROQ_HIP_CHECK(hipFree(d_H_sub));
    return out;
}

} // namespace roq
