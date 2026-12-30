// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/quantizer.h"
#include "roq/codecs.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace roq {

void CalibHessians::init(int n_layers) {
    num_layers = n_layers;
    total_tokens = 0;
    layers.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        auto& lh = layers[l];
        lh.H_attn_in.assign(static_cast<size_t>(LayerCalibHessian::H_DIM) * LayerCalibHessian::H_DIM, 0.0f);
        lh.H_attn_out_r0.assign(static_cast<size_t>(LayerCalibHessian::H_DIM) * LayerCalibHessian::H_DIM, 0.0f);
        lh.H_attn_out_r1.assign(static_cast<size_t>(LayerCalibHessian::H_DIM) * LayerCalibHessian::H_DIM, 0.0f);
        lh.H_moe_in.assign(static_cast<size_t>(LayerCalibHessian::H_DIM) * LayerCalibHessian::H_DIM, 0.0f);
        lh.H_hc_attn_diag.assign(LayerCalibHessian::HC_DIM, 0.0f);
        lh.H_hc_mlp_diag.assign(LayerCalibHessian::HC_DIM, 0.0f);
        lh.route_counts.assign(LayerCalibHessian::NUM_EXPERTS, 0.0f);
        lh.H_moe_dn_diag.assign(static_cast<size_t>(LayerCalibHessian::NUM_EXPERTS) * LayerCalibHessian::INTER_DIM, 0.0f);
    }
    H_lm_head.assign(static_cast<size_t>(LayerCalibHessian::H_DIM) * LayerCalibHessian::H_DIM, 0.0f);
}

void CalibHessians::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open calib hessian output: " + path);
    const char magic[8] = {'R','O','Q','H','E','S','S','2'};
    ofs.write(magic, 8);
    uint32_t nl = static_cast<uint32_t>(num_layers);
    ofs.write(reinterpret_cast<const char*>(&nl), 4);
    ofs.write(reinterpret_cast<const char*>(&total_tokens), 8);
    auto write_vec = [&](const std::vector<float>& v) {
        ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    write_vec(H_lm_head);
    for (int l = 0; l < num_layers; ++l) {
        const auto& lh = layers[l];
        write_vec(lh.H_attn_in);
        write_vec(lh.H_attn_out_r0);
        write_vec(lh.H_attn_out_r1);
        write_vec(lh.H_moe_in);
        write_vec(lh.H_hc_attn_diag);
        write_vec(lh.H_hc_mlp_diag);
        write_vec(lh.route_counts);
        write_vec(lh.H_moe_dn_diag);
    }
    ofs.flush();
}

bool CalibHessians::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[8] = {};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "ROQHESS2", 8) != 0) return false;
    uint32_t nl = 0;
    ifs.read(reinterpret_cast<char*>(&nl), 4);
    uint64_t toks = 0;
    ifs.read(reinterpret_cast<char*>(&toks), 8);
    init(static_cast<int>(nl));
    total_tokens = toks;
    auto read_vec = [&](std::vector<float>& v) {
        ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    read_vec(H_lm_head);
    for (int l = 0; l < num_layers; ++l) {
        auto& lh = layers[l];
        read_vec(lh.H_attn_in);
        read_vec(lh.H_attn_out_r0);
        read_vec(lh.H_attn_out_r1);
        read_vec(lh.H_moe_in);
        read_vec(lh.H_hc_attn_diag);
        read_vec(lh.H_hc_mlp_diag);
        read_vec(lh.route_counts);
        read_vec(lh.H_moe_dn_diag);
    }
    return ifs.good();
}

namespace {

// Apply block-128 Rademacher + FWHT to every row of a [K, K] matrix (M <- M * R^T)
void apply_fwht128_rows(std::vector<double>& M, int K, uint32_t seed) {
    if (seed == 0) return;
    float buf[128];
    for (int r = 0; r < K; ++r) {
        double* row = M.data() + static_cast<size_t>(r) * K;
        for (int b = 0; b < K; b += 128) {
            for (int i = 0; i < 128; ++i) {
                buf[i] = static_cast<float>(row[b + i]) * rademacher_sign(seed, static_cast<uint32_t>(i));
            }
            fwht_host(buf, 128);
            for (int i = 0; i < 128; ++i) row[b + i] = static_cast<double>(buf[i]);
        }
    }
}

// Compute upper-triangular Cholesky factor U such that H_inv = U^T U (exact GPTQ algorithm!)
// Step 1: Cholesky H = L L^T (lower triangular L)
// Step 2: Invert L -> L_inv (lower triangular), then H_inv = L_inv^T L_inv
// Step 3: Upper Cholesky of H_inv: H_inv = U^T U? Even simpler & exact!
// Notice: In GPTQ, eliminating block s (columns [s0..s0+B-1]) from the active submatrix H_s
// is mathematically IDENTICAL to Gaussian/Schur block-Cholesky of H itself (ZERO matrix inversion needed!!):
//   Let H = R^T R where R is UPPER triangular Cholesky of H!
//   WAIT: Verify! If H = R^T R (upper triangular R), then for any error E on columns [0..B-1] and update dW on [B..K-1]:
//     (E, dW) H (E, dW)^T = || (E, dW) R^T ||_F^2 = || E R_{00}^T + dW R_{01}^T ||^2 + || dW R_{11}^T ||^2
//   Wait: minimizing || [E, dW] [R_{00}^T; R_{01}^T] ||_F^2? No, R is upper triangular:
//     R = [[R00, R01], [0, R11]], so R^T = [[R00^T, 0], [R01^T, R11^T]]!
//     Thus [E, dW] R^T = [E R00^T + dW R01^T, dW R11^T]? No!
//     Let H = L L^T (LOWER triangular L = [[L00, 0], [L10, L11]]):
//     Wait: [E, dW] L = [E L00 + dW L10, dW L11]! Still mixes!
//     Instead, partition H = [[H00, H01], [H10, H11]].
//     For fixed error E = W0 - Q0 on block 0, we want dW1 = W1' - W1 minimizing:
//       tr([E, -dW1] [[H00, H01], [H10, H11]] [E, -dW1]^T)
//     Differentiating w.r.t. dW1 gives the exact normal equation:
//       dW1 H11 = E H01   ==>   dW1 = E * (H01 * H11^{-1})!!
//     AND check via H^{-1} = [[A, B], [B^T, C]]:
//       Since H * H^{-1} = I => H01 C + H00 B = 0 and H10 A + H11 B^T = 0 => H11^{-1} H10 = -B^T A^{-1}
//       ==> H01 H11^{-1} = -A^{-1} B!!
//     So sequentially for block s = 0 .. num_steps-2:
//       With upper-triangular Cholesky of H^{-1}: H^{-1} = U^T U (or lower L_inv of H^{-1} = L L^T):
//       Let M = H^{-1} (starting full inverse), and at each step s (size B = step):
//         1. Factor M_{ss} = L_s L_s^T (tiny 32x32 Cholesky!)
//         2. Compute P_s = -M_{ss}^{-1} M_{s, >s}  (so W_{>s} += E_s @ P_s, or store +M_{ss}^{-1} M_{s, >s} and subtract!)
//            Wait: sign check! We want (W0 - Q0) * H01 * H11^{-1} = E * (-M_{ss}^{-1} M_{s,>s})!
//            Since W_new = W_old + dW1? Wait: output error is (W0 - Q0) x0 + (W1 - W1_new) x1 = E x0 - dW1 x1!
//            We set dW1 = W1_new - W1 = +E H01 H11^{-1} = -E M_{ss}^{-1} M_{s, >s}, so:
//            W1_new = W1 - E * (M_{ss}^{-1} M_{s, >s})!
//            Check 1x1 GPTQ: M = H^{-1}, W_{>j} -= (w_j - q_j) * (M_{j, >j} / M_{jj})! EXACT MATCH!
//         3. Schur complement update on remaining inverse M_{>s, >s} -= M_{>s, s} * M_{ss}^{-1} * M_{s, >s}!
//            (Equivalently, if we compute upper Cholesky H^{-1} = U^T U once, wait: U^T U has M_{00} = U_{00}^T U_{00},
//             M_{01} = U_{00}^T U_{01}, so M_{00}^{-1} M_{01} = U_{00}^{-1} U_{01}, AND the Schur complement
//             M_{11} - M_{10} M_{00}^{-1} M_{01} = U_{11}^T U_{11}!! Exact mathematical identity!!)
bool cholesky_lower(std::vector<double>& A, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[static_cast<size_t>(i) * n + j];
            for (int k = 0; k < j; ++k) {
                sum -= A[static_cast<size_t>(i) * n + k] * A[static_cast<size_t>(j) * n + k];
            }
            if (i == j) {
                if (sum <= 1e-18) return false;
                A[static_cast<size_t>(i) * n + i] = std::sqrt(sum);
            } else {
                A[static_cast<size_t>(i) * n + j] = sum / A[static_cast<size_t>(j) * n + j];
            }
        }
        for (int j = i + 1; j < n; ++j) A[static_cast<size_t>(i) * n + j] = 0.0;
    }
    return true;
}

// Compute exact Step-B GPTQ update matrices P_s = M_{ss}^{-1} M_{s, >s} from symmetric PD matrix H[K, K]!
void compute_gptq_from_H_rot(std::vector<double>& H, int K, int step, double damp_ratio, GptqPlan& plan) {
    plan.K = K;
    plan.step = step;
    plan.num_steps = K / step;
    plan.h_diag_rot.resize(K);

    // Symmetrize & compute mean diagonal for Tikhonov damping
    double mean_diag = 0.0;
    for (int i = 0; i < K; ++i) {
        mean_diag += std::max(0.0, H[static_cast<size_t>(i) * K + i]);
    }
    mean_diag /= static_cast<double>(K);
    if (mean_diag <= 1e-12) mean_diag = 1.0;

    // Retry with increasing damping if nearly singular (zero-dead channels)
    std::vector<double> L;
    double damp = damp_ratio * mean_diag;
    bool ok = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        L.resize(static_cast<size_t>(K) * K);
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j <= i; ++j) {
                double v = 0.5 * (H[static_cast<size_t>(i) * K + j] + H[static_cast<size_t>(j) * K + i]);
                if (i == j) v = std::max(v, 0.0) + damp;
                L[static_cast<size_t>(i) * K + j] = v;
                L[static_cast<size_t>(j) * K + i] = v;
            }
        }
        for (int i = 0; i < K; ++i) plan.h_diag_rot[i] = static_cast<float>(L[static_cast<size_t>(i) * K + i]);
        if (cholesky_lower(L, K)) { ok = true; break; }
        damp *= 5.0;
    }
    if (!ok) {
        // Fallback: diagonal-only (no off-diagonal update)
        plan.P_blocks.clear();
        return;
    }

    // Invert lower-triangular L -> Linv (stored lower triangular)
    std::vector<double> Linv(static_cast<size_t>(K) * K, 0.0);
    for (int j = 0; j < K; ++j) {
        double inv_ljj = 1.0 / L[static_cast<size_t>(j) * K + j];
        Linv[static_cast<size_t>(j) * K + j] = inv_ljj;
        for (int i = j + 1; i < K; ++i) {
            double s = 0.0;
            const double* Li = L.data() + static_cast<size_t>(i) * K;
            for (int k = j; k < i; ++k) s += Li[k] * Linv[static_cast<size_t>(k) * K + j];
            Linv[static_cast<size_t>(i) * K + j] = -s / Li[i];
        }
    }

    // Form H_inv = Linv^T * Linv (symmetric PD)
    // Wait: we only need upper Cholesky U of H_inv (H_inv = U^T U), OR lower Cholesky of reversed H_inv,
    // OR directly form H_inv[K, K] and run exact block-Schur complement!
    // Even cleaner: H_inv_{ij} = sum_{k=max(i,j)}^{K-1} Linv[k, i] * Linv[k, j]!
    // Since K <= 2048, upper-Cholesky of H_inv directly via reverse Cholesky:
    //   Let M = H_inv; compute M = U^T U where U is UPPER triangular (wait: M = U^T U means
    //   M_{00} = U_{00}^T U_{00}, M_{01} = U_{00}^T U_{01} -> P_0 = U_{00}^{-1} U_{01},
    //   and Schur complement is ALREADY U_{11}^T U_{11}!!).
    // Compute M = Linv^T * Linv (for K=2048, ~2.8B FMAs -> ~0.25s on 16 CPU threads, or <0.02s for K=512!)
    // Better: compute H_inv directly into M, then compute upper Cholesky U (H_inv = U^T U) in-place!
    std::vector<double> M(static_cast<size_t>(K) * K, 0.0);
    for (int k = 0; k < K; ++k) {
        const double* lk = Linv.data() + static_cast<size_t>(k) * K;
        // lk[0..k] is non-zero
        for (int i = 0; i <= k; ++i) {
            double lki = lk[i];
            if (lki == 0.0) continue;
            double* Mi = M.data() + static_cast<size_t>(i) * K;
            for (int j = i; j <= k; ++j) {
                Mi[j] += lki * lk[j];
            }
        }
    }
    // Fill lower triangle & factor M = U^T U (standard row-by-row Cholesky where U is upper triangular:
    //   U_{ii} = sqrt(M_{ii} - sum_{k<i} U_{ki}^2), U_{ij} = (M_{ij} - sum_{k<i} U_{ki} U_{kj}) / U_{ii} for j > i!)
    // Notice U is literally the transpose of lower Cholesky of M!
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < i; ++j) M[static_cast<size_t>(i) * K + j] = M[static_cast<size_t>(j) * K + i];
    }
    if (!cholesky_lower(M, K)) {
        plan.P_blocks.clear();
        return;
    }
    // Now M holds lower-triangular L_M such that H_inv = L_M * L_M^T, so U = L_M^T (upper triangular) satisfies H_inv = U^T U!
    // Extract P_s = U_{ss}^{-1} * U_{s, >s} for each step s = 0 .. num_steps - 2!
    plan.P_blocks.resize(std::max(0, plan.num_steps - 1));
    for (int s = 0; s < plan.num_steps - 1; ++s) {
        int c0 = s * step;
        int rem = K - (c0 + step);
        // U_{ss} is upper triangular [step, step]: U_{ss}(a, b) = M[(c0+b)*K + (c0+a)] for b >= a
        // U_{s, >s} is [step, rem]: U_{s, >s}(a, j) = M[(c0+step+j)*K + (c0+a)]
        // Solve U_{ss} * X = U_{s, >s} by back-substitution (a = step-1 down to 0)!
        std::vector<float> P(static_cast<size_t>(step) * rem, 0.0f);
        for (int a = step - 1; a >= 0; --a) {
            double inv_uaa = 1.0 / M[static_cast<size_t>(c0 + a) * K + (c0 + a)];
            for (int j = 0; j < rem; ++j) {
                double rhs = M[static_cast<size_t>(c0 + step + j) * K + (c0 + a)];
                for (int b = a + 1; b < step; ++b) {
                    rhs -= M[static_cast<size_t>(c0 + b) * K + (c0 + a)] *
                           static_cast<double>(P[static_cast<size_t>(b) * rem + j]);
                }
                P[static_cast<size_t>(a) * rem + j] = static_cast<float>(rhs * inv_uaa);
            }
        }
        plan.P_blocks[s] = std::move(P);
    }
}

} // namespace

GptqPlan build_gptq_plan(const float* H_unrot_kk, int K, uint32_t hadamard_seed,
                         int step, double damp_ratio) {
    GptqPlan plan;
    std::vector<double> H(static_cast<size_t>(K) * K);
    for (size_t i = 0; i < H.size(); ++i) H[i] = static_cast<double>(H_unrot_kk[i]);

    // Rotate H -> H_rot = R * H * R^T (first rows: H * R^T, then transpose, then rows: (H * R^T)^T * R^T = R * H * R^T!)
    if (hadamard_seed != 0) {
        apply_fwht128_rows(H, K, hadamard_seed);
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                std::swap(H[static_cast<size_t>(i) * K + j], H[static_cast<size_t>(j) * K + i]);
            }
        }
        apply_fwht128_rows(H, K, hadamard_seed);
    }
    compute_gptq_from_H_rot(H, K, step, damp_ratio, plan);
    return plan;
}

GptqPlan build_gptq_plan_2half(const float* H_r0, const float* H_r1, int half_K, uint32_t hadamard_seed,
                               int step, double damp_ratio) {
    GptqPlan p0 = build_gptq_plan(H_r0, half_K, hadamard_seed, step, damp_ratio);
    GptqPlan p1 = build_gptq_plan(H_r1, half_K, hadamard_seed, step, damp_ratio);
    GptqPlan full;
    full.K = half_K * 2;
    full.step = step;
    full.num_steps = full.K / step;
    full.h_diag_rot.resize(full.K);
    std::memcpy(full.h_diag_rot.data(), p0.h_diag_rot.data(), half_K * sizeof(float));
    std::memcpy(full.h_diag_rot.data() + half_K, p1.h_diag_rot.data(), half_K * sizeof(float));
    if (p0.P_blocks.empty() || p1.P_blocks.empty()) return full;

    int half_steps = half_K / step;
    full.P_blocks.resize(full.num_steps - 1);
    for (int s = 0; s < full.num_steps - 1; ++s) {
        int rem_full = full.K - (s + 1) * step;
        full.P_blocks[s].assign(static_cast<size_t>(step) * rem_full, 0.0f);
        if (s < half_steps - 1) {
            int rem0 = half_K - (s + 1) * step;
            for (int a = 0; a < step; ++a) {
                std::memcpy(full.P_blocks[s].data() + static_cast<size_t>(a) * rem_full,
                            p0.P_blocks[s].data() + static_cast<size_t>(a) * rem0,
                            rem0 * sizeof(float));
            }
        } else if (s >= half_steps) {
            int s1 = s - half_steps;
            int rem1 = half_K - (s1 + 1) * step;
            for (int a = 0; a < step; ++a) {
                std::memcpy(full.P_blocks[s].data() + static_cast<size_t>(a) * rem_full,
                            p1.P_blocks[s1].data() + static_cast<size_t>(a) * rem1,
                            rem1 * sizeof(float));
            }
        }
    }
    return full;
}

GptqPlan build_gptq_plan_from_diag(const float* h_diag_unrot, int K, uint32_t hadamard_seed,
                                   int step, double damp_ratio) {
    GptqPlan full;
    full.K = K;
    full.step = step;
    full.num_steps = K / step;
    full.h_diag_rot.assign(K, 1.0f);
    if (!h_diag_unrot || K <= 0) return full;

    if (hadamard_seed == 0) {
        // Without rotation, H is diagonal -> no off-diagonal GPTQ updates, just diagonal weights!
        for (int i = 0; i < K; ++i) full.h_diag_rot[i] = std::max(h_diag_unrot[i], 1e-8f);
        return full;
    }

    // With block-128 Rademacher + FWHT, R diag(h) R^T is exact block-diagonal with K/128 blocks of 128x128!
    const int n_blk = K / 128;
    const int steps_per_blk = 128 / step; // 4
    full.P_blocks.resize(std::max(0, full.num_steps - 1));
    for (int s = 0; s < full.num_steps - 1; ++s) {
        int rem = K - (s + 1) * step;
        full.P_blocks[s].assign(static_cast<size_t>(step) * rem, 0.0f);
    }

    std::vector<double> H128(128 * 128);
    for (int b = 0; b < n_blk; ++b) {
        std::fill(H128.begin(), H128.end(), 0.0);
        for (int i = 0; i < 128; ++i) {
            H128[i * 128 + i] = std::max(0.0, static_cast<double>(h_diag_unrot[b * 128 + i]));
        }
        apply_fwht128_rows(H128, 128, hadamard_seed);
        for (int i = 0; i < 128; ++i) {
            for (int j = i + 1; j < 128; ++j) std::swap(H128[i * 128 + j], H128[j * 128 + i]);
        }
        apply_fwht128_rows(H128, 128, hadamard_seed);

        GptqPlan sub;
        compute_gptq_from_H_rot(H128, 128, step, damp_ratio, sub);
        for (int i = 0; i < 128; ++i) full.h_diag_rot[b * 128 + i] = sub.h_diag_rot[i];
        if (!sub.P_blocks.empty()) {
            for (int sb = 0; sb < steps_per_blk - 1; ++sb) {
                int s_global = b * steps_per_blk + sb;
                int rem_global = K - (s_global + 1) * step;
                int rem_local = 128 - (sb + 1) * step;
                for (int a = 0; a < step; ++a) {
                    std::memcpy(full.P_blocks[s_global].data() + static_cast<size_t>(a) * rem_global,
                                sub.P_blocks[sb].data() + static_cast<size_t>(a) * rem_local,
                                rem_local * sizeof(float));
                }
            }
        }
    }
    return full;
}

GptqPlan build_gptq_plan_blocked(const float* H_unrot_kk, int K, uint32_t hadamard_seed,
                                 int step, int max_block, double damp_ratio) {
    max_block = std::max(128, (max_block / 128) * 128);
    if (K <= max_block) {
        return build_gptq_plan(H_unrot_kk, K, hadamard_seed, step, damp_ratio);
    }
    GptqPlan full;
    full.K = K;
    full.step = step;
    full.num_steps = K / step;
    full.h_diag_rot.assign(K, 1.0f);
    full.P_blocks.resize(std::max(0, full.num_steps - 1));
    for (int s = 0; s < full.num_steps - 1; ++s) {
        int rem = K - (s + 1) * step;
        full.P_blocks[s].assign(static_cast<size_t>(step) * rem, 0.0f);
    }
    int num_blks = (K + max_block - 1) / max_block;
    unsigned nth = std::min<unsigned>(16u, std::max<unsigned>(1u, std::min<unsigned>(
        static_cast<unsigned>(num_blks), std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(nth);
    for (unsigned t = 0; t < nth; ++t) {
        workers.emplace_back([&, t]() {
            for (int bi = static_cast<int>(t); bi < num_blks; bi += static_cast<int>(nth)) {
                int b0 = bi * max_block;
                int bk = std::min(max_block, K - b0);
                std::vector<float> H_sub(static_cast<size_t>(bk) * bk);
                for (int r = 0; r < bk; ++r) {
                    std::memcpy(H_sub.data() + static_cast<size_t>(r) * bk,
                                H_unrot_kk + static_cast<size_t>(b0 + r) * K + b0,
                                static_cast<size_t>(bk) * sizeof(float));
                }
                GptqPlan sub = build_gptq_plan(H_sub.data(), bk, hadamard_seed, step, damp_ratio);
                for (int i = 0; i < bk; ++i) full.h_diag_rot[b0 + i] = sub.h_diag_rot[i];
                int s_base = b0 / step;
                for (int sb = 0; sb < static_cast<int>(sub.P_blocks.size()); ++sb) {
                    int sg = s_base + sb;
                    int rem_g = K - (sg + 1) * step;
                    int rem_l = bk - (sb + 1) * step;
                    for (int a = 0; a < step; ++a) {
                        std::memcpy(full.P_blocks[sg].data() + static_cast<size_t>(a) * rem_g,
                                    sub.P_blocks[sb].data() + static_cast<size_t>(a) * rem_l,
                                    static_cast<size_t>(rem_l) * sizeof(float));
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    return full;
}

// ============================================================================
// ROQ v3: Self-Rollout Bundle I/O & Exact Top-64 + Tail-Bucket Dynamic KL
// ============================================================================
size_t RolloutBundle::total_response_tokens() const {
    size_t tot = 0;
    for (const auto& s : seqs) tot += s.targets.size();
    return tot;
}

void RolloutBundle::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open rollout bundle output: " + path);
    const char magic[8] = {'R','O','Q','R','O','L','L','1'};
    ofs.write(magic, 8);
    int32_t v = vocab_size;
    int32_t k = TopKLogitTarget::TOP_K;
    uint32_t ns = static_cast<uint32_t>(seqs.size());
    ofs.write(reinterpret_cast<const char*>(&v), 4);
    ofs.write(reinterpret_cast<const char*>(&k), 4);
    ofs.write(reinterpret_cast<const char*>(&ns), 4);
    for (const auto& s : seqs) {
        uint32_t sl = static_cast<uint32_t>(s.tokens.size());
        uint32_t pl = s.prompt_len;
        uint32_t nt = static_cast<uint32_t>(s.targets.size());
        ofs.write(reinterpret_cast<const char*>(&sl), 4);
        ofs.write(reinterpret_cast<const char*>(&pl), 4);
        ofs.write(reinterpret_cast<const char*>(&nt), 4);
        if (sl > 0) ofs.write(reinterpret_cast<const char*>(s.tokens.data()), static_cast<std::streamsize>(sl * sizeof(int32_t)));
        for (const auto& tg : s.targets) {
            ofs.write(reinterpret_cast<const char*>(tg.ids), sizeof(tg.ids));
            ofs.write(reinterpret_cast<const char*>(tg.logprobs), sizeof(tg.logprobs));
            ofs.write(reinterpret_cast<const char*>(&tg.tail_log_mass), sizeof(float));
        }
    }
    ofs.flush();
}

bool RolloutBundle::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[8] = {};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "ROQROLL1", 8) != 0) return false;
    int32_t v = 0, k = 0;
    uint32_t ns = 0;
    ifs.read(reinterpret_cast<char*>(&v), 4);
    ifs.read(reinterpret_cast<char*>(&k), 4);
    ifs.read(reinterpret_cast<char*>(&ns), 4);
    if (k != TopKLogitTarget::TOP_K) return false;
    vocab_size = v;
    seqs.clear();
    seqs.resize(ns);
    for (uint32_t i = 0; i < ns; ++i) {
        auto& s = seqs[i];
        uint32_t sl = 0, pl = 0, nt = 0;
        ifs.read(reinterpret_cast<char*>(&sl), 4);
        ifs.read(reinterpret_cast<char*>(&pl), 4);
        ifs.read(reinterpret_cast<char*>(&nt), 4);
        s.prompt_len = pl;
        s.tokens.resize(sl);
        s.targets.resize(nt);
        if (sl > 0) ifs.read(reinterpret_cast<char*>(s.tokens.data()), static_cast<std::streamsize>(sl * sizeof(int32_t)));
        for (uint32_t t = 0; t < nt; ++t) {
            ifs.read(reinterpret_cast<char*>(s.targets[t].ids), sizeof(s.targets[t].ids));
            ifs.read(reinterpret_cast<char*>(s.targets[t].logprobs), sizeof(s.targets[t].logprobs));
            ifs.read(reinterpret_cast<char*>(&s.targets[t].tail_log_mass), sizeof(float));
        }
    }
    return ifs.good();
}

TopKLogitTarget extract_top64_target(const float* logits, int vocab_size) {
    TopKLogitTarget out{};
    if (vocab_size <= 0) return out;
    constexpr int K = TopKLogitTarget::TOP_K;

    // 1. Exact log-sum-exp in FP64
    float max_l = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
    }
    double lse = static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-300));

    // 2. Maintain min-heap of top K logit indices in O(V log K)
    int k_eff = std::min(K, vocab_size);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(k_eff + 1);
    for (int i = 0; i < vocab_size; ++i) {
        float v = logits[i];
        if (static_cast<int>(top.size()) < k_eff) {
            top.push_back({v, i});
            if (static_cast<int>(top.size()) == k_eff) {
                std::make_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            }
        } else if (v > top.front().first) {
            std::pop_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    double top_mass = 0.0;
    for (int j = 0; j < K; ++j) {
        if (j < k_eff) {
            out.ids[j] = top[j].second;
            double lp = static_cast<double>(top[j].first) - lse;
            out.logprobs[j] = static_cast<float>(lp);
            top_mass += std::exp(lp);
        } else {
            out.ids[j] = 0;
            out.logprobs[j] = -30.0f;
        }
    }
    double tail = std::max(1e-12, 1.0 - top_mass);
    out.tail_log_mass = static_cast<float>(std::log(tail));
    return out;
}

double compute_top64_kl(const float* student_logits, int vocab_size,
                        const TopKLogitTarget& target, float reverse_weight) {
    if (vocab_size <= 0) return 0.0;
    float max_l = student_logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (student_logits[i] > max_l) max_l = student_logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        sum_exp += std::exp(static_cast<double>(student_logits[i] - max_l));
    }
    double lse = static_cast<double>(max_l) + std::log(std::max(sum_exp, 1e-300));

    double kl_fwd = 0.0, kl_rev = 0.0;
    double ps_top_sum = 0.0;
    for (int j = 0; j < TopKLogitTarget::TOP_K; ++j) {
        int32_t id = target.ids[j];
        if (id < 0 || id >= vocab_size) continue;
        double lt = static_cast<double>(target.logprobs[j]);
        double pt = std::exp(lt);
        double ls = static_cast<double>(student_logits[id]) - lse;
        double ps = std::exp(ls);
        ps_top_sum += ps;
        kl_fwd += pt * (lt - ls);
        if (reverse_weight > 0.0f) kl_rev += ps * (ls - lt);
    }
    double pt_tail = std::exp(static_cast<double>(target.tail_log_mass));
    double ps_tail = std::max(1e-12, 1.0 - ps_top_sum);
    double ls_tail = std::log(ps_tail);
    kl_fwd += pt_tail * (static_cast<double>(target.tail_log_mass) - ls_tail);
    if (reverse_weight > 0.0f) {
        kl_rev += ps_tail * (ls_tail - static_cast<double>(target.tail_log_mass));
    }
    double kl = (1.0 - static_cast<double>(reverse_weight)) * std::max(0.0, kl_fwd) +
                static_cast<double>(reverse_weight) * std::max(0.0, kl_rev);
    return kl;
}

} // namespace roq
