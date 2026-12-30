// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/deepseek_v4_config.h"
#include "roq/deepseek_v4_kernels.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace roq;

#define CHK(call) do { \
    hipError_t e = (call); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
        return 1; \
    } \
} while(0)

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na == 0 && nb == 0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main() {
    printf("=== DeepSeek-V4.1-Flash (gfx1201) Kernel Verification ===\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 0.5f);

    // ------------------------------------------------------------------
    // [1] mHC Mixes + 20-iter Sinkhorn + hc_pre + hc_post
    // ------------------------------------------------------------------
    {
        const int T = 4, H = 256, hc = 4, mix_hc = 24, hc_dim = hc * H;
        const float norm_eps = 1e-20f, hc_eps = 1e-6f;
        std::vector<float> h_x(T * hc_dim), h_fn(mix_hc * hc_dim), h_scale(3), h_base(mix_hc), h_sub(T * H), h_nw(H);
        for (auto& v : h_x) v = norm(rng);
        for (auto& v : h_fn) v = norm(rng) * 0.05f;
        for (auto& v : h_scale) v = 0.25f + 0.1f * norm(rng);
        for (auto& v : h_base) v = norm(rng) * 0.3f;
        for (auto& v : h_sub) v = norm(rng);
        for (auto& v : h_nw) v = 1.0f + 0.1f * norm(rng);

        // CPU reference
        std::vector<float> ref_pre(T * hc), ref_post(T * hc), ref_comb(T * hc * hc);
        std::vector<float> ref_hc_pre(T * H), ref_hc_post(T * hc_dim);
        for (int t = 0; t < T; ++t) {
            double sq = 0;
            for (int k = 0; k < hc_dim; ++k) sq += double(h_x[t * hc_dim + k]) * h_x[t * hc_dim + k];
            double rstd = 1.0 / std::sqrt(sq / hc_dim + norm_eps);
            std::vector<double> m(mix_hc, 0.0);
            for (int i = 0; i < mix_hc; ++i) {
                double s = 0;
                for (int k = 0; k < hc_dim; ++k) s += double(h_x[t * hc_dim + k]) * h_fn[i * hc_dim + k];
                m[i] = s * rstd;
            }
            for (int j = 0; j < hc; ++j) {
                ref_pre[t * hc + j]  = float(1.0 / (1.0 + std::exp(-(m[j] * h_scale[0] + h_base[j]))) + hc_eps);
                ref_post[t * hc + j] = float(2.0 / (1.0 + std::exp(-(m[hc + j] * h_scale[1] + h_base[hc + j]))));
            }
            double C[4][4];
            for (int j = 0; j < hc; ++j) {
                double rmax = -1e30;
                for (int k = 0; k < hc; ++k) {
                    C[j][k] = m[2 * hc + j * hc + k] * h_scale[2] + h_base[2 * hc + j * hc + k];
                    rmax = std::max(rmax, C[j][k]);
                }
                double rsum = 0;
                for (int k = 0; k < hc; ++k) { C[j][k] = std::exp(C[j][k] - rmax); rsum += C[j][k]; }
                for (int k = 0; k < hc; ++k) C[j][k] = C[j][k] / rsum + hc_eps;
            }
            for (int k = 0; k < hc; ++k) {
                double cs = 0; for (int j = 0; j < hc; ++j) cs += C[j][k];
                for (int j = 0; j < hc; ++j) C[j][k] /= (cs + hc_eps);
            }
            for (int it = 1; it < 20; ++it) {
                for (int j = 0; j < hc; ++j) {
                    double rs = 0; for (int k = 0; k < hc; ++k) rs += C[j][k];
                    for (int k = 0; k < hc; ++k) C[j][k] /= (rs + hc_eps);
                }
                for (int k = 0; k < hc; ++k) {
                    double cs = 0; for (int j = 0; j < hc; ++j) cs += C[j][k];
                    for (int j = 0; j < hc; ++j) C[j][k] /= (cs + hc_eps);
                }
            }
            for (int j = 0; j < hc; ++j)
                for (int k = 0; k < hc; ++k)
                    ref_comb[(t * hc + j) * hc + k] = float(C[j][k]);

            // hc_pre + RMSNorm
            double sq_p = 0;
            for (int d = 0; d < H; ++d) {
                double acc = 0;
                for (int j = 0; j < hc; ++j) acc += ref_pre[t * hc + j] * h_x[t * hc_dim + j * H + d];
                ref_hc_pre[t * H + d] = float(acc);
                sq_p += acc * acc;
            }
            double rstd_p = 1.0 / std::sqrt(sq_p / H + norm_eps);
            for (int d = 0; d < H; ++d) ref_hc_pre[t * H + d] = float(ref_hc_pre[t * H + d] * rstd_p * h_nw[d]);

            // hc_post: y[j, d] = post[j] * sub[d] + sum_k comb[k, j] * res[k, d]
            for (int j = 0; j < hc; ++j) {
                for (int d = 0; d < H; ++d) {
                    double acc = double(ref_post[t * hc + j]) * h_sub[t * H + d];
                    for (int k = 0; k < hc; ++k) acc += C[k][j] * h_x[t * hc_dim + k * H + d];
                    ref_hc_post[t * hc_dim + j * H + d] = float(acc);
                }
            }
        }

        float *d_x, *d_fn, *d_sc, *d_bs, *d_pre, *d_post, *d_comb, *d_sub, *d_nw, *d_out_pre, *d_out_post;
        CHK(hipMalloc(&d_x, h_x.size() * 4));
        CHK(hipMalloc(&d_fn, h_fn.size() * 4));
        CHK(hipMalloc(&d_sc, 12));
        CHK(hipMalloc(&d_bs, mix_hc * 4));
        CHK(hipMalloc(&d_pre, T * hc * 4));
        CHK(hipMalloc(&d_post, T * hc * 4));
        CHK(hipMalloc(&d_comb, T * hc * hc * 4));
        CHK(hipMalloc(&d_sub, h_sub.size() * 4));
        CHK(hipMalloc(&d_nw, H * 4));
        CHK(hipMalloc(&d_out_pre, T * H * 4));
        CHK(hipMalloc(&d_out_post, T * hc_dim * 4));

        CHK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_fn, h_fn.data(), h_fn.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sc, h_scale.data(), 12, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_bs, h_base.data(), mix_hc * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sub, h_sub.data(), h_sub.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_nw, h_nw.data(), H * 4, hipMemcpyHostToDevice));

        launch_dsv4_hc_mixes_sinkhorn(d_x, d_fn, d_sc, d_bs, d_pre, d_post, d_comb, T, H, hc, 20, norm_eps, hc_eps, nullptr);
        launch_dsv4_hc_pre(d_x, d_pre, d_nw, d_out_pre, T, H, hc, norm_eps, nullptr);
        launch_dsv4_hc_post(d_sub, d_x, d_post, d_comb, d_out_post, T, H, hc, nullptr);
        CHK(hipDeviceSynchronize());

        std::vector<float> got_comb(T * hc * hc), got_pre_out(T * H), got_post_out(T * hc_dim);
        CHK(hipMemcpy(got_comb.data(), d_comb, got_comb.size() * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(got_pre_out.data(), d_out_pre, got_pre_out.size() * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(got_post_out.data(), d_out_post, got_post_out.size() * 4, hipMemcpyDeviceToHost));

        float err_c = max_abs_err(got_comb, ref_comb);
        float err_p = max_abs_err(got_pre_out, ref_hc_pre);
        float err_o = max_abs_err(got_post_out, ref_hc_post);
        printf("[1] mHC Sinkhorn+Pre+Post: comb_err=%.2e pre_err=%.2e post_err=%.2e -> %s\n",
               err_c, err_p, err_o, (err_c < 1e-5f && err_p < 1e-5f && err_o < 1e-5f) ? "PASS" : "FAIL");
        if (!(err_c < 1e-5f && err_p < 1e-5f && err_o < 1e-5f)) return 1;

        (void)hipFree(d_x); (void)hipFree(d_fn); (void)hipFree(d_sc); (void)hipFree(d_bs);
        (void)hipFree(d_pre); (void)hipFree(d_post); (void)hipFree(d_comb);
        (void)hipFree(d_sub); (void)hipFree(d_nw); (void)hipFree(d_out_pre); (void)hipFree(d_out_post);
    }

    // ------------------------------------------------------------------
    // [2] Engram Gated Residual Addition
    // ------------------------------------------------------------------
    {
        const int T = 3, H = 512, hc = 4;
        std::vector<float> h_x(T * hc * H), h_kv(T * (hc + 1) * H), h_qw(hc * H), h_kw(hc * H);
        for (auto& v : h_x) v = norm(rng);
        for (auto& v : h_kv) v = norm(rng);
        for (auto& v : h_qw) v = 1.0f + 0.2f * norm(rng);
        for (auto& v : h_kw) v = 1.0f + 0.2f * norm(rng);

        std::vector<float> ref = h_x;
        for (int t = 0; t < T; ++t) {
            const float* val = &h_kv[t * (hc + 1) * H + hc * H];
            for (int j = 0; j < hc; ++j) {
                float* hr = &ref[(t * hc + j) * H];
                const float* kr = &h_kv[t * (hc + 1) * H + j * H];
                double hs = 0, ks = 0, dot = 0;
                for (int d = 0; d < H; ++d) {
                    hs += double(hr[d]) * hr[d];
                    ks += double(kr[d]) * kr[d];
                    dot += double(hr[d]) * h_qw[j * H + d] * h_kw[j * H + d] * kr[d];
                }
                double nd = dot / std::sqrt(hs / H + 1e-20) / std::sqrt(ks / H + 1e-20) / std::sqrt(double(H));
                double mag = std::sqrt(std::max(std::abs(nd), 1e-6));
                double g = 1.0 / (1.0 + std::exp(-std::copysign(mag, nd)));
                for (int d = 0; d < H; ++d) hr[d] = float(hr[d] + g * val[d]);
            }
        }

        float *d_x, *d_kv, *d_qw, *d_kw;
        CHK(hipMalloc(&d_x, h_x.size() * 4));
        CHK(hipMalloc(&d_kv, h_kv.size() * 4));
        CHK(hipMalloc(&d_qw, h_qw.size() * 4));
        CHK(hipMalloc(&d_kw, h_kw.size() * 4));
        CHK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_qw, h_qw.data(), h_qw.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_kw, h_kw.data(), h_kw.size() * 4, hipMemcpyHostToDevice));

        launch_dsv4_engram_gate_add(d_x, d_kv, d_qw, d_kw, T, H, hc, 1e-20f, nullptr);
        CHK(hipDeviceSynchronize());
        std::vector<float> got(h_x.size());
        CHK(hipMemcpy(got.data(), d_x, got.size() * 4, hipMemcpyDeviceToHost));
        float err = max_abs_err(got, ref);
        printf("[2] Engram Gate Add: max_err=%.2e -> %s\n", err, err < 1e-5f ? "PASS" : "FAIL");
        if (!(err < 1e-5f)) return 1;
        (void)hipFree(d_x); (void)hipFree(d_kv); (void)hipFree(d_qw); (void)hipFree(d_kw);
    }

    // ------------------------------------------------------------------
    // [3] Partial RoPE (Forward + Inverse Round-Trip) + YaRN Table
    // ------------------------------------------------------------------
    {
        std::vector<float> h_cos, h_sin;
        build_dsv4_rope_tables(64, 512, 65536, 160000.0f, 16.0f, 32.0f, 1.0f, h_cos, h_sin);
        const int T = 8, H = 16, D = 512;
        std::vector<float> h_x(T * H * D);
        for (auto& v : h_x) v = norm(rng);

        float *d_x, *d_cos, *d_sin;
        CHK(hipMalloc(&d_x, h_x.size() * 4));
        CHK(hipMalloc(&d_cos, h_cos.size() * 4));
        CHK(hipMalloc(&d_sin, h_sin.size() * 4));
        CHK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice));

        launch_dsv4_rope_partial(d_x, d_cos, d_sin, T, H, D, 64, 17, 1, false, nullptr);
        launch_dsv4_rope_partial(d_x, d_cos, d_sin, T, H, D, 64, 17, 1, true, nullptr);
        CHK(hipDeviceSynchronize());
        std::vector<float> got(h_x.size());
        CHK(hipMemcpy(got.data(), d_x, got.size() * 4, hipMemcpyDeviceToHost));
        float err = max_abs_err(got, h_x);
        printf("[3] Partial RoPE (YaRN fwd+inv): max_err=%.2e -> %s\n", err, err < 1e-5f ? "PASS" : "FAIL");
        if (!(err < 1e-5f)) return 1;
        (void)hipFree(d_x); (void)hipFree(d_cos); (void)hipFree(d_sin);
    }

    // ------------------------------------------------------------------
    // [4] Ratio-2 Compressor (Prefill + Stateful Decode Parity!)
    // ------------------------------------------------------------------
    {
        const int T_all = 7, D = 512;
        std::vector<float> h_kv(T_all * D), h_sc(T_all * D), h_nw(D);
        for (auto& v : h_kv) v = norm(rng);
        for (auto& v : h_sc) v = norm(rng);
        for (auto& v : h_nw) v = 1.0f + 0.1f * norm(rng);

        // Run A: single prefill of 5 tokens + 2 single-token decode steps (produces 3 latents total!)
        float *d_kv, *d_sc, *d_nw, *d_ks, *d_ss, *d_lat_a, *d_lat_b;
        CHK(hipMalloc(&d_kv, T_all * D * 4));
        CHK(hipMalloc(&d_sc, T_all * D * 4));
        CHK(hipMalloc(&d_nw, D * 4));
        CHK(hipMalloc(&d_ks, 2 * D * 4));
        CHK(hipMalloc(&d_ss, 2 * D * 4));
        CHK(hipMalloc(&d_lat_a, 4 * D * 4));
        CHK(hipMalloc(&d_lat_b, 4 * D * 4));
        CHK(hipMemcpy(d_kv, h_kv.data(), T_all * D * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sc, h_sc.data(), T_all * D * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_nw, h_nw.data(), D * 4, hipMemcpyHostToDevice));

        // Full 7-token chunk -> 3 latents
        launch_dsv4_compressor_ratio2(d_kv, d_sc, d_nw, d_ks, d_ss, d_lat_a, 7, 0, D, 1e-20f, nullptr);
        // Split 5 + 1 + 1 -> 2 + 1 + 0 = 3 latents!
        launch_dsv4_compressor_ratio2(d_kv, d_sc, d_nw, d_ks, d_ss, d_lat_b, 5, 0, D, 1e-20f, nullptr);
        launch_dsv4_compressor_ratio2(d_kv + 5 * D, d_sc + 5 * D, d_nw, d_ks, d_ss, d_lat_b + 2 * D, 1, 5, D, 1e-20f, nullptr);
        launch_dsv4_compressor_ratio2(d_kv + 6 * D, d_sc + 6 * D, d_nw, d_ks, d_ss, d_lat_b + 3 * D, 1, 6, D, 1e-20f, nullptr);
        CHK(hipDeviceSynchronize());

        std::vector<float> lat_a(3 * D), lat_b(3 * D);
        CHK(hipMemcpy(lat_a.data(), d_lat_a, 3 * D * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(lat_b.data(), d_lat_b, 3 * D * 4, hipMemcpyDeviceToHost));
        float err = max_abs_err(lat_a, lat_b);
        printf("[4] Ratio-2 Compressor (7 vs 5+1+1): max_err=%.2e -> %s\n", err, err < 1e-6f ? "PASS" : "FAIL");
        if (!(err < 1e-6f)) return 1;
        (void)hipFree(d_kv); (void)hipFree(d_sc); (void)hipFree(d_nw); (void)hipFree(d_ks); (void)hipFree(d_ss); (void)hipFree(d_lat_a); (void)hipFree(d_lat_b);
    }

    // ------------------------------------------------------------------
    // [5] Indexer Radix Top-K + 2-Level Candidate Blocks (N = 65536!)
    // ------------------------------------------------------------------
    {
        const int T = 2, N = 65536, topk = 512, blk_sz = 8, topk_blks = 2048;
        std::vector<float> h_sc(T * N);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < N; ++c) h_sc[t * N + c] = norm(rng) * 10.0f;
        }
        // CPU exact top-512 for token 1 (all N visible when start_pos = N-2, ratio=1)
        std::vector<int> idx_cpu(N);
        std::iota(idx_cpu.begin(), idx_cpu.end(), 0);
        std::partial_sort(idx_cpu.begin(), idx_cpu.begin() + topk, idx_cpu.end(),
                          [&](int a, int b) { return h_sc[N + a] > h_sc[N + b]; });
        idx_cpu.resize(topk);
        std::sort(idx_cpu.begin(), idx_cpu.end());

        float* d_sc; uint8_t* d_cand; int32_t* d_topk;
        CHK(hipMalloc(&d_sc, T * N * 4));
        CHK(hipMalloc(&d_cand, T * N));
        CHK(hipMalloc(&d_topk, T * topk * 4));
        CHK(hipMemcpy(d_sc, h_sc.data(), T * N * 4, hipMemcpyHostToDevice));

        launch_dsv4_indexer_select(d_sc, d_cand, d_topk, T, N - 2, 1, N, topk, true, false, topk_blks, blk_sz, nullptr);
        CHK(hipDeviceSynchronize());

        std::vector<int32_t> got_topk(T * topk);
        std::vector<uint8_t> got_cand(T * N);
        CHK(hipMemcpy(got_topk.data(), d_topk, T * topk * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(got_cand.data(), d_cand, T * N, hipMemcpyDeviceToHost));

        int match = 0;
        for (int i = 0; i < topk; ++i) {
            if (got_topk[topk + i] == idx_cpu[i]) ++match;
        }
        int cand_active = 0;
        for (int c = 0; c < N; ++c) cand_active += got_cand[N + c];
        bool last_pinned = (got_cand[N + N - 1] == 1);
        printf("[5] Indexer Radix Top-512 & L1 Cand (N=65536): topk_exact=%d/%d cand_pos=%d (exp %d) last_pinned=%d -> %s\n",
               match, topk, cand_active, topk_blks * blk_sz, int(last_pinned),
               (match == topk && cand_active == topk_blks * blk_sz && last_pinned) ? "PASS" : "FAIL");
        if (!(match == topk && cand_active == topk_blks * blk_sz && last_pinned)) return 1;
        (void)hipFree(d_sc); (void)hipFree(d_cand); (void)hipFree(d_topk);
    }

    // ------------------------------------------------------------------
    // [6] Unified CSA2 Sparse Attention (Window FP8 + Compressed FP4 + attn_sink + InvRoPE)
    // ------------------------------------------------------------------
    {
        const int T = 4, H = 8, D = 512, win = 128, n_comp = 10, topk = 6;
        std::vector<float> h_cos, h_sin;
        build_dsv4_rope_tables(64, 64, 65536, 160000.0f, 16.0f, 32.0f, 1.0f, h_cos, h_sin);

        std::vector<float> h_q(T * H * D), h_wkv(T * D), h_ckv(n_comp * D), h_sink(H);
        for (auto& v : h_q) v = norm(rng) * 0.5f;
        for (auto& v : h_wkv) v = norm(rng) * 0.5f;
        for (auto& v : h_ckv) v = norm(rng) * 0.5f;
        for (auto& v : h_sink) v = norm(rng);
        std::vector<int32_t> h_topk(T * topk, -1);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 4; ++k) h_topk[t * topk + k] = k;
        }

        // CPU reference (against continuous FP32 KV -> cosine should be >0.992 after FP8/FP4 quant)
        float scale = 1.0f / std::sqrt(float(D));
        std::vector<float> ref_o(T * H * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                const float* qr = &h_q[(t * H + h) * D];
                std::vector<const float*> kvs;
                for (int wp = 0; wp <= t; ++wp) kvs.push_back(&h_wkv[wp * D]);
                for (int k = 0; k < 4; ++k) kvs.push_back(&h_ckv[k * D]);
                std::vector<double> sc(kvs.size());
                double mx = -1e30;
                for (size_t i = 0; i < kvs.size(); ++i) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d) dot += double(qr[d]) * kvs[i][d];
                    sc[i] = dot * scale;
                    mx = std::max(mx, sc[i]);
                }
                double se = std::exp(double(h_sink[h]) - mx);
                std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < kvs.size(); ++i) {
                    double p = std::exp(sc[i] - mx);
                    se += p;
                    for (int d = 0; d < D; ++d) acc[d] += p * kvs[i][d];
                }
                float* orow = &ref_o[(t * H + h) * D];
                for (int d = 0; d < D; ++d) orow[d] = float(acc[d] / se);
                // Inverse RoPE on last 64 dims at pos = t
                for (int p = 0; p < 32; ++p) {
                    int b = D - 64 + 2 * p;
                    float c = h_cos[t * 32 + p], s = -h_sin[t * 32 + p];
                    float x0 = orow[b], x1 = orow[b + 1];
                    orow[b]     = x0 * c - x1 * s;
                    orow[b + 1] = x0 * s + x1 * c;
                }
            }
        }

        Dsv4WindowKVCache wcache{};
        wcache.window_size = win; wcache.head_dim = D;
        CHK(hipMalloc(&wcache.d_fp8, win * D));
        CHK(hipMalloc(&wcache.d_scale, win * (D / 32)));
        Dsv4CompressKVCache ccache{};
        ccache.capacity = n_comp; ccache.head_dim = D;
        CHK(hipMalloc(&ccache.d_fp4, n_comp * (D / 2)));
        CHK(hipMalloc(&ccache.d_scale, n_comp * (D / 16)));

        float *d_q, *d_wkv, *d_ckv, *d_sink, *d_cos, *d_sin, *d_out;
        uint8_t *d_cfp8, *d_csc; int32_t* d_topk;
        CHK(hipMalloc(&d_q, h_q.size() * 4));
        CHK(hipMalloc(&d_wkv, h_wkv.size() * 4));
        CHK(hipMalloc(&d_ckv, h_ckv.size() * 4));
        CHK(hipMalloc(&d_sink, H * 4));
        CHK(hipMalloc(&d_cos, h_cos.size() * 4));
        CHK(hipMalloc(&d_sin, h_sin.size() * 4));
        CHK(hipMalloc(&d_out, h_q.size() * 4));
        CHK(hipMalloc(&d_cfp8, T * D));
        CHK(hipMalloc(&d_csc, T * (D / 32)));
        CHK(hipMalloc(&d_topk, T * topk * 4));

        CHK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_wkv, h_wkv.data(), h_wkv.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_ckv, h_ckv.data(), h_ckv.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sink, h_sink.data(), H * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_cos, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_topk, h_topk.data(), T * topk * 4, hipMemcpyHostToDevice));

        launch_dsv4_window_kv_pack(d_wkv, wcache, d_cfp8, d_csc, T, 0, nullptr);
        launch_dsv4_compress_kv_pack(d_ckv, ccache, n_comp, 0, nullptr);
        launch_dsv4_csa2_sparse_attn(d_q, d_sink, wcache, d_cfp8, d_csc, &ccache, d_topk, topk,
                                     d_cos, d_sin, d_out, T, 0, H, D, 64, scale, nullptr);
        CHK(hipDeviceSynchronize());

        std::vector<float> got_o(h_q.size());
        CHK(hipMemcpy(got_o.data(), d_out, got_o.size() * 4, hipMemcpyDeviceToHost));
        double cos_s = cosine_sim(got_o, ref_o);
        printf("[6] CSA2 Sparse Attn (FP8 win + FP4 comp + sink + InvRoPE): cos=%.6f -> %s\n",
               cos_s, cos_s > 0.990 ? "PASS" : "FAIL");
        if (!(cos_s > 0.990)) return 1;

        (void)hipFree(wcache.d_fp8); (void)hipFree(wcache.d_scale); (void)hipFree(ccache.d_fp4); (void)hipFree(ccache.d_scale);
        (void)hipFree(d_q); (void)hipFree(d_wkv); (void)hipFree(d_ckv); (void)hipFree(d_sink);
        (void)hipFree(d_cos); (void)hipFree(d_sin); (void)hipFree(d_out); (void)hipFree(d_cfp8); (void)hipFree(d_csc); (void)hipFree(d_topk);
    }

    // ------------------------------------------------------------------
    // [7] Router Gate (sqrt(softplus) + biased top-6 + unbiased norm * 1.5)
    // ------------------------------------------------------------------
    {
        const int T = 4, H = 512, E = 384, K = 6;
        std::vector<float> h_x(T * H), h_w(E * H), h_bias(E);
        std::vector<uint16_t> h_w_bf16(E * H);
        for (auto& v : h_x) v = norm(rng) * 0.2f;
        for (int i = 0; i < E * H; ++i) {
            h_w_bf16[i] = f32_to_bf16_host(norm(rng) * 0.2f);
            h_w[i] = bf16_to_f32_host(h_w_bf16[i]);
        }
        for (auto& v : h_bias) v = norm(rng) * 0.5f;

        std::vector<int32_t> ref_ids(T * K);
        std::vector<float> ref_w(T * K);
        for (int t = 0; t < T; ++t) {
            std::vector<float> sc(E), sel(E);
            for (int e = 0; e < E; ++e) {
                double dot = 0;
                for (int k = 0; k < H; ++k) dot += double(h_x[t * H + k]) * h_w[e * H + k];
                double sp = (dot > 20.0) ? dot : std::log1p(std::exp(dot));
                sc[e] = float(std::sqrt(sp));
                sel[e] = sc[e] + h_bias[e];
            }
            std::vector<int> ord(E); std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) { return sel[a] > sel[b]; });
            double sum = 0;
            for (int k = 0; k < K; ++k) { ref_ids[t * K + k] = ord[k]; sum += sc[ord[k]]; }
            for (int k = 0; k < K; ++k) ref_w[t * K + k] = float(sc[ord[k]] / (sum + 1e-20) * 1.5);
        }

        float *d_x, *d_bias, *d_tw; uint16_t* d_w; int32_t* d_ti;
        CHK(hipMalloc(&d_x, T * H * 4));
        CHK(hipMalloc(&d_w, E * H * 2));
        CHK(hipMalloc(&d_bias, E * 4));
        CHK(hipMalloc(&d_ti, T * K * 4));
        CHK(hipMalloc(&d_tw, T * K * 4));
        CHK(hipMemcpy(d_x, h_x.data(), T * H * 4, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_w, h_w_bf16.data(), E * H * 2, hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_bias, h_bias.data(), E * 4, hipMemcpyHostToDevice));

        launch_dsv4_router_gate(d_x, d_w, Codec::BF16, d_bias, d_ti, d_tw, T, H, E, K, 1.0f, 1.5f, 0, nullptr);
        CHK(hipDeviceSynchronize());

        std::vector<int32_t> got_ids(T * K);
        std::vector<float> got_w(T * K);
        CHK(hipMemcpy(got_ids.data(), d_ti, T * K * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(got_w.data(), d_tw, T * K * 4, hipMemcpyDeviceToHost));
        bool id_ok = (got_ids == ref_ids);
        float w_err = max_abs_err(got_w, ref_w);
        printf("[7] Router sqrt(softplus) top-6: ids_exact=%s w_err=%.2e -> %s\n",
               id_ok ? "YES" : "NO", w_err, (id_ok && w_err < 1e-5f) ? "PASS" : "FAIL");
        if (!(id_ok && w_err < 1e-5f)) return 1;
        (void)hipFree(d_x); (void)hipFree(d_w); (void)hipFree(d_bias); (void)hipFree(d_ti); (void)hipFree(d_tw);
    }

    // ------------------------------------------------------------------
    // [8] gfx1201 BF16 WMMA Lightning Indexer (T=24 + T=1 d_pos_ptr, 32H, hd=128, comp=256)
    // ------------------------------------------------------------------
    {
        const int T = 24, local_h = 32, hd = 128, comp_len = 256, stride = 512;
        const float w_scale = 1.0f / std::sqrt(float(hd) * 64.0f);
        std::vector<float> h_q(T * local_h * hd), h_w(T * local_h), h_k_raw(comp_len * hd);
        for (auto& v : h_q)     v = norm(rng) * 0.5f;
        for (auto& v : h_w)     v = norm(rng) * 0.4f;
        for (auto& v : h_k_raw) v = norm(rng) * 0.5f;

        Dsv4IndexerKCache ix_cache{};
        ix_cache.capacity = comp_len; ix_cache.head_dim = hd;
        CHK(hipMalloc(&ix_cache.d_fp4,   comp_len * (hd / 2)));
        CHK(hipMalloc(&ix_cache.d_scale, comp_len * (hd / 32)));
        float *d_q, *d_w, *d_kraw, *d_sc, *d_sc_m1;
        int32_t* d_pos;
        CHK(hipMalloc(&d_q,     h_q.size() * 4));
        CHK(hipMalloc(&d_w,     h_w.size() * 4));
        CHK(hipMalloc(&d_kraw,  h_k_raw.size() * 4));
        CHK(hipMalloc(&d_sc,    T * comp_len * 4));
        CHK(hipMalloc(&d_sc_m1, stride * 4));
        CHK(hipMalloc(&d_pos,   4));
        CHK(hipMemcpy(d_q,    h_q.data(),     h_q.size() * 4,     hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_w,    h_w.data(),     h_w.size() * 4,     hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_kraw, h_k_raw.data(), h_k_raw.size() * 4, hipMemcpyHostToDevice));

        launch_dsv4_fp4_act_quant_inplace(d_q, T * local_h, hd, nullptr);
        launch_dsv4_indexer_k_pack(d_kraw, ix_cache, comp_len, 0, nullptr);
        launch_dsv4_indexer_scores(d_q, d_w, ix_cache, d_sc, T, local_h, hd, comp_len, w_scale, nullptr);

        // Also test T=1 with d_pos_ptr + padded score_stride=512 (HIP Graph path!)
        int32_t pos_val = comp_len * 2 - 1; // (pos+1)/2 == comp_len
        CHK(hipMemcpy(d_pos, &pos_val, 4, hipMemcpyHostToDevice));
        launch_dsv4_indexer_scores(d_q, d_w, ix_cache, d_sc_m1, 1, local_h, hd, stride, w_scale, nullptr,
                                   stride, d_pos, 2);
        CHK(hipDeviceSynchronize());

        // Read back FP4-quantized Q & packed K to compute exact CPU reference
        std::vector<float> q_q(h_q.size()), got_sc(T * comp_len), got_m1(stride);
        std::vector<uint8_t> k_fp4(comp_len * (hd / 2)), k_sc(comp_len * (hd / 32));
        CHK(hipMemcpy(q_q.data(),    d_q,              q_q.size() * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(k_fp4.data(),  ix_cache.d_fp4,   k_fp4.size(),   hipMemcpyDeviceToHost));
        CHK(hipMemcpy(k_sc.data(),   ix_cache.d_scale, k_sc.size(),    hipMemcpyDeviceToHost));
        CHK(hipMemcpy(got_sc.data(), d_sc,             got_sc.size() * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(got_m1.data(), d_sc_m1,          got_m1.size() * 4, hipMemcpyDeviceToHost));

        static const float kFp4[16] = {0,0.5f,1,1.5f,2,3,4,6,-0.0f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
        auto ue8 = [](uint8_t u) -> float {
            if (u == 0) return 5.877471754111438e-39f;
            if (u == 255) return 0.0f;
            uint32_t b = uint32_t(u) << 23; float f; std::memcpy(&f, &b, 4); return f;
        };
        std::vector<float> k_deq(comp_len * hd);
        for (int c = 0; c < comp_len; ++c) {
            for (int d = 0; d < hd; ++d) {
                float sc = ue8(k_sc[c * 4 + (d >> 5)]);
                uint8_t by = k_fp4[c * 64 + (d >> 1)];
                k_deq[c * hd + d] = kFp4[(d & 1) ? (by >> 4) : (by & 0xFu)] * sc;
            }
        }
        std::vector<float> ref_sc(T * comp_len, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < comp_len; ++c) {
                double tot = 0.0;
                for (int h = 0; h < local_h; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += double(q_q[(t * local_h + h) * hd + d]) * k_deq[c * hd + d];
                    if (dot > 0.0) tot += dot * double(h_w[t * local_h + h] * w_scale);
                }
                ref_sc[t * comp_len + c] = float(tot);
            }
        }
        float err_pref = max_abs_err(got_sc, ref_sc);
        float err_m1 = 0.0f;
        for (int c = 0; c < comp_len; ++c) err_m1 = std::max(err_m1, std::fabs(got_m1[c] - ref_sc[c]));
        for (int c = comp_len; c < stride; ++c) err_m1 = std::max(err_m1, std::fabs(got_m1[c]));
        printf("[8] WMMA Lightning Indexer (T=24 + T=1 d_pos): pref_err=%.2e m1_err=%.2e -> %s\n",
               err_pref, err_m1, (err_pref < 1e-4f && err_m1 < 1e-4f) ? "PASS" : "FAIL");
        if (!(err_pref < 1e-4f && err_m1 < 1e-4f)) return 1;
        (void)hipFree(ix_cache.d_fp4); (void)hipFree(ix_cache.d_scale);
        (void)hipFree(d_q); (void)hipFree(d_w); (void)hipFree(d_kraw);
        (void)hipFree(d_sc); (void)hipFree(d_sc_m1); (void)hipFree(d_pos);
    }

    // ------------------------------------------------------------------
    // [9] gfx1201 BF16 WMMA CSA2 Prefill (T=24) & Split-K WMMA Decode (T=1, d_pos_ptr, 32H, hd=512)
    // ------------------------------------------------------------------
    {
        const int T = 24, H = 32, D = 512, win = 128, n_comp = 600, topk = 512, pos0 = 200;
        const float scale = 1.0f / std::sqrt(float(D));
        std::vector<float> h_cos, h_sin;
        build_dsv4_rope_tables(64, pos0 + T + 16, 65536, 160000.0f, 16.0f, 32.0f, 1.0f, h_cos, h_sin);

        std::vector<float> h_q(T * H * D), h_wkv((pos0 + T) * D), h_ckv(n_comp * D), h_sink(H);
        for (auto& v : h_q)    v = norm(rng) * 0.4f;
        for (auto& v : h_wkv)  v = norm(rng) * 0.4f;
        for (auto& v : h_ckv)  v = norm(rng) * 0.4f;
        for (auto& v : h_sink) v = norm(rng) * 0.5f;
        std::vector<int32_t> h_topk(T * topk, -1);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 320; ++k) h_topk[t * topk + k] = (k * 3 + t) % n_comp;
        }

        Dsv4WindowKVCache wcache{};
        wcache.window_size = win; wcache.head_dim = D;
        CHK(hipMalloc(&wcache.d_fp8,   win * D));
        CHK(hipMalloc(&wcache.d_scale, win * (D / 32)));
        Dsv4CompressKVCache ccache{};
        ccache.capacity = n_comp; ccache.head_dim = D;
        CHK(hipMalloc(&ccache.d_fp4,   n_comp * (D / 2)));
        CHK(hipMalloc(&ccache.d_scale, n_comp * (D / 16)));

        float *d_q, *d_wkv, *d_ckv, *d_sink, *d_cos, *d_sin, *d_out_wmma, *d_out_sk, *d_split;
        uint8_t *d_cfp8, *d_csc; int32_t *d_topk, *d_pos;
        CHK(hipMalloc(&d_q, h_q.size() * 4));
        CHK(hipMalloc(&d_wkv, h_wkv.size() * 4));
        CHK(hipMalloc(&d_ckv, h_ckv.size() * 4));
        CHK(hipMalloc(&d_sink, H * 4));
        CHK(hipMalloc(&d_cos, h_cos.size() * 4));
        CHK(hipMalloc(&d_sin, h_sin.size() * 4));
        CHK(hipMalloc(&d_out_wmma, h_q.size() * 4));
        CHK(hipMalloc(&d_out_sk,   H * D * 4));
        CHK(hipMalloc(&d_split,    H * 10 * 514 * 4));
        CHK(hipMalloc(&d_cfp8,     T * D));
        CHK(hipMalloc(&d_csc,      T * (D / 32)));
        CHK(hipMalloc(&d_topk,     T * topk * 4));
        CHK(hipMalloc(&d_pos,      4));
        CHK(hipMemcpy(d_q,    h_q.data(),    h_q.size() * 4,    hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_wkv,  h_wkv.data(),  h_wkv.size() * 4,  hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_ckv,  h_ckv.data(),  h_ckv.size() * 4,  hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sink, h_sink.data(), H * 4,             hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_cos,  h_cos.data(),  h_cos.size() * 4,  hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_sin,  h_sin.data(),  h_sin.size() * 4,  hipMemcpyHostToDevice));
        CHK(hipMemcpy(d_topk, h_topk.data(), T * topk * 4,      hipMemcpyHostToDevice));

        // Populate window ring with 0..pos0-1, then chunk pack pos0..pos0+T-1
        launch_dsv4_window_kv_pack(d_wkv, wcache, nullptr, nullptr, pos0, 0, nullptr);
        launch_dsv4_window_kv_pack(d_wkv + static_cast<size_t>(pos0) * D, wcache, d_cfp8, d_csc, T, pos0, nullptr);
        launch_dsv4_compress_kv_pack(d_ckv, ccache, n_comp, 0, nullptr);

        // 1. WMMA Prefill (T=24)
        launch_dsv4_csa2_sparse_attn(d_q, d_sink, wcache, d_cfp8, d_csc, &ccache, d_topk, topk,
                                     d_cos, d_sin, d_out_wmma, T, pos0, H, D, 64, scale, nullptr, topk);
        // 2. Commit token pos0 into window ring, then run Split-K WMMA T=1 with d_pos_ptr at pos0!
        launch_dsv4_window_kv_pack(d_wkv + static_cast<size_t>(pos0) * D, wcache, nullptr, nullptr, 1, pos0, nullptr);
        int32_t p0 = pos0;
        CHK(hipMemcpy(d_pos, &p0, 4, hipMemcpyHostToDevice));
        launch_dsv4_csa2_sparse_attn(d_q, d_sink, wcache, nullptr, nullptr, &ccache, d_topk, topk,
                                     d_cos, d_sin, d_out_sk, 1, 0, H, D, 64, scale, nullptr, topk, d_pos, d_split);
        CHK(hipDeviceSynchronize());

        std::vector<float> o_wmma(h_q.size()), o_sk(H * D);
        CHK(hipMemcpy(o_wmma.data(), d_out_wmma, o_wmma.size() * 4, hipMemcpyDeviceToHost));
        CHK(hipMemcpy(o_sk.data(),   d_out_sk,   o_sk.size() * 4,   hipMemcpyDeviceToHost));

        // Exact FP64 CPU reference on token t=0 (pos=pos0) and t=T-1 (pos=pos0+T-1)
        auto cpu_token = [&](int t) {
            std::vector<float> out_t(H * D, 0.0f);
            int pos = pos0 + t;
            int ws = std::max(0, pos - win + 1);
            for (int h = 0; h < H; ++h) {
                const float* qr = &h_q[(t * H + h) * D];
                std::vector<const float*> kvs;
                for (int wp = ws; wp <= pos; ++wp) kvs.push_back(&h_wkv[wp * D]);
                for (int k = 0; k < topk; ++k) if (h_topk[t * topk + k] >= 0) kvs.push_back(&h_ckv[h_topk[t * topk + k] * D]);
                std::vector<double> sc(kvs.size());
                double mx = h_sink[h];
                for (size_t i = 0; i < kvs.size(); ++i) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d) dot += double(qr[d]) * kvs[i][d];
                    sc[i] = dot * scale;
                    mx = std::max(mx, sc[i]);
                }
                double se = std::exp(double(h_sink[h]) - mx);
                std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < kvs.size(); ++i) {
                    double p = std::exp(sc[i] - mx);
                    se += p;
                    for (int d = 0; d < D; ++d) acc[d] += p * kvs[i][d];
                }
                float* orow = &out_t[h * D];
                for (int d = 0; d < D; ++d) orow[d] = float(acc[d] / se);
                for (int p = 0; p < 32; ++p) {
                    int b = D - 64 + 2 * p;
                    float c = h_cos[pos * 32 + p], s = -h_sin[pos * 32 + p];
                    float x0 = orow[b], x1 = orow[b + 1];
                    orow[b] = x0 * c - x1 * s; orow[b + 1] = x0 * s + x1 * c;
                }
            }
            return out_t;
        };
        auto ref_t0 = cpu_token(0);
        auto ref_tn = cpu_token(T - 1);
        std::vector<float> got_t0(o_wmma.begin(), o_wmma.begin() + H * D);
        std::vector<float> got_tn(o_wmma.begin() + (T - 1) * H * D, o_wmma.end());
        double cos_t0 = cosine_sim(got_t0, ref_t0);
        double cos_tn = cosine_sim(got_tn, ref_tn);
        float  sk_diff = max_abs_err(o_sk, got_t0);
        printf("[9] WMMA CSA2 (32H, hd=512, win=128+topk=320): pref_cos=(%.5f, %.5f) splitk_vs_pref_err=%.2e -> %s\n",
               cos_t0, cos_tn, sk_diff, (cos_t0 > 0.992 && cos_tn > 0.992 && sk_diff < 5e-4f) ? "PASS" : "FAIL");
        if (!(cos_t0 > 0.992 && cos_tn > 0.992 && sk_diff < 5e-4f)) return 1;

        (void)hipFree(wcache.d_fp8); (void)hipFree(wcache.d_scale);
        (void)hipFree(ccache.d_fp4); (void)hipFree(ccache.d_scale);
        (void)hipFree(d_q); (void)hipFree(d_wkv); (void)hipFree(d_ckv); (void)hipFree(d_sink);
        (void)hipFree(d_cos); (void)hipFree(d_sin); (void)hipFree(d_out_wmma); (void)hipFree(d_out_sk);
        (void)hipFree(d_split); (void)hipFree(d_cfp8); (void)hipFree(d_csc); (void)hipFree(d_topk); (void)hipFree(d_pos);
    }

    printf("=== ALL DeepSeek-V4.1 Kernel Tests PASSED! ===\n");
    return 0;
}
