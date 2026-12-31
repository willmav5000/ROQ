// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/ft_codecs.h"
#include "roq/hip_utils.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace roq;

namespace {

// 1. Normative FITQ 1.0 §6.8 Test Vectors (256-value tiles, xorshift32 seed 0x12345678)
bool test_normative_vectors() {
    struct Vec {
        Codec codec;
        uint32_t expected_sum;
        uint32_t expected_check;
    };
    const Vec vecs[] = {
        {Codec::ROQ_FT20, 32953u, 0x0043D88Eu},
        {Codec::ROQ_FT25, 31815u, 0x003F11F1u},
        {Codec::ROQ_FT30, 33981u, 0x0040FF36u},
        {Codec::ROQ_FT35,  5395u, 0x000A6906u},
        {Codec::ROQ_FT40,  7444u, 0x000E8E63u},
        {Codec::ROQ_FT50, 29464u, 0x00395CEAu},
        {Codec::ROQ_FT60, 29236u, 0x0038D490u},
    };
    uint32_t words[48];
    uint32_t x = 0x12345678u;
    for (int i = 0; i < 48; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        words[i] = x;
    }
    bool ok = true;
    for (const auto& v : vecs) {
        uint8_t q[256];
        ft_decode_tile(words, q, v.codec);
        uint32_t sum = 0u, check = 0u;
        for (int p = 0; p < 256; ++p) {
            sum += q[p];
            check += static_cast<uint32_t>(p + 1) * static_cast<uint32_t>(q[p]);
        }
        bool pass = (sum == v.expected_sum && check == v.expected_check);
        printf("  [Vector %-10s] sum=%u (exp %u) check=0x%08X (exp 0x%08X) -> %s\n",
               codec_name(v.codec), sum, v.expected_sum, check, v.expected_check,
               pass ? "PASS" : "FAIL");
        if (!pass) ok = false;
    }
    return ok;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

// 2. Test GPU Beam-Viterbi Gaussian MSE + Speed + Decode/WMMA Parity with 2-Sided FWHT-128!
bool test_gpu_encoder_and_kernels() {
    const int N = 512;
    const int K = 512;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build a realistic weight matrix WITH strong row & col outliers (tests 2-sided FWHT!)
    std::vector<float> W(N * K);
    for (int r = 0; r < N; ++r) {
        float row_gain = (r % 31 == 0) ? 5.0f : 1.0f;
        for (int c = 0; c < K; ++c) {
            float col_gain = (c % 47 == 0) ? 4.0f : 1.0f;
            W[static_cast<size_t>(r) * K + c] = nd(rng) * row_gain * col_gain;
        }
    }

    const int M_big = 72; // tests multi-tile WMMA + tail M (64 + 8)
    std::vector<float> X(M_big * K);
    for (float& v : X) v = nd(rng);

    float* d_X = nullptr;
    float* d_Y = nullptr;
    float* d_Wdec = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_X, X.size() * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_Y, static_cast<size_t>(M_big) * N * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_Wdec, W.size() * sizeof(float)));
    ROQ_HIP_CHECK(hipMemcpy(d_X, X.data(), X.size() * sizeof(float), hipMemcpyHostToDevice));

    struct Case {
        Codec codec;
        double max_rel_mse;
    };
    const Case cases[] = {
        {Codec::ROQ_FT15,   0.145},
        {Codec::ROQ_FT175,  0.110},
        {Codec::ROQ_FT20,   0.075},
        {Codec::ROQ_FT25,   0.045},
        {Codec::ROQ_FT30,   0.025},
        {Codec::ROQ_FT35,   0.012},
        {Codec::ROQ_FT40,   0.0065},
        {Codec::ROQ_FT50,   0.0018},
        {Codec::ROQ_FT60,   0.00050},
        {Codec::ROQ_PLAIN8, 0.00020},
    };

    const uint32_t in_seed = 0x13579BDFu;
    const uint32_t out_seed = ft_out_seed(in_seed);

    bool all_ok = true;
    for (const auto& tc : cases) {
        auto t0 = std::chrono::steady_clock::now();
        auto payload = quantize_matrix_ft_gpu(W.data(), N, K, tc.codec, in_seed, out_seed, 0);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        void* d_pay = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_pay, payload.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_pay, payload.data(), payload.size(), hipMemcpyHostToDevice));

        // Dequantize back to original basis and measure exact relative MSE!
        launch_ft_dequant_to_f32(d_pay, d_Wdec, N, K, tc.codec, in_seed, out_seed, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> Wdec(N * K);
        ROQ_HIP_CHECK(hipMemcpy(Wdec.data(), d_Wdec, Wdec.size() * sizeof(float), hipMemcpyDeviceToHost));
        double err_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            double d = static_cast<double>(Wdec[i]) - W[i];
            err_sq += d * d;
            ref_sq += static_cast<double>(W[i]) * W[i];
        }
        double rel_mse = err_sq / ref_sq;
        double sqnr = -10.0 * std::log10(std::max(rel_mse, 1e-12));

        // Exact FP32 reference Y_ref = X @ Wdec^T
        std::vector<float> Y_ref(M_big * N, 0.0f);
        for (int m = 0; m < M_big; ++m) {
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int c = 0; c < K; ++c) {
                    s += static_cast<double>(X[m * K + c]) * Wdec[r * K + c];
                }
                Y_ref[m * N + r] = static_cast<float>(s);
            }
        }

        // Test 1: GEMV M=1, M=2, M=4 with 2-sided FWHT
        double min_gemv_cos = 1.0;
        for (int M : {1, 2, 4}) {
            ROQ_HIP_CHECK(hipMemset(d_Y, 0, static_cast<size_t>(M) * N * sizeof(float)));
            launch_roq_ft_linear(d_X, d_pay, d_Y, M, N, K, tc.codec, 0, false, in_seed, out_seed, false, 0.0f);
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> Y_gpu(M * N);
            ROQ_HIP_CHECK(hipMemcpy(Y_gpu.data(), d_Y, Y_gpu.size() * sizeof(float), hipMemcpyDeviceToHost));
            std::vector<float> Y_sub(Y_ref.begin(), Y_ref.begin() + M * N);
            min_gemv_cos = std::min(min_gemv_cos, cosine_sim(Y_gpu, Y_sub));
        }

        // Test 2: Zero-LDS INT8 WMMA GEMM M=72 with 2-sided FWHT
        ROQ_HIP_CHECK(hipMemset(d_Y, 0, static_cast<size_t>(M_big) * N * sizeof(float)));
        launch_roq_ft_linear(d_X, d_pay, d_Y, M_big, N, K, tc.codec, 0, false, in_seed, out_seed, false, 0.0f);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> Y_wmma(M_big * N);
        ROQ_HIP_CHECK(hipMemcpy(Y_wmma.data(), d_Y, Y_wmma.size() * sizeof(float), hipMemcpyDeviceToHost));
        double wmma_cos = cosine_sim(Y_wmma, Y_ref);

        // Test 3: Accumulate=true parity
        launch_roq_ft_linear(d_X, d_pay, d_Y, M_big, N, K, tc.codec, 0, true, in_seed, out_seed, false, 0.0f);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> Y_acc(M_big * N);
        ROQ_HIP_CHECK(hipMemcpy(Y_acc.data(), d_Y, Y_acc.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> Y_ref2(Y_ref.size());
        for (size_t i = 0; i < Y_ref.size(); ++i) Y_ref2[i] = 2.0f * Y_ref[i];
        double acc_cos = cosine_sim(Y_acc, Y_ref2);

        bool pass = (rel_mse <= tc.max_rel_mse) && (min_gemv_cos >= 0.9990) &&
                    (wmma_cos >= 0.9990) && (acc_cos >= 0.9990);
        double tiles_s = ((N / 16) * (K / 16)) / (ms * 1e-3);
        printf("  [%-10s] rel_mse=%.5f (SQNR=%.2fdB, lim=%.4f) enc=%.0f t/s | gemv=%.6f wmma=%.6f acc=%.6f -> %s\n",
               codec_name(tc.codec), rel_mse, sqnr, tc.max_rel_mse, tiles_s,
               min_gemv_cos, wmma_cos, acc_cos, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;

        ROQ_HIP_CHECK(hipFree(d_pay));
    }

    // Test 4: Verify BM=128 (IM_COUNT=4) cooperative INT8 WMMA path (M >= 96 && gx*gy128 >= 64)
    {
        const int N4 = 4096, K4 = 512, M4 = 264; // gx=32, gy128=3 -> 96 blocks >= 64 (hits BM=128 + M tail!)
        std::vector<float> W4(static_cast<size_t>(N4) * K4);
        std::vector<float> X4(static_cast<size_t>(M4) * K4);
        for (float& v : W4) v = nd(rng);
        for (float& v : X4) v = nd(rng);
        auto pay4 = quantize_matrix_ft_gpu(W4.data(), N4, K4, Codec::ROQ_FT30, in_seed, out_seed, 0);
        void* d_pay4 = nullptr;
        float *d_X4 = nullptr, *d_Y4 = nullptr, *d_Wdec4 = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_pay4, pay4.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_pay4, pay4.data(), pay4.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_X4, X4.size() * sizeof(float)));
        ROQ_HIP_CHECK(hipMemcpy(d_X4, X4.data(), X4.size() * sizeof(float), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_Y4, static_cast<size_t>(M4) * N4 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_Wdec4, W4.size() * sizeof(float)));
        launch_ft_dequant_to_f32(d_pay4, d_Wdec4, N4, K4, Codec::ROQ_FT30, in_seed, out_seed, 0);
        launch_roq_ft_linear(d_X4, d_pay4, d_Y4, M4, N4, K4, Codec::ROQ_FT30, 0, false, in_seed, out_seed, false, 0.0f);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> Wdec4(W4.size()), Y4(static_cast<size_t>(M4) * N4);
        ROQ_HIP_CHECK(hipMemcpy(Wdec4.data(), d_Wdec4, Wdec4.size() * sizeof(float), hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(Y4.data(), d_Y4, Y4.size() * sizeof(float), hipMemcpyDeviceToHost));
        // Spot-check first 16 rows + tail rows [256..263] against exact FP32 dot
        std::vector<float> ref_sub, got_sub;
        for (int m : {0, 1, 63, 64, 127, 128, 255, 256, 263}) {
            for (int r = 0; r < N4; r += 8) {
                double s = 0.0;
                for (int c = 0; c < K4; ++c) s += static_cast<double>(X4[static_cast<size_t>(m) * K4 + c]) * Wdec4[static_cast<size_t>(r) * K4 + c];
                ref_sub.push_back(static_cast<float>(s));
                got_sub.push_back(Y4[static_cast<size_t>(m) * N4 + r]);
            }
        }
        double bm128_cos = cosine_sim(got_sub, ref_sub);
        bool ok128 = bm128_cos >= 0.9995;
        printf("  [BM=128 WMMA ROQ-FT30 M=%d N=%d K=%d] cos=%.6f -> %s\n", M4, N4, K4, bm128_cos, ok128 ? "PASS" : "FAIL");
        if (!ok128) all_ok = false;
        ROQ_HIP_CHECK(hipFree(d_pay4));
        ROQ_HIP_CHECK(hipFree(d_X4));
        ROQ_HIP_CHECK(hipFree(d_Y4));
        ROQ_HIP_CHECK(hipFree(d_Wdec4));
    }

    ROQ_HIP_CHECK(hipFree(d_X));
    ROQ_HIP_CHECK(hipFree(d_Y));
    ROQ_HIP_CHECK(hipFree(d_Wdec));
    return all_ok;
}

// 3. Test 1-Sided & 2-Sided Block-16 LDLQ + Closed-Form Hessian Row-Scale Refit!
bool test_twosided_ldlq() {
    const int N = 256, K = 256, T = 512;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Construct strongly correlated input activations X[T, K] and output gradients G[T, N]
    std::vector<float> X(T * K), G(T * N), W(N * K);
    std::vector<float> col_scale(K), row_scale(N);
    for (int c = 0; c < K; ++c) col_scale[c] = (c < 32) ? 6.0f : ((c < 64) ? 2.5f : 0.4f);
    for (int r = 0; r < N; ++r) row_scale[r] = ((r & 127) < 16) ? 6.0f : 0.5f;

    // Low-rank correlated structure in X and G
    std::vector<float> z_in(T * 16), z_out(T * 16), b_in(16 * K), b_out(16 * N);
    for (float& v : z_in)  v = nd(rng);
    for (float& v : z_out) v = nd(rng);
    for (float& v : b_in)  v = nd(rng);
    for (float& v : b_out) v = nd(rng);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < K; ++c) {
            float s = 0.25f * nd(rng);
            for (int r = 0; r < 16; ++r) s += z_in[t * 16 + r] * b_in[r * K + c];
            X[t * K + c] = s * col_scale[c];
        }
        for (int r = 0; r < N; ++r) {
            float s = 0.25f * nd(rng);
            for (int k = 0; k < 16; ++k) s += z_out[t * 16 + k] * b_out[k * N + r];
            G[t * N + r] = s * row_scale[r];
        }
    }
    for (float& v : W) v = nd(rng) * 0.05f;

    // Build H_in = (1/T) X^T X and 128x128 block-diagonal H_out = (1/T) sum_t g_t g_t^T
    std::vector<float> H_in(K * K, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j)
                H_in[i * K + j] += X[t * K + i] * X[t * K + j] / T;

    const int n_grp = N / 128;
    std::vector<float> H_out_blk(n_grp * 128 * 128, 0.0f);
    for (int g = 0; g < n_grp; ++g)
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j)
                    H_out_blk[(g * 128 + i) * 128 + j] += G[t * N + g * 128 + i] * G[t * N + g * 128 + j] / T;

    const uint32_t in_seed = 0x2468ACE1u;
    const uint32_t out_seed = ft_out_seed(in_seed);

    auto in_plan  = build_ft_ldlq_in_plan(H_in.data(), K, in_seed, 0.01);
    auto out_plan = build_ft_ldlq_out_plan(H_out_blk.data(), N, out_seed, 0.01);

    // Measure exact Kronecker objective tr(H_out * D * H_in * D^T) and input-only tr(D * H_in * D^T)
    auto eval_loss = [&](const std::vector<uint8_t>& pay, double& loss_in, double& loss_2s) {
        void* d_p = nullptr;
        float* d_wd = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_p, pay.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_wd, W.size() * sizeof(float)));
        ROQ_HIP_CHECK(hipMemcpy(d_p, pay.data(), pay.size(), hipMemcpyHostToDevice));
        launch_ft_dequant_to_f32(d_p, d_wd, N, K, Codec::ROQ_FT25, in_seed, out_seed, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> Wd(N * K);
        ROQ_HIP_CHECK(hipMemcpy(Wd.data(), d_wd, Wd.size() * sizeof(float), hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipFree(d_p));
        ROQ_HIP_CHECK(hipFree(d_wd));

        // D = W - Wd; DH = D @ H_in
        std::vector<double> D(N * K), DH(N * K, 0.0);
        for (int i = 0; i < N * K; ++i) D[i] = static_cast<double>(W[i]) - Wd[i];
        loss_in = 0.0;
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += D[r * K + k] * H_in[k * K + c];
                DH[r * K + c] = s;
                loss_in += s * D[r * K + c];
            }
        }
        // loss_2s = sum_g tr(H_out_g * D_g * H_in * D_g^T) = sum_{g,i,j} H_out_g[i,j] * (DH_g[i] . D_g[j])
        loss_2s = 0.0;
        for (int g = 0; g < n_grp; ++g) {
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    double dot = 0.0;
                    for (int c = 0; c < K; ++c) dot += DH[(g * 128 + i) * K + c] * D[(g * 128 + j) * K + c];
                    loss_2s += H_out_blk[(g * 128 + i) * 128 + j] * dot;
                }
            }
        }
    };

    auto pay_rtn = quantize_matrix_ft_gpu(W.data(), N, K, Codec::ROQ_FT25, in_seed, out_seed, 0);
    auto pay_1s  = quantize_matrix_ft_ldlq_gpu(W.data(), N, K, Codec::ROQ_FT25, in_seed, out_seed, &in_plan, nullptr, 0);
    auto pay_2s  = quantize_matrix_ft_ldlq_gpu(W.data(), N, K, Codec::ROQ_FT25, in_seed, out_seed, &in_plan, &out_plan, 0);

    double in_rtn, two_rtn, in_1s, two_1s, in_2s, two_2s;
    eval_loss(pay_rtn, in_rtn, two_rtn);
    eval_loss(pay_1s,  in_1s,  two_1s);
    eval_loss(pay_2s,  in_2s,  two_2s);

    bool ok = (in_1s < in_rtn * 0.70) && (two_2s < two_1s * 0.85) && (two_2s < two_rtn * 0.50);
    printf("  [ROQ-FT25 LDLQ] RTN: in=%.4f 2s=%.4f | 1-Sided LDLQ: in=%.4f (-%.1f%%) 2s=%.4f | 2-Sided LDLQ: 2s=%.4f (-%.1f%% vs RTN, -%.1f%% vs 1S) -> %s\n",
           in_rtn, two_rtn, in_1s, 100.0 * (1.0 - in_1s / in_rtn), two_1s,
           two_2s, 100.0 * (1.0 - two_2s / two_rtn), 100.0 * (1.0 - two_2s / two_1s),
           ok ? "PASS" : "FAIL");
    return ok;
}

// 4. Peak R9700 Bandwidth & INT8 WMMA Throughput Microbenchmark on [6656, 6656]
void bench_gfx1201_roofline() {
    const int N = 6656, K = 6656;
    const int M_pref = 512;
    printf("\n=== AMD Radeon AI PRO R9700 (gfx1201) ROQ-FT Roofline Microbench [N=%d, K=%d] ===\n", N, K);

    float* d_X = nullptr;
    float* d_Y = nullptr;
    int8_t* d_Xi8 = nullptr;
    float* d_Xs = nullptr;
    float* d_Xsum = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_X, static_cast<size_t>(M_pref) * K * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_Y, static_cast<size_t>(M_pref) * N * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_Xi8, static_cast<size_t>(M_pref) * K));
    ROQ_HIP_CHECK(hipMalloc(&d_Xs, static_cast<size_t>(M_pref) * sizeof(float)));
    ROQ_HIP_CHECK(hipMalloc(&d_Xsum, static_cast<size_t>(M_pref) * sizeof(float)));
    ROQ_HIP_CHECK(hipMemset(d_X, 0, static_cast<size_t>(M_pref) * K * sizeof(float)));
    launch_ft_quantize_act_i8(d_X, d_Xi8, d_Xs, d_Xsum, M_pref, K, 0u, false, 0);

    const Codec bcodecs[] = {Codec::ROQ_FT20, Codec::ROQ_FT30, Codec::ROQ_FT40, Codec::ROQ_FT60, Codec::ROQ_PLAIN8};
    for (Codec c : bcodecs) {
        size_t pbytes = matrix_payload_bytes(N, K, c);
        void* d_w = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_w, pbytes));
        ROQ_HIP_CHECK(hipMemset(d_w, 0x3C, pbytes));

        // Warmup + time M=1 Decode (v_dot4_i32_iu8 + fused out_fwht)
        for (int i = 0; i < 10; ++i)
            launch_roq_ft_gemv_i8(d_Xi8, d_Xs, d_Xsum, d_w, d_Y, 1, N, K, c, 0, false, 0x12345u, 0.0f);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t e0, e1;
        ROQ_HIP_CHECK(hipEventCreate(&e0));
        ROQ_HIP_CHECK(hipEventCreate(&e1));
        ROQ_HIP_CHECK(hipEventRecord(e0, 0));
        for (int i = 0; i < 100; ++i)
            launch_roq_ft_gemv_i8(d_Xi8, d_Xs, d_Xsum, d_w, d_Y, 1, N, K, c, 0, false, 0x12345u, 0.0f);
        ROQ_HIP_CHECK(hipEventRecord(e1, 0));
        ROQ_HIP_CHECK(hipEventSynchronize(e1));
        float ms_m1 = 0.0f;
        ROQ_HIP_CHECK(hipEventElapsedTime(&ms_m1, e0, e1));
        double bw_gbs = (static_cast<double>(pbytes) * 100.0) / (ms_m1 * 1e6);

        // Warmup + time M=512 Prefill (Zero-LDS v_wmma_i32_16x16x16_iu8 + fused out_fwht)
        for (int i = 0; i < 5; ++i)
            launch_roq_ft_gemm_wmma_i8(d_Xi8, d_Xs, d_Xsum, d_w, d_Y, M_pref, N, K, c, 0, false, 0x12345u, 0.0f);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        ROQ_HIP_CHECK(hipEventRecord(e0, 0));
        for (int i = 0; i < 30; ++i)
            launch_roq_ft_gemm_wmma_i8(d_Xi8, d_Xs, d_Xsum, d_w, d_Y, M_pref, N, K, c, 0, false, 0x12345u, 0.0f);
        ROQ_HIP_CHECK(hipEventRecord(e1, 0));
        ROQ_HIP_CHECK(hipEventSynchronize(e1));
        float ms_m512 = 0.0f;
        ROQ_HIP_CHECK(hipEventElapsedTime(&ms_m512, e0, e1));
        double tops = (2.0 * M_pref * N * K * 30.0) / (ms_m512 * 1e9);

        printf("  [%-10s] payload=%5.2f MB | M=1 decode: %6.1f GB/s (%.3f ms) | M=512 WMMA: %6.1f TOPS (%.3f ms)\n",
               codec_name(c), pbytes / 1e6, bw_gbs, ms_m1 / 100.0, tops, ms_m512 / 30.0);

        ROQ_HIP_CHECK(hipEventDestroy(e0));
        ROQ_HIP_CHECK(hipEventDestroy(e1));
        ROQ_HIP_CHECK(hipFree(d_w));
    }

    ROQ_HIP_CHECK(hipFree(d_X));
    ROQ_HIP_CHECK(hipFree(d_Y));
    ROQ_HIP_CHECK(hipFree(d_Xi8));
    ROQ_HIP_CHECK(hipFree(d_Xs));
    ROQ_HIP_CHECK(hipFree(d_Xsum));
}

bool test_multiarch_moe_embed_argmax() {
    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    bool all_ok = true;

    // 1. Test launch_ft_embed_lookup (+ inline FWHT-128!)
    {
        const int V = 256, H = 512, T = 4;
        std::vector<float> W(V * H);
        for (float& v : W) v = nd(rng);
        const uint32_t seed = 0x66000007u;
        auto pay = quantize_matrix_ft_gpu(W.data(), V, H, Codec::ROQ_FT40, seed, 0u, 0);
        std::vector<float> W_deq(V * H);
        void* d_w = nullptr; float *d_wd = nullptr, *d_out = nullptr; int32_t* d_tok = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_w, pay.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_w, pay.data(), pay.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_wd, W_deq.size() * 4));
        launch_ft_dequant_to_f32(d_w, d_wd, V, H, Codec::ROQ_FT40, seed, 0u, 0);
        ROQ_HIP_CHECK(hipMemcpy(W_deq.data(), d_wd, W_deq.size() * 4, hipMemcpyDeviceToHost));

        std::vector<int32_t> toks = {0, 17, 127, 255};
        ROQ_HIP_CHECK(hipMalloc(&d_tok, T * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_tok, toks.data(), T * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_out, T * H * 4));
        launch_ft_embed_lookup(d_tok, d_w, Codec::ROQ_FT40, V, d_out, T, H, seed, 0);
        std::vector<float> out_h(T * H);
        ROQ_HIP_CHECK(hipMemcpy(out_h.data(), d_out, out_h.size() * 4, hipMemcpyDeviceToHost));

        double num = 0, da = 0, db = 0;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < H; ++c) {
                double r = W_deq[toks[t] * H + c], o = out_h[t * H + c];
                num += r * o; da += r * r; db += o * o;
            }
        }
        double cos = num / std::sqrt(da * db + 1e-18);
        bool ok = cos > 0.99999;
        printf("  [ROQ-FT Embed + FWHT-128 ] cos=%.6f -> %s\n", cos, ok ? "PASS" : "FAIL");
        all_ok &= ok;
        ROQ_HIP_CHECK(hipFree(d_w)); ROQ_HIP_CHECK(hipFree(d_wd)); ROQ_HIP_CHECK(hipFree(d_out)); ROQ_HIP_CHECK(hipFree(d_tok));
    }

    // 2. Test launch_roq_ft_lm_head_argmax (Batched MT=1..5 single-weight-read + 2-sided RHT + tail!)
    {
        const int V = 320, K = 512, M = 4; // M=4 exercises MTP-3 single-read batched argmax!
        std::vector<float> W(V * K), X(M * K);
        for (float& v : W) v = nd(rng);
        for (float& v : X) v = nd(rng);
        const uint32_t in_s = 0x770011u, out_s = ft_out_seed(in_s);
        auto pay = quantize_matrix_ft_gpu(W.data(), V, K, Codec::ROQ_FT50, in_s, out_s, 0);

        void* d_w = nullptr; float *d_x = nullptr, *d_y = nullptr, *d_y_r2 = nullptr, *d_bv = nullptr, *d_ov = nullptr;
        int32_t *d_bi = nullptr, *d_oi = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_w, pay.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_w, pay.data(), pay.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_x, X.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_x, X.data(), X.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_y, M * V * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_r2, M * V * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_bv, M * 16 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_bi, M * 16 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ov, M * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_oi, M * 4));

        launch_roq_ft_linear(d_x, d_w, d_y, M, V, K, Codec::ROQ_FT50, 0, false, in_s, out_s, false, 0.0f);
        launch_roq_ft_linear(d_x, d_w, d_y_r2, M, V, K, Codec::ROQ_FT50, 0, false, in_s, out_s, false, -16.0f);
        launch_roq_ft_lm_head_argmax(d_x, d_w, Codec::ROQ_FT50, in_s, out_s, M, V, K, d_bv, d_bi, d_ov, d_oi, 0);
        std::vector<float> yh(M * V), yr2(M * V), ov(M); std::vector<int32_t> oi(M);
        ROQ_HIP_CHECK(hipMemcpy(yh.data(), d_y, yh.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(yr2.data(), d_y_r2, yr2.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ov.data(), d_ov, M * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(oi.data(), d_oi, M * 4, hipMemcpyDeviceToHost));
        bool ok = true;
        for (int m = 0; m < M; ++m) {
            int ref_i = 0;
            for (int v = 1; v < V; ++v) if (yh[m * V + v] > yh[m * V + ref_i]) ref_i = v;
            if (oi[m] != ref_i || std::fabs(ov[m] - yh[m * V + ref_i]) > 1e-4f) ok = false;
        }
        bool ok_r2 = true;
        for (size_t i = 0; i < yh.size(); ++i) {
            float ref_r2 = 0.0f;
            if (yh[i] > 0.0f) {
                float t = 16.0f * std::tanh(std::min(yh[i] / 16.0f, 15.0f));
                uint32_t u; std::memcpy(&u, &t, 4); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; std::memcpy(&t, &u, 4);
                float sq = t * t;
                std::memcpy(&u, &sq, 4); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; std::memcpy(&ref_r2, &u, 4);
            }
            if (std::fabs(yr2[i] - ref_r2) > 1e-3f) ok_r2 = false;
        }
        printf("  [ROQ-FT lm_head Argmax   ] exact_match=%s (M=%d batched, V=%d w/ tail) | fused_relu2=%s -> %s\n",
               ok ? "YES" : "NO", M, V, ok_r2 ? "YES" : "NO", (ok && ok_r2) ? "PASS" : "FAIL");
        all_ok &= (ok && ok_r2);
        ROQ_HIP_CHECK(hipFree(d_w)); ROQ_HIP_CHECK(hipFree(d_x)); ROQ_HIP_CHECK(hipFree(d_y)); ROQ_HIP_CHECK(hipFree(d_y_r2));
        ROQ_HIP_CHECK(hipFree(d_bv)); ROQ_HIP_CHECK(hipFree(d_bi)); ROQ_HIP_CHECK(hipFree(d_ov)); ROQ_HIP_CHECK(hipFree(d_oi));
    }

    // 3. Test universal launch_roq_ft_moe_forward across ALL 4 activations (Qwen4, Mistral5, Inkling2, DeepSeek-V4.1!)
    struct MoeCase { const char* name; FtMoeAct act; float p0, p1; };
    const MoeCase cases[4] = {
        {"Qwen4 SWIGLU",           FtMoeAct::SWIGLU,       0.0f,  0.0f},
        {"Mistral5 RELU2_CLAMP",   FtMoeAct::RELU2_CLAMP,  6.0f,  0.0f},
        {"Inkling2 SITU (EP=2)",   FtMoeAct::SITU,        10.0f, 10.0f},
        {"DeepSeek-V4 SWIGLU_CLP", FtMoeAct::SWIGLU_CLAMP,10.0f,  0.0f},
    };
    const int E = 4, K = 256, I = 256, N_out = 256, top_k = 2;
    const uint32_t s1 = 0x55AA11u, s2 = 0x66BB22u;
    const uint32_t o1 = ft_out_seed(s1), o2 = ft_out_seed(s2);
    const int test_Ts[5] = {1, 4, 8, 24, 72}; // T=1 (Split-K GEMV), T=4 (MTP/Batch Dedup), T=8 (T>=6 Grouped WMMA), T=24 (BM=32), T=72 (BM=64)

    for (const auto& tc : cases) {
        const bool dual = (tc.act != FtMoeAct::RELU2_CLAMP);
        const int r1 = dual ? (2 * I) : I;
        const size_t e1_b = matrix_payload_bytes(r1, K, Codec::ROQ_FT40);
        const size_t e2_b = matrix_payload_bytes(N_out, I, Codec::ROQ_FT40);
        std::vector<uint8_t> w1_all(E * e1_b), w2_all(E * e2_b);
        std::vector<std::vector<float>> w1_deq(E), w2_deq(E);

        for (int e = 0; e < E; ++e) {
            std::vector<float> W1(r1 * K), W2(N_out * I);
            for (float& v : W1) v = nd(rng);
            for (float& v : W2) v = nd(rng);
            auto p1 = quantize_matrix_ft_gpu(W1.data(), r1, K, Codec::ROQ_FT40, s1, o1, 0);
            auto p2 = quantize_matrix_ft_gpu(W2.data(), N_out, I, Codec::ROQ_FT40, s2, o2, 0);
            std::memcpy(w1_all.data() + e * e1_b, p1.data(), e1_b);
            std::memcpy(w2_all.data() + e * e2_b, p2.data(), e2_b);
            w1_deq[e].resize(r1 * K); w2_deq[e].resize(N_out * I);
            void* dw = nullptr; float* df = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&dw, std::max(e1_b, e2_b)));
            ROQ_HIP_CHECK(hipMalloc(&df, std::max(r1 * K, N_out * I) * 4));
            ROQ_HIP_CHECK(hipMemcpy(dw, p1.data(), e1_b, hipMemcpyHostToDevice));
            launch_ft_dequant_to_f32(dw, df, r1, K, Codec::ROQ_FT40, s1, o1, 0);
            ROQ_HIP_CHECK(hipMemcpy(w1_deq[e].data(), df, r1 * K * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(dw, p2.data(), e2_b, hipMemcpyHostToDevice));
            launch_ft_dequant_to_f32(dw, df, N_out, I, Codec::ROQ_FT40, s2, o2, 0);
            ROQ_HIP_CHECK(hipMemcpy(w2_deq[e].data(), df, N_out * I * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipFree(dw)); ROQ_HIP_CHECK(hipFree(df));
        }

        void *dw1 = nullptr, *dw2 = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&dw1, w1_all.size())); ROQ_HIP_CHECK(hipMemcpy(dw1, w1_all.data(), w1_all.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&dw2, w2_all.size())); ROQ_HIP_CHECK(hipMemcpy(dw2, w2_all.data(), w2_all.size(), hipMemcpyHostToDevice));

        for (int T : test_Ts) {
            std::vector<float> X(T * K), Wts(T * top_k);
            std::vector<int32_t> Ids(T * top_k);
            for (float& v : X) v = nd(rng);
            for (int t = 0; t < T; ++t) {
                int e0 = (t * 3 + 1) % E;
                int e1 = (e0 + 1 + (t % (E - 1))) % E;
                Ids[t * top_k + 0] = e0;
                Ids[t * top_k + 1] = e1;
                Wts[t * top_k + 0] = 0.35f + 0.3f * static_cast<float>(t % 3) * 0.5f;
                Wts[t * top_k + 1] = 1.0f - Wts[t * top_k + 0];
            }

            // CPU reference
            std::vector<float> y_ref(T * N_out, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    int e = Ids[t * top_k + k];
                    float wt = Wts[t * top_k + k];
                    std::vector<float> act(I, 0.0f);
                    for (int i = 0; i < I; ++i) {
                        float g = 0.0f, u = 0.0f;
                        for (int c = 0; c < K; ++c) {
                            g += w1_deq[e][i * K + c] * X[t * K + c];
                            if (dual) u += w1_deq[e][(I + i) * K + c] * X[t * K + c];
                        }
                        if (tc.act == FtMoeAct::SWIGLU) {
                            act[i] = (g / (1.0f + std::exp(-g))) * u;
                        } else if (tc.act == FtMoeAct::RELU2_CLAMP) {
                            float v = std::min(std::max(0.0f, g), tc.p0);
                            act[i] = v * v;
                        } else if (tc.act == FtMoeAct::SITU) {
                            float gt = tc.p0 * std::tanh(std::clamp(g / tc.p0, -15.0f, 15.0f)) / (1.0f + std::exp(-g));
                            float ut = tc.p1 * std::tanh(std::clamp(u / tc.p1, -15.0f, 15.0f));
                            act[i] = gt * ut;
                        } else {
                            float gc = std::min(g, tc.p0);
                            float uc = std::clamp(u, -tc.p0, tc.p0);
                            act[i] = (gc / (1.0f + std::exp(-gc))) * uc;
                        }
                    }
                    for (int r = 0; r < N_out; ++r) {
                        float s = 0.0f;
                        for (int i = 0; i < I; ++i) s += w2_deq[e][r * I + i] * act[i];
                        y_ref[t * N_out + r] += wt * s;
                    }
                }
            }

            float *dx = nullptr, *dwts = nullptr, *dact = nullptr, *dy = nullptr;
            int32_t* dids = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&dx, X.size() * 4));     ROQ_HIP_CHECK(hipMemcpy(dx, X.data(), X.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&dids, Ids.size() * 4)); ROQ_HIP_CHECK(hipMemcpy(dids, Ids.data(), Ids.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&dwts, Wts.size() * 4)); ROQ_HIP_CHECK(hipMemcpy(dwts, Wts.data(), Wts.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&dact, T * top_k * I * 4));
            ROQ_HIP_CHECK(hipMalloc(&dy, T * N_out * 4));

            launch_roq_ft_moe_forward(dx, dids, dwts, dw1, dw2, Codec::ROQ_FT40, Codec::ROQ_FT40,
                                      s1, o1, s2, o2, dact, dy, T, K, I, N_out, 0, E, top_k,
                                      tc.act, tc.p0, tc.p1, false, 0);
            std::vector<float> y_gpu(T * N_out);
            ROQ_HIP_CHECK(hipMemcpy(y_gpu.data(), dy, y_gpu.size() * 4, hipMemcpyDeviceToHost));
            double num = 0, da = 0, db = 0;
            for (size_t i = 0; i < y_ref.size(); ++i) { num += y_ref[i] * y_gpu[i]; da += y_ref[i] * y_ref[i]; db += y_gpu[i] * y_gpu[i]; }
            double cos = num / std::sqrt(da * db + 1e-18);
            bool ok = cos > 0.9995;
            printf("  [ROQ-FT MoE %-20s T=%2d] cos=%.6f -> %s\n", tc.name, T, cos, ok ? "PASS" : "FAIL");
            all_ok &= ok;
            ROQ_HIP_CHECK(hipFree(dx)); ROQ_HIP_CHECK(hipFree(dids)); ROQ_HIP_CHECK(hipFree(dwts));
            ROQ_HIP_CHECK(hipFree(dact)); ROQ_HIP_CHECK(hipFree(dy));
        }
        ROQ_HIP_CHECK(hipFree(dw1)); ROQ_HIP_CHECK(hipFree(dw2));
    }
    return all_ok;
}

} // namespace

int main() {
    printf("=== ROQ v4 Algebraic Trellis (ROQ-FT*) Test Suite (gfx1201) ===\n");
    printf("[1] Normative FITQ §6.8 Test Vectors:\n");
    bool ok1 = test_normative_vectors();
    printf("\n[2] GPU Beam-Viterbi Encoder + v_dot4_i32_iu8 GEMV + Zero-LDS INT8 WMMA Parity:\n");
    bool ok2 = test_gpu_encoder_and_kernels();
    printf("\n[3] Two-Sided Block-16 LDLQ (H_in + 128x128 H_out Fisher) + Hessian Row-Scale Refit:\n");
    bool ok3 = test_twosided_ldlq();
    printf("\n[4] Multi-Arch ROQ-FT MoE (SwiGLU/ReLU2/SiTU/Clamped-SwiGLU) + Embed + Fused lm_head Argmax:\n");
    bool ok4 = test_multiarch_moe_embed_argmax();
    bench_gfx1201_roofline();
    printf("\n=== Result: %s ===\n", (ok1 && ok2 && ok3 && ok4) ? "ALL PASSED" : "FAILED");
    return (ok1 && ok2 && ok3 && ok4) ? 0 : 1;
}
