// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include "roq/soa_repack.h"
#include "roq/hip_utils.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace roq;

int main() {
    verify_gfx1201_devices(1);
    ROQ_HIP_CHECK(hipSetDevice(0));

    printf("=== ROQ Codec & gfx1201 Kernel Verification ===\n");

    // 1. Test Wave32 FWHT-128 & FWHT-256 exact orthogonality (forward + inverse == identity)
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int R = 16, C = 2048;
        std::vector<float> h_in(R * C), h_out(R * C);
        for (auto& v : h_in) v = nd(rng);

        float *d_a, *d_b, *d_c;
        ROQ_HIP_CHECK(hipMalloc(&d_a, R * C * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b, R * C * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_c, R * C * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_a, h_in.data(), R * C * 4, hipMemcpyHostToDevice));

        launch_fwht128_rademacher(d_a, d_b, R, C, 0x12345678u, false, 0);
        launch_fwht128_rademacher(d_b, d_c, R, C, 0x12345678u, true, 0);
        ROQ_HIP_CHECK(hipMemcpy(h_out.data(), d_c, R * C * 4, hipMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (size_t i = 0; i < h_in.size(); ++i) max_err = std::max(max_err, std::fabs(h_in[i] - h_out[i]));
        printf("[PASS] FWHT-128 Rademacher round-trip max_err = %.2e\n", max_err);
        if (max_err > 1e-5f) return 1;

        launch_fwht256_rademacher(d_a, d_b, R, C, 0x87654321u, false, 0);
        launch_fwht256_rademacher(d_b, d_c, R, C, 0x87654321u, true, 0);
        ROQ_HIP_CHECK(hipMemcpy(h_out.data(), d_c, R * C * 4, hipMemcpyDeviceToHost));
        max_err = 0.0f;
        for (size_t i = 0; i < h_in.size(); ++i) max_err = std::max(max_err, std::fabs(h_in[i] - h_out[i]));
        printf("[PASS] FWHT-256 Rademacher round-trip max_err = %.2e\n", max_err);
        if (max_err > 1e-5f) return 1;

        hipFree(d_a); hipFree(d_b); hipFree(d_c);
    }

    // 2. Build universal Gaussian VQ codebooks & upload to GPU 0
    CodebookBundle host_cb = build_universal_codebooks();
    DeviceCodebooks dev_cb;
    dev_cb.upload(host_cb, 0);

    dev_cb.use_qt_v2 = true;

    // 3. Test all ROQ matrix codecs (including v3 QT175/QT25/QT30, Direct-to-FP8 WMMA, and NVFP4!)
    const int N = 512, K = 2048;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.03f);
    std::vector<float> W(N * K);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            float v = nd(rng);
            // Inject realistic LLM column outliers (15x magnitude in 1% of channels!)
            if ((c % 97) == 0) v *= 15.0f;
            W[r * K + c] = v;
        }
    }

    const Codec codecs[] = {
        Codec::ROQ_FP8M, Codec::ROQ_NVFP4, Codec::ROQ_L4_NF4, Codec::ROQ_L4_INT, Codec::ROQ_L4_VQ,
        Codec::ROQ_L3, Codec::ROQ_QT30, Codec::ROQ_QT25, Codec::ROQ_L2, Codec::ROQ_QT20,
        Codec::ROQ_QT175, Codec::ROQ_QT15, Codec::ROQ_QT125, Codec::ROQ_QT10
    };
    const double min_sqnr[] = {
        30.0, 19.0, 21.0, 18.0, 19.5,
        14.5, 15.0, 12.2, 10.0,  9.5,
         8.0,  6.5,  5.0,  4.0
    };
    constexpr int NUM_CODECS = static_cast<int>(sizeof(codecs) / sizeof(codecs[0]));

    for (int ci = 0; ci < NUM_CODECS; ++ci) {
        Codec c = codecs[ci];
        uint32_t seed = 0x524F5100u + ci;
        auto payload = quantize_matrix_gpu(W.data(), nullptr, N, K, c, seed, dev_cb, 0);
        auto st = evaluate_quant_error_gpu(W.data(), payload.data(), N, K, c, seed, dev_cb, 0);
        double bpw = (8.0 * payload.size()) / (static_cast<double>(N) * K);
        bool ok = !std::isnan(st.mse) && !std::isnan(st.sqnr_db) && (st.sqnr_db >= min_sqnr[ci]);
        printf("[%s] %-10s | %.2f bpw | SQNR = %5.2f dB | MSE = %.3e | max_err = %.4f\n",
               ok ? "PASS" : "FAIL",
               codec_name(c), bpw, st.sqnr_db, st.mse, st.max_abs_err);
        if (!ok) return 2;

        // Also verify WMMA Prefill GEMM (Direct-to-FP8 for QT*) AND M=1 decode GEMV match generic GEMV!
        const int M = 64;
        std::vector<float> X(M * K);
        for (auto& v : X) v = nd(rng) * 10.0f;
        float *d_x, *d_xr, *d_y_gemv, *d_y_wmma, *d_y_m1;
        uint8_t* d_w;
        ROQ_HIP_CHECK(hipMalloc(&d_x, M * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_xr, M * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_gemv, M * N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_wmma, M * N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_m1, N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_w, payload.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_x, X.data(), M * K * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w, payload.data(), payload.size(), hipMemcpyHostToDevice));
        launch_fwht128_rademacher(d_x, d_xr, M, K, seed, false, 0);
        launch_roq_gemv(d_xr, d_w, d_y_gemv, M, N, K, c, dev_cb, 0, false);
        launch_roq_gemv(d_xr, d_w, d_y_m1, 1, N, K, c, dev_cb, 0, false);
        launch_roq_gemm_wmma(d_xr, d_w, d_y_wmma, M, N, K, c, dev_cb, 0, false);

        std::vector<float> yg(M * N), yw(M * N), ym1(N);
        ROQ_HIP_CHECK(hipMemcpy(yg.data(), d_y_gemv, M * N * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(yw.data(), d_y_wmma, M * N * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ym1.data(), d_y_m1, N * 4, hipMemcpyDeviceToHost));
        float max_diff = 0.0f, m1_diff = 0.0f;
        double dot_gw = 0.0, ng = 0.0, nw = 0.0;
        for (int r = 0; r < N; ++r) m1_diff = std::max(m1_diff, std::fabs(yg[r] - ym1[r]));
        for (size_t i = 0; i < yg.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(yg[i] - yw[i]));
            dot_gw += static_cast<double>(yg[i]) * yw[i];
            ng += static_cast<double>(yg[i]) * yg[i];
            nw += static_cast<double>(yw[i]) * yw[i];
        }
        double cos_sim = dot_gw / (std::sqrt(ng * nw) + 1e-12);
        const float tol = (std::getenv("ROQ_NO_FP8_WMMA") != nullptr) ? 5e-2f : 0.25f;
        bool wmma_ok = !std::isnan(max_diff) && (max_diff < tol) && (cos_sim > 0.999) && !std::isnan(m1_diff) && (m1_diff < 5e-2f);
        printf("  -> WMMA vs GEMV (M=%d): max_diff = %.4e | cos = %.6f | M=1 diff = %.4e %s\n",
               M, max_diff, cos_sim, m1_diff, wmma_ok ? "[PASS]" : "[FAIL]");
        hipFree(d_x); hipFree(d_xr); hipFree(d_y_gemv); hipFree(d_y_wmma); hipFree(d_y_m1); hipFree(d_w);
        if (!wmma_ok) return 3;
    }

    // 3b. Verify ROQ_FP8M SoA BK=128 WMMA (M=128) + persistent M=1 / M=3 decode GEMV parity!
    {
        uint32_t seed = 0x524F5100u;
        auto payload_aos = quantize_matrix_gpu(W.data(), nullptr, N, K, Codec::ROQ_FP8M, seed, dev_cb, 0);
        auto payload_soa = payload_aos;
        repack_matrix_aos_to_soa(payload_soa.data(), N, K, Codec::ROQ_FP8M);
        const int M = 128;
        std::vector<float> X(M * K);
        for (auto& v : X) v = nd(rng) * 10.0f;
        float *d_x, *d_xr, *d_y_ref, *d_y_bk128, *d_y_fp8in, *d_y_m1, *d_y_m3, *d_x_sc;
        uint8_t *d_w_aos, *d_w_soa, *d_x_fp8;
        ROQ_HIP_CHECK(hipMalloc(&d_x, M * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_xr, M * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_x_fp8, M * K));
        ROQ_HIP_CHECK(hipMalloc(&d_x_sc, M * (K / 32) * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_ref, M * N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_bk128, M * N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_fp8in, M * N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_m1, N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_m3, 3 * N * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_w_aos, payload_aos.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_w_soa, payload_soa.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_x, X.data(), M * K * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w_aos, payload_aos.data(), payload_aos.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w_soa, payload_soa.data(), payload_soa.size(), hipMemcpyHostToDevice));

        launch_fwht128_rademacher(d_x, d_xr, M, K, seed, false, 0);
        launch_roq_gemv(d_xr, d_w_aos, d_y_ref, M, N, K, Codec::ROQ_FP8M, dev_cb, 0, false);
        launch_roq_gemm_wmma(d_xr, d_w_soa, d_y_bk128, M, N, K, Codec::ROQ_FP8M, dev_cb, 0, false, true);
        launch_fwht128_rademacher_fp8(d_x, d_x_fp8, d_x_sc, M, K, seed, true, 0);
        launch_roq_gemm_wmma_fp8in(d_x_fp8, d_x_sc, d_w_soa, d_y_fp8in, M, N, K, 0, false);
        launch_roq_gemv(d_x, d_w_soa, d_y_m1, 1, N, K, Codec::ROQ_FP8M, dev_cb, 0, false, seed, 0.0f, true);
        launch_roq_gemv(d_x, d_w_soa, d_y_m3, 3, N, K, Codec::ROQ_FP8M, dev_cb, 0, false, seed, 0.0f, true);

        std::vector<float> yref(M * N), ybk(M * N), yfp(M * N), ym1(N), ym3(3 * N);
        ROQ_HIP_CHECK(hipMemcpy(yref.data(), d_y_ref, M * N * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ybk.data(), d_y_bk128, M * N * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(yfp.data(), d_y_fp8in, M * N * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ym1.data(), d_y_m1, N * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ym3.data(), d_y_m3, 3 * N * 4, hipMemcpyDeviceToHost));
        float max_bk = 0.0f, max_fp = 0.0f, max_m1 = 0.0f, max_m3 = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0, dotf = 0.0, nf = 0.0;
        for (size_t i = 0; i < yref.size(); ++i) {
            max_bk = std::max(max_bk, std::fabs(yref[i] - ybk[i]));
            max_fp = std::max(max_fp, std::fabs(yref[i] - yfp[i]));
            dot += static_cast<double>(yref[i]) * ybk[i];
            dotf += static_cast<double>(yref[i]) * yfp[i];
            na += static_cast<double>(yref[i]) * yref[i];
            nb += static_cast<double>(ybk[i]) * ybk[i];
            nf += static_cast<double>(yfp[i]) * yfp[i];
        }
        for (int i = 0; i < N; ++i) max_m1 = std::max(max_m1, std::fabs(yref[i] - ym1[i]));
        for (int i = 0; i < 3 * N; ++i) max_m3 = std::max(max_m3, std::fabs(yref[i] - ym3[i]));
        double cos_bk = dot / (std::sqrt(na * nb) + 1e-12);
        double cos_fp = dotf / (std::sqrt(na * nf) + 1e-12);
        bool ok_soa = !std::isnan(max_bk) && (cos_bk > 0.999) && (max_bk < 0.25f) &&
                      !std::isnan(max_fp) && (cos_fp > 0.999) && (max_fp < 0.25f) &&
                      (max_m1 < 5e-2f) && (max_m3 < 5e-2f);
        printf("[%s] ROQ_FP8M SoA BK=64 WMMA (M=%d) cos=%.6f | FP8-in cos=%.6f max=%.4e | M=1=%.4e | M=3=%.4e\n",
               ok_soa ? "PASS" : "FAIL", M, cos_bk, cos_fp, max_fp, max_m1, max_m3);
        (void)hipFree(d_x); (void)hipFree(d_xr); (void)hipFree(d_x_fp8); (void)hipFree(d_x_sc);
        (void)hipFree(d_y_ref); (void)hipFree(d_y_bk128); (void)hipFree(d_y_fp8in);
        (void)hipFree(d_y_m1); (void)hipFree(d_y_m3); (void)hipFree(d_w_aos); (void)hipFree(d_w_soa);
        if (!ok_soa) return 3;
    }

    // 4. Test ROQ-KV 2/3/4-bit Attention Accuracy vs BF16 KV Cache!
    {
        const int SEQ = 256, QH = 16, KVH = 2, HD = 256;
        std::vector<float> q(SEQ * QH * HD), k(SEQ * KVH * HD), v(SEQ * KVH * HD);
        std::vector<float> qn(HD, 0.0f), kn(HD, 0.0f);
        for (auto& x : q) x = nd(rng) * 10.0f;
        for (auto& x : k) x = nd(rng) * 10.0f;
        for (auto& x : v) x = nd(rng) * 10.0f;

        float *d_q, *d_k, *d_v, *d_qn, *d_kn, *d_out;
        ROQ_HIP_CHECK(hipMalloc(&d_q, q.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_k, k.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_v, v.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qn, HD * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_kn, HD * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out, q.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_k, k.data(), k.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_v, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_qn, qn.data(), HD * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_kn, kn.data(), HD * 4, hipMemcpyHostToDevice));

        auto run_kv = [&](KVCodec kc) -> std::vector<float> {
            ROQ_HIP_CHECK(hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
            RoqKVCacheLayer kv;
            kv.allocate(SEQ, kc, KVH, HD);
            launch_qsa_rope_and_kv_append(d_q, d_k, d_v, d_qn, d_kn, kv, 0, SEQ, QH, KVH, HD, 64, 1e7, 1e-6f, dev_cb, 0);
            launch_qsa_roqkv_attention(d_q, nullptr, kv, nullptr, nullptr, d_out, 0, SEQ, QH, KVH, HD, 4, 512, dev_cb, 0);
            std::vector<float> out(q.size());
            ROQ_HIP_CHECK(hipMemcpy(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost));
            kv.free();
            return out;
        };

        auto ref = run_kv(KVCodec::BF16);
        const KVCodec kcs[] = { KVCodec::FP8, KVCodec::ROQ_KV4, KVCodec::ROQ_KV3, KVCodec::ROQ_KV2 };
        const char* kcn[]   = { "FP8", "ROQ-KV4", "ROQ-KV3+QJL", "ROQ-KV2+QJL" };
        const double kv_min[] = { 0.999, 0.99, 0.98, 0.92 };
        for (int i = 0; i < 4; ++i) {
            auto out = run_kv(kcs[i]);
            double dot = 0, na = 0, nb = 0;
            for (size_t j = 0; j < ref.size(); ++j) {
                dot += ref[j] * out[j];
                na += ref[j] * ref[j];
                nb += out[j] * out[j];
            }
            double cos_sim = dot / std::sqrt(na * nb);
            bool kok = !std::isnan(cos_sim) && cos_sim >= kv_min[i];
            printf("[%s] KV Codec %-12s | Attention Cosine Sim vs BF16 = %.6f\n", kok ? "PASS" : "FAIL", kcn[i], cos_sim);
            if (!kok) return 4;
        }
        hipFree(d_q); hipFree(d_k); hipFree(d_v); hipFree(d_qn); hipFree(d_kn); hipFree(d_out);
    }

    // 5. Phase 2 Test: Step-32 GPTQ Cholesky vs Data-Free Quantization on Correlated Activations!
    {
        const int GM = 256, GN = 256, GK = 512;
        std::vector<float> X(GM * GK), Wg(GN * GK);
        // Generate strongly correlated low-rank + outlier activations X (realistic LLM hidden states!)
        std::vector<float> lat(GM * 32), proj(32 * GK);
        for (auto& v : lat) v = nd(rng) * 20.0f;
        for (auto& v : proj) v = nd(rng) * 10.0f;
        for (int t = 0; t < GM; ++t) {
            for (int c = 0; c < GK; ++c) {
                float s = nd(rng) * 0.5f;
                for (int r = 0; r < 32; ++r) s += lat[t * 32 + r] * proj[r * GK + c];
                if ((c % 31) == 0) s *= 8.0f;
                X[t * GK + c] = s;
            }
        }
        for (auto& v : Wg) v = nd(rng);

        // Compute exact Hessian H = X^T X
        std::vector<float> H(GK * GK, 0.0f);
        for (int t = 0; t < GM; ++t) {
            for (int i = 0; i < GK; ++i) {
                float xi = X[t * GK + i];
                for (int j = 0; j < GK; ++j) H[i * GK + j] += xi * X[t * GK + j];
            }
        }
        uint32_t seed = 0x99887766u;
        GptqPlan plan = build_gptq_plan(H.data(), GK, seed, 32, 0.01);

        auto eval_on_X = [&](const std::vector<uint8_t>& payload, Codec c) -> double {
            float *dx, *dxr, *dy;
            uint8_t* dw;
            ROQ_HIP_CHECK(hipMalloc(&dx, X.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dxr, X.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dy, GM * GN * 4));
            ROQ_HIP_CHECK(hipMalloc(&dw, payload.size()));
            ROQ_HIP_CHECK(hipMemcpy(dx, X.data(), X.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dw, payload.data(), payload.size(), hipMemcpyHostToDevice));
            launch_fwht128_rademacher(dx, dxr, GM, GK, seed, false, 0);
            launch_roq_gemv(dxr, dw, dy, GM, GN, GK, c, dev_cb, 0, false);
            std::vector<float> yh(GM * GN);
            ROQ_HIP_CHECK(hipMemcpy(yh.data(), dy, yh.size() * 4, hipMemcpyDeviceToHost));
            hipFree(dx); hipFree(dxr); hipFree(dy); hipFree(dw);
            double sig = 0.0, err = 0.0;
            for (int t = 0; t < GM; ++t) {
                for (int r = 0; r < GN; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < GK; ++k) ref += static_cast<double>(X[t * GK + k]) * Wg[r * GK + k];
                    double d = ref - yh[t * GN + r];
                    sig += ref * ref; err += d * d;
                }
            }
            return 10.0 * std::log10(sig / std::max(err, 1e-30));
        };

        const Codec gc[] = { Codec::ROQ_L2, Codec::ROQ_L3, Codec::ROQ_L4_NF4 };
        for (Codec c : gc) {
            auto p_rtn  = quantize_matrix_gpu(Wg.data(), nullptr, GN, GK, c, seed, dev_cb, 0);
            auto p_gptq = quantize_matrix_gptq_gpu(Wg.data(), &plan, nullptr, GN, GK, c, seed, dev_cb, 0);
            double sq_rtn  = eval_on_X(p_rtn, c);
            double sq_gptq = eval_on_X(p_gptq, c);
            bool gok = !std::isnan(sq_gptq) && (sq_gptq > sq_rtn + 0.5);
            printf("[%s] GPTQ %-10s | RTN = %5.2f dB -> GPTQ = %5.2f dB (+%.2f dB gain!)\n",
                   gok ? "PASS" : "FAIL", codec_name(c), sq_rtn, sq_gptq, sq_gptq - sq_rtn);
            if (!gok) return 5;
        }
    }

    // 6. Phase 2 ROQ v3 Test: Top-64 Teacher Logit KL & Universal MCKP Bit Allocator!
    {
        std::vector<float> t_logits(4096), s_logits(4096);
        for (int i = 0; i < 4096; ++i) {
            t_logits[i] = nd(rng) * 40.0f;
            s_logits[i] = t_logits[i] + nd(rng) * 3.0f;
        }
        t_logits[42] += 12.0f;
        s_logits[42] += 11.7f;
        auto tg = extract_top64_target(t_logits.data(), 4096);
        double kl_self = compute_top64_kl(t_logits.data(), 4096, tg, 0.0f);
        double kl_pert = compute_top64_kl(s_logits.data(), 4096, tg, 0.0f);
        double kl_dyn  = compute_top64_kl(s_logits.data(), 4096, tg, 0.5f);
        bool kl_ok = (kl_self < 1e-5) && (kl_pert > 1e-4) && (kl_dyn > 1e-4);
        printf("[%s] Top-64 KL: self=%.2e | fwd=%.5f | dyn(0.5)=%.5f\n",
               kl_ok ? "PASS" : "FAIL", kl_self, kl_pert, kl_dyn);
        if (!kl_ok) return 6;

        // Test MCKP Bit Allocator across 16 heterogeneous components with 8x sensitivity variance!
        std::vector<ComponentMckpSpec> comps;
        const std::vector<Codec> ladder = {
            Codec::ROQ_QT175, Codec::ROQ_QT20, Codec::ROQ_QT25, Codec::ROQ_QT30, Codec::ROQ_L4_NF4
        };
        uint64_t total_at_qt25 = 0;
        for (int i = 0; i < 16; ++i) {
            ComponentMckpSpec sp;
            sp.name = "L" + std::to_string(i);
            sp.layer = i;
            sp.rows = 4096;
            sp.cols = 4096;
            // Edge layers 8x more sensitive than middle layers!
            sp.sensitivity_qt20 = (i < 2 || i >= 14) ? 0.08 : 0.01;
            sp.allowed_codecs = ladder;
            total_at_qt25 += matrix_payload_bytes(4096, 4096, Codec::ROQ_QT25);
            comps.push_back(sp);
        }
        auto mres = solve_mckp_bit_allocation(comps, total_at_qt25);
        // Verify edge layers got higher bpw than middle layers AND total_bytes <= budget AND predicted KL beats uniform QT25!
        double uniform_kl = 0.0;
        for (const auto& sp : comps) uniform_kl += sp.sensitivity_qt20 * codec_relative_distortion(Codec::ROQ_QT25);
        bool mckp_ok = (mres.total_bytes <= total_at_qt25) &&
                       (mres.predicted_total_kl < uniform_kl * 0.85) &&
                       (block_bytes_for_codec(comps[0].chosen_codec) > block_bytes_for_codec(comps[8].chosen_codec));
        printf("[%s] MCKP Allocator: budget=%.2f MB -> used=%.2f MB (%.2f bpw) | KL %.4f -> %.4f (-%.1f%%) | edge=%s mid=%s\n",
               mckp_ok ? "PASS" : "FAIL",
               total_at_qt25 / 1e6, mres.total_bytes / 1e6, mres.avg_bpw,
               uniform_kl, mres.predicted_total_kl, 100.0 * (1.0 - mres.predicted_total_kl / uniform_kl),
               codec_name(comps[0].chosen_codec), codec_name(comps[8].chosen_codec));
        if (!mckp_ok) return 7;
    }

    // 7. Phase 3 & 4 ROQ v3 Test: Proximal CoreQ Dual-Activation Solver & Stage-1 Row-Scale Reconstruction!
    {
        const int CT = 256, CN = 128, CK = 256;
        std::vector<float> Xo(CT * CK), Xq(CT * CK), Wc(CN * CK);
        for (int t = 0; t < CT; ++t) {
            for (int c = 0; c < CK; ++c) {
                float v = nd(rng) * 20.0f;
                Xo[t * CK + c] = v;
                // Simulate systematic upstream quantization drift (scale bias + cross-channel bleed + noise)
                float drift = (c % 2 == 0) ? 0.88f : 1.12f;
                Xq[t * CK + c] = v * drift + 0.08f * Xo[t * CK + ((c + 1) % CK)] + nd(rng) * 1.5f;
            }
        }
        for (float& w : Wc) w = nd(rng);

        float *d_xo, *d_xq;
        ROQ_HIP_CHECK(hipMalloc(&d_xo, Xo.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_xq, Xq.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_xo, Xo.data(), Xo.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_xq, Xq.data(), Xq.size() * 4, hipMemcpyHostToDevice));
        std::vector<float> H_qq(CK * CK), G_oq(CK * CK);
        compute_gram_gpu(d_xq, d_xq, H_qq.data(), CT, CK, 0);
        compute_gram_gpu(d_xo, d_xq, G_oq.data(), CT, CK, 0);
        ROQ_HIP_CHECK(hipFree(d_xo)); ROQ_HIP_CHECK(hipFree(d_xq));

        auto W_star = compute_coreq_target(Wc.data(), G_oq.data(), H_qq.data(), CN, CK, 0.01, 0);
        double err_orig = 0.0, err_coreq = 0.0;
        for (int t = 0; t < CT; ++t) {
            for (int r = 0; r < CN; ++r) {
                double yo = 0.0, yq_o = 0.0, yq_c = 0.0;
                for (int c = 0; c < CK; ++c) {
                    yo   += static_cast<double>(Xo[t * CK + c]) * Wc[r * CK + c];
                    yq_o += static_cast<double>(Xq[t * CK + c]) * Wc[r * CK + c];
                    yq_c += static_cast<double>(Xq[t * CK + c]) * W_star[r * CK + c];
                }
                err_orig  += (yo - yq_o) * (yo - yq_o);
                err_coreq += (yo - yq_c) * (yo - yq_c);
            }
        }
        bool coreq_ok = (err_coreq < err_orig * 0.25);
        printf("[%s] CoreQ Dual-Act Solver: drift MSE %.4e -> %.4e (-%.1f%%!)\n",
               coreq_ok ? "PASS" : "FAIL", err_orig / (CT * CN), err_coreq / (CT * CN),
               100.0 * (1.0 - err_coreq / std::max(err_orig, 1e-30)));
        if (!coreq_ok) return 8;

        // Test Stage-1 SwiGLU & RMSNorm row-scale reconstruction
        std::vector<float> rg(CT * CN), ru(CT * CN), act_o(CT * CN), sg(CN, 1.0f), su(CN, 1.0f);
        for (int t = 0; t < CT; ++t) {
            for (int i = 0; i < CN; ++i) {
                float g = nd(rng) * 30.0f;
                float u = nd(rng) * 30.0f;
                rg[t * CN + i] = g;
                ru[t * CN + i] = u;
                float gt = g * 1.15f, ut = u * 0.90f;
                act_o[t * CN + i] = (gt / (1.0f + std::exp(-gt))) * ut;
            }
        }
        float *d_rg, *d_ru, *d_ao;
        ROQ_HIP_CHECK(hipMalloc(&d_rg, rg.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ru, ru.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ao, act_o.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_rg, rg.data(), rg.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ru, ru.data(), ru.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ao, act_o.data(), act_o.size() * 4, hipMemcpyHostToDevice));
        auto [m0, m1] = optimize_swiglu_row_scales_gpu(d_rg, d_ru, d_ao, sg.data(), su.data(), CT, CN, 80, 1e-2f, 0);
        ROQ_HIP_CHECK(hipFree(d_rg)); ROQ_HIP_CHECK(hipFree(d_ru)); ROQ_HIP_CHECK(hipFree(d_ao));
        bool s1_ok = (m1 < m0 * 0.10);
        printf("[%s] Stage-1 SwiGLU Row-Scale Opt: MSE %.4e -> %.4e (-%.1f%%!)\n",
               s1_ok ? "PASS" : "FAIL", m0, m1, 100.0 * (1.0 - m1 / std::max(m0, 1e-30)));
        if (!s1_ok) return 9;
    }

    dev_cb.free(0);
    printf("=== ALL CODEC & KERNEL TESTS PASSED ===\n");
    return 0;
}
