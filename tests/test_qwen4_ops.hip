// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/qwen4_config.h"
#include "roq/kernels.h"
#include "roq/vision.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace roq;

int main() {
    verify_gfx1201_devices(1);
    ROQ_HIP_CHECK(hipSetDevice(0));

    printf("=== Qwen4 Exact Operator Verification ===\n");

    // 1. Verify PLE SplitMix64 primes & multipliers
    Qwen4Config cfg;
    cfg.init_ple_tables();
    printf("PLE total_vocab = %lld, padded_vocab = %lld\n",
           (long long)cfg.ple_total_vocab_size, (long long)cfg.ple_padded_vocab_size);
    printf("PLE multipliers = [%lld, %lld, %lld]\n",
           (long long)cfg.ple_layer_multipliers[0],
           (long long)cfg.ple_layer_multipliers[1],
           (long long)cfg.ple_layer_multipliers[2]);
    if (cfg.ple_head_vocab_sizes[0] != 10000019LL) {
        printf("[FAIL] Expected first prime >= 10,000,000 to be 10000019, got %lld\n",
               (long long)cfg.ple_head_vocab_sizes[0]);
        return 1;
    }
    int32_t toks[4] = {100, 200, 300, 400};
    int64_t ng_ids[4 * 16];
    cfg.compute_ple_ngram_ids(toks, 4, nullptr, ng_ids);
    for (int i = 0; i < 64; ++i) {
        if (ng_ids[i] < 0 || ng_ids[i] >= cfg.ple_total_vocab_size) {
            printf("[FAIL] Out-of-range PLE ngram id %lld\n", (long long)ng_ids[i]);
            return 2;
        }
    }
    printf("[PASS] PLE SplitMix64 prime table & n-gram hashing valid.\n");

    // 2. Verify Gated DeltaNet recurrence against CPU FP64 reference
    {
        const int T = 4, KH = 16, VH = 32, HD = 128;
        const int QKV_D = KH * HD * 2 + VH * HD; // 8192
        std::vector<float> qkv(T * QKV_D), a(T * VH), b(T * VH), A_log(VH, 0.5f), dt_bias(VH, 0.1f);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(static_cast<float>(i) * 0.013f);
        for (size_t i = 0; i < a.size(); ++i)   { a[i] = 0.2f * std::cos(i); b[i] = -0.3f * std::sin(i); }

        float *d_qkv, *d_a, *d_b, *d_A, *d_dt, *d_S, *d_out;
        ROQ_HIP_CHECK(hipMalloc(&d_qkv, qkv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_a, a.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b, b.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_A, VH * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_dt, VH * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_S, VH * HD * HD * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out, T * VH * HD * 4));

        ROQ_HIP_CHECK(hipMemcpy(d_qkv, qkv.data(), qkv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_a, a.data(), a.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_b, b.data(), b.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_A, A_log.data(), VH * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_dt, dt_bias.data(), VH * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemset(d_S, 0, VH * HD * HD * 4));

        launch_gdn_recurrence_step(d_qkv, d_a, d_b, d_A, d_dt, d_S, d_out, T, KH, VH, HD, 0);
        std::vector<float> gpu_out(T * VH * HD);
        ROQ_HIP_CHECK(hipMemcpy(gpu_out.data(), d_out, gpu_out.size() * 4, hipMemcpyDeviceToHost));

        // CPU FP64 reference on head 0
        std::vector<double> S_ref(HD * HD, 0.0);
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const float* row = &qkv[t * QKV_D];
            double qn = 0, kn = 0;
            for (int d = 0; d < HD; ++d) { qn += row[d]*row[d]; kn += row[2048+d]*row[2048+d]; }
            double qinv = 1.0 / std::sqrt(qn + 1e-6) / std::sqrt((double)HD);
            double kinv = 1.0 / std::sqrt(kn + 1e-6);
            double decay = std::exp(-std::exp((double)A_log[0]) * std::log1p(std::exp((double)a[t*VH] + dt_bias[0])));
            double beta = 1.0 / (1.0 + std::exp(-(double)b[t*VH]));
            for (int j = 0; j < HD; ++j) {
                double kv_mem = 0.0;
                for (int i = 0; i < HD; ++i) {
                    S_ref[i*HD + j] *= decay;
                    kv_mem += S_ref[i*HD + j] * (row[2048 + i] * kinv);
                }
                double delta = (row[4096 + j] - kv_mem) * beta;
                double o = 0.0;
                for (int i = 0; i < HD; ++i) {
                    S_ref[i*HD + j] += (row[2048 + i] * kinv) * delta;
                    o += S_ref[i*HD + j] * (row[i] * qinv);
                }
                max_err = std::max(max_err, std::fabs(o - gpu_out[t * VH * HD + j]));
            }
        }
        printf("[%s] GDN recurrence (T=%d) vs FP64 ref: max_err = %.2e\n", (max_err < 1e-4) ? "PASS" : "FAIL", T, max_err);
        hipFree(d_qkv); hipFree(d_a); hipFree(d_b); hipFree(d_A); hipFree(d_dt); hipFree(d_S); hipFree(d_out);
        if (max_err >= 1e-4) return 3;
    }

    // 3. Verify Register-Resident GDN Prefill (T=32) vs CPU FP64 reference
    {
        const int T = 32, KH = 16, VH = 32, HD = 128;
        const int QKV_D = KH * HD * 2 + VH * HD;
        std::vector<float> qkv(T * QKV_D), a(T * VH), b(T * VH), A_log(VH, 0.5f), dt_bias(VH, 0.1f);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(static_cast<float>(i) * 0.013f);
        for (size_t i = 0; i < a.size(); ++i)   { a[i] = 0.2f * std::cos(i); b[i] = -0.3f * std::sin(i); }

        float *d_qkv, *d_a, *d_b, *d_A, *d_dt, *d_S, *d_out;
        ROQ_HIP_CHECK(hipMalloc(&d_qkv, qkv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_a, a.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b, b.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_A, VH * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_dt, VH * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_S, VH * HD * HD * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out, T * VH * HD * 4));

        ROQ_HIP_CHECK(hipMemcpy(d_qkv, qkv.data(), qkv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_a, a.data(), a.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_b, b.data(), b.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_A, A_log.data(), VH * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_dt, dt_bias.data(), VH * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemset(d_S, 0, VH * HD * HD * 4));

        launch_gdn_recurrence_step(d_qkv, d_a, d_b, d_A, d_dt, d_S, d_out, T, KH, VH, HD, 0);
        std::vector<float> gpu_out(T * VH * HD);
        ROQ_HIP_CHECK(hipMemcpy(gpu_out.data(), d_out, gpu_out.size() * 4, hipMemcpyDeviceToHost));

        std::vector<double> S_ref(HD * HD, 0.0);
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const float* row = &qkv[t * QKV_D];
            double qn = 0, kn = 0;
            for (int d = 0; d < HD; ++d) { qn += row[d]*row[d]; kn += row[2048+d]*row[2048+d]; }
            double qinv = 1.0 / std::sqrt(qn + 1e-6) / std::sqrt((double)HD);
            double kinv = 1.0 / std::sqrt(kn + 1e-6);
            double decay = std::exp(-std::exp((double)A_log[0]) * std::log1p(std::exp((double)a[t*VH] + dt_bias[0])));
            double beta = 1.0 / (1.0 + std::exp(-(double)b[t*VH]));
            for (int j = 0; j < HD; ++j) {
                double kv_mem = 0.0;
                for (int i = 0; i < HD; ++i) {
                    S_ref[i*HD + j] *= decay;
                    kv_mem += S_ref[i*HD + j] * (row[2048 + i] * kinv);
                }
                double delta = (row[4096 + j] - kv_mem) * beta;
                double o = 0.0;
                for (int i = 0; i < HD; ++i) {
                    S_ref[i*HD + j] += (row[2048 + i] * kinv) * delta;
                    o += S_ref[i*HD + j] * (row[i] * qinv);
                }
                max_err = std::max(max_err, std::fabs(o - gpu_out[t * VH * HD + j]));
            }
        }
        printf("[%s] GDN prefill reg (T=%d) vs FP64 ref: max_err = %.2e\n", (max_err < 1e-4) ? "PASS" : "FAIL", T, max_err);
        hipFree(d_qkv); hipFree(d_a); hipFree(d_b); hipFree(d_A); hipFree(d_dt); hipFree(d_S); hipFree(d_out);
        if (max_err >= 1e-4) return 4;
    }

    // 4. Verify Grouped WMMA MoE Prefill (T=24) vs exact T=1 GEMV loop!
    {
        const int T = 24, H = 2048, I = 256, E = 16, K = 8;
        std::vector<float> x(T * H);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.017f);
        std::vector<int32_t> topk_ids(T * K);
        std::vector<float> topk_w(T * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                topk_ids[t * K + k] = (t * 3 + k * 2) % E;
                topk_w[t * K + k] = 1.0f / K;
            }
        }
        size_t gu_e_bytes = matrix_payload_bytes(2 * I, H, Codec::ROQ_L4_NF4);
        size_t dn_e_bytes = matrix_payload_bytes(H, I, Codec::ROQ_L4_NF4);
        std::vector<uint8_t> gu_buf(E * gu_e_bytes, 0), dn_buf(E * dn_e_bytes, 0);
        for (int e = 0; e < E; ++e) {
            uint8_t* gp = gu_buf.data() + e * gu_e_bytes;
            float* grs = reinterpret_cast<float*>(gp);
            for (int r = 0; r < 2 * I; ++r) grs[r] = 0.05f + 0.01f * ((e + r) % 7);
            BlockL4Int* gblks = reinterpret_cast<BlockL4Int*>(gp + row_scales_padded_bytes(2 * I, Codec::ROQ_L4_NF4));
            for (size_t b = 0; b < static_cast<size_t>(2 * I) * (H / 128); ++b) {
                for (int g = 0; g < 4; ++g) gblks[b].micro_scales[g] = 0x38; // 1.0 in E4M3
                for (int w = 0; w < 16; ++w) gblks[b].q[w] = static_cast<uint32_t>(0x12345678u ^ ((e + b + w) * 2654435761u));
            }
            uint8_t* dp = dn_buf.data() + e * dn_e_bytes;
            float* drs = reinterpret_cast<float*>(dp);
            for (int r = 0; r < H; ++r) drs[r] = 0.05f + 0.01f * ((e + r) % 5);
            BlockL4Int* dblks = reinterpret_cast<BlockL4Int*>(dp + row_scales_padded_bytes(H, Codec::ROQ_L4_NF4));
            for (size_t b = 0; b < static_cast<size_t>(H) * (I / 128); ++b) {
                for (int g = 0; g < 4; ++g) dblks[b].micro_scales[g] = 0x38;
                for (int w = 0; w < 16; ++w) dblks[b].q[w] = static_cast<uint32_t>(0x87654321u ^ ((e + b + w) * 2246822519u));
            }
        }
        float *d_x, *d_w, *d_out_grp, *d_out_ref, *d_inter;
        int32_t* d_ids;
        void *d_gu, *d_dn;
        ROQ_HIP_CHECK(hipMalloc(&d_x, x.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ids, topk_ids.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_w, topk_w.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_gu, gu_buf.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_dn, dn_buf.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_out_grp, T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out_ref, T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_inter, T * (K + 1) * I * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ids, topk_ids.data(), topk_ids.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w, topk_w.data(), topk_w.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_gu, gu_buf.data(), gu_buf.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_dn, dn_buf.data(), dn_buf.size(), hipMemcpyHostToDevice));
        DeviceCodebooks cb{};
        // Grouped WMMA path (T=24)
        launch_roq_moe_forward(d_x, d_ids, d_w, d_gu, d_dn, Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4,
                               0x12345u, d_out_grp, d_inter, T, H, I, E, K, cb, 0, false);
        // Reference per-token GEMV path (T=1 loop)
        for (int t = 0; t < T; ++t) {
            launch_roq_moe_forward(d_x + t * H, d_ids + t * K, d_w + t * K, d_gu, d_dn,
                                   Codec::ROQ_L4_NF4, Codec::ROQ_L4_NF4, 0x12345u,
                                   d_out_ref + t * H, d_inter, 1, H, I, E, K, cb, 0, false);
        }
        std::vector<float> h_grp(T * H), h_ref(T * H);
        ROQ_HIP_CHECK(hipMemcpy(h_grp.data(), d_out_grp, T * H * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(h_ref.data(), d_out_ref, T * H * 4, hipMemcpyDeviceToHost));
        double max_err = 0.0, max_val = 0.0;
        for (size_t i = 0; i < h_grp.size(); ++i) {
            max_err = std::max(max_err, (double)std::fabs(h_grp[i] - h_ref[i]));
            max_val = std::max(max_val, (double)std::fabs(h_ref[i]));
        }
        printf("[%s] Grouped WMMA MoE (T=%d) vs T=1 ref: max_err = %.4e (max_val = %.4e)\n",
               (max_err < 1e-2 * (max_val + 1.0)) ? "PASS" : "FAIL", T, max_err, max_val);
        hipFree(d_x); hipFree(d_ids); hipFree(d_w); hipFree(d_gu); hipFree(d_dn);
        hipFree(d_out_grp); hipFree(d_out_ref); hipFree(d_inter);
        if (max_err >= 1e-2 * (max_val + 1.0)) return 5;
    }

    // 6. Verify fused hc_up_and_mix_wmma vs unfused fwht128 + roq_gemm_wmma + hc_mix_epilogue
    {
        const int M = 64, H = 2048, HC = 4, N_up = HC * H, K_down = 256;
        const uint32_t seed = 0x524F0002u;
        std::vector<float> h_down(M * K_down), h_hnorm(M * N_up), h_inj(M * HC);
        for (size_t i = 0; i < h_down.size(); ++i) h_down[i] = 0.05f * std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < h_hnorm.size(); ++i) h_hnorm[i] = 0.2f * std::cos(static_cast<float>(i) * 0.07f);
        for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = 0.3f * std::sin(static_cast<float>(i) * 0.5f);

        for (Codec uc : {Codec::ROQ_FP8M, Codec::ROQ_L4_NF4}) {
            size_t rs_b = row_scales_padded_bytes(N_up, uc);
            size_t q_b = (uc == Codec::ROQ_FP8M) ? (size_t)N_up * K_down : (size_t)N_up * (K_down / 2);
            size_t ms_b = (size_t)N_up * (K_down / 32);
            std::vector<uint8_t> w_soa(rs_b + q_b + ms_b, 0);
            float* rs = reinterpret_cast<float*>(w_soa.data());
            for (int r = 0; r < N_up; ++r) rs[r] = 0.02f + 0.01f * (r % 5);
            uint8_t* qp = w_soa.data() + rs_b;
            for (size_t i = 0; i < q_b; ++i) qp[i] = (uc == Codec::ROQ_FP8M) ? static_cast<uint8_t>((i * 37u) % 120u) : static_cast<uint8_t>((i * 53u) & 0xFFu);
            uint8_t* msp = qp + q_b;
            for (size_t i = 0; i < ms_b; ++i) msp[i] = 0x38; // 1.0 in E4M3

            float *d_down, *d_rot, *d_hnorm, *d_up, *d_inj, *d_mix_f, *d_mix_u, *d_iw_f, *d_iw_u;
            void* d_w;
            ROQ_HIP_CHECK(hipMalloc(&d_down, h_down.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_rot, h_down.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_hnorm, h_hnorm.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_up, (size_t)M * N_up * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_inj, h_inj.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_mix_f, (size_t)M * H * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_mix_u, (size_t)M * H * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_iw_f, h_inj.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_iw_u, h_inj.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_w, w_soa.size()));
            ROQ_HIP_CHECK(hipMemcpy(d_down, h_down.data(), h_down.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_hnorm, h_hnorm.data(), h_hnorm.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_w, w_soa.data(), w_soa.size(), hipMemcpyHostToDevice));

            DeviceCodebooks cb{};
            launch_hc_up_and_mix_wmma(d_down, d_hnorm, d_w, uc, seed, d_inj, d_mix_f, d_iw_f, M, HC, H, K_down, 0, true);
            launch_fwht128_rademacher(d_down, d_rot, M, K_down, seed, false, 0);
            launch_roq_gemm_wmma(d_rot, d_w, d_up, M, N_up, K_down, uc, cb, 0, false, true);
            launch_hc_mix_epilogue(d_hnorm, d_up, d_inj, d_mix_u, d_iw_u, M, HC, H, 0, true);
            ROQ_HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> mf(M * H), mu(M * H), iwf(M * HC), iwu(M * HC);
            ROQ_HIP_CHECK(hipMemcpy(mf.data(), d_mix_f, mf.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(mu.data(), d_mix_u, mu.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(iwf.data(), d_iw_f, iwf.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(iwu.data(), d_iw_u, iwu.size() * 4, hipMemcpyDeviceToHost));
            double em = 0, ei = 0;
            for (size_t i = 0; i < mf.size(); ++i) em = std::max(em, (double)std::fabs(mf[i] - mu[i]));
            for (size_t i = 0; i < iwf.size(); ++i) ei = std::max(ei, (double)std::fabs(iwf[i] - iwu[i]));
            double tol_m = (uc == Codec::ROQ_FP8M && std::getenv("ROQ_NO_FP8_WMMA") == nullptr) ? 5e-3 : 1e-3;
            printf("[%s] Fused hc_up_and_mix_wmma (%s): mix_err=%.4e, inj_err=%.4e\n",
                   (em < tol_m && ei < 1e-5) ? "PASS" : "FAIL", codec_name(uc), em, ei);
            hipFree(d_down); hipFree(d_rot); hipFree(d_hnorm); hipFree(d_up); hipFree(d_inj);
            hipFree(d_mix_f); hipFree(d_mix_u); hipFree(d_iw_f); hipFree(d_iw_u); hipFree(d_w);
            if (em >= tol_m || ei >= 1e-5) return 6;
        }
    }

    // 7. ROQ v3: Verify Qwen4 MoE (T=1 decode AND T=24 grouped WMMA prefill!) on ROQ-QT175 / QT25 / QT30
    {
        const int T = 24, H = 256, I = 128, E = 4, K = 2;
        DeviceCodebooks cb;
        cb.upload(build_universal_codebooks(), 0);
        cb.use_qt_v2 = true;
        std::vector<float> x(T * H), w_gu(E * 2 * I * H), w_dn(E * H * I);
        for (size_t i = 0; i < x.size(); ++i)    x[i]    = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < w_gu.size(); ++i) w_gu[i] = 0.08f * std::cos(static_cast<float>(i) * 0.07f + 0.3f);
        for (size_t i = 0; i < w_dn.size(); ++i) w_dn[i] = 0.08f * std::sin(static_cast<float>(i) * 0.11f - 0.2f);
        std::vector<int32_t> tids(T * K);
        std::vector<float> tw(T * K);
        for (int t = 0; t < T; ++t) {
            tids[t * K + 0] = t % E; tids[t * K + 1] = (t + 1) % E;
            tw[t * K + 0] = 0.6f;    tw[t * K + 1] = 0.4f;
        }
        float *d_x, *d_xr, *d_w, *d_out_grp, *d_out_t1, *d_inter;
        int32_t* d_ids;
        ROQ_HIP_CHECK(hipMalloc(&d_x, x.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_xr, x.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ids, tids.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_w, tw.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out_grp, T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out_t1, T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_inter, T * (K + 1) * I * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ids, tids.data(), tids.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w, tw.data(), tw.size() * 4, hipMemcpyHostToDevice));

        for (Codec qc : {Codec::ROQ_QT175, Codec::ROQ_QT25, Codec::ROQ_QT30}) {
            uint32_t s_gu = 0x524F0040u, s_dn = 0x524F0041u;
            size_t egu = matrix_payload_bytes(2 * I, H, qc), edn = matrix_payload_bytes(H, I, qc);
            std::vector<uint8_t> gu_buf(E * egu), dn_buf(E * edn);
            for (int e = 0; e < E; ++e) {
                auto qg = quantize_matrix_qt_gptq_gpu(w_gu.data() + e * 2 * I * H, nullptr, nullptr, 2 * I, H, qc, s_gu, cb, 0);
                auto qd = quantize_matrix_qt_gptq_gpu(w_dn.data() + e * H * I,     nullptr, nullptr, H, I, qc, s_dn, cb, 0);
                std::memcpy(gu_buf.data() + e * egu, qg.data(), egu);
                std::memcpy(dn_buf.data() + e * edn, qd.data(), edn);
            }
            void *d_gu, *d_dn;
            ROQ_HIP_CHECK(hipMalloc(&d_gu, gu_buf.size()));
            ROQ_HIP_CHECK(hipMalloc(&d_dn, dn_buf.size()));
            ROQ_HIP_CHECK(hipMemcpy(d_gu, gu_buf.data(), gu_buf.size(), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_dn, dn_buf.data(), dn_buf.size(), hipMemcpyHostToDevice));
            launch_fwht128_rademacher(d_x, d_xr, T, H, s_gu, false, 0);
            launch_roq_moe_forward(d_xr, d_ids, d_w, d_gu, d_dn, qc, qc, s_dn,
                                   d_out_grp, d_inter, T, H, I, E, K, cb, 0, false);
            for (int t = 0; t < T; ++t) {
                launch_roq_moe_forward(d_xr + t * H, d_ids + t * K, d_w + t * K, d_gu, d_dn, qc, qc, s_dn,
                                       d_out_t1 + t * H, d_inter, 1, H, I, E, K, cb, 0, false);
            }
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> hg(T * H), h1(T * H);
            ROQ_HIP_CHECK(hipMemcpy(hg.data(), d_out_grp, T * H * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(h1.data(), d_out_t1,  T * H * 4, hipMemcpyDeviceToHost));
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < hg.size(); ++i) { dot += hg[i] * h1[i]; na += hg[i] * hg[i]; nb += h1[i] * h1[i]; }
            double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-18));
            printf("[%s] Qwen4 MoE %s Grouped WMMA (T=%d) vs T=1 decode: cos=%.6f\n",
                   (cos_sim >= 0.999) ? "PASS" : "FAIL", codec_name(qc), T, cos_sim);
            (void)hipFree(d_gu); (void)hipFree(d_dn);
            if (cos_sim < 0.999) return 7;
        }
        cb.free(0);
        (void)hipFree(d_x); (void)hipFree(d_xr); (void)hipFree(d_ids); (void)hipFree(d_w);
        (void)hipFree(d_out_grp); (void)hipFree(d_out_t1); (void)hipFree(d_inter);
    }

    // 8. Qwen4 ViT gfx1201 BF16 WMMA FlashAttention-2 parity (grid=8x8=64 patches, 16 heads, hd=72)
    {
        const int gh = 8, gw = 8, ms = 2, nh = 16, hd = 72;
        const int np = gh * gw, dim = nh * hd;
        std::vector<float> qkv(static_cast<size_t>(np) * 3 * dim), bias(3 * dim);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.25f * std::sin(static_cast<float>(i) * 0.031f + 0.1f);
        for (size_t i = 0; i < bias.size(); ++i) bias[i] = 0.05f * std::cos(static_cast<float>(i) * 0.07f);

        float *d_qkv, *d_bias, *d_q, *d_k, *d_v, *d_out;
        ROQ_HIP_CHECK(hipMalloc(&d_qkv,  qkv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_bias, bias.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_q,    static_cast<size_t>(nh) * np * hd * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_k,    static_cast<size_t>(nh) * np * hd * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_v,    static_cast<size_t>(nh) * np * hd * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out,  static_cast<size_t>(np) * dim * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_qkv,  qkv.data(),  qkv.size() * 4,  hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_bias, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));

        launch_vision_qkv_rope_and_attn(d_qkv, d_bias, d_q, d_k, d_v, d_out,
                                        gh, gw, ms, nh, hd, 10000.0f, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> hq(nh * np * hd), hk(nh * np * hd), hv(nh * np * hd), got(np * dim);
        ROQ_HIP_CHECK(hipMemcpy(hq.data(),  d_q,   hq.size() * 4,  hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(hk.data(),  d_k,   hk.size() * 4,  hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(hv.data(),  d_v,   hv.size() * 4,  hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));

        // Exact FP64 CPU reference on post-RoPE Q, K, V
        double max_err = 0.0;
        const double sc = 1.0 / std::sqrt(static_cast<double>(hd));
        std::vector<double> scores(np);
        for (int h = 0; h < nh; ++h) {
            const size_t hb = static_cast<size_t>(h) * np * hd;
            for (int qp = 0; qp < np; ++qp) {
                double mx = -1e30;
                for (int kp = 0; kp < np; ++kp) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += double(hq[hb + qp * hd + d]) * hk[hb + kp * hd + d];
                    scores[kp] = dot * sc;
                    if (scores[kp] > mx) mx = scores[kp];
                }
                double sum = 0.0;
                for (int kp = 0; kp < np; ++kp) { scores[kp] = std::exp(scores[kp] - mx); sum += scores[kp]; }
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int kp = 0; kp < np; ++kp) acc += (scores[kp] / sum) * hv[hb + kp * hd + d];
                    double err = std::fabs(acc - double(got[static_cast<size_t>(qp) * dim + h * hd + d]));
                    if (err > max_err) max_err = err;
                }
            }
        }
        printf("[%s] Qwen4 ViT BF16 WMMA FA2 (64 patches, 16H, hd=72): max_err=%.4e\n",
               (max_err < 3e-3) ? "PASS" : "FAIL", max_err);
        (void)hipFree(d_qkv); (void)hipFree(d_bias); (void)hipFree(d_q);
        (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_out);
        if (max_err >= 3e-3) return 8;
    }

    printf("=== ALL QWEN4 OP TESTS PASSED ===\n");
    return 0;
}
