// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hip_utils.h"
#include "roq/lfm_config.h"
#include "roq/lfm_kernels.h"
#include "roq/lfm_multimodal.h"
#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace roq;

namespace {

int g_pass = 0, g_fail = 0;

void check_err(const char* name, double max_err, double tol) {
    if (max_err <= tol && !(max_err != max_err)) {
        printf("  [PASS] %-44s max_err=%.3e (tol=%.1e)\n", name, max_err, tol);
        ++g_pass;
    } else {
        printf("  [FAIL] %-44s max_err=%.3e > tol=%.1e\n", name, max_err, tol);
        ++g_fail;
    }
}

void check_cond(const char* name, bool ok) {
    if (ok) { printf("  [PASS] %s\n", name); ++g_pass; }
    else    { printf("  [FAIL] %s\n", name); ++g_fail; }
}

// 1. ShortConv (both L=3 LFM2 and L=7 LFM3): prefill + multi-chunk + decode + batched decode
void test_shortconv(int K) {
    std::mt19937 rng(100 + K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 17, C = 128, S = K - 1;
    std::vector<float> h_bcx(T * 3 * C), h_w(C * K), h_b(C);
    for (auto& v : h_bcx) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);
    for (auto& v : h_b) v = dist(rng) * 0.1f;

    // CPU reference
    std::vector<float> ref_out(T * C, 0.0f);
    std::vector<float> ref_st(C * S, 0.0f);
    for (int c = 0; c < C; ++c) {
        for (int t = 0; t < T; ++t) {
            float b = h_bcx[t * 3 * C + c];
            float cg = h_bcx[t * 3 * C + C + c];
            float x = h_bcx[t * 3 * C + 2 * C + c];
            float bx = b * x;
            double acc = h_b[c];
            for (int k = 0; k < S; ++k) acc += ref_st[c * S + k] * h_w[c * K + k];
            acc += bx * h_w[c * K + S];
            for (int k = 0; k < S - 1; ++k) ref_st[c * S + k] = ref_st[c * S + k + 1];
            ref_st[c * S + S - 1] = bx;
            ref_out[t * C + c] = cg * static_cast<float>(acc);
        }
    }

    float *d_bcx = nullptr, *d_w = nullptr, *d_b = nullptr, *d_st = nullptr, *d_out = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_bcx, h_bcx.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_w,   h_w.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_b,   h_b.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_st,  C * S * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, T * C * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_bcx, h_bcx.data(), h_bcx.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_w,   h_w.data(),   h_w.size() * 4,   hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_b,   h_b.data(),   h_b.size() * 4,   hipMemcpyHostToDevice));

    // A) Single-shot prefill
    ROQ_HIP_CHECK(hipMemset(d_st, 0, C * S * 4));
    launch_lfm_shortconv_prefill(d_bcx, d_w, d_b, d_st, d_out, T, C, K, nullptr);
    std::vector<float> got(T * C);
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, T * C * 4, hipMemcpyDeviceToHost));
    double err_pf = 0.0;
    for (size_t i = 0; i < got.size(); ++i) err_pf = std::max<double>(err_pf, std::fabs(got[i] - ref_out[i]));
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "ShortConv K=%d prefill (T=%d)", K, T);
    check_err(lbl, err_pf, 1e-5);

    // B) Chunked prefill (T=10) + 7x single-token decode steps
    ROQ_HIP_CHECK(hipMemset(d_st, 0, C * S * 4));
    launch_lfm_shortconv_prefill(d_bcx, d_w, d_b, d_st, d_out, 10, C, K, nullptr);
    for (int t = 10; t < T; ++t) {
        launch_lfm_shortconv_decode(d_bcx + t * 3 * C, d_w, d_b, d_st, d_out + t * C, C, K, nullptr);
    }
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, T * C * 4, hipMemcpyDeviceToHost));
    double err_dec = 0.0;
    for (size_t i = 0; i < got.size(); ++i) err_dec = std::max<double>(err_dec, std::fabs(got[i] - ref_out[i]));
    std::snprintf(lbl, sizeof(lbl), "ShortConv K=%d chunk+decode parity", K);
    check_err(lbl, err_dec, 1e-5);

    (void)hipFree(d_bcx); (void)hipFree(d_w); (void)hipFree(d_b); (void)hipFree(d_st); (void)hipFree(d_out);
}

// 2. Exact LFM3 Zero-Tail Partial RoPE (partial=0.5, hd=128 -> angles 0..31 rotated, 32..63 untouched!)
//    + QK-RMSNorm + GQA + Sigmoid Output Gate + Split-K Decode Parity
void test_lfm3_rope_and_gated_gqa() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    const int T = 9, n_q = 8, n_kv = 2, hd = 128, rope_angles = 32;
    const float eps = 1e-5f, theta = 1000000.0f;

    std::vector<float> h_q(T * n_q * hd), h_k(T * n_kv * hd), h_v(T * n_kv * hd);
    std::vector<float> h_qn(hd), h_kn(hd), h_gate(T * n_q);
    for (auto& v : h_q) v = dist(rng);
    for (auto& v : h_k) v = dist(rng);
    for (auto& v : h_v) v = dist(rng);
    for (auto& v : h_qn) v = 0.5f + dist(rng) * 0.2f;
    for (auto& v : h_kn) v = 0.5f + dist(rng) * 0.2f;
    for (auto& v : h_gate) v = dist(rng);

    // CPU reference QK-RMSNorm + LFM3 Zero-Tail Partial RoPE
    auto ref_q = h_q, ref_k = h_k;
    auto norm_rope_cpu = [&](std::vector<float>& arr, const std::vector<float>& wn, int nh) {
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < nh; ++h) {
                float* p = arr.data() + (t * nh + h) * hd;
                double s2 = 0.0;
                for (int d = 0; d < hd; ++d) s2 += p[d] * p[d];
                double inv = 1.0 / std::sqrt(s2 / hd + eps);
                for (int d = 0; d < hd; ++d) p[d] = static_cast<float>(p[d] * inv * wn[d]);
                for (int d = 0; d < rope_angles; ++d) {
                    double freq = std::pow(theta, -2.0 * d / hd);
                    double ang = t * freq;
                    double c = std::cos(ang), s = std::sin(ang);
                    double x0 = p[d], x1 = p[d + hd / 2];
                    p[d]          = static_cast<float>(x0 * c - x1 * s);
                    p[d + hd / 2] = static_cast<float>(x1 * c + x0 * s);
                }
            }
        }
    };
    norm_rope_cpu(ref_q, h_qn, n_q);
    norm_rope_cpu(ref_k, h_kn, n_kv);

    // CPU reference causal GQA + per-head sigmoid output gate
    std::vector<float> ref_out(T * n_q * hd, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_q; ++h) {
            int kvh = h / (n_q / n_kv);
            std::vector<double> sc(t + 1);
            double mx = -1e30;
            for (int kp = 0; kp <= t; ++kp) {
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += ref_q[(t * n_q + h) * hd + d] * ref_k[(kp * n_kv + kvh) * hd + d];
                }
                sc[kp] = dot / std::sqrt(static_cast<double>(hd));
                mx = std::max(mx, sc[kp]);
            }
            double sum = 0.0;
            for (int kp = 0; kp <= t; ++kp) { sc[kp] = std::exp(sc[kp] - mx); sum += sc[kp]; }
            double g = 1.0 / (1.0 + std::exp(-h_gate[t * n_q + h]));
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int kp = 0; kp <= t; ++kp) acc += (sc[kp] / sum) * h_v[(kp * n_kv + kvh) * hd + d];
                ref_out[(t * n_q + h) * hd + d] = static_cast<float>(acc * g);
            }
        }
    }

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    float *d_gate = nullptr, *d_out = nullptr, *d_split = nullptr, *d_dec_out = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_q, h_q.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_k, h_k.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_v, h_v.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_qn, hd * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_kn, hd * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_gate, h_gate.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref_out.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_split, n_q * 32 * (hd + 2) * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dec_out, n_q * hd * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), hd * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), hd * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * 4, hipMemcpyHostToDevice));

    LfmLayerKVCache kv;
    kv.allocate(64, n_kv, hd, KVCodec::BF16, false, 0, 0);
    launch_lfm_qk_rope_kv_write(d_q, d_k, d_v, d_qn, d_kn, kv.d_k, kv.d_v, nullptr, nullptr,
                                T, 0, nullptr, n_q, n_kv, hd, 64, false, KVCodec::BF16,
                                eps, theta, rope_angles, nullptr);
    std::vector<float> got_q(h_q.size());
    ROQ_HIP_CHECK(hipMemcpy(got_q.data(), d_q, h_q.size() * 4, hipMemcpyDeviceToHost));
    double err_rope = 0.0;
    for (size_t i = 0; i < got_q.size(); ++i) err_rope = std::max<double>(err_rope, std::fabs(got_q[i] - ref_q[i]));
    check_err("LFM3 QK-RMSNorm + Zero-Tail Partial RoPE", err_rope, 1e-5);

    launch_lfm_gqa_prefill(d_q, kv.d_k, kv.d_v, nullptr, nullptr, d_gate, d_out,
                           T, 0, n_q, n_kv, hd, 64, 0, KVCodec::BF16, nullptr);
    std::vector<float> got_out(ref_out.size());
    ROQ_HIP_CHECK(hipMemcpy(got_out.data(), d_out, ref_out.size() * 4, hipMemcpyDeviceToHost));
    double err_attn = 0.0;
    for (size_t i = 0; i < got_out.size(); ++i) err_attn = std::max<double>(err_attn, std::fabs(got_out[i] - ref_out[i]));
    check_err("LFM3 GQA Prefill + Sigmoid Output Gate", err_attn, 5e-3);

    // Split-K Decode on last token (pos = T-1)
    launch_lfm_gqa_decode(d_q + (T - 1) * n_q * hd, kv.d_k, kv.d_v, nullptr, nullptr,
                          d_gate + (T - 1) * n_q, d_split, d_dec_out,
                          T - 1, nullptr, n_q, n_kv, hd, 64, 0, KVCodec::BF16, nullptr);
    std::vector<float> got_dec(n_q * hd);
    ROQ_HIP_CHECK(hipMemcpy(got_dec.data(), d_dec_out, got_dec.size() * 4, hipMemcpyDeviceToHost));
    double err_sk = 0.0;
    for (int i = 0; i < n_q * hd; ++i) {
        err_sk = std::max<double>(err_sk, std::fabs(got_dec[i] - got_out[(T - 1) * n_q * hd + i]));
    }
    check_err("LFM3 Split-K Decode == Prefill Parity", err_sk, 1e-5);

    kv.free_all(0);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_qn); (void)hipFree(d_kn);
    (void)hipFree(d_gate); (void)hipFree(d_out); (void)hipFree(d_split); (void)hipFree(d_dec_out);

    // 2b. FP8 KV + Sliding-Window Ring Wraparound + gfx1201 WMMA FlashAttention-2 Prefill (T=96) + GQA-Grouped Decode (hd=128 & hd=64)
    for (int test_hd : {128, 64}) {
        const int Tw = 96, nq = 8, nkv = 2, win = 32;
        std::vector<float> wq(Tw * nq * test_hd), wk(Tw * nkv * test_hd), wv(Tw * nkv * test_hd);
        std::vector<float> wqn(test_hd, 1.0f), wkn(test_hd, 1.0f), wgate(Tw * nq);
        for (auto& v : wq) v = dist(rng) * 0.5f;
        for (auto& v : wk) v = dist(rng) * 0.5f;
        for (auto& v : wv) v = dist(rng) * 0.5f;
        for (auto& v : wgate) v = dist(rng);

        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqn = nullptr, *dkn = nullptr;
        float *dg = nullptr, *do_pf = nullptr, *dsp = nullptr, *do_dec = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&dq, wq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dk, wk.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dv, wv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dqn, test_hd * 4));
        ROQ_HIP_CHECK(hipMalloc(&dkn, test_hd * 4));
        ROQ_HIP_CHECK(hipMalloc(&dg, wgate.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&do_pf, wq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsp, nq * 32 * (test_hd + 2) * 4));
        ROQ_HIP_CHECK(hipMalloc(&do_dec, nq * test_hd * 4));
        ROQ_HIP_CHECK(hipMemcpy(dq, wq.data(), wq.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dk, wk.data(), wk.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dv, wv.data(), wv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dqn, wqn.data(), test_hd * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dkn, wkn.data(), test_hd * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dg, wgate.data(), wgate.size() * 4, hipMemcpyHostToDevice));

        // Sliding window ring capacity = 128 (power-of-2 >= win + Tw -> holds full prefill window cleanly)
        LfmLayerKVCache skv;
        skv.allocate(win + Tw, nkv, test_hd, KVCodec::FP8, true, win, 0);
        check_cond(test_hd == 128 ? "Sliding KV pow2 capacity (hd=128)" : "Sliding KV pow2 capacity (hd=64)",
                   (skv.capacity & (skv.capacity - 1)) == 0 && skv.capacity >= win + Tw);

        launch_lfm_qk_rope_kv_write(dq, dk, dv, dqn, dkn, skv.d_k, skv.d_v, skv.d_k_scales, skv.d_v_scales,
                                    Tw, 0, nullptr, nq, nkv, test_hd, skv.capacity, true, KVCodec::FP8,
                                    eps, theta, test_hd / 4, nullptr);
        launch_lfm_gqa_prefill(dq, skv.d_k, skv.d_v, skv.d_k_scales, skv.d_v_scales, dg, do_pf,
                               Tw, 0, nq, nkv, test_hd, skv.capacity, win, KVCodec::FP8, nullptr);
        launch_lfm_gqa_decode(dq + (Tw - 1) * nq * test_hd, skv.d_k, skv.d_v, skv.d_k_scales, skv.d_v_scales,
                              dg + (Tw - 1) * nq, dsp, do_dec,
                              Tw - 1, nullptr, nq, nkv, test_hd, skv.capacity, win, KVCodec::FP8, nullptr);

        std::vector<float> got_pf(wq.size()), got_d(nq * test_hd);
        ROQ_HIP_CHECK(hipMemcpy(got_pf.data(), do_pf, wq.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got_d.data(), do_dec, got_d.size() * 4, hipMemcpyDeviceToHost));
        double err_wmma_dec = 0.0;
        for (int i = 0; i < nq * test_hd; ++i) {
            err_wmma_dec = std::max<double>(err_wmma_dec, std::fabs(got_d[i] - got_pf[(Tw - 1) * nq * test_hd + i]));
        }
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "WMMA FA2 Prefill == GQA-Grouped Decode (FP8 hd=%d)", test_hd);
        check_err(lbl, err_wmma_dec, 5e-3);

        // Also check ALL Tw=96 rows of WMMA FA2 Prefill vs GQA-Grouped Decode (catches any row/mask/tile bug!)
        double err_all_rows = 0.0;
        int worst_t = -1;
        for (int t = 0; t < Tw; ++t) {
            launch_lfm_gqa_decode(dq + t * nq * test_hd, skv.d_k, skv.d_v, skv.d_k_scales, skv.d_v_scales,
                                  dg + t * nq, dsp, do_dec,
                                  t, nullptr, nq, nkv, test_hd, skv.capacity, win, KVCodec::FP8, nullptr);
            ROQ_HIP_CHECK(hipMemcpy(got_d.data(), do_dec, got_d.size() * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < nq * test_hd; ++i) {
                double e = std::fabs(got_d[i] - got_pf[t * nq * test_hd + i]);
                if (e > err_all_rows) { err_all_rows = e; worst_t = t; }
            }
        }
        std::snprintf(lbl, sizeof(lbl), "WMMA FA2 All-96-Rows Parity (FP8 hd=%d, wt=%d)", test_hd, worst_t);
        check_err(lbl, err_all_rows, 5e-3);

        skv.free_all(0);
        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dqn); (void)hipFree(dkn);
        (void)hipFree(dg); (void)hipFree(do_pf); (void)hipFree(dsp); (void)hipFree(do_dec);
    }
}

// 3. LFM2-MoE Sigmoid + ExpertBias Top-K Router
void test_lfm2_moe_router() {
    const int T = 4, E = 32, K = 4;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_lg(T * E), h_bias(E);
    for (auto& v : h_lg) v = dist(rng);
    for (auto& v : h_bias) v = dist(rng) * 0.25f;

    float *d_lg = nullptr, *d_b = nullptr, *d_w = nullptr;
    int32_t* d_idx = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_lg, h_lg.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_b, E * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_idx, T * K * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_w, T * K * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_b, h_bias.data(), E * 4, hipMemcpyHostToDevice));

    launch_lfm2_moe_route(d_lg, d_b, d_idx, d_w, T, E, K, true, true, 1.0f, nullptr);
    std::vector<int32_t> got_idx(T * K);
    std::vector<float> got_w(T * K);
    ROQ_HIP_CHECK(hipMemcpy(got_idx.data(), d_idx, T * K * 4, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipMemcpy(got_w.data(),   d_w,   T * K * 4, hipMemcpyDeviceToHost));

    double max_err = 0.0;
    bool idx_ok = true;
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> cands(E);
        std::vector<double> sig(E);
        for (int e = 0; e < E; ++e) {
            sig[e] = 1.0 / (1.0 + std::exp(-h_lg[t * E + e]));
            cands[e] = {sig[e] + h_bias[e], -e};
        }
        std::sort(cands.begin(), cands.end(), std::greater<>());
        double sum = 0.0;
        for (int k = 0; k < K; ++k) sum += sig[-cands[k].second];
        for (int k = 0; k < K; ++k) {
            int e = -cands[k].second;
            if (got_idx[t * K + k] != e) idx_ok = false;
            double rw = sig[e] / (sum + 1e-6);
            max_err = std::max(max_err, std::fabs(got_w[t * K + k] - rw));
        }
    }
    check_cond("LFM2-MoE Sigmoid+Bias Router Top-4 Indices", idx_ok);
    check_err("LFM2-MoE Sigmoid+Bias Router Norm Weights", max_err, 1e-6);
    (void)hipFree(d_lg); (void)hipFree(d_b); (void)hipFree(d_idx); (void)hipFree(d_w);
}

// 4. LFM3-VL Vision Conv2d + Axial RoPE + Slaney Mel + Registry Auto-Detect
void test_lfm_multimodal_and_registry() {
    // A) LFM3-VL Vision Conv2d
    const int gh = 4, gw = 4, M = 2, N = gh * gw, H = 64;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_bcx(N * 3 * H), h_w(H * 9);
    for (auto& v : h_bcx) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);

    auto tok_of = [&](int y, int x) { return ((y / M) * (gw / M) + (x / M)) * (M * M) + (y % M) * M + (x % M); };
    std::vector<float> ref(N * H, 0.0f);
    for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
            int t = tok_of(y, x);
            for (int c = 0; c < H; ++c) {
                double acc = 0.0;
                for (int ky = -1; ky <= 1; ++ky) {
                    for (int kx = -1; kx <= 1; ++kx) {
                        int ny = y + ky, nx = x + kx;
                        if (ny < 0 || ny >= gh || nx < 0 || nx >= gw) continue;
                        int nt = tok_of(ny, nx);
                        double bx = h_bcx[nt * 3 * H + c] * h_bcx[nt * 3 * H + 2 * H + c];
                        acc += bx * h_w[c * 9 + (ky + 1) * 3 + (kx + 1)];
                    }
                }
                ref[t * H + c] = static_cast<float>(h_bcx[t * 3 * H + H + c] * acc);
            }
        }
    }
    float *d_bcx = nullptr, *d_w = nullptr, *d_out = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_bcx, h_bcx.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_w,   h_w.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_bcx, h_bcx.data(), h_bcx.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_w,   h_w.data(),   h_w.size() * 4,   hipMemcpyHostToDevice));
    launch_lfm3_vis_conv2d(d_bcx, d_w, d_out, gh, gw, M, H, nullptr);
    std::vector<float> got(ref.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    double err_vc = 0.0;
    for (size_t i = 0; i < got.size(); ++i) err_vc = std::max<double>(err_vc, std::fabs(got[i] - ref[i]));
    check_err("LFM3-VL Vision Merge-Block Conv2d", err_vc, 1e-5);
    (void)hipFree(d_bcx); (void)hipFree(d_w); (void)hipFree(d_out);

    // B) LFM3-Omni Slaney 128-mel STFT + WAV PCM16 round-trip
    AudioClip clip;
    clip.sample_rate = 16000;
    clip.channels = 1;
    clip.pcm.resize(16000);
    for (int i = 0; i < 16000; ++i) clip.pcm[i] = 0.5f * std::sin(6.2831853f * 440.0f * i / 16000.0f);
    LfmAudioEncoderConfig acfg;
    std::vector<float> mel;
    int n_frames = 0;
    Lfm3AudioEncoder::compute_log_mel_slaney(clip, acfg, mel, n_frames);
    bool mel_finite = (n_frames == 99 && static_cast<int>(mel.size()) == 128 * 99);
    for (float v : mel) {
        uint32_t bits; std::memcpy(&bits, &v, 4);
        if ((bits & 0x7F800000u) == 0x7F800000u) mel_finite = false;
    }
    check_cond("LFM3-Omni 128-mel Slaney STFT (1s -> 99 frames)", mel_finite);

    auto wav = Lfm3SpeechDecoder::encode_wav_pcm16(clip);
    check_cond("LFM3-Omni WAV PCM16 RIFF header", wav.size() == 44 + 16000 * 2 && std::memcmp(wav.data(), "RIFF", 4) == 0);

    // C) ModelRegistry auto-detection: LFM3-Omni (contains nested lfm2!) must detect as LFM3, LFM2-MoE as LFM2
    check_cond("ModelRegistry detects LFM3-Omni (w/ nested lfm2) -> LFM3",
               ModelRegistry::detect_arch_from_json("{\"model_type\":\"lfm3_omni\",\"audio_encoder_config\":{\"text_config\":{\"model_type\":\"lfm2\"}}}") == ModelArch::LFM3);
    check_cond("ModelRegistry detects LFM2-MoE -> LFM2",
               ModelRegistry::detect_arch_from_json("{\"model_type\":\"lfm2_moe\",\"num_experts\":64}") == ModelArch::LFM2);
    check_cond("ModelRegistry detects LFM2-VL -> LFM2",
               ModelRegistry::detect_arch_from_json("{\"model_type\":\"lfm2_vl\"}") == ModelArch::LFM2);

    // D) LfmConfig auto-adjust intermediate_size check (LFM2 12288 -> 8192)
    auto l2cfg = LfmConfig::from_json_str(
        "{\"model_type\":\"lfm2\",\"hidden_size\":2048,\"intermediate_size\":12288,"
        "\"block_auto_adjust_ff_dim\":true,\"block_ffn_dim_multiplier\":1.0,\"block_multiple_of\":256,"
        "\"num_hidden_layers\":16,\"num_attention_heads\":32,\"num_key_value_heads\":8}");
    check_cond("LfmConfig LFM2 auto-adjust FF dim (12288 -> 8192)", l2cfg.intermediate_size == 8192 && !l2cfg.is_lfm3);
    // E) Direct GQA BF16 WMMA FlashAttention-2 (T=48: SigLIP2 hd=72 bidirectional & LFM3 hd=64 causal+sliding+gate)
    {
        std::mt19937 rng(991);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        struct DirectCase { const char* name; int T, nq, nkv, hd, win; bool causal, gated; };
        const DirectCase dcases[2] = {
            {"LFM2.5 SigLIP2 WMMA Direct GQA (hd=72 bidir)",  48, 4, 4, 72, 0,  false, false},
            {"LFM3 ViT/Audio WMMA Direct GQA (hd=64 SWA+gate)",48, 4, 2, 64, 16, true,  true},
        };
        for (const auto& dc : dcases) {
            std::vector<float> hq(dc.T * dc.nq * dc.hd), hk(dc.T * dc.nkv * dc.hd), hv(dc.T * dc.nkv * dc.hd);
            std::vector<float> hg(dc.T * dc.nq);
            for (auto& v : hq) v = dist(rng);
            for (auto& v : hk) v = dist(rng);
            for (auto& v : hv) v = dist(rng);
            for (auto& v : hg) v = dist(rng);

            std::vector<float> ref(dc.T * dc.nq * dc.hd, 0.0f);
            double scale = 1.0 / std::sqrt(double(dc.hd));
            for (int t = 0; t < dc.T; ++t) {
                int k0 = (dc.causal && dc.win > 0 && t >= dc.win) ? (t - dc.win + 1) : 0;
                int k1 = dc.causal ? (t + 1) : dc.T;
                for (int h = 0; h < dc.nq; ++h) {
                    int kvh = h / (dc.nq / dc.nkv);
                    double mx = -1e30;
                    std::vector<double> sc(k1 - k0);
                    for (int k = k0; k < k1; ++k) {
                        double dot = 0.0;
                        for (int d = 0; d < dc.hd; ++d)
                            dot += double(hq[(t * dc.nq + h) * dc.hd + d]) * hk[(k * dc.nkv + kvh) * dc.hd + d];
                        sc[k - k0] = dot * scale;
                        mx = std::max(mx, sc[k - k0]);
                    }
                    double ls = 0.0;
                    for (auto& s : sc) { s = std::exp(s - mx); ls += s; }
                    double gf = dc.gated ? (1.0 / (1.0 + std::exp(-double(hg[t * dc.nq + h])))) : 1.0;
                    for (int d = 0; d < dc.hd; ++d) {
                        double acc = 0.0;
                        for (int k = k0; k < k1; ++k) acc += (sc[k - k0] / ls) * hv[(k * dc.nkv + kvh) * dc.hd + d];
                        ref[(t * dc.nq + h) * dc.hd + d] = float(acc * gf);
                    }
                }
            }
            float *dq, *dk, *dv, *dg = nullptr, *dout;
            ROQ_HIP_CHECK(hipMalloc(&dq, hq.size() * 4)); ROQ_HIP_CHECK(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&dk, hk.size() * 4)); ROQ_HIP_CHECK(hipMemcpy(dk, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMalloc(&dv, hv.size() * 4)); ROQ_HIP_CHECK(hipMemcpy(dv, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));
            if (dc.gated) { ROQ_HIP_CHECK(hipMalloc(&dg, hg.size() * 4)); ROQ_HIP_CHECK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice)); }
            ROQ_HIP_CHECK(hipMalloc(&dout, ref.size() * 4));
            launch_lfm_direct_gqa(dq, dk, dv, dg, dout, dc.T, dc.nq, dc.nkv, dc.hd, dc.causal, dc.win, nullptr);
            std::vector<float> got(ref.size());
            ROQ_HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
            double merr = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) merr = std::max<double>(merr, std::fabs(got[i] - ref[i]));
            check_err(dc.name, merr, 5e-3);
            (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); if (dg) (void)hipFree(dg); (void)hipFree(dout);
        }
    }
}

} // namespace

int main() {
    printf("=== ROQ LFM3 / LFM2 AMD RDNA 4 (gfx1201) Kernel & Registry Unit Tests ===\n");
    test_shortconv(3); // LFM2 ShortConv-3
    test_shortconv(7); // LFM3 ShortConv-7
    test_lfm3_rope_and_gated_gqa();
    test_lfm2_moe_router();
    test_lfm_multimodal_and_registry();
    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
