// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hip_utils.h"
#include "roq/muse_glimmer_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace roq;

static float rbf16(float x) {
    uint32_t b; std::memcpy(&b, &x, 4);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    float o; std::memcpy(&o, &b, 4); return o;
}

static void check(bool ok, const char* name, float err) {
    if (!ok) { fprintf(stderr, "[FAIL] %s (max_err=%.6g)\n", name, err); std::exit(1); }
    printf("[PASS] %s (max_err=%.6g)\n", name, err);
}

int main() {
    verify_gfx1201_devices(1);
    ROQ_HIP_CHECK(hipSetDevice(0));
    hipStream_t stream;
    ROQ_HIP_CHECK(hipStreamCreate(&stream));

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Centered RMSNorm (+1) & Post-Norm Residual Add + Pre-Norm fused parity
    {
        const int T = 4, H = 6656;
        const float eps1 = 1e-8f, eps2 = 1e-5f;
        std::vector<float> res(T * H), sub(T * H), pw(H), nw(H);
        for (auto& v : res) v = rbf16(dist(rng));
        for (auto& v : sub) v = rbf16(0.5f * dist(rng));
        for (auto& v : pw)  v = rbf16(0.1f * dist(rng));
        for (auto& v : nw)  v = rbf16(0.1f * dist(rng));

        std::vector<float> ref_res = res, ref_next(T * H);
        for (int t = 0; t < T; ++t) {
            double ss1 = 0.0;
            for (int d = 0; d < H; ++d) { float v = sub[t * H + d]; ss1 += v * v; }
            float rs1 = 1.0f / std::sqrt(static_cast<float>(ss1 / H) + eps1);
            double ss2 = 0.0;
            for (int d = 0; d < H; ++d) {
                float pn = rbf16(sub[t * H + d] * rs1 * (1.0f + pw[d]));
                float rv = rbf16(ref_res[t * H + d] + pn);
                ref_res[t * H + d] = rv;
                ss2 += rv * rv;
            }
            float rs2 = 1.0f / std::sqrt(static_cast<float>(ss2 / H) + eps2);
            for (int d = 0; d < H; ++d) ref_next[t * H + d] = rbf16(ref_res[t * H + d] * rs2 * (1.0f + nw[d]));
        }

        float *dr, *ds, *dpw, *dnw, *dn;
        ROQ_HIP_CHECK(hipMalloc(&dr, res.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&ds, sub.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dpw, pw.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dnw, nw.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dn, ref_next.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(dr, res.data(), res.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(ds, sub.data(), sub.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dpw, pw.data(), pw.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dnw, nw.data(), nw.size() * 4, hipMemcpyHostToDevice));
        launch_mg_postnorm_add_prenorm(dr, ds, dpw, eps1, dnw, eps2, dn, T, H, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got_res(T * H), got_next(T * H);
        ROQ_HIP_CHECK(hipMemcpy(got_res.data(), dr, got_res.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got_next.data(), dn, got_next.size() * 4, hipMemcpyDeviceToHost));
        float err = 0.0f;
        for (size_t i = 0; i < got_res.size(); ++i) {
            err = std::max(err, std::fabs(got_res[i] - ref_res[i]));
            err = std::max(err, std::fabs(got_next[i] - ref_next[i]));
        }
        check(err < 1e-2f, "MuseGlimmer Centered PostNorm(1e-8) + Add + PreNorm(1e-5) parity", err);
        (void)hipFree(dr); (void)hipFree(ds); (void)hipFree(dpw); (void)hipFree(dnw); (void)hipFree(dn);
    }

    // 2. Weightless QK-Norm (q*3.87) + NoPE/RoPE + GQA Direct vs Split-K + Sigmoid(Gate) parity
    {
        const int local_q = 16, local_kv = 1, T = 2100;
        const int stride = (local_q * 2 + local_kv * 2) * 128;
        MuseGlimmerLayerKVCache kv;
        kv.allocate(2200, 2200, local_kv, false, KVCodec::BF16, 0);

        std::vector<float> qkvg(stride);
        float *dqkvg, *dout1, *dout2, *dsplit;
        ROQ_HIP_CHECK(hipMalloc(&dqkvg, stride * 4));
        ROQ_HIP_CHECK(hipMalloc(&dout1, local_q * 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dout2, local_q * 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsplit, 4 * local_q * 64 * 130 * 4));

        // Populate 2100 tokens so Split-K triggers cleanly on token 2099
        for (int p = 0; p < T; ++p) {
            for (auto& v : qkvg) v = rbf16(0.25f * dist(rng));
            ROQ_HIP_CHECK(hipMemcpy(dqkvg, qkvg.data(), stride * 4, hipMemcpyHostToDevice));
            launch_mg_qkv_prep_and_kv_write(dqkvg, kv, 1, p, nullptr, local_q, local_kv, 1e-5f, 3.87f, 0.0f, stream);
        }
        launch_mg_gqa_attn_gate(dqkvg, kv, dout1, nullptr, 1, T - 1, nullptr, local_q, local_kv, 0, stream);
        launch_mg_gqa_attn_gate(dqkvg, kv, dout2, dsplit,  1, T - 1, nullptr, local_q, local_kv, 0, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> o1(local_q * 128), o2(local_q * 128);
        ROQ_HIP_CHECK(hipMemcpy(o1.data(), dout1, o1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(o2.data(), dout2, o2.size() * 4, hipMemcpyDeviceToHost));
        float err = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) err = std::max(err, std::fabs(o1[i] - o2[i]));
        check(err < 1e-2f, "MuseGlimmer NoPE GQA Direct vs Split-K + Sigmoid(Gate) parity (ctx=2100)", err);

        kv.free_all(0);
        (void)hipFree(dqkvg); (void)hipFree(dout1); (void)hipFree(dout2); (void)hipFree(dsplit);
    }

    // 2B. gfx1201 BF16 WMMA FA2 Prefill (Global + Local SWA, BF16 + FP8, Pow2 + NonPow2) + 8-Warp Batch Decode parity
    {
        const int local_q = 16, local_kv = 2, T = 83, pos0 = 100;
        const int stride = (local_q * 2 + local_kv * 2) * 128;
        const int tot = pos0 + T;
        std::vector<float> qkvg_all(static_cast<size_t>(tot) * stride);
        for (auto& v : qkvg_all) v = rbf16(0.25f * dist(rng));

        struct Case { const char* name; KVCodec kvc; bool is_local; int cap; int swa; float rope; };
        Case cases[] = {
            {"WMMA_BF16_Global",      KVCodec::BF16, false, 256,  0,    0.0f},
            {"WMMA_FP8_SWA64_Pow2",   KVCodec::FP8,  true,  128, 64, 10000.0f},
            {"WMMA_FP8_SWA64_NonP2",  KVCodec::FP8,  true,  192, 64, 10000.0f},
        };
        for (const auto& cs : cases) {
            MuseGlimmerLayerKVCache kv;
            kv.allocate(cs.cap, cs.cap, local_kv, cs.is_local, cs.kvc, 0);
            float *dq, *dwmma, *dref;
            ROQ_HIP_CHECK(hipMalloc(&dq, qkvg_all.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dwmma, static_cast<size_t>(T) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dref,  static_cast<size_t>(T) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMemcpy(dq, qkvg_all.data(), qkvg_all.size() * 4, hipMemcpyHostToDevice));

            launch_mg_qkv_prep_and_kv_write(dq, kv, pos0, 0, nullptr, local_q, local_kv, 1e-5f, 3.87f, cs.rope, stream);
            launch_mg_qkv_prep_and_kv_write(dq + static_cast<size_t>(pos0) * stride, kv, T, pos0, nullptr,
                                            local_q, local_kv, 1e-5f, 3.87f, cs.rope, stream);
            // WMMA FA2 path (T=83 >= 16)
            launch_mg_gqa_attn_gate(dq + static_cast<size_t>(pos0) * stride, kv, dwmma, nullptr,
                                    T, pos0, nullptr, local_q, local_kv, cs.swa, stream);
            // Reference scalar direct path (row-by-row T=1, d_split=nullptr)
            for (int t = 0; t < T; ++t) {
                launch_mg_gqa_attn_gate(dq + static_cast<size_t>(pos0 + t) * stride, kv,
                                        dref + static_cast<size_t>(t) * local_q * 128, nullptr,
                                        1, pos0 + t, nullptr, local_q, local_kv, cs.swa, stream);
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> o_wmma(static_cast<size_t>(T) * local_q * 128), o_ref(o_wmma.size());
            ROQ_HIP_CHECK(hipMemcpy(o_wmma.data(), dwmma, o_wmma.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(o_ref.data(),  dref,  o_ref.size() * 4,  hipMemcpyDeviceToHost));
            float err = 0.0f;
            for (size_t i = 0; i < o_wmma.size(); ++i) err = std::max(err, std::fabs(o_wmma[i] - o_ref[i]));
            check(err < 1.5e-2f, cs.name, err);

            // Also test 8-warp batch decode kernel on 4 tokens from this populated KV cache!
            const int B = 4;
            uint8_t* hk[B] = {kv.d_k_data, kv.d_k_data, kv.d_k_data, kv.d_k_data};
            uint8_t* hv[B] = {kv.d_v_data, kv.d_v_data, kv.d_v_data, kv.d_v_data};
            __half* hks[B] = {kv.d_k_scale, kv.d_k_scale, kv.d_k_scale, kv.d_k_scale};
            __half* hvs[B] = {kv.d_v_scale, kv.d_v_scale, kv.d_v_scale, kv.d_v_scale};
            int32_t hpos[B] = {pos0 + 0, pos0 + 1, pos0 + 2, pos0 + 3};
            int32_t hcap[B] = {cs.cap, cs.cap, cs.cap, cs.cap};
            uint8_t **dbk, **dbv; __half **dbks, **dbvs; int32_t *dbpos, *dbcap; float *dbout;
            ROQ_HIP_CHECK(hipMalloc(&dbk, sizeof(hk))); ROQ_HIP_CHECK(hipMalloc(&dbv, sizeof(hv)));
            ROQ_HIP_CHECK(hipMalloc(&dbks, sizeof(hks))); ROQ_HIP_CHECK(hipMalloc(&dbvs, sizeof(hvs)));
            ROQ_HIP_CHECK(hipMalloc(&dbpos, sizeof(hpos))); ROQ_HIP_CHECK(hipMalloc(&dbcap, sizeof(hcap)));
            ROQ_HIP_CHECK(hipMalloc(&dbout, static_cast<size_t>(B) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMemcpy(dbk, hk, sizeof(hk), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dbv, hv, sizeof(hv), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dbks, hks, sizeof(hks), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dbvs, hvs, sizeof(hvs), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dbpos, hpos, sizeof(hpos), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dbcap, hcap, sizeof(hcap), hipMemcpyHostToDevice));
            launch_mg_gqa_attn_gate_batch(dq + static_cast<size_t>(pos0) * stride,
                                          dbk, dbv, dbks, dbvs, dbpos, dbcap,
                                          cs.kvc, cs.is_local, cs.swa, dbout, B, local_q, local_kv, stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> o_bat(static_cast<size_t>(B) * local_q * 128);
            ROQ_HIP_CHECK(hipMemcpy(o_bat.data(), dbout, o_bat.size() * 4, hipMemcpyDeviceToHost));
            float berr = 0.0f;
            for (size_t i = 0; i < o_bat.size(); ++i) berr = std::max(berr, std::fabs(o_bat[i] - o_ref[i]));
            check(berr < 1e-2f, "MuseGlimmer 8-Warp Batch Decode parity", berr);

            (void)hipFree(dbk); (void)hipFree(dbv); (void)hipFree(dbks); (void)hipFree(dbvs);
            (void)hipFree(dbpos); (void)hipFree(dbcap); (void)hipFree(dbout);
            kv.free_all(0);
            (void)hipFree(dq); (void)hipFree(dwmma); (void)hipFree(dref);
        }
    }

    // 2C. Token-Major Grouped GQA-16 Prefill (local_q = 16 * local_kv, >= 64 CTAs) parity vs scalar reference
    //     Covers TP=1 (32Q/2KV) & TP=2 (16Q/1KV), BF16 Global, FP8 SWA Pow2 & NonPow2, and non-64-aligned pos0!
    {
        struct GCase { const char* name; int lq; int lkv; int T; int pos0; KVCodec kvc; bool is_local; int cap; int swa; float rope; };
        GCase gcases[] = {
            {"GroupedGQA16_TP2_BF16_Global_T259",     16, 1, 259, 100, KVCodec::BF16, false,  512,  0,    0.0f},
            {"GroupedGQA16_TP1_FP8_Global_T135",      32, 2, 135, 135, KVCodec::FP8,  false,  512,  0,    0.0f},
            {"GroupedGQA16_TP2_FP8_SWA64_Pow2_T263",  16, 1, 263, 103, KVCodec::FP8,  true,   128, 64, 10000.0f},
            {"GroupedGQA16_TP1_BF16_SWA64_NonP2_T131",32, 2, 131, 109, KVCodec::BF16, true,   192, 64, 10000.0f},
        };
        for (const auto& cs : gcases) {
            const int stride = (cs.lq * 2 + cs.lkv * 2) * 128;
            const int tot = cs.pos0 + cs.T;
            std::vector<float> qkvg_all(static_cast<size_t>(tot) * stride);
            for (auto& v : qkvg_all) v = rbf16(0.25f * dist(rng));

            MuseGlimmerLayerKVCache kv;
            kv.allocate(cs.cap, cs.cap, cs.lkv, cs.is_local, cs.kvc, 0);
            float *dq, *dgrp, *dref;
            ROQ_HIP_CHECK(hipMalloc(&dq, qkvg_all.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dgrp, static_cast<size_t>(cs.T) * cs.lq * 128 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dref, static_cast<size_t>(cs.T) * cs.lq * 128 * 4));
            ROQ_HIP_CHECK(hipMemcpy(dq, qkvg_all.data(), qkvg_all.size() * 4, hipMemcpyHostToDevice));

            launch_mg_qkv_prep_and_kv_write(dq, kv, cs.pos0, 0, nullptr, cs.lq, cs.lkv, 1e-5f, 3.87f, cs.rope, stream);
            launch_mg_qkv_prep_and_kv_write(dq + static_cast<size_t>(cs.pos0) * stride, kv, cs.T, cs.pos0, nullptr,
                                            cs.lq, cs.lkv, 1e-5f, 3.87f, cs.rope, stream);
            launch_mg_gqa_attn_gate(dq + static_cast<size_t>(cs.pos0) * stride, kv, dgrp, nullptr,
                                    cs.T, cs.pos0, nullptr, cs.lq, cs.lkv, cs.swa, stream);
            for (int t = 0; t < cs.T; ++t) {
                launch_mg_gqa_attn_gate(dq + static_cast<size_t>(cs.pos0 + t) * stride, kv,
                                        dref + static_cast<size_t>(t) * cs.lq * 128, nullptr,
                                        1, cs.pos0 + t, nullptr, cs.lq, cs.lkv, cs.swa, stream);
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> o_grp(static_cast<size_t>(cs.T) * cs.lq * 128), o_ref(o_grp.size());
            ROQ_HIP_CHECK(hipMemcpy(o_grp.data(), dgrp, o_grp.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(o_ref.data(), dref, o_ref.size() * 4, hipMemcpyDeviceToHost));
            float err = 0.0f;
            for (size_t i = 0; i < o_grp.size(); ++i) err = std::max(err, std::fabs(o_grp[i] - o_ref[i]));
            check(err < 1.5e-2f, cs.name, err);
            kv.free_all(0);
            (void)hipFree(dq); (void)hipFree(dgrp); (void)hipFree(dref);
        }
    }

    // 3. SwiGLU + Pre-scaled Softcap (output_multiplier=0.196116, cap=20.0) parity
    {
        const int T = 2, V = 4096;
        std::vector<float> lg(T * V);
        for (auto& v : lg) v = rbf16(10.0f * dist(rng));
        float *dlg;
        ROQ_HIP_CHECK(hipMalloc(&dlg, lg.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(dlg, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
        const float mult = 0.19611613513818404f, cap = 20.0f;
        launch_mg_logit_softcap(dlg, T, V, mult, cap, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got(T * V);
        ROQ_HIP_CHECK(hipMemcpy(got.data(), dlg, got.size() * 4, hipMemcpyDeviceToHost));
        float err = 0.0f;
        for (size_t i = 0; i < lg.size(); ++i) {
            float ref = cap * std::tanh(lg[i] * (mult / cap));
            err = std::max(err, std::fabs(got[i] - ref));
        }
        check(err < 1e-5f, "MuseGlimmer Pre-Scaled Logit Softcap (mult=0.196116, cap=20.0) parity", err);
        (void)hipFree(dlg);
    }

    // 4. Native gfx1201 BF16 WMMA GEMM (launch_bf16_linear IM=1/IM=2, tail N/K, accumulate)
    {
        struct Case { int M, N, K; bool acc; };
        const Case cases[] = {
            {2,  64,  48, false},
            {17, 133, 256, false},
            {65, 133, 256, true},
        };
        for (const auto& cs : cases) {
            std::vector<float> hx(static_cast<size_t>(cs.M) * cs.K);
            std::vector<uint16_t> hw(static_cast<size_t>(cs.N) * cs.K);
            std::vector<float> hy0(static_cast<size_t>(cs.M) * cs.N, cs.acc ? 0.25f : 0.0f);
            for (auto& v : hx) v = rbf16(0.5f * dist(rng));
            for (auto& w : hw) {
                float f = rbf16(0.5f * dist(rng));
                uint32_t b; std::memcpy(&b, &f, 4); w = static_cast<uint16_t>(b >> 16);
            }
            float *dx, *dy; uint16_t *dw;
            ROQ_HIP_CHECK(hipMalloc(&dx, hx.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dw, hw.size() * 2));
            ROQ_HIP_CHECK(hipMalloc(&dy, hy0.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dy, hy0.data(), hy0.size() * 4, hipMemcpyHostToDevice));

            launch_bf16_linear(dx, dw, dy, cs.M, cs.N, cs.K, stream, cs.acc);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> got(hy0.size());
            ROQ_HIP_CHECK(hipMemcpy(got.data(), dy, got.size() * 4, hipMemcpyDeviceToHost));

            float mx = 0.0f;
            for (int m = 0; m < cs.M; ++m) {
                for (int n = 0; n < cs.N; ++n) {
                    double s = cs.acc ? hy0[static_cast<size_t>(m) * cs.N + n] : 0.0;
                    for (int k = 0; k < cs.K; ++k) {
                        uint32_t wb = static_cast<uint32_t>(hw[static_cast<size_t>(n) * cs.K + k]) << 16;
                        float wf; std::memcpy(&wf, &wb, 4);
                        s += static_cast<double>(hx[static_cast<size_t>(m) * cs.K + k]) * static_cast<double>(wf);
                    }
                    mx = std::max(mx, std::fabs(got[static_cast<size_t>(m) * cs.N + n] - static_cast<float>(s)));
                }
            }
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "BF16 WMMA Linear M=%d N=%d K=%d acc=%d", cs.M, cs.N, cs.K, cs.acc ? 1 : 0);
            check(mx < 1e-3f, lbl, mx);
            (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(dy);
        }
    }

    // 5. DFlash-2 Fused Residual Add + Standard Qwen3 RMSNorm parity
    {
        const int T = 16, H = 6656;
        const float eps = 1e-5f;
        std::vector<float> res(T * H), sub(T * H), w(H);
        for (auto& v : res) v = rbf16(dist(rng));
        for (auto& v : sub) v = rbf16(0.5f * dist(rng));
        for (auto& v : w)   v = rbf16(0.8f + 0.2f * dist(rng));
        std::vector<float> ref_res = res, ref_out(T * H);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < H; ++d) {
                float rv = rbf16(ref_res[t * H + d] + sub[t * H + d]);
                ref_res[t * H + d] = rv;
                ss += static_cast<double>(rv) * rv;
            }
            float rs = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
            for (int d = 0; d < H; ++d) ref_out[t * H + d] = rbf16(ref_res[t * H + d] * rs * w[d]);
        }
        float *dr, *ds, *dw, *dout;
        ROQ_HIP_CHECK(hipMalloc(&dr, res.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&ds, sub.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dw, w.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dout, ref_out.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(dr, res.data(), res.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(ds, sub.data(), sub.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dw, w.data(), w.size() * 4, hipMemcpyHostToDevice));
        launch_mg_dflash_res_add_std_rmsnorm(dr, ds, dw, dout, T, H, eps, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> gr(T * H), go(T * H);
        ROQ_HIP_CHECK(hipMemcpy(gr.data(), dr, gr.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(go.data(), dout, go.size() * 4, hipMemcpyDeviceToHost));
        float err = 0.0f;
        for (size_t i = 0; i < gr.size(); ++i) {
            err = std::max(err, std::fabs(gr[i] - ref_res[i]));
            err = std::max(err, std::fabs(go[i] - ref_out[i]));
        }
        check(err < 1e-2f, "DFlash-2 Residual Add + Standard RMSNorm parity", err);
        (void)hipFree(dr); (void)hipFree(ds); (void)hipFree(dw); (void)hipFree(dout);
    }

    // 6. DFlash-2 Grouped Dynamic Causal Conv (side=0 & side=1, taps=2, group=16, block=16) parity
    {
        const int T = 16, H = 6656, grp = 16, G = H / grp, blk = 16;
        std::vector<float> x(T * H), coeff(T * 4 * G), base(4 * H);
        for (auto& v : x)     v = rbf16(0.5f * dist(rng));
        for (auto& v : coeff) v = rbf16(0.1f * dist(rng));
        for (auto& v : base)  v = rbf16(0.3f * dist(rng));

        float *dx, *dc, *db, *dout;
        ROQ_HIP_CHECK(hipMalloc(&dx, x.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dc, coeff.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&db, base.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dout, x.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dc, coeff.data(), coeff.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(db, base.data(), base.size() * 4, hipMemcpyHostToDevice));

        for (int side = 0; side < 2; ++side) {
            launch_mg_dflash_grouped_conv(dx, dc, db, dout, side, T, H, grp, blk, stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> got(T * H);
            ROQ_HIP_CHECK(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
            float err = 0.0f;
            for (int r = 0; r < T; ++r) {
                for (int c = 0; c < H; ++c) {
                    int g = c / grp;
                    float b0 = base[(side * 2 + 0) * H + c];
                    float d0 = coeff[(r * 4 + side * 2 + 0) * G + g];
                    float acc = (b0 + d0) * x[r * H + c];
                    if ((r % blk) >= 1) {
                        float b1 = base[(side * 2 + 1) * H + c];
                        float d1 = coeff[(r * 4 + side * 2 + 1) * G + g];
                        acc += (b1 + d1) * x[(r - 1) * H + c];
                    }
                    err = std::max(err, std::fabs(got[r * H + c] - rbf16(acc)));
                }
            }
            char lbl[96];
            snprintf(lbl, sizeof(lbl), "DFlash-2 Grouped Dynamic Conv (side=%d) parity", side);
            check(err < 1e-3f, lbl, err);
        }
        (void)hipFree(dx); (void)hipFree(dc); (void)hipFree(db); (void)hipFree(dout);
    }

    // 7. DFlash-2 Context KV Ring Store + Query Norm/RoPE + Non-Causal SWA WMMA Attention (with wrapped ring & d_pos_ptr!)
    {
        const int num_layers = 2, ring_cap = 64, sw = 48;
        const int local_q = 16, local_kv = 4, T_ctx = 95, T_q = 16;
        const float eps = 1e-5f, rope_theta = 500000.0f;
        const int ctx_stride = num_layers * 2 * local_kv * 128;
        const int qkv_stride = (local_q + 2 * local_kv) * 128;

        std::vector<float> h_ctx_kv(static_cast<size_t>(T_ctx) * ctx_stride);
        std::vector<float> h_qkv(static_cast<size_t>(T_q) * qkv_stride);
        std::vector<float> h_knorms(num_layers * 128), h_qnorm(128);
        for (auto& v : h_ctx_kv) v = rbf16(0.25f * dist(rng));
        for (auto& v : h_qkv)    v = rbf16(0.25f * dist(rng));
        for (auto& v : h_knorms) v = rbf16(0.9f + 0.1f * dist(rng));
        for (auto& v : h_qnorm)  v = rbf16(0.9f + 0.1f * dist(rng));

        auto norm_rope_cpu = [&](const float* in, const float* w, int pos, float out[128]) {
            double ss = 0.0;
            for (int d = 0; d < 128; ++d) { float v = rbf16(in[d]); ss += static_cast<double>(v) * v; }
            float rs = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + eps);
            float tmp[128];
            for (int d = 0; d < 128; ++d) tmp[d] = rbf16(rbf16(in[d]) * rs * w[d]);
            for (int i = 0; i < 64; ++i) {
                float freq = static_cast<float>(pos) * std::pow(rope_theta, -static_cast<float>(2 * i) / 128.0f);
                float c = std::cos(freq), s = std::sin(freq);
                out[i]      = rbf16(tmp[i] * c - tmp[i + 64] * s);
                out[i + 64] = rbf16(tmp[i + 64] * c + tmp[i] * s);
            }
        };

        // CPU reference for layer 1
        const int test_l = 1;
        std::vector<float> ref_k_all(static_cast<size_t>(T_ctx + T_q) * local_kv * 128, 0.0f);
        std::vector<float> ref_v_all(static_cast<size_t>(T_ctx + T_q) * local_kv * 128, 0.0f);
        std::vector<float> ref_q_all(static_cast<size_t>(T_q) * local_q * 128, 0.0f);
        for (int p = 0; p < T_ctx; ++p) {
            for (int hk = 0; hk < local_kv; ++hk) {
                const float* ksrc = &h_ctx_kv[static_cast<size_t>(p) * ctx_stride + test_l * 2 * local_kv * 128 + hk * 128];
                const float* vsrc = ksrc + local_kv * 128;
                norm_rope_cpu(ksrc, &h_knorms[test_l * 128], p, &ref_k_all[(static_cast<size_t>(p) * local_kv + hk) * 128]);
                for (int d = 0; d < 128; ++d) ref_v_all[(static_cast<size_t>(p) * local_kv + hk) * 128 + d] = rbf16(vsrc[d]);
            }
        }
        for (int r = 0; r < T_q; ++r) {
            const float* row = &h_qkv[static_cast<size_t>(r) * qkv_stride];
            for (int h = 0; h < local_q; ++h) {
                norm_rope_cpu(row + h * 128, h_qnorm.data(), T_ctx + r, &ref_q_all[(static_cast<size_t>(r) * local_q + h) * 128]);
            }
            for (int hk = 0; hk < local_kv; ++hk) {
                norm_rope_cpu(row + (local_q + hk) * 128, &h_knorms[test_l * 128], T_ctx + r,
                              &ref_k_all[(static_cast<size_t>(T_ctx + r) * local_kv + hk) * 128]);
                for (int d = 0; d < 128; ++d) {
                    ref_v_all[(static_cast<size_t>(T_ctx + r) * local_kv + hk) * 128 + d] =
                        rbf16(row[(local_q + local_kv + hk) * 128 + d]);
                }
            }
        }
        std::vector<float> ref_out(static_cast<size_t>(T_q) * local_q * 128, 0.0f);
        const float sc = 1.0f / std::sqrt(128.0f);
        for (int r = 0; r < T_q; ++r) {
            int q_pos = T_ctx + r;
            int k0 = std::max(0, q_pos - sw + 1);
            int k1 = T_ctx + T_q; // non-causal: attends to all 16 query tokens!
            for (int h = 0; h < local_q; ++h) {
                int hk = h / (local_q / local_kv);
                const float* qp = &ref_q_all[(static_cast<size_t>(r) * local_q + h) * 128];
                std::vector<float> scores(k1 - k0);
                float mx = -1e30f;
                for (int p = k0; p < k1; ++p) {
                    const float* kp = &ref_k_all[(static_cast<size_t>(p) * local_kv + hk) * 128];
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += static_cast<double>(qp[d]) * kp[d];
                    scores[p - k0] = static_cast<float>(dot) * sc;
                    mx = std::max(mx, scores[p - k0]);
                }
                double lsum = 0.0;
                for (float& s : scores) { s = std::exp(s - mx); lsum += s; }
                for (int d = 0; d < 128; ++d) {
                    double acc = 0.0;
                    for (int p = k0; p < k1; ++p) {
                        acc += scores[p - k0] * ref_v_all[(static_cast<size_t>(p) * local_kv + hk) * 128 + d];
                    }
                    ref_out[(static_cast<size_t>(r) * local_q + h) * 128 + d] = rbf16(static_cast<float>(acc / lsum));
                }
            }
        }

        float *d_ctx_kv, *d_qkv, *d_knorms, *d_qnorm, *d_out;
        uint16_t *d_kr, *d_vr;
        int32_t *d_pos;
        const size_t ring_elems = static_cast<size_t>(num_layers) * ring_cap * local_kv * 128;
        ROQ_HIP_CHECK(hipMalloc(&d_ctx_kv, h_ctx_kv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_knorms, h_knorms.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qnorm, h_qnorm.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out, ref_out.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_kr, ring_elems * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_vr, ring_elems * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMemcpy(d_ctx_kv, h_ctx_kv.data(), h_ctx_kv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_knorms, h_knorms.data(), h_knorms.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_qnorm, h_qnorm.data(), h_qnorm.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_pos, &T_ctx, sizeof(int32_t), hipMemcpyHostToDevice));

        launch_mg_dflash_ctx_kv_store(d_ctx_kv, d_knorms, d_kr, d_vr, num_layers, ring_cap,
                                      T_ctx, 0, nullptr, local_kv, eps, rope_theta, stream);
        launch_mg_dflash_qkv_norm_rope(d_qkv, d_qnorm, d_knorms + test_l * 128,
                                       T_q, 0, d_pos, local_q, local_kv, eps, rope_theta, stream);
        const size_t layer_off = static_cast<size_t>(test_l) * ring_cap * local_kv * 128;
        launch_mg_dflash_attn_wmma(d_qkv, d_kr + layer_off, d_vr + layer_off, d_out,
                                   ring_cap, sw, T_q, 0, d_pos, local_q, local_kv, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got(ref_out.size());
        ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
        float err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) err = std::max(err, std::fabs(got[i] - ref_out[i]));
        check(err < 1.5e-2f, "DFlash-2 Ring Store + QKV Norm/RoPE + Non-Causal SWA WMMA Attn parity", err);

        // 7b. Split-K DFlash-2 WMMA Attention parity (128-block Split-K vs CPU ref!)
        float* d_df_split = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_df_split, static_cast<size_t>(16) * local_q * 8 * 130 * 4));
        launch_mg_dflash_attn_wmma(d_qkv, d_kr + layer_off, d_vr + layer_off, d_out,
                                   ring_cap, sw, T_q, 0, d_pos, local_q, local_kv, stream, d_df_split);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
        float sk_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) sk_err = std::max(sk_err, std::fabs(got[i] - ref_out[i]));
        check(sk_err < 1.5e-2f, "DFlash-2 Split-K Non-Causal SWA WMMA Attn parity", sk_err);
        (void)hipFree(d_df_split);
        (void)hipFree(d_ctx_kv); (void)hipFree(d_qkv); (void)hipFree(d_knorms); (void)hipFree(d_qnorm);
        (void)hipFree(d_out); (void)hipFree(d_kr); (void)hipFree(d_vr); (void)hipFree(d_pos);
    }

    // 8. Target T=16 WMMA FA2 with dynamic d_pos_ptr (for Static HIP Graph DFlash-2 verify!)
    {
        const int local_q = 16, local_kv = 1, pos0 = 70, T = 16, sw = 64, cap = 128;
        const int stride = (local_q * 2 + local_kv * 2) * 128;
        std::vector<float> qkvg(static_cast<size_t>(pos0 + T) * stride);
        for (auto& v : qkvg) v = rbf16(0.25f * dist(rng));
        MuseGlimmerLayerKVCache kv;
        kv.allocate(cap, cap, local_kv, true, KVCodec::FP8, 0);
        float *dq, *dwmma, *dref; int32_t *dpos;
        ROQ_HIP_CHECK(hipMalloc(&dq, qkvg.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dwmma, static_cast<size_t>(T) * local_q * 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dref,  static_cast<size_t>(T) * local_q * 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dpos, sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMemcpy(dq, qkvg.data(), qkvg.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dpos, &pos0, sizeof(int32_t), hipMemcpyHostToDevice));

        launch_mg_qkv_prep_and_kv_write(dq, kv, pos0, 0, nullptr, local_q, local_kv, 1e-5f, 3.87f, 500000.0f, stream);
        launch_mg_qkv_prep_and_kv_write(dq + static_cast<size_t>(pos0) * stride, kv, T, 0, dpos,
                                        local_q, local_kv, 1e-5f, 3.87f, 500000.0f, stream);
        launch_mg_gqa_attn_gate(dq + static_cast<size_t>(pos0) * stride, kv, dwmma, nullptr,
                                T, 0, dpos, local_q, local_kv, sw, stream);
        for (int t = 0; t < T; ++t) {
            launch_mg_gqa_attn_gate(dq + static_cast<size_t>(pos0 + t) * stride, kv,
                                    dref + static_cast<size_t>(t) * local_q * 128, nullptr,
                                    1, pos0 + t, nullptr, local_q, local_kv, sw, stream);
        }
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> o1(static_cast<size_t>(T) * local_q * 128), o2(o1.size());
        ROQ_HIP_CHECK(hipMemcpy(o1.data(), dwmma, o1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(o2.data(), dref,  o2.size() * 4, hipMemcpyDeviceToHost));
        float err = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) err = std::max(err, std::fabs(o1[i] - o2[i]));
        check(err < 1.5e-2f, "Target T=16 WMMA FA2 dynamic d_pos_ptr parity", err);
        kv.free_all(0);
        (void)hipFree(dq); (void)hipFree(dwmma); (void)hipFree(dref); (void)hipFree(dpos);
    }

    // 8B. GQA-16 Packed Split-K FP16->FP32 WMMA: BIT-EXACT (0.000000) T=1 == T=8 == T=16 parity + FP32 reference!
    {
        struct Case { const char* name; KVCodec kvc; bool is_local; int cap; int swa; float rope; int pos0; };
        const Case cases[] = {
            {"GQA16_SplitK_FP8_SWA_Pow2",   KVCodec::FP8,  true,  128, 64, 500000.0f, 170},
            {"GQA16_SplitK_FP8_Global",     KVCodec::FP8,  false, 512,  0,      0.0f, 300},
            {"GQA16_SplitK_BF16_Global",    KVCodec::BF16, false, 512,  0,      0.0f, 300},
        };
        const int local_q = 16, local_kv = 1, T16 = 16, T8 = 8;
        const int stride = (local_q * 2 + local_kv * 2) * 128;
        float* dsplit = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&dsplit, static_cast<size_t>(16) * local_q * 64 * 130 * 4));
        for (const auto& cs : cases) {
            std::vector<float> qkvg(static_cast<size_t>(cs.pos0 + T16) * stride);
            for (auto& v : qkvg) v = rbf16(0.25f * dist(rng));
            MuseGlimmerLayerKVCache kv;
            kv.allocate(cs.cap, cs.cap, local_kv, cs.is_local, cs.kvc, 0);
            float *dq, *do1, *do8, *do16, *dref; int32_t *dpos;
            ROQ_HIP_CHECK(hipMalloc(&dq,   qkvg.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&do1,  static_cast<size_t>(T16) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMalloc(&do8,  static_cast<size_t>(T8)  * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMalloc(&do16, static_cast<size_t>(T16) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dref, static_cast<size_t>(T16) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dpos, sizeof(int32_t)));
            ROQ_HIP_CHECK(hipMemcpy(dq, qkvg.data(), qkvg.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dpos, &cs.pos0, sizeof(int32_t), hipMemcpyHostToDevice));

            launch_mg_qkv_prep_and_kv_write(dq, kv, cs.pos0, 0, nullptr, local_q, local_kv, 1e-5f, 3.87f, cs.rope, stream);
            launch_mg_qkv_prep_and_kv_write(dq + static_cast<size_t>(cs.pos0) * stride, kv, T16, 0, dpos,
                                            local_q, local_kv, 1e-5f, 3.87f, cs.rope, stream);

            // T=16, T=8, T=1 via GQA-16 Split-K WMMA, and scalar FP32 reference (d_split=nullptr)
            launch_mg_gqa_attn_gate(dq + static_cast<size_t>(cs.pos0) * stride, kv, do16, dsplit,
                                    T16, 0, dpos, local_q, local_kv, cs.swa, stream);
            launch_mg_gqa_attn_gate(dq + static_cast<size_t>(cs.pos0) * stride, kv, do8, dsplit,
                                    T8, 0, dpos, local_q, local_kv, cs.swa, stream);
            for (int t = 0; t < T16; ++t) {
                launch_mg_gqa_attn_gate(dq + static_cast<size_t>(cs.pos0 + t) * stride, kv,
                                        do1 + static_cast<size_t>(t) * local_q * 128, dsplit,
                                        1, cs.pos0 + t, nullptr, local_q, local_kv, cs.swa, stream);
                launch_mg_gqa_attn_gate(dq + static_cast<size_t>(cs.pos0 + t) * stride, kv,
                                        dref + static_cast<size_t>(t) * local_q * 128, nullptr,
                                        1, cs.pos0 + t, nullptr, local_q, local_kv, cs.swa, stream);
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> o1(static_cast<size_t>(T16) * local_q * 128), o8(static_cast<size_t>(T8) * local_q * 128),
                               o16(o1.size()), oref(o1.size());
            ROQ_HIP_CHECK(hipMemcpy(o1.data(),   do1,  o1.size() * 4,   hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(o8.data(),   do8,  o8.size() * 4,   hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(o16.data(),  do16, o16.size() * 4,  hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(oref.data(), dref, oref.size() * 4, hipMemcpyDeviceToHost));

            float bit_err16 = 0.0f, bit_err8 = 0.0f, ref_err = 0.0f;
            for (size_t i = 0; i < o1.size(); ++i) {
                if (std::memcmp(&o1[i], &o16[i], 4) != 0) bit_err16 = std::max(bit_err16, std::fabs(o1[i] - o16[i]) + 1e-9f);
                ref_err = std::max(ref_err, std::fabs(o16[i] - oref[i]));
            }
            for (size_t i = 0; i < o8.size(); ++i) {
                if (std::memcmp(&o1[i], &o8[i], 4) != 0) bit_err8 = std::max(bit_err8, std::fabs(o1[i] - o8[i]) + 1e-9f);
            }
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "%s bit-exact T=1==T=16", cs.name);
            check(bit_err16 == 0.0f, lbl, bit_err16);
            snprintf(lbl, sizeof(lbl), "%s bit-exact T=1==T=8", cs.name);
            check(bit_err8 == 0.0f, lbl, bit_err8);
            snprintf(lbl, sizeof(lbl), "%s vs FP32 ref", cs.name);
            check(ref_err < 1e-2f, lbl, ref_err);

            kv.free_all(0);
            (void)hipFree(dq); (void)hipFree(do1); (void)hipFree(do8); (void)hipFree(do16);
            (void)hipFree(dref); (void)hipFree(dpos);
        }
        (void)hipFree(dsplit);
    }

    // 9. Exact Top-16 Extractor + Single-Launch 512-Thread Rank-256 Sequential 15-Step Candidate Selector Walk
    {
        const int M = 15, V = 101024, K = 16, R = 256;
        std::vector<float> h_logits(static_cast<size_t>(M) * V);
        for (auto& v : h_logits) v = dist(rng);
        // Deliberately inject clustered adjacent + 256-strided spikes in row 0 to stress stage-1 top-4/thread!
        for (int k = 0; k < 12; ++k) h_logits[500 + k] = 20.0f + k;
        for (int k = 0; k < 4; ++k)  h_logits[1000 + k * 256] = 40.0f + k;

        float *d_lg, *d_bv, *d_ov; int32_t *d_bi, *d_oi;
        ROQ_HIP_CHECK(hipMalloc(&d_lg, h_logits.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_bv, static_cast<size_t>(M) * 32 * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_bi, static_cast<size_t>(M) * 32 * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ov, static_cast<size_t>(M) * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_oi, static_cast<size_t>(M) * K * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_lg, h_logits.data(), h_logits.size() * 4, hipMemcpyHostToDevice));
        launch_mg_logits_topk16(d_lg, M, V, d_bv, d_bi, d_ov, d_oi, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> got_v(M * K);
        std::vector<int32_t> got_i(M * K);
        ROQ_HIP_CHECK(hipMemcpy(got_v.data(), d_ov, got_v.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got_i.data(), d_oi, got_i.size() * 4, hipMemcpyDeviceToHost));

        float tk_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            std::vector<int32_t> idx(V);
            std::iota(idx.begin(), idx.end(), 0);
            const float* row = h_logits.data() + static_cast<size_t>(m) * V;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            for (int k = 0; k < K; ++k) {
                if (got_i[m * K + k] != idx[k]) tk_err = 1e6f;
                tk_err = std::max(tk_err, std::fabs(got_v[m * K + k] - row[idx[k]]));
            }
        }
        check(tk_err < 1e-6f, "DFlash-2 Exact Top-16 Extractor (M=15, V=101024, clustered spikes)", tk_err);

        // Now test 15-step Rank-256 Candidate Selector Walk on compact vocab=2048
        const int V_sel = 2048;
        std::vector<int32_t> cids(M * K);
        std::vector<float> unary(M * K), hproj(M * R);
        std::vector<uint16_t> pred_cb(V_sel * R), succ_cb(V_sel * R);
        auto to_bf16 = [](float x) {
            uint32_t b; std::memcpy(&b, &x, 4);
            return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
        };
        auto from_bf16 = [](uint16_t h) {
            uint32_t b = static_cast<uint32_t>(h) << 16;
            float f; std::memcpy(&f, &b, 4); return f;
        };
        for (int i = 0; i < M * K; ++i) { cids[i] = static_cast<int32_t>(rng() % V_sel); unary[i] = rbf16(dist(rng)); }
        for (auto& v : hproj) v = rbf16(0.5f * dist(rng));
        for (auto& v : pred_cb) v = to_bf16(0.25f * dist(rng));
        for (auto& v : succ_cb) v = to_bf16(0.25f * dist(rng));

        int32_t anchor = 137;
        std::vector<int32_t> ref_drafts(M);
        std::vector<float> ref_scores(M * K);
        int32_t prev = anchor;
        for (int s = 0; s < M; ++s) {
            float bv = -1e30f; int bc = 0;
            for (int c = 0; c < K; ++c) {
                int32_t ct = cids[s * K + c];
                double dot = 0.0;
                for (int d = 0; d < R; ++d) {
                    float w = rbf16(from_bf16(pred_cb[prev * R + d]) * hproj[s * R + d]);
                    dot += static_cast<double>(w) * from_bf16(succ_cb[ct * R + d]);
                }
                float sc = unary[s * K + c] + static_cast<float>(dot);
                ref_scores[s * K + c] = sc;
                if (sc > bv) { bv = sc; bc = c; }
            }
            ref_drafts[s] = cids[s * K + bc];
            prev = ref_drafts[s];
        }

        int32_t *d_cids, *d_drafts; float *d_un, *d_hp, *d_sc; uint16_t *d_pcb, *d_scb;
        ROQ_HIP_CHECK(hipMalloc(&d_cids, cids.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_un, unary.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_hp, hproj.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_pcb, pred_cb.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_scb, succ_cb.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_drafts, M * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_sc, M * K * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_cids, cids.data(), cids.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_un, unary.data(), unary.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_hp, hproj.data(), hproj.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_pcb, pred_cb.data(), pred_cb.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_scb, succ_cb.data(), succ_cb.size() * 2, hipMemcpyHostToDevice));

        launch_mg_dflash2_selector_walk(d_cids, d_un, d_hp, d_pcb, d_scb, anchor, nullptr,
                                        M, K, R, V_sel, 0.0f, 42ULL, d_drafts, d_sc, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<int32_t> got_dr(M);
        std::vector<float> got_sc(M * K);
        ROQ_HIP_CHECK(hipMemcpy(got_dr.data(), d_drafts, M * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got_sc.data(), d_sc, M * K * 4, hipMemcpyDeviceToHost));
        float sel_err = 0.0f;
        for (int i = 0; i < M; ++i) if (got_dr[i] != ref_drafts[i]) sel_err = 1e6f;
        for (int i = 0; i < M * K; ++i) sel_err = std::max(sel_err, std::fabs(got_sc[i] - ref_scores[i]));
        check(sel_err < 1e-4f, "DFlash-2 512-Thread Rank-256 15-Step Selector Walk parity", sel_err);

        (void)hipFree(d_lg); (void)hipFree(d_bv); (void)hipFree(d_bi); (void)hipFree(d_ov); (void)hipFree(d_oi);
        (void)hipFree(d_cids); (void)hipFree(d_un); (void)hipFree(d_hp); (void)hipFree(d_pcb);
        (void)hipFree(d_scb); (void)hipFree(d_drafts); (void)hipFree(d_sc);
    }

    // 10. Batched DFlash-2 (B=3 heterogeneous positions!) vs Single-Sequence Kernels Bit-for-Bit Parity
    {
        const int B = 3, T_blk = 16, local_q = 16, local_kv = 1, sw = 64, cap = 192;
        const int stride = (local_q * 2 + local_kv * 2) * 128;
        const int pos0[3] = {17, 73, 129};

        // 10a. Target GQA WMMA spec-batch vs single-sequence target verify
        MuseGlimmerLayerKVCache kv_ref[3], kv_bat[3];
        std::vector<std::vector<float>> qkv_hist(B), qkv_ver(B);
        std::vector<float> qkv_ver_cat(static_cast<size_t>(B) * T_blk * stride);
        for (int b = 0; b < B; ++b) {
            kv_ref[b].allocate(cap, cap, local_kv, true, KVCodec::FP8, 0);
            kv_bat[b].allocate(cap, cap, local_kv, true, KVCodec::FP8, 0);
            qkv_hist[b].resize(static_cast<size_t>(pos0[b]) * stride);
            qkv_ver[b].resize(static_cast<size_t>(T_blk) * stride);
            for (auto& v : qkv_hist[b]) v = rbf16(0.25f * dist(rng));
            for (auto& v : qkv_ver[b])  v = rbf16(0.25f * dist(rng));
            std::memcpy(qkv_ver_cat.data() + static_cast<size_t>(b) * T_blk * stride,
                        qkv_ver[b].data(), qkv_ver[b].size() * 4);
            float* dh = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&dh, qkv_hist[b].size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(dh, qkv_hist[b].data(), qkv_hist[b].size() * 4, hipMemcpyHostToDevice));
            launch_mg_qkv_prep_and_kv_write(dh, kv_ref[b], pos0[b], 0, nullptr, local_q, local_kv, 1e-5f, 3.87f, 500000.0f, stream);
            ROQ_HIP_CHECK(hipMemcpy(dh, qkv_hist[b].data(), qkv_hist[b].size() * 4, hipMemcpyHostToDevice));
            launch_mg_qkv_prep_and_kv_write(dh, kv_bat[b], pos0[b], 0, nullptr, local_q, local_kv, 1e-5f, 3.87f, 500000.0f, stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            (void)hipFree(dh);
        }

        // Single-sequence references
        std::vector<float> ref_out(static_cast<size_t>(B) * T_blk * local_q * 128);
        for (int b = 0; b < B; ++b) {
            float *dv = nullptr, *do_r = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&dv, qkv_ver[b].size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&do_r, static_cast<size_t>(T_blk) * local_q * 128 * 4));
            ROQ_HIP_CHECK(hipMemcpy(dv, qkv_ver[b].data(), qkv_ver[b].size() * 4, hipMemcpyHostToDevice));
            launch_mg_qkv_prep_and_kv_write(dv, kv_ref[b], T_blk, pos0[b], nullptr, local_q, local_kv, 1e-5f, 3.87f, 500000.0f, stream);
            launch_mg_gqa_attn_gate(dv, kv_ref[b], do_r, nullptr, T_blk, pos0[b], nullptr, local_q, local_kv, sw, stream);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            ROQ_HIP_CHECK(hipMemcpy(ref_out.data() + static_cast<size_t>(b) * T_blk * local_q * 128,
                                    do_r, static_cast<size_t>(T_blk) * local_q * 128 * 4, hipMemcpyDeviceToHost));
            (void)hipFree(dv); (void)hipFree(do_r);
        }

        // Batched spec-verify kernel
        float *dv_cat = nullptr, *do_bat = nullptr;
        int32_t *d_pos = nullptr, *d_cap = nullptr;
        uint8_t **d_kp = nullptr, **d_vp = nullptr;
        __half **d_ks = nullptr, **d_vs = nullptr;
        uint8_t *hkp[3], *hvp[3];
        __half *hks[3], *hvs[3];
        int32_t hcap[3] = {cap, cap, cap};
        for (int b = 0; b < B; ++b) {
            hkp[b] = kv_bat[b].d_k_data; hks[b] = kv_bat[b].d_k_scale;
            hvp[b] = kv_bat[b].d_v_data; hvs[b] = kv_bat[b].d_v_scale;
        }
        ROQ_HIP_CHECK(hipMalloc(&dv_cat, qkv_ver_cat.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&do_bat, ref_out.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_pos, B * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cap, B * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_kp, B * sizeof(uint8_t*)));
        ROQ_HIP_CHECK(hipMalloc(&d_vp, B * sizeof(uint8_t*)));
        ROQ_HIP_CHECK(hipMalloc(&d_ks, B * sizeof(__half*)));
        ROQ_HIP_CHECK(hipMalloc(&d_vs, B * sizeof(__half*)));
        ROQ_HIP_CHECK(hipMemcpy(dv_cat, qkv_ver_cat.data(), qkv_ver_cat.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_pos, pos0, B * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cap, hcap, B * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_kp, hkp, B * sizeof(uint8_t*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_vp, hvp, B * sizeof(uint8_t*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ks, hks, B * sizeof(__half*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_vs, hvs, B * sizeof(__half*), hipMemcpyHostToDevice));

        launch_mg_qkv_prep_kv_write_spec_batch(dv_cat, d_kp, d_vp, d_ks, d_vs,
                                               d_pos, d_cap, KVCodec::FP8, true,
                                               B, T_blk, local_q, local_kv,
                                               1e-5f, 3.87f, 500000.0f, stream);
        launch_mg_gqa_attn_gate_spec_batch(dv_cat, d_kp, d_vp, d_ks, d_vs,
                                           d_pos, d_cap, KVCodec::FP8, true, sw,
                                           do_bat, B, T_blk, local_q, local_kv, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got_bat(ref_out.size());
        ROQ_HIP_CHECK(hipMemcpy(got_bat.data(), do_bat, got_bat.size() * 4, hipMemcpyDeviceToHost));
        float gqa_err = 0.0f;
        for (size_t i = 0; i < got_bat.size(); ++i) gqa_err = std::max(gqa_err, std::fabs(got_bat[i] - ref_out[i]));
        check(gqa_err < 1e-6f, "Batched DFlash-2 Target QKV Prep + WMMA FA2 (B=3, T=16) bit-exact vs B=1", gqa_err);

        // 10b. Batched DFlash-2 Selector Walk (B=3) vs single-sequence selector walk
        const int M = 15, K = 16, R = 256, V_sel = 1024;
        std::vector<int32_t> cids(B * M * K);
        std::vector<float> unary(B * M * K), hproj(B * M * R);
        std::vector<uint16_t> pred_cb(V_sel * R), succ_cb(V_sel * R);
        auto to_bf16 = [](float x) {
            uint32_t b; std::memcpy(&b, &x, 4);
            return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
        };
        for (int i = 0; i < B * M * K; ++i) { cids[i] = static_cast<int32_t>(rng() % V_sel); unary[i] = rbf16(dist(rng)); }
        for (auto& v : hproj) v = rbf16(0.5f * dist(rng));
        for (auto& v : pred_cb) v = to_bf16(0.25f * dist(rng));
        for (auto& v : succ_cb) v = to_bf16(0.25f * dist(rng));
        int32_t anchors[3] = {19, 412, 887};
        float temps[3] = {0.0f, 0.7f, 0.0f};
        uint64_t seeds[3] = {42ULL, 1337ULL, 9999ULL};

        int32_t *dcids, *danc, *dd_ref, *dd_bat;
        float *dun, *dhp, *dtemp, *dsc_ref, *dsc_bat;
        uint64_t *dseed;
        uint16_t *dpcb, *dscb;
        ROQ_HIP_CHECK(hipMalloc(&dcids, cids.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dun, unary.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dhp, hproj.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&dpcb, pred_cb.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&dscb, succ_cb.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&danc, B * 4));
        ROQ_HIP_CHECK(hipMalloc(&dtemp, B * 4));
        ROQ_HIP_CHECK(hipMalloc(&dseed, B * 8));
        ROQ_HIP_CHECK(hipMalloc(&dd_ref, B * M * 4));
        ROQ_HIP_CHECK(hipMalloc(&dd_bat, B * M * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsc_ref, B * M * K * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsc_bat, B * M * K * 4));
        ROQ_HIP_CHECK(hipMemcpy(dcids, cids.data(), cids.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dun, unary.data(), unary.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dhp, hproj.data(), hproj.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dpcb, pred_cb.data(), pred_cb.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dscb, succ_cb.data(), succ_cb.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(danc, anchors, B * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dtemp, temps, B * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dseed, seeds, B * 8, hipMemcpyHostToDevice));

        for (int b = 0; b < B; ++b) {
            launch_mg_dflash2_selector_walk(dcids + b * M * K, dun + b * M * K, dhp + b * M * R,
                                            dpcb, dscb, anchors[b], nullptr, M, K, R, V_sel,
                                            temps[b], seeds[b], dd_ref + b * M, dsc_ref + b * M * K, stream);
        }
        launch_mg_dflash2_selector_walk_batch(dcids, dun, dhp, dpcb, dscb, danc, dtemp, dseed,
                                              B, M, K, R, V_sel, dd_bat, dsc_bat, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<int32_t> dr1(B * M), dr2(B * M);
        std::vector<float> sc1(B * M * K), sc2(B * M * K);
        ROQ_HIP_CHECK(hipMemcpy(dr1.data(), dd_ref, dr1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(dr2.data(), dd_bat, dr2.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(sc1.data(), dsc_ref, sc1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(sc2.data(), dsc_bat, sc2.size() * 4, hipMemcpyDeviceToHost));
        float sb_err = (dr1 == dr2) ? 0.0f : 1e6f;
        for (size_t i = 0; i < sc1.size(); ++i) sb_err = std::max(sb_err, std::fabs(sc1[i] - sc2[i]));
        check(sb_err < 1e-6f, "Batched DFlash-2 Selector Walk (B=3, mixed greedy+stoch) bit-exact vs B=1", sb_err);

        for (int b = 0; b < B; ++b) { kv_ref[b].free_all(0); kv_bat[b].free_all(0); }
        (void)hipFree(dv_cat); (void)hipFree(do_bat); (void)hipFree(d_pos); (void)hipFree(d_cap);
        (void)hipFree(d_kp); (void)hipFree(d_vp); (void)hipFree(d_ks); (void)hipFree(d_vs);
        (void)hipFree(dcids); (void)hipFree(dun); (void)hipFree(dhp); (void)hipFree(dpcb); (void)hipFree(dscb);
        (void)hipFree(danc); (void)hipFree(dtemp); (void)hipFree(dseed);
        (void)hipFree(dd_ref); (void)hipFree(dd_bat); (void)hipFree(dsc_ref); (void)hipFree(dsc_bat);
    }

    ROQ_HIP_CHECK(hipStreamDestroy(stream));
    printf("\nAll Muse-Glimmer gfx1201 HIP kernel tests PASSED!\n");
    return 0;
}
