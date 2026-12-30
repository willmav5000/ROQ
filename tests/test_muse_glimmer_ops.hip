// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hip_utils.h"
#include "roq/muse_glimmer_kernels.h"
#include <cmath>
#include <cstdio>
#include <cstring>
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

    ROQ_HIP_CHECK(hipStreamDestroy(stream));
    printf("\nAll Muse-Glimmer gfx1201 HIP kernel tests PASSED!\n");
    return 0;
}
