// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/hip_utils.h"
#include "roq/mistral5_kernels.h"
#include "roq/quantizer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace roq;

static float host_round_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static uint16_t host_f32_to_bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

static void check(bool ok, const char* name, float max_err = 0.0f) {
    if (!ok) {
        fprintf(stderr, "[FAIL] %s (max_err=%.6g)\n", name, max_err);
        std::exit(1);
    }
    printf("[PASS] %s (max_err=%.6g)\n", name, max_err);
}

int main() {
    ROQ_HIP_CHECK(hipSetDevice(0));
    hipStream_t stream;
    ROQ_HIP_CHECK(hipStreamCreate(&stream));

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Test Wide Residual Read + Write + Norm
    {
        const int T = 3, H = 256;
        const float eps = 1e-5f;
        uint16_t rl[3] = {host_f32_to_bf16(0.2f), host_f32_to_bf16(-0.5f), host_f32_to_bf16(0.8f)};
        uint16_t wl[3] = {host_f32_to_bf16(-0.3f), host_f32_to_bf16(0.4f), host_f32_to_bf16(0.1f)};
        uint16_t rtl[3] = {host_f32_to_bf16(0.5f), host_f32_to_bf16(0.0f), host_f32_to_bf16(-0.7f)};
        WideScales ws;
        compute_wide_scales_from_bf16(rl, wl, rtl, 0.1f, ws);

        std::vector<float> h_streams(T * 3 * H), h_upd(T * H), h_ext(T * H), h_nw(H);
        for (auto& v : h_streams) v = host_round_bf16(dist(rng));
        for (auto& v : h_upd) v = host_round_bf16(dist(rng));
        for (auto& v : h_ext) v = host_round_bf16(dist(rng));
        for (auto& v : h_nw) v = 1.0f + 0.1f * dist(rng);

        // CPU reference
        std::vector<float> ref_streams = h_streams;
        std::vector<float> ref_out(T * H, 0.0f);
        for (int r = 0; r < T; ++r) {
            float ss = 0.0f;
            std::vector<float> m(H);
            for (int d = 0; d < H; ++d) {
                float u = host_round_bf16(h_upd[r * H + d] + h_ext[r * H + d]);
                for (int s = 0; s < 3; ++s) {
                    float& cell = ref_streams[(r * 3 + s) * H + d];
                    cell = host_round_bf16(cell * ws.rt[s] + u * ws.ww[s]);
                }
                m[d] = host_round_bf16(ws.rd[0] * ref_streams[(r * 3 + 0) * H + d] +
                                       ws.rd[1] * ref_streams[(r * 3 + 1) * H + d] +
                                       ws.rd[2] * ref_streams[(r * 3 + 2) * H + d]);
                ss += m[d] * m[d];
            }
            float rstd = 1.0f / std::sqrt(ss / H + eps);
            for (int d = 0; d < H; ++d) ref_out[r * H + d] = host_round_bf16(m[d] * rstd * h_nw[d]);
        }

        float *d_s, *d_u, *d_e, *d_nw, *d_o;
        ROQ_HIP_CHECK(hipMalloc(&d_s, h_streams.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_u, h_upd.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_e, h_ext.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_nw, h_nw.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_o, ref_out.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_s, h_streams.data(), h_streams.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_u, h_upd.data(), h_upd.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_e, h_ext.data(), h_ext.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, hipMemcpyHostToDevice));

        launch_m5_wide_write_read(d_s, d_u, d_e, ws.ww, ws.rt, true, ws.rd, d_nw, d_o,
                                  false, ws.rd, nullptr, nullptr, T, H, eps, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> got_o(ref_out.size());
        ROQ_HIP_CHECK(hipMemcpy(got_o.data(), d_o, got_o.size() * 4, hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_out.size(); ++i) max_err = std::max(max_err, std::fabs(got_o[i] - ref_out[i]));
        check(max_err < 1e-2f, "Wide Residual fused write+read+RMSNorm", max_err);
        (void)hipFree(d_s); (void)hipFree(d_u); (void)hipFree(d_e); (void)hipFree(d_nw); (void)hipFree(d_o);
    }

    // 2. Test GDP Householder-3 (T=4, 2 heads) against exact CPU reference
    {
        const int T = 4, Hn = 2, DK = 128, DV = 64, NH = 3, HEAD_CH = 704;
        const int stride = Hn * (DK + NH * DK + NH * DV + DV + 1 + NH);
        std::vector<float> qkvg(T * stride), cq(Hn * DK * 4), ck(Hn * NH * DK * 4), cv(Hn * NH * DV * 4);
        std::vector<float> alog(Hn), dtb(Hn), onorm(Hn * DV);
        for (auto& v : qkvg) v = host_round_bf16(0.5f * dist(rng));
        for (auto& v : cq) v = 0.2f * dist(rng);
        for (auto& v : ck) v = 0.2f * dist(rng);
        for (auto& v : cv) v = 0.2f * dist(rng);
        for (auto& v : alog) v = -1.0f + 0.3f * dist(rng);
        for (auto& v : dtb) v = 0.1f * dist(rng);
        for (auto& v : onorm) v = 1.0f + 0.1f * dist(rng);

        // CPU ref
        std::vector<float> S(Hn * DV * DK, 0.0f), cstate(Hn * 3 * HEAD_CH, 0.0f), ref_y(T * Hn * DV, 0.0f);
        auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        auto silu = [&](float x) { return x * sigmoid(x); };
        auto softplus = [](float x) { return x <= 20.0f ? std::log(1.0f + std::exp(x)) : x; };
        const int k_off = Hn * DK, v_off = Hn * (DK + NH * DK), g_off = Hn * (DK + NH * DK + NH * DV);
        const int d_off = g_off + Hn * DV, b_off = d_off + Hn;

        for (int h = 0; h < Hn; ++h) {
            float neg_a = -std::exp(alog[h]);
            for (int r = 0; r < T; ++r) {
                const float* row = qkvg.data() + r * stride;
                std::vector<float> tqkv(HEAD_CH);
                for (int lc = 0; lc < HEAD_CH; ++lc) {
                    float x = 0.0f;
                    const float* w = nullptr;
                    if (lc < DK) { x = row[h * DK + lc]; w = cq.data() + (h * DK + lc) * 4; }
                    else if (lc < DK + NH * DK) { int ki = h * NH * DK + (lc - DK); x = row[k_off + ki]; w = ck.data() + ki * 4; }
                    else { int vi = h * NH * DV + (lc - DK - NH * DK); x = row[v_off + vi]; w = cv.data() + vi * 4; }
                    float* cs = cstate.data() + h * 3 * HEAD_CH;
                    float acc = cs[0 * HEAD_CH + lc] * w[0] + cs[1 * HEAD_CH + lc] * w[1] + cs[2 * HEAD_CH + lc] * w[2] + x * w[3];
                    tqkv[lc] = host_round_bf16(silu(acc));
                    cs[0 * HEAD_CH + lc] = cs[1 * HEAD_CH + lc];
                    cs[1 * HEAD_CH + lc] = cs[2 * HEAD_CH + lc];
                    cs[2 * HEAD_CH + lc] = x;
                }
                float ge = std::exp(neg_a * softplus(row[d_off + h] + dtb[h]));
                float* Sh = S.data() + h * DV * DK;
                for (int i = 0; i < DV * DK; ++i) Sh[i] *= ge;
                for (int m = 0; m < NH; ++m) {
                    float bm = sigmoid(row[b_off + h * NH + m]);
                    std::vector<float> km(DK);
                    float ss = 0.0f;
                    for (int k = 0; k < DK; ++k) { km[k] = tqkv[DK + m * DK + k]; ss += km[k] * km[k]; }
                    float inv = 1.0f / std::sqrt(ss + 1e-6f);
                    for (int k = 0; k < DK; ++k) km[k] *= inv;
                    for (int v = 0; v < DV; ++v) {
                        float dot = 0.0f;
                        for (int k = 0; k < DK; ++k) dot += Sh[v * DK + k] * km[k];
                        float delta = (tqkv[DK + NH * DK + m * DV + v] - dot) * bm;
                        for (int k = 0; k < DK; ++k) Sh[v * DK + k] += delta * km[k];
                    }
                }
                std::vector<float> qn(DK);
                float qss = 0.0f;
                for (int k = 0; k < DK; ++k) { qn[k] = tqkv[k]; qss += qn[k] * qn[k]; }
                float qinv = (1.0f / std::sqrt(qss + 1e-6f)) / std::sqrt(128.0f);
                for (int k = 0; k < DK; ++k) qn[k] *= qinv;
                std::vector<float> u(DV);
                float uss = 0.0f;
                for (int v = 0; v < DV; ++v) {
                    float dq = 0.0f;
                    for (int k = 0; k < DK; ++k) dq += Sh[v * DK + k] * qn[k];
                    u[v] = host_round_bf16(dq) * silu(row[g_off + h * DV + v]);
                    uss += u[v] * u[v];
                }
                float rstd = 1.0f / std::sqrt(uss / DV + 1e-5f);
                for (int v = 0; v < DV; ++v) {
                    ref_y[(r * Hn + h) * DV + v] = host_round_bf16(u[v] * rstd * onorm[h * DV + v]);
                }
            }
        }

        float *d_qkvg, *d_cq, *d_ck, *d_cv, *d_al, *d_dt, *d_on, *d_S, *d_cs, *d_y;
        ROQ_HIP_CHECK(hipMalloc(&d_qkvg, qkvg.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cq, cq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ck, ck.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cv, cv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_al, alog.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_dt, dtb.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_on, onorm.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_S, S.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cs, cstate.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y, ref_y.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_qkvg, qkvg.data(), qkvg.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cq, cq.data(), cq.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ck, ck.data(), ck.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cv, cv.data(), cv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_al, alog.data(), alog.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_dt, dtb.data(), dtb.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_on, onorm.data(), onorm.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemset(d_S, 0, S.size() * 4));
        ROQ_HIP_CHECK(hipMemset(d_cs, 0, cstate.size() * 4));

        launch_m5_gdp_forward(d_qkvg, d_cq, d_ck, d_cv, d_al, d_dt, d_on, d_S, d_cs, d_y,
                              T, Hn, 1e-5f, -1e9f, true, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got_y(ref_y.size());
        ROQ_HIP_CHECK(hipMemcpy(got_y.data(), d_y, got_y.size() * 4, hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) max_err = std::max(max_err, std::fabs(got_y[i] - ref_y[i]));
        check(max_err < 1e-2f, "GDP Householder-3 fused forward (T=4)", max_err);
        (void)hipFree(d_qkvg); (void)hipFree(d_cq); (void)hipFree(d_ck); (void)hipFree(d_cv);
        (void)hipFree(d_al); (void)hipFree(d_dt); (void)hipFree(d_on); (void)hipFree(d_S); (void)hipFree(d_cs); (void)hipFree(d_y);
    }

    // 2b. Test Parallel Multi-Block Split-V GDP Prefill (T=48) vs sequential T=1 exact parity (output + S + conv_state)!
    {
        std::mt19937 rng2b(2026);
        std::normal_distribution<float> dist2b(0.0f, 1.0f);
        const int T = 48, Hn = 4, DK = 128, DV = 64, NH = 3;
        const int HEAD_CH = DK + NH * DK + NH * DV;
        const int stride = Hn * (HEAD_CH + DV + 1 + NH);
        std::vector<float> qkvg(T * stride), cq(Hn * DK * 4), ck(Hn * NH * DK * 4), cv(Hn * NH * DV * 4);
        std::vector<float> alog(Hn, -1.5f), dtb(Hn, 0.2f), onorm(Hn * DV, 1.0f);
        for (auto& v : qkvg) v = host_round_bf16(0.25f * dist2b(rng2b));
        for (auto& v : cq) v = 0.2f * dist2b(rng2b);
        for (auto& v : ck) v = 0.2f * dist2b(rng2b);
        for (auto& v : cv) v = 0.2f * dist2b(rng2b);
        for (auto& v : onorm) v = 1.0f + 0.1f * dist2b(rng2b);

        float *d_qkvg, *d_cq, *d_ck, *d_cv, *d_al, *d_dt, *d_on;
        float *d_S1, *d_cs1, *d_y1, *d_S2, *d_cs2, *d_y2;
        ROQ_HIP_CHECK(hipMalloc(&d_qkvg, qkvg.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cq, cq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ck, ck.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cv, cv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_al, alog.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_dt, dtb.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_on, onorm.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_S1, Hn * DV * DK * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cs1, Hn * 3 * HEAD_CH * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y1, T * Hn * DV * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_S2, Hn * DV * DK * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cs2, Hn * 3 * HEAD_CH * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y2, T * Hn * DV * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_qkvg, qkvg.data(), qkvg.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cq, cq.data(), cq.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ck, ck.data(), ck.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cv, cv.data(), cv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_al, alog.data(), alog.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_dt, dtb.data(), dtb.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_on, onorm.data(), onorm.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemset(d_S1, 0, Hn * DV * DK * 4));
        ROQ_HIP_CHECK(hipMemset(d_cs1, 0, Hn * 3 * HEAD_CH * 4));
        ROQ_HIP_CHECK(hipMemset(d_S2, 0, Hn * DV * DK * 4));
        ROQ_HIP_CHECK(hipMemset(d_cs2, 0, Hn * 3 * HEAD_CH * 4));

        // Reference: 48 sequential T=1 calls (exercises m5_gdp_forward_kernel)
        for (int r = 0; r < T; ++r) {
            launch_m5_gdp_forward(d_qkvg + r * stride, d_cq, d_ck, d_cv, d_al, d_dt, d_on,
                                  d_S1, d_cs1, d_y1 + r * Hn * DV, 1, Hn, 1e-5f, -1e9f, true, stream);
        }
        // Fast parallel Split-V prefill (T=48 >= 16)
        launch_m5_gdp_forward(d_qkvg, d_cq, d_ck, d_cv, d_al, d_dt, d_on,
                              d_S2, d_cs2, d_y2, T, Hn, 1e-5f, -1e9f, true, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> y1(T * Hn * DV), y2(T * Hn * DV), s1(Hn * DV * DK), s2(Hn * DV * DK), c1(Hn * 3 * HEAD_CH), c2(Hn * 3 * HEAD_CH);
        ROQ_HIP_CHECK(hipMemcpy(y1.data(), d_y1, y1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(y2.data(), d_y2, y2.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(s1.data(), d_S1, s1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(s2.data(), d_S2, s2.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(c1.data(), d_cs1, c1.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(c2.data(), d_cs2, c2.size() * 4, hipMemcpyDeviceToHost));
        float y_err = 0.0f, s_err = 0.0f, c_err = 0.0f, s_max = 0.0f, y_max = 0.0f;
        double yd = 0.0, yn1 = 0.0, yn2 = 0.0, sd = 0.0, sn1 = 0.0, sn2 = 0.0, s_mse = 0.0;
        int worst_si = 0, worst_yi = 0;
        for (size_t i = 0; i < y1.size(); ++i) {
            float e = std::fabs(y1[i] - y2[i]);
            if (e > y_err) { y_err = e; worst_yi = static_cast<int>(i); }
            y_max = std::max(y_max, std::fabs(y1[i]));
            yd += static_cast<double>(y1[i]) * y2[i]; yn1 += static_cast<double>(y1[i]) * y1[i]; yn2 += static_cast<double>(y2[i]) * y2[i];
        }
        for (size_t i = 0; i < s1.size(); ++i) {
            float e = std::fabs(s1[i] - s2[i]);
            if (e > s_err) { s_err = e; worst_si = static_cast<int>(i); }
            s_max = std::max(s_max, std::fabs(s1[i]));
            s_mse += static_cast<double>(e) * e;
            sd += static_cast<double>(s1[i]) * s2[i]; sn1 += static_cast<double>(s1[i]) * s1[i]; sn2 += static_cast<double>(s2[i]) * s2[i];
        }
        for (size_t i = 0; i < c1.size(); ++i) c_err = std::max(c_err, std::fabs(c1[i] - c2[i]));
        double y_cos = yd / std::sqrt(yn1 * yn2 + 1e-30);
        double s_cos = sd / std::sqrt(sn1 * sn2 + 1e-30);
        printf("  [GDP T=48 WY-WMMA diag] y_err=%.6g (y_max=%.4g worst %d: %.5f vs %.5f cos=%.8f)\n"
               "                          s_err=%.6g (s_max=%.4g rms_err=%.4g worst %d: %.5f vs %.5f cos=%.8f) c_err=%.6g\n",
               y_err, y_max, worst_yi, y1[worst_yi], y2[worst_yi], y_cos,
               s_err, s_max, std::sqrt(s_mse / s1.size()), worst_si, s1[worst_si], s2[worst_si], s_cos, c_err);
        float max_err = std::max({y_err, s_err, c_err});
        check(y_cos > 0.99999 && s_cos > 0.99999 && s_err < 1e-3f && c_err < 1e-6f && y_err < 1e-2f,
              "GDP Chunk16 WY-WMMA Prefill (T=48, y+S+conv parity)", max_err);
        (void)hipFree(d_qkvg); (void)hipFree(d_cq); (void)hipFree(d_ck); (void)hipFree(d_cv);
        (void)hipFree(d_al); (void)hipFree(d_dt); (void)hipFree(d_on);
        (void)hipFree(d_S1); (void)hipFree(d_cs1); (void)hipFree(d_y1);
        (void)hipFree(d_S2); (void)hipFree(d_cs2); (void)hipFree(d_y2);
    }

    // 3. Test ROQ_MXFP4 pack + 512E Latent MoE (W1 clamped_relu2 + W2 weighted combine + router)
    {
        const int T = 2, E = 16, topk = 4, L = 256, I = 256;
        const float clamp_scale = 16.0f;
        // Generate synthetic MXFP4 experts (exact E2M1 + UE8M0)
        std::vector<uint8_t> st_w1(E * I * (L / 2)), st_s1(E * I * (L / 32));
        std::vector<uint8_t> st_w2(E * L * (I / 2)), st_s2(E * L * (I / 32));
        for (auto& b : st_w1) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& b : st_w2) b = static_cast<uint8_t>(rng() & 0xFF);
        for (auto& s : st_s1) s = static_cast<uint8_t>(122 + (rng() % 5)); // 2^-5 .. 2^-1
        for (auto& s : st_s2) s = static_cast<uint8_t>(122 + (rng() % 5));

        size_t e1_bytes = matrix_payload_bytes(I, L, Codec::ROQ_MXFP4);
        size_t e2_bytes = matrix_payload_bytes(L, I, Codec::ROQ_MXFP4);
        std::vector<uint8_t> roq_w1(E * e1_bytes), roq_w2(E * e2_bytes);
        for (int e = 0; e < E; ++e) {
            pack_safetensors_mxfp4_to_roq(st_w1.data() + e * I * (L / 2), st_s1.data() + e * I * (L / 32),
                                          roq_w1.data() + e * e1_bytes, I, L);
            pack_safetensors_mxfp4_to_roq(st_w2.data() + e * L * (I / 2), st_s2.data() + e * L * (I / 32),
                                          roq_w2.data() + e * e2_bytes, L, I);
        }

        std::vector<float> z(T * L), router_logits(T * E), router_bias(E);
        for (auto& v : z) v = host_round_bf16(0.5f * dist(rng));
        for (auto& v : router_logits) v = dist(rng);
        for (auto& v : router_bias) v = 0.2f * dist(rng);

        // GPU router + MoE
        DeviceCodebooks cb;
        cb.upload(build_universal_codebooks(), 0);
        void *d_w1, *d_w2;
        float *d_z, *d_rl, *d_rb, *d_tw, *d_y, *d_act;
        int32_t* d_tids;
        ROQ_HIP_CHECK(hipMalloc(&d_w1, roq_w1.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_w2, roq_w2.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_z, z.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_rl, router_logits.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_rb, router_bias.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_tids, T * topk * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_tw, T * topk * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y, T * L * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_act, T * topk * I * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_w1, roq_w1.data(), roq_w1.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w2, roq_w2.data(), roq_w2.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_z, z.data(), z.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_rl, router_logits.data(), router_logits.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_rb, router_bias.data(), router_bias.size() * 4, hipMemcpyHostToDevice));

        launch_m5_router_topk(d_rl, d_rb, d_tids, d_tw, T, E, topk, 3.16f, false, stream);
        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                     0, d_y, d_act, T, L, I, E, topk, clamp_scale, cb, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<int32_t> tids(T * topk);
        std::vector<float> tw(T * topk), got_y(T * L);
        ROQ_HIP_CHECK(hipMemcpy(tids.data(), d_tids, tids.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(tw.data(), d_tw, tw.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got_y.data(), d_y, got_y.size() * 4, hipMemcpyDeviceToHost));

        // CPU reference using exact E2M1 + UE8M0
        static const float kLut[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
        auto ue8m0 = [](uint8_t e) { uint32_t u = static_cast<uint32_t>(e) << 23; float f; std::memcpy(&f, &u, 4); return f; };
        std::vector<float> ref_y(T * L, 0.0f);
        for (int r = 0; r < T; ++r) {
            for (int k = 0; k < topk; ++k) {
                int e = tids[r * topk + k];
                float w = tw[r * topk + k];
                std::vector<float> act(I, 0.0f);
                for (int n = 0; n < I; ++n) {
                    float d = 0.0f;
                    for (int c = 0; c < L; ++c) {
                        uint8_t byte = st_w1[(e * I + n) * (L / 2) + (c / 2)];
                        uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0xF);
                        float sc = ue8m0(st_s1[(e * I + n) * (L / 32) + (c / 32)]);
                        d += kLut[nib] * sc * z[r * L + c];
                    }
                    float a = 0.0f;
                    if (d > 0.0f) {
                        float t = host_round_bf16(clamp_scale * std::tanh(std::min(d / clamp_scale, 15.0f)));
                        a = host_round_bf16(t * t);
                    }
                    act[n] = a;
                }
                for (int l = 0; l < L; ++l) {
                    float d = 0.0f;
                    for (int n = 0; n < I; ++n) {
                        uint8_t byte = st_w2[(e * L + l) * (I / 2) + (n / 2)];
                        uint8_t nib = (n & 1) ? (byte >> 4) : (byte & 0xF);
                        float sc = ue8m0(st_s2[(e * L + l) * (I / 32) + (n / 32)]);
                        d += kLut[nib] * sc * act[n];
                    }
                    ref_y[r * L + l] += w * host_round_bf16(d);
                }
            }
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) max_err = std::max(max_err, std::fabs(got_y[i] - ref_y[i]));
        check(max_err < 5e-2f, "ROQ_MXFP4 512E Latent MoE (W1 clamped_relu2 + W2 combine)", max_err);

        cb.free(0);
        (void)hipFree(d_w1); (void)hipFree(d_w2); (void)hipFree(d_z); (void)hipFree(d_rl); (void)hipFree(d_rb);
        (void)hipFree(d_tids); (void)hipFree(d_tw); (void)hipFree(d_y); (void)hipFree(d_act);
    }

    // 3b. Test Grouped-by-Expert BM=16, BN=64 WMMA MXFP4 MoE Prefill (T=48) vs per-token scalar parity!
    {
        std::mt19937 rng3b(4242);
        std::normal_distribution<float> dist3b(0.0f, 1.0f);
        const int T = 48, E = 16, topk = 6, L = 256, I = 256;
        const float clamp_scale = 16.0f;
        std::vector<uint8_t> st_w1(E * I * (L / 2)), st_s1(E * I * (L / 32));
        std::vector<uint8_t> st_w2(E * L * (I / 2)), st_s2(E * L * (I / 32));
        for (auto& b : st_w1) b = static_cast<uint8_t>(rng3b() & 0xFF);
        for (auto& b : st_w2) b = static_cast<uint8_t>(rng3b() & 0xFF);
        for (auto& s : st_s1) s = static_cast<uint8_t>(122 + (rng3b() % 5));
        for (auto& s : st_s2) s = static_cast<uint8_t>(122 + (rng3b() % 5));

        size_t e1_bytes = matrix_payload_bytes(I, L, Codec::ROQ_MXFP4);
        size_t e2_bytes = matrix_payload_bytes(L, I, Codec::ROQ_MXFP4);
        std::vector<uint8_t> roq_w1(E * e1_bytes), roq_w2(E * e2_bytes);
        for (int e = 0; e < E; ++e) {
            pack_safetensors_mxfp4_to_roq(st_w1.data() + e * I * (L / 2), st_s1.data() + e * I * (L / 32),
                                          roq_w1.data() + e * e1_bytes, I, L);
            pack_safetensors_mxfp4_to_roq(st_w2.data() + e * L * (I / 2), st_s2.data() + e * L * (I / 32),
                                          roq_w2.data() + e * e2_bytes, L, I);
        }

        std::vector<float> z(T * L), rl(T * E), rb(E);
        for (auto& v : z) v = host_round_bf16(0.4f * dist3b(rng3b));
        for (auto& v : rl) v = dist3b(rng3b);
        for (auto& v : rb) v = 0.2f * dist3b(rng3b);

        DeviceCodebooks cb;
        cb.upload(build_universal_codebooks(), 0);
        void *d_w1, *d_w2;
        float *d_z, *d_rl, *d_rb, *d_tw, *d_y_grp, *d_y_ref, *d_act;
        int32_t* d_tids;
        ROQ_HIP_CHECK(hipMalloc(&d_w1, roq_w1.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_w2, roq_w2.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_z, z.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_rl, rl.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_rb, rb.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_tids, T * topk * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_tw, T * topk * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_grp, T * L * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_ref, T * L * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_act, T * topk * I * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_w1, roq_w1.data(), roq_w1.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w2, roq_w2.data(), roq_w2.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_z, z.data(), z.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_rl, rl.data(), rl.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_rb, rb.data(), rb.size() * 4, hipMemcpyHostToDevice));

        launch_m5_router_topk(d_rl, d_rb, d_tids, d_tw, T, E, topk, 3.16f, false, stream);
        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                     0, d_y_ref, d_act, T, L, I, E, topk, clamp_scale, cb, stream,
                                     false, false, false, true, false, true, false);
        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                     0, d_y_grp, d_act, T, L, I, E, topk, clamp_scale, cb, stream,
                                     false, false, false, true, false, true, true);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> y_grp(T * L), y_ref(T * L);
        ROQ_HIP_CHECK(hipMemcpy(y_grp.data(), d_y_grp, y_grp.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < y_grp.size(); ++i) {
            max_err = std::max(max_err, std::fabs(y_grp[i] - y_ref[i]));
            dot += static_cast<double>(y_grp[i]) * y_ref[i];
            na += static_cast<double>(y_grp[i]) * y_grp[i];
            nb += static_cast<double>(y_ref[i]) * y_ref[i];
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        printf("  (Grouped WMMA MoE T=48 cos=%.7f, max_err=%.6g, rms=%.4g)\n",
               cos_sim, max_err, std::sqrt(nb / y_grp.size()));
        check(cos_sim > 0.999, "Grouped-by-Expert BM=32 FP8 WMMA MXFP4 MoE Prefill (T=48)", max_err);

        // 3c. Test T=4 MTP Expert Deduplication vs scalar reference (heavy expert overlap!)
        {
            const int Td = 4;
            launch_m5_latent_moe_experts(d_z, d_tids, d_tw, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                         0, d_y_ref, d_act, Td, L, I, E, topk, clamp_scale, cb, stream,
                                         false, false, false, true, false, true, false);
            launch_m5_latent_moe_experts(d_z, d_tids, d_tw, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                         0, d_y_grp, d_act, Td, L, I, E, topk, clamp_scale, cb, stream,
                                         false, false, false, true, false, true, true);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> yd_got(Td * L), yd_ref(Td * L);
            ROQ_HIP_CHECK(hipMemcpy(yd_got.data(), d_y_grp, yd_got.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(yd_ref.data(), d_y_ref, yd_ref.size() * 4, hipMemcpyDeviceToHost));
            float derr = 0.0f;
            for (size_t i = 0; i < yd_got.size(); ++i) derr = std::max(derr, std::fabs(yd_got[i] - yd_ref[i]));
            check(derr < 1e-3f, "Batched T=4 MTP MXFP4 Expert Deduplication parity", derr);
        }

        // 3d. Test BM=64 Grouped-by-Expert FP8 WMMA MXFP4 MoE Prefill (T=640 >= 640 threshold, partial & full tiles!)
        {
            const int T64 = 640;
            std::vector<float> z64(T64 * L), rl64(T64 * E);
            for (auto& v : z64) v = host_round_bf16(0.4f * dist3b(rng3b));
            for (auto& v : rl64) v = dist3b(rng3b);
            float *d_z64, *d_rl64, *d_tw64, *d_yg64, *d_yr64, *d_a64;
            int32_t* d_tids64;
            ROQ_HIP_CHECK(hipMalloc(&d_z64, z64.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_rl64, rl64.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_tids64, T64 * topk * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_tw64, T64 * topk * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_yg64, T64 * L * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_yr64, T64 * L * 4));
            ROQ_HIP_CHECK(hipMalloc(&d_a64, T64 * topk * I * 4));
            ROQ_HIP_CHECK(hipMemcpy(d_z64, z64.data(), z64.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_rl64, rl64.data(), rl64.size() * 4, hipMemcpyHostToDevice));

            launch_m5_router_topk(d_rl64, d_rb, d_tids64, d_tw64, T64, E, topk, 3.16f, false, stream);
            launch_m5_latent_moe_experts(d_z64, d_tids64, d_tw64, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                         0, d_yr64, d_a64, T64, L, I, E, topk, clamp_scale, cb, stream,
                                         false, false, false, true, false, true, false);
            launch_m5_latent_moe_experts(d_z64, d_tids64, d_tw64, d_w1, d_w2, Codec::ROQ_MXFP4, Codec::ROQ_MXFP4,
                                         0, d_yg64, d_a64, T64, L, I, E, topk, clamp_scale, cb, stream,
                                         false, false, false, true, false, true, true);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> yg64(T64 * L), yr64(T64 * L);
            ROQ_HIP_CHECK(hipMemcpy(yg64.data(), d_yg64, yg64.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(yr64.data(), d_yr64, yr64.size() * 4, hipMemcpyDeviceToHost));
            float merr64 = 0.0f;
            double dot64 = 0.0, na64 = 0.0, nb64 = 0.0;
            for (size_t i = 0; i < yg64.size(); ++i) {
                merr64 = std::max(merr64, std::fabs(yg64[i] - yr64[i]));
                dot64 += static_cast<double>(yg64[i]) * yr64[i];
                na64  += static_cast<double>(yg64[i]) * yg64[i];
                nb64  += static_cast<double>(yr64[i]) * yr64[i];
            }
            double cos64 = dot64 / (std::sqrt(na64 * nb64) + 1e-12);
            printf("  (Grouped BM=64 WMMA MoE T=640 cos=%.7f, max_err=%.6g, rms=%.4g)\n",
                   cos64, merr64, std::sqrt(nb64 / yg64.size()));
            check(cos64 > 0.999, "Grouped-by-Expert BM=64 FP8 WMMA MXFP4 MoE Prefill (T=640)", merr64);

            (void)hipFree(d_z64); (void)hipFree(d_rl64); (void)hipFree(d_tids64);
            (void)hipFree(d_tw64); (void)hipFree(d_yg64); (void)hipFree(d_yr64); (void)hipFree(d_a64);
        }

        cb.free(0);
        (void)hipFree(d_w1); (void)hipFree(d_w2); (void)hipFree(d_z); (void)hipFree(d_rl); (void)hipFree(d_rb);
        (void)hipFree(d_tids); (void)hipFree(d_tw); (void)hipFree(d_y_grp); (void)hipFree(d_y_ref); (void)hipFree(d_act);
    }

    // 4. Test DSA NoPE MQA (dense + split-K + sparse top-K)
    {
        const int T = 160, local_q = 8, stride = local_q * 256 + 512 + 128;
        M5DsaKVCacheLayer cache;
        cache.allocate(256, 1024, KVCodec::BF16, true, 0);
        std::vector<float> qkv(T * stride), knw(128, 1.0f), knb(128, 0.0f);
        for (auto& v : qkv) v = host_round_bf16(0.25f * dist(rng));

        float *d_qkv, *d_knw, *d_knb, *d_out, *d_part;
        ROQ_HIP_CHECK(hipMalloc(&d_qkv, qkv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_knw, 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_knb, 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out, T * local_q * 256 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_part, 16 * local_q * 258 * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_qkv, qkv.data(), qkv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_knw, knw.data(), 128 * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_knb, knb.data(), 128 * 4, hipMemcpyHostToDevice));

        launch_m5_dsa_kv_write(d_qkv, cache, d_knw, d_knb, T, 0, local_q, stride, 1e-6f, stream);
        // Compare direct vs split-K on last token (pos_start = T-1, T=1)
        launch_m5_dsa_mqa_attention(d_qkv + (T - 1) * stride, cache, nullptr, d_out, nullptr,
                                    1, T - 1, local_q, stride, 2048, false, 1, stream);
        std::vector<float> direct_o(local_q * 256);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        ROQ_HIP_CHECK(hipMemcpy(direct_o.data(), d_out, direct_o.size() * 4, hipMemcpyDeviceToHost));

        launch_m5_dsa_mqa_attention(d_qkv + (T - 1) * stride, cache, nullptr, d_out, d_part,
                                    1, T - 1, local_q, stride, 2048, false, 8, stream);
        std::vector<float> split_o(local_q * 256);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        ROQ_HIP_CHECK(hipMemcpy(split_o.data(), d_out, split_o.size() * 4, hipMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (size_t i = 0; i < direct_o.size(); ++i) max_err = std::max(max_err, std::fabs(direct_o[i] - split_o[i]));
        check(max_err < 1e-3f, "DSA NoPE MQA direct vs split-K exact parity", max_err);

        // 4b. Test FP16 WMMA FlashAttention-2 Dense DSA Prefill (T=64, pos_start=32, non-zero prefix!) vs direct scalar!
        {
            const int Tw = 64, ps = 32;
            launch_m5_dsa_mqa_attention(d_qkv + ps * stride, cache, nullptr, d_out, nullptr,
                                        Tw, ps, local_q, stride, 2048, false, 1, stream);
            std::vector<float> wmma_o(Tw * local_q * 256);
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));
            ROQ_HIP_CHECK(hipMemcpy(wmma_o.data(), d_out, wmma_o.size() * 4, hipMemcpyDeviceToHost));

            float* d_ref_row = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_ref_row, local_q * 256 * 4));
            std::vector<float> ref_row(local_q * 256);
            float wmma_err = 0.0f;
            for (int r = 0; r < Tw; ++r) {
                launch_m5_dsa_mqa_attention(d_qkv + (ps + r) * stride, cache, nullptr, d_ref_row, nullptr,
                                            1, ps + r, local_q, stride, 2048, false, 1, stream);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                ROQ_HIP_CHECK(hipMemcpy(ref_row.data(), d_ref_row, ref_row.size() * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < local_q * 256; ++i) {
                    wmma_err = std::max(wmma_err, std::fabs(wmma_o[r * local_q * 256 + i] - ref_row[i]));
                }
            }
            check(wmma_err < 1e-2f, "DSA FP16 WMMA FlashAttention-2 Prefill (T=64, BF16 KV) parity", wmma_err);
            (void)hipFree(d_ref_row);
        }

        cache.free_all(0);
        (void)hipFree(d_qkv); (void)hipFree(d_knw); (void)hipFree(d_knb); (void)hipFree(d_out); (void)hipFree(d_part);
    }

    // 5. Test variable-height dead-neuron pruned EXPERT_MIXED (Flash L=1536, i_eff=0/128/256/512) + ROQ_L175 (1.75 bpw) exact parity!
    {
        const int T = 2, L = 1536, I_max = 512, E = 4, topk = 4;
        const int effs[4] = {0, 128, 256, 512};
        const float clamp_scale = 16.0f;
        DeviceCodebooks cb;
        cb.upload(build_universal_codebooks(), 0);

        std::vector<float> z(T * L);
        for (auto& v : z) v = host_round_bf16(0.12f * dist(rng));
        std::vector<int32_t> tids = {0, 1, 2, 3, 3, 2, 1, 0};
        std::vector<float> tw = {0.5f, 0.8f, 1.1f, 0.76f, 0.6f, 0.9f, 1.0f, 0.66f};

        size_t tbl_b = align_up(static_cast<size_t>(E) * sizeof(ExpertSlice), 128);
        std::vector<ExpertSlice> tbl1(E), tbl2(E);
        std::vector<std::vector<uint8_t>> p1_e(E), p2_e(E);
        std::vector<std::vector<float>> ref_w1(E), ref_w2(E);
        size_t off1 = tbl_b, off2 = tbl_b;

        static const float kLut[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
        auto ue8m0 = [](uint8_t e) { uint32_t u = static_cast<uint32_t>(e) << 23; float f; std::memcpy(&f, &u, 4); return f; };

        for (int e = 0; e < E; ++e) {
            int ie = effs[e];
            if (ie == 0) {
                tbl1[e] = {static_cast<uint32_t>(Codec::ROQ_MXFP4), 0, 0, 0};
                tbl2[e] = {static_cast<uint32_t>(Codec::ROQ_MXFP4), 0, 0, 0};
                continue;
            }
            std::vector<uint8_t> sw1(ie * (L / 2)), ss1(ie * (L / 32));
            std::vector<uint8_t> sw2(L * (ie / 2)), ss2(L * (ie / 32));
            for (auto& b : sw1) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto& s : ss1) s = static_cast<uint8_t>(122 + (rng() % 4));
            for (auto& b : sw2) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto& s : ss2) s = static_cast<uint8_t>(122 + (rng() % 4));

            p1_e[e].resize(matrix_payload_bytes(ie, L, Codec::ROQ_MXFP4));
            p2_e[e].resize(matrix_payload_bytes(L, ie, Codec::ROQ_MXFP4));
            pack_safetensors_mxfp4_to_roq(sw1.data(), ss1.data(), p1_e[e].data(), ie, L);
            pack_safetensors_mxfp4_to_roq(sw2.data(), ss2.data(), p2_e[e].data(), L, ie);

            ref_w1[e].resize(ie * L);
            for (int r = 0; r < ie; ++r)
                for (int c = 0; c < L; ++c) {
                    uint8_t b = sw1[r * (L / 2) + c / 2];
                    ref_w1[e][r * L + c] = kLut[(c & 1) ? (b >> 4) : (b & 0xF)] * ue8m0(ss1[r * (L / 32) + c / 32]);
                }
            ref_w2[e].resize(L * ie);
            for (int r = 0; r < L; ++r)
                for (int c = 0; c < ie; ++c) {
                    uint8_t b = sw2[r * (ie / 2) + c / 2];
                    ref_w2[e][r * ie + c] = kLut[(c & 1) ? (b >> 4) : (b & 0xF)] * ue8m0(ss2[r * (ie / 32) + c / 32]);
                }

            tbl1[e] = {static_cast<uint32_t>(Codec::ROQ_MXFP4), 0, off1, p1_e[e].size()};
            tbl2[e] = {static_cast<uint32_t>(Codec::ROQ_MXFP4), 0, off2, p2_e[e].size()};
            off1 += align_up(p1_e[e].size(), 128);
            off2 += align_up(p2_e[e].size(), 128);
        }

        std::vector<uint8_t> buf1(off1, 0), buf2(off2, 0);
        std::memcpy(buf1.data(), tbl1.data(), E * sizeof(ExpertSlice));
        std::memcpy(buf2.data(), tbl2.data(), E * sizeof(ExpertSlice));
        for (int e = 0; e < E; ++e) {
            if (!p1_e[e].empty()) std::memcpy(buf1.data() + tbl1[e].rel_offset, p1_e[e].data(), p1_e[e].size());
            if (!p2_e[e].empty()) std::memcpy(buf2.data() + tbl2[e].rel_offset, p2_e[e].data(), p2_e[e].size());
        }

        void *d_w1, *d_w2;
        float *d_z, *d_tw, *d_y, *d_act;
        int32_t *d_tids;
        ROQ_HIP_CHECK(hipMalloc(&d_w1, buf1.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_w2, buf2.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_z, z.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_tids, tids.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_tw, tw.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y, T * L * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_act, T * topk * I_max * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_w1, buf1.data(), buf1.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_w2, buf2.data(), buf2.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_z, z.data(), z.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_tids, tids.data(), tids.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_tw, tw.data(), tw.size() * 4, hipMemcpyHostToDevice));

        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, d_w1, d_w2, Codec::EXPERT_MIXED, Codec::EXPERT_MIXED,
                                     0, d_y, d_act, T, L, I_max, E, topk, clamp_scale, cb, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> got_y(T * L);
        ROQ_HIP_CHECK(hipMemcpy(got_y.data(), d_y, got_y.size() * 4, hipMemcpyDeviceToHost));

        std::vector<float> ref_y(T * L, 0.0f);
        for (int r = 0; r < T; ++r) {
            for (int k = 0; k < topk; ++k) {
                int e = tids[r * topk + k];
                int ie = effs[e];
                if (ie == 0) continue;
                float w = tw[r * topk + k];
                std::vector<float> act(ie, 0.0f);
                for (int n = 0; n < ie; ++n) {
                    float d = 0.0f;
                    for (int c = 0; c < L; ++c) d += ref_w1[e][n * L + c] * z[r * L + c];
                    if (d > 0.0f) {
                        float t = host_round_bf16(clamp_scale * std::tanh(std::min(d / clamp_scale, 15.0f)));
                        act[n] = host_round_bf16(t * t);
                    }
                }
                for (int l = 0; l < L; ++l) {
                    float d = 0.0f;
                    for (int n = 0; n < ie; ++n) d += ref_w2[e][l * ie + n] * act[n];
                    ref_y[r * L + l] += w * host_round_bf16(d);
                }
            }
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) max_err = std::max(max_err, std::fabs(got_y[i] - ref_y[i]));
        check(max_err < 5e-2f, "Variable-height dead-neuron pruned EXPERT_MIXED (Flash L=1536, i_eff=0/128/256/512)", max_err);

        // Exact ROQ_L175 (1.75 bpw) 6-bit packed BlockL175 decode parity vs CPU reference!
        float cb64[64][4];
        build_cb4d_64(cb64);
        const int ML = 256, MI = 256;
        auto make_l175 = [&](int rows, int cols, std::vector<float>& dense_out) {
            std::vector<uint8_t> buf(matrix_payload_bytes(rows, cols, Codec::ROQ_L175), 0);
            float* rs = reinterpret_cast<float*>(buf.data());
            BlockL175* blks = reinterpret_cast<BlockL175*>(buf.data() + row_scales_padded_bytes(rows, Codec::ROQ_L175));
            int nb = cols / 128;
            dense_out.assign(rows * cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                rs[r] = 0.08f;
                for (int b = 0; b < nb; ++b) {
                    BlockL175& blk = blks[r * nb + b];
                    for (int g = 0; g < 4; ++g) {
                        uint8_t msc = float_to_fp8_e4m3(0.5f);
                        blk.micro_scales[g] = msc;
                        float ms = fp8_e4m3_to_float(msc) * rs[r];
                        uint32_t lo24 = 0, hi24 = 0;
                        for (int q = 0; q < 8; ++q) {
                            uint32_t id = static_cast<uint32_t>(rng() & 63u);
                            if (q < 4) lo24 |= (id << (q * 6));
                            else hi24 |= (id << ((q - 4) * 6));
                            for (int d = 0; d < 4; ++d) {
                                dense_out[r * cols + b * 128 + g * 32 + q * 4 + d] = cb64[id][d] * ms;
                            }
                        }
                        uint8_t* gp = blk.idx6 + g * 6;
                        gp[0] = lo24 & 0xFFu; gp[1] = (lo24 >> 8) & 0xFFu; gp[2] = (lo24 >> 16) & 0xFFu;
                        gp[3] = hi24 & 0xFFu; gp[4] = (hi24 >> 8) & 0xFFu; gp[5] = (hi24 >> 16) & 0xFFu;
                    }
                }
            }
            return buf;
        };
        std::vector<float> dw1, dw2;
        auto q1 = make_l175(MI, ML, dw1);
        auto q2 = make_l175(ML, MI, dw2);
        void *dq1, *dq2;
        ROQ_HIP_CHECK(hipMalloc(&dq1, q1.size()));
        ROQ_HIP_CHECK(hipMalloc(&dq2, q2.size()));
        ROQ_HIP_CHECK(hipMemcpy(dq1, q1.data(), q1.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dq2, q2.data(), q2.size(), hipMemcpyHostToDevice));
        int32_t zero_id = 0;
        float one_w = 1.0f;
        ROQ_HIP_CHECK(hipMemcpy(d_tids, &zero_id, 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_tw, &one_w, 4, hipMemcpyHostToDevice));
        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, dq1, dq2, Codec::ROQ_L175, Codec::ROQ_L175,
                                     0, d_y, d_act, 1, ML, MI, 1, 1, clamp_scale, cb, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> l175_y(ML);
        ROQ_HIP_CHECK(hipMemcpy(l175_y.data(), d_y, ML * 4, hipMemcpyDeviceToHost));
        std::vector<float> act_ref(MI, 0.0f);
        for (int n = 0; n < MI; ++n) {
            float d = 0.0f;
            for (int c = 0; c < ML; ++c) d += dw1[n * ML + c] * z[c];
            if (d > 0.0f) {
                float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                act_ref[n] = host_round_bf16(t * t);
            }
        }
        float l175_err = 0.0f;
        for (int l = 0; l < ML; ++l) {
            float d = 0.0f;
            for (int n = 0; n < MI; ++n) d += dw2[l * MI + n] * act_ref[n];
            l175_err = std::max(l175_err, std::fabs(l175_y[l] - host_round_bf16(d)));
        }
        check(l175_err < 1e-2f, "ROQ_L175 (1.75 bpw) exact 6-bit packed BlockL175 MoE parity", l175_err);

        // Exact ROQ_E8S2 (2.00 bpw) 8D Sign-Magnitude VQ BlockE8S2 decode parity vs CPU reference!
        float cb8d[256][8];
        build_cb8d_pos_256(cb8d);
        auto make_e8s2 = [&](int rows, int cols, std::vector<float>& dense_out) {
            std::vector<uint8_t> buf(matrix_payload_bytes(rows, cols, Codec::ROQ_E8S2), 0);
            float* rs = reinterpret_cast<float*>(buf.data());
            BlockE8S2* blks = reinterpret_cast<BlockE8S2*>(buf.data() + row_scales_padded_bytes(rows, Codec::ROQ_E8S2));
            int nb = cols / 128;
            dense_out.assign(rows * cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                rs[r] = 0.06f;
                for (int b = 0; b < nb; ++b) {
                    BlockE8S2& blk = blks[r * nb + b];
                    for (int q = 0; q < 16; ++q) {
                        uint8_t id = static_cast<uint8_t>(rng() & 255u);
                        uint8_t sg = static_cast<uint8_t>(rng() & 255u);
                        blk.idx[q] = id;
                        blk.signs[q] = sg;
                        for (int d = 0; d < 8; ++d) {
                            float s = ((sg >> d) & 1u) ? -1.0f : 1.0f;
                            dense_out[r * cols + b * 128 + q * 8 + d] = s * cb8d[id][d] * rs[r];
                        }
                    }
                }
            }
            return buf;
        };
        std::vector<float> ew1, ew2;
        auto eq1 = make_e8s2(MI, ML, ew1);
        auto eq2 = make_e8s2(ML, MI, ew2);
        void *deq1, *deq2;
        ROQ_HIP_CHECK(hipMalloc(&deq1, eq1.size()));
        ROQ_HIP_CHECK(hipMalloc(&deq2, eq2.size()));
        ROQ_HIP_CHECK(hipMemcpy(deq1, eq1.data(), eq1.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(deq2, eq2.data(), eq2.size(), hipMemcpyHostToDevice));
        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, deq1, deq2, Codec::ROQ_E8S2, Codec::ROQ_E8S2,
                                     0, d_y, d_act, 1, ML, MI, 1, 1, clamp_scale, cb, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> e8_y(ML);
        ROQ_HIP_CHECK(hipMemcpy(e8_y.data(), d_y, ML * 4, hipMemcpyDeviceToHost));
        std::vector<float> eact_ref(MI, 0.0f);
        for (int n = 0; n < MI; ++n) {
            float d = 0.0f;
            for (int c = 0; c < ML; ++c) d += ew1[n * ML + c] * z[c];
            if (d > 0.0f) {
                float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                eact_ref[n] = host_round_bf16(t * t);
            }
        }
        float e8_err = 0.0f;
        for (int l = 0; l < ML; ++l) {
            float d = 0.0f;
            for (int n = 0; n < MI; ++n) d += ew2[l * MI + n] * eact_ref[n];
            e8_err = std::max(e8_err, std::fabs(e8_y[l] - host_round_bf16(d)));
        }
        check(e8_err < 1e-2f, "ROQ_E8S2 (2.00 bpw) exact 8D-SignMag-VQ BlockE8S2 MoE parity", e8_err);
        (void)hipFree(deq1); (void)hipFree(deq2);

        // Exact ROQ_RANS (variable-rate 8-stream Wave32 M=256 byte-renorm rANS) W1 & W2 decode parity!
        auto make_rans = [&](int rows, int cols, int num_halves, std::vector<float>& dense_out) {
            RansHeader hdr{};
            hdr.rows = rows; hdr.cols = cols; hdr.num_halves = num_halves; hdr.num_syms = 5;
            const float vals[5] = {-2.2f, -1.1f, 0.0f, 1.1f, 2.2f};
            const uint8_t fr[5] = {16, 48, 128, 48, 16};
            const uint8_t cd[5] = {0, 16, 64, 192, 240};
            for (int s = 0; s < 5; ++s) { hdr.sym_val[s] = vals[s]; hdr.freq[s] = fr[s]; hdr.cdf[s] = cd[s]; }
            std::vector<uint8_t> syms(rows * cols);
            std::vector<float> rscales(rows, 0.05f);
            dense_out.assign(rows * cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                rscales[r] = 0.04f + 0.01f * (r & 3);
                for (int c = 0; c < cols; ++c) {
                    uint32_t u = rng() & 255u;
                    uint8_t s = 2;
                    for (int k = 0; k < 5; ++k) if (u >= cd[k] && u < cd[k] + fr[k]) { s = k; break; }
                    syms[r * cols + c] = s;
                    dense_out[r * cols + c] = vals[s] * rscales[r];
                }
            }
            auto pack_h = [&](int col0, int hcols) {
                int n_rg = rows / 4;
                size_t off_sz = align_up(static_cast<size_t>(n_rg + 1) * 4, 16);
                std::vector<uint32_t> rg_off(n_rg + 1, 0);
                std::vector<uint8_t> tiles;
                for (int rg = 0; rg < n_rg; ++rg) {
                    rg_off[rg] = static_cast<uint32_t>(tiles.size());
                    RansTileHeader th{};
                    for (int rr = 0; rr < 4; ++rr) th.row_scales[rr] = rscales[rg * 4 + rr];
                    std::vector<uint8_t> sb[8];
                    uint32_t co = 0;
                    for (int s8 = 0; s8 < 8; ++s8) {
                        uint32_t st = 256u;
                        int last_c = ((hcols - 1 - s8) / 8) * 8 + s8;
                        for (int c = last_c; c >= s8; c -= 8) {
                            for (int rr = 3; rr >= 0; --rr) {
                                uint8_t sym = syms[(rg * 4 + rr) * cols + col0 + c];
                                uint32_t f = fr[sym], c0 = cd[sym];
                                while (st >= (f << 8)) { sb[s8].push_back(st & 0xFFu); st >>= 8; }
                                st = ((st / f) << 8) + (st % f) + c0;
                            }
                        }
                        std::reverse(sb[s8].begin(), sb[s8].end());
                        th.init_state[s8] = static_cast<uint16_t>(st);
                        th.stream_off[s8] = static_cast<uint16_t>(co);
                        co += static_cast<uint32_t>(sb[s8].size());
                    }
                    size_t pos = tiles.size();
                    tiles.resize(pos + sizeof(RansTileHeader) + co);
                    std::memcpy(tiles.data() + pos, &th, sizeof(RansTileHeader));
                    for (int s8 = 0; s8 < 8; ++s8) {
                        if (!sb[s8].empty()) std::memcpy(tiles.data() + pos + sizeof(RansTileHeader) + th.stream_off[s8], sb[s8].data(), sb[s8].size());
                    }
                    while (tiles.size() & 3u) tiles.push_back(0);
                }
                rg_off[n_rg] = static_cast<uint32_t>(tiles.size());
                size_t hb = off_sz + align_up(tiles.size(), 16);
                std::vector<uint8_t> out(hb, 0);
                std::memcpy(out.data(), rg_off.data(), rg_off.size() * 4);
                std::memcpy(out.data() + off_sz, tiles.data(), tiles.size());
                return out;
            };
            int hc = cols / num_halves;
            auto h0 = pack_h(0, hc);
            std::vector<uint8_t> h1 = (num_halves == 2) ? pack_h(hc, hc) : std::vector<uint8_t>{};
            hdr.half_bytes[0] = static_cast<uint32_t>(h0.size());
            hdr.half_bytes[1] = static_cast<uint32_t>(h1.size());
            std::vector<uint8_t> out(sizeof(RansHeader) + h0.size() + h1.size(), 0);
            std::memcpy(out.data(), &hdr, sizeof(RansHeader));
            std::memcpy(out.data() + sizeof(RansHeader), h0.data(), h0.size());
            if (!h1.empty()) std::memcpy(out.data() + sizeof(RansHeader) + h0.size(), h1.data(), h1.size());
            return out;
        };
        std::vector<float> rw1, rw2;
        auto rq1 = make_rans(MI, ML, 1, rw1);
        auto rq2 = make_rans(ML, MI, 2, rw2);
        void *drq1, *drq2;
        ROQ_HIP_CHECK(hipMalloc(&drq1, rq1.size()));
        ROQ_HIP_CHECK(hipMalloc(&drq2, rq2.size()));
        ROQ_HIP_CHECK(hipMemcpy(drq1, rq1.data(), rq1.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(drq2, rq2.data(), rq2.size(), hipMemcpyHostToDevice));
        launch_m5_latent_moe_experts(d_z, d_tids, d_tw, drq1, drq2, Codec::ROQ_RANS, Codec::ROQ_RANS,
                                     0, d_y, d_act, 1, ML, MI, 1, 1, clamp_scale, cb, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> rans_y(ML);
        ROQ_HIP_CHECK(hipMemcpy(rans_y.data(), d_y, ML * 4, hipMemcpyDeviceToHost));
        std::vector<float> ract_ref(MI, 0.0f);
        for (int n = 0; n < MI; ++n) {
            float d = 0.0f;
            for (int c = 0; c < ML; ++c) d += rw1[n * ML + c] * z[c];
            if (d > 0.0f) {
                float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                ract_ref[n] = host_round_bf16(t * t);
            }
        }
        float rans_err = 0.0f;
        for (int l = 0; l < ML; ++l) {
            float d = 0.0f;
            for (int n = 0; n < MI; ++n) d += rw2[l * MI + n] * ract_ref[n];
            rans_err = std::max(rans_err, std::fabs(rans_y[l] - host_round_bf16(d)));
        }
        check(rans_err < 1e-2f, "ROQ_RANS (8-stream Wave32 M=256 rANS) W1 + 2-half W2 MoE parity", rans_err);
        (void)hipFree(drq1); (void)hipFree(drq2);

        // 7. Test Flash-422B exact config: EXPERT_MIXED + ROQ_RANS + TP=2 (slice_roq_rows/cols) + topk=10 + variable pruned heights!
        {
            const int T2 = 4, L2 = 1536, I2 = 512, E2 = 12, topk2 = 10;
            const int effs2[12] = {0, 256, 512, 256, 512, 512, 256, 512, 512, 256, 512, 512};
            std::vector<float> z2(T2 * L2);
            for (auto& v : z2) v = host_round_bf16(0.10f * dist(rng));
            std::vector<int32_t> tids2(T2 * topk2);
            std::vector<float> tw2(T2 * topk2);
            for (int r = 0; r < T2; ++r) {
                for (int k = 0; k < topk2; ++k) {
                    tids2[r * topk2 + k] = (r + k) % E2;
                    tw2[r * topk2 + k] = 0.2f + 0.05f * k;
                }
            }
            std::vector<std::vector<float>> ref_w1(E2), ref_w2(E2);
            std::vector<std::vector<uint8_t>> p1_r[2], p2_r[2];
            for (int rk = 0; rk < 2; ++rk) { p1_r[rk].resize(E2); p2_r[rk].resize(E2); }
            for (int e = 0; e < E2; ++e) {
                int ie = effs2[e];
                if (ie == 0) continue;
                auto full1 = make_rans(ie, L2, 1, ref_w1[e]);
                auto full2 = make_rans(L2, ie, 2, ref_w2[e]);
                for (int rk = 0; rk < 2; ++rk) {
                    p1_r[rk][e] = slice_roq_rows(full1.data(), ie, L2, Codec::ROQ_RANS, rk * (ie / 2), ie / 2);
                    p2_r[rk][e] = slice_roq_cols(full2.data(), L2, ie, Codec::ROQ_RANS, rk * (ie / 2), ie / 2);
                }
            }
            auto pack_mixed = [&](const std::vector<std::vector<uint8_t>>& vecs) {
                size_t tb = align_up(static_cast<size_t>(E2) * sizeof(ExpertSlice), 128);
                size_t tot = tb;
                std::vector<ExpertSlice> tbl(E2);
                for (int e = 0; e < E2; ++e) {
                    tbl[e] = {static_cast<uint32_t>(Codec::ROQ_RANS), 0, vecs[e].empty() ? 0 : tot, vecs[e].size()};
                    tot = align_up(tot + vecs[e].size(), 128);
                }
                std::vector<uint8_t> out(tot, 0);
                std::memcpy(out.data(), tbl.data(), E2 * sizeof(ExpertSlice));
                for (int e = 0; e < E2; ++e) if (!vecs[e].empty()) std::memcpy(out.data() + tbl[e].rel_offset, vecs[e].data(), vecs[e].size());
                return out;
            };
            std::vector<float> got_sum(T2 * L2, 0.0f);
            float *dz2, *dtw2, *dy2, *dact2; int32_t* dtids2;
            ROQ_HIP_CHECK(hipMalloc(&dz2, z2.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dtids2, tids2.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dtw2, tw2.size() * 4));
            ROQ_HIP_CHECK(hipMalloc(&dy2, T2 * L2 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dact2, T2 * topk2 * (I2 / 2) * 4));
            ROQ_HIP_CHECK(hipMemcpy(dz2, z2.data(), z2.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dtids2, tids2.data(), tids2.size() * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dtw2, tw2.data(), tw2.size() * 4, hipMemcpyHostToDevice));
            for (int rk = 0; rk < 2; ++rk) {
                auto b1 = pack_mixed(p1_r[rk]);
                auto b2 = pack_mixed(p2_r[rk]);
                void *dw1, *dw2;
                ROQ_HIP_CHECK(hipMalloc(&dw1, b1.size()));
                ROQ_HIP_CHECK(hipMalloc(&dw2, b2.size()));
                ROQ_HIP_CHECK(hipMemcpy(dw1, b1.data(), b1.size(), hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(dw2, b2.data(), b2.size(), hipMemcpyHostToDevice));
                launch_m5_latent_moe_experts(dz2, dtids2, dtw2, dw1, dw2, Codec::EXPERT_MIXED, Codec::EXPERT_MIXED,
                                             0, dy2, dact2, T2, L2, I2 / 2, E2, topk2, clamp_scale, cb, stream);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> yr(T2 * L2);
                ROQ_HIP_CHECK(hipMemcpy(yr.data(), dy2, yr.size() * 4, hipMemcpyDeviceToHost));
                for (size_t i = 0; i < yr.size(); ++i) got_sum[i] += yr[i];
                (void)hipFree(dw1); (void)hipFree(dw2);
            }
            std::vector<float> ref_sum(T2 * L2, 0.0f);
            for (int r = 0; r < T2; ++r) {
                for (int k = 0; k < topk2; ++k) {
                    int e = tids2[r * topk2 + k];
                    int ie = effs2[e];
                    if (ie == 0) continue;
                    float w = tw2[r * topk2 + k];
                    std::vector<float> act(ie, 0.0f);
                    for (int n = 0; n < ie; ++n) {
                        float d = 0.0f;
                        for (int c = 0; c < L2; ++c) d += ref_w1[e][n * L2 + c] * z2[r * L2 + c];
                        if (d > 0.0f) {
                            float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                            act[n] = host_round_bf16(t * t);
                        }
                    }
                    for (int l = 0; l < L2; ++l) {
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int n = 0; n < ie / 2; ++n) d0 += ref_w2[e][l * ie + n] * act[n];
                        for (int n = ie / 2; n < ie; ++n) d1 += ref_w2[e][l * ie + n] * act[n];
                        ref_sum[r * L2 + l] += w * host_round_bf16(d0) + w * host_round_bf16(d1);
                    }
                }
            }
            float tp2_err = 0.0f;
            for (size_t i = 0; i < ref_sum.size(); ++i) tp2_err = std::max(tp2_err, std::fabs(got_sum[i] - ref_sum[i]));
            check(tp2_err < 2e-2f, "ROQ_RANS EXPERT_MIXED TP=2 topk=10 Flash-422B (L=1536, pruned) parity", tp2_err);
            (void)hipFree(dz2); (void)hipFree(dtids2); (void)hipFree(dtw2); (void)hipFree(dy2); (void)hipFree(dact2);
        }

        // 8. Exact ROQ_QT10 / QT125 / QT15 / QT20 Tail-Biting 10-bit 2D-Gaussian Trellis W1 & W2 parity!
        {
            auto host_cb_bundle = build_universal_codebooks();
            auto dequant_qt_host = [&](const std::vector<uint8_t>& buf, int rows, int cols, Codec qc) {
                int V = (qc == Codec::ROQ_QT125) ? 4 : 2;
                int B = (qc == Codec::ROQ_QT10) ? 2 : (qc == Codec::ROQ_QT125 ? 5 : (qc == Codec::ROQ_QT15 ? 3 : 4));
                int steps = 128 / V;
                int words = (steps * B) / 32;
                int init_steps = (10 + B - 1) / B;
                size_t blk_b = block_bytes_for_codec(qc);
                size_t hdr = row_scales_padded_bytes(rows, qc);
                const float* rs = reinterpret_cast<const float*>(buf.data());
                const uint8_t* body = buf.data() + hdr;
                int nb = cols / 128;
                std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
                for (int r = 0; r < rows; ++r) {
                    float scale = rs[r];
                    for (int b = 0; b < nb; ++b) {
                        const uint32_t* rw = reinterpret_cast<const uint32_t*>(body + (static_cast<size_t>(r) * nb + b) * blk_b);
                        (void)words;
                        uint32_t st = 0u;
                        for (int t = steps - init_steps; t < steps; ++t) {
                            st = ((st << B) | qt_extract_bits(rw, static_cast<uint32_t>(t * B), B)) & 1023u;
                        }
                        for (int t = 0; t < steps; ++t) {
                            st = ((st << B) | qt_extract_bits(rw, static_cast<uint32_t>(t * B), B)) & 1023u;
                            uint32_t h0 = qt_state_hash2d(st, 0u);
                            out[static_cast<size_t>(r) * cols + b * 128 + t * V + 0] = host_cb_bundle.cb_2d_256[h0][0] * scale;
                            out[static_cast<size_t>(r) * cols + b * 128 + t * V + 1] = host_cb_bundle.cb_2d_256[h0][1] * scale;
                            if (V == 4) {
                                uint32_t h1 = qt_state_hash2d(st, 1u);
                                out[static_cast<size_t>(r) * cols + b * 128 + t * V + 2] = host_cb_bundle.cb_2d_256[h1][0] * scale;
                                out[static_cast<size_t>(r) * cols + b * 128 + t * V + 3] = host_cb_bundle.cb_2d_256[h1][1] * scale;
                            }
                        }
                    }
                }
                return out;
            };

            const Codec qt_codecs[4] = {Codec::ROQ_QT10, Codec::ROQ_QT125, Codec::ROQ_QT15, Codec::ROQ_QT20};
            std::vector<float> src_w1(MI * ML), src_w2(ML * MI);
            for (auto& v : src_w1) v = 0.06f * dist(rng);
            for (auto& v : src_w2) v = 0.06f * dist(rng);
            for (Codec qc : qt_codecs) {
                auto qb1 = quantize_matrix_qt_gptq_gpu(src_w1.data(), nullptr, nullptr, MI, ML, qc, 0, cb, 0);
                auto qb2 = quantize_matrix_qt_gptq_gpu(src_w2.data(), nullptr, nullptr, ML, MI, qc, 0, cb, 0);
                auto ref1 = dequant_qt_host(qb1, MI, ML, qc);
                auto ref2 = dequant_qt_host(qb2, ML, MI, qc);

                void *dqb1, *dqb2;
                ROQ_HIP_CHECK(hipMalloc(&dqb1, qb1.size()));
                ROQ_HIP_CHECK(hipMalloc(&dqb2, qb2.size()));
                ROQ_HIP_CHECK(hipMemcpy(dqb1, qb1.data(), qb1.size(), hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(dqb2, qb2.data(), qb2.size(), hipMemcpyHostToDevice));
                launch_m5_latent_moe_experts(d_z, d_tids, d_tw, dqb1, dqb2, qc, qc,
                                             0, d_y, d_act, 1, ML, MI, 1, 1, clamp_scale, cb, stream);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> qt_y(ML);
                ROQ_HIP_CHECK(hipMemcpy(qt_y.data(), d_y, ML * 4, hipMemcpyDeviceToHost));
                std::vector<float> qact_ref(MI, 0.0f);
                for (int n = 0; n < MI; ++n) {
                    float d = 0.0f;
                    for (int c = 0; c < ML; ++c) d += ref1[n * ML + c] * z[c];
                    if (d > 0.0f) {
                        float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                        qact_ref[n] = host_round_bf16(t * t);
                    }
                }
                float qt_err = 0.0f;
                for (int l = 0; l < ML; ++l) {
                    float d = 0.0f;
                    for (int n = 0; n < MI; ++n) d += ref2[l * MI + n] * qact_ref[n];
                    qt_err = std::max(qt_err, std::fabs(qt_y[l] - host_round_bf16(d)));
                }
                std::string label = std::string(codec_name(qc)) + " Tail-Biting Trellis GPU encode + MoE W1/W2 parity";
                check(qt_err < 1e-2f, label.c_str(), qt_err);
                (void)hipFree(dqb1); (void)hipFree(dqb2);
            }

            // 8b. Exact ROQ-QT v2 (20-iter Viterbi-EM + WAVA Tail-Biting + 4KB-LDS 16-WG/CU QT10 kernel) parity & SQNR!
            {
                cb.use_qt_v2 = true;
                auto f16_to_f32 = [](uint16_t bits) -> float {
                    __half h; std::memcpy(&h, &bits, 2); return __half2float(h);
                };
                auto dequant_qt_v2_host = [&](const std::vector<uint8_t>& buf, int rows, int cols, Codec qc) {
                    int V = (qc == Codec::ROQ_QT125) ? 4 : 2;
                    int B = (qc == Codec::ROQ_QT10) ? 2 : (qc == Codec::ROQ_QT125 ? 5 : (qc == Codec::ROQ_QT15 ? 3 : 4));
                    int steps = 128 / V;
                    int init_steps = (10 + B - 1) / B;
                    size_t blk_b = block_bytes_for_codec(qc);
                    size_t hdr = row_scales_padded_bytes(rows, qc);
                    const float* rs = reinterpret_cast<const float*>(buf.data());
                    const uint8_t* body = buf.data() + hdr;
                    const uint16_t* t0 = (qc == Codec::ROQ_QT10) ? kQt10V2_fp16 :
                                         ((qc == Codec::ROQ_QT125) ? kQt125V2_0_fp16 :
                                          ((qc == Codec::ROQ_QT15) ? kQt15V2_fp16 : kQt20V2_fp16));
                    const uint16_t* t1 = kQt125V2_1_fp16;
                    int nb = cols / 128;
                    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
                    for (int r = 0; r < rows; ++r) {
                        float scale = rs[r];
                        for (int b = 0; b < nb; ++b) {
                            const uint32_t* rw = reinterpret_cast<const uint32_t*>(body + (static_cast<size_t>(r) * nb + b) * blk_b);
                            uint32_t st = 0u;
                            for (int t = steps - init_steps; t < steps; ++t) {
                                st = ((st << B) | qt_extract_bits(rw, static_cast<uint32_t>(t * B), B)) & 1023u;
                            }
                            for (int t = 0; t < steps; ++t) {
                                st = ((st << B) | qt_extract_bits(rw, static_cast<uint32_t>(t * B), B)) & 1023u;
                                out[static_cast<size_t>(r) * cols + b * 128 + t * V + 0] = f16_to_f32(t0[st * 2 + 0]) * scale;
                                out[static_cast<size_t>(r) * cols + b * 128 + t * V + 1] = f16_to_f32(t0[st * 2 + 1]) * scale;
                                if (V == 4) {
                                    out[static_cast<size_t>(r) * cols + b * 128 + t * V + 2] = f16_to_f32(t1[st * 2 + 0]) * scale;
                                    out[static_cast<size_t>(r) * cols + b * 128 + t * V + 3] = f16_to_f32(t1[st * 2 + 1]) * scale;
                                }
                            }
                        }
                    }
                    return out;
                };
                for (Codec qc : qt_codecs) {
                    auto qb1 = quantize_matrix_qt_gptq_gpu(src_w1.data(), nullptr, nullptr, MI, ML, qc, 0, cb, 0);
                    auto qb2 = quantize_matrix_qt_gptq_gpu(src_w2.data(), nullptr, nullptr, ML, MI, qc, 0, cb, 0);
                    auto ref1 = dequant_qt_v2_host(qb1, MI, ML, qc);
                    auto ref2 = dequant_qt_v2_host(qb2, ML, MI, qc);
                    double sig = 0.0, err = 0.0;
                    for (size_t i = 0; i < src_w1.size(); ++i) {
                        sig += static_cast<double>(src_w1[i]) * src_w1[i];
                        double d = src_w1[i] - ref1[i];
                        err += d * d;
                    }
                    double sqnr = 10.0 * std::log10(sig / std::max(err, 1e-18));
                    void *dqb1, *dqb2;
                    ROQ_HIP_CHECK(hipMalloc(&dqb1, qb1.size()));
                    ROQ_HIP_CHECK(hipMalloc(&dqb2, qb2.size()));
                    ROQ_HIP_CHECK(hipMemcpy(dqb1, qb1.data(), qb1.size(), hipMemcpyHostToDevice));
                    ROQ_HIP_CHECK(hipMemcpy(dqb2, qb2.data(), qb2.size(), hipMemcpyHostToDevice));
                    launch_m5_latent_moe_experts(d_z, d_tids, d_tw, dqb1, dqb2, qc, qc,
                                                 0, d_y, d_act, 1, ML, MI, 1, 1, clamp_scale, cb, stream,
                                                 true, qc == Codec::ROQ_QT10);
                    ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                    std::vector<float> qt_y(ML);
                    ROQ_HIP_CHECK(hipMemcpy(qt_y.data(), d_y, ML * 4, hipMemcpyDeviceToHost));
                    std::vector<float> qact_ref(MI, 0.0f);
                    for (int n = 0; n < MI; ++n) {
                        float d = 0.0f;
                        for (int c = 0; c < ML; ++c) d += ref1[n * ML + c] * z[c];
                        if (d > 0.0f) {
                            float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                            qact_ref[n] = host_round_bf16(t * t);
                        }
                    }
                    float qt_err = 0.0f;
                    for (int l = 0; l < ML; ++l) {
                        float d = 0.0f;
                        for (int n = 0; n < MI; ++n) d += ref2[l * MI + n] * qact_ref[n];
                        qt_err = std::max(qt_err, std::fabs(qt_y[l] - host_round_bf16(d)));
                    }
                    char lbuf[160];
                    snprintf(lbuf, sizeof(lbuf), "%s v2 (VEM+WAVA, SQNR=%.2f dB) MoE W1/W2 parity", codec_name(qc), sqnr);
                    check(qt_err < 1e-2f, lbuf, qt_err);
                    (void)hipFree(dqb1); (void)hipFree(dqb2);
                }
                cb.use_qt_v2 = false;
            }

            // ROQ-T158 (1.75 bpw Base-3 Packed Ternary {-1, 0, +1} + gfx1201 v_dot4_i32_iu8) GPU encode + MoE W1/W2 + dense GEMV + WMMA parity!
            {
                auto dequant_t158_host = [](const std::vector<uint8_t>& payload, int rows, int cols) {
                    int nb = cols / 128;
                    const BlockT158* blks = reinterpret_cast<const BlockT158*>(payload.data());
                    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
                    for (int r = 0; r < rows; ++r) {
                        for (int b = 0; b < nb; ++b) {
                            const BlockT158& blk = blks[static_cast<size_t>(r) * nb + b];
                            __half hs;
                            std::memcpy(&hs, &blk.scale_fp16, 2);
                            float sc = __half2float(hs);
                            for (int bi = 0; bi < 26; ++bi) {
                                int v = blk.packed[bi];
                                int cnt = (bi < 25) ? 5 : 3;
                                for (int k = 0; k < cnt; ++k) {
                                    int tr = (v % 3) - 1;
                                    v /= 3;
                                    out[static_cast<size_t>(r) * cols + b * 128 + bi * 5 + k] = static_cast<float>(tr) * sc;
                                }
                            }
                        }
                    }
                    return out;
                };
                auto tb1 = quantize_matrix_qt_gptq_gpu(src_w1.data(), nullptr, nullptr, MI, ML, Codec::ROQ_T158, 0, cb, 0);
                auto tb2 = quantize_matrix_qt_gptq_gpu(src_w2.data(), nullptr, nullptr, ML, MI, Codec::ROQ_T158, 0, cb, 0);
                auto ref1 = dequant_t158_host(tb1, MI, ML);
                auto ref2 = dequant_t158_host(tb2, ML, MI);

                void *dtb1, *dtb2;
                ROQ_HIP_CHECK(hipMalloc(&dtb1, tb1.size()));
                ROQ_HIP_CHECK(hipMalloc(&dtb2, tb2.size()));
                ROQ_HIP_CHECK(hipMemcpy(dtb1, tb1.data(), tb1.size(), hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(dtb2, tb2.data(), tb2.size(), hipMemcpyHostToDevice));
                launch_m5_latent_moe_experts(d_z, d_tids, d_tw, dtb1, dtb2, Codec::ROQ_T158, Codec::ROQ_T158,
                                             0, d_y, d_act, 1, ML, MI, 1, 1, clamp_scale, cb, stream);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> t_y(ML);
                ROQ_HIP_CHECK(hipMemcpy(t_y.data(), d_y, ML * 4, hipMemcpyDeviceToHost));
                std::vector<float> tact_ref(MI, 0.0f);
                for (int n = 0; n < MI; ++n) {
                    float d = 0.0f;
                    for (int c = 0; c < ML; ++c) d += ref1[n * ML + c] * z[c];
                    if (d > 0.0f) {
                        float t = host_round_bf16(clamp_scale * std::tanh(d / clamp_scale));
                        tact_ref[n] = host_round_bf16(t * t);
                    }
                }
                float t_err = 0.0f;
                for (int l = 0; l < ML; ++l) {
                    float d = 0.0f;
                    for (int n = 0; n < MI; ++n) d += ref2[l * MI + n] * tact_ref[n];
                    t_err = std::max(t_err, std::fabs(t_y[l] - host_round_bf16(d)));
                }
                check(t_err < 3e-2f, "ROQ-T158 Base-3 Ternary {-1,0,+1} GPU encode + gfx1201 v_dot4_i32_iu8 MoE W1/W2 parity", t_err);

                // Also verify dense GEMV (M=1) & FP8 WMMA (M=32) for ROQ-T158!
                float *d_gx, *d_gy;
                std::vector<float> gx(32 * ML);
                for (auto& v : gx) v = 0.5f * dist(rng);
                ROQ_HIP_CHECK(hipMalloc(&d_gx, gx.size() * 4));
                ROQ_HIP_CHECK(hipMalloc(&d_gy, 32 * MI * 4));
                ROQ_HIP_CHECK(hipMemcpy(d_gx, gx.data(), gx.size() * 4, hipMemcpyHostToDevice));
                launch_roq_gemv(d_gx, dtb1, d_gy, 1, MI, ML, Codec::ROQ_T158, cb, stream, false, 0, 0.0f, false);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> gy1(MI);
                ROQ_HIP_CHECK(hipMemcpy(gy1.data(), d_gy, MI * 4, hipMemcpyDeviceToHost));
                float g1_err = 0.0f;
                for (int n = 0; n < MI; ++n) {
                    float d = 0.0f;
                    for (int c = 0; c < ML; ++c) d += ref1[n * ML + c] * gx[c];
                    g1_err = std::max(g1_err, std::fabs(gy1[n] - d));
                }
                check(g1_err < 3e-2f, "ROQ-T158 Dense M=1 v_dot4_i32_iu8 GEMV parity", g1_err);

                launch_roq_gemm_wmma(d_gx, dtb1, d_gy, 32, MI, ML, Codec::ROQ_T158, cb, stream, false, false, false, 0.0f);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                std::vector<float> gy32(32 * MI);
                ROQ_HIP_CHECK(hipMemcpy(gy32.data(), d_gy, gy32.size() * 4, hipMemcpyDeviceToHost));
                float g32_err = 0.0f;
                for (int m = 0; m < 32; ++m) {
                    for (int n = 0; n < MI; ++n) {
                        float d = 0.0f;
                        for (int c = 0; c < ML; ++c) d += ref1[n * ML + c] * gx[m * ML + c];
                        g32_err = std::max(g32_err, std::fabs(gy32[m * MI + n] - d));
                    }
                }
                check(g32_err < 5e-2f, "ROQ-T158 Dense M=32 Native FP8 WMMA GEMM parity", g32_err);
                (void)hipFree(d_gx); (void)hipFree(d_gy);
                (void)hipFree(dtb1); (void)hipFree(dtb2);
            }

            // ROQ v3: Verify QT175 / QT25 / QT30 in Mistral-5 fast W1/W2 MoE kernels!
            {
                const int VL = 256, VI = 128;
                cb.use_qt_v2 = true;
                std::vector<float> zv(VL), w1f(VI * VL), w2f(VL * VI);
                for (auto& v : zv)  v = 0.25f * dist(rng);
                for (auto& v : w1f) v = 0.08f * dist(rng);
                for (auto& v : w2f) v = 0.08f * dist(rng);
                // Exact FP32 reference: y = W2 @ clamped_relu2(W1 @ z)
                std::vector<float> act_r(VI), y_r(VL, 0.0f);
                for (int i = 0; i < VI; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < VL; ++c) s += w1f[i * VL + c] * zv[c];
                    float p = std::max(0.0f, s);
                    act_r[i] = std::min(p * p, 16.0f);
                }
                for (int l = 0; l < VL; ++l) {
                    float s = 0.0f;
                    for (int i = 0; i < VI; ++i) s += w2f[l * VI + i] * act_r[i];
                    y_r[l] = s;
                }
                float *dzv, *dzrot, *dyv, *dactv, *dtwv;
                int32_t* dtidv;
                int32_t h_tid = 0; float h_tw = 1.0f;
                ROQ_HIP_CHECK(hipMalloc(&dzv, VL * 4));
                ROQ_HIP_CHECK(hipMalloc(&dzrot, VL * 4));
                ROQ_HIP_CHECK(hipMalloc(&dyv, VL * 4));
                ROQ_HIP_CHECK(hipMalloc(&dactv, VI * 4));
                ROQ_HIP_CHECK(hipMalloc(&dtidv, 4));
                ROQ_HIP_CHECK(hipMalloc(&dtwv, 4));
                ROQ_HIP_CHECK(hipMemcpy(dzv, zv.data(), VL * 4, hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(dtidv, &h_tid, 4, hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(dtwv, &h_tw, 4, hipMemcpyHostToDevice));
                for (Codec qc : {Codec::ROQ_QT175, Codec::ROQ_QT25, Codec::ROQ_QT30}) {
                    uint32_t s1 = 0x55110001u, s2 = 0x55110002u;
                    auto q1 = quantize_matrix_qt_gptq_gpu(w1f.data(), nullptr, nullptr, VI, VL, qc, s1, cb, 0);
                    auto q2 = quantize_matrix_qt_gptq_gpu(w2f.data(), nullptr, nullptr, VL, VI, qc, s2, cb, 0);
                    void *dw1q, *dw2q;
                    ROQ_HIP_CHECK(hipMalloc(&dw1q, q1.size()));
                    ROQ_HIP_CHECK(hipMalloc(&dw2q, q2.size()));
                    ROQ_HIP_CHECK(hipMemcpy(dw1q, q1.data(), q1.size(), hipMemcpyHostToDevice));
                    ROQ_HIP_CHECK(hipMemcpy(dw2q, q2.data(), q2.size(), hipMemcpyHostToDevice));
                    launch_fwht128_rademacher(dzv, dzrot, 1, VL, s1, false, stream);
                    launch_m5_latent_moe_experts(dzrot, dtidv, dtwv, dw1q, dw2q, qc, qc, s2,
                                                 dyv, dactv, 1, VL, VI, 1, 1, 16.0f, cb, stream,
                                                 true, false, false, false, true);
                    ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                    std::vector<float> got(VL);
                    ROQ_HIP_CHECK(hipMemcpy(got.data(), dyv, VL * 4, hipMemcpyDeviceToHost));
                    double dot = 0, na = 0, nb = 0;
                    for (int l = 0; l < VL; ++l) { dot += got[l] * y_r[l]; na += got[l] * got[l]; nb += y_r[l] * y_r[l]; }
                    double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-18));
                    double min_cos = (qc == Codec::ROQ_QT175) ? 0.88 : ((qc == Codec::ROQ_QT25) ? 0.95 : 0.97);
                    std::string lbl = std::string("Mistral-5 MoE fast QT v3 (") + codec_name(qc) + ") cos >= " + std::to_string(min_cos);
                    check(cos_sim >= min_cos, lbl.c_str(), static_cast<float>(1.0 - cos_sim));
                    (void)hipFree(dw1q); (void)hipFree(dw2q);
                }
                (void)hipFree(dzv); (void)hipFree(dzrot); (void)hipFree(dyv);
                (void)hipFree(dactv); (void)hipFree(dtidv); (void)hipFree(dtwv);
            }

            // Flash-422B v4-turbo/ultra ROQ-QT* Parity: T=1 LDS-LUT, T=4 MTP Dedup, and T=48 Grouped FP8 WMMA
            // with EXPERT_MIXED variable pruned heights + nonzero w2_hadamard_seed FWHT-128!
            {
                const int QE = 8, QK = 3, QL = 256, QI = 384;
                const uint32_t qs1 = 0x55220010u, qs2 = 0x55220020u;
                cb.use_qt_v2 = true;
                // Test BOTH uniform QT20/QT15 (v4-turbo/turbo) AND mixed QT15+QT125 / QT10 (ultra/v4-ultra)!
                for (int mode = 0; mode < 2; ++mode) {
                    const char* mname = (mode == 0) ? "QT20/QT15 (v4-turbo)" : "QT15+QT125/QT10 (ultra)";
                    const int eff_h[QE] = {384, 256, 384, 128, 256, 384, 256, 128}; // variable pruned heights!
                    size_t hdr = align_up(static_cast<size_t>(QE) * sizeof(ExpertSlice), 128);
                    std::vector<ExpertSlice> tbl1(QE), tbl2(QE);
                    std::vector<std::vector<uint8_t>> v1(QE), v2(QE);
                    size_t tot1 = hdr, tot2 = hdr;
                    for (int e = 0; e < QE; ++e) {
                        int ie = eff_h[e];
                        Codec c1 = (mode == 0) ? Codec::ROQ_QT20 : ((e & 1) ? Codec::ROQ_QT125 : Codec::ROQ_QT15);
                        Codec c2 = (mode == 0) ? Codec::ROQ_QT15 : Codec::ROQ_QT10;
                        std::vector<float> fw1(ie * QL), fw2(QL * ie);
                        for (auto& x : fw1) x = 0.08f * dist(rng);
                        for (auto& x : fw2) x = 0.08f * dist(rng);
                        v1[e] = quantize_matrix_qt_gptq_gpu(fw1.data(), nullptr, nullptr, ie, QL, c1, qs1, cb, 0);
                        v2[e] = quantize_matrix_qt_gptq_gpu(fw2.data(), nullptr, nullptr, QL, ie, c2, qs2, cb, 0);
                        tbl1[e] = {static_cast<uint32_t>(c1), qs1, tot1, v1[e].size()};
                        tbl2[e] = {static_cast<uint32_t>(c2), qs2, tot2, v2[e].size()};
                        tot1 = align_up(tot1 + v1[e].size(), 128);
                        tot2 = align_up(tot2 + v2[e].size(), 128);
                    }
                    std::vector<uint8_t> b1(tot1, 0), b2(tot2, 0);
                    std::memcpy(b1.data(), tbl1.data(), QE * sizeof(ExpertSlice));
                    std::memcpy(b2.data(), tbl2.data(), QE * sizeof(ExpertSlice));
                    for (int e = 0; e < QE; ++e) {
                        std::memcpy(b1.data() + tbl1[e].rel_offset, v1[e].data(), v1[e].size());
                        std::memcpy(b2.data() + tbl2[e].rel_offset, v2[e].data(), v2[e].size());
                    }
                    void *dw1q, *dw2q;
                    ROQ_HIP_CHECK(hipMalloc(&dw1q, tot1));
                    ROQ_HIP_CHECK(hipMalloc(&dw2q, tot2));
                    ROQ_HIP_CHECK(hipMemcpy(dw1q, b1.data(), tot1, hipMemcpyHostToDevice));
                    ROQ_HIP_CHECK(hipMemcpy(dw2q, b2.data(), tot2, hipMemcpyHostToDevice));

                    const int QT = 640; // Exercises BOTH BM=32 (T=48) and BM=64 (T=640) coalesced-slab paths!
                    std::vector<float> hz(QT * QL), hw(QT * QK);
                    std::vector<int32_t> hids(QT * QK);
                    for (auto& x : hz) x = 0.25f * dist(rng);
                    for (int t = 0; t < QT; ++t) {
                        int e0 = (t * 3 + 1) % QE;
                        hids[t * QK + 0] = e0;
                        hids[t * QK + 1] = (e0 + 2) % QE;
                        hids[t * QK + 2] = (e0 + 5) % QE;
                        hw[t * QK + 0] = 0.50f; hw[t * QK + 1] = 0.30f; hw[t * QK + 2] = 0.20f;
                    }
                    float *dzq, *dzr, *dy_ref, *dy_dedup, *dy_wmma32, *dy_wmma64, *dactq, *dtwq;
                    int32_t* dtidq;
                    ROQ_HIP_CHECK(hipMalloc(&dzq, QT * QL * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dzr, QT * QL * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dy_ref, QT * QL * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dy_dedup, 4 * QL * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dy_wmma32, 48 * QL * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dy_wmma64, QT * QL * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dactq, QT * QK * QI * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dtwq, QT * QK * 4));
                    ROQ_HIP_CHECK(hipMalloc(&dtidq, QT * QK * 4));
                    ROQ_HIP_CHECK(hipMemcpy(dzq, hz.data(), QT * QL * 4, hipMemcpyHostToDevice));
                    ROQ_HIP_CHECK(hipMemcpy(dtwq, hw.data(), QT * QK * 4, hipMemcpyHostToDevice));
                    ROQ_HIP_CHECK(hipMemcpy(dtidq, hids.data(), QT * QK * 4, hipMemcpyHostToDevice));
                    launch_fwht128_rademacher(dzq, dzr, QT, QL, qs1, false, stream);

                    Codec u1 = (mode == 0) ? Codec::ROQ_QT20 : Codec::FP32;
                    Codec u2 = (mode == 0) ? Codec::ROQ_QT15 : Codec::ROQ_QT10;

                    // Reference: scalar per-token path (allow_grouped = false -> exercises specialized LDS-LUT W1/W2!)
                    launch_m5_latent_moe_experts(dzr, dtidq, dtwq, dw1q, dw2q,
                                                 Codec::EXPERT_MIXED, Codec::EXPERT_MIXED, qs2,
                                                 dy_ref, dactq, QT, QL, QI, QE, QK, 16.0f, cb, stream,
                                                 true, mode == 1, false, false, true, false, false, u1, u2);
                    // MTP T=4 Dedup path
                    launch_m5_latent_moe_experts(dzr, dtidq, dtwq, dw1q, dw2q,
                                                 Codec::EXPERT_MIXED, Codec::EXPERT_MIXED, qs2,
                                                 dy_dedup, dactq, 4, QL, QI, QE, QK, 16.0f, cb, stream,
                                                 true, mode == 1, false, false, true, false, true, u1, u2);
                    // Grouped BM=32 Coalesced-Slab FP8 WMMA prefill path (T=48)
                    launch_m5_latent_moe_experts(dzr, dtidq, dtwq, dw1q, dw2q,
                                                 Codec::EXPERT_MIXED, Codec::EXPERT_MIXED, qs2,
                                                 dy_wmma32, dactq, 48, QL, QI, QE, QK, 16.0f, cb, stream,
                                                 true, mode == 1, false, false, true, false, true, u1, u2);
                    // Grouped BM=64 Coalesced-Slab FP8 WMMA prefill path (T=640)
                    launch_m5_latent_moe_experts(dzr, dtidq, dtwq, dw1q, dw2q,
                                                 Codec::EXPERT_MIXED, Codec::EXPERT_MIXED, qs2,
                                                 dy_wmma64, dactq, QT, QL, QI, QE, QK, 16.0f, cb, stream,
                                                 true, mode == 1, false, false, true, false, true, u1, u2);
                    ROQ_HIP_CHECK(hipStreamSynchronize(stream));

                    std::vector<float> yref(QT * QL), yded(4 * QL), yw32(48 * QL), yw64(QT * QL);
                    ROQ_HIP_CHECK(hipMemcpy(yref.data(), dy_ref, yref.size() * 4, hipMemcpyDeviceToHost));
                    ROQ_HIP_CHECK(hipMemcpy(yded.data(), dy_dedup, yded.size() * 4, hipMemcpyDeviceToHost));
                    ROQ_HIP_CHECK(hipMemcpy(yw32.data(), dy_wmma32, yw32.size() * 4, hipMemcpyDeviceToHost));
                    ROQ_HIP_CHECK(hipMemcpy(yw64.data(), dy_wmma64, yw64.size() * 4, hipMemcpyDeviceToHost));

                    float ded_err = 0.0f;
                    for (size_t i = 0; i < yded.size(); ++i) ded_err = std::max(ded_err, std::fabs(yded[i] - yref[i]));
                    auto calc_cos = [&](const std::vector<float>& got) {
                        double d_num = 0, d_na = 0, d_nb = 0;
                        for (size_t i = 0; i < got.size(); ++i) {
                            d_num += static_cast<double>(yref[i]) * got[i];
                            d_na  += static_cast<double>(yref[i]) * yref[i];
                            d_nb  += static_cast<double>(got[i]) * got[i];
                        }
                        return d_num / std::sqrt(std::max(d_na * d_nb, 1e-18));
                    };
                    double cos32 = calc_cos(yw32);
                    double cos64 = calc_cos(yw64);
                    char l1[160], l2[160], l3[160];
                    snprintf(l1, sizeof(l1), "ROQ-QT %s T=4 MTP Dedup vs T=1 LDS-LUT exact parity", mname);
                    snprintf(l2, sizeof(l2), "ROQ-QT %s T=48 BM=32 Coalesced-Slab FP8 WMMA + FWHT-128 (cos=%.6f)", mname, cos32);
                    snprintf(l3, sizeof(l3), "ROQ-QT %s T=640 BM=64 Coalesced-Slab FP8 WMMA + FWHT-128 (cos=%.6f)", mname, cos64);
                    check(ded_err < 1e-4f, l1, ded_err);
                    check(cos32 > 0.998, l2, static_cast<float>(1.0 - cos32));
                    check(cos64 > 0.998, l3, static_cast<float>(1.0 - cos64));

                    (void)hipFree(dw1q); (void)hipFree(dw2q);
                    (void)hipFree(dzq); (void)hipFree(dzr); (void)hipFree(dy_ref);
                    (void)hipFree(dy_dedup); (void)hipFree(dy_wmma32); (void)hipFree(dy_wmma64);
                    (void)hipFree(dactq); (void)hipFree(dtwq); (void)hipFree(dtidq);
                }
                cb.use_qt_v2 = false;
            }
        }

        cb.free(0);
        (void)hipFree(dq1); (void)hipFree(dq2);
        (void)hipFree(d_w1); (void)hipFree(d_w2); (void)hipFree(d_z);
        (void)hipFree(d_tids); (void)hipFree(d_tw); (void)hipFree(d_y); (void)hipFree(d_act);
    }

    // 8. Test Batched Speculative GDP (`launch_m5_gdp_forward_spec_batch`, B=3, V=4) + per-step snapshots vs B=1!
    {
        const int B = 3, V = 4, Hn = 4, DK = 128, DV = 64, NH = 3;
        const int HEAD_CH = DK + NH * DK + NH * DV; // 704
        const int stride = Hn * (HEAD_CH + DV + 1 + NH);
        const size_t s_elems = static_cast<size_t>(Hn) * DV * DK;
        const size_t c_elems = static_cast<size_t>(Hn) * 3 * HEAD_CH;

        std::vector<float> qkvg(static_cast<size_t>(B * V) * stride);
        std::vector<float> cq(Hn * DK * 4), ck(Hn * NH * DK * 4), cv(Hn * NH * DV * 4);
        std::vector<float> alog(Hn, -1.2f), dtb(Hn, 0.15f), onorm(Hn * DV, 1.0f);
        for (auto& v : qkvg) v = host_round_bf16(0.25f * dist(rng));
        for (auto& v : cq) v = 0.2f * dist(rng);
        for (auto& v : ck) v = 0.2f * dist(rng);
        for (auto& v : cv) v = 0.2f * dist(rng);
        for (auto& v : onorm) v = 1.0f + 0.1f * dist(rng);

        std::vector<std::vector<float>> init_S(B), init_C(B);
        for (int b = 0; b < B; ++b) {
            init_S[b].resize(s_elems); init_C[b].resize(c_elems);
            for (auto& v : init_S[b]) v = 0.05f * dist(rng);
            for (auto& v : init_C[b]) v = 0.1f * dist(rng);
        }

        float *d_qkvg, *d_cq, *d_ck, *d_cv, *d_al, *d_dt, *d_on, *d_y_bat;
        ROQ_HIP_CHECK(hipMalloc(&d_qkvg, qkvg.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cq, cq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ck, ck.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_cv, cv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_al, alog.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_dt, dtb.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_on, onorm.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y_bat, static_cast<size_t>(B * V) * Hn * DV * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_qkvg, qkvg.data(), qkvg.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cq, cq.data(), cq.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_ck, ck.data(), ck.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_cv, cv.data(), cv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_al, alog.data(), alog.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_dt, dtb.data(), dtb.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_on, onorm.data(), onorm.size() * 4, hipMemcpyHostToDevice));

        // Reference: step-by-step single-sequence GDP recording snapshots at each step 0..V-1
        std::vector<float> ref_y(static_cast<size_t>(B * V) * Hn * DV);
        std::vector<std::vector<float>> ref_S_snap(B), ref_C_snap(B);
        for (int b = 0; b < B; ++b) {
            ref_S_snap[b].resize(static_cast<size_t>(V) * s_elems);
            ref_C_snap[b].resize(static_cast<size_t>(V) * c_elems);
            float *dSr, *dCr, *dyr;
            ROQ_HIP_CHECK(hipMalloc(&dSr, s_elems * 4));
            ROQ_HIP_CHECK(hipMalloc(&dCr, c_elems * 4));
            ROQ_HIP_CHECK(hipMalloc(&dyr, Hn * DV * 4));
            ROQ_HIP_CHECK(hipMemcpy(dSr, init_S[b].data(), s_elems * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dCr, init_C[b].data(), c_elems * 4, hipMemcpyHostToDevice));
            for (int t = 0; t < V; ++t) {
                launch_m5_gdp_forward(d_qkvg + static_cast<size_t>(b * V + t) * stride,
                                      d_cq, d_ck, d_cv, d_al, d_dt, d_on, dSr, dCr, dyr,
                                      1, Hn, 1e-5f, -1e9f, true, stream);
                ROQ_HIP_CHECK(hipStreamSynchronize(stream));
                ROQ_HIP_CHECK(hipMemcpy(ref_y.data() + static_cast<size_t>(b * V + t) * Hn * DV,
                                        dyr, Hn * DV * 4, hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(ref_S_snap[b].data() + static_cast<size_t>(t) * s_elems,
                                        dSr, s_elems * 4, hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(ref_C_snap[b].data() + static_cast<size_t>(t) * c_elems,
                                        dCr, c_elems * 4, hipMemcpyDeviceToHost));
            }
            (void)hipFree(dSr); (void)hipFree(dCr); (void)hipFree(dyr);
        }

        // Batched speculative GDP kernel (ONE launch across all B=3, V=4 + snapshots!)
        float *dS_b[3], *dC_b[3], *dSs_b[3], *dCs_b[3];
        for (int b = 0; b < B; ++b) {
            ROQ_HIP_CHECK(hipMalloc(&dS_b[b], s_elems * 4));
            ROQ_HIP_CHECK(hipMalloc(&dC_b[b], c_elems * 4));
            ROQ_HIP_CHECK(hipMalloc(&dSs_b[b], static_cast<size_t>(V) * s_elems * 4));
            ROQ_HIP_CHECK(hipMalloc(&dCs_b[b], static_cast<size_t>(V) * c_elems * 4));
            ROQ_HIP_CHECK(hipMemcpy(dS_b[b], init_S[b].data(), s_elems * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dC_b[b], init_C[b].data(), c_elems * 4, hipMemcpyHostToDevice));
        }
        float **ddS, **ddC, **ddSs, **ddCs;
        ROQ_HIP_CHECK(hipMalloc(&ddS,  B * sizeof(float*)));
        ROQ_HIP_CHECK(hipMalloc(&ddC,  B * sizeof(float*)));
        ROQ_HIP_CHECK(hipMalloc(&ddSs, B * sizeof(float*)));
        ROQ_HIP_CHECK(hipMalloc(&ddCs, B * sizeof(float*)));
        ROQ_HIP_CHECK(hipMemcpy(ddS,  dS_b,  B * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(ddC,  dC_b,  B * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(ddSs, dSs_b, B * sizeof(float*), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(ddCs, dCs_b, B * sizeof(float*), hipMemcpyHostToDevice));

        launch_m5_gdp_forward_spec_batch(d_qkvg, d_cq, d_ck, d_cv, d_al, d_dt, d_on,
                                         ddS, ddC, ddSs, ddCs, d_y_bat, B, V, Hn, 1e-5f, -1e9f, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> got_y(ref_y.size());
        ROQ_HIP_CHECK(hipMemcpy(got_y.data(), d_y_bat, got_y.size() * 4, hipMemcpyDeviceToHost));
        float err_y = 0.0f, err_s = 0.0f, err_c = 0.0f;
        for (size_t i = 0; i < got_y.size(); ++i) err_y = std::max(err_y, std::fabs(got_y[i] - ref_y[i]));
        for (int b = 0; b < B; ++b) {
            std::vector<float> gs(static_cast<size_t>(V) * s_elems), gc(static_cast<size_t>(V) * c_elems);
            ROQ_HIP_CHECK(hipMemcpy(gs.data(), dSs_b[b], gs.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(gc.data(), dCs_b[b], gc.size() * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < gs.size(); ++i) err_s = std::max(err_s, std::fabs(gs[i] - ref_S_snap[b][i]));
            for (size_t i = 0; i < gc.size(); ++i) err_c = std::max(err_c, std::fabs(gc[i] - ref_C_snap[b][i]));
        }
        check(err_y < 1e-5f && err_s < 1e-5f && err_c < 1e-5f,
              "Batched Speculative GDP (B=3, V=4) + per-step S/conv snapshots exact vs B=1",
              std::max({err_y, err_s, err_c}));

        for (int b = 0; b < B; ++b) {
            (void)hipFree(dS_b[b]); (void)hipFree(dC_b[b]); (void)hipFree(dSs_b[b]); (void)hipFree(dCs_b[b]);
        }
        (void)hipFree(ddS); (void)hipFree(ddC); (void)hipFree(ddSs); (void)hipFree(ddCs);
        (void)hipFree(d_qkvg); (void)hipFree(d_cq); (void)hipFree(d_ck); (void)hipFree(d_cv);
        (void)hipFree(d_al); (void)hipFree(d_dt); (void)hipFree(d_on); (void)hipFree(d_y_bat);
    }

    // =========================================================================
    // 10. Q-Pinned BF16 WMMA DSA Indexer + 2-Pass Radix Top-K (ix_heads=4 & 8 + all-zero tie fallback)
    // =========================================================================
    {
        constexpr int T_ix = 64, pos0 = 4096, topk = 2048, stride = 4352;
        std::mt19937 rng_ix(2026);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<uint16_t> h_k(static_cast<size_t>(stride) * 128);
        for (auto& x : h_k) {
            float v = nd(rng_ix);
            uint32_t u; std::memcpy(&u, &v, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            x = static_cast<uint16_t>(u >> 16);
        }
        uint16_t* d_k = nullptr;
        float *d_q = nullptr, *d_w = nullptr, *d_sc_wmma = nullptr, *d_sc_ref = nullptr;
        uint32_t* d_tk = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_k, h_k.size() * sizeof(uint16_t)));
        ROQ_HIP_CHECK(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&d_q, static_cast<size_t>(T_ix) * 8 * 128 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_w, static_cast<size_t>(T_ix) * 8 * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_sc_wmma, static_cast<size_t>(T_ix) * stride * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_sc_ref,  static_cast<size_t>(T_ix) * stride * sizeof(float)));
        ROQ_HIP_CHECK(hipMalloc(&d_tk, static_cast<size_t>(T_ix) * topk * sizeof(uint32_t)));

        for (int ix_h : {4, 8}) {
            std::vector<float> h_q(static_cast<size_t>(T_ix) * ix_h * 128);
            std::vector<float> h_w(static_cast<size_t>(T_ix) * ix_h);
            for (auto& x : h_q) x = nd(rng_ix);
            for (auto& x : h_w) x = std::fabs(nd(rng_ix)) + 0.1f;
            ROQ_HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemset(d_sc_wmma, 0, static_cast<size_t>(T_ix) * stride * sizeof(float)));
            ROQ_HIP_CHECK(hipMemset(d_sc_ref,  0, static_cast<size_t>(T_ix) * stride * sizeof(float)));

            // WMMA path (T=64 >= 8)
            launch_m5_dsa_indexer_topk(d_q, d_w, d_k, d_sc_wmma, d_tk,
                                       T_ix, pos0, ix_h, topk, stride, stream);
            // Scalar reference path (T=1 per row for rows 0..3)
            for (int r = 0; r < 4; ++r) {
                launch_m5_dsa_indexer_topk(d_q + static_cast<size_t>(r) * ix_h * 128,
                                           d_w + static_cast<size_t>(r) * ix_h,
                                           d_k, d_sc_ref + static_cast<size_t>(r) * stride,
                                           d_tk + static_cast<size_t>(T_ix - 1) * topk,
                                           1, pos0 + r, ix_h, topk, stride, stream);
            }
            ROQ_HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<float> g_w(stride), g_r(stride);
            std::vector<uint32_t> g_tk(topk);
            float max_err = 0.0f;
            bool all_tk_ok = true;
            for (int r = 0; r < 4; ++r) {
                int c_end = pos0 + r + 1;
                ROQ_HIP_CHECK(hipMemcpy(g_w.data(), d_sc_wmma + static_cast<size_t>(r) * stride, c_end * 4, hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(g_r.data(), d_sc_ref  + static_cast<size_t>(r) * stride, c_end * 4, hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(g_tk.data(), d_tk + static_cast<size_t>(r) * topk, topk * 4, hipMemcpyDeviceToHost));
                for (int j = 0; j < c_end; ++j) max_err = std::max(max_err, std::fabs(g_w[j] - g_r[j]));
                std::vector<uint8_t> seen(c_end, 0);
                float min_sel = 1e30f, max_unsel = -1e30f;
                for (uint32_t idx : g_tk) {
                    if (idx >= static_cast<uint32_t>(c_end) || seen[idx]) { all_tk_ok = false; break; }
                    seen[idx] = 1;
                    min_sel = std::min(min_sel, g_w[idx]);
                }
                for (int j = 0; j < c_end; ++j) if (!seen[j]) max_unsel = std::max(max_unsel, g_w[j]);
                if (!(min_sel + 1e-6f >= max_unsel)) all_tk_ok = false;
            }
            check(max_err < 1e-5f && all_tk_ok,
                  (ix_h == 4) ? "Q-Pinned WMMA DSA Indexer + 2-Pass Radix Top-K (ix_heads=4, T=64)"
                              : "Q-Pinned WMMA DSA Indexer + 2-Pass Radix Top-K (ix_heads=8, T=64)",
                  max_err);
        }

        // Degenerate all-zero tie fallback test (forces Pass 3 fallback when hist[p1] > CAND_CAP!)
        ROQ_HIP_CHECK(hipMemset(d_w, 0, static_cast<size_t>(T_ix) * 4 * sizeof(float)));
        launch_m5_dsa_indexer_topk(d_q, d_w, d_k, d_sc_wmma, d_tk,
                                   T_ix, pos0, 4, topk, stride, stream);
        ROQ_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint32_t> z_tk(topk);
        ROQ_HIP_CHECK(hipMemcpy(z_tk.data(), d_tk, topk * 4, hipMemcpyDeviceToHost));
        std::vector<uint8_t> z_seen(pos0 + 1, 0);
        bool z_ok = true;
        for (uint32_t idx : z_tk) {
            if (idx >= static_cast<uint32_t>(pos0 + 1) || z_seen[idx]) { z_ok = false; break; }
            z_seen[idx] = 1;
        }
        check(z_ok, "2-Pass Radix Top-K degenerate all-zero tie fallback (2048 unique valid indices)", 0.0f);

        (void)hipFree(d_k); (void)hipFree(d_q); (void)hipFree(d_w);
        (void)hipFree(d_sc_wmma); (void)hipFree(d_sc_ref); (void)hipFree(d_tk);
    }

    ROQ_HIP_CHECK(hipStreamDestroy(stream));
    printf("\nAll Mistral-5 gfx1201 HIP kernel tests PASSED!\n");
    return 0;
}
