// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hy_v4_flash_config.h"
#include "roq/hy_v4_flash_kernels.h"
#include "roq/hip_utils.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace roq;

static void check_ok(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    printf("[PASS] %s\n", msg);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double silu_d(double x)    { return x / (1.0 + std::exp(-x)); }

int main() {
    ROQ_HIP_CHECK(hipSetDevice(0));
    std::mt19937 rng(20260401);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

    // ------------------------------------------------------------------------
    // 1. HyV4FlashConfig & NumPy PCG64 hash multiplier determinism
    // ------------------------------------------------------------------------
    {
        auto cfg = HyV4FlashConfig::defaults_hy41_flash();
        check_ok(cfg.num_dsa_layers() == 12 && cfg.num_swa_layers() == 30,
                 "HyV4FlashConfig defaults: 12 DSA + 30 SWA = 42 layers");
        check_ok(cfg.engram_slot(1) == 0 && cfg.engram_slot(11) == 1 &&
                 cfg.engram_slot(21) == 2 && cfg.engram_slot(31) == 3 &&
                 cfg.engram_slot(0) == -1 && cfg.engram_slot(2) == -1,
                 "HyV4FlashConfig engram_slot maps 1-based [2,12,22,32] -> 0-based {1,11,21,31}");

        auto m2  = hy4_draw_hash_multipliers(0, 2,  92620, 3);
        auto m12 = hy4_draw_hash_multipliers(0, 12, 92620, 3);
        auto m22 = hy4_draw_hash_multipliers(0, 22, 92620, 3);
        auto m32 = hy4_draw_hash_multipliers(0, 32, 92620, 3);
        const std::vector<int64_t> exp2  = {81853575799317LL, 39690085502883LL, 24229915018165LL};
        const std::vector<int64_t> exp12 = {19457948045719LL, 44729556510419LL, 84779352922315LL};
        const std::vector<int64_t> exp22 = {72974230057307LL, 21530602121221LL, 55998057243097LL};
        const std::vector<int64_t> exp32 = {29128509562787LL, 16745155128523LL, 22474588302733LL};
        printf("  [INFO] PCG64 mults (L2, cv=92620): %lld, %lld, %lld\n",
               static_cast<long long>(m2[0]), static_cast<long long>(m2[1]), static_cast<long long>(m2[2]));
        check_ok(m2 == exp2 && m12 == exp12 && m22 == exp22 && m32 == exp32,
                 "hy4_draw_hash_multipliers matches real NumPy PCG64 12/12 multipliers BIT-FOR-BIT across L2,L12,L22,L32!");
    }

    // ------------------------------------------------------------------------
    // 2. Identity Hyper-Connections (iHC Pre + Post + HyperHead) vs FP64 CPU
    // ------------------------------------------------------------------------
    {
        constexpr int T = 4, H = 256, hc = 4, flat_d = hc * H;
        constexpr float hc_mag = 2.0f, rms_eps = 1e-5f, hc_eps = 1e-6f;
        std::vector<float> h_x(T * flat_d), h_fn(8 * flat_d), h_base(8), h_sc = {0.02f, 0.03f};
        std::vector<float> h_in_nw(H), h_post_nw(H), h_sub_out(T * H);
        std::vector<float> h_hfn(4 * flat_d), h_hbase(4), h_hsc = {0.015f}, h_fin_nw(H);
        for (auto& v : h_x) v = dist(rng);
        for (auto& v : h_fn) v = dist(rng) * 0.1f;
        for (auto& v : h_base) v = dist(rng);
        for (auto& v : h_in_nw) v = 0.8f + dist(rng) * 0.2f;
        for (auto& v : h_post_nw) v = 0.9f + dist(rng) * 0.2f;
        for (auto& v : h_sub_out) v = dist(rng);
        for (auto& v : h_hfn) v = dist(rng) * 0.1f;
        for (auto& v : h_hbase) v = dist(rng);
        for (auto& v : h_fin_nw) v = 1.0f + dist(rng) * 0.1f;

        // CPU FP64 reference
        std::vector<float> ref_post(T * hc), ref_sub_in(T * H), ref_x = h_x, ref_head(T * H);
        for (int t = 0; t < T; ++t) {
            double sq = 0.0;
            for (int i = 0; i < flat_d; ++i) sq += double(h_x[t * flat_d + i]) * h_x[t * flat_d + i];
            double irms = 1.0 / std::sqrt(sq / flat_d + rms_eps);
            double pre[4], post[4];
            for (int k = 0; k < 4; ++k) {
                double m0 = 0.0, m1 = 0.0;
                for (int i = 0; i < flat_d; ++i) {
                    m0 += double(h_x[t * flat_d + i]) * h_fn[k * flat_d + i];
                    m1 += double(h_x[t * flat_d + i]) * h_fn[(4 + k) * flat_d + i];
                }
                pre[k]  = sigmoid_d(m0 * irms * h_sc[0] + h_base[k]) + hc_eps;
                post[k] = hc_mag * sigmoid_d(m1 * irms * h_sc[1] + h_base[4 + k]) + hc_eps;
                ref_post[t * 4 + k] = static_cast<float>(post[k]);
            }
            std::vector<double> col(H, 0.0);
            double ssq = 0.0;
            for (int d = 0; d < H; ++d) {
                for (int k = 0; k < 4; ++k) col[d] += pre[k] * h_x[t * flat_d + k * H + d];
                ssq += col[d] * col[d];
            }
            double sr = 1.0 / std::sqrt(ssq / H + rms_eps);
            for (int d = 0; d < H; ++d) ref_sub_in[t * H + d] = static_cast<float>(col[d] * sr * h_in_nw[d]);

            double psq = 0.0;
            for (int d = 0; d < H; ++d) psq += double(h_sub_out[t * H + d]) * h_sub_out[t * H + d];
            double pr = 1.0 / std::sqrt(psq / H + rms_eps);
            for (int d = 0; d < H; ++d) {
                double nv = h_sub_out[t * H + d] * pr * h_post_nw[d];
                for (int k = 0; k < 4; ++k) ref_x[t * flat_d + k * H + d] += static_cast<float>(post[k] * nv);
            }

            // HyperHead + final norm
            double hsq = 0.0;
            for (int i = 0; i < flat_d; ++i) hsq += double(ref_x[t * flat_d + i]) * ref_x[t * flat_d + i];
            double hirms = 1.0 / std::sqrt(hsq / flat_d + rms_eps);
            double hpre[4];
            for (int k = 0; k < 4; ++k) {
                double m = 0.0;
                for (int i = 0; i < flat_d; ++i) m += double(ref_x[t * flat_d + i]) * h_hfn[k * flat_d + i];
                hpre[k] = sigmoid_d(m * hirms * h_hsc[0] + h_hbase[k]) + hc_eps;
            }
            double fsq = 0.0;
            std::vector<double> fc(H, 0.0);
            for (int d = 0; d < H; ++d) {
                for (int k = 0; k < 4; ++k) fc[d] += hpre[k] * ref_x[t * flat_d + k * H + d];
                fsq += fc[d] * fc[d];
            }
            double fr = 1.0 / std::sqrt(fsq / H + rms_eps);
            for (int d = 0; d < H; ++d) ref_head[t * H + d] = static_cast<float>(fc[d] * fr * h_fin_nw[d]);
        }

        float *dx, *dfn, *dbase, *dsc, *dinw, *dpnw, *dpost, *dsubin, *dsubout, *dhfn, *dhbase, *dhsc, *dfnw, *dhead;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dx, h_x); up(dfn, h_fn); up(dbase, h_base); up(dsc, h_sc);
        up(dinw, h_in_nw); up(dpnw, h_post_nw); up(dsubout, h_sub_out);
        up(dhfn, h_hfn); up(dhbase, h_hbase); up(dhsc, h_hsc); up(dfnw, h_fin_nw);
        ROQ_HIP_CHECK(hipMalloc(&dpost, T * hc * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsubin, T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&dhead, T * H * 4));

        launch_hy4_ihc_pre(dx, dfn, dbase, dsc, dinw, dpost, dsubin, T, H, hc, hc_mag, rms_eps, hc_eps, 0);
        launch_hy4_ihc_post_add(dx, dsubout, dpost, dpnw, T, H, hc, rms_eps, 0);
        launch_hy4_hc_head_norm(dx, dhfn, dhbase, dhsc, dfnw, dhead, T, H, hc, rms_eps, hc_eps, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> g_subin(T * H), g_x(T * flat_d), g_head(T * H);
        ROQ_HIP_CHECK(hipMemcpy(g_subin.data(), dsubin, g_subin.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_x.data(),     dx,     g_x.size() * 4,     hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_head.data(),  dhead,  g_head.size() * 4,  hipMemcpyDeviceToHost));

        float err_in = 0, err_x = 0, err_h = 0;
        for (size_t i = 0; i < g_subin.size(); ++i) err_in = std::max(err_in, std::fabs(g_subin[i] - ref_sub_in[i]));
        for (size_t i = 0; i < g_x.size(); ++i)     err_x  = std::max(err_x,  std::fabs(g_x[i] - ref_x[i]));
        for (size_t i = 0; i < g_head.size(); ++i)  err_h  = std::max(err_h,  std::fabs(g_head[i] - ref_head[i]));
        printf("  [INFO] iHC max_err: pre=%.2e post=%.2e head=%.2e\n", err_in, err_x, err_h);
        check_ok(err_in < 1e-5f && err_x < 1e-5f && err_h < 1e-5f, "iHC Pre + Post + HyperHead exact vs FP64 CPU");

        hipFree(dx); hipFree(dfn); hipFree(dbase); hipFree(dsc); hipFree(dinw); hipFree(dpnw);
        hipFree(dpost); hipFree(dsubin); hipFree(dsubout); hipFree(dhfn); hipFree(dhbase); hipFree(dhsc); hipFree(dfnw); hipFree(dhead);
    }

    // ------------------------------------------------------------------------
    // 3. Engram Per-Head Norm + Gated Residual Add + ple_mask vs FP64 CPU
    // ------------------------------------------------------------------------
    {
        constexpr int T = 3, H = 256, hc = 4, nh = 16, hd = 96;
        constexpr float eps = 1e-5f;
        std::vector<float> h_x(T * hc * H), h_keys(T * hc * H), h_val(T * H);
        std::vector<float> h_nk(hc * H), h_nq(hc * H), h_pg(H), h_sc(hc * H);
        std::vector<float> h_raw(T * nh * hd), h_hn(nh * hd);
        std::vector<uint8_t> h_mask = {1, 0, 1};
        for (auto& v : h_x) v = dist(rng);
        for (auto& v : h_keys) v = dist(rng);
        for (auto& v : h_val) v = dist(rng);
        for (auto& v : h_nk) v = 0.8f + dist(rng) * 0.2f;
        for (auto& v : h_nq) v = 0.9f + dist(rng) * 0.2f;
        for (auto& v : h_pg) v = 1.0f + dist(rng) * 0.1f;
        for (auto& v : h_sc) v = dist(rng) * 0.05f;
        for (auto& v : h_raw) v = dist(rng);
        for (auto& v : h_hn) v = 0.9f + dist(rng) * 0.2f;

        std::vector<float> ref_x = h_x, ref_norm(T * nh * hd);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < nh; ++h) {
                double sq = 0;
                for (int d = 0; d < hd; ++d) sq += double(h_raw[(t * nh + h) * hd + d]) * h_raw[(t * nh + h) * hd + d];
                double r = 1.0 / std::sqrt(sq / hd + eps);
                for (int d = 0; d < hd; ++d)
                    ref_norm[(t * nh + h) * hd + d] = static_cast<float>(h_raw[(t * nh + h) * hd + d] * r * h_hn[h * hd + d]);
            }
            if (!h_mask[t]) continue;
            double vsq = 0;
            for (int d = 0; d < H; ++d) vsq += double(h_val[t * H + d]) * h_val[t * H + d];
            double vr = 1.0 / std::sqrt(vsq / H + eps);
            double gates[4];
            for (int c = 0; c < hc; ++c) {
                double ksq = 0, qsq = 0;
                for (int d = 0; d < H; ++d) {
                    ksq += double(h_keys[(t * hc + c) * H + d]) * h_keys[(t * hc + c) * H + d];
                    qsq += double(h_x[(t * hc + c) * H + d]) * h_x[(t * hc + c) * H + d];
                }
                double kr = 1.0 / std::sqrt(ksq / H + eps);
                double qr = 1.0 / std::sqrt(qsq / H + eps);
                double dot = 0;
                for (int d = 0; d < H; ++d)
                    dot += (h_keys[(t * hc + c) * H + d] * kr * h_nk[c * H + d]) *
                           (h_x[(t * hc + c) * H + d] * qr * h_nq[c * H + d]);
                double g = dot / std::sqrt(double(H));
                double sg = (g > 0) ? 1.0 : ((g < 0) ? -1.0 : 0.0);
                gates[c] = sigmoid_d(sg * std::sqrt(std::max(std::fabs(g), 1e-6)));
            }
            for (int d = 0; d < H; ++d) {
                double ms = h_pg[d] * h_val[t * H + d] * vr;
                for (int c = 0; c < hc; ++c) ref_x[(t * hc + c) * H + d] += static_cast<float>((gates[c] + h_sc[c * H + d]) * ms);
            }
        }

        float *dx, *dk, *dv, *dnk, *dnq, *dpg, *dsc, *draw, *dhn, *dnorm;
        uint8_t* dmask;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dx, h_x); up(dk, h_keys); up(dv, h_val); up(dnk, h_nk); up(dnq, h_nq);
        up(dpg, h_pg); up(dsc, h_sc); up(draw, h_raw); up(dhn, h_hn);
        ROQ_HIP_CHECK(hipMalloc(&dnorm, T * nh * hd * 4));
        ROQ_HIP_CHECK(hipMalloc(&dmask, T));
        ROQ_HIP_CHECK(hipMemcpy(dmask, h_mask.data(), T, hipMemcpyHostToDevice));

        launch_hy4_engram_head_norm(draw, dhn, dnorm, T, nh, hd, eps, 0);
        launch_hy4_engram_gate_add(dx, dk, dv, dnk, dnq, dpg, dsc, dmask, T, H, hc, eps, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> g_norm(T * nh * hd), g_x(T * hc * H);
        ROQ_HIP_CHECK(hipMemcpy(g_norm.data(), dnorm, g_norm.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_x.data(),    dx,    g_x.size() * 4,    hipMemcpyDeviceToHost));

        float err_n = 0, err_x = 0;
        for (size_t i = 0; i < g_norm.size(); ++i) err_n = std::max(err_n, std::fabs(g_norm[i] - ref_norm[i]));
        for (size_t i = 0; i < g_x.size(); ++i)    err_x = std::max(err_x, std::fabs(g_x[i] - ref_x[i]));
        printf("  [INFO] Engram max_err: head_norm=%.2e gate_add=%.2e\n", err_n, err_x);
        check_ok(err_n < 1e-5f && err_x < 1e-5f, "Engram head-norm + gated residual + ple_mask exact vs FP64 CPU");
        hipFree(dx); hipFree(dk); hipFree(dv); hipFree(dnk); hipFree(dnq);
        hipFree(dpg); hipFree(dsc); hipFree(draw); hipFree(dhn); hipFree(dnorm); hipFree(dmask);
    }

    // ------------------------------------------------------------------------
    // 4. Absorbed Gated MLA Attention (SWA-512 & DSA-2048 + Learnable Sinks)
    //    Verified against UNABSORBED FP64 CPU Reference!
    // ------------------------------------------------------------------------
    {
        constexpr int T = 6, H_loc = 4, D_nope = 192, D_rope = 64, D_v = 256, R = 512;
        constexpr int seq_len = 24;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D_nope + D_rope));

        std::vector<float> h_ckv(seq_len * R), h_krot(seq_len * D_rope);
        std::vector<float> h_qn(T * H_loc * D_nope), h_qr(T * H_loc * D_rope);
        std::vector<float> h_gate(T * H_loc * D_v), h_sinks(H_loc);
        std::vector<uint16_t> h_wuk_t(H_loc * R * D_nope), h_wuv(H_loc * D_v * R);

        for (auto& v : h_ckv) v = dist(rng) * 0.5f;
        for (auto& v : h_krot) v = dist(rng) * 0.5f;
        for (auto& v : h_qn) v = dist(rng) * 0.5f;
        for (auto& v : h_qr) v = dist(rng) * 0.5f;
        for (auto& v : h_gate) v = dist(rng);
        for (auto& v : h_sinks) v = dist(rng) * 0.5f;
        for (auto& v : h_wuk_t) v = f32_to_bf16(dist(rng) * 0.08f);
        for (auto& v : h_wuv)   v = f32_to_bf16(dist(rng) * 0.08f);

        // Unabsorbed FP64 CPU Reference (for last T=6 positions: start_pos = seq_len - T = 18, SWA window = 10!)
        const int start_pos = seq_len - T;
        const int swa_win = 10;
        std::vector<float> ref_out(T * H_loc * D_v, 0.0f);
        for (int t = 0; t < T; ++t) {
            int q_pos = start_pos + t;
            int k_lo = std::max(0, q_pos - swa_win + 1);
            for (int h = 0; h < H_loc; ++h) {
                std::vector<double> scores;
                for (int k = k_lo; k <= q_pos; ++k) {
                    // Expand k_nope[d] = sum_r W_UK[h, d, r] * c_kv[k, r]
                    double dot = 0.0;
                    for (int d = 0; d < D_nope; ++d) {
                        double kn = 0.0;
                        for (int r = 0; r < R; ++r) {
                            double w = bf16_to_f32(h_wuk_t[(h * R + r) * D_nope + d]);
                            kn += w * bf16_to_f32(f32_to_bf16(h_ckv[k * R + r]));
                        }
                        dot += double(h_qn[(t * H_loc + h) * D_nope + d]) * kn;
                    }
                    for (int d = 0; d < D_rope; ++d) {
                        dot += double(h_qr[(t * H_loc + h) * D_rope + d]) * bf16_to_f32(f32_to_bf16(h_krot[k * D_rope + d]));
                    }
                    scores.push_back(dot * scale);
                }
                double m = h_sinks[h];
                for (double s : scores) m = std::max(m, s);
                double lsum = std::exp(double(h_sinks[h]) - m);
                std::vector<double> probs(scores.size());
                for (size_t i = 0; i < scores.size(); ++i) {
                    probs[i] = std::exp(scores[i] - m);
                    lsum += probs[i];
                }
                for (int v = 0; v < D_v; ++v) {
                    double acc = 0.0;
                    for (size_t i = 0; i < scores.size(); ++i) {
                        int k = k_lo + static_cast<int>(i);
                        double vv = 0.0;
                        for (int r = 0; r < R; ++r) {
                            double w = bf16_to_f32(h_wuv[(h * D_v + v) * R + r]);
                            vv += w * bf16_to_f32(f32_to_bf16(h_ckv[k * R + r]));
                        }
                        acc += (probs[i] / lsum) * vv;
                    }
                    double g = sigmoid_d(h_gate[(t * H_loc + h) * D_v + v]);
                    ref_out[(t * H_loc + h) * D_v + v] = static_cast<float>(acc * g);
                }
            }
        }

        // GPU Absorbed MLA test (BF16 cache, Split-K=1 for T=6 AND Split-K=8 for T=1!)
        Hy4LatentKVCache kv{};
        kv.is_ring = true; kv.use_fp8 = false; kv.capacity = 64; kv.kv_lora_rank = R; kv.rope_dim = D_rope;
        ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_bf16,  64 * R * 2));
        ROQ_HIP_CHECK(hipMalloc(&kv.d_krot_bf16, 64 * D_rope * 2));

        float *d_ckv, *d_krot, *d_qn, *d_qr, *d_qa, *d_olat, *d_gate, *d_out, *d_sinks, *d_split;
        uint16_t *d_wuk, *d_wuv;
        ROQ_HIP_CHECK(hipMalloc(&d_ckv,   h_ckv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_krot,  h_krot.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qn,    h_qn.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qr,    h_qr.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qa,    T * H_loc * R * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_olat,  T * H_loc * R * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_gate,  h_gate.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out,   T * H_loc * D_v * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_sinks, H_loc * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_split, H_loc * 8 * 514 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_wuk,   h_wuk_t.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_wuv,   h_wuv.size() * 2));

        ROQ_HIP_CHECK(hipMemcpy(d_ckv,   h_ckv.data(),   h_ckv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_krot,  h_krot.data(),  h_krot.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_qn,    h_qn.data(),    h_qn.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_qr,    h_qr.data(),    h_qr.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_gate,  h_gate.data(),  h_gate.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_sinks, h_sinks.data(), H_loc * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_wuk,   h_wuk_t.data(), h_wuk_t.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_wuv,   h_wuv.data(),   h_wuv.size() * 2, hipMemcpyHostToDevice));

        launch_hy4_kv_latent_write(d_ckv, d_krot, kv, seq_len, 0, nullptr, 0);
        launch_hy4_mla_absorb_q(d_qn, d_wuk, Codec::BF16, d_qa, T, H_loc, D_nope, R, 0);
        launch_hy4_mla_absorbed_attn(d_qa, d_qr, d_sinks, kv, nullptr, 0, d_olat, nullptr,
                                     T, start_pos, nullptr, H_loc, R, D_rope, swa_win, scale, 0);
        launch_hy4_mla_expand_o_gated(d_olat, d_wuv, Codec::BF16, d_gate, d_out, T, H_loc, D_v, R, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> g_out(T * H_loc * D_v);
        ROQ_HIP_CHECK(hipMemcpy(g_out.data(), d_out, g_out.size() * 4, hipMemcpyDeviceToHost));
        float err_mla = 0.0f;
        for (size_t i = 0; i < g_out.size(); ++i) err_mla = std::max(err_mla, std::fabs(g_out[i] - ref_out[i]));

        // Also test Split-K=8 Static HIP Graph path on the last token (t = T-1, pos = 23)!
        int32_t h_p = seq_len - 1;
        int32_t* d_p = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_p, sizeof(int32_t)));
        ROQ_HIP_CHECK(hipMemcpy(d_p, &h_p, sizeof(int32_t), hipMemcpyHostToDevice));

        hipStream_t gstream;
        ROQ_HIP_CHECK(hipStreamCreate(&gstream));
        hipGraph_t graph; hipGraphExec_t gexec;
        ROQ_HIP_CHECK(hipStreamBeginCapture(gstream, hipStreamCaptureModeThreadLocal));
        launch_hy4_mla_absorbed_attn(d_qa + (T - 1) * H_loc * R, d_qr + (T - 1) * H_loc * D_rope,
                                     d_sinks, kv, nullptr, 0, d_olat, d_split,
                                     1, 0, d_p, H_loc, R, D_rope, swa_win, scale, gstream);
        launch_hy4_mla_expand_o_gated(d_olat, d_wuv, Codec::BF16, d_gate + (T - 1) * H_loc * D_v,
                                      d_out, 1, H_loc, D_v, R, gstream);
        ROQ_HIP_CHECK(hipStreamEndCapture(gstream, &graph));
        ROQ_HIP_CHECK(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        ROQ_HIP_CHECK(hipGraphLaunch(gexec, gstream));
        ROQ_HIP_CHECK(hipStreamSynchronize(gstream));

        std::vector<float> g_sp(H_loc * D_v);
        ROQ_HIP_CHECK(hipMemcpy(g_sp.data(), d_out, g_sp.size() * 4, hipMemcpyDeviceToHost));
        float err_sp = 0.0f;
        for (int i = 0; i < H_loc * D_v; ++i) {
            err_sp = std::max(err_sp, std::fabs(g_sp[i] - ref_out[(T - 1) * H_loc * D_v + i]));
        }
        printf("  [INFO] Absorbed Gated MLA max_err vs Unabsorbed FP64: prefill=%.2e splitk8_graph=%.2e\n",
               err_mla, err_sp);
        check_ok(err_mla < 1e-3f && err_sp < 1e-4f,
                 "Absorbed Gated MLA + Sinks + Split-K=8 HIP Graph matches Unabsorbed FP64 CPU");

        hipGraphExecDestroy(gexec); hipGraphDestroy(graph); hipStreamDestroy(gstream);
        hipFree(d_p); hipFree(kv.d_ckv_bf16); hipFree(kv.d_krot_bf16);
        hipFree(d_ckv); hipFree(d_krot); hipFree(d_qn); hipFree(d_qr); hipFree(d_qa);
        hipFree(d_olat); hipFree(d_gate); hipFree(d_out); hipFree(d_sinks); hipFree(d_split);
        hipFree(d_wuk); hipFree(d_wuv);
    }

    // ------------------------------------------------------------------------
    // 5. Compressed Lightning Indexer (kpool=4) Pooler + Selector vs FP64 CPU
    // ------------------------------------------------------------------------
    {
        constexpr int N_tok = 20, D = 128, n_h = 16, topk = 12; // 5 complete groups (0..4), top-2 prior groups + own_group
        constexpr float theta = 10000000.0f, eps = 1e-5f;
        std::vector<float> h_tk(N_tok * D), h_wv(D * D), h_wg(D * D), h_pb(4 * D), h_kn(D);
        std::vector<float> h_q(n_h * D), h_hw(n_h);
        for (auto& v : h_tk) v = dist(rng);
        for (auto& v : h_wv) v = dist(rng) * 0.1f;
        for (auto& v : h_wg) v = dist(rng) * 0.1f;
        for (auto& v : h_pb) v = dist(rng) * 0.1f;
        for (auto& v : h_kn) v = 1.0f + dist(rng) * 0.1f;
        for (auto& v : h_q)  v = dist(rng);
        for (auto& v : h_hw) v = 0.5f + dist(rng) * 0.4f;

        // CPU FP64 pooler for groups 0..3 (query at pos = 17 => own_group = 4, strictly earlier groups = 0..3!)
        std::vector<double> ref_scores(4, 0.0);
        double w_scale = 1.0 / std::sqrt(double(n_h * D));
        for (int g = 0; g < 4; ++g) {
            double pooled[128];
            for (int d = 0; d < D; ++d) {
                double vv[4] = {0}, gg[4] = {0};
                for (int s = 0; s < 4; ++s) {
                    gg[s] = h_pb[s * D + d];
                    for (int k = 0; k < D; ++k) {
                        double x = h_tk[(g * 4 + s) * D + k];
                        vv[s] += double(h_wv[d * D + k]) * x;
                        gg[s] += double(h_wg[d * D + k]) * x;
                    }
                }
                double gm = std::max(std::max(gg[0], gg[1]), std::max(gg[2], gg[3]));
                double es = 0, acc = 0;
                for (int s = 0; s < 4; ++s) { double e = std::exp(gg[s] - gm); es += e; acc += vv[s] * e; }
                pooled[d] = acc / es;
            }
            double sq = 0;
            for (int d = 0; d < D; ++d) sq += pooled[d] * pooled[d];
            double r = 1.0 / std::sqrt(sq / D + eps);
            double kg[128];
            for (int d = 0; d < D; ++d) kg[d] = pooled[d] * r * h_kn[d];
            // Apply MRoPE at group's first token position = 4*g on [64..127]
            for (int j = 0; j < 32; ++j) {
                double inv_f = std::pow(double(theta), -double(2 * j) / 64.0);
                double ang = double(4 * g) * inv_f;
                double c = std::cos(ang), s = std::sin(ang);
                double a = kg[64 + 2 * j], b = kg[64 + 2 * j + 1];
                kg[64 + 2 * j]     = a * c - b * s;
                kg[64 + 2 * j + 1] = b * c + a * s;
            }
            double sc = 0;
            for (int h = 0; h < n_h; ++h) {
                double dot = 0;
                for (int d = 0; d < D; ++d) dot += double(h_q[h * D + d]) * bf16_to_f32(f32_to_bf16(static_cast<float>(kg[d])));
                sc += (double(h_hw[h]) * w_scale) * std::max(0.0, dot);
            }
            ref_scores[g] = sc;
        }

        // GPU: push 10 tokens then 8 tokens (split across chunk boundary mid-group!) -> total 18 tokens (pos 0..17)
        Hy4IndexerKCache ixc{};
        ixc.capacity_groups = 16; ixc.head_dim = D; ixc.group_size = 4;
        ROQ_HIP_CHECK(hipMalloc(&ixc.d_k_groups,  16 * D * 2));
        ROQ_HIP_CHECK(hipMalloc(&ixc.d_tail_keys, 4 * D * 4));
        ROQ_HIP_CHECK(hipMalloc(&ixc.d_tail_pos3, 3 * 4));
        ROQ_HIP_CHECK(hipMemset(ixc.d_tail_keys, 0, 4 * D * 4));
        ROQ_HIP_CHECK(hipMemset(ixc.d_tail_pos3, 0, 3 * 4));

        float *dtk, *dwv, *dwg, *dpb, *dkn, *dq, *dhw, *dsc;
        int32_t* dtopk;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dtk, h_tk); up(dwv, h_wv); up(dwg, h_wg); up(dpb, h_pb); up(dkn, h_kn); up(dq, h_q); up(dhw, h_hw);
        ROQ_HIP_CHECK(hipMalloc(&dsc, 16 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dtopk, topk * 4));

        // Chunk 1: tokens 0..9 (2 complete groups + 2 tail); Chunk 2: tokens 10..17 (2 more complete groups + 2 tail)
        launch_hy4_indexer_pool_and_store(dtk, dwv, dwg, dpb, dkn, ixc, 10, 0, nullptr, nullptr, theta, eps, 0);
        launch_hy4_indexer_pool_and_store(dtk + 10 * D, dwv, dwg, dpb, dkn, ixc, 8, 10, nullptr, nullptr, theta, eps, 0);
        launch_hy4_indexer_score_and_select(dq, dhw, ixc, dsc, dtopk, 1, 17, nullptr, n_h, D, topk, 16, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> g_sc(4);
        std::vector<int32_t> g_tk(topk);
        ROQ_HIP_CHECK(hipMemcpy(g_sc.data(), dsc, 4 * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_tk.data(), dtopk, topk * 4, hipMemcpyDeviceToHost));

        float err_ix = 0;
        for (int g = 0; g < 4; ++g) err_ix = std::max(err_ix, std::fabs(g_sc[g] - static_cast<float>(ref_scores[g])));
        // Own group (group 4 -> tokens 16, 17, -1, -1) must occupy last 4 slots!
        bool own_ok = (g_tk[8] == 16 && g_tk[9] == 17 && g_tk[10] == -1 && g_tk[11] == -1);
        printf("  [INFO] Compressed Indexer max_err=%.2e own_group=[%d,%d,%d,%d]\n",
               err_ix, g_tk[8], g_tk[9], g_tk[10], g_tk[11]);
        check_ok(err_ix < 1e-4f && own_ok, "Compressed Indexer (kpool=4) chunk-spanning pooler & selector exact vs FP64");

        // Also test batched prefill WMMA indexer path (T=16 >= 4, 256 groups -> 1024 tokens) vs scalar T=1!
        {
            constexpr int T_w = 16, n_grp = 128, stride_w = 128, topk_w = 64;
            Hy4IndexerKCache ixc2{};
            ixc2.capacity_groups = n_grp; ixc2.head_dim = D; ixc2.group_size = 4;
            std::vector<uint16_t> h_kg(n_grp * D);
            for (auto& x : h_kg) x = f32_to_bf16(dist(rng) * 0.25f);
            std::vector<float> h_qw(T_w * n_h * D), h_hww(T_w * n_h);
            for (auto& x : h_qw)  x = dist(rng) * 0.25f;
            for (auto& x : h_hww) x = std::fabs(dist(rng)) + 0.1f;

            ROQ_HIP_CHECK(hipMalloc(&ixc2.d_k_groups, h_kg.size() * 2));
            ROQ_HIP_CHECK(hipMemcpy(ixc2.d_k_groups, h_kg.data(), h_kg.size() * 2, hipMemcpyHostToDevice));
            float *dqw = nullptr, *dhww = nullptr, *dsc_w = nullptr, *dsc_r = nullptr;
            int32_t *dtkw = nullptr;
            up(dqw, h_qw); up(dhww, h_hww);
            ROQ_HIP_CHECK(hipMalloc(&dsc_w, T_w * stride_w * 4));
            ROQ_HIP_CHECK(hipMalloc(&dsc_r, T_w * stride_w * 4));
            ROQ_HIP_CHECK(hipMalloc(&dtkw,  T_w * topk_w * 4));
            ROQ_HIP_CHECK(hipMemset(dsc_w, 0, T_w * stride_w * 4));
            ROQ_HIP_CHECK(hipMemset(dsc_r, 0, T_w * stride_w * 4));

            int start_p = 400; // own_group = 100..103
            launch_hy4_indexer_score_and_select(dqw, dhww, ixc2, dsc_w, dtkw, T_w, start_p, nullptr, n_h, D, topk_w, stride_w, 0);
            for (int t = 0; t < T_w; ++t) {
                launch_hy4_indexer_score_and_select(dqw + t * n_h * D, dhww + t * n_h, ixc2,
                                                    dsc_r + t * stride_w, dtkw + t * topk_w,
                                                    1, start_p + t, nullptr, n_h, D, topk_w, stride_w, 0);
            }
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> gw(T_w * stride_w), gr(T_w * stride_w);
            ROQ_HIP_CHECK(hipMemcpy(gw.data(), dsc_w, gw.size() * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(gr.data(), dsc_r, gr.size() * 4, hipMemcpyDeviceToHost));
            float w_err = 0.0f;
            for (int t = 0; t < T_w; ++t) {
                int og = (start_p + t) >> 2;
                for (int g = 0; g < og; ++g) {
                    w_err = std::max(w_err, std::fabs(gw[t * stride_w + g] - gr[t * stride_w + g]));
                }
            }
            printf("  [INFO] Hy4.1 WMMA Indexer (T=16, 16H, 100G) max_err vs scalar=%.2e\n", w_err);
            check_ok(w_err < 1e-2f, "Hy4.1 BF16 WMMA Tiled Compressed Indexer (T=16) matches scalar reference");
            hipFree(ixc2.d_k_groups); hipFree(dqw); hipFree(dhww); hipFree(dsc_w); hipFree(dsc_r); hipFree(dtkw);
        }

        hipFree(ixc.d_k_groups); hipFree(ixc.d_tail_keys); hipFree(ixc.d_tail_pos3);
        hipFree(dtk); hipFree(dwv); hipFree(dwg); hipFree(dpb); hipFree(dkn);
        hipFree(dq); hipFree(dhw); hipFree(dsc); hipFree(dtopk);
    }

    // ------------------------------------------------------------------------
    // 6. LatentMoE Router Top-16 + Clamped SwiGLU + BF16 MoE Forward vs FP64 CPU
    // ------------------------------------------------------------------------
    {
        constexpr int T = 2, H = 256, E = 64, K_top = 16, H_lat = 128, I = 128;
        constexpr float route_scale = 3.998f, limit = 10.0f;
        std::vector<float> h_x(T * H), h_wg(E * H), h_bias(E), h_xlat(T * H_lat);
        std::vector<uint16_t> h_w13(E * 2 * I * H_lat), h_w2(E * H_lat * I);
        for (auto& v : h_x) v = dist(rng);
        for (auto& v : h_wg) v = dist(rng) * 0.2f;
        for (auto& v : h_bias) v = dist(rng) * 0.1f;
        for (auto& v : h_xlat) v = dist(rng) * 2.0f; // push some values to test SwiGLU clamp!
        for (auto& v : h_w13) v = f32_to_bf16(dist(rng) * 0.5f);
        for (auto& v : h_w2)  v = f32_to_bf16(dist(rng) * 0.2f);

        // CPU FP64 Router + MoE reference
        std::vector<int32_t> ref_ids(T * K_top);
        std::vector<float> ref_w(T * K_top), ref_out(T * H_lat, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<double, int>> cands(E);
            std::vector<double> sc(E);
            for (int e = 0; e < E; ++e) {
                double dot = 0;
                for (int d = 0; d < H; ++d) dot += double(h_x[t * H + d]) * h_wg[e * H + d];
                sc[e] = sigmoid_d(dot);
                cands[e] = {sc[e] + h_bias[e], -e};
            }
            std::sort(cands.begin(), cands.end(), std::greater<>());
            double wsum = 0;
            for (int k = 0; k < K_top; ++k) {
                int eid = -cands[k].second;
                ref_ids[t * K_top + k] = eid;
                wsum += sc[eid];
            }
            for (int k = 0; k < K_top; ++k) {
                int eid = ref_ids[t * K_top + k];
                double wk = (sc[eid] / (wsum + 1e-20)) * route_scale;
                ref_w[t * K_top + k] = static_cast<float>(wk);
                std::vector<double> mid(I);
                for (int j = 0; j < I; ++j) {
                    double g = 0, u = 0;
                    for (int m = 0; m < H_lat; ++m) {
                        g += double(h_xlat[t * H_lat + m]) * bf16_to_f32(h_w13[(eid * 2 * I + j) * H_lat + m]);
                        u += double(h_xlat[t * H_lat + m]) * bf16_to_f32(h_w13[(eid * 2 * I + I + j) * H_lat + m]);
                    }
                    g = std::min(g, double(limit));
                    u = std::max(-double(limit), std::min(double(limit), u));
                    mid[j] = silu_d(g) * u;
                }
                for (int d = 0; d < H_lat; ++d) {
                    double acc = 0;
                    for (int j = 0; j < I; ++j) acc += mid[j] * bf16_to_f32(h_w2[(eid * H_lat + d) * I + j]);
                    ref_out[t * H_lat + d] += static_cast<float>(wk * acc);
                }
            }
        }

        float *dx, *dwg, *dbias, *drsc, *drw, *dxlat, *dout, *dmid;
        int32_t* drids;
        uint16_t *dw13, *dw2;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dx, h_x); up(dwg, h_wg); up(dbias, h_bias); up(dxlat, h_xlat);
        ROQ_HIP_CHECK(hipMalloc(&drsc,  T * E * 4));
        ROQ_HIP_CHECK(hipMalloc(&drids, T * K_top * 4));
        ROQ_HIP_CHECK(hipMalloc(&drw,   T * K_top * 4));
        ROQ_HIP_CHECK(hipMalloc(&dout,  T * H_lat * 4));
        ROQ_HIP_CHECK(hipMalloc(&dmid,  T * K_top * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&dw13,  h_w13.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&dw2,   h_w2.size() * 2));
        ROQ_HIP_CHECK(hipMemcpy(dw13, h_w13.data(), h_w13.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(dw2,  h_w2.data(),  h_w2.size() * 2,  hipMemcpyHostToDevice));

        launch_hy4_router_topk16(dx, dwg, Codec::FP32, dbias, drsc, drids, drw, T, H, E, K_top, route_scale, 0);
        launch_hy4_bf16_moe_forward(dxlat, drids, drw, dw13, dw2, dout, dmid, T, K_top, H_lat, I, limit, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<int32_t> g_ids(T * K_top);
        std::vector<float> g_w(T * K_top), g_out(T * H_lat);
        ROQ_HIP_CHECK(hipMemcpy(g_ids.data(), drids, g_ids.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_w.data(),   drw,   g_w.size() * 4,   hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_out.data(), dout,  g_out.size() * 4, hipMemcpyDeviceToHost));

        float err_w = 0, err_m = 0;
        for (size_t i = 0; i < g_w.size(); ++i) err_w = std::max(err_w, std::fabs(g_w[i] - ref_w[i]));
        for (size_t i = 0; i < g_out.size(); ++i) err_m = std::max(err_m, std::fabs(g_out[i] - ref_out[i]));
        printf("  [INFO] LatentMoE max_err: router_w=%.2e moe_out=%.2e\n", err_w, err_m);
        check_ok(g_ids == ref_ids && err_w < 1e-5f && err_m < 1e-3f,
                 "LatentMoE Router Top-16 + Clamped SwiGLU + BF16 Forward exact vs FP64 CPU");

        hipFree(dx); hipFree(dwg); hipFree(dbias); hipFree(drsc); hipFree(drids); hipFree(drw);
        hipFree(dxlat); hipFree(dout); hipFree(dmid); hipFree(dw13); hipFree(dw2);
    }

    // ------------------------------------------------------------------------
    // 7. 64-CU Split-K iHC Pre (H=3072, T=8) vs Scalar iHC Pre
    // ------------------------------------------------------------------------
    {
        constexpr int T = 8, H = 3072, hc = 4, flat_d = hc * H;
        constexpr float hc_mag = 2.0f, rms_eps = 1e-5f, hc_eps = 1e-6f;
        std::vector<float> h_x(T * flat_d), h_fn(8 * flat_d), h_base(8), h_sc = {0.02f, 0.03f}, h_nw(H);
        for (auto& v : h_x) v = dist(rng);
        for (auto& v : h_fn) v = dist(rng) * 0.05f;
        for (auto& v : h_base) v = dist(rng);
        for (auto& v : h_nw) v = 0.9f + dist(rng) * 0.2f;

        float *dx, *dfn, *dbase, *dsc, *dnw, *dpost_s, *dsub_s, *dpost_k, *dsub_k, *dpart;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dx, h_x); up(dfn, h_fn); up(dbase, h_base); up(dsc, h_sc); up(dnw, h_nw);
        ROQ_HIP_CHECK(hipMalloc(&dpost_s, T * hc * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsub_s,  T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&dpost_k, T * hc * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsub_k,  T * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&dpart,   8 * 9 * 8 * 4));

        launch_hy4_ihc_pre(dx, dfn, dbase, dsc, dnw, dpost_s, dsub_s, T, H, hc, hc_mag, rms_eps, hc_eps, 0, nullptr);
        launch_hy4_ihc_pre(dx, dfn, dbase, dsc, dnw, dpost_k, dsub_k, T, H, hc, hc_mag, rms_eps, hc_eps, 0, dpart);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> p_s(T * hc), p_k(T * hc), s_s(T * H), s_k(T * H);
        ROQ_HIP_CHECK(hipMemcpy(p_s.data(), dpost_s, p_s.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(p_k.data(), dpost_k, p_k.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(s_s.data(), dsub_s,  s_s.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(s_k.data(), dsub_k,  s_k.size() * 4, hipMemcpyDeviceToHost));

        float ep = 0.0f, es = 0.0f;
        for (size_t i = 0; i < p_s.size(); ++i) ep = std::max(ep, std::fabs(p_s[i] - p_k[i]));
        for (size_t i = 0; i < s_s.size(); ++i) es = std::max(es, std::fabs(s_s[i] - s_k[i]));
        printf("  [INFO] 64-CU Split-K iHC Pre max_err vs scalar: post=%.2e sub_in=%.2e\n", ep, es);
        check_ok(ep < 1e-5f && es < 1e-5f, "64-CU Split-K iHC Pre (H=3072, T=8) matches scalar iHC Pre");

        (void)hipFree(dx); (void)hipFree(dfn); (void)hipFree(dbase); (void)hipFree(dsc); (void)hipFree(dnw);
        (void)hipFree(dpost_s); (void)hipFree(dsub_s); (void)hipFree(dpost_k); (void)hipFree(dsub_k); (void)hipFree(dpart);
    }

    // ------------------------------------------------------------------------
    // 8. Native gfx1201 BF16 WMMA Absorbed MLA (H_loc=16, T=7 explicit_topk + T=1 vec)
    //    + Fused split_q_mrope + kv_norm_mrope_write vs FP64 CPU!
    // ------------------------------------------------------------------------
    {
        constexpr int T = 7, H_loc = 16, D_nope = 192, D_rope = 64, R = 512;
        constexpr int hist_len = 24, total_len = hist_len + T, stride = 64;
        constexpr float theta = 10000000.0f, eps = 1e-5f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D_nope + D_rope));

        std::vector<float> h_kv_raw(total_len * (R + D_rope)), h_kvnw(R);
        std::vector<float> h_q_full(T * H_loc * (D_nope + D_rope)), h_qa(T * H_loc * R), h_sinks(H_loc);
        for (auto& v : h_kv_raw) v = dist(rng) * 0.5f;
        for (auto& v : h_kvnw)   v = 0.9f + dist(rng) * 0.2f;
        for (auto& v : h_q_full) v = dist(rng) * 0.5f;
        for (auto& v : h_qa)     v = dist(rng) * 0.3f;
        for (auto& v : h_sinks)  v = dist(rng) * 0.4f;

        // Build explicit DFly-style sparse top-k: history subset {0,2,4,6,8,10,12,14,16,18,20,22} + causal [24..24+j]
        std::vector<int32_t> h_state_tk(32, -1);
        for (int i = 0; i < 12; ++i) h_state_tk[i * 2] = i * 2; // scattered valid entries (< 24)
        std::vector<int32_t> h_exp_tk(T * stride, -1);
        for (int j = 0; j < T; ++j) {
            for (int i = 0; i < 12; ++i) h_exp_tk[j * stride + i] = i * 2;
            for (int k = 0; k <= j; ++k) h_exp_tk[j * stride + 12 + k] = hist_len + k;
        }

        // Upload & run fused kv_norm_mrope_write + split_q_mrope + dfly_build_topk + WMMA Absorbed MLA!
        Hy4LatentKVCache kv{};
        kv.is_ring = false; kv.use_fp8 = false; kv.capacity = 64; kv.kv_lora_rank = R; kv.rope_dim = D_rope;
        ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_bf16,  64 * R * 2));
        ROQ_HIP_CHECK(hipMalloc(&kv.d_krot_bf16, 64 * D_rope * 2));

        float *dkvr, *dkvnw, *dqf, *dqn, *dqr, *dqa, *dsinks, *dolat, *dsplit;
        int32_t *dst_tk, *ddraft_tk;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dkvr, h_kv_raw); up(dkvnw, h_kvnw); up(dqf, h_q_full); up(dqa, h_qa); up(dsinks, h_sinks);
        ROQ_HIP_CHECK(hipMalloc(&dqn,       T * H_loc * D_nope * 4));
        ROQ_HIP_CHECK(hipMalloc(&dqr,       T * H_loc * D_rope * 4));
        ROQ_HIP_CHECK(hipMalloc(&dolat,     T * H_loc * R * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsplit,    8 * H_loc * 8 * 514 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dst_tk,    32 * 4));
        ROQ_HIP_CHECK(hipMalloc(&ddraft_tk, T * stride * 4));
        ROQ_HIP_CHECK(hipMemcpy(dst_tk, h_state_tk.data(), 32 * 4, hipMemcpyHostToDevice));

        launch_hy4_kv_norm_mrope_write(dkvr, dkvnw, kv, total_len, 0, nullptr, nullptr, theta, eps, 0);
        launch_hy4_split_q_mrope(dqf, dqn, dqr, T, H_loc, D_nope, D_rope, theta, hist_len, nullptr, nullptr, 0);
        const int32_t* st_arr[1] = {dst_tk};
        int32_t* out_arr[1] = {ddraft_tk};
        launch_hy4_dfly_build_topk(st_arr, out_arr, 1, T, 32, stride, hist_len, nullptr, 0);
        launch_hy4_mla_absorbed_attn(dqa, dqr, dsinks, kv, ddraft_tk, stride, dolat, dsplit,
                                     T, hist_len, nullptr, H_loc, R, D_rope, 512, scale, 0, /*explicit_topk=*/true);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        // Verify built top-k set + WMMA attention output against FP64 CPU using quantized KV from cache
        std::vector<int32_t> g_tk(T * stride);
        std::vector<float> g_qr(T * H_loc * D_rope), g_ol(T * H_loc * R);
        std::vector<uint16_t> g_ckv(total_len * R), g_krot(total_len * D_rope);
        ROQ_HIP_CHECK(hipMemcpy(g_tk.data(),   ddraft_tk,      g_tk.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_qr.data(),   dqr,            g_qr.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_ol.data(),   dolat,          g_ol.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_ckv.data(),  kv.d_ckv_bf16,  g_ckv.size() * 2, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_krot.data(), kv.d_krot_bf16, g_krot.size() * 2, hipMemcpyDeviceToHost));

        bool tk_ok = true;
        for (int j = 0; j < T; ++j) {
            std::vector<int32_t> got, exp;
            for (int i = 0; i < stride; ++i) {
                if (g_tk[j * stride + i] >= 0) got.push_back(g_tk[j * stride + i]);
                if (h_exp_tk[j * stride + i] >= 0) exp.push_back(h_exp_tk[j * stride + i]);
            }
            std::sort(got.begin(), got.end());
            std::sort(exp.begin(), exp.end());
            if (got != exp) tk_ok = false;
        }

        float err_wmma = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H_loc; ++h) {
                std::vector<int32_t> ks;
                for (int i = 0; i < stride; ++i) if (g_tk[t * stride + i] >= 0) ks.push_back(g_tk[t * stride + i]);
                std::vector<double> sc(ks.size());
                double m = h_sinks[h];
                for (size_t i = 0; i < ks.size(); ++i) {
                    int k = ks[i];
                    double dot = 0.0;
                    for (int d = 0; d < R; ++d)
                        dot += double(h_qa[(t * H_loc + h) * R + d]) * bf16_to_f32(g_ckv[k * R + d]);
                    for (int d = 0; d < D_rope; ++d)
                        dot += double(g_qr[(t * H_loc + h) * D_rope + d]) * bf16_to_f32(g_krot[k * D_rope + d]);
                    sc[i] = dot * scale;
                    m = std::max(m, sc[i]);
                }
                double lsum = std::exp(double(h_sinks[h]) - m);
                std::vector<double> pr(ks.size());
                for (size_t i = 0; i < ks.size(); ++i) { pr[i] = std::exp(sc[i] - m); lsum += pr[i]; }
                for (int d = 0; d < R; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < ks.size(); ++i) acc += (pr[i] / lsum) * bf16_to_f32(g_ckv[ks[i] * R + d]);
                    err_wmma = std::max(err_wmma, std::fabs(g_ol[(t * H_loc + h) * R + d] - static_cast<float>(acc)));
                }
            }
        }
        printf("  [INFO] DFly build_topk=%s | WMMA Absorbed MLA (H=16, T=7, explicit_topk) max_err=%.2e\n",
               tk_ok ? "EXACT" : "FAIL", err_wmma);
        check_ok(tk_ok && err_wmma < 2e-3f,
                 "DFly2.1 build_topk + Fused MLA Prep + gfx1201 BF16 WMMA Absorbed MLA exact vs FP64");

        (void)hipFree(kv.d_ckv_bf16); (void)hipFree(kv.d_krot_bf16);
        (void)hipFree(dkvr); (void)hipFree(dkvnw); (void)hipFree(dqf); (void)hipFree(dqn);
        (void)hipFree(dqr); (void)hipFree(dqa); (void)hipFree(dsinks); (void)hipFree(dolat);
        (void)hipFree(dsplit); (void)hipFree(dst_tk); (void)hipFree(ddraft_tk);
    }

    // ------------------------------------------------------------------------
    // 9. Compressed Indexer O(1) Tail Rollback (`indexer_restore_tail`)
    // ------------------------------------------------------------------------
    {
        constexpr int D = 128;
        constexpr float theta = 10000000.0f, eps = 1e-5f;
        std::vector<float> h_tk(24 * D), h_tk_bad(8 * D), h_wv(D * D), h_wg(D * D), h_pb(4 * D), h_kn(D);
        for (auto& v : h_tk)     v = dist(rng);
        for (auto& v : h_tk_bad) v = dist(rng) * 3.0f;
        for (auto& v : h_wv)     v = dist(rng) * 0.1f;
        for (auto& v : h_wg)     v = dist(rng) * 0.1f;
        for (auto& v : h_pb)     v = dist(rng) * 0.1f;
        for (auto& v : h_kn)     v = 1.0f + dist(rng) * 0.1f;

        auto alloc_ix = [&]() {
            Hy4IndexerKCache ix{};
            ix.capacity_groups = 16; ix.head_dim = D; ix.group_size = 4;
            ROQ_HIP_CHECK(hipMalloc(&ix.d_k_groups,    16 * D * 2));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_tail_keys,   4 * D * 4));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_tail_pos3,   3 * 4));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_recent_keys, 16 * D * 4));
            ROQ_HIP_CHECK(hipMalloc(&ix.d_recent_pos3, 16 * 3 * 4));
            ROQ_HIP_CHECK(hipMemset(ix.d_k_groups, 0, 16 * D * 2));
            ROQ_HIP_CHECK(hipMemset(ix.d_tail_keys, 0, 4 * D * 4));
            ROQ_HIP_CHECK(hipMemset(ix.d_tail_pos3, 0, 3 * 4));
            ROQ_HIP_CHECK(hipMemset(ix.d_recent_keys, 0, 16 * D * 4));
            ROQ_HIP_CHECK(hipMemset(ix.d_recent_pos3, 0, 16 * 3 * 4));
            return ix;
        };
        auto ix_ref = alloc_ix();
        auto ix_rb  = alloc_ix();

        float *dtk, *dtk_spec, *dwv, *dwg, *dpb, *dkn;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        // Speculative verify block at pos=12: tokens 12,13,14 match truth; 15..19 are rejected garbage!
        std::vector<float> h_spec(8 * D);
        std::memcpy(h_spec.data(), h_tk.data() + 12 * D, 3 * D * 4);
        std::memcpy(h_spec.data() + 3 * D, h_tk_bad.data(), 5 * D * 4);

        up(dtk, h_tk); up(dtk_spec, h_spec); up(dwv, h_wv); up(dwg, h_wg); up(dpb, h_pb); up(dkn, h_kn);

        // Reference: clean push 0..19 (5 groups)
        launch_hy4_indexer_pool_and_store(dtk, dwv, dwg, dpb, dkn, ix_ref, 20, 0, nullptr, nullptr, theta, eps, 0);

        // Rollback path: prefill 0..11 -> speculative verify 8 tokens (12..19, only 3 accepted -> new_pos=15)
        // -> O(1) restore_tail(15) -> commit real tokens 15..19!
        launch_hy4_indexer_pool_and_store(dtk, dwv, dwg, dpb, dkn, ix_rb, 12, 0, nullptr, nullptr, theta, eps, 0);
        int32_t h_p2[2] = {12, 12};
        int32_t* d_p2 = nullptr;
        ROQ_HIP_CHECK(hipMalloc(&d_p2, 2 * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_p2, h_p2, 2 * 4, hipMemcpyHostToDevice));
        launch_hy4_indexer_pool_and_store(dtk_spec, dwv, dwg, dpb, dkn, ix_rb, 8, 0, nullptr, d_p2, theta, eps, 0);
        launch_hy4_indexer_restore_tail(ix_rb, 15, 0);
        h_p2[0] = 15; h_p2[1] = 15;
        ROQ_HIP_CHECK(hipMemcpy(d_p2, h_p2, 2 * 4, hipMemcpyHostToDevice));
        launch_hy4_indexer_pool_and_store(dtk + 15 * D, dwv, dwg, dpb, dkn, ix_rb, 5, 0, nullptr, d_p2, theta, eps, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint16_t> kg_ref(5 * D), kg_rb(5 * D);
        ROQ_HIP_CHECK(hipMemcpy(kg_ref.data(), ix_ref.d_k_groups, 5 * D * 2, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(kg_rb.data(),  ix_rb.d_k_groups,  5 * D * 2, hipMemcpyDeviceToHost));
        check_ok(kg_ref == kg_rb,
                 "Compressed Indexer O(1) rollback (`indexer_restore_tail`) matches clean sequential pool BIT-FOR-BIT!");

        for (auto* ix : {&ix_ref, &ix_rb}) {
            (void)hipFree(ix->d_k_groups); (void)hipFree(ix->d_tail_keys); (void)hipFree(ix->d_tail_pos3);
            (void)hipFree(ix->d_recent_keys); (void)hipFree(ix->d_recent_pos3);
        }
        (void)hipFree(d_p2); (void)hipFree(dtk); (void)hipFree(dtk_spec);
        (void)hipFree(dwv); (void)hipFree(dwg); (void)hipFree(dpb); (void)hipFree(dkn);
    }

    // ------------------------------------------------------------------------
    // 10. DFly2.1 Kernels: fuse012, lc_cat + lc_add_argmax (rank=128 BF16), conf_score
    // ------------------------------------------------------------------------
    {
        constexpr int H = 256, Q_W = 7, V_loc = 4096, rank = 128;
        constexpr float eps = 1e-5f, slot_scale = 0.73f;

        std::vector<float> h_blocks(Q_W * H), h_th(H), h_enw(H), h_hnw(H);
        std::vector<float> h_fused(H), h_g0(H), h_g1(H), h_g2(H);
        std::vector<float> h_base_logits(V_loc), h_low(rank), h_cw(H + rank), h_cb = {0.15f};
        std::vector<uint16_t> h_out_proj(V_loc * rank);
        for (auto& v : h_blocks)      v = dist(rng);
        for (auto& v : h_th)          v = dist(rng);
        for (auto& v : h_enw)         v = 0.9f + dist(rng) * 0.2f;
        for (auto& v : h_hnw)         v = 0.9f + dist(rng) * 0.2f;
        for (auto& v : h_fused)       v = dist(rng);
        for (auto& v : h_g0)          v = dist(rng) * 0.3f;
        for (auto& v : h_g1)          v = dist(rng) * 0.3f;
        for (auto& v : h_g2)          v = dist(rng) * 0.3f;
        for (auto& v : h_base_logits) v = dist(rng) * 5.0f;
        for (auto& v : h_low)         v = dist(rng);
        for (auto& v : h_out_proj)    v = f32_to_bf16(dist(rng) * 0.4f);
        for (auto& v : h_cw)          v = dist(rng) * 0.05f;

        // FP64 references
        std::vector<float> ref_cat(2 * H), ref_blocks = h_blocks;
        {
            double sa = 0, sb = 0;
            for (int d = 0; d < H; ++d) { sa += double(h_blocks[d]) * h_blocks[d]; sb += double(h_th[d]) * h_th[d]; }
            double ra = 1.0 / std::sqrt(sa / H + eps), rb = 1.0 / std::sqrt(sb / H + eps);
            for (int d = 0; d < H; ++d) {
                ref_cat[d]     = static_cast<float>(h_blocks[d] * ra * h_enw[d]);
                ref_cat[H + d] = static_cast<float>(h_th[d]     * rb * h_hnw[d]);
                ref_blocks[0 * H + d] += h_g0[d] * h_fused[d];
                ref_blocks[1 * H + d] += h_g1[d] * h_fused[d];
                ref_blocks[2 * H + d] += h_g2[d] * h_fused[d];
            }
        }
        int32_t ref_best_i = 0;
        double ref_best_v = -1e30;
        for (int v = 0; v < V_loc; ++v) {
            double dot = 0.0;
            for (int k = 0; k < rank; ++k) dot += double(h_low[k]) * slot_scale * bf16_to_f32(h_out_proj[v * rank + k]);
            double val = double(h_base_logits[v]) + dot;
            if (val > ref_best_v) { ref_best_v = val; ref_best_i = v; }
        }
        double ref_conf_dot = h_cb[0];
        for (int d = 0; d < H; ++d)    ref_conf_dot += double(h_th[d]) * h_cw[d];
        for (int k = 0; k < rank; ++k) ref_conf_dot += double(h_low[k]) * slot_scale * h_cw[H + k];
        float ref_conf = static_cast<float>(sigmoid_d(ref_conf_dot));

        float *dblk, *dth, *denw, *dhnw, *dcat, *dfus, *dg0, *dg1, *dg2;
        float *dblog, *dlow, *dblkv, *doutv, *dcw, *dcb, *dconf;
        int32_t *dblki, *douti;
        uint16_t* dop;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dblk, h_blocks); up(dth, h_th); up(denw, h_enw); up(dhnw, h_hnw);
        up(dfus, h_fused); up(dg0, h_g0); up(dg1, h_g1); up(dg2, h_g2);
        up(dblog, h_base_logits); up(dlow, h_low); up(dcw, h_cw); up(dcb, h_cb);
        ROQ_HIP_CHECK(hipMalloc(&dcat,  2 * H * 4));
        ROQ_HIP_CHECK(hipMalloc(&dop,   h_out_proj.size() * 2));
        ROQ_HIP_CHECK(hipMemcpy(dop, h_out_proj.data(), h_out_proj.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&dblkv, 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dblki, 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&doutv, 4));
        ROQ_HIP_CHECK(hipMalloc(&douti, 4));
        ROQ_HIP_CHECK(hipMalloc(&dconf, 4));

        launch_hy4_dfly_fuse012_cat(dblk, dth, denw, dhnw, dcat, H, eps, 0);
        launch_hy4_dfly_fuse012_add(dblk, dfus, dg0, dg1, dg2, Q_W, H, 0);
        launch_hy4_dfly_lc_add_argmax(dblog, dop, Codec::BF16, dlow, slot_scale, V_loc, rank,
                                      dblkv, dblki, doutv, douti, 0);
        launch_hy4_dfly_conf_score(dth, dlow, slot_scale, dcw, dcb, dconf, H, rank, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> g_cat(2 * H), g_blk(Q_W * H);
        float g_bv = 0.0f, g_cf = 0.0f;
        int32_t g_bi = -1;
        ROQ_HIP_CHECK(hipMemcpy(g_cat.data(), dcat, 2 * H * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(g_blk.data(), dblk, Q_W * H * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(&g_bv, doutv, 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(&g_bi, douti, 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(&g_cf, dconf, 4, hipMemcpyDeviceToHost));

        float err_cat = 0.0f, err_blk = 0.0f;
        for (size_t i = 0; i < g_cat.size(); ++i) err_cat = std::max(err_cat, std::fabs(g_cat[i] - ref_cat[i]));
        for (size_t i = 0; i < g_blk.size(); ++i) err_blk = std::max(err_blk, std::fabs(g_blk[i] - ref_blocks[i]));
        float err_bv = std::fabs(g_bv - static_cast<float>(ref_best_v));
        float err_cf = std::fabs(g_cf - ref_conf);
        printf("  [INFO] DFly2.1 kernels: fuse_cat=%.2e fuse_add=%.2e lc_argmax_err=%.2e (idx %d vs %d) conf=%.2e\n",
               err_cat, err_blk, err_bv, g_bi, ref_best_i, err_cf);
        check_ok(err_cat < 1e-5f && err_blk < 1e-5f && g_bi == ref_best_i && err_bv < 1e-4f && err_cf < 1e-5f,
                 "DFly2.1 fuse012 + fused rank-128 logit_correction argmax + confidence_head exact vs FP64 CPU");

        (void)hipFree(dblk); (void)hipFree(dth); (void)hipFree(denw); (void)hipFree(dhnw);
        (void)hipFree(dcat); (void)hipFree(dfus); (void)hipFree(dg0); (void)hipFree(dg1); (void)hipFree(dg2);
        (void)hipFree(dblog); (void)hipFree(dlow); (void)hipFree(dop);
        (void)hipFree(dblkv); (void)hipFree(dblki); (void)hipFree(doutv); (void)hipFree(douti);
        (void)hipFree(dcw); (void)hipFree(dcb); (void)hipFree(dconf);
    }

    // ------------------------------------------------------------------------
    // 11. Batched Decode & Batched DFly2.1 Kernels (B=3, heterogeneous positions!)
    //     Direct Bit-for-Bit Parity vs Single-Sequence Kernels!
    // ------------------------------------------------------------------------
    {
        constexpr int B = 3, V = 4, Q_W = 7, H_loc = 16, D_nope = 192, D_rope = 64, R = 512, D_ix = 128;
        constexpr int V_loc = 2048, rank = 128, topk_s = 64;
        constexpr float theta = 10000000.0f, eps = 1e-5f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D_nope + D_rope));
        const int32_t pos0[3] = {11, 29, 44};
        const int32_t cap_arr[3] = {128, 128, 128};
        const int32_t ix_cap[3]  = {32, 32, 32};

        // 11a. Batched MLA Prep + KV Write + Indexer Pool + Score/Select + WMMA Attn + O(1) Tail Restore
        Hy4LatentKVCache kv_ref[3], kv_bat[3];
        Hy4IndexerKCache ix_ref[3], ix_bat[3];
        std::vector<float> h_kvnw(R), h_sinks(H_loc), h_wv(D_ix * D_ix), h_wg(D_ix * D_ix), h_pb(4 * D_ix), h_kn(D_ix);
        for (auto& v : h_kvnw)  v = 0.9f + dist(rng) * 0.2f;
        for (auto& v : h_sinks) v = dist(rng) * 0.4f;
        for (auto& v : h_wv)    v = dist(rng) * 0.1f;
        for (auto& v : h_wg)    v = dist(rng) * 0.1f;
        for (auto& v : h_pb)    v = dist(rng) * 0.1f;
        for (auto& v : h_kn)    v = 1.0f + dist(rng) * 0.1f;

        float *dkvnw, *dsinks, *dwv, *dwg, *dpb, *dkn;
        auto up = [](float*& p, const std::vector<float>& v) {
            ROQ_HIP_CHECK(hipMalloc(&p, v.size() * 4));
            ROQ_HIP_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        };
        up(dkvnw, h_kvnw); up(dsinks, h_sinks); up(dwv, h_wv); up(dwg, h_wg); up(dpb, h_pb); up(dkn, h_kn);

        std::vector<float> kv_ver_cat(B * V * (R + D_rope)), qf_cat(B * V * H_loc * (D_nope + D_rope));
        std::vector<float> qa_cat(B * V * H_loc * R), ixk_cat(B * V * D_ix), ixq_cat(B * V * 16 * D_ix), ixw_cat(B * V * 16);
        for (auto& v : kv_ver_cat) v = dist(rng) * 0.4f;
        for (auto& v : qf_cat)     v = dist(rng) * 0.4f;
        for (auto& v : qa_cat)     v = dist(rng) * 0.3f;
        for (auto& v : ixk_cat)    v = dist(rng) * 0.5f;
        for (auto& v : ixq_cat)    v = dist(rng) * 0.4f;
        for (auto& v : ixw_cat)    v = dist(rng) * 0.5f;

        for (int b = 0; b < B; ++b) {
            auto init_pair = [&](Hy4LatentKVCache& kv, Hy4IndexerKCache& ix) {
                kv.is_ring = false; kv.use_fp8 = true; kv.capacity = 128; kv.kv_lora_rank = R; kv.rope_dim = D_rope;
                ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_fp8,   128 * R));
                ROQ_HIP_CHECK(hipMalloc(&kv.d_ckv_scale, 128 * (R / 32)));
                ROQ_HIP_CHECK(hipMalloc(&kv.d_krot_bf16, 128 * D_rope * 2));
                ix.capacity_groups = 32; ix.head_dim = D_ix; ix.group_size = 4;
                ROQ_HIP_CHECK(hipMalloc(&ix.d_k_groups,    32 * D_ix * 2));
                ROQ_HIP_CHECK(hipMalloc(&ix.d_tail_keys,   4 * D_ix * 4));
                ROQ_HIP_CHECK(hipMalloc(&ix.d_tail_pos3,   3 * 4));
                ROQ_HIP_CHECK(hipMalloc(&ix.d_recent_keys, 16 * D_ix * 4));
                ROQ_HIP_CHECK(hipMalloc(&ix.d_recent_pos3, 16 * 3 * 4));
                ROQ_HIP_CHECK(hipMemset(ix.d_k_groups, 0, 32 * D_ix * 2));
                ROQ_HIP_CHECK(hipMemset(ix.d_tail_keys, 0, 4 * D_ix * 4));
                ROQ_HIP_CHECK(hipMemset(ix.d_tail_pos3, 0, 3 * 4));
                ROQ_HIP_CHECK(hipMemset(ix.d_recent_keys, 0, 16 * D_ix * 4));
                ROQ_HIP_CHECK(hipMemset(ix.d_recent_pos3, 0, 16 * 3 * 4));
            };
            init_pair(kv_ref[b], ix_ref[b]);
            init_pair(kv_bat[b], ix_bat[b]);

            std::vector<float> h_kv_h(pos0[b] * (R + D_rope)), h_ixk_h(pos0[b] * D_ix);
            for (auto& v : h_kv_h)  v = dist(rng) * 0.4f;
            for (auto& v : h_ixk_h) v = dist(rng) * 0.5f;
            float *dkh = nullptr, *dikh = nullptr;
            up(dkh, h_kv_h); up(dikh, h_ixk_h);
            launch_hy4_kv_norm_mrope_write(dkh, dkvnw, kv_ref[b], pos0[b], 0, nullptr, nullptr, theta, eps, 0);
            launch_hy4_kv_norm_mrope_write(dkh, dkvnw, kv_bat[b], pos0[b], 0, nullptr, nullptr, theta, eps, 0);
            launch_hy4_indexer_pool_and_store(dikh, dwv, dwg, dpb, dkn, ix_ref[b], pos0[b], 0, nullptr, nullptr, theta, eps, 0);
            launch_hy4_indexer_pool_and_store(dikh, dwv, dwg, dpb, dkn, ix_bat[b], pos0[b], 0, nullptr, nullptr, theta, eps, 0);
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            (void)hipFree(dkh); (void)hipFree(dikh);
        }

        // Single-sequence references
        std::vector<float> ref_o(B * V * H_loc * R);
        std::vector<int32_t> ref_tk(B * V * topk_s);
        for (int b = 0; b < B; ++b) {
            float *dkv, *dqf, *dqn, *dqr, *dqa, *dik, *diq, *diw, *dsc, *dol;
            int32_t *dtk;
            ROQ_HIP_CHECK(hipMalloc(&dkv, V * (R + D_rope) * 4));
            ROQ_HIP_CHECK(hipMalloc(&dqf, V * H_loc * (D_nope + D_rope) * 4));
            ROQ_HIP_CHECK(hipMalloc(&dqn, V * H_loc * D_nope * 4));
            ROQ_HIP_CHECK(hipMalloc(&dqr, V * H_loc * D_rope * 4));
            ROQ_HIP_CHECK(hipMalloc(&dqa, V * H_loc * R * 4));
            ROQ_HIP_CHECK(hipMalloc(&dik, V * D_ix * 4));
            ROQ_HIP_CHECK(hipMalloc(&diq, V * 16 * D_ix * 4));
            ROQ_HIP_CHECK(hipMalloc(&diw, V * 16 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dsc, V * 32 * 4));
            ROQ_HIP_CHECK(hipMalloc(&dtk, V * topk_s * 4));
            ROQ_HIP_CHECK(hipMalloc(&dol, V * H_loc * R * 4));
            ROQ_HIP_CHECK(hipMemcpy(dkv, kv_ver_cat.data() + b * V * (R + D_rope), V * (R + D_rope) * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dqf, qf_cat.data() + b * V * H_loc * (D_nope + D_rope), V * H_loc * (D_nope + D_rope) * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dqa, qa_cat.data() + b * V * H_loc * R, V * H_loc * R * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(dik, ixk_cat.data() + b * V * D_ix, V * D_ix * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(diq, ixq_cat.data() + b * V * 16 * D_ix, V * 16 * D_ix * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(diw, ixw_cat.data() + b * V * 16, V * 16 * 4, hipMemcpyHostToDevice));

            launch_hy4_split_q_mrope(dqf, dqn, dqr, V, H_loc, D_nope, D_rope, theta, pos0[b], nullptr, nullptr, 0);
            launch_hy4_kv_norm_mrope_write(dkv, dkvnw, kv_ref[b], V, pos0[b], nullptr, nullptr, theta, eps, 0);
            launch_hy4_mrope_interleaved(diq, V, 16, D_ix, D_rope, theta, pos0[b], nullptr, nullptr, 0);
            launch_hy4_indexer_pool_and_store(dik, dwv, dwg, dpb, dkn, ix_ref[b], V, pos0[b], nullptr, nullptr, theta, eps, 0);
            launch_hy4_indexer_score_and_select(diq, diw, ix_ref[b], dsc, dtk, V, pos0[b], nullptr, 16, D_ix, topk_s, 32, 0);
            launch_hy4_mla_absorbed_attn(dqa, dqr, dsinks, kv_ref[b], dtk, topk_s, dol, nullptr,
                                         V, pos0[b], nullptr, H_loc, R, D_rope, 512, scale, 0, false);
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            ROQ_HIP_CHECK(hipMemcpy(ref_o.data() + b * V * H_loc * R, dol, V * H_loc * R * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(ref_tk.data() + b * V * topk_s, dtk, V * topk_s * 4, hipMemcpyDeviceToHost));
            (void)hipFree(dkv); (void)hipFree(dqf); (void)hipFree(dqn); (void)hipFree(dqr); (void)hipFree(dqa);
            (void)hipFree(dik); (void)hipFree(diq); (void)hipFree(diw); (void)hipFree(dsc); (void)hipFree(dtk); (void)hipFree(dol);
        }

        // Batched kernels (ONE call each across all B=3 sequences!)
        float *dkv_b, *dqf_b, *dqn_b, *dqr_b, *dqa_b, *dik_b, *diq_b, *diw_b, *dsc_b, *dol_b;
        int32_t *dtk_b, *dpos_b, *dcap_b, *dixcap_b;
        uint8_t **dcfp8, **dcsc;
        uint16_t **dkr, **dixkg;
        float **dixtk, **dixrk;
        int32_t **dixtp, **dixrp;
        up(dkv_b, kv_ver_cat); up(dqf_b, qf_cat); up(dqa_b, qa_cat);
        up(dik_b, ixk_cat); up(diq_b, ixq_cat); up(diw_b, ixw_cat);
        ROQ_HIP_CHECK(hipMalloc(&dqn_b, B * V * H_loc * D_nope * 4));
        ROQ_HIP_CHECK(hipMalloc(&dqr_b, B * V * H_loc * D_rope * 4));
        ROQ_HIP_CHECK(hipMalloc(&dsc_b, B * V * 32 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dtk_b, B * V * topk_s * 4));
        ROQ_HIP_CHECK(hipMalloc(&dol_b, B * V * H_loc * R * 4));
        ROQ_HIP_CHECK(hipMalloc(&dpos_b, B * 4)); ROQ_HIP_CHECK(hipMemcpy(dpos_b, pos0, B * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&dcap_b, B * 4)); ROQ_HIP_CHECK(hipMemcpy(dcap_b, cap_arr, B * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&dixcap_b, B * 4)); ROQ_HIP_CHECK(hipMemcpy(dixcap_b, ix_cap, B * 4, hipMemcpyHostToDevice));

        uint8_t *h_fp8[3], *h_sc[3]; uint16_t *h_kr[3], *h_kg[3];
        float *h_tk[3], *h_rk[3]; int32_t *h_tp[3], *h_rp[3];
        for (int b = 0; b < B; ++b) {
            h_fp8[b] = kv_bat[b].d_ckv_fp8; h_sc[b] = kv_bat[b].d_ckv_scale; h_kr[b] = kv_bat[b].d_krot_bf16;
            h_kg[b] = ix_bat[b].d_k_groups; h_tk[b] = ix_bat[b].d_tail_keys; h_tp[b] = ix_bat[b].d_tail_pos3;
            h_rk[b] = ix_bat[b].d_recent_keys; h_rp[b] = ix_bat[b].d_recent_pos3;
        }
        auto up_ptr = [](auto*& dst, auto* src, size_t n) {
            ROQ_HIP_CHECK(hipMalloc(&dst, n * sizeof(*dst)));
            ROQ_HIP_CHECK(hipMemcpy(dst, src, n * sizeof(*dst), hipMemcpyHostToDevice));
        };
        up_ptr(dcfp8, h_fp8, B); up_ptr(dcsc, h_sc, B); up_ptr(dkr, h_kr, B);
        up_ptr(dixkg, h_kg, B); up_ptr(dixtk, h_tk, B); up_ptr(dixtp, h_tp, B);
        up_ptr(dixrk, h_rk, B); up_ptr(dixrp, h_rp, B);

        launch_hy4_split_q_mrope_batch(dqf_b, dqn_b, dqr_b, B, V, H_loc, D_nope, D_rope, theta, dpos_b, 0);
        launch_hy4_kv_norm_mrope_write_batch(dkv_b, dkvnw, dcfp8, dcsc, nullptr, dkr, dcap_b, dpos_b, dpos_b,
                                             B, V, false, true, R, D_rope, theta, eps, 0);
        launch_hy4_mrope_interleaved_batch(diq_b, B, V, 16, D_ix, D_rope, theta, dpos_b, 0);
        launch_hy4_indexer_pool_and_store_batch(dik_b, dwv, dwg, dpb, dkn, dixkg, dixtk, dixtp, dixrk, dixrp,
                                                dixcap_b, dpos_b, dpos_b, B, V, theta, eps, 0);
        launch_hy4_indexer_score_and_select_batch(diq_b, diw_b, dixkg, dsc_b, dtk_b, dpos_b,
                                                  B, V, (44 + V - 1) >> 2, 16, D_ix, topk_s, 32, 0);
        launch_hy4_mla_absorbed_attn_batch(dqa_b, dqr_b, dsinks, dcfp8, dcsc, nullptr, dkr, dcap_b, dpos_b,
                                           dtk_b, topk_s, dol_b, nullptr, B, V, false, true, H_loc, R, D_rope,
                                           512, scale, 44 + V - 1, 0, false);
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_o(ref_o.size());
        std::vector<int32_t> got_tk(ref_tk.size());
        ROQ_HIP_CHECK(hipMemcpy(got_o.data(),  dol_b, got_o.size() * 4,  hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(got_tk.data(), dtk_b, got_tk.size() * 4, hipMemcpyDeviceToHost));
        float err_bat = 0.0f;
        for (size_t i = 0; i < got_o.size(); ++i) err_bat = std::max(err_bat, std::fabs(got_o[i] - ref_o[i]));
        check_ok(got_tk == ref_tk && err_bat < 1e-6f,
                 "Batched Hy4.1 MLA Prep + Indexer + WMMA Absorbed Attn (B=3, V=4) BIT-EXACT vs B=1!");

        // 11b. Batched DFly2.1 lc_add_argmax_batch (B=3) vs single-sequence lc_add_argmax
        std::vector<float> h_bl(B * Q_W * V_loc), h_lo(B * rank);
        std::vector<uint16_t> h_op(V_loc * rank);
        for (auto& v : h_bl) v = dist(rng) * 4.0f;
        for (auto& v : h_lo) v = dist(rng);
        for (auto& v : h_op) v = f32_to_bf16(dist(rng) * 0.3f);
        float *dbl, *dlo, *dbv, *dov_r, *dov_b; int32_t *dbi, *doi_r, *doi_b; uint16_t *dop;
        up(dbl, h_bl); up(dlo, h_lo);
        ROQ_HIP_CHECK(hipMalloc(&dop, h_op.size() * 2)); ROQ_HIP_CHECK(hipMemcpy(dop, h_op.data(), h_op.size() * 2, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMalloc(&dbv, B * 128 * 4)); ROQ_HIP_CHECK(hipMalloc(&dbi, B * 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&dov_r, B * 4)); ROQ_HIP_CHECK(hipMalloc(&doi_r, B * 4));
        ROQ_HIP_CHECK(hipMalloc(&dov_b, B * 4)); ROQ_HIP_CHECK(hipMalloc(&doi_b, B * 4));
        constexpr int test_step = 3;
        for (int b = 0; b < B; ++b) {
            launch_hy4_dfly_lc_add_argmax(dbl + (b * Q_W + test_step) * V_loc, dop, Codec::BF16,
                                          dlo + b * rank, 0.85f, V_loc, rank, dbv, dbi, dov_r + b, doi_r + b, 0);
        }
        launch_hy4_dfly_lc_add_argmax_batch(dbl, dop, Codec::BF16, dlo, 0.85f, B, Q_W, test_step,
                                            V_loc, rank, dbv, dbi, dov_b, doi_b, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> ov1(B), ov2(B); std::vector<int32_t> oi1(B), oi2(B);
        ROQ_HIP_CHECK(hipMemcpy(ov1.data(), dov_r, B * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ov2.data(), dov_b, B * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(oi1.data(), doi_r, B * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(oi2.data(), doi_b, B * 4, hipMemcpyDeviceToHost));
        float err_lc = (oi1 == oi2) ? 0.0f : 1e6f;
        for (int b = 0; b < B; ++b) err_lc = std::max(err_lc, std::fabs(ov1[b] - ov2[b]));
        check_ok(err_lc < 1e-6f, "Batched DFly2.1 Rank-128 LogitCorrection Argmax (B=3) BIT-EXACT vs B=1!");

        for (int b = 0; b < B; ++b) {
            for (auto* kv : {&kv_ref[b], &kv_bat[b]}) {
                (void)hipFree(kv->d_ckv_fp8); (void)hipFree(kv->d_ckv_scale); (void)hipFree(kv->d_krot_bf16);
            }
            for (auto* ix : {&ix_ref[b], &ix_bat[b]}) {
                (void)hipFree(ix->d_k_groups); (void)hipFree(ix->d_tail_keys); (void)hipFree(ix->d_tail_pos3);
                (void)hipFree(ix->d_recent_keys); (void)hipFree(ix->d_recent_pos3);
            }
        }
        (void)hipFree(dkvnw); (void)hipFree(dsinks); (void)hipFree(dwv); (void)hipFree(dwg); (void)hipFree(dpb); (void)hipFree(dkn);
        (void)hipFree(dkv_b); (void)hipFree(dqf_b); (void)hipFree(dqn_b); (void)hipFree(dqr_b); (void)hipFree(dqa_b);
        (void)hipFree(dik_b); (void)hipFree(diq_b); (void)hipFree(diw_b); (void)hipFree(dsc_b); (void)hipFree(dtk_b); (void)hipFree(dol_b);
        (void)hipFree(dpos_b); (void)hipFree(dcap_b); (void)hipFree(dixcap_b);
        (void)hipFree(dcfp8); (void)hipFree(dcsc); (void)hipFree(dkr);
        (void)hipFree(dixkg); (void)hipFree(dixtk); (void)hipFree(dixtp); (void)hipFree(dixrk); (void)hipFree(dixrp);
        (void)hipFree(dbl); (void)hipFree(dlo); (void)hipFree(dop); (void)hipFree(dbv); (void)hipFree(dbi);
        (void)hipFree(dov_r); (void)hipFree(doi_r); (void)hipFree(dov_b); (void)hipFree(doi_b);
    }

    printf("\nAll Hy4.1-flash AMD gfx1201 kernel & HIP Graph unit tests PASSED!\n");
    return 0;
}
