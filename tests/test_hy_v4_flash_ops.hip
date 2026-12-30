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
        check_ok(err_mla < 1e-4f && err_sp < 1e-4f,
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

    printf("\nAll Hy4.1-flash AMD gfx1201 kernel & HIP Graph unit tests PASSED!\n");
    return 0;
}
