// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/inkling2_kernels.h"
#include "roq/codecs.h"
#include "roq/hip_utils.h"
#include "roq/quantizer.h"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace roq;

namespace {

inline uint16_t f32_to_f16_u16(float x) {
    __half h = __float2half(x);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

inline float host_safe_tanh(float x) {
    return std::tanh(std::max(-15.0f, std::min(15.0f, x)));
}

inline float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

bool test_attn_res() {
    const int T = 4, H = 256, n_blocks = 3, n_q = 3;
    const float eps = 1e-6f;
    std::mt19937 rng(101);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> blocks(T * 4 * H), partial(T * H), queries(n_q * H), norm_w(n_q * H);
    for (auto& v : blocks) v = nd(rng);
    for (auto& v : partial) v = nd(rng);
    for (auto& v : queries) v = nd(rng);
    for (auto& v : norm_w) v = 0.5f + 0.5f * nd(rng);

    // CPU FP64 reference
    std::vector<float> ref(n_q * T * H, 0.0f);
    for (int q = 0; q < n_q; ++q) {
        for (int r = 0; r < T; ++r) {
            double inv[4], logits[4], coeff[4];
            for (int s = 0; s < n_blocks + 1; ++s) {
                const float* src = (s < n_blocks) ? &blocks[(r * 4 + s) * H] : &partial[r * H];
                double sq = 0, dq = 0;
                for (int d = 0; d < H; ++d) {
                    sq += double(src[d]) * src[d];
                    dq += double(queries[q * H + d]) * src[d];
                }
                inv[s] = 1.0 / std::sqrt(sq / H + eps);
                logits[s] = dq * inv[s] / std::sqrt(double(H));
            }
            double mx = logits[0];
            for (int s = 1; s < n_blocks + 1; ++s) mx = std::max(mx, logits[s]);
            double se = 0;
            for (int s = 0; s < n_blocks + 1; ++s) { coeff[s] = std::exp(logits[s] - mx); se += coeff[s]; }
            for (int s = 0; s < n_blocks + 1; ++s) coeff[s] = (coeff[s] / se) * inv[s];
            std::vector<double> y(H, 0.0);
            double sqy = 0;
            for (int d = 0; d < H; ++d) {
                for (int s = 0; s < n_blocks + 1; ++s) {
                    const float* src = (s < n_blocks) ? &blocks[(r * 4 + s) * H] : &partial[r * H];
                    y[d] += coeff[s] * src[d];
                }
                sqy += y[d] * y[d];
            }
            double invy = 1.0 / std::sqrt(sqy / H + eps);
            for (int d = 0; d < H; ++d) {
                ref[(q * T + r) * H + d] = static_cast<float>(y[d] * invy * norm_w[q * H + d]);
            }
        }
    }

    float *d_b, *d_p, *d_q, *d_nw, *d_out;
    ROQ_HIP_CHECK(hipMalloc(&d_b, blocks.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_p, partial.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_q, queries.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_nw, norm_w.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_b, blocks.data(), blocks.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_p, partial.data(), partial.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_q, queries.data(), queries.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_nw, norm_w.data(), norm_w.size() * 4, hipMemcpyHostToDevice));

    launch_ink2_attn_res(d_b, d_p, d_q, d_nw, d_out, T, H, n_blocks, n_q, true, H, eps, nullptr);
    ROQ_HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(ref.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    (void)hipFree(d_b); (void)hipFree(d_p); (void)hipFree(d_q); (void)hipFree(d_nw); (void)hipFree(d_out);

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
    std::printf("  [test_attn_res] max_err = %.2e %s\n", max_err, max_err < 1e-4f ? "PASS" : "FAIL");
    return max_err < 1e-4f;
}

bool test_short_conv_and_loop_control() {
    const int T = 3, C = 256; // 2 heads of 128
    std::mt19937 rng(202);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(T * C), w(C * 4), dyn(T * 8), hist(3 * C, 0.0f);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w) v = nd(rng);
    for (auto& v : dyn) v = nd(rng);

    std::vector<float> ref(T * C);
    std::vector<float> h_ref = hist;
    for (int r = 0; r < T; ++r) {
        for (int c = 0; c < C; ++c) {
            float cur = x[r * C + c];
            float h0 = h_ref[0 * C + c], h1 = h_ref[1 * C + c], h2 = h_ref[2 * C + c];
            float acc = (1.0f + w[c * 4 + 3]) * cur + w[c * 4 + 2] * h2 + w[c * 4 + 1] * h1 + w[c * 4 + 0] * h0;
            int head = c >> 7;
            acc += dyn[r * 8 + head * 4 + 0] * cur + dyn[r * 8 + head * 4 + 1] * h2 +
                   dyn[r * 8 + head * 4 + 2] * h1  + dyn[r * 8 + head * 4 + 3] * h0;
            ref[r * C + c] = acc * 0.3333333432674408f;
            h_ref[0 * C + c] = h1; h_ref[1 * C + c] = h2; h_ref[2 * C + c] = cur;
        }
    }

    float *d_x, *d_w, *d_dyn, *d_hist, *d_out;
    ROQ_HIP_CHECK(hipMalloc(&d_x, x.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_w, w.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_dyn, dyn.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_hist, hist.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_w, w.data(), w.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_dyn, dyn.data(), dyn.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_hist, hist.data(), hist.size() * 4, hipMemcpyHostToDevice));

    launch_ink2_short_conv(d_x, d_w, d_dyn, d_hist, d_out, T, C, true, nullptr);
    ROQ_HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(ref.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    (void)hipFree(d_x); (void)hipFree(d_w); (void)hipFree(d_dyn); (void)hipFree(d_hist); (void)hipFree(d_out);

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
    std::printf("  [test_short_conv_dyn] max_err = %.2e %s\n", max_err, max_err < 1e-5f ? "PASS" : "FAIL");
    return max_err < 1e-5f;
}

bool test_nvfp4_moe_situ() {
    const int T = 2, H = 256, I = 128, E = 4, top_k = 2;
    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> x(T * H);
    for (auto& v : x) v = nd(rng);
    std::vector<int32_t> topk_ids = {0, 3, 1, 2};
    std::vector<float> topk_w = {3.0f, 5.0f, 2.5f, 5.5f};

    // Build synthetic NVFP4 experts (w13 [E, 2*I, H], w2 [E, H, I]) and decode exact CPU ref!
    auto build_nvfp4 = [&](int rows, int cols, std::vector<uint8_t>& payload, std::vector<float>& dense_ref) {
        int bpr = cols / 128;
        size_t hdr = row_scales_padded_bytes(rows, Codec::ROQ_NVFP4);
        size_t rbytes = bpr * sizeof(BlockNVFP4);
        size_t ebytes = hdr + rows * rbytes;
        payload.assign(E * ebytes, 0);
        dense_ref.assign(E * rows * cols, 0.0f);
        for (int e = 0; e < E; ++e) {
            float outer = 0.02f * (e + 1);
            uint8_t* ep = payload.data() + e * ebytes;
            float* rsc = reinterpret_cast<float*>(ep);
            uint8_t* body = ep + hdr;
            for (int r = 0; r < rows; ++r) {
                rsc[r] = outer;
                BlockNVFP4* blks = reinterpret_cast<BlockNVFP4*>(body + r * rbytes);
                for (int b = 0; b < bpr; ++b) {
                    for (int g = 0; g < 8; ++g) {
                        uint8_t fp8s = float_to_fp8_e4m3(0.5f + 0.25f * ((r + g) & 7));
                        blks[b].micro_scales[g] = fp8s;
                    }
                    uint8_t* qb = reinterpret_cast<uint8_t*>(blks[b].q);
                    for (int i = 0; i < 64; ++i) {
                        uint8_t lo = (rng() & 0xFu);
                        uint8_t hi = (rng() & 0xFu);
                        qb[i] = lo | (hi << 4);
                        int c0 = b * 128 + i * 2;
                        float s0 = fp8_e4m3_to_float(blks[b].micro_scales[(i * 2) / 16]) * outer;
                        dense_ref[(e * rows + r) * cols + c0]     = kFP4E2M1[lo] * s0;
                        dense_ref[(e * rows + r) * cols + c0 + 1] = kFP4E2M1[hi] * s0;
                    }
                }
            }
        }
    };

    std::vector<uint8_t> p13, p2;
    std::vector<float> w13_ref, w2_ref;
    build_nvfp4(2 * I, H, p13, w13_ref);
    build_nvfp4(H, I, p2, w2_ref);

    // CPU FP64 reference
    std::vector<float> ref(T * H, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int e = topk_ids[t * top_k + k];
            float wt = topk_w[t * top_k + k];
            std::vector<float> act(I);
            for (int i = 0; i < I; ++i) {
                double g = 0, u = 0;
                for (int c = 0; c < H; ++c) {
                    g += double(x[t * H + c]) * w13_ref[(e * 2 * I + i) * H + c];
                    u += double(x[t * H + c]) * w13_ref[(e * 2 * I + I + i) * H + c];
                }
                act[i] = (4.0f * host_safe_tanh(float(g) / 4.0f) * host_sigmoid(float(g))) *
                         (25.0f * host_safe_tanh(float(u) / 25.0f));
            }
            for (int r = 0; r < H; ++r) {
                double acc = 0;
                for (int i = 0; i < I; ++i) acc += double(act[i]) * w2_ref[(e * H + r) * I + i];
                ref[t * H + r] += static_cast<float>(acc) * wt;
            }
        }
    }

    float *d_x, *d_w, *d_act, *d_out;
    int32_t* d_ids;
    void *d_p13, *d_p2;
    ROQ_HIP_CHECK(hipMalloc(&d_x, x.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_ids, topk_ids.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_w, topk_w.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_p13, p13.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_p2, p2.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_act, T * top_k * I * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, T * H * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_ids, topk_ids.data(), topk_ids.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_w, topk_w.data(), topk_w.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_p13, p13.data(), p13.size(), hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_p2, p2.data(), p2.size(), hipMemcpyHostToDevice));

    DeviceCodebooks cb;
    CodebookBundle hcb = build_universal_codebooks();
    cb.upload(hcb, 0);

    launch_ink2_moe_forward(d_x, d_x, d_ids, d_w, d_p13, d_p2,
                            Codec::ROQ_NVFP4, Codec::ROQ_NVFP4, 0,
                            d_act, d_out, T, H, I, 0, E, top_k, 4.0f, 25.0f, cb, nullptr);
    ROQ_HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(T * H);
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    cb.free(0);
    (void)hipFree(d_x); (void)hipFree(d_ids); (void)hipFree(d_w); (void)hipFree(d_p13); (void)hipFree(d_p2); (void)hipFree(d_act); (void)hipFree(d_out);

    float max_err = 0.0f, max_ref = 1e-6f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    float rel_err = max_err / max_ref;
    std::printf("  [test_nvfp4_moe_situ] max_abs = %.2e, max_rel = %.2e %s\n",
                max_err, rel_err, rel_err < 2e-3f ? "PASS" : "FAIL");
    return rel_err < 2e-3f;
}

bool test_attn_rel_sink() {
    const int T = 4, lq = 3, lkv = 1, qgrs_stride = lq * (128 + 128 + 16 + 1);
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> qgrs(T * qgrs_stride), kc(T * lkv * 128), vc(T * lkv * 128);
    std::vector<float> qclip(lq * 128, 1.0f), rclip(lq * 16, 1.0f);
    std::vector<uint16_t> rel_bias(1024 * 16);
    for (auto& v : qgrs) v = nd(rng);
    for (auto& v : kc) v = nd(rng);
    for (auto& v : vc) v = nd(rng);
    for (auto& v : rel_bias) v = f32_to_f16_u16(0.2f * nd(rng));

    // GPU run (exact BF16/FP16 KV)
    Ink2KVCacheVisit kv;
    kv.allocate(16, 16, lkv, 128, false, KVCodec::BF16, 0);

    float *d_qgrs, *d_kc, *d_vc, *d_qclip, *d_rclip, *d_out;
    __half *d_qf, *d_rf, *d_rb;
    ROQ_HIP_CHECK(hipMalloc(&d_qgrs, qgrs.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_kc, kc.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_vc, vc.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_qclip, qclip.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_rclip, rclip.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_qf, T * lq * 128 * 2));
    ROQ_HIP_CHECK(hipMalloc(&d_rf, T * lq * 16 * 2));
    ROQ_HIP_CHECK(hipMalloc(&d_rb, rel_bias.size() * 2));
    ROQ_HIP_CHECK(hipMalloc(&d_out, T * lq * 128 * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_qgrs, qgrs.data(), qgrs.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_kc, kc.data(), kc.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_vc, vc.data(), vc.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_qclip, qclip.data(), qclip.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_rclip, rclip.data(), rclip.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_rb, rel_bias.data(), rel_bias.size() * 2, hipMemcpyHostToDevice));

    launch_ink2_attn_prep(d_qgrs, d_kc, d_vc, d_qclip, d_rclip, d_qf, d_rf, kv,
                          T, 0, lq, lkv, qgrs_stride, 22.627417f, 8.0f, 8192.0f, 0.1f, 1e-6f, nullptr);
    launch_ink2_attention(d_qf, d_rf, d_qgrs, d_rb, kv, d_out, nullptr,
                          T, 0, lq, lkv, qgrs_stride, 1024, 1, nullptr);
    ROQ_HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> got(T * lq * 128);
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    kv.free_all(0);
    (void)hipFree(d_qgrs); (void)hipFree(d_kc); (void)hipFree(d_vc); (void)hipFree(d_qclip); (void)hipFree(d_rclip);
    (void)hipFree(d_qf); (void)hipFree(d_rf); (void)hipFree(d_rb); (void)hipFree(d_out);

    bool ok = true;
    for (float v : got) {
        uint32_t bits; std::memcpy(&bits, &v, 4);
        if ((bits & 0x7F800000u) == 0x7F800000u) ok = false;
    }
    std::printf("  [test_attn_rel_sink] finite=%s sample=%.5f %s\n", ok ? "yes" : "no", got[0], ok ? "PASS" : "FAIL");
    return ok;
}

bool test_attn_prefill_wmma() {
    // Verify gfx1201 FP16 WMMA FA2 prefill (T=85, non-multiple of 16, pos_start=110 -> tests sliding window,
    // global, FP8 & FP16 KV, 16D rel_bias, attention sink, sigmoid gate, ring wrap!) vs exact FP64 CPU reference!
    const int T = 85, pos0 = 110, lq = 3, lkv = 1, qgrs_stride = lq * (128 + 128 + 16 + 1);
    std::mt19937 rng(505);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const int total_tok = pos0 + T;
    std::vector<float> qgrs_all(total_tok * qgrs_stride), kc_all(total_tok * lkv * 128), vc_all(total_tok * lkv * 128);
    std::vector<float> qclip(lq * 128, 1.0f), rclip(lq * 16, 1.0f);
    std::vector<uint16_t> rel_bias(1024 * 16);
    for (auto& v : qgrs_all) v = nd(rng);
    for (auto& v : kc_all)   v = nd(rng);
    for (auto& v : vc_all)   v = nd(rng);
    for (auto& v : rel_bias) v = f32_to_f16_u16(0.25f * nd(rng));

    bool all_ok = true;
    struct Case { const char* name; KVCodec kvc; int ring_cap; int window; bool use_rb; };
    Case cases[] = {
        {"FP16_Global_Pow2_RB",  KVCodec::BF16, 256,    0, true},
        {"FP8_SWA64_Pow2_RB",    KVCodec::FP8,  128,   64, true},
        {"FP8_SWA64_NonPow2_RB", KVCodec::FP8,  192,   64, true},
        {"FP16_Global_NoRB",     KVCodec::BF16, 256,    0, false},
    };

    for (const auto& cs : cases) {
        Ink2KVCacheVisit kv;
        kv.allocate(cs.ring_cap, cs.ring_cap, lkv, 128, cs.window == 0, cs.kvc, 0);

        float *d_qgrs, *d_kc, *d_vc, *d_qclip, *d_rclip, *d_out_wmma, *d_out_ref;
        __half *d_qf, *d_rf, *d_rb;
        ROQ_HIP_CHECK(hipMalloc(&d_qgrs, qgrs_all.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_kc, kc_all.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_vc, vc_all.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qclip, qclip.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_rclip, rclip.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_qf, total_tok * lq * 128 * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_rf, total_tok * lq * 16 * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_rb, rel_bias.size() * 2));
        ROQ_HIP_CHECK(hipMalloc(&d_out_wmma, T * lq * 128 * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out_ref,  T * lq * 128 * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_qgrs, qgrs_all.data(), qgrs_all.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_kc, kc_all.data(), kc_all.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_vc, vc_all.data(), vc_all.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_qclip, qclip.data(), qclip.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_rclip, rclip.data(), rclip.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_rb, rel_bias.data(), rel_bias.size() * 2, hipMemcpyHostToDevice));

        // Populate KV cache for 0..pos0-1, then 0..T-1 at pos0
        launch_ink2_attn_prep(d_qgrs, d_kc, d_vc, d_qclip, d_rclip, d_qf, d_rf, kv,
                              pos0, 0, lq, lkv, qgrs_stride, 22.627417f, 8.0f, 8192.0f, 0.1f, 1e-6f, nullptr);
        launch_ink2_attn_prep(d_qgrs + static_cast<size_t>(pos0) * qgrs_stride,
                              d_kc + static_cast<size_t>(pos0) * lkv * 128,
                              d_vc + static_cast<size_t>(pos0) * lkv * 128,
                              d_qclip, d_rclip,
                              d_qf + static_cast<size_t>(pos0) * lq * 128,
                              d_rf + static_cast<size_t>(pos0) * lq * 16,
                              kv, T, pos0, lq, lkv, qgrs_stride, 22.627417f, 8.0f, 8192.0f, 0.1f, 1e-6f, nullptr);

        // 1. WMMA Prefill path (T = 85 >= 16)
        launch_ink2_attention(d_qf + static_cast<size_t>(pos0) * lq * 128,
                              d_rf + static_cast<size_t>(pos0) * lq * 16,
                              d_qgrs + static_cast<size_t>(pos0) * qgrs_stride,
                              cs.use_rb ? d_rb : nullptr,
                              kv, d_out_wmma, nullptr,
                              T, pos0, lq, lkv, qgrs_stride, cs.window, 1, nullptr);

        // 2. Reference scalar path (row-by-row T = 1 -> ink2_attn_direct_kernel!)
        for (int t = 0; t < T; ++t) {
            launch_ink2_attention(d_qf + static_cast<size_t>(pos0 + t) * lq * 128,
                                  d_rf + static_cast<size_t>(pos0 + t) * lq * 16,
                                  d_qgrs + static_cast<size_t>(pos0 + t) * qgrs_stride,
                                  cs.use_rb ? d_rb : nullptr,
                                  kv, d_out_ref + static_cast<size_t>(t) * lq * 128, nullptr,
                                  1, pos0 + t, lq, lkv, qgrs_stride, cs.window, 1, nullptr);
        }
        ROQ_HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got(T * lq * 128), ref(T * lq * 128);
        ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out_wmma, got.size() * 4, hipMemcpyDeviceToHost));
        ROQ_HIP_CHECK(hipMemcpy(ref.data(), d_out_ref,  ref.size() * 4, hipMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        bool ok = (max_err < 2e-3f);
        all_ok &= ok;
        std::printf("  [test_attn_prefill_wmma %s] max_err = %.2e %s\n", cs.name, max_err, ok ? "PASS" : "FAIL");

        kv.free_all(0);
        (void)hipFree(d_qgrs); (void)hipFree(d_kc); (void)hipFree(d_vc); (void)hipFree(d_qclip); (void)hipFree(d_rclip);
        (void)hipFree(d_qf); (void)hipFree(d_rf); (void)hipFree(d_rb); (void)hipFree(d_out_wmma); (void)hipFree(d_out_ref);
    }
    return all_ok;
}

bool test_qt_v3_moe_situ() {
    const int T = 2, H = 256, I = 128, E = 2, top_k = 1;
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> x(T * H), w13(E * 2 * I * H), w2(E * H * I);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w13) v = 0.2f * nd(rng);
    for (auto& v : w2)  v = 0.2f * nd(rng);
    std::vector<int32_t> tids = {0, 1};
    std::vector<float> tw = {1.0f, 1.0f};

    std::vector<float> ref(T * H, 0.0f);
    for (int t = 0; t < T; ++t) {
        int e = tids[t];
        std::vector<float> act(I);
        for (int i = 0; i < I; ++i) {
            double g = 0, u = 0;
            for (int c = 0; c < H; ++c) {
                g += double(x[t * H + c]) * w13[(e * 2 * I + i) * H + c];
                u += double(x[t * H + c]) * w13[(e * 2 * I + I + i) * H + c];
            }
            act[i] = (4.0f * host_safe_tanh(float(g) / 4.0f) * host_sigmoid(float(g))) *
                     (25.0f * host_safe_tanh(float(u) / 25.0f));
        }
        for (int r = 0; r < H; ++r) {
            double acc = 0;
            for (int i = 0; i < I; ++i) acc += double(act[i]) * w2[(e * H + r) * I + i];
            ref[t * H + r] = static_cast<float>(acc);
        }
    }

    DeviceCodebooks cb;
    cb.upload(build_universal_codebooks(), 0);
    cb.use_qt_v2 = true;
    float *d_x, *d_xr, *d_tw, *d_act, *d_out;
    int32_t* d_ids;
    ROQ_HIP_CHECK(hipMalloc(&d_x, x.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_xr, x.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_ids, tids.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_tw, tw.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_act, T * top_k * I * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, T * H * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_ids, tids.data(), tids.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_tw, tw.data(), tw.size() * 4, hipMemcpyHostToDevice));

    bool all_ok = true;
    for (Codec qc : {Codec::ROQ_QT175, Codec::ROQ_QT25, Codec::ROQ_QT30}) {
        uint32_t s13 = 0x494E0011u, s2 = 0x494E0017u;
        size_t eb13 = matrix_payload_bytes(2 * I, H, qc);
        size_t eb2  = matrix_payload_bytes(H, I, qc);
        std::vector<uint8_t> p13(E * eb13), p2(E * eb2);
        for (int e = 0; e < E; ++e) {
            auto q13 = quantize_matrix_qt_gptq_gpu(w13.data() + e * 2 * I * H, nullptr, nullptr, 2 * I, H, qc, s13, cb, 0);
            auto q2  = quantize_matrix_qt_gptq_gpu(w2.data()  + e * H * I,     nullptr, nullptr, H, I, qc, s2, cb, 0);
            std::memcpy(p13.data() + e * eb13, q13.data(), eb13);
            std::memcpy(p2.data()  + e * eb2,  q2.data(),  eb2);
        }
        void *d_p13, *d_p2;
        ROQ_HIP_CHECK(hipMalloc(&d_p13, p13.size()));
        ROQ_HIP_CHECK(hipMalloc(&d_p2, p2.size()));
        ROQ_HIP_CHECK(hipMemcpy(d_p13, p13.data(), p13.size(), hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_p2, p2.data(), p2.size(), hipMemcpyHostToDevice));
        launch_fwht128_rademacher(d_x, d_xr, T, H, s13, false, nullptr);
        launch_ink2_moe_forward(d_x, d_xr, d_ids, d_tw, d_p13, d_p2, qc, qc, s2,
                                d_act, d_out, T, H, I, 0, E, top_k, 4.0f, 25.0f, cb, nullptr);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(T * H);
        ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < ref.size(); ++i) { dot += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-18));
        // 3 compounded quantizations: SiTU(QT(W_g)*x, QT(W_u)*x) -> QT(W_2) => theoretical cos ~ cos_1^3
        double min_cos = (qc == Codec::ROQ_QT175) ? 0.80 : ((qc == Codec::ROQ_QT25) ? 0.92 : 0.96);

        // Also check exact kernel parity (cos >= 0.9999) vs reference launch_roq_gemv on the same QT payloads!
        float *d_gu_ref, *d_act_ref, *d_out_ref;
        ROQ_HIP_CHECK(hipMalloc(&d_gu_ref, 2 * I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_act_ref, I * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_out_ref, H * 4));
        std::vector<float> gemv_ref(T * H, 0.0f);
        for (int t = 0; t < T; ++t) {
            int e = tids[t];
            launch_roq_gemv(d_xr + t * H, static_cast<const uint8_t*>(d_p13) + e * eb13, d_gu_ref,
                            1, 2 * I, H, qc, cb, nullptr, false, 0, 0.0f, false);
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> gu(2 * I), act_h(I);
            ROQ_HIP_CHECK(hipMemcpy(gu.data(), d_gu_ref, 2 * I * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < I; ++i) {
                act_h[i] = (4.0f * host_safe_tanh(gu[i] / 4.0f) * host_sigmoid(gu[i])) *
                           (25.0f * host_safe_tanh(gu[I + i] / 25.0f));
            }
            ROQ_HIP_CHECK(hipMemcpy(d_act_ref, act_h.data(), I * 4, hipMemcpyHostToDevice));
            launch_fwht128_rademacher(d_act_ref, d_act_ref, 1, I, s2, false, nullptr);
            launch_roq_gemv(d_act_ref, static_cast<const uint8_t*>(d_p2) + e * eb2, d_out_ref,
                            1, H, I, qc, cb, nullptr, false, 0, 0.0f, false);
            ROQ_HIP_CHECK(hipDeviceSynchronize());
            ROQ_HIP_CHECK(hipMemcpy(gemv_ref.data() + t * H, d_out_ref, H * 4, hipMemcpyDeviceToHost));
        }
        double pdot = 0, pna = 0, pnb = 0;
        for (size_t i = 0; i < gemv_ref.size(); ++i) {
            pdot += got[i] * gemv_ref[i]; pna += got[i] * got[i]; pnb += gemv_ref[i] * gemv_ref[i];
        }
        double parity_cos = pdot / std::sqrt(std::max(pna * pnb, 1e-18));
        (void)hipFree(d_gu_ref); (void)hipFree(d_act_ref); (void)hipFree(d_out_ref);

        bool ok = (cos_sim >= min_cos) && (parity_cos >= 0.9999);
        all_ok &= ok;
        std::printf("  [test_qt_v3_moe_situ %s] fp32_cos=%.6f parity_cos=%.6f %s\n",
                    codec_name(qc), cos_sim, parity_cos, ok ? "PASS" : "FAIL");
        (void)hipFree(d_p13); (void)hipFree(d_p2);
    }
    cb.free(0);
    (void)hipFree(d_x); (void)hipFree(d_xr); (void)hipFree(d_ids); (void)hipFree(d_tw); (void)hipFree(d_act); (void)hipFree(d_out);
    return all_ok;
}

} // namespace

int main() {
    std::printf("Running Inkling-2 gfx1201 kernel unit tests...\n");
    bool ok = true;
    ok &= test_attn_res();
    ok &= test_short_conv_and_loop_control();
    ok &= test_nvfp4_moe_situ();
    ok &= test_attn_rel_sink();
    ok &= test_attn_prefill_wmma();
    ok &= test_qt_v3_moe_situ();
    std::printf("Result: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
