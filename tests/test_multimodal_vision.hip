// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/hip_utils.h"
#include "roq/multimodal_vision.h"
#include "roq/tokenizer.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

using namespace roq;

namespace {

void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float tol = 1e-4f) {
    if (got.size() != ref.size()) {
        fprintf(stderr, "[FAIL] %s: size mismatch got=%zu ref=%zu\n", name, got.size(), ref.size());
        std::exit(1);
    }
    float max_err = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &got[i], 4);
        if ((bits & 0x7F800000u) == 0x7F800000u) {
            fprintf(stderr, "[FAIL] %s: non-finite at %zu\n", name, i);
            std::exit(1);
        }
        float e = std::fabs(got[i] - ref[i]);
        if (e > max_err) { max_err = e; worst = i; }
    }
    if (max_err > tol) {
        fprintf(stderr, "[FAIL] %s: max_err=%.6g > tol=%.6g at idx=%zu (got=%.6f ref=%.6f)\n",
                name, max_err, tol, worst, got[worst], ref[worst]);
        std::exit(1);
    }
    printf("[PASS] %-44s max_err=%.2e\n", name, max_err);
}

void test_patch_extract_and_temporal() {
    // 1. Temporal=1 CLIP norm (Pixtral)
    const int H = 28, W = 28, p = 14, gh = 2, gw = 2;
    std::vector<uint8_t> rgb(H * W * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37 + 13) & 255);
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float istd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f};

    std::vector<float> ref(gh * gw * 3 * p * p);
    for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
            int pi = r * gw + c;
            for (int ch = 0; ch < 3; ++ch) {
                for (int py = 0; py < p; ++py) {
                    for (int px = 0; px < p; ++px) {
                        uint8_t v = rgb[((r * p + py) * W + (c * p + px)) * 3 + ch];
                        ref[pi * (3 * p * p) + ch * (p * p) + py * p + px] = (v / 255.0f - mean[ch]) * istd[ch];
                    }
                }
            }
        }
    }

    uint8_t* d_rgb = nullptr;
    float* d_out = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_rgb, rgb.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_rgb, rgb.data(), rgb.size(), hipMemcpyHostToDevice));
    launch_mm_extract_patches_chw(d_rgb, d_out, 1, 1, H, W, gh, gw, p, 1,
                                  mean[0], mean[1], mean[2], istd[0], istd[1], istd[2], 0);
    std::vector<float> got(ref.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    check_close("patch_extract_chw (temporal=1 CLIP)", got, ref, 1e-5f);
    ROQ_HIP_CHECK(hipFree(d_rgb));
    ROQ_HIP_CHECK(hipFree(d_out));

    // 2. Temporal=2 video (3 frames -> T_grid=2, last frame duplicated!)
    const int num_frames = 3, T_grid = 2;
    std::vector<uint8_t> vrgb(num_frames * H * W * 3);
    for (size_t i = 0; i < vrgb.size(); ++i) vrgb[i] = static_cast<uint8_t>((i * 53 + 7) & 255);
    std::vector<float> vref(T_grid * gh * gw * 2 * 3 * p * p);
    for (int t = 0; t < T_grid; ++t) {
        for (int r = 0; r < gh; ++r) {
            for (int c = 0; c < gw; ++c) {
                int pi = (t * gh + r) * gw + c;
                for (int dt = 0; dt < 2; ++dt) {
                    int f = std::min(t * 2 + dt, num_frames - 1);
                    for (int ch = 0; ch < 3; ++ch) {
                        for (int py = 0; py < p; ++py) {
                            for (int px = 0; px < p; ++px) {
                                uint8_t v = vrgb[(f * H * W + (r * p + py) * W + (c * p + px)) * 3 + ch];
                                vref[pi * (2 * 3 * p * p) + dt * (3 * p * p) + ch * (p * p) + py * p + px] =
                                    (v / 255.0f - 0.5f) * 2.0f;
                            }
                        }
                    }
                }
            }
        }
    }
    ROQ_HIP_CHECK(hipMalloc(&d_rgb, vrgb.size()));
    ROQ_HIP_CHECK(hipMalloc(&d_out, vref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_rgb, vrgb.data(), vrgb.size(), hipMemcpyHostToDevice));
    launch_mm_extract_patches_chw(d_rgb, d_out, num_frames, T_grid, H, W, gh, gw, p, 2,
                                  0.5f, 0.5f, 0.5f, 2.0f, 2.0f, 2.0f, 0);
    std::vector<float> vgot(vref.size());
    ROQ_HIP_CHECK(hipMemcpy(vgot.data(), d_out, vgot.size() * 4, hipMemcpyDeviceToHost));
    check_close("patch_extract_chw (temporal=2 video)", vgot, vref, 1e-5f);
    ROQ_HIP_CHECK(hipFree(d_rgb));
    ROQ_HIP_CHECK(hipFree(d_out));
}

void test_mg_bilinear_pos_embed() {
    const int side = 4, D = 16, T_grid = 2, gh = 6, gw = 4; // non-square + multi-frame!
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> table(side * side * D);
    for (auto& x : table) x = dist(rng);
    std::vector<float> hidden(T_grid * gh * gw * D);
    for (auto& x : hidden) x = dist(rng);

    std::vector<float> ref = hidden;
    for (int t = 0; t < T_grid; ++t) {
        for (int h = 0; h < gh; ++h) {
            for (int w = 0; w < gw; ++w) {
                int pi = (t * gh + h) * gw + w;
                float yf = (w + 0.5f) * (static_cast<float>(side) / gw) - 0.5f;
                float xf = (h + 0.5f) * (static_cast<float>(side) / gh) - 0.5f;
                int y0 = static_cast<int>(std::floor(yf)), y1 = y0 + 1;
                int x0 = static_cast<int>(std::floor(xf)), x1 = x0 + 1;
                float wy = yf - y0, wx = xf - x0;
                float ws[4] = {(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx};
                int ys[4] = {y0, y0, y1, y1}, xs[4] = {x0, x1, x0, x1};
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        if (ys[k] >= 0 && ys[k] < side && xs[k] >= 0 && xs[k] < side) {
                            acc += ws[k] * table[(ys[k] * side + xs[k]) * D + d];
                        }
                    }
                    ref[pi * D + d] += acc;
                }
            }
        }
    }

    float *d_h = nullptr, *d_tab = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_h, hidden.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_tab, table.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_h, hidden.data(), hidden.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(d_tab, table.data(), table.size() * 4, hipMemcpyHostToDevice));
    launch_mm_pos_embed_bilinear_mg(d_h, d_tab, T_grid, gh, gw, side, D, 0);
    std::vector<float> got(hidden.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_h, got.size() * 4, hipMemcpyDeviceToHost));
    check_close("mg_pos_embed_bilinear (non-sq align=F)", got, ref, 1e-5f);
    ROQ_HIP_CHECK(hipFree(d_h));
    ROQ_HIP_CHECK(hipFree(d_tab));
}

void test_2d_rope_and_flash_attn(VisionRopeMode mode, const char* label,
                                 int T_grid, int gh, int gw, int nh, int hd, int win_size, bool packed) {
    const int hw = gh * gw;
    const int N_p = T_grid * hw;
    const int D = nh * hd;
    const float theta = 10000.0f;

    std::mt19937 rng(42 + static_cast<int>(mode) * 17 + win_size);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> hq(N_p * D), hk(N_p * D), hv(N_p * D);
    std::vector<float> bq(D), bk(D), bv(D);
    for (auto& x : hq) x = dist(rng);
    for (auto& x : hk) x = dist(rng);
    for (auto& x : hv) x = dist(rng);
    for (auto& x : bq) x = dist(rng);
    for (auto& x : bk) x = dist(rng);
    for (auto& x : bv) x = dist(rng);

    std::vector<float> hqkv, bqkv;
    if (packed) {
        hqkv.resize(N_p * 3 * D);
        bqkv.resize(3 * D);
        for (int p = 0; p < N_p; ++p) {
            std::copy_n(hq.data() + p * D, D, hqkv.data() + p * 3 * D);
            std::copy_n(hk.data() + p * D, D, hqkv.data() + p * 3 * D + D);
            std::copy_n(hv.data() + p * D, D, hqkv.data() + p * 3 * D + 2 * D);
        }
        std::copy_n(bq.data(), D, bqkv.data());
        std::copy_n(bk.data(), D, bqkv.data() + D);
        std::copy_n(bv.data(), D, bqkv.data() + 2 * D);
    }

    // Exact CPU reference for 2D RoPE + Full/Window Flash Attention
    std::vector<float> rq(nh * N_p * hd), rk(nh * N_p * hd), rv(nh * N_p * hd);
    const int half = hd / 2, quarter = half / 2;
    for (int p = 0; p < N_p; ++p) {
        int rem = p % hw, row = rem / gw, col = rem % gw;
        for (int h = 0; h < nh; ++h) {
            const bool interleaved = (mode == VisionRopeMode::PIXTRAL);
            for (int d = 0; d < half; ++d) {
                int i0 = h * hd + (interleaved ? (2 * d) : d);
                int i1 = interleaved ? (i0 + 1) : (i0 + half);
                float q0 = hq[p * D + i0] + bq[i0], q1 = hq[p * D + i1] + bq[i1];
                float k0 = hk[p * D + i0] + bk[i0], k1 = hk[p * D + i1] + bk[i1];
                float v0 = hv[p * D + i0] + bv[i0], v1 = hv[p * D + i1] + bv[i1];
                float angle = 0.0f;
                if (mode == VisionRopeMode::PIXTRAL) {
                    int fk = (d < quarter) ? (2 * d) : (2 * (d - quarter) + 1);
                    float pos = (d < quarter) ? float(row) : float(col);
                    angle = pos / std::pow(theta, float(2 * fk) / float(hd));
                } else if (mode == VisionRopeMode::MUSE_GLIMMER) {
                    int j = (d < quarter) ? d : (d - quarter);
                    float pos = (d < quarter) ? float(col + 1) : float(row + 1);
                    angle = pos / std::pow(theta, float(2 * j) / float(half));
                } else {
                    int j = (d < quarter) ? d : (d - quarter);
                    float pos = (d < quarter) ? float(row) : float(col);
                    angle = pos / std::pow(theta, float(2 * j) / float(half));
                }
                float cs = std::cos(angle), sn = std::sin(angle);
                size_t off = (size_t(h) * N_p + p) * hd;
                int o0 = interleaved ? (2 * d) : d;
                int o1 = interleaved ? (2 * d + 1) : (d + half);
                rq[off + o0] = q0 * cs - q1 * sn;
                rq[off + o1] = q1 * cs + q0 * sn;
                rk[off + o0] = k0 * cs - k1 * sn;
                rk[off + o1] = k1 * cs + k0 * sn;
                rv[off + o0] = v0;
                rv[off + o1] = v1;
            }
        }
    }

    std::vector<float> ref_out(N_p * D, 0.0f);
    float scale = 1.0f / std::sqrt(float(hd));
    for (int h = 0; h < nh; ++h) {
        size_t hb = size_t(h) * N_p * hd;
        for (int qp = 0; qp < N_p; ++qp) {
            int qt = qp / hw, qrem = qp % hw, qr = qrem / gw, qc = qrem % gw;
            int rb = 0, re = gh, cb = 0, ce = gw;
            if (win_size > 0) {
                rb = (qr / win_size) * win_size; re = std::min(rb + win_size, gh);
                cb = (qc / win_size) * win_size; ce = std::min(cb + win_size, gw);
            }
            std::vector<int> keys;
            std::vector<double> scores;
            double mx = -1e30;
            for (int kr = rb; kr < re; ++kr) {
                for (int kc = cb; kc < ce; ++kc) {
                    int kp = qt * hw + kr * gw + kc;
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += double(rq[hb + qp * hd + d]) * rk[hb + kp * hd + d];
                    dot *= scale;
                    mx = std::max(mx, dot);
                    keys.push_back(kp);
                    scores.push_back(dot);
                }
            }
            double lsum = 0.0;
            for (auto& s : scores) { s = std::exp(s - mx); lsum += s; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < keys.size(); ++i) acc += (scores[i] / lsum) * rv[hb + keys[i] * hd + d];
                ref_out[qp * D + h * hd + d] = static_cast<float>(acc);
            }
        }
    }

    float *d_in0 = nullptr, *d_in1 = nullptr, *d_in2 = nullptr;
    float *d_b0 = nullptr, *d_b1 = nullptr, *d_b2 = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    if (packed) {
        ROQ_HIP_CHECK(hipMalloc(&d_in0, hqkv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b0, bqkv.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_in0, hqkv.data(), hqkv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_b0, bqkv.data(), bqkv.size() * 4, hipMemcpyHostToDevice));
    } else {
        ROQ_HIP_CHECK(hipMalloc(&d_in0, hq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_in1, hk.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_in2, hv.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b0, bq.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b1, bk.size() * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b2, bv.size() * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_in0, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_in1, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_in2, hv.data(), hv.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_b0, bq.data(), bq.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_b1, bk.data(), bk.size() * 4, hipMemcpyHostToDevice));
        ROQ_HIP_CHECK(hipMemcpy(d_b2, bv.data(), bv.size() * 4, hipMemcpyHostToDevice));
    }
    ROQ_HIP_CHECK(hipMalloc(&d_q, rq.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_k, rk.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_v, rv.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref_out.size() * 4));

    launch_mm_2d_rope_qkv(d_in0, d_in1, d_in2, d_b0, d_b1, d_b2,
                          d_q, d_k, d_v, T_grid, gh, gw, nh, hd, theta, mode, 0);
    launch_mm_flash_attn(d_q, d_k, d_v, d_out, T_grid, gh, gw, nh, hd, win_size, 0);

    std::vector<float> got(ref_out.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    const bool uses_wmma = (hd <= 128) && ((win_size <= 0 && hw >= 32) || (win_size > 0 && win_size * win_size >= 32));
    check_close(label, got, ref_out, uses_wmma ? 5e-3f : 5e-5f);

    (void)hipFree(d_in0); (void)hipFree(d_in1); (void)hipFree(d_in2);
    (void)hipFree(d_b0); (void)hipFree(d_b1); (void)hipFree(d_b2);
    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_out);
}

void test_spatial_unfold_and_span_and_scatter() {
    // 1. Channel-outer unfold with r=3 and non-divisible (5x7 -> padded to 6x9 -> mh=2, mw=3)
    const int gh = 5, gw = 7, D = 16, r = 3, mh = 2, mw = 3;
    std::vector<float> in(gh * gw * D);
    for (size_t i = 0; i < in.size(); ++i) in[i] = float((i % 97) - 48) * 0.1f;

    std::vector<float> ref(mh * mw * D * r * r, 0.0f);
    for (int br = 0; br < mh; ++br) {
        for (int bc = 0; bc < mw; ++bc) {
            int ot = br * mw + bc;
            for (int d = 0; d < D; ++d) {
                for (int dy = 0; dy < r; ++dy) {
                    for (int dx = 0; dx < r; ++dx) {
                        int ih = br * r + dy, iw = bc * r + dx;
                        if (ih < gh && iw < gw) {
                            ref[ot * (D * r * r) + d * (r * r) + dy * r + dx] = in[(ih * gw + iw) * D + d];
                        }
                    }
                }
            }
        }
    }
    float *d_in = nullptr, *d_out = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&d_in, in.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&d_out, ref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(d_in, in.data(), in.size() * 4, hipMemcpyHostToDevice));
    launch_mm_spatial_unfold(d_in, d_out, 1, gh, gw, D, r, 0);
    std::vector<float> got(ref.size());
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    check_close("spatial_unfold (r=3 zero-pad 5x7->2x3)", got, ref, 1e-6f);
    ROQ_HIP_CHECK(hipFree(d_in));
    ROQ_HIP_CHECK(hipFree(d_out));

    // 2. DeepSeek-V4.1 visual span builder
    const int H = 32, span_len = 1 + mh * (mw + 1) + 1;
    std::vector<float> feat(mh * mw * H), s_st(H, 1.5f), s_nl(H, -2.5f), s_en(H, 3.5f);
    for (size_t i = 0; i < feat.size(); ++i) feat[i] = float(i) * 0.01f;
    std::vector<float> sref(span_len * H);
    std::copy_n(s_st.data(), H, sref.data());
    int cursor = 1;
    for (int rr = 0; rr < mh; ++rr) {
        for (int cc = 0; cc < mw; ++cc) {
            std::copy_n(feat.data() + (rr * mw + cc) * H, H, sref.data() + cursor * H);
            ++cursor;
        }
        std::copy_n(s_nl.data(), H, sref.data() + cursor * H);
        ++cursor;
    }
    std::copy_n(s_en.data(), H, sref.data() + cursor * H);

    float *df = nullptr, *ds = nullptr, *dn = nullptr, *de = nullptr, *dsp = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&df, feat.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&ds, H * 4));
    ROQ_HIP_CHECK(hipMalloc(&dn, H * 4));
    ROQ_HIP_CHECK(hipMalloc(&de, H * 4));
    ROQ_HIP_CHECK(hipMalloc(&dsp, sref.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(df, feat.data(), feat.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(ds, s_st.data(), H * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(dn, s_nl.data(), H * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(de, s_en.data(), H * 4, hipMemcpyHostToDevice));
    launch_mm_dsv4_build_span(df, ds, dn, de, dsp, mh, mw, H, 0);
    std::vector<float> sgot(sref.size());
    ROQ_HIP_CHECK(hipMemcpy(sgot.data(), dsp, sgot.size() * 4, hipMemcpyDeviceToHost));
    check_close("dsv4_build_span (start+rows+nl+end)", sgot, sref, 1e-6f);

    // 3. Multi-stream scatter (streams=3 for Mistral-5 Wide Residual)
    const int T = 12, streams = 3;
    std::vector<float> dst(T * streams * H, -1.0f);
    std::vector<int32_t> idx = {2, 5, 9};
    std::vector<float> vis(3 * H);
    for (size_t i = 0; i < vis.size(); ++i) vis[i] = float(i) + 10.0f;
    std::vector<float> dref = dst;
    for (int v = 0; v < 3; ++v) {
        for (int s = 0; s < streams; ++s) {
            std::copy_n(vis.data() + v * H, H, dref.data() + (idx[v] * streams + s) * H);
        }
    }
    float *ddst = nullptr, *dvis = nullptr;
    int32_t *didx = nullptr;
    ROQ_HIP_CHECK(hipMalloc(&ddst, dst.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&dvis, vis.size() * 4));
    ROQ_HIP_CHECK(hipMalloc(&didx, idx.size() * 4));
    ROQ_HIP_CHECK(hipMemcpy(ddst, dst.data(), dst.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(dvis, vis.data(), vis.size() * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipMemcpy(didx, idx.data(), idx.size() * 4, hipMemcpyHostToDevice));
    launch_mm_scatter_embeds(ddst, dvis, didx, 3, H, streams, 0);
    std::vector<float> dgot(dst.size());
    ROQ_HIP_CHECK(hipMemcpy(dgot.data(), ddst, dgot.size() * 4, hipMemcpyDeviceToHost));
    check_close("scatter_embeds (3 wide residual streams)", dgot, dref, 1e-6f);

    (void)hipFree(df); (void)hipFree(ds); (void)hipFree(dn); (void)hipFree(de); (void)hipFree(dsp);
    (void)hipFree(ddst); (void)hipFree(dvis); (void)hipFree(didx);
}

void test_tokenizer_placeholders() {
    auto check_tok = [](const std::string& path, const std::string& msg, int32_t expect_id, const char* name) {
        if (!std::filesystem::exists(path)) return;
        auto tok = TokenizerRegistry::open(path);
        if (!tok) { fprintf(stderr, "[FAIL] Could not open tokenizer %s\n", path.c_str()); std::exit(1); }
        auto ids = tok->apply_chat_template({{"user", msg}}, true, false);
        bool found = false;
        for (int32_t id : ids) if (id == expect_id) { found = true; break; }
        if (!found) {
            fprintf(stderr, "[FAIL] %s: expected placeholder token id %d not found!\n", name, expect_id);
            std::exit(1);
        }
        printf("[PASS] %-44s id=%d preserved\n", name, expect_id);
    };
    check_tok("/mnt/models/NemoChonk-Nano-95B-A7B-Uncensored", "[IMG]What is in this photo?", 10, "Tekken [IMG] placeholder");
    check_tok("/mnt/models/Muse-Glimmer-1.5-30B", "<|patch|>Describe this image.", 200092, "Muse-Glimmer <|patch|> placeholder");
    check_tok("/mnt/models/Muse-Glimmer-1.5-30B", "<|video|>Describe this video.", 200091, "Muse-Glimmer <|video|> placeholder");
    check_tok("/mnt/models/DeepSeek-V4.1-Flash-1214", "<｜deepseek_image｜>Describe this.", 129264, "DeepSeek-V4.1 <｜deepseek_image｜> placeholder");
}

} // namespace

int main() {
    printf("=== ROQ Multimodal Vision Kernel & Tokenizer Unit Tests (AMD gfx1201) ===\n");
    test_patch_extract_and_temporal();
    test_mg_bilinear_pos_embed();
    test_2d_rope_and_flash_attn(VisionRopeMode::PIXTRAL,      "Pixtral 2D RoPE + Full Flash Attn (hd=128)", 1, 6, 8, 4, 128, 0, false);
    test_2d_rope_and_flash_attn(VisionRopeMode::MUSE_GLIMMER, "MuseGlimmer 2D RoPE + Win-2 Attn (hd=96)",   2, 5, 5, 4,  96, 2, false);
    test_2d_rope_and_flash_attn(VisionRopeMode::MUSE_GLIMMER, "MuseGlimmer WMMA Win-8 Partial (hd=112)",    1, 10, 10, 2, 112, 8, false);
    test_2d_rope_and_flash_attn(VisionRopeMode::MUSE_GLIMMER, "MuseGlimmer 2D RoPE + Full Video (hd=96)",   2, 4, 4, 4,  96, 0, false);
    test_2d_rope_and_flash_attn(VisionRopeMode::DEEPSEEK_V41, "DeepSeekV4.1 Packed QKV + 2D RoPE (hd=64)",  1, 6, 6, 4,  64, 0, true);
    test_spatial_unfold_and_span_and_scatter();
    test_tokenizer_placeholders();
    printf("ALL MULTIMODAL VISION UNIT TESTS PASSED!\n");
    return 0;
}
