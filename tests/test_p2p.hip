// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace roq;

int main() {
    verify_gfx1201_devices(2);
    DualR9700Comm comm;
    comm.init(1 << 16);
    printf("=== Dual-R9700 P2P All-Reduce Verification (p2p_direct=%d) ===\n", comm.p2p_direct ? 1 : 0);

    const int N = 2048; // Exact Qwen4 decode hidden_size (8 KB FP32!)
    float *d0 = nullptr, *d1 = nullptr;
    hipStream_t s0, s1;
    ROQ_HIP_CHECK(hipSetDevice(0));
    ROQ_HIP_CHECK(hipMalloc(&d0, N * sizeof(float)));
    ROQ_HIP_CHECK(hipStreamCreate(&s0));

    ROQ_HIP_CHECK(hipSetDevice(1));
    ROQ_HIP_CHECK(hipMalloc(&d1, N * sizeof(float)));
    ROQ_HIP_CHECK(hipStreamCreate(&s1));

    std::vector<float> h0(N), h1(N), out0(N), out1(N);
    for (int i = 0; i < N; ++i) { h0[i] = static_cast<float>(i) * 0.25f; h1[i] = 100.0f - static_cast<float>(i) * 0.125f; }

    ROQ_HIP_CHECK(hipSetDevice(0));
    ROQ_HIP_CHECK(hipMemcpy(d0, h0.data(), N * 4, hipMemcpyHostToDevice));
    ROQ_HIP_CHECK(hipSetDevice(1));
    ROQ_HIP_CHECK(hipMemcpy(d1, h1.data(), N * 4, hipMemcpyHostToDevice));

    // Correctness test
    ROQ_HIP_CHECK(hipSetDevice(0));
    comm.allreduce_sum(0, d0, N, s0);
    ROQ_HIP_CHECK(hipSetDevice(1));
    comm.allreduce_sum(1, d1, N, s1);

    ROQ_HIP_CHECK(hipSetDevice(0));
    ROQ_HIP_CHECK(hipStreamSynchronize(s0));
    ROQ_HIP_CHECK(hipMemcpy(out0.data(), d0, N * 4, hipMemcpyDeviceToHost));
    ROQ_HIP_CHECK(hipSetDevice(1));
    ROQ_HIP_CHECK(hipStreamSynchronize(s1));
    ROQ_HIP_CHECK(hipMemcpy(out1.data(), d1, N * 4, hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        float ref = h0[i] + h1[i];
        max_err = std::max(max_err, std::fabs(out0[i] - ref));
        max_err = std::max(max_err, std::fabs(out1[i] - ref));
    }
    printf("[%s] All-Reduce [2048] FP32 max_err = %.2e\n", (max_err < 1e-5f) ? "PASS" : "FAIL", max_err);
    if (max_err >= 1e-5f) return 1;

    // Latency benchmark (1000 back-to-back all-reduces simulating 12.5 full tokens!)
    constexpr int ITERS = 1000;
    // Warmup
    for (int it = 0; it < 50; ++it) {
        ROQ_HIP_CHECK(hipSetDevice(0)); comm.allreduce_sum(0, d0, N, s0);
        ROQ_HIP_CHECK(hipSetDevice(1)); comm.allreduce_sum(1, d1, N, s1);
    }
    ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipStreamSynchronize(s0));
    ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipStreamSynchronize(s1));

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        ROQ_HIP_CHECK(hipSetDevice(0)); comm.allreduce_sum(0, d0, N, s0);
        ROQ_HIP_CHECK(hipSetDevice(1)); comm.allreduce_sum(1, d1, N, s1);
    }
    ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipStreamSynchronize(s0));
    ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipStreamSynchronize(s1));
    auto t1 = std::chrono::high_resolution_clock::now();

    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
    printf("[PERF] Dual-R9700 All-Reduce [2048 FP32 = 8 KB]: %.2f us / call (80 calls/tok = %.3f ms/tok)\n",
           us, us * 80.0 / 1000.0);

    // Large-path system-scope P2P verification (BF16 push/add, FP32 push/add, and fused MG postnorm+prenorm)
    {
        const int T_mg = 64, H_mg = 6656; // 425,984 elems (> 16384, count % 8 == 0)
        const int L_n  = T_mg * H_mg;
        DualR9700Comm lcomm;
        lcomm.init(L_n);

        auto rbf16 = [](float x) {
            uint32_t b; std::memcpy(&b, &x, 4);
            b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
            float o; std::memcpy(&o, &b, 4); return o;
        };

        // 1. Large BF16 path (allreduce_sum, count % 8 == 0, 100 iterations)
        {
            float *ld0 = nullptr, *ld1 = nullptr;
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipMalloc(&ld0, L_n * sizeof(float)));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipMalloc(&ld1, L_n * sizeof(float)));
            std::vector<float> a0(L_n), a1(L_n), r0(L_n), r1(L_n);
            for (int i = 0; i < L_n; ++i) {
                a0[i] = rbf16(static_cast<float>((i * 13) % 257 - 128) * 0.03125f);
                a1[i] = rbf16(static_cast<float>((i * 29) % 251 - 125) * 0.03125f);
            }
            for (int it = 0; it < 20; ++it) {
                ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipMemcpyAsync(ld0, a0.data(), L_n * 4, hipMemcpyHostToDevice, s0));
                ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipMemcpyAsync(ld1, a1.data(), L_n * 4, hipMemcpyHostToDevice, s1));
                ROQ_HIP_CHECK(hipSetDevice(0)); lcomm.allreduce_sum(0, ld0, L_n, s0);
                ROQ_HIP_CHECK(hipSetDevice(1)); lcomm.allreduce_sum(1, ld1, L_n, s1);
            }
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipStreamSynchronize(s0));
            ROQ_HIP_CHECK(hipMemcpy(r0.data(), ld0, L_n * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipStreamSynchronize(s1));
            ROQ_HIP_CHECK(hipMemcpy(r1.data(), ld1, L_n * 4, hipMemcpyDeviceToHost));
            float lerr = 0.0f;
            for (int i = 0; i < L_n; ++i) {
                float ref = a0[i] + a1[i];
                lerr = std::max(lerr, std::fabs(r0[i] - ref));
                lerr = std::max(lerr, std::fabs(r1[i] - ref));
            }
            printf("[%s] Large P2P BF16 All-Reduce [%d elems, 20 iters] max_err = %.2e\n",
                   (lerr < 1e-4f) ? "PASS" : "FAIL", L_n, lerr);
            ROQ_HIP_CHECK(hipSetDevice(0)); (void)hipFree(ld0);
            ROQ_HIP_CHECK(hipSetDevice(1)); (void)hipFree(ld1);
            if (lerr >= 1e-4f) { lcomm.destroy(); return 1; }
        }

        // 2. Large FP32 path (allreduce_sum, count % 4 == 2)
        {
            const int F_n = 32770; // > 16384, (F_n & 3) == 2 -> p2p_large_push_fp32_kernel
            float *fd0 = nullptr, *fd1 = nullptr;
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipMalloc(&fd0, F_n * sizeof(float)));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipMalloc(&fd1, F_n * sizeof(float)));
            std::vector<float> a0(F_n), a1(F_n), r0(F_n), r1(F_n);
            for (int i = 0; i < F_n; ++i) { a0[i] = static_cast<float>(i % 97) * 0.125f; a1[i] = -static_cast<float>(i % 89) * 0.25f; }
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipMemcpy(fd0, a0.data(), F_n * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipMemcpy(fd1, a1.data(), F_n * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipSetDevice(0)); lcomm.allreduce_sum(0, fd0, F_n, s0);
            ROQ_HIP_CHECK(hipSetDevice(1)); lcomm.allreduce_sum(1, fd1, F_n, s1);
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipStreamSynchronize(s0));
            ROQ_HIP_CHECK(hipMemcpy(r0.data(), fd0, F_n * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipStreamSynchronize(s1));
            ROQ_HIP_CHECK(hipMemcpy(r1.data(), fd1, F_n * 4, hipMemcpyDeviceToHost));
            float ferr = 0.0f;
            for (int i = 0; i < F_n; ++i) {
                float ref = a0[i] + a1[i];
                ferr = std::max(ferr, std::fabs(r0[i] - ref));
                ferr = std::max(ferr, std::fabs(r1[i] - ref));
            }
            printf("[%s] Large P2P FP32 All-Reduce [%d elems] max_err = %.2e\n",
                   (ferr == 0.0f) ? "PASS" : "FAIL", F_n, ferr);
            ROQ_HIP_CHECK(hipSetDevice(0)); (void)hipFree(fd0);
            ROQ_HIP_CHECK(hipSetDevice(1)); (void)hipFree(fd1);
            if (ferr != 0.0f) { lcomm.destroy(); return 1; }
        }

        // 3. Fused MG PostNorm + Add + PreNorm large path (T=64, H=6656, 30 back-to-back iters -> bit-exact rank0 == rank1!)
        {
            float *res0 = nullptr, *res1 = nullptr, *sub0 = nullptr, *sub1 = nullptr;
            float *pw0 = nullptr, *pw1 = nullptr, *nw0 = nullptr, *nw1 = nullptr, *no0 = nullptr, *no1 = nullptr;
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMalloc(&res0, L_n * 4)); ROQ_HIP_CHECK(hipMalloc(&sub0, L_n * 4));
            ROQ_HIP_CHECK(hipMalloc(&pw0, H_mg * 4)); ROQ_HIP_CHECK(hipMalloc(&nw0, H_mg * 4)); ROQ_HIP_CHECK(hipMalloc(&no0, L_n * 4));
            ROQ_HIP_CHECK(hipSetDevice(1));
            ROQ_HIP_CHECK(hipMalloc(&res1, L_n * 4)); ROQ_HIP_CHECK(hipMalloc(&sub1, L_n * 4));
            ROQ_HIP_CHECK(hipMalloc(&pw1, H_mg * 4)); ROQ_HIP_CHECK(hipMalloc(&nw1, H_mg * 4)); ROQ_HIP_CHECK(hipMalloc(&no1, L_n * 4));

            std::vector<float> hres(L_n), hsub0(L_n), hsub1(L_n), hpw(H_mg), hnw(H_mg);
            for (int i = 0; i < L_n; ++i) {
                hres[i]  = rbf16(static_cast<float>((i * 7) % 127 - 63) * 0.03125f);
                hsub0[i] = rbf16(static_cast<float>((i * 11) % 131 - 65) * 0.015625f);
                hsub1[i] = rbf16(static_cast<float>((i * 19) % 137 - 68) * 0.015625f);
            }
            for (int i = 0; i < H_mg; ++i) { hpw[i] = rbf16(0.05f); hnw[i] = rbf16(-0.03f); }
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpy(res0, hres.data(), L_n * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(sub0, hsub0.data(), L_n * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(pw0, hpw.data(), H_mg * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(nw0, hnw.data(), H_mg * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipSetDevice(1));
            ROQ_HIP_CHECK(hipMemcpy(res1, hres.data(), L_n * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(sub1, hsub1.data(), L_n * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(pw1, hpw.data(), H_mg * 4, hipMemcpyHostToDevice));
            ROQ_HIP_CHECK(hipMemcpy(nw1, hnw.data(), H_mg * 4, hipMemcpyHostToDevice));

            for (int it = 0; it < 30; ++it) {
                ROQ_HIP_CHECK(hipSetDevice(0));
                lcomm.allreduce_sum_mg_postnorm_prenorm(0, res0, sub0, pw0, 1e-8f, nw0, 1e-5f, no0, H_mg, s0, T_mg);
                ROQ_HIP_CHECK(hipSetDevice(1));
                lcomm.allreduce_sum_mg_postnorm_prenorm(1, res1, sub1, pw1, 1e-8f, nw1, 1e-5f, no1, H_mg, s1, T_mg);
            }
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipStreamSynchronize(s0));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipStreamSynchronize(s1));

            std::vector<float> gr0(L_n), gr1(L_n), gn0(L_n), gn1(L_n);
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpy(gr0.data(), res0, L_n * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(gn0.data(), no0,  L_n * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipSetDevice(1));
            ROQ_HIP_CHECK(hipMemcpy(gr1.data(), res1, L_n * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(gn1.data(), no1,  L_n * 4, hipMemcpyDeviceToHost));

            float derr = 0.0f;
            for (int i = 0; i < L_n; ++i) {
                derr = std::max(derr, std::fabs(gr0[i] - gr1[i]));
                derr = std::max(derr, std::fabs(gn0[i] - gn1[i]));
            }
            printf("[%s] Large P2P MG PostNorm+PreNorm [T=%d, H=%d, 30 iters] rank0-vs-rank1 max_err = %.2e\n",
                   (derr == 0.0f) ? "PASS" : "FAIL", T_mg, H_mg, derr);
            ROQ_HIP_CHECK(hipSetDevice(0)); (void)hipFree(res0); (void)hipFree(sub0); (void)hipFree(pw0); (void)hipFree(nw0); (void)hipFree(no0);
            ROQ_HIP_CHECK(hipSetDevice(1)); (void)hipFree(res1); (void)hipFree(sub1); (void)hipFree(pw1); (void)hipFree(nw1); (void)hipFree(no1);
            if (derr != 0.0f) { lcomm.destroy(); return 1; }
        }

        // Concurrent dual-stream TP=2 overlap regression test (exercises high-prio comm_stream +
        // bounded-CU pb=2, rb=16 under concurrent main-stream BF16 GEMM WGP contention; specifically
        // guards against the WGP cross-CU LDS WAR hazard on s_rstd1/s_wave[0] at L2-hot T=128!).
        {
            const int T_ov = 128, H_ov = 6656, K_ov = 1024;
            const int N_ov = T_ov * H_ov;
            float *res[2]{}, *sub[2]{}, *pw[2]{}, *nw[2]{}, *no[2]{}, *gemm_in[2]{}, *gemm_out[2]{};
            uint16_t* gemm_w[2]{};
            hipStream_t sm[2]{}, sc[2]{};
            hipEvent_t ev_w[2][20]{}, ev_a[2][20]{};
            std::vector<float> hres(N_ov), hsub0(N_ov), hsub1(N_ov), hpw(H_ov), hnw(H_ov);
            std::vector<float> hgin(static_cast<size_t>(T_ov) * K_ov, 0.25f);
            std::vector<uint16_t> hgw(static_cast<size_t>(H_ov) * K_ov, 0x3C00);
            for (int i = 0; i < N_ov; ++i) {
                hres[i]  = rbf16(static_cast<float>((i * 13) % 127 - 63) * 0.25f);
                hsub0[i] = rbf16(static_cast<float>((i * 17) % 131 - 65) * 0.03125f);
                hsub1[i] = rbf16(static_cast<float>((i * 23) % 137 - 68) * 0.03125f);
            }
            for (int i = 0; i < H_ov; ++i) { hpw[i] = rbf16(0.05f); hnw[i] = rbf16(-0.03f); }
            for (int r = 0; r < 2; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                int lo_p = 0, hi_p = 0;
                (void)hipDeviceGetStreamPriorityRange(&lo_p, &hi_p);
                ROQ_HIP_CHECK(hipStreamCreateWithFlags(&sm[r], hipStreamNonBlocking));
                ROQ_HIP_CHECK(hipStreamCreateWithPriority(&sc[r], hipStreamNonBlocking, hi_p));
                for (int k = 0; k < 20; ++k) {
                    ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev_w[r][k], hipEventDisableTiming));
                    ROQ_HIP_CHECK(hipEventCreateWithFlags(&ev_a[r][k], hipEventDisableTiming));
                }
                ROQ_HIP_CHECK(hipMalloc(&res[r], N_ov * 4));
                ROQ_HIP_CHECK(hipMalloc(&sub[r], N_ov * 4));
                ROQ_HIP_CHECK(hipMalloc(&pw[r], H_ov * 4));
                ROQ_HIP_CHECK(hipMalloc(&nw[r], H_ov * 4));
                ROQ_HIP_CHECK(hipMalloc(&no[r], N_ov * 4));
                ROQ_HIP_CHECK(hipMalloc(&gemm_in[r], hgin.size() * 4));
                ROQ_HIP_CHECK(hipMalloc(&gemm_w[r],  hgw.size() * 2));
                ROQ_HIP_CHECK(hipMalloc(&gemm_out[r], N_ov * 4));
                ROQ_HIP_CHECK(hipMemcpy(pw[r], hpw.data(), H_ov * 4, hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(nw[r], hnw.data(), H_ov * 4, hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(sub[r], (r == 0 ? hsub0 : hsub1).data(), N_ov * 4, hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(gemm_in[r], hgin.data(), hgin.size() * 4, hipMemcpyHostToDevice));
                ROQ_HIP_CHECK(hipMemcpy(gemm_w[r],  hgw.data(),  hgw.size() * 2,  hipMemcpyHostToDevice));
            }
            // Serial single-stream reference (20 iterations)
            for (int r = 0; r < 2; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipMemcpy(res[r], hres.data(), N_ov * 4, hipMemcpyHostToDevice));
            }
            for (int k = 0; k < 20; ++k) {
                for (int r = 0; r < 2; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    lcomm.allreduce_sum_mg_postnorm_prenorm(r, res[r], sub[r], pw[r], 1e-8f, nw[r], 1e-6f, no[r], H_ov, sm[r], T_ov);
                }
            }
            std::vector<float> ref_res(N_ov), ref_no(N_ov);
            ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipStreamSynchronize(sm[0]));
            ROQ_HIP_CHECK(hipMemcpy(ref_res.data(), res[0], N_ov * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipMemcpy(ref_no.data(),  no[0],  N_ov * 4, hipMemcpyDeviceToHost));
            ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipStreamSynchronize(sm[1]));

            // Overlapped dual-stream under concurrent BF16 WMMA contention (pb=2, rb=16)
            for (int r = 0; r < 2; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipMemcpy(res[r], hres.data(), N_ov * 4, hipMemcpyHostToDevice));
            }
            for (int k = 0; k < 20; ++k) {
                for (int r = 0; r < 2; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    if (k > 0) ROQ_HIP_CHECK(hipStreamWaitEvent(sm[r], ev_a[r][k - 1], 0));
                    launch_bf16_linear(gemm_in[r], gemm_w[r], gemm_out[r], T_ov, H_ov, K_ov, sm[r], false);
                    ROQ_HIP_CHECK(hipEventRecord(ev_w[r][k], sm[r]));
                    ROQ_HIP_CHECK(hipStreamWaitEvent(sc[r], ev_w[r][k], 0));
                    lcomm.allreduce_sum_mg_postnorm_prenorm(r, res[r], sub[r], pw[r], 1e-8f, nw[r], 1e-6f, no[r], H_ov, sc[r], T_ov, 2, 16);
                    ROQ_HIP_CHECK(hipEventRecord(ev_a[r][k], sc[r]));
                    // Hammer WGP concurrently with AR on comm_stream!
                    launch_bf16_linear(gemm_in[r], gemm_w[r], gemm_out[r], T_ov, H_ov, K_ov, sm[r], false);
                }
            }
            std::vector<float> got_res[2], got_no[2];
            for (int r = 0; r < 2; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                ROQ_HIP_CHECK(hipStreamWaitEvent(sm[r], ev_a[r][19], 0));
                ROQ_HIP_CHECK(hipStreamSynchronize(sm[r]));
                got_res[r].resize(N_ov); got_no[r].resize(N_ov);
                ROQ_HIP_CHECK(hipMemcpy(got_res[r].data(), res[r], N_ov * 4, hipMemcpyDeviceToHost));
                ROQ_HIP_CHECK(hipMemcpy(got_no[r].data(),  no[r],  N_ov * 4, hipMemcpyDeviceToHost));
            }
            float ov_err = 0.0f;
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < N_ov; ++i) {
                    ov_err = std::max(ov_err, std::fabs(got_res[r][i] - ref_res[i]));
                    ov_err = std::max(ov_err, std::fabs(got_no[r][i]  - ref_no[i]));
                }
            }
            printf("[%s] Dual-Stream Contended P2P MG PostNorm+PreNorm [T=%d, pb=2, rb=16, 20 iters] max_err = %.2e\n",
                   (ov_err == 0.0f) ? "PASS" : "FAIL", T_ov, ov_err);

            // Also verify contended bounded-CU allreduce_sum (BF16 large multi-chunk path, pb=2, rb=16)
            // used by Mistral-5, Hy4.1-flash, and DeepSeek-V4.1 branch-parallel TP=2 prefill overlap.
            float ar_err = 0.0f;
            if (ov_err == 0.0f) {
                for (int k = 0; k < 20; ++k) {
                    for (int r = 0; r < 2; ++r) {
                        ROQ_HIP_CHECK(hipSetDevice(r));
                        if (k > 0) ROQ_HIP_CHECK(hipStreamWaitEvent(sm[r], ev_a[r][k - 1], 0));
                        ROQ_HIP_CHECK(hipMemcpyAsync(res[r], sub[r], N_ov * 4, hipMemcpyDeviceToDevice, sm[r]));
                        ROQ_HIP_CHECK(hipEventRecord(ev_w[r][k], sm[r]));
                        ROQ_HIP_CHECK(hipStreamWaitEvent(sc[r], ev_w[r][k], 0));
                        lcomm.allreduce_sum(r, res[r], N_ov, sc[r], 2, 16);
                        ROQ_HIP_CHECK(hipEventRecord(ev_a[r][k], sc[r]));
                        // Hammer WGP concurrently with bounded-CU allreduce_sum on comm_stream!
                        launch_bf16_linear(gemm_in[r], gemm_w[r], gemm_out[r], T_ov, H_ov, K_ov, sm[r], false);
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    ROQ_HIP_CHECK(hipSetDevice(r));
                    ROQ_HIP_CHECK(hipStreamWaitEvent(sm[r], ev_a[r][19], 0));
                    ROQ_HIP_CHECK(hipStreamSynchronize(sm[r]));
                    ROQ_HIP_CHECK(hipMemcpy(got_res[r].data(), res[r], N_ov * 4, hipMemcpyDeviceToHost));
                }
                for (int i = 0; i < N_ov; ++i) {
                    float ref = hsub0[i] + hsub1[i];
                    ar_err = std::max(ar_err, std::fabs(got_res[0][i] - ref));
                    ar_err = std::max(ar_err, std::fabs(got_res[1][i] - ref));
                    ar_err = std::max(ar_err, std::fabs(got_res[0][i] - got_res[1][i]));
                }
                printf("[%s] Dual-Stream Contended Bounded-CU All-Reduce [%d elems, pb=2, rb=16, 20 iters] max_err = %.2e\n",
                       (ar_err == 0.0f) ? "PASS" : "FAIL", N_ov, ar_err);
            }

            for (int r = 0; r < 2; ++r) {
                ROQ_HIP_CHECK(hipSetDevice(r));
                for (int k = 0; k < 20; ++k) { (void)hipEventDestroy(ev_w[r][k]); (void)hipEventDestroy(ev_a[r][k]); }
                (void)hipStreamDestroy(sm[r]); (void)hipStreamDestroy(sc[r]);
                (void)hipFree(res[r]); (void)hipFree(sub[r]); (void)hipFree(pw[r]); (void)hipFree(nw[r]); (void)hipFree(no[r]);
                (void)hipFree(gemm_in[r]); (void)hipFree(gemm_w[r]); (void)hipFree(gemm_out[r]);
            }
            if (ov_err != 0.0f || ar_err != 0.0f) { lcomm.destroy(); return 1; }
        }
        lcomm.destroy();
    }

    // Multi-GPU PipelineStageComm verification (exact Mistral-5 Flash 3-stream Wide Residual [3 * 5632] = 67.5 KB)
    {
        const int PN = 3 * 5632;
        float *ps0 = nullptr, *ps1 = nullptr;
        ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipMalloc(&ps0, PN * sizeof(float)));
        ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipMalloc(&ps1, PN * sizeof(float)));
        std::vector<float> ph_in(PN), ph_out(PN, 0.0f);
        for (int i = 0; i < PN; ++i) ph_in[i] = static_cast<float>((i * 17) % 1021) * 0.03125f - 16.0f;
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpyAsync(ps0, ph_in.data(), PN * sizeof(float), hipMemcpyHostToDevice, s0));

        PipelineStageComm pcomm;
        pcomm.init(2, nullptr, PN);
        pcomm.send_async(0, 1, ps0, ps1, PN, s0, s1);
        ROQ_HIP_CHECK(hipSetDevice(1));
        ROQ_HIP_CHECK(hipMemcpyAsync(ph_out.data(), ps1, PN * sizeof(float), hipMemcpyDeviceToHost, s1));
        ROQ_HIP_CHECK(hipStreamSynchronize(s1));

        float p_err = 0.0f;
        for (int i = 0; i < PN; ++i) p_err = std::max(p_err, std::fabs(ph_out[i] - ph_in[i]));
        printf("[%s] PipelineStageComm 0->1 [3x5632 FP32 = 67.5 KB, p2p_link=%d] max_err = %.2e\n",
               (p_err == 0.0f) ? "PASS" : "FAIL", pcomm.p2p_link[0] ? 1 : 0, p_err);
        pcomm.destroy();
        ROQ_HIP_CHECK(hipSetDevice(0)); hipFree(ps0);
        ROQ_HIP_CHECK(hipSetDevice(1)); hipFree(ps1);
        if (p_err != 0.0f) return 1;
    }

    comm.destroy();
    ROQ_HIP_CHECK(hipSetDevice(0)); hipFree(d0); hipStreamDestroy(s0);
    ROQ_HIP_CHECK(hipSetDevice(1)); hipFree(d1); hipStreamDestroy(s1);
    return 0;
}
