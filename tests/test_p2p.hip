// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/kernels.h"
#include "roq/hip_utils.h"
#include <chrono>
#include <cmath>
#include <cstdio>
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
