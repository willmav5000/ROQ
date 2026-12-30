// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/codecs.h"
#include "roq/format.h"
#include "roq/kernels.h"
#include "roq/quantizer.h"
#include "roq/hip_utils.h"
#include <cstdio>
#include <random>
#include <vector>

using namespace roq;

int main() {
    verify_gfx1201_devices(2);
    printf("=== ROQ gfx1201 (2x AMD Radeon AI PRO R9700) Roofline Microbenchmarks ===\n\n");

    CodebookBundle host_cb = build_universal_codebooks();
    DeviceCodebooks dev_cb;
    dev_cb.upload(host_cb, 0);
    ROQ_HIP_CHECK(hipSetDevice(0));

    // 1. Decode GEMV Bandwidth Benchmark (Large weight matrix: N=16384, K=2048 -> exceeds 64MB L2/Infinity Cache for BF16,
    //    tests true GDDR6 640 GB/s bandwidth per GPU = 1,280 GB/s dual-GPU!)
    {
        const int N = 32768, K = 2048; // 67M weights -> 134 MB in BF16 (cold VRAM!)
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> X(K), W_small(1024 * K);
        for (auto& v : X) v = nd(rng);
        for (auto& v : W_small) v = nd(rng);

        float *d_x, *d_y;
        ROQ_HIP_CHECK(hipMalloc(&d_x, K * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_y, N * 4));
        ROQ_HIP_CHECK(hipMemcpy(d_x, X.data(), K * 4, hipMemcpyHostToDevice));

        const Codec codecs[] = { Codec::BF16, Codec::ROQ_FP8M, Codec::ROQ_L4_INT, Codec::ROQ_L4_VQ, Codec::ROQ_L3, Codec::ROQ_L2 };
        printf("--- Single-GPU Decode GEMV Roofline (N=%d, K=%d, M=1, Peak GDDR6=640 GB/s) ---\n", N, K);
        printf("%-12s | %8s | %8s | %10s | %10s | %10s\n",
               "Codec", "BPW", "Size(MB)", "Time(us)", "BW(GB/s)", "Eff-BF16(GB/s)");

        for (Codec c : codecs) {
            size_t payload_bytes = matrix_payload_bytes(N, K, c);
            uint8_t* d_w = nullptr;
            ROQ_HIP_CHECK(hipMalloc(&d_w, payload_bytes));
            ROQ_HIP_CHECK(hipMemset(d_w, 0x35, payload_bytes)); // non-zero valid codes

            hipEvent_t e0, e1;
            ROQ_HIP_CHECK(hipEventCreate(&e0));
            ROQ_HIP_CHECK(hipEventCreate(&e1));

            // Warmup
            for (int i = 0; i < 10; ++i) launch_roq_gemv(d_x, d_w, d_y, 1, N, K, c, dev_cb, 0, false);
            ROQ_HIP_CHECK(hipDeviceSynchronize());

            constexpr int ITERS = 50;
            ROQ_HIP_CHECK(hipEventRecord(e0, 0));
            for (int i = 0; i < ITERS; ++i) launch_roq_gemv(d_x, d_w, d_y, 1, N, K, c, dev_cb, 0, false);
            ROQ_HIP_CHECK(hipEventRecord(e1, 0));
            ROQ_HIP_CHECK(hipEventSynchronize(e1));

            float ms = 0.0f;
            ROQ_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            double us = (ms * 1000.0) / ITERS;
            double gb_s = (static_cast<double>(payload_bytes) / 1e9) / (us / 1e6);
            double bf16_equiv = (static_cast<double>(N) * K * 2.0 / 1e9) / (us / 1e6);
            double bpw = (8.0 * payload_bytes) / (static_cast<double>(N) * K);

            printf("%-12s | %8.2f | %8.1f | %10.1f | %10.1f | %10.1f\n",
                   codec_name(c), bpw, payload_bytes / 1e6, us, gb_s, bf16_equiv);

            hipEventDestroy(e0); hipEventDestroy(e1);
            hipFree(d_w);
        }
        hipFree(d_x); hipFree(d_y);
    }

    // 2. Native gfx1201 WMMA Peak Compute Benchmark (FP8 & Double-Rate INT4)
    {
        const int M = 4096, N = 4096, K = 4096;
        uint8_t *d_a8, *d_b8; float *d_c32;
        ROQ_HIP_CHECK(hipMalloc(&d_a8, static_cast<size_t>(M) * K));
        ROQ_HIP_CHECK(hipMalloc(&d_b8, static_cast<size_t>(N) * K));
        ROQ_HIP_CHECK(hipMalloc(&d_c32, static_cast<size_t>(M) * N * 4));
        ROQ_HIP_CHECK(hipMemset(d_a8, 0x38, static_cast<size_t>(M) * K));
        ROQ_HIP_CHECK(hipMemset(d_b8, 0x38, static_cast<size_t>(N) * K));

        hipEvent_t e0, e1;
        ROQ_HIP_CHECK(hipEventCreate(&e0));
        ROQ_HIP_CHECK(hipEventCreate(&e1));

        for (int i = 0; i < 5; ++i) launch_wmma_fp8_bench(d_a8, d_b8, d_c32, M, N, K, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        ROQ_HIP_CHECK(hipEventRecord(e0, 0));
        for (int i = 0; i < 20; ++i) launch_wmma_fp8_bench(d_a8, d_b8, d_c32, M, N, K, 0);
        ROQ_HIP_CHECK(hipEventRecord(e1, 0));
        ROQ_HIP_CHECK(hipEventSynchronize(e1));
        float ms8 = 0; ROQ_HIP_CHECK(hipEventElapsedTime(&ms8, e0, e1));
        double tflops_fp8 = (2.0 * M * N * K * 20.0) / (ms8 * 1e9);

        uint32_t *d_a4, *d_b4; int32_t *d_ci;
        ROQ_HIP_CHECK(hipMalloc(&d_a4, static_cast<size_t>(M) * (K / 8) * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_b4, static_cast<size_t>(N) * (K / 8) * 4));
        ROQ_HIP_CHECK(hipMalloc(&d_ci, static_cast<size_t>(M) * N * 4));
        for (int i = 0; i < 5; ++i) launch_wmma_iu4_bench(d_a4, d_b4, d_ci, M, N, K, 0);
        ROQ_HIP_CHECK(hipDeviceSynchronize());
        ROQ_HIP_CHECK(hipEventRecord(e0, 0));
        for (int i = 0; i < 20; ++i) launch_wmma_iu4_bench(d_a4, d_b4, d_ci, M, N, K, 0);
        ROQ_HIP_CHECK(hipEventRecord(e1, 0));
        ROQ_HIP_CHECK(hipEventSynchronize(e1));
        float ms4 = 0; ROQ_HIP_CHECK(hipEventElapsedTime(&ms4, e0, e1));
        double tops_iu4 = (2.0 * M * N * K * 20.0) / (ms4 * 1e9);

        printf("\n--- Single-GPU gfx1201 Native WMMA Roofline (4096x4096x4096) ---\n");
        printf("v_wmma_f32_16x16x16_fp8_fp8 : %6.1f TFLOPS/GPU (%6.1f TFLOPS 2x R9700)\n", tflops_fp8, tflops_fp8 * 2.0);
        printf("v_wmma_i32_16x16x32_iu4     : %6.1f TOPS/GPU   (%6.1f TOPS   2x R9700)\n", tops_iu4, tops_iu4 * 2.0);

        hipEventDestroy(e0); hipEventDestroy(e1);
        hipFree(d_a8); hipFree(d_b8); hipFree(d_c32);
        hipFree(d_a4); hipFree(d_b4); hipFree(d_ci);
    }

    dev_cb.free(0);
    return 0;
}
