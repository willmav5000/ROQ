// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/lora.h"
#include "roq/runtime.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace roq;

static void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    printf("[PASS] %s\n", msg);
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_fp16(float f) {
    // Simple normalized/zero FP32 -> IEEE-754 FP16 encoder for synthetic test tensors
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

static void check_hip(hipError_t e, const char* where) {
    if (e != hipSuccess) {
        fprintf(stderr, "[FAIL] HIP error %s (%d) at %s\n", hipGetErrorString(e), (int)e, where);
        std::exit(1);
    }
}

static void cpu_lora_ref(const std::vector<float>& x, int T, int K,
                         const std::vector<uint16_t>& a_bf16, int R,
                         const std::vector<uint16_t>& b_bf16, int N,
                         const std::vector<float>& bias,
                         float eff_scale,
                         std::vector<float>& y, int y_stride, int y_col_offset) {
    std::vector<float> z(static_cast<size_t>(T) * R, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x[static_cast<size_t>(t) * K + k]) *
                       static_cast<double>(bf16_to_f32(a_bf16[static_cast<size_t>(r) * K + k]));
            }
            z[static_cast<size_t>(t) * R + r] = static_cast<float>(acc);
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int r = 0; r < R; ++r) {
                acc += static_cast<double>(z[static_cast<size_t>(t) * R + r]) *
                       static_cast<double>(bf16_to_f32(b_bf16[static_cast<size_t>(n) * R + r]));
            }
            float delta = static_cast<float>(acc) * eff_scale;
            if (!bias.empty()) delta += bias[n];
            y[static_cast<size_t>(t) * y_stride + y_col_offset + n] += delta;
        }
    }
}

static void verify_accuracy(const std::vector<float>& got, const std::vector<float>& ref,
                            float max_abs_tol, double min_cos, const char* label) {
    if (got.size() != ref.size()) {
        fprintf(stderr, "[FAIL] %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        std::exit(1);
    }
    double max_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float gf = got[i];
        uint32_t bits = 0;
        std::memcpy(&bits, &gf, 4);
        if ((bits & 0x7F800000u) == 0x7F800000u) {
            fprintf(stderr, "[FAIL] %s: non-finite output at idx %zu\n", label, i);
            std::exit(1);
        }
        double g = gf, r = ref[i];
        max_abs = std::max(max_abs, std::fabs(g - r));
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    double cos_sim = (ng > 1e-18 && nr > 1e-18) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    if (max_abs > max_abs_tol || cos_sim < min_cos) {
        fprintf(stderr, "[FAIL] %s: max_abs=%.6f (tol=%.6f), cos=%.8f (min=%.8f)\n",
                label, max_abs, max_abs_tol, cos_sim, min_cos);
        std::exit(1);
    }
    printf("[PASS] %s (max_abs=%.5f, cos=%.7f)\n", label, max_abs, cos_sim);
}

static LoraProjection make_random_proj(const std::string& name, int R, int N, int K,
                                       float scale, bool with_bias, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    LoraProjection p;
    p.module_name = name;
    p.rank = R;
    p.rows = N;
    p.cols = K;
    p.scale = scale;
    p.a_bf16.resize(static_cast<size_t>(R) * K);
    p.b_bf16.resize(static_cast<size_t>(N) * R);
    for (auto& v : p.a_bf16) v = f32_to_bf16(dist(rng));
    for (auto& v : p.b_bf16) v = f32_to_bf16(dist(rng));
    if (with_bias) {
        p.bias_fp32.resize(N);
        for (auto& b : p.bias_fp32) b = dist(rng);
    }
    return p;
}

static void run_single_kernel_case(int T, int K, int R, int N,
                                   int y_stride, int y_col_offset,
                                   float scale, float extra_scale, bool with_bias,
                                   std::mt19937& rng, hipStream_t stream) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto p = make_random_proj("test.proj", R, N, K, scale, with_bias, rng);

    std::vector<float> h_x(static_cast<size_t>(T) * K);
    for (auto& v : h_x) v = dist(rng);

    std::vector<float> h_y0(static_cast<size_t>(T) * y_stride);
    for (auto& v : h_y0) v = dist(rng) * 2.0f;

    std::vector<float> h_ref = h_y0;
    cpu_lora_ref(h_x, T, K, p.a_bf16, R, p.b_bf16, N, p.bias_fp32, scale * extra_scale,
                 h_ref, y_stride, y_col_offset);

    check_hip(hipSetDevice(0), "setDevice(0)");
    LoraSlot slot = LoraRegistry::upload_full(p, 0);

    float* d_x = nullptr;
    float* d_y = nullptr;
    check_hip(hipMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    check_hip(hipMalloc(&d_y, h_y0.size() * sizeof(float)), "malloc d_y");
    check_hip(hipMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy d_x");
    check_hip(hipMemcpyAsync(d_y, h_y0.data(), h_y0.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy d_y");

    launch_lora_add(d_x, slot, d_y, T, y_stride, y_col_offset, stream, extra_scale);

    std::vector<float> h_got(h_y0.size());
    check_hip(hipMemcpyAsync(h_got.data(), d_y, h_got.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "copy d_y");
    check_hip(hipStreamSynchronize(stream), "sync");

    // Verify guard elements outside [y_col_offset, y_col_offset + N) are bit-for-bit untouched
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < y_stride; ++c) {
            if (c < y_col_offset || c >= y_col_offset + N) {
                size_t idx = static_cast<size_t>(t) * y_stride + c;
                if (h_got[idx] != h_y0[idx]) {
                    fprintf(stderr, "[FAIL] Strided guard overwritten at t=%d c=%d (got=%f exp=%f)\n",
                            t, c, h_got[idx], h_y0[idx]);
                    std::exit(1);
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label),
                  "launch_lora_add T=%d K=%d R=%d N=%d stride=%d off=%d scale=%.2f bias=%d",
                  T, K, R, N, y_stride, y_col_offset, scale * extra_scale, with_bias ? 1 : 0);
    // BF16 WMMA uses BF16 intermediate z (7-bit mantissa => ~0.8% relative error); Decode keeps FP32 z (< 1e-4)
    float tol = (T > 8) ? 0.08f : 0.005f;
    double min_cos = (T > 8) ? 0.9995 : 0.99999;
    verify_accuracy(h_got, h_ref, tol, min_cos, label);

    slot.free_gpu();
    check_hip(hipFree(d_x), "free d_x");
    check_hip(hipFree(d_y), "free d_y");
}

static void test_tp2_equivalence(std::mt19937& rng, hipStream_t stream0) {
    int ndev = 0;
    check_hip(hipGetDeviceCount(&ndev), "getDeviceCount");
    const int dev1 = (ndev >= 2) ? 1 : 0;
    hipStream_t stream1 = stream0;
    if (dev1 != 0) {
        check_hip(hipSetDevice(dev1), "setDevice(1)");
        check_hip(hipStreamCreate(&stream1), "streamCreate(1)");
    }

    constexpr int T = 4, K = 512, R = 16, N = 384;
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    auto p = make_random_proj("tp2.proj", R, N, K, 1.5f, true, rng);
    std::vector<float> h_x(static_cast<size_t>(T) * K);
    for (auto& v : h_x) v = dist(rng);

    std::vector<float> ref_full(static_cast<size_t>(T) * N, 0.0f);
    cpu_lora_ref(h_x, T, K, p.a_bf16, R, p.b_bf16, N, p.bias_fp32, p.scale, ref_full, N, 0);

    // 1. Column-parallel TP=2 split: GPU 0 -> rows [0, N/2), GPU 1 -> rows [N/2, N)
    {
        int half_n = N / 2;
        LoraSlot s0 = LoraRegistry::upload_col_split(p, 0, half_n, 0);
        LoraSlot s1 = LoraRegistry::upload_col_split(p, half_n, N - half_n, dev1);

        check_hip(hipSetDevice(0), "setDevice(0)");
        float *dx0 = nullptr, *dy0 = nullptr;
        check_hip(hipMalloc(&dx0, h_x.size() * sizeof(float)), "dx0");
        check_hip(hipMalloc(&dy0, static_cast<size_t>(T) * half_n * sizeof(float)), "dy0");
        check_hip(hipMemcpy(dx0, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cp dx0");
        check_hip(hipMemset(dy0, 0, static_cast<size_t>(T) * half_n * sizeof(float)), "zero dy0");
        launch_lora_add(dx0, s0, dy0, T, half_n, 0, stream0, 1.0f);

        check_hip(hipSetDevice(dev1), "setDevice(dev1)");
        float *dx1 = nullptr, *dy1 = nullptr;
        check_hip(hipMalloc(&dx1, h_x.size() * sizeof(float)), "dx1");
        check_hip(hipMalloc(&dy1, static_cast<size_t>(T) * (N - half_n) * sizeof(float)), "dy1");
        check_hip(hipMemcpy(dx1, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cp dx1");
        check_hip(hipMemset(dy1, 0, static_cast<size_t>(T) * (N - half_n) * sizeof(float)), "zero dy1");
        launch_lora_add(dx1, s1, dy1, T, N - half_n, 0, stream1, 1.0f);

        check_hip(hipSetDevice(0), "sync0"); check_hip(hipStreamSynchronize(stream0), "sync0");
        check_hip(hipSetDevice(dev1), "sync1"); check_hip(hipStreamSynchronize(stream1), "sync1");

        std::vector<float> h0(static_cast<size_t>(T) * half_n);
        std::vector<float> h1(static_cast<size_t>(T) * (N - half_n));
        check_hip(hipSetDevice(0), "d0"); check_hip(hipMemcpy(h0.data(), dy0, h0.size() * sizeof(float), hipMemcpyDeviceToHost), "cp h0");
        check_hip(hipSetDevice(dev1), "d1"); check_hip(hipMemcpy(h1.data(), dy1, h1.size() * sizeof(float), hipMemcpyDeviceToHost), "cp h1");

        std::vector<float> combined(static_cast<size_t>(T) * N);
        for (int t = 0; t < T; ++t) {
            std::memcpy(&combined[t * N], &h0[t * half_n], half_n * sizeof(float));
            std::memcpy(&combined[t * N + half_n], &h1[t * (N - half_n)], (N - half_n) * sizeof(float));
        }
        verify_accuracy(combined, ref_full, 0.005f, 0.99999,
                        (dev1 == 1) ? "TP=2 (2-GPU) col-parallel split equivalence"
                                    : "TP=2 (1-GPU sim) col-parallel split equivalence");

        s0.free_gpu(); s1.free_gpu();
        check_hip(hipSetDevice(0), "f0"); check_hip(hipFree(dx0), "f"); check_hip(hipFree(dy0), "f");
        check_hip(hipSetDevice(dev1), "f1"); check_hip(hipFree(dx1), "f"); check_hip(hipFree(dy1), "f");
    }

    // 2. Row-parallel TP=2 split: GPU 0 -> cols [0, K/2) (+bias), GPU 1 -> cols [K/2, K) (no dup bias)
    //    Summed partial outputs MUST equal full unsplit LoRA delta with zero extra AllReduce!
    {
        int half_k = K / 2;
        LoraSlot s0 = LoraRegistry::upload_row_split(p, 0, half_k, 0);
        LoraSlot s1 = LoraRegistry::upload_row_split(p, half_k, K - half_k, dev1);

        std::vector<float> x0(static_cast<size_t>(T) * half_k);
        std::vector<float> x1(static_cast<size_t>(T) * (K - half_k));
        for (int t = 0; t < T; ++t) {
            std::memcpy(&x0[t * half_k], &h_x[t * K], half_k * sizeof(float));
            std::memcpy(&x1[t * (K - half_k)], &h_x[t * K + half_k], (K - half_k) * sizeof(float));
        }

        check_hip(hipSetDevice(0), "d0");
        float *dx0 = nullptr, *dy0 = nullptr;
        check_hip(hipMalloc(&dx0, x0.size() * sizeof(float)), "dx0");
        check_hip(hipMalloc(&dy0, static_cast<size_t>(T) * N * sizeof(float)), "dy0");
        check_hip(hipMemcpy(dx0, x0.data(), x0.size() * sizeof(float), hipMemcpyHostToDevice), "cp dx0");
        check_hip(hipMemset(dy0, 0, static_cast<size_t>(T) * N * sizeof(float)), "zero dy0");
        launch_lora_add(dx0, s0, dy0, T, N, 0, stream0, 1.0f);

        check_hip(hipSetDevice(dev1), "d1");
        float *dx1 = nullptr, *dy1 = nullptr;
        check_hip(hipMalloc(&dx1, x1.size() * sizeof(float)), "dx1");
        check_hip(hipMalloc(&dy1, static_cast<size_t>(T) * N * sizeof(float)), "dy1");
        check_hip(hipMemcpy(dx1, x1.data(), x1.size() * sizeof(float), hipMemcpyHostToDevice), "cp dx1");
        check_hip(hipMemset(dy1, 0, static_cast<size_t>(T) * N * sizeof(float)), "zero dy1");
        launch_lora_add(dx1, s1, dy1, T, N, 0, stream1, 1.0f);

        check_hip(hipSetDevice(0), "s0"); check_hip(hipStreamSynchronize(stream0), "s0");
        check_hip(hipSetDevice(dev1), "s1"); check_hip(hipStreamSynchronize(stream1), "s1");

        std::vector<float> h0(static_cast<size_t>(T) * N), h1(static_cast<size_t>(T) * N);
        check_hip(hipSetDevice(0), "d0"); check_hip(hipMemcpy(h0.data(), dy0, h0.size() * sizeof(float), hipMemcpyDeviceToHost), "h0");
        check_hip(hipSetDevice(dev1), "d1"); check_hip(hipMemcpy(h1.data(), dy1, h1.size() * sizeof(float), hipMemcpyDeviceToHost), "h1");

        std::vector<float> summed(static_cast<size_t>(T) * N);
        for (size_t i = 0; i < summed.size(); ++i) summed[i] = h0[i] + h1[i];
        verify_accuracy(summed, ref_full, 0.005f, 0.99999,
                        (dev1 == 1) ? "TP=2 (2-GPU) row-parallel split + AllReduce sum equivalence"
                                    : "TP=2 (1-GPU sim) row-parallel split + AllReduce sum equivalence");

        s0.free_gpu(); s1.free_gpu();
        check_hip(hipSetDevice(0), "f0"); check_hip(hipFree(dx0), "f"); check_hip(hipFree(dy0), "f");
        check_hip(hipSetDevice(dev1), "f1"); check_hip(hipFree(dx1), "f"); check_hip(hipFree(dy1), "f");
    }

    if (dev1 != 0) {
        check_hip(hipSetDevice(dev1), "d1");
        check_hip(hipStreamDestroy(stream1), "destroy stream1");
    }
    check_hip(hipSetDevice(0), "d0");
}

static void test_fused_segments(std::mt19937& rng, hipStream_t stream) {
    constexpr int K = 256;
    auto seg0 = make_random_proj("q_proj", 8, 128, K, 2.0f, true, rng);
    auto seg2 = make_random_proj("v_proj", 12, 96, K, 0.5f, false, rng);
    // Fused layout: [seg0 rows [32..96) (64 rows) | seg1 nullptr (48 rows) | seg2 rows [16..80) (64 rows)]
    constexpr int N0 = 64, N1 = 48, N2 = 64;
    constexpr int N_tot = N0 + N1 + N2;

    LoraSlot fused = LoraRegistry::upload_segments_col_split(
        {&seg0, nullptr, &seg2}, {32, 0, 16}, {N0, N1, N2}, 0);
    check(fused.d_A != nullptr && fused.rank == 20 && fused.rows == N_tot && fused.cols == K,
          "upload_segments_col_split packs 3 segments (1 nullptr) into single LoraSlot");

    for (int T : {1, 33}) {
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (auto& v : h_x) v = dist(rng);

        // Compute independent reference on each segment
        std::vector<float> ref_seg0(static_cast<size_t>(T) * seg0.rows, 0.0f);
        cpu_lora_ref(h_x, T, K, seg0.a_bf16, seg0.rank, seg0.b_bf16, seg0.rows, seg0.bias_fp32, seg0.scale,
                     ref_seg0, seg0.rows, 0);
        std::vector<float> ref_seg2(static_cast<size_t>(T) * seg2.rows, 0.0f);
        cpu_lora_ref(h_x, T, K, seg2.a_bf16, seg2.rank, seg2.b_bf16, seg2.rows, seg2.bias_fp32, seg2.scale,
                     ref_seg2, seg2.rows, 0);

        std::vector<float> h_ref(static_cast<size_t>(T) * N_tot, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::memcpy(&h_ref[t * N_tot], &ref_seg0[t * seg0.rows + 32], N0 * sizeof(float));
            // seg1 is nullptr -> remains 0.0f
            std::memcpy(&h_ref[t * N_tot + N0 + N1], &ref_seg2[t * seg2.rows + 16], N2 * sizeof(float));
        }

        float *dx = nullptr, *dy = nullptr;
        check_hip(hipMalloc(&dx, h_x.size() * sizeof(float)), "dx");
        check_hip(hipMalloc(&dy, h_ref.size() * sizeof(float)), "dy");
        check_hip(hipMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cp dx");
        check_hip(hipMemset(dy, 0, h_ref.size() * sizeof(float)), "zero dy");
        launch_lora_add(dx, fused, dy, T, N_tot, 0, stream, 1.0f);
        check_hip(hipStreamSynchronize(stream), "sync");

        std::vector<float> h_got(h_ref.size());
        check_hip(hipMemcpy(h_got.data(), dy, h_got.size() * sizeof(float), hipMemcpyDeviceToHost), "cp dy");

        // Verify nullptr segment is strictly 0.0f
        bool mid_zero = true;
        for (int t = 0; t < T; ++t) {
            for (int c = N0; c < N0 + N1; ++c) {
                if (std::fabs(h_got[t * N_tot + c]) > 1e-6f) mid_zero = false;
            }
        }
        check(mid_zero, "upload_segments_col_split leaves nullptr segment untouched (zero delta)");

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "upload_segments_col_split accuracy (T=%d)", T);
        verify_accuracy(h_got, h_ref, (T > 8) ? 0.08f : 0.01f, (T > 8) ? 0.999 : 0.9999, lbl);

        check_hip(hipFree(dx), "free dx");
        check_hip(hipFree(dy), "free dy");
    }
    fused.free_gpu();
}

static void write_safetensors(const std::string& path,
                              const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& tensors) {
    std::string header = "{";
    size_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, dtype, shape, bytes] = tensors[i];
        if (i > 0) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t s = 0; s < shape.size(); ++s) {
            if (s > 0) header += ",";
            header += std::to_string(shape[s]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes.size()) + "]}";
        offset += bytes.size();
    }
    header += "}";
    uint64_t hdr_len = header.size();
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& t : tensors) {
        const auto& bytes = std::get<3>(t);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}

static void test_peft_loader_and_registry(std::mt19937& rng) {
    const fs::path tmp_dir = "/tmp/roq_test_lora_dir";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // Write valid PEFT adapter_config.json (rsLoRA + alpha_pattern)
    {
        std::ofstream cfg(tmp_dir / "adapter_config.json");
        cfg << R"({
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 16,
            "use_rslora": true,
            "use_dora": false,
            "bias": "lora_only",
            "alpha_pattern": {"v_proj": 32.0}
        })";
    }

    // Write valid adapter_model.safetensors mixing BF16, FP32, FP16 tensors and ".default." PEFT naming
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<uint16_t> qa(8 * 64), qb(128 * 8);
    for (auto& v : qa) v = f32_to_bf16(dist(rng));
    for (auto& v : qb) v = f32_to_bf16(dist(rng));
    std::vector<float> qbias(128);
    for (auto& v : qbias) v = dist(rng);

    std::vector<float> va_f32(8 * 64);
    for (auto& v : va_f32) v = dist(rng);
    std::vector<uint16_t> vb_f16(32 * 8);
    for (auto& v : vb_f16) v = f32_to_fp16(dist(rng));

    auto to_bytes = [](const void* p, size_t n) {
        std::vector<uint8_t> b(n);
        std::memcpy(b.data(), p, n);
        return b;
    };

    write_safetensors((tmp_dir / "adapter_model.safetensors").string(), {
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight", "BF16", {8, 64},
         to_bytes(qa.data(), qa.size() * 2)},
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight", "BF16", {128, 8},
         to_bytes(qb.data(), qb.size() * 2)},
        {"base_model.model.model.layers.0.self_attn.q_proj.bias", "F32", {128},
         to_bytes(qbias.data(), qbias.size() * 4)},
        {"base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight", "F32", {8, 64},
         to_bytes(va_f32.data(), va_f32.size() * 4)},
        {"base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight", "F16", {32, 8},
         to_bytes(vb_f16.data(), vb_f16.size() * 2)},
    });

    LoraAdapterHost host;
    host.load(tmp_dir.string());
    check(host.num_projections() == 2 && host.max_rank() == 8,
          "LoraAdapterHost loads PEFT dir with mixed BF16/F32/F16 tensors");

    const auto* qp1 = host.find("model.layers.0.self_attn.q_proj");
    const auto* qp2 = host.find("model.language_model.layers.0.self_attn.q_proj");
    const auto* qp3 = host.find("layers.0.self_attn.q_proj");
    check(qp1 != nullptr && qp1 == qp2 && qp1 == qp3,
          "LoraAdapterHost resolves model.language_model / model. / bare aliases");
    check(qp1->rows == 128 && qp1->cols == 64 && qp1->rank == 8 && qp1->bias_fp32.size() == 128,
          "LoraAdapterHost parsed q_proj dimensions and bias");
    const float exp_q_scale = 16.0f / std::sqrt(8.0f);
    check(std::fabs(qp1->scale - exp_q_scale) < 1e-4f,
          "LoraAdapterHost applies rsLoRA scale (alpha / sqrt(r))");

    const auto* vp = host.find("model.layers.0.self_attn.v_proj");
    const float exp_v_scale = 32.0f / std::sqrt(8.0f);
    check(vp != nullptr && vp->rows == 32 && vp->cols == 64 && std::fabs(vp->scale - exp_v_scale) < 1e-4f,
          "LoraAdapterHost applies alpha_pattern override (v_proj -> 32 / sqrt(8))");

    // Test LoraRegistry hot-swapping between adapters and base model
    DeviceMatrix dm{};
    LoraRegistry reg;
    {
        LoraRegistry::Adapter a1;
        a1.name = "adapter_a";
        a1.default_scale = 1.0f;
        LoraSlot slot = LoraRegistry::upload_full(*qp1, 0);
        a1.vram_bytes += slot.vram_bytes;
        a1.bindings.push_back({&dm, slot});
        reg.register_adapter(std::move(a1));
    }
    {
        LoraRegistry::Adapter a2;
        a2.name = "adapter_b";
        a2.default_scale = 0.5f;
        LoraSlot slot = LoraRegistry::upload_full(*vp, 0);
        a2.vram_bytes += slot.vram_bytes;
        a2.bindings.push_back({&dm, slot});
        reg.register_adapter(std::move(a2));
    }
    check(dm.lora == nullptr && !reg.has_active(), "LoraRegistry starts inactive (dm.lora == nullptr)");
    check(reg.set_active("adapter_a", 2.0f) && dm.lora != nullptr &&
          std::fabs(dm.lora->scale - exp_q_scale * 2.0f) < 1e-3f,
          "LoraRegistry activates adapter_a with runtime scale multiplier");
    check(reg.set_active("adapter_b", 1.0f) && dm.lora != nullptr &&
          std::fabs(dm.lora->scale - exp_v_scale * 0.5f) < 1e-3f,
          "LoraRegistry hot-swaps to adapter_b honoring default_scale=0.5");
    check(reg.set_active("", 1.0f) && dm.lora == nullptr && !reg.has_active(),
          "LoraRegistry restores base model cleanly (dm.lora == nullptr)");
    check(!reg.set_active("nonexistent", 1.0f),
          "LoraRegistry rejects unknown adapter name cleanly");
    reg.clear_all();

    // Verify DoRA rejection throws a clean diagnostic
    {
        std::ofstream cfg(tmp_dir / "adapter_config.json");
        cfg << R"({"peft_type":"LORA","r":8,"lora_alpha":16,"use_dora":true})";
    }
    bool threw_dora = false;
    try {
        LoraAdapterHost bad;
        bad.load(tmp_dir.string());
    } catch (const std::runtime_error&) {
        threw_dora = true;
    }
    check(threw_dora, "LoraAdapterHost rejects unsupported DoRA adapter with clear error");

    fs::remove_all(tmp_dir, ec);
}

static void test_hip_graph_capture(std::mt19937& rng, hipStream_t stream) {
    for (int T : {1, 16}) {
        const int K = 1024, R = 16, N = 512;
        auto p = make_random_proj("graph.proj", R, N, K, 1.0f, false, rng);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (auto& v : h_x) v = dist(rng);

        LoraSlot slot = LoraRegistry::upload_full(p, 0);
        float *dx = nullptr, *dy_eager = nullptr, *dy_graph = nullptr;
        check_hip(hipMalloc(&dx, h_x.size() * sizeof(float)), "dx");
        check_hip(hipMalloc(&dy_eager, static_cast<size_t>(T) * N * sizeof(float)), "dy_eager");
        check_hip(hipMalloc(&dy_graph, static_cast<size_t>(T) * N * sizeof(float)), "dy_graph");
        check_hip(hipMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cp dx");
        check_hip(hipMemset(dy_eager, 0, static_cast<size_t>(T) * N * sizeof(float)), "zero eager");
        check_hip(hipMemset(dy_graph, 0, static_cast<size_t>(T) * N * sizeof(float)), "zero graph");

        // Eager run
        launch_lora_add(dx, slot, dy_eager, T, N, 0, stream, 1.0f);
        check_hip(hipStreamSynchronize(stream), "sync eager");

        // HIP Graph capture & replay (must NOT hipMalloc inside capture!)
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "beginCapture");
        launch_lora_add(dx, slot, dy_graph, T, N, 0, stream, 1.0f);
        check_hip(hipStreamEndCapture(stream, &graph), "endCapture");
        check_hip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        check_hip(hipGraphLaunch(exec, stream), "graphLaunch");
        check_hip(hipStreamSynchronize(stream), "sync graph");

        std::vector<float> h_eager(static_cast<size_t>(T) * N), h_graph(static_cast<size_t>(T) * N);
        check_hip(hipMemcpy(h_eager.data(), dy_eager, h_eager.size() * sizeof(float), hipMemcpyDeviceToHost), "cp eager");
        check_hip(hipMemcpy(h_graph.data(), dy_graph, h_graph.size() * sizeof(float), hipMemcpyDeviceToHost), "cp graph");

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "HIP Graph capture & replay of launch_lora_add (T=%d) matches eager", T);
        verify_accuracy(h_graph, h_eager, 1e-4f, 0.999999, lbl);

        check_hip(hipGraphExecDestroy(exec), "destroy exec");
        check_hip(hipGraphDestroy(graph), "destroy graph");
        slot.free_gpu();
        check_hip(hipFree(dx), "free dx");
        check_hip(hipFree(dy_eager), "free dy_eager");
        check_hip(hipFree(dy_graph), "free dy_graph");
    }
}

static void test_moe_3d_target_parameters(std::mt19937& rng, hipStream_t stream) {
    // 1. Round-trip PEFT 0.22 ParamWrapper format:
    //    adapter_config.json has "r": 2, "lora_alpha": 2, "target_parameters": ["...mlp.experts.down_proj"]
    //    lora_A is [E * r, K] ([E, r, K]) and lora_B is [H, r * E] ([H, r, E])!
    constexpr int E = 16, R = 2, H = 256, K = 128, T = 5, TOPK = 4, SLOTS = 5;
    const fs::path tmp_dir = "/tmp/roq_test_lora_moe3d";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    {
        std::ofstream cfg(tmp_dir / "adapter_config.json");
        cfg << R"({
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 4,
            "use_rslora": false,
            "use_dora": false,
            "target_parameters": ["model.language_model.layers.8.mlp.experts.down_proj"]
        })";
    }

    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<float> a_er(E * R * K);
    std::vector<float> b_re(H * R * E); // PEFT [H, r, E] layout!
    for (auto& v : a_er) v = dist(rng);
    for (auto& v : b_re) v = dist(rng);

    auto to_bytes = [](const void* p, size_t n) {
        std::vector<uint8_t> b(n);
        std::memcpy(b.data(), p, n);
        return b;
    };
    write_safetensors((tmp_dir / "adapter_model.safetensors").string(), {
        {"base_model.model.model.language_model.layers.8.mlp.experts.lora_A.weight", "F32", {E * R, K},
         to_bytes(a_er.data(), a_er.size() * 4)},
        {"base_model.model.model.language_model.layers.8.mlp.experts.lora_B.weight", "F32", {H, R * E},
         to_bytes(b_re.data(), b_re.size() * 4)},
    });

    LoraAdapterHost host;
    host.load(tmp_dir.string());
    const auto* p = host.find("model.language_model.layers.8.mlp.experts.down_proj");
    check(p != nullptr && p->num_experts == E && p->rank == R && p->rows == H && p->cols == K &&
          std::fabs(p->scale - 2.0f) < 1e-5f,
          "LoraAdapterHost parses PEFT 3D target_parameters (E=16, r=2, scale=alpha/r=2.0)");

    // Build random routed MoE inputs & exact CPU reference
    std::vector<float> h_inter(T * SLOTS * K);
    for (auto& v : h_inter) v = dist(rng);
    std::vector<int32_t> h_ids(T * TOPK);
    std::vector<float> h_w(T * TOPK);
    std::uniform_int_distribution<int> edist(0, E - 1);
    for (int i = 0; i < T * TOPK; ++i) {
        h_ids[i] = edist(rng);
        h_w[i] = 0.25f + 0.1f * (i % 4);
    }
    std::vector<float> h_y0(T * H);
    for (auto& v : h_y0) v = dist(rng);

    std::vector<float> h_ref = h_y0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            int e = h_ids[t * TOPK + k];
            float w = h_w[t * TOPK + k] * p->scale;
            float z[R]{};
            for (int rk = 0; rk < R; ++rk) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) {
                    acc += static_cast<double>(h_inter[(t * SLOTS + k) * K + c]) *
                           static_cast<double>(bf16_to_f32(p->a_bf16[(e * R + rk) * K + c]));
                }
                z[rk] = static_cast<float>(acc) * w;
            }
            for (int h = 0; h < H; ++h) {
                double acc = 0.0;
                for (int rk = 0; rk < R; ++rk) {
                    // Use original PEFT [H, r, E] layout directly in reference to verify repacking!
                    acc += static_cast<double>(z[rk]) *
                           static_cast<double>(bf16_to_f32(f32_to_bf16(b_re[(h * R + rk) * E + e])));
                }
                h_ref[t * H + h] += static_cast<float>(acc);
            }
        }
    }

    // Test 1: Direct layout (slot_to_sorted == nullptr, inter_slot_stride == SLOTS) + TP=2 row split sum!
    int half_k = K / 2;
    LoraSlot s0 = LoraRegistry::upload_moe_row_split(*p, 0, half_k, 0);
    LoraSlot s1 = LoraRegistry::upload_moe_row_split(*p, half_k, K - half_k, 0);

    std::vector<float> h_inter0(T * SLOTS * half_k), h_inter1(T * SLOTS * (K - half_k));
    for (int row = 0; row < T * SLOTS; ++row) {
        std::memcpy(&h_inter0[row * half_k], &h_inter[row * K], half_k * sizeof(float));
        std::memcpy(&h_inter1[row * (K - half_k)], &h_inter[row * K + half_k], (K - half_k) * sizeof(float));
    }

    float *d_i0 = nullptr, *d_i1 = nullptr, *d_w = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
    int32_t* d_ids = nullptr;
    check_hip(hipMalloc(&d_i0, h_inter0.size() * 4), "d_i0");
    check_hip(hipMalloc(&d_i1, h_inter1.size() * 4), "d_i1");
    check_hip(hipMalloc(&d_w, h_w.size() * 4), "d_w");
    check_hip(hipMalloc(&d_ids, h_ids.size() * 4), "d_ids");
    check_hip(hipMalloc(&d_out0, h_y0.size() * 4), "d_out0");
    check_hip(hipMalloc(&d_out1, h_y0.size() * 4), "d_out1");
    check_hip(hipMemcpy(d_i0, h_inter0.data(), h_inter0.size() * 4, hipMemcpyHostToDevice), "cp i0");
    check_hip(hipMemcpy(d_i1, h_inter1.data(), h_inter1.size() * 4, hipMemcpyHostToDevice), "cp i1");
    check_hip(hipMemcpy(d_w, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice), "cp w");
    check_hip(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice), "cp ids");
    check_hip(hipMemcpy(d_out0, h_y0.data(), h_y0.size() * 4, hipMemcpyHostToDevice), "cp out0");
    check_hip(hipMemset(d_out1, 0, h_y0.size() * 4), "zero out1");

    launch_lora_moe_down_add(d_i0, nullptr, d_ids, d_w, s0, d_out0, T, TOPK, SLOTS, stream);
    launch_lora_moe_down_add(d_i1, nullptr, d_ids, d_w, s1, d_out1, T, TOPK, SLOTS, stream);
    check_hip(hipStreamSynchronize(stream), "sync moe lora");

    std::vector<float> h_o0(T * H), h_o1(T * H), h_sum(T * H);
    check_hip(hipMemcpy(h_o0.data(), d_out0, h_o0.size() * 4, hipMemcpyDeviceToHost), "o0");
    check_hip(hipMemcpy(h_o1.data(), d_out1, h_o1.size() * 4, hipMemcpyDeviceToHost), "o1");
    for (size_t i = 0; i < h_sum.size(); ++i) h_sum[i] = h_o0[i] + h_o1[i];
    verify_accuracy(h_sum, h_ref, 0.005f, 0.99999,
                    "PEFT 3D MoE down_proj LoRA TP=2 row-split sum matches CPU ref");

    // Test 2: Sorted grouped-MoE layout (slot_to_sorted != nullptr, split stage1/stage2)
    std::vector<int32_t> h_s2s(T * TOPK);
    std::vector<float> h_sorted_inter(T * TOPK * K);
    for (int i = 0; i < T * TOPK; ++i) {
        int perm = (T * TOPK - 1) - i; // reversed permutation
        h_s2s[i] = perm;
        int t = i / TOPK, k = i % TOPK;
        std::memcpy(&h_sorted_inter[perm * K], &h_inter[(t * SLOTS + k) * K], K * sizeof(float));
    }
    LoraSlot s_full = LoraRegistry::upload_moe_row_split(*p, 0, K, 0);
    float* d_si = nullptr;
    int32_t* d_s2s = nullptr;
    check_hip(hipMalloc(&d_si, h_sorted_inter.size() * 4), "d_si");
    check_hip(hipMalloc(&d_s2s, h_s2s.size() * 4), "d_s2s");
    check_hip(hipMemcpy(d_si, h_sorted_inter.data(), h_sorted_inter.size() * 4, hipMemcpyHostToDevice), "cp si");
    check_hip(hipMemcpy(d_s2s, h_s2s.data(), h_s2s.size() * 4, hipMemcpyHostToDevice), "cp s2s");
    check_hip(hipMemcpy(d_out0, h_y0.data(), h_y0.size() * 4, hipMemcpyHostToDevice), "cp y0");

    launch_lora_moe_down_stage1(d_si, d_s2s, d_ids, d_w, s_full, T, TOPK, TOPK, stream);
    launch_lora_moe_down_stage2(d_ids, s_full, d_out0, T, TOPK, stream);
    check_hip(hipStreamSynchronize(stream), "sync sorted");
    check_hip(hipMemcpy(h_o0.data(), d_out0, h_o0.size() * 4, hipMemcpyDeviceToHost), "cp sorted out");
    verify_accuracy(h_o0, h_ref, 0.005f, 0.99999,
                    "PEFT 3D MoE down_proj LoRA sorted grouped-WMMA stage1+stage2 matches CPU ref");

    s0.free_gpu(); s1.free_gpu(); s_full.free_gpu();
    check_hip(hipFree(d_i0), "f"); check_hip(hipFree(d_i1), "f");
    check_hip(hipFree(d_w), "f");  check_hip(hipFree(d_ids), "f");
    check_hip(hipFree(d_out0), "f"); check_hip(hipFree(d_out1), "f");
    check_hip(hipFree(d_si), "f"); check_hip(hipFree(d_s2s), "f");
    fs::remove_all(tmp_dir, ec);
}

int main() {
    check_hip(hipSetDevice(0), "setDevice(0)");
    hipStream_t stream = nullptr;
    check_hip(hipStreamCreate(&stream), "streamCreate");
    std::mt19937 rng(1337);

    // 1. Decode Wave32 paths (T = 1..8) + arbitrary ranks (including R=1), strided slices, bias, zero scale
    run_single_kernel_case(1, 4096, 1, 5120, 5120, 0,  1.0f, 1.0f, false, rng, stream); // Rank-1 (DeepSeek-V4 wo_b TP=2 shard)
    run_single_kernel_case(1, 512, 8,  384, 384, 0,  2.0f, 1.0f, false, rng, stream);
    run_single_kernel_case(1, 520, 4,  311, 400, 32, 1.5f, 0.5f, true,  rng, stream);
    run_single_kernel_case(2, 384, 16, 256, 512, 128, 1.0f, 1.0f, false, rng, stream);
    run_single_kernel_case(4, 1024, 32, 512, 512, 0, 0.5f, 2.0f, true,  rng, stream);
    run_single_kernel_case(8, 384, 64, 256, 256, 0,  1.0f, 0.0f, false, rng, stream); // scale = 0 -> exact y0!

    // 2. Prefill gfx1201 BF16 WMMA paths (T > 8) + non-multiple-of-16 ranks (including R=1) & strides
    run_single_kernel_case(37, 4096, 1, 5120, 5120, 0,  1.0f, 1.0f, false, rng, stream); // Rank-1 WMMA Split-K prefill
    run_single_kernel_case(17,  384, 12, 256, 320, 24, 1.0f, 1.0f, true,  rng, stream);
    run_single_kernel_case(64,  512, 32, 512, 512, 0,  2.0f, 0.5f, false, rng, stream);
    run_single_kernel_case(131, 520, 96, 311, 400, 16, 0.75f, 1.0f, true, rng, stream);

    // 3. TP=2 col-parallel & row-parallel mathematical equivalence
    test_tp2_equivalence(rng, stream);

    // 4. Fused multi-segment col-split (qkv_fused / gate_up / in_proj_qkv)
    test_fused_segments(rng, stream);

    // 5. Unmodified PEFT adapter loader, alias expansion, rsLoRA/alpha_pattern, registry hot-swap, DoRA rejection
    test_peft_loader_and_registry(rng);

    // 6. HIP Graph capture safety & bit-exact parity
    test_hip_graph_capture(rng, stream);

    // 7. PEFT 0.22 3D target_parameters routed-MoE expert down_proj LoRA
    test_moe_3d_target_parameters(rng, stream);

    check_hip(hipStreamDestroy(stream), "streamDestroy");
    printf("\nALL LoRA TESTS PASSED!\n");
    return 0;
}
