// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/format.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace roq {

// Software CRC32C (Castagnoli)
uint32_t crc32c(const void* data, size_t len, uint32_t init) {
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        initialized = true;
    }
    uint32_t crc = ~init;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

namespace {

// Deterministic multi-threaded k-means++ / Lloyd-Max trainer for D-dim block-32 RMS-normalized Gaussian!
// Matches the exact empirical distribution after FWHT-128 + per-32-element RMS micro-scaling (S^31(sqrt(32)) marginal).
// When positive_only == true, trains on |v| (exact positive orthant for ROQ-L3).
template <int D, int K>
void train_gaussian_vq(float out_cb[K][D], bool positive_only, uint64_t seed,
                       int num_samples = 524288, int num_iters = 50) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Generate exact block-32 RMS-normalized Gaussian samples!
    std::vector<float> samples(static_cast<size_t>(num_samples) * D);
    constexpr int GRP = 32;
    constexpr int VECS_PER_GRP = GRP / D;
    float grp[GRP];
    for (int i = 0; i < num_samples; i += VECS_PER_GRP) {
        float sq = 0.0f;
        for (int g = 0; g < GRP; ++g) {
            float z = norm(rng);
            grp[g] = z;
            sq += z * z;
        }
        float inv_rms = 1.0f / std::sqrt(sq * (1.0f / GRP) + 1e-12f);
        for (int v = 0; v < VECS_PER_GRP && (i + v) < num_samples; ++v) {
            for (int d = 0; d < D; ++d) {
                float val = grp[v * D + d] * inv_rms;
                if (positive_only) val = std::fabs(val);
                samples[static_cast<size_t>(i + v) * D + d] = val;
            }
        }
    }

    // k-means++ initialization
    float cb[K][D];
    std::vector<float> min_dist(num_samples, 1e30f);
    int first = static_cast<int>(rng() % num_samples);
    for (int d = 0; d < D; ++d) cb[0][d] = samples[static_cast<size_t>(first) * D + d];

    for (int k = 1; k < K; ++k) {
        double sum_d = 0.0;
        for (int i = 0; i < num_samples; ++i) {
            float dist = 0.0f;
            const float* s = &samples[static_cast<size_t>(i) * D];
            for (int d = 0; d < D; ++d) {
                float diff = s[d] - cb[k - 1][d];
                dist += diff * diff;
            }
            if (dist < min_dist[i]) min_dist[i] = dist;
            sum_d += min_dist[i];
        }
        std::uniform_real_distribution<double> uni(0.0, sum_d);
        double target = uni(rng);
        double acc = 0.0;
        int chosen = num_samples - 1;
        for (int i = 0; i < num_samples; ++i) {
            acc += min_dist[i];
            if (acc >= target) { chosen = i; break; }
        }
        for (int d = 0; d < D; ++d) cb[k][d] = samples[static_cast<size_t>(chosen) * D + d];
    }

    // Parallel Lloyd iterations across CPU threads
    unsigned nthreads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    for (int it = 0; it < num_iters; ++it) {
        std::vector<std::vector<double>> t_sum(nthreads, std::vector<double>(K * D, 0.0));
        std::vector<std::vector<int>> t_cnt(nthreads, std::vector<int>(K, 0));

        std::vector<std::thread> workers;
        for (unsigned t = 0; t < nthreads; ++t) {
            workers.emplace_back([&, t]() {
                int start = static_cast<int>((static_cast<int64_t>(num_samples) * t) / nthreads);
                int end   = static_cast<int>((static_cast<int64_t>(num_samples) * (t + 1)) / nthreads);
                auto& lsum = t_sum[t];
                auto& lcnt = t_cnt[t];
                for (int i = start; i < end; ++i) {
                    const float* s = &samples[static_cast<size_t>(i) * D];
                    int best_k = 0;
                    float best_d = 1e30f;
                    for (int k = 0; k < K; ++k) {
                        float dist = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            float diff = s[d] - cb[k][d];
                            dist += diff * diff;
                        }
                        if (dist < best_d) { best_d = dist; best_k = k; }
                    }
                    lcnt[best_k]++;
                    for (int d = 0; d < D; ++d) lsum[best_k * D + d] += s[d];
                }
            });
        }
        for (auto& w : workers) w.join();

        for (int k = 0; k < K; ++k) {
            double s_acc[D] = {0};
            int c_acc = 0;
            for (unsigned t = 0; t < nthreads; ++t) {
                c_acc += t_cnt[t][k];
                for (int d = 0; d < D; ++d) s_acc[d] += t_sum[t][k * D + d];
            }
            if (c_acc > 0) {
                for (int d = 0; d < D; ++d) cb[k][d] = static_cast<float>(s_acc[d] / c_acc);
            }
        }
    }

    // Sort centroids by L2 norm for deterministic layout and cache locality
    std::vector<int> order(K);
    for (int k = 0; k < K; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        float na = 0.0f, nb = 0.0f;
        for (int d = 0; d < D; ++d) { na += cb[a][d] * cb[a][d]; nb += cb[b][d] * cb[b][d]; }
        return na < nb;
    });

    for (int k = 0; k < K; ++k) {
        for (int d = 0; d < D; ++d) out_cb[k][d] = cb[order[k]][d];
    }
}

} // namespace

CodebookBundle build_universal_codebooks() {
    static CodebookBundle cached{};
    static bool built = false;
    if (built) return cached;

    // 1. 4D unconstrained spherical Gaussian codebook (256 centroids -> 2KB FP16 LDS, block-32 RMS-normalized!)
    train_gaussian_vq<4, 256>(cached.cb_4d_256, false, 0x524F513444323536ULL, 524288, 50);

    // 2. 4D positive-orthant Gaussian codebook (256 centroids x 16 sign combos = 4096 4D centroids!)
    train_gaussian_vq<4, 256>(cached.cb_4d_pos_256, true, 0x524F5134504F5333ULL, 524288, 50);

    // 3. 2D unconstrained Gaussian codebook (256 centroids -> 1KB FP16 LDS, 4.0 bpw)
    train_gaussian_vq<2, 256>(cached.cb_2d_256, false, 0x524F513244323536ULL, 524288, 50);

    // 4. Exact 16-level Lloyd-Max optimal 1D Gaussian centroids
    static constexpr float kLloydMax16[16] = {
        -2.73259f, -2.06902f, -1.61805f, -1.25622f,
        -0.94234f, -0.65676f, -0.38805f, -0.12840f,
         0.12840f,  0.38805f,  0.65676f,  0.94234f,
         1.25622f,  1.61805f,  2.06902f,  2.73259f
    };
    std::memcpy(cached.cb_1d_16, kLloydMax16, sizeof(kLloydMax16));

    built = true;
    return cached;
}

void build_cb4d_64(float out_cb[64][4]) {
    static float cached[64][4];
    static bool built = false;
    if (!built) {
        train_gaussian_vq<4, 64>(cached, false, 0x524F513444303634ULL, 524288, 60);
        built = true;
    }
    std::memcpy(out_cb, cached, sizeof(cached));
}

void build_cb8d_pos_256(float out_cb[256][8]) {
    static float cached[256][8];
    static bool built = false;
    if (!built) {
        train_gaussian_vq<8, 256>(cached, true, 0x524F513844503235ULL, 262144, 45);
        built = true;
    }
    std::memcpy(out_cb, cached, sizeof(cached));
}

} // namespace roq
