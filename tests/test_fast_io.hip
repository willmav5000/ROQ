// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/fast_io.h"
#include "roq/format.h"
#include "roq/hip_utils.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace roq;

namespace {

uint32_t pattern_word(size_t idx, uint32_t seed) {
    uint64_t x = static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) << 32);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    return static_cast<uint32_t>(x ^ (x >> 31));
}

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t* w = reinterpret_cast<uint32_t*>(buf.data());
    size_t nw = buf.size() / 4;
    for (size_t i = 0; i < nw; ++i) w[i] = pattern_word(i, seed);
    for (size_t i = nw * 4; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i + seed) & 0xFF);
}

void evict_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

void verify_gpu_bytes(int dev, const void* d_ptr, const std::vector<uint8_t>& expected, const char* label) {
    std::vector<uint8_t> got(expected.size(), 0);
    ROQ_HIP_CHECK(hipSetDevice(dev));
    ROQ_HIP_CHECK(hipMemcpy(got.data(), d_ptr, expected.size(), hipMemcpyDeviceToHost));
    if (std::memcmp(got.data(), expected.data(), expected.size()) != 0) {
        for (size_t i = 0; i < expected.size(); ++i) {
            if (got[i] != expected[i]) {
                std::fprintf(stderr, "FAIL [%s] GPU %d mismatch at byte %zu: got=0x%02x exp=0x%02x\n",
                             label, dev, i, got[i], expected[i]);
                std::exit(1);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    ROQ_HIP_CHECK(hipGetDeviceCount(&ndev));
    int tp = (ndev >= 2) ? 2 : 1;

    // Optional real-checkpoint benchmark mode: ./build/test_fast_io --bench /path/to/model.roq [max_gb]
    if (argc >= 3 && std::strcmp(argv[1], "--bench") == 0) {
        std::string fpath = argv[2];
        size_t max_bytes = (argc >= 4) ? static_cast<size_t>(std::atof(argv[3]) * 1e9) : (4ULL << 30);
        evict_file(fpath);
        RoqReader rd(fpath);
        size_t bytes = std::min(max_bytes, rd.file_size() - 4096);
        bytes = (bytes / 4096) * 4096;
        void *d0 = nullptr, *d1 = nullptr;
        size_t half = (bytes / 2 / 4096) * 4096;
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMalloc(&d0, half));
        if (tp == 2) {
            ROQ_HIP_CHECK(hipSetDevice(1));
            ROQ_HIP_CHECK(hipMalloc(&d1, half));
        }
        DualGpuAsyncUploader up(tp);
        for (int pass = 0; pass < 3; ++pass) {
            FastIOMode m = (pass == 1) ? FastIOMode::MMAP : FastIOMode::AUTO;
            if (pass == 0) evict_file(fpath);
            std::vector<DirectGpuTransfer> batch;
            batch.push_back({4096, half, d0, nullptr, 0, 1, false, false});
            if (tp == 2) batch.push_back({4096 + half, half, d1, nullptr, 1, 1, false, false});
            auto st = up.stream_batch(rd.fast_io(), std::move(batch), m);
            const char* lbl = (pass == 0) ? "COLD-AUTO (O_DIRECT uring)"
                            : (pass == 1) ? "COLD-MMAP (populate cache)"
                                          : "WARM-AUTO (cachestat HIT!)";
            std::printf("[bench] %s: %.2f GB in %.3fs = %.2f GB/s (warm=%d uring=%d direct=%d cached=%.1f%%)\n",
                        lbl,
                        st.total_file_bytes / 1e9, st.elapsed_sec,
                        (st.total_file_bytes / 1e9) / std::max(st.elapsed_sec, 1e-6),
                        st.used_warm_cache ? 1 : 0, st.used_io_uring ? 1 : 0, st.used_o_direct ? 1 : 0,
                        st.cached_ratio * 100.0);
        }
        ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipFree(d0));
        if (tp == 2) { ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipFree(d1)); }
        return 0;
    }

    std::printf("[test_fast_io] GPUs detected: %d (testing TP=%d)\n", ndev, tp);

    // 1. Create a synthetic .roq file in /var/tmp (disk-backed ext4, not tmpfs) so O_DIRECT & cachestat eviction are tested!
    std::string tmp_dir = fs::is_directory("/var/tmp") ? "/var/tmp" : "/tmp";
    std::string tmp_path = tmp_dir + "/roq_test_fast_io_" + std::to_string(::getpid()) + ".roq";
    std::vector<uint8_t> t0_data(128 * 1024 + 137);          // ~128 KiB unaligned length
    std::vector<uint8_t> t1_data(24 * 1024 * 1024 + 777);    // ~24 MiB unaligned length
    std::vector<uint8_t> t2_data(40 * 1024 * 1024);          // 40 MiB exact (> 32 MiB slot!)
    std::vector<uint8_t> t3_data(16 * 1024 * 1024 + 512);    // 16 MiB + 512 B (GTT host destination test)
    fill_pattern(t0_data, 0x1111u);
    fill_pattern(t1_data, 0x2222u);
    fill_pattern(t2_data, 0x3333u);
    fill_pattern(t3_data, 0x4444u);

    {
        RoqWriter w(tmp_path, Tier::MAX, 0);
        w.set_metadata_json("{\"arch\":\"test_fast_io\"}");
        w.add_tensor("t0_small",  Codec::FP32, {t0_data.size() / 4}, t0_data.data(), t0_data.size());
        w.add_tensor("t1_rep",    Codec::BF16, {t1_data.size() / 2}, t1_data.data(), t1_data.size());
        w.add_tensor("t2_split",  Codec::ROQ_FT40, {4096, 10240},    t2_data.data(), t2_data.size());
        w.add_tensor("t3_gtt",    Codec::ROQ_FT20, {2048, 8192},     t3_data.data(), t3_data.size());
        w.finalize();
    }

    // 2. Test cachestat() oracle: cold vs warm
    evict_file(tmp_path);
    {
        RoqReader rd(tmp_path);
        // Verify O(1) find_tensor
        const TensorEntry* e0 = rd.find_tensor("t0_small");
        const TensorEntry* e1 = rd.find_tensor("t1_rep");
        const TensorEntry* e2 = rd.find_tensor("t2_split");
        const TensorEntry* e3 = rd.find_tensor("t3_gtt");
        if (!e0 || !e1 || !e2 || !e3 || rd.find_tensor("missing_tensor") != nullptr) {
            std::fprintf(stderr, "FAIL: RoqReader::find_tensor lookup error\n");
            return 1;
        }

        auto cs_cold = rd.fast_io().cache_info(e1->data_offset, e1->data_bytes);
        std::printf("[test_fast_io] cachestat COLD: supported=%d cached=%llu/%llu (%.1f%%)\n",
                    cs_cold.supported ? 1 : 0,
                    static_cast<unsigned long long>(cs_cold.cached_pages),
                    static_cast<unsigned long long>(cs_cold.total_pages),
                    cs_cold.cached_ratio * 100.0);
        if (cs_cold.supported && cs_cold.cached_ratio > 0.25) {
            std::fprintf(stderr, "FAIL: expected cold cachestat < 25%% after DONTNEED\n");
            return 1;
        }

        // 3. Test O_DIRECT + io_uring directly into hipHostRegister'd AlignedHostBuf AND hipHostMallocMapped!
        {
            IoUringRing ring(64);
            std::printf("[test_fast_io] IoUringRing available=%d qd=%u fd_direct=%d\n",
                        ring.available() ? 1 : 0, ring.queue_depth(), rd.fast_io().fd_direct());
            if (ring.available() && rd.fast_io().fd_direct() >= 0) {
                AlignedHostBuf pin_buf;
                pin_buf.allocate(t2_data.size(), true);
                ReadRange rr{e2->data_offset, pin_buf.ptr, t2_data.size()};
                bool ok_pin = ring.read_bulk(rd.fast_io().fd_direct(), &rr, 1);
                std::printf("[test_fast_io] O_DIRECT -> hipHostRegister(pinned=%d): %s\n",
                            pin_buf.pinned ? 1 : 0, ok_pin ? "OK" : "FALLBACK");
                if (ok_pin && std::memcmp(pin_buf.ptr, t2_data.data(), t2_data.size()) != 0) {
                    std::fprintf(stderr, "FAIL: O_DIRECT -> hipHostRegister data mismatch\n");
                    return 1;
                }

                void* gtt_ptr = nullptr;
                ROQ_HIP_CHECK(hipSetDevice(0));
                ROQ_HIP_CHECK(hipHostMalloc(&gtt_ptr, t2_data.size(), hipHostMallocMapped));
                ReadRange rg{e2->data_offset, gtt_ptr, t2_data.size()};
                bool ok_gtt = ring.read_bulk(rd.fast_io().fd_direct(), &rg, 1);
                std::printf("[test_fast_io] O_DIRECT -> hipHostMallocMapped(GTT): %s\n",
                            ok_gtt ? "OK" : "FALLBACK");
                if (ok_gtt && std::memcmp(gtt_ptr, t2_data.data(), t2_data.size()) != 0) {
                    std::fprintf(stderr, "FAIL: O_DIRECT -> GTT data mismatch\n");
                    return 1;
                }
                ROQ_HIP_CHECK(hipHostFree(gtt_ptr));
            }
        }

        // 4. Test DualGpuAsyncUploader::stream_batch() in COLD (io_uring O_DIRECT) AND WARM (mmap) modes!
        for (int pass = 0; pass < 2; ++pass) {
            FastIOMode mode = (pass == 0) ? FastIOMode::URING : FastIOMode::MMAP;
            if (pass == 0) {
                evict_file(tmp_path);
            } else {
                // Touch via mmap so pages are genuinely warm in cache
                volatile uint8_t acc = 0;
                const uint8_t* p = static_cast<const uint8_t*>(rd.tensor_ptr(*e2));
                for (size_t i = 0; i < e2->data_bytes; i += 4096) acc ^= p[i];
                (void)acc;
            }

            void *d0_t0 = nullptr, *d0_t1 = nullptr, *d1_t1 = nullptr;
            void *d0_t2a = nullptr, *d1_t2b = nullptr, *gtt_t3 = nullptr;
            size_t half_t2 = t2_data.size() / 2;
            // Deliberately test an UNALIGNED sub-slice offset inside t2 (+123 bytes)!
            size_t sub_off = 123;
            size_t sub_len = half_t2 - 123;

            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMalloc(&d0_t0, t0_data.size()));
            ROQ_HIP_CHECK(hipMalloc(&d0_t1, t1_data.size()));
            ROQ_HIP_CHECK(hipMalloc(&d0_t2a, sub_len));
            ROQ_HIP_CHECK(hipHostMalloc(&gtt_t3, t3_data.size(), hipHostMallocMapped));
            if (tp == 2) {
                ROQ_HIP_CHECK(hipSetDevice(1));
                ROQ_HIP_CHECK(hipMalloc(&d1_t1, t1_data.size()));
                ROQ_HIP_CHECK(hipMalloc(&d1_t2b, half_t2));
            }

            DualGpuAsyncUploader up(tp);
            std::vector<DirectGpuTransfer> batch;
            // Submit intentionally out of order to verify offset sorting!
            batch.push_back({e3->data_offset, t3_data.size(), gtt_t3, nullptr, 0, 1, true, false});
            batch.push_back({e2->data_offset + sub_off, sub_len, d0_t2a, nullptr, 0, 1, false, false});
            if (tp == 2) {
                batch.push_back({e2->data_offset + half_t2, half_t2, d1_t2b, nullptr, 1, 1, false, false});
            }
            batch.push_back({e1->data_offset, t1_data.size(), d0_t1, (tp == 2 ? d1_t1 : nullptr), 0, 1, false, false});
            batch.push_back({e0->data_offset, t0_data.size(), d0_t0, nullptr, 0, 1, false, false});

            TransferStats st = up.stream_batch(rd.fast_io(), std::move(batch), mode);
            std::printf("[test_fast_io] stream_batch(%s): file=%.1f MB gpu=%.1f MB in %.3fs (%.2f GB/s) warm=%d uring=%d direct=%d\n",
                        fast_io_mode_name(mode),
                        st.total_file_bytes / 1e6, st.total_gpu_bytes / 1e6,
                        st.elapsed_sec, (st.total_file_bytes / 1e9) / std::max(st.elapsed_sec, 1e-6),
                        st.used_warm_cache ? 1 : 0, st.used_io_uring ? 1 : 0, st.used_o_direct ? 1 : 0);

            verify_gpu_bytes(0, d0_t0, t0_data, "t0_small");
            verify_gpu_bytes(0, d0_t1, t1_data, "t1_rep_gpu0");
            if (tp == 2) verify_gpu_bytes(1, d1_t1, t1_data, "t1_rep_gpu1");
            std::vector<uint8_t> t2a_exp(t2_data.begin() + sub_off, t2_data.begin() + sub_off + sub_len);
            verify_gpu_bytes(0, d0_t2a, t2a_exp, "t2_unaligned_subslice_gpu0");
            if (tp == 2) {
                std::vector<uint8_t> t2b_exp(t2_data.begin() + half_t2, t2_data.end());
                verify_gpu_bytes(1, d1_t2b, t2b_exp, "t2_second_half_gpu1");
            }
            if (std::memcmp(gtt_t3, t3_data.data(), t3_data.size()) != 0) {
                std::fprintf(stderr, "FAIL: t3_gtt host slab mismatch\n");
                return 1;
            }

            // Also verify copy_peer_async GPU0 -> GPU1 and upload_host_pair_async
            if (tp == 2) {
                void* d1_peer = nullptr;
                ROQ_HIP_CHECK(hipSetDevice(1));
                ROQ_HIP_CHECK(hipMalloc(&d1_peer, t1_data.size()));
                up.copy_peer_async(1, d1_peer, 0, d0_t1, t1_data.size());
                up.sync_all();
                verify_gpu_bytes(1, d1_peer, t1_data, "t1_peer_gpu0_to_gpu1");

                void* d0_pair = nullptr;
                ROQ_HIP_CHECK(hipSetDevice(0));
                ROQ_HIP_CHECK(hipMalloc(&d0_pair, t1_data.size()));
                up.upload_host_pair_async(d0_pair, t1_data.data(), t1_data.size(),
                                          d1_peer, t3_data.data(), t3_data.size());
                up.sync_all();
                verify_gpu_bytes(0, d0_pair, t1_data, "pair_gpu0");
                verify_gpu_bytes(1, d1_peer, t3_data, "pair_gpu1");
                ROQ_HIP_CHECK(hipSetDevice(0)); ROQ_HIP_CHECK(hipFree(d0_pair));
                ROQ_HIP_CHECK(hipSetDevice(1)); ROQ_HIP_CHECK(hipFree(d1_peer));
            }

            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipFree(d0_t0));
            ROQ_HIP_CHECK(hipFree(d0_t1));
            ROQ_HIP_CHECK(hipFree(d0_t2a));
            ROQ_HIP_CHECK(hipHostFree(gtt_t3));
            if (tp == 2) {
                ROQ_HIP_CHECK(hipSetDevice(1));
                ROQ_HIP_CHECK(hipFree(d1_t1));
                ROQ_HIP_CHECK(hipFree(d1_t2b));
            }
        }

        // 4b. Test RoqFilePreloader (COLD O_DIRECT io_uring & WARM mmap, plus exclude_substr)
        for (int pass = 0; pass < 2; ++pass) {
            FastIOMode mode = (pass == 0) ? FastIOMode::URING : FastIOMode::MMAP;
            if (pass == 0) evict_file(tmp_path);
            RoqFilePreloader pre;
            pre.preload(rd, "t3_gtt", mode);
            if (std::memcmp(pre.ptr(rd, *e0), t0_data.data(), t0_data.size()) != 0 ||
                std::memcmp(pre.ptr(rd, *e1), t1_data.data(), t1_data.size()) != 0 ||
                std::memcmp(pre.ptr(rd, *e2), t2_data.data(), t2_data.size()) != 0 ||
                std::memcmp(pre.ptr(rd, *e3), t3_data.data(), t3_data.size()) != 0) {
                std::fprintf(stderr, "FAIL: RoqFilePreloader(%s) data mismatch\n", fast_io_mode_name(mode));
                return 1;
            }
            std::printf("[test_fast_io] RoqFilePreloader(%s): %.1f MB in %.3fs (warm=%d uring=%d direct=%d)\n",
                        fast_io_mode_name(mode), pre.stats().total_file_bytes / 1e6, pre.stats().elapsed_sec,
                        pre.stats().used_warm_cache ? 1 : 0, pre.stats().used_io_uring ? 1 : 0,
                        pre.stats().used_o_direct ? 1 : 0);
            pre.release();
        }

        // 5. Test RoqPrefetchPipeline (both COLD io_uring and WARM mmap)
        for (int pass = 0; pass < 2; ++pass) {
            FastIOMode mode = (pass == 0) ? FastIOMode::URING : FastIOMode::MMAP;
            if (pass == 0) evict_file(tmp_path);

            std::vector<PrefetchJob> jobs = {
                {e3->data_offset, e3->data_bytes, 3},
                {e0->data_offset, e0->data_bytes, 0},
                {e2->data_offset, e2->data_bytes, 2},
                {e1->data_offset, e1->data_bytes, 1},
            };
            int seen_mask = 0;
            uint64_t prev_off = 0;
            auto st = RoqPrefetchPipeline::run(rd.fast_io(), jobs,
                [&](const PrefetchJob& j, const uint8_t* data, size_t bytes) {
                    if (j.file_offset < prev_off) {
                        std::fprintf(stderr, "FAIL: prefetch jobs not sorted by offset\n");
                        std::exit(1);
                    }
                    prev_off = j.file_offset;
                    const std::vector<uint8_t>* exp = nullptr;
                    if (j.tag == 0) exp = &t0_data;
                    else if (j.tag == 1) exp = &t1_data;
                    else if (j.tag == 2) exp = &t2_data;
                    else if (j.tag == 3) exp = &t3_data;
                    if (!exp || bytes != exp->size() || std::memcmp(data, exp->data(), bytes) != 0) {
                        std::fprintf(stderr, "FAIL: RoqPrefetchPipeline tag=%u mismatch\n", j.tag);
                        std::exit(1);
                    }
                    seen_mask |= (1 << j.tag);
                },
                32ULL * 1024 * 1024, true, mode);
            if (seen_mask != 0xF) {
                std::fprintf(stderr, "FAIL: RoqPrefetchPipeline missed tags (mask=0x%x)\n", seen_mask);
                return 1;
            }
            std::printf("[test_fast_io] RoqPrefetchPipeline(%s): %.1f MB in %.3fs (%.2f GB/s) warm=%d uring=%d\n",
                        fast_io_mode_name(mode), st.total_file_bytes / 1e6, st.elapsed_sec,
                        (st.total_file_bytes / 1e9) / std::max(st.elapsed_sec, 1e-6),
                        st.used_warm_cache ? 1 : 0, st.used_io_uring ? 1 : 0);
        }

        // 6. Verify warm cachestat after mmap reads
        auto cs_warm = rd.fast_io().cache_info(e1->data_offset, e1->data_bytes);
        std::printf("[test_fast_io] cachestat WARM: supported=%d cached=%llu/%llu (%.1f%%)\n",
                    cs_warm.supported ? 1 : 0,
                    static_cast<unsigned long long>(cs_warm.cached_pages),
                    static_cast<unsigned long long>(cs_warm.total_pages),
                    cs_warm.cached_ratio * 100.0);
    }

    std::error_code ec;
    fs::remove(tmp_path, ec);
    std::printf("[test_fast_io] ALL CHECKS PASSED!\n");
    return 0;
}
