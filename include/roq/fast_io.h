// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime_api.h>

namespace roq {

class RoqReader;
struct TensorEntry;

// ============================================================================
// FutureTensor-Style Fast Weight Loader (Pure Linux io_uring + cachestat + P2P)
// Zero external dependencies (raw Linux syscalls on kernel >= 5.10 / 6.5+).
//
// Key design principles for AMD RDNA 4 (gfx1201) + NVMe workstations:
//   1. cachestat() oracle: detects OS page-cache residency in microseconds.
//      - WARM (>=75% cached): multi-threaded copy from OS page cache (~30-60 GB/s).
//      - COLD (<75% cached) : O_DIRECT + deep-queue io_uring (QD=64, 2 MiB chunks)
//                             saturating PCIe Gen4 NVMe (~6.5-7.0 GB/s) with ZERO
//                             page-cache bloat or kswapd stalls.
//   2. Persistent 256 MiB (8 x 32 MiB) 4096-aligned hipHostRegister'd DMA ring:
//      overlaps NVMe reads directly into GPU-DMA-ready pinned slots with async
//      hipMemcpyAsync H2D across both R9700 PCIe x16 links simultaneously.
//   3. Read-Once Multi-GPU: replicated tensors are read ONCE from NVMe/cache and
//      fanned out concurrently to GPU 0 + GPU 1 (or copied GPU0->GPU1 via P2P).
// ============================================================================

enum class FastIOMode : uint8_t {
    AUTO  = 0,  // cachestat() decides WARM page-cache vs COLD io_uring O_DIRECT
    URING = 1,  // Force COLD io_uring O_DIRECT (bypass OS page cache)
    MMAP  = 2,  // Force WARM OS page-cache / mmap parallel copy
    PREAD = 3,  // Force plain pread fallback
};

// Reads ROQ_IO_MODE env var ("auto" | "uring" | "direct" | "mmap" | "warm" | "pread")
FastIOMode get_default_fast_io_mode();
const char* fast_io_mode_name(FastIOMode m);

struct CacheStatInfo {
    uint64_t total_pages  = 0;
    uint64_t cached_pages = 0;
    double   cached_ratio = 0.0;
    bool     supported    = false;
};

// Query Linux SYS_cachestat (__NR_cachestat = 451 on x86_64, kernel 6.5+)
CacheStatInfo query_cachestat(int fd, uint64_t offset, uint64_t length);

struct ReadRange {
    uint64_t offset = 0;
    void*    dst    = nullptr;
    size_t   bytes  = 0;
};

// Multi-threaded memcpy utilizing Threadripper/EPYC DDR4/DDR5 bandwidth for >= 4 MiB buffers
void parallel_memcpy(void* dst, const void* src, size_t bytes, int max_threads = 16);

// 4096-aligned host memory buffer (RAII, optional hipHostRegister pinning)
struct AlignedHostBuf {
    uint8_t* ptr      = nullptr;
    size_t   capacity = 0;
    bool     pinned   = false;

    AlignedHostBuf() = default;
    ~AlignedHostBuf();
    AlignedHostBuf(const AlignedHostBuf&) = delete;
    AlignedHostBuf& operator=(const AlignedHostBuf&) = delete;
    AlignedHostBuf(AlignedHostBuf&& o) noexcept;
    AlignedHostBuf& operator=(AlignedHostBuf&& o) noexcept;

    void allocate(size_t bytes, bool register_hip = false);
    void release();
};

// Pure-syscall Linux io_uring reader (single-issuer per instance; zero liburing dep)
class IoUringRing {
public:
    explicit IoUringRing(uint32_t queue_depth = 64);
    ~IoUringRing();
    IoUringRing(const IoUringRing&) = delete;
    IoUringRing& operator=(const IoUringRing&) = delete;

    bool available() const { return ring_fd_ >= 0; }
    uint32_t queue_depth() const { return qd_; }

    // Submit and complete all ranges in parallel (splitting large ranges into chunk_bytes).
    // Returns true on complete success; returns false on hard I/O error (e.g. O_DIRECT EINVAL/EFAULT).
    bool read_bulk(int fd, const ReadRange* ranges, size_t count,
                   size_t chunk_bytes = 1ULL * 1024 * 1024);

    // Zero-drain pipelined multi-batch reader: keeps NVMe QD saturated continuously across
    // multiple slot batches without draining between slots!
    // - acquire_next_batch(out_ranges, out_batch_id): called whenever the ring can accept more
    //   work (and fewer than max_active_batches are currently in-flight); returns true if a batch
    //   was provided, false if no more batches (or caller wants to wait for a completion first).
    // - on_batch_complete(batch_id): called immediately when all reads of batch_id finish.
    bool read_pipelined(int fd,
                        int max_active_batches,
                        const std::function<bool(std::vector<ReadRange>& out_ranges, int& out_batch_id)>& acquire_next_batch,
                        const std::function<void(int batch_id)>& on_batch_complete,
                        size_t chunk_bytes = 1ULL * 1024 * 1024);

private:
    int      ring_fd_       = -1;
    uint32_t qd_            = 0;
    void*    sq_ring_ptr_   = nullptr;
    size_t   sq_ring_sz_    = 0;
    void*    cq_ring_ptr_   = nullptr;
    size_t   cq_ring_sz_    = 0;
    bool     single_mmap_   = false;
    void*    sqes_ptr_      = nullptr;
    size_t   sqes_sz_       = 0;

    uint32_t* sq_head_      = nullptr;
    uint32_t* sq_tail_      = nullptr;
    uint32_t* sq_mask_      = nullptr;
    uint32_t* sq_flags_     = nullptr;
    uint32_t* sq_array_     = nullptr;
    uint32_t* cq_head_      = nullptr;
    uint32_t* cq_tail_      = nullptr;
    uint32_t* cq_mask_      = nullptr;
    void*     cqes_         = nullptr;
};

// Smart file reader combining cachestat(), O_DIRECT io_uring, and warm parallel mmap copy.
// Does NOT own fd_buf or mmap_base (borrows them from RoqReader / SafeTensorsDir),
// owns an optional O_DIRECT fd for cold zero-page-cache NVMe streaming.
class FastFileReader {
public:
    FastFileReader(const std::string& path, int fd_buf, const void* mmap_base, size_t file_size);
    ~FastFileReader();
    FastFileReader(const FastFileReader&) = delete;
    FastFileReader& operator=(const FastFileReader&) = delete;

    int         fd_buffered() const { return fd_buf_; }
    int         fd_direct()   const { return fd_direct_; }
    const void* mmap_base()   const { return mmap_base_; }
    size_t      file_size()   const { return file_size_; }

    CacheStatInfo cache_info(uint64_t offset, uint64_t length) const;
    bool is_warm(uint64_t offset, uint64_t length, FastIOMode mode = FastIOMode::AUTO,
                 double* out_ratio = nullptr) const;

    // Read arbitrary (offset, bytes) into dst using cachestat() + io_uring O_DIRECT (cold)
    // or multi-threaded mmap copy (warm). Works for ANY alignment of offset/dst/bytes!
    // If ring != nullptr, uses caller's ring (zero setup overhead); otherwise uses an internal ring.
    void read_smart(uint64_t file_offset, void* dst, size_t bytes,
                    bool evict_if_buffered = false,
                    FastIOMode mode = FastIOMode::AUTO,
                    IoUringRing* ring = nullptr) const;

    // Read multiple ranges in one sorted io_uring submission batch (keeps NVMe QD=64 full!).
    void read_batch_smart(const std::vector<ReadRange>& ranges,
                          bool evict_if_buffered = false,
                          FastIOMode mode = FastIOMode::AUTO,
                          IoUringRing* ring = nullptr) const;

private:
    void read_cold_direct_or_buf(uint64_t file_offset, void* dst, size_t bytes,
                                 bool evict_if_buffered, IoUringRing* ring) const;

    int         fd_buf_    = -1;
    int         fd_direct_ = -1;
    const void* mmap_base_ = nullptr;
    size_t      file_size_ = 0;
    mutable std::atomic<bool> direct_ok_{true};
    mutable std::mutex        ring_mtx_;
    mutable std::unique_ptr<IoUringRing> shared_ring_;
};

// Descriptor for a zero-transform transfer from file directly to GPU VRAM (or GTT host slab)
struct DirectGpuTransfer {
    uint64_t file_offset  = 0;
    size_t   bytes        = 0;
    void*    d_dst0       = nullptr; // Primary destination (VRAM on rank0, or host ptr if dst0_is_host)
    void*    d_dst1       = nullptr; // Optional second destination (VRAM on rank1 for Read-Once replication!)
    int      rank0        = 0;       // HIP device ID for d_dst0
    int      rank1        = 1;       // HIP device ID for d_dst1 (when d_dst1 != nullptr)
    bool     dst0_is_host = false;   // True if d_dst0 is already pinned GTT / host RAM (skip H2D)
    bool     dst1_is_host = false;   // True if d_dst1 is already host RAM
};

struct TransferStats {
    size_t total_file_bytes  = 0;    // Unique bytes read from disk/cache (Read-Once!)
    size_t total_gpu_bytes   = 0;    // Total bytes delivered to GPUs (counts replicated copies)
    double elapsed_sec       = 0.0;
    double cached_ratio      = 0.0;
    bool   used_warm_cache   = false;
    bool   used_io_uring     = false;
    bool   used_o_direct     = false;
};

// Persistent 256 MiB (8 x 32 MiB) 4096-aligned hipHostRegister'd DMA ring + per-GPU async streams.
// Overlaps NVMe io_uring O_DIRECT reads with simultaneous dual-R9700 hipMemcpyAsync H2D!
class DualGpuAsyncUploader {
public:
    static constexpr int    kNumSlots   = 8;
    static constexpr size_t kSlotBytes  = 32ULL * 1024 * 1024; // 32 MiB per slot (256 MiB total)

    explicit DualGpuAsyncUploader(int tp_size, int num_slots = kNumSlots, size_t slot_bytes = kSlotBytes);
    ~DualGpuAsyncUploader();
    DualGpuAsyncUploader(const DualGpuAsyncUploader&) = delete;
    DualGpuAsyncUploader& operator=(const DualGpuAsyncUploader&) = delete;

    // Stream a batch of zero-transform file->GPU/GTT transfers sorted in ascending file offset order.
    // Replicated tensors (d_dst0 != nullptr && d_dst1 != nullptr) are read ONCE and DMA'd to BOTH GPUs!
    TransferStats stream_batch(const FastFileReader& reader,
                               std::vector<DirectGpuTransfer> transfers,
                               FastIOMode mode = FastIOMode::AUTO);

    // Async upload from an already-transformed host buffer (sliced/repacked) through the pinned ring.
    // Thread-safe (serialized internally on slot acquisition; GPU DMA remains asynchronous!).
    void upload_host_async(int rank, void* d_dst, const void* h_src, size_t bytes);

    // Read-Once host upload to BOTH GPU 0 and GPU 1 simultaneously from one pinned staging pass!
    void upload_host_replicated_async(void* d_dst0, void* d_dst1, const void* h_src, size_t bytes);

    // Interleaved dual-GPU async upload of two independent rank buffers (saturates both PCIe x16 links!)
    void upload_host_pair_async(void* d_dst0, const void* h_src0, size_t bytes0,
                                void* d_dst1, const void* h_src1, size_t bytes1);

    // Direct GPU0->GPU1 PCIe P2P async copy (when weight already lives on src_rank VRAM)
    void copy_peer_async(int dst_rank, void* d_dst, int src_rank, const void* d_src, size_t bytes);

    // Wait for all queued async H2D / P2P transfers on all ranks to finish
    void sync_all();

    int tp_size() const { return tp_size_; }

private:
    int acquire_slot();
    void record_slot_events(int slot, bool used0, bool used1);

    int tp_size_ = 1;
    int num_slots_ = kNumSlots;
    size_t slot_bytes_ = kSlotBytes;
    hipStream_t streams_[2] = {nullptr, nullptr};

    struct Slot {
        AlignedHostBuf buf;
        hipEvent_t ev[2] = {nullptr, nullptr};
        bool active[2] = {false, false};
    };
    std::vector<Slot> slots_;
    int next_slot_ = 0;
    std::mutex slot_mtx_;
};

// ============================================================================
// 2-Thread Producer-Consumer Prefetch Pipeline for CPU-Sliced / Repacked Tensors
// Reads each tensor ONCE in ascending file-offset order via io_uring O_DIRECT (cold)
// or warm page-cache parallel copy, prefetching ahead while the consumer slices/repacks
// BOTH TP ranks in parallel and uploads via DualGpuAsyncUploader!
// ============================================================================
struct PrefetchJob {
    uint64_t file_offset = 0;
    size_t   bytes       = 0;
    uint32_t tag         = 0;   // caller-assigned ID (e.g. tensor/layer index)
};

class RoqPrefetchPipeline {
public:
    // Executes jobs in ascending file_offset order (if sort_by_offset=true).
    // Producer prefetches upcoming jobs up to max_inflight_bytes (always allowing >=2 jobs in flight
    // so NVMe stays 100% saturated even on 1-2 GB MoE expert tensors!).
    static TransferStats run(const FastFileReader& reader,
                             std::vector<PrefetchJob> jobs,
                             const std::function<void(const PrefetchJob& job, const uint8_t* data, size_t bytes)>& consumer,
                             size_t max_inflight_bytes = 512ULL * 1024 * 1024,
                             bool sort_by_offset = true,
                             FastIOMode mode = FastIOMode::AUTO);
};

// One-line Read-Once preloader for <= 32 GB checkpoints (Qwen4, Inkling-2, LFM2.5, LFM3):
// - WARM (cachestat >= 75%): zero-copy mmap pointers in microseconds.
// - COLD (< 75%)           : single sorted O_DIRECT io_uring sweep into one 4096-aligned slab.
class RoqFilePreloader {
public:
    void preload(const RoqReader& rd, const char* exclude_substr = nullptr,
                 FastIOMode mode = FastIOMode::AUTO);
    const void* ptr(const RoqReader& rd, const TensorEntry& e) const;
    void release();
    const TransferStats& stats() const { return stats_; }

private:
    AlignedHostBuf slab_;
    std::unordered_map<const TensorEntry*, const uint8_t*> map_;
    TransferStats stats_{};
};

} // namespace roq
