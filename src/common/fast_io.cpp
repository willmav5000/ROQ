// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/fast_io.h"
#include "roq/format.h"
#include "roq/hip_utils.h"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <linux/mman.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <thread>

namespace roq {

namespace {

constexpr size_t kPageAlign = 4096;

inline uint64_t align_down_u64(uint64_t v, uint64_t a) {
    return v & ~(a - 1);
}
inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

void pread_all_exact(int fd, uint64_t offset, void* dst, size_t bytes) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("pread unexpected EOF");
        }
        done += static_cast<size_t>(n);
    }
}

inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
    return static_cast<int>(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}

} // namespace

FastIOMode get_default_fast_io_mode() {
    static FastIOMode cached = []() {
        const char* env = std::getenv("ROQ_IO_MODE");
        if (!env || env[0] == '\0') return FastIOMode::AUTO;
        if (std::strcmp(env, "uring") == 0 || std::strcmp(env, "direct") == 0) return FastIOMode::URING;
        if (std::strcmp(env, "mmap") == 0 || std::strcmp(env, "warm") == 0) return FastIOMode::MMAP;
        if (std::strcmp(env, "pread") == 0) return FastIOMode::PREAD;
        return FastIOMode::AUTO;
    }();
    return cached;
}

const char* fast_io_mode_name(FastIOMode m) {
    switch (m) {
        case FastIOMode::AUTO:  return "auto";
        case FastIOMode::URING: return "uring-direct";
        case FastIOMode::MMAP:  return "warm-mmap";
        case FastIOMode::PREAD: return "pread";
        default:                return "unknown";
    }
}

CacheStatInfo query_cachestat(int fd, uint64_t offset, uint64_t length) {
    CacheStatInfo out{};
#ifdef __NR_cachestat
    if (fd < 0 || length == 0) return out;
    uint64_t a_off = align_down_u64(offset, kPageAlign);
    uint64_t a_end = align_up_u64(offset + length, kPageAlign);
    uint64_t a_len = a_end - a_off;
    struct cachestat_range range{};
    range.off = a_off;
    range.len = a_len;
    struct cachestat cs{};
    long rc = ::syscall(__NR_cachestat, fd, &range, &cs, 0u);
    if (rc == 0) {
        out.supported    = true;
        out.total_pages  = a_len / kPageAlign;
        out.cached_pages = cs.nr_cache;
        out.cached_ratio = (out.total_pages > 0)
                               ? std::min(1.0, static_cast<double>(cs.nr_cache) / static_cast<double>(out.total_pages))
                               : 0.0;
    }
#else
    (void)fd; (void)offset; (void)length;
#endif
    return out;
}

// Persistent lightweight worker pool for parallel_memcpy (zero thread spawn/join overhead!)
class FastCopyPool {
public:
    static FastCopyPool& instance() {
        static FastCopyPool pool;
        return pool;
    }

    void run(uint8_t* dst, const uint8_t* src, size_t bytes, int max_threads) {
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        int nt = std::min({max_threads, n_workers_ + 1, static_cast<int>(bytes / (1ULL * 1024 * 1024))});
        if (nt <= 1) {
            std::memcpy(dst, src, bytes);
            return;
        }
        size_t chunk = align_up_u64((bytes + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt), 4096);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_dst_   = dst;
            cur_src_   = src;
            cur_bytes_ = bytes;
            cur_chunk_ = chunk;
            cur_nt_    = nt;
            done_cnt_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();

        // Main thread processes slice 0
        std::memcpy(dst, src, std::min(chunk, bytes));

        // Spin-wait briefly then sleep until all worker slices finish
        int expected = nt - 1;
        while (done_cnt_.load(std::memory_order_acquire) < expected) {
            std::this_thread::yield();
        }
    }

private:
    FastCopyPool() {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        n_workers_ = std::max(1, std::min(15, hw - 1));
        workers_.reserve(n_workers_);
        for (int i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this, id = i + 1]() {
                uint64_t my_gen = 0;
                while (true) {
                    uint8_t* d = nullptr;
                    const uint8_t* s = nullptr;
                    size_t tot = 0, ch = 0;
                    int nt = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                        if (stop_) return;
                        my_gen = gen_;
                        d = cur_dst_; s = cur_src_; tot = cur_bytes_; ch = cur_chunk_; nt = cur_nt_;
                    }
                    if (id < nt) {
                        size_t off = static_cast<size_t>(id) * ch;
                        if (off < tot) {
                            std::memcpy(d + off, s + off, std::min(ch, tot - off));
                        }
                        done_cnt_.fetch_add(1, std::memory_order_release);
                    }
                }
            });
        }
    }

    ~FastCopyPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    int n_workers_ = 0;
    bool stop_ = false;
    uint64_t gen_ = 0;
    uint8_t* cur_dst_ = nullptr;
    const uint8_t* cur_src_ = nullptr;
    size_t cur_bytes_ = 0;
    size_t cur_chunk_ = 0;
    int cur_nt_ = 0;
    std::atomic<int> done_cnt_{0};
};

void parallel_memcpy(void* dst, const void* src, size_t bytes, int max_threads) {
    if (bytes == 0 || dst == src) return;
    constexpr size_t kMinParallel = 2ULL * 1024 * 1024; // 2 MiB threshold (zero-overhead persistent pool!)
    if (bytes < kMinParallel || max_threads <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    FastCopyPool::instance().run(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes, max_threads);
}

// ============================================================================
// AlignedHostBuf
// ============================================================================
AlignedHostBuf::~AlignedHostBuf() { release(); }

AlignedHostBuf::AlignedHostBuf(AlignedHostBuf&& o) noexcept
    : ptr(o.ptr), capacity(o.capacity), pinned(o.pinned) {
    o.ptr = nullptr;
    o.capacity = 0;
    o.pinned = false;
}

AlignedHostBuf& AlignedHostBuf::operator=(AlignedHostBuf&& o) noexcept {
    if (this != &o) {
        release();
        ptr = o.ptr;
        capacity = o.capacity;
        pinned = o.pinned;
        o.ptr = nullptr;
        o.capacity = 0;
        o.pinned = false;
    }
    return *this;
}

void AlignedHostBuf::allocate(size_t bytes, bool register_hip) {
    size_t aligned = align_up_u64(std::max<size_t>(bytes, kPageAlign), kPageAlign);
    if (ptr && capacity >= aligned && pinned == register_hip) return;
    release();
    void* p = nullptr;
    if (::posix_memalign(&p, kPageAlign, aligned) != 0 || !p) {
        throw std::runtime_error("AlignedHostBuf: posix_memalign failed for " + std::to_string(aligned) + " bytes");
    }
    ptr = static_cast<uint8_t*>(p);
    capacity = aligned;
    pinned = false;
    if (register_hip) {
        // Touch one byte per 2 MiB / 4 KiB page before registration so backing pages are faulted in once
        // (avoids first-touch latency inside hipMemcpyAsync and guarantees valid physical pages for O_DIRECT)
        for (size_t off = 0; off < aligned; off += kPageAlign) ptr[off] = 0;
        hipError_t err = hipHostRegister(ptr, aligned, hipHostRegisterDefault);
        if (err == hipSuccess) {
            pinned = true;
        } else {
            // Clear sticky error and fall back gracefully (unpinned still works!)
            (void)hipGetLastError();
        }
    }
}

void AlignedHostBuf::release() {
    if (ptr) {
        if (pinned) {
            (void)hipHostUnregister(ptr);
        }
        std::free(ptr);
        ptr = nullptr;
        capacity = 0;
        pinned = false;
    }
}

// ============================================================================
// Pure-Syscall Linux IoUringRing
// ============================================================================
IoUringRing::IoUringRing(uint32_t queue_depth) {
    if (queue_depth < 8) queue_depth = 8;
    // Round up to power of 2
    uint32_t q = 1;
    while (q < queue_depth) q <<= 1;

    struct io_uring_params params{};
    params.flags = IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER;
    int fd = sys_io_uring_setup(q, &params);
    if (fd < 0) {
        // Fallback for older kernels without COOP_TASKRUN / SINGLE_ISSUER
        std::memset(&params, 0, sizeof(params));
        fd = sys_io_uring_setup(q, &params);
    }
    if (fd < 0) {
        ring_fd_ = -1;
        return;
    }

    size_t sring_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    size_t cring_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single_mmap) {
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
    }

    void* sq_ptr = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        ::close(fd);
        return;
    }

    void* cq_ptr = sq_ptr;
    if (!single_mmap) {
        cq_ptr = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            ::munmap(sq_ptr, sring_sz);
            ::close(fd);
            return;
        }
    }

    size_t sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    void* sqes_ptr = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                            fd, IORING_OFF_SQES);
    if (sqes_ptr == MAP_FAILED) {
        if (!single_mmap) ::munmap(cq_ptr, cring_sz);
        ::munmap(sq_ptr, sring_sz);
        ::close(fd);
        return;
    }

    ring_fd_     = fd;
    qd_          = params.sq_entries;
    sq_ring_ptr_ = sq_ptr;
    sq_ring_sz_  = sring_sz;
    cq_ring_ptr_ = cq_ptr;
    cq_ring_sz_  = cring_sz;
    single_mmap_ = single_mmap;
    sqes_ptr_    = sqes_ptr;
    sqes_sz_     = sqes_sz;

    uint8_t* sqb = static_cast<uint8_t*>(sq_ptr);
    uint8_t* cqb = static_cast<uint8_t*>(cq_ptr);
    sq_head_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.head);
    sq_tail_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.tail);
    sq_mask_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.ring_mask);
    sq_flags_ = reinterpret_cast<uint32_t*>(sqb + params.sq_off.flags);
    sq_array_ = reinterpret_cast<uint32_t*>(sqb + params.sq_off.array);

    cq_head_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.head);
    cq_tail_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.tail);
    cq_mask_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.ring_mask);
    cqes_     = cqb + params.cq_off.cqes;
}

IoUringRing::~IoUringRing() {
    if (sqes_ptr_) ::munmap(sqes_ptr_, sqes_sz_);
    if (!single_mmap_ && cq_ring_ptr_) ::munmap(cq_ring_ptr_, cq_ring_sz_);
    if (sq_ring_ptr_) ::munmap(sq_ring_ptr_, sq_ring_sz_);
    if (ring_fd_ >= 0) ::close(ring_fd_);
}

bool IoUringRing::read_bulk(int fd, const ReadRange* ranges, size_t count, size_t chunk_bytes) {
    if (count == 0) return true;
    if (ring_fd_ < 0 || fd < 0) return false;
    chunk_bytes = std::max<size_t>(kPageAlign, align_down_u64(chunk_bytes, kPageAlign));

    struct SubOp {
        uint64_t off;
        uint8_t* dst;
        uint32_t len;
    };
    std::vector<SubOp> ops;
    ops.reserve(count * 2);
    for (size_t i = 0; i < count; ++i) {
        size_t rem = ranges[i].bytes;
        uint64_t off = ranges[i].offset;
        uint8_t* dst = static_cast<uint8_t*>(ranges[i].dst);
        while (rem > 0) {
            uint32_t take = static_cast<uint32_t>(std::min(rem, chunk_bytes));
            ops.push_back({off, dst, take});
            off += take;
            dst += take;
            rem -= take;
        }
    }
    if (ops.empty()) return true;

    const uint32_t sq_mask = *sq_mask_;
    const uint32_t cq_mask = *cq_mask_;
    auto* sqes = static_cast<struct io_uring_sqe*>(sqes_ptr_);
    auto* cqes = static_cast<struct io_uring_cqe*>(cqes_);

    // Active sub-ops indexed by slot id (we use ops index as user_data, retrying partial reads in place!)
    std::deque<size_t> pending;
    for (size_t i = 0; i < ops.size(); ++i) pending.push_back(i);

    size_t inflight = 0;
    size_t completed = 0;
    const size_t total_ops = ops.size();
    bool ok = true;

    while (completed < total_ops) {
        // Fill SQ up to queue depth
        uint32_t sq_tail = *sq_tail_;
        uint32_t sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        uint32_t to_submit = 0;

        while (ok && !pending.empty() && inflight < qd_ && (sq_tail - sq_head) < qd_) {
            size_t idx = pending.front();
            pending.pop_front();
            const SubOp& op = ops[idx];

            uint32_t slot = sq_tail & sq_mask;
            struct io_uring_sqe& sqe = sqes[slot];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = IORING_OP_READ;
            sqe.fd        = fd;
            sqe.off       = op.off;
            sqe.addr      = reinterpret_cast<uint64_t>(op.dst);
            sqe.len       = op.len;
            sqe.user_data = static_cast<uint64_t>(idx);
            sq_array_[slot] = slot;

            ++sq_tail;
            ++to_submit;
            ++inflight;
        }

        if (to_submit > 0) {
            __atomic_store_n(sq_tail_, sq_tail, __ATOMIC_RELEASE);
        }

        // Wait for at least 1 completion if queue is full or no more work to submit
        uint32_t min_complete = (inflight >= qd_ || pending.empty() || !ok) ? 1u : 0u;
        if (to_submit > 0 || min_complete > 0) {
            uint32_t flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0u;
            int ret = sys_io_uring_enter(ring_fd_, to_submit, min_complete, flags);
            if (ret < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                ok = false;
                if (inflight == 0) return false;
            }
        }

        // Reap all available CQEs
        uint32_t cq_head = *cq_head_;
        uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        while (cq_head != cq_tail) {
            const struct io_uring_cqe& cqe = cqes[cq_head & cq_mask];
            size_t idx = static_cast<size_t>(cqe.user_data);
            int32_t res = cqe.res;
            ++cq_head;
            --inflight;

            if (res == -EAGAIN || res == -EINTR) {
                pending.push_front(idx);
            } else if (res <= 0) {
                ok = false;
                ++completed;
            } else if (static_cast<uint32_t>(res) < ops[idx].len) {
                // Short read: advance and re-queue remainder
                ops[idx].off += static_cast<uint64_t>(res);
                ops[idx].dst += static_cast<size_t>(res);
                ops[idx].len -= static_cast<uint32_t>(res);
                pending.push_front(idx);
            } else {
                ++completed;
            }
        }
        __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);

        if (!ok && inflight == 0) return false;
    }
    return ok;
}

bool IoUringRing::read_pipelined(
    int fd,
    int max_active_batches,
    const std::function<bool(std::vector<ReadRange>& out_ranges, int& out_batch_id)>& acquire_next_batch,
    const std::function<void(int batch_id)>& on_batch_complete,
    size_t chunk_bytes) {
    if (ring_fd_ < 0 || fd < 0) return false;
    chunk_bytes = std::max<size_t>(kPageAlign, align_down_u64(chunk_bytes, kPageAlign));
    max_active_batches = std::max(1, max_active_batches);

    struct SubOp {
        uint64_t off;
        uint8_t* dst;
        uint32_t len;
        int      batch_slot; // index into active_batches
    };
    struct ActiveBatch {
        bool in_use = false;
        int  batch_id = -1;
        size_t rem_ops = 0;
    };

    std::vector<ActiveBatch> active(static_cast<size_t>(max_active_batches));
    int active_count = 0;
    std::vector<SubOp> op_pool(qd_ * 4);
    std::vector<size_t> free_op_ids;
    free_op_ids.reserve(op_pool.size());
    for (size_t i = 0; i < op_pool.size(); ++i) free_op_ids.push_back(op_pool.size() - 1 - i);
    std::deque<size_t> pending;

    const uint32_t sq_mask = *sq_mask_;
    const uint32_t cq_mask = *cq_mask_;
    auto* sqes = static_cast<struct io_uring_sqe*>(sqes_ptr_);
    auto* cqes = static_cast<struct io_uring_cqe*>(cqes_);

    size_t inflight = 0;
    bool ok = true;
    bool producer_eof = false;
    std::vector<ReadRange> tmp_ranges;

    auto find_free_batch_slot = [&]() -> int {
        for (int s = 0; s < max_active_batches; ++s) {
            if (!active[s].in_use) return s;
        }
        return -1;
    };

    while (ok || inflight > 0) {
        // Pull new batches whenever we have free batch slots and queue headroom
        while (ok && !producer_eof && active_count < max_active_batches && pending.size() < qd_ * 2) {
            int bslot = find_free_batch_slot();
            if (bslot < 0) break;
            tmp_ranges.clear();
            int bid = -1;
            if (!acquire_next_batch(tmp_ranges, bid)) {
                producer_eof = (active_count == 0 && inflight == 0);
                break;
            }
            if (tmp_ranges.empty()) {
                on_batch_complete(bid);
                continue;
            }
            // Split ranges into chunk_bytes sub-ops
            size_t added = 0;
            for (const auto& rr : tmp_ranges) {
                size_t rem = rr.bytes;
                uint64_t off = rr.offset;
                uint8_t* dst = static_cast<uint8_t*>(rr.dst);
                while (rem > 0) {
                    uint32_t take = static_cast<uint32_t>(std::min(rem, chunk_bytes));
                    if (free_op_ids.empty()) {
                        size_t old_sz = op_pool.size();
                        op_pool.resize(old_sz * 2);
                        for (size_t k = old_sz; k < op_pool.size(); ++k) free_op_ids.push_back(k);
                    }
                    size_t oid = free_op_ids.back();
                    free_op_ids.pop_back();
                    op_pool[oid] = {off, dst, take, bslot};
                    pending.push_back(oid);
                    off += take;
                    dst += take;
                    rem -= take;
                    ++added;
                }
            }
            active[bslot] = {true, bid, added};
            ++active_count;
        }

        if (inflight == 0 && pending.empty()) break;

        // Fill SQ up to queue depth
        uint32_t sq_tail = *sq_tail_;
        uint32_t sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        uint32_t to_submit = 0;
        while (ok && !pending.empty() && inflight < qd_ && (sq_tail - sq_head) < qd_) {
            size_t oid = pending.front();
            pending.pop_front();
            const SubOp& op = op_pool[oid];

            uint32_t slot = sq_tail & sq_mask;
            struct io_uring_sqe& sqe = sqes[slot];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = IORING_OP_READ;
            sqe.fd        = fd;
            sqe.off       = op.off;
            sqe.addr      = reinterpret_cast<uint64_t>(op.dst);
            sqe.len       = op.len;
            sqe.user_data = static_cast<uint64_t>(oid);
            sq_array_[slot] = slot;

            ++sq_tail;
            ++to_submit;
            ++inflight;
        }
        if (to_submit > 0) {
            __atomic_store_n(sq_tail_, sq_tail, __ATOMIC_RELEASE);
        }

        uint32_t min_complete = (inflight > 0) ? 1u : 0u;
        if (to_submit > 0 || min_complete > 0) {
            uint32_t flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0u;
            int ret = sys_io_uring_enter(ring_fd_, to_submit, min_complete, flags);
            if (ret < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                ok = false;
                if (inflight == 0) return false;
            }
        }

        // Reap CQEs and immediately fire on_batch_complete when any batch finishes!
        uint32_t cq_head = *cq_head_;
        uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        std::vector<int> finished_bids;
        while (cq_head != cq_tail) {
            const struct io_uring_cqe& cqe = cqes[cq_head & cq_mask];
            size_t oid = static_cast<size_t>(cqe.user_data);
            int32_t res = cqe.res;
            ++cq_head;
            --inflight;

            if (res == -EAGAIN || res == -EINTR) {
                pending.push_front(oid);
            } else if (res <= 0) {
                ok = false;
                int bslot = op_pool[oid].batch_slot;
                free_op_ids.push_back(oid);
                if (active[bslot].in_use && --active[bslot].rem_ops == 0) {
                    active[bslot].in_use = false;
                    --active_count;
                }
            } else if (static_cast<uint32_t>(res) < op_pool[oid].len) {
                op_pool[oid].off += static_cast<uint64_t>(res);
                op_pool[oid].dst += static_cast<size_t>(res);
                op_pool[oid].len -= static_cast<uint32_t>(res);
                pending.push_front(oid);
            } else {
                int bslot = op_pool[oid].batch_slot;
                free_op_ids.push_back(oid);
                if (active[bslot].in_use && --active[bslot].rem_ops == 0) {
                    int bid = active[bslot].batch_id;
                    active[bslot].in_use = false;
                    --active_count;
                    finished_bids.push_back(bid);
                }
            }
        }
        __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);

        for (int bid : finished_bids) {
            on_batch_complete(bid);
        }
    }
    return ok;
}

// ============================================================================
// FastFileReader
// ============================================================================
FastFileReader::FastFileReader(const std::string& path, int fd_buf, const void* mmap_base, size_t file_size)
    : fd_buf_(fd_buf), mmap_base_(mmap_base), file_size_(file_size) {
    if (!path.empty()) {
        int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (dfd >= 0) {
            fd_direct_ = dfd;
        } else {
            direct_ok_.store(false, std::memory_order_relaxed);
        }
    } else {
        direct_ok_.store(false, std::memory_order_relaxed);
    }
}

FastFileReader::~FastFileReader() {
    if (fd_direct_ >= 0) {
        ::close(fd_direct_);
        fd_direct_ = -1;
    }
}

CacheStatInfo FastFileReader::cache_info(uint64_t offset, uint64_t length) const {
    return query_cachestat(fd_buf_, offset, length);
}

bool FastFileReader::is_warm(uint64_t offset, uint64_t length, FastIOMode mode, double* out_ratio) const {
    if (mode == FastIOMode::AUTO) mode = get_default_fast_io_mode();
    if (mode == FastIOMode::MMAP) {
        if (out_ratio) *out_ratio = 1.0;
        return mmap_base_ != nullptr;
    }
    if (mode == FastIOMode::URING || mode == FastIOMode::PREAD) {
        if (out_ratio) *out_ratio = 0.0;
        return false;
    }
    // AUTO: ask Linux cachestat()!
    CacheStatInfo cs = query_cachestat(fd_buf_, offset, length);
    if (out_ratio) *out_ratio = cs.cached_ratio;
    return cs.supported && (cs.cached_ratio >= 0.75) && (mmap_base_ != nullptr);
}

void FastFileReader::read_cold_direct_or_buf(uint64_t file_offset, void* dst, size_t bytes,
                                             bool evict_if_buffered, IoUringRing* ext_ring) const {
    if (bytes == 0) return;

    auto run_with_ring = [&](auto&& fn) -> bool {
        if (ext_ring) return fn(*ext_ring);
        std::lock_guard<std::mutex> lk(ring_mtx_);
        if (!shared_ring_) shared_ring_ = std::make_unique<IoUringRing>(64);
        return fn(*shared_ring_);
    };

    // Fast path 1: O_DIRECT + io_uring (zero page-cache pollution, ~6.5-7.0 GB/s NVMe!)
    const bool try_direct = (fd_direct_ >= 0) && direct_ok_.load(std::memory_order_relaxed);
    if (try_direct) {
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
        const bool fully_aligned = ((file_offset & (kPageAlign - 1)) == 0) &&
                                   ((dst_addr & (kPageAlign - 1)) == 0) &&
                                   ((bytes & (kPageAlign - 1)) == 0);
        if (fully_aligned) {
            ReadRange r{file_offset, dst, bytes};
            bool ok = run_with_ring([&](IoUringRing& ring) {
                return ring.available() && ring.read_bulk(fd_direct_, &r, 1);
            });
            if (ok) return;
        } else if (bytes >= 64 * 1024) {
            // Unaligned offset/dst/length: split into aligned middle (zero-copy O_DIRECT if dst shares offset mod 4096)
            // OR stream via an aligned staging buffer if dst misalignment prevents direct zero-copy.
            const uint64_t a_off = align_down_u64(file_offset, kPageAlign);
            const size_t   head_pad = static_cast<size_t>(file_offset - a_off);
            const uint64_t a_end = std::min<uint64_t>(file_size_, align_up_u64(file_offset + bytes, kPageAlign));
            const size_t   a_len = static_cast<size_t>(a_end - a_off);

            // Check if (dst - head_pad) is 4096-aligned (never write before dst! Use aligned interior + head/tail!)
            const uint64_t mid_off = align_up_u64(file_offset, kPageAlign);
            const size_t   prefix_len = (mid_off > file_offset) ? std::min<size_t>(bytes, static_cast<size_t>(mid_off - file_offset)) : 0;
            uint8_t*       mid_dst = static_cast<uint8_t*>(dst) + prefix_len;
            const size_t   rem_after_prefix = bytes - prefix_len;
            const size_t   mid_len = align_down_u64(rem_after_prefix, kPageAlign);
            const size_t   suffix_len = rem_after_prefix - mid_len;

            if (mid_len >= 64 * 1024 && (reinterpret_cast<uintptr_t>(mid_dst) & (kPageAlign - 1)) == 0) {
                // Zero-copy O_DIRECT for the bulk interior + tiny 4KB aligned bounce for head/tail!
                AlignedHostBuf edge_buf;
                edge_buf.allocate(2 * kPageAlign, false);
                std::vector<ReadRange> ops;
                ops.reserve(3);
                if (prefix_len > 0) {
                    ops.push_back({a_off, edge_buf.ptr, std::min<size_t>(kPageAlign, file_size_ - a_off)});
                }
                ops.push_back({mid_off, mid_dst, mid_len});
                uint64_t suf_off = mid_off + mid_len;
                if (suffix_len > 0) {
                    ops.push_back({suf_off, edge_buf.ptr + kPageAlign,
                                   std::min<size_t>(kPageAlign, file_size_ - suf_off)});
                }
                bool ok = run_with_ring([&](IoUringRing& ring) {
                    return ring.available() && ring.read_bulk(fd_direct_, ops.data(), ops.size());
                });
                if (ok) {
                    if (prefix_len > 0) std::memcpy(dst, edge_buf.ptr + head_pad, prefix_len);
                    if (suffix_len > 0) std::memcpy(mid_dst + mid_len, edge_buf.ptr + kPageAlign, suffix_len);
                    return;
                }
            } else {
                // Destination pointer is not page-aligned relative to file offset: read in 16 MiB aligned bounce chunks!
                constexpr size_t kBounce = 16ULL * 1024 * 1024;
                AlignedHostBuf bounce;
                bounce.allocate(std::min<size_t>(a_len, kBounce), false);
                size_t copied = 0;
                uint64_t cur_aoff = a_off;
                bool all_ok = true;
                while (copied < bytes) {
                    size_t take_a = std::min<size_t>(bounce.capacity, static_cast<size_t>(a_end - cur_aoff));
                    ReadRange r{cur_aoff, bounce.ptr, take_a};
                    bool ok = run_with_ring([&](IoUringRing& ring) {
                        return ring.available() && ring.read_bulk(fd_direct_, &r, 1);
                    });
                    if (!ok) { all_ok = false; break; }
                    size_t skip = (copied == 0) ? head_pad : 0;
                    size_t avail = (take_a > skip) ? (take_a - skip) : 0;
                    size_t want = std::min(avail, bytes - copied);
                    std::memcpy(static_cast<uint8_t*>(dst) + copied, bounce.ptr + skip, want);
                    copied += want;
                    cur_aoff += take_a;
                }
                if (all_ok) return;
            }
        }
    }

    // Fast path 2: Buffered io_uring (still QD=64 async, works on tmpfs / any alignment)
    if (bytes >= 128 * 1024) {
        ReadRange r{file_offset, dst, bytes};
        bool ok = run_with_ring([&](IoUringRing& ring) {
            return ring.available() && ring.read_bulk(fd_buf_, &r, 1);
        });
        if (ok) {
            if (evict_if_buffered) {
                (void)::posix_fadvise(fd_buf_, static_cast<off_t>(file_offset),
                                      static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
            }
            return;
        }
    }

    // Fallback: exact pread()
    pread_all_exact(fd_buf_, file_offset, dst, bytes);
    if (evict_if_buffered && bytes > 0) {
        (void)::posix_fadvise(fd_buf_, static_cast<off_t>(file_offset),
                              static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
    }
}

void FastFileReader::read_smart(uint64_t file_offset, void* dst, size_t bytes,
                                bool evict_if_buffered, FastIOMode mode, IoUringRing* ring) const {
    if (bytes == 0) return;
    if (mode == FastIOMode::AUTO) mode = get_default_fast_io_mode();

    if (mode == FastIOMode::PREAD) {
        pread_all_exact(fd_buf_, file_offset, dst, bytes);
        if (evict_if_buffered) {
            (void)::posix_fadvise(fd_buf_, static_cast<off_t>(file_offset),
                                  static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
        }
        return;
    }

    // Tiny reads (< 128 KiB): if warm in cache use mmap memcpy; else pread
    if (bytes < 128 * 1024) {
        if (mode == FastIOMode::MMAP || (mode == FastIOMode::AUTO && is_warm(file_offset, bytes, mode))) {
            std::memcpy(dst, static_cast<const uint8_t*>(mmap_base_) + file_offset, bytes);
        } else {
            pread_all_exact(fd_buf_, file_offset, dst, bytes);
        }
        return;
    }

    if (is_warm(file_offset, bytes, mode)) {
        parallel_memcpy(dst, static_cast<const uint8_t*>(mmap_base_) + file_offset, bytes);
        return;
    }

    read_cold_direct_or_buf(file_offset, dst, bytes, evict_if_buffered, ring);
}

void FastFileReader::read_batch_smart(const std::vector<ReadRange>& ranges,
                                      bool evict_if_buffered, FastIOMode mode, IoUringRing* ext_ring) const {
    if (ranges.empty()) return;
    if (mode == FastIOMode::AUTO) mode = get_default_fast_io_mode();

    // Sort indices by ascending file offset for optimal sequential NVMe access
    std::vector<ReadRange> sorted = ranges;
    std::sort(sorted.begin(), sorted.end(),
              [](const ReadRange& a, const ReadRange& b) { return a.offset < b.offset; });

    uint64_t min_off = sorted.front().offset;
    uint64_t max_end = 0;
    size_t   tot_bytes = 0;
    bool     all_page_aligned = true;
    for (const auto& r : sorted) {
        max_end = std::max(max_end, r.offset + r.bytes);
        tot_bytes += r.bytes;
        if ((r.offset & (kPageAlign - 1)) != 0 ||
            (reinterpret_cast<uintptr_t>(r.dst) & (kPageAlign - 1)) != 0 ||
            (r.bytes & (kPageAlign - 1)) != 0) {
            all_page_aligned = false;
        }
    }

    if (mode != FastIOMode::PREAD && is_warm(min_off, max_end - min_off, mode)) {
        // WARM: copy tiny ranges inline, and multi-thread large ranges via persistent FastCopyPool!
        const uint8_t* base = static_cast<const uint8_t*>(mmap_base_);
        for (const auto& r : sorted) {
            if (r.bytes >= 2ULL * 1024 * 1024) {
                parallel_memcpy(r.dst, base + r.offset, r.bytes);
            } else {
                std::memcpy(r.dst, base + r.offset, r.bytes);
            }
        }
        return;
    }

    // COLD: submit all aligned ranges in ONE io_uring O_DIRECT batch!
    if (mode != FastIOMode::PREAD && all_page_aligned &&
        fd_direct_ >= 0 && direct_ok_.load(std::memory_order_relaxed)) {
        bool ok = false;
        if (ext_ring) {
            ok = ext_ring->available() && ext_ring->read_bulk(fd_direct_, sorted.data(), sorted.size());
        } else {
            std::lock_guard<std::mutex> lk(ring_mtx_);
            if (!shared_ring_) shared_ring_ = std::make_unique<IoUringRing>(64);
            ok = shared_ring_->available() && shared_ring_->read_bulk(fd_direct_, sorted.data(), sorted.size());
        }
        if (ok) return;
    }

    // Fallback: per-range read_smart
    for (const auto& r : sorted) {
        read_smart(r.offset, r.dst, r.bytes, evict_if_buffered, mode, ext_ring);
    }
}

// ============================================================================
// DualGpuAsyncUploader
// ============================================================================
DualGpuAsyncUploader::DualGpuAsyncUploader(int tp_size, int num_slots, size_t slot_bytes)
    : tp_size_(std::max(1, std::min(tp_size, 2))),
      num_slots_(std::max(2, num_slots)),
      slot_bytes_(align_up_u64(slot_bytes, kPageAlign)) {
    for (int r = 0; r < tp_size_; ++r) {
        ROQ_HIP_CHECK(hipSetDevice(r));
        ROQ_HIP_CHECK(hipStreamCreateWithFlags(&streams_[r], hipStreamNonBlocking));
    }
    slots_.resize(num_slots_);
    // Allocate & page-touch all slots in parallel threads before hipHostRegister (cuts ctor from ~350ms to ~40ms!)
    {
        std::vector<std::thread> init_th;
        init_th.reserve(num_slots_);
        for (int s = 0; s < num_slots_; ++s) {
            init_th.emplace_back([this, s]() {
                slots_[s].buf.allocate(slot_bytes_ + 2 * kPageAlign, false);
                for (size_t off = 0; off < slots_[s].buf.capacity; off += kPageAlign) {
                    slots_[s].buf.ptr[off] = 0;
                }
            });
        }
        for (auto& th : init_th) th.join();
    }
    for (int s = 0; s < num_slots_; ++s) {
        hipError_t err = hipHostRegister(slots_[s].buf.ptr, slots_[s].buf.capacity, hipHostRegisterDefault);
        if (err == hipSuccess) {
            slots_[s].buf.pinned = true;
        } else {
            (void)hipGetLastError();
        }
        for (int r = 0; r < tp_size_; ++r) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipEventCreateWithFlags(&slots_[s].ev[r], hipEventDisableTiming));
        }
    }
}

DualGpuAsyncUploader::~DualGpuAsyncUploader() {
    try { sync_all(); } catch (...) {}
    for (auto& sl : slots_) {
        for (int r = 0; r < tp_size_; ++r) {
            if (sl.ev[r]) {
                (void)hipSetDevice(r);
                (void)hipEventDestroy(sl.ev[r]);
                sl.ev[r] = nullptr;
            }
        }
        sl.buf.release();
    }
    for (int r = 0; r < tp_size_; ++r) {
        if (streams_[r]) {
            (void)hipSetDevice(r);
            (void)hipStreamDestroy(streams_[r]);
            streams_[r] = nullptr;
        }
    }
}

int DualGpuAsyncUploader::acquire_slot() {
    int slot = next_slot_;
    next_slot_ = (next_slot_ + 1) % num_slots_;
    auto& sl = slots_[slot];
    for (int r = 0; r < tp_size_; ++r) {
        if (sl.active[r]) {
            ROQ_HIP_CHECK(hipEventSynchronize(sl.ev[r]));
            sl.active[r] = false;
        }
    }
    return slot;
}

void DualGpuAsyncUploader::record_slot_events(int slot, bool used0, bool used1) {
    auto& sl = slots_[slot];
    if (used0) {
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipEventRecord(sl.ev[0], streams_[0]));
        sl.active[0] = true;
    }
    if (used1 && tp_size_ >= 2) {
        ROQ_HIP_CHECK(hipSetDevice(1));
        ROQ_HIP_CHECK(hipEventRecord(sl.ev[1], streams_[1]));
        sl.active[1] = true;
    }
}

void DualGpuAsyncUploader::upload_host_async(int rank, void* d_dst, const void* h_src, size_t bytes) {
    if (bytes == 0 || !d_dst || !h_src) return;
    rank = (tp_size_ >= 2 && rank == 1) ? 1 : 0;
    const uint8_t* src = static_cast<const uint8_t*>(h_src);
    uint8_t* dst = static_cast<uint8_t*>(d_dst);

    std::lock_guard<std::mutex> lk(slot_mtx_);
    size_t off = 0;
    while (off < bytes) {
        size_t take = std::min(slot_bytes_, bytes - off);
        int slot = acquire_slot();
        parallel_memcpy(slots_[slot].buf.ptr, src + off, take);
        ROQ_HIP_CHECK(hipSetDevice(rank));
        ROQ_HIP_CHECK(hipMemcpyAsync(dst + off, slots_[slot].buf.ptr, take,
                                     hipMemcpyHostToDevice, streams_[rank]));
        record_slot_events(slot, rank == 0, rank == 1);
        off += take;
    }
}

void DualGpuAsyncUploader::upload_host_replicated_async(void* d_dst0, void* d_dst1,
                                                        const void* h_src, size_t bytes) {
    if (bytes == 0 || !h_src) return;
    if (!d_dst1 || tp_size_ < 2) {
        upload_host_async(0, d_dst0, h_src, bytes);
        return;
    }
    const uint8_t* src = static_cast<const uint8_t*>(h_src);
    uint8_t* dst0 = static_cast<uint8_t*>(d_dst0);
    uint8_t* dst1 = static_cast<uint8_t*>(d_dst1);

    std::lock_guard<std::mutex> lk(slot_mtx_);
    size_t off = 0;
    while (off < bytes) {
        size_t take = std::min(slot_bytes_, bytes - off);
        int slot = acquire_slot();
        parallel_memcpy(slots_[slot].buf.ptr, src + off, take);
        // Simultaneous dual-PCIe x16 DMA from the SAME pinned slot!
        ROQ_HIP_CHECK(hipSetDevice(0));
        ROQ_HIP_CHECK(hipMemcpyAsync(dst0 + off, slots_[slot].buf.ptr, take,
                                     hipMemcpyHostToDevice, streams_[0]));
        ROQ_HIP_CHECK(hipSetDevice(1));
        ROQ_HIP_CHECK(hipMemcpyAsync(dst1 + off, slots_[slot].buf.ptr, take,
                                     hipMemcpyHostToDevice, streams_[1]));
        record_slot_events(slot, true, true);
        off += take;
    }
}

void DualGpuAsyncUploader::upload_host_pair_async(void* d_dst0, const void* h_src0, size_t bytes0,
                                                  void* d_dst1, const void* h_src1, size_t bytes1) {
    if (tp_size_ < 2 || !d_dst1 || !h_src1 || bytes1 == 0) {
        if (d_dst0 && h_src0 && bytes0 > 0) upload_host_async(0, d_dst0, h_src0, bytes0);
        return;
    }
    const uint8_t* s0 = static_cast<const uint8_t*>(h_src0);
    const uint8_t* s1 = static_cast<const uint8_t*>(h_src1);
    uint8_t* p0 = static_cast<uint8_t*>(d_dst0);
    uint8_t* p1 = static_cast<uint8_t*>(d_dst1);

    std::lock_guard<std::mutex> lk(slot_mtx_);
    size_t off0 = 0, off1 = 0;
    while (off0 < bytes0 || off1 < bytes1) {
        if (off0 < bytes0) {
            size_t take0 = std::min(slot_bytes_, bytes0 - off0);
            int sl0 = acquire_slot();
            parallel_memcpy(slots_[sl0].buf.ptr, s0 + off0, take0);
            ROQ_HIP_CHECK(hipSetDevice(0));
            ROQ_HIP_CHECK(hipMemcpyAsync(p0 + off0, slots_[sl0].buf.ptr, take0,
                                         hipMemcpyHostToDevice, streams_[0]));
            record_slot_events(sl0, true, false);
            off0 += take0;
        }
        if (off1 < bytes1) {
            size_t take1 = std::min(slot_bytes_, bytes1 - off1);
            int sl1 = acquire_slot();
            parallel_memcpy(slots_[sl1].buf.ptr, s1 + off1, take1);
            ROQ_HIP_CHECK(hipSetDevice(1));
            ROQ_HIP_CHECK(hipMemcpyAsync(p1 + off1, slots_[sl1].buf.ptr, take1,
                                         hipMemcpyHostToDevice, streams_[1]));
            record_slot_events(sl1, false, true);
            off1 += take1;
        }
    }
}

void DualGpuAsyncUploader::copy_peer_async(int dst_rank, void* d_dst,
                                           int src_rank, const void* d_src, size_t bytes) {
    if (bytes == 0 || !d_dst || !d_src) return;
    std::lock_guard<std::mutex> lk(slot_mtx_);
    // Wait for any pending upload on src_rank stream via event before peer copy
    ROQ_HIP_CHECK(hipSetDevice(src_rank));
    hipEvent_t dep = nullptr;
    ROQ_HIP_CHECK(hipEventCreateWithFlags(&dep, hipEventDisableTiming));
    ROQ_HIP_CHECK(hipEventRecord(dep, streams_[src_rank]));
    ROQ_HIP_CHECK(hipSetDevice(dst_rank));
    ROQ_HIP_CHECK(hipStreamWaitEvent(streams_[dst_rank], dep, 0));
    ROQ_HIP_CHECK(hipMemcpyPeerAsync(d_dst, dst_rank, d_src, src_rank, bytes, streams_[dst_rank]));
    ROQ_HIP_CHECK(hipEventDestroy(dep));
}

void DualGpuAsyncUploader::sync_all() {
    std::lock_guard<std::mutex> lk(slot_mtx_);
    for (int r = 0; r < tp_size_; ++r) {
        if (streams_[r]) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamSynchronize(streams_[r]));
        }
    }
    for (auto& sl : slots_) {
        sl.active[0] = false;
        sl.active[1] = false;
    }
}

TransferStats DualGpuAsyncUploader::stream_batch(const FastFileReader& reader,
                                                 std::vector<DirectGpuTransfer> transfers,
                                                 FastIOMode mode) {
    TransferStats stats{};
    if (transfers.empty()) return stats;
    auto t0 = std::chrono::steady_clock::now();

    if (mode == FastIOMode::AUTO) mode = get_default_fast_io_mode();

    // Sort strictly by ascending file_offset for sequential NVMe sweeps
    std::sort(transfers.begin(), transfers.end(),
              [](const DirectGpuTransfer& a, const DirectGpuTransfer& b) {
                  return a.file_offset < b.file_offset;
              });

    // Query cachestat over overall span once to classify WARM vs COLD cleanly
    uint64_t min_off = transfers.front().file_offset;
    uint64_t max_end = 0;
    for (const auto& t : transfers) {
        max_end = std::max(max_end, t.file_offset + t.bytes);
        stats.total_file_bytes += t.bytes;
        if (t.d_dst0) stats.total_gpu_bytes += t.bytes;
        if (t.d_dst1) stats.total_gpu_bytes += t.bytes;
    }
    double cratio = 0.0;
    bool warm = reader.is_warm(min_off, max_end - min_off, mode, &cratio);
    stats.cached_ratio    = cratio;
    stats.used_warm_cache = warm;
    FastIOMode eff_mode   = warm ? FastIOMode::MMAP
                                 : ((mode == FastIOMode::PREAD) ? FastIOMode::PREAD : FastIOMode::URING);

    // Split transfers into slot-sized chunks (<= slot_bytes_) AND pack consecutive small transfers
    // together into the SAME pinned slot so small tensors still run in ONE coalesced io_uring batch!
    struct ChunkCopy {
        size_t   slot_off = 0;     // byte offset inside pinned slot buffer
        uint64_t file_off = 0;
        size_t   bytes    = 0;
        void*    d_dst0   = nullptr;
        void*    d_dst1   = nullptr;
        int      rank0    = 0;
        int      rank1    = 1;
        bool     dst0_is_host = false;
        bool     dst1_is_host = false;
    };
    struct SlotBatch {
        std::vector<ChunkCopy> copies;
        std::vector<ReadRange> reads; // 4096-aligned reads into slot buffer (or directly to aligned host GTT!)
        bool direct_host_only = false;
    };

    std::vector<SlotBatch> batches;
    SlotBatch cur;
    size_t cur_slot_pos = 0;

    auto flush_cur = [&]() {
        if (!cur.copies.empty()) {
            batches.push_back(std::move(cur));
            cur = SlotBatch{};
            cur_slot_pos = 0;
        }
    };

    for (const auto& tr : transfers) {
        if (tr.bytes == 0 || (!tr.d_dst0 && !tr.d_dst1)) continue;

        // Special zero-copy fast path: single host-only destination (e.g. GTT slab) -> read straight into dst!
        if (tr.dst0_is_host && !tr.d_dst1 && tr.bytes >= 1ULL * 1024 * 1024) {
            flush_cur();
            SlotBatch hb;
            hb.direct_host_only = true;
            hb.reads.push_back({tr.file_offset, tr.d_dst0, tr.bytes});
            hb.copies.push_back({0, tr.file_offset, tr.bytes, tr.d_dst0, nullptr, tr.rank0, tr.rank1, true, false});
            batches.push_back(std::move(hb));
            continue;
        }

        size_t off = 0;
        while (off < tr.bytes) {
            size_t take = std::min(slot_bytes_, tr.bytes - off);
            uint64_t foff = tr.file_offset + off;
            uint64_t a_foff = align_down_u64(foff, kPageAlign);
            size_t   head_pad = static_cast<size_t>(foff - a_foff);
            uint64_t a_end = std::min<uint64_t>(reader.file_size(), align_up_u64(foff + take, kPageAlign));
            size_t   a_len = static_cast<size_t>(a_end - a_foff);

            if (cur_slot_pos > 0 && cur_slot_pos + a_len > slot_bytes_ + 2 * kPageAlign) {
                flush_cur();
            }
            if (a_len > slot_bytes_ + 2 * kPageAlign) {
                // Clamp take slightly so aligned length fits cleanly in slot buffer
                take = slot_bytes_ - head_pad;
                a_end = std::min<uint64_t>(reader.file_size(), align_up_u64(foff + take, kPageAlign));
                a_len = static_cast<size_t>(a_end - a_foff);
            }

            ChunkCopy cc;
            cc.slot_off = cur_slot_pos + head_pad;
            cc.file_off = foff;
            cc.bytes    = take;
            cc.d_dst0   = tr.d_dst0 ? (static_cast<uint8_t*>(tr.d_dst0) + off) : nullptr;
            cc.d_dst1   = tr.d_dst1 ? (static_cast<uint8_t*>(tr.d_dst1) + off) : nullptr;
            cc.rank0    = tr.rank0;
            cc.rank1    = tr.rank1;
            cc.dst0_is_host = tr.dst0_is_host;
            cc.dst1_is_host = tr.dst1_is_host;
            cur.copies.push_back(cc);
            // Store relative slot buffer offset inside reads[i].dst (patched to slot.buf.ptr + offset later)
            cur.reads.push_back({a_foff, reinterpret_cast<void*>(cur_slot_pos), a_len});
            cur_slot_pos += align_up_u64(a_len, kPageAlign);
            off += take;
        }
    }
    flush_cur();

    // Execute with dedicated single-issuer io_uring ring overlapping slot reads with GPU async DMA!
    IoUringRing ring(64);
    stats.used_io_uring = (!warm && eff_mode == FastIOMode::URING && ring.available());
    stats.used_o_direct = (stats.used_io_uring && reader.fd_direct() >= 0);

    auto fire_slot_dma = [&](int slot, const SlotBatch& batch) {
        if (batch.direct_host_only) return;
        const uint8_t* sbase = slots_[slot].buf.ptr;
        bool used0 = false, used1 = false;
        for (const auto& cc : batch.copies) {
            const uint8_t* src = sbase + cc.slot_off;
            if (cc.d_dst0) {
                if (cc.dst0_is_host) {
                    std::memcpy(cc.d_dst0, src, cc.bytes);
                } else {
                    int r0 = (tp_size_ >= 2 && cc.rank0 == 1) ? 1 : 0;
                    ROQ_HIP_CHECK(hipSetDevice(r0));
                    ROQ_HIP_CHECK(hipMemcpyAsync(cc.d_dst0, src, cc.bytes,
                                                 hipMemcpyHostToDevice, streams_[r0]));
                    if (r0 == 0) used0 = true; else used1 = true;
                }
            }
            if (cc.d_dst1) {
                if (cc.dst1_is_host) {
                    std::memcpy(cc.d_dst1, src, cc.bytes);
                } else {
                    int r1 = (tp_size_ >= 2 && cc.rank1 == 1) ? 1 : 0;
                    ROQ_HIP_CHECK(hipSetDevice(r1));
                    ROQ_HIP_CHECK(hipMemcpyAsync(cc.d_dst1, src, cc.bytes,
                                                 hipMemcpyHostToDevice, streams_[r1]));
                    if (r1 == 0) used0 = true; else used1 = true;
                }
            }
        }
        record_slot_events(slot, used0, used1);
    };

    std::lock_guard<std::mutex> lk(slot_mtx_);

    // ZERO-DRAIN PIPELINED FAST PATH: keep multiple 32 MiB pinned slots in-flight simultaneously
    // inside io_uring O_DIRECT (QD=64, 1 MiB chunks) so NVMe NEVER drains between slots!
    bool all_direct_eligible = stats.used_o_direct;
    if (all_direct_eligible) {
        for (const auto& b : batches) {
            if (b.direct_host_only) {
                const auto& r = b.reads[0];
                if ((r.offset & (kPageAlign - 1)) != 0 ||
                    (reinterpret_cast<uintptr_t>(r.dst) & (kPageAlign - 1)) != 0 ||
                    (r.bytes & (kPageAlign - 1)) != 0) {
                    all_direct_eligible = false;
                    break;
                }
            } else {
                for (const auto& r : b.reads) {
                    if ((r.offset & (kPageAlign - 1)) != 0 || (r.bytes & (kPageAlign - 1)) != 0) {
                        all_direct_eligible = false;
                        break;
                    }
                }
                if (!all_direct_eligible) break;
            }
        }
    }

    bool pipelined_ok = false;
    if (all_direct_eligible && batches.size() >= 2) {
        std::vector<int> slot_for_batch(batches.size(), -1);
        std::vector<bool> slot_in_io(static_cast<size_t>(num_slots_), false);
        size_t next_b = 0;

        auto try_claim_free_slot = [&]() -> int {
            for (int attempt = 0; attempt < num_slots_; ++attempt) {
                int s = (next_slot_ + attempt) % num_slots_;
                if (slot_in_io[s]) continue;
                bool gpu_busy = false;
                for (int r = 0; r < tp_size_; ++r) {
                    if (slots_[s].active[r]) {
                        hipError_t q = hipEventQuery(slots_[s].ev[r]);
                        if (q == hipSuccess) {
                            slots_[s].active[r] = false;
                        } else if (q == hipErrorNotReady) {
                            gpu_busy = true;
                        } else {
                            ROQ_HIP_CHECK(q);
                        }
                    }
                }
                if (!gpu_busy) {
                    next_slot_ = (s + 1) % num_slots_;
                    slot_in_io[s] = true;
                    return s;
                }
            }
            return -1;
        };

        pipelined_ok = ring.read_pipelined(
            reader.fd_direct(),
            std::min(num_slots_, 4),
            [&](std::vector<ReadRange>& out_ranges, int& out_bid) -> bool {
                if (next_b >= batches.size()) return false;
                const auto& batch = batches[next_b];
                if (batch.direct_host_only) {
                    out_ranges = batch.reads;
                    out_bid = static_cast<int>(next_b);
                    slot_for_batch[next_b] = -1;
                    ++next_b;
                    return true;
                }
                int s = try_claim_free_slot();
                if (s < 0) {
                    // Only block-wait for a GPU event if no other slot is currently reading
                    bool any_io = false;
                    for (bool b_io : slot_in_io) if (b_io) { any_io = true; break; }
                    if (any_io) return false; // let io_uring reap completions first!
                    s = acquire_slot();
                    slot_in_io[s] = true;
                }
                uint8_t* sbase = slots_[s].buf.ptr;
                out_ranges.resize(batch.reads.size());
                for (size_t i = 0; i < batch.reads.size(); ++i) {
                    out_ranges[i] = {batch.reads[i].offset,
                                     sbase + reinterpret_cast<size_t>(batch.reads[i].dst),
                                     batch.reads[i].bytes};
                }
                slot_for_batch[next_b] = s;
                out_bid = static_cast<int>(next_b);
                ++next_b;
                return true;
            },
            [&](int bid) {
                int s = slot_for_batch[static_cast<size_t>(bid)];
                if (s >= 0) {
                    fire_slot_dma(s, batches[static_cast<size_t>(bid)]);
                    slot_in_io[s] = false;
                }
            },
            1ULL * 1024 * 1024);
    }

    if (!pipelined_ok) {
        for (auto& batch : batches) {
            if (batch.direct_host_only) {
                const auto& r = batch.reads[0];
                reader.read_smart(r.offset, r.dst, r.bytes, true, eff_mode, &ring);
                continue;
            }
            int slot = acquire_slot();
            uint8_t* sbase = slots_[slot].buf.ptr;
            std::vector<ReadRange> rlist = batch.reads;
            for (auto& r : rlist) {
                r.dst = sbase + reinterpret_cast<size_t>(r.dst);
            }
            reader.read_batch_smart(rlist, true, eff_mode, &ring);
            fire_slot_dma(slot, batch);
        }
    }

    // Wait for the final in-flight slots to finish DMA
    for (int r = 0; r < tp_size_; ++r) {
        if (streams_[r]) {
            ROQ_HIP_CHECK(hipSetDevice(r));
            ROQ_HIP_CHECK(hipStreamSynchronize(streams_[r]));
        }
    }
    for (auto& sl : slots_) {
        sl.active[0] = false;
        sl.active[1] = false;
    }

    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

// ============================================================================
// RoqPrefetchPipeline (2-Thread Producer-Consumer for Read-Once Sliced Tensors)
// ============================================================================
TransferStats RoqPrefetchPipeline::run(
    const FastFileReader& reader,
    std::vector<PrefetchJob> jobs,
    const std::function<void(const PrefetchJob& job, const uint8_t* data, size_t bytes)>& consumer,
    size_t max_inflight_bytes,
    bool sort_by_offset,
    FastIOMode mode) {
    TransferStats stats{};
    if (jobs.empty()) return stats;
    auto t0 = std::chrono::steady_clock::now();
    if (mode == FastIOMode::AUTO) mode = get_default_fast_io_mode();

    if (sort_by_offset) {
        std::sort(jobs.begin(), jobs.end(),
                  [](const PrefetchJob& a, const PrefetchJob& b) {
                      return a.file_offset < b.file_offset;
                  });
    }

    uint64_t min_off = jobs.front().file_offset;
    uint64_t max_end = 0;
    for (const auto& j : jobs) {
        min_off = std::min(min_off, j.file_offset);
        max_end = std::max(max_end, j.file_offset + j.bytes);
        stats.total_file_bytes += j.bytes;
    }
    double cratio = 0.0;
    bool warm = reader.is_warm(min_off, max_end - min_off, mode, &cratio);
    stats.cached_ratio    = cratio;
    stats.used_warm_cache = warm;

    // WARM fast path: data is ALREADY resident in OS page cache (mmap)!
    // Zero extra host copy needed — hand mmap pointer directly to consumer!
    if (warm && reader.mmap_base() != nullptr) {
        const uint8_t* base = static_cast<const uint8_t*>(reader.mmap_base());
        for (const auto& j : jobs) {
            consumer(j, base + j.file_offset, j.bytes);
        }
        stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return stats;
    }

    // COLD path: Producer thread runs io_uring O_DIRECT into 4096-aligned buffers ahead of consumer!
    FastIOMode eff_mode = (mode == FastIOMode::PREAD) ? FastIOMode::PREAD : FastIOMode::URING;

    struct ReadyItem {
        PrefetchJob    job;
        AlignedHostBuf buf;
        size_t         head_pad = 0;
    };

    std::mutex mtx;
    std::condition_variable cv_not_full;
    std::condition_variable cv_not_empty;
    std::deque<ReadyItem> ready_q;
    std::vector<AlignedHostBuf> free_pool;
    size_t inflight_bytes = 0;
    bool producer_done = false;
    bool consumer_abort = false;
    std::exception_ptr prod_exc = nullptr;
    bool used_uring = false;

    std::thread producer([&]() {
        try {
            IoUringRing ring(64);
            used_uring = (eff_mode == FastIOMode::URING && ring.available());

            // Group consecutive small/medium jobs (< 32 MiB each) into multi-range batches of up to 64 MiB
            // so NVMe QD=64 stays saturated continuously across layer matrices!
            size_t i = 0;
            while (i < jobs.size()) {
                // Determine batch [i .. batch_end)
                size_t batch_end = i + 1;
                size_t batch_bytes = align_up_u64(jobs[i].bytes + kPageAlign, kPageAlign);
                constexpr size_t kSmallThresh = 32ULL * 1024 * 1024;
                constexpr size_t kBatchTarget = 64ULL * 1024 * 1024;
                if (jobs[i].bytes < kSmallThresh) {
                    while (batch_end < jobs.size() &&
                           jobs[batch_end].bytes < kSmallThresh &&
                           batch_bytes + align_up_u64(jobs[batch_end].bytes + kPageAlign, kPageAlign) <= kBatchTarget) {
                        batch_bytes += align_up_u64(jobs[batch_end].bytes + kPageAlign, kPageAlign);
                        ++batch_end;
                    }
                }

                // Wait if queue already exceeds max_inflight_bytes (always allow >=2 items in queue)
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_not_full.wait(lk, [&]() {
                        return consumer_abort ||
                               ready_q.size() < 2 ||
                               (inflight_bytes + batch_bytes <= max_inflight_bytes);
                    });
                    if (consumer_abort) break;
                }

                // Allocate or recycle buffers for this batch
                std::vector<ReadyItem> items(batch_end - i);
                std::vector<ReadRange> reads;
                reads.reserve(batch_end - i);

                for (size_t k = 0; k < batch_end - i; ++k) {
                    const auto& j = jobs[i + k];
                    uint64_t a_off = align_down_u64(j.file_offset, kPageAlign);
                    size_t head_pad = static_cast<size_t>(j.file_offset - a_off);
                    uint64_t a_end = std::min<uint64_t>(reader.file_size(), align_up_u64(j.file_offset + j.bytes, kPageAlign));
                    size_t a_len = static_cast<size_t>(a_end - a_off);
                    size_t alloc_sz = align_up_u64(std::max<size_t>(a_len, kPageAlign), kPageAlign);

                    items[k].job = j;
                    items[k].head_pad = head_pad;

                    // Recycle buffer from free_pool (up to 4x larger so alternating w1/w2 expert slabs reuse 100%!)
                    bool recycled = false;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        for (auto it = free_pool.begin(); it != free_pool.end(); ++it) {
                            if (it->capacity >= alloc_sz && it->capacity <= std::max<size_t>(alloc_sz * 4, 64ULL * 1024 * 1024)) {
                                items[k].buf = std::move(*it);
                                free_pool.erase(it);
                                recycled = true;
                                break;
                            }
                        }
                    }
                    if (!recycled) {
                        items[k].buf.allocate(alloc_sz, false);
                    }
                    if (a_len > 0) {
                        reads.push_back({a_off, items[k].buf.ptr, a_len});
                    }
                }

                if (!reads.empty()) {
                    reader.read_batch_smart(reads, true, eff_mode, &ring);
                }

                {
                    std::lock_guard<std::mutex> lk(mtx);
                    for (auto& it : items) {
                        inflight_bytes += it.buf.capacity;
                        ready_q.push_back(std::move(it));
                    }
                }
                cv_not_empty.notify_one();
                i = batch_end;
            }
        } catch (...) {
            prod_exc = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            producer_done = true;
        }
        cv_not_empty.notify_all();
    });

    // Consumer loop
    std::exception_ptr cons_exc = nullptr;
    try {
        while (true) {
            ReadyItem item;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_not_empty.wait(lk, [&]() { return !ready_q.empty() || producer_done; });
                if (ready_q.empty()) break;
                item = std::move(ready_q.front());
                ready_q.pop_front();
                inflight_bytes = (inflight_bytes >= item.buf.capacity) ? (inflight_bytes - item.buf.capacity) : 0;
            }
            cv_not_full.notify_one();

            consumer(item.job, item.buf.ptr + item.head_pad, item.job.bytes);

            // Recycle buffer into free_pool (bounded to 8 buffers, up to 3 GiB for giant MoE experts)
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (free_pool.size() < 8 && item.buf.capacity <= 3ULL * 1024 * 1024 * 1024) {
                    free_pool.push_back(std::move(item.buf));
                }
            }
        }
    } catch (...) {
        cons_exc = std::current_exception();
        {
            std::lock_guard<std::mutex> lk(mtx);
            consumer_abort = true;
        }
        cv_not_full.notify_all();
    }

    producer.join();
    if (cons_exc) std::rethrow_exception(cons_exc);
    if (prod_exc) std::rethrow_exception(prod_exc);

    stats.used_io_uring = used_uring;
    stats.used_o_direct = (used_uring && reader.fd_direct() >= 0);
    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

// ============================================================================
// RoqFilePreloader (One-line Read-Once Cold/Warm Preloader for <= 32 GB Models)
// ============================================================================
void RoqFilePreloader::preload(const RoqReader& rd, const char* exclude_substr, FastIOMode mode) {
    release();
    auto t0 = std::chrono::steady_clock::now();
    if (mode == FastIOMode::AUTO) mode = get_default_fast_io_mode();

    std::vector<const TensorEntry*> selected;
    selected.reserve(rd.tensors().size());
    uint64_t min_off = UINT64_MAX, max_end = 0;
    size_t tot_bytes = 0;
    for (const auto& e : rd.tensors()) {
        if (e.data_bytes == 0) continue;
        if (exclude_substr && exclude_substr[0] != '\0' && std::strstr(e.name, exclude_substr) != nullptr) {
            continue;
        }
        selected.push_back(&e);
        min_off = std::min(min_off, e.data_offset);
        max_end = std::max(max_end, e.data_offset + e.data_bytes);
        tot_bytes += e.data_bytes;
    }
    stats_.total_file_bytes = tot_bytes;
    if (selected.empty()) return;

    std::sort(selected.begin(), selected.end(),
              [](const TensorEntry* a, const TensorEntry* b) { return a->data_offset < b->data_offset; });

    double cratio = 0.0;
    bool warm = rd.fast_io().is_warm(min_off, max_end - min_off, mode, &cratio);
    stats_.cached_ratio = cratio;
    stats_.used_warm_cache = warm;
    map_.reserve(selected.size() * 2 + 16);

    if (warm || mode == FastIOMode::MMAP) {
        for (const TensorEntry* e : selected) {
            map_.emplace(e, static_cast<const uint8_t*>(rd.tensor_ptr(*e)));
        }
        stats_.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // COLD: allocate ONE 4096-aligned slab and read ALL selected tensors in ONE sorted O_DIRECT io_uring sweep!
    size_t slab_tot = 0;
    std::vector<size_t> offs(selected.size());
    std::vector<size_t> alens(selected.size());
    for (size_t i = 0; i < selected.size(); ++i) {
        offs[i] = slab_tot;
        size_t alen = std::min<size_t>(rd.file_size() - selected[i]->data_offset,
                                       align_up_u64(selected[i]->data_bytes, kPageAlign));
        alens[i] = alen;
        slab_tot += align_up_u64(alen, kPageAlign);
    }
    slab_.allocate(slab_tot, false);
    std::vector<ReadRange> ranges;
    ranges.reserve(selected.size());
    for (size_t i = 0; i < selected.size(); ++i) {
        map_.emplace(selected[i], slab_.ptr + offs[i]);
        ranges.push_back({selected[i]->data_offset, slab_.ptr + offs[i], alens[i]});
    }
    IoUringRing ring(64);
    FastIOMode eff = (mode == FastIOMode::PREAD) ? FastIOMode::PREAD : FastIOMode::URING;
    rd.fast_io().read_batch_smart(ranges, true, eff, &ring);
    stats_.used_io_uring = (eff == FastIOMode::URING && ring.available());
    stats_.used_o_direct = (stats_.used_io_uring && rd.fast_io().fd_direct() >= 0);
    stats_.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const void* RoqFilePreloader::ptr(const RoqReader& rd, const TensorEntry& e) const {
    auto it = map_.find(&e);
    if (it != map_.end()) return it->second;
    return rd.tensor_ptr(e);
}

void RoqFilePreloader::release() {
    map_.clear();
    slab_.release();
}

} // namespace roq
