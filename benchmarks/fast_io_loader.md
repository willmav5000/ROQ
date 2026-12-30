# ROQ Fast Weight Loader (`io_uring` + `O_DIRECT` + `cachestat` + Read-Once Multi-GPU)

This report benchmarks ROQ's zero-dependency Linux fast checkpoint loader (`include/roq/fast_io.h`, `src/common/fast_io.cpp`) across all local `.roq` checkpoints on `2× AMD Radeon AI PRO R9700` (`gfx1201`) and PCIe Gen4 NVMe (`Samsung SSD 980 PRO 2TB`, `ext4`, raw `dd iflag=direct bs=4M` = `4.07 GB/s`).

---

## Architecture & Mechanism

Legacy `mmap()` weight loading on large (`> 32 GB`) checkpoints suffered from three compounding bottlenecks:
1. Global `MADV_RANDOM` disabled Linux kernel readahead, trapping `hipMemcpy(d_ptr, mmap_ptr)` in synchronous 4 KiB QD=1 page faults (`0.23–0.69 GB/s`).
2. Multi-GPU (`TP=2`) loaders traversed the file once per rank, reading 55–88 GB checkpoints twice from NVMe and allocating thousands of temporary per-expert host buffers (causing tens of GB of zero-page faults).
3. Buffered reads polluted up to 88 GB of OS page cache on cold starts, starving host GTT memory for 220B–544B models.

ROQ replaces this with a pure-C++20/HIP, zero-external-dependency loader built directly on Linux syscalls:

- **`SYS_cachestat` (`__NR_cachestat = 451`) Warm-Cache Oracle**: Queries page-cache residency in microseconds before streaming:
  - **COLD (`< 75%` cached)**: Issues raw-syscall **`io_uring` (`QD=64`, `1 MiB` chunks, `O_DIRECT`)** directly into a persistent `256 MiB` (`8 × 32 MiB`) 4096-aligned `hipHostRegister`'d DMA ring (and directly into `hipHostMallocMapped` GTT slabs), bypassing the OS page cache completely (`0%` page-cache bloat).
  - **WARM (`>= 75%` cached)**: Uses a persistent 16-worker `FastCopyPool` (`parallel_memcpy`) to copy directly from resident OS page cache into pinned DMA slots at `8–15 GB/s`.
- **Zero-Drain Multi-Slot `io_uring` → Dual-R9700 Async H2D Pipelining**: Keeps up to 4× 32 MiB slots in-flight simultaneously inside `io_uring` so NVMe never drains between slots, overlapping disk reads with concurrent PCIe x16 `hipMemcpyAsync` transfers across both GPUs.
- **Read-Once Multi-GPU Fan-Out & Zero-Alloc Expert Slicing**:
  - Replicated weights are read **once** from NVMe/cache and DMA'd simultaneously to GPU 0 + GPU 1 (`DualGpuAsyncUploader::stream_batch` & `upload_host_replicated_async`).
  - Sliced MoE/MLP weights use a 2-thread `RoqPrefetchPipeline` (sorted ascending file offset, recycled host slabs up to `3 GiB`) paired with zero-allocation direct-write rank slicers (`slice_roq_rows_into` / `slice_roq_cols_into`) and interleaved dual-GPU `upload_host_pair_async`.
- **Targeted `MADV_RANDOM` Preservation**: `RoqReader` removes global `MADV_RANDOM` / blocking `MADV_WILLNEED` and exposes per-tensor `advise_random()` used exclusively for zero-VRAM mmap Engram and PLE n-gram tables, plus an `O(1)` hash index for `find_tensor()`.
- **Runtime Override (`ROQ_IO_MODE`)**: Set `ROQ_IO_MODE=auto|uring|direct|mmap|warm|pread` (defaults to `auto`).

---

## Raw NVMe → Dual-R9700 DMA Microbenchmark (`test_fast_io --bench`)

8.00 GB streamed from `/mnt/models/roq/muse-glimmer-30b-v4-turbo.roq` split `4.00 GB → GPU 0` + `4.00 GB → GPU 1` (`./build/test_fast_io --bench <path> 8`):

| Mode | Cached Ratio (`cachestat`) | Elapsed | Effective Throughput | Page-Cache Pollution |
|---|---:|---:|---:|---|
| **COLD-AUTO (`O_DIRECT` `io_uring`, zero-drain)** | `0.0%` | **`1.532 s`** | **`5.22 GB/s`** | `0 MB` (zero-cache bypass) |
| **COLD-MMAP (buffered page-cache populate)** | `0% → 100%` | `2.535 s` | `3.16 GB/s` | `8.00 GB` |
| **WARM-AUTO (`cachestat` HIT → `FastCopyPool`)** | `100.0%` | **`0.544 s`** | **`14.72 GB/s`** | Already resident |

*(Raw single-stream `dd iflag=direct bs=4M` reference on the same NVMe: `4.07 GB/s`.)*

---

## End-to-End Checkpoint Load Benchmarks (`roq-cli` & `roq-serve`)

All COLD runs evict every `.roq` file via `posix_fadvise(POSIX_FADV_DONTNEED)` prior to launch and run under default `ROQ_IO_MODE=auto`. All WARM runs populate the OS page cache and then launch under `ROQ_IO_MODE=auto` so `SYS_cachestat` automatically selects the `WARM-cache` path. Every model was verified for **100% bit-exact greedy (`temp=0`) token parity** between `COLD-AUTO` (`O_DIRECT` `io_uring`) and `WARM-AUTO` (`mmap`) / `COLD-PREAD`.

| Checkpoint (`TP`) | File Size / Loaded Footprint | Legacy `mmap` Baseline (COLD) | FastIO COLD (`auto` → `uring-direct`) | FastIO WARM (`auto` → `cachestat` HIT) | Speedup vs Baseline (COLD / WARM) | Bit-Exact Parity |
|---|---|---:|---:|---:|---:|:---:|
| **`Hy4.1-flash` (`220B-A12B`, `TP=2`)**<br>`hy4.1-flash-v4-turbo.roq` | `77.52 GB` file<br>`45.04 GB` VRAM + `33 GB` mmap Engram + 27L ViT | `197.63 s`<br>(`0.23 GB/s`) | **`10.00 s`** load (`4.32 GB/s`)<br>`13.55 s` CLI wall | **`4.22–5.13 s`** load (`8.41–10.24 GB/s`)<br>`8.58–9.53 s` CLI wall | **`19.8×`** load (`14.6×` wall)<br>**`38.5–46.8×`** warm load | **100% Exact**<br>(4-way `mmap`==`uring`) |
| **`NemoChonk-Nano-95B` (`TP=2`)**<br>`nemochonk-nano-95b-max.roq` | `54.87 GB` file<br>`52.11 GB` pure VRAM (`47.92 GB` experts) | `130.74 s`<br>(`0.42 GB/s`) | **`18.47–19.41 s`** load (`4.77–4.91 GB/s` experts)<br>`20.47 s` CLI wall | **`12.78–14.14 s`** load (`7.19–8.04 GB/s` experts)<br>`16.05 s` CLI wall | **`6.7–7.1×`** cold<br>**`9.2–10.2×`** warm | **100% Exact**<br>(`uring`==`mmap` `--thinking`) |
| **`Muse-Glimmer-1.5-30B` (`TP=2`)**<br>`muse-glimmer-30b-v4-turbo.roq` | `12.49 GB` file<br>`10.49 GB` LLM + `2.00 GB` 50L ViT-G/14 | `18.10 s` cold<br>`6.56 s` warm | **`5.30 s`** FastIO (`1.98 GB/s`)<br>`7.11 s` CLI wall | **`2.58 s`** FastIO (`4.07 GB/s`)<br>`4.32 s` CLI wall (`5.02 s` `roq-serve` ready) | **`3.4×`** FastIO (`2.5×` wall)<br>**`2.5×`** warm FastIO | **100% Exact**<br>(`COLD`==`WARM`) |
| **`Muse-Glimmer-1.5-30B` (`TP=1`)**<br>`muse-glimmer-30b-v4-turbo.roq` | `12.49 GB` file<br>`10.49 GB` LLM + `2.00 GB` 50L ViT-G/14 | — | **`2.97 s`** FastIO (`3.54 GB/s`)<br>`4.89 s` CLI wall | **`2.33 s`** FastIO (`4.51 GB/s`)<br>`4.28 s` CLI wall | `3.54 GB/s` cold<br>`4.51 GB/s` warm | **100% Exact**<br>(`COLD`==`WARM`) |
| **`NemoChonk-Flash-422B` (`TP=2`)**<br>`nemochonk-flash-422b-v4-turbo.roq` | `87.92 GB` file<br>`54.34 GB` VRAM + `28.49 GB` GTT + 30L ViT | `54.07–56.08 s` (`pread`)<br>*(> 240 s legacy `MADV_RANDOM`)* | **`36.18–38.58 s`** load (`2.55–2.73 GB/s` experts)<br>`45.78 s` CLI wall | *(exceeds RAM + GTT simultaneously)* | **`1.49×`** vs `pread`<br>*(**`> 6×`** vs legacy `mmap`)* | **100% Exact**<br>(`uring`==`pread` `--thinking`) |

---

## Architecture Coverage (8/8 Plug-Ins + All Vision Encoders)

| Architecture / Module | Loader Strategy |
|---|---|
| `hy_v4_flash` (`src/engine/hy_v4_flash_loader.cpp`) | Full `DualGpuAsyncUploader::stream_batch` (Stage A zero-copy `io_uring` `O_DIRECT` → dual-GPU VRAM/GTT) + `RoqPrefetchPipeline` (Stage B CPU col-slicing) + per-tensor `advise_random()` on 4× zero-VRAM Engram tables + FastIO 27L SigLIP2 ViT |
| `mistral5` (`src/engine/mistral5_loader.cpp`) | Read-Once `RoqPrefetchPipeline` (recycled up to `3 GiB` slabs) + zero-allocation direct-write rank slicers (`slice_roq_rows_into` / `slice_roq_cols_into`) + interleaved dual-PCIe `upload_host_pair_async` + direct GTT write |
| `muse_glimmer` (`src/engine/muse_glimmer_engine.cpp`) | Full `DualGpuAsyncUploader::stream_batch` (direct row-sliced `ROQ-FT`/BF16 + replicated tensors) + `RoqPrefetchPipeline` + `upload_host_pair_async` for col-sliced projections |
| `deepseek_v4` (`src/engine/deepseek_v4_loader.cpp`) | Full `DualGpuAsyncUploader::stream_batch` + `RoqPrefetchPipeline` for 384E MoE experts + per-tensor `advise_random()` on 384M-row Engram table |
| `qwen4` (`src/engine/model_loader.cpp`) | Read-Once `RoqFilePreloader` (excluding `ple_embedding`) + per-tensor `advise_random()` on PLE n-gram table |
| `inkling2` (`src/engine/inkling2_loader.cpp`) | Read-Once `RoqFilePreloader` (single sorted `O_DIRECT` `io_uring` sweep cold / zero-copy `mmap` warm) |
| `lfm2` & `lfm3` (`src/engine/lfm_engine.cpp`) | Read-Once `RoqFilePreloader` across all dense, VL, MoE, and Omni checkpoints |
| Shared Vision Towers (`src/engine/multimodal_vision.cpp`) | Unified `VisionFastLoader` (`DualGpuAsyncUploader` + `RoqPrefetchPipeline`) across Pixtral 30L ViT, Muse-Glimmer 50L ViT-G/14, and DeepSeek-V4 32L ViT |

---

## Verification

- **CTest #14 (`tests/test_fast_io.hip`)**: Verifies `SYS_cachestat` cold (`0.0%`) vs warm (`100.0%`) detection on disk-backed `ext4`, direct `O_DIRECT` `io_uring` into both `hipHostRegister`'d pinned buffers and `hipHostMallocMapped` GTT slabs, `DualGpuAsyncUploader::stream_batch` (including unaligned sub-slices, replicated tensors, and out-of-order sorting), `copy_peer_async`, `upload_host_pair_async`, `RoqPrefetchPipeline`, and `RoqFilePreloader` (`14/14` CTest suites passing).
- **Live Server Teardown**: Verified `roq-serve` cold/warm startup (`5.02 s` ready on `Muse-Glimmer-30B` w/ 50L ViT and `262K` ctx), `/health`, `/v1/chat/completions`, and clean `SIGINT` shutdown (`exit_code=0`, zero leftover processes).
