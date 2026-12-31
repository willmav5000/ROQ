# ROQ Architecture & AMD RDNA 4 (`gfx1201`) Engineering Notes

This note covers the core technical design choices in **ROQ (ROCm-Optimal Quantization & Inference Engine)**:
1. **Why `.roq` instead of GGUF?**
2. **ROQ v4 Quantization Design (`ROQ-FT`, Two-Sided `FWHT-128`, Shrinkage LDLQ & MCKP)**
3. **Verified AMD RDNA 4 (`gfx1201`, Wave32) Kernel & Systems Findings**
4. **Multi-GPU Scaling (`TP=1/2` and `PP=2..8`) & ROCm 7.x / 10.x Support**

---

## 1. Why `.roq` Instead of GGUF?

Raw quantized weights *can* be stored in GGUF by registering custom `ggml_type` IDs, which is how community formats extend `llama.cpp`. ROQ uses its own `.roq` container because its layout and runtime are co-designed exclusively around AMD RDNA 4 (`gfx1201`) rather than cross-vendor CPU/GPU superblocks:

| Design Dimension | General-Purpose GGUF / `ggml` | ROQ (`.roq` Container + C++20/HIP Engine) |
|---|---|---|
| **Hardware Target** | Cross-platform (CPU, Metal, CUDA, Vulkan, SYCL, ROCm) | **AMD RDNA 4 (`gfx1201`, Wave32) exclusive** — every tile, stride, and rotation width matches 32-lane Wave32, 128B GDDR6 cache lines, and `v_dot4_i32_iu8` / `v_wmma_i32_16x16x16_iu8` |
| **Two-Sided Rotation Metadata** | No universal per-tensor input + output rotation seeds & activation-reuse alignment | First-class per-tensor `hadamard_seed` + `TENSOR_FLAG_FWHT_OUT` (`V · W · U^T`), allowing `Q/K/V/G` and `gate/up` to share **one** `A8` activation quantization pass |
| **Storage I/O Alignment** | 32-byte alignment geared toward `mmap` | **4,096-byte page alignment** engineered for Linux **`io_uring` `O_DIRECT`** bypassing the page cache (paired with `SYS_cachestat` warm-cache detection), cutting 77 GB cold load times from `197.6 s → 10.00 s` |
| **Variable-Rate MoE & Dead-Neuron Compaction** | Fixed homogeneous shapes per expert tensor | Native `EXPERT_MIXED` per-expert slice tables supporting asymmetric `W1`/`W2` bit allocation and **exact lossless dead-neuron compaction** (removing 16.22% exact-zero `ReLU²` neurons on NemoChonk Flash 422B with zero error) |
| **Self-Contained Multimodal & Auxiliary Weights** | Typically separate `mmproj.gguf` + separate draft files | Single `.roq` container bundles language backbone + `ROQ-FP8M` Vision/Video/Audio encoders (50L ViT-G/14, 30L Pixtral, 27L SigLIP2, 24 kHz LiquidCodec) + native MTP drafter + zero-VRAM `mmap` Engram tables (`ROQ-MXFP4`) |

> Note: `src/kernels/roq_ft_kernels.hip` and `include/roq/ft_codecs.h` are kept self-contained so the `ROQ-FT` codec math and kernels can be inspected, microbenchmarked, or reused independently of the `.roq` container.

---

## 2. ROQ v4 Quantization Design

1. **Zero-LUT Algebraic `16×16`-Tile Trellis (`ROQ-FT15` .. `ROQ-FT60`, `ROQ-PLAIN8`)**
   - Encodes `16×16` tiles using **zero-LUT algebraic step functions** (`ft_word_syav` for `1.5–3.0 bpw` and split coarse+fine algebraic decoding for `3.5–6.0 bpw`).
   - Each Wave32 fetches 4 consecutive tiles in full 128-byte coalesced bursts (`ft_decode_4tiles_shfl`), decodes purely via `__shfl` + integer ALU straight into packed `uint8x4`, and feeds AMD's **`v_dot4_i32_iu8`** (decode GEMV) and **`v_wmma_i32_16x16x16_iu8`** (prefill/speculative WMMA) with **zero LUTs in LDS**.
2. **Two-Sided `FWHT-128` + Shrinkage Block-16 LDLQ + Exact-KL MCKP**
   - Weights are rotated on both sides (`V · W · U^T`) with 128-wide Wave32 Rademacher Walsh-Hadamard transforms, quantized via Block-16 Parallel LDLQ with Ledoit-Wolf Hessian shrinkage (`kShrink = 0.15`) and closed-form FP64 Hessian row-scale refit, and allocated bit budgets via a **Multiple-Choice Knapsack Problem (MCKP)** solver over per-component exact full-vocabulary KL sensitivity probes (protecting tiny high-leverage layers like `k_proj` / `v_proj` at `ROQ-PLAIN8`).
3. **Pure C++20/HIP Zero-Python Runtime & `SCR=0B` Kernel Standard**
   - All core executables (`roq-serve`, `roq-cli`, `roq-quantize`, `roq-calib`, `roq-bench`) have zero Python runtime dependencies, and every HIP kernel in `src/kernels/` and `src/quantizer/` is audited with `-Rpass-analysis=kernel-resource-usage` targeting `gfx1201` for `ScratchSize [bytes/lane]: 0`, `SGPRs Spill: 0`, and `VGPRs Spill: 0`.

---

## 3. Verified AMD RDNA 4 (`gfx1201`) Kernel & Systems Findings

1. **Multi-Block Zero-LDS Split-K for All `M=1` Decode Shapes (`N ≤ 16384`)**
   - On R9700 (64 CUs), `M=1` projections with `N / 128 ≤ 64` (e.g., `H=6656` → `gx=52`, or GQA `k_proj`/`v_proj` `N=256..512` → `gx=2..4`) under-utilize CUs under intra-block LDS Split-K.
   - Splitting `K` across `grid.y` (`kblocks = 2..16`) with zero LDS and zero `__syncthreads()` in Stage 1 + a tiny 1-wave-per-128-rows Stage 2 (whose `≤ 128 KB` partial buffer stays 100% L2-resident) sustains **`615–621 GB/s`** (`96–97%` of raw 640 GB/s GDDR6) on `ROQ-FT30`/`FT40`.
2. **Register-Direct Zero-LDS `BM=16` Split-K INT8 WMMA for Speculative Verification (`M = 5..16`)**
   - Dedicated `BM=16` register-direct Split-K `v_wmma_i32_16x16x16_iu8` (`0 B` LDS, `50–54` VGPRs, `SCR=0B`) avoids 50–75% wasted warps at DFlash-2 (`M=16`) or DFly2.1 (`M=8`) widths, reaching **`533–867 GB/s`** at `M=16`.
3. **`BM=128 × BN=128` Cooperative-LDS INT8 WMMA (`IM_COUNT=4`, `SCR=0B`)**
   - Streaming `a_frag` per `im` while holding `b_frag[2]` and using compile-time `im` indexing in the inverse-FWHT epilogue keeps `acc[4][2]` 100% in VGPRs (`114–118` VGPRs, `12` waves/SIMD, `ScratchSize: 0`), halving weight loads, trellis decode ALU, and `sB` LDS writes during prefill.
4. **Single-Pass `SCOPE_SYSTEM` Coherent BF16-Push P2P AllReduce + Epilogue Fusion (`SCR=0B`)**
   - Pushing BF16 halves PCIe traffic; reading peer fine-grained VRAM once with `__hip_atomic_load(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)` avoids stale L0 cache lines and fuses `AllReduce + PostNorm + ResidualAdd + NextPreNorm`, eliminating 104 kernel launches and DRAM roundtrips per step.
5. **Zero-Dependency `io_uring` `O_DIRECT` + `SYS_cachestat` Read-Once Dual-GPU Loader**
   - Probing the Linux page cache via `SYS_cachestat` automatically chooses zero-copy `mmap` (warm: `14.72 GB/s` dual-GPU DMA) vs. `io_uring` `O_DIRECT` into a `256 MiB` pinned DMA ring (cold: `5.22 GB/s` sustained NVMe → VRAM, **19.8×–46.8×** faster cold loads without page-cache pollution).
6. **Continuous-Batched Speculative Decoding (`B = 1..8`) with Adaptive Draft Width**
   - Dynamically stepping down draft length at `B ≥ 2` (`V=8` on DFlash-2 so `B=2` hits `T=16` on `BM=16` Split-K WMMA; `k=3→2` on causal DFly2.1) keeps batched speculation faster than `--no-mtp` across `B=1..8`.
7. **Exact Lossless Dead-Neuron Compaction (`ReLU²` MoE)**
   - Scanning all `135.8M` `ReLU²` MoE neurons in NemoChonk Flash 422B removed `22.0M` (`16.22%`) exact-zero dead neurons losslessly; by contrast, `Hy4.1-flash` (`32.2M`) and `DeepSeek-V4.1-Flash` (`35.4M`) had `0` dead neurons — dead-neuron audits must always be verified per model.

---

## 4. Multi-GPU Scaling (`TP` & `PP`) & ROCm 7.x / 10.x Support

- **Tensor Parallelism (`--tp 1|2`)**: Uses `DualR9700Comm` direct-VRAM P2P AllReduce across 2× R9700.
- **Pipeline Layer Splitting (`--pp 2..8`)**: Uses exact dynamic-programming VRAM-balanced block partitioning (`compute_pp_partition`) and event-chained asynchronous `PipelineStageComm` handoffs across arbitrary GPU counts (including odd counts like **`3× R9700 = 96 GB`**, which places `NemoChonk-Flash-422B v4-turbo` 100% in pure VRAM with zero GTT spillover and zero per-layer AllReduce).
- **ROCm 7.x & 10.x Auto-Detection**: Starting with ROCm 7.14 and continuing through ROCm 10.x, AMD moved to **TheRock** modular packaging (`/opt/rocm/core-*`, `/opt/rocm/llvm/bin/clang++`). [CMakeLists.txt](../CMakeLists.txt) automatically probes `ROCM_PATH` and locates `clang++` across both ROCm 7.x and 10.x without manual flags, and [Dockerfile](../Dockerfile) builds against either base via `--build-arg ROCM_BASE=rocm/dev-ubuntu-24.04:10.1.0-full`.
