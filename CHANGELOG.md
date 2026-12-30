# Changelog

All notable changes to **ROQ (ROCm-Optimal Quantization & Inference Engine)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added
- **Muse-Glimmer-1.5-30B (`muse_glimmer`) Native DFlash-2 Block-16 (`k=15`) Speculative Decoding & Zero-LDS `BM=16` Split-K WMMA**:
  - **5-Layer DFlash-2 Drafter Runtime, Quantizer & Static HIP Graphs (`SCR=0B`, `SPILL=0`)**:
    - Complete native support for Meta's 5-layer DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`): target aux hidden state capture after layers `{1, 13, 25, 37, 49}`, column-split `fc` (`16,640`/GPU on `TP=2`), contiguous 4096-slot per-sequence BF16 ring KV (`launch_mg_dflash_ctx_kv_store`), non-causal sliding-window (`W=2048`) BF16→FP32 WMMA attention (`launch_mg_dflash_attn_wmma`), grouped dynamic depthwise convolution (`taps=2, group=16, block=16`, `launch_mg_dflash_grouped_conv`), exact 2-stage descending Top-16 logits (`launch_mg_logits_topk16`), single-launch 512-thread rank-256 15-step `candidate_selector` walk (`launch_mg_dflash2_selector_walk`), and dynamic `d_pos_ptr` in `mg_gqa_prefill_wmma_kernel` enabling 100% graphed `T=16` verification.
    - Three Static HIP Graphs (`draft`, `verify`, `verify_sample`) with bit-exact `ROQ_GRAPH=0` vs `ROQ_GRAPH=1` parity, exact greedy & lossless stochastic speculative rejection sampling, `O(1)` KV rollback preserving full `16K → 1,048,576` context, `.roq` quantizer packing (`ROQ_FLAG_HAS_MTP`), instant `4.3 s` `ROQ-PLAIN8` runtime SafeTensors auto-attach (`+3.28 GB` VRAM, exact `BF16` acceptance parity), `--draft-from <dir>` / `--mtp 1..31` CLI & server flags, and `scripts/run-roq-muse-glimmer-30b.sh` integration.
  - **Shared `gfx1201` `BM=16` Split-K WMMA & Coherent `16-CU` `T=16` P2P AllReduce**:
    - Zero-LDS, barrier-free `roq_ft_gemm_wmma_m16_direct_kernel` + Split-K `s1`/`s2` (`0 B` LDS, `50–54` VGPRs) in `src/kernels/roq_ft_kernels.hip` (`16 MB` pre-allocated scratch) and intra-block Split-K=4 `bf16_linear_wmma_m16_kernel` in `src/kernels/roq_gemv_decode.hip` for `M = 5..16`.
    - Upgraded `p2p_allreduce.hip` with 64-CU `p2p_large_push_bf16` + 16-CU 1-pass coherent `SCOPE_SYSTEM` `p2p_large_mg_postnorm_prenorm_kernel` (`T=16`) and fixed a pre-existing `80 B` scratch spill in the `T=1` fused postnorm-prenorm kernel (all kernels `SCR=0B`, `0` spills).
  - **Verified Live (`muse-glimmer-30b-v4-turbo.roq`, `1× & 2× AMD R9700`)**: Up to **`383.0 tok/s` (`5.0×`)** Math / **`369.7 tok/s`** JSON+Primes / **`579.2 tok/s`** peak JSON on `TP=2`, **`283.7 tok/s` (`6.7×`)** Math on `TP=1`, and **`373.8 tok/s`** (`76.2%` prefix cache hit, `TTFT = 44.9 ms`) in live pre-warmed multi-turn `roq-serve` (`benchmarks/muse_glimmer_dflash2.md`), with 5 new DFlash-2 GPU unit tests (`19/19` checks) and `13/13` CTest suites passing.
- **Tencent `Hy4.1-flash` (`hy_v4_flash`, `220B-A12B`) High-Speed `gfx1201` Optimization & Native DFly2.1 Speculative Block-Drafting**:
  - **Phase 1 — `gfx1201` Core Prefill, TTFT & Plain-Decode Acceleration (`SCR=0B`, `SPILL=0`)**:
    - Native `gfx1201` BF16 WMMA Absorbed Gated MLA (`hy4_mla_absorbed_attn_wmma_kernel`, `31.7 KB` LDS, 16 Q heads/block, `v_cvt_pk_f32_fp8_e32`) + 4-wave `128B`-burst vectorized `T=1` decode (`hy4_mla_absorbed_decode_vec_kernel`) + `float4`-vectorized Split-K reduce (`hy4_mla_split_reduce_kernel`).
    - Native BF16 WMMA `W_UK_T`/`W_UV` batched head projections (`hy4_batched_head_proj_wmma_kernel`, `BM=16/32`) + register-pinned `uint4` 16B-burst `K=512` FP8 decode (`hy4_batched_head_proj_fp8_k512_kernel`).
    - 64-CU Split-K `iHC` pre-projection (`hy4_ihc_pre_splitk_kernel` + `hy4_ihc_pre_finish_kernel`), fused Q-split+MRoPE & KV-norm+MRoPE+write (`-168 launches/tok`), parallel multi-CU compressed indexer pooler + 16-slot ring `O(1)` rollback (`hy4_indexer_restore_tail_kernel`), fused 3-projection `M=1` `ROQ-FT` GEMV (`launch_roq_ft_3proj_fused_m1`), native BF16 router + 512-thread register-resident top-16 selection, high-occupancy 64-CU `bf16_linear_m8_kernel`, and fused BF16-push P2P AllReduce + sandwich RMSNorm + parallel 8-token `iHC`/single-stream residual add (`p2p_allreduce_hy4_post_kernel`).
    - Shared `ROQ-FT` upgrades: native `gfx1201` INT8 WMMA dispatch for `M=5..8` (`N >= 2048`), `T=6..8` `ROQ-FT` MoE deduplication (`local_experts >= 128`), and `M=8` batched `ROQ-FT` LM-head argmax.
  - **Phase 2 — Native DFly2.1 Block-8 Speculative Drafting (`model.dfly_layers.*`, `k=7`)**:
    - Complete 5-layer dense DFly2.1 runtime, `.roq` quantizer packing (`ROQ_FLAG_HAS_MTP`), and instant `< 0.5s` on-the-fly SafeTensors runtime attachment (`attach_mtp_from_dir` with lossless 1-pass `ROQ-PLAIN8` + per-32 FP8M `kv_b_proj`, `+0.91 GB` VRAM across `2× R9700`).
    - Exact `fuse012` MTP fusion, deterministic wave+block prefix `dfly_build_topk` sharing target KV & sparse top-k from producer layers `{25,29,33,37,41}`, 7-step rank-128 SwiGLU `logit_correction` with fused local vocab-shard argmax (`hy4_dfly_lc_add_argmax_s1_kernel`), confidence head kernel, lossless greedy & exact speculative rejection sampling verification (`T=8`), `O(1)` KV + compressed indexer tail rollback, and Static HIP Graphs for draft (`T=7`), logit correction (`7` steps), and verify (`T=8`, independent greedy & stochastic slots).
    - Verified live on `2× AMD R9700` (`hy4.1-flash-v4-turbo.roq`, `45.95 GB` VRAM): Prefill `316.1 → 1,399.8 tok/s` (`4.43×`), warm TTFT `252.7 → 48.0–72.0 ms`, plain decode `46.8 → 65.7+ tok/s`, and prewarmed DFly2.1 decode `75.2–215.5 tok/s` (`3.15–7.96 tok/step`, `150.4 tok/s` on math reasoning, `98.9 tok/s` on Python code), with `13/13` CTest suites (including 10 `test_hy_v4_flash_ops` GPU tests) passing and `SCR=0B` / `SPILL=0` across all modified HIP kernels.
- **Tencent `Hy4.1-flash` (`hy_v4_flash`, `220B-A12B`) Architecture Plug-In**:
  - Full zero-spill AMD RDNA 4 (`gfx1201`, Wave32) implementation (`33/33` kernels at `SCR=0B`, `SGPRs Spill: 0`, `VGPRs Spill: 0`, `Occupancy: 16 waves/SIMD` in `src/kernels/hy_v4_flash_ops.hip`): 4-stream Identity Hyper-Connections (`iHC` + `hc_head`), Hybrid Absorbed Gated MLA (`12 DSA` + `30 SWA-512` 1024-slot ring, Split-K=8 Static HIP Graphs, learnable attention sinks, Interleaved 3D MRoPE `[12, 10, 10]`), Ratio-4 FP32 Gated Compressed Lightning Indexer (`kpool=4`, `topk=2048`), `512E` top-16 clamped-SwiGLU LatentMoE (`H_lat=1536, I=1536`), zero-VRAM mmap Engram tables with bit-exact pure-C++20 NumPy `SeedSequence + PCG64` hash multipliers (`12/12` verified), and bundled 27L SigLIP2 ViT (`ROQ-FP8M`) with image + native video support.
  - Multi-GPU ROQ v4 quantizer (`src/quantizer/hy_v4_flash_quantize.cpp`) with Wave32 fast trellis + L2 row-scale refit, cross-projection aligned FWHT-128 activation reuse seeds, exact bitwise dead-neuron audit (`0/32,243,712` dead), pre-split per-32 FP8 absorbed `kv_b_proj`, and `O(1)`-RAM streaming Engram compression (`440.54 GB` BF16 → `77.52 GB` `v4-turbo`, `45.30 GB` 100% pure VRAM across `2× R9700` + `33.66 GB` mmap FP4 Engram).
  - Native `Hy4.1-flash` BPE tokenizer, exact `chat_template.jinja` (`reasoning_effort: high|no_think`), `<think:opensource>` + `<tool_calls:opensource>` streaming/non-streaming OpenAI tool-calling parser, `kpool=4`-aligned prefix-cache reuse, portable launcher script (`scripts/run-roq-hy4.1-flash.sh`), and CTest #13 (`tests/test_hy_v4_flash_ops.hip`).
- **Project Governance & Licensing**: Added Apache License 2.0 (`LICENSE`), third-party attribution (`NOTICE`), `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `AGENTS.md`, `CODE_OF_CONDUCT.md`, GitHub issue/PR templates, and `SPDX-License-Identifier: Apache-2.0` headers across all first-party source files.

### Fixed
- **Cross-Architecture TP=2 Grouped-WMMA MoE Scratch Deadlock (`src/kernels/roq_ft_kernels.hip`)**: Switched `g_ft_scratch_mtx` to per-device mutexes (`g_ft_scratch_mtx[8]`) and pre-allocated `d_moe_gu` to the full `32M`-float chunk ceiling upfront so `hipFree` never synchronizes mid-TP2 P2P AllReduce when prompts grow beyond warm-up length.
- **Universal `gfx1201` BF16 WMMA GEMM**: Added zero-spill `bf16_linear_wmma_kernel<1|2>` (`VGPR=63–93`, `Occ=12–16`, `SCR=0B`) inside `launch_bf16_linear` (`src/kernels/roq_gemv_decode.hip`), accelerating `--bf16-ref` prefill by up to `29.9×` (`28.6 → 855.0 tok/s` on `Muse-Glimmer-1.5-30B`) and speeding up BF16 projections across all 7 architectures.
- **Full 7-Architecture Zero-Spill (`SCR=0B`) Optimization Pass**:
  - **Shared `ROQ-FT` Kernels**: Upgraded dense (`roq_ft_gemm_wmma_tpl_kernel`) and GPU-resident grouped MoE (`roq_ft_moe_grouped_wmma_kernel`) INT8 WMMA kernels to 4-tile full-128B cache-line bursts (`105–160 TOPS`), plus `T=2..5` `ROQ-FT` MoE expert deduplication and `B=1..5` batched `ROQ-FT` LM-head argmax.
  - **DeepSeek-V4 (`deepseek_v4`)**: Hardware `v_cvt_pk_f32_fp8_e32`, bit-exact BF16 WMMA Lightning Indexer (`1.86e-9` error), BF16 WMMA CSA2 Sparse Attention prefill and Split-K decode, Dual-Parity Static HIP Graphs (greedy & stochastic Top-K), cross-projection `ROQ-FT` input-FWHT reuse, and aligned quantizer FWHT seeds.
  - **Qwen4 (`qwen4`) & Mistral-5 (`mistral5`)**: Fixed missing shared expert in Qwen4 `ROQ-FT` MoE paths, added Qwen4 27L ViT BF16 WMMA FA2, cross-projection `ROQ-FT` reuse (PLE/GDN/QSA/shared), Mistral-5 `B<=5` batched `ROQ-FT` LM-head argmax, and L1-cached vectorized loads in `roq_qt_gemv_kernel` & `roq_nvfp4_gemv_kernel`.
  - **Muse-Glimmer (`muse_glimmer`)**: Native BF16 WMMA FA2 prefill, 8-warp cooperative vectorized batch decode, power-of-2 ring masking, `ROQ-FT` split-MLP reuse, and `B<=5` batched FT LM-head argmax.
  - **Inkling-2 (`inkling2`)**: Native FP16 WMMA FA2 prefill fusing 16D Toeplitz `rel_bias`, Attention Sink, and Sigmoid Gate; power-of-2 ring masking; and `ROQ-FT` QGRS/K/V reuse.
  - **LFM3 / LFM2.5 (`lfm3`, `lfm2`) & Shared Multimodal ViT**: Native BF16 WMMA GQA prefill and ViT FA2 (`lfm_ops.hip`, `multimodal_vision.hip`).

---

## [0.1.0] — 2026-12-30

Initial public development milestones on `2× AMD Radeon AI PRO R9700` (`gfx1201`):

### Architectures & Multimodal Support
- **7 Registered Architecture Plug-Ins (`ModelRegistry`)**: `qwen4` (`Qwen4-35B-A3B`), `mistral5` (`NemoChonk-Nano-95B-A7B`, `NemoChonk-Flash-422B-A24B`), `inkling2` (`Inkling-2-Mini`), `muse_glimmer` (`Muse-Glimmer-1.5-30B`), `deepseek_v4` (`DeepSeek-V4.1-Flash-1214`), `lfm3` (`LFM3-Omni-2B` / VL / Audio / Text), and `lfm2` (`LFM2.5-1.2B`, `VL-3B`, `8B-A1B`).
- **Full Omni-Modality Pipeline**: Native `ROQ-FP8M` vision/video encoders across all multimodal architectures, `LFM3-Omni` 17L audio encoder + 3L MaskGIT depth decoder + 8L LiquidCodec 24 kHz WAV speech synthesis, and universal zero-Python image/video/audio decoding with automatic model-spec adaptation (`src/engine/media_codec.cpp`).

### Quantization & Calibration Engine
- **ROQ v4 (`ROQ-FT15..FT60` + `ROQ-PLAIN8`)**: Zero-LUT algebraic `16×16`-tile trellis codecs with Two-Sided `FWHT-128` Rademacher rotations, Wave32 Viterbi & Block-16 parallel LDLQ with Ledoit-Wolf shrinkage, closed-form L2/Hessian row-scale refit, and `58×` accelerated GPU Wave32 trellis encoder.
- **ROQ v3 Codecs & Distillation**: `ROQ-QT10..QT30` v2 (Viterbi-EM + WAVA tail-biting trellis + `ReLU²` Cauchy-Schwarz scaling), `ROQ-L2/L3/L4-NF4`, `ROQ-T158` ternary, `ROQ-MXFP4`/`ROQ-NVFP4`/`ROQ-FP8M`, `ROQ-NG2/NG3`, MCKP KL-sensitivity bit allocation, CoreQ, Stage-2 dynamic-KL row-scale distillation, and universal exact bitwise dead-neuron audit & lossless compaction (`16.26%` on `Flash-422B`).

### Inference Engine & Serving
- **RDNA 4 (`gfx1201`) Core Engine**: Coherent `SCOPE_SYSTEM` Direct-VRAM PCIe P2P AllReduce (`DualR9700Comm`), Static HIP Graphs (greedy, stochastic Top-K, and MTP speculative decoding), dynamic `16K → 1,048,576` (1M) KV cache growth (`ROQ-KV2..4`, `FP8`, `BF16`, DSA, SWA, CSA2), and 3-tier `VRAM + contiguous GTT slab + pinned bounce` placement for 422B–544B models.
- **OpenAI API Server (`roq-serve`) & CLI (`roq-cli`)**: Continuous batching (`B = 1..64`), LRU prefix KV cache, native per-model reasoning and tool-calling parsers, live prefill/decode/cache/MTP telemetry in CLI logs, SSE/JSON `usage`, `/health`, and `/metrics`, clean `Ctrl+C` (`SIGINT`/`SIGTERM`) GPU teardown, and portable launcher scripts in `scripts/`.
- **Verification & Benchmarks**: 12 CTest GPU/CPU unit test suites (`test_codecs`, `test_ft_codecs`, `test_p2p`, `test_registry`, `test_media`, `test_multimodal_vision`, and per-architecture op tests) plus full per-model reports and SVG charts under `benchmarks/`.
