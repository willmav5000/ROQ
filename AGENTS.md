# AGENTS.md — Engineering Guide for ROQ

This guide gives coding agents and contributors the exact build, test, kernel-audit, and repository rules for **ROQ (ROCm-Optimal Quantization & Inference Engine)**.

---

## 1. Project Mission & Non-Negotiable Constraints

- **AMD ROCm/HIP Exclusive (`gfx1201`, Wave32)**: Optimize exclusively for AMD GPUs (primary target: `1×` and `2× AMD Radeon AI PRO R9700`, `32 GB` GDDR6 each). Never add CUDA codepaths or weaken RDNA 4 specialization for cross-vendor portability.
- **Zero Python Runtime Dependencies**: All core executables (`roq-quantize`, `roq-calib`, `roq-cli`, `roq-serve`, `roq-bench`, `roq-microbench`) are pure C++20/HIP. Only offline benchmark/chart scripts live in `tools/`.
- **Zero-Scratch / Zero-Spill Kernel Standard**: Every new or modified HIP kernel in `src/kernels/` or `src/quantizer/` MUST pass `-Rpass-analysis=kernel-resource-usage` with:
  - `ScratchSize [bytes/lane]: 0`
  - `SGPRs Spill: 0`
  - `VGPRs Spill: 0`
- **Long-Context Preservation**: Keep dynamic KV growth supporting `16K → 1,048,576` tokens (minimum `250K` preserved).
- **Known Intentional Safety Guard**: Keep `ROQ_USE_FP8_WMMA` opt-in (FP16 WMMA default) in `src/kernels/roq_moe_fused.hip` because outlier Qwen4 MoE activations can exceed FP8 E4M3 range (`448`).

---

## 2. Build, Audit & Test Commands

### Configure & Build
```bash
cmake -B build -S . -G Ninja \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-7.14/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201

cmake --build build -j$(nproc)
```

### Run All Unit Tests (15 CTest Suites)
```bash
ctest --test-dir build --output-on-failure
```

### Audit Kernel Register & Scratch Usage (`SCR=0B`)
```bash
HIPCC=$(grep -m1 '^CMAKE_HIP_COMPILER:' build/CMakeCache.txt | cut -d= -f2)
"$HIPCC" -x hip --offload-arch=gfx1201 -O3 -std=c++20 -Iinclude -D__HIP_PLATFORM_AMD__ \
  -Rpass-analysis=kernel-resource-usage -c src/kernels/<file>.hip -o /tmp/audit.o
rm -f /tmp/audit.o
```

### Linking Standalone Scratch HIP Programs
Compile `.hip` to `.o` with `-c` first, then link `.o` + `build/libroq_*.a` with `-L/opt/rocm/core-7.14/lib -Wl,-rpath,/opt/rocm/core-7.14/lib -lamdhip64` in a second invocation (do not pass `.a` archives directly alongside `.hip` sources in one `clang++ -x hip` call).

---

## 3. Repository & Architecture Map

| Path | Responsibility |
|---|---|
| `include/roq/` | Public headers: `.roq` container (`format.h`), fast weight loader (`fast_io.h`), codecs (`codecs.h`, `ft_codecs.h`), PEFT/3D-MoE LoRA (`lora.h`), `ModelRegistry` (`model_registry.h`), per-arch config/kernels/runtime headers, media (`media.h`), JSON (`json.h`) |
| `src/common/` | `.roq` I/O, `io_uring`/`O_DIRECT`/`cachestat` fast loader (`fast_io.cpp`), PEFT LoRA loader & GPU registry (`lora_loader.cpp`), SafeTensors mmap reader, universal/QT-v2 codebooks, per-arch config parsers |
| `src/kernels/` | All AMD `gfx1201` HIP kernels: `roq_ft_kernels.hip` (ROQ v4 trellis GEMV/WMMA/MoE), `roq_lora.hip` (Wave32 decode + Split-K BF16 WMMA + 3D MoE LoRA), `roq_gemv_decode.hip` (ROQ v3 GEMV + `bf16_linear_wmma_kernel`), `roq_gemm_wmma.hip`, `roq_moe_fused.hip`, `fwht_wave32.hip`, `p2p_allreduce.hip` (`DualR9700Comm`), `multimodal_vision.hip`, plus per-arch `*_ops.hip` |
| `src/quantizer/` | Multi-GPU quantizers, Wave32 trellis/LDLQ/lattice encoders, MCKP bit allocator, Hessian/KL calibrator (`roq-calib`) |
| `src/engine/` | `ModelRegistry`, all 8 model loaders & executors, tokenizers (BPE / Tekken v15 / `o200k_base`), `media_codec.cpp`, multimodal vision/audio, `roq-cli`, `roq-serve` |
| `tests/` | 15 GPU/CPU unit tests covering codecs, fast I/O (`test_fast_io`), LoRA/3D-MoE LoRA (`test_lora`), P2P AllReduce, media, multimodal vision, registry, and every architecture's kernels |
| `scripts/` | Portable `roq-serve` launcher scripts (resolve repo root dynamically via `BASH_SOURCE`; zero hardcoded paths) |
| `benchmarks/` | Full per-model benchmark reports, raw logs, per-task JSONs, and SVG charts |
| `third_party/` | Vendored third-party headers (`stb_image.h` — MIT / Public Domain; **do not alter its license header**) |

### Registered Model Plug-Ins (`./build/roq-cli --list-archs`)
1. `qwen4` — `Qwen4-35B-A3B` (GDN + QSA + HC + 256E MoE + PLE + 27L ViT + MTP)
2. `mistral5` — `NemoChonk-Nano-95B-A7B` & `NemoChonk-Flash-422B-A24B` (3-stream Wide Residual + GDP + NoPE DSA + 512E MoE + 30L Pixtral ViT + MTP)
3. `inkling2` — `Inkling-2-Mini` (24L/48-visit Looped MoE + ShortConv + NoPE RelBias/Sink + 128E SiTU MoE)
4. `muse_glimmer` — `Muse-Glimmer-1.5-30B` (52L Dense 3:1 SWA-2048/Global NoPE GQA + Output Gate + 50L ViT-G/14 Video/Image + 5L **DFlash-2 Block-16 Speculative Drafting** + Static HIP Graphs)
5. `deepseek_v4` — `DeepSeek-V4.1-Flash-1214` (40L 4-stream `mHC` + CSA2 w/ 512-top-k WMMA Indexer + 384E MoE + 384M-row Engram + 32L ViT + Dual-Parity HIP Graphs)
6. `lfm3` — `LFM3-Omni-2B` (ShortConv `K=7` + SWA-256/Global GQA + 14L ViT + 17L Audio Encoder + Depth Decoder + 24 kHz LiquidCodec)
7. `lfm2` — `LFM2.5-1.2B` / `VL-3B` / `8B-A1B` (ShortConv `K=3` + QK-RMSNorm GQA + Dense or 32E/64E MoE + 27L SigLIP2 ViT)
8. `hy_v4_flash` — `Tencent Hy4.1-flash` (`220B-A12B`: 4-stream `iHC` + Hybrid BF16 WMMA Absorbed Gated MLA `12 DSA / 30 SWA-512` w/ Ratio-4 Compressed Indexer & `O(1)` Rollback + `512E` LatentMoE + 4× zero-VRAM mmap Engram + 5L **DFly2.1 Block-8 Speculative Drafting** + 27L SigLIP2 ViT + Static HIP Graphs)

---

## 4. Verification, Licensing & Repo Hygiene Rules

- **SPDX Headers**: Every new first-party source file MUST start with:
  ```cpp
  // Copyright (c) 2026 Will Mather
  // SPDX-License-Identifier: Apache-2.0
  ```
  (Use `#` comment syntax for CMake, shell, and Python files, placed immediately after any shebang.) Never overwrite headers in `third_party/`.
- **HIP Graph Safety**: Never call `hipMalloc`, `hipFree`, or synchronous host transfers inside `hipStreamBeginCapture` / `record_decode_rank`. Always pre-allocate scratch buffers and invalidate graphs on KV-capacity or indexer-bucket growth. Verify eager (`ROQ_GRAPH=0`) vs graphed (`ROQ_GRAPH=1`) token parity.
- **Server Cleanup**: Whenever testing `roq-serve` live, always stop it cleanly with `SIGINT`, verify `exit_code=0`, and confirm zero leftover `roq-serve` processes remain.
- **Repository Hygiene**:
  - Never stage or commit `info.md` or scratch artifacts into the repository.
  - Never put raw benchmark tables inside `README.md` — put benchmark reports and charts in `benchmarks/` and link to them.
  - Never commit hardcoded local workspace paths inside `scripts/`.
