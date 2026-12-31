# ROQ Benchmarks

All ROQ quality, logit-fidelity, capability, 1M-context, load-speed, and throughput benchmarks live in this directory.

## Engine & Infrastructure Reports

- **[Continuous-Batched Speculative Decoding (`B = 1..8`, Greedy & Stochastic)](batched_speculative.md)** — Native batched DFlash-2, DFly2.1, and MTP across `roq-serve` and all 4 speculative architectures (`muse_glimmer`, `mistral5`, `hy_v4_flash`, `qwen4`) plus true batched `B=1..16` plain decode on `hy_v4_flash`: **`Muse-Glimmer-1.5-30B`** up to **`313.3 tok/s`** (`TP=2`, `236.6 tok/s` / `2.17×` at `B=2`, `141.8 tok/s/user`) and **`229.4 tok/s`** (`TP=1`, beating `--no-mtp` at every `B=1..8`), **`NemoChonk-Nano-95B`** **`298.5 tok/s`** (`B=8`, `1.22×` agg / `1.36×` per-user), **`Hy4.1-flash 220B`** **`173.9 tok/s`** (`B=8`, beating true-batched `--no-mtp` at every `B=1..8`, **`2.50×`** vs prior serial `B=8`), and **`NemoChonk-Flash-422B`** **`40.1–40.2 tok/s`** (`B=8`, zero OOM via `512 MiB` VRAM-headroom GTT spill).
- **[Fast Weight Loader (`io_uring` + `O_DIRECT` + `cachestat` + Read-Once Dual-GPU)](fast_io_loader.md)** — Zero-dependency Linux `io_uring` `O_DIRECT` + `SYS_cachestat` warm-cache oracle + persistent `256 MiB` pinned DMA ring across all 8 architectures: **`Hy4.1-flash`** (`197.6 s → 10.00 s` cold / `4.22–5.13 s` warm, **`19.8×–46.8×` faster**), **`NemoChonk-Nano-95B`** (`130.7 s → 18.47 s` cold / `12.78 s` warm, **`7.1×–10.2×` faster**), **`Muse-Glimmer-30B`** (`18.1 s → 5.30 s` `TP=2` / `2.97 s` `TP=1` cold, `2.33–2.58 s` warm), **`NemoChonk-Flash-422B`** (`36.18 s` cold into 54.3 GB VRAM + 28.5 GB GTT), and **`5.22 GB/s` cold / `14.72 GB/s` warm** raw 8 GB dual-GPU DMA microbench with 100% bit-exact parity.

## Model Reports

- **[LiquidAI/LFM3-Omni-2B (`1× & 2× AMD Radeon AI PRO R9700`)](lfm3_omni_2b_results.md)** — Head-to-head comparison of **Official BF16 (`4.48 GB` total)** against all 6 ROQ tiers (each bundling 24L LFM3 ShortConv-7 + SWA/GQA + 14L Vision/Native Temporal-2 Video + 17L Audio Encoder + 3L MaskGIT Depth Decoder + 8L LiquidCodec 24 kHz Speech Output):
  - **`ROQ-Max (FP8M · 2.44 GB / 2.28 GiB)`** (`KL 0.0271`, `99.88%` Top-5, `14.7K tok/s` prefill, `344.9 tok/s` `TP=2`)
  - **`ROQ-v4-Pro (FT40..60 · 1.66 GB / 1.54 GiB)`** (**`2.70×` smaller**, `KL 0.0415`, `99.84%` Top-5, `+2.76% ΔPPL`, **`9.9 ms` TTFT**, **`24.3K tok/s` prefill**, **`359.0 tok/s` `TP=2`** / `343.0 tok/s` `TP=1`, full OCR + Video + 24 kHz Speech Out + ASR verified)
  - **`ROQ-v4-Turbo (FT35..50 · 1.50 GB / 1.40 GiB)`** (`KL 0.1046`, `99.22%` Top-5, **`9.0 ms` TTFT**, **`25.3K tok/s` prefill**, **`382.0 tok/s`**, `3.0×` lower KL than `1.58 GB` NF4)
  - **`ROQ-v4-Ultra (1.32 GB)` & `ROQ-v4-Nano (1.18 GB)`** (**`464.5 tok/s` `TP=1`**, **`4,142 tok/s` `B=32`**, live `262K` `79.4 tok/s` / `1M` `23.7 tok/s` verified)

- **[LiquidAI LFM2 / LFM2.5 Family — Dense 1.2B, SigLIP2 VL 3B & 32E MoE 8B-A1B (`1× & 2× AMD R9700`)](lfm2_results.md)** — Head-to-head comparison against Official BF16 across all three LFM2.5 architectures:
  - **`LFM2.5-1.2B-Instruct`** (`2.34 GB` BF16 → `1.21 GB` `max` / `0.68 GB` `v4-pro` `505.4 tok/s` / `0.45 GB` `v4-ultra` **`6.3 ms` TTFT**, **`28.4K tok/s` 1K prefill**, **`578.4 tok/s` `B=1`** / **`5,985 tok/s` `B=32`**, `75.4` @ `262K` / `20.9` @ `1M`)
  - **`LFM2.5-VL-3B`** (`6.25 GB` BF16 w/ 27L SigLIP2 → `3.36 GB` `max` `KL 0.0178` / `2.08 GB` `v4-pro` `-0.04% ΔPPL` `99.77%` Top-5 `250.8 tok/s` / `1.56 GB` `v4-ultra` `13.6K tok/s` prefill, **`325.5 tok/s`**)
  - **`LFM2.5-8B-A1B` (32E MoE)** (`16.94 GB` BF16, `0 / 1,261,568` dead neurons → `4.88 GB` `max` `342.2 tok/s` / `4.38 GB` `v4-pro` **`371.1 tok/s` `TP=2`** / `3.80 GB` `v4-turbo` **`14.1K tok/s` Grouped-WMMA MoE prefill**, **`389.0 tok/s` `TP=2`** / `1.97 GB` `v4-nano` **`437.3 tok/s` `TP=1`**, **`3,485 tok/s` `B=32`**, `72.7` @ `262K` / `20.6` @ `1M`)

- **[deepseek-ai/DeepSeek-V4.1-Flash-1214 (`2× AMD Radeon AI PRO R9700`)](deepseek_v41_flash_results.md)** — Head-to-head comparison of **Official Native FP8/FP4 (`4.25 bpw active · 510.29 GB / 475.25 GiB`)** against **ROQ v4** (Wave32 Trellis + Exact L2 Row-Scale Refit + `0 / 35,389,440` Dead-Neuron Audit + CSA2 1M-Context + Engram FP4 + Zero-Copy Pinned GTT):
  - **`ROQ-v4-Turbo (2.11 bpw active · 250.14 GB / 232.96 GiB)`** (`-51.0%` vs native, **`78.4%` 5-suite raw / `83.0%` pooled (`83/100`)**, `25/25` HumanEval, `24/25` GSM8K, `94.60%` Top-5 vs native)
  - **`ROQ-v4-Ultra (1.55 bpw active · 213.53 GB / 198.86 GiB)`** (`-58.2%` vs native, **100% VRAM+GTT resident / `0` staged**, `59.7%` 5-suite raw / `69.0%` pooled, `25/25` HumanEval, `6/6` `<｜DSML｜>` Tool-Calling, **`18.0 tok/s` short / `12.4 tok/s` @ 262K / `9.2 tok/s` @ 1,048,500 (1M) ctx**)

- **[mistralai/NemoChonk-Flash-422B-A24B-Preview (`2× AMD Radeon AI PRO R9700`)](mistral5_flash_422b_results.md)** — Head-to-head comparison of **Official Native MXFP4/BF16 (`4.90 bpw · 258.26 GB / 240.52 GiB`)** against all 3 ROQ tiers (featuring **`ROQ-QT` Tail-Biting Trellis + Step-128 $H_z$ GPTQ + 16.26% Lossless Dead-Neuron Compaction**):
  - **`ROQ-Pro (2.62 bpw · 138.08 GB / 128.60 GiB)`**
  - **`ROQ-Turbo (1.66 bpw · 87.65 GB / 81.63 GiB)`** (`13.6 GiB` smaller than EXL3 `95.2 GiB`, `0/36` host-staged)
  - **`ROQ-Ultra (1.09 bpw · 57.73 GB / 53.77 GiB)`** (**100% Pure VRAM on `2× R9700`, `0.00 GB` System RAM**, `ROQ-QT v2` + WAVA + `ReLU²` Cauchy-Schwarz!)

- **[meta-models/Muse-Glimmer-1.5-30B (`1× & 2× AMD Radeon AI PRO R9700`)](muse_glimmer_30b_results.md)** — Head-to-head comparison of **Official BF16 (`16.00 bpw · 59.58 GB / 55.49 GiB`)** against **ROQ v4** (Zero-LUT Algebraic `16×16`-Tile Trellis `ROQ-FT15..FT60` + Two-Sided `FWHT-128` + Shrinkage Block-16 LDLQ + MCKP 208-component KL allocation + `v_dot4_i32_iu8` / `v_wmma_i32_16x16x16_iu8`, beating Ora Computing GGUF & ROQ v3 in size, speed, and capability):
  - **`ROQ-v4-Pro (4.08 bpw · 14.20 GB / 13.22 GiB)`** (`0.0328` KL — `-13.9%` lower KL than `19.49 GB` v3-Max!, `60.8 tok/s` `TP=2`)
  - **`ROQ-v4-Turbo (3.01 bpw · 10.49 GB / 9.77 GiB)`** (`83.8%` 5-suite raw / `87.2%` pooled = `95.7%` BF16 pooled, `71.7 tok/s` `TP=2`, smaller & faster than Ora `10.74 GB`)
  - **`ROQ-v4-Ultra (2.48 bpw · 8.65 GB / 8.05 GiB)`** (`70.4%` 5-suite raw / `77.2%` pooled, `79.8 tok/s` `TP=2` / `1,614 tok/s` prefill / `21.0` @ `262K` / `6.7` @ `1M`, smaller & faster than Ora `8.88 GB`)
  - **[Native DFlash-2 Block-16 (`k=15`) Speculative Decoding Report](muse_glimmer_dflash2.md)** — Official 5-layer `Muse-Glimmer-1.5-30B-assistant` (`ROQ-PLAIN8` `+3.28 GB` VRAM, exact BF16 draft parity, Static HIP Graphs, zero-LDS `BM=16` Split-K WMMA): up to **`383.0 tok/s` (`5.0×`)** Math / **`369.7 tok/s`** JSON+Primes / **`579.2 tok/s`** peak JSON on `TP=2`, **`283.7 tok/s` (`6.7×`)** Math on `TP=1`, and **`373.8 tok/s`** live multi-turn stochastic `roq-serve`.

- **[Qwen/Qwen4-35B-A3B (`2× AMD Radeon AI PRO R9700`)](qwen4_35b_a3b_results.md)** — Head-to-head comparison of **Original BF16 (`16.00 bpw · 113.65 GB`)** against all 4 ROQ tiers:
  - **`ROQ-Max (4.21 bpw · 29.94 GB)`**
  - **`ROQ-Pro (3.64 bpw · 25.88 GB)`**
  - **`ROQ-Turbo (3.54 bpw · 25.17 GB)`**
  - **`ROQ-Ultra (2.52 bpw · 17.92 GB)`**

- **[thinkingmachines/Inkling-2-Mini (`1× & 2× AMD Radeon AI PRO R9700`)](inkling2_mini_results.md)** — Head-to-head comparison of **Official Native NVFP4/MXFP8/BF16 (`5.79 bpw · 18.85 GB` LLM / `19.53 GB` total w/ ViT)** against all 4 ROQ tiers:
  - **`ROQ-Max (5.35 bpw · 17.43 GB / 16.23 GiB)`**
  - **`ROQ-Pro (4.40 bpw · 14.33 GB / 13.35 GiB)`**
  - **`ROQ-Turbo (3.36 bpw · 10.95 GB / 10.20 GiB)`**
  - **`ROQ-Ultra (2.72 bpw · 8.85 GB / 8.24 GiB)`**

- **[mistralai/NemoChonk-Nano-95B-A7B-Preview (`1× & 2× AMD Radeon AI PRO R9700`)](mistral5_nano_95b_results.md)** — Head-to-head comparison of **Official Native MXFP4/BF16 (`5.05 bpw · 59.98 GB` Lang+MTP / `63.29 GB` total)** against all 4 ROQ tiers:
  - **`ROQ-Max (4.45 bpw · 54.87 GB / 51.11 GiB)`**
  - **`ROQ-Pro (3.95 bpw · 48.68 GB / 45.34 GiB)`**
  - **`ROQ-Turbo (3.02 bpw · 37.24 GB / 34.68 GiB)`**
  - **`ROQ-Ultra (2.53 bpw · 31.21 GB / 29.07 GiB)`**

---

## Visual Summary — `LiquidAI/LFM3-Omni-2B` & `LiquidAI LFM2.5` Family

![LFM3-Omni-2B Size, KL Fidelity & Throughput Frontier](charts/lfm3_omni_2b_frontier.svg)

![LFM2.5 Family Size, KL Fidelity & Throughput Frontier](charts/lfm25_family_frontier.svg)

---

## Visual Summary — `deepseek-ai/DeepSeek-V4.1-Flash-1214`

![DeepSeek-V4.1-Flash Head-to-Head Capability Benchmarks](charts/deepseek_v41_flash_capability_comparison.svg)

![DeepSeek-V4.1-Flash Exact Full-Vocabulary 5-Domain KL Divergence & Perplexity Drift vs Official Native](charts/deepseek_v41_flash_kl_and_ppl_vs_native.svg)

![DeepSeek-V4.1-Flash Size, Speed & Live 1M-Context Frontier on 2× AMD R9700](charts/deepseek_v41_flash_size_speed_1m_ctx.svg)

---

## Visual Summary — `mistralai/NemoChonk-Flash-422B-A24B-Preview`

![Flash-422B Head-to-Head Capability Benchmarks vs Official Native](charts/mistral5_flash_422b_capability_vs_native.svg)

![Flash-422B Exact Full-Vocabulary 6-Domain KL Divergence & Top-5 Agreement vs Official Native](charts/mistral5_flash_422b_kl_and_ppl_vs_native.svg)

![Flash-422B Size, Quality Retention & Throughput Frontier on 2× AMD R9700](charts/mistral5_flash_422b_size_speed_quality.svg)

---

## Visual Summary — `meta-models/Muse-Glimmer-1.5-30B`

![Muse-Glimmer-1.5-30B Head-to-Head Capability Benchmarks vs Official BF16](charts/muse_glimmer_30b_capability_vs_bf16.svg)

![Muse-Glimmer-1.5-30B Exact Full-Vocabulary 5-Domain KL Divergence & Top-5 Agreement vs Official BF16](charts/muse_glimmer_30b_kl_and_ppl_vs_bf16.svg)

![Muse-Glimmer-1.5-30B Size, Quality Retention & Throughput Frontier on AMD R9700](charts/muse_glimmer_30b_size_speed_quality.svg)

---

## Visual Summary — `thinkingmachines/Inkling-2-Mini`

![Inkling-2-Mini Head-to-Head Capability Benchmarks vs Native NVFP4/MXFP8](charts/inkling2_capability_vs_native.svg)

![Inkling-2-Mini Exact Full-Vocabulary 6-Domain KL Divergence & Perplexity Drift vs Native](charts/inkling2_kl_and_ppl_vs_native.svg)

![Inkling-2-Mini Compression vs Accuracy & Live Throughput Frontier](charts/inkling2_size_speed_quality.svg)

---

## Visual Summary — `mistralai/NemoChonk-Nano-95B-A7B-Preview`

![Mistral-5 Head-to-Head Capability Benchmarks vs Native MXFP4/BF16](charts/mistral5_capability_vs_native.svg)

![Mistral-5 Exact Full-Vocabulary 6-Domain KL Divergence & Perplexity Drift vs Native](charts/mistral5_kl_and_ppl_vs_native.svg)

![Mistral-5 Compression vs Accuracy & Live Throughput Frontier](charts/mistral5_size_speed_quality.svg)

---

## Visual Summary — `Qwen/Qwen4-35B-A3B`

![Qwen4 Head-to-Head Capability Benchmarks vs Original BF16](charts/qwen4_capability_vs_bf16.svg)

![Qwen4 Exact Full-Vocabulary 6-Domain KL Divergence & Perplexity Drift vs Original BF16](charts/qwen4_kl_and_ppl_vs_bf16.svg)

![Qwen4 Compression vs Accuracy & Throughput Frontier](charts/qwen4_size_speed_quality.svg)

---

## Artifacts & Raw Logs

### LiquidAI LFM3-Omni-2B & LFM2.5 (Dense 1.2B, SigLIP2 VL 3B, 32E MoE 8B-A1B)
| File | Description |
|---|---|
| [lfm3_omni_2b_results.md](lfm3_omni_2b_results.md) | Complete LFM3-Omni-2B report (all 6 tiers vs Official BF16, 5-domain KL, `TP=1`/`TP=2`, `B=1..32`, `1M` ctx, OCR/Video/Speech-Out/Audio-In) |
| [lfm3_omni_2b_kl_vs_bf16.txt](lfm3_omni_2b_kl_vs_bf16.txt) | Raw `roq-bench --eval-domains` log (`5,110` held-out tokens across 5 domains vs Official BF16) |
| [lfm3_omni_2b_throughput_tp1.txt](lfm3_omni_2b_throughput_tp1.txt) | Raw `TP=1` throughput, `B=1..32` batching, and `262K → 1M` dynamic context logs |
| [lfm3_omni_2b_throughput_tp2.txt](lfm3_omni_2b_throughput_tp2.txt) | Raw `TP=2` throughput logs across all 6 `LFM3-Omni-2B` tiers |
| [lfm2_results.md](lfm2_results.md) | Complete LFM2.5 report covering `LFM2.5-1.2B-Instruct`, `LFM2.5-VL-3B` (27L SigLIP2), and `LFM2.5-8B-A1B` (32E MoE) |
| [lfm25_1.2b_kl_vs_bf16.txt](lfm25_1.2b_kl_vs_bf16.txt) | Raw 5-domain KL log for `LFM2.5-1.2B-Instruct` (`max`, `v4-pro`, `v4-turbo`, `v4-ultra`) vs Official BF16 |
| [lfm25_1.2b_throughput.txt](lfm25_1.2b_throughput.txt) | Raw `LFM2.5-1.2B-Instruct` throughput, `B=1..32` batching, and `1M` dynamic context logs |
| [lfm25_vl_3b_kl_vs_bf16.txt](lfm25_vl_3b_kl_vs_bf16.txt) | Raw 5-domain KL log for `LFM2.5-VL-3B` (w/ 27L SigLIP2) vs Official BF16 |
| [lfm25_vl_3b_throughput.txt](lfm25_vl_3b_throughput.txt) | Raw `LFM2.5-VL-3B` throughput logs |
| [lfm25_8b_a1b_kl_vs_bf16.txt](lfm25_8b_a1b_kl_vs_bf16.txt) | Raw 5-domain KL log for `LFM2.5-8B-A1B` (32E MoE) vs Official BF16 |
| [lfm25_8b_a1b_throughput_tp1.txt](lfm25_8b_a1b_throughput_tp1.txt) | Raw `LFM2.5-8B-A1B` `TP=1` throughput, `B=1..32` batching, and `1M` context logs |
| [lfm25_8b_a1b_throughput_tp2.txt](lfm25_8b_a1b_throughput_tp2.txt) | Raw `LFM2.5-8B-A1B` `TP=2` throughput logs |
| [lfm_serve_latency_prefill.txt](lfm_serve_latency_prefill.txt) | Live `roq-serve` warm TTFT (~24 tok), `1K` & `4K` prefill, and `B=1` decode sweep across all LFM3 & LFM2.5 models |

### DeepSeek-V4.1-Flash-1214 (ROQ v4 · 544B 40L mHC + CSA2 + 384E MoE + Engram)
| File | Description |
|---|---|
| [deepseek_v41_flash_results.md](deepseek_v41_flash_results.md) | Complete ROQ v4 report (`ROQ-v4-Turbo` 250.14 GB & `ROQ-v4-Ultra` 213.53 GB vs Official Native 510.29 GB, dead-neuron audit, 5-domain KL, 6-suite capability, live `262K → 1M` ctx) |
| [deepseek_v41_flash_kl_vs_native.txt](deepseek_v41_flash_kl_vs_native.txt) | Raw `roq-bench --eval-domains` log (`315` held-out tokens across 5 domains vs Official Native `510.29 GB`) |
| [deepseek_v41_flash_throughput_and_ctx.txt](deepseek_v41_flash_throughput_and_ctx.txt) | Raw throughput & standard 1,128-token PPL logs for `ROQ-v4-Ultra` and `ROQ-v4-Turbo` |
| [deepseek_v41_flash_1m_ctx_stress.txt](deepseek_v41_flash_1m_ctx_stress.txt) | Raw live `262,144 → 1,048,500` (1M) dynamic CSA2 KV cache stress test on `2× AMD R9700` |
| [deepseek_v41_flash_v4_turbo_eval.json](deepseek_v41_flash_v4_turbo_eval.json) | Per-task results for **`ROQ-v4-Turbo (2.11 bpw active · 250.14 GB / 232.96 GiB)`** (`106` matched tasks) |
| [deepseek_v41_flash_v4_ultra_eval.json](deepseek_v41_flash_v4_ultra_eval.json) | Per-task results for **`ROQ-v4-Ultra (1.55 bpw active · 213.53 GB / 198.86 GiB)`** (`106` matched tasks) |

### Mistral-5 Flash 422B-A24B
| File | Description |
|---|---|
| [mistral5_flash_422b_results.md](mistral5_flash_422b_results.md) | Complete Markdown report (4-way matched Native tables, 6-suite `Turbo` vs Pure-VRAM `Ultra`, 6-domain KL, `B=1..16` batching, `256K → 1M` ctx, dead-neuron audit) |
| [mistral5_flash_422b_kl_vs_native.txt](mistral5_flash_422b_kl_vs_native.txt) | Raw `roq-bench --eval-domains` log (`3,066` held-out tokens across 6 domains vs Official Native `258.26 GB`) |
| [mistral5_flash_422b_throughput_and_ctx.txt](mistral5_flash_422b_throughput_and_ctx.txt) | Raw throughput, continuous batching (`B=1..16`), and live `262K → 1,048,576` (1M) dynamic context logs |
| [mistral5_flash_422b_native_eval.json](mistral5_flash_422b_native_eval.json) | Per-task results for **Official Native MXFP4/BF16 (`4.90 bpw · 258.26 GB`)** |
| [mistral5_flash_422b_pro_eval.json](mistral5_flash_422b_pro_eval.json) | Per-task results for **`ROQ-Pro (2.62 bpw · 138.08 GB)`** |
| [mistral5_flash_422b_turbo_eval.json](mistral5_flash_422b_turbo_eval.json) | Per-task results for **`ROQ-Turbo (1.66 bpw · 87.65 GB)`** |
| [mistral5_flash_422b_ultra_eval.json](mistral5_flash_422b_ultra_eval.json) | Per-task results for **Pure-VRAM `ROQ-Ultra (1.09 bpw · 57.73 GB · 0 GB RAM)`** |

### Muse-Glimmer-1.5-30B (ROQ v4 · 52L Dense 3:1 SWA/NoPE)
| File | Description |
|---|---|
| [muse_glimmer_30b_results.md](muse_glimmer_30b_results.md) | Complete ROQ v4 report (vs Official BF16, Ora Computing GGUF & ROQ v3: 186-task capability, 5-domain KL + WikiText-2 PPL, `B=1..32`, `TP=1`, `262K → 1M` ctx) |
| [muse_glimmer_30b_v4_kl_vs_bf16.txt](muse_glimmer_30b_v4_kl_vs_bf16.txt) | Raw `roq-bench --eval-domains` log (`2,555` 5-domain + `2,044` WikiText-2 tokens vs Official BF16 for `v4-pro`, `v4-turbo`, `v4-ultra`) |
| [muse_glimmer_30b_v4_throughput_and_ctx.txt](muse_glimmer_30b_v4_throughput_and_ctx.txt) | Raw `TP=2`, `TP=1`, `B=1..32` continuous batching, and live `262K → 1,048,576` (1M) context logs for ROQ v4 |
| [muse_glimmer_30b_v4_pro_eval.json](muse_glimmer_30b_v4_pro_eval.json) | Per-task results for **`ROQ-v4-Pro (4.08 bpw · 14.20 GB)`** |
| [muse_glimmer_30b_v4_turbo_eval.json](muse_glimmer_30b_v4_turbo_eval.json) | Per-task results for **`ROQ-v4-Turbo (3.01 bpw · 10.49 GB)`** |
| [muse_glimmer_30b_v4_ultra_eval.json](muse_glimmer_30b_v4_ultra_eval.json) | Per-task results for **`ROQ-v4-Ultra (2.48 bpw · 8.65 GB)`** |
| [muse_glimmer_30b_bf16_eval.json](muse_glimmer_30b_bf16_eval.json) | Per-task results for **Official BF16 (`16.00 bpw · 59.58 GB`)** |
| [muse_glimmer_30b_kl_vs_bf16.txt](muse_glimmer_30b_kl_vs_bf16.txt) | Legacy ROQ v3 5-domain KL log vs Official BF16 |
| [muse_glimmer_30b_throughput_and_ctx.txt](muse_glimmer_30b_throughput_and_ctx.txt) | Legacy ROQ v3 throughput & BF16 baseline logs |

### Inkling-2-Mini (26B Looped MoE)
| File | Description |
|---|---|
| [inkling2_mini_results.md](inkling2_mini_results.md) | Complete Markdown report (5-way matched tables, finished-only accuracy, 6-domain KL, `B=1..32` batching, `TP=1` single-GPU, `1M` ctx) |
| [inkling2_multidomain_kl_vs_native.txt](inkling2_multidomain_kl_vs_native.txt) | Raw `roq-bench --eval-domains` log (`1,530` held-out tokens across 6 domains vs Official Native NVFP4/MXFP8/BF16) |
| [inkling2_throughput_and_ctx.txt](inkling2_throughput_and_ctx.txt) | Raw throughput, `B=1..32` continuous-batching, `256K → 1M` dynamic context, and `1× R9700 (TP=1)` logs |
| [inkling2_native_eval.json](inkling2_native_eval.json) | Per-task results for **Official Native NVFP4/MXFP8/BF16 (`5.79 bpw · 18.85 GB`)** |
| [inkling2_max_eval.json](inkling2_max_eval.json) | Per-task results for **`ROQ-Max (5.35 bpw · 17.43 GB)`** |
| [inkling2_pro_eval.json](inkling2_pro_eval.json) | Per-task results for **`ROQ-Pro (4.40 bpw · 14.33 GB)`** |
| [inkling2_turbo_eval.json](inkling2_turbo_eval.json) | Per-task results for **`ROQ-Turbo (3.36 bpw · 10.95 GB)`** |
| [inkling2_ultra_eval.json](inkling2_ultra_eval.json) | Per-task results for **`ROQ-Ultra (2.72 bpw · 8.85 GB)`** |

### Mistral-5 Nano 95B-A7B
| File | Description |
|---|---|
| [mistral5_nano_95b_results.md](mistral5_nano_95b_results.md) | Complete Markdown report (5-way matched tables, finished-only accuracy, 6-domain KL, `B=1..32` batching, `TP=1` single-GPU, `1M` ctx) |
| [mistral5_multidomain_kl_vs_native.txt](mistral5_multidomain_kl_vs_native.txt) | Raw `roq-bench --eval-domains` log (`6,132` held-out tokens across 6 domains vs Official Native MXFP4/BF16) |
| [mistral5_throughput_and_ctx.txt](mistral5_throughput_and_ctx.txt) | Raw throughput, `B=1..32` continuous-batching, `256K → 1M` dynamic context, and `1× R9700 (TP=1)` logs |
| [mistral5_native_eval.json](mistral5_native_eval.json) | Per-task results for **Official Native MXFP4/BF16 (`5.05 bpw · 59.98 GB`)** |
| [mistral5_max_eval.json](mistral5_max_eval.json) | Per-task results for **`ROQ-Max (4.45 bpw · 54.87 GB)`** |
| [mistral5_pro_eval.json](mistral5_pro_eval.json) | Per-task results for **`ROQ-Pro (3.95 bpw · 48.68 GB)`** |
| [mistral5_turbo_eval.json](mistral5_turbo_eval.json) | Per-task results for **`ROQ-Turbo (3.02 bpw · 37.24 GB)`** |
| [mistral5_ultra_eval.json](mistral5_ultra_eval.json) | Per-task results for **`ROQ-Ultra (2.53 bpw · 31.21 GB)`** |

### Qwen4-35B-A3B
| File | Description |
|---|---|
| [qwen4_35b_a3b_results.md](qwen4_35b_a3b_results.md) | Complete Markdown report (5-way matched tables, finished-only tables, 450-task `ROQ-Max` run, per-domain KL/Top-1/Top-5) |
| [multidomain_kl_vs_bf16.txt](multidomain_kl_vs_bf16.txt) | Raw `roq-bench --eval-domains` log (`6,132` held-out tokens across 6 domains vs Official BF16) |
| [qwen4_bf16_eval.json](qwen4_bf16_eval.json) | Per-task results for **Original BF16 (`16.00 bpw · 113.65 GB`)** |
| [qwen4_max_eval.json](qwen4_max_eval.json) | Per-task results for **`ROQ-Max (4.21 bpw · 29.94 GB)`** (full 450-task superset) |
| [qwen4_pro_eval.json](qwen4_pro_eval.json) | Per-task results for **`ROQ-Pro (3.64 bpw · 25.88 GB)`** |
| [qwen4_turbo_eval.json](qwen4_turbo_eval.json) | Per-task results for **`ROQ-Turbo (3.54 bpw · 25.17 GB)`** |
| [qwen4_ultra_eval.json](qwen4_ultra_eval.json) | Per-task results for **`ROQ-Ultra (2.52 bpw · 17.92 GB)`** |

## Reproducing Benchmarks

```bash
# 1. Exact full-vocabulary 6-domain held-out KL / Top-1 / Top-5 / ΔPPL vs Official Native
python3 tools/eval_suite.py --prepare-only
./build/roq-bench \
  --bf16-ref /mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer /mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview \
  --models /mnt/models/roq/nemochonk-nano-95b-max.roq,/mnt/models/roq/nemochonk-nano-95b-pro.roq,/mnt/models/roq/nemochonk-nano-95b-turbo.roq,/mnt/models/roq/nemochonk-nano-95b-ultra.roq \
  --eval-domains "Tools=benchmarks/datasets/domains/tools.txt,Code=benchmarks/datasets/domains/code.txt,Math=benchmarks/datasets/domains/math.txt,Science=benchmarks/datasets/domains/science.txt,MMLU-Pro=benchmarks/datasets/domains/mmlu_pro.txt,WikiText-2=wikitext2_test.txt" \
  --eval-tokens 1024 --window 512 --tp 2

# 2. Live capability evaluation (HumanEval, GSM8K, MMLU-Pro, GPQA-Diamond, AIME 2025, Tool-Calling)
HOST=127.0.0.1 PORT=8099 TIER=max MTP=0 ./scripts/run-roq-mistral5-95b.sh &
python3 tools/eval_suite.py --url http://127.0.0.1:8099 --model roq-mistral5-nano-95b-max --workers 8

# 3. Regenerate all SVG charts from JSON/TXT outputs
python3 tools/generate_charts.py
```
