# `mistralai/NemoChonk-Flash-422B-A24B-Preview` — ROQ Benchmark Report (`2× AMD Radeon AI PRO R9700`)

Complete head-to-head evaluation of **Official Native MXFP4/BF16 (`4.90 bpw · 258.26 GB / 240.52 GiB`)** against all three ROQ quantization tiers on **`2× AMD Radeon AI PRO R9700` (64 GB VRAM total, RDNA 4 `gfx1201`)** using **`ROQ-QT v2`** (20-iteration Viterbi-EM 1,024-state 2D/4D Gaussian Trellis + WAVA Wrap-Around Tail-Biting), **Exact Zero-Cost `ReLU²` Cauchy-Schwarz Neuron-Equivalence Scaling + `W2` Block-RMS Interleaving**, **Step-128 Full-$H_z$ Cholesky GPTQ**, **`4.0 KB`-LDS `16 WG/CU` pure `ROQ-QT10 v2` RDNA 4 kernel**, and **Lossless Bitwise Dead-Neuron Compaction**.

> **Headline Breakthrough**: **`ROQ-Ultra (1.09 bpw · 57.73 GB / 53.77 GiB)`** compresses the 422B frontier model **`4.47×`** to fit **100% in pure VRAM across `2× 32 GB AMD R9700` GPUs (`27.72 GiB`/GPU, `36/36` MoE layers in VRAM, `0.00 GB` System RAM)** while retaining **`94.2%` of Official Native matched 3-suite raw accuracy** (`86.67%` vs `92.00%` on 75 identical tasks; **`85.40%` 5-suite raw / `86.7%` pooled** across 180 tasks including **`96.0%` HumanEval**, **`92.0%` GSM8K**, **`85.0%` GPQA-Diamond**, **`80.0%` raw AIME 2025**, and **`6/6` Tool-Calling**) and running at **`225.7 tok/s` prefill**, **`53.8 tok/s` raw / `58.3 tok/s` MTP decode**, **`151.2 tok/s` at `B=16`**, and live **`1,048,500`-token (1M)** dynamic context (`6.2 tok/s`)!
>
> For maximum fidelity when allowing Zero-Copy Pinned System RAM (GTT) spillover on `400B+` models, **`ROQ-Turbo (1.66 bpw · 87.65 GB / 81.63 GiB)`** places `23/36` MoE layers in VRAM + `13/36` in Zero-Copy Pinned GTT (`0/36` host-staged, Static HIP Graph ON, `13.6 GiB` smaller than EXL3 `95.2 GiB`) and scores **`91.20%` 5-suite raw / `93.9%` pooled (`100.0%` HumanEval, `98.0%` GSM8K, `88.0%` MMLU-Pro, `90.0%` GPQA-Diamond, `80.0%` AIME 2025, `6/6` Tool-Calling)**.

---

## Visual Summary

![Flash-422B Head-to-Head Capability Benchmarks vs Official Native](charts/mistral5_flash_422b_capability_vs_native.svg)

![Flash-422B Exact Full-Vocabulary 6-Domain KL Divergence & Top-5 Agreement vs Official Native](charts/mistral5_flash_422b_kl_and_ppl_vs_native.svg)

![Flash-422B Size, Quality Retention & Throughput Frontier on 2× AMD R9700](charts/mistral5_flash_422b_size_speed_quality.svg)

---

## 1. Architecture, Dead-Neuron Audit & AMD RDNA 4 (`gfx1201`) Codecs (`ROQ-QT v2` vs `ROQ-T158` Ternary)

- **Model**: `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`422B` total / `24B` active, 52 blocks: 40 GDP Householder-3 + 12 NoPE DSA + 36 Latent Shortcut MoE + 4 Dense, `H=6144`, `L=1536`, `E=512`, `I=7168`, `top_k=10`, `vocab=262,144` Tekken v15, `1,048,576` context, native MTP layer).
- **Exact Bitwise Dead-Neuron Audit (All 37 MoE Layers)**:
  - Scanning all `135,790,592` `ReLU²` expert neurons across 36 main MoE layers + MTP reveals **`16.26%` exact bitwise dead neurons** (up to `75.6%` dead in early layer `layers.16`, `74.0%` in `layers.12`, `64.0%` in `layers.5`, tapering to `0.1–0.4%` in deep layers `47..86`).
  - Lossless dead-neuron compaction removes **`22.0M` exact-zero neurons (`16.22%` capacity)** with **zero mathematical error**, shrinking `ROQ-Turbo` to `81.63 GiB` (`13.57 GiB` smaller than EXL3 `95.2 GiB`) while keeping **100% of all live neurons**.
- **AMD RDNA 4 (`gfx1201`) Exclusive Codec Comparison — `ROQ-QT v2` (Viterbi-EM + WAVA) vs `ROQ-T158` (Base-3 Ternary `{-1, 0, +1}`)**:

| Codec | Precision | Packing / Hardware ISA (`gfx1201`) | Gaussian SQNR | Shannon Limit | Notes |
|---|---:|---|---:|---:|---|
| **`ROQ-QT10 v2`** | `1.00 bpw` | `16B/128w` · `4.0 KB`-LDS `16 WG/CU` · `v_dot2_f32_f16` + `__builtin_nontemporal_load` | **`5.69 dB`** (`+0.65 dB` vs v1) | `6.02 dB` | Within `0.33 dB` of Shannon; powers `Flash-422B Ultra` `W2` |
| **`ROQ-QT125 v2`** | `1.25 bpw` | `20B/128w` · 20-iter VEM 1024-state + WAVA tail-biting | **`7.07 dB`** (`+0.73 dB` vs v1) | `7.53 dB` | Powers `Flash-422B Ultra` cold `W1` |
| **`ROQ-QT15 v2`** | `1.50 bpw` | `24B/128w` · 20-iter VEM 1024-state + WAVA tail-biting | **`8.55 dB`** (`+0.81 dB` vs v1) | `9.03 dB` | **`+1.34 dB` higher SQNR than scalar ternary at `14.3%` fewer bits!** Powers `Flash-422B Ultra` hot `W1` |
| **`ROQ-T158` (Ternary)** | `1.75 bpw` | `28B/128w` · Base-3 5-trits/byte `{-1,0,+1}` · `1.2 KB` LDS + `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`) | **`7.21 dB`** | `10.54 dB` | Implemented, unit-tested (MoE + GEMV + FP8 WMMA), zero-FP-multiply inner loop; best suited for ternary-trained (BitNet) models, whereas `ROQ-QT15 v2` strictly dominates for PTQ of non-ternary LLMs |
| **`ROQ-QT20 v2`** | `2.00 bpw` | `32B/128w` · 20-iter VEM 1024-state + WAVA tail-biting + FP8 WMMA | **`11.40 dB`** (`+1.21 dB` vs v1) | `12.04 dB` | `-24.3%` MSE vs v1 at zero extra bytes |

- **Exact Zero-Cost `ReLU²` Cauchy-Schwarz Neuron-Equivalence Scaling + `W2` Block-RMS Interleaving**:
  - Uses the exact identity $\text{ReLU}^2((w_{1,k}/\sqrt{\alpha_k})^\top z) \cdot (\alpha_k w_{2,k}) \equiv \text{ReLU}^2(w_{1,k}^\top z) \cdot w_{2,k}$ with Cauchy-Schwarz optimal $\alpha_k = (h_k / v_k)^{1/4}$ (absorbed into `W1`'s existing FP32 row scales at zero runtime FLOPs and zero bytes) plus snake-order neuron interleaving to eliminate `W2`'s `3.7×` cross-block RMS spread.

---

## 2. Quantization Tiers & Hardware Placement (`2× AMD Radeon AI PRO R9700`)

| Tier | Effective Precision | Disk Size | Compression vs Native | MoE Placement (`2× R9700`) | VRAM / GPU | System RAM (GTT) | Static HIP Graph |
|---|---:|---:|---:|---|---:|---:|---|
| **Official Native MXFP4/BF16** | `4.90 bpw` | `258.26 GB` (`240.52 GiB`) | `1.00×` | `4/36` VRAM · `8/36` GTT · `24/36` Staged | `25.81 GiB` | `47.37 GiB` + mmap | OFF |
| **`ROQ-Pro (2.62 bpw · 138.08 GB)`** | `2.62 bpw` | `138.08 GB` (`128.60 GiB`) | `1.87×` | `15/36` VRAM · `14/36` GTT · `7/36` Staged | `26.48 GiB` | `51.29 GiB` + mmap | OFF |
| **`ROQ-Turbo (1.66 bpw · 87.65 GB)`** | `1.66 bpw` | `87.65 GB` (`81.63 GiB`) | `2.95×` (`13.6 GiB` < EXL3) | `23/36` VRAM · `13/36` GTT · **`0/36` Staged** | `25.91 GiB` | `30.80 GiB` GTT | **ON** |
| **`ROQ-Ultra (1.09 bpw · 57.73 GB)`** | **`1.09 bpw`** | **`57.73 GB` (`53.77 GiB`)** | **`4.47×`** | **`36/36` PURE VRAM · `0/36` GTT · `0/36` Staged** | **`27.72 GiB`** | **`0.00 GB` (ZERO)** | **ON** |

---

## 3. Head-to-Head Capability Benchmarks vs Official Native

### A. Exact 4-Way Matched Comparison vs Official Native (`75` Core Tasks + `6`-Task Tool Smoke Test)

| Model / Tier | HumanEval (`25`) | GSM8K (`25`) | MMLU-Pro (`25`) | **3-Suite Raw Mean** | **Retained vs Native** | Tools (`6`)* |
|---|---:|---:|---:|---:|---:|---:|
| **Official Native (`4.90 bpw · 258.26 GB`)** | `25/25` (`100.0%`) | `24/25` (`96.0%`) | `20/25` (`80.0%`) | **`92.00%`** (`69/75`) | `100.0%` | `5/6` (`83.3%`) |
| **`ROQ-Pro (2.62 bpw · 138.08 GB)`** | `25/25` (`100.0%`) | `23/25` (`92.0%`) | `20/25` (`80.0%`) | **`90.67%`** (`68/75`) | **`98.6%`** | `5/6` (`83.3%`) |
| **`ROQ-Turbo (1.66 bpw · 87.65 GB)`** | `25/25` (`100.0%`) | `24/25` (`96.0%`) | `22/25` (`88.0%`) | **`94.67%`** (`71/75`) | `102.9%` *(+2 tasks)* | `6/6` (`100.0%`) |
| **`ROQ-Ultra (1.09 bpw · 57.73 GB · 0 GB RAM)`** | `25/25` (`100.0%`) | `22/25` (`88.0%`) | `18/25` (`72.0%`) | **`86.67%`** (`65/75`) | **`94.2%`** | `6/6` (`100.0%`) |

### B. Full 5-Suite Raw Capability Evaluation (`180` Core Tasks + `6`-Task Tool Smoke Test)

| Benchmark | `ROQ-Turbo (1.66 bpw · 87.65 GB)` Raw | Pure-VRAM `ROQ-Ultra (1.09 bpw · 57.73 GB)` Raw | Retained (`Ultra / Turbo`) |
|---|---:|---:|---:|
| **HumanEval** (`50` real Python unit tests) | **`100.0%`** (`50/50`) | **`96.0%`** (`48/50`) | `96.0%` |
| **GSM8K** (`50` math word problems) | **`98.0%`** (`49/50`) | **`92.0%`** (`46/50`) | `93.9%` |
| **MMLU-Pro** (`50` 10-choice expert reasoning) | **`88.0%`** (`44/50`) | **`74.0%`** (`37/50`) | `84.1%` |
| **GPQA-Diamond** (`20` PhD-level science) | **`90.0%`** (`18/20`) | **`85.0%`** (`17/20`) | `94.4%` |
| **AIME 2025** (`10` Olympiad math problems) | **`80.0%`** (`8/10`) | **`80.0%`** (`8/10`) | `100.0%` |
| **5-Suite Raw Mean** | **`91.20%`** | **`85.40%`** | **`93.6%`** |
| **Pooled Raw (`180` core tasks)** | **`93.9%`** (`169/180`) | **`86.7%`** (`156/180`) | **`92.3%`** |
| **Tool-Calling (`6`)* *(smoke test)* | **`100.0%`** (`6/6`) | **`100.0%`** (`6/6`) | `100.0%` |

*\*`Tools (6)` is a 6-task schema smoke check excluded from headline means. Full `ROQ-Pro` 156-task eval (`HumanEval 50`, `GSM8K 50`, `MMLU-Pro 50`, `Tools 6`): **`100.0%`** HumanEval (`50/50`), **`96.0%`** GSM8K (`48/50`), **`84.0%`** MMLU-Pro (`42/50`) (`93.33%` 3-suite raw mean), plus `5/6` Tool-Calling.*

---

## 4. Exact Full-Vocabulary (`262,144`) 6-Domain Held-Out Quality vs Official Native

Evaluated over `3,066` held-out tokens (`6` domains × `511` tokens, Tekken v15, zero NaNs):

| Tier | Mean Ref PPL | Mean Quant PPL | Mean KL vs Native | Mean Top-1% | Mean Top-5% | Tools Top-1 / Top-5 | Math Top-1 / Top-5 | Code Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ROQ-Pro (2.62 bpw · 138.08 GB)`** | `1.6746` | `1.8741` | **`0.15275`** | **`90.90%`** | **`98.92%`** | `94.52% / 99.80%` | `97.85% / 100.00%` | `97.65% / 100.00%` |
| **`ROQ-Turbo (1.66 bpw · 87.65 GB)`** | `1.6746` | `2.1187` | **`0.30927`** | **`87.48%`** | **`97.52%`** | `92.56% / 99.61%` | `95.89% / 100.00%` | `94.52% / 99.41%` |
| **`ROQ-Ultra (1.09 bpw · 57.73 GB)`** | `1.6746` | **`2.9258`** | **`0.67384`** | **`77.17%`** | **`93.80%`** | `86.30% / 97.46%` | `86.50% / 97.65%` | `82.97% / 94.91%` |

---

## 5. Live Throughput, Continuous Batching & `256K → 1,048,576` (1M) Dynamic Context

Measured live on **`2× AMD Radeon AI PRO R9700`** (`TP=2`, `FP8` DSA KV with dynamic `16K → 1,048,576` growth):

| Tier | Prefill (`tok/s`) | Single Decode (`B=1`) | Batched Decode | Live `262,144` (256K) Ctx | Live `1,048,500` (1M) Ctx |
|---|---:|---:|---:|---:|---:|
| **Official Native (`258.26 GB`)** | `~10` | `~2.5 tok/s` | `~7.0 tok/s` (`B=2`) | — | — |
| **`ROQ-Pro (138.08 GB)`** | `16.0 tok/s` | `9.2 tok/s` | `10.5 tok/s` (`B=4`) | **`7.6 tok/s`** | **`4.7 tok/s`** |
| **`ROQ-Turbo (87.65 GB)`** | `46.0 tok/s` | **`26.0 tok/s`** | **`43.0 tok/s`** (`B=16`) | **`14.3 tok/s`** | **`8.7 tok/s`** |
| **`ROQ-Ultra (57.73 GB · 0 GB RAM)`** | **`225.7 tok/s`** | **`53.8` raw / `58.3` MTP** | **`151.2 tok/s`** (`B=16`) | **`16.9 tok/s`** | **`6.2 tok/s`** |

---

## Raw Logs & Per-Task JSONs

- [mistral5_flash_422b_kl_vs_native.txt](mistral5_flash_422b_kl_vs_native.txt)
- [mistral5_flash_422b_throughput_and_ctx.txt](mistral5_flash_422b_throughput_and_ctx.txt)
- [mistral5_flash_422b_native_eval.json](mistral5_flash_422b_native_eval.json)
- [mistral5_flash_422b_pro_eval.json](mistral5_flash_422b_pro_eval.json)
- [mistral5_flash_422b_turbo_eval.json](mistral5_flash_422b_turbo_eval.json)
- [mistral5_flash_422b_ultra_eval.json](mistral5_flash_422b_ultra_eval.json)
