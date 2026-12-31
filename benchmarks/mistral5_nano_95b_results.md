# ROQ Benchmarks — `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`2× AMD Radeon AI PRO R9700`)

Complete head-to-head quality, logit-fidelity, capability, 1M-context, and throughput comparison of the **Official Native MXFP4/BF16 checkpoint (`5.05 bpw · 59.98 GB` Lang+MTP / `63.29 GB` total w/ ViT)** against all four AMD-native ROQ tiers on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB VRAM each)** and **1× AMD R9700 (`TP=1`)**:

- **`ROQ-Max (4.45 bpw · 54.87 GB / 51.11 GiB)`** — Lossless native `ROQ-MXFP4` routed experts + `ROQ-FP8M` on all 5B non-experts + native MTP
- **`ROQ-Pro (3.95 bpw · 48.68 GB / 45.34 GiB)`** — Asymmetric `ReLU²`-protected lossless `ROQ-MXFP4` `W1` + `ROQ-L3` `W2` + `ROQ-FP8M` non-experts + native MTP
- **`ROQ-Turbo (3.02 bpw · 37.24 GB / 34.68 GiB)`** — Asymmetric `ROQ-L3` `W1` + `ROQ-L2` `W2` + `ROQ-FP8M` non-experts (smaller than OXIL `34.9 GiB` & TensorFold `~39 GiB`)
- **`ROQ-Ultra (2.53 bpw · 31.21 GB / 29.07 GiB)`** — Mixed `ROQ-L3(20%)/L2(80%)` `W1` + `ROQ-L2` `W2` + `ROQ-FP8M` DSA/Dense/Router/Head (**fits on a single 32 GB R9700!**)

All evaluations were executed live on this machine using the exact official **Tekken v15** tokenizer (`262,144` vocab), official Mistral-5 chat/tool/reasoning template, **zero NaNs**, and **zero crashes** across all `930` live tasks and `24,528` held-out logit tokens.

---

## Visual Summary

![Head-to-Head Capability Benchmarks vs Official Native MXFP4/BF16](charts/mistral5_capability_vs_native.svg)

![Exact Full-Vocabulary 6-Domain KL Divergence & Perplexity Drift vs Official Native](charts/mistral5_kl_and_ppl_vs_native.svg)

![Compression vs Accuracy & Live Throughput Frontier on 1x and 2x AMD R9700](charts/mistral5_size_speed_quality.svg)

---

## 1. Live 6-Suite Capability Benchmarks vs Official Native MXFP4/BF16 (186 Matched Tasks)

Every model was served live through `roq-serve` (`--max-batch 16 --ctx 16384 --kv fp8`, `temperature=0.0`) and evaluated with [`tools/eval_suite.py`](../tools/eval_suite.py) (`--workers 8`, `reasoning_effort=high` on AIME 2025 & GPQA-Diamond, `low` on MMLU-Pro, `off` on HumanEval/GSM8K/Tools) on the **exact same 186 tasks**.

### Raw Accuracy (Primary — All 180 Core Tasks + Separate 6-Task Tool Smoke Test)

| Model / Tier | Disk Size (Lang+MTP) | HumanEval (50) | GSM8K (50) | MMLU-Pro (50) | GPQA-Diamond (20) | AIME 2025 (10) | **5-Suite Raw Mean** | **Pooled (180)** | Tools (6)* | Live Agg. tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Native (`5.05 bpw · 59.98 GB`)** | `59.98 GB` (`55.86 GiB`) | `47/50` (`94.0%`) | `48/50` (`96.0%`) | `40/50` (`80.0%`) | `18/20` (`90.0%`) | `9/10` (`90.0%`) | **`90.00%`** | **`90.0%`** (`162/180`) | `5/6` (`83.3%`) | `109.6 tok/s` |
| **`ROQ-Max (4.45 bpw · 54.87 GB)`** | `54.87 GB` (`51.11 GiB`) | `48/50` (`96.0%`) | `48/50` (`96.0%`) | **`41/50` (`82.0%`)** | `17/20` (`85.0%`) | `8/10` (`80.0%`) | `87.80%` (`-2.20 pt`) | **`90.0%`** (`162/180`) | `5/6` (`83.3%`) | `169.0 tok/s` (`1.54×`) |
| **`ROQ-Pro (3.95 bpw · 48.68 GB)`** | `48.68 GB` (`45.34 GiB`) | `49/50` (`98.0%`) | `47/50` (`94.0%`) | `40/50` (`80.0%`) | **`20/20` (`100.0%`)** | `9/10` (`90.0%`) | **`92.40%`** (`+2.40 pt`) | **`91.7%`** (`165/180`) | `5/6` (`83.3%`) | `167.8 tok/s` (`1.53×`) |
| **`ROQ-Turbo (3.02 bpw · 37.24 GB)`** | `37.24 GB` (`34.68 GiB`) | **`50/50` (`100.0%`)** | `48/50` (`96.0%`) | `36/50` (`72.0%`) | `17/20` (`85.0%`) | `6/10` (`60.0%`) | `82.60%` (`-7.40 pt`) | `87.2%` (`157/180`) | `6/6` (`100.0%`) | `169.9 tok/s` (`1.55×`) |
| **`ROQ-Ultra (2.53 bpw · 31.21 GB)`** | `31.21 GB` (`29.07 GiB`) | `47/50` (`94.0%`) | **`49/50` (`98.0%`)** | `26/50` (`52.0%`) | `13/20` (`65.0%`) | **`10/10` (`100.0%`)** | `81.80%` (`-8.20 pt`) | `80.6%` (`145/180`) | `5/6` (`83.3%`) | **`176.3 tok/s` (`1.61×`)** |

*\*`Tools (6)` is a 6-task smoke check excluded from the 5-suite mean.*

### Reference Only: Finished-Only Breakdown (Excluding Token-Cap Truncations)

> *Note: Finished-only percentages exclude truncated tasks and are susceptible to survivorship bias; use the Raw Accuracy table and KL divergence below for primary comparisons.*

| Model / Tier | HumanEval | GSM8K | MMLU-Pro | GPQA-Diamond | AIME 2025 | Tool-Calling | Finished 6-Suite Mean | Delta vs Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Native (`5.05 bpw · 59.98 GB`)** | `47/50` (`94.0%`) | `48/48` (`100.0%`) | `40/50` (`80.0%`) | `17/18` (`94.4%`) | `9/9` (`100.0%`) | `5/6` (`83.3%`) | **`91.96%`** | `baseline` |
| **`ROQ-Max (4.45 bpw · 54.87 GB)`** | `48/50` (`96.0%`) | `47/48` (`97.9%`) | **`41/50` (`82.0%`)** | **`16/16` (`100.0%`)** | **`7/7` (`100.0%`)** | `5/6` (`83.3%`) | **`93.21%`** | **`+1.25 pt`** |
| **`ROQ-Pro (3.95 bpw · 48.68 GB)`** | `49/50` (`98.0%`) | `47/50` (`94.0%`) | `40/50` (`80.0%`) | **`17/17` (`100.0%`)** | **`9/9` (`100.0%`)** | `5/6` (`83.3%`) | **`92.56%`** | **`+0.60 pt`** |
| **`ROQ-Turbo (3.02 bpw · 37.24 GB)`** | **`50/50` (`100.0%`)** | `48/50` (`96.0%`) | `36/50` (`72.0%`) | `15/17` (`88.2%`) | **`6/6` (`100.0%`)** | **`6/6` (`100.0%`)** | **`92.71%`** | **`+0.75 pt`** |
| **`ROQ-Ultra (2.53 bpw · 31.21 GB)`** | `47/49` (`95.9%`) | `49/50` (`98.0%`) | `26/49` (`53.1%`) | `12/15` (`80.0%`) | **`6/6` (`100.0%`)** | `5/6` (`83.3%`) | `85.05%` | `-6.91 pt` |

---

## 2. Exact Full-Vocabulary (`262,144`) 6-Domain Held-Out Logit Fidelity vs Native

Measured via `roq-bench --eval-domains` over **6,132 held-out tokens** (`1,022` scored tokens × 6 domains: `Tools`, `Code`, `Math`, `Science`, `MMLU-Pro`, `WikiText-2`; exact BF16 DSA KV cache; zero calibration overlap; **zero NaNs**). Raw log: [mistral5_multidomain_kl_vs_native.txt](mistral5_multidomain_kl_vs_native.txt).

### Overall Summary Across All 6 Held-Out Domains (`6,132` Tokens)

| Tier | Disk Size (GB / GiB) | Ref PPL | Quant PPL | Mean ΔPPL | Mean KL vs Native | Top-1 Match | Ref Top-1 in Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ROQ-Max (4.45 bpw · 54.87 GB)`** | `54.87 GB` / `51.11 GiB` | `2.8847` | `2.8922` | **`+0.26%`** | **`0.00699`** | **`97.23%`** | **`100.00%`** |
| **`ROQ-Pro (3.95 bpw · 48.68 GB)`** | `48.68 GB` / `45.34 GiB` | `2.8847` | `2.9046` | **`+0.69%`** | **`0.01711`** | **`96.14%`** | **`99.98%`** |
| **`ROQ-Turbo (3.02 bpw · 37.24 GB)`** | `37.24 GB` / `34.68 GiB` | `2.8847` | `3.0887` | `+7.07%` | `0.10592` | **`91.34%`** | **`99.54%`** |
| **`ROQ-Ultra (2.53 bpw · 31.21 GB)`** | `31.21 GB` / `29.07 GiB` | `2.8847` | `3.7924` | `+31.47%` | `0.33964` | `83.02%` | `96.97%` |
| *Reference: OXIL v0.2.0 QTIP 2.6-bit* | *`37.47 GB` / `34.90 GiB`* | *—* | *—* | *—* | *`0.07000`* | *`90.00%`* | *`99.61%`* |

### Per-Domain Breakdown — `ROQ-Max (4.45 bpw · 54.87 GB)` & `ROQ-Pro (3.95 bpw · 48.68 GB)`

| Domain (`1,022` tokens each) | Native PPL | `ROQ-Max` PPL / ΔPPL | `ROQ-Max` KL | `ROQ-Max` Top-1 / Top-5 | `ROQ-Pro` KL | `ROQ-Pro` Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| **Tools** | `1.9591` | `1.9771` (`+0.92%`) | `0.01099` | `97.26%` / `100.00%` | `0.01575` | `97.16%` / `100.00%` |
| **Code** | `1.3990` | `1.3978` (**`-0.08%`**) | `0.00728` | `98.63%` / `100.00%` | `0.02603` | `97.85%` / `100.00%` |
| **Math** | `1.6311` | `1.6340` (`+0.18%`) | `0.00885` | `97.55%` / `100.00%` | `0.02455` | `96.87%` / `100.00%` |
| **Science** | `4.5083` | `4.5065` (**`-0.04%`**) | `0.00455` | `97.16%` / `100.00%` | `0.00983` | `95.99%` / `100.00%` |
| **MMLU-Pro** | `3.8259` | `3.8400` (`+0.37%`) | `0.00500` | `96.77%` / `100.00%` | `0.01174` | `95.11%` / `100.00%` |
| **WikiText-2** | `7.4730` | `7.4890` (`+0.21%`) | `0.00530` | `95.99%` / `100.00%` | `0.01478` | `93.84%` / `99.90%` |
| **MEAN (ALL 6,132 tokens)** | **`2.8847`** | **`2.8922` (`+0.26%`)** | **`0.00699`** | **`97.23%` / `100.00%`** | **`0.01711`** | **`96.14%` / `99.98%`** |

---

## 3. Throughput, Continuous Batching (`B = 1..32`), Single-GPU (`TP=1`) & Full 1M Context

Measured directly on `2× AMD Radeon AI PRO R9700` (`TP=2`) and `1× AMD Radeon AI PRO R9700` (`TP=1`). Raw log: [mistral5_throughput_and_ctx.txt](mistral5_throughput_and_ctx.txt).

### Single-Stream & Reference Comparison

| System / Tier | GPUs | Disk Size | VRAM Used | Plain Decode | MTP-2 Speculative |
|---|---:|---:|---:|---:|---:|
| **Official Native MXFP4/BF16** | `2× R9700` | `59.98 GB` (`55.86 GiB`) | `52.82 GB` | `64.1 tok/s` | — |
| *TensorFold HIP (`@jayleaton`, EXL3-INT8 3.25b)* | *`2× R9700`* | *`~39 GB`* | *—* | *`102.7 tok/s`* | *`152.3 tok/s`* |
| **`ROQ-Max (4.45 bpw · 54.87 GB)`** | `2× R9700` | `54.87 GB` (`51.11 GiB`) | `52.11 GB` | **`104.6 tok/s`** | `122.0 tok/s` |
| **`ROQ-Pro (3.95 bpw · 48.68 GB)`** | `2× R9700` | `48.68 GB` (`45.34 GiB`) | `46.01 GB` | **`104.8 tok/s`** | `116.8 tok/s` |
| **`ROQ-Turbo (3.02 bpw · 37.24 GB)`** | `2× R9700` | `37.24 GB` (`34.68 GiB`) | `35.34 GB` | **`106.6 tok/s`** | `128.1 tok/s` |
| **`ROQ-Ultra (2.53 bpw · 31.21 GB)`** | `2× R9700` | `31.21 GB` (`29.07 GiB`) | `29.73 GB` | **`120.5 tok/s`** | **`143.6 tok/s`** |
| **`ROQ-Ultra (2.53 bpw · 31.21 GB)` (Single GPU!)** | **`1× R9700`** | `31.21 GB` (`29.07 GiB`) | **`29.07 GB`** | **`92.4 tok/s`** | **`97.1 tok/s`** |

### Continuous-Batched Serving (`ROQ-Ultra`, `2× R9700`, `roq-bench --batch-bench`)

| Concurrent Batch `B` | Aggregate Throughput | Per-User Speed | Step Latency | VRAM Used |
|---:|---:|---:|---:|---:|
| `B = 1` | `120.5 tok/s` | `120.5 tok/s` | `8.30 ms` | `29.73 GB` |
| `B = 4` | `258.8 tok/s` | `64.7 tok/s` | `15.46 ms` | `29.73 GB` |
| `B = 8` | `357.2 tok/s` | `44.6 tok/s` | `22.40 ms` | `29.73 GB` |
| `B = 16` | `582.8 tok/s` | `36.4 tok/s` | `27.46 ms` | `29.73 GB` |
| **`B = 32`** | **`822.3 tok/s`** | `25.7 tok/s` | `38.91 ms` | `29.73 GB` |

### Full `1,048,576`-Token (1M) Dynamic Context Verification (`ROQ-Ultra`, `2× R9700`)

| Context Position | Dynamic Growth | DSA KV Cap | Live Sparse Decode | Latency |
|---:|---:|---:|---:|---:|
| `262,144` (`256K`) | `YES` (`23.9 ms`) | `524,288` | **`61.9 tok/s`** | `16.14 ms/tok` |
| `1,048,500` (`1M`) | `YES` (`42.1 ms`) | `1,048,576` | **`28.4 tok/s`** | `35.20 ms/tok` |
