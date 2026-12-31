# ROQ Quality & Capability Benchmark Report — `Qwen/Qwen4-35B-A3B`

**Hardware**: `2× AMD Radeon AI PRO R9700` (32 GB GDDR6 each, RDNA 4 `gfx1201`, ROCm 7.x, Direct VRAM P2P)  
**Reference**: **Original BF16 (`16.00 bpw · 113.65 GB`)** — full `248,320` vocabulary, official Qwen4 chat encoding & pre-tokenizer  
**Evaluation Harness**: [tools/eval_suite.py](../tools/eval_suite.py) + `roq-bench --eval-domains` + `roq-serve --bf16-ref`

### Quantization Tiers Evaluated (`56.82B` Total Params = `36.34B` Core + `20.48B` PLE)

| Tier Name | Effective Precision | Disk Size | Compression vs BF16 | Core Weights (`36.34B`) | PLE Table (`20.48B`, Host-Pinned) |
|---|---:|---:|---:|---|---|
| **Original BF16 (`16.00 bpw · 113.65 GB`)** | `16.00 bpw` | `113.65 GB` (`105.84 GiB`) | `1.00×` | `16.00 bpw` BF16 | `16.00 bpw` (`40.96 GB`) |
| **`ROQ-Max (4.21 bpw · 29.94 GB)`** *(default)* | `4.21 bpw` | `29.94 GB` (`27.88 GiB`) | `3.80×` | `4.76 bpw` (`FP8M` attn/router/HC/`lm_head` + `NF4` experts) | `3.25 bpw` `ROQ-NG3` (`8.32 GB`) |
| **`ROQ-Pro (3.64 bpw · 25.88 GB)`** | `3.64 bpw` | `25.88 GB` (`24.10 GiB`) | `4.39×` | `3.86 bpw` (Hessian mixed `L3`/`NF4` experts) | `3.25 bpw` `ROQ-NG3` (`8.32 GB`) |
| **`ROQ-Turbo (3.54 bpw · 25.17 GB)`** | `3.54 bpw` | `25.17 GB` (`23.44 GiB`) | `4.52×` | `4.34 bpw` (homogeneous `NF4` experts + `NF4`/`FP8M`) | `2.12 bpw` `ROQ-NG2` (`5.44 GB`) |
| **`ROQ-Ultra (2.52 bpw · 17.92 GB)`** | `2.52 bpw` | `17.92 GB` (`16.69 GiB`) | `6.34×` | `2.75 bpw` (Hessian mixed `L2`/`L3` experts) | `2.12 bpw` `ROQ-NG2` (`5.44 GB`) |

---

## 1. Head-to-Head Capability Comparison: All 4 ROQ Tiers vs Original BF16

![Head-to-Head Capability Benchmarks vs Original BF16](charts/qwen4_capability_vs_bf16.svg)

**100% Apples-to-Apples**: Identical task IDs, identical prompts, identical Qwen4 tokenizer & chat template, identical `roq-serve` OpenAI server (`temp=0.0`, `KV=fp8`), identical grading (`0` crashes across all 5 runs):

### Raw Accuracy (Primary — All 180 Core Tasks + Separate 6-Task Tool Smoke Test)

| Model Tier | HumanEval (50) | GSM8K (50) | MMLU-Pro (50) | GPQA-D (20) | AIME 2025 (10) | **5-Suite Raw Mean** | **Pooled (180)** | Tools (6)* | **Agg tok/s** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original BF16 (`16.00 bpw · 113.65 GB`)** | `50/50` (`100.0%`) | `50/50` (`100.0%`) | `39/50` (`78.0%`) | `16/20` (`80.0%`) | `7/10` (`70.0%`) | **`85.60%`** | **`90.0%`** (`162/180`) | `6/6` (`100.0%`) | `45.5` (`1.0×`) |
| **`ROQ-Max (4.21 bpw · 29.94 GB)`** | `49/50` (`98.0%`) | `49/50` (`98.0%`) | `38/50` (`76.0%`) | **`17/20` (`85.0%`)** | **`8/10` (`80.0%`)** | **`87.40%`** | **`89.4%`** (`161/180`) | **`6/6` (`100.0%`)** | **`227.3` (`5.0×`)** |
| **`ROQ-Turbo (3.54 bpw · 25.17 GB)`** | `49/50` (`98.0%`) | `49/50` (`98.0%`) | `36/50` (`72.0%`) | `16/20` (`80.0%`) | `7/10` (`70.0%`) | `83.60%` | `87.2%` (`157/180`) | `5/6` (`83.3%`) | `222.7` (`4.9×`) |
| **`ROQ-Pro (3.64 bpw · 25.88 GB)`** | `49/50` (`98.0%`) | `49/50` (`98.0%`) | `36/50` (`72.0%`) | `15/20` (`75.0%`) | `6/10` (`60.0%`) | `80.60%` | `86.1%` (`155/180`) | `5/6` (`83.3%`) | `217.6` (`4.8×`) |
| **`ROQ-Ultra (2.52 bpw · 17.92 GB)`** | `47/50` (`94.0%`) | `49/50` (`98.0%`) | `30/50` (`60.0%`) | `14/20` (`70.0%`) | `6/10` (`60.0%`) | `76.40%` | `81.1%` (`146/180`) | `5/6` (`83.3%`) | `225.4` (`5.0×`) |

*\*`Tools (6)` is a 6-task smoke check excluded from the 5-suite mean.*

### Reference Only: Finished-Only Breakdown (Excluding Chains That Hit the Token Cap)

| Model Tier | HumanEval (50) | GSM8K (50) | MMLU-Pro (50) | GPQA-Diamond (20) | AIME 2025 (10) | Tools (6) |
|---|---:|---:|---:|---:|---:|---:|
| **Original BF16 (`16.00 bpw · 113.65 GB`)** | `50/50` (`100.0%`) | `50/50` (`100.0%`) | `39/48` (`81.2%`) | `16/17` (`94.1%`) | `7/7` (`100.0%`) | `6/6` (`100.0%`) |
| **`ROQ-Max (4.21 bpw · 29.94 GB)`** | `49/50` (`98.0%`) | `49/50` (`98.0%`) | `37/48` (`77.1%`) | **`16/17` (`94.1%`)** | **`8/8` (`100.0%`)** | **`6/6` (`100.0%`)** |
| **`ROQ-Turbo (3.54 bpw · 25.17 GB)`** | `49/50` (`98.0%`) | `49/50` (`98.0%`) | `36/47` (`76.6%`) | `15/15` (`100.0%`) | `7/7` (`100.0%`) | `5/6` (`83.3%`) |
| **`ROQ-Pro (3.64 bpw · 25.88 GB)`** | `49/50` (`98.0%`) | `49/50` (`98.0%`) | `36/48` (`75.0%`) | `15/16` (`93.8%`) | `6/7` (`85.7%`) | `5/6` (`83.3%`) |
| **`ROQ-Ultra (2.52 bpw · 17.92 GB)`** | `47/50` (`94.0%`) | `49/50` (`98.0%`) | `30/47` (`63.8%`) | `11/11` (`100.0%`) | `6/6` (`100.0%`) | `5/6` (`83.3%`) |

### Extended Full-Set Evaluation on `ROQ-Max (4.21 bpw · 29.94 GB)` (`450` Tasks, `351,609` Tokens, `0` Crashes)

| Benchmark | Full-Set Protocol | Raw Score | Finished Accuracy | Capped | Tokens | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| **HumanEval** | All `164` Python tasks (`pass@1`, real unit tests, `effort=off`) | **`153/164` (`93.3%`)** | **`93.3%`** (`153/164`) | `0` | 33,457 | 146.9 s |
| **GSM8K** | `100` held-out test problems (`effort=off`) | **`98/100` (`98.0%`)** | **`98.0%`** (`98/100`) | `0` | 21,154 | 88.9 s |
| **MMLU-Pro** | `100` stratified across 14 disciplines (10-way A–J, `effort=low`, 4K cap) | **`81/100` (`81.0%`)** | **`83.2%`** (`79/95`) | `5` | 52,161 | 257.4 s |
| **GPQA-Diamond** | `50` PhD-level science questions (`effort=high`, 6K cap) | **`42/50` (`84.0%`)** | **`92.7%`** (`38/41`) | `9` | 104,753 | 436.1 s |
| **AIME 2025** | All `30` Olympiad problems I+II (`effort=high`, 8K cap) | **`18/30` (`60.0%`)** | **`94.7%`** (`18/19`) | `11` | 140,084 | 614.9 s |
| **Agent Tool-Calling** | `bash`, `read_file`, `write_file`, typed int args, multi-turn `role: "tool"` | **`6/6` (`100.0%`)** | **`100.0%`** (`6/6`) | `0` | — | 2.5 s |

---

## 2. Exact Full-Vocabulary (`248,320`) 6-Domain Held-Out Quality vs Original BF16

![Exact Full-Vocabulary 6-Domain KL Divergence & Perplexity Drift vs Original BF16](charts/qwen4_kl_and_ppl_vs_bf16.svg)

6 held-out domains (`Tools`, `Code`, `Math`, `Science`, `MMLU-Pro`, `WikiText-2`; `1,022` tokens per domain = `6,132` tokens, zero calibration overlap, `BF16` KV cache, zero NaNs; raw output in [multidomain_kl_vs_bf16.txt](multidomain_kl_vs_bf16.txt)):

| Model Tier | VRAM (`2× R9700`) | 6-Domain Mean PPL | % ΔPPL | Mean KL vs BF16 | Mean Top-1 | Mean Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| **Original BF16 (`16.00 bpw · 113.65 GB`)** | `58.37 GB` *(partial offload)* | `2.8001` | `0.00%` | `0.00000` | `100.00%` | `100.00%` |
| **`ROQ-Max (4.21 bpw · 29.94 GB)`** | `28.15 GB` | **`2.8427`** | **`+1.52%`** | **`0.05941`** | **`93.87%`** | **`99.69%`** |
| **`ROQ-Pro (3.64 bpw · 25.88 GB)`** | `23.48 GB` | `2.8738` | `+2.63%` | `0.11209` | `91.31%` | `99.15%` |
| **`ROQ-Turbo (3.54 bpw · 25.17 GB)`** | `24.82 GB` | `2.9980` | `+7.07%` | `0.14558` | `90.61%` | `98.81%` |
| **`ROQ-Ultra (2.52 bpw · 17.92 GB)`** | `17.63 GB` (`14.93 GB` `1×`) | `3.0160` | `+7.71%` | `0.23136` | `87.48%` | `97.95%` |

### Per-Domain Breakdown

| Domain (`1,022` toks) | BF16 PPL | `ROQ-Max (4.21 bpw)` KL / Top-1 / Top-5 | `ROQ-Pro (3.64 bpw)` KL / Top-1 / Top-5 | `ROQ-Turbo (3.54 bpw)` KL / Top-1 / Top-5 | `ROQ-Ultra (2.52 bpw)` KL / Top-1 / Top-5 |
|---|---:|---|---|---|---|
| **Code (HumanEval)** | `1.2149` | `0.0239` / `98.53%` / `99.71%` | `0.0563` / `97.26%` / `99.61%` | `0.1225` / `95.50%` / `99.22%` | `0.1859` / `94.62%` / `99.12%` |
| **Science (GPQA-D)** | `4.8241` | `0.0338` / `93.54%` / `99.80%` | `0.0854` / `89.24%` / `99.71%` | `0.0621` / `91.10%` / `99.71%` | `0.1420` / `86.01%` / `98.83%` |
| **Expert QA (MMLU-Pro)** | `4.2374` | `0.0428` / `93.05%` / `99.80%` | `0.0951` / `90.90%` / `99.22%` | `0.0945` / `89.33%` / `99.22%` | `0.1981` / `84.64%` / `97.36%` |
| **WikiText-2 (Test)** | `6.0671` | `0.0721` / `89.14%` / `99.61%` | `0.1000` / `86.11%` / `99.02%` | `0.1880` / `84.05%` / `96.97%` | `0.2990` / `80.43%` / `95.69%` |
| **Math (GSM8K)** | `1.3058` | `0.0773` / `96.28%` / `99.90%` | `0.1072` / `95.69%` / `99.80%` | `0.1769` / `93.93%` / `99.80%` | `0.2194` / `92.27%` / `99.41%` |
| **Tools (Qwen4 XML)** | `2.4499` | `0.1066` / `92.66%` / `99.32%` | `0.2286` / `88.65%` / `97.55%` | `0.2295` / `89.73%` / `97.95%` | `0.3438` / `86.89%` / `97.26%` |

---

## 3. Compression vs Accuracy & Live Throughput Frontier (`2× AMD R9700`)

![Compression vs Accuracy & Throughput Frontier](charts/qwen4_size_speed_quality.svg)

| Model Tier | Disk Size | VRAM (`2× R9700`) | Raw Single-Stream | MTP-3 Single-Stream | Batched (`B=32`) | Full 1M-Ctx KV (`ROQ-KV4`) |
|---|---:|---:|---:|---:|---:|---:|
| **Original BF16 (`16.00 bpw · 113.65 GB`)** | `113.65 GB` | `58.37 GB` *(partial offload)* | — | — | `45.5 tok/s` (`B=4`) | OOM |
| **`ROQ-Max (4.21 bpw · 29.94 GB)`** | `29.94 GB` | `28.15 GB` | `151.6 tok/s` | **`209.1 tok/s`** (`91%` acc) | **`598.8 tok/s`** | `5.88 GB` (fits `1×` & `2×`) |
| **`ROQ-Pro (3.64 bpw · 25.88 GB)`** | `25.88 GB` | `23.48 GB` | `155.0 tok/s` | `198.0 tok/s` | — | `5.88 GB` (fits `1×` & `2×`) |
| **`ROQ-Turbo (3.54 bpw · 25.17 GB)`** | `25.17 GB` | `24.82 GB` | **`182.6 tok/s`** | **`226.5 tok/s`** (`86%` acc) | `555.8 tok/s` | `5.88 GB` (fits `1×` & `2×`) |
| **`ROQ-Ultra (2.52 bpw · 17.92 GB)`** | `17.92 GB` | `17.63 GB` (`14.93 GB` `1×`) | `150.1 tok/s` (`1×`) | `191.0 tok/s` (`2×`) | — | `5.88 GB` (fits `1×` & `2×`) |

> **Note on HLE (`cais/hle`)**: `cais/hle` is a gated HuggingFace dataset (`HTTP 401` without an HF token). Authenticate with `huggingface-cli login` to run HLE through the same harness.
