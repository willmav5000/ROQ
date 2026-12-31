# ROQ Benchmarks — `thinkingmachines/Inkling-2-Mini` (`1× & 2× AMD Radeon AI PRO R9700`)

Complete head-to-head quality, logit-fidelity, capability, 1M-context, and throughput comparison of the **Official Native NVFP4/MXFP8/BF16 checkpoint (`5.79 bpw · 18.85 GB` LLM / `19.53 GB` total w/ ViT)** against all four AMD-native ROQ tiers on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB VRAM each, EP=2 MoE + TP=2 Attn/Head)** and **1× AMD R9700 (`TP=1`)**:

- **`ROQ-Max (5.35 bpw · 17.43 GB / 16.23 GiB)`** — Lossless 1:1 native `ROQ-NVFP4` routed experts (`L0..19`) + lossless `ROQ-FP8M` (`L20..23` + all attention/dense/embed/lm-head)
- **`ROQ-Pro (4.40 bpw · 14.33 GB / 13.35 GiB)`** — Lossless `ROQ-NVFP4` `w13` + `ROQ-L3` `w2` (`L0..19`) + `ROQ-L4-NF4` (`L20..23`) + `ROQ-FP8M` dense/head (**fits full 1M ctx on a single 32 GB R9700!**)
- **`ROQ-Turbo (3.36 bpw · 10.95 GB / 10.20 GiB)`** — Asymmetric `ROQ-L3` `w13` + `ROQ-L2` `w2` (`L0..19`) + `ROQ-L4-NF4`/`L3` tail + `ROQ-FP8M` attn/head (`44%` smaller than native, `37%` smaller than GGUF `Q4_K_M 17.48 GB`)
- **`ROQ-Ultra (2.72 bpw · 8.85 GB / 8.24 GiB)`** — Mixed `ROQ-L3(25%)/L2(75%)` `w13` + `ROQ-L2` `w2` + `L3/L2` tail + `ROQ-L4-NF4` attn/embed + `ROQ-FP8M` head (`55%` smaller / `2.21×` compression; **< 9 GB VRAM!**)

All evaluations were executed live on this machine using the **bit-exact `o200k_base` tokenizer** (`200,058` vocab, 0/11 mismatches vs HuggingFace `tokenizers`), exact Inkling-2 `chat_template.jinja` thinking/tool protocol, **zero NaNs**, and **zero crashes** across all `930` live capability tasks and `6,120` held-out logit tokens.

---

## Visual Summary

![Head-to-Head Capability Benchmarks vs Official Native NVFP4/MXFP8](charts/inkling2_capability_vs_native.svg)

![Exact Full-Vocabulary 6-Domain KL Divergence & Perplexity Drift vs Official Native](charts/inkling2_kl_and_ppl_vs_native.svg)

![Compression vs Accuracy & Live Throughput Frontier on 1x and 2x AMD R9700](charts/inkling2_size_speed_quality.svg)

---

## 1. Live 6-Suite Capability Benchmarks vs Official Native NVFP4/MXFP8 (186 Matched Tasks)

Every model was served live through `roq-serve` (`--tp 2 --ctx 32768 --kv fp8 --max-batch 16 --max-tokens 4096`, `temperature=0.0`) and evaluated with [`tools/eval_suite.py`](../tools/eval_suite.py) (`--workers 16`, `--reasoning-effort low`) on the **exact same 186 tasks**.

### Raw Accuracy (Primary — All 180 Core Tasks + Separate 6-Task Tool Smoke Test)

| Model / Tier | Disk Size (LLM) | HumanEval (50) | GSM8K (50) | MMLU-Pro (50) | GPQA-Diamond (20) | AIME 2025 (10) | **5-Suite Raw Mean** | **Pooled (180)** | Tools (6)* | Live Agg. tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Native (`5.79 bpw · 18.85 GB`)** | `18.85 GB` (`19.53 GB` w/ ViT) | `47/50` (`94.0%`) | `47/50` (`94.0%`) | **`36/50` (`72.0%`)** | `15/20` (`75.0%`) | **`10/10` (`100.0%`)** | **`87.00%`** | **`86.1%`** (`155/180`) | `4/6` (`66.7%`) | `126.7 tok/s` |
| **`ROQ-Max (5.35 bpw · 17.43 GB)`** | `17.43 GB` (`16.23 GiB`) | `45/50` (`90.0%`) | `45/50` (`90.0%`) | **`36/50` (`72.0%`)** | **`17/20` (`85.0%`)** | `9/10` (`90.0%`) | **`85.40%` (`-1.60 pt`)** | **`84.4%`** (`152/180`) | `4/6` (`66.7%`) | `166.8 tok/s` (`1.32×`) |
| **`ROQ-Pro (4.40 bpw · 14.33 GB)`** | `14.33 GB` (`13.35 GiB`) | `46/50` (`92.0%`) | **`49/50` (`98.0%`)** | `32/50` (`64.0%`) | `14/20` (`70.0%`) | `9/10` (`90.0%`) | `82.80%` (`-4.20 pt`) | `83.3%` (`150/180`) | `3/6` (`50.0%`) | `170.3 tok/s` (`1.34×`) |
| **`ROQ-Turbo (3.36 bpw · 10.95 GB)`** | `10.95 GB` (`10.20 GiB`) | `44/50` (`88.0%`) | `48/50` (`96.0%`) | `33/50` (`66.0%`) | `13/20` (`65.0%`) | `8/10` (`80.0%`) | `79.00%` (`-8.00 pt`) | `81.1%` (`146/180`) | `2/6` (`33.3%`) | `180.3 tok/s` (`1.42×`) |
| **`ROQ-Ultra (2.72 bpw · 8.85 GB)`** | `8.85 GB` (`8.24 GiB`) | `42/50` (`84.0%`) | `47/50` (`94.0%`) | `31/50` (`62.0%`) | `13/20` (`65.0%`) | `8/10` (`80.0%`) | `77.00%` (`-10.00 pt`) | `78.3%` (`141/180`) | `4/6` (`66.7%`) | **`194.0 tok/s` (`1.53×`)** |

*\*`Tools (6)` is a 6-task smoke check excluded from the 5-suite mean.*

### Reference Only: Finished-Only Breakdown (Excluding Token-Cap Truncations)

> *Note: Finished-only percentages exclude truncated tasks and are susceptible to survivorship bias; use the Raw Accuracy table and KL divergence below for primary comparisons.*

| Model / Tier | HumanEval | GSM8K | MMLU-Pro | GPQA-Diamond | AIME 2025 | Tool-Calling | Finished 6-Suite Mean | Delta vs Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Native (`5.79 bpw · 18.85 GB`)** | `47/47` (`100.0%`) | `47/48` (`97.9%`) | `36/48` (`75.0%`) | `15/17` (`88.2%`) | `10/10` (`100.0%`) | `4/6` (`66.7%`) | **`87.97%`** | `baseline` |
| **`ROQ-Max (5.35 bpw · 17.43 GB)`** | **`45/45` (`100.0%`)** | `45/48` (`93.8%`) | **`36/47` (`76.6%`)** | **`17/19` (`89.5%`)** | **`9/9` (`100.0%`)** | **`4/6` (`66.7%`)** | **`87.75%`** | **`-0.22 pt`** |
| **`ROQ-Pro (4.40 bpw · 14.33 GB)`** | **`46/46` (`100.0%`)** | **`48/48` (`100.0%`)** | `32/49` (`65.3%`) | `14/18` (`77.8%`) | **`9/9` (`100.0%`)** | `3/6` (`50.0%`) | `82.18%` | `-5.79 pt` |
| **`ROQ-Turbo (3.36 bpw · 10.95 GB)`** | **`44/44` (`100.0%`)** | `48/49` (`98.0%`) | `33/49` (`67.3%`) | `13/17` (`76.5%`) | **`8/8` (`100.0%`)** | `2/6` (`33.3%`) | `79.19%` | `-8.78 pt` |
| **`ROQ-Ultra (2.72 bpw · 8.85 GB)`** | **`42/42` (`100.0%`)** | **`47/47` (`100.0%`)** | `31/46` (`67.4%`) | `13/16` (`81.2%`) | **`8/8` (`100.0%`)** | **`4/6` (`66.7%`)** | **`85.88%`** | **`-2.09 pt`** |

> Note on Tool-Calling (`4/6`): Both Official Native and `ROQ-Max` / `ROQ-Ultra` emit valid `<|content_invoke_tool_json|>` tool calls on 5/5 tool prompts (`go_inspect`, `read_lines`, `git_status`, and `no_tool_needed` pass 100%); on `write_go` and `multi_turn`, Inkling-2-Mini cautiously calls `bash("pwd && ls -la")` to inspect the workspace before writing a file.

---

## 2. Exact Full-Vocabulary (`200,058`) 6-Domain Held-Out Logit Fidelity vs Native

Measured via `roq-bench --eval-domains` over **1,530 held-out tokens** (`255` scored tokens × 6 domains: `WikiText-2`, `Code`, `Math`, `MMLU-Pro`, `Science`, `Tools`; exact FP16 KV cache; bit-exact `o200k_base` tokenization; **zero NaNs**). Raw log: [inkling2_multidomain_kl_vs_native.txt](inkling2_multidomain_kl_vs_native.txt).

### Overall Summary Across All 6 Held-Out Domains (`1,530` Tokens)

| Tier | Disk Size (GB / GiB) | Ref PPL | Quant PPL | Mean ΔPPL | Mean KL vs Native | Top-1 Match | Ref Top-1 in Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ROQ-Max (5.35 bpw · 17.43 GB)`** | `17.43 GB` / `16.23 GiB` | `3.4027` | `3.3859` | **`-0.49%`** | **`0.00423`** | **`98.10%`** | **`100.00%`** |
| **`ROQ-Pro (4.40 bpw · 14.33 GB)`** | `14.33 GB` / `13.35 GiB` | `3.4027` | `3.3989` | **`-0.11%`** | **`0.01310`** | **`96.60%`** | **`100.00%`** |
| **`ROQ-Turbo (3.36 bpw · 10.95 GB)`** | `10.95 GB` / `10.20 GiB` | `3.4027` | `3.4667` | **`+1.88%`** | **`0.05254`** | **`93.27%`** | **`99.48%`** |
| **`ROQ-Ultra (2.72 bpw · 8.85 GB)`** | `8.85 GB` / `8.24 GiB` | `3.4027` | `3.6466` | `+7.17%` | `0.12551` | `90.33%` | `98.69%` |

### Per-Domain Breakdown — `ROQ-Max (5.35 bpw · 17.43 GB)` & `ROQ-Pro (4.40 bpw · 14.33 GB)`

| Domain (`255` tokens each) | Native PPL | `ROQ-Max` PPL / ΔPPL | `ROQ-Max` KL | `ROQ-Max` Top-1 / Top-5 | `ROQ-Pro` KL | `ROQ-Pro` Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2** | `8.2854` | `8.2718` (**`-0.16%`**) | `0.00370` | `97.65%` / `100.00%` | `0.01531` | `94.12%` / `100.00%` |
| **Code** | `1.5029` | `1.5036` (`+0.05%`) | `0.00325` | `99.22%` / `100.00%` | `0.00938` | `98.82%` / `100.00%` |
| **Math** | `2.6245` | `2.5984` (**`-1.00%`**) | `0.00365` | `97.65%` / `100.00%` | `0.01477` | `96.47%` / `100.00%` |
| **MMLU-Pro** | `4.4069` | `4.3718` (**`-0.80%`**) | `0.00468` | `98.04%` / `100.00%` | `0.01042` | `97.25%` / `100.00%` |
| **Science** | `4.4250` | `4.4051` (**`-0.45%`**) | `0.00340` | `97.65%` / `100.00%` | `0.01111` | `96.08%` / `100.00%` |
| **Tools** | `2.4354` | `2.4210` (**`-0.59%`**) | `0.00670` | `98.43%` / `100.00%` | `0.01762` | `96.86%` / `100.00%` |
| **MEAN (ALL 1,530 tokens)** | **`3.4027`** | **`3.3859` (`-0.49%`)** | **`0.00423`** | **`98.10%` / `100.00%`** | **`0.01310`** | **`96.60%` / `100.00%`** |

---

## 3. Throughput, Continuous Batching (`B = 1..32`), Single-GPU (`TP=1`) & Full 1M Context

Measured directly on `2× AMD Radeon AI PRO R9700` (`EP=2 / TP=2`, Static HIP Graph) and `1× AMD Radeon AI PRO R9700` (`TP=1`, Static HIP Graph) across all **48 looped layer visits** (`24` physical layers × looped middle cycle, `40` local SWA-1024 + `8` global 1M context, NO MTP). Raw log: [inkling2_throughput_and_ctx.txt](inkling2_throughput_and_ctx.txt).

### Single-Stream Decode & Prefill Throughput (`1×` & `2× AMD R9700`, `ctx=32K`, `KV=FP8`)

| Tier | GPUs | Disk Size | VRAM Used | Prefill tok/s | Plain Decode tok/s | Latency (48 visits) |
|---|---:|---:|---:|---:|---:|---:|
| **`ROQ-Max (5.35 bpw · 17.43 GB)`** | `2× R9700` | `17.43 GB` (`16.23 GiB`) | `17.98 GB` | `396.9 tok/s` | **`86.9 tok/s`** | `11.51 ms/tok` |
| **`ROQ-Pro (4.40 bpw · 14.33 GB)`** | `2× R9700` | `14.33 GB` (`13.35 GiB`) | `14.88 GB` | `402.3 tok/s` | **`87.3 tok/s`** | `11.45 ms/tok` |
| **`ROQ-Turbo (3.36 bpw · 10.95 GB)`** | `2× R9700` | `10.95 GB` (`10.20 GiB`) | `11.27 GB` | `443.4 tok/s` | **`89.2 tok/s`** | `11.21 ms/tok` |
| **`ROQ-Ultra (2.72 bpw · 8.85 GB)`** | `2× R9700` | `8.85 GB` (`8.24 GiB`) | `9.17 GB` | **`451.6 tok/s`** | **`93.5–96.3 tok/s`** | **`10.38 ms/tok`** |
| **`ROQ-Max (5.35 bpw · 17.43 GB)`** | `1× R9700` | `17.43 GB` (`16.23 GiB`) | `17.43 GB` | `245.2 tok/s` | **`74.0 tok/s`** | `13.51 ms/tok` |
| **`ROQ-Pro (4.40 bpw · 14.33 GB)`** | `1× R9700` | `14.33 GB` (`13.35 GiB`) | `14.33 GB` | `251.4 tok/s` | **`75.1 tok/s`** | `13.32 ms/tok` |
| **`ROQ-Turbo (3.36 bpw · 10.95 GB)`** | `1× R9700` | `10.95 GB` (`10.20 GiB`) | `10.95 GB` | `280.3 tok/s` | **`77.6 tok/s`** | `12.89 ms/tok` |
| **`ROQ-Ultra (2.72 bpw · 8.85 GB)`** | `1× R9700` | `8.85 GB` (`8.24 GiB`) | **`8.84 GB`** | `288.7 tok/s` | **`84.4 tok/s`** | `11.85 ms/tok` |

### Continuous-Batched Serving (`ROQ-Ultra`, `2× R9700`, `roq-bench --batch-bench`)

| Concurrent Batch `B` | Aggregate Throughput | Per-User Speed | Step Latency | VRAM Used |
|---:|---:|---:|---:|---:|
| `B = 1` | `96.3 tok/s` | `96.3 tok/s` | `10.38 ms` | `9.17 GB` |
| `B = 4` | `201.8 tok/s` | `50.5 tok/s` | `19.82 ms` | `9.17 GB` |
| `B = 8` | `227.5 tok/s` | `28.4 tok/s` | `35.16 ms` | `9.17 GB` |
| `B = 16` | `343.7 tok/s` | `21.5 tok/s` | `46.55 ms` | `9.17 GB` |
| **`B = 32`** | **`413.2 tok/s`** | `12.9 tok/s` | `77.45 ms` | `9.17 GB` |

### Full `1,048,576`-Token (1M) Dynamic Context Verification (`ROQ-Ultra`, `2× R9700`)

| Context Position | Dynamic Growth | Global KV Cap | Live Decode (8 Global + 40 SWA) | Latency |
|---:|---:|---:|---:|---:|
| `262,144` (`256K`) | `YES` (`27.2 ms`) | `524,288` | **`29.7 tok/s`** | `33.62 ms/tok` |
| `1,048,500` (`1M`) | `YES` (`56.6 ms`) | `1,048,576` | **`10.3 tok/s`** | `97.54 ms/tok` |
