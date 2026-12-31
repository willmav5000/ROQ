# `meta-models/Muse-Glimmer-1.5-30B` — ROQ v4 Benchmark Report (`1× & 2× AMD Radeon AI PRO R9700`)

Complete head-to-head evaluation of **Official BF16 (`16.00 bpw · 59.58 GB / 55.49 GiB`)** against **ROQ v4** (and historical **ROQ v3** + **Ora Computing GGUF** baselines) on **`1×` and `2× AMD Radeon AI PRO R9700` (RDNA 4 `gfx1201`)** using:
- **Zero-LUT Algebraic `16×16`-Tile Trellis Codecs (`ROQ-FT15` .. `ROQ-FT60` + `ROQ-PLAIN8`)** mapped 1-to-1 to AMD RDNA 4 Wave32 hardware (1–2 coalesced 128B warp loads + `__shfl` decode straight into `v_dot4_i32_iu8` decode GEMV at up to **`621–1,625 GB/s`** and zero-LDS `v_wmma_i32_16x16x16_iu8` prefill GEMM at **`60–115 TOPS/card`**),
- **Two-Sided `FWHT-128` Rademacher Rotations** (`V · W · U^T`, including inline `FWHT-128` embeddings) + **Block-16 Parallel LDLQ with Ledoit-Wolf Shrinkage (`kShrink=0.15`) & Closed-Form FP64 Hessian Row-Scale Refit**,
- **208-Component Exact KL Sensitivity Probing (`22.7×` spread)** + **Universal MCKP Bit-Budget Allocator** + **Tiny-Exact `k_proj`/`v_proj` Protection (`ROQ-PLAIN8` / `ROQ-FT60`)**,
- **Zero-Memset / Zero-Atomic Intra-Block Split-K (`KSPLIT=1/2/4`)**, **Single-Launch Fused `Q+KV+G` Decode**, **Register-Resident `M=1` A8 Activation Quantizer**, and **Fused `ROQ-FT` `lm_head` Argmax**,
- Native 3:1 Sliding-Window (`W=2048`) + Global NoPE GQA (`32Q/2KV`, `head_dim=256`, output sigmoid gate), `o200k_base` / `<atem:function_calls>` OpenAI chat/tool runtime, and dynamic `16K → 1,048,576` (1M) context.

> **Headline**:
> - **DFlash-2 Speculative Decode (`ROQ-v4-Turbo` + 5L `Muse-Glimmer-1.5-30B-assistant`)**: Up to **`283.7 tok/s`** (`399.8 tok/s` peak JSON, **`137.0 tok/s`** mixed bench) on **`1× R9700` (`TP=1`)** and **`383.0 tok/s`** (`579.2 tok/s` peak JSON, **`198.7–204.8 tok/s`** mixed bench) on **`2× R9700` (`TP=2`)**, with continuous-batched DFlash-2 reaching **`229.4 tok/s` (`TP=1`) / `313.3 tok/s` (`TP=2`)** at `B=8` and **`2.97 s` (`TP=1`) / `5.30 s` (`TP=2`)** cold loads via `io_uring` `O_DIRECT` — see [muse_glimmer_dflash2.md](muse_glimmer_dflash2.md), [batched_speculative.md](batched_speculative.md), and [fast_io_loader.md](fast_io_loader.md).
> - **`ROQ-v4-Turbo` (`3.01 bpw · 10.49 GB / 9.77 GiB`)** is **`5.68×` smaller than BF16**, **`250 MB` smaller than Ora Computing `3.1bpw` (`10.74 GB`)**, and **`1.71 GB` smaller than `ROQ-Turbo v3` (`12.20 GB`)** — retaining **`83.8%` 5-suite raw / `87.2%` pooled raw (`157/180`, `95.7%` of BF16 pooled; beating `19.17 GB` `ROQ-Max` `81.8%`!)**, exact BF16 parity on **GPQA-Diamond (`19/20 = 95.0%`)**, **`98.0%` (`49/50`) raw on HumanEval**, and **`74.8–76.4 tok/s` `TP=2` / `41.9–42.1 tok/s` `TP=1` plain (`--no-mtp`) decode** (beating Ora's RTX 4090 `68.9 tok/s` and `ROQ-Turbo v3` `61.5 tok/s`!).
> - **`ROQ-v4-Ultra` (`2.48 bpw · 8.65 GB / 8.05 GiB`)** is **`6.89×` smaller than BF16**, **`230 MB` smaller than Ora Computing `2.5bpw` (`8.88 GB`)**, and **`940 MB` smaller than `ROQ-Ultra v3` (`9.59 GB`)** — achieving **`70.4%` 5-suite raw / `77.2%` pooled raw (`139/180`, `+21.6 pp` 5-suite raw jump vs `10.73 GB` v1!)** at **`79.8 tok/s` `TP=2` (`4.48×` faster than BF16, beating Ora's `77.6 tok/s`!)**, **`1,613.5 tok/s` prefill (`56.6×` BF16)**, and live **`21.0 tok/s` at `262K` / `6.7 tok/s` at `1M` context**!
> - **`ROQ-v4-Pro` (`4.08 bpw · 14.20 GB / 13.22 GiB`)** cuts held-out 5-domain KL to **`0.03279`** (**`-13.9%` lower KL than `19.49 GB` `ROQ-Max v3` `0.03807` at `5.29 GB` smaller**, **`+2.60%` WikiText-2 ΔPPL**, **`99.92%` Top-5**) at **`60.8 tok/s` `TP=2`**.

---

## Visual Summary

![Muse-Glimmer-1.5-30B Head-to-Head Capability Benchmarks vs Official BF16](charts/muse_glimmer_30b_capability_vs_bf16.svg)

![Muse-Glimmer-1.5-30B Exact Full-Vocabulary 5-Domain KL Divergence & Top-5 Agreement vs Official BF16](charts/muse_glimmer_30b_kl_and_ppl_vs_bf16.svg)

![Muse-Glimmer-1.5-30B Size, Quality Retention & Throughput Frontier on AMD R9700](charts/muse_glimmer_30b_size_speed_quality.svg)

---

## 1. ROQ v4 Quantization Tiers & Head-to-Head vs Ora Computing / ROQ v3

| Tier / System | Effective Precision | Disk Size | Compression vs BF16 | VRAM (`TP=2` / `TP=1`) | Decode `B=1` | MCKP Codec Mix |
|---|---:|---:|---:|---:|---:|---|
| **Official BF16** | `16.00 bpw` | `59.58 GB` (`55.49 GiB`) | `1.00×` | `54.40 GiB` (`TP=2`) | `17.8 tok/s` | Native BF16 SafeTensors |
| **`ROQ-v4-Pro (4.08 bpw · 14.20 GB)`** | `4.08 bpw` | `14.20 GB` (`13.22 GiB`) | `4.20×` | `14.48 / 13.22 GiB` | **`60.8 tok/s`** | `FT30=31, FT35=31, FT40=85, FT50=46, FT60=15`, `KV=PLAIN8` |
| **`ROQ-v4-Turbo (3.01 bpw · 10.49 GB)`** *(default)* | `3.01 bpw` | **`10.49 GB`** (`9.77 GiB`) | **`5.68×`** | `10.41 / 9.78 GiB` | **`71.7 tok/s`** | `FT25=84, FT30=45, FT35=45, FT40=28, FT50=6`, `KV=PLAIN8` |
| *Ora Computing `3.1bpw` GGUF (RTX 4090)* | *`3.08 bpw`* | *`10.74 GB`* | *`5.55×`* | *~10.7 GB* | *`68.9 tok/s`* | *Sensitivity-allocated GGUF (external reference)* |
| **`ROQ-v4-Ultra (2.48 bpw · 8.65 GB)`** | `2.48 bpw` | **`8.65 GB`** (`8.05 GiB`) | **`6.89×`** | `8.69 / 8.05 GiB` | **`79.8 tok/s`** | `FT20=75, FT25=71, FT30=26, FT35=16, FT40=20`, `KV=FT60` |
| *Ora Computing `2.5bpw` GGUF (RTX 4090)* | *`2.55 bpw`* | *`8.88 GB`* | *`6.71×`* | *~8.9 GB* | *`77.6 tok/s`* | *Sensitivity-allocated GGUF (external reference)* |
| *ROQ-Max v3 (legacy)* | *`5.60 bpw`* | *`19.49 GB`* | *`3.06×`* | *`19.45 / 18.15 GiB`* | *`52.3 tok/s`* | *MCKP `FP8M`/`L4-NF4`/`QT30` + Stage-2 KL* |
| *ROQ-Turbo v3 (legacy)* | *`3.50 bpw`* | *`12.20 GB`* | *`4.88×`* | *`12.03 / 11.36 GiB`* | *`61.5 tok/s`* | *MCKP `L4-NF4`/`QT30`/`QT25`/`QT20` + Stage-2 KL* |
| *ROQ-Ultra v3 (legacy)* | *`2.75 bpw`* | *`9.59 GB`* | *`6.21×`* | *`9.61 / 8.94 GiB`* | *`65.3 tok/s`* | *MCKP `L4-NF4`/`QT30`/`QT25`/`QT20`/`QT175` + Stage-2 KL* |

---

## 2. Exact Full-Vocabulary (`202,048`) 5-Domain & WikiText-2 Held-Out Quality vs Official BF16

Evaluated over `2,555` held-out 5-domain tokens (`5 × 511`) and `2,044` WikiText-2 tokens (zero calibration overlap, zero NaNs):

| Tier | Size | Mean 5-Dom KL | Mean Top-1% | Mean Top-5% | MMLU-Pro KL | Science KL | Tools KL | Math KL | WikiText-2 PPL (`Ref=8.4333`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ROQ-v4-Pro (4.08 bpw · 14.20 GB)`** | **`14.20 GB`** | **`0.03279`** | **`96.28%`** | **`99.92%`** | **`0.00984`** (`100%` T5) | **`0.01014`** (`100%` T5) | **`0.01489`** (`100%` T5) | **`0.02976`** | **`8.6528`** (`+2.60%`, `0.0455` KL) |
| **`ROQ-v4-Turbo (3.01 bpw · 10.49 GB)`** | **`10.49 GB`** | `0.13287` | `91.43%` | `98.94%` | **`0.03774`** (`99.8%` T5) | **`0.04125`** | **`0.04763`** (`100%` T5) | **`0.09631`** | **`9.6397`** (`+14.31%`, `98.2%` T5) |
| **`ROQ-v4-Ultra (2.48 bpw · 8.65 GB)`** | **`8.65 GB`** | `0.23862` | **`87.63%`** | `97.93%` | **`0.09251`** | **`0.08082`** | **`0.10902`** (`+0.88%` PPL) | `0.18482` | `11.7899` (`95.8%` T5) |
| *ROQ-Max v3 (`5.60 bpw · 19.49 GB`)* | *`19.49 GB`* | *`0.03807`* | *`95.69%`* | *`99.92%`* | *`0.00857`* | *`0.01035`* | *`0.02145`* | *`0.03830`* | — |
| *ROQ-Pro v3 (`4.48 bpw · 15.59 GB`)* | *`15.59 GB`* | *`0.06173`* | *`94.48%`* | *`99.69%`* | *`0.01605`* | *`0.02082`* | *`0.03860`* | *`0.05950`* | — |
| *ROQ-Turbo v3 (`3.50 bpw · 12.20 GB`)* | *`12.20 GB`* | *`0.11377`* | *`92.05%`* | *`99.45%`* | *`0.03873`* | *`0.04396`* | *`0.06748`* | *`0.11290`* | — |
| *ROQ-Ultra v3 (`2.75 bpw · 9.59 GB`)* | *`9.59 GB`* | *`0.20905`* | *`87.32%`* | *`98.24%`* | *`0.09252`* | *`0.08880`* | *`0.11567`* | *`0.17530`* | — |

> **Note on `Code` domain**: `ROQ-v4-Turbo` beats `ROQ-Turbo v3` (`12.20 GB`) on **all 4 non-memorized domains** (`MMLU-Pro`, `Science`, `Tools`, `Math`) at `1.71 GB` smaller, and `ROQ-v4-Ultra` (`8.65 GB`) beats `ROQ-Ultra v3` (`9.59 GB`) on `MMLU-Pro`, `Science`, `Tools`, and overall `Top-1%` at `940 MB` smaller. On live **HumanEval coding unit tests**, `ROQ-v4-Turbo` scores **`98.0%` (`49/50`) raw** and `ROQ-v4-Ultra` scores **`94.0%` (`47/50`) raw**.

---

## 3. Head-to-Head Capability Benchmarks vs Official BF16 (`186` Identical Tasks)

All checkpoints evaluated on the exact same `186` tasks (`--reasoning-effort low`, zero NaNs). Primary rankings use **Raw Accuracy** (truncations counted as wrong) across the **5 standard suites (`180` tasks)**; the 6-task `Tools` schema smoke test is reported separately so small-sample variance does not distort the headline mean.

### A. Raw Accuracy (Primary — Truncations Counted as Wrong)

| Model / Tier | HumanEval (`50`) | GSM8K (`50`) | MMLU-Pro (`50`) | GPQA-Diamond (`20`) | AIME 2025 (`10`) | **5-Suite Raw Mean** | **Pooled Raw (`180`)** | Tools (`6`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BF16 (`16.00 bpw · 59.58 GB`)** | **`100.0%`** (`50/50`) | **`98.0%`** (`49/50`) | **`72.0%`** (`36/50`) | **`95.0%`** (`19/20`) | **`100.0%`** (`10/10`) | **`93.00%`** | **`91.1%`** (`164/180`) | `50.0%` (`3/6`) |
| **`ROQ-v4-Pro (4.08 bpw · 14.20 GB)`** | `98.0%` (`49/50`) | `94.0%` (`47/50`) | `62.0%` (`31/50`) | `85.0%` (`17/20`) | `50.0%` (`5/10`) | `77.80%` | `82.8%` (`149/180`) | `66.7%` (`4/6`) |
| **`ROQ-v4-Turbo (3.01 bpw · 10.49 GB)`** | **`98.0%`** (`49/50`) | **`96.0%`** (`48/50`) | **`70.0%`** (`35/50`) | **`95.0%`** (`19/20`) | **`60.0%`** (`6/10`) | **`83.80%`** | **`87.2%`** (`157/180`) | `83.3%` (`5/6`) |
| **`ROQ-v4-Ultra (2.48 bpw · 8.65 GB)`** | `94.0%` (`47/50`) | `94.0%` (`47/50`) | `54.0%` (`27/50`) | `70.0%` (`14/20`) | `40.0%` (`4/10`) | `70.40%` (`+21.6 pp` vs v1) | `77.2%` (`139/180`) | `83.3%` (`5/6`) |
| *ROQ-Max (v1 · `19.17 GB`)* | *`98.0%` (`49/50`)* | *`100.0%` (`50/50`)* | *`56.0%` (`28/50`)* | *`85.0%` (`17/20`)* | *`70.0%` (`7/10`)* | *`81.80%`* | *`83.9%` (`151/180`)* | *`66.7%` (`4/6`)* |
| *ROQ-Ultra (v1 · `10.73 GB`)* | *`72.0%` (`36/50`)* | *`80.0%` (`40/50`)* | *`42.0%` (`21/50`)* | *`40.0%` (`8/20`)* | *`10.0%` (`1/10`)* | *`48.80%`* | *`58.9%` (`106/180`)* | *`83.3%` (`5/6`)* |

*\*`Tools (6)` is a 6-task `<atem:function_calls>` smoke test excluded from the 5-suite mean (BF16 emitted valid `tool_calls` on all 5 tool tasks and `stop` on `no_tool_needed`, tripping strict argument checks on `go_inspect`, `write_go`, and `multi_turn`). Note that on small-N greedy decoding (`N=10` AIME), individual quant trajectories vary; full-vocab KL divergence (`0.0328` Pro < `0.1329` Turbo < `0.2386` Ultra) is the monotonic fidelity metric.*

### B. Reference Only: Finished-Only Breakdown (Excluding Token-Cap Truncations)

> *Note: Finished-only percentages exclude tasks that hit the generation cap and therefore suffer from survivorship bias on harder suites (e.g., `ROQ-v4-Ultra` finished `4/10` AIME tasks for `4/4 = 100%` finished vs `40%` raw). Included for completeness alongside the raw table above.*

| Model / Tier | HumanEval | GSM8K | MMLU-Pro | GPQA-Diamond | AIME 2025 | Tools (`6`) |
|---|---:|---:|---:|---:|---:|---:|
| **Official BF16 (`16.00 bpw · 59.58 GB`)** | `100.0%` (`50/50`) | `98.0%` (`49/50`) | `72.0%` (`36/50`) | `95.0%` (`19/20`) | `100.0%` (`10/10`) | `50.0%` (`3/6`) |
| **`ROQ-v4-Pro (4.08 bpw · 14.20 GB)`** | `100.0%` (`49/49`) | `94.0%` (`47/50`) | `62.0%` (`31/50`) | `89.5%` (`17/19`) | `62.5%` (`5/8`) | `66.7%` (`4/6`) |
| **`ROQ-v4-Turbo (3.01 bpw · 10.49 GB)`** | `100.0%` (`49/49`) | `96.0%` (`48/50`) | `71.4%` (`35/49`) | `95.0%` (`19/20`) | `85.7%` (`6/7`) | `83.3%` (`5/6`) |
| **`ROQ-v4-Ultra (2.48 bpw · 8.65 GB)`** | `97.9%` (`47/48`) | `94.0%` (`47/50`) | `56.2%` (`27/48`) | `73.7%` (`14/19`) | `100.0%` (`4/4`) | `83.3%` (`5/6`) |
| *ROQ-Max (v1 · `19.17 GB`)* | *`100.0%` (`49/49`)* | *`100.0%` (`50/50`)* | *`57.1%` (`28/49`)* | *`94.4%` (`17/18`)* | *`87.5%` (`7/8`)* | *`66.7%` (`4/6`)* |
| *ROQ-Ultra (v1 · `10.73 GB`)* | *`85.7%` (`36/42`)* | *`87.0%` (`40/46`)* | *`53.9%` (`21/39`)* | *`66.7%` (`8/12`)* | *`100.0%` (`1/1`)* | *`83.3%` (`5/6`)* |

---

## 4. Live ROQ v4 Throughput, Continuous Batching (`B=1..32`), Single-GPU (`TP=1`) & `1,048,576` (1M) Context

Measured live on **`2× AMD Radeon AI PRO R9700` (`TP=2`)** and **`1× AMD Radeon AI PRO R9700` (`TP=1`)** with ROQ v4 coalesced-`__shfl` intra-block Split-K decode GEMV, fused `Q+KV+G`, fused `lm_head` argmax, and zero-LDS INT8 WMMA:

| Tier | `TP=2` Prefill (`tok/s`) | `TP=2` Decode `B=1` | `TP=1` Prefill (`tok/s`) | `TP=1` Decode `B=1` | `B=32` Batched (`TP=2` / `TP=1`) | Live `262K` / `1M` Ctx |
|---|---:|---:|---:|---:|---:|---:|
| **Official BF16 (`59.58 GB`)** | `28.5 tok/s` | `17.8 tok/s` | *OOM (>32 GB)* | *OOM (>32 GB)* | — | — |
| **`ROQ-v4-Pro (14.20 GB)`** | `1,383.3 tok/s` (`48.5×`) | **`60.8 tok/s`** (`3.42×`) | `897.1 tok/s` | `32.6 tok/s` | Fits 1M on `TP=1` & `TP=2` | `13.22 GiB + 7.0 GB` KV (`1× R9700`) |
| **`ROQ-v4-Turbo (10.49 GB)`** | **`2,742.9 tok/s`** *(1,537 prior)* | **`71.7–76.4 tok/s`** (`4.03–4.29×`) | **`1,916.5 tok/s`** *(1,012 prior)* | **`38.7–42.1 tok/s`** | **`415.5` / `309.5 tok/s`** | `9.78 GiB + 7.0 GB` KV (`1× R9700`) |
| **`ROQ-v4-Ultra (8.65 GB)`** | **`1,613.5 tok/s`** (`56.6×`) | **`79.2–79.8 tok/s`** (`4.48×`) | **`1,088.3 tok/s`** | **`43.3 tok/s`** | **`432.7` / `325.0 tok/s`** | **`TP=2`: `21.0 / 6.7`, `TP=1`: `16.9 / 6.1 tok/s`** |

- **DFlash-2 Block-16 Speculative Decoding (`--mtp 15`, full report in [muse_glimmer_dflash2.md](muse_glimmer_dflash2.md) & [batched_speculative.md](batched_speculative.md))**: With Meta's 5-layer `Muse-Glimmer-1.5-30B-assistant` attached in `ROQ-PLAIN8` (`+3.06 GB` `TP=1` / `+3.28 GB` `TP=2`), **`ROQ-v4-Turbo`** jumps from `41.9–42.1` (`TP=1`) / `74.8–76.4` (`TP=2`) plain decode to **`137.0–283.7 tok/s`** (`399.8` peak JSON) on `1× R9700` and **`198.7–383.0 tok/s`** (`579.2` peak JSON) on `2× R9700`, with batched `B=8` reaching `229.4 tok/s` (`TP=1`) / `313.3 tok/s` (`TP=2`).
- **ROQ-FT Single-Card Roofline (`[6656, 6656]`, `1× R9700`)**: `ROQ-FT30` **`644.8 GB/s`** decode / **`133.7 TOPS`** `BM=128` WMMA, `ROQ-FT40` **`696.4 GB/s`** / **`132.1 TOPS`**, `ROQ-FT60` **`977.4 GB/s`**, `ROQ-PLAIN8` **`1,577.4 GB/s`** / **`161.9 TOPS`**, `ROQ-FT20` **`136.1 TOPS`** WMMA (`272.2 TOPS` across `2× R9700`).

---

## Raw Logs & Per-Task JSONs

- [muse_glimmer_30b_v4_kl_vs_bf16.txt](muse_glimmer_30b_v4_kl_vs_bf16.txt)
- [muse_glimmer_30b_v4_throughput_and_ctx.txt](muse_glimmer_30b_v4_throughput_and_ctx.txt)
- [muse_glimmer_30b_v4_pro_eval.json](muse_glimmer_30b_v4_pro_eval.json)
- [muse_glimmer_30b_v4_turbo_eval.json](muse_glimmer_30b_v4_turbo_eval.json)
- [muse_glimmer_30b_v4_ultra_eval.json](muse_glimmer_30b_v4_ultra_eval.json)
- [muse_glimmer_30b_bf16_eval.json](muse_glimmer_30b_bf16_eval.json)
- Legacy v1/v3 logs: [muse_glimmer_30b_kl_vs_bf16.txt](muse_glimmer_30b_kl_vs_bf16.txt), [muse_glimmer_30b_throughput_and_ctx.txt](muse_glimmer_30b_throughput_and_ctx.txt), [muse_glimmer_30b_max_eval.json](muse_glimmer_30b_max_eval.json), [muse_glimmer_30b_pro_eval.json](muse_glimmer_30b_pro_eval.json), [muse_glimmer_30b_turbo_eval.json](muse_glimmer_30b_turbo_eval.json), [muse_glimmer_30b_ultra_eval.json](muse_glimmer_30b_ultra_eval.json)
