# LiquidAI LFM2 / LFM2.5 Family — ROQ Benchmark Report (`1×` & `2× AMD Radeon AI PRO R9700`)

Full head-to-head evaluation of the unified ROQ `lfm2` architecture plug-in across all three LiquidAI LFM2.5 model families against their **Official BF16 SafeTensors references** on AMD RDNA 4 (`gfx1201`):

1. **Dense**: `LiquidAI/LFM2.5-1.2B-Instruct` (`16L` ShortConv `K=3` + GQA, auto-adjusted `I=8192`, `2.34 GB` BF16)
2. **Vision-Language**: `LiquidAI/LFM2.5-VL-3B` (`30L` LFM2 + **27L SigLIP2-SO400M/16** NaFlex Vision Tower + `2×2` Pixel-Unshuffle Projector, `6.25 GB` BF16)
3. **Sparse MoE**: `LiquidAI/LFM2.5-8B-A1B` (`2L` Dense + `22L × 32` Experts top-4 with sigmoid + `expert_bias` + `norm_topk_prob`, `16.94 GB` BF16; bitwise dead-neuron audit: **`0 / 1,261,568 (0.000%)`**)

![LFM2.5 Family Size, KL Fidelity & Throughput Frontier](charts/lfm25_family_frontier.svg)

---

## 1. `LiquidAI/LFM2.5-1.2B-Instruct` (Dense · Official BF16 = `2.34 GB`)

Evaluated over **5,110 held-out tokens** (`1,022` × 5 domains: `Code`, `Math`, `Tools`, `Science`, `MMLU-Pro`) vs Official BF16 (`Mean PPL = 13.5993`).

| Tier | Disk Size | Compression | VRAM (`TP=1`) | Mean PPL | ΔPPL% | Mean KL vs BF16 | Top-1 | Top-5 | Short Prefill | `1K` Prefill (`roq-serve`) | Decode (`TP=1`, `B=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BF16** | `2.34 GB` | `1.00×` | `2.61 GB` | `13.5993` | `0.00%` | `0.00000` | `100.00%` | `100.00%` | — | — | `185.2 tok/s` |
| **`ROQ-Max` (`FP8M`)** | **`1.21 GB`** (`1.13 GiB`) | `1.93×` | `1.35 GB` | **`13.5516`** | **`-0.35%`** | **`0.05627`** | **`91.70%`** | **`99.61%`** | `3,728.9 tok/s` | `20,400.1 tok/s` (`13.0 ms` TTFT) | `403.0 tok/s` |
| **`ROQ-v4-Pro` (`FT40..60`)** | **`0.68 GB`** (`0.63 GiB`) | **`3.44×`** | `0.78 GB` | `13.9212` | `+2.37%` | **`0.12990`** | `87.22%` | **`98.77%`** | `5,681.7 tok/s` | `25,955.1 tok/s` (`7.7 ms` TTFT) | `505.4 tok/s` |
| **`ROQ-v4-Turbo` (`FT35..50`)** | **`0.57 GB`** (`0.53 GiB`) | **`4.11×`** | `0.65 GB` | `16.3394` | `+20.15%` | `0.32101` | `80.59%` | `96.67%` | `5,551.8 tok/s` | — | `545.1 tok/s` |
| **`ROQ-v4-Ultra` (`FT25..40`)** | **`0.45 GB`** (`0.42 GiB`) | **`5.20×`** | `0.51 GB` | `18.4675` | `+35.80%` | `0.82932` | `67.89%` | `88.79%` | `6,751.1 tok/s` | **`28,447.0 tok/s`** (**`6.3 ms`** TTFT) | **`573.3 tok/s`** |

- **Continuous Batching (`TP=1`, `ROQ-v4-Ultra`)**: `B=1` **`578.4 tok/s`** (`1.73 ms/step`) → `B=4` `1,471.8 tok/s` → `B=8` `2,410.2 tok/s` → `B=16` `4,261.9 tok/s` → `B=32` **`5,984.8 tok/s` aggregate** (`187.0 tok/s/user`, `5.35 ms/step`, 100% coherent).
- **Live `1,048,576` (1M) Dynamic Context (`TP=1`, `FP8` KV)**: Grew `16K → 524K (1.9 ms) → 1,048,576 (9.6 ms)`, live sparse decode **`75.4 tok/s @ 262K`** and **`20.9 tok/s @ 1M`**.

---

## 2. `LiquidAI/LFM2.5-VL-3B` (30L LFM2 + 27L SigLIP2 · Official BF16 = `6.25 GB`)

Every ROQ `.roq` container bundles the complete **27-layer SigLIP2-SO400M/16 Vision Tower + `2×2` Pixel-Unshuffle Projector (`ROQ-FP8M`, `0.57 GB` VRAM)**. Evaluated over **5,110 held-out tokens** vs Official BF16 (`Mean PPL = 11.1319`).

| Tier | Disk Size (w/ SigLIP2) | Compression | Total VRAM (`TP=1`) | Mean PPL | ΔPPL% | Mean KL vs BF16 | Top-1 | Top-5 | `1K` Prefill (`roq-serve`) | Decode (`TP=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BF16** | `6.25 GB` | `1.00×` | `6.77 GB` | `11.1319` | `0.00%` | `0.00000` | `100.00%` | `100.00%` | — | `89.3 tok/s` |
| **`ROQ-Max` (`FP8M`)** | **`3.36 GB`** (`3.13 GiB`) | `1.86×` | `3.63 GB` | `11.2423` | `+0.99%` | **`0.01776`** | **`94.66%`** | **`99.98%`** | `9,512.8 tok/s` (`27.8 ms` TTFT) | `184.5 tok/s` |
| **`ROQ-v4-Pro` (`FT40..60`)** | **`2.08 GB`** (`1.94 GiB`) | **`3.00×`** | `2.28 GB` | **`11.1269`** | **`-0.04%`** | **`0.04237`** | **`91.94%`** | **`99.77%`** | `11,990.5 tok/s` (`15.0 ms` TTFT) | `250.8 tok/s` |
| **`ROQ-v4-Turbo` (`FT35..50`)** | **`1.85 GB`** (`1.73 GiB`) | **`3.38×`** | `2.02 GB` | `11.5789` | `+4.02%` | **`0.09389`** | `87.18%` | **`99.08%`** | — | `284.0 tok/s` |
| **`ROQ-v4-Ultra` (`FT25..40`)** | **`1.56 GB`** (`1.45 GiB`) | **`4.01×`** | `1.69 GB` | `13.0929` | `+17.62%` | `0.30227` | `78.02%` | `96.44%` | **`13,607.7 tok/s`** (**`11.8 ms`** TTFT) | **`325.5 tok/s`** |

- **Quantized SigLIP2 Vision OCR Check (`lfm2.5-vl-3b-v4-pro.roq`, `2.08 GB`)**: Exact `"ROQ 9700"` OCR extraction (`2.28 GB` total VRAM).

---

## 3. `LiquidAI/LFM2.5-8B-A1B` (32E Sparse MoE · Official BF16 = `16.94 GB`)

- **Exact Bitwise Dead-Neuron Audit**: `0 / 1,261,568` (`0.000%` dead neurons across all `22 × 32 = 704` routed experts).
- **100% GPU-Resident Grouped INT8 WMMA MoE Prefill**: Buckets tokens by expert on GPU with zero host sync and runs Cooperative-LDS INT8 WMMA across all 32 experts concurrently (`6.5×` faster `TP=1` 1K/4K prefill!).
- Evaluated over **5,110 held-out tokens** across 5 domains vs Official BF16 (`Mean PPL = 12.7140`).

| Tier | Disk Size | Compression | VRAM (`TP=1`) | Mean PPL | ΔPPL% | Mean KL vs BF16 | Top-1 | Top-5 | `TP=1` Decode | `TP=2` Decode | `1K`/`4K` Prefill (`roq-serve`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BF16** | `16.94 GB` | `1.00×` | `17.46 GB` | `12.7140` | `0.00%` | `0.00000` | `100.00%` | `100.00%` | `121.5 tok/s` | — | — |
| **`ROQ-Max` (`FP8M+NF4`)** | **`4.88 GB`** (`4.54 GiB`) | **`3.47×`** | `5.15 GB` | **`13.1158`** | **`+3.16%`** | **`0.15542`** | `84.76%` | **`98.34%`** | `263.0 tok/s` | `342.2 tok/s` | `11,799.6` / `11,165.5` (`TP=1`) |
| **`ROQ-v4-Pro` (`FT40..60`)** | **`4.38 GB`** (`4.08 GiB`) | **`3.87×`** | `4.57 GB` | `13.1844` | `+3.70%` | **`0.15597`** | **`85.11%`** | **`98.16%`** | `336.2 tok/s` | `371.1 tok/s` | `13,839.5` / `13,798.4` (`TP=2`, `13.0 ms` TTFT) |
| **`ROQ-v4-Turbo` (`FT35..50`)** | **`3.80 GB`** (`3.54 GiB`) | **`4.46×`** | `3.97 GB` | **`13.1229`** | **`+3.22%`** | `0.28947` | `79.30%` | `96.65%` | `369.2 tok/s` | `389.0 tok/s` | **`14,109.0`** / **`14,015.5`** (`TP=2`, **`12.4 ms`** TTFT) |
| **`ROQ-v4-Ultra` (`FT20..40`)** | **`2.29 GB`** (`2.13 GiB`) | **`7.40×`** | `2.42 GB` | `17.3936` | `+36.81%` | `0.61925` | `70.08%` | `92.43%` | `395.3 tok/s` | `415.7 tok/s` | `13,490.8` / `12,596.7` (`TP=1`, `13.0 ms` TTFT) |
| **`ROQ-v4-Nano` (`FT175..35`)** | **`1.97 GB`** (`1.84 GiB`) | **`8.60×`** | `2.09 GB` | `39.7677` | `+212.79%` | `1.47942` | `53.46%` | `78.98%` | **`437.3 tok/s`** | **`432.1 tok/s`** | — |

- **Continuous Batching (`TP=1`, `ROQ-v4-Nano`)**: `B=1` **`439.0 tok/s`** (`2.28 ms/step`) → `B=4` `1,000.9 tok/s` → `B=8` `1,278.8 tok/s` → `B=16` `2,266.8 tok/s` → `B=32` **`3,485.0 tok/s` aggregate** (`108.9 tok/s/user`, `9.18 ms/step`, 100% coherent).
- **Live `1,048,576` (1M) Dynamic Context (`TP=1`, `FP8` KV)**: Grew `16K → 524K (2.2 ms) → 1,048,576 (8.7 ms)`, live sparse decode **`72.7 tok/s @ 262K`** and **`20.6 tok/s @ 1M`**.
- **Live OpenAI Server (`roq-serve --tp 2`)**: Verified automatic `<think>...</think>` separation into `reasoning_content`, auto-derived model ID `roq-lfm2.5-8b-a1b`, and clean `SIGINT` VRAM unload (`exit 0`).

---

## Raw Logs
- [lfm25_1.2b_kl_vs_bf16.txt](lfm25_1.2b_kl_vs_bf16.txt) · [lfm25_1.2b_throughput.txt](lfm25_1.2b_throughput.txt)
- [lfm25_vl_3b_kl_vs_bf16.txt](lfm25_vl_3b_kl_vs_bf16.txt) · [lfm25_vl_3b_throughput.txt](lfm25_vl_3b_throughput.txt)
- [lfm25_8b_a1b_kl_vs_bf16.txt](lfm25_8b_a1b_kl_vs_bf16.txt) · [lfm25_8b_a1b_throughput_tp1.txt](lfm25_8b_a1b_throughput_tp1.txt) · [lfm25_8b_a1b_throughput_tp2.txt](lfm25_8b_a1b_throughput_tp2.txt)
- [lfm_serve_latency_prefill.txt](lfm_serve_latency_prefill.txt)
