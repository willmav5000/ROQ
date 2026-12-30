# LiquidAI/LFM3-Omni-2B — ROQ Benchmark Report (`1×` & `2× AMD Radeon AI PRO R9700`)

Full head-to-head evaluation of **ROQ v4 (`ROQ-FT20..FT60` Zero-LUT Wave32 Algebraic Trellis + Two-Sided `FWHT-128`)** and **ROQ v3 (`ROQ-FP8M` / `ROQ-L4-NF4`)** against the **Official BF16 SafeTensors reference (`4.48 GB` total: `4.33 GB` backbone + vision + audio encoder + depth decoder, plus `0.15 GB` 24 kHz LiquidCodec)** on AMD RDNA 4 (`gfx1201`).

Every ROQ `.roq` container below is **100% self-contained** and bundles **all four modalities**:
- **Backbone**: 24-layer LFM3 (`16` ShortConv `K=7` + `6` SWA-256 + `2` Global Full Attention w/ zero-tail partial RoPE `0.5`, sandwich RMSNorms, per-head sigmoid attention output gate)
- **Vision & Native Temporal-2 Video**: 14-layer Hybrid Conv2d + Axial-RoPE GQA Vision Tower (`ROQ-FP8M`, `0.20 GB` VRAM)
- **Audio Input Encoder**: Pure C++20 Slaney 128-mel STFT + 3× stride-2 Conv2d downsampler + 17-layer LFM2 backbone (`ROQ-FP8M`, `0.12 GB` VRAM)
- **Speech Output**: 3-layer bidirectional MaskGIT `4+4+4` Depth Decoder + 8-layer LiquidCodec 24 kHz ISTFT WAV synthesizer (`0.24 GB` VRAM)

![LFM3-Omni-2B Size, KL Fidelity & Throughput Frontier](charts/lfm3_omni_2b_frontier.svg)

---

## 1. Exact Full-Vocabulary 5-Domain Held-Out Quality vs Official BF16

Evaluated over **5,110 held-out tokens** (`1,022` tokens × 5 domains: `Code`, `Math`, `Tools`, `Science`, `MMLU-Pro`) with exact full-128K-vocabulary softmax KL divergence and BF16 KV cache to isolate pure weight quantization fidelity.

| Tier | Disk Size (All 4 Modalities) | Compression vs BF16 | Backbone VRAM (`TP=1`) | Total VRAM (`TP=1`, All Modalities) | Mean PPL (`Ref = 9.0140`) | ΔPPL% | Mean KL vs BF16 | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official BF16 Ref** | `4.48 GB` | `1.00×` | `3.71 GiB` | `4.83 GB` | `9.0140` | `0.00%` | `0.00000` | `100.00%` | `100.00%` |
| **`ROQ-Max` (`ROQ-FP8M`)** | **`2.44 GB`** (`2.28 GiB`) | `1.84×` | `1.92 GiB` | `2.61 GB` | `9.2844` | `+3.00%` | **`0.02709`** | **`93.66%`** | **`99.88%`** |
| **`ROQ-v4-Pro` (`FT40..60`)** | **`1.66 GB`** (`1.54 GiB`) | **`2.70×`** | `1.11 GiB` | `1.75 GB` | **`9.2629`** | **`+2.76%`** | **`0.04154`** | **`92.80%`** | **`99.84%`** |
| **`ROQ-v4-Turbo` (`FT35..50`)** | **`1.50 GB`** (`1.40 GiB`) | **`2.99×`** | `0.94 GiB` | `1.56 GB` | `9.5302` | `+5.73%` | **`0.10463`** | **`88.73%`** | **`99.22%`** |
| **`ROQ-Turbo` (`L4-NF4`)** | `1.58 GB` (`1.47 GiB`) | `2.84×` | `0.99 GiB` | `1.62 GB` | `10.1055` | `+12.11%` | `0.31753` | `81.53%` | `96.61%` |
| **`ROQ-v4-Ultra` (`FT25..40`)** | **`1.32 GB`** (`1.23 GiB`) | **`3.39×`** | `0.74 GiB` | `1.35 GB` | `10.9497` | `+21.47%` | `0.32620` | `79.61%` | `96.89%` |
| **`ROQ-v4-Nano` (`FT20..35`)** | **`1.18 GB`** (`1.10 GiB`) | **`3.80×`** | `0.59 GiB` | `1.19 GB` | `14.6532` | `+62.56%` | `0.81821` | `68.38%` | `90.00%` |

> **Key takeaway**: **`ROQ-v4-Pro` (`1.66 GB`)** achieves **lower mean PPL (`9.2629` vs `9.2844`)** than 8-bit `ROQ-Max` (`2.44 GB`) at **32% smaller size** (`99.84%` Top-5 agreement with BF16, `Code +0.73%`, `Math +0.45%`, `MMLU-Pro -1.45%`). **`ROQ-v4-Turbo` (`1.50 GB`)** is smaller than 4-bit NF4 (`ROQ-Turbo`, `1.58 GB`) while delivering **`3.0×` lower KL (`0.1046` vs `0.3175`)** and `+7.2 pp` higher Top-1 agreement.

### Per-Domain Breakdown (`ROQ-v4-Pro · 1.66 GB`)

| Domain | Tokens | BF16 PPL | `ROQ-v4-Pro` PPL | ΔPPL% | KL vs BF16 | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 1,022 | `6.4236` | `6.4706` | `+0.73%` | `0.02744` | `95.40%` | `99.90%` |
| Math | 1,022 | `8.1014` | `8.1378` | `+0.45%` | `0.02921` | `94.62%` | `100.00%` |
| Tools | 1,022 | `9.4119` | `10.1464` | `+7.80%` | `0.05681` | `91.00%` | `99.80%` |
| Science | 1,022 | `10.7036` | `11.4097` | `+6.60%` | `0.04329` | `90.41%` | `99.90%` |
| MMLU-Pro | 1,022 | `11.3510` | `11.1865` | `-1.45%` | `0.05095` | `92.56%` | `99.61%` |

---

## 2. Throughput (`1×` & `2× R9700`), Warm `roq-serve` TTFT / Prefill, Batching & Live `1M` Context

### `roq-bench` Short-Prompt Prefill (~34 tok) & Raw `B=1` Decode

| Tier | Disk Size | `TP=1` Short Prefill | `TP=1` Decode (`B=1`) | `TP=2` Short Prefill | `TP=2` Decode (`B=1`) |
|---|---:|---:|---:|---:|---:|
| `ROQ-Max` (`FP8M`) | `2.44 GB` | `3,331.2 tok/s` | `266.5 tok/s` | `4,815.8 tok/s` | `344.9 tok/s` |
| `ROQ-v4-Pro` | `1.66 GB` | `4,584.7 tok/s` | `343.0 tok/s` | `5,246.6 tok/s` | `359.0 tok/s` |
| `ROQ-Turbo` (`NF4`) | `1.58 GB` | `3,620.9 tok/s` | `323.4 tok/s` | `4,811.1 tok/s` | `375.1 tok/s` |
| `ROQ-v4-Turbo` | `1.50 GB` | `4,823.2 tok/s` | `381.7 tok/s` | `5,466.0 tok/s` | `382.0 tok/s` |
| `ROQ-v4-Ultra` | `1.32 GB` | `4,988.0 tok/s` | `427.5 tok/s` | `5,694.2 tok/s` | `409.1 tok/s` |
| `ROQ-v4-Nano` | `1.18 GB` | `5,086.6 tok/s` | **`464.5 tok/s`** | `5,872.3 tok/s` | `421.8 tok/s` |

### Live OpenAI Server (`roq-serve`) Warm TTFT & Long-Prompt Prefill (`1K` / `4K` Tokens)

| Tier & Topology | Short TTFT (~23 tok) | `1K` Prefill (`1,191` tok) | `4K` Prefill (`4,703` tok) | `B=1` Decode |
|---|---:|---:|---:|---:|
| `ROQ-Max` (`TP=1`) | `16.8 ms` | `14,746.5 tok/s` (`80.8 ms`) | `13,919.9 tok/s` (`337.9 ms`) | `267.6 tok/s` |
| `ROQ-v4-Pro` (`TP=1`) | `11.0 ms` | `18,548.8 tok/s` (`64.2 ms`) | `16,208.5 tok/s` (`290.2 ms`) | `342.0 tok/s` |
| `ROQ-v4-Turbo` (`TP=1`) | `10.1 ms` | `19,712.4 tok/s` (`60.4 ms`) | `17,071.4 tok/s` (`275.5 ms`) | `380.5 tok/s` |
| `ROQ-v4-Ultra` (`TP=1`) | `9.5 ms` | `20,253.0 tok/s` (`58.8 ms`) | `17,601.7 tok/s` (`267.2 ms`) | `427.0 tok/s` |
| `ROQ-v4-Nano` (`TP=1`) | **`9.0 ms`** | `20,631.3 tok/s` (`57.7 ms`) | `17,913.1 tok/s` (`262.5 ms`) | **`464.8 tok/s`** |
| `ROQ-v4-Pro` (`TP=2`) | `9.9 ms` | `24,287.4 tok/s` (`49.0 ms`) | `22,847.0 tok/s` (`205.8 ms`) | `360.8 tok/s` |
| `ROQ-v4-Turbo` (`TP=2`) | **`9.0 ms`** | **`25,314.9 tok/s`** (`47.0 ms`) | **`23,595.1 tok/s`** (`199.3 ms`) | `382.5 tok/s` |

- **Continuous-Batched Decode (`TP=1`, `ROQ-v4-Nano`)**:
  - `B=1`: **`471.1 tok/s`** (`2.12 ms/step`)
  - `B=4`: `1,040.1 tok/s` (`260.0 tok/s/user`)
  - `B=8`: `1,691.2 tok/s` (`211.4 tok/s/user`)
  - `B=16`: `2,836.9 tok/s` (`177.3 tok/s/user`)
  - `B=32`: **`4,142.0 tok/s` aggregate** (`129.4 tok/s/user`, `7.73 ms/step`, 100% coherent across all 32 streams)
- **Live `1,048,576` (1M) Dynamic Context Verification (`TP=1`, `FP8` KV, 64-CU GQA-Grouped FlashDecoding)**:
  - Initial `16K` cap: `1.19 GB` VRAM
  - Growth to `262,144` (`cap=524,288`): `1.9 ms` grow, live decode **`79.4 tok/s`** (`12.59 ms/tok`)
  - Growth to `1,048,500` (`cap=1,048,576`): `7.9 ms` grow, live decode **`23.7 tok/s`** (`42.15 ms/tok`)

---

## 3. End-to-End Multimodal Verification (`roq-cli` & Live OpenAI `roq-serve`)

Verified live on `lfm3-omni-2b-v4-pro.roq` (`1.66 GB`, `1.75 GB` total VRAM):

| Modality | Test Case | Result |
|---|---|---|
| **Text / Math** | `17 * 23` & `19 * 21` (`TP=1` & `TP=2`) | **PASS** — Bit-for-bit match with BF16 (`391` and `399`) |
| **Vision OCR** | `image_url` / `--image` (`512×256` PNG with red border + `"ROQ 9700"`) | **PASS** — Exact `"ROQ 9700"` at `6,406 tok/s` multimodal prefill |
| **Native Video** | `--video` animated GIF (`"ONE"` → `"TWO"`, temporal-2 patchifier) | **PASS** — Correctly identified sequential `"ONE"` and `"TWO"` |
| **Speech Output** | `--audio-out` & OpenAI `modalities: ["text", "audio"]` | **PASS** — Synthesized 24 kHz PCM16 WAV (`2.00s–2.32s`, `3.5× real-time`) returned as base64 in `choices[0].message.audio` |
| **Audio Input ASR** | `--audio` & OpenAI `input_audio` (round-trip feeding generated WAV back in) | **PASS** — Transcribed spoken WAV (`"Ready on radion."` / `"Hello from AMD Radion."`) |
| **Clean Shutdown** | `SIGINT` (`Ctrl+C`) on `roq-serve` | **PASS** — Immediate clean VRAM release (`exit 0`) |

---

## Raw Logs
- [lfm3_omni_2b_kl_vs_bf16.txt](lfm3_omni_2b_kl_vs_bf16.txt)
- [lfm3_omni_2b_throughput_tp1.txt](lfm3_omni_2b_throughput_tp1.txt)
- [lfm3_omni_2b_throughput_tp2.txt](lfm3_omni_2b_throughput_tp2.txt)
- [lfm_serve_latency_prefill.txt](lfm_serve_latency_prefill.txt)
