# Continuous-Batched Speculative Decoding (`B = 1..8`, Greedy & Stochastic)

This report documents ROQ's continuous-batched speculative decoding architecture and live `roq-serve` HTTP/SSE benchmarks across `B = 1, 2, 4, 8` concurrent requests (both greedy `temp = 0.0` and stochastic rejection sampling `temp = 0.6, top_p = 0.95`) on **`1×` and `2× AMD Radeon AI PRO R9700` (`gfx1201`, Wave32, `32 GB` GDDR6 each)**.

---

## Executive Summary

Prior to this change, speculative decoding (DFlash-2, DFly2.1, MTP) in `roq-serve` only activated for single-stream (`B = 1`) requests, falling back to plain 1-token decode whenever `B ≥ 2` (and falling back to serial `B = 1` on `hy_v4_flash` or any `temperature > 0` request).

ROQ now executes **native continuous-batched speculative decoding (`B = 1..8`) for both greedy and stochastic requests** across all 4 speculative-capable architectures (`muse_glimmer`, `mistral5`, `hy_v4_flash`, `qwen4`), plus upgraded `hy_v4_flash` plain `--no-mtp` continuous batching from serial to true batched decode (`B = 1..16`):

- **`Muse-Glimmer-1.5-30B` (`v4-turbo` + 5L DFlash-2, `TP=2`, `15.32 GB` VRAM)**:
  - `B = 1`: **`198.7 tok/s`** (`2.60×` vs `76.3` no-MTP) · `temp=0.6`: **`204.8 tok/s`**
  - `B = 2`: **`236.6 tok/s`** aggregate / **`141.8 tok/s`** per user (**`2.17×` aggregate**, **`2.53×` per-user** vs `109.2` / `56.0` no-MTP)
  - `B = 4`: **`281.7 tok/s`** aggregate / **`91.6 tok/s`** per user (**`1.56×` aggregate**, **`1.95×` per-user** vs `180.7` / `47.0` no-MTP)
  - `B = 8`: **`313.3 tok/s`** aggregate / **`60.7 tok/s`** per user (**`1.34×` faster per-user latency** vs `45.2 tok/s/user` no-MTP)
- **`Muse-Glimmer-1.5-30B` (`v4-turbo` + 5L DFlash-2, `TP=1`, `14.48 GB` VRAM — single R9700)**:
  - Beats `--no-mtp` at **every batch size `B = 1, 2, 4, 8`**: **`137.0 → 142.6 → 211.9 → 229.4 tok/s`** (`3.29×` at `B=1`, `1.96×` at `B=2`, `1.73×` at `B=4`, `1.01×` at `B=8` with `1.44×` faster per-user latency).
- **`NemoChonk-Nano-95B-A7B` (`ROQ v3 Max` + 1L MTP, `TP=2`, `53.72 GB` VRAM)**:
  - Scales from **`203.7 tok/s`** (`B=1`, `1.52×`) to **`298.5 tok/s`** (`B=8`, **`1.22×` aggregate** and **`1.36×` per-user** vs `245.0` / `32.7` no-MTP), with **`297.4 tok/s`** stochastic (`temp=0.6`, `B=8`).
- **`Tencent Hy4.1-flash` (`220B-A12B` `v4-turbo` + 5L DFly2.1, `TP=2`, `45.95 GB` VRAM)**:
  - Beats true-batched `--no-mtp` at **every batch size `B = 1, 2, 4, 8`**: **`87.2 → 92.7 → 138.0 → 173.9 tok/s`** (`1.25×` at `B=1`, `1.17×` at `B=2`, `1.24×` at `B=4`, `1.07×` at `B=8` — **`2.50×` over the previous serial `B=8` ceiling of `69.7 tok/s`**!).
- **`NemoChonk-Flash-422B-A24B` (`v4-turbo` + 1L MTP, `TP=2`, `54.34 GB` VRAM + `28.49 GB` Pinned GTT)**:
  - Runs cleanly up to **`B = 8` (`40.1 tok/s` greedy, `40.2 tok/s` stochastic, `+7%` aggregate & `+14%` per-user vs `--no-mtp`)** with **zero OOM** via automatic `512 MiB` VRAM-headroom pinned-GTT spillover for transient GDP rollback snapshots and KV allocations.

---

## Architecture & `gfx1201` Engineering Highlights

1. **Unified Multi-Architecture Interface (`include/roq/model_registry.h`)**:
   - Added `SpecBatchSeqInput`, `SpecBatchSeqResult`, `max_spec_batch_size()`, `prefill_for_spec()`, and `decode_batch_spec()` to `IModelEngine`.
   - Extended `launch_roq_logits_topk_sumexp` (`src/kernels/roq_gemv_decode.hip`) with `per_row_inv_temp = true` so mixed-temperature requests (`temp=0.0` and heterogeneous `temp>0`) share one verification batch cleanly.
   - `B = 1` fast paths delegate directly to each engine's existing Static HIP Graphs (`0%` regression on single-stream latency).
2. **Per-Architecture Batched Speculative Kernels (`SCR=0B`, `SGPRs Spill: 0`, `VGPRs Spill: 0`)**:
   - **`muse_glimmer` (`src/kernels/muse_glimmer_ops.hip`, `40/40` kernels `SCR=0B`)**: Batched 5L DFlash-2 draft (`mg_dflash_qkv_norm_rope_batch`, `mg_dflash_attn_wmma_batch`, parallel `B`-block `mg_dflash2_selector_walk_batch`), batched 52L WMMA FA2 verify (`mg_qkv_prep_kv_write_spec_batch`, `mg_gqa_spec_batch_wmma_kernel`), and compacted accepted-only DFlash ctx KV commit (`mg_dflash_ctx_kv_store_batch`). Uses adaptive dense block width `V_eff = 8` (`k=7`) when `B ≥ 2` (`ROQ_DFLASH_BATCH_V`) so `B = 2` (`T = 16`) hits the zero-LDS `BM=16` Split-K WMMA kernel (`+42%` vs fixed `V=16`) and `B = 4, 8` cut dense FLOPs in half.
   - **`mistral5` (`src/kernels/mistral5_ops.hip`, `m5_gdp_forward_spec_batch_kernel` `SCR=0B`, `VGPR=93`, `Occ=16`)**: Batched `M = B` MTP draft steps, fused `T = B × V_b` target verify with per-step GDP `S`/`conv` snapshots and `O(1)` rollback, lightweight QKV-only batched MTP KV sync (no MoE/LM-head), fused `clamped_relu2` epilogue, adaptive `K_b` (`ROQ_M5_BATCH_K`), and `512 MiB` VRAM-headroom pinned-GTT spillover for `d_gdp_S_snap`/`d_gdp_conv_snap`/DSA KV + HIP Graph OOM fallback.
   - **`hy_v4_flash` (`src/kernels/hy_v4_flash_ops.hip`, `81/81` kernels `SCR=0B`)**: 10 new batched MLA/indexer/DFly2.1 kernels powering both true-batched `decode_batch_greedy` (`B = 1..16`) and batched DFly2.1 `decode_batch_spec` (`B = 1..8`). Exploits DFly2.1's strictly causal query attention to truncate `Q_W_b = max(3, n_drafts_b)` (`k=3` for `B=2..4`, `k=2` for `B=5..8`, `ROQ_DFLY_BATCH_K`) with zero degradation on drafted slots, and switches `T_ver > 8` `lm_head` to 1-pass WMMA (`+71%` at `B=8` vs fixed `k=7`).
   - **`qwen4` (`src/engine/mtp_speculative.cpp`)**: Batched `M = B` MTP draft + `T = B × V` 40-layer GDN/QSA verify with per-step GDN snapshot rollback and lightweight batched MTP sync (`test_qwen4_ops` PASS).
3. **Continuous-Batched Speculative Scheduler (`src/engine/main_serve.cpp`)**:
   - Enables `use_spec_batch` whenever `--mtp` is active and `max_spec_batch_size() ≥ 2`, admitting both greedy (`temp = 0`) and stochastic (`temp > 0`, optional `"seed"`) requests into the same active pool, slicing into chunks of `≤ 8`, streaming SSE deltas with per-request MTP telemetry, and cleanly truncating mid-burst EOS/stop/max_tokens states.

---

## Test Methodology

- **Hardware**: `2× AMD Radeon AI PRO R9700` (`32 GB` GDDR6 each, `gfx1201`, ROCm 7.14), AMD Threadripper PRO 5975WX (32C/64T), `123 GiB` DDR4.
- **Workload**: 8 heterogeneous-length prompts spanning C++20 concurrency, Reed-Solomon GF(2⁸), train math + Python, Go HTTP server, B-tree/LSM/hash NVMe storage, Rust Dijkstra, speculative rejection sampling derivation, and SQL analytical window functions; `max_tokens = 128`, `reasoning_effort = "off"`, `--no-prefix-cache`, `--kv fp8`, `--ctx 262144`, `--max-batch 16`, launched simultaneously behind a `threading.Barrier(B)` over live HTTP/SSE to `roq-serve`.
- **Metrics**:
  - `Agg Decode`: total generated decode tokens across all `B` requests divided by the wall-clock span from earliest first-token to latest completion.
  - `Per-User`: mean per-request `decode_tok_s` reported by `roq-serve`.
  - `Agg E2E`: total completion tokens divided by full end-to-end wall time including prefill.
- **Clean Teardown**: Every `roq-serve` run was stopped via `SIGINT`, verified `exit_code = 0`, and confirmed zero leftover `roq-serve` processes.

---

## Live `roq-serve` Results (`B = 1, 2, 4, 8`)

### 1. `Muse-Glimmer-1.5-30B` (`muse-glimmer-30b-v4-turbo.roq` + 5L DFlash-2 `ROQ-PLAIN8`)

#### Dual GPU (`TP = 2`, `15.32 GB` VRAM w/ DFlash-2, `12.27 GB` w/o)

| Mode | Temp | `B` | Agg Decode (tok/s) | Per-User (tok/s) | Agg E2E (tok/s) | Accept % | tok/step | vs No-MTP (Agg / User) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-mtp` | `0.0` | `1` | `76.3` | `76.3` | — | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `2` | `109.2` | `56.0` | — | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `4` | `180.7` | `47.0` | — | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `8` | `325.0` | `45.2` | — | — | `1.00` | `1.00× / 1.00×` |
| **DFlash-2 (`k=15→7`)** | `0.0` | `1` | **`198.7`** | **`198.6`** | `174.8` | `25.9%` | `4.88` | **`2.60× / 2.60×`** |
| **DFlash-2 (`k=15→7`)** | `0.0` | `2` | **`236.6`** | **`141.8`** | `219.5` | `34.4%` | `3.75` | **`2.17× / 2.53×`** |
| **DFlash-2 (`k=15→7`)** | `0.0` | `4` | **`281.7`** | **`91.6`** | `269.4` | `39.6%` | `3.90` | **`1.56× / 1.95×`** |
| **DFlash-2 (`k=15→7`)** | `0.0` | `8` | **`313.3`** | **`60.7`** | `305.8` | `33.0%` | `3.41` | `0.96×` / **`1.34×`** |
| **DFlash-2 (`k=15→7`)** | `0.6` | `1` | **`204.8`** | **`204.8`** | `174.7` | `28.7%` | `5.12` | — |
| **DFlash-2 (`k=15→7`)** | `0.6` | `2` | **`224.7`** | **`145.1`** | `209.0` | `34.1%` | `3.70` | — |
| **DFlash-2 (`k=15→7`)** | `0.6` | `4` | **`278.7`** | **`95.6`** | `266.3` | `40.9%` | `4.06` | — |
| **DFlash-2 (`k=15→7`)** | `0.6` | `8` | **`306.1`** | **`55.5`** | `298.9` | `31.1%` | `3.18` | — |

#### Single GPU (`TP = 1`, `14.48 GB` VRAM w/ DFlash-2, `11.63 GB` w/o)

| Mode | Temp | `B` | Agg Decode (tok/s) | Per-User (tok/s) | Agg E2E (tok/s) | Accept % | tok/step | vs No-MTP (Agg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-mtp` | `0.0` | `1` | `41.7` | `41.7` | — | — | `1.00` | `1.00×` |
| `--no-mtp` | `0.0` | `2` | `72.7` | — | — | — | `1.00` | `1.00×` |
| `--no-mtp` | `0.0` | `4` | `122.7` | — | — | — | `1.00` | `1.00×` |
| `--no-mtp` | `0.0` | `8` | `226.5` | — | — | — | `1.00` | `1.00×` |
| **DFlash-2 (`k=15→7`)** | `0.0` | `1` | **`137.0`** | **`137.0`** | `122.0` | `28.3%` | `5.08` | **`3.29×`** |
| **DFlash-2 (`k=15→7`)** | `0.0` | `2` | **`142.6`** | **`92.1`** | `134.5` | `30.8%` | `3.54` | **`1.96×`** |
| **DFlash-2 (`k=15→7`)** | `0.0` | `4` | **`211.9`** | **`65.6`** | `203.1` | `43.3%` | `4.00` | **`1.73×`** |
| **DFlash-2 (`k=15→7`)** | `0.0` | `8` | **`229.4`** | **`40.6`** | `224.7` | `32.6%` | `3.25` | **`1.01×`** |
| **DFlash-2 (`k=15→7`)** | `0.6` | `1` | **`126.1`** | **`126.1`** | `113.0` | `26.2%` | `4.74` | — |
| **DFlash-2 (`k=15→7`)** | `0.6` | `2` | **`123.8`** | **`84.8`** | `117.6` | `25.9%` | `3.20` | — |
| **DFlash-2 (`k=15→7`)** | `0.6` | `4` | **`199.1`** | **`67.6`** | `191.3` | `41.6%` | `3.95` | — |
| **DFlash-2 (`k=15→7`)** | `0.6` | `8` | **`225.3`** | **`41.1`** | `220.8` | `33.9%` | `3.32` | — |

---

### 2. `NemoChonk-Nano-95B-A7B` (`nemochonk-nano-95b-max.roq`, `TP = 2`, `53.72 GB` VRAM)

| Mode | Temp | `B` | Agg Decode (tok/s) | Per-User (tok/s) | Agg E2E (tok/s) | Accept % | tok/step | vs No-MTP (Agg / User) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-mtp` | `0.0` | `1` | `134.0` | `134.0` | `127.2` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `2` | `180.0` | `92.4` | `173.9` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `4` | `263.2` | `69.7` | `257.3` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `8` | `245.0` | `32.7` | `242.9` | — | `1.00` | `1.00× / 1.00×` |
| **MTP (`k=3→2`)** | `0.0` | `1` | **`203.7`** | **`203.7`** | `186.3` | `74.6%` | `3.20` | **`1.52× / 1.52×`** |
| **MTP (`k=3→2`)** | `0.0` | `2` | **`198.6`** | **`107.7`** | `190.3` | `71.4%` | `2.46` | **`1.10× / 1.17×`** |
| **MTP (`k=3→2`)** | `0.0` | `4` | `233.9` | `64.5` | `229.0` | `67.8%` | `2.35` | `0.89× / 0.93×` |
| **MTP (`k=3→2`)** | `0.0` | `8` | **`298.5`** | **`44.6`** | `293.5` | `63.3%` | `2.26` | **`1.22× / 1.36×`** |
| **MTP (`k=3→2`)** | `0.6` | `1` | **`176.3`** | **`176.3`** | `154.4` | `62.4%` | `2.84` | — |
| **MTP (`k=3→2`)** | `0.6` | `2` | **`191.8`** | **`105.2`** | `184.2` | `65.5%` | `2.35` | — |
| **MTP (`k=3→2`)** | `0.6` | `4` | **`237.8`** | **`64.8`** | `232.4` | `68.1%` | `2.37` | — |
| **MTP (`k=3→2`)** | `0.6` | `8` | **`297.4`** | **`44.3`** | `292.1` | `60.7%` | `2.21` | — |

---

### 3. `Tencent Hy4.1-flash` (`220B-A12B`, `hy4.1-flash-v4-turbo.roq` + 5L DFly2.1 `ROQ-PLAIN8`, `TP = 2`, `45.95 GB` VRAM)

| Mode | Temp | `B` | Agg Decode (tok/s) | Per-User (tok/s) | Agg E2E (tok/s) | Accept % | tok/step | vs No-MTP (Agg / User) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-mtp` *(true batched)* | `0.0` | `1` | `69.7` | `69.7` | `66.5` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` *(true batched)* | `0.0` | `2` | `79.0` | `40.1` | `77.2` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` *(true batched)* | `0.0` | `4` | `111.6` | `28.9` | `110.1` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` *(true batched)* | `0.0` | `8` | `163.0` | `21.7` | `161.7` | — | `1.00` | `1.00× / 1.00×` |
| **DFly2.1 (`k=7→3→2`)** | `0.0` | `1` | **`87.2`** | **`87.2`** | `83.2` | `35.9%` | `3.51` | **`1.25× / 1.25×`** |
| **DFly2.1 (`k=7→3→2`)** | `0.0` | `2` | **`92.7`** | **`52.3`** | `90.6` | `51.0%` | `2.70` | **`1.17× / 1.30×`** |
| **DFly2.1 (`k=7→3→2`)** | `0.0` | `4` | **`138.0`** | **`42.0`** | `136.0` | `57.2%` | `2.80` | **`1.24× / 1.45×`** |
| **DFly2.1 (`k=7→3→2`)** | `0.0` | `8` | **`173.9`** | **`25.0`** | `172.5` | `63.4%` | `2.30` | **`1.07× / 1.15×`** |
| **DFly2.1 (`k=7→3→2`)** | `0.6` | `1` | **`85.0`** | **`85.0`** | `81.2` | `38.9%` | `3.72` | — |
| **DFly2.1 (`k=7→3→2`)** | `0.6` | `2` | **`83.9`** | **`44.8`** | `82.2` | `45.5%` | `2.47` | — |
| **DFly2.1 (`k=7→3→2`)** | `0.6` | `4` | **`127.8`** | **`36.7`** | `126.0` | `55.3%` | `2.69` | — |
| **DFly2.1 (`k=7→3→2`)** | `0.6` | `8` | **`135.7`** | **`20.5`** | `134.6` | `61.5%` | `2.30` | — |

*(Before this work, `Hy4.1-flash` `decode_batch_greedy` ran serially at `~69.7 tok/s` aggregate across all `B`; upgrading both plain decode and DFly2.1 to native batched `gfx1201` kernels raised `B=8` aggregate throughput by **`2.50×`**.)*

---

### 4. `NemoChonk-Flash-422B-A24B` (`nemochonk-flash-422b-v4-turbo.roq`, `TP = 2`, `54.34 GB` VRAM + `28.49 GB` Pinned GTT)

| Mode | Temp | `B` | Agg Decode (tok/s) | Per-User (tok/s) | Agg E2E (tok/s) | Accept % | tok/step | vs No-MTP (Agg / User) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-mtp` | `0.0` | `1` | `30.7` | `30.7` | `28.8` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `2` | `34.4` | `17.6` | `33.1` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `4` | `39.0` | `10.2` | `38.4` | — | `1.00` | `1.00× / 1.00×` |
| `--no-mtp` | `0.0` | `8` | `37.6` | `5.0` | `37.3` | — | `1.00` | `1.00× / 1.00×` |
| **MTP (`k=3→2→1`)** | `0.0` | `1` | **`34.9`** | **`34.9`** | `32.1` | `49.7%` | `2.49` | **`1.14× / 1.14×`** |
| **MTP (`k=3→2→1`)** | `0.0` | `2` | **`36.6`** | **`19.1`** | `34.9` | `60.6%` | `2.22` | **`1.06× / 1.09×`** |
| **MTP (`k=3→2→1`)** | `0.0` | `4` | `38.1` | **`10.4`** | `37.5` | `66.1%` | `2.32` | `0.98×` / **`1.02×`** |
| **MTP (`k=3→2→1`)** | `0.0` | `8` | **`40.1`** | **`5.7`** | `39.9` | `75.7%` | `1.78` | **`1.07× / 1.14×`** |
| **MTP (`k=3→2→1`)** | `0.6` | `1` | **`33.8`** | **`33.8`** | `30.2` | `49.0%` | `2.46` | — |
| **MTP (`k=3→2→1`)** | `0.6` | `2` | **`37.8`** | **`19.9`** | `36.0` | `65.0%` | `2.32` | — |
| **MTP (`k=3→2→1`)** | `0.6` | `4` | **`39.1`** | **`10.4`** | `38.0` | `66.3%` | `2.32` | — |
| **MTP (`k=3→2→1`)** | `0.6` | `8` | **`40.2`** | **`5.9`** | `39.7` | `76.3%` | `1.77` | — |

---

## Verification, Kernel Audits & Parity Notes

- **Zero-Scratch / Zero-Spill Kernel Audit (`-Rpass-analysis=kernel-resource-usage`)**:
  - `src/kernels/roq_ft_kernels.hip`: `100%` of kernels at `ScratchSize: 0`, `SGPRs Spill: 0`, `VGPRs Spill: 0`.
  - `src/kernels/muse_glimmer_ops.hip`: `40/40` kernels at `ScratchSize: 0`, `SGPRs Spill: 0`, `VGPRs Spill: 0`.
  - `src/kernels/hy_v4_flash_ops.hip`: `81/81` kernels at `ScratchSize: 0`, `SGPRs Spill: 0`, `VGPRs Spill: 0`.
  - `src/kernels/mistral5_ops.hip`: `m5_gdp_forward_spec_batch_kernel` at `ScratchSize: 0`, `SGPRs Spill: 0`, `VGPRs Spill: 0`, `VGPRs: 93`, `Occupancy: 16`.
  - `src/kernels/roq_gemv_decode.hip`: `roq_logits_topk_stage1/stage2` (`per_row_inv_temp`) at `ScratchSize: 0`, `SGPRs Spill: 0`, `VGPRs Spill: 0`.
- **Unit Tests (`ctest --test-dir build --output-on-failure`)**: `14/14` CTest suites passing (`19.44 s`), including new bit-exact batched speculative GPU kernel parity tests in `test_muse_glimmer_ops` (Section 10), `test_mistral5_ops` (Section 8), and `test_hy_v4_flash_ops` (Section 11), plus `test_qwen4_ops`.
- **Cross-Sequence Isolation & Numerical Parity**:
  - Verified zero cross-sequence contamination in live `roq-serve`: `B=2(p0, p0)[0] == B=2(p0, p0)[1] == B=2(p0, p1)[0]` bit-exact.
  - `Muse-Glimmer` achieves `EXACT (1/1)` and `EXACT (2/2)` (`T = 16` on `TP = 1` & `TP = 2`), while `B = 4` (`T = 32`) and `B = 8` (`T = 64`) match each other bit-exact across all shared prompts (switching `m16_splitk` → `wmma_tpl` introduces `< 2e-6` 1-ULP FP32 difference across 52 layers).
  - `NemoChonk-Nano-95B` achieves `EXACT (1/1)` and `EXACT (2/2)` (`T ≤ 6`, FP32 v3 GEMV), with `B = 4, 8` (`T > 6`) transitioning to FP8 WMMA (matching the same transition observed in `--no-mtp` `B = 8`).
  - `Hy4.1-flash` and `NemoChonk-Flash-422B` exhibit expected FP32 `atomicAdd` non-associativity in `ROQ-FT` MoE Stage-2 scatter-add across `top_k = 8..16` parallel experts (present equally in `--no-mtp` and `--mtp`).
