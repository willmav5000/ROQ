# `meta-models/Muse-Glimmer-1.5-30B` — Native DFlash-2 Block-16 Speculative Decoding Report (`1× & 2× AMD Radeon AI PRO R9700`)

Complete evaluation of native **5-layer DFlash-2 Block-16 (`k = 15`) Speculative Decoding** for **`meta-models/Muse-Glimmer-1.5-30B`** (`muse_glimmer`) in ROQ, using Meta's official DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-assistant`) on **`1×` and `2× AMD Radeon AI PRO R9700` (`32 GB` GDDR6, RDNA 4 `gfx1201`, Wave32)**.

> **Headline (`muse-glimmer-30b-v4-turbo.roq`, `12.49 GB` w/ 50L ViT-G/14 + `ROQ-PLAIN8` DFlash-2)**:
> - **Up to `5.0×` speedup on `TP=2` (`383.0 tok/s` Math, `369.7 tok/s` JSON+Primes, `579.2 tok/s` peak pure JSON) and `6.7×` speedup on `TP=1` (`283.7 tok/s` Math, `238.5 tok/s` JSON+Primes, `399.8 tok/s` peak pure JSON)** vs plain `--no-mtp` decode (`74.8–76.4 tok/s` `TP=2`, `41.9–42.1 tok/s` `TP=1`).
> - **Exact Lossless Output**: Verified **bit-exact** token parity between eager (`ROQ_GRAPH=0`) and Static HIP Graph (`ROQ_GRAPH=1`) execution (`643/643` characters identical), exact greedy verification against plain `--no-mtp`, and mathematically lossless speculative rejection sampling for stochastic decoding (`temperature > 0`, up to **`373.8 tok/s`** live in multi-turn `roq-serve`).
> - **Instant Runtime Attach & Exact BF16 Draft Fidelity**: `ROQ-PLAIN8` on-the-fly SafeTensors attachment loads in **`4.3 s`**, adds only **`+3.28 GB` VRAM (`TP=2`) / `+3.06 GB` (`TP=1`)** (`2.45 GB` smaller and `16%` faster than `BF16`), and matches `BF16` drafter acceptance **to the exact single token**.
> - **Zero-Spill `gfx1201` Kernels**: Every new and modified kernel across `muse_glimmer_ops.hip`, `roq_ft_kernels.hip`, `roq_gemv_decode.hip`, and `p2p_allreduce.hip` compiles with `ScratchSize [bytes/lane]: 0`, `SGPRs Spill: 0`, `VGPRs Spill: 0`.

---

## 1. Architecture & AMD RDNA 4 (`gfx1201`) Optimizations

1. **Official Meta DFlash-2 Drafter Integration (`5L`, `block_size = 16`, `k = 15`)**:
   - Captures target auxiliary hidden states immediately after 0-indexed layers `{1, 13, 25, 37, 49}` during both prefill and `T = 16` verification, column-splits the `fc` projection (`16,640`/GPU on `TP=2`), and fuses 5-layer context KV projection into a contiguous 4096-slot per-sequence BF16 KV ring (`launch_mg_dflash_ctx_kv_store`, Qwen3 `k_norm` + NeoX RoPE).
   - Executes 5 non-causal sliding-window (`W = 2048`) drafter layers using BF16→FP32 WMMA attention over ring context + 16 query slots (`launch_mg_dflash_attn_wmma`), grouped dynamic depthwise convolution (`taps = 2, group = 16, block = 16`, `launch_mg_dflash_grouped_conv`), and exact BF16 `kernel_projection` and `candidate_selector`.
   - Single-launch 512-thread (16-wave) rank-256 15-step sequential `candidate_selector` walk (`launch_mg_dflash2_selector_walk`) over exact 2-stage descending Top-16 logits (`launch_mg_logits_topk16`, zero `expf`), supporting both greedy and stochastic `realized_scores`.
2. **Zero-LDS, Barrier-Free `BM = 16` Split-K WMMA (`M = 5..16`)**:
   - `roq_ft_gemm_wmma_m16_direct_kernel` + `roq_ft_gemm_wmma_m16_splitk_s1_kernel` (`0 B` LDS, `50–54` VGPRs) + `roq_ft_gemm_wmma_m16_splitk_s2_kernel` (`0 B` LDS, `21` VGPRs) in `src/kernels/roq_ft_kernels.hip` with pre-allocated `16 MB` (`4M` int32) scratch for HIP Graph safety.
   - Barrier-free intra-block Split-K=4 `bf16_linear_wmma_m16_kernel` (`BM=16, BN=16`, `SCR=0B`) in `src/kernels/roq_gemv_decode.hip` accelerating BF16 `kernel_projection` and `sel_hidden_proj`.
   - Single-card `M = 16` microbench: `ROQ-PLAIN8` `BM=16` Split-K WMMA reaches **`533–867 GB/s`** (all 5 DFlash layers linear projections = **`1.81 ms`** total); `ROQ-FT30` target verification runs at **`776 tok/s`** (`20.63 ms` for all 52 layers × 16 tokens on `TP=2`).
3. **Coherent `16-CU` `T = 16` Direct-VRAM P2P AllReduce (`SCR=0B`)**:
   - Replaced single-CU multi-token AllReduce with 64-CU `p2p_large_push_bf16_kernel` + `p2p_large_sync_kernel` + 16-CU 1-pass register-cached `p2p_large_mg_postnorm_prenorm_kernel` (single `SCOPE_SYSTEM` coherent read per element, zero stale-L0 divergence) and eliminated a pre-existing `80 B` scratch spill in the `T = 1` path (`SCR=0B`).
4. **Three Static HIP Graphs + `O(1)` KV Rollback**:
   - Separate Static HIP Graphs for `dflash_draft_graph_exec_` (`T=16`), `dflash_verify_graph_exec_` (`T=16`, greedy), and `dflash_verify_sample_graph_exec_` (`T=16`, stochastic Top-64), using dynamic `d_pos_ptr` in `mg_gqa_prefill_wmma_kernel` so `T = 16` target verification runs 100% graphed with zero host syncs.
   - Preserves full dynamic `16K → 1,048,576` (1M) KV cache growth (`is_mtp_synced`, `best_reusable_prefix`, `truncate_to`).

---

## 2. Live Benchmark Results (`TP=2` & `TP=1`, `muse-glimmer-30b-v4-turbo.roq`)

Tested on **`muse-glimmer-30b-v4-turbo.roq`** (`12.49 GB` on disk with bundled 50L ViT-G/14) + `/mnt/models/Muse-Glimmer-1.5-30B-assistant` (`ROQ-PLAIN8` runtime attach). Total VRAM: **`15.32 GB` (`TP=2`)** / **`14.69 GB` (`TP=1`)** vs `12.27 GB` / `11.63 GB` plain `--no-mtp`.

### A. Greedy Decoding (`temperature = 0.0`, 512 tokens per prompt)

| Workload | `TP=2` Plain (`--no-mtp`) | `TP=2` DFlash-2 (`--mtp 15`) | `TP=2` Mean `tok/step` (`Accept%`) | `TP=2` Speedup | `TP=1` Plain (`--no-mtp`) | `TP=1` DFlash-2 (`--mtp 15`) | `TP=1` Mean `tok/step` (`Accept%`) | `TP=1` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Math Proof** (`n² + 3n + 1 ≡ 0 mod 5`) | `76.4 tok/s` | **`383.0 tok/s`** | `10.24` (`64.3%`) | **`5.01×`** | `42.1 tok/s` | **`283.7 tok/s`** | `10.89` (`66.1%`) | **`6.74×`** |
| **JSON + Primes** (`490` / `426` tok) | `76.0 tok/s` | **`369.7 tok/s`** | `9.98` (`59.9%`) | **`4.86×`** | `42.0 tok/s` | **`238.5 tok/s`** | `9.24` (`54.9%`) | **`5.68×`** |
| **Pure Structured JSON** (`256` tok, peak) | `76.4 tok/s` | **`579.2 tok/s`** | `16.00` (`100.0%`) | **`7.58×`** | `42.1 tok/s` | **`399.8 tok/s`** | `16.00` (`100.0%`) | **`9.50×`** |
| **Go WebSocket Chat Server** (`512` tok) | `74.8 tok/s` | **`181.9 tok/s`** | `4.79` (`25.5%`) | **`2.43×`** | `41.9 tok/s` | **`172.3 tok/s`** | `6.65` (`38.9%`) | **`4.11×`** |
| **Technical Prose** (`512` tok) | `76.3 tok/s` | **`109.2 tok/s`** | `2.86` (`12.6%`) | **`1.43×`** | `42.0 tok/s` | **`64.4 tok/s`** | `2.49` (`10.1%`) | **`1.53×`** |

### B. Stochastic Lossless Speculative Rejection Sampling (`temperature = 0.7`, Math, 256 tokens)

| Configuration | Decode Speed | Mean `tok/step` (`Accept%`) | Speedup vs Plain |
|---|---:|---:|---:|
| **`TP=2` (`2× R9700`)** | **`349.7 tok/s`** | `9.14` (`56.2%`) | **`4.58×`** |
| **`TP=1` (`1× R9700`)** | **`160.8 tok/s`** | `6.10` (`34.0%`) | **`3.82×`** |

### C. Live Pre-Warmed `roq-serve` (`scripts/run-roq-muse-glimmer-30b.sh`, `TP=2`, `max_ctx = 1,048,576`, `15.32 GB` VRAM)

- **Startup Pre-Warm**: Greedy + Stochastic + DFlash-2 MTP Static HIP Graphs captured in **`345.0 ms`**.
- **Turn 1 (`temp = 0.0`, Math, 256 tok)**: Prefill **`2,001.5 tok/s`**, Decode **`230.7 tok/s`** (`5.82 tok/step`, `32.8%`).
- **Turn 2 (Multi-Turn Follow-Up, `76.2%` Prefix KV Cache Hit `170/223`, `temp = 0.6`, 237 tok)**: **`TTFT = 44.9 ms`**, Decode **`373.8 tok/s`** (`9.44 tok/step`, `56.3%`).
- **Clean Shutdown**: `SIGINT` exited with `exit_code = 0`, `[roq-serve] Unloaded cleanly.`, `0` leftover `roq-serve` processes.

---

## 3. Per-Step Latency Profile (`ROQ_DFLASH_PROFILE=1`)

| Topology | Draft (`5L` + Selector) | Verify (`52L` Target, `T=16`) | Commit + Ring Sync | **Total Step Time** | **Target Verify Throughput** |
|---|---:|---:|---:|---:|---:|
| **`TP=2` (`2× R9700`)** | `5.08 ms` | `20.63 ms` | `0.33 ms` | **`26.04 ms`** | **`776 tok/s`** |
| **`TP=1` (`1× R9700`)** | `7.55 ms` | `30.26 ms` | `0.58 ms` | **`38.39 ms`** | **`529 tok/s`** |

---

## 4. Empirical A/B Verification of Meta DFlash-2 Conventions & Drafter Codec

| Experiment | Setting A | Setting B | Verified Winner & Finding |
|---|---|---|---|
| **Drafter Codec (On-the-Fly Attach)** | `ROQ-PLAIN8` (`4.3 s` load, `+3.28 GB`, `15.32 GB` total) | `BF16` (`+5.73 GB`, `17.77 GB`) vs uncalibrated `ROQ-FT40` (`193 s` load, `4.65 tok/step`) | **`ROQ-PLAIN8` (default)**: Matches `BF16` acceptance **to the exact single token** (`188/1005` Python, `230/383` short prompt), saves **`2.45 GB` VRAM**, and runs **`16%` faster** than `BF16`. |
| **Input Embeddings (`embed_tokens`)** | Raw unnormalized (`ROQ_DFLASH_NORM_EMBED=0`) | RMSNorm-scaled (`ROQ_DFLASH_NORM_EMBED=1`) | **Raw (`=0`)**: Outperformed normed (`3.76` vs `3.24 tok/step` on Python), matching upstream Meta DFlash-2. |
| **Unary `lm_head` Logits** | Unscaled, no softcap (`ROQ_DFLASH_SOFTCAP=0`) | Softcapped (`ROQ_DFLASH_SOFTCAP=1`) | **Un-softcapped (`=0`)**: Softcapping collapsed acceptance (`9.85 → 3.94 tok/step`). |
| **Static HIP Graph Parity** | Eager (`ROQ_GRAPH=0`) | Graphed (`ROQ_GRAPH=1`) | **Bit-exact match (`643/643` chars identical)**. |

---

## 5. Verification Summary (`SCR=0B` & CTest)

- **`-Rpass-analysis=kernel-resource-usage` (`gfx1201`)**: `0 B` scratch and `0` SGPR/VGPR spills across all kernels in `src/kernels/muse_glimmer_ops.hip`, `src/kernels/p2p_allreduce.hip`, `src/kernels/roq_ft_kernels.hip`, and `src/kernels/roq_gemv_decode.hip`.
- **Unit Tests (`ctest --test-dir build --output-on-failure`)**: **`13/13` suites PASSED** (`17.0 s`), including 5 new DFlash-2 GPU unit tests in `tests/test_muse_glimmer_ops.hip` (`19/19` checks) and `test_ft_codecs` (`wmma = 0.999971`, `acc = 0.999971`).

---

## 6. Reproduction Commands

```bash
# Live OpenAI server with auto-discovered DFlash-2 drafter (TP=2, 1M context, k=15)
./scripts/run-roq-muse-glimmer-30b.sh v4-turbo 1m tp2

# Single-GPU (1x R9700) with explicit drafter directory
./build/roq-cli \
  --model /mnt/models/roq/muse-glimmer-30b-v4-turbo.roq \
  --tokenizer /mnt/models/Muse-Glimmer-1.5-30B \
  --draft-from /mnt/models/Muse-Glimmer-1.5-30B-assistant \
  --tp 1 --ctx 1048576 --mtp 15 --temp 0.0 --max-tokens 512 \
  --prompt "Prove that there are no integers n such that n^2 + 3n + 1 is divisible by 5."
```
