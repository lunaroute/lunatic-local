# Muse Glimmer 1.5 `sm_121a` (`NVIDIA GB10`) Final `4K`–`64K` Prefill Overtake & Paged Multi-Slot Batched `DFlash-2` Concurrency (`C = 2..64`) — Phase 3 Design

## 1. Intent & Complete GB10 Scoreboard Goal

After Round 4 (`32K`–`1M` decode attention), Phase 1 (`50`-layer Tensor-Core CUDA multimodal vision across HF & GGUF + all 5 HTTP surfaces), and Phase 2 (`W4A4` + `BF16` prefill + `QMMA.MXFP8.16832` FA3 overtaking all public 1× DGX Spark engines at `128K` `2,662–2,703 tok/s` and `256K` `1,912 tok/s`), only two gaps remain against any public **1× NVIDIA DGX Spark (`GB10`)** benchmark:

1. **Short/Medium Cold Prefill (`4K`–`64K`):** Phase 2 reached `4,329 tok/s` @ `4K`, `3,767 tok/s` @ `32K`, and `3,305 tok/s` @ `64K` (`1.5%–13%` shy of `TensorFold`'s `4,996 / 3,940 / 3,355 tok/s`), with `nsys` showing two clear remaining bottlenecks:
   - `FP32` intra-prefill residual `d_h` (`436 MB/layer` = `181.5 GB` DRAM traffic at `32K`, saturating `232 GB/s` LPDDR5x for `~780 ms`);
   - `8`-token/CTA (`128`-query) `gl_attn_prefill_mxfp8_sm120` (`16.5 KiB` SMEM) + unvectorized `BF16` `gl_qk_norm_rope_kv`.
2. **Multi-Stream Batched Concurrency (`--slots 2..64`, `C = 2..64`):** `GlimmerCuda` currently hardcodes `num_slots() = 1`, whereas public multi-stream GB10 benchmarks report `153.9 tok/s` @ `C = 4` (`TensorFold` prose), `170.8–193.0 tok/s` @ `C = 4` (`PlusTen-AI`), `300.0 tok/s` @ `C = 8` (`SGLang` coding), and `1,128 / 515 tok/s` @ `C = 32` & `1,273 / 763 tok/s` @ `C = 64` (`vLLM 0.36 Opt5a` code / prose). Meanwhile, `lunatic-local`'s measured `M = 128..512` 52-layer target pass (`94.8 ms` @ `M = 128`, `106.1 ms` @ `M = 256`, `137.7 ms` @ `M = 512`) is **`24%` faster than `vLLM`'s `180.5 ms` `C32/M512` GPU step** with higher `DFlash-2` Viterbi acceptance!

Phase 3 closes both gaps so `lunatic-local` leads **every** public 1× DGX Spark benchmark category simultaneously.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Complete `4K`–`256K` Cold Prefill Overtake (`Sm::Sm121a`, `m >= 128`):**
   - Switch intra-prefill residual `d_h` from `FP32` to `BF16` (`-90.8 GB` DRAM at `32K`), vectorize `BF16` `gl_qk_norm_rope_kv`, harden `clamp_mxfp8_shadow` (`mxfp8_swa_valid_pos = 0` on backward rewinds), and test `16`-token/CTA (`256`-query) `MXFP8` FA3 (`gl_attn_prefill_mxfp8_q256_sm120`, keeping whichever wins live `sparky1` A/B across `4K`–`128K`), targeting **`> 4,700–5,000+ tok/s` @ `4K`**, **`> 3,950+ tok/s` @ `32K`**, **`> 3,450+ tok/s` @ `64K`**, and **`> 2,850+ tok/s` @ `128K`**.
2. **Paged 13-Layer Global KV Pool (`PAGE_SIZE = 256`) + Multi-Slot Batched Decode & Batched `DFlash-2` (`--slots 2..64`, `T = 0` & `T > 0`):**
   - Support `--slots 1..=64` on `GlimmerCuda` (`TP = 1`), keeping `--slots 1` (and single-request `q_len == 1` traffic!) on the untouched zero-overhead `C = 1` 32-node tree + `BurstEdit` + `PrefixSlot` + lazy CUDA vision fast path.
   - For `n_slots >= 2`, allocate per-slot fixed `SWA-2048` `FP16` rings (`2,112` entries = `80.4 MiB/slot`) + a **shared Paged 13-Layer Global KV Pool (`256` tokens/page, `FP16` default or `--kv-q8`, scaling up to `5M–10M+` Global KV tokens on 128 GB GB10)** + paged/per-slot `DFlash-2` 5-layer draft KV & 4-token conv states.
   - Implement `reset_seq_slot`, `prefill_ragged_slots`, `step_batched_slots` (`M = B` plain batched greedy & GPU-sampled decode), and **`step_batched_spec_slots_ex` (batched `DFlash-2` Viterbi draft + batched `M = B * W` target verify for BOTH `T = 0` greedy AND `T > 0` Leviathan/Chen rejection-sampled streams!)**, wired into `crates/serve/src/lib.rs`, `crates/cli/src/main.rs`, `crates/cli/src/catalog.rs`, and `crates/cli/src/probe.rs`.
   - Overtake public multi-stream GB10 benchmarks across `C = 2, 4, 8, 16, 32, 64` on both Code and Prose (`> 180 tok/s` @ `C=2`, `> 340 / 170 tok/s` @ `C=4`, `> 600 / 280 tok/s` @ `C=8`, `> 1,150 / 550 tok/s` @ `C=32`, `> 1,300 / 800 tok/s` @ `C=64`).

### Non-Goals
- Multi-GPU `TP > 1` multi-slot Glimmer batching (DGX Spark has a single `GB10` GPU, `TP = 1`).
- `.metal` and `.comp` shaders remain untouched.

### Anti-Goals
- **Zero `C = 1` regression:** `--slots 1` (default) must allocate zero multi-slot page tables and preserve `100%` of Round 4 + Phase 1 + Phase 2 `C = 1` text, long-context, `BurstEdit`, decisions, and multimodal vision performance.
- **Zero cross-slot leakage & zero spills:** Slot `A` must never observe Slot `B`'s SWA or Global KV tokens; `0` `ptxas` stack/register spills across all `.cu` files on `sm_121a`; 3-arch `sm_120a,sm_86,sm_121a` compile clean; zero external CUDA libs.

---

## 3. Approaches Considered

1. **Approach A (Selected) — Dual-Mode `GlimmerCuda` (`n_slots == 1` Contiguous Fast-Path + `n_slots >= 2` Paged-Global / Ring-SWA Multi-Slot Engine with Batched `[B * W]` `DFlash-2` Draft & Target Verify + `BF16` `d_h` Prefill):**
   - Preserves every single `C = 1` optimization (CUDA Graphs, 32/64-node tree, `PrefixSlot`s, `/v1/decisions`, multimodal vision) untouched when `n_slots == 1` (and when `q_len == 1` on `slot 0` if idle!), while giving `n_slots >= 2` a dynamic `256`-token paged Global KV pool (`up to 5M–10M+ tokens`) and single-GEMM-wave `[B * W, ...]` batched `DFlash-2` proposal + target verification across `B = 2..64` concurrent requests for both `T = 0` and `T > 0`.
2. **Approach B — Static `n_slots × ctx_cap` Contiguous Global KV Allocation (No Paging):**
   - At `--slots 64`, static contiguous `FP16` Global KV limits `--ctx` to `~96K` per slot (`80 GiB / 64`) and cannot support `1M` single-request context alongside `64`-slot concurrency. Paging (`PAGE_SIZE = 256`, a tiny `i32` lookup `phys_page * 256 + (kp & 255)`) costs 3 integer instructions in attention while unlocking `1M` per-request context + `5M–10M` shared Global KV tokens across `64` slots! Rejected static Global KV in favor of `256`-token paged Global KV.
3. **Approach C — Plain Non-Speculative Multi-Slot Decode Only (No Batched `DFlash-2`):**
   - Caps `C = 8` at `~115 tok/s` (`8 / 0.070 s`) and `C = 32` at `~425 tok/s` (`32 / 0.075 s`), losing to `SGLang` (`300` @ `C=8`) and `vLLM` (`1,128` @ `C=32`). Rejected — batched `DFlash-2` is essential to win `C = 2..64`.

---

## 4. Exact Technical Architecture

### 4.1 Sub-Goal 3A: `BF16` Intra-Prefill `d_h` Residual Stream, Vectorized `gl_qk_norm_rope_kv` & `16`-Tok `MXFP8` FA3 (`crates/cuda/cu/glimmer_ops.cu` & `crates/cuda/src/glimmer.rs`)
1. **`BF16` `d_h` Residual in `w4a4_attn_prefill` (`m >= 128` on `Sm::Sm121a`, `!LUNATIC_NO_BF16_PREFILL_H`):**
   - Because `d_h` is intra-pass scratch overwritten at layer 0 of every forward pass, add a `BF16`-`d_h` flag (`GL_ELEM_FLAG_BF16_H`) to `gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120`, `gl_prenorm_from_h_nvfp4_sm120` (converting uploaded `FP32` `EncodedImage` rows or reading `FP32` `mm` staging buffer into `BF16` `d_h`!), `gl_postnorm_res_prenorm_nvfp4_sm120`, and `gl_postnorm_res_tap_prenorm_nvfp4_sm120`.
   - `d_h` loads/stores shrink from `float4` (`16 B` = 4 elems) to `uint4` (`16 B` = **8 `bf16` elems**), cutting `d_h` LPDDR5x traffic by `50%` (`-90.8 GB` at `32K`, `-363 GB` at `128K`!) while keeping all internal RMSNorm sums, residual additions, and `NVFP4` scale reductions in `FP32`.
2. **Vectorized `BF16` `gl_qk_norm_rope_kv` + `clamp_mxfp8_shadow` SWA Hardening:**
   - Vectorize `gl_qk_norm_rope_kv`'s `GL_ATTN_FLAG_BF16_IO` path with `uint2`/`uint4` (`bf16x4` / `bf16x8` + `half2`/`uint4` KV writes) instead of scalar per-element `bf16` loads/stores.
   - In `GlimmerCuda::clamp_mxfp8_shadow(pos)` (`crates/cuda/src/glimmer.rs`), reset `mxfp8_swa_valid_pos` to `0` whenever `ps > pos` (fixing Phase 2 Final Review Minor #1).
3. **`16`-Token (`256`-Query) `MXFP8` FA3 Candidate (`gl_attn_prefill_mxfp8_q256_sm120`):**
   - Implement a `512`-thread (`16` warps = `256` queries = `16` tokens/CTA, `16.9 KiB` SMEM!) variant of `gl_attn_prefill_mxfp8_sm120` (`0` spills) and A/B against `256`-thread `2 CTAs/SM` `gl_attn_prefill_mxfp8_sm120` at `4K`, `32K`, `64K`, and `128K` on live `sparky1` (gating `q256` on by default at `pos0 >= threshold` or across all `m >= 128` strictly if it wins wall-clock A/B!).

### 4.2 Sub-Goal 3B: Multi-Slot Paged Global KV + Ring SWA + Batched Decode (`step_batched_slots` & `prefill_ragged_slots`)
When `GlimmerCuda` is opened with `n_slots >= 2` (`TP = 1`):
1. **Paged Global KV Pool (`PAGE_SIZE = 256`) & Per-Slot SWA-2048 Ring:**
   - **Per-slot SWA-2048 `FP16` ring:** `swa_slot_ring_len = 2,112` (`2,048 + 64`, multiple of 32), `d_swa_slots` sized `n_slots * 39 * 2112 * 1024 B` (`80.39 MiB / slot`). Ragged prefill chunks each slot's prompt in sub-chunks `<= 2,048` tokens (`eff_slot_chunk = chunk.min(2048)`), guaranteeing no intra-chunk SWA wrap!
   - **Shared Paged 13-Layer Global KV Pool (`GlimmerPagedGlobalKv`):**
     - Each page holds `256` tokens across all `13` Global layers (`[n_pages, 13, 256, 2_kv_planes, 2_heads, head_bytes]`: `3,407,872 B = 3.25 MiB/page` in `FP16`, `1,813,504 B = 1.73 MiB/page` in `--kv-q8`).
     - Pool sizing on `GB10` / CUDA (`LUNATIC_KV_POOL_GB` override, else auto-sized from `memory_for_slots()` leaving `>= 14 GiB` OS/headroom on UMA or `>= 3 GiB` on discrete VRAM, capped to `min(n_slots * max_pages_per_slot, budget_pages)` with a practical default cap of `~52 GiB` -> **`16,384` `FP16` pages = `4.19M` lossless `FP16` Global KV tokens, or `30,720` `--kv-q8` pages = `7.86M` `Q8_0` tokens; up to `10.5M` tokens with `LUNATIC_KV_POOL_GB=68`**!).
     - Device page table `d_glob_page_table: [n_slots, max_pages_per_slot]` (`i32`, `max_pages_per_slot = ctx_cap.div_ceil(256)`), updated asynchronously as slots grow and freed in `O(pages_used)` on `reset_seq_slot(slot)`.
2. **Multi-Slot Batched Decode & Prefill Kernels (`crates/cuda/cu/glimmer_ops.cu`):**
   - `gl_qk_norm_rope_kv_paged_batched`: takes `B_rows` rows where row `r` has `(slot_id = row_slots[r], pos = row_positions[r])`; applies QK-norm + NeoX RoPE (`pos`) and writes `K, V` into `d_swa_slots[slot_id]` (`pos % 2112`) on SWA layers or `d_glob_pages[page_table[slot_id, pos >> 8]]` (`pos & 255`) on Global layers!
   - `gl_attn_paged_batched_gqa16_tc_part` + `gl_attn_reduce_gate_q8`: Split-K Tensor-Core `FP16`/`Q8_0` GQA-16 attention across `r in 0..B_rows`, where `blockIdx.y = r * n_kv + kh` (or `grid = [r, n_kv, split_k]`), reading `slot_id = row_slots[r]` and `q_pos = row_positions[r]`, and enforcing causal `kp <= q_pos` (and SWA `q_pos - kp < 2048`), so **`B` single-token decode rows (`M = B`) OR `B * W` speculative candidate rows (`M = B * W`, where row `r = bi * W + wi` has `slot_id = slot_ids[bi]` and `q_pos = base_pos[bi] + wi`!) run through ONE unified Tensor-Core kernel with ZERO cross-slot leakage!**
   - Look how clean that unified `(row_slots[r], row_positions[r])` representation is:
     - Because `gl_qk_norm_rope_kv_paged_batched` writes all `W` candidate tokens of slot `bi` to positions `base_pos[bi] + 0 .. base_pos[bi] + W - 1` in slot `bi`'s own SWA ring & Global KV pages BEFORE `gl_attn_paged_batched_gqa16_tc_part` runs, **candidate `wi` (`q_pos = base_pos[bi] + wi`) automatically sees `[0 .. base_pos[bi] + wi]` of slot `bi` and NOTHING from `wi+1..W` or any other slot `bj != bi`!!**
     - And if only `acc_len < W` tokens are accepted for slot `bi`, slot `bi`'s logical cursor simply advances by `acc_len` (future step overwrites `base_pos[bi] + acc_len ..`, and any newly allocated page beyond `(base_pos[bi] + acc_len - 1) >> 8` stays allocated to slot `bi` ready for the next round — **ZERO KV compaction kernel needed for linear/Viterbi chains!!**)!

### 4.3 Sub-Goal 3B (Part 2): Multi-Slot Batched `DFlash-2` Draft + Target Verify (`T = 0` Greedy & `T > 0` Sampled!)
1. **Multi-Slot Paged `DFlash-2` Drafter (`crates/cuda/src/glimmer_dflash2.rs`):**
   - Extend `GlimmerDFlash2` with an optional multi-slot state pool (`n_slots >= 2`):
     - Shared `256`-token draft KV page pool across the 5 draft layers (`5 * 256 * 2 * 2 * 128 * 2 B = 1.25 MiB/page`; `4,096` pages = `1.05M` draft KV tokens in `5.0 GiB`, or `8,192` pages = `2.10M` tokens in `10.0 GiB`, auto-sized alongside target Global KV!) + per-slot `d_df2_page_table` and per-slot 4-token conv ring (`n_slots * 4 * 6656 * 2 B = 52 KiB/slot` -> `3.3 MiB` for `64` slots!).
   - **`propose_viterbi_batch(&mut self, slot_ids: &[usize], anchors: &[u32], positions: &[usize], w: usize)` (`W in {8, 16}`):**
     - Packs all `B` slots (`B = slot_ids.len()`) into `[B * W, 6656]`: for each slot `bi`, row `bi * W + 0` embeds `anchors[bi]` and rows `bi * W + 1..W` embed `<|mask|>` (`mask_token_id`), conditioned on slot `bi`'s stored last-committed target tap (`[B, 5 * 6656]`)!
     - Runs all 5 `DFlash-2` layers in **ONE batched `[B * W, ...]` GEMM wave** (reading the `1.87 GB` drafter weights **ONCE** across all `B` slots!), using a multi-slot non-causal-within-block attention kernel (`slot `bi`'s `W` rows attend to slot `bi`'s `[0..positions[bi])` draft KV pages + all `W` current block rows `[bi*W .. bi*W + W)`, isolated from other slots!).
     - Projects `[B * (W - 1)]` draft rows through the `102,400`-row GPU shortlist (`W4A4` / `W4A16`), extracts top-16 candidates & log-probs per row, runs `B` parallel `16×16` backward-discounted Viterbi Bellman DP chains (`gamma = 0.20`), and outputs:
       - `draft_chains: Vec<[u32; 16]>` (`[anchors[bi], d_1, ..., d_{W-1}]` per slot), plus
       - For `T > 0` sampled slots: draft temperature-scaled probability/logit metadata for exact rejection sampling!
2. **Batched Target Verification (`[B * W]` rows) + Greedy & `T > 0` Sampled Acceptance + Tap Commit:**
   - Adaptive `W` selection for `B` active slots (`LUNATIC_GLIMMER_BATCH_DRAFT_W` override):
     - `B <= 16`: `W = 16` (`M = B * 16 <= 256` -> leverages `75–106 ms` target verify!)
     - `17 <= B <= 64`: `W = 8` (`M = B * 8 <= 512` -> leverages `106–138 ms` `330-TFLOPS` `W4A4` target verify!)
   - Run 1 batched target trunk pass over all `M = B * W` rows (`recording` `[M, 5, 6656]` `BF16` `DFlash-2` taps!).
   - **Greedy (`T = 0`) slots:** Fused `NVFP4` two-stage argmax (`0` `[M, 202048]` `d_logits` DRAM write when all active slots are greedy!) compares `pred[bi * W + k]` vs `chain[bi][k + 1]` for `k = 0..W-1`, emitting `1..=W` tokens per slot (`100%` lossless greedy parity vs single-slot decode!).
   - **Sampled (`T > 0`) slots:** Compute target rows' `[M_sampled, 202048]` soft-capped logits and run per-slot seeded speculative verification / GPU `ink2_sample_rows_f32` (`top_k`, `top_p`, `min_p`, `temp`) in `crates/serve/src/lib.rs`'s continuous batcher (updating `serve` line `5276` so `runner.can_batched_spec_with_samples(&b_slots, &b_pos, &b_samp)` activates batched `DFlash-2` for **both** `T = 0` and `T > 0` requests!).
   - Commit the `acc_len` accepted tokens' `[acc_len, 5, 6656]` target taps into each slot `bi`'s `DFlash-2` draft KV pages & conv ring (saving the last accepted token's tap as next round's conditioning tap for slot `bi`!).

---

## 5. Verification Gates

1. **`0` `ptxas` spills across all `.cu` files on `sm_121a`** & clean 3-arch `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --workspace`.
2. **Unit & GPU Parity Tests (`glimmer_multislot_and_prefill_parity`):**
   - `BF16` `d_h` prefill + vectorized `gl_qk_norm_rope_kv` (+ `16`-tok `MXFP8` FA3): matches `FP32`-`d_h` reference (`cosine > 0.9995`, top-1 match) on both text and multimodal `eval_logits_mm`, and `clamp_mxfp8_shadow` resets `mxfp8_swa_valid_pos = 0` on backward SWA rewinds.
   - Multi-slot isolation & greedy equivalence (`--slots 8`):
     - `prefill_ragged_slots` + `step_batched_slots` (`M = B` plain batched decode) across `4` heterogeneous prompts of lengths `[19, 145, 520, 2150]` (crossing `256`-token Global KV page boundaries and `2048`-token SWA wrap!) matches single-slot `C = 1` greedy decode token-for-token, and shuffling slot assignments produces `0` token differences (proving zero cross-slot KV leakage and clean page free/reuse across `reset_seq_slot`!).
     - `step_batched_spec_slots` (`DFlash-2` batched `W = 16` and `W = 8`) matches single-slot `C = 1` greedy decode (`100%` lossless greedy verification with `accepted > 0`), and `T = 0.6` sampled batched spec runs deterministically under fixed seeds without errors or page leaks across slot retirement and re-admission!
3. **Live `sparky1` (`GB10`) Full Benchmark Sweep (`C = 1`..`C = 64` + `2K`–`256K` Prefill + Multimodal Vision + Quality):**
   - Measure `2K, 4K, 8K, 16K, 32K, 64K, 128K, 256K` cold prefill (`A/B` `BF16` `d_h` and `16`-tok `MXFP8` FA3), `--niah 32768` & `131072`, `24/24` `glimmer_quality.py`, and multimodal OCR smoke.
   - Measure live HTTP `lunatic-local serve --slots 64 --ctx 131072` concurrency sweep across **`C = 1, 2, 4, 8, 16, 32, 64`** on both **Code** and **Prose** (`T = 0` and `T = 0.6`/`1.0`, `0` errors across all levels!), update `catalog.rs` & `probe.rs` in lockstep (enabling `--slots > 1` on CUDA `muse-glimmer`), and update `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, and `README.md`.
