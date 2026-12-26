# GB10 Glimmer 1.5 — Full Clean-Sweep Design (8 / 8 Metrics vs TensorFold `release-v2`)

**Date:** 2026-12-25 · **Hardware:** `sparky1` (1× NVIDIA DGX Spark `GB10`, `sm_121a`, 48 SMs, `65,536` regs/SM, `32 MiB` L2 @ `7,155 GB/s`, `121.7 GiB` LPDDR5x @ `233.5 GB/s` measured streaming read, CUDA 13.0) · **Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash-2`)

**Status:** Design ready for review (supersedes the earlier pre-recon notes in this file after inspecting TensorFold's public `release-v2` receipts and running `nsys --cuda-graph-trace=node` + `cuobjdump --dump-resource-usage` on `sparky1`).

---

## 1. Intent & Measured 8-Cell Baseline

TensorFold's `release-v2` recipe (`jayleaton/muse-glimmer-30b-tensorfold`, commit `fe8ac543d3`, `receipts/gb10x1/{decode,prefill}.json`) serves the exact same `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` checkpoints on 1× DGX Spark (`--context 460800 --parallel 16`, 8-bit `fp8_wht` Global KV). Running our unmodified `lunatic-local` binary on their exact 8 benchmark cells on `sparky1` establishes the true apples-to-apples baseline:

| # | Metric (`1× GB10`, `NVFP4` + `DFlash-2`) | TensorFold `v2` | `lunatic-local` Today | Target (`Approach A`) | Root Cause (`nsys` + `cuobjdump`) |
|---|---|---:|---:|---:|---|
| 1 | **Cold Prefill 4K** (`4,125` tok) | `3,324 tok/s` | **`4,436–4,570 tok/s`** | **`>= 4,450 tok/s`** | Already `+34%` ahead (lossless `FP16` Global KV). |
| 2 | **Cold Prefill 32K** (`32,823` tok) | `3,279 tok/s` | **`3,844–3,967 tok/s`** | **`>= 3,850 tok/s`** | Already `+19%` ahead. |
| 3 | **Cold Prefill 106K** (`105,990` tok) | `2,512 tok/s` | **`2,979.5 tok/s`** (`35.57 s`) | **`>= 2,950 tok/s`** | Already `+18.6%` ahead (`28.0 MiB/head` MXFP8 shadow fits in `32 MiB` L2). |
| 4 | **Cold Prefill 450K** (`449,777` tok) | `1,542 tok/s` (`291.7 s`) | `1,394.1 tok/s` (`322.6 s`) | **`>= 2,100 tok/s`** (`< 215 s`) | `224.2 s` is Global FA3 (`gl_attn_prefill_mxfp8_sm120` drops from `229 TFLOPS` to `48.1 TFLOPS` once 1 KV head's shadow `118.8 MiB >> 32 MiB` L2 cache, so 10.7 CTA waves thrash DRAM `5.4×`). |
| 5 | **Chat ×1** (`gpu-chat`, `256` tok, `T=0`) | `59.3 tok/s` (`4.66 tok/rnd` @ `79.7 ms`) | **`65.6 tok/s`** (`5.54 tok/rnd` @ `84.8 ms`) | **`>= 70 tok/s`** | Already `+10.6%` ahead (`92 ms` vs `184 ms` TTFT); round is `5.1 ms` slower than `79.7 ms`. |
| 6 | **Code ×1** (`fibonacci-raw`, `256` tok, `T=0`) | `103.9 tok/s` (`8.00 tok/rnd` @ `79.2 ms`) | **`103.7 tok/s`** (`8.79 tok/rnd` @ `84.7 ms`) | **`>= 112 tok/s`** | `+10%` higher acceptance (`8.79` vs `8.00`), but `84.7 ms` round (`+5.5 ms` over `79.2 ms`) + `/v1/completions` lacks `"ignore_eos": true` (stops on initial `<\|eom\|>`). |
| 7 | **16× Concurrent Code** (`fib`, `256` tok, `T=0`) | `1,090 agg` / `1,192 steady` (`7.59 tok/rnd` @ `104.6 ms`) | `635 agg` (`5.54 tok/rnd` @ `139.5 ms`) | **`>= 1,180 agg` / `>= 1,260 steady`** | **(a)** `glimmer.rs:3398` chunks `w_output` into `4 × M=64` `1-CTA/SM` `W4A16` launches (`~25–29 ms/rnd` for `0.757 GB`!) + `DFlash-2` batch overhead (`~8 ms`); **(b)** `C >= 2` falls back from tree verify to linear Viterbi chains (`5.54` vs `7.97–8.79 tok/rnd`). |
| 8 | **16× Concurrent Chat** (`gpu-chat`, `256` tok, `T=0`) | `694 agg` / `684 steady` (`4.48 tok/rnd` @ `102.2 ms`) | `375 agg` (`3.27 tok/rnd` @ `139.5 ms`) | **`>= 730 agg` / `>= 750 steady`** | Same two root causes: `139.5 -> ~100 ms/rnd` + batched `16`-node tree (`3.27 -> ~4.8+ tok/rnd` at identical `M = 256` target rows). |

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Beat TensorFold `release-v2` on **all 8 headline metrics** on 1× DGX Spark (`GB10`, `sm_121a`) using the official `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` pair.
- Keep **lossless `FP16` Global NoPE KV** (`kv=swa_f16+glob_f16`) across `C = 1` (`1M` active context) and `--slots 16..64` (`460.8K+` context) — no lossy 8-bit WHT Global KV required.
- Preserve greedy parity and quality invariants:
  - `C = 1` (`M <= 64`, `W4A16` attention + `W4A16` LM head): `glimmer_quality.py` **`24 / 24` identical replies and finish reasons** vs `--no-draft` (`M = 1`), and `64 / 64` `--gpu-parity`.
  - Multi-slot (`C = 2..64`): exact slot-order invariance and synthetic bit-exactness (`glimmer_multislot_parity`, `C = 2..16` across `256`-token page boundaries and `SWA` wrap); on real 30B weights, keep the shipped `Sm::Sm121a` `m >= 128` `W4A4` attention + `BF16` `d_h` fast path by default (`LUNATIC_NO_W4A4_ATTN_PREFILL=1` + `LUNATIC_NO_BF16_PREFILL_H=1` opt into cross-batch `W4A16 + FP32` parity mode), and verify `24 / 24` `glimmer_quality.py` under actual concurrent `C = 16` load (driving 16 simultaneous requests so `serve` exercises the multi-slot batched tree verifier rather than the `q_len == 1` single-slot fast path).
  - Preserve `32K`/`128K` NIAH, `/v1/decisions` `0.00000000` order invariance, and lazy 50-layer CUDA multimodal vision.
- Maintain **`0` `ptxas` stack spills** across all CUDA translation units on `sm_121a`, `sm_120a`, and `sm_86`.

### Non-Goals
- Training or substituting a different `DFlash-2` drafter checkpoint.
- Changing `T > 0` stochastic sampling kernel math (`ink2_sample_rows_f32`).
- Adding an external `xgrammar` C++ shared library dependency.

### Anti-Goals (Failure Even If Faster)
- Any target-side approximation on greedy decode (`w_output` or KV) that breaks `drafted == plain` or `glimmer_quality.py` `24/24`.
- Regressing `4K`–`106K` prefill, `C = 1` 68-token TTFT (`~89 ms`), or `C = 64` multi-slot stability.
- Any kernel exceeding `65,536` registers/SM occupancy targets or introducing local/stack spills on `sm_121a`.

---

## 3. Hardware & Codebase Constraints

1. **GB10 (`sm_121a`) SM & Cache Budget:** `48` SMs, `65,536` 32-bit registers/SM (`256`-thread `2 CTAs/SM` requires **`<= 128` regs/thread** and **`<= 49.5 KiB` SMEM/CTA**), `32 MiB` shared L2 cache (`7,155 GB/s`), `233.5 GB/s` physical LPDDR5x streaming read ceiling.
2. **GB10 Test Concurrency:** Integrated `sm_121a` exposes 2 hardware compute queues; all `cargo test` invocations on `sparky1` must pass `-- --test-threads=1`.
3. **CUDA Graph Capture Invariants:** Any parameter that varies per decode step or per request (position, tree masks, slot count) must be read from device buffers, never baked as host kernel-launch scalars inside captured `C = 1` graphs.

---

## 4. Approaches Considered

1. **Approach A — Full Clean Sweep across all 4 `nsys`-identified bottlenecks (Chosen):**
   Fix (1) `2-CTA/SM` single-launch L2-Group-M `W4A16` LM-head argmax + batched `DFlash-2` `Q8` Split-K / `W4A4` / `float4` top-k, (2) batched `16`-node tree proposal + paged tree-masked attention + paged KV compaction for `C >= 2`, (3) `C = 1` Split-K trim + HTTP `"ignore_eos"`, and (4) L2-slabbed (`65,536`-key = `16.5 MiB/head`) `MXFP8` FA3 for `> 96K` prefill. Wins all 8 metrics while keeping lossless `FP16` Global KV.
2. **Approach B — Decode-only (`1–3`), leave `450K` prefill untouched:**
   Smaller diff, but leaves `450K` at `1,394` vs `1,542` (`7/8` metrics), failing the clean-sweep requirement.
3. **Approach C — Quantize Global KV to 8-bit (`--kv-q8` / `fp8_wht`) by default:**
   Avoids `450K` L2 thrashing only up to `~200K` (at `450K` even 8-bit KV is `~60 MiB/head > 32 MiB` L2!) and sacrifices lossless `FP16` Global KV parity (TensorFold's `i8_wht` fails their PyTorch KL gate). Rejected.

---

## 5. Detailed Design (4 Subsystems)

### Subsystem 1: Single-Launch `2-CTA/SM` L2-Group-M `W4A16` Greedy Argmax (`M = 1..512`) & `DFlash-2` Fast Path

#### 1a. `qsc_gemm_nvfp4_w4a16_rep_m64_sm120` -> `<= 128` Regs (`2 CTAs/SM`) + L2 Group-M Single Launch
- **Problem (`cuobjdump` + `nsys`):** `qsc_gemm_nvfp4_w4a16_rep_m64_sm120` (`crates/cuda/cu/qsc_gemm_imma.cu:7167`) compiles to **`146` registers** (`18` over `128`) and uses `LF_LB_SM121(256, 2, 1)`, dropping `sm_121a` to **`1 CTA/SM` (`8` warps/SM)** (`2.77×` slower than `3-CTA/SM` `smallm`!). Worse, `launch_nvfp4_w4a16_greedy_argmax` (`crates/cuda/src/qsc_cuda.rs:1745`) rejects `m > 64`, forcing `glimmer.rs:3398` to loop `chunk_cap = 64` **4 times** at `M = 256` (`4 × 7.3 ms = 29.2 ms/round`, reading `0.757 GB` `w_output` `4×` = `3.03 GB`!).
- **Design:**
  1. Refactor `qsc_gemm_nvfp4_w4a16_rep_m64_sm120` (`19,456 B` SMEM, well under `49.5 KiB`) to **`__launch_bounds__(256, 2)` (`<= 128` regs, `0` spills on both `sm_120a` and `sm_121a`)** by replacing triple-register weight prefetch (`q_cur`, `q_nxt`, `q_nxt2` + `sfa_*` = `15` regs) with a 2-stage register prefetch (`q_cur`, `q_nxt`) and direct `uint4` BF16->FP16 conversion into `s_x_f16`. Verify `REG <= 128, STACK: 0` with `cuobjdump --dump-resource-usage`.
  2. Support **`1 <= m <= head_rows_cap` (`<= 512`) in a single launch** of `launch_nvfp4_w4a16_greedy_argmax` (`gm = m.div_ceil(64)` when `m > 32`, `sk = 1` whenever `gn128 * gm >= sm_count * 2`; `d_arg_vals`, `d_arg_idxs`, and `d_next_ids` are already sized for `head_rows_cap * head_parts_cap` in `GlimmerScratch::allocate`, `glimmer.rs:841-843`).
  3. Add **L2 Group-M CTA swizzling** (`mode |= 0x10000` when `gm > 1 && sk == 1`): map linear block index `(blockIdx.y * gridDim.x + blockIdx.x)` so all `gm` M-tiles (`0..gm-1`, e.g. `4` tiles for `M = 256`) of a group of `GROUP_N = 8` `128`-row `w_output` blocks execute concurrently across the `48` SMs (`96` co-resident CTAs = `24` N-blocks × `4` M-tiles = `11.5 MiB` of `w_output` << `32 MiB` L2!), reading `0.757 GB` `w_output` **once** from DRAM instead of `4×`. Write `out_off = (int64_t)(m_base + mr) * (int64_t)gn128 + (int64_t)n_blk` so `gl_argmax_stage2` (`[m, 1, 1]`) reduces identically.
  4. **Exactness invariant:** Every row `(m_base + mr)` still executes the exact same `split_k = 1` `BF16 -> FP16` + sequential `qsc_hmma_f16_m16n8k16_sm120` K-loop as `M = 1`, guaranteeing **100% bit-identical logits and greedy argmax** across `M = 1, 16, 32, 64, 256`.

#### 1b. Drafter-Scoped `DFlash-2` Conv `Q8_0` Split-K, Batched `W4A4` Projections & Vectorized `gl_df2_topk16_stage1`
- **Problem (`nsys`):**
  - `DFlash-2` has `11` `Q8_0` projections per round: `10` dynamic conv projections (`5 × w_attn_conv_proj`, `5 × w_ffn_conv_proj`, `rows = dyn_dim = 1,664, cols = 6,656`, `117.7 MB`) plus `w_sel_hidden` (`rows = 256, cols = 6,656`, `1.8 MB` -> `119.5 MB` total, `0.51 ms` physical LPDDR5x floor). At `C = 16` (`m = 256`), `qsc_gemm_imma32_q8_64x128` (`2 CTAs/SM` = `96` slots on `48` SMs) launches `gm = 4 × gn = 13 = 52` CTAs (`8` CTAs on `w_sel_hidden`), leaving `44`–`88` CTA slots idle and taking **`3.14 ms/round`** (`6.2×` physical floor; `0.75 ms` at `C = 1`).
  - In `enqueue_propose_viterbi_batch` (`crates/cuda/src/glimmer_dflash2.rs:3068, 3270`), `DFlash-2`'s 5-layer `w_qkv` and `w_o` pass `allow_w4a4_sm120 = false`, running `MXFP8` (`6.9 ms/round` at `C = 16`), whereas on `Sm121a` at `total_m >= 128` the target trunk itself runs `W4A4` (`OMMA.16864`, `2×` Tensor Core throughput) and `DFlash-2` is strictly a proposal model verified by the target. Also `c0` before `w_qkv` calls `gl_df2_dyn_conv2_q8` instead of fusing NVFP4 activation quantization via `gl_df2_dyn_conv2_nvfp4_sm120` (as `fc0` before `w_ffn_gu` already does at `glimmer_dflash2.rs:3326`).
  - `gl_df2_topk16_stage1` (`glimmer_ops.cu:7549`) takes **`2.41 ms/round`** at `C = 16` (`98 MB` = `41 GB/s`, `17%` of DRAM roof).
- **Design:**
  1. Add a **drafter-scoped** `Q8_0` Split-K helper in `GlimmerDFlash2Cuda` (never mutating global `QscLinear::launch_prequant_ex` Split-K rules, so `/v1/decisions` `Q = 1` vs `Q = N` `0.00000000` batch invariance across all `Q8_0` target models — `AGENTS.md` Invariant #3 — remains untouched!). Whenever `ctas < 2 * sm_count` (`< 96` on `GB10`, catching both `52`-CTA `1,664`-row conv projections and `8`-CTA `w_sel_hidden`) and `cols % 256 == 0` (`BK = 256` alignment for `_m16_tc` / `_64x128`), split K by `sk ∈ {2, 4, 8}` into `d_splitk` + `qsc_splitk_reduce_f32` (`3.14 -> ~0.65 ms` at `C = 16`, `0.75 -> ~0.55 ms` at `C = 1`).
  2. In batched `DFlash-2` (`glimmer_dflash2.rs`), enable `allow_w4a4_sm120 = kernels.sm == Sm::Sm121a && total_m >= 128 && !env_flag("LUNATIC_NO_W4A4_DF2_ATTN")` on `w_qkv` and `w_o`, and fuse `c0` (before `w_qkv`) into `gl_df2_dyn_conv2_nvfp4_sm120` (`already_nvfp4` `u64::MAX` sentinel) when `w_qkv` uses `W4A4`.
  3. Vectorize `gl_df2_topk16_stage1` global `d_logits` reads (`float4` / `__ldg` when `sl_len` & row stride are 4-aligned) and scale `n_chunks` with `total_steps` so `C = 16` saturates `48` SMs without `s_cv[1024]` overflow (`2.41 -> ~0.55 ms`).

---

### Subsystem 2: Batched Multi-Slot `DFlash-2` Tree Proposal & Paged Tree Verification (`C = 2..32`)

- **Problem:** At `C = 1`, `32`-node tree speculation accepts **`8.79 tok/rnd`** on `fibonacci` and **`5.54 tok/rnd`** on `gpu-chat`. At `C >= 2`, `step_batched_spec_slots_with_samples` (`glimmer.rs:6065`) drops to linear Viterbi chains (`5.54 tok/rnd` fib, `3.27 tok/rnd` gpu-chat — losing `31%–41%` of tokens/round!). With `tree_w = 16` nodes/slot at `C = 16`, **`B * tree_w = 256` target rows — the exact same `M = 256` verify pass as `16`-token linear chains (`0` extra target rows)**!
- **Design:**
  1. **When active:** Greedy batches (`all_greedy == true`), `!self.glob_kv_q8`, `self.kernels.sm.has_nvfp4_hw()`, `w ∈ {8, 16, 32}`, `self.n_draft >= 15`, and `!env_flag("LUNATIC_NO_BATCH_TREE")` (`LUNATIC_GLIMMER_TREE=0` also disables). Sampled (`T > 0`) batches and `--kv-q8` continue using `enqueue_propose_viterbi_batch` unchanged.
  2. **Batched tree selector (`gl_df2_selector_tree_batched` in `glimmer_ops.cu`):**
     - `grid = [b, 1, 1], block = [256, 1, 1]`, `0` spills. CTA `bi` runs the exact `gl_df2_selector_tree` best-first expansion (`tree_nodes = w <= 32`, `steps = 15`, `K = selector_top_k <= 16`, `inv_temp = tree_temp`) over slot `bi`'s `top_vals[bi * steps * K ..]`, `top_ids[bi * steps * K ..]`, and `trans_out[bi * trans_stride ..]` ( note: `enqueue_propose_tree_batch` always runs `DFlash-2` forward with `DF2_STEPS = 15` steps when `w < 16`? Wait: if `w == 8` at `17 <= B <= 32`, running `block_w = 8` (`steps = 7`, max tree depth `7` <= `7` nodes!) keeps `DFlash-2` proposal at `[B * 8 = 256]` rows too! For `B <= 16`, `w = 16` runs `steps = 15` at `[B * 16 <= 256]` rows; for `B == 2`, `w = 32` can run `16`-row `DFlash-2` proposal + `32`-node tree output `[2 * 32 = 64]` target rows, or keep `w = 16` for all `B <= 16` and `w = 8` for `17 <= B <= 32` so proposal rows always equal `B * w` (`steps = w - 1`) — **Decision: keep `DFlash-2` proposal width `== tree_w` for `w ∈ {8, 16}` (`steps = w - 1`), and at `B <= 2` optionally draft `16` steps into `tree_w = 32` target rows (`[B * 32 <= 64]`)**!).
     - Writes per slot `bi`, node `wi ∈ 0..tree_w`:
       - `d_out_block[bi * tree_w + wi]`: proposed token ID (`wi = 0` is `anchors[bi]`).
       - `d_batch_tree_parents[bi * tree_w + wi]`: parent index in `0..tree_w` (`0` at `wi = 0`).
       - `d_batch_tree_masks[bi * tree_w + wi]`: `uint32_t` ancestor bitmask (`mask = anc_mask[parent] | (1u << wi)`). Because `parent < wi < 32`, **`wi == 31u - __clz(mask)`** (highest set bit) and **`logical_depth == __popc(mask) - 1u`**!
  3. **Paged Tree-Masked RoPE & Attention (`GlimmerPagedAttnArgs` `136 -> 144` B in `params.rs` & `glimmer_ops.cu`):**
     - Add `pub row_tree_masks: DPtr` (`const uint32_t*`, `0` on prefill / `M = 1` / linear Viterbi) to `GlimmerPagedAttnArgs` and `d_row_tree_masks: DeviceBuffer` (`max_rows * 4` B) to `GlimmerMultiSlotPool`.
     - Physical KV writes: `row_positions[bi * tree_w + wi] = p0 + wi` (disjoint physical slots in SWA ring and `256`-token Global KV pages; `ensure_mslot_pages_for_rows` already allocates pages covering `p0 + tree_w - 1`).
     - In `gl_qk_norm_rope_kv_paged_batched` (both `bf16_io` `4`-tok/CTA and general paths): physical KV destination stays `pos = row_positions[tok]`; when `a.row_tree_masks != nullptr`, `uint32_t mask = a.row_tree_masks[tok]; uint32_t wi = 31u - __clz(mask); uint32_t rope_pos = (pos - wi) + (uint32_t)__popc(mask) - 1u;`, and RoPE uses `rope_pos`.
     - In `gl_attn_paged_batched_gqa16_tc_part`:
       - When `a.row_tree_masks != nullptr`, read `uint32_t mask = a.row_tree_masks[row_r]; int wi = 31 - __clz(mask); int rt = q_pos - wi; int logical = rt + __popc(mask) - 1;`.
       - Set `k_lo_all = (a.n_swa > 0 && rt + 1 > a.n_swa) ? (rt + 1 - a.n_swa) : 0;` and `k_hi_all = q_pos;`. Whenever `sk >= active_sk` (as well as `t_lo >= t_hi`), write `part_ml[pidx] = make_float2(-INFINITY, 0.f)` before returning.
       - **Critical `gl_attn_reduce_gate_q8` SWA-tree alignment (`glimmer_ops.cu:1848`):** On SWA tree rows (`q_pos = rt + wi > rt`), `part` spans `q_pos - max(0, rt + 1 - n_swa) + 1` keys (up to `n_swa + 31` keys -> `part_active_sk` can exceed `q_pos`-only `red_active_sk` by `1`, placing the drafted tree keys `[rt .. q_pos]` in `sk = part_active_sk - 1`!). Therefore, when `GL_ATTN_FLAG_PAGED_BATCHED` is set, `gl_attn_reduce_gate_q8` must bound `active_sk` from `k_lo_bound = (a.n_swa > 0 && q_pos + 1 > a.n_swa + 31) ? (q_pos + 1 - a.n_swa - 31) : 0` (guaranteeing `reduce_active_sk >= part_active_sk` while `part` has initialized any extra `sk` slot's `part_ml` to `(-INFINITY, 0.f)`), keeping `GlimmerAttnArgs` (`152` B ABI) unchanged!
       - Inside the 32-key tile loop: fast unmasked `full_interior` applies only when `k0 + 31 < rt` and `(a.n_swa <= 0 || (logical - k0 < a.n_swa))`; for boundary/tree tiles (`k0 + 31 >= rt` or SWA left edge), key `kp` is valid iff `(kp <= s_inv.k_hi) && (kp < rt || ((uint32_t)(kp - rt) < 32u && ((mask >> (uint32_t)(kp - rt)) & 1u) != 0u)) && (a.n_swa <= 0 || (logical - kp < a.n_swa))` — **exact match to `C = 1` `gl_attn_gqa16_tc_part_m16` (`glimmer_ops.cu:1714-1720`)**!
  4. **Host Tree Acceptance Walk & Race-Free Paged KV Compaction (`gl_commit_path_paged_batched`):**
     - After the single round sync (`read_batched_argmax_ids(total_m)` + `read_proposed_tree_batch(total_m)` reading `cand_flat` and `parents_flat` — `< 4 KiB` total, `< 20 µs`), walk each slot `bi`'s accepted root-to-leaf path `path[0..=n_acc]` (`n_acc < tree_w`, capped at `15`, `bonus = preds[base + path[n_acc]]`, `kv_consumed = 1 + n_acc`), identical to `glimmer.rs:5034-5049`.
     - For `DFlash-2` tap commit: push `commit_src_rows.push((base + path[k]) as i32)` for `k in 0..kv_consumed` — existing `commit_taps_paged_rows` (`glimmer_dflash2.rs:2670`) already gathers arbitrary `src_rows`!
     - For Target SWA + Global KV compaction: collect slots with `(0..kv_consumed).any(|r| path[r] != r)` into `compact_records` (`slot_id: i32, p0: i32, count: i32, _pad: i32, packed_lo: u64, packed_hi: u64` = `32 B/slot`, `<= 64` slots = `2 KiB` async HtoD) and launch `gl_commit_path_paged_batched` (`grid = [n_layer * nkv, n_compact_slots, 1], block = [512, 1, 1]`): 16 warps load all `count <= 16` source KV vectors (`p0 + src` in SWA ring or `page_table[slot, (p0 + src) >> 8]`) into registers, `__syncthreads()`, then write `p0 + r` for `src != r`. Race-free even across 256-token page boundaries (`ensure_mslot_pages_for_rows` already allocated all pages up to `p0 + tree_w - 1`).

---

### Subsystem 3: `C = 1` Round Latency Trim (`84.7 -> ~77 ms`) & OpenAI/vLLM `"ignore_eos"`

1. **Trim redundant `sk = 2` Split-K launches, A/B `PDL` & `2-CTA/SM` `tree = 64` (`crates/cuda/src/qsc_cuda.rs`, `glimmer.rs`):**
   - `nsys` on `C = 1` (`84.7 ms/rnd`) measured **`79.6 ms` total GPU kernel execution** + **`5.1 ms/rnd` inter-kernel tail-drain gaps** across `~600` graph nodes (including `177` `qsc_splitk_reduce_f32` launches/round).
   - Setting `sk = 1` on `Sm121a` `smallm` when `ctas_for_sk >= sm_count * 4` (`>= 192` CTAs, i.e. `ffn_down` `gn32 = 208`, leaving smaller projections and `DFlash-2` shortlist untouched) eliminates `57` `qsc_splitk_reduce_f32` nodes + `194 MB/rnd` FP32 partial DRAM R+W.
   - Benchmark Programmatic Dependent Launch (`use_pdl = true` on `Sm121a`, overlapping adjacent kernels' tail drain with preamble loads via the already-compiled `lf_pdl_wait`/`lf_pdl_launch` instructions) and A/B **`2-CTA/SM` `tree = 64` vs `tree = 32`** (now that Subsystem 1a cuts `tree = 64`'s `W4A16` penalty by `~13 ms`!) plus optional Viterbi lookahead in `gl_df2_selector_tree` — keeping only changes that preserve bit-exact greedy parity and strictly improve `Code ×1`, `Chat ×1`, and `compare_glimmer.py`.
2. **Standard `"ignore_eos": bool` on `/v1/completions` & `/v1/chat/completions` (`crates/serve/src/http.rs`, `crates/serve/src/lib.rs`):**
   - Parse optional top-level boolean `"ignore_eos"` (default `false`; non-boolean returns HTTP `400`).
   - When `ignore_eos == true`:
     - Clear model EOS/EOM/EOT token IDs from `prepared.stops` (retaining any explicit client `"stop"` sequences) on both single-slot `C = 1` and multi-slot `C >= 2` paths.
     - On `/v1/completions`, raw decoded text (including `<|eom|>` / `<|eot|>`) streams through verbatim to `max_tokens` (`finish_reason: "length"`).
     - On `/v1/chat/completions` (`drive_openai_chat_stream_inner`), suppress early stream termination on `gl_id_eot` / `tok.eos()` / `InklingStep::Done` / `MistralStep::Done`, and in `GlimmerStreamParser` emit post-`<|eot|>` tokens directly as `content` deltas (flushing any partial header buffer at stream end rather than dropping it) so SSE chunk arrival timestamps continue accurately through token `max_tokens`.

---

### Subsystem 4: L2-Slabbed `MXFP8` FlashAttention-3 for `> 96K` Cold Prefill (`450K`: `1,394 -> >= 2,100 tok/s`)

- **Problem (`nsys` + roofline math):** At `449,777` tokens, linear projections take `~98.4 s` (`~4,570 tok/s`) while 13-layer Global NoPE `gl_attn_prefill_mxfp8_sm120` takes **`224.2 s`** (`48.1 TFLOPS` vs `229.2 TFLOPS` at `<= 106K`!). At `pos > 120K`, a single KV head's MXFP8 shadow (`pos / 32 * 8,448 B`) exceeds GB10's **`32 MiB` L2 cache** (`118.8 MiB/head` at `450K`). Launching `grid = [512, 2, 1]` (`1,024` CTAs = `10.7` waves across both KV heads) staggers CTA waves across `0..450K`, evicting KV blocks before later waves read them (`5.4×` DRAM amplification).
- **Design (`gl_attn_prefill_mxfp8_slab_sm120` in `glimmer_ops.cu` + dispatch in `glimmer.rs`):**
  1. **Threshold:** Activate only on `Sm::Sm121a`, `use_mxfp8_fa3 == true`, `!lw.is_swa` (13 Global NoPE layers), `m >= 128`, and `known_pos0 + m > 98_304` (`LUNATIC_NO_MXFP8_FA3_SLAB=1` opts out). Below `98,304` tokens (`4K`, `32K`, `64K`), existing single-launch `gl_attn_prefill_mxfp8_sm120` runs byte-for-byte unchanged (`106K` `105,990` runs `2` slabs of `65,536` + `40,454` — A/B threshold `98,304` vs `114,688` so `106K` also picks whichever is faster!).
  2. **L2-Resident Slab Geometry (`K_SLAB = 65,536` keys = `2,048` 32-key blocks = **`16.50 MiB`** per KV head, `< 52%` of GB10's `32 MiB` L2):**
     - Loop `kh ∈ 0..nkv` (`0, 1`) on the outer axis and `slab_lo = 0, 65536, 131072, ...` (`slab_hi = min(known_pos0 + m - 1, slab_lo + 65535)`) on the inner axis, launching `grid = [gx, 1, 1], block = [256, 1, 1]` (`REG <= 128, STACK: 0`, **`2 CTAs/SM` preserved!**).
     - Because all `gx <= 512` CTAs in a launch access **only one `16.50 MiB` KV slab of one KV head `kh`**, Wave 1 (`96` CTAs) loads the `16.50 MiB` slab from LPDDR5x once (`~75 µs`) and Waves 2..6 hit **100% in the `32 MiB` L2 cache at `7,155 GB/s`**, cutting `450K` KV DRAM reads from `~49 TB` (`224 s`) down to `~0.9 TB` (`~4 s` DRAM + `~48 s` `QMMA.MXFP8.16832` Tensor Core compute = **`~55–65 s` total attention -> `450K` prefill in `~155–175 s` = `2,550–2,900 tok/s`**!).
  3. **Zero-Allocation Running `(M, l, O)` Accumulator:**
     - Reuse the already-allocated `self.scratch.d_part_o` (`max_rows * nh * 128 * 4 B` = `64 MiB` at `chunk = 4,096`, since `part_rows_cap >= max_rows`, `glimmer.rs:798, 822`) and `self.scratch.d_part_ml` (`max_rows * nh * 8 B` = `1 MiB`)!
     - For query row `(tok, q_hd)` with causal limit `qpos = known_pos0 + tok`:
       - If `slab_lo > qpos`: CTA exits immediately (`0` work for upper-triangle slabs!).
       - `is_first_slab = (slab_lo == 0)`; `is_last_slab = (slab_hi >= qpos)`.
       - If `!is_first_slab`, preload `(M_prev, l_prev)` from `d_part_ml` and `O_prev[128]` from `d_part_o` (or merge `(M_slab, l_slab, O_slab)` with `(M_prev, l_prev, O_prev)` once in the epilogue after the `k0` loop so the inner loop holds `0` extra registers!).
       - **Epilogue merge (keeps inner-loop register count `<= 128`!):** Compute `(M_slab, l_slab, o_slab)` over `[slab_lo .. min(slab_hi, qpos)]` with the **exact same** inner loop as `gl_attn_prefill_mxfp8_sm120`. In the epilogue:
         - If `!is_first_slab`, read `(M_prev, l_prev)` and `O_prev`, rescale `alpha_prev = exp2f(M_prev - M_new)`, `alpha_slab = exp2f(M_slab - M_new)`, `O_combined = alpha_prev * O_prev + alpha_slab * o_slab`, `l_combined = alpha_prev * l_prev + alpha_slab * l_slab`.
         - If `is_last_slab`, normalize `O_combined / l_combined` and write final `BF16` / `F32` `q_out` directly! Else write `(M_combined, l_combined)` to `d_part_ml` and unnormalized `O_combined` to `d_part_o`.

---

## 6. Verification & Acceptance Gates

1. **Compiler & Resource Gate:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` (excluding Vulkan shader crates if `glslc` absent, i.e. `-p cuda -p serve -p lunatic-cli`), plus `cuobjdump --dump-resource-usage` verifying **`STACK: 0` (`0` spills)** across all `.cubin`s on `sm_121a` and **`REG <= 128`** on `qsc_gemm_nvfp4_w4a16_rep_m64_sm120`, `gl_attn_paged_batched_gqa16_tc_part`, `gl_attn_prefill_mxfp8_slab_sm120`.
2. **Exact Parity & Unit/Integration Tests (`-- --test-threads=1` on `sparky1`):**
   - `qsc_parity`: `M = 1, 33, 64, 128, 256` `launch_nvfp4_w4a16_greedy_argmax` bit-identical to `M = 1` per-row argmax and `Q8_0` Split-K parity.
   - `glimmer_cuda_parity` & `glimmer_multislot_parity`: single-slot vs multi-slot (`C = 2, 4, 8, 16`) batched tree verify synthetic bit-exact token match and slot-order invariance across page boundaries (`pos` crossing `256` and SWA `2,048` wrap), plus real-30B cross-batch `x16 == solo` bit-exact verification under `LUNATIC_NO_W4A4_ATTN_PREFILL=1 LUNATIC_NO_BF16_PREFILL_H=1` and `24/24` concurrent quality under default `W4A4` (`m >= 128`).
   - `gl_attn_prefill_mxfp8_slab_sm120` parity test at `pos0 = 131,072` (`3` slabs) vs single-pass `gl_attn_prefill_mxfp8_sm120` (`max_abs_diff < 1e-3`, `100%` top-1 logit agreement) + `128K` NIAH `PASS`.
   - `serve` HTTP unit tests for `"ignore_eos": true | false` on `/v1/completions` and `/v1/chat/completions`.
   - `scripts/glimmer_quality.py`: **`24 / 24` identical replies and finish reasons** vs `--no-draft` on both `C = 1` and `--slots 16`.
3. **8-Metric Benchmark Gate on `sparky1` (must beat TensorFold `release-v2` on all 8):**
   - Cold prefill `4K` (`> 3,324`), `32K` (`> 3,279`), `106K` (`> 2,512`), `450K` (`> 1,542`).
   - Single-stream `Code ×1` (`fibonacci-raw`, `> 103.9 tok/s`) & `Chat ×1` (`gpu-chat`, `> 59.3 tok/s`), plus `scripts/compare_glimmer.py` (`code`, `prose`, `copy`).
   - Concurrent `16× Code` (`> 1,090 agg` & `> 1,192 steady`) & `16× Chat` (`> 694 agg`), plus `C = 1..64` check on `scripts/bench_glimmer_concurrency.py`.
