# Muse Glimmer 1.5 `sm_121a` (`NVIDIA GB10`) Final `4K`–`64K` Prefill Overtake & Paged Multi-Slot Batched `DFlash-2` Concurrency (`C = 2..64`) Implementation Plan (Phase 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close every remaining benchmark gap on **1× NVIDIA DGX Spark (`GB10`, `sm_121a`)** for **Meta Muse Glimmer 1.5 30B** — pushing `4K`–`64K` cold prefill past `4,700–5,000+ / 3,950+ / 3,450+ tok/s` (`> 2,850 tok/s` @ `128K`) and shipping `256`-token paged Global KV + multi-slot batched `DFlash-2` concurrency (`--slots 2..64`, `T = 0` greedy & `T > 0` sampled) overtaking `TensorFold`, `PlusTen-AI`, `SGLang`, and `vLLM` while keeping `C = 1` 32-node tree, `BurstEdit`, decisions, and multimodal vision active on the same server.

**Architecture:** First (Task 1), switch `Sm::Sm121a` `m >= 128` intra-prefill residual `d_h` from `FP32` to `BF16` (`-50%` `d_h` DRAM traffic), vectorize `BF16` `gl_qk_norm_rope_kv`, harden `clamp_mxfp8_shadow` on SWA rewinds, and add a `16`-token/CTA (`256`-query) `gl_attn_prefill_mxfp8_q256_sm120` candidate. Next (Tasks 2–3), add an opt-in multi-slot pool (`n_slots >= 2`, `TP = 1`) to `GlimmerCuda` and `GlimmerDFlash2` using per-slot `2,112`-entry `FP16` SWA-2048 rings + shared `256`-token paged 13-layer Global KV & 5-layer `DFlash-2` draft KV pools (`4M–10M+` tokens on 128 GB GB10), unified `(row_slots[r], row_positions[r])` batched decode/verify kernels (`M = B` and `M = B * W`), batched `16×16` Viterbi `DFlash-2` drafting for both `T = 0` and `T > 0`, and full `serve` / `CLI` / `catalog` / `probe` integration.

**Tech Stack:** Rust, CUDA Driver API (`libcuda.so.1` via `dlopen`), `nvcc` PTX/cubin (`sm_121a`, `sm_120a`, `sm_86`), `OMMA.SF.16864` (`NVFP4`), `QMMA.SF.16832` (`MXFP8`), `HMMA.16816` (`FP16`).

**Spec:** `docs/superpowers/specs/2026-12-24-gb10-glimmer-multislot-overtake-design.md`

## Global Constraints

- **Zero external GPU libraries:** `dlopen("libcuda.so.1")` only — zero `cuBLAS`, zero `NCCL`, zero `libcudart`.
- **Zero register/stack spills on `sm_121a`:** Every kernel in `crates/cuda/cu/*.cu` must report `0 bytes stack frame, 0 spill stores, 0 spill loads` under `nvcc -arch=sm_121a -Xptxas=-v`.
- **3-arch compile & `sm_86` SMEM gate:** `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must pass (`<= 48 KiB` unguarded static SMEM on `sm_86`, or `#if LF_ARCH >= 1200` + `needs_100k_smem` registration in `crates/cuda/src/runtime.rs`).
- **Zero `C = 1` regression:** `--slots 1` (and `q_len == 1` text, multimodal vision, `BurstEdit`, `/v1/decisions`, `/v1/systemone` traffic on a `--slots N` server!) must work without regression.
- **Catalog & Probe parity + live `sparky1` hygiene:** Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in lockstep; pass `-- --test-threads=1` to all GPU `cargo test` commands; run at most one `perf_glimmer` or `lunatic-local serve` process at a time; never delete `.qsc` sidecars under `/home/eran/models/glimmer-gb10`.

## Review Focus

1. **Multimodal `gl_prenorm_from_h_nvfp4_sm120` under `BF16` `d_h` (`GL_ELEM_FLAG_BF16_H`):** `EncodedImage` rows arrive in `FP32`; when `d_h` is `BF16` during `m >= 128` prefill, image spans written into `d_h` must be stored as `BF16` at `d_h_bf16 + row_off * n_embd * 2` so both `gl_prenorm_from_h_nvfp4_sm120` and layer 0's subsequent `gl_postnorm_res_prenorm_nvfp4_sm120` read `BF16` `d_h` consistently. Pinned in Task 1 (`glimmer_bf16_prefill_h_and_q256_fa3_text_mm_parity`).
2. **Paged Global KV leak-freedom & graceful pool exhaustion:** Repeatedly admitting, growing across `256`-token page boundaries, and resetting slots on a small bounded page pool must return `free_pages == total_pages` with zero leak, and an oversized request exceeding remaining free pages must return a clean `Err` without corrupting already-active slots. Pinned in Task 2 (`glimmer_multislot_page_pool_no_leak_and_graceful_exhaustion`).
3. **Zero cross-slot KV leakage across `256`-token Global KV pages and `2,048`-token SWA wrap:** Decoding 4 heterogeneous slots (`[2150, 19, 520, 145]` prompt tokens) in forward vs reversed slot assignment must yield `0` token differences and match single-slot `C = 1` greedy outputs token-for-token. Pinned in Task 2 (`glimmer_multislot_paged_decode_matches_single_slot_and_is_slot_order_invariant`).
4. **Batched `DFlash-2` (`M = B * W`) intra-slot causal mask & unaccepted tail overwrite (`acc_len < W`):** Candidate `wi` (`0..W`) of slot `bi` must attend only to `[0 .. base_pos[bi] + wi]` of slot `bi`, and advancing slot `bi`'s cursor by `acc_len < W` must cleanly overwrite unaccepted `acc_len..W` target & draft KV entries on the next round, matching `C = 1` greedy decode bit-for-bit. Pinned in Task 3 (`glimmer_multislot_batched_dflash2_greedy_and_sampled_parity`).
5. **`C = 1` tree, `/v1/decisions`, and multimodal vision compatibility on a `--slots N` (`N >= 2`) server:** `serve` routes `q_len == 1`, multimodal (`has_queued_mm`), and `/v1/decisions` requests to `C = 1` engine methods, so `GlimmerCuda` with `n_slots >= 2` must keep `C = 1` methods (`chat_stream_with_prediction`, `eval_logits`, `eval_logits_mm`, `chat_stream_mm`) operational when no multi-slot batch wave is active! Pinned in Task 3 (`glimmer_multislot_c1_interleaving_parity`).

---

### Task 1: Final `4K`–`64K` Cold Prefill Overtake (`BF16` Intra-Prefill `d_h`, Vectorized `BF16` `gl_qk_norm_rope_kv`, `16`-Tok `MXFP8` FA3 Candidate & `clamp_mxfp8_shadow` Fix)

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - `BF16` intra-prefill `d_h` mode (`!LUNATIC_NO_BF16_PREFILL_H`) on `Sm::Sm121a` `m >= 128` across `gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120`, `gl_prenorm_from_h_nvfp4_sm120`, `gl_postnorm_res_prenorm_nvfp4_sm120`, and `gl_postnorm_res_tap_prenorm_nvfp4_sm120`.
  - Vectorized (`uint2`/`uint4`) `BF16` `gl_qk_norm_rope_kv`.
  - `gl_attn_prefill_mxfp8_q256_sm120` (`16` tokens = `256` queries/CTA, `512` threads, `16.9 KiB` SMEM, `0` spills, controllable via `LUNATIC_MXFP8_FA3_Q256=0|1`, default tuned by GPU micro-timing on `Sm::Sm121a`).
  - Fixed `clamp_mxfp8_shadow(pos)` (`mxfp8_swa_valid_pos = 0` whenever `ps > pos`) + synced bit-19/20 doc comment in `crates/cuda/src/params.rs`.

- [ ] **Step 1: Add failing `glimmer_bf16_prefill_h_and_q256_fa3_text_mm_parity` test in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Test on an 8-layer repacked `NVFP4` Glimmer + `DFlash-2` toy model (`m = 300`, `chunk = 160`, `n_swa = 64`):
1. `BF16` `d_h` prefill vs `LUNATIC_NO_BF16_PREFILL_H=1` (`FP32` `d_h`) on both text `eval_logits` and unaligned/chunk-straddling multimodal `eval_logits_mm` (`[Text(70), Image(80), Text(150)]`): `cosine_sim > 0.9995`, top-1 match, and `32/32` `DFlash-2` tree greedy parity vs `--no-draft`.
2. `gl_attn_prefill_mxfp8_q256_sm120` (`LUNATIC_MXFP8_FA3_Q256=1`) vs `8`-token `gl_attn_prefill_mxfp8_sm120` (`LUNATIC_MXFP8_FA3_Q256=0`): `cosine_sim > 0.9999`, `max_abs < 2e-3` across odd/tail `m` (`128, 140, 160, 300`) and SWA wrap.
3. Backward in-place SWA rewind hazard (`step_m1` rewind after `!already_live` `PrefixSlot` restore > `n_swa`): assert `mxfp8_shadow_valid_pos().1 == 0` right after backward rewind and exact subsequent prefill parity.

- [ ] **Step 2: Implement `BF16` `d_h` prefill mode, vectorized `BF16` `gl_qk_norm_rope_kv`, `gl_attn_prefill_mxfp8_q256_sm120`, and `clamp_mxfp8_shadow` fix**

1. In `crates/cuda/cu/glimmer_ops.cu` (`#if LF_ARCH >= 1200`, `0` spills):
   - Add `#define GL_ELEM_FLAG_BF16_H (1 << 17)` (check all existing `tap_or_flags` bits in `glimmer_ops.cu` first so there is zero collision with `tap_slot`, `fused`, `BF16_IN` `(1 << 16)`, etc.!) across `gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120`, `gl_prenorm_from_h_nvfp4_sm120`, `gl_postnorm_res_prenorm_nvfp4_sm120`, and `gl_postnorm_res_tap_prenorm_nvfp4_sm120`, reading and writing `d_h` as `BF16` (`uint4` = 8 `bf16`s per lane!). In `launch_trunk_body_mm` (`crates/cuda/src/glimmer.rs`), when `bf16_h` is active and multimodal image spans exist, convert the span's `FP32` `EncodedImage` floats to `BF16` (`u16`) before `write_async` into `d_h + row_off * n_embd * 2`!
   - Vectorize `gl_qk_norm_rope_kv`'s `bf16_io` branch (`uint2`/`uint4` loads & stores for `Q`, `K`, `V`, `q_out`, and `FP16` KV cache).
   - Implement `gl_attn_prefill_mxfp8_q256_sm120` (`__launch_bounds__(512, 1)` or `(512, 2)` if `<= 64` regs — pick whichever compiles with **`0` spills** and wins live GB10 timing at `M = 4096, pos0 = 0..28672`!).
2. In `crates/cuda/src/glimmer.rs` & `crates/cuda/src/params.rs`:
   - Fix `clamp_mxfp8_shadow`: reset `mxfp8_swa_valid_pos` to `0` whenever `ps > pos`.
   - Sync the `split_k_and_flags` bit comment in `params.rs:2479`.

- [ ] **Step 3: Verify `0` spills on `sm_121a`, 3-arch compile, and `glimmer_cuda_parity` + `glimmer_vision_parity`**

Run:
```bash
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/gl_sm121a.cubin 2>&1 | grep -E "spill stores|stack frame" | grep -v "0 bytes" || echo "ZERO_SPILLS_OK"
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity --test glimmer_vision_parity -- --test-threads=1
```
Expected: `ZERO_SPILLS_OK`, 3-arch check clean, all tests PASS.

- [ ] **Step 4: Commit Task 1**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer.rs crates/cuda/src/params.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): BF16 intra-prefill residual d_h, vectorized QK-norm & 16-tok MXFP8 FA3"
```

---

### Task 2: Paged 13-Layer Global KV Pool (`PAGE_SIZE = 256`) + Per-Slot SWA-2048 Ring + Multi-Slot Batched Prefill & Decode (`GlimmerCuda`, `n_slots >= 2`)

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer.rs`
- Create: `crates/cuda/tests/glimmer_multislot_parity.rs`

**Interfaces:**
- Produces on `GlimmerCuda`:
  - `GlimmerCuda::open_with_tp_and_slots(..., n_slots: usize)` (`n_slots == 1` keeps existing single-slot allocation 100% unchanged; `n_slots >= 2` allocates both the `C = 1` fast-path state [or slot-0 fast path] AND the `GlimmerMultiSlotPool` with `n_slots` `2,112`-entry `FP16` SWA rings + shared `256`-token paged 13-layer Global KV pool `FP16` / `--kv-q8`, sizing `max_m` scratch up to `eff_chunk.max((n_slots * 16).min(512))`!).
  - `pub fn num_slots(&self) -> usize`
  - `pub fn slot_ctx_cap(&self) -> usize`
  - `pub fn free_global_kv_pages(&self) -> Option<(usize, usize)>` (`(free_pages, total_pages)`)
  - `pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()>`
  - `pub fn prefill_ragged_slots(&mut self, reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)]) -> Result<Vec<u32>>`
  - `pub fn step_batched_slots(&mut self, slot_ids: &[usize], toks: &[u32], positions: &[usize], samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>`

- [ ] **Step 1: Create `crates/cuda/tests/glimmer_multislot_parity.rs` with failing page-pool & multi-slot decode parity tests**

Write tests on a repacked `NVFP4` (and `Q4_K` / `Q8_0`) toy `GlimmerCuda` (`n_swa = 64`, `ctx = 1024`, `n_slots = 8`):
1. `glimmer_multislot_paged_decode_matches_single_slot_and_is_slot_order_invariant`:
   - Admit 4 prompts of heterogeneous lengths `[19, 145, 520, 710]` (crossing `256`-token Global KV page boundaries AND `n_swa = 64` SWA ring wrap!) into slots `[0, 2, 5, 7]`, run `prefill_ragged_slots` + `24` steps of `step_batched_slots` (`T = 0` greedy), and assert **100% exact token-for-token equality** with single-slot (`n_slots = 1`) greedy generation on every prompt!
   - Re-run with reversed slot mapping `[7, 5, 2, 0]` and assert `0` token differences; also test `T = 0.6` seeded sampling per slot (`seed` reproducibility invariant to neighboring slots!).
2. `glimmer_multislot_page_pool_no_leak_and_graceful_exhaustion`:
   - Constrain pool via `LUNATIC_KV_POOL_PAGES=12` (`12 * 256 = 3,072` Global KV tokens), run 10 waves of admitting 4 slots (`600` tokens each = `3` pages/slot = `12` pages total), stepping across a `256`-token boundary, and calling `reset_seq_slot`: assert `free_pages == 12` when all slots reset, and attempting to admit a 5th `600`-token slot while 12 pages are in use returns `Err` cleanly without corrupting the 4 active slots!

- [ ] **Step 2: Implement `GlimmerMultiSlotPool`, `gl_qk_norm_rope_kv_paged_batched`, `gl_attn_paged_batched_gqa16_tc_part`, `prefill_ragged_slots`, and `step_batched_slots`**

1. In `crates/cuda/cu/glimmer_ops.cu` (`0` spills, `<= 48 KiB` SMEM on `sm_86` or `#if LF_ARCH >= 1200` + `runtime.rs` `needs_100k_smem`):
   - Implement `gl_qk_norm_rope_kv_paged_batched`: for each row `r in 0..m`, reads `slot_id = row_slots[r]` and `pos = row_positions[r]`, applies QK-norm + NeoX RoPE (`pos`), writes `q_out[r]`, and stores `K, V` into:
     - SWA layer (`n_swa > 0`): `swa_slots[((slot_id * n_swa_layers + layer_slot) * swa_ring_len + (pos % swa_ring_len)) * stride]` (`FP16`);
     - Global layer (`n_swa == 0`): `phys_page = page_table[slot_id * max_pages_per_slot + (pos >> 8)]`, offset `pos & 255` inside `glob_pages[((phys_page * n_glob_layers + layer_slot) * 256 + (pos & 255)) * stride]` (`FP16` or `Q8_0`).
   - Implement `gl_attn_paged_batched_gqa16_tc_part` (`256` threads, `2 CTAs/SM`, `grid = [m, n_kv, split_k]`):
     - CTA `(r, kh, sk)` handles all `16` GQA query heads of row `r` (`1` `m16` Tensor-Core tile per CTA — ZERO wasted query rows across slots even when `B` slots are completely independent!!), reading `slot_id = row_slots[r]` and `q_pos = row_positions[r]`, streaming `32`-key tiles (`k0..k0+32 <= q_pos`, looking up `phys_page = page_table[slot_id * max_pages_per_slot + (k0 >> 8)]` once every `8` tiles = `256` tokens!) via 2-stage `cp.async.cg` + `gl_mma_f16_m16n8k16`, reduced by existing `gl_attn_reduce_gate_q8` (`m` rows)!
     - Note why `(r, kh, sk)` with `16` GQA heads of row `r` in one `m16` tile is **genius** for Glimmer (`32Q : 2KV`, `group = 16`): `group == 16` fills an `m16n8k16` Tensor-Core tile at **`100.0%` tile utilization for a SINGLE row `r`**! So `r` can come from ANY slot at ANY position (`M = B` plain decode OR `M = B * W` speculative verify OR ragged short-prompt prefill!) with **ZERO cross-row KV sharing assumptions and `100%` Tensor-Core efficiency**!
2. In `crates/cuda/src/glimmer.rs`:
   - Build `GlimmerMultiSlotPool` (`n_slots >= 2`, `TP = 1`) managing `free_pages: Vec<i32>`, per-slot `slot_pages: Vec<Vec<i32>>`, device `d_page_table`, `d_row_slots`, `d_row_positions`, `d_swa_slots`, and `d_glob_pages` (`LUNATIC_KV_POOL_PAGES` / `LUNATIC_KV_POOL_GB` overrides + smart UMA/VRAM auto-sizing).
   - Implement `reset_seq_slot`, `prefill_ragged_slots` (chunking long prompts in `<= 2,048`-token slices per slot or packing multiple short prompts together into `(row_slots, row_positions)`!), and `step_batched_slots` (using fused `NVFP4` argmax when all rows are greedy, or `d_logits` + `ink2_sample_rows_f32` / seeded host/GPU sampler when any row has `temp > 0`).

- [ ] **Step 3: Verify `0` spills on `sm_121a`, 3-arch check, and `glimmer_multislot_parity` + `glimmer_cuda_parity`**

Run:
```bash
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/gl_sm121a.cubin 2>&1 | grep -E "spill stores|stack frame" | grep -v "0 bytes" || echo "ZERO_SPILLS_OK"
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_multislot_parity --test glimmer_cuda_parity -- --test-threads=1
```
Expected: `ZERO_SPILLS_OK`, 3-arch check clean, 100% PASS.

- [ ] **Step 4: Commit Task 2**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer.rs crates/cuda/src/runtime.rs crates/cuda/tests/glimmer_multislot_parity.rs
git commit -m "feat(cuda,glimmer): 256-tok paged Global KV pool & multi-slot batched prefill/decode"
```

---

### Task 3: Multi-Slot Paged Batched `DFlash-2` Speculative Decoding (`T = 0` Greedy & `T > 0` Sampled) + `serve` / `CLI` / `catalog` / `probe` Wiring

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu` (and/or `crates/cuda/cu/dflash_ops.cu`)
- Modify: `crates/cuda/src/glimmer_dflash2.rs`
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `crates/cuda/tests/glimmer_multislot_parity.rs`

**Interfaces:**
- Consumes: Task 2's `GlimmerMultiSlotPool` and `(row_slots[r], row_positions[r])` batched target trunk (`M = B * W <= 512`).
- Produces:
  - Multi-slot paged `GlimmerDFlash2` (`256`-token draft KV pages + per-slot 4-token conv state + per-slot conditioning tap, batched `[B * W]` `DFlash-2` proposal + parallel `16×16` Viterbi DP for `W in {8, 16}`).
  - `GlimmerCuda::can_batched_spec_with_samples(&self, slot_ids: &[usize], positions: &[usize], samples: &[Option<(CudaSampleCfg, u64)>]) -> bool`
  - `GlimmerCuda::step_batched_spec_slots_with_samples(&mut self, slot_ids: &[usize], toks: &[u32], positions: &[usize], samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<Vec<u32>>>` (supporting both `T = 0` lossless greedy verification and `T > 0` exact Leviathan/Chen rejection sampling!)
  - Full `--slots N` wiring in `crates/serve/src/lib.rs`, `crates/cli/src/main.rs`, `crates/cli/src/catalog.rs`, and `crates/cli/src/probe.rs` (keeping `catalog.rs` and `probe.rs` in lockstep!).

- [ ] **Step 1: Extend `crates/cuda/tests/glimmer_multislot_parity.rs` with failing batched `DFlash-2` (`T = 0` & `T > 0`) and `C = 1` interleaving tests**

Add:
1. `glimmer_multislot_batched_dflash2_greedy_and_sampled_parity`:
   - Open toy `NVFP4` `GlimmerCuda` + `DFlash-2` with `n_slots = 8`.
   - Admit 4 heterogeneous requests (`[25, 140, 310, 520]` tokens), run `prefill_ragged_slots` + `step_batched_spec_slots_with_samples` (`T = 0` greedy, testing both `W = 16` and `LUNATIC_GLIMMER_BATCH_DRAFT_W=8`): assert **100% exact token-for-token parity** against single-slot greedy decode on all 4 slots AND `tot_emitted > 4 * rounds` (proving genuine multi-token `DFlash-2` draft acceptances!).
   - Test `T = 0.6` seeded sampling (`step_batched_spec_slots_with_samples` with `Some((CudaSampleCfg { temp: 0.6, top_k: 64, top_p: 0.95, min_p: 0.0 }, seed))`), verifying deterministic valid multi-token outputs and clean slot retirement + re-admission without page leaks.
2. `glimmer_multislot_c1_interleaving_parity`:
   - On the same `n_slots = 8` engine, verify `C = 1` calls (`chat_stream_with_prediction`, `eval_logits`, `eval_logits_mm`, `chat_stream_mm`) work cleanly before and after a multi-slot batched wave!

- [ ] **Step 2: Implement multi-slot paged `GlimmerDFlash2` batched proposal + `[B * W]` target verification (`T = 0` & `T > 0`)**

1. In `crates/cuda/src/glimmer_dflash2.rs` & `crates/cuda/cu/glimmer_ops.cu` (`0` spills):
   - Add multi-slot paged draft KV (`PAGE_SIZE = 256`, `5` layers × `2` KV heads × `128` dim × `FP16` = `1.25 MiB/page`) + per-slot 4-token conv history + per-slot last target tap `[n_slots, 5 * 6656]` (`BF16`).
   - Implement batched `[B * W]` `DFlash-2` forward pass (`W = 16` for `B <= 16`, `W = 8` for `17 <= B <= 64`, overrideable via `LUNATIC_GLIMMER_BATCH_DRAFT_W`):
     - All `B` slots run all 5 `DFlash-2` linear/MLP projections in **ONE `[B * W, ...]` GEMM wave**!
     - Per-slot non-causal-within-`W` block attention (`CTA (r, kh)` where `bi = r / W`, attending to slot `bi`'s `[0..pos[bi])` draft KV pages + all `W` rows `[bi * W .. bi * W + W)` of slot `bi`, `0` cross-slot leakage!).
     - Shortlist projection + top-16 extraction + `B` parallel `16×16` Viterbi Bellman DP chains (`gamma = 0.20`), returning each slot's `[W]` candidate tokens `[anchor, d_1, ..., d_{W-1}]` (plus draft `q` distribution over shortlist / top-k for `T > 0` Leviathan/Chen rejection sampling!).
   - Implement batched `commit_accepted_slots` committing each slot `bi`'s `1..=W` accepted tokens & target taps into slot `bi`'s draft KV pages + conv ring.
2. In `crates/cuda/src/glimmer.rs`:
   - Implement `can_batched_spec_with_samples` and `step_batched_spec_slots_with_samples`:
     - Pack `[B * W]` `(row_slots, row_positions, cand_toks)` (`row_slots[bi * W + wi] = slot_ids[bi]`, `row_positions[bi * W + wi] = positions[bi] + wi`), allocate any needed Global KV page when `(positions[bi] + W - 1) >> 8` crosses a `256`-token boundary, and run **ONE `[B * W]` 52-layer target trunk pass** (`W4A4`/`W4A16` single-sweep for `M <= 64`, or `330-TFLOPS` `W4A4 + BF16` for `M >= 128` — note attention uses `gl_attn_paged_batched_gqa16_tc_part` for all `M = B * W`!) recording `[B * W, 5, 6656]` `BF16` taps!
     - Verify greedy slots via fused `NVFP4` argmax (`0` `d_logits` write when all slots are greedy!) and sampled slots (`temp > 0`) via exact Leviathan/Chen speculative rejection sampling, advance `T > 0` slot RNG seeds deterministically per emitted token, and commit accepted taps to `GlimmerDFlash2`!
3. In `crates/serve/src/lib.rs`, `crates/cli/src/main.rs`, `crates/cli/src/catalog.rs`, & `crates/cli/src/probe.rs`:
   - Plumb `slots` into `GlimmerCuda::open_with_tp_and_slots` (`TP = 1`; reject `--slots > 1` with `--tp > 1`), return `r.num_slots()` from `CudaGraph::Glimmer(r)` in `CudaGraph::num_slots()`, wire `CudaGraph::Glimmer(r)` in `reset_seq_slot`, `prefill_ragged_slots`, `step_batched_slots`, `can_batched_spec` / `can_batched_spec_with_samples`, and `step_batched_spec_slots` / `step_batched_spec_slots_with_samples` (activating batched spec in `drain_generation_queue` for `T > 0` sampled requests too when `runner.can_batched_spec_with_samples(...)` is true, advancing `st.sample` seed by `BATCH_SEED_STEP * emitted_in_round`!).
   - Update `crates/cli/src/probe.rs` (remove the `opts.slots != 1` filter on `muse-glimmer` for `CUDA_HW` at `tp == 1`, keeping Metal/Vulkan & `tp > 1` at `slots == 1`) and `crates/cli/src/catalog.rs` (`glimmer_kv_gib` / notes) in strict lockstep, with CLI unit tests!

- [ ] **Step 3: Verify `0` spills on `sm_121a`, 3-arch check, and all CUDA + serve + CLI tests**

Run:
```bash
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
for f in crates/cuda/cu/glimmer_ops.cu crates/cuda/cu/dflash_ops.cu; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v "$f" -o /tmp/check.cubin
done 2>&1 | grep -E "spill stores|stack frame" | grep -v "0 bytes" || echo "ZERO_SPILLS_OK"
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p lunatic-local -p serve --lib -- --test-threads=1
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_multislot_parity --test glimmer_cuda_parity --test glimmer_vision_parity -- --test-threads=1
```
Expected: `ZERO_SPILLS_OK`, 3-arch check clean, 100% PASS.

- [ ] **Step 4: Commit Task 3**

```bash
git add crates/cuda/ crates/serve/src/lib.rs crates/cli/src/
git commit -m "feat(glimmer,serve,cli): multi-slot paged batched DFlash-2 (C=2..64, T>=0) & CLI probe/catalog support"
```

---

### Task 4: Live `sparky1` (`NVIDIA GB10`) Full Scoreboard Sweep (`4K`–`256K` Prefill + `C = 1..64` Concurrency on Code & Prose + Vision + Quality) & Docs Update

**Files:**
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`
- Modify: `docs/BENCHMARKS.md`
- Modify: `AGENTS.md`
- Modify: `README.md`
- Modify (only if tuning adaptive `W` or `q256` threshold from live A/B): `crates/cuda/src/glimmer.rs`

**Interfaces:**
- Consumes: Tasks 1–3 built in `--release` (`lunatic-local` & `perf_glimmer`) on `/home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4`.
- Produces: Complete live-verified `sparky1` (`GB10`) benchmark matrix covering `C = 1` decode, `BurstEdit`, `2K`–`256K` cold prefill, `C = 1, 2, 4, 8, 16, 32, 64` HTTP concurrency (`Code` & `Prose`, `T = 0` & `T = 0.6`/`1.0`, `0` errors), multimodal vision, NIAH, and `24/24` quality, documented across all 4 Markdown files.

- [ ] **Step 1: Build release binaries & audit `0` `ptxas` spills across ALL `.cu` files on `sm_121a`**

Run:
```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
for f in crates/cuda/cu/*.cu; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v "$f" -o /tmp/check.cubin
done 2>&1 | grep -E "spill stores|stack frame" | grep -v "0 bytes" || echo "ALL_CUBINS_ZERO_SPILLS"
./target/release/perf_glimmer --model /home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --gpu-parity
```
Expected: `ALL_CUBINS_ZERO_SPILLS`, `16/16, 32/32, 64/64` `--gpu-parity`.

- [ ] **Step 2: Run `4K`–`256K` prefill A/B + live HTTP `--slots 64` `C = 1..64` concurrency sweep (`Code` & `Prose`, `T = 0` & `T > 0`) + NIAH / Quality / Vision gates on `sparky1`**

1. **Cold Prefill Overtake A/B (`2K`–`256K`):**
   - A/B `BF16` `d_h` (`LUNATIC_NO_BF16_PREFILL_H=1` vs default) and `gl_attn_prefill_mxfp8_q256_sm120` (`LUNATIC_MXFP8_FA3_Q256=1` vs `0`) at `4K`, `32K`, `64K`, and `128K`, pinning whichever wins wall-clock A/B, then record `512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144` cold prefill `tok/s` & `ms`, plus `--niah 32768`, `--niah 131072`, and `--pp 32768 --prefix-test` (`16/16`).
2. **Multi-Stream HTTP Concurrency Sweep (`C = 1, 2, 4, 8, 16, 32, 64`, `0` errors!):**
   - Start `./target/release/lunatic-local serve /home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --host 127.0.0.1 --port 18096 --ctx 131072 --slots 64` (check `probe --ctx 131072 --slots 64` too!).
   - Also check `LUNATIC_GLIMMER_BATCH_DRAFT_W=8` vs `16` at `C = 8, 16, 32` and pin the optimal default threshold in `glimmer.rs` if needed!
   - Measure concurrent HTTP streaming (`512` output tokens/req, `reasoning_effort: "low"` and `"none"`) across **`C = 1, 2, 4, 8, 16, 32, 64`** for:
     - **Coding prompts** (`T = 0.0` matching `SGLang` sweep AND `T = 0.6` / `T = 1.0` matching `vLLM` sweep): record Aggregate `tok/s`, Per-Stream Median `tok/s`, Median TTFT, `0` errors, and `MemAvailable`.
     - **Prose prompts** (`T = 0.6` / `T = 1.0` matching `TensorFold` & `vLLM` sweeps): record Aggregate `tok/s`, Per-Stream Median `tok/s`, Median TTFT, `0` errors.
   - On the **same** `--slots 64` server, verify `C = 1` `scripts/glimmer_quality.py` (`24/24`), `/v1/decisions`, and a `784×560` multimodal receipt-OCR image request all succeed cleanly! Kill server cleanly afterwards.

- [ ] **Step 3: Update docs (including minor wording syncs from Phase 2 review), run final tests, and commit**

Update `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` (including fixing the `65 <= M <= 127 MXFP8` wording on line 8), `docs/BENCHMARKS.md`, `AGENTS.md`, and `README.md` with the new `2K`–`256K` prefill numbers and the `C = 1..64` multi-slot paged `DFlash-2` concurrency table.

Run:
```bash
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p lunatic-local -p serve --lib -- --test-threads=1
cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity --test glimmer_cuda_parity --test glimmer_vision_parity --test glimmer_multislot_parity -- --test-threads=1
```

Commit:
```bash
git add recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md docs/BENCHMARKS.md AGENTS.md README.md
git commit -m "perf,docs(glimmer,dgx-spark): GB10 C=1..64 paged batched DFlash-2 & 4K-256K prefill benchmarks"
```
