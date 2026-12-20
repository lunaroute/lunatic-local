# NemoChonk 95B Maximum-Context (`256K` – `1M`) Optimization Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Squeeze maximum context-length (`128K` -> `256K` -> `512K` -> `1,048,576` [`1M`]) VRAM efficiency, cold prefill throughput, warm append-hit TTFT, and decode throughput for `mistralai/NemoChonk-Nano-95B-A7B-Preview` on a single `96 GB` `NVIDIA RTX PRO 6000` (`sm_120a`).

**Architecture:**
1. **`BF16`-Ordered `uint16_t` (`ord16`) Strip-Mined `DSA` Score Pipeline (`-7.75 GiB` VRAM at `1M` Context & `-50%` Score Bandwidth)**:
   - Store `DSA` indexer scores as monotonic `16`-bit `BF16`-ordered `uint16_t` (`ord16`, matching Mistral's `bfloat16` `fp8_indexer` precision) and strip-mine `DSA` `(indexer_scores + topk)` in `DSA_SCORE_STRIP_M = 128`-token strips so `ws.dsa_scores` at `--ctx 1048576` (`1M`) shrinks **`32x` from `8.00 GiB` to `256 MiB`** (keeping `dsa_scores` `100%` inside `RTX PRO 6000`'s `96 MiB` L2 cache up to `384K` context!).
2. **All-`M` (`M = 1..4` Decode + Prefill) `128`-Key Coalesced `QMMA.SF.16832` FP8 Tensor-Core `DSA` Indexer (`nc_dsa_indexer_scores_tc_u16`)**:
   - Replace the stride-`132`-byte uncoalesced `M < 8` scalar decode indexer with a `128`-key (`4 x 32`-key register-cached `sm_q`) `QMMA.SF.16832` Tensor-Core kernel for **all** `m >= 1` (`seq_cap >= 256`), reading `138.4 MiB` of `idx_cache` at `1M` context **once** across all `1..4` MTP verify tokens with `100%` coalesced `128`-byte cache-line loads (`3x-4x` less DRAM traffic & zero sector amplification).
3. **Zero-Overflow Contiguous `64`-SM `uint4`-Vectorized `ord16` Parallel `Top-2048` (`nc_dsa_topk_par_u16_*`) & 2-Pass Prefill `Top-2048` (`nc_dsa_topk_select_u16`) + Adaptive CUDA-Graph Horizon Bucketing**:
   - Partition `[0, valid_len)` into `64` contiguous slices using `uint4` (`8` scores/load) reads and parallel 64-SM deterministic ascending-index tie emission (eliminating the `max_ties = 8192` single-SM fallback at `256K–1M` sparse ReLU ties) and cut prefill Top-K passes from `6` (`24 B/key`) to `3` (`6 B/key`, `4x` less traffic).
   - Scale CUDA-Graph horizon buckets (`2K` `<32K`, `8K` `<256K`, `32K` `>=256K`) and add `--maxctx-bench 131072,262144,524288,1048576` + `--niah 262144` verification.

---

### Task 1: `ord16` `128`-Key `QMMA` `DSA` Indexer (`M >= 1`), Zero-Overflow Contiguous `64`-SM `u16` `Top-2048` & `32×` Smaller Strip-Mined `1M` Workspace

**Files:**
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/cu/nemochonk_ops.cu`
- Modify: `crates/cuda/src/nemochonk_runner.rs`
- Modify: `crates/cli/src/bin/perf_nemochonk.rs`
- Modify: `crates/cuda/tests/nemochonk_kernels.rs`
- Modify: `crates/cuda/tests/nemochonk_parity.rs`

- [ ] **Step 1 (RED):** Add failing GPU kernel & parity tests in `nemochonk_kernels.rs` (`nc_dsa_indexer_scores_tc_u16` at `m = 1, 3, 9` + `nc_dsa_topk_par_u16_*` with `> 16,384` sparse-zero ReLU ties > old `max_ties = 8192` matching exact ascending-index oracle + `nc_dsa_topk_select_u16`) and `nemochonk_parity.rs` (multi-strip `m > 128` prefill parity against CPU oracle).
- [ ] **Step 2 (GREEN):** Implement the `u16` indexer + `64`-SM contiguous parallel top-k + 2-pass prefill top-k kernels in `nemochonk_ops.cu`, wire `DSA_SCORE_STRIP_M = 128` strip-mining + adaptive `graph_seq_bucket` + `seed_synthetic_kv_pos` into `nemochonk_runner.rs`, and add `--maxctx-bench` to `perf_nemochonk.rs`.
- [ ] **Step 3:** Verify `0` `ptxas` stack/spill bytes and `0` `compute-sanitizer --tool memcheck` errors locally.

### Task 2: Live `RTX PRO 6000` (`sm_120a`, `96 GB`) `256K` Cold NIAH & `128K -> 256K -> 512K -> 1M` Active-Context Verification & Teardown

**Files:**
- Modify: `docs/superpowers/specs/2026-12-18-nemochonk-rtxpro6000-benchmarks.md`
- Modify: `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtxpro6000.md`
- Modify: `README.md`

- [ ] **Step 1:** Snapshot pre-existing Vast.ai instances (read-only), rent 1 healthy (`>= 1,400 GB/s` GDDR7 verified on boot) `RTX PRO 6000` (`96 GB`), verify `0` `sm_120a` stack/spill bytes and `0` `memcheck`/`racecheck` errors.
- [ ] **Step 2:** Run **`256K` (`262,144`-token) Cold Needle-in-a-Haystack**, **`16K–128K` `--agentic-bench`**, and **`128K -> 256K -> 512K -> 1,048,576` (`1M` Full Active Context!) `--maxctx-bench`** (measuring VRAM footprint, warm append-hit TTFT, and active-context decode `tok/s` up to `1,048,575` tokens!).
- [ ] **Step 3:** Sync logs locally, immediately destroy **only** the rented instance, and update benchmark docs + recipe + `README.md`.
