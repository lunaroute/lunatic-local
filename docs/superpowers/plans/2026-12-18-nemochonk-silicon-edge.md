# NemoChonk 95B `sm_120a` Silicon-Edge Push Plan (Prefill, Decode, Load & HTTP Agentic Loops)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) significantly further on `NVIDIA RTX PRO 6000` (`sm_120a`, 96 GB GDDR7) across **cold prefill (`4K`–`128K`)**, **short & long-context (`16K`–`128K`) decode**, **HTTP multi-turn tool-calling TTFT**, and **checkpoint load time**.

**Architecture:**
1. **`16`-Head Fused Tensor-Core MQA (`nc_dsa_sparse_mqa_tc16`) + Pre-Quantized `16×64` `QMMA` Prefill MoE + Parallel `nc_gdp_prep_tokens` (`8`-Way V-Sliced `GDP`)**:
   - Fuse all `16` MQA query heads of `(token, split)` into one CTA (`HMMA.16816.F32.BF16` on `sm_80+` / portable fallback on `sm_75`) so `528 B` `fp8_ds_mla` KV rows are streamed **once** instead of `16x` on both prefill and `16K–128K` decode.
   - Pre-quantize MoE prefill activations once (`nc_moe_quant_act_mxfp8`, eliminating `128x` redundant per-tile quantization) and widen `nc_moe_mxfp4_grouped_tc` to `16x64` (`2x` N-reuse).
   - Pre-normalize `GDP` `k`, `q`, `g`, `beta` in parallel across all SMs (`nc_gdp_prep_tokens`) and widen `nc_gdp_h3_recur` to `8` V-slices (`192` CTAs across 188 SMs, `float s[32]` halving register pressure).
2. **`L2::evict_first` + `HFMA2` `nc_moe_mxfp4_decode`, Single-Pass Register-Cached `nc_wide_write_read_rmsnorm`, On-GPU `nc_bf16_qscale_to_mxfp8` Loader, & `[/THINK]` Boundary Prefix Checkpoint**:
   - Protect `RTX PRO 6000`'s `96 MiB` L2 cache (`GDP` states + `DSA` caches) using `ld.global.nc.L1::no_allocate.L2::evict_first.v4.u32` on streaming `MXFP4` expert weights and `__hfma2` `FP16` SIMD inner loop.
   - Cache `mix1`/`mix2` in registers inside `nc_wide_write_read_rmsnorm` (`dim <= 4096`), eliminating the second 3-stream global read pass across 76 launches/step.
   - Convert `.qscale_weight`-paired `BF16` matrices on GPU (`nc_bf16_qscale_to_mxfp8`) during `NemoChonkWeights::load`.
   - Snapshot `NemoPrefixRing` automatically when `[/THINK]` (`token 35`) commits during generation so OpenAI/Anthropic multi-turn tool calls with synthetic `tool_call_id`s hit `100%` of `prompt + [THINK]...[/THINK]`.
3. **Live `RTX PRO 6000` (`sm_120a`) Verification & Before/After Benchmark Report**:
   - Verify `0` `ptxas` stack/spill bytes, `0` `compute-sanitizer` `memcheck`/`racecheck` errors, `100%` SHA-256 `M=1` vs `MTP` parity, and measure load time, `pp4096`, `tg256`, `128K` NIAH, `16K–128K` `--agentic-bench`, and live `64K` & `128K` HTTP SSE multi-turn tool-calling sessions (destroying **only** the rented instance immediately after log retrieval).

---

### Task 1: `16`-Head Fused Tensor-Core MQA (`nc_dsa_sparse_mqa_tc16`), Pre-Quantized `16×64` `QMMA` Prefill MoE & `8`-Slice Parallel-Prepped `GDP`

**Files:**
- Modify: `crates/cuda/cu/nemochonk_ops.cu`
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/src/nemochonk_runner.rs`
- Modify: `crates/cuda/tests/nemochonk_kernels.rs`

- [ ] **Step 1: Add failing GPU kernel parity tests in `crates/cuda/tests/nemochonk_kernels.rs`** for:
  - `nc_dsa_sparse_mqa_tc16` (`16` query heads × `1` KV head, `split_k = 1` & `split_k = 4`) matching `nc_dsa_sparse_mqa` / CPU oracle.
  - `nc_moe_quant_act_mxfp8` + `16×64` `nc_moe_mxfp4_grouped_tc` matching CPU oracle.
  - `nc_gdp_prep_tokens` + `8`-way V-sliced `nc_gdp_h3_recur` matching CPU oracle across multi-step chunks.
- [ ] **Step 2: Implement the kernels in `crates/cuda/cu/nemochonk_ops.cu` and wire them into `crates/cuda/src/nemochonk_runner.rs`.**
- [ ] **Step 3: Verify `0` spills and GREEN local GPU tests.**

### Task 2: `L2::evict_first` + `HFMA2` MoE Decode, Single-Pass `WideResidual`, On-GPU `MXFP8` Weight Loader & `[/THINK]` Agentic Checkpoint

**Files:**
- Modify: `crates/cuda/cu/nemochonk_ops.cu`
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/src/nemochonk_weights.rs`
- Modify: `crates/cuda/src/nemochonk_runner.rs`
- Modify: `crates/cuda/tests/nemochonk_kernels.rs`
- Modify: `crates/cuda/tests/nemochonk_parity.rs`

- [ ] **Step 1: Add failing GPU tests** in `nemochonk_kernels.rs` (`nc_bf16_qscale_to_mxfp8` GPU converter bit-exact vs `quantize_bf16_qscale_to_mxfp8_cpu`) and `nemochonk_parity.rs` (`[/THINK]` token-35 mid-turn checkpoint hit when Turn 2 mutates `[TOOL_CALLS]` IDs after `[/THINK]`).
- [ ] **Step 2: Implement `L2::evict_first` + `__hfma2` in `nc_moe_mxfp4_decode`, single-pass register-cached `nc_wide_write_read_rmsnorm`, `nc_bf16_qscale_to_mxfp8` in `NemoChonkWeights::load`, and `[/THINK]` auto-checkpointing in `NemoChonkCuda`.**
- [ ] **Step 3: Verify `0` `memcheck` errors and GREEN local GPU tests.**

### Task 3: Live `RTX PRO 6000` (`sm_120a`) Silicon Verification & `16K–128K` Before/After Benchmarks

**Files:**
- Modify: `docs/superpowers/specs/2026-12-18-nemochonk-rtxpro6000-benchmarks.md`
- Modify: `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtxpro6000.md`
- Modify: `README.md`

- [ ] **Step 1: Snapshot pre-existing Vast.ai instances (read-only!), rent 1 dedicated `RTX PRO 6000` (`sm_120a`), verify `0` `sm_120a` stack/spill bytes and `0` `compute-sanitizer` `memcheck`/`racecheck` errors.**
- [ ] **Step 2: Benchmark load time, `pp4096`, `tg256` (`Plain M=1` & `MTP` + `--verify-parity`), `128K` NIAH, `16K–128K` `--agentic-bench`, and live `64K` & `128K` HTTP SSE multi-turn tool-calling agentic sessions.**
- [ ] **Step 3: Sync logs locally, immediately destroy ONLY the rented instance (verifying pre-existing instance list is unchanged), and update the benchmark report + recipe + `README.md`.**
