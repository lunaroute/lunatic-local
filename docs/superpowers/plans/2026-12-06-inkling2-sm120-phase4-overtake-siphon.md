# Inkling 2 Mini `sm_120a` Phase 4 Plan — Overtaking Siphon on Decode & Prefill

**Goal:** Overtake `hxyulin/siphon-engine` on RTX 5090 (`sm_120a`) across both `Code` / `Prose` speculative decode (`500–650+ tok/s` code, `280–420+ tok/s` prose/thinking, `260–305+ tok/s` plain `m=1`) and `17.5K` HTTP prefill (`24K–28K+ tok/s` cold, `150K+ tok/s` cached), while keeping `VRAM <= 18.7 GiB` at `ctx = 32K`, zero `libcublas` dependency, `GLIBC <= 2.35`, and lossless target verification.

---

### Task 1: Zero-Spill MoE & AttnRes Kernels + Universal `PDL` + Fast `m = 1` Projections
- [x] **Step 1:** Fix dynamic `sb` epilogue indexing + add 4-stage warp-private `cp.async.cg` decode/verify rings in `ink2_nvfp4_w13_swiglu`, `ink2_nvfp4_w2`, `ink2_mxfp8_w13_swiglu`, and `ink2_mxfp8_w2` (`crates/cuda/cu/inkling2_moe_sm120.cu`) so all 4 MoE kernels compile with `STACK:0`.
- [x] **Step 2:** Unroll `qi`/`mi` (`0..3`) in `ink2_attn_res_dual_norm_cat` (`crates/cuda/cu/inkling2_norm_res.cu`) so `d_acc`/`m_acc` stay in registers (`STACK:0` vs `336B` previously).
- [x] **Step 3:** Add `lf_pdl_wait()` / `lf_pdl_launch()` to all kernels in `inkling2_norm_res.cu`, `inkling2_sconv.cu`, and `inkling2_mtp.cu`, eliminate all 16 `cuMemcpyDtoDAsync` graph barriers via `ZeroGather` pointer routing, and switch `runner.rs` & `mtp.rs` launches to `pdl = true`.
- [x] **Step 4:** Route `m == 1` dense projections (`q_all_pack`, `kv_pack`, `wo`, `unembed_w`) onto `cp.async` + Split-K `ink2_w8a16_gemm_m16` so plain `m = 1` (`171.7 tok/s`) matches `verify(w)` rounding bit-for-bit (`5/5` `--verify-parity`!).

### Task 2: 1-Sync Pipelined `verify(w) -> commit -> draft` CUDA Graphs (`w ∈ {1, 2, 3, 4, 6, 8}`)
- [x] **Step 1:** Run initial `propose` right after `prefill_with_taps` so `draft_toks[1..8]` and `draft_confs[0..7]` are ready before round 0.
- [x] **Step 2:** Replace fixed-`bs=8` `graph_spec_round` + 2-sync fallback with lazily captured 1-sync `graph_round_w[idx]` (`w ∈ {1, 2, 3, 4, 6, 8}`): `verify_bs_device_body(w)` -> `ink2_spec_accept_advance` -> device-masked `commit_taps_device_body_ex(w)` -> `propose_greedy_device_body` + lossless `step_m1_taps` prose bursts.

### Task 3: Prior-Ranked `48K` MTP Shortlist (`32K` Static Prior + `16K` Dynamic Context)
- [x] **Step 1:** Build `32,768` highest-prior static shortlist IDs from `mtp.head.fold_bias` + `tokenizer.json` ASCII/code bonus + special tokens at load time + `16,384`-slot dynamic prompt/output token table (`49,152` total active rows).
- [x] **Step 2:** Gather compact FP8 `shortlist_unembed [49152, 2304]` + `shortlist_fold [49152, 256]` + `shortlist_bias [49152]` + `shortlist_ids [49152]`, updating dynamic rows incrementally on prompt/accepted tokens (`note_tokens_async`), and remap shortlist argmax `s -> shortlist_ids[s]` inside `ink2_mtp_fold_stage1_fp8`.

### Task 4: Fused Loop Controllers (`gain_forget` Concatenation & BF16 Gate-Mix-RMSNorm)
- [x] **Step 1:** Concatenate `[gain_w; forget_w]` (`[2 * H, 64]`) at load time in `crates/cuda/src/weights.rs`.
- [x] **Step 2:** Add `BF16` `[M, 2 * H]` `gain_forget` mode in `ink2_ctrl_apply_gates_rmsnorm` (cutting `8` `F32` GEMMs/visit to `4` `BF16` GEMMs/visit in prefill).

### Task 5: Double-Buffered `cp.async` SWA-1024 Prefill FlashAttention & Chunk-Boundary Prefix Cache
- [x] **Step 1:** Upgrade `ink2_gqa_prefill_tc` (`crates/cuda/cu/inkling2_attn.cu`) to double-buffered `cp.async.cg`.
- [x] **Step 2:** Add zero-VRAM pinned-host chunk-boundary `PrefixCache` in `InklingCuda` (`121K–150K tok/s`, `116.6–144.3 ms` TTFT on `17.5K` follow-up turns; `INK_NO_PREFIX_CACHE=1` to disable).

### Task 6: Live RTX 5090 Head-to-Head Benchmark (`Phase 4` vs `siphon-engine` vs `v0.2.0`)
- [x] **Step 1:** Verified `0` stack spills (`cuobjdump`), `25/25` GPU tests, `0` `racecheck` hazards, and `scripts/package-linux-release.sh` (`GLIBC <= 2.35`, zero `libcublas`).
- [x] **Step 2:** Benchmarked `lunatic-local` Phase 4 head-to-head against `siphon-engine` (`0.1.0`, `736589d`) and `v0.2.0` on live RTX 5090s (`64346079` & `64352530`), and destroyed both rented instances immediately upon completion.
