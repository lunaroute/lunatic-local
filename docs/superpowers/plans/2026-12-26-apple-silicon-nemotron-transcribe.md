# Nemotron 3.5 Transcribe 30B-A4B on Apple Silicon Metal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable native Apple Silicon Metal inference for `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`Encoder-F16.gguf` + `IQ4_NL.gguf`) across `lunatic-local transcribe`, `serve`, `proxy`, `catalog`/`probe`, and `perf_nemotron_transcribe`.

**Architecture:** Reuse the shared `NemotronTranscribeGpu` engine (`crates/model/src/nemotron_transcribe_gpu.rs`), the existing Metal `NemotronHGpu` 52-layer hybrid LLM (with spliced `prefill_embeddings` and inline MTP), `qwen4_mm.metal` (IEEE RNE F16 output + M5 NAX), `whisper_ops.metal`, and `nemotron3_diar_ops.metal`. Add only the two missing Metal shaders (`nemotron_pee_ops.metal` and `pee_attn_d128.metal`), wire them through `crates/kernels/build.rs` and `crates/kernels/src/nemotron_pee.rs`, fix three Metal-specific dispatch/alignment differences in `NemotronTranscribeGpu`, and lift macOS gates across `lunatic-asr`, `perf_nemotron_transcribe`, `catalog`, and `probe`.

**Tech Stack:** Rust workspace, Apple Metal (`MTL4`/`MTL3` via `crates/vk`), Metal Shading Language (`simdgroup_matrix`), GLSL/Vulkan lockstep validation in `crates/kernels/build.rs`.

**Spec:** `docs/superpowers/specs/2026-12-26-apple-silicon-nemotron-transcribe-design.md`

## Global Constraints

- **Target hardware:** Apple Silicon Metal (`32+ GiB` UMA for full resident ~20.9 GiB checkpoint); tests must run on this 16 GB Apple M4 host.
- **No NVMe streaming, external DFlash-2, quantized PEE, or `--diarizer`:** Keep `--quant f16` for PEE and inline `blk.52.nextn.*` MTP, matching AMD RDNA Vulkan.
- **Zero Linux/Vulkan regressions:** Preserve all existing RDNA Wave32 Vulkan code paths (`64×128, swap: true`, `32`-row diarizer attention, `4096`-byte `.qsc` alignment) and keep `cargo check --workspace --tests --locked --features metal` (which validates Vulkan GLSL) green.
- **No fabricated numbers:** Docs must state Apple Silicon Metal support and memory requirements without unmeasured real-checkpoint Mac throughput claims.
- **Catalog & probe parity:** Update `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` together with matching tests.

## Review Focus

1. **Diarizer attention past 64 encoder frames (`t_enc > 64`):** Metal's `WHISP_OP_ENC_ATTN_D64` covers 64 queries/WG (`diar_attn_rows(gpu) == 64`), whereas Vulkan's `diar_attn_wmma` covers 32. Pinned by the `t_enc = 70` case in Task 2's full-PEE parity test.
2. **Short & masked `Dh=128` attention edge cases (`L = 1`, `L = 7`, `L = 130`, `a3 < L`, `a2 < 128`):** `pee_attn_d128.metal` must handle sub-tile lengths, non-multiple-of-32 tails, custom key limits `a3`, and custom output stride `a2` without OOB reads or `NaN`. Pinned in Task 1's `pee_attn_d128_edge_cases_match_cpu` test.
3. **Small-`M` (`M = 8`) & non-swapped Metal GEMM grid:** `diar.head.single_hidden_to_spks` uses `M = 8 < BM = 64` and `qwen4_mm.metal` has no `swap` specialization. Shared `pee_mm_layout()` / `pee_mm_grid()` must keep `swap: false` on Metal and `swap: true` on Vulkan. Pinned in Task 1's `pee_mm_rne_matches_cpu` (including `M = 8`).
4. **Long-form sliding window (`t_enc > online_inference_length`) with partial 8-frame mel tail (`t_mel % 8 != 0`):** `PeeGpu::encode_audio` must slice mel windows, pass each window's `t_mel` to `PEE_OP_FUSE_INPLACE_F16`, and stitch `[keep_s..keep_e]` identically to CPU reference. Pinned in Task 2's `t_mel = 293` (`t_enc = 37`) sliding-window PEE parity test.
5. **16 GB vs 64 GB Mac `probe` fit & non-F16 PEE rejection:** `probe --type asr` must mark the 30B model runnable on 64 GB Macs and non-runnable (too large) on 16 GB Macs, and `NemotronTranscribeGpu::load` must keep rejecting non-`f16` PEE quantizations with a clear backend-neutral error. Pinned in Task 2 and Task 3 unit tests.

---

### Task 1: Native Metal PEE Shaders, Build Wiring, `kernels::nemotron_pee` & Op Tests

**Files:**
- Create: `crates/vk/metal_shaders/nemotron_pee_ops.metal`
- Create: `crates/vk/metal_shaders/pee_attn_d128.metal`
- Modify: `crates/kernels/build.rs`
- Modify: `crates/kernels/src/nemotron_pee.rs`
- Modify: `crates/model/tests/nemotron_pee_ops.rs`

**Interfaces:**
- Consumes: `kernels::nemotron3_diar::DiarMmL`, `kernels::qwen4::{pipe_q4_mm_acc, Q4_MM_F16}`, `kernels::whisper::PcWhisper`, `vk::{Buf, Gpu, Pipe}`.
- Produces:
  - `kernels::nemotron_pee::pee_mm_layout() -> DiarMmL` (`bm=64, bn=64, wg=128, sg_m=2, swap=false` on macOS; `bm=64, bn=128, wg=256, sg_m=4, swap=true` on non-macOS).
  - `kernels::nemotron_pee::pee_mm_grid(l: DiarMmL, m: u32, n: u32) -> (u32, u32, u32)`.
  - Working macOS Metal implementations of `pipe_pee_op`, `pipe_pee_mm`, and `pipe_pee_attn` with `PEE_ATTN_ROWS: u32 = 32`.

- [ ] **Step 1: Enable and extend the PEE op tests on macOS (`crates/model/tests/nemotron_pee_ops.rs`)**

Update `crates/model/tests/nemotron_pee_ops.rs`:
- Change `#![cfg(all(feature = "vulkan", not(target_os = "macos")))]` to `#![cfg(feature = "vulkan")]`.
- Update `try_gpu()` so macOS returns `Some(g)` on `Gpu::new()` while non-macOS keeps `g.coopmat.f16_m == 16`.
- Replace hardcoded `DiarMmL { bm: 64, bn: 128, wg: 256, sg_m: 4, swap: true }` and grid math in `diar_upsample_matches_cpu` and `pee_mm_rne_matches_cpu` with `pee_mm_layout()` and `pee_mm_grid(lay, m, n)`.
- Add an `M = 8, N = 25, K = 192` small-M assertion inside `pee_mm_rne_matches_cpu` (`cos > 0.99999 && err <= 1e-2`).
- Add `pee_attn_d128_edge_cases_match_cpu` testing `(h=2, t=1, keys=0, d=0)`, `(h=2, t=7, keys=5, d=0)`, and `(h=2, t=35, keys=29, d=96)` against the CPU attention reference (`cos > 0.9999 && err < 4e-3`, zero `NaN`s).

- [ ] **Step 2: Run the PEE op tests to verify they fail before implementation**

Run: `cargo test --release --locked --features metal -p model --test nemotron_pee_ops`
Expected: FAIL (compile error for missing `pee_mm_layout`/`pee_mm_grid`, or runtime bail `"Nemotron 3.5 Transcribe PEE kernels are Vulkan (RDNA WMMA) only"`).

- [ ] **Step 3: Write `crates/vk/metal_shaders/nemotron_pee_ops.metal`**

Implement all three ops matching `crates/vk/shaders/nemotron_pee_ops.comp` and `PcPee` (`// LMTL_SLOTS: 0,1,2,3,4,5,6`, `// LMTL_PUSH: 30`, `SPEC_0 = OP`):
- `OP == 0` (`PEE_OP_QKV_NORM_ROPE`, `WG=128`, 4 simdgroups, grid `(T, H, 1)`): load Q/K/V from `b0` (`half [T, 3D]`), store `V` to `b4`, when `pc.a4 != 0` run F32 per-head LayerNorm on Q then K using `simd_sum` + 4-float threadgroup reduction (`precise::rsqrt(max(0.0f, var) + pc.f0)`) with `b1` (`[q_w, q_b, k_w, k_b]`), stage `s_q[128]`/`s_k[128]`, apply partial half-split NeoX RoPE for `tid < rot` using `b5` (`[T, rot/2, 2]`), store `half` to `b2`/`b3`.
- `OP == 1` (`PEE_OP_FUSE_INPLACE_F16`, `WG=256`, 8 simdgroups, grid `(T, 1, 1)`): threads `0..8` average `sigmoid(float(h0[mf * n_spk + tid]) + b1[tid])` over valid `mf = t*8 + k < T_mel`, threshold `> pc.f0`, thread `0` LayerNorms the 8 values with `b1[8..16]`/`b1[16..24]` and `pc.f1`; all 256 threads LayerNorm `h5[t*D ..]` with `b3`/`b4`/`pc.f1` via `simd_sum` + 8-float reduction, add `sum_{sp=0..n_spk} s_spk[sp] * b2[sp * D + i]`, store `half` in place.
- `OP == 2` (`PEE_OP_F16_BIAS_TO_F32`, `WG=256`, grid `(ceil(D/256), T, 1)`): `if (idx < D) b2[tgid.y * D + idx] = float(h0[tgid.y * D + idx]) + b1[idx]`.

- [ ] **Step 4: Write `crates/vk/metal_shaders/pee_attn_d128.metal`**

Implement bidirectional `simdgroup_matrix` FlashAttention-2 for `Dh = 128` (`// LMTL_SLOTS: 0,1,2,3`, `// LMTL_PUSH: 30`, `BQ = 32`, `BK = 32`, `WG = 128`, 4 simdgroups × 8 Q-rows = 32 queries/WG, `20 KiB` SLM: `sh_k[32*128]` half, `sh_v[32*128]` half, `sh_s[32*32]` float):
- Push constants match `PcWhisper`: `a0 = L`, `a1 = H`, `a2 = d (0 -> 128)`, `a3 = keys (0 -> L)`, `f0 = softmax scale`. Return immediately if `L == 0 || TK == 0`.
- Load `Q[32, 128]` pre-scaled by `pc.f0 * 1.4426950408889634f` into `sh_k` (8 KiB), derive `(tr0, tr1)` lane row indices via `simdgroup_float8x8` (same pattern as `WHISP_OP_ENC_ATTN_D64` in `whisper_ops.metal`), load `mq[16]` (`simdgroup_half8x8`) into registers.
- Loop `k0 = 0..TK` step `BK=32`: cooperatively load `K`/`V` (`k_len = min(32, TK - k0)`, zero-padded), compute `S[8, 32] = mq[16] @ sh_k^T` into `sh_s`, run online base-2 softmax (`exp2`) across 8 rows with masked `lane >= k_len -> -3.4e38f`, rescale `o_acc[16]` when `k0 > 0`, accumulate `P[8, 32] @ sh_v[32, 128]` into `o_acc[16]`.
- Normalize by `1.0f / l_cur`, store via `sh_s` to `o_out[(qt * H + h) * d + col]` guarding `qt < L && col < d`.

- [ ] **Step 5: Wire Metal compilation and descriptors in `crates/kernels/build.rs` and `crates/kernels/src/nemotron_pee.rs`**

- In `crates/kernels/build.rs` (macOS `main()`, native Metal ASR shader loop): add `"nemotron_pee_ops"` and `"pee_attn_d128"`.
- In `crates/kernels/src/nemotron_pee.rs`:
  - Remove `#[cfg(not(target_os = "macos"))]` from `NEMOTRON_PEE_OPS_SPV` and `PEE_ATTN_D128_SPV` (keep it only on `PEE_MM_RNE_SPV`).
  - Add `pub fn pee_mm_layout() -> DiarMmL` and `pub fn pee_mm_grid(l: DiarMmL, m: u32, n: u32) -> (u32, u32, u32)`.
  - Update `pipe_pee_op`: call `gpu.new_pipe_sg(NEMOTRON_PEE_OPS_SPV, &[b0..b6], size_of::<PcPee>() as u32, wg, spec, 32)` with `spec = &[(0, op)]` on macOS and `&[(0, op), (2, wg)]` on non-macOS.
  - Update `pipe_pee_mm`: on macOS delegate to `crate::qwen4::pipe_q4_mm_acc(gpu, Q4_MM_F16, true, 1, l.bm, l.bn, false, w, dummy, x, y, dummy, dummy)`.
  - Update `pipe_pee_attn`: on macOS call `gpu.new_pipe_sg(PEE_ATTN_D128_SPV, &[q, k, v, y], size_of::<PcWhisper>() as u32, 128, &[], 32)`.

- [ ] **Step 6: Run all PEE op tests on Apple M4 Metal and verify they pass**

Run: `cargo test --release --locked --features metal -p model --test nemotron_pee_ops -- --nocapture`
Expected: PASS (7/7 tests: all 6 original PEE ops + `pee_attn_d128_edge_cases_match_cpu`).

- [ ] **Step 7: Commit Task 1**

```bash
git add crates/vk/metal_shaders/nemotron_pee_ops.metal crates/vk/metal_shaders/pee_attn_d128.metal crates/kernels/build.rs crates/kernels/src/nemotron_pee.rs crates/model/tests/nemotron_pee_ops.rs
git commit -m "feat(metal): add Nemotron 3.5 Transcribe PEE Metal shaders and op tests"
```

---

### Task 2: Wire Metal into `NemotronTranscribeGpu`, `lunatic-asr` & `perf_nemotron_transcribe` + Full-PEE Parity Test

**Files:**
- Modify: `crates/model/src/nemotron_transcribe_gpu.rs`
- Modify: `crates/lunatic-asr/src/lib.rs`
- Modify: `crates/lunatic-asr/tests/nemotron_transcribe_live.rs`
- Modify: `crates/cli/src/bin/perf_nemotron_transcribe.rs`

**Interfaces:**
- Consumes: `kernels::nemotron_pee::{pee_mm_layout, pee_mm_grid, pipe_pee_op, pipe_pee_mm, pipe_pee_attn, PEE_ATTN_ROWS}` and `kernels::nemotron3_diar::diar_attn_rows` from Task 1.
- Produces:
  - Working `model::nemotron_transcribe_gpu::NemotronTranscribeGpu` on macOS Metal (and unchanged on Linux RDNA Vulkan).
  - Working `lunatic_asr::AsrEngine::load` for `ModelFamily::NemotronTranscribe30B` on macOS Metal.
  - Working `perf_nemotron_transcribe` binary on macOS Metal.

- [ ] **Step 1: Write failing unit tests in `crates/model/src/nemotron_transcribe_gpu.rs`**

Add `#[cfg(test)] mod tests` to `crates/model/src/nemotron_transcribe_gpu.rs`:
- `pee_gpu_full_pipeline_matches_cpu_reference`: builds a minimal valid `pee` GGUF in `std::env::temp_dir()` (`n_mels=128, sub=8`, `asr: 2L d=128 H=1 Dh=128 rot=64 ff=256 qk_norm=true`, `diar: 2L d=64 H=1 Dh=64 rot=64 ff=128 qk_norm=false`, `tf_d_model=32, num_speakers=8, upsample_factor=8, proj_dim=128, online_inference_length=16, left=2, right=2`), loads `PeeGpu::load`, and verifies `PeeGpu::encode_audio` against an inline plain-Rust CPU reference of the full PEE graph on three inputs:
  1. Single short window with non-multiple-of-8 mel frames: `t_mel = 69` (`t_enc = 9`).
  2. Multi-window sliding clip with partial trailing mel group: `t_mel = 293` (`t_enc = 37`, crossing `online_inference_length = 16` twice with `left = 2, right = 2`).
  3. Wide single window crossing Metal's 64-row diarizer attention boundary (using a second `PeeConfig` with `online_inference_length = 80`): `t_mel = 557` (`t_enc = 70 > 64`).
  Assert `cosine > 0.9995` and `max_abs < 0.05` on all three outputs.
- `load_rejects_non_f16_encoder_quant`: calls `NemotronTranscribeGpu::load(&gpu, Path::new("/nonexistent"), WeightFmt::Q4_1)` and asserts the error mentions `f16` (confirming Metal passes the device gate and enforces F16 PEE).

- [ ] **Step 2: Run the new unit tests to verify they fail**

Run: `cargo test --release --locked --features metal -p model --lib nemotron_transcribe_gpu`
Expected: FAIL (`load_rejects_non_f16_encoder_quant` hits `"requires AMD RDNA 3/3.5 Wave32 WMMA"`, and `t_enc = 70` fails diarizer attention / GEMM grid).

- [ ] **Step 3: Update `crates/model/src/nemotron_transcribe_gpu.rs` for Metal**

- Replace `const PEE_MM` and `mm_grid` with `pee_mm_layout()` and `pee_mm_grid(pee_mm_layout(), m, n)`.
- Store `diar_attn_rows: u32` (`diar_attn_rows(gpu)`) on `PeeGpu` and use `if is_asr { PEE_ATTN_ROWS } else { self.diar_attn_rows }` in `push_branch_ops` when computing the attention grid `(t_enc.div_ceil(attn_rows), h, 1)`.
- Update `NemotronTranscribeGpu::load`:
  - Device gate: `ensure!(cfg!(target_os = "macos") || (gpu.supports_asr() && gpu.coopmat.f16_m == 16), "Nemotron 3.5 Transcribe requires Apple Silicon Metal or AMD RDNA 3/3.5 Wave32 WMMA ...")`.
  - Quant gate message: `"Nemotron 3.5 Transcribe on Metal/Vulkan currently supports the F16 PEE encoder (--quant f16)"`.
  - Sidecar alignment: `let align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };`.

- [ ] **Step 4: Enable Metal in `crates/lunatic-asr/src/lib.rs`, `crates/lunatic-asr/tests/nemotron_transcribe_live.rs`, and `crates/cli/src/bin/perf_nemotron_transcribe.rs`**

- In `crates/lunatic-asr/src/lib.rs` (`load_vulkan_engine`, `ModelFamily::NemotronTranscribe30B`): remove the `#[cfg(target_os = "macos")] bail!(...)` branch so macOS Metal calls `NemotronTranscribeGpu::load(&gpu, dir, q)?` directly.
- In `crates/lunatic-asr/tests/nemotron_transcribe_live.rs`: change `#![cfg(all(feature = "gpu", not(target_os = "macos")))]` to `#![cfg(feature = "gpu")]` and update the doc comment.
- In `crates/cli/src/bin/perf_nemotron_transcribe.rs`: change `#[cfg(all(not(feature = "cuda"), feature = "vulkan", not(target_os = "macos")))]` to `#[cfg(all(not(feature = "cuda"), feature = "vulkan"))]` (and mirror on the fallback `#[cfg(not(any(feature = "cuda", feature = "vulkan")))]`), updating usage/error strings to mention Apple Silicon Metal alongside Linux Vulkan.

- [ ] **Step 5: Run unit tests and build `perf_nemotron_transcribe` on macOS Metal**

Run:
- `cargo test --release --locked --features metal -p model --lib nemotron_transcribe_gpu -- --nocapture`
- `cargo test --release --locked --features metal -p lunatic-asr --test nemotron_transcribe_live`
- `cargo build --release --locked --features metal --bin perf_nemotron_transcribe && ./target/release/perf_nemotron_transcribe --help`
Expected:
- `nemotron_transcribe_gpu` tests PASS (all 3 PEE shapes match CPU reference + non-F16 error test passes).
- `nemotron_transcribe_live` compiles cleanly and skips cleanly when `NEMOTRON_TRANSCRIBE_DIR` is unset.
- `perf_nemotron_transcribe --help` prints usage and exits `0`.

- [ ] **Step 6: Commit Task 2**

```bash
git add crates/model/src/nemotron_transcribe_gpu.rs crates/lunatic-asr/src/lib.rs crates/lunatic-asr/tests/nemotron_transcribe_live.rs crates/cli/src/bin/perf_nemotron_transcribe.rs
git commit -m "feat(metal): enable Nemotron 3.5 Transcribe 30B-A4B engine, ASR loader, and perf runner"
```

---

### Task 3: Catalog, Probe, Docs Parity & Final Workspace Verification

**Files:**
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `AGENTS.md`
- Modify: `docs/SPEECH.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: `catalog::{TRANSCRIBE_30B_HW, MODELS}`, `probe::{evaluate_fit, ProbeOptions}`.
- Produces: `apple-silicon` catalog & probe support for `nemotron-3.5-transcribe-30b-a4b` (`IQ4_NL` + F16 PEE).

- [ ] **Step 1: Add failing `catalog` and `probe` unit tests for Apple Silicon**

- In `crates/cli/src/catalog.rs` tests: update `has_30b` to include `"apple-silicon"` (`CUDA_HW.contains(&hw.id) || matches!(hw.id, "apple-silicon" | "amd-rdna-apu" | "amd-rdna-dgpu")`).
- In `crates/cli/src/probe.rs` tests: add `transcribe_30b_probe_on_apple_silicon` asserting:
  - `mock_mac(64.0, 48.0)` lists `nemotron-3.5-transcribe-30b-a4b` (`IQ4_NL`) with `row.status.runnable() == true`.
  - `mock_mac(16.0, 10.67)` (with `show_all: true`) lists `nemotron-3.5-transcribe-30b-a4b` with `row.status.runnable() == false` (and hides it when `show_all: false`).

- [ ] **Step 2: Run catalog and probe tests to verify they fail**

Run: `cargo test --release --locked --features metal -p lunatic-local -- catalog::tests probe::tests::transcribe_30b`
Expected: FAIL (`apple-silicon` missing from `TRANSCRIBE_30B_HW`).

- [ ] **Step 3: Update `crates/cli/src/catalog.rs` and documentation**

- In `crates/cli/src/catalog.rs`:
  - Add `"apple-silicon"` to `TRANSCRIBE_30B_HW`.
  - Update the `nemotron-3.5-transcribe-30b-a4b` `features` and `IQ4_NL` `notes` strings to include Apple Silicon Metal (`32+ GiB` UMA).
- Update `AGENTS.md`, `docs/SPEECH.md`, and `README.md` (where they state Nemotron 3.5 Transcribe 30B-A4B backends or `perf_nemotron_transcribe` platforms) to include Apple Silicon Metal (`32+ GiB` UMA; no unmeasured Mac benchmark claims).

- [ ] **Step 4: Run full verification suite**

Run:
- `cargo check --workspace --tests --locked --features metal`
- `cargo test --release --locked --features metal -p lunatic-local -- catalog::tests probe::tests`
- `cargo test --release --locked --features metal -p model --test nemotron_pee_ops -- --nocapture`
- `cargo test --release --locked --features metal -p model --lib nemotron_transcribe_gpu -- --nocapture`
- `cargo build --release --locked --features metal --bin lunatic-local --bin perf_nemotron_transcribe`
- `./target/release/lunatic-local catalog --hardware apple-silicon --type asr`
- `./target/release/lunatic-local probe --type asr --all`
Expected:
- All checks and tests PASS (including GLSL parse validation in `crates/kernels/build.rs`).
- `catalog --hardware apple-silicon --type asr` lists `Nemotron 3.5 Transcribe 30B-A4B (IQ4_NL)`.
- `probe --type asr --all` on this 16 GB M4 shows `Nemotron 3.5 Transcribe 30B-A4B` as exceeding memory (not runnable), matching the 16 GB constraint.

- [ ] **Step 5: Commit Task 3**

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs AGENTS.md docs/SPEECH.md README.md
git commit -m "feat(cli): list Nemotron 3.5 Transcribe 30B-A4B on Apple Silicon Metal"
```
