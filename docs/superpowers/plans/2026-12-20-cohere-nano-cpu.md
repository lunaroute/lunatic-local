# Cohere Transcribe 2.0 Nano x86_64 CPU Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run `CohereLabs/cohere-transcribe-2.0-nano` on x86_64 CPUs with runtime-dispatched AVX2/AVX-512 kernels, CPU fallback, CLI/HTTP/probe/catalog support, and validated parity.

**Architecture:** A new pure-Rust `model::cohere_asr_cpu` engine reuses the existing mel frontend, tokenizer, quantizers and `.asrc` cache. Weights stay packed in GGML block formats and are dequantized per L1-sized tile by scalar/AVX2/AVX-512 GEMM/GEMV kernels; all activations are f32; a small scoped thread pool parallelizes across cores. `lunatic-asr` exposes CPU selection/fallback, and the CLI/probe/catalog report CPU ASR support.

**Tech Stack:** Rust 1.97 (stable `std::arch` AVX2/FMA/F16C and AVX-512F/BW/DQ/VL intrinsics), `std` threads/channels, existing `model` crate helpers (`safetensors`, `asr_cache`, `cohere_asr`, `cohere_audio`). No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-20-cohere-nano-cpu-design.md`

## Global Constraints

- No new crates/dependencies or FFI; CPU code must compile in `model` and `lunatic-asr` with `--no-default-features`.
- CPU engine is Cohere-only. Nano is the validated/advertised target; structurally valid Full checkpoints are accepted only by explicit `load_cpu`/`--device cpu`, never auto-fallback, catalog, or probe.
- Support all six weight formats (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`) and all `CohereQuant` presets / `<enc>:<dec>` pairs.
- CPU cache variant is `format!("cohere-cpu-{enc:?}-{dec:?}")`; never reuse or alter GPU cache variants. Packed sizes/layouts match existing `quantize_q*_rows` outputs (no GPU Q4_1 tiling).
- All activations/accumulators are f32; exact tensor math, prompt positions, max-token cap and DTW mapping are in the spec (`cfg.enc_ff_scale`, prompt prefill positions 0..=4, position 5 predicts first output token, `max_gen = min(max_tokens, 512 - prompt.len())` = 506, DTW rows from positions `5+i`).
- Runtime dispatch: `avx512f && avx512bw && avx512dq && avx512vl && f16c` → `Avx512`; else `avx2 && fma && f16c` → `Avx2`; else `Scalar`. Env overrides: `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` (unavailable forced path errors), `LUNATIC_ASR_THREADS=<n> ` (0/invalid errors).
- Explicit numeric device (`--device N` / `load(..., Some(n))`) never falls back to CPU. Auto load tries a capable GPU preflight first; fallback to CPU only when no capable GPU exists and (`family == Cohere && is_nano_config`). Post-preflight GPU load/OOM errors remain fatal.
- Keep GPU engines, GPU cache variants, HTTP response schemas, existing quant defaults and non-ASR CLI behavior unchanged.
- Model checkpoints, audio, benchmark logs, generated `.asrc` caches and synthetic test artifacts stay out of git.

## Review Focus

1. **Empty/short and >30 s audio** — empty PCM returns empty text with no panic; multi-chunk transcription offsets words/timings correctly. (Task 5 `transcribe_handles_empty_and_long_audio`)
2. **Extreme `max_tokens` (0, >506, exactly 506)** — no out-of-bounds KV/cross-attn access and generation stops at `min(max_tokens, 506)`. (Task 5 `max_tokens_cap_math` and `empty_audio_and_high_max_tokens_are_safe`)
3. **Non-Nano or non-default head layouts** — non-Nano does not auto-fallback but explicit `load_cpu` works; arbitrary valid head counts/KV grouping work; broken config invariants error. (Tasks 3, 5, 7)
4. **Corrupt/mismatched checkpoints and bad env overrides** — wrong tensor shapes/names and invalid `LUNATIC_ASR_SIMD`/`LUNATIC_ASR_THREADS` return errors, not panics. (Tasks 3, 5, 6)
5. **Repeated/alternating engine calls and cache reuse** — different audio lengths on one engine are deterministic without stale scratch state; cache rebuild and hit produce identical bytes/results. (Task 5 `repeated_transcriptions_do_not_leak_state`, Task 3 cache roundtrip)

## File Structure

- Create `crates/model/src/cohere_asr_cpu/mod.rs` — public `CohereAsrCpu`, config/Nano check, weight loading, encoder/decoder math, generation, DTW, `transcribe`.
- Create `crates/model/src/cohere_asr_cpu/kernels.rs` — `PackedMat`, `SimdPath`, format dequant primitives, scalar/AVX2/AVX-512 GEMM/GEMV dispatch and tests.
- Create `crates/model/src/cohere_asr_cpu/pool.rs` — scoped reusable worker pool and tests.
- Create `crates/model/src/cohere_asr_cpu/test_support.rs` — `#[cfg(test)]` tiny safetensors/config/tokenizer checkpoint builder + test helpers.
- Create `crates/model/tests/cohere_asr_cpu.rs` — integration tests over tiny synthetic checkpoints (all six formats, selection/limits/parity).
- Modify `crates/model/src/lib.rs` — `pub mod cohere_asr_cpu;`.
- Modify `crates/lunatic-asr/src/lib.rs`, `crates/lunatic-asr/Cargo.toml` (description/docs only) — CPU backend variant, `load_cpu`, preflight/auto selection, tests.
- Create `crates/lunatic-asr/tests/cpu_live.rs` — ignored real-model JFK/parity/streaming test.
- Modify `crates/cli/Cargo.toml`, `crates/cli/src/lib.rs`, `crates/cli/src/asr.rs`, `crates/cli/src/main.rs`, `crates/cli/src/bin/perf_cohere_asr.rs` — `cpu` feature, `--device cpu`, help strings, benchmark.
- Modify `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs` — `cpu` hardware target/entries, `MemoryModel::SystemRam`, CPU ASR probe pass/rendering/tests.
- Modify docs: `AGENTS.md`, `README.md`, `recipes/asr-arc-b390.md`; create `recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md`.

---

### Task 1: Scalar format kernels and packed matrix primitives

**Files:**
- Create: `crates/model/src/cohere_asr_cpu/kernels.rs`
- Create: `crates/model/src/cohere_asr_cpu/mod.rs`
- Modify: `crates/model/src/lib.rs`
- Test: in `crates/model/src/cohere_asr_cpu/kernels.rs` `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `crate::cohere_asr::{WeightFmt, quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows}`.
- Produces:
  - `pub(crate) struct PackedMat { pub codes: Vec<u8>, pub params: Vec<u8>, pub rows: usize, pub k: usize, pub fmt: WeightFmt }`
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum SimdPath { Scalar, Avx2, Avx512 }` with `pub fn as_str(self) -> &'static str` (`"scalar"`, `"avx2"`, `"avx512"`).
  - `pub(crate) fn packed_sizes(fmt: WeightFmt, rows: usize, k: usize) -> (usize, usize)` (codes bytes, params bytes: Q4_0 `(rows*k/2, rows*k/16)`, Q4_1 `(rows*k/2, rows*k/8)`, Q5_0 `(rows*k/2, rows*k*3/16)`, Q8_0 `(rows*k, rows*k/16)`, F16/BF16 `(rows*k*2, 0)`; assert `k % 32 == 0`).
  - `pub(crate) fn dequant_block_scalar(fmt: WeightFmt, codes: &[u8], params: &[u8], block: usize, out: &mut [f32; 32])`
  - `pub(crate) fn gemm_scalar(mat: &PackedMat, x: &[f32], m: usize, y: &mut [f32])` (`x` `[m,k]` row-major, `y` `[m,rows]`)
  - `pub(crate) fn gemv_scalar(mat: &PackedMat, x: &[f32], y: &mut [f32])`

- [ ] **Step 1: Write failing kernel tests**

In `kernels.rs` add `#[cfg(test)] mod tests` with:
- `packed_sizes_match_existing_quantizers`: for `rows=5, k=64`, assert `packed_sizes` equals the actual codes/params bytes returned by `quantize_q4_0_rows`, `quantize_q4_1_rows`, `quantize_q5_0_rows`, `quantize_q8_0_rows`; assert F16/BF16 `(5*64*2, 0)`.
- `scalar_dequant_matches_ggml_formula`: hand-build one 32-weight block per format (`q4_0` nibble `q`, value `(q-8)d`; `q4_1` value `q*d+m`; `q5_0` value `(low + 16*high - 16)*d`; `q8_0` value `q*d`; `f16`/`bf16` bit patterns) and assert `dequant_block_scalar` outputs match with `1e-6`.
- `scalar_gemm_and_gemv_match_naive_dot`: deterministic pseudo-random `rows=9, k=96, m=3` f32 matrix; quantize to each format; assert `gemm_scalar` matches a test-local naive loop over `dequant_block_scalar` (`max_abs < 1e-4`) and `gemv_scalar` equals row 0 of `gemm_scalar` with `m=1`.
- `scalar_kernels_reject_non_block_multiple`: `#[should_panic]` or `Err` check? Use `assert!(std::panic::catch_unwind(|| packed_sizes(WeightFmt::Q4_1, 4, 33)).is_err())`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu::kernels::tests`
Expected: compile error (`WeightFmt`/functions not defined).

- [ ] **Step 3: Implement Task 1 primitives**

Create `mod.rs` with `mod kernels; pub(crate) use kernels::{...};` and in `model/src/lib.rs` add `pub mod cohere_asr_cpu;`. Implement the format block unpacking exactly per the spec formulas (nibble order: low nibble weight `j`, high nibble weight `j+16`; Q5_0 high-bit packing `qh` bits `j`/`j+16`; F16 using `half::f16::from_bits`, BF16 `(bits << 16)` to f32). `gemm_scalar` loops output rows/tokens/K blocks; `gemv_scalar` fuses per block. Keep functions `pub(crate)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu::kernels::tests`
Expected: PASS (3-4 tests).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/lib.rs crates/model/src/cohere_asr_cpu/mod.rs crates/model/src/cohere_asr_cpu/kernels.rs
git commit -m "feat(cpu-asr): add packed weight formats and scalar GEMM/GEMV kernels"
```

---

### Task 2: Reusable scoped worker pool

**Files:**
- Create: `crates/model/src/cohere_asr_cpu/pool.rs`
- Modify: `crates/model/src/cohere_asr_cpu/mod.rs` (add `mod pool;`)
- Test: in `pool.rs` `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `std::sync::mpsc`, `std::thread`, `std::sync::Arc` (no new dependency).
- Produces:
  - `pub(crate) struct Pool` owning `threads.max(1)` worker threads; `impl Drop` joins workers.
  - `pub(crate) fn new(threads: usize) -> anyhow::Result<Pool>`
  - `pub(crate) fn threads(&self) -> usize`
  - `pub(crate) fn run<F: Fn(usize) + Sync>(&self, task: &F)` — calls `task(worker_id)` once per id `0..threads` (caller executes id 0), waits for all workers before returning; safe to reuse across many calls.

- [ ] **Step 1: Write failing pool tests**

- `pool_runs_every_worker_and_reuses_threads`: `let pool = Pool::new(4)?;` for 10 iterations use `AtomicUsize` to record `sum += worker_id`, `count += 1`; assert after each `run` that `sum == 0+1+2+3` and `count == 4*(iter+1)`.
- `pool_single_thread_runs_inline`: `Pool::new(1)` runs task on worker id 0 once per call, no extra threads.
- `pool_clamps_zero_threads`: `Pool::new(0)?.threads() == 1`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu::pool::tests`
Expected: compile error.

- [ ] **Step 3: Implement `Pool`**

Use the raw-pointer erased-job pattern like `crates/model/src/cpu_lane.rs` (monomorphized `unsafe fn(*const (), usize)` caller + `*const ()` data, worker channels of jobs, done-channel ack per run). `run` borrows `task` only for the duration of the call and waits for every ack before returning; do not spawn threads per call.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu::pool::tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/cohere_asr_cpu/mod.rs crates/model/src/cohere_asr_cpu/pool.rs
git commit -m "feat(cpu-asr): add reusable scoped CPU worker pool"
```

---

### Task 3: Config validation, SIMD/thread resolution, packed matrix cache

**Files:**
- Modify: `crates/model/src/cohere_asr_cpu/kernels.rs` (SIMD resolution)
- Modify: `crates/model/src/cohere_asr_cpu/mod.rs` (validation, Nano check, matrix loader)
- Create: `crates/model/src/cohere_asr_cpu/test_support.rs` (`#[cfg(test)]`)
- Test: in `kernels.rs` and `mod.rs` `#[cfg(test)] mod tests`

**Interfaces:**
- Consumes: `crate::asr_cache::Cache`, `crate::safetensors::Safetensors`, `crate::cohere_asr::{CohereAsrConfig, WeightFmt}`, `crate::cohere_asr::{quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows}`.
- Produces:
  - `impl SimdPath { pub fn resolve(requested: Option<&str>) -> anyhow::Result<Self>; pub fn detect_best() -> Self; }` (`None`/`Some("auto")` → best available; unavailable forced path errors; unknown value errors).
  - `pub(crate) fn resolve_threads(requested: Option<&str>) -> anyhow::Result<usize>` (None → `available_parallelism()`; non-zero numeric else error).
  - `pub(crate) fn validate_config(cfg: &CohereAsrConfig) -> anyhow::Result<()>`: require `enc_layers>0`, `dec_layers>0`, `enc_heads>0`, `enc_dim>0`, `enc_heads * enc_head_dim == enc_dim`, `enc_head_dim % 2 == 0`, `dec_heads>0`, `dec_kv_heads>0`, `dec_heads % dec_kv_heads == 0`, `dec_head_dim % 2 == 0`, `enc_conv_kernel == 9`, `enc_sub_factor == 8`, `num_mel_bins == 128`, `enc_sub_channels == 256`, `dec_inter > 0`, `vocab_size > 0`.
  - `pub(crate) fn is_nano_config(cfg: &CohereAsrConfig) -> bool`: true only for `enc_layers==24, enc_dim==768, enc_heads==8, enc_head_dim==96, enc_inter==2304, enc_conv_kernel==9, enc_sub_channels==256, enc_sub_factor==8, num_mel_bins==128, dec_layers==4, dec_dim==1024, dec_heads==8, dec_kv_heads==4, dec_head_dim==128, dec_inter==3072, vocab_size==16384`.
  - `pub(crate) fn load_packed_mat(cache: &mut Cache, st: &Safetensors, names: &[String], rows: usize, k: usize, fmt: WeightFmt, scratch: &mut Vec<f32>) -> anyhow::Result<PackedMat>`: key `format!("{}:{}:{}:{fmt:?}\0", names.join("+"), rows, k)`; Cache hit copies exact slices into `PackedMat`; miss loads `st.f32_weights` (single name) or `st.concat_f32_into` (multiple), validates `len == rows*k`, quantizes via existing quantizers, `cache.put`, returns bytes (F16/BF16 convert bits as GPU engine does). Wrong tensor count/size is an `Err`.
  - `#[cfg(test)]` helpers in `test_support.rs`: `write_safetensors(dir: &Path, tensors: &[(&str, &[usize], &[f32])]) -> Result<()>` (F32 tensors, valid JSON header + little-endian data), `tiny_config(layers: usize) -> CohereAsrConfig`, `write_tiny_tokenizer(dir: &Path, vocab: usize)` (valid `tokenizer.json` containing `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`, `<|nopnc|>`, `<|verbatim|>`, `<|clean|>`, `<|unklang|>`, `<|en|>` and word pieces).

- [ ] **Step 1: Write failing tests**

- `resolve_simd_and_threads_parse` (in `kernels.rs` tests): `SimdPath::resolve(Some("scalar")) == Scalar`; unknown `"bogus"` errors; `resolve(None) == detect_best()`; `resolve_threads(Some("0")).is_err()`, `resolve_threads(Some("3")) == 3`, `resolve_threads(None) >= 1`.
- `validate_config_structural_invariants` (in `mod.rs` tests): valid tiny config passes; flipping `enc_head_dim` so `enc_heads*enc_head_dim != enc_dim` errors; `dec_heads=3, dec_kv_heads=2` errors; `enc_conv_kernel=7` errors.
- `nano_auto_fallback_matches_only_nano_dims`: construct exact Nano config → `is_nano_config == true`; change `enc_layers`, `dec_heads`, `vocab_size`, `enc_dim` each → false.
- `packed_matrix_loader_roundtrip_and_cache_hit`: temp dir + tiny F32 tensor `[4, 64]`; `Safetensors::open_dir`, `Cache::open(&dir, &st, "cohere-cpu-test")`; load Q4_1 twice; assert bytes equal existing `quantize_q4_1_rows` output length/content; assert a `.lunatic-cohere-cpu-test.asrc` file exists after finish/second load; also test F16 and wrong-shape tensor returns `Err`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu`
Expected: compile error / missing functions.

- [ ] **Step 3: Implement resolution, validation and loader**

Implementation notes: read env only in `resolve` callers (`std::env::var("LUNATIC_ASR_SIMD").ok()` / `LUNATIC_ASR_THREADS` in `CohereAsrCpu::load` later); `detect_best` uses `#[cfg(target_arch="x86_64")] std::is_x86_feature_detected!` checks from Global Constraints and `Scalar` otherwise. `load_packed_mat` mirrors `crates/cuda/src/cohere_asr.rs::upload_asr_mat_cached` byte layout (without GPU upload). Test-support safetensors writer: header JSON `{"name":{"dtype":"F32","shape":[...],"data_offsets":[start,end]}}`, 8-byte little-endian header length, then data.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/cohere_asr_cpu
git commit -m "feat(cpu-asr): validate configs, resolve SIMD/threads and cache packed matrices"
```

---

### Task 4: Subsampler and Conformer encoder forward (scalar)

**Files:**
- Modify: `crates/model/src/cohere_asr_cpu/mod.rs` (add `Encoder`, layer/subsampler weight structs, forward ops)
- Test: in `mod.rs` `#[cfg(test)] mod tests` + `test_support.rs`

**Interfaces:**
- Consumes: `PackedMat`, `load_packed_mat`, `gemm_scalar`, `gemv_scalar`, `SimdPath`, `Pool`, `MelFrontend`, `validate_config`.
- Produces (crate-private):
  - `pub(crate) struct Encoder { ... }`
  - `impl Encoder { pub(crate) fn load(cache: &mut Cache, st: &Safetensors, cfg: &CohereAsrConfig, enc_mode: WeightFmt, scratch: &mut Vec<f32>) -> anyhow::Result<Self>; pub(crate) fn forward(&self, cfg: &CohereAsrConfig, mel: &[f32], mel_frames: usize, t_enc: usize, simd: SimdPath, pool: &Pool) -> anyhow::Result<Vec<f32>> }` — takes mel `[mel_frames,128]` and returns encoder-bridged hidden states `[t_enc, dec_dim]` (bridge applied).
  - Internal op helpers (keep exact math from spec): `fn rms_norm_row(x: &mut [f32], w: &[f32], eps: f32)`, subsampler convs, encoder block (FF1, self-attn QK-RMSNorm+split-half RoPE+bidirectional softmax, conv module with BN-folded depthwise conv, FF2), final norm, `encoder_bridge`.
  - Weights loaded: subsampler `conv.0`, `conv.2`, `conv.3` (F16), `conv.5`, `conv.6` (F16), `out` (F16); per layer `feed_forward1.{gate_proj,up_proj,down_proj}` + biases (concat gate/up), `self_attn.{linear_q,linear_k,linear_v}` concat, `linear_out`+bias, `q_norm`, `k_norm`, `conv.{pointwise_conv1,pointwise_conv2}` + biases, `depthwise_conv` with BatchNorm1d folded (`eps=1e-5`), `feed_forward2.*`, norms; `encoder.final_norm`; `transf_decoder._decoder.encoder_bridge.weight` (F16). Encoder matrices use `enc_mode`, fixed-F16 pieces mirror GPU engine.

- [ ] **Step 1: Write failing tests**

- `subsampler_conv_shapes_and_values`: tiny `mel_frames=5` synthetic mel; known `c0/c2/c5/c3/c6/out` weights (e.g., zero weights → zero output after biases; one-hot identity-style conv step values) assert output shape `[t_enc, enc_dim]` with `t_enc = ((5+1)/2+1)/2+1)/2 = 1`, and compare a small hand-computable case (e.g., `c0` selects a single input pixel and identity pointwise) to expected values.
- `batch_norm_fold_matches_formula`: assert folded `dw_w`/`dw_b` from known `dw`, `bn_w`, `bn_b`, `bn_mean`, `bn_var` equal `dw*s` / `(dw_b-mean)*s+bn_b` with `s=bn_w/sqrt(var+1e-5)`.
- `rope_bidirectional_attention_and_ff_scale`: tiny encoder layer (1 layer, enc_dim 8, 2 heads, head_dim 4) with deterministic weights; verify `cfg.enc_ff_scale=0.5` vs `0.25` produces different final hidden values (`max_abs_diff > 1e-5`), and a zero-FF / zero-attn no-op case leaves residual unchanged; hand-check split-half RoPE pair for 2D head.
- `encoder_forward_deterministic_and_shaped`: `Encoder::load` on a tiny test safetensors (enc dim 32, 2 heads, head_dim 16, inter 48, 1 layer, dec_dim 32); feed `[7,128]` mel; assert output len `t_enc*32` and repeated calls identical.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu`
Expected: compile error (Encoder missing).

- [ ] **Step 3: Implement subsampler and encoder**

Follow spec section 2 exactly: conv padding/stride/layout, SiLU placement, GLU split-half, depthwise conv k=9 pad=4, BN fold, RoPE split-half, full bidirectional attention scale `1/sqrt(head_dim)`, FF residual `cfg.enc_ff_scale`, final RMSNorm. Keep all f32 activations; use `gemm_scalar`/`gemv_scalar` with `PackedMat` (dispatch to SIMD added Task 6).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/cohere_asr_cpu
git commit -m "feat(cpu-asr): implement scalar subsampler and Conformer encoder"
```

---

### Task 5: Decoder, greedy generation, DTW, `CohereAsrCpu::load/transcribe`, synthetic E2E

**Files:**
- Modify: `crates/model/src/cohere_asr_cpu/mod.rs`
- Create: `crates/model/tests/cohere_asr_cpu.rs`
- Test: in `mod.rs` unit tests + `crates/model/tests/cohere_asr_cpu.rs`

**Interfaces:**
- Consumes: `Encoder`, `load_packed_mat`, `validate_config`, `is_nano_config`, `MelFrontend`, `CohereAsrTokenizer`, `CohereAsrConfig`, `CohereQuant`, `align_word_timestamps_dtw`, `split_audio_chunks`, `CohereTiming`, `Cache`, `Safetensors`, `Pool`.
- Produces (public):
  - `pub struct CohereAsrCpu { ... }`
  - `impl CohereAsrCpu { pub fn load(dir: &Path, quant: CohereQuant) -> anyhow::Result<Self>; pub fn supports_auto_fallback(cfg: &CohereAsrConfig) -> bool; pub fn simd_path(&self) -> SimdPath; pub fn threads(&self) -> usize; pub fn transcribe(&mut self, pcm: &[f32], lang: Option<&str>, mode: &str, pnc: bool, max_tokens: usize) -> anyhow::Result<(String, CohereTiming)>; }`
  - `load` resolves `LUNATIC_ASR_SIMD`/`LUNATIC_ASR_THREADS`, validates config, loads tokenizer/mel/safetensors, opens cache variant `cohere-cpu-{enc:?}-{dec:?}`, loads encoder, decoder weights (`self_attention.{q,k,v,o}_proj`, `cross_attention.{q,k,v,o}_proj` with `cross_kv` F16, `ffn.{gate,up,down}_proj`, norms, `final_norm`, tied F16 `embedding.token_embedding.weight`, `lm_head` in `dec_mode` unless F16), computes decoder RoPE table, logs `CohereAsrCpu loaded: ...` line with layers/dims/quant/simd/threads/size/time; `supports_auto_fallback(cfg) == is_nano_config(cfg)`.

- [ ] **Step 1: Write failing decoder/unit tests**

In `mod.rs` tests:
- `decoder_gqa_attention_toy_values`: 2 Q heads / 1 KV head, head_dim 4, known q/k/v; assert GQA mapping uses KV head `h / (dec_heads/dec_kv_heads)` and causal mask excludes future positions; softmax rows sum to 1.
- `cross_attention_records_row_per_generation_step`: assert internal cross-attn row accumulator sums layer softmax weights (row sums = n_layers per head over `t_enc`) and that only positions `>=5` are stored.
- `max_tokens_cap_math`: `max_gen_tokens(6, 0)==0`, `max_gen_tokens(6, 448)==448`, `max_gen_tokens(6, 1000)==506`.
- `nano_fallback_only_for_nano`: `CohereAsrCpu::supports_auto_fallback` matches `is_nano_config` (true for Nano config, false for Full-like dims).
- `encoder_ff_scale_applied_in_full_model_math`: run tiny encoder with `enc_ff_scale` 0.5 vs 0.25 on identical weights; assert final hidden max abs diff > `1e-5`.

- [ ] **Step 2: Write failing integration test harness**

In `crates/model/tests/cohere_asr_cpu.rs`:
- Local helper `build_tiny_checkpoint(dir, cfg: TinyCfg, quant_relevant)` writing `config.json` (with configurable `feed_forward_residual_scale`, `dec_heads`, `dec_kv_heads`, `dec_head_dim`, `eos_token_id`), minimal `tokenizer.json` and `model.safetensors` with deterministic small pseudo-random F32 weights for every required tensor (tiny dims: enc_dim 32, 2 enc heads, head_dim 16, inter 48, 1-2 layers; dec_dim 32, dec_heads 2 or 1, dec_kv_heads 1, dec_head_dim 16, inter 48, 1 layer, vocab 32).
- `all_six_formats_load_cache_and_transcribe`: loop `["q4_0","q4_1","q5_0","q8_0","f16","bf16"]`, `CohereAsrCpu::load` + transcribe 0.5 s deterministic PCM with `max_tokens=4`; assert `Ok`, `tm.enc_frames > 0`, `tm.n_tokens <= 4`, repeat call same text; assert `.lunatic-cohere-cpu-...asrc` exists and a second `load` succeeds (cache hit).
- `different_head_layout_loads_and_transcribes`: dec 2Q/1KV head_dim 16 checkpoint loads/transcribes.
- `invalid_checkpoint_tensor_shape_errors`: remove/reshape `self_attn.linear_q.weight` tensor; `load` returns `Err` containing tensor/shape context.
- `empty_audio_and_high_max_tokens_are_safe`: empty PCM returns `("", timing with n_tokens 0)`; non-empty PCM with `max_tokens=100_000` returns `n_tokens <= 506` (use model likely stopping at EOS or cap; no error/OOB).
- `repeated_transcriptions_do_not_leak_state`: transcribe 0.2 s PCM then 1.0 s PCM then 0.2 s PCM again; first and third results identical; timing `enc_frames` matches each audio length.
- `transcribe_handles_empty_and_long_audio`: 31 s low-level sine PCM (0.5 s? 31 s might be slow; use `split_audio_chunks` path) with `max_tokens=1`, assert `Ok`, `tm.audio_s ≈ 31.0`, no panic; empty case covered.

- [ ] **Step 3: Run tests to verify they fail**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu` and `cargo test -p model --no-default-features --test cohere_asr_cpu`
Expected: compile error (`CohereAsrCpu` missing).

- [ ] **Step 4: Implement decoder, generation, DTW, load/transcribe**

Follow spec decoder rules exactly:
- Prompt: prefill positions 0..=4; position 5 consumes `prompt[5]` and predicts first token; each output `i` predicted at pos `5+i`; stop before EOS; cap `min(max_tokens, 512 - prompt.len())`.
- Decoder layer: RMSNorm → concat self QKV → per-head QK RMSNorm + decoder RoPE (precomputed table, theta 10000, split-half) → GQA causal self-attn with KV cache → `self_o` residual; cross RMSNorm → `cross_q` + Q norm → cross attention over cached cross K/V (scale `1/sqrt(dec_head_dim)`) → `cross_o` residual; FFN SwiGLU residual (no biases). `lm_head` argmax lowest-id tie.
- Cross-attn weights: per generated step accumulate layer softmax rows `[dec_heads, t_enc]`; pass flattened rows (`stride = t_enc`) for accepted tokens only to `align_word_timestamps_dtw`.
- Chunking/timing mirror `CohereAsrGpu::transcribe` (audio >30 s splits via `split_audio_chunks`, offset word times, join texts with spaces, accumulate `mel_ms/enc_ms/dec_ms/total_ms/enc_frames/n_tokens`, `timestamps_exact`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu && cargo test -p model --no-default-features --test cohere_asr_cpu`
Expected: PASS (all unit + integration tests). If the 31 s synthetic test is too slow in debug, use `--release` for that test or reduce to exercising two chunks via a `#[cfg(test)]` helper around the chunk loop while still covering offset math.

- [ ] **Step 6: Commit**

```bash
git add crates/model/src/cohere_asr_cpu crates/model/tests/cohere_asr_cpu.rs
git commit -m "feat(cpu-asr): implement decoder, DTW timestamps, and synthetic end-to-end tests"
```

---

### Task 6: AVX2 and AVX-512 kernels, dispatch, scalar parity

**Files:**
- Modify: `crates/model/src/cohere_asr_cpu/kernels.rs`
- Modify: `crates/model/src/cohere_asr_cpu/mod.rs` (replace `gemm_scalar`/`gemv_scalar` call sites with dispatched `gemm`/`gemv` using `self.simd` and `Pool`)
- Test: in `kernels.rs` tests + `crates/model/tests/cohere_asr_cpu.rs`

**Interfaces:**
- Produces:
  - `pub(crate) fn dequant_block(fmt: WeightFmt, codes: &[u8], params: &[u8], block: usize, out: &mut [f32; 32], path: SimdPath)`
  - `pub(crate) fn gemm(mat: &PackedMat, x: &[f32], m: usize, y: &mut [f32], path: SimdPath, pool: &Pool)`
  - `pub(crate) fn gemv(mat: &PackedMat, x: &[f32], y: &mut [f32], path: SimdPath, pool: &Pool)`
- Dispatch: `Scalar` → existing scalar; `Avx2`/`Avx512` → `#[target_feature(enable = "avx2,fma,f16c")]` / `#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]` x86_64 functions; non-x86_64 compiles scalar fallback. Encoder `gemm` uses blocked f32 GEMM with weight tiles dequantized once per tile and reused across token rows (AVX2 8-lane / AVX-512 16-lane FMA), parallelized over tiles via `Pool`; decoder/`m=1` uses fused per-row dequant+dot `gemv` parallel over rows. Attention/norm/conv/SiLU loops live in target-feature functions or auto-vectorize under the chosen feature; keep all formulas identical to scalar.

- [ ] **Step 1: Write failing SIMD parity tests**

In `kernels.rs`:
- `dequant_block_simd_matches_scalar`: for both `Avx2` (if `SimdPath::resolve(Some("avx2")).is_ok()`) and `Avx512` (if available), all 6 formats, synthetic blocks; assert `max_abs_diff < 1e-6`.
- `gemm_gemv_simd_match_scalar`: matrix rows=33, k=96, m in {1, 3, 17}; for each available SIMD path and all formats compare `gemm`/`gemv` results to scalar with tolerance `max_abs < 1e-3 * max(1, |scalar|)`; also verify `SimdPath::resolve(Some("avx512"))` errors when feature unavailable (skip feature check on AVX-512 hosts).
- `simd_dispatch_uses_pool_threads_safely`: run `gemm` repeatedly on same `Pool` with 4 threads; results identical to scalar and no hangs.

In `crates/model/tests/cohere_asr_cpu.rs`:
- `scalar_vs_simd_end_to_end_parity`: build tiny checkpoint; load engine forcing `LUNATIC_ASR_SIMD=scalar` (note: env var is process-global; run this test with a serialized mutex or test the internal `CohereAsrCpu` with explicit path helper — prefer a private/internal path setter for tests, e.g. `#[cfg(test)]` constructor or env guard); transcribe same PCM with scalar and best available path (`avx2` on this host); assert transcripts equal, `n_tokens` equal, timestamps exact and word bounds equal within `1e-3`; add an internal logits comparison in `mod.rs` unit test (`max_abs(logits) < 1e-3`, argmax equal) for the available path.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu::kernels::tests` and `cargo test -p model --no-default-features --test cohere_asr_cpu scalar_vs_simd_end_to_end_parity`
Expected: compile error (`dequant_block`/`gemm`/`gemv` dispatched functions missing).

- [ ] **Step 3: Implement AVX2 and AVX-512 kernels**

Use stable `std::arch::x86_64` intrinsics (`_mm256_*` / `_mm512_*`, `_mm256_cvtph_ps` / `_mm512_cvtph_ps` for F16, BF16 shift-left-16, nibble unpacking for Q4/Q5, int8 conversion for Q8). Keep weight tiles in small stack buffers (`[f32; 32]` per row/block) to reuse across tokens; do not allocate full f32 copies of weights. Fall back to scalar for any unsupported path; reject forced unavailable path at `SimdPath::resolve`.

- [ ] **Step 4: Run tests to verify they pass (and compile on non-x86 path if possible)**

Run: `cargo test -p model --no-default-features --lib cohere_asr_cpu && cargo test -p model --no-default-features --test cohere_asr_cpu`
Expected: PASS on this AVX2 host (AVX-512 parity test skips when unsupported). Also run `cargo check -p model --no-default-features` to confirm CPU module compiles.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/cohere_asr_cpu crates/model/tests/cohere_asr_cpu.rs
git commit -m "perf(cpu-asr): add runtime-dispatched AVX2/AVX-512 kernels with scalar parity"
```

---

### Task 7: `lunatic-asr` CPU backend and fallback selection

**Files:**
- Modify: `crates/lunatic-asr/src/lib.rs`
- Modify: `crates/lunatic-asr/Cargo.toml` (description only; CPU always compiled, no new feature)
- Create: `crates/lunatic-asr/tests/cpu.rs` (synthetic CPU test)
- Test: unit tests in `crates/lunatic-asr/src/lib.rs` and `crates/lunatic-asr/tests/cpu.rs`

**Interfaces:**
- Consumes: `model::cohere_asr_cpu::{CohereAsrCpu, SimdPath}`, `model::cohere_asr::{CohereAsrConfig, CohereQuant}`, `vk`/`cuda` preflight.
- Produces:
  - `enum BackendEngine` adds unconditional `CohereCpu(model::cohere_asr_cpu::CohereAsrCpu)`.
  - `impl AsrEngine { pub fn load_cpu(dir: &Path, quant: Option<&str>) -> Result<Self>; pub fn load(dir: &Path, quant: Option<&str>, device: Option<usize>) -> Result<Self> }`
  - Private `enum AutoChoice { Cuda, Gpu, Cpu, Unsupported }` and `fn choose_auto_backend(family: ModelFamily, nano_compatible: bool, cuda_ready: bool, gpu_ready: bool) -> AutoChoice`.
  - Private `#[cfg(feature = "cuda")] fn cuda_asr_available() -> bool` (device count > 0, supported cc `(8,6)|(12,0)|(12,1)`, `cuda::runtime::Context::primary(&dev).is_ok()`); `#[cfg(feature = "gpu")] fn gpu_asr_available() -> bool` (`vk::Gpu::new()`; on non-macOS require `gpu.supports_asr()`; on macOS `Ok`).
  - `load_cpu`: errors for non-Cohere with `"CPU backend supports Cohere Transcribe 2.0 only"`; parses quant via `CohereQuant::from_str(quant.unwrap_or(info.default_quant))`; constructs `CohereAsrCpu::load`.
  - `load`: explicit `device=Some(n)` preserves existing CUDA/Vulkan/Metal path (no CPU fallback; errors if no GPU feature); auto (`None`) uses `choose_auto_backend` with `cuda_ready`/`gpu_ready` and `nano_compatible = family == Cohere && { cfg parse + CohereAsrCpu::supports_auto_fallback(&cfg) }`; `Cpu` only for Cohere Nano; non-Nano Cohere with no GPU returns error mentioning `--device cpu` / `AsrEngine::load_cpu`.
  - `transcribe` dispatch arm for `CohereCpu`.

- [ ] **Step 1: Write failing tests**

In `lunatic-asr/src/lib.rs` tests:
- `choose_auto_backend_rules`: table of cases: Nano+none→Cpu; Nano+cuda_ready→Cuda; Nano+gpu_ready→Gpu; Full/non-Nano+none→Unsupported; non-Cohere+none→Unsupported.
- `cpu_family_rejects_non_cohere`: `AsrEngine::load_cpu` on a Whisper-like config dir returns error containing `"Cohere Transcribe 2.0 only"` (write minimal config.json).
- `inspect_model` tests remain unchanged.

In `crates/lunatic-asr/tests/cpu.rs`:
- Build tiny checkpoint (same helper shape as model integration test) with Nano-unmatched dims and a tiny model; `AsrEngine::load_cpu(dir, Some("q4_1"))` loads and transcribes with `TranscribeOptions { language: Some("en"), max_tokens: 2, ..Default::default() }`, returns `Ok` and `timing.total_ms > 0`; transcribe again deterministic.
- `#[cfg(not(any(feature = "gpu", feature = "cuda")))] auto_load_refuses_non_nano: `AsrEngine::load(dir, Some("q4_1"), None)` returns Err containing `"--device cpu"`; `load_cpu` still works.
- `load_cpu_stream_smoke`: create `AsrStream` via `engine.stream(StreamConfig { transcribe: opts, ..Default::default() })`, push two half-second chunks, append each `committed_delta` to a string, call `finalize()` and append its `committed_delta`; assert `Ok`, no panic, and the accumulated string equals the final `u.committed` (same invariant as `tests/live.rs`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lunatic-asr --no-default-features`
Expected: compile error (no `load_cpu`/CPU variant).

- [ ] **Step 3: Implement CPU backend, `load_cpu`, preflight, auto selection**

Notes: preserve CUDA-first preference when `cuda_ready`; only classify preflight failures (no capable device) as fallback, never errors after a capable device is selected. Update module docs header to mention CPU Cohere support and that `--no-default-features` runs Cohere Nano on CPU. Remove the final `#[cfg(not(any(...)))] bail!` unreachable path.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p lunatic-asr --no-default-features && cargo test -p lunatic-asr --no-default-features --lib`
Expected: PASS (with GPU features, CPU tests still run and auto test is cfg-gated).

- [ ] **Step 5: Commit**

```bash
git add crates/lunatic-asr/src/lib.rs crates/lunatic-asr/Cargo.toml crates/lunatic-asr/tests/cpu.rs
git commit -m "feat(asr): wire CPU Cohere backend with explicit load_cpu and Nano auto fallback"
```

---

### Task 8: CLI `cpu` feature, `--device cpu`, and `perf_cohere_asr`

**Files:**
- Modify: `crates/cli/Cargo.toml` (add `cpu = ["lunatic-asr"]`, no default change)
- Modify: `crates/cli/src/lib.rs` (ASR module cfgs, help text)
- Modify: `crates/cli/src/asr.rs` (device parsing/loading helper, help text)
- Modify: `crates/cli/src/main.rs` (ASR branches cfg, `--device` parsing, usage strings)
- Modify: `crates/cli/src/bin/perf_cohere_asr.rs` (cfg + error text)
- Test: unit tests in `crates/cli/src/asr.rs`

**Interfaces:**
- Produces:
  - `#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))] pub mod asr;` and same for `asr_http`; ASR command arms in `main.rs` use same cfg.
  - In `asr.rs`:
    ```rust
    pub enum AsrDeviceArg { Auto, Cpu, Gpu(usize) }
    pub fn parse_device_arg(s: Option<&str>) -> Result<AsrDeviceArg>
    pub fn load_engine(dir: &Path, quant: Option<&str>, device: Option<&str>) -> Result<AsrEngine>
    ```
    `parse_device_arg`: `None`/`Some("auto")` → Auto; `Some("cpu")` case-insensitive → Cpu; numeric → Gpu(n); else error. `load_engine`: Cpu → `AsrEngine::load_cpu`, Gpu(n) → `AsrEngine::load(dir, quant, Some(n))`, Auto → `AsrEngine::load(dir, quant, None)`.
  - `main.rs` transcribe, serve ASR branch, and `asr.rs` benchmark use `load_engine` / `parse_device_arg`; replace eager `parse::<usize>()`.
  - `perf_cohere_asr.rs` gated on `any(feature = "cuda", feature = "vulkan", feature = "cpu")`, error message mentions `--features cpu`.

- [ ] **Step 1: Write failing parser tests**

In `asr.rs` `#[cfg(test)] mod tests`:
- `parse_device_arg_variants`: None→Auto, Some("auto")→Auto, Some("CPU")→Cpu, Some("2")→Gpu(2), Some("gpu")/Some("x")→Err.
- assert `load_engine` error for `Gpu` on a no-GPU build? Keep parse tests only; add help text test in `lib.rs` that `render_help(HelpTopic::Transcribe)` contains `--device <N|cpu>`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lunatic-local --no-default-features --features cpu --lib asr::tests` and `cargo test -p lunatic-local --no-default-features --features cpu --lib` (help test)
Expected: compile error (`AsrDeviceArg`/helper missing) or `--device <N|cpu>` assertion fails.

- [ ] **Step 3: Implement CLI wiring**

Add `cpu` feature; update cfg attributes in `lib.rs`, `main.rs`, `bin/perf_cohere_asr.rs`; implement `parse_device_arg`/`load_engine`; update `main.rs` `serve` ASR branch and `transcribe` to use them; update `--device` help strings in `lib.rs` (`--device <N|cpu>`, describe CPU for Cohere,NVIDIA CUDA/Vulkan/Metal still supported) and `main.rs` usage. Update `asr.rs` benchmark usage string to `[--device N|cpu]` and call `load_engine`; ensure `perf_cohere_asr` builds with `--features cpu`.

- [ ] **Step 4: Run tests and CPU-only builds**

Run: `cargo test -p lunatic-local --no-default-features --features cpu --lib` and `cargo check -p lunatic-local --no-default-features --features cpu --bin lunatic-local --bin perf_cohere_asr --locked`
Expected: PASS / successful build; `--device cpu` reaches `AsrEngine::load_cpu` in CPU-only build; default `cargo check -p lunatic-local --locked` still passes.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/Cargo.toml crates/cli/src/lib.rs crates/cli/src/asr.rs crates/cli/src/main.rs crates/cli/src/bin/perf_cohere_asr.rs
git commit -m "feat(cli): add cpu ASR feature and --device cpu selection"
```

---

### Task 9: Catalog and probe CPU ASR support

**Files:**
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Test: unit tests in both files

**Interfaces:**
- Consumes: `ModelSpec`, `QuantEntry`, `BackendKind`, `MemoryModel`, `HostInfo`, `DetectedGpu`, `FitEntry`, `evaluate_fit`, `render_probe`.
- Produces:
  - `catalog.rs`: `BackendKind::Cpu` (`as_str()="cpu"`, `label()="CPU"`), `MemoryModel::SystemRam` (`as_str()="system_ram"`, `label()="System RAM"`), hardware target `id: "x86-cpu"` (name `"x86_64 CPU (AVX2/FMA, AVX-512 dispatch)"`, os `"Linux / macOS x86_64"`, backend `Cpu`, memory_model `SystemRam`, tp_modes `&[1]`, summary notes Cohere Nano AVX2/AVX-512 + scalar fallback). Add `cohere_nano_presets([..])` returning 7 `QuantEntry`s: existing q4_1/hybrid/q8_0/f16 with `ALL_HW` + `"x86-cpu"`, plus x86-cpu-only q4_0, q5_0, bf16 entries (weights_gib estimates ~0.25/0.30/0.85; notes runtime format). Only `cohere-transcribe-2.0-nano` uses these; Full/Whisper/Nemotron stay GPU-only.
  - `probe.rs`:
    - `HostInfo` new fields: `pub cpu_asr: bool`, `pub cpu_simd: Option<&'static str>` (`"avx512"|"avx2"|"scalar"`), `pub cpu_threads: usize`; populate in `detect_macos`/`detect_linux` via helper `fn detect_cpu_asr() -> (bool, Option<&'static str>)` (x86_64 && avx2+fma+f16c → true; avx512 detection picks `"avx512"` else `"avx2"`; otherwise false/None) and `available_parallelism().unwrap_or(1)`.
    - `FitEntry` fields added: `pub est_mem_gib: f64`, `pub budget_gib: f64`, `pub memory_model: MemoryModel`, `pub target_id: &'static str` (keep `est_mem_per_gpu_gib`/`budget_per_gpu_gib` populated with same values for compatibility).
    - `evaluate_fit`: GPU pass unchanged for GPU target rows; never early-return before CPU pass when `host.cpu_asr` (even if `matched_target_id` is None or `tp_degrees` empty); add CPU ASR pass when `host.cpu_asr && !primary_gpu_supports_asr`: iterate ASR models/quants whose `hardware_ids` contain `"x86-cpu"`, `tp=1`, budget `host.ram_available_gib.unwrap_or(host.ram_total_gib)`, compute `estimate_mem_gib`, status thresholds, hint via `build_hint` with `target_id="x86-cpu"`; skip CPU pass if `opts.kind == Some(ModelKind::Llm)`; GPU pass skips ASR models when GPU lacks supports_asr (so no duplicates).
    - `render_probe` JSON: add `host.cpu_asr: {supported, simd, threads, target_id:"x86-cpu", budget_gib}`; each row adds `est_mem_gib`, `budget_gib`, `memory_model`, `target_id`; keep existing fields. Text: remove early return when `matched_target_id.is_none() && host.cpu_asr`; show `Target: none` + CPU note; remove hard `"ASR unavailable"` continuation when CPU ASR rows exist; ASR table uses `Est RAM`/`RAM budget` labels when rows have `memory_model == SystemRam` (keep `Est Mem`/GPU labels for GPU rows); note when GPU lacks ASR that CPU rows are used and `--device cpu` is available; on GPU-ASR hosts keep rows and add note that `--device cpu` also works.

- [ ] **Step 1: Write failing catalog/probe tests**

In `catalog.rs`: `x86_cpu_catalog_lists_only_cohere_nano_formats`: `render_catalog(CatalogFilter { hardware: Some("x86-cpu"), kind: Some(Asr), .. })` (JSON or text) contains 7 rows: q4_0, q4_1, q5_0, q8_0, f16, bf16, hybrid; no Whisper/Nemotron/Full; `MemoryModel::SystemRam.as_str() == "system_ram"`.
In `probe.rs`:
- update all `HostInfo` constructors with `cpu_asr:false, cpu_simd:None, cpu_threads:1` (existing tests stay passing).
- `cpu_only_host_probe_lists_nano_rows`: x86 host with empty `gpus`, `matched_target_id: None`, `cpu_asr: true`, `cpu_simd: Some("avx2")`, `ram_available_gib: Some(4.0)`, `kind: Some(Asr)`; assert `evaluate_fit` contains 7 Cohere Nano rows with `target_id=="x86-cpu"`, `memory_model==SystemRam`, `tp==1`, statuses runnable/fits; JSON `matched_target == null`, `host.cpu_asr.supported == true`, `models.asr.len() == 7`, rows have `est_mem_gib`/`budget_gib`/`memory_model`/`target_id` and old fields; text contains `ASR Models` and `Cohere Transcribe 2.0 Nano`.
- `gpu_without_asr_keeps_llm_and_adds_cpu_asr`: x86 host with CUDA sm_86 GPU? `supports_asr:false` e.g. nvidia T400-like cc (7,5) targeted `nvidia-ampere`? use existing `mock_cuda_pair` with `supports_asr=false` override and arch x86_64, `cpu_asr:true`; assert LLM rows still present, ASR rows are CPU Nano rows, text has no `ASR unavailable`, JSON has both; and when `cpu_asr:false` existing behavior retained.
- existing `render_probe_json_and_text_split_llm_and_asr` still expects 20 GPU ASR rows on Apple mock (cpu_asr false).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p lunatic-local --no-default-features --lib probe::tests catalog::tests`
Expected: compile error / missing CPU rows.

- [ ] **Step 3: Implement catalog and probe changes**

Implement fields, target, entries, detection, CPU pass, rendering per Interfaces. Keep `HostInfo::supported_tp_degrees()` returning empty for CPU-only host; `evaluate_fit` must handle that via CPU pass. Ensure `render_probe` doesn't panic on empty `entries` on CPU-only host.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p lunatic-local --no-default-features --lib probe::tests catalog::tests && cargo test -p lunatic-local --no-default-features --lib`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs
git commit -m "feat(cli): expose x86 CPU Cohere Nano in catalog and probe"
```

---

### Task 10: Docs, real-model validation, benchmarks and ignored live test

**Files:**
- Create: `crates/lunatic-asr/tests/cpu_live.rs` (ignored live test)
- Create: `recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md`
- Modify: `AGENTS.md`, `README.md`, `recipes/asr-arc-b390.md`

**Interfaces:**
- Consumes: built CLI/binary, real Nano checkpoint + official sample audio/transcripts, JFK WAV.
- Produces: documented commands/results; ignored `cpu_jfk_live` test (uses `AsrEngine::load_cpu` + `transcribe` + `AsrStream`, checks expected JFK words, `timestamps_exact`, and streaming committed text; reads `ASR_MODELS` and `ASR_JFK` env).

- [ ] **Step 1: Add ignored live test**

Create `crates/lunatic-asr/tests/cpu_live.rs` with `#[test] #[ignore = "requires Cohere Nano checkpoint and whisper.cpp samples/jfk.wav"] fn cpu_jfk_live() -> Result<()>` using `ASR_MODELS`/`ASR_JFK`, `AsrEngine::load_cpu(&root.join("cohere-transcribe-2.0-nano"), Some("q4_1"))`, expected normalized JFK words, word timestamps monotonic/in-bounds, and a streaming pass asserting first/stable/committed consistency (mirror `tests/live.rs` structure without `#![cfg(feature = "gpu")]`).

- [ ] **Step 2: Download model/sample artifacts outside git and run unit + live validation**

Download outside repo (e.g. `/tmp/cohere-models`):
```bash
hf download CohereLabs/cohere-transcribe-2.0-nano config.json tokenizer.json processor_config.json generation_config.json model.safetensors tests/samples.json tests/audio --local-dir /tmp/cohere-models/cohere-transcribe-2.0-nano
curl -L https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav -o /tmp/jfk.wav
```
Run:
```bash
cargo test -p model --no-default-features
cargo test -p lunatic-asr --no-default-features
cargo test -p lunatic-local --no-default-features --features cpu
ASR_MODELS=/tmp/cohere-models ASR_JFK=/tmp/jfk.wav cargo test -p lunatic-asr --no-default-features --test cpu_live -- --ignored --nocapture
```
Also run the official sample clips (from `/tmp/cohere-models/cohere-transcribe-2.0-nano/tests/samples.json` + `tests/audio`) through `lunatic-local transcribe <model> <wav> --device cpu --lang <lang> --quant q4_1` and compare to the reference transcript; cover `--mode clean`, multiple languages, `q4_1`, `hybrid`, `q8_0`, `f16`, plus one-clip smoke for `q4_0`, `q5_0`, `bf16`, verify `timestamps_exact` and word bounds. Record exact mismatches (expected tolerance: same behavior as GPU recipe; raw PCM/mel frontend identical).

- [ ] **Step 3: Benchmark on this Zen 2 host**

Build release CPU CLI/perf binary and run warm benchmarks:
```bash
cargo build --release --locked --bin lunatic-local --bin perf_cohere_asr --no-default-features --features cpu
./target/release/perf_cohere_asr --model /tmp/cohere-models/cohere-transcribe-2.0-nano --wav /tmp/jfk.wav --quant q4_1 --device cpu --runs 5 --warmup 2
./target/release/perf_cohere_asr --model /tmp/cohere-models/cohere-transcribe-2.0-nano --wav /tmp/jfk.wav --quant hybrid --device cpu --runs 5 --warmup 2
./target/release/perf_cohere_asr --model /tmp/cohere-models/cohere-transcribe-2.0-nano --wav /tmp/jfk.wav --quant q8_0 --device cpu --runs 5 --warmup 2
```
Record median total/enc/dec ms, RTFx, load time, RSS (e.g. `/usr/bin/time -v`). Acceptance: q4_1 warm RTFx >= 10x and RSS well under 1 GB; if missed, profile/tune kernels/threading before proceeding (do not add int8/VNNI in this task). Also run a ~25 s official clip for the same numbers.

- [ ] **Step 4: Write docs and recipe**

Create `recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md` with build/run commands (`cargo build --release --no-default-features --features cpu --bin lunatic-local`, `transcribe --device cpu`, `serve --device cpu`, `perf_cohere_asr`), env vars, cache note (`cohere-cpu-*` `.asrc`), benchmark table (Zen 2 host hardware, q4_1/hybrid/q8_0 results, load/RSS), parity summary, and other-machine validation commands (`LUNATIC_ASR_SIMD=scalar|avx2|avx512` + auto comparison on AVX-512 machines, expected transcript equality/RTFx). Update `AGENTS.md` ASR section (CPU `--device cpu`, `--no-default-features --features cpu`, `LUNATIC_ASR_SIMD`/`LUNATIC_ASR_THREADS`, cache variant, probe x86-cpu), `README.md` ASR support line, `recipes/asr-arc-b390.md` "no CPU fallback" statement, and `crates/lunatic-asr` doc header if needed.

- [ ] **Step 5: Final verification and commit**

Run:
```bash
cargo test -p model --no-default-features
cargo test -p lunatic-asr --no-default-features
cargo test -p lunatic-local --no-default-features --features cpu
cargo check -p lunatic-local --locked
./target/release/lunatic-local probe --type asr --json
```
Expected: all tests pass; default GPU build checks unchanged; probe on this host reports Cohere Nano CPU rows runnable on `x86-cpu` (if T400 lacks ASR) and `--device cpu` commands work. Commit:
```bash
git add crates/lunatic-asr/tests/cpu_live.rs recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md AGENTS.md README.md recipes/asr-arc-b390.md
git commit -m "docs(cpu-asr): document Cohere Nano CPU mode, validation and benchmarks"
```

---

## Execution Notes

- Run tasks in order; each task leaves the workspace compiling and its own tests passing.
- When a test needs to flip process-wide env vars (`LUNATIC_ASR_SIMD`, `LUNATIC_ASR_THREADS`), avoid races: prefer pure `resolve*` helpers or serialize with a test mutex; never leave env mutated for other tests.
- Keep the working tree free of `/tmp` downloads and generated `.lunatic-*.asrc` files. If a test writes caches, use `tempfile::tempdir()` or `LUNATIC_ASR_CACHE=0`.
- If a real-model transcript differs from the recorded GPU reference, first compare mel frames and a single synthetic logits step between CPU paths; do not mask differences by changing quantization defaults.
