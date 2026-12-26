# Caramel-2 on Apple Silicon Metal — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve `naklecha/caramel-2` (1.1B flow-matching TTS) natively on Apple Silicon through `lunatic-local speak`, `serve` and `/v1/audio/speech`, with best-of-N selection, the full mastering chain, and M5 NAX matrix multiplies.

**Architecture:** A CPU FP32 implementation of the model, vocoder, scorer and mastering is the oracle; a Metal engine (`caramel_gpu.rs` + one `caramel.metal`) reproduces it with BF16 weights imported zero-copy from the safetensors mmaps and FP32 activations. `lunatic-tts` routes a Caramel-2 directory to either engine. Golden fixtures dumped from `caramel.py` (MLX, injected noise) are the reference for both.

**Tech Stack:** Rust, Metal compute shaders (MSL, `vk::Gpu::native_pipe`), `MetalPerformancePrimitives` `matmul2d` on Apple10+, numpy `.npy` fixtures, Python 3 + MLX 0.32.5 for fixture generation only, optional `ffmpeg` subprocess.

**Spec:** `docs/superpowers/specs/2026-12-26-caramel2-metal-design.md` (all formulas, shapes, tolerances and API decisions live there; this plan argues from it).

## Global Constraints

- No new Rust dependencies; no Python or MLX at runtime.
- Weights load zero-copy from `model.safetensors` (BF16), `vocoder.safetensors` (F32), `voices.safetensors`; no sidecar, no conversion.
- Activations, accumulation, RoPE, ODE state and vocoder are FP32; weights are BF16 as stored.
- Every shader op lives in `crates/model/src/caramel.metal`, selected by `#define OP <id>`, compiled with `vk::Gpu::native_pipe`.
- Transformer geometry is fixed: 16 query heads, 2 KV heads, head_dim 128; other values are rejected at load.
- Output: 48 kHz mono F32; WAV is 16-bit PCM via `encode_wav_pcm16(pcm, 48000)` for `speak` and HTTP.
- Streamed PCM is one take, unmastered, `steps` defaults to 7 unless given; buffered WAV defaults `best_of = 4`, `steps = 16`.
- `temperature`, `top_k`, `top_p`, `repetition_penalty` are refused for Caramel unless at defaults; `ref_audio` is refused.
- Fixtures: `crates/model/tests/fixtures/caramel2/`, `.npy` f32/f64 plus `manifest.json`, produced by `tools/caramel_reference/dump_fixtures.py`.
- Tests that need the real weights are `#[ignore]` and read `CARAMEL_DIR` (the `models/caramel-2` directory); tests that need an ASR checkpoint read `LUNATIC_TEST_ASR_DIR`.
- Tolerances (spec, Precision): prefill `lm_h`/`res_h` rel-RMS ≤ 1e-2; one velocity ≤ 1e-2; `nlm_q` after one step ≥ 99 % equal and rel-RMS ≤ 1e-2; vocoder SNR ≥ 40 dB; scorer picks the same take; mastered loudness within 0.1 LU.
- Build check after every task: `cargo check --workspace --tests --locked --features metal`.

## Review Focus

1. Text long enough that `prefix_len + 4 > max_length` (8192) → a clear error naming the limit, never a truncated or one-patch utterance (Task 2 `plan_rejects_text_beyond_max_length`).
2. Unknown `tone`, `voice`, `schedule` names (HTTP, JSONL, CLI) → 400 / exit 2 listing the valid names, not a panic or a wrong default (Task 12 `unknown_tone_voice_schedule_are_rejected`).
3. A second synthesis after the first, same text and seed → identical samples (no leaked KV, vocoder or RNG state) (Task 8 `cpu_engine_is_deterministic_across_calls`, Task 10 `gpu_engine_is_deterministic_across_calls`).
4. Cancel (`AtomicBool`) or deadline during the flow loop → stops before the next patch and returns the `Cancelled`/`Deadline` reason (Task 8 `cpu_stream_cancel_stops_promptly`).
5. A text that is only whitespace or only a pause tag → "text must not be empty" (Task 2 `encode_text_rejects_empty_and_pause_only_text`).

---

### Task 1: Weights, fixture generator and fixtures

**Files:**
- Create: `tools/caramel_reference/dump_fixtures.py`
- Create: `crates/model/tests/fixtures/caramel2/*.npy`, `manifest.json`
- Create: `crates/model/src/caramel/fixtures.rs` (test-support npy reader, `#[cfg(test)]` or `pub mod fixtures` behind nothing — used by tests only)
- Modify: `crates/model/src/lib.rs` (`pub mod caramel;`)

**Interfaces:**
- Produces: `caramel::fixtures::read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)>` (f32 or f64 `.npy`, f64 widened to f32 with a note; errors on other dtypes); `manifest.json` keys listed below.

- [ ] **Step 1: Download the weights**

Run: `mkdir -p models/caramel-2 && cd models/caramel-2 && for f in config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors NOTICE LICENSE; do curl -sL -o $f https://huggingface.co/naklecha/caramel-2/resolve/main/$f; done && ls -la`
Expected: `model.safetensors` 2,201,743,416 bytes total family; `python3 -c "import struct,sys;n=struct.unpack('<Q',open('model.safetensors','rb').read(8))[0];print(n)"` prints a header length and the file parses.

- [ ] **Step 2: Write `dump_fixtures.py`**

The script imports `caramel.py` from `/tmp/caramel` (path via `--caramel-dir`, default `/tmp/caramel`), weights from `--weights` (default `models/caramel-2`), output `--out` (default `crates/model/tests/fixtures/caramel2`). It monkeypatches `mx.random.normal` to return `numpy.random.default_rng(seed).standard_normal(shape).astype(bfloat16)` for the per-take seeds (`697 + k`) and saves each noise it injects. It writes, per the spec's Testing list:

| File | Contents (all f32 unless noted) |
|---|---|
| `tokens.json` | `{"cases": [{"text", "tone", "ids"}]}` ten cases |
| `sched.npy` | for steps 7 and 16 and each of the 4 schedules: `t`, `dt`, `w`, `zero` (stacked with a `sched.json` index) |
| `rope_lm.npy`, `rope_local.npy` | cos/sin rows 0..3, 61, 64 (lm) and 0..10 (local) |
| `prefill.npz` → split into `prefill_<voice>_{ids,lm_h,res_h}.npy` | both voices, text `"Wait, hold on... you actually got the apartment?"` tone `normal` |
| `step_noise.npy`, `step_velocity.npy`, `step_pred.npy`, `step_emb.npy`, `step_nlmq.npy`, `step_resh.npy`, `step_stoplogits.npy` | seed 697 take 0, patch 0 |
| `patches_pred.npy`, `patches_stop.json` | full `_patches` for `"I did. <p:500> I, um... I still can't believe it."` with injected noise, `[T, 4, 64]` and the stop index |
| `voc_full.npy`, `voc_stream1.npy`, `voc_stream2.npy` | buffered waveform and the two streamed chunks for the same patches |
| `score_patch0.npy`, `score_wav0.npy`, `score_patch1.npy`, `score_wav1.npy`, `score.json` | two takes (seeds 697, 698) and their reference `score` components |
| `master_in.npy`, `master_out.npy` (f64) | `_master_audio` output without ffmpeg on `voc_full`, plus `master_filters.json` (scipy `sos` rows and the biquad coefficients for 48 kHz) |

- [ ] **Step 3: Run it**

Run: `python3 tools/caramel_reference/dump_fixtures.py --caramel-dir /tmp/caramel --weights models/caramel-2 --out crates/model/tests/fixtures/caramel2`
Expected: every file above exists; `du -sh crates/model/tests/fixtures/caramel2` under 2 MB.

- [ ] **Step 4: Write the npy reader and its test**

Test `caramel::fixtures::tests::read_npy_reads_f32_and_f64` in `fixtures.rs`: write a 2×3 f32 and a 2×2 f64 `.npy` with numpy-shaped headers by hand (Python-free: header string `{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }` padded to 64 bytes), assert shape and values.

- [ ] **Step 5: Run the test and the fixture manifest test**

Run: `cargo test --locked -p model --lib caramel::fixtures`
Expected: PASS. Then `cargo test --locked -p model --lib caramel::tests::fixture_manifest_matches_files` (reads `manifest.json`, asserts each listed file exists and its first npy dims equal the manifest's) → PASS.

- [ ] **Step 6: Commit**

```bash
git add tools/caramel_reference crates/model/tests/fixtures/caramel2 crates/model/src/caramel/fixtures.rs crates/model/src/lib.rs
git commit -m "feat(caramel): reference fixtures from caramel.py and an npy reader"
```

---

### Task 2: Config, weights, tokenization and request planning

**Files:**
- Create: `crates/model/src/caramel/mod.rs`, `crates/model/src/caramel/config.rs`, `crates/model/src/caramel/weights.rs`
- Test: `crates/model/src/caramel/config.rs` (`#[cfg(test)]`), `crates/model/tests/caramel2_tokens.rs`

**Interfaces:**
- Produces:
  - `pub struct CaramelConfig` with the fields of spec §Config (`sample_rate: u32, patch_size: usize, feat_dim: usize, max_length: usize, fsq_dim: usize, fsq_scale: f32, backbone: StackConfig, encoder: StackConfig, flow: StackConfig, vocoder_rates: [usize; 6]`); `StackConfig { hidden_size, intermediate_size, num_layers, num_heads, num_kv_heads, head_dim: usize, rms_eps: f32, rope_theta: f32, rope_short_factor: Vec<f32>, rope_long_factor: Vec<f32>, residual_layers: usize, residual_no_rope: bool, vocab_size: Option<usize> }`.
  - `impl CaramelConfig { pub fn from_dir(dir: &Path) -> Result<Self>; fn validate(&self) -> Result<()> }` — `validate` rejects `num_heads != 16 || num_kv_heads != 2 || head_dim != 128` and `sample_rate != 48000 || patch_size != 4 || feat_dim != 64`.
  - `pub const CARAMEL_VOICES: [&str; 2]`, `pub const CARAMEL_TONES: [(&str, &str); 6]`, `pub const CARAMEL_SCHEDULES: [&str; 4]` with the spec's exact strings; `pub fn tone_text(tone: &str) -> Result<&'static str>`.
  - `pub const BOS_ID: u32 = 1; pub const AUDIO_START_ID: u32 = 101; pub const PAUSE_TOKENS: [(&str, u32); 3]`.
  - `pub fn encode_text(tok: &tokenizer::Tokenizer, text: &str, tone: &str) -> Result<Vec<u32>>` (spec §Text to tokens).
  - `pub struct Plan { pub prefix_len: usize, pub cap: usize, pub cache_len: usize }`; `pub fn plan(text_len: usize, ref_len: usize, requested_cap: usize, max_length: usize) -> Result<Plan>` (spec §Prefill rules; `requested_cap == 0` = automatic; error when `prefix_len + 4 > max_length`).
  - `pub struct CaramelWeights { pub cfg: CaramelConfig, model: Safetensors, vocoder: Safetensors, voices: Safetensors }` with `pub fn open(dir: &Path) -> Result<Self>`, `pub fn tensor(&self, name: &str) -> Result<TensorRef<'_>>` (renames `estimator.*` → `feat_decoder.estimator.*`), `TensorRef { pub dtype: Dtype, pub shape: Vec<usize>, pub bytes: &[u8] }` with `fn as_f32(&self) -> Result<&[f32]>` and `fn as_bf16(&self) -> Result<&[u8]>`, `pub fn voice_len(&self, voice: usize) -> Result<usize>`, `pub fn file_range(&self, name) -> Result<(PathBuf, u64, u64)>` (delegates to `Safetensors::tensor_file_range`, for mmap import).

- [ ] **Step 1: Write the failing tests**

`crates/model/tests/caramel2_tokens.rs`: `encode_text_matches_reference` loads `CARAMEL_DIR` tokenizer (`#[ignore]` otherwise), reads `tokens.json`, and for each case asserts `encode_text(tok, text, tone) == ids`. `encode_text_rejects_empty_and_pause_only_text` (pure): `"   "` and `"<p:200>"` → `Err` containing "text must not be empty". `unknown_tone_is_rejected`: `"cheery"` → `Err` listing the six tones.

In `config.rs`: `from_dir_rejects_other_geometry` writes a temp `config.json` with `num_kv_heads: 8` → `Err` mentioning `num_kv_heads`. `plan_matches_reference_rules`: `(text_len 12, ref 61, 0, 8192)` → `prefix_len 73, cap 76, cache_len 256`; `(12, 61, 5, 8192)` → `cap 5`; `(8100, 61, 0, 8192)` → `Err` mentioning `max_length`; `plan_rejects_text_beyond_max_length` is that last case.

- [ ] **Step 2: Run them and see them fail**

Run: `cargo test --locked -p model --test caramel2_tokens; cargo test --locked -p model --lib caramel::config`
Expected: compile errors (`encode_text`, `plan` not found).

- [ ] **Step 3: Implement `config.rs`, `weights.rs`, `mod.rs`**

`mod.rs` declares `pub mod config; pub mod weights; pub mod fixtures;` and the rest as later tasks add them; `lib.rs` gets `pub mod caramel;`. `encode_text` collapses whitespace with a split on ASCII whitespace, splits on the three literal tags, encodes chunks with `Tokenizer::encode` (no added specials), and if the tokenizer crate's `encode` adds a BOS for this tokenizer (seen as a leading `1` on a chunk), strips exactly that leading `1` and a `tone_text` prefix is applied before splitting.

- [ ] **Step 4: Run the tests**

Run: the Task 2 Step 2 commands plus `CARAMEL_DIR=models/caramel-2 cargo test --locked -p model --test caramel2_tokens -- --ignored`
Expected: PASS. If `encode_text` needed the BOS-strip branch, keep it and add `encode_text_does_not_double_bos` (a chunk `"hello"` yields no `1` inside the sequence).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel/mod.rs crates/model/src/caramel/config.rs crates/model/src/caramel/weights.rs crates/model/src/lib.rs crates/model/tests/caramel2_tokens.rs
git commit -m "feat(caramel): config, zero-copy weights, text encoding and request planning"
```

---

### Task 3: Schedules, RoPE and time tables

**Files:**
- Create: `crates/model/src/caramel/tables.rs`
- Test: in `tables.rs`

**Interfaces:**
- Produces: `pub struct FlowSchedule { pub dts: Vec<f32>, pub ws: Vec<f32>, pub zero: usize }`; `pub fn guidance_schedule(steps: usize, name: &str) -> Result<FlowSchedule>`; `pub fn rope_table(cache_len: usize, head_dim: usize, theta: f32, ext: &[f32]) -> Result<(Vec<f32>, Vec<f32>)>` (cos, sin interleaved per row as `[cache_len][head_dim]`); `pub fn sin_embedding(t: f32, hidden: usize) -> Vec<f32>` (BF16-rounded per element via `half::bf16::from_f32(x).to_f32()`); `pub fn rounds_to_bf16(x: f32) -> f32`.

- [ ] **Step 1: Write the failing tests**

`guidance_schedule_matches_reference` reads `sched.npy`/`sched.json`: for `steps ∈ {7, 16}` and all four names, `dts`, `ws` and `zero` equal within 1e-6. `rope_tables_match_reference`: `rope_table(8192, 128, 10000.0, &cfg.backbone.rope_short_factor)` rows 0..3 and 61 equal `rope_lm.npy` within 1e-6; `rope_table(64, 128, 10000.0, ...)` rows 0..10 equal `rope_local.npy`. `sin_embedding_matches_reference` (fixture `time_emb.npy` for `t = 0.0` and `t = 1.0`, added to the Task 1 script if absent): within 1e-6. `unknown_schedule_is_rejected`.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked -p model --lib caramel::tables`
Expected: compile error.

- [ ] **Step 3: Implement `tables.rs`** per spec §RoPE tables, §Per-patch loop (schedule) and the time embedding.

- [ ] **Step 4: Run the tests**

Run: `cargo test --locked -p model --lib caramel::tables`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel/tables.rs crates/model/src/caramel/mod.rs
git commit -m "feat(caramel): guidance schedules, RoPE and time tables"
```

---

### Task 4: CPU model — prefill, flow step, autoregressive step

**Files:**
- Create: `crates/model/src/caramel/cpu.rs`, `crates/model/src/caramel/model.rs` (stack math shared with tests: RMSNorm, linear, attention, block, stacks, FSQ, bridges)
- Test: `crates/model/tests/caramel2_cpu_steps.rs`

**Interfaces:**
- Produces: `pub struct CaramelModel<'w> { cfg: &CaramelConfig, w: &'w CaramelWeights }` with `pub fn prefill(&self, text_ids: &[u32], voice: usize) -> Result<PrefillState>`; `PrefillState { pub lm_h: Vec<f32> [2048], pub res_h: Vec<f32> [2048], pub base_kv: Vec<f32> [14][2][cache_len][128] (k then v: `[layer][2][cache][128]`), pub res_kv: Vec<f32> [4][...], pub prefix_len: usize, pub cache_len: usize }`; `pub fn velocity(&self, x: &[f32] [4*64], mu_pos: &[f32] [2*1024], t_emb: &[f32] [1024], cond: &[f32] [4*1024]) -> Result<Vec<f32>>` returning the positive branch `[4*64]` (the negative branch is computed with `mu = 0`); `pub fn time_table(&self, steps: usize, schedule: &str) -> Result<Vec<Vec<f32>>>`; `pub fn ar_step(&self, st: &mut PrefillState, pred: &[f32], pos: usize) -> Result<ArStep { pub stop_logits: [f32; 2], pub lm_h: Vec<f32>, pub res_h: Vec<f32>, pub emb: Vec<f32>, pub nlm_q: Vec<f32> }>` (one take: `B = 1`; the batched version is Task 5).
- Dense products parallelise over output rows with `std::thread::scope` (at most `available_parallelism` threads).

- [ ] **Step 1: Write the failing tests** (`#[ignore]`, need `CARAMEL_DIR`)

`prefill_matches_reference`: both voices, `lm_h` and `res_h` rel-RMS ≤ 1e-2 against `prefill_<voice>_*.npy`. `velocity_matches_reference`: `step_noise` → `x`, `mu` built from the fixture `lm_h`/`res_h` through `lm_to_dit_proj`/`res_to_dit_proj` (the test calls those via the model: `pub fn mu(&self, lm_h, res_h) -> Result<Vec<f32>>`), `t_emb = time_table[zero]`, `cond = cond_proj(zeros)` → `velocity` ≤ 1e-2 rel-RMS vs `step_velocity.npy`. `ar_step_matches_reference`: `emb`, `nlm_q`, `res_h` and stop logits per the spec's tolerance.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked -p model --test caramel2_cpu_steps`
Expected: compile error.

- [ ] **Step 3: Implement `model.rs` and `cpu.rs`**

Follow spec §Model exactly; K/V for the voice prefix come from `voices.bk/bv/rk/rv` (BF16 → F32).

- [ ] **Step 4: Run the tests**

Run: `CARAMEL_DIR=models/caramel-2 cargo test --release --locked -p model --test caramel2_cpu_steps -- --ignored --nocapture`
Expected: PASS (print the rel-RMS values).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel/model.rs crates/model/src/caramel/cpu.rs crates/model/src/caramel/mod.rs crates/model/tests/caramel2_cpu_steps.rs
git commit -m "feat(caramel): CPU prefill, flow velocity and autoregressive step against MLX fixtures"
```

---

### Task 5: CPU takes, loop and streaming semantics

**Files:**
- Modify: `crates/model/src/caramel/cpu.rs`
- Create: `crates/model/src/caramel/rng.rs`
- Test: `crates/model/tests/caramel2_cpu_loop.rs`

**Interfaces:**
- Produces: `pub struct CaramelRequest { pub text_ids: Vec<u32>, pub voice: usize, pub seed: u64, pub steps: usize, pub best_of: usize, pub schedule: String, pub max_patches: usize, pub chunk_frames: usize, pub deadline: Option<Duration>, pub cancel: Option<Arc<AtomicBool>> }`; `pub struct Take { pub patches: Vec<f32> /* [T][4*64] */, pub stopped: bool }`; `pub struct CaramelRng(u64)` with `pub fn new(seed: u64) -> Self`, `pub fn normal(&mut self) -> f32` (xorshift64* + Box–Muller), `pub fn noise_for(&mut self, n: usize) -> Vec<f32>`; `impl CaramelModel { pub fn run_takes(&self, text_ids, voice, noise: &[Vec<f32>] /* per take: [cap][4*64] */, steps, schedule, max_patches, deadline, cancel) -> Result<Vec<Take>> }`; `pub fn inject_or_draw_noise(seed: u64, best_of: usize, cap: usize, injected: Option<&[Vec<f32>]>) -> Vec<Vec<f32>>`.

- [ ] **Step 1: Write the failing tests** (`#[ignore]`)

`run_takes_matches_reference_first_patches`: with `patches_pred.npy` as the injected noise for take 0 (and drawn noise for a second take), the first 6 patches have rel-RMS ≤ 2e-2 and the stop index equals `patches_stop.json` or differs by at most 1 (print both). `takes_stop_and_cap_rules`: synthetic short take with `max_patches = 3` → `stopped == false`, 3 patches (pure logic via `run_takes` on a 1-patch cap with `max_patches = 1`).

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked -p model --test caramel2_cpu_loop`
Expected: compile error.

- [ ] **Step 3: Implement the loop** (spec §Per-patch loop, §Takes: `i > 2` stop rule, `runaway_cap` with `median * 1.35 + 4` once `(B+1)//2` takes finished, all-finished break; deadline and `cancel` checked at every patch boundary).

- [ ] **Step 4: Run the tests**

Run: `CARAMEL_DIR=models/caramel-2 cargo test --release --locked -p model --test caramel2_cpu_loop -- --ignored --nocapture`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel/cpu.rs crates/model/src/caramel/rng.rs crates/model/tests/caramel2_cpu_loop.rs
git commit -m "feat(caramel): batched takes, seeded noise and stop rules on CPU"
```

---

### Task 6: CPU vocoder with carried state

**Files:**
- Create: `crates/model/src/caramel/vocoder.rs`
- Test: `crates/model/tests/caramel2_vocoder.rs`

**Interfaces:**
- Produces: `pub struct VocoderWeights { ... }` parsed from `vocoder.safetensors` by `pub fn load(st: &Safetensors, rates: &[usize; 6]) -> Result<VocoderWeights>`; `pub struct Vocoder { w: VocoderWeights }`; `pub struct VocoderState { /* per-key left context and overlap tails */ }`; `impl Vocoder { pub fn decode(&self, latents: &[f32] /* [T*4][64] */, state: Option<&mut VocoderState>) -> Result<Vec<f32>> }` (48 kHz mono; `state == None` = zero left context and no overlap-add, as the reference's buffered path).

- [ ] **Step 1: Write the failing tests**

`vocoder_buffered_matches_reference` (`#[ignore]`, `CARAMEL_DIR`): `patches_pred` → `decode(.., None)` vs `voc_full.npy`: SNR ≥ 40 dB and equal length `T*4*1920`. `vocoder_stream_equals_buffered` (`#[ignore]`): decode in chunks of 8 frames then 4 (or the fixture's split) with carried state; the concatenation equals the buffered output within 1e-4 absolute (the first chunk's zero context matches the buffered path's zeros). Pure tests: `conv_transpose_length_and_overlap`: a synthetic `[1, L, 1]` input with `K = 4, s = 2` produces `(L-1)*2 + 4` samples before trim and the carried tail adds correctly to the next chunk; `snake_is_x_plus_sin_sq_over_a`.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked -p model --test caramel2_vocoder`
Expected: compile error.

- [ ] **Step 3: Implement `vocoder.rs`** (spec §Vocoder: depthwise causal k=7 with dilation, pointwise, transposed conv with `trim` tail carry and overlap-add, snake, final tanh).

- [ ] **Step 4: Run the tests**

Run: `cargo test --locked -p model --test caramel2_vocoder && CARAMEL_DIR=models/caramel-2 cargo test --locked -p model --test caramel2_vocoder -- --ignored`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel/vocoder.rs crates/model/tests/caramel2_vocoder.rs
git commit -m "feat(caramel): causal streaming conv vocoder on CPU"
```

---

### Task 7: DSP, candidate scoring and mastering

**Files:**
- Create: `crates/model/src/caramel/dsp.rs`, `crates/model/src/caramel/score.rs`, `crates/model/src/caramel/master.rs`
- Test: `crates/model/tests/caramel2_dsp.rs`

**Interfaces:**
- Produces (dsp.rs): `pub fn butter_bandpass(order: usize, lo: f64, hi: f64, fs: f64) -> Result<Vec<[f64; 6]>>`, `pub fn butter_highpass(order: usize, cutoff: f64, fs: f64) -> Result<Vec<[f64; 6]>>`, `pub fn sosfilt(sos: &[[f64; 6]], x: &[f64]) -> Vec<f64>`, `pub fn lfilter(b: &[f64; 3], a: &[f64; 3], x: &[f64]) -> Vec<f64>`, `pub fn integrated_loudness(x: &[f64], rate: u32) -> f64`, `pub fn minimum_filter1d(x: &[f64], size: usize, origin: isize) -> Vec<f64>`, `pub fn gaussian_filter1d(x: &[f64], sigma: f64, truncate: f64) -> Vec<f64>`.
- (score.rs): `pub struct ScoreCandidate<'a> { pub patches: &'a [f32] /* [T*4][64] */, pub wav: &'a [f32], pub stopped: bool }`; `pub struct ScoreComponents { pub hnr: f64, pub fry_frac: f64, pub bleed_pen: f64, pub sim: f64, pub dur_dev: f64, pub stop_pen: f64, pub score: f64 }`; `pub fn score_components(c: &ScoreCandidate, ref_vec: &[f32], med_dur: f64, sr: u32) -> ScoreComponents`; `pub fn score_candidates<'a>(cs: &[ScoreCandidate<'a>], ref_vec: &[f32], sr: u32) -> usize`.
- (master.rs): `pub fn find_ffmpeg() -> Option<PathBuf>` (PATH then `/opt/homebrew/bin/ffmpeg`; `LUNATIC_CARAMEL_NO_FFMPEG=1` → None); `pub fn master_audio(audio: &[f32], rate: u32, target_lufs: f64, ffmpeg: Option<&Path>) -> Vec<f32>`.

- [ ] **Step 1: Write the failing tests**

`butter_coefficients_match_scipy`: coefficients from `master_filters.json` within 1e-9 for `butter(3, [80, 3400])`, `butter(3, [150, 3400])`, `butter(2, 72, highpass)` at 48 kHz. `integrated_loudness_of_reference_sine`: a −23 dBFS 997 Hz sine of 10 s reads −23.0 ± 0.1 LU; `integrated_loudness_matches_reference` for `master_in.npy` (f64) within 0.1 LU of the value in `master_filters.json`. `sosfilt_matches_scipy_output`: `master_filters.json` holds scipy's output for a 5-sample impulse; assert within 1e-9. `score_picks_reference_take`: `score.json` components within 1e-3 and the same index as the reference. `master_matches_reference_without_ffmpeg`: `master_audio(master_in, 48000, -16.0, None)` equals `master_out.npy` within 1e-4 absolute. `minimum_filter_and_gaussian_match_scipy`: fixtures in `master_filters.json` (random 200-sample input → outputs) within 1e-9.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked -p model --test caramel2_dsp`
Expected: compile error.

- [ ] **Step 3: Implement `dsp.rs`, `score.rs`, `master.rs`** (spec §Candidate scoring, §Mastering; Butterworth via analog prototype → band transform → bilinear → SOS in scipy's pairing order; direct autocorrelation over lags 120..738; the ffmpeg round trip with the reference's exact arguments).

- [ ] **Step 4: Run the tests**

Run: `cargo test --locked -p model --test caramel2_dsp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel/dsp.rs crates/model/src/caramel/score.rs crates/model/src/caramel/master.rs crates/model/tests/caramel2_dsp.rs
git commit -m "feat(caramel): scipy-compatible filters, loudness, take scoring and mastering"
```

---

### Task 8: `CaramelCpu` engine end to end

**Files:**
- Modify: `crates/model/src/caramel/mod.rs`, `crates/model/src/caramel/cpu.rs`
- Test: `crates/model/tests/caramel2_cpu_e2e.rs`

**Interfaces:**
- Produces: `pub struct CaramelResult { pub pcm: Vec<f32>, pub sample_rate: u32, pub timing: CaramelTiming, pub best: Option<usize>, pub patches: usize }`; `pub struct CaramelTiming { pub prep_ms, prefill_ms, flow_ms, lm_ms, vocoder_ms, score_ms, master_ms, ttfa_ms: f64 }`; `pub enum CaramelStop { Eos, MaxPatches, Cancelled, Deadline, ConsumerClosed }` and `pub stop: CaramelStop` in `CaramelResult` (`Cancelled`/`Deadline` still return `Ok` with the audio produced so far); `pub struct CaramelCpu { cfg, weights, voices, vocoder }` with `pub fn load(dir: &Path) -> Result<Self>`, `pub fn generate(&mut self, req: &CaramelRequest) -> Result<CaramelResult>` (best_of takes → vocoder each → score → master), `pub fn generate_unmastered(&mut self, req: &CaramelRequest) -> Result<(Vec<Take>, Vec<Vec<f32>>)>` and `pub fn stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, req: &CaramelRequest, on_chunk: F) -> Result<CaramelResult>` (one take, `chunk_frames` per chunk, unmastered, `pcm` empty; the callback returning `Ok(false)` stops with `ConsumerClosed`).

- [ ] **Step 1: Write the failing tests** (`#[ignore]`, `CARAMEL_DIR`)

`cpu_generate_produces_48k_mastered_audio`: `"Hey, um... I'm Caramel."`, voice female, `best_of = 1, steps = 4`: `sample_rate == 48000`, `pcm.len()` in `4..=60` patches × 7680 samples, all finite, peak ≤ 10^(-1.3/20) + 1e-3 (mastered ceiling −1.35 dBFS with tolerance). `cpu_engine_is_deterministic_across_calls`: two `generate` calls with the same request → identical `pcm`. `cpu_stream_matches_generate_take`: `stream` with the same seed, `steps = 4, chunk_frames = 8` → concatenated chunks equal `generate_unmastered`'s take waveform within 1e-4 absolute. `cpu_stream_cancel_stops_promptly`: cancel flag set from the chunk callback → `stop == ConsumerClosed`, returns within one patch of work.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked -p model --test caramel2_cpu_e2e`
Expected: compile error.

- [ ] **Step 3: Implement** `CaramelCpu` (timing fields filled; `flow_ms` = all flow steps, `lm_ms` = all autoregressive steps).

- [ ] **Step 4: Run the tests**

Run: `CARAMEL_DIR=models/caramel-2 cargo test --release --locked -p model --test caramel2_cpu_e2e -- --ignored --nocapture`
Expected: PASS with printed timings.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel crates/model/tests/caramel2_cpu_e2e.rs
git commit -m "feat(caramel): CPU engine with generate/stream, timing and cancellation"
```

---

### Task 9: Metal transformer kernels

**Files:**
- Create: `crates/model/src/caramel.metal`, `crates/model/src/caramel_gpu.rs` (kernel table and helpers only in this task)
- Test: `crates/model/tests/caramel2_metal_kernels.rs`

**Interfaces:**
- Produces in `caramel_gpu.rs`: `pub const MSL: &str = include_str!("caramel.metal")`; `pub struct CaramelParams { n0..n5: u32, f0, f1: f32 }` (`#[repr(C)]`, `bytemuck::Pod`); `#[derive(Clone, Copy)] pub enum COps { Linear, Rmsnorm, RopeWrite, AttnStep, AttnPrefill, AttnSmall, Swiglu, Fsq, Residual, FinalNorm, StopHead, Mu, FlowUpdate }` with `fn id(self) -> u32` (0..12) and `pub fn compile_op(gpu: &Gpu, op: COps, bufs: &[&Buf], local: u32) -> Result<Pipe>` (`format!("#define OP {}\n{MSL}")`, push size `size_of::<CaramelParams>()`); `pub fn upload_f32(gpu, &[f32]) -> Result<Buf>`, `pub fn upload_bf16_bytes(gpu, &[u8]) -> Result<Buf>`, `pub fn read_f32(gpu, &Buf, len) -> Result<Vec<f32>>`, `pub fn alloc_f32(gpu, len) -> Result<Buf>`.
- The `linear` op takes bindings `[x f32 [M][K], w_bf16 (one or two segments: `w0, w1` optional), bias f32 or empty, out f32 [M][N]]` with `n0 = K, n1 = N (segment 0), n2 = N (segment 1 or 0), n3 = M, n4 = has_bias` and runs `q,k,v` as three segments in one dispatch when asked (`n5 = segment count`, buffers `w_q, w_k, w_v`); on Apple10+ with NAX it uses `matmul2d` as spec §Matrix multiply says, otherwise `simdgroup_matrix`; both stage activations and weights as `half`.

- [ ] **Step 1: Write the failing parity tests** (synthetic random BF16 weights and f32 inputs; CPU reference computed in the test with plain loops; `--features metal`; skip cleanly when no Metal device)

`linear_matches_cpu_for_m_1_4_11_22_88` (K = 1024, N = 4096; K = 2048, N = 2560 qkv three-segment; rel-RMS ≤ 1e-3, max abs ≤ 2e-2 on values of magnitude ~1), `rmsnorm_matches_cpu`, `rope_write_matches_cpu` (rows of the Task 3 table), `attn_step_matches_cpu` (cache 512, pos 73), `attn_prefill_matches_cpu` (prefix 61, text 12), `attn_small_matches_cpu` (`[2][11]` rows), `swiglu_fused_matches_cpu`, `fsq_matches_cpu` (exact equality of rounded levels), `flow_update_matches_cpu` (one ODE step math).

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked --features metal -p model --test caramel2_metal_kernels`
Expected: compile error.

- [ ] **Step 3: Implement `caramel.metal` ops 0..12 and the Rust helpers.**

- [ ] **Step 4: Run the tests**

Run: `cargo test --locked --features metal -p model --test caramel2_metal_kernels`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel.metal crates/model/src/caramel_gpu.rs crates/model/src/lib.rs crates/model/tests/caramel2_metal_kernels.rs
git commit -m "feat(caramel): Metal transformer kernels with simdgroup_matrix"
```

---

### Task 10: Metal engine — prefill, flow loop, autoregressive loop

**Files:**
- Modify: `crates/model/src/caramel_gpu.rs`
- Test: `crates/model/tests/caramel2_gpu_engine.rs`

**Interfaces:**
- Produces: `pub struct CaramelGpu { gpu: Gpu, cfg: CaramelConfig, weights (mmap-imported `Buf`s by tensor name), voices, kernels, frame: Buf /* `FrameState { pos, step, takes, flags }` */, scratch }`; `impl CaramelGpu { pub fn load(gpu: Gpu, dir: &Path) -> Result<Self>; pub fn prefill(&mut self, text_ids: &[u32], voice: usize, plan: &Plan) -> Result<()>; pub fn flow_steps(&mut self, noise: &Buf, steps: usize, schedule: &FlowSchedule, t_embs: &Buf) -> Result<()>; pub fn ar_step(&mut self, pos: usize) -> Result<StopReadback>; pub fn generate(&mut self, req: &CaramelRequest) -> Result<CaramelResult>; pub fn stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, req: &CaramelRequest, on_chunk: F) -> Result<CaramelResult> }` (same `CaramelResult`, scoring and mastering on the host with Task 7's functions).

- [ ] **Step 1: Write the failing tests** (`#[ignore]`, `CARAMEL_DIR`, skip without Metal)

`gpu_prefill_matches_reference`: `lm_h`/`res_h` rel-RMS ≤ 1e-2 vs `prefill_*_*.npy` and ≤ 1e-3 vs `CaramelCpu`'s values. `gpu_flow_and_ar_step_match_reference`: `step_*` fixtures at the spec's tolerances. `gpu_engine_is_deterministic_across_calls`: two `generate` runs → identical `pcm`. `gpu_matches_cpu_take`: injected noise → first 6 patches rel-RMS ≤ 1e-3 vs CPU. `gpu_stream_matches_generate_unmastered`.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked --features metal -p model --test caramel2_gpu_engine`
Expected: compile error.

- [ ] **Step 3: Implement the engine**: import every weight with `gpu.import_from_mmap` from the safetensors file ranges; allocate activations per cache bucket; build one `RecordedCmd` per flow step, per autoregressive step and per vocoder chunk (Task 11 adds the vocoder); `FrameState` carries `pos` and `step`.

- [ ] **Step 4: Run the tests**

Run: `CARAMEL_DIR=models/caramel-2 cargo test --release --locked --features metal -p model --test caramel2_gpu_engine -- --ignored --nocapture`
Expected: PASS with printed timings; record `flow_ms`, `lm_ms` per patch in the recipe (Task 13).

- [ ] **Step 4b: Add the M5 NAX variant and its compile test**

`nax_kernels_compile_with_family_10_defines`: for each `COps` that has a NAX branch (`Linear`, `Swiglu`, `Fsq`'s linears), compile with `"#define LUNATIC_APPLE_FAMILY 10\n#define LUNATIC_HAS_NAX 1\n#define OP {id}\n{MSL}"` via `gpu.native_pipe` — pipeline creation must succeed on M4 (compile-only, as `neutrino/metal.rs` tests do), and `LUNATIC_ENABLE_NAX=0` must select the `simdgroup_matrix` branch on an Apple10+ device (`gpu.has_nax()` gate in Rust, read once at load).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel_gpu.rs crates/model/src/caramel.metal crates/model/tests/caramel2_gpu_engine.rs
git commit -m "feat(caramel): Metal engine (prefill, flow loop, autoregressive loop) with M5 NAX branch"
```

---

### Task 11: Metal vocoder

**Files:**
- Modify: `crates/model/src/caramel.metal` (ops `ConvDw`, `Conv1x1`, `ConvTranspose`, `Snake`, `VocoderTail`), `crates/model/src/caramel_gpu.rs`
- Test: extend `crates/model/tests/caramel2_gpu_engine.rs`

**Interfaces:**
- Produces: `impl CaramelGpu { pub fn vocoder_decode(&mut self, patches: &Buf /* [T*4][64] f32 */, frames: usize, state: Option<&mut GpuVocoderState>) -> Result<Vec<f32>> }`; `pub struct GpuVocoderState { ctx: Vec<Buf>, tails: Vec<Buf> }` with `pub fn reset(&mut self)`.

- [ ] **Step 1: Write the failing tests** (`#[ignore]`)

`gpu_vocoder_matches_reference`: SNR ≥ 40 dB vs `voc_full.npy` for `patches_pred`. `gpu_vocoder_stream_equals_buffered`: chunks of 8 and 4 frames with `GpuVocoderState` → within 1e-4 of the buffered GPU output.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked --features metal -p model --test caramel2_gpu_engine gpu_vocoder`
Expected: compile error.

- [ ] **Step 3: Implement the five vocoder ops** (F32 math; depthwise conv one thread per channel over time; the pointwise convs reuse the `Linear` op with `f0 = 1.0` selecting F32 weights).

- [ ] **Step 4: Run the tests**

Run: `CARAMEL_DIR=models/caramel-2 cargo test --release --locked --features metal -p model --test caramel2_gpu_engine -- --ignored gpu_vocoder`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/caramel.metal crates/model/src/caramel_gpu.rs crates/model/tests/caramel2_gpu_engine.rs
git commit -m "feat(caramel): Metal streaming conv vocoder"
```

---

### Task 12: `lunatic-tts`, CLI, HTTP, catalog and probe

**Files:**
- Modify: `crates/lunatic-tts/src/lib.rs`, `crates/cli/src/tts_http.rs`, `crates/cli/src/main.rs` (`speak`, `serve` TTS dispatch), `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/proxy/tests.rs`
- Test: `crates/lunatic-tts/tests/caramel2.rs`, `crates/cli/src/tts_http.rs` tests, `crates/cli/src/catalog.rs` and `probe.rs` tests

**Interfaces:**
- Produces: `ModelFamily::Caramel2` (`as_str` → `"caramel2"`), `TtsModelType::Caramel2`, `ModelInfo` per spec §API; `SynthesizeOptions` gains `tone: Option<&'a str>, steps: Option<usize>, best_of: Option<usize>, schedule: Option<&'a str>`; `inspect_model` recognises `"model": "caramel-2"`; `TtsEngine::synthesize_stream` branches on `info.family` into `caramel_synthesize_stream(text, opts, on_chunk) -> Result<TtsTiming>`; `BackendEngine::CaramelCpu(Box<CaramelCpu>)`, `CaramelMetal(Box<CaramelGpu>)`; `TtsEngine::load_cpu`/`load` accept Caramel directories (`load` refuses `quant` other than `bf16`/`f16`/None). `SpeechRequest` gains `tone, steps, best_of, schedule: Option<...>` parsed from JSON, multipart and query; `encode_wav_pcm16_24k` call sites use `encode_wav_pcm16(&pcm, info.sample_rate)`.
- CLI: `speak` flags `--tone`, `--steps`, `--best-of`, `--schedule`; `--lang`/`--temp`/`--top-k`/`--top-p`/`--rep-penalty`/`--ref-audio` non-default on Caramel → exit 2 with a message.

- [ ] **Step 1: Write the failing tests**

`crates/lunatic-tts/tests/caramel2.rs` (`#[ignore]`, `CARAMEL_DIR`, `--features metal`): `inspect_detects_caramel2` (pure: temp dir with `"model": "caramel-2"` config → family `Caramel2`, `sample_rate 48000`, two speakers), `load_refuses_quant_for_caramel` (pure), `caramel_generate_and_stream` (real): WAV length and streamed PCM per Task 8's checks. `tts_http.rs`: `unknown_tone_voice_schedule_are_rejected` (pure validation: 400 messages list valid names), `caramel_fields_on_qwen_model_are_rejected`, `stream_forces_best_of_one_and_steps_seven` (defaulting logic unit-tested through the request parser), `wav_header_uses_model_sample_rate` (48 kHz header bytes for a Caramel `ModelInfo`). `catalog.rs`: `caramel2_row_lists_apple_silicon_only`; `probe.rs`: `probe_lists_caramel2_on_apple_silicon`. `proxy/tests.rs`: `proxy_accepts_caramel2_as_tts_and_rejects_ctx`.

- [ ] **Step 2: Run to see them fail**

Run: `cargo test --locked --features metal -p lunatic-tts --test caramel2; cargo test --locked --features metal -p cli --lib tts_http caramel`
Expected: compile errors.

- [ ] **Step 3: Implement** the integration. Keep Qwen3-TTS behaviour byte-identical when no Caramel field is present.

- [ ] **Step 4: Run the tests and the whole TTS surface**

Run: `cargo test --locked --features metal -p lunatic-tts --test caramel2 && CARAMEL_DIR=models/caramel-2 cargo test --locked --features metal -p lunatic-tts --test caramel2 -- --ignored --nocapture && cargo test --locked --features metal -p cli --lib tts_http catalog probe`
Expected: PASS.

- [ ] **Step 5: Manual end-to-end**

Run: `cargo build --release --locked --features metal --bin lunatic-local && ./target/release/lunatic-local speak models/caramel-2 "Hey, um... I'm Caramel. This is actually my voice." --voice caramel-2-female --out /tmp/caramel.wav --best-of 1`
Expected: prints `Saved /tmp/caramel.wav (Ns audio in Ns)`; `afplay /tmp/caramel.wav` is intelligible speech. Then `serve models/caramel-2 --port 8080` + `curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' -d '{"input":"Streaming test.","voice":"caramel-2-male","response_format":"pcm","stream":true}' --output /tmp/stream.pcm` → `X-Sample-Rate: 48000`, non-empty PCM.

- [ ] **Step 6: Commit**

```bash
git add crates/lunatic-tts crates/cli/src/tts_http.rs crates/cli/src/main.rs crates/cli/src/catalog.rs crates/cli/src/probe.rs crates/cli/src/proxy/tests.rs
git commit -m "feat(caramel): serve Caramel-2 through speak, /v1/audio/speech, catalog and probe"
```

---

### Task 13: ASR round trip, measurements and documentation

**Files:**
- Create: `recipes/caramel-2/caramel-2-apple-silicon.md`
- Modify: `AGENTS.md` (TTS section), `README.md`, `NOTICE`
- Test: `crates/model/tests/caramel2_gpu_engine.rs` (`asr_round_trip_matches_reference_words`, `#[ignore]`, `LUNATIC_TEST_ASR_DIR`)

**Interfaces:**
- Produces: measured numbers for the recipe: `speak` `--best-of 1` and default on the model card's 5-, 14- and 32-word lines, time to first sound when streaming, per-stage `timing` from the JSONL worker; the same lines through `python3 /tmp/caramel/caramel.py` on this M4 for comparison.

- [ ] **Step 1: Write the ASR test**

`asr_round_trip_matches_reference_words`: generate the fixture sentence with the injected noise on the GPU, decode, write both ours and `voc_full`-derived audio as 48 kHz WAV in a temp dir, transcribe both with `lunatic_asr` (`models/whisper-large-v3-turbo` from `LUNATIC_TEST_ASR_DIR`, resampled to 16 kHz via `lunatic_tts::resample_poly_f32`), normalise case/punctuation, assert equal word sequences. Skip when the env var is absent.

- [ ] **Step 2: Run it**

Run: `CARAMEL_DIR=models/caramel-2 LUNATIC_TEST_ASR_DIR=models/whisper-large-v3-turbo cargo test --release --locked --features metal -p model --test caramel2_gpu_engine -- --ignored --nocapture asr_round_trip`
Expected: PASS (print both transcripts).

- [ ] **Step 3: Measure**

Run the recipe's commands for the three lines with `--best-of 1` and default (4 takes), streaming TTFA, and `python3 /tmp/caramel/caramel.py` equivalents; write the table into the recipe and `AGENTS.md` (Caramel-2 subsection: commands, fields, env vars `LUNATIC_ENABLE_NAX`, `LUNATIC_CARAMEL_NO_FFMPEG`, tests, measured M4 numbers, M5 status "compile-verified, unmeasured").

- [ ] **Step 4: Add attribution**

`NOTICE`: "Caramel-2 — Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), Apache License 2.0; distilled from VoxCPM2 by OpenBMB." `README.md`: add the Caramel-2 row to the package table and the TTS line.

- [ ] **Step 5: Final checks**

Run: `cargo check --workspace --tests --locked --features metal && cargo test --locked --features metal -p model --lib caramel && cargo test --locked --features metal -p lunatic-tts --lib && cargo test --locked --features metal -p cli --lib tts_http catalog probe`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add recipes/caramel-2 AGENTS.md README.md NOTICE crates/model/tests/caramel2_gpu_engine.rs
git commit -m "docs(caramel): recipe, M4 measurements, attribution and ASR round-trip test"
```

---

## Self-review notes

Spec coverage: weights/config (T2), tokenization (T2), schedules/tables (T3), prefill/flow/AR (T4–5), takes and stop rules (T5), vocoder (T6, T11), scoring/mastering (T7), CPU engine + `--cpu` (T8), Metal kernels + NAX (T9–10), engine (T10), API/CLI/HTTP/catalog/probe/proxy (T12), ASR + docs + NOTICE (T13), fixtures (T1). Streaming defaults (7 steps, one take, unmastered) are in T8/T12 interfaces; `LUNATIC_ENABLE_NAX` gating in T10 Step 4b. Types used across tasks (`CaramelRequest`, `Take`, `CaramelResult`, `CaramelTiming`, `CaramelStop`, `Plan`, `FlowSchedule`, `CaramelWeights`) are defined in the task that first produces them and named identically later.
