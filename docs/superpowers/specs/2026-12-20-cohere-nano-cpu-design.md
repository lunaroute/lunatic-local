# Cohere Transcribe 2.0 Nano on x86_64 CPU

## Intent and why

Run `CohereLabs/cohere-transcribe-2.0-nano` (`cohere_asr_v2`) on machines with no usable
GPU (servers, laptops, CI), using the SIMD available on AMD Zen and newer Intel CPUs.
Today `lunatic-asr` only has Metal / Vulkan / CUDA engines; the pure-Rust audio, tokenizer,
DTW timestamp, quantization and `.asrc` cache code already exists. The missing piece is the
forward pass and backend/CLI/probe wiring.

This is for CPU-only transcription of Nano. Validation happens locally on an AVX2 Zen 2 host
and afterwards on a few other machines (including AVX-512 hosts) by the user.

## Goals

- `lunatic-local transcribe <cohere-nano-dir> audio.wav --device cpu` works with no GPU.
- `lunatic-local serve <cohere-nano-dir> ... --device cpu` works with no GPU (HTTP ASR
  endpoints and `--stdin-jsonl` worker unchanged).
- `AsrEngine::load(dir, quant, None)` on a build without usable GPU features or on a host
  with no ASR-capable GPU automatically uses the CPU Cohere engine. Add
  `AsrEngine::load_cpu(dir, quant)` for explicit CPU selection.
- `lunatic-asr` builds with `--no-default-features` and still runs Cohere Nano on CPU.
- Runtime CPU dispatch: x86_64 AVX2+FMA+F16C baseline (Zen 1/2/3, Intel Haswell+), AVX-512
  (F/BW/DQ/VL, F16C) when detected (Zen 4/5, Intel Skylake-X / Ice Lake+), and a portable
  scalar fallback. No new dependencies or FFI.
- Support all existing Cohere quant presets (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`,
  `hybrid*`, `<enc>:<dec>`), exact word-timestamp DTW (`timestamps_exact = true`), streaming
  (`AsrStream`), and >30 s chunking unchanged.
- `probe` and `catalog` report CPU ASR support accurately (x86-cpu target; Cohere Nano only).
- Local acceptance: exact note-for-note transcript parity with the existing GPU engine on the
  official Nano sample clips where the GPU engine matches, sane word timestamps, and warm
  Q4_1 RTFx >= 10x on the 12-core Zen 2 host (stretch 20x+).

## Non-goals

- CPU support for Whisper, Nemotron ASR or Nemotron Transcribe (Cohere-only CPU engine;
  other families still require a supported GPU).
- Cohere Full (2.15B) CPU support as a tested, benchmarked or advertised target: the CPU
  loader is dimension-driven and accepts any structurally valid Cohere checkpoint
  (including Full), but Full runtime CPU support is unvalidated and it is not listed for
  `x86-cpu` in catalog/probe. Only Nano is tested, benchmarked and advertised.
- CPU LLM inference, aarch64 NEON/SVE kernels (portable scalar fallback only), int8 activation
  quantization / VNNI / AMX / AVX512-BF16 paths, alignment head / CTC timestamps.
- New crates or dependencies (no llama.cpp/ggml, no rayon/crossbeam).
- Changes to GPU engines, GPU defaults, HTTP schemas, quantization presets, or the shared
  GPU/cache layout.

## Anti-goals

- Do not make GPU results depend on CPU code or change existing GPU cache variants.
- Do not silently fall back to CPU when a capable GPU fails on a real model/weight error;
  fallback happens only when no usable ASR device exists.
- Do not leave model checkpoints, audio samples, benchmark logs or built `.asrc` caches in git.

## Constraints

- Reference semantics: `crates/model/src/cohere_asr_gpu.rs` and
  `crates/cuda/src/cohere_asr.rs` implement the same model; the CPU engine must reproduce
  their tensor math, prompt/decoder semantics and word-timestamp extraction.
- Existing pure-Rust pieces to reuse directly: `cohere_asr::{CohereAsrConfig,
  CohereAsrTokenizer, CohereQuant, WeightFmt, quantize_q*_rows, align_word_timestamps_dtw,
  estimate_word_timestamps, CohereTiming}`, `cohere_audio::{MelFrontend, split_audio_chunks,
  SAMPLE_RATE}`, `Safetensors`, `asr_cache::Cache`.
- The official checkpoint is BF16 (`model.safetensors` 912 MB for Nano); `Safetensors`
  converts to f32 on load. Downloads for validation go outside git (e.g. `/tmp` or cache).
- `model` and `lunatic-asr` must compile without `vk`/`kernels` (the CPU code may only use
  base `model` dependencies and `std::arch`). Rust 1.97 has stable AVX-512 intrinsics.
- This dev host is Zen 2 (AVX2/FMA/F16C, no AVX-512), 12 physical cores / 24 threads, 31 GB
  RAM; AVX-512 kernels can be compile- and dispatch-tested here but must be validated on
  other AVX-512 hosts by the user.

## Approaches

1. **Pure-Rust CPU engine in `model` with runtime-dispatched SIMD (chosen).** A new
   `cohere_asr_cpu` module reuses config, tokenizer, mel frontend, quantizers and the `.asrc`
   cache; weights stay packed in the existing GGML block layouts and are dequantized per tile
   in blocked GEMM/GEMV kernels; a scoped std-only worker pool parallelizes across cores.
   Fits the repo's zero-external-runtime convention, shares math with the GPU engines, and
   works with `--no-default-features`.
2. **Delegate to llama.cpp/ggml or another CPU inference library.** Would require a new
   dependency/FFI and model conversion, cannot directly reuse the Cohere audio/tokenizer/cache
   pipeline, and adds a second set of numerics. Rejected.
3. **Dequantize every weight matrix to f32 at load and use plain GEMM.** Simplest kernels,
   but ~4x memory (~1.2 GB for Nano Q4_1, ~7.5 GB for Full), slow startup on every load, and
   poor cache behavior for decoder GEMV. Rejected; dequantize only L1-sized tiles on the fly.

## Design

### 1. Module layout and backend selection

- `crates/model/src/cohere_asr_cpu.rs` (plus submodules as needed under
  `crates/model/src/cohere_asr_cpu/`), compiled unconditionally in `model` (no `vulkan`
  feature gate). Public type `CohereAsrCpu` with `load(dir, quant) -> Result<Self>` and
  `transcribe(&mut self, pcm, lang, mode, pnc, max_tokens) -> Result<(String, CohereTiming)>`.
- `crates/lunatic-asr/src/lib.rs`:
  - `BackendEngine::CohereCpu(CohereAsrCpu)` always compiled.
  - New `AsrEngine::load_cpu(dir, quant)`: validates the checkpoint is Cohere (`error` for
    Whisper/Nemotron: "CPU backend supports Cohere Transcribe 2.0 only").
  - `AsrEngine::load(dir, quant, device: Option<usize>)`:
    - **Explicit device (`device = Some(n)` / `--device N`) never falls back to CPU**; it
      attempts the existing GPU path and propagates its error.
    - **Auto (`device = None`) preflights** enabled GPU backends for an ASR-capable device
      (CUDA device with supported compute capability + context/kernel initialization;
      Metal/Vulkan `Gpu::new()` + `supports_asr()` check). The first capable backend is
      used; once preflight succeeds, model/weight/OOM errors are fatal (no silent CPU
      fallback). If no GPU backend passes preflight, **auto fallback to the CPU engine only
      happens for the validated Nano configuration** (checked from `CohereAsrConfig`, e.g.
      `CohereAsrCpu::supports_auto_fallback(cfg)` requiring enc 768/24L/8H/96, dec
      1024/4L/8Q/4KV/128, vocab 16384). A structurally valid non-Nano Cohere checkpoint
      (e.g. Full) with no usable GPU and `device = None` returns an error telling the
      caller to pass `--device cpu` / `load_cpu` explicitly; explicit `load_cpu` still
      accepts structurally valid Cohere checkpoints unvalidated.
    - Non-Cohere families keep the current GPU-only errors.
  - The CPU engine is used for fallback whenever preflight fails, including hosts where
    only the scalar fallback is available (correctness over speed; load logs the chosen
    path). Explicit `load_cpu` / `--device cpu` works on any architecture.
  - Keep `devices()` semantics (GPU enumeration). Update crate docs/feature description to
    say CPU Cohere is always available.
- `AsrStream` and `asr_http` need no changes (they call `transcribe`).

### 2. Model math and weight loading (CPU engine)

Keep all activations and accumulators in f32 (GPU stores several intermediates in f16; CPU
f32 is closer to PyTorch FP32 and still matches transcripts). Structurally validate config (Cohere `cohere_asr_v2`; don't hardcode only 768/96/8Q). Derive
all shapes from `enc_dim`, `enc_heads`, `enc_head_dim`, `enc_inter`, `enc_layers`, `enc_sub_factor`,
`enc_sub_channels`, `num_mel_bins`, `dec_dim`, `dec_heads`, `dec_kv_heads`, `dec_head_dim`,
`dec_inter`, `dec_layers`, `vocab_size`, and check structural invariants (`enc_dim % enc_heads ==
0`, `enc_heads * enc_head_dim == enc_dim`, `enc_head_dim % 2 == 0`, `dec_heads % dec_kv_heads == 0`,
`dec_head_dim % 2 == 0`,
`enc_conv_kernel == 9`, subsampler 3× stride-2 with `enc_sub_factor == 8`,
`num_mel_bins == 128`, `enc_sub_channels == 256`). No hardcoded 8Q/4KV/128 or group-of-2
anywhere in the attention/KV code; a synthetic test uses a different valid head count/head_dim
to verify dimension-driven behavior.
`MAX_MEL_FRAMES = 3600`, `MAX_ENC_FRAMES = 512`, `MAX_DEC_TOKENS = 512`,
`PROMPT_LEN_FIXED = 6`, `eos_token_id` from config.

- **Cache and matrices.** Open `Cache::open(dir, &st, &format!("cohere-cpu-{enc:?}-{dec:?}"))`
  with keys including tensor name(s), rows, k and format. Matrix records store the exact
  GGML per-format bytes produced by existing quantizers (no GPU Q4_1 tiling):
  Q4_0 `(codes rows*K/2, params rows*(K/32)*2B)`, Q4_1 `(rows*K/2, rows*(K/32)*4B)`,
  Q5_0 `(rows*K/2, rows*(K/32)*6B)`, Q8_0 `(rows*K, rows*(K/32)*2B)`, F16/BF16
  `(rows*K*2B, none)`. Copy cache bytes into `Vec<u8>` and drop the mmap; retain matrices in
  a `PackedMat { codes, params, rows, k, fmt }`.
- **Fixed F16 pieces (mirror GPU engine):** subsampler pointwise `conv.3`/`conv.6` and
  `pre_encode.out`; `encoder_bridge`; decoder `cross_kv`; embedding lookup table. `lm_head`
  uses `dec_mode` over the same embedding source tensor unless `dec_mode == F16`.
- **Subsampler.**
  1. Conv2d input mel `[T0,128]` → `conv.0.weight` `[256,1,3,3]` + bias, stride 2 pad 1,
     SiLU, output `[256, T1, F1=64]` (`T1=(T0+1)/2`).
  2. Depthwise Conv2d `conv.2` (`[256,9]` + bias, 3×3 pad 1 stride 2) on `[C,T1,F1]` →
     pixel-major `[T2*F2,256]`; pointwise `conv.3` `[256,256]` → bias + SiLU + transpose to
     `[256,T2,F2]`.
  3. Same depthwise `conv.5` → `[T3*F3,256]`; pointwise `conv.6` `[256,256]` → bias + SiLU +
     flatten `[T3, 256*F3]` with frame-major then channel-major then frequency index
     (`t*(256*F)` + `c*F` + `f`); linear `pre_encode.out` `[enc_dim,4096]` → + bias,
     F32 output `[T_enc, enc_dim]` (`T_enc = subsampled_len(mel_frames)`).
- **Encoder block (24 layers Nano / 48 Full).** Pre-norm Macaron Conformer:
  - FF1: RMSNorm(`norm_feed_forward1`, eps) → concat `[gate_proj, up_proj]` `[2I,D]` →
    `silu(g + bg) * (u + bu)` → `down_proj` `[D,I]` → `h += cfg.enc_ff_scale * (out + b_dn)`
    (`enc_ff_scale` is 0.5 in official Nano; use the configured value).
  - Self-attn: RMSNorm(`norm_self_att`) → concat `[linear_q, linear_k, linear_v]` `[3D,D]`
    → per-head QK RMSNorm over `dh=D/H` (`q_norm`, `k_norm`) → split-half RoPE at position
    `t` (inv_freq `theta^(-2i/dh)`, `i<dh/2`) → full bidirectional attention scaled
    `1/sqrt(dh)` → concat heads → `linear_out` `[D,D]` → `h += out + o_bias`.
  - Conv module: RMSNorm(`norm_conv`) → `pw1` `[2D,D]` + bias → GLU
    `a * sigmoid(b)` (first/second halves) → depthwise Conv1d k=9 pad=4 with BatchNorm1d
    folded at load (`s = bn_w / sqrt(bn_var+1e-5)`, `w'=w*s`,
    `b'=(dw_b-bn_mean)*s+bn_b`) → SiLU → `pw2` `[D,D]` + bias → `h += out`.
  - FF2: same as FF1 with `feed_forward2` weights,
    `h += cfg.enc_ff_scale * (out + b_dn)`.
  - After last layer: RMSNorm(`encoder.final_norm`) (fuses last FF2 residual with
    `cfg.enc_ff_scale` as above).
  - `encoder_bridge` `[dec_dim,D]` → `[T_enc, dec_dim]`.
- **Cross-attention KV prep:** per decoder layer,
  `cross_attention.k_proj`+`v_proj` concat `[2*q_dim, dec_dim]` (where
  `q_dim = dec_heads * dec_head_dim`) → split into `dec_heads` heads of `dec_head_dim`;
  apply `cross_attention.k_norm` RMSNorm per head to K, keep V raw; store
  `[dec_heads, T_enc, dec_head_dim]` f32 for the clip.
- **Decoder (4 layers Nano / 8 Full).** Prompt = `tokenizer.build_prompt(lang, mode, pnc)`
  (6 tokens: `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, pnc, mode, lang). Position
  mapping (matches the GPU/CUDA engines):
  - Prefill prompt positions 0..=4 (tokens `prompt[0..5]`) with full decoder steps, writing
    self-attention KV slots 0..=4.
  - The position-5 step consumes `prompt[5]` and predicts the first output token by argmax;
    this is the first generation step. Its cross-attention softmax row is row 5 (stored as
    output-row 0).
  - If that token is not EOS, append it to `out_ids`; the next step at position 6 consumes
    it and predicts token 1, and so on. Output token `i` is predicted at decoder position
    `5 + i` (self-attn KV written at that position, cross-attn row `5 + i`), stopping before
    an EOS token is appended.
  Self-attn RoPE uses the current position with the precomputed cos/sin table (theta 10000,
  split-half). Greedy generation then uses:
  - Per layer: `self_norm` RMSNorm → `self_qkv` `[q_dim + 2*kv_dim, dec_dim]` (concat
    q,k,v where `kv_dim = dec_kv_heads * dec_head_dim`) → per-head QK RMSNorm
    (`self_q_norm`, `self_k_norm`) + RoPE → GQA causal attention (`dec_heads` Q /
    `dec_kv_heads` KV, group = `dec_heads / dec_kv_heads`, head_dim from config) over KV
    cache positions 0..=pos → `self_o` → residual.
  - `cross_norm` RMSNorm → `cross_q` `[q_dim, dec_dim]` → per-head Q RMSNorm
    (`cross_q_norm`) → attention over cached cross K/V, scale `1/sqrt(dec_head_dim)` →
    `cross_o` → residual. For each generation step (positions >= 5), accumulate per-head
    softmax weights over `t_enc` across decoder layers (sum) into a row
    `[dec_heads, t_enc]`; prompt-prefill rows 0..=4 are not stored.
  - `ffn_norm` RMSNorm → `[gate, up]` `[2I,dec_dim]` → SwiGLU → `down_proj` → residual.
    No biases anywhere in the decoder.
  - After last layer: `final_norm` → `lm_head` `[vocab,dec_dim]` → fp32 argmax (tie: lowest
    id). Embedding lookup uses the tied F16 embedding table.
  - EOS handling: stop when argmax == `eos_token_id`, without appending it. Max generated
    tokens `min(max_tokens, MAX_DEC_TOKENS.saturating_sub(prompt.len()))` (=506 for the
    6-token prompt), matching the CUDA engine's output cap; the Metal engine's 504 is a
    batch-4 scheduling artifact that CPU does not need. With this cap the highest decoder
    position used is 510 (<= 511). Cover `max_tokens > 506` with a boundary test (no
    out-of-bounds cache access, at most 506 tokens).
  - Word timestamps: accepted-token rows in order in `attn_w`; row `i` is the cross-attention
    row from decoder position `5 + i` that predicted `out_ids[i]`. Call
    `align_word_timestamps_dtw(&tok, &out_ids, &attn_w, dec_heads, t_enc, t_enc, 0.0,
    audio_s)`. If empty, `timestamps_exact=false` as today.
- **Chunking and timing.** Mirror `CohereAsrGpu::transcribe`: `split_audio_chunks` (>30 s),
  per-chunk timing accumulation, merged word timestamps with offsets, text joined by spaces,
  same empty-mel early return and `MAX_*` errors. Fill `CohereTiming` fields exactly
  (`mel_ms`, `enc_ms`, `dec_ms`, `total_ms`, `enc_frames`, `n_tokens`, `words`,
  `timestamps_exact`).

### 3. CPU kernels and threading

- **ISA detection and override.** At load, choose kernel path:
  - `Avx512` if `avx512f && avx512bw && avx512dq && avx512vl && f16c`;
  - `Avx2` if `avx2 && fma && f16c`;
  - `Scalar` otherwise.
  - Optional env `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` forces a path; requesting an
    unavailable path errors at load (so other machines can A/B test). Log the chosen path,
    thread count, layers/dims, quant and weight bytes at load.
- **Kernels.** Hand-written target-feature intrinsics for hot matmul/dequant paths; plain
  loops for small ops (norms, SiLU/GLU, conv) compiled under the chosen target feature.
  - Format primitives over 32-weight GGML blocks: unpack Q4_0/Q4_1/Q5_0 nibbles+high bits,
    Q8_0 int8, F16 via F16C (`vcvtph2ps`), BF16 via shift-left-16; produce f32 values or
    dot against f32 activations. Value formulas: Q4_0 `(q-8)d`; Q4_1 `q*d+m`; Q5_0
    `(q_low + 16*q_high - 16)d`; Q8_0 `q*d`; F16/BF16 exact.
  - Encoder GEMM (`M` tokens > 1): blocked f32 GEMM over dequantized weight tiles; tile so
    weights are unpacked once per tile and reused across token rows; AVX2 8-lane / AVX-512
    16-lane FMA microkernel, K-blocks aligned to 32. No full-matrix f32 copies.
  - Decoder GEMV (`M=1`): fused per-row dequant+dot over packed blocks, parallel over rows;
    x stays f32.
  - Attention: per-head vectorized QK dot (bidirectional encoder; causal/GQA self-attn;
    cross-attn over `t_enc`), f32 online softmax; cross-attn also emits the per-head softmax
    weight row for DTW (layer 0 initializes, later layers add). Parallelize over
    heads/queries where worthwhile.
  - Scalar path uses the same formulas and must agree with SIMD paths within tolerance.
- **Threads.** A small std-only scoped worker pool reused across all ops within a
  `transcribe_chunk` call (no new dependency, no per-op thread creation); default threads =
  `std::thread::available_parallelism()`, override `LUNATIC_ASR_THREADS`. `CohereAsrCpu`
  holds no live threads between calls (`Send` for the HTTP server's `Mutex<AsrEngine>`).
- **Memory.** Weights stay packed in RAM (Nano Q4_1 ~250 MB; F16 ~950 MB); scratch buffers
  reused per engine, sized for `MAX_ENC_FRAMES`/`MAX_DEC_TOKENS` (mel, encoder buffers,
  cross/self KV caches, attention-weight rows). No encoder graph caching needed.

### 4. CLI, probe, catalog, docs

- `crates/cli`: add a `cpu` feature (enables `lunatic-asr`; default features unchanged), gate
  `asr`/`asr_http` and ASR command branches on `any(feature = "cuda", feature = "vulkan",
  feature = "cpu")`. Update `crates/cli/src/bin/perf_cohere_asr.rs` to use the same feature
  condition (so the CPU-only build exposes the benchmark); `perf_whisper` /
  `perf_nemotron_asr` stay GPU-only. Parse `--device cpu` (case-insensitive) in `transcribe`,
  `serve` (ASR path) and `perf_cohere_asr` (`asr.rs` benchmark) to call
  `AsrEngine::load_cpu`; numeric values keep existing behavior. Update usage/help strings to
  `--device <N|cpu>` and mention CPU ASR. `cargo build --release --no-default-features
  --features cpu --bin lunatic-local --bin perf_cohere_asr` must work on a non-Vulkan host.
- `catalog.rs`: add `BackendKind::Cpu`, `MemoryModel::SystemRam` (label "System RAM") and
  an `x86-cpu` hardware target (x86_64 CPU, AVX2/FMA baseline + AVX-512 dispatch, Cohere
  Nano only). Add `x86-cpu` to Cohere Nano's catalog entries for all six runtime formats:
  the shared q4_1 / hybrid / q8_0 / f16 presets plus x86-cpu-only q4_0, q5_0 and bf16
  entries (so GPU-host catalog rows stay 4 per model); explicit `<enc>:<dec>` pairs remain
  runtime-only as today. Full/Whisper/Nemotron stay GPU-only in catalog/probe (the CPU
  loader still accepts structurally valid Full checkpoints, unvalidated and unadvertised).
  Catalog tests cover
  `--hardware x86-cpu --type asr` (7 Cohere Nano rows, no other families) and
  `memory_model` serialization.
- `probe.rs`: detect CPU ASR support (x86_64 with AVX2+FMA+F16C; report AVX-512 when
  present) into new `HostInfo` fields (e.g. `cpu_asr: bool`, `cpu_simd: Option<String>`,
  `cpu_threads: usize`), exposed in JSON as `host.cpu_asr = {supported, simd, threads,
  target_id: "x86-cpu", budget_gib}`. Do not route CPU through the GPU-only
  `primary_gpus()`/`supported_tp_degrees()`/`budget_per_gpu_gib()` helpers and do not let
  `evaluate_fit()` return early when there is no GPU target or no TP degrees.
  - Keep existing GPU `evaluate_fit` rows for LLM/GPU-ASR cases unchanged (preserve existing
    probe tests and `matched_target` semantics).
  - Add a separate ASR CPU evaluation pass whenever the host has `cpu_asr` and the primary
    GPU does not support ASR (no GPU, or `supports_asr=false`): evaluate ASR models/quants
    whose `hardware_ids` contain `x86-cpu` with `tp = 1` and a system-RAM budget
    `ram_available_gib.unwrap_or(ram_total_gib)` using the same `estimate_mem_gib` and
    `FitStatus` thresholds. Fit entries serialize both the existing GPU fields
    (`est_mem_per_gpu_gib`/`budget_per_gpu_gib`, kept populated for compatibility) and
    generic `est_mem_gib`/`budget_gib`, `memory_model` (`"system_ram"`/`"unified"`/
    `"discrete"`) and `target_id` (`"x86-cpu"` etc.), so RAM estimates are not labeled as
    GPU memory; text rendering labels CPU rows `Est RAM` / `RAM budget` and keeps existing
    GPU labels for GPU rows.
  - `render_probe`: on a CPU-only host (`matched_target_id == None`, `cpu_asr == true`) do
    not return early before ASR; print the host/CPU note and the ASR table with CPU rows.
    On a GPU host whose GPU lacks `supports_asr`, keep showing LLM rows and show the CPU
    ASR rows instead of the current hard "ASR unavailable" continuation. On GPU-ASR hosts
    keep existing GPU ASR rows and add a note that `--device cpu` is also available.
  - Non-x86/older hosts without the AVX2 baseline are not listed as runnable in `probe`
    (scalar fallback remains reachable via `--device cpu` and is noted as slow).
  - Add probe unit tests for: CPU-only host (Nano rows runnable + RAM budget + JSON
    `host.cpu_asr`), GPU host with `supports_asr=false` (LLM rows preserved, CPU ASR rows
    shown), and GPU-ASR host (existing rows/fields unchanged).
- Docs: update `AGENTS.md` (ASR section: CPU mode, `--device cpu`, quant/threads/env, probe),
  `README.md` (ASR support line), `crates/lunatic-asr` docs, `recipes/asr-arc-b390.md`
  ("no CPU fallback" sentence), and add a short
  `recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md` with build/run commands,
  local Zen 2 benchmark numbers, and validation instructions for other machines.

### 5. Verification and acceptance

- Unit tests in `model` (`cohere_asr_cpu`): per-format scalar-vs-SIMD logits/tolerance
  parity for GEMM and GEMV (all 6 formats, small/odd M, K multiple of 32); dispatch override
  behavior; folded-BN/subsampler/attention reference checks against simple scalar formulas.
- End-to-end tiny synthetic checkpoint test (test-generated safetensors + tokenizer, small
  dims/layers/vocab, temp dir; no GPU feature needed): load, transcribe, cache rebuild/hit,
  DTW/timing fields, streaming, configured `enc_ff_scale != 0.5`, max_tokens cap boundary,
  and explicit/auto selection rules (non-Nano config does not auto-fallback, explicit
  `load_cpu` accepts it). Run the scalar end-to-end load/cache/transcribe test across all
  six formats (q4_0, q4_1, q5_0, q8_0, f16, bf16) so every advertised CPU format is exercised
  through model loading/caching/transcription, not only kernel tests. Scalar-vs-AVX2 logit/
  transcript parity is gated in stage 4 after the SIMD kernels exist.
- `cargo test -p model`, `cargo test -p lunatic-asr --no-default-features`,
  `cargo test -p lunatic-local --no-default-features --features cpu` (and default vulkan
  build checks); existing GPU probe/catalog/unit tests still pass.
- Real-model validation (artifacts outside git): download
  `CohereLabs/cohere-transcribe-2.0-nano` and its `tests/samples.json` + `tests/audio/*.wav`;
  run q4_1, hybrid, q8_0, f16 via CLI/HTTP/JSONL, compare transcripts to the official sample
  reference and to the recorded GPU reference (`verify_cohere_v2_nano.json`), check
  `timestamps_exact`, monotonic word bounds, `--mode clean` and multiple languages, and JFK
  streaming; smoke one clip each for q4_0, q5_0 and bf16 to confirm real-checkpoint
  load/cache/transcription for those formats.
- Benchmark on this Zen 2 host: warm medians and enc/dec split for 10 s and ~25 s clips
  (q4_1/hybrid/q8_0), load time and RSS; record in the CPU recipe. Acceptance: Q4_1 warm
  RTFx >= 10x (stretch 20x+), no memory blowup (Nano Q4_1 RSS well under 1 GB).
- Other-machine validation (user): on AVX-512 hosts run `LUNATIC_ASR_SIMD=avx2` and
  `LUNATIC_ASR_SIMD=avx512` plus auto, compare transcripts and RTFx; `LUNATIC_ASR_SIMD=scalar`
  for correctness check. Document exact commands and what to report back.

## Calls settled during the builder check

- Explicit `--device N` never falls back; auto only falls back when no ASR-capable GPU passes
  preflight. Failures after a capable GPU is selected stay fatal.
- Auto fallback may use the scalar path on non-AVX2/non-x86 hosts; it logs the path. `probe`
  only advertises the `x86-cpu` target on x86_64 with AVX2+FMA+F16C.
- On a GPU host without `supports_asr`, `probe` keeps the GPU as `matched_target` and
  adds CPU ASR rows from the `x86-cpu` target with a RAM budget via a separate ASR pass (not
  the GPU TP helpers); CPU-only hosts render the ASR table instead of early-returning.

## Implementation stages and gates

1. **Loader, cache and scalar format kernels.** Matrix loader and CPU-specific `.asrc` cache,
   scalar dequant/GEMM/GEMV primitives with per-format parity tests, config validation.
   Gate: unit tests pass and cache rebuild/hit works.
2. **Subsampler and Conformer encoder.** Subsampler, encoder blocks, final norm,
   encoder bridge and cross-KV preparation with scalar reference checks.
   Gate: encoder/subsampler numerical tests pass on a synthetic checkpoint.
3. **Decoder, timestamps and end-to-end synthetic model.** Prompt/greedy decoder with KV
   caches, cross-attention DTW weights, chunking/timing/streaming; tiny synthetic checkpoint
   end-to-end (including configured `enc_ff_scale != 0.5` and a non-8Q/4KV head layout), then
   a real Nano smoke transcription. Gate: end-to-end tests pass (including max_tokens cap
   boundary); real Nano q4_1 and hybrid transcribe.
4. **SIMD and threading.** AVX2+FMA+F16C and AVX-512 kernels with scalar-parity tests, scoped
   thread pool, `LUNATIC_ASR_SIMD`/`LUNATIC_ASR_THREADS`, benchmark/tune to meet the RTFx
   target. Gate: kernel parity tests and end-to-end scalar-vs-SIMD logit/transcript parity
   pass; Zen 2 benchmark meets acceptance.
5. **Library/backend selection.** `AsrEngine::load_cpu`, auto-fallback preflight logic,
   Nano-only auto-fallback rule, CPU backend wiring into `BackendEngine`. Gate: library tests
   for selection/fallback (including non-Nano auto refusal and explicit `load_cpu` acceptance)
   and `--no-default-features` build pass.
6. **CLI feature and device flag.** `cpu` feature, ASR module cfg, `--device cpu` parsing in
   transcribe/serve/benchmark. Gate: CPU-only CLI build (`lunatic-local` and
   `perf_cohere_asr`), CLI/HTTP/JSONL smoke tests and `perf_cohere_asr --device cpu` smoke.
7. **Catalog and probe integration.** `x86-cpu` target/entries, `MemoryModel::SystemRam`,
   CPU probe path/RAM budget and JSON/text rendering (kept together for parity). Gate:
   catalog/probe tests pass and existing GPU-feature build checks pass.
8. **Real-model validation and recipe.** Full official sample set (languages/modes/quant
   formats/timestamps), JFK streaming, benchmarks recorded, validation instructions for
   AVX-512 machines. Gate: parity/acceptance checks above and docs updated.

## What's left to the builder

- Kernel blocking factors, exact microkernel layout, and thread-pool mechanics (must meet
  the acceptance RTFx / no-per-op-spawn rules).
- Whether any non-GEMM op needs SIMD/parallel treatment after profiling; keep the format
  formulas and tensor semantics above exact.
- Test fixture generator shape details and probe/catalog field naming, as long as the CLI /
  JSON behavior above is met.
- If local benchmarks fall short of the target, profile and optimize the hot kernels
  (weight-tile reuse, FMA microkernel width, thread scheduling) before adding any new
  feature (e.g. int8 activations/VNNI would be a follow-up, not part of this change).
