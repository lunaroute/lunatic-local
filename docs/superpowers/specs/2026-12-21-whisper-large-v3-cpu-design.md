# Whisper Large v3 / Large v3 Turbo on x86_64 CPU

## Intent and why

Run OpenAI Whisper (`openai/whisper-large-v3`, `openai/whisper-large-v3-turbo`, and other Hugging
Face `whisper` checkpoints) on CPUs with no usable GPU — in particular AMD Strix Point
(Ryzen AI 300, Zen 5 with AVX-512 + AVX-512 VNNI/VNNI-INT8), where the existing Vulkan ASR path
is slower than the CPU cores for this model and unavailable on GPU-less hosts. `lunatic-asr`
already has the Whisper config, exact log-mel frontend, GPT-2 BPE tokenizer, packed GGML weight
formats, `.asrc` cache and AVX-512 / AVX2 / scalar CPU kernels (from the Cohere CPU engine);
the missing piece is the encoder/decoder forward pass and backend/CLI/probe/catalog wiring.

## Goals

- `lunatic-local transcribe <whisper-dir> audio.wav --device cpu` and `--task translate` work
  with no GPU; `serve <whisper-dir> --device cpu` (HTTP + `--stdin-jsonl`) and `perf_whisper
  --device cpu` work too.
- `AsrEngine::load_cpu(dir, quant)` accepts `whisper` checkpoints (alongside `cohere_asr_v2`);
  `AsrEngine::load(dir, quant, None)` auto-falls back to CPU for standard Whisper geometries
  when no ASR-capable GPU exists (`head_dim=64`, vocab 51865/51866, 1500 source positions).
- All existing presets (`q4_1` default, `hybrid`, `q8_0`, `f16`, `q4_0`, `q5_0`, `bf16`,
  `<enc>:<dec>`) load and run on CPU; greedy decode, >30 s chunking, `AsrStream` streaming and
  `WHISPER_DYNAMIC=1` match the GPU engines.
- Transcript parity with the Vulkan GPU engine on the same host (`q4_1`/`q8_0`/`f16`/`hybrid`,
  default and `WHISPER_DYNAMIC=1`, 11 s and 44 s chunked audio).
- `probe`/`catalog` advertise `x86-cpu` rows for Whisper Large v3 / Turbo with RAM budgeting.

## Non-goals

- Sampled decoding / beam search / timestamp-token decoding (the GPU engine is greedy-only too).
- Token suppression lists (`begin_suppress_tokens`, `suppress_tokens`), VAD, or noise reduction.
- Nemotron ASR / Transcribe CPU support (still GPU-only).
- Changes to GPU engines, cache variants, quantization presets or the OpenAI HTTP schema.

## Design

- `crates/model/src/whisper_cpu.rs` (`WhisperCpu`, `load(dir, quant)`,
  `transcribe(&mut self, pcm, lang, task, max_tokens) -> (String, CohereTiming)`), compiled
  unconditionally in `model`. Reuses `WhisperConfig`, `WhisperMelFrontend`,
  `WhisperTokenizer`, `Safetensors`, `asr_cache::Cache`, `cohere_asr::{CohereQuant, WeightFmt,
  quantize_q*_rows}` and the CPU kernels (`gemm`, `gemv`, `gemv_act_q8`, `attn_head`,
  `dequant_block_scalar`, `Pool`, `SimdPath`, `Vnni`, `load_packed_mat`) — made `pub(crate)` in
  `cohere_asr_cpu`.
- Weights: encoder/decoder projections packed with the requested `WeightFmt` (QKV concatenated
  in `[q; k; v]` row order, cross K/V fixed F16, token embedding fixed F16, LM head tied to the
  embedding table re-packed at `dec` quant unless F16); conv1/conv2 reordered to
  `[c_out, 3 * c_in]` and zero-padded to a multiple of 32 for the packed GEMM kernels.
  Cache variant `whisper-cpu-<enc>-<dec>` (separate file from the GPU `whisper-*` cache).
- Encoder: conv1 (k=3 s=1 p=1) + bias + gelu (tanh approximation, matching the GPU shader),
  conv2 (k=3 s=2 p=1) + bias + gelu + positional embedding, pre-norm MHA (q bias, no k bias,
  v bias, out bias; scale `1/sqrt(head_dim)` over all frames) + MLP (fc1 + gelu + fc2) for
  `enc_layers`, final LayerNorm (eps 1e-5). Activations/accumulators are f32.
- Decoder: token embedding (dequantized per 32-weight block) + position embedding, greedy
  autoregressive decode with per-layer f32 self-attention KV cache (`max_target_positions`) and
  per-layer f32 cross-attention K/V over the encoder output (computed after the encoder, V bias
  added once), tied LM head argmax, EOS stop, `max_tokens` capped by
  `max_target_positions - prompt.len()` (prompt = `<|startoftranscript|>`, `<|lang|>`,
  `<|transcribe|>`/`<|translate|>`, `<|notimestamps|>`).
- Framing: classic 1500-frame (30 s) window by default; `WHISPER_DYNAMIC=1` trims to
  `ceil((samples/160 + 100)/2)` rounded up to 64 frames, same formula as the GPU engine.
  >30 s audio chunks by `WHISPER_CHUNK_SAMPLES` and joins non-empty transcripts with spaces.
- Timing: `CohereTiming` with `mel_ms`, `enc_ms`, `dec_ms`, `total_ms`, `enc_frames`,
  `n_tokens`; `words` stays empty and `timestamps_exact = false` (HTTP layer estimates
  proportional word timestamps from `audio_s`).
- Backend selection: `BackendEngine::WhisperCpu`; `choose_auto_backend` takes a
  `cpu_compatible` flag covering Cohere Nano/Full and Whisper `supports_auto_fallback`
  (`supports_config` + head_dim 64 + vocab 51865/51866 + 1500 source positions + mel ≤ 128).
  `supports_config` accepts any structurally valid Whisper checkpoint for explicit
  `--device cpu` / `load_cpu`.
- VNNI & Strix Point tuning: `LUNATIC_ASR_VNNI=auto` automatically enables the 512-bit AVX-512
  VNNI (or AVX-VNNI) `Q4_1` and `Q8_0` int8 encoder GEMMs for standard Whisper geometries
  (`d_model >= 1024`, validated **28/28** verbatim on `q4_1` and **27/28** on `q8_0` against
  Vulkan across 14 languages; `decoder` preserves f32 encoder GEMMs), plus pre-packed `Q8_0`
  cross-KV projection (`gemm_shared_x`, packing `enc_out` into int8 `Frames512` once with
  precomputed `128 * sum_i xq_i` bias across all 32 decoder layers) and an IEEE FP16 cross-KV
  cache (`vcvtps2ph` at build + `vcvtph2ps` inside `attn_head_f16kv_d64_avx512`, halving per-step
  cross-attention DRAM reads from 492 → 246 MB/tok at `T=1500`). Supporting kernel improvements:
  4-row × 64-frame weight reuse + row-outer tile walk + in-register `4×16` output transpose in
  `gemm_int_avx512` and `gemm_q8_prepacked_avx512`, row-outer `wbuf` cache across `m` blocks in
  `gemm_avx512`, single-pass block-16 AVX-512 online FlashAttention (`dh=64`) in both
  `attention_range_avx512` (4-query) and `attn_head_f16kv_d64_avx512` / `attn_head_avx512`
  (single-query, zero heap allocation), vectorized AVX-512 / AVX2 tanh-GELU and fused
  residual+bias+LayerNorm, batched 4-token decoder prompt prefill (`gemv_batch` + batched
  cross-attention), lock-free pool dispatch (`Pool::run` elides `Mutex` locks when no worker is
  parked), and dynamic work-stealing across all parallel encoder/decoder ops for asymmetric
  Zen 5 + Zen 5c cores.
- Catalog/probe: `asr_cpu_presets` (was `cohere_cpu_presets`) now backs both Cohere and the
  Whisper models (7 presets each on `x86-cpu`); `whisper-large-v3` `fixed_gib` raised to 0.85 to
  cover the 32-layer cross-attention/self-attention caches and encoder scratch. Probe notes now
  name both families.

## Verification

- `cargo test -p model --no-default-features --lib whisper_cpu` (11 tests): config/auto-fallback
  scope, tiny synthetic checkpoint load/transcribe (deterministic, all 7 presets, cache hit,
  dynamic framing, max-token/position caps, >30 s chunking, scalar vs AVX2 transcript parity,
  conv1 im2col parity, gelu/layernorm formulas, missing-weight rejection).
- `cargo test -p lunatic-asr --no-default-features` (6 CPU tests): Cohere + Whisper `load_cpu`
  determinism, Whisper streaming smoke, auto-fallback for standard Whisper geometry vs explicit
  rejection for a non-standard one.
- `cargo test -p lunatic-local --no-default-features --features cpu --lib` and default-features
  `--lib`: catalog and probe CPU row expectations.
- Live ignored: `ASR_MODELS=... ASR_JFK=... cargo test -p lunatic-asr --no-default-features
  --test cpu_live -- --ignored`.
- Real checkpoints (downloaded outside git): `openai/whisper-large-v3` (3.09 GB) and
  `openai/whisper-large-v3-turbo` on JFK 11 s and 44 s chunked audio — exact transcript parity
  with the Vulkan engine across `q4_1`/`q8_0`/`f16`/`hybrid`, default and `WHISPER_DYNAMIC=1`.
  Benchmarks on AMD Ryzen AI 9 HX 370 (Strix Point) are recorded in
  [the Whisper CPU recipe](../../../recipes/whisper-v3/whisper-v3-cpu.md).
