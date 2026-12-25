# AMD Strix Nemotron 3.5 Transcribe implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run NVIDIA Nemotron 3.5 Transcribe 30B-A4B on AMD RDNA 3/3.5 (Radeon 890M / Strix Halo) Vulkan with the official `Encoder-F16` + `IQ4_NL` GGUF pair, and make it fast enough for interactive single-request and long-form transcription.

**Architecture:** Add a Vulkan PEE encoder (Wave32 WMMA GEMMs, Dh=128 FlashAttention, fused QKV/rope/fusion ops) and reuse `NemotronHGpu` for the 52-layer `nemotron_h_moe` LLM via a raw-embedding prefill splice and inline MTP speculative decoding. Optimize the shared RDNA MoE prefill and per-request state reset. Expose through `lunatic-asr`, CLI, HTTP, catalog/probe and `perf_nemotron_transcribe`.

**Tech Stack:** Rust, Vulkan 1.3, GLSL (`GL_KHR_cooperative_matrix` 16×16×16 Wave32 WMMA, subgroup size 32), RADV.

**Spec:** docs/superpowers/specs/2026-12-23-amd-strix-nemotron-transcribe-design.md

## Global Constraints

No Python runtime dependency (Python reference tool is optional), no new public HTTP schema, no behavior change to CUDA/Metal/Intel paths. Keep MTP verification lossless against the exact BF16 trunk head. Long-form audio must not trip amdgpu's 2 s compute lockup timeout.

## Review Focus

- PEE F16 GEMM epilogue must round to nearest even (RADV `packHalf2x16` truncates).
- Audio embeddings must splice at the `<|audio|>` placeholder and also feed the MTP KV prefill (shifted prompt embeddings).
- MTP verify acceptance and ring-bank selection must stay exact; `NEMOTRON_MTP=0` must produce identical transcripts.
- Prefill submission splitting must preserve barriers and transcripts across >256-token prompts and multi-chunk audio (240 s tested).
- Reset-state bank-0-only fill is safe because verify writes all ring banks before use.

### 1. PEE encoder and kernels

- [x] Add `crates/vk/shaders/pee_attn_d128.comp`, `nemotron_pee_ops.comp`, `kernels::nemotron_pee` and compile them in `crates/kernels/build.rs`.
- [x] Add `qwen4_mm` `DIAR_F16_RNE` variant and `pipe_pee_mm`; reuse `whisper_ops`, `nemotron3_diar` ops/attention for the diarizer branch and im2col/upsampler.
- [x] Implement `PeeGpu` + `NemotronTranscribeGpu::load/transcribe` in `crates/model/src/nemotron_transcribe_gpu.rs` with cached `RecordedCmd` per `t_mel` and 500+50/50 sliding windows.
- [x] Add `nemotron_pee_ops` GPU op tests (6/6) and `tools/transcribe_reference/run_pee_reference.py`; verify PEE cosine `0.9999994`.

### 2. LLM splice, MTP and reset

- [x] Add `NemotronHGpu::prefill_embeddings` with optional MTP KV prefill (`run_mtp_kv_prefill_chunk` / `prefill_range_with_mtp_kv`), `embed_token`/`step_argmax` visibility.
- [x] Enable inline `blk.52.nextn.*` MTP with compact Q4_0 full-vocab draft head (`new_with_mtp_vocab`), `greedy_decode_from_prefill` (up to 3 drafts, exact `step_m_verify`), `NEMOTRON_MTP*` knobs and MTP stats in `perf_nemotron_transcribe`.
- [x] Skip MTP KV prefill when disabled; verify 28/28 transcript identity vs `NEMOTRON_MTP=0`.
- [x] Replace host-zero reset of all Mamba banks with device-side `Item::Fill` on bank 0 only (~16 → 1.6 ms/request).

### 3. RDNA prefill tuning and watchdog fix

- [x] Split Linux Vulkan prefills above 256 tokens into watchdog-sized `record_chain` submissions (AMD 2 s / Intel 5 s timeouts); verify 80–240 s audio and multi-chunk prompts.
- [x] Use `128×128` RDNA WMMA tiles for dense/shared/Mamba/attention prefill GEMMs (from `64×64`).
- [x] Skip the unused 16-column WMMA subgroup in `nemotron_h_moe_mm.comp` when an expert tile has `cnt ≤ 16` tokens; keep outputs identical.
- [x] Record further experiments (vectorized IQ4_NL loader, shared Mamba dt/dA broadcast, BM=64/256, 128×256/64×256 dense tiles, PEE tile variants) and rejected results in `docs/BENCHMARKS.md`.

### 4. Integration, discovery and validation

- [x] Wire `BackendEngine::NemotronTranscribe30BGpu` in `lunatic-asr`; support `/v1/audio/translations` (DE→EN) and `perf_nemotron_transcribe` Vulkan path.
- [x] Advertise `nemotron-3.5-transcribe-30b-a4b` on `amd-rdna-apu`/`amd-rdna-dgpu` in `catalog`/`probe`; add probe tests.
- [x] Add `lunatic-asr/tests/nemotron_transcribe_live.rs` (EN, DE, DE→EN, 82 s long-form, empty audio) and run CLI/HTTP live checks.
- [x] Benchmark anchors, 28 FLEURS clips (`488.4 s`, 14 languages) and 240 s long-form (`51.12 s` pooled / `9.6×`; 240 s in `6.03 s`); validate PEE reference and exact transcript parity.

### 5. Documentation

- [x] Add `recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md`, update `AGENTS.md`, `README.md`, `docs/SPEECH.md`, `docs/BENCHMARKS.md` and cross-link the RTX 3090 recipe.
- [x] Memorialize this design/plan pair and `tools/transcribe_reference/README.md`.
