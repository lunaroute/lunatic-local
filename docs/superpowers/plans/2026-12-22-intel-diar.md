# Intel diarization implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Match Mac whole-recording diarization on Intel Arc B390.

**Architecture:** Share the Metal Rust model, cache, postprocessing and public interfaces. Implement the same shader ABI in GLSL and use Intel Vulkan matrix dispatch.

**Tech Stack:** Rust, Vulkan, GLSL, XMX.

**Spec:** docs/superpowers/specs/2026-12-22-intel-diar-design.md

## Global Constraints

No Python runtime dependency, new API or live streaming. Keep Whisper transcription without diarization. Only advertise Apple Silicon and supported Intel devices.

## Review Focus

- Last padded frame must not affect attention.
- Split-K partial sums must precede normalization.
- Multi-chunk speaker identities must survive cache updates.
- Plain ASR requests must retain their original response.
- CPU and unsupported GPUs must not advertise the diarizer.

### 1. GPU graph and parity

- [ ] Enable `crates/model/tests/nemotron3_diar_{ops,gpu}.rs` on Linux Vulkan. Run `cargo test --release --locked -p model --features vulkan --test nemotron3_diar_ops` and confirm missing GPU support.
- [ ] Register `crates/vk/shaders/nemotron3_diar_ops.comp` in `crates/kernels/build.rs`, mirror Metal bindings in `crates/kernels/src/nemotron3_diar.rs`, and honor nonzero `a2` key count in `whisper_ops.comp` (zero means all keys).
- [ ] Enable `Nemotron3DiarGpu::load(gpu: &Gpu, dir: &Path) -> Result<Self>` in `crates/model/src/lib.rs`; adapt GEMM grids and split-K in `nemotron3_diar_gpu.rs` to Intel kernels without changing Metal.
- [ ] Rerun ops including `enc_attn_key_count` and `ln_splitk_matches_cpu_and_whisper` against CPU. Run `--test nemotron3_diar_gpu` with `NEMOTRON_DIAR_DIR` and `NEMOTRON_DIAR_REF` for multi-chunk parity. Record missing fixtures as unverified, not passing. Commit GPU changes.

### 2. Public surfaces and discovery

- [ ] Enable `crates/cli/tests/diar_{cli,server}.rs` and `crates/lunatic-asr/tests/diar_live.rs` on Intel; update `crates/cli/src/{catalog,probe}.rs` tests to require one Intel f16 row with `transcribes == false` and none on CPU/AMD/CUDA. Run `cargo test --release --locked -p lunatic-local --lib diar` expecting missing Intel row.
- [ ] Enable existing `Diarizer` and CLI/server paths in `crates/lunatic-asr/src/{lib,diar}.rs`, `crates/cli/src/{lib,main,diar,asr_http,bin/perf_diar}.rs`. Gate unsupported devices, update catalog/probe and document Intel in `AGENTS.md`, `README.md`, `docs/SPEECH.md`.
- [ ] Rerun discovery tests and `cargo test --release --locked -p lunatic-local --test diar_cli --test diar_server` with both fixtures and `COHERE_DIR`. Check plain requests unchanged, speaker labels and refusals. Check CPU-only compilation.
- [ ] Run `perf_diar --model "$NEMOTRON_DIAR_DIR" --wav "$NEMOTRON_DIAR_REF/lisp2m/audio.wav" --parity "$NEMOTRON_DIAR_REF/lisp2m" --json` on B390. Report measured results only. Commit interface and documentation changes.
