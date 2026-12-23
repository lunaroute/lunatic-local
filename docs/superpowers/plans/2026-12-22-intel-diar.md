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

- [x] Enable `crates/model/tests/nemotron3_diar_{ops,gpu}.rs` on Linux Vulkan. Run `cargo test --release --locked -p model --features vulkan --test nemotron3_diar_ops` and confirm missing GPU support.
- [x] Register `crates/vk/shaders/nemotron3_diar_ops.comp` in `crates/kernels/build.rs`, mirror Metal bindings in `crates/kernels/src/nemotron3_diar.rs`, and honor nonzero `a3` key count in `asr_attn_xmx.comp` (zero means all keys).
- [x] Enable `Nemotron3DiarGpu::load(gpu: &Gpu, dir: &Path) -> Result<Self>` in `crates/model/src/lib.rs`; adapt GEMM grids and split-K in `nemotron3_diar_gpu.rs` to Intel kernels without changing Metal.
- [x] Rerun ops including `enc_attn_key_count` and `ln_splitk_matches_cpu_and_whisper` against CPU. Run `--test nemotron3_diar_gpu` with `NEMOTRON_DIAR_DIR` and `NEMOTRON_DIAR_REF` for multi-chunk parity. Record missing fixtures as unverified, not passing. Commit GPU changes.

### 2. Public surfaces and discovery

- [x] Enable `crates/cli/tests/diar_{cli,server}.rs` and `crates/lunatic-asr/tests/diar_live.rs` on Intel; update `crates/cli/src/{catalog,probe}.rs` tests to require one Intel f16 row with `transcribes == false` and none on CPU/AMD/CUDA. Run `cargo test --release --locked -p lunatic-local --lib diar` expecting missing Intel row.
- [x] Enable existing `Diarizer` and CLI/server paths in `crates/lunatic-asr/src/{lib,diar}.rs`, `crates/cli/src/{lib,main,diar,asr_http,bin/perf_diar}.rs`. Gate unsupported devices, update catalog/probe and document Intel in `AGENTS.md`, `README.md`, `docs/SPEECH.md`.
- [x] Rerun discovery tests and `cargo test --release --locked -p lunatic-local --test diar_cli --test diar_server` with both fixtures and `COHERE_DIR`. Check plain requests unchanged, speaker labels and refusals. Check CPU-only compilation.
- [x] Run `perf_diar --model "$NEMOTRON_DIAR_DIR" --wav "$NEMOTRON_DIAR_REF/lisp2m/audio.wav" --parity "$NEMOTRON_DIAR_REF/lisp2m" --json` on B390. Report measured results only. Commit interface and documentation changes.

### Execution notes

- Ruling: use `a3` in the shared XMX attention shader, not `a2` in Whisper — `a2` is the output stride. The existing GEMM already dispatches to XMX with split-K. Only the attention grid needs to differ from Metal.
- GPU red: missing `kernels::nemotron3_diar`. Green: 9 op tests and 6 model tests on B390. Run profiling alone: another simultaneous benchmark distorted the wall-clock ratio; isolated rerun passed without changing bounds.
- Discovery red: two missing Intel row assertions. Green: 66 CLI library tests, two live CLI tests, two live library tests, Cohere HTTP test and CPU-only check. Nemotron ASR CLI returned 72 labelled words across four turns.
- Ruling: original Mac audio unavailable — used local audio in the reference harness with Transformers 5.27.1 CPU f32. The 120 s alternating JFK/Spanish clip gave 99.98% speech-frame agreement and 96.38 ms warm median (5 runs, 1 warmup). These are not results on the original Mac recordings or a DER measurement. Cohere omitted English words on this bilingual input (2 word-level changes vs 10 reference changes); the HTTP test passed on a 36.48 s alternating English clip with its own f32 reference.
