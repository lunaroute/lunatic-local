# Voice ID Metal Engine (Apple Silicon) — `EcapaVk` on the Metal shim

**Date:** 2026-12-27
**Status:** Implemented & verified on Apple M4 (10-core GPU, 16 GiB UMA, macOS 26.6.2)

## 1. Intent & Why

`SpeakerEmbeddingEngine` (`lunatic-asr`) runs the SpeechBrain ECAPA-TDNN Voice ID on native CUDA
(`cuda::EcapaCuda`) and on Linux Vulkan (`model::speaker_embedding::EcapaVk`, AMD RDNA / Intel Xe),
and falls back to the CPU engine everywhere else — including every Apple Silicon Mac. The Metal
shim (`vk` crate) and the `metal` build feature already exist, so Macs ran Voice ID at ~0.34 s per
1.5 s clip (~4× real time) while the GPU sat idle.

## 2. Goals, Non-Goals, Anti-Goals

**Goals:**
- Run `EcapaVk` on Apple Silicon Metal (same engine source, no fork), auto-selected like the other
  `gpu` builds, with `--device 0` / `--device cpu` / `auto` and `perf_voice_id --json` reporting
  `backend: "metal"` on macOS.
- Keep byte-identical math across backends (`cosine 1.0`, network `|diff| <= 5e-7` on the tiny
  synthetic checkpoint, every tap `<= 2.5e-5`) so candidate profiles stay interchangeable.
- Make the GPU path actually fast on an Apple GPU (not merely working).

**Non-Goals:**
- Changing the Vulkan `.comp` GEMM tuning for RDNA (measured 2.0 TFLOPS there).
- Calibrating the checkpoint (`OPERATING_POINT` stays `None`) or touching the CPU/CUDA engines.
- Caramel / TTS / ASR engine changes.

**Anti-Goals:**
- Never regress the Linux Vulkan path or break the `--no-default-features` (CPU-only) build.
- Never ship a `tanh` that overflows on plausible activations, or a tile that spills.

## 3. Approaches

1. **Transpile `voice_id_ops.comp` straight to MSL on macOS** — works and passes parity, but two
   blockers surfaced on the M4:
   - Static `shared` memory of the single module is ~60 KiB vs Apple's 32 KiB threadgroup limit.
   - The RDNA-tuned GEMM tile (16 rows × 4 frames = **64 FP32 accumulators/thread**) spills on an
     Apple GPU: **0.23 TFLOPS** (455 ms for the 30 s network pass). An 8 × 4 = 32-accumulator tile
     runs at **1.7 TFLOPS** (57% of the measured 2.96 TFLOPS raw FP32 FMA ceiling);
     `simdgroup_float8x8` FP32 was slower (0.73 TFLOPS).
2. **Split shader + native Metal port of the network ops (Chosen)** — move the fbank ops (8, 9)
   into `voice_id_fbank.comp` (`VI_NF = 4`, ~17 KiB) so both modules fit 32 KiB, keep the fbank
   transpiled, and hand-port the cheap network ops (0..=7) to
   `crates/vk/metal_shaders/voice_id_ops.metal` with an 8 × 4 tile (`VI_GEMM_BN = 64` on macOS)
   and `precise::` math.
3. **Rewrite the engine on `simdgroup_matrix` / FP16** — rejected: FP32 matrix units were slower
   than scalar FMA (0.73 TFLOPS), and FP16 would risk the cross-backend embedding parity.

## 4. Changes

- `crates/vk/shaders/voice_id_fbank.comp` (new): ops 8, 9 (`VI_NF = 4`), shared arrays
  `sh_frm`/`sh_pwr`/`sh_dbf` only; `voice_id_ops.comp` keeps ops 0..=7 and drops the unused
  `sh_frame`/`sh_power` arrays.
- `crates/vk/metal_shaders/voice_id_ops.metal` (new): native MSL port of ops 0..=7 (`#if OP` per
  pipeline, same arena layout / `PcVi` ABI / op numbering), 8 × 4 GEMM tile, `precise::tanh`,
  `precise::exp/sqrt/rsqrt` — Metal fast-math `tanh(x)` returns `0` for `x >= 44` and `NaN` for
  `x > ~44.4` (it evaluates `exp(2x)`), which gave 524 NaNs in `asp.attn` on real-shape
  activations.
- `crates/kernels/src/voice_id.rs`: `VOICE_ID_FBANK_SPV`, `VI_FBANK_NF`, `voice_id_spv(op)`,
  `VI_GEMM_BN = if macOS { 64 } else { 128 }`.
- `crates/kernels/build.rs`: `voice_id_ops` + `voice_id_fbank` in `OWNED` (macOS packs the native
  `.metal` / transpiles the fbank `.comp`; Linux keeps `glslc`).
- `crates/kernels/src/lib.rs`, `crates/model/src/speaker_embedding/{mod,vk}.rs`,
  `crates/lunatic-asr/src/voice_id/mod.rs`: un-gate `voice_id` / `EcapaVk` / the `Vk` backend on
  macOS; `as_str()` returns `"metal"` on macOS, `"vulkan"` on Linux; catalog, CLI help, AGENTS.md,
  `docs/BENCHMARKS.md`, `recipes/voice-id/README.md`, `recipes/proxy/README.md`.
- `crates/model/src/speaker_embedding/ecapa.rs`: `write_real_shape_ecapa_dir` (published shapes,
  ~87 MiB random synthetic checkpoint) + `crates/model/tests/voice_id_vk.rs`'s ignored
  `ecapa_vk_real_shape_latency` so a host without the real export can time the engine.

## 5. Measured Outcomes (Apple M4, `cargo test --release --locked --features metal -p model --test voice_id_vk`)

Parity: `cosine 1.00000000`, tiny network max `|diff|` `2.6e-7`–`4.9e-7`, fbank `2.0e-4`–`4.7e-4`,
every tap `<= 2.1e-5` (published-shape synthetic checkpoint taps `<= 2.1e-4`).

Shape-equivalent latency (published-shape synthetic checkpoint, random weights; the real export
was not on this host):

| clip | transpiled shader | native Metal port | RT | host CPU engine |
|---:|---:|---:|---:|---:|
| 1 s | 26.1 ms | **6.5 ms** | 154× | 241 ms |
| 5 s | 83.0 ms | **15.2 ms** | 328× | 1.09 s |
| 15 s | 242 ms | **41 ms** | 369× | 3.23 s |
| 30 s | 463 ms | **78 ms** | 386× | 6.49 s |
| 45 s | 730 ms | **122 ms** | 368× | 9.79 s |

Tests: `cargo test --locked --features metal -p model --test voice_id_vk`,
`cargo test --locked --features metal -p lunatic-asr --lib voice_id`,
`cargo test --locked --features metal -p lunatic-local --lib`,
`cargo check --locked --features metal --workspace --tests`, plus
`--no-default-features` for `lunatic-asr` and `lunatic-local --features cpu`.

## 6. Left to / Risks

- Real `speechbrain/spkrec-ecapa-voxceleb` checkpoint latency on a Mac is still unmeasured (run the
  ignored `ecapa_vk_matches_cpu_and_latency_on_real_checkpoint` and `perf_voice_id --device 0`).
- Linux Vulkan runtime was only GLSL-validated on this host (`.comp` GEMM untouched; the fbank
  module split and `VI_NF` 8 → 4 change the fbank grid on Vulkan too — output is bit-identical,
  perf not re-measured).
