# AMD Strix diarization implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run whole-recording Nemotron-3-Diarization on AMD RDNA 3/3.5 (Radeon 890M / Strix Halo) Vulkan with parity to Metal/Intel/CUDA.

**Architecture:** Share the Vulkan Rust model graph, speaker cache and public interfaces. Add Wave32 WMMA shader equivalents (`diar_attn_wmma`, `qwen4_mm` `DIAR_GELU`) and select RDNA shapes (64×64 tiles, single split-K slice) at runtime.

**Tech Stack:** Rust, Vulkan 1.3, GLSL (`GL_KHR_cooperative_matrix` 16×16×16 Wave32 WMMA), RADV.

**Spec:** docs/superpowers/specs/2026-12-23-amd-strix-diarization-design.md

## Global Constraints

No Python runtime dependency, new API or live streaming. Keep Whisper transcription without diarization. Advertise only devices whose `supports_asr` cooperative-matrix capabilities match (16×16×16 on AMD, 8×16×16 on Intel).

## Review Focus

- Last padded frame must not affect attention (key count masking in `diar_attn_wmma`).
- Fused FC1 must remain bit-identical to separate bias/GELU on RADV (F16 rounding modes).
- Metal and Intel dispatch decisions must not change (tile 64 vs 128, split-K 1 vs 2/4, XMX attention).
- CPU-only and CUDA builds must keep compiling; unsupported Vulkan vendors stay refused.

### 1. RDNA kernels and parity

- [x] Add `crates/vk/shaders/diar_attn_wmma.comp` (Wave32 16×16×16 WMMA attention, `a3` key-count mask) and compile it in `crates/kernels/build.rs`.
- [x] Add the `qwen4_mm` `RDNA3_WMMA` + `DIAR_GELU` fused FC1 epilogue and compile `qwen4_mm_diar_wmma.spv`; keep F16 rounding bit-identical to `DIAR_OP_BIAS_GELU_ERF_F16` on RADV.
- [x] Dispatch `pipe_diar_attn` and `pipe_diar_mm` by cooperative-matrix shape; add runtime `diar_mm_tile(gpu)` (64 RDNA/Metal, 128 Xe) and `split_k(gpu)` (1/1 RDNA, 2/2 Xe, 2/4 Metal).
- [x] Allow AMD (`0x1002`) in `Nemotron3DiarGpu::load` and the op-test gate; run `cargo test --release --locked -p model --features vulkan --test nemotron3_diar_ops` on Radeon 890M.

### 2. Discovery and interfaces

- [x] Add `amd-rdna-apu`/`amd-rdna-dgpu` to `DIAR_HW` and update catalog/probe rows, notes and tests.
- [x] Update CLI/server/perf_diar refusal and help wording to include AMD RDNA / Intel Arc Vulkan.
- [x] Run discovery tests and live CLI/server/ASR tests (`diar_cli`, `diar_server`, `diar_live`) with local FP32 references.

### 3. Live parity, profiling and docs

- [x] Generate local FP32 Transformers reference clips (`memo10s`, `silence5s`, `odd27_21s`, `odd27_2s1`, `lisp2m`, `en2002b`) and run `nemotron3_diar_gpu` (teacher-forced `<= 0.02`, `>= 98%` long-clip agreement).
- [x] Run `perf_diar --runs 5 --warmup 1 --parity <clip> --json` and `--profile`; record results in `docs/BENCHMARKS.md` and the new `recipes/nemotron-3-diarization/nemotron-3-diarization-rdna35.md`.
- [x] Update `AGENTS.md`, `README.md`, `docs/SPEECH.md` and downstream recipe links.

### Execution notes

- RADV `packHalf2x16` lowers to `v_cvt_pkrtz_f16_f32` (toward zero); `float16_t` conversion rounds to nearest. The fused FC1 epilogue stores through a `float16_t` alias so it matches the separate bias/GELU kernel bit for bit (test `fused_fc1_matches_separate_gelu`).
- RDNA tuning measured on the 120 s local clip (`--runs 7`): 128×128 + split-K 2 = 269.9 ms (445×); 64×64 + split-K 2 = 243.6 ms (493×); 64×64 + split-K 1 = 229.5 ms (523×). Four split-K slices were slower (296.9 ms).
- Live parity on Radeon 890M: `nemotron3_diar_ops` 11/11 (incl. bit-exact `fused_residual_matches_separate_add`), `nemotron3_diar_gpu` 6/6 (teacher-forced worst `|dp|` 0.0053, long-clip agreement 1.00000), `diar_live` 2/2, `diar_cli` 2/2, `diar_server` 1/1.
- Tuning pass (120 s clip, `--runs 7` A/B): grid swap to x = N gave 202.5 ms (from 269.9 ms); per-role 64×128 / 128×128 tiles with split-K 1 gave 185.0 ms; fused residual+bias GEMM epilogue, out-of-range N-tile skip and attention Q-tile hoist gave 181.5–183.1 ms; a short-step (< 512 rows) 64×64 layout family fixed short clips (10 s: 27.2 → 20.6 ms). Register-cached plain LayerNorm (`DIAR_OP_LN_CACHE`, reads `h` once) and a fused QKV GEMM + head split + RoPE epilogue (`DIAR_QKV_ROPE`, removes `rope_split`, bit-identical to the unfused path) brought the final table (`--runs 5`/3, medians across invocations) to: 120 s 169.6 ms (707×), 600 s 780.0 ms (769×), 22 s 23.9 ms (921×), 10 s 19.9 ms (502×), 27.2 s 48.6 ms (560×), all parity PASS; `profile_step(684)` 31.36 ms (from 48.16 ms). Rejected after measurement: dedicated BK=64 F16 WMMA shader (lower occupancy), register-staged double buffering and K/V register prefetching (slower), 128×128/512-thread and BN=256 tiles (register spills), and 4-subgroup shared-K/V attention (barrier serialization, 13.7 ms vs 5.2 ms). Pure-WMMA peak measured at ~21.8 TFLOPS; GEMMs are L2-traffic bound at ~6 TFLOPS on this shape mix.
