# Qwen3.5 / 3.8 dense NVFP4 GGUFs on Intel Arc B390 (Vulkan) — design (2026-12-28)

## Intent

Make the dense Qwen3.5 / Qwen3.8 NVFP4 GGUFs load and run correctly on the Intel Arc B390 through
the existing Vulkan `qwen35` engine, and list them in the `intel-arc` catalog: `Qwen3.5-9B` MTP
NVFP4 (`qwen35-9b-mtp-nvfp4.gguf`, native NVFP4 + inline MTP) and `Qwen3.8-27B-NVFP4.gguf` (mixed
`F8_E4M3` attention + NVFP4 FFN/head with scalar `.scale` companions). Dense only.

## What blocks it today

- The kernels are already exercised on Intel XMX: `crates/kernels/tests/flint_ops.rs` checks dense
  NVFP4 (`qwen4_mm` FMT 7 + `w_scale`) against exact CPU dequant, and `flint-v1.1` already lists
  NVFP4 under `intel-arc` (`models/Flint-v1.1-NVFP4` is on this disk).
- The `qwen35` Vulkan NVFP4 path has **no device gate**: decode `pipe_nvfp4_id_m`
  (`gemv_nvfp4_id.comp`, takes the subgroup-32 pipe when `min ≤ 32 ≤ max`, which ANV reports),
  prefill `pipe_q4_mm` `Q4_MM_NVFP4` (FMT 7) with the `.scale` companion as `aux_in`
  (`qwen35_prefill.rs:279`), and `qwen35_gpu.rs` applies `Canonical::Nvfp4` weight scales
  device-agnostically.
- The only exclusions are the catalog (`QWEN35_DENSE_NVFP4_HW`: CUDA + AMD RDNA) and the
  "verified on Radeon 890M" note in `docs/BENCHMARKS.md` / AGENTS.md.
- On Vulkan the entry point is `lunatic-local serve` (+ `info`); `perf_qwen35` is CUDA-only.
- Oracles: `build-vulkan/bin/llama-cli` (llama.cpp 1.1.1-dev Vulkan, NVFP4-capable) on the same
  GGUF for greedy text; `models/Qwen3.8-27B-UD-IQ4_XS.gguf` for a coarse sanity check; the RDNA
  notes' `/v1/systemone` case (`0.997`, `billing`); MTP on/off greedy identity on this device.
- Assets: `FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF:qwen35-9b-mtp-nvfp4.gguf` (~6.7 GiB) and
  `ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf` (~17.7 GiB, plus any external `mtp-*` sibling)
  — neither is on disk.

## Approaches

1. **(picked) Enable and verify on the real models**: run each GGUF on the Arc against the oracles,
   fix what breaks with a test first, then catalog/probe/recipe/docs.
2. Kernel-test-first: add a qwen35-specific NVFP4 FMT-7 + `gemv_nvfp4_id` subgroup-32 parity test
   before touching the models. More methodical, slower; `flint_ops` already covers those kernels.
3. Also add MoE NVFP4 (`qwen36-35b-a3b`, `qwen4`) — `gemm_nvfp4_moe.comp` has no Intel XMX branch;
   a separate kernel job, out of scope here.

## Decisions

- **Verification loop per checkpoint**: `./lunatic-local info <gguf> --ctx 4096`, then
  `serve <gguf>` and `/v1/chat/completions` with `temperature: 0` on a fixed raw ChatML prompt;
  compare the greedy text with `llama-cli -m <same gguf> -no-cnv --temp 0 -ngl 99 -fa 1 -p "<same
  raw prompt>" -n 32`. Any divergence is investigated (near-tie vs bug), not waved through.
- **Fix policy**: a break gets its test first (kernel parity test for a kernel, loader/sidecar test
  for `.scale` or `F8_E4M3` folding); no CUDA/Metal/RDNA path is touched unless shared code is
  provably wrong.
- **MTP**: default (inline) vs `--no-draft` greedy transcripts identical on the 9B; the 27B's
  external `mtp-*` sibling only if the GGUF repo ships one.
- **Catalog / docs**: add `intel-arc` to `QWEN35_DENSE_NVFP4_HW` (quant note updated), a probe test
  `qwen35_nvfp4_runnable_on_intel_arc`, a section in `recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md`
  with measured numbers, and updates to `docs/BENCHMARKS.md` + `AGENTS.md`.
- **Non-goals**: MoE NVFP4 on Vulkan; HF NVFP4 safetensors directories (CUDA-only); DFlash.

## Verification

1. 9B NVFP4 (`qwen35-9b-mtp-nvfp4.gguf`): loads on the Arc; greedy text matches `llama-cli` on the
   same raw prompt; inline MTP vs `--no-draft` identical; `/v1/systemone` sanity.
2. 27B NVFP4 (`Qwen3.8-27B-NVFP4.gguf`, `.scale` companions): coherent greedy text matching
   `llama-cli`; a long (~900-token) prompt works; no garbage output (the RDNA failure mode when
   `.scale` is not applied).
3. Tests: new kernel/loader tests where a fix was needed; `cargo test -p lunatic-local --lib`
   (probe/catalog) green; `catalog --json` lists the row under `intel-arc`.
4. Numbers for the docs: load time, prefill, decode tok/s at `--ctx 4096`, memory.
