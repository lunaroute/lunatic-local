# Nemotron 3.5 Transcribe 30B-A4B on Intel Arc B390 (XMX) Vulkan — design (2026-12-27)

## Intent

Run `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (official `Encoder-F16` + `IQ4_NL` GGUF pair)
end to end on the Framework 13 Pro's Intel Core Ultra X7 358H / **Arc B390** iGPU through the
existing Vulkan engine: transcripts correct against the CPU PEE oracle and the RDNA 3.5 recipe's
anchor transcripts, at usable speed. Goal is "it works here and matches the oracle", not matching
the Radeon 890M recipe numbers.

## What works today / what blocks it

- **The 52-layer `nemotron_h_moe` LLM half is plumbed for Intel**: `nemotron_h_moe_mm.comp` has an
  `8x16x16` XMX section next to the RDNA one, `mm_tile()` picks `64x64` for `f16_m == 8`
  (`crates/model/src/nemotron_h_gpu.rs:789`), and the long-prefill watchdog split already covers
  vendor `0x8086` (also covers `prefill_embeddings`). `nemotron-35-lightning-30b-a3b` is already in
  the `intel-arc` catalog, but **no Arc recipe exercises `nemotron_h_moe`**, so this half is
  unmeasured here (see Verification 0).
- **The 63-layer PEE encoder is blocked** at `crates/model/src/nemotron_transcribe_gpu.rs:704`
  (`f16_m == 16`, i.e. AMD RDNA `16x16x16` Wave32) and by its two Vulkan kernels:
  - `qwen4_mm.comp` compiled as `f16_rne_wmma` (RDNA `16x16x16`), dispatched via
    `kernels::nemotron_pee::pipe_pee_mm` with an RDNA-only layout (`bm 64, bn 128, wg 256,
    sg_m 4, swap`). The same shader's non-`RDNA3_WMMA` `#else` branch is the Intel XMX
    `8x16x16` path (built as `qwen4_mm.spv`, used by Qwen4 and vision on Intel), and
    `pipe_q4_mm_acc` already derives the Intel layout on its own (`qwen4.rs:980-1010`: `wg 128`,
    `sg_m 4` for a `64x64` tile) — the macOS branch of `pipe_pee_mm` already calls it.
  - `pee_attn_d128.comp`: coopmat-only, `WIDTH = HEAD / 32`, `subgroupShuffleXor(..., 16)`,
    two 32-lane waves per workgroup. Its threadwise `shortAttention()` (used for `n < 16`) is
    written for 32-lane subgroups (`32*i` strides) — it generalises to any `n` at required
    subgroup 32, **not** to 16-lane subgroups as written.
- `nemotron_pee_ops.comp` (OP 0 QKV+QK-norm+RoPE, OP 1 speaker-fusion in place, OP 2 F16+bias→F32)
  is `tid`/`groupSum` + `barrier()` based with `wg 128/256`; no lane-count assumption, and its
  required subgroup 32 is satisfied because `supports_asr()` requires `max >= 32`.
- The diarizer branch's ops (`nemotron3_diar` kernels) already run on Intel
  (`nemotron3_diar_gpu.rs:202` accepts `0x8086`; `pipe_diar_attn` has an `asr_attn_xmx` path), and
  `supports_asr()` is true on this ANV device.
- **Oracle**: `tools/transcribe_reference/run_pee_reference.py` (CPU PyTorch PEE reading
  `Encoder-F16.gguf`; matched RDNA at cosine `0.9999994`, min per-frame `0.999995`, max abs
  `0.0044`, mean abs `2.8e-4`), plus the four FLEURS anchor transcripts in
  `recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md`. Neither the GGUF pair
  (19.9 GiB) nor the FLEURS clips are on disk; the venv needs `torch numpy soundfile gguf`.
- **Fit**: 20.9 GiB of weights (1.6 PEE + 18.2 LLM + 0.8 MTP + 0.2 draft head) plus ~1.7–2 GiB of
  engine scratch (`has_20gb` at `nemotron_h_gpu.rs:946` → `n_cap 2048`, 4 Mamba banks, `i_pf_big0`
  alone is 1.0 GiB at vocab 131,072, plus MoE prefill scratch), against the probe's 23.2 GiB
  budget — `probe`/`info` do not count scratch or MTP. Peak memory is measured at load (Verification
  0); `NEMOTRON_MTP=0` saves ~1.0 GiB and is the fallback. If `device_local_heap_bytes()` is under
  20 GiB the engine drops to `n_cap 512` / 2 banks, which caps MTP drafts. The ASR engine has no
  `--ctx`; the knob is `NEMOTRON35_MAX_CTX`, default 16,384 (`nemotron_transcribe_gpu.rs:47`).

## Approaches

1. XMX kernels directly — fastest result, most kernel debugging first.
2. Generic threadwise fallback only — quick parity, slow encode; XMX left for later.
3. **(picked) Generic fallback first, then XMX as an A/B.** Stage 1 proves the whole stack (PEE,
   Intel LLM half, inline MTP) against the oracle with simple kernels; stage 2 swaps in the XMX
   GEMM and keeps whichever is faster, since XMX is not always faster on this part.

## Decisions

- **Attention**: `pee_attn_d128.comp` gains `#ifdef RDNA3_WMMA` … `#else`. The `#else` is the
  existing `shortAttention()` scheme run over every query and key, keeping the pipe's required
  subgroup 32 so the 32-lane strides stay valid. It must reproduce the oracle's F16 storage points:
  the **unnormalized** softmax weights are rounded to F16 before `P·V`, then normalized in F32 and
  the output rounded to F16 (`run_pee_reference.py:162`). Build both variants
  (`pee_attn_d128_wmma.spv` RDNA, `pee_attn_d128.spv` generic); `pipe_pee_attn` selects on
  `gpu.coopmat.f16_m == 16`. RDNA behaviour stays byte-identical, and on macOS `PEE_ATTN_D128_SPV`
  must still point at the macOS blob (`build.rs:289-301`).
- **Stage 1 GEMM**: on `f16_m == 8`, `pipe_pee_mm` calls the existing
  `pipe_q4_mm_acc(Q4_MM_F16, true, 1, 64, 64, false, …)` — the Intel-validated XMX path used by
  Qwen4 and vision. Plus a new `crates/vk/shaders/pee_mm_generic.comp` (shared-memory tiled
  F16×F16 → F32 accumulate → F16 RNE output, no cooperative matrix, M/N bounds so token tails are
  exact) as the threadwise A/B candidate and fallback.
- **XMX rounding**: the Intel `#else` epilogue writes `packHalf2x16(v)` unconditionally
  (`qwen4_mm.comp:1122`); the `DIAR_F16_RNE` branch exists only under `#ifdef RDNA3_WMMA`
  (`:809-812`), and there is no non-wmma `f16_rne` build entry. Accept `packHalf2x16` on ANV if the
  XMX path clears the oracle gate; otherwise add `DIAR_F16_RNE` to the `#else` epilogue and a
  `("qwen4_mm", "f16_rne", &["-DDIAR_F16_RNE=1"])` entry in `build.rs`.
- **No XMX attention**: `asr_attn_xmx.comp` only covers `dh` 64/96/160, attention is ~7% of PEE
  FLOPs, and a generic threadwise attention at subgroup 32 is a legitimate final path. Revisit only
  if measurement makes the encoder attention-bound.
- **A/B switch**: one env var `LUNATIC_PEE_MM=generic|auto` (`auto` = faster path that cleared the
  oracle); no shipped three-way selector.
- **Gates**: `NemotronTranscribeGpu::load` accepts
  `gpu.supports_asr() && (f16_m == 16 || f16_m == 8)` with the error text naming Intel Arc XMX as
  well as AMD RDNA — and the two test gates that would silently skip on Intel must widen the same
  way: `crates/model/tests/nemotron_pee_ops.rs:18` and `try_gpu` at
  `nemotron_transcribe_gpu.rs:909`. New generic-kernel tests build their pipes explicitly, not
  through the vendor-selecting `pipe_pee_attn` / `pipe_pee_mm`, so they also run on RDNA.
- **Parity harness**: `NEMOTRON_PEE_DUMP=<path>` writes the encoder's f32 `[t_enc, 2688]` rows
  (already returned by `encode_audio`) so `run_pee_reference.py --compare` can score them.
- **Catalog / probe / docs**: add `nemotron-3.5-transcribe-30b-a4b` to the `intel-arc` catalog row
  (`TRANSCRIBE_30B_HW`, `catalog.rs:282-290`) and probe notes (AGENTS.md catalog–probe parity
  note), a `recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-intel-arc.md` recipe with
  measured numbers, and update the ASR bullet in `AGENTS.md`.
- **Non-goals**: matching Radeon 890M RTFx; CUDA `--dflash`/`--parity`; Metal; TP>1; other quants
  (F16 PEE + IQ4_NL LLM only); `--diarizer` / `--speaker-model` attachments (already unavailable
  for this model); other Intel GPUs beyond what the `f16_m == 8 && supports_asr()` gate admits.

## Verification

0. **LLM half first, with memory measurement**: load the pair and run a short prompt with
   `NEMOTRON_MTP=0` before any PEE kernel work, recording peak GPU/UMA residency and the
   `device_local_heap_bytes()` value (it decides `has_20gb` → `n_cap`/banks/MTP drafts). That
   measurement settles whether MTP stays on by default here.
1. Kernel unit tests (`crates/model/tests/nemotron_pee_ops.rs` + new cases): generic GEMM vs a Rust
   f32 matmul → f16 RNE reference; generic attention vs a CPU reference that emulates the F16
   softmax-weight rounding (the existing `pee_attn_d128_matches_cpu` reference already models it);
   tile and token tails (`n` and `m` not multiples of 16/64). Both Intel gates widened first so the
   tests actually run here.
2. PEE parity (RDNA recipe's `fr_fr-1765` 9.96 s clip): dump embeddings, `run_pee_reference.py
   --compare` → per-frame cosine ≥ `0.9999` for every path that can become the default. Reference
   numbers to expect (RDNA 890M): cosine `0.9999994`, min per-frame `0.999995`, max abs `0.0044`,
   mean abs `2.8e-4`.
3. End-to-end (`perf_nemotron_transcribe`, FLEURS anchors `en_us-1671`, `en_us-1852`, `de_de-1756`,
   `de_de-1756 --task translate`): the **hard gate is the PEE oracle parity** (step 2) plus
   default == `NEMOTRON_MTP=0` transcripts on this device. Equality with the recipe's documented
   anchors is reported, not required: the IQ4_NL LLM dispatches different kernels on Intel, and
   near-tie argmax flips across reduction orders are a known phenomenon in this repo. Long-form
   (80–240 s) completes without GPU resets with MTP on and off producing identical output; if a
   full 600-frame PEE window exceeds ~4 s (Xe's 5 s compute timeout, precedent
   `nemotron_h_gpu.rs:2859` and the Arc B390 recipe) `encode_window` gets split into chunked
   submissions — contingency, decided by measurement.
4. Speed reported with `NT_DEBUG=1`: mel, PEE encode ms, LLM prefill tok/s, decode tok/s, MTP
   acceptance, RTFx at 10 s and 25.7 s; generic vs XMX GEMM A/B; default is the faster path that
   cleared the oracle gate.

## Open

- ANV's `packHalf2x16` rounding (settled by the oracle gate in step 2) and the B390's
  `device_local_heap_bytes()` vs the `has_20gb` threshold (settled in step 0).
