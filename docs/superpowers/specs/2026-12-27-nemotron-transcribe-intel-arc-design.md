# Nemotron 3.5 Transcribe 30B-A4B on Intel Arc B390 (XMX) Vulkan — design (2026-12-27)

## Intent

Run `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (official `Encoder-F16` + `IQ4_NL` GGUF pair)
end to end on the Framework 13 Pro's Intel Core Ultra X7 358H / **Arc B390** iGPU through the
existing Vulkan engine: transcripts correct against the CPU PEE oracle and the RDNA 3.5 recipe's
anchor transcripts, at usable speed. Goal is "it works here and matches the oracle", not matching
the Radeon 890M recipe numbers.

## What works today / what blocks it

- **The 52-layer `nemotron_h_moe` LLM half already runs on Intel**: `nemotron_h_moe_mm.comp` has an
  `8x16x16` XMX section next to the RDNA one, `mm_tile()` picks `64x64` for `f16_m == 8`
  (`crates/model/src/nemotron_h_gpu.rs:789`), and the long-prefill watchdog split already covers
  vendor `0x8086`. `nemotron-3-nano-4b` / `lightning-30b` are already in the `intel-arc` catalog.
- **The 63-layer PEE encoder is blocked** at `crates/model/src/nemotron_transcribe_gpu.rs:704`
  (`f16_m == 16`, i.e. AMD RDNA `16x16x16` Wave32) and by its two Vulkan kernels:
  - `qwen4_mm.comp` compiled as `f16_rne_wmma` (RDNA `16x16x16`), dispatched via
    `kernels::nemotron_pee::pipe_pee_mm` with an RDNA-only layout (`bm 64, bn 128, wg 256,
    sg_m 4, swap`). The same shader's non-`RDNA3_WMMA` `#else` branch is the Intel XMX
    `8x16x16` path (already built as `qwen4_mm.spv`, used by Qwen4 and vision on Intel).
  - `pee_attn_d128.comp`: coopmat-only, `WIDTH = HEAD / 32`, `subgroupShuffleXor(..., 16)`,
    two 32-lane waves per workgroup. It already carries a threadwise `shortAttention()` used for
    `n < 16`, which generalises to any `n` and any subgroup width.
- `nemotron_pee_ops.comp` (OP 0 QKV+QK-norm+RoPE, OP 1 speaker-fusion in place, OP 2 F16+bias→F32)
  is `tid`/`groupSum` + `barrier()` based with `wg 128/256`; no lane-count assumption.
- The diarizer branch's ops (`nemotron3_diar` kernels) already run on Intel
  (`nemotron3_diar_gpu.rs:202` accepts `0x8086`), and `supports_asr()` is true on this ANV device.
- **Oracle**: `tools/transcribe_reference/run_pee_reference.py` (CPU PyTorch PEE reading
  `Encoder-F16.gguf`; matched RDNA at cosine `0.9999994`), plus the four FLEURS anchor transcripts
  in `recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md`. Neither the GGUF pair
  (19.9 GiB) nor the FLEURS clips are on disk; the venv needs `torch numpy soundfile gguf`.
- **Fit**: ~20.9 GiB GPU-resident (1.6 PEE + 18.2 LLM + 0.8 MTP + 0.2 draft head) against the
  probe's 23.2 GiB effective budget → `--ctx 8192` (default), single slot.

## Approaches

1. XMX kernels directly — fastest result, most kernel debugging first.
2. Generic threadwise fallback only — quick parity, slow encode; XMX left for later.
3. **(picked) Generic fallback first, then XMX as an A/B.** Stage 1 proves the whole stack (PEE,
   Intel LLM half, inline MTP) against the oracle with simple kernels; stage 2 swaps in the XMX
   GEMM (and attention if it helps) and keeps whichever is faster, since XMX is not always faster
   on this part.

## Decisions

- **Attention**: `pee_attn_d128.comp` gains `#ifdef RDNA3_WMMA` … `#else`; the `#else` is a
  threadwise bidirectional attention (the `shortAttention` scheme run over every query/key, width
  `HEAD / gl_SubgroupSize`, or plain per-workgroup if simpler). Build both variants
  (`pee_attn_d128.spv` generic, `pee_attn_d128_wmma.spv` RDNA); `pipe_pee_attn` selects on
  `gpu.coopmat.f16_m == 16`. RDNA behaviour stays byte-identical.
- **Generic GEMM**: one new shader `crates/vk/shaders/pee_mm_generic.comp`, shared-memory tiled
  F16×F16 → F32 accumulate → F16 RNE output, no cooperative matrix, no subgroup assumption, M/N
  bounds so token tails (`n % 16 != 0`) are exact. Wrapped by `kernels::nemotron_pee`.
- **Stage 2 XMX GEMM**: `pipe_pee_mm_xmx` reusing `qwen4_mm.spv` (`Q4_MM_F16`, `OUT_MODE 1`,
  `F16_ACC 0` — F32 accumulate with F16 output, as the oracle specifies and the RDNA pipe uses;
  `F16_ACC 1` FP16 accumulation is not an option) with an XMX layout derived from the `#else`
  branch's `RM/CN` formulas (WG 128, `sg_m 2`, `bm 64`, `bn 64`), selected when `f16_m == 8`;
  `LUNATIC_PEE_MM=generic|xmx|xmx_attn` (or similar) to A/B; the default is the faster measured
  path, and it must clear the same oracle gate as the generic path (transcripts alone do not
  decide).
- **Gate**: `NemotronTranscribeGpu::load` accepts `gpu.supports_asr() && (f16_m == 16 || f16_m == 8)`;
  the error text names Intel Arc XMX as well as AMD RDNA.
- **Parity harness**: `NEMOTRON_PEE_DUMP=<path>` writes the encoder's f32 `[t_enc, 2688]` rows
  (already returned by `encode_audio`) so `run_pee_reference.py --compare` can score them.
- **Catalog / probe / docs**: add `nemotron-3.5-transcribe-30b-a4b` to the `intel-arc` catalog row
  and probe notes (AGENTS.md catalog–probe parity note), a `recipes/nemotron-3.5-transcribe/
  nemotron-3.5-transcribe-intel-arc.md` recipe with measured numbers, and update the ASR bullet
  in `AGENTS.md`.
- **Non-goals**: matching Radeon 890M RTFx; CUDA `--dflash`/`--parity`; Metal; TP>1; other quants
  (F16 PEE + IQ4_NL LLM only); `--diarizer` / `--speaker-model` attachments (already unavailable
  for this model); other Intel GPUs beyond what the `f16_m == 8 && supports_asr()` gate admits.

## Verification

0. **LLM half first**: the 52L `nemotron_h_moe` + inline MTP path has never been exercised on an
   Intel device (`nemotron-35-lightning-30b-a3b` is in the `intel-arc` catalog but no Arc recipe
   covers `nemotron_h_moe`). So the first check after the download is the pair loading and a short
   prompt going through the LLM with `NEMOTRON_MTP=0` as the first working configuration, before
   any PEE kernel work.
1. Kernel unit tests (`crates/model/tests/nemotron_pee_ops.rs` + new cases): generic GEMM vs a Rust
   f32 matmul → f16 RNE reference; generic attention vs a CPU reference; tile and token tails
   (`n` and `m` not multiples of 16/64).
2. PEE parity (RDNA recipe's `fr_fr-1765` 9.96 s clip): dump embeddings, `run_pee_reference.py
   --compare` → per-frame cosine ≥ `0.9999`, mean abs diff same order as RDNA (`~1e-3`).
3. End-to-end (`perf_nemotron_transcribe`, FLEURS anchors `en_us-1671`, `en_us-1852`, `de_de-1756`,
   `de_de-1756 --task translate`): the **hard gate is the PEE oracle parity** (step 2) plus
   default == `NEMOTRON_MTP=0` transcripts on this device. Equality with the recipe's documented
   anchors is reported, not required: the IQ4_NL LLM dispatches different kernels on Intel, and
   near-tie argmax flips across reduction orders are a known phenomenon in this repo. Long-form
   (80–240 s) completes without GPU resets; if a full 600-frame PEE window exceeds ~4 s (Xe's 5 s
   compute timeout, precedent `nemotron_h_gpu.rs:2859` and the Arc B390 recipe) `encode_window`
   gets split into chunked submissions — contingency, decided by measurement.
4. Speed reported with `NT_DEBUG=1`: mel, PEE encode ms, LLM prefill tok/s, decode tok/s, MTP
   acceptance, RTFx at 10 s and 25.7 s; generic vs XMX A/B, keep the faster default.

## Open

- None blocking; XMX layout formula and the attention variant's speed are settled by measurement
  in stage 2.
