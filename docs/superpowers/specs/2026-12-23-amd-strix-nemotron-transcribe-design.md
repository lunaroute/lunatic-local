# Nemotron 3.5 Transcribe 30B-A4B on AMD RDNA 3.5 (Strix) — Design (2026-12-23)

## Intent

Run `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (63-layer Parallel Expert Encoder + 52-layer `nemotron_h_moe` hybrid LLM) on AMD Strix Point / Strix Halo (RDNA 3/3.5 Wave32 WMMA, RADV Vulkan), loading NVIDIA's official `Encoder-F16` + `IQ4_NL` GGUF pair. Expose it through `lunatic-local transcribe`, JSONL `serve`/HTTP `/v1/audio/transcriptions` and `/v1/audio/translations`, `catalog`/`probe` and `perf_nemotron_transcribe`, with long-form audio up to the model's context and exact greedy parity against the non-MTP path.

## Approaches

Reuse the existing Vulkan Rust model graphs and interfaces: `NemotronHGpu` for the 52-layer LLM, the shared `Nemotron35MelFrontend`, the diarizer's Wave32 ops for the 31-layer speaker branch, and `qwen4_mm` for PEE GEMMs. Add only what the audio encoder, splice prefill and speculative decode need on RDNA. Validate every new op against CPU references, validate full PEE output against an independent CPU PyTorch reference, and keep MTP verification lossless against the BF16 trunk head.

## Decisions

- **Device gate:** accept AMD when `gpu.supports_asr()` and `coopmat.f16_m == 16` (RDNA Wave32 16×16×16 WMMA). Intel XMX (`8×16×16`) and Metal keep refusing `nemotron_h_moe_transcribe`; CUDA keeps its existing zero-`cuBLAS` engine.
- **PEE encoder (`nemotron_transcribe_gpu.rs` + `nemotron_pee.rs`):**
  - 32L ASR transformer (`d=1280, H=10, Dh=128, ff=5120, QK-norm, partial NeoX RoPE`) + 31L diarizer (`d=512, H=8, Dh=64`) + k=3 sub-pixel upsampler + speaker fusion + `1280→2688` projector.
  - F16 GEMMs use `qwen4_mm` compiled with `-DRDNA3_WMMA=1 -DDIAR_F16_RNE=1`: the RNE epilogue rounds F16 outputs with `float16_t` instead of RADV's truncating `packHalf2x16`, matching CUDA/torch.
  - ASR attention is `pee_attn_d128.comp` (Wave32 WMMA bidirectional FlashAttention, `Dh=128`, 32 queries/workgroup). QKV split + per-head Q/K LayerNorm + RoPE, speaker fusion and F16+bias→F32 live in `nemotron_pee_ops.comp`; the diarizer branch reuses `DIAR_OP_QKV_ROPE_SPLIT`, `DIAR_OP_BIAS_ACT_F16`, `DIAR_OP_BIAS_GELU_ERF_F16` and `diar_attn_wmma`. `whisper_ops` provides LayerNorm and im2col.
  - All 63 layers + head are recorded into a cached `RecordedCmd` per `t_mel` (up to 8 shapes). Long-form audio uses the reference 500-frame core + 50-frame left/right context sliding windows (`PEE_MAX_WIN_FRAMES = 640`).
- **LLM splice:** `NemotronHGpu::prefill_embeddings` runs the trunk on raw F32 embeddings spliced between prefix and suffix token embeddings, and optionally prefills the MTP KV cache from the shifted prompt embeddings (including audio rows) via `run_mtp_kv_prefill_chunk`.
- **Inline MTP speculative decode:** load the LLM GGUF's inline `blk.52.nextn.*` block, build a compact Q4_0 full-vocabulary draft head (~198 MiB), and run up to 3 drafts per round (`m_max - 1` on the 4-bank engine). `greedy_decode_from_prefill` verifies `[cur, drafts…]` in one `M ≤ 4` trunk pass against exact BF16 trunk logits (`step_m_verify`), advances the Mamba-2 ring bank by the accepted count, and falls back to plain `step_argmax` when MTP is disabled or no drafts remain. Outputs are byte-identical to `NEMOTRON_MTP=0`.
  - Knobs: `NEMOTRON_MTP=0` disables the inline MTP block at load; `NEMOTRON_MTP_DRAFT=1..3`; `NEMOTRON_MTP_VOCAB=N` (default full compact head, `0` = full-precision draft head; `NEMOTRON_MTP_KV=0` diagnostic prompt-KV skip).
- **Prefill tuning (RDNA):**
  - Dense/shared/Mamba/attention prefill GEMMs use `128×128` RDNA WMMA tiles instead of `64×64`, halving non-routed weight passes for short prompts.
  - Grouped MoE prefill (`nemotron_h_moe_mm.comp`) splits each expert's 32-token tile across two 16-column WMMA subgroups; when `cnt ≤ 16` the second subgroup skips its WMMA loop while still participating in weight loading and barriers (epilogue writes already masked). Most experts on short prompts average ~9 tokens.
  - Linux Vulkan prefills above 256 tokens are split into 64-dispatch `record_chain` submissions to stay below amdgpu's default 2 s compute lockup timeout (and Intel Xe's 5 s timeout).
- **Per-request reset:** `NemotronHGpu::reset_state` issues a device-side `Item::Fill` over Mamba bank 0 only (~1.6 ms instead of ~16 ms allocating/uploading ~193 MiB of host zeros for all four banks). Reset sets `cur_bank = 0`; prefill starts from bank 0 and every multi-token verify writes each ring bank before a later round can read it.
- **Discovery and surfaces:** `catalog`/`probe` advertise `nemotron-3.5-transcribe-30b-a4b` (`IQ4_NL` preset with the F16 PEE encoder) on `amd-rdna-apu`/`amd-rdna-dgpu` alongside CUDA targets; `perf_nemotron_transcribe` gains a Vulkan path with MTP stats; `/v1/audio/translations` works for this model (DE→EN verified).
- **Other docs:** [AMD RDNA 3.5 recipe](../../../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md), [PEE CPU reference](../../../tools/transcribe_reference/run_pee_reference.py), benchmark tables and rejected experiments in [docs/BENCHMARKS.md](../../BENCHMARKS.md).
- **Non-goals:** CPU transcription for the 30B model, Intel XMX / Apple Metal PEE backends, DFlash-2 drafting on Vulkan, `--diarizer` attachment for this model, and live streaming.

## Verification

- **Op tests (`nemotron_pee_ops`, 6/6):** QKV split + QK LayerNorm + RoPE, Dh=128 WMMA FlashAttention, speaker fusion, F16+bias→F32, reordered sub-pixel upsampler, RNE F16 GEMM.
- **Independent PEE reference:** `tools/transcribe_reference/run_pee_reference.py` (CPU PyTorch, same F16 storage points) matched the Vulkan PEE output on a 9.96 s clip at cosine `0.9999994` (frame-min `0.999995`, max abs `0.0044`, mean abs `2.8e-4`); its mel matched the Rust frontend bit-for-bit.
- **Live tests (`nemotron_transcribe_live`, 1/1):** EN/DE transcription, DE→EN translation, 82 s long-form prefill regression, empty audio. CLI and HTTP server verified (`/v1/audio/transcriptions` and `/v1/audio/translations`).
- **Exactness:** all 28 FLEURS transcripts and anchor/translation/82 s/240 s outputs are byte-identical between inline MTP and `NEMOTRON_MTP=0`.
- **Measured (Radeon 890M, Ryzen AI 9 HX 370, 60.43 GiB UMA):** final medians (`--warmup 1 --runs 5`) are 10.02 s EN `1.111 s` (`9.0×`), 25.68 s EN `2.007 s` (`12.8×`), 10.02 s DE `1.335 s` (`7.5×`), 10.02 s DE→EN `1.054 s` (`9.5×`), and 28 FLEURS clips (`488.4 s`, 14 languages) `51.12 s` sum (`9.6×` pooled); 240 s long-form `6.03 s` (`39.8×`). See [docs/BENCHMARKS.md](../../BENCHMARKS.md) and the recipe for per-stage timings and rejected experiments.
