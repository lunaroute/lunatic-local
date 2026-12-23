# NVIDIA Nemotron 3.5 Transcribe 30B-A4B on AMD RDNA 3.5 (`Radeon 890M`, Vulkan Wave32 WMMA)

Native Linux Vulkan single-device (`device 0`) Speech-LLM inference for **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** on AMD RDNA 3/3.5 (`16×16×16` FP16 cooperative matrix, Wave32): a 63-layer Parallel Expert Encoder (`32L` ASR Transformer + `31L` Diarizer + sub-pixel speaker head + fusion + projector) feeding a 52-layer `nemotron_h_moe` hybrid LLM (`23` Mamba-2 + `23` 128-expert top-6 `ReLU²` MoE + `6` NoPE GQA attention).

Loads NVIDIA's official GGUF pair directly:

- `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf` (`pee` architecture; F16 PEE weights + F32 norms, biases, `preprocessor.fb` mel filterbank)
- `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf` (`nemotron_h_moe` 52-layer LLM; its inline MTP block is present in the file and disabled by this engine)

Weights occupy about **`19.9 GiB`** (about `1.6 GiB` F16 PEE + `18.2 GiB` IQ4_NL LLM). On a Ryzen AI 9 HX 370 with Radeon 890M (`gfx1150`, 16 CUs, 60.43 GiB UMA, `52.43 GiB` TTM limit) it fits comfortably in unified memory. Warm load is about `5–6 s` after the one-time `.qsc` sidecar build beside the LLM GGUF (about `84 s` for the first build on this host). Check `./lunatic-local probe --type asr` and `./lunatic-local info <model> --ctx 8192`.

## Architecture & AMD Vulkan kernels

- **Mel frontend:** the shared pure-Rust `Nemotron35MelFrontend` (`nemotron_transcribe.rs`): `0.97` pre-emphasis, centered padding (`256`), periodic Hann window (`400`), FP64 radix-2 `512`-point FFT, mel filterbank `preprocessor.fb`, `ln(mel + 2^-24)`, and per-feature unbiased z-score normalization for the ASR branch alongside raw log-mel for the diarizer branch.
- **Parallel Expert Encoder (`PeeGpu`, `crates/model/src/nemotron_transcribe_gpu.rs`):**
  - **32L ASR branch** (`d=1280, H=10, Dh=128, ff=5120, rotary_dims=64` NeoX partial RoPE, per-head QK LayerNorm, exact erf-GELU formula) and **31L diarizer branch** (`d=512, H=8, Dh=64, ff=2048, rotary_dims=64`).
  - **F16 GEMMs:** `qwen4_mm.comp` compiled with `-DRDNA3_WMMA=1 -DDIAR_F16_RNE=1` (`f16_rne_wmma`), `64×128` tiles, grid swapped so token tiles run on `x`. The RNE epilogue rounds each F16 output to nearest even (`float16_t`) instead of RADV's truncating `packHalf2x16`, matching CUDA `__float2half` / PyTorch reference semantics.
  - **ASR attention:** `pee_attn_d128.comp` — Wave32 `16×16×16` WMMA bidirectional FlashAttention (`Dh=128`, two 32-lane waves per workgroup, 32 queries/workgroup, hoisted query tiles, skipped accumulator rescale when the softmax peak is unchanged).
  - **QKV + QK-Norm + RoPE:** `nemotron_pee_ops.comp` OP 0 (`grid (T,H)`, one workgroup per head; per-head Q/K LayerNorm over `Dh=128` + half-split RoPE from a precomputed table). The diarizer branch reuses `DIAR_OP_QKV_ROPE_SPLIT`.
  - **LayerNorm / GELU / bias / residual:** `WHISP_OP_ENC_LAYERNORM_F16` (F32 residual add + bias then LN → F16) and `DIAR_OP_BIAS_ACT_F16` / `DIAR_OP_BIAS_GELU_ERF_F16` (in place).
  - **Speaker head and fusion:** `encoder_proj` (`512 → 192`), `WHISP_OP_IM2COL_F16` zero-padded `k=3` windows, reordered `subpixel_upsample` `Conv1d(192 → 1536, k=3)` (`reorder_conv1d_k3_f16`) + bias + ReLU, `first_hidden_to_hidden` (`192 → 192`) + bias + ReLU, `single_hidden_to_spks` (`192 → 8`), `nemotron_pee_ops.comp` OP 1 (8-frame sigmoid pool, threshold, `LN(8)`, `LN(1280)`, `diar_kernel` injection, in place), `fusion.proj` (`1280 → 2688`) and OP 2 (F16 + bias → F32).
  - All 63 PEE layers + head are recorded into a cached `RecordedCmd` keyed by `t_mel` (up to 8 shapes cached; a 10 s clip encodes in about `80 ms`, a 25 s clip in about `97 ms`). Long-form audio (`> 40 s`) uses the reference sliding window (`500` core encoder frames plus `50` frames of left and right context, `PEE_MAX_WIN_FRAMES = 640`).
- **52-layer LLM (`NemotronHGpu`, `crates/model/src/nemotron_h_gpu.rs`):** reuses the existing Linux Vulkan/Metal `nemotron_h_moe` engine (`NemotronHGpu`) — no CUDA or `cuBLAS` dependency. Audio embeddings replace the `<|audio|>` placeholder in the SALM chat prompt through a new `prefill_embeddings` entry point (raw F32 hidden rows spliced between token embeddings), then greedy decode calls the existing recorded `M=1` `cmd_m` graph per token (`step_argmax`).
- **Long-prefill watchdog split:** `amdgpu`'s default compute lockup timeout is `2000 ms` (`lockup_timeout` module parameter). On this iGPU a 1008-token LLM prefill takes `1.99 s` in one submission and longer prompts exceed the timeout (kernel logs `ring comp_1.2.1 timeout`). `run_pf_graph` now splits Linux Vulkan prefills above `256` tokens into `record_chain` submissions (`64` dispatches per batch, scaled down to `16–64` for larger token counts) for both AMD (0x1002) and Intel (0x8086). `1071`-token, `1196`-token and `1571`-token prefills now complete with identical transcripts to the pre-fix path; the host round trips add negligible overhead (`1071` tokens: `2.09 s`, `513 tok/s`).

## Measured benchmarks on AMD Ryzen AI 9 HX 370 / Radeon 890M

Radeon 890M (`gfx1150`, 16 CUs, 2 MiB L2, 60.43 GiB UMA, `52.43 GiB` TTM limit, Mesa RADV `STRIX1` Vulkan `1.4.363`), built `--release --locked` (default Vulkan feature). FLEURS test clips from `models/cohere-transcribe-2.0-nano/tests/audio/`, `perf_nemotron_transcribe --lang en --runs 5 --warmup 1`; medians exclude model loading and WAV decode. `NT_DEBUG=1` prints the per-stage prefill/decode split (`NT_PROFILE`).

| Workload (`IQ4_NL` LLM + `F16` PEE) | Mel | PEE enc | LLM prefill | LLM decode | Total / RTFx |
|---|---:|---:|---:|---:|---:|
| `10.02 s` EN transcribe (`en_us-1671`) | `6.7 ms` | `78.4 ms` (`126f`) | `623 ms` (`196 tok`, `315 tok/s`) | `1.17 s` (`27 tok`, `23.1 tok/s`) | **`1.880 s`** (**`5.3×`**) |
| `25.68 s` EN transcribe (`en_us-1852`) | `15.2 ms` | `97.4 ms` (`322f`) | `897 ms` (`392 tok`, `437 tok/s`) | `2.17 s` (`51 tok`, `23.5 tok/s`) | **`3.196 s`** (**`8.0×`**) |
| `10.02 s` DE transcribe (`de_de-1756`) | `7.8 ms` | `80.0 ms` (`126f`) | `640 ms` (`196 tok`, `306 tok/s`) | `1.47 s` (`34 tok`, `23.2 tok/s`) | **`2.183 s`** (**`4.6×`**) |
| `10.02 s` DE → EN translate (`--task translate`) | `6.9 ms` | `79.5 ms` (`126f`) | `557 ms` (`149 tok`, `268 tok/s`) | `0.96 s` (`22 tok`, `22.9 tok/s`) | **`1.583 s`** (**`6.3×`**) |
| All 28 FLEURS clips (`488.4 s`, 14 languages, one process) | — | — | — | — | **`85.61 s`** sum (**`5.7×`** pooled) |

Anchor transcripts (greedy, default SALM prompt):

- `10.02 s` EN: "Congress began funding the obscenity initiative in fiscal two thousand five and specified that the FBI must devote ten agents to adult pornography."
- `25.68 s` EN: "Appropriate use of blogs can empower students to become more analytical and critical. Through actively responding to internet materials, students can define their positions in the context of others' writing as well outline with their perspectives on particular issues. Proactive two thousand and two."
- `10.02 s` DE: "Am späten Sonntag kündigte der Präsident der Vereinigten Staaten Donald Trump in einer durch den Pressesekretär verlesenen Erklärung an, dass die US-Truppen Syrien verlassen würden."
- `10.02 s` DE → EN: "Late Sunday, US President Donald Trump announced in a statement read by the press secretary that US troops would leave Syria."

The default NeMo-Speech SALM prompt asks to "preserve numbers"; this model renders them as words ("two thousand five") with that prompt. Passing the model-card verbatim prompt (`Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. Formatting: punctuation and capitalization. Output: transcript only.`) produces the same style on these anchors; ask for "Write numbers in their standard written form" if digits are required.

**Long-form check:** `80 s`, `90 s` and `116 s` excerpts of the local diarization reference clip (`en2002b`, mixed FLEURS speech) exercise multiple PEE context windows (`550/600/500` frames) and long LLM prefills (`1071`, `1196`, `1571` tokens). They complete without GPU resets after the prefill submission split; `1571`-token prefill measured `3.03 s` (`519 tok/s`). A `240 s` repetition (`3001` encoder frames, six PEE windows, `3071`-token prompt split across two `prefill_embeddings` chunks of `2048 + 1023`) completed in `7.61 s` total (PEE `1.07 s`, LLM prefill `6.11 s` / `502 tok/s`, 8 decode tokens).

**Parity & validation:**

- `cargo test --release --locked -p model --features vulkan --test nemotron_pee_ops -- --test-threads=1`: **6/6** pass (QKV split + QK LayerNorm + RoPE, Dh=128 WMMA FlashAttention, speaker fusion, F16+bias→F32, reordered sub-pixel upsampler, RNE F16 GEMM).
- `NEMOTRON_TRANSCRIBE_DIR=<dir> NEMOTRON_TRANSCRIBE_AUDIO_EN=<en.wav> NEMOTRON_TRANSCRIBE_AUDIO_DE=<de.wav> cargo test --release --locked -p lunatic-asr --features vulkan --test nemotron_transcribe_live -- --nocapture`: **1/1** pass (EN transcription, DE transcription, DE→EN translation, empty audio).
- **Independent PEE reference:** [`tools/transcribe_reference/run_pee_reference.py`](../../tools/transcribe_reference/run_pee_reference.py) (CPU PyTorch implementation of the full 32L ASR + 31L diarizer + head + fusion pipeline, emulating the same F16 storage points with RNE) matched the Vulkan PEE output on `fr_fr-1765__row_000184.wav` (`9.96 s`, `125` encoder frames) at **cosine `0.9999994`** (minimum per-frame cosine `0.999995`, max abs diff `0.0044`, mean abs diff `2.8e-4` over `125 × 2688` embeddings). Its NeMo mel output matched the Rust `Nemotron35MelFrontend` bit-for-bit on that clip. Transcript differences on IQ4_NL therefore come from the quantized LLM / prompt style, not the audio encoder.
- CLI and HTTP `serve` both verified (`/v1/models` advertises `audio/transcriptions` and `audio/translations`; `/v1/audio/translations` translates DE speech to English).
- RNE vs truncating `packHalf2x16` in the F16 GEMM epilogue produced identical transcripts on the anchor clips; the RNE variant is kept to match CUDA/torch rounding.

## Quick Start

```bash
# Build release binaries (default Vulkan feature on Linux x86_64)
cargo build --release --locked --bin lunatic-local --bin perf_nemotron_transcribe

# Download the official GGUF pair (about 20 GB)
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf \
  --local-dir /path/to/nemotron-3.5-transcribe-30b-a4b

# Hardware fit (Radeon 890M / RDNA APU)
./target/release/lunatic-local probe --type asr

# CLI transcription and speech translation (directory or LLM .gguf path)
./target/release/lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b audio.wav --lang en
./target/release/lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b german.wav --lang en --task translate

# OpenAI-compatible HTTP server (/v1/audio/transcriptions and /v1/audio/translations)
./target/release/lunatic-local serve /path/to/nemotron-3.5-transcribe-30b-a4b --host 127.0.0.1 --port 8080
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F language=en
curl -fsS http://127.0.0.1:8080/v1/audio/translations \
  -F file=@german.wav -F language=en

# Warm benchmark (supports --prompt <TEXT>, --task, --lang, --wav-list, --max-tokens)
./target/release/perf_nemotron_transcribe \
  --model /path/to/nemotron-3.5-transcribe-30b-a4b \
  --wav audio.wav --lang en --runs 5 --warmup 1
```

Notes:

- The Vulkan engine supports the `F16` PEE encoder GGUF and an `IQ4_NL` LLM GGUF; `--quant` selects the PEE encoder format and defaults to `f16` (pass no `--quant`, or `--quant f16`). `--device 0` is the only Vulkan device.
- Keep `NEMOTRON35_MAX_CTX` at its default (`16384`) unless you need longer transcripts; the model's training context is `65536`. Raise `--max-tokens` (default `448` in the CLI/server, `512` in `perf_nemotron_transcribe`) for long recordings.
- `perf_nemotron_transcribe` prints `--dflash`/`--parity` support only on CUDA builds; the Vulkan path does not use DFlash.
- Speaker diarization (`--diarizer`) is not available for this model (`supports_translate: true`, estimated word timestamps).
