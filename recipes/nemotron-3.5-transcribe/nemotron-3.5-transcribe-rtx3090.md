# NVIDIA Nemotron 3.5 Transcribe 30B-A4B on NVIDIA RTX 3090 (`sm_86`, Zero `cuBLAS`)

> Also available on [Apple Silicon Metal (32+ GiB UMA)](nemotron-3.5-transcribe-apple-silicon.md) and [AMD RDNA 3/3.5 Vulkan](nemotron-3.5-transcribe-rdna35.md).

Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) single-GPU (`TP=1`) Speech-LLM inference for **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** (`nemotron_h_moe` 52-layer Hybrid Mamba-2 + Un-gated `ReLU^2` MoE + NoPE GQA Attention LLM paired with the 63-layer Parallel Expert Encoder `pee`).

Loads NVIDIA's official GGUF pair (`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf` + `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf`) directly — fitting **both** the full `F16` 63-layer PEE audio encoder (32L ASR + 31L Diarizer + Speaker Fusion) **and** the entire 52-layer 30B-A4B `IQ4_NL` hybrid LLM inside **`19.84 GiB` VRAM** on a **single `1×` RTX 3090 (24 GiB)** with `5.8 s` warm load time and zero external `cuBLAS` / `cuDNN` dependencies.

---

## Architecture & `sm_86` Native CUDA Optimizations

- **Exact NeMo Mel Frontend (`crates/model/src/nemotron_transcribe.rs`):**
  - Loads `preprocessor.fb` `[257, 128]` directly from `Encoder-F16.gguf`, applies `0.97` pre-emphasis, centered zero-padding (`256`), periodic Hann window (`400`), multithreaded FP64 radix-2 `512`-point FFT (`8.4 ms` for 10s / `20.0 ms` for 25.7s), `ln(mel + 2^-24)`, and unbiased per-feature z-score normalization for ASR alongside raw log-mel for the Diarizer.
- **63-Layer Parallel Expert Encoder (`PEE`, `crates/cuda/cu/nemotron_h.cu` + `asr_ops.cu`):**
  - **32L ASR Transformer** (`d=1280, 10H, Dh=128, ff=5120, rotary_dims=64` NeoX partial RoPE, per-head LayerNorm `qk_norm`, exact `gelu_erf`): double-buffered `cp.async.cg` `HMMA.16816.F32.F16` GEMMs + register-only-softmax `Dh=128` Tensor-Core FlashAttention-2 (`nt_pee_enc_attn_d128`, **`7.7 µs/layer`**!).
  - **31L Diarizer Transformer** (`d=512, 8H, Dh=64, ff=2048, rotary_dims=64`) + `subpixel_upsample` `Conv1d(192->1536, k=3)` speaker head + mask-weighted 80 ms pooling + thresholded speaker-ASR fusion (`nt_pee_fuse_inplace_f16`) + `fusion.proj` (`1280 -> 2688`).
  - Encodes `10.02 s` audio (`126` frames) in **`8.27 ms` (`1,212×` RT)** and `25.68 s` audio (`322` frames) in **`16.62 ms` (`1,545×` RT)**; supports long-form recordings up to 1 hour via 40 s (`500` core + `50` left/right context) sliding windows.
- **52-Layer Hybrid `nemotron_h_moe` LLM (`23` Mamba-2 + `23` `ReLU^2` MoE + `6` NoPE Attention):**
  - **Register-Resident Mamba-2 SSM (`nt_mamba2_conv1d_silu`, `nt_mamba2_ssm_scan_f32`, `nt_mamba2_gnorm_to_bf16`):** 1 warp per `(head=64, p_dim=64)` keeps all `128` SSM state floats in 4 registers across prefill chunks (`4.96 µs/layer` in decode!) with fused `D`-skip, `SiLU(z)` gate, and grouped `8×512` RMSNorm.
  - **Un-gated `ReLU^2` MoE (`128` routed experts, `top_k=6`, sigmoid + `exp_probs_b` router, `routed_scaling_factor=2.5`, `inter=1856`, plus shared expert `inter=3712`):** single-matrix `nt_moe_up_relu2_iq4nl_{m1,batch}` (`STACK:0 LOCAL:0`) feeding directly into our existing `qsc_moe_w2_iq4nl_m1` (decode) and `284 TOPS` `qsc_moe_w2_iq4nl_imma32` (prefill) `.qsc` kernels.
  - **Zero-Quant-Overhead Inline `Q8_1_32` Fusion & Single-Pass Spliced Prefill:** fuses 32-element-scale `Q8_1` activation quantization directly into `nt_rmsnorm_f32_to_bf16`, `nt_mamba2_gnorm_to_bf16`, `nt_relu2_bf16`, and `nt_attn_nope_gqa_d128` (eliminating `>4,000` separate `qsc_quant_x_q8_1_16` launches per utterance!), splices `prefix + audio + suffix` into one single 52-layer prefill pass (`2,653–3,132 tok/s`), and captures the entire 52-layer `M=1` decode step + 2-stage exact BF16-rounded argmax (`nt_argmax_bf16_{s1,s2}`) into a single CUDA Graph (`GraphExec`, **`188 tok/s`** sustained decode!).

---

## Measured Benchmarks on `1×` NVIDIA RTX 3090 (`sm_86`, 24 GB GDDR6X, `TP=1`)

Measured live (`--warmup 1 --runs 5`, `IQ4_NL` LLM + `F16` PEE encoder = **`19.84 GiB` VRAM**, `5.8 s` load) on GPU 2 (`NVIDIA GeForce RTX 3090`, CUDA `13.5`) using official FLEURS test clips (`10.02 s` EN, `25.68 s` EN, `10.02 s` DE, and all 28 clips / 14 languages / `488.4 s` total audio):

| Workload (`1×` RTX 3090, `IQ4_NL` + `F16` PEE) | Mel | PEE Enc (63L) | LLM Prefill (52L) | LLM Decode (52L, Graphed) | **Total / RTFx** |
|---|---:|---:|---:|---:|---:|
| **`10.02 s` EN Transcribe** (`en_us-1671`) | `8.45 ms` | **`8.27 ms`** (`126f`) | **`73.9 ms`** (`2,653 t/s`) | **`144.0 ms`** (**`187.5 tok/s`**, 28 tok) | **`234.64 ms`** (**42.7×**) |
| **`25.68 s` EN Transcribe** (`en_us-1852`) | `20.49 ms` | **`16.62 ms`** (`322f`) | **`125.3 ms`** (`3,132 t/s`) | **`276.1 ms`** (**`188.4 tok/s`**, 53 tok) | **`439.12 ms`** (**58.5×**) |
| **`10.02 s` DE Transcribe** (`de_de-1756`) | `8.39 ms` | **`8.26 ms`** (`126f`) | **`74.7 ms`** (`2,625 t/s`) | **`180.3 ms`** (**`188.8 tok/s`**, 35 tok) | **`271.83 ms`** (**36.9×**) |
| **`10.02 s` DE -> EN Translate** (`--task translate`) | `8.50 ms` | **`8.28 ms`** (`126f`) | **`63.4 ms`** (`2,351 t/s`) | **`118.3 ms`** (**`186.1 tok/s`**, 23 tok) | **`199.59 ms`** (**50.2×**) |
| **All 28 FLEURS Clips (`488.4 s`, 14 Langs)** (`f16` PEE) | — | — | — | — | **`11.23 s`** (**43.5×** pooled) |
| **All 28 FLEURS Clips (`488.4 s`, 14 Langs)** (`q8_0` PEE, `19.21 GiB`) | — | — | — | — | **`11.19 s`** (**43.6×** pooled) |

- **Verification:** `100%` bit-identical greedy output between batched prefill (`chunk=512`) and step-by-step prefill (`chunk=1`), `cos = 0.999565` across all 52 layers, `7/7` `asr_cuda_parity` GPU tests pass, `0` `compute-sanitizer --tool memcheck` errors, `0` `compute-sanitizer --tool racecheck` hazards, and `STACK:0 LOCAL:0` on all 25 kernels in `nemotron_h.cubin`.
- **External `DFlash 2` Speculative Decoding (`1×` RTX 3090, `20.97 GiB` VRAM):** Pair with `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf` (`--dflash` or sibling auto-discovery) for **`58.0×–61.0×` RTFx** (`164.3–172.8 ms`, `exact=true`, `7.25–9.67 tok/rnd`) on `10.02 s` EN and **`77.7×` RTFx** (`330.4 ms`, `~333 tok/s` pure decode) on `25.68 s` EN. See [`recipes/dflash-rtx3090.md`](../dflash-rtx3090.md).

---

## Quick Start

```bash
# Build native zero-cuBLAS CUDA binaries (dual-arch sm_86 + sm_120a)
cargo build --release --no-default-features --features cuda -p lunatic-local \
  --bin lunatic-local --bin perf_nemotron_transcribe

# Download official NVIDIA GGUF pair (20.3 GB IQ4_NL LLM + 1.67 GB F16 PEE Encoder)
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf \
  --local-dir /path/to/nemotron-3.5-transcribe-30b-a4b

# CLI transcription & speech translation (auto-detected from dir or .gguf path)
./target/release/lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b audio.wav --lang en --device 0
./target/release/lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b german.wav --lang en --task translate --device 0

# OpenAI-compatible HTTP server (/v1/audio/transcriptions)
./target/release/lunatic-local serve /path/to/nemotron-3.5-transcribe-30b-a4b --device 0 --host 0.0.0.0 --port 8080

# Warm benchmark (also supports custom --prompt and --quant f16|q8_0 for the PEE encoder)
./target/release/perf_nemotron_transcribe \
  --model /path/to/nemotron-3.5-transcribe-30b-a4b --wav audio.wav --lang en --runs 5 --warmup 1 --device 0
```


## Verified on RTX 4090 (`sm_89`)

Same `IQ4_NL` + `F16` PEE pair (`19.84 GiB`, `20.97 GiB` with the `DFlash-2` `BF16` drafter), FLEURS clips, `--warmup 1 --runs 5`: plain `10.02 s` EN **178.12 ms** (`56.3×`), `25.68 s` EN **317.57 ms** (`80.9×`), `10.02 s` DE **210.06 ms** (`47.7×`), DE→EN **150.28 ms** (`66.7×`); with `DFlash-2`: **102.55 ms** (`97.7×`, `26/45` accepted, `9.67 tok/rnd`), **196.89 ms** (`130.4×`), **145.51 ms** (`68.9×`), **139.66 ms** (`71.7×`). All 28 FLEURS clips (`488.4 s`): `8.56 s` plain (`57.0×` pooled) and `5.72 s` with `DFlash-2` (`85.4×` pooled). `NT_DEBUG=1`: PEE encoder `5.24 ms`, LLM prefill `4,390 tok/s`, decode **214 tok/s** (RTX 3090: `2,653 tok/s` / `188 tok/s`). The NeMo log-mel now evaluates 4 frames per thread with f64 lane arrays (bit-identical; `17.9 → 2.4 ms` for `10.02 s`, `35 → 6.1 ms` for `25.68 s`) and caps at 16 threads. Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
