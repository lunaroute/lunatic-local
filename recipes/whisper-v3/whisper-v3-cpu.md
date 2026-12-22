# Whisper Large v3 & Large v3 Turbo on x86_64 CPU

Pure-Rust CPU inference for `openai/whisper-large-v3` and `openai/whisper-large-v3-turbo`
(`whisper`, plus other Hugging Face Whisper checkpoints such as tiny/base/small/medium) with no
GPU, no external runtime and no Python. Runtime dispatch picks AVX-512 (`avx512f/bw/dq/vl` +
F16C, plus 512-bit AVX-512 VNNI when `avx512_vnni` is present) on Zen 4/5 and Intel AVX-512
CPUs, AVX2/FMA/F16C (+ AVX-VNNI / AVX-VNNI-INT8) on Zen 1–3 and Haswell+, or a portable scalar
fallback. All packed weight formats (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`) and existing
presets (`hybrid`, `<enc>:<dec>`) work, with greedy decoding, greedy translation
(`--task translate`, Large v3 non-Turbo only), `AsrStream` streaming, >30 s chunking and the
existing OpenAI HTTP ASR server.

The engine (`crates/model/src/whisper_cpu.rs`, `WhisperCpu`) reuses the exact Whisper log-mel
frontend (`WhisperMelFrontend`), GPT-2 byte-level BPE tokenizer, quantizers and the CPU ASR
kernels/worker pool from `cohere_asr_cpu`. Key CPU kernels:
- **512-bit AVX-512 VNNI 4-row × 64-frame `Q4_1` and `Q8_0` encoder GEMMs** (`gemm_int_avx512`,
  `gemm_q8_prepacked_avx512`, row-outer tile walk + 4-group weight reuse across 64 frames +
  in-register `4×16` AVX-512 output transpose + precomputed `(w ^ 0x80)` unsigned bias
  subtraction for `Q8_0`), auto-enabled on `LUNATIC_ASR_VNNI=auto` for standard Large v3 / Turbo
  `Q4_1` and `Q8_0` encoders (`LUNATIC_ASR_VNNI=decoder` preserves f32 GEMMs).
- **Pre-packed `Q8_0` AVX-512 VNNI cross-KV projection + FP16 cross-KV cache** (`gemm_shared_x`,
  `build_cross_cache_f16`): packs `enc_out` into int8 `Frames512` once across all 32 decoder
  layers and stores `cross_k` / `cross_v` in IEEE FP16 (`vcvtps2ph` at build, `vcvtph2ps` in
  `attn_head_f16kv_d64_avx512`), halving per-step cross-attention DRAM reads from 492 → 246 MB/tok
  at `T=1500`.
- **Single-pass block-16 AVX-512 online FlashAttention (`dh=64`)** for both 4-query encoder
  self-attention (`attention_range_avx512`) and single-query decoder attention
  (`attn_head_f16kv_d64_avx512` / `attn_head_avx512`): zero heap allocation for `T=1500`, fused
  K+V sweep in 16-key tiles, and head-outer QKV / cross-KV packing.
- **Vectorized AVX-512 / AVX2 tanh-GELU and fused residual+bias+LayerNorm.**
- **Batched 4-token decoder prompt prefill** (`gemv_batch` + batched cross-attention, evaluating
  `lm_head` only on the final prompt token) plus **lock-free pool dispatch & dynamic
  work-stealing** across all encoder/decoder ops for asymmetric Zen 5 + Zen 5c / P+E cores.

## Build & run

```bash
cargo build --release --no-default-features --features cpu --bin lunatic-local --bin perf_whisper

MODEL=/path/to/whisper-large-v3
./lunatic-local transcribe "$MODEL" audio.wav --lang en --device cpu --quant q4_1
./lunatic-local transcribe "$MODEL" audio.wav --lang de --task translate --device cpu --quant hybrid
./lunatic-local transcribe "$MODEL" --stdin-jsonl --device cpu --quant q4_1
./lunatic-local serve "$MODEL" --host 127.0.0.1 --port 8080 --device cpu --quant q4_1
./perf_whisper --model "$MODEL" --wav jfk.wav --lang en --quant q4_1 --device cpu --runs 5 --warmup 2
```

The CPU backend is always compiled into `lunatic-asr`. `--device cpu` selects it explicitly; when
no ASR-capable GPU exists, `AsrEngine::load(..., None)` / omitted `--device` automatically falls
back to CPU for standard Whisper geometries (`head_dim=64`, `vocab_size` 51865/51866,
`max_source_positions=1500`); other Whisper checkpoints still load with explicit `--device cpu`.
`lunatic-local probe --type asr` reports RAM-budgeted `x86-cpu` rows and
`lunatic-local catalog --hardware x86-cpu --type asr` lists the seven CPU presets for both
Large v3 and Large v3 Turbo.

Environment overrides:
- `WHISPER_DYNAMIC=1` — trim trailing silence to a multiple of 64 encoder frames instead of the
  classic 1500-frame / 30 s window. ~2.3–2.8× faster on short clips; may change punctuation or
  casing on borderline audio (outputs still match the GPU engine with `WHISPER_DYNAMIC=1`).
  Default is off, matching the GPU engine's 1500-frame window for exact OpenAI/HF parity.
- `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` — force a kernel path (unavailable path errors at
  load).
- `LUNATIC_ASR_THREADS=<N>` — worker count. Default: physical cores (12 on the Strix Point host
  below; 24 SMT threads is slower on the decoder GEMV).
- `LUNATIC_ASR_ACT_Q8=0|1|auto` — int8-activation decoder GEMV (on by default on AVX2/AVX-512).
- `LUNATIC_ASR_VNNI=auto|0|1|decoder|avx2` — `auto` enables AVX-512 VNNI / AVX-VNNI decoder dots,
  pre-packed `Q8_0` cross-KV projection, and `Q4_1` / `Q8_0` int8 encoder GEMMs on standard
  Large v3 / Turbo geometries; `decoder` keeps floating-point encoder GEMMs; `1` forces int8
  `Q4_1` / `Q8_0` encoder GEMMs on smaller Whisper checkpoints too; `0` disables VNNI.
- `LUNATIC_ASR_CACHE=0` / `LUNATIC_ASR_CACHE_DIR=<dir>` — disable/relocate the packed cache.

The packed-weight cache is `.lunatic-whisper-cpu-<enc>-<dec>.asrc` next to the checkpoint
(separate from the GPU `whisper-*` cache). Keep it: warm loads are ~0.18–0.68 s once cached.

## AMD Ryzen AI 9 HX 370 (Strix Point, 12C/24T: 4× Zen 5 + 8× Zen 5c, AVX-512 VNNI, 60 GiB RAM)

Release build, warm cache, default 12 workers (`LUNATIC_ASR_VNNI=auto`), `jfk.wav` (11.00 s,
176,000 samples), medians of 5 runs via `perf_whisper --warmup 1 --runs 5`. Default 1500-frame
window:

| Model | Quant | Total (enc / dec) | RTFx | dec tok/s | Packed weights |
|---|---|---:|---:|---:|---:|
| Large v3 (32L+32L) | `q4_1` | **1685.8 ms** (1358.4 / 323.8) | **6.5×** | **77.2** | 1110 MiB |
| Large v3 | `q8_0` | **1747.7 ms** (1321.0 / 423.0) | **6.3×** | **59.1** | 1706 MiB |
| Large v3 | `hybrid` (F16 enc / Q8_0 dec) | 2863.5 ms (2436.3 / 423.4) | 3.8× | 59.1 | 2268 MiB |
| Large v3 | `f16` | 3354.6 ms (2638.3 / 712.8) | 3.3× | 35.1 | 2951 MiB |
| v3 Turbo (32L+4L) | `q4_1` | **1262.0 ms** (1202.6 / 55.8) | **8.7×** | **466.0** | 631 MiB |
| v3 Turbo | `q8_0` | **1298.2 ms** (1216.6 / 77.8) | **8.5×** | 334.3 | 959 MiB |
| v3 Turbo | `hybrid` | 2426.3 ms (2347.3 / 75.0) | 4.5× | 346.5 | 1522 MiB |
| v3 Turbo | `f16` | 2505.4 ms (2360.5 / 141.5) | 4.4× | 183.7 | 1548 MiB |

With `WHISPER_DYNAMIC=1` (640 encoder frames for this clip):

| Model | Quant | Total (enc / dec) | RTFx | dec tok/s |
|---|---|---:|---:|---:|
| Large v3 | `q4_1` | **725.1 ms** (451.5 / 271.8) | **15.2×** | **92.0** |
| Large v3 | `q8_0` | **803.8 ms** (433.1 / 368.9) | **13.7×** | 67.8 |
| Large v3 | `hybrid` | 1260.0 ms (890.0 / 368.1) | 8.7× | 67.9 |
| v3 Turbo | `q4_1` | **461.2 ms** (412.9 / 46.4) | **23.8×** | **538.9** |
| v3 Turbo | `q8_0` | **466.6 ms** (395.9 / 68.8) | **23.6×** | 377.8 |
| v3 Turbo | `hybrid` | 927.9 ms (857.4 / 68.7) | 11.9× | 378.3 |

### Roofline vs physical silicon limits on Strix Point

- **Decoder (`M=1`, DRAM bandwidth bound):** each Large v3 `q4_1` decode step streams **500 MB** of
  packed decoder + `lm_head` weights plus **246 MB** (`T=1500`) / **105 MB** (`T=640`) of FP16
  cross-attention K/V — **19.9 GB** (`T=1500`) / **16.0 GB** (`T=640`) across 1 batched prompt
  prefill + 25 generation steps. At `323.8 ms` (`T=1500`) / `271.8 ms` (`T=640`), sustained
  effective DRAM read bandwidth including 231 layer barriers per token is **~62–65 GB/s** out of
  Strix Point's **~85–90 GB/s** dual-channel LPDDR5x-7500 CPU ceiling (**~73–76% of raw DRAM peak**).
- **Encoder (`T=1500` / `T=640`, compute + L2/L3 bound):** 1.11 TMACs of VNNI GEMM + 389 GFLOPs of
  FP32 FlashAttention across 4× Zen 5 (~4.35 GHz) + 8× Zen 5c (~3.32 GHz). With Q4 nibble unpack,
  per-32-weight FP16 scale/min FMA, and `exp` polynomial evaluation, both GEMM and FlashAttention
  run at **~45–55% of theoretical dual-pipe 512-bit issue peak**.

### Alignment with the Vulkan GPU engine

Same machine (`Radeon 890M`, RADV), same checkpoints, same quant:

- `jfk.wav` (11 s): Large v3 and Large v3 Turbo across `q4_1`, `q8_0`, `f16`, `hybrid` — exact
  token-for-token transcript parity (both default 1500-frame and `WHISPER_DYNAMIC=1`).
- 44 s chunked audio (4× concatenated JFK, 2 chunks): Large v3 `hybrid` and `q4_1` — exact parity.
- 28-clip, 14-language FLEURS validation set (default `LUNATIC_ASR_VNNI=auto` vs Vulkan):
  Large v3 `q4_1` matched **28/28** clips verbatim (**2.13× faster** than f32 baseline over the
  full 28-clip batch: 127.4 s → 59.8 s); Large v3 `q8_0` matched **27/28**; Large v3 Turbo `q4_1`
  matched **26/28** (**2.37× faster**: 89.6 s → 37.7 s).
- For reference on the same host, the Vulkan engine runs Large v3 `hybrid` JFK in 1126 ms
  (9.8× RT) and Turbo `q4_1` in 429 ms (25.7× RT) — Turbo `q4_1` dynamic on CPU (`461 ms`,
  `23.8× RT`) is now within **7%** of the RDNA 3.5 iGPU!

### Validate it locally

```bash
# Download once (outside git)
for f in config.json tokenizer.json model.safetensors; do
  mkdir -p /tmp/whisper-large-v3
  curl -sSL -o /tmp/whisper-large-v3/$f \
    https://huggingface.co/openai/whisper-large-v3/resolve/main/$f
done
curl -sSL -o /tmp/jfk.wav https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav

# CPU transcript must be: "And so my fellow Americans, ask not what your country can do for
# you, ask what you can do for your country."
./lunatic-local transcribe /tmp/whisper-large-v3 /tmp/jfk.wav --lang en --device cpu --quant q4_1

# CPU vs GPU parity (when a GPU is present)
./lunatic-local transcribe /tmp/whisper-large-v3 /tmp/jfk.wav --lang en --quant q4_1

# Unit tests (tiny synthetic checkpoints) and live ignored test
cargo test -p model --no-default-features --lib whisper_cpu
cargo test -p lunatic-asr --no-default-features
ASR_MODELS=/tmp ASR_JFK=/tmp/jfk.wav cargo test -p lunatic-asr --no-default-features \
  --test cpu_live -- --ignored --nocapture
```
