# NVIDIA Nemotron 3.5 Transcribe 30B-A4B on Apple Silicon (Metal 3/4 & M5 NAX)

> Also available on [AMD RDNA 3/3.5 Vulkan](nemotron-3.5-transcribe-rdna35.md) and [NVIDIA RTX 3090 CUDA](nemotron-3.5-transcribe-rtx3090.md).

Native Apple Silicon Metal (`MTL4` on macOS 26+ / `MTL3` on macOS 15, zero external dependencies) Speech-LLM inference for **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`**: a 63-layer Parallel Expert Encoder (`32L` ASR Transformer + `31L` Diarizer + sub-pixel speaker head + fusion + projector) feeding a 52-layer `nemotron_h_moe` hybrid LLM (`23` Mamba-2 + `23` 128-expert top-6 `ReLU²` MoE + `6` NoPE GQA attention + inline `blk.52.nextn.*` MTP).

Loads NVIDIA's official GGUF pair directly:

- `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf` (`pee` architecture; F16 PEE weights + F32 norms, biases, `preprocessor.fb` mel filterbank, ~`1.6 GiB`)
- `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf` (`nemotron_h_moe` 52-layer LLM + inline `blk.52.nextn.*` MTP block, ~`18.2 GiB`)

**Memory requirement (`32+ GiB` UMA):** the full resident pair takes ~`19.9 GiB` (`~20.9 GiB` with inline MTP + compact `Q4_0` full-vocabulary draft head; `NEMOTRON_MTP=0` disables MTP). On first load, `lunatic-local` builds a `16 KiB`-aligned `<llm>.qsc` sidecar beside the LLM GGUF for zero-copy UMA import (`newBufferWithBytesNoCopy`). `16–24 GiB` Macs cannot hold the resident 30B weights (`lunatic-local probe --type asr --all` marks it `Too large`); NVMe MoE expert streaming for `nemotron_h_moe` is not implemented yet.

---

## Metal Architecture & Optimizations

- **Mel frontend (`crates/model/src/nemotron_transcribe.rs`):** shared pure-Rust NeMo log-mel frontend (`0.97` pre-emphasis, centered `256` padding, periodic Hann `400`, FP64 radix-2 `512`-pt FFT, `preprocessor.fb`, unbiased z-score normalization for ASR + raw log-mel for diarizer).
- **63-Layer Parallel Expert Encoder (`PeeGpu`, `crates/model/src/nemotron_transcribe_gpu.rs`):**
  - `nemotron_pee_ops.metal`: 3 native Metal ops (`PEE_OP_QKV_NORM_ROPE` per-head Q/K LayerNorm + partial NeoX RoPE, `PEE_OP_FUSE_INPLACE_F16` 8-frame sigmoid pool + threshold + `LN(8)` + `LN(1280)` + `diar_kernel` injection, `PEE_OP_F16_BIAS_TO_F32`).
  - `pee_attn_d128.metal`: bidirectional `simdgroup_matrix` FlashAttention-2 (`Dh=128`, `BQ=32`, `BK=32`, `WG=128`, 20 KiB SLM, supporting arbitrary `L >= 1`, `a3` key caps, and `a2` output strides). The 31L diarizer branch reuses `WHISP_OP_ENC_ATTN_D64` (`64` queries/WG) and `nemotron3_diar_ops.metal`.
  - **Zero-SLM direct `device half × device half` F16 GEMMs (`qwen4_mm.metal`, `Q4_MM_F16`):** on Metal 4 (`macOS 26+`), `64×64` F16 GEMMs run `mpp::tensor_ops::matmul2d<64, 64, dynamic_extent, execution_simdgroups<4>>` directly over device memory with `0` staging SLM and `0` K-loop barriers (auto-dispatching to M5 NAX on `Apple10+`).
  - Long-form audio (`> 40 s`) uses the reference 500-frame core + 50-frame left/right context sliding windows (`PEE_MAX_WIN_FRAMES = 640`).
- **52-Layer Hybrid `nemotron_h_moe` LLM (`NemotronHGpu`, `crates/model/src/nemotron_h_gpu.rs`):**
  - Audio embeddings splice directly into the SALM prompt via `prefill_embeddings` (also priming MTP attention KV from shifted prompt embeddings), followed by lossless inline MTP speculative decoding (`greedy_decode_from_prefill`, up to 3 drafts verified in `M <= 4` against exact BF16 trunk logits; `NEMOTRON_MTP=0`, `NEMOTRON_MTP_DRAFT=1..3`, `NEMOTRON_MTP_VOCAB=N`).
  - **Grouped MoE prefill (`nemotron_h_moe_mm.metal` `USE_SG1_IQ4NL`):** Metal 4 SG1 `mpp::tensor_ops::matmul2d` using 128-bit `uint4` single-pass `IQ4_NL` loads + `half2 pair_tab[256]`, bank-conflict-free `STRIDE_H = 36`, `WG = 64` zero-threadgroup-barrier direct `device half` X for `moe_down` (`MODE = 1`), and `WG = 128` 1-barrier double-buffered X for `moe_up` (`MODE = 0`). Uses `{8, 16, 24, 32}` row buckets on M2–M4 and strictly `{8, 16, 32}` under `LUNATIC_HAS_NAX == 1` for M5 NAX compliance.
  - **`IQ4_NL` decode & `M <= 4` MTP verify:**
    - `gemv_id_misc.metal`: `IQ4_NL` (`SPEC_0 == 1u`) runs on the compact `9.0 KiB` pure-int8 K-tiled fast path (`dot_iq4nl_2l_s4`, 3 WGs/core on M4) with 2-row-per-simdgroup decode (`misc_two_rows`) for both dense and MoE projections.
    - `nemotron_h_gpu.rs` + `qwen4_mm.metal`: dense `IQ4_NL` projections at `M = 3..=8` (`rows >= 512`) route through `pipe_q4_mm_q8` (`64×8` `simdgroup_matrix` on M1–M4; `32×8`/`64×8` `matmul2d(16, 8, 64)` NAX on M5+) with a dedicated single-load `BK = 64` `IQ4_NL` unpack.
  - **Mamba-2 `N = 128` Metal fix (`nemotron_h_ops.metal`):** unconditional `threadgroup_barrier` after `sh_B`/`sh_C` writes in `NH_OP_MAMBA2_SSM_SCAN` (`ssm_d_state == 128`).

---

## Quick Start (32+ GiB Apple Silicon Mac)

```bash
# 1. Build with Metal support
cargo build --release --locked --features metal --bin lunatic-local --bin perf_nemotron_transcribe

# 2. Check hardware fit
./target/release/lunatic-local probe --type asr

# 3. Download NVIDIA's official GGUF pair
huggingface-cli download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf \
  --local-dir /path/to/nemotron-3.5-transcribe-30b-a4b

# 4. Transcribe or translate to English via CLI
./target/release/lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b audio.wav --lang en
./target/release/lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b german.wav --lang en --task translate

# 5. Serve OpenAI-compatible /v1/audio/transcriptions & /v1/audio/translations
./target/release/lunatic-local serve /path/to/nemotron-3.5-transcribe-30b-a4b --host 127.0.0.1 --port 8080

# 6. Benchmark on a 32+ GiB Mac (set NT_DEBUG=1 for per-stage breakdown)
./target/release/perf_nemotron_transcribe \
  --model /path/to/nemotron-3.5-transcribe-30b-a4b \
  --wav audio.wav --lang en --runs 5 --warmup 1
```

---

## Verification & Apple M4 Kernel Microbenchmarks

Real-checkpoint end-to-end Mac transcription throughput is **not yet measured** (the dev host is a 16 GiB Apple M4). All Metal kernels, PEE ops, full synthetic PEE graphs, and synthetic `d_state=128` LLM splice+MTP pipelines were verified on **Apple M4 (10-core GPU, 16 GiB UMA, macOS 26.6.2, Metal 4)** — including live M5 NAX shader compilation and parity via `LUNATIC_ENABLE_NAX=force` (physical M5 hardware throughput is unmeasured):

### Amortized GPU Kernel Microbenchmarks (Apple M4, exact 30B shapes)

Measured with `cargo test --release --locked --features metal -p model --test nemotron_transcribe_bench -- --ignored --nocapture` (batched back-to-back dispatches inside one `RecordedCmd` to exclude per-submit host round-trip):

| Stage / Kernel (exact 30B `IQ4_NL` + `F16` PEE shapes) | Initial Metal Port | Optimized Metal 4 | Speedup |
|---|---:|---:|---:|
| **LLM Grouped MoE Prefill `N=196` (10 s, 23L × 128E × cnt=9)** | `504.1 ms` | **`304.2 ms`** (`54 GB/s`) | **`1.66×`** |
| **LLM Grouped MoE Prefill `N=392` (25.7 s, 23L × 128E × cnt=18)** | `676.9 ms` | **`417.9 ms`** (`39.5 GB/s`) | **`1.62×`** |
| **LLM Dense `M=4` MTP Verify (23L `ssm_in/out + sh_up/down`)** | `31.8 ms/rnd` | **`13.3 ms/rnd`** (`mm_q8_64x8`) | **`2.39×`** |
| **LLM MoE `M=4` MTP Verify (23L `up + down`, 18 unique experts)** | `37.6 ms/rnd` | **`26.0 ms/rnd`** (`88–92 GB/s`) | **`1.45×`** |
| **LLM Non-LM-Head `M=4` MTP Verify Total** | `69.4 ms/rnd` | **`39.3 ms/rnd`** | **`1.77×`** |
| **LLM `BF16` LM Head (`131072×2688`, `M=1` / `M=4`)** | `6.56 / 6.58 ms` (`107 GB/s`) | `6.56 / 6.58 ms` | *(at M4 BW ceiling)* |
| **LLM `Mamba-2` SSD Chunk Prefill (23L, `N=196` / `N=392`)** | `23.7 / 43.3 ms` | `23.7 / 43.3 ms` | *(unchanged)* |
| **PEE 63L `F16` GEMMs (`T=126` = 10 s / `T=322` = 25.7 s)** | `71.3 / 165.4 ms` | **`66.0 / 162.9 ms`** | **`1.08× / 1.02×`** |
| **PEE 32L ASR Non-GEMM Ops (`attn_d128` + `qkv_rope` + `gelu`)** | `3.7 / 14.8 ms` | `3.7 / 14.8 ms` | — |

### Test Commands

```bash
# PEE Metal ops (7/7: QKV+norm+RoPE, Dh=128 FA2 + edge cases, fusion, upsample, RNE F16 GEMM + empty split_k)
cargo test --release --locked --features metal -p model --test nemotron_pee_ops -- --nocapture

# Full synthetic PEE pipeline (t_enc=9, sliding t_enc=37, wide t_enc=70 > 64) + d_state=128 LLM splice+MTP
cargo test --release --locked --features metal -p model --lib nemotron_transcribe_gpu -- --nocapture

# Nemotron-H MoE/MTP/BAT parity (including IQ4_NL N=19/53/105 & eval_logits_batch order invariance)
cargo test --release --locked --features metal -p model --test nemotron_h -- --nocapture

# Live M5 NAX shader path compilation & parity on Apple8/9 + macOS 26
LUNATIC_ENABLE_NAX=force cargo test --release --locked --features metal -p model --test nemotron_h --test nemotron_pee_ops

# Real-checkpoint live test on a 32+ GiB Mac
NEMOTRON_TRANSCRIBE_DIR=/path/to/nemotron-3.5-transcribe-30b-a4b \
NEMOTRON_TRANSCRIBE_AUDIO_EN=en.wav NEMOTRON_TRANSCRIBE_AUDIO_DE=de.wav \
cargo test --release --locked --features metal -p lunatic-asr --test nemotron_transcribe_live -- --nocapture
```
