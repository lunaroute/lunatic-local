# Cohere Transcribe 2.0 Nano on x86_64 CPU

Pure-Rust CPU inference for `CohereLabs/cohere-transcribe-2.0-nano` (`cohere_asr_v2`) with no GPU, no external runtime, and no Python. Runtime dispatch picks AVX-512 (`avx512f/bw/dq/vl` + F16C) on Zen 4/5 and Intel AVX-512 CPUs, AVX2/FMA/F16C on Zen 1–3 and Haswell+, or a portable scalar fallback. All six weight formats (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`) and existing Cohere presets (`hybrid`, `<enc>:<dec>`) work, along with cross-attention DTW word timestamps, `AsrStream` streaming, and >30 s chunking.

## Build & run

```bash
cargo build --release --no-default-features --features cpu --bin lunatic-local --bin perf_cohere_asr

MODEL=/path/to/cohere-transcribe-2.0-nano
./lunatic-local transcribe "$MODEL" audio.wav --device cpu --quant q4_1 --lang en
./lunatic-local transcribe "$MODEL" --stdin-jsonl --device cpu --quant q4_1
./lunatic-local serve "$MODEL" --host 127.0.0.1 --port 8080 --device cpu --quant q4_1
./perf_cohere_asr --model "$MODEL" --wav jfk.wav --quant q4_1 --device cpu --runs 5 --warmup 2
```

The CPU backend is always compiled into `lunatic-asr`. `--device cpu` selects it explicitly; when no ASR-capable GPU exists, `AsrEngine::load(..., None)` / Omitted `--device` automatically falls back to CPU for Cohere Nano only. Structurally valid non-Nano checkpoints (e.g. Full) are accepted only with explicit `--device cpu` / `AsrEngine::load_cpu`. `lunatic-local probe --type asr` reports RAM-budgeted `x86-cpu` rows, and `lunatic-local catalog --hardware x86-cpu --type asr` lists the seven Nano CPU presets.

Environment overrides:
- `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` — force a kernel path (an unavailable path errors at load).
- `LUNATIC_ASR_THREADS=<N>` — worker threads (defaults to detected physical cores).
- `LUNATIC_ASR_CACHE=0` / `LUNATIC_ASR_CACHE_DIR=<dir>` — disable/relocate the cache.

The CPU packed-weight cache is `.lunatic-cohere-cpu-<enc>-<dec>.asrc` next to the checkpoint (separate from the GPU `cohere-*` cache); keep it for fast subsequent loads.

## Measured on AMD Ryzen Threadripper PRO 3945WX (Zen 2, 12C/24T, AVX2/FMA/F16C, no AVX-512)

Release build, warm medians, cache hit. JFK is 11.00 s (176,000 samples); long clip is 25.68 s (`tests/audio/en_us-1852__row_000300.wav`, 321 encoder frames).

| Quant | JFK total (enc / dec) | JFK RTFx | 25.68 s total (enc / dec) | 25.68 s RTFx | Load | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `q4_1` | 762.3 ms (655.6 / 103.2) | 14.4× | 2075.9 ms (1746.3 / 322.7) | 12.4× | 239 ms | 651 MiB |
| `hybrid` (F16 enc, Q8_0 dec) | 770.1 ms (676.0 / 90.9) | 14.3× | 2049.1 ms (1767.8 / 274.7) | 12.5× | 579 ms | 1.60 GiB |
| `q8_0` | 775.5 ms (678.9 / 93.4) | 14.2× | 2074.9 ms (1779.6 / 288.5) | 12.4× | 355 ms | 986 MiB |

Peak RSS was measured with `/usr/bin/time -v` including the load-time cache mapping/copy; packed weight sizes logged at load are 311.7 MiB (`q4_1`), 807.2 MiB (`hybrid`), and 490.8 MiB (`q8_0`). Runs were measured while the host carried ~5–8 load average from unrelated builds; an idle host is faster.

Validation against the official `CohereLabs/cohere-transcribe-2.0-nano` `tests/samples.json` (28 clips, 14 languages; reference transcripts = Hugging Face FP32 verbatim/clean):
- `f16` verbatim **28/28 exact**, clean **4/4 exact** (4-clip smoke), `timestamps_exact` 28/28, zero word-boundary violations.
- `q4_1` verbatim **21/28 exact** (22/28 normalized), clean **20/28 exact** (22/28 normalized), `timestamps_exact` 28/28 (quantization-level single-word differences).
- `hybrid` verbatim **10/10 exact** (10-clip spread), `q8_0` verbatim **10/10 exact**, `bf16` 2/2, `q5_0` 2/2, `q4_0` 1/2 (spread smoke), all `timestamps_exact`, zero bad timestamps.
- JFK live test transcript exact; streaming committed text exact (`tests/cpu_live.rs`).

## Validate on other machines (including AVX-512)

```bash
cargo test -p model --no-default-features
cargo test -p lunatic-asr --no-default-features
cargo test -p lunatic-local --no-default-features --features cpu

MODE=/path/to/cohere-transcribe-2.0-nano
ASR_MODELS=/path/to/models ASR_JFK=/path/to/jfk.wav \
  cargo test --release --no-default-features -p lunatic-asr --test cpu_live -- --ignored --nocapture

for simd in auto scalar avx2 avx512; do
  LUNATIC_ASR_SIMD=$simd ./target/release/perf_cohere_asr \
    --model "$MODE" --wav /path/to/jfk.wav --quant q4_1 --device cpu --runs 5 --warmup 2
done
```

On AVX-512 hosts the startup line should show `[avx512 , N threads]` for auto/avx512, and transcripts should match the AVX2/scalar paths (compare `n_tokens`/text/word times). Compare warm RTFx across `auto`, `avx2`, and `avx512`; `scalar` is retained for correctness checks. Report the CPU model, thread count, quant, timings, and any transcript mismatch.
