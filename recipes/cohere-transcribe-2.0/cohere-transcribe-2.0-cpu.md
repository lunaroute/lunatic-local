# Cohere Transcribe 2.0 (Nano and Full) on x86_64 CPU

Pure-Rust CPU inference for `CohereLabs/cohere-transcribe-2.0-nano` and `CohereLabs/cohere-transcribe-2.0` (`cohere_asr_v2`) with no GPU, no external runtime, and no Python. Runtime dispatch picks AVX-512 (`avx512f/bw/dq/vl` + F16C) on Zen 4/5 and Intel AVX-512 CPUs, AVX2/FMA/F16C on Zen 1–3 and Haswell+, or a portable scalar fallback. All six weight formats (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`) and existing Cohere presets (`hybrid`, `<enc>:<dec>`) work, along with cross-attention DTW word timestamps, `AsrStream` streaming, and >30 s chunking.

## Build & run

```bash
cargo build --release --no-default-features --features cpu --bin lunatic-local --bin perf_cohere_asr

MODEL=/path/to/cohere-transcribe-2.0-nano
./lunatic-local transcribe "$MODEL" audio.wav --device cpu --quant q4_1 --lang en
./lunatic-local transcribe "$MODEL" --stdin-jsonl --device cpu --quant q4_1
./lunatic-local serve "$MODEL" --host 127.0.0.1 --port 8080 --device cpu --quant q4_1
./perf_cohere_asr --model "$MODEL" --wav jfk.wav --quant q4_1 --device cpu --runs 5 --warmup 2
```

The CPU backend is always compiled into `lunatic-asr`. `--device cpu` selects it explicitly; when no ASR-capable GPU exists, `AsrEngine::load(..., None)` / omitted `--device` automatically falls back to CPU for Cohere Nano and Full (exact checkpoint dimensions are validated; other checkpoints and families are GPU-only). `lunatic-local probe --type asr` reports RAM-budgeted `x86-cpu` rows, and `lunatic-local catalog --hardware x86-cpu --type asr` lists the seven CPU presets (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`, `hybrid`) for both Nano and Full.

Environment overrides:
- `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` — force a kernel path (an unavailable path errors at load).
- `LUNATIC_ASR_THREADS=<N>` — explicit worker count. By default, use physical cores capped by available parallelism. On Linux hybrid CPUs exposing `cpu_atom`, if only some allowed CPUs have L3, also cap workers by the number with L3. This does not pin workers or expand affinity. Missing topology data leaves the old default intact.
- `LUNATIC_ASR_CACHE=0` / `LUNATIC_ASR_CACHE_DIR=<dir>` — disable/relocate the cache.
- `LUNATIC_ASR_ACT_Q8=0|1|auto` — AVX2 integer-dot (`vpmaddubsw`/`vpmaddwd`) decoder GEMV that quantizes each 32-float activation block to int8 for q4_0/q4_1/q5_0/q8_0 decoder and lm_head. On by default on AVX2/AVX-512 (`auto` follows the SIMD path; `=1` forces it and errors with `LUNATIC_ASR_SIMD=scalar`). Microbench `16384x1024` q4_1: 29.6 → 52.9 GB/s at 8 threads (1.8×); end-to-end decoder ~10–20% faster (interleaved A/B: JFK 26 tokens ~139 → ~118 ms, 25.68 s ~415 → ~350 ms). Numerics differ slightly: Nano 28-clip `q4_1` verbatim 21/28 → 20/28 exact (one word differs on `vi_vn-1675`); JFK and the 25.68 s clip transcripts are unchanged. The startup line shows `int8-act GEMV` when active, and `probe` reports `act_q8`.

- `LUNATIC_ASR_VNNI=auto|0|decoder|1|avx2` — applies to the AVX2 path with `ACT_Q8` enabled. `auto` uses AVX-VNNI for Q4_0/Q4_1 decoder dots and independently checks AVX-VNNI-INT8 for signed Q8_0 dots. Full Q4_1:Q4_1 also uses blockwise int8 activations for Q4_1 GEMMs, including cross-attention cache preparation. This can change transcripts. `decoder` keeps floating-point GEMMs; `0` uses floating-point GEMMs and AVX2 decoder dots. `avx2` opts into the Q4_1 int8 encoder using AVX2 byte multiply-adds instead of VNNI, with the AVX2 integer decoder. Set `LUNATIC_ASR_SIMD=avx2` to benchmark this on machines with AVX-512. Like the VNNI encoder, it can change Nano output. `1` also opts into Q4_1 GEMMs on Nano or mixed presets and Q5_0 decoder dots (slower on P-cores alone). Missing features always fall back. Scalar, AVX-512 and `LUNATIC_ASR_ACT_Q8=0` bypass these paths. `probe --type asr --json` reports CPU capabilities as `avx_vnni` and `avx_vnni_int8`; the load message identifies selected kernels.

The CPU packed-weight cache is `.lunatic-cohere-cpu-<enc>-<dec>.asrc` next to the checkpoint (separate from the GPU `cohere-*` cache); keep it for fast subsequent loads.

## Intel Core Ultra X7 358H (AVX2, AVX-VNNI, AVX-VNNI-INT8)

### Main vs tuned CPU inference

[Recorded per-run timings (CSV)](intel-x7-358h.csv), `vs-main` sweep. Same Q4_1 checkpoints, AVX2 base dispatch and int8 decoder activations on both builds, Rust 1.100.0 release, Linux x86_64. Main (`c510b71`) predates the VNNI switch. Each entry is the pair of five-run medians in milliseconds, first in forward order, then in reverse order. One warmup pair per process, alternating JFK (11 s) and short speech (1.76 s). Excludes model load. Fixed 12 workers on CPUs 0–11 throughout, so these comparisons do **not** include any benefit from changing the thread default.

| Model | Clip | Main | Tuned, automatic |
|---|---|---:|---:|
| Nano | JFK | 183.29 / 192.98 | 183.35 / 180.55 |
| Nano | Short | 42.69 / 44.01 | 41.14 / 41.26 |
| Full | JFK | 1078.93 / 1056.37 | 645.31 / 649.06 |
| Full | Short | 235.18 / 231.73 | 138.93 / 140.72 |

Full latency dropped 39–41% on these inputs. Nano's JFK result was effectively tied in one direction. With no thread count or affinity override, separate five-run medians on JFK were 182.21 ms for Nano and 624.92 ms for Full. CPU clocks and scheduling vary; do not generalize to other CPUs.

Input SHA-256 (16 kHz mono PCM WAV):
- `jfk.wav`: `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`
- `spk2_snt2.wav`: `589bcda06796c124544138d7ff40562c146be5e06c1765f2fb4d27c22d19ea8a`

This laptop now defaults to 12 workers without pinning. For controlled comparisons use `taskset -c 0-11` and `LUNATIC_ASR_THREADS=12` to exclude the four cores outside the shared L3. Compare with the same weights, CPU set and activation mode:

```bash
for mode in 0 avx2 auto 1; do
  LUNATIC_ASR_THREADS=12 LUNATIC_ASR_SIMD=avx2 LUNATIC_ASR_ACT_Q8=1 LUNATIC_ASR_VNNI=$mode \
    taskset -c 0-11 ./perf_cohere_asr --model "$MODEL" --wav jfk.wav --device cpu --quant q4_1 --warmup 1 --runs 5
done
# Reproduce one automatic-dispatch pass: a warmup pair and five measured pairs.
# Run with each release binary, first main → tuned, then tuned → main.
for i in 0 1 2 3 4 5; do
  printf '%s-j\ten\t%s/jfk.wav\n%s-s\ten\t%s/spk2_snt2.wav\n' "$i" "$PWD" "$i" "$PWD"
done > clips.tsv
LUNATIC_ASR_THREADS=12 LUNATIC_ASR_SIMD=avx2 LUNATIC_ASR_ACT_Q8=1 LUNATIC_ASR_VNNI=auto \
  taskset -c 0-11 ./perf_cohere_asr --model "$MODEL" --wav-list clips.tsv --device cpu --quant q4_1

# Paired kernel comparison, including 1024 and 16384 output rows:
taskset -c 0-11 cargo test --locked --release --no-default-features -p model --lib bench_vnni -- --ignored --nocapture
```

### Isolating the second tuning pass

Here “before” is the intermediate VNNI build **not** `main`: it already has the VNNI encoder and decoder but predates parallel packing, SIMD decoder quantization and the 24-row AVX2 tile. These are the `final` (forward) and `backwards` sweeps in the CSV. Q4_1 release benchmark, 12 threads. Each cell shows latency in ms for JFK (11 s) / short dictation (1.76 s), alternating both files with `--wav-list`, one warmup pair then medians of three pairs. Load excluded. Two sweeps in opposite order. Laptop clock changes affect absolute timings.

| Model | Before tuning, auto | After tuning, auto | Before, AVX2 (`0`) | After, AVX2 (`0`) |
|---|---:|---:|---:|---:|
| Nano, first sweep | 174 / 41 | 167 / 39 | 177 / 42 | 168 / 40 |
| Nano, reverse | 208 / 50 | 207 / 48 | 213 / 51 | 205 / 49 |
| Full, first sweep | 558 / 116 | 527 / 113 | 901 / 192 | 860 / 187 |
| Full, reverse | 662 / 138 | 550 / 121 | 1037 / 222 | 1001 / 217 |

Separate int8 encoder comparison: Nano `avx2` 149 / 35 vs `1` 132 / 31; Full `avx2` 628 / 136 vs `1` 552 / 121. AVX2 was forced on the same Intel CPU, not measured on an older AVX2-only chip. Both paths pack activations in parallel. The AVX2 path sums 16 unsigned-nibble × signed-byte products per 16-bit lane (maximum absolute sum 30,720) before widening.

For 16,384 × 1,024 decoder GEMV, paired medians on 12 threads were 113 → 104 µs (Q4_1) and 89 → 82 µs (Q8_0). Nano decoder-only gains were not consistent at the whole-transcript level.

On the official 28-clip, 14-language verbatim sets, automatic dispatch reproduced all 56 previous transcripts. The AVX2 and VNNI integer encoders also matched each other on all 56 clips. With Q4_1 int8 GEMMs, Full retained 28/28 baseline transcripts (21/28 exact against the checkpoint's FP32 text). Nano changed 6/28, including one lost and one gained exact match (20/28 both ways), hence the Nano encoder is opt-in. This checks text, not word timing or general WER.

## Measured on AMD Ryzen Threadripper PRO 3945WX (Zen 2, 12C/24T, AVX2/FMA/F16C, no AVX-512)

Release build, warm medians, cache hit. JFK is 11.00 s (176,000 samples); long clip is 25.68 s (`tests/audio/en_us-1852__row_000300.wav`, 321 encoder frames).

| Quant | JFK total (enc / dec) | JFK RTFx | 25.68 s total (enc / dec) | 25.68 s RTFx | Load | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `q4_1` | 762.3 ms (655.6 / 103.2) | 14.4× | 2075.9 ms (1746.3 / 322.7) | 12.4× | 239 ms | 651 MiB |
| `hybrid` (F16 enc, Q8_0 dec) | 770.1 ms (676.0 / 90.9) | 14.3× | 2049.1 ms (1767.8 / 274.7) | 12.5× | 579 ms | 1.60 GiB |
| `q8_0` | 775.5 ms (678.9 / 93.4) | 14.2× | 2074.9 ms (1779.6 / 288.5) | 12.4× | 355 ms | 986 MiB |

Peak RSS was measured with `/usr/bin/time -v` including the load-time cache mapping/copy; packed weight sizes logged at load are 311.7 MiB (`q4_1`), 807.2 MiB (`hybrid`), and 490.8 MiB (`q8_0`). Runs were measured while the host carried ~5–8 load average from unrelated builds; an idle host is faster.

### AMD Ryzen 7 5800X (Zen 3, 8C/16T, AVX2/FMA/F16C, no AVX-512)

Release build, warm medians, cache hit, default 8 threads (`LUNATIC_ASR_SIMD=auto` → `avx2`). JFK is 11.00 s (176,000 samples, 138 encoder frames); long clip is 25.68 s (`tests/audio/en_us-1852__row_000300.wav`, 321 encoder frames). Peak RSS was measured with `getrusage(RUSAGE_CHILDREN)` on a single warm JFK run (includes load).

| Quant | JFK total (enc / dec) | JFK RTFx | 25.68 s total (enc / dec) | 25.68 s RTFx | Load | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `q4_1` | 512.0 ms (354.1 / 151.0) | 21.5× | 1170.8 ms (753.2 / 411.5) | 21.9× | ~300 ms | 675 MiB |
| `hybrid` (F16 enc, Q8_0 dec) | 580.0 ms (327.1 / 248.6) | 19.0× | 1255.0 ms (737.1 / 510.5) | 20.5× | ~720 ms | 1.63 GiB |
| `q8_0` | 555.7 ms (346.2 / 204.4) | 19.8× | 1289.8 ms (715.3 / 566.4) | 19.9× | ~450 ms | 1.01 GiB |

On this AVX2-only machine `q4_1` beats `q8_0`/`hybrid` for decoding because the decoder GEMV is memory-bound (Q8_0 reads 2× the weight bytes per block). The host was shared during measurement (load average ~20), so single-session numbers vary by roughly ±10–20% (encoder-only medians on this host ranged ~1.0–1.27 s for the 25.68 s clip); the scalar path and the 28-clip validation were unchanged (`f16` verbatim 28/28 exact, `q4_1` 21/28 exact, transcripts identical to the scalar path).

### Cohere Transcribe 2.0 Full on x86_64 CPU (Ryzen 7 5800X, Zen 3, 8 threads)

Full (`48L enc d=1280` + `8L dec d=1024`, 1328.6 MiB `q4_1` packed weights) runs on the same AVX2 kernels with no engine changes. Warm cache, 8 threads:

| Quant | Input | Total (enc / dec) | RTFx | Warm load | Peak RSS |
|---|---|---:|---:|---:|---:|
| `q4_1` | JFK 11.00 s (138 frames) | 1911.6 ms (1632.4 / 275.7) | 5.8× | ~1.0 s | 2.67 GiB |
| `q4_1` | 25.68 s clip (321 frames) | 4323.5 ms (3606.4 / 708.4) | 5.9× | — | — |
| `f16` | JFK 11.00 s | 2181.3 ms (1591.5 / 586.9) | 5.0× | — | — |

Validation against the official `CohereLabs/cohere-transcribe-2.0` `tests/samples.json` (28 clips): `f16` verbatim **27/28 exact** (one low-confidence final-phrase difference on `en_us-1852`), `q4_1` **21/28 exact** (quantization-level differences, same rate as Nano), JFK transcript exact, first-load `.asrc` build ~6 s.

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
