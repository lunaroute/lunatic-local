# Qwen 3.5 / 3.6 / 3.8 & `NVFP4` Multi-Model Guide on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)

Verified on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / **`233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read**, driver `580.196.07`, CUDA `13.0`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` binaries (`dlopen("libcuda.so.1")` only, `0` `ptxas` stack spills on `sm_121a`).

Every Qwen 3.x size class below — dense `4B` / `9B` / `27B`, MoE `35B-A3B` (3B active), and single-box MoE `122B-A10B` (10B active) — fits on one `GB10` with lossless `FP16` KV at `ctx = 32,768`, covering three inference paths:

- **Official HF `NVFP4` safetensors directories** (`nvidia/Qwen3.5-122B-A10B-NVFP4`, `nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Qwen3.8-27B-NVFP4`) imported directly into a cached `.qsc` + metadata `.gguf` (`crates/cuda/src/qwen35_hf.rs`), including their embedded MTP heads.
- **GGUF `NVFP4`** (`ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf`, `FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF:qwen35-9b-mtp-nvfp4.gguf`) with `<stem>.scale` folding and `F8_E4M3 -> Q8_0` sidecar conversion.
- **GGUF `UD-IQ2_M..Q8_0`** (`unsloth/*`, `ggml-org/*`) with `Q6KP` / `Q8P` 4-bit screened LM heads, inline or external `mtp-*.gguf` MTP (`M = 2` verified decode) and block-16 `DFlash-2` (`magnitudedev/*`, `ggml-org/Qwen3.{6,8}-*-GGUF:dflash-*.gguf`) on-GPU `T >= 0` verification (`ink2_sample_rows_f32`).

---

## 1. Build on DGX Spark (`aarch64-unknown-linux-gnu`)

`crates/cuda/build.rs` automatically targets `sm_121a` on `aarch64` Linux:

```bash
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_qwen35 --bin perf_qwen4

./target/release/lunatic-local probe --ctx 32768
./target/release/lunatic-local catalog --hardware nvidia-dgx-spark
./target/release/lunatic-local catalog --hardware nvidia-n1x
```

`probe` reports `System: NVIDIA DGX Spark (P4242)` and `[0] NVIDIA GB10 (CUDA) · effective GPU budget 109.5 GiB · sm_121, 48 SMs, UMA`; `catalog --hardware nvidia-dgx-spark` lists the Qwen 3.x `NVFP4` / `UD-IQ*` rows (`4B`, `9B`, `27B`, `35B-A3B`, `122B-A10B`, `Flash-Next`) and `--hardware nvidia-n1x` the Blackwell-UMA laptop target.

Zero-spill gate (`0` `ptxas` stack spills on `sm_121a`):

```bash
for f in qsc_gemv qwen4_ops flint_ops dflash_ops; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v \
    crates/cuda/cu/$f.cu -o /tmp/$f.cubin
done 2>&1 | grep "bytes spill stores"   # every function: 0 bytes stack frame, 0 spill stores, 0 spill loads
```

---

## 2. Measured Dense Matrix (`Qwen3.5-4B` / `Qwen3.5-9B` / `Qwen3.8-27B`, `ctx = 32,768`, `TP = 1`, `256` output tokens)

`perf_qwen35 --ctx 32768 --iters 256` on the default `19`-token prompt, `LUNATIC_NO_BURST=1` so "Plain `M=1`" is pure unspeculated decode (`pf` is the `pp4096` rate from `--prompt-len 4096`). `MTP-2` is `blk.*.nextn.*` / external `mtp-*.gguf` (`--n-draft 1`, exact 1-draft verify). `DFlash` is block-16 `DFlash-2` (`--dflash`). The `JSON / Code / Math` columns are the three `--verify-dflash-parity` / `--verify-mtp-parity` prompts (`planets` JSON array, `quicksort` Python, `sum of squares` derivation) at `T = 0` and `T = 0.6, top_k = 20, top_p = 0.95`.

| Model / Checkpoint | Total Mem (`@32K`, text-only decode) | `pp4096` Prefill | Plain `M=1` | `MTP-2` Greedy / `T=0.6` | `DFlash-2` Greedy JSON / Code / Math | `DFlash-2` `T=0.6` JSON / Code / Math | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3.5-4B** `unsloth/Qwen3.5-4B-GGUF:Qwen3.5-4B-IQ4_XS.gguf` | `3.82 GiB` (`2.30` w + `1.00` KV) | `5,703.0 tok/s` | **`87.76 tok/s`** | — (no MTP head) | **`393.4 / 254.4 / 244.3 tok/s`** | **`371.3 / 242.1 / 211.8 tok/s`** | Tied `Q6_K` embd head → `Q6KP`; `105.6 tok/s` greedy with default prompt-lookup burst |
| **Qwen3.5-4B** `ggml-org/Qwen3.5-4B-GGUF:Qwen3.5-4B-Q8_0.gguf` + `mtp-Qwen3.5-4B-Q8_0.gguf` | `5.69 GiB` (`4.16` w + `1.00` KV) | `5,910.3 tok/s` | `52.08 tok/s` | **`77.70 / 74.02 tok/s`** (`1.75 / 1.77` tok/rnd) | **`299.1 / 264.1 / 211.8 tok/s`** | **`313.5 / 169.7 / 263.6 tok/s`** | External `mtp-Q8_0.gguf` sibling auto-discovered; MTP parity `64/64 × 3` greedy & sampled |
| **Qwen3.5-9B** `unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-IQ4_XS.gguf` + `magnitudedev/Qwen3.5-9B-DFlash-GGUF` | `6.33 GiB` (`4.80` w + `1.00` KV) | `3,867.9 tok/s` | **`48.41 tok/s`** | — | **`249.9 / 158.2 / 183.3 tok/s`** | **`253.0 / 107.7 / 165.9 tok/s`** | `DFlash` `51.0%` accept (`4.27` tok/rnd) on the default prompt |
| **Qwen3.5-9B** `unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q8_0.gguf` + `magnitudedev/Qwen3.5-9B-DFlash-GGUF` | `10.39 GiB` (`8.86` w + `1.00` KV) | `3,782.5 tok/s` | `28.06 tok/s` | — | **`185.9 / 135.1 / 137.5 tok/s`** | **`183.2 / 125.7 / 128.6 tok/s`** | `96.8%` of the `233.5 GB/s` reference on `M=1` |
| **Qwen3.5-9B** `FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF:qwen35-9b-mtp-nvfp4.gguf` | `6.72 GiB` (`5.07` w + `1.12` KV) | `2,621.5 tok/s` | `40.85 tok/s` | **`66.02 / 61.83 tok/s`** (`91.7%` / `86.1%`) | **`227.7 / 126.0 / 143.3 tok/s`** | **`234.2 / 149.9 / 161.7 tok/s`** | Community `NVFP4` GGUF with **inline** MTP (`blk.32.nextn.*`); MTP parity `64/64 × 3` |
| **Qwen3.8-27B** `nvidia/Qwen3.8-27B-NVFP4` (HF dir) | `25.92 GiB` (`20.05` w + `2.00` KV) | `635.9 tok/s` | **`11.57 tok/s`** | **`19.72 / 20.06 tok/s`** (`87.5%` / `91.7%`) | `42.0 / 42.8 / 38.1 tok/s` | `39.1 / 39.3 / 39.1 tok/s` | Direct HF `NVFP4` import + embedded dense MTP; `DFlash` `Q8_0`/`Q4_0` = `22.0 / 22.5 tok/s` on the default prompt |
| **Qwen3.8-27B** `ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf` + `mtp-Qwen3.8-27B-Q8_0.gguf` | `20.28 GiB` (`17.66` w + `2.00` KV) | `848.6 tok/s` | `11.50 tok/s` | **`19.78 tok/s`** (`87.5%`) | `60.8 / 19.2 / 50.2 tok/s` | `24.2 tok/s` (default prompt, `21.5%`) | `ggml-org` `NVFP4` GGUF (`.scale` folded, `F8_E4M3` head scales → `Q8`) + external `mtp` sibling |
| **Qwen3.8-27B** `unsloth/Qwen3.8-27B-GGUF:Qwen3.8-27B-UD-IQ4_XS.gguf` + `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | `16.10 GiB` (`13.36` w + `2.12` KV) | `1,003.0 tok/s` | **`14.73 tok/s`** | **`22.86 / 22.75 tok/s`** (`80.3%` / `78.3%`) | **`78.5 / 27.1 / 61.5 tok/s`** | **`70.3 / 24.6 / 76.5 tok/s`** | Recommended 27B GGUF (`Q6KP` head); MTP parity `64/64 × 3` greedy & sampled |
| **Qwen3.8-27B** `unsloth/Qwen3.8-27B-GGUF:Qwen3.8-27B-Q8_0.gguf` + `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | `29.79 GiB` (`27.04` w + `2.12` KV) | `1,221.5 tok/s` | `8.11 tok/s` | **`14.42 / 11.95 tok/s`** (`81.6%` / `52.7%`) | **`51.0 / 22.0 / 50.9 tok/s`** | **`52.6 / 36.2 / 46.0 tok/s`** | `94.9%` of the `233.5 GB/s` reference on `M=1`; MTP `Q4_0` sibling auto-discovered (`M=2`, sampled acceptance drops on 8-bit weights) |

### MTP vs `DFlash-2` on 27B
- **`MTP-2` (`--n-draft 1`, `1.7–1.8×`) is the robust choice on 27B:** `80–92%` acceptance on every prompt (`19.7–22.9 tok/s` from `11.5–14.7 tok/s` plain `M=1`) and **`64/64` exact greedy + sampled parity** on all three prompts.
- **`DFlash-2` is prompt-dependent on 27B:** `84–90%` acceptance on structured JSON (`78.5 tok/s`) and `~65%` on math (`61.5 tok/s`), but only `20–32%` on open-ended code (`27.1 tok/s`, slower than MTP). Keep the `381 MiB` `dflash-Qwen3.8-27B-Q4_0.gguf` / `2.1 GiB` `Q8_0` when you want block-16 JSON/code bursts, otherwise use the `1.4 GiB` `mtp-Qwen3.8-27B-Q4_0.gguf`.

---

## 3. Measured MoE Matrix (`Qwen3.6-35B-A3B` 40L MoE + `Qwen3.5-122B-A10B` 48L MoE, `ctx = 32,768`, `TP = 1`, `256` output tokens)

| Model / Checkpoint | Total Mem (`@32K`) | `pp4096` Prefill | Plain `M=1` | `MTP-2` Greedy / `T=0.6` | `DFlash-2` Greedy JSON / Code / Math | `DFlash-2` `T=0.6` JSON / Code / Math | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…UD-IQ2_M.gguf` | `12.28 GiB` | `4,822.1 tok/s` | **`96.99 tok/s`** | **`140.4 / 136.9 tok/s`** (`95.4%` / `89.6%`) | `122.2` (default prompt, `32.4%`) | `87.7` (`21.1%`) | Fastest single-stream `M=1` in this sweep; `8/256` routed experts |
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…UD-IQ4_XS.gguf` + `ggml-org/Qwen3.6-35B-A3B-GGUF:dflash-Qwen3.6-35B-A3B-Q8_0.gguf` | `18.17 GiB` | **`5,080.7 tok/s`** | **`78.16 tok/s`** | **`105.9 / 103.0 tok/s`** (`79.6%` / `82.1%`) | **`265.9 / 187.7 / 176.9 tok/s`** | **`254.0 / 153.1 / 186.4 tok/s`** | **Recommended GGUF sweet spot**; inline MoE MTP `64/64 × 3` exact (greedy + sampled); `Q6KP` head |
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…UD-Q4_K_M.gguf` | `22.32 GiB` | `4,851.2 tok/s` | `74.92 tok/s` | **`103.9 / 98.9 tok/s`** (`86.9%` / `80.9%`) | `79.5` (`24.2%`) | `96.4` (`33.4%`) | Higher-precision 4/5/6-bit mix with inline MTP |
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…Q8_0.gguf` | `36.42 GiB` | `4,067.1 tok/s` | `65.78 tok/s` | **`87.4 / 84.9 tok/s`** (`80.9%` / `84.2%`) | `74.0` (`28.7%`) | `69.1` (`26.6%`) | Near-lossless 8-bit MoE |
| **Qwen3.6-35B-A3B** `nvidia/Qwen3.6-35B-A3B-NVFP4` (HF dir) | `23.30 GiB` | `4,080.2 tok/s` | **`73.26 tok/s`** | **`106.6 / 101.6 tok/s`** (`85.5%` / `74.7%`) | `194.0 / 156.9 / 112.0 tok/s` | `161.6 / 159.5 / 178.3 tok/s` | Official HF `NVFP4` (per-expert `modelopt`, BF16 `mtp.layers.0` stack); MTP parity `64/64 × 3` |
| **Qwen3.5-122B-A10B** `nvidia/Qwen3.5-122B-A10B-NVFP4` (HF dir) | `78.50 GiB` (`74.87` w + `0.75` KV + `0.73` state) | `1,281.2 tok/s` | **`18.09 tok/s`** | **`27.65 / 26.69 tok/s`** (`84.8%` / `82.1%`) | — | — | **Single-box 122B on 128 GB `sparky1`**; MTP parity `64/64 × 3` greedy (`28.75 / 27.37 / 29.67 tok/s`) and sampled (`27.86 / 26.63 / 28.86 tok/s`) |

### Parity and Correctness Notes (measured, not assumed)
- **`MTP-2` (`n_draft = 1`) is `64/64` exact vs plain `M=1` on every checkpoint and prompt tested** (`4B Q8_0`, `9B NVFP4`, `27B` HF `NVFP4` / `UD-IQ4_XS` / external `mtp-Q8_0`, `35B-A3B` UD-IQ4_XS + HF `NVFP4`, `122B-A10B` HF `NVFP4`), both greedy (`T = 0`) and seeded (`T = 0.6, top_k = 20, top_p = 0.95`).
- **`DFlash-2` (`B = 16`, target verified at `M = 16`) does not reproduce `M = 1` greedily token-for-token on real weights:** the `M = 16` batched GEMM reduction order differs slightly from `M = 1` GEMV, so near-tie argmax positions can flip (e.g. `4B UD-IQ4_XS` greedy `256/256` JSON, `67/256` code, `256/256` math; `4B Q8_0` `256/97/12`; `9B UD-IQ4_XS` `256/9/35`; `9B Q8_0` `256/9/55`; `27B UD-IQ4_XS` `256/116/101`; `35B-A3B UD-IQ4_XS` `256/212/33`; `35B-A3B` HF `NVFP4` `7/31/52`). Divergences are deterministic, local (the two continuations usually rejoin 1–6 tokens later), and vanish on structured JSON. The toy-model GPU parity tests (`crates/cuda/tests/qwen35_nvfp4_and_spec.rs`) assert bit-exact DFlash greedy/sampled parity because their margins are wide.
- **Prefix-cache replay (`perf_qwen35 --prefix-test --prompt-len 4096`, cached vs cold):** `16/16` parity on `9B` (`4,115 / 4,135 = 99.5%` hit, cold `1,108.5 ms` -> cached `45.3 ms`, `24.5×`), `27B` HF `NVFP4` (`4,119 / 4,143`, `32.4×`), `35B-A3B UD-IQ4_XS` (`4,096 / 4,135`, `11.2×`), `122B-A10B` HF `NVFP4` (`4,096 / 4,143`, `11.4×`); **`4B Q8_0` is `8/16`** (cached vs cold flips at token 8, `4,115 / 4,135`, `15.7×`, even with `--no-draft`).
- **NIAH (`--niah --prompt-len 32768`, 31.3K tokens):** `pass=true` on `4B Q8_0` (`3,241.9 tok/s` pf / `39.72` dec), `27B UD-IQ4_XS` (`753.6` / `12.51`), `27B ggml NVFP4` (`633.4` / `10.05`), `35B-A3B UD-IQ4_XS` (`2,677.2` / `52.34`). `nvidia/Qwen3.8-27B-NVFP4` (HF) returns `AMBER` then `<|im_end|>` at 31.3K (`pass=false`) but answers `AMBER-QUARTZ-94812` at 8K (`pass=true`); the same weights via `ggml-org` GGUF `NVFP4` pass cleanly at 31.3K.

---

## 4. Live HTTP Server Checks (`lunatic-local serve`, `--ctx 32768 --slots 1`, default prompt-lookup/BurstEdit enabled)

| Checkpoint | `T = 0.6` SSE (`top_k=20, top_p=0.95`, `256` tok) | OpenAI `"prediction"` `BurstEdit` (`506`-tok prompt, `256` out) | 2-turn prefix cache | Native `<tool_call>` |
|---|---|---|---|---|
| `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` + `dflash-Qwen3.6-35B-A3B-Q8_0.gguf` | **`133.8 tok/s` E2E** (`139.8` decode, `81.5 ms` TTFT) | **`121.4 tok/s` E2E** (`2.11 s`) | `2,195 ms` → **`462 ms`** (`cached = 4,096 / 4,520`) | `get_weather({"city":"Paris"})` |
| `nvidia/Qwen3.5-122B-A10B-NVFP4` (HF) | `26.7 tok/s` E2E (`27.7` decode, `337.6 ms` TTFT) | `24.8 tok/s` E2E (`10.31 s`) | `10,858 ms` → `11,129 ms`, `cached = 0` (`cold-empty`) | `get_weather({"city":"Paris"})` |

- `122B-A10B` served from the HF directory answers correctly, but the HTTP 2-turn prompt (`4,522` tok) does **not** reuse a prefix (`x-lunatic-prefix-reason: cold-empty`) because `save_generation_prefix` skips routed-MoE prefixes longer than one `chunk` (`2,048`); the engine-level `perf_qwen35 --prefix-test --prompt-len 4096` path does hit (`4,096 / 4,143 = 98.9%`, cold `3,432.8 ms` → cached `301.3 ms`, `11.4×`, `16/16` parity).
- HF `NVFP4` checkpoints carry a `model.visual.*` tower (`~0.9 GiB` BF16) that is not read during text decode; the 122B metadata also embeds a `5.0 GB` MTP block (`mtp.*`) that is only read during MTP decoding.

---

## 5. Quick-Start Commands

### Option A — HF `NVFP4` safetensors (`Qwen3.5-122B-A10B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`)

```bash
hf download nvidia/Qwen3.5-122B-A10B-NVFP4 --local-dir ~/models/Qwen3.5-122B-A10B-NVFP4
hf download nvidia/Qwen3.6-35B-A3B-NVFP4  --local-dir ~/models/Qwen3.6-35B-A3B-NVFP4
hf download nvidia/Qwen3.8-27B-NVFP4      --local-dir ~/models/Qwen3.8-27B-NVFP4

# `info` estimates footprint without building the cache; the first `serve`/`perf` imports the
# safetensors into `.lunatic-qwen35-v1.{gguf,qsc}` (or $LUNATIC_QSC_CACHE_DIR for read-only dirs).
./target/release/lunatic-local info ~/models/Qwen3.5-122B-A10B-NVFP4 --ctx 32768 --slots 1

# 122B-A10B on 128 GB GB10: plain M=1, embedded routed-MoE MTP + T=0.6 parity, pp4096
./target/release/perf_qwen35 --model ~/models/Qwen3.5-122B-A10B-NVFP4 \
  --ctx 32768 --iters 256 --no-draft
./target/release/perf_qwen35 --model ~/models/Qwen3.5-122B-A10B-NVFP4 \
  --ctx 32768 --iters 256 --verify-mtp-parity --sampled

# Serve OpenAI / Anthropic / Responses / Decisions HTTP API
./target/release/lunatic-local serve ~/models/Qwen3.5-122B-A10B-NVFP4 \
  --ctx 32768 --host 127.0.0.1 --port 8080
```

### Option B — GGUF `UD-IQ4_XS` / `UD-IQ2_M` / `Q8_0` / `NVFP4` + `MTP` or `DFlash-2`

```bash
# Qwen3.6-35B-A3B MoE with inline MTP and the 421 MiB block-16 DFlash-2 drafter
hf download unsloth/Qwen3.6-35B-A3B-MTP-GGUF Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --local-dir ~/models/Qwen3.6-35B-A3B-MTP
hf download ggml-org/Qwen3.6-35B-A3B-GGUF dflash-Qwen3.6-35B-A3B-Q8_0.gguf \
  --local-dir ~/models/Qwen3.6-35B-A3B-MTP

M=~/models/Qwen3.6-35B-A3B-MTP
DF=$M/dflash-Qwen3.6-35B-A3B-Q8_0.gguf
./target/release/lunatic-local info $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --ctx 32768 --slots 1

# Plain M=1 (LUNATIC_NO_BURST=1 isolates unspeculated decode), MTP-2, and DFlash-2
LUNATIC_NO_BURST=1 ./target/release/perf_qwen35 --model $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --ctx 32768 --iters 256 --no-draft
./target/release/perf_qwen35 --model $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --ctx 32768 --iters 256 --verify-mtp-parity --sampled
./target/release/perf_qwen35 --model $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --dflash $DF --no-draft --ctx 32768 --iters 256 --verify-dflash-parity

# Serve with DFlash-2 burst verification + prompt-lookup BurstEdit
./target/release/lunatic-local serve $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --draft $DF --ctx 32768 --host 127.0.0.1 --port 8080
```

- Call `POST /v1/chat/completions` with `"stream": true`, `"temperature": 0.6`, `"top_k": 20`, `"top_p": 0.95` for the sampled rate above; add `"prediction": {"type": "content", "content": "<file text>"}` (with the same text in the prompt) for `BurstEdit`.
- The `dflash-Qwen3.6-35B-A3B-Q8_0.gguf` / `dflash-Qwen3.8-27B-*.gguf` files are also auto-discovered when placed next to the trunk or in `./MTP/`; external `mtp-Qwen3.8-27B-Q8_0.gguf` / `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` siblings are picked up via `--n-draft 1` (default).

---

## 6. Physical LPDDR5x Roofline & Per-Step Byte Accounting on DGX Spark (`GB10`)

Exact per-step `M=1` DRAM payload (analysed from the GGUF/HF tensor headers: trunk body + `8/256` active routed experts on MoE + screened LM head `70.5%` `Q6KP` / `54.5%` `Q8P` / full read otherwise + `2×` FP32 GDN recurrent state R+W; vision tower, MTP block and input embedding rows excluded; KV traffic at the 19-token decode prompt is `< 1 MB`) against the measured `233.5 GB/s` 48-SM streaming-read reference:

| Checkpoint | Exact `M=1` Payload / Step | Measured `M=1` | Effective Payload BW | **% of `233.5 GB/s` Reference** | Hard `100%`-Bus `M=1` Limit |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` `Q8_0` | `4,271 MB` (`3.80` body + `0.37` head + `0.11` state) | `52.08 tok/s` | **`222.4 GB/s`** | **`95.3%`** | `54.7 tok/s` |
| `Qwen3.5-9B` `Q8_0` | `8,051 MB` (`7.36` body + `0.59` head + `0.11` state) | `28.06 tok/s` | **`225.9 GB/s`** | **`96.8%`** | `29.0 tok/s` |
| `Qwen3.8-27B` `Q8_0` | `27,333 MB` (`26.28` body + `0.74` head + `0.32` state) | `8.11 tok/s` | **`221.7 GB/s`** | **`94.9%`** | `8.5 tok/s` |
| `Qwen3.5-4B` `UD-IQ4_XS` | `2,419 MB` (`1.95` body + `0.37` head + `0.11` state) | `87.76 tok/s` | **`212.3 GB/s`** | **`90.9%`** | `96.5 tok/s` |
| `Qwen3.8-27B` HF `NVFP4` | `17,925 MB` (`16.89` body + `0.72` head + `0.32` state) | `11.57 tok/s` | **`207.4 GB/s`** | **`88.8%`** | `13.0 tok/s` |
| `Qwen3.6-35B-A3B` `Q8_0` | `3,143 MB` (`1.62` body + `1.10` MoE + `0.29` head + `0.13` state) | `65.78 tok/s` | **`206.7 GB/s`** | **`88.5%`** | `74.3 tok/s` |
| `Qwen3.8-27B` `UD-IQ4_XS` | `13,778 MB` (`12.84` body + `0.62` head + `0.32` state) | `14.73 tok/s` | **`202.9 GB/s`** | **`86.9%`** | `16.9 tok/s` |
| `Qwen3.6-35B-A3B` `UD-Q4_K_M` | `2,685 MB` (`1.63` body + `0.63` MoE + `0.29` head + `0.13` state) | `74.92 tok/s` | **`201.1 GB/s`** | **`86.1%`** | `87.0 tok/s` |
| `Qwen3.6-35B-A3B` `UD-IQ4_XS` | `2,545 MB` (`1.63` body + `0.49` MoE + `0.29` head + `0.13` state) | `78.16 tok/s` | **`198.9 GB/s`** | **`85.2%`** | `91.7 tok/s` |
| `Qwen3.8-27B` ggml `NVFP4` | `16,971 MB` (`16.02` body + `0.64` head + `0.32` state) | `11.50 tok/s` | **`195.2 GB/s`** | **`83.6%`** | `13.8 tok/s` |
| `Qwen3.5-9B` `UD-IQ4_XS` | `4,446 MB` (`3.75` body + `0.59` head + `0.11` state) | `48.41 tok/s` | **`215.2 GB/s`** | **`92.2%`** | `52.5 tok/s` |
| `Qwen3.6-35B-A3B` HF `NVFP4` | `2,388 MB` (`1.40` body + `0.57` MoE + `0.29` head + `0.13` state) | `73.26 tok/s` | **`175.0 GB/s`** | **`74.9%`** | `97.8 tok/s` |
| `Qwen3.5-9B` `NVFP4` GGUF | `4,264 MB` (`3.57` body + `0.59` head + `0.11` state) | `40.85 tok/s` | **`174.2 GB/s`** | **`74.6%`** | `54.8 tok/s` |
| `Qwen3.6-35B-A3B` `UD-IQ2_M` | `1,786 MB` (`1.14` body + `0.32` MoE + `0.20` head + `0.13` state) | `96.99 tok/s` | **`173.2 GB/s`** | **`74.2%`** | `130.8 tok/s` |
| `Qwen3.5-122B-A10B` HF `NVFP4` | `13,124 MB` (`9.24` body + `2.04` MoE + `1.53` head + `0.32` state) | `18.09 tok/s` | **`237.4 GB/s`** | **`101.7%`** | `17.8 tok/s` |

- Dense `Q8_0` and `UD-IQ4_XS` trunks sit at **`87–97%`** of the physical LPDDR5x ceiling (`212–226 GB/s`). Low-bit `NVFP4` (both HF and GGUF) and `UD-IQ2_M` reach only `173–195 GB/s` per `M=1` token because 4-bit block dequantization (`e4m3` per-16 scales, 32-byte NVFP4 blocks) is instruction-bound rather than purely load-bound on 48 SMs.
- The `122B-A10B` HF `NVFP4` run measures `237.4 GB/s` effective, i.e. **slightly above** the `233.5 GB/s` 48-SM `uint4 __ldcs` microbenchmark — wide streaming reads in the GEMV kernels reach ~`240 GB/s` on this part, so treat `233.5 GB/s` as a conservative reference rather than an absolute cap.
- At `MTP-2` (`M = 2` verify) each MoE step re-reads `body + 2 × active_experts` (`~2.0–2.7 GB` for `35B-A3B`), giving the observed `1.45–1.65×` over plain `M=1`; `DFlash-2` `B = 16` verify moves `~4–8×` the `M = 1` expert payload per round, which is why acceptance above ~`60%` is required to beat plain `M=1` on GB10.
