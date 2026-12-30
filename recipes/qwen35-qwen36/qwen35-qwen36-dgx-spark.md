# Qwen 3.5 / 3.6 / 3.8 & `NVFP4` Multi-Model Guide on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)

Verified on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / **`233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read**, driver `580.196.07`, CUDA `13.0`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` binaries (`dlopen("libcuda.so.1")` only, `0` `ptxas` stack spills on `sm_121a`).

Every Qwen 3.x size class below — dense `4B` / `9B` / `27B`, MoE `35B-A3B` (3B active), and single-box MoE `122B-A10B` (10B active) — fits on one `GB10` with lossless `FP16` KV at `ctx = 32,768`, covering three inference paths:

- **Official HF `NVFP4` safetensors directories** (`nvidia/Qwen3.5-122B-A10B-NVFP4`, `nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Qwen3.8-27B-NVFP4`) imported directly into a cached `.qsc` + metadata `.gguf` (`crates/cuda/src/qwen35_hf.rs`), including their embedded MTP heads.
- **GGUF `NVFP4`** (`ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf`, `FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF:qwen35-9b-mtp-nvfp4.gguf`) with `<stem>.scale` folding and `F8_E4M3 -> Q8_0` sidecar conversion.
- **GGUF `UD-IQ2_M..Q8_0`** (`unsloth/*`, `ggml-org/*`) with `Q6KP` / `Q8P` 4-bit screened LM heads, inline or external `mtp-*.gguf` MTP (`M = 2` verified decode) and `DFlash-2` (`magnitudedev/*`, `ggml-org/Qwen3.{6,8}-*-GGUF:dflash-*.gguf`; `B = 16` for the 4B/9B/35B 6L drafters, `B = 8` for the 27B 5L drafter) on-GPU `T >= 0` verification (`ink2_sample_rows_f32`).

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

`perf_qwen35 --ctx 32768 --iters 256` on the default `19`-token prompt, `LUNATIC_NO_BURST=1` so "Plain `M=1`" is pure unspeculated decode (`pf` is the `pp4096` rate from `--prompt-len 4096`). `MTP-2` is `blk.*.nextn.*` / external `mtp-*.gguf` (`--n-draft 1`, exact 1-draft verify). `DFlash` is `DFlash-2` (`--dflash`: `B = 16` for the 4B/9B/35B 6L drafters, `B = 8` for the 27B 5L drafter). The `JSON / Code / Math` columns are the three `--verify-dflash-parity` / `--verify-mtp-parity` prompts (`planets` JSON array, `quicksort` Python, `sum of squares` derivation) at `T = 0` and `T = 0.6, top_k = 20, top_p = 0.95`.

| Model / Checkpoint | Total Mem (`@32K`, text-only decode) | `pp4096` Prefill | Plain `M=1` | `MTP-2` Greedy / `T=0.6` | `DFlash-2` Greedy JSON / Code / Math | `DFlash-2` `T=0.6` JSON / Code / Math | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3.5-4B** `unsloth/Qwen3.5-4B-GGUF:Qwen3.5-4B-IQ4_XS.gguf` | `3.82 GiB` (`2.30` w + `1.00` KV) | `5,703.0 tok/s` | **`87.76 tok/s`** | — (no MTP head) | **`393.4 / 254.4 / 244.3 tok/s`** | **`371.3 / 242.1 / 211.8 tok/s`** | Tied `Q6_K` embd head → `Q6KP`; `105.6 tok/s` greedy with default prompt-lookup burst |
| **Qwen3.5-4B** `ggml-org/Qwen3.5-4B-GGUF:Qwen3.5-4B-Q8_0.gguf` + `mtp-Qwen3.5-4B-Q8_0.gguf` | `5.69 GiB` (`4.16` w + `1.00` KV) | `5,910.3 tok/s` | `52.08 tok/s` | **`77.70 / 74.02 tok/s`** (`1.75 / 1.77` tok/rnd) | **`299.1 / 264.1 / 211.8 tok/s`** | **`313.5 / 169.7 / 263.6 tok/s`** | External `mtp-Q8_0.gguf` sibling auto-discovered; MTP parity `64/64 × 3` greedy & sampled |
| **Qwen3.5-9B** `unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-IQ4_XS.gguf` + `magnitudedev/Qwen3.5-9B-DFlash-GGUF` | `6.33 GiB` (`4.80` w + `1.00` KV) | `3,867.9 tok/s` | **`48.41 tok/s`** | — | **`249.9 / 158.2 / 183.3 tok/s`** | **`253.0 / 107.7 / 165.9 tok/s`** | `DFlash` `51.0%` accept (`4.27` tok/rnd) on the default prompt |
| **Qwen3.5-9B** `unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q8_0.gguf` + `magnitudedev/Qwen3.5-9B-DFlash-GGUF` | `10.39 GiB` (`8.86` w + `1.00` KV) | `3,782.5 tok/s` | `28.06 tok/s` | — | **`185.9 / 135.1 / 137.5 tok/s`** | **`183.2 / 125.7 / 128.6 tok/s`** | `96.8%` of the `233.5 GB/s` reference on `M=1` |
| **Qwen3.5-9B** `FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF:qwen35-9b-mtp-nvfp4.gguf` | `6.72 GiB` (`5.07` w + `1.12` KV) | `2,621.5 tok/s` | `40.85 tok/s` | **`66.02 / 61.83 tok/s`** (`91.7%` / `86.1%`) | **`227.7 / 126.0 / 143.3 tok/s`** | **`234.2 / 149.9 / 161.7 tok/s`** | Community `NVFP4` GGUF with **inline** MTP (`blk.32.nextn.*`); MTP parity `64/64 × 3` |
| **Qwen3.8-27B** `nvidia/Qwen3.8-27B-NVFP4` (HF dir) | `25.92 GiB` (`20.05` w + `2.00` KV) | `876.8 tok/s` | **`11.61 tok/s`** | **`19.80 / 19.63 tok/s`** (`87.5%` / `86.9%`) | `68.0 / 36.2 / 64.5 tok/s` | `68.0 / 33.7 / 59.4 tok/s` | Direct HF `NVFP4` import + embedded dense MTP; `DFlash` on the default prompt `24.9 tok/s` (`Q8_0`) / `25.7 tok/s` (`Q4_0`) greedy, `34.7 / 35.2 tok/s` at `T = 0.6` |
| **Qwen3.8-27B** `ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf` + `mtp-Qwen3.8-27B-Q8_0.gguf` | `20.28 GiB` (`17.66` w + `2.00` KV) | `848.6 tok/s` | `11.50 tok/s` | **`19.78 tok/s`** (`87.5%`) | `60.8 / 19.2 / 50.2 tok/s` | `24.2 tok/s` (default prompt, `21.5%`) | `ggml-org` `NVFP4` GGUF (`.scale` folded, `F8_E4M3` head scales → `Q8`) + external `mtp` sibling |
| **Qwen3.8-27B** `unsloth/Qwen3.8-27B-GGUF:Qwen3.8-27B-UD-IQ4_XS.gguf` + `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | `16.10 GiB` (`13.36` w + `2.12` KV) | `1,003.0 tok/s` | **`14.73 tok/s`** | **`22.86 / 22.75 tok/s`** (`80.3%` / `78.3%`) | **`78.5 / 27.1 / 61.5 tok/s`** | **`76.5 / 24.6 / 70.3 tok/s`** | Recommended 27B GGUF (`Q6KP` head); MTP parity `64/64 × 3` greedy & sampled; `DFlash-2` `T=0.6` acceptance `84.2%` JSON / `17.4%` code / `74.6%` math |
| **Qwen3.8-27B** `unsloth/Qwen3.8-27B-GGUF:Qwen3.8-27B-Q8_0.gguf` + `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | `29.79 GiB` (`27.04` w + `2.12` KV) | `1,221.5 tok/s` | `8.11 tok/s` | **`14.42 / 11.95 tok/s`** (`81.6%` / `52.7%`) | **`51.0 / 22.0 / 50.9 tok/s`** | **`52.6 / 36.2 / 46.0 tok/s`** | `94.9%` of the `233.5 GB/s` reference on `M=1`; MTP `Q4_0` sibling auto-discovered (`M=2`, sampled acceptance drops on 8-bit weights) |

### MTP vs `DFlash-2` on 27B
- **`MTP-2` (`--n-draft 1`) is the robust choice on 27B:** `1.5–1.8×` speedup (`1.47–1.78×`; `14.4–22.9 tok/s` greedy / `12.0–22.8 tok/s` `T=0.6` from `8.1–14.7 tok/s` plain `M=1`), greedy acceptance `80.3–87.5%`, sampled acceptance `78.3–86.9%` on 4-bit/`NVFP4` and `52.7%` on `Q8_0`, and **`64/64` exact greedy + sampled parity** on all three prompts.
- **`DFlash-2` is prompt-dependent on 27B:** the ggml-org `dflash-Qwen3.8-27B-{Q4_0,Q8_0}.gguf` drafter is `DFlash2` 5L with **`B = 8`** (taps `[6, 20, 34, 48, 62]`), not the 6L `B = 16` drafter used by 4B/9B/35B. On `UD-IQ4_XS` greedy it accepts `85.2%` on structured JSON (`219/257`, `78.5 tok/s`), `64.7%` on math (`209/323`, `61.5 tok/s`) and only `20.4%` on open-ended code (`150/735`, `27.1 tok/s`, slower than MTP); at `T = 0.6` the acceptance is `84.2%` JSON (`218/259`, `76.5 tok/s`), `74.6%` math (`214/287`, `70.3 tok/s`) and `17.4%` code (`139/798`, `24.6 tok/s`). Exact-token counts on the same three prompts: greedy `256/116/101` and sampled `29/19/33` (JSON/code/math). Keep the `381 MiB` `dflash-Qwen3.8-27B-Q4_0.gguf` / `2.1 GiB` `Q8_0` when you want block-8 JSON/math bursts, otherwise use the `1.4 GiB` `mtp-Qwen3.8-27B-Q4_0.gguf`.

---

## 3. Measured MoE Matrix (`Qwen3.6-35B-A3B` 40L MoE + `Qwen3.5-122B-A10B` 48L MoE, `ctx = 32,768`, `TP = 1`, `256` output tokens)

| Model / Checkpoint | Total Mem (`@32K`) | `pp4096` Prefill | Plain `M=1` | `MTP-2` Greedy / `T=0.6` | `DFlash-2` Greedy JSON / Code / Math | `DFlash-2` `T=0.6` JSON / Code / Math | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…UD-IQ2_M.gguf` | `12.28 GiB` | `4,822.1 tok/s` | **`96.99 tok/s`** | **`140.4 / 136.9 tok/s`** (`95.4%` / `89.6%`) | `122.2` (default prompt, `32.4%`) | `87.7` (`21.1%`) | Fastest single-stream `M=1` in this sweep; `8/256` routed experts |
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…UD-IQ4_XS.gguf` + `ggml-org/Qwen3.6-35B-A3B-GGUF:dflash-Qwen3.6-35B-A3B-Q8_0.gguf` | `18.17 GiB` | **`5,080.7 tok/s`** | **`78.16 tok/s`** | **`105.9 / 103.0 tok/s`** (`79.6%` / `82.1%`) | **`265.9 / 187.7 / 176.9 tok/s`** | **`254.0 / 153.1 / 186.4 tok/s`** | **Recommended GGUF sweet spot**; inline MoE MTP `64/64 × 3` exact (greedy + sampled); `Q6KP` head |
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…UD-Q4_K_M.gguf` | `22.32 GiB` | `4,851.2 tok/s` | `74.92 tok/s` | **`103.9 / 98.9 tok/s`** (`86.9%` / `80.9%`) | `79.5` (`24.2%`) | `96.4` (`33.4%`) | Higher-precision 4/5/6-bit mix with inline MTP |
| **Qwen3.6-35B-A3B** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:…Q8_0.gguf` | `36.42 GiB` | `4,067.1 tok/s` | `65.78 tok/s` | **`87.4 / 84.9 tok/s`** (`80.9%` / `84.2%`) | `74.0` (`28.7%`) | `69.1` (`26.6%`) | Near-lossless 8-bit MoE |
| **Qwen3.6-35B-A3B** `nvidia/Qwen3.6-35B-A3B-NVFP4` (HF dir) | `23.30 GiB` | `4,179.6 tok/s` | **`73.79 tok/s`** | **`102.6 / 102.4 tok/s`** (`82.1%` / `79.0%`) | `236.9 / 220.1 / 161.7 tok/s` | `235.1 / 128.0 / 161.2 tok/s` | Official HF `NVFP4` (per-expert `modelopt`, BF16 `mtp.layers.0` stack); MTP parity `64/64 × 3`; `DFlash` default prompt `73.3` / `64.3 tok/s` (`T=0` / `T=0.6`) |
| **Qwen3.5-122B-A10B** `nvidia/Qwen3.5-122B-A10B-NVFP4` (HF dir) | `78.50 GiB` (`74.87` w + `0.75` KV + `0.73` state) | `1,291.4 tok/s` | **`18.08 tok/s`** | **`28.20 / 27.29 tok/s`** (`88.9%` / `86.1%`) | — | — | **Single-box 122B on 128 GB `sparky1`**; MTP parity `64/64 × 3` greedy (`29.61 / 27.36 / 29.65 tok/s`) and sampled (`28.79 / 26.64 / 28.94 tok/s`) |

### Parity and Correctness Notes (measured, not assumed)
- **`MTP-2` (`n_draft = 1`) is `64/64` exact vs plain `M=1` on every checkpoint and prompt tested** (`4B Q8_0`, `9B NVFP4`, `27B` HF `NVFP4` / `UD-IQ4_XS` / external `mtp-Q8_0`, `35B-A3B` UD-IQ4_XS + HF `NVFP4`, `122B-A10B` HF `NVFP4`), both greedy (`T = 0`) and seeded (`T = 0.6, top_k = 20, top_p = 0.95`).
- **`DFlash-2` (`B = 16` for the 4B/9B/35B 6L drafters, `B = 8` for the 27B 5L drafter; target verified at `M = B`) does not reproduce `M = 1` greedily token-for-token on real weights:** the batched `M = B` GEMM reduction order differs slightly from `M = 1` GEMV, so near-tie argmax positions can flip (e.g. `4B IQ4_XS` greedy `256/67/256` JSON/code/math, `4B Q8_0` `256/97/12`; `9B IQ4_XS` `256/9/35`; `9B Q8_0` `256/9/55`; `27B UD-IQ4_XS` `256/116/101`; `27B` HF `NVFP4` `29/111/44`; `35B-A3B UD-IQ4_XS` `256/212/33`; `35B-A3B` HF `NVFP4` `256/11/33`). Divergences are deterministic, local (the two continuations usually rejoin 1–6 tokens later), and vanish on structured JSON. The toy-model GPU parity tests (`crates/cuda/tests/qwen35_nvfp4_and_spec.rs`) assert bit-exact DFlash greedy/sampled parity because their margins are wide.
- **Prefix-cache replay (`perf_qwen35 --prefix-test --prompt-len 4096`, cached vs cold; every row below is a `--no-draft` run except the MTP row):** `16/16` parity on `9B` (`4,115 / 4,135 = 99.5%` hit, cold `1,111.0 ms` -> cached `44.4 ms`, `25.0×`, `--no-draft`), `27B` HF `NVFP4` (`4,115 / 4,135`, `32.2×`), `35B-A3B UD-IQ4_XS` (`4,115 / 4,135`, `13.3×` `--no-draft` / `32.0×` with MTP), `122B-A10B` HF `NVFP4` (`4,115 / 4,135`, `14.7×`); **`4B Q8_0` is `8/16`** (cached vs cold flips at token 8, `4,115 / 4,135`, `15.7×`, even with `--no-draft`). A restored prompt-end anchor re-cuts the GDN tail chunk, so a near-tie can flip versus a cold prefill with different chunk cuts; chunk-aligned interior anchors and MTP-primed anchors are bit-exact.
- **NIAH (`--niah --prompt-len 32768`, 31.3K tokens):** `pass=true` on `4B Q8_0` (`3,241.9 tok/s` pf / `39.72` dec), `27B UD-IQ4_XS` (`753.6` / `12.51`), `27B` HF `NVFP4` (`31,281` tokens, `641.3` / `10.22`), `27B ggml NVFP4` (`633.4` / `10.05`), `35B-A3B UD-IQ4_XS` (`2,677.2` / `52.34`). `perf_qwen35` encodes its ChatML prompts with `Tokenizer::tokenize_protocol_segment`: the HF tokenizers mark `<think>` / `</think>` `"special": false`, so raw `encode` split them into 6 BPE subtokens (`31,281 -> 31,285` tokens) and left the assistant in an unclosed thought state.

---

## 4. Live HTTP Server Checks (`lunatic-local serve`, `--ctx 32768 --slots 1`, default prompt-lookup/BurstEdit enabled)

| Checkpoint | `T = 0.6` SSE (`top_k=20, top_p=0.95`, `256` tok) | OpenAI `"prediction"` `BurstEdit` (`506`-tok prompt, `256` out) | 2-turn prefix cache | Native `<tool_call>` |
|---|---|---|---|---|
| `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` + `dflash-Qwen3.6-35B-A3B-Q8_0.gguf` | **`133.8 tok/s` E2E** (`139.8` decode, `81.5 ms` TTFT) | **`121.4 tok/s` E2E** (`2.11 s`) | `2,195 ms` → **`462 ms`** (`cached = 4,096 / 4,520`) | `get_weather({"city":"Paris"})` |
| `nvidia/Qwen3.5-122B-A10B-NVFP4` (HF) | `26.7 tok/s` E2E (`27.6` decode, `319.8 ms` TTFT) | `24.9 tok/s` E2E (`10.29 s`) | `10,807 ms` → **`2,812 ms`** (`cached = 4,096 / 4,522`) | `get_weather({"city":"Paris"})` |

- A routed-MoE prompt longer than one `chunk` (`2,048`) anchors its interior chunk boundary (`4,096` tok for a `4,502`-token turn) **after** the MTP priming loop, so the next turn restores it with `mtp_primed = true` and re-primes only the boundary slot; `save_generation_prefix` additionally keeps the prompt-end anchor on `>= 3` prefix slots (`4` on `>= 40 GiB` GPUs/UMA, `1–2` on smaller cards where it is skipped). The engine-level `perf_qwen35 --prefix-test --prompt-len 4096` path hits `4,115 / 4,135 = 99.5%` (`14.7×`, `16/16` parity).
- HF `NVFP4` checkpoints carry a `model.visual.*` tower (`~0.9 GiB` BF16) that is not read during text decode; the 122B metadata also embeds a `5.0 GB` MTP block (`mtp.*`) that is only read during MTP decoding.

---

## 5. Quick-Start Commands

### Option A — HF `NVFP4` safetensors (`Qwen3.5-122B-A10B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`)

```bash
hf download nvidia/Qwen3.5-122B-A10B-NVFP4 --local-dir ~/models/Qwen3.5-122B-A10B-NVFP4
hf download nvidia/Qwen3.6-35B-A3B-NVFP4  --local-dir ~/models/Qwen3.6-35B-A3B-NVFP4
hf download nvidia/Qwen3.8-27B-NVFP4      --local-dir ~/models/Qwen3.8-27B-NVFP4

# `info` estimates footprint without building the cache; the first `serve`/`perf` imports the
# safetensors into `.lunatic-qwen35-v1.{gguf,qsc}` (or `$LUNATIC_QSC_CACHE_DIR/<hash>` for read-only dirs).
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
| `Qwen3.5-4B` `IQ4_XS` | `2,419 MB` (`1.95` body + `0.37` head + `0.11` state) | `87.76 tok/s` | **`212.3 GB/s`** | **`90.9%`** | `96.5 tok/s` |
| `Qwen3.8-27B` HF `NVFP4` | `17,925 MB` (`16.89` body + `0.72` head + `0.32` state) | `11.61 tok/s` | **`208.1 GB/s`** | **`89.1%`** | `13.0 tok/s` |
| `Qwen3.6-35B-A3B` `Q8_0` | `3,143 MB` (`1.62` body + `1.10` MoE + `0.29` head + `0.13` state) | `65.78 tok/s` | **`206.7 GB/s`** | **`88.5%`** | `74.3 tok/s` |
| `Qwen3.8-27B` `UD-IQ4_XS` | `13,778 MB` (`12.84` body + `0.62` head + `0.32` state) | `14.73 tok/s` | **`202.9 GB/s`** | **`86.9%`** | `16.9 tok/s` |
| `Qwen3.6-35B-A3B` `UD-Q4_K_M` | `2,685 MB` (`1.63` body + `0.63` MoE + `0.29` head + `0.13` state) | `74.92 tok/s` | **`201.1 GB/s`** | **`86.1%`** | `87.0 tok/s` |
| `Qwen3.6-35B-A3B` `UD-IQ4_XS` | `2,545 MB` (`1.63` body + `0.49` MoE + `0.29` head + `0.13` state) | `78.16 tok/s` | **`198.9 GB/s`** | **`85.2%`** | `91.7 tok/s` |
| `Qwen3.8-27B` ggml `NVFP4` | `16,971 MB` (`16.02` body + `0.64` head + `0.32` state) | `11.50 tok/s` | **`195.2 GB/s`** | **`83.6%`** | `13.8 tok/s` |
| `Qwen3.5-9B` `IQ4_XS` | `4,446 MB` (`3.75` body + `0.59` head + `0.11` state) | `48.41 tok/s` | **`215.2 GB/s`** | **`92.2%`** | `52.5 tok/s` |
| `Qwen3.6-35B-A3B` HF `NVFP4` | `2,388 MB` (`1.40` body + `0.57` MoE + `0.29` head + `0.13` state) | `73.79 tok/s` | **`176.2 GB/s`** | **`75.5%`** | `97.8 tok/s` |
| `Qwen3.5-9B` `NVFP4` GGUF | `4,264 MB` (`3.57` body + `0.59` head + `0.11` state) | `40.85 tok/s` | **`174.2 GB/s`** | **`74.6%`** | `54.8 tok/s` |
| `Qwen3.6-35B-A3B` `UD-IQ2_M` | `1,786 MB` (`1.14` body + `0.32` MoE + `0.20` head + `0.13` state) | `96.99 tok/s` | **`173.2 GB/s`** | **`74.2%`** | `130.8 tok/s` |
| `Qwen3.5-122B-A10B` HF `NVFP4` | `13,124 MB` (`9.24` body + `2.04` MoE + `1.53` head + `0.32` state) | `18.08 tok/s` | **`237.3 GB/s`** | **`101.6%`** | `17.8 tok/s` |

- Dense `Q8_0` and `IQ4_XS` / `UD-IQ4_XS` trunks sit at **`87–97%`** of the physical LPDDR5x ceiling (`203–226 GB/s`). Low-bit `NVFP4` and `UD-IQ2_M` trunks reach `173–208 GB/s` (`74–89%`) per `M=1` token because 4-bit block dequantization (`e4m3` per-16 scales, 32-byte NVFP4 blocks) is instruction-bound rather than purely load-bound on 48 SMs.
- The `122B-A10B` HF `NVFP4` run measures `237.3 GB/s` effective, i.e. **slightly above** the `233.5 GB/s` 48-SM `uint4 __ldcs` microbenchmark — wide streaming reads in the GEMV kernels reach ~`240 GB/s` on this part, so treat `233.5 GB/s` as a conservative reference rather than an absolute cap.
- At `MTP-2` (`M = 2` verify) each MoE step re-reads `body + 2 × active_experts` (`~2.0–2.7 GB` for `35B-A3B`), giving the observed `1.45–1.65×` over plain `M=1`; `DFlash-2` `B = 16` verify moves `~4–8×` the `M = 1` expert payload per round, which is why acceptance above ~`60%` is required to beat plain `M=1` on GB10.

---

## 7. Multi-Slot Batching on CUDA `TP = 1` (`--slots 1..64`)

`Qwen35Cuda` keeps the single-slot (`--slots 1`, the default) arena untouched and allocates a **separate batched arena** for `--slots 2..64` (`LUNATIC_SLOTS`, set by `serve --slots N`): its own KV, GDN conv and GDN state per slot, `num_slots() = min(LUNATIC_SLOTS, chunk)`. One batched wave decodes `B` rows in a single `M = B` trunk pass through the existing split-K decode attention and the fused GDN `m1` kernels, with per-row sampling/argmax. Metal, Vulkan and `TP = 2` stay single-slot (`LUNATIC_SLOTS` is ignored at `TP = 2`).

A batched wave whose `B` is a graph bucket (`B ∈ {2, 4, 8, 16, 32, 64}`) replays the captured trunk graph; any other width runs graphless, and so does the first wave of a bucket (the next wave of that bucket captures). `Q35_NO_GRAPH=1` disables capture and replay, including the c=1 `M=1` decode graph. The batched arena holds its GDN recurrent state in FP16 by default (`LUNATIC_GDN_FP16_STATE=0` forces FP32); the c=1 arena keeps FP32 on GB10 and `--slots 1` is unchanged, but `LUNATIC_GDN_FP16_STATE=1` flips the c=1 GDN state to FP16 as well (the automatic default only does that on tight `< 20 GiB` cards).

```bash
M=~/models/Qwen3.6-35B-A3B-MTP
./target/release/lunatic-local info $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --ctx 32768 --slots 16   # 30.35 GiB
./target/release/lunatic-local serve $M/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --slots 16 --ctx 32768 --no-draft --host 127.0.0.1 --port 8080
```

Measured on `sparky1` (`GB10`, `sm_121a`, `TP = 1`, `ctx = 32,768`, `temperature: 0`, `128` output tokens, distinct ~170-token prompts per request over `/v1/completions` SSE, `--no-draft` because batched rows never use the draft):

| `--slots` | C | aggregate tok/s | per-stream decode tok/s | mean TTFT |
|---:|---:|---:|---:|---:|
| `16` — `35B-A3B UD-IQ4_XS` | `1` | `81.9` | `88.0` | `105 ms` |
| `16` | `2` | `131.2` | `72.9` | `194 ms` |
| `16` | `4` | `204.4` | `60.3` | `379 ms` |
| `16` | `8` | `293.3` | `46.7` | `749 ms` |
| `16` | `16` | **`301.6`** | `24.2` | `1,490 ms` |
| `32` | `16` | `302.1` | `24.3` | `1,501 ms` |
| `32` | `32` | `365.0` | `14.5` | `2,290 ms` |
| `64` (`--ctx 16384`) | `16` | `302.2` | `24.3` | `1,496 ms` |
| `64` (`--ctx 16384`) | `32` | `365.7` | `14.5` | `2,283 ms` |
| `64` (`--ctx 16384`) | `64` | **`469.9`** | `10.7` | `5,397 ms` |
| `8` — `122B-A10B` HF `NVFP4` | `1` | `19.5` | `20.7` | `379 ms` |
| `8` | `2` | `22.2` † | `16.3` | `731 ms` |
| `8` | `4` | `43.7` † | `14.9` | `1,453 ms` |
| `8` | `8` | **`67.2`** | `11.5` | `2,918 ms` |
| `8` | `16` | `70.7` | `11.3` | `9,550 ms` (`≥ slots` → two waves) |

> `†` one greedy row hit EOS before `128` tokens (`183` / `439` tokens emitted instead of `256` / `512`), so those two rates read low. `--slots 1..64` is the supported range (what `catalog` / `probe` advertise) and matches the engine cap (`MAX_BATCH_ROWS = 64`); `--slots 32` and `--slots 64` also spot-check the 35B's `Q6KP` `16`-row head chunks and the 122B's `gqa_rep > 8` attention batching.

- **Graphs + FP16 batched GDN state (`C = 16` on the 35B: `269.1 → 301.6 tok/s`, `+12%`):** ablating each switch on the same server gives `294.6` with `Q35_NO_GRAPH=1` (a `B = 16` graph replay saves `~1.2 ms` per wave) and `276.4` with `LUNATIC_GDN_FP16_STATE=0`, so the FP16 batched state carries most of the gain and graphs add `2–4%` at `C = 8..16`.
- **`35B-A3B` scales `3.7×` to `C = 16`** (`82 → 302 tok/s`), `365 tok/s` at `C = 32` and `470 tok/s` at `C = 64` (`--slots 64 --ctx 16384`); **`122B-A10B` scales `3.4×` to `C = 8`** (`19.5 → 67 tok/s`). The 35B `Q6_K` `Q6KP`-screened `lm_head` runs batched (the screen takes at most `16` rows per launch, so `B > 16` loops over chunks); the 122B `gqa_rep > 8` split-K decode attention (`q4_qsa_attn_splitk_part`) and its HF `NVFP4` head batch too.
- **Slot memory is two arenas (`info`):** the c=1 arena always holds 1 KV slot and a 5-bank FP32 GDN ring; each batched slot adds 1 KV slot, an FP16 GDN bank and an equal-sized prefix snapshot copy. `--ctx 32768 --slots 16` on the 35B reads `30.35 GiB` (`16.95` weights + `11.69` KV for `17` KV slots + `1.23` state + `0.48` fixed) vs `18.41 GiB` at `--slots 1`, `--slots 64 --ctx 16384` reads `43.81 GiB`, and `--slots 8` on the 122B reads `85.66 GiB`. The FP16 batched state (`-½` bank) and the snapshot copy (`+½` bank) net out to the same `state` total as the earlier FP32 accounting, so the `info` totals are unchanged; `LUNATIC_NO_BATCH_PREFIX=1` drops the copies at run time but `info` still counts them, and `LUNATIC_GDN_FP16_STATE=0` doubles each batched slot's GDN state versus the `info` figure (`info` assumes FP16 batched state). `probe`/`catalog` use their own conservative constants (`kv_bytes_per_tok` `40,960` vs the real `~22.5 KB/token`), so `probe --slots 64 --ctx 32768` estimates higher than `info`.
- **Prefill is serial per slot**, so **TTFT grows with the burst, not down**: a `16`-request burst of `~170`-token prompts at `C = 16` waits `1.49–1.51 s` for first token versus `105 ms` at `C = 1` (one `LUNATIC_NO_BATCH_PREFIX=1` run read `1,160 ms`; a `16`-request burst of `15.6K`-token prompts was `72.4 s` ≈ `16 × 4.5 s` in the design-time sweep, and neither graphs nor the FP16 state change prefill). `--slots 16` therefore raises throughput but makes long-prompt bursts *slower to first token* than `--slots 1`; do not use it to lower TTFT. `serve` also queues beyond the slot count (the 122B `C = 16` row above ran as two `8`-request waves).
- **Per-slot prompt reuse:** each batched slot keeps a snapshot of its conv + GDN state after its last prefill. A batched admit restores that snapshot and prefills only the suffix when the new prompt is an **exact extension** of the slot's cached prompt tokens (`ids.starts_with(cached)`, `cached` at least `16` tokens, `ids.len() > cached.len()`); otherwise the slot state is zeroed and the prompt is prefilled from `0`. `serve`'s batcher asks `batched_slot_hint(ids, &free_slots)` so a follow-up turn lands on the slot holding its prefix; only the previous *prompt* is restored, so the previous turn's generated tokens are re-prefilled. `LUNATIC_NO_BATCH_PREFIX=1` disables the snapshots and the reuse. A reuse hit starts the suffix prefill at `pos0`, so the suffix's `chunk` boundaries differ from a cold prefill — as with the c=1 anchors, exact token equality with a cold prefill is not guaranteed on real weights. Measured (3.8K-token prompts, `max_tokens 16`): two interleaved conversations (`T = 0`, batched path) drop turn-2/3 TTFT from `1,863 ms` (reuse off, `LUNATIC_NO_BATCH_PREFIX=1`) to `~100 ms`, and a lone sampled request (`T = 0.6`, `--no-draft`, which runs batched) from `939 ms` to `55 ms`. Batched rows report per-slot snapshot hits in `x-lunatic-prefix-hit` / `x-lunatic-prefix-reason: prefix-hit`, OpenAI `usage.prompt_tokens_details.cached_tokens`, and Anthropic `usage.cache_read_input_tokens` (cold batched rows report `disabled` / `0`).
- **The single-slot path is not perturbed:** lone requests (greedy, or sampled with a draft loaded; with a draft, a sampled request only joins a wave once another request is queued) keep the MTP draft and the GPU prefix anchors (`35B-A3B` + MTP at `--slots 16`: lone `96`-token chat decode `114.2 tok/s` vs `114.5 tok/s` at `--slots 1` and `89.0 tok/s` with `--no-draft`; a `5,065`-token turn-2 still restored `cached = 4,096` after a 2-request batched wave, while at `--slots 1` those two requests clobbered the c=1 arena and the same turn re-prefilled cold). Batched rows never consult the draft or the c=1 prefix cache.
- **Batched waves are not bit-identical to `M = 1`:** the wider GEMM/MoE reduction order flips near ties. Greedy `128`-token completions of the same prompt matched serial `7/32` (identical for the first `92–515` characters, then diverging in the thinking block); a low-entropy "list the numbers" prompt matched `13/16`, and `32/32` rows answered their own prompt (no slot mix-up). Pass `--no-draft` for the plain `M = 1` measurement; with a draft loaded, greedy batched rows still decode without it.
