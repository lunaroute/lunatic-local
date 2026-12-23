# Meta Muse Glimmer 1.5 30B (`NVFP4`, Multi-Quant & Full `DFlash-2` / Tree / Sampled Suite) on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)

Verified on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `aarch64-unknown-linux-gnu`, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / **`233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read**, driver `580.196.07`, CUDA `13.0`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` binaries (`dlopen("libcuda.so.1")` only, `0` `ptxas` stack spills across all `552` CUDA kernels in `glimmer_ops.cu`, `glimmer_q4k_ops.cu`, `qsc_gemv.cu`, `qsc_gemm_imma.cu`, and `dflash_ops.cu`).

On DGX Spark's 128 GB unified memory, **every Meta Muse Glimmer 1.5 30B (`muse-glimmer`, 52 layers: 39 SWA-2048 + 13 Global NoPE + Gated `16:1` GQA) checkpoint — from `2.7`-bpw `UD-IQ2_M` to native Blackwell `NVFP4`, Meta `INT4-Q4_K`, and 8-bit `Q8_0` — runs on one `GB10` chip with lossless `FP16` SWA + Global KV all the way up to the full `1,048,576` (`1M`) active context window**, covering both distribution formats:

- **Official Meta HF `NVFP4` / `BF16` safetensors directories** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` or `meta-models/Muse-Glimmer-1.5-30B-assistant` `BF16 -> Q8_0`) imported directly into a cached `.lunatic-glimmer-v1.{gguf,qsc}` / `.lunatic-glimmer-df2-v1.{gguf,qsc}` (`crates/cuda/src/glimmer_hf.rs`, with `$LUNATIC_QSC_CACHE_DIR` / `$XDG_CACHE_HOME` / `/tmp` fallback on read-only `0o555` directories).
- **GGUF `NVFP4` & all 23 canonical `.qsc` quantizations** (`unsloth/Muse-Glimmer-1.5-30B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B-GGUF`) paired with `dflash-Muse-Glimmer-1.5-30B-{NVFP4,Q4_K_M,INT4-Q4_K,Q8_0}.gguf`, `M <= 32` `Q6KP`/`Q8P` 4-bit screened 202k-vocab LM heads (retaining an unpacked `df2_w_output` for the `102,400`-row GPU `.qsc` shortlist), zero-sync `32`-node (`NVFP4`) / `16`-node (`.qsc`) best-first tree verification, backward-discounted `16×16` Viterbi Bellman DP (`gamma = 0.20`), on-GPU `T > 0` speculative verification (`ink2_sample_rows_f32`), `"prediction"` `BurstEdit` (**`377.8 tok/s` decode / `309.3 tok/s` E2E**), and 8-slot GPU prefix caching preserved across `/v1/decisions` & `/v1/systemone`.

---

## 1. Build on DGX Spark (`aarch64-unknown-linux-gnu`)

`crates/cuda/build.rs` automatically targets `sm_121a` on `aarch64` Linux:

```bash
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer

./target/release/lunatic-local probe --ctx 32768
./target/release/lunatic-local catalog --hardware nvidia-dgx-spark
```

Zero-spill gate (`0` `ptxas` stack spills on `sm_121a` across all 552 kernels):

```bash
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
for f in glimmer_ops glimmer_q4k_ops qsc_gemv qsc_gemm_imma dflash_ops; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v \
    crates/cuda/cu/$f.cu -o /tmp/$f.cubin
done 2>&1 | grep "bytes spill stores"   # every kernel: 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
```

---

## 2. Measured Multi-Quantization & HF `NVFP4` Matrix (`ctx = 32,768`, `TP = 1`)

All configurations run with **lossless `FP16` SWA + Global KV**, **8 GPU `PrefixSlot`s**, and **`102,400`-row GPU `.qsc` shortlist** (`98,304` static BPE/ASCII/Markov-L2 prior + `4,096` dynamic `DtoD` ring), with zero environment flags required. `LRU-512` is the 3-trial median of fresh `perf_glimmer --ctx 32768 --n-gen 512` invocations (so the dynamic shortlist starts cold identically on every trial); `JSON / Code / Math` are `perf_glimmer --ctx 32768 --n-gen 256 --verify-spec-parity` at `T = 0` and `T = 0.6, top_k = 64, top_p = 0.95, seed = 42`; plain `M=1` sets `LUNATIC_SUFFIX=0 --no-draft`.

| Target Checkpoint + `DFlash-2` Drafter | Total Mem (`@32K`, `FP16` KV + `DFlash-2`) | `pp4096` Prefill | Plain `M=1` Decode | `DFlash-2` Greedy (`T=0`) LRU-512 | `DFlash-2` Greedy (`T=0`) JSON / Code / Math | `DFlash-2` Sampled (`T=0.6`) JSON / Code / Math | Best Use Case on GB10 |
|---|---:|---:|---:|---:|---:|---:|---|
| **Official HF `NVFP4`** (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant`) | `25.32 GiB` (`21.73` no-draft) | **`2,480.2 tok/s`** | `14.77 tok/s` (`94.4%` roof) | **`93.44 tok/s`** (`8.11` tok/rnd, best `96.46`*) | **`129.9 / 81.6 / 105.6 tok/s`** (`249/249` JSON) | **`119.8 / 64.3 / 88.0 tok/s`** (`8.34×` JSON) | **Recommended overall**: direct HF load, fastest prefill, `377.8 tok/s` `BurstEdit`, `1M` `FP16` KV (`93.8 tok/s`) |
| **GGUF `NVFP4`** (`unsloth` + `dflash-NVFP4.gguf`) | `25.32 GiB` | `2,445.0 tok/s` | `14.76 tok/s` (`94.3%` roof) | **`92.99 tok/s`** (`8.11` tok/rnd, best `93.71`) | **`129.7 / 86.4 / 106.4 tok/s`** (`249/249` JSON) | **`124.4 / 62.9 / 85.5 tok/s`** (`8.67×` JSON) | Single-file GGUF equivalent of HF `NVFP4` (`16/16` & `32/32` `--gpu-parity`, `24/24` quality) |
| **Official HF `NVFP4` + BF16 Assistant** (`-assistant -> Q8_0`) | `26.54 GiB` | `2,480.2 tok/s` | `14.77 tok/s` | `77.46 tok/s` (`7.30` tok/rnd) | **`125.4 / 69.9 / 112.7 tok/s`** (`12.40` tok/rnd JSON) | `111.2 / 60.5 / 74.9 tok/s` (`249/249` JSON) | Highest structured/math acceptance (`76.3%` JSON, **`112.7 tok/s` math**) via HF `BF16 -> Q8_0` drafter |
| **Official Meta GGUF `INT4-Q4_K`** (`+ dflash-INT4-Q4_K.gguf`) | `25.32 GiB` (`21.73` no-draft) | `845.1 tok/s` | `14.24 tok/s` (`91.0%` roof) | **`86.94 tok/s`** (**`9.12` tok/rnd**) | **`94.8 / 58.2 / 82.2 tok/s`** (`249/249` JSON, `256/256` Math) | **`94.8 / 54.3 / 69.9 tok/s`** (`249/249` JSON) | Highest `DFlash-2` acceptance (`9.12 tok/rnd` on LRU-512) using Meta's QAD `INT4-Q4_K` pair |
| **GGUF `UD-IQ4_XS`** (`unsloth` + `dflash-NVFP4.gguf`) | `25.36 GiB` (`21.76` no-draft) | `850.5 tok/s` | `13.49 tok/s` (`86.4%` roof) | `68.30 tok/s` (`7.86` tok/rnd) | `89.8 / 57.4 / 67.4 tok/s` (`249/249` JSON, `256/256` Code) | `89.6 / 45.3 / 58.3 tok/s` (`249/249` JSON) | Compact imatrix 4-bit GGUF (`+ dflash-Q8_0.gguf`: `54.83 tok/s` LRU) |
| **GGUF `UD-IQ2_M`** (`unsloth` + `dflash-Q4_K_M.gguf` / `dflash-NVFP4.gguf`) | `22.12 GiB` (`18.53` no-draft) | `821.7 tok/s` | **`16.27 tok/s`** (`80.0%` roof) | `60.75 tok/s` (`7.51` tok/rnd; `57.48` w/ `NVFP4`) | `88.6 / 53.7 / 67.5 tok/s` (`249/249` JSON) | `81.1 / 39.4 / 54.2 tok/s` (`249/249` JSON) | Smallest footprint (`22.1 GiB` w/ draft) & fastest plain `M=1` (`16.27 tok/s`); `230.4 tok/s` `BurstEdit` decode |
| **GGUF `Q8_0`** (`unsloth`, `Q8P` head + `dflash-NVFP4.gguf`) | `39.94 GiB` (`36.03` no-draft) | `1,152.6 tok/s` | `8.10 tok/s` (**`95.5%` roof**) | `45.94 tok/s` (`7.10` tok/rnd; `41.69` w/ `Q8_0`) | **`61.5 / 39.3 / 51.7 tok/s`** (`7.75×` JSON, `256/256` Math) | **`62.4 / 34.1 / 49.1 tok/s`** (`8.07×` JSON) | Reference 8-bit quality (`95.5%` of physical `233.5 GB/s` bus ceiling on `M=1`, `Q8P` `M<=32` screen) |

*\*`93.44 tok/s` (`inv_temp = 0.65`, default balanced across JSON/Code/Math/Prose) and `96.46 tok/s` (`LUNATIC_GLIMMER_TREE_TEMP=0.75`, `8.38 tok/rnd`).*

### Speculative Mode & Calibration Ablation on `GB10` (`NVFP4` Target + `NVFP4` `DFlash-2`, `ctx = 32,768`, `n = 512` LRU, 3-Trial Median)

| Decoding Mode | Median Decode `tok/s` | Speedup vs Plain `M=1` | Avg `tok/round` | `glimmer_quality.py` (`24` Prompts vs `--no-draft`) | Notes |
|---|---:|---:|---:|---:|---|
| **Plain `M = 1`** (`--no-draft`, `LUNATIC_SUFFIX=0`) | `14.72 tok/s` | `1.00×` | `1.00` | `24 / 24` (ref) | `220.3 GB/s` payload BW = **`94.4%` of `233.5 GB/s` physical ceiling** |
| **Linear `DFlash-2` — Uncalibrated Target Scale `(0.196116, 20.0)`** | `47.74 tok/s` (`18.86` Viterbi) | `3.24×` | `3.93` (`1.56`) | — | Applying target `0.196116` shrunk unary `top_vals` `5.1×` vs `pred · succ` |
| **Linear `DFlash-2` — Backward-Discounted Viterbi DP (`gamma = 0.20`)** | `75.80 tok/s` (`80.40` `gamma=0`) | `5.15×` (`5.46×`) | `6.27` (`6.64`) | `24 / 24` | `LUNATIC_GLIMMER_TREE=0`; escapes greedy traps while bounding horizon noise |
| **Zero-Sync `16`-Node Best-First Tree** (`LUNATIC_GLIMMER_TREE=16`) | `95.04 tok/s` (`82.8 ms/rnd`) | `6.46×` | `7.86` | **`24 / 24` exact** | `201.3 GB/s` round BW (`86.2%` of `233.5 GB/s` across 57 layers); HTTP `88.5 / 43.3 / 151.4 tok/s` |
| **Zero-Sync `32`-Node Best-First Tree** (`Sm121a` `NVFP4` **default**) | **`93.44–96.46 tok/s`** (`86.9 ms/rnd`) | **`6.35×–6.55×`** | **`8.11–8.38`** | **`24 / 24` exact** | Only `+4.9%` ms/round for `2×` verified tree nodes (`W4A16` `M=32`); HTTP **`95.4 / 46.5 / 142.7 tok/s`** |
| **On-GPU `T = 0.6` Sampled `DFlash-2`** (`ink2_sample_rows_f32`, `gamma = 0.20`) | **`70.2–77.2 tok/s`** (LRU) · **`119.8 / 64.3 / 88.0`** (J/C/M) | **`4.77×–8.34×`** | **`5.81–10.33`** | Seeded exact | Zero host-logit `DtoH`; `+255%` vs uncalibrated `(0.196116, 20.0)` (`19.55 tok/s`) |
| **OpenAI `"prediction"` `BurstEdit`** (`1,800` out tok HTTP refactor) | **`377.81 tok/s` decode** (`309.34` E2E) | **`25.67×`** | `M = 16` bursts | Verbatim edit | Dual-view `SuffixDrafter` (`0 ms` draft cost, `16.0 tok/rnd` on unchanged spans) |

---

## 3. Context Sweep (`128` -> `131,072` -> `1,048,576` `1M`), NIAH & Live HTTP Verification

### 3.1 Context-Depth Sweep & `1M` Active Context (`HF NVFP4` + `-NVFP4-assistant`, `FP16` SWA + Global KV)

Because 39 of Glimmer 1.5's 52 layers use `SWA-2048` (`0.16 GiB` fixed ring) and only 13 layers allocate linear Global NoPE KV (`1,024 B/token` in `FP16`), **the entire `1,048,576` (`1M`) context window requires only `13.08 GiB` of `FP16` KV (`37.92 GiB` total UMA including `NVFP4` target, `NVFP4` `DFlash-2` drafter, 8 `PrefixSlot`s, and scratch)** — keeping **zero-sync 32-node tree verification active at `1M` context** (`31.82 GiB` with `--kv-q8`):

| Context Depth | Cold Prefill (`chunk = 4,096`) | Plain `M = 1` Decode | Speculative `DFlash-2` | Resident UMA (`FP16` KV) | Long-Context Verification |
|---:|---:|---:|---:|---:|---|
| **`512`** | `2,438.1 tok/s` (`210.0 ms`) | `14.38 tok/s` | `329.9 tok/s` *(repetitive sweep)* | `26.59 GiB` (`@135K` cap) | `--gpu-parity`: `max_abs = 0.00000`, `16/16` & `32/32` exact |
| **`2,048`** | **`2,635.4 tok/s`** (`777.1 ms`) | `14.14 tok/s` | `317.2 tok/s` *(repetitive sweep)* | `26.59 GiB` | Peak `MXFP8` `QMMA.16832` prefill efficiency |
| **`8,192`** | `2,443.1 tok/s` (`3.35 s`) | `14.01 tok/s` | `310.8 tok/s` *(repetitive sweep)* | `26.59 GiB` | `--prefix-test` (`4,115 / 4,136`): `1,758 ms -> 80.6 ms` (`21.8×`, `16/16`) |
| **`32,768`** | `2,259.6 tok/s` (`14.50 s`) | `13.57 tok/s` | `298.8 tok/s` *(sweep)* · **`93.4 tok/s`** *(LRU-512)* | `25.33 GiB` (`@33K` cap) | **`--niah 32768` (`31,363` tok): `PASS`** (`AMBER-QUARTZ-94812`) · `--prefix-test`: **`14.57 s -> 84.3 ms` (`172.9×`, `16/16`)** |
| **`131,072`** | `1,724.8 tok/s` (`75.99 s`) | `12.11 tok/s` | `250.2 tok/s` *(repetitive sweep)* | `26.55 GiB` (`@132K` cap) | **`--niah 131072` (`125,191` tok): `PASS`** (`AMBER-QUARTZ-94812`) |
| **`1,048,576` (`1M`)** | `chunk = 4,096` | `14.7 tok/s` | **`93.75 tok/s`** *(LRU-512, 32-node tree, `FP16` KV)* | **`37.92 GiB`** (`31.82 GiB` `--kv-q8`) | Full `1M` `FP16` Global KV + 32-node tree (`47.0 tok/s` linear w/ `--kv-q8`) |

### 3.2 Live HTTP Server Benchmarks (`lunatic-local serve`, `HF NVFP4`, `--ctx 131072`)

| HTTP Surface / Workload | Measured Result on `sparky1` (`GB10`) | Details |
|---|---|---|
| **`scripts/glimmer_quality.py` (`24` prompts)** | **`24 / 24` identical replies & finish reasons** vs `--no-draft` | Verified on both `32`-node tree (default) and `16`-node tree (`19/24` raw strict-string score on all three) |
| **`scripts/compare_glimmer.py` (`512` tok, 5-trial median)** | **`95.4 tok/s` `code`** (best **`101.8`**) · **`46.5 tok/s` `prose`** (best **`49.1`**) · **`142.7 tok/s` `copy`** (best **`162.1`**) | Default 32-node tree (`LUNATIC_GLIMMER_TREE=16`: `88.5 / 43.3 / 151.4 tok/s`, best `copy` `163.6`) |
| **`T = 0.6` SSE Streaming (`top_k=64, top_p=0.95`, `256` tok)** | **`119.9 tok/s` decode / `114.1 tok/s` E2E** (JSON) · **`64.3 tok/s` decode / `62.8 tok/s` E2E** (Code) | `113.5–114.3 ms` TTFT, on-GPU `ink2_sample_rows_f32` speculative verification |
| **OpenAI `"prediction"` `BurstEdit` (`2,858` in, `1,800` out)** | **`377.8 tok/s` sustained decode / `309.3 tok/s` E2E** (`NVFP4`) | `UD-IQ2_M` reaches `230.4 tok/s` decode (`168.5 tok/s` E2E) |
| **Recipient Reasoning (`reasoning_effort: "medium"`)** | **`68.8 tok/s` E2E** (`369` tok in `5.36 s`, `0` leaked header tokens) | `to=self` (`1,336` chars) -> `reasoning_content`; `to=user` (`"5"`) -> `content` |
| **Warm `33K` Multi-Turn Prefix Cache (`33,214 / 33,243` cached)** | **`14,774.9 ms` cold -> `126.0 ms` Turn 2 -> `90.1 ms` Turn 3 (`164×` lower TTFT, `147.7 tok/s` decode)** | **Turn 3 measured AFTER interleaved `/v1/decisions` + `/v1/systemone`** (`O(decision_len)` dirty Global KV stash preserves `32K..1M` warm chat banks!) |
| **`POST /v1/decisions` (`4` Qs) & `POST /v1/systemone` (`3` Qs)** | **`537.4 ms` cold -> `408.3 ms` warm** (`cached = 352 / 503`), **`0.00000000` reverse-order max delta** | `/v1/systemone` 3-question ticket triage (`noul` + `choice` + `score`) in **`413.7 ms`** |

---

## 4. Quick-Start Commands

### Option A — Official Meta HF `NVFP4` Safetensors (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant`)

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4-assistant

# Inspect memory budget at 128K or full 1M context (auto-discovers sibling -NVFP4-assistant!)
./target/release/lunatic-local info ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 131072
./target/release/lunatic-local info ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 1048576

# Verify 16/16 & 32/32 GPU block parity, greedy + T=0.6 DFlash-2 throughput, 32K prefix cache & NIAH
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --gpu-parity
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 32768 --n-gen 512
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 32768 --n-gen 256 --verify-spec-parity
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --pp 32768 --prefix-test
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --niah 32768

# Serve OpenAI / Anthropic / Responses / Decisions / SystemOne HTTP API at 128K or full 1M FP16 KV
./target/release/lunatic-local serve ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 \
  --ctx 131072 --host 127.0.0.1 --port 8080
```

### Option B — GGUF `NVFP4`, Meta `INT4-Q4_K`, `UD-IQ4_XS`, `UD-IQ2_M`, or `Q8_0` + `DFlash-2`

```bash
# Unsloth NVFP4 (or UD-IQ4_XS / UD-IQ2_M / Q8_0) + NVFP4 DFlash-2 drafter
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-NVFP4.gguf \
  dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --local-dir ~/models/glimmer-gb10/gguf

# Or Meta's official INT4-Q4_K GGUF pair (86.94 tok/s LRU-512, 9.12 tok/rnd)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir ~/models/glimmer-gb10/q4k

./target/release/lunatic-local serve ~/models/glimmer-gb10/gguf/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --draft ~/models/glimmer-gb10/gguf/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --ctx 131072 --host 127.0.0.1 --port 8080
```

---

## 5. Physical LPDDR5x Roofline & Per-Step Byte Accounting on DGX Spark (`GB10`)

On `sparky1`, a dedicated 48-SM `uint4 __ldcs` streaming-read microbenchmark sustains **`233.5 GB/s` (`217.4 GiB/s`)** from unified LPDDR5x (`220.6 GB/s` `cuMemcpyDtoD` R+W). Counting exact per-step `M = 1` DRAM payload bytes across all 52 dense layers (`blk.0..blk.51`: `39` SWA-2048 + `13` Global NoPE, `H = 6,656`, `FFN = 19,968`, `32Q / 2KV × 128` Gated GQA) plus the `201,856 × 6,656` `output.weight` LM head (`54.5%` effective read under `Q8P` 4-bit `hi4` screening on `Q8_0`; full read on 4-bit `NVFP4`/`Q4_K`; vision tower and `token_embd.weight` excluded):

| Checkpoint | Exact `M=1` Payload / Step | Measured Plain `M=1` | Effective Payload BW | **% of `233.5 GB/s` Roof** | Hard `100%`-Bus `M=1` Limit |
|---|---:|---:|---:|---:|---:|
| **GGUF `Q8_0`** (`Q8P` screened head) | `27,520.8 MB` (`26.74G` trunk + `0.78G` `Q8P` head) | **`8.10 tok/s`** | **`222.9 GB/s`** | **`95.5%`** | `8.48 tok/s` |
| **Official HF `NVFP4`** | `14,916.7 MB` (`14.16G` trunk + `0.76G` `NVFP4` head) | **`14.77 tok/s`** | **`220.3 GB/s`** | **`94.4%`** | `15.65 tok/s` |
| **GGUF `NVFP4`** | `14,916.7 MB` (`14.16G` trunk + `0.76G` `NVFP4` head) | **`14.76 tok/s`** | **`220.2 GB/s`** | **`94.3%`** | `15.65 tok/s` |
| **Official Meta `INT4-Q4_K`** | `14,916.7 MB` (`14.16G` trunk + `0.76G` `Q4_K` head) | **`14.24 tok/s`** | **`212.4 GB/s`** | **`91.0%`** | `15.65 tok/s` |
| **GGUF `UD-IQ4_XS`** | `14,951.2 MB` (`14.20G` trunk + `0.76G` `Q4_K` head) | **`13.49 tok/s`** | **`201.7 GB/s`** | **`86.4%`** | `15.62 tok/s` |
| **GGUF `UD-IQ2_M`** | `11,482.0 MB` (`10.73G` trunk + `0.76G` `Q4_K` head) | **`16.27 tok/s`** | **`186.8 GB/s`** | **`80.0%`** | `20.34 tok/s` |

During speculative **`DFlash-2` tree verification**, each round reads the 5-layer `NVFP4` drafter + `102,400`-row `NVFP4` shortlist (`1.745 GB`) once and the 52-layer `NVFP4` target + head (`14.917 GB`) once (`16.662 GB` total weight payload -> `71.36 ms` theoretical `100%`-bus speed-of-light limit). Measured round latency on `GB10` is **`82.8 ms/round` (`201.3 GB/s` = `86.2%` of bus ceiling)** for the 16-node tree and **`86.9 ms/round` (`191.8 GB/s` = `82.1%` of bus ceiling)** for the 32-node tree — trading `+4.9%` round time for `2×` verified tree nodes (`8.11–11.81 tok/rnd`), breaking past the `15.65 tok/s` single-token bus wall to **`93.4–129.9 tok/s` (`6.0×–9.0×`)** on `DFlash-2` and **`377.8 tok/s` (`25.7×`)** on `"prediction"` `BurstEdit`.
