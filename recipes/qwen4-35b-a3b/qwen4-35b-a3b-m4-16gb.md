# Qwen4-35B-A3B (`UD-IQ1_M` + `DFlash-2`) on 16 GiB Apple M4 & M1–M6+ Scaling Guide

This recipe documents serving 40-layer **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_M` + `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`) completely resident inside a **16 GiB Apple M4 (`10-core GPU`, `11.84 GiB` Metal working set, Metal 4)**, alongside the runtime scaling matrix across **M1 through M6+ (`Base`, `Pro`, `Max`, `Ultra`, `16 GiB` to `512+ GiB`)**.

---

## 1. Checkpoints & Memory Budget on 16 GiB Apple M4

- **Trunk (Shard 1):** `unsloth/Qwen4-35B-A3B-GGUF` → `UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf` (`9.81 GiB` GPU weights: `IQ2_XXS` `4.64 GiB`, `IQ2_XS` `1.73 GiB`, `Q4_K` `1.33 GiB`, `IQ1_M` `0.88 GiB`, `IQ2_S` `0.64 GiB`, `Q5_K` `0.26 GiB`, `Q8_0` `0.18 GiB`)
- **Engram PLE (Shard 2):** `UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf` (`10.73 GiB` `IQ4_NL`, `0 GiB` wired GPU RAM; automatically streamed via `pread` + `F_NOCACHE` + 32 readers + `168 MiB` `2,097,152`-row 2-way set-associative cache on tight-UMA Macs)
- **Block-8 DFlash-2 Drafter:** `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` → `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`229 MiB`; host-resident `256`-rank Markov selector codebooks use `0 MiB` GPU VRAM, `98,304`-row ranked UMA shortlist)

```bash
./lunatic-local info models/qwen4/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf --ctx 16384 --slots 1

./lunatic-local serve models/qwen4/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  --draft models/qwen4_draft/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 16384 \
  --slots 1 \
  --no-mmproj \
  --reasoning-effort none
```

- **Wired GPU footprint (`--ctx 4096..16384`):** `10.39–10.45 GiB` base + compact `512`-row grow-on-demand history banks (`~21 MiB/bank`, up to 6 banks + 12 recurrent anchors when `--slots 1`), staying strictly within the M4's `11.84 GiB` `recommendedMaxWorkingSetSize` with 100% of routed experts wired (`0` SSD expert paging).

---

## 2. Live HTTP `/v1/chat/completions` Benchmark vs. Splash 1.9.0 (16 GiB Apple M4)

**Test conditions:** Apple M4 (10-core GPU, 16.0 GiB UMA, macOS 26.6.2, Metal 4), one server active at a time on loopback HTTP/1.1, streaming SSE (`stream: true`, `stream_options.include_usage: true`), `temperature: 0.0`, `reasoning_effort: "none"`. JSON and code edit workloads pass the source artifact in the user prompt **without** OpenAI `"prediction"`. Decode rate is `(completion_tokens - 1) / (t_done - t_first_content)`.

**Architectural qualification:** On 16 GiB UMA, Splash 1.9.0 defaults to `int8` KV cache, `int8` cached recurrent states, a `58%`-resident (`4,721 MiB`, `5,984 / 10,240` slots) paged expert window, and the `BF16` `incoai/Qwen4-35B-A3B-DFlash2` drafter (`--verify-rows auto`), whereas `lunatic-local` wires **100% of the `9.81 GiB` trunk & routed experts** in `MTLResidencySet` with **`FP16` KV and `FP16` GDN recurrent states** plus `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`.

| Trial / Workload | Splash 1.9.0 TTFT | `lunatic-local` TTFT | Splash 1.9.0 Decode | `lunatic-local` Decode | Notes |
|---|---:|---:|---:|---:|---|
| **Warm Startup to `GET /v1/models` 200** | `22.98 s` | **`7.28–15.14 s`** | — | — | `.qsc` zero-copy import + 16-tok Metal 4 warmup |
| **T1 Cold — Prose** *(83 → 160 tok, 1st req)* | `1,578.61 ms` | **`517.69 ms`** | **`45.5 tok/s`** | `34.9 tok/s` | **`3.05×` faster cold TTFT** |
| **T1 Cold — Rust Lock-Free SPSC** *(83 → 192 tok)* | `810.88 ms` | **`441.91 ms`** | `50.6 tok/s` | **`50.1 tok/s`** | **`1.83×` faster cold TTFT**, parity decode |
| **T1 Cold — Python LRUCache** *(79 → 192 tok)* | `934.33 ms` | **`438.03 ms`** | **`69.9 tok/s`** | `53.9 tok/s` | **`2.13×` faster cold TTFT** |
| **T1 Cold — 1-Val JSON Edit** *(389 → 256 tok)* | `1,589.37 ms` | **`1,284.08 ms`** | `82.8 tok/s` | **`147.3 tok/s`** | **`1.78×` faster cold decode** (`M=32→192` burst) |
| **T1 Cold — Python Bugfix Edit** *(339 → 224 tok)* | `1,495.63 ms` | **`1,123.94 ms`** | `94.0 tok/s` | **`131.2 tok/s`** | **`1.40×` faster cold decode** (bit-identical output) |
| **T2 Rotated 3-Prompt — Prose** *(repeat)* | `1,158.02 ms` *(0/83)* | **`3.74 ms`** *(83/83)* | **`39.8 tok/s`** | `35.6 tok/s` | **`310×` faster TTFT**, faster total wall time |
| **T2 Rotated 3-Prompt — Rust** *(repeat)* | `964.20 ms` *(0/83)* | **`4.39 ms`** *(83/83)* | `49.1 tok/s` | **`51.2 tok/s`** | **`220×` faster TTFT + `+4.3%` decode** |
| **T2 Rotated 3-Prompt — Python** *(repeat)* | `998.12 ms` *(0/79)* | **`3.72 ms`** *(79/79)* | **`71.5 tok/s`** | `55.4 tok/s` | **`268×` faster TTFT**, faster total wall time |
| **T3 Warm — 1-Val JSON Edit** *(repeat)* | `89.79 ms` *(384/389)* | **`3.16 ms`** *(389/389)* | `122.0 tok/s` | **`151.0–151.2 tok/s`** | **`28.4×` faster TTFT + `+24%` decode** |
| **T3 Warm — Python Bugfix Edit** *(repeat)* | `167.21 ms` *(320/339)* | **`2.96 ms`** *(339/339)* | `124.2 tok/s` | **`134.3 tok/s`** | **`56.5×` faster TTFT + `+8.1%` decode** |
| **T4 Multi-Turn — Turn 1** *(79 → 160 tok)* | `1,052.40 ms` *(0/79)* | **`3.76 ms`** *(79/79)* | **`66.4 tok/s`** | `56.9 tok/s` | **`280×` faster TTFT**, faster total wall time |
| **T4 Multi-Turn — Turn 2 Cont.** *(278 tok)* | `423.34 ms` *(224/278)* | **`276.75 ms`** *(238/278)* | `77.4 tok/s` | `52.0 tok/s` | **`1.53×` faster multi-turn TTFT** (`238/278` hit) |

---

## 3. Direct Metal 4 GPU Kernel Profile (`perf_qwen4`, 16 GiB Apple M4)

```bash
cargo build --release --bin perf_qwen4
./target/release/perf_qwen4 \
  --model models/qwen4/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  --draft models/qwen4_draft/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --ctx 4096 --profile
./target/release/perf_qwen4 \
  --model models/qwen4/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  --draft models/qwen4_draft/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --ctx 4096 --pp 83 --profile-pp
```

- **`M = 1` full 40-layer + `248,320`-vocab `Q5_K` LM head step:** **`24.86 ms` (`40.23 tok/s`)** (`kq_dense` `10.84 ms`, `kq_lm_head` `3.04 ms`, `exps_gate_up` `2.52 ms`, `exps_down` `2.29 ms`, `gemv_q8` `2.29 ms`, `gdn_deltarule` `1.06 ms`).
- **`M = 8` full 40-layer batched verify step:** **`75.99 ms` (`105.27 tok/s` peak)** via `pipe_q4_mm_q8` (`32×8` `BK=64` `simdgroup_matrix` on all `Q4_K`/`Q5_K`/`Q6_K` dense projections + `248K` LM head) and 2-row unrolled `IQ1_M`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` expert kernels, plus **`1.41 ms`** single-slot `ReplaySSM` commit.
- **`pp83` prefill:** **`365.32 ms` (`227.2 tok/s`)** (`moe_gate_up` `121.35 ms`, `mm_qkv_gate_q5k` `59.47 ms`, `moe_down` `58.67 ms`, `mm_out_q8` `32.50 ms`, `gdn_chunk_cm` `16.59 ms`).

---

## 4. Cross-Generation Apple Silicon Scaling Matrix (`M1` → `M6+`, `Base / Pro / Max / Ultra`)

All optimizations auto-adapt at startup across `MTLGPUFamilyApple7..Apple15` and `16 GiB..512+ GiB` UMA without flags:

| Dimension | `M1` (`Apple7`) | `M2 / M3 / M4` (`Apple8..9`) | `M5 / M6+` (`Apple10..15`, macOS 26+) |
|---|---|---|---|
| **Dense & `Q8_0` Batched Verify / Prefill** | `simdgroup_matrix` (`32×8` `BK=64` dense, `64×8` `Q8_0`) | `simdgroup_matrix` (`32×8` `BK=64` low-VGPR 4–5 WGs/core) | **Metal 4 `mpp::tensor_ops::matmul2d` NAX** by default (`64×8` on `rows >= 2048`, `32×8` on smaller matrices for 40–80+ core Max/Ultra occupancy; `LUNATIC_ENABLE_NAX=0` opts out) |
| **Grouped MoE Prefill (`qwen4_moe_mm.metal`)** | `simdgroup_matrix` (`BN ∈ {16, 32, 64}`) | `simdgroup_matrix` (`BN ∈ {16, 32, 64}`) | **Metal 4 `matmul2d` NAX** (`LUNATIC_ENABLE_NAX=0` opts out) |
| **`BF16` Handling** | Portable bitwise `uint` shift (`0` `bfloat` MSL types) | Native `bfloat` + Metal 3 (macOS 15) / Metal 4 (macOS 26+) | Native `bfloat` + Metal 4 `MTL4CommandQueue` |
| **Ultra Dual-Die (`UltraFusion`)** | `MTL4VisibilityOptionDevice` auto-enabled (`hw.packages > 1` / `"Ultra"`) | Same | Same |

### Dynamic RAM-After-Trunk PLE & DFlash-2 Tiering

| Host UMA Headroom (`ram_after_gpu = host_ram - trunk - 2 GiB`) | `PleTable` Strategy (`per_layer_token_embd.weight`) | `DFlash-2` Vocab & Verify Cost Curve |
|---|---|---|
| **Tight (`< ple_len + 10 GiB`)** — e.g. `16–36 GiB` Base/Pro/Max, or `48 GiB` Max w/ `Q5_K_M`/`Q6_K` | Uncached 32-reader `pread` (`F_NOCACHE`) + `168 MiB` (`2,097,152`-row) 2-way cache (`0 B` UBC page pressure, zero swap) | `98,304` ranked shortlist + prompt `observe_tokens` + exact 7-step Viterbi DP + `[1.05, 1.00, 1.28..1.82]` cost curve |
| **Medium (`ple_len + 10 GiB .. 2*ple_len + 12 GiB`)** — e.g. `48 GiB` Pro/Max w/ `21 GiB` `UD-Q4_K_M` | Zero-copy demand-paged `mmap` (`MADV_RANDOM`, no `11 GiB` pre-warm spike) + `512 MiB` `f32` cache | `98,304` shortlist + Viterbi DP + `[1.05, 1.00, 1.12..1.45]` high-BW cost curve (`>= 48 GiB` heap) |
| **Abundant (`>= 2*ple_len + 12 GiB`)** — e.g. `64..512+ GiB` Max & Ultra (`128 GiB` M4/M5 Max) | Zero-copy `mmap` + 4-thread background `MADV_WILLNEED` full pre-warmer + `2,048 MiB` `f32` cache | **Full `248,320`-vocab zero-copy `output.weight`** (`100%` recall, `pipe_q8_m_mma` NAX) + `M=8→32→96→192` wide burst |
