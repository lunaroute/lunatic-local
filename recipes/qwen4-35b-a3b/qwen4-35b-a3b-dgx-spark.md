# Qwen4-35B-A3B Multi-Quantization Guide on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)

Verified on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / `233.5 GB/s` measured 48-SM streaming read, driver `580.196.07`, CUDA `13.0`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` binaries (`dlopen("libcuda.so.1")` only).

On DGX Spark's 128 GB unified memory, **every Qwen4-35B-A3B quantization from imatrix `UD-IQ2_M` up to full 8-bit `Q8_0` and native HF `FP8` (`MXFP8`) fits on a single chip** with the entire **20.5B Engram PLE n-gram table automatically uploaded to device memory** (`dev_ple=true` / `ple=VramSharded`, zero cold `mmap` page faults, cgroup-v2 + OS page-cache reclaimable headroom aware), lossless `FP16` QSA KV on GGUF up to `128K` context, fused `Q8_0 + Q6_K` Hyper-Connections (`q4_hc_up_mix_q6k`), `M <= 16` `Q6KP`/`Q8P` 4-bit screened 248,320-row LM heads (active on both `M=1` and `DFlash-2` greedy verify), CUDA-graphed `DFlashCuda` drafting, O(1) LPT MoE across `IQ2`..`Q6_K`/`Q8_0`, and on-GPU `T >= 0` `DFlash-2` + `"prediction"` `BurstEdit` speculative verification.

---

## 1. Build on DGX Spark (`aarch64-unknown-linux-gnu`)

`crates/cuda/build.rs` automatically targets `sm_121a` on `aarch64` Linux:

```bash
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_qwen4 --bin perf_qwen4_cuda

./target/release/lunatic-local probe --ctx 32768
```

---

## 2. Measured Multi-Quantization Matrix (`ctx = 32,768`, `TP = 1`, `256` output tokens)

All 8 configurations below run with **automatic GPU-resident 20.5B PLE** (no environment flags needed) and block-8 **`DFlash-2`** speculative decoding (`RadixArk/Qwen4-35B-A3B-Dflash2` for HF checkpoints; `unsloth/Qwen4-35B-A3B-GGUF` `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` `230 MiB` or `dflash-Qwen4-35B-A3B-Q8_0.gguf` `412 MiB` for GGUF checkpoints):

| Format / Checkpoint | Engine & KV | Total Mem (`@32K`, incl. GPU PLE) | `pp4096` Prefill | Plain `M=1` Decode | `DFlash-2` Greedy (`T=0`) JSON / Code / Math | `DFlash-2` Sampled (`T=0.6`) JSON / Code / Math | Best Use Case on GB10 |
|---|---|---:|---:|---:|---:|---:|---|
| **GGUF `UD-IQ2_M`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~28.0 GiB` | `3,306.0 tok/s` | **`82.6 tok/s`** | **`266.7† / 219.0 / 240.3 tok/s`** | **`252.2 / 120.4 / 259.4 tok/s`** | Peak single-stream `M=1` (`82.6 tok/s`) & `BurstEdit` (`288.2 tok/s` E2E / `341 tok/s` decode) |
| **GGUF `UD-IQ3_XXS`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~30.4 GiB` | `3,563.7 tok/s` | `75.8 tok/s` | **`253.3 / 188.9 / 221.5 tok/s`** | **`246.0 / 164.4 / 230.5 tok/s`** | High speed (`3.38–3.43×` over `M=1`) with ~30 GiB footprint |
| **GGUF `UD-IQ4_XS`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~33.4 GiB` | `3,668.8 tok/s` | `75.2 tok/s` | **`247.6 / 204.5 / 183.1 tok/s`** | **`244.6 / 193.1 / 188.3 tok/s`** | **Recommended GGUF sweet spot** (`24/24` `llama.cpp` exact, `259.1 tok/s` `BurstEdit` E2E) |
| **HF `NVFP4`** (`RadixArk/Qwen4-35B-A3B-NVFP4`) | Native Blackwell `FP4` + `FP8` KV | `~42.8 GiB` | **`3,843.4 tok/s`** | `63.7 tok/s` | **`224.2 / 184.5 / 85.0* tok/s`** | **`212.6 / 156.2 / 83.2* tok/s`** | Fastest cold prefill (`chunk=4096`) & `--slots 16..64` batching (`762 tok/s` @ `c=16`) |
| **GGUF `UD-Q4_K_M`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q8P` | `~36.1 GiB` | `3,515.0 tok/s` | `68.6 tok/s` | **`218.8 / 197.1 / 158.2 tok/s`** | **`218.6 / 170.4 / 158.3 tok/s`** | Higher-precision 4/5/6-bit dynamic mix (`256/256` JSON exact) |
| **GGUF `UD-Q6_K`** (`+ Q8_0` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~50.5 GiB` | `3,308.3 tok/s` | `66.7 tok/s` | **`190.0 / 155.0 / 157.0 tok/s`** | **`184.9 / 161.5 / 158.1 tok/s`** | Near-FP16 quality with `Q6KP` verify screen + fused `Q8_0+Q6_K` HC |
| **GGUF `Q8_0`** (`+ Q8_0` PLE) | `.qsc` + `FP16` KV + `Q8P` | `~56.9 GiB` | `2,924.7 tok/s` (`sparky1`) / **`3,283.5 tok/s`** (`sparky2`, `chunk=4096` + `chunk16` GDN scan, §4b) | `60.6 tok/s` | **`172.4 / 166.2 / 147.6 tok/s`** | **`171.2 / 149.4 / 128.3 tok/s`** | Reference-grade 8-bit GGUF (`89.2%` of physical `233.5 GB/s` bus ceiling on `M=1`!) |
| **HF `FP8` (`MXFP8`)** (`Qwen/Qwen4-35B-A3B-FP8`) | Native Blackwell `MXFP8` + `FP8` KV | `~57.5 GiB` | `3,375.9 tok/s` | `57.3 tok/s` | **`156.0 / 136.7 / 72.0* tok/s`** | **`146.7 / 132.1 / 70.6* tok/s`** | Official HF `FP8` safetensors on 1 chip (`3/3` greedy & sampled exact) |

*\*Note: `perf_qwen4_cuda`'s third HF prompt is open-ended long-form `prose` (`85.0 / 72.0 tok/s`), whereas `perf_qwen4`'s third GGUF prompt is `math` derivation (`147.6–259.4 tok/s`); open-ended GGUF prose runs `70.7–97.3 tok/s` across `Q8_0`..`UD-IQ2_M`. `†` `UD-IQ2_M` reaches `266.7 tok/s` JSON with `dflash-Q8_0` and `255.6 / 219.0 / 240.3 tok/s` (JSON / Code / Math) with `dflash-Q4_K_M`.*

### Drafter Choice (`dflash-Q4_K_M.gguf` vs `dflash-Q8_0.gguf`)
- **`MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`230 MiB`, recommended default on GB10):** Cuts 5-layer CUDA-graphed draft time to **`2.1 ms/round`** (vs `2.5–3.3 ms/round` on `dflash-Q8_0`), pushing `UD-IQ4_XS` structured JSON from `238.6` to **`247.6 tok/s`** (`T=0`) and **`244.6 tok/s`** (`T=0.6`, `82.6%` acceptance).
- **`MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (`412 MiB`):** Slightly higher acceptance on ultra-low-bit `UD-IQ2_M` JSON (`266.7 tok/s`, `83.2%` acceptance) and Python (`204.5 tok/s` on `UD-IQ4_XS`).

### GB10 Silicon Optimization Highlights
- **Automatic UMA 20.5B GPU PLE (`dev_ple=true` / `VramSharded`):** Uses cgroup-v2 + OS page-cache reclaimable memory (`Context::memory_for_slots()`) so reading multi-GB `.gguf` / `.safetensors` files into Linux page cache never tricks PLE admission into falling back to CPU `mmap`/`pread`, while releasing consumed `MXFP8` and PLE `mmap` pages via `MADV_DONTNEED`. Opt out anytime with `LUNATIC_NO_DEVICE_PLE=1` (HF) or `--ple-cpu` (GGUF).
- **Fused `Q8_0 + Q6_K` Hyper-Connections (`q4_hc_up_mix_q6k_m1..m16`):** Eliminates 240 kernel launches and 3× `res_hc` DRAM round-trips per step across Unsloth `UD-IQ2_M`, `UD-IQ3_XXS`, `UD-IQ4_XS`, and `UD-Q6_K`, running all 80 HC mixers at ~90% of GB10's `233.5 GB/s` physical streaming-read ceiling.
- **`M <= 16` `Q6KP` & `Q8P` 4-Bit Screened 248k-Vocab LM Head:** Keeps 4-bit upper-bound LM-head screening active across both `M=1` decode (`75.2 tok/s` on `UD-IQ4_XS`, `82.6 tok/s` on `UD-IQ2_M`) and `M = 2..16` `DFlash-2` greedy verify (`100%` bit-exact argmax, falling back cleanly on `< 1 GiB` tight-VRAM discrete GPUs).
- **CUDA-Graphed `DFlashCuda` + `M = 16` `"prediction"` `BurstEdit`:** Captures the 5-layer `DFlash-2` proposal pass into a single `GraphExec` via device-indirect `[anchor_tok, pos0]` args, and seeds `Q4SuffixTable` with OpenAI `"prediction"` + shadow views for `0 ms` `M = 16` verbatim verification bursts (**`259.1–288.2 tok/s` E2E HTTP / `300–341 tok/s` sustained decode**).
- **On-GPU `T > 0` GGUF `DFlash-2` & `MTP` Speculative Verification + 2-Queue `shexp_stream` Overlap:** Full-vocabulary position-seeded `ink2_sample_rows_f32` keeps `DFlash-2` and `MTP` active at `temperature > 0` (`208.3 tok/s` E2E HTTP on `UD-IQ4_XS` at `T = 0.6`), while 2-queue `shexp_stream` overlap accelerates HF `NVFP4` & `FP8` by `+2.7%..+3.4%`.

---

## 3. Quick-Start Commands

### Option A — GGUF `UD-IQ4_XS` / `UD-IQ2_M` / `UD-Q4_K_M` / `Q8_0` + `DFlash-2`

```bash
# Download 230 MiB Q4_K_M drafter, shared Engram PLE table, and desired trunk quantization(s)
hf download unsloth/Qwen4-35B-A3B-GGUF \
  MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --local-dir ~/models/Qwen4-35B-A3B-GGUF

# CLI greedy + T=0.6 sampled DFlash-2 benchmark & parity check
./target/release/perf_qwen4 \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash ~/models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --tp 1 --ctx 32768 --gen 256 --parity --sampled

# Serve OpenAI / Anthropic / Responses / Decisions HTTP API (auto VramSharded PLE + FP16 KV up to 128K!)
./target/release/lunatic-local serve \
  ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft ~/models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --ctx 131072 --host 127.0.0.1 --port 8080
```

- **Measured Live HTTP (`ctx=32768`, `dflash-Qwen4-35B-A3B-Q4_K_M.gguf`):**
  - `UD-IQ4_XS` `T = 0.6, top_k = 20, top_p = 0.95` JSON (`256` tok): **`208.3 tok/s` E2E**
  - `UD-IQ4_XS` OpenAI `"prediction"` `BurstEdit` (`521` prompt + `439` output tok): **`259.1 tok/s` E2E (`300.2 tok/s` decode)**
  - `UD-IQ2_M` OpenAI `"prediction"` `BurstEdit` (`521` prompt + `439` output tok): **`288.2 tok/s` E2E (`341.1 tok/s` decode)**
  - 2-Turn Prefix-Cached Chat (`2,004` prompt tok): **`1,076.4 ms` Turn 1 -> `498.4 ms` Turn 2 (`cached_tokens = 1,981 / 2,004`, `98.9%` hit)**

### Option B — Native HF `NVFP4` or `FP8` (`MXFP8`) + `DFlash2` (Single-User & Multi-Slot Batching)

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
# Optional 8-bit HF checkpoint (fits on 1× GB10 with auto GPU PLE!):
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8

# Verify greedy & T=0.6 sampled parity + benchmark (auto dev_ple=true, chunk=4096)
./target/release/perf_qwen4_cuda \
  --model ~/models/Qwen4-35B-A3B-NVFP4 \
  --draft ~/models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --verify-parity
./target/release/perf_qwen4_cuda \
  --model ~/models/Qwen4-35B-A3B-NVFP4 \
  --draft ~/models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --iters 256

# 16-slot continuous batching HTTP server (762.1 tok/s JSON, 488.1 tok/s code, 489.4 tok/s T=0.6 JSON)
./target/release/lunatic-local serve ~/models/Qwen4-35B-A3B-NVFP4 \
  --draft ~/models/Qwen4-35B-A3B-Dflash2 \
  --slots 16 --ctx 4096 --host 127.0.0.1 --port 8080
```

---

### Option C — Keep the Conversation Across Restarts (`--kv-snapshot`)

Both Qwen4 engines on `GB10` save the active conversation's KV cache at `SIGTERM` and reload it at startup, so a restarted server (or a proxy `exclusive_pool` switch back) skips the cold re-prefill of the agent's history: `serve <gguf or hf dir> --ctx 16384 --kv-snapshot /dev/shm/q4.kv` (proxy: `kv_cache_dir` + `kv_cache: true`). Measured with `python3 scripts/bench_kv_snapshot.py --port 8081 --tokens 8000 --restart --snapshot /dev/shm/q4.kv`: GGUF `UD-IQ2_M` 7,841-token conversation `410.5 MiB` dumped in `353 ms`, restored in `236 ms`, next turn `cached_tokens=7759` in `0.49 s` (cold `2.9 s`); HF `NVFP4` 7,809 tokens `262.5 MiB` dumped in `266 ms`, restored in `192 ms`, identical retry `cached_tokens=7809` in `0.31 s`; greedy text matched the un-interrupted run on both. Details and limits (DFlash-2 drafter KV is not persisted; other CUDA engines log that the snapshot is ignored): [KV snapshot on GB10](../../docs/BENCHMARKS.md#kv-cache-snapshot-across-restarts-on-nvidia-dgx-spark---kv-snapshot-qwen4-35b-a3b-gguf-and-hf-nvfp4-on-gb10-cuda) and `AGENTS.md`.

### 4b. `Q8_0` Prefill Tuning on GB10 (`sparky2`, 48 SMs, power-capped)

The highest GGUF that fits (`Q8_0`, `60 GB` incl. the `Q8_0` PLE shard; `BF16` is `112.8 GB` of weights and does not) is decode-bound by the LPDDR5x bus (`~94%` of the `233.5 GB/s` roof at `M=1`, `16.1 ms/step`), so the remaining headroom is prefill. `LUNATIC_PREFILL_PROFILE=1` per `4096`-token chunk (`1,274 ms`): MoE experts `35%` (grouped W8A8 IMMA, `~3.9 ms/layer` weight-read floor + `~1.8 ms` per `1024` tokens), hyper-connection pre/mid `19%`, GDN scan `14%`, QSA layers `17%`, GDN projections `7%` (`85–90` int8 TOPS in isolation — `q8_dense_prefill_gemm_bench`). Two defaults changed for this part:

| Change | Why | Measured (`pp8192`, interleaved A/B) |
|---|---|---:|
| Prefill chunk `2048 -> 4096` on `>= 64 GiB` parts (`default_qwen4_prefill_chunk`; the free-memory clamp also allows `4096` with `>= 32 GiB` free) | Doubles tokens/expert so grouped MoE tiles fill | `2,960 -> 3,248 tok/s` (`+9.7%`) |
| GDN chunked scan: sequential `q4_gdn_chunk16_tc` instead of the two-pass `wy32` scan when `sm_count < 64` (`LUNATIC_GDN_C16=1` forces it; `LUNATIC_GDN_C16=0` restores WY32) | WY32 was tuned on an 82-SM RTX 3090; on 48 SMs its extra passes cost more than the shorter serial chain saves | `+3.2%` at `chunk=4096`; `+17%` on a `12K` NIAH prefill (`2,691 -> 3,161 tok/s`) |

Net on `sparky2`: `pp4096` `2,960 -> 3,284`, `pp8192` `2,887 -> 3,232`, `pp16384` `3,218`, `12K`-prompt NIAH `3,131 tok/s` (`PASS`, same reply). Decode (`M=1`) is unchanged: `LUNATIC_GDN_FP16_STATE=1` halves the `125.8 MB` FP32 recurrent-state traffic for `+2.4%` (`62.1 -> 63.6 tok/s`, `PPL 4.9305 -> 4.9385` on `README.md`); it stays opt-in because the single-slot arena deliberately keeps FP32 state. GB10 is power-capped (`SW Power Cap`, SM clock `3003 -> ~2411 MHz` under sustained GEMM load), so compare prefill numbers only between interleaved runs.

### 4c. GGUF `--slots N` Batched Decode on GB10 (`TP = 1`, `1..=64` slots)

`serve <qwen4 gguf> --slots N` (or `LUNATIC_SLOTS=N`) decodes up to `N` concurrent requests in one CUDA-graphed batched trunk pass on CUDA `TP = 1` (`batch_graphs_greedy` captures the full 40-layer trunk + head per batch size `B ∈ 1..=64`; `batch_graphs_trunk` captures the trunk for sampled waves; `QWEN4_NO_GRAPH=1` opts out). Per-slot KV, GDN state (FP16 unless `LUNATIC_GDN_FP16_STATE=0`), conv, indexer and PLE history live in `[N]`-strided arenas next to the untouched single-slot arena, addressed via pinned async DMA (`row_slot`/`row_pos`) inside single-launch batched kernels (`q4_qsc_ple_conv_add`, `q4_qsa_idx_{prep,score,topk}`, GDN, QSA). Prefill (`prefill_ragged_slots`) deduplicates identical fresh prompts within a wave by prefilling once and cloning the slot's KV/recurrent/indexer state (`clone_slot`). For `B > 8`, hyper-connection mixing uses Tensor-Core `IMMA` (`m32_tc` with deterministic Split-K for narrow-N projections at `B = 17..32`), `Q8P` heads switch to single-pass `IMMA` GEMM, and `--slots > 8` retains canonical `Q6_K` heads so greedy `B = 9..64` and sampled `T > 0` waves (`16`-row slabs) run single-pass `IMMA` GEMM instead of per-row screening. Each batched slot keeps a post-prefill recurrent + partial-pool snapshot (`~63 MiB`/slot; `LUNATIC_NO_BATCH_PREFIX=1` opts out) wired into `serve`'s `batched_slot_hint`: when a later turn strictly extends a free slot's cached prompt (`>= 16` tokens), it restores the snapshot and prefills only the suffix (`UD-IQ4_XS --slots 4 --no-draft --ctx 8192`: lone sampled `T = 0.6` ~3.8K-token turn-2 TTFT drops **`1,610 ms → 73.9 ms` (`21.8×`)**, and two interleaved ~3.8K conversations drop **`2,692 ms → 129 ms` (`20.9×`)**). The `serve` scheduler is unchanged: a lone request (greedy, or sampled with a drafter loaded) runs the single-slot `c = 1` path with MTP / DFlash-2 / BurstEdit / prefix anchors; requests admitted while others are active batch with plain decode (no drafter; per-slot snapshot hits are reported in `x-lunatic-prefix-hit` / `x-lunatic-prefix-reason: prefix-hit`, `cached_tokens`, and Anthropic `cache_read_input_tokens`, while cold misses report `disabled` / `0`). Load errors name the conflicting flag: `--tp 2`, `--pp`, `--moe-stream`, `--host-kv`, `--ple-cpu`/`LUNATIC_PLE_MMAP`, `d_state != 128`, `--slots 65`.

| `--slots 32 --no-draft --ctx 4096`, 128-tok HTTP SSE (`GB10`, `sparky2`) | `C = 1` | `C = 2` | `C = 4` | `C = 8` | `C = 16` | `C = 32` | `C = 16` same prompt | `C = 32` same prompt | `C = 16` `T=0.6` | `C = 32` `T=0.6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UD-IQ4_XS`** decode tok/s (E2E) | `72.2` (`69.4`) | `129.1` (`120.7`) | `205.0` (`184.6`) | `303.9` (`261.0`) | **`421.1`** (`342.9`) | **`536.6`** (`415.7`) | **`516.9`** (`507.8`, TTFT `99 ms`) | **`737.1`** (`727.1`, TTFT `114 ms`) | **`402.2`** (`328.8`) | **`483.2`** (`381.0`) |
| **`Q8_0`** decode tok/s (E2E) | `61.8` (`58.1`) | `103.6` (`93.5`) | `156.5` (`134.4`) | `226.3` (`182.6`) | **`311.1`** (`233.6`) | `307.1` (`231.4`) | **`427.7`** (`414.8`, TTFT `196 ms`) | **`660.2`** (`645.7`, TTFT `181 ms`) | `293.3` (`222.6`) | `278.2` (`213.8`) |

Memory: `info <gguf> --ctx 32768 --slots 16` = `43.10 GiB` vs `43.00 GiB` reported by the engine (`0.2%`, incl. per-slot prefix snapshots); sampled rows are reproducible by seed. Numerics: batched `M = B` GEMMs change the reduction order, so a batched row equals a lone plain `M = 1` run only until a near-tie token (`2/6` identical 64-token completions exact on `Q8_0`; code prompt exact; the base model's "capital of France is [not] London" tie flips, as it does for llama.cpp); batched output is deterministic across runs and CUDA-graphed output matches `QWEN4_NO_GRAPH=1` bit-for-bit. Verified on `sparky2`: `UD-IQ4_XS` single-slot unchanged (`24/24` llama.cpp parity, `12K` NIAH PASS, `pp4096 3,733 tok/s`), cancellation of one stream leaves the other intact. Parity tests: `crates/cuda/tests/qwen4_slots_parity.rs` (`15/15`: `B = 3` vs three single-slot runs, mixed dense/sparse positions, mixed greedy/sampled rows, `B = 17` head slabs, reset isolation, per-slot prefix snapshot reuse & `batched_slot_hint` routing across a non-multiple-of-4 pool boundary, CUDA-graph vs `QWEN4_NO_GRAPH=1` parity across bucket switches + dense/sparse + sampled waves, and `prefill_ragged_slots` identical-prompt deduplication across greedy & sampled rows). Not yet: batched speculation (`step_batched_spec_slots`), joining a running lone request.

### 4d. DFlash-2 Tree Verification on GB10 (`LUNATIC_Q4_TREE=1`, opt-in, `nodes=8` default)

`LUNATIC_Q4_TREE=1` switches the greedy DFlash-2 path (`--dflash <qwen4 dflash gguf>`, `TP = 1`) from the linear 8-token chain to a calibrated best-first tree (`LUNATIC_Q4_TREE_MAXNODES`, default `8`, range `2..=16`; default inverse temperature `0.85`, override `LUNATIC_DFLASH_TREE_TEMP`) from the drafter's selector walk. Rounds run while `pos0 + depth <= top_blk * 4` (dense attention range, 2048 context on this model) and are exact: every accepted token is the target's greedy argmax under the same attention a sequential decode uses. When a tree collapses to a linear chain (`save_mask == 0`), the driver takes the CUDA-graphed linear `verify_dflash` + O(1) `live_slot` swap fast path; branched trees run CUDA-graphed `verify_dflash_tree` (`q4_gdn_conv_silu_tree`, `q4_gdn_state_step_tree`, `q4_qsc_ple_conv_add_tree`, dense attention tree mode) and `commit_dflash_tree_path` (KV compaction + in-place GDN/conv/PLE replay + indexer repair).

| `UD-IQ4_XS` + `dflash-Q4_K_M`, 256 output tok (`sparky2`) | prose | math | python | JSON |
|---|---:|---:|---:|---:|
| plain `M=1` | 74 tok/s | 74 | 74 | 74 |
| chain (8 linear rows, CUDA graphs) | `89.7 tok/s` (`2.37 tok/rnd`) | `182.8` (`4.65`) | `208.5` (`5.57`) | `233.0` (`6.24`) |
| **tree, 8 nodes (`inv_temp=0.85`, graphed + linear fast path)** | **`107.1 tok/s` (+19.4%)** (`2.90`) | **`193.3` (+5.7%)** (`5.00`) | **`211.3` (+1.3%)** (`5.67`) | **`239.8` (+2.9%)** (`6.54`) |
| tree, 12 nodes (`inv_temp=0.55`) | `81.5` (`3.07`) | `142.1` (`5.31`) | `149.9` (`5.80`) | `178.4` (`7.08`) |
| tree, 16 nodes (`inv_temp=0.55`) | `75.9` (`3.00`) | `149.4` (`5.80`) | `148.3` (`6.07`) | `171.2` (`7.08`) |

On `Q8_0` (`+ dflash-Q4_K_M`, `inv_temp=0.85`, 8 nodes): prose `76.4 -> 79.3 tok/s` (+3.7%), math `153.4 -> 156.5` (+2.0%), JSON `176.2 -> 180.0` (+2.2%, `184.6` at `inv_temp=1.35`), python `177.1 -> 155.9` (high chain acceptance `6.38 tok/rnd` loses depth slots when branching at 8 nodes). Wider trees (`12–16` nodes) increase `tok/rnd` (up to `7.08` on JSON) but are slower on GB10 because crossing `m > 8` leaves the `m <= 8` fast GEMV/HC path and activates more distinct MoE experts per verify on the bus-bound chip while the `block_size = 8` drafter caps depth at 7. Default stays **off** (`LUNATIC_Q4_TREE=1` opts in).

## 4. Physical LPDDR5x Roofline & Per-Step Byte Accounting on DGX Spark (`GB10`)

On `sparky1`, a dedicated 48-SM `uint4 __ldcs` streaming-read microbenchmark sustains **`233.5 GB/s` (`217.4 GiB/s`)** from unified LPDDR5x (`220.6 GB/s` `cuMemcpyDtoD` read+write). Counting exact per-step DRAM payload across the 40-layer trunk (`blk.0..blk.39`, excluding inline MTP `blk.40`), `8 / 256` active routed experts, screened 248,320-row `output.weight` (`54.5%` `Q8P` / `70.5%` `Q6KP`), `125.8 MB` 30-layer Gated-DeltaNet `[32, 128, 128]` FP32 recurrent state R+W, and `~30 MB` KV/activation R+W:

| Checkpoint | Exact `M=1` Payload / Step | Measured `M=1` | Effective Payload BW | **% of `233.5 GB/s` Roof** | Hard `100%`-Bus `M=1` Limit |
|---|---:|---:|---:|---:|---:|
| **`UD-Q6_K`** | `3,347 MB` (`2.02G` dense + `0.79G` MoE + `0.38G` `Q6KP` + `0.16G` state/KV) | **`66.70 tok/s`** | **`223.2 GB/s`** | **`95.6%`** | `69.8 tok/s` |
| **`Q8_0`** | `3,520 MB` (`2.00G` dense + `1.07G` MoE + `0.29G` `Q8P` + `0.16G` state/KV) | **`60.58 tok/s`** | **`213.3 GB/s`** | **`91.3%`** | `66.3 tok/s` |
| **`UD-Q4_K_M`** | `3,100 MB` (`2.00G` dense + `0.65G` MoE + `0.29G` `Q8P` + `0.16G` state/KV) | **`68.60 tok/s`** | **`212.7 GB/s`** | **`91.1%`** | `75.3 tok/s` |
| **`UD-IQ3_XXS`** | `2,730 MB` (`1.81G` dense + `0.46G` MoE + `0.29G` `Q6KP` + `0.16G` state/KV) | **`75.76 tok/s`** | **`206.8 GB/s`** | **`88.6%`** | `85.5 tok/s` |
| **`UD-IQ4_XS`** | `2,691 MB` (`1.68G` dense + `0.56G` MoE + `0.29G` `Q6KP` + `0.16G` state/KV) | **`75.22 tok/s`** | **`202.5 GB/s`** | **`86.7%`** | `86.8 tok/s` |
| **`UD-IQ2_M`** | `2,286 MB` (`1.47G` dense + `0.40G` MoE + `0.25G` `Q6KP` + `0.16G` state/KV) | **`82.56 tok/s`** | **`188.7 GB/s`** | **`80.8%`** | `102.2 tok/s` |

At `M = 8` `DFlash-2` verification (`~38–44` correlated unique experts activated per layer across the 8-token block), each verify pass moves `~4.2–7.8 GB` in `22.7–34.7 ms` (**`~205–225 GB/s`, `88%–96%` of the physical LPDDR5x ceiling**). Pushing single- chip throughput beyond `~250–290 tok/s` requires either multi-slot continuous batching (`--slots 16..64`, **`762.1 tok/s`** on HF `NVFP4`) or known-file `"prediction"` `BurstEdit` (`M = 16` zero-draft bursts, **`341.1 tok/s` sustained decode / `288.2 tok/s` E2E**).
