# Qwen4-35B-A3B & Swift-Qwen4-35B-A3B on AMD RDNA 3.5 (Strix Point `gfx1150` / Strix Halo `gfx1151`)

This recipe covers running **Qwen4-35B-A3B** and **Swift-Qwen4-35B-A3B** (`qwen4exp`, 35B MoE + 20.5B Engram/N-Gram PLE + 2B MTP) on **AMD RDNA 3.5 Vulkan (`RADV`)** unified-memory APUs — including **Strix Point** (Radeon 880M/890M `gfx1150`, 64 GiB RAM) and **Strix Halo** (Radeon 8060S `gfx1151`, 64–128 GiB RAM).

---

## Key Capabilities on RDNA 3.5 Vulkan

- **Zero-copy `mmap` Engram / N-Gram PLE (`0 GiB` GPU VRAM):** Automatically discovers shard-2 `*-00002-of-00002.gguf` or standalone Swift-Qwen4 `engram/*.{gguf,gguf_file}` / `ngram/*.{gguf,gguf_file}` tables in `./`, `./engram/`, `./ngram/`, `../engram/`, or `../ngram/` (ranking compact `IQ4_NL`/`Q5_1`/`Q8_0` ahead of 41 GiB `BF16`), or pass `--ple <path>`. The table stays in host memory on Vulkan (`--ple-cpu` forces host `pread`); `--ple-gpu` (device-resident PLE) is CUDA-only and is refused here, and `info` reports no VRAM PLE on this target.
- **FP16 GDN State (`gdn_f16`) + `ReplaySSM` (`batch_m = 8`):** Uses a single 30 MiB FP16 GDN state slot (instead of 9 × 60 MiB = 540 MiB), unlocking **8-token `ShadowBurstDrafter` / OpenAI `"prediction"` `BurstEdit`**, **Hybrid MTP+Burst**, and **Block-8 DFlash 2** (`dflash-Qwen4-*.gguf` across all 21 quant formats) while cutting GPU memory to **`19.47 GiB`** at `ctx=4096`.
- **Single-pass batched `Q6KP` LM head, coherent `HOST_CACHED` UMA readback & 4-row `K=256` `Q6_K` packing:** `M=1,2` use planar `Q6KP` screening (69.5% of Q6_K bytes, dedicated `DEVICE_LOCAL` bound buffer); `M=4,8` and sampled `M=2` use single-pass batched `Q6KP_OP_FULL_LOGITS` into coherent `HOST_CACHED` readback storage (`199×` faster CPU logit readback on RADV UMA: `8.30 ms → 41.7 µs` for 2×248K rows); all 80 `8192×256` `Q6_K` Hyper-Connection up-projections pack 4 rows per 32 lanes (`SINGLE_BLOCK = true`, `-16.5%` `kq_dense` at `M=8`); MTP draft LM head uses a 49,152-row Q4_K shortlist (100% lossless target verification).
- **128-bit RDNA 3.5 GEMVs & Swift-Qwen4 GSQ-RCO quants:** 128-bit `ivec4`/`uvec4` loads in `gemv_q8.comp` and `gemv_kq.comp` (`Q4_K`/`Q5_K`), plus 16 lanes/block + LDS-cached lookup grids for `IQ3_S` and `IQ3_XXS` in `gemv_id_misc.comp`.
- **Wave32 FP16 WMMA Prefill + Parallel LDS MoE Sort:** `qwen4_mm_wmma`, `qwen4_moe_mm_wmma`, `qwen4_gdn_chunk_wmma` (FP16 state), `qwen4_qsa_fa_wmma`, 22× faster parallel LDS atomic `PF_OP_MOE_SORT_TILES`, and register-cached fused `PF_OP_MOE_SHEXP_COMBINE`.
- **Shape limits on Vulkan (AMD & Intel):** the MoE kernels address up to 256 routed experts, top-8 and an expert FFN width that is a multiple of 256, so `Qwen3.8-Flash-Next` (512 experts, top-10, `n_ff = 640`) is Apple Metal / CUDA only (`Qwen4Gpu` refuses it at load; `catalog` does not list it for `amd-rdna-apu`). `Qwen4-35B-A3B` (256 experts, top-8, `n_ff = 512`) and Swift-Qwen4 are unaffected.
- **Concurrent decode slots (`--slots N`, N > 1, Linux Vulkan):** each slot prefills into its own KV/index region and state slot (N slots plus one single-sequence scratch region), and `serve` decodes every active slot in one `M = B` trunk pass (`Q4_RMODE_MULTISLOT`, batched graph, greedy). Sampled and multimodal requests stay on the `c = 1` path, which keeps MTP / DFlash-2 / `BurstEdit` and its region. `step_decode_slots` picks the smallest recorded trunk graph that fits the active rows (`cmd_m1` / `cmd_m2` / `cmd_m4` / `cmd_batch` M=8). Measured on Strix Point (Radeon 890M, `--no-draft`, `--ctx 1024`, 32-token greedy requests, aggregate tok/s, outputs identical to single-request runs): **C=2 `35.4` (`--slots 2`) vs `23.8` (`--slots 1`), C=3 `38.8` vs `23.8`, C=6 `49.9` vs `23.5`**. The gain is sublinear because each token routes to its own experts, so MoE weight traffic (most of the model) still scales with the active rows while shared/dense weights are read once. Per-slot output matched single-request runs across 8 greedy tokens × 3 independent prompts; `reset_seq_slot` + re-prefill reuses a slot cleanly. `--slots 1` (default) is unchanged (history banks + branch/turn anchors).

---

## Quick Start

### 1. Check Memory Budget & Auto-Discovered PLE Table
```bash
./target/release/lunatic-local info \
  models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 8192
```
Example output on 64 GiB Strix Point (`36.29 GiB` RADV UMA heap):
```text
models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf: 41 blocks (11 full-attention, 30 linear), hidden 2048, arch qwen4exp

  ctx 8192 x 1 slot(s) @ TP=1 (per-card footprint)
  weights  18.77 GiB
  kv        0.17 GiB
  state     0.18 GiB
  fixed     0.29 GiB
  ------------------
  total    19.41 GiB / card   (GPU heap 36.29 GiB / card)
  ple     models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (zero-copy mmap)
```

### 2. Serve Qwen4-35B-A3B or Swift-Qwen4-35B-A3B
```bash
# Qwen4-35B-A3B (auto-discovers shard-2 PLE + embedded blk.40 MTP or sibling MTP/dflash-*.gguf)
./target/release/lunatic-local serve \
  models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 32768

# Swift-Qwen4-35B-A3B GSQ-RCO (auto-discovers ./engram/*.gguf_file & ./Strata_mtp-*.gguf, or pass --ple)
./target/release/lunatic-local serve \
  models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf \
  --ple models/engram/Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --host 127.0.0.1 --port 8080 --ctx 65536
```

### 3. Benchmark (`perf_qwen4`)
```bash
# Plain + MTP speculative decode & greedy parity check
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 4096 --n-gen 64 --mtp

# Per-category GPU profiling (M=1 decode & M=8 verify) and pp512 prefill
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 4096 --profile
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 4096 --pp 512 --profile-pp
```

---

## Verified Benchmarks (`Qwen4-35B-A3B-UD-IQ4_XS` + `IQ4_NL` PLE)

Measured on **AMD Strix Point (Radeon 880M/890M `gfx1150`, 16 CUs, RADV Vulkan)** with `ctx=4096`, `kv=f16`, `gdn=f16`, `replay_ssm=true`, `batch_m=8`:

| Workload | Strix Point (`gfx1150`, live) | Strix Halo (`gfx1151`, 40 CUs / 256 GB/s est.) |
|---|---|---|
| **M=1 Plain Decode** | **`26.91–27.16 tok/s`** (`36.7–37.1 ms`, ~81 GB/s eff.) | ~70–78 tok/s |
| **M=2 MTP Spec Decode** | **`42.26–42.61 tok/s`** (`100%` greedy parity) | ~110–120 tok/s |
| **Sampled HTTP (`/v1/responses`, `T=1.0` code / `T=0.7` prose)** | **`39.35 / 34.63 tok/s`** decode (`35.96 / 32.04` wall) | ~95–110 tok/s |
| **M=8 Burst / DFlash2 Verify (`BurstEdit` HTTP `T=0` / `T=0.7`)** | **`131.0–132.0 tok/s`** step (`60.6–61.1 ms`; **`88.1 / 54.8 tok/s`** HTTP wall) | ~340–375 tok/s |
| **Prefill (`pp512`)** | **`599.5 tok/s`** (`854.1 ms`) | ~1,500–1,800+ tok/s |
| **GPU Footprint** | **`19.47 GiB`** (`batch_m=8`, `0 GiB` VRAM PLE) | **`19.47 GiB`** (leaves 75+ GiB on 96–128 GiB Halo) |

See [`docs/superpowers/specs/2026-12-21-strix-rocm-vs-vulkan-and-rdna35-opt.md`](../../docs/superpowers/specs/2026-12-21-strix-rocm-vs-vulkan-and-rdna35-opt.md) for the full Strix `gfx1150` ROCm/HIP & HSA vs. RADV Vulkan kernel/dispatch study and interleaved A/B/B/A results.

---

## Concurrent decode slots (`--slots N`, Linux Vulkan)

`serve --slots N` with `N > 1` runs `N` concurrent greedy sequences on `qwen4exp` without changing the
`--slots 1` (history-bank) path:

- Each slot owns KV / index-pool / raw-ring region and state slot `s + 1`; region and state slot 0 is
  the single-sequence scratch used by per-slot prefill and by `c = 1` requests.
- Prompts prefill one at a time (`prefill_ragged_slots`: prefills into region 0, copies the new KV/pool
  slice and aligned 4-row `idx_raw` tail to the slot; state lands in the slot directly), then
  `step_decode_slots` decodes every active slot in one `M = B` trunk pass with the multislot frame
  (`Q4_RMODE_MULTISLOT`, per-row position and slot) on the smallest recorded trunk graph that fits
  (`cmd_m1` / `cmd_m2` / `cmd_m4` / `cmd_batch` M=8).
- **Per-slot batched prefix reuse:** each concurrent slot keeps a frozen post-prefill snapshot
  (`gdn_state`, `gdn_conv`, `ple_conv`, and the aligned 4-row `idx_raw` tail per trunk QSA layer;
  `LUNATIC_NO_BATCH_PREFIX=1` disables snapshot allocation and reuse), and `serve` routes returning
  multi-turn conversations back to their matching free slot via `batched_slot_hint` (including solo
  `--no-draft` turns). On Radeon 890M (`--no-draft --ctx 8192 --slots 4`, two interleaved ~5.2K–5.4K-token
  conversations, Turn-2 submission order reversed B/A): Turn-2 (`C = 2`) TTFT drops **`18,411 ms` → `463 ms`
  (`39.8×`)** and Turn-3 (`C = 1` solo) drops **`9,439 ms` → `269 ms` (`35.1×`)** with byte-identical outputs.
- Batched rows are greedy and text-only: sampled, `prediction` (`BurstEdit`), or multimodal requests stay
  on the `c = 1` path, which keeps MTP / DFlash-2 / `BurstEdit` and prefix anchors. After any batched pass,
  the single-sequence bookkeeping is cleared so the next `c = 1` request starts cold rather than restoring
  stale prefix KV.
- Memory: `N + 1` KV regions and state slots; `info --slots N` budgets the extra scratch region.
  `--slots 1` (default) still allocates up to 6 grow-on-demand history banks + 12 recurrent anchors.

Measured on Strix Point (Radeon 890M, `Qwen4-35B-A3B-UD-IQ4_XS`, `--no-draft --ctx 1024`, 32-token
greedy requests, aggregate tok/s; outputs identical to single-request runs):

| concurrent requests | `--slots 1` | `--slots N` | speedup |
|---|---:|---:|---:|
| 2 | 23.8 | **35.4** | 1.49× |
| 3 | 23.8 | **38.8** | 1.63× |
| 6 | 23.5 | **49.9** | 2.12× |

The gain is sublinear because each token routes to its own experts: MoE weight traffic (most of the
model) still scales with the active rows while shared/dense weights are read once. Engine parity test
(`crates/model/tests/qwen4_multislot.rs`, `LUNATIC_TEST_MODEL=<gguf> cargo test --release --locked
--features vulkan -p model --test qwen4_multislot -- --ignored --nocapture`) decodes three prompts × 8
greedy tokens 3-at-a-time and matches single-sequence runs 8/8 per slot, plus `reset_seq_slot` +
re-prefill and a lone post-reset step.

```bash
# Serve 4 concurrent greedy slots (capacity for 4 simultaneous requests)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 4096 --no-draft --slots 4

# Send concurrent requests (each runs as a row of the batched trunk pass)
for q in "The capital of France is" "List the first three prime numbers:" "2 + 2 ="; do
  curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"default\",\"temperature\":0,\"max_tokens\":32,\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}]}" &
done; wait
```

Design and frame layout: [`docs/superpowers/specs/2026-12-27-qwen4-vulkan-multislot-decode-design.md`](../../docs/superpowers/specs/2026-12-27-qwen4-vulkan-multislot-decode-design.md).

---

## NVMe MoE Expert Streaming (`16–32 GiB` Strix Laptops, Bounded Services & `Q8_0` Checkpoints)

When a `qwen4exp` or `qwen35moe` checkpoint exceeds available UMA headroom (for example `Q8_0` `37–38 GiB` on 64 GiB Strix Point's `36.29 GiB` RADV UMA heap, `UD-IQ4_XS` / `Q4_K_M` on 16–24 GiB Strix laptops, or inside a bounded `systemd` cgroup), `lunatic-local` automatically switches to NVMe expert streaming (`--moe-stream auto`).

- **AMD integrated Vulkan TTM + 4-worker `O_DIRECT` streaming (Strix Point / Strix Halo, vendor `1002`):** Allocates multi-group partitioned expert pools in native `DEVICE_LOCAL | HOST_VISIBLE` TTM memory (avoiding `AMDGPU_GEM_USERPTR` `amdgpu_cs` HMM validation overhead on multi-GiB pools) and streams cold bundles via four priority `O_DIRECT` readers with zero expert page-cache growth, while `PleTable` automatically switches two-shard `Qwen4` PLE to bounded `168 MiB` `pread` mode under tight RAM/cgroup limits. The TTM + `O_DIRECT` path is vendor-generic and is selected for every integrated AMD Vulkan device (benchmarks below are from Radeon 890M / Strix Point). Native MTP (`blk.40`) is kept in the streaming plan when memory allows (`--n-draft 1` requires it; automatic MTP is omitted under pressure and appears in the plan omissions).
- **Measured in a `10 GiB`, zero-swap scope on Strix Point (`Radeon 890M`):** `--moe-stream auto` reaches **`16.32 / 22.48 tok/s`** initial/repeat on two-shard `Qwen4-35B-A3B-UD-IQ4_XS` (`24.01 tok/s` with `LUNATIC_MOE_DIRECT_GGUF=1` compact sidecar, and **`41.96 tok/s`** on OpenAI `"prediction"` `BurstEdit` via pipelined `M=8` verify) and **`19.25 / 23.99 tok/s`** on `Qwen3.6-35B-A3B-UD-IQ4_XS` (`26.47 tok/s` compact), matching 100%-resident greedy outputs (`26.96` and `29.03 tok/s`). Forced `--moe-cache-mb <MiB>` when resident fits uses four async buffered readers (`16.08 / 21.07 tok/s` at `2048 MiB`). See [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md#linux-vulkan-moe-streaming-on-amd-strix-point) for full three-trial tables and trade-offs.

```bash
# Inspect planned resident vs. streaming pool layout before serving
./target/release/lunatic-local info models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 8192

# Serve with automatic streaming selection (or pass --moe-cache-mb <MiB> to cap the expert slot pool)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192
```
