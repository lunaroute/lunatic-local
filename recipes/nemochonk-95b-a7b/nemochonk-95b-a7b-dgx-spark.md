# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on NVIDIA DGX Spark (`GB10`, `sm_121a` CUDA)

Native zero-`cuBLAS` CUDA inference for **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B / 7B active consolidated MXFP4+MXFP8 safetensors + Tekken v15 + depth-3 MTP) on a single **NVIDIA DGX Spark (`GB10`)** (`sm_121a`, 48 SMs, 128 GB unified LPDDR5x, `233.5 GB/s` measured streaming read).

## Hardware & Build

- **Host:** `1× NVIDIA GB10` (`aarch64-unknown-linux-gnu`, `sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills in `nemochonk_ops.cu`).
- **Build:**
  ```bash
  cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_nemochonk
  ```

## Download & Serve

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir models/NemoChonk-Nano-95B-A7B-Preview

# Serve on 1× GB10 (~59.5 GiB UMA at 32K context, ~62 GiB free for long context)
./target/release/lunatic-local serve models/NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --port 8080
```

## Measured Benchmarks (`1× NVIDIA GB10`, `TP=1`, zero env flags)

| Workload | Before GB10 Tuning | Tuned (`sm_121a`) | Gain | Notes |
|---|---:|---:|---:|---|
| **`pp4096`** (`--chunk 2048`, MTP) | `1,413.6 tok/s` (`2,898 ms`) | **`1,853.2 tok/s`** (`2,210 ms`) | **`+31%`** | `BM=64` grouped MXFP4 MoE + `s32` GDP scan |
| **`pp4096`** (`--chunk 4096`, MTP) | — | **`1,956.6 tok/s`** (`2,093 ms`) | **`+38%`** | `60.0 / 121.7 GiB` UMA |
| **`pp4096`** (`--chunk 4096`, `--no-draft`) | — | **`2,037.0 tok/s`** (`2,011 ms`) | **`+44%`** | `59.6 / 121.7 GiB` UMA |
| **`tg128` plain** (`--no-draft`) | — | **`38.2 tok/s`** (`26.16 ms/tok`) | — | `50.3 GiB` weights |
| **`tg128` MTP-d3** | `46.8 tok/s` | **`48.8 tok/s`** (`1.64 tok/verify`) | **`+4%`** | `+27.7%` over plain `M=1`; hardware `cvt.rn.f16x2.e2m1x2` |
| **`32K` NIAH** (`needle @ 16,382`) | — | **PASS** (`1,921.1 tok/s` pf, `17.06 s`) | — | `LUNA-7391-BLACKWELL`, `59.5 / 121.7 GiB` UMA |

### Long-Context Multi-Turn Agentic Sweep (`--ctx 135168 --chunk 4096 --n-gen 128`, `60.2 / 121.7 GiB` UMA)

| Context | Cold Turn 1 TTFT (Prefill) | Cold Decode | Hot Append T2 (`81` tok delta) | Hot Branch T3 (`243` tok delta) |
|---|---:|---:|---|---|
| **16K** (`16,384`) | `8.60 s` (`1,905.7 tok/s`) | `44.5 tok/s` | **`207.9 ms`** (`41.4×`, `45.4 t/s`) | **`326.1 ms`** (`26.4×`, `39.4 t/s`) |
| **32K** (`32,768`) | `17.15 s` (`1,910.5 tok/s`) | `44.5 tok/s` | **`213.7 ms`** (`80.3×`, `43.3 t/s`) | **`329.9 ms`** (`52.0×`, `43.0 t/s`) |
| **64K** (`65,536`) | `37.27 s` (`1,758.4 tok/s`) | `49.3 tok/s` | **`217.0 ms`** (`171.8×`, `46.7 t/s`) | **`386.1 ms`** (`96.5×`, `43.7 t/s`) |
| **128K** (`131,072`) | `82.42 s` (`1,590.2 tok/s`) | `40.8 tok/s` | **`226.8 ms`** (`363.5×`, `46.5 t/s`) | **`417.7 ms`** (`197.3×`, `42.7 t/s`) |

### Two-Node DGX Spark Cluster (`--peer sparky2`, `TP=2` over 200GbE Dual-Rail RoCEv2 RDMA, `mtu: 9000` / `active_mtu = 4096`)

See [`recipes/dgx-spark-cluster/README.md`](../dgx-spark-cluster/README.md) for link/MTU setup and tested design findings (exact-BF16 hidden-sliced `TP=2` beat both L2-staged FP8 bulk RDMA and `EP=2` on GB10 UMA).

| Workload (`--ctx 32768`, `33.8–34.8 GiB` / Spark) | 1× DGX Spark (`TP=1`) | 2× DGX Spark (`--peer sparky2`) | Speedup |
|---|---:|---:|---:|
| **`pp4096`** (`--chunk 2048`, MTP) | `1,853.2 tok/s` | **`2,621.5 tok/s`** (`1,562 ms`) | **`1.41×`** |
| **`pp4096`** (`--chunk 4096`, MTP) | `1,956.6 tok/s` | **`2,671–2,821 tok/s`** | **`1.37–1.44×`** |
| **`tg128` plain** (`--no-draft`) | `38.2 tok/s` | **`65.5 tok/s`** (`15.26 ms/tok`) | **`1.71×`** |
| **`tg128` MTP-d3** | `48.8 tok/s` | **`75.6 tok/s`** (`draft=1.69 ms`, `verify=18.07 ms`) | **`1.55×`** |

| 2× Spark Agentic Sweep (`--ctx 135168 --chunk 2048 --n-gen 128`, `34.43 GiB` / Spark) | Cold Turn 1 Prefill | Warm Append T2 (`+81` tok) | Warm Branch T3 (`+243` tok) | MTP Decode (`tg128`) |
|---|---:|---:|---:|---:|
| **16K** (`16,384`) | **`2,472.5 tok/s`** (`6.63 s`) | **`125.8 ms`** (`52.7×`) | **`198.8 ms`** (`33.3×`) | **`73.2–79.1 tok/s`** |
| **32K** (`32,768`) | **`2,452.1 tok/s`** (`13.36 s`) | **`132.0 ms`** (`101.3×`) | **`216.8 ms`** (`61.6×`) | **`72.6–77.3 tok/s`** |
| **64K** (`65,536`) | **`2,171.8 tok/s`** (`30.18 s`) | **`136.7 ms`** (`220.8×`) | **`248.0 ms`** (`121.7×`) | **`68.7–78.8 tok/s`** |
| **128K** (`131,072`) | **`1,882.8 tok/s`** (`69.62 s`) | **`150.4 ms`** (`462.7×`) | **`279.5 ms`** (`249.1×`) | **`64.9–78.9 tok/s`** |

## Key `sm_121a` Optimizations & Fixes

- **`BM = 64` grouped MXFP4 MoE prefill (`nc_moe_build_expert_tiles_64` + `nc_moe_mxfp4_grouped_tc_m64`):** Upgrades `Sm121a` `m >= 32` prefill from `BM = 16` to `BM = 64` (128 threads, 4 warps, 2.3 KiB SMEM, 0 spills), reusing each loaded weight subtile across 4 `M = 16` subtiles for `4×` fewer expert weight reads on LPDDR5x (`LUNATIC_NEMO_NO_M64=1` opts out). Verified bit-exact against `16×64` in `nemochonk_kernels`.
- **Consistent 32-slice GDP recurrence (`nc_gdp_h3_recur_s32`) on `Sm121a`:** Launches `512` CTAs instead of `128` across the 128-dim GDP state (`-38%` GDP prefill time, `534 → 308 ms`) consistently across all `m` so prefill and decode share the exact `gdp_state` lane layout.
- **Hardware `cvt.rn.f16x2.e2m1x2` in `nc_moe_mxfp4_decode` (`LF_ARCH >= 1200`):** Replaces scalar E2M1 software LUT with native Blackwell `cvt.rn.f16x2.e2m1x2` + `__hfma2` (`48` regs, `0` spills; `tg128` `46.8 → 48.8 tok/s`).
- **UMA memory accounting (`Context::memory_for_slots()`) + `MADV_DONTNEED`:** `NemoChonkRunner` sizes `NemoPrefixRing` (`16` slots) and reports true UMA residency (`~59.5 GiB` instead of `118 GiB` page-cache-inflated raw `cuMemGetInfo`), and drops safetensors mmap PTEs after upload.
- **Shared-memory race fix in `nc_dsa_topk_gather`:** Added missing `__syncthreads()` before clearing `sm_hist` after the high-byte radix scan (eliminates non-deterministic top-K misses in `dsa_topk_gather_radix_select_is_exact_and_tie_ordered`).

## Verification Commands

```bash
./target/release/perf_nemochonk --model models/NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --chunk 4096 --pp 4096 --n-gen 128 --runs 1
./target/release/perf_nemochonk --model models/NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --chunk 4096 --pp 4096 --n-gen 128 --runs 1 --no-draft
./target/release/perf_nemochonk --model models/NemoChonk-Nano-95B-A7B-Preview --ctx 36864 --chunk 4096 --niah 32768
cargo test --release --locked --no-default-features --features cuda -p cuda --test nemochonk_kernels --test nemochonk_parity -- --test-threads=1
```
