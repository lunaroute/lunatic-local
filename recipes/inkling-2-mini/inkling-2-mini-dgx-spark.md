# Thinking Machines Inkling-2-Mini (`inkling2_loop`) on NVIDIA DGX Spark (`GB10`, `sm_121a` CUDA)

Native zero-`cuBLAS` CUDA inference for **Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini`, untouched `NVFP4` + `MXFP8` + `BF16` safetensors + `mtp.safetensors` block-8 **DSpark** speculative drafter, 12 looped layers × 4 = 48 visits, 64 experts top-8) on **NVIDIA DGX Spark (`GB10`)** (`sm_121a`, 48 SMs, 128 GB unified LPDDR5x).

## Hardware & Build

- **Host:** `1× NVIDIA GB10` (`aarch64-unknown-linux-gnu`, `sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills across all `inkling2_*.cu` cubins).
- **Build:**
  ```bash
  cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_inkling
  ```

## Download & Serve

```bash
hf download thinkingmachines/Inkling-2-Mini \
  config.json hf_quant_config.json tokenizer.json \
  model-00001-of-00001.safetensors mtp.safetensors \
  --local-dir models/Inkling-2-Mini

# Single-user lossless DSpark speculative serving (~23.5 GiB UMA at 32K)
./target/release/lunatic-local serve models/Inkling-2-Mini --ctx 32768 --port 8080

# Multi-slot concurrent serving (up to 64 slots)
./target/release/lunatic-local serve models/Inkling-2-Mini --slots 16 --ctx 8192 --port 8080
```

## Measured Benchmarks (`1× NVIDIA GB10`, `TP=1`, `--ctx 32768`, zero env flags)

| Workload | Measured (`sm_121a`) | Notes |
|---|---:|---|
| **Cold Load** (HF safetensors + `mtp.safetensors`) | **`8.8–11.9 s`** | Direct zero-sidecar load, `23.5 GiB` UMA @ 32K |
| **`pp512`** (`--no-draft`) | **`2,346.7 tok/s`** (`218.2 ms`) | `23.3 GiB` UMA |
| **`pp4096`** (`chunk=4096`, DSpark) | **`2,457–2,491 tok/s`** (`1.64–1.67 s`) | `24.3 GiB` UMA |
| **`tg128` plain `M=1`** (`--no-draft`) | **`51.06 tok/s`** (`19.58 ms/tok`) | 48 looped visits (`93%` of GB10 bus on MoE) |
| **`tg128` DSpark `bs=8` (lossless)** | **`120.2–120.8 tok/s`** (`8.28 ms/tok`) | **`2.36×` vs plain** (`64.0%` accept, `5.48 tok/rnd`, `draft=1.7 ms`) |
| **`tg128` DSpark `--spec-margin 0.7`** | **`126.9 tok/s`** (`7.88 ms/tok`) | `70.7%` accept, `5.52 tok/rnd` |
| **`5`-prompt `--verify-parity`** | **`5/5` exact** | `34/34`, `96/96 × 4` lossless DSpark vs plain `M=1` |
| **`32K` NIAH** (`needle @ 8,199`) | **PASS** (`1,382.0 tok/s` pf, `23.7 s`) | `739184`; **`67.8 tok/s`** DSpark / `43.3 tok/s` plain @ 32K |

## GB10 Notes

- All 5 `inkling2_*.cu` cubins (`inkling2_attn`, `inkling2_moe_sm120`, `inkling2_mtp`, `inkling2_norm_res`, `inkling2_sconv`) compile with `0` stack spills on `sm_121a` and already saturate the GB10 LPDDR5x bus (`ink2_nvfp4_w13_m8`/`w2_m8` at ~93% bus during DSpark verify).
- `InklingCuda::vram_used_bytes()` uses `Context::memory_for_slots()` so GB10 reports true UMA residency (`~23.5 GiB` @ 32K) instead of page-cache-inflated raw `cuMemGetInfo`.

## Verification Commands

```bash
./target/release/perf_inkling --model models/Inkling-2-Mini --ctx 32768 --iters 128
./target/release/perf_inkling --model models/Inkling-2-Mini --ctx 32768 --iters 128 --no-draft
./target/release/perf_inkling --model models/Inkling-2-Mini --ctx 32768 --pp 4096
./target/release/perf_inkling --model models/Inkling-2-Mini --ctx 32768 --verify-parity
./target/release/perf_inkling --model models/Inkling-2-Mini --ctx 36864 --niah 32768
```
