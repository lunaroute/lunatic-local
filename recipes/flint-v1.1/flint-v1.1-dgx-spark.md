# RecursiveSI Flint v1.1 (`flint`, NVFP4) on NVIDIA DGX Spark (`GB10`, `sm_121a` CUDA)

Native zero-`cuBLAS` CUDA inference for **RecursiveSI Flint v1.1** (`ggml-org/Flint-v1.1-GGUF`, `Flint-v1.1-NVFP4.gguf`, 39.8B / 2.5B active MoE, 49 layers: 2 dense lead + 47 MoE with 256 routed top-6 + 1 shared expert, 35 SWA-513 RoPE + 14 Global NoPE with learned `attn_sinks`) plus optional block-8 **DFlash-2** (`incoai/Flint-DFlash2-GGUF`, `Flint-DFlash2-Q8_0.gguf`) on **NVIDIA DGX Spark (`GB10`)** (`sm_121a`, 48 SMs, 128 GB unified LPDDR5x, `233.5 GB/s` measured streaming read).

## Hardware & Build

- **Host:** `1× NVIDIA GB10` (`aarch64-unknown-linux-gnu`, `sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills in `qsc_gemm_imma.cu`).
- **Build:**
  ```bash
  cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_flint
  ```

## Download Models

```bash
hf download ggml-org/Flint-v1.1-GGUF --include "Flint-v1.1-NVFP4.gguf" --local-dir ~/models/flint-gb10
hf download incoai/Flint-DFlash2-GGUF --include "Flint-DFlash2-Q8_0.gguf" --local-dir ~/models/flint-gb10
```

First load builds `Flint-v1.1-NVFP4.qsc` once (`~62.5 s`); warm loads open in `~9.3 s`.

## Serving

```bash
# Auto-discovers sibling Flint-DFlash2-Q8_0.gguf; lossless FP16 KV is default on >=80 GiB up to 128K
./target/release/lunatic-local serve ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf \
  --ctx 32768 --port 8080

# Plain M=1 + BurstEdit (without DFlash-2):
./target/release/lunatic-local serve ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf \
  --no-draft --ctx 32768 --port 8080
```

## Measured Benchmarks (`1× NVIDIA GB10`, `TP=1`, zero env flags)

| Workload | Before GB10 Tuning | Tuned (`sm_121a`) | Gain | Notes |
|---|---:|---:|---:|---|
| **`pp512`** | `2,608 tok/s` (`196.3 ms`) | **`2,964 tok/s`** (`172.7 ms`) | `+14%` | `kv=f16`, `24.8 GiB` @ 8K |
| **`pp4096`** | `3,475 tok/s` (`1,179 ms`) | **`5,817 tok/s`** (`704.2 ms`) | **`+67%`** | `BM=128` grouped MoE + pre-quantized `x`/`mid` + `W4A4` FFN + `kv=f16` |
| **`32K` prefill** (`--prompt-len 32768`) | `2,426 tok/s` (`13.51 s`) | **`3,211–3,319 tok/s`** (`9.87–10.21 s`) | **`+33–37%`** | `25.5 GiB` @ 36K |
| **`tg128 @ 512` plain** (`LUNATIC_NO_BURST=1`) | `114.8 tok/s` (`8.71 ms/tok`) | **`118.0 tok/s`** (`8.48 ms/tok`) | `+3%` | Repacked `NVFP4` `W4A16` |
| **`tg128` DFlash-2 JSON** (`--verify-dflash-parity`) | `164.9 tok/s` | **`177.5 tok/s`** | `+8%` | `128/128 × 3` exact greedy parity (`code`, `json`, `prose`) |
| **`32K` NIAH** (`31,265` tok) | — | **PASS** (`3,267 t/s` pf, `85.6 t/s` dec) | — | `AMBER-QUARTZ-94812`, `25.9 GiB` |
| **`2K` `--prefix-test`** (`--no-draft` / DFlash, `99.2%` hit) | `434.1 ms` (DFlash) | **`44.1 / 49.2 ms`** (**`9.0–9.3×`** TTFT) | **`8.8×`** | `16/16` exact parity; device-to-device `DFlashKvSnapshot` |

## Key `sm_121a` Optimizations

- **Pre-repacked `NVFP4` dense linears + dual Split-K scratch (`d_splitk` / `d_splitk_aux`):** `FlintWeights::enable_nvfp4_rep_sm120` repacks QKV, O, dense/shared FFN, and `w_output` into warp-coalesced `sm_120a`/`sm_121a` MMA tiles (`LUNATIC_NO_NVFP4_REP=1` opts out). Separate main-stream and `stream_aux` scratch buffers keep the overlapped shared expert race-free; `w_router` uses Split-K only for `m > 16` to preserve `m = 1` vs `m = 2..8` greedy verify parity.
- **`BM = 128` grouped MoE NVFP4 prefill + zero-redundant pre-quantization:** `qsc_moe_{w13,w2}_nvfp4_sm120` run `BM = 128` (`256` threads, swapped `[n_tiles, grid_batches]` grid for L2 locality) with one-shot `qsc_quant_x_nvfp4_sm120` staged into the unused `a.partials` buffer before `w13` and in-place per-`pid` `qsc_quant_mid_q8_to_nvfp4_sm120` before `w2` (`0` extra VRAM, `0` `ptxas` spills). Cuts MoE prefill at `pp4096` from `486 ms` to `305 ms` (`-37%`). `LUNATIC_NO_SM120_NVFP4=1` falls back to `HMMA.BF16`.
- **`W4A4` FFN prefill + lossless `FP16` KV default:** On `Sm121a` `m >= 128`, FFN projections use `OMMA.SF.16864` `W4A4` while attention (`w_qkv`/`w_o`) stays on `MXFP8`/`W4A16` so prefix-cache suffix continuations stay `16/16` exact. On `>= 80 GiB` GPUs up to `128K` context, `FLINT_KV_Q8` defaults to `0` (`FP16` KV; `FLINT_KV_Q8=1` overrides), removing on-the-fly `Q8_0` KV dequant in `fl_attn_prefill_tc`.

## Verification Commands

```bash
./target/release/perf_flint --model ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf --ctx 8192 --iters 2 --no-draft --prompt-len 4096
LUNATIC_NO_BURST=1 ./target/release/perf_flint --model ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf --ctx 8192 --iters 128 --no-draft --prompt-len 512
./target/release/perf_flint --model ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf --dflash ~/models/flint-gb10/Flint-DFlash2-Q8_0.gguf --verify-dflash-parity --ctx 8192 --iters 128
./target/release/perf_flint --model ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf --ctx 36864 --niah --prompt-len 32768 --iters 16 --no-draft
./target/release/perf_flint --model ~/models/flint-gb10/Flint-v1.1-NVFP4.gguf --ctx 8192 --prefix-test --prompt-len 2048 --no-draft
```
