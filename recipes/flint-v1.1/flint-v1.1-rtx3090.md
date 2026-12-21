# RecursiveSI Flint v1.1 (`flint`, NVFP4) on NVIDIA RTX 3090 (`1× 24 GB` & `2× 48 GB` PCIe-Only `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **RecursiveSI Flint v1.1** (`ggml-org/Flint-v1.1-GGUF`, `Flint-v1.1-NVFP4.gguf`, 39.8B / 2.5B active MoE, 49 layers: 2 dense lead + 47 MoE with 256 routed top-6 + always-active shared expert, 35 SWA-513 RoPE + 14 Global NoPE with learned `attn_sinks`, `Q8_0` KV cache) on **NVIDIA GeForce RTX 3090** (`sm_86`, 24 GB GDDR6X).

## Hardware & Build

- **Host:** AMD EPYC 7262, 125 GiB DDR4, 8× NVIDIA GeForce RTX 3090 (`CC 8.6`), PCIe Gen4 `NODE` topology (no NVLink, no P2P BAR -> automatic `HostMappedPush`).
- **Driver / Toolkit:** NVIDIA `620.70.10`, CUDA `13.5`, `rustc 1.96.0`.
- **Build (CUDA-only static binary, zero `libcublas.so` / `libnccl.so`):**
  ```bash
  cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_flint
  ```

## Download Model

```bash
hf download ggml-org/Flint-v1.1-GGUF \
  --include "Flint-v1.1-NVFP4.gguf" \
  --local-dir models/Flint-v1.1-NVFP4
```

The first load builds `Flint-v1.1-NVFP4.qsc` once (`~78s`); subsequent loads open directly in `~22s`. `token_embd.weight` is hosted in portable pinned host RAM (`0 GiB` VRAM), so the entire 39.8B NVFP4 model + up to **128K context** fits on a **single 24 GB RTX 3090** (`21.03 GiB` @ `4K`, `22.83 GiB` @ `128K`), and shards cleanly at **`10.64 GiB / card`** (`11.52 GiB / card` @ `128K`) across `2× RTX 3090` (`TP=2`).

## Serving Commands

```bash
# 1× RTX 3090 (TP=1, up to 128K context in 22.83 GiB)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --tp 1 --devices 2 --ctx 32768 --port 8080

# 2× RTX 3090 (TP=2 PCIe, 11.09 GiB/card @ 32K, 11.52 GiB/card @ 128K)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --tp 2 --devices 2,3 --ctx 131072 --port 8080
```

## Measured Benchmarks (`1×` & `2×` RTX 3090 vs `llama.cpp` `0a59041`)

All runs measured on GPUs `2` (`TP=1`) and `2,3` (`TP=2`) with `Q8_0` KV cache (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0` on `llama.cpp` `0a59041` built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`):

| GPUs | Engine / Mode | `pp512` (t/s) | `pp4096` (t/s) | `tg` Short | `tg128 @ 512` | `tg128 @ 4096` | `64K / 128K` NIAH | Turn-2 Prefix Cache (`4K`, 99.6% hit) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`flint` NVFP4)** | **4,833.2** | **6,492.6** *(**+41.2%**!)* | **234.33 t/s** *(4.27 ms/tok, **+49.9%**)* | **219.79 t/s** | **196.50 t/s** | **64K PASS** (`72.2 t/s`, `21.90 GiB`) / **128K PASS** (`44.6 t/s`, `22.83 GiB`) | **58.7 ms** vs `1,415.2 ms` (**24.1× faster TTFT**) | **21.30 GiB** *(22.83 @ 128K)* |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench`) | 4,836.0 | 4,597.0 | 156.32 t/s | — | — | — | — | 21.07 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8)** | **5,626.1** *(**+18.7%**!)* | **7,849.3** *(**+26.0%**!)* | **260.59 t/s** *(3.84 ms/tok, **+67.3%**)* | **239.42 t/s** | **215.81 t/s** | **128K PASS** (`978.1 t/s` pf, `47.75 t/s` dec, `11.52 GiB/card`) | **52.6 ms** vs `1,803.8 ms` (**34.3× faster TTFT**, `48/48` exact) | **10.79 GiB** *(11.52 @ 128K)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row`) | *Fails to load* | *Fails to load* | *`CUDA0 does not support split buffers`* | — | — | — | — | — |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm layer`) | 4,738.2 | 6,228.5 | 155.79 t/s *(0% scaling)* | — | — | — | — | ~11.0 GiB |

## Live HTTP E2E (`2× RTX 3090`, `--tp 2 --ctx 32768`, `11,361 MiB / card`)

- **`/v1/chat/completions`**: Greedy (`temp=0`) & sampled (`temp=0.6, top_p=0.9`), SSE streaming + early client disconnect recovery verified with zero lockups.
- **`/v1/messages`**: Anthropic Messages API (`"Red Planet?"` -> `"<think>...Red Planet is Mars.</think>Mars"`, clean `end_turn` stop token).
- **`/v1/decisions`**: 3-question single-pass calibrated logit scoring in **`328.5 ms`** (`109.5 ms / question`, **`201 / 307` = `65.5%`** shared-state prefix cache hit; `is_billing = 0.9967`, `team = billing (0.9999)`).
- **`/v1/systemone`**: 3-question JSON classification in **`329.1 ms`** (`109.7 ms / question`, `is_billing = 0.0161`, `team = engineering (0.9992)`).

## Key `sm_86` Architecture Details

- **Fused `[Q; K; V]` & `[gate; up]` NVFP4 Projections + Concurrent `stream_aux` Shared-Expert Overlap**: Exploits identical per-tensor `.scale` factors across all 49 layers (`49/49` QKV, `2/2` dense GU, `47/47` shared-expert GU) and overlaps the always-active shared expert on `stream_aux` concurrently with router + routed MoE inside captured CUDA Graphs, paired with vectorized BF16 `w_router` (`qsc_gemv_bf16_m4` on decode, native `qsc_gemm_hmma_bf16_bf16_128x128` on prefill).
- **2-Row ILP Direct-Indexed `M=1` NVFP4 MoE (`qsc_moe_w13_nvfp4_m1`, `qsc_moe_w2_nvfp4_m1`) + Pure `HMMA.16816.F32.BF16` `BK=64` Dense & MoE Prefill (`100 KiB` SMEM carveout = 2 CTAs/SM)**: Eliminates inner-loop per-subblock FP32 scaling, achieves 100% 32-byte HBM sector utilization with zero `cuBLAS`, and keeps `LOCAL:0` across every cubin.
- **GQA-8 Shared-KV Split-K Decode (`fl_attn_decode_gqa8_part`) + 8-Warp `exp2f` `HMMA.16816` FA2 Prefill (`fl_attn_prefill_tc`, `128` Q-rows = `16` tokens/CTA)**: `16×` KV reuse, hoisted div/mod, branchless unmasked interior tiles, learned `attn_sinks[h]` epilogue, fused `Q8_1_16` output quant, and `0` hazards under `compute-sanitizer --tool racecheck`.
- **Fused `tp2_push_sum_bf16` F32-Residual + RMSNorm + `Q8_1_16` (`TP=2`) & Two-Stage Vocab Argmax**: Vectorized 128-bit `tp2_ld_cv_u4` PCIe reads + fused F32 residual/RMSNorm eliminate `98` launches/token, pushing `2× RTX 3090` (`239.25 t/s` short, `223.24 t/s` @ `512`, `202.18 t/s` @ `4K`) well ahead of single-card RTX 3090 at half the VRAM per GPU.

## Block-8 `Flint-DFlash2` Speculative Decoding (`TP=1` CUDA & 600 W RTX PRO 6000)

On `TP=1` CUDA (`>= 24.1 GiB` VRAM, e.g. RTX 5090 / RTX PRO 6000), drop `incoai/Flint-DFlash2-GGUF` (`Flint-DFlash2-Q8_0.gguf`) next to `Flint-v1.1-NVFP4.gguf` (or in `./dflash/` or pass `--draft` / `perf_flint --dflash`). `lunatic-local serve` auto-discovers it (`--n-draft 0` disables) with single-pass `m = 2..=8` CUDA-graphed verification, confidence gating (`LUNATIC_DFLASH_PMIN=0.45`), `FlintPrefixSlot` drafter snapshots, and `T >= 0` exact speculative rejection sampling.

- **600 W `RTX PRO 6000` (`sm_120a`, `24.03 GiB` @ `32K`, zero env flags):** **`871.9 tok/s`** `tg128` (`18,628.2 tok/s` `pp4096` w/ taps, `22,444.5 tok/s` pure `M=1` `pp4096`), **`782.2 tok/s` JSON / `698.5–707.3 tok/s` Python / `370.5 tok/s` prose** end-to-end HTTP (`458.0 tok/s` CLI prose, **`385.9–447.2 tok/s`** `T=0.6` sampled), **`256/256 × 3` exact greedy parity** (`--verify-dflash-parity`) and **`100%` exact `T=0.6` seeded parity** vs `--n-draft 0`.

