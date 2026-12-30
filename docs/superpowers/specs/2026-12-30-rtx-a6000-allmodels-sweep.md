# 2026-12-30 Full-Catalog Verification & Benchmark Sweep on 1× (48GB) & 2× (96GB) NVIDIA RTX A6000 (`sm_86`)

## Hardware & Availability Note (`TP=4`)

- **Machine:** Vast.ai contract `69004317` (destroyed after log harvest; all 31 pre-existing instances untouched):
  - **`2× NVIDIA RTX A6000`** (`49,140 MiB` / `47.4 GiB` GDDR6 ECC @ **`768 GB/s`** each = `1,536 GB/s` aggregate, `sm_86` Ampere, **`84 SMs`**, full **`300 W`** power limit, `PHB` P2P PCIe Gen3 x16 `11.2 GB/s`, `PeerBarPush` + `HostMappedPush`)
  - Dual **Intel Xeon Gold 6248R** (`48` threads), `377 GiB` RAM, driver `580.178.04`, CUDA `12.8/13.0`.
- **`TP=4` availability:** Zero `4× RTX A6000` (and zero `4× A40`) machines were rentable on Vast.ai at the time of this sweep (all 23 listed `4×`/`6×` RTX A6000 machines were `rentable=False` across both on-demand and interruptible pools), so live measurements cover **`TP=1` (48 GB)** and **`TP=2` (96 GB)**. Multi-GPU `TP=4` code paths remain covered in `glimmer_q4k`, `qwen4`, `nemochonk_runner`, and `runner` (Inkling).

---

## Bugs Caught & Fixed on Live 48 GB `sm_86` Hardware

1. **Prevent out-of-bounds `cuMemcpyAsync` `SIGSEGV` in `GlimmerDFlash2Cuda` (`crates/cuda/src/glimmer_dflash2.rs` + `crates/cuda/tests/glimmer_cuda_parity.rs:3218`):**
   - `glimmer_dflash2_slim_q8_conv_and_fused_dyn_conv_nvfp4_parity` segfaulted inside `libcuda.so` (`cuMemcpyAsync`) on driver `580.178.04`: the test uploaded raw `Q8_0` `token_embd.weight` bytes (`557 KiB`) into a buffer `GlimmerDFlash2Cuda` indexed as `BF16` (`mask_token_id = 2047` -> offset `1,048,064`, reading `491 KiB` past EOF into an unmapped page!).
   - Deduplicated the 3 `mask_embed_ready` copy sites into `GlimmerDFlash2Cuda::ensure_mask_embed_ready` with an explicit `ensure!(off + row_bytes <= target_embed.len(), ...)` bounds check, and fixed the test to upload `BF16` embedding bytes.
2. **Ampere `sm_86` `NVFP4` `M=24` vs `M=1` near-tie guard (`crates/cuda/tests/glimmer_cuda_parity.rs:883`):**
   - `glimmer_q6kp_and_q8p_screened_head_keep_dflash2_shortlist_and_verify32_parity` asserted 24/24 bit-exactness between `M=24` (`Q8_1_16` IMMA) and `M=1` (`GEMV`) for `Canonical::Nvfp4` even off Blackwell (`cross_m_bit_exact() == false`, where RTX A6000 matched `23/24` with 1 near-tie). Gated strict 24/24 on `trunk_c == Canonical::Nvfp4 && cross_m_bit_exact()`, matching the existing `>= 23/24` branch for `Q8_1_16`-activation trunks.

---

## Measured Benchmarks — `1×` (48 GB) & `2×` (96 GB) NVIDIA RTX A6000 (`84 SMs`, `768 GB/s`, `300 W`, `PHB`)

### LLMs & Multimodal Vision
*(Earlier `1×`/`2×` `Inkling-2-Mini` & `Qwen3.5-27B IQ4_XS` results on PCIe/NVLink A6000 remain in `docs/superpowers/specs/2026-12-09-rtx-a6000-sm86-benchmarks.md`.)*

| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **NemoChonk-Nano-95B-A7B** | `1×` / `2×` | **`DMix-IQ2_XXS`** (`kv=fp8_ds_mla`, **95B on 1 card!**) | `966.6` (`1×`) · **`1,553.2`** (`2×`) `pp2048` | **`86.4`** (`1×`) · **`112.2 t/s`** (`2×`) | — | Deterministic 3/3 SHA-256 · **32K NIAH PASS** (`1,573 t/s`, `2×`) | `28.71` (`1×`) / `15.88 GiB` (`2×`) |
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | **`INT4-Q4_K` + `DFlash-2`** (`GlimmerQ4k`) + W8A8 Vision | `1,568` (`1×`) · **`2,089`** (`2×`) `pp512` | — | **`188.8 t/s`** (`1×`) · **`236.5 t/s`** (`2×`) · **`289.0 ms`** warm `448²` ViT (`1×`) | 5/5 Vision exact | `17.89` (`+1.92` ViT) / `11.76 & 7.38 GiB` |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | **`NVFP4` + `Flint-DFlash2`** (`kv=q8_0`) | **`6,718`** (`1×`) · **`6,753`** (`2×`) `4K` | `192–246` (`1×`) · `199–207` (`2×`) | **`227.3 / 331.3 / 202.7`** (`1×` code/JSON/prose) · **`207.1 / 323.7 / 195.5`** (`2×`) | **`128/128 × 3` exact** (`1×` & `2×`) · NIAH PASS | `22.98` (`1×`) / `12.38 GiB` (`2×`) |
| **Qwen4-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `DFlash-2`** (**auto GPU PLE on `1× 48 GB`!**) + `--slots 16` | **`6,701`** (`1×`) · **`7,125`** (`2×`) `pp2048` | `165–168` (`1×`) · `188–190` (`2×`) | `1×`: **`335 / 419 / 446.6`** DF + **`619.2 t/s` agg** (`--slots 16`) · `2×`: **`379 / 445 / 489.7`** DF | `24/24` llama.cpp · **`128/128 × 3` exact** (`1×` & `2×`!) | `32.12` (`1×`) / `17.56 GiB` (`2×`) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | **`7,806`** (`1×`) · **`7,598`** (`2×`) `pp4096` | `170–194` (`1×`) · `203–210` (`2×`) | `1×`: **`225–235`** MTP · **`221 / 345 / 396.5`** DF · `2×`: **`272–295`** MTP · **`412.4`** DF JSON | MTP `64/64×3` · **`128/128 × 3`** (`1×` DF!) | `19.95` (`1×`) / `10.92 GiB` (`2×`) |
| **Qwen3.8-27B** | `1×` / `2×` | **`NVFP4` + `MTP` / `DFlash-2`** (`kv=f16`) | `1,392` (`1×`) · **`1,862`** (`2×`) `pp4096` | `34–40` (`1×`) · `56–57` (`2×`) | `1×`: **`60`** MTP · **`99 / 64 / 110.6`** DF · `2×`: **`87–90`** MTP · **`142 / 93 / 155.2`** DF | MTP `64/64×3` · **`128/128 × 3`** (`2×` DF!) | `25.50` (`1×`) / `15.68 GiB` (`2×`) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) + `--slots 64` | **`4,218`** `pp4096` | `89–136` | **`165–182`** MTP · **`457 / 494 / 694.0 t/s` agg** (`C=16 / 32 / 64`) | MTP `64/64×3` exact | `8.23 GiB` |
| **Nemotron-3.5-Lightning-30B-A3B** | `1×` / `2×` | **`Q4_0` + external `mtp-Q4_0`** | **`7,348`** (`1×`) · **`8,221`** (`2×`) `pp2048` | `168–169` (`1×`) · `204–223` (`2×`) | **`221–266`** (`357` burst) `1×` · **`266–341`** (`469` burst) `2×` | **`128/128 × 3` exact** (`1×` & `2×`) | `20.03` (`1×`) / `10.67 GiB` (`2×`) |
| **Nemotron-3-Nano-4B / Decision-8B** | `1×` | `Nano-4B Q8_0` · `Decision-8B Q4_K_M` | **`9,222`** (`4B` `pp2048`) | — | **`461.9 t/s`** (`4B` burst) · **`153.1 ms`** 3-Q `/v1/systemone` (`8B`) | Exact calibrated scores | `6.17 / 5.0 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** (`K=1..4`) | **`6,142 / 4,321 / 3,284 / 2,662`** (`4K`) | **`169.0 / 123.7 / 97.5 / 79.1`** | — | `18.6–41.7 ms` TTFT | `6.64 GiB` (`32K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | — | `84–95` (`1×`) · `87–98` (`2×`) | **`107.7–145.9`** (`1×` EAGLE3) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`14,785` / `16,640`** `pp512` | **`373.9` / `214.8`** | — | Exact Chinese→English translation | `2.39 / 3.00 GiB` |

### Speech, TTS, Diarisation & Voice ID (`1×` RTX A6000 48GB)
| Model | Quant / Mode | Latency / TTFA | Throughput | VRAM / RSS |
|---|---|---|---|---|
| **Caramel-2 1.1B (48 kHz TTS)** | `steps=7, b=1` / `16, 1` / `16, 4` | `2.33 / 4.14 / 7.19 s` (`20.3–21.9 s` audio) | **`8.93× / 5.30× / 2.83× RT`** | `2.28 GiB` |
| **Qwen3-TTS-12Hz `0.6B` / `1.7B`** | `q8_0` (`f16`) `--chunk-frames 4` | **`34.3 ms`** (`38.1`) / **`48.4 ms`** (`54.6`) TTFA | **`11.90×`** (`9.20×`) / **`9.12×`** (`6.26×`) RT | `4.2 / 6.2 GiB` RSS |
| **Cohere Transcribe 2.0 Nano / Full** | `q4_1` (`q8_0`) on `21.92 s` speech | **`62.9 ms`** (`67.0`) / **`113.9 ms`** (`134.3`) | **`348.6×`** (`327×`) / **`192.5×`** (`163×`) RT | `0.5 / 1.6 GiB` |
| **Nemotron-3.5-ASR Streaming 0.6B** | `q4_1` (`q8_0`) on `21.92 s` speech | `49.6 ms` (**`45.6 ms`** `q8_0`) | `441.8×` (**`480.3×`** `q8_0`) RT | `0.8 / 1.1 GiB` |
| **Whisper Large v3 Turbo / v3** | `q4_1` (`q8_0`) on `21.92 s` speech | **`104.3 ms`** (`121.0`) / **`258.6 ms`** (`277.3`) | **`210.1×`** (`181×`) / **`84.8×`** (`79×`) RT | `0.8 / 2.0 GiB` |
| **Nemotron-3-Diarization** | `f16` on `21.92 s` speech | **`3.3 ms`** (`2.4 ms` steps) | **`6,644× RT`** | `0.20 GiB` |
| **Voice ID (`ECAPA-TDNN` CUDA)** | `1.5 / 5 / 15 / 30 s` clips | **`1.75 / 2.83 / 5.03 / 10.46 ms`** | **`858× / 1,767× / 2,984× / 2,868× RT`** | `300 MiB` RSS |

---

## Verification

- **Live `sm_86` 48 GB RTX A6000 GPU test suites (`167/167` passed, `0` failures):**
  - `cuda --lib` (`56/56`), `qsc_parity` (`35/35`), `qwen35_nvfp4_and_spec` (`6/6`), `vit_cuda_parity` (`9/9`), `dory2_cuda` (`13/13`), `qwen4_slots_parity` (`17/17`), `glimmer_cuda_parity` (`31/31` — fixed the `SIGSEGV` + `sm_86` near-tie check).
- **Multi-arch CUDA compile check:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p lunatic-local -p cuda -p serve --tests`.
