# 2026-12-30 Full-Catalog Optimization & Verification Sweep on 1× & 2× NVIDIA RTX 5090 (32GB, `sm_120a`)

## Hardware & Environment

- **Machine:** Vast.ai contract `68903770` (destroyed after log harvest; all 31 pre-existing instances untouched):
  - **`2× NVIDIA GeForce RTX 5090`** (`32,607 MiB` / `31.4 GiB` GDDR7 @ **`1,792 GB/s`** each = `3,584 GB/s` aggregate, `sm_120a`, **`170 SMs`**, **`96 MiB` L2 cache**; GPU 1 at full **`575 W`** TDP used for all `1×` single-card measurements, GPU 0 at `400 W`)
  - **PCIe Gen5 x16 (`54.2 GB/s`)**, dual-socket **AMD EPYC 9654** (`TURIN2D24G-2L`, `SYS` cross-socket topology), `170.8 GiB` cgroup v2 RAM, driver `620.70.06`, CUDA `13.1`.

---

## High-SM Blackwell (`sm_120a`, 170/188 SMs) Fixes & Optimizations (Before vs. After)

1. **Eliminate the `M = 33..255` legacy Ampere `Q8_0` `IMMA32` fallback hole on high-SM Blackwell (`crates/cuda/src/qsc_cuda.rs:1836, 2410`):**
   - On non-compact Blackwell (`sm_count > 84`: RTX 5090 170 SMs, RTX PRO 6000 188 SMs), `w4a16_max_m` was `32` and `mxfp8_min_m` was `256`, causing every `M = 33..255` call (including `TREE=64`, `C=64` batched decode, and medium prompt prefills) to fall back to `Q8_0`-activation `IMMA32`.
   - Unifying `w4a16_max_m = 64` and `mxfp8_min_m = 65` across all `has_nvfp4_hw()` GPUs (and returning `false` from `nvfp4_rep_needs_q8{_for}`) fixed 4/5 `glimmer_cuda_parity` failures (`TREE=64` + `Q=1` decision chat parity) and lifted `Qwen3.5-9B NVFP4 --slots 64` aggregate decode at every concurrency level:
     - `C=1`: `178.4 -> 182.0` (`+2.0%`), `C=4`: `671.4 -> 706.0` (`+5.2%`), `C=8`: `1,161.9 -> 1,249.3` (`+7.5%`), `C=16`: `1,686.7 -> 1,849.0` (`+9.6%`), `C=32`: `2,083.2 -> 2,331.9` (`+11.9%`), **`C=64`: `1,890.6 -> 2,606.2 tok/s` (`+37.9%`!)**.
2. **Unlock single-launch fused `NVFP4` greedy argmax on `sm_count >= 128` (`crates/cuda/src/qsc_cuda.rs:2259`):**
   - `launch_nvfp4_w4a16_greedy_argmax_unpadded` previously forced `want_sk >= 2` whenever `sm_count >= 128 && m <= 64`, unconditionally returning `Ok(false)` even on wide vocabularies (`201K` vocab = `1,571` CTAs >= `2 * 170 = 340`). Setting `want_sk = 1` whenever `tiles >= 2 * sm_count` fixed the 5th `glimmer_cuda_parity` failure (`nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row`) and enabled single-launch fused greedy argmax on RTX 5090 & PRO 6000.
3. **Unlock `W4A4` (`OMMA.SF.16864`) + `BF16` `d_h` + `QMMA.MXFP8` FA3 prefill (`m >= 128`) & `BurstEdit 64` on all Blackwell GPUs (`crates/cuda/src/qsc_cuda.rs:1899-2056`, `glimmer.rs:1595, 1807, 2527, 2729, 3352`, `glimmer_dflash2.rs:2890, 3206`):**
   - Kept `m < 128` verify/decode strictly on exact `W4A16` (`!is_compact_blackwell() && m < 128` opt-out for `W4A4` prequant) so decode keeps full `BF16`-activation precision while `m >= 128` prefill gets full `3,352 TFLOPS` FP4 Tensor-Core throughput:
     - **`1× RTX 5090` (`575 W`) Muse Glimmer 1.5 30B `NVFP4` + `DFlash-2`:** `PP4096` `13,155.3 -> 18,713.6 tok/s` (**`+42.3%`**, `311.4 -> 218.9 ms`), **`32K` NIAH prefill `10,751.6 -> 16,005.3 tok/s`** (**`+48.9%`**, `2.92 -> 1.96 s`, `PASS`), `68`-tok TTFT `22.7 -> 15.8 ms` (**`-30.4%`**), round latency `14.19 -> 14.16 ms/rnd`.
     - **`2× RTX 5090` (`TP=2`, `SYS`) Muse Glimmer 1.5 30B `NVFP4` + `DFlash-2`:** `PP4096` `12,636.9 -> 15,176.7 tok/s` (**`+20.1%`**), `68`-tok TTFT `17.8 -> 14.3 ms` (**`-19.7%`**), round latency `10.88 -> 10.83 ms/rnd`.
4. **A/B decision — kept `VisionEncoderCuda` Split-K disabled on `sm_120a` (`crates/cuda/src/vision.rs`):**
   - Live A/B on `1× RTX 5090` (`575 W`) Glimmer 50L W8A8 ViT: Split-K OFF **`56.5 ms`** (`448×448`) / `252.0 ms` (`1120×840`) beat Split-K ON (`61.6 ms` / `274.0 ms`), so `vision.rs` stayed `matches!(cc, 86 | 89)`.

---

## Measured Benchmarks — `1×` (`575 W`) & `2× NVIDIA RTX 5090 32GB` (`170 SMs`, `1,792 GB/s`, Gen5 x16 `SYS`)

### LLMs & Multimodal Vision
| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | **`NVFP4` + `DFlash-2`** (`W4A4` pf + `MXFP8` FA3 + `W4A16` dec) | **`18,714`** (`1×`) · **`15,177`** (`2×`) `pp4096` | `130–131` (`1×` @ `32K`) | **`468–488`** (`1×`, `15.8 ms` TTFT) · **`655–692`** (`2×`, `14.3 ms` TTFT) · **`56.5 ms`** warm `448²` ViT (`1×`) | **32K NIAH PASS** (`16,005 t/s`, `1.96 s`, `1×`) · 5/5 Vision exact | `21.94` (`+1.92` ViT) / `13.95 & 9.62 GiB` |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | **`NVFP4` + `Flint-DFlash2`** (`kv=q8_0`) | **`16,604`** (`1×`) · **`17,598`** (`2×`) `4K` NIAH | `343–447` (`1×`) · `335–346` (`2×`) | **`516.3 / 755.2 / 383.6`** (`1×` code/JSON/prose) · **`606.1`** (`2×` JSON) | **`128/128 × 3` exact** (`1×` & `2×`) · NIAH PASS | `21.85` (`1×`) / `11.44 GiB` (`2×`) |
| **Qwen4-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `DFlash-2`** (`2×` `VramSharded` PLE) | **`17,891`** (`1×`) · **`20,679`** (`2×`) `pp2048` | **`358.9–359.1`** (`2×`) | **`628.4 / 721.2 / 965.4`** (`2×` math/Py/JSON!) | `24/24` llama.cpp · `128/128` JSON | `19.46` (`1×`) / `16.57 GiB` (`2×`) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | **`18,366`** (`1×` `pp4096`) | `326–370` (`1×`) | **`429–485`** (`1×` MTP) · **`695.0`** (`1×` DF JSON) · **`720.9`** (`2×` DF JSON) | MTP `64/64×3` · **`128/128 × 3`** (`2×` DF) | `19.00` (`1×`) / `9.96 GiB` (`2×`) |
| **Qwen3.8-27B** | `1×` / `2×` | **`NVFP4` + `MTP` / `DFlash-2`** (`kv=f16`) | **`7,089`** (`1×`) · **`7,461`** (`2×`) `pp4096` | `69–81` (`1×`) · `116–117` (`2×`) | **`120–123`** (`1×` MTP) · **`343 / 233 / 384`** (`1×` DF) · **`163–170`** (`2×` MTP) · **`478 / 393 / 560`** (`2×` DF) | MTP `64/64×3` · **`128/128 × 3`** (`2×` DF!) | `23.80` (`1×` DF) / `13.32 GiB` (`2×` DF) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) + `--slots 64` | **`23,456`** `pp4096` | `207–244` | **`284–310`** MTP · **`1,849 / 2,332 / 2,606.2 t/s` agg** (`C=16 / 32 / 64`, `+37.9%` @ `C=64`) | MTP `64/64×3` exact | `6.35 GiB` |
| **Inkling-2-Mini** | `1×` / `2×` | **`HF + mtp`** (`96 MiB` L2 prefetch) | **`8,771`** (`1×` `2K`) · **`11,196 / 12,043`** (`2×` `2K/4K`) | — | **`549.2`** (`506.7` E2E, `19.6 ms` TTFT) `1×` · **`792.6`** (`718.9` E2E, `16.6 ms` TTFT) `2×` | `96 MiB` L2 prefetch active | `18.15` (`1×`) / `10.48 GiB` (`2×`) |
| **Nemotron-3.5-Lightning-30B-A3B** | `1×` / `2×` | **`Q4_0` + external `mtp-Q4_0`** | **`15,876`** (`1×`) · **`20,357`** (`2×`) `pp2048` | `363–365` (`1×`) · `444–455` (`2×`) | **`480–547`** (`749` burst) `1×` · **`590–719`** (`943` burst) `2×` | **`128/128 × 3` exact** (`1×` & `2×`) | `18.87` (`1×`) / `9.62 GiB` (`2×`) |
| **Nemotron-3-Nano-4B / Decision-8B** | `1×` | `Nano-4B Q8_0` · `Decision-8B Q4_K_M` | **`19,489`** (`4B` `pp2048`) | — | **`1,097.5 t/s`** (`4B` burst, `0.91 ms/tok`) · **`48.0 ms`** 3-Q `/v1/systemone` (`8B`) | Exact calibrated scores | `4.72 / 5.0 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** (`W4A4`, `K=1..4`) | **`24,380 / 16,813 / 12,816 / 10,408`** (`4K`) | **`339.3 / 234.9 / 181.6 / 147.2`** | — | `6.7–13.2 ms` TTFT | `6.64 GiB` (`32K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | — | `144–166` (`1×`) · `150–167` (`2×`) | `137–146` (`1×`) · `147–151` (`2×`) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`35,182` / `38,596`** `pp512` (`13.3 ms`) | **`777.0` / `656.7`** (`1,044 / 1,250 GB/s`) | — | Exact Chinese→English translation | `2.40 / 3.00 GiB` |

### Speech, TTS, Diarisation & Voice ID (`1×` RTX 5090 `575 W`)
| Model | Quant / Mode | Latency / TTFA | Throughput | VRAM / RSS |
|---|---|---|---|---|
| **Caramel-2 1.1B (48 kHz TTS)** | `steps=7, b=1` / `16, 1` / `16, 4` | `1.30 / 2.39 / 3.95 s` (`21–22.4 s` audio) | **`16.24× / 9.38× / 5.47× RT`** | `2.28 GiB` |
| **Qwen3-TTS-12Hz `0.6B` / `1.7B`** | `q8_0` (`f16`) `--chunk-frames 4` | **`18.6 ms`** (`20.3`) / **`25.2 ms`** (`27.2`) TTFA | **`24.05×`** (`17.72×`) / **`19.59×`** (`13.52×`) RT | `4.4 / 6.3 GiB` RSS |
| **Cohere Transcribe 2.0 Nano / Full** | `q4_1` (`q8_0`) on `22.40 s` speech | **`28.0 ms`** (`30.0`) / **`52.7 ms`** (`54.3`) | **`801.3×`** (`746×`) / **`425.2×`** (`412×`) RT | `0.5 / 1.6 GiB` |
| **Nemotron-3.5-ASR Streaming 0.6B** | `q4_1` (`q8_0`) on `22.40 s` speech | **`23.4 ms`** (`24.1`) | **`957.0×`** (`930.5×`) RT | `0.8 / 1.1 GiB` |
| **Whisper Large v3 Turbo / v3** | `q4_1` (`q8_0`) on `22.40 s` speech | **`39.7 ms`** (`42.3`) / **`129.6 ms`** (`142.4`) | **`563.9×`** (`529×`) / **`172.9×`** (`157×`) RT | `0.8 / 2.0 GiB` |
| **Nemotron-3-Diarization** *(prev. §7)* | `f16` (`99.67 min` tiled / `97.6 s`) | **`2.54 ms`** (`97.6 s`) / `572 ms` GPU step | **`10,455× RT`** GPU (`6,950×` E2E) | `0.27 GiB` |
| **Voice ID (`ECAPA-TDNN` CUDA)** | `1.5 / 5 / 15 / 30 s` clips | **`0.98 / 1.77 / 2.66 / 3.94 ms`** | **`1,529× / 2,823× / 5,648× / 7,620× RT`** | `505 MiB` RSS |

---

## Verification

- **Live `sm_120a` 170-SM RTX 5090 GPU test suites (`150/150` passed, `0` failures):**
  - `cuda --lib` (`56/56`), `qsc_parity` (`35/35`), `qwen35_nvfp4_and_spec` (`6/6`), `vit_cuda_parity` (`9/9`), `dory2_cuda` (`13/13`), `glimmer_cuda_parity` (`31/31` — up from `26/31`).
- **Multi-arch CUDA compile check:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p lunatic-local -p cuda -p serve --tests`.
