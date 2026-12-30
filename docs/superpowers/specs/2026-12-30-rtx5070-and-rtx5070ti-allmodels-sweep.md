# 2026-12-30 Full-Catalog Optimization & Verification Sweep on 1×/2× NVIDIA RTX 5070 Ti (16GB) and 1×/2× NVIDIA RTX 5070 (12GB) (`sm_120a`)

## Hardware & Environments

1. **2× NVIDIA GeForce RTX 5070 Ti 16GB** (Vast.ai contract `68879675`, destroyed after log harvest; all 31 pre-existing instances untouched):
   - `16,303 MiB` GDDR7 @ **`896 GB/s`** each (`1,792 GB/s` aggregate), `sm_120a`, **`70 SMs`**, `250 W` TDP / `300 W` max, **PCIe Gen5 x16 (`55.1 GB/s`)**, single-socket **AMD Ryzen Threadripper 9970X** (`TRX50 AI TOP`, `NODE`), `125 GiB` host RAM (`84.9 GiB` cgroup v2), driver `615.71.09`, CUDA `13.1`.
2. **2× NVIDIA GeForce RTX 5070 12GB** (Vast.ai contract `68881161`, destroyed after log harvest):
   - `12,227 MiB` (`11.94 GiB`) GDDR7 @ **`672 GB/s`** each (`1,344 GB/s` aggregate), `sm_120a`, **`48 SMs`**, `250 W` TDP / `280 W` max, **PCIe Gen5 x8 (`27.2 GB/s`)**, single-socket **Intel Core Ultra 5 245K** (`ASUS Pro WS Z890-ACE SE`, `PHB`), `125 GiB` RAM, driver `595.91.07`, CUDA `13.1`.

---

## Code Changes & Root-Cause Fixes

1. **Mid-range Blackwell `<= 84`-SM unlock (`crates/cuda/src/runtime.rs`, `glimmer_dflash2.rs`):**
   - Extended `Kernels::is_compact_blackwell()` from `sm_count <= 64` to **`sm_count <= 84`** (covering RTX 5060 `30`, 5060 Ti `36`, 5070 `48`, **5070 Ti `70`**, and 5080 `84` SMs; still excluding 170/188-SM RTX 5090 / PRO 6000).
   - On `2× RTX 5070 Ti` `Muse Glimmer 1.5 30B NVFP4`: lifted `PP512` `7,857 -> 9,504 tok/s` (`+21.0%`), `PP4096` `7,820 -> 9,856 tok/s` (`+26.0%`), `32K` NIAH prefill `6,782 -> 9,194 tok/s` (`+35.6%`, `3.41 s`, `PASS`), and `68`-tok TTFT `28.6 -> 22.5 ms` (`-21.3%`).
2. **Discrete `Sm120a` `W4A16` DFlash-2 shortlist head (`crates/cuda/src/glimmer_dflash2.rs`):**
   - Live A/B on `2× RTX 5070 Ti`: `W4A4` shortlist head saved only `0.02 ms/rnd` (`2.76` vs `2.78 ms`) on GDDR7 while lowering acceptance (`5.94` vs `6.81 tok/rnd`, `364.3` vs **`417.4 tok/s`** LRU-512). Kept `allow_w4a4_head` strictly `Sm::Sm121a`-default (`LUNATIC_DF2_HEAD_W4A4=1` opt-in), giving **`+14.6%`** decode while preserving `Q8_0` conv/selector VRAM savings.
3. **Strict-driver `copy_uva_async` fix (`crates/cuda/src/glimmer_dflash2.rs`):**
   - `d_mask_embed` initialization called `copy_dtod_async` (`cuMemcpyDtoDAsync_v2`) with a `HostMapped` `target_embed: &MemBuffer` source pointer, throwing `CUDA_ERROR_INVALID_VALUE` on NVIDIA driver `595.91.07` (RTX 5070). Switched all 3 call sites to `copy_uva_async` (`cuMemcpyAsync`).
4. **12 GB `GlimmerCuda` `TP=2` automatic `chunk <= 512` cap (`crates/cuda/src/glimmer.rs`):**
   - Clamped `eff_chunk <= 512` when `min(dev0.total_mem(), dev1.total_mem()) <= 14 GiB`, dropping `2× RTX 5070 12GB` `Muse Glimmer 1.5 30B NVFP4 + DFlash-2` from OOM (`chunk=4096`) to **`10.59 / 7.63 GiB`** (`5,167 tok/s` `pp4096`, **`326.8 tok/s`** LRU-512, **`32K` NIAH PASS** at `10.49 GiB`).
5. **cgroup v2/v1 reclaimable page-cache headroom fix (`crates/cuda/src/runtime.rs`):**
   - `read_cgroup_mem_headroom_bytes()` previously computed `memory.max - memory.current` without subtracting reclaimable page cache (`inactive_file`/`file` in `memory.stat`), falsely reporting `0.00 GiB` host-KV and prefix-cache headroom in containers after reading large GGUFs (observed on `5070 Ti` `84.9 GiB` cgroup). Added `cgroup_headroom_from_stats` + unit test.
6. **70-SM `glimmer_cuda_parity` test sizing (`crates/cuda/tests/glimmer_cuda_parity.rs`):**
   - Scaled `vocab` & `unpadded_n` in `nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row` so `gn128 >= 4 * sm_count` (`want_sk == 1`) holds on 70-SM RTX 5070 Ti and 84-SM RTX 5080.

---

## Measured Benchmarks — `1×` & `2× NVIDIA RTX 5070 Ti 16GB` (`70 SMs`, `896 GB/s`, Gen5 x16)

### LLMs & Multimodal Vision
| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `2×` | **`NVFP4` + `DFlash-2`** (`W4A4` + `MXFP8` FA3) | **`9,504` `pp512` / `9,856` `pp4096`** | `85.6 t/s` | **`417.4`** (`Tree=16`) / **`419.5`** (`Tree=32`) LRU-512 (`22.5 ms` TTFT) | `16/32/64` exact · **32K NIAH PASS** (`9,194 t/s`, `3.41 s`) | `13.6 / 9.4 GiB` |
| **Muse Glimmer 1.5 30B** | `2×` / `1×` | `INT4-Q4_K` (`2×`) · `UD-IQ2_XS` + W8A8 ViT (`1×`) | `3,756` (`2×`) · `1,919` (`1×`) | `56.5` (`1×`) | **`388.1`** (`2×` LRU-512) · **`256.1 ms`** warm `448²` ViT E2E (`1×`) | Vision `"Red"` exact | `11.8/7.4` · `11.9` (`+1.92` ViT) |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | `UD-IQ2_XXS` (`1×`) · `NVFP4` (`2×`) + `Flint-DFlash2` | `7,571` (`1×` `pp2048`) · **`11,946`** (`2×` `pp4096`) | `283–392` / `309–312` | **`461.9 / 607.9 / 340.6`** (`1×` code/JSON/prose) · **`342.1 / 510.7`** (`2×` code/JSON) | **`128/128 × 3` exact** (`1×` & `2×`) · **32K NIAH PASS** (`6,924 t/s`) | `12.1` / `11.6 GiB` |
| **Qwen3.8-27B** | `2×` | **`NVFP4` + `MTP` / `DFlash-2`** | **`4,581.0`** `pp4096` | `65.8–67.3` | **`102.3–107.2`** MTP · **`291.1 / 208.6 / 343.8`** `DFlash-2` (math/code/JSON) | MTP `64/64×3` · `128/128` math/JSON · **32K NIAH PASS** (`91.8 t/s`) | `10.8` (`13.6` DF) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | `UD-IQ2_M` (`1×`) · `UD-IQ4_XS` (`2×`) + `MTP` / `DFlash-2` | **`6,092`** (`1×`) · **`10,876`** (`2×`) `pp4096` | `248–299` / `275–291` | **`347–374`** (`1×` MTP) · **`383–417`** (`2×` MTP) · **`420 / 534 / 663.2`** (`2×` DF) | MTP `64/64×3` (`1×` & `2×`) · `128/128` JSON | `11.7` / `9.0 GiB` |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) | **`10,305.7`** `pp4096` | `125–157` | **`194.3–206.5`** MTP · **`1,005.6 t/s` agg** (`--slots 16`, `62.8/req`) | MTP `64/64×3` exact | `5.6 GiB` |
| **Qwen3.5-4B** | `1×` | `Q8_0` + external `mtp-Q8_0` | **`9,452.1`** `pp4096` | `161–205` | **`278.2–286.4`** MTP (`1.63×`) | MTP `64/64×3` exact | `5.8 GiB` |
| **Qwen4-35B-A3B** | `1×` / `2×` | `UD-IQ2_M` (`1×`) · `UD-IQ4_XS` (`1×` stream, `2×` `DFlash-2`) | **`7,040`** (`1×`) · **`10,628`** (`2×`) `pp2048` | `222.1` (`1×`) · `170.3` (`1×` 4-bit stream) · `269–278` (`2×`) | **`314.5`** (`1×` MTP) · **`477.4 / 726.0 / 792.2`** (`2×` DF math/Python/JSON) | `24/24` llama.cpp (`2×`) · `128/128` JSON | `14.7` / `10.8 GiB` |
| **Inkling-2-Mini** | `1×` / `2×` | `UD-IQ3_XXS` (`1×`) · `HF` / `UD-IQ4_XS` (`2×`) | `4,137` (`1×`) · **`9,069 / 8,976`** (`2×` `pp2048`) | — | **`237.3`** (`1×`) · **`505.5`** (`2×` HF) · **`495.0`** (`2×` IQ4_XS) | `chunk=512/1024` auto | `12.7` / `9.9` / `9.2 GiB` |
| **Nemotron-3/3.5** | `1×` / `2×` | `Nano-4B` · `Decision-8B` · `Lightning-30B-A3B` (`2×`) | `10,816` (`4B`) · **`12,273`** (`30B` `pp2048`) | `331–333` (`30B`) | **`379–453` / `603.1`** (`30B`) · **`86.6 ms`** 3-Q `/v1/systemone` | **`128/128 × 3` exact** | `3.7 / 5.0 / 9.7 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** (`W4A4`) · GGUF `BF16` (`K=1..4`) | **`17,368 / 11,674 / 8,742 / 6,988`** (`NVFP4` `4K`) | **`256.0 / 174.0 / 131.0 / 105.4`** (`131..58` BF16) | — | `12.9–29.7 ms` TTFT | `6.64 GiB` (`32K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | `437–506` / `626–652` (`1K`) | `124.5` / `139.7` | **`145.9–179.6`** (`1×`) · **`153.5–178.4`** (`2×`) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`21,530` / `26,093`** `pp512` | **`496.0` / `392.6`** (`747 GB/s`) | — | `cos=0.99980`, exact argmax | `2.40 / 3.00 GiB` |

### Speech, TTS, Diarisation & Voice ID (`1×` RTX 5070 Ti 16GB)
| Model | Quant / Mode | Latency / TTFA | Throughput | VRAM / RSS |
|---|---|---|---|---|
| **Caramel-2 1.1B (48 kHz TTS)** | `steps=7, b=1` / `16, 1` / `16, 4` | `1.36 / 1.84 / 3.31 s` (`14–19 s` audio) | **`14.01× / 7.73× / 5.32× RT`** | `2.28 GiB` |
| **Qwen3-TTS-12Hz `0.6B` / `1.7B`** | `q8_0` (`f16`) `--chunk-frames 4` | **`25.6 ms`** (`29.2`) / **`39.4 ms`** (`43.7`) TTFA | **`16.94×`** (`12.33×`) / **`12.89×`** (`8.83×`) RT | `4.3 / 6.2 GiB` RSS |
| **Cohere Transcribe 2.0 Nano / Full** | `q4_1` (`q8_0`) on `14.24 s` speech | **`19.7 ms`** (`21.8`) / **`43.5 ms`** (`48.6`) | **`721.8×`** (`652×`) / **`327.5×`** (`293×`) RT | `446 MiB` / `1.45 GiB` |
| **Nemotron-3.5-ASR Streaming 0.6B** | `q4_1` (`q8_0`) on `14.24 s` speech | **`17.0 ms`** (`17.3`) | **`838.1×`** (`825.6×`) RT | `520 MiB` (`772`) |
| **Whisper Large v3 Turbo / v3** | `q4_1` (`q8_0`) on `14.24 s` speech | **`52.1 ms`** (`55.1`) / **`143.3 ms`** (`154.9`) | **`273.6×`** (`258×`) / **`99.4×`** (`92×`) RT | `729 MiB` / `1.52 GiB` |
| **Nemotron-3-Diarization** | `f16` on `14.24 s` speech | **`1.7 ms`** | **`8,557× RT`** | `206 MiB` |
| **Voice ID (`ECAPA-TDNN` CUDA)** | `1.5 / 5 / 15 / 30 s` clips | **`1.2 / 2.0 / 3.6 / 6.4 ms`** | **`1,300× / 2,467× / 4,209× / 4,674× RT`** | `361 MiB` RSS |

---

## Measured Benchmarks — `1×` & `2× NVIDIA RTX 5070 12GB` (`48 SMs`, `672 GB/s`, Gen5 x8 `PHB`)

### LLMs (12 GB Single-Card & 24 GB Dual-Card `TP=2` Fits)
| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH / Notes | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `1×` | `UD-IQ2_XXS` plain | `1,455` `pp512` | `48.0 t/s` | — | Fits 12 GB | `10.96 GiB` |
| **Muse Glimmer 1.5 30B** | `2×` | **`NVFP4` + `DFlash-2`** (auto `chunk=512`) | **`5,167`** `pp4096` (`5,686` plain) | `66.8 t/s` | **`326.8 t/s`** LRU-512 (`30.5 ms` TTFT) | **32K NIAH PASS** (`4,131 t/s`, `10.49/7.72 GiB`) | `10.59 / 7.63 GiB` |
| **Muse Glimmer 1.5 30B** | `2×` | `INT4-Q4_K` + `DFlash-2` | `2,683` `pp512` | — | **`292.7 t/s`** LRU-512 (`6.83 tok/step`) | Fits 2× 12 GB cleanly | `10.15 / 7.38 GiB` |
| **Flint v1.1** (`39.8B`) | `2×` | `NVFP4` plain (`32K`) | **`8,352`** `pp4096` | **`244.9 t/s`** | *(DFlash-2 exceeds 12 GB headroom)* | `1× UD-IQ2_XXS` OOMs 12 GB (`11.7 GiB`) | `11.05 GiB` |
| **Qwen3.8-27B** | `2×` | **`NVFP4` + `MTP`** (`chunk=512`) | **`2,989`** `pp4096` | `54.9–56.0` | **`89.5–90.8`** MTP (`1.62×`) | MTP `64/64×3` · **32K NIAH PASS** (`74.7 t/s`) | `10.38` (`10.46` @ 36K) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | `UD-IQ2_M` (`1×`) · `UD-IQ4_XS` (`2×`) + `MTP` / `DFlash-2` | **`4,689`** (`1×`) · **`6,260`** (`2×`) `pp4096` | `193.2` / `247–258` | **`332–358`** (`2×` MTP) · **`363 / 492 / 627.0`** (`2×` DF) | MTP `64/64×3` · `128/128` math & JSON | `10.96` (`1×`) · `8.8–9.8` (`2×`) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) | **`7,858`** `pp4096` | `96–119` | **`150.7–160.2`** MTP · **`749.2 t/s` agg** (`--slots 16`) | MTP `64/64×3` exact | `5.64 GiB` |
| **Qwen3.5-4B** | `1×` | `Q8_0` + external `mtp-Q8_0` | **`7,866`** `pp4096` | `128–161` | **`211.9–221.7`** MTP (`1.59×`) | MTP `64/64×3` exact | `5.76 GiB` |
| **Qwen4-35B-A3B** | `1×` | **`UD-IQ4_XS` NVMe MoE Stream** (`--moe-stream on`) | — | **`99.1 t/s` E2E** (warm!) | — | `4,865` pool slots (`7.72 GiB` pool) on 1× 12 GB! | `8.1 GiB` pool |
| **Qwen4-35B-A3B** | `2×` | **`UD-IQ3_XXS`** / `UD-IQ4_XS` + `DFlash-2` | **`7,496`** (`IQ3_XXS` `pp2048`) | `234–240` / `233–239` | **`492.5 / 678.2 / 717.0`** (`IQ3_XXS`) · **`460 / 481 / 714.6`** (`IQ4_XS`) | `128/128 × 3` (`IQ3_XXS`) · `24/24` llama.cpp (`IQ4_XS`) | `9.39` / `10.62 GiB` |
| **Inkling-2-Mini** | `2×` | **`HF + mtp`** / `UD-IQ4_XS + dspark` | **`6,570 / 6,536`** `pp2048` | — | **`435.5`** (`HF`) · **`409.9`** (`IQ4_XS`) | `1× UD-IQ3_XXS` exceeds 12 GB (`12.7 GiB`) | `9.82` / `9.07 GiB` |
| **Nemotron-3/3.5** | `1×` / `2×` | `Nano-4B` · `Decision-8B` · `Lightning-30B-A3B` (`2×`) | `7,983` (`4B`) · **`9,086`** (`30B` `pp2048`) | `280` (`30B`) | **`311–359` / `475.0`** (`30B`) · **`116.6 ms`** 3-Q `/v1/systemone` | **`128/128 × 3` exact** | `3.7 / 5.0 / 9.65 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** (`W4A4`) · GGUF `BF16` (`K=1..4`) | **`15,650 / 10,538 / 7,901 / 6,298`** (`NVFP4` `4K`) | **`200.5 / 137.7 / 104.4 / 84.2`** (`102..45.5` BF16) | — | `16.2–36.8 ms` TTFT | `6.64` (`NVFP4` `32K`) / `9.9` (`BF16` `8K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | — | `116.9` / `132.5` | **`141.9–173.3`** (`1×`) · **`150.4–174.7`** (`2×`) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`17,429` / `21,469`** `pp512` | **`398.0` / `309.4`** (`589 GB/s`) | — | `cos=0.99974`, exact argmax | `2.40 / 3.00 GiB` |

### Speech, TTS, Diarisation & Voice ID (`1×` RTX 5070 12GB)
| Model | Quant / Mode | Latency / TTFA | Throughput | VRAM / RSS |
|---|---|---|---|---|
| **Caramel-2 1.1B (48 kHz TTS)** | `steps=7, b=1` / `16, 1` / `16, 4` | `1.45 / 2.49 / 4.16 s` (`17–18.6 s` audio) | **`12.79× / 6.94× / 4.11× RT`** | `2.28 GiB` |
| **Qwen3-TTS-12Hz `0.6B` / `1.7B`** | `q8_0` (`f16`) `--chunk-frames 4` | **`28.7 ms`** (`35.0`) / **`45.2 ms`** (`53.8`) TTFA | **`14.97×`** (`10.31×`) / **`10.84×`** (`7.10×`) RT | `4.2 / 6.1 GiB` RSS |
| **Cohere Transcribe 2.0 Nano / Full** | `q4_1` (`q8_0`) on `17.28 s` speech | **`22.8 ms`** (`27.8`) / **`53.7 ms`** (`62.8`) | **`758.8×`** (`621×`) / **`321.6×`** (`275×`) RT | `446 MiB` / `1.45 GiB` |
| **Nemotron-3.5-ASR Streaming 0.6B** | `q4_1` (`q8_0`) on `17.28 s` speech | **`21.6 ms`** (`20.9`) | **`801.8×`** (`827.5×`) RT | `520 MiB` (`772`) |
| **Whisper Large v3 Turbo / v3** | `q4_1` (`q8_0`) on `17.28 s` speech | **`69.5 ms`** (`73.3`) / **`165.4 ms`** (`191.1`) | **`248.6×`** (`236×`) / **`104.5×`** (`90×`) RT | `729 MiB` / `1.52 GiB` |
| **Nemotron-3-Diarization** | `f16` on `17.28 s` speech | **`2.0 ms`** | **`8,482× RT`** | `206 MiB` |
| **Voice ID (`ECAPA-TDNN` CUDA)** | `1.5 / 5 / 15 / 30 s` clips | **`1.3 / 2.2 / 3.7 / 7.0 ms`** | **`1,144× / 2,290× / 4,073× / 4,312× RT`** | `361 MiB` RSS |

---

## Verification

- **Live `sm_120a` GPU test suites on RTX 5070 Ti (`70 SMs`, 16 GB):** `cuda --lib` (`55/55`), `qsc_parity` (`35/35`), `qwen35_nvfp4_and_spec` (`6/6`), `glimmer_cuda_parity` (`31/31`) — **127/127 passed, 0 failures**.
- **Live `sm_120a` GPU test suites on RTX 5070 (`48 SMs`, 12 GB, driver `595.91.07`):** `cuda --lib` (`55/55`), `qsc_parity` (`35/35`), `qwen35_nvfp4_and_spec` (`6/6`), `glimmer_cuda_parity` (`31/31`) — **127/127 passed, 0 failures**.
- **Multi-arch CUDA compile check:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p lunatic-local -p cuda -p serve --tests` passed cleanly.
