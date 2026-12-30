# 2026-12-30 Full-Catalog Optimization & Verification Sweep on 1× and 2× NVIDIA RTX 5060 Ti 16GB (`sm_120a`)

## Hardware & Environment

- **Host:** Vast.ai contract `68854838` (destroyed immediately after log harvest; all 31 pre-existing instances untouched)
- **GPUs:** `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` GDDR7 @ `448 GB/s` each, `sm_120a`, `36 SMs`, `32 MiB L2`, `180 W` TDP / `198 W` max)
- **Interconnect / Host:** Single-socket **AMD Ryzen 5 9600X** (`ASUS ProArt X870E-CREATOR WIFI`, `12` threads, `123.5 GiB` RAM), **PCIe Gen5 x8 `PHB`** (`27.4 GB/s` measured per GPU, zero NVLink, zero NCCL, zero cuBLAS)
- **Software:** Ubuntu 24.04.3 LTS (`glibc 2.39`), driver `590.48.01`, CUDA `13.1` (`nvcc 13.1.115`, `CUDA_ARCHS=sm_120a,sm_86,sm_121a`)

---

## Code Changes & Root-Cause Fixes

### 1. Compact-Blackwell (`sm_120a`, `<= 64` SMs) Kernel Unlock (`runtime.rs`, `qsc_cuda.rs`, `glimmer.rs`, `glimmer_dflash2.rs`, `dory2.rs`)
- Added `Kernels::is_compact_blackwell(&self)` (`sm == Sm::Sm121a || (sm == Sm::Sm120a && sm_count <= 64)`), leaving `170`/`188`-SM RTX 5090 / RTX PRO 6000 completely untouched while unlocking Blackwell low-SM optimizations on `36`-SM RTX 5060 Ti (`sm_120a`):
  - `W4A4` (`OMMA.SF.16864`) prefill tiles (`128x48`, `96x48`, `96x128`, `64x64`, `128x128`), `MXFP8` `m >= 65`, `W4A16`/`W4A4` `M <= 64` (`nvfp4_rep_needs_q8_for`).
  - `GlimmerCuda`: `w4a4_attn_prefill` + `BF16` intra-prefill `d_h` + `QMMA.MXFP8` FA3 extended to `TP=2` (clearing `bf16_in` flags on `post_attn` / `post_ffn` when `has_tp` because `tp_allreduce_sub` outputs `F32` into `d_sub_out`), `fused_gu_swiglu` at `m >= 128`, `use_long_m1_graph`, and `n_prefix_slots = 4` on `16 GB` cards when `slot_snap_bytes <= 24 MiB`.
  - `GlimmerDFlash2Cuda`: slim `Q8_0` conv/selector packing, `W4A4` shortlist head, `W4A4` KV commit and attention (`m >= 128`).
- **Live A/B rejection kept out of `sm_120a`:**
  - `smallm64` (`BN=64`) on 16 GB `Sm120a` ran out of Split-K scratch at `M = 32` (`sk 2 -> 1`), flipping 1 token in `verify_block32` (`31/32`) and slowing `Tree-16` LRU-512 (`220.7` vs `242.1 tok/s`). Keeping `allow_smallm64` and `mode = 3` small-M fused SwiGLU strictly on `Sm::Sm121a` (and `default_tree_temp = 0.50` on `Sm120a`) restored **`16/16`, `32/32`, `64/64` exact `--gpu-parity`** and **`242.1 tok/s`** LRU-512 decode.

### 2. Critical Blackwell `NVFP4` `DFlash-2` Verify Corruption Bug + `Qwen35Cuda` `W4A4`/`MXFP8`/`W4A16` Split-K (`qsc_cuda.rs`, `qwen35.rs`)
- **Bug fixed:** `QscLinear::verify_splitk_kernel` and `launch_verify_splitk` lacked `!self.nvfp4_rep_sm120`. On every Blackwell GPU running `Qwen35Cuda` `NVFP4` with `DFlash-2` (`m = 5..=16`), `launch_linear_trunk` dispatched the canonical non-repacked `qsc_gemm_imma32_nvfp4_m{8,16}` kernel on Blackwell-repacked weights, producing garbage (`1/128`, `22 tok/s`). Guarding both functions fixed `Qwen3.8-27B-NVFP4` `DFlash-2` to **`180.9 / 112.8 / 193.5 tok/s`** (`128/128` exact on math & JSON).
- **Performance unlock:** Sized `Q35Scratch::d_verify_sk` for `MXFP8`/`W4A4` activation quantization and passed it as `splitk_scratch` in `Qwen35Cuda::launch_linear_trunk_ex`:
  - `W4A4` (`OMMA.SF.16864`) on FFN (`w_gu`/`w_down`, `m >= 128`, opt-out `LUNATIC_NO_Q35_W4A4=1`),
  - `MXFP8` (`QMMA.SF.16832`) on attention/GDN (`m >= 65`),
  - `W4A16` Split-K on narrow projections at `m <= 64`.
  - Lifted `Qwen3.5-9B-MTP-NVFP4` `pp4096` **`2,174.6 -> 5,397.6 tok/s` (`2.48×`)** & decode **`+19.5%`**, and `Qwen3.8-27B-NVFP4` `2×` `pp4096` **`1,260.6 -> 2,288.9 tok/s` (`1.82×`)** & decode **`+12.3%`**, both passing **32K NIAH**.
- Enabled `enable_nvfp4_rep_sm120` on `TP=2` `dflash_w_out` and fused `m <= 2` `TP=2` AllReduce+ResAdd+RMSNorm (`launch_allreduce_add_norm`), fixing `Qwen3.6-35B-A3B` `TP=2` MTP to **`64/64 × 3` exact**.

### 3. `Flint v1.1` `TP=2` `DFlash-2` Scale Bug, Fused Verify AR & `W4A4` Prefill (`flint.rs`, `perf_flint.rs`)
- **Bug fixed:** `attach_dflash` and `attach_dflash_tp2_worker` looked up `"{lm_name}.scale"` (`output.weight.scale`) instead of `read_weight_scale_scalar` (`output.scale`), leaving `TP=2` `dflash_w_out` unscaled (`26.9%` acceptance -> **`61.6%`**, `+23.5%` speed); added `enable_nvfp4_rep_sm120` on `dflash_w_out`.
- Extended fused F32 `TP=2` AllReduce+ResAdd+RMSNorm to `m <= 8` (`128/128 × 3` exact greedy parity on both `1× UD-IQ2_XXS` and `2× NVFP4` with `Flint-DFlash2`), enabled `use_w4a4_pf` on `sm_120a`, allowed `--dflash` + auto-discovery at `TP=2` in `perf_flint`, and made `--verify-dflash-parity` drop `eng` before opening `ref_eng` so 16 GB cards don't OOM.

### 4. Build, Discovery & 16 GB Defaults (`perf_glimmer.rs`, `nemotron_h.rs`, `perf_inkling.rs`, `caramel.rs`)
- `perf_glimmer.rs`: gated Vulkan-only `Df2DraftTree`/`DraftPolicy`/`StepCosts` imports behind `#[cfg(all(not(target_os = "macos"), feature = "vulkan", not(feature = "cuda")))]` (fixed CUDA-only build on `main`).
- `nemotron_h.rs`: required matching model stem in `discover_mtp_gguf` so a sibling `mtp-Lightning-30B.gguf` is never attached to `Nano-4B` (`CUDA_ERROR_ILLEGAL_ADDRESS`), with unit test `discover_mtp_gguf_skips_unrelated_model_stem`.
- `perf_inkling.rs`: auto-default `--chunk 512` (`TP=1`) / `1024` (`TP=2`) on `<= 18 GiB` cards so 16 GB runs don't OOM on `chunk=4096`.
- `caramel.rs`: A/B tested `BN=64` + lower Split-K for `<= 64` SMs; regressed `4.87 -> 5.16 ms/frame` (`steps=7`) and `13.16 -> 17.38 ms/frame` (`best_of=4`), so reverted immediately.

---

## Live Benchmark Summary (`1×` & `2×` RTX 5060 Ti 16GB)

### LLMs & Multimodal Vision
| Model | GPUs | Quant / Config | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `2×` | `NVFP4` + `DFlash-2` | **`4,627` `pp512` / `4,674` `pp2048` / `4,708` `pp4096`** | `48.0 t/s` | **`242.1 t/s`** LRU-512 (`39.9 ms` TTFT) | `16/32/64` exact · **32K NIAH PASS** (`4,422 t/s`, `7.09 s`) | `13.6 / 9.4 GiB` |
| **Muse Glimmer 1.5 30B** | `2×` | `INT4-Q4_K` + `DFlash-2` | `1,819` `pp512` | — | `244.4 t/s` LRU-512 (`7.11 tok/rnd`) | — | `11.8 / 7.4 GiB` |
| **Muse Glimmer 1.5 30B** | `1×` | `UD-IQ2_XS` + `DFlash-2` + W8A8 ViT | `954` `pp512` | — | `65.2 t/s` LRU-256 · **`521 ms`** warm `448²` ViT E2E | `"Red"` exact | `14.3` (`+1.92` ViT) |
| **Flint v1.1** (`39.8B`) | `1×` | `UD-IQ2_XXS` + `Flint-DFlash2` | `3,613` `pp512` | `198.5 t/s` | **`256.6`** code / **`325.2`** JSON | **`128/128 × 3` exact** | `12.1 GiB` |
| **Flint v1.1** (`39.8B`) | `2×` | `NVFP4` + `Flint-DFlash2` | **`4,741` `pp512` / `6,170` `pp2048` / `5,985` `pp4096`** | `235.5 t/s` | **`306.6`** `tg128` / **`368.2`** `tg256` JSON | **`128/128 × 3` exact** · **32K NIAH PASS** (`3,838 t/s`) | `11.6` (`12.3` @ 128K) |
| **Qwen3.8-27B** | `2×` | `NVFP4` + `mtp` / `DFlash-2` | **`2,288.9`** `pp4096` (`+81.6%`) | **`38.8 t/s`** | **`64.6`** MTP · **`180.9 / 112.8 / 193.5`** `DFlash-2` (math/code/JSON) | MTP `64/64×3` · `128/128` math/JSON · **32K NIAH PASS** | `10.8` (`13.6` DF) |
| **Qwen3.6-35B-A3B** | `1×` | `UD-IQ2_M` + inline `MTP` | **`3,188.0`** `pp4096` | `152.7–180.8` | **`215.1–228.5`** MTP | MTP `64/64×3` exact | `11.7 GiB` |
| **Qwen3.6-35B-A3B** | `2×` | `UD-IQ4_XS` + `MTP` / `DFlash-2` | **`5,788.9`** `pp4096` | `189.4–197.3` | **`253.8–271.2`** MTP · **`270.2 / 362.9 / 438.2`** `DFlash-2` | MTP `64/64×3` · `128/128` code/JSON · **32K NIAH PASS** | `9.0` (`10.2` DF) |
| **Qwen3.5-9B** | `1×` | `NVFP4` (inline MTP) | **`5,397.6`** `pp4096` (`2.48×`) | **`73.5–90.9`** | **`115.1–122.4`** MTP · **`628.7 t/s` agg** (`--slots 16`) | MTP `64/64×3` · **32K NIAH PASS** | `5.6` (`6.0` @ 36K) |
| **Qwen3.5-4B** | `1×` | `Q8_0` + external `mtp-Q8_0` | **`5,203.9`** `pp4096` | `88.7–110.8` | **`151.0–155.5`** MTP | MTP `64/64×3` exact | `5.8 GiB` |
| **Qwen4-35B-A3B** | `1×` | `UD-IQ2_M` · `UD-IQ4_XS` (`--moe-stream`) | **`3,390.3`** `pp2048` (`IQ2_M`) | **`101.9` E2E** (`IQ4_XS` stream, `81 ms` TTFT) | — | `11.74 GiB` pool (`7,395` slots) | `14.7` / `12.2 GiB` |
| **Qwen4-35B-A3B** | `2×` | `UD-IQ4_XS` + `DFlash-2` | **`5,111.3`** `pp2048` | — | **`434.2`** Python / **`449.6`** JSON (`6.74 tok/rnd`) | `24/24` llama.cpp · `128/128` Python/JSON | `10.8 GiB` |
| **Inkling-2-Mini** | `1×` / `2×` | `UD-IQ3_XXS` (`1×`) · `HF` / `UD-IQ4_XS` (`2×`) | `2,211` (`1×`) · **`4,502 / 4,473`** (`2×` `pp2048`) | — | **`128.9`** (`1×`) · **`317.4`** (`2×` HF) · **`306.1`** (`2×` IQ4_XS) | `chunk=512/1024` auto | `12.6` / `9.9` / `9.1 GiB` |
| **Nemotron-3/3.5** | `1×` / `2×` | `Nano-4B` · `Decision-8B` · `Lightning-30B-A3B` (`2×`) | `5,312` (`4B`) · **`6,212`** (`30B` `pp2048`) | `126.8` / `203` | **`220–249` / `291.7`** (`30B`) · **`218 ms`** 3-Q `/v1/systemone` | **`128/128 × 3` exact** | `3.5 / 5.0 / 9.7 GiB` |
| **Dory 2.0 4B** | `1×` | HF `NVFP4` (`W4A4`) · GGUF `BF16` (`K=1..4`) | **`9,706 / 6,505 / 4,856 / 3,879`** (`NVFP4` `4K`) | **`156.2 / 106.5 / 80.5 / 64.8`** (`68.9..31.3` BF16) | — | **19.4K NIAH PASS** (`5,678 t/s`, `K=2`) | `6.64 GiB` (`32K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | `218–241` / `302–336` (`1K`) | `82.1` / `94.5` | **`99.0–122.3`** (`1×`) · **`108.0–126.0`** (`2×`) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`12,105` / `14,742`** `pp512` | **`281.7` / `214.4`** (`91%` BW) | — | `cos=0.99976`, exact argmax | `2.40 / 3.00 GiB` |

### Speech, TTS, Diarisation & Voice ID (`1×` RTX 5060 Ti 16GB)
| Model | Quant / Mode | Latency / TTFA | Throughput | VRAM / RSS |
|---|---|---|---|---|
| **Caramel-2 1.1B (48 kHz TTS)** | `steps=7, b=1` / `16, 1` / `16, 4` | `1.95 / 3.90 / 6.53 s` (`16–19.8 s` audio) | **`8.22× / 4.27× / 3.04× RT`** | `2.28 GiB` |
| **Qwen3-TTS-12Hz `0.6B` / `1.7B`** | `q8_0` (`f16`) `--chunk-frames 4` | **`40.4 ms`** (`50.6`) / **`68.9 ms`** (`83.1`) TTFA | **`10.57×`** (`7.19×`) / **`7.60×`** (`4.92×`) RT | `4.2 / 6.1 GiB` RSS |
| **Cohere Transcribe 2.0 Nano / Full** | `q4_1` (`q8_0`) on `16.64 s` speech | **`30.4 ms`** (`36.3`) / **`80.6 ms`** (`94.3`) | **`547.9×`** (`458.8×`) / **`206.4×`** (`176.5×`) RT | `446 MiB` / `1.45 GiB` |
| **Nemotron-3.5-ASR Streaming 0.6B** | `q4_1` (`q8_0`) on `16.64 s` speech | **`32.6 ms`** (`33.2`) | **`510.3×`** (`501.9×`) RT | `520 MiB` (`772`) |
| **Whisper Large v3 Turbo / v3** | `q4_1` (`q8_0`) on `16.64 s` speech | **`105.9 ms`** (`116.2`) / **`242.5 ms`** (`271.5`) | **`157.1×`** (`143.1×`) / **`68.6×`** (`61.3×`) RT | `729 MiB` / `1.52 GiB` |
| **Nemotron-3-Diarization** | `f16` on `16.64 s` speech (`180 W`) | **`2.6 ms`** | **`6,299× RT`** | `206 MiB` |
| **Voice ID (`ECAPA-TDNN` CUDA)** | `1.5 / 5 / 15 / 30 s` clips | **`1.5 / 2.8 / 6.1 / 11.4 ms`** | **`1,005× / 1,770× / 2,457× / 2,641× RT`** | `361 MiB` RSS |

---

## Verification

- **Live `sm_120a` GPU test suites on RTX 5060 Ti:** `cuda --lib` (`55/55`), `qsc_parity` (`35/35`), `qwen35_nvfp4_and_spec` (`6/6`), `glimmer_cuda_parity` (`29/29`), `model` `discover_mtp_gguf_skips_unrelated_model_stem` (`1/1`) — **126/126 passed, 0 failures**.
- **Multi-arch CUDA compile check:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p lunatic-local -p cuda -p serve --tests` passed cleanly.
