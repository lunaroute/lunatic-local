# 2026-12-30 Full-Catalog Optimization & Verification Sweep on 1× & 2× NVIDIA RTX 4090 (24GB, `sm_89` Ada)

## Hardware & Environment

- **Machine:** Vast.ai contract `68890463` (destroyed after log harvest; all 31 pre-existing instances untouched):
  - **`2× NVIDIA GeForce RTX 4090`** (`24,564 MiB` / `23.6 GiB` GDDR6X @ **`1,008 GB/s`** each = `2,016 GB/s` aggregate, `sm_89` Ada Lovelace running the `sm_86` cubin, **`128 SMs`**, **`72 MiB` L2 cache**, `430 W` power limit)
  - **PCIe Gen4 x16 (`23.7 GB/s`)**, single-socket **AMD EPYC 7532** (`Supermicro H12SSL-I`, `NODE`, 64 threads), `251 GiB` RAM (`170.7 GiB` cgroup v2), driver `615.71.09`, CUDA `13.1`.

---

## Root-Cause Bugs Fixed & Ada (`sm_89`) Optimizations (Before vs. After)

1. **Fix `has_fp8_hw()` vs `has_nvfp4_hw()` Blackwell `QMMA.SF.16832` dispatch bug on `sm_89` (`crates/cuda/src/weights.rs:556`, `runner.rs:6290`, `nemochonk_runner.rs:1648`):**
   - `Sm::has_fp8_hw()` returns `true` for `cc_num() >= 89` (Ada `sm_89`), even though `ink2_mma_mxfp8_m16n8k32` (`QMMA.SF.16832` block-scaled FP8) is hardware **only at `#if LF_ARCH >= 1200`** (Blackwell) and falls back to software-emulated `2× HMMA + 6× E4M3 dequant + 10× __shfl_sync` on `sm_86`/`sm_89`.
   - Switching all 3 gates to `has_nvfp4_hw()` (`cc_num() >= 100`) restores native Ampere/Ada `ink2_w8a16_hmma_bf16_128x128` (+ Split-K), native HMMA `ink2_gqa_prefill_tc`, and `nc_dsa_indexer_scores_u16_h4` + `DSA_SHARD` multi-GPU sequence sharding on RTX 4090:
     - **`1× RTX 4090` Inkling-2-Mini HF:** `pp512` `1,890.0 -> 2,222.4 t/s` (`+17.6%`), `pp2048` `3,923.8 -> 4,893.4 t/s` (**`+24.7%`**), 39-tok TTFT `61.2 -> 28.8 ms` (**`-52.9%` / `2.13×`**), `tg128` `359.6 -> 374.6 t/s` (`379.9 t/s` with `INK_L2_PREFETCH=1` on 72 MiB L2).
     - **`2× RTX 4090` Inkling-2-Mini HF:** `pp2048` `5,536.8 -> 6,432.7 t/s` (**`+16.2%`**), `pp4096` `5,791.1 -> 6,967.1 t/s` (**`+20.3%`**), 39-tok TTFT `49.3 -> 23.0 ms` (**`-53.3%` / `2.14×`**).
     - **`2× RTX 4090` NemoChonk-Nano-95B-A7B `DMix-IQ2_XXS`:** `3,273.3 t/s` `pp2048`, `179.8 t/s` `tg128`, **`32K` NIAH PASS** (`3,327.1 t/s`).
2. **Unlock `GlimmerQ4k` tiled Q4_K engine on `1× RTX 4090` (`crates/cuda/src/glimmer_q4k.rs:50`):**
   - `prefer_q4k` checked `cc_num() == 86`, causing `1× RTX 4090` (`cc_num() == 89`) to fall back to `GlimmerCuda`. Changing to `matches!(cc, 86 | 89)` unlocked compact 4-byte headers, `64×128` prefill, and `102,400`-row tree verification:
     - **`1× RTX 4090` Muse Glimmer 1.5 30B `INT4-Q4_K` + `DFlash-2`:** `PP512` `3,405.2 -> 3,684.0 t/s` (`+8.2%`), decode **`148.9 -> 303.0 tok/s`** (**`+103.6%` / `2.03×`**, verify round `47.0 -> 17.9 ms` = `2.63×`!), VRAM `18.01 -> 17.89 GiB`.
     - **Ada recommendation:** On RTX 4090 (`sm_89`), official `INT4-Q4_K` (`303.0` on `1×`, `346.5 t/s` on `2×`) beats `NVFP4` (`128.8` on `1×`, `169.7 t/s` on `2×`) by **`2.0×–2.35×`**.
3. **Fix `Qwen35Cuda::generate_stream_mtp` silently running 1-token MTP instead of attached `DFlash` on `TP=1` greedy (`crates/cuda/src/qwen35.rs:6030`):**
   - `generate_stream_mtp` was missing `|| self.dflash.is_some()` (present in `generate_stream_mtp_sampled` at line 6140), causing any `Qwen3.5/3.6/3.8` checkpoint with both inline/external MTP and an attached `--dflash` drafter to run 1-token MTP (`1.95 tok/rnd`) instead of `B = 8/16` DFlash on `TP=1` at `T = 0`.
   - Verified on `1× RTX 4090` `Qwen3.8-27B NVFP4` (with both sibling `mtp-Q8_0` and `--dflash`): jumped from MTP `83.6 t/s` to true `B=8` `DFlash-2` **`173.1` math / `134.5` code / `194.6 tok/s` JSON (`128/128`, `7.22 tok/rnd`, `2.31×` over MTP, `4.1×` over plain)**!
4. **Unlock deterministic Split-K on 128-SM `sm_89` in `VisionEncoderCuda` (`crates/cuda/src/vision.rs:1776, 1896`):**
   - Extended `cc_num() == 86` -> `matches!(cc, 86 | 89)` across both F16 and W8A8 int8 ViT paths:
     - **`1× RTX 4090` Glimmer 50L W8A8 ViT E2E:** warm `448×448` `193.6 -> 160.6 ms` (`-17.0%`) / `160.4 -> 153.1 ms` (`-4.6%`), `784×560` `305.3 -> 297.4 ms` (`-2.6%`), `1,965.9 MiB`, 5/5 colors exact.
5. **Allow `INK_L2_PREFETCH=1` on `sm_89` (`crates/cuda/src/runner.rs:161`):**
   - Changed guard from `!sm.has_clusters()` to `!sm.has_cp_async()` (keeping default-on restricted to `sm.has_clusters() && l2_bytes >= 32 MiB`), enabling opt-in 72 MiB L2 prefetch on `1× RTX 4090` (`+1.4%` verify speedup on Inkling HF `TP=1`).
6. **Non-Blackwell near-tie tolerance in `qwen35_nvfp4_and_spec` (`crates/cuda/tests/qwen35_nvfp4_and_spec.rs:1994`):**
   - Mirrors `glimmer_cuda_parity`: allows an off-Blackwell (`!has_nvfp4_hw()`) argmax flip on synthetic toy `NVFP4` weights only when `cos >= min_cos` and the reference top-two gap `< 1e-2`.

---

## Measured Benchmarks — `1×` & `2× NVIDIA RTX 4090 24GB` (`128 SMs`, `1,008 GB/s`, Gen4 x16)

### LLMs & Multimodal Vision
| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | **`INT4-Q4_K` + `DFlash-2`** (`GlimmerQ4k`) | **`3,684`** (`1×`) · **`4,759`** (`2×`) `pp512` | — | **`303.0 t/s`** (`1×`, `6.21 tok/step`) · **`346.5 t/s`** (`2×`, `5.86 tok/step`) | `1×` unlocked `+103.6%` | `17.89` / `11.76 & 7.38 GiB` |
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | `NVFP4` + `DFlash-2` · `1×` W8A8 Vision | `2,856` (`1×` `pp512`) · **`4,108`** (`2×` `pp4096`) | — | `128.8` (`1×`) · `169.7` (`2×` LRU-512) · **`153.1 ms`** warm `448²` ViT (`1×`) | **32K NIAH PASS** (`3,975 t/s`, `2×`) · 5/5 Vision exact | `18.01` (`+1.92` ViT) / `13.43 & 9.29 GiB` |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | **`NVFP4` + `Flint-DFlash2`** (`kv=q8_0`) | **`12,059`** (`2×` `4K` NIAH) | `293–378` (`1×`) · `300–313` (`2×`) | **`389.9 / 510.9 / 335.2`** (`1×` code/JSON/prose) · **`307.7 / 478.5`** (`2×` code/JSON) | **`128/128 × 3` exact** (`1×` & `2×`) | `21.84` (`1×`) / `11.43 GiB` (`2×`) |
| **Qwen4-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `DFlash-2`** (`1×` `HostPread`, `2×` `VramSharded` PLE) | **`12,592`** (`1×`) · **`14,622`** (`2×`) `pp2048` | `220–229` (`1×`) · **`288.5–289.3`** (`2×`) | **`516.3 / 532.8 / 734.8`** (`1×` math/Py/JSON) · **`634.9 / 714.0 / 786.1`** (`2×`) | `24/24` llama.cpp · `128/128` JSON (`1×` & `2×`) | `19.89` (`1×`) / `16.58 GiB` (`2×`) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | **`14,830`** (`1×`) · **`13,783`** (`2×`) `pp4096` | `244–279` (`1×`) · `285–304` (`2×`) | **`331–355`** (`1×` MTP) · **`376–427`** (`2×` MTP) · **`356 / 540 / 642.7`** (`2×` DF) | MTP `64/64×3` (`1×` & `2×`) · `128/128` code & JSON | `17.88` (`1×`) / `9.96 GiB` (`2×`) |
| **Qwen3.8-27B** | `1×` / `2×` | **`NVFP4` + `MTP` / `DFlash-2`** (`kv=f16`) | `2,779` (`1×`) · **`3,893`** (`2×`) `pp4096` | `45.9–55.1` (`1×`) · `77.0–77.7` (`2×`) | **`83.6`** (`1×` MTP) · **`173.1 / 134.5 / 194.6`** (`1×` DF!) · **`125.5`** (`2×` MTP) · **`199.5 / 149.7 / 216.6`** (`2×` DF) | MTP `64/64×3` · `128/128` math & JSON (`1×` & `2×`) · NIAH PASS | `22.27` (`1×` DF) / `13.32 GiB` (`2×` DF) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) + `--slots 32` | **`10,017`** `pp4096` | `163–194` | **`249.3–279.1`** MTP · **`558.8 / 770.7 / 824.7 t/s` agg** (`C=4 / 16 / 32`) | MTP `64/64×3` exact | `6.34 GiB` |
| **Qwen3.5-4B** | `1×` | `Q8_0` + external `mtp-Q8_0` | — | `192–230` | **`305.0–314.9`** MTP (`1.59×`) | MTP `64/64×3` exact | `6.33 GiB` |
| **Inkling-2-Mini** | `1×` / `2×` | **`HF + mtp`** · `UD-IQ4_XS + dspark` | **`4,893`** (`1×` `2K`) · **`6,433 / 6,967`** (`2×` `2K/4K`) | — | **`374.6`** (`379.9` L2PF) `1×` HF · **`375.6`** `1×` IQ4 · **`495.1`** `2×` HF · **`485.0`** `2×` IQ4 | `2.1×` faster TTFT (`28.8 / 23.0 ms`) | `18.08 / 16.56` (`1×`) · `10.43 / 9.69 GiB` (`2×`) |
| **Nemotron-3.5-Lightning-30B-A3B** | `1×` / `2×` | **`Q4_0` + external `mtp-Q4_0`** | **`12,859`** (`1×`) · **`16,129`** (`2×`) `pp2048` | `243–245` (`1×`) · `332–343` (`2×`) | **`341–420`** (`586.6` burst) `1×` · **`469–565`** (`762.9` burst) `2×` | **`128/128 × 3` exact** (`1×` & `2×`) | `18.87` (`1×`) / `9.63 GiB` (`2×`) |
| **Nemotron-3-Nano-4B / Decision-8B** | `1×` | `Nano-4B Q8_0` · `Decision-8B Q4_K_M` | **`16,065`** (`4B` `pp2048`) | — | **`726.7 t/s`** (`4B` burst) · **`69.1 ms`** 3-Q `/v1/systemone` (`8B`) | Exact calibrated scores | `4.72 / 5.0 GiB` |
| **NemoChonk-Nano-95B-A7B** | `2×` | **`DMix-IQ2_XXS`** (`kv=fp8_ds_mla`, `TP=2`) | **`3,273.3`** `pp2048` (`3,327` `32K`) | **`179.8 t/s`** | — | Deterministic 3/3 SHA-256 · **32K NIAH PASS** (`9.85 s`) | `15.95 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** · GGUF `BF16` (`K=1..4`) | **`12,772 / 9,003 / 6,943 / 5,645`** (`NVFP4` `4K`) · `11,028..4,844` (`BF16`) | **`278.4 / 190.1 / 145.0 / 117.2`** (`NVFP4`) · `145.3..64.6` (`BF16`) | — | `11.0–23.7 ms` TTFT (`NVFP4`) | `6.64 / 11.33 GiB` (`32K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | — | `134–156` (`1×`) · `143–161` (`2×`) | **`160.0–167.6`** (`1×`) · **`148.5–181.0`** (`2×`) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |

*Previously verified on `1× RTX 4090` (see `docs/BENCHMARKS.md` §7b, Voice ID, and `recipes/caramel-2/caramel-2-cuda.md`):* **Hy-MT3-1.8B** (`Q4_K_M` `529.0` plain / `1,483.6` BurstEdit / `35.2K` `pp512`), **Nemotron 3.5 Transcribe 30B-A4B** (`102.6 ms` / `97.7×` DFlash-2, `85.4×` pooled 28 FLEURS), **Cohere Transcribe 2.0** (`Nano` `13.3 ms` `752×`, `Full` `30.0 ms` `334×`), **Whisper Large v3 Turbo** (`30.5 ms` `329×`), **Nemotron-3.5-ASR** (`10.6 ms` `949×`), **Nemotron-3-Diarization** (`10.3 ms` `9,513×`), **Caramel-2 TTS** (`14.43×` `s7/b1`, `27.4 ms` TTFA), **Qwen3-TTS** (`19.9×` `0.6B`, `14.8×` `1.7B`), and **Voice ID ECAPA-TDNN** (`TF32 + Graph`, `301.2 req/s` concurrent HTTP).

---

## Verification

- **Live `sm_89` RTX 4090 GPU test suites (`148/148` passed, `0` failures):**
  - `cuda --lib` (`56/56`), `qsc_parity` (`35/35`), `qwen35_nvfp4_and_spec` (`6/6`), `glimmer_cuda_parity` (`31/31`), `vit_cuda_parity` (`9/9`), `dory2_cuda` (`11/11`).
- **Multi-arch CUDA check:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p lunatic-local -p cuda -p serve --tests`.
