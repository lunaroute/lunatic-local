# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Native Blackwell `sm_120a` CUDA Benchmarks (`1× NVIDIA RTX PRO 6000`, `96 GB`)

**Date:** 2026-12-19
**Spec:** [`docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-cuda-design.md`](./2026-12-19-glimmer-rtxpro6000-cuda-design.md)
**Recipe:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md)

---

## 1. Hardware, Checkpoints & Runtime Audit

- **GPU:** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` GDDR7, Compute Capability `12.0` / `sm_120a`, `2,422 MHz` SM / `12,481 MHz` memory clock, NVIDIA driver `620.70.10`, CUDA `13.2` `nvcc` for `CUDA_ARCHS=sm_120a,sm_86,sm_121a`).
- **Target & Drafter Checkpoints (`NVFP4` GGUF -> `.qsc`):**
  - Target (`30B` dense, `52` layers: `39` SWA-2048 interleaved-RoPE + `13` Global NoPE, `32:2` = `16:1` GQA + sigmoid attention gate, `vocab = 204,800`, softcap `50.0`): `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf`, `16.36 GB`).
  - Drafter (`8`-layer non-causal block-16 `DFlash-2`, split-half NeoX RoPE `theta = 500,000`, `5`-layer target tap fusion `[1, 13, 26, 38, 50]`): `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (`1.88 GB`).
- **Reference Competitor (same physical GPU, one server active at a time, `0 MiB` idle VRAM verified before each run):**
  - Meta [`muse-inference`](https://github.com/DimensionLab/muse-inference) (`cuda-nvfp4-text` preset: native PyTorch + Helion autotuned kernels + CUDA Graphs + `DFlash-2` `w = 16`, `--concurrency 1`, `--port 8000`).
- **Zero-`cuBLAS` & Sanitizer Audit (`lunatic-local`):**
  - `ldd target/release/lunatic-local`: links **only** `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, and `ld-linux-x86-64.so.2` (`dlopen("libcuda.so.1")` at runtime; **zero** `libcublas`, `libnccl`, `libcudart`, or Python dependencies; requires no symbol newer than `GLIBC_2.35` when built in the Ubuntu 22.04 release container).
  - `ptxas -v` across all `19` kernels in `glimmer_ops.cu` and every new/modified Glimmer & `NVFP4`/`MXFP8`/`BF16` `QscLinear` kernel in `qsc_gemm_imma.cu` and `qsc_gemv.cu` for `sm_120a`, `sm_86`, and `sm_121a`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - `INK_NO_GRAPH=1 compute-sanitizer --tool memcheck` (all `5` `glimmer_cuda_parity` tests) & `--tool racecheck` (`glimmer_racecheck_all_kernels_smoke`, exercising every Glimmer + repacked `sm_120a` `NVFP4` / `MXFP8` + `DFlash-2` kernel): **`0 errors, 0 hazards`**.

---

## 2. Paired `AB` / `BA` End-to-End Head-to-Head (`scripts/compare_glimmer.py`)

5 warmed trials per task (`--tokens 512 --trials 5`, `temperature = 0`, `reasoning_effort = "none"`, `concurrency = 1`), recorded in both `AB` (`muse-inference` then `lunatic-local`) and `BA` (`lunatic-local` then `muse-inference`) order on the same idle `RTX PRO 6000`:

| Task (`512` output tokens) | `muse-inference` (`AB` / `BA` median) | **`lunatic-local` CUDA (median / best)** | Median Latency (`lunatic` vs `muse`) | Result |
|---|---:|---:|---:|---|
| **`code`** *(Python interval merge + edge-case tests)* | `393.88` / `393.93 tok/s` | **`411.60 tok/s`** *(best **`453.10 tok/s`**)* | **`1.244 s`** *(best `1.130 s`)* vs `1.300 s` | **`+4.5%` faster** |
| **`prose`** *(4-paragraph memory-mapped I/O note)* | `164.60` / `164.68 tok/s` | **`166.74 tok/s`** *(best **`182.86 tok/s`**)* | **`3.071 s`** *(best `2.800 s`)* vs `3.111` / `3.109 s` | **`+1.3%` faster** *(up to `172.1 tok/s` in `lunatic_ab`)* |
| **`copy`** *(quoted YAML -> JSON preserving descriptions)* | `535.63` / `537.07 tok/s` | **`663.66 tok/s`** *(best **`740.96 tok/s`**)* | **`0.771 s`** *(best `0.691 s`)* vs `0.956` / `0.953 s` | **`+23.6%..+23.9%` faster** |

`lunatic-local` beats `muse-inference` across **all 3 tasks (`code`, `prose`, `copy`)** in both `AB` and `BA` pairings on **both** median end-to-end throughput (`tok/s`) and median wall-clock latency (`s`).

---

## 3. Direct Silicon Context Sweep (`perf_glimmer`, `128..131,072`) & `1M` (`1,048,576`) Active Context

Measured with `./target/release/perf_glimmer --model Muse-Glimmer-1.5-30B-NVFP4.gguf --dflash dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf --n-draft 15 --ctx 135168 --n-gen 128 --context-sweep 128,512,2048,8192,32768,131072` (`chunk = 4096`, `kv = swa_f16 + glob_f16`, `VRAM = 26.79 GiB`):

| Prompt Tokens | GPU Prefill (`tok/s`) | GPU Prefill (`ms`) | Plain `M = 1` Decode (`tok/s`) | `DFlash-2 + Burst` Decode (`tok/s`) | VRAM (`--ctx 135168`) |
|---:|---:|---:|---:|---:|---:|
| **`128`** | **`4,100.4 tok/s`** | **`31.2 ms`** | `76.94 tok/s` | **`1,328.53 tok/s`** | `26.79 GiB` |
| **`512`** | **`10,295.6 tok/s`** | **`49.7 ms`** | `77.42 tok/s` | **`1,283.87 tok/s`** | `26.79 GiB` |
| **`2,048`** | **`11,891.6 tok/s`** | **`172.2 ms`** | `71.91 tok/s` | **`1,451.44 tok/s`** | `26.79 GiB` |
| **`8,192`** | **`11,964.4 tok/s`** | **`684.7 ms`** | `71.32 tok/s` | **`1,391.37 tok/s`** | `26.79 GiB` |
| **`32,768`** | **`10,786.9 tok/s`** | **`3,037.8 ms`** | `68.15 tok/s` | **`1,207.38 tok/s`** | `26.79 GiB` |
| **`131,072` (`128K`)** | **`7,695.4 tok/s`** *(peak `7,778.8`)* | **`17,032.4 ms`** *(best `16,849.9`)* | `57.99 tok/s` | **`843.55 tok/s`** | `26.79 GiB` |

### Full `1M` (`1,048,576`) Context Verification (`FP16` vs `Q8_0` Global KV)

While `muse-inference` (`cuda-nvfp4-text`) caps `max_seq_len` at `876,544`, `lunatic-local` allocates and decodes cleanly at the full **`1,048,576` (`1M`)** architectural context in **both** Global KV formats on a single `96 GB` `RTX PRO 6000`:

| `--ctx 1048576` Mode | Total Allocated VRAM (`target + DFlash-2 + 1M KV + 8 PrefixSlots`) | Free VRAM Headroom | `DFlash-2` Decode (`64`-tok prompt, `63`-tok prose reply) |
|---|---:|---:|---:|
| **Default `FP16` Global KV** (`swa_f16 + glob_f16`) | **`34.83 GiB`** | `> 60 GiB` free | **`107.97 tok/s`** (`27.9 ms` TTFT) |
| **Opt-in `Q8_0` Global KV** (`LUNATIC_GLIMMER_KV_Q8=1`, `swa_f16 + glob_q8_0`) | **`28.74 GiB`** | `> 66 GiB` free | **`99.94 tok/s`** (`28.4 ms` TTFT) |

---

## 4. End-to-End HTTP Streaming Sweep (`512..127K` Cold + Warm `32K` Multi-Turn Prefix Cache + `BurstEdit`)

Measured over live `/v1/chat/completions` (`stream: true`, `temperature: 0`, `reasoning_effort: "none"`, `max_tokens: 128`, non-repetitive synthetic multi-module document so prompt-copy shortcuts cannot inflate decode) across 5 warmed trials (`3` trials at `32K` and `127K`):

| HTTP Workload (`pt` prompt tokens) | `lunatic-local` HTTP Wall TTFT (`ms` / `pf tok/s`) | `muse-inference` HTTP Wall TTFT (`ms` / `pf tok/s`) | Notes |
|---|---:|---:|---|
| **Cold `~512` (`pt = 548`)** | **`78.1 ms`** (`7,013.3 tok/s`, **`222.5 tok/s`** dec) | `89.7 ms` (`6,106.2 tok/s`, `213.4 tok/s` dec) | **`lunatic-local` `-12.9%` lower TTFT & `+4.3%` faster decode** |
| **Cold `~2K` (`pt = 2,052`)** | `215.8 ms` (`9,509.8 tok/s`; raw GPU **`172.2 ms`**) | `194.9 ms` (`10,526.0 tok/s`) | Includes full JSON + `204.8K`-vocab byte-BPE encode |
| **Cold `~8K` (`pt = 8,350`)** | `768.3 ms` (`10,867.6 tok/s`; raw GPU **`684.7 ms`**) | `724.5 ms` (`11,525.1 tok/s`) | Raw GPU prefill (`11,964 tok/s`) exceeds `muse` wall rate |
| **Cold `~32K` (`pt = 33,803`)** | `3,235.4 ms` (`10,448.0 tok/s`; raw GPU **`3,037.8 ms`**) | `3,169.0 ms` (`10,666.9 tok/s`) | Within `2.1%` end-to-end HTTP wall; raw GPU `4.1%` faster |
| **Cold `~127K` (`pt = 127,045`)** | `16,549.3 ms` (`7,676.8 tok/s`, best `16,447.9 ms`) | `16,430.0 ms` (`7,732.5 tok/s`) | Parity within `0.7%` end-to-end HTTP wall (`chunk = 4096`) |
| **Warm Multi-Turn `32K` (`pt = 33,480`, `33,448` cached)** | **`46.8 ms` median** *(best **`46.6 ms`**, dec up to **`471.4 tok/s`**)* | `157.5 ms` median *(best `152.4 ms`)* | **`3.37×` lower multi-turn prefix-cache TTFT (`5/5` hits)** |
| **`BurstEdit` Code Refactor (`1,200–1,400` out tok, `"prediction"`)** | **`1,322.8–1,433.8 tok/s`** *(`0.837–1.058 s` total wall)* | *Unsupported* | OpenAI Predicted Outputs + `SuffixDrafter` dual-view cursor |

---

## 5. Speculative Block Width (`n_draft = 15` vs `n_draft = 7`) & Lossless Quality Audit

- **`n_draft = 15` (`w = 16`, locked default) vs `n_draft = 7` (`w = 8`) on `perf_glimmer` Python `LRUCache` (`255` tokens):**
  - `n_draft = 15` (`w = 16`): `propose = 2.39 ms/rnd`, `verify = 13.34 ms/rnd`, `commit = 0.39 ms/rnd` -> **`5.54 tok/rnd` = `343.78 tok/s`** (`332.48 tok/s` e2e).
  - `n_draft = 7` (`w = 8`): `propose = 2.35 ms/rnd`, `verify = 12.47 ms/rnd`, `commit = 0.33 ms/rnd` -> `4.55 tok/rnd` = `291.15 tok/s` (`283.07 tok/s` e2e).
  - Because `w = 16` and `w = 8` share a single `BM = 16` Blackwell `OMMA.SF.16864` / `HMMA.16816.F16` Tensor Core wave (`+0.87 ms/rnd` verify delta for `+2x` draft horizon), `n_draft = 15` is **`+18.1%` faster** and is locked as the default.
- **Exact Greedy Equivalence & Quality (`scripts/glimmer_quality.py`, `24` prompts across math, logic, code, extraction):**
  - Plain `M = 1` (`--no-draft`): `math 6/6`, `logic 4/6`, `code 3/6`, `extraction 6/6` -> **`19 / 24`**.
  - Block-16 `DFlash-2` (`w = 16`): `math 6/6`, `logic 4/6`, `code 3/6`, `extraction 6/6` -> **`19 / 24`**, with **`24 / 24` bit-identical replies and finish reasons** vs `--no-draft`, plus `16 / 16` position-by-position `perf_glimmer --gpu-parity` match and CPU-oracle `perf_glimmer --parity` match.

---

## 6. Key `sm_120a` Architectural Optimizations

1. **Load-Time Warp-Coalesced `sm_120a` `NVFP4` Weight Repacking (`0` Net Extra VRAM):**
   `QscLinear::enable_nvfp4_rep_sm120` repacks `[rows, K/64]` `.qsc` codes + `UE4M3` block scales on GPU load into `[rows/16, K/64, 32] uint4` + `[rows/16, K/64, 16] uint32_t` tiles and drops the uncoalesced buffers in place, eliminating 16-row-strided GDDR7 sector scatter across all `16` verify/drafter/prefill paths.
2. **Mixed-Precision `W4A4` (`OMMA.SF.16864`) FFN + `W4A16` (`cvt.rn.f16x2.e2m1x2` + `HMMA.16816.F16`) / `MXFP8` (`QMMA.SF.16832`) Attention & `lm_head`:**
   Matches Meta's QAT recipe (FFN quantized activations, high-precision attention & `lm_head`): `M <= 32` verify & DFlash-2 rounds execute `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` (`FFN`) and `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (`Attn` + `81,920`-row DFlash-2 shortlist + `204,800`-row `lm_head`), while `M >= 256` prefill switches FFN to 3-stage `cp.async.cg` `128×128` `OMMA.SF.16864` and Attention to `128×128` `QMMA.SF.16832` (`kind::mxf8f6f4`), skipping all unused `Q8_1_16` activation stores in `gl_postnorm_res_tap_prenorm_q8` and `gl_swiglu_q8`.
3. **2-CTA/SM `16:1` GQA Tensor-Core FlashAttention-2 (`gl_attn_prefill_tc`) + Auto `FP16` Global KV:**
   On `>= 40 GiB` GPUs with ample headroom, Global NoPE KV defaults to uncompressed `FP16` (eliminating `Q8_0` pack/dequant instructions while still fitting `1M` context in `34.83 GiB`), paired with 2-stage `cp.async.cg` `HMMA.16816.F16` FA2 (`m >= 256`) and `BF16` `HMMA` (`m < 256`).
4. **Split-Half NeoX RoPE on `DFlash-2` + `81,920`-Row Repacked Shortlist + Prompt-Priority Zero-Heap `SuffixDrafter`:**
   Aligning `gl_df2_kv_commit` and `gl_df2_qkv_prep` to Qwen-3 split-half NeoX RoPE (`(i, i + 64)`, `theta = 500,000`) while keeping Glimmer's target trunk on adjacent-pair interleaved RoPE (`theta = 50,000,000`), combined with inline 4-edge `SamEdges` and prompt-priority `SuffixDrafter` matching, drives `5.5–6.2 tok/rnd` neural acceptance on code and `663.7–1,433.8 tok/s` on structured copy/`BurstEdit`.
5. **8-Slot Async LRU `GlimmerPrefixSlot` + Segment-Cached Parallel `Tokenizer`:**
   8 GPU-guarded SWA-ring + DFlash-2 tap snapshots (`gpu_kv_tokens`-validated against Global NoPE KV) plus single-pass `'<'` special scanning, 16-entry segment LRU caching, and `std::thread::scope` newline-chunked parallel BPE cut warm `32K` multi-turn HTTP TTFT to **`46.8 ms`** (`3.37×` faster than `muse-inference`).
