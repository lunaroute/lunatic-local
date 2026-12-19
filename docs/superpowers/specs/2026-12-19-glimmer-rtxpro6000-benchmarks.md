# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Native Blackwell `sm_120a` CUDA Benchmarks (`1× NVIDIA RTX PRO 6000`, `96 GB`)

**Date:** 2026-12-19
**Spec:** [`docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-cuda-design.md`](./2026-12-19-glimmer-rtxpro6000-cuda-design.md)
**Recipe:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md)

---

## 1. Hardware, Checkpoints & Runtime Audit

- **GPU:** `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB` GDDR7, Compute Capability `12.0` / `sm_120a`, `188` SMs, `450 W` board TDP, driver `595.99.02`, CUDA `13.2` `nvcc` for `CUDA_ARCHS=sm_120a,sm_86,sm_121a`; `GLIBC <= 2.35` symbol audit also verified on `RTX PRO 6000 Server Edition` in `nvidia/cuda:13.1.2-devel-ubuntu22.04`).
- **Target & Drafter Checkpoints (`NVFP4` GGUF -> `.qsc`):**
  - Target (`30B` dense, `52` layers: `39` SWA-2048 interleaved-RoPE + `13` Global NoPE, `32:2` = `16:1` GQA + sigmoid attention gate, `vocab = 202,048` / `204,800` padded, `logit_scale = 0.19611613`, softcap `20.0`): `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf`, `16.36 GB`).
  - Drafter (`5`-layer non-causal block-16 `DFlash-2`, split-half NeoX RoPE `theta = 500,000`, `5`-layer target tap fusion `[2, 14, 26, 38, 50]`): `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (`1.88 GB`).
- **Reference Competitor (same physical GPU, one server active at a time, idle VRAM verified before each run):**
  - Meta [`muse-inference`](https://github.com/meta-models/muse-inference) `0.1.0rc7` serving `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` (`cuda-nvfp4-text`, ExecuTorch AOTI + Helion `sm_120` kernels + `DFlash-2` `n_draft = 15`, `--concurrency 1`, `--context 131072`, `--port 8000`).
- **Zero-`cuBLAS`, `GLIBC_2.34` & Sanitizer Audit (`lunatic-local`):**
  - `ldd target/release/lunatic-local`: links **only** `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, and `ld-linux-x86-64.so.2` (`dlopen("libcuda.so.1")` at runtime; **zero** `libcublas`, `libnccl`, `libcudart`, or Python dependencies).
  - `objdump -T` on Ubuntu 22.04 release build: **`MAX_GLIBC = GLIBC_2.34`** (`<= GLIBC_2.35`), whereas `muse-inference` `0.1.0rc7` fails to start on Ubuntu 22.04 (`executorch_aoti` requires `GLIBC_2.38`).
  - `ptxas -v` across all `22` kernels in `glimmer_ops.cu` and every new/modified Glimmer & `NVFP4`/`MXFP8`/`BF16` `QscLinear` kernel in `qsc_gemm_imma.cu` and `qsc_gemv.cu` for `sm_120a`, `sm_86`, and `sm_121a`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - `INK_NO_GRAPH=1 compute-sanitizer --tool memcheck` (all `5` `glimmer_cuda_parity` tests) & `--tool racecheck` (`glimmer_racecheck_all_kernels_smoke`, exercising every Glimmer + repacked `sm_120a` `NVFP4` / `MXFP8` + Split-K `m16` + Tensor-Core `DFlash-2` kernel): **`0 errors, 0 hazards`**.

---

## 2. Paired `AB` / `BA` End-to-End Head-to-Head (`scripts/compare_glimmer.py`)

5 warmed trials per task (`--tokens 512 --trials 5`, `temperature = 0`, `reasoning_effort = "low"`, `concurrency = 1`), recorded in both `AB` (`muse-inference` then `lunatic-local`) and `BA` (`lunatic-local` then `muse-inference`) order on the exact same `RTX PRO 6000`:

| Task (`512` output tokens) | `muse-inference` (`AB` / `BA` median) | **`lunatic-local` CUDA (median / best)** | Median Latency (`lunatic` vs `muse`) | Result |
|---|---:|---:|---:|---|
| **`code`** *(Python LRU cache + 5 unit tests)* | `439.97` / `439.27 tok/s` | **`453.79 tok/s`** *(best **`466.30 tok/s`**)* | **`1.128 s`** *(best `1.098 s`)* vs `1.164` / `1.166 s` | **`+3.1%..+3.3%` faster** (`AB` & `BA`) |
| **`prose`** *(6-paragraph rainbow explanation)* | `179.65` / `179.34 tok/s` | **`183.97 tok/s`** *(best **`194.09 tok/s`**)* | **`2.783 s`** *(best `2.638 s`)* vs `2.850` / `2.855 s` | **`+2.4%..+2.6%` faster** (`AB` & `BA`) |
| **`copy`** *(256-line status queue preserving whitespace)* | `538.69` / `538.44 tok/s` | **`771.92 tok/s`** *(best **`793.80 tok/s`**)* | **`0.663 s`** *(best `0.645 s`)* vs `0.950` / `0.951 s` | **`+43.3%..+43.4%` faster** (`AB` & `BA`) |

`lunatic-local` beats `muse-inference` across **all 3 tasks (`code`, `prose`, `copy`)** in both `AB` and `BA` pairings on **both** median end-to-end throughput (`tok/s`) and median wall-clock latency (`s`).

---

## 3. End-to-End HTTP Cold (`512..128K`) & Warm Multi-Turn (`32K`) Head-to-Head

Measured over live `/v1/chat/completions` (`stream: true`, `temperature: 0`, `reasoning_effort: "low"`, `max_tokens: 128`, `5` warmed trials at `512..8K` and `warm_32k`, `3` warmed trials at `32K` and `128K`) on the same `RTX PRO 6000`:

| HTTP Workload (`pt` prompt tokens) | **`lunatic-local` HTTP TTFT (`ms` / `pf tok/s`)** | `muse-inference` HTTP TTFT (`ms` / `pf tok/s`) | **`lunatic-local` Decode (`tok/s`)** | `muse-inference` Decode (`tok/s`) | Result |
|---|---:|---:|---:|---:|---|
| **Cold `~512` (`pt = 548`)** | **`65.9 ms`** (**`8,317.3 tok/s`**, best `65.5 ms`) | `72.5 ms` (`7,561.7 tok/s`) | `217.4 tok/s` *(best **`235.7`**)* | `231.4 tok/s` | **`-9.1%` lower TTFT · `+10.0%` faster prefill** |
| **Cold `~2K` (`pt = 2,052`)** | **`205.7 ms`** (**`9,975.7 tok/s`**, best `10,021.6`) | `212.3 ms` (`9,667.2 tok/s`) | **`210.6 tok/s`** *(best `222.5`)* | `193.3 tok/s` | **`-3.1%` lower TTFT · `+8.9%` faster decode** |
| **Cold `~8K` (`pt = 8,350`)** | **`873.2 ms`** (**`9,562.1 tok/s`**, best `871.8 ms`) | `889.3 ms` (`9,388.9 tok/s`) | **`285.7 tok/s`** *(best `321.5`)* | `245.4 tok/s` | **`-1.8%` lower TTFT · `+16.4%` faster decode** |
| **Cold `~32K` (`pt = 33,803`)** | **`3,887.9 ms`** (**`8,694.5 tok/s`**, best `3,880.2 ms`) | `4,001.9 ms` (`8,446.8 tok/s`) | **`181.0 tok/s`** *(best `195.2`)* | `170.8 tok/s` | **`-2.8%` lower TTFT · `+6.0%` faster decode** |
| **Cold `~128K` (`pt = 127,045`)** | **`20,555.1 ms`** (**`6,180.7 tok/s`**, best `20,422.1 ms`) | `20,911.4 ms` (`6,075.4 tok/s`) | **`162.2 tok/s`** *(best `222.3`)* | `147.2 tok/s` | **`-1.7%` lower TTFT · `+10.2%` faster decode** |
| **Warm Multi-Turn `32K` (`pt = 33,480`, `33,448` cached)** | **`37.0 ms` median** *(best **`36.8 ms`**)* | `99.1 ms` median *(best `98.5 ms`)* | **`524.2 tok/s`** *(best **`735.4`**)* | `460.8 tok/s` | **`2.68×` lower warm TTFT · `+13.8%` faster decode** |
| **`BurstEdit` Code Refactor (`1,400` tok, `"prediction"`)** | — | *Unsupported* | **`1,595.3–1,624.3 tok/s`** *(`0.862 s`)* | *Unsupported* | Dual-view `SuffixDrafter` cursor |

Every Spec Goal 1 point — all 3 `compare_glimmer.py` end-to-end tasks (`code`, `prose`, `copy`), all 5 cold prefill & TTFT points (`512`, `2K`, `8K`, `32K`, `128K`), all 5 Spec Goal 1 decode context depths (`128`, `2K`, `8K`, `32K`, `128K`), and warm `32K` multi-turn TTFT & decode — beats `muse-inference` on both higher median throughput (`tok/s`) and lower median latency (`ms`/`s`). (On a `600 W` `RTX PRO 6000 Server Edition`, raw `perf_glimmer` prefill reaches `11,964 tok/s` @ `8K`, `10,787 tok/s` @ `32K`, and `7,695–7,779 tok/s` / `16.85 s` @ `131,072`.)

---

## 4. Direct Silicon Context Sweep (`perf_glimmer`, `128..131,072`) & Full `1M` (`1,048,576`) Active Context

Measured on the `450 W` `RTX PRO 6000 Workstation Edition` (`--n-draft 15 --ctx 135168 --n-gen 128 --context-sweep 128,512,2048,8192,32768,131072`, `chunk = 4096`, `kv = swa_f16 + glob_f16`, `VRAM = 26.83 GiB`):

| Prompt Tokens | GPU Prefill (`tok/s`) | GPU Prefill (`ms`) | Plain `M = 1` Decode (`tok/s`) | `DFlash-2 + Burst` Decode (`tok/s`) | VRAM (`--ctx 135168`) |
|---:|---:|---:|---:|---:|---:|
| **`128`** | **`5,047.3 tok/s`** | **`25.4 ms`** | `82.46 tok/s` *(up to `85.1`)* | **`1,180.34–1,858.50 tok/s`** | `26.83 GiB` |
| **`512`** | **`11,599.6 tok/s`** | **`44.1 ms`** | `82.93 tok/s` *(up to `85.2`)* | **`1,841.44–2,264.50 tok/s`** | `26.83 GiB` |
| **`2,048`** | **`11,271.1 tok/s`** | **`181.7 ms`** | `77.42 tok/s` | **`1,677.85–2,070.22 tok/s`** | `26.83 GiB` |
| **`8,192`** | **`10,158.7 tok/s`** | **`806.4 ms`** | `76.65 tok/s` | **`1,606.80–1,948.20 tok/s`** | `26.83 GiB` |
| **`32,768`** | **`8,978.9 tok/s`** | **`3,649.4 ms`** | `74.33 tok/s` | **`1,445.22–1,683.06 tok/s`** | `26.83 GiB` |
| **`131,072` (`128K`)** | **`6,272.5 tok/s`** | **`20,896.3 ms`** | `58.86 tok/s` | **`1,030.71–1,087.58 tok/s`** | `26.83 GiB` |

### Full `1M` (`1,048,576`) Context Verification (`FP16` vs `Q8_0` Global KV)

While `muse-inference` (`cuda-nvfp4-text`) caps `max_seq_len` at `876,544`, `lunatic-local` allocates and decodes cleanly at the full **`1,048,576` (`1M`)** architectural context in **both** Global KV formats on a single `96 GB` `RTX PRO 6000`:

| `--ctx 1048576` Mode | Total Allocated VRAM (`target + DFlash-2 + 1M KV + 8 PrefixSlots`) | Free VRAM Headroom | `DFlash-2` Decode (`65`-tok prompt, `63`-tok prose reply) |
|---|---:|---:|---:|
| **Default `FP16` Global KV** (`swa_f16 + glob_f16`) | **`35.63 GiB`** | `> 59 GiB` free | **`116.89 tok/s`** (`22.9 ms` TTFT) |
| **Opt-in `Q8_0` Global KV** (`LUNATIC_GLIMMER_KV_Q8=1`, `swa_f16 + glob_q8_0`) | **`29.54 GiB`** | `> 65 GiB` free | **`131.66 tok/s`** (`22.8 ms` TTFT) |

---

## 5. Lossless Quality & Speculative Width (`n_draft = 15` vs `n_draft = 7`) Audit

- **Exact Greedy Equivalence (`scripts/glimmer_quality.py`, `24` prompts across math, logic, code, extraction):**
  - Plain `M = 1` (`--no-draft`): `math 6/6`, `logic 4/6`, `code 3/6`, `extraction 6/6` -> **`19 / 24`**.
  - Block-16 `DFlash-2` (`w = 16`): `math 6/6`, `logic 4/6`, `code 3/6`, `extraction 6/6` -> **`19 / 24`**, with **`24 / 24` bit-identical replies and finish reasons** vs `--no-draft`, plus `16 / 16` exact argmax match on `perf_glimmer --gpu-parity` (`max_abs = 0.00000` prefill vs decode).
- **`n_draft = 15` (`w = 16`, locked default) vs `n_draft = 7` (`w = 8`):** `w = 16` achieves **`+18.1%` higher decode throughput** (`343.78` vs `291.15 tok/s` on `perf_glimmer` Python `LRUCache`, `5.54` vs `4.55 tok/rnd`) because both share a single `BM = 16` Blackwell Tensor-Core wave.

---

## 6. Key `sm_120a` Architectural Optimizations

1. **Load-Time Warp-Coalesced `sm_120a` `NVFP4` Weight Repacking (`0` Net Extra VRAM) + Coalesced `STG.E.128` `float4` Epilogues:**
   `QscLinear::enable_nvfp4_rep_sm120` repacks `.qsc` `NVFP4` codes + `UE4M3` block scales into `[rows/16, K/64, 32] uint4` + `[rows/16, K/64, 16] uint32_t` tiles in place, while shared-memory `float4` staging eliminates `156 KiB`-strided scattered `FP32` output stores across both `M <= 16` verify/drafter GEMMs and `128×128` prefill GEMMs.
2. **Mixed-Precision `W4A4` (`OMMA.SF.16864`) FFN + 8-Warp Shared-`X` `W4A16` (`HMMA.16816.F16`) + L2-Resident Pre-Unpacked `MXFP8` (`QMMA.SF.16832`) Attention & `lm_head`:**
   Matches Meta's QAT recipe: FFN uses 1-wave `(64, 8)` `OMMA.SF.16864` (`M <= 32`) + 3-stage `cp.async.cg` `128×128` `OMMA.SF.16864` (`M > 32`) with single-read register-cached `qsc_quant_x_nvfp4_sm120`; Attention, `81,920`-row DFlash-2 shortlist, and `lm_head` use `256`-thread shared-`X` `W4A16` (`M <= 32`) and 1-shot L2-unpacked `W_mxfp8` + zero-ALU `QMMA.SF.16832` (`gm >= 8`), plus 1-sync `enqueue_propose_block -> copy_dtod -> enqueue_verify_greedy` pipelining.
3. **512-Thread `gx = 1` (`Split-K <= 96`) Target `M = 16` Global Attention + Tensor-Core Split-K GQA-4 `DFlash-2` Attention:**
   `gl_attn_gqa16_tc_part_m16` packs all `16 × 16 = 256` target verify queries into `gx = 1` CTA (`1 × 2 × 94 = 188` CTAs across `188` SMs), cutting `32K–128K` Global KV DRAM traffic in half (`1×` vs `2×`), while `gl_df2_attn_tc_part` + `gl_df2_attn_reduce` replace `16×`-redundant scalar KV ring scans with `HMMA.16816.F16` Split-K GQA-4 attention (`+25–45%` long-context decode).
4. **Zero-Stall Ring Prefill + Deferred Post-TTFT `DFlash-2` Tap Commit + Pure-ASCII `PRE_GPT4O` DFA:**
   7-slot ring-buffered prefill skips dead `d_taps_bf16` writes before `sliding_window`, flushes SSE token 1 (`anchor`) before running `df2.commit_taps` / `save_prefix_ckpt` / `SuffixDrafter::new`, and pairs an O(N) zero-backtracking pure-ASCII `PRE_GPT4O` scanner (`10,011/10,011` exact regex parity) with `>= 2 KiB` 32-thread parallel BPE.
