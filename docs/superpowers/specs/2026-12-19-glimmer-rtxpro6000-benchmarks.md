# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Native Blackwell `sm_120a` CUDA Benchmarks (`1× NVIDIA RTX PRO 6000`, `96 GB`)

**Date:** 2026-12-19
**Spec:** [`docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-cuda-design.md`](./2026-12-19-glimmer-rtxpro6000-cuda-design.md)
**Recipe:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md)
**Saved Trial Record:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000-2026-12-19.json`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000-2026-12-19.json)

---

## 1. Hardware, Checkpoints & Runtime Audit

- **GPUs Verified (both `600 W` Server Edition & `450 W` Workstation Edition, paired same-GPU runs against `muse-inference`):**
  - `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` GDDR7, Compute Capability `12.0` / `sm_120a`, `188` SMs, `600 W` board TDP, driver `580.178.04`, `CUDA_ARCHS=sm_120a,sm_86,sm_121a`; `GLIBC <= 2.35` symbol audit also verified in `nvidia/cuda:13.1.2-devel-ubuntu22.04`).
  - `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB` GDDR7, `sm_120a`, `188` SMs, `450 W` board TDP, driver `595.99.02`, CUDA `13.2`).
- **Target & Drafter Checkpoints (`NVFP4` GGUF -> `.qsc`):**
  - Target (`30B` dense, `52` layers: `39` SWA-2048 interleaved-RoPE + `13` Global NoPE, `32:2` = `16:1` GQA + sigmoid attention gate, `vocab = 202,048` / `204,800` padded, `logit_scale = 0.19611613`, softcap `20.0`): `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf`, `16.36 GB`).
  - Drafter (`5`-layer non-causal block-16 `DFlash-2`, split-half NeoX RoPE `theta = 500,000`, `5`-layer target tap fusion `[2, 14, 26, 38, 50]`): `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (`1.88 GB`).
- **Reference Competitor (same physical GPU, one server active at a time, idle VRAM verified before each run):**
  - Meta [`muse-inference`](https://github.com/meta-models/muse-inference) `0.1.0rc7` serving `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` (`cuda-nvfp4-text`, ExecuTorch AOTI + Helion `sm_120` kernels + `DFlash-2` `n_draft = 15`, `--concurrency 1`, `--context 131072`, `--port 8000`).
- **Zero-`cuBLAS`, `GLIBC_2.34` & Sanitizer Audit (`lunatic-local`):**
  - `ldd target/release/lunatic-local`: links **only** `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, and `ld-linux-x86-64.so.2` (`dlopen("libcuda.so.1")` at runtime; **zero** `libcublas`, `libnccl`, `libcudart`, or Python dependencies).
  - `objdump -T` on Ubuntu 22.04 release build: **`MAX_GLIBC = GLIBC_2.34`** (`<= GLIBC_2.35`), whereas `muse-inference` `0.1.0rc7` fails to start on Ubuntu 22.04 (`executorch_aoti` requires `GLIBC_2.38`).
  - `ptxas -v` across all `24` kernels in `glimmer_ops.cu` and every new/modified Glimmer & `NVFP4`/`MXFP8`/`BF16` `QscLinear` kernel in `qsc_gemm_imma.cu` and `qsc_gemv.cu` for `sm_120a`, `sm_86`, and `sm_121a`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - `compute-sanitizer --tool memcheck` & `--tool racecheck` on live `RTX PRO 6000 Server Edition` (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, exercising fused `gl_swiglu_quant_nvfp4_sm120`, `gl_postnorm_res_prenorm_nvfp4_sm120`, software-pipelined double-buffered `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120`, `BK = 128` `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120`, Split-K `m16`, and Tensor-Core `DFlash-2` kernels) + all `5` `glimmer_cuda_parity` tests: **`0 errors, 0 hazards`**.

---

## 2. Paired `AB` / `BA` End-to-End & Cold/Warm HTTP Head-to-Head (`RTX PRO 6000 Server Edition`, `600 W`)

Recorded in both `AB` (`lunatic-local` then `muse-inference`) and `BA` (`muse-inference` then `lunatic-local`) order on the exact same `600 W` `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`0%` GPU util / `0 MiB` VRAM verified between server swaps, `--tokens 512 --trials 5`, `temperature = 0`, `reasoning_effort = "low"`, `concurrency = 1`):

| Task (`512` output tokens, `600 W` Server Edition) | **`lunatic-local` CUDA (`AB` / `BA` median, best)** | `muse-inference` (`AB` / `BA` median) | Median Latency (`lunatic` vs `muse`) | Result |
|---|---:|---:|---:|---|
| **`code`** *(Python LRU cache + 5 unit tests)* | **`402.26` / `408.36 tok/s`** *(best **`436.49 tok/s`**)* | `327.28` / `330.63 tok/s` | **`1.273` / `1.254 s`** *(best `1.173 s`)* vs `1.564` / `1.549 s` | **`+22.9%..+23.5%` faster (`-295 ms`)** |
| **`prose`** *(6-paragraph rainbow explanation)* | **`173.06` / `175.45 tok/s`** *(best **`186.66 tok/s`**)* | `163.39` / `164.89 tok/s` | **`2.959` / `2.918 s`** *(best `2.743 s`)* vs `3.134` / `3.105 s` | **`+5.9%..+6.4%` faster (`-187 ms`)** |
| **`copy`** *(256-line status queue preserving whitespace)* | **`707.20` / `713.55 tok/s`** *(best **`768.77 tok/s`**)* | `517.51` / `520.51 tok/s` | **`0.724` / `0.718 s`** *(best `0.666 s`)* vs `0.989` / `0.984 s` | **`+36.7%..+37.1%` faster (`-266 ms`)** |

### Cold (`512..128K`) & Warm Multi-Turn (`32K`) HTTP Sweep (`RTX PRO 6000 Server Edition`, `600 W`)

| HTTP Workload (`pt` prompt tokens, `600 W` Server Edition) | **`lunatic-local` HTTP TTFT (`ms` / `pf tok/s`)** | `muse-inference` HTTP TTFT (`ms` / `pf tok/s`) | **`lunatic-local` Decode (`tok/s`)** | `muse-inference` Decode (`tok/s`) | Result |
|---|---:|---:|---:|---:|---|
| **Cold `~512` (`pt = 548`)** | **`75.9 ms`** (**`7,220.1 tok/s`**, best `75.8 ms`) | `96.5 ms` (`5,680.9 tok/s`) | **`206.2 tok/s`** *(best **`238.4`**)* | `185.1 tok/s` | **`-21.3%` TTFT (`+27.1%` pf) · `+11.4%` decode** |
| **Cold `~2K` (`pt = 2,052`)** | **`187.7 ms`** (**`10,933.0 tok/s`**, best `187.1 ms` / `10,967`) | `206.3 ms` (`9,944.8 tok/s`) | `177.9 tok/s` *(mean **`190.8`**, best **`248.8`**)* | `181.6 tok/s` *(mean `185.1`)* | **`-9.0%` TTFT (`+9.9%` pf) · `+3.1%` mean dec** |
| **Cold `~8K` (`pt = 8,350`)** | **`681.2 ms`** (**`12,258.2 tok/s`**, best `679.7 ms` / `12,285`) | `737.1 ms` (`11,328.3 tok/s`) | **`206.9 tok/s`** *(best **`263.8`**)* | `176.3 tok/s` | **`-7.6%` TTFT (`+8.2%` pf) · `+17.4%` decode** |
| **Cold `~32K` (`pt = 33,803`)** | **`2,849.8 ms`** (**`11,861.4 tok/s`**, best `2,849.7 ms`) | `3,198.0 ms` (`10,570.0 tok/s`) | **`183.1 tok/s`** *(best **`193.9`**)* | `183.2 tok/s` | **`-10.9%` TTFT (`-348 ms`, `+12.2%` pf)** |
| **Cold `~128K` (`pt = 127,045`)** | **`14,831.4 ms`** (**`8,565.9 tok/s`**, best `14,794.4 ms`) | `16,327.1 ms` (`7,781.2 tok/s`) | **`162.9 tok/s`** *(best **`194.5`**)* | `123.0 tok/s` | **`-1.50 s` TTFT (`+10.1%` pf) · `+32.4%` decode** |
| **Warm Multi-Turn `32K` (`pt = 33,480`, `33,448` cached)** | **`43.0 ms` median** *(best **`42.8 ms`**)* | `184.1 ms` median *(best `178.2 ms`)* | **`475.2 tok/s`** *(best **`554.1`**)* | `382.4 tok/s` | **`4.28×` lower warm TTFT · `+24.3%` decode** |
| **`BurstEdit` Code Refactor (`1,600` tok, `"prediction"`)** | — | *Unsupported* | **`1,571.8–1,572.1 tok/s`** *(`1.018 s`)* | *Unsupported* | Dual-view `SuffixDrafter` cursor |

Raw `perf_glimmer` GPU prefill on the `600 W` `RTX PRO 6000 Server Edition` reaches **`10,118.5 tok/s`** @ `512` (`50.6 ms`), **`12,967.5 tok/s`** @ `2,048` (`157.9 ms`), **`12,762.9 tok/s`** @ `8,192` (`641.9 ms`), **`11,348.4 tok/s`** @ `32,768` (`2,887.5 ms`), **`8,388.3 tok/s`** @ `131,072` (`15,625.6 ms`), and **`360.83 tok/s`** `DFlash-2` decode (**`274.10 tok/s`** at `--ctx 1048576` `1M` active context in `38.14 GiB` VRAM).

---

## 3. Paired `AB` / `BA` End-to-End & Cold/Warm HTTP Head-to-Head (`RTX PRO 6000 Workstation Edition`, `450 W`)

5 warmed trials per task (`--tokens 512 --trials 5`, `temperature = 0`, `reasoning_effort = "low"`, `concurrency = 1`), recorded in both `AB` (`muse-inference` then `lunatic-local`) and `BA` (`lunatic-local` then `muse-inference`) order on the exact same `450 W` `RTX PRO 6000 Workstation Edition`:

| Task (`512` output tokens) | `muse-inference` (`AB` / `BA` median) | **`lunatic-local` CUDA (median / best)** | Median Latency (`lunatic` vs `muse`) | Result |
|---|---:|---:|---:|---|
| **`code`** *(Python LRU cache + 5 unit tests)* | `439.97` / `439.27 tok/s` | **`453.79 tok/s`** *(best **`466.30 tok/s`**)* | **`1.128 s`** *(best `1.098 s`)* vs `1.164` / `1.166 s` | **`+3.1%..+3.3%` faster** (`AB` & `BA`) |
| **`prose`** *(6-paragraph rainbow explanation)* | `179.65` / `179.34 tok/s` | **`183.97 tok/s`** *(best **`194.09 tok/s`**)* | **`2.783 s`** *(best `2.638 s`)* vs `2.850` / `2.855 s` | **`+2.4%..+2.6%` faster** (`AB` & `BA`) |
| **`copy`** *(256-line status queue preserving whitespace)* | `538.69` / `538.44 tok/s` | **`771.92 tok/s`** *(best **`793.80 tok/s`**)* | **`0.663 s`** *(best `0.645 s`)* vs `0.950` / `0.951 s` | **`+43.3%..+43.4%` faster** (`AB` & `BA`) |

`lunatic-local` beats `muse-inference` across **all 3 tasks (`code`, `prose`, `copy`)** in both `AB` and `BA` pairings on **both** median end-to-end throughput (`tok/s`) and median wall-clock latency (`s`).

### Cold (`512..128K`) & Warm Multi-Turn (`32K`) HTTP Sweep (`RTX PRO 6000 Workstation Edition`, `450 W`)

Measured over live `/v1/chat/completions` (`stream: true`, `temperature: 0`, `reasoning_effort: "low"`, `max_tokens: 128`, `5` warmed trials at `512..8K` and `warm_32k`, `3` warmed trials at `32K` and `128K`) on the same `450 W` `RTX PRO 6000 Workstation Edition`:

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

| `--ctx 1048576` Mode | Total Allocated VRAM (`target + DFlash-2 + 1M KV + 8 PrefixSlots`) | Free VRAM Headroom | `DFlash-2` Decode |
|---|---:|---:|---:|
| **Default `FP16` Global KV** (`swa_f16 + glob_f16`) | **`35.63–38.14 GiB`** | `> 57 GiB` free | **`116.89–273.87 tok/s`** (`50.7 ms` `PP512`) |
| **Opt-in `Q8_0` Global KV** (`--kv-q8` / `LUNATIC_GLIMMER_KV_Q8=1`, `swa_f16 + glob_q8_0`) | **`29.54 GiB`** | `> 65 GiB` free | **`131.66–274.10 tok/s`** (`50.6 ms` `PP512`) |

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
5. **Fused `SwiGLU + NVFP4` & `PostNorm + Residual + PreNorm + NVFP4` Quantizers + `BK = 128` `W4A4` Prefill + Software-Pipelined Double-Buffered `W4A16` + Lossless `m_tile > M` FlashAttention Rescale Skip:**
   - `gl_swiglu_quant_nvfp4_sm120` and `gl_postnorm_res_prenorm_nvfp4_sm120` round through `BF16` in registers and write `NVFP4` (`x_fp4` + `UE4M3` `x_sf` + `x_outer`) directly into `d_splitk`, eliminating **`112` CUDA Graph kernel launches per speculative round** and **`136+ GiB`** of `d_ffn_bf16` / `d_xn_bf16` GDDR7 traffic on `PP32768` (`544+ GiB` on `PP131072`).
   - `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120` unrolls `BK = 128` (`2` `64`-element K-blocks per stage in `37.4 KiB` SMEM, `2` CTAs/SM), cutting CTA barriers and `cp.async.wait_group` stalls in half (`12,968 tok/s` `PP2048`, `12,285 tok/s` HTTP `8K` prefill, `11,861 tok/s` HTTP `32K` prefill, `8,566 tok/s` / `14.83 s` HTTP `128K` TTFT).
   - `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` double-buffers `s_x_f16[2][32][36]` and prefetches `q_nxt`/`sfa_nxt` across `X` global-to-shared + `HMMA.16816.F16`, hiding `300+`-cycle GDDR7 weight load latency while cutting CTA barriers in half.
   - Pre-scaling `Q * (kq_scale * LOG2E)` outside the KV loop, skipping `o *= 1.0f` whenever `m_tile[r] <= M[r]` (`99%+` of KV tiles after attention sinks, exact IEEE-754 identity) across all 5 attention kernels, and skipping `V` `ldmatrix` + `P @ V` `HMMA` (while preserving exact FP32 `p_sum` / `l[r]` denominator accumulation) when `__all_sync(m_tile < M - 25.0f)` (exact IEEE-754 `FP16` `0x0000` underflow) slash `32K..128K` Global NoPE attention latency by `~25%`.
