# Muse Glimmer 1.5 `sm_121a` (`NVIDIA GB10`) Prefill Roofline Overtake (`4K`–`256K`) — Phase 2 Design

## 1. Intent & Hardware Physics Diagnosis

In Phase 1 (`504b1c3..5a93e3a`), `lunatic-local` added native 50-layer Tensor-Core CUDA multimodal vision (`33–165 ms/image`, `90–149 tok/s` `DFlash-2` tree decode across all 5 HTTP surfaces) on top of Round 4's `100–137 tok/s` text decode (`580 tok/s` `BurstEdit`) and `2,627 / 1,920 tok/s` (`32K` / `128K`) prefill.

Comparing against every public **1× DGX Spark (`GB10`, `sm_121a`)** benchmark (`TensorFold` `4,996` @ `4K`, `3,940` @ `32K`, `2,617` @ `128K`; `PlusTen-AI` `3,350` @ `32K`, `2,405` @ `128K`), **Phase 2's goal is to overtake every public engine on cold prefill across `2K`–`256K` (`> 5,000 tok/s` @ `4K`, `> 4,000 tok/s` @ `32K`, `> 2,800 tok/s` @ `128K`)** while preserving `64/64` `--gpu-parity`, `32K`/`128K` NIAH, `24/24` `glimmer_quality.py`, and multimodal accuracy.

### Measured `sparky1` (`GB10`) Hardware Truths

1. **Direct `sm_121a` Tensor-Core Peak Probe (`96` CTAs × `8` warps on `sparky1`):**
   - `HMMA.16816.F32.F16`: **`114.5 TFLOPS`**
   - `HMMA.16816.F16.F16`: **`115.6 TFLOPS`** *(identical to `.f32` accum on `GB10` — `.f16` accum gives `0×` gain!)*
   - `QMMA.MXFP8.16832` (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`): **`229.2 TFLOPS` (`2.00×` `HMMA`!)**
   - `OMMA.NVFP4.16864` (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`): **`457.7 TFLOPS` (`4.00×` `HMMA`!)**

2. **Single-Run `32K` Prefill (`12,470 ms` = `2,627 tok/s`) `nsys` Bottleneck Breakdown (`/tmp/glimmer_32k_r4_nsys.sqlite`):**
   - `ffn_gu` (`qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120`, `grid=[32,312,1]`): **`3,000.5 ms`** (`301.9 TF`, `66%` of `457.7 TF`)
   - `ffn_down` (`qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120`, `grid=[32,52,1]`): **`2,063.3 ms`** (`219.5 TF`, **`48%` of `457.7 TF`!** — because `X` `[4096, 19968]` is `45.9 MB > 24 MiB` L2 and unswizzled `blockIdx.x = 0..31` thrashes L2 on `X` every 3 N-tiles, plus a double `__syncthreads()` per `K=128` pair!)
   - `qkvg` + `wo` (`qsc_gemm_mxfp8_w8a8_rep_128x128_sm120` **`2,560.1 ms`** + `qsc_quant_x_mxfp8` **`325.9 ms`** + `qsc_unpack_w_nvfp4_to_mxfp8` **`240.6 ms`**): **`3,126.6 ms`** (`95–145 TF` effective, writing **`FP32`** `[4096, 8704]` and `[4096, 6656]`!)
   - `gl_attn_prefill_tc` (`HMMA.16816`, `grid=[512,2,1]`): **`2,098.8 ms`** at `32K` (`78.9 TF` = `69%` of `HMMA`'s `114.5 TF` hardware ceiling; scales quadratically to **`~33.5 s` (`49%`) at `128K`**!)
   - Elementwise & norms (`gl_swiglu_quant_nvfp4_sm120` `670.4 ms` + uncoalesced `gl_postnorm_res_tap_prenorm_q8` **`648.1 ms`** writing dead `Q8_1` + `FP32`-reading `gl_postnorm_res_prenorm_nvfp4_sm120` **`604.5 ms`** + `FP32` `gl_qk_norm_rope_kv` **`248.2 ms`**): **`2,171.2 ms`**

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Overtake all public 1× DGX Spark prefill benchmarks:**
   - `4K` cold prefill: **`> 5,000 tok/s`** (`< 800 ms`, beating `TensorFold` `4,996 tok/s`)
   - `32K` cold prefill: **`> 3,950 tok/s`** (`< 8.3 s`, beating `PlusTen-AI` `3,350` and `TensorFold` `3,940 tok/s`)
   - `128K` cold prefill: **`> 2,700 tok/s`** (`< 48.5 s`, beating `PlusTen-AI` `2,405` and `TensorFold` `2,617 tok/s`)
2. **Preserve decode speed, speculative tree parity & model quality:**
   - Decode and `DFlash-2` tree verification (`M <= 64`) remain `100%` unchanged (`W4A16` on `qkvg`/`wo`/`w_output`, `W4A4` on MLPs, `FP16` Global + SWA KV by default; `16/16`, `32/32`, `64/64` `--gpu-parity`).
   - Pass `32K` & `128K` `--niah`, `16/16` `32K` `--prefix-test`, `24/24` `scripts/glimmer_quality.py`, and multimodal OCR/vision smoke checks.
3. **Add optional `--kv-fp8` (`MXFP8` Global KV, `528 B/token`) foundation for Phase 3 (`10M+`-token multi-slot pool).**

### Non-Goals (Phase 2)
- Multi-slot continuous batching (`--slots > 1`, `C = 2..64`) is Phase 3 (built immediately after Phase 2).
- `.metal` and `.comp` shaders remain untouched.

---

## 3. Approaches Considered

1. **Approach A (Selected) — Full `OMMA.16864` (`457.7 TF`) `W4A4` + `BF16` Prefill Linear Pipeline + L2 Group-M Swizzled 3-Stage Single-Barrier `W4A4` GEMM + `229.2 TF` `QMMA.MXFP8.16832` Prefill FlashAttention-3:**
   - Attacks **all four** `nsys` bottlenecks simultaneously using GB10's `457.7 TF` `NVFP4` and `229.2 TF` `MXFP8` Tensor Cores while keeping lossless `FP16` KV for `M <= 64` decode/tree-verify (plus optional `--kv-fp8`).
   - Every sub-lever has an independent opt-out env flag (`LUNATIC_NO_L2_SWIZZLE=1`, `LUNATIC_NO_W4A4_ATTN_PREFILL=1`, `LUNATIC_NO_MXFP8_FA3=1`) so live `sparky1` A/B and quality/NIAH gates govern defaults strictly.
2. **Approach B — Keep `MXFP8` `qkvg`/`wo` (`229 TF` ceiling) and `FP16` `HMMA` FA2 (`114.5 TF` ceiling):**
   - Hardware-capped by `114.5 TF` `HMMA` (`>= 22–26 s` on `128K` Global attention alone) and `229 TF` `MXFP8` (`>= 1.6 s` on `32K` `qkvg`+`wo`), making it physically impossible to beat `3,940 tok/s` @ `32K` and `2,617 tok/s` @ `128K`. Rejected as sole strategy (kept as runtime fallback via env flags).

---

## 4. Exact Kernel & Pipeline Architecture

### 4.1 L2 Group-M (`GROUP_M = 8`) CTA Swizzling + Single-Barrier 3-Stage `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120` (`crates/cuda/cu/qsc_gemm_imma.cu`)
1. **L2 Group-M CTA Swizzle (`GROUP_M = 8`, `1,024` tokens/group):**
   - Remap `(blockIdx.x, blockIdx.y)` across `(gridDim.x = M_tiles, gridDim.y = N_tiles)` when `M_tiles >= 8 && N_tiles >= 8`:
     ```cpp
     int pid = (int)blockIdx.x + (int)blockIdx.y * (int)gridDim.x;
     int num_pid_m = (int)gridDim.x;
     int num_pid_n = (int)gridDim.y;
     constexpr int GROUP_M = 8;
     int num_pid_in_group = GROUP_M * num_pid_n;
     int group_id = pid / num_pid_in_group;
     int first_pid_m = group_id * GROUP_M;
     int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
     int pid_in_group = pid % num_pid_in_group;
     int tile_m = first_pid_m + (pid_in_group % group_size_m);
     int tile_n = pid_in_group / group_size_m;
     ```
   - On `ffn_down` (`K = 19,968`, `M = 4,096`), `8` M-tiles (`1,024` rows) of `X` occupy `11.4 MB` (`< 24 MiB` GB10 L2!) instead of `45.9 MB`, eliminating `324 GB` of L2 thrashing per `32K` prefill (`219.5 -> ~345+ TFLOPS`). Also apply the exact same `GROUP_M = 8` swizzle to `qsc_gemm_mxfp8_w8a8_rep_128x128_sm120`.
2. **Single-Barrier 3-Stage Software Pipeline (`1` `__syncthreads()` per `K = 64` or `K = 128` step):**
   - In `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120`, with `4` stage buffers (`37.4 KiB` SMEM, `2 CTAs/SM`): preload stages `{0, 1}` AND `{2, 3}` (4 `cp.async` groups in flight, `wait<2>()` before `__syncthreads()`, compute `{0, 1}`, then ` __syncthreads()` ONLY ONCE before reusing `{0, 1}` for `ks + 4, ks + 5`, or 3-stage ring `st = 0, 1, 2` issuing `ks + 2` *after* the single `__syncthreads()` that protects the oldest stage? Careful: `issue_stage(next)` writes to `(st + 2) % 3` which was consumed in iteration `iter - 1`, so placing `qsc_cp_async_wait<1>(); __syncthreads();` ONCE per tile and `issue_stage((st + 2) % 3, ks + 2)` right AFTER `__syncthreads()` uses **ONLY ONE `__syncthreads()` PER TILE** with **ZERO RACE** because the single `__syncthreads()` simultaneously ensures `(a)` stage `st` (`wait<1>`) is visible to all warps AND `(b)` all warps finished reading stage `(st + 2) % 3` from the previous tile!!).
   - Double-check that single-barrier 3-stage invariant:
     - Before loop: `issue(0, k0)` (group A), `issue(1, k0+1)` (group B).
     - Iteration `it = 0` (`st = 0`): `wait<1>()` (waits for group A -> stage `0` ready!), `__syncthreads()` (stage `0` visible AND all warps synced before stage `2` is written!), `issue(2, k0+2)` (writes stage `2`, group C; `2` groups B & C in flight), `compute(0)` (reads stage `0` while stages `1` & `2` DMA in background!).
     - Iteration `it = 1` (`st = 1`): `wait<1>()` (waits for group B -> stage `1` ready!), `__syncthreads()` (all warps finished `compute(0)` AND stage `1` visible -> stage `0` is now 100% free? WAIT: in `it = 1`, `issue(0, k0+3)` writes stage `0`, which was JUST read in `it = 0` before `__syncthreads()` — YES!! Every thread finished `compute(0)` BEFORE hitting `it = 1`'s `__syncthreads()`, so after `it = 1`'s `__syncthreads()`, stage `0` has ZERO readers and stage `1` is 100% written!!).
     - **THAT CUTS SHARED-MEMORY BARRIERS IN HALF (`1` `__syncthreads()` PER `K=64` TILE INSTEAD OF `2`), LOWERS SMEM FROM `37.4 KiB` TO `28.2 KiB`, AND KEEPS `2` FULL `cp.async` STAGES IN FLIGHT AT ALL TIMES WITH `0` RACES!!**

### 4.2 All-`W4A4` + `BF16` Prefill Linear & Elementwise Pipeline (`M >= 128` on `Sm::Sm121a`)
When `m >= 128` on `Sm::Sm121a` (`!LUNATIC_NO_W4A4_ATTN_PREFILL`):
1. **Warp-Coalesced `gl_postnorm_res_tap_prenorm_nvfp4_sm120` & `gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120` (`crates/cuda/cu/glimmer_ops.cu`):**
   - Replaces uncoalesced `512`-thread `gl_postnorm_res_tap_prenorm_q8` (`648 ms` + `11.2 GB` dead `Q8_1` writes + `163 ms` `qsc_quant_x_mxfp8`!).
   - Accepts **`BF16` `ffn_down` output** (`tap_or_flags & 2`, cutting `ffn_down` epilogue write + postnorm read in half: `-181 GB` DRAM at `32K`!), updates `d_h`, writes `d_tap` on tap layers `{1, 13, 25, 37, 49}`, applies next layer's `input_layernorm`, and writes repacked `NVFP4` (`d_x_fp4`, `d_x_sf`, `x_outer`) directly in one single-read warp-coalesced pass (`s_bf2[128][33]`)! (Also update `gl_prenorm_from_h_nvfp4_sm120` for multimodal image chunks so Phase 1 vision uses the fast path seamlessly!)
2. **Fused `qkvg` (`W4A4` `OMMA.16864` -> `BF16` `base_mode == 0` epilogue) + `BF16` `gl_qk_norm_rope_kv`:**
   - On `Sm::Sm121a` (`TP = 1`), fuse `[wq; wk; wv; wog]` (or launch repacked `NVFP4` `W4A4` `qkvg` -> `BF16` `[m, 8704]` directly — note `DevGlimmerAttnProj` ALREADY fuses `[wq; wk; wv; wog]` into `8704` cols in `GlimmerCuda`!), writing **`BF16`** (`base_mode == 0`) instead of `FP32` (`-118 GB` DRAM at `32K`!), with **`0`** `qsc_unpack_w_nvfp4_to_mxfp8`!
   - Extend `gl_qk_norm_rope_kv` with a `BF16` I/O flag (`split_k_and_flags & 0x80000`) to read `BF16` `qkv` and write **`BF16` `q_out`** (`[m, 4096]` `BF16` instead of `FP32`, `-55.8 GB` DRAM at `32K`!), plus optional `MXFP8` Prefill KV shadow write (Section 4.3).
3. **Fused Attention Gating + `NVFP4` Quantization -> `wo` (`W4A4` `OMMA.16864` -> `BF16` `base_mode == 0` epilogue):**
   - Attention prefill writes `BF16` gated output `[m, 4096]` (reading `BF16` `gate` `[m, 8704]` at offset `4608`), quantized to repacked `NVFP4` by a single-read warp-coalesced `gl_quant_bf16_to_nvfp4_sm120` (`4096` cols = `64` `b64`s, `< 75 ms` total across `32K`!), followed by `wo` (`W4A4` `128×128` -> **`BF16`** `base_mode == 0`), consumed directly by `BF16`-input `gl_postnorm_res_prenorm_nvfp4_sm120` (`tap_or_flags & 2`)!
   - **Every single intermediate tensor across all 52 layers of prefill (`qkvg`, `q_out`, `attn_out`, `wo`, `ffn_gu`, `ffn_down`) is now `BF16` or `NVFP4` — ZERO `FP32` intermediate activation traffic in prefill!**

### 4.3 `229.2 TFLOPS` `QMMA.MXFP8.16832` Prefill FlashAttention-3 (`gl_attn_prefill_mxfp8_sm120`) + `--kv-fp8`
On `sm_120a`/`sm_121a` (`!LUNATIC_NO_MXFP8_FA3`), accelerate prefill attention (`2.10 s` @ `32K`, `33.5 s` @ `128K`) by `~2×` using `229.2 TFLOPS` `qsc_mma_mxfp8_m16n8k32_sm120`:
1. **Compact `MXFP8` Prefill KV Shadow (`528 B/token` across all 13 Global layers + tiny `1.1 MiB` SWA ring = `17.3 MiB` @ `32K`, `68.7 MiB` @ `128K`):**
   - Keep the existing `FP16` SWA + Global KV cache 100% intact and authoritative for all decode, `DFlash-2` tree verify, and `PrefixSlot` snapshots (`64/64` `--gpu-parity` preserved, `0` extra `PrefixSlot` memory!).
   - Allocate a compact prefill-shadow buffer (`528 B/token` across the 13 Global layers + `2.1 MiB` SWA ring = `19.4 MiB` @ `32K`, `70.8 MiB` @ `128K`; allocated whenever free UMA `>= 2 GiB`) alongside `shadow_valid_pos: usize` (reset to `0` on `reset()` or whenever a different `PrefixSlot` overwrites `[0..hit)`):
     - Right after `gl_qk_norm_rope_kv` writes `[pos0 .. pos0 + m)` into the authoritative `FP16` KV cache, a single vectorized kernel `gl_pack_kv_mxfp8_from_fp16_sm120` backfills `[ (shadow_valid_pos.min(pos0) & !31) .. pos0 + m )` (automatically covering both newly prefilled tokens AND any `[shadow_valid_pos .. pos0)` tokens generated by `M=1` / tree decode between turns!) into:
       - **`K_mxfp8`**: per token & KV head (`2` heads × `128` dims): `128 B` `E4M3` + `4 B` packed `uint32_t` (`4 × UE8M0` per-32-channel scales);
       - **`Vt_mxfp8`**: transposed in `32`-token blocks `[blk32, n_kv=2, d=128, tok32=32]` `E4M3` + `Vs_ue8` `[blk32, n_kv=2, d=128]` (`1` `UE8M0` scale per `(32_tokens, channel)`), taking `< 15 µs/layer` (`< 6 ms` total across `32K`).
2. **`gl_attn_prefill_mxfp8_sm120` (`256` threads, `2 CTAs/SM`, `~20 KiB` SMEM, `0` `s_q_hi` SMEM spill!):**
   - Each CTA covers `8` tokens × `16` GQA query heads = `128` queries (`2` query rows per `4`-lane group per warp), launching **`blockIdx.x` in descending order (`num_q_blocks - 1 - blockIdx.x`)** so longest causal rows start first (eliminating tail-wave imbalance!).
   - Quantizes `Q` (`128` dims) once in registers to `MXFP8`: **`uint32_t q_fp8[2][4][2]` (`16` registers total for ALL `128` dims — ZERO `s_q_hi` SMEM spill and ZERO SMEM bank conflicts!)** + `uint32_t q_ue8[2]` (`4` `UE8M0` bytes per query row, with `q_sc = kq_scale * LOG2E` folded either pre-quant or post-MMA in `FP32` — keep `q_sc` post-MMA in `FP32` just like Round 4 Task 3 so `Q` uses the full `E4M3` dynamic range `[0..448]`!).
   - 2-stage `cp.async.cg` pipeline loads `32` keys of `K_mxfp8` (`4 KiB` + `128 B` scales) and `Vt_mxfp8` (`4 KiB` + `128 B` scales) per stage (**`16.5 KiB` total SMEM across 2 stages — down from `47.1 KiB`, freeing L1 cache and guaranteeing `2 CTAs/SM`!**).
   - **`Q @ K^T`:** `4` `k=32` steps × `4` `n=8` tiles = `16` `qsc_mma_mxfp8_m16n8k32_sm120` calls/warp (half the `32` `HMMA`s of `FP16` FA2, at `229.2 TFLOPS`!), followed by `s *= q_sc` and `FP32` online `exp2f` softmax.
   - **`P @ V`:** Pack `32` softmax weights `P in [0, 1]` per query row into `E4M3` with fixed scale `256.0f` (`p_e4m3 = cvt_e4m3(p * 256.0f)`, `p_ue8 = 127 - 8 = 119` so `e4m3 * 2^-8` represents `P` directly in hardware `UE8M0` with **ZERO epilogue rescaling needed**!! Check that: `max(E4M3) = 448`, `448 * 2^-8 = 1.75 >= 1.0`, smallest normal `2^-6 * 2^-8 = 2^-14`, subnormal `2^-9 * 2^-8 = 2^-17` — exact `[0, 1]` coverage with hardware `UE8M0 = 119`!), then run `16` `d=8` tiles × `1` `k=32` step = `16` `qsc_mma_mxfp8_m16n8k32_sm120` calls/warp against `Vt_mxfp8` + `Vs_ue8`!
   - Epilogue multiplies by `sigmoid(gate)` (reading `BF16` `gate` when `bf16_io` is set) and writes `BF16` `out_bf16`.

---

## 5. Verification Gates

1. **`0` `ptxas` spills across all `.cu` files on `sm_121a`** & clean 3-arch `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --workspace`.
2. **Unit & CPU-oracle parity (`glimmer_prefill_overtake_parity`):**
   - L2 Group-M swizzled 1-barrier 3-stage `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120` is **bit-identical (`0.0` max diff)** to the previous `128×128` `W4A4` kernel across non-multiple and multi-wave `(M, N, K)` shapes.
   - `gl_attn_prefill_mxfp8_sm120` + `gl_pack_vt_mxfp8_sm120` matches `FP16` `gl_attn_prefill_tc` within `< 1.5e-2` max-abs (`cosine > 0.9998`) across both `pos0 == 0` and unaligned `pos0 = 37` prefix-cache continuation chunks, SWA wrap (`pos > n_swa`), and `PrefixSlot` save/restore!
   - Full `W4A4` + `BF16` + `MXFP8-FA3` prefill preserves top-1 argmax and `PrefixSlot` equivalence on toy and real 30B checkpoints (including multimodal `eval_logits_mm`).
3. **Live `sparky1` (`GB10`) 30B `nsys` & Benchmark Overtake Gate:**
   - Controlled A/B of each sub-lever (`LUNATIC_NO_L2_SWIZZLE=1`, `LUNATIC_NO_W4A4_ATTN_PREFILL=1`, `LUNATIC_NO_MXFP8_FA3=1`), `32K` `nsys` kernel verification, `512..131,072` (& `256K`) cold prefill sweep, `--decode-at-ctx 32768,131072`, `--niah 32768` & `--niah 131072` (`PASS`), `--pp 32768 --prefix-test` (`16/16`), `24/24` `scripts/glimmer_quality.py`, and live multimodal OCR/vision smoke check.
