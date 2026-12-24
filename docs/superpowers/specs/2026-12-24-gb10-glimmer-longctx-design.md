# Muse Glimmer 1.5 30B on NVIDIA DGX Spark (`GB10`, `sm_121a`) — Round 4: Long-Context (`32K`–`1M`) Prefill & Decode Acceleration — Design

**Date:** 2026-12-24  
**Target Hardware:** NVIDIA DGX Spark (`sparky1`, `P4242` · `NVIDIA GB10`, `sm_121a`, `48` SMs, `121.69 GiB` unified LPDDR5x @ `233.5 GB/s` measured 48-SM streaming read, CUDA `13.0`) + discrete CUDA GPUs (`sm_120a`, `sm_86`)  
**Builds On:** branch `2026-12-22-gb10-glimmer-nvfp4` @ `08f71d6`

---

## 1. Intent & Why

While short-context decode on `GB10` already saturates `94–95%` of physical LPDDR5x bandwidth (`14.77 tok/s` plain `M = 1`, `104.5 tok/s` `DFlash-2` tree), an `nsys --cuda-graph-trace=node` hardware trace of `32K` long-context prefill + decode (`/tmp/glimmer_32k_nsys.sqlite`, `14.50 s` `32K` prefill = `2,260 tok/s`, dropping to `1,725 tok/s` / `76.0 s` at `128K`) exposed **four concrete long-context kernel bottlenecks** leaving `25–40%+` prefill throughput and `2–3×` long-context attention bandwidth on the table:

1. **Uncoalesced `256-byte`-strided warp loads in `gl_swiglu_quant_nvfp4_sm120` (`2.23 s` = `15.4%` of `32K` prefill!) + `654 MB/layer` `FP32` `ffn_gu` writes (`~1.5 s`):**
   - In `glimmer_ops.cu:2183`, each thread `tid` reads `g_row + tid * 64` and `u_row + tid * 64` — striding adjacent warp lanes by **`256 bytes`** (`32` separate cache lines per warp instruction across `272 GB` of `32K` reads = only `122 GB/s`, `52%` of bus speed).
   - In addition, prefill `ffn_gu` (`m >= 128`) writes `[4096, 39936]` in 32-bit `FP32` (`654.3 MB/layer`, `272 GB` at `32K`, `1.09 TB` at `128K`) even though `gl_swiglu_quant_nvfp4_sm120` immediately rounds `silu(gate) * up` to `BF16` before `NVFP4` block-16 quantization.
2. **2-pass `y4` read + `256-byte`-strided `h4 + tid * 16` re-read after store in `gl_postnorm_res_prenorm_nvfp4_sm120` (`0.62 s` at `32K`, `glimmer_ops.cu:2303–2341`):**
   - Reads `sub_in` (`109 MB`) twice, writes updated `h` (`109 MB`), and re-reads `h4 + tid * 16` strided by `256` bytes per lane with only `104` of `128` threads active.
3. **`8`-Token (`128`-Query) Tile Width in `gl_attn_prefill_tc` (`2.11 s` at `32K` -> `~26 s` / `36%` of `128K` prefill!) + Single-Buffered `gl_attn_prefill_q8_tc`:**
   - `gl_attn_prefill_tc` (`glimmer_ops.cu:1428`) sets `toks_per_cta = 128 / 16 = 8`, launching `512` CTAs per KV head on a `4,096`-token chunk and streaming the entire Global KV cache **`512` separate times per Global layer** (`17.2 GB/layer` at `32K`, `68.7 GB/layer` at `128K`). Widening to **`16` tokens/CTA (`256` queries, `512` threads)** halves Global KV sweeps (`512 -> 256`, `-50%` KV traffic!).
   - `gl_attn_prefill_q8_tc` (`--kv-q8` `1M`-context path) still uses an unpipelined blocking loop without `cp.async`.
4. **Unpipelined Blocking Global KV Loads in Long-Context Decode & Tree Verify (`gl_attn_gqa16_tc_part` & `gl_attn_gqa16_tc_part_m16`, `~60 GB/s` = `26%` of bus speed!):**
   - At `32K` (`436 MB` Global KV), `M = 1` decode attention costs `7.3 ms/tok` (`14.77 -> 12.11 tok/s` at `128K` where it reaches `~29 ms/tok`, and `~230 ms/tok` at real `1M` history!) and `M = 32` tree verify costs `10.6 ms/round` at `32K` (`~42 ms/round` at `128K`), because both kernels synchronously load `FP16` KV into registers, unpack `FP16 -> F32`, repack `F32 -> BF16`, store to single-buffered SMEM, and stall on `__syncthreads()` every 32 keys.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Warp-Coalesced `gl_swiglu_quant_nvfp4_sm120` & `gl_postnorm_res_prenorm_nvfp4_sm120` + Prefill `BF16` `ffn_gu` Mode (`crates/cuda/cu/{glimmer_ops.cu, qsc_gemm_imma.cu}`, `crates/cuda/src/glimmer.rs`):**
   - Rewrite `gl_swiglu_quant_nvfp4_sm120` (`H_ff = 19968 = 312 * 64`) and `gl_postnorm_res_prenorm_nvfp4_sm120` (`H = 6656 = 104 * 64`) so all global memory reads (`g_row`, `u_row`, `y_row`, `h_row`) and writes (`h_row`) are **100% warp-coalesced `float4` / `uint4` (`16 B` adjacent-lane transactions)**, caching `h` in registers (`0` global re-read after store in `gl_postnorm_res_prenorm_nvfp4_sm120`!) and transposing `64`-element blocks in shared memory (`39 KiB` / `13 KiB` SMEM) before `gl_quant64_bf16reg_to_nvfp4_sm120` (`100%` bit-identical output to existing `FP32` kernels!).
   - Add coalesced `uint2` (`bf16x4`) SMEM output support for `base_mode == 0 && split_k == 1` in `qsc_rep_write_tile_epilogue` (`qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120`) and a `BF16`-input mode (`tap_or_flags & 2`) in `gl_swiglu_quant_nvfp4_sm120` for prefill chunks `m >= 128` on `Sm::Sm121a` (`!LUNATIC_NO_BF16_FFN_GU`), halving `ffn_gu` write + SwiGLU read traffic (`654 MB -> 327 MB/layer`, `-272 GB` at `32K`, `-1.09 TB` at `128K`), enabled by default if `--niah 32768`, `--niah 131072`, `--prefix-test` (`16/16`), and `glimmer_quality.py` (`24/24`) all pass!
2. **`16`-Token (`256`-Query, `512`-Thread) `gl_attn_prefill_tc_q256` for Global NoPE Prefill + 2-Stage `cp.async` `gl_attn_prefill_q8_tc` (`crates/cuda/cu/glimmer_ops.cu`, `crates/cuda/src/{glimmer.rs, runtime.rs}`):**
   - Add `gl_attn_prefill_tc_q256` (`block = [512, 1, 1]`, `16` warps = `256` queries = `16` tokens × `16` Q-heads/KV-head, `2`-stage `cp.async.cg` `FP16` KV `[2][32][136]` `34.8 KiB` + `s_q_hi[256][24 u32]` `24.6 KiB` = **`59.4 KiB` total SMEM**, registered in `runtime.rs` `needs_100k_smem`, `0` `ptxas` spills on `sm_121a`).
   - Dispatch `gl_attn_prefill_tc_q256` on Global NoPE layers (`!lw.is_swa`) when `m >= 64` and `known_pos0 + m >= 2048` (`LUNATIC_NO_FA2_Q256=1` opt-out), cutting Global KV reads per `4K` chunk in half (`512 -> 256` sweeps) while keeping `8`-token `2 CTAs/SM` `gl_attn_prefill_tc` on short `SWA-2048` windows.
   - Upgrade `gl_attn_prefill_q8_tc` (`--kv-q8`) to 2-stage `cp.async` KV prefetching (`sm_q8[2][32][34 u32]` K+V).
3. **2-Stage `cp.async.cg` Direct-`FP16` (`HMMA.16816.F16`) Decode & Tree-Verify Attention (`gl_attn_gqa16_tc_part` & `gl_attn_gqa16_tc_part_m16`, `crates/cuda/cu/glimmer_ops.cu`, `crates/cuda/src/glimmer.rs`):**
   - On the uncompressed `!kv_q8` (`FP16` KV) path of `gl_attn_gqa16_tc_part` (`M = 1..8`) and `gl_attn_gqa16_tc_part_m16` (`M = 9..64`):
     - Pre-pack `Q` (pre-multiplied by `kq_scale * LOG2E`, matching `gl_attn_prefill_tc`!) into **`FP16` (`__half2`)** once at CTA startup instead of `BF16`, eliminating the per-element `s[nt][c] *= q_sc` multiply inside the hot K-loop AND allowing `HMMA.16816.F32.F16` (`gl_mma_f16_m16n8k16`) to consume raw `FP16` KV cache bytes directly without `FP16 -> F32 -> BF16` register conversion!
     - Double-buffer `sm_kv` (`k[2][32][68 u32]` + `v[2][32][68 u32]` = **`34.8 KiB` SMEM**, plus `s_q_all[256][64 u32]`? Wait: `s_q_all` in `FP16` is `[256][64 u32]` = `65.5 KiB` -> `34.8 + 65.5 = 100.35 KiB > 99 KiB`! Keeping `qf_lo[3][4]` (`48` dims) in registers and `s_q_hi[256][40 u32]` (`40.96 KiB`) in SMEM brings total SMEM to **`34.8 + 41.0 + 0.1 = 75.9 KiB` <= `83 KiB`** — **smaller SMEM than Round 2's `82,988 B` with `0` spills!!**), overlapping `cp.async.cg` `16 B` Global KV loads of tile `k0 + 32` with `HMMA.16816.F16` Tensor-Core compute on tile `k0`!
   - Also scale `select_decode_split_k` on Global layers at long context (`pos >= 16384`, `!is_swa`) to `48` (`2 × 48 = 96` CTAs = `2` full waves on 48-SM GB10 when each CTA has `>= 16` KV tiles, keeping `24` at short context so `--gpu-parity` at `pos = 0..64` stays `16/16`, `32/32`, `64/64` bit-identical!).

### Non-Goals
- Lossy `FP8` Global KV cache (`--kv-fp8`), Metal/Vulkan shaders, or discrete `Sm::Sm120a` GEMM threshold changes.

### Anti-Goals
- Any `ptxas` stack frame or register spills (`0 / all` entry points required on `-arch=sm_121a`).
- Breaking `--gpu-parity` (`max_abs < 1e-3` prefill-vs-decode, `16/16`, `32/32`, `64/64` verify argmax), `--niah 32768` / `--niah 131072`, `--prefix-test` (`16/16`), or `24/24` `scripts/glimmer_quality.py`.
- Exceeding `sm_121a` / `sm_120a` / `sm_86` static shared-memory hardware limits (`<= 99 KiB` on `sm_120a`/`sm_121a`/`sm_86` with `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` / static `<= 48 KiB` or runtime opt-in; note static SMEM per kernel must compile and load cleanly across all 3 target archs `sm_120a, sm_86, sm_121a` — remember `sm_86` static SMEM ceiling is **`48 KiB`** while dynamic extern `__shared__` + `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` supports up to `99 KiB` on `sm_86`/`sm_120a`/`sm_121a`!).

---

## 3. Constraints & `sm_86` / `sm_121a` Shared-Memory Rule

- **Critical Multi-Arch Shared-Memory Constraint (`sm_86` + `sm_120a` + `sm_121a`):**
  - On `sm_86` (`CUDA_ARCHS=sm_120a,sm_86,sm_121a`), `ptxas` rejects **static** `__shared__` allocations `> 49,152` bytes (`48 KiB`) unless guarded by `#if LF_ARCH >= 1200` or allocated via `extern __shared__` + `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes)`!
  - Therefore, any kernel using `> 48 KiB` SMEM (`gl_attn_prefill_tc_q256` at `~59.4 KiB`, double-buffered `gl_attn_gqa16_tc_part_m16` at `~76 KiB`) MUST either guard the `> 48 KiB` body with `#if LF_ARCH >= 1200` (with a `<= 48 KiB` `#else` fallback on `sm_86`, matching how `gl_attn_gqa16_tc_part_m16` or `W4A4` kernels work) OR use dynamic `extern __shared__` with `cuFuncSetAttribute`, verified by `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` AND a multi-arch `nvcc -arch=sm_86` + `-arch=sm_121a` cubin build!
- `0` `ptxas` stack/register spills on `-arch=sm_121a` across all `.cu` files.
- Every optimization pinned by before/after measurements on `sparky1` at `2K`, `8K`, `32K`, `128K` (and real long-context decode at `32K` & `128K` — not just `68`-token decode inside a large `--ctx`!).

---

## 4. Approaches Considered

1. **Selected — Approach 1: Lossless `FP16`-KV Pipeline (Coalesced SwiGLU/PostNorm + Optional `BF16` `ffn_gu` + `16`-Token `256`-Query FA2 Prefill + 2-Stage `cp.async` Direct-`FP16` Decode/Verify Attention)**
   - Eliminates `256-byte`-strided uncoalesced DRAM reads and `272 GB`–`1.09 TB` of `FP32` FFN scratch traffic, halves Global KV prefill sweeps (`8 -> 16` tokens/CTA), and lifts long-context decode/verify KV read bandwidth `~3×` via `cp.async` direct-`FP16` Tensor-Core MMA — all without changing KV storage format or losing a single point on quality/NIAH.
2. **Rejected for Now — Approach 2: `--kv-fp8` Lossy Global KV Quantization**
   - Adds format/CLI surface and numerical drift before fixing `2–3×` pure kernel/coalescing waste in the lossless `FP16` path.

---

## 5. Detailed Design

### 5.1 Warp-Coalesced `gl_swiglu_quant_nvfp4_sm120`, `gl_postnorm_res_prenorm_nvfp4_sm120` & Prefill `BF16` `ffn_gu`

1. **Coalesced `gl_swiglu_quant_nvfp4_sm120` (`block = [256, 1, 1]` or `[320, 1, 1]`, `1` row per CTA):**
   - Support both `FP32` input (`(a.tap_or_flags & 2) == 0`) and `BF16` input (`(a.tap_or_flags & 2) != 0`, reading `uint4` = `8` `bf16`s per thread).
   - Stage one row's BF16-rounded SwiGLU activations into shared memory `uint32_t s_bf2[10240]` (`20,480` `bf16`s = **`40 KiB` SMEM** <= `48 KiB` on all archs, padded per 64-elem block `[312][33]` = `41,184 B` for zero bank conflicts!) using **100% warp-coalesced global loads** (`for (int c4 = tid; c4 < dim / 4; c4 += bdim)` reading contiguous `float4` or `uint2` across adjacent lanes `0..31`!), computing per-thread `amax` during the coalesced load, reducing `outer` across warps, `__syncthreads()`, and then having thread `ks = tid` (`0..312`) quantize its conflict-free `s_bf2[ks][0..32]` row into `x_fp4` + `x_sf` via `gl_quant64_bf16reg_to_nvfp4_sm120`!
   - On `FP32` input, output is **bit-for-bit identical** (`max_diff == 0`) to the old strided kernel while eliminating `32`-way cache-line thrashing!
   - For prefill chunks `m >= 128` on `Sm::Sm121a` (`!env_flag("LUNATIC_NO_BF16_FFN_GU")`): add coalesced `base_mode == 0 && split_k == 1` `uint2` (`bf16x4`) output to `qsc_rep_write_tile_epilogue` (`qsc_gemm_imma.cu:7559`), write `BF16` into `d_ffn_gu`, and pass `tap_or_flags |= 2` to `gl_swiglu_quant_nvfp4_sm120` (cutting `ffn_gu` write + SwiGLU read from `1.31 GB/layer` to `654 MB/layer`).
2. **Coalesced Single-Read `gl_postnorm_res_prenorm_nvfp4_sm120` (`block = [256, 1, 1]`, `dim = 6656` -> `1,664` `float4`s = `7` `float4`s/thread!):**
   - With `block = [256, 1, 1]`, `6,656 / 4 = 1,664` `float4`s = at most **`7` `float4`s (`28` floats) per thread**!
   - Each thread loads `ry[0..7]` (`__ldg(y4 + tid + k * 256)`) and `rh[0..7]` (`__ldg(h4 + tid + k * 256)`) **once, 100% warp-coalesced**, computes `sc_y`, updates `rh[k]` in registers and writes `h4[tid + k * 256]` **coalesced**, computes `sc_h` in registers (**zero global re-read of `y4` or `h4`!**), writes `BF16`-packed pre-normed values to conflict-free `uint32_t s_bf2[104][33]` (`13.7 KiB` SMEM), `__syncthreads()`, and threads `0..104` emit `x_fp4` + `x_sf`! (`100%` bit-exact with old kernel, `0` uncoalesced loads, `0` redundant DRAM passes!)

### 5.2 `16`-Token (`256`-Query) `gl_attn_prefill_tc_q256` & 2-Stage `gl_attn_prefill_q8_tc`

1. **`gl_attn_prefill_tc_q256` (`#if LF_ARCH >= 1200`, `block = [512, 1, 1]`, `grid = [ceil(M / 16), n_kv, 1]`):**
   - `16` warps = `256` queries (`16` query tokens × `16` Q-heads per KV head).
   - Shared memory: `SharedFa2Fp16` (`k[2][32][136]` + `v[2][32][136]` `FP16` = `34,816 B`) + `s_q_hi[256][24 u32]` (`24,576 B`, holding `ks = 5..8` while `qf_lo[5][4]` holds `ks = 0..5` in registers) = **`59,392 B` (`58.0 KiB`)**, registered in `runtime.rs` `needs_100k_smem`.
   - Reuses every `cp.async.cg`-staged `32`-key `FP16` K/V tile across `16` query tokens (`256` queries) instead of `8`, cutting Global KV reads across a `4,096`-token chunk from `512` sweeps to **`256` sweeps (`-50%` Global KV bandwidth)**!
   - Dispatched in `GlimmerCuda::launch_trunk_body_ex` on `!lw.is_swa && !layer_kv_q8 && self.kernels.sm.cc_num() >= 120 && m >= 64 && (known_pos0 + m >= 2048) && !env_flag("LUNATIC_NO_FA2_Q256")`.
2. **2-Stage `cp.async` in `gl_attn_prefill_q8_tc` (`--kv-q8`):**
   - Double-buffer `Q8_0` KV shared tiles (`k_q8[2][32][36 u32]` + `v_q8[2][32][36 u32]` = `18.4 KiB` SMEM <= `48 KiB` across all archs!) using `gl_cp_async16_pred`, overlapping `Q8_0` global KV fetches with `Q8 -> F16` unpack + `HMMA.16816.F16`.

### 5.3 2-Stage `cp.async.cg` Direct-`FP16` (`HMMA.16816.F16`) Decode & Tree-Verify Attention

1. **Direct-`FP16` `cp.async` Path in `gl_attn_gqa16_tc_part` (`M <= 8`) & `gl_attn_gqa16_tc_part_m16` (`M = 9..64`, `#if LF_ARCH >= 1200`):**
   - When `!kv_q8`:
     - Pack `Q * (kq_scale * LOG2E)` into `FP16` (`gl_pack_half2`) once at CTA startup (holding `qf_lo[3][4]` in registers and `s_q_hi[256][40 u32]` = `40.96 KiB` in SMEM for `_m16`, or all `qf[8][4]` in registers for `_part`!).
     - Double-buffer `FP16` KV in SMEM (`k[2][32][68 u32]` + `v[2][32][68 u32]` = **`34.8 KiB`** -> total SMEM `34.8 KiB` for `_part` [fits `2 CTAs/SM` across all archs!] and `75.9 KiB` for `_m16` on `LF_ARCH >= 1200` [down from `83.0 KiB`!]).
     - Load `K` and `V` directly from global `FP16` KV cache into SMEM via `gl_cp_async16_pred` (`16 B` = `8` `fp16`s per thread, `0` register unpack/repack!), prefetching tile `k0 + 32` into `st ^ 1` while running `gl_mma_f16_m16n8k16` on `st`!
2. **Context-Depth-Aware `M = 1` Global Split-K & `M = 2..8` Wave Fill (`select_decode_split_k`) *(Builder call)*:**
   - Raise `!is_swa && !wide_q256` (`M = 2..8`, `gx == 1`) Global Split-K on `< 128`-SM GPUs from `8` (`16` CTAs, leaving 32 of 48 SMs idle!) to `(sm_count / nkv).clamp(16, GLIMMER_MAX_SPLIT_K)` (`24` = `48` CTAs, matching `M = 1` and `wide_q256` with zero extra CUDA Graph slots).
   - Keep `wide_q256` (`M = 9..64`, `gl_attn_gqa16_tc_part_m16`, hardware-capped at `1 CTA/SM` and already launching `2 × 2 × 24 = 96` CTAs = `2` full waves at `M = 32`) at `split_k = 24` across all `pos0` so `M = 32/64` tree verify avoids `+327..654 MB/round` of extra `part_o` scratch traffic.
   - For **`M == 1` only** (`gl_attn_gqa16_tc_part`, `34.8 KiB` SMEM -> **`2 CTAs/SM` co-residency!**): when `sm == Sm::Sm121a && pos0 >= 16384`, double Global Split-K from `24` (`48` CTAs = `1 CTA/SM`) to **`48` (`96` CTAs = `2 CTAs/SM`)** using dedicated `graph_m1_{argmax,logits}_long` CUDA Graph slots (keeping `pos0 < 16384` — including `--gpu-parity` — bit-identical to `wide_q256`, and pinning `48` vs `24` by live `128K` plain-`M=1` A/B on `sparky1`).

### 5.4 Honest Long-Context Decode Benchmarking (`perf_glimmer`)

- Add `--decode-at-ctx <N>` (or report **both** cold prefill `tok/s`, plain `M = 1` decode `tok/s` **after** `N` real non-repetitive tokens, and non-repetitive LRU/code `DFlash-2` tree decode `tok/s` **appended at position `N`**!) in `perf_glimmer` so `32K` and `128K` speculative decode `tok/s` measure real `DFlash-2` tree + attention throughput at `pos = 32K / 128K` rather than repetitive prompt-lookup bursts!
