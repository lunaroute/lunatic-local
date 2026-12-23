# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Physical-Ceiling Round 2 (`8`-Warp SMEM `W4A4`, Coalesced `M <= 64` Verify, `64`-Node `uint64_t` Tree, Slim `DFlash-2`, `M = 33..255` TTFT & `.qsc` `M = 32` Swap-AB) on NVIDIA DGX Spark (`GB10`, `sm_121a`) — Design

**Date:** 2026-12-23  
**Target Hardware:** NVIDIA DGX Spark (`sparky1`, `P4242` · `NVIDIA GB10`, `sm_121a`, `48` SMs, `20` ARM64 cores, `121.69 GiB` unified LPDDR5x @ `233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read, CUDA `13.0`) + discrete CUDA GPUs (`sm_120a`, `sm_86`)  
**Builds On:** [`2026-12-22-gb10-glimmer-nvfp4-design.md`](./2026-12-22-gb10-glimmer-nvfp4-design.md) (`2026-12-22-gb10-glimmer-nvfp4` branch, commit `3a63231`)

---

## 1. Intent & Why

Round 1 brought Muse Glimmer 1.5 30B on `GB10` to `94.4–95.5%` of physical LPDDR5x bandwidth on plain `M = 1` (`14.77 tok/s` `NVFP4`, `8.10 tok/s` `Q8_0`) and `93.4–96.5 tok/s` LRU / `129.9 tok/s` JSON with a zero-sync `32`-node `DFlash-2` tree. However, live `GLIMMER_PROFILE=1` and `PP16..PP4096` profiling on `sparky1` exposed **four concrete hardware gaps** between our Round-1 speculative engine and GB10's physical silicon ceiling:

1. **`+5.70 ms/round` kernel waste in `verify(M = 32)` (`75.26 ms` vs `69.56 ms` at `M = 16`, physical weight floor `67.7 ms`):**
   - Both `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` (`a.m <= 16`) and `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (`m_tile <= 16`) disable their shared-memory coalesced `float4` epilogue when `M > 16`, issuing `> 380 MB/round` of strided 4-byte scalar scatter writes across `32` rows (`157` GEMMs/round).
   - `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` (`73%` of target + drafter FLOPs) uses only 2 warps (`BN = 32`), lacks `q_nxt` double-buffered weight prefetching, and re-reads `x_fp4` + `x_sf` `1,248×` per FFN layer (`13.8 GB/round` thrashing GB10's 24 MB L2 cache against LPDDR5x weight reads).
   - `w_output` (`[202048, 6656]`) writes `25.9 MB` (`51.7 MB` at `M = 64`) of F32 logits to LPDDR5x and re-reads them in `gl_logit_softcap_argmax` even though `softcap * tanh(z * logit_scale / softcap)` is strictly monotonic increasing on greedy argmax.
2. **Untapped `M ≈ 180` Arithmetic Ridge Point on `GB10` (`32` → `64`-Node Tree & `64`-Token `BurstEdit`):**
   - Unlike discrete GDDR7 (`1.79 TB/s`, ridge point `M ≈ 60`), GB10 (`150+ TFLOPS FP4` / `233.5 GB/s`, ridge point `M ≈ 180`) remains **memory-bandwidth bound at `M = 64`**. Once `W4A4` and `W4A16` stage `X` in SMEM with coalesced `float4` epilogues, verifying **`64` tree nodes** (`uint64_t` ancestor bitmasks, `63` candidate proposals vs `31`) and **`64`-token `BurstEdit` blocks** rides the same single `14.91 GB` LPDDR5x weight sweep while lifting `tok/rnd`.
3. **`~3.5 ms/round` Drafter Overhead in `DFlash-2` (`propose = 10.19 ms` + `commit = 1.01 ms` = `11.20 ms` vs `7.7 ms` weight floor):**
   - Meta's `NVFP4-assistant` leaves `11` conv/selector helper matrices (`10 × [1664, 6656]` + `[256, 6656]` = `224.9 MB` BF16) unquantized (`13.5%` of drafter bytes!), projects the `102,400`-row draft shortlist in `W4A16` `HMMA` instead of `W4A4` `OMMA.SF`, and runs separate norm + `NVFP4` activation-quant launches on side-0 dynamic convs.
4. **Short-Prompt `M = 33..255` TTFT Cliff (`PP32 = 76.9 ms` vs `68`-tok `110.7 ms`) & `.qsc` `16`-Node Tree Ceiling:**
   - `qsc_cuda.rs` gates `W4A16` at `m <= 32` and `MXFP8` at `m >= 256`, dropping `33 <= M <= 255` onto slow `Q8_1_16` `128×128` `IMMA` across all 52 layers.
   - Non-`NVFP4` `.qsc` GGUFs (`INT4-Q4_K`, `UD-IQ4_XS`, `UD-IQ2_M`, `Q8_0`) lack a `BM = 32` Swap-AB `IMMA` kernel (`qsc_gemm_imma32_*_m32_tc`), keeping them on `16`-node tree instead of `32`-node tree.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **8-Warp (`BN = 128`) SMEM-Staged + Pipelined `W4A4` (`M <= 64`), Coalesced `float4` `M <= 64` `W4A4`/`W4A16` Epilogues & Fused `w_output` Greedy Argmax (`crates/cuda/cu/qsc_gemm_imma.cu`, `crates/cuda/src/{qsc_cuda.rs, glimmer.rs}`):**
   - Replace/augment small-M `W4A4` (`1 <= M <= 64`) with an 8-warp (`256`-thread, `BN = 128` rows/CTA) kernel staging `[M_TILE, 64]` `x_fp4` + `x_sf` in double-buffered shared memory (`4×` less L2 `X` traffic!), prefetching `q_nxt` / `sfa_nxt` across `K=64` iterations, and writing **coalesced `float4`** outputs via SMEM transpose across the entire `1 <= M <= 64` range (`16`-row chunked SMEM epilogue reusing the `s_x` allocation at `0` extra SMEM!).
   - Extend `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` to use `grid.y = ceil(m / 32)` across `1 <= M <= 127` and chunk its coalesced `float4` SMEM epilogue in `16`-row passes (`r0 = 0, 16`) so `m_tile = 17..32` (`M = 32` and `M = 64` verify + `M = 33..127` short-prompt prefill!) never hits the uncoalesced scalar scatter fallback.
   - Fuse per-CTA greedy argmax (`(max_val, min_idx)` per `(m_row, cta_n128)`) into a `w_output` greedy head path (or 2-stage `part_vals`/`part_idxs` reduction without materializing/re-reading `[M, 202048]` F32 `d_logits` on greedy `NVFP4` verify/decode, exploiting strict monotonicity of `softcap * tanh(z * logit_scale / softcap)` for `logit_scale > 0, softcap > 0`).
2. **Zero-Sync `64`-Node `uint64_t` GPU Best-First Tree & `64`-Token `BurstEdit` (`crates/cuda/cu/{glimmer_ops.cu, dflash_ops.cu}`, `crates/cuda/src/{glimmer.rs, glimmer_dflash2.rs}`):**
   - Raise `GLIMMER_MAX_VERIFY_M` and `GLIMMER_MAX_BURST_M` from `32` to **`64`**.
   - Add `frame[2] == 2` (`64`-bit ancestor bitmasks stored at `((const uint64_t*)(frame + 4))[0..tree_m]`, `GLIMMER_FRAME_SLOT_BYTES = 1024`) alongside `frame[2] == 1` (`32`-bit masks), supporting `tree_m = 64` (`4` frontier slots/thread = `1,024` frontier edges in `gl_df2_selector_tree`, `gx = 4` `16`-token tiles in `gl_attn_gqa16_tc_part_m16`, `__popcll(mask64) - 1` logical RoPE depth in `gl_qk_norm_rope_kv`, `graph_verify64` + `propose64_tree_graph`, and physical slots `0..64` in `gl_commit_path` / `compact_tree_path`).
   - Support `LUNATIC_GLIMMER_TREE=0|16|32|64` (and optional `48` if beneficial), A/B benchmark `32` vs `48` vs `64` on live `sparky1`, and auto-select the fastest mode on `Sm::Sm121a` `NVFP4` that passes `64/64` `--gpu-parity` and `24/24` `scripts/glimmer_quality.py`.
3. **Slim & Fused `DFlash-2` Drafter (`crates/cuda/src/glimmer_dflash2.rs`, `crates/cuda/cu/glimmer_ops.cu`):**
   - Pack unquantized `BF16` drafter-only helper matrices (`blk.{l}.{attn,ffn}_conv_proj.weight` `[1664, 6656]` and `selector_hidden.weight` `[256, 6656]`, `224.9 MB` BF16 total) into **`Canonical::Q8` (`Q8_0`, `119.5 MB`)** at `GlimmerDFlash2Cuda::open` load time by default when the drafter trunk is quantized (`LUNATIC_DF2_BF16_CONV=1` keeps `BF16`), leaving target verifier weights 100% untouched.
   - Fuse `NVFP4` activation quantization directly into `gl_df2_dyn_conv2` (`gl_df2_dyn_conv2_nvfp4_sm120`) for `w_ffn_gu` and run the **draft-only** `Df2QscShortlist` `NVFP4` head via `W4A4` (`OMMA.SF.16864`, gated by `LUNATIC_DF2_HEAD_W4A16=1` opt-out, verified A/B on `sparky1` so net `tok/s` strictly improves!).
4. **Close the `M = 33..255` Short-Prompt Prefill Gap + `.qsc` `BM = 32` Swap-AB `32`-Node Tree & Round-1 Polish:**
   - Dispatch `NVFP4` `W4A16` (`grid.y = ceil(m / 32)`) for `1 <= M < 128` and `MXFP8` (`QMMA.SF.16832`) + `128×128` `W4A4` for `M >= 128` in `qsc_cuda.rs` (eliminating `need_q8` on `33..256` in `GlimmerCuda::launch_trunk_body_ex` and `GlimmerDFlash2Cuda::launch_commit_body`!).
   - Instantiate `qsc_gemm_imma32_coal_m_impl<FMT, 32>` (`_m32_tc`, `17 <= M <= 32`, `0` `ptxas` spills on `sm_121a`) in `qsc_gemm_imma.cu` / `qsc_cuda.rs` and benchmark `32`-node vs `16`-node tree on `.qsc` GGUFs (`INT4-Q4_K`, `UD-IQ4_XS`, `UD-IQ2_M`), enabling `32`-node tree on `Sm121a` `.qsc` where it wins!
   - Land the small Round-1 final-review polish items: skip duplicate `df2_w_output` when `w_output.is_q8p()` (`-1.34 GiB` on `Q8_0`), route `Q = 1` `/v1/decisions` & `/v1/systemone` on `CudaGraph::Glimmer` through `eval_logits_batch` so single-question decisions also preserve warm chat Global KV, and fix the two minor doc strings in `AGENTS.md` / `muse-glimmer-1.5-dgx-spark.md`.

### Non-Goals
- Multimodal vision (`mmproj` / `vision_tower`), multi-slot `--slots > 1` batching, or Metal/Vulkan shader edits.

### Anti-Goals
- Any `ptxas` stack frame or register spills on `-arch=sm_121a` (`0 / all` entry points required across `crates/cuda/cu/*.cu`).
- Any lossy modification to **target** `GlimmerCuda` verification math (`W4A16` on target attention & `w_output`, `W4A4` on QAT-trained target FFN, exact monotonic argmax tie-breaking by lowest token ID).
- Regressing discrete `sm_120a` (`RTX 5090` / `RTX PRO 6000`) or `sm_86` (`RTX 3090`).

---

## 3. Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` spills across all compiled `.cu` modules on `-arch=sm_121a`.
- `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` clean.
- `-- --test-threads=1` on all `sparky1` GPU test invocations.
- Every speculative optimization (`W4A4` draft shortlist head, `Q8_0` draft conv/selector, `64`-node vs `32`-node tree) must prove a **net wall-clock `tok/s` improvement** in 3-trial fresh-process A/B runs on `sparky1` while passing `16/16`, `32/32` & `64/64` `--gpu-parity` and `24/24` `scripts/glimmer_quality.py` (any sub-lever that regresses net `tok/s` due to lower `tok/rnd` is gated off by default and documented in the report).

---

## 4. Approaches Considered

1. **Selected — Approach 1: Full GB10 Physical-Ceiling Pass (8-Warp SMEM `W4A4` + Coalesced `M <= 64` + Fused `w_output` Argmax + `64`-Node `uint64_t` Tree + Slim `DFlash-2` + `M = 33..255` TTFT + `.qsc` `_m32_tc`)**
   - Attacks both sides of speculative throughput (`tok/s = (tok/rnd) / (t_prop + t_ver + t_com)`): drives `t_ver` + `t_prop` down toward the `~75 ms` physical LPDDR5x weight-streaming floor while simultaneously raising `tok/rnd` via `64`-node `NVFP4` trees, `64`-token `BurstEdit`, and `32`-node `.qsc` trees, plus closing the `33..255` TTFT hole.
2. **Rejected — Approach 2: `M <= 32` Kernel-Only Polish**
   - Fixes the `M = 32` scatter epilogue and `33..255` TTFT gap, but leaves GB10's massive `M ≈ 180` Tensor-Core headroom unused during `70 ms` target weight sweeps (`32` nodes instead of `64` nodes and `32`-token `BurstEdit` instead of `64`).

---

## 5. Detailed Design

### 5.1 8-Warp (`BN = 128`) SMEM-Staged `W4A4`, Coalesced `M <= 64` `W4A4`/`W4A16` & Fused `w_output` Greedy Argmax

1. **`qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120` (`grid = [ceil(N / 128), ceil(M / 32), split_k], block = [256, 1, 1]`):**
   - **Architecture-isolated retention *(Builder call)*:** Keep existing 2-warp `BN = 32` `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` for `>= 128`-SM discrete `Sm::Sm120a` at `M <= 16` (extending its SMEM `float4` epilogue to `M <= 32`), and dispatch `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120` on `Sm::Sm121a` (`sm_count < 128`) across `1 <= M < 128` (and on `Sm::Sm120a` for `17 <= M <= 32` if `gn128 >= sm_count / 2`).
   - `8` warps (`128` output rows/CTA = `4×` reuse of `X` per CTA vs the 2-warp `BN = 32` kernel).
   - Double-buffered shared memory `s_x_fp4[2][32][32]` (`uint2`, `2 × 8 KiB = 16 KiB`) + `s_x_sf[2][32][8]` (`uint32_t`, `2 × 2 KiB = 4 KiB`) = **`20 KiB` total SMEM** (fits 2 CTAs/SM = 512 threads/SM within `99 KiB` SMEM on `sm_121a`/`sm_120a` with `0` spills).
   - All `256` threads cooperatively load one `[m_tile <= 32, K = 64]` tile of `x_fp4` (`m_pad8 * 32` `uint2`s) + `x_sf` (`m_pad8 * 8` `uint32_t`s) into `s_x_fp4[st ^ 1]` while each warp prefetches its next `[16, 64]` repacked `NVFP4` weight tile (`q_nxt` `ld.global.cs.v4.u32` + `sfa_nxt`) and executes up to `4` `OMMA.SF.16864` (`m16n8k64`) instructions from `s_x_fp4[st]`.
   - **Zero-extra-SMEM Coalesced `float4` Epilogue (`m_tile = 1..=32`):** After the K-loop finishes (`__syncthreads()`), reinterpret `s_x_fp4` (`16 KiB`) as `float s_ep[16][132]` (`8.45 KiB`) and flush `m_tile` in **up to two 16-row passes** (`pass 0: rows 0..min(16, m_tile)`, `pass 1: rows 16..m_tile`), writing coalesced `float4` vectors (`16 B` aligned) across all `128` columns for every `M` (`1..=127`, including `M = 32` and `M = 64`)!
   - Wave-aware Split-K (`gn128 = ceil(rows / 128)`): reuses the same `2 * sm_count` wave-filling heuristic as `W4A16` (`ffn_gu` `rows = 39936 -> gn128 = 312`, `ffn_down` `rows = 6656 -> gn128 = 52 -> sk = 2 -> 104` CTAs on 48-SM GB10!).
2. **Coalesced `m_tile = 17..=32` Epilogue, `Sm::Sm121a`-Scoped `M = 128` Crossover & Shared `nvfp4_rep_needs_q8` Helper *(Builder call)*:**
   - Reinterpret `s_x_f16` (`2 * 32 * 36 * 4 B = 9,216 B`) after the K-loop as `float s_ep16[16][132]` (`8,448 B`, saving `8.4 KiB` of separate SMEM allocation!) and run two 16-row `float4` passes (`mb in 0..2`, then `mb in 2..4` when `m_tile > 16`) whenever `base_mode == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= a.n`.
   - Scope the `M = 33..255` crossover strictly by `Sm` via a single shared helper `QscLinear::nvfp4_rep_needs_q8(sm: Sm, m: usize) -> bool`:
     - On **`Sm::Sm121a`**: `W4A16` (`grid = [gn128, (m as u32).div_ceil(32), sk]`) handles `1 <= m < 128` and `MXFP8` + `128×128` `W4A4` handle `m >= 128`, so `nvfp4_rep_needs_q8(Sm::Sm121a, m) == false` for all `m`!
     - On **`Sm::Sm120a`** (discrete `>= 128` SMs): preserve existing `W4A16` `1 <= m <= 32` and `MXFP8` `m >= 256` crossovers untouched (`nvfp4_rep_needs_q8(Sm::Sm120a, m) == (33..256).contains(&m)`).
     - Both `GlimmerCuda::launch_trunk_body_ex` and `GlimmerDFlash2Cuda::launch_commit_body` call `QscLinear::nvfp4_rep_needs_q8` AND pass `0` (never stale `d_xn_q8.ptr()`) for `x_q8_ptr` / `x_ds_ptr` whenever `!need_q8`.
3. **Fused Two-Stage Greedy `w_output` Argmax Without `[M, 202048]` `d_logits` Write/Read (`glimmer_ops.cu`, `qsc_gemm_imma.cu`, `glimmer.rs`):**
   - Add `base_mode == 5` (or dedicated `qsc_gemm_nvfp4_w4a16_argmax_part_sm120` / fused `qsc_splitk_argmax_part_f32` when `sk > 1`) for greedy `NVFP4` `w_output` (`sk = 1` on 48-SM GB10 where `gn128 = 1,579 = 32.9` waves!):
     - Instead of writing `M × 202,048 × 4 B` (`51.7 MB` at `M = 64`) to `d_logits` and re-reading `51.7 MB` in `gl_logit_softcap_argmax`, each CTA `blockIdx.x in 0..gn128` (`128` vocab rows) reduces `(max_raw_dot * tsc, min_vocab_id)` across its `128` columns in shared memory for each row `m in 0..m_tile` and writes **1 `(float, uint32_t)` pair per `(m, blockIdx.x)`** into `d_arg_vals` / `d_arg_idxs` (`1,579 × 64 × 8 B = 808 KB` — **`64×` smaller than `d_logits`**, resident in L2!), followed by `1` tiny stage-2 reduction CTA per token (`gl_argmax_stage2`, `1,579` candidates -> `d_next_ids[m]`, lowest ID wins ties; `100%` bit-exact with `softcap * tanhf(raw * logit_scale / softcap)` because `logit_scale > 0, softcap > 0` is strictly monotonic!).

### 5.2 Zero-Sync `64`-Node `uint64_t` GPU Best-First Tree & `64`-Token `BurstEdit`

1. **64-Bit Ancestor Mask Frame ABI (`frame[2] == 2`):**
   - Widen `GLIMMER_MAX_VERIFY_M` and `GLIMMER_MAX_BURST_M` to `64`, and `GLIMMER_FRAME_SLOT_BYTES` to `1024` (`d_arg_vals` / `d_arg_idxs` sized for `burst_cap * max_head_parts` where `max_head_parts = 2048` covers `gn128 = 1,579`).
   - Keep `frame[2] == 1` (`32`-bit masks `frame[3 + tok]`, `tree_m <= 32`) intact; add `frame[2] == 2` (`64`-bit `uint64_t` masks at `((const uint64_t*)(frame + 4))[tok]` for `tok in 0..64`, `frame[0] = pos0`, `frame[1] = tree_m`, `frame[3] = 0` alignment pad so `frame + 4` is 8-byte aligned!).
   - In `gl_qk_norm_rope_kv`: `if (a.frame[2] == 2) rope_pos = a.frame[0] + (uint32_t)__popcll(((const uint64_t*)(a.frame + 4))[tok]) - 1u;`.
   - In `gl_attn_gqa16_tc_part_m16` & `gl_attn_gqa16_tc_part`: when `a.frame[2] == 2`, load `uint64_t q_mask = ((const uint64_t*)(a.frame + 4))[q_tok]` and test `((q_mask >> (uint32_t)rel) & 1ULL) != 0` for `0 <= rel < 64` (`gx = 4` `16`-token CTAs at `M = 64`!).
   - In `gl_df2_selector_tree`: support `tree_nodes <= 64` via `float frontier[4]` (`4` edges/thread × `256` threads = `1,024` frontier edges = `64` parents × `16` children, scalar registers `f0, f1, f2, f3` -> `0` stack spills!), writing `uint64_t anc_mask[64]` into `out_frame + 4` when `tree_nodes > 32` (`frame[2] = 2`) and `uint32_t` into `out_frame + 3` when `tree_nodes <= 32` (`frame[2] = 1`).
   - In `gl_commit_path` / `compact_tree_path` (`[u32; 64]` parents, `path` length `<= 16` since `DFlash-2` horizon is `1 + 15 = 16`, physical indices `0..64`): `gl_commit_path`'s 8-bit `lo4 | (hi4 << 4)` encoding from Round 1 ALREADY supports physical indices **`0..255`** (`64 <= 255`) with zero kernel changes!
   - Pre-capture `propose64_tree_graph` and `graph_verify64` alongside `16` and `32`, expose `LUNATIC_GLIMMER_TREE=0|16|32|48|64` (`48` uses `m = 48` launch for A/B testing), and verify `16/16`, `32/32`, and `64/64` in `perf_glimmer --gpu-parity`!
   - **Target-aware runtime `BurstEdit` block size (`runtime_burst_cap`) *(Builder call)*:** Separate `GLIMMER_MAX_BURST_M = 64` (scratch allocation capacity) from `self.runtime_burst_cap()`: default to **`64`** on `Sm::Sm121a` `NVFP4` (`TP = 1`), and keep **`32`** on `.qsc` quantizations (aligning with `_m32_tc` and `2 × 16` screened-argmax chunks) and discrete `Sm::Sm120a`/`Sm::Sm86` GPUs (overridable via `LUNATIC_GLIMMER_BURST_M=16..64`).

### 5.3 Slim & Fused `DFlash-2` Drafter (`glimmer_dflash2.rs`, `glimmer_ops.cu`)

1. **`Sm::Sm121a`-Scoped `Q8_0` Packing of Unquantized `BF16` Conv & Selector Helper Projections (`-105 MB/round`) *(Builder call)*:**
   - In `upload_small_proj_fast` (`crates/cuda/src/glimmer_dflash2.rs:231`): when `sm == Sm::Sm121a` (or `env_flag("LUNATIC_DF2_Q8_CONV")`), the drafter checkpoint's main projections (`fc.weight`) are quantized (`!matches!(fc_canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32)`), and `!env_flag("LUNATIC_DF2_BF16_CONV")`, pack `BF16` `attn_conv_proj.weight` (`[1664, 6656]`), `ffn_conv_proj.weight` (`[1664, 6656]`), and `selector_hidden.weight` (`[256, 6656]`) into **`Canonical::Q8` (`Q8_0`)** on load (`quant::pack_f32_to_q8_0_row`), cutting their per-round DRAM read on GB10 from `224.9 MB` -> `119.5 MB` and running them on `IMMA.16832` `qsc_gemm_imma32_q8_m16_tc` instead of `BF16` `HMMA` (while keeping discrete `Sm::Sm120a` on `BF16` by default)!
2. **Fused `gl_df2_dyn_conv2_nvfp4_sm120` & `Sm::Sm121a`-Scoped `W4A4` Shortlist Head (`-1.5 to -2.0 ms/round`) *(Builder call)*:**
   - Add `gl_df2_dyn_conv2_nvfp4_sm120` emitting `[block_m_pad8, H]` packed `NVFP4` (`x_fp4` + `x_sf` + `x_outer`) directly from the side-0 FFN dynamic conv (`fc0`) and (when `W4A4` shortlist head is active) final layer-4 side-1 output conv (`fc1`), eliminating separate `qsc_quant_x_nvfp4_sm120` kernel launches!
   - When `(kernels.sm == Sm::Sm121a || env_flag("LUNATIC_DF2_HEAD_W4A4")) && !env_flag("LUNATIC_DF2_HEAD_W4A16")` and `lm_head.nvfp4_rep_sm120`, dispatch `DFlash-2`'s `steps = 15` shortlist `lm_head` (`[102400, 6656]`) through our new 8-warp SMEM-staged `W4A4` (`OMMA.SF.16864`) kernel (testing A/B on `sparky1` to confirm `OMMA.SF` shortlist speed gain outweighs any draft top-16 accuracy delta; if `W4A16` yields higher net `tok/s`, keep `W4A16` default!).

### 5.4 `.qsc` `BM = 32` Swap-AB `IMMA` (`_m32_tc`) & Round-1 Final-Review Polish

1. **`qsc_gemm_imma32_*_m32_tc` (`17 <= M <= 32`) for Multi-Quant `.qsc` Checkpoints (`qsc_gemm_imma.cu`, `qsc_cuda.rs`):**
   - Instantiate `qsc_gemm_imma32_coal_m_impl<FMT, 32>` (with `LF_LB_SM121` ensuring `0` `ptxas` spills on `sm_121a`) across the canonical `.qsc` formats (`Q4K`, `Iq4Xs`, `Q8`, `Q5K`, `Q6K`, `Q2K`, `Q3K`, `Iq2Xxs`, `Iq2Xs`, `Iq2S`, `Iq3Xxs`, `Iq3S`, `Iq4Nl`, `Q4_0`, `Q5_0`, `Q5_1`, `Iq1S`, `Iq1M`) and dispatch it in `qsc_cuda.rs` for `17 <= m <= 32` (instead of padding `M = 32` up to `BM = 64` `64×128`).
   - Benchmark `LUNATIC_GLIMMER_TREE=32` vs `16` on `INT4-Q4_K`, `UD-IQ4_XS`, and `UD-IQ2_M` on `sparky1`, promoting `32`-node tree to default on `Sm::Sm121a` `.qsc` formats if it improves wall-clock `tok/s`!
2. **Round-1 Deferred Polish Items Included Cleanly:**
   - In `crates/cuda/src/glimmer.rs:604`, restrict single-GPU unpacked `df2_w_output` allocation to `w_output.is_q6kp()` (dropping `|| w_output.is_q8p()`, saving `1.34 GiB` UMA on `Q8_0`).
   - In `crates/serve/src/decisions.rs:1861`, route `eval_items.len() == 1` through `eng.eval_logits_batch(&shared_prefix_ids, &[&suffix_ids])` when `!shared_prefix_ids.is_empty() && !suffix_ids.is_empty()` and `eng` supports ephemeral Global KV stashing (`is_glimmer_cuda`), preserving warm chat Global KV even across `Q = 1` `/v1/decisions` and `/v1/systemone` calls.
   - Fix `.lunatic-glimmer-df2-v1` -> `.lunatic-glimmer-dflash2-v1` in `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` and update all benchmark tables in `muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, and `README.md` with Round-2 `sparky1` numbers.
