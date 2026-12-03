# Inkling 2 Mini `sm_120a` Siphon-Beating Optimization Design

## Goal

Surpass `siphon-engine` (`hxyulin/siphon-engine`) across all three RTX 5090 (`sm_120a`) Inkling 2 Mini benchmarks on the untouched `thinkingmachines/Inkling-2-Mini` checkpoint (`NVFP4` + `MXFP8` + `BF16` + bundled `mtp.safetensors` `bs=8` DSpark) without degrading perplexity (`PPL ~ 3.40`) or long-context recall (`512K` NIAH):

| Metric (RTX 5090 ~575W reference) | `lunatic-local v0.1.0` | `siphon` | Target |
| --- | ---: | ---: | ---: |
| Decode (`tg128`, DSpark `bs=8`) | `393.8 tok/s` | `~436 tok/s` | **`490–530+ tok/s`** |
| Short prefill (`pp4096`) | `11,565 tok/s` | `~15,167 tok/s` | **`18,500–22,000+ tok/s`** |
| Long prefill (`128K–134K`) | `6,070 tok/s` | `~13,159 tok/s` | **`15,400–17,000+ tok/s`** |

## Architecture & Four Optimization Pillars

### 1. Default Fast Precision Profile (`CudaPrecisionOpts`, Option A)

`lunatic-local serve`, `perf_inkling`, and `InklingCuda::open` default to the verified fast `FP8` profile, with `--bf16` (dense/MTP/unembed BF16) and `--kv-bf16` (global KV BF16) CLI overrides (`--kv-fp8` kept as a no-op alias for backwards compatibility):

- **`q_all_pack` (`24` layers / `48` visits):** Quantized at load time on GPU via `ink2_quant_bf16_to_e4m3_rowwise` (`E4M3` + one `F32` row scale `amax / 448`). Stored as a single `LinearWeight` supporting zero-copy contiguous row views (`LinearWeightRef`: `0..full_pack_rows` when `same_qkv_src`, or `0..q_only_pack_rows`, `+kv_pack_rows`, `+kv_pack_rows` when modulated).
- **`W_o` (`attn.wo_ud.weight`):** Kept in **`BF16`** by default (`cuBLAS`), avoiding post-sliding-window log-prob drift.
- **`unembed_w` & `MtpCuda` projections (`qkv`, `kv_ctx`, `o`, `gate_up`, `down`, `fold_weight`):** Quantized to row-wise `FP8 E4M3` by default (`INK_BF16=1` or `--bf16` restores strict BF16).
- **Global KV cache (`visits` on layers `5, 11, 17`):** Defaults to exact power-of-two `FP8 E4M3` (`16× K`, `32× V`, `cache_mode = 2`, `20 KiB/tok`), freeing ~1.4 GiB weight VRAM + 50% global KV VRAM at every context length.
- **Parity safety:** `CudaOpts` bundles `(load_mtp, fp8_dense_in, fp8_unembed, fp8_mtp, kv_fp8, fp8_prefill_attn_auto)` so `perf_inkling --verify-parity` constructs `plain` with identical precision settings (`load_mtp = false`), guaranteeing bit-exact `bs=8 == m=1` greedy parity.

### 2. Coalesced `W8A16` Decode GEMV/GEMM & `sm_120a` `QMMA.SF.16832` Prefill GEMM (`inkling2_mtp.cu`)

- **Decode / Verify (`M == 1` and `2 <= M <= 16`):**
  - Replace `ink2_w8a16_gemm_m16`'s strided 2-byte `uint16_t` weight loads (75% 32B sector waste) with:
    1. `ink2_w8a16_gemv_m1` (`M == 1`): 4 warps/CTA (`1` row/warp), `x` staged once in shared memory, 128-bit `uint4` (`16` `E4M3` weights/lane = `512B` contiguous/warp) loads + `ink2_e4m3x2_to_f16x2` (`cvt.rn.f16x2.e4m3x2`) + `F32` warp sum.
    2. `ink2_w8a16_gemm_m16` (`2 <= M <= 16`): `N_TILE = 16, K_TILE = 128`, `128` threads/CTA issuing coalesced 16-byte `cp.async.cg` loads (`8` threads × `16B` = `128B` cache line per row) into double-buffered shared memory `s_w[2][16][136]`, unpacked in registers via `ink2_e4m3x2_to_f16x2` into `HMMA.16816.F32`.
- **Prefill (`M >= 64` on `sm_120a`):**
  - Quantize `X [M, K]` once per call into existing scratch (`d_xq`, `d_xs`) via `ink2_mxfp8_quant_x` (`UE8M0` per 32 cols).
  - Run `ink2_fp8_tc_gemm_128x128` (`BM = 128, BN = 128, BK = 64`, `256` threads = `8` warps, double-buffered `cp.async`) using `ink2_mma_mxfp8_m16n8k32` (`1,015 TFLOP/s` on RTX 5090 vs `254 TFLOP/s` BF16) with exact `sfa = 0x7Fu` (`2^0 = 1.0`) and `sfb = x_scale`, applying `w_scales[n]` in the `F32` epilogue. Falls back cleanly on `M < 64` or `K % 64 != 0` to `ink2_w8a16_gemm_m64`.

### 3. Fully Graphed Speculative Round (`runner.rs`, `mtp.rs`, `inkling2_mtp.cu`)

- Combine `mtp.propose_device_body` + `verify_bs8_device_body` into a single `graph_spec_round` `GraphExec` fed by one 12-byte async upload (`anchor`, `pos`, `mtp_len`) and ending with one contiguous 64-byte readback (`draft_toks[8]` + `argmax_ids[8]`).
- Make `mtp.commit_taps` CUDA-Graph-safe by reading `slot.d_mtp_pos` (`pos_ptr`) inside `ink2_mtp_rope1d_qknorm` (`mode == 2`), and lazily capture `graph_commit: [Option<GraphExec>; 8]` for `committed = 1..=8`. Queue `graph_commit[emitted - 1]` asynchronously on `self.stream` without an extra host sync before the next round.

### 4. Shared-Memory Staged `sm_120a` MoE & `3:1` GQA `FP8` Tensor-Core FlashAttention (`inkling2_moe_sm120.cu`, `inkling2_attn.cu`)

- **Prefill MoE (`a.tokens > 16` in `inkling2_moe_sm120.cu`):**
  - Increase prefill expert batch tile from `32` to `64` routed tokens (`chunk_shift = 6`, `n_sb = 8`), cutting expert weight DRAM/L2 re-reads `2×`.
  - Cooperatively stage the `64` routed rows' `K`-slice (`4 KiB` codes + `512B` scales) into shared memory via coalesced 16-byte loads instead of issuing scattered 4-byte global loads inside every warp's `ks` loop (`4×` cross-warp activation reuse).
- **Prefill FlashAttention (`inkling2_attn.cu`):**
  - **`3:1` GQA Shared-KV (`ink2_gqa_prefill_tc` & `ink2_gqa_prefill_fp8_tc`):** Launch `grid = [ceil(tokens / 64), n_kv_heads (8), 1]`, `block = [384, 1, 1]` (`12` warps = `4` query sub-tiles of `16` × `3` GQA Q heads). All `3` Q heads sharing KV head `kh` reuse the same staged `s_k`, `s_v`, and `s_rp4` tiles in shared memory, cutting KV DRAM traffic **`3×`**.
  - **Auto `>16K` `FP8` Tensor-Core Global Attention (`ink2_gqa_prefill_fp8_tc`):** When `!is_local && cache_is_ring == 2` and `(k_hi - k_lo + 1 > 16_384 || force_fp8_fa)`:
    - Each warp quantizes its `16` queries once at kernel entry to `MXFP8` (`qf_fp8[4][4]` + `q_sfa[4]`).
    - `K` tiles (`[32][128]` `E4M3`, `4 KiB`) load via `cp.async` directly from the `16×` `FP8` KV cache into `QMMA.SF.16832` with exact `sfb = 0x7Bu` (`2^-4 = 1/16`).
    - Online softmax (`F32` with `rel_proj` + `sink_raw`) scales `P * 256.0f` to `E4M3` (`sfa = 0x77u` = `2^-8`), transposes `s_v` (`[32][128]` -> `[128][32]` `E4M3`, `4 KiB`) once per tile across all `384` threads, and accumulates `O += P V` via `QMMA.SF.16832` with exact `sfb = 0x7Au` (`2^-5 = 1/32`).
    - Prompts `<= 16,384` tokens keep `BF16` `HMMA` prefill attention so short-prompt greedy outputs stay unchanged.

## Testing & Validation Gates

1. **Local `sm_75` Unit & Parity Suite (`CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75`):**
   - `W8A16` `M=1` GEMV, `M=2..16` `cp.async` GEMM, and `M>=64` `ink2_fp8_tc_gemm_128x128` (via `LF_ARCH < 1200` warp-shuffle fallback) vs F32 CPU reference (`max_diff`, `cos > 0.999`).
   - `64`-token staged `NVFP4` & `MXFP8` MoE prefill parity (`tokens = 128`) vs CPU oracle.
   - `12`-warp `3:1` GQA BF16 FA2 & `INK_FORCE_FP8_FA=1` FP8 FA2 (`tokens = 72..192`) vs `ink2_gqa_rel_sink_fwd` & `CpuInkling2`.
   - Graphed `spec_round` + `graph_commit[0..8]` exact lossless greedy parity (`bs=8 == m=1`) under both `--bf16` and default Fast FP8 profiles, including partial rollback (`corrupt_every = 3`).
2. **Rented US RTX 5090 (`sm_120a`) Gates (destroy ONLY the newly created instance immediately after):**
   - Record `nvidia-smi` power limit (`400W` vs `575W`/`600W`).
   - `perf_inkling --verify-parity`: `0` token mismatches (`bs=8 == m=1`).
   - `perf_inkling --ppl README.md`: `PPL <= 3.42` (within `~0.015` of `3.4053` BF16 baseline).
   - Benchmarks: `tg128` (`--iters 128`), `pp512`, `pp4096`, `pp131072` (`128K` / `134K`), and `512K` NIAH recall (`739184` `PASS=true`).
