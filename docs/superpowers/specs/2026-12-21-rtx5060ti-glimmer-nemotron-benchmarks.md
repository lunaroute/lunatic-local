# RTX 5060 Ti 16GB (`1×` TP=1 & `2×` 32 GiB PCIe TP=2) — Muse Glimmer 1.5 & Nemotron Hybrid Pass

**Date:** 2026-12-21  
**Hardware:** `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` GDDR7 each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s/card), cross-socket PCIe x8, driver `615.71.09`, CUDA `13.2`, 40 host cores. Kept running after the pass.

## Scope

Build on the existing Dec 13 RTX 5060 Ti pass (Qwen4/Swift-Qwen4, Flint v1.1, Inkling-2-Mini, Qwen3.5/3.8) by making the newer CUDA models fit and run on 1×16 GiB and 2×16 GiB:

- **Muse Glimmer 1.5 30B** (`muse-glimmer`): 1× low-bit GGUF (`GlimmerCuda`) + 2× Q4_K + DFlash-2 (`TpNGlimmer`).
- **Nemotron 3 / 3.5 Hybrid**: Nano-4B and Decision-8B on 1×; **Nemotron-3.5-Lightning-30B-A3B TP=2** (new TP sharding in `nemotron_h.rs` + `NemotronHRunner`).
- Models that still cannot fit 32 GiB total (Nemotron-3.5-Super-120B, NemoChonk-95B, Transcribe-30B-A3B at 18.2 GiB) are out of scope.

## Changes

1. **`crates/cuda/src/glimmer.rs`, `glimmer_dflash2.rs`**
   - Accept GGUF tensors with trailing singleton dims (`[H, V, 1, 1]` on low-bit `token_embd.weight`).
   - Raise CPU BF16 embed dequant thread cap from 16 to 64 for faster loads.
2. **`crates/cuda/src/nemotron_h.rs`**
   - Added `NhLocal` rank-local geometry and optional `NhTpConfig`; shards attention Q/K/V/O, Mamba-2 `ssm_in`/conv/params/`ssm_out`, dense MLP, shared expert, and MoE expert intermediates (`w_up_exps` row ranges, `w_dn_exps` column slices) across TP=2. Norms, routers, token embeddings and output head stay replicated.
   - Per-block row-parallel `d_sub` partials are summed with the existing host-mapped F32 `tpn_push_sum_f32` ring (`GlimmerTpComm` endpoints). MTP attention/FFN sharded identically; inline and external MTP both supported.
   - Fixed MTP bit-exactness: `nt_moe_up_relu2_batch_impl` used `amax / 127.f` while the m=1 path used `amax * (1.f/127.f)`; one-ULP scale difference broke Q5_0/Q5_1 (UD-Q4_K_M) plain-vs-MTP parity. Both now use `amax * (1.f/127.f)`.
3. **`crates/cuda/src/nemotron_h_runner.rs` + `crates/serve/src/lib.rs`**
   - Added `NemotronHRunner` (`TP=1` direct, `TP=2` lockstep rank-1 worker thread with shared `StopGate` for streaming callbacks). Wired `--tp 2` for `nemotron_h`/`nemotron_h_moe` in `serve`.
   - `perf_nemotron` now accepts `--tp` / `--devices`.
4. **`crates/cli/src/catalog.rs`, `probe.rs`**
   - Nemotron-3.5-Lightning marks `supports_tp: true`, adds official `Q4_0`, updates replicated fraction/weights; probe tests cover 2×16 GiB TP=2 for Lightning and Glimmer Q4_K.

## Verified Results (`2× RTX 5060 Ti 16GB`)

| Model / Config | Key result |
|---|---|
| **Nemotron-3-Nano-4B Q4_K_M TP=1** | `pp512 5,859 tok/s`; plain decode `135.6 tok/s`; CPU parity cos `0.99986` / top1 match; 3.4 GiB |
| **Nemotron-3-Nano-4B Q4_K_M TP=2** | `pp512 4,046 tok/s`; plain decode `192.2 tok/s`; CPU parity cos `0.99985` / top1 match; 2.1 GiB/card |
| **Nemotron-3.5-Lightning Q4_0 TP=2** (external MTP) | `pp512 1,911 tok/s`; plain `158 tok/s`; MTP+Burst `219–249 tok/s`; exact MTP parity **128/128 × 3**; 9.7 GiB/card @ 8K, 10.1 @ 128K; `/v1/decisions` + `/v1/systemone` PASS |
| **Nemotron-3.5-Lightning UD-Q4_K_M TP=2** (inline MTP) | `pp512 1,704 tok/s`; plain `151 tok/s`; MTP+Burst `197–235 tok/s`; exact MTP parity **64/64 × 3**; 12.4 GiB/card @ 8K |
| **Nemotron-3.5-Decision-8B Q4_K_M TP=1** | `/v1/decisions` PASS, 96 ms cold request; 5.1 GiB |
| **Muse Glimmer 1.5 `UD-IQ2_XS` TP=1** | `pp512 1,068 tok/s`; plain `33.2 tok/s`; DFlash-2 `51.3 tok/s` (`7.10 tok/rnd`); 13.7 GiB with draft |
| **Muse Glimmer 1.5 `UD-Q3_K_XL` TP=1** | `pp512 1,156 tok/s`; 13.8 GiB plain (no draft) |
| **Muse Glimmer 1.5 `INT4-Q4_K` TP=2** | `pp512 1,349 tok/s`; M=1 `52.6 tok/s`; verify M=16 `24.70 ms/step`; DFlash-2 `256.6 tok/s` (`8.68 tok/rnd`); 11.5 / 7.4 GiB/card with draft |

Notes:
- 2× Glimmer `--gpu-parity` reports `15/16` exact block-16 argmax matches vs sequential M=1; this is a multi-GPU FP reduction difference (3090 TP=2 similarly differs on long verifies), while 1×/2× greedy text and MTP parity are consistent/repeatable.
- `GlimmerCuda` NVFP4 does not fit 1× 16 GiB and only the Q4_K `TpNGlimmer` path supports TP=2.
- `perf_nemotron --verify-mtp-parity` (exact plain vs MTP+Burst) is the acceptance check for any TP change; run it after touching MoE/Mamba kernels.
