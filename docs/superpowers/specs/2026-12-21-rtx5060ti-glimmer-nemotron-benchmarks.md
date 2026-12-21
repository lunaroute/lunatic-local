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
| **Nemotron-3-Nano-4B Q8_0 TP=1 / TP=2** | `pp512 6,410 / 4,086 tok/s`; plain `97.7 / 158.1 tok/s` (~92% BW); 4.56 / 2.56 GiB |
| **Nemotron-3-Nano-4B Q4_K_M TP=2** | `pp512 4,046 tok/s`; plain decode `192.2 tok/s`; CPU parity cos `0.99985` / top1 match; 2.1 GiB/card |
| **Nemotron-3.5-Lightning Q4_0 TP=2** (external MTP) | **`pp512 5,511.5 tok/s` (`92.9 ms`, `2.88×` over baseline)**; plain **`204.5 tok/s`**; MTP+Burst **`235.6–269.6 tok/s`** (`tg128 = 344.4 tok/s`); exact MTP parity **128/128 × 3**; 9.57 GiB/card @ 8K; `/v1/decisions` + `/v1/chat/completions` PASS |
| **Nemotron-3.5-Lightning UD-Q4_K_M TP=2** (inline MTP) | **`pp512 5,174.6 tok/s` (`98.9 ms`, `3.04×` over baseline)**; plain **`193.0 tok/s`**; MTP+Burst **`231.6–268.0 tok/s`** (`tg128 = 341.9 tok/s`); exact MTP parity **128/128 × 3**; 12.20 GiB/card @ 8K |
| **Nemotron-3.5-Lightning UD-Q5_K_M TP=2** (inline MTP) | **`pp512 4,983.6 tok/s` (`102.7 ms`, `2.68×` over baseline)**; plain **`173.8 tok/s`**; MTP+Burst **`248.4–292.1 tok/s`** (`tg128 = 393.1 tok/s`); exact MTP parity **128/128 × 3**; **14.45 GiB/card @ 8K** |
| **Nemotron-3.5-Decision-8B Q4_K_M / Q8_0 TP=1** | `/v1/decisions` PASS, 96 ms cold request (Q4_K_M); Q8_0 PASS; 5.1 / 8.0 GiB |
| **Muse Glimmer 1.5 `UD-IQ2_XS` TP=1** | `pp512 1,068 tok/s` (`640.4 tok/s` @ 93t, `+16.1%` short-prefill via `64×128`); plain `33.2 tok/s`; DFlash-2 **`71.2–71.5 tok/s` (`+39.5%` via 4-CTA/SM `_m8_tc`/`_m16_tc` `IMMA32` verify tiles)**; 13.75 GiB with draft |
| **Muse Glimmer 1.5 `UD-Q3_K_XL` TP=1** | `pp512 1,156 tok/s`; 13.8 GiB plain (no draft) |
| **Muse Glimmer 1.5 `INT4-Q4_K` TP=2** | **`pp512 1,707.3 tok/s` (`+26.6%`)**; 40-tok TTFT **`55.1 ms` (`-35.6%`)**; verify M=16 `24.52 ms/step`; DFlash-2 tree **`302.5–303.5 tok/s` (`9.29 tok/rnd`, `+18.3%`)**; 11.74 / 7.37 GiB/card with draft |
| **Muse Glimmer 1.5 `NVFP4` TP=2** (native Blackwell `GlimmerCuda` `TP=2`) | **`pp512 2,504.6 tok/s` (`2,037.3 @ 32K`)**; `16/16` exact `--gpu-parity` (`0.00000` prefill-vs-decode); DFlash-2 16-node tree **`204.3 tok/s`** prose/code (`7.20 tok/rnd`) & **`760.0 tok/s`** Burst/code (`681.6 @ 8K`, `588.6 @ 32K`); 10.72 / 7.71 GiB/card; `/v1/chat/completions` + `/v1/decisions` PASS |
| **Muse Glimmer 1.5 `UD-Q5_K_M` TP=2** | DFlash-2 `134.4 tok/s` (`7.88 tok/rnd`); 12.15 / 9.10 GiB/card |

## Silicon-Edge Optimization Wave (All 5 Bottlenecks Closed)

1. **`1×` 16 GiB Sub-byte / K-quant `M <= 16` Verify Tiling (`0094a3d`)**: Added 4-CTA/SM `BM=8/16, BN=64` `IMMA32` (`_m8_tc`/`_m16_tc`) + `_m8_coal`/`_m16_coal` kernels across all 1–6 bit `.qsc` formats (`IQ1_S..Q6_K`, `Q4_0`, `Q5_1`), eliminating 87.5% M-padding on `128×128` tiles (`51.3 -> 71.54 tok/s`, **`+39.5%`**, `0` spills, `0` racecheck hazards).
2. **`17 <= M <= 64` 36-SM Short-Prefill Tiling (`13fdaff`)**: Added `64×128` `IMMA32` tiles across 19 `.qsc` stems + `Q4_0`/`Q5_1` `128×128`, speeding up 55-token short prefills on 36-SM RTX 5060 Ti by **`+16.1%`** (`138.1 -> 119.0 ms`).
3. **`2×` Glimmer `Q4_K` Blackwell `sm_120a` Compact Prefill & DFlash-2 Tree Verify (`4bce60d`)**: Enabled `gl_prefill_q4k_compact_64x128` and 102,400-row best-first tree verification on `sm_120a`, lifting `pp512` `1,349 -> 1,707.3 tok/s` (**`+26.6%`**), cutting 40-token TTFT `85.9 -> 55.1 ms` (**`-35.6%`**), and lifting DFlash-2 decode `256.6 -> 303.5 tok/s` (**`+18.3%`**).
4. **`2×` Nemotron-3.5-Lightning `TP=2` BF16/FP8-DMA AllReduce + `IMMA32` MoE + Vocab-Parallel `lm_head` (`15af469`)**: Switched `M <= 16` to in-graph `tpn_push_sum_bf16` and `M >= 18` to Copy-Engine FP8 DMA, added `nh_moe_up_relu2_{q4_0,q5_0,q5_1,iq4nl,q8}_{m1,batch,imma32}` + 32-elem-tail `qsc_moe_w2_*_imma32` (`inter = 928`) + unaligned `qsc_u32_ua` Q8 scale loads, and sharded `w_output` (`65,536` rows/rank), lifting `pp512` **`2.68×–3.04×` (`4,984–5,512 tok/s`)**, plain decode **`+10%–+18%` (`173.8–204.5 tok/s`)**, and MTP+Burst to **`232–292 tok/s` (`tg128 = 342–393 tok/s`)** with **`128/128 × 3`** exact `--verify-mtp-parity` across `Q4_0`, `UD-Q4_K_M`, and `UD-Q5_K_M`.
5. **`2×` Native Blackwell `GlimmerCuda` `NVFP4` `TP=2` (`95fa80b`)**: Sharded `GlimmerCuda` (`[q;k;v;gate]`, `w_o`, `[ffn_gate;ffn_up]`, `w_ffn_down`, vocab-parallel `w_output`) across `TP=2` with Rank-0 `NVFP4` DFlash-2 16-node tree proposals and distributed KV compaction (`2,504.6 tok/s` `pp512`, `204.3 tok/s` prose/code, `760.0 tok/s` burst, `16/16` exact `--gpu-parity`, `10.72 / 7.71 GiB` VRAM).
6. **`2×` Qwen4-35B-A3B GGUF Block-8 `DFlash-2` & HF `NVFP4 + Dflash2` `TP=2` (`988ced5`, `70bf2e0`)**: Enabled Rank-0 `DFlashCuda` (`dflash-Qwen4-35B-A3B-Q8_0.gguf`) + `_m8_tc` `IMMA32` verify on `Tp2Qwen4`, lifting `UD-IQ3_XXS` (`VramSharded` PLE, `14.72 GiB`) from `234.3 -> 400.0 / 427.0 / 488.3 tok/s` (`math` / `code` / `json`, `128/128` exact code & JSON) and `UD-IQ4_XS` (`HostPread` PLE, `10.78 GiB`) from `219.0 -> 322.7 / 328.2 / 457.6 tok/s` (`24/24` vs `llama.cpp`); moved `Qwen4DFlash2` on HF `NVFP4` `TP=2` to Rank 0 with `TpDraftSync`, async GPU FP8 dynamic shortlist updates, `propose_periodic` / anchor-rooted `w = 16` `BurstEdit`, `PromptCache`, and `Safetensors::advise_dontneed_except`, lifting Python code `220.0 -> 283.0 tok/s` (`+28.6%`), JSON `339.4 -> 363.6 tok/s` (`3/3` exact), and E2E HTTP `BurstEdit`+Cache to `306.0 tok/s` (`10.98 / 10.40 GiB`).
