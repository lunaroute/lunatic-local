# Inkling 2 Mini 512K Long-Context (`FP8 E4M3` Global KV) on RTX 5090 (`lunatic-local`)

**Date:** 2026-12-01  
**Status:** Approved

## Intent & Why
With `BF16` global KV (`36 KiB/tok`), a single 32 GB RTX 5090 (`31.40 GiB` CUDA usable) tops out at `256K–286K` context. Adding hardware-accelerated **`FP8 E4M3` global KV (`16 KiB/tok` across the 8 global LLM visits + `4 KiB/tok` MTP = `20 KiB/tok`)** plus chunk auto-sizing doubles usable context to **`524,288` (`512K`, up to `~560K` w/ FP8 unembed/MTP)** on one RTX 5090 while halving long-context decode KV bandwidth.

## Goals, Non-Goals, Constraints
- **Goals:**
  1. Store the 8 global LLM visits' K/V caches as `FP8 E4M3` (`e4m3(16·k)` and `e4m3(32·v)`, encoded via `cache_is_ring = 2`) across `ink2_attn_prep_fused`, `ink2_gqa_rel_sink_fwd`, `ink2_gqa_prefill_tc`, and `ink2_gqa_verify_tc_splitk`, and raise global Split-KV to `32` splits (`256` CTAs across RTX 5090's `170` SMs).
  2. Expose `--kv-fp8` and `--chunk <N>` in `lunatic-local serve` and `perf_inkling`, auto-enabling `kv_fp8 = true` and `chunk = 1024` whenever `--ctx > 196_608` (and skipping ~270 MiB of unused MTP KV/tap buffers when `--no-draft` is set).
  3. Verify FP8-KV parity locally on `sm_75`, then validate live `512K` (`--ctx 524288`) allocation, Needle-in-a-Haystack retrieval, and long-context decode/prefill speed vs upstream `llama.cpp` (`-c 524288 -ctk q8_0 -ctv q8_0`) on a rented US RTX 5090 (destroyed immediately after).
- **Non-Goals:** Quantizing the fixed 40-visit SWA rings (`348 MiB` at `chunk = 1024`) or MTP's single global layer (`2.0 GiB` at `512K`), or INT4/FP4 block-scaled KV.
- **Constraints:** Zero saturation (`||k||₂ ≤ 22.63 ⇒ 16·|k| ≤ 362 < 448`; `||v||₂ = 11.31 ⇒ 32·|v| ≤ 362 < 448`); peak VRAM `< 30.5 GiB` at `--ctx 524288`; all existing `--locked` tests stay green.

## Approaches
1. **Chosen — Exact power-of-two `FP8 E4M3` (`16× K`, `32× V`) on the 8 global LLM visits + auto `chunk = 1024` + 32-split Split-KV:** Zero scale-buffer overhead, zero clipping saturation, hardware `e4m3x2` conversion on `sm_120a`, `29.9 GiB` (`29.2 GiB` w/ FP8 unembed/MTP) at `512K`.
2. **Rejected — BF16 KV + smaller chunk only:** Caps around `~310K` (`18 GiB` KV at `512K` overflows `32 GB`).
3. **Rejected — Block-scaled FP4/INT4 KV:** Extra scale-table traffic and higher long-range retrieval degradation not needed to fit `512K`.
