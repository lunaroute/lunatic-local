# Muse Glimmer 1.5 Vulkan (`GlimmerGpu`) Parity: Prefix Cache, BurstEdit & Sampled DFlash

**Date:** 2026-12-25  
**Hardware:** AMD Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`, RDNA 3.5, 16 CUs, 60 GiB UMA, RADV `STRIX1`), Mesa Vulkan 1.4.363.  
**Model files:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.

## 1. Summary

`GlimmerGpu` on Linux Vulkan previously lacked the caching and drafting features available in the Metal/CUDA Glimmer engines. This change adds:

1. **Single-slot KV prefix cache** (`crates/model/src/glimmer_gpu.rs`): snapshots the SWA-2048 ring (`i_kv_swa`) and global NoPE KV (`i_kv_glob`) into lazily allocated GPU buffers; `reusable_prefix_len` reports strict prefix reuse, `prime_prefix` seeds a decision prefix, and `eval_logits_batch` restores the snapshot for each suffix (prefix-shared sequential evaluation, not a single segmented pass).
2. **BurstEdit / OpenAI `"prediction"`** (`ShadowBurstDrafter` + `SpecGovernor`): greedy generation uses the existing `verify_block8/16_greedy` verifier to accept draft-free lookup/prediction bursts (up to 15 drafts per round) with lossless target argmax verification. `serve` computes shadow views for long prompts as the other engines do.
3. **Sampled DFlash-2**: `verify_block_logits` reads the raw target logits from the existing `verify8/16` commands for `T > 0`, applies `logit_scale`/`final_logit_softcapping` on host mirrors, and uses target-draw acceptance sampling with the same commit/tap path as greedy DFlash.
4. **Serve wiring**: `GlimmerVk` exposes prefix reuse/report/batch prime, passes `prediction` and shadow views, and only reports/uses prefix cache when no DFlash drafter is attached (DFlash needs target taps/draft state for the whole prompt and keeps its cold path).

## 2. Verification (Radeon 890M, `ctx=4096`)

- `serve --no-draft`: two-turn chat restored `cached_tokens=67`; `/v1/systemone` shared-prefix batch returned valid calibrated answers.
- `serve --no-draft` `"prediction"` (`List numbers 1 through 40`): 24 output tokens in `1.13 s` total (48 cached) vs `4.53 s` plain (65 cached), identical output.
- `serve --draft dflash... --n-draft 7`: greedy 24 tokens `1.75 s`; `T=0.6, top_p=0.95, seed=42` sampled request completed (`Hello`).
- Note: single-prompt smoke checks, not multi-trial medians. Prefix cache with DFlash attached is intentionally disabled (report is 0/disabled).

## 3. Known limits

- `eval_logits_batch` reuses the shared prefix snapshot but evaluates suffixes sequentially (no single-pass segmented attention yet).
- Muse Glimmer vision remains CUDA-only; paged multi-slot Global KV remains CUDA-only; KV prefix cache is single-slot and disabled with DFlash.
