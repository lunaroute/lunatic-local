# Muse Glimmer 1.5 Vulkan (`GlimmerGpu`): Prefix Reuse, BurstEdit & Sampled DFlash

**Date:** 2026-12-25  
**Hardware (live checks):** AMD Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`, RDNA 3.5, 16 CUs, 60 GiB UMA, RADV `STRIX1`), Mesa Vulkan 1.4.363.  
**Builds on:** the merged live-KV prefix cache for Muse Glimmer on Vulkan (`hist` / `df_prefix_len` reuse, #215).

## 1. Summary

On top of the merged live-KV prefix reuse (`hist`, `df_prefix_len`, `reusable_prefix_len`, `reusable_prefix_len_with_draft`), `GlimmerVk` now matches the other Glimmer engines on:

1. **BurstEdit / OpenAI `"prediction"`** (`crates/model/src/glimmer_gpu.rs`): greedy non-DFlash generation uses `ShadowBurstDrafter` + `SpecGovernor` and the existing `verify_block8/16_greedy` verifier for up to 15 drafts per round; `serve` passes prediction tokens and builds shadow views for long prompts.
2. **Sampled DFlash-2**: `verify_block_logits` reads raw target logits from the existing verify8/16 commands; host mirrors apply `logit_scale`/`final_logit_softcapping` and perform target-draw acceptance sampling, sharing the greedy commit/tap path.
3. **Decision prefix reuse**: `eval_logits` resumes the live prefix (up to the SWA-ring slack bound), `eval_logits_batch` evaluates each suffix from that shared prefix, and `prime_prefix` primes it. `serve` exposes these plus `reusable_prefix_len_with_draft` and reports `last_prefix_report`/cached tokens.
4. **DFlash prefix reuse**: both greedy and sampled DFlash reuse the live draft/target prefix when `reuse == df_prefix_len`; otherwise they cold-reset the drafter.

## 2. Verification (Radeon 890M, `Q4_K`, `ctx=4096`)

- `serve --no-draft`: two-turn chat `cached_tokens=67`; `/v1/systemone` shared-prefix batch returned `noul=0.981`, `team=billing`.
- `"prediction"` `BurstEdit` (`List numbers 1 through 40`): 24 tokens in `1.13 s` (48 cached) vs `4.53 s` plain (65 cached), identical output.
- `serve --draft dflash... --n-draft 7`: two-turn chat `cached_tokens=68`; greedy 24 tokens `1.76 s`; `T=0.6, top_p=0.95, seed=42` sampled request completed (`Hello`).
- `cargo test --locked --no-default-features --features vulkan -p model --lib` (179 passed); `serve --lib` (133 passed).

## 3. Known limits

- `eval_logits_batch` reuses the shared prefix but evaluates suffixes sequentially (no single-pass segmented attention).
- Muse Glimmer vision and paged multi-slot Global KV remain CUDA-only.
- Prefix reuse is single-slot and bounded by the SWA-ring slack (`PF_CHUNK` tokens beyond the 2,048 window).
