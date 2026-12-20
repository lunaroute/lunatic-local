# Glimmer B390 final tuning and benchmark

- [x] Test current-proposal confidence in `qwen4_dflash2_gpu.rs` and `glimmer_gpu.rs` against `ff7ccdc`. Keep the minimum top-two margin across the first four proposals; thresholds 0.35/0.8 favor sustained generation but cost ~1% on README. See `b8af11f`.
- [x] Fuse XMX input packing with SwiGLU experimentally (`qwen4_mm.comp` already fuses Q4_K dequantization). Exact packed outputs including a partial workgroup. Reverted: four interleaved warm repeats each, 512-token PP 51.46 → 51.40, 2,333-token PP 236.12 → 236.33 tok/s.
- [x] Serial 8K benchmark, four prompts and a sustained 256-output code case, both engines plain and DFlash-2. See `recipes/glimmer-1.5-arc-b390.md` and `recipes/glimmer-1.5-arc-b390-2026-12-19.json` for the 60 observations, prompt IDs, parity and caveats.
- [x] Explicit model 7/7, CLI 3/3, kernel suite 6/6. Locked release workspace 274 passed, 51 ignored, two known Nemotron-H failures at the same cosine values as upstream. No remote changes.
