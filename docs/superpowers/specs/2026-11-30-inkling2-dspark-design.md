# Inkling 2 Mini DSpark Speculative Decoding + Batched Verify (`lunatic local`)

**Date:** 2026-11-30  
**Status:** Approved (Option 1)

## Intent & Why
Single-token Inkling 2 Mini decode on Intel Arc B390 has reached **23.34 tok/s cool / 21.97 tok/s warm** (86–88% of the 102 GB/s streaming ceiling, 3.83 GB active/token). Breaking past ~24–27 tok/s requires amortizing shared dense weights (53.7% of active bytes) and deduplicating shared MoE experts (45.6%) across multiple tokens per pass via the official **DSpark** 3-layer block-diffusion drafter (`unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf`), which also unlocks batched prompt prefill.

## Goals, Non-Goals, Constraints
- **Goals:**
  1. Download `models/dspark-Inkling-2-Mini-Q8_0.gguf` (504 MB, mainline `dflash` schema matching `llama.cpp` `779b413`) and measure clean upstream `llama.cpp` `779b413` (`--spec-type draft-dspark`) as speed + parity baseline.
  2. Extend `InklingGpu` with batched `M`-token forward (`M = 3..4`, probing ANV scratch ceiling on `M = 4`), target feature tap extraction at logical visits `[5, 23, 41, 48]`, exact `conv_state` rollback via per-slot snapshots, and MoE expert-ID deduplication across the `M` batch tokens.
  3. Build the 3-layer DSpark drafter: CPU reference oracle (`crates/model/src/dspark.rs`) verified against `llama.cpp`, then GPU runtime (`crates/model/src/dspark_gpu.rs`) borrowing target `token_embd` (host) and `output.weight` (`lm_head` on GPU), with `markov_w1` pinned in host RAM and 3 Q8_0 layers + `markov_w2` + `joint_proj` + f16 KV (~415 MB) on GPU (total ~14.8 GiB < 15.4 GiB GTT limit).
  4. Verify bit-identical greedy verification output vs non-speculative `InklingGpu` across all 3 fixtures, wire `--draft <path>` into `perf_inkling` and `lunatic serve` (plus batched prefill).
- **Non-Goals:** No edits to `llama.cpp/`, no DFlash2/confidence-head/old-Unsloth schema variants; greedy speculative verification first (exact lossless target verification), with sampled-mode fallback to single-token or rejection sampling as follow-up.
- **Constraints:** Weights never change values; GGUF authoritative; Mesa/ANV rules (butterfly `subgroupShuffleXor`, spec-const `M`, no `barrier()` after early return, complete bindings, no integer `/` or `%` in hot loops); `cargo test --workspace` stays green without models on disk.

## Approaches Considered
1. **Option 1 (Chosen):** Upstream `llama.cpp` DSpark baseline + batched `M`-token Inkling verify with MoE expert deduplication + GPU 3-layer DSpark drafter (`M = 3..4`). Captures full dense amortization + ~20–25% MoE expert overlap (~34–42 tok/s target) while staying inside 15.4 GiB GTT (~14.8 GiB total).
2. **Option 2 (Rejected):** Naive un-deduped MoE verify — wastes ~1.1–1.8 GB/verify of duplicate expert reads (~5–10 tok/s slower).
3. **Option 3 (Rejected):** CPU drafter + GPU verifier — `markov_w2` (103 MB × `n_draft`) + 3 layers (278 MB) costs ~15–20 ms on CPU vs ~6–8 ms on GPU.

## Architecture Calls
- **Sidecar:** Use a small `.qsc` sidecar (or direct Q8_0/BF16 upload since DSpark is only 58 tensors / 492 MB and already contiguous) — direct upload avoids extra sidecar tooling unless Q8_0/BF16 relayout simplifies reusing `gemv_q8.comp` (reusing `gemv_q8.comp` directly by transposing/splitting Q8_0 into `(codes, params)` on load takes ~20 lines and ~150 ms with zero `.qsc` file needed!).
- **Target taps:** Capture `[5, 23, 41, 48]` (`4 × 2304 × M` f32 = 36 KB/tok) inside `InklingGpu` into a small GPU tap buffer; DSpark reads it directly on GPU (zero host round-trip).
- **Exact rollback:** KV ring buffers roll back by resetting `pos`; `conv_state` (3.71 MB) rolls back by writing per-slot post-conv state snapshots (`M × 3.71 MB`) during batched conv and copying slot `n_accepted - 1` back (`~36 µs`).
- **Verify batch size `M`:** Start with `M = 3` (`n_draft = 2`, Unsloth's tuned default) and `M = 4` (`n_draft = 3`, `llama.cpp`'s default); benchmark both on Arc B390 and default to the faster one.
