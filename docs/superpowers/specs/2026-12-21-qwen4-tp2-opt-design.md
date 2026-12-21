# Qwen4-35B-A3B `TP=2` Decode Optimization Design (`2× RTX 5060 Ti 16GB`)

**Date:** 2026-12-21  
**Target Hardware:** `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7/card, cross-socket PCIe x8 `HostMappedPush`, zero `cuBLAS` / zero `NCCL`).

## Goal

Push `TP=2` single-stream decode throughput (`tok/s`) on **both** Qwen4-35B-A3B CUDA engines beyond the Dec 13 baselines (`219.0 tok/s` `UD-IQ4_XS` MTP / `234.3 tok/s` `UD-IQ3_XXS` MTP on GGUF `.qsc`, and `220.0 tok/s` code / `339.4 tok/s` JSON on native HF `RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2`) while maintaining exact greedy parity (`--verify-dflash-parity`, `tp2_qwen4_hf_parity`) and `2× 16 GiB` VRAM headroom.

## Two-Subsystem Architecture

### 1. GGUF `.qsc` `Tp2Qwen4` + Rank-0 Block-8 `DFlash-2` (`crates/cuda/src/{qwen4.rs,engine.rs}`, `crates/serve/src/lib.rs`, `crates/cli/src/bin/perf_qwen4.rs`)
- **Bottleneck today:** `Qwen4Cuda::attach_dflash` (`qwen4.rs:3907`) rejects `self.tp_ep.is_some()`, forcing `TP=2` GGUF onto 1–2 token `blk.40` MTP (`batch_m <= 4`) even though `launch_trunk_body_dflash` and `launch_output_head` already support `tp_ep` vocab-parallel argmax and Task 1 added 4-CTA/SM `_m8_tc` `IMMA32` verify tiles for `IQ3_XXS`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`.
- **Design:**
  - Split `Q4DFlashState` so **Rank 0** loads `DFlashCuda` (`dflash-Qwen4-35B-A3B-*.gguf`) plus an unsharded `dflash_w_out: Option<QscLinear>` (`~400 MiB` on Rank 0 when `tp_ep.is_some()`) for the 57,344-row dynamic shortlist, while **Rank 1** allocates only the `~12 MiB` `M <= 8` verify/replay scratch (`d_logits`, `d_am_vals`, `d_am_idxs`, `d_argmax`, `d_replay_qkvz`, `d_replay_ba`, `d_replay_ple_norm`) and `n_state_slots = 2` (`0 MiB` drafter VRAM and `0 ms` drafter compute on Rank 1).
  - When reloading `head.w_output` out of `Q6KP` for `M > 4` verify at `TP=2`, slice `[vocab_offset .. vocab_offset + local_vocab)` via `QscLinear::upload_submatrix` instead of `upload_full` so vocab-parallel `launch_output_head` stays sharded.
  - Enable per-`M` CUDA Graph capture (`verify_graphs`) in `verify_dflash` at `TP=2` (`pp_stages == 1`, `verify_warmed` bitmask so Rank 0 and Rank 1 warm up on call 1 and capture on call 2 in strict lockstep).
  - Coordinate `Tp2Qwen4::generate_dflash` via the existing lock-free `TpDraftSync` L3 mailbox (`~15 ns/round`): Rank 0 proposes up to `B - 1 = 7` tokens from post-AllReduce `attn_hc` taps, publishes `(verify_m, d_use, batch[..verify_m])`, and both ranks execute `verify_dflash` + `replay_state_accepted` in lockstep.
  - Skip loading `blk.40` MTP (`load_mtp = false`, saving `~1.0 GiB/card`) whenever a `DFlash-2` GGUF is attached/discovered at startup.

### 2. Native HF `Tp2Qwen4Hf` (`NVFP4 + DFlash2`) `sm_120a` `TP=2` Unlock (`crates/cuda/src/{qwen4_runner.rs,qwen4_dflash2.rs}`)
- **Bottlenecks today:**
  1. `note_tokens_async` (updating the `16,384`-row dynamic context shortlist during decode) and `propose_periodic` (`w = 16` structured continuation) are gated on `self.sm == Sm::Sm121a && self.tp_ep.is_none()` (`qwen4_runner.rs:2673, 2700, 2736, 2804`), leaving the dynamic shortlist frozen after prefill on `sm_120a` and `TP=2`.
  2. When `lm_head_sharded` (`TP=2`), `Qwen4DFlash2::note_tokens_async` (`qwen4_dflash2.rs:536-557`) allocates temporary `DeviceBuffer`s via `upload_bytes` and calls `stream.synchronize()` per update.
  3. `chat_stream_with_prediction` disables `PromptCache` whenever `tp_ep.is_some()` (`qwen4_runner.rs:2651`), forcing full re-prefill on every multi-turn chat request.
  4. `SuffixHashTable` only extends *after* DFlash2's 8 tokens (`block[4..8]`), missing direct `w = 16` `BurstEdit` matches from `[hist_tail_3, anchor]` when `prediction_tokens` or exact prompt spans match.
- **Design:**
  - Pre-allocate a persistent `[64, H]` BF16 staging buffer + `[64, H]` FP8 / `[64]` scale scratch inside `Df2Shortlist` so `note_tokens_async` on `TP=2` quantizes new shortlist rows asynchronously on GPU (`0` `cuMemAlloc`, `0` `stream.synchronize()`), and enable `note_tokens_async` during decode on all single-slot runs (`self.n_slots == 1`, deterministic across both `TP=2` ranks because `tok0` and `out_toks[..produced]` are identical on Rank 0 and Rank 1).
  - Enable `propose_periodic` (`w = 16`) on `sm_120a` (including `TP=2`) and add deterministic anchor-rooted 4-gram burst override when `prediction_tokens` (or an `>= 8`-token exact history match) hits from `[hist[n-3..n], block[0]]`.
  - Enable `PromptCache` (`let cache = self.n_slots == 1;`) on `TP=2` single-slot `chat_stream_with_prediction` (both ranks receive identical `prompt` via `Q4HfRank1Cmd::Generate` and maintain identical `PromptCache` state).

## Success Criteria
1. **Bit-exact greedy parity:** `perf_qwen4 --tp 2 --dflash ... --parity` matches `--no-draft` plain greedy `TP=2` output (`128/128` Python & JSON on `UD-IQ3_XXS`, `24/24` vs `llama.cpp` & `128/128` JSON on `UD-IQ4_XS`); `tp2_qwen4_hf_parity` (`5/5`) and `perf_qwen4_cuda --tp 2 --verify-parity` (`3/3` exact) pass on `2× RTX 5060 Ti`.
2. **Verified Live `TP=2` Gains on `67006332`:**
   - **GGUF `UD-IQ3_XXS` + Block-8 `DFlash-2` (`VramSharded` PLE, `14.72 GiB`):** **`234.3 -> 400.0 tok/s` math (`+70.7%`), `427.0 tok/s` Python (`+82.3%`), `488.3 tok/s` JSON (`+108.4%`)**; plain **`166.2 -> 182.2–183.6 tok/s`**.
   - **GGUF `UD-IQ4_XS` + Block-8 `DFlash-2` (`HostPread` PLE, `10.78 GiB`):** **`219.0 -> 322.7 tok/s` math (`+47.3%`), `328.2 tok/s` Python (`+49.8%`), `457.6 tok/s` JSON (`+108.9%`)**; plain **`142.2 -> 153.6–157.4 tok/s`**.
   - **HF `RadixArk/Qwen4-35B-A3B-NVFP4 + Dflash2` (`10.98 / 10.40 GiB`):** Python code **`220.0 -> 283.0 tok/s` (`+28.6%`, `4.10 tok/rnd`)**, structured JSON **`339.4 -> 363.6 tok/s` (`+7.1%`)**, prose **`164.0 tok/s`**, plain **`140.1 -> 149.6 tok/s`**, live HTTP Turn-2 `PromptCache` (`cached_tokens: 768/843`) + `prediction` `BurstEdit` **`306.0 tok/s` E2E**.
3. **Zero regressions:** Dual-arch `CUDA_ARCHS=sm_120a,sm_86` builds cleanly with zero `cuBLAS`/`NCCL`, and Vast.ai instance `67006332` remains running and idle at the end.
