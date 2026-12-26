# Qwen3-TTS Vulkan: one submission per frame Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Context:** Intel Arc B390, Qwen3-TTS-12Hz-0.6B-CustomVoice `q8_0`. A frame is currently two
GPU submissions (Talker decode, then the Code Predictor chain) with host work between them; the
Talker costs 6.6 ms/token alone but ~11.3 ms when it follows the 17 ms Code Predictor chain. The
Code Predictor chain (`record_cp_full_chain`) already ends by writing the Talker's next input
(`t_x`) with OP 24. This plan appends the whole Talker decode (ending in the OP 31 C0 sampler)
after OP 24 in the same recorded command buffer, so a frame is one submit.

## File structure

- `crates/kernels/src/tts.rs` — new op constant `TTS_OP_FRAME_ADVANCE` (32).
- `crates/vk/shaders/tts_ops.comp` — OP 32: advance a `FrameState` in place (`pos += 1`,
  `hist_len += 1`, `seq_len = 1`, `tok_id = u1[dst]`... no: keep minimal — see task 1).
- `crates/model/src/qwen3_tts_vk.rs` —
  - `record_cp_full_chain` takes an optional Talker tail: a closure-built list of `Item`s
    (produced by `record_transformer_inner`'s item builder) plus the `FrameState` advance op.
  - The per-frame loop uses the merged record; host writes between submissions are gone.
- `docs/superpowers/specs/2026-12-26-tts-vulkan-on-gpu-talker-sampling-design.md` — add a
  "Follow-up: merged frame" section with measured numbers.

## Task 1: OP 32 `FrameState` advance (kernel + unit test)

- [x] Write the failing test `frame_state_advance_matches_host` in `qwen3_tts_vk::tests`: build a
      `FrameState { pos: 7, seq_len: 1, hist_len: 7, .. }`, run OP 32, read back, assert
      `pos == 8 && hist_len == 8 && seq_len == 1` and all other fields unchanged.
- [x] Run it; confirm it fails to compile (no `TTS_OP_FRAME_ADVANCE`).
- [x] Add `TTS_OP_FRAME_ADVANCE: u32 = 32` to `crates/kernels/src/tts.rs` and route it to
      `TTS_OPS_SPV` (default arm already does).
- [x] Implement OP 32 in `tts_ops.comp`: `if (TID == 0u) { u7[0] += 1u; u7[2] = u7[0]; }`
      (binding 7 is the `FrameState` buffer; every TTS pipeline binds it).
- [x] Run the test; confirm it passes.

## Task 2: build the merged per-frame record

- [x] Refactor `record_transformer_inner` so the item list is built by a helper that can append to
      an existing `Vec<Item>` (returning the sampler/dispatch metas) instead of calling
      `gpu.record_items` itself. Keep `record_transformer_step` / `_with_tail` as thin wrappers
      so existing callers (prefill, `predict_frame` fallback) do not change.
- [x] In the loader: after the Code Predictor chain record is built, build the merged record
      (`cp_chain_with_talker_rec`) = CP items + OP 24 + Talker decode items + OP 31 + OP 32.
      Bind the Talker's `t_state`, `t_x` (already written by OP 24), `t_logits` and scratch.
- [x] Make the merged record the `cp_chain_to_talker_rec` used by `synthesize` when
      `t_on_gpu`; keep the un-merged chain for `predict_frame`'s capture path.
- [x] Verify `cargo check --locked -p model --lib`.

## Task 3: loop rewiring and verification

- [x] In `synthesize`, on the merged path: before each frame submit, write only the per-frame
      inputs the GPU cannot derive (`cp_rng_u`, the repetition list; `t_rng_u`), then one
      `submit_recorded(cp_chain_with_talker_rec)`, then one read of `cp_codes_out` (16 u32).
- [x] Remove the separate Talker submit + state write + logits/id read on this path.
- [x] Run `cargo test --release --locked -p model --lib qwen3_tts_vk::tests` (3 tests).
- [x] Run `LUNATIC_REQUIRE_GPU=1 cargo test --release --locked -p lunatic-tts --test live vulkan_tests -- --include-ignored`
      with `QWEN3_TTS_DIR` set: synthetic F16/Q8 parity, prefix cache, cancellation, real-checkpoint
      greedy parity `1e-6`.
- [x] `cargo build --release --locked --bin lunatic-local` and measure with
      `LUNATIC_TTS_TIMING=1 ... speak ... --chunk-frames 8`, 3 runs before (commit `4eadd2b`) and
      3 after: report Talker ms/token, Predictor ms/frame and RTF.

## Task 4: document and commit

- [x] Add measured numbers to the spec's follow-up section and to the Intel line in `AGENTS.md`
      and `docs/BENCHMARKS.md`.
- [x] Commit: `perf(tts,vulkan): one GPU submission per frame on the fast path`.
