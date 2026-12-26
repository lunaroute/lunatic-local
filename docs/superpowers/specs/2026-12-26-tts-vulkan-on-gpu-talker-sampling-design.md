# Qwen3-TTS Vulkan: on-GPU Talker C0 sampling (2026-12-26)

## Intent

Remove the per-token host round-trip in the Qwen3-TTS-12Hz Vulkan Talker decode so a frame no longer
reads 12 KB of logits back to the CPU, fences, samples on the host and writes the next embedding.
Measured on Intel Arc B390 (`Qwen3-TTS-12Hz-0.6B-CustomVoice`, `q8_0`, 131 frames): Talker decode is
11.3 ms/token in the engine but 6.45 ms as a GPU-only replay, so ~5 ms/token is host sync and
readback. The Code Predictor frame is already one recorded submission including its sampler; the
Talker is the last stage that still talks to the host every token.

## Approaches

1. **Widen the existing OP 21 sampler to the Talker vocab and reuse it.** Rejected: OP 21 cannot
   express the Talker's `[vocab-1024, vocab)` suppression window or the signed repetition penalty,
   and changing it would alter the Code Predictor kernel that already has parity coverage.
2. **XMX cooperative-matrix GEMV for the linear layers.** Rejected by measurement: at `M = 1` the
   `qwen4_mm` 8×16×16 kernel ran 5–13× slower than the scalar GEMV on the real Talker shapes
   (0.13–0.37 ms vs 0.013–0.040 ms); the scalar GEMV already streams weights at ~70 GB/s in-engine.
3. **A Talker-specific sampler op recorded into the decode chain (chosen).** Keeps the host path as a
   fallback for greedy-free full-vocabulary sampling and logits capture, the same split the Code
   Predictor uses.

## Design

- **OP 31 (`TTS_OP_TALKER_SAMPLER`)** in `crates/vk/shaders/tts_sampler.comp`, compiled only for
  workgroup size 256. Each thread holds up to 12 logits (`TID + j*256`, vocab ≤ 3072) in registers.
  On load, indices in `[vocab - 1024, vocab)` other than `codec_eos_token_id` become `-inf`; indices
  listed in the repetition buffer get the signed penalty (divide a positive logit, multiply a
  negative one) exactly once per unique id, matching `apply_talker_masks`.
  Greedy (`inv_temp == 0`) is one reduction pass with the lowest-index tie-break. Sampled mode runs
  `1..=64` top-k passes with the double-buffered per-subgroup maxima, then temperature, optional
  `top_p` and a draw from `rng_u`, identical to OP 21 and to `sample_logits`.
  Buffers: `[logits(f32), cfg(SampleCfg), rng_u(f32), out(uint)]`, binding 5 holds the repetition
  list (`u32: [count, ids...]`) and `pc.n0 = eos_id`, `pc.n1 = out_slot`, `pc.n2 = vocab`.
- **Engine (`crates/model/src/qwen3_tts_vk.rs`):** when the request is greedy or has
  `1..=64 <= 64` top-k and no logits capture, `t_decode_rec` is followed in the same submission by
  OP 31 and then the existing OP 24 `NEXT_EMBED`, writing the next Talker input into `t_x` from the
  sampled C0, the Talker pad embedding and the residual codec codes of the frame just produced. The
  host reads only the 4-byte `c0` and appends it to the repetition list buffer. Other requests keep
  the current host path (`apply_talker_masks` + `sample_logits`), so behaviour is unchanged for
  them.
- **`SampleCfg`** gains nothing; `vocab` carries the Talker vocab. The repetition list is a 65-word
  GPU buffer rewritten each frame with one `write_buf_at`.

## Result (measured on the B390, `q8_0`, 127 frames)

Correct and verified, but **no speedup**: RTF stays ~0.41 (`--chunk-frames 8`). Probing the
Talker decode showed the 12 KB logit readback costs essentially nothing — a submit plus a 4-byte
id read measures 6.6 ms/token against 6.5–8.5 ms for a GPU-only replay — so the earlier ~5 ms/token
estimate for host overhead was wrong. The remaining gap to the 11.3 ms/token seen in-engine is the
Talker submission starting right after the 17 ms Code Predictor chain with host writes in between
(pipeline cold start), which the next change should address by recording the Talker decode inside
the Code Predictor's single per-frame submission (it already ends by writing the Talker's next
input). Kept as the base for that work because it makes the sampled path's host work minimal.

Sampled-mode parity note: the host draws in f64 and the kernel in f32, so over 3072 candidates the
uniform can land on a neighbouring weight; greedy is exact, sampled draws stay inside the host's
top-k set (the unit test asserts this).

## Follow-up: one submission per frame (measured on the B390, `q8_0`, `--chunk-frames 8`, 127 frames)

The Talker decode (ending in OP 31 and the new OP 32, which advances its `FrameState`) is now
submitted directly behind the Code Predictor chain in one `submit_recorded_pair`, with a leading
cross-command-buffer barrier (`record_items_continuation`) so it sees OP 24's Talker input. The
host reads the 16 frame codes once per submission; slot 0 already holds the next frame's C0. Fair
A/B, fresh builds, 3 runs each: total 4.25 s -> 4.07 s (**RTF 0.418 -> 0.401**), TTFA ~0.42 s ->
~0.36 s. The second submission per frame cost ~1.4 ms, less than the ~5 ms the replay probe
suggested. Output is frame-for-frame identical to the CPU oracle on the synthetic checkpoint
(cosine 0.999999) and real-checkpoint greedy parity stays `1e-6`.

## Non-goals

Changing the Code Predictor sampler, changing sampling semantics or seeds, removing the host
fallback, CPU/Metal/CUDA engines, Q4 Talker weights.

## Verification

- Unit test (GPU, skipped without a 32-lane Vulkan device): OP 31 against
  `apply_talker_masks + sample_logits` on pseudo-random logits over the real 3072 vocab, for
  greedy, `xvec_default` sampling with fixed seeds, suppression-window and repetition-penalty cases;
  greedy must match exactly, sampled draws must match for identical seeds.
- `cargo test --locked -p lunatic-tts --test live vulkan_tests` (synthetic checkpoint F16/Q8 parity,
  prefix cache, cancellation).
- Real checkpoint `vulkan_real_checkpoint_greedy_matches_cpu_oracle` must still report `1e-6`.
- `speak` before/after with `LUNATIC_TTS_TIMING=1` on the B390: Talker ms and RTF (see Result).
