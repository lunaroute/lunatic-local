# Intel XMX ASR implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline.

**Goal:** Run the five speech checkpoints on Xe without changing existing backends. **Stack:** Rust/Vulkan GLSL. **Architecture:** dispatch a dedicated 8×16×16 attention kernel via `pipe_cohere_op_spec`, shared by Whisper; retain existing relative attention for Nemotron. Test first, starting with unsupported-device failure.

- [x] Extend `crates/kernels/tests/asr_ops.rs` and device checks. Compare tiny inputs, partial tiles and D=64/96/160 against CPU. Wire the Xe shader in `kernels/build.rs`, `kernels/src/cohere_asr.rs` and `model/src/cohere_asr_gpu.rs`.
- [x] Validate Whisper Turbo on the reference clip and test HTTP.
- [x] Validate Cohere Nano and Full, including tiled Q4_1 projections.
- [x] Validate Nemotron 3.5 relative attention and streaming-model transcription.
- [x] Validate Whisper Large v3. Check all five against normalized reference words and time cold vs cached runs.
- [x] Align `cli/src/probe.rs` with hardware selection, document scope and timings, run locked release suite and review changes.

## B390 verification

- Q4_1 CLI: all five checkpoints matched all 42 normalized words across `jfk.wav` and SpeechBrain `tests/samples/ASR/{spk1_snt1,spk2_snt2,spk2_snt4}.wav` (references: `tests/samples/annotation/ASR_train.json`). HTTP: six requests per model on JFK, exact normalized words. See README for load and HTTP results.
- Three alternating pairs, five warm runs per condition: 64×64 vs 128×128 Cohere Full on 138 frames reduced median latency from 154.84 to 126.46 ms. Retain 128×128 for longer clips (275 frames: 281.19 vs 277.32 ms, noisy) and Whisper Turbo (64×64 regressed 228 to 250 ms).
- `LUNATIC_REQUIRE_GPU=1 cargo test --release --locked -p kernels --test asr_ops -- --test-threads=1`: 4 passed. Locked release suite: 230 passed, 39 ignored. Other GPUs not tested.