# Nemotron-3-Diarization in lunatic-local — design (2026-12-21)

## Intent

Speaker diarisation ("who spoke when") inside lunatic-local, so that a local transcription
comes back with speaker turns and nothing else needs to be installed. Nat's first use is
`ytx --local` (`~/Source/ytx`): today it relies on AssemblyAI because its output is built on
speaker turns and no local speech engine on Metal labels speakers. It is also a
contribution to lunatic-local, which has diarisation only inside the CUDA-only
Nemotron-3.5-Transcribe-30B engine. The work must be fast on Apple Silicon, and the
optimisation is part of the deliverable.

## Goals

1. A diarisation engine for `nvidia/nemotron-3-diarization` (Hugging Face `model.safetensors`,
   ungated, OpenMDW-1.1) in `lunatic-asr`. It runs on Metal through the shared GPU layer and
   returns per-speaker activity for a whole recording, of any length.
2. A CLI that diarises a file and writes RTTM or JSON.
3. Transcription with speakers. The CLI transcription command and the HTTP transcription
   server can load a diariser next to the ASR model, and then label each word, and each
   speaker turn, with a speaker.
4. Numbers that match the reference implementation, and accuracy that is close to the
   model card's on public data.
5. Measured, tuned speed on the M4 Max. A benchmark records the cost of every stage, and a
   tuning pass ports the hottest kernels to native Metal, keeping only the ports that measure
   faster.
6. A PR-ready branch for `lunaroute/lunatic-local` in the repo's house style: README row,
   recipe, BENCHMARKS entry, tests.

## Non-goals

- Live or low-latency streaming (the model's 0.32-1.04 s modes). Offline only (30.4 s mode).
- Overlap-aware transcription (NVIDIA's one-ASR-stream-per-speaker pipeline). Each word gets
  one speaker.
- Naming speakers, or matching speakers across files.
- More than 8 speakers (the model's limit).
- Running or tuning on CUDA or Vulkan. No Linux GPU is available to test on, so the
  catalog and `probe` list diarisation for Metal only. No GLSL kernels are written: the
  diariser's kernels are native Metal only, and the engine and its CLI/server options are
  compiled only for macOS, as text-to-speech is. Vulkan is a follow-up.
- Changing `ytx`. Its `--local` work (local-inference plan, Task 11) will call the server
  this adds.
- A separate diarisation-only HTTP endpoint. The CLI covers diarisation on its own; the
  server adds speakers to transcriptions.

## Anti-goals

- A port that runs but disagrees with the reference implementation. Parity is checked
  frame by frame before any accuracy or speed number is reported.
- Speed claims without measurement. Every tuning step keeps a before/after number from the
  same file, on the same build, with the same settings.
- Breaking or slowing the existing ASR engines or the server's existing responses. A
  request without diarisation gets exactly the response it gets today.
- Code Eran would not take: a second GPU stack, Python at runtime, new heavy dependencies.

## Facts the design rests on

- **Model** (`config.json` and `model.safetensors` header, read 2026-12-21; 417 F32 tensors,
  397 MB):
  - Input: 16 kHz mono, 128-bin log-mel at a 10 ms hop. The Transformers converter builds
    the feature extractor as `NemotronAsrStreamingFeatureExtractor` with `normalize`
    "NA", that is raw log-mel.
  - Embedder: 8 consecutive mel frames stacked (1024 values) and projected to 512 with no
    bias (`model.audio_tower.embedder.projection.weight [512,1024]`). One encoder frame is
    80 ms.
  - `input_layer_norm`, then 31 pre-norm transformer layers. Each layer has LayerNorm →
    multi-head attention (8 heads × 64, RoPE θ=10000 on the full head, q/k/v without bias,
    o with bias, bidirectional) → residual, then LayerNorm → fc1 2048 → GELU → fc2 →
    residual. A final `layer_norm` follows.
  - Head: `proj` 512→192, then a sub-pixel upsampler (Conv1d 192→1536, k=3, pad 1,
    reshaped to 8 × 192 per encoder frame, giving 10 ms frames), then ReLU → dense 192 →
    ReLU → `out_proj` 192→8. Sigmoid gives each speaker's activity. Speakers are numbered
    in order of first appearance.
  - `silence_embeds [512]` fills reserved slots of the compressed speaker cache.
- **Long audio** (Transformers `modeling_nemotron3_diarization.py`, class
  `Nemotron3DiarizationSpeakerCache` and the offline branch of
  `Nemotron3DiarizationForAudioFrameClassification.forward`):
  - The recording is embedded once, then split into chunks of 340 encoder frames with 40
    frames of look-ahead and no look-back.
  - Each step runs the full encoder over [speaker cache (≤264 frames), FIFO (≤40 frames),
    chunk, look-ahead]. Positions restart at 0 every step.
  - The chunk's embeddings (the projected inputs, not the encoder outputs) enter the FIFO.
    When it overflows, at least 300 of the oldest frames move to the speaker cache.
  - When the cache exceeds 264 frames it is compressed. Each frame gets a per-speaker
    score from its probabilities (threshold 0.25; minimum-positive rate 0.5; a 0.05 boost
    for the newest frames; strong and weak top-k boosts at rates 0.75 and 1.5). The top 264
    (frame, speaker) pairs are kept, grouped by speaker in original order, with 1 silence
    slot per speaker.
  - Only the chunk's own 10 ms logits are kept as output.
  - These offline settings (FIFO 40, update period 300) are the top-level `config.json`
    values. The `streaming_config` values (264/222) belong to the streaming modes and are
    not used.
- **Published accuracy** (model card, offline 30.4 s mode, overlap included): AMI MHM
  9.25%, AMI SDM 11.14%, DIHARD III 12.73%, all with 0 s collar; CALLHOME part 2 9.10% with
  0.25 s collar. AMI references are the forced-alignment RTTMs from
  `nttcslab-sp/diar-forced-alignment`.
- **lunatic-local today** (`main` at `0628c0f`):
  - Speech engines live in `crates/model/src/*_gpu.rs` on the `vk` GPU layer. On macOS
    their kernels are native Metal only (`crates/vk/metal_shaders/{cohere_asr,nemotron_asr,
    whisper}_ops.metal`, built as "macOS-only native Metal shaders" at
    `crates/kernels/build.rs:187`). Separate, smaller GLSL files in `crates/vk/shaders/`
    serve Vulkan (Cohere: 1,121 lines of Metal against 333 of GLSL). `AGENTS.md` invariant 6
    requires the Metal and GLSL shader sets to stay in lockstep. Text-to-speech shipped
    Metal-only with "Linux Vulkan/CUDA TTS GPU kernels … deferred to follow-up PRs"
    (`AGENTS.md`).
  - A GLSL→Metal translation path (`compile_glsl_to_lmtl`) exists. Every kernel that went
    through it has since been ported to native Metal except `glimmer_ops`, f16 arithmetic
    has never gone through it, its macOS glslang call has no `#include` handler, and
    cooperative-matrix GLSL becomes an empty kernel on Mac (`build.rs:147-152`, ~334, ~370).
  - Two GPU engines can live in one process: on Metal every `vk::Gpu::new()` shares one
    process-wide device (`crates/vk/src/metal.rs:351-366`), and `perf_tts` already runs the
    TTS and ASR engines side by side. `serve_asr_http` takes a single engine behind one
    mutex (`crates/cli/src/asr_http.rs:171-178`).
  - The Rust toolchain on this Mac does not start: Homebrew's `rustc` 1.98.1 links LLVM
    22.1.8, which needs `libz3.4.16.dylib`, but `z3` was upgraded to 5.1.0. `brew outdated`
    lists `rust`, `llvm` and `z3`. The repo pins no toolchain; CI uses rustup stable.
  - `MelFrontend::extract_raw` (`crates/model/src/cohere_audio.rs`) already computes raw
    128-bin log-mel for Nemotron ASR, with the same parameters (512 FFT, 400 window,
    160 hop, 0.97 pre-emphasis, 2^-24 guard).
  - Word times are exact for Cohere (cross-attention DTW) and Nemotron ASR 0.6B (RNN-T
    frames, 80 ms). They are estimated for Whisper. Responses carry this as
    `timestamps_exact` (`crates/cli/src/asr_http.rs`).
  - The same network shape already runs on CUDA as the diariser branch of
    Nemotron-3.5-Transcribe's encoder (`PeeConfig`, `crates/cuda/src/nemotron_transcribe.rs`).
    It has no speaker cache.
  - CI builds and tests on Linux (Vulkan, glslc) and macOS 15 (Metal) (`.github/workflows/ci.yml`).
- **Machine:** M4 Max, 64 GB, 51.8 GiB Metal budget, shared with Qwen4 on lunatic-local
  (28.5 GiB). The diariser's weights are about 200 MB at f16.

## Approaches considered

**Model.** Nemotron-3-Diarization vs Streaming Sortformer 4spk-v2 vs pyannote community-1
vs porting all of Nemotron-3.5-Transcribe-30B. Sortformer v2 handles 4 speakers, ships only
`.nemo`/GGUF, and has worse published accuracy than Nemotron-3-Diarization on every set
both report. pyannote is gated, needs three network types and a clustering stage that the
repo lacks, and reports worse accuracy. Transcribe-30B is about 20 GiB and cannot sit beside
Qwen4. **Nat chose Nemotron-3-Diarization.**

**Build.** (1) native Metal kernels plus GLSL kernels for Vulkan, kept in lockstep as
`AGENTS.md` requires; (2) native Metal only, Vulkan deferred to a follow-up as
text-to-speech did; (3) GLSL written once and translated for Metal, with native ports for
the hot kernels; (4) CPU only. **Nat chose (2).** Every kernel in the PR runs on real
hardware, it is the precedent `AGENTS.md` records for text-to-speech, and the Metal kernels
are the ones being tuned. Nat had first chosen a "write once in GLSL" approach on a wrong
description of the speech engines; this choice replaces it.

## Design

### Engine (`lunatic-asr`, `crates/model`)

- `Nemotron3DiarConfig` parses `config.json` (`model_type` "nemotron3_diarization"). The
  safetensors loader reads the 417 tensors, converts them to f16 (default) or q8_0 for the
  matrix weights (`--quant`, as the ASR engines do), and keeps the norms, biases,
  `silence_embeds` and head in f32 where precision needs it. The model directory is
  detected by `model_type`, as the ASR checkpoints are.
- Frontend: `MelFrontend::extract_raw`, if the reference check (below) shows it matches
  `NemotronAsrStreamingFeatureExtractor` on the same audio. Otherwise a variant is added.
- GPU encoder: one step per chunk over a sequence of at most 264 + 40 + 340 + 40 = 684
  frames. It runs the embedding projection, the 31 layers and the head in one recorded
  command buffer per step, if the GPU layer allows. Kernels from the existing ASR shaders
  are reused where their maths is the same (LayerNorm, GEMM, bias and residual,
  attention). The model's GELU is the exact erf form; Whisper's Metal GELU is the tanh
  approximation, so it is not reused (the only erf GELU in the repo is in `vit_ops`).
  New kernels go in one diariser ops file, covering RoPE on q/k, erf GELU, the sub-pixel
  upsampler and the head. The new kernels are native Metal in `crates/vk/metal_shaders/`, built like the
  speech engines' macOS-only shaders (`build.rs:187`).
- Speaker cache, FIFO and compression run on the CPU in Rust, following the reference
  line for line. Per step this is at most about 650 × 8 scores and a top-k, which is small
  next to the encoder. Only the speaker probabilities pooled to 80 ms come back from the
  GPU. The embeddings stay resident, and the cache and FIFO are gathered on the GPU from
  the indices the CPU picks.
- Output: `DiarResult { frame_s: 0.01, probs: Vec<[f32; 8]>, segments: Vec<Segment
  { speaker, start, end }> , timing }`. Segments use the reference post-processing
  (`extract_speaker_dict`, threshold 0.5). Unused speaker slots are dropped and the rest
  are renumbered 0..n in order of first appearance.
- Public API: `lunatic_asr::Diarizer::load(dir, device, fmt)` and
  `Diarizer::diarize(&mut self, pcm_16k: &[f32]) -> Result<DiarResult>`.

### Words to speakers

- `assign_speakers(words, &DiarResult) -> Vec<Option<usize>>`. Each word takes the speaker
  with the largest summed probability over the word's span. A word with no speaker above
  threshold in its span takes the nearest speech segment's speaker within 0.5 s, otherwise
  none.
- Speaker turns are consecutive words with the same speaker.
- This needs real word times, so it is decided by model family before any work starts:
  Cohere and Nemotron ASR qualify, Whisper does not (its word times are estimated). A
  diarised request to a Whisper server gets HTTP 400 saying why, and the CLI exits with
  the same message. Each refusal is logged with the model name. A Cohere chunk that
  produced text but no aligned words gets estimated word times for that chunk only, and
  the response's `timestamps_exact` stays false, as today.

### CLI and server

- `lunatic-local diarize <diar_dir> <audio> [--format rttm|json] [--quant f16|q8_0]
  [--threshold 0.5]`. It decodes audio the same way `transcribe` does, prints timing to
  stderr, and writes RTTM (`SPEAKER <file> 1 <start> <dur> <NA> <NA> spk<N> <NA> <NA>`) or
  JSON.
- `lunatic-local transcribe <asr_dir> --diarizer <diar_dir> <audio>`: the transcript with
  `Speaker N:` turns (text), or verbose JSON as below.
- `lunatic-local serve <asr_dir> --diarizer <diar_dir>`: both engines stay loaded in one
  process, behind the server's one lock, so requests run one at a time. Speakers are
  letters (`A`, `B`, … in order of first appearance) everywhere, matching OpenAI and the
  `Speaker A:` turns `ytx` writes.
  - `response_format=diarized_json` returns OpenAI's schema exactly (openai-python
    `types/audio/transcription_diarized*.py`): top-level `task: "transcribe"`, `duration`,
    `text`, `segments` and `usage: {type: "duration", seconds}`. Each segment is one
    speaker turn: `{type: "transcript.text.segment", id: "seg_<n>", start, end, speaker,
    text}`. The extra top-level fields `words` (each with `speaker`) and `speakers` (a
    count) are added; OpenAI clients ignore them.
  - `response_format=verbose_json` with form field `diarize=true` returns today's verbose
    JSON with `speaker` on each word, `segments` as one entry per speaker turn (`id, start,
    end, speaker, text`), a top-level `speakers` count and `usage.diar_ms`.
  - Requests without either are unchanged. Without `--diarizer`, a diarised request
    returns 400, logged with the request's model name.
  - OpenAI's `chunking_strategy`, `known_speaker_names` and `known_speaker_references`
    are accepted and ignored (no speaker naming in this version).
- `perf_diar` (macOS): times mel, embedding, encoder per step, head and cache, plus the
  total, for a given file. It reports RTFx and peak GPU memory. With `--parity <npz>` it
  compares the 10 ms probabilities against reference output.

### Testing

All live tests read model and data paths from environment variables and skip with a clear
message when they are unset, like `crates/lunatic-asr/tests/live.rs`.

1. **Reference parity.** In a Python 3.13 venv with transformers 5.27.1 (whose
   integration test checks these speaker probabilities against NVIDIA's NeMo output to
   within 0.001 on a 97.6 s clip), run the Transformers implementation on CPU in
   f32 on four clips: 10 s single speaker, 2 minutes with two speakers, one AMI meeting
   (~35 min), and 5 s of silence. Any clip over one chunk (27.2 s) compresses the speaker
   cache at its first step, and later steps compress again. Compression is a top-k over
   scores that tie closely when a speaker is confidently active, so a correct f16 port may
   keep different frames from the reference and then attend to a different cache.
   Parity is therefore checked at three levels (Claude's call):
   - **Per step, teacher-forced.** The dump saves each step's inputs (cache and FIFO
     contents, kept indices) and outputs. The Rust run is fed the reference's cache and
     FIFO at every step. Its 10 ms probabilities must be within 0.02 of the reference
     everywhere at f16, and within 0.05 at q8_0. The mel must be within 1e-4.
   - **Speaker cache.** A CPU unit test replays the reference's step probabilities
     through the Rust compression and must keep the same frames, since the inputs are
     identical. Where scores tie exactly (saturated probabilities score exactly ln 2), any
     selection with the same multiset of scores counts as a match, because the reference's
     `torch.topk(sorted=False)` does not define an order among ties.
   - **End to end, free-running.** On the clips that never compress (10 s, silence), the
     same 0.02/0.05 bounds hold. On the 2-minute and AMI clips, frames are binarised at
     0.5 and speakers mapped to the reference's by best match. At least 98% of speech
     frames must agree, and DER against the reference labels must be under 2%.
   The venv and the dump script live in `tools/diar_reference/`. The dumped arrays are
   not committed.
2. **Accuracy.** Score DER (0 s collar, overlap included) on the AMI Mix-Headset test set
   with the forced-alignment references from `nttcslab-sp/diar-forced-alignment`. The
   scorer is `pyannote.metrics` in the same venv. The gate is fidelity: on the same files
   and scorer, the port's DER is within 0.5 points of the Transformers model's. The card's
   9.25% is reported next to both, not gated on. If Transformers lands more than 1.5 points
   from 9.25%, the scoring setup gets one attempt at matching NVIDIA's (their UEM and
   meeting list), and the outcome is recorded as is (Claude's call).
3. **Nat's recordings.** The references are AssemblyAI's speaker turns, already stored
   by `ytx` in `~/Obsidian/Wiki/raw/`. Nothing is re-sent to AssemblyAI. The audio is
   downloaded again from the YouTube link in each file. The episodes are:
   - `why-lisp-thrives-in-the-age-of-ai-with-cameron-barr.md` (2 speakers, 185 turns);
   - `agentics-spotlight-skills-harnesses-agent-identity-part-1-amol-kapoor-jesse.md`
     (3 speakers, 381 turns);
   - `distributed-databases-with-peter-mattis.md` (3 speakers, 361 turns).

   Each is transcribed with Cohere and diarised. The local words are aligned to
   AssemblyAI's words by text, then speakers are mapped by best match. The score is the
   share of aligned words with the same speaker. Two files must come back as one
   speaker: `~/Source/local-inference/nat-reference.wav` (Nat's voice memo, 31 s) and one
   long single-speaker talk that `ytx` transcribed without speaker labels.
4. **Server.** A live test sends a two-speaker clip to `serve --diarizer` and checks that
   the words carry speakers and that the speaker turns alternate. A request without
   `diarize` must give the same output as today's, with the per-run timing fields in
   `usage` masked out. A Whisper server must refuse a
   diarised request with 400.
5. **Long audio.** A 60+ minute file finishes and returns output covering the whole
   file. Memory grows with length (whole-file mel, embeddings and probabilities, roughly
   300 MB per hour by estimate); the test records peak memory for a 100-minute file.

### Performance

- Baseline: `perf_diar` on a 60-minute file, with and without Qwen4 loaded, at f16 and
  q8_0. Cohere Transcribe Full on the same file is the yardstick, since diarising must not
  cost more than the transcription it labels. The Transformers model on MPS is a second
  point of comparison.
- Tuning loop: profile → port the top kernel to native Metal (or fuse kernels, or cut
  readbacks) → re-run parity → re-measure → keep only if faster. Likely candidates are
  attention over 684 frames, the GEMMs, and fused LayerNorm/GELU/residual. Each kept change
  records its before/after in the run log.
- Done: no remaining candidate is worth more than about 5% of diarisation time, or
  diarisation runs at under 10% of Cohere Full's time on the same file, whichever comes
  first.

### Documentation and contribution

- README speech row, a `recipes/nemotron-3-diarization/` Apple Silicon recipe (setup,
  commands, measured numbers), a BENCHMARKS entry, and a CONTRIBUTORS line for Nat.
- Work stays on `feat/nemotron-3-diarization` in `~/Source/lunatic-local`. Before the PR,
  the macOS CI steps are run locally. Nothing public happens until the end: in one step Nat approves the PR text,
  the fork is created under his GitHub account (`njt`, which has no push access
  upstream), the branch is pushed, and the PR is opened (Claude's call).

### Downloads

Approving this design approves these downloads:

- `nvidia/nemotron-3-diarization`: `config.json`, `model.safetensors` (397 MB) and the
  preprocessor config, from Hugging Face, into `~/Models/asr/nemotron-3-diarization/`.
- Python packages for the reference venv: `torch`, Transformers from source,
  `pyannote.metrics`.
- AMI Mix-Headset test-set audio from the University of Edinburgh AMI corpus site
  (about 1 GB, estimated), plus the forced-alignment RTTMs from
  `nttcslab-sp/diar-forced-alignment` on GitHub.
- The audio of the four YouTube talks above, through `yt-dlp` as `ytx` does (about
  50-100 MB each).

## Left to the builder

- Module, shader and op names; how many kernels are reused or new; buffer layout.
- Whether the cache and FIFO gather happens on the GPU or through a small upload, decided
  by measurement.
- Venv layout and how the reference arrays are stored.
- The order of work, once parity comes before tuning.
