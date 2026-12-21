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

- **Validation spike** (2026-12-21, the Transformers model run on the four talks, the
  memo and 6 AMI meetings; report kept outside the repo, tooling in `tools/diar_reference/`).
  "Spike A1" and so on below refer to its measurements:
  - A1, speaker identity over 44–103 minute files: held (word agreement with AssemblyAI
    98.89–99.79%, constant speaker mapping).
  - A2, f16 run free against f32: at least 98.90% frame agreement on all 11 files; q8_0
    weights failed one.
  - A3, per-step error with the reference's cache fed in: f16 at most 0.0181; q8_0 0.107.
  - A5, AMI accuracy: 8.46% DER pooled over 6 of 16 test meetings.
  - A6, Cohere word timing at speaker changes: median 110–200 ms, p90 312–522 ms per
    meeting, no early or late bias.
  - A7, single speaker: the memo and the 62-minute talk each gave exactly one speaker.
  - A17, reference speed: 1,064× real time (PyTorch f16, Apple GPU).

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
  safetensors loader reads the 417 tensors, converts the matrix weights to f16 (about 200 MB), and keeps the norms, biases,
  `silence_embeds` and head in f32. There is no q8_0 option: with q8_0-rounded weights,
  one of the 11 spike files split its host across two speakers from minute 39.5 (spike
  A2), and per-step error reached 0.107 against a 0.05 bound (spike A3). Activations are
  f16 (largest measured 1,151, well inside f16's range), but LayerNorm sums in f32:
  squares over 512 channels reach about 6.8e8 (estimated from that activation). The model directory is
  detected by `model_type`, as the ASR checkpoints are.
- Frontend: `MelFrontend::extract_raw`, if the reference check (below) shows it matches
  `NemotronAsrStreamingFeatureExtractor` on the same audio. Otherwise a variant is added.
  The mel is computed one chunk at a time (with the window overlap a centred STFT needs),
  not for the whole file: the Python reference peaks at 7.8–8.2 GB on a 100-minute file,
  and 6.2 GB of that is its whole-file feature extraction (spike A17).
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
  (`extract_speaker_dict`, threshold 0.5). Slots with under 5 s of speech in the whole
  file are then dropped (`--min-speaker-s`, default 5), unless no slot reaches it, in which
  case the slot with the most speech is kept (pure silence gives no speakers). In the spike, multi-speaker files
  produced spurious slots of at most 3.5 s (2 of 11 files) and the smallest real speaker
  had 8.2 s; dropping them moved pooled AMI DER from 8.46% to 8.44%. Two cases are thin
  evidence, so 5 s is a starting value. The remaining slots are lettered A, B, … in order
  of first appearance.
- Public API: `lunatic_asr::Diarizer::load(dir, device)` and
  `Diarizer::diarize(&mut self, pcm_16k: &[f32]) -> Result<DiarResult>`.

### Words to speakers

- `assign_speakers(words, &DiarResult) -> Vec<Option<usize>>`. Each word takes the speaker
  with the largest summed probability over the word's span. A word with no speaker above
  threshold in its span takes the nearest speech segment's speaker within 0.5 s, otherwise
  none.
- Speaker turns are consecutive words with the same speaker. A word with no speaker joins the
  turn before it (or the next turn when it comes first). In responses each word carries its
  turn's speaker, so words and turns agree. A transcript with words where no word has a
  speaker is labelled A throughout, and `speakers` is 1.
- Measured with this rule (spike A1, A6): Cohere's word starts fall a median 110–200 ms
  from the reference speaker change, p90 312–522 ms, with no bias either way, and word
  agreement with AssemblyAI is 98.89–99.79%. Some Cohere words stretch across pauses (up
  to 27.5 s); summing probability over the span still picks the right speaker in the
  spike, so the rule stays as is.
- This needs real word times, so it is decided by model family before any work starts:
  Cohere and Nemotron ASR qualify, Whisper does not (its word times are estimated). A
  diarised request to a Whisper server gets HTTP 400 saying why, and the CLI exits with
  the same message. Each refusal is logged with the model name.
- Labelling matches the engine's words to the transcript text in order. Text with no
  aligned words (a Cohere chunk whose alignment failed, or the whole transcript when there
  are no word times) gets times interpolated, in proportion to characters, between the
  neighbouring aligned words or the start and end of the audio. So every token of the text
  appears in exactly one turn. `timestamps_exact` is what the engine reports, and responses
  without diarisation are unchanged.

### CLI and server

- `lunatic-local diarize <diar_dir> <audio> [--format rttm|json]
  [--threshold 0.5] [--min-speaker-s 5]`. It decodes audio the same way `transcribe` does, prints timing to
  stderr, and writes RTTM (`SPEAKER <file> 1 <start> <dur> <NA> <NA> A <NA> <NA>`, speakers lettered `A`, `B`, ... as everywhere else; whitespace in the file id becomes `_`) or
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
     everywhere. PyTorch's own f16 on Apple's GPU measured 0.0154–0.0181 against f32
     (spike A3), so the bound is achievable but tight. The mel must be within 1e-4 on values above -12 and within 1e-3 overall, because the reference's own f32 output differs from a float64 computation by up to 4.65e-4 on near-silent frames.
   - **Speaker cache.** A CPU unit test replays the reference's step probabilities
     through the Rust compression and must keep the same frames, since the inputs are
     identical. Where scores tie exactly (saturated probabilities score exactly ln 2), any
     selection with the same multiset of scores counts as a match, because the reference's
     `torch.topk(sorted=False)` does not define an order among ties.
   - **End to end, free-running.** On the clips that never compress (10 s, silence), the
     same 0.02 bound holds. On the 2-minute and AMI clips, frames are binarised at
     0.5 and speakers mapped to the reference's by best match. At least 98% of speech
     frames must agree, and DER against the reference labels must be under 2%. PyTorch
     f16 against f32 measured at least 98.90% and at most 0.98% on all 11 spike files
     (spike A2).
   The reference tooling is in `tools/diar_reference/` (commit `571f8a5`):
   `run_reference.py` (runs the model; f32/f16, CPU or Apple GPU; per-step dumps for
   teacher-forcing), `segments.py`, `score.py` and `compare_words.py`. The venv and the
   dumped arrays are not committed.
2. **Accuracy.** Score DER (0 s collar, overlap included) on the AMI Mix-Headset test set
   with the forced-alignment references from `nttcslab-sp/diar-forced-alignment`. The
   scorer is `pyannote.metrics` in the same venv. The gate is fidelity: on the same files
   and scorer, the port's DER is within 0.5 points of the Transformers model's. The card's
   9.25% is reported next to both, not gated on. The Transformers model measured 8.46%
   pooled on 6 of the 16 test meetings (spike A5). The audio comes from the Hugging Face
   copy of the AMI test set (`diarizers-community/ami`, `ihm` = Mix-Headset, CC-BY-4.0),
   because the Edinburgh mirror's audio path returned HTTP 503.
3. **Nat's recordings.** The references are AssemblyAI's speaker turns, already stored
   by `ytx` in `~/Obsidian/Wiki/raw/`. Nothing is re-sent to AssemblyAI. The audio is
   downloaded again from the YouTube link in each file. The episodes are:
   - `why-lisp-thrives-in-the-age-of-ai-with-cameron-barr.md` (2 speakers, 185 turns);
   - `agentics-spotlight-skills-harnesses-agent-identity-part-1-amol-kapoor-jesse.md`
     (3 speakers, 381 turns);
   - `distributed-databases-with-peter-mattis.md` (3 speakers, 361 turns).

   Each is transcribed with Cohere and diarised. The local words are aligned to
   AssemblyAI's words by text, then speakers are mapped by best match. The score is the
   share of aligned words with the same speaker, overall and per 10-minute window. The
   Transformers model measured 99.79% (Lisp), 98.89% (Agentics) and 99.19% (Distributed
   Databases, where AssemblyAI labels the host as two speakers, B and C, so B and C
   both map to the host), with every window at least 98.5% and no change of mapping
   within a file (spike A1). The port must stay within 0.5 points of these. Two files must come back as one
   speaker: `~/Source/local-inference/nat-reference.wav` (Nat's voice memo, 31 s) and one
   long single-speaker talk that `ytx` transcribed without speaker labels.
4. **Server.** A live test sends a two-speaker clip to `serve --diarizer` and checks that
   the words carry speakers and that the speaker turns alternate. A request without
   `diarize` must give the same output as today's, with the per-run timing fields in
   `usage` masked out. A Whisper server must refuse a
   diarised request with 400.
5. **Long audio.** A 100-minute file finishes and returns output covering the whole
   file. With the mel computed per chunk, what grows with length is the embeddings and
   probabilities, roughly 60–100 MB per hour by estimate; the test records peak memory
   for the 100-minute file and fails above 1 GB.

### Performance

- Measured yardsticks on the 99.7-minute Lisp episode (spike A17):
  - PyTorch on Apple's GPU, f16: 5.63 s (1,064× real time); f32: 6.64 s (901×); CPU f32:
    27.3 s (219×).
  - Cohere Transcribe Full on lunatic-local Metal, same file: 79.7 s (75× real time), so
    the diariser costs about 7% of transcription even in Python.
- Baseline: `perf_diar` on the same file, with and without Qwen4 loaded.
- Tuning loop: profile → port the top kernel to native Metal (or fuse kernels, or cut
  readbacks) → re-run parity → re-measure → keep only if faster. Likely candidates are
  attention over 684 frames, the GEMMs, and fused LayerNorm/GELU/residual. Each kept change
  records its before/after in the run log.
- Done: the port is faster than PyTorch f16 on Apple's GPU on the same file (under
  5.63 s per 100 minutes), and no profiled candidate remains worth more than about 5% of
  diarisation time.

### Documentation and contribution

- README speech row, a `recipes/nemotron-3-diarization/` Apple Silicon recipe (setup,
  commands, measured numbers), a BENCHMARKS entry, and a CONTRIBUTORS line for Nat.
- Work stays on `feat/nemotron-3-diarization` in `~/Source/lunatic-local`. Before the PR,
  the macOS CI steps are run locally. Nothing public happens until the end: in one step Nat approves the PR text,
  the fork is created under his GitHub account (`njt`, which has no push access
  upstream), the branch is pushed, and the PR is opened (Claude's call).

### Downloads

Downloads used by the work:

- `nvidia/nemotron-3-diarization`: `config.json`, `model.safetensors` (397 MB) and the
  preprocessor config, from Hugging Face, into `~/Models/asr/nemotron-3-diarization/`.
- `CohereLabs/cohere-transcribe-2.0` (4.3 GB) into `~/Models/asr/cohere-transcribe-2.0/`.
- Python packages for the reference venv (Python 3.13): torch 2.16.0, transformers
  5.27.1, numpy, safetensors, soundfile, pyannote.metrics, pyarrow (968 MB installed).
- One shard of the AMI test set from `diarizers-community/ami` (295 MB, 6 meetings), plus
  the forced-alignment RTTMs from `nttcslab-sp/diar-forced-alignment` on GitHub.
- The audio of the four YouTube talks above, through `yt-dlp` (593 MB as 16 kHz WAV).
All of these were downloaded for the validation spike on 2026-12-21 with Nat's approval.

## Left to the builder

- Module, shader and op names; how many kernels are reused or new; buffer layout.
- Whether the cache and FIFO gather happens on the GPU or through a small upload, decided
  by measurement.
- Venv layout and how the reference arrays are stored.
- The order of work, once parity comes before tuning.
