# Nemotron-3-Diarization on Metal — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Speaker diarisation with `nvidia/nemotron-3-diarization` on Apple Silicon Metal in lunatic-local: a `diarize` CLI, and speaker-labelled words and turns from `transcribe --diarizer` and `serve --diarizer`, matching the Transformers reference and faster than PyTorch f16 on the same GPU.

**Architecture:** The encoder layer is the Whisper encoder layer with RoPE, no q/v bias and erf GELU, so the GPU engine reuses Whisper's Metal LayerNorm and FlashAttention kernels and the shared `qwen4_mm` f16 GEMM, and adds one small Metal ops file for the rest. The streaming speaker cache runs on the CPU over row *indices*: every cache and FIFO row is a copy of an input embedding or of `silence_embeds`, so the CPU tracks source frame ids and the GPU gathers rows from the resident embeddings. CPU-side code (config, cache, segments, word assignment, reference reader) compiles on every platform; the GPU engine, CLI options and server options compile only on macOS.

**Tech Stack:** Rust (workspace crates `model`, `kernels`, `vk`, `lunatic-asr`, `cli`), native Metal shaders, Python 3.13 + transformers 5.27.1 for the reference only.

**Spec:** `docs/superpowers/specs/2026-12-21-nemotron-3-diarization-design.md` (commit `4110e77`). Read it before any task. The reference implementation is `transformers/models/nemotron3_diarization/` in the reference venv (`modeling_nemotron3_diarization.py`, `processing_nemotron3_diarization.py`).

## Global Constraints

- macOS-only GPU code: every GPU item is behind `#[cfg(all(feature = "vulkan", target_os = "macos"))]` (model crate) or `#[cfg(all(feature = "gpu", target_os = "macos"))]` (lunatic-asr). No GLSL `.comp` file is written. Linux builds must still compile and pass `cargo test --workspace`.
- No new crate dependencies. CI runs with `--locked`. Python is never used at runtime.
- Weights: matrix weights f16 (about 200 MB); norms, biases, `silence_embeds`, and the head's `dense`/`out_proj` in f32. No q8_0 option. LayerNorm sums in f32. Residual stream f32 (as Whisper's `i_enc_h`).
- Offline settings only: chunk 340 encoder frames, right context 40, left context 0, FIFO 40, speaker-cache update period 300 (top-level `config.json`); speaker cache 264, 1 silence slot per speaker, thresholds and boost rates from `streaming_config`. Maximum step length 264 + 40 + 340 + 40 = 684.
- Segments threshold 0.5; slots with under `min_speaker_s` (default 5.0) seconds of speech in the whole file are dropped; remaining slots lettered `A`, `B`, … in order of first appearance.
- Requests and commands without diarisation produce exactly today's output. Timing fields in `usage` are the only bytes allowed to differ.
- Refusals (Whisper model, no `--diarizer`) return HTTP 400 / exit code 2 with a message, and log one stderr line naming the request's model, the engine's model name and family, and the reason.
- Live tests read paths from environment variables and skip with a printed reason when unset, like `crates/lunatic-asr/tests/live.rs`. Variables: `NEMOTRON_DIAR_DIR` (model), `NEMOTRON_DIAR_REF` (reference data root, see Task 1), `COHERE_DIR` (Cohere Transcribe 2.0 Full), `NEMOTRON_DIAR_DATA` (full recordings: `~/.local/share/lunatic-diar/data`).
- Commits: one per task (more if a task says so), `git add -- <paths>` by path, message style of the repo (`area: summary`). No `Co-Authored-By`, `Claude-Session` or "Generated with" lines. No kata ids in commits or code.
- Work on `feat/nemotron-3-diarization` in `~/Source/lunatic-local`. The phases depend on each other in order, so there are no parallel worktrees (Claude's call). Nothing is pushed until Nat approves the PR text.
- Run log: `~/.local/share/lunatic-diar/RUNLOG.md` (outside the repo). Every gate result and every tuning before/after goes there with the commit it was measured on.

## Review Focus

1. **Audio shorter than one encoder frame (under 80 ms), empty audio, and pure silence.** Expect an empty `DiarResult` (no segments, `n_speakers` 0) and, from the server, a valid `diarized_json` with empty `segments`, never a panic or a 500. Tests in Task 8 and Task 11.
2. **Lengths that do not divide evenly**: mel frames not a multiple of 8, a last chunk shorter than 340, a last look-ahead shorter than 40. Expect `probs.len()` to equal the reference's frame count exactly. Test in Task 8 (27.21 s and 27.2 s + 1 sample clips).
3. **Non-16 kHz or stereo input** to `diarize` and to the server. Expect the same decoder as `transcribe` (`decode_audio_16k_mono`), so a 44.1 kHz stereo WAV gives the same speakers as its 16 kHz mono version. Test in Task 10.
4. **Words with no aligned times** (a Cohere chunk with text but no DTW words, or `tm.words` empty). Expect estimated word times for labelling, `timestamps_exact: false`, and still one speaker per word. Test in Task 11.
5. **A diarised request while another request holds the lock**, and a non-diarised request to `serve --diarizer`. Expect requests to run one at a time and the non-diarised response to match a server started without `--diarizer`. Test in Task 12.

---

## Phase A — reference data and CPU pieces

### Task 1: Reference data kit

**Files:**
- Create: `tools/diar_reference/export_raw.py`, `tools/diar_reference/ami_extract.py`, `tools/diar_reference/make_refs.sh`
- Modify: `tools/diar_reference/README.md`, `tools/diar_reference/segments.py`, `tools/diar_reference/score.py` (accept `.npy` probabilities)

**Interfaces:**
- Produces: `$NEMOTRON_DIAR_REF/<clip>/` directories, each an `export_raw.py` output: `index.json` mapping array name → `{"dtype": "f32"|"i32", "shape": [..], "file": "<name>.bin"}` and little-endian raw `.bin` files. Booleans become `i32`, scalars have shape `[]`. Clip directories: `memo10s`, `silence5s`, `lisp2m`, `en2002b` (AMI meeting EN2002b), `odd27_21s`, `odd27_2s1`. Each holds `audio.wav` (the exact clip, 16 kHz mono), `probs` (from `--out`), and the step dump arrays (`step{i:05d}_*` from `--dump-steps --dump-mel`, including `mel`).
- Produces: `.npy` support in `load_probs` (2-D `[n, 8]` float32, `frame_s` 0.01, offset 0).

- [ ] **Step 1: Housekeeping.** Remove the obsolete spike worktree: `git -C ~/Source/lunatic-local worktree remove --force /private/tmp/claude-501/s/818744766794/scratchpad/wt-a10` then `git -C ~/Source/lunatic-local branch -D lb-a10-spike`. Look at `git -C … worktree list` first and stop if it is not the Claude-created `lb-a10-spike` throwaway.
- [ ] **Step 2: Move durable data out of the scratchpad.** `mkdir -p ~/.local/share/lunatic-diar/{data,ref}`; move `scratchpad/data/{yt,ami,nat-reference-16k.wav}` and `scratchpad/spike/out` there (`mv`, not copy). Recreate the venv at `~/.local/share/lunatic-diar/venv` only if the scratchpad one is gone (same pins as the README). Create `RUNLOG.md` with the header `# Nemotron-3-Diarization run log` and a first entry naming the branch head.
- [ ] **Step 3: Write `ami_extract.py`** (from `scratchpad/spike/scripts/ami_extract.py`, the spike's extractor): reads the `diarizers-community/ami` parquet shard and writes one 16 kHz WAV per meeting, naming meetings by matching each row's `timestamps_start` against the forced-alignment RTTMs. `--help` documents both inputs.
- [ ] **Step 4: Write `export_raw.py <in.npz> <out_dir>`** with `--check`, which re-reads every exported array and asserts exact equality with the `.npz`.
- [ ] **Step 5: Write `make_refs.sh`** that builds every clip above with `run_reference.py --device cpu --dtype f32 --dump-steps … --dump-mel --out …` then `export_raw.py --check`. Clips: first 10 s of `nat-reference-16k.wav`; 5 s of zeros; `WhXPEmdNRpA.wav` from 600 s for 120 s (two speakers); `EN2002b.wav` whole; 27.21 s, and 27.2 s plus one sample, of the Lisp file from 600 s. Each clip's audio is written to its directory as `audio.wav`.
- [ ] **Step 6: Run it** with `NEMOTRON_DIAR_REF=~/.local/share/lunatic-diar/ref`. Expected: every `--check` prints OK; `en2002b` has more than 70 steps.
- [ ] **Step 7: Add `.npy` to `load_probs`** in `segments.py` and `score.py`; check `./score.py agree x.npz x.npy` (after `np.save('x.npy', np.load('x.npz')['probs'])`) prints 100% agreement.
- [ ] **Step 8: Commit** the tools and README (`tools: reference export, AMI extractor, reference builder`).

### Task 2: Config and reference reader

**Files:**
- Create: `crates/model/src/nemotron3_diar/mod.rs`, `crates/model/src/nemotron3_diar/refdata.rs`
- Modify: `crates/model/src/lib.rs` (`pub mod nemotron3_diar;`, all platforms)
- Test: `crates/model/tests/nemotron3_diar_cpu.rs`

**Interfaces:**
- Produces (`model::nemotron3_diar`):
  - `pub const MODEL_TYPE: &str = "nemotron3_diarization"; pub const N_SPK: usize = 8; pub const SUBSAMPLE: usize = 8; pub const FRAME_S: f64 = 0.01;`
  - `pub struct Nemotron3DiarConfig { pub hidden: usize, pub layers: usize, pub heads: usize, pub head_dim: usize, pub ffn: usize, pub n_mels: usize, pub rope_theta: f32, pub head_hidden: usize, pub chunk_len: usize, pub right_ctx: usize, pub fifo_len: usize, pub cache_len: usize, pub update_period: usize, pub silence_per_spk: usize, pub score_threshold: f32, pub latest_boost: f32, pub min_positive: usize, pub strong_boosted: usize, pub weak_boosted: usize }`
  - `impl Nemotron3DiarConfig { pub fn from_json(s: &str) -> Result<Self>; pub fn from_dir(dir: &Path) -> Result<Self>; pub fn max_step_frames(&self) -> usize }`
  - `pub fn is_diar_dir(dir: &Path) -> bool` (true when `config.json` has `model_type` `MODEL_TYPE`)
- Produces (`model::nemotron3_diar::refdata`): `pub struct RefDir`; `impl RefDir { pub fn open(dir: &Path) -> Result<Self>; pub fn has(&self, name: &str) -> bool; pub fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)>; pub fn i32(&self, name: &str) -> Result<(Vec<i32>, Vec<usize>)>; pub fn scalar(&self, name: &str) -> Result<i64>; pub fn n_steps(&self) -> usize }` (reads `index.json` with serde_json).

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn config_offline_values_from_real_json() {
    let cfg = Nemotron3DiarConfig::from_json(include_str!("fixtures/nemotron3_diar_config.json")).unwrap();
    assert_eq!((cfg.hidden, cfg.layers, cfg.heads, cfg.head_dim, cfg.ffn), (512, 31, 8, 64, 2048));
    assert_eq!((cfg.chunk_len, cfg.right_ctx, cfg.fifo_len, cfg.update_period, cfg.cache_len), (340, 40, 40, 300, 264));
    // budget = 264 / 8 - 1 = 32 -> floor(32 * 0.5), floor(32 * 0.75), floor(32 * 1.5)
    assert_eq!((cfg.min_positive, cfg.strong_boosted, cfg.weak_boosted), (16, 24, 48));
    assert_eq!(cfg.max_step_frames(), 684);
}
#[test]
fn config_rejects_other_model_type() { /* model_type "whisper" -> Err naming the type */ }
#[test]
fn refdir_reads_exported_arrays() { /* write index.json + a 2x3 f32 .bin + an i32 scalar into a tempdir; read back exact values and shapes */ }
```

  Copy the real `config.json` into `crates/model/tests/fixtures/nemotron3_diar_config.json` (Apache-compatible: OpenMDW-1.1 config, 2 KB).
- [ ] **Step 2: Run** `cargo test -p model --test nemotron3_diar_cpu` — expected: fails to compile (module missing).
- [ ] **Step 3: Implement.** `from_json` reads the top-level `fifo_length` and `speaker_cache_update_period` (offline values) and everything else from `audio_config`, `head_config` and `streaming_config`, computing the three counts exactly as `Nemotron3DiarizationSpeakerCache.__init__` does.
- [ ] **Step 4: Run** the same command — expected: PASS. Also `cargo test -p model --test nemotron3_diar_cpu` on the default (Metal) build.
- [ ] **Step 5: Commit** (`model: Nemotron-3-Diarization config and reference reader`).

### Task 3: Mel one chunk at a time

**Files:**
- Modify: `crates/model/src/cohere_audio.rs`
- Test: `crates/model/tests/nemotron3_diar_cpu.rs`

**Interfaces:**
- Produces: `impl MelFrontend { pub fn extract_raw_frames(&self, pcm: &[f32], frame0: usize, n_frames: usize) -> Vec<f32> }` — identical to `extract_raw(pcm).0[frame0 * 128 .. (frame0 + n_frames) * 128]`, computing only those frames (pre-emphasis and the centred 256-sample zero pad refer to the whole `pcm`). Frames past the end are an error-free truncation: it returns only the frames that exist.
- Produces: `pub fn mel_frame_count(n_samples: usize) -> usize` (the frame count `extract_raw` returns).

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn mel_frames_match_whole_file_bit_for_bit() {
    let pcm: Vec<f32> = (0..16_000 * 7 + 123).map(|i| ((i as f32 * 0.013).sin() * 0.3) + ((i * 7919 % 101) as f32 - 50.0) * 1e-3).collect();
    let fe = MelFrontend::new(None, None);
    let (all, n) = fe.extract_raw(&pcm);
    for (f0, len) in [(0, 1), (0, 2720), (1, 2719), (n - 3, 3), (n - 3, 10), (2720, 3040)] {
        let part = fe.extract_raw_frames(&pcm, f0, len);
        let end = (f0 + len).min(n);
        assert_eq!(part, all[f0 * 128..end * 128], "frame0={f0} len={len}");
    }
}
#[test]
fn mel_matches_reference_extractor() {
    // skips unless NEMOTRON_DIAR_REF is set; for memo10s and lisp2m:
    // the reference `mel` array has shape [n_ref, 128]; assert mel_frame_count(pcm.len()) == n_ref
    // and max |extract_raw - mel| <= 1e-4.
}
```
- [ ] **Step 2: Run** `cargo test -p model --test nemotron3_diar_cpu mel_` — expected: compile failure.
- [ ] **Step 3: Implement** by factoring `extract_impl`'s per-frame body so both entry points share it (no copy of the FFT loop).
- [ ] **Step 4: Run** — expected: both PASS. If `mel_matches_reference_extractor` fails on frame count or values, read `NemotronAsrStreamingFeatureExtractor` and add the difference as a parameter of the shared body; do not fork the frontend. Record the measured max difference in the run log.
- [ ] **Step 5: Commit** (`model: per-chunk raw log-mel`).

### Task 4: Speaker cache over source indices

**Files:**
- Create: `crates/model/src/nemotron3_diar/cache.rs`
- Test: `crates/model/tests/nemotron3_diar_cpu.rs`

**Interfaces:**
- Consumes: `Nemotron3DiarConfig` (Task 2), `RefDir` (Task 2).
- Produces:
  - `pub const SILENCE: i32 = -1;`
  - `pub struct SpeakerCache` (fields private: cache rows `(src: i32, probs: [f32; 8])`, FIFO source ids, `is_compressed`).
  - `impl SpeakerCache { pub fn new(cfg: &Nemotron3DiarConfig) -> Self; pub fn step_sources(&self) -> Vec<i32> /* cache rows then FIFO rows */; pub fn update(&mut self, probs80: &[[f32; 8]], chunk_src0: i32, num_chunk_frames: usize) -> CacheUpdate; pub fn cache_sources(&self) -> Vec<i32>; }`
  - `pub struct CacheUpdate { pub compressed: bool, pub kept: Vec<usize> }` — `kept` are indices into the compression candidates (cache rows then popped rows then the silence row), matching the dump's `_kept`.
  - `probs80` covers the whole step input in order: cache, FIFO, chunk, look-ahead.

  Port `Nemotron3DiarizationSpeakerCache.update`, `_get_frame_scores`, `_boost_scores` and `_compress` line for line: stored versus re-estimated cache probabilities, `+latest_boost` on rows past `cache_len`, the strong then weak top-k boosts, the `+inf` silence row, one top-`cache_len` over speaker-major flat scores, `-inf` hits replaced by the sentinel, ascending sort of the flat indices, and the silence row's probabilities all zero. `torch.topk(sorted=False)` leaves ties unordered; break ties by lowest flat index and rely on the tie-tolerant test.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn fifo_fills_then_pops_update_period() {
    // step 1: 380 sources [0..380); update with 340 chunk frames -> FIFO would hold 340 > 40,
    // pops max(300, 340-40)=300 -> cache 300 > 264 -> compressed; cache 264 rows, FIFO 40 rows (src 300..340).
    // assert step_sources().len() == 304 and the FIFO tail is 300..340.
}
#[test]
fn compressed_cache_holds_one_silence_row_per_speaker_with_speech() { /* synthetic probs: speaker 0 active on all frames -> exactly one SILENCE row in speaker 0's group; rows grouped by speaker, source ids ascending within a group */ }
#[test]
fn replay_matches_reference_steps() {
    // skips unless NEMOTRON_DIAR_REF; for lisp2m and en2002b, every step i:
    // feed step{i}_probs80, chunk_start, num_chunk_frames; assert compressed == step{i}_compressed;
    // assert cache_sources() == step{i}_cache_src_after, except that where the reference's
    // candidate scores tie, any selection with the same multiset of scores passes.
    // Print the number of steps that needed the tie rule.
}
```
- [ ] **Step 2: Run** `cargo test -p model --test nemotron3_diar_cpu cache` / `replay` — expected: compile failure.
- [ ] **Step 3: Implement** `cache.rs`.
- [ ] **Step 4: Run** — expected: PASS, with the tie count printed (record it in the run log).
- [ ] **Step 5: Commit** (`model: Nemotron-3-Diarization speaker cache`).

### Task 5: Segments, speakers and words

**Files:**
- Create: `crates/model/src/nemotron3_diar/post.rs`, `crates/model/src/nemotron3_diar/parity.rs`
- Test: `crates/model/tests/nemotron3_diar_cpu.rs`

**Interfaces:**
- Consumes: `model::cohere_asr::WordTimestamp`.
- Produces (re-exported from `nemotron3_diar`):
  - `pub struct Segment { pub speaker: usize, pub start: f64, pub end: f64 }`
  - `pub struct DiarTiming { pub audio_s: f64, pub mel_ms: f64, pub embed_ms: f64, pub steps_ms: f64, pub cache_ms: f64, pub total_ms: f64, pub n_steps: usize }` with `pub fn rtfx(&self) -> f64`
  - `pub struct DiarResult { pub frame_s: f64, pub probs: Vec<[f32; 8]>, pub slot_speaker: [Option<usize>; 8], pub segments: Vec<Segment>, pub n_speakers: usize, pub timing: DiarTiming }` — `probs` is indexed by raw model slot; `segments[].speaker` and `slot_speaker` use final speaker numbers.
  - `pub struct DiarOptions { pub threshold: f32, pub min_speaker_s: f64 }` with `Default` 0.5 / 5.0.
  - `pub fn extract_segments(probs: &[[f32; 8]], frame_s: f64, threshold: f32) -> Vec<(usize, f64, f64)>` (slot, start, end; port of `extract_speaker_dict`, sorted by start then slot)
  - `pub fn finalize(probs: Vec<[f32; 8]>, opts: &DiarOptions, timing: DiarTiming) -> DiarResult`
  - `pub fn speaker_letter(i: usize) -> String` (`0` → `"A"`)
  - `pub fn assign_speakers(words: &[WordTimestamp], diar: &DiarResult, threshold: f32) -> Vec<Option<usize>>`
  - `pub struct Turn { pub speaker: Option<usize>, pub start: f64, pub end: f64, pub words: std::ops::Range<usize> }`
  - `pub fn speaker_turns(words: &[WordTimestamp], speakers: &[Option<usize>]) -> Vec<Turn>`
  - (`parity.rs`) `pub fn max_abs_diff(a: &[[f32; 8]], b: &[[f32; 8]]) -> f32`; `pub fn frame_agreement(reference: &[[f32; 8]], hyp: &[[f32; 8]], threshold: f32) -> (f64, [usize; 8])` — share of frames where either side has speech on which the binarised activity agrees, after the best slot permutation (brute force over the slots active in either file), as `score.py agree` computes it.

  Rules: `assign_speakers` gives each word the final speaker with the largest summed probability over the word's 10 ms frames among frames above `threshold`; a word with none takes the speaker of the nearest segment within 0.5 s of the word's span, else `None`. `speaker_turns` groups consecutive words with the same speaker; a `None` word joins the turn before it, or the next turn when it comes first (Claude's call: `diarized_json` needs a string speaker on every turn); a turn's speaker is `None` only when no word in the file has one.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn small_slots_dropped_and_letters_follow_first_appearance() {
    // slot 3 speaks 0-10 s, slot 1 speaks 10-20 s, slot 5 speaks 3.5 s total -> slot_speaker[3]=Some(0), [1]=Some(1), [5]=None;
    // n_speakers 2; speaker_letter(0)=="A".
}
#[test]
fn segments_match_reference_tool() {
    // skips unless NEMOTRON_DIAR_REF; for lisp2m: extract_segments(ref probs) equals the
    // segments in lisp2m/segments.json written by `segments.py --format json` (exported in Task 1's make_refs.sh).
}
#[test]
fn word_takes_speaker_with_most_mass_and_gap_word_takes_nearest() { /* synthetic: word over a 60/40 overlap -> majority speaker; word in a 0.3 s gap after A -> A; word 2 s from any speech -> None */ }
#[test]
fn none_words_join_neighbouring_turn() { /* [None, A, A, None, B] -> turns A(0..4), B(4..5) */ }
#[test]
fn agreement_finds_permutation() { /* hyp = ref with slots 0 and 1 swapped -> (1.0, map [1,0,..]) */ }
```
  Add `segments.py --format json` for `lisp2m` to `make_refs.sh` and re-run that one clip.
- [ ] **Step 2: Run** `cargo test -p model --test nemotron3_diar_cpu` — expected: compile failure for the new items.
- [ ] **Step 3: Implement** `post.rs` and `parity.rs`.
- [ ] **Step 4: Run** — expected: PASS.
- [ ] **Step 5: Commit** (`model: diarisation segments, speakers and word assignment`).

---

## Phase B — Metal engine

### Task 6: Diariser Metal ops

**Files:**
- Create: `crates/vk/metal_shaders/nemotron3_diar_ops.metal`, `crates/kernels/src/nemotron3_diar.rs`
- Modify: `crates/kernels/build.rs` (add `"nemotron3_diar_ops"` to the macOS-only native shader list at line 188), `crates/kernels/src/lib.rs` (`#[cfg(target_os = "macos")] pub mod nemotron3_diar;`)
- Test: `crates/model/tests/nemotron3_diar_ops.rs` (`#![cfg(all(feature = "vulkan", target_os = "macos"))]`)

**Interfaces:**
- Produces (`kernels::nemotron3_diar`), mirroring `kernels::whisper`: `NEMOTRON3_DIAR_OPS_SPV`, `PcDiar { a0..a5: u32, f0, f1: f32 }`, `diar_push(a0, a1, a2, a3, a4, a5, f0, f1) -> Vec<u8>`, `pipe_diar_op(gpu, op, wg, b0..b6) -> Result<Pipe>`, and ops:
  - `DIAR_OP_GATHER_LN` — rows `src[t]` (≥0: row of `embeds` f32 `[n_enc, 512]`; `-1`: `silence_embeds`) → `input_layer_norm` → residual `h` f32 `[L, 512]`. Buffers: embeds, silence, src (i32), ln_w, ln_b, h. Push: `a0 = L`, `f0 = eps`.
  - `DIAR_OP_QKV_ROPE_SPLIT` — `qkv` f16 `[L, 1536]` (q, k, v concatenated) → Q, K, V f16 `[8, L, 64]`, RoPE (rotate-half, full 64 dims) on Q and K from a `cos/sin` table f32 `[max_L, 32]` built on the CPU in f64 with the reference's `inv_freq = 1 / 10000^(2i/64)` rounded to f32.
  - `DIAR_OP_BIAS_GELU_ERF_F16` — in place on `[L, 2048]` f16 with the f32 bias; exact erf GELU (port the erf from `vit_ops.metal`).
  - `DIAR_OP_BIAS_ACT_F16` — in place `[rows, cols]` f16 + f32 bias, `a2 = 1` applies ReLU.
  - `DIAR_OP_HEAD_OUT` — one threadgroup per encoder frame: dense output f16 `[8L, 192]` + dense bias → ReLU → `out_proj` (f32 `[8, 192]` + bias) → `logits10` f32 `[8L, 8]` and `probs80` f32 `[L, 8]` (mean of the 8 sigmoids).
- Reused unchanged: `WHISP_OP_ENC_LAYERNORM_F16`, `WHISP_OP_ENC_ATTN_D64`, `WHISP_OP_IM2COL_F16`, and `kernels::qwen4::pipe_q4_mm_acc` for every matrix product.

- [ ] **Step 1: Write the failing tests** — one GPU test per new op against a plain-Rust f32 implementation written in the test, random inputs (seeded), sizes that do not divide the threadgroup (`L = 381`):

```rust
#[test] fn gather_ln_matches_cpu() { /* src mixes valid rows and -1; max abs err <= 1e-5 */ }
#[test] fn qkv_rope_matches_cpu() { /* positions 0..L; compare against reference rotate_half formula; max abs err <= 2e-3 (f16 output) */ }
#[test] fn gelu_erf_matches_cpu() { /* x in [-8, 8]; compare to 0.5*x*(1+erf(x/sqrt 2)) computed in f64; max abs err <= 2e-3 */ }
#[test] fn bias_relu_matches_cpu() { /* both a2 = 0 and 1 */ }
#[test] fn head_out_matches_cpu() { /* logits10 max abs err <= 2e-3; probs80 equals mean of sigmoids within 1e-4 */ }
```
- [ ] **Step 2: Run** `cargo test --features metal -p model --test nemotron3_diar_ops` — expected: compile failure.
- [ ] **Step 3: Implement** the ops file (header lines `// LMTL_SLOTS: 0,1,2,3,4,5,6` and `// LMTL_PUSH: 30` as in `whisper_ops.metal`) and the kernels module.
- [ ] **Step 4: Run** — expected: PASS. Also `cargo check --workspace --tests --locked --features metal`.
- [ ] **Step 5: Commit** (`kernels: native Metal ops for Nemotron-3-Diarization`).

### Task 7: Engine load, embedding and one step (teacher-forced parity)

**Files:**
- Create: `crates/model/src/nemotron3_diar_gpu.rs`
- Modify: `crates/model/src/lib.rs` (`#[cfg(all(feature = "vulkan", target_os = "macos"))] pub mod nemotron3_diar_gpu;`)
- Test: `crates/model/tests/nemotron3_diar_gpu.rs`

**Interfaces:**
- Consumes: Tasks 2, 3, 6; Whisper's `reorder_conv1d_k3` (make it `pub(crate)` in `whisper_gpu.rs` and reuse it).
- Produces:
  - `pub struct Nemotron3DiarGpu`
  - `impl Nemotron3DiarGpu { pub fn load(gpu: &Gpu, dir: &Path) -> Result<Self>; pub fn config(&self) -> &Nemotron3DiarConfig; pub fn embed(&mut self, gpu: &Gpu, pcm: &[f32]) -> Result<EmbedInfo>; pub fn run_step(&mut self, gpu: &Gpu, sources: &[i32]) -> Result<StepOut>; }`
  - `pub struct EmbedInfo { pub n_mel: usize, pub n_enc: usize, pub mel_ms: f64, pub embed_ms: f64 }`
  - `pub struct StepOut { pub probs80: Vec<[f32; 8]>, pub logits10: Vec<[f32; 8]> }` — both over the whole step (`L` and `8L` rows).

  Build rules:
  - `load` reads `model.safetensors` with `Safetensors::open_dir`, converts q/k/v (concatenated into one `[1536, 512]`), o, fc1, fc2, embedder projection, `proj` and the upsampler conv (reordered for im2col) to f16; keeps norms, biases, `silence_embeds`, `classifier.dense` (f16 is acceptable for the dense GEMM weights; its bias f32) and `classifier.out_proj` in f32. After upload it calls `advise_dontneed_except(&[])` so the mapped f32 file does not stay resident.
  - `embed` runs the mel one chunk at a time (`extract_raw_frames`, 2,720 mel frames per chunk) and the bias-free projection on the GPU with f32 input (`x_f16 = false`), writing `[n_enc, 512]` f32 into a resident buffer sized for the whole file; the last group of fewer than 8 mel frames is zero-padded as the reference does.
  - `run_step` writes `sources` to the index buffer and submits one recorded command buffer per step length `L`, cached in a `HashMap<usize, (RecordedCmd, Vec<Pipe>)>` as Whisper's `enc_cmds` is: `GATHER_LN` → 31 × [LN1 (fused add of the previous layer's fc2 output + bias after layer 0) → QKV GEMM → `QKV_ROPE_SPLIT` → `ENC_ATTN_D64` (scale 1/8) → o GEMM → LN2 (fused add of o output + `o_proj.bias`) → fc1 GEMM → `BIAS_GELU_ERF_F16` → fc2 GEMM] → final LN (fused add) → `proj` GEMM → `BIAS_ACT_F16` (no ReLU) → `IM2COL_F16` (k 3, pad 1, stride 1) → conv GEMM → `BIAS_ACT_F16` (ReLU) → dense GEMM → `HEAD_OUT`. Positions are `0..L` every step.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn teacher_forced_steps_match_reference() {
    // skips unless NEMOTRON_DIAR_DIR and NEMOTRON_DIAR_REF; clips memo10s, lisp2m, en2002b.
    // embed(pcm); for each step i: sources = step{i}_cache_src ++ step{i}_fifo_src
    //   ++ (chunk_start .. min(chunk_start + 380, n_enc)) as i32;
    // out = run_step(sources);
    // assert max |sigmoid(out.logits10) - sigmoid(step{i}_logits10)| <= 0.02 over every frame of every step.
    // Print the worst step and value; the test fails with them in the message.
}
```
- [ ] **Step 2: Run** `cargo test --release --features metal -p model --test nemotron3_diar_gpu -- --nocapture` — expected: compile failure.
- [ ] **Step 3: Implement** `nemotron3_diar_gpu.rs`.
- [ ] **Step 4: Run** — expected: PASS on all three clips; record the worst |Δp| per clip in the run log next to PyTorch f16's 0.0154–0.0181. A failure is debugged with superpowers:systematic-debugging (dump per-layer activations for step 0 of `memo10s` from both sides), never by widening the bound.
- [ ] **Step 5: Commit** (`model: Nemotron-3-Diarization Metal encoder step`).

### Task 8: Whole-recording diarisation (free-running parity)

**Files:**
- Modify: `crates/model/src/nemotron3_diar_gpu.rs`
- Test: `crates/model/tests/nemotron3_diar_gpu.rs`

**Interfaces:**
- Produces: `impl Nemotron3DiarGpu { pub fn diarize(&mut self, gpu: &Gpu, pcm: &[f32], opts: &DiarOptions) -> Result<DiarResult>; pub fn profile_step(&mut self, gpu: &Gpu, l: usize) -> Result<Vec<(String, f64)>>; }` — `diarize` is the reference's offline loop (`embed`, then for each chunk `run_step(cache.step_sources() ++ chunk ++ look-ahead)`, keep the chunk's 10 ms rows of `sigmoid(logits10)`, `cache.update(probs80, …)`), truncated to the mel frame count, then `finalize`. `profile_step` times each dispatch of one step of length `l` on its own (as `WhisperGpu::profile_encoder` does) and returns `(op name, ms)` in order.

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn short_clips_match_reference_within_bound() { /* memo10s, silence5s, odd27_21s, odd27_2s1: probs.len() == ref len; max_abs_diff <= 0.02 */ }
#[test] fn long_clips_agree_with_reference() { /* lisp2m, en2002b: frame_agreement >= 0.98; write probs as .npy to a tempdir and print the path for the DER check */ }
#[test] fn degenerate_audio_returns_empty() { /* pcm of 0, 1, 1279 samples and 5 s of zeros: Ok, segments empty, n_speakers 0, probs.len() == mel_frame_count */ }
```
- [ ] **Step 2: Run** `cargo test --release --features metal -p model --test nemotron3_diar_gpu -- --nocapture` — expected: the new tests fail.
- [ ] **Step 3: Implement** `diarize` and `profile_step`.
- [ ] **Step 4: Run** — expected: PASS. Then DER against the reference for the two long clips: `./score.py der --pair <ref.rttm from segments.py on ref probs> <port.npy>`; expected under 2%. Record agreement and DER in the run log.
- [ ] **Step 5: Commit** (`model: Nemotron-3-Diarization offline diarisation loop`).

### Task 9: `lunatic_asr::Diarizer`

**Files:**
- Create: `crates/lunatic-asr/src/diar.rs`
- Modify: `crates/lunatic-asr/src/lib.rs`
- Test: `crates/lunatic-asr/tests/diar_live.rs`, unit tests in `diar.rs`

**Interfaces:**
- Consumes: Tasks 5, 8.
- Produces:
  - all platforms: `pub use model::nemotron3_diar::{DiarResult, DiarOptions, DiarTiming, Segment, Turn, assign_speakers, speaker_turns, speaker_letter};` `pub fn is_diarizer_dir(dir: &Path) -> bool;` `pub fn diarization_support(info: &ModelInfo) -> std::result::Result<(), String>` — `Ok` for `CohereTranscribe` and `NemotronAsr`; otherwise `Err("model '<name>' (<family>) gives estimated word times, so its words cannot be labelled with speakers; use Cohere Transcribe 2.0 or Nemotron 3.5 ASR")`.
  - macOS + `gpu`: `pub struct Diarizer`; `impl Diarizer { pub fn load(dir: &Path, device: Option<usize>) -> Result<Self>; pub fn diarize(&mut self, pcm_16k: &[f32]) -> Result<DiarResult>; pub fn diarize_with(&mut self, pcm_16k: &[f32], opts: &DiarOptions) -> Result<DiarResult>; pub fn name(&self) -> &str; }` — `device` other than `None`/`Some(0)` is an error (Metal has one device).

- [ ] **Step 1: Write the failing tests**

```rust
// unit
#[test] fn support_by_family() { /* Cohere Ok, NemotronAsr Ok, Whisper Err containing "estimated", NemotronTranscribe30B Err */ }
#[test] fn detects_diarizer_dir() { /* tempdir config.json model_type nemotron3_diarization -> true; cohere -> false; inspect_model on the diarizer dir -> Ok(None) */ }
// live (diar_live.rs, macOS)
#[test] fn memo_is_one_speaker() { /* $NEMOTRON_DIAR_DATA/nat-reference-16k.wav (31 s): n_speakers == 1 */ }
#[test] fn two_speaker_excerpt_gives_two() { /* $NEMOTRON_DIAR_REF/lisp2m/audio.wav: n_speakers == 2, segments alternate at least 4 times */ }
```
- [ ] **Step 2: Run** `cargo test --features metal -p lunatic-asr diar` and `--test diar_live` — expected: failures.
- [ ] **Step 3: Implement.** `inspect_model` must keep returning `Ok(None)` for a diarizer directory so `serve <diar_dir>` does not treat it as ASR.
- [ ] **Step 4: Run** — expected: PASS.
- [ ] **Step 5: Commit** (`lunatic-asr: Diarizer API`).

---

## Phase C — CLI and server

### Task 10: `lunatic-local diarize`

**Files:**
- Create: `crates/cli/src/diar.rs`
- Modify: `crates/cli/src/lib.rs`, `crates/cli/src/main.rs` (dispatch `Some("diarize")` under `#[cfg(all(feature = "vulkan", target_os = "macos"))]`; on other builds the command prints "diarize needs Apple Silicon Metal" and exits 2; add the usage line)
- Test: unit tests in `diar.rs`; `crates/cli/tests/diar_cli.rs` (live, macOS)

**Interfaces:**
- Produces: `pub fn format_rttm(file_id: &str, d: &DiarResult) -> String` (`SPEAKER <file> 1 <start:.3> <dur:.3> <NA> <NA> <letter> <NA> <NA>` per segment); `pub fn format_diar_json(d: &DiarResult) -> String` (`{"duration", "frame_s", "speakers", "segments": [{"start", "end", "speaker"}], "timing": {...}}` with letter speakers — readable by `score.py der`); `pub fn write_probs_npy(path: &Path, probs: &[[f32; 8]]) -> Result<()>` (NPY v1.0, `<f4`, shape `(n, 8)`).
- Command: `lunatic-local diarize <diar_dir> <audio> [--format rttm|json] [--threshold 0.5] [--min-speaker-s 5] [--probs-out file.npy]`. Audio is decoded with `decode_audio_16k_mono` (any format and rate `transcribe` accepts). Timing goes to stderr as one line: `diarized <audio_s>s in <total_ms> ms (<rtfx>x RT | mel=… embed=… steps=… cache=… | <n_steps> steps, <n> speakers)`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn rttm_lines() { /* two segments -> two exact lines, letters A and B, 3-decimal times */ }
#[test] fn json_is_scoreable() { /* parse back; segments[i] has start,end,speaker string */ }
#[test] fn npy_header_and_payload() { /* first 6 bytes \x93NUMPY, header contains "'shape': (2, 8)", payload 64 f32 LE */ }
// live
#[test] fn cli_rttm_matches_library_and_resampled_input() {
    // run target/release/lunatic-local diarize on lisp2m's 16 kHz WAV and on a 44.1 kHz stereo WAV
    // the test writes from the same samples; both exit 0 with the same speaker count.
}
```
- [ ] **Step 2: Run** `cargo test --release --features metal -p lunatic-local diar` — expected: failures.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: PASS. Then `./score.py der --pair <EN2002b forced-alignment rttm> <cli json>` and record it.
- [ ] **Step 5: Commit** (`cli: diarize command`).

### Task 11: Speaker-labelled response formats

**Files:**
- Create: `crates/cli/src/diar_format.rs`
- Modify: `crates/cli/src/lib.rs`, `crates/cli/src/asr_http.rs` (only to call the new formatters; `format_response` keeps its current output for undiarised requests)
- Test: unit tests in `diar_format.rs` and `asr_http.rs`

**Interfaces:**
- Consumes: `CohereTiming`, `estimate_word_timestamps`, `join_words`, Task 5's `assign_speakers`/`speaker_turns`.
- Produces:
  - `pub struct Labelled { pub words: Vec<WordTimestamp>, pub speakers: Vec<Option<usize>>, pub turns: Vec<Turn>, pub n_speakers: usize, pub diar_ms: f64 }`
  - `pub fn label_words(text: &str, tm: &CohereTiming, diar: &DiarResult) -> Labelled` (uses `tm.words`, or `estimate_word_timestamps(text, 0.0, tm.audio_s)` when empty)
  - `pub fn format_diarized_json(text: &str, tm: &CohereTiming, l: &Labelled) -> String` — exactly OpenAI's `diarized_json`: `{"task": "transcribe", "duration", "text", "segments": [{"type": "transcript.text.segment", "id": "seg_<n>", "start", "end", "speaker": "A", "text"}], "usage": {"type": "duration", "seconds": <duration>}}` plus `"words": [{"word", "start", "end", "speaker"}]` and `"speakers": <n>`.
  - `pub fn format_verbose_json_diarized(text: &str, tm: &CohereTiming, lang: Option<&str>, task: Task, leading_space_words: bool, l: &Labelled) -> String` — today's `verbose_json` with `speaker` on each word, `segments` as `[{"id", "start", "end", "speaker", "text"}]` per turn, top-level `"speakers"`, and `usage.diar_ms`.
  - `pub fn format_speaker_text(l: &Labelled) -> String` — `Speaker A: <turn text>` paragraphs separated by a blank line.

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn diarized_json_matches_openai_schema() { /* exact key sets at top level and per segment; id "seg_0"; type strings; usage.type "duration" */ }
#[test] fn verbose_json_diarized_adds_only_speaker_fields() { /* keys of today's verbose_json ⊂ new keys; new keys = {speakers} at top, speaker on words, usage.diar_ms */ }
#[test] fn estimated_words_still_labelled() { /* tm.words empty, timestamps_exact false -> every word has a speaker, timestamps_exact false in output */ }
#[test] fn silence_gives_empty_segments() { /* empty text, no words, n_speakers 0 -> valid JSON, segments [], speakers 0 */ }
#[test] fn undiarised_verbose_json_unchanged() { /* fixed CohereTiming -> byte-identical to the output captured from format_response before this task (store it as a string literal in the test, captured by running the old code first) */ }
```
- [ ] **Step 2: Run** `cargo test -p lunatic-local diar_format` — expected: failures (capture the `undiarised_verbose_json_unchanged` literal from the unmodified code before Step 3).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: PASS, and the existing `verbose_json_includes_words_and_usage` still passes.
- [ ] **Step 5: Commit** (`cli: diarized_json and speaker-labelled verbose_json`).

### Task 12: `transcribe --diarizer` and `serve --diarizer`

**Files:**
- Modify: `crates/cli/src/main.rs`, `crates/cli/src/asr_http.rs`
- Test: unit tests in `asr_http.rs`; `crates/cli/tests/diar_server.rs` (live, macOS)

**Interfaces:**
- Consumes: Tasks 9, 11.
- Produces:
  - `pub enum DiarRequest { Off, Verbose, DiarizedJson }`; `pub fn diar_request(response_format: &str, diarize_field: Option<&str>) -> DiarRequest` (`diarized_json` → `DiarizedJson`; `verbose_json` with `diarize` ∈ {1, true, yes} → `Verbose`; anything else → `Off`).
  - `pub fn diar_refusal(req: DiarRequest, info: &ModelInfo, have_diarizer: bool) -> Option<String>` — `None` for `Off`; the no-diarizer message ("this server was started without --diarizer"); else `diarization_support(info).err()`.
  - `serve_asr_http(bind_addr, model_name, engine, diarizer: DiarSlot, default_mode, default_max_tokens)`, where on macOS `type DiarSlot = Option<lunatic_asr::Diarizer>` and elsewhere `type DiarSlot = ()`. Both engines sit in one `Mutex<Engines>`.
  - CLI: `transcribe <asr_dir> --diarizer <diar_dir> <audio> [--response-format text|verbose_json|diarized_json]` (default `text` = `format_speaker_text`); `serve <asr_dir> --diarizer <diar_dir>`. Both check `diarization_support` before loading anything and exit 2 with the message. Off macOS, `--diarizer` exits 2 with "diarisation needs Apple Silicon Metal".
  - Form fields `chunking_strategy`, `known_speaker_names`, `known_speaker_names[]`, `known_speaker_references`, `known_speaker_references[]` are accepted and ignored.
  - Each refusal logs `eprintln!("asr: refused diarised request: request_model={} model={} family={} reason={}")`; the request's `model` field is `-` when absent.

- [ ] **Step 1: Write the failing tests**

```rust
#[test] fn request_kinds() { /* ("diarized_json", None) -> DiarizedJson; ("verbose_json", Some("true")) -> Verbose; ("verbose_json", None) -> Off; ("json", Some("true")) -> Off */ }
#[test] fn refusals() { /* whisper info + have_diarizer -> Some(msg with "estimated"); cohere + !have_diarizer -> Some(msg with "--diarizer"); cohere + have -> None; Off -> None */ }
// live: diar_server.rs (needs COHERE_DIR, NEMOTRON_DIAR_DIR, NEMOTRON_DIAR_REF)
#[test] fn serve_labels_words_and_keeps_plain_requests_unchanged() {
    // start `lunatic-local serve $COHERE_DIR --diarizer $NEMOTRON_DIAR_DIR --port <free>` and a second server
    // without --diarizer; poll /health.
    // POST lisp2m audio with response_format=diarized_json: every word has a speaker, segments alternate
    // speakers at least 4 times, ids seg_0.., speakers == 2.
    // POST the same audio twice concurrently (verbose_json, diarize=true): both 200.
    // POST verbose_json without diarize to both servers: bodies equal after removing usage.elapsed_ms,
    // usage.rtfx, usage.mel_ms, usage.enc_ms, usage.dec_ms.
    // POST diarized_json to the server without --diarizer: 400, body mentions --diarizer.
}
```
  The Whisper refusal is covered by `refusals()`, which tests the exact function the server calls before any work. A live Whisper check needs a Whisper checkpoint (Large v3 Turbo, about 1.6 GB), which is not on this Mac; ask Nat at this task whether to download it, and run the 400 check against it if he says yes.
- [ ] **Step 2: Run** `cargo test --release --features metal -p lunatic-local -- diar` and the live test — expected: failures.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: PASS.
- [ ] **Step 5: Commit** (`cli: speaker labels in transcribe and serve`).

---

## Phase D — measurement, gates, tuning, documentation

### Task 13: `perf_diar`

**Files:**
- Create: `crates/cli/src/bin/perf_diar.rs`
- Modify: `crates/cli/Cargo.toml` (`[[bin]] name = "perf_diar"`, `required-features = ["vulkan"]`; on non-macOS `main` prints "perf_diar needs Apple Silicon Metal" and exits 2)

**Interfaces:**
- Consumes: Tasks 5 (`parity`), 8 (`diarize`, `profile_step`), 2 (`RefDir`).
- Command: `perf_diar --model <diar_dir> --wav <file> [--runs 3] [--warmup 1] [--profile] [--parity <ref_clip_dir>] [--json]`. Prints the median of each `DiarTiming` field, RTFx, steps, peak GPU bytes (the GPU layer's `allocated` counter, `crates/vk/src/metal.rs:226`) and peak RSS (`getrusage(RUSAGE_SELF).ru_maxrss`, bytes on macOS). `--profile` prints `profile_step(684)` sorted by time with each op's share. `--parity` prints `max_abs_diff` (clips ≤ 27.2 s) or `frame_agreement` against the clip's `probs`, and exits 1 if the spec's bound fails.

- [ ] **Step 1: Run** `cargo build --release --features metal --bin perf_diar` after writing it, then `perf_diar --model $NEMOTRON_DIAR_DIR --wav <lisp2m wav> --parity $NEMOTRON_DIAR_REF/lisp2m` — expected: agreement ≥ 0.98, exit 0; `--profile` lists every op of Task 7's step with shares summing to about 100%.
- [ ] **Step 2: Baseline** on `WhXPEmdNRpA.wav` (99.7 min), with and without Qwen4 loaded in another `lunatic-local serve`. Record both in the run log with the commit.
- [ ] **Step 3: Commit** (`cli: perf_diar benchmark`).

### Task 14: Accuracy and recording gates

No new code unless a gate fails (then debug with superpowers:systematic-debugging and fix in the owning task's files).

- [ ] **Step 1: AMI.** For the 6 meetings, `lunatic-local diarize … --format json`, then `./score.py der` with the forced-alignment RTTMs (collar 0, overlap scored). Expected: pooled DER within 0.5 points of the reference's 8.46% (spike A5) on the same files; report the card's 9.25% beside it.
- [ ] **Step 2: Nat's recordings.** For Lisp, Agentics and Distributed Databases: `lunatic-local transcribe $COHERE_DIR --diarizer $NEMOTRON_DIAR_DIR <wav> --response-format verbose_json`, then `compare_words.py` against the AssemblyAI transcripts in `~/Obsidian/Wiki/raw/` (map B and C to the host for Distributed Databases). Expected: within 0.5 points of 99.79 / 98.89 / 99.19%, every 10-minute window ≥ 98.5% is reported.
- [ ] **Step 3: Single speakers.** The memo and `jd8zvXEx40s.wav` (62 min) each give `speakers: 1`.
- [ ] **Step 4: Long audio.** `perf_diar` on the 99.7-minute Lisp file: output covers the whole file (`probs.len()` equals its mel frame count) and peak RSS is under 1 GB.
- [ ] **Step 5:** Record every result in the run log and as a kata comment.

### Task 15: Tuning loop

- [ ] **Step 1:** `perf_diar --profile` on the Lisp file. Pick the op with the largest share.
- [ ] **Step 2:** Change one thing (a native kernel port, a fusion, fewer readbacks or command buffers, overlapping CPU mel with GPU steps), rebuild.
- [ ] **Step 3:** Re-run `perf_diar --parity` on `lisp2m` and `en2002b`, and the teacher-forced test. Any bound failing reverts the change.
- [ ] **Step 4:** Re-measure (3 runs, median, same file, same build flags). Keep the change only if the total is faster; record before/after in the run log and in the commit message (`perf(diar): <change>: <before> → <after> s on Lisp 99.7 min`).
- [ ] **Step 5:** Repeat until the total is under 5.63 s and no profiled op is worth more than about 5% of diarisation time. Re-run Task 14 Steps 1 and 4 once at the end.

### Task 16: Documentation, catalog and probe

**Files:**
- Modify: `README.md` (Speech row: diarisation on Apple Silicon Metal; a short "Speaker diarisation" usage block), `AGENTS.md` (§1 table rows for `diarize` and `perf_diar`; the ASR section's commands; `diarized_json` and `diarize=true` in the HTTP reference), `docs/BENCHMARKS.md` (the Task 13–15 numbers, labelled measured, with machine and commit), `CONTRIBUTORS.md` (a line for Nat Torkington), `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`
- Create: `recipes/nemotron-3-diarization/nemotron-3-diarization-apple-silicon.md` (download, the three commands, measured speed and accuracy, the Metal-only scope)
- Test: catalog/probe unit tests next to the existing ones (`catalog.rs:1496` style)

- [ ] **Step 1: Write the failing tests** — `catalog --hardware apple-silicon --type asr --json` includes `nemotron-3-diarization`; the same for `intel-arc`, `x86-cpu` and the CUDA targets does not; `probe` marks it runnable only on Apple Silicon.
- [ ] **Step 2: Run** them — expected: FAIL.
- [ ] **Step 3: Implement** the catalog row (reuse `ModelKind::Asr` and the row's existing capability fields; add a field only if none can say "diariser, no transcription") and the probe matching; write the docs.
- [ ] **Step 4: Run** the tests — PASS — and the macOS CI steps locally: `cargo test --workspace --locked --features metal`, `cargo check --release --locked --features metal --bins`, `cargo build --release --locked --features metal --bin lunatic-local --bin perf_graph --bin perf_inkling --bin perf_tts --bin perf_diar`.
- [ ] **Step 5: Commit** (`docs: Nemotron-3-Diarization recipe, benchmarks and catalog`).

### Task 17: Whole-branch review and PR text

- [ ] **Step 1:** One whole-branch Opus reviewer subagent (Critical/Important only), with this plan's Global Constraints and Review Focus as its checklist and explicit attention to Linux compilation of every new `cfg` boundary (Linux CI cannot be run on this Mac).
- [ ] **Step 2:** One fix round; re-review only fixes to Critical/Important findings.
- [ ] **Step 3:** Rebase onto `origin/main`, re-run Task 16 Step 4 and the parity tests.
- [ ] **Step 4:** Draft the PR text (what, why, evidence inline, measured numbers, what Linux CI will be the first to check) and give it to Nat. Fork, push and open the PR only after he approves it.
