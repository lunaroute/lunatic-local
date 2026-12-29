# Muse Glimmer 1.5 vision on macOS Metal — design

## Intent

Make `mmproj` image input work for `muse-glimmer` on Apple Silicon, matching what
CUDA (`TP=1`, lazy) and Vulkan RDNA already have: sibling/`--mmproj` auto-discovery,
lazy encoder registration (0 UMA until the first image), and `/v1/chat/completions`,
`/v1/messages`, `/v1/responses`, `/v1/decisions`, `/v1/systemone` (including `box`).

Why: on macOS, `serve` currently bails for a `muse-glimmer` projector
(`crates/serve/src/lib.rs:2970`) and the Metal engine (`crates/model/src/glimmer.rs`)
has no image path, so a mac user must use CUDA hardware or a different model for
vision.

## Goals

- Encode a `muse-glimmer-1.5` / `muse-glimmer` `mmproj` GGUF on Metal and feed its
  embeddings into the existing Metal Glimmer engine.
- Text-only Glimmer on macOS is unchanged (bit-identical token stream).
- Parity with the Vulkan path's semantics: image rows enter the KV/history as an
  FNV-1a digest of their embeddings (mod vocab) so prefix banks cannot match a
  different image at that position; DFlash-2 is skipped for image prompts (the
  drafter embeds by token id); draft-free `BurstEdit` / `"prediction"` still runs.

## Non-goals

- Intel XMX / other non-WMMA Vulkan Glimmer vision (may incidentally work; not tested
  or promised here).
- W8A8 int8 ViT GEMMs on Metal (`gpu.coop_mat_i8_rdna3` is false on Metal; F16 GEMMs
  only, as for qwen3vl / inkling2v today).
- Multi-slot, `--kv-q8` on the encoder, HF-directory visual import, or vision in
  `--slots > 1` waves.
- Speed work on the ViT attention beyond what the shared `VisionEncoder` already does.

## Constraints discovered

- `crates/model/src/vision.rs` (`VisionEncoder`) already implements `MuseGlimmer`
  (`VisionArch::MuseGlimmer`: 3-layer erf-GELU adapter, channel-major 2×2 pixel
  shuffle, weightless RMS norm, window-tile row order). It refuses to open on Metal
  because `VisionEncoder::open` requires `use_vit_wmma(gpu)` (`vision.rs:1168`), i.e.
  AMD RDNA Wave32 only.
- Its 96-wide **windowed** attention on macOS has no usable kernel:
  - `vit_fa_xmx.{comp,metal}` (the simdgroup kernel mac uses via
    `gpu.coopmat.supported`) has `D_PAD = 80` and ignores window bounds.
  - `vit_ops.comp` op 2 (`VIT_OP_ATTN_BIDIR_F16`) already supports window bounds
    (`pc.a3 != 0`, `b4u` = per-row `[start, end)`) and covers `D <= 96` in its lane
    layout, but its `ATTN_SD` is 80 and `crates/vk/metal_shaders/vit_ops.metal` is a
    stale copy: no window bounds, no `b4u`.
  - `vit_ops.metal` also lacks op 6 (`VIT_OP_PIXSHUFFLE_F16`) and op 7
    (`VIT_OP_RMSNORM_F32`), both called by the Glimmer adapter.
- `serve`'s mac vision slot validates a projector's `proj_dim` against the engine's
  `n_embd`; `ModelGraph::Glimmer` is modelled as text-only (`proj_dim = 0`,
  `lib.rs:2955`) and its mm dispatch arms bail (`:3633`, `:3709`).
- The existing RDNA oracle test `crates/model/tests/glimmer_vision_vk.rs` (pure-Rust
  FP32 oracle, synthetic `muse-glimmer-1.5` mmproj) skips unless `use_vit_wmma`.
- On macOS the build packs `*.metal` and only syntax-validates `*.comp` (`kernels/build.rs`)
  — the two files must stay in sync; `*.comp` is still the `_sc` fallback blob.

## Approaches

1. **Generic Metal warp-attention path** (`vit_ops`, 8 Q-tokens per workgroup,
   SLM-tiled K/V, 32-lane warps) — chosen. Add the window bounds and the two missing
   ops to `vit_ops.metal`, raise `ATTN_SD` to 96, and route `MuseGlimmer` on Metal to
   op 2 instead of `vit_fa_xmx`. Smallest complete change; correct but slower per
   patch than a simdgroup kernel.
2. **Extend `vit_fa_xmx` to `D_PAD = 96` + windows** in both the `.comp` and its
   native `.metal` port. Faster, larger kernel job in two shaders; also unblocks Intel
   XMX. Deferred until we have real encode timings from (1).
3. A Metal-only windowed attention kernel. Most work, no extra benefit yet.

Decided with the user: only approach 1 in this change. No encode-time ceiling is
imposed; the real-shape timing is recorded and approach 2 is a follow-up if the
50-layer encode turns out impractical.

## Design (approach 1)

### A. Metal ViT ops — `crates/vk/metal_shaders/vit_ops.metal` + `crates/vk/shaders/vit_ops.comp`

- Both: `ATTN_SD = 96` (SLM: 2 × 32 × 96 × 4 = 24 KiB, fits).
- Both: op 2 reads `pc.a3` (windowed) and per-query `[k_begin, k_end)` from `b4u`
  (`q_tok * 2`), looping `k_start` from `k_begin` to `k_end` (the `.comp` version is
  the reference; `.metal` gets the same lines with its buffer names).
- `.metal`: add op 6 (`VIT_OP_PIXSHUFFLE_F16`) and op 7 (`VIT_OP_RMSNORM_F32`) with
  the `.comp` semantics (op 7 reuses the existing `sm0[8]` warp-reduce scratch), plus
  the two `VIT_OP_*` constants.
- Op 8 (`VIT_OP_QUANT_Q8`) is not ported (unused without int8 WMMA).

### B. `crates/model/src/vision.rs`

- In `open()`: for `is_glimmer` when `!use_vit_wmma(gpu)`, build the attention pipe as
  `pipe_vit_op(gpu, VIT_OP_ATTN_BIDIR_F16, q, k, v, mid_f16, seg, dummy, dummy)` and
  set `p_attn_win` to that same pipe. Replace the `ensure!(use_vit_wmma(gpu), …)`
  with a check that some windowed attention exists (WMMA `cohere_asr_ops` or the
  generic op 2).
- In `encode_image_bytes`: for `is_glimmer && !use_vit_wmma(gpu)` dispatch
  `(self.p_attn, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, windowed, 0, scale, 0), 8)`
  (8 Q-rows per workgroup), leaving the `use_vit_wmma` and non-glimmer XMX branches
  untouched. `i_seg` is already allocated and written for `MuseGlimmer`;
  `head_bytes` already falls to `dh * 4` when not WMMA.

### C. Metal Glimmer engine — `crates/model/src/glimmer.rs`

- `fn mm_rows(&self, segs: &[InputSegment<'_>]) -> Result<(Vec<u32>, Vec<f32>)>`:
  text rows through the existing token-embedding + RMS-norm path; image rows
  RMS-normed with `self.eps` and their ids = FNV-1a digest of the embedding bytes
  mod vocab (mirrors `crates/model/src/glimmer_gpu.rs::mm_rows`). Implemented
  per row (not once per image) after review: a single whole-image id repeats
  `n_tokens` times in the history and collides at ~1/vocab.
- Thread `embs: Option<&[f32]>` through `prefill` / `run_projected`: when `Some`,
  rows `[pos*all_hidden..]` go to `buffers[1]` instead of `embed_tokens(ids)`.
- `pub fn eval_logits_mm(&mut self, gpu: &Gpu, segs: &[InputSegment<'_>]) -> Result<(Vec<f32>, usize)>`.
- `pub fn generate_stream_mm(&mut self, gpu: &Gpu, segs: &[InputSegment<'_>], max_new: usize, sample: Option<(&SampleCfg, u64)>, prediction: Option<&[u32]>, views: &[Vec<u32>], sink: &mut dyn FnMut(u32) -> bool) -> Result<(usize, usize)>`
  returning `(emitted, cached_hit)`. Reuses `generate_with_views` with an
  `embs` parameter; skips the DFlash/tree branch when `embs.is_some()`, keeps BurstEdit.
- `pub fn n_embd(&self) -> usize { self.hidden }`.

### D. `crates/serve/src/lib.rs`

- `expected_proj_dim`: `ModelGraph::Glimmer(gl) => gl.n_embd() as u32`.
- Drop the mac-only `bail!("MuseGlimmer vision is supported on CUDA")`.
- `eval_logits_mm`: `ModelGraph::Glimmer(gl) => gl.eval_logits_mm(gpu, &segs).map(|(l, _)| (l, 0))`.
- `chat_tokens_mm_with_cached`: `ModelGraph::Glimmer(gl) => gl.generate_stream_mm(gpu, &segs, max_new, sample, None, &[], sink)`
  with `publish_cached_out(cached_out, 0)` before generation, as the `GlimmerVk` arm does.
- Everything else (mmproj discovery, lazy `VisionSlot`, `split_prompt_with_images`,
  box decode, decisions mm loop) is shared with the other mac vision engines.

### E. Catalog / probe / docs

- `supports_vision_on`: `muse-glimmer` also true for `apple-silicon`.
- `probe.rs` vision hints: separate string for Metal (drop the AMD-only wording and
  the "trunk stays K-quant GGUF only" note where it does not apply); flip the mac
  assertion in the catalog tests (`crates/cli/src/catalog.rs:3178`).
- AGENTS.md Glimmer bullets, `README.md` support matrix if it lists vision.

### F. Tests

- `crates/model/tests/glimmer_vision_vk.rs`: run the F16 oracle parity check on
  Metal (skip condition becomes "WMMA or mac generic path"); keep the W8A8 variant
  RDNA-only. Add a real-shape encode timing line for mac in the ignored bench.
- Engine-level check (new, ignored or synthetic): the Metal `Glimmer` with a tiny
  synthetic checkpoint + tiny `muse-glimmer` mmproj: `eval_logits_mm` returns a
  `vocab`-length logits row; the same image twice hits the prefix bank while a
  different image misses; `generate_stream_mm` emits tokens and never touches the
  drafter.
- Real-checkpoint check on this 16 GiB M4 with the files in `models/muse-glimmer/`
  (`Muse-Glimmer-1.5-30B-IQ2_XXS.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`):
  `serve` materialises the real 50L ViT (`E=1536, 16H×96D`) on the first image,
  answers an image-only question, and the same prompt without the image differs.
  There is no CUDA/Vulkan Mac host to diff against, so this is a smoke plus the
  synthetic FP32-oracle parity above.
- `cargo check --workspace --tests --locked --features metal` plus the Vit test on a
  mac host.

## Resolved during the builder check

- **Memory:** accept the same lazy footprint as Vulkan (Q8_0 ViT ≈ 1.6 GiB +
  ≈ 1.45 GiB scratch, materialised on the first image). No new UMA headroom gate;
  `LUNATIC_GLIMMER_MAX_IMAGE_TOKENS` stays the clamp.
- **Multimodal cache reporting:** mirror Vulkan — `chat_tokens_mm_with_cached`
  publishes `0` and `eval_logits_mm` returns `cached = 0`, keeping the two Vulkan
  arms identical (and matching the other mac vision engines).

## What is left to the builder

- Exact metal op 2 edits (buffer names, `b4u` typing) and SLM/register sanity on
  Apple GPUs (`ATTN_SD = 96`, no spills).
- The `generate_with_views` refactor shape (parameter threading vs a private helper).
- Whether to also enable the generic path for Intel XMX in `VisionEncoder::open`
  (cheap; optional).
- Test tolerances and synthetic-checkpoint shapes for the engine-level check.
- Real encode timings; if the 50-layer encode is too slow, follow up with approach 2.
