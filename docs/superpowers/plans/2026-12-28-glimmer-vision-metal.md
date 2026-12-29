# Muse Glimmer 1.5 vision on macOS Metal — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `mmproj` image input works for `muse-glimmer` on Apple Silicon (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/decisions`, `/v1/systemone` incl. `box`), same as CUDA and Vulkan-RDNA.

**Architecture:** Route MuseGlimmer's 96-wide windowed ViT attention on Metal through the generic `vit_ops` op-2 warp kernel (already windowed in `.comp`, stale in `.metal`), then give the native Metal Glimmer engine the ViT embedding rows via an `embs: Option<&[f32]>` override in `prefill`/`run_projected` and wire the existing lazy vision slot in `serve`.

**Tech Stack:** Rust workspace, native Metal shaders (`crates/vk/metal_shaders/*.metal`), GLSL mirror (`crates/vk/shaders/*.comp`), `crates/model/src/vision.rs` shared ViT.

**Spec:** `docs/superpowers/specs/2026-12-28-glimmer-vision-metal-design.md`

## Global Constraints

- Text-only Glimmer on macOS stays bit-identical: `embed_tokens`, `prefill` without `embs`, and `eval_logits_batch` keep their behaviour.
- Image rows enter KV/history as `FNV-1a(embedding bytes) % vocab` (same as `glimmer_gpu::mm_rows`); they are RMS-normed with `self.eps` exactly like token rows.
- DFlash/tree decoding is skipped for image prompts (`embs.is_some()`); draft-free `BurstEdit` still runs.
- `serve` mirrors Vulkan on multimodal cache reporting: `publish_cached_out(cached_out, 0)` and `eval_logits_mm` returns `cached = 0`.
- No new UMA headroom gate; `LUNATIC_GLIMMER_MAX_IMAGE_TOKENS` stays the clamp.
- `vit_ops.metal` op 8 (`QUANT_Q8`) is not ported (Metal has no int8 ViT GEMMs).
- `vit_ops.comp` and `vit_ops.metal` stay in lockstep (`ATTN_SD = 96`, op 2 reads `pc.a3` + `b4u`).
- Builds: `cargo check --locked --features metal --workspace --tests` must pass on macOS.

## Review Focus

- A text-only prompt immediately after a multimodal one (and vice versa) must produce the same logits as a cold run — digest ids must not leak into token-id banks. Test: Task 2 `mm_rows_text_rows_match_embed_row`.
- Two different images in the same prompt must not share history ids. Test: Task 2 `mm_rows_two_images_get_distinct_ids`.
- An image whose `embds.len() != n_tokens * hidden` must error, not index out of bounds. Test: Task 2 `mm_rows_rejects_bad_shape`.
- An empty segment list or a prompt longer than `ctx` must error cleanly. Test: Task 2 `mm_rows_rejects_empty_and_over_ctx`.
- A projector path that is not a readable `mmproj` GGUF must make `serve`'s open fail when passed
  explicitly (and be ignored-and-logged when only auto-discovered). Test: Task 3 `rejects_a_bad_mmproj_path`.

---

### Task 1: MuseGlimmer ViT encodes on Metal

**Files:**
- Modify: `crates/vk/metal_shaders/vit_ops.metal`, `crates/vk/shaders/vit_ops.comp`
- Modify: `crates/model/src/vision.rs`
- Test: `crates/model/tests/glimmer_vision_vk.rs`

**Interfaces:**
- Consumes: existing `kernels::vision::{pipe_vit_op, use_vit_wmma}`, `VIT_OP_PIXSHUFFLE_F16 = 6`, `VIT_OP_RMSNORM_F32 = 7`.
- Produces: `VisionEncoder::open` accepts `MuseGlimmer` when `!use_vit_wmma(gpu)`; op 2 supports `D <= 96` and window bounds on Metal.

- [ ] **Step 1: Let the oracle test run on macOS**

In `crates/model/tests/glimmer_vision_vk.rs` `check_parity`, replace the skip with:

```rust
    if !kernels::vision::use_vit_wmma(&gpu) && !cfg!(target_os = "macos") {
        eprintln!("skipping: MuseGlimmer vision needs Wave32 WMMA or the mac generic path");
        return;
    }
```

and the W8A8 test body (`glimmer_vision_vk_w8a8_matches_fp32_oracle`) returns early when `!use_vit_wmma(&gpu)`.

- [ ] **Step 2: Run it, expect failure**

Run: `cargo test --locked -p model --test glimmer_vision_vk glimmer_vision_vk_matches_fp32_oracle -- --nocapture`
Expected: FAIL — `MuseGlimmer vision on Vulkan requires AMD RDNA Wave32 WMMA`.

- [ ] **Step 3: Fix the two shaders**

`crates/vk/shaders/vit_ops.comp` and `crates/vk/metal_shaders/vit_ops.metal`: `ATTN_SD = 96u`.
In `vit_ops.metal` op `VIT_OP_ATTN_BIDIR_F16` add the window bounds (copy `vit_ops.comp` lines 252-260):

```c
        uint k_begin = 0u, k_end = N;
        if (pc.a3 != 0u && q_valid) {
            k_begin = b4u[q_tok * 2u];
            k_end = b4u[q_tok * 2u + 1u];
        }
        for (uint k_start = k_begin; k_start < k_end; k_start += ATTN_BK) {
```

- [ ] **Step 4: Add the two missing ops to `vit_ops.metal`**

Add `constant uint VIT_OP_PIXSHUFFLE_F16 = 6u;` and `VIT_OP_RMSNORM_F32 = 7u`, and port the bodies from `vit_ops.comp` (`op == VIT_OP_PIXSHUFFLE_F16`, `op == VIT_OP_RMSNORM_F32`): `gl_WorkGroupID` → `wg_id`, `gl_LocalInvocationID.x` → `t`, `unpackHalf2x16(u)` → `half2 h = as_type<half2>(u); float v = ... float(h.x/h.y)`, `inversesqrt` → `rsqrt`, `barrier()` → `threadgroup_barrier(mem_flags::mem_threadgroup)`, `warp_sum`/`sm0[warp]`/`lane`/`warp` as the file already does.

- [ ] **Step 5: Pick the generic attention pipe in `vision.rs`**

In `VisionEncoder::open` (`crates/model/src/vision.rs`): delete the
`anyhow::ensure!(use_vit_wmma(gpu), "MuseGlimmer vision …")` check;
in the `p_attn` push chain move the existing `pipe_vit_op(VIT_OP_ATTN_BIDIR_F16, …)` arm above the `else if gpu.coopmat.supported` arm and guard it with `else if is_glimmer` (so glimmer never reaches `pipe_vit_fa_xmx`); set `p_attn_win` to `Some(p_attn)` when `!use_vit_wmma(gpu)`.

In `encode_image_bytes`, replace the attention tuple's `else` branch with:

```rust
            let (attn_pipe, attn_pc, rows) = if use_vit_wmma(gpu) {
                // unchanged
            } else if self.glimmer.is_some() {
                (self.p_attn, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, u32::from(windowed.is_some()), 0, attn_scale, 0.0), 8)
            } else {
                (self.p_attn, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, u32::from(windowed.is_some()), 0, attn_scale, 0.0),
                    if gpu.coopmat.supported { 64 } else { 8 })
            };
```

- [ ] **Step 6: Run the tests, expect pass**

Run: `cargo test --locked -p model --test glimmer_vision_vk -- --nocapture`
Expected: `glimmer_vision_vk_matches_fp32_oracle` PASS (`cos > 0.9999`), `glimmer_vision_vk_w8a8_matches_fp32_oracle` SKIP on mac.
Also `cargo check --locked --features metal --workspace --tests` clean.

- [ ] **Step 7: Commit**

```bash
git add crates/vk/metal_shaders/vit_ops.metal crates/vk/shaders/vit_ops.comp crates/model/src/vision.rs crates/model/tests/glimmer_vision_vk.rs
git commit -m "metal: windowed 96-wide ViT attention for MuseGlimmer on Apple Silicon"
```

---

### Task 2: Metal Glimmer engine image path

**Files:**
- Modify: `crates/model/src/glimmer.rs`
- Test: `crates/model/src/glimmer/tests.rs`

**Interfaces:**
- Consumes: `crate::vision::{InputSegment, EncodedImage}`.
- Produces (used by Task 3): `Glimmer::MMPROJ` methods below.

Exact signatures in `crates/model/src/glimmer.rs`:

```rust
fn image_embedding_digest(embds: &[f32]) -> u64;                 // FNV-1a over f32 bytes
fn rmsnorm_row(row: &mut [f32], eps: f32);
fn mm_rows(hidden: usize, vocab: usize, ctx: usize, eps: f32,
           segs: &[crate::vision::InputSegment<'_>],
           embed_text: &mut dyn FnMut(u32, &mut [f32]) -> Result<()>)
    -> Result<(Vec<u32>, Vec<f32>)>;
impl Glimmer {
    fn embed_row(&self, id: u32, row: &mut [f32]) -> Result<()>;
    fn mm_rows(&self, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<u32>, Vec<f32>)>;
    fn prefill(&mut self, gpu: &Gpu, ids: &[u32], head: bool, embs: Option<&[f32]>) -> Result<usize>;
    fn run_projected(&mut self, gpu: &Gpu, ids: &[u32], head: bool, verify: VerifyMode,
                     projection: Projection, split: bool, embs: Option<&[f32]>) -> Result<()>;
    pub fn n_embd(&self) -> usize;                              // self.hidden
    pub fn eval_logits_mm(&mut self, gpu: &Gpu, segs: &[crate::vision::InputSegment<'_>])
        -> Result<(Vec<f32>, usize)>;                            // (logits, 0)
    pub fn generate_stream_mm(&mut self, gpu: &Gpu, segs: &[crate::vision::InputSegment<'_>],
        max: usize, sampling: Option<(&SampleCfg, u64)>, prediction: Option<&[u32]>,
        views: &[Vec<u32>], sink: &mut dyn FnMut(u32) -> bool) -> Result<usize>;  // emitted tokens
}
```

`mm_rows` semantics: text tokens via `embed_text`; for an image, `bail!` when
`embds.len() != n_tokens * hidden`; RMS-norm every image row; id = digest `% vocab`, repeated
`n_tokens`; `bail!("empty multimodal prompt")` on no rows; `bail!` when `ids.len() > ctx`.
`generate_stream_mm` = `generate_with_views` with `prefill(..., Some(&embs))`, draft branch only
when `embs.is_none()`, counting the emitted tokens with a wrapper sink.

- [ ] **Step 1: Write the failing unit tests** in `crates/model/src/glimmer/tests.rs`

```rust
use crate::vision::{EncodedImage, InputSegment};

fn enc(embds: Vec<f32>, n_tokens: usize) -> EncodedImage {
    EncodedImage { embds, nx: 1, ny: 1, n_tokens, is_mrope: false, encode_ms: 0.0 }
}

#[test]
fn mm_rows_text_rows_match_embed_row() {
    let mut embed = |id: u32, row: &mut [f32]| {
        for (i, v) in row.iter_mut().enumerate() { *v = id as f32 + i as f32; }
        Ok(())
    };
    let (ids, embs) = mm_rows(4, 100, 16, 1e-6, &[InputSegment::Text(&[3, 4])], &mut embed).unwrap();
    assert_eq!(ids, vec![3, 4]);
    assert_eq!(embs, vec![3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn mm_rows_image_rows_rmsnorm_and_digest() {
    let img = enc(vec![3.0, 4.0, 0.0, 0.0], 1);
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    let (ids, embs) = mm_rows(4, 1000, 16, 0.0, &[InputSegment::Image(&img)], &mut embed).unwrap();
    assert_eq!(ids, vec![(image_embedding_digest(&img.embds) % 1000) as u32]);
    assert!((embs[0] - 1.2).abs() < 1e-5 && (embs[1] - 1.6).abs() < 1e-5);
}

#[test]
fn mm_rows_two_images_get_distinct_ids() {
    assert_ne!(image_embedding_digest(&[1.0, 2.0]) % 1_000_000, image_embedding_digest(&[1.0, 3.0]) % 1_000_000);
    assert_eq!(image_embedding_digest(&[1.0, 2.0]), image_embedding_digest(&[1.0, 2.0]));
}

#[test]
fn mm_rows_rejects_bad_shape() {
    let img = enc(vec![1.0, 2.0, 3.0], 2);
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    assert!(mm_rows(2, 10, 16, 1e-6, &[InputSegment::Image(&img)], &mut embed).is_err());
}

#[test]
fn mm_rows_rejects_empty_and_over_ctx() {
    let mut embed = |_: u32, _: &mut [f32]| Ok(());
    assert!(mm_rows(2, 10, 16, 1e-6, &[], &mut embed).is_err());
    assert!(mm_rows(2, 10, 2, 1e-6, &[InputSegment::Text(&[1, 2, 3])], &mut embed).is_err());
}
```

- [ ] **Step 2: Run them, expect failure**

Run: `cargo test --locked -p model --lib glimmer::tests::mm_rows -- --nocapture`
Expected: FAIL — `mm_rows` / `image_embedding_digest` not found.

- [ ] **Step 3: Implement the free functions and `embed_row`**

Implement the five signatures above in `crates/model/src/glimmer.rs`; `embed_tokens` is
rewritten as a loop over `embed_row` and keeps its RMS norm.

- [ ] **Step 4: Thread `embs` through `prefill` / `run_projected`**

When `embs` is `Some(rows)`, `run_projected` writes `rows[pos * self.hidden .. (pos + ids.len()) * self.hidden]`
to `buffers[1]` instead of `self.embed_tokens(ids)`; `prefill` slices per chunk at
`self.history.len() * self.hidden`. `run_inner`/`run_token`/`run_greedy_step` pass `None`.

- [ ] **Step 5: Add `eval_logits_mm` / `generate_stream_mm` / `n_embd`**

`generate_with_views` becomes a thin wrapper over a private `generate_inner(..., embs: Option<&[f32]>, ...)`;
the draft branch is `if self.draft.is_some() && embs.is_none()`.

- [ ] **Step 6: Add the ignored real-checkpoint test** in `crates/model/src/glimmer/tests.rs`

```rust
#[test]
#[ignore = "set GLIMMER_GGUF and GLIMMER_MMPROJ"]
fn mm_real_checkpoint_logits() -> Result<()> {
    let g = Gguf::open(std::path::Path::new(&std::env::var("GLIMMER_GGUF")?))?;
    let gpu = Gpu::new()?;
    let enc = crate::vision::VisionEncoder::open(
        std::path::Path::new(&std::env::var("GLIMMER_MMPROJ")?), &gpu)?;
    let img = image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 128]));
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img).write_to(&mut png, image::ImageFormat::Png)?;
    let enc_img = enc.encode_image_bytes(&gpu, &png.into_inner())?;
    let mut model = Glimmer::new(&g, &gpu, 1024)?;
    let segs = [InputSegment::Text(&[1u32, 2, 3]), InputSegment::Image(&enc_img)];
    let (a, _) = model.eval_logits_mm(&gpu, &segs)?;
    assert_eq!(a.len(), model.logits.len());
    assert!(a.iter().all(|x| x.is_finite()));
    model.reset();
    let (b, _) = model.eval_logits_mm(&gpu, &segs)?;
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5));
    Ok(())
}
```

- [ ] **Step 7: Run the unit tests and the real one**

Run: `cargo test --locked -p model --lib glimmer::tests::mm_rows -- --nocapture` → PASS.
Run: `GLIMMER_GGUF=models/muse-glimmer/Muse-Glimmer-1.5-30B-IQ2_XXS.gguf GLIMMER_MMPROJ=models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf cargo test --release --locked -p model --lib glimmer::tests::mm_real_checkpoint_logits -- --ignored --nocapture` → PASS.

- [ ] **Step 8: Commit**

```bash
git add crates/model/src/glimmer.rs crates/model/src/glimmer/tests.rs
git commit -m "model: image embeddings for the Metal Glimmer engine"
```

---

### Task 3: `serve` vision slot and mm dispatch for Metal Glimmer

**Files:**
- Modify: `crates/serve/src/lib.rs`
- Test: `crates/serve/tests/glimmer_vision_metal.rs` (new)

**Interfaces:**
- Consumes: `Glimmer::n_embd()`, `Glimmer::eval_logits_mm(gpu, segs)`, `Glimmer::generate_stream_mm(gpu, segs, max, sampling, prediction, views, sink)` (Task 2).
- Produces: `fn mac_lazy_vision_slot(gpu: &vk::Gpu, mp: Option<std::path::PathBuf>, explicit: bool, expected_proj_dim: u32) -> Result<Option<Mutex<VisionSlot>>>` in `crates/serve/src/lib.rs`.

- [ ] **Step 1: Write the failing integration test** `crates/serve/tests/glimmer_vision_metal.rs`

```rust
//! Ignored: needs the real checkpoint pair.
//! GLIMMER_GGUF=models/muse-glimmer/Muse-Glimmer-1.5-30B-IQ2_XXS.gguf
//! GLIMMER_MMPROJ=models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
use std::path::Path;

fn png64() -> Vec<u8> {
    let img = image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 128]));
    let mut c = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img).write_to(&mut c, image::ImageFormat::Png).unwrap();
    c.into_inner()
}

#[test]
#[ignore]
fn serves_an_image_on_mac_metal() {
    let gguf = std::env::var("GLIMMER_GGUF").unwrap();
    let mmproj = std::env::var("GLIMMER_MMPROJ").unwrap();
    let mut eng = serve::Engine::open_with_mmproj(
        Path::new(&gguf), None, 0, 1024, None, false, false, false, Some(Path::new(&mmproj)), false,
    ).unwrap();
    assert!(eng.supports_vision(), "expected a vision encoder");
    let image = eng.encode_image_bytes(&png64()).unwrap();
    let chunks = eng.split_prompt_with_images("<|image|>What is in this image?", 1).unwrap();
    let (logits, cached) = eng.eval_logits_mm(&chunks, &[image.clone()]).unwrap();
    assert!(!logits.is_empty() && cached == 0);
    let n = eng.chat_tokens_mm(&chunks, &[image], 8, None, &mut |_| true).unwrap();
    assert!(n > 0 && n <= 8);
}

#[test]
#[ignore]
fn rejects_a_bad_mmproj_path() {
    let gguf = std::env::var("GLIMMER_GGUF").unwrap();
    let bad = std::env::temp_dir().join("lunatic-not-a-mmproj.bin");
    std::fs::write(&bad, b"nope").unwrap();
    let r = serve::Engine::open_with_mmproj(
        Path::new(&gguf), None, 0, 1024, None, false, false, false, Some(&bad), false,
    );
    assert!(r.is_err(), "an explicit non-mmproj path must fail open");
}
```

(Check the `serve::Engine` import path and the `open_with_mmproj` argument count in
`crates/serve/src/lib.rs:1375`; `serve` is the crate name.)

- [ ] **Step 2: Run it, expect failure**

Run: `GLIMMER_GGUF=... GLIMMER_MMPROJ=... cargo test --release --locked --features metal -p serve --test glimmer_vision_metal -- --ignored --nocapture`
Expected: FAIL — `native Glimmer is single-GPU text only` (the `mmproj_path.is_none()` ensure).

- [ ] **Step 3: Wire the vision slot**

1. Extract `mac_lazy_vision_slot(gpu, mp, explicit, expected_proj_dim)` from the mac arm of the
   shared vision block (`crates/serve/src/lib.rs`, the `if cfg!(target_os = "macos") { let probe = … }` code):
   same probe (`gpu.coopmat.supported`, `VisionConfig::from_gguf`, `validate_contract`,
   `proj_dim` check, bail when `explicit`, ignore-and-log otherwise), **without** the
   `MuseGlimmer vision is supported on CUDA` bail. Call it from the shared block (mac arm) and
   from the mac Glimmer branch with `glimmer.n_embd() as u32`.
2. In the mac Glimmer branch (`crates/serve/src/lib.rs:2497`): `ensure!(tp_size == 1, "native Glimmer is single-GPU only")`;
   resolve `mp = if no_mmproj { None } else { mmproj_path.map(Path::to_path_buf).or_else(|| discover_mmproj(model)) }`;
   `vision: mac_lazy_vision_slot(&gpu, mp, mmproj_path.is_some(), glimmer.n_embd() as u32)?`.
3. `expected_proj_dim` match: `ModelGraph::Glimmer(gl) => gl.n_embd() as u32`.
4. `eval_logits_mm` arm: `ModelGraph::Glimmer(gl) => gl.eval_logits_mm(gpu, &segs).map(|(l, _)| (l, 0))`.
5. `chat_tokens_mm_with_cached` arm: `ModelGraph::Glimmer(gl) => gl.generate_stream_mm(gpu, &segs, max_new, sample, None, &[], sink)`
   (the `GlimmerVk` arm already `publish_cached_out(cached_out, 0)` before the match; `Ok((n, 0))` follows).

- [ ] **Step 4: Run the test, expect pass**

Run: `GLIMMER_GGUF=... GLIMMER_MMPROJ=... cargo test --release --locked --features metal -p serve --test glimmer_vision_metal -- --ignored --nocapture`
Expected: PASS. Also `cargo check --locked --features metal --workspace --tests`.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/lib.rs crates/serve/tests/glimmer_vision_metal.rs
git commit -m "serve: Muse Glimmer mmproj vision on macOS Metal"
```

---

### Task 4: Catalog, probe, docs and encode timings

**Files:**
- Modify: `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `AGENTS.md`, `README.md`

**Interfaces:**
- Consumes: nothing from other tasks beyond behaviour above.
- Produces: no code interfaces.

- [ ] **Step 1: Flip the catalog test first**

`crates/cli/src/catalog.rs` test around line 3178: `mac_cat["hardware"][0]["models"]["llm"][0]["vision"]` must be `true` on `apple-silicon`.

- [ ] **Step 2: Run it, expect failure**

Run: `cargo test --locked -p lunatic-local --lib catalog::tests -- --nocapture`
Expected: FAIL on the mac vision assertion.

- [ ] **Step 3: Make it pass**

`ModelSpec::supports_vision_on`: add `"apple-silicon"` for `muse-glimmer`
(`self.arch == "muse-glimmer" && (CUDA_HW.contains(&hw_id) || GLIMMER_VISION_VK_HW.contains(&hw_id) || hw_id == "apple-silicon")`).
`crates/cli/src/probe.rs` glimmer hint block: give `apple-silicon` its own line
("single slot; Metal mmproj vision (50L ViT, lazy ~1.6 GiB Q8_0 + ~1.45 GiB scratch on first image); excludes optional DFlash-2 (~1.88 GiB)"),
and keep the CUDA / AMD strings for their targets. Update the probe hint tests at
`probe.rs:3121` and nearby if they switch on target.

- [ ] **Step 4: Docs**

`README.md:93` Vision row: add "or Apple Silicon Metal (`mmproj*.gguf`, lazy)" next to the
CUDA/Vulkan-RDNA entries. `AGENTS.md`: in the Muse Glimmer 1.5 bullets, state Metal vision
(lazy, generic `vit_ops` op-2 windowed attention, no W8A8, no DFlash on images) and in the
macOS gap line of the support table if present.

- [ ] **Step 5: Real-shape encode timing**

Run: `LUNATIC_PROFILE_VISION=1 cargo test --release --locked -p model --test glimmer_vision_vk glimmer_vision_vk_bench_real_dims -- --ignored --nocapture`
Record the per-size encode numbers in `AGENTS.md` (marked as measured here), or note "unmeasured" if the run is impractical.

- [ ] **Step 6: Run the catalog/probe tests, then commit**

Run: `cargo test --locked -p lunatic-local --lib -- --nocapture` → PASS.

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs AGENTS.md README.md
git commit -m "docs+cli: Muse Glimmer Metal vision in catalog, probe and docs"
```
