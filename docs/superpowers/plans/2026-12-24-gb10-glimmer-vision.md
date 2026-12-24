# Muse Glimmer 1.5 Native CUDA Multimodal Vision Implementation Plan (Phase 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship fast, bit-accurate native zero-`cuBLAS` CUDA multimodal vision (`muse_glimmer_vision`) for **Meta Muse Glimmer 1.5 30B** across both official HF `NVFP4`/`BF16` safetensors directories and GGUF `mmproj*.gguf` files, with lazy `0 MiB` idle residency, multi-image prefix caching, and full `DFlash-2` 32-node tree speculative decoding across all HTTP surfaces on **NVIDIA DGX Spark (`GB10`, `sm_121a`)** and `sm_86`/`sm_120a`.

**Architecture:** Extend `crates/model/src/vision.rs`, `crates/cuda/cu/vit_ops.cu`, and `crates/cuda/src/vision.rs` with `VisionArch::MuseGlimmer` (`50`-layer `Dh = 96` Tensor-Core FlashAttention-2 with `32×32` sparse window bounds, 1-indexed 2D NeoX RoPE, zero-masked `32×32` bilinear `pos_emb`, channel-major `2×2` pixel shuffle, 2-layer `gelu_erf` adapter + projection + weightless `perception_emb_norm`, loading either ModelOpt `MXFP8`/`W4A16_NVFP4`/`BF16` HF safetensors or GGUF `mmproj`). Wire pre-normalized image embeddings into `GlimmerCuda::{eval_logits_mm, chat_stream_mm}` (`<|image_start|>` `200080` + `<|patch|>` `200092 × N` + `<|image_end|>` `200081`) with content-hashed `PrefixSlot` image digests and `DFlash-2` tap priming.

**Tech Stack:** Rust, CUDA Driver API (`libcuda.so.1` via `dlopen`), `nvcc` PTX/cubin (`sm_121a`, `sm_120a`, `sm_86`), `HMMA.16816.F32.F16` + `cp.async.cg` Tensor-Core ViT kernels.

**Spec:** `docs/superpowers/specs/2026-12-24-gb10-glimmer-vision-design.md`

## Global Constraints

- **Zero external GPU libraries:** `dlopen("libcuda.so.1")` only — zero `cuBLAS`, zero `NCCL`, zero `libcudart`.
- **Zero register/stack spills on `sm_121a`:** Every kernel in `crates/cuda/cu/vit_ops.cu`, `crates/cuda/cu/glimmer_ops.cu`, and all `.cu` files must report `0 bytes stack frame, 0 spill stores, 0 spill loads` under `nvcc -arch=sm_121a -Xptxas=-v`.
- **3-arch compile & `sm_86` SMEM gate:** `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must compile cleanly (`<= 48 KiB` static `__shared__` on `sm_86`, or `#if LF_ARCH >= 1200` + `needs_100k_smem` registration in `crates/cuda/src/runtime.rs`).
- **Zero idle text regression:** Lazy CUDA vision registration must consume `0 MiB` extra GPU/UMA memory until the first image request arrives (`--no-mmproj` disables vision completely) and leave text-only `perf_glimmer` throughput unchanged.
- **Live `sparky1` (`GB10`) hygiene:** Pass `-- --test-threads=1` to all GPU `cargo test` commands; run at most one `perf_glimmer` or `lunatic-local serve` process at a time; never delete cached `.qsc` sidecars under `/home/eran/models/glimmer-gb10`.

## Review Focus

1. **Double-normalization of image embeddings (`perception_emb_norm` vs `embed_norm`):** `VisionEncoderCuda` already applies weightless `perception_emb_norm` (`RMSNorm(6656, eps=1e-5)`), so `GlimmerCuda` multimodal prefill must place image vectors directly into `d_h` (skipping `embed_norm`) and still apply layer 0's centered `input_layernorm` (`x * (1 + w)`). Pinned in Task 2 (`glimmer_mm_prefill_and_dflash2_tree_parity`).
2. **Prefix-cache collision across distinct same-resolution images:** Two different `224×224` images produce identical flat token IDs `[200080, 200092 × 64, 200081]`; `GlimmerCuda` `PrefixSlot` matching must verify per-position `mm_digest` hashes so distinct images never collide while Turn 2 on the *same* image hits the prefix cache. Pinned in Task 2 (`glimmer_mm_prefix_cache_isolates_distinct_images_and_reuses_same_image`).
3. **Zero-masked border bilinear weights when `gh < 32` or `gw < 32`:** `_get_pos_emb_layout` masks out-of-range `floor < 0` or `ceil >= 32` weights to `0.0` instead of clamping duplicate border weights. Pinned in Task 1 (`glimmer_vision_hf_and_gguf_oracle_parity` at `gh = 12, gw = 20` and `gh = 36, gw = 20`).
4. **Channel-major `2×2` pixel shuffle (`c * 4 + s`) & GGUF interleaved vs HF NeoX Q/K RoPE:** Pinned in Task 1 (`glimmer_vision_hf_and_gguf_oracle_parity` testing both HF ModelOpt safetensors and GGUF `muse-glimmer-1.5` `mmproj` against the same `FP32` reference oracle).
5. **Multimodal image span straddling a `chunk` boundary (`chunk < img.n_tokens`):** Pinned in Task 2 (`glimmer_mm_prefill_and_dflash2_tree_parity` with `chunk = 32` and multi-image `[Text, Image1(40 tok), Text, Image2(40 tok), Text]`).

---

### Task 1: `MuseGlimmer` CUDA Vision Tower (`vit_ops.cu` `Dh = 96` Window/Full FA2, HF `MXFP8`/`NVFP4`/`BF16` & GGUF `mmproj` Loaders, and `FP32` Oracle Parity)

**Files:**
- Modify: `crates/model/src/vision.rs`
- Modify: `crates/cuda/cu/vit_ops.cu`
- Modify: `crates/cuda/src/vision.rs`
- Create: `crates/cuda/tests/glimmer_vision_parity.rs`

**Interfaces:**
- Produces:
  - `model::vision::VisionArch::MuseGlimmer`
  - `model::vision::glimmer_smart_resize(height: u32, width: u32, patch_size: usize, merge_size: usize, max_tokens: usize) -> (u32, u32)`
  - `model::vision::preprocess_glimmer_image_rgb8(bytes: &[u8], patch_size: usize, merge_size: usize, max_tokens: usize) -> Result<(Vec<u8>, usize, usize)>` (returns Lanczos3-resized RGB8 bytes + `(gh, gw)` in `patch_size` units)
  - `cuda::vision::glimmer_hf_vision_proj_dim(dir: &Path) -> Result<Option<usize>>` (fast `<1 ms` `config.json` check returning `Some(text_config.hidden_size)` when `vision_config.model_type == "muse_glimmer_vision"` and vision tensors exist in `model.safetensors.index.json` / `model.safetensors`)
  - `cuda::VisionEncoderCuda::open(path: &Path, device_ordinal: Option<usize>) -> Result<Self>` (transparently accepts either a Muse Glimmer HF checkpoint directory or a `.gguf` `mmproj` file!)
  - `cuda::VisionEncoderCuda::encode_image_bytes(&mut self, bytes: &[u8]) -> Result<model::vision::EncodedImage>`

- [ ] **Step 1: Write the failing `FP32` oracle test for both HF ModelOpt (`MXFP8` + `W4A16_NVFP4` + `BF16`) and GGUF `muse-glimmer-1.5` `mmproj` in `crates/cuda/tests/glimmer_vision_parity.rs`**

Build a compact synthetic 4-layer `MuseGlimmer` vision checkpoint (`hidden_size = 192` or `384`, `num_attention_heads = 2` or `4` with `d_head = 96`, `intermediate_size = 512`, `patch_size = 14`, `patch_temporal = 2`, `merge_size = 2`, `pos_emb_height = 8`, `pos_emb_width = 8`, `use_ij_pos_encoding = true`, `layer_types = ["window_attention", "window_attention", "full_attention", "full_attention"]`, `out_hidden_size = hidden_size * 4`, `projector_hidden_size = 256`, `text_hidden_size = 320`, `rms_norm_eps = 1e-5`) exported **both** as:
1. An HF directory (`config.json`, `processor_config.json`, `model.safetensors`) using `BF16` (`patch_embedding` `[D, 1176]`, `position_embedding_table` `[64, D]`, norms, `vision_adapter.fc1/fc2`, `vision_projection`), ModelOpt **`MXFP8`** (`F8_E4M3` `weight` + `U8` `weight_scale_inv` UE8M0 `[out, in/32]` on `q_proj`, `k_proj`, `v_proj`, `attn.proj`, `mlp.fc2`), and ModelOpt **`W4A16_NVFP4`** (`U8` packed E2M1 `weight` + `F8_E4M3` `weight_scale` `[out, in/16]` + `F32` `weight_scale_2` `[1]` on `mlp.fc1`); and
2. A GGUF `mmproj` (`clip.projector_type = "muse-glimmer-1.5"`, `v.patch_embd.weight` + `v.patch_embd.weight.1`, interleaved `_unpermute_for_rope` `attn_q`/`attn_k`, `mm.0.weight`, `mm.1.weight`, `mm.2.weight`).

Test **two** non-square PNG images — one smaller than the `pos_emb` grid (`gh = 6, gw = 10` vs `8×8` -> tests zero-masked border bilinear weights!) and one crossing multiple `8×8` sparse windows (`gh = 12, gw = 10` -> `4` unequal windows `[8×8, 8×2, 4×8, 4×2]`) — asserting `cosine_sim > 0.9999` and `max_abs < 5e-3` against a pure-Rust `FP32` reference implementation of the exact `muse_glimmer.py` math, plus exact HF-vs-GGUF match.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_vision_parity -- --test-threads=1`
Expected: FAIL (`VisionArch::MuseGlimmer` / `glimmer_hf_vision_proj_dim` not yet implemented).

- [ ] **Step 3: Implement `VisionArch::MuseGlimmer`, `glimmer_smart_resize`, and `preprocess_glimmer_image_rgb8` in `crates/model/src/vision.rs`**

1. Add `VisionArch::MuseGlimmer` and extend `VisionConfig` with `pos_emb_h: usize`, `pos_emb_w: usize`, `use_ij_pos_encoding: bool`, `adapter_dim: usize`, `text_rms_eps: f32`, `max_image_tokens: usize`, and `is_full_layer: Vec<bool>`.
2. In `VisionConfig::from_gguf`, accept `"muse-glimmer-1.5"` (`use_ij_pos_encoding = true`) and `"muse-glimmer"` (`use_ij_pos_encoding = false`):
   - `adapter_dim` from `mm.0.weight` `dims[1]` (`4096`), `proj_dim` from `mm.2.weight` `dims[1]` (`6656`), `pos_emb_h = pos_emb_w = isqrt(v.position_embd.weight.dims[1])` (`32`), `is_full_layer = (0..n_layer).map(|l| (l + 1) % 4 == 0 || l + 1 == n_layer).collect()`, `use_erf = true`, `max_image_tokens = 4096` (or `LUNATIC_GLIMMER_MAX_IMAGE_TOKENS`), `text_rms_eps = 1e-5`.
   - Keep `Vulkan` `VisionEncoder::open` returning a clear bail on `VisionArch::MuseGlimmer` (`"MuseGlimmer vision is supported on CUDA"`).
3. Implement `glimmer_smart_resize` matching `muse_glimmer.py` `_smart_resize(height, width, factor = patch_size * merge_size, max_tokens)` and `preprocess_glimmer_image_rgb8` using `FilterType::Lanczos3`.

- [ ] **Step 4: Implement `MuseGlimmer` CUDA kernels in `crates/cuda/cu/vit_ops.cu` and HF/GGUF `VisionEncoderCuda` execution in `crates/cuda/src/vision.rs`**

1. In `crates/cuda/cu/vit_ops.cu` (keeping `0` spills and `<= 48 KiB` static SMEM on `sm_86`/`sm_120a`/`sm_121a`):
   - `vit_glimmer_rgb8_to_patches_f16`: packs raw `RGB8` `[gh * patch, gw * patch, 3]` into `[gh * gw, k_patch_pad]` `FP16` (`frame_pw = 3 * patch * patch` in `[ch, py, px]` order, `(rgb / 255.0f - mean[ch]) / std[ch]`, zero-padded to multiple of 32).
   - `vit_glimmer_add_pos_f16`: adds precomputed/device `FP16` or `FP32` zero-masked bilinear `pos_emb` `[n_patches, d_pad]` onto patch GEMM output.
   - `vit_permute_rows_f16`: permutes `[n_patches, d_pad]` `FP16` rows via `uint32_t perm[n_patches]` (`uint4` vectorized).
   - `vit_glimmer_rope_qkv_f16`: splits fused `QKV[n_patches, 3 * n_embd]` (`n_embd = n_head * 96`) into `Q, K, V` `[n_patches, n_embd]` and applies 1-indexed 2D NeoX half-split RoPE (`d in 0..48` paired with `d + 48`, `freqs[0..24] = w_1idx * inv_freq`, `freqs[24..48] = h_1idx * inv_freq`).
   - `vit_fa2_dh96`: double-buffered `cp.async.cg` `HMMA.16816.F32.F16` FlashAttention-2 for `Dh = 96` (`6 × 16`), taking optional `const uint2* seg_bounds` (`nullptr` on `full_attention` layers -> `[0, n_patches)`; non-null on `window_attention` layers -> CTA sweeps `[min_q seg_start, max_q seg_end)` and masks `k < q_seg_start || k >= q_seg_end` to `-INF`, padding inactive `r >= n_patches` query rows nicely).
   - `vit_glimmer_pixel_shuffle_f16`: channel-major `2×2` pixel shuffle `[gh * gw, n_embd] -> [(gh/2)*(gw/2), n_embd * 4]` (`dst[y, c * 4 + s]`).
   - `vit_rmsnorm_weightless_f16_to_f32`: weightless `FP32` RMSNorm (`y_f32[r, d] = f16_to_f32(x[r, d]) * rsqrtf(mean_sq + eps)` for `d < proj_dim`).
2. In `crates/cuda/src/vision.rs`:
   - Implement `glimmer_hf_vision_proj_dim(dir: &Path) -> Result<Option<usize>>` and `VisionEncoderCuda::open_glimmer_hf(dir: &Path, device_ordinal: Option<usize>) -> Result<Self>` supporting `BF16`/`F16`/`F32`, `MXFP8` (`F8_E4M3` + `U8` UE8M0 `2^(e - 127)` `weight_scale_inv`, `group_size = 32`), and `W4A16_NVFP4` (`U8` E2M1 + `F8_E4M3` `weight_scale`, `group_size = 16`, + `F32` `weight_scale_2`), folding `patch_embedding.weight` `[D, 2 * 588]` into `slab0 + slab1` `[D, 588]` (padded to `k_patch_pad = 608`) and fusing `[q_proj; k_proj; v_proj]` into `[3 * D, D]`.
   - Extend GGUF `VisionEncoderCuda::open` for `VisionArch::MuseGlimmer` (summing `v.patch_embd.weight` + optional `v.patch_embd.weight.1`, re-permuting GGUF's interleaved `attn_q`/`attn_k` rows `(2*k, 2*k+1) -> (k, k + 48)` to NeoX half-split, loading `mm.0.weight`, `mm.1.weight`, `mm.2.weight`).
   - Size dynamic/max scratch up to `max_image_tokens = 4096` (`max_patches = 16,384` — allocate `max_patches` activation buffers lazily or reallocate on demand when `n_patches` grows so small images use minimal scratch while `4,096`-token high-res images run in one pass!) and execute the 50-layer pipeline using `vit_gemm_f16` + `vit_fa2_dh96`.

- [ ] **Step 5: Verify zero spills, 3-arch workspace compile, and `glimmer_vision_parity`**

Run:
```bash
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v crates/cuda/cu/vit_ops.cu -o /tmp/vit_ops_sm121a.cubin 2>&1 | grep -E "spill|stack frame" | grep -v "0 bytes" || echo "ZERO_SPILLS_OK"
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_vision_parity -- --test-threads=1
```
Expected: `ZERO_SPILLS_OK`, 3-arch check clean, `glimmer_vision_parity` PASS.

- [ ] **Step 6: Commit Task 1**

```bash
git add crates/model/src/vision.rs crates/cuda/cu/vit_ops.cu crates/cuda/src/vision.rs crates/cuda/tests/glimmer_vision_parity.rs
git commit -m "feat(cuda,vision): native MuseGlimmer 50L Tensor-Core CUDA ViT (HF MXFP8/NVFP4 & GGUF mmproj)"
```

---

### Task 2: `GlimmerCuda` Multimodal Prefill, Image-Digest Prefix Cache, `DFlash-2` Tree Speculation & `serve` Wiring

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cuda/src/engine.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cuda/tests/glimmer_vision_parity.rs`

**Interfaces:**
- Consumes: `model::vision::{EncodedImage, InputSegment}`, `cuda::vision::glimmer_hf_vision_proj_dim`, `cuda::VisionEncoderCuda`.
- Produces:
  - `cuda::glimmer::GLIMMER_IMAGE_PATCH_TOKEN_ID: u32 = 200092`
  - `GlimmerCuda::eval_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)>`
  - `GlimmerCuda::chat_stream_mm(&mut self, segs: &[model::vision::InputSegment<'_>], max_new: usize, sample: Option<(&CudaSampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, CudaSpecStats)>`
  - `serve` support for `ModelDialect::Glimmer` (`<|image_start|>` `200080` .. `<|image_end|>` `200081`), `CudaGraph::Glimmer` in `eval_logits_mm` / `chat_tokens_mm`, and lazy `CudaVisionSlot` registration on both HF Glimmer directories and GGUF Glimmer + `mmproj*.gguf`.

- [ ] **Step 1: Add failing multimodal `GlimmerCuda` + `DFlash-2` + Prefix-Cache + `serve` tests in `crates/cuda/tests/glimmer_vision_parity.rs` (and `crates/serve/src/lib.rs` unit test)**

Add tests verifying:
1. `glimmer_mm_prefill_and_dflash2_tree_parity`: builds a toy `GlimmerCuda` + `DFlash-2` drafter (`chunk = 32`, `n_swa = 64`), feeds `[Text, Image1(40 tok), Text, Image2(40 tok), Text]` (crossing both `chunk = 32` boundaries and `n_swa = 64` wrap!), verifies:
   - `eval_logits_mm` matches an exact `FP32` CPU oracle where image rows bypass `embed_norm` and enter layer 0's `input_layernorm` (`x * (1 + w)`) directly (`max_abs < 5e-3`);
   - `chat_stream_mm` with 32-node `DFlash-2` tree produces `24/24` identical greedy tokens to `--no-draft` (`chat_stream_mm` without draft) AND achieves accepted draft tokens (`stats.accepted > 0`).
2. `glimmer_mm_prefix_cache_isolates_distinct_images_and_reuses_same_image`:
   - `eval_logits_mm` on `[Prefix, ImageA(24 tok), Question]` saves a `PrefixSlot`.
   - `eval_logits_mm` on `[Prefix, ImageB(24 tok), Question]` (same token count, different `EncodedImage.data`) reports `cached <= Prefix.len()` (never reuses `ImageA`'s KV!) and matches a fresh engine's cold `ImageB` logits (`max_abs == 0.0`).
   - Follow-up `[Prefix, ImageB(24 tok), Question, Turn2]` reuses the full `[Prefix, ImageB, Question]` prefix (`cached == Prefix.len() + 24 + Question.len()`) and matches cold prefill (`max_abs < 1e-3`).
3. In `crates/serve/src/lib.rs` unit tests: verify `ModelDialect::Glimmer` wraps `IMAGE_SENTINEL` with `<|image_start|>` and `<|image_end|>`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_vision_parity -- --test-threads=1`
Expected: FAIL (`eval_logits_mm` / `chat_stream_mm` missing on `GlimmerCuda`).

- [ ] **Step 3: Implement `GlimmerCuda::{eval_logits_mm, chat_stream_mm}` with non-double-normalized `d_h` injection, image-digest `PrefixSlot` safety, and `DFlash-2` priming**

1. In `crates/cuda/cu/glimmer_ops.cu` + `crates/cuda/src/glimmer.rs`:
   - Add a small zero-spill kernel `gl_prenorm_centered_from_h` (or mode flag on `gl_embed_unweighted_rmsnorm_prenorm_{q8,nvfp4_sm120}`) that, for rows overridden in `d_h` with `FP32` `EncodedImage` vectors (`cuMemcpyHtoDAsync` into `d_h + row_off * n_embd * 4`), computes `d_norm = d_h * rsqrt(mean(d_h^2) + eps) * w_in_norm` ( note: `w_in_norm` in `GlimmerCuda` already has `+1` baked in or matches `gl_embed_unweighted_rmsnorm_prenorm_*` — match the exact `w_in` convention used in `glimmer_ops.cu`!) and quantizes `d_xq` (`Q8_1` or `MXFP8` / `NVFP4`) identically to text rows, **without** running weightless `embed_norm` on those image rows.
   - Track per-token `mm_digests: Vec<u64>` (`0` for text tokens; non-zero 64-bit FNV-1a / xxhash over each image row's `f32` bytes + `(grid_h, grid_w, row_idx)` for image tokens) alongside `prefix_tokens` in `GlimmerCuda` and `PrefixSlot`, so `longest_common_prefix` stops immediately at the first index where `(tok_a, digest_a) != (tok_b, digest_b)`! Ensure text-only calls pass `0` digests with zero overhead.
   - Implement `prefill_mm`, `eval_logits_mm`, and `chat_stream_mm` on `GlimmerCuda` (TP=1; bail clearly if `tp_size > 1`), flattening `InputSegment::Image(img)` to `img.n_tokens` copies of `GLIMMER_IMAGE_PATCH_TOKEN_ID` (`200092`, or `cfg.vocab_size - 1` fallback ONLY in tiny synthetic toy configs where `vocab_size <= 200092`), priming `DFlash-2` (`df.prefill_prompt(&flat_ids[cached..], ...)`), saving the multimodal `PrefixSlot` anchor, and running the full greedy 32-node / 64-node `DFlash-2` tree or `T > 0` on-GPU `ink2_sample_rows_f32` speculative loop!
2. In `crates/serve/src/lib.rs` (and `crates/cuda/src/engine.rs`):
   - In `split_prompt_with_images_tokens`, handle `ModelDialect::Glimmer`:
     `text_strs[i].push_str("<|image_start|>"); text_strs[i + 1].insert_str(0, "<|image_end|>");`
   - Update `open_cuda_vision_slot` (or add `open_glimmer_cuda_vision_slot`) so:
     - When `model` is a Muse Glimmer HF directory (`is_glimmer_hf_dir(model)`) and `!no_mmproj`: if `mmproj_path` is provided, load/register `mmproj_path`; else if `cuda::vision::glimmer_hf_vision_proj_dim(model)? == Some(expected_proj_dim)`, register `CudaVisionSlot::Lazy { path: model.to_path_buf(), device_ordinal }` (or `Loaded` when `LUNATIC_VISION_EAGER=1`).
     - When `model` is a Muse Glimmer `.gguf` file and `!no_mmproj`: call `open_cuda_vision_slot(model, mmproj_path, no_mmproj, gl.n_embd(), devices_spec)?` so sibling `mmproj*.gguf` (`muse-glimmer-1.5` / `muse-glimmer`) registers lazily too!
   - Wire `CudaGraph::Glimmer(r)` in `CudaGraph::eval_logits_mm` and `CudaGraph::chat_tokens_mm`.

- [ ] **Step 4: Verify zero spills, 3-arch compile, and all `glimmer_vision_parity` + `serve` + `glimmer_cuda_parity` tests**

Run:
```bash
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p serve --lib -- --test-threads=1
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_vision_parity --test glimmer_cuda_parity -- --test-threads=1
```
Expected: 100% PASS, `0` spills on `sm_121a`.

- [ ] **Step 5: Commit Task 2**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cuda/tests/glimmer_vision_parity.rs
git commit -m "feat(glimmer,serve): multimodal prefill, image-digest prefix cache & DFlash-2 tree vision decode"
```

---

### Task 3: Live `sparky1` (`NVIDIA GB10`) 30B Multimodal Verification, `DFlash-2` Vision Benchmarks & Docs Update

**Files:**
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`
- Modify: `docs/BENCHMARKS.md`
- Modify: `AGENTS.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: Release `lunatic-local` and `perf_glimmer` binaries with Tasks 1–2 on `/home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4` (`+ -NVFP4-assistant`).
- Produces: Live-verified multimodal accuracy, ViT `ms/image` latency, warm image prefix-cache TTFT, and `DFlash-2` 32-node tree multimodal decode `tok/s` documented across `muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, and `README.md`, with `catalog.rs` and `probe.rs` updated in lockstep.

- [ ] **Step 1: Build release binaries & audit `0` `ptxas` spills across ALL `.cu` files on `sm_121a`**

Run:
```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
for f in crates/cuda/cu/*.cu; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v "$f" -o /tmp/check.cubin
done 2>&1 | grep -E "spill stores|stack frame" | grep -v "0 bytes" || echo "ALL_CUBINS_ZERO_SPILLS"
ldd target/release/lunatic-local target/release/perf_glimmer
```
Expected: `ALL_CUBINS_ZERO_SPILLS`, zero `cublas`/`nccl`/`cudart` in `ldd`.

- [ ] **Step 2: Run live 30B `Muse-Glimmer-1.5-30B-NVFP4` multimodal quality, parity & speed suite on `sparky1`**

1. Verify text-only zero-regression check (`./target/release/perf_glimmer --model /home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 32768 --n-gen 512`).
2. Start `./target/release/lunatic-local serve /home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --host 127.0.0.1 --port 18094 --ctx 131072` (one server at a time; kill cleanly after testing):
   - Confirm `GET /v1/models` advertises `"vision": true`, `"input_modalities": ["text", "image"]`, `capabilities.image_input.supported = true`, and startup log shows lazy CUDA vision registration (`0 MiB VRAM until first image`).
   - Synthesize deterministic crisp PNG fixtures with Python (`PIL` / pure stdlib PNG writer if `PIL` absent):
     1. **Visual Canary & Receipt OCR (`784×560`):** Header `"DGX SPARK"`, code `"MUSE 47"`, receipt lines `"ITEM A: $48.00"`, `"ITEM B: $80.50"`, `"TOTAL: $128.50"`, plus 3 distinct colored shapes (red circle, green square, blue triangle).
     2. **Chart / Architecture Table PNG (`1120×840`)** & **Second Distinct Canary (`"SPARK NODE 99"`, `"TOTAL: $310.00"`)** of identical `784×560` dimensions (testing live prefix-cache non-collision + multi-image comparison!).
   - Verify and measure across endpoints:
     - `/v1/chat/completions` (`reasoning_effort: "none"` & `"medium"`): exact OCR (`DGX SPARK`, `MUSE 47`, `$128.50`), shape/color identification, receipt->JSON extraction (`tok/s`), and **multi-image** (`2` images in 1 request comparing `$128.50` vs `$310.00`) + **Turn-2 warm image prefix-cache TTFT** (`cached_tokens` includes image tokens, TTFT `< 100 ms`!).
     - `/v1/responses` (`input_image`), `/v1/messages` (Anthropic base64 `image`), `/v1/decisions` (`input_image`), and `/v1/systemone` (`TypeSafe-Danger-Zone-Images: true` with `noul`, `choice`, `score`, and `box`!).
     - Restart with `--no-draft` and confirm multimodal greedy replies match `DFlash-2` 32-node tree (`100%` answer agreement + record exact `DFlash-2` vision speedup and ViT encode `ms/image`!).

- [ ] **Step 3: Update `catalog.rs` / `probe.rs` (in lockstep) & benchmark/guide docs, run final tests, and commit**

Update `crates/cli/src/catalog.rs` & `crates/cli/src/probe.rs` notes for Muse Glimmer 1.5 multimodal vision support, and document the measured `sparky1` multimodal capabilities, ViT `ms/image` latency, warm image prefix TTFT, and `DFlash-2` multimodal `tok/s` in `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, and `README.md`.

Run:
```bash
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p lunatic-local -p serve --lib -- --test-threads=1
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_vision_parity --test glimmer_cuda_parity -- --test-threads=1
```

Commit:
```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md docs/BENCHMARKS.md AGENTS.md README.md
git commit -m "docs,cli(glimmer,vision): document & advertise GB10 Muse Glimmer 1.5 native CUDA multimodal vision"
```
