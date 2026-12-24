# Muse Glimmer 1.5 Native CUDA Multimodal Vision on NVIDIA DGX Spark (`GB10`, `sm_121a`) & CUDA (`sm_86`/`sm_120a`) — Phase 1 Design

## 1. Intent & Roadmap Context

The goal across Phases 1–3 is for `lunatic-local` to lead every public **Meta Muse Glimmer 1.5 30B (`muse-glimmer`)** benchmark on a single **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)** while providing full multimodal capability:

- **Phase 1 (this spec):** Native zero-`cuBLAS` CUDA multimodal vision (`muse_glimmer_vision`) supporting both **direct HF safetensors checkpoints** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `Muse-Glimmer-1.5-30B`) and **GGUF `mmproj*.gguf`** (`clip.vision.projector_type = "muse-glimmer-1.5"` / `"muse-glimmer"`), lazy-materialized (`0 MiB` idle UMA on text workloads), integrated across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone`, with **lossless `DFlash-2` 32-node tree speculative decoding** active on multimodal requests.
- **Phase 2 (next):** `sm_121a` prefill roofline overtake (`4K`–`256K`, targeting `> 5,000 tok/s` @ `4K`, `> 4,000 tok/s` @ `32K`, `> 2,700 tok/s` @ `128K`).
- **Phase 3 (after Phase 2):** Paged 13-layer Global KV (`FP16` / `--kv-fp8`) + multi-slot batched `DFlash-2` concurrency (`C = 2..64`).

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Zero-download HF & GGUF multimodal loading:**
   - Auto-discover `vision_config` + `model.vision_tower.*` / `model.vision_adapter.*` / `model.vision_projection.*` directly inside `Muse-Glimmer-1.5-30B-NVFP4` (`model-00005-of-00005.safetensors`, dequantizing ModelOpt `MXFP8` `[F8_E4M3 + UE8M0 weight_scale_inv]` and `W4A16_NVFP4` `[U8 + F8_E4M3 weight_scale + F32 weight_scale_2]` plus `BF16` tensors into cached/device `FP16` ViT weights), **and** support sibling or `--mmproj` GGUF vision projectors (`clip.vision.projector_type = "muse-glimmer-1.5"` or `"muse-glimmer"`).
   - Lazy residency by default (`0 MiB` GPU/UMA memory until the first image request arrives; `LUNATIC_VISION_EAGER=1` loads at startup; `--no-mmproj` disables vision and keeps `"vision": false` in `GET /v1/models`).
2. **Exact `MuseGlimmer` 1.5 image preprocessing & 50-layer Tensor-Core CUDA ViT (`d_head = 96`):**
   - Exact `MuseGlimmerImageProcessor` aspect-ratio-preserving grid resize (`factor = patch_size * merge_size = 28`, `max_image_tokens = 4096`, `FilterType::Lanczos3` matching `PIL.Image.Resampling.LANCZOS`, `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]`).
   - Exact `patch_temporal = 2` still-image folding (`W_patch_2d = W_patch[:, 0..588] + W_patch[:, 588..1176]` for duplicated frames `[frame, frame]`, halving patch-embed work with identical math).
   - Exact `32×32` bilinear `position_embedding_table` interpolation (`use_ij_pos_encoding = true` for Glimmer 1.5, `false` swapped `xy` for Glimmer 1.0 GGUF `muse-glimmer`) + `ln_pre` (`eps = 1e-5`).
   - Exact `32×32` sparse window permutation (`38` `window_attention` layers bounded to their local `<= 1,024`-patch window + `12` `full_attention` layers across all `gh * gw` patches), 1-indexed 2D NeoX half-split RoPE (`freq = cat([outer(w_1idx, inv_freq), outer(h_1idx, inv_freq)])`, `theta = 10000.0`), 3-stage `128×128×32` `cp.async.cg` `HMMA.16816` GEMMs (`vit_ops.cu`), double-buffered Tensor-Core `vit_fa2_dh96` (`Dh = 96 = 6 × 16`, `0` padding waste), exact-erf GELU MLP (`1536 -> 8960 -> 1536`), inverse permutation, and `ln_post`.
   - Exact **channel-major `2×2` pixel shuffle** (`out[tok, c * 4 + s] = x[subpatch_s, c]` for `c in 0..1536`, `s in 0..4` → `[n_out, 6144]`), `vision_adapter` (`6144 -> 4096` GELU_erf `-> 4096` GELU_erf, biasless), `vision_projection` (`4096 -> 6656`, biasless), and weightless `perception_emb_norm` (`RMSNorm(6656, eps = 1e-5)`).
3. **Full `GlimmerCuda` multimodal prefill + `DFlash-2` speculative decoding + multi-image HTTP support:**
   - Wrap each image in `ModelDialect::Glimmer` with `<|image_start|>` (`200080`) before and `<|image_end|>` (`200081`) after, and assign token ID `200092` (`<|patch|>`) to every image feature token inside `GlimmerCuda::eval_logits_mm` and `GlimmerCuda::chat_stream_mm`.
   - Inject pre-normalized `perception_emb_norm` image features directly into target prefill (`h_0` before layer 0's `input_layernorm`, skipping `embed_tokens` + `embed_norm` on image rows while running standard `embed_norm(embed_tokens(tok))` on text rows), capturing all 5 `DFlash-2` post-layer taps `{1, 13, 25, 37, 49}` and priming `DFlash-2` with the full multimodal token ID sequence (`200080, 200092 × N_img, 200081, ...`) so **32-node `DFlash-2` tree speculation runs at full speed (`~95–130+ tok/s`) on multimodal prompts**.
   - Support multiple images per request (up to 32+ images within `--ctx`) across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone`.

### Non-Goals (Phase 1)
- Multi-frame video (`<|video|>` `200091` / container demuxing) is deferred (callers decided multi-image first); video weights (`patch_temporal = 2` layout) remain cleanly extensible.
- Vulkan / macOS Metal Glimmer vision shaders are untouched in this CUDA pass.

### Anti-Goals
- **Zero idle text regression:** Lazy vision loading must keep text-only `GlimmerCuda` startup time, memory footprint (`25.28 GiB` @ `32K`), and prefill/decode throughput unchanged when no image request is sent.
- **Zero register/stack spills & zero external libs:** `0` `ptxas` spills across all `.cu` kernels on `sm_121a`, `<= 48 KiB` unguarded static SMEM on `sm_86`, 3-arch `CUDA_ARCHS=sm_120a,sm_86,sm_121a` workspace compile clean, and zero `cuBLAS`/`NCCL`/`libcudart`.

---

## 3. Approaches Considered

1. **Approach A (Selected) — Extend `VisionEncoderCuda` + `vit_ops.cu` with `VisionArch::MuseGlimmer` (`Dh = 96` Tensor-Core FA2 + `32×32` window bounds + direct HF ModelOpt `MXFP8`/`NVFP4`/`BF16` & GGUF `mmproj` loader) + `GlimmerCuda` multimodal prefill:**
   - Reuses `vit_ops.cu`'s proven 3-stage XOR-swizzled `128×128×32` `HMMA.16816` GEMMs (`2 CTAs/SM`, fused bias + `gelu_erf`) and `serve`'s existing `CudaVisionSlot` lazy materialization + `EncodedImage` (`Vec<f32>` `[n_tokens * 6656]`) pipeline across all 5 HTTP surfaces, adding only `vit_fa2_dh96` (with `[seg_start, seg_end]` window bounds), `vit_glimmer_rope2d_f16`, `vit_glimmer_pixel_shuffle_f16`, `vit_rmsnorm_weightless_f16_to_f32`, HF safetensors vision dequantizer, and `GlimmerCuda::{eval_logits_mm, chat_stream_mm}`.
   - Works uniformly across `sm_86`, `sm_120a`, and `sm_121a` (`GB10`), requires `~1.55 GiB` `FP16` weights when materialized (`0 MiB` lazy), and runs 50-layer ViT encoding on Tensor Cores in single-digit to low-double-digit milliseconds.
2. **Approach B — Separate `NVFP4`/`MXFP8` quantized ViT engine specific to `sm_120+`:**
   - Saves ~`0.7 GiB` when vision is loaded (trivial on 128 GB GB10), but breaks `sm_86` (`RTX 3090`) and GGUF `F16` `mmproj` compatibility and duplicates all ViT LayerNorm/bias/GELU plumbing. Rejected.
3. **Approach C — Scalar / non-Tensor-Core ViT attention (as in TensorFold's `tf_mg_vis_attn`):**
   - Simpler kernel, ~`6–8×` slower on `1,024–16,384` patches (`4,096` image tokens = `16,384` raw `14×14` patches!). Rejected in favor of Tensor-Core `vit_fa2_dh96` with `32×32` window bounds.

---

## 4. Exact Architecture & Mathematical Specification

### 4.1 Checkpoint Discovery & Weight Dequantization (`crates/cuda/src/vision.rs` & `crates/serve/src/lib.rs`)
- **HF directory discovery:** When `serve` opens a Muse Glimmer HF directory (`is_glimmer_hf_dir(model)`) and `!no_mmproj`, inspect `<dir>/config.json` for `"vision_config"` (`"model_type": "muse_glimmer_vision"`). If present (and `mmproj_path` is not overriding it), register `CudaVisionSlot::Lazy { path: model.to_path_buf(), device_ordinal }` (`GET /v1/models` advertises `"vision": true`, `"input_modalities": ["text", "image"]`, `capabilities.image_input.supported = true`).
- **GGUF `mmproj` discovery:** Extend `VisionConfig::from_gguf` (`crates/model/src/vision.rs`) to recognize `clip.projector_type` / `clip.vision.projector_type` in `{"muse-glimmer-1.5", "muse-glimmer"}` (`use_ij_pos_encoding = (ptype == "muse-glimmer-1.5")`), reading GGUF `v.patch_embd.weight` (+ optional `v.patch_embd.weight.1` summed for still images), `v.position_embd.weight`, `v.pre_ln.{weight,bias}`, `v.post_ln.{weight,bias}`, `v.blk.{0..49}.*` (permuting GGUF's interleaved `attn_q`/`attn_k` rows `(2*k, 2*k+1) -> (k, k + 48)` back to NeoX half-split at load so one RoPE kernel serves both HF and GGUF!), `mm.0.weight`, `mm.2.weight`, and `mm.model.projection.weight` (or `mm.4.weight` — verify exact `llama.cpp` `_MM_MLP_MAP` names in `unslothai/llama.cpp` PR `#770`).
- **HF safetensors weight loader (`VisionEncoderCuda::open_glimmer_hf`):**
  - Supports `BF16` / `F16` / `F32`, ModelOpt **`MXFP8`** (`weight: F8_E4M3 [out, in]` + `weight_scale_inv: U8 [out, in/32]` UE8M0 scale `2^(e - 127)`), and ModelOpt **`W4A16_NVFP4`** (`weight: U8 [out, in/2]` packed E2M1 nibbles + `weight_scale: F8_E4M3 [out, in/16]` + `weight_scale_2: F32 [1]`, `val = e2m1(nib) * f8_e4m3(ws) * ws2`).
  - Fuses `[q_proj; k_proj; v_proj]` into a single `[3 * 1536, 1536] = [4608, 1536]` `FP16` QKV weight + `[4608]` bias per layer (`50` fewer kernel launches × `2` = `100` fewer GEMM launches per image!).
  - Folds `patch_embedding.weight` `[1536, 1176]` (`[1536, 2, 588]`) for still images into `W_patch_still[1536, 588] = slab0 + slab1` (`padded to K = 608 = 19 × 32` for `128×128×32` `vit_gemm_f16`).

### 4.2 Image Preprocessing & Grid Geometry (`preprocess_glimmer_image`)
1. Given `(orig_h, orig_w)`, `patch_size = 14`, `merge_size = 2`, `factor = 28`, `max_image_tokens = 4096` (overrideable via `LUNATIC_GLIMMER_MAX_IMAGE_TOKENS`, default `4096`, meaning up to `16,384` raw `14×14` patches):
   - Compute `(target_h, target_w) = smart_resize(orig_h, orig_w, factor = 28, max_tokens = max_image_tokens)` using the exact `_smart_resize` floor/ceil candidate search minimizing `|cand_h / cand_w - orig_h / orig_w|` subject to `cand_h >= 1, cand_w >= 1, cand_h * cand_w <= max_image_tokens`, returning `(best_h * 28, best_w * 28)`.
   - `gh = target_h / 14`, `gw = target_w / 14` (both even multiples of `merge_size = 2`), `n_patches = gh * gw <= 16,384`, `n_out_tokens = (gh / 2) * (gw / 2) <= 4,096`.
2. Resize RGB image to `(target_w, target_h)` with `FilterType::Lanczos3`, upload raw `RGB8` bytes (`target_h * target_w * 3` bytes) to GPU, and pack normalized `FP16` patches `[n_patches, 608]` on GPU:
   - For patch `p = gy * gw + gx`, channel `ch in 0..3`, `py in 0..14`, `px in 0..14`:
     `patch[p, (ch * 14 + py) * 14 + px] = f16((rgb / 255.0 - mean[ch]) / std[ch])` (`0.0` for `588..608`).

### 4.3 50-Layer Tensor-Core ViT Forward Pass (`vit_ops.cu` & `vision.rs`)
1. **Patch GEMM + Bilinear `32×32` `pos_emb` + `ln_pre` + `32×32` Window Permutation:**
   - `x = patches[n_patches, 608] @ W_patch_still^T[608, 1536]` (`vit_gemm_f16`).
   - Add exact bilinear-interpolated `position_embedding_table[32, 32, 1536]`:
     - `h_grid[r] = (r + 0.5) * (32.0 / gh) - 0.5`, `w_grid[c] = (c + 0.5) * (32.0 / gw) - 0.5` (swapping `(gh, gw)` only if `!use_ij_pos_encoding`).
     - Crucially, match `_get_pos_emb_layout` boundary zero-masking: out-of-bounds `floor < 0` or `ceil >= 32` terms have **weight `0`** (`h_floor_valid`, `h_ceil_valid`, `w_floor_valid`, `w_ceil_valid`), NOT clamped duplicate border weights!
   - Apply `ln_pre` (`eps = 1e-5`), then permute rows into `32×32` window-tile order `perm[0..n_patches]` (`wr in (0..gh).step_by(32)`, `wc in (0..gw).step_by(32)`, `r in wr..min(wr+32, gh)`, `c in wc..min(wc+32, gw)`), recording each window's `[seg_start, seg_end)` (`<= 1,024` patches/window).
2. **1-Indexed 2D NeoX Half-Split RoPE (`vit_glimmer_rope_qkv_f16`):**
   - `head_dim = 96`, `half_dim = 48`, `quarter_dim = 24`.
   - `inv_freq[j] = 1.0 / (10000.0 ^ (2*j / 48.0))` for `j in 0..24`.
   - For permuted row `p` with original raster index `orig = perm[p]`: `h_1idx = (orig / gw) + 1`, `w_1idx = (orig % gw) + 1`.
   - `freqs[0..24] = w_1idx * inv_freq[0..24]`, `freqs[24..48] = h_1idx * inv_freq[0..24]`.
   - Applied NeoX-style `(x[d], x[d + 48]) -> (x[d]*cos - x[d+48]*sin, x[d+48]*cos + x[d]*sin)` to `Q` and `K` while splitting fused `QKV[n_patches, 4608]` into `Q, K, V`.
3. **Tensor-Core `vit_fa2_dh96` (`38` Window Layers + `12` Full Layers):**
   - Double-buffered `cp.async.cg` `HMMA.16816.F32.F16` FlashAttention-2 with `Dh = 96` (`6 × 16`, exact), `scale = 1 / sqrt(96.0)`.
   - On `window_attention` layers (`layer_types[l] != "full_attention"`), each `64`-row query CTA reads `[min_seg_start, max_seg_end)` over its active rows and masks `k < row_seg_start || k >= row_seg_end` to `-INF` — restricting `K/V` tile sweeps to `~1,024` local patches instead of `16,384` (`~16×` faster sparse attention on high-res images!).
   - On `full_attention` layers (`l in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49}` — read dynamically from `config.vision_config.layer_types`!), queries attend across `[0, n_patches)`.
4. **Output Projection + Residual + `norm2` + Exact-Erf GELU MLP (`1536 -> 8960 -> 1536`):**
   - `proj` GEMM + `vit_bias_ls_res_ln_f16` (residual add + `norm2`), `fc1` GEMM (`1536 -> 8960` with fused `bias + gelu_erf` epilogue!), `fc2` GEMM (`8960 -> 1536`) + residual add.
5. **Unpermute + `ln_post` + Channel-Major `2×2` Pixel Shuffle + Adapter + Projection + `perception_emb_norm`:**
   - Unpermute via `inv_perm` back to raster `(gh, gw)` and apply `ln_post` (`eps = 1e-5`).
   - Channel-major `2×2` pixel shuffle `[gh * gw, 1536] -> [n_out_tokens, 6144]`:
     for output token `y = ty * (gw / 2) + tx` and channel `c in 0..1536`:
     `dst[y, c * 4 + 0..4] = [src[(2*ty)*gw + 2*tx, c], src[(2*ty)*gw + 2*tx + 1, c], src[(2*ty+1)*gw + 2*tx, c], src[(2*ty+1)*gw + 2*tx + 1, c]]`.
   - `vision_adapter.fc1` (`6144 -> 4096` + biasless `gelu_erf`) → `vision_adapter.fc2` (`4096 -> 4096` + biasless `gelu_erf`) → `vision_projection` (`4096 -> 6656`, biasless).
   - Weightless `FP32` `perception_emb_norm`: `out_f32[y, d] = x[y, d] * rsqrt(mean(x[y]^2) + 1e-5)` (`eps = text_config.rms_norm_eps = 1e-5`), copied back into `EncodedImage { n_tokens: n_out_tokens, n_embd: 6656, grid_h: gh / 2, grid_w: gw / 2, data: Vec<f32> }`.

### 4.4 `GlimmerCuda` Multimodal Prefill, Prefix Cache & `DFlash-2` Integration (`crates/cuda/src/glimmer.rs`)
- **Prompt assembly from `InputSegment`s:**
  - `ModelDialect::Glimmer` in `split_prompt_with_images_tokens` (`crates/serve/src/lib.rs`) appends `<|image_start|>` (`200080`) before each image and prepends `<|image_end|>` (`200081`) after each image.
  - Inside `GlimmerCuda`, flatten `segs: &[InputSegment]` into:
    1. A synthetic token sequence `flat_ids: Vec<u32>` where `InputSegment::Text(ids)` appends `ids` and `InputSegment::Image(img)` appends `img.n_tokens` copies of `GLIMMER_IMAGE_PATCH_TOKEN_ID` (`200092`, `<|patch|>`), plus a content-hashed `mm_digest` over image embedding slices so prefix-cache lookup (`PrefixSlot`) NEVER falsely collides two different images that happen to have the same `(gh, gw)` token count!
    2. For each prefill chunk `[c0..c0 + m)`:
       - First run normal `embed_tokens` + weightless `embed_norm` + `input_layernorm` (`gl_embed_unweighted_rmsnorm_prenorm_q8` / `_nvfp4`) over `flat_ids[c0..c0 + m]`.
       - If the chunk overlaps any `InputSegment::Image` span, upload those rows' pre-normalized `EncodedImage.data` (`[span_len, 6656]` `f32`) directly into `d_h[local_off..]` **and** recompute `d_norm` (+ `d_xq` / `NVFP4` prenorm activation if used) via `input_layernorm` on those rows (or overwrite `d_h` right after raw embed/norm and run `gl_rmsnorm_centered` -> `d_norm` for the chunk) so image embeddings are **never** double-normalized by `embed_norm`!
       - Run the unchanged 52-layer target chunk forward pass (recording all 5 `DFlash-2` post-layer taps `{1, 13, 25, 37, 49}`) and prime `DFlash-2` (`df.prefill_prompt(&flat_ids, ...)`), enabling **full 32-node `DFlash-2` tree speculative decoding (`T = 0` and `T > 0`) on multimodal requests**!

---

## 5. Verification Gates

1. **Zero-spill & 3-arch compile gate:** `0` `ptxas` spills across `vit_ops.cu`, `glimmer_ops.cu`, and all `.cu` files on `-arch=sm_121a`; `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` clean.
2. **Numerical CPU/Python reference oracle parity (`glimmer_vision_parity`):**
   - Synthetic end-to-end `MuseGlimmer` vision tower test (`MXFP8` + `W4A16_NVFP4` + `BF16` HF directory **and** `muse-glimmer-1.5` GGUF `mmproj`) comparing GPU `VisionEncoderCuda` output embeddings `[n_tokens, n_embd]` against an exact `FP32` Rust reference implementation of `_smart_resize`, `patch_temporal=2` patch embed, `use_ij_pos_encoding` zero-masked bilinear `pos_emb`, `32×32` window + full attention, 1-indexed 2D NeoX RoPE, channel-major `2×2` pixel shuffle, `vision_adapter`, `vision_projection`, and `perception_emb_norm` (`cosine_sim > 0.9999`, `max_abs < 5e-3`).
   - Verify prefix-cache image-content isolation: two different images of identical dimensions (`e.g. 224×224 -> 64` `<|patch|>` tokens) MUST NOT collide in `PrefixSlot`s, whereas sending a follow-up turn on the *same* image hits the prefix cache cleanly!
3. **Live `sparky1` (`GB10`) 30B Multimodal Verification & Benchmarks (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant`):**
   - Verify `GET /v1/models` reports `"vision": true`, `"input_modalities": ["text", "image"]`, and `0 MiB` extra startup memory before the first image request.
   - Generate deterministic test images (rendered text/receipt canary `"DGX SPARK · MUSE 47 · TOTAL $128.50"`, colored geometric shapes circle/square/triangle, multi-image comparison, and UI bounding-box layout) and verify:
     - Exact OCR, shape counting, multi-image comparison, and tool-calling across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decisions` + `/v1/systemone`.
     - `DFlash-2` 32-node tree speculative decoding parity vs `--no-draft` on multimodal image prompts (`100%` greedy token match or exact answer match + measured `ms/image` ViT encode latency & `tok/s` multimodal decode speed).
   - Confirm text-only `perf_glimmer` throughput is completely unaffected.
