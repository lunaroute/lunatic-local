//! Vulkan WMMA / XMX Cooperative Matrix Vision Encoder (`mmproj-F16.gguf` / `BF16` / `F32`)
//! supporting:
//! - `qwen3vl_merger` (Qwen4-35B-A3B, Qwen3.8-27B): 27-layer ViT (`1152`, 16H×72D, Vision 2D M-RoPE, 2×2 merger)
//! - `inkling2v` (Inkling-2-Mini): 23-layer ViT (`1024`, 16H×64D, CLS + LayerScale + 2D RoPE + 2×2 patch merge)

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use image::imageops::FilterType;
use image::GenericImageView;
#[cfg(feature = "vulkan")]
use kernels::qwen4::*;
#[cfg(feature = "vulkan")]
use kernels::vision::*;
use quant::{dequant_row, Canonical};
#[cfg(feature = "vulkan")]
use std::path::Path;
#[cfg(feature = "vulkan")]
use vk::{Buf, Gpu, Item, Pipe};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionArch {
    Qwen3Vl,
    Inkling2v,
    MuseGlimmer,
}

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub arch: VisionArch,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_ff: usize,
    pub n_ff_pad: usize, // padded up to multiple of 32 for qwen4_mm BK=32
    pub proj_dim: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub n_merge: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub use_erf: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub max_pixels: usize,
    pub min_pixels: usize,
    pub pos_emb_h: usize,
    pub pos_emb_w: usize,
    pub use_ij_pos_encoding: bool,
    pub adapter_dim: usize,
    pub text_rms_eps: f32,
    pub max_image_tokens: usize,
    pub is_full_layer: Vec<bool>,
}

pub fn default_glimmer_max_image_tokens() -> usize {
    std::env::var("LUNATIC_GLIMMER_MAX_IMAGE_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4096)
}

impl VisionConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let ptype = g
            .meta
            .get_str("clip.projector_type")
            .or_else(|| g.meta.get_str("clip.vision.projector_type"))
            .context("mmproj missing clip.projector_type")?;
        let (arch, default_use_ij) = match ptype {
            // Qwen2.5-VL ("qwen2.5vl_merger") is NOT accepted: its projector has no
            // v.position_embd.weight, weight-only ln1/ln2/post_ln, split attn q/k/v and a SwiGLU
            // FFN, none of which VisionEncoder::open reads; aliasing it to Qwen3Vl fails mid-load.
            "qwen3vl_merger" => (VisionArch::Qwen3Vl, true),
            "inkling2v" => (VisionArch::Inkling2v, true),
            "muse-glimmer-1.5" => (VisionArch::MuseGlimmer, true),
            "muse-glimmer" => (VisionArch::MuseGlimmer, false),
            other => bail!("unsupported mmproj projector_type: {other}"),
        };
        let n_layer = g.meta.get_u32("clip.vision.block_count").context("missing block_count")? as usize;
        let n_embd = g.meta.get_u32("clip.vision.embedding_length").context("missing embedding_length")? as usize;
        let n_head = g.meta.get_u32("clip.vision.attention.head_count").context("missing head_count")? as usize;
        // Upstream's head-geometry check subsumes the zero-head rejection: `d_head = n_embd / n_head`
        // would truncate to a wrong head dim (or divide by zero) for a non-dividing `n_head`.
        anyhow::ensure!(
            n_head > 0 && n_embd % n_head == 0,
            "invalid vision head geometry: head_count {n_head} for embedding_length {e}",
            e = n_embd
        );
        let d_head = n_embd / n_head;
        let n_ff = g.meta.get_u32("clip.vision.feed_forward_length").context("missing feed_forward_length")? as usize;
        let n_ff_pad = n_ff.next_multiple_of(32);
        let proj_dim = if let Some(p) = g.meta.get_u32("clip.vision.projection_dim") {
            p as usize
        } else if arch == VisionArch::MuseGlimmer {
            let proj_name = if has_tensor(g, "mm.1.weight") {
                "mm.2.weight"
            } else if has_tensor(g, "mm.model.projection.weight") {
                "mm.model.projection.weight"
            } else {
                "mm.4.weight"
            };
            tensor_by_name(g, proj_name)
                .ok()
                .and_then(|t| t.dims.get(1).copied())
                .context("missing projection_dim")? as usize
        } else {
            bail!("missing projection_dim");
        };
        let patch_size = g.meta.get_u32("clip.vision.patch_size").context("missing patch_size")? as usize;
        if patch_size == 0 {
            bail!("clip.vision.patch_size is 0");
        }
        let image_size = g.meta.get_u32("clip.vision.image_size").unwrap_or(768) as usize;
        let n_merge = g.meta.get_u32("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        if n_merge == 0 {
            bail!("clip.vision.spatial_merge_size is 0");
        }
        let default_eps = if arch == VisionArch::MuseGlimmer { 1e-5 } else { 1e-6 };
        let eps = g.meta.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(default_eps);
        let mean_v = g.meta.get_f32_array("clip.vision.image_mean").unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let std_v = g.meta.get_f32_array("clip.vision.image_std").unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        if mean_v.len() < 3 {
            bail!("clip.vision.image_mean needs 3 f32 channels, got {}", mean_v.len());
        }
        if std_v.len() < 3 {
            bail!("clip.vision.image_std needs 3 f32 channels, got {}", std_v.len());
        }
        if std_v[..3].iter().any(|&s| s == 0.0) {
            bail!("clip.vision.image_std has a zero channel: {std_v:?}");
        }
        let image_mean = [mean_v[0], mean_v[1], mean_v[2]];
        let image_std = [std_v[0], std_v[1], std_v[2]];
        let use_erf = matches!(arch, VisionArch::Inkling2v | VisionArch::MuseGlimmer);

        let inferred_pos_side = g
            .tensors
            .iter()
            .find(|t| t.name == "v.position_embd.weight")
            .and_then(|t| {
                if n_embd == 0 {
                    return None;
                }
                let n = tensor_numel(t);
                if n % n_embd != 0 {
                    return None;
                }
                let toks = n / n_embd;
                let s = (toks as f64).sqrt().round() as usize;
                (s > 0 && s * s == toks).then_some(s)
            })
            .unwrap_or(32);
        let pos_emb_h = g
            .meta
            .get_u32("clip.vision.pos_emb_height")
            .map(|v| v as usize)
            .unwrap_or(inferred_pos_side);
        let pos_emb_w = g
            .meta
            .get_u32("clip.vision.pos_emb_width")
            .map(|v| v as usize)
            .unwrap_or(inferred_pos_side);
        let use_ij_pos_encoding = g
            .meta
            .get_bool("clip.vision.use_ij_pos_encoding")
            .unwrap_or(default_use_ij);
        let adapter_dim = if arch == VisionArch::MuseGlimmer {
            g.tensors
                .iter()
                .find(|t| t.name == "mm.0.weight")
                .and_then(|t| t.dims.get(1).copied().map(|v| v as usize))
                .or_else(|| g.meta.get_u32("clip.vision.projector_hidden_size").map(|v| v as usize))
                .unwrap_or(4096)
        } else {
            n_embd * n_merge * n_merge
        };
        let text_rms_eps = g.meta.get_f32("clip.vision.text_rms_norm_epsilon").unwrap_or(1e-5);
        let max_image_tokens = if arch == VisionArch::MuseGlimmer {
            default_glimmer_max_image_tokens()
        } else {
            0
        };
        let is_full_layer = if arch == VisionArch::MuseGlimmer {
            g.meta
                .get_bool_array("clip.vision.is_full_layer")
                .filter(|v| v.len() == n_layer)
                .unwrap_or_else(|| (0..n_layer).map(|l| (l + 1) % 4 == 0 || l + 1 == n_layer).collect())
        } else {
            Vec::new()
        };
        let factor = patch_size * n_merge;
        // Keep max_pos <= 2305 (768x768 for patch=16 -> 2304 patches = 576 tokens; 640x640..960x960 for patch=20!)
        let max_pixels = match arch {
            VisionArch::Qwen3Vl => 768 * 768,
            VisionArch::Inkling2v => 920 * 920,
            VisionArch::MuseGlimmer => max_image_tokens.saturating_mul(factor * factor),
        };
        let min_pixels = match arch {
            VisionArch::Qwen3Vl => 64 * 64,
            VisionArch::Inkling2v => 40 * 40,
            VisionArch::MuseGlimmer => factor * factor,
        };
        Ok(Self {
            arch,
            n_layer,
            n_embd,
            n_head,
            d_head,
            n_ff,
            n_ff_pad,
            proj_dim,
            patch_size,
            image_size,
            n_merge,
            eps,
            rope_base: g.meta.get_f32("clip.vision.rope.freq_base").unwrap_or(10_000.0),
            use_erf,
            image_mean,
            image_std,
            max_pixels,
            min_pixels,
            pos_emb_h,
            pos_emb_w,
            use_ij_pos_encoding,
            adapter_dim,
            text_rms_eps,
            max_image_tokens,
            is_full_layer,
        })
    }

    /// Validate that `g` satisfies every tensor-presence and shape contract `VisionEncoder::open`
    /// relies on, using GGUF metadata only (no weight reads, no GPU work). Lazy registration calls
    /// this before advertising `vision: true` so an unopenable projector is rejected up front
    /// while keeping the intentional 0 MB UMA residency until the first image request.
    pub fn validate_contract(&self, g: &Gguf) -> Result<()> {
        if self.n_layer == 0 {
            bail!("clip.vision.block_count is 0");
        }
        let e = self.n_embd;
        if e == 0 {
            bail!("clip.vision.embedding_length is 0");
        }
        if self.d_head == 0 {
            bail!(
                "clip.vision.attention head_count {} leaves zero head dim for embedding_length {e}",
                self.n_head
            );
        }
        if self.arch == VisionArch::MuseGlimmer {
            if self.d_head != 96 {
                bail!("unsupported MuseGlimmer vision head_dim {} (expected 96)", self.d_head);
            }
            if self.adapter_dim == 0 {
                bail!("MuseGlimmer adapter_dim is 0");
            }
        } else if self.d_head > 80 || self.d_head % 4 != 0 {
            bail!(
                "unsupported vision head_dim {} (expected 4..=80 and multiple of 4)",
                self.d_head
            );
        }
        if self.n_ff == 0 {
            bail!("clip.vision.feed_forward_length is 0");
        }
        if self.proj_dim == 0 {
            bail!("clip.vision.projection_dim is 0");
        }
        let k_patch = 3 * self.patch_size * self.patch_size;
        let m_dim = e * self.n_merge * self.n_merge;
        let ff = self.n_ff;

        // Patch conv (`patch_embd.weight`, with optional temporal `.1` summed in) and biases.
        require_numel(g, "v.patch_embd.weight", e * k_patch)?;
        require_optional_numel(g, "v.patch_embd.weight.1", e * k_patch)?;
        require_optional_numel(g, "v.patch_embd.bias", e)?;

        // Learned position grid: `open` splits it by `n_embd` and requires a square token count.
        let pos = tensor_by_name(g, "v.position_embd.weight")?;
        check_tensor_type("v.position_embd.weight", pos)?;
        let pos_n = tensor_numel(pos);
        if pos_n % e != 0 {
            bail!("v.position_embd.weight length {pos_n} is not a multiple of n_embd {e}");
        }
        let pos_tokens = pos_n / e;
        let pos_side = (pos_tokens as f64).sqrt().round() as usize;
        if pos_tokens == 0 || pos_side == 0 || pos_side * pos_side != pos_tokens {
            bail!("non-square v.position_embd.weight: {pos_tokens} tokens");
        }
        require_optional_numel(g, "v.class_embd", e)?;
        require_optional_numel(g, "v.class_position_embd.weight", e)?;

        if self.arch == VisionArch::MuseGlimmer || has_tensor(g, "v.pre_ln.weight") {
            require_numel(g, "v.pre_ln.weight", e)?;
            require_numel(g, "v.pre_ln.bias", e)?;
        }

        for il in 0..self.n_layer {
            let pfx = |s: &str| format!("v.blk.{il}.{s}");
            require_numel(g, &pfx("ln1.weight"), e)?;
            require_numel(g, &pfx("ln1.bias"), e)?;
            require_numel(g, &pfx("ln2.weight"), e)?;
            require_numel(g, &pfx("ln2.bias"), e)?;
            if self.arch == VisionArch::Qwen3Vl || has_tensor(g, &pfx("attn_qkv.weight")) {
                require_matrix(g, &pfx("attn_qkv.weight"), e, 3 * e)?;
                require_numel(g, &pfx("attn_qkv.bias"), 3 * e)?;
            } else {
                for w in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    require_matrix(g, &pfx(w), e, e)?;
                }
                for b in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                    require_numel(g, &pfx(b), e)?;
                }
            }
            require_matrix(g, &pfx("attn_out.weight"), e, e)?;
            require_numel(g, &pfx("attn_out.bias"), e)?;
            require_optional_numel(g, &pfx("ls1.weight"), e)?;
            require_matrix(g, &pfx("ffn_up.weight"), e, ff)?;
            require_numel(g, &pfx("ffn_up.bias"), ff)?;
            require_matrix(g, &pfx("ffn_down.weight"), ff, e)?;
            require_numel(g, &pfx("ffn_down.bias"), e)?;
            require_optional_numel(g, &pfx("ls2.weight"), e)?;
        }

        if matches!(self.arch, VisionArch::Qwen3Vl | VisionArch::MuseGlimmer) || has_tensor(g, "v.post_ln.weight") {
            require_numel(g, "v.post_ln.weight", e)?;
            require_numel(g, "v.post_ln.bias", e)?;
        }

        match self.arch {
            VisionArch::Qwen3Vl => {
                require_matrix(g, "mm.0.weight", m_dim, m_dim)?;
                require_numel(g, "mm.0.bias", m_dim)?;
                require_matrix(g, "mm.2.weight", m_dim, self.proj_dim)?;
                require_optional_numel(g, "mm.2.bias", self.proj_dim)?;
            }
            VisionArch::Inkling2v => {
                require_matrix(g, "mm.1.weight", m_dim, m_dim)?;
                require_matrix(g, "mm.2.weight", m_dim, self.proj_dim)?;
            }
            VisionArch::MuseGlimmer => {
                require_matrix(g, "mm.0.weight", m_dim, self.adapter_dim)?;
                require_optional_numel(g, "mm.0.bias", self.adapter_dim)?;
                if has_tensor(g, "mm.1.weight") {
                    require_matrix(g, "mm.1.weight", self.adapter_dim, self.adapter_dim)?;
                    require_optional_numel(g, "mm.1.bias", self.adapter_dim)?;
                    require_matrix(g, "mm.2.weight", self.adapter_dim, self.proj_dim)?;
                    require_optional_numel(g, "mm.2.bias", self.proj_dim)?;
                } else {
                    require_matrix(g, "mm.2.weight", self.adapter_dim, self.adapter_dim)?;
                    require_optional_numel(g, "mm.2.bias", self.adapter_dim)?;
                    let proj_name = if has_tensor(g, "mm.model.projection.weight") {
                        "mm.model.projection.weight"
                    } else {
                        "mm.4.weight"
                    };
                    require_matrix(g, proj_name, self.adapter_dim, self.proj_dim)?;
                }
            }
        }
        Ok(())
    }
}

fn tensor_by_name<'a>(g: &'a Gguf, name: &str) -> Result<&'a gguf::TensorInfo> {
    g.tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("mmproj missing {name}"))
}

fn tensor_numel(t: &gguf::TensorInfo) -> usize {
    t.dims.iter().product::<u64>() as usize
}

fn check_tensor_type(name: &str, t: &gguf::TensorInfo) -> Result<()> {
    let ty = t.ty.with_context(|| format!("mmproj {name} unknown ggml type {}", t.ty_raw))?;
    if Canonical::from_ggml(ty).is_none() {
        bail!("mmproj {name} has unmapped ggml type {}", t.ty_raw);
    }
    Ok(())
}

fn require_numel(g: &Gguf, name: &str, expected: usize) -> Result<()> {
    let t = tensor_by_name(g, name)?;
    check_tensor_type(name, t)?;
    let got = tensor_numel(t);
    if got != expected {
        bail!("mmproj {name} has {got} element(s), expected {expected}");
    }
    Ok(())
}

fn require_optional_numel(g: &Gguf, name: &str, expected: usize) -> Result<()> {
    if has_tensor(g, name) {
        require_numel(g, name, expected)?;
    }
    Ok(())
}

fn require_matrix(g: &Gguf, name: &str, k: usize, rows: usize) -> Result<()> {
    let t = tensor_by_name(g, name)?;
    check_tensor_type(name, t)?;
    let got_k = t.dims.first().copied().unwrap_or(0) as usize;
    let got_rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    if got_k != k || got_rows != rows || tensor_numel(t) != k * rows {
        bail!("mmproj {name} dims {:?} do not match expected [{k}, {rows}]", t.dims);
    }
    Ok(())
}

/// Output of `VisionEncoder::encode_image_bytes`: projected LLM-ready vision embeddings.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Row-major `[n_tokens, proj_dim]` f32 embeddings ready for direct LLM injection.
    pub embds: Vec<f32>,
    /// Merged spatial grid width (`width / (patch_size * n_merge)`).
    pub nx: usize,
    /// Merged spatial grid height (`height / (patch_size * n_merge)`).
    pub ny: usize,
    /// Number of LLM vision tokens (`nx * ny`).
    pub n_tokens: usize,
    /// True for Qwen3VL (uses 3D M-RoPE), false for Inkling2v (1D RoPE, bypasses `token_embd_norm`).
    pub is_mrope: bool,
    /// Elapsed GPU + preprocessing wall time in milliseconds.
    pub encode_ms: f64,
}

/// Ordered multimodal prompt segment passed to `eval_logits_mm` / `generate_stream_mm`.
pub enum InputSegment<'a> {
    Text(&'a [u32]),
    Image(&'a EncodedImage),
}

pub fn read_f32_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("mmproj missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

pub fn has_tensor(g: &Gguf, name: &str) -> bool {
    g.tensors.iter().any(|t| t.name == name)
}

/// Exact `MuseGlimmerImageProcessor._smart_resize(height, width, factor, max_tokens)`:
/// finds `(cand_h, cand_w)` in `factor = patch_size * merge_size` grid units minimizing
/// `|cand_h / cand_w - height / width|` subject to `cand_h >= 1, cand_w >= 1, cand_h * cand_w <= max_tokens`,
/// returning `(cand_h * factor, cand_w * factor)` in pixels.
pub fn glimmer_smart_resize(
    height: u32,
    width: u32,
    patch_size: usize,
    merge_size: usize,
    max_tokens: usize,
) -> (u32, u32) {
    let factor = (patch_size.max(1)) * (merge_size.max(1));
    let max_tok = max_tokens.max(1);
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let orig_ar = h / w;

    let mut gh_f = h / factor as f64;
    let mut gw_f = w / factor as f64;
    if gh_f * gw_f > max_tok as f64 {
        let scale = (max_tok as f64 / (gh_f * gw_f)).sqrt();
        gh_f *= scale;
        gw_f *= scale;
    }

    let hf0 = (gh_f.floor() as usize).clamp(1, max_tok);
    let hf1 = (gh_f.ceil() as usize).clamp(1, max_tok);
    let wf0 = (gw_f.floor() as usize).clamp(1, max_tok);
    let wf1 = (gw_f.ceil() as usize).clamp(1, max_tok);
    let h_cands = [hf0, hf1, (max_tok / wf0).max(1), 1];
    let w_cands = [wf0, wf1, (max_tok / hf0).max(1), 1];

    let mut best = (1usize, 1usize);
    let mut best_diff = f64::INFINITY;
    for &ch in &h_cands {
        for &cw in &w_cands {
            if ch == 0 || cw == 0 || ch.saturating_mul(cw) > max_tok {
                continue;
            }
            let diff = ((ch as f64 / cw as f64) - orig_ar).abs();
            if diff + 1e-12 < best_diff || ((diff - best_diff).abs() <= 1e-12 && ch * cw > best.0 * best.1) {
                best_diff = diff;
                best = (ch, cw);
            }
        }
    }
    ((best.0 * factor) as u32, (best.1 * factor) as u32)
}

/// Decode image bytes and Lanczos3-resize to `glimmer_smart_resize` target dimensions, returning
/// `(rgb8_bytes, gh, gw)` where `(gh, gw)` are in `patch_size` units (`target_h / patch_size`, `target_w / patch_size`).
pub fn preprocess_glimmer_image_rgb8(
    bytes: &[u8],
    patch_size: usize,
    merge_size: usize,
    max_tokens: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    anyhow::ensure!(patch_size > 0 && merge_size > 0 && max_tokens > 0, "invalid MuseGlimmer resize params");
    let img = image::load_from_memory(bytes).context("decode image bytes")?;
    let (orig_w, orig_h) = img.dimensions();
    let (target_h, target_w) = glimmer_smart_resize(orig_h, orig_w, patch_size, merge_size, max_tokens);
    let resized = if target_w == orig_w && target_h == orig_h {
        img.to_rgb8()
    } else {
        img.resize_exact(target_w, target_h, FilterType::Lanczos3).to_rgb8()
    };
    let gh = target_h as usize / patch_size;
    let gw = target_w as usize / patch_size;
    Ok((resized.into_raw(), gh, gw))
}

/// Shared CPU image decoding + architecture-exact resize returning raw RGB8 bytes `(rw, rh, pw, ph, rgb8)`
/// (where `rw <= pw, rh <= ph`; for `Qwen3Vl` and `MuseGlimmer`, `rw == pw` and `rh == ph`; for `Inkling2v`,
/// pixels outside `(rw, rh)` are padded with `-1.0` before normalization on GPU).
pub fn preprocess_image_rgb8(cfg: &VisionConfig, bytes: &[u8]) -> Result<(usize, usize, usize, usize, Vec<u8>)> {
    if cfg.arch == VisionArch::MuseGlimmer {
        let (rgb, gh, gw) = preprocess_glimmer_image_rgb8(
            bytes,
            cfg.patch_size,
            cfg.n_merge,
            cfg.max_image_tokens.max(1),
        )?;
        let pw = gw * cfg.patch_size;
        let ph = gh * cfg.patch_size;
        return Ok((pw, ph, pw, ph, rgb));
    }
    let img = image::load_from_memory(bytes).context("decode image bytes")?;
    let (orig_w, orig_h) = img.dimensions();
    let (orig_w, orig_h) = (orig_w as usize, orig_h as usize);
    let factor = cfg.patch_size * cfg.n_merge;
    match cfg.arch {
        VisionArch::Qwen3Vl => {
            let (h, w) = (orig_h as f64, orig_w as f64);
            let f = factor as f64;
            let mut h_bar = ((h / f).round() as usize).max(1) * factor;
            let mut w_bar = ((w / f).round() as usize).max(1) * factor;
            if h_bar * w_bar > cfg.max_pixels {
                let beta = (h * w / cfg.max_pixels as f64).sqrt();
                h_bar = ((h / beta / f).floor() as usize).max(1) * factor;
                w_bar = ((w / beta / f).floor() as usize).max(1) * factor;
            } else if h_bar * w_bar < cfg.min_pixels {
                let beta = (cfg.min_pixels as f64 / (h * w)).sqrt();
                h_bar = ((h * beta / f).ceil() as usize).max(1) * factor;
                w_bar = ((w * beta / f).ceil() as usize).max(1) * factor;
            }
            let resized = if w_bar == orig_w && h_bar == orig_h {
                img.to_rgb8()
            } else {
                img.resize_exact(w_bar as u32, h_bar as u32, FilterType::CatmullRom).to_rgb8()
            };
            Ok((w_bar, h_bar, w_bar, h_bar, resized.into_raw()))
        }
        VisionArch::Inkling2v => {
            let align_up = |v: usize| v.div_ceil(factor) * factor;
            let shrink = align_up(orig_w).saturating_mul(align_up(orig_h)) > cfg.max_pixels;
            let max_units = (cfg.max_pixels / (factor * factor)).max(1);
            let (rw, rh, pw, ph) = if shrink {
                let scale = (cfg.max_pixels as f64 / (orig_w as f64 * orig_h as f64)).sqrt();
                let nw = ((orig_w as f64 * scale).floor() as usize).max(factor);
                let nh = ((orig_h as f64 * scale).floor() as usize).max(factor);
                let (up_w, up_h) = (align_up(nw), align_up(nh));
                if up_w.saturating_mul(up_h) <= cfg.max_pixels {
                    (nw, nh, up_w, up_h)
                } else {
                    let mut uw = (nw / factor).max(1).min(max_units);
                    let mut uh = (nh / factor).max(1).min(max_units);
                    if uw.saturating_mul(uh) > max_units {
                        if uw >= uh {
                            uw = (max_units / uh).max(1);
                        } else {
                            uh = (max_units / uw).max(1);
                        }
                    }
                    let (pw, ph) = (uw * factor, uh * factor);
                    (pw, ph, pw, ph)
                }
            } else {
                (orig_w, orig_h, align_up(orig_w), align_up(orig_h))
            };
            let rgb = if rw == orig_w && rh == orig_h {
                img.to_rgb8()
            } else {
                img.resize_exact(rw as u32, rh as u32, FilterType::CatmullRom).to_rgb8()
            };
            Ok((rw, rh, pw, ph, rgb.into_raw()))
        }
        VisionArch::MuseGlimmer => unreachable!("handled above"),
    }
}

/// Shared CPU image decoding + architecture-exact resize/normalization (`Qwen3Vl` or `Inkling2v`).
pub fn preprocess_image_bytes(cfg: &VisionConfig, bytes: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    let img = image::load_from_memory(bytes).context("decode image bytes")?;
    let (orig_w, orig_h) = img.dimensions();
    Ok(preprocess_dynamic_image(cfg, &img, orig_w as usize, orig_h as usize))
}

pub fn preprocess_dynamic_image(
    cfg: &VisionConfig,
    img: &image::DynamicImage,
    orig_w: usize,
    orig_h: usize,
) -> (usize, usize, Vec<f32>) {
    let factor = cfg.patch_size * cfg.n_merge;
    match cfg.arch {
        VisionArch::Qwen3Vl => {
            let (h, w) = (orig_h as f64, orig_w as f64);
            let f = factor as f64;
            let mut h_bar = ((h / f).round() as usize).max(1) * factor;
            let mut w_bar = ((w / f).round() as usize).max(1) * factor;
            if h_bar * w_bar > cfg.max_pixels {
                let beta = (h * w / cfg.max_pixels as f64).sqrt();
                h_bar = ((h / beta / f).floor() as usize).max(1) * factor;
                w_bar = ((w / beta / f).floor() as usize).max(1) * factor;
            } else if h_bar * w_bar < cfg.min_pixels {
                let beta = (cfg.min_pixels as f64 / (h * w)).sqrt();
                h_bar = ((h * beta / f).ceil() as usize).max(1) * factor;
                w_bar = ((w * beta / f).ceil() as usize).max(1) * factor;
            }
            let resized = img.resize_exact(w_bar as u32, h_bar as u32, FilterType::CatmullRom).to_rgb8();
            let mut out = vec![0.0f32; w_bar * h_bar * 3];
            let inv_std = [1.0 / (255.0 * cfg.image_std[0]), 1.0 / (255.0 * cfg.image_std[1]), 1.0 / (255.0 * cfg.image_std[2])];
            let bias = [-cfg.image_mean[0] / cfg.image_std[0], -cfg.image_mean[1] / cfg.image_std[1], -cfg.image_mean[2] / cfg.image_std[2]];
            for (dst, px) in out.chunks_exact_mut(3).zip(resized.pixels()) {
                dst[0] = (px[0] as f32).mul_add(inv_std[0], bias[0]);
                dst[1] = (px[1] as f32).mul_add(inv_std[1], bias[1]);
                dst[2] = (px[2] as f32).mul_add(inv_std[2], bias[2]);
            }
            (w_bar, h_bar, out)
        }
        VisionArch::Inkling2v => {
            let align_up = |v: usize| v.div_ceil(factor) * factor;
            let shrink = align_up(orig_w).saturating_mul(align_up(orig_h)) > cfg.max_pixels;
            let max_units = (cfg.max_pixels / (factor * factor)).max(1);
            let (rw, rh, pw, ph) = if shrink {
                let scale = (cfg.max_pixels as f64 / (orig_w as f64 * orig_h as f64)).sqrt();
                let nw = ((orig_w as f64 * scale).floor() as usize).max(factor);
                let nh = ((orig_h as f64 * scale).floor() as usize).max(factor);
                let (up_w, up_h) = (align_up(nw), align_up(nh));
                if up_w.saturating_mul(up_h) <= cfg.max_pixels {
                    (nw, nh, up_w, up_h)
                } else {
                    let mut uw = (nw / factor).max(1).min(max_units);
                    let mut uh = (nh / factor).max(1).min(max_units);
                    if uw.saturating_mul(uh) > max_units {
                        if uw >= uh {
                            uw = (max_units / uh).max(1);
                        } else {
                            uh = (max_units / uw).max(1);
                        }
                    }
                    let (pw, ph) = (uw * factor, uh * factor);
                    (pw, ph, pw, ph)
                }
            } else {
                (orig_w, orig_h, align_up(orig_w), align_up(orig_h))
            };
            let rgb = if rw == orig_w && rh == orig_h {
                img.to_rgb8()
            } else {
                img.resize_exact(rw as u32, rh as u32, FilterType::CatmullRom).to_rgb8()
            };
            let mut out = vec![-1.0f32; pw * ph * 3];
            for y in 0..rh {
                for x in 0..rw {
                    let p = rgb.get_pixel(x as u32, y as u32);
                    let off = (y * pw + x) * 3;
                    out[off] = p[0] as f32;
                    out[off + 1] = p[1] as f32;
                    out[off + 2] = p[2] as f32;
                }
            }
            for px in out.chunks_exact_mut(3) {
                for c in 0..3 {
                    px[c] = (px[c] - cfg.image_mean[c] * 255.0) / (cfg.image_std[c] * 255.0);
                }
            }
            (pw, ph, out)
        }
        VisionArch::MuseGlimmer => {
            let (target_h, target_w) = glimmer_smart_resize(
                orig_h as u32,
                orig_w as u32,
                cfg.patch_size,
                cfg.n_merge,
                cfg.max_image_tokens.max(1),
            );
            let (w_bar, h_bar) = (target_w as usize, target_h as usize);
            let resized = if target_w == orig_w as u32 && target_h == orig_h as u32 {
                img.to_rgb8()
            } else {
                img.resize_exact(target_w, target_h, FilterType::Lanczos3).to_rgb8()
            };
            let mut out = vec![0.0f32; w_bar * h_bar * 3];
            let inv_std = [
                1.0 / (255.0 * cfg.image_std[0]),
                1.0 / (255.0 * cfg.image_std[1]),
                1.0 / (255.0 * cfg.image_std[2]),
            ];
            let bias = [
                -cfg.image_mean[0] / cfg.image_std[0],
                -cfg.image_mean[1] / cfg.image_std[1],
                -cfg.image_mean[2] / cfg.image_std[2],
            ];
            for (dst, px) in out.chunks_exact_mut(3).zip(resized.pixels()) {
                dst[0] = (px[0] as f32).mul_add(inv_std[0], bias[0]);
                dst[1] = (px[1] as f32).mul_add(inv_std[1], bias[1]);
                dst[2] = (px[2] as f32).mul_add(inv_std[2], bias[2]);
            }
            (w_bar, h_bar, out)
        }
    }
}

pub fn interp_pos_embd(
    pos_embd: &[f32],
    pos_side: usize,
    e: usize,
    nx_p: usize,
    ny_p: usize,
    align_corners: bool,
) -> Vec<f32> {
    if nx_p == pos_side && ny_p == pos_side {
        return pos_embd.to_vec();
    }
    let side = pos_side;
    let mut out = vec![0.0f32; nx_p * ny_p * e];
    for y in 0..ny_p {
        let fy = if align_corners {
            if ny_p > 1 { y as f32 * (side - 1) as f32 / (ny_p - 1) as f32 } else { 0.0 }
        } else {
            ((y as f32 + 0.5) * side as f32 / ny_p as f32 - 0.5).clamp(0.0, (side - 1) as f32)
        };
        let y0 = (fy.floor() as usize).min(side - 1);
        let y1 = (y0 + 1).min(side - 1);
        let wy = fy - y0 as f32;
        for x in 0..nx_p {
            let fx = if align_corners {
                if nx_p > 1 { x as f32 * (side - 1) as f32 / (nx_p - 1) as f32 } else { 0.0 }
            } else {
                ((x as f32 + 0.5) * side as f32 / nx_p as f32 - 0.5).clamp(0.0, (side - 1) as f32)
            };
            let x0 = (fx.floor() as usize).min(side - 1);
            let x1 = (x0 + 1).min(side - 1);
            let wx = fx - x0 as f32;
            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;
            let r00 = &pos_embd[(y0 * side + x0) * e..(y0 * side + x0 + 1) * e];
            let r01 = &pos_embd[(y0 * side + x1) * e..(y0 * side + x1 + 1) * e];
            let r10 = &pos_embd[(y1 * side + x0) * e..(y1 * side + x0 + 1) * e];
            let r11 = &pos_embd[(y1 * side + x1) * e..(y1 * side + x1 + 1) * e];
            let dst = &mut out[(y * nx_p + x) * e..(y * nx_p + x + 1) * e];
            for i in 0..e {
                dst[i] = w00 * r00[i] + w01 * r01[i] + w10 * r10[i] + w11 * r11[i];
            }
        }
    }
    out
}

/// Pack F16 patches + interpolated position embeddings + 2D RoPE coords (`(y,x)` for Qwen3VL, `(x+1,y+1)` for Inkling2v).
#[allow(clippy::too_many_arguments)]
pub fn pack_patches_and_pos(
    cfg: &VisionConfig,
    pos_embd: &[f32],
    pos_side: usize,
    cls_embd: Option<&[f32]>,
    k_patch_pad: usize,
    rgb: &[f32],
    img_w: usize,
    nx_p: usize,
    ny_p: usize,
) -> (Vec<u16>, Vec<f32>, Vec<u32>) {
    let e = cfg.n_embd;
    let ps = cfg.patch_size;
    let p_area = ps * ps;
    let kp = k_patch_pad;
    let align_corners = cfg.arch == VisionArch::Qwen3Vl;
    let pos_grid = interp_pos_embd(pos_embd, pos_side, e, nx_p, ny_p, align_corners);
    let pack_one = |yp: usize, xp: usize, dst: &mut [u16]| {
        for py in 0..ps {
            let row_off = (yp * ps + py) * img_w + xp * ps;
            for px in 0..ps {
                let src = (row_off + px) * 3;
                let cell = py * ps + px;
                dst[cell] = half::f16::from_f32(rgb[src]).to_bits();
                dst[p_area + cell] = half::f16::from_f32(rgb[src + 1]).to_bits();
                dst[2 * p_area + cell] = half::f16::from_f32(rgb[src + 2]).to_bits();
            }
        }
    };

    match cfg.arch {
        VisionArch::Qwen3Vl => {
            let m = cfg.n_merge;
            let pw = nx_p / m;
            let ph = ny_p / m;
            let n_pos = nx_p * ny_p;
            let mut patches_f16 = vec![0u16; n_pos * kp];
            let mut pos_init = vec![0.0f32; n_pos * e];
            let mut pos_yx = Vec::with_capacity(n_pos * 2);
            let mut idx = 0usize;
            for ty in 0..ph {
                for tx in 0..pw {
                    for dy in 0..m {
                        for dx in 0..m {
                            let y = ty * m + dy;
                            let x = tx * m + dx;
                            pack_one(y, x, &mut patches_f16[idx * kp..(idx + 1) * kp]);
                            pos_init[idx * e..(idx + 1) * e]
                                .copy_from_slice(&pos_grid[(y * nx_p + x) * e..(y * nx_p + x + 1) * e]);
                            pos_yx.push(y as u32);
                            pos_yx.push(x as u32);
                            idx += 1;
                        }
                    }
                }
            }
            (patches_f16, pos_init, pos_yx)
        }
        VisionArch::Inkling2v => {
            let n_pos = 1 + nx_p * ny_p;
            let mut patches_f16 = vec![0u16; n_pos * kp];
            let mut pos_init = vec![0.0f32; n_pos * e];
            if let Some(cls) = cls_embd {
                pos_init[..e].copy_from_slice(cls);
            }
            pos_init[e..].copy_from_slice(&pos_grid);
            let mut pos_wh = Vec::with_capacity(n_pos * 2);
            pos_wh.push(0);
            pos_wh.push(0);
            let mut idx = 1usize;
            for y in 0..ny_p {
                for x in 0..nx_p {
                    pack_one(y, x, &mut patches_f16[idx * kp..(idx + 1) * kp]);
                    pos_wh.push((x + 1) as u32);
                    pos_wh.push((y + 1) as u32);
                    idx += 1;
                }
            }
            (patches_f16, pos_init, pos_wh)
        }
        VisionArch::MuseGlimmer => {
            let n_pos = nx_p * ny_p;
            let mut patches_f16 = vec![0u16; n_pos * kp];
            let mut pos_wh = Vec::with_capacity(n_pos * 2);
            for y in 0..ny_p {
                for x in 0..nx_p {
                    let idx = y * nx_p + x;
                    pack_one(y, x, &mut patches_f16[idx * kp..(idx + 1) * kp]);
                    pos_wh.push((x + 1) as u32);
                    pos_wh.push((y + 1) as u32);
                }
            }
            (patches_f16, pos_grid, pos_wh)
        }
    }
}

/// Upload a 2D weight matrix `[K, M]` (GGUF dims `[k, rows]`) as packed F16 (`Q4_MM_F16`),
/// padding `k -> k_pad` and `rows -> rows_pad` with zeros when needed (e.g. Qwen3VL `n_ff = 4304 -> 4320`).
#[cfg(feature = "vulkan")]
fn upload_mat_f16(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    name: &str,
    k_pad: usize,
    rows_pad: usize,
) -> Result<(usize, u32, u32)> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("mmproj missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown type")?).context("unmapped type")?;
    let raw = g.tensor_bytes(name)?;

    let f16_bytes: Vec<u8> = if canon == Canonical::F16 && k == k_pad && rows == rows_pad {
        raw.to_vec()
    } else {
        let mut f32_src = vec![0.0f32; k * rows];
        dequant_row(canon, raw, &mut f32_src);
        let mut f16_dst = vec![0u16; k_pad * rows_pad];
        for r in 0..rows {
            for j in 0..k {
                f16_dst[r * k_pad + j] = half::f16::from_f32(f32_src[r * k + j]).to_bits();
            }
        }
        bytemuck::cast_slice(&f16_dst).to_vec()
    };
    let len = (f16_bytes.len() as u64).next_multiple_of(4).max(4);
    let b = gpu.alloc(len)?;
    gpu.write_buf(&b, &f16_bytes)?;
    keep.push(b);
    Ok((keep.len() - 1, rows_pad as u32, k_pad as u32))
}

#[cfg(feature = "vulkan")]
fn upload_f32_pad(gpu: &Gpu, keep: &mut Vec<Buf>, data: &[f32], pad_len: usize) -> Result<usize> {
    let mut v = vec![0.0f32; pad_len.max(data.len()).max(1)];
    v[..data.len()].copy_from_slice(data);
    let b = gpu.alloc((v.len() * 4) as u64)?;
    gpu.write_buf(&b, bytemuck::cast_slice(&v))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

#[cfg(feature = "vulkan")]
enum VitQkv {
    Fused { pi: usize },
    Split { pi_q: usize, pi_k: usize, pi_v: usize },
}

#[cfg(feature = "vulkan")]
struct VitLayer {
    qkv: VitQkv,
    pi_o: usize,
    has_ls1: bool,
    pi_up: usize,
    pi_dn: usize,
    has_ls2: bool,
    // Pre-bound vit_ops pipelines for this layer
    p_ln1: usize,
    p_rope: usize,
    p_post_attn: usize,
    p_gelu: usize,
    p_post_ffn: usize,
}

#[cfg(feature = "vulkan")]
pub struct VisionEncoder {
    pub cfg: VisionConfig,
    max_pos: usize,
    k_patch_pad: usize,
    has_patch_bias: bool,
    // CPU-side learned pos embeddings + optional CLS token (~5 MB)
    pos_embd: Vec<f32>,         // [side * side, n_embd]
    pos_side: usize,
    cls_embd: Option<Vec<f32>>, // class_embd + class_position_embd - patch_bias (inkling2v)
    // GPU weights + scratch + pre-bound pipelines
    keep: Vec<Buf>,
    pipes: Vec<Pipe>,
    pi_patch: usize,
    p_patch_add: usize,
    layers: Vec<VitLayer>,
    p_pre_ln: Option<usize>,
    p_attn: usize,
    p_post_ln: Option<usize>,
    p_merge: Option<usize>,
    pi_mm0: usize,
    p_mm0_gelu: usize,
    pi_mm1: usize,
    p_mm1_bias: Option<usize>,
    // Scratch buffer indices
    i_h: usize,
    i_xn_f16: usize,
    i_pos_2d: usize,
    i_mm_out: usize,
}

#[cfg(feature = "vulkan")]
impl VisionEncoder {
    pub fn open(mmproj_path: &Path, gpu: &Gpu) -> Result<Self> {
        if !gpu.coopmat.supported {
            bail!("VisionEncoder requires cooperative matrices (AMD WMMA or Intel XMX)");
        }
        let g = Gguf::open(mmproj_path).with_context(|| format!("open mmproj {}", mmproj_path.display()))?;
        let cfg = VisionConfig::from_gguf(&g)?;
        if cfg.arch == VisionArch::MuseGlimmer {
            bail!("MuseGlimmer vision is supported on CUDA");
        }
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let dh = cfg.d_head;
        #[cfg(not(target_os = "macos"))]
        if use_vit_wmma(gpu) {
            crate::cohere_asr_gpu::check_asr_device(gpu)?;
            anyhow::ensure!((64..=96).contains(&dh) && dh % 4 == 0 && e == nh*dh,
                "unsupported Wave32 vision head layout: {nh} heads of width {dh}");
        }
        let ff_pad = cfg.n_ff_pad;
        let m_dim = e * cfg.n_merge * cfg.n_merge;
        let max_pos = match cfg.arch {
            VisionArch::Qwen3Vl => (768 / cfg.patch_size) * (768 / cfg.patch_size), // 2304
            VisionArch::Inkling2v => (920 / cfg.patch_size) * (920 / cfg.patch_size) + 1, // 2117
            VisionArch::MuseGlimmer => bail!("MuseGlimmer vision is supported on CUDA"),
        };
        let max_merged = max_pos / (cfg.n_merge * cfg.n_merge) + 1;

        // CPU patch conv weights (sum w0 + w1 for Qwen3VL temporal patch conv on still images!)
        let mut patch_w = read_f32_tensor(&g, "v.patch_embd.weight")?;
        if has_tensor(&g, "v.patch_embd.weight.1") {
            let w1 = read_f32_tensor(&g, "v.patch_embd.weight.1")?;
            for (a, b) in patch_w.iter_mut().zip(w1.iter()) {
                *a += *b;
            }
        }
        let patch_b = if has_tensor(&g, "v.patch_embd.bias") {
            Some(read_f32_tensor(&g, "v.patch_embd.bias")?)
        } else {
            None
        };
        let pos_embd = read_f32_tensor(&g, "v.position_embd.weight")?;
        if e == 0 {
            bail!("clip.vision.embedding_length is 0");
        }
        if pos_embd.len() % e != 0 {
            bail!("v.position_embd.weight length {} is not a multiple of n_embd {e}", pos_embd.len());
        }
        let pos_tokens = pos_embd.len() / e;
        let pos_side = (pos_tokens as f64).sqrt().round() as usize;
        if pos_tokens == 0 || pos_side == 0 {
            bail!("v.position_embd.weight has no position tokens: len {} < n_embd {e}", pos_embd.len());
        }
        if pos_side * pos_side != pos_tokens {
            bail!("non-square v.position_embd.weight: {pos_tokens} tokens");
        }
        let cls_embd = if has_tensor(&g, "v.class_embd") {
            let mut c = read_f32_tensor(&g, "v.class_embd")?;
            if has_tensor(&g, "v.class_position_embd.weight") {
                let cp = read_f32_tensor(&g, "v.class_position_embd.weight")?;
                for (a, b) in c.iter_mut().zip(cp.iter()) {
                    *a += *b;
                }
            }
            // Pre-subtract patch_b so GPU `h[0] += 0 + patch_b` yields exact `cls_embd`!
            if let Some(ref pb) = patch_b {
                for (a, b) in c.iter_mut().zip(pb.iter()) {
                    *a -= *b;
                }
            }
            Some(c)
        } else {
            None
        };

        // Upload patch_conv weights `[e, k_patch_pad]` as F16 for XMX CoopMat GPU patch embedding!
        let k_patch = 3 * cfg.patch_size * cfg.patch_size;
        let k_patch_pad = k_patch.next_multiple_of(32);
        let mut pw_f16 = vec![0u16; e * k_patch_pad];
        for o in 0..e {
            for j in 0..k_patch {
                pw_f16[o * k_patch_pad + j] = half::f16::from_f32(patch_w[o * k_patch + j]).to_bits();
            }
        }
        let has_patch_bias = patch_b.is_some();

        // Allocate reusable GPU scratch buffers (~100 MB total, unioned where disjoint!)
        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let alloc = |keep: &mut Vec<Buf>, bytes: usize| -> Result<usize> {
            let b = gpu.alloc((bytes.max(4) as u64).next_multiple_of(4))?;
            keep.push(b);
            Ok(keep.len() - 1)
        };
        let i_dummy = alloc(&mut keep, 16)?;
        let c_patch = {
            let bytes = bytemuck::cast_slice(&pw_f16);
            let b = gpu.alloc((bytes.len() as u64).next_multiple_of(4))?;
            gpu.write_buf(&b, bytes)?;
            keep.push(b);
            keep.len() - 1
        };
        let i_patch_b = if let Some(ref pb) = patch_b {
            upload_f32_pad(gpu, &mut keep, pb, e)?
        } else {
            i_dummy
        };
        let i_h = alloc(&mut keep, max_pos * e * 4)?;
        let i_xn_f16 = alloc(&mut keep, (max_pos * e.max(k_patch_pad)).max(max_merged * m_dim) * 2)?;
        // Unioned big f32 scratch: fused QKV [max_pos, 3*E] OR ffn_up [max_pos, ff_pad] OR mm_hid [max_merged, m_dim]
        let i_big = alloc(&mut keep, (max_pos * (3 * e).max(ff_pad)).max(max_merged * m_dim) * 4)?;
        let head_bytes = if use_vit_wmma(gpu) { dh.next_multiple_of(32)*2 } else { dh*4 };
        let i_q = alloc(&mut keep, nh * max_pos * head_bytes)?;
        let i_k = alloc(&mut keep, nh * max_pos * head_bytes)?;
        let i_v = alloc(&mut keep, nh * max_pos * head_bytes)?;
        // Unioned mid f16 scratch: attn_f16 [max_pos, E] OR ffn_mid_f16 [max_pos, ff_pad] OR mm_mid_f16 [max_merged, m_dim]
        let i_mid_f16 = alloc(&mut keep, (max_pos * ff_pad).max(max_merged * m_dim) * 2)?;
        // Unioned sub f32 scratch: attn_out/ffn_down [max_pos, E] OR separate Q slice in inkling2v
        let i_sub = alloc(&mut keep, max_pos * e * 4)?;
        let i_v_in = if cfg.arch == VisionArch::Inkling2v { alloc(&mut keep, max_pos * e * 4)? } else { i_dummy };
        let i_pos_2d = alloc(&mut keep, max_pos * 2 * 4)?;
        let i_mm_out = alloc(&mut keep, max_merged * cfg.proj_dim * 4)?;

        let push_p = |pipes: &mut Vec<Pipe>, p: Pipe| -> usize {
            pipes.push(p);
            pipes.len() - 1
        };
        const VIT_MM_TILE: u32 = if cfg!(target_os = "macos") { 64 } else { 128 };
        let mk_mm = |pipes: &mut Vec<Pipe>, keep: &[Buf], ci: usize, x_f16: usize, y_f32: usize| -> Result<usize> {
            let p = pipe_q4_mm(gpu, Q4_MM_F16, true, 0, VIT_MM_TILE, VIT_MM_TILE, &keep[ci], &keep[i_dummy], &keep[x_f16], &keep[y_f32], &keep[i_dummy], &keep[i_dummy])?;
            Ok(push_p(pipes, p))
        };
        let pi_patch = mk_mm(&mut pipes, &keep, c_patch, i_xn_f16, i_sub)?;
        let p_patch_add = push_p(
            &mut pipes,
            pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[i_patch_b], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
        );

        // Optional pre_ln (inkling2v: applies to h in-place!)
        let p_pre_ln = if has_tensor(&g, "v.pre_ln.weight") {
            let iw = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, "v.pre_ln.weight")?, e)?;
            let ib = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, "v.pre_ln.bias")?, e)?;
            let p = pipe_vit_op(gpu, VIT_OP_LAYERNORM_F16, &keep[i_h], &keep[iw], &keep[ib], &keep[i_xn_f16], &keep[i_h], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?;
            Some(push_p(&mut pipes, p))
        } else {
            None
        };

        let p_attn = push_p(
            &mut pipes,
            if use_vit_wmma(gpu) {
                use kernels::cohere_asr::{pipe_cohere_op_spec, COHERE_OP_ENC_ATTN};
                let dummy = &keep[i_dummy];
                pipe_cohere_op_spec(gpu, COHERE_OP_ENC_ATTN, dh.next_multiple_of(32) as u32, 64,
                    &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16], dummy, dummy, dummy)?
            } else if gpu.coopmat.supported {
                pipe_vit_fa_xmx(gpu, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16])?
            } else {
                pipe_vit_op(gpu, VIT_OP_ATTN_BIDIR_F16, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?
            },
        );

        // Upload all ViT layers
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let pfx = |s: &str| format!("v.blk.{il}.{s}");
            let i_ln1_w = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln1.weight"))?, e)?;
            let i_ln1_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln1.bias"))?, e)?;
            let i_ln2_w = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln2.weight"))?, e)?;
            let i_ln2_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln2.bias"))?, e)?;

            let qkv = if has_tensor(&g, &pfx("attn_qkv.weight")) {
                let (ci, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("attn_qkv.weight"), e, 3 * e)?;
                let i_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("attn_qkv.bias"))?, 3 * e)?;
                let pi = mk_mm(&mut pipes, &keep, ci, i_xn_f16, i_big)?;
                (VitQkv::Fused { pi }, i_b)
            } else {
                let (cq, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("attn_q.weight"), e, e)?;
                let (ck, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("attn_k.weight"), e, e)?;
                let (cv, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("attn_v.weight"), e, e)?;
                let mut bcat = read_f32_tensor(&g, &pfx("attn_q.bias"))?;
                bcat.extend(read_f32_tensor(&g, &pfx("attn_k.bias"))?);
                bcat.extend(read_f32_tensor(&g, &pfx("attn_v.bias"))?);
                let i_b_cat = upload_f32_pad(gpu, &mut keep, &bcat, 3 * e)?;
                let pi_q = mk_mm(&mut pipes, &keep, cq, i_xn_f16, i_sub)?;
                let pi_k = mk_mm(&mut pipes, &keep, ck, i_xn_f16, i_big)?;
                let pi_v = mk_mm(&mut pipes, &keep, cv, i_xn_f16, i_v_in)?;
                (VitQkv::Split { pi_q, pi_k, pi_v }, i_b_cat)
            };
            let (qkv, i_qkv_b) = qkv;

            let (co, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("attn_out.weight"), e, e)?;
            let pi_o = mk_mm(&mut pipes, &keep, co, i_mid_f16, i_sub)?;
            let i_o_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("attn_out.bias"))?, e)?;
            let i_ls1 = if has_tensor(&g, &pfx("ls1.weight")) {
                Some(upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ls1.weight"))?, e)?)
            } else {
                None
            };

            let (cup, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("ffn_up.weight"), e, ff_pad)?;
            let pi_up = mk_mm(&mut pipes, &keep, cup, i_xn_f16, i_big)?;
            let i_up_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ffn_up.bias"))?, ff_pad)?;

            let (cdn, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("ffn_down.weight"), ff_pad, e)?;
            let pi_dn = mk_mm(&mut pipes, &keep, cdn, i_mid_f16, i_sub)?;
            let i_dn_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ffn_down.bias"))?, e)?;
            let i_ls2 = if has_tensor(&g, &pfx("ls2.weight")) {
                Some(upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ls2.weight"))?, e)?)
            } else {
                None
            };

            let p_ln1 = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_LAYERNORM_F16, &keep[i_h], &keep[i_ln1_w], &keep[i_ln1_b], &keep[i_xn_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let p_rope = match &qkv {
                VitQkv::Fused { .. } => push_p(
                    &mut pipes,
                    pipe_vit_op(gpu, VIT_OP_BIAS_ROPE_QKV, &keep[i_big], &keep[i_qkv_b], &keep[i_pos_2d], &keep[i_dummy], &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_dummy])?,
                ),
                VitQkv::Split { .. } => push_p(
                    &mut pipes,
                    pipe_vit_op(gpu, VIT_OP_BIAS_ROPE_QKV, &keep[i_sub], &keep[i_big], &keep[i_v_in], &keep[i_qkv_b], &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_pos_2d])?,
                ),
            };
            let ls1_b = i_ls1.unwrap_or(i_dummy);
            let p_post_attn = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[i_o_b], &keep[ls1_b], &keep[i_ln2_w], &keep[i_ln2_b], &keep[i_xn_f16], &keep[i_dummy])?,
            );
            let p_gelu = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_up_b], &keep[i_mid_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let ls2_b = i_ls2.unwrap_or(i_dummy);
            let p_post_ffn = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[i_dn_b], &keep[ls2_b], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );

            layers.push(VitLayer {
                qkv, pi_o, has_ls1: i_ls1.is_some(), pi_up, pi_dn, has_ls2: i_ls2.is_some(),
                p_ln1, p_rope, p_post_attn, p_gelu, p_post_ffn,
            });
        }

        // Post-LN (qwen3vl) + Merge (inkling2v) + 2-layer MLP projector
        let p_post_ln = if has_tensor(&g, "v.post_ln.weight") {
            let iw = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, "v.post_ln.weight")?, e)?;
            let ib = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, "v.post_ln.bias")?, e)?;
            // For qwen3vl, tokens are ALREADY in (ty, tx, dy, dx) order, so writing LayerNorm packed F16 into i_xn_f16
            // lays out `[N/4, 4*E]` directly with ZERO extra permute dispatch!!
            let p = pipe_vit_op(gpu, VIT_OP_LAYERNORM_F16, &keep[i_h], &keep[iw], &keep[ib], &keep[i_xn_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?;
            Some(push_p(&mut pipes, p))
        } else {
            None
        };
        let p_merge = if cfg.arch == VisionArch::Inkling2v {
            let p = pipe_vit_op(gpu, VIT_OP_MERGE_F16, &keep[i_h], &keep[i_xn_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?;
            Some(push_p(&mut pipes, p))
        } else {
            None
        };

        let (mm0_name, mm0_b_name, mm1_name, mm1_b_name) = match cfg.arch {
            VisionArch::Qwen3Vl => ("mm.0.weight", Some("mm.0.bias"), "mm.2.weight", Some("mm.2.bias")),
            VisionArch::Inkling2v => ("mm.1.weight", None, "mm.2.weight", None),
            VisionArch::MuseGlimmer => bail!("MuseGlimmer vision is supported on CUDA"),
        };
        let (c_mm0, _, _) = upload_mat_f16(gpu, &g, &mut keep, mm0_name, m_dim, m_dim)?;
        let pi_mm0 = mk_mm(&mut pipes, &keep, c_mm0, i_xn_f16, i_big)?;
        let i_mm0_b = if let Some(bn) = mm0_b_name {
            if has_tensor(&g, bn) { upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, bn)?, m_dim)? } else { i_dummy }
        } else {
            i_dummy
        };
        let p_mm0_gelu = push_p(
            &mut pipes,
            pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_mm0_b], &keep[i_mid_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
        );
        let (c_mm1, _, _) = upload_mat_f16(gpu, &g, &mut keep, mm1_name, m_dim, cfg.proj_dim)?;
        let pi_mm1 = mk_mm(&mut pipes, &keep, c_mm1, i_mid_f16, i_mm_out)?;
        let p_mm1_bias = if let Some(bn) = mm1_b_name.filter(|bn| has_tensor(&g, bn)) {
            let ib = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, bn)?, cfg.proj_dim)?;
            let p = pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_mm_out], &keep[ib], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?;
            Some(push_p(&mut pipes, p))
        } else {
            None
        };

        g.advise_dontneed();
        Ok(Self {
            cfg, max_pos, k_patch_pad, has_patch_bias, pos_embd, pos_side, cls_embd,
            keep, pipes, pi_patch, p_patch_add, layers, p_pre_ln, p_attn, p_post_ln, p_merge,
            pi_mm0, p_mm0_gelu, pi_mm1, p_mm1_bias,
            i_h, i_xn_f16, i_pos_2d, i_mm_out,
        })
    }

    /// Encode raw PNG/JPEG/WebP image bytes into LLM-ready `[n_tokens, proj_dim]` vision embeddings!
    pub fn encode_image_bytes(&self, gpu: &Gpu, bytes: &[u8]) -> Result<EncodedImage> {
        let t0 = std::time::Instant::now();
        let t_pre = std::time::Instant::now();
        let img = image::load_from_memory(bytes).context("decode image bytes")?;
        let (orig_w, orig_h) = img.dimensions();
        let (w, h, rgb_f32) = self.preprocess(&img, orig_w as usize, orig_h as usize);
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        let nx_p = w / self.cfg.patch_size;
        let ny_p = h / self.cfg.patch_size;
        let nx = nx_p / self.cfg.n_merge;
        let ny = ny_p / self.cfg.n_merge;
        let n_patches = nx_p * ny_p;
        let has_cls = self.cls_embd.is_some();
        let n_pos = n_patches + usize::from(has_cls);
        if n_pos > self.max_pos {
            bail!("encoded image patches {n_pos} exceeds max_pos {}", self.max_pos);
        }

        // Pack F16 patches + interpolated pos_embd on CPU (<2 ms!), run patch_conv on GPU XMX!
        let t_pk = std::time::Instant::now();
        let (patches_f16, pos_init, pos_2d) = self.pack_patches_and_pos(&rgb_f32, w, nx_p, ny_p);
        gpu.write_buf(&self.keep[self.i_xn_f16], bytemuck::cast_slice(&patches_f16))?;
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&pos_init))?;
        gpu.write_buf(&self.keep[self.i_pos_2d], bytemuck::cast_slice(&pos_2d))?;
        let pk_ms = t_pk.elapsed().as_secs_f64() * 1e3;

        let e = self.cfg.n_embd as u32;
        let nh = self.cfg.n_head as u32;
        let dh = self.cfg.d_head as u32;
        let ff_pad = self.cfg.n_ff_pad as u32;
        let n32 = n_pos as u32;
        let m_dim = (self.cfg.n_embd * self.cfg.n_merge * self.cfg.n_merge) as u32;
        let n_merged = (nx * ny) as u32;
        let use_erf = u32::from(self.cfg.use_erf);
        let eps = self.cfg.eps;

        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.layers.len() * 10 + 12);
        let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(self.layers.len() * 10 + 12);
        let add2 = |pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>, pi: usize, push: Vec<u8>, gx: u32, gy: u32, bar: bool| {
            pushes.push(push);
            meta.push((pi, gx, gy, 1, bar));
        };
        let add_mm = |pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>, pi: usize, m: u32, n: u32, k: u32, bar: bool| {
            const VIT_MM_TILE: u32 = if cfg!(target_os = "macos") { 64 } else { 128 };
            let pc = PcQ4Mm { m, n, k, split_k: 1, hc: 1 };
            pushes.push(bytemuck::bytes_of(&pc).to_vec());
            meta.push((pi, m.div_ceil(VIT_MM_TILE), n.div_ceil(VIT_MM_TILE), 1, bar));
        };

        // 0. GPU XMX patch conv + fuse (patch_conv + patch_bias + pos_embd)!
        add_mm(&mut pushes, &mut meta, self.pi_patch, e, n32, self.k_patch_pad as u32, false);
        add2(
            &mut pushes, &mut meta, self.p_patch_add,
            q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, u32::from(self.has_patch_bias), 0, 0, 0, eps, 0.0),
            1, n32, true,
        );

        if let Some(p_pre) = self.p_pre_ln {
            add2(&mut pushes, &mut meta, p_pre, q4_op_push(VIT_OP_LAYERNORM_F16, e, 1, 0, 0, 0, eps, 0.0), 1, n32, true);
        }

        let is_inkling = self.cfg.arch == VisionArch::Inkling2v;
        let attn_scale = 1.0 / (self.cfg.d_head as f32).sqrt();
        for lyr in &self.layers {
            add2(&mut pushes, &mut meta, lyr.p_ln1, q4_op_push(VIT_OP_LAYERNORM_F16, e, 0, 0, 0, 0, eps, 0.0), 1, n32, true);
            match &lyr.qkv {
                VitQkv::Fused { pi } => add_mm(&mut pushes, &mut meta, *pi, 3 * e, n32, e, true),
                VitQkv::Split { pi_q, pi_k, pi_v } => {
                    add_mm(&mut pushes, &mut meta, *pi_q, e, n32, e, true);
                    add_mm(&mut pushes, &mut meta, *pi_k, e, n32, e, false);
                    add_mm(&mut pushes, &mut meta, *pi_v, e, n32, e, false);
                }
            }
            add2(&mut pushes, &mut meta, lyr.p_rope, q4_op_push(VIT_OP_BIAS_ROPE_QKV, n32, nh, dh, e, u32::from(is_inkling), self.cfg.rope_base, 0.0), nh, n32, true);
            let (attn_pc, rows) = if use_vit_wmma(gpu) {
                (kernels::cohere_asr::cohere_push(n32, nh, dh, 0, 0, 0, attn_scale, 0.0), 32)
            } else {
                (q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, 0, 0, attn_scale, 0.0),
                    if gpu.coopmat.supported { 64 } else { 8 })
            };
            add2(&mut pushes, &mut meta, self.p_attn, attn_pc, n32.div_ceil(rows), nh, true);
            add_mm(&mut pushes, &mut meta, lyr.pi_o, e, n32, e, true);
            add2(&mut pushes, &mut meta, lyr.p_post_attn, q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, 1, u32::from(lyr.has_ls1), 1, 0, eps, 0.0), 1, n32, true);
            add_mm(&mut pushes, &mut meta, lyr.pi_up, ff_pad, n32, e, true);
            add2(&mut pushes, &mut meta, lyr.p_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, ff_pad, 1, use_erf, 0, 0, 0.0, 0.0), (ff_pad / 2).div_ceil(256), n32, true);
            add_mm(&mut pushes, &mut meta, lyr.pi_dn, e, n32, ff_pad, true);
            add2(&mut pushes, &mut meta, lyr.p_post_ffn, q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, 1, u32::from(lyr.has_ls2), 0, 0, eps, 0.0), 1, n32, true);
        }

        if let Some(p_pln) = self.p_post_ln {
            add2(&mut pushes, &mut meta, p_pln, q4_op_push(VIT_OP_LAYERNORM_F16, e, 0, 0, 0, 0, eps, 0.0), 1, n32, true);
        }
        if let Some(p_mrg) = self.p_merge {
            add2(&mut pushes, &mut meta, p_mrg, q4_op_push(VIT_OP_MERGE_F16, e, nx_p as u32, nx as u32, 1, 0, 0.0, 0.0), (m_dim / 2).div_ceil(256), n_merged, true);
        }

        // 2-layer multimodal projector MLP (`mm0 -> GELU -> mm1`)
        let mm0_has_bias = u32::from(self.cfg.arch == VisionArch::Qwen3Vl);
        add_mm(&mut pushes, &mut meta, self.pi_mm0, m_dim, n_merged, m_dim, true);
        add2(&mut pushes, &mut meta, self.p_mm0_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, m_dim, mm0_has_bias, use_erf, 0, 0, 0.0, 0.0), (m_dim / 2).div_ceil(256), n_merged, true);
        add_mm(&mut pushes, &mut meta, self.pi_mm1, self.cfg.proj_dim as u32, n_merged, m_dim, true);
        if let Some(p_mb) = self.p_mm1_bias {
            add2(&mut pushes, &mut meta, p_mb, q4_op_push(VIT_OP_BIAS_GELU_F16, self.cfg.proj_dim as u32, 1, 0, 1, 0, 0.0, 0.0), (self.cfg.proj_dim as u32 / 2).div_ceil(256), n_merged, true);
        }

        let items: Vec<Item> = meta
            .iter()
            .zip(pushes.iter())
            .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
            .collect();
        let gpu_secs = gpu.run_items(&items, 1)?;
        if std::env::var_os("LUNATIC_PROFILE_VISION").is_some() {
            eprintln!("  [vision prof] pre={pre_ms:.1}ms pack+h2d={pk_ms:.1}ms gpu={:.1}ms dispatches={}", gpu_secs * 1e3, items.len());
            // Profile layer 0's dispatches individually (starting after patch_conv + patch_add + opt pre_ln)
            let l0 = 2 + usize::from(self.p_pre_ln.is_some());
            let names_q = ["ln1", "qkv_mm", "rope", "attn", "o_mm", "post_attn", "up_mm", "gelu", "dn_mm", "post_ffn"];
            let names_i = ["ln1", "q_mm", "k_mm", "v_mm", "rope", "attn", "o_mm", "post_attn", "up_mm", "gelu", "dn_mm", "post_ffn"];
            let names: &[&str] = if is_inkling { &names_i } else { &names_q };
            let mut s = String::new();
            for (k, nm) in names.iter().enumerate() {
                if l0 + k < items.len() {
                    let ms = gpu.run_items(&items[l0 + k..l0 + k + 1], 3)? * 1e3;
                    s.push_str(&format!("{nm}={ms:.2}ms "));
                }
            }
            eprintln!("  [layer 0 x {}L] {s}", self.layers.len());
        }

        let mut embds = vec![0.0f32; n_merged as usize * self.cfg.proj_dim];
        gpu.read_buf(&self.keep[self.i_mm_out], bytemuck::cast_slice_mut(&mut embds))?;

        Ok(EncodedImage {
            embds,
            nx,
            ny,
            n_tokens: n_merged as usize,
            is_mrope: self.cfg.arch == VisionArch::Qwen3Vl,
            encode_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn preprocess(&self, img: &image::DynamicImage, orig_w: usize, orig_h: usize) -> (usize, usize, Vec<f32>) {
        let factor = self.cfg.patch_size * self.cfg.n_merge;
        match self.cfg.arch {
            VisionArch::Qwen3Vl => {
                // Exact Qwen3VL smart_resize + bicubic + (px/255 - mean)/std
                let (h, w) = (orig_h as f64, orig_w as f64);
                let f = factor as f64;
                let mut h_bar = ((h / f).round() as usize).max(1) * factor;
                let mut w_bar = ((w / f).round() as usize).max(1) * factor;
                if h_bar * w_bar > self.cfg.max_pixels {
                    let beta = (h * w / self.cfg.max_pixels as f64).sqrt();
                    h_bar = ((h / beta / f).floor() as usize).max(1) * factor;
                    w_bar = ((w / beta / f).floor() as usize).max(1) * factor;
                } else if h_bar * w_bar < self.cfg.min_pixels {
                    let beta = (self.cfg.min_pixels as f64 / (h * w)).sqrt();
                    h_bar = ((h * beta / f).ceil() as usize).max(1) * factor;
                    w_bar = ((w * beta / f).ceil() as usize).max(1) * factor;
                }
                let resized = img.resize_exact(w_bar as u32, h_bar as u32, FilterType::CatmullRom).to_rgb8();
                let mut out = vec![0.0f32; w_bar * h_bar * 3];
                for (i, px) in resized.pixels().enumerate() {
                    for c in 0..3 {
                        out[i * 3 + c] = (px[c] as f32 / 255.0 - self.cfg.image_mean[c]) / self.cfg.image_std[c];
                    }
                }
                (w_bar, h_bar, out)
            }
            VisionArch::Inkling2v => {
                // Exact Inkling2v: downscale only if aligned area > max_pixels; pad right/bottom with -1.0 before norm!
                let align_up = |v: usize| v.div_ceil(factor) * factor;
                let shrink = align_up(orig_w).saturating_mul(align_up(orig_h)) > self.cfg.max_pixels;
                // Largest factor-aligned grid satisfying (pw/ps)*(ph/ps) + has_cls <= max_pos,
                // equivalently pw*ph <= max_pixels (max_pos carries the single cls token).
                let max_units = (self.cfg.max_pixels / (factor * factor)).max(1);
                let (rw, rh, pw, ph) = if shrink {
                    let scale = (self.cfg.max_pixels as f64 / (orig_w as f64 * orig_h as f64)).sqrt();
                    let nw = ((orig_w as f64 * scale).floor() as usize).max(factor);
                    let nh = ((orig_h as f64 * scale).floor() as usize).max(factor);
                    let (up_w, up_h) = (align_up(nw), align_up(nh));
                    if up_w.saturating_mul(up_h) <= self.cfg.max_pixels {
                        (nw, nh, up_w, up_h)
                    } else {
                        // Aligning the scaled dims up overshoots the encoder budget: floor-align
                        // and resize the image to the final aligned dims (no pad needed).
                        let mut uw = (nw / factor).max(1);
                        let mut uh = (nh / factor).max(1);
                        uw = uw.min(max_units);
                        uh = uh.min(max_units);
                        if uw.saturating_mul(uh) > max_units {
                            if uw >= uh {
                                uw = (max_units / uh).max(1);
                            } else {
                                uh = (max_units / uw).max(1);
                            }
                        }
                        let (pw, ph) = (uw * factor, uh * factor);
                        (pw, ph, pw, ph)
                    }
                } else {
                    (orig_w, orig_h, align_up(orig_w), align_up(orig_h))
                };
                let rgb = if rw == orig_w && rh == orig_h {
                    img.to_rgb8()
                } else {
                    img.resize_exact(rw as u32, rh as u32, FilterType::CatmullRom).to_rgb8()
                };
                let mut out = vec![-1.0f32; pw * ph * 3];
                for y in 0..rh {
                    for x in 0..rw {
                        let p = rgb.get_pixel(x as u32, y as u32);
                        let off = (y * pw + x) * 3;
                        out[off] = p[0] as f32;
                        out[off + 1] = p[1] as f32;
                        out[off + 2] = p[2] as f32;
                    }
                }
                for px in out.chunks_exact_mut(3) {
                    for c in 0..3 {
                        px[c] = (px[c] - self.cfg.image_mean[c] * 255.0) / (self.cfg.image_std[c] * 255.0);
                    }
                }
                (pw, ph, out)
            }
            VisionArch::MuseGlimmer => preprocess_dynamic_image(&self.cfg, img, orig_w, orig_h),
        }
    }

    fn interp_pos_embd(&self, nx_p: usize, ny_p: usize, align_corners: bool) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let side = self.pos_side;
        // `open` rejects a zero-side position table, so a constructed encoder never gets here with
        // side == 0; returning zeros keeps the `side - 1` arithmetic and the `pos_embd` slices
        // below from panicking if that invariant is ever broken.
        if side == 0 {
            return vec![0.0f32; nx_p * ny_p * e];
        }
        if nx_p == side && ny_p == side {
            return self.pos_embd.clone();
        }
        let mut out = vec![0.0f32; nx_p * ny_p * e];
        for y in 0..ny_p {
            let fy = if align_corners {
                if ny_p > 1 { y as f32 * (side - 1) as f32 / (ny_p - 1) as f32 } else { 0.0 }
            } else {
                ((y as f32 + 0.5) * side as f32 / ny_p as f32 - 0.5).clamp(0.0, (side - 1) as f32)
            };
            let y0 = (fy.floor() as usize).min(side - 1);
            let y1 = (y0 + 1).min(side - 1);
            let wy = fy - y0 as f32;
            for x in 0..nx_p {
                let fx = if align_corners {
                    if nx_p > 1 { x as f32 * (side - 1) as f32 / (nx_p - 1) as f32 } else { 0.0 }
                } else {
                    ((x as f32 + 0.5) * side as f32 / nx_p as f32 - 0.5).clamp(0.0, (side - 1) as f32)
                };
                let x0 = (fx.floor() as usize).min(side - 1);
                let x1 = (x0 + 1).min(side - 1);
                let wx = fx - x0 as f32;
                let w00 = (1.0 - wy) * (1.0 - wx);
                let w01 = (1.0 - wy) * wx;
                let w10 = wy * (1.0 - wx);
                let w11 = wy * wx;
                let r00 = &self.pos_embd[(y0 * side + x0) * e..(y0 * side + x0 + 1) * e];
                let r01 = &self.pos_embd[(y0 * side + x1) * e..(y0 * side + x1 + 1) * e];
                let r10 = &self.pos_embd[(y1 * side + x0) * e..(y1 * side + x0 + 1) * e];
                let r11 = &self.pos_embd[(y1 * side + x1) * e..(y1 * side + x1 + 1) * e];
                let dst = &mut out[(y * nx_p + x) * e..(y * nx_p + x + 1) * e];
                for i in 0..e {
                    dst[i] = w00 * r00[i] + w01 * r01[i] + w10 * r10[i] + w11 * r11[i];
                }
            }
        }
        out
    }

    fn pack_patches_and_pos(&self, rgb: &[f32], img_w: usize, nx_p: usize, ny_p: usize) -> (Vec<u16>, Vec<f32>, Vec<u32>) {
        let e = self.cfg.n_embd;
        let ps = self.cfg.patch_size;
        let p_area = ps * ps;
        let kp = self.k_patch_pad;
        let align_corners = self.cfg.arch == VisionArch::Qwen3Vl;
        let pos_grid = self.interp_pos_embd(nx_p, ny_p, align_corners);
        let pack_one = |yp: usize, xp: usize, dst: &mut [u16]| {
            for py in 0..ps {
                let row_off = (yp * ps + py) * img_w + xp * ps;
                for px in 0..ps {
                    let src = (row_off + px) * 3;
                    let cell = py * ps + px;
                    dst[cell] = half::f16::from_f32(rgb[src]).to_bits();
                    dst[p_area + cell] = half::f16::from_f32(rgb[src + 1]).to_bits();
                    dst[2 * p_area + cell] = half::f16::from_f32(rgb[src + 2]).to_bits();
                }
            }
        };

        match self.cfg.arch {
            VisionArch::Qwen3Vl => {
                // Pack directly in 2x2 spatial-merge block order `(ty, tx, dy, dx)`!
                let m = self.cfg.n_merge;
                let pw = nx_p / m;
                let ph = ny_p / m;
                let n_pos = nx_p * ny_p;
                let mut patches_f16 = vec![0u16; n_pos * kp];
                let mut pos_init = vec![0.0f32; n_pos * e];
                let mut pos_yx = Vec::with_capacity(n_pos * 2);
                let mut idx = 0usize;
                for ty in 0..ph {
                    for tx in 0..pw {
                        for dy in 0..m {
                            for dx in 0..m {
                                let y = ty * m + dy;
                                let x = tx * m + dx;
                                pack_one(y, x, &mut patches_f16[idx * kp..(idx + 1) * kp]);
                                pos_init[idx * e..(idx + 1) * e]
                                    .copy_from_slice(&pos_grid[(y * nx_p + x) * e..(y * nx_p + x + 1) * e]);
                                pos_yx.push(y as u32);
                                pos_yx.push(x as u32);
                                idx += 1;
                            }
                        }
                    }
                }
                (patches_f16, pos_init, pos_yx)
            }
            VisionArch::Inkling2v => {
                // Row 0 = zero patch (adds `cls_embd - patch_b + patch_b = cls_embd`), followed by row-major patches!
                let n_pos = 1 + nx_p * ny_p;
                let mut patches_f16 = vec![0u16; n_pos * kp];
                let mut pos_init = vec![0.0f32; n_pos * e];
                if let Some(ref cls) = self.cls_embd {
                    pos_init[..e].copy_from_slice(cls);
                }
                pos_init[e..].copy_from_slice(&pos_grid);
                let mut pos_wh = Vec::with_capacity(n_pos * 2);
                pos_wh.push(0);
                pos_wh.push(0);
                let mut idx = 1usize;
                for y in 0..ny_p {
                    for x in 0..nx_p {
                        pack_one(y, x, &mut patches_f16[idx * kp..(idx + 1) * kp]);
                        pos_wh.push((x + 1) as u32);
                        pos_wh.push((y + 1) as u32);
                        idx += 1;
                    }
                }
                (patches_f16, pos_init, pos_wh)
            }
            VisionArch::MuseGlimmer => (Vec::new(), Vec::new(), Vec::new()),
        }
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;
    use std::io::Write;

    enum Kv {
        Str(String),
        U32(u32),
    }

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }

    fn put_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }

    fn put_str(b: &mut Vec<u8>, s: &str) {
        put_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn write_gguf(kvs: &[(&str, Kv)], tensors: &[(&str, Vec<u64>, u32)]) -> tempfile::NamedTempFile {
        let mut b = Vec::new();
        put_u32(&mut b, 0x4655_4747);
        put_u32(&mut b, 3);
        put_u64(&mut b, tensors.len() as u64);
        put_u64(&mut b, kvs.len() as u64);
        for (k, v) in kvs {
            put_str(&mut b, k);
            match v {
                Kv::Str(s) => {
                    put_u32(&mut b, 8);
                    put_str(&mut b, s);
                }
                Kv::U32(x) => {
                    put_u32(&mut b, 4);
                    put_u32(&mut b, *x);
                }
            }
        }
        for (name, dims, ty) in tensors {
            put_str(&mut b, name);
            put_u32(&mut b, dims.len() as u32);
            for &d in dims {
                put_u64(&mut b, d);
            }
            put_u32(&mut b, *ty);
            put_u64(&mut b, 0);
        }
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&b).unwrap();
        f.flush().unwrap();
        f
    }

    fn base_kvs() -> Vec<(&'static str, Kv)> {
        vec![
            ("clip.projector_type", Kv::Str("qwen3vl_merger".into())),
            ("clip.vision.block_count", Kv::U32(1)),
            ("clip.vision.embedding_length", Kv::U32(32)),
            ("clip.vision.attention.head_count", Kv::U32(2)),
            ("clip.vision.feed_forward_length", Kv::U32(16)),
            ("clip.vision.projection_dim", Kv::U32(8)),
            ("clip.vision.patch_size", Kv::U32(2)),
            ("clip.vision.spatial_merge_size", Kv::U32(2)),
        ]
    }

    fn qwen3vl_tensors_for(e: u64) -> Vec<(&'static str, Vec<u64>, u32)> {
        // n_ff=16, n_merge=2 (m_dim=4*e), patch_size=2 (k_patch=12).
        let m_dim = 4 * e;
        vec![
            ("v.patch_embd.weight", vec![12, e], 0),
            ("v.position_embd.weight", vec![16, e], 0),
            ("v.blk.0.ln1.weight", vec![e], 0),
            ("v.blk.0.ln1.bias", vec![e], 0),
            ("v.blk.0.ln2.weight", vec![e], 0),
            ("v.blk.0.ln2.bias", vec![e], 0),
            ("v.blk.0.attn_qkv.weight", vec![e, 3 * e], 0),
            ("v.blk.0.attn_qkv.bias", vec![3 * e], 0),
            ("v.blk.0.attn_out.weight", vec![e, e], 0),
            ("v.blk.0.attn_out.bias", vec![e], 0),
            ("v.blk.0.ffn_up.weight", vec![e, 16], 0),
            ("v.blk.0.ffn_up.bias", vec![16], 0),
            ("v.blk.0.ffn_down.weight", vec![16, e], 0),
            ("v.blk.0.ffn_down.bias", vec![e], 0),
            ("v.post_ln.weight", vec![e], 0),
            ("v.post_ln.bias", vec![e], 0),
            ("mm.0.weight", vec![m_dim, m_dim], 0),
            ("mm.0.bias", vec![m_dim], 0),
            ("mm.2.weight", vec![m_dim, 8], 0),
            ("mm.2.bias", vec![8], 0),
        ]
    }

    fn qwen3vl_tensors() -> Vec<(&'static str, Vec<u64>, u32)> {
        qwen3vl_tensors_for(32)
    }

    fn validate(kvs: &[(&str, Kv)], tensors: &[(&str, Vec<u64>, u32)]) -> Result<()> {
        let f = write_gguf(kvs, tensors);
        let g = Gguf::open(f.path())?;
        let cfg = VisionConfig::from_gguf(&g)?;
        cfg.validate_contract(&g)
    }

    #[test]
    fn header_only_projector_is_rejected() {
        let err = validate(&base_kvs(), &[]).unwrap_err().to_string();
        assert!(err.contains("mmproj missing v.patch_embd.weight"), "{err}");
    }

    #[test]
    fn minimal_qwen3vl_projector_passes_contract() {
        validate(&base_kvs(), &qwen3vl_tensors()).unwrap();
    }

    #[test]
    fn missing_required_tensor_is_rejected() {
        let mut tensors = qwen3vl_tensors();
        tensors.retain(|(n, _, _)| *n != "v.blk.0.ffn_down.bias");
        let err = validate(&base_kvs(), &tensors).unwrap_err().to_string();
        assert!(err.contains("mmproj missing v.blk.0.ffn_down.bias"), "{err}");
    }

    #[test]
    fn non_square_position_grid_is_rejected() {
        let mut tensors = qwen3vl_tensors();
        for (n, dims, _) in &mut tensors {
            if *n == "v.position_embd.weight" {
                *dims = vec![15, 32];
            }
        }
        let err = validate(&base_kvs(), &tensors).unwrap_err().to_string();
        assert!(err.contains("non-square v.position_embd.weight"), "{err}");
    }

    #[test]
    fn wrong_matrix_shape_is_rejected() {
        let mut tensors = qwen3vl_tensors();
        for (n, dims, _) in &mut tensors {
            if *n == "v.blk.0.ffn_up.weight" {
                *dims = vec![32, 15];
            }
        }
        let err = validate(&base_kvs(), &tensors).unwrap_err().to_string();
        assert!(err.contains("do not match expected [32, 16]"), "{err}");
    }

    #[test]
    fn unmapped_tensor_type_is_rejected() {
        let mut tensors = qwen3vl_tensors();
        for (n, _, ty) in &mut tensors {
            if *n == "v.patch_embd.weight" {
                *ty = 999;
            }
        }
        let err = validate(&base_kvs(), &tensors).unwrap_err().to_string();
        assert!(err.contains("unknown ggml type 999"), "{err}");
    }

    #[test]
    fn zero_block_count_is_rejected() {
        let mut kvs = base_kvs();
        for (k, v) in &mut kvs {
            if *k == "clip.vision.block_count" {
                *v = Kv::U32(0);
            }
        }
        let mut tensors = qwen3vl_tensors();
        tensors.retain(|(n, _, _)| !n.starts_with("v.blk.0."));
        assert!(validate(&kvs, &tensors).is_err());
    }

    #[test]
    fn invalid_d_head_bounds_or_alignment_is_rejected() {
        // d_head = 96 > 80 (vit_fa_xmx D_PAD = 80)
        let mut kvs_wide = base_kvs();
        for (k, v) in &mut kvs_wide {
            if *k == "clip.vision.embedding_length" {
                *v = Kv::U32(96);
            } else if *k == "clip.vision.attention.head_count" {
                *v = Kv::U32(1);
            }
        }
        assert!(validate(&kvs_wide, &qwen3vl_tensors_for(96)).is_err());

        // d_head = 18 (not divisible by 4 for 2D RoPE 4-tuples)
        let mut kvs_unaligned = base_kvs();
        for (k, v) in &mut kvs_unaligned {
            if *k == "clip.vision.embedding_length" {
                *v = Kv::U32(36);
            } else if *k == "clip.vision.attention.head_count" {
                *v = Kv::U32(2);
            }
        }
        assert!(validate(&kvs_unaligned, &qwen3vl_tensors_for(36)).is_err());
    }

    #[test]
    fn qwen3vl_requires_fused_qkv_post_ln_and_mm0_bias() {
        // Split attn_q/k/v must be rejected on Qwen3Vl (i_v_in is bound to i_dummy).
        let mut split_tensors = qwen3vl_tensors();
        split_tensors.retain(|(n, _, _)| !n.starts_with("v.blk.0.attn_qkv."));
        for name in ["v.blk.0.attn_q", "v.blk.0.attn_k", "v.blk.0.attn_v"] {
            split_tensors.push((Box::leak(format!("{name}.weight").into_boxed_str()), vec![32, 32], 0));
            split_tensors.push((Box::leak(format!("{name}.bias").into_boxed_str()), vec![32], 0));
        }
        assert!(validate(&base_kvs(), &split_tensors).is_err());

        // Missing v.post_ln.weight or v.post_ln.bias must be rejected on Qwen3Vl.
        for missing in ["v.post_ln.weight", "v.post_ln.bias", "mm.0.bias"] {
            let mut tensors = qwen3vl_tensors();
            tensors.retain(|(n, _, _)| *n != missing);
            assert!(
                validate(&base_kvs(), &tensors).is_err(),
                "expected missing {missing} on Qwen3Vl to fail contract validation"
            );
        }

        // Inkling2v still accepts split attn_q/k/v without v.post_ln or mm.0.bias.
        let mut ink_kvs = base_kvs();
        for (k, v) in &mut ink_kvs {
            if *k == "clip.projector_type" {
                *v = Kv::Str("inkling2v".into());
            }
        }
        let mut ink_tensors = split_tensors;
        ink_tensors.retain(|(n, _, _)| {
            !matches!(*n, "v.post_ln.weight" | "v.post_ln.bias" | "mm.0.weight" | "mm.0.bias" | "mm.2.bias")
        });
        ink_tensors.push(("mm.1.weight", vec![128, 128], 0));
        validate(&ink_kvs, &ink_tensors).unwrap();
    }
}
