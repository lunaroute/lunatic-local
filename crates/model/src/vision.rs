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
        let mut max_pixels = match arch {
            VisionArch::Qwen3Vl => g
                .meta
                .get_u32("clip.vision.image_max_pixels")
                .map(|v| v as usize)
                .filter(|&v| v >= factor * factor)
                .unwrap_or(768 * 768),
            VisionArch::Inkling2v => 920 * 920,
            VisionArch::MuseGlimmer => max_image_tokens.saturating_mul(factor * factor),
        };
        if let Ok(raw) = std::env::var("LUNATIC_MAX_PIXELS") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                if v >= factor * factor {
                    max_pixels = max_pixels.min(v);
                }
            }
        }
        let min_pixels = match arch {
            VisionArch::Qwen3Vl => g
                .meta
                .get_u32("clip.vision.image_min_pixels")
                .map(|v| v as usize)
                .filter(|&v| v >= factor * factor && v <= max_pixels)
                .unwrap_or((64 * 64).min(max_pixels)),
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
        if self.arch == VisionArch::MuseGlimmer {
            // MuseGlimmer interpolates a `pos_emb_h x pos_emb_w` table with zero-masked borders.
            if pos_tokens != self.pos_emb_h * self.pos_emb_w {
                bail!(
                    "MuseGlimmer v.position_embd.weight tokens {pos_tokens} != {}x{}",
                    self.pos_emb_h,
                    self.pos_emb_w
                );
            }
        } else if pos_tokens == 0 || pos_side == 0 || pos_side * pos_side != pos_tokens {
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

/// A ViT weight matrix on the GPU: `ci` indexes `keep` (codes / F16 data) and, for Q8_0, `ci + 1`
/// holds the per-block F16 scales. `fmt` is the `qwen4_mm` shader format id.
#[derive(Clone, Copy)]
struct VitW {
    ci: usize,
    fmt: u32,
}

/// ViT GEMM precision, selected by `LUNATIC_VISION_Q8`:
/// - `0`: F16 weights and activations (exact reference path).
/// - `16`: Q8_0 weights (per-32-block F16 scale, int8 codes), F16 activations — half the weight bytes,
///   which is the limiter at small patch counts; the official Muse Glimmer mmproj is Q8_0 already (default).
/// - `8`: W8A8 — Q8_0 weights and per-32-block int8 activations on the `gemm_kq_wmma` int8 WMMA kernel
///   for images of at least `LUNATIC_VISION_INT8_MIN_TOKENS` patches (default 2048), where it measures
///   ~1.3x on the per-layer GEMMs (below that the per-block rescale makes it slower than the F16 kernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisionW8 {
    F16,
    W8a16,
    W8a8,
}

fn vit_weights_mode() -> VisionW8 {
    static MODE: std::sync::OnceLock<VisionW8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LUNATIC_VISION_Q8").as_deref() {
        Ok("0") | Ok("false") | Ok("off") => VisionW8::F16,
        Ok("16") | Ok("w8a16") => VisionW8::W8a16,
        _ => VisionW8::W8a8,
    })
}

fn vit_weights_q8() -> bool {
    vit_weights_mode() != VisionW8::F16
}

/// Patch count from which the int8 (W8A8) GEMMs replace the F16-activation kernel.
fn vit_int8_min_tokens() -> u32 {
    let forced = INT8_MIN_TOKENS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if forced > 0 {
        return forced;
    }
    std::env::var("LUNATIC_VISION_INT8_MIN_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024)
}

static INT8_MIN_TOKENS_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Test hook: force the int8 GEMMs from this many patches on (`0` restores the env default).
#[doc(hidden)]
pub fn set_int8_min_tokens_override(patches: u32) {
    INT8_MIN_TOKENS_OVERRIDE.store(patches, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "vulkan")]
fn then_pipe<T>(on: bool, f: impl FnOnce() -> Result<T>) -> Result<Option<T>> {
    if on { f().map(Some) } else { Ok(None) }
}

/// Zero-pad a `[rows, k]` F32 matrix (GGUF `[k, rows]`) to `[rows_pad, k_pad]` row-major.
fn pad_mat_f32(f32_src: &[f32], k: usize, rows: usize, k_pad: usize, rows_pad: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows_pad * k_pad];
    for r in 0..rows {
        out[r * k_pad..r * k_pad + k].copy_from_slice(&f32_src[r * k..(r + 1) * k]);
    }
    out
}

/// Read a 2D weight matrix `[K, M]` (GGUF dims `[k, rows]`) and upload it padded (`k -> k_pad`,
/// `rows -> rows_pad`) as Q8_0 or packed F16 for the `qwen4_mm` WMMA kernel (e.g. Qwen3VL `n_ff = 4304 -> 4320`).
#[cfg(feature = "vulkan")]
fn upload_mat_f16(gpu: &Gpu, g: &Gguf, keep: &mut Vec<Buf>, name: &str, k_pad: usize, rows_pad: usize) -> Result<(VitW, u32, u32)> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("mmproj missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown type")?).context("unmapped type")?;
    let mut f32_src = vec![0.0f32; k * rows];
    dequant_row(canon, g.tensor_bytes(name)?, &mut f32_src);
    let w = upload_f16_mat(gpu, keep, k, rows, k_pad, rows_pad, &f32_src)?;
    Ok((w, rows_pad as u32, k_pad as u32))
}

/// Upload a row-major F32 `[k, rows]` matrix (`f32_src[r * k + j]`), zero-padded to `(k_pad, rows_pad)`,
/// as Q8_0 (`Q4_MM_Q8`: int8 codes + per-block F16 scales) or packed F16 (`Q4_MM_F16`).
#[cfg(feature = "vulkan")]
fn upload_f16_mat(gpu: &Gpu, keep: &mut Vec<Buf>, k: usize, rows: usize, k_pad: usize, rows_pad: usize, f32_src: &[f32]) -> Result<VitW> {
    if vit_weights_q8() {
        let padded = pad_mat_f32(f32_src, k, rows, k_pad, rows_pad);
        let (codes, params) = crate::cohere_asr_gpu::quantize_q8_0_rows(&padded, rows_pad, k_pad);
        let ci = keep.len();
        for bytes in [bytemuck::cast_slice(&codes), bytemuck::cast_slice(&params)] {
            let b = gpu.alloc((bytes.len() as u64).max(4))?;
            gpu.write_buf(&b, bytes)?;
            keep.push(b);
        }
        return Ok(VitW { ci, fmt: Q4_MM_Q8 });
    }
    let mut f16_dst = vec![0u16; k_pad * rows_pad];
    for r in 0..rows {
        for j in 0..k {
            f16_dst[r * k_pad + j] = half::f16::from_f32(f32_src[r * k + j]).to_bits();
        }
    }
    let b = gpu.alloc((f16_dst.len() as u64 * 2).max(4))?;
    gpu.write_buf(&b, bytemuck::cast_slice(&f16_dst))?;
    keep.push(b);
    Ok(VitW { ci: keep.len() - 1, fmt: Q4_MM_F16 })
}

/// GGUF stores MuseGlimmer Q/K rows (and biases) in interleaved RoPE order `(2k, 2k+1)`; the
/// NeoX half-split kernels need `(k, k + d_head/2)`. `row_stride` is 1 for biases, `k` for weights.
#[cfg(feature = "vulkan")]
fn unpermute_interleaved_to_neox(src: &[f32], dst: &mut [f32], n_head: usize, d_head: usize, row_stride: usize) {
    let half = d_head / 2;
    for h in 0..n_head {
        for k in 0..half {
            let (g0, g1) = ((h * d_head + 2 * k) * row_stride, (h * d_head + 2 * k + 1) * row_stride);
            let (n0, n1) = ((h * d_head + k) * row_stride, (h * d_head + k + half) * row_stride);
            dst[n0..n0 + row_stride].copy_from_slice(&src[g0..g0 + row_stride]);
            dst[n1..n1 + row_stride].copy_from_slice(&src[g1..g1 + row_stride]);
        }
    }
}

/// Zero-masked border bilinear position table lookup for MuseGlimmer (`_get_pos_emb_layout`):
/// neighbours that fall outside the `pos_h x pos_w` table contribute weight 0 instead of being clamped.
fn glimmer_pos_row(cfg: &VisionConfig, table: &[f32], pos_h: usize, pos_w: usize, row: usize, col: usize, gh: usize, gw: usize, out: &mut [f32]) {
    let e = cfg.n_embd;
    let (ri, ci) = if cfg.use_ij_pos_encoding { (row, col) } else { (col, row) };
    let hy = (ri as f32 + 0.5) * (pos_h as f32 / gh as f32) - 0.5;
    let wx = (ci as f32 + 0.5) * (pos_w as f32 / gw as f32) - 0.5;
    let (yf, xf) = (hy.floor() as isize, wx.floor() as isize);
    let (dy, dx) = (hy - yf as f32, wx - xf as f32);
    let ok = |v: isize, n: usize| v >= 0 && (v as usize) < n;
    let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let (yu, xu) = (clamp(yf, pos_h), clamp(xf, pos_w));
    let (ycu, xcu) = (clamp(yf + 1, pos_h), clamp(xf + 1, pos_w));
    let w = [
        if ok(yf, pos_h) && ok(xf, pos_w) { (1.0 - dy) * (1.0 - dx) } else { 0.0 },
        if ok(yf, pos_h) && ok(xf + 1, pos_w) { (1.0 - dy) * dx } else { 0.0 },
        if ok(yf + 1, pos_h) && ok(xf, pos_w) { dy * (1.0 - dx) } else { 0.0 },
        if ok(yf + 1, pos_h) && ok(xf + 1, pos_w) { dy * dx } else { 0.0 },
    ];
    let rows = [yu * pos_w + xu, yu * pos_w + xcu, ycu * pos_w + xu, ycu * pos_w + xcu];
    for (i, out_v) in out.iter_mut().enumerate().take(e) {
        *out_v = (0..4).map(|s| w[s] * table[rows[s] * e + i]).sum();
    }
}

/// MuseGlimmer window-tile permutation: raster `(r, c)` rows are grouped into `pos_h x pos_w`
/// (partial at the borders) windows, each window a contiguous `[seg_start, seg_end)` range.
/// Returns `(perm, inv_perm, seg_bounds)` where `perm[p] = raster row of window row p`.
fn glimmer_window_perm(pos_h: usize, pos_w: usize, gh: usize, gw: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = gh * gw;
    let mut perm = Vec::with_capacity(n);
    let mut seg_bounds = vec![0u32; n * 2];
    for wr in (0..gh).step_by(pos_h.max(1)) {
        for wc in (0..gw).step_by(pos_w.max(1)) {
            let seg_start = perm.len();
            for r in wr..(wr + pos_h).min(gh) {
                for c in wc..(wc + pos_w).min(gw) {
                    perm.push((r * gw + c) as u32);
                }
            }
            let seg_end = perm.len();
            for p in seg_start..seg_end {
                seg_bounds[p * 2] = seg_start as u32;
                seg_bounds[p * 2 + 1] = seg_end as u32;
            }
        }
    }
    let mut inv_perm = vec![0u32; n];
    for (p, &orig) in perm.iter().enumerate() {
        inv_perm[orig as usize] = p as u32;
    }
    (perm, inv_perm, seg_bounds)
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
    /// `p_post_ffn` with the *next* layer's `ln1` fused (`do_ln`), so layers `>= 1` skip their `ln1` dispatch.
    p_post_ffn_ln: Option<usize>,
    i_dn_b: usize,
    i_ls2: Option<usize>,
    /// W8A8 int8 GEMM pipelines (`gemm_kq_wmma`, Q8_0 weights × per-32-block int8 activations) for
    /// `qkv` (1 fused or 3 split pipes), `o` and `up`; the wide-K `dn` keeps the F16 kernel.
    i8: Option<VitLayerI8>,
}

#[derive(Clone, Copy)]
struct VitLayerI8 {
    qkv: [usize; 3],
    qkv_n: u32,
    o: usize,
    up: usize,
    dn: Option<usize>,
    /// Fused `p_post_attn` + `ln2` + per-32-block Q8_0 directly into `i_act`/`i_asc`.
    p_post_attn_q8: usize,
    /// Fused `p_post_ffn` + next layer's `ln1` + per-32-block Q8_0 directly into `i_act`/`i_asc`.
    p_post_ffn_ln_q8: Option<usize>,
}

/// MuseGlimmer-only pipelines and scratch (windowed attention, pixel shuffle, 3-layer adapter, RMS norm).
#[cfg(feature = "vulkan")]
struct GlimmerViT {
    p_attn_win: usize,
    p_pixshuffle: usize,
    pi_mm0: usize,
    p_mm0_gelu: usize,
    has_mm0_b: bool,
    pi_mm1: usize,
    p_mm1_gelu: usize,
    has_mm1_b: bool,
    pi_mm2: usize,
    p_mm2_bias: Option<usize>,
    p_rms: usize,
    i_inv_perm: usize,
    i_seg: usize,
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
    use_cohere_attn: bool,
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
    /// Default `(bm, bn)` for the `pipe_q4_mm` ViT GEMMs; N-tile-major grids when `swap_grid`.
    mm_tiles: (u32, u32),
    swap_grid: bool,
    /// W8A8: activation quantization pipes for the `xn_f16` / `mid_f16` inputs (None when only F16 activations run).
    p_quant: Option<(usize, usize, u32)>,
    glimmer: Option<GlimmerViT>,
}

#[cfg(feature = "vulkan")]
impl VisionEncoder {
    pub fn open(mmproj_path: &Path, gpu: &Gpu) -> Result<Self> {
        if !gpu.coopmat.supported {
            bail!("VisionEncoder requires cooperative matrices (AMD WMMA or Intel XMX)");
        }
        let g = Gguf::open(mmproj_path).with_context(|| format!("open mmproj {}", mmproj_path.display()))?;
        let cfg = VisionConfig::from_gguf(&g)?;
        let is_glimmer = cfg.arch == VisionArch::MuseGlimmer;
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let dh = cfg.d_head;
        #[cfg(not(target_os = "macos"))]
        if use_vit_wmma(gpu) {
            crate::cohere_asr_gpu::check_asr_device(gpu)?;
            anyhow::ensure!((64..=96).contains(&dh) && dh % 4 == 0 && e == nh*dh,
                "unsupported Wave32 vision head layout: {nh} heads of width {dh}");
        }
        if !use_vit_wmma(gpu) {
            // Generic `VIT_OP_ATTN_BIDIR_F16` covers `d_head <= 96` (`ATTN_SD`) and packs F16 pairs.
            anyhow::ensure!(
                dh >= 2 && dh <= 96 && dh % 2 == 0 && e == nh * dh,
                "unsupported vision head layout: {nh} heads of width {dh} (generic attention needs an even d_head <= 96)"
            );
        }
        let ff_pad = cfg.n_ff_pad;
        let m_dim = e * cfg.n_merge * cfg.n_merge;
        let ad_pad = cfg.adapter_dim.max(1).next_multiple_of(32);
        // Widest merged-token scratch column count (adapter / projection outputs).
        let merged_cols = m_dim.max(ad_pad).max(cfg.proj_dim);
        let max_pos = match cfg.arch {
            VisionArch::Qwen3Vl => {
                let p2 = cfg.patch_size * cfg.patch_size;
                let base_pos = (768 / cfg.patch_size) * (768 / cfg.patch_size);
                cfg.max_pixels.div_ceil(p2).max(base_pos)
            }
            VisionArch::Inkling2v => (920 / cfg.patch_size) * (920 / cfg.patch_size) + 1, // 2117
            VisionArch::MuseGlimmer => cfg.max_image_tokens * cfg.n_merge * cfg.n_merge, // 16384 by default
        };
        let max_merged = match cfg.arch {
            VisionArch::MuseGlimmer => cfg.max_image_tokens,
            _ => max_pos / (cfg.n_merge * cfg.n_merge) + 1,
        };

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
        if is_glimmer {
            // MuseGlimmer interpolates a `pos_emb_h x pos_emb_w` table with zero-masked borders on the CPU.
            anyhow::ensure!(
                pos_tokens == cfg.pos_emb_h * cfg.pos_emb_w,
                "MuseGlimmer v.position_embd.weight tokens {pos_tokens} != {}x{}",
                cfg.pos_emb_h,
                cfg.pos_emb_w
            );
        } else if pos_tokens == 0 || pos_side == 0 {
            bail!("v.position_embd.weight has no position tokens: len {} < n_embd {e}", pos_embd.len());
        } else if pos_side * pos_side != pos_tokens {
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

        // Patch conv weights `[e, k_patch_pad]` (Q8_0 or F16) for the CoopMat GPU patch embedding.
        let k_patch = 3 * cfg.patch_size * cfg.patch_size;
        let k_patch_pad = k_patch.next_multiple_of(32);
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
        let c_patch = upload_f16_mat(gpu, &mut keep, k_patch, e, k_patch_pad, e, &patch_w)?;
        let i_patch_b = if let Some(ref pb) = patch_b {
            upload_f32_pad(gpu, &mut keep, pb, e)?
        } else {
            i_dummy
        };
        let i_h = alloc(&mut keep, max_pos * e * 4)?;
        let i_xn_f16 = alloc(&mut keep, (max_pos * e.max(k_patch_pad)).max(max_merged * m_dim.max(merged_cols)) * 2)?;
        // Unioned big f32 scratch: fused QKV [max_pos, 3*E] OR ffn_up [max_pos, ff_pad] OR adapter out [max_merged, merged_cols]
        let i_big = alloc(&mut keep, (max_pos * (3 * e).max(ff_pad)).max(max_merged * merged_cols) * 4)?;
        let head_bytes = if use_vit_wmma(gpu) { dh.next_multiple_of(32)*2 } else { dh*4 };
        let i_q = alloc(&mut keep, nh * max_pos * head_bytes)?;
        let i_k = alloc(&mut keep, nh * max_pos * head_bytes)?;
        let i_v = alloc(&mut keep, nh * max_pos * head_bytes)?;
        // Unioned mid f16 scratch: attn_f16 [max_pos, E] OR ffn_mid_f16 [max_pos, ff_pad] OR mm_mid_f16 [max_merged, merged_cols]
        let i_mid_f16 = alloc(&mut keep, (max_pos * ff_pad).max(max_merged * m_dim.max(merged_cols)) * 2)?;
        // Unioned sub f32 scratch: attn_out/ffn_down [max_pos, E] OR separate Q slice in inkling2v
        let i_sub = alloc(&mut keep, max_pos * e * 4)?;
        let i_v_in = if cfg.arch == VisionArch::Inkling2v { alloc(&mut keep, max_pos * e * 4)? } else { i_dummy };
        let i_pos_2d = alloc(&mut keep, max_pos * 2 * 4)?;
        let i_mm_out = alloc(&mut keep, max_merged * cfg.proj_dim * 4)?;
        let i_inv_perm = alloc(&mut keep, max_pos * 4)?;
        let i_seg = alloc(&mut keep, max_pos * 2 * 4)?;
        // W8A8 activations: int8 codes + per-32-block scales for one GEMM input at a time (`K = e` only).
        // W8A8 stays RDNA-only: on the Intel XMX 8x16x32 path it measured slower than W8A16 for the
        // real Q8_0 mmproj (1120x840 encode 4.04 s vs 3.43 s warm), so Intel keeps Q8_0 weights + F16 acts.
        let use_i8 = vit_weights_mode() == VisionW8::W8a8 && gpu.coop_mat_i8_rdna3 && e % 256 == 0;
        let i8_k_max = if use_i8 && ff_pad % 256 == 0 { e.max(ff_pad) } else { e };
        let i_act = alloc(&mut keep, max_pos * i8_k_max)?;
        let i_asc = alloc(&mut keep, max_pos * (i8_k_max / 32) * 4)?;

        let push_p = |pipes: &mut Vec<Pipe>, p: Pipe| -> usize {
            pipes.push(p);
            pipes.len() - 1
        };
        const VIT_MM_TILE: u32 = if cfg!(target_os = "macos") { 64 } else { 128 };
        // N-tile-major grid (`SWAP_GRID`) keeps one weight block in L2 across its N tiles: Wave32
        // uses 128x64 tiles (measured 2-3x over 128x128 on the Glimmer ViT GEMMs), Intel Xe 128x128
        // (its XMX `qwen4_mm` path honours SWAP_GRID too). Metal ignores the spec constant.
        let swap_ok = !cfg!(target_os = "macos")
            && std::env::var("LUNATIC_VISION_SWAP").map(|v| v != "0").unwrap_or(true);
        let (mm_bm, mm_bn, swap_grid) = if use_vit_wmma(gpu) {
            (128u32, 64u32, swap_ok)
        } else {
            (VIT_MM_TILE, VIT_MM_TILE, swap_ok)
        };
        let mk_mm = |pipes: &mut Vec<Pipe>, keep: &[Buf], w: VitW, x_f16: usize, y_f32: usize| -> Result<usize> {
            let params = if w.fmt == Q4_MM_Q8 { &keep[w.ci + 1] } else { &keep[i_dummy] };
            let p = pipe_q4_mm_acc_grid(gpu, w.fmt, true, 0, mm_bm, mm_bn, false, swap_grid, &keep[w.ci], params, &keep[x_f16], &keep[y_f32], &keep[i_dummy], &keep[i_dummy])?;
            Ok(push_p(pipes, p))
        };        let mk_mm_i8 = |pipes: &mut Vec<Pipe>, keep: &[Buf], w: VitW, y_f32: usize| -> Result<usize> {
            let p = kernels::inkling::pipe_gemm_kq(gpu, quant::Canonical::Q8, &keep[w.ci], &keep[w.ci + 1], &keep[i_act], &keep[i_asc], &keep[y_f32])?;
            Ok(push_p(pipes, p))
        };
        let p_quant_xn = then_pipe(use_i8, || Ok(push_p(&mut pipes, pipe_vit_op(gpu, VIT_OP_QUANT_Q8, &keep[i_xn_f16], &keep[i_act], &keep[i_asc], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?)))?;
        let p_quant_mid = then_pipe(use_i8, || Ok(push_p(&mut pipes, pipe_vit_op(gpu, VIT_OP_QUANT_Q8, &keep[i_mid_f16], &keep[i_act], &keep[i_asc], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?)))?;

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

        // Coopmat bidirectional attention (Cohere encoder op, 64/96/160 head dims, optional window
        // bounds in b4): AMD RDNA Wave32 WMMA, and Intel Arc XMX for Muse Glimmer (d_head = 96).
        // Metal also reports 8-row tiles, but uses vit_ops for Glimmer RoPE and attention.
        let use_cohere_attn = use_vit_wmma(gpu)
            || (!cfg!(target_os = "macos") && is_glimmer && gpu.coopmat.f16_m == 8);
        let p_attn = push_p(
            &mut pipes,
            if use_cohere_attn {
                use kernels::cohere_asr::{pipe_cohere_op_spec, COHERE_OP_ENC_ATTN};
                let dummy = &keep[i_dummy];
                pipe_cohere_op_spec(gpu, COHERE_OP_ENC_ATTN, dh.next_multiple_of(32) as u32, 64,
                    &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16], dummy, dummy, dummy)?
            } else if is_glimmer {
                // Non-coopmat fallback: generic `vit_ops` op 2 with `pc.a3` + `b4` window bounds.
                pipe_vit_op(gpu, VIT_OP_ATTN_BIDIR_F16, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16], &keep[i_seg], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?
            } else if gpu.coopmat.supported {
                pipe_vit_fa_xmx(gpu, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16])?
            } else {
                // b4 carries optional window bounds (`pc.a3`); `i_seg` is a harmless empty stand-in for other architectures.
                pipe_vit_op(gpu, VIT_OP_ATTN_BIDIR_F16, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16], &keep[i_seg], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?
            },
        );
        // MuseGlimmer: same attention with per-row `[seg_start, seg_end)` window bounds in b4.
        let p_attn_win = if is_glimmer {
            if use_cohere_attn {
                use kernels::cohere_asr::{pipe_cohere_op_spec, COHERE_OP_ENC_ATTN};
                let dummy = &keep[i_dummy];
                Some(push_p(
                    &mut pipes,
                    pipe_cohere_op_spec(gpu, COHERE_OP_ENC_ATTN, dh.next_multiple_of(32) as u32, 64,
                        &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_mid_f16], &keep[i_seg], dummy, dummy)?,
                ))
            } else {
                Some(p_attn)
            }
        } else {
            None
        };

        // Upload all ViT layers
        let mut layers: Vec<VitLayer> = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let pfx = |s: &str| format!("v.blk.{il}.{s}");
            let i_ln1_w = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln1.weight"))?, e)?;
            let i_ln1_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln1.bias"))?, e)?;
            let i_ln2_w = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln2.weight"))?, e)?;
            let i_ln2_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ln2.bias"))?, e)?;

            let qkv = if is_glimmer {
                // GGUF keeps Q/K rows (and biases) in interleaved RoPE order; fuse Q, K, V into
                // one `[e, 3e]` F16 matrix with NeoX half-split Q/K rows for the WMMA RoPE kernel.
                let read_f16_mat = |name: &str, out: &mut Vec<f32>| -> Result<(usize, usize)> {
                    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("mmproj missing {name}"))?;
                    let (k, rows) = (t.dims[0] as usize, t.dims.get(1).copied().unwrap_or(1) as usize);
                    let canon = Canonical::from_ggml(t.ty.context("unknown type")?).context("unmapped type")?;
                    out.resize(k * rows, 0.0);
                    dequant_row(canon, g.tensor_bytes(name)?, out);
                    Ok((k, rows))
                };
                let mut tmp = Vec::new();
                let (w, b_cat) = if has_tensor(&g, &pfx("attn_qkv.weight")) {
                    let (k, rows) = read_f16_mat(&pfx("attn_qkv.weight"), &mut tmp)?;
                    anyhow::ensure!(k == e && rows == 3 * e, "{} has unexpected shape [{k}, {rows}]", pfx("attn_qkv.weight"));
                    let mut b_cat = read_f32_tensor(&g, &pfx("attn_qkv.bias"))?;
                    anyhow::ensure!(b_cat.len() == 3 * e, "attn_qkv.bias has {} entries, expected {}", b_cat.len(), 3 * e);
                    for part in 0..2 {
                        let (ws, bs) = (tmp[part * e * e..(part + 1) * e * e].to_vec(), b_cat[part * e..(part + 1) * e].to_vec());
                        unpermute_interleaved_to_neox(&ws, &mut tmp[part * e * e..(part + 1) * e * e], nh, dh, e);
                        unpermute_interleaved_to_neox(&bs, &mut b_cat[part * e..(part + 1) * e], nh, dh, 1);
                    }
                    (tmp, b_cat)
                } else {
                    let mut w = vec![0.0f32; e * 3 * e];
                    let mut b_cat = vec![0.0f32; 3 * e];
                    for (part, wname, bname, neox) in [
                        (0, "attn_q.weight", "attn_q.bias", true),
                        (1, "attn_k.weight", "attn_k.bias", true),
                        (2, "attn_v.weight", "attn_v.bias", false),
                    ] {
                        let (k, rows) = read_f16_mat(&pfx(wname), &mut tmp)?;
                        anyhow::ensure!(k == e && rows == e, "{} has unexpected shape [{k}, {rows}]", pfx(wname));
                        let dst = &mut w[part * e * e..(part + 1) * e * e];
                        if neox {
                            unpermute_interleaved_to_neox(&tmp, dst, nh, dh, e);
                        } else {
                            dst.copy_from_slice(&tmp);
                        }
                        let b = read_f32_tensor(&g, &pfx(bname))?;
                        let bdst = &mut b_cat[part * e..(part + 1) * e];
                        if neox {
                            unpermute_interleaved_to_neox(&b, bdst, nh, dh, 1);
                        } else {
                            bdst.copy_from_slice(&b);
                        }
                    }
                    (w, b_cat)
                };
                let ci = upload_f16_mat(gpu, &mut keep, e, 3 * e, e, 3 * e, &w)?;
                let i_b_cat = upload_f32_pad(gpu, &mut keep, &b_cat, 3 * e)?;
                let pi = mk_mm(&mut pipes, &keep, ci, i_xn_f16, i_big)?;
                (VitQkv::Fused { pi }, i_b_cat, vec![ci])
            } else if has_tensor(&g, &pfx("attn_qkv.weight")) {
                let (ci, _, _) = upload_mat_f16(gpu, &g, &mut keep, &pfx("attn_qkv.weight"), e, 3 * e)?;
                let i_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("attn_qkv.bias"))?, 3 * e)?;
                let pi = mk_mm(&mut pipes, &keep, ci, i_xn_f16, i_big)?;
                (VitQkv::Fused { pi }, i_b, vec![ci])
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
                (VitQkv::Split { pi_q, pi_k, pi_v }, i_b_cat, vec![cq, ck, cv])
            };
            let (qkv, i_qkv_b, qkv_w) = qkv;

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
            let i8 = then_pipe(use_i8, || -> Result<VitLayerI8> {
                // Split Q/K/V share one quantized input (`i_xn_f16`); the fused form runs one GEMM.
                let (qkv_pipes, y): (Vec<usize>, Vec<usize>) = match (&qkv, &qkv_w) {
                    (VitQkv::Fused { .. }, _) => (vec![mk_mm_i8(&mut pipes, &keep, qkv_w[0], i_big)?], vec![i_big]),
                    _ => (vec![
                        mk_mm_i8(&mut pipes, &keep, qkv_w[0], i_sub)?,
                        mk_mm_i8(&mut pipes, &keep, qkv_w[1], i_big)?,
                        mk_mm_i8(&mut pipes, &keep, qkv_w[2], i_v_in)?,
                    ], vec![i_sub, i_big, i_v_in]),
                };
                let _ = y;
                let dn = if ff_pad % 256 == 0 {
                    Some(mk_mm_i8(&mut pipes, &keep, cdn, i_sub)?)
                } else {
                    None
                };
                Ok(VitLayerI8 {
                    qkv: [qkv_pipes[0], *qkv_pipes.get(1).unwrap_or(&0), *qkv_pipes.get(2).unwrap_or(&0)],
                    qkv_n: qkv_pipes.len() as u32,
                    o: mk_mm_i8(&mut pipes, &keep, co, i_sub)?,
                    up: mk_mm_i8(&mut pipes, &keep, cup, i_big)?,
                    dn,
                    p_post_attn_q8: 0,
                    p_post_ffn_ln_q8: None,
                })
            })?;
            let i_dn_b = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ffn_down.bias"))?, e)?;
            let i_ls2 = if has_tensor(&g, &pfx("ls2.weight")) {
                Some(upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, &pfx("ls2.weight"))?, e)?)
            } else {
                None
            };
            // This layer's `ln1` doubles as the fused pre-norm of the previous layer's FFN residual add.
            if let Some(prev) = layers.last_mut() {
                let ls2 = prev.i_ls2.unwrap_or(i_dummy);
                prev.p_post_ffn_ln = Some(push_p(
                    &mut pipes,
                    pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[prev.i_dn_b], &keep[ls2], &keep[i_ln1_w], &keep[i_ln1_b], &keep[i_xn_f16], &keep[i_dummy])?,
                ));
                if let Some(prev_i8) = prev.i8.as_mut() {
                    prev_i8.p_post_ffn_ln_q8 = Some(push_p(
                        &mut pipes,
                        pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[prev.i_dn_b], &keep[ls2], &keep[i_ln1_w], &keep[i_ln1_b], &keep[i_act], &keep[i_asc])?,
                    ));
                }
            }

            let p_ln1 = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_LAYERNORM_F16, &keep[i_h], &keep[i_ln1_w], &keep[i_ln1_b], &keep[i_xn_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            // The coopmat attention kernel (`COHERE_OP_ENC_ATTN`, RDNA WMMA and Intel Arc XMX for
            // Muse Glimmer) reads F16 head-major Q/K/V, written by `vit_rope_wmma.comp`.
            let p_rope = match &qkv {
                VitQkv::Fused { .. } => push_p(
                    &mut pipes,
                    if use_cohere_attn {
                        kernels::vision::pipe_vit_rope_f16(gpu, &keep[i_big], &keep[i_qkv_b], &keep[i_pos_2d], &keep[i_dummy], &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_dummy])?
                    } else {
                        pipe_vit_op(gpu, VIT_OP_BIAS_ROPE_QKV, &keep[i_big], &keep[i_qkv_b], &keep[i_pos_2d], &keep[i_dummy], &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_dummy])?
                    },
                ),
                VitQkv::Split { .. } => push_p(
                    &mut pipes,
                    if use_cohere_attn {
                        kernels::vision::pipe_vit_rope_f16(gpu, &keep[i_sub], &keep[i_big], &keep[i_v_in], &keep[i_qkv_b], &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_pos_2d])?
                    } else {
                        pipe_vit_op(gpu, VIT_OP_BIAS_ROPE_QKV, &keep[i_sub], &keep[i_big], &keep[i_v_in], &keep[i_qkv_b], &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_pos_2d])?
                    },
                ),
            };
            let ls1_b = i_ls1.unwrap_or(i_dummy);
            let p_post_attn = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[i_o_b], &keep[ls1_b], &keep[i_ln2_w], &keep[i_ln2_b], &keep[i_xn_f16], &keep[i_dummy])?,
            );
            let mut i8 = i8;
            if let Some(i8_mut) = i8.as_mut() {
                i8_mut.p_post_attn_q8 = push_p(
                    &mut pipes,
                    pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[i_o_b], &keep[ls1_b], &keep[i_ln2_w], &keep[i_ln2_b], &keep[i_act], &keep[i_asc])?,
                );
            }
            let p_gelu = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_up_b], &keep[i_mid_f16], &keep[i_act], &keep[i_asc], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let ls2_b = i_ls2.unwrap_or(i_dummy);
            let p_post_ffn = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_LS_RES_LN_F16, &keep[i_h], &keep[i_sub], &keep[i_dn_b], &keep[ls2_b], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );

            layers.push(VitLayer {
                qkv, pi_o, has_ls1: i_ls1.is_some(), pi_up, pi_dn, has_ls2: i_ls2.is_some(),
                p_ln1, p_rope, p_post_attn, p_gelu, p_post_ffn, p_post_ffn_ln: None, i_dn_b, i_ls2, i8,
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
            // Built as `GlimmerViT` below; the generic two-layer projector fields alias its pipelines.
            VisionArch::MuseGlimmer => ("", None, "", None),
        };
        let opt_bias = |gpu: &Gpu, keep: &mut Vec<Buf>, bn: &str, len: usize| -> Result<usize> {
            if has_tensor(&g, bn) { upload_f32_pad(gpu, keep, &read_f32_tensor(&g, bn)?, len) } else { Ok(i_dummy) }
        };
        let glimmer = if is_glimmer {
            let (fc2_name, proj_name) = if has_tensor(&g, "mm.1.weight") {
                ("mm.1.weight", if has_tensor(&g, "mm.model.projection.weight") { "mm.model.projection.weight" } else { "mm.2.weight" })
            } else {
                ("mm.2.weight", if has_tensor(&g, "mm.model.projection.weight") { "mm.model.projection.weight" } else { "mm.4.weight" })
            };
            let proj_bias = |keep: &mut Vec<Buf>, name: &str| -> Result<usize> {
                if has_tensor(&g, name) { upload_f32_pad(gpu, keep, &read_f32_tensor(&g, name)?, cfg.proj_dim) } else { Ok(i_dummy) }
            };
            // F16 flows: shuffle -> i_mid_f16 -> mm0 -> i_xn_f16 -> mm1 -> i_mid_f16 -> mm2 -> i_big -> i_mm_out.
            let p_pixshuffle = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_PIXSHUFFLE_F16, &keep[i_xn_f16], &keep[i_mid_f16], &keep[i_inv_perm], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let c_mm0 = upload_mat_f16(gpu, &g, &mut keep, "mm.0.weight", m_dim, ad_pad)?.0;
            let pi_mm0 = mk_mm(&mut pipes, &keep, c_mm0, i_mid_f16, i_big)?;
            let i_mm0_b = opt_bias(gpu, &mut keep, "mm.0.bias", ad_pad)?;
            let p_mm0_gelu = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_mm0_b], &keep[i_xn_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let c_mm1 = upload_mat_f16(gpu, &g, &mut keep, fc2_name, ad_pad, ad_pad)?.0;
            let pi_mm1 = mk_mm(&mut pipes, &keep, c_mm1, i_xn_f16, i_big)?;
            let i_mm1_b = opt_bias(gpu, &mut keep, &fc2_name.replace(".weight", ".bias"), ad_pad)?;
            let p_mm1_gelu = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_mm1_b], &keep[i_mid_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let c_mm2 = upload_mat_f16(gpu, &g, &mut keep, proj_name, ad_pad, cfg.proj_dim)?.0;
            let pi_mm2 = mk_mm(&mut pipes, &keep, c_mm2, i_mid_f16, i_big)?;
            let i_mm2_b = proj_bias(&mut keep, &proj_name.replace(".weight", ".bias"))?;
            let p_mm2_bias = if i_mm2_b != i_dummy {
                Some(push_p(
                    &mut pipes,
                    pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_mm2_b], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
                ))
            } else {
                None
            };
            let p_rms = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_RMSNORM_F32, &keep[i_big], &keep[i_mm_out], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            Some(GlimmerViT {
                p_attn_win: p_attn_win.expect("WMMA windowed attention"),
                p_pixshuffle, pi_mm0, p_mm0_gelu, has_mm0_b: i_mm0_b != i_dummy, pi_mm1, p_mm1_gelu,
                has_mm1_b: i_mm1_b != i_dummy, pi_mm2, p_mm2_bias, p_rms, i_inv_perm, i_seg,
            })
        } else {
            None
        };
        let (pi_mm0, p_mm0_gelu, pi_mm1, p_mm1_bias) = if let Some(gl) = glimmer.as_ref() {
            // MuseGlimmer owns a 3-layer adapter (`GlimmerViT`); alias its pipelines into the generic fields.
            (gl.pi_mm0, gl.p_mm0_gelu, gl.pi_mm2, None)
        } else {
            let c_mm0 = upload_mat_f16(gpu, &g, &mut keep, mm0_name, m_dim, m_dim)?.0;
            let pi_mm0 = mk_mm(&mut pipes, &keep, c_mm0, i_xn_f16, i_big)?;
            let i_mm0_b = match mm0_b_name {
                Some(bn) if has_tensor(&g, bn) => upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, bn)?, m_dim)?,
                _ => i_dummy,
            };
            let p_mm0_gelu = push_p(
                &mut pipes,
                pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_big], &keep[i_mm0_b], &keep[i_mid_f16], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?,
            );
            let c_mm1 = upload_mat_f16(gpu, &g, &mut keep, mm1_name, m_dim, cfg.proj_dim)?.0;
            let pi_mm1 = mk_mm(&mut pipes, &keep, c_mm1, i_mid_f16, i_mm_out)?;
            let p_mm1_bias = if let Some(bn) = mm1_b_name.filter(|bn| has_tensor(&g, bn)) {
                let ib = upload_f32_pad(gpu, &mut keep, &read_f32_tensor(&g, bn)?, cfg.proj_dim)?;
                let p = pipe_vit_op(gpu, VIT_OP_BIAS_GELU_F16, &keep[i_mm_out], &keep[ib], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?;
                Some(push_p(&mut pipes, p))
            } else {
                None
            };
            (pi_mm0, p_mm0_gelu, pi_mm1, p_mm1_bias)
        };

        g.advise_dontneed();
        Ok(Self {
            cfg, max_pos, k_patch_pad, has_patch_bias, pos_embd, pos_side, cls_embd,
            keep, pipes, pi_patch, p_patch_add, layers, p_pre_ln, p_attn, use_cohere_attn, p_post_ln, p_merge,
            pi_mm0, p_mm0_gelu, pi_mm1, p_mm1_bias,
            i_h, i_xn_f16, i_pos_2d, i_mm_out,
            mm_tiles: (mm_bm, mm_bn), swap_grid,
            p_quant: p_quant_xn.zip(p_quant_mid).map(|(xn, mid)| (xn, mid, vit_int8_min_tokens())),
            glimmer,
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
        if let Some(gl) = self.glimmer.as_ref() {
            let (_, inv_perm, seg) = glimmer_window_perm(self.cfg.pos_emb_h, self.cfg.pos_emb_w, ny_p, nx_p);
            gpu.write_buf(&self.keep[gl.i_inv_perm], bytemuck::cast_slice(&inv_perm[..n_pos]))?;
            gpu.write_buf(&self.keep[gl.i_seg], bytemuck::cast_slice(&seg[..n_pos * 2]))?;
        }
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
        let (mm_bm, mm_bn) = self.mm_tiles;
        let swap_grid = self.swap_grid;
        // W8A8 int8 GEMMs for large images: quantize the F16 input per 32-block, then `gemm_kq_wmma` (64x64 tiles).
        let (p_quant, i8_min) = self.p_quant.map_or((None, u32::MAX), |(xn, mid, min)| (Some((xn, mid)), min));
        let use_i8 = n32 >= i8_min;
        let add_quant = |pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>, p: Option<usize>, k: u32| {
            if let Some(p) = p {
                add2(pushes, meta, p, q4_op_push(VIT_OP_QUANT_Q8, k, 0, 0, 0, 0, 0.0, 0.0), 1, n32, true);
            }
        };
        let add_mm_i8 = |pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>, pi: usize, m: u32, k: u32, bar: bool| {
            let pc = kernels::inkling::PcGemm { n_rows: m, n_blocks: k / 256, n_tok: n32, pad: 0 };
            pushes.push(bytemuck::bytes_of(&pc).to_vec());
            meta.push((pi, m.div_ceil(64), n32.div_ceil(64), 1, bar));
        };
        let add_mm = |pushes: &mut Vec<Vec<u8>>, meta: &mut Vec<(usize, u32, u32, u32, bool)>, pi: usize, m: u32, n: u32, k: u32, bar: bool| {
            let pc = PcQ4Mm { m, n, k, split_k: 1, hc: 1 };
            pushes.push(bytemuck::bytes_of(&pc).to_vec());
            let (gx, gy) = if swap_grid { (n.div_ceil(mm_bn), m.div_ceil(mm_bm)) } else { (m.div_ceil(mm_bm), n.div_ceil(mm_bn)) };
            meta.push((pi, gx, gy, 1, bar));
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
        for (il, lyr) in self.layers.iter().enumerate() {
            // Layers >= 1 take their `ln1` from the previous FFN's fused `post_ffn_ln`.
            if il == 0 {
                add2(&mut pushes, &mut meta, lyr.p_ln1, q4_op_push(VIT_OP_LAYERNORM_F16, e, 0, 0, 0, 0, eps, 0.0), 1, n32, true);
            }
            match (use_i8, &lyr.i8, &lyr.qkv) {
                (true, Some(i8), _) => {
                    // Layers >= 1 already have `i_act`/`i_asc` quantized by the previous layer's `p_post_ffn_ln_q8`.
                    if il == 0 {
                        add_quant(&mut pushes, &mut meta, p_quant.map(|(xn, _)| xn), e);
                    }
                    if i8.qkv_n == 1 {
                        add_mm_i8(&mut pushes, &mut meta, i8.qkv[0], 3 * e, e, true);
                    } else {
                        for (qi, &pi) in i8.qkv[..i8.qkv_n as usize].iter().enumerate() {
                            add_mm_i8(&mut pushes, &mut meta, pi, e, e, qi == 0);
                        }
                    }
                }
                (_, _, VitQkv::Fused { pi }) => add_mm(&mut pushes, &mut meta, *pi, 3 * e, n32, e, true),
                (_, _, VitQkv::Split { pi_q, pi_k, pi_v }) => {
                    add_mm(&mut pushes, &mut meta, *pi_q, e, n32, e, true);
                    add_mm(&mut pushes, &mut meta, *pi_k, e, n32, e, false);
                    add_mm(&mut pushes, &mut meta, *pi_v, e, n32, e, false);
                }
            }
            add2(&mut pushes, &mut meta, lyr.p_rope, q4_op_push(VIT_OP_BIAS_ROPE_QKV, n32, nh, dh, e, u32::from(is_inkling), self.cfg.rope_base, 0.0), nh, n32, true);
            // MuseGlimmer: windowed layers attend to their `[seg_start, seg_end)` range only.
            let windowed = self.glimmer.as_ref().filter(|_| {
                !self.cfg.is_full_layer.get(il).copied().unwrap_or((il + 1) % 4 == 0 || il + 1 == self.layers.len())
            });
            let (attn_pipe, attn_pc, rows) = if self.use_cohere_attn {
                let dbg_nowin = std::env::var_os("VIT_DBG_NOWIN").is_some();
                let win = if dbg_nowin { 0 } else { u32::from(windowed.is_some()) };
                (if win != 0 { windowed.map_or(self.p_attn, |gl| gl.p_attn_win) } else { self.p_attn },
                    kernels::cohere_asr::cohere_push(n32, nh, dh, 0, win, 0, attn_scale, 0.0), 32)
            } else if self.glimmer.is_some() {
                // Non-coopmat fallback: generic `vit_ops` op 2 covers D=96 + `pc.a3` window bounds.
                (self.p_attn, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, u32::from(windowed.is_some()), 0, attn_scale, 0.0), 8)
            } else {
                (self.p_attn, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, u32::from(windowed.is_some()), 0, attn_scale, 0.0),
                    if gpu.coopmat.supported { 64 } else { 8 })
            };
            add2(&mut pushes, &mut meta, attn_pipe, attn_pc, n32.div_ceil(rows), nh, true);
            match (use_i8, &lyr.i8) {
                (true, Some(i8)) => {
                    add_quant(&mut pushes, &mut meta, p_quant.map(|(_, mid)| mid), e);
                    add_mm_i8(&mut pushes, &mut meta, i8.o, e, e, true);
                }
                _ => add_mm(&mut pushes, &mut meta, lyr.pi_o, e, n32, e, true),
            }
            match (use_i8, &lyr.i8) {
                (true, Some(i8)) => {
                    // Fused residual + ln2 + per-32-block Q8_0 directly into `i_act`/`i_asc`.
                    add2(&mut pushes, &mut meta, i8.p_post_attn_q8, q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, 1, u32::from(lyr.has_ls1), 1, 1, eps, 0.0), 1, n32, true);
                    add_mm_i8(&mut pushes, &mut meta, i8.up, ff_pad, e, true);
                }
                _ => {
                    add2(&mut pushes, &mut meta, lyr.p_post_attn, q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, 1, u32::from(lyr.has_ls1), 1, 0, eps, 0.0), 1, n32, true);
                    add_mm(&mut pushes, &mut meta, lyr.pi_up, ff_pad, n32, e, true);
                }
            }
            if let (true, Some(i8)) = (use_i8, &lyr.i8) {
                if let Some(dn_pi) = i8.dn {
                    // Fused bias + GELU + per-32-block Q8_0 directly into i_act/i_asc (zero F16 round-trip).
                    add2(&mut pushes, &mut meta, lyr.p_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, ff_pad, 1, use_erf, 0, 1, 0.0, 0.0), (ff_pad / 32).div_ceil(8), n32, true);
                    add_mm_i8(&mut pushes, &mut meta, dn_pi, e, ff_pad, true);
                } else {
                    add2(&mut pushes, &mut meta, lyr.p_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, ff_pad, 1, use_erf, 0, 0, 0.0, 0.0), (ff_pad / 2).div_ceil(256), n32, true);
                    add_mm(&mut pushes, &mut meta, lyr.pi_dn, e, n32, ff_pad, true);
                }
            } else {
                add2(&mut pushes, &mut meta, lyr.p_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, ff_pad, 1, use_erf, 0, 0, 0.0, 0.0), (ff_pad / 2).div_ceil(256), n32, true);
                add_mm(&mut pushes, &mut meta, lyr.pi_dn, e, n32, ff_pad, true);
            }
            if let (true, Some(p_q8)) = (use_i8, lyr.i8.as_ref().and_then(|i8| i8.p_post_ffn_ln_q8)) {
                add2(&mut pushes, &mut meta, p_q8, q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, 1, u32::from(lyr.has_ls2), 1, 1, eps, 0.0), 1, n32, true);
            } else {
                let (p_ffn, do_ln) = lyr.p_post_ffn_ln.map_or((lyr.p_post_ffn, 0), |p| (p, 1));
                add2(&mut pushes, &mut meta, p_ffn, q4_op_push(VIT_OP_BIAS_LS_RES_LN_F16, e, 1, u32::from(lyr.has_ls2), do_ln, 0, eps, 0.0), 1, n32, true);
            }
        }

        if let Some(p_pln) = self.p_post_ln {
            add2(&mut pushes, &mut meta, p_pln, q4_op_push(VIT_OP_LAYERNORM_F16, e, 0, 0, 0, 0, eps, 0.0), 1, n32, true);
        }
        if let Some(p_mrg) = self.p_merge {
            add2(&mut pushes, &mut meta, p_mrg, q4_op_push(VIT_OP_MERGE_F16, e, nx_p as u32, nx as u32, 1, 0, 0.0, 0.0), (m_dim / 2).div_ceil(256), n_merged, true);
        }

        if let Some(gl) = self.glimmer.as_ref() {
            // MuseGlimmer: pixel shuffle -> 3-layer erf-GELU adapter -> weightless RMS norm.
            let ad_pad = self.cfg.adapter_dim.max(1).next_multiple_of(32) as u32;
            add2(&mut pushes, &mut meta, gl.p_pixshuffle, q4_op_push(VIT_OP_PIXSHUFFLE_F16, e, nx_p as u32, nx as u32, 0, 0, 0.0, 0.0), e.div_ceil(256), n_merged, true);
            add_mm(&mut pushes, &mut meta, gl.pi_mm0, ad_pad, n_merged, m_dim, true);
            add2(&mut pushes, &mut meta, gl.p_mm0_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, ad_pad, u32::from(gl.has_mm0_b), 1, 0, 0, 0.0, 0.0), ad_pad.div_ceil(512), n_merged, true);
            add_mm(&mut pushes, &mut meta, gl.pi_mm1, ad_pad, n_merged, ad_pad, true);
            add2(&mut pushes, &mut meta, gl.p_mm1_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, ad_pad, u32::from(gl.has_mm1_b), 1, 0, 0, 0.0, 0.0), ad_pad.div_ceil(512), n_merged, true);
            add_mm(&mut pushes, &mut meta, gl.pi_mm2, self.cfg.proj_dim as u32, n_merged, ad_pad, true);
            if let Some(p_mb) = gl.p_mm2_bias {
                let pd = self.cfg.proj_dim as u32;
                add2(&mut pushes, &mut meta, p_mb, q4_op_push(VIT_OP_BIAS_GELU_F16, pd, 1, 0, 1, 0, 0.0, 0.0), pd.div_ceil(512), n_merged, true);
            }
            add2(&mut pushes, &mut meta, gl.p_rms, q4_op_push(VIT_OP_RMSNORM_F32, self.cfg.proj_dim as u32, 0, 0, 0, 0, self.cfg.text_rms_eps, 0.0), 1, n_merged, true);
        } else {
            // 2-layer multimodal projector MLP (`mm0 -> GELU -> mm1`)
            let mm0_has_bias = u32::from(self.cfg.arch == VisionArch::Qwen3Vl);
            add_mm(&mut pushes, &mut meta, self.pi_mm0, m_dim, n_merged, m_dim, true);
            add2(&mut pushes, &mut meta, self.p_mm0_gelu, q4_op_push(VIT_OP_BIAS_GELU_F16, m_dim, mm0_has_bias, use_erf, 0, 0, 0.0, 0.0), (m_dim / 2).div_ceil(256), n_merged, true);
            add_mm(&mut pushes, &mut meta, self.pi_mm1, self.cfg.proj_dim as u32, n_merged, m_dim, true);
            if let Some(p_mb) = self.p_mm1_bias {
                add2(&mut pushes, &mut meta, p_mb, q4_op_push(VIT_OP_BIAS_GELU_F16, self.cfg.proj_dim as u32, 1, 0, 1, 0, 0.0, 0.0), (self.cfg.proj_dim as u32 / 2).div_ceil(256), n_merged, true);
            }
        }

        let items: Vec<Item> = meta
            .iter()
            .zip(pushes.iter())
            .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
            .collect();
        // Split large ViT passes (e.g. 50L Glimmer at >= 4096 patches) into ~64-dispatch
        // submissions on Linux Vulkan so a single CS stays well under amdgpu's 2 s lockup timeout.
        let gpu_secs = if cfg!(not(target_os = "macos")) && items.len() > 64 && n_patches >= 2048 {
            let mut total = 0.0f64;
            for chunk in items.chunks(64) {
                total += gpu.run_items(chunk, 1)?;
            }
            total
        } else {
            gpu.run_items(&items, 1)?
        };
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
        // MuseGlimmer builds its own window-ordered `pos_init` below; skip the 4096-square table.
        let pos_grid = if self.cfg.arch == VisionArch::MuseGlimmer {
            Vec::new()
        } else {
            self.interp_pos_embd(nx_p, ny_p, align_corners)
        };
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
            VisionArch::MuseGlimmer => {
                // Window-tile order keeps every `pos_h x pos_w` window contiguous (`[seg_start, seg_end)` K/V),
                // with the zero-masked border position row added on the CPU before `pre_ln`.
                let (perm, _, _) = glimmer_window_perm(self.cfg.pos_emb_h, self.cfg.pos_emb_w, ny_p, nx_p);
                let n_pos = nx_p * ny_p;
                let mut patches_f16 = vec![0u16; n_pos * kp];
                let mut pos_init = vec![0.0f32; n_pos * e];
                let mut pos_wh = Vec::with_capacity(n_pos * 2);
                for (p, &orig) in perm.iter().enumerate() {
                    let (y, x) = ((orig / nx_p as u32) as usize, (orig % nx_p as u32) as usize);
                    pack_one(y, x, &mut patches_f16[p * kp..(p + 1) * kp]);
                    glimmer_pos_row(&self.cfg, &self.pos_embd, self.cfg.pos_emb_h, self.cfg.pos_emb_w, y, x, ny_p, nx_p, &mut pos_init[p * e..(p + 1) * e]);
                    // NeoX half-split RoPE reads the pair as (first-quarter, second-quarter) = (width, height), 1-indexed.
                    pos_wh.push(x as u32 + 1);
                    pos_wh.push(y as u32 + 1);
                }
                (patches_f16, pos_init, pos_wh)
            }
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
        let mut max_end = 0usize;
        for (name, dims, ty) in tensors {
            put_str(&mut b, name);
            put_u32(&mut b, dims.len() as u32);
            for &d in dims {
                put_u64(&mut b, d);
            }
            put_u32(&mut b, *ty);
            put_u64(&mut b, 0);
            if let Some(gt) = gguf::GgufType::from_u32(*ty) {
                max_end = max_end.max(gt.nbytes(dims) as usize);
            }
        }
        let data_start = b.len().div_ceil(32) * 32;
        b.resize(data_start + max_end, 0);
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
