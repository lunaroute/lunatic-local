//! GGUF vision metadata, image preprocessing and patch order shared by GPU backends.
use anyhow::{bail, Context, Result};
use gguf::Gguf;
use image::imageops::FilterType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionArch {
    Qwen3Vl,
    Inkling2v,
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
}

impl VisionConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let ptype = g
            .meta
            .get_str("clip.projector_type")
            .or_else(|| g.meta.get_str("clip.vision.projector_type"))
            .context("mmproj missing clip.projector_type")?;
        let arch = match ptype {
            "qwen3vl_merger" | "qwen2.5vl_merger" => VisionArch::Qwen3Vl,
            "inkling2v" => VisionArch::Inkling2v,
            other => bail!("unsupported mmproj projector_type: {other}"),
        };
        let n_layer = g.meta.get_u32("clip.vision.block_count").context("missing block_count")? as usize;
        let n_embd = g.meta.get_u32("clip.vision.embedding_length").context("missing embedding_length")? as usize;
        let n_head = g.meta.get_u32("clip.vision.attention.head_count").context("missing head_count")? as usize;
        anyhow::ensure!(n_head != 0 && n_embd != 0 && n_embd % n_head == 0, "invalid vision head dimensions");
        let d_head = n_embd / n_head;
        let n_ff = g.meta.get_u32("clip.vision.feed_forward_length").context("missing feed_forward_length")? as usize;
        let n_ff_pad = n_ff.next_multiple_of(32);
        let proj_dim = g.meta.get_u32("clip.vision.projection_dim").context("missing projection_dim")? as usize;
        let patch_size = g.meta.get_u32("clip.vision.patch_size").context("missing patch_size")? as usize;
        let image_size = g.meta.get_u32("clip.vision.image_size").unwrap_or(768) as usize;
        let n_merge = g.meta.get_u32("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let eps = g.meta.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let mean_v = g.meta.get_f32_array("clip.vision.image_mean").unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let std_v = g.meta.get_f32_array("clip.vision.image_std").unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        anyhow::ensure!(patch_size != 0 && n_merge != 0 && mean_v.len() == 3 && std_v.len() == 3, "invalid patch or channel configuration");
        let image_mean = [mean_v[0], mean_v[1], mean_v[2]];
        let image_std = [std_v[0], std_v[1], std_v[2]];
        let use_erf = arch == VisionArch::Inkling2v;
        // Keep max_pos <= 2305 (768x768 for patch=16 -> 2304 patches = 576 tokens; 640x640..960x960 for patch=20!)
        let max_pixels = match arch {
            VisionArch::Qwen3Vl => 768 * 768,
            VisionArch::Inkling2v => 920 * 920,
        };
        let min_pixels = match arch {
            VisionArch::Qwen3Vl => 64 * 64,
            VisionArch::Inkling2v => 40 * 40,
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
            rope_base: 10_000.0,
            use_erf,
            image_mean,
            image_std,
            max_pixels,
            min_pixels,
        })
    }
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

/// Learned positions are row-major before grouping neighboring patches.
pub struct PatchProcessor<'a> {
    pub cfg: &'a VisionConfig,
    pub pos_embd: &'a [f32],
    pub pos_side: usize,
    pub cls_embd: Option<&'a [f32]>,
    pub k_patch_pad: usize,
}

impl PatchProcessor<'_> {
    pub fn preprocess(&self, img: &image::DynamicImage, orig_w: usize, orig_h: usize) -> (usize, usize, Vec<f32>) {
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
        }
    }

    fn interp_pos_embd(&self, nx_p: usize, ny_p: usize, align_corners: bool) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let side = self.pos_side;
        if nx_p == side && ny_p == side {
            return self.pos_embd.to_vec();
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

    pub fn pack_patches_and_pos(&self, rgb: &[f32], img_w: usize, nx_p: usize, ny_p: usize) -> (Vec<u16>, Vec<f32>, Vec<u32>) {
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
        }
    }
}
