//! Native CUDA 24-layer ViT + 2D Axial RoPE + Spatial Merger for `GLM-5.3-Flash` (`model.visual.*`).
//!
//! Lazy-loaded on Rank 0 on first image request (`0 MiB` idle VRAM; `~0.7 GiB` BF16 when active).

use crate::params::*;
use crate::qsc_cuda::QscLinear;
use crate::runtime::{Context as CudaContext, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use image::imageops::FilterType;
use quant::Canonical;
use std::path::Path;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

#[derive(Clone, Debug)]
pub struct Glm5VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub out_hidden_size: usize,
    pub projection_intermediate_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub rms_norm_eps: f32,
    pub swiglu_limit: f32,
    pub rope_theta: f32,
}

impl Glm5VisionConfig {
    pub fn from_dir(dir: &Path) -> Result<Option<Self>> {
        let raw = std::fs::read_to_string(dir.join("config.json"))?;
        let root: serde_json::Value = serde_json::from_str(&raw)?;
        let Some(vc) = root.get("vision_config") else {
            return Ok(None);
        };
        let u = |k: &str, d: usize| vc.get(k).and_then(|v| v.as_u64()).map(|n| n as usize).unwrap_or(d);
        let f = |k: &str, d: f32| vc.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(d);
        let hidden_size = u("hidden_size", 1024);
        let num_heads = u("num_heads", 16);
        let rope_theta = vc
            .pointer("/rope_parameters/rope_theta")
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(10_000.0);
        Ok(Some(Self {
            depth: u("depth", 24),
            hidden_size,
            intermediate_size: u("intermediate_size", 4096),
            num_heads,
            head_dim: hidden_size / num_heads,
            out_hidden_size: u("out_hidden_size", 4096),
            projection_intermediate_size: u("projection_intermediate_size", 10240),
            patch_size: u("patch_size", 14),
            spatial_merge_size: u("spatial_merge_size", 2),
            temporal_patch_size: u("temporal_patch_size", 2),
            rms_norm_eps: f("rms_norm_eps", 1e-5),
            swiglu_limit: f("swiglu_limit", 10.0),
            rope_theta,
        }))
    }
}

pub fn has_glm5_vision(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    let Ok(Some(_)) = Glm5VisionConfig::from_dir(dir) else {
        return false;
    };
    if let Ok(st) = Safetensors::open_dir(dir) {
        st.has("model.visual.patch_embed.proj.weight")
    } else {
        false
    }
}

struct VitBlockGpu {
    norm1: DeviceBuffer,
    qkv: QscLinear,
    qkv_bias: DeviceBuffer,
    q_norm: DeviceBuffer,
    k_norm: DeviceBuffer,
    proj: QscLinear,
    proj_bias: DeviceBuffer,
    norm2: DeviceBuffer,
    gate: QscLinear,
    gate_bias: DeviceBuffer,
    up: QscLinear,
    up_bias: DeviceBuffer,
    down: QscLinear,
    down_bias: DeviceBuffer,
}

pub struct Glm5VisionCuda {
    pub cfg: Glm5VisionConfig,
    patch_in_pad: usize,
    patch_proj: QscLinear,
    patch_bias: DeviceBuffer,
    blocks: Vec<VitBlockGpu>,
    post_ln: DeviceBuffer,
    downsample: QscLinear,
    downsample_bias: DeviceBuffer,
    merger_proj: QscLinear,
    merger_ln_w: DeviceBuffer,
    merger_ln_b: DeviceBuffer,
    merger_gate: QscLinear,
    merger_up: QscLinear,
    merger_down: QscLinear,
    cache: std::sync::Mutex<std::collections::VecDeque<(u64, usize, Vec<u8>, usize)>>,
}

fn fnv1a_bytes(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn read_bf16_vec(st: &Safetensors, name: &str) -> Result<Vec<u8>> {
    let (v, raw) = st.raw(name).with_context(|| format!("missing vision tensor {name}"))?;
    match v.dtype {
        Dtype::Bf16 => Ok(raw.to_vec()),
        Dtype::F32 => {
            let fs: &[f32] = bytemuck::cast_slice(raw);
            let mut out = Vec::with_capacity(fs.len() * 2);
            for &x in fs {
                out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("{name}: unsupported vision dtype {other:?}"),
    }
}

fn upload_bf16(ctx: &CudaContext, st: &Safetensors, name: &str) -> Result<DeviceBuffer> {
    let b = read_bf16_vec(st, name)?;
    let buf = DeviceBuffer::alloc(ctx, b.len().max(4))?;
    buf.write(0, &b)?;
    Ok(buf)
}

fn load_bf16_lin(ctx: &CudaContext, st: &Safetensors, name: &str, rows: usize, cols: usize) -> Result<QscLinear> {
    let b = read_bf16_vec(st, name)?;
    ensure!(b.len() == rows * cols * 2, "{name}: expected {} bytes, got {}", rows * cols * 2, b.len());
    QscLinear::from_host_streams(ctx, Canonical::Bf16, &b, &[], rows, cols, None)
}

impl Glm5VisionCuda {
    pub fn load(ctx: &CudaContext, dir: &Path) -> Result<Self> {
        let cfg = Glm5VisionConfig::from_dir(dir)?
            .ok_or_else(|| anyhow::anyhow!("missing vision_config in {}", dir.display()))?;
        let st = Safetensors::open_dir(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let out_h = cfg.out_hidden_size;
        let m_inter = cfg.projection_intermediate_size;
        let ps = cfg.patch_size;
        let ms = cfg.spatial_merge_size;
        let tps = cfg.temporal_patch_size;

        // patch_embed.proj.weight: [h, 3, tps, ps, ps] -> sum across t=0..tps for static images, pad 3*ps*ps -> 64-aligned
        let raw_pe = st.read_f32("model.visual.patch_embed.proj.weight")?;
        let patch_in = 3 * ps * ps;
        let patch_in_pad = patch_in.next_multiple_of(64);
        ensure!(raw_pe.len() == h * 3 * tps * ps * ps, "patch_embed.proj.weight shape mismatch");
        let mut pe_bf16 = vec![0u8; h * patch_in_pad * 2];
        for o in 0..h {
            for c in 0..3 {
                for py in 0..ps {
                    for px in 0..ps {
                        let mut sum = 0.0f32;
                        for t in 0..tps {
                            let idx = (((o * 3 + c) * tps + t) * ps + py) * ps + px;
                            sum += raw_pe[idx];
                        }
                        let dst_c = (c * ps + py) * ps + px;
                        let off = (o * patch_in_pad + dst_c) * 2;
                        pe_bf16[off..off + 2].copy_from_slice(&bf16::from_f32(sum).to_le_bytes());
                    }
                }
            }
        }
        let patch_proj = QscLinear::from_host_streams(ctx, Canonical::Bf16, &pe_bf16, &[], h, patch_in_pad, None)?;
        let patch_bias = upload_bf16(ctx, &st, "model.visual.patch_embed.proj.bias")?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let bp = format!("model.visual.blocks.{l}");
            blocks.push(VitBlockGpu {
                norm1: upload_bf16(ctx, &st, &format!("{bp}.norm1.weight"))?,
                qkv: load_bf16_lin(ctx, &st, &format!("{bp}.attn.qkv.weight"), 3 * h, h)?,
                qkv_bias: upload_bf16(ctx, &st, &format!("{bp}.attn.qkv.bias"))?,
                q_norm: upload_bf16(ctx, &st, &format!("{bp}.attn.q_norm.weight"))?,
                k_norm: upload_bf16(ctx, &st, &format!("{bp}.attn.k_norm.weight"))?,
                proj: load_bf16_lin(ctx, &st, &format!("{bp}.attn.proj.weight"), h, h)?,
                proj_bias: upload_bf16(ctx, &st, &format!("{bp}.attn.proj.bias"))?,
                norm2: upload_bf16(ctx, &st, &format!("{bp}.norm2.weight"))?,
                gate: load_bf16_lin(ctx, &st, &format!("{bp}.mlp.gate_proj.weight"), inter, h)?,
                gate_bias: upload_bf16(ctx, &st, &format!("{bp}.mlp.gate_proj.bias"))?,
                up: load_bf16_lin(ctx, &st, &format!("{bp}.mlp.up_proj.weight"), inter, h)?,
                up_bias: upload_bf16(ctx, &st, &format!("{bp}.mlp.up_proj.bias"))?,
                down: load_bf16_lin(ctx, &st, &format!("{bp}.mlp.down_proj.weight"), h, inter)?,
                down_bias: upload_bf16(ctx, &st, &format!("{bp}.mlp.down_proj.bias"))?,
            });
        }

        let post_ln = upload_bf16(ctx, &st, "model.visual.post_layernorm.weight")?;

        // downsample.weight: Conv2d [out_h, h, ms, ms] -> permute to [out_h, ms, ms, h] matching view(-1, ms, ms, h)
        let raw_ds = read_bf16_vec(&st, "model.visual.downsample.weight")?;
        let ds_in = ms * ms * h;
        ensure!(raw_ds.len() == out_h * ds_in * 2, "downsample.weight shape mismatch");
        let ds_u16: &[u16] = bytemuck::cast_slice(&raw_ds);
        let mut ds_perm = vec![0u16; out_h * ds_in];
        for o in 0..out_h {
            for sh in 0..ms {
                for sw in 0..ms {
                    for c in 0..h {
                        let src = ((o * h + c) * ms + sh) * ms + sw;
                        let dst = o * ds_in + (sh * ms + sw) * h + c;
                        ds_perm[dst] = ds_u16[src];
                    }
                }
            }
        }
        let downsample = QscLinear::from_host_streams(
            ctx,
            Canonical::Bf16,
            bytemuck::cast_slice(&ds_perm),
            &[],
            out_h,
            ds_in,
            None,
        )?;
        let downsample_bias = upload_bf16(ctx, &st, "model.visual.downsample.bias")?;

        let merger_proj = load_bf16_lin(ctx, &st, "model.visual.merger.proj.weight", out_h, out_h)?;
        let merger_ln_w = upload_bf16(ctx, &st, "model.visual.merger.post_projection_norm.weight")?;
        let merger_ln_b = upload_bf16(ctx, &st, "model.visual.merger.post_projection_norm.bias")?;
        let merger_gate = load_bf16_lin(ctx, &st, "model.visual.merger.gate_proj.weight", m_inter, out_h)?;
        let merger_up = load_bf16_lin(ctx, &st, "model.visual.merger.up_proj.weight", m_inter, out_h)?;
        let merger_down = load_bf16_lin(ctx, &st, "model.visual.merger.down_proj.weight", out_h, m_inter)?;

        Ok(Self {
            cfg,
            patch_in_pad,
            patch_proj,
            patch_bias,
            blocks,
            post_ln,
            downsample,
            downsample_bias,
            merger_proj,
            merger_ln_w,
            merger_ln_b,
            merger_gate,
            merger_up,
            merger_down,
            cache: std::sync::Mutex::new(std::collections::VecDeque::with_capacity(8)),
        })
    }

    /// Preprocess raw PNG/JPEG bytes into `(patches_bf16, cos_f32, sin_f32, n_patches, n_merged)`.
    fn preprocess(&self, img_bytes: &[u8]) -> Result<(Vec<u8>, Vec<f32>, Vec<f32>, usize, usize)> {
        let img = image::load_from_memory(img_bytes).context("decode image")?;
        let unit = (self.cfg.patch_size * self.cfg.spatial_merge_size) as u32; // 28
        let (orig_w, orig_h) = (img.width().max(1), img.height().max(1));
        // Target <= 1024 merged tokens (32x32 merge blocks = 896x896 max area) to keep ViT fast & crisp
        let max_merged = 1024.0f64;
        let area_units = (orig_w as f64 / unit as f64) * (orig_h as f64 / unit as f64);
        let scale = if area_units > max_merged {
            (max_merged / area_units).sqrt()
        } else {
            1.0
        };
        let nw = (((orig_w as f64 * scale) / unit as f64).round().max(1.0) as u32) * unit;
        let nh = (((orig_h as f64 * scale) / unit as f64).round().max(1.0) as u32) * unit;
        let rgb = img.resize_exact(nw, nh, FilterType::CatmullRom).to_rgb8();

        let ps = self.cfg.patch_size;
        let ms = self.cfg.spatial_merge_size;
        let gh = (nh as usize) / ps;
        let gw = (nw as usize) / ps;
        let n_patches = gh * gw;
        let n_merged = n_patches / (ms * ms);

        let mut patches = vec![0u8; n_patches * self.patch_in_pad * 2];
        let hd = self.cfg.head_dim;
        let spatial_dim = hd / 2;
        let half_sp = spatial_dim / 2;
        let inv_freq: Vec<f32> = (0..half_sp)
            .map(|i| 1.0 / self.cfg.rope_theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();
        let mut cos_tbl = vec![0.0f32; n_patches * hd];
        let mut sin_tbl = vec![0.0f32; n_patches * hd];

        let mut p = 0usize;
        for bh in 0..(gh / ms) {
            for bw in 0..(gw / ms) {
                for sh in 0..ms {
                    for sw in 0..ms {
                        let ph = bh * ms + sh;
                        let pw = bw * ms + sw;
                        for c in 0..3 {
                            for py in 0..ps {
                                let y = (ph * ps + py) as u32;
                                for px in 0..ps {
                                    let x = (pw * ps + px) as u32;
                                    let pix = rgb.get_pixel(x, y).0[c] as f32 / 255.0;
                                    let norm = (pix - CLIP_MEAN[c]) / CLIP_STD[c];
                                    let dst_c = (c * ps + py) * ps + px;
                                    let off = (p * self.patch_in_pad + dst_c) * 2;
                                    patches[off..off + 2].copy_from_slice(&bf16::from_f32(norm).to_le_bytes());
                                }
                            }
                        }
                        // 2D Axial RoPE: [h*inv_freq, w*inv_freq] duplicated to full head_dim
                        for i in 0..half_sp {
                            let ah = (ph as f32) * inv_freq[i];
                            let aw = (pw as f32) * inv_freq[i];
                            cos_tbl[p * hd + i] = ah.cos();
                            sin_tbl[p * hd + i] = ah.sin();
                            cos_tbl[p * hd + half_sp + i] = aw.cos();
                            sin_tbl[p * hd + half_sp + i] = aw.sin();
                            cos_tbl[p * hd + spatial_dim + i] = ah.cos();
                            sin_tbl[p * hd + spatial_dim + i] = ah.sin();
                            cos_tbl[p * hd + spatial_dim + half_sp + i] = aw.cos();
                            sin_tbl[p * hd + spatial_dim + half_sp + i] = aw.sin();
                        }
                        p += 1;
                    }
                }
            }
        }
        Ok((patches, cos_tbl, sin_tbl, n_patches, n_merged))
    }

    /// Encode PNG/JPEG image bytes into `[n_merged, out_hidden_size]` BF16 bytes (row-major).
    pub fn encode_image_bytes(
        &self,
        ctx: &CudaContext,
        kernels: &Kernels,
        stream: &Stream,
        img_bytes: &[u8],
    ) -> Result<(Vec<u8>, usize)> {
        let key = fnv1a_bytes(img_bytes);
        if let Ok(c) = self.cache.lock() {
            if let Some((_, _, emb, nt)) = c.iter().find(|(h, len, _, _)| *h == key && *len == img_bytes.len()) {
                return Ok((emb.clone(), *nt));
            }
        }
        let (patches_b, cos_f, sin_f, n_patches, n_merged) = self.preprocess(img_bytes)?;
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let out_h = self.cfg.out_hidden_size;
        let m_inter = self.cfg.projection_intermediate_size;

        let d_patch = DeviceBuffer::alloc(ctx, patches_b.len())?;
        d_patch.write(0, &patches_b)?;
        let d_cos = DeviceBuffer::alloc(ctx, cos_f.len() * 4)?;
        d_cos.write(0, bytemuck::cast_slice(&cos_f))?;
        let d_sin = DeviceBuffer::alloc(ctx, sin_f.len() * 4)?;
        d_sin.write(0, bytemuck::cast_slice(&sin_f))?;

        let d_x = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_norm = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_qkv = DeviceBuffer::alloc(ctx, n_patches * 3 * h * 2)?;
        let d_q = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_k = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_v = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_attn = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_sub = DeviceBuffer::alloc(ctx, n_patches * h * 2)?;
        let d_gate = DeviceBuffer::alloc(ctx, n_patches * inter * 2)?;
        let d_up = DeviceBuffer::alloc(ctx, n_patches * inter * 2)?;
        let d_mid = DeviceBuffer::alloc(ctx, n_patches * inter * 2)?;
        let d_splitk = DeviceBuffer::alloc(ctx, 16 * 1024 * 1024)?;

        let launch_lin = |lin: &QscLinear, inp: u64, out: u64, rows: usize| -> Result<()> {
            lin.launch_prequant_ex(
                kernels,
                stream,
                inp,
                0,
                0,
                out,
                rows,
                0,
                0.0,
                0,
                Some((d_splitk.ptr(), d_splitk.len())),
            )
        };
        let bias_res = |x: u64, bias: u64, res: u64, rows: usize, dim: usize| -> Result<()> {
            let mut a = Glm5VitBiasResArgs {
                bias,
                res,
                x,
                rows: rows as i32,
                dim: dim as i32,
            };
            unsafe {
                kernels.launch(
                    "glm5_vit_bias_res_bf16",
                    &LaunchConfig::new([((rows * dim) as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                    &mut a,
                )
            }
        };

        // 1. Patch embed
        launch_lin(&self.patch_proj, d_patch.ptr(), d_x.ptr(), n_patches)?;
        bias_res(d_x.ptr(), self.patch_bias.ptr(), 0, n_patches, h)?;

        // 2. 24 ViT blocks
        for blk in &self.blocks {
            // norm1 -> qkv -> qk_norm + 2D RoPE -> bidir attn -> proj + bias + res
            let mut n1 = Glm5NormArgs {
                inp: d_x.ptr(),
                weight: blk.norm1.ptr(),
                bias: 0,
                out: d_norm.ptr(),
                rows: n_patches as i32,
                dim: h as i32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            };
            unsafe {
                kernels.launch("glm5_rmsnorm_bf16", &LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], stream), &mut n1)?;
            }
            launch_lin(&blk.qkv, d_norm.ptr(), d_qkv.ptr(), n_patches)?;
            let mut qkr = Glm5VitQkRopeArgs {
                qkv: d_qkv.ptr(),
                qkv_bias: blk.qkv_bias.ptr(),
                q_norm_w: blk.q_norm.ptr(),
                k_norm_w: blk.k_norm.ptr(),
                cos_tbl: d_cos.ptr(),
                sin_tbl: d_sin.ptr(),
                q_out: d_q.ptr(),
                k_out: d_k.ptr(),
                v_out: d_v.ptr(),
                n_patches: n_patches as i32,
                n_heads: self.cfg.num_heads as i32,
                head_dim: self.cfg.head_dim as i32,
                eps: self.cfg.rms_norm_eps,
            };
            unsafe {
                kernels.launch(
                    "glm5_vit_qk_norm_rope_2d",
                    &LaunchConfig::new([n_patches as u32, self.cfg.num_heads as u32, 1], [self.cfg.head_dim as u32, 1, 1], stream),
                    &mut qkr,
                )?;
            }
            let mut aa = Glm5VitAttnArgs {
                q: d_q.ptr(),
                k: d_k.ptr(),
                v: d_v.ptr(),
                out: d_attn.ptr(),
                n_patches: n_patches as i32,
                n_heads: self.cfg.num_heads as i32,
                head_dim: self.cfg.head_dim as i32,
                scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
            };
            unsafe {
                kernels.launch(
                    "glm5_vit_bidir_attn",
                    &LaunchConfig::new([(n_patches as u32).div_ceil(4), self.cfg.num_heads as u32, 1], [self.cfg.head_dim as u32, 1, 1], stream),
                    &mut aa,
                )?;
            }
            launch_lin(&blk.proj, d_attn.ptr(), d_sub.ptr(), n_patches)?;
            bias_res(d_x.ptr(), blk.proj_bias.ptr(), d_sub.ptr(), n_patches, h)?;

            // norm2 -> gate/up + bias -> clamped SwiGLU -> down + bias + res
            let mut n2 = Glm5NormArgs {
                inp: d_x.ptr(),
                weight: blk.norm2.ptr(),
                bias: 0,
                out: d_norm.ptr(),
                rows: n_patches as i32,
                dim: h as i32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            };
            unsafe {
                kernels.launch("glm5_rmsnorm_bf16", &LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], stream), &mut n2)?;
            }
            launch_lin(&blk.gate, d_norm.ptr(), d_gate.ptr(), n_patches)?;
            bias_res(d_gate.ptr(), blk.gate_bias.ptr(), 0, n_patches, inter)?;
            launch_lin(&blk.up, d_norm.ptr(), d_up.ptr(), n_patches)?;
            bias_res(d_up.ptr(), blk.up_bias.ptr(), 0, n_patches, inter)?;
            let mut sw = Glm5ClampedSwigluArgs {
                gate: d_gate.ptr(),
                up: d_up.ptr(),
                out: d_mid.ptr(),
                n_elems: (n_patches * inter) as i32,
                limit: self.cfg.swiglu_limit,
            };
            unsafe {
                kernels.launch(
                    "glm5_clamped_swiglu",
                    &LaunchConfig::new([((n_patches * inter) as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                    &mut sw,
                )?;
            }
            launch_lin(&blk.down, d_mid.ptr(), d_sub.ptr(), n_patches)?;
            bias_res(d_x.ptr(), blk.down_bias.ptr(), d_sub.ptr(), n_patches, h)?;
        }

        // 3. post_layernorm -> downsample (2x2 spatial merge) -> merger (proj + LayerNorm + GELU + SwiGLU MLP)
        let mut pln = Glm5NormArgs {
            inp: d_x.ptr(),
            weight: self.post_ln.ptr(),
            bias: 0,
            out: d_norm.ptr(),
            rows: n_patches as i32,
            dim: h as i32,
            eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        unsafe {
            kernels.launch("glm5_rmsnorm_bf16", &LaunchConfig::new([n_patches as u32, 1, 1], [256, 1, 1], stream), &mut pln)?;
        }

        let d_ds = DeviceBuffer::alloc(ctx, n_merged * out_h * 2)?;
        let d_mp = DeviceBuffer::alloc(ctx, n_merged * out_h * 2)?;
        let d_mln = DeviceBuffer::alloc(ctx, n_merged * out_h * 2)?;
        let d_mg = DeviceBuffer::alloc(ctx, n_merged * m_inter * 2)?;
        let d_mu = DeviceBuffer::alloc(ctx, n_merged * m_inter * 2)?;
        let d_mm = DeviceBuffer::alloc(ctx, n_merged * m_inter * 2)?;
        let d_out = DeviceBuffer::alloc(ctx, n_merged * out_h * 2)?;

        launch_lin(&self.downsample, d_norm.ptr(), d_ds.ptr(), n_merged)?;
        bias_res(d_ds.ptr(), self.downsample_bias.ptr(), 0, n_merged, out_h)?;

        launch_lin(&self.merger_proj, d_ds.ptr(), d_mp.ptr(), n_merged)?;
        let mut mln = Glm5NormArgs {
            inp: d_mp.ptr(),
            weight: self.merger_ln_w.ptr(),
            bias: self.merger_ln_b.ptr(),
            out: d_mln.ptr(),
            rows: n_merged as i32,
            dim: out_h as i32,
            eps: 1e-5,
            _pad: 0,
        };
        unsafe {
            kernels.launch("glm5_layernorm_bf16", &LaunchConfig::new([n_merged as u32, 1, 1], [256, 1, 1], stream), &mut mln)?;
        }
        let mut ga = Glm5VitGeluArgs {
            x: d_mln.ptr(),
            n_elems: (n_merged * out_h) as i32,
            _pad: 0,
        };
        unsafe {
            kernels.launch(
                "glm5_vit_gelu_bf16",
                &LaunchConfig::new([((n_merged * out_h) as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                &mut ga,
            )?;
        }
        launch_lin(&self.merger_gate, d_mln.ptr(), d_mg.ptr(), n_merged)?;
        launch_lin(&self.merger_up, d_mln.ptr(), d_mu.ptr(), n_merged)?;
        let mut msw = Glm5ClampedSwigluArgs {
            gate: d_mg.ptr(),
            up: d_mu.ptr(),
            out: d_mm.ptr(),
            n_elems: (n_merged * m_inter) as i32,
            limit: self.cfg.swiglu_limit,
        };
        unsafe {
            kernels.launch(
                "glm5_clamped_swiglu",
                &LaunchConfig::new([((n_merged * m_inter) as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                &mut msw,
            )?;
        }
        launch_lin(&self.merger_down, d_mm.ptr(), d_out.ptr(), n_merged)?;
        stream.synchronize()?;

        let mut out_bytes = vec![0u8; n_merged * out_h * 2];
        d_out.read(0, &mut out_bytes)?;
        if let Ok(mut c) = self.cache.lock() {
            if c.len() >= 8 {
                c.pop_front();
            }
            c.push_back((key, img_bytes.len(), out_bytes.clone(), n_merged));
        }
        Ok((out_bytes, n_merged))
    }
}
