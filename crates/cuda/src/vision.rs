//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a` Blackwell) Vision Encoder (`mmproj`)
//! supporting BOTH:
//! - **`Qwen3Vl`** (`Qwen4-35B-A3B`, `Qwen3.5` / `Qwen3.6` / `Qwen3.8`): 27L ViT (`E=1152, 16H×72D`,
//!   Vision 2D M-RoPE, 2×2 spatial merge, 2-layer GELU projector).
//! - **`Inkling2v`** (`Inkling-2-Mini`): 23L ViT (`E=1024, 16H×64D`, CLS + `pre_ln` + LayerScale +
//!   2D Normal RoPE + 2×2 patch merge + 2-layer exact-erf GELU projector).
//!
//! Features:
//! - Zero-conversion F16 padded weight loading (~200–350 ms cold start)
//! - GPU-native RGB8 patch packing + bilinear `pos_embd` interpolation (8× less H2D traffic)
//! - 128×128×32 double-buffered `cp.async.cg` `HMMA.16816` GEMMs with fused bias+GELU epilogues
//! - Double-buffered register-only-softmax Tensor-Core FlashAttention-2 (`Dh=64` & `Dh=72`)
//! - Per-resolution CUDA Graph capture (`GraphExec`)

use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use model::vision::{
    has_tensor, preprocess_image_rgb8, read_f32_tensor, EncodedImage, VisionArch, VisionConfig,
};
use quant::{dequant_row, Canonical};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::cohere_asr::{alloc_buf, resolve_asr_device, upload_bytes_buf, upload_f32_buf};
use crate::params::AsrOpArgs;
use crate::qwen4::PinnedStage;
use crate::runtime::{Context, DeviceBuffer, Graph, GraphExec, Kernels, LaunchConfig, Stream};

/// Upload a 2D weight matrix `[K, M]` (GGUF dims `[k, rows]`) as packed F16, zero-padding to `(k_pad, rows_pad)`.
/// Uses raw byte row-copy when the source tensor is already F16 (avoiding F16->F32->F16 roundtrip).
fn upload_vit_mat_f16(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    g: &Gguf,
    name: &str,
    k_pad: usize,
    rows_pad: usize,
) -> Result<usize> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("mmproj missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let raw = g.tensor_bytes(name)?;
    if canon == Canonical::F16 {
        if k == k_pad && rows == rows_pad {
            return upload_bytes_buf(keep, ctx, raw);
        }
        let mut dst = vec![0u8; rows_pad * k_pad * 2];
        if k == k_pad {
            dst[..rows * k * 2].copy_from_slice(&raw[..rows * k * 2]);
        } else {
            let src_stride = k * 2;
            let dst_stride = k_pad * 2;
            for r in 0..rows {
                dst[r * dst_stride..r * dst_stride + src_stride]
                    .copy_from_slice(&raw[r * src_stride..(r + 1) * src_stride]);
            }
        }
        return upload_bytes_buf(keep, ctx, &dst);
    }
    let mut f32_src = vec![0.0f32; k * rows];
    dequant_row(canon, raw, &mut f32_src);
    let mut f16_dst = vec![0u16; k_pad * rows_pad];
    for r in 0..rows {
        for j in 0..k {
            f16_dst[r * k_pad + j] = half::f16::from_f32(f32_src[r * k + j]).to_bits();
        }
    }
    upload_bytes_buf(keep, ctx, bytemuck::cast_slice(&f16_dst))
}

fn upload_f32_pad_buf(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    data: &[f32],
    pad_len: usize,
) -> Result<usize> {
    let mut v = vec![0.0f32; pad_len.max(data.len()).max(1)];
    v[..data.len()].copy_from_slice(data);
    upload_f32_buf(keep, ctx, &v)
}

enum VitQkvCuda {
    Fused { w: usize, b: usize },
    Split { wq: usize, bq: usize, wk: usize, bk: usize, wv: usize, bv: usize },
}

struct VitLayerCuda {
    ln1_w: usize,
    ln1_b: usize,
    qkv: VitQkvCuda,
    wo: usize,
    wo_b: usize,
    ls1: Option<usize>,
    ln2_w: usize,
    ln2_b: usize,
    up_w: usize,
    up_b: usize,
    dn_w: usize,
    dn_b: usize,
    ls2: Option<usize>,
}

pub struct VisionEncoderCuda {
    pub cfg: VisionConfig,
    pub gpu_mem_bytes: u64,
    pub device_name: String,

    max_pos: usize,
    max_rgb_bytes: usize,
    k_patch_pad: usize,
    d_pad: usize,
    pos_side: usize,
    has_cls: bool,

    _ctx: Context,
    stream: Stream,
    kernels: Kernels,
    keep: Vec<DeviceBuffer>,
    h_rgb: PinnedStage,
    h_mm_out: PinnedStage,

    // Static weights & GPU preprocessing tables
    i_pos_embd: usize,
    i_cls_embd: Option<usize>,
    i_norm_params: usize,
    i_patch_w: usize,
    i_patch_b: Option<usize>,
    pre_ln: Option<(usize, usize)>,
    layers: Vec<VitLayerCuda>,
    post_ln: Option<(usize, usize)>,
    i_mm0_w: usize,
    i_mm0_b: Option<usize>,
    i_mm1_w: usize,
    i_mm1_b: Option<usize>,

    // Scratch buffers
    i_rgb_u8: usize,
    i_h: usize,        // [max_pos, E] F32
    i_xn_f16: usize,   // max([max_pos, max(E, k_patch_pad)], [max_merged, m_dim]) F16
    i_big_f16: usize,  // max([max_pos, 3*E], [max_pos, ff_pad], [max_merged, m_dim]) F16
    i_q: usize,        // [H, max_pos, d_pad] F16
    i_k: usize,        // [H, max_pos, d_pad] F16
    i_v: usize,        // [H, max_pos, d_pad] F16
    i_mid_f16: usize,  // max([max_pos, E], [max_pos, ff_pad], [max_merged, m_dim]) F16
    i_sub_f32: usize,  // [max_pos, E] F32
    i_k_f16: Option<usize>, // Inkling2v split K [max_pos, E] F16
    i_v_f16: Option<usize>, // Inkling2v split V [max_pos, E] F16
    i_pos_2d: usize,   // [max_pos * 2] u32
    i_mm_out: usize,   // [max_merged, proj_dim] F32

    // Per-(rw, rh, nx_p, ny_p) CUDA Graph cache
    graphs: HashMap<(usize, usize, usize, usize), GraphExec>,
}

impl VisionEncoderCuda {
    pub fn open(mmproj_path: &Path, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let g = Gguf::open(mmproj_path)
            .with_context(|| format!("open mmproj {}", mmproj_path.display()))?;
        let cfg = VisionConfig::from_gguf(&g)?;
        ensure!(
            cfg.d_head == 64 || cfg.d_head == 72,
            "VisionEncoderCuda expects d_head in {{64, 72}}, got {}",
            cfg.d_head
        );
        ensure!(cfg.n_embd % 32 == 0, "n_embd {} must be divisible by 32", cfg.n_embd);

        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let d_pad = if cfg.d_head == 64 { 64usize } else { 80usize };
        let ff_pad = cfg.n_ff_pad;
        let m_dim = e * cfg.n_merge * cfg.n_merge;
        let (max_pos, max_rgb_bytes) = match cfg.arch {
            VisionArch::Qwen3Vl => ((768 / cfg.patch_size) * (768 / cfg.patch_size), cfg.max_pixels * 3 + 4096),
            VisionArch::Inkling2v => ((920 / cfg.patch_size) * (920 / cfg.patch_size) + 1, (920 * 920) * 3 + 4096),
        };
        let max_merged = max_pos / (cfg.n_merge * cfg.n_merge) + 1;

        // Patch conv weights (sum w0 + w1 for Qwen3VL temporal patch conv on still images)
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
        let pos_tokens = pos_embd.len() / e;
        let pos_side = (pos_tokens as f64).sqrt().round() as usize;
        ensure!(pos_side * pos_side == pos_tokens, "non-square v.position_embd.weight: {pos_tokens}");
        let cls_embd = if has_tensor(&g, "v.class_embd") {
            let mut c = read_f32_tensor(&g, "v.class_embd")?;
            if has_tensor(&g, "v.class_position_embd.weight") {
                let cp = read_f32_tensor(&g, "v.class_position_embd.weight")?;
                for (a, b) in c.iter_mut().zip(cp.iter()) {
                    *a += *b;
                }
            }
            if let Some(ref pb) = patch_b {
                for (a, b) in c.iter_mut().zip(pb.iter()) {
                    *a -= *b;
                }
            }
            Some(c)
        } else {
            None
        };
        let has_cls = cls_embd.is_some();

        let k_patch = 3 * cfg.patch_size * cfg.patch_size;
        let k_patch_pad = k_patch.next_multiple_of(32);
        let mut pw_f16 = vec![0u16; e * k_patch_pad];
        for o in 0..e {
            for j in 0..k_patch {
                pw_f16[o * k_patch_pad + j] = half::f16::from_f32(patch_w[o * k_patch + j]).to_bits();
            }
        }

        let norm_params: [f32; 6] = [
            1.0 / (255.0 * cfg.image_std[0]),
            1.0 / (255.0 * cfg.image_std[1]),
            1.0 / (255.0 * cfg.image_std[2]),
            -cfg.image_mean[0] / cfg.image_std[0],
            -cfg.image_mean[1] / cfg.image_std[1],
            -cfg.image_mean[2] / cfg.image_std[2],
        ];

        let mut keep = Vec::new();
        let i_pos_embd = upload_f32_buf(&mut keep, &ctx, &pos_embd)?;
        let i_cls_embd = cls_embd
            .as_ref()
            .map(|c| upload_f32_buf(&mut keep, &ctx, c))
            .transpose()?;
        let i_norm_params = upload_f32_buf(&mut keep, &ctx, &norm_params)?;
        let i_patch_w = upload_bytes_buf(&mut keep, &ctx, bytemuck::cast_slice(&pw_f16))?;
        let i_patch_b = patch_b
            .as_ref()
            .map(|pb| upload_f32_pad_buf(&mut keep, &ctx, pb, e))
            .transpose()?;
        let pre_ln = if has_tensor(&g, "v.pre_ln.weight") {
            Some((
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.pre_ln.weight")?, e)?,
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.pre_ln.bias")?, e)?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let pfx = |s: &str| format!("v.blk.{il}.{s}");
            let ln1_w = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln1.weight"))?, e)?;
            let ln1_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln1.bias"))?, e)?;
            let qkv = if has_tensor(&g, &pfx("attn_qkv.weight")) {
                VitQkvCuda::Fused {
                    w: upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("attn_qkv.weight"), e, 3 * e)?,
                    b: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_qkv.bias"))?, 3 * e)?,
                }
            } else {
                VitQkvCuda::Split {
                    wq: upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("attn_q.weight"), e, e)?,
                    bq: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_q.bias"))?, e)?,
                    wk: upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("attn_k.weight"), e, e)?,
                    bk: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_k.bias"))?, e)?,
                    wv: upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("attn_v.weight"), e, e)?,
                    bv: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_v.bias"))?, e)?,
                }
            };
            let wo = upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("attn_out.weight"), e, e)?;
            let wo_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_out.bias"))?, e)?;
            let ls1 = if has_tensor(&g, &pfx("ls1.weight")) {
                Some(upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ls1.weight"))?, e)?)
            } else {
                None
            };
            let ln2_w = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln2.weight"))?, e)?;
            let ln2_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln2.bias"))?, e)?;
            let up_w = upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("ffn_up.weight"), e, ff_pad)?;
            let up_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ffn_up.bias"))?, ff_pad)?;
            let dn_w = upload_vit_mat_f16(&mut keep, &ctx, &g, &pfx("ffn_down.weight"), ff_pad, e)?;
            let dn_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ffn_down.bias"))?, e)?;
            let ls2 = if has_tensor(&g, &pfx("ls2.weight")) {
                Some(upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ls2.weight"))?, e)?)
            } else {
                None
            };
            layers.push(VitLayerCuda {
                ln1_w, ln1_b, qkv, wo, wo_b, ls1, ln2_w, ln2_b, up_w, up_b, dn_w, dn_b, ls2,
            });
        }

        let post_ln = if has_tensor(&g, "v.post_ln.weight") {
            Some((
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.post_ln.weight")?, e)?,
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.post_ln.bias")?, e)?,
            ))
        } else {
            None
        };
        let (mm0_name, mm0_b_name, mm1_name, mm1_b_name) = match cfg.arch {
            VisionArch::Qwen3Vl => ("mm.0.weight", Some("mm.0.bias"), "mm.2.weight", Some("mm.2.bias")),
            VisionArch::Inkling2v => ("mm.1.weight", None, "mm.2.weight", None),
        };
        let i_mm0_w = upload_vit_mat_f16(&mut keep, &ctx, &g, mm0_name, m_dim, m_dim)?;
        let i_mm0_b = mm0_b_name
            .filter(|bn| has_tensor(&g, bn))
            .map(|bn| upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, bn)?, m_dim))
            .transpose()?;
        let i_mm1_w = upload_vit_mat_f16(&mut keep, &ctx, &g, mm1_name, m_dim, cfg.proj_dim)?;
        let i_mm1_b = mm1_b_name
            .filter(|bn| has_tensor(&g, bn))
            .map(|bn| upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, bn)?, cfg.proj_dim))
            .transpose()?;
        g.advise_dontneed();

        // Reusable scratch buffers
        let i_rgb_u8 = alloc_buf(&mut keep, &ctx, max_rgb_bytes)?;
        let i_h = alloc_buf(&mut keep, &ctx, max_pos * e * 4)?;
        let i_xn_f16 = alloc_buf(&mut keep, &ctx, (max_pos * e.max(k_patch_pad)).max(max_merged * m_dim) * 2)?;
        let i_big_f16 = alloc_buf(&mut keep, &ctx, (max_pos * (3 * e).max(ff_pad)).max(max_merged * m_dim) * 2)?;
        let i_q = alloc_buf(&mut keep, &ctx, nh * max_pos * d_pad * 2)?;
        let i_k = alloc_buf(&mut keep, &ctx, nh * max_pos * d_pad * 2)?;
        let i_v = alloc_buf(&mut keep, &ctx, nh * max_pos * d_pad * 2)?;
        let i_mid_f16 = alloc_buf(&mut keep, &ctx, (max_pos * ff_pad).max(max_merged * m_dim) * 2)?;
        let i_sub_f32 = alloc_buf(&mut keep, &ctx, max_pos * e * 4)?;
        let (i_k_f16, i_v_f16) = if cfg.arch == VisionArch::Inkling2v {
            (Some(alloc_buf(&mut keep, &ctx, max_pos * e * 2)?), Some(alloc_buf(&mut keep, &ctx, max_pos * e * 2)?))
        } else {
            (None, None)
        };
        let i_pos_2d = alloc_buf(&mut keep, &ctx, max_pos * 2 * 4)?;
        let i_mm_out = alloc_buf(&mut keep, &ctx, max_merged * cfg.proj_dim * 4)?;
        let h_rgb = PinnedStage::alloc(&ctx, max_rgb_bytes);
        let h_mm_out = PinnedStage::alloc(&ctx, max_merged * cfg.proj_dim * 4);

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        eprintln!(
            "VisionEncoderCuda loaded ({device_name} {}, {:?}): {}L ViT (E={}, {}H×{}D, proj={}) {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(),
            cfg.arch,
            cfg.n_layer,
            e,
            nh,
            cfg.d_head,
            cfg.proj_dim,
            gpu_mem_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Self {
            cfg, gpu_mem_bytes, device_name, max_pos, max_rgb_bytes, k_patch_pad, d_pad, pos_side, has_cls,
            _ctx: ctx, stream, kernels, keep, h_rgb, h_mm_out,
            i_pos_embd, i_cls_embd, i_norm_params, i_patch_w, i_patch_b, pre_ln, layers, post_ln,
            i_mm0_w, i_mm0_b, i_mm1_w, i_mm1_b,
            i_rgb_u8, i_h, i_xn_f16, i_big_f16, i_q, i_k, i_v, i_mid_f16, i_sub_f32, i_k_f16, i_v_f16, i_pos_2d, i_mm_out,
            graphs: HashMap::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemm(
        &self,
        out_f16: bool,
        w_idx: usize,
        x_idx: usize,
        out_idx: usize,
        bias_idx: Option<usize>,
        m_rows: usize,
        n_tok: usize,
        k: usize,
        act: u32,
    ) -> Result<()> {
        let mut args = AsrOpArgs {
            b0: self.keep[w_idx].ptr(),
            b1: self.keep[x_idx].ptr(),
            b2: self.keep[out_idx].ptr(),
            b3: bias_idx.map_or(0, |i| self.keep[i].ptr()),
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            ..Default::default()
        };
        let kname = if out_f16 { "vit_gemm_hmma_128x128_f16" } else { "vit_gemm_hmma_128x128_f32" };
        let grid = [(m_rows as u32).div_ceil(128), (n_tok as u32).div_ceil(128), 1];
        unsafe { self.kernels.launch(kname, &LaunchConfig::new(grid, [256, 1, 1], &self.stream), &mut args) }
    }

    fn launch_vit(&self, rw: usize, rh: usize, n_pos: usize, nx_p: usize, ny_p: usize) -> Result<()> {
        let e = self.cfg.n_embd;
        let e32 = e as u32;
        let n32 = n_pos as u32;
        let nh = self.cfg.n_head as u32;
        let dh = self.cfg.d_head as u32;
        let ff_pad = self.cfg.n_ff_pad;
        let m_dim = e * self.cfg.n_merge * self.cfg.n_merge;
        let nx = nx_p / self.cfg.n_merge;
        let ny = ny_p / self.cfg.n_merge;
        let n_merged = nx * ny;
        let eps = self.cfg.eps;
        let gelu_act = if self.cfg.use_erf { 2u32 } else { 1u32 };
        let is_inkling = self.cfg.arch == VisionArch::Inkling2v;
        let fa_kernel = if self.cfg.d_head == 64 { "vit_fa_hmma_d64" } else { "vit_fa_hmma_d72" };
        let attn_scale = 1.0f32 / (self.cfg.d_head as f32).sqrt();

        // 0a. GPU RGB8 normalize + patch pack + 2D RoPE coords + bilinear pos_embd interpolation!
        let mut pack_args = AsrOpArgs {
            b0: self.keep[self.i_rgb_u8].ptr(),
            b1: self.keep[self.i_norm_params].ptr(),
            b2: self.keep[self.i_xn_f16].ptr(),
            b3: self.keep[self.i_pos_2d].ptr(),
            a0: rw as u32,
            a1: rh as u32,
            a2: (nx_p as u32) | ((ny_p as u32) << 16),
            a3: (self.cfg.patch_size as u32) | ((self.cfg.n_merge as u32) << 16),
            a4: (self.k_patch_pad as u32) | ((u32::from(is_inkling)) << 16),
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_rgb8_pack_patches",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pack_args,
            )?;
        }
        let mut pos_args = AsrOpArgs {
            b0: self.keep[self.i_pos_embd].ptr(),
            b1: self.i_cls_embd.map_or(0, |i| self.keep[i].ptr()),
            b2: self.keep[self.i_h].ptr(),
            a0: e32,
            a1: self.pos_side as u32,
            a2: (nx_p as u32) | ((ny_p as u32) << 16),
            a3: (self.cfg.n_merge as u32) | ((u32::from(is_inkling)) << 16),
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_interp_pos_embd",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pos_args,
            )?;
        }

        // 0b. GPU Tensor-Core patch conv + fuse (patch_conv + patch_bias + pos_embd)
        self.launch_gemm(false, self.i_patch_w, self.i_xn_f16, self.i_sub_f32, self.i_patch_b, e, n_pos, self.k_patch_pad, 0)?;
        let mut padd = AsrOpArgs {
            b0: self.keep[self.i_h].ptr(),
            b1: self.keep[self.i_sub_f32].ptr(),
            a0: e32, a1: 0, f0: eps,
            ..Default::default()
        };
        unsafe { self.kernels.launch("vit_bias_ls_res_ln_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut padd)?; }

        if let Some((pw, pb)) = self.pre_ln {
            let mut pln = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[pw].ptr(),
                b2: self.keep[pb].ptr(),
                b3: self.keep[self.i_xn_f16].ptr(),
                a0: e32, a1: 1, f0: eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("vit_layernorm_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut pln)?; }
        }

        // 1. All ViT Transformer blocks (27L Qwen3VL / 23L Inkling2v)
        for (il, lyr) in self.layers.iter().enumerate() {
            if il == 0 {
                let mut ln1 = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[lyr.ln1_w].ptr(),
                    b2: self.keep[lyr.ln1_b].ptr(),
                    b3: self.keep[self.i_xn_f16].ptr(),
                    a0: e32, a1: 0, f0: eps,
                    ..Default::default()
                };
                unsafe { self.kernels.launch("vit_layernorm_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut ln1)?; }
            }
            match &lyr.qkv {
                VitQkvCuda::Fused { w, b } => {
                    self.launch_gemm(true, *w, self.i_xn_f16, self.i_big_f16, Some(*b), 3 * e, n_pos, e, 0)?;
                    let mut rp = AsrOpArgs {
                        b0: self.keep[self.i_big_f16].ptr(),
                        b1: self.keep[self.i_pos_2d].ptr(),
                        b3: self.keep[self.i_q].ptr(),
                        b4: self.keep[self.i_k].ptr(),
                        b5: self.keep[self.i_v].ptr(),
                        a0: n32, a1: nh, a2: dh, a3: self.d_pad as u32, a4: 0,
                        f0: self.cfg.rope_base,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("vit_rope_qkv_f16", &LaunchConfig::new([n32, nh, 1], [128, 1, 1], &self.stream), &mut rp)?; }
                }
                VitQkvCuda::Split { wq, bq, wk, bk, wv, bv } => {
                    let kf = self.i_k_f16.unwrap();
                    let vf = self.i_v_f16.unwrap();
                    self.launch_gemm(true, *wq, self.i_xn_f16, self.i_big_f16, Some(*bq), e, n_pos, e, 0)?;
                    self.launch_gemm(true, *wk, self.i_xn_f16, kf, Some(*bk), e, n_pos, e, 0)?;
                    self.launch_gemm(true, *wv, self.i_xn_f16, vf, Some(*bv), e, n_pos, e, 0)?;
                    let mut rp = AsrOpArgs {
                        b0: self.keep[self.i_big_f16].ptr(),
                        b1: self.keep[kf].ptr(),
                        b2: self.keep[vf].ptr(),
                        b3: self.keep[self.i_q].ptr(),
                        b4: self.keep[self.i_k].ptr(),
                        b5: self.keep[self.i_v].ptr(),
                        b6: self.keep[self.i_pos_2d].ptr(),
                        a0: n32, a1: nh, a2: dh, a3: self.d_pad as u32, a4: 1,
                        f0: self.cfg.rope_base,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("vit_rope_qkv_f16", &LaunchConfig::new([n32, nh, 1], [128, 1, 1], &self.stream), &mut rp)?; }
                }
            }

            // Bidirectional Tensor-Core FlashAttention-2 -> i_mid_f16 [N, E] F16
            let mut fa = AsrOpArgs {
                b0: self.keep[self.i_q].ptr(),
                b1: self.keep[self.i_k].ptr(),
                b2: self.keep[self.i_v].ptr(),
                b3: self.keep[self.i_mid_f16].ptr(),
                a0: n32, a1: nh, f0: attn_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch(fa_kernel, &LaunchConfig::new([n32.div_ceil(64), nh, 1], [128, 1, 1], &self.stream), &mut fa)?; }

            // attn_out GEMM (fused bias!) -> F32 i_sub_f32 -> fused LS + residual + ln2 -> i_xn_f16!
            self.launch_gemm(false, lyr.wo, self.i_mid_f16, self.i_sub_f32, Some(lyr.wo_b), e, n_pos, e, 0)?;
            let mut pa = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_sub_f32].ptr(),
                b3: lyr.ls1.map_or(0, |i| self.keep[i].ptr()),
                b4: self.keep[lyr.ln2_w].ptr(),
                b5: self.keep[lyr.ln2_b].ptr(),
                b6: self.keep[self.i_xn_f16].ptr(),
                a0: e32, a1: 1, f0: eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("vit_bias_ls_res_ln_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut pa)?; }

            // ffn_up GEMM with FUSED bias + GELU -> F16 i_mid_f16
            self.launch_gemm(true, lyr.up_w, self.i_xn_f16, self.i_mid_f16, Some(lyr.up_b), ff_pad, n_pos, e, gelu_act)?;

            // ffn_down GEMM (fused bias!) -> F32 i_sub_f32 -> fused LS + residual + NEXT layer's ln1 (or post_ln)!
            self.launch_gemm(false, lyr.dn_w, self.i_mid_f16, self.i_sub_f32, Some(lyr.dn_b), e, n_pos, ff_pad, 0)?;
            let next_ln = if il + 1 < self.layers.len() {
                Some((self.layers[il + 1].ln1_w, self.layers[il + 1].ln1_b))
            } else {
                self.post_ln
            };
            let mut pf = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_sub_f32].ptr(),
                b3: lyr.ls2.map_or(0, |i| self.keep[i].ptr()),
                b4: next_ln.map_or(0, |(w, _)| self.keep[w].ptr()),
                b5: next_ln.map_or(0, |(_, b)| self.keep[b].ptr()),
                b6: next_ln.map_or(0, |_| self.keep[self.i_xn_f16].ptr()),
                a0: e32, a1: u32::from(next_ln.is_some()), f0: eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("vit_bias_ls_res_ln_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut pf)?; }
        }

        // 2. Spatial merge (Inkling2v only; Qwen3VL is already in (ty, tx, dy, dx) order in i_xn_f16!)
        if is_inkling {
            let mut mg = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_xn_f16].ptr(),
                a0: e32, a1: nx_p as u32, a2: nx as u32, a3: 1,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "vit_merge_f16",
                    &LaunchConfig::new([((4 * e) / 2).div_ceil(256) as u32, n_merged as u32, 1], [256, 1, 1], &self.stream),
                    &mut mg,
                )?;
            }
        }

        // 3. 2-layer Multimodal Projector MLP: `mm0` (fused bias + GELU -> F16) -> `mm1` (fused bias -> F32)!
        self.launch_gemm(true, self.i_mm0_w, self.i_xn_f16, self.i_mid_f16, self.i_mm0_b, m_dim, n_merged, m_dim, gelu_act)?;
        self.launch_gemm(false, self.i_mm1_w, self.i_mid_f16, self.i_mm_out, self.i_mm1_b, self.cfg.proj_dim, n_merged, m_dim, 0)
    }

    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<EncodedImage> {
        let t0 = Instant::now();
        let t_pre = Instant::now();
        let (rw, rh, pw, ph, rgb_u8) = preprocess_image_rgb8(&self.cfg, bytes)?;
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;

        let nx_p = pw / self.cfg.patch_size;
        let ny_p = ph / self.cfg.patch_size;
        let nx = nx_p / self.cfg.n_merge;
        let ny = ny_p / self.cfg.n_merge;
        let n_patches = nx_p * ny_p;
        let n_pos = n_patches + usize::from(self.has_cls);
        ensure!(n_pos <= self.max_pos, "encoded image patches {n_pos} exceeds max_pos {}", self.max_pos);
        ensure!(rgb_u8.len() <= self.max_rgb_bytes, "rgb8 len {} exceeds cap {}", rgb_u8.len(), self.max_rgb_bytes);

        let t_h2d = Instant::now();
        self.h_rgb.as_mut_slice()[..rgb_u8.len()].copy_from_slice(&rgb_u8);
        unsafe {
            self.keep[self.i_rgb_u8].write_from_ptr_async(0, self.h_rgb.as_ptr(), rgb_u8.len(), &self.stream)?;
        }
        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;

        let t_gpu = Instant::now();
        let key = (rw, rh, nx_p, ny_p);
        let use_graph = std::env::var("VIT_NO_GRAPH").ok().as_deref() != Some("1");
        if use_graph {
            if !self.graphs.contains_key(&key) {
                if self.graphs.len() >= 16 {
                    if let Some(old_k) = self.graphs.keys().next().copied() {
                        self.graphs.remove(&old_k);
                    }
                }
                let cap = Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_vit(rw, rh, n_pos, nx_p, ny_p)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.graphs.insert(key, ge);
            }
            self.graphs[&key].launch(&self.stream)?;
        } else {
            self.launch_vit(rw, rh, n_pos, nx_p, ny_p)?;
        }
        self.stream.synchronize()?;
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

        let n_merged = nx * ny;
        let out_bytes = n_merged * self.cfg.proj_dim * 4;
        let dst = &mut self.h_mm_out.as_mut_slice()[..out_bytes];
        self.keep[self.i_mm_out].read(0, dst)?;
        let embds: Vec<f32> = bytemuck::cast_slice(dst).to_vec();

        if std::env::var_os("LUNATIC_PROFILE_VISION").is_some() {
            eprintln!(
                "  [vision cuda prof] {}x{} ({n_pos}p -> {n_merged}t) dec+resize={pre_ms:.1}ms h2d={h2d_ms:.2}ms gpu={gpu_ms:.2}ms total={:.2}ms",
                pw, ph, t0.elapsed().as_secs_f64() * 1e3
            );
        }

        Ok(EncodedImage {
            embds,
            nx,
            ny,
            n_tokens: n_merged,
            is_mrope: self.cfg.arch == VisionArch::Qwen3Vl,
            encode_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}
