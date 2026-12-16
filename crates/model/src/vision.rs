//! Vulkan XMX Cooperative Matrix Vision Encoder (`mmproj-F16.gguf` / `BF16` / `F32`)
//! supporting:
//! - `qwen3vl_merger` (Qwen4-35B-A3B, Qwen3.8-27B): 27-layer ViT (`1152`, 16H×72D, Vision 2D M-RoPE, 2×2 merger)
//! - `inkling2v` (Inkling-2-Mini): 23-layer ViT (`1024`, 16H×64D, CLS + LayerScale + 2D RoPE + 2×2 patch merge)

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use image::GenericImageView;
use kernels::qwen4::*;
use kernels::vision::*;
use quant::{dequant_row, Canonical};
use std::path::Path;
use vk::{Buf, Gpu, Item, Pipe};

pub use crate::vision_input::*;

fn read_f32_tensor(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("mmproj missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn has_tensor(g: &Gguf, name: &str) -> bool {
    g.tensors.iter().any(|t| t.name == name)
}

/// Upload a 2D weight matrix `[K, M]` (GGUF dims `[k, rows]`) as packed F16 (`Q4_MM_F16`),
/// padding `k -> k_pad` and `rows -> rows_pad` with zeros when needed (e.g. Qwen3VL `n_ff = 4304 -> 4320`).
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

fn upload_f32_pad(gpu: &Gpu, keep: &mut Vec<Buf>, data: &[f32], pad_len: usize) -> Result<usize> {
    let mut v = vec![0.0f32; pad_len.max(data.len()).max(1)];
    v[..data.len()].copy_from_slice(data);
    let b = gpu.alloc((v.len() * 4) as u64)?;
    gpu.write_buf(&b, bytemuck::cast_slice(&v))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

enum VitQkv {
    Fused { pi: usize },
    Split { pi_q: usize, pi_k: usize, pi_v: usize },
}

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

impl VisionEncoder {
    pub fn open(mmproj_path: &Path, gpu: &Gpu) -> Result<Self> {
        if !gpu.coopmat.supported {
            bail!("VisionEncoder requires VK_KHR_cooperative_matrix (Intel Xe2/Xe3 XMX)");
        }
        let g = Gguf::open(mmproj_path).with_context(|| format!("open mmproj {}", mmproj_path.display()))?;
        let cfg = VisionConfig::from_gguf(&g)?;
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let dh = cfg.d_head;
        let ff_pad = cfg.n_ff_pad;
        let m_dim = e * cfg.n_merge * cfg.n_merge;
        let max_pos = match cfg.arch {
            VisionArch::Qwen3Vl => (768 / cfg.patch_size) * (768 / cfg.patch_size), // 2304
            VisionArch::Inkling2v => (920 / cfg.patch_size) * (920 / cfg.patch_size) + 1, // 2117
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
        let pos_tokens = pos_embd.len() / e;
        let pos_side = (pos_tokens as f64).sqrt().round() as usize;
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
        let i_q = alloc(&mut keep, nh * max_pos * dh * 4)?;
        let i_k = alloc(&mut keep, nh * max_pos * dh * 4)?;
        let i_v = alloc(&mut keep, nh * max_pos * dh * 4)?;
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
            if gpu.coopmat.supported {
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
        let processor = PatchProcessor {
            cfg: &self.cfg, pos_embd: &self.pos_embd, pos_side: self.pos_side,
            cls_embd: self.cls_embd.as_deref(), k_patch_pad: self.k_patch_pad,
        };
        let (w, h, rgb_f32) = processor.preprocess(&img, orig_w as usize, orig_h as usize);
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
        let (patches_f16, pos_init, pos_2d) = processor.pack_patches_and_pos(&rgb_f32, w, nx_p, ny_p);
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
            let attn_gx = if gpu.coopmat.supported { n32.div_ceil(64) } else { n32.div_ceil(8) };
            add2(&mut pushes, &mut meta, self.p_attn, q4_op_push(VIT_OP_ATTN_BIDIR_F16, n32, nh, dh, 0, 0, attn_scale, 0.0), attn_gx, nh, true);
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
}
