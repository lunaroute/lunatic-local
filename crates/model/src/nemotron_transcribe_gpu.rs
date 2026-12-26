//! Linux Vulkan (AMD RDNA 3/3.5 Wave32 WMMA) engine for **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`**:
//! - **Parallel Expert Encoder (`pee`):** 32L RoPE+QK-Norm ASR Transformer (`d=1280, H=10, Dh=128`)
//!   + 31L RoPE Diarizer Transformer (`d=512, H=8, Dh=64`) + sub-pixel upsample speaker head
//!   + thresholded speaker-ASR fusion + modality projector (`1280 -> 2688`), all F16 GPU weights.
//! - **52-layer Hybrid `nemotron_h_moe` LLM:** reuses [`NemotronHGpu`] for the 23 Mamba-2 + 23
//!   `ReLU^2` MoE (`128E top-6` + shared expert) + 6 NoPE GQA attention trunk, with audio embeddings
//!   spliced into the prompt via `prefill_embeddings` and inline MTP speculative decoding
//!   (`greedy_decode_from_prefill`, exact trunk verification, compact Q4_0 draft head).
//!
//! The CPU calls the NeMo mel frontend (`Nemotron35MelFrontend`), builds the SALM prompt and runs
//! greedy decode until EOS or `max_tokens`. `NEMOTRON_MTP=0` disables the inline MTP block;
//! `NEMOTRON_MTP_DRAFT=1..3` and `NEMOTRON_MTP_VOCAB=N` tune speculative decoding.

use crate::cohere_asr::{CohereTiming, WeightFmt};
use crate::nemotron_h::NemotronHConfig;
use crate::nemotron_h_gpu::NemotronHGpu;
use crate::nemotron_transcribe::{
    build_salm_prompt_parts, resolve_nemotron35_transcribe_paths, Nemotron35MelFrontend,
    NemotronHMoeConfig, PeeBranchConfig, PeeConfig,
};
use anyhow::{bail, ensure, Context as _, Result};
use gguf::{Gguf, GgufType};
use half::f16;
use kernels::nemotron3_diar::{
    diar_push, pipe_diar_attn, pipe_diar_op, DiarMmL, DIAR_OP_BIAS_ACT_F16, DIAR_OP_BIAS_GELU_ERF_F16,
    DIAR_OP_QKV_ROPE_SPLIT, DIAR_WG_ELEMENTWISE, DIAR_WG_QKV_ROPE_SPLIT,
};
use kernels::nemotron_pee::{
    pee_push, pipe_pee_attn, pipe_pee_mm, pipe_pee_op, PEE_ATTN_ROWS, PEE_OP_F16_BIAS_TO_F32,
    PEE_OP_FUSE_INPLACE_F16, PEE_OP_QKV_NORM_ROPE,
};
use kernels::qwen4::PcQ4Mm;
use kernels::whisper::{
    pipe_whisp_op, whisp_push, WHISP_OP_ENC_LAYERNORM_F16, WHISP_OP_IM2COL_F16,
};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

const PEE_MAX_WIN_FRAMES: usize = 640;
const PEE_LN_WG: u32 = 256;
const PEE_IM2COL_WG: u32 = 256;
const PEE_LN_EPS: f32 = 1e-5;
const DEFAULT_MAX_CTX: usize = 16_384;
const MAX_CACHED_CMDS: usize = 8;
/// F16 GEMM layout for the PEE encoder (RDNA Wave32 WMMA, 64x128 tiles, N tiles dispatched fastest).
const PEE_MM: DiarMmL = DiarMmL { bm: 64, bn: 128, wg: 256, sg_m: 4, swap: true };

struct W16 {
    buf: usize,
}

struct LayerW {
    norm1_w: usize,
    norm1_b: usize,
    qkv: W16,
    qk_ln: Option<usize>,
    out_proj: W16,
    out_b: usize,
    norm2_w: usize,
    norm2_b: usize,
    ff_in: W16,
    ff_in_b: usize,
    ff_out: W16,
    ff_out_b: usize,
}

struct BranchW {
    pre_proj: W16,
    embed_ln_w: usize,
    embed_ln_b: usize,
    final_ln_w: usize,
    final_ln_b: usize,
    layers: Vec<LayerW>,
}

struct LayerPipes {
    ln1: Pipe,
    qkv: Pipe,
    qkv_rope: Pipe,
    out_proj: Pipe,
    ln2: Pipe,
    ff_in: Pipe,
    gelu: Pipe,
    ff_out: Pipe,
}

struct BranchPipes {
    pre_proj: Pipe,
    embed_f32: Pipe,
    embed_ln: Pipe,
    embed_h: Pipe,
    layers: Vec<LayerPipes>,
    final_ln: Pipe,
}

struct HeadPipes {
    enc_proj: Pipe,
    enc_bias: Pipe,
    im2col: Pipe,
    conv: Pipe,
    conv_bias: Pipe,
    h2h: Pipe,
    h2h_bias: Pipe,
    spks: Pipe,
    fuse: Pipe,
    proj: Pipe,
    proj_f32: Pipe,
}

/// One recorded dispatch with its push constants owned until the command is recorded.
struct PendingOp<'a> {
    pipe: &'a Pipe,
    push: Vec<u8>,
    grid: (u32, u32, u32),
}

fn record_pending(gpu: &Gpu, ops: &[PendingOp<'_>]) -> Result<RecordedCmd> {
    let items: Vec<Item> = ops
        .iter()
        .enumerate()
        .map(|(i, op)| Item::Dispatch3(op.pipe, op.push.as_slice(), op.grid.0, op.grid.1, op.grid.2, i > 0))
        .collect();
    gpu.record_items(&items)
}

fn alloc(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: usize) -> Result<usize> {
    keep.push(gpu.alloc((bytes.max(16) as u64).next_multiple_of(16))?);
    Ok(keep.len() - 1)
}

fn upload_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: &[u8]) -> Result<usize> {
    let i = alloc(keep, gpu, bytes.len())?;
    if !bytes.is_empty() {
        gpu.write_buf(&keep[i], bytes)?;
    }
    Ok(i)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    upload_bytes(keep, gpu, bytemuck::cast_slice(data))
}

fn read_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing encoder tensor {name}"))?;
    let raw = g.tensor_bytes(name)?;
    match info.ty {
        Some(GgufType::F32) => Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec()),
        Some(GgufType::F16) => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| f16::from_bits(b).to_f32())
            .collect()),
        Some(GgufType::Bf16) => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&b| half::bf16::from_bits(b).to_f32())
            .collect()),
        other => bail!("unsupported scalar tensor type {other:?} for {name}"),
    }
}

fn upload_w16_gguf(keep: &mut Vec<Buf>, gpu: &Gpu, g: &Gguf, name: &str, rows: usize, k: usize) -> Result<W16> {
    let info = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing encoder tensor {name}"))?;
    ensure!(info.ty == Some(GgufType::F16), "{name}: expected F16 encoder weights, got {:?}", info.ty);
    let raw = g.tensor_bytes(name)?;
    ensure!(raw.len() == rows * k * 2, "{name}: byte length {} != {rows}*{k}*2", raw.len());
    let buf = upload_bytes(keep, gpu, raw)?;
    Ok(W16 { buf })
}

fn load_branch_w(keep: &mut Vec<Buf>, gpu: &Gpu, g: &Gguf, prefix: &str, cfg: &PeeBranchConfig) -> Result<BranchW> {
    let d = cfg.d_model;
    let pre_proj = upload_w16_gguf(keep, gpu, g, &format!("{prefix}.pre_encode.proj.weight"), d, cfg.feat_in * cfg.subsampling_factor)?;
    let embed_ln_w = upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{prefix}.embed_norm.weight"))?)?;
    let embed_ln_b = upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{prefix}.embed_norm.bias"))?)?;
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let p = format!("{prefix}.layers.{l}");
        let qk_ln = if cfg.qk_norm {
            let mut pack = Vec::with_capacity(4 * cfg.head_dim);
            pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.q_norm.weight"))?);
            pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.q_norm.bias"))?);
            pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.k_norm.weight"))?);
            pack.extend_from_slice(&read_gguf_f32(g, &format!("{p}.attn.k_norm.bias"))?);
            Some(upload_f32(keep, gpu, &pack)?)
        } else {
            None
        };
        layers.push(LayerW {
            norm1_w: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.norm1.weight"))?)?,
            norm1_b: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.norm1.bias"))?)?,
            qkv: upload_w16_gguf(keep, gpu, g, &format!("{p}.attn.w_qkv.weight"), 3 * d, d)?,
            qk_ln,
            out_proj: upload_w16_gguf(keep, gpu, g, &format!("{p}.attn.out_proj.weight"), d, d)?,
            out_b: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.attn.out_proj.bias"))?)?,
            norm2_w: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.norm2.weight"))?)?,
            norm2_b: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.norm2.bias"))?)?,
            ff_in: upload_w16_gguf(keep, gpu, g, &format!("{p}.ffn.net.0.weight"), cfg.ff_hidden, d)?,
            ff_in_b: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.ffn.net.0.bias"))?)?,
            ff_out: upload_w16_gguf(keep, gpu, g, &format!("{p}.ffn.net.3.weight"), d, cfg.ff_hidden)?,
            ff_out_b: upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{p}.ffn.net.3.bias"))?)?,
        });
    }
    let final_ln_w = upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{prefix}.final_norm.weight"))?)?;
    let final_ln_b = upload_f32(keep, gpu, &read_gguf_f32(g, &format!("{prefix}.final_norm.bias"))?)?;
    Ok(BranchW { pre_proj, embed_ln_w, embed_ln_b, final_ln_w, final_ln_b, layers })
}

/// The sub-pixel upsampler GGUF weight is `[c_in=192 (ne1), c_out=1536 (ne2), k=3 (ne0)]` with `k`
/// fastest; `WHISP_OP_IM2COL_F16` stages each token as `[k * c_in + c]`, so reorder the F16 weights
/// to `[c_out, k * c_in]` for the F16 GEMM.
pub fn reorder_conv1d_k3_f16(raw: &[u8], c_out: usize, c_in: usize) -> Result<Vec<u8>> {
    ensure!(raw.len() == c_out * c_in * 3 * 2, "subpixel_upsample weight has {} bytes", raw.len());
    let src: &[u16] = bytemuck::cast_slice(raw);
    let mut dst = vec![0u16; c_out * 3 * c_in];
    for o in 0..c_out {
        for c in 0..c_in {
            let base = (o * c_in + c) * 3;
            dst[o * (3 * c_in) + c] = src[base];
            dst[o * (3 * c_in) + c_in + c] = src[base + 1];
            dst[o * (3 * c_in) + 2 * c_in + c] = src[base + 2];
        }
    }
    Ok(bytemuck::cast_slice(&dst).to_vec())
}

fn mm_grid(l: DiarMmL, m: u32, n: u32) -> (u32, u32, u32) {
    let (mx, ny) = (m.div_ceil(l.bm), n.div_ceil(l.bn));
    if l.swap { (ny, mx, 1) } else { (mx, ny, 1) }
}

fn elem_gx(cols: u32) -> u32 {
    (cols / 4).div_ceil(DIAR_WG_ELEMENTWISE)
}

fn push_mm<'a>(pipe: &'a Pipe, m: u32, n: u32, k: u32, ops: &mut Vec<PendingOp<'a>>) {
    let pc = PcQ4Mm { m, n, k, split_k: 1, hc: 1 };
    let grid = mm_grid(PEE_MM, m, n);
    ops.push(PendingOp { pipe, push: bytemuck::bytes_of(&pc).to_vec(), grid });
}

struct PeeGpu {
    pee_cfg: PeeConfig,
    // Pipelines first so they drop before the buffers they bind.
    asr_pipes: BranchPipes,
    diar_pipes: BranchPipes,
    head: HeadPipes,
    attn_asr: Pipe,
    attn_diar: Pipe,
    cmds: HashMap<usize, RecordedCmd>,
    keep: Vec<Buf>,
    i_in_asr: usize,
    i_in_diar: usize,
    i_proj_f32: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_branch_pipes(
    gpu: &Gpu,
    keep: &[Buf],
    dm: usize,
    i_h: usize,
    i_norm: usize,
    i_big1: usize,
    i_big2: usize,
    i_q: usize,
    i_k: usize,
    i_v: usize,
    i_attn_o: usize,
    i_rope: usize,
    i_zero_bias: usize,
    in_idx: usize,
    out_idx: usize,
    w: &BranchW,
    is_asr: bool,
) -> Result<BranchPipes> {
    let mm = |w: &W16, x: usize, y: usize| -> Result<Pipe> {
        pipe_pee_mm(gpu, PEE_MM, &keep[w.buf], &keep[x], &keep[y], &keep[dm])
    };
    let ln = |w: usize, b: usize, out: usize, res: Option<usize>, bias: Option<usize>| -> Result<Pipe> {
        pipe_whisp_op(
            gpu,
            WHISP_OP_ENC_LAYERNORM_F16,
            PEE_LN_WG,
            &keep[i_h],
            &keep[w],
            &keep[b],
            &keep[out],
            res.map_or(&keep[dm], |i| &keep[i]),
            bias.map_or(&keep[dm], |i| &keep[i]),
            &keep[dm],
        )
    };
    let f16_to_f32 = |src: usize, dst: usize| -> Result<Pipe> {
        pipe_pee_op(gpu, PEE_OP_F16_BIAS_TO_F32, PEE_LN_WG, &keep[src], &keep[i_zero_bias], &keep[dst], &keep[dm], &keep[dm], &keep[dm], &keep[dm])
    };
    let pre_proj = mm(&w.pre_proj, in_idx, i_big2)?;
    let embed_f32 = f16_to_f32(i_big2, i_h)?;
    let embed_ln = ln(w.embed_ln_w, w.embed_ln_b, i_norm, None, None)?;
    let embed_h = f16_to_f32(i_norm, i_h)?;
    let mut layers = Vec::with_capacity(w.layers.len());
    for (l, ly) in w.layers.iter().enumerate() {
        let ln1 = ln(
            ly.norm1_w,
            ly.norm1_b,
            i_norm,
            (l > 0).then_some(i_big2),
            (l > 0).then(|| w.layers[l - 1].ff_out_b),
        )?;
        let qkv = mm(&ly.qkv, i_norm, i_big2)?;
        let qkv_rope = if is_asr {
            pipe_pee_op(
                gpu,
                PEE_OP_QKV_NORM_ROPE,
                128,
                &keep[i_big2],
                &keep[ly.qk_ln.context("ASR branch requires qk_norm")?],
                &keep[i_q],
                &keep[i_k],
                &keep[i_v],
                &keep[i_rope],
                &keep[dm],
            )?
        } else {
            pipe_diar_op(
                gpu,
                DIAR_OP_QKV_ROPE_SPLIT,
                DIAR_WG_QKV_ROPE_SPLIT,
                &keep[i_big2],
                &keep[i_rope],
                &keep[i_q],
                &keep[i_k],
                &keep[i_v],
                &keep[dm],
                &keep[dm],
            )?
        };
        let out_proj = mm(&ly.out_proj, i_attn_o, i_big2)?;
        let ln2 = ln(ly.norm2_w, ly.norm2_b, i_norm, Some(i_big2), Some(ly.out_b))?;
        let ff_in = mm(&ly.ff_in, i_norm, i_big1)?;
        let gelu = pipe_diar_op(
            gpu,
            DIAR_OP_BIAS_GELU_ERF_F16,
            DIAR_WG_ELEMENTWISE,
            &keep[i_big1],
            &keep[ly.ff_in_b],
            &keep[dm],
            &keep[dm],
            &keep[dm],
            &keep[dm],
            &keep[dm],
        )?;
        let ff_out = mm(&ly.ff_out, i_big1, i_big2)?;
        layers.push(LayerPipes { ln1, qkv, qkv_rope, out_proj, ln2, ff_in, gelu, ff_out });
    }
    let last = w.layers.last().context("PEE branch has no layers")?;
    let final_ln = ln(w.final_ln_w, w.final_ln_b, out_idx, Some(i_big2), Some(last.ff_out_b))?;
    Ok(BranchPipes { pre_proj, embed_f32, embed_ln, embed_h, layers, final_ln })
}

impl PeeGpu {
    fn load(gpu: &Gpu, g_enc: &Gguf, pee_cfg: PeeConfig) -> Result<Self> {
        let mut keep: Vec<Buf> = Vec::new();
        let dm = alloc(&mut keep, gpu, 64)?;

        // ---- Weights ----
        let asr_w = load_branch_w(&mut keep, gpu, g_enc, "asr", &pee_cfg.asr)?;
        let diar_w = load_branch_w(&mut keep, gpu, g_enc, "diar", &pee_cfg.diar)?;
        let d = pee_cfg.asr.d_model;
        let diar_d = pee_cfg.diar.d_model;
        let hh = pee_cfg.tf_d_model;
        let n_spk = pee_cfg.num_speakers;
        let enc_proj_w = upload_w16_gguf(&mut keep, gpu, g_enc, "diar.head.encoder_proj.weight", hh, diar_d)?;
        let i_enc_proj_b = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "diar.head.encoder_proj.bias")?)?;
        let c_out = pee_cfg.upsample_factor * hh;
        let conv_raw = g_enc.tensor_bytes("diar.head.subpixel_upsample.weight")?;
        let conv_re = reorder_conv1d_k3_f16(conv_raw, c_out, hh)?;
        let conv_buf = upload_bytes(&mut keep, gpu, &conv_re)?;
        let conv_w = W16 { buf: conv_buf };
        let i_conv_b = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "diar.head.subpixel_upsample.bias")?)?;
        let h2h_w = upload_w16_gguf(&mut keep, gpu, g_enc, "diar.head.first_hidden_to_hidden.weight", hh, hh)?;
        let i_h2h_b = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "diar.head.first_hidden_to_hidden.bias")?)?;
        let spks_w = upload_w16_gguf(&mut keep, gpu, g_enc, "diar.head.single_hidden_to_spks.weight", n_spk, hh)?;
        let mut p24 = Vec::with_capacity(3 * n_spk);
        p24.extend_from_slice(&read_gguf_f32(g_enc, "diar.head.single_hidden_to_spks.bias")?);
        p24.extend_from_slice(&read_gguf_f32(g_enc, "fusion.diar_norm.weight")?);
        p24.extend_from_slice(&read_gguf_f32(g_enc, "fusion.diar_norm.bias")?);
        let i_p24 = upload_f32(&mut keep, gpu, &p24)?;
        let i_diar_kernel = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "fusion.diar_kernel")?)?;
        let i_asr_ln_w = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "fusion.asr_norm.weight")?)?;
        let i_asr_ln_b = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "fusion.asr_norm.bias")?)?;
        let fuse_proj_w = upload_w16_gguf(&mut keep, gpu, g_enc, "fusion.proj.weight", pee_cfg.proj_dim, d)?;
        let i_fuse_proj_b = upload_f32(&mut keep, gpu, &read_gguf_f32(g_enc, "fusion.proj.bias")?)?;
        let i_zero_bias = upload_f32(&mut keep, gpu, &vec![0.0f32; d])?;
        let i_rope = upload_f32(&mut keep, gpu, &kernels::nemotron3_diar::rope_table(PEE_MAX_WIN_FRAMES, 64, 10_000.0))?;

        // ---- Step scratch (sized for PEE_MAX_WIN_FRAMES encoder frames) ----
        let big_d = (3 * d).max(diar_d * 3).max(c_out);
        let max_ff = pee_cfg.asr.ff_hidden.max(pee_cfg.diar.ff_hidden);
        let i_in_asr = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * 1024 * 2)?;
        let i_in_diar = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * 1024 * 2)?;
        let i_h = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d.max(diar_d) * 4)?;
        let i_norm = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d.max(diar_d) * 2)?;
        let i_big1 = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * max_ff * 2)?;
        let i_big2 = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * big_d * 2)?;
        let i_q = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d * 2)?;
        let i_k = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d * 2)?;
        let i_v = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d * 2)?;
        let i_attn_o = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d * 2)?;
        let i_asr_save = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * d * 2)?;
        let i_diar_save = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * diar_d * 2)?;
        let i_head = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * hh * 2)?;
        let i_im2col = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * 3 * hh * 2)?;
        let i_conv = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * c_out * 2)?;
        let i_h1 = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * pee_cfg.upsample_factor * hh * 2)?;
        let i_spks = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * pee_cfg.upsample_factor * n_spk * 2)?;
        let i_proj_f16 = alloc(&mut keep, gpu, PEE_MAX_WIN_FRAMES * pee_cfg.proj_dim * 2)?;
        keep.push(gpu.alloc_readback((PEE_MAX_WIN_FRAMES * pee_cfg.proj_dim * 4) as u64)?);
        let i_proj_f32 = keep.len() - 1;

        // ---- Pipelines ----
        let attn_asr = pipe_pee_attn(gpu, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_attn_o])?;
        let attn_diar = pipe_diar_attn(gpu, &keep[i_q], &keep[i_k], &keep[i_v], &keep[i_attn_o], &keep[dm])?;
        let asr_pipes = build_branch_pipes(
            gpu, &keep, dm, i_h, i_norm, i_big1, i_big2, i_q, i_k, i_v, i_attn_o, i_rope, i_zero_bias,
            i_in_asr, i_asr_save, &asr_w, true,
        )?;
        let diar_pipes = build_branch_pipes(
            gpu, &keep, dm, i_h, i_norm, i_big1, i_big2, i_q, i_k, i_v, i_attn_o, i_rope, i_zero_bias,
            i_in_diar, i_diar_save, &diar_w, false,
        )?;
        let mm = |w: &W16, x: usize, y: usize| -> Result<Pipe> {
            pipe_pee_mm(gpu, PEE_MM, &keep[w.buf], &keep[x], &keep[y], &keep[dm])
        };
        let bias_act = |x: usize, bias: usize| -> Result<Pipe> {
            pipe_diar_op(gpu, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE, &keep[x], &keep[bias], &keep[dm], &keep[dm], &keep[dm], &keep[dm], &keep[dm])
        };
        let head = HeadPipes {
            enc_proj: mm(&enc_proj_w, i_diar_save, i_head)?,
            enc_bias: bias_act(i_head, i_enc_proj_b)?,
            im2col: pipe_whisp_op(gpu, WHISP_OP_IM2COL_F16, PEE_IM2COL_WG, &keep[i_head], &keep[i_im2col], &keep[dm], &keep[dm], &keep[dm], &keep[dm], &keep[dm])?,
            conv: mm(&conv_w, i_im2col, i_conv)?,
            conv_bias: bias_act(i_conv, i_conv_b)?,
            h2h: mm(&h2h_w, i_conv, i_h1)?,
            h2h_bias: bias_act(i_h1, i_h2h_b)?,
            spks: mm(&spks_w, i_h1, i_spks)?,
            fuse: pipe_pee_op(
                gpu,
                PEE_OP_FUSE_INPLACE_F16,
                PEE_LN_WG,
                &keep[i_spks],
                &keep[i_p24],
                &keep[i_diar_kernel],
                &keep[i_asr_ln_w],
                &keep[i_asr_ln_b],
                &keep[i_asr_save],
                &keep[dm],
            )?,
            proj: mm(&fuse_proj_w, i_asr_save, i_proj_f16)?,
            proj_f32: pipe_pee_op(
                gpu,
                PEE_OP_F16_BIAS_TO_F32,
                PEE_LN_WG,
                &keep[i_proj_f16],
                &keep[i_fuse_proj_b],
                &keep[i_proj_f32],
                &keep[dm],
                &keep[dm],
                &keep[dm],
                &keep[dm],
            )?,
        };
        Ok(Self {
            pee_cfg,
            asr_pipes,
            diar_pipes,
            head,
            attn_asr,
            attn_diar,
            cmds: HashMap::new(),
            keep,
            i_in_asr,
            i_in_diar,
            i_proj_f32,
        })
    }

    fn upload_mel_inputs(&self, gpu: &Gpu, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize) -> Result<()> {
        let n_mels = self.pee_cfg.n_mels;
        let t_enc = t_mel.div_ceil(8);
        let mut asr = vec![0u16; t_enc * 8 * n_mels];
        let mut diar = vec![0u16; t_enc * 8 * n_mels];
        let n = (t_mel * n_mels).min(asr.len());
        for i in 0..n {
            asr[i] = f16::from_f32(norm_mel[i]).to_bits();
            diar[i] = f16::from_f32(raw_mel[i]).to_bits();
        }
        gpu.write_buf(&self.keep[self.i_in_asr], bytemuck::cast_slice(&asr))?;
        gpu.write_buf(&self.keep[self.i_in_diar], bytemuck::cast_slice(&diar))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_branch_ops<'a>(
        &'a self,
        ops: &mut Vec<PendingOp<'a>>,
        pipes: &'a BranchPipes,
        cfg: &PeeBranchConfig,
        t_enc: u32,
        is_asr: bool,
    ) {
        let d = cfg.d_model as u32;
        let ff = cfg.ff_hidden as u32;
        let h = cfg.n_heads as u32;
        let dh = cfg.head_dim as u32;
        let rot = cfg.rotary_dims as u32;
        push_mm(&pipes.pre_proj, d, t_enc, (cfg.feat_in * cfg.subsampling_factor) as u32, ops);
        ops.push(PendingOp {
            pipe: &pipes.embed_f32,
            push: pee_push(d, 0, 0, 0, 0, 0, 0.0, 0.0),
            grid: (d.div_ceil(256), t_enc, 1),
        });
        ops.push(PendingOp {
            pipe: &pipes.embed_ln,
            push: whisp_push(d, 0, 0, 0, 0, 0, PEE_LN_EPS, 0.0),
            grid: (t_enc, 1, 1),
        });
        ops.push(PendingOp {
            pipe: &pipes.embed_h,
            push: pee_push(d, 0, 0, 0, 0, 0, 0.0, 0.0),
            grid: (d.div_ceil(256), t_enc, 1),
        });
        for (l, lp) in pipes.layers.iter().enumerate() {
            ops.push(PendingOp {
                pipe: &lp.ln1,
                push: whisp_push(d, u32::from(l > 0), 0, 0, 0, 0, PEE_LN_EPS, 0.0),
                grid: (t_enc, 1, 1),
            });
            push_mm(&lp.qkv, 3 * d, t_enc, d, ops);
            if is_asr {
                ops.push(PendingOp {
                    pipe: &lp.qkv_rope,
                    push: pee_push(t_enc, h, dh, rot, 1, 0, PEE_LN_EPS, 0.0),
                    grid: (t_enc, h, 1),
                });
            } else {
                ops.push(PendingOp {
                    pipe: &lp.qkv_rope,
                    push: diar_push(t_enc, h, dh, 0, 0, 0, 0.0, 0.0),
                    grid: (t_enc, 1, 1),
                });
            }
            let attn_pipe = if is_asr { &self.attn_asr } else { &self.attn_diar };
            ops.push(PendingOp {
                pipe: attn_pipe,
                push: whisp_push(t_enc, h, 0, 0, 0, 0, 1.0 / (dh as f32).sqrt(), 0.0),
                grid: (t_enc.div_ceil(PEE_ATTN_ROWS), h, 1),
            });
            push_mm(&lp.out_proj, d, t_enc, d, ops);
            ops.push(PendingOp {
                pipe: &lp.ln2,
                push: whisp_push(d, 1, 0, 0, 0, 0, PEE_LN_EPS, 0.0),
                grid: (t_enc, 1, 1),
            });
            push_mm(&lp.ff_in, ff, t_enc, d, ops);
            ops.push(PendingOp {
                pipe: &lp.gelu,
                push: diar_push(ff, t_enc, 0, 0, 0, 0, 0.0, 0.0),
                grid: (elem_gx(ff), t_enc, 1),
            });
            push_mm(&lp.ff_out, d, t_enc, ff, ops);
        }
        ops.push(PendingOp {
            pipe: &pipes.final_ln,
            push: whisp_push(d, 1, 0, 0, 0, 0, PEE_LN_EPS, 0.0),
            grid: (t_enc, 1, 1),
        });
    }

    fn build_ops(&self, t_mel: usize) -> Result<Vec<PendingOp<'_>>> {
        let t_enc = t_mel.div_ceil(8) as u32;
        let t8 = t_enc * self.pee_cfg.upsample_factor as u32;
        let mut ops: Vec<PendingOp<'_>> = Vec::new();
        self.push_branch_ops(&mut ops, &self.asr_pipes, &self.pee_cfg.asr, t_enc, true);
        self.push_branch_ops(&mut ops, &self.diar_pipes, &self.pee_cfg.diar, t_enc, false);

        let hh = self.pee_cfg.tf_d_model as u32;
        let diar_d = self.pee_cfg.diar.d_model as u32;
        let n_spk = self.pee_cfg.num_speakers as u32;
        let d = self.pee_cfg.asr.d_model as u32;
        push_mm(&self.head.enc_proj, hh, t_enc, diar_d, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.enc_bias,
            push: diar_push(hh, t_enc, 0, 0, 0, 0, 0.0, 0.0),
            grid: (elem_gx(hh), t_enc, 1),
        });
        ops.push(PendingOp {
            pipe: &self.head.im2col,
            push: whisp_push(t_enc, hh, 1, 1, 0, 0, 0.0, 0.0),
            grid: (hh.div_ceil(PEE_IM2COL_WG), t_enc, 1),
        });
        push_mm(&self.head.conv, self.pee_cfg.upsample_factor as u32 * hh, t_enc, 3 * hh, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.conv_bias,
            push: diar_push(self.pee_cfg.upsample_factor as u32 * hh, t_enc, 1, 0, 0, 0, 0.0, 0.0),
            grid: (elem_gx(self.pee_cfg.upsample_factor as u32 * hh), t_enc, 1),
        });
        push_mm(&self.head.h2h, hh, t8, hh, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.h2h_bias,
            push: diar_push(hh, t8, 1, 0, 0, 0, 0.0, 0.0),
            grid: (elem_gx(hh), t8, 1),
        });
        push_mm(&self.head.spks, n_spk, t8, hh, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.fuse,
            push: pee_push(t_mel as u32, d, n_spk, 0, 0, 0, self.pee_cfg.speaker_activity_threshold, PEE_LN_EPS),
            grid: (t_enc, 1, 1),
        });
        let proj_d = self.pee_cfg.proj_dim as u32;
        push_mm(&self.head.proj, proj_d, t_enc, d, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.proj_f32,
            push: pee_push(proj_d, 0, 0, 0, 0, 0, 0.0, 0.0),
            grid: (proj_d.div_ceil(256), t_enc, 1),
        });
        Ok(ops)
    }

    fn encode_window(&mut self, gpu: &Gpu, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize) -> Result<Vec<f32>> {
        let t_enc = t_mel.div_ceil(8);
        ensure!(t_enc > 0 && t_enc <= PEE_MAX_WIN_FRAMES, "PEE window t_enc={t_enc} > {PEE_MAX_WIN_FRAMES}");
        let proj_d = self.pee_cfg.proj_dim;
        ensure!(raw_mel.len() >= t_mel * self.pee_cfg.n_mels && norm_mel.len() >= t_mel * self.pee_cfg.n_mels, "short mel slice");
        self.upload_mel_inputs(gpu, raw_mel, norm_mel, t_mel)?;
        if !self.cmds.contains_key(&t_mel) {
            if self.cmds.len() >= MAX_CACHED_CMDS {
                self.cmds.clear();
            }
            let cmd = {
                let ops = self.build_ops(t_mel)?;
                record_pending(gpu, &ops)?
            };
            self.cmds.insert(t_mel, cmd);
        }
        gpu.submit_recorded(&self.cmds[&t_mel])?;
        let mut out = vec![0.0f32; t_enc * proj_d];
        gpu.read_buf(&self.keep[self.i_proj_f32], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn encode_audio(&mut self, gpu: &Gpu, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize) -> Result<(Vec<f32>, usize)> {
        if t_mel == 0 {
            return Ok((Vec::new(), 0));
        }
        let sub = self.pee_cfg.asr.subsampling_factor;
        let n_mels = self.pee_cfg.n_mels;
        let t_enc_total = t_mel.div_ceil(sub);
        let core_len = self.pee_cfg.online_inference_length;
        if t_enc_total <= core_len {
            let emb = self.encode_window(gpu, raw_mel, norm_mel, t_mel)?;
            return Ok((emb, t_enc_total));
        }
        let left_ctx = self.pee_cfg.chunk_left_context;
        let right_ctx = self.pee_cfg.chunk_right_context;
        let proj_d = self.pee_cfg.proj_dim;
        let mut all_emb = Vec::with_capacity(t_enc_total * proj_d);
        let mut core_start = 0usize;
        while core_start < t_enc_total {
            let core_end = (core_start + core_len).min(t_enc_total);
            let win_start = core_start.saturating_sub(left_ctx);
            let win_end = (core_end + right_ctx).min(t_enc_total);
            let mel_s = win_start * sub;
            let mel_e = (win_end * sub).min(t_mel);
            let win_emb = self.encode_window(
                gpu,
                &raw_mel[mel_s * n_mels..mel_e * n_mels],
                &norm_mel[mel_s * n_mels..mel_e * n_mels],
                mel_e - mel_s,
            )?;
            let keep_s = core_start - win_start;
            let keep_e = core_end - win_start;
            all_emb.extend_from_slice(&win_emb[keep_s * proj_d..keep_e * proj_d]);
            core_start = core_end;
        }
        Ok((all_emb, t_enc_total))
    }
}

pub struct NemotronTranscribeGpu {
    pub pee_cfg: PeeConfig,
    pub llm_cfg: NemotronHMoeConfig,
    pub max_ctx: usize,
    mel: Nemotron35MelFrontend,
    tok: Tokenizer,
    llm: NemotronHGpu,
    pee: PeeGpu,
}

impl NemotronTranscribeGpu {
    pub fn load(gpu: &Gpu, path: &Path, enc_fmt: WeightFmt) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        ensure!(
            gpu.supports_asr() && gpu.coopmat.f16_m == 16,
            "Nemotron 3.5 Transcribe on Vulkan requires AMD RDNA 3/3.5 Wave32 WMMA (16x16x16 F16 coopmat + subgroup size control)"
        );
        #[cfg(target_os = "macos")]
        bail!("Nemotron 3.5 Transcribe Metal engine not enabled yet");
        ensure!(
            matches!(enc_fmt, WeightFmt::F16),
            "Nemotron 3.5 Transcribe on Vulkan currently supports the F16 PEE encoder (--quant f16)"
        );
        let t0 = Instant::now();
        let (llm_path, enc_path) = resolve_nemotron35_transcribe_paths(path)?
            .with_context(|| format!("not a Nemotron 3.5 Transcribe model: {}", path.display()))?;
        let g_enc = Gguf::open(&enc_path)?;
        let pee_cfg = PeeConfig::from_gguf(&g_enc)?;
        ensure!(
            pee_cfg.asr.head_dim == 128
                && pee_cfg.diar.head_dim == 64
                && pee_cfg.asr.rotary_dims == 64
                && pee_cfg.diar.rotary_dims == 64
                && pee_cfg.asr.subsampling_factor == 8
                && pee_cfg.diar.subsampling_factor == 8
                && pee_cfg.n_mels == 128
                && pee_cfg.num_speakers == 8
                && pee_cfg.upsample_factor == 8
                && pee_cfg.tf_d_model == 192,
            "unsupported PEE encoder geometry: {:?}",
            pee_cfg
        );
        let mel_basis = read_gguf_f32(&g_enc, "preprocessor.fb")?;
        let mel = Nemotron35MelFrontend::new(&pee_cfg, mel_basis)?;
        let pee = PeeGpu::load(gpu, &g_enc, pee_cfg.clone())?;
        drop(g_enc);

        let g_llm = Gguf::open(&llm_path)?;
        let llm_cfg = NemotronHMoeConfig::from_gguf(&g_llm)?;
        ensure!(
            llm_cfg.hidden_size == 2688 && llm_cfg.ssm_d_inner == 4096 && llm_cfg.ssm_d_state == 128,
            "unsupported Nemotron 3.5 Transcribe LLM geometry: hidden {}, ssm {}/{}",
            llm_cfg.hidden_size,
            llm_cfg.ssm_d_inner,
            llm_cfg.ssm_d_state
        );
        ensure!(pee_cfg.proj_dim == llm_cfg.hidden_size, "PEE proj_dim {} != LLM hidden {}", pee_cfg.proj_dim, llm_cfg.hidden_size);
        let tok = Tokenizer::from_gguf(&g_llm)?;
        let max_ctx = std::env::var("NEMOTRON35_MAX_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_CTX);
        ensure!(max_ctx >= 256, "NEMOTRON35_MAX_CTX must be >= 256");
        let sc_path = llm_path.with_extension("qsc");
        let align: u64 = 4096;
        let sc = match sidecar::Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g_llm) && s.header().align >= align => s,
            _ => {
                eprintln!("NemotronTranscribeGpu: building .qsc sidecar {} (one-time pass)...", sc_path.display());
                sidecar::build(&g_llm, &sc_path, align)?;
                sidecar::Sidecar::open(&sc_path)?
            }
        };
        let mut nh_cfg = NemotronHConfig::from_gguf(&g_llm)?;
        let mtp_disabled = std::env::var("NEMOTRON_MTP")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        if mtp_disabled {
            nh_cfg.has_inline_mtp = false;
            nh_cfg.mtp_layer_idx = None;
        }
        let mtp_vocab = if nh_cfg.has_inline_mtp {
            let explicit = std::env::var("NEMOTRON_MTP_VOCAB").ok().and_then(|v| v.parse::<usize>().ok());
            Some(explicit.unwrap_or(nh_cfg.vocab_size as usize))
        } else {
            None
        };
        let llm = NemotronHGpu::new_with_mtp_vocab(&g_llm, &nh_cfg, &sc, gpu, max_ctx as u32, None, mtp_vocab)?;
        eprintln!(
            "NemotronTranscribeGpu loaded: PEE (32L ASR + 31L Diar + fusion) + 52L nemotron_h_moe{} in {:.0} ms",
            if llm.has_mtp() { " (+ inline MTP)" } else { "" },
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(Self { pee_cfg, llm_cfg, max_ctx, mel, tok, llm, pee })
    }

    pub fn transcribe(
        &mut self,
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        custom_prompt: Option<&str>,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / self.pee_cfg.sample_rate as f64;
        if pcm.is_empty() {
            return Ok((String::new(), CohereTiming { audio_s, ..Default::default() }));
        }
        let t_mel = Instant::now();
        let (raw_mel, norm_mel, n_mel) = self.mel.extract(pcm);
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1e3;
        let (prefix_txt, suffix_txt) = build_salm_prompt_parts(lang, task, custom_prompt);
        let prefix_ids = self.tok.encode(&prefix_txt)?;
        let suffix_ids = self.tok.encode(&suffix_txt)?;
        let t_enc_est = n_mel.div_ceil(self.pee_cfg.asr.subsampling_factor);
        let prompt_est = prefix_ids.len() + t_enc_est + suffix_ids.len();
        ensure!(
            prompt_est + 16 < self.max_ctx,
            "prompt length {prompt_est} exceeds max_ctx {} (set NEMOTRON35_MAX_CTX)",
            self.max_ctx
        );
        let t_enc_s = Instant::now();
        let (audio_emb, t_enc) = self.pee.encode_audio(gpu, &raw_mel, &norm_mel, n_mel)?;
        let enc_ms = t_enc_s.elapsed().as_secs_f64() * 1e3;
        let e = self.llm_cfg.hidden_size;
        ensure!(audio_emb.len() == t_enc * e, "PEE embedding length {} != {t_enc}*{e}", audio_emb.len());
        let prompt_len = prefix_ids.len() + t_enc + suffix_ids.len();
        ensure!(prompt_len + 16 < self.max_ctx, "prompt length {prompt_len} exceeds max_ctx {}", self.max_ctx);

        let t_dec = Instant::now();
        let mut emb = vec![0.0f32; prompt_len * e];
        for (i, &t) in prefix_ids.iter().enumerate() {
            self.llm.embed_token(t, &mut emb[i * e..(i + 1) * e]);
        }
        emb[prefix_ids.len() * e..(prefix_ids.len() + t_enc) * e].copy_from_slice(&audio_emb);
        for (i, &t) in suffix_ids.iter().enumerate() {
            let row = prefix_ids.len() + t_enc + i;
            self.llm.embed_token(t, &mut emb[row * e..(row + 1) * e]);
        }
        self.llm.reset_state(gpu)?;
        let use_mtp = self.llm.has_mtp();
        let mtp_kv_prefill = std::env::var("NEMOTRON_MTP_KV")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mtp_next = (use_mtp && mtp_kv_prefill).then(|| &emb[e..]);
        let logits = self
            .llm
            .prefill_embeddings(gpu, &emb, mtp_next, 0, true)?
            .context("prefill missing logits")?;
        let prefill_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let t_gen = Instant::now();
        let eos = self.llm_cfg.eos_token_id;
        let max_gen = max_tokens.min(self.max_ctx.saturating_sub(prompt_len + 4));
        let (out_ids, mtp_acc, mtp_draft) =
            self.llm.greedy_decode_from_prefill(gpu, &logits, prompt_len, eos, max_gen, use_mtp)?;
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        if std::env::var("NT_DEBUG").ok().as_deref() == Some("1") {
            let gen_toks = out_ids.len().saturating_sub(1);
            eprintln!(
                "NT_PROFILE: mel={mel_ms:.2}ms enc={enc_ms:.2}ms ({t_enc}f) | llm_prefill={prefill_ms:.2}ms ({prompt_len} tok, {:.0} t/s) | llm_decode={gen_ms:.2}ms ({gen_toks} tok, {:.1} tok/s) | mtp={mtp_acc}/{mtp_draft}",
                prompt_len as f64 / (prefill_ms.max(1e-6) * 1e-3),
                if gen_ms > 0.0 { gen_toks as f64 / (gen_ms * 1e-3) } else { 0.0 }
            );
        }
        let text = self.tok.decode(&out_ids)?.trim().to_string();
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((
            text,
            CohereTiming {
                audio_s,
                mel_ms,
                enc_ms,
                dec_ms,
                total_ms,
                enc_frames: t_enc,
                n_tokens: out_ids.len(),
                ..Default::default()
            },
        ))
    }

    pub fn has_mtp(&self) -> bool {
        self.llm.has_mtp()
    }

    pub fn last_mtp_stats(&self) -> (usize, usize) {
        self.llm.last_mtp_stats()
    }
}
