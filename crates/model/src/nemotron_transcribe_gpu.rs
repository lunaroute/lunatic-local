//! Apple Silicon Metal and Linux Vulkan (AMD RDNA 3/3.5 Wave32 WMMA) engine for
//! **`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`**:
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
    diar_attn_rows, diar_push, pipe_diar_attn, pipe_diar_op, DiarMmL, DIAR_OP_BIAS_ACT_F16,
    DIAR_OP_BIAS_GELU_ERF_F16, DIAR_OP_QKV_ROPE_SPLIT, DIAR_WG_ELEMENTWISE, DIAR_WG_QKV_ROPE_SPLIT,
};
use kernels::nemotron_pee::{
    pee_mm_grid, pee_mm_layout, pee_push, pipe_pee_attn, pipe_pee_mm, pipe_pee_op, PEE_ATTN_ROWS,
    PEE_OP_F16_BIAS_TO_F32, PEE_OP_FUSE_INPLACE_F16, PEE_OP_QKV_NORM_ROPE,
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

fn elem_gx(cols: u32) -> u32 {
    (cols / 4).div_ceil(DIAR_WG_ELEMENTWISE)
}

fn push_mm<'a>(lay: DiarMmL, pipe: &'a Pipe, m: u32, n: u32, k: u32, ops: &mut Vec<PendingOp<'a>>) {
    let pc = PcQ4Mm { m, n, k, split_k: 1, hc: 1 };
    let grid = pee_mm_grid(lay, m, n);
    ops.push(PendingOp { pipe, push: bytemuck::bytes_of(&pc).to_vec(), grid });
}

struct PeeGpu {
    pee_cfg: PeeConfig,
    mm_lay: DiarMmL,
    diar_attn_rows: u32,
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
    let mm_lay = pee_mm_layout(gpu);
    let mm = |w: &W16, x: usize, y: usize| -> Result<Pipe> {
        pipe_pee_mm(gpu, mm_lay, &keep[w.buf], &keep[x], &keep[y], &keep[dm])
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
        let mm_lay = pee_mm_layout(gpu);
        let mm = |w: &W16, x: usize, y: usize| -> Result<Pipe> {
            pipe_pee_mm(gpu, mm_lay, &keep[w.buf], &keep[x], &keep[y], &keep[dm])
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
            mm_lay: pee_mm_layout(gpu),
            diar_attn_rows: diar_attn_rows(gpu),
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
        push_mm(self.mm_lay, &pipes.pre_proj, d, t_enc, (cfg.feat_in * cfg.subsampling_factor) as u32, ops);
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
            push_mm(self.mm_lay, &lp.qkv, 3 * d, t_enc, d, ops);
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
            let attn_rows = if is_asr { PEE_ATTN_ROWS } else { self.diar_attn_rows };
            ops.push(PendingOp {
                pipe: attn_pipe,
                push: whisp_push(t_enc, h, 0, 0, 0, 0, 1.0 / (dh as f32).sqrt(), 0.0),
                grid: (t_enc.div_ceil(attn_rows), h, 1),
            });
            push_mm(self.mm_lay, &lp.out_proj, d, t_enc, d, ops);
            ops.push(PendingOp {
                pipe: &lp.ln2,
                push: whisp_push(d, 1, 0, 0, 0, 0, PEE_LN_EPS, 0.0),
                grid: (t_enc, 1, 1),
            });
            push_mm(self.mm_lay, &lp.ff_in, ff, t_enc, d, ops);
            ops.push(PendingOp {
                pipe: &lp.gelu,
                push: diar_push(ff, t_enc, 0, 0, 0, 0, 0.0, 0.0),
                grid: (elem_gx(ff), t_enc, 1),
            });
            push_mm(self.mm_lay, &lp.ff_out, d, t_enc, ff, ops);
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
        push_mm(self.mm_lay, &self.head.enc_proj, hh, t_enc, diar_d, &mut ops);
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
        push_mm(self.mm_lay, &self.head.conv, self.pee_cfg.upsample_factor as u32 * hh, t_enc, 3 * hh, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.conv_bias,
            push: diar_push(self.pee_cfg.upsample_factor as u32 * hh, t_enc, 1, 0, 0, 0, 0.0, 0.0),
            grid: (elem_gx(self.pee_cfg.upsample_factor as u32 * hh), t_enc, 1),
        });
        push_mm(self.mm_lay, &self.head.h2h, hh, t8, hh, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.h2h_bias,
            push: diar_push(hh, t8, 1, 0, 0, 0, 0.0, 0.0),
            grid: (elem_gx(hh), t8, 1),
        });
        push_mm(self.mm_lay, &self.head.spks, n_spk, t8, hh, &mut ops);
        ops.push(PendingOp {
            pipe: &self.head.fuse,
            push: pee_push(t_mel as u32, d, n_spk, 0, 0, 0, self.pee_cfg.speaker_activity_threshold, PEE_LN_EPS),
            grid: (t_enc, 1, 1),
        });
        let proj_d = self.pee_cfg.proj_dim as u32;
        push_mm(self.mm_lay, &self.head.proj, proj_d, t_enc, d, &mut ops);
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

/// PEE encoder devices on Vulkan: Intel Arc XMX (`8x16x16`) and AMD RDNA Wave32 WMMA
/// (`16x16x16`), both with the subgroup-size control the 32-lane kernels rely on.
pub fn pee_device_ok(asr: bool, f16_m: u32) -> bool {
    asr && matches!(f16_m, 8 | 16)
}

impl NemotronTranscribeGpu {
    pub fn load(gpu: &Gpu, path: &Path, enc_fmt: WeightFmt) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        ensure!(
            pee_device_ok(gpu.supports_asr(), gpu.coopmat.f16_m),
            "Nemotron 3.5 Transcribe on Vulkan requires Intel Arc XMX (8x16x16) or AMD RDNA 3/3.5 Wave32 WMMA (16x16x16) F16 coopmat + subgroup size control"
        );
        ensure!(
            matches!(enc_fmt, WeightFmt::F16),
            "Nemotron 3.5 Transcribe on Metal/Vulkan currently supports the F16 PEE encoder (--quant f16)"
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
        let align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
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
        if let Ok(path) = std::env::var("NEMOTRON_PEE_DUMP") {
            // Parity harness: raw little-endian f32 [t_enc, hidden] rows for
            // tools/transcribe_reference/run_pee_reference.py --compare.
            let bytes: Vec<u8> = audio_emb.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&path, &bytes).with_context(|| format!("write NEMOTRON_PEE_DUMP {path}"))?;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Write;

    #[test]
    fn pee_device_ok_accepts_rdna_and_intel_xmx_only() {
        assert!(pee_device_ok(true, 16)); // AMD RDNA Wave32 16x16x16
        assert!(pee_device_ok(true, 8)); // Intel Xe2/Xe3 XMX 8x16x16
        assert!(!pee_device_ok(true, 0)); // no cooperative matrix
        assert!(!pee_device_ok(false, 8)); // no subgroup-size control / ASR support
        assert!(!pee_device_ok(false, 16));
    }

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
            lo + (hi - lo) * u
        }
        fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32(lo, hi)).collect()
        }
    }

    fn try_gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(g) => {
                #[cfg(not(target_os = "macos"))]
                if !pee_device_ok(g.supports_asr(), g.coopmat.f16_m) {
                    return None;
                }
                Some(g)
            }
            Err(_) => None,
        }
    }

    fn write_test_gguf(path: &Path, tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) -> Result<()> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 KV: general.architecture = "pee"
        let k = b"general.architecture";
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k);
        hdr.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        let v = b"pee";
        hdr.extend_from_slice(&(v.len() as u64).to_le_bytes());
        hdr.extend_from_slice(v);
        let mut off = 0u64;
        for (name, dims, ty, data) in tensors {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            off = (off + data.len() as u64).next_multiple_of(32);
        }
        let pad = hdr.len().next_multiple_of(32) - hdr.len();
        hdr.resize(hdr.len() + pad, 0);
        let mut f = std::fs::File::create(path)?;
        f.write_all(&hdr)?;
        for (_, _, _, data) in tensors {
            f.write_all(data)?;
            let p = data.len().next_multiple_of(32) - data.len();
            if p > 0 {
                f.write_all(&vec![0u8; p])?;
            }
        }
        Ok(())
    }

    fn build_synth_pee(cfg: &PeeConfig, seed: u64) -> (Vec<(String, Vec<u64>, u32, Vec<u8>)>, HashMap<String, Vec<f32>>) {
        let mut rng = Rng(seed);
        let mut tensors = Vec::new();
        let mut map = HashMap::new();
        let mut add = |name: String, dims: Vec<u64>, is_f16: bool, vals: Vec<f32>| {
            if is_f16 {
                let bits: Vec<u16> = vals.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
                let rounded: Vec<f32> = bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                map.insert(name.clone(), rounded);
                tensors.push((name, dims, 1u32, bytemuck::cast_slice(&bits).to_vec()));
            } else {
                let bytes = bytemuck::cast_slice(&vals).to_vec();
                map.insert(name.clone(), vals);
                tensors.push((name, dims, 0u32, bytes));
            }
        };
        for (prefix, b) in [("asr", &cfg.asr), ("diar", &cfg.diar)] {
            let d = b.d_model;
            let k_in = b.feat_in * b.subsampling_factor;
            let sc = 1.0 / (k_in as f32).sqrt();
            add(format!("{prefix}.pre_encode.proj.weight"), vec![k_in as u64, d as u64], true, rng.vec(d * k_in, -sc, sc));
            add(format!("{prefix}.embed_norm.weight"), vec![d as u64], false, rng.vec(d, 0.8, 1.2));
            add(format!("{prefix}.embed_norm.bias"), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
            let sd = 1.0 / (d as f32).sqrt();
            let sff = 1.0 / (b.ff_hidden as f32).sqrt();
            for l in 0..b.n_layers {
                let p = format!("{prefix}.layers.{l}");
                add(format!("{p}.norm1.weight"), vec![d as u64], false, rng.vec(d, 0.8, 1.2));
                add(format!("{p}.norm1.bias"), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
                add(format!("{p}.attn.w_qkv.weight"), vec![d as u64, (3 * d) as u64], true, rng.vec(3 * d * d, -sd, sd));
                if b.qk_norm {
                    add(format!("{p}.attn.q_norm.weight"), vec![b.head_dim as u64], false, rng.vec(b.head_dim, 0.8, 1.2));
                    add(format!("{p}.attn.q_norm.bias"), vec![b.head_dim as u64], false, rng.vec(b.head_dim, -0.1, 0.1));
                    add(format!("{p}.attn.k_norm.weight"), vec![b.head_dim as u64], false, rng.vec(b.head_dim, 0.8, 1.2));
                    add(format!("{p}.attn.k_norm.bias"), vec![b.head_dim as u64], false, rng.vec(b.head_dim, -0.1, 0.1));
                }
                add(format!("{p}.attn.out_proj.weight"), vec![d as u64, d as u64], true, rng.vec(d * d, -sd, sd));
                add(format!("{p}.attn.out_proj.bias"), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
                add(format!("{p}.norm2.weight"), vec![d as u64], false, rng.vec(d, 0.8, 1.2));
                add(format!("{p}.norm2.bias"), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
                add(format!("{p}.ffn.net.0.weight"), vec![d as u64, b.ff_hidden as u64], true, rng.vec(b.ff_hidden * d, -sd, sd));
                add(format!("{p}.ffn.net.0.bias"), vec![b.ff_hidden as u64], false, rng.vec(b.ff_hidden, -0.1, 0.1));
                add(format!("{p}.ffn.net.3.weight"), vec![b.ff_hidden as u64, d as u64], true, rng.vec(d * b.ff_hidden, -sff, sff));
                add(format!("{p}.ffn.net.3.bias"), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
            }
            add(format!("{prefix}.final_norm.weight"), vec![d as u64], false, rng.vec(d, 0.8, 1.2));
            add(format!("{prefix}.final_norm.bias"), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
        }
        let hh = cfg.tf_d_model;
        let diar_d = cfg.diar.d_model;
        let c_out = cfg.upsample_factor * hh;
        let n_spk = cfg.num_speakers;
        let d = cfg.asr.d_model;
        add("diar.head.encoder_proj.weight".into(), vec![diar_d as u64, hh as u64], true, rng.vec(hh * diar_d, -0.15, 0.15));
        add("diar.head.encoder_proj.bias".into(), vec![hh as u64], false, rng.vec(hh, -0.1, 0.1));
        add("diar.head.subpixel_upsample.weight".into(), vec![3, hh as u64, c_out as u64], true, rng.vec(c_out * hh * 3, -0.1, 0.1));
        add("diar.head.subpixel_upsample.bias".into(), vec![c_out as u64], false, rng.vec(c_out, -0.1, 0.1));
        add("diar.head.first_hidden_to_hidden.weight".into(), vec![hh as u64, hh as u64], true, rng.vec(hh * hh, -0.15, 0.15));
        add("diar.head.first_hidden_to_hidden.bias".into(), vec![hh as u64], false, rng.vec(hh, -0.1, 0.1));
        add("diar.head.single_hidden_to_spks.weight".into(), vec![hh as u64, n_spk as u64], true, rng.vec(n_spk * hh, -0.05, 0.05));
        // Alternating +/-1.0 biases keep speaker probabilities away from the 0.5 step boundary.
        let spk_b: Vec<f32> = (0..n_spk).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        add("diar.head.single_hidden_to_spks.bias".into(), vec![n_spk as u64], false, spk_b);
        add("fusion.diar_norm.weight".into(), vec![n_spk as u64], false, rng.vec(n_spk, 0.8, 1.2));
        add("fusion.diar_norm.bias".into(), vec![n_spk as u64], false, rng.vec(n_spk, -0.1, 0.1));
        add("fusion.diar_kernel".into(), vec![d as u64, n_spk as u64], false, rng.vec(n_spk * d, -0.1, 0.1));
        add("fusion.asr_norm.weight".into(), vec![d as u64], false, rng.vec(d, 0.8, 1.2));
        add("fusion.asr_norm.bias".into(), vec![d as u64], false, rng.vec(d, -0.1, 0.1));
        add("fusion.proj.weight".into(), vec![d as u64, cfg.proj_dim as u64], true, rng.vec(cfg.proj_dim * d, -0.1, 0.1));
        add("fusion.proj.bias".into(), vec![cfg.proj_dim as u64], false, rng.vec(cfg.proj_dim, -0.1, 0.1));
        (tensors, map)
    }

    fn cpu_ln(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let inv = 1.0 / (var + PEE_LN_EPS as f64).sqrt();
        (0..x.len()).map(|i| (((x[i] as f64 - mean) * inv) as f32) * w[i] + b[i]).collect()
    }

    fn cpu_gemm(x: &[f32], t: usize, k: usize, w: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * m];
        for r in 0..t {
            for o in 0..m {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += x[r * k + kk] as f64 * w[o * k + kk] as f64;
                }
                out[r * m + o] = acc as f32;
            }
        }
        out
    }

    fn cpu_gelu_erf(x: f32) -> f32 {
        let a = x * 0.7071067811865475f32;
        let s = if a < 0.0 { -1.0 } else { 1.0 };
        let ax = a.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        0.5 * x * (1.0 + s * (1.0 - poly * (-ax * ax).exp()))
    }

    fn cpu_branch(
        prefix: &str,
        cfg: &PeeBranchConfig,
        mel: &[f32],
        t_mel: usize,
        w: &HashMap<String, Vec<f32>>,
        rope: &[f32],
    ) -> Vec<f32> {
        let sub = cfg.subsampling_factor;
        let t_enc = t_mel.div_ceil(sub);
        let k_in = cfg.feat_in * sub;
        let d = cfg.d_model;
        let mut inp = vec![0.0f32; t_enc * k_in];
        let n = (t_mel * cfg.feat_in).min(inp.len());
        inp[..n].copy_from_slice(&mel[..n]);
        let pre = cpu_gemm(&inp, t_enc, k_in, &w[&format!("{prefix}.pre_encode.proj.weight")], d);
        let mut h = vec![0.0f32; t_enc * d];
        for t in 0..t_enc {
            let ln = cpu_ln(&pre[t * d..(t + 1) * d], &w[&format!("{prefix}.embed_norm.weight")], &w[&format!("{prefix}.embed_norm.bias")]);
            h[t * d..(t + 1) * d].copy_from_slice(&ln);
        }
        let nh = cfg.n_heads;
        let dh = cfg.head_dim;
        let rot = cfg.rotary_dims;
        let half_r = rot / 2;
        let scale = 1.0 / (dh as f32).sqrt();
        for l in 0..cfg.n_layers {
            let p = format!("{prefix}.layers.{l}");
            let mut xnorm = vec![0.0f32; t_enc * d];
            for t in 0..t_enc {
                let ln = cpu_ln(&h[t * d..(t + 1) * d], &w[&format!("{p}.norm1.weight")], &w[&format!("{p}.norm1.bias")]);
                xnorm[t * d..(t + 1) * d].copy_from_slice(&ln);
            }
            let qkv = cpu_gemm(&xnorm, t_enc, d, &w[&format!("{p}.attn.w_qkv.weight")], 3 * d);
            let mut q = vec![0.0f32; nh * t_enc * dh];
            let mut k = vec![0.0f32; nh * t_enc * dh];
            let mut v = vec![0.0f32; nh * t_enc * dh];
            for t in 0..t_enc {
                for hd in 0..nh {
                    let base = t * 3 * d + hd * dh;
                    let mut qv = qkv[base..base + dh].to_vec();
                    let mut kv = qkv[base + d..base + d + dh].to_vec();
                    if cfg.qk_norm {
                        qv = cpu_ln(&qv, &w[&format!("{p}.attn.q_norm.weight")], &w[&format!("{p}.attn.q_norm.bias")]);
                        kv = cpu_ln(&kv, &w[&format!("{p}.attn.k_norm.weight")], &w[&format!("{p}.attn.k_norm.bias")]);
                    }
                    let (mut qr, mut kr) = (qv.clone(), kv.clone());
                    for i in 0..rot {
                        let j = if i < half_r { i } else { i - half_r };
                        let cs = rope[(t * half_r + j) * 2];
                        let sn = rope[(t * half_r + j) * 2 + 1];
                        if i < half_r {
                            qr[i] = qv[i] * cs - qv[i + half_r] * sn;
                            kr[i] = kv[i] * cs - kv[i + half_r] * sn;
                        } else {
                            qr[i] = qv[j] * sn + qv[i] * cs;
                            kr[i] = kv[j] * sn + kv[i] * cs;
                        }
                    }
                    let dst = (hd * t_enc + t) * dh;
                    q[dst..dst + dh].copy_from_slice(&qr);
                    k[dst..dst + dh].copy_from_slice(&kr);
                    v[dst..dst + dh].copy_from_slice(&qkv[base + 2 * d..base + 2 * d + dh]);
                }
            }
            let mut attn_o = vec![0.0f32; t_enc * d];
            for hd in 0..nh {
                for qt in 0..t_enc {
                    let mut sc = vec![0.0f32; t_enc];
                    let mut mx = f32::NEG_INFINITY;
                    for kt in 0..t_enc {
                        let mut s = 0.0f32;
                        for dd in 0..dh {
                            s += q[(hd * t_enc + qt) * dh + dd] * k[(hd * t_enc + kt) * dh + dd];
                        }
                        s *= scale;
                        sc[kt] = s;
                        mx = mx.max(s);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut sc { *s = (*s - mx).exp(); sum += *s; }
                    for dd in 0..dh {
                        let mut acc = 0.0f32;
                        for kt in 0..t_enc {
                            acc += (sc[kt] / sum) * v[(hd * t_enc + kt) * dh + dd];
                        }
                        attn_o[qt * d + hd * dh + dd] = acc;
                    }
                }
            }
            let o_proj = cpu_gemm(&attn_o, t_enc, d, &w[&format!("{p}.attn.out_proj.weight")], d);
            let ob = &w[&format!("{p}.attn.out_proj.bias")];
            for t in 0..t_enc {
                for i in 0..d {
                    h[t * d + i] += o_proj[t * d + i] + ob[i];
                }
                let ln = cpu_ln(&h[t * d..(t + 1) * d], &w[&format!("{p}.norm2.weight")], &w[&format!("{p}.norm2.bias")]);
                xnorm[t * d..(t + 1) * d].copy_from_slice(&ln);
            }
            let mut ff = cpu_gemm(&xnorm, t_enc, d, &w[&format!("{p}.ffn.net.0.weight")], cfg.ff_hidden);
            let ffb = &w[&format!("{p}.ffn.net.0.bias")];
            for t in 0..t_enc {
                for i in 0..cfg.ff_hidden {
                    ff[t * cfg.ff_hidden + i] = cpu_gelu_erf(ff[t * cfg.ff_hidden + i] + ffb[i]);
                }
            }
            let ff_out = cpu_gemm(&ff, t_enc, cfg.ff_hidden, &w[&format!("{p}.ffn.net.3.weight")], d);
            let ffob = &w[&format!("{p}.ffn.net.3.bias")];
            for t in 0..t_enc {
                for i in 0..d {
                    h[t * d + i] += ff_out[t * d + i] + ffob[i];
                }
            }
        }
        let mut out = vec![0.0f32; t_enc * d];
        for t in 0..t_enc {
            let ln = cpu_ln(&h[t * d..(t + 1) * d], &w[&format!("{prefix}.final_norm.weight")], &w[&format!("{prefix}.final_norm.bias")]);
            out[t * d..(t + 1) * d].copy_from_slice(&ln);
        }
        out
    }

    fn cpu_pee_window(cfg: &PeeConfig, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize, w: &HashMap<String, Vec<f32>>) -> Vec<f32> {
        let t_enc = t_mel.div_ceil(8);
        let rope = kernels::nemotron3_diar::rope_table(PEE_MAX_WIN_FRAMES, 64, 10_000.0);
        let mut asr = cpu_branch("asr", &cfg.asr, norm_mel, t_mel, w, &rope);
        let diar = cpu_branch("diar", &cfg.diar, raw_mel, t_mel, w, &rope);
        let hh = cfg.tf_d_model;
        let mut head = cpu_gemm(&diar, t_enc, cfg.diar.d_model, &w["diar.head.encoder_proj.weight"], hh);
        for t in 0..t_enc {
            for i in 0..hh { head[t * hh + i] += w["diar.head.encoder_proj.bias"][i]; }
        }
        let c_out = cfg.upsample_factor * hh;
        let conv_w = &w["diar.head.subpixel_upsample.weight"];
        let mut conv = vec![0.0f32; t_enc * c_out];
        for t in 0..t_enc {
            for o in 0..c_out {
                let mut acc = w["diar.head.subpixel_upsample.bias"][o];
                for c in 0..hh {
                    for k in 0..3 {
                        let tt = t as isize + k as isize - 1;
                        if tt >= 0 && (tt as usize) < t_enc {
                            acc += conv_w[(o * hh + c) * 3 + k] * head[tt as usize * hh + c];
                        }
                    }
                }
                conv[t * c_out + o] = acc.max(0.0);
            }
        }
        let t8 = t_enc * cfg.upsample_factor;
        let mut h1 = cpu_gemm(&conv, t8, hh, &w["diar.head.first_hidden_to_hidden.weight"], hh);
        for r in 0..t8 {
            for i in 0..hh { h1[r * hh + i] = (h1[r * hh + i] + w["diar.head.first_hidden_to_hidden.bias"][i]).max(0.0); }
        }
        let n_spk = cfg.num_speakers;
        let spks = cpu_gemm(&h1, t8, hh, &w["diar.head.single_hidden_to_spks.weight"], n_spk);
        let d = cfg.asr.d_model;
        for t in 0..t_enc {
            let mut spk_v = vec![0.0f32; n_spk];
            for sp in 0..n_spk {
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for k in 0..8 {
                    let mf = t * 8 + k;
                    if mf < t_mel {
                        let lg = spks[mf * n_spk + sp] + w["diar.head.single_hidden_to_spks.bias"][sp];
                        num += 1.0 / (1.0 + (-lg).exp());
                        den += 1.0;
                    }
                }
                spk_v[sp] = if den > 0.0 && num / den > cfg.speaker_activity_threshold { 1.0 } else { 0.0 };
            }
            let spk_ln = cpu_ln(&spk_v, &w["fusion.diar_norm.weight"], &w["fusion.diar_norm.bias"]);
            let asr_ln = cpu_ln(&asr[t * d..(t + 1) * d], &w["fusion.asr_norm.weight"], &w["fusion.asr_norm.bias"]);
            let dk = &w["fusion.diar_kernel"];
            for i in 0..d {
                let mut inf = 0.0f32;
                for sp in 0..n_spk { inf += spk_ln[sp] * dk[sp * d + i]; }
                asr[t * d + i] = asr_ln[i] + inf;
            }
        }
        let mut proj = cpu_gemm(&asr, t_enc, d, &w["fusion.proj.weight"], cfg.proj_dim);
        let pb = &w["fusion.proj.bias"];
        for t in 0..t_enc {
            for i in 0..cfg.proj_dim { proj[t * cfg.proj_dim + i] += pb[i]; }
        }
        proj
    }

    fn cpu_pee_audio(cfg: &PeeConfig, raw_mel: &[f32], norm_mel: &[f32], t_mel: usize, w: &HashMap<String, Vec<f32>>) -> Vec<f32> {
        let sub = cfg.asr.subsampling_factor;
        let t_enc_total = t_mel.div_ceil(sub);
        let core_len = cfg.online_inference_length;
        if t_enc_total <= core_len {
            return cpu_pee_window(cfg, raw_mel, norm_mel, t_mel, w);
        }
        let mut all = Vec::with_capacity(t_enc_total * cfg.proj_dim);
        let mut cs = 0usize;
        while cs < t_enc_total {
            let ce = (cs + core_len).min(t_enc_total);
            let ws = cs.saturating_sub(cfg.chunk_left_context);
            let we = (ce + cfg.chunk_right_context).min(t_enc_total);
            let ms = ws * sub;
            let me = (we * sub).min(t_mel);
            let win = cpu_pee_window(cfg, &raw_mel[ms * cfg.n_mels..me * cfg.n_mels], &norm_mel[ms * cfg.n_mels..me * cfg.n_mels], me - ms, w);
            all.extend_from_slice(&win[(cs - ws) * cfg.proj_dim..(ce - ws) * cfg.proj_dim]);
            cs = ce;
        }
        all
    }

    fn synth_pee_config(online_len: usize) -> PeeConfig {
        PeeConfig {
            asr: PeeBranchConfig {
                feat_in: 128, d_model: 128, n_heads: 1, head_dim: 128, n_layers: 2,
                ff_hidden: 256, subsampling_factor: 8, rotary_dims: 64, qk_norm: true, pre_block_norm: true,
            },
            diar: PeeBranchConfig {
                feat_in: 128, d_model: 64, n_heads: 1, head_dim: 64, n_layers: 2,
                ff_hidden: 128, subsampling_factor: 8, rotary_dims: 64, qk_norm: false, pre_block_norm: true,
            },
            num_speakers: 8, tf_d_model: 32, upsample_factor: 8, speaker_activity_threshold: 0.5,
            proj_dim: 128, sample_rate: 16000, n_fft: 512, n_mels: 128, win_length: 400, hop_length: 160,
            online_inference_length: online_len, chunk_left_context: 2, chunk_right_context: 2,
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb).max(1e-12)
    }

    #[test]
    fn pee_gpu_full_pipeline_matches_cpu_reference() -> Result<()> {
        let Some(gpu) = try_gpu() else { return Ok(()) };
        let cfg_slide = synth_pee_config(16);
        let (tensors, wmap) = build_synth_pee(&cfg_slide, 701);
        let path = std::env::temp_dir().join(format!("lunatic-synth-pee-{}.gguf", std::process::id()));
        write_test_gguf(&path, &tensors)?;
        let g = Gguf::open(&path)?;

        let mut rng = Rng(909);
        // 1) Short single window (t_mel=69, t_enc=9) and 2) Sliding multi-window (t_mel=293, t_enc=37)
        let mut pee = PeeGpu::load(&gpu, &g, cfg_slide.clone())?;
        for t_mel in [69usize, 293usize] {
            let raw = rng.vec(t_mel * cfg_slide.n_mels, -1.0, 1.0);
            let norm = rng.vec(t_mel * cfg_slide.n_mels, -1.0, 1.0);
            let (got, t_enc) = pee.encode_audio(&gpu, &raw, &norm, t_mel)?;
            let want = cpu_pee_audio(&cfg_slide, &raw, &norm, t_mel, &wmap);
            assert_eq!(t_enc, t_mel.div_ceil(8));
            assert_eq!(got.len(), want.len());
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let cos = cosine(&got, &want);
            println!("pee_gpu full (t_mel={t_mel}, t_enc={t_enc}) err={err:.3e} cos={cos:.6}");
            assert!(cos > 0.9995 && err < 0.05, "t_mel={t_mel}: err={err} cos={cos}");
        }

        // 3) Wide single window crossing Metal's 64-row diarizer attention boundary (t_enc=70 > 64)
        let cfg_wide = synth_pee_config(80);
        let mut pee_wide = PeeGpu::load(&gpu, &g, cfg_wide.clone())?;
        let t_mel = 557usize;
        let raw = rng.vec(t_mel * cfg_wide.n_mels, -1.0, 1.0);
        let norm = rng.vec(t_mel * cfg_wide.n_mels, -1.0, 1.0);
        let (got, t_enc) = pee_wide.encode_audio(&gpu, &raw, &norm, t_mel)?;
        let want = cpu_pee_audio(&cfg_wide, &raw, &norm, t_mel, &wmap);
        assert_eq!(t_enc, 70);
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cos = cosine(&got, &want);
        println!("pee_gpu wide (t_mel={t_mel}, t_enc={t_enc}) err={err:.3e} cos={cos:.6}");
        assert!(cos > 0.9995 && err < 0.05, "wide t_mel={t_mel}: err={err} cos={cos}");

        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn load_rejects_non_f16_encoder_quant() {
        let Some(gpu) = try_gpu() else { return };
        let err = match NemotronTranscribeGpu::load(&gpu, Path::new("/nonexistent"), WeightFmt::Q4_1) {
            Ok(_) => panic!("expected non-F16 encoder quant to fail"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.to_ascii_lowercase().contains("f16"), "expected f16 error, got: {err}");
    }

    #[test]
    fn nemotron_h_d128_splice_and_mtp_parity() -> Result<()> {
        use crate::nemotron_h::NemotronHCpu;
        use quant::Canonical;

        let Some(gpu) = try_gpu() else { return Ok(()) };
        let e = 320u64;
        let vocab = 256u64;
        let n_ff_exp = 192u64;
        let n_ff_sh = 320u64;
        let n_exp = 8u64;
        let k_exp = 2u64;
        let n_head = 4u64;
        let n_kv = 2u64;
        let hd = 64u64;
        let d_inner = 256u64;
        let n_head_ssm = 4u64;
        let hd_ssm = 64u64;
        let d_state = 128u64; // Exercises NH_OP_MAMBA2_SSM_SCAN N == 128 fast path!
        let n_grp = 1u64;
        let d_xbc = d_inner + 2 * n_grp * d_state;
        let d_in = d_inner + d_xbc + n_head_ssm;
        let q = Canonical::Q8;
        let q_id = (0..=50u32)
            .find(|&id| GgufType::from_u32(id) == Some(q.ggml()))
            .expect("Q8 ggml id");

        let mut rng = Rng(4242);
        let f32_bytes = |v: &[f32]| bytemuck::cast_slice(v).to_vec();
        let synth_q8 = |n_elems: usize, rng: &mut Rng| -> Vec<u8> {
            let be = q.block_elems() as usize;
            let bb = q.block_bytes() as usize;
            let n_blks = n_elems / be;
            let mut out = vec![0u8; n_blks * bb];
            for bi in 0..n_blks {
                let blk = &mut out[bi * bb..(bi + 1) * bb];
                let sc = 0.0008f32 * (0.7 + ((bi % 5) as f32) * 0.15);
                blk[0..2].copy_from_slice(&f16::from_f32(sc).to_bits().to_le_bytes());
                for b in &mut blk[2..] {
                    *b = (rng.next_u64() >> 56) as u8;
                }
            }
            out
        };

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let push_f32 = |ts: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: String, dims: Vec<u64>, lo: f32, hi: f32, rng: &mut Rng| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            ts.push((name, dims, 0u32, f32_bytes(&rng.vec(n, lo, hi))));
        };
        let push_q = |ts: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: String, dims: Vec<u64>, rng: &mut Rng| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            ts.push((name, dims, q_id, synth_q8(n, rng)));
        };

        push_f32(&mut tensors, "token_embd.weight".into(), vec![e, vocab], -0.5, 0.5, &mut rng);
        // Layer 0: Mamba-2 (N = 128, P = 64)
        push_f32(&mut tensors, "blk.0.attn_norm.weight".into(), vec![e], 0.85, 1.15, &mut rng);
        push_q(&mut tensors, "blk.0.ssm_in.weight".into(), vec![e, d_in], &mut rng);
        push_f32(&mut tensors, "blk.0.ssm_conv1d.weight".into(), vec![4, d_xbc], -0.25, 0.25, &mut rng);
        push_f32(&mut tensors, "blk.0.ssm_conv1d.bias".into(), vec![d_xbc], -0.1, 0.1, &mut rng);
        push_f32(&mut tensors, "blk.0.ssm_dt.bias".into(), vec![n_head_ssm], -1.0, 0.0, &mut rng);
        push_f32(&mut tensors, "blk.0.ssm_a".into(), vec![n_head_ssm], -2.3, -0.7, &mut rng);
        push_f32(&mut tensors, "blk.0.ssm_d".into(), vec![n_head_ssm], 0.2, 0.8, &mut rng);
        push_f32(&mut tensors, "blk.0.ssm_norm.weight".into(), vec![d_inner], 0.8, 1.2, &mut rng);
        push_q(&mut tensors, "blk.0.ssm_out.weight".into(), vec![d_inner, e], &mut rng);

        // Layer 1 & 3: MoE, Layer 2: Attention, Layer 4: inline NextN MTP
        let add_moe = |il: u32, norm_name: &str, ts: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, rng: &mut Rng| {
            push_f32(ts, format!("blk.{il}.{norm_name}"), vec![e], 0.85, 1.15, rng);
            push_f32(ts, format!("blk.{il}.ffn_gate_inp.weight"), vec![e, n_exp], -0.25, 0.25, rng);
            push_f32(ts, format!("blk.{il}.exp_probs_b.bias"), vec![n_exp], -0.2, 0.2, rng);
            push_q(ts, format!("blk.{il}.ffn_up_exps.weight"), vec![e, n_ff_exp, n_exp], rng);
            push_q(ts, format!("blk.{il}.ffn_down_exps.weight"), vec![n_ff_exp, e, n_exp], rng);
            push_q(ts, format!("blk.{il}.ffn_up_shexp.weight"), vec![e, n_ff_sh], rng);
            push_q(ts, format!("blk.{il}.ffn_down_shexp.weight"), vec![n_ff_sh, e], rng);
        };
        let add_attn = |il: u32, ts: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, rng: &mut Rng| {
            push_f32(ts, format!("blk.{il}.attn_norm.weight"), vec![e], 0.85, 1.15, rng);
            push_q(ts, format!("blk.{il}.attn_q.weight"), vec![e, n_head * hd], rng);
            push_q(ts, format!("blk.{il}.attn_k.weight"), vec![e, n_kv * hd], rng);
            push_q(ts, format!("blk.{il}.attn_v.weight"), vec![e, n_kv * hd], rng);
            push_q(ts, format!("blk.{il}.attn_output.weight"), vec![n_head * hd, e], rng);
        };
        add_moe(1, "attn_norm.weight", &mut tensors, &mut rng);
        add_attn(2, &mut tensors, &mut rng);
        add_moe(3, "attn_norm.weight", &mut tensors, &mut rng);
        // Inline MTP block 4
        push_f32(&mut tensors, "blk.4.nextn.enorm.weight".into(), vec![e], 0.85, 1.15, &mut rng);
        push_f32(&mut tensors, "blk.4.nextn.hnorm.weight".into(), vec![e], 0.85, 1.15, &mut rng);
        push_q(&mut tensors, "blk.4.nextn.eh_proj.weight".into(), vec![2 * e, e], &mut rng);
        add_attn(4, &mut tensors, &mut rng);
        add_moe(4, "post_attention_norm.weight", &mut tensors, &mut rng);
        push_f32(&mut tensors, "blk.4.nextn.shared_head_norm.weight".into(), vec![e], 0.85, 1.15, &mut rng);
        push_f32(&mut tensors, "output_norm.weight".into(), vec![e], 0.85, 1.15, &mut rng);
        push_q(&mut tensors, "output.weight".into(), vec![e, vocab], &mut rng);

        // Write GGUF header with nemotron_h_moe metadata
        let mut hdr = Vec::new();
        let put_str = |v: &mut Vec<u8>, s: &str| {
            v.extend_from_slice(&(s.len() as u64).to_le_bytes());
            v.extend_from_slice(s.as_bytes());
        };
        let kv_str = |v: &mut Vec<u8>, k: &str, val: &str| {
            put_str(v, k); v.extend_from_slice(&8u32.to_le_bytes()); put_str(v, val);
        };
        let kv_u32 = |v: &mut Vec<u8>, k: &str, val: u32| {
            put_str(v, k); v.extend_from_slice(&4u32.to_le_bytes()); v.extend_from_slice(&val.to_le_bytes());
        };
        let kv_f32 = |v: &mut Vec<u8>, k: &str, val: f32| {
            put_str(v, k); v.extend_from_slice(&6u32.to_le_bytes()); v.extend_from_slice(&val.to_le_bytes());
        };
        let kv_bool = |v: &mut Vec<u8>, k: &str, val: bool| {
            put_str(v, k); v.extend_from_slice(&7u32.to_le_bytes()); v.push(u8::from(val));
        };
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&23u64.to_le_bytes());
        kv_str(&mut hdr, "general.architecture", "nemotron_h_moe");
        kv_u32(&mut hdr, "nemotron_h_moe.block_count", 5);
        kv_u32(&mut hdr, "nemotron_h_moe.embedding_length", e as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.vocab_size", vocab as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.context_length", 1024);
        kv_u32(&mut hdr, "nemotron_h_moe.attention.head_count", n_head as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.attention.head_count_kv", n_kv as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.attention.key_length", hd as u32);
        kv_f32(&mut hdr, "nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5);
        kv_f32(&mut hdr, "nemotron_h_moe.attention.layer_norm_epsilon", 1e-5);
        kv_u32(&mut hdr, "nemotron_h_moe.ssm.inner_size", d_inner as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.ssm.state_size", d_state as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.ssm.group_count", n_grp as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.ssm.time_step_rank", n_head_ssm as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.ssm.head_dim", hd_ssm as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.ssm.conv_kernel", 4);
        kv_u32(&mut hdr, "nemotron_h_moe.expert_count", n_exp as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.expert_used_count", k_exp as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.expert_feed_forward_length", n_ff_exp as u32);
        kv_u32(&mut hdr, "nemotron_h_moe.expert_shared_feed_forward_length", n_ff_sh as u32);
        kv_bool(&mut hdr, "nemotron_h_moe.expert_weights_norm", true);
        kv_f32(&mut hdr, "nemotron_h_moe.expert_weights_scale", 2.5);
        put_str(&mut hdr, "nemotron_h_moe.hybrid.layer_type");
        hdr.extend_from_slice(&9u32.to_le_bytes());
        hdr.extend_from_slice(&8u32.to_le_bytes());
        hdr.extend_from_slice(&5u64.to_le_bytes());
        for s in ["mamba", "moe", "attention", "moe", "nextn"] {
            put_str(&mut hdr, s);
        }

        let mut off = 0u64;
        for (name, dims, ty, data) in &tensors {
            put_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            off = (off + data.len() as u64).next_multiple_of(32);
        }
        let pad = hdr.len().next_multiple_of(32) - hdr.len();
        hdr.resize(hdr.len() + pad, 0);

        let path = std::env::temp_dir().join(format!("lunatic-synth-nh-d128-{}.gguf", std::process::id()));
        let sc_path = path.with_extension("qsc");
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&hdr)?;
            for (_, _, _, data) in &tensors {
                f.write_all(data)?;
                let p = data.len().next_multiple_of(32) - data.len();
                if p > 0 { f.write_all(&vec![0u8; p])?; }
            }
        }
        let g = Gguf::open(&path)?;
        let align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        sidecar::build(&g, &sc_path, align)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;
        let mut llm = NemotronHGpu::new_with_mtp_vocab(&g, &cfg, &sc, &gpu, 256, None, Some(vocab as usize))?;
        assert!(llm.has_mtp(), "inline MTP block must load");

        // 1) Verify N=128 Mamba-2 prefill + M=1 single-token decode against NemotronHCpu
        let prompt = [3u32, 17, 42, 7, 91, 12];
        let cpu = NemotronHCpu::new(cfg.clone());
        let (cpu_pf_logits, _, _) = cpu.eval_sequence(&g, None, &prompt, None)?;
        let gpu_pf_logits = llm.prefill_range(&gpu, &prompt, 0, true)?.context("prefill logits")?;
        let cos_pf = cosine(&gpu_pf_logits, &cpu_pf_logits);
        let err_pf = gpu_pf_logits.iter().zip(&cpu_pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("nh d128 prefill cos={cos_pf:.6} err={err_pf:.3e}");
        assert!(cos_pf > 0.999 && err_pf < 5e-2, "d128 prefill mismatch: cos={cos_pf} err={err_pf}");

        // Single-token decode steps (t_end == 1 in NH_OP_MAMBA2_SSM_SCAN N == 128!)
        let mut seq = prompt.to_vec();
        for step in 0..8usize {
            let tok = ((step * 29 + 5) % vocab as usize) as u32;
            let (_, gl) = llm.step(&gpu, tok, seq.len() as u32)?;
            seq.push(tok);
            let (cl, _, _) = cpu.eval_sequence(&g, None, &seq, None)?;
            let c = cosine(&gl, &cl);
            let er = gl.iter().zip(&cl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("nh d128 M=1 decode step {step}: cos={c:.6} err={er:.3e}");
            assert!(c > 0.999 && er < 0.15, "d128 M=1 decode step {step} mismatch: cos={c} err={er}");
        }

        // 2) Verify `prefill_embeddings` matches `prefill_range` on pure token embeddings
        let esz = e as usize;
        let mut tok_emb = vec![0.0f32; prompt.len() * esz];
        for (i, &t) in prompt.iter().enumerate() {
            llm.embed_token(t, &mut tok_emb[i * esz..(i + 1) * esz]);
        }
        llm.reset_state(&gpu)?;
        let emb_logits = llm
            .prefill_embeddings(&gpu, &tok_emb, Some(&tok_emb[esz..]), 0, true)?
            .context("prefill_embeddings logits")?;
        let err_eq = emb_logits.iter().zip(&gpu_pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("nh d128 prefill_embeddings vs prefill_range err={err_eq:.3e}");
        assert!(err_eq < 1e-4, "prefill_embeddings diverged from prefill_range: err={err_eq}");

        // 3) Splice synthetic audio embeddings between prefix and suffix, and check
        //    greedy_decode_from_prefill(use_mtp = true) == greedy_decode_from_prefill(use_mtp = false)
        let prefix = [1u32, 5, 9];
        let suffix = [14u32, 22];
        let n_audio = 5usize;
        let prompt_len = prefix.len() + n_audio + suffix.len();
        let mut spliced = vec![0.0f32; prompt_len * esz];
        for (i, &t) in prefix.iter().enumerate() {
            llm.embed_token(t, &mut spliced[i * esz..(i + 1) * esz]);
        }
        let audio = rng.vec(n_audio * esz, -0.4, 0.4);
        spliced[prefix.len() * esz..(prefix.len() + n_audio) * esz].copy_from_slice(&audio);
        for (i, &t) in suffix.iter().enumerate() {
            let row = prefix.len() + n_audio + i;
            llm.embed_token(t, &mut spliced[row * esz..(row + 1) * esz]);
        }

        llm.reset_state(&gpu)?;
        let lg_plain = llm.prefill_embeddings(&gpu, &spliced, None, 0, true)?.context("plain logits")?;
        let (ids_plain, _, _) = llm.greedy_decode_from_prefill(&gpu, &lg_plain, prompt_len, 999_999, 12, false)?;

        llm.reset_state(&gpu)?;
        let lg_mtp = llm.prefill_embeddings(&gpu, &spliced, Some(&spliced[esz..]), 0, true)?.context("mtp logits")?;
        let (ids_mtp, acc, draft) = llm.greedy_decode_from_prefill(&gpu, &lg_mtp, prompt_len, 999_999, 12, true)?;
        println!("nh d128 spliced decode: plain={ids_plain:?} mtp={ids_mtp:?} (acc={acc}/{draft})");
        assert_eq!(ids_mtp, ids_plain, "MTP spliced decode must be identical to plain greedy decode");
        assert!(draft > 0, "MTP must draft tokens when use_mtp=true");

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&sc_path);
        Ok(())
    }

    #[test]
    fn mamba2_ssm_scan_d128_matches_cpu() -> Result<()> {
        use kernels::nemotron_h::{nh_op_push, pipe_nh_op, NH_OP_MAMBA2_SSM_SCAN};

        let Some(gpu) = try_gpu() else { return Ok(()) };
        let (h_heads, p_dim, n_state, n_grp) = (64usize, 64usize, 128usize, 8usize);
        let d_inner = h_heads * p_dim;
        let d_xbc = d_inner + 2 * n_grp * n_state;
        let d_in = d_inner + d_xbc + h_heads;

        let mut rng = Rng(8080);
        let dt_b = rng.vec(h_heads, -1.0, 0.0);
        let a_vec = rng.vec(h_heads, -2.0, -0.5);
        let d_vec = rng.vec(h_heads, 0.2, 0.8);
        let mut ssm_params = Vec::with_capacity(3 * h_heads);
        ssm_params.extend_from_slice(&dt_b);
        ssm_params.extend_from_slice(&a_vec);
        ssm_params.extend_from_slice(&d_vec);
        let state_init = rng.vec(d_inner * n_state, -0.2, 0.2);

        for m in [1usize, 4usize] {
            let zxbc = rng.vec(m * d_in, -1.5, 1.5);
            let xbc_conv = rng.vec(m * d_xbc, -1.5, 1.5);
            let mut want_y = vec![0.0f32; m * d_inner];
            let mut want_st = state_init.clone();
            for tok in 0..m {
                for h in 0..h_heads {
                    let g_idx = h / (h_heads / n_grp);
                    let raw_dt = zxbc[tok * d_in + d_inner + d_xbc + h] + dt_b[h];
                    let dt = if raw_dt > 20.0 { raw_dt } else { (1.0 + raw_dt.exp()).ln() };
                    let da = (dt * a_vec[h]).exp();
                    let xb = tok * d_xbc;
                    let b_slice = &xbc_conv[xb + d_inner + g_idx * n_state..xb + d_inner + (g_idx + 1) * n_state];
                    let c_slice = &xbc_conv[xb + d_inner + n_grp * n_state + g_idx * n_state..xb + d_inner + n_grp * n_state + (g_idx + 1) * n_state];
                    for p in 0..p_dim {
                        let hp = h * p_dim + p;
                        let xp = xbc_conv[xb + hp];
                        let zv = zxbc[tok * d_in + hp];
                        let mut acc = 0.0f32;
                        for n in 0..n_state {
                            let s = da * want_st[hp * n_state + n] + b_slice[n] * (dt * xp);
                            want_st[hp * n_state + n] = s;
                            acc += s * c_slice[n];
                        }
                        let y_ssm = acc + d_vec[h] * xp;
                        want_y[tok * d_inner + hp] = (zv / (1.0 + (-zv).exp())) * y_ssm;
                    }
                }
            }

            let b_zxbc = gpu.alloc((zxbc.len() * 4) as u64)?;
            let b_xbc = gpu.alloc((xbc_conv.len() * 4) as u64)?;
            let b_prm = gpu.alloc((ssm_params.len() * 4) as u64)?;
            let b_st = gpu.alloc((state_init.len() * 4) as u64)?;
            let b_y = gpu.alloc((m * d_inner * 4) as u64)?;
            let dm = gpu.alloc(16)?;
            gpu.write_buf(&b_zxbc, bytemuck::cast_slice(&zxbc))?;
            gpu.write_buf(&b_xbc, bytemuck::cast_slice(&xbc_conv))?;
            gpu.write_buf(&b_prm, bytemuck::cast_slice(&ssm_params))?;
            let pipe = pipe_nh_op(&gpu, NH_OP_MAMBA2_SSM_SCAN, [&b_zxbc, &b_xbc, &b_prm, &b_st, &b_y, &dm, &dm, &dm])?;
            let a1 = (h_heads as u32) | ((p_dim as u32) << 16);
            let a2 = (n_state as u32) | ((n_grp as u32) << 16);
            let meta: u32 = 1u32 << 15;
            let pc = nh_op_push(NH_OP_MAMBA2_SSM_SCAN, d_inner as u32, a1, a2, m as u32, meta, 0.0, 0.0);
            let cmd = gpu.record_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), h_heads as u32, (p_dim as u32).div_ceil(8), 1, false)])?;

            let mut got_y = vec![0.0f32; m * d_inner];
            for iter in 0..16 {
                gpu.write_buf(&b_st, bytemuck::cast_slice(&state_init))?;
                gpu.submit_recorded(&cmd)?;
                gpu.read_buf(&b_y, bytemuck::cast_slice_mut(&mut got_y))?;
                let err = got_y.iter().zip(&want_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-3, "N=128 M={m} SSM scan iter {iter}: max abs err {err:.3e}");
            }
        }
        Ok(())
    }
}
