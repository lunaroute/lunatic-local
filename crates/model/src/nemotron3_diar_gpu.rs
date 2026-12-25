//! Vulkan (Intel Arc XMX and AMD RDNA 3/3.5 Wave32 WMMA) and Apple Silicon Metal engine for
//! Nemotron-3-Diarization (Streaming Sortformer): embedding of a whole
//! file and one offline step (speaker-cache + FIFO + chunk + look-ahead rows through the 31-layer
//! encoder, the upsampler and the classification head).
//!
//! The encoder layer is Whisper's with RoPE, no q/v bias and erf GELU, so it reuses Whisper's GPU
//! LayerNorm, FlashAttention and im2col, the shared `qwen4_mm` f16 GEMM, and `kernels::nemotron3_diar`
//! for the rest. o_proj and fc2 run split-K into f32 partial sums, which the next LayerNorm
//! (`DIAR_OP_LN_SPLITK`) adds to the residual. Matrix weights are f16; norms, biases,
//! `silence_embeds` and the head's `out_proj` stay f32, the residual stream is f32.
//!
//! Frame counts follow the reference feature extractor: `n = samples / 160` log-mel rows plus one
//! zero row (the centred STFT's extra frame, masked), stacked in groups of 8 with the last group
//! zero-padded, so `n_enc = ceil((n + 1) / 8)`. Encoder frame k is real audio iff `8k < n`; only the
//! file's last frame can be padding. A padding frame is a key-masked row of the step: no row attends
//! to it, but it is still computed and feeds the upsampler convolution.

use anyhow::{bail, ensure, Context, Result};
use half::f16;
use kernels::nemotron3_diar::*;
use kernels::qwen4::{pipe_q4_mm_acc, PcQ4Mm};
use kernels::whisper::{
    pipe_whisp_op, whisp_push, WHISP_OP_ENC_LAYERNORM_F16, WHISP_OP_IM2COL_F16,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

use crate::cohere_asr::WeightFmt;
use crate::cohere_audio::{mel_frame_count, MelFrontend, N_MELS};
use crate::nemotron3_diar::post::{finalize, DiarOptions, DiarResult, DiarTiming};
pub use crate::nemotron3_diar::{EmbedInfo, StepOut, StepProfile};
use crate::nemotron3_diar::{Nemotron3DiarConfig, SpeakerCache, N_SPK, SILENCE, SUBSAMPLE};
use crate::safetensors::Safetensors;
use crate::whisper_gpu::reorder_conv1d_k3;

/// Split-K slices for the narrow 512-row residual projections. Metal keeps four FC2 slices and two
/// for o_proj; Xe XMX uses two for both (48 workgroups at 128x128); RDNA Wave32 runs one slice.
fn split_k(gpu: &Gpu) -> (u32, u32) {
    if cfg!(target_os = "macos") {
        (2, 4)
    } else if gpu.coopmat.f16_m == 16 {
        (1, 1)
    } else {
        (2, 2)
    }
}
const LN_WG: u32 = 256;
const LN_EPS: f32 = 1e-5;
const IM2COL_WG: u32 = 256;
/// Steps of different lengths whose recorded command buffers are kept.
const MAX_CMDS: usize = 8;

/// f16 matrix `[rows, k]` (PyTorch `[out, in]`).
struct W16 {
    buf: usize,
    rows: u32,
    k: u32,
}

struct Layer {
    ln1_w: usize,
    ln1_b: usize,
    qkv: W16,
    o: W16,
    o_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    fc1: W16,
    fc1_b: usize,
    fc2: W16,
    fc2_b: usize,
}

/// Pipeline indices of one encoder layer (into `Nemotron3DiarGpu::pipes`).
struct LayerPipes {
    ln1: usize,
    qkv: usize,
    o: usize,
    ln2: usize,
    fc1: usize,
    #[cfg(target_os = "macos")]
    gelu: usize,
    fc2: usize,
}

/// Pipeline indices of the step after the encoder layers.
struct TailPipes {
    final_ln: usize,
    proj: usize,
    proj_bias: usize,
    im2col: usize,
    conv: usize,
    conv_bias_relu: usize,
    dense: usize,
    head_out: usize,
}

pub struct Nemotron3DiarGpu {
    cfg: Nemotron3DiarConfig,
    /// Bytes of every resident buffer: weights, step scratch and the file's embeddings.
    pub gpu_mem_bytes: u64,
    mel: Arc<MelFrontend>,
    // Recorded steps before the pipelines and buffers they use, so they drop first.
    cmds: HashMap<(usize, usize), RecordedCmd>,
    gather: Option<Pipe>,
    embed_pipe: Pipe,
    pipes: Vec<Pipe>,
    layer_pipes: Vec<LayerPipes>,
    tail: TailPipes,
    p_rope: usize,
    p_attn: usize,
    embeds: Option<Buf>,
    embeds_cap: usize,
    n_enc: usize,
    n_enc_valid: usize,
    keep: Vec<Buf>,
    i_dummy: usize,
    i_h: usize,
    i_silence: usize,
    i_in_ln_w: usize,
    i_in_ln_b: usize,
    i_src: usize,
    i_mel: usize,
    i_chunk_out: usize,
    i_logits: usize,
    i_probs: usize,
    embed_w: W16,
    /// Per-role GEMM tile/grid layouts for long steps.
    layouts: Layouts,
    /// Per-role GEMM layouts for steps shorter than `DIAR_SHORT_STEP_ROWS`.
    layouts_short: Layouts,
    /// Pipeline set for the short-step layouts.
    layer_pipes_short: Vec<LayerPipes>,
    tail_short: TailPipes,
    /// Split-K slices for o_proj and fc2.
    split_o: u32,
    split_fc2: u32,
    /// RDNA: o_proj/fc2 add the residual and bias in the GEMM epilogue and LayerNorm reads only h.
    fuse_residual: bool,
    /// Vulkan (Xe XMX & RDNA WMMA): QKV GEMM fuses the head split and RoPE in its epilogue.
    fuse_qkv_rope: bool,
    /// Queries per workgroup of the attention kernel.
    attn_rows: u32,
    sh: StepShapes,
    /// Bytes of the weight buffers (part of `gpu_mem_bytes`).
    pub weights_bytes: u64,
}

fn alloc(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: usize) -> Result<usize> {
    keep.push(gpu.alloc((bytes.max(16) as u64).next_multiple_of(16))?);
    Ok(keep.len() - 1)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let i = alloc(keep, gpu, data.len() * 4)?;
    gpu.write_buf(&keep[i], bytemuck::cast_slice(data))?;
    Ok(i)
}

fn upload_w16(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32], rows: usize, k: usize) -> Result<W16> {
    ensure!(data.len() == rows * k, "weight has {} values, expected {rows} x {k}", data.len());
    let bits: Vec<u16> = data.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let buf = alloc(keep, gpu, bits.len() * 2)?;
    gpu.write_buf(&keep[buf], bytemuck::cast_slice(&bits))?;
    Ok(W16 { buf, rows: rows as u32, k: k as u32 })
}

/// Reads tensor `name` as f32 and checks its shape.
fn read(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let v = st.view(name)?;
    ensure!(v.shape == shape, "tensor {name}: shape {:?}, expected {shape:?}", v.shape);
    st.read_f32(name)
}

/// Push constants and grid of `y[n, m] = x[n, k] @ w[m, k]^T` with layout `l`.
fn gemm(l: DiarMmL, (m, k): (u32, u32), n: u32) -> (Vec<u8>, (u32, u32, u32)) {
    gemm_sk(l, (m, k), n, 1)
}

/// As [`gemm`] with the K range split over `sk` slices, slice s written at `y + s * n * m`.
fn gemm_sk(l: DiarMmL, (m, k): (u32, u32), n: u32, sk: u32) -> (Vec<u8>, (u32, u32, u32)) {
    let push = bytemuck::bytes_of(&PcQ4Mm { m, n, k, split_k: sk, hc: 1 }).to_vec();
    let (mx, ny) = (m.div_ceil(l.bm), n.div_ceil(l.bn));
    (push, if l.swap { (ny, mx, sk) } else { (mx, ny, sk) })
}

/// `rows` log-mel rows of `pcm` from row `f0` (`rows` a multiple of 8): the extractor's extra last
/// row and the padding of the file's last group of 8 are zero.
fn mel_chunk(mel: &MelFrontend, pcm: &[f32], f0: usize, rows: usize) -> Vec<f32> {
    let mut stage = mel.extract_raw_frames(pcm, f0, rows);
    stage.resize(rows * N_MELS, 0.0);
    stage
}

impl Nemotron3DiarGpu {
    pub fn load(gpu: &Gpu, dir: &Path) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        anyhow::ensure!(
            gpu.supports_asr() && matches!(gpu.props.vendor_id, 0x8086 | 0x1002),
            "diarisation requires Intel Arc XMX or AMD RDNA 3/3.5 WMMA on Vulkan"
        );
        let t0 = Instant::now();
        let cfg = Nemotron3DiarConfig::from_dir(dir)?;
        let (d, ffn, hh) = (cfg.hidden, cfg.ffn, cfg.head_hidden);
        ensure!(
            cfg.head_dim == 64 && d % 32 == 0 && ffn % 32 == 0 && hh % 32 == 0 && cfg.layers > 0,
            "unsupported Nemotron-3-Diarization dimensions (hidden {d}, head_dim {}, ffn {ffn}, head {hh})",
            cfg.head_dim
        );
        ensure!(cfg.n_mels == N_MELS, "num_mel_bins {} is not the frontend's {N_MELS}", cfg.n_mels);
        let st = Safetensors::open_dir(dir)?;
        let max_l = cfg.max_step_frames();
        let k_emb = SUBSAMPLE * cfg.n_mels;

        let (split_o, split_fc2) = split_k(gpu);
        let is_rdna = cfg!(not(target_os = "macos")) && gpu.coopmat.f16_m == 16;
        let fuse_residual = is_rdna;
        let fuse_qkv_rope = is_rdna;
        let mut keep = Vec::new();
        let i_dummy = alloc(&mut keep, gpu, 64)?;
        let at = "model.audio_tower";
        let embed_w = upload_w16(&mut keep, gpu, &read(&st, &format!("{at}.embedder.projection.weight"), &[d, k_emb])?, d, k_emb)?;
        let i_in_ln_w = upload_f32(&mut keep, gpu, &read(&st, &format!("{at}.input_layer_norm.weight"), &[d])?)?;
        let i_in_ln_b = upload_f32(&mut keep, gpu, &read(&st, &format!("{at}.input_layer_norm.bias"), &[d])?)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("{at}.layers.{l}");
            let f = |n: &str, shape: &[usize]| read(&st, &format!("{p}.{n}"), shape);
            let mut qkv = f("self_attn.q_proj.weight", &[d, d])?;
            qkv.extend(f("self_attn.k_proj.weight", &[d, d])?);
            qkv.extend(f("self_attn.v_proj.weight", &[d, d])?);
            layers.push(Layer {
                ln1_w: upload_f32(&mut keep, gpu, &f("layer_norm1.weight", &[d])?)?,
                ln1_b: upload_f32(&mut keep, gpu, &f("layer_norm1.bias", &[d])?)?,
                qkv: upload_w16(&mut keep, gpu, &qkv, 3 * d, d)?,
                o: upload_w16(&mut keep, gpu, &f("self_attn.o_proj.weight", &[d, d])?, d, d)?,
                o_b: upload_f32(&mut keep, gpu, &f("self_attn.o_proj.bias", &[d])?)?,
                ln2_w: upload_f32(&mut keep, gpu, &f("layer_norm2.weight", &[d])?)?,
                ln2_b: upload_f32(&mut keep, gpu, &f("layer_norm2.bias", &[d])?)?,
                fc1: upload_w16(&mut keep, gpu, &f("mlp.fc1.weight", &[ffn, d])?, ffn, d)?,
                fc1_b: upload_f32(&mut keep, gpu, &f("mlp.fc1.bias", &[ffn])?)?,
                fc2: upload_w16(&mut keep, gpu, &f("mlp.fc2.weight", &[d, ffn])?, d, ffn)?,
                fc2_b: upload_f32(&mut keep, gpu, &f("mlp.fc2.bias", &[d])?)?,
            });
        }
        let i_fin_ln_w = upload_f32(&mut keep, gpu, &read(&st, &format!("{at}.layer_norm.weight"), &[d])?)?;
        let i_fin_ln_b = upload_f32(&mut keep, gpu, &read(&st, &format!("{at}.layer_norm.bias"), &[d])?)?;
        let proj_w = upload_w16(&mut keep, gpu, &read(&st, "model.proj.weight", &[hh, d])?, hh, d)?;
        let i_proj_b = upload_f32(&mut keep, gpu, &read(&st, "model.proj.bias", &[hh])?)?;
        let up = SUBSAMPLE * hh;
        let conv_raw = read(&st, "model.upsampler.conv.weight", &[up, hh, 3])?;
        let conv_w = upload_w16(&mut keep, gpu, &reorder_conv1d_k3(&conv_raw, up, hh), up, 3 * hh)?;
        drop(conv_raw);
        let i_conv_b = upload_f32(&mut keep, gpu, &read(&st, "model.upsampler.conv.bias", &[up])?)?;
        let dense_w = upload_w16(&mut keep, gpu, &read(&st, "classifier.dense.weight", &[hh, hh])?, hh, hh)?;
        let i_dense_b = upload_f32(&mut keep, gpu, &read(&st, "classifier.dense.bias", &[hh])?)?;
        let i_out_w = upload_f32(&mut keep, gpu, &read(&st, "classifier.out_proj.weight", &[N_SPK, hh])?)?;
        let i_out_b = upload_f32(&mut keep, gpu, &read(&st, "classifier.out_proj.bias", &[N_SPK])?)?;
        let i_silence = upload_f32(&mut keep, gpu, &read(&st, "silence_embeds", &[d])?)?;
        let i_rope = upload_f32(&mut keep, gpu, &rope_table(max_l, cfg.head_dim, cfg.rope_theta))?;
        st.advise_dontneed_except(&[]);
        drop(st);
        let weights_bytes: u64 = keep.iter().map(|b| b.size).sum();

        // Step scratch, sized for the longest step.
        let i_src = alloc(&mut keep, gpu, max_l * 4)?;
        let i_h = alloc(&mut keep, gpu, max_l * d * 4)?;
        let i_norm = alloc(&mut keep, gpu, max_l * d * 2)?;
        let i_big = alloc(&mut keep, gpu, max_l * (3 * d).max(ffn).max(up) * 2)?; // qkv / fc1 / upsampler out
        // o / fc2 f32 partial sums, added to the residual by the next LN.
        let i_part = alloc(&mut keep, gpu, split_o.max(split_fc2) as usize * max_l * d * 4)?;
        let i_q = alloc(&mut keep, gpu, max_l * d * 2)?;
        let i_k = alloc(&mut keep, gpu, max_l * d * 2)?;
        let i_v = alloc(&mut keep, gpu, max_l * d * 2)?;
        let i_attn = alloc(&mut keep, gpu, max_l * d * 2)?;
        let i_proj = alloc(&mut keep, gpu, max_l * hh * 2)?;
        let i_im2col = alloc(&mut keep, gpu, max_l * 3 * hh * 2)?;
        let i_dense = alloc(&mut keep, gpu, SUBSAMPLE * max_l * hh * 2)?;
        let i_logits = alloc(&mut keep, gpu, SUBSAMPLE * max_l * N_SPK * 4)?;
        let i_probs = alloc(&mut keep, gpu, max_l * N_SPK * 4)?;
        // Embedding scratch: one chunk of mel rows in, its encoder frames out.
        let chunk_mel = cfg.chunk_len * SUBSAMPLE;
        let i_mel = alloc(&mut keep, gpu, chunk_mel * N_MELS * 4)?;
        let i_chunk_out = alloc(&mut keep, gpu, cfg.chunk_len * d * 4)?;

        let fmt = WeightFmt::F16.mm_fmt();
        let make_layouts = |tokens: usize| Layouts {
            qkv: diar_mm_layout_for(gpu, DiarMmRole::Qkv, tokens),
            o: diar_mm_layout_for(gpu, DiarMmRole::O, tokens),
            fc1: diar_mm_layout_for(gpu, DiarMmRole::Fc1, tokens),
            fc2: diar_mm_layout_for(gpu, DiarMmRole::Fc2, tokens),
            proj: diar_mm_layout_for(gpu, DiarMmRole::Proj, tokens),
            conv: diar_mm_layout_for(gpu, DiarMmRole::Conv, tokens),
            dense: diar_mm_layout_for(gpu, DiarMmRole::Dense, tokens),
            embed: diar_mm_layout_for(gpu, DiarMmRole::Embed, tokens),
        };
        let layouts = make_layouts(usize::MAX);
        let layouts_short = make_layouts(0);
        let k = &keep;
        let dm = &k[i_dummy];
        let mm = |l: DiarMmL,
                  w: &W16,
                  x: usize,
                  y: usize,
                  mode: DiarMmMode,
                  bias: Option<usize>,
                  residual: Option<usize>|
         -> Result<Pipe> {
            #[cfg(not(target_os = "macos"))]
            return pipe_diar_mm(
                gpu,
                l,
                &k[w.buf],
                &k[x],
                &k[y],
                dm,
                residual.is_some() || y == i_part,
                bias.map(|b| &k[b]),
                residual.map(|r| &k[r]),
                mode,
            );
            #[cfg(target_os = "macos")]
            {
                // Metal applies bias and GELU in a separate dispatch and never fuses the residual.
                let _ = (l.wg, l.sg_m, l.swap, mode, bias, residual);
                pipe_q4_mm_acc(gpu, fmt, true, u32::from(y != i_part), l.bm, l.bn, false, &k[w.buf], dm, &k[x], &k[y], dm, dm)
            }
        };
        // LayerNorm of the residual after adding the partials and `bias` (Whisper's, with no add, for
        // the first layer).
        let ln_cache = cfg!(not(target_os = "macos")) && d <= 512;
        let ln = |w: usize, b: usize, bias: Option<usize>| -> Result<Pipe> {
            match bias {
                // On RDNA the residual and bias are already folded into h by the GEMM epilogue.
                Some(_) if fuse_residual && ln_cache => pipe_diar_op(gpu, DIAR_OP_LN_CACHE, DIAR_WG_LN_SPLITK, &k[i_h], &k[w], &k[b], &k[i_norm], dm, dm, dm),
                Some(_) if fuse_residual => pipe_whisp_op(gpu, WHISP_OP_ENC_LAYERNORM_F16, LN_WG, &k[i_h], &k[w], &k[b], &k[i_norm], dm, dm, dm),
                Some(rb) => pipe_diar_op(gpu, DIAR_OP_LN_SPLITK, DIAR_WG_LN_SPLITK, &k[i_h], &k[w], &k[b], &k[i_norm], &k[i_part], &k[rb], dm),
                None if ln_cache => pipe_diar_op(gpu, DIAR_OP_LN_CACHE, DIAR_WG_LN_SPLITK, &k[i_h], &k[w], &k[b], &k[i_norm], dm, dm, dm),
                None => pipe_whisp_op(gpu, WHISP_OP_ENC_LAYERNORM_F16, LN_WG, &k[i_h], &k[w], &k[b], &k[i_norm], dm, dm, dm),
            }
        };
        let embed_pipe = pipe_q4_mm_acc(
            gpu,
            fmt,
            false,
            0,
            layouts.embed.bm,
            layouts.embed.bn,
            false,
            &k[embed_w.buf],
            dm,
            &k[i_mel],
            &k[i_chunk_out],
            dm,
            dm,
        )?;
        let mut pipes: Vec<Pipe> = Vec::new();
        let p_rope = {
            pipes.push(pipe_diar_op(gpu, DIAR_OP_QKV_ROPE_SPLIT, DIAR_WG_QKV_ROPE_SPLIT, &k[i_big], &k[i_rope], &k[i_q], &k[i_k], &k[i_v], dm, dm)?);
            pipes.len() - 1
        };
        let p_attn = {
            pipes.push(pipe_diar_attn(gpu, &k[i_q], &k[i_k], &k[i_v], &k[i_attn], dm)?);
            pipes.len() - 1
        };
        let last_fc2_b = layers.last().unwrap().fc2_b;
        let build = |layouts: &Layouts, pipes: &mut Vec<Pipe>| -> Result<(Vec<LayerPipes>, TailPipes)> {
            let mut push = |p: Pipe| -> usize {
                pipes.push(p);
                pipes.len() - 1
            };
            let mut layer_pipes = Vec::with_capacity(cfg.layers);
            for (l, ly) in layers.iter().enumerate() {
                let prev_fc2_b = (l > 0 && !fuse_residual).then(|| layers[l - 1].fc2_b);
                let (o_y, o_bias, o_resid) = if fuse_residual { (i_h, Some(ly.o_b), Some(i_h)) } else { (i_part, None, None) };
                let (fc2_y, fc2_bias, fc2_resid) = if fuse_residual { (i_h, Some(ly.fc2_b), Some(i_h)) } else { (i_part, None, None) };
                #[cfg(not(target_os = "macos"))]
                let qkv_fused = fuse_qkv_rope && (d as u32) % layouts.qkv.bm == 0 && layouts.qkv.bm % 64 == 0;
                #[cfg(not(target_os = "macos"))]
                let qkv_pipe = if qkv_fused {
                    pipe_diar_qkv_rope_mm(
                        gpu,
                        layouts.qkv,
                        &k[ly.qkv.buf],
                        &k[i_norm],
                        &k[i_q],
                        &k[i_k],
                        &k[i_v],
                        &k[i_rope],
                        dm,
                    )?
                } else {
                    mm(layouts.qkv, &ly.qkv, i_norm, i_big, DiarMmMode::Plain, None, None)?
                };
                #[cfg(target_os = "macos")]
                let qkv_pipe = mm(layouts.qkv, &ly.qkv, i_norm, i_big, DiarMmMode::Plain, None, None)?;
                layer_pipes.push(LayerPipes {
                    ln1: push(ln(ly.ln1_w, ly.ln1_b, prev_fc2_b)?),
                    qkv: push(qkv_pipe),
                    o: push(mm(
                        layouts.o,
                        &ly.o,
                        i_attn,
                        o_y,
                        if fuse_residual { DiarMmMode::ResidualBias } else { DiarMmMode::Plain },
                        o_bias,
                        o_resid,
                    )?),
                    ln2: push(ln(ly.ln2_w, ly.ln2_b, if fuse_residual { None } else { Some(ly.o_b) })?),
                    fc1: push(mm(layouts.fc1, &ly.fc1, i_norm, i_big, DiarMmMode::GeluBias, Some(ly.fc1_b), None)?),
                    #[cfg(target_os = "macos")]
                    gelu: push(pipe_diar_op(gpu, DIAR_OP_BIAS_GELU_ERF_F16, DIAR_WG_ELEMENTWISE, &k[i_big], &k[ly.fc1_b], dm, dm, dm, dm, dm)?),
                    fc2: push(mm(
                        layouts.fc2,
                        &ly.fc2,
                        i_big,
                        fc2_y,
                        if fuse_residual { DiarMmMode::ResidualBias } else { DiarMmMode::Plain },
                        fc2_bias,
                        fc2_resid,
                    )?),
                });
            }
            let tail = TailPipes {
                final_ln: push(ln(i_fin_ln_w, i_fin_ln_b, if fuse_residual { None } else { Some(last_fc2_b) })?),
                proj: push(mm(layouts.proj, &proj_w, i_norm, i_proj, DiarMmMode::Plain, None, None)?),
                proj_bias: push(pipe_diar_op(gpu, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE, &k[i_proj], &k[i_proj_b], dm, dm, dm, dm, dm)?),
                im2col: push(pipe_whisp_op(gpu, WHISP_OP_IM2COL_F16, IM2COL_WG, &k[i_proj], &k[i_im2col], dm, dm, dm, dm, dm)?),
                conv: push(mm(layouts.conv, &conv_w, i_im2col, i_big, DiarMmMode::Plain, None, None)?),
                conv_bias_relu: push(pipe_diar_op(gpu, DIAR_OP_BIAS_ACT_F16, DIAR_WG_ELEMENTWISE, &k[i_big], &k[i_conv_b], dm, dm, dm, dm, dm)?),
                dense: push(mm(layouts.dense, &dense_w, i_big, i_dense, DiarMmMode::Plain, None, None)?),
                head_out: push(pipe_diar_op(gpu, DIAR_OP_HEAD_OUT, DIAR_WG_HEAD_OUT, &k[i_dense], &k[i_dense_b], &k[i_out_w], &k[i_out_b], &k[i_logits], &k[i_probs], dm)?),
            };
            Ok((layer_pipes, tail))
        };
        let (layer_pipes, tail) = build(&layouts, &mut pipes)?;
        let (layer_pipes_short, tail_short) = if is_rdna {
            build(&layouts_short, &mut pipes)?
        } else {
            (Vec::new(), TailPipes { final_ln: tail.final_ln, proj: tail.proj, proj_bias: tail.proj_bias, im2col: tail.im2col, conv: tail.conv, conv_bias_relu: tail.conv_bias_relu, dense: tail.dense, head_out: tail.head_out })
        };
        // Every layer has the same shapes; the step's GEMM pushes need them.
        let sh = StepShapes {
            qkv: (layers[0].qkv.rows, layers[0].qkv.k),
            o: (layers[0].o.rows, layers[0].o.k),
            fc1: (layers[0].fc1.rows, layers[0].fc1.k),
            fc2: (layers[0].fc2.rows, layers[0].fc2.k),
            proj: (proj_w.rows, proj_w.k),
            conv: (conv_w.rows, conv_w.k),
            dense: (dense_w.rows, dense_w.k),
        };
        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.size).sum();
        eprintln!(
            "Nemotron3DiarGpu loaded: {}L (d={d}) f16, {:.1} MiB weights, {:.1} MiB GPU in {:.0} ms",
            cfg.layers,
            weights_bytes as f64 / (1 << 20) as f64,
            gpu_mem_bytes as f64 / (1 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(Self {
            cfg,
            gpu_mem_bytes,
            mel: Arc::new(MelFrontend::new(None, None)),
            cmds: HashMap::new(),
            gather: None,
            embed_pipe,
            pipes,
            layer_pipes,
            tail,
            p_rope,
            p_attn,
            embeds: None,
            embeds_cap: 0,
            n_enc: 0,
            n_enc_valid: 0,
            keep,
            i_dummy,
            i_h,
            i_silence,
            i_in_ln_w,
            i_in_ln_b,
            i_src,
            i_mel,
            i_chunk_out,
            i_logits,
            i_probs,
            embed_w,
            layouts,
            layouts_short,
            layer_pipes_short,
            tail_short,
            split_o,
            split_fc2,
            fuse_residual,
            fuse_qkv_rope,
            attn_rows: diar_attn_rows(gpu),
            sh,
            weights_bytes,
        })
    }
}

struct Layouts {
    qkv: DiarMmL,
    o: DiarMmL,
    fc1: DiarMmL,
    fc2: DiarMmL,
    proj: DiarMmL,
    conv: DiarMmL,
    dense: DiarMmL,
    embed: DiarMmL,
}

struct StepShapes {
    qkv: (u32, u32),
    o: (u32, u32),
    fc1: (u32, u32),
    fc2: (u32, u32),
    proj: (u32, u32),
    conv: (u32, u32),
    dense: (u32, u32),
}

impl Nemotron3DiarGpu {
    pub fn config(&self) -> &Nemotron3DiarConfig {
        &self.cfg
    }

    /// Computes the encoder input embeddings of the whole file into a resident buffer, one chunk of
    /// `chunk_len * 8` log-mel rows at a time (the feature-stacking projection on the GPU, f32 in and
    /// out). Replaces the previous file's embeddings.
    pub fn embed(&mut self, gpu: &Gpu, pcm: &[f32]) -> Result<EmbedInfo> {
        const MEL_BATCH_CHUNKS: usize = 8; // <= 11.1 MiB mel scratch even on multi-hour audio
        let mut info = self.begin_embed(gpu, pcm.len())?;
        let chunk_mel = self.cfg.chunk_len * SUBSAMPLE;
        let total_mel = info.n_enc * SUBSAMPLE;
        let n_chunks = info.n_enc.div_ceil(self.cfg.chunk_len);
        for b0 in (0..n_chunks).step_by(MEL_BATCH_CHUNKS) {
            let b_end = (b0 + MEL_BATCH_CHUNKS).min(n_chunks);
            let f0 = b0 * chunk_mel;
            let batch_rows = ((b_end - b0) * chunk_mel).min(total_mel - f0);
            let t = Instant::now();
            let stage = mel_chunk(&self.mel, pcm, f0, batch_rows);
            info.mel_ms += t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            for c in b0..b_end {
                let rel = (c - b0) * chunk_mel;
                let rows = chunk_mel.min(total_mel - c * chunk_mel);
                self.embed_chunk(gpu, &stage[rel * N_MELS..(rel + rows) * N_MELS], c)?;
            }
            info.embed_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        self.n_enc = info.n_enc;
        self.n_enc_valid = info.n_enc_valid;
        Ok(info)
    }

    /// Frame counts of a recording of `samples` samples, and an embeddings buffer that holds them
    /// (grown if needed). Leaves no file to step over (`n_enc` 0) until its chunks are embedded.
    fn begin_embed(&mut self, gpu: &Gpu, samples: usize) -> Result<EmbedInfo> {
        let d = self.cfg.hidden;
        let n = mel_frame_count(samples);
        let n_mel = n + 1;
        let n_enc = n_mel.div_ceil(SUBSAMPLE);
        let n_enc_valid = n.div_ceil(SUBSAMPLE);
        // The previous file's embeddings are being replaced: until this call succeeds there is no
        // file to step over, whatever fails below.
        self.n_enc = 0;
        self.n_enc_valid = 0;
        if n_enc > self.embeds_cap {
            // Grow by whole chunks; the gather pipeline binds the buffer, so it and every recorded
            // step are rebuilt. Capacity 0 until the new buffer and pipeline both exist, so a failure
            // here makes the next call grow again.
            let cap = n_enc.next_multiple_of(self.cfg.chunk_len);
            self.embeds_cap = 0;
            self.cmds.clear();
            self.gather = None;
            if let Some(old) = self.embeds.take() {
                self.gpu_mem_bytes -= old.size;
            }
            let buf = gpu.alloc((cap * d * 4) as u64).context("allocate diariser embeddings")?;
            self.gpu_mem_bytes += buf.size;
            let k = &self.keep;
            let dm = &k[self.i_dummy];
            self.gather = Some(pipe_diar_op(
                gpu,
                DIAR_OP_GATHER_LN,
                DIAR_WG_GATHER_LN,
                &buf,
                &k[self.i_silence],
                &k[self.i_src],
                &k[self.i_in_ln_w],
                &k[self.i_in_ln_b],
                &k[self.i_h],
                dm,
            )?);
            self.embeds = Some(buf);
            self.embeds_cap = cap;
        }
        Ok(EmbedInfo { n_mel, n_mel_valid: n, n_enc, n_enc_valid, mel_ms: 0.0, embed_ms: 0.0 })
    }

    /// Projects chunk `c`'s log-mel rows (`stage`, from `mel_chunk`) into encoder frames
    /// `c * chunk_len ..` of the embeddings buffer.
    fn embed_chunk(&self, gpu: &Gpu, stage: &[f32], c: usize) -> Result<()> {
        let d = self.cfg.hidden;
        let embeds = self.embeds.as_ref().context("diariser embeddings buffer missing")?;
        gpu.write_buf(&self.keep[self.i_mel], bytemuck::cast_slice(stage))?;
        let frames = (stage.len() / (SUBSAMPLE * N_MELS)) as u32;
        let (push, (gx, gy, gz)) = gemm(self.layouts.embed, (self.embed_w.rows, self.embed_w.k), frames);
        let bytes = frames as u64 * (d * 4) as u64;
        gpu.run_items(
            &[
                Item::Dispatch3(&self.embed_pipe, &push, gx, gy, gz, false),
                Item::Copy(&self.keep[self.i_chunk_out], 0, embeds, (c * self.cfg.chunk_len * d * 4) as u64, bytes),
            ],
            1,
        )?;
        Ok(())
    }

    /// One step over `sources` (encoder frame ids of the file last embedded, or `SILENCE` for the
    /// silence embedding), positions `0..L`. Rows `n_valid..L` are key-masked: no row attends to them
    /// (the padding frame at the end of a file); every row is still computed and returned.
    pub fn run_step(&mut self, gpu: &Gpu, sources: &[i32], n_valid: usize) -> Result<StepOut> {
        let l = sources.len();
        let max_l = self.cfg.max_step_frames();
        ensure!(self.gather.is_some() && self.n_enc > 0, "run_step without a successful embed");
        ensure!((1..=max_l).contains(&l), "step of {l} rows (1..={max_l} supported)");
        ensure!((1..=l).contains(&n_valid), "{n_valid} valid rows of a {l}-row step");
        for (i, &s) in sources.iter().enumerate() {
            let ok = s == SILENCE || (s >= 0 && (s as usize) < if i < n_valid { self.n_enc_valid } else { self.n_enc });
            if !ok {
                bail!("step row {i}: source {s} out of range ({} frames, {} real)", self.n_enc, self.n_enc_valid);
            }
        }
        gpu.write_buf(&self.keep[self.i_src], bytemuck::cast_slice(sources))?;
        let key = (l, n_valid);
        if !self.cmds.contains_key(&key) {
            if self.cmds.len() >= MAX_CMDS {
                // Keep the full-length step, which is every middle step of a long file.
                if let Some(old) = self.cmds.keys().copied().find(|&(kl, _)| kl != max_l) {
                    self.cmds.remove(&old);
                }
            }
            let cmd = self.build_cmd(gpu, l, n_valid)?;
            self.cmds.insert(key, cmd);
        }
        gpu.submit_recorded(&self.cmds[&key])?;
        let mut logits = vec![[0f32; 8]; SUBSAMPLE * l];
        let mut probs = vec![[0f32; 8]; l];
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        gpu.read_buf(&self.keep[self.i_probs], bytemuck::cast_slice_mut(&mut probs))?;
        Ok(StepOut { probs80: probs, logits10: logits })
    }

    /// The dispatches of one step, in order: (op kind, pipeline index or `None` for the gather
    /// pipeline, push constants, grid).
    fn step_ops(&self, l: usize, n_valid: usize) -> Vec<StepOp> {
        let c = &self.cfg;
        let (l32, d32) = (l as u32, c.hidden as u32);
        let (h32, dh32, hh32) = (c.heads as u32, c.head_dim as u32, c.head_hidden as u32);
        let keys = if n_valid == l { 0 } else { n_valid as u32 };
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let elem_gx = |cols: u32| (cols / 4).div_ceil(DIAR_WG_ELEMENTWISE);
        let short_step = !self.layer_pipes_short.is_empty() && l < DIAR_SHORT_STEP_ROWS;
        let (layouts, layer_pipes, tail) = if short_step {
            (&self.layouts_short, &self.layer_pipes_short, &self.tail_short)
        } else {
            (&self.layouts, &self.layer_pipes, &self.tail)
        };
        let sh = &self.sh;
        let l = layouts;
        let mut ops: Vec<StepOp> = Vec::new();
        let mut op = |kind: &'static str, pipe: Option<usize>, (push, grid): (Vec<u8>, (u32, u32, u32))| {
            ops.push(StepOp { kind, pipe, push, grid })
        };
        op("gather_ln", None, (diar_push(l32, d32, 0, 0, 0, 0, LN_EPS, 0.0), (l32, 1, 1)));
        for (li, lp) in layer_pipes.iter().enumerate() {
            // The first layer's LayerNorm has no residual add; every later one adds fc2's partials.
            let ln1_push = if li == 0 || self.fuse_residual {
                diar_push(d32, 0, 0, 0, 0, 0, LN_EPS, 0.0)
            } else {
                diar_push(d32, self.split_fc2, l32, 0, 0, 0, LN_EPS, 0.0)
            };
            op("ln", Some(lp.ln1), (ln1_push, (l32, 1, 1)));
            op("qkv_gemm", Some(lp.qkv), gemm(l.qkv, sh.qkv, l32));
            // Vulkan fuses the head split and RoPE into the QKV GEMM epilogue.
            let qkv_fused = self.fuse_qkv_rope && (c.hidden as u32) % l.qkv.bm == 0 && l.qkv.bm % 64 == 0;
            if !qkv_fused {
                op("rope_split", Some(self.p_rope), (diar_push(l32, h32, dh32, 0, 0, 0, 0.0, 0.0), (l32, 1, 1)));
            }
            op(
                "attn",
                Some(self.p_attn),
                (whisp_push(l32, h32, 0, keys, 0, 0, scale, 0.0), (l32.div_ceil(self.attn_rows), h32, 1)),
            );
            op("o_gemm", Some(lp.o), gemm_sk(l.o, sh.o, l32, self.split_o));
            let ln2_push = if self.fuse_residual {
                diar_push(d32, 0, 0, 0, 0, 0, LN_EPS, 0.0)
            } else {
                diar_push(d32, self.split_o, l32, 0, 0, 0, LN_EPS, 0.0)
            };
            op("ln", Some(lp.ln2), (ln2_push, (l32, 1, 1)));
            op("fc1_gemm", Some(lp.fc1), gemm(l.fc1, sh.fc1, l32));
            #[cfg(target_os = "macos")]
            op(
                "gelu",
                Some(lp.gelu),
                (diar_push(sh.fc1.0, l32, 0, 0, 0, 0, 0.0, 0.0), (elem_gx(sh.fc1.0), l32, 1)),
            );
            op("fc2_gemm", Some(lp.fc2), gemm_sk(l.fc2, sh.fc2, l32, self.split_fc2));
        }
        let t = tail;
        let final_ln_push = diar_push(d32, if self.fuse_residual { 0 } else { self.split_fc2 }, l32, 0, 0, 0, LN_EPS, 0.0);
        op("final_ln", Some(t.final_ln), (final_ln_push, (l32, 1, 1)));
        op("proj_gemm", Some(t.proj), gemm(l.proj, sh.proj, l32));
        op("proj_bias", Some(t.proj_bias), (diar_push(hh32, l32, 0, 0, 0, 0, 0.0, 0.0), (elem_gx(hh32), l32, 1)));
        op("im2col", Some(t.im2col), (whisp_push(l32, hh32, 1, 1, 0, 0, 0.0, 0.0), (hh32.div_ceil(IM2COL_WG), l32, 1)));
        op("conv_gemm", Some(t.conv), gemm(l.conv, sh.conv, l32));
        op(
            "conv_bias_relu",
            Some(t.conv_bias_relu),
            (diar_push(sh.conv.0, l32, 1, 0, 0, 0, 0.0, 0.0), (elem_gx(sh.conv.0), l32, 1)),
        );
        op("dense_gemm", Some(t.dense), gemm(l.dense, sh.dense, SUBSAMPLE as u32 * l32));
        op("head_out", Some(t.head_out), (diar_push(l32, hh32, 0, 0, 0, 0, 0.0, 0.0), (l32, 1, 1)));
        ops
    }

    fn op_pipe<'a>(&'a self, gather: &'a Pipe, op: &StepOp) -> &'a Pipe {
        op.pipe.map_or(gather, |pi| &self.pipes[pi])
    }

    fn build_cmd(&self, gpu: &Gpu, l: usize, n_valid: usize) -> Result<RecordedCmd> {
        let gather = self.gather.as_ref().context("step command without the gather pipeline")?;
        self.record_ops(gpu, gather, self.step_ops(l, n_valid).iter())
    }

    /// One command buffer of `ops` in order, each dispatch after a barrier on the previous one.
    fn record_ops<'a>(&self, gpu: &Gpu, gather: &Pipe, ops: impl Iterator<Item = &'a StepOp>) -> Result<RecordedCmd> {
        let items: Vec<Item> = ops
            .enumerate()
            .map(|(i, op)| {
                let (gx, gy, gz) = op.grid;
                Item::Dispatch3(self.op_pipe(gather, op), op.push.as_slice(), gx, gy, gz, i > 0)
            })
            .collect();
        gpu.record_items(&items)
    }

    /// Profiles one step of `l` rows by op kind, with every row the silence embedding and no row
    /// masked. For each kind, one command buffer holds all of that kind's dispatches of the step (every
    /// layer's instance, in step order, with the step's own buffers and push constants) and is
    /// submitted once to warm up and then `REPS` times; the kind's time is the median submit minus the
    /// median submit of a single one-workgroup dispatch (the submit overhead), floored at 0. Running a
    /// kind's dispatches back to back without the ops between them reads the same buffers, so the
    /// numbers are timings only. Needs a prior `embed` (the gather pipeline binds the file's
    /// embeddings); the step's scratch is left overwritten.
    pub fn profile_step(&self, gpu: &Gpu, l: usize) -> Result<StepProfile> {
        const REPS: usize = 15;
        let max_l = self.cfg.max_step_frames();
        ensure!((1..=max_l).contains(&l), "step of {l} rows (1..={max_l} supported)");
        let gather = self.gather.as_ref().filter(|_| self.n_enc > 0).context("profile_step without a successful embed")?;
        gpu.write_buf(&self.keep[self.i_src], bytemuck::cast_slice(&vec![SILENCE; l]))?;
        let median_ms = |cmd: &RecordedCmd| -> Result<f64> {
            gpu.submit_recorded(cmd)?;
            let mut ms = Vec::with_capacity(REPS);
            for _ in 0..REPS {
                let t = Instant::now();
                gpu.submit_recorded(cmd)?;
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            Ok(ms[REPS / 2])
        };
        let ops = self.step_ops(l, l);
        let trivial = StepOp { grid: (1, 1, 1), ..ops[0].clone() };
        // The whole step first, so the GPU is warm when the short submits are timed.
        let step_ms = median_ms(&self.record_ops(gpu, gather, ops.iter())?)?;
        let baseline_ms = median_ms(&self.record_ops(gpu, gather, std::iter::once(&trivial))?)?;
        let mut order: Vec<&'static str> = Vec::new();
        for op in &ops {
            if !order.contains(&op.kind) {
                order.push(op.kind);
            }
        }
        let mut kinds = Vec::with_capacity(order.len());
        for kind in order {
            let cmd = self.record_ops(gpu, gather, ops.iter().filter(|op| op.kind == kind))?;
            kinds.push((kind.to_string(), (median_ms(&cmd)? - baseline_ms).max(0.0)));
        }
        Ok(StepProfile { l, step_ms, baseline_ms, kinds })
    }

    /// Offline diarisation of a whole 16 kHz mono recording, as the reference's offline forward:
    /// embed the file, then for each chunk of `chunk_len` encoder frames run one step over the speaker
    /// cache and FIFO rows, the chunk and up to `right_ctx` look-ahead frames, keep the chunk's 10 ms
    /// rows of `sigmoid(logits)` and push the step into the speaker cache. The probabilities are cut
    /// to the `samples / 160` real mel frames (the reference's extra masked row is dropped), then
    /// segmented by `finalize`. Under 160 samples there is nothing to score: an empty result.
    pub fn diarize(&mut self, gpu: &Gpu, pcm: &[f32], opts: &DiarOptions) -> Result<DiarResult> {
        let t0 = Instant::now();
        let mut timing = DiarTiming { audio_s: pcm.len() as f64 / 16_000.0, ..Default::default() };
        let n = mel_frame_count(pcm.len());
        if n == 0 {
            // The only encoder frame would be padding: a step with no key to attend to.
            timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(finalize(Vec::new(), opts, timing));
        }
        let info = self.begin_embed(gpu, pcm.len())?;
        let (n_enc, chunk, right) = (info.n_enc, self.cfg.chunk_len, self.cfg.right_ctx);
        let last_is_pad = info.n_enc_valid < n_enc;
        // Embedding chunks are step chunks: step s reads embedding chunks up to s + 1 (its look-ahead).
        // Each chunk is embedded just before the first step that reads it, and its log-mel rows are
        // computed on a CPU thread while the GPU runs the step before, so `mel_ms` (CPU time) mostly
        // overlaps `steps_ms` and the stage times add up to more than `total_ms`.
        let chunk_mel = chunk * SUBSAMPLE;
        let n_chunks = n_enc.div_ceil(chunk);
        let mel_span = |c: usize| (c * chunk_mel, chunk_mel.min(n_enc * SUBSAMPLE - c * chunk_mel));
        let mel = Arc::clone(&self.mel);
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        let mut next_mel: Option<(Vec<f32>, f64)> = None;
        let mut embedded = 0;
        let mut cache = SpeakerCache::new(&self.cfg);
        let mut probs: Vec<[f32; N_SPK]> = Vec::with_capacity(SUBSAMPLE * n_enc);
        // Batch initial critical-path chunks (0 and 1, needed before step 0 when right > 0) into one
        // parallel mel pass while the GPU is idle; later chunks prefetch concurrently during run_step.
        let mut init_chunks: Vec<Vec<f32>> = Vec::new();
        if n_chunks >= 2 && right > 0 {
            let t = Instant::now();
            let rows01 = (2 * chunk_mel).min(n_enc * SUBSAMPLE);
            let both = mel_chunk(&mel, pcm, 0, rows01);
            timing.mel_ms += ms(t);
            init_chunks.push(both[chunk_mel * N_MELS..].to_vec());
            init_chunks.push(both[..chunk_mel * N_MELS].to_vec());
        }
        for start in (0..n_enc).step_by(chunk) {
            let end = (start + chunk).min(n_enc);
            let ctx_end = (end + right).min(n_enc);
            while embedded < ctx_end.div_ceil(chunk) {
                let (stage, mel_ms) = if let Some(s) = init_chunks.pop() {
                    (s, 0.0)
                } else if let Some(m) = next_mel.take() {
                    m
                } else {
                    let (t, (f0, rows)) = (Instant::now(), mel_span(embedded));
                    (mel_chunk(&mel, pcm, f0, rows), ms(t))
                };
                timing.mel_ms += mel_ms;
                let t = Instant::now();
                self.embed_chunk(gpu, &stage, embedded)?;
                timing.embed_ms += ms(t);
                embedded += 1;
            }
            // Frames embedded so far bound the step's sources (`run_step` checks them).
            self.n_enc = (embedded * chunk).min(n_enc);
            self.n_enc_valid = if self.n_enc == n_enc { info.n_enc_valid } else { self.n_enc };
            let mut sources = cache.step_sources();
            let cached = sources.len();
            sources.extend((start..ctx_end).map(|k| k as i32));
            let l = sources.len();
            // The file's padding frame is the step's last row whenever the step reaches the end.
            let n_valid = if last_is_pad && ctx_end == n_enc { l - 1 } else { l };
            let t = Instant::now();
            let (out, pre) = std::thread::scope(|s| {
                let pre = (embedded < n_chunks).then(|| {
                    let (mel, (f0, rows)) = (&mel, mel_span(embedded));
                    s.spawn(move || {
                        let t = Instant::now();
                        (mel_chunk(mel, pcm, f0, rows), ms(t))
                    })
                });
                let out = self.run_step(gpu, &sources, n_valid);
                timing.steps_ms += ms(t);
                (out, pre.map(|h| h.join()))
            });
            next_mel = match pre {
                Some(Ok(m)) => Some(m),
                Some(Err(_)) => bail!("log-mel thread panicked"),
                None => None,
            };
            let mut out = out?;
            // The reference zeroes the pooled probabilities of masked frames before the cache sees them.
            for row in &mut out.probs80[n_valid..] {
                *row = [0.0; N_SPK];
            }
            let t = Instant::now();
            cache.update(&out.probs80, start as i32, end - start);
            timing.cache_ms += t.elapsed().as_secs_f64() * 1e3;
            let rows = &out.logits10[SUBSAMPLE * cached..SUBSAMPLE * (cached + end - start)];
            probs.extend(rows.iter().map(|r| r.map(|x| 1.0 / (1.0 + (-x).exp()))));
            timing.n_steps += 1;
        }
        // 8 * n_enc >= n + 1 rows; the reference keeps n + 1 and its mask drops the last.
        probs.truncate(n);
        timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(finalize(probs, opts, timing))
    }
}

#[derive(Clone)]
struct StepOp {
    /// What the dispatch does, shared by every layer's instance (`profile_step` groups by it).
    kind: &'static str,
    pipe: Option<usize>,
    push: Vec<u8>,
    grid: (u32, u32, u32),
}
