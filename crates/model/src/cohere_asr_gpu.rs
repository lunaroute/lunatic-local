//! Native Apple Silicon Metal 4 inference engine for Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B).
//!
//! - Reuses `qwen4_mm.metal` (`simdgroup_matrix` on M1–M4, Metal 4 NAX `matmul2d` on M5+) for all
//!   Conformer encoder & cross-attention KV projections.
//! - Reuses `gemv_q8.metal` (or F16 GEMV) for the 4L/8L autoregressive decoder.
//! - Runs the entire decoder step (embedding -> 4/8 layers -> final norm -> 16K LM head -> argmax ->
//!   GPU state advance) in ONE static `RecordedCmd`.

use anyhow::{bail, Result};
use half::{bf16, f16};
use kernels::cohere_asr::*;
use kernels::qwen4::{
    pipe_q4_mm_acc, pipe_q8_m_opt, PcQ4Mm, Q4_MM_BF16, Q4_MM_F16, Q4_MM_Q4_0, Q4_MM_Q4_1, Q4_MM_Q5_0, Q4_MM_Q8,
};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

use crate::cohere_asr::{CohereAsrConfig, CohereAsrTokenizer};
pub use crate::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, CohereQuant, CohereTiming,
    WeightFmt,
};
use crate::cohere_audio::{split_audio_chunks, MelFrontend, N_MELS, SAMPLE_RATE};
use crate::safetensors::Safetensors;

const MAX_MEL_FRAMES: usize = 3600; // >35s @ 100 Hz
const MAX_ENC_FRAMES: usize = 512;  // 35s @ 12.5 Hz = 438 <= 512
const MAX_DEC_TOKENS: usize = 512;
const DEC_BATCH_K: usize = 4;
const PROMPT_LEN_FIXED: usize = 6;

impl WeightFmt {
    pub fn mm_fmt(self) -> u32 {
        match self {
            Self::Bf16 => Q4_MM_BF16,
            Self::F16 => Q4_MM_F16,
            Self::Q8_0 => Q4_MM_Q8,
            Self::Q5_0 => Q4_MM_Q5_0,
            Self::Q4_1 => Q4_MM_Q4_1,
            Self::Q4_0 => Q4_MM_Q4_0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PcQ8Gemv {
    n_rows: u32,
    n_blocks: u32,
    mode: u32,
}

struct EncW {
    ci: usize,
    pi: usize,
    fmt: u32,
    rows: u32,
    k: u32,
}

struct EncLayerBufs {
    norm_ff1: usize,
    ff1_gu: EncW,
    ff1_gu_b: usize,
    ff1_dn: EncW,
    ff1_dn_b: usize,

    norm_attn: usize,
    qkv: EncW,
    q_norm: usize,
    k_norm: usize,
    o_proj: EncW,
    o_bias: usize,

    norm_conv: usize,
    pw1: EncW,
    pw1_b: usize,
    dw_w: usize, // BatchNorm already folded!
    dw_b: usize, // BatchNorm already folded!
    pw2: EncW,
    pw2_b: usize,

    norm_ff2: usize,
    ff2_gu: EncW,
    ff2_gu_b: usize,
    ff2_dn: EncW,
    ff2_dn_b: usize,
}

struct DecW {
    ci: usize,
    pi: usize,
    rows: u32,
    k: u32,
}

struct DecLayerBufs {
    self_norm: usize,
    self_qkv: DecW,
    self_q_norm: usize,
    self_k_norm: usize,
    self_o: DecW,

    cross_norm: usize,
    cross_q: DecW,
    cross_q_norm: usize,
    cross_kv: EncW, // encoder-side GEMM!
    cross_k_norm: usize,
    cross_o: DecW,

    ffn_norm: usize,
    ffn_gu: DecW,
    ffn_dn: DecW,

    // KV caches
    self_k_cache: usize,
    self_v_cache: usize,
    cross_k_cache: usize,
    cross_v_cache: usize,
}

struct SubBufs {
    c0_w: usize,
    c0_b: usize,
    c2_w: usize,
    c2_b: usize,
    c3_w: EncW,
    c3_b: usize,
    c5_w: usize,
    c5_b: usize,
    c6_w: EncW,
    c6_b: usize,
    out_w: EncW,
    out_b: usize,
}

pub struct CohereAsrGpu {
    pub cfg: CohereAsrConfig,
    pub tok: CohereAsrTokenizer,
    pub mel: MelFrontend,
    pub quant: CohereQuant,
    pub gpu_mem_bytes: u64,
    keep: Vec<Buf>,
    i_dummy: usize,
    i_enc_rope_cs: usize,
    sub: SubBufs,
    enc_layers: Vec<EncLayerBufs>,
    i_enc_final_norm: usize,
    enc_bridge: EncW,
    dec_layers: Vec<DecLayerBufs>,

    // Encoder scratch buffers
    i_mel_in: usize,
    i_sub0: usize,
    i_sub1: usize,
    i_sub_dw: usize,
    i_sub_pw: usize,
    i_sub_flat: usize,
    i_enc_h: usize,
    i_enc_norm: usize,
    i_enc_gu: usize,
    i_enc_act: usize,
    i_enc_tmp: usize,
    i_enc_qkv: usize,
    i_enc_q: usize,
    i_enc_k: usize,
    i_enc_v: usize,
    i_enc_attn_o: usize,
    i_enc_bridge_out: usize,
    i_cross_kv_tmp: usize,

    // Decoder scratch & state buffers
    i_state: usize,      // [4] u32: [tok_id, pos, t_enc, pad]
    i_prompt_buf: usize, // [16] u32
    i_out_toks: usize,   // [DEC_BATCH_K] u32

    // Reusable Metal pipelines & recorded graphs
    _dec_pipes: Vec<Pipe>,
    enc_cmds: HashMap<(usize, usize), (RecordedCmd, Vec<Pipe>)>, // keyed by (mel_frames, t_enc)
    dec_batch_cmd: RecordedCmd,                                   // runs DEC_BATCH_K decode steps in 1 GPU submission!
    dec_prompt_cmd: RecordedCmd,                                  // runs all 5 prompt prefill tokens in 1 GPU submission!
}

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(16).next_multiple_of(16))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let i = alloc_bytes(keep, gpu, (data.len() * 4) as u64)?;
    gpu.write_buf(&keep[i], bytemuck::cast_slice(data))?;
    Ok(i)
}

fn upload_f16_bits(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[u16]) -> Result<usize> {
    let i = alloc_bytes(keep, gpu, (data.len() * 2) as u64)?;
    gpu.write_buf(&keep[i], bytemuck::cast_slice(data))?;
    Ok(i)
}

fn upload_enc_w(
    keep: &mut Vec<Buf>,
    gpu: &Gpu,
    i_dummy: usize,
    data_f32: &[f32],
    rows: usize,
    k: usize,
    fmt: WeightFmt,
) -> Result<EncW> {
    match fmt {
        WeightFmt::Q4_0 => {
            let (codes, params) = quantize_q4_0_rows(data_f32, rows, k);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Q4_1 => {
            let (codes, params) = quantize_q4_1_rows(data_f32, rows, k);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Q5_0 => {
            let (codes, params) = quantize_q5_0_rows(data_f32, rows, k);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Q8_0 => {
            let (codes, params) = quantize_q8_0_rows(data_f32, rows, k);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::F16 => {
            let bits: Vec<u16> = data_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            let ci = upload_f16_bits(keep, gpu, &bits)?;
            Ok(EncW { ci, pi: i_dummy, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Bf16 => {
            let bits: Vec<u16> = data_f32.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
            let ci = upload_f16_bits(keep, gpu, &bits)?;
            Ok(EncW { ci, pi: i_dummy, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
    }
}

fn upload_dec_w(
    keep: &mut Vec<Buf>,
    gpu: &Gpu,
    i_dummy: usize,
    data_f32: &[f32],
    rows: usize,
    k: usize,
    fmt: WeightFmt,
) -> Result<DecW> {
    let w = upload_enc_w(keep, gpu, i_dummy, data_f32, rows, k, fmt)?;
    Ok(DecW { ci: w.ci, pi: w.pi, rows: w.rows, k: w.k })
}

fn concat_f32(st: &Safetensors, names: &[String]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for n in names {
        out.extend_from_slice(&st.read_f32(n)?);
    }
    Ok(out)
}

impl CohereAsrGpu {
    pub fn load(gpu: &Gpu, dir: &Path, quant: CohereQuant) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = CohereAsrConfig::from_dir(dir)?;
        let tok = CohereAsrTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;

        let fb_opt = if st.contains("preprocessor.featurizer.fb") {
            Some(st.read_f32("preprocessor.featurizer.fb")?)
        } else {
            None
        };
        let win_opt = if st.contains("preprocessor.featurizer.window") {
            Some(st.read_f32("preprocessor.featurizer.window")?)
        } else {
            None
        };
        let mel = MelFrontend::new(fb_opt, win_opt);

        let enc_mode = quant.enc;
        let dec_mode = quant.dec;

        let mut keep = Vec::new();
        let i_dummy = alloc_bytes(&mut keep, gpu, 64)?;

        // Precompute encoder RoPE [MAX_ENC_FRAMES, enc_head_dim / 2] (cos, sin) table (~320 KB)
        let half_dh = cfg.enc_head_dim / 2;
        let mut rope_cs = Vec::with_capacity(MAX_ENC_FRAMES * half_dh * 2);
        for t in 0..MAX_ENC_FRAMES {
            for i in 0..half_dh {
                let inv_freq = (cfg.enc_rope_theta as f64).powf(-(2.0 * i as f64) / cfg.enc_head_dim as f64);
                let ang = t as f64 * inv_freq;
                rope_cs.push(ang.cos() as f32);
                rope_cs.push(ang.sin() as f32);
            }
        }
        let i_enc_rope_cs = upload_f32(&mut keep, gpu, &rope_cs)?;

        // 1. Subsampler weights (keep pointwise & pre_encode.out in F16 for acoustic precision)
        let sub = SubBufs {
            c0_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.0.weight")?)?,
            c0_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.0.bias")?)?,
            c2_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.2.weight")?)?,
            c2_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.2.bias")?)?,
            c3_w: upload_enc_w(&mut keep, gpu, i_dummy, &st.read_f32("encoder.pre_encode.conv.3.weight")?, 256, 256, WeightFmt::F16)?,
            c3_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.3.bias")?)?,
            c5_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.5.weight")?)?,
            c5_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.5.bias")?)?,
            c6_w: upload_enc_w(&mut keep, gpu, i_dummy, &st.read_f32("encoder.pre_encode.conv.6.weight")?, 256, 256, WeightFmt::F16)?,
            c6_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.6.bias")?)?,
            out_w: upload_enc_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32("encoder.pre_encode.out.weight")?,
                cfg.enc_dim, cfg.enc_sub_channels * (cfg.num_mel_bins / cfg.enc_sub_factor), WeightFmt::F16,
            )?,
            out_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.out.bias")?)?,
        };

        // 2. Encoder Conformer layers (24 Nano / 48 Full)
        let mut enc_layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("encoder.layers.{l}");
            // Fold BatchNorm1d (eps=1e-5) into depthwise_conv weight & bias!
            let dw_w_raw = st.read_f32(&format!("{p}.conv.depthwise_conv.weight"))?;
            let dw_b_raw = st.read_f32(&format!("{p}.conv.depthwise_conv.bias"))?;
            let bn_w = st.read_f32(&format!("{p}.conv.batch_norm.weight"))?;
            let bn_b = st.read_f32(&format!("{p}.conv.batch_norm.bias"))?;
            let bn_mean = st.read_f32(&format!("{p}.conv.batch_norm.running_mean"))?;
            let bn_var = st.read_f32(&format!("{p}.conv.batch_norm.running_var"))?;
            let ks = cfg.enc_conv_kernel;
            let mut dw_w_folded = vec![0.0f32; cfg.enc_dim * ks];
            let mut dw_b_folded = vec![0.0f32; cfg.enc_dim];
            for c in 0..cfg.enc_dim {
                let s = bn_w[c] / (bn_var[c] + 1e-5f32).sqrt();
                for k in 0..ks {
                    dw_w_folded[c * ks + k] = dw_w_raw[c * ks + k] * s;
                }
                dw_b_folded[c] = (dw_b_raw[c] - bn_mean[c]) * s + bn_b[c];
            }

            let ff1_gu = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &concat_f32(&st, &[format!("{p}.feed_forward1.gate_proj.weight"), format!("{p}.feed_forward1.up_proj.weight")])?,
                2 * cfg.enc_inter, cfg.enc_dim, enc_mode,
            )?;
            let ff1_gu_b = upload_f32(
                &mut keep, gpu,
                &concat_f32(&st, &[format!("{p}.feed_forward1.gate_proj.bias"), format!("{p}.feed_forward1.up_proj.bias")])?,
            )?;
            let ff1_dn = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.feed_forward1.down_proj.weight"))?,
                cfg.enc_dim, cfg.enc_inter, enc_mode,
            )?;
            let ff1_dn_b = upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.feed_forward1.down_proj.bias"))?)?;

            let qkv = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &concat_f32(&st, &[
                    format!("{p}.self_attn.linear_q.weight"),
                    format!("{p}.self_attn.linear_k.weight"),
                    format!("{p}.self_attn.linear_v.weight"),
                ])?,
                3 * cfg.enc_dim, cfg.enc_dim, enc_mode,
            )?;
            let o_proj = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.self_attn.linear_out.weight"))?,
                cfg.enc_dim, cfg.enc_dim, enc_mode,
            )?;

            let pw1 = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.conv.pointwise_conv1.weight"))?,
                2 * cfg.enc_dim, cfg.enc_dim, enc_mode,
            )?;
            let pw2 = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.conv.pointwise_conv2.weight"))?,
                cfg.enc_dim, cfg.enc_dim, enc_mode,
            )?;

            let ff2_gu = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &concat_f32(&st, &[format!("{p}.feed_forward2.gate_proj.weight"), format!("{p}.feed_forward2.up_proj.weight")])?,
                2 * cfg.enc_inter, cfg.enc_dim, enc_mode,
            )?;
            let ff2_gu_b = upload_f32(
                &mut keep, gpu,
                &concat_f32(&st, &[format!("{p}.feed_forward2.gate_proj.bias"), format!("{p}.feed_forward2.up_proj.bias")])?,
            )?;
            let ff2_dn = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.feed_forward2.down_proj.weight"))?,
                cfg.enc_dim, cfg.enc_inter, enc_mode,
            )?;
            let ff2_dn_b = upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.feed_forward2.down_proj.bias"))?)?;

            enc_layers.push(EncLayerBufs {
                norm_ff1: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_feed_forward1.weight"))?)?,
                ff1_gu, ff1_gu_b, ff1_dn, ff1_dn_b,
                norm_attn: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_self_att.weight"))?)?,
                qkv,
                q_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.q_norm.weight"))?)?,
                k_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.k_norm.weight"))?)?,
                o_proj,
                o_bias: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.linear_out.bias"))?)?,
                norm_conv: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_conv.weight"))?)?,
                pw1,
                pw1_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.conv.pointwise_conv1.bias"))?)?,
                dw_w: upload_f32(&mut keep, gpu, &dw_w_folded)?,
                dw_b: upload_f32(&mut keep, gpu, &dw_b_folded)?,
                pw2,
                pw2_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.conv.pointwise_conv2.bias"))?)?,
                norm_ff2: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_feed_forward2.weight"))?)?,
                ff2_gu, ff2_gu_b, ff2_dn, ff2_dn_b,
            });
        }

        let i_enc_final_norm = upload_f32(&mut keep, gpu, &st.read_f32("encoder.final_norm.weight")?)?;
        let enc_bridge = upload_enc_w(
            &mut keep, gpu, i_dummy,
            &st.read_f32("transf_decoder._decoder.encoder_bridge.weight")?,
            cfg.dec_dim, cfg.enc_dim, WeightFmt::F16,
        )?;

        // 3. Decoder layers (4 Nano / 8 Full)
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        let q_dim = cfg.dec_heads * cfg.dec_head_dim;
        let kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim;
        for l in 0..cfg.dec_layers {
            let p = format!("transf_decoder._decoder.layers.{l}");
            let self_qkv = upload_dec_w(
                &mut keep, gpu, i_dummy,
                &concat_f32(&st, &[
                    format!("{p}.self_attention.q_proj.weight"),
                    format!("{p}.self_attention.k_proj.weight"),
                    format!("{p}.self_attention.v_proj.weight"),
                ])?,
                q_dim + 2 * kv_dim, cfg.dec_dim, dec_mode,
            )?;
            let self_o = upload_dec_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.self_attention.o_proj.weight"))?,
                cfg.dec_dim, q_dim, dec_mode,
            )?;
            let cross_q = upload_dec_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.cross_attention.q_proj.weight"))?,
                q_dim, cfg.dec_dim, dec_mode,
            )?;
            let cross_kv = upload_enc_w(
                &mut keep, gpu, i_dummy,
                &concat_f32(&st, &[
                    format!("{p}.cross_attention.k_proj.weight"),
                    format!("{p}.cross_attention.v_proj.weight"),
                ])?,
                2 * q_dim, cfg.dec_dim, WeightFmt::F16,
            )?;
            let cross_o = upload_dec_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.cross_attention.o_proj.weight"))?,
                cfg.dec_dim, q_dim, dec_mode,
            )?;
            let ffn_gu = upload_dec_w(
                &mut keep, gpu, i_dummy,
                &concat_f32(&st, &[
                    format!("{p}.ffn.gate_proj.weight"),
                    format!("{p}.ffn.up_proj.weight"),
                ])?,
                2 * cfg.dec_inter, cfg.dec_dim, dec_mode,
            )?;
            let ffn_dn = upload_dec_w(
                &mut keep, gpu, i_dummy,
                &st.read_f32(&format!("{p}.ffn.down_proj.weight"))?,
                cfg.dec_dim, cfg.dec_inter, dec_mode,
            )?;

            let self_kv_bytes = (cfg.dec_kv_heads * MAX_DEC_TOKENS * cfg.dec_head_dim * 2) as u64;
            let cross_kv_bytes = (cfg.dec_heads * MAX_ENC_FRAMES * cfg.dec_head_dim * 2) as u64;

            dec_layers.push(DecLayerBufs {
                self_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_norm.weight"))?)?,
                self_qkv,
                self_q_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attention.q_norm.weight"))?)?,
                self_k_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attention.k_norm.weight"))?)?,
                self_o,
                cross_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.cross_norm.weight"))?)?,
                cross_q,
                cross_q_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.cross_attention.q_norm.weight"))?)?,
                cross_kv,
                cross_k_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.cross_attention.k_norm.weight"))?)?,
                cross_o,
                ffn_norm: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.ffn_norm.weight"))?)?,
                ffn_gu,
                ffn_dn,
                self_k_cache: alloc_bytes(&mut keep, gpu, self_kv_bytes)?,
                self_v_cache: alloc_bytes(&mut keep, gpu, self_kv_bytes)?,
                cross_k_cache: alloc_bytes(&mut keep, gpu, cross_kv_bytes)?,
                cross_v_cache: alloc_bytes(&mut keep, gpu, cross_kv_bytes)?,
            });
        }

        let i_dec_final_norm = upload_f32(&mut keep, gpu, &st.read_f32("transf_decoder._decoder.final_norm.weight")?)?;
        let emb_f32 = st.read_f32("transf_decoder._decoder.embedding.token_embedding.weight")?;
        let emb_f16: Vec<u16> = emb_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_embed_f16 = upload_f16_bits(&mut keep, gpu, &emb_f16)?;
        let lm_head = match dec_mode {
            WeightFmt::F16 => DecW { ci: i_embed_f16, pi: i_dummy, rows: cfg.vocab_size as u32, k: cfg.dec_dim as u32 },
            other => upload_dec_w(&mut keep, gpu, i_dummy, &emb_f32, cfg.vocab_size, cfg.dec_dim, other)?,
        };

        // 4. Scratch buffers (F16 subsampler + lifetime aliasing saves ~100 MiB!)
        let t1_max = (MAX_MEL_FRAMES + 1) / 2;
        let t2_max = (t1_max + 1) / 2;
        let i_mel_in = alloc_bytes(&mut keep, gpu, (MAX_MEL_FRAMES * N_MELS * 4) as u64)?;
        let sub0_bytes = (256 * t1_max * 64 * 2).max(MAX_ENC_FRAMES * 2 * cfg.enc_inter * 2) as u64;
        let sub1_bytes = (256 * t2_max * 32 * 2).max(MAX_ENC_FRAMES * 3 * cfg.enc_dim * 2) as u64;
        let i_sub0 = alloc_bytes(&mut keep, gpu, sub0_bytes)?;
        let i_sub1 = alloc_bytes(&mut keep, gpu, sub1_bytes)?;
        let i_sub_dw = alloc_bytes(&mut keep, gpu, (t2_max * 32 * 256 * 2) as u64)?;
        let i_sub_pw = alloc_bytes(&mut keep, gpu, (t2_max * 32 * 256 * 2) as u64)?;
        let i_sub_flat = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * 4096 * 2) as u64)?;

        let i_enc_h = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 4) as u64)?;
        let i_enc_norm = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 2) as u64)?;
        // Subsampler finishes before Conformer starts -> alias large encoder scratch onto i_sub0/i_sub1/i_sub_dw/i_sub_pw!
        let i_enc_gu = i_sub0;
        let i_enc_qkv = i_sub1;
        let i_enc_act = i_sub_dw;
        let i_enc_tmp = i_sub_pw;
        let i_enc_q = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 2) as u64)?;
        let i_enc_k = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 2) as u64)?;
        let i_enc_v = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 2) as u64)?;
        let i_enc_attn_o = i_sub_flat;
        let i_enc_bridge_out = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.dec_dim * 2) as u64)?;
        let i_cross_kv_tmp = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * 2 * cfg.dec_dim * 2) as u64)?;

        // Pack decoder state [4] u32 (16B) + precomputed decoder RoPE [MAX_DEC_TOKENS, 64] float2 (256 KB) in one buffer!
        let mut state_and_rope = vec![0.0f32; 4 + MAX_DEC_TOKENS * 64 * 2];
        for pos in 0..MAX_DEC_TOKENS {
            for i in 0..64 {
                let inv_freq = (cfg.dec_rope_theta as f64).powf(-(2.0 * i as f64) / 128.0);
                let ang = pos as f64 * inv_freq;
                state_and_rope[4 + (pos * 64 + i) * 2] = ang.cos() as f32;
                state_and_rope[4 + (pos * 64 + i) * 2 + 1] = ang.sin() as f32;
            }
        }
        let i_state = upload_f32(&mut keep, gpu, &state_and_rope)?;
        let i_prompt_buf = alloc_bytes(&mut keep, gpu, 64)?;
        let i_out_toks = alloc_bytes(&mut keep, gpu, (DEC_BATCH_K * 4) as u64)?;
        let i_dec_h = alloc_bytes(&mut keep, gpu, (cfg.dec_dim * 4) as u64)?;
        let i_dec_x = alloc_bytes(&mut keep, gpu, (cfg.dec_dim * 4) as u64)?;
        let max_q8 = cfg.dec_inter.max(cfg.dec_dim);
        let i_dec_q8 = alloc_bytes(&mut keep, gpu, max_q8 as u64)?;
        let i_dec_sa = alloc_bytes(&mut keep, gpu, ((max_q8 / 32) * 4) as u64)?;
        let i_dec_qkv = alloc_bytes(&mut keep, gpu, ((q_dim + 2 * kv_dim) * 4) as u64)?;
        let i_dec_attn = alloc_bytes(&mut keep, gpu, (q_dim * 4) as u64)?;
        let i_dec_sub = alloc_bytes(&mut keep, gpu, (cfg.dec_dim * 4) as u64)?;
        let i_dec_gu = alloc_bytes(&mut keep, gpu, (2 * cfg.dec_inter * 4) as u64)?;
        let i_dec_mlp = alloc_bytes(&mut keep, gpu, (cfg.dec_inter * 4) as u64)?;
        let i_dec_logits = alloc_bytes(&mut keep, gpu, (cfg.vocab_size * 4) as u64)?;

        // 5. Build static decoder pipelines & recorded graphs:
        //    - `dec_prompt_cmd`: runs all 5 prompt tokens (0..5) in ONE GPU submission
        //    - `dec_batch_cmd`: runs DEC_BATCH_K (8) full decode steps in ONE GPU submission
        let mut pipes = Vec::new();
        let d = &keep[i_dummy];
        let push_pipe = |pipes: &mut Vec<Pipe>, p: Pipe| -> usize {
            pipes.push(p);
            pipes.len() - 1
        };

        let p_emb = push_pipe(&mut pipes, pipe_cohere_op(
            gpu, COHERE_OP_DEC_EMBED, 256, &keep[i_embed_f16], &keep[i_state], &keep[i_dec_h], &keep[i_prompt_buf], d, d, d,
        )?);
        let p_quant_attn = push_pipe(&mut pipes, pipe_cohere_op(
            gpu, COHERE_OP_DEC_QUANT_Q8, 256, &keep[i_dec_attn], &keep[i_dec_q8], &keep[i_dec_sa], d, d, d, d,
        )?);
        let p_swiglu = push_pipe(&mut pipes, pipe_cohere_op(
            gpu, COHERE_OP_DEC_SWIGLU_Q8, 256, &keep[i_dec_gu], &keep[i_dec_mlp], &keep[i_dec_q8], &keep[i_dec_sa], d, d, d,
        )?);

        // Pre-build 1-step decoder layer dispatch template (shared by both prompt prefill and batched decode)
        let mut layer_body: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        let add_dec_gemv = |pipes: &mut Vec<Pipe>,
                            meta: &mut Vec<(usize, Vec<u8>, u32, u32, u32, bool)>,
                            w: &DecW,
                            x_f32: usize,
                            out_buf: usize|
         -> Result<()> {
            match dec_mode {
                WeightFmt::Q4_0 => {
                    let p = push_pipe(pipes, pipe_cohere_op(
                        gpu, COHERE_OP_DEC_Q4_GEMV, 128, &keep[w.ci], &keep[w.pi], &keep[x_f32], &keep[out_buf], d, d, d,
                    )?);
                    let pc = cohere_push(w.rows, w.k / 32, 0, 0, 0, 0, 0.0, 0.0);
                    meta.push((p, pc, w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Q4_1 => {
                    let p = push_pipe(pipes, pipe_cohere_op(
                        gpu, COHERE_OP_DEC_Q4_1_GEMV, 128, &keep[w.ci], &keep[w.pi], &keep[x_f32], &keep[out_buf], d, d, d,
                    )?);
                    let pc = cohere_push(w.rows, w.k / 32, 0, 0, 0, 0, 0.0, 0.0);
                    meta.push((p, pc, w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Q5_0 => {
                    let p = push_pipe(pipes, pipe_cohere_op(
                        gpu, COHERE_OP_DEC_Q5_0_GEMV, 256, &keep[w.ci], &keep[w.pi], &keep[x_f32], &keep[out_buf], d, d, d,
                    )?);
                    let pc = cohere_push(w.rows, w.k / 32, 0, 0, 0, 0, 0.0, 0.0);
                    meta.push((p, pc, w.rows.div_ceil(16), 1, 1, true));
                }
                WeightFmt::Q8_0 => {
                    let p = push_pipe(pipes, pipe_q8_m_opt(
                        gpu, 1, false, &keep[w.ci], &keep[w.pi], &keep[i_dec_q8], &keep[i_dec_sa], &keep[out_buf],
                    )?);
                    let pc = bytemuck::bytes_of(&PcQ8Gemv { n_rows: w.rows, n_blocks: w.k / 32, mode: 0 }).to_vec();
                    meta.push((p, pc, w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::F16 => {
                    let p = push_pipe(pipes, pipe_cohere_op(
                        gpu, COHERE_OP_DEC_F16_GEMV, 256, &keep[w.ci], &keep[x_f32], &keep[out_buf], d, d, d, d,
                    )?);
                    let pc = cohere_push(w.rows, w.k, 0, 0, 0, 0, 0.0, 0.0);
                    meta.push((p, pc, w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Bf16 => {
                    let p = push_pipe(pipes, pipe_cohere_op(
                        gpu, COHERE_OP_DEC_BF16_GEMV, 256, &keep[w.ci], &keep[x_f32], &keep[out_buf], d, d, d, d,
                    )?);
                    let pc = cohere_push(w.rows, w.k, 0, 0, 0, 0, 0.0, 0.0);
                    meta.push((p, pc, w.rows.div_ceil(8), 1, 1, true));
                }
            }
            Ok(())
        };

        let want_q8 = u32::from(dec_mode == WeightFmt::Q8_0);
        for l in 0..cfg.dec_layers {
            let dl = &dec_layers[l];
            let p_sn = push_pipe(&mut pipes, pipe_cohere_op(
                gpu, COHERE_OP_DEC_RMS_NORM_Q8, 256,
                &keep[i_dec_h], &keep[dl.self_norm], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub], d,
            )?);
            layer_body.push((p_sn, cohere_push(cfg.dec_dim as u32, u32::from(l > 0), want_q8, 0, 0, 0, cfg.dec_rms_eps, 0.0), 1, 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.self_qkv, i_dec_x, i_dec_qkv)?;

            let p_sa = push_pipe(&mut pipes, pipe_cohere_op(
                gpu, COHERE_OP_DEC_SELF_ATTN, 256,
                &keep[i_dec_qkv], &keep[dl.self_q_norm], &keep[dl.self_k_norm],
                &keep[dl.self_k_cache], &keep[dl.self_v_cache], &keep[i_state], &keep[i_dec_attn],
            )?);
            layer_body.push((p_sa, cohere_push(MAX_DEC_TOKENS as u32, 0, 0, 0, 0, 0, cfg.dec_rms_eps, cfg.dec_rope_theta), 1, 1, 1, true));

            if dec_mode == WeightFmt::Q8_0 {
                layer_body.push((p_quant_attn, cohere_push(q_dim as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (q_dim as u32).div_ceil(256), 1, 1, true));
            }
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.self_o, i_dec_attn, i_dec_sub)?;

            let p_cn = push_pipe(&mut pipes, pipe_cohere_op(
                gpu, COHERE_OP_DEC_RMS_NORM_Q8, 256,
                &keep[i_dec_h], &keep[dl.cross_norm], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub], d,
            )?);
            layer_body.push((p_cn, cohere_push(cfg.dec_dim as u32, 1, want_q8, 0, 0, 0, cfg.dec_rms_eps, 0.0), 1, 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.cross_q, i_dec_x, i_dec_qkv)?;

            let p_ca = push_pipe(&mut pipes, pipe_cohere_op(
                gpu, COHERE_OP_DEC_CROSS_ATTN, 128,
                &keep[i_dec_qkv], &keep[dl.cross_q_norm],
                &keep[dl.cross_k_cache], &keep[dl.cross_v_cache], &keep[i_state], &keep[i_dec_attn], d,
            )?);
            layer_body.push((p_ca, cohere_push(MAX_ENC_FRAMES as u32, 0, 0, 0, 0, 0, cfg.dec_rms_eps, 0.0), cfg.dec_heads as u32, 1, 1, true));

            if dec_mode == WeightFmt::Q8_0 {
                layer_body.push((p_quant_attn, cohere_push(q_dim as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (q_dim as u32).div_ceil(256), 1, 1, true));
            }
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.cross_o, i_dec_attn, i_dec_sub)?;

            let p_fn = push_pipe(&mut pipes, pipe_cohere_op(
                gpu, COHERE_OP_DEC_RMS_NORM_Q8, 256,
                &keep[i_dec_h], &keep[dl.ffn_norm], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub], d,
            )?);
            layer_body.push((p_fn, cohere_push(cfg.dec_dim as u32, 1, want_q8, 0, 0, 0, cfg.dec_rms_eps, 0.0), 1, 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.ffn_gu, i_dec_x, i_dec_gu)?;
            layer_body.push((p_swiglu, cohere_push(cfg.dec_inter as u32, want_q8, 0, 0, 0, 0, 0.0, 0.0), (cfg.dec_inter as u32).div_ceil(256), 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.ffn_dn, i_dec_mlp, i_dec_sub)?;
        }

        let p_final_n = push_pipe(&mut pipes, pipe_cohere_op(
            gpu, COHERE_OP_DEC_RMS_NORM_Q8, 256,
            &keep[i_dec_h], &keep[i_dec_final_norm], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub], d,
        )?);
        let mut lm_tail: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        lm_tail.push((p_final_n, cohere_push(cfg.dec_dim as u32, 1, want_q8, 0, 0, 0, cfg.dec_rms_eps, 0.0), 1, 1, 1, true));
        add_dec_gemv(&mut pipes, &mut lm_tail, &lm_head, i_dec_x, i_dec_logits)?;

        let p_am = push_pipe(&mut pipes, pipe_cohere_op(
            gpu, COHERE_OP_DEC_ARGMAX, 256, &keep[i_dec_logits], &keep[i_state], &keep[i_out_toks], d, d, d, d,
        )?);

        let emb_gx = (cfg.dec_dim as u32).div_ceil(256);

        // Record single-submission prompt prefill (5 prompt tokens 0..5)
        let mut prompt_meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        for p_idx in 0..(PROMPT_LEN_FIXED - 1) {
            prompt_meta.push((p_emb, cohere_push(cfg.dec_dim as u32, p_idx as u32, 1, 0, 0, 0, 0.0, 0.0), emb_gx, 1, 1, p_idx > 0));
            prompt_meta.extend_from_slice(&layer_body);
        }

        // Record batched DEC_BATCH_K (8) decode steps in ONE RecordedCmd!
        let mut batch_meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        for slot in 0..DEC_BATCH_K {
            batch_meta.push((p_emb, cohere_push(cfg.dec_dim as u32, 0, 0, 0, 0, 0, 0.0, 0.0), emb_gx, 1, 1, slot > 0));
            batch_meta.extend_from_slice(&layer_body);
            batch_meta.extend_from_slice(&lm_tail);
            batch_meta.push((p_am, cohere_push(cfg.vocab_size as u32, 1, slot as u32, 0, 0, 0, 0.0, 0.0), 1, 1, 1, true));
        }

        let record_meta = |meta: &[(usize, Vec<u8>, u32, u32, u32, bool)]| -> Result<RecordedCmd> {
            let items: Vec<Item> = meta
                .iter()
                .map(|(pi, pc, gx, gy, gz, bar)| Item::Dispatch3(&pipes[*pi], pc.as_slice(), *gx, *gy, *gz, *bar))
                .collect();
            gpu.record_items(&items)
        };
        let dec_batch_cmd = record_meta(&batch_meta)?;
        let dec_prompt_cmd = record_meta(&prompt_meta)?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.size).sum();
        eprintln!(
            "CohereAsrGpu loaded: {}L enc (d={}) + {}L dec (d={}) [{:?}] {:.1} MiB GPU in {:.0} ms",
            cfg.enc_layers, cfg.enc_dim, cfg.dec_layers, cfg.dec_dim, quant,
            gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Self {
            cfg, tok, mel, quant, gpu_mem_bytes, keep, i_dummy, i_enc_rope_cs, sub, enc_layers, i_enc_final_norm, enc_bridge,
            dec_layers,
            i_mel_in, i_sub0, i_sub1, i_sub_dw, i_sub_pw, i_sub_flat, i_enc_h, i_enc_norm, i_enc_gu, i_enc_act,
            i_enc_tmp, i_enc_qkv, i_enc_q, i_enc_k, i_enc_v, i_enc_attn_o, i_enc_bridge_out, i_cross_kv_tmp,
            i_state, i_prompt_buf, i_out_toks,
            _dec_pipes: pipes, enc_cmds: HashMap::new(), dec_batch_cmd, dec_prompt_cmd,
        })
    }

    fn build_encoder_cmd(&self, gpu: &Gpu, mel_frames: usize, t_enc: usize) -> Result<(RecordedCmd, Vec<Pipe>)> {
        let bm = std::env::var("COHERE_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(64u32);
        // Adaptive BN: pick 32 when t_enc % 64 is in 1..=32 to avoid >50% wasted tail tile!
        let default_bn = if t_enc <= 32 || (t_enc % 64 != 0 && t_enc % 64 <= 32) { 32u32 } else { 64u32 };
        let bn = std::env::var("COHERE_BN").ok().and_then(|v| v.parse().ok()).unwrap_or(default_bn);
        let f16_acc = std::env::var("COHERE_F16_ACC").ok().as_deref() == Some("1");
        let d = &self.keep[self.i_dummy];
        let mut local_pipes: Vec<Pipe> = Vec::new();
        let mut meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();

        let push_p = |lp: &mut Vec<Pipe>, p: Pipe| -> usize {
            lp.push(p);
            lp.len() - 1
        };

        // 1. Subsampler (3 fused Conv2D dispatches)
        let t1 = (mel_frames + 1) / 2;
        let t2 = (t1 + 1) / 2;
        let t3 = (t2 + 1) / 2;
        debug_assert_eq!(t3, t_enc);

        let p_c0 = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_SUB_CONV0, 256,
            &self.keep[self.i_mel_in], &self.keep[self.sub.c0_w], &self.keep[self.sub.c0_b],
            &self.keep[self.i_sub0], d, d, d,
        )?);
        meta.push((p_c0, cohere_push(mel_frames as u32, 128, t1 as u32, 64, 0, 0, 0.0, 0.0), t1 as u32, 64, 1, false));

        // Layer 1: DW conv2d -> qwen4_mm PW conv2d (256x256 F16 simdgroup_matrix!) -> bias + SiLU -> i_sub1
        let p_dw1 = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_SUB_DW_PW, 256,
            &self.keep[self.i_sub0], &self.keep[self.sub.c2_w], &self.keep[self.sub.c2_b],
            &self.keep[self.i_sub_dw], d, d, d,
        )?);
        meta.push((p_dw1, cohere_push(t1 as u32, 64, t2 as u32, 32, 0, 0, 0.0, 0.0), t2 as u32, 32, 1, true));

        let n_pix1 = (t2 * 32) as u32;
        let p_pw1 = push_p(&mut local_pipes, pipe_q4_mm_acc(
            gpu, Q4_MM_F16, true, 1, 64, 64, false,
            &self.keep[self.sub.c3_w.ci], &self.keep[self.sub.c3_w.pi],
            &self.keep[self.i_sub_dw], &self.keep[self.i_sub_pw], d, d,
        )?);
        meta.push((
            p_pw1,
            bytemuck::bytes_of(&PcQ4Mm { m: 256, n: n_pix1, k: 256, split_k: 1, hc: 1 }).to_vec(),
            256u32.div_ceil(64), n_pix1.div_ceil(64), 1, true,
        ));
        let p_bs1 = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_SUB_BIAS_SILU, 256,
            &self.keep[self.i_sub_pw], &self.keep[self.sub.c3_b], &self.keep[self.i_sub1], d, d, d, d,
        )?);
        meta.push((p_bs1, cohere_push(0, 0, t2 as u32, 32, 0, 0, 0.0, 0.0), t2 as u32, 32, 1, true));

        // Layer 2: DW conv2d -> qwen4_mm PW conv2d (256x256 F16 simdgroup_matrix!) -> bias + SiLU -> i_sub_flat
        let p_dw2 = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_SUB_DW_PW, 256,
            &self.keep[self.i_sub1], &self.keep[self.sub.c5_w], &self.keep[self.sub.c5_b],
            &self.keep[self.i_sub_dw], d, d, d,
        )?);
        meta.push((p_dw2, cohere_push(t2 as u32, 32, t3 as u32, 16, 0, 0, 0.0, 0.0), t3 as u32, 16, 1, true));

        let n_pix2 = (t3 * 16) as u32;
        let p_pw2 = push_p(&mut local_pipes, pipe_q4_mm_acc(
            gpu, Q4_MM_F16, true, 1, 64, 64, false,
            &self.keep[self.sub.c6_w.ci], &self.keep[self.sub.c6_w.pi],
            &self.keep[self.i_sub_dw], &self.keep[self.i_sub_pw], d, d,
        )?);
        meta.push((
            p_pw2,
            bytemuck::bytes_of(&PcQ4Mm { m: 256, n: n_pix2, k: 256, split_k: 1, hc: 1 }).to_vec(),
            256u32.div_ceil(64), n_pix2.div_ceil(64), 1, true,
        ));
        let p_bs2 = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_SUB_BIAS_SILU, 256,
            &self.keep[self.i_sub_pw], &self.keep[self.sub.c6_b], &self.keep[self.i_sub_flat], d, d, d, d,
        )?);
        meta.push((p_bs2, cohere_push(0, 0, t3 as u32, 16, 1, 0, 0.0, 0.0), t3 as u32, 16, 1, true));

        let t32 = t_enc as u32;
        let d_enc = self.cfg.enc_dim as u32;
        let inter = self.cfg.enc_inter as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.enc_head_dim as u32;
        let eps = self.cfg.enc_rms_eps;
        let theta = self.cfg.enc_rope_theta;

        let push_mm = |lp: &mut Vec<Pipe>,
                       meta: &mut Vec<(usize, Vec<u8>, u32, u32, u32, bool)>,
                       w: &EncW,
                       x_buf: usize,
                       y_buf: usize|
         -> Result<()> {
            let p = push_p(lp, pipe_q4_mm_acc(
                gpu, w.fmt, true, 1, bm, bn, f16_acc,
                &self.keep[w.ci], &self.keep[w.pi], &self.keep[x_buf], &self.keep[y_buf], d, d,
            )?);
            let pc = bytemuck::bytes_of(&PcQ4Mm { m: w.rows, n: t32, k: w.k, split_k: 1, hc: 1 }).to_vec();
            meta.push((p, pc, w.rows.div_ceil(bm), t32.div_ceil(bn), 1, true));
            Ok(())
        };

        // pre_encode.out: [t_enc, 4096] F16 -> [t_enc, d_enc] F16 -> overwrite i_enc_h F32 (+ bias)
        push_mm(&mut local_pipes, &mut meta, &self.sub.out_w, self.i_sub_flat, self.i_enc_tmp)?;
        let p_sub_b = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_RES_ADD_BIAS, 256,
            &self.keep[self.i_enc_h], &self.keep[self.i_enc_tmp], &self.keep[self.sub.out_b], d, d, d, d,
        )?);
        meta.push((p_sub_b, cohere_push(d_enc, 0, 1, 1, 0, 0, 1.0, 0.0), d_enc.div_ceil(256), t32, 1, true));

        let attn_d_max = if dh <= 96 { 96u32 } else { 160u32 };
        let p_attn = push_p(&mut local_pipes, pipe_cohere_op_spec(
            gpu, COHERE_OP_ENC_ATTN, attn_d_max, 128,
            &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v],
            &self.keep[self.i_enc_attn_o], d, d, d,
        )?);
        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        // 2. 24L / 48L Conformer blocks (every RES_ADD_BIAS fused into the next RMSNorm!)
        for l in 0..self.cfg.enc_layers {
            let el = &self.enc_layers[l];

            // --- FF1 (0.5 residual scale); fuses previous layer's FF2 residual add when l > 0 ---
            let (p_n1, n1_add, n1_scale) = if l == 0 {
                let p = push_p(&mut local_pipes, pipe_cohere_op(
                    gpu, COHERE_OP_RMS_NORM_F16, 256,
                    &self.keep[self.i_enc_h], &self.keep[el.norm_ff1], &self.keep[self.i_enc_norm], d, d, d, d,
                )?);
                (p, 0u32, 0.0f32)
            } else {
                let prev = &self.enc_layers[l - 1];
                let p = push_p(&mut local_pipes, pipe_cohere_op(
                    gpu, COHERE_OP_RMS_NORM_F16, 256,
                    &self.keep[self.i_enc_h], &self.keep[el.norm_ff1], &self.keep[self.i_enc_norm],
                    &self.keep[self.i_enc_tmp], &self.keep[prev.ff2_dn_b], d, d,
                )?);
                (p, 1u32, self.cfg.enc_ff_scale)
            };
            meta.push((p_n1, cohere_push(d_enc, 0, n1_add, 0, 0, 0, eps, n1_scale), t32, 1, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.ff1_gu, self.i_enc_norm, self.i_enc_gu)?;
            let p_sg1 = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_SWIGLU_BIAS_F16, 256, &self.keep[self.i_enc_gu], &self.keep[el.ff1_gu_b], &self.keep[self.i_enc_act], d, d, d, d,
            )?);
            meta.push((p_sg1, cohere_push(inter, 0, 0, 0, 0, 0, 0.0, 0.0), inter.div_ceil(256), t32, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.ff1_dn, self.i_enc_act, self.i_enc_tmp)?;

            // --- Bidirectional Self-Attention (fuses FF1 residual add!) ---
            let p_na = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_RMS_NORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_attn], &self.keep[self.i_enc_norm],
                &self.keep[self.i_enc_tmp], &self.keep[el.ff1_dn_b], d, d,
            )?);
            meta.push((p_na, cohere_push(d_enc, 0, 1, 0, 0, 0, eps, self.cfg.enc_ff_scale), t32, 1, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.qkv, self.i_enc_norm, self.i_enc_qkv)?;
            let p_qkv = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_ENC_QKV_NORM_ROPE, 256,
                &self.keep[self.i_enc_qkv], &self.keep[el.q_norm], &self.keep[el.k_norm],
                &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], &self.keep[self.i_enc_rope_cs],
            )?);
            meta.push((p_qkv, cohere_push(t32, n_h, dh, 0, 0, 0, eps, theta), t32, n_h, 1, true));
            meta.push((p_attn, cohere_push(t32, n_h, dh, 0, 0, 0, attn_scale, 0.0), t32.div_ceil(32), n_h, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.o_proj, self.i_enc_attn_o, self.i_enc_tmp)?;

            // --- Conformer Conv Module (fuses Self-Attention residual add!) ---
            let p_nc = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_RMS_NORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_conv], &self.keep[self.i_enc_norm],
                &self.keep[self.i_enc_tmp], &self.keep[el.o_bias], d, d,
            )?);
            meta.push((p_nc, cohere_push(d_enc, 0, 1, 0, 0, 0, eps, 1.0), t32, 1, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.pw1, self.i_enc_norm, self.i_enc_qkv)?;
            let p_dw = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_CONV_GLU_DW_SILU, 256,
                &self.keep[self.i_enc_qkv], &self.keep[el.pw1_b], &self.keep[el.dw_w], &self.keep[el.dw_b],
                &self.keep[self.i_enc_attn_o], d, d,
            )?);
            meta.push((p_dw, cohere_push(t32, d_enc, 0, 0, 0, 0, 0.0, 0.0), d_enc, 1, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.pw2, self.i_enc_attn_o, self.i_enc_tmp)?;

            // --- FF2 (fuses Conv residual add!) ---
            let p_n2 = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_RMS_NORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_ff2], &self.keep[self.i_enc_norm],
                &self.keep[self.i_enc_tmp], &self.keep[el.pw2_b], d, d,
            )?);
            meta.push((p_n2, cohere_push(d_enc, 0, 1, 0, 0, 0, eps, 1.0), t32, 1, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.ff2_gu, self.i_enc_norm, self.i_enc_gu)?;
            let p_sg2 = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_SWIGLU_BIAS_F16, 256, &self.keep[self.i_enc_gu], &self.keep[el.ff2_gu_b], &self.keep[self.i_enc_act], d, d, d, d,
            )?);
            meta.push((p_sg2, cohere_push(inter, 0, 0, 0, 0, 0, 0.0, 0.0), inter.div_ceil(256), t32, 1, true));
            push_mm(&mut local_pipes, &mut meta, &el.ff2_dn, self.i_enc_act, self.i_enc_tmp)?;
        }

        // 3. Encoder final RMSNorm (fuses last layer's FF2 residual add!) -> encoder_bridge -> cross-K/V!
        let last_enc = self.enc_layers.last().unwrap();
        let p_efn = push_p(&mut local_pipes, pipe_cohere_op(
            gpu, COHERE_OP_RMS_NORM_F16, 256,
            &self.keep[self.i_enc_h], &self.keep[self.i_enc_final_norm], &self.keep[self.i_enc_norm],
            &self.keep[self.i_enc_tmp], &self.keep[last_enc.ff2_dn_b], d, d,
        )?);
        meta.push((p_efn, cohere_push(d_enc, 0, 1, 0, 0, 0, eps, self.cfg.enc_ff_scale), t32, 1, 1, true));

        push_mm(&mut local_pipes, &mut meta, &self.enc_bridge, self.i_enc_norm, self.i_enc_bridge_out)?;

        for l in 0..self.cfg.dec_layers {
            let dl = &self.dec_layers[l];
            push_mm(&mut local_pipes, &mut meta, &dl.cross_kv, self.i_enc_bridge_out, self.i_cross_kv_tmp)?;
            let p_ckv = push_p(&mut local_pipes, pipe_cohere_op(
                gpu, COHERE_OP_CROSS_KV_PREP, 128,
                &self.keep[self.i_cross_kv_tmp], &self.keep[dl.cross_k_norm],
                &self.keep[dl.cross_k_cache], &self.keep[dl.cross_v_cache], d, d, d,
            )?);
            meta.push((
                p_ckv,
                cohere_push(t32, self.cfg.dec_heads as u32, self.cfg.dec_head_dim as u32, 0, 0, 0, self.cfg.dec_rms_eps, 0.0),
                t32, self.cfg.dec_heads as u32, 1, true,
            ));
        }

        let items: Vec<Item> = meta
            .iter()
            .map(|(pi, pc, gx, gy, gz, bar)| Item::Dispatch3(&local_pipes[*pi], pc.as_slice(), *gx, *gy, *gz, *bar))
            .collect();
        let cmd = gpu.record_items(&items)?;
        Ok((cmd, local_pipes))
    }

    /// Transcribe a single <=35s 16 kHz mono PCM clip.
    pub fn transcribe_chunk(
        &mut self,
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        pnc: bool,
        max_tokens: usize,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / SAMPLE_RATE as f64;

        // 1. Mel spectrogram
        let t_mel = Instant::now();
        let (mel_data, mel_frames) = self.mel.extract(pcm);
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1e3;
        if mel_frames == 0 {
            return Ok((String::new(), Vec::new(), CohereTiming { audio_s, mel_ms, ..Default::default() }));
        }
        if mel_frames > MAX_MEL_FRAMES {
            bail!("mel_frames {mel_frames} exceeds MAX_MEL_FRAMES {MAX_MEL_FRAMES}");
        }
        let t_enc = self.cfg.subsampled_len(mel_frames);
        if t_enc > MAX_ENC_FRAMES {
            bail!("t_enc {t_enc} exceeds MAX_ENC_FRAMES {MAX_ENC_FRAMES}");
        }

        // 2. Encoder + cross-attention K/V precomputation
        let t_enc_start = Instant::now();
        gpu.write_buf(&self.keep[self.i_mel_in], bytemuck::cast_slice(&mel_data))?;
        let key = (mel_frames, t_enc);
        if !self.enc_cmds.contains_key(&key) {
            if self.enc_cmds.len() >= 8 {
                if let Some(old_k) = self.enc_cmds.keys().next().copied() {
                    self.enc_cmds.remove(&old_k);
                }
            }
            let entry = self.build_encoder_cmd(gpu, mel_frames, t_enc)?;
            self.enc_cmds.insert(key, entry);
        }
        let (enc_cmd, _) = self.enc_cmds.get(&key).unwrap();
        let _ = gpu.submit_recorded(enc_cmd)?;
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1e3;
        if std::env::var("COHERE_PROFILE").ok().as_deref() == Some("1") {
            self.profile_encoder_breakdown(gpu, mel_frames, t_enc)?;
        }

        // 3. Decoder prompt prefill (1 GPU submission for all 5 prefix tokens) + batched K=8 decode
        let t_dec_start = Instant::now();
        let prompt = self.tok.build_prompt(lang, mode, pnc)?;
        anyhow::ensure!(prompt.len() == PROMPT_LEN_FIXED, "expected {PROMPT_LEN_FIXED} prompt tokens, got {}", prompt.len());
        let max_gen = max_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt.len()));

        let mut p_arr = [0u32; 16];
        p_arr[..prompt.len()].copy_from_slice(&prompt);
        gpu.write_buf(&self.keep[self.i_prompt_buf], bytemuck::cast_slice(&p_arr))?;
        let st_init: [u32; 4] = [prompt[0], 0, t_enc as u32, 0];
        gpu.write_buf(&self.keep[self.i_state], bytemuck::cast_slice(&st_init))?;
        let _ = gpu.submit_recorded(&self.dec_prompt_cmd)?;

        // Prime state with the last prompt token at pos = prompt.len() - 1
        let st_gen: [u32; 4] = [prompt[PROMPT_LEN_FIXED - 1], (PROMPT_LEN_FIXED - 1) as u32, t_enc as u32, 0];
        gpu.write_buf(&self.keep[self.i_state], bytemuck::cast_slice(&st_gen))?;

        let mut out_ids = Vec::with_capacity(max_gen.min(128));
        let mut batch_toks = [0u32; DEC_BATCH_K];
        'gen_loop: while out_ids.len() < max_gen {
            let _ = gpu.submit_recorded(&self.dec_batch_cmd)?;
            gpu.read_buf(&self.keep[self.i_out_toks], bytemuck::cast_slice_mut(&mut batch_toks))?;
            for &next_tok in &batch_toks {
                if next_tok == self.cfg.eos_token_id || out_ids.len() >= max_gen {
                    break 'gen_loop;
                }
                out_ids.push(next_tok);
            }
        }
        let dec_ms = t_dec_start.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let text = self.tok.decode(&out_ids);

        Ok((
            text,
            out_ids.clone(),
            CohereTiming {
                audio_s,
                mel_ms,
                enc_ms,
                dec_ms,
                total_ms,
                enc_frames: t_enc,
                n_tokens: out_ids.len(),
            },
        ))
    }

    /// Transcribe arbitrary-length 16 kHz mono PCM (automatically chunks >30s audio at quiet boundaries).
    pub fn transcribe(
        &mut self,
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        pnc: bool,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        let chunks = split_audio_chunks(pcm);
        if chunks.len() == 1 {
            let (txt, _, timing) = self.transcribe_chunk(gpu, chunks[0], lang, mode, pnc, max_tokens)?;
            return Ok((txt, timing));
        }
        let mut texts = Vec::with_capacity(chunks.len());
        let mut total = CohereTiming { audio_s: pcm.len() as f64 / SAMPLE_RATE as f64, ..Default::default() };
        for ch in chunks {
            let (txt, _, tm) = self.transcribe_chunk(gpu, ch, lang, mode, pnc, max_tokens)?;
            if !txt.is_empty() {
                texts.push(txt);
            }
            total.mel_ms += tm.mel_ms;
            total.enc_ms += tm.enc_ms;
            total.dec_ms += tm.dec_ms;
            total.total_ms += tm.total_ms;
            total.enc_frames += tm.enc_frames;
            total.n_tokens += tm.n_tokens;
        }
        Ok((texts.join(" "), total))
    }

    #[allow(dead_code)]
    fn profile_encoder_breakdown(&self, gpu: &Gpu, mel_frames: usize, t_enc: usize) -> Result<()> {
        let fmt = self.enc_layers[0].ff1_gu.fmt;
        let bm = 64u32;
        let bn = if t_enc <= 32 { 32u32 } else { 64u32 };
        let d = &self.keep[self.i_dummy];
        let t32 = t_enc as u32;
        let d_enc = self.cfg.enc_dim as u32;
        let inter = self.cfg.enc_inter as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.enc_head_dim as u32;
        let el = &self.enc_layers[0];
        let n_l = self.cfg.enc_layers as f64;

        let time_op = |p: &Pipe, pc: &[u8], gx: u32, gy: u32| -> Result<f64> {
            let items = [Item::Dispatch3(p, pc, gx, gy, 1, false)];
            let cmd = gpu.record_items(&items)?;
            let _ = gpu.submit_recorded(&cmd)?;
            let t0 = Instant::now();
            for _ in 0..10 {
                let _ = gpu.submit_recorded(&cmd)?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / 10.0)
        };

        // 1. FF1 gate_up GEMM (x2 per layer for FF1+FF2)
        let p_gu = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.ff1_gu.ci], &self.keep[el.ff1_gu.pi], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_gu], d, d)?;
        let t_gu = time_op(&p_gu, bytemuck::bytes_of(&PcQ4Mm { m: el.ff1_gu.rows, n: t32, k: el.ff1_gu.k, split_k: 1, hc: 1 }), el.ff1_gu.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_dn = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.ff1_dn.ci], &self.keep[el.ff1_dn.pi], &self.keep[self.i_enc_act], &self.keep[self.i_enc_tmp], d, d)?;
        let t_dn = time_op(&p_dn, bytemuck::bytes_of(&PcQ4Mm { m: el.ff1_dn.rows, n: t32, k: el.ff1_dn.k, split_k: 1, hc: 1 }), el.ff1_dn.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_qkv = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.qkv.ci], &self.keep[el.qkv.pi], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_qkv], d, d)?;
        let t_qkv = time_op(&p_qkv, bytemuck::bytes_of(&PcQ4Mm { m: el.qkv.rows, n: t32, k: el.qkv.k, split_k: 1, hc: 1 }), el.qkv.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_op = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.o_proj.ci], &self.keep[el.o_proj.pi], &self.keep[self.i_enc_attn_o], &self.keep[self.i_enc_tmp], d, d)?;
        let t_op = time_op(&p_op, bytemuck::bytes_of(&PcQ4Mm { m: el.o_proj.rows, n: t32, k: el.o_proj.k, split_k: 1, hc: 1 }), el.o_proj.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_pw1 = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.pw1.ci], &self.keep[el.pw1.pi], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_qkv], d, d)?;
        let t_pw1 = time_op(&p_pw1, bytemuck::bytes_of(&PcQ4Mm { m: el.pw1.rows, n: t32, k: el.pw1.k, split_k: 1, hc: 1 }), el.pw1.rows.div_ceil(bm), t32.div_ceil(bn))?;

        let attn_d_max = if dh <= 96 { 96u32 } else { 160u32 };
        let p_att = pipe_cohere_op_spec(gpu, COHERE_OP_ENC_ATTN, attn_d_max, 128, &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], &self.keep[self.i_enc_attn_o], d, d, d)?;
        let t_att = time_op(&p_att, &cohere_push(t32, n_h, dh, 0, 0, 0, 1.0 / (dh as f32).sqrt(), 0.0), t32.div_ceil(32), n_h)?;
        let p_dw = pipe_cohere_op(gpu, COHERE_OP_CONV_GLU_DW_SILU, 256, &self.keep[self.i_enc_qkv], &self.keep[el.pw1_b], &self.keep[el.dw_w], &self.keep[el.dw_b], &self.keep[self.i_enc_attn_o], d, d)?;
        let t_dw = time_op(&p_dw, &cohere_push(t32, d_enc, 0, 0, 0, 0, 0.0, 0.0), d_enc, 1)?;
        let p_qr = pipe_cohere_op(gpu, COHERE_OP_ENC_QKV_NORM_ROPE, 256, &self.keep[self.i_enc_qkv], &self.keep[el.q_norm], &self.keep[el.k_norm], &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], &self.keep[self.i_enc_rope_cs])?;
        let t_qr = time_op(&p_qr, &cohere_push(t32, n_h, dh, 0, 0, 0, self.cfg.enc_rms_eps, self.cfg.enc_rope_theta), t32, n_h)?;
        let p_sg = pipe_cohere_op(gpu, COHERE_OP_SWIGLU_BIAS_F16, 256, &self.keep[self.i_enc_gu], &self.keep[el.ff1_gu_b], &self.keep[self.i_enc_act], d, d, d, d)?;
        let t_sg = time_op(&p_sg, &cohere_push(inter, 0, 0, 0, 0, 0, 0.0, 0.0), inter.div_ceil(256), t32)?;
        let p_rn = pipe_cohere_op(gpu, COHERE_OP_RMS_NORM_F16, 256, &self.keep[self.i_enc_h], &self.keep[el.norm_attn], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_tmp], &self.keep[el.ff1_dn_b], d, d)?;
        let t_rn = time_op(&p_rn, &cohere_push(d_enc, 0, 1, 0, 0, 0, self.cfg.enc_rms_eps, 0.5), t32, 1)?;

        let gemm_tot = n_l * (2.0 * (t_gu + t_dn) + t_qkv + 2.0 * t_op + t_pw1);
        let non_gemm = n_l * (t_att + t_dw + t_qr + 2.0 * t_sg + 4.0 * t_rn);
        eprintln!(
            "PROFILE (mel={mel_frames}, T={t_enc}, {n_l}L): GEMMs~{gemm_tot:.1}ms (gu={t_gu:.2} dn={t_dn:.2} qkv={t_qkv:.2} o={t_op:.2} pw1={t_pw1:.2}) | non-GEMM~{non_gemm:.1}ms (attn={t_att:.2} dw={t_dw:.2} rope={t_qr:.2} swiglu={t_sg:.2} rms={t_rn:.2})"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_gemv_quant_formats_match_cpu() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(_) => return Ok(()),
        };
        let rows = 64usize;
        let k = 3072usize;
        let mut w = vec![0.0f32; rows * k];
        let mut x = vec![0.0f32; k];
        for i in 0..w.len() {
            w[i] = (((i * 2654435761) >> 16) as i16 as f32) / 32768.0 * 0.25;
        }
        for i in 0..k {
            x[i] = (((i * 1103515245 + 12345) >> 16) as i16 as f32) / 32768.0 * 2.0;
        }
        let mut ref_y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut s = 0.0f32;
            for c in 0..k { s += w[r * k + c] * x[c]; }
            ref_y[r] = s;
        }

        let mut keep = Vec::new();
        let i_dummy = alloc_bytes(&mut keep, &gpu, 64)?;
        let i_x = upload_f32(&mut keep, &gpu, &x)?;
        let i_y = alloc_bytes(&mut keep, &gpu, (rows * 4) as u64)?;

        for (fmt, op, min_cos) in [
            (WeightFmt::Bf16, COHERE_OP_DEC_BF16_GEMV, 0.9999),
            (WeightFmt::F16,  COHERE_OP_DEC_F16_GEMV,  0.99999),
            (WeightFmt::Q5_0, COHERE_OP_DEC_Q5_0_GEMV, 0.998),
            (WeightFmt::Q4_1, COHERE_OP_DEC_Q4_1_GEMV, 0.990),
            (WeightFmt::Q4_0, COHERE_OP_DEC_Q4_GEMV,   0.990),
        ] {
            let dw = upload_dec_w(&mut keep, &gpu, i_dummy, &w, rows, k, fmt)?;
            let d = &keep[i_dummy];
            let (p, pc, gx) = if matches!(fmt, WeightFmt::F16 | WeightFmt::Bf16) {
                let p = pipe_cohere_op(&gpu, op, 256, &keep[dw.ci], &keep[i_x], &keep[i_y], d, d, d, d)?;
                (p, cohere_push(rows as u32, k as u32, 0, 0, 0, 0, 0.0, 0.0), (rows as u32).div_ceil(8))
            } else if matches!(fmt, WeightFmt::Q4_0 | WeightFmt::Q4_1) {
                let p = pipe_cohere_op(&gpu, op, 128, &keep[dw.ci], &keep[dw.pi], &keep[i_x], &keep[i_y], d, d, d)?;
                (p, cohere_push(rows as u32, (k / 32) as u32, 0, 0, 0, 0, 0.0, 0.0), (rows as u32).div_ceil(8))
            } else {
                let p = pipe_cohere_op(&gpu, op, 256, &keep[dw.ci], &keep[dw.pi], &keep[i_x], &keep[i_y], d, d, d)?;
                (p, cohere_push(rows as u32, (k / 32) as u32, 0, 0, 0, 0, 0.0, 0.0), (rows as u32).div_ceil(16))
            };
            let cmd = gpu.record_items(&[Item::Dispatch3(&p, &pc, gx, 1, 1, false)])?;
            let _ = gpu.submit_recorded(&cmd)?;
            let mut got = vec![0.0f32; rows];
            gpu.read_buf(&keep[i_y], bytemuck::cast_slice_mut(&mut got))?;
            let dot: f64 = got.iter().zip(&ref_y).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = ref_y.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb);
            eprintln!("  {fmt:?}: cos={cos:.6} got[0]={:.5} ref[0]={:.5}", got[0], ref_y[0]);
            assert!(cos >= min_cos, "{fmt:?} cosine {cos:.6} < {min_cos}");
        }
        Ok(())
    }
}
