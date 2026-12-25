//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) single-GPU (`TP=1`) inference engine
//! for **Cohere Transcribe 2.0** (`cohere_asr_v2`, both Nano 0.45B and Full 2.15B).
//!
//! - Loads official HuggingFace `model.safetensors` directly with on-the-fly quantization
//!   (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, plus `<enc>:<dec>` mixes).
//! - Uses native double-buffered `cp.async.cg` `HMMA.16816.F32.F16` Tensor-Core GEMMs and
//!   register-only-softmax Tensor-Core FlashAttention-2 (`Dh=96` Nano, `Dh=160` Full) for the encoder.
//! - Captures the entire encoder (cached by `(mel_frames, t_enc)`), prompt prefill (`5` tokens),
//!   and batched `K=4` autoregressive decoder into native CUDA Graphs (`GraphExec`).

use anyhow::{bail, ensure, Result};
use half::{bf16, f16};
use model::asr_cache::Cache;
use model::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, CohereAsrConfig,
    CohereAsrTokenizer, CohereQuant, CohereTiming, WeightFmt,
};
use model::cohere_audio::{split_audio_chunks, MelFrontend, N_MELS, SAMPLE_RATE};
use model::safetensors::Safetensors;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::params::{AsrGemmArgs, AsrOpArgs};
use crate::runtime::{Context, Device, DeviceBuffer, Event, Graph, GraphExec, Kernels, LaunchConfig, Stream};

const MAX_MEL_FRAMES: usize = 3600; // >35s @ 100 Hz
const MAX_ENC_FRAMES: usize = 512;  // 35s @ 12.5 Hz = 438 <= 512
const MAX_DEC_TOKENS: usize = 512;
const DEC_BATCH_K: usize = 4;
const PROMPT_LEN_FIXED: usize = 6;

pub(crate) fn resolve_asr_device(explicit: Option<usize>) -> Result<Device> {
    let ord = explicit
        .or_else(|| std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()))
        .unwrap_or(0);
    Device::get(ord)
}

pub(crate) fn alloc_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, bytes: usize) -> Result<usize> {
    let b = DeviceBuffer::alloc(ctx, bytes.max(16).next_multiple_of(16))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

pub(crate) fn upload_bytes_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, data: &[u8]) -> Result<usize> {
    let i = alloc_buf(keep, ctx, data.len())?;
    if !data.is_empty() {
        keep[i].write(0, data)?;
    }
    Ok(i)
}

pub(crate) fn upload_f32_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, data: &[f32]) -> Result<usize> {
    upload_bytes_buf(keep, ctx, bytemuck::cast_slice(data))
}

pub(crate) fn upload_u16_buf(keep: &mut Vec<DeviceBuffer>, ctx: &Context, data: &[u16]) -> Result<usize> {
    upload_bytes_buf(keep, ctx, bytemuck::cast_slice(data))
}

pub(crate) struct AsrMat {
    pub ci: usize,
    pub pi: usize,
    pub fmt: WeightFmt,
    pub rows: i32,
    pub k: i32,
}

pub(crate) fn upload_asr_mat(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    i_dummy: usize,
    data_f32: &[f32],
    rows: usize,
    k: usize,
    fmt: WeightFmt,
) -> Result<AsrMat> {
    let (ci, pi) = match fmt {
        WeightFmt::Q4_0 => {
            let (codes, params) = quantize_q4_0_rows(data_f32, rows, k);
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::Q4_1 => {
            let (codes, params) = quantize_q4_1_rows(data_f32, rows, k);
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::Q5_0 => {
            let (codes, params) = quantize_q5_0_rows(data_f32, rows, k);
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::Q8_0 => {
            let (codes, params) = quantize_q8_0_rows(data_f32, rows, k);
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::F16 => {
            let bits: Vec<u16> = data_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            (upload_u16_buf(keep, ctx, &bits)?, i_dummy)
        }
        WeightFmt::Bf16 => {
            let bits: Vec<u16> = data_f32.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
            (upload_u16_buf(keep, ctx, &bits)?, i_dummy)
        }
    };
    Ok(AsrMat { ci, pi, fmt, rows: rows as i32, k: k as i32 })
}

pub(crate) fn asr_packed_sizes(fmt: WeightFmt, rows: usize, k: usize) -> (usize, usize) {
    let nb = k / 32;
    match fmt {
        WeightFmt::Q4_0 => (rows * (k / 2), rows * nb * 2),
        WeightFmt::Q4_1 => (rows * (k / 2), rows * nb * 4),
        WeightFmt::Q5_0 => (rows * (k / 2), rows * nb * 6),
        WeightFmt::Q8_0 => (rows * k, rows * nb * 2),
        WeightFmt::F16 | WeightFmt::Bf16 => (rows * k * 2, 0),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_asr_mat_cached(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    cache: &mut Cache,
    i_dummy: usize,
    key: &str,
    rows: usize,
    k: usize,
    fmt: WeightFmt,
    load_f32: impl FnOnce() -> Result<Vec<f32>>,
) -> Result<AsrMat> {
    let (ca, cb) = asr_packed_sizes(fmt, rows, k);
    if let Some((a, b)) = cache.get(key.as_bytes(), ca, cb) {
        let ci = upload_bytes_buf(keep, ctx, a)?;
        let pi = if b.is_empty() { i_dummy } else { upload_bytes_buf(keep, ctx, b)? };
        return Ok(AsrMat { ci, pi, fmt, rows: rows as i32, k: k as i32 });
    }
    let data = load_f32()?;
    let (ci, pi) = match fmt {
        WeightFmt::Q4_0 => {
            let (codes, params) = quantize_q4_0_rows(&data, rows, k);
            cache.put(key.as_bytes(), &codes, bytemuck::cast_slice(&params));
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::Q4_1 => {
            let (codes, params) = quantize_q4_1_rows(&data, rows, k);
            cache.put(key.as_bytes(), &codes, bytemuck::cast_slice(&params));
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::Q5_0 => {
            let (codes, params) = quantize_q5_0_rows(&data, rows, k);
            cache.put(key.as_bytes(), &codes, bytemuck::cast_slice(&params));
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::Q8_0 => {
            let (codes, params) = quantize_q8_0_rows(&data, rows, k);
            cache.put(key.as_bytes(), &codes, bytemuck::cast_slice(&params));
            (upload_bytes_buf(keep, ctx, &codes)?, upload_u16_buf(keep, ctx, &params)?)
        }
        WeightFmt::F16 => {
            let bits: Vec<u16> = data.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            cache.put(key.as_bytes(), bytemuck::cast_slice(&bits), &[]);
            (upload_u16_buf(keep, ctx, &bits)?, i_dummy)
        }
        WeightFmt::Bf16 => {
            let bits: Vec<u16> = data.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
            cache.put(key.as_bytes(), bytemuck::cast_slice(&bits), &[]);
            (upload_u16_buf(keep, ctx, &bits)?, i_dummy)
        }
    };
    Ok(AsrMat { ci, pi, fmt, rows: rows as i32, k: k as i32 })
}

pub(crate) fn launch_asr_gemm(
    kernels: &Kernels,
    stream: &Stream,
    keep: &[DeviceBuffer],
    w: &AsrMat,
    x_buf: usize,
    out_buf: usize,
    n_tok: usize,
) -> Result<()> {
    let m_tiles = (w.rows as usize).div_ceil(64);
    let n64_tiles = n_tok.div_ceil(64);
    let use_bn32 = n_tok <= 32
        || (m_tiles * n64_tiles < kernels.sm_count as usize)
        || (n_tok < 256 && n_tok % 64 != 0 && n_tok % 64 <= 32);
    let bn = if use_bn32 { 32usize } else { 64usize };
    let kname = match (w.fmt, use_bn32) {
        (WeightFmt::F16, true) => "asr_gemm_hmma_f16_bn32",
        (WeightFmt::F16, false) => "asr_gemm_hmma_f16_bn64",
        (WeightFmt::Bf16, true) => "asr_gemm_hmma_bf16_bn32",
        (WeightFmt::Bf16, false) => "asr_gemm_hmma_bf16_bn64",
        (WeightFmt::Q8_0, true) => "asr_gemm_hmma_q8_0_bn32",
        (WeightFmt::Q8_0, false) => "asr_gemm_hmma_q8_0_bn64",
        (WeightFmt::Q5_0, true) => "asr_gemm_hmma_q5_0_bn32",
        (WeightFmt::Q5_0, false) => "asr_gemm_hmma_q5_0_bn64",
        (WeightFmt::Q4_1, true) => "asr_gemm_hmma_q4_1_bn32",
        (WeightFmt::Q4_1, false) => "asr_gemm_hmma_q4_1_bn64",
        (WeightFmt::Q4_0, true) => "asr_gemm_hmma_q4_0_bn32",
        (WeightFmt::Q4_0, false) => "asr_gemm_hmma_q4_0_bn64",
    };
    let mut ga = AsrGemmArgs {
        w_codes: keep[w.ci].ptr(),
        w_params: keep[w.pi].ptr(),
        x_f16: keep[x_buf].ptr(),
        out_f16: keep[out_buf].ptr(),
        m_rows: w.rows,
        n_tok: n_tok as i32,
        k: w.k,
        _pad: 0,
    };
    let gx = m_tiles as u32;
    let gy = n_tok.div_ceil(bn) as u32;
    unsafe { kernels.launch(kname, &LaunchConfig::new([gx, gy, 1], [128, 1, 1], stream), &mut ga) }
}

fn concat_f32(st: &Safetensors, names: &[String]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for n in names {
        out.extend_from_slice(&st.read_f32(n)?);
    }
    Ok(out)
}

struct SubBufs {
    c0_w: usize,
    c0_b: usize,
    c2_w: usize,
    c2_b: usize,
    c3_w: AsrMat,
    c3_b: usize,
    c5_w: usize,
    c5_b: usize,
    c6_w: AsrMat,
    c6_b: usize,
    out_w: AsrMat,
    out_b: usize,
}

struct EncLayerBufs {
    norm_ff1: usize,
    ff1_gu: AsrMat,
    ff1_gu_b: usize,
    ff1_dn: AsrMat,
    ff1_dn_b: usize,

    norm_attn: usize,
    qkv: AsrMat,
    q_norm: usize,
    k_norm: usize,
    o_proj: AsrMat,
    o_bias: usize,

    norm_conv: usize,
    pw1: AsrMat,
    pw1_b: usize,
    dw_w: usize,
    dw_b: usize,
    pw2: AsrMat,
    pw2_b: usize,

    norm_ff2: usize,
    ff2_gu: AsrMat,
    ff2_gu_b: usize,
    ff2_dn: AsrMat,
    ff2_dn_b: usize,
}

struct DecLayerBufs {
    self_norm: usize,
    self_qkv: AsrMat,
    self_q_norm: usize,
    self_k_norm: usize,
    self_o: AsrMat,

    cross_norm: usize,
    cross_q: AsrMat,
    cross_q_norm: usize,
    cross_kv: AsrMat,
    cross_k_norm: usize,
    cross_o: AsrMat,

    ffn_norm: usize,
    ffn_gu: AsrMat,
    ffn_dn: AsrMat,

    self_k_cache: usize,
    self_v_cache: usize,
    cross_k_cache: usize,
    cross_v_cache: usize,
}

pub struct CohereAsrCuda {
    pub cfg: CohereAsrConfig,
    pub tok: CohereAsrTokenizer,
    pub mel: MelFrontend,
    pub quant: CohereQuant,
    pub gpu_mem_bytes: u64,
    pub device_name: String,

    _ctx: Context,
    stream: Stream,
    kernels: Kernels,
    keep: Vec<DeviceBuffer>,
    _i_dummy: usize,
    i_enc_rope_cs: usize,
    sub: SubBufs,
    enc_layers: Vec<EncLayerBufs>,
    i_enc_final_norm: usize,
    enc_bridge: AsrMat,
    dec_layers: Vec<DecLayerBufs>,
    i_dec_final_norm: usize,
    i_embed_f16: usize,
    lm_head: AsrMat,

    // Encoder scratch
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

    // Decoder scratch & state
    i_state: usize,
    i_prompt_buf: usize,
    i_out_toks: usize,
    i_dec_h: usize,
    i_dec_x: usize,
    i_dec_q8: usize, // packed `[q8_codes (q8_ds_off bytes), float2(d,sum) (ds bytes)]` for fused attn->q8!
    q8_ds_off: usize,
    i_dec_qkv: usize,
    i_dec_attn: usize,
    i_dec_sub: usize,
    i_dec_gu: usize,
    i_dec_mlp: usize,
    i_dec_logits: usize,
    i_cross_attn_w: usize,

    enc_graphs: HashMap<(usize, usize), GraphExec>,
    dec_prompt_graph: Option<GraphExec>,
    dec_batch_graph: Option<GraphExec>,
}

impl CohereAsrCuda {
    pub fn load(dir: &Path, quant: CohereQuant, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = CohereAsrConfig::from_dir(dir)?;
        ensure!(
            cfg.enc_head_dim == 96 || cfg.enc_head_dim == 160,
            "CohereAsrCuda expects enc_head_dim in {{96, 160}}, got {}",
            cfg.enc_head_dim
        );
        ensure!(
            cfg.dec_heads == 8 && cfg.dec_kv_heads == 4 && cfg.dec_head_dim == 128,
            "CohereAsrCuda expects dec 8Q/4KV Dh=128, got {}Q/{}KV Dh={}",
            cfg.dec_heads,
            cfg.dec_kv_heads,
            cfg.dec_head_dim
        );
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
        let variant = format!("cohere-{enc_mode:?}-{dec_mode:?}");
        let mut cache = Cache::open(dir, &st, &variant);
        let mut keep = Vec::new();
        let i_dummy = alloc_buf(&mut keep, &ctx, 64)?;

        // Precompute encoder RoPE [MAX_ENC_FRAMES, enc_head_dim / 2] float2(cos, sin)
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
        let i_enc_rope_cs = upload_f32_buf(&mut keep, &ctx, &rope_cs)?;

        // 1. Subsampler (keep pointwise & pre_encode.out in F16 for acoustic precision)
        let sub = SubBufs {
            c0_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.0.weight")?)?,
            c0_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.0.bias")?)?,
            c2_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.2.weight")?)?,
            c2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.2.bias")?)?,
            c3_w: upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("encoder.pre_encode.conv.3.weight")?, 256, 256, WeightFmt::F16)?,
            c3_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.3.bias")?)?,
            c5_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.5.weight")?)?,
            c5_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.5.bias")?)?,
            c6_w: upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("encoder.pre_encode.conv.6.weight")?, 256, 256, WeightFmt::F16)?,
            c6_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.conv.6.bias")?)?,
            out_w: upload_asr_mat(
                &mut keep,
                &ctx,
                i_dummy,
                &st.read_f32("encoder.pre_encode.out.weight")?,
                cfg.enc_dim,
                cfg.enc_sub_channels * (cfg.num_mel_bins / cfg.enc_sub_factor),
                WeightFmt::F16,
            )?,
            out_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.pre_encode.out.bias")?)?,
        };

        // 2. Encoder Conformer layers (24 Nano / 48 Full)
        let mut enc_layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("encoder.layers.{l}");
            // Fold BatchNorm1d (eps=1e-5) into depthwise_conv weight & bias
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

            let ff1_gu = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff1_gu"),
                2 * cfg.enc_inter, cfg.enc_dim, enc_mode,
                || concat_f32(&st, &[format!("{p}.feed_forward1.gate_proj.weight"), format!("{p}.feed_forward1.up_proj.weight")]),
            )?;
            let ff1_gu_b = upload_f32_buf(
                &mut keep, &ctx,
                &concat_f32(&st, &[format!("{p}.feed_forward1.gate_proj.bias"), format!("{p}.feed_forward1.up_proj.bias")])?,
            )?;
            let ff1_dn = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff1_dn"),
                cfg.enc_dim, cfg.enc_inter, enc_mode,
                || st.read_f32(&format!("{p}.feed_forward1.down_proj.weight")),
            )?;
            let ff1_dn_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.feed_forward1.down_proj.bias"))?)?;

            let qkv = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.qkv"),
                3 * cfg.enc_dim, cfg.enc_dim, enc_mode,
                || concat_f32(&st, &[
                    format!("{p}.self_attn.linear_q.weight"),
                    format!("{p}.self_attn.linear_k.weight"),
                    format!("{p}.self_attn.linear_v.weight"),
                ]),
            )?;
            let o_proj = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.o"),
                cfg.enc_dim, cfg.enc_dim, enc_mode,
                || st.read_f32(&format!("{p}.self_attn.linear_out.weight")),
            )?;
            let pw1 = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.pw1"),
                2 * cfg.enc_dim, cfg.enc_dim, enc_mode,
                || st.read_f32(&format!("{p}.conv.pointwise_conv1.weight")),
            )?;
            let pw2 = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.pw2"),
                cfg.enc_dim, cfg.enc_dim, enc_mode,
                || st.read_f32(&format!("{p}.conv.pointwise_conv2.weight")),
            )?;

            let ff2_gu = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff2_gu"),
                2 * cfg.enc_inter, cfg.enc_dim, enc_mode,
                || concat_f32(&st, &[format!("{p}.feed_forward2.gate_proj.weight"), format!("{p}.feed_forward2.up_proj.weight")]),
            )?;
            let ff2_gu_b = upload_f32_buf(
                &mut keep, &ctx,
                &concat_f32(&st, &[format!("{p}.feed_forward2.gate_proj.bias"), format!("{p}.feed_forward2.up_proj.bias")])?,
            )?;
            let ff2_dn = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff2_dn"),
                cfg.enc_dim, cfg.enc_inter, enc_mode,
                || st.read_f32(&format!("{p}.feed_forward2.down_proj.weight")),
            )?;
            let ff2_dn_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.feed_forward2.down_proj.bias"))?)?;

            enc_layers.push(EncLayerBufs {
                norm_ff1: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_feed_forward1.weight"))?)?,
                ff1_gu, ff1_gu_b, ff1_dn, ff1_dn_b,
                norm_attn: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_self_att.weight"))?)?,
                qkv,
                q_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.q_norm.weight"))?)?,
                k_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.k_norm.weight"))?)?,
                o_proj,
                o_bias: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.linear_out.bias"))?)?,
                norm_conv: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_conv.weight"))?)?,
                pw1,
                pw1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.conv.pointwise_conv1.bias"))?)?,
                dw_w: upload_f32_buf(&mut keep, &ctx, &dw_w_folded)?,
                dw_b: upload_f32_buf(&mut keep, &ctx, &dw_b_folded)?,
                pw2,
                pw2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.conv.pointwise_conv2.bias"))?)?,
                norm_ff2: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_feed_forward2.weight"))?)?,
                ff2_gu, ff2_gu_b, ff2_dn, ff2_dn_b,
            });
        }

        let i_enc_final_norm = upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.final_norm.weight")?)?;
        let enc_bridge = upload_asr_mat(
            &mut keep, &ctx, i_dummy,
            &st.read_f32("transf_decoder._decoder.encoder_bridge.weight")?,
            cfg.dec_dim, cfg.enc_dim, WeightFmt::F16,
        )?;

        // 3. Decoder layers (4 Nano / 8 Full)
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        let q_dim = cfg.dec_heads * cfg.dec_head_dim;
        let kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim;
        for l in 0..cfg.dec_layers {
            let p = format!("transf_decoder._decoder.layers.{l}");
            let self_qkv = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.sqkv"),
                q_dim + 2 * kv_dim, cfg.dec_dim, dec_mode,
                || concat_f32(&st, &[
                    format!("{p}.self_attention.q_proj.weight"),
                    format!("{p}.self_attention.k_proj.weight"),
                    format!("{p}.self_attention.v_proj.weight"),
                ]),
            )?;
            let self_o = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.so"),
                cfg.dec_dim, q_dim, dec_mode,
                || st.read_f32(&format!("{p}.self_attention.o_proj.weight")),
            )?;
            let cross_q = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.cq"),
                q_dim, cfg.dec_dim, dec_mode,
                || st.read_f32(&format!("{p}.cross_attention.q_proj.weight")),
            )?;
            let cross_kv = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.ckv"),
                2 * q_dim, cfg.dec_dim, WeightFmt::F16,
                || concat_f32(&st, &[
                    format!("{p}.cross_attention.k_proj.weight"),
                    format!("{p}.cross_attention.v_proj.weight"),
                ]),
            )?;
            let cross_o = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.co"),
                cfg.dec_dim, q_dim, dec_mode,
                || st.read_f32(&format!("{p}.cross_attention.o_proj.weight")),
            )?;
            let ffn_gu = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.gu"),
                2 * cfg.dec_inter, cfg.dec_dim, dec_mode,
                || concat_f32(&st, &[
                    format!("{p}.ffn.gate_proj.weight"),
                    format!("{p}.ffn.up_proj.weight"),
                ]),
            )?;
            let ffn_dn = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.dn"),
                cfg.dec_dim, cfg.dec_inter, dec_mode,
                || st.read_f32(&format!("{p}.ffn.down_proj.weight")),
            )?;

            let self_kv_bytes = cfg.dec_kv_heads * MAX_DEC_TOKENS * cfg.dec_head_dim * 2;
            let cross_kv_bytes = cfg.dec_heads * MAX_ENC_FRAMES * cfg.dec_head_dim * 2;
            dec_layers.push(DecLayerBufs {
                self_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_norm.weight"))?)?,
                self_qkv,
                self_q_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attention.q_norm.weight"))?)?,
                self_k_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attention.k_norm.weight"))?)?,
                self_o,
                cross_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.cross_norm.weight"))?)?,
                cross_q,
                cross_q_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.cross_attention.q_norm.weight"))?)?,
                cross_kv,
                cross_k_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.cross_attention.k_norm.weight"))?)?,
                cross_o,
                ffn_norm: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.ffn_norm.weight"))?)?,
                ffn_gu,
                ffn_dn,
                self_k_cache: alloc_buf(&mut keep, &ctx, self_kv_bytes)?,
                self_v_cache: alloc_buf(&mut keep, &ctx, self_kv_bytes)?,
                cross_k_cache: alloc_buf(&mut keep, &ctx, cross_kv_bytes)?,
                cross_v_cache: alloc_buf(&mut keep, &ctx, cross_kv_bytes)?,
            });
        }

        let i_dec_final_norm = upload_f32_buf(&mut keep, &ctx, &st.read_f32("transf_decoder._decoder.final_norm.weight")?)?;
        let emb_f16_w = upload_asr_mat_cached(
            &mut keep, &ctx, &mut cache, i_dummy, "dec.emb_f16", cfg.vocab_size, cfg.dec_dim, WeightFmt::F16,
            || st.read_f32("transf_decoder._decoder.embedding.token_embedding.weight"),
        )?;
        let i_embed_f16 = emb_f16_w.ci;
        let lm_head = if dec_mode == WeightFmt::F16 {
            emb_f16_w
        } else {
            upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, "dec.lm_head", cfg.vocab_size, cfg.dec_dim, dec_mode,
                || st.read_f32("transf_decoder._decoder.embedding.token_embedding.weight"),
            )?
        };
        cache.finish();

        // 4. Scratch buffers (F16 subsampler + lifetime aliasing)
        let t1_max = (MAX_MEL_FRAMES + 1) / 2;
        let t2_max = (t1_max + 1) / 2;
        let i_mel_in = alloc_buf(&mut keep, &ctx, MAX_MEL_FRAMES * N_MELS * 4)?;
        let sub0_bytes = (256 * t1_max * 64 * 2).max(MAX_ENC_FRAMES * 2 * cfg.enc_inter * 2);
        let sub1_bytes = (256 * t2_max * 32 * 2).max(MAX_ENC_FRAMES * 3 * cfg.enc_dim * 2);
        let i_sub0 = alloc_buf(&mut keep, &ctx, sub0_bytes)?;
        let i_sub1 = alloc_buf(&mut keep, &ctx, sub1_bytes)?;
        let i_sub_dw = alloc_buf(&mut keep, &ctx, (t2_max * 32 * 256 * 2).max(MAX_ENC_FRAMES * cfg.enc_inter * 2))?;
        let i_sub_pw = alloc_buf(&mut keep, &ctx, (t2_max * 32 * 256 * 2).max(MAX_ENC_FRAMES * cfg.enc_dim * 2))?;
        let i_sub_flat = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * 4096 * 2)?;

        let i_enc_h = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 4)?;
        let i_enc_norm = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 2)?;
        let i_enc_gu = i_sub0;
        let i_enc_qkv = i_sub1;
        let i_enc_act = i_sub_dw;
        let i_enc_tmp = i_sub_pw;
        let i_enc_q = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 2)?;
        let i_enc_k = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 2)?;
        let i_enc_v = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 2)?;
        let i_enc_attn_o = i_sub_flat;
        let i_enc_bridge_out = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.dec_dim * 2)?;
        let i_cross_kv_tmp = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * 2 * cfg.dec_dim * 2)?;

        // Pack decoder state [4] u32 + precomputed decoder RoPE [MAX_DEC_TOKENS, 64] float2
        let mut state_and_rope = vec![0.0f32; 4 + MAX_DEC_TOKENS * 64 * 2];
        for pos in 0..MAX_DEC_TOKENS {
            for i in 0..64 {
                let inv_freq = (cfg.dec_rope_theta as f64).powf(-(2.0 * i as f64) / 128.0);
                let ang = pos as f64 * inv_freq;
                state_and_rope[4 + (pos * 64 + i) * 2] = ang.cos() as f32;
                state_and_rope[4 + (pos * 64 + i) * 2 + 1] = ang.sin() as f32;
            }
        }
        let i_state = upload_f32_buf(&mut keep, &ctx, &state_and_rope)?;
        let i_prompt_buf = alloc_buf(&mut keep, &ctx, 64)?;
        let i_out_toks = alloc_buf(&mut keep, &ctx, DEC_BATCH_K * 4)?;
        let i_dec_h = alloc_buf(&mut keep, &ctx, cfg.dec_dim * 4)?;
        let i_dec_x = alloc_buf(&mut keep, &ctx, cfg.dec_dim * 4)?;
        let max_q8 = cfg.dec_inter.max(cfg.dec_dim);
        let q8_ds_off = max_q8.next_multiple_of(256);
        let i_dec_q8 = alloc_buf(&mut keep, &ctx, q8_ds_off + (max_q8 / 32) * 8)?;
        let i_dec_qkv = alloc_buf(&mut keep, &ctx, (q_dim + 2 * kv_dim) * 4)?;
        let i_dec_attn = alloc_buf(&mut keep, &ctx, q_dim * 4)?;
        let i_dec_sub = alloc_buf(&mut keep, &ctx, cfg.dec_dim * 4)?;
        let i_dec_gu = alloc_buf(&mut keep, &ctx, 2 * cfg.dec_inter * 4)?;
        let i_dec_mlp = alloc_buf(&mut keep, &ctx, cfg.dec_inter * 4)?;
        let i_dec_logits = alloc_buf(&mut keep, &ctx, cfg.vocab_size * 4)?;
        let i_cross_attn_w = alloc_buf(
            &mut keep,
            &ctx,
            MAX_DEC_TOKENS * cfg.dec_heads * MAX_ENC_FRAMES * 4,
        )?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        let mut engine = Self {
            cfg, tok, mel, quant, gpu_mem_bytes, device_name: device_name.clone(),
            _ctx: ctx, stream, kernels, keep, _i_dummy: i_dummy, i_enc_rope_cs, sub, enc_layers,
            i_enc_final_norm, enc_bridge, dec_layers, i_dec_final_norm, i_embed_f16, lm_head,
            i_mel_in, i_sub0, i_sub1, i_sub_dw, i_sub_pw, i_sub_flat, i_enc_h, i_enc_norm,
            i_enc_gu, i_enc_act, i_enc_tmp, i_enc_qkv, i_enc_q, i_enc_k, i_enc_v, i_enc_attn_o,
            i_enc_bridge_out, i_cross_kv_tmp,
            i_state, i_prompt_buf, i_out_toks, i_dec_h, i_dec_x, i_dec_q8, q8_ds_off,
            i_dec_qkv, i_dec_attn, i_dec_sub, i_dec_gu, i_dec_mlp, i_dec_logits, i_cross_attn_w,
            enc_graphs: HashMap::new(),
            dec_prompt_graph: None,
            dec_batch_graph: None,
        };
        engine.capture_decoder_graphs()?;
        eprintln!(
            "CohereAsrCuda loaded ({device_name} {}, TP=1): {}L enc (d={}) + {}L dec (d={}) [{:?}] {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(), engine.cfg.enc_layers, engine.cfg.enc_dim, engine.cfg.dec_layers, engine.cfg.dec_dim,
            quant, gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(engine)
    }

    #[inline]
    fn dec_sa_ptr(&self) -> u64 {
        self.keep[self.i_dec_q8].ptr() + self.q8_ds_off as u64
    }

    fn launch_dec_gemv(&self, w: &AsrMat, x_f32: usize, out_buf: usize) -> Result<()> {
        let gx = (w.rows as u32).div_ceil(8);
        let (kname, mut args) = match w.fmt {
            WeightFmt::F16 => (
                "asr_dec_gemv_f16",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[x_f32].ptr(),
                    b2: self.keep[out_buf].ptr(),
                    a0: w.rows as u32,
                    a1: w.k as u32,
                    ..Default::default()
                },
            ),
            WeightFmt::Bf16 => (
                "asr_dec_gemv_bf16",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[x_f32].ptr(),
                    b2: self.keep[out_buf].ptr(),
                    a0: w.rows as u32,
                    a1: w.k as u32,
                    ..Default::default()
                },
            ),
            WeightFmt::Q8_0 => (
                "asr_dec_gemv_q8_0",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[w.pi].ptr(),
                    b2: self.keep[self.i_dec_q8].ptr(),
                    b3: self.dec_sa_ptr(),
                    b4: self.keep[out_buf].ptr(),
                    a0: w.rows as u32,
                    a1: (w.k / 32) as u32,
                    ..Default::default()
                },
            ),
            WeightFmt::Q4_0 => (
                "asr_dec_gemv_q4_0",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[w.pi].ptr(),
                    b2: self.keep[self.i_dec_q8].ptr(),
                    b3: self.dec_sa_ptr(),
                    b4: self.keep[out_buf].ptr(),
                    a0: w.rows as u32,
                    a1: (w.k / 32) as u32,
                    ..Default::default()
                },
            ),
            WeightFmt::Q4_1 => (
                "asr_dec_gemv_q4_1",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[w.pi].ptr(),
                    b2: self.keep[self.i_dec_q8].ptr(),
                    b3: self.dec_sa_ptr(),
                    b4: self.keep[out_buf].ptr(),
                    a0: w.rows as u32,
                    a1: (w.k / 32) as u32,
                    ..Default::default()
                },
            ),
            WeightFmt::Q5_0 => (
                "asr_dec_gemv_q5_0",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[w.pi].ptr(),
                    b2: self.keep[self.i_dec_q8].ptr(),
                    b3: self.dec_sa_ptr(),
                    b4: self.keep[out_buf].ptr(),
                    a0: w.rows as u32,
                    a1: (w.k / 32) as u32,
                    ..Default::default()
                },
            ),
        };
        unsafe { self.kernels.launch(kname, &LaunchConfig::new([gx, 1, 1], [128, 1, 1], &self.stream), &mut args) }
    }

    fn launch_dec_layer_body(&self) -> Result<()> {
        let want_q8 = u32::from(matches!(
            self.quant.dec,
            WeightFmt::Q8_0 | WeightFmt::Q5_0 | WeightFmt::Q4_1 | WeightFmt::Q4_0
        ));
        let ds_off_u32 = if want_q8 != 0 { self.q8_ds_off as u32 } else { 0u32 };
        for l in 0..self.cfg.dec_layers {
            let dl = &self.dec_layers[l];
            let mut sn = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[dl.self_norm].ptr(),
                b2: self.keep[self.i_dec_x].ptr(),
                b3: self.keep[self.i_dec_q8].ptr(),
                b4: self.dec_sa_ptr(),
                b5: self.keep[self.i_dec_sub].ptr(),
                a0: self.cfg.dec_dim as u32,
                a1: u32::from(l > 0),
                a2: want_q8,
                f0: self.cfg.dec_rms_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_rms_norm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut sn)?; }
            self.launch_dec_gemv(&dl.self_qkv, self.i_dec_x, self.i_dec_qkv)?;

            let mut sa = AsrOpArgs {
                b0: self.keep[self.i_dec_qkv].ptr(),
                b1: self.keep[dl.self_q_norm].ptr(),
                b2: self.keep[dl.self_k_norm].ptr(),
                b3: self.keep[dl.self_k_cache].ptr(),
                b4: self.keep[dl.self_v_cache].ptr(),
                b5: self.keep[self.i_state].ptr(),
                b6: if want_q8 != 0 { self.keep[self.i_dec_q8].ptr() } else { self.keep[self.i_dec_attn].ptr() },
                a0: MAX_DEC_TOKENS as u32,
                a1: ds_off_u32,
                f0: self.cfg.dec_rms_eps,
                f1: self.cfg.dec_rope_theta,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_self_attn", &LaunchConfig::new([4, 1, 1], [256, 1, 1], &self.stream), &mut sa)?; }
            self.launch_dec_gemv(&dl.self_o, self.i_dec_attn, self.i_dec_sub)?;

            let mut cn = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[dl.cross_norm].ptr(),
                b2: self.keep[self.i_dec_x].ptr(),
                b3: self.keep[self.i_dec_q8].ptr(),
                b4: self.dec_sa_ptr(),
                b5: self.keep[self.i_dec_sub].ptr(),
                a0: self.cfg.dec_dim as u32,
                a1: 1,
                a2: want_q8,
                f0: self.cfg.dec_rms_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_rms_norm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut cn)?; }
            self.launch_dec_gemv(&dl.cross_q, self.i_dec_x, self.i_dec_qkv)?;

            let mut ca = AsrOpArgs {
                b0: self.keep[self.i_dec_qkv].ptr(),
                b1: self.keep[dl.cross_q_norm].ptr(),
                b2: self.keep[dl.cross_k_cache].ptr(),
                b3: self.keep[dl.cross_v_cache].ptr(),
                b4: self.keep[self.i_state].ptr(),
                b5: if want_q8 != 0 { self.keep[self.i_dec_q8].ptr() } else { self.keep[self.i_dec_attn].ptr() },
                b6: self.keep[self.i_cross_attn_w].ptr(),
                a0: MAX_ENC_FRAMES as u32,
                a1: ds_off_u32,
                a2: if l == 0 { 1 } else { 2 },
                f0: self.cfg.dec_rms_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_cross_attn", &LaunchConfig::new([self.cfg.dec_heads as u32, 1, 1], [512, 1, 1], &self.stream), &mut ca)?; }
            self.launch_dec_gemv(&dl.cross_o, self.i_dec_attn, self.i_dec_sub)?;

            let mut fn_ = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[dl.ffn_norm].ptr(),
                b2: self.keep[self.i_dec_x].ptr(),
                b3: self.keep[self.i_dec_q8].ptr(),
                b4: self.dec_sa_ptr(),
                b5: self.keep[self.i_dec_sub].ptr(),
                a0: self.cfg.dec_dim as u32,
                a1: 1,
                a2: want_q8,
                f0: self.cfg.dec_rms_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_rms_norm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut fn_)?; }
            self.launch_dec_gemv(&dl.ffn_gu, self.i_dec_x, self.i_dec_gu)?;

            let mut sg = AsrOpArgs {
                b0: self.keep[self.i_dec_gu].ptr(),
                b1: self.keep[self.i_dec_mlp].ptr(),
                b2: self.keep[self.i_dec_q8].ptr(),
                b3: self.dec_sa_ptr(),
                a0: self.cfg.dec_inter as u32,
                a1: want_q8,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "asr_cohere_dec_swiglu_q8",
                    &LaunchConfig::new([(self.cfg.dec_inter as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                    &mut sg,
                )?;
            }
            self.launch_dec_gemv(&dl.ffn_dn, self.i_dec_mlp, self.i_dec_sub)?;
        }
        Ok(())
    }

    fn launch_dec_prompt_prefill(&self) -> Result<()> {
        let emb_gx = (self.cfg.dec_dim as u32).div_ceil(256);
        for p_idx in 0..(PROMPT_LEN_FIXED - 1) {
            let mut ea = AsrOpArgs {
                b0: self.keep[self.i_embed_f16].ptr(),
                b1: self.keep[self.i_state].ptr(),
                b2: self.keep[self.i_dec_h].ptr(),
                b3: self.keep[self.i_prompt_buf].ptr(),
                a0: self.cfg.dec_dim as u32,
                a1: p_idx as u32,
                a2: 1,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_embed", &LaunchConfig::new([emb_gx, 1, 1], [256, 1, 1], &self.stream), &mut ea)?; }
            self.launch_dec_layer_body()?;
        }
        Ok(())
    }

    fn launch_dec_batch(&self) -> Result<()> {
        let emb_gx = (self.cfg.dec_dim as u32).div_ceil(256);
        let want_q8 = u32::from(matches!(
            self.quant.dec,
            WeightFmt::Q8_0 | WeightFmt::Q5_0 | WeightFmt::Q4_1 | WeightFmt::Q4_0
        ));
        for slot in 0..DEC_BATCH_K {
            let mut ea = AsrOpArgs {
                b0: self.keep[self.i_embed_f16].ptr(),
                b1: self.keep[self.i_state].ptr(),
                b2: self.keep[self.i_dec_h].ptr(),
                b3: self.keep[self.i_prompt_buf].ptr(),
                a0: self.cfg.dec_dim as u32,
                a1: 0,
                a2: 0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_embed", &LaunchConfig::new([emb_gx, 1, 1], [256, 1, 1], &self.stream), &mut ea)?; }
            self.launch_dec_layer_body()?;

            let mut fn_ = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[self.i_dec_final_norm].ptr(),
                b2: self.keep[self.i_dec_x].ptr(),
                b3: self.keep[self.i_dec_q8].ptr(),
                b4: self.dec_sa_ptr(),
                b5: self.keep[self.i_dec_sub].ptr(),
                a0: self.cfg.dec_dim as u32,
                a1: 1,
                a2: want_q8,
                f0: self.cfg.dec_rms_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_rms_norm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut fn_)?; }
            self.launch_dec_gemv(&self.lm_head, self.i_dec_x, self.i_dec_logits)?;

            let mut am = AsrOpArgs {
                b0: self.keep[self.i_dec_logits].ptr(),
                b1: self.keep[self.i_state].ptr(),
                b2: self.keep[self.i_out_toks].ptr(),
                a0: self.cfg.vocab_size as u32,
                a1: 1,
                a2: slot as u32,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_dec_argmax", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut am)?; }
        }
        Ok(())
    }

    fn capture_decoder_graphs(&mut self) -> Result<()> {
        if std::env::var("ASR_NO_GRAPH").ok().as_deref() == Some("1") {
            return Ok(());
        }
        let cap1 = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_dec_prompt_prefill()?;
        let g1 = cap1.end()?.instantiate(0)?;
        g1.upload(&self.stream)?;
        self.dec_prompt_graph = Some(g1);

        let cap2 = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_dec_batch()?;
        let g2 = cap2.end()?.instantiate(0)?;
        g2.upload(&self.stream)?;
        self.dec_batch_graph = Some(g2);
        self.stream.synchronize()
    }

    fn launch_encoder(&self, mel_frames: usize, t_enc: usize) -> Result<()> {
        let t1 = (mel_frames + 1) / 2;
        let t2 = (t1 + 1) / 2;
        let t3 = (t2 + 1) / 2;
        debug_assert_eq!(t3, t_enc);

        // 1. Subsampler
        let mut c0 = AsrOpArgs {
            b0: self.keep[self.i_mel_in].ptr(),
            b1: self.keep[self.sub.c0_w].ptr(),
            b2: self.keep[self.sub.c0_b].ptr(),
            b3: self.keep[self.i_sub0].ptr(),
            a0: mel_frames as u32, a1: 128, a2: t1 as u32, a3: 64,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_sub_conv0", &LaunchConfig::new([t1 as u32, 64, 1], [256, 1, 1], &self.stream), &mut c0)?; }

        let mut dw1 = AsrOpArgs {
            b0: self.keep[self.i_sub0].ptr(),
            b1: self.keep[self.sub.c2_w].ptr(),
            b2: self.keep[self.sub.c2_b].ptr(),
            b3: self.keep[self.i_sub_dw].ptr(),
            a0: t1 as u32, a1: 64, a2: t2 as u32, a3: 32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_sub_dw", &LaunchConfig::new([t2 as u32, 32, 1], [256, 1, 1], &self.stream), &mut dw1)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.sub.c3_w, self.i_sub_dw, self.i_sub_pw, t2 * 32)?;
        let mut bs1 = AsrOpArgs {
            b0: self.keep[self.i_sub_pw].ptr(),
            b1: self.keep[self.sub.c3_b].ptr(),
            b2: self.keep[self.i_sub1].ptr(),
            a2: t2 as u32, a3: 32, a4: 0,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_sub_bias_silu", &LaunchConfig::new([t2 as u32, 32, 1], [256, 1, 1], &self.stream), &mut bs1)?; }

        let mut dw2 = AsrOpArgs {
            b0: self.keep[self.i_sub1].ptr(),
            b1: self.keep[self.sub.c5_w].ptr(),
            b2: self.keep[self.sub.c5_b].ptr(),
            b3: self.keep[self.i_sub_dw].ptr(),
            a0: t2 as u32, a1: 32, a2: t3 as u32, a3: 16,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_sub_dw", &LaunchConfig::new([t3 as u32, 16, 1], [256, 1, 1], &self.stream), &mut dw2)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.sub.c6_w, self.i_sub_dw, self.i_sub_pw, t3 * 16)?;
        let mut bs2 = AsrOpArgs {
            b0: self.keep[self.i_sub_pw].ptr(),
            b1: self.keep[self.sub.c6_b].ptr(),
            b2: self.keep[self.i_sub_flat].ptr(),
            a2: t3 as u32, a3: 16, a4: 1,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_sub_bias_silu", &LaunchConfig::new([t3 as u32, 16, 1], [256, 1, 1], &self.stream), &mut bs2)?; }

        let t32 = t_enc as u32;
        let d_enc = self.cfg.enc_dim as u32;
        let inter = self.cfg.enc_inter as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.enc_head_dim as u32;
        let eps = self.cfg.enc_rms_eps;
        let attn_k = if dh == 96 { "asr_cohere_enc_attn_d96" } else { "asr_cohere_enc_attn_d160" };
        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        // pre_encode.out
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.sub.out_w, self.i_sub_flat, self.i_enc_tmp, t_enc)?;
        let mut sub_b = AsrOpArgs {
            b0: self.keep[self.i_enc_h].ptr(),
            b1: self.keep[self.i_enc_tmp].ptr(),
            b2: self.keep[self.sub.out_b].ptr(),
            a0: d_enc, a2: 1, a3: 1, f0: 1.0,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_res_add_bias", &LaunchConfig::new([d_enc.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut sub_b)?; }

        // 2. 24L / 48L Conformer layers
        for l in 0..self.cfg.enc_layers {
            let el = &self.enc_layers[l];
            let mut n1 = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_ff1].ptr(),
                b2: self.keep[self.i_enc_norm].ptr(),
                b3: if l > 0 { self.keep[self.i_enc_tmp].ptr() } else { 0 },
                b4: if l > 0 { self.keep[self.enc_layers[l - 1].ff2_dn_b].ptr() } else { 0 },
                a0: d_enc, a1: 0, a2: u32::from(l > 0), f0: eps,
                f1: if l > 0 { self.cfg.enc_ff_scale } else { 0.0 },
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_rms_norm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut n1)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff1_gu, self.i_enc_norm, self.i_enc_gu, t_enc)?;
            let mut sg1 = AsrOpArgs {
                b0: self.keep[self.i_enc_gu].ptr(),
                b1: self.keep[el.ff1_gu_b].ptr(),
                b2: self.keep[self.i_enc_act].ptr(),
                a0: inter,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_swiglu_bias_f16", &LaunchConfig::new([inter.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut sg1)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff1_dn, self.i_enc_act, self.i_enc_tmp, t_enc)?;

            // Self-Attention
            let mut na = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_attn].ptr(),
                b2: self.keep[self.i_enc_norm].ptr(),
                b3: self.keep[self.i_enc_tmp].ptr(),
                b4: self.keep[el.ff1_dn_b].ptr(),
                a0: d_enc, a1: 0, a2: 1, f0: eps, f1: self.cfg.enc_ff_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_rms_norm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut na)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.qkv, self.i_enc_norm, self.i_enc_qkv, t_enc)?;
            let mut qr = AsrOpArgs {
                b0: self.keep[self.i_enc_qkv].ptr(),
                b1: self.keep[el.q_norm].ptr(),
                b2: self.keep[el.k_norm].ptr(),
                b3: self.keep[self.i_enc_q].ptr(),
                b4: self.keep[self.i_enc_k].ptr(),
                b5: self.keep[self.i_enc_v].ptr(),
                b6: self.keep[self.i_enc_rope_cs].ptr(),
                a0: t32, a1: n_h, a2: dh, f0: eps, f1: self.cfg.enc_rope_theta,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_enc_qkv_norm_rope", &LaunchConfig::new([t32, n_h, 1], [256, 1, 1], &self.stream), &mut qr)?; }
            let mut att = AsrOpArgs {
                b0: self.keep[self.i_enc_q].ptr(),
                b1: self.keep[self.i_enc_k].ptr(),
                b2: self.keep[self.i_enc_v].ptr(),
                b3: self.keep[self.i_enc_attn_o].ptr(),
                a0: t32, a1: n_h, a2: dh, f0: attn_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch(attn_k, &LaunchConfig::new([t32.div_ceil(32), n_h, 1], [64, 1, 1], &self.stream), &mut att)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.o_proj, self.i_enc_attn_o, self.i_enc_tmp, t_enc)?;

            // Conv Module
            let mut nc = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_conv].ptr(),
                b2: self.keep[self.i_enc_norm].ptr(),
                b3: self.keep[self.i_enc_tmp].ptr(),
                b4: self.keep[el.o_bias].ptr(),
                a0: d_enc, a1: 0, a2: 1, f0: eps, f1: 1.0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_rms_norm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut nc)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.pw1, self.i_enc_norm, self.i_enc_qkv, t_enc)?;
            let mut dw = AsrOpArgs {
                b0: self.keep[self.i_enc_qkv].ptr(),
                b1: self.keep[el.pw1_b].ptr(),
                b2: self.keep[el.dw_w].ptr(),
                b3: self.keep[el.dw_b].ptr(),
                b4: self.keep[self.i_enc_attn_o].ptr(),
                a0: t32, a1: d_enc,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_conv_glu_dw_silu", &LaunchConfig::new([d_enc, 1, 1], [256, 1, 1], &self.stream), &mut dw)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.pw2, self.i_enc_attn_o, self.i_enc_tmp, t_enc)?;

            // FF2
            let mut n2 = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_ff2].ptr(),
                b2: self.keep[self.i_enc_norm].ptr(),
                b3: self.keep[self.i_enc_tmp].ptr(),
                b4: self.keep[el.pw2_b].ptr(),
                a0: d_enc, a1: 0, a2: 1, f0: eps, f1: 1.0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_rms_norm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut n2)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff2_gu, self.i_enc_norm, self.i_enc_gu, t_enc)?;
            let mut sg2 = AsrOpArgs {
                b0: self.keep[self.i_enc_gu].ptr(),
                b1: self.keep[el.ff2_gu_b].ptr(),
                b2: self.keep[self.i_enc_act].ptr(),
                a0: inter,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_swiglu_bias_f16", &LaunchConfig::new([inter.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut sg2)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff2_dn, self.i_enc_act, self.i_enc_tmp, t_enc)?;
        }

        // 3. Final RMSNorm -> encoder_bridge -> Cross-KV precomputation
        let last_enc = self.enc_layers.last().unwrap();
        let mut efn = AsrOpArgs {
            b0: self.keep[self.i_enc_h].ptr(),
            b1: self.keep[self.i_enc_final_norm].ptr(),
            b2: self.keep[self.i_enc_norm].ptr(),
            b3: self.keep[self.i_enc_tmp].ptr(),
            b4: self.keep[last_enc.ff2_dn_b].ptr(),
            a0: d_enc, a1: 0, a2: 1, f0: eps, f1: self.cfg.enc_ff_scale,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_rms_norm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut efn)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.enc_bridge, self.i_enc_norm, self.i_enc_bridge_out, t_enc)?;

        for l in 0..self.cfg.dec_layers {
            let dl = &self.dec_layers[l];
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &dl.cross_kv, self.i_enc_bridge_out, self.i_cross_kv_tmp, t_enc)?;
            let mut ckv = AsrOpArgs {
                b0: self.keep[self.i_cross_kv_tmp].ptr(),
                b1: self.keep[dl.cross_k_norm].ptr(),
                b2: self.keep[dl.cross_k_cache].ptr(),
                b3: self.keep[dl.cross_v_cache].ptr(),
                a0: t32, a1: self.cfg.dec_heads as u32, a2: self.cfg.dec_head_dim as u32,
                f0: self.cfg.dec_rms_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_cross_kv_prep", &LaunchConfig::new([t32, self.cfg.dec_heads as u32, 1], [128, 1, 1], &self.stream), &mut ckv)?; }
        }
        Ok(())
    }

    pub fn transcribe_chunk(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        pnc: bool,
        max_tokens: usize,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / SAMPLE_RATE as f64;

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

        // 2. Encoder + cross-attention KV precomputation (CUDA Graph cached per shape!)
        let t_enc_start = Instant::now();
        self.keep[self.i_mel_in].write(0, bytemuck::cast_slice(&mel_data))?;
        let use_graph = std::env::var("ASR_NO_GRAPH").ok().as_deref() != Some("1");
        if use_graph {
            let key = (mel_frames, t_enc);
            if !self.enc_graphs.contains_key(&key) {
                if self.enc_graphs.len() >= 8 {
                    if let Some(old_k) = self.enc_graphs.keys().next().copied() {
                        self.enc_graphs.remove(&old_k);
                    }
                }
                let cap = Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_encoder(mel_frames, t_enc)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.enc_graphs.insert(key, ge);
            }
            self.enc_graphs[&key].launch(&self.stream)?;
        } else {
            self.launch_encoder(mel_frames, t_enc)?;
        }
        self.stream.synchronize()?;
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1e3;
        if std::env::var("COHERE_PROFILE").ok().as_deref() == Some("1") {
            self.profile_encoder_breakdown(mel_frames, t_enc)?;
        }

        // 3. Decoder prompt prefill + batched K=4 decode
        let t_dec_start = Instant::now();
        let prompt = self.tok.build_prompt(lang, mode, pnc)?;
        ensure!(prompt.len() == PROMPT_LEN_FIXED, "expected {PROMPT_LEN_FIXED} prompt tokens, got {}", prompt.len());
        let max_gen = max_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt.len()));

        let mut p_arr = [0u32; 16];
        p_arr[..prompt.len()].copy_from_slice(&prompt);
        self.keep[self.i_prompt_buf].write(0, bytemuck::cast_slice(&p_arr))?;
        let st_init: [u32; 4] = [prompt[0], 0, t_enc as u32, 0];
        self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_init))?;
        if let Some(ref g) = self.dec_prompt_graph {
            g.launch(&self.stream)?;
        } else {
            self.launch_dec_prompt_prefill()?;
        }
        self.stream.synchronize()?;

        let st_gen: [u32; 4] = [prompt[PROMPT_LEN_FIXED - 1], (PROMPT_LEN_FIXED - 1) as u32, t_enc as u32, 0];
        self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_gen))?;

        let mut out_ids = Vec::with_capacity(max_gen.min(128));
        let mut batch_toks = [0u32; DEC_BATCH_K];
        'gen_loop: while out_ids.len() < max_gen {
            if let Some(ref g) = self.dec_batch_graph {
                g.launch(&self.stream)?;
            } else {
                self.launch_dec_batch()?;
            }
            self.stream.synchronize()?;
            self.keep[self.i_out_toks].read(0, bytemuck::cast_slice_mut(&mut batch_toks))?;
            for &next_tok in &batch_toks {
                if next_tok == self.cfg.eos_token_id || out_ids.len() >= max_gen {
                    break 'gen_loop;
                }
                out_ids.push(next_tok);
            }
        }
        let dec_ms = t_dec_start.elapsed().as_secs_f64() * 1e3;
        let text = self.tok.decode(&out_ids);

        // Extract frame-accurate word timestamps via cross-attention DTW.
        let words = if !out_ids.is_empty() && t_enc > 0 {
            let n_heads = self.cfg.dec_heads;
            let row_floats = n_heads * MAX_ENC_FRAMES;
            let start_row = PROMPT_LEN_FIXED - 1;
            let total_floats = out_ids.len() * row_floats;
            let mut attn_w = vec![0.0f32; total_floats];
            let byte_off = start_row * row_floats * 4;
            if self.keep[self.i_cross_attn_w]
                .read(byte_off, bytemuck::cast_slice_mut(&mut attn_w))
                .is_ok()
            {
                model::cohere_asr::align_word_timestamps_dtw(
                    &self.tok,
                    &out_ids,
                    &attn_w,
                    n_heads,
                    t_enc,
                    MAX_ENC_FRAMES,
                    0.0,
                    audio_s,
                )
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let timestamps_exact = !words.is_empty();
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;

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
                words,
                timestamps_exact,
                ..Default::default()
            },
        ))
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        pnc: bool,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        let chunks = split_audio_chunks(pcm);
        if chunks.len() == 1 {
            let (txt, _, tm) = self.transcribe_chunk(chunks[0], lang, mode, pnc, max_tokens)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::with_capacity(chunks.len());
        let mut total = CohereTiming {
            audio_s: pcm.len() as f64 / SAMPLE_RATE as f64,
            timestamps_exact: true,
            ..Default::default()
        };
        let mut offset_samples = 0usize;
        for ch in chunks {
            let offset_s = offset_samples as f64 / SAMPLE_RATE as f64;
            let (txt, _, tm) = self.transcribe_chunk(ch, lang, mode, pnc, max_tokens)?;
            let has_text = !txt.is_empty();
            if has_text {
                texts.push(txt);
            }
            for mut w in tm.words {
                w.start = ((w.start + offset_s) * 100.0).round() / 100.0;
                w.end = ((w.end + offset_s) * 100.0).round() / 100.0;
                total.words.push(w);
            }
            if !tm.timestamps_exact && has_text {
                total.timestamps_exact = false;
            }
            total.mel_ms += tm.mel_ms;
            total.enc_ms += tm.enc_ms;
            total.dec_ms += tm.dec_ms;
            total.total_ms += tm.total_ms;
            total.enc_frames += tm.enc_frames;
            total.n_tokens += tm.n_tokens;
            offset_samples += ch.len();
        }
        Ok((texts.join(" "), total))
    }

    fn profile_encoder_breakdown(&self, mel_frames: usize, t_enc: usize) -> Result<()> {
        let el = &self.enc_layers[0];
        let t32 = t_enc as u32;
        let d_enc = self.cfg.enc_dim as u32;
        let inter = self.cfg.enc_inter as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.enc_head_dim as u32;
        let attn_k = if dh == 96 { "asr_cohere_enc_attn_d96" } else { "asr_cohere_enc_attn_d160" };
        let ev0 = Event::new_timed(&self._ctx)?;
        let ev1 = Event::new_timed(&self._ctx)?;
        let time_fn = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            f()?;
            self.stream.synchronize()?;
            ev0.record(&self.stream)?;
            for _ in 0..10 {
                f()?;
            }
            ev1.record(&self.stream)?;
            ev1.synchronize()?;
            Ok(ev1.elapsed_ms(&ev0)? as f64 / 10.0)
        };
        let t_gu = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff1_gu, self.i_enc_norm, self.i_enc_gu, t_enc))?;
        let t_dn = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff1_dn, self.i_enc_act, self.i_enc_tmp, t_enc))?;
        let t_qkv = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.qkv, self.i_enc_norm, self.i_enc_qkv, t_enc))?;
        let t_op = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.o_proj, self.i_enc_attn_o, self.i_enc_tmp, t_enc))?;
        let t_pw1 = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.pw1, self.i_enc_norm, self.i_enc_qkv, t_enc))?;
        let t_att = time_fn(&|| {
            let mut att = AsrOpArgs {
                b0: self.keep[self.i_enc_q].ptr(), b1: self.keep[self.i_enc_k].ptr(),
                b2: self.keep[self.i_enc_v].ptr(), b3: self.keep[self.i_enc_attn_o].ptr(),
                a0: t32, a1: n_h, a2: dh, f0: 1.0 / (dh as f32).sqrt(), ..Default::default()
            };
            unsafe { self.kernels.launch(attn_k, &LaunchConfig::new([t32.div_ceil(32), n_h, 1], [64, 1, 1], &self.stream), &mut att) }
        })?;
        let t_dw = time_fn(&|| {
            let mut dw = AsrOpArgs {
                b0: self.keep[self.i_enc_qkv].ptr(), b1: self.keep[el.pw1_b].ptr(),
                b2: self.keep[el.dw_w].ptr(), b3: self.keep[el.dw_b].ptr(), b4: self.keep[self.i_enc_attn_o].ptr(),
                a0: t32, a1: d_enc, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_conv_glu_dw_silu", &LaunchConfig::new([d_enc, 1, 1], [256, 1, 1], &self.stream), &mut dw) }
        })?;
        let t_qr = time_fn(&|| {
            let mut qr = AsrOpArgs {
                b0: self.keep[self.i_enc_qkv].ptr(), b1: self.keep[el.q_norm].ptr(), b2: self.keep[el.k_norm].ptr(),
                b3: self.keep[self.i_enc_q].ptr(), b4: self.keep[self.i_enc_k].ptr(), b5: self.keep[self.i_enc_v].ptr(),
                b6: self.keep[self.i_enc_rope_cs].ptr(), a0: t32, a1: n_h, a2: dh, f0: self.cfg.enc_rms_eps, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_enc_qkv_norm_rope", &LaunchConfig::new([t32, n_h, 1], [256, 1, 1], &self.stream), &mut qr) }
        })?;
        let t_sg = time_fn(&|| {
            let mut sg = AsrOpArgs {
                b0: self.keep[self.i_enc_gu].ptr(), b1: self.keep[el.ff1_gu_b].ptr(), b2: self.keep[self.i_enc_act].ptr(),
                a0: inter, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_swiglu_bias_f16", &LaunchConfig::new([inter.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut sg) }
        })?;
        let t_rn = time_fn(&|| {
            let mut rn = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(), b1: self.keep[el.norm_attn].ptr(), b2: self.keep[self.i_enc_norm].ptr(),
                b3: self.keep[self.i_enc_tmp].ptr(), b4: self.keep[el.ff1_dn_b].ptr(),
                a0: d_enc, a1: 0, a2: 1, f0: self.cfg.enc_rms_eps, f1: 0.5, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_cohere_rms_norm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut rn) }
        })?;
        let n_l = self.cfg.enc_layers as f64;
        let gemm_tot = n_l * (2.0 * (t_gu + t_dn) + t_qkv + 2.0 * t_op + t_pw1);
        let non_gemm = n_l * (t_att + t_dw + t_qr + 2.0 * t_sg + 4.0 * t_rn);
        eprintln!(
            "CUDA PROFILE (mel={mel_frames}, T={t_enc}, {n_l}L): GEMMs~{gemm_tot:.2}ms (gu={t_gu:.3} dn={t_dn:.3} qkv={t_qkv:.3} o={t_op:.3} pw1={t_pw1:.3}) | non-GEMM~{non_gemm:.2}ms (attn={t_att:.3} dw={t_dw:.3} rope={t_qr:.3} swiglu={t_sg:.3} rms={t_rn:.3})"
        );
        Ok(())
    }
}
