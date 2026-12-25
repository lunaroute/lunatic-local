//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) single-GPU (`TP=1`) inference engine
//! for **NVIDIA Nemotron 3.5 ASR Streaming 0.6B** (`nemotron3_5_asr`: 24L FastConformer +
//! Transformer-XL Relative-Pos Sliding-Window Attention + 2L LSTM RNN-T + Batched Joint Head).

use anyhow::{bail, Result};
use half::f16;
use model::asr_cache::Cache;
use model::cohere_asr::{quantize_q4_1_rows, CohereTiming, WeightFmt};
use model::cohere_audio::{split_audio_chunks, MelFrontend, N_MELS, SAMPLE_RATE};
use model::nemotron_asr::{NemotronAsrConfig, NemotronAsrTokenizer};
use model::safetensors::Safetensors;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::cohere_asr::{
    alloc_buf, launch_asr_gemm, resolve_asr_device, upload_asr_mat, upload_asr_mat_cached,
    upload_bytes_buf, upload_f32_buf, upload_u16_buf, AsrMat,
};
use crate::params::AsrOpArgs;
use crate::runtime::{Context, DeviceBuffer, Graph, GraphExec, Kernels, LaunchConfig, Stream};

const MAX_MEL_FRAMES: usize = 3600;
const MAX_ENC_FRAMES: usize = 512;

fn concat_f32(st: &Safetensors, names: &[String]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for n in names {
        out.extend_from_slice(&st.read_f32(n)?);
    }
    Ok(out)
}

struct NemSubBufs {
    c0_w: usize,
    c0_b: usize,
    dw0_w: usize,
    dw0_b: usize,
    pw0_w: AsrMat,
    pw0_b: usize,
    dw1_w: usize,
    dw1_b: usize,
    pw1_w: AsrMat,
    pw1_b: usize,
    lin_w: AsrMat,
    lin_b: usize,
}

struct NemLayerBufs {
    norm_ff1_w: usize,
    norm_ff1_b: usize,
    ff1_l1: AsrMat,
    ff1_l2: AsrMat,

    norm_att_w: usize,
    norm_att_b: usize,
    qkv: AsrMat,
    rel_k: AsrMat,
    bias_u: usize,
    bias_v: usize,
    o_proj: AsrMat,

    norm_conv_w: usize,
    norm_conv_b: usize,
    pw1: AsrMat,
    dw_w: usize,
    conv_ln_w: usize,
    conv_ln_b: usize,
    pw2: AsrMat,

    norm_ff2_w: usize,
    norm_ff2_b: usize,
    ff2_l1: AsrMat,
    ff2_l2: AsrMat,

    norm_out_w: usize,
    norm_out_b: usize,
}

pub struct NemotronAsrCuda {
    pub cfg: NemotronAsrConfig,
    pub tok: NemotronAsrTokenizer,
    pub mel: MelFrontend,
    pub enc_fmt: WeightFmt,
    pub gpu_mem_bytes: u64,
    pub device_name: String,

    _ctx: Context,
    stream: Stream,
    kernels: Kernels,
    keep: Vec<DeviceBuffer>,
    sub: NemSubBufs,
    layers: Vec<NemLayerBufs>,

    // Prompt projector & encoder projector
    prompt_l1_h: AsrMat,
    prompt_l1_p_cols: Vec<f32>,
    prompt_l1_base_b: Vec<f32>,
    i_prompt_l1_eff_b: usize,
    prompt_l2: AsrMat,
    i_prompt_l2_b: usize,
    enc_proj: AsrMat,
    i_enc_proj_b: usize,

    // GPU 2-layer LSTM + Batched Joint head
    use_q4_dec: bool,
    i_dec_emb: usize,
    i_tok_state: usize,
    i_lstm_gates: usize,
    lstm_wb_c: Vec<usize>,
    lstm_wb_p: Vec<usize>,
    lstm_bias: Vec<usize>,
    i_lstm_h: Vec<usize>,
    i_lstm_c: Vec<usize>,
    i_dec_proj_w: usize,
    i_dec_proj_b: usize,
    i_joint_wc: usize,
    i_joint_wp: usize,
    i_joint_b: usize,
    i_joint_state: usize,
    i_joint_dec_u: usize,
    i_joint_logits: usize,
    i_joint_out_toks: usize,

    // Encoder scratch
    i_mel_in: usize,
    i_sub0: usize,
    i_sub1: usize,
    i_sub_dw: usize,
    i_sub_pw: usize,
    i_sub_flat: usize,
    i_enc_h: usize,
    i_enc_norm: usize,
    i_enc_ff: usize,
    i_enc_qkv: usize,
    i_enc_tmp: usize,
    i_pos_emb: usize,
    i_rel_k: usize,
    i_conv_dw: usize,
    i_enc_proj_out: usize,

    enc_graphs: HashMap<(usize, usize), GraphExec>,
    pred_and_joint_graph: Option<GraphExec>,
    joint_only_graph: Option<GraphExec>,
}

impl NemotronAsrCuda {
    pub fn load(dir: &Path, enc_fmt: WeightFmt, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = NemotronAsrConfig::from_dir(dir)?;
        let tok = NemotronAsrTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;
        let mel = MelFrontend::new(None, None);
        let variant = format!("nemotron-{enc_fmt:?}");
        let mut cache = Cache::open(dir, &st, &variant);

        let mut keep = Vec::new();
        let i_dummy = alloc_buf(&mut keep, &ctx, 64)?;

        // 1. Causal Subsampler (keep pointwise & linear projection in F16 for acoustic precision)
        let sub_in_dim = cfg.sub_channels * cfg.subsampled_len(cfg.num_mel_bins); // 256 * 17 = 4352
        let sub = NemSubBufs {
            c0_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.conv_in.weight")?)?,
            c0_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.conv_in.bias")?)?,
            dw0_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.layers.0.depthwise_conv.weight")?)?,
            dw0_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.layers.0.depthwise_conv.bias")?)?,
            pw0_w: upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("encoder.subsampling.layers.0.pointwise_conv.weight")?, 256, 256, WeightFmt::F16)?,
            pw0_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.layers.0.pointwise_conv.bias")?)?,
            dw1_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.layers.1.depthwise_conv.weight")?)?,
            dw1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.layers.1.depthwise_conv.bias")?)?,
            pw1_w: upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("encoder.subsampling.layers.1.pointwise_conv.weight")?, 256, 256, WeightFmt::F16)?,
            pw1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.layers.1.pointwise_conv.bias")?)?,
            lin_w: upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("encoder.subsampling.linear.weight")?, cfg.enc_dim, sub_in_dim, WeightFmt::F16)?,
            lin_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder.subsampling.linear.bias")?)?,
        };

        // 2. 24 FastConformer layers
        let mut layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("encoder.layers.{l}");
            layers.push(NemLayerBufs {
                norm_ff1_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_feed_forward1.weight"))?)?,
                norm_ff1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_feed_forward1.bias"))?)?,
                ff1_l1: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff1_1"), cfg.enc_inter, cfg.enc_dim, enc_fmt, || st.read_f32(&format!("{p}.feed_forward1.linear1.weight")))?,
                ff1_l2: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff1_2"), cfg.enc_dim, cfg.enc_inter, enc_fmt, || st.read_f32(&format!("{p}.feed_forward1.linear2.weight")))?,

                norm_att_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_self_att.weight"))?)?,
                norm_att_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_self_att.bias"))?)?,
                qkv: upload_asr_mat_cached(
                    &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.qkv"),
                    3 * cfg.enc_dim, cfg.enc_dim, enc_fmt,
                    || concat_f32(&st, &[
                        format!("{p}.self_attn.q_proj.weight"),
                        format!("{p}.self_attn.k_proj.weight"),
                        format!("{p}.self_attn.v_proj.weight"),
                    ]),
                )?,
                rel_k: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.rk"), cfg.enc_dim, cfg.enc_dim, enc_fmt, || st.read_f32(&format!("{p}.self_attn.relative_k_proj.weight")))?,
                bias_u: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.bias_u"))?)?,
                bias_v: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.bias_v"))?)?,
                o_proj: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.o"), cfg.enc_dim, cfg.enc_dim, enc_fmt, || st.read_f32(&format!("{p}.self_attn.o_proj.weight")))?,

                norm_conv_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_conv.weight"))?)?,
                norm_conv_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_conv.bias"))?)?,
                pw1: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.pw1"), 2 * cfg.enc_dim, cfg.enc_dim, enc_fmt, || st.read_f32(&format!("{p}.conv.pointwise_conv1.weight")))?,
                dw_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.conv.depthwise_conv.weight"))?)?,
                conv_ln_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.conv.norm.weight"))?)?,
                conv_ln_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.conv.norm.bias"))?)?,
                pw2: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.pw2"), cfg.enc_dim, cfg.enc_dim, enc_fmt, || st.read_f32(&format!("{p}.conv.pointwise_conv2.weight")))?,

                norm_ff2_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_feed_forward2.weight"))?)?,
                norm_ff2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_feed_forward2.bias"))?)?,
                ff2_l1: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff2_1"), cfg.enc_inter, cfg.enc_dim, enc_fmt, || st.read_f32(&format!("{p}.feed_forward2.linear1.weight")))?,
                ff2_l2: upload_asr_mat_cached(&mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.ff2_2"), cfg.enc_dim, cfg.enc_inter, enc_fmt, || st.read_f32(&format!("{p}.feed_forward2.linear2.weight")))?,

                norm_out_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_out.weight"))?)?,
                norm_out_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.norm_out.bias"))?)?,
            });
        }
        cache.finish();

        // 3. Prompt projector (split W [2048, 1152] into W_h [2048, 1024] + W_p [2048, 128])
        let pl1_all = st.read_f32("prompt_projector.linear_1.weight")?;
        let in_tot = cfg.enc_dim + cfg.num_prompts;
        let mut pl1_h = vec![0.0f32; cfg.prompt_inter * cfg.enc_dim];
        let mut prompt_l1_p_cols = vec![0.0f32; cfg.prompt_inter * cfg.num_prompts];
        for r in 0..cfg.prompt_inter {
            pl1_h[r * cfg.enc_dim..(r + 1) * cfg.enc_dim]
                .copy_from_slice(&pl1_all[r * in_tot..r * in_tot + cfg.enc_dim]);
            prompt_l1_p_cols[r * cfg.num_prompts..(r + 1) * cfg.num_prompts]
                .copy_from_slice(&pl1_all[r * in_tot + cfg.enc_dim..(r + 1) * in_tot]);
        }
        let prompt_l1_base_b = st.read_f32("prompt_projector.linear_1.bias")?;
        let prompt_l1_h = upload_asr_mat(&mut keep, &ctx, i_dummy, &pl1_h, cfg.prompt_inter, cfg.enc_dim, WeightFmt::F16)?;
        let i_prompt_l1_eff_b = upload_f32_buf(&mut keep, &ctx, &prompt_l1_base_b)?;
        let prompt_l2 = upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("prompt_projector.linear_2.weight")?, cfg.enc_dim, cfg.prompt_inter, WeightFmt::F16)?;
        let i_prompt_l2_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("prompt_projector.linear_2.bias")?)?;
        let enc_proj = upload_asr_mat(&mut keep, &ctx, i_dummy, &st.read_f32("encoder_projector.weight")?, cfg.dec_dim, cfg.enc_dim, WeightFmt::F16)?;
        let i_enc_proj_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("encoder_projector.bias")?)?;

        // 4. Encoder scratch + precomputed sliding-window relative pos_embed
        let t1_max = MAX_MEL_FRAMES / 2 + 1;
        let t2_max = t1_max / 2 + 1;
        let i_mel_in = alloc_buf(&mut keep, &ctx, MAX_MEL_FRAMES * N_MELS * 4)?;
        let sub0_bytes = (256 * t1_max * 65 * 2).max(MAX_ENC_FRAMES * cfg.enc_inter * 2);
        let sub1_bytes = (256 * t2_max * 33 * 2).max(MAX_ENC_FRAMES * 3 * cfg.enc_dim * 2);
        let i_sub0 = alloc_buf(&mut keep, &ctx, sub0_bytes)?;
        let i_sub1 = alloc_buf(&mut keep, &ctx, sub1_bytes)?;
        let i_sub_dw = alloc_buf(&mut keep, &ctx, t2_max * 33 * 256 * 2)?;
        let i_sub_pw = alloc_buf(&mut keep, &ctx, (t2_max * 33 * 256 * 2).max(MAX_ENC_FRAMES * cfg.enc_dim * 2))?;
        let i_sub_flat = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * sub_in_dim * 2)?;

        let i_enc_h = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 4)?;
        let i_enc_norm = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 2)?;
        let i_enc_ff = i_sub0;
        let i_enc_qkv = i_sub1;
        let i_enc_tmp = i_sub_pw;

        let csz = cfg.default_lookahead + 1;
        let lchunks = (cfg.sliding_window - 1) / csz;
        let rel_center = (lchunks + 1) * csz - 1;
        let pos_len = rel_center + csz;
        let d_enc = cfg.enc_dim;
        let half_d = d_enc / 2;
        let mut pos_f16 = vec![0u16; pos_len * d_enc];
        let inv_freqs: Vec<f64> = (0..half_d)
            .map(|i| 1.0 / (10_000.0f64).powf((2 * i) as f64 / d_enc as f64))
            .collect();
        for m in 0..pos_len {
            let p_id = (rel_center as isize - m as isize) as f64;
            let row = &mut pos_f16[m * d_enc..(m + 1) * d_enc];
            for i in 0..half_d {
                let ang = p_id * inv_freqs[i];
                row[2 * i] = f16::from_f32(ang.sin() as f32).to_bits();
                row[2 * i + 1] = f16::from_f32(ang.cos() as f32).to_bits();
            }
        }
        let i_pos_emb = upload_u16_buf(&mut keep, &ctx, &pos_f16)?;
        let i_rel_k = alloc_buf(&mut keep, &ctx, pos_len * cfg.enc_dim * 2)?;
        let i_conv_dw = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.enc_dim * 4)?;
        let i_enc_proj_out = alloc_buf(&mut keep, &ctx, MAX_ENC_FRAMES * cfg.dec_dim * 4)?;

        // 5. GPU 2-layer LSTM predictor + decoder_projector + Batched Joint head
        let use_q4_dec = !matches!(enc_fmt, WeightFmt::F16 | WeightFmt::Bf16);
        let emb_f32 = st.read_f32("decoder.embedding.weight")?;
        let emb_f16: Vec<u16> = emb_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_dec_emb = upload_u16_buf(&mut keep, &ctx, &emb_f16)?;
        let i_tok_state = alloc_buf(&mut keep, &ctx, 16)?;
        let i_lstm_gates = alloc_buf(&mut keep, &ctx, 4 * cfg.dec_dim * 4)?;
        let mut i_lstm_h = Vec::with_capacity(cfg.dec_layers);
        let mut i_lstm_c = Vec::with_capacity(cfg.dec_layers);
        let mut lstm_wb_c = Vec::with_capacity(cfg.dec_layers);
        let mut lstm_wb_p = Vec::with_capacity(cfg.dec_layers);
        let mut lstm_bias = Vec::with_capacity(cfg.dec_layers);
        let dd = cfg.dec_dim;
        for l in 0..cfg.dec_layers {
            let w_ih = st.read_f32(&format!("decoder.lstm.weight_ih_l{l}"))?;
            let w_hh = st.read_f32(&format!("decoder.lstm.weight_hh_l{l}"))?;
            let mut w_both_f32 = vec![0.0f32; 4 * dd * 2 * dd];
            for r in 0..4 * dd {
                w_both_f32[r * 2 * dd..r * 2 * dd + dd].copy_from_slice(&w_ih[r * dd..(r + 1) * dd]);
                w_both_f32[r * 2 * dd + dd..(r + 1) * 2 * dd].copy_from_slice(&w_hh[r * dd..(r + 1) * dd]);
            }
            if use_q4_dec {
                let (codes, params) = quantize_q4_1_rows(&w_both_f32, 4 * dd, 2 * dd);
                lstm_wb_c.push(upload_bytes_buf(&mut keep, &ctx, &codes)?);
                lstm_wb_p.push(upload_u16_buf(&mut keep, &ctx, &params)?);
            } else {
                let bits: Vec<u16> = w_both_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
                lstm_wb_c.push(upload_u16_buf(&mut keep, &ctx, &bits)?);
                lstm_wb_p.push(i_dummy);
            }
            let b_ih = st.read_f32(&format!("decoder.lstm.bias_ih_l{l}"))?;
            let b_hh = st.read_f32(&format!("decoder.lstm.bias_hh_l{l}"))?;
            let b_sum: Vec<f32> = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
            lstm_bias.push(upload_f32_buf(&mut keep, &ctx, &b_sum)?);
            i_lstm_h.push(alloc_buf(&mut keep, &ctx, dd * 4)?);
            i_lstm_c.push(alloc_buf(&mut keep, &ctx, dd * 4)?);
        }
        let dp_f32 = st.read_f32("decoder.decoder_projector.weight")?;
        let dp_f16: Vec<u16> = dp_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_dec_proj_w = upload_u16_buf(&mut keep, &ctx, &dp_f16)?;
        let i_dec_proj_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("decoder.decoder_projector.bias")?)?;

        let jw_f32 = st.read_f32("joint.head.weight")?;
        let (i_joint_wc, i_joint_wp) = if use_q4_dec {
            let (codes, params) = quantize_q4_1_rows(&jw_f32, cfg.vocab_size, dd);
            (upload_bytes_buf(&mut keep, &ctx, &codes)?, upload_u16_buf(&mut keep, &ctx, &params)?)
        } else {
            let jw_f16: Vec<u16> = jw_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            (upload_u16_buf(&mut keep, &ctx, &jw_f16)?, i_dummy)
        };
        let i_joint_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("joint.head.bias")?)?;
        let i_joint_state = alloc_buf(&mut keep, &ctx, 16)?;
        let i_joint_dec_u = alloc_buf(&mut keep, &ctx, dd * 4)?;
        let i_joint_logits = alloc_buf(&mut keep, &ctx, 8 * cfg.vocab_size * 4)?;
        let i_joint_out_toks = alloc_buf(&mut keep, &ctx, 32)?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        let mut engine = Self {
            cfg, tok, mel, enc_fmt, gpu_mem_bytes, device_name: device_name.clone(),
            _ctx: ctx, stream, kernels, keep, sub, layers,
            prompt_l1_h, prompt_l1_p_cols, prompt_l1_base_b, i_prompt_l1_eff_b,
            prompt_l2, i_prompt_l2_b, enc_proj, i_enc_proj_b,
            use_q4_dec, i_dec_emb, i_tok_state, i_lstm_gates, lstm_wb_c, lstm_wb_p, lstm_bias,
            i_lstm_h, i_lstm_c, i_dec_proj_w, i_dec_proj_b, i_joint_wc, i_joint_wp, i_joint_b,
            i_joint_state, i_joint_dec_u, i_joint_logits, i_joint_out_toks,
            i_mel_in, i_sub0, i_sub1, i_sub_dw, i_sub_pw, i_sub_flat, i_enc_h, i_enc_norm,
            i_enc_ff, i_enc_qkv, i_enc_tmp, i_pos_emb, i_rel_k, i_conv_dw, i_enc_proj_out,
            enc_graphs: HashMap::new(),
            pred_and_joint_graph: None,
            joint_only_graph: None,
        };
        engine.capture_decoder_graphs()?;
        eprintln!(
            "NemotronAsrCuda loaded ({device_name} {}, TP=1): {}L FastConformer (d={}) + {}L RNN-T (d={}) [{:?}] {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(), engine.cfg.enc_layers, engine.cfg.enc_dim, engine.cfg.dec_layers, engine.cfg.dec_dim,
            enc_fmt, gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(engine)
    }

    fn launch_joint_only(&self) -> Result<()> {
        let dd = self.cfg.dec_dim as u32;
        let v = self.cfg.vocab_size as u32;
        if self.use_q4_dec {
            let mut jh = AsrOpArgs {
                b0: self.keep[self.i_joint_wc].ptr(),
                b1: self.keep[self.i_joint_wp].ptr(),
                b2: self.keep[self.i_joint_b].ptr(),
                b3: self.keep[self.i_enc_proj_out].ptr(),
                b4: self.keep[self.i_joint_dec_u].ptr(),
                b5: self.keep[self.i_joint_logits].ptr(),
                b6: self.keep[self.i_joint_state].ptr(),
                a0: v, a1: dd,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_joint_head_q4_1", &LaunchConfig::new([v.div_ceil(32), 1, 1], [256, 1, 1], &self.stream), &mut jh)?; }
        } else {
            let mut jh = AsrOpArgs {
                b0: self.keep[self.i_joint_wc].ptr(),
                b1: self.keep[self.i_joint_b].ptr(),
                b2: self.keep[self.i_enc_proj_out].ptr(),
                b3: self.keep[self.i_joint_dec_u].ptr(),
                b4: self.keep[self.i_joint_logits].ptr(),
                b5: self.keep[self.i_joint_state].ptr(),
                a0: v, a1: dd,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_joint_head_f16", &LaunchConfig::new([v.div_ceil(8), 1, 1], [256, 1, 1], &self.stream), &mut jh)?; }
        }
        let mut ja = AsrOpArgs {
            b0: self.keep[self.i_joint_logits].ptr(),
            b1: self.keep[self.i_joint_out_toks].ptr(),
            b2: self.keep[self.i_joint_state].ptr(),
            a0: v,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_joint_argmax", &LaunchConfig::new([8, 1, 1], [256, 1, 1], &self.stream), &mut ja) }
    }

    fn launch_pred_and_joint(&self) -> Result<()> {
        let dd = self.cfg.dec_dim as u32;
        for l in 0..self.cfg.dec_layers {
            let inp_ptr = if l == 0 { self.keep[self.i_dec_emb].ptr() } else { self.keep[self.i_lstm_h[l - 1]].ptr() };
            if self.use_q4_dec {
                let mut lg = AsrOpArgs {
                    b0: self.keep[self.lstm_wb_c[l]].ptr(),
                    b1: self.keep[self.lstm_wb_p[l]].ptr(),
                    b2: self.keep[self.lstm_bias[l]].ptr(),
                    b3: inp_ptr,
                    b4: self.keep[self.i_lstm_h[l]].ptr(),
                    b5: self.keep[self.i_lstm_gates].ptr(),
                    b6: self.keep[self.i_tok_state].ptr(),
                    a0: dd, a1: 4 * dd, a2: u32::from(l == 0),
                    ..Default::default()
                };
                unsafe { self.kernels.launch("asr_nem_lstm_gates_q4_1", &LaunchConfig::new([(4 * dd).div_ceil(16), 1, 1], [256, 1, 1], &self.stream), &mut lg)?; }
            } else {
                let mut lg = AsrOpArgs {
                    b0: self.keep[self.lstm_wb_c[l]].ptr(),
                    b1: self.keep[self.lstm_bias[l]].ptr(),
                    b2: inp_ptr,
                    b3: self.keep[self.i_lstm_h[l]].ptr(),
                    b4: self.keep[self.i_lstm_gates].ptr(),
                    b5: self.keep[self.i_tok_state].ptr(),
                    a0: dd, a1: 4 * dd, a2: u32::from(l == 0),
                    ..Default::default()
                };
                unsafe { self.kernels.launch("asr_nem_lstm_gates_f16", &LaunchConfig::new([(4 * dd).div_ceil(8), 1, 1], [256, 1, 1], &self.stream), &mut lg)?; }
            }
            let mut lu = AsrOpArgs {
                b0: self.keep[self.i_lstm_gates].ptr(),
                b1: self.keep[self.i_lstm_h[l]].ptr(),
                b2: self.keep[self.i_lstm_c[l]].ptr(),
                a0: dd,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_lstm_update", &LaunchConfig::new([dd.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut lu)?; }
        }
        let mut dp = AsrOpArgs {
            b0: self.keep[self.i_dec_proj_w].ptr(),
            b1: self.keep[self.i_dec_proj_b].ptr(),
            b2: self.keep[*self.i_lstm_h.last().unwrap()].ptr(),
            b3: self.keep[self.i_joint_dec_u].ptr(),
            a0: dd,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_dec_proj_f16", &LaunchConfig::new([dd.div_ceil(8), 1, 1], [256, 1, 1], &self.stream), &mut dp)?; }
        self.launch_joint_only()
    }

    fn capture_decoder_graphs(&mut self) -> Result<()> {
        if std::env::var("ASR_NO_GRAPH").ok().as_deref() == Some("1") {
            return Ok(());
        }
        let cap1 = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_pred_and_joint()?;
        let g1 = cap1.end()?.instantiate(0)?;
        g1.upload(&self.stream)?;
        self.pred_and_joint_graph = Some(g1);

        let cap2 = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_joint_only()?;
        let g2 = cap2.end()?.instantiate(0)?;
        g2.upload(&self.stream)?;
        self.joint_only_graph = Some(g2);
        self.stream.synchronize()
    }

    fn launch_encoder(&self, mel_frames: usize, t_enc: usize) -> Result<()> {
        let t1 = mel_frames / 2 + 1;
        let t2 = t1 / 2 + 1;
        let t3 = t2 / 2 + 1;
        debug_assert_eq!(t3, t_enc);

        // 1. Causal Subsampler (F0=128 -> F1=65 -> F2=33 -> F3=17)
        let mut c0 = AsrOpArgs {
            b0: self.keep[self.i_mel_in].ptr(),
            b1: self.keep[self.sub.c0_w].ptr(),
            b2: self.keep[self.sub.c0_b].ptr(),
            b3: self.keep[self.i_sub0].ptr(),
            a0: mel_frames as u32, a1: 128, a2: t1 as u32, a3: 65,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_sub_conv0", &LaunchConfig::new([t1 as u32, 65, 1], [256, 1, 1], &self.stream), &mut c0)?; }

        let mut dw0 = AsrOpArgs {
            b0: self.keep[self.i_sub0].ptr(),
            b1: self.keep[self.sub.dw0_w].ptr(),
            b2: self.keep[self.sub.dw0_b].ptr(),
            b3: self.keep[self.i_sub_dw].ptr(),
            a0: t1 as u32, a1: 65, a2: t2 as u32, a3: 33,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_sub_dw", &LaunchConfig::new([t2 as u32, 33, 1], [256, 1, 1], &self.stream), &mut dw0)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.sub.pw0_w, self.i_sub_dw, self.i_sub_pw, t2 * 33)?;
        let mut bs0 = AsrOpArgs {
            b0: self.keep[self.i_sub_pw].ptr(),
            b1: self.keep[self.sub.pw0_b].ptr(),
            b2: self.keep[self.i_sub1].ptr(),
            a2: t2 as u32, a3: 33, a4: 0,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_sub_bias_relu", &LaunchConfig::new([t2 as u32, 33, 1], [256, 1, 1], &self.stream), &mut bs0)?; }

        let mut dw1 = AsrOpArgs {
            b0: self.keep[self.i_sub1].ptr(),
            b1: self.keep[self.sub.dw1_w].ptr(),
            b2: self.keep[self.sub.dw1_b].ptr(),
            b3: self.keep[self.i_sub_dw].ptr(),
            a0: t2 as u32, a1: 33, a2: t3 as u32, a3: 17,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_sub_dw", &LaunchConfig::new([t3 as u32, 17, 1], [256, 1, 1], &self.stream), &mut dw1)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.sub.pw1_w, self.i_sub_dw, self.i_sub_pw, t3 * 17)?;
        let mut bs1 = AsrOpArgs {
            b0: self.keep[self.i_sub_pw].ptr(),
            b1: self.keep[self.sub.pw1_b].ptr(),
            b2: self.keep[self.i_sub_flat].ptr(),
            a2: t3 as u32, a3: 17, a4: 1,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_sub_bias_relu", &LaunchConfig::new([t3 as u32, 17, 1], [256, 1, 1], &self.stream), &mut bs1)?; }

        let t32 = t_enc as u32;
        let d_enc = self.cfg.enc_dim as u32;
        let inter = self.cfg.enc_inter as u32;
        let n_h = self.cfg.enc_heads as u32;
        let csz = (self.cfg.default_lookahead + 1) as u32;
        let lchunks = ((self.cfg.sliding_window - 1) / (self.cfg.default_lookahead + 1)) as u32;
        let rel_center = (lchunks + 1) * csz - 1;
        let pos_len = (rel_center + csz) as usize;
        let attn_scale = 1.0f32 / (self.cfg.enc_head_dim as f32).sqrt();
        let ln_eps = 1e-5f32;

        // Subsampling linear
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.sub.lin_w, self.i_sub_flat, self.i_enc_tmp, t_enc)?;
        let in_scale = if self.cfg.scale_input { (self.cfg.enc_dim as f32).sqrt() } else { 1.0 };
        let mut sub_b = AsrOpArgs {
            b0: self.keep[self.i_enc_h].ptr(),
            b1: self.keep[self.i_enc_tmp].ptr(),
            b2: self.keep[self.sub.lin_b].ptr(),
            a0: d_enc, a2: 1, a3: 1, f0: in_scale,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_cohere_res_add_bias", &LaunchConfig::new([d_enc.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut sub_b)?; }

        // 2. 24 FastConformer layers
        for l in 0..self.cfg.enc_layers {
            let el = &self.layers[l];

            // FF1
            let mut n1 = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_ff1_w].ptr(),
                b2: self.keep[el.norm_ff1_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                a0: d_enc, a1: 0, a3: 0, f0: ln_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_layernorm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut n1)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff1_l1, self.i_enc_norm, self.i_enc_ff, t_enc)?;
            let mut si = AsrOpArgs { b0: self.keep[self.i_enc_ff].ptr(), a0: inter, ..Default::default() };
            unsafe { self.kernels.launch("asr_nem_silu_f16", &LaunchConfig::new([inter.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut si)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff1_l2, self.i_enc_ff, self.i_enc_tmp, t_enc)?;

            // Self-Attention (fuses FF1 0.5 residual)
            let mut na = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_att_w].ptr(),
                b2: self.keep[el.norm_att_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                b4: self.keep[self.i_enc_tmp].ptr(),
                a0: d_enc, a1: 1, a3: 0, f0: ln_eps, f1: 0.5,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_layernorm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut na)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.qkv, self.i_enc_norm, self.i_enc_qkv, t_enc)?;
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.rel_k, self.i_pos_emb, self.i_rel_k, pos_len)?;
            let mut ra = AsrOpArgs {
                b0: self.keep[self.i_enc_qkv].ptr(),
                b1: self.keep[self.i_rel_k].ptr(),
                b2: self.keep[el.bias_u].ptr(),
                b3: self.keep[el.bias_v].ptr(),
                b4: self.keep[self.i_enc_norm].ptr(),
                a0: t32, a1: n_h, a2: csz, a3: lchunks, a4: rel_center, f0: attn_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_rel_attn", &LaunchConfig::new([t32, n_h, 1], [128, 1, 1], &self.stream), &mut ra)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.o_proj, self.i_enc_norm, self.i_enc_tmp, t_enc)?;

            // Causal Conv Module (fuses Self-Attention residual)
            let mut nc = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_conv_w].ptr(),
                b2: self.keep[el.norm_conv_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                b4: self.keep[self.i_enc_tmp].ptr(),
                a0: d_enc, a1: 1, a3: 0, f0: ln_eps, f1: 1.0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_layernorm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut nc)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.pw1, self.i_enc_norm, self.i_enc_qkv, t_enc)?;
            let mut dw = AsrOpArgs {
                b0: self.keep[self.i_enc_qkv].ptr(),
                b1: self.keep[el.dw_w].ptr(),
                b2: self.keep[self.i_conv_dw].ptr(),
                a0: t32, a1: d_enc,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_conv_glu_causal", &LaunchConfig::new([d_enc, 1, 1], [256, 1, 1], &self.stream), &mut dw)?; }
            let mut cln = AsrOpArgs {
                b0: self.keep[self.i_conv_dw].ptr(),
                b1: self.keep[el.conv_ln_w].ptr(),
                b2: self.keep[el.conv_ln_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                a0: d_enc, f0: ln_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_ln_silu_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut cln)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.pw2, self.i_enc_norm, self.i_enc_tmp, t_enc)?;

            // FF2 (fuses Conv residual)
            let mut n2 = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_ff2_w].ptr(),
                b2: self.keep[el.norm_ff2_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                b4: self.keep[self.i_enc_tmp].ptr(),
                a0: d_enc, a1: 1, a3: 0, f0: ln_eps, f1: 1.0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_layernorm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut n2)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff2_l1, self.i_enc_norm, self.i_enc_ff, t_enc)?;
            let mut si2 = AsrOpArgs { b0: self.keep[self.i_enc_ff].ptr(), a0: inter, ..Default::default() };
            unsafe { self.kernels.launch("asr_nem_silu_f16", &LaunchConfig::new([inter.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut si2)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.ff2_l2, self.i_enc_ff, self.i_enc_tmp, t_enc)?;

            // Block norm_out (fuses FF2 0.5 residual)
            let is_last = l + 1 == self.cfg.enc_layers;
            let mut no = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.norm_out_w].ptr(),
                b2: self.keep[el.norm_out_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                b4: self.keep[self.i_enc_tmp].ptr(),
                a0: d_enc, a1: 1, a3: u32::from(!is_last), f0: ln_eps, f1: 0.5,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_nem_layernorm_f16", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut no)?; }
        }

        // 3. Prompt projector -> Encoder projector -> F32
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.prompt_l1_h, self.i_enc_norm, self.i_enc_ff, t_enc)?;
        let p_inter = self.cfg.prompt_inter as u32;
        let mut pl1 = AsrOpArgs {
            b0: self.keep[self.i_enc_ff].ptr(),
            b1: self.keep[self.i_prompt_l1_eff_b].ptr(),
            a0: p_inter, a1: 1,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_bias_relu_f16", &LaunchConfig::new([p_inter.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut pl1)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.prompt_l2, self.i_enc_ff, self.i_enc_norm, t_enc)?;
        let mut pl2 = AsrOpArgs {
            b0: self.keep[self.i_enc_norm].ptr(),
            b1: self.keep[self.i_prompt_l2_b].ptr(),
            a0: d_enc, a1: 0,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_bias_relu_f16", &LaunchConfig::new([d_enc.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut pl2)?; }

        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.enc_proj, self.i_enc_norm, self.i_enc_tmp, t_enc)?;
        let d_dec = self.cfg.dec_dim as u32;
        let mut ep = AsrOpArgs {
            b0: self.keep[self.i_enc_tmp].ptr(),
            b1: self.keep[self.i_enc_proj_b].ptr(),
            b2: self.keep[self.i_enc_proj_out].ptr(),
            a0: d_dec,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_nem_bias_f32", &LaunchConfig::new([d_dec.div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut ep) }
    }

    pub fn transcribe_chunk(&mut self, pcm: &[f32], lang: Option<&str>) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / SAMPLE_RATE as f64;

        let t_mel = Instant::now();
        let (mel_data, mel_frames) = self.mel.extract_raw(pcm);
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

        // 2. Upload mel + prompt_id effective bias, run encoder graph
        let t_enc_start = Instant::now();
        self.keep[self.i_mel_in].write(0, bytemuck::cast_slice(&mel_data))?;
        let prompt_id = self.cfg.resolve_prompt_id(lang).min(self.cfg.num_prompts - 1);
        let eff_b: Vec<f32> = (0..self.cfg.prompt_inter)
            .map(|r| self.prompt_l1_base_b[r] + self.prompt_l1_p_cols[r * self.cfg.num_prompts + prompt_id])
            .collect();
        self.keep[self.i_prompt_l1_eff_b].write(0, bytemuck::cast_slice(&eff_b))?;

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

        // 3. 100% GPU Fused LSTM + Batched-Blank-Scan RNN-T Greedy Decoding (CUDA Graphs!)
        let t_dec_start = Instant::now();
        for l in 0..self.cfg.dec_layers {
            self.keep[self.i_lstm_h[l]].zero()?;
            self.keep[self.i_lstm_c[l]].zero()?;
        }

        let mut out_ids = Vec::with_capacity(t_enc);
        let mut out_frames: Vec<(u32, usize)> = Vec::with_capacity(t_enc);
        let mut toks_buf = [0u32; 8];
        let mut t = 0usize;
        let mut syms_at_t = 0usize;
        let mut need_pred = true;
        let mut pred_tok = self.cfg.blank_token_id;

        while t < t_enc {
            let k_cnt = (t_enc - t).min(8);
            let st_j: [u32; 4] = [t as u32, k_cnt as u32, 0, 0];
            self.keep[self.i_joint_state].write(0, bytemuck::cast_slice(&st_j))?;
            if need_pred {
                let st_t: [u32; 4] = [pred_tok, 0, 0, 0];
                self.keep[self.i_tok_state].write(0, bytemuck::cast_slice(&st_t))?;
                if let Some(ref g) = self.pred_and_joint_graph {
                    g.launch(&self.stream)?;
                } else {
                    self.launch_pred_and_joint()?;
                }
                need_pred = false;
            } else if let Some(ref g) = self.joint_only_graph {
                g.launch(&self.stream)?;
            } else {
                self.launch_joint_only()?;
            }
            self.stream.synchronize()?;
            self.keep[self.i_joint_out_toks].read(0, bytemuck::cast_slice_mut(&mut toks_buf))?;

            for k in 0..k_cnt {
                let tok = toks_buf[k];
                if tok == self.cfg.blank_token_id {
                    t += 1;
                    syms_at_t = 0;
                } else {
                    out_ids.push(tok);
                    out_frames.push((tok, t));
                    pred_tok = tok;
                    need_pred = true;
                    syms_at_t += 1;
                    if syms_at_t >= self.cfg.max_symbols_per_step {
                        t += 1;
                        syms_at_t = 0;
                    }
                    break;
                }
            }
        }
        let dec_ms = t_dec_start.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let (text, words) = self.tok.decode_with_word_timestamps(&out_frames, 0.08, audio_s);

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
                timestamps_exact: true,
                ..Default::default()
            },
        ))
    }

    pub fn transcribe(&mut self, pcm: &[f32], lang: Option<&str>) -> Result<(String, CohereTiming)> {
        let chunks = split_audio_chunks(pcm);
        if chunks.len() == 1 {
            let (txt, _, tm) = self.transcribe_chunk(chunks[0], lang)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::with_capacity(chunks.len());
        let mut total = CohereTiming {
            audio_s: pcm.len() as f64 / SAMPLE_RATE as f64,
            timestamps_exact: true,
            ..Default::default()
        };
        let mut offset_s = 0.0f64;
        for ch in chunks {
            let (txt, _, tm) = self.transcribe_chunk(ch, lang)?;
            if !txt.is_empty() {
                texts.push(txt);
            }
            for mut w in tm.words {
                w.start = ((w.start + offset_s) * 1000.0).round() / 1000.0;
                w.end = ((w.end + offset_s) * 1000.0).round() / 1000.0;
                total.words.push(w);
            }
            offset_s += tm.audio_s;
            total.mel_ms += tm.mel_ms;
            total.enc_ms += tm.enc_ms;
            total.dec_ms += tm.dec_ms;
            total.total_ms += tm.total_ms;
            total.enc_frames += tm.enc_frames;
            total.n_tokens += tm.n_tokens;
        }
        Ok((texts.join(" "), total))
    }
}
