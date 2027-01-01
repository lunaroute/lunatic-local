//! Vulkan / Metal inference engine for NVIDIA Nemotron 3.5 ASR Streaming 0.6B
//! (`nemotron3_5_asr`: 24L FastConformer + Relative-Pos Sliding-Window Attention + 2L LSTM RNN-T).

use anyhow::{bail, Result};
use half::f16;
use std::borrow::Cow;
use kernels::nemotron_asr::*;
use kernels::qwen4::{pipe_q4_mm_acc, PcQ4Mm, Q4_MM_F16};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

use crate::asr_cache::Cache;
use crate::cohere_asr_gpu::{CohereTiming, EncW as NemW, WeightFmt};
use crate::cohere_audio::{split_audio_chunks, MelFrontend, N_MELS, SAMPLE_RATE};
use crate::nemotron_asr::{NemotronAsrConfig, NemotronAsrTokenizer};
use crate::safetensors::Safetensors;

const MAX_MEL_FRAMES: usize = 3600;
const MAX_ENC_FRAMES: usize = 512;

struct NemSubBufs {
    c0_w: usize,
    c0_b: usize,
    dw0_w: usize,
    dw0_b: usize,
    pw0_w: NemW,
    pw0_b: usize,
    dw1_w: usize,
    dw1_b: usize,
    pw1_w: NemW,
    pw1_b: usize,
    lin_w: NemW,
    lin_b: usize,
}

struct NemLayerBufs {
    norm_ff1_w: usize,
    norm_ff1_b: usize,
    ff1_l1: NemW,
    ff1_l2: NemW,

    norm_att_w: usize,
    norm_att_b: usize,
    qkv: NemW,
    rel_k: NemW,
    bias_u: usize,
    bias_v: usize,
    o_proj: NemW,

    norm_conv_w: usize,
    norm_conv_b: usize,
    pw1: NemW,
    dw_w: usize,
    conv_ln_w: usize,
    conv_ln_b: usize,
    pw2: NemW,

    norm_ff2_w: usize,
    norm_ff2_b: usize,
    ff2_l1: NemW,
    ff2_l2: NemW,

    norm_out_w: usize,
    norm_out_b: usize,
}

pub struct NemotronAsrGpu {
    pub cfg: NemotronAsrConfig,
    pub tok: NemotronAsrTokenizer,
    pub mel: MelFrontend,
    pub enc_fmt: WeightFmt,
    pub gpu_mem_bytes: u64,
    keep: Vec<Buf>,
    i_dummy: usize,
    sub: NemSubBufs,
    layers: Vec<NemLayerBufs>,

    // Prompt projector & encoder projector
    prompt_l1_h: NemW,         // [2048, 1024]
    prompt_l1_p_cols: Vec<f32>, // [2048, 128] on CPU for instant prompt_id bias fold
    prompt_l1_base_b: Vec<f32>, // [2048]
    i_prompt_l1_eff_b: usize,   // [2048] GPU buffer updated per prompt_id
    prompt_l2: NemW,           // [1024, 2048]
    i_prompt_l2_b: usize,
    enc_proj: NemW,            // [640, 1024]
    i_enc_proj_b: usize,

    // GPU 2-layer LSTM predictor + Batched Joint head (1 fused submission per emitted token!)
    i_tok_state: usize,      // [4] u32: [tok_id, 0, 0, 0]
    i_lstm_h: Vec<usize>,    // per layer [640] F32
    i_lstm_c: Vec<usize>,    // per layer [640] F32
    i_joint_state: usize,    // [4] u32: [t0, K, 0, 0]
    i_joint_out_toks: usize, // [8] u32
    _dec_pipes: Vec<Pipe>,
    pred_and_joint_cmd: RecordedCmd, // LSTM(2L) + proj + Joint(K=1..8) + Argmax in 1 GPU submission!
    joint_only_cmd: RecordedCmd,     // Joint(K=1..8) + Argmax when all K frames were blank!

    // Encoder scratch buffers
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

    enc_cmds: HashMap<(usize, usize), (RecordedCmd, Vec<Pipe>)>,
    // Metal buffers borrow this mapping; it must be dropped last.
    #[cfg(target_os = "macos")]
    _packed_weights: Option<memmap2::Mmap>,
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

impl NemotronAsrGpu {
    pub fn load(gpu: &Gpu, dir: &Path, enc_fmt: WeightFmt) -> Result<Self> {
        let t0 = Instant::now();
        #[cfg(not(target_os = "macos"))]
        crate::cohere_asr_gpu::check_asr_device(gpu)?;
        let cfg = NemotronAsrConfig::from_dir(dir)?;
        anyhow::ensure!(
            (cfg.enc_dim, cfg.enc_heads, cfg.enc_head_dim) == (1024, 8, 128)
                && cfg.enc_conv_kernel == 9 && cfg.sub_channels == 256 && cfg.sub_factor == 8
                && cfg.num_mel_bins == N_MELS && cfg.dec_dim == 640 && cfg.dec_layers == 2,
            "unsupported Nemotron ASR dimensions (expected 3.5 ASR Streaming 0.6B)"
        );
        let tok = NemotronAsrTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;
        let mut cache = Cache::open_gpu(dir, &st, &format!("nemotron-{enc_fmt:?}"));
        let mel = MelFrontend::new(None, None);

        let mut keep = Vec::new();
        let i_dummy = alloc_bytes(&mut keep, gpu, 64)?;

        // 1. Subsampler (keep pointwise & linear projection in F16 for acoustic precision)
        let sub_in_dim = cfg.sub_channels * cfg.subsampled_len(cfg.num_mel_bins); // 256 * 17 = 4352
        let sub = NemSubBufs {
            c0_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.conv_in.weight")?)?,
            c0_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.conv_in.bias")?)?,
            dw0_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.layers.0.depthwise_conv.weight")?)?,
            dw0_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.layers.0.depthwise_conv.bias")?)?,
            pw0_w: cache.half(&mut keep, gpu, i_dummy, &st, "encoder.subsampling.layers.0.pointwise_conv.weight", 256, 256)?,
            pw0_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.layers.0.pointwise_conv.bias")?)?,
            dw1_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.layers.1.depthwise_conv.weight")?)?,
            dw1_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.layers.1.depthwise_conv.bias")?)?,
            pw1_w: cache.half(&mut keep, gpu, i_dummy, &st, "encoder.subsampling.layers.1.pointwise_conv.weight", 256, 256)?,
            pw1_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.layers.1.pointwise_conv.bias")?)?,
            lin_w: cache.half(&mut keep, gpu, i_dummy, &st, "encoder.subsampling.linear.weight", cfg.enc_dim, sub_in_dim)?,
            lin_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.subsampling.linear.bias")?)?,
        };

        // 2. 24 FastConformer layers
        let mut layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("encoder.layers.{l}");
            let mut matrix = |keep: &mut Vec<Buf>, names: &[&str], rows, k| {
                let names: Vec<_> = names.iter().map(|n| format!("{p}.{n}.weight")).collect();
                cache.matrix(keep, gpu, i_dummy, &names.join("+"), rows, k, enc_fmt, true, || {
                    if names.len() == 1 { st.f32_weights(&names[0]) }
                    else { Ok(Cow::Owned(st.concat_f32(&names)?)) }
                })
            };
            layers.push(NemLayerBufs {
                norm_ff1_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_feed_forward1.weight"))?)?,
                norm_ff1_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_feed_forward1.bias"))?)?,
                ff1_l1: matrix(&mut keep, &["feed_forward1.linear1"], cfg.enc_inter, cfg.enc_dim)?,
                ff1_l2: matrix(&mut keep, &["feed_forward1.linear2"], cfg.enc_dim, cfg.enc_inter)?,

                norm_att_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_self_att.weight"))?)?,
                norm_att_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_self_att.bias"))?)?,
                qkv: matrix(&mut keep, &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], 3 * cfg.enc_dim, cfg.enc_dim)?,
                rel_k: matrix(&mut keep, &["self_attn.relative_k_proj"], cfg.enc_dim, cfg.enc_dim)?,
                bias_u: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.bias_u"))?)?,
                bias_v: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.bias_v"))?)?,
                o_proj: matrix(&mut keep, &["self_attn.o_proj"], cfg.enc_dim, cfg.enc_dim)?,

                norm_conv_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_conv.weight"))?)?,
                norm_conv_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_conv.bias"))?)?,
                pw1: matrix(&mut keep, &["conv.pointwise_conv1"], 2 * cfg.enc_dim, cfg.enc_dim)?,
                dw_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.conv.depthwise_conv.weight"))?)?,
                conv_ln_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.conv.norm.weight"))?)?,
                conv_ln_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.conv.norm.bias"))?)?,
                pw2: matrix(&mut keep, &["conv.pointwise_conv2"], cfg.enc_dim, cfg.enc_dim)?,

                norm_ff2_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_feed_forward2.weight"))?)?,
                norm_ff2_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_feed_forward2.bias"))?)?,
                ff2_l1: matrix(&mut keep, &["feed_forward2.linear1"], cfg.enc_inter, cfg.enc_dim)?,
                ff2_l2: matrix(&mut keep, &["feed_forward2.linear2"], cfg.enc_dim, cfg.enc_inter)?,

                norm_out_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_out.weight"))?)?,
                norm_out_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.norm_out.bias"))?)?,
            });
        }

        // 3. Prompt projector (split W [2048, 1152] into W_h [2048, 1024] + W_p [2048, 128]!)
        let pl1_all = st.f32_weights("prompt_projector.linear_1.weight")?;
        let in_tot = cfg.enc_dim + cfg.num_prompts;
        let prompt_l1_h = cache.matrix(&mut keep, gpu, i_dummy, "prompt_projector.h", cfg.prompt_inter,
            cfg.enc_dim, WeightFmt::F16, false, || {
                let mut h = Vec::with_capacity(cfg.prompt_inter * cfg.enc_dim);
                for row in pl1_all.chunks_exact(in_tot) { h.extend_from_slice(&row[..cfg.enc_dim]); }
                Ok(Cow::Owned(h))
            })?;
        let mut prompt_l1_p_cols = vec![0.0f32; cfg.prompt_inter * cfg.num_prompts];
        for r in 0..cfg.prompt_inter {
            prompt_l1_p_cols[r * cfg.num_prompts..(r + 1) * cfg.num_prompts]
                .copy_from_slice(&pl1_all[r * in_tot + cfg.enc_dim..(r + 1) * in_tot]);
        }
        let prompt_l1_base_b = st.read_f32("prompt_projector.linear_1.bias")?;
        let i_prompt_l1_eff_b = upload_f32(&mut keep, gpu, &prompt_l1_base_b)?;
        let prompt_l2 = cache.half(&mut keep, gpu, i_dummy, &st, "prompt_projector.linear_2.weight", cfg.enc_dim, cfg.prompt_inter)?;
        let i_prompt_l2_b = upload_f32(&mut keep, gpu, &st.read_f32("prompt_projector.linear_2.bias")?)?;
        let enc_proj = cache.half(&mut keep, gpu, i_dummy, &st, "encoder_projector.weight", cfg.dec_dim, cfg.enc_dim)?;
        let i_enc_proj_b = upload_f32(&mut keep, gpu, &st.read_f32("encoder_projector.bias")?)?;

        // 4. Encoder scratch (allocated before Joint so Joint binds i_enc_proj_out directly)
        let t1_max = MAX_MEL_FRAMES / 2 + 1;
        let t2_max = t1_max / 2 + 1;
        let i_mel_in = alloc_bytes(&mut keep, gpu, (MAX_MEL_FRAMES * N_MELS * 4) as u64)?;
        let sub0_bytes = (256 * t1_max * 65 * 2).max(MAX_ENC_FRAMES * cfg.enc_inter * 2) as u64;
        let sub1_bytes = (256 * t2_max * 33 * 2).max(MAX_ENC_FRAMES * 3 * cfg.enc_dim * 2) as u64;
        let i_sub0 = alloc_bytes(&mut keep, gpu, sub0_bytes)?;
        let i_sub1 = alloc_bytes(&mut keep, gpu, sub1_bytes)?;
        let i_sub_dw = alloc_bytes(&mut keep, gpu, (t2_max * 33 * 256 * 2) as u64)?;
        let i_sub_pw = alloc_bytes(&mut keep, gpu, (t2_max * 33 * 256 * 2) as u64)?;
        let i_sub_flat = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * sub_in_dim * 2) as u64)?;

        let i_enc_h = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 4) as u64)?;
        let i_enc_norm = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 2) as u64)?;
        let i_enc_ff = i_sub0;
        let i_enc_qkv = i_sub1;
        let i_enc_tmp = i_sub_pw;
        // Precompute exact sliding-window relative pos_embed ONCE at load time!
        // p - t is always in [-rel_center, csz - 1] -> only ~63 positions (1 single BN=64 tile, 10x less compute!)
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
        let i_pos_emb = upload_f16_bits(&mut keep, gpu, &pos_f16)?;
        let i_rel_k = alloc_bytes(&mut keep, gpu, (pos_len * cfg.enc_dim * 2) as u64)?;
        let i_conv_dw = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.enc_dim * 4) as u64)?;
        let i_enc_proj_out = alloc_bytes(&mut keep, gpu, (MAX_ENC_FRAMES * cfg.dec_dim * 4) as u64)?;

        // 5. GPU 2-layer LSTM predictor + decoder_projector + Batched Joint head
        //    Uses Q4_1 (3.2x less DRAM!) when quantized, F16 when enc_fmt is F16/Bf16.
        let use_q4_dec = !matches!(enc_fmt, WeightFmt::F16 | WeightFmt::Bf16);
        let i_dec_emb = cache.half(&mut keep, gpu, i_dummy, &st, "decoder.embedding.weight", cfg.vocab_size, cfg.dec_dim)?.ci;
        let i_tok_state = alloc_bytes(&mut keep, gpu, 16)?;
        let i_lstm_gates = alloc_bytes(&mut keep, gpu, (4 * cfg.dec_dim * 4) as u64)?;
        let mut i_lstm_h = Vec::with_capacity(cfg.dec_layers);
        let mut i_lstm_c = Vec::with_capacity(cfg.dec_layers);
        let mut lstm_wb_c = Vec::with_capacity(cfg.dec_layers);
        let mut lstm_wb_p = Vec::with_capacity(cfg.dec_layers);
        let mut lstm_bias = Vec::with_capacity(cfg.dec_layers);
        let dd = cfg.dec_dim;
        let dec_fmt = if use_q4_dec { WeightFmt::Q4_1 } else { WeightFmt::F16 };
        for l in 0..cfg.dec_layers {
            let w = cache.matrix(&mut keep, gpu, i_dummy, &format!("lstm.{l}"), 4*dd, 2*dd, dec_fmt, false, || {
                let ih = st.f32_weights(&format!("decoder.lstm.weight_ih_l{l}"))?;
                let hh = st.f32_weights(&format!("decoder.lstm.weight_hh_l{l}"))?;
                // Interleave input and recurrent weights for one coalesced GEMV.
                let mut both = Vec::with_capacity(8*dd*dd);
                for (a, b) in ih.chunks_exact(dd).zip(hh.chunks_exact(dd)) {
                    both.extend_from_slice(a);
                    both.extend_from_slice(b);
                }
                Ok(Cow::Owned(both))
            })?;
            lstm_wb_c.push(w.ci);
            lstm_wb_p.push(w.pi);
            let b_ih = st.read_f32(&format!("decoder.lstm.bias_ih_l{l}"))?;
            let b_hh = st.read_f32(&format!("decoder.lstm.bias_hh_l{l}"))?;
            let b_sum: Vec<f32> = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
            lstm_bias.push(upload_f32(&mut keep, gpu, &b_sum)?);
            i_lstm_h.push(alloc_bytes(&mut keep, gpu, (dd * 4) as u64)?);
            i_lstm_c.push(alloc_bytes(&mut keep, gpu, (dd * 4) as u64)?);
        }
        let i_dec_proj_w = cache.half(&mut keep, gpu, i_dummy, &st, "decoder.decoder_projector.weight", dd, dd)?.ci;
        let i_dec_proj_b = upload_f32(&mut keep, gpu, &st.read_f32("decoder.decoder_projector.bias")?)?;

        let joint = cache.matrix(&mut keep, gpu, i_dummy, "joint.head", cfg.vocab_size, dd,
            dec_fmt, false, || st.f32_weights("joint.head.weight"))?;
        let (i_joint_wc, i_joint_wp) = (joint.ci, joint.pi);
        let i_joint_b = upload_f32(&mut keep, gpu, &st.read_f32("joint.head.bias")?)?;
        let i_joint_state = alloc_bytes(&mut keep, gpu, 16)?;
        let i_joint_dec_u = alloc_bytes(&mut keep, gpu, (dd * 4) as u64)?;
        let i_joint_logits = alloc_bytes(&mut keep, gpu, (8 * cfg.vocab_size * 4) as u64)?;
        let i_joint_out_toks = alloc_bytes(&mut keep, gpu, 32)?;

        let d = &keep[i_dummy];
        let mut _dec_pipes = Vec::new();
        let mut pj_meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        let push_dp = |ps: &mut Vec<Pipe>, p: Pipe| -> usize { ps.push(p); ps.len() - 1 };

        for l in 0..cfg.dec_layers {
            let inp_buf = if l == 0 { &keep[i_dec_emb] } else { &keep[i_lstm_h[l - 1]] };
            if use_q4_dec {
                let p_g = push_dp(&mut _dec_pipes, pipe_nem_op(
                    gpu, NEM_OP_LSTM_GATES_Q4_1, 256,
                    &keep[lstm_wb_c[l]], &keep[lstm_wb_p[l]], &keep[lstm_bias[l]], inp_buf,
                    &keep[i_lstm_h[l]], &keep[i_lstm_gates], &keep[i_tok_state],
                )?);
                pj_meta.push((p_g, nem_push(dd as u32, (4 * dd) as u32, u32::from(l == 0), 0, 0, 0, 0.0, 0.0), (4 * dd as u32).div_ceil(16), 1, 1, l > 0));
            } else {
                let p_g = push_dp(&mut _dec_pipes, pipe_nem_op(
                    gpu, NEM_OP_LSTM_GATES_F16, 256,
                    &keep[lstm_wb_c[l]], &keep[lstm_bias[l]], inp_buf, &keep[i_lstm_h[l]],
                    &keep[i_lstm_gates], &keep[i_tok_state], d,
                )?);
                pj_meta.push((p_g, nem_push(dd as u32, (4 * dd) as u32, u32::from(l == 0), 0, 0, 0, 0.0, 0.0), (4 * dd as u32).div_ceil(8), 1, 1, l > 0));
            }
            let p_u = push_dp(&mut _dec_pipes, pipe_nem_op(
                gpu, NEM_OP_LSTM_UPDATE, 256,
                &keep[i_lstm_gates], &keep[i_lstm_h[l]], &keep[i_lstm_c[l]], d, d, d, d,
            )?);
            pj_meta.push((p_u, nem_push(dd as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (dd as u32).div_ceil(256), 1, 1, true));
        }
        let p_dp = push_dp(&mut _dec_pipes, pipe_nem_op(
            gpu, NEM_OP_DEC_PROJ_F16, 256,
            &keep[i_dec_proj_w], &keep[i_dec_proj_b], &keep[*i_lstm_h.last().unwrap()], &keep[i_joint_dec_u], d, d, d,
        )?);
        pj_meta.push((p_dp, nem_push(dd as u32, 0, 0, 0, 0, 0, 0.0, 0.0), (dd as u32).div_ceil(8), 1, 1, true));

        let p_jh = if use_q4_dec {
            push_dp(&mut _dec_pipes, pipe_nem_op(
                gpu, NEM_OP_JOINT_HEAD_Q4_1, 256,
                &keep[i_joint_wc], &keep[i_joint_wp], &keep[i_joint_b], &keep[i_enc_proj_out],
                &keep[i_joint_dec_u], &keep[i_joint_logits], &keep[i_joint_state],
            )?)
        } else {
            push_dp(&mut _dec_pipes, pipe_nem_op(
                gpu, NEM_OP_JOINT_HEAD_F16, 256,
                &keep[i_joint_wc], &keep[i_joint_b], &keep[i_enc_proj_out], &keep[i_joint_dec_u],
                &keep[i_joint_logits], &keep[i_joint_state], d,
            )?)
        };
        let p_ja = push_dp(&mut _dec_pipes, pipe_nem_op(
            gpu, NEM_OP_JOINT_ARGMAX, 256,
            &keep[i_joint_logits], &keep[i_joint_out_toks], &keep[i_joint_state], d, d, d, d,
        )?);
        let pc_jh = nem_push(cfg.vocab_size as u32, dd as u32, 0, 0, 0, 0, 0.0, 0.0);
        let pc_ja = nem_push(cfg.vocab_size as u32, 0, 0, 0, 0, 0, 0.0, 0.0);
        pj_meta.push((p_jh, pc_jh.clone(), (cfg.vocab_size as u32).div_ceil(8), 1, 1, true));
        pj_meta.push((p_ja, pc_ja.clone(), 8, 1, 1, true));

        let pj_items: Vec<Item> = pj_meta
            .iter()
            .map(|(pi, pc, gx, gy, gz, bar)| Item::Dispatch3(&_dec_pipes[*pi], pc.as_slice(), *gx, *gy, *gz, *bar))
            .collect();
        let pred_and_joint_cmd = gpu.record_items(&pj_items)?;
        let joint_only_cmd = gpu.record_items(&[
            Item::Dispatch3(&_dec_pipes[p_jh], &pc_jh, (cfg.vocab_size as u32).div_ceil(8), 1, 1, false),
            Item::Dispatch3(&_dec_pipes[p_ja], &pc_ja, 8, 1, 1, true),
        ])?;
        #[cfg(target_os = "macos")]
        gpu.ensure_imports_resident("Nemotron ASR weights")?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.size).sum();
        eprintln!(
            "NemotronAsrGpu loaded: {}L FastConformer (d={}) + {}L RNN-T (d={}) [{:?}] {:.1} MiB GPU in {:.0} ms",
            cfg.enc_layers, cfg.enc_dim, cfg.dec_layers, cfg.dec_dim, enc_fmt,
            gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );

        #[cfg(target_os = "macos")]
        let packed_weights = cache.finish_mapped();
        #[cfg(not(target_os = "macos"))]
        cache.finish();

        Ok(Self {
            cfg, tok, mel, enc_fmt, gpu_mem_bytes, keep, i_dummy, sub, layers,
            prompt_l1_h, prompt_l1_p_cols, prompt_l1_base_b, i_prompt_l1_eff_b,
            prompt_l2, i_prompt_l2_b, enc_proj, i_enc_proj_b,
            i_tok_state, i_lstm_h, i_lstm_c, i_joint_state, i_joint_out_toks,
            _dec_pipes, pred_and_joint_cmd, joint_only_cmd,
            i_mel_in, i_sub0, i_sub1, i_sub_dw, i_sub_pw, i_sub_flat, i_enc_h, i_enc_norm,
            i_enc_ff, i_enc_qkv, i_enc_tmp, i_pos_emb, i_rel_k, i_conv_dw, i_enc_proj_out,
            enc_cmds: HashMap::new(),
            #[cfg(target_os = "macos")]
            _packed_weights: packed_weights,
        })
    }

    fn build_encoder_cmd(&self, gpu: &Gpu, mel_frames: usize, t_enc: usize) -> Result<(RecordedCmd, Vec<Pipe>)> {
        let bm = 64u32;
        // On RDNA a partial final tile costs less than streaming the weights
        // twice as often for all preceding frames.
        let short_tail = (1..=32).contains(&(t_enc % 64));
        let use_small_tile = t_enc <= 32 || (cfg!(target_os = "macos") && short_tail);
        // B390: save a half tile on short clips; longer clips favor weight reuse.
        #[cfg(target_os = "linux")]
        let use_small_tile = use_small_tile || (short_tail && t_enc <= 160
            && self.enc_fmt == WeightFmt::Q4_1
            && (gpu.props.vendor_id, gpu.props.device_id) == (0x8086, 0xb082));
        let bn = if use_small_tile { 32u32 } else { 64u32 };
        let d = &self.keep[self.i_dummy];
        let mut lp: Vec<Pipe> = Vec::new();
        let mut meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        let push_p = |lp: &mut Vec<Pipe>, p: Pipe| -> usize { lp.push(p); lp.len() - 1 };

        // 1. Causal Subsampler (F0=128 -> F1=65 -> F2=33 -> F3=17)
        let t1 = mel_frames / 2 + 1;
        let t2 = t1 / 2 + 1;
        let t3 = t2 / 2 + 1;
        debug_assert_eq!(t3, t_enc);

        let p_c0 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_SUB_CONV0, 256,
            &self.keep[self.i_mel_in], &self.keep[self.sub.c0_w], &self.keep[self.sub.c0_b],
            &self.keep[self.i_sub0], d, d, d,
        )?);
        meta.push((p_c0, nem_push(mel_frames as u32, 128, t1 as u32, 65, 0, 0, 0.0, 0.0), t1 as u32, 65, 1, false));

        // Subsampler layer 0: DW -> qwen4_mm PW -> bias+SiLU -> i_sub1
        let p_dw0 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_SUB_DW, 256,
            &self.keep[self.i_sub0], &self.keep[self.sub.dw0_w], &self.keep[self.sub.dw0_b],
            &self.keep[self.i_sub_dw], d, d, d,
        )?);
        meta.push((p_dw0, nem_push(t1 as u32, 65, t2 as u32, 33, 0, 0, 0.0, 0.0), t2 as u32, 33, 1, true));
        let n_pix0 = (t2 * 33) as u32;
        let p_pw0 = push_p(&mut lp, pipe_q4_mm_acc(
            gpu, Q4_MM_F16, true, 1, 64, 64, false,
            &self.keep[self.sub.pw0_w.ci], &self.keep[self.sub.pw0_w.pi],
            &self.keep[self.i_sub_dw], &self.keep[self.i_sub_pw], d, d,
        )?);
        meta.push((p_pw0, bytemuck::bytes_of(&PcQ4Mm { m: 256, n: n_pix0, k: 256, split_k: 1, hc: 1 }).to_vec(), 4, n_pix0.div_ceil(64), 1, true));
        let p_bs0 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_SUB_BIAS_SILU, 256,
            &self.keep[self.i_sub_pw], &self.keep[self.sub.pw0_b], &self.keep[self.i_sub1], d, d, d, d,
        )?);
        meta.push((p_bs0, nem_push(0, 0, t2 as u32, 33, 0, 0, 0.0, 0.0), t2 as u32, 33, 1, true));

        // Subsampler layer 1: DW -> qwen4_mm PW -> bias+SiLU -> i_sub_flat [t_enc, 4352] F16
        let p_dw1 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_SUB_DW, 256,
            &self.keep[self.i_sub1], &self.keep[self.sub.dw1_w], &self.keep[self.sub.dw1_b],
            &self.keep[self.i_sub_dw], d, d, d,
        )?);
        meta.push((p_dw1, nem_push(t2 as u32, 33, t3 as u32, 17, 0, 0, 0.0, 0.0), t3 as u32, 17, 1, true));
        let n_pix1 = (t3 * 17) as u32;
        let p_pw1 = push_p(&mut lp, pipe_q4_mm_acc(
            gpu, Q4_MM_F16, true, 1, 64, 64, false,
            &self.keep[self.sub.pw1_w.ci], &self.keep[self.sub.pw1_w.pi],
            &self.keep[self.i_sub_dw], &self.keep[self.i_sub_pw], d, d,
        )?);
        meta.push((p_pw1, bytemuck::bytes_of(&PcQ4Mm { m: 256, n: n_pix1, k: 256, split_k: 1, hc: 1 }).to_vec(), 4, n_pix1.div_ceil(64), 1, true));
        let p_bs1 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_SUB_BIAS_SILU, 256,
            &self.keep[self.i_sub_pw], &self.keep[self.sub.pw1_b], &self.keep[self.i_sub_flat], d, d, d, d,
        )?);
        meta.push((p_bs1, nem_push(0, 0, t3 as u32, 17, 1, 0, 0.0, 0.0), t3 as u32, 17, 1, true));

        let t32 = t_enc as u32;
        let d_enc = self.cfg.enc_dim as u32;
        let inter = self.cfg.enc_inter as u32;
        let n_h = self.cfg.enc_heads as u32;
        let csz = (self.cfg.default_lookahead + 1) as u32;
        let lchunks = ((self.cfg.sliding_window - 1) / (self.cfg.default_lookahead + 1)) as u32;
        let rel_center = (lchunks + 1) * csz - 1;
        let pos_len = rel_center + csz; // only 63 positions (1 single BN=64 tile, 10x less compute!)
        let attn_scale = 1.0f32 / (self.cfg.enc_head_dim as f32).sqrt();
        let ln_eps = 1e-5f32;

        let push_mm_n = |lp: &mut Vec<Pipe>,
                         meta: &mut Vec<(usize, Vec<u8>, u32, u32, u32, bool)>,
                         w: &NemW,
                         x_buf: usize,
                         y_buf: usize,
                         n_tok: u32,
                         tile_bn: u32|
         -> Result<()> {
            let p = push_p(lp, pipe_q4_mm_acc(
                gpu, w.fmt, true, 1, bm, tile_bn, false,
                &self.keep[w.ci], &self.keep[w.pi], &self.keep[x_buf], &self.keep[y_buf], d, d,
            )?);
            let pc = bytemuck::bytes_of(&PcQ4Mm { m: w.rows, n: n_tok, k: w.k, split_k: 1, hc: 1 }).to_vec();
            meta.push((p, pc, w.rows.div_ceil(bm), n_tok.div_ceil(tile_bn), 1, true));
            Ok(())
        };

        // Subsampling linear [t_enc, 4352] -> [t_enc, 1024] + bias -> overwrite i_enc_h F32
        push_mm_n(&mut lp, &mut meta, &self.sub.lin_w, self.i_sub_flat, self.i_enc_tmp, t32, bn)?;
        let p_sub_b = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_RES_ADD_F16, 256,
            &self.keep[self.i_enc_h], &self.keep[self.i_enc_tmp], &self.keep[self.sub.lin_b], d, d, d, d,
        )?);
        let in_scale = if self.cfg.scale_input { (self.cfg.enc_dim as f32).sqrt() } else { 1.0 };
        meta.push((p_sub_b, nem_push(d_enc, 0, 1, 1, 0, 0, in_scale, 0.0), d_enc.div_ceil(256), t32, 1, true));

        let p_silu = push_p(&mut lp, pipe_nem_op(gpu, NEM_OP_SILU_F16, 256, &self.keep[self.i_enc_ff], d, d, d, d, d, d)?);

        // 2. 24 FastConformer blocks
        for l in 0..self.cfg.enc_layers {
            let el = &self.layers[l];

            // --- FF1 (0.5 residual) ---
            let p_n1 = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_LAYERNORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_ff1_w], &self.keep[el.norm_ff1_b],
                &self.keep[self.i_enc_norm], d, d, d,
            )?);
            meta.push((p_n1, nem_push(d_enc, 0, 0, 0, 0, 0, ln_eps, 0.0), t32, 1, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.ff1_l1, self.i_enc_norm, self.i_enc_ff, t32, bn)?;
            meta.push((p_silu, nem_push(inter, 0, 0, 0, 0, 0, 0.0, 0.0), inter.div_ceil(256), t32, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.ff1_l2, self.i_enc_ff, self.i_enc_tmp, t32, bn)?;

            // --- Self-Attention (fuses FF1 residual add!) ---
            let p_na = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_LAYERNORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_att_w], &self.keep[el.norm_att_b],
                &self.keep[self.i_enc_norm], &self.keep[self.i_enc_tmp], d, d,
            )?);
            meta.push((p_na, nem_push(d_enc, 1, 0, 0, 0, 0, ln_eps, 0.5), t32, 1, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.qkv, self.i_enc_norm, self.i_enc_qkv, t32, bn)?;
            push_mm_n(&mut lp, &mut meta, &el.rel_k, self.i_pos_emb, self.i_rel_k, pos_len, 64)?;
            let p_ra = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_REL_ATTN, 128,
                &self.keep[self.i_enc_qkv], &self.keep[self.i_rel_k], &self.keep[el.bias_u],
                &self.keep[el.bias_v], &self.keep[self.i_enc_norm], d, d,
            )?);
            meta.push((p_ra, nem_push(t32, n_h, csz, lchunks, rel_center, 0, attn_scale, 0.0), t32, n_h, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.o_proj, self.i_enc_norm, self.i_enc_tmp, t32, bn)?;

            // --- Causal Conv Module (fuses Self-Attention residual add!) ---
            let p_nc = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_LAYERNORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_conv_w], &self.keep[el.norm_conv_b],
                &self.keep[self.i_enc_norm], &self.keep[self.i_enc_tmp], d, d,
            )?);
            meta.push((p_nc, nem_push(d_enc, 1, 0, 0, 0, 0, ln_eps, 1.0), t32, 1, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.pw1, self.i_enc_norm, self.i_enc_qkv, t32, bn)?;
            let p_dw = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_CONV_GLU_CAUSAL, 256,
                &self.keep[self.i_enc_qkv], &self.keep[el.dw_w], &self.keep[self.i_conv_dw], d, d, d, d,
            )?);
            meta.push((p_dw, nem_push(t32, d_enc, 0, 0, 0, 0, 0.0, 0.0), d_enc, 1, 1, true));
            let p_cln = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_LN_SILU_F16, 256,
                &self.keep[self.i_conv_dw], &self.keep[el.conv_ln_w], &self.keep[el.conv_ln_b],
                &self.keep[self.i_enc_norm], d, d, d,
            )?);
            meta.push((p_cln, nem_push(d_enc, 0, 0, 0, 0, 0, ln_eps, 0.0), t32, 1, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.pw2, self.i_enc_norm, self.i_enc_tmp, t32, bn)?;

            // --- FF2 (fuses Conv residual add!) ---
            let p_n2 = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_LAYERNORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_ff2_w], &self.keep[el.norm_ff2_b],
                &self.keep[self.i_enc_norm], &self.keep[self.i_enc_tmp], d, d,
            )?);
            meta.push((p_n2, nem_push(d_enc, 1, 0, 0, 0, 0, ln_eps, 1.0), t32, 1, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.ff2_l1, self.i_enc_norm, self.i_enc_ff, t32, bn)?;
            meta.push((p_silu, nem_push(inter, 0, 0, 0, 0, 0, 0.0, 0.0), inter.div_ceil(256), t32, 1, true));
            push_mm_n(&mut lp, &mut meta, &el.ff2_l2, self.i_enc_ff, self.i_enc_tmp, t32, bn)?;

            // --- Block norm_out (fuses FF2 0.5 residual add, in-place F32 on i_enc_h; on last layer outputs F16 too!) ---
            let is_last = l + 1 == self.cfg.enc_layers;
            let p_no = push_p(&mut lp, pipe_nem_op(
                gpu, NEM_OP_LAYERNORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.norm_out_w], &self.keep[el.norm_out_b],
                &self.keep[self.i_enc_norm], &self.keep[self.i_enc_tmp], d, d,
            )?);
            meta.push((p_no, nem_push(d_enc, 1, 0, u32::from(!is_last), 0, 0, ln_eps, 0.5), t32, 1, 1, true));
        }

        // 3. Prompt projector (linear_1_h + effective_bias -> ReLU -> linear_2 + bias) -> encoder_projector -> F32
        push_mm_n(&mut lp, &mut meta, &self.prompt_l1_h, self.i_enc_norm, self.i_enc_ff, t32, bn)?;
        let p_pl1 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_BIAS_RELU_F16, 256,
            &self.keep[self.i_enc_ff], &self.keep[self.i_prompt_l1_eff_b], d, d, d, d, d,
        )?);
        let p_inter = self.cfg.prompt_inter as u32;
        meta.push((p_pl1, nem_push(p_inter, 1, 0, 0, 0, 0, 0.0, 0.0), p_inter.div_ceil(256), t32, 1, true));
        push_mm_n(&mut lp, &mut meta, &self.prompt_l2, self.i_enc_ff, self.i_enc_norm, t32, bn)?;
        let p_pl2 = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_BIAS_RELU_F16, 256,
            &self.keep[self.i_enc_norm], &self.keep[self.i_prompt_l2_b], d, d, d, d, d,
        )?);
        meta.push((p_pl2, nem_push(d_enc, 0, 0, 0, 0, 0, 0.0, 0.0), d_enc.div_ceil(256), t32, 1, true));

        push_mm_n(&mut lp, &mut meta, &self.enc_proj, self.i_enc_norm, self.i_enc_tmp, t32, bn)?;
        let p_ep = push_p(&mut lp, pipe_nem_op(
            gpu, NEM_OP_BIAS_F32, 256,
            &self.keep[self.i_enc_tmp], &self.keep[self.i_enc_proj_b], &self.keep[self.i_enc_proj_out], d, d, d, d,
        )?);
        let d_dec = self.cfg.dec_dim as u32;
        meta.push((p_ep, nem_push(d_dec, 0, 0, 0, 0, 0, 0.0, 0.0), d_dec.div_ceil(256), t32, 1, true));

        let items: Vec<Item> = meta
            .iter()
            .map(|(pi, pc, gx, gy, gz, bar)| Item::Dispatch3(&lp[*pi], pc.as_slice(), *gx, *gy, *gz, *bar))
            .collect();
        let cmd = gpu.record_items(&items)?;
        Ok((cmd, lp))
    }

    pub fn transcribe_chunk(
        &mut self,
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / SAMPLE_RATE as f64;

        // 1. Raw (unnormalized) log-mel spectrogram (NemotronAsrStreaming never normalizes mel features!)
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

        // 2. Upload mel + prompt_id effective bias, run encoder (pos_embed is precomputed once at load!)
        let t_enc_start = Instant::now();
        gpu.write_buf(&self.keep[self.i_mel_in], bytemuck::cast_slice(&mel_data))?;

        let prompt_id = self.cfg.resolve_prompt_id(lang).min(self.cfg.num_prompts - 1);
        let eff_b: Vec<f32> = (0..self.cfg.prompt_inter)
            .map(|r| self.prompt_l1_base_b[r] + self.prompt_l1_p_cols[r * self.cfg.num_prompts + prompt_id])
            .collect();
        gpu.write_buf(&self.keep[self.i_prompt_l1_eff_b], bytemuck::cast_slice(&eff_b))?;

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

        // 3. 100% GPU Fused LSTM + Batched-Blank-Scan RNN-T Greedy Decoding!
        let t_dec_start = Instant::now();
        let zeros = vec![0.0f32; self.cfg.dec_dim];
        for l in 0..self.cfg.dec_layers {
            gpu.write_buf(&self.keep[self.i_lstm_h[l]], bytemuck::cast_slice(&zeros))?;
            gpu.write_buf(&self.keep[self.i_lstm_c[l]], bytemuck::cast_slice(&zeros))?;
        }

        let mut out_ids = Vec::with_capacity(t_enc);
        let mut out_frames = Vec::with_capacity(t_enc);
        let mut toks_buf = [0u32; 8];
        let mut t = 0usize;
        let mut syms_at_t = 0usize;
        let mut need_pred = true;
        let mut pred_tok = self.cfg.blank_token_id;

        while t < t_enc {
            let k_cnt = (t_enc - t).min(4);
            let st_j: [u32; 4] = [t as u32, k_cnt as u32, 0, 0];
            gpu.write_buf(&self.keep[self.i_joint_state], bytemuck::cast_slice(&st_j))?;
            if need_pred {
                let st_t: [u32; 4] = [pred_tok, 0, 0, 0];
                gpu.write_buf(&self.keep[self.i_tok_state], bytemuck::cast_slice(&st_t))?;
                let _ = gpu.submit_recorded(&self.pred_and_joint_cmd)?;
                need_pred = false;
            } else {
                let _ = gpu.submit_recorded(&self.joint_only_cmd)?;
            }
            gpu.read_buf(&self.keep[self.i_joint_out_toks], bytemuck::cast_slice_mut(&mut toks_buf))?;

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

    pub fn transcribe(&mut self, gpu: &Gpu, pcm: &[f32], lang: Option<&str>) -> Result<(String, CohereTiming)> {
        let chunks = split_audio_chunks(pcm);
        if chunks.len() == 1 {
            let (txt, _, tm) = self.transcribe_chunk(gpu, chunks[0], lang)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::with_capacity(chunks.len());
        let mut total = CohereTiming { audio_s: pcm.len() as f64 / SAMPLE_RATE as f64, timestamps_exact: true, ..Default::default() };
        let mut offset_s = 0.0f64;
        for ch in chunks {
            let (txt, _, tm) = self.transcribe_chunk(gpu, ch, lang)?;
            if !txt.is_empty() {
                texts.push(txt);
            }
            for mut w in tm.words {
                w.start = ((w.start + offset_s) * 100.0).round() / 100.0;
                w.end = ((w.end + offset_s) * 100.0).round() / 100.0;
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
