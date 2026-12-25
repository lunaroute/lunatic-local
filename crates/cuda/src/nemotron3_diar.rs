//! Native zero-`cuBLAS` CUDA (`sm_120a` Blackwell, `sm_121a` DGX Spark GB10 / N1X & `sm_86` Ampere) engine for
//! **`nvidia/Nemotron-3-Diarization`** (Streaming Sortformer): whole-file chunked embedding and
//! graphed offline encoder + sub-pixel upsampler + speaker classification head.
//!
//! Precision mirrors the Apple Silicon Metal engine: FP16 matrix weights (including
//! `embedder.projection`, `upsampler.conv`, and `classifier.dense`), FP16 resident embeddings
//! (`1 KiB / 80 ms` frame), and FP32 residual stream, LayerNorms, biases, `silence_embeds`, and
//! `classifier.out_proj`.

use anyhow::{bail, ensure, Context as _, Result};
use model::cohere_asr::WeightFmt;
use model::cohere_audio::{mel_frame_count, MelFrontend, N_MELS};
use model::nemotron3_diar::post::{finalize, DiarOptions, DiarResult, DiarTiming};
use model::nemotron3_diar::{
    EmbedInfo, Nemotron3DiarConfig, SpeakerCache, StepOut, StepProfile, N_SPK, SILENCE, SUBSAMPLE,
};
use model::safetensors::Safetensors;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::cohere_asr::{
    alloc_buf, launch_asr_gemm, resolve_asr_device, upload_asr_mat, upload_f32_buf, upload_u16_buf, AsrMat,
};
use crate::params::{AsrOpArgs, DiarMelArgs};
use crate::runtime::{
    copy_dtod_async, Context, DeviceBuffer, Event, Graph, GraphExec, Kernels, LaunchConfig, Stream,
};

const LN_EPS: f32 = 1e-5;
const MAX_GRAPHS: usize = 8;

struct Layer {
    ln1_w: usize,
    ln1_b: usize,
    qkv: AsrMat,
    o: AsrMat,
    o_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    fc1: AsrMat,
    fc1_b: usize,
    fc2: AsrMat,
    fc2_b: usize,
}

pub struct Nemotron3DiarCuda {
    cfg: Nemotron3DiarConfig,
    /// Bytes of every resident GPU buffer: weights, step scratch and the file's embeddings.
    pub gpu_mem_bytes: u64,
    /// Bytes of weight buffers (part of `gpu_mem_bytes`).
    pub weights_bytes: u64,
    pub device_name: String,
    i_mel_win: usize,
    i_mel_tw_re: usize,
    i_mel_tw_im: usize,
    i_mel_bitrev: usize,
    i_mel_up_re: usize,
    i_mel_up_im: usize,
    i_mel_fb: usize,
    i_mel_ranges: usize,
    i_mel_pcm: usize,
    i_rope: usize,
    mel_pcm_cap: usize,

    // Drop CUDA graphs & buffers before stream/context.
    step_graphs: HashMap<(usize, usize), GraphExec>,
    embeds: Option<DeviceBuffer>,
    embeds_cap: usize,
    n_enc: usize,
    n_enc_valid: usize,
    keep: Vec<DeviceBuffer>,
    kernels: Kernels,
    stream: Stream,
    ctx: Context,

    // Weights
    embed_w: AsrMat,
    i_in_ln_w: usize,
    i_in_ln_b: usize,
    layers: Vec<Layer>,
    i_fin_ln_w: usize,
    i_fin_ln_b: usize,
    proj_w: AsrMat,
    i_proj_b: usize,
    conv_w: AsrMat, // [1536, 3 * 192] F16 (im2col layout [c_out, k=3, c_in] for HMMA GEMM)
    i_conv_b: usize,
    dense_w: AsrMat,
    i_dense_b: usize,
    i_out_w: usize,
    i_out_b: usize,
    i_silence: usize,

    // Step & embed scratch
    i_src: usize,
    i_h: usize,
    i_norm: usize,
    i_big1: usize,
    i_big2: usize,
    i_q: usize,
    i_k: usize,
    i_v: usize,
    i_attn: usize,
    i_proj: usize,
    i_im2col: usize,
    i_up: usize,
    i_dense: usize,
    i_logits: usize,
    i_probs: usize,
    i_mel: usize,
    i_chunk_out: usize,
}

fn read_tensor(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let v = st.view(name)?;
    ensure!(v.shape == shape, "tensor {name}: shape {:?}, expected {shape:?}", v.shape);
    st.read_f32(name)
}

/// Reorders Conv1d(k=3) weights from PyTorch `[c_out, c_in, 3]` to im2col GEMM `[c_out, 3 * c_in]`.
fn reorder_conv1d_k3(raw: &[f32], c_out: usize, c_in: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c_out * 3 * c_in];
    for oc in 0..c_out {
        for ic in 0..c_in {
            for k in 0..3 {
                out[(oc * 3 + k) * c_in + ic] = raw[(oc * c_in + ic) * 3 + k];
            }
        }
    }
    out
}

impl Nemotron3DiarCuda {
    pub fn load(dir: &Path, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = Nemotron3DiarConfig::from_dir(dir)?;
        let (d, ffn, hh) = (cfg.hidden, cfg.ffn, cfg.head_hidden);
        ensure!(
            cfg.head_dim == 64 && d % 32 == 0 && ffn % 32 == 0 && hh % 32 == 0 && cfg.layers > 0,
            "unsupported Nemotron-3-Diarization dimensions (hidden {d}, head_dim {}, ffn {ffn}, head {hh})",
            cfg.head_dim
        );
        ensure!(cfg.n_mels == N_MELS, "num_mel_bins {} is not the frontend's {N_MELS}", cfg.n_mels);

        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let st = Safetensors::open_dir(dir)?;
        let max_l = cfg.max_step_frames();
        let k_emb = SUBSAMPLE * cfg.n_mels;

        let mut keep = Vec::new();
        let i_dummy = alloc_buf(&mut keep, &ctx, 64)?;
        let at = "model.audio_tower";
        let embed_w = upload_asr_mat(
            &mut keep,
            &ctx,
            i_dummy,
            &read_tensor(&st, &format!("{at}.embedder.projection.weight"), &[d, k_emb])?,
            d,
            k_emb,
            WeightFmt::F16,
        )?;
        let i_in_ln_w = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, &format!("{at}.input_layer_norm.weight"), &[d])?)?;
        let i_in_ln_b = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, &format!("{at}.input_layer_norm.bias"), &[d])?)?;

        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("{at}.layers.{l}");
            let f = |n: &str, shape: &[usize]| read_tensor(&st, &format!("{p}.{n}"), shape);
            let mut qkv = f("self_attn.q_proj.weight", &[d, d])?;
            qkv.extend(f("self_attn.k_proj.weight", &[d, d])?);
            qkv.extend(f("self_attn.v_proj.weight", &[d, d])?);
            layers.push(Layer {
                ln1_w: upload_f32_buf(&mut keep, &ctx, &f("layer_norm1.weight", &[d])?)?,
                ln1_b: upload_f32_buf(&mut keep, &ctx, &f("layer_norm1.bias", &[d])?)?,
                qkv: upload_asr_mat(&mut keep, &ctx, i_dummy, &qkv, 3 * d, d, WeightFmt::F16)?,
                o: upload_asr_mat(&mut keep, &ctx, i_dummy, &f("self_attn.o_proj.weight", &[d, d])?, d, d, WeightFmt::F16)?,
                o_b: upload_f32_buf(&mut keep, &ctx, &f("self_attn.o_proj.bias", &[d])?)?,
                ln2_w: upload_f32_buf(&mut keep, &ctx, &f("layer_norm2.weight", &[d])?)?,
                ln2_b: upload_f32_buf(&mut keep, &ctx, &f("layer_norm2.bias", &[d])?)?,
                fc1: upload_asr_mat(&mut keep, &ctx, i_dummy, &f("mlp.fc1.weight", &[ffn, d])?, ffn, d, WeightFmt::F16)?,
                fc1_b: upload_f32_buf(&mut keep, &ctx, &f("mlp.fc1.bias", &[ffn])?)?,
                fc2: upload_asr_mat(&mut keep, &ctx, i_dummy, &f("mlp.fc2.weight", &[d, ffn])?, d, ffn, WeightFmt::F16)?,
                fc2_b: upload_f32_buf(&mut keep, &ctx, &f("mlp.fc2.bias", &[d])?)?,
            });
        }
        let i_fin_ln_w = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, &format!("{at}.layer_norm.weight"), &[d])?)?;
        let i_fin_ln_b = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, &format!("{at}.layer_norm.bias"), &[d])?)?;
        let proj_w = upload_asr_mat(&mut keep, &ctx, i_dummy, &read_tensor(&st, "model.proj.weight", &[hh, d])?, hh, d, WeightFmt::F16)?;
        let i_proj_b = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, "model.proj.bias", &[hh])?)?;
        let up = SUBSAMPLE * hh;
        let conv_raw = read_tensor(&st, "model.upsampler.conv.weight", &[up, hh, 3])?;
        let conv_w = upload_asr_mat(
            &mut keep,
            &ctx,
            i_dummy,
            &reorder_conv1d_k3(&conv_raw, up, hh),
            up,
            3 * hh,
            WeightFmt::F16,
        )?;
        drop(conv_raw);
        let i_conv_b = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, "model.upsampler.conv.bias", &[up])?)?;
        let dense_w = upload_asr_mat(
            &mut keep,
            &ctx,
            i_dummy,
            &read_tensor(&st, "classifier.dense.weight", &[hh, hh])?,
            hh,
            hh,
            WeightFmt::F16,
        )?;
        let i_dense_b = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, "classifier.dense.bias", &[hh])?)?;
        let i_out_w = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, "classifier.out_proj.weight", &[N_SPK, hh])?)?;
        let i_out_b = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, "classifier.out_proj.bias", &[N_SPK])?)?;
        let i_silence = upload_f32_buf(&mut keep, &ctx, &read_tensor(&st, "silence_embeds", &[d])?)?;
        st.advise_dontneed_except(&[]);
        drop(st);
        let weights_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();

        // Step & embed scratch sized for the longest offline step.
        let i_src = alloc_buf(&mut keep, &ctx, max_l * 4)?;
        let i_h = alloc_buf(&mut keep, &ctx, max_l * d * 4)?;
        let i_norm = alloc_buf(&mut keep, &ctx, max_l * d * 2)?;
        let i_big1 = alloc_buf(&mut keep, &ctx, max_l * (3 * d).max(ffn) * 2)?;
        let i_big2 = alloc_buf(&mut keep, &ctx, max_l * d * 2)?;
        let i_q = alloc_buf(&mut keep, &ctx, max_l * d * 2)?;
        let i_k = alloc_buf(&mut keep, &ctx, max_l * d * 2)?;
        let i_v = alloc_buf(&mut keep, &ctx, max_l * d * 2)?;
        let i_attn = alloc_buf(&mut keep, &ctx, max_l * d * 2)?;
        let i_proj = alloc_buf(&mut keep, &ctx, max_l * hh * 2)?;
        let i_im2col = alloc_buf(&mut keep, &ctx, max_l * 3 * hh * 2)?;
        let i_up = alloc_buf(&mut keep, &ctx, SUBSAMPLE * max_l * hh * 2)?;
        let i_dense = alloc_buf(&mut keep, &ctx, SUBSAMPLE * max_l * hh * 2)?;
        let i_logits = alloc_buf(&mut keep, &ctx, SUBSAMPLE * max_l * N_SPK * 4)?;
        let i_probs = alloc_buf(&mut keep, &ctx, max_l * N_SPK * 4)?;
        let i_mel = alloc_buf(&mut keep, &ctx, cfg.chunk_len * SUBSAMPLE * N_MELS * 2)?;
        let i_chunk_out = alloc_buf(&mut keep, &ctx, cfg.chunk_len * d * 2)?;

        // GPU log-mel tables (from the exact `MelFrontend` used by the CPU frontend).
        let mel_fe = MelFrontend::new(None, None);
        let (fb, ranges) = mel_fe.mel_filterbank();
        let (tw_re, tw_im, bitrev, up_re, up_im) = mel_fe.rfft_tables();
        let i_mel_win = upload_f32_buf(&mut keep, &ctx, mel_fe.window_padded())?;
        let i_mel_tw_re = upload_f32_buf(&mut keep, &ctx, &tw_re)?;
        let i_mel_tw_im = upload_f32_buf(&mut keep, &ctx, &tw_im)?;
        let i_mel_bitrev = upload_u16_buf(&mut keep, &ctx, &bitrev)?;
        let i_mel_up_re = upload_f32_buf(&mut keep, &ctx, &up_re)?;
        let i_mel_up_im = upload_f32_buf(&mut keep, &ctx, &up_im)?;
        let i_mel_fb = upload_f32_buf(&mut keep, &ctx, fb)?;
        let mut range_flat = Vec::with_capacity(N_MELS * 2);
        for &(sb, eb) in ranges {
            range_flat.push(sb);
            range_flat.push(eb);
        }
        let i_mel_ranges = upload_u16_buf(&mut keep, &ctx, &range_flat)?;
        let mel_rows_max = cfg.chunk_len * SUBSAMPLE;
        let mel_pcm_cap = (mel_rows_max.saturating_sub(1)) * 160 + 520;
        let i_mel_pcm = alloc_buf(&mut keep, &ctx, mel_pcm_cap * 4)?;

        // RoPE cos/sin table for positions 0..max_step_frames, read by `diar_qkv_rope`. Built on the GPU
        // with the same f32 powf + sincos `nt_pee_qkv_norm_rope` used per element, so the table stays
        // bit-identical across backends.
        let half_r = cfg.head_dim / 2;
        let i_rope = alloc_buf(&mut keep, &ctx, max_l * half_r * 8)?;
        let mut rtab = AsrOpArgs {
            b0: keep[i_rope].ptr(),
            a0: max_l as u32,
            a1: cfg.head_dim as u32,
            f1: cfg.rope_theta,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "diar_rope_table",
                &LaunchConfig::new([max_l as u32, half_r as u32, 1], [1, 1, 1], &stream),
                &mut rtab,
            )?;
        }
        stream.synchronize()?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        eprintln!(
            "Nemotron3DiarCuda loaded ({device_name} {sm:?}): {}L (d={d}) f16, {:.1} MiB weights, {:.1} MiB VRAM in {:.0} ms",
            cfg.layers,
            weights_bytes as f64 / (1 << 20) as f64,
            gpu_mem_bytes as f64 / (1 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(Self {
            cfg,
            gpu_mem_bytes,
            weights_bytes,
            device_name,
            i_mel_win,
            i_mel_tw_re,
            i_mel_tw_im,
            i_mel_bitrev,
            i_mel_up_re,
            i_mel_up_im,
            i_mel_fb,
            i_mel_ranges,
            i_mel_pcm,
            i_rope,
            mel_pcm_cap,
            step_graphs: HashMap::new(),
            embeds: None,
            embeds_cap: 0,
            n_enc: 0,
            n_enc_valid: 0,
            keep,
            kernels,
            stream,
            ctx,
            embed_w,
            i_in_ln_w,
            i_in_ln_b,
            layers,
            i_fin_ln_w,
            i_fin_ln_b,
            proj_w,
            i_proj_b,
            conv_w,
            i_conv_b,
            dense_w,
            i_dense_b,
            i_out_w,
            i_out_b,
            i_silence,
            i_src,
            i_h,
            i_norm,
            i_big1,
            i_big2,
            i_q,
            i_k,
            i_v,
            i_attn,
            i_proj,
            i_im2col,
            i_up,
            i_dense,
            i_logits,
            i_probs,
            i_mel,
            i_chunk_out,
        })
    }

    pub fn config(&self) -> &Nemotron3DiarConfig {
        &self.cfg
    }

    /// Embeds the whole file into a resident F16 device buffer, one `chunk_len` chunk at a time.
    pub fn embed(&mut self, pcm: &[f32]) -> Result<EmbedInfo> {
        let mut info = self.begin_embed(pcm.len())?;
        let chunk_mel = self.cfg.chunk_len * SUBSAMPLE;
        for c in 0..info.n_enc.div_ceil(self.cfg.chunk_len) {
            let rows = chunk_mel.min(info.n_enc * SUBSAMPLE - c * chunk_mel);
            let (mel_ms, embed_ms) = self.embed_chunk_gpu(pcm, c * chunk_mel, rows, c)?;
            info.mel_ms += mel_ms;
            info.embed_ms += embed_ms;
        }
        self.n_enc = info.n_enc;
        self.n_enc_valid = info.n_enc_valid;
        Ok(info)
    }

    fn begin_embed(&mut self, samples: usize) -> Result<EmbedInfo> {
        let d = self.cfg.hidden;
        let n = mel_frame_count(samples);
        let n_mel = n + 1;
        let n_enc = n_mel.div_ceil(SUBSAMPLE);
        let n_enc_valid = n.div_ceil(SUBSAMPLE);
        self.n_enc = 0;
        self.n_enc_valid = 0;
        if n_enc > self.embeds_cap {
            let cap = n_enc.next_multiple_of(self.cfg.chunk_len);
            self.embeds_cap = 0;
            // Cached CUDA graphs bind `embeds.ptr()`, so drop them before replacing the buffer.
            self.step_graphs.clear();
            if let Some(old) = self.embeds.take() {
                self.gpu_mem_bytes -= old.len() as u64;
            }
            let buf = DeviceBuffer::alloc(&self.ctx, (cap * d * 2).max(16).next_multiple_of(16))
                .context("allocate diariser embeddings")?;
            self.gpu_mem_bytes += buf.len() as u64;
            self.embeds = Some(buf);
            self.embeds_cap = cap;
        }
        Ok(EmbedInfo { n_mel, n_mel_valid: n, n_enc, n_enc_valid, mel_ms: 0.0, embed_ms: 0.0 })
    }

    /// Run the GPU log-mel for `rows` mel frames from `f0` into `i_mel` (f16).
    fn launch_mel(&self, pcm: &[f32], f0: usize, rows: usize) -> Result<()> {
        ensure!(rows > 0, "empty mel chunk");
        ensure!(
            rows <= self.cfg.chunk_len * SUBSAMPLE,
            "mel chunk rows {rows} exceeds {}",
            self.cfg.chunk_len * SUBSAMPLE
        );
        let base = f0 * 160;
        let lo = base.saturating_sub(257);
        let hi = (base + (rows - 1) * 160 + 256).min(pcm.len());
        let n = hi.saturating_sub(lo);
        ensure!(n <= self.mel_pcm_cap, "mel pcm slice {n} exceeds cap {}", self.mel_pcm_cap);
        if n > 0 {
            self.keep[self.i_mel_pcm].write(0, bytemuck::cast_slice(&pcm[lo..hi]))?;
        }
        let mut a = DiarMelArgs {
            pcm: self.keep[self.i_mel_pcm].ptr(),
            out: self.keep[self.i_mel].ptr(),
            window: self.keep[self.i_mel_win].ptr(),
            tw_re: self.keep[self.i_mel_tw_re].ptr(),
            tw_im: self.keep[self.i_mel_tw_im].ptr(),
            bit_rev: self.keep[self.i_mel_bitrev].ptr(),
            unpack_re: self.keep[self.i_mel_up_re].ptr(),
            unpack_im: self.keep[self.i_mel_up_im].ptr(),
            fb: self.keep[self.i_mel_fb].ptr(),
            ranges: self.keep[self.i_mel_ranges].ptr(),
            pcm_lo: lo as i64,
            pcm_len: pcm.len() as i32,
            f0: f0 as i32,
            rows: rows as i32,
            _pad: 0,
        };
        let grid = [(rows as u32).div_ceil(8), 1, 1];
        unsafe {
            self.kernels.launch(
                "diar_mel_f16",
                &LaunchConfig::new(grid, [256, 1, 1], &self.stream),
                &mut a,
            )
        }
    }

    /// GPU log-mel + embedding projection for chunk `c`; returns `(mel_ms, embed_ms)`.
    fn embed_chunk_gpu(&self, pcm: &[f32], f0: usize, rows: usize, c: usize) -> Result<(f64, f64)> {
        let d = self.cfg.hidden;
        let embeds = self.embeds.as_ref().context("diariser embeddings buffer missing")?;
        let frames = rows / SUBSAMPLE;
        let ev0 = Event::new_timed(&self.ctx)?;
        let ev1 = Event::new_timed(&self.ctx)?;
        let ev2 = Event::new_timed(&self.ctx)?;
        ev0.record(&self.stream)?;
        self.launch_mel(pcm, f0, rows)?;
        ev1.record(&self.stream)?;
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.embed_w, self.i_mel, self.i_chunk_out, frames)?;
        let dst_off = (c * self.cfg.chunk_len * d * 2) as u64;
        copy_dtod_async(embeds.ptr() + dst_off, self.keep[self.i_chunk_out].ptr(), frames * d * 2, &self.stream)?;
        ev2.record(&self.stream)?;
        self.stream.synchronize()?;
        Ok((ev1.elapsed_ms(&ev0)? as f64, ev2.elapsed_ms(&ev1)? as f64))
    }

    /// Test helper: run the GPU log-mel over `rows` frames from `f0` and return f16 bits `[rows, 128]`.
    pub fn mel_chunk_f16_gpu(&self, pcm: &[f32], f0: usize, rows: usize) -> Result<Vec<u16>> {
        self.launch_mel(pcm, f0, rows)?;
        self.stream.synchronize()?;
        let mut out = vec![0u16; rows * N_MELS];
        self.keep[self.i_mel].read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn launch_step_body(&self, l: usize, n_valid: usize, only_kind: Option<&str>) -> Result<()> {
        let want = |k: &str| only_kind.map_or(true, |o| o == k);
        let embeds = self.embeds.as_ref().context("diariser embeddings buffer missing")?;
        let c = &self.cfg;
        let (l32, d32, ffn32) = (l as u32, c.hidden as u32, c.ffn as u32);
        let (h32, dh32, hh32) = (c.heads as u32, c.head_dim as u32, c.head_hidden as u32);
        let keys = if n_valid == l { 0 } else { n_valid as u32 };
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        if want("gather_ln") {
            let mut g = AsrOpArgs {
                b0: embeds.ptr(),
                b1: self.keep[self.i_silence].ptr(),
                b2: self.keep[self.i_src].ptr(),
                b3: self.keep[self.i_in_ln_w].ptr(),
                b4: self.keep[self.i_in_ln_b].ptr(),
                b5: self.keep[self.i_h].ptr(),
                a0: l32,
                a1: d32,
                f0: LN_EPS,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("diar_gather_ln_f32", &LaunchConfig::new([l32, 1, 1], [128, 1, 1], &self.stream), &mut g)?;
            }
        }

        for (li, ly) in self.layers.iter().enumerate() {
            if want("ln") {
                let mut ln1 = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[ly.ln1_w].ptr(),
                    b2: self.keep[ly.ln1_b].ptr(),
                    b3: self.keep[self.i_norm].ptr(),
                    b4: if li > 0 { self.keep[self.i_big2].ptr() } else { 0 },
                    b5: if li > 0 { self.keep[self.layers[li - 1].fc2_b].ptr() } else { 0 },
                    a0: d32,
                    a1: u32::from(li > 0),
                    f0: LN_EPS,
                    a2: l32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([l32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln1)?;
                }
            }
            if want("qkv_gemm") {
                launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &ly.qkv, self.i_norm, self.i_big1, l)?;
            }
            if want("rope_split") {
                let mut rp = AsrOpArgs {
                    b0: self.keep[self.i_big1].ptr(),
                    b1: self.keep[self.i_rope].ptr(),
                    b2: self.keep[self.i_q].ptr(),
                    b3: self.keep[self.i_k].ptr(),
                    b4: self.keep[self.i_v].ptr(),
                    a0: l32,
                    a1: h32,
                    a2: dh32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "diar_qkv_rope",
                        &LaunchConfig::new([(l32 * h32).div_ceil(4), 1, 1], [128, 1, 1], &self.stream),
                        &mut rp,
                    )?;
                }
            }
            if want("attn") {
                let mut att = AsrOpArgs {
                    b0: self.keep[self.i_q].ptr(),
                    b1: self.keep[self.i_k].ptr(),
                    b2: self.keep[self.i_v].ptr(),
                    b3: self.keep[self.i_attn].ptr(),
                    a0: l32,
                    a1: h32,
                    a3: keys,
                    f0: scale,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "asr_whisp_enc_attn_d64",
                        &LaunchConfig::new([l32.div_ceil(64), h32, 1], [128, 1, 1], &self.stream),
                        &mut att,
                    )?;
                }
            }
            if want("o_gemm") {
                launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &ly.o, self.i_attn, self.i_big2, l)?;
            }
            if want("ln") {
                let mut ln2 = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[ly.ln2_w].ptr(),
                    b2: self.keep[ly.ln2_b].ptr(),
                    b3: self.keep[self.i_norm].ptr(),
                    b4: self.keep[self.i_big2].ptr(),
                    b5: self.keep[ly.o_b].ptr(),
                    a0: d32,
                    a1: 1,
                    f0: LN_EPS,
                    a2: l32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([l32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln2)?;
                }
            }
            if want("fc1_gemm") {
                launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &ly.fc1, self.i_norm, self.i_big1, l)?;
            }
            if want("gelu") {
                let mut ge = AsrOpArgs {
                    b0: self.keep[self.i_big1].ptr(),
                    b1: self.keep[ly.fc1_b].ptr(),
                    a0: ffn32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "nt_pee_bias_gelu_erf_f16",
                        &LaunchConfig::new([(ffn32 / 4).div_ceil(256), l32, 1], [256, 1, 1], &self.stream),
                        &mut ge,
                    )?;
                }
            }
            if want("fc2_gemm") {
                launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &ly.fc2, self.i_big1, self.i_big2, l)?;
            }
        }

        let last_fc2_b = self.layers.last().unwrap().fc2_b;
        if want("final_ln") {
            let mut fln = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_fin_ln_w].ptr(),
                b2: self.keep[self.i_fin_ln_b].ptr(),
                b3: self.keep[self.i_norm].ptr(),
                b4: self.keep[self.i_big2].ptr(),
                b5: self.keep[last_fc2_b].ptr(),
                a0: d32,
                a1: 1,
                f0: LN_EPS,
                a2: l32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([l32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut fln)?;
            }
        }
        if want("proj_gemm") {
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.proj_w, self.i_norm, self.i_proj, l)?;
        }
        if want("im2col") {
            let mut im = AsrOpArgs {
                b0: self.keep[self.i_proj].ptr(),
                b1: self.keep[self.i_im2col].ptr(),
                b2: self.keep[self.i_proj_b].ptr(),
                a0: l32,
                a1: hh32,
                a2: 1,
                a3: 1,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "asr_whisp_im2col_f16",
                    &LaunchConfig::new([hh32.div_ceil(256), l32, 1], [256, 1, 1], &self.stream),
                    &mut im,
                )?;
            }
        }
        if want("conv_gemm") {
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.conv_w, self.i_im2col, self.i_up, l)?;
        }
        if want("conv_bias_relu") {
            let up32 = (SUBSAMPLE as u32) * hh32;
            let mut br = AsrOpArgs {
                b0: self.keep[self.i_up].ptr(),
                b1: self.keep[self.i_conv_b].ptr(),
                a0: up32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "nt_pee_bias_relu_f16",
                    &LaunchConfig::new([up32.div_ceil(64), l32, 1], [64, 1, 1], &self.stream),
                    &mut br,
                )?;
            }
        }
        if want("dense_gemm") {
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.dense_w, self.i_up, self.i_dense, SUBSAMPLE * l)?;
        }
        if want("head_out") {
            let mut ho = AsrOpArgs {
                b0: self.keep[self.i_dense].ptr(),
                b1: self.keep[self.i_dense_b].ptr(),
                b2: self.keep[self.i_out_w].ptr(),
                b3: self.keep[self.i_out_b].ptr(),
                b4: self.keep[self.i_logits].ptr(),
                b5: self.keep[self.i_probs].ptr(),
                a0: l32,
                a1: hh32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("diar_head_out_f32", &LaunchConfig::new([l32, 1, 1], [256, 1, 1], &self.stream), &mut ho)?;
            }
        }
        Ok(())
    }

    /// Runs one step over `sources` (frame ids or `SILENCE`). Rows `n_valid..L` are key-masked.
    pub fn run_step(&mut self, sources: &[i32], n_valid: usize) -> Result<StepOut> {
        let l = sources.len();
        let max_l = self.cfg.max_step_frames();
        ensure!(self.embeds.is_some() && self.n_enc > 0, "run_step without a successful embed");
        ensure!((1..=max_l).contains(&l), "step of {l} rows (1..={max_l} supported)");
        ensure!((1..=l).contains(&n_valid), "{n_valid} valid rows of a {l}-row step");
        for (i, &s) in sources.iter().enumerate() {
            let ok = s == SILENCE || (s >= 0 && (s as usize) < if i < n_valid { self.n_enc_valid } else { self.n_enc });
            if !ok {
                bail!("step row {i}: source {s} out of range ({} frames, {} real)", self.n_enc, self.n_enc_valid);
            }
        }
        self.keep[self.i_src].write(0, bytemuck::cast_slice(sources))?;
        let key = (l, n_valid);
        if !self.step_graphs.contains_key(&key) {
            if self.step_graphs.len() >= MAX_GRAPHS {
                if let Some(old) = self.step_graphs.keys().copied().find(|&(kl, _)| kl != max_l) {
                    self.step_graphs.remove(&old);
                }
            }
            let cap = Graph::begin_capture_relaxed(&self.stream)?;
            self.launch_step_body(l, n_valid, None)?;
            let ge = cap.end()?.instantiate(0)?;
            ge.upload(&self.stream)?;
            self.step_graphs.insert(key, ge);
        }
        self.step_graphs[&key].launch(&self.stream)?;
        self.stream.synchronize()?;
        let mut logits = vec![[0f32; N_SPK]; SUBSAMPLE * l];
        let mut probs = vec![[0f32; N_SPK]; l];
        self.keep[self.i_logits].read(0, bytemuck::cast_slice_mut(&mut logits))?;
        self.keep[self.i_probs].read(0, bytemuck::cast_slice_mut(&mut probs))?;
        Ok(StepOut { probs80: probs, logits10: logits })
    }

    /// Profiles one step of `l` rows by op kind using CUDA events over captured graphs.
    pub fn profile_step(&mut self, l: usize) -> Result<StepProfile> {
        const REPS: usize = 15;
        const KINDS: &[&str] = &[
            "gather_ln",
            "ln",
            "qkv_gemm",
            "rope_split",
            "attn",
            "o_gemm",
            "fc1_gemm",
            "gelu",
            "fc2_gemm",
            "final_ln",
            "proj_gemm",
            "im2col",
            "conv_gemm",
            "conv_bias_relu",
            "dense_gemm",
            "head_out",
        ];
        let max_l = self.cfg.max_step_frames();
        ensure!((1..=max_l).contains(&l), "step of {l} rows (1..={max_l} supported)");
        ensure!(self.embeds.is_some() && self.n_enc > 0, "profile_step without a successful embed");
        self.keep[self.i_src].write(0, bytemuck::cast_slice(&vec![SILENCE; l]))?;

        let ev0 = Event::new_timed(&self.ctx)?;
        let ev1 = Event::new_timed(&self.ctx)?;
        let time_graph = |ge: &GraphExec| -> Result<f64> {
            ge.launch(&self.stream)?;
            self.stream.synchronize()?;
            let mut ms = Vec::with_capacity(REPS);
            for _ in 0..REPS {
                ev0.record(&self.stream)?;
                ge.launch(&self.stream)?;
                ev1.record(&self.stream)?;
                ev1.synchronize()?;
                ms.push(ev1.elapsed_ms(&ev0)? as f64);
            }
            ms.sort_by(f64::total_cmp);
            Ok(ms[REPS / 2])
        };

        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_step_body(l, l, None)?;
        let whole = cap.end()?.instantiate(0)?;
        whole.upload(&self.stream)?;
        let step_ms = time_graph(&whole)?;

        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_step_body(1, 1, Some("gather_ln"))?;
        let trivial = cap.end()?.instantiate(0)?;
        trivial.upload(&self.stream)?;
        let baseline_ms = time_graph(&trivial)?;

        let mut kinds = Vec::with_capacity(KINDS.len());
        for &kind in KINDS {
            let cap = Graph::begin_capture_relaxed(&self.stream)?;
            self.launch_step_body(l, l, Some(kind))?;
            let ge = cap.end()?.instantiate(0)?;
            ge.upload(&self.stream)?;
            kinds.push((kind.to_string(), (time_graph(&ge)? - baseline_ms).max(0.0)));
        }
        Ok(StepProfile { l, step_ms, baseline_ms, kinds })
    }

    /// Offline diarisation of a whole 16 kHz mono recording, overlapping per-chunk CPU log-mel
    /// extraction + F16 packing with the previous GPU step.
    pub fn diarize(&mut self, pcm: &[f32], opts: &DiarOptions) -> Result<DiarResult> {
        let t0 = Instant::now();
        let mut timing = DiarTiming { audio_s: pcm.len() as f64 / 16_000.0, ..Default::default() };
        let n = mel_frame_count(pcm.len());
        if n == 0 {
            timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok(finalize(Vec::new(), opts, timing));
        }
        let info = self.begin_embed(pcm.len())?;
        let (n_enc, chunk, right) = (info.n_enc, self.cfg.chunk_len, self.cfg.right_ctx);
        let last_is_pad = info.n_enc_valid < n_enc;
        let chunk_mel = chunk * SUBSAMPLE;
        let mel_span = |c: usize| (c * chunk_mel, chunk_mel.min(n_enc * SUBSAMPLE - c * chunk_mel));
        let mut embedded = 0;
        let mut cache = SpeakerCache::new(&self.cfg);
        let mut probs: Vec<[f32; N_SPK]> = Vec::with_capacity(SUBSAMPLE * n_enc);

        for start in (0..n_enc).step_by(chunk) {
            let end = (start + chunk).min(n_enc);
            let ctx_end = (end + right).min(n_enc);
            while embedded < ctx_end.div_ceil(chunk) {
                let (f0, rows) = mel_span(embedded);
                let (mel_ms, embed_ms) = self.embed_chunk_gpu(pcm, f0, rows, embedded)?;
                timing.mel_ms += mel_ms;
                timing.embed_ms += embed_ms;
                embedded += 1;
            }
            self.n_enc = (embedded * chunk).min(n_enc);
            self.n_enc_valid = if self.n_enc == n_enc { info.n_enc_valid } else { self.n_enc };
            let mut sources = cache.step_sources();
            let cached = sources.len();
            sources.extend((start..ctx_end).map(|k| k as i32));
            let l = sources.len();
            let n_valid = if last_is_pad && ctx_end == n_enc { l - 1 } else { l };
            let t = Instant::now();
            let out = self.run_step(&sources, n_valid);
            timing.steps_ms += t.elapsed().as_secs_f64() * 1e3;
            let mut out = out?;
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
        probs.truncate(n);
        timing.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(finalize(probs, opts, timing))
    }
}
