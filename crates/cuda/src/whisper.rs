//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) single-GPU (`TP=1`) inference engine
//! for **OpenAI Whisper** (`whisper`: Large v3 & Large v3 Turbo).
//!
//! - Loads official HuggingFace `model.safetensors` directly with on-the-fly quantization
//!   (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, plus `<enc>:<dec>` mixes like `hybrid_q4`)
//!   and `.asrc` packed weight disk caching (`LUNATIC_ASR_CACHE_DIR`).
//! - Uses double-buffered `cp.async.cg` `HMMA.16816.F32.F16` encoder GEMMs and double-buffered
//!   register-only-softmax Tensor-Core FlashAttention-2 (`asr_whisp_enc_attn_d64`, `BQ=64, BK=32`).
//! - Captures encoder (per `t_enc`), 3-token prompt prefill, and batched `K=4` autoregressive
//!   decode into native CUDA Graphs (`GraphExec`), with fused attention-to-`Q8_0` quantization
//!   and bias-fused pure `__dp4a` `L2::256B` decoder GEMVs.

use anyhow::{bail, ensure, Result};
use half::f16;
use model::asr_cache::Cache;
use model::cohere_asr::{CohereQuant, CohereTiming, WeightFmt};
use model::safetensors::Safetensors;
use model::whisper::{
    finalize_whisper_chunk, has_token_repeat_loop, WhisperChunkStats, WhisperConfig,
    WhisperFilterOptions, WhisperMelFrontend, WhisperTokenizer, WHISPER_CHUNK_FRAMES,
    WHISPER_CHUNK_SAMPLES, WHISPER_SAMPLE_RATE,
};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::cohere_asr::{
    alloc_buf, launch_asr_gemm, resolve_asr_device, upload_asr_mat_cached, upload_f32_buf, upload_u16_buf,
    AsrMat,
};
use crate::params::AsrOpArgs;
use crate::runtime::{Context, DeviceBuffer, Event, Graph, GraphExec, Kernels, LaunchConfig, Stream};

const DEC_BATCH_K: usize = 4;
const PROMPT_LEN_FIXED: usize = 4;
// 16 splits = 320 CTAs for 20 heads: 4 blocks/SM on sm_89 (128 SMs) while the 64-thread reduce kernel
// keeps the larger combine cheap. Measured on RTX 4090: 7.94 -> 5.23 us per layer (8 -> 16).
const CROSS_ATTN_SPLITS: usize = 16;

fn reorder_conv1d_k3(raw: &[f32], c_out: usize, c_in: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c_out * 3 * c_in];
    for o in 0..c_out {
        for c in 0..c_in {
            for k in 0..3 {
                out[o * (3 * c_in) + k * c_in + c] = raw[(o * c_in + c) * 3 + k];
            }
        }
    }
    out
}

fn concat_f32(st: &Safetensors, names: &[String]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for n in names {
        out.extend_from_slice(&st.read_f32(n)?);
    }
    Ok(out)
}

struct EncLayerBufs {
    ln1_w: usize,
    ln1_b: usize,
    qkv: AsrMat,
    q_b: usize,
    v_b: usize,
    o_proj: AsrMat,
    o_b: usize,

    ln2_w: usize,
    ln2_b: usize,
    fc1: AsrMat,
    fc1_b: usize,
    fc2: AsrMat,
    fc2_b: usize,
}

struct DecLayerBufs {
    ln1_w: usize,
    ln1_b: usize,
    self_qkv: AsrMat,
    self_qkv_b: usize,
    self_o: AsrMat,
    self_o_b: usize,

    ln2_w: usize,
    ln2_b: usize,
    cross_q: AsrMat,
    cross_q_b: usize,
    cross_kv: AsrMat,
    cross_v_b: usize,
    cross_o: AsrMat,
    cross_o_b: usize,

    ln3_w: usize,
    ln3_b: usize,
    fc1: AsrMat,
    fc1_b: usize,
    fc2: AsrMat,
    fc2_b: usize,

    self_k_cache: usize,
    self_v_cache: usize,
    cross_k_cache: usize,
    cross_v_cache: usize,
}

pub struct WhisperCuda {
    pub cfg: WhisperConfig,
    pub tok: WhisperTokenizer,
    pub mel: WhisperMelFrontend,
    pub quant: CohereQuant,
    pub gpu_mem_bytes: u64,
    pub device_name: String,

    _ctx: Context,
    stream: Stream,
    kernels: Kernels,
    keep: Vec<DeviceBuffer>,
    conv1_w: AsrMat,
    i_conv1_b: usize,
    conv2_w: AsrMat,
    i_conv2_b: usize,
    i_enc_pos: usize,
    enc_layers: Vec<EncLayerBufs>,
    i_enc_ln_w: usize,
    i_enc_ln_b: usize,
    dec_layers: Vec<DecLayerBufs>,
    i_dec_ln_w: usize,
    i_dec_ln_b: usize,
    i_dec_pos: usize,
    i_embed_f16: usize,
    lm_head: AsrMat,

    // Encoder scratch
    i_mel_in: usize,
    i_enc_big1: usize,
    i_enc_big2: usize,
    i_enc_h: usize,
    i_enc_norm: usize,
    i_enc_q: usize,
    i_enc_k: usize,
    i_enc_v: usize,
    i_enc_attn_o: usize,

    // Decoder scratch & state
    i_state: usize,
    i_prompt_buf: usize,
    i_out_toks: usize,
    i_dec_h: usize,
    i_dec_x: usize,
    i_dec_q8: usize,
    q8_ds_off: usize,
    i_dec_qkv: usize,
    i_dec_attn: usize,
    i_dec_sub: usize,
    i_dec_ffn: usize,
    i_dec_logits: usize,
    i_cross_part: usize,

    enc_graphs: HashMap<usize, GraphExec>,
    dec_prompt_graph: Option<GraphExec>,
    dec_batch_graph: Option<GraphExec>,
}

impl WhisperCuda {
    pub fn load(dir: &Path, quant: CohereQuant, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = WhisperConfig::from_dir(dir)?;
        ensure!(cfg.head_dim == 64, "WhisperCuda expects head_dim=64, got {}", cfg.head_dim);
        ensure!(cfg.d_model % 32 == 0 && cfg.enc_ffn_dim % 32 == 0 && cfg.dec_ffn_dim % 32 == 0);
        let tok = WhisperTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;
        let mel = WhisperMelFrontend::new(cfg.num_mel_bins);
        let variant = format!("whisper-{:?}-{:?}", quant.enc, quant.dec);
        let mut cache = Cache::open(dir, &st, &variant);

        let d_m = cfg.d_model;
        let t_enc = cfg.max_source_positions; // 1500
        let t_mel = WHISPER_CHUNK_FRAMES;     // 3000

        let mut keep = Vec::new();
        let i_dummy = alloc_buf(&mut keep, &ctx, 64)?;

        // 1. Stem conv1 & conv2 (keep F16 for acoustic precision)
        let conv1_w = upload_asr_mat_cached(
            &mut keep, &ctx, &mut cache, i_dummy, "enc.conv1", d_m, 3 * cfg.num_mel_bins, WeightFmt::F16,
            || Ok(reorder_conv1d_k3(&st.read_f32("model.encoder.conv1.weight")?, d_m, cfg.num_mel_bins)),
        )?;
        let i_conv1_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("model.encoder.conv1.bias")?)?;
        let conv2_w = upload_asr_mat_cached(
            &mut keep, &ctx, &mut cache, i_dummy, "enc.conv2", d_m, 3 * d_m, WeightFmt::F16,
            || Ok(reorder_conv1d_k3(&st.read_f32("model.encoder.conv2.weight")?, d_m, d_m)),
        )?;
        let i_conv2_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("model.encoder.conv2.bias")?)?;
        let enc_pos_f16: Vec<u16> = st.read_f32("model.encoder.embed_positions.weight")?
            .iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_enc_pos = upload_u16_buf(&mut keep, &ctx, &enc_pos_f16)?;

        // 2. Encoder layers (32L)
        let mut enc_layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("model.encoder.layers.{l}");
            let qkv = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.qkv"), 3 * d_m, d_m, quant.enc,
                || concat_f32(&st, &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ]),
            )?;
            let o_proj = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.o"), d_m, d_m, quant.enc,
                || st.read_f32(&format!("{p}.self_attn.out_proj.weight")),
            )?;
            let fc1 = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.fc1"), cfg.enc_ffn_dim, d_m, quant.enc,
                || st.read_f32(&format!("{p}.fc1.weight")),
            )?;
            let fc2 = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("e{l}.fc2"), d_m, cfg.enc_ffn_dim, quant.enc,
                || st.read_f32(&format!("{p}.fc2.weight")),
            )?;
            enc_layers.push(EncLayerBufs {
                ln1_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn_layer_norm.weight"))?)?,
                ln1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn_layer_norm.bias"))?)?,
                qkv,
                q_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.q_proj.bias"))?)?,
                v_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.v_proj.bias"))?)?,
                o_proj,
                o_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.out_proj.bias"))?)?,
                ln2_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.final_layer_norm.weight"))?)?,
                ln2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.final_layer_norm.bias"))?)?,
                fc1,
                fc1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.fc1.bias"))?)?,
                fc2,
                fc2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.fc2.bias"))?)?,
            });
        }
        let i_enc_ln_w = upload_f32_buf(&mut keep, &ctx, &st.read_f32("model.encoder.layer_norm.weight")?)?;
        let i_enc_ln_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("model.encoder.layer_norm.bias")?)?;

        // 3. Decoder layers (4L Turbo / 32L Full)
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        let self_kv_bytes = cfg.dec_heads * cfg.max_target_positions * cfg.head_dim * 2;
        let cross_kv_bytes = cfg.dec_heads * t_enc * cfg.head_dim * 2;
        for l in 0..cfg.dec_layers {
            let p = format!("model.decoder.layers.{l}");
            let self_qkv = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.sqkv"), 3 * d_m, d_m, quant.dec,
                || concat_f32(&st, &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ]),
            )?;
            let mut sqkv_b = Vec::with_capacity(3 * d_m);
            sqkv_b.extend_from_slice(&st.read_f32(&format!("{p}.self_attn.q_proj.bias"))?);
            sqkv_b.resize(2 * d_m, 0.0f32); // k_proj has no bias
            sqkv_b.extend_from_slice(&st.read_f32(&format!("{p}.self_attn.v_proj.bias"))?);
            let self_qkv_b = upload_f32_buf(&mut keep, &ctx, &sqkv_b)?;
            let self_o = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.so"), d_m, d_m, quant.dec,
                || st.read_f32(&format!("{p}.self_attn.out_proj.weight")),
            )?;
            let cross_q = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.cq"), d_m, d_m, quant.dec,
                || st.read_f32(&format!("{p}.encoder_attn.q_proj.weight")),
            )?;
            let cross_kv = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.ckv"), 2 * d_m, d_m, WeightFmt::F16,
                || concat_f32(&st, &[
                    format!("{p}.encoder_attn.k_proj.weight"),
                    format!("{p}.encoder_attn.v_proj.weight"),
                ]),
            )?;
            let cross_o = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.co"), d_m, d_m, quant.dec,
                || st.read_f32(&format!("{p}.encoder_attn.out_proj.weight")),
            )?;
            let fc1 = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.fc1"), cfg.dec_ffn_dim, d_m, quant.dec,
                || st.read_f32(&format!("{p}.fc1.weight")),
            )?;
            let fc2 = upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, &format!("d{l}.fc2"), d_m, cfg.dec_ffn_dim, quant.dec,
                || st.read_f32(&format!("{p}.fc2.weight")),
            )?;
            dec_layers.push(DecLayerBufs {
                ln1_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn_layer_norm.weight"))?)?,
                ln1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn_layer_norm.bias"))?)?,
                self_qkv,
                self_qkv_b,
                self_o,
                self_o_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.self_attn.out_proj.bias"))?)?,
                ln2_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.encoder_attn_layer_norm.weight"))?)?,
                ln2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.encoder_attn_layer_norm.bias"))?)?,
                cross_q,
                cross_q_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.encoder_attn.q_proj.bias"))?)?,
                cross_kv,
                cross_v_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.encoder_attn.v_proj.bias"))?)?,
                cross_o,
                cross_o_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.encoder_attn.out_proj.bias"))?)?,
                ln3_w: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.final_layer_norm.weight"))?)?,
                ln3_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.final_layer_norm.bias"))?)?,
                fc1,
                fc1_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.fc1.bias"))?)?,
                fc2,
                fc2_b: upload_f32_buf(&mut keep, &ctx, &st.read_f32(&format!("{p}.fc2.bias"))?)?,
                self_k_cache: alloc_buf(&mut keep, &ctx, self_kv_bytes)?,
                self_v_cache: alloc_buf(&mut keep, &ctx, self_kv_bytes)?,
                cross_k_cache: alloc_buf(&mut keep, &ctx, cross_kv_bytes)?,
                cross_v_cache: alloc_buf(&mut keep, &ctx, cross_kv_bytes)?,
            });
        }
        let i_dec_ln_w = upload_f32_buf(&mut keep, &ctx, &st.read_f32("model.decoder.layer_norm.weight")?)?;
        let i_dec_ln_b = upload_f32_buf(&mut keep, &ctx, &st.read_f32("model.decoder.layer_norm.bias")?)?;
        let dec_pos_f16: Vec<u16> = st.read_f32("model.decoder.embed_positions.weight")?
            .iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_dec_pos = upload_u16_buf(&mut keep, &ctx, &dec_pos_f16)?;

        let emb_f16_w = upload_asr_mat_cached(
            &mut keep, &ctx, &mut cache, i_dummy, "dec.emb_f16", cfg.vocab_size, d_m, WeightFmt::F16,
            || st.read_f32("model.decoder.embed_tokens.weight"),
        )?;
        let i_embed_f16 = emb_f16_w.ci;
        let lm_head = if quant.dec == WeightFmt::F16 {
            emb_f16_w
        } else {
            upload_asr_mat_cached(
                &mut keep, &ctx, &mut cache, i_dummy, "dec.lm_head", cfg.vocab_size, d_m, quant.dec,
                || st.read_f32("model.decoder.embed_tokens.weight"),
            )?
        };
        cache.finish();

        // 4. Scratch buffers (lifetime-aliased between conv stem & encoder layers)
        let i_mel_in = alloc_buf(&mut keep, &ctx, t_mel * cfg.num_mel_bins * 4)?;
        let big1_bytes = (t_enc * cfg.enc_ffn_dim * 2)
            .max(t_mel * d_m * 2)
            .max(t_enc * 3 * d_m * 2);
        let big2_bytes = (t_enc * 3 * d_m * 2).max(t_mel * 3 * cfg.num_mel_bins * 2);
        let i_enc_big1 = alloc_buf(&mut keep, &ctx, big1_bytes)?;
        let i_enc_big2 = alloc_buf(&mut keep, &ctx, big2_bytes)?;
        let i_enc_h = alloc_buf(&mut keep, &ctx, t_enc * d_m * 4)?;
        let i_enc_norm = alloc_buf(&mut keep, &ctx, t_enc * d_m * 2)?;
        let i_enc_q = alloc_buf(&mut keep, &ctx, t_enc * d_m * 2)?;
        let i_enc_k = alloc_buf(&mut keep, &ctx, t_enc * d_m * 2)?;
        let i_enc_v = alloc_buf(&mut keep, &ctx, t_enc * d_m * 2)?;
        let i_enc_attn_o = alloc_buf(&mut keep, &ctx, t_enc * d_m * 2)?;

        let i_state = alloc_buf(&mut keep, &ctx, 16)?;
        let i_prompt_buf = alloc_buf(&mut keep, &ctx, 64)?;
        // Layout: [0..K] token ids, [K..2*K] f32 logprobs, [2*K] f32 no_speech_prob.
        let i_out_toks = alloc_buf(&mut keep, &ctx, 64)?;
        let i_dec_h = alloc_buf(&mut keep, &ctx, d_m * 4)?;
        let i_dec_x = alloc_buf(&mut keep, &ctx, d_m * 4)?;
        let max_q8 = cfg.dec_ffn_dim.max(d_m);
        let q8_ds_off = max_q8.next_multiple_of(256);
        let i_dec_q8 = alloc_buf(&mut keep, &ctx, q8_ds_off + (max_q8 / 32) * 8)?;
        let i_dec_qkv = alloc_buf(&mut keep, &ctx, 3 * d_m * 4)?;
        let i_dec_attn = alloc_buf(&mut keep, &ctx, d_m * 4)?;
        let i_dec_sub = alloc_buf(&mut keep, &ctx, d_m * 4)?;
        let i_dec_ffn = alloc_buf(&mut keep, &ctx, cfg.dec_ffn_dim * 4)?;
        let i_dec_logits = alloc_buf(&mut keep, &ctx, cfg.vocab_size * 4)?;
        let i_cross_part = alloc_buf(&mut keep, &ctx, cfg.dec_heads * CROSS_ATTN_SPLITS * 66 * 4)?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        let mut engine = Self {
            cfg, tok, mel, quant, gpu_mem_bytes, device_name: device_name.clone(),
            _ctx: ctx, stream, kernels, keep, conv1_w, i_conv1_b, conv2_w, i_conv2_b, i_enc_pos,
            enc_layers, i_enc_ln_w, i_enc_ln_b, dec_layers, i_dec_ln_w, i_dec_ln_b, i_dec_pos,
            i_embed_f16, lm_head,
            i_mel_in, i_enc_big1, i_enc_big2, i_enc_h, i_enc_norm, i_enc_q, i_enc_k, i_enc_v, i_enc_attn_o,
            i_state, i_prompt_buf, i_out_toks, i_dec_h, i_dec_x, i_dec_q8, q8_ds_off,
            i_dec_qkv, i_dec_attn, i_dec_sub, i_dec_ffn, i_dec_logits, i_cross_part,
            enc_graphs: HashMap::new(),
            dec_prompt_graph: None,
            dec_batch_graph: None,
        };
        engine.capture_decoder_graphs()?;
        eprintln!(
            "WhisperCuda loaded ({device_name} {}, TP=1): {}L enc + {}L dec (d={}) [{:?}] {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(), engine.cfg.enc_layers, engine.cfg.dec_layers, d_m,
            quant, gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(engine)
    }

    #[inline]
    fn dec_sa_ptr(&self) -> u64 {
        self.keep[self.i_dec_q8].ptr() + self.q8_ds_off as u64
    }

    fn launch_dec_gemv(&self, w: &AsrMat, x_f32: usize, out_buf: usize, bias_opt: Option<usize>) -> Result<()> {
        let gx = (w.rows as u32).div_ceil(8);
        let bias_ptr = bias_opt.map_or(0u64, |i| self.keep[i].ptr());
        let (kname, mut args) = match w.fmt {
            WeightFmt::F16 => (
                "asr_dec_gemv_f16",
                AsrOpArgs {
                    b0: self.keep[w.ci].ptr(),
                    b1: self.keep[x_f32].ptr(),
                    b2: self.keep[out_buf].ptr(),
                    b3: bias_ptr,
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
                    b3: bias_ptr,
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
                    b5: bias_ptr,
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
                    b5: bias_ptr,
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
                    b5: bias_ptr,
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
                    b5: bias_ptr,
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
        let d32 = self.cfg.d_model as u32;
        let n_h = self.cfg.dec_heads as u32;
        let ffn32 = self.cfg.dec_ffn_dim as u32;
        let ln_eps = 1e-5f32;
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        for l in 0..self.cfg.dec_layers {
            let dl = &self.dec_layers[l];
            let mut ln1 = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[dl.ln1_w].ptr(),
                b2: self.keep[dl.ln1_b].ptr(),
                b3: self.keep[self.i_dec_x].ptr(),
                b4: self.keep[self.i_dec_q8].ptr(),
                b5: self.dec_sa_ptr(),
                b6: self.keep[self.i_dec_sub].ptr(),
                a0: d32, a1: u32::from(l > 0), a2: want_q8, f0: ln_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_layernorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ln1)?; }
            self.launch_dec_gemv(&dl.self_qkv, self.i_dec_x, self.i_dec_qkv, Some(dl.self_qkv_b))?;

            let mut sa = AsrOpArgs {
                b0: self.keep[self.i_dec_qkv].ptr(),
                b1: self.keep[dl.self_k_cache].ptr(),
                b2: self.keep[dl.self_v_cache].ptr(),
                b3: self.keep[self.i_state].ptr(),
                b4: if want_q8 != 0 { self.keep[self.i_dec_q8].ptr() } else { self.keep[self.i_dec_attn].ptr() },
                a0: self.cfg.max_target_positions as u32, a1: d32, a2: ds_off_u32, f0: attn_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_self_attn_d64", &LaunchConfig::new([n_h, 1, 1], [128, 1, 1], &self.stream), &mut sa)?; }
            self.launch_dec_gemv(&dl.self_o, self.i_dec_attn, self.i_dec_sub, Some(dl.self_o_b))?;

            let mut ln2 = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[dl.ln2_w].ptr(),
                b2: self.keep[dl.ln2_b].ptr(),
                b3: self.keep[self.i_dec_x].ptr(),
                b4: self.keep[self.i_dec_q8].ptr(),
                b5: self.dec_sa_ptr(),
                b6: self.keep[self.i_dec_sub].ptr(),
                a0: d32, a1: 1, a2: want_q8, f0: ln_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_layernorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ln2)?; }
            self.launch_dec_gemv(&dl.cross_q, self.i_dec_x, self.i_dec_qkv, Some(dl.cross_q_b))?;

            let mut ca_s1 = AsrOpArgs {
                b0: self.keep[self.i_dec_qkv].ptr(),
                b1: self.keep[dl.cross_k_cache].ptr(),
                b2: self.keep[dl.cross_v_cache].ptr(),
                b3: self.keep[self.i_state].ptr(),
                b4: self.keep[self.i_cross_part].ptr(),
                a0: CROSS_ATTN_SPLITS as u32, f0: attn_scale,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "asr_whisp_dec_cross_attn_d64_split",
                    &LaunchConfig::new([n_h, CROSS_ATTN_SPLITS as u32, 1], [128, 1, 1], &self.stream),
                    &mut ca_s1,
                )?;
            }
            let mut ca_s2 = AsrOpArgs {
                b0: self.keep[self.i_cross_part].ptr(),
                b1: if want_q8 != 0 { self.keep[self.i_dec_q8].ptr() } else { self.keep[self.i_dec_attn].ptr() },
                a0: CROSS_ATTN_SPLITS as u32, a1: ds_off_u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "asr_whisp_dec_cross_attn_d64_reduce",
                    &LaunchConfig::new([n_h, 1, 1], [64, 1, 1], &self.stream),
                    &mut ca_s2,
                )?;
            }
            self.launch_dec_gemv(&dl.cross_o, self.i_dec_attn, self.i_dec_sub, Some(dl.cross_o_b))?;

            let mut ln3 = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[dl.ln3_w].ptr(),
                b2: self.keep[dl.ln3_b].ptr(),
                b3: self.keep[self.i_dec_x].ptr(),
                b4: self.keep[self.i_dec_q8].ptr(),
                b5: self.dec_sa_ptr(),
                b6: self.keep[self.i_dec_sub].ptr(),
                a0: d32, a1: 1, a2: want_q8, f0: ln_eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_layernorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ln3)?; }
            // Fold fc1 bias into `asr_whisp_dec_bias_gelu_q8`
            self.launch_dec_gemv(&dl.fc1, self.i_dec_x, self.i_dec_ffn, None)?;
            let mut bg = AsrOpArgs {
                b0: self.keep[self.i_dec_ffn].ptr(),
                b1: self.keep[dl.fc1_b].ptr(),
                b2: self.keep[self.i_dec_q8].ptr(),
                b3: self.dec_sa_ptr(),
                a0: ffn32, a1: want_q8, a2: 1,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_bias_gelu_q8", &LaunchConfig::new([ffn32.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut bg)?; }
            self.launch_dec_gemv(&dl.fc2, self.i_dec_ffn, self.i_dec_sub, Some(dl.fc2_b))?;
        }
        Ok(())
    }

    fn launch_dec_prompt_prefill(&self) -> Result<()> {
        let d32 = self.cfg.d_model as u32;
        let emb_gx = d32.div_ceil(256);
        let want_q8 = u32::from(matches!(
            self.quant.dec,
            WeightFmt::Q8_0 | WeightFmt::Q5_0 | WeightFmt::Q4_1 | WeightFmt::Q4_0
        ));
        let no_speech_id = self.tok.no_speech_token_id().filter(|&id| (id as usize) < self.cfg.vocab_size);
        for p_idx in 0..(PROMPT_LEN_FIXED - 1) {
            let mut ea = AsrOpArgs {
                b0: self.keep[self.i_embed_f16].ptr(),
                b1: self.keep[self.i_dec_pos].ptr(),
                b2: self.keep[self.i_state].ptr(),
                b3: self.keep[self.i_dec_h].ptr(),
                b4: self.keep[self.i_prompt_buf].ptr(),
                a0: d32, a1: p_idx as u32, a2: 1,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_embed", &LaunchConfig::new([emb_gx, 1, 1], [256, 1, 1], &self.stream), &mut ea)?; }
            self.launch_dec_layer_body()?;
            if p_idx == 0 {
                if let Some(ns_id) = no_speech_id {
                    let mut dln = AsrOpArgs {
                        b0: self.keep[self.i_dec_h].ptr(),
                        b1: self.keep[self.i_dec_ln_w].ptr(),
                        b2: self.keep[self.i_dec_ln_b].ptr(),
                        b3: self.keep[self.i_dec_x].ptr(),
                        b4: self.keep[self.i_dec_q8].ptr(),
                        b5: self.dec_sa_ptr(),
                        b6: self.keep[self.i_dec_sub].ptr(),
                        a0: d32, a1: 1, a2: want_q8, f0: 1e-5,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("asr_whisp_dec_layernorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut dln)?; }
                    self.launch_dec_gemv(&self.lm_head, self.i_dec_x, self.i_dec_logits, None)?;
                    let mut am = AsrOpArgs {
                        b0: self.keep[self.i_dec_logits].ptr(),
                        b1: self.keep[self.i_state].ptr(),
                        b2: self.keep[self.i_out_toks].ptr(),
                        a0: self.cfg.vocab_size as u32,
                        a1: 0,
                        a2: 0,
                        a3: (2 * DEC_BATCH_K) as u32,
                        a4: ns_id + 1,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("asr_cohere_dec_argmax", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut am)?; }
                }
            }
        }
        Ok(())
    }

    fn launch_dec_batch(&self) -> Result<()> {
        let d32 = self.cfg.d_model as u32;
        let emb_gx = d32.div_ceil(256);
        let want_q8 = u32::from(matches!(
            self.quant.dec,
            WeightFmt::Q8_0 | WeightFmt::Q5_0 | WeightFmt::Q4_1 | WeightFmt::Q4_0
        ));
        for slot in 0..DEC_BATCH_K {
            let mut ea = AsrOpArgs {
                b0: self.keep[self.i_embed_f16].ptr(),
                b1: self.keep[self.i_dec_pos].ptr(),
                b2: self.keep[self.i_state].ptr(),
                b3: self.keep[self.i_dec_h].ptr(),
                b4: self.keep[self.i_prompt_buf].ptr(),
                a0: d32, a1: 0, a2: 0,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_embed", &LaunchConfig::new([emb_gx, 1, 1], [256, 1, 1], &self.stream), &mut ea)?; }
            self.launch_dec_layer_body()?;

            let mut dln = AsrOpArgs {
                b0: self.keep[self.i_dec_h].ptr(),
                b1: self.keep[self.i_dec_ln_w].ptr(),
                b2: self.keep[self.i_dec_ln_b].ptr(),
                b3: self.keep[self.i_dec_x].ptr(),
                b4: self.keep[self.i_dec_q8].ptr(),
                b5: self.dec_sa_ptr(),
                b6: self.keep[self.i_dec_sub].ptr(),
                a0: d32, a1: 1, a2: want_q8, f0: 1e-5,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_dec_layernorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut dln)?; }
            self.launch_dec_gemv(&self.lm_head, self.i_dec_x, self.i_dec_logits, None)?;

            let mut am = AsrOpArgs {
                b0: self.keep[self.i_dec_logits].ptr(),
                b1: self.keep[self.i_state].ptr(),
                b2: self.keep[self.i_out_toks].ptr(),
                a0: self.cfg.vocab_size as u32,
                a1: 1,
                a2: slot as u32,
                a3: (DEC_BATCH_K + slot) as u32,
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

    fn launch_encoder(&self, t_enc: usize) -> Result<()> {
        let d32 = self.cfg.d_model as u32;
        let t_enc32 = t_enc as u32;
        let t_mel = t_enc * 2;
        let t_mel32 = t_mel as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.head_dim as u32;
        let ffn32 = self.cfg.enc_ffn_dim as u32;
        let ln_eps = 1e-5f32;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        // 1. Conv1 + GELU -> Conv2 + GELU + embed_positions -> i_enc_h
        let mut im1 = AsrOpArgs {
            b0: self.keep[self.i_mel_in].ptr(),
            b1: self.keep[self.i_enc_big2].ptr(),
            a0: t_mel32, a1: self.cfg.num_mel_bins as u32, a2: 1, a3: 0,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_im2col_f16", &LaunchConfig::new([(self.cfg.num_mel_bins as u32).div_ceil(256), t_mel32, 1], [256, 1, 1], &self.stream), &mut im1)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.conv1_w, self.i_enc_big2, self.i_enc_big1, t_mel)?;
        let mut bg1 = AsrOpArgs {
            b0: self.keep[self.i_enc_big1].ptr(),
            b1: self.keep[self.i_conv1_b].ptr(),
            a0: d32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_bias_gelu_f16", &LaunchConfig::new([(d32 / 4).div_ceil(256), t_mel32, 1], [256, 1, 1], &self.stream), &mut bg1)?; }

        let mut im2 = AsrOpArgs {
            b0: self.keep[self.i_enc_big1].ptr(),
            b1: self.keep[self.i_enc_big2].ptr(),
            a0: t_mel32, a1: d32, a2: 2, a3: 1,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_im2col_f16", &LaunchConfig::new([d32.div_ceil(256), t_enc32, 1], [256, 1, 1], &self.stream), &mut im2)?; }
        launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &self.conv2_w, self.i_enc_big2, self.i_enc_norm, t_enc)?;
        let mut c2p = AsrOpArgs {
            b0: self.keep[self.i_enc_norm].ptr(),
            b1: self.keep[self.i_conv2_b].ptr(),
            b2: self.keep[self.i_enc_pos].ptr(),
            b3: self.keep[self.i_enc_h].ptr(),
            a0: d32,
            ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_conv2_pos_init", &LaunchConfig::new([d32.div_ceil(256), t_enc32, 1], [256, 1, 1], &self.stream), &mut c2p)?; }

        // 2. 32 Encoder Transformer layers
        for l in 0..self.cfg.enc_layers {
            let el = &self.enc_layers[l];
            let mut ln1 = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.ln1_w].ptr(),
                b2: self.keep[el.ln1_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                b4: if l > 0 { self.keep[self.i_enc_big2].ptr() } else { 0 },
                b5: if l > 0 { self.keep[self.enc_layers[l - 1].fc2_b].ptr() } else { 0 },
                a0: d32, a1: u32::from(l > 0), f0: ln_eps,
                a2: t_enc32, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t_enc32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln1)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.qkv, self.i_enc_norm, self.i_enc_big1, t_enc)?;
            let mut qkv_sp = AsrOpArgs {
                b0: self.keep[self.i_enc_big1].ptr(),
                b1: self.keep[el.q_b].ptr(),
                b2: self.keep[el.v_b].ptr(),
                b3: self.keep[self.i_enc_q].ptr(),
                b4: self.keep[self.i_enc_k].ptr(),
                b5: self.keep[self.i_enc_v].ptr(),
                a0: t_enc32, a1: n_h, a2: dh,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_qkv_bias_split", &LaunchConfig::new([t_enc32, 1, 1], [256, 1, 1], &self.stream), &mut qkv_sp)?; }
            let mut att = AsrOpArgs {
                b0: self.keep[self.i_enc_q].ptr(),
                b1: self.keep[self.i_enc_k].ptr(),
                b2: self.keep[self.i_enc_v].ptr(),
                b3: self.keep[self.i_enc_attn_o].ptr(),
                a0: t_enc32, a1: n_h, f0: attn_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_attn_d64", &LaunchConfig::new([t_enc32.div_ceil(64), n_h, 1], [128, 1, 1], &self.stream), &mut att)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.o_proj, self.i_enc_attn_o, self.i_enc_big2, t_enc)?;

            let mut ln2 = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(),
                b1: self.keep[el.ln2_w].ptr(),
                b2: self.keep[el.ln2_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(),
                b4: self.keep[self.i_enc_big2].ptr(),
                b5: self.keep[el.o_b].ptr(),
                a0: d32, a1: 1, f0: ln_eps,
                a2: t_enc32, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t_enc32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln2)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.fc1, self.i_enc_norm, self.i_enc_big1, t_enc)?;
            let mut gelu = AsrOpArgs {
                b0: self.keep[self.i_enc_big1].ptr(),
                b1: self.keep[el.fc1_b].ptr(),
                a0: ffn32,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_bias_gelu_f16", &LaunchConfig::new([(ffn32 / 4).div_ceil(256), t_enc32, 1], [256, 1, 1], &self.stream), &mut gelu)?; }
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.fc2, self.i_enc_big1, self.i_enc_big2, t_enc)?;
        }

        // 3. Final Encoder LayerNorm -> Cross-Attention K/V precomputation
        let last_enc = self.enc_layers.last().unwrap();
        let mut eln = AsrOpArgs {
            b0: self.keep[self.i_enc_h].ptr(),
            b1: self.keep[self.i_enc_ln_w].ptr(),
            b2: self.keep[self.i_enc_ln_b].ptr(),
            b3: self.keep[self.i_enc_norm].ptr(),
            b4: self.keep[self.i_enc_big2].ptr(),
            b5: self.keep[last_enc.fc2_b].ptr(),
            a0: d32, a1: 1, f0: ln_eps,
            a2: t_enc32, ..Default::default()
        };
        unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t_enc32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut eln)?; }

        for l in 0..self.cfg.dec_layers {
            let dl = &self.dec_layers[l];
            launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &dl.cross_kv, self.i_enc_norm, self.i_enc_big2, t_enc)?;
            let mut ckv = AsrOpArgs {
                b0: self.keep[self.i_enc_big2].ptr(),
                b1: self.keep[dl.cross_v_b].ptr(),
                b2: self.keep[dl.cross_k_cache].ptr(),
                b3: self.keep[dl.cross_v_cache].ptr(),
                a0: t_enc32, a1: n_h, a2: dh,
                ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_cross_kv_split", &LaunchConfig::new([t_enc32, n_h, 1], [dh, 1, 1], &self.stream), &mut ckv)?; }
        }
        Ok(())
    }

    pub fn transcribe_chunk(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        self.transcribe_chunk_with_filter(pcm, lang, task, max_tokens, &WhisperFilterOptions::default())
    }

    pub fn transcribe_chunk_with_filter(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
        filter: &WhisperFilterOptions,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / WHISPER_SAMPLE_RATE as f64;

        let dynamic = std::env::var("WHISPER_DYNAMIC").ok().as_deref() == Some("1");
        let t_enc = if !dynamic {
            self.cfg.max_source_positions
        } else {
            let mel_need = (pcm.len() / 160 + 100).min(WHISPER_CHUNK_FRAMES);
            (mel_need.div_ceil(2)).next_multiple_of(64).clamp(128, self.cfg.max_source_positions)
        };
        let t_mel = t_enc * 2;

        let t_mel_start = Instant::now();
        let mel_data = self.mel.extract_frames(pcm, t_mel);
        let mel_ms = t_mel_start.elapsed().as_secs_f64() * 1e3;

        let t_enc_start = Instant::now();
        self.keep[self.i_mel_in].write(0, bytemuck::cast_slice(&mel_data))?;
        let use_graph = std::env::var("ASR_NO_GRAPH").ok().as_deref() != Some("1");
        if use_graph {
            if !self.enc_graphs.contains_key(&t_enc) {
                if self.enc_graphs.len() >= 8 {
                    if let Some(old_k) = self.enc_graphs.keys().next().copied() {
                        self.enc_graphs.remove(&old_k);
                    }
                }
                let cap = Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_encoder(t_enc)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.enc_graphs.insert(t_enc, ge);
            }
            self.enc_graphs[&t_enc].launch(&self.stream)?;
        } else {
            self.launch_encoder(t_enc)?;
        }
        self.stream.synchronize()?;
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1e3;
        if std::env::var("WHISP_PROFILE").ok().as_deref() == Some("1") {
            self.profile_encoder(t_enc)?;
        }

        let t_dec_start = Instant::now();
        let prompt = self.tok.build_prompt(lang, task)?;
        if prompt.len() != PROMPT_LEN_FIXED {
            bail!("expected {PROMPT_LEN_FIXED} Whisper prompt tokens, got {}", prompt.len());
        }
        let max_gen = max_tokens.min(self.cfg.max_target_positions.saturating_sub(prompt.len()));
        let t_enc32 = t_enc as u32;

        let mut p_arr = [0u32; 16];
        p_arr[..prompt.len()].copy_from_slice(&prompt);
        self.keep[self.i_prompt_buf].write(0, bytemuck::cast_slice(&p_arr))?;
        let st_init: [u32; 4] = [prompt[0], 0, t_enc32, 0];
        self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_init))?;
        if let Some(ref g) = self.dec_prompt_graph {
            g.launch(&self.stream)?;
        } else {
            self.launch_dec_prompt_prefill()?;
        }
        self.stream.synchronize()?;
        let has_ns = self.tok.no_speech_token_id().is_some_and(|id| (id as usize) < self.cfg.vocab_size);
        let mut out_words = [0u32; DEC_BATCH_K * 2 + 1];
        let no_speech_prob = if has_ns {
            self.keep[self.i_out_toks].read(0, bytemuck::cast_slice_mut(&mut out_words))?;
            Some(f32::from_bits(out_words[2 * DEC_BATCH_K]))
        } else {
            None
        };

        let st_gen: [u32; 4] = [prompt[PROMPT_LEN_FIXED - 1], (PROMPT_LEN_FIXED - 1) as u32, t_enc32, 0];
        self.keep[self.i_state].write(0, bytemuck::cast_slice(&st_gen))?;

        let mut out_ids = Vec::with_capacity(max_gen.min(128));
        let mut sum_logprob = 0.0f64;
        let mut lp_count = 0usize;
        let mut loop_detected = false;
        'gen_loop: while out_ids.len() < max_gen {
            if let Some(ref g) = self.dec_batch_graph {
                g.launch(&self.stream)?;
            } else {
                self.launch_dec_batch()?;
            }
            self.stream.synchronize()?;
            self.keep[self.i_out_toks].read(0, bytemuck::cast_slice_mut(&mut out_words[..DEC_BATCH_K * 2]))?;
            for s in 0..DEC_BATCH_K {
                if out_ids.len() >= max_gen {
                    break 'gen_loop;
                }
                let next_tok = out_words[s];
                let next_lp = f32::from_bits(out_words[DEC_BATCH_K + s]);
                sum_logprob += next_lp as f64;
                lp_count += 1;
                if next_tok == self.cfg.eos_token_id {
                    break 'gen_loop;
                }
                out_ids.push(next_tok);
                if filter.is_active() && has_token_repeat_loop(&out_ids) {
                    loop_detected = true;
                    break 'gen_loop;
                }
            }
        }
        let dec_ms = t_dec_start.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let raw_text = self.tok.decode(&out_ids);
        let (text, no_speech_prob, avg_logprob, compression_ratio) = finalize_whisper_chunk(
            raw_text,
            &mut out_ids,
            no_speech_prob,
            sum_logprob,
            lp_count,
            loop_detected,
            filter,
        );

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
                no_speech_prob,
                avg_logprob,
                compression_ratio,
                ..Default::default()
            },
        ))
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        self.transcribe_with_filter(pcm, lang, task, max_tokens, &WhisperFilterOptions::default())
    }

    pub fn transcribe_with_filter(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
        filter: &WhisperFilterOptions,
    ) -> Result<(String, CohereTiming)> {
        if pcm.len() <= WHISPER_CHUNK_SAMPLES {
            let (txt, _, tm) = self.transcribe_chunk_with_filter(pcm, lang, task, max_tokens, filter)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::new();
        let mut total = CohereTiming { audio_s: pcm.len() as f64 / WHISPER_SAMPLE_RATE as f64, ..Default::default() };
        let mut stats = WhisperChunkStats::new();
        for ch in pcm.chunks(WHISPER_CHUNK_SAMPLES) {
            let (txt, _, tm) = self.transcribe_chunk_with_filter(ch, lang, task, max_tokens, filter)?;
            let kept = !txt.is_empty();
            if kept {
                texts.push(txt);
            }
            stats.push(&tm, kept);
            total.mel_ms += tm.mel_ms;
            total.enc_ms += tm.enc_ms;
            total.dec_ms += tm.dec_ms;
            total.total_ms += tm.total_ms;
            total.enc_frames += tm.enc_frames;
            total.n_tokens += tm.n_tokens;
        }
        let joined = texts.join(" ");
        stats.finish(&joined, &mut total);
        Ok((joined, total))
    }

    fn profile_encoder(&self, t_enc: usize) -> Result<()> {
        let el = &self.enc_layers[0];
        let t32 = t_enc as u32;
        let d32 = self.cfg.d_model as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.head_dim as u32;
        let ffn32 = self.cfg.enc_ffn_dim as u32;
        let ev0 = Event::new_timed(&self._ctx)?;
        let ev1 = Event::new_timed(&self._ctx)?;
        let time_fn = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            f()?;
            self.stream.synchronize()?;
            ev0.record(&self.stream)?;
            for _ in 0..5 { f()?; }
            ev1.record(&self.stream)?;
            ev1.synchronize()?;
            Ok(ev1.elapsed_ms(&ev0)? as f64 / 5.0)
        };
        let t_qkv = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.qkv, self.i_enc_norm, self.i_enc_big1, t_enc))?;
        let t_o = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.o_proj, self.i_enc_attn_o, self.i_enc_big2, t_enc))?;
        let t_fc1 = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.fc1, self.i_enc_norm, self.i_enc_big1, t_enc))?;
        let t_fc2 = time_fn(&|| launch_asr_gemm(&self.kernels, &self.stream, &self.keep, &el.fc2, self.i_enc_big1, self.i_enc_big2, t_enc))?;
        let t_att = time_fn(&|| {
            let mut att = AsrOpArgs {
                b0: self.keep[self.i_enc_q].ptr(), b1: self.keep[self.i_enc_k].ptr(),
                b2: self.keep[self.i_enc_v].ptr(), b3: self.keep[self.i_enc_attn_o].ptr(),
                a0: t32, a1: n_h, f0: 1.0 / (dh as f32).sqrt(), ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_attn_d64", &LaunchConfig::new([t32.div_ceil(64), n_h, 1], [128, 1, 1], &self.stream), &mut att) }
        })?;
        let t_sp = time_fn(&|| {
            let mut sp = AsrOpArgs {
                b0: self.keep[self.i_enc_big1].ptr(), b1: self.keep[el.q_b].ptr(), b2: self.keep[el.v_b].ptr(),
                b3: self.keep[self.i_enc_q].ptr(), b4: self.keep[self.i_enc_k].ptr(), b5: self.keep[self.i_enc_v].ptr(),
                a0: t32, a1: n_h, a2: dh, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_qkv_bias_split", &LaunchConfig::new([t32, 1, 1], [256, 1, 1], &self.stream), &mut sp) }
        })?;
        let t_ln = time_fn(&|| {
            let mut ln = AsrOpArgs {
                b0: self.keep[self.i_enc_h].ptr(), b1: self.keep[el.ln2_w].ptr(), b2: self.keep[el.ln2_b].ptr(),
                b3: self.keep[self.i_enc_norm].ptr(), b4: self.keep[self.i_enc_big2].ptr(), b5: self.keep[el.o_b].ptr(),
                a0: d32, a1: 1, f0: 1e-5, a2: t32, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_enc_layernorm_f16", &LaunchConfig::new([t32.div_ceil(2), 1, 1], [256, 1, 1], &self.stream), &mut ln) }
        })?;
        let t_ge = time_fn(&|| {
            let mut ge = AsrOpArgs {
                b0: self.keep[self.i_enc_big1].ptr(), b1: self.keep[el.fc1_b].ptr(), a0: ffn32, ..Default::default()
            };
            unsafe { self.kernels.launch("asr_whisp_bias_gelu_f16", &LaunchConfig::new([(ffn32 / 4).div_ceil(256), t32, 1], [256, 1, 1], &self.stream), &mut ge) }
        })?;
        let n_l = self.cfg.enc_layers as f64;
        let gemm = n_l * (t_qkv + t_o + t_fc1 + t_fc2);
        let non_g = n_l * (t_att + t_sp + 2.0 * t_ln + t_ge);
        eprintln!(
            "WHISP_CUDA_PROFILE (T={t_enc}, {n_l}L): GEMM~{gemm:.1}ms (qkv={t_qkv:.2} o={t_o:.2} fc1={t_fc1:.2} fc2={t_fc2:.2}) | non-GEMM~{non_g:.1}ms (attn={t_att:.2} split={t_sp:.2} ln={t_ln:.2} gelu={t_ge:.2})"
        );
        Ok(())
    }
}
