//! Native Intel XMX / RDNA Wave32 Vulkan and Apple Silicon Metal inference engine for OpenAI Whisper (`whisper`: Large v3 & Large v3 Turbo).
//!
//! - Reuses `qwen4_mm` (XMX on Xe, WMMA on RDNA, simdgroup_matrix or NAX on Metal) for all
//!   conv1/conv2 im2col projections, 32L encoder layers, and cross-attention K/V precomputation.
//! - Uses `WHISP_OP_ENC_ATTN_D64` (15.3 KiB SLM `simdgroup_matrix` FlashAttention-2 for `head_dim=64`).
//! - Runs batched `K=4` greedy autoregressive decode + single-submission 4-token prompt prefill.
//! - Caches packed quantized weights via `asr_cache::Cache` for instant subsequent startups!

use anyhow::{bail, Result};
use half::{bf16, f16};
use kernels::qwen4::{pipe_q4_mm_acc, pipe_q8_m_opt, PcQ4Mm};
use kernels::whisper::*;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

use crate::asr_cache::Cache;
use crate::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, CohereQuant, CohereTiming,
    WeightFmt,
};
use crate::safetensors::Safetensors;
use crate::whisper::{
    finalize_whisper_chunk, has_token_repeat_loop, WhisperChunkStats, WhisperConfig,
    WhisperFilterOptions, WhisperMelFrontend, WhisperTokenizer, WHISPER_CHUNK_FRAMES,
    WHISPER_CHUNK_SAMPLES, WHISPER_SAMPLE_RATE,
};

const DEC_BATCH_K: usize = 4;
const MM_TILE: u32 = if cfg!(target_os = "macos") { 64 } else { 128 };

const PROMPT_LEN_FIXED: usize = 4;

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

struct DecW {
    ci: usize,
    pi: usize,
    rows: u32,
    k: u32,
}

struct EncLayerBufs {
    ln1_w: usize,
    ln1_b: usize,
    qkv: EncW,
    q_b: usize,
    v_b: usize,
    o_proj: EncW,
    o_b: usize,

    ln2_w: usize,
    ln2_b: usize,
    fc1: EncW,
    fc1_b: usize,
    fc2: EncW,
    fc2_b: usize,
}

struct DecLayerBufs {
    ln1_w: usize,
    ln1_b: usize,
    self_qkv: DecW,
    self_qkv_b: usize,
    self_o: DecW,
    self_o_b: usize,

    ln2_w: usize,
    ln2_b: usize,
    cross_q: DecW,
    cross_q_b: usize,
    cross_kv: EncW,
    cross_v_b: usize,
    cross_o: DecW,
    cross_o_b: usize,

    ln3_w: usize,
    ln3_b: usize,
    fc1: DecW,
    fc1_b: usize,
    fc2: DecW,
    fc2_b: usize,

    self_k_cache: usize,
    self_v_cache: usize,
    cross_k_cache: usize,
    cross_v_cache: usize,
}

pub struct WhisperGpu {
    pub cfg: WhisperConfig,
    pub tok: WhisperTokenizer,
    pub mel: WhisperMelFrontend,
    pub quant: CohereQuant,
    pub gpu_mem_bytes: u64,
    keep: Vec<Buf>,
    i_dummy: usize,
    conv1_w: EncW,
    i_conv1_b: usize,
    conv2_w: EncW,
    i_conv2_b: usize,
    i_enc_pos: usize,
    enc_layers: Vec<EncLayerBufs>,
    i_enc_ln_w: usize,
    i_enc_ln_b: usize,
    dec_layers: Vec<DecLayerBufs>,
    i_mel_in: usize,
    i_enc_big1: usize,
    i_enc_big2: usize,
    i_enc_h: usize,
    i_enc_norm: usize,
    i_enc_q: usize,
    i_enc_k: usize,
    i_enc_v: usize,
    i_enc_attn_o: usize,
    i_state: usize,
    i_prompt_buf: usize,
    i_out_toks: usize,
    _dec_pipes: Vec<Pipe>,
    enc_cmds: HashMap<usize, (RecordedCmd, Vec<Pipe>)>,
    dec_prompt_cmd: RecordedCmd,
    dec_batch_cmd: RecordedCmd,
    // Metal buffers borrow this mapping. Drop it after the buffers and commands.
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

fn packed_sizes(fmt: WeightFmt, rows: usize, k: usize) -> (usize, usize) {
    let nb = k / 32;
    match fmt {
        WeightFmt::Q4_0 => (rows * (k / 2), rows * nb * 2),
        WeightFmt::Q4_1 => (rows * (k / 2), rows * nb * 4),
        WeightFmt::Q5_0 => (rows * (k / 2), rows * nb * 6),
        WeightFmt::Q8_0 => (rows * k, rows * nb * 2),
        WeightFmt::F16 | WeightFmt::Bf16 => (rows * k * 2, 0),
    }
}

fn upload_w_cached(
    keep: &mut Vec<Buf>,
    gpu: &Gpu,
    cache: &mut Cache,
    i_dummy: usize,
    key: &str,
    rows: usize,
    k: usize,
    fmt: WeightFmt,
    load_f32: impl FnOnce() -> Result<Vec<f32>>,
) -> Result<EncW> {
    let (ca, cb) = packed_sizes(fmt, rows, k);
    if let Some((map, a, b)) = cache.get_mapped(key.as_bytes(), ca, cb) {
        let mut upload = |bytes: &[u8]| -> Result<usize> {
            if cfg!(target_os = "macos") {
                let offset = bytes.as_ptr() as usize - map.as_ptr() as usize;
                if let Ok(buf) = gpu.import_from_mmap(map, offset as u64, bytes.len() as u64) {
                    keep.push(buf);
                    return Ok(keep.len() - 1);
                }
            }
            let i = alloc_bytes(keep, gpu, bytes.len() as u64)?;
            gpu.write_buf(&keep[i], bytes)?;
            Ok(i)
        };
        let ci = upload(a)?;
        let pi = if b.is_empty() {
            i_dummy
        } else {
            upload(b)?
        };
        return Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 });
    }
    let data = load_f32()?;
    match fmt {
        WeightFmt::Q4_0 => {
            let (codes, params) = quantize_q4_0_rows(&data, rows, k);
            let pb: &[u8] = bytemuck::cast_slice(&params);
            cache.put(key.as_bytes(), &codes, pb);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Q4_1 => {
            let (codes, params) = quantize_q4_1_rows(&data, rows, k);
            let pb: &[u8] = bytemuck::cast_slice(&params);
            cache.put(key.as_bytes(), &codes, pb);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Q5_0 => {
            let (codes, params) = quantize_q5_0_rows(&data, rows, k);
            let pb: &[u8] = bytemuck::cast_slice(&params);
            cache.put(key.as_bytes(), &codes, pb);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Q8_0 => {
            let (codes, params) = quantize_q8_0_rows(&data, rows, k);
            let pb: &[u8] = bytemuck::cast_slice(&params);
            cache.put(key.as_bytes(), &codes, pb);
            let ci = alloc_bytes(keep, gpu, codes.len() as u64)?;
            gpu.write_buf(&keep[ci], &codes)?;
            let pi = upload_f16_bits(keep, gpu, &params)?;
            Ok(EncW { ci, pi, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::F16 => {
            let bits: Vec<u16> = data.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            cache.put(key.as_bytes(), bytemuck::cast_slice(&bits), &[]);
            let ci = upload_f16_bits(keep, gpu, &bits)?;
            Ok(EncW { ci, pi: i_dummy, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
        WeightFmt::Bf16 => {
            let bits: Vec<u16> = data.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
            cache.put(key.as_bytes(), bytemuck::cast_slice(&bits), &[]);
            let ci = upload_f16_bits(keep, gpu, &bits)?;
            Ok(EncW { ci, pi: i_dummy, fmt: fmt.mm_fmt(), rows: rows as u32, k: k as u32 })
        }
    }
}

fn to_dec(w: EncW) -> DecW {
    DecW { ci: w.ci, pi: w.pi, rows: w.rows, k: w.k }
}

/// Transpose Conv1D weight `[C_out, C_in, 3]` -> `[C_out, 3 * C_in]` (ordered `[k=0: C_in, k=1: C_in, k=2: C_in]`)
/// so `WHISP_OP_IM2COL_F16` + `qwen4_mm` computes the exact Conv1D!
pub(crate) fn reorder_conv1d_k3(raw: &[f32], c_out: usize, c_in: usize) -> Vec<f32> {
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

impl WhisperGpu {
    pub fn load(gpu: &Gpu, dir: &Path, quant: CohereQuant) -> Result<Self> {
        let t0 = Instant::now();
        #[cfg(not(target_os = "macos"))]
        crate::cohere_asr_gpu::check_asr_device(gpu)?;
        let cfg = WhisperConfig::from_dir(dir)?;
        anyhow::ensure!(cfg.head_dim == 64 && cfg.dec_heads * 64 == cfg.d_model
            && cfg.enc_layers > 0 && cfg.dec_layers > 0
            && cfg.enc_ffn_dim > 0 && cfg.enc_ffn_dim % 32 == 0
            && cfg.dec_ffn_dim > 0 && cfg.dec_ffn_dim % 32 == 0
            && cfg.num_mel_bins > 0 && (cfg!(target_os = "macos") || cfg.num_mel_bins % 32 == 0)
            && cfg.max_source_positions == WHISPER_CHUNK_FRAMES / 2
            && cfg.max_target_positions >= PROMPT_LEN_FIXED
            && (cfg.max_target_positions - PROMPT_LEN_FIXED) % DEC_BATCH_K == 0,
            "unsupported Whisper attention or position dimensions");
        let tok = WhisperTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;
        let mel = WhisperMelFrontend::new(cfg.num_mel_bins);
        let variant = format!("whisper-{:?}-{:?}", quant.enc, quant.dec);
        #[cfg(target_os = "macos")]
        let mut cache = Cache::open_metal(dir, &st, &variant);
        #[cfg(not(target_os = "macos"))]
        let mut cache = Cache::open(dir, &st, &variant);

        let d_m = cfg.d_model;
        let t_enc = cfg.max_source_positions; // 1500
        let t_mel = WHISPER_CHUNK_FRAMES;     // 3000

        let mut keep = Vec::new();
        let i_dummy = alloc_bytes(&mut keep, gpu, 64)?;

        // 1. Encoder stem conv1 [d_m, 3*n_mels] + conv2 [d_m, 3*d_m] (keep F16 for acoustic precision)
        let conv1_w = upload_w_cached(
            &mut keep, gpu, &mut cache, i_dummy, "enc.conv1", d_m, 3 * cfg.num_mel_bins, WeightFmt::F16,
            || Ok(reorder_conv1d_k3(&st.read_f32("model.encoder.conv1.weight")?, d_m, cfg.num_mel_bins)),
        )?;
        let i_conv1_b = upload_f32(&mut keep, gpu, &st.read_f32("model.encoder.conv1.bias")?)?;
        let conv2_w = upload_w_cached(
            &mut keep, gpu, &mut cache, i_dummy, "enc.conv2", d_m, 3 * d_m, WeightFmt::F16,
            || Ok(reorder_conv1d_k3(&st.read_f32("model.encoder.conv2.weight")?, d_m, d_m)),
        )?;
        let i_conv2_b = upload_f32(&mut keep, gpu, &st.read_f32("model.encoder.conv2.bias")?)?;
        let enc_pos_f16: Vec<u16> = st.read_f32("model.encoder.embed_positions.weight")?
            .iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_enc_pos = upload_f16_bits(&mut keep, gpu, &enc_pos_f16)?;

        // 2. Encoder layers (32L)
        let mut enc_layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("model.encoder.layers.{l}");
            let qkv = upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("e{l}.qkv"), 3 * d_m, d_m, quant.enc,
                || concat_f32(&st, &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ]),
            )?;
            let o_proj = upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("e{l}.o"), d_m, d_m, quant.enc,
                || st.read_f32(&format!("{p}.self_attn.out_proj.weight")),
            )?;
            let fc1 = upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("e{l}.fc1"), cfg.enc_ffn_dim, d_m, quant.enc,
                || st.read_f32(&format!("{p}.fc1.weight")),
            )?;
            let fc2 = upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("e{l}.fc2"), d_m, cfg.enc_ffn_dim, quant.enc,
                || st.read_f32(&format!("{p}.fc2.weight")),
            )?;
            enc_layers.push(EncLayerBufs {
                ln1_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn_layer_norm.weight"))?)?,
                ln1_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn_layer_norm.bias"))?)?,
                qkv,
                q_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.q_proj.bias"))?)?,
                v_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.v_proj.bias"))?)?,
                o_proj,
                o_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.out_proj.bias"))?)?,
                ln2_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.final_layer_norm.weight"))?)?,
                ln2_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.final_layer_norm.bias"))?)?,
                fc1,
                fc1_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.fc1.bias"))?)?,
                fc2,
                fc2_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.fc2.bias"))?)?,
            });
        }
        let i_enc_ln_w = upload_f32(&mut keep, gpu, &st.read_f32("model.encoder.layer_norm.weight")?)?;
        let i_enc_ln_b = upload_f32(&mut keep, gpu, &st.read_f32("model.encoder.layer_norm.bias")?)?;

        // 3. Decoder layers (4L Turbo / 32L Full)
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        let self_kv_bytes = (cfg.dec_heads * cfg.max_target_positions * cfg.head_dim * 2) as u64;
        let cross_kv_bytes = (cfg.dec_heads * t_enc * cfg.head_dim * 2) as u64;
        for l in 0..cfg.dec_layers {
            let p = format!("model.decoder.layers.{l}");
            let self_qkv = to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.sqkv"), 3 * d_m, d_m, quant.dec,
                || concat_f32(&st, &[
                    format!("{p}.self_attn.q_proj.weight"),
                    format!("{p}.self_attn.k_proj.weight"),
                    format!("{p}.self_attn.v_proj.weight"),
                ]),
            )?);
            let mut sqkv_b = Vec::with_capacity(3 * d_m);
            sqkv_b.extend_from_slice(&st.read_f32(&format!("{p}.self_attn.q_proj.bias"))?);
            sqkv_b.resize(2 * d_m, 0.0f32); // k_proj has no bias
            sqkv_b.extend_from_slice(&st.read_f32(&format!("{p}.self_attn.v_proj.bias"))?);
            let self_qkv_b = upload_f32(&mut keep, gpu, &sqkv_b)?;
            let self_o = to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.so"), d_m, d_m, quant.dec,
                || st.read_f32(&format!("{p}.self_attn.out_proj.weight")),
            )?);
            let cross_q = to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.cq"), d_m, d_m, quant.dec,
                || st.read_f32(&format!("{p}.encoder_attn.q_proj.weight")),
            )?);
            let cross_kv = upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.ckv"), 2 * d_m, d_m, WeightFmt::F16,
                || concat_f32(&st, &[
                    format!("{p}.encoder_attn.k_proj.weight"),
                    format!("{p}.encoder_attn.v_proj.weight"),
                ]),
            )?;
            let cross_o = to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.co"), d_m, d_m, quant.dec,
                || st.read_f32(&format!("{p}.encoder_attn.out_proj.weight")),
            )?);
            let fc1 = to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.fc1"), cfg.dec_ffn_dim, d_m, quant.dec,
                || st.read_f32(&format!("{p}.fc1.weight")),
            )?);
            let fc2 = to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, &format!("d{l}.fc2"), d_m, cfg.dec_ffn_dim, quant.dec,
                || st.read_f32(&format!("{p}.fc2.weight")),
            )?);
            dec_layers.push(DecLayerBufs {
                ln1_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn_layer_norm.weight"))?)?,
                ln1_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn_layer_norm.bias"))?)?,
                self_qkv,
                self_qkv_b,
                self_o,
                self_o_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.self_attn.out_proj.bias"))?)?,
                ln2_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.encoder_attn_layer_norm.weight"))?)?,
                ln2_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.encoder_attn_layer_norm.bias"))?)?,
                cross_q,
                cross_q_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.encoder_attn.q_proj.bias"))?)?,
                cross_kv,
                cross_v_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.encoder_attn.v_proj.bias"))?)?,
                cross_o,
                cross_o_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.encoder_attn.out_proj.bias"))?)?,
                ln3_w: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.final_layer_norm.weight"))?)?,
                ln3_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.final_layer_norm.bias"))?)?,
                fc1,
                fc1_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.fc1.bias"))?)?,
                fc2,
                fc2_b: upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.fc2.bias"))?)?,
                self_k_cache: alloc_bytes(&mut keep, gpu, self_kv_bytes)?,
                self_v_cache: alloc_bytes(&mut keep, gpu, self_kv_bytes)?,
                cross_k_cache: alloc_bytes(&mut keep, gpu, cross_kv_bytes)?,
                cross_v_cache: alloc_bytes(&mut keep, gpu, cross_kv_bytes)?,
            });
        }
        let i_dec_ln_w = upload_f32(&mut keep, gpu, &st.read_f32("model.decoder.layer_norm.weight")?)?;
        let i_dec_ln_b = upload_f32(&mut keep, gpu, &st.read_f32("model.decoder.layer_norm.bias")?)?;
        let dec_pos_f16: Vec<u16> = st.read_f32("model.decoder.embed_positions.weight")?
            .iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let i_dec_pos = upload_f16_bits(&mut keep, gpu, &dec_pos_f16)?;

        let emb_f16_w = upload_w_cached(
            &mut keep, gpu, &mut cache, i_dummy, "dec.emb_f16", cfg.vocab_size, d_m, WeightFmt::F16,
            || st.read_f32("model.decoder.embed_tokens.weight"),
        )?;
        let i_embed_f16 = emb_f16_w.ci;
        let lm_head = if quant.dec == WeightFmt::F16 {
            to_dec(emb_f16_w)
        } else {
            to_dec(upload_w_cached(
                &mut keep, gpu, &mut cache, i_dummy, "dec.lm_head", cfg.vocab_size, d_m, quant.dec,
                || st.read_f32("model.decoder.embed_tokens.weight"),
            )?)
        };
        // 4. Scratch buffers (with lifetime aliasing between stem conv and encoder!)
        let i_mel_in = alloc_bytes(&mut keep, gpu, (t_mel * cfg.num_mel_bins * 4) as u64)?;
        let big_enc_bytes = (t_enc * cfg.enc_ffn_dim * 2)
            .max(t_mel * d_m * 2)
            .max(t_enc * 3 * d_m * 2) as u64;
        let i_enc_big1 = alloc_bytes(&mut keep, gpu, big_enc_bytes)?; // conv1_out / im2col2 / enc_qkv / enc_fc1
        let i_enc_big2 = alloc_bytes(&mut keep, gpu, (t_enc * 3 * d_m * 2).max(t_mel * 3 * cfg.num_mel_bins * 2) as u64)?; // im2col1 / enc_tmp / cross_kv_tmp
        let i_enc_h = alloc_bytes(&mut keep, gpu, (t_enc * d_m * 4) as u64)?;
        let i_enc_norm = alloc_bytes(&mut keep, gpu, (t_enc * d_m * 2) as u64)?;
        let i_enc_q = alloc_bytes(&mut keep, gpu, (t_enc * d_m * 2) as u64)?;
        let i_enc_k = alloc_bytes(&mut keep, gpu, (t_enc * d_m * 2) as u64)?;
        let i_enc_v = alloc_bytes(&mut keep, gpu, (t_enc * d_m * 2) as u64)?;
        let i_enc_attn_o = alloc_bytes(&mut keep, gpu, (t_enc * d_m * 2) as u64)?;

        let i_state = alloc_bytes(&mut keep, gpu, 16)?;
        let i_prompt_buf = alloc_bytes(&mut keep, gpu, 64)?;
        // Layout: [0..K] token ids, [K..2*K] f32 logprobs, [2*K] f32 no_speech_prob.
        let i_out_toks = alloc_bytes(&mut keep, gpu, 64)?;
        let i_dec_h = alloc_bytes(&mut keep, gpu, (d_m * 4) as u64)?;
        let i_dec_x = alloc_bytes(&mut keep, gpu, (d_m * 4) as u64)?;
        let max_q8 = cfg.dec_ffn_dim.max(d_m);
        let i_dec_q8 = alloc_bytes(&mut keep, gpu, max_q8 as u64)?;
        let i_dec_sa = alloc_bytes(&mut keep, gpu, ((max_q8 / 32) * 4) as u64)?;
        let i_dec_qkv = alloc_bytes(&mut keep, gpu, (3 * d_m * 4) as u64)?;
        let i_dec_attn = alloc_bytes(&mut keep, gpu, (d_m * 4) as u64)?;
        let i_dec_sub = alloc_bytes(&mut keep, gpu, (d_m * 4) as u64)?;
        let i_dec_ffn = alloc_bytes(&mut keep, gpu, (cfg.dec_ffn_dim * 4) as u64)?;
        let i_dec_logits = alloc_bytes(&mut keep, gpu, (cfg.vocab_size * 4) as u64)?;

        // 5. Build static decoder graphs (3-token prompt prefill + batched K=4 decode)
        let mut pipes: Vec<Pipe> = Vec::new();
        let push_p = |ps: &mut Vec<Pipe>, p: Pipe| -> usize { ps.push(p); ps.len() - 1 };
        let d = &keep[i_dummy];
        let d32 = d_m as u32;
        let n_h = cfg.enc_heads as u32;
        let dh = cfg.head_dim as u32;
        let ln_eps = 1e-5f32;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        let p_demb = push_p(&mut pipes, pipe_whisp_op(
            gpu, WHISP_OP_DEC_EMBED, 256,
            &keep[i_embed_f16], &keep[i_dec_pos], &keep[i_state], &keep[i_dec_h], &keep[i_prompt_buf], d, d,
        )?);
        let p_q_attn = push_p(&mut pipes, pipe_whisp_op(
            gpu, WHISP_OP_DEC_QUANT_Q8, 256, &keep[i_dec_attn], &keep[i_dec_q8], &keep[i_dec_sa], d, d, d, d,
        )?);
        let want_q8 = u32::from(quant.dec == WeightFmt::Q8_0);

        let add_dec_gemv = |ps: &mut Vec<Pipe>,
                            meta: &mut Vec<(usize, Vec<u8>, u32, u32, u32, bool)>,
                            w: &DecW,
                            x_f32: usize,
                            out_buf: usize,
                            bias_opt: Option<usize>|
         -> Result<()> {
            let has_b = u32::from(bias_opt.is_some());
            let b_buf = &keep[bias_opt.unwrap_or(i_dummy)];
            match quant.dec {
                WeightFmt::Q4_0 => {
                    let p = push_p(ps, pipe_whisp_op(gpu, WHISP_OP_DEC_Q4_0_GEMV_BIAS, 128, &keep[w.ci], &keep[w.pi], &keep[x_f32], &keep[out_buf], b_buf, d, d)?);
                    meta.push((p, whisp_push(w.rows, w.k / 32, has_b, 0, 0, 0, 0.0, 0.0), w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Q4_1 => {
                    let p = push_p(ps, pipe_whisp_op(gpu, WHISP_OP_DEC_Q4_1_GEMV_BIAS, 128, &keep[w.ci], &keep[w.pi], &keep[x_f32], &keep[out_buf], b_buf, d, d)?);
                    meta.push((p, whisp_push(w.rows, w.k / 32, has_b, 0, 0, 0, 0.0, 0.0), w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Q5_0 => {
                    let p = push_p(ps, pipe_whisp_op(gpu, WHISP_OP_DEC_Q5_0_GEMV_BIAS, 128, &keep[w.ci], &keep[w.pi], &keep[x_f32], &keep[out_buf], b_buf, d, d)?);
                    meta.push((p, whisp_push(w.rows, w.k / 32, has_b, 0, 0, 0, 0.0, 0.0), w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Q8_0 => {
                    let p = push_p(ps, pipe_q8_m_opt(gpu, 1, false, &keep[w.ci], &keep[w.pi], &keep[i_dec_q8], &keep[i_dec_sa], &keep[out_buf])?);
                    let pc = bytemuck::bytes_of(&PcQ8Gemv { n_rows: w.rows, n_blocks: w.k / 32, mode: 0 }).to_vec();
                    meta.push((p, pc, w.rows.div_ceil(8), 1, 1, true));
                    if let Some(bi) = bias_opt {
                        let pb = push_p(ps, pipe_whisp_op(gpu, WHISP_OP_DEC_ADD_BIAS, 256, &keep[out_buf], &keep[bi], d, d, d, d, d)?);
                        meta.push((pb, whisp_push(w.rows, 0, 0, 0, 0, 0, 0.0, 0.0), w.rows.div_ceil(256), 1, 1, true));
                    }
                }
                WeightFmt::F16 => {
                    let p = push_p(ps, pipe_whisp_op(gpu, WHISP_OP_DEC_F16_GEMV_BIAS, 256, &keep[w.ci], &keep[x_f32], &keep[out_buf], b_buf, d, d, d)?);
                    meta.push((p, whisp_push(w.rows, w.k, has_b, 0, 0, 0, 0.0, 0.0), w.rows.div_ceil(8), 1, 1, true));
                }
                WeightFmt::Bf16 => {
                    let p = push_p(ps, pipe_whisp_op(gpu, WHISP_OP_DEC_BF16_GEMV_BIAS, 256, &keep[w.ci], &keep[x_f32], &keep[out_buf], b_buf, d, d, d)?);
                    meta.push((p, whisp_push(w.rows, w.k, has_b, 0, 0, 0, 0.0, 0.0), w.rows.div_ceil(8), 1, 1, true));
                }
            }
            Ok(())
        };

        let mut layer_body: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        for l in 0..cfg.dec_layers {
            let dl = &dec_layers[l];
            let p_ln1 = push_p(&mut pipes, pipe_whisp_op(
                gpu, WHISP_OP_DEC_LAYERNORM_Q8, 256,
                &keep[i_dec_h], &keep[dl.ln1_w], &keep[dl.ln1_b], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub],
            )?);
            layer_body.push((p_ln1, whisp_push(d32, u32::from(l > 0), want_q8, 0, 0, 0, ln_eps, 0.0), 1, 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.self_qkv, i_dec_x, i_dec_qkv, Some(dl.self_qkv_b))?;
            let p_sa = push_p(&mut pipes, pipe_whisp_op(
                gpu, WHISP_OP_DEC_SELF_ATTN_D64, 32,
                &keep[i_dec_qkv], &keep[dl.self_k_cache], &keep[dl.self_v_cache], &keep[i_state], &keep[i_dec_attn], d, d,
            )?);
            layer_body.push((p_sa, whisp_push(cfg.max_target_positions as u32, d32, 0, 0, 0, 0, attn_scale, 0.0), n_h, 1, 1, true));
            if want_q8 != 0 {
                layer_body.push((p_q_attn, whisp_push(d32, 0, 0, 0, 0, 0, 0.0, 0.0), d32.div_ceil(256), 1, 1, true));
            }
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.self_o, i_dec_attn, i_dec_sub, Some(dl.self_o_b))?;

            let p_ln2 = push_p(&mut pipes, pipe_whisp_op(
                gpu, WHISP_OP_DEC_LAYERNORM_Q8, 256,
                &keep[i_dec_h], &keep[dl.ln2_w], &keep[dl.ln2_b], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub],
            )?);
            layer_body.push((p_ln2, whisp_push(d32, 1, want_q8, 0, 0, 0, ln_eps, 0.0), 1, 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.cross_q, i_dec_x, i_dec_qkv, Some(dl.cross_q_b))?;
            let p_ca = push_p(&mut pipes, pipe_whisp_op(
                gpu, WHISP_OP_DEC_CROSS_ATTN_D64, 256,
                &keep[i_dec_qkv], &keep[dl.cross_k_cache], &keep[dl.cross_v_cache], &keep[i_state], &keep[i_dec_attn], d, d,
            )?);
            layer_body.push((p_ca, whisp_push(d32, 0, 0, 0, 0, 0, attn_scale, 0.0), n_h, 1, 1, true));
            if want_q8 != 0 {
                layer_body.push((p_q_attn, whisp_push(d32, 0, 0, 0, 0, 0, 0.0, 0.0), d32.div_ceil(256), 1, 1, true));
            }
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.cross_o, i_dec_attn, i_dec_sub, Some(dl.cross_o_b))?;

            let p_ln3 = push_p(&mut pipes, pipe_whisp_op(
                gpu, WHISP_OP_DEC_LAYERNORM_Q8, 256,
                &keep[i_dec_h], &keep[dl.ln3_w], &keep[dl.ln3_b], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub],
            )?);
            layer_body.push((p_ln3, whisp_push(d32, 1, want_q8, 0, 0, 0, ln_eps, 0.0), 1, 1, 1, true));
            // Fold fc1 bias into WHISP_OP_DEC_BIAS_GELU_Q8!
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.fc1, i_dec_x, i_dec_ffn, None)?;
            let p_bg = push_p(&mut pipes, pipe_whisp_op(
                gpu, WHISP_OP_DEC_BIAS_GELU_Q8, 256,
                &keep[i_dec_ffn], &keep[dl.fc1_b], &keep[i_dec_q8], &keep[i_dec_sa], d, d, d,
            )?);
            layer_body.push((p_bg, whisp_push(cfg.dec_ffn_dim as u32, want_q8, 1, 0, 0, 0, 0.0, 0.0), (cfg.dec_ffn_dim as u32).div_ceil(256), 1, 1, true));
            add_dec_gemv(&mut pipes, &mut layer_body, &dl.fc2, i_dec_ffn, i_dec_sub, Some(dl.fc2_b))?;
        }

        let p_dln = push_p(&mut pipes, pipe_whisp_op(
            gpu, WHISP_OP_DEC_LAYERNORM_Q8, 256,
            &keep[i_dec_h], &keep[i_dec_ln_w], &keep[i_dec_ln_b], &keep[i_dec_x], &keep[i_dec_q8], &keep[i_dec_sa], &keep[i_dec_sub],
        )?);
        let mut lm_tail: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        lm_tail.push((p_dln, whisp_push(d32, 1, want_q8, 0, 0, 0, ln_eps, 0.0), 1, 1, 1, true));
        add_dec_gemv(&mut pipes, &mut lm_tail, &lm_head, i_dec_x, i_dec_logits, None)?;
        let p_am = push_p(&mut pipes, pipe_whisp_op(
            gpu, WHISP_OP_DEC_ARGMAX, 256, &keep[i_dec_logits], &keep[i_state], &keep[i_out_toks], d, d, d, d,
        )?);

        let emb_gx = d32.div_ceil(256);
        let no_speech_id = tok.no_speech_token_id().filter(|&id| (id as usize) < cfg.vocab_size);
        let mut prompt_meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        for p_idx in 0..(PROMPT_LEN_FIXED - 1) {
            prompt_meta.push((p_demb, whisp_push(d32, p_idx as u32, 1, 0, 0, 0, 0.0, 0.0), emb_gx, 1, 1, p_idx > 0));
            prompt_meta.extend_from_slice(&layer_body);
            if p_idx == 0 {
                if let Some(ns_id) = no_speech_id {
                    prompt_meta.extend_from_slice(&lm_tail);
                    prompt_meta.push((
                        p_am,
                        whisp_push(cfg.vocab_size as u32, 0, 0, (2 * DEC_BATCH_K) as u32, ns_id + 1, 0, 0.0, 0.0),
                        1, 1, 1, true,
                    ));
                }
            }
        }
        let mut batch_meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();
        for slot in 0..DEC_BATCH_K {
            batch_meta.push((p_demb, whisp_push(d32, 0, 0, 0, 0, 0, 0.0, 0.0), emb_gx, 1, 1, slot > 0));
            batch_meta.extend_from_slice(&layer_body);
            batch_meta.extend_from_slice(&lm_tail);
            batch_meta.push((
                p_am,
                whisp_push(cfg.vocab_size as u32, 1, slot as u32, (DEC_BATCH_K + slot) as u32, 0, 0, 0.0, 0.0),
                1, 1, 1, true,
            ));
        }

        let record = |meta: &[(usize, Vec<u8>, u32, u32, u32, bool)]| -> Result<RecordedCmd> {
            let items: Vec<Item> = meta
                .iter()
                .map(|(pi, pc, gx, gy, gz, bar)| Item::Dispatch3(&pipes[*pi], pc.as_slice(), *gx, *gy, *gz, *bar))
                .collect();
            gpu.record_items(&items)
        };
        let dec_prompt_cmd = record(&prompt_meta)?;
        let dec_batch_cmd = record(&batch_meta)?;
        #[cfg(target_os = "macos")]
        gpu.ensure_imports_resident("Whisper weights")?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.size).sum();
        eprintln!(
            "WhisperGpu loaded: {}L enc + {}L dec (d={}) [{:?}] {:.1} MiB GPU in {:.0} ms",
            cfg.enc_layers, cfg.dec_layers, d_m, quant,
            gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );

        #[cfg(target_os = "macos")]
        let packed_weights = cache.finish_mapped();
        #[cfg(not(target_os = "macos"))]
        cache.finish();

        Ok(Self {
            cfg, tok, mel, quant, gpu_mem_bytes, keep, i_dummy,
            conv1_w, i_conv1_b, conv2_w, i_conv2_b, i_enc_pos, enc_layers, i_enc_ln_w, i_enc_ln_b, dec_layers,
            i_mel_in, i_enc_big1, i_enc_big2, i_enc_h, i_enc_norm, i_enc_q, i_enc_k, i_enc_v, i_enc_attn_o,
            i_state, i_prompt_buf, i_out_toks,
            _dec_pipes: pipes, enc_cmds: HashMap::new(), dec_prompt_cmd, dec_batch_cmd,
            #[cfg(target_os = "macos")]
            _packed_weights: packed_weights,
        })
    }

    fn encoder_bn(&self, _gpu: &Gpu, _t_enc: usize) -> u32 {
        // B390: reuse weights across more frames on full Large v3, not Turbo.
        #[cfg(target_os = "linux")]
        if (_gpu.props.vendor_id, _gpu.props.device_id) == (0x8086, 0xb082)
            && self.quant.enc == WeightFmt::Q4_1 && self.cfg.dec_layers == 32 && _t_enc == 1500
        {
            return 256;
        }
        MM_TILE
    }

    fn build_encoder_cmd(&self, gpu: &Gpu, t_enc: usize) -> Result<(RecordedCmd, Vec<Pipe>)> {
        let mut lp: Vec<Pipe> = Vec::new();
        let push_p = |ps: &mut Vec<Pipe>, p: Pipe| -> usize { ps.push(p); ps.len() - 1 };
        let d = &self.keep[self.i_dummy];
        let mut enc_meta: Vec<(usize, Vec<u8>, u32, u32, u32, bool)> = Vec::new();

        let (bm, bn) = (MM_TILE, self.encoder_bn(gpu, t_enc));
        let push_mm = |ps: &mut Vec<Pipe>,
                       meta: &mut Vec<(usize, Vec<u8>, u32, u32, u32, bool)>,
                       w: &EncW,
                       x_buf: usize,
                       y_buf: usize,
                       n_tok: u32|
         -> Result<()> {
            let p = push_p(ps, pipe_q4_mm_acc(
                gpu, w.fmt, true, 1, bm, bn, false,
                &self.keep[w.ci], &self.keep[w.pi], &self.keep[x_buf], &self.keep[y_buf], d, d,
            )?);
            let pc = bytemuck::bytes_of(&PcQ4Mm { m: w.rows, n: n_tok, k: w.k, split_k: 1, hc: 1 }).to_vec();
            meta.push((p, pc, w.rows.div_ceil(bm), n_tok.div_ceil(bn), 1, true));
            Ok(())
        };

        let d32 = self.cfg.d_model as u32;
        let t_enc32 = t_enc as u32;
        let t_mel32 = (t_enc * 2) as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.head_dim as u32;
        let ffn32 = self.cfg.enc_ffn_dim as u32;
        let ln_eps = 1e-5f32;
        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        let p_im1 = push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_IM2COL_F16, 256, &self.keep[self.i_mel_in], &self.keep[self.i_enc_big2], d, d, d, d, d)?);
        enc_meta.push((p_im1, whisp_push(t_mel32, self.cfg.num_mel_bins as u32, 1, 0, 0, 0, 0.0, 0.0), (self.cfg.num_mel_bins as u32).div_ceil(256), t_mel32, 1, false));
        push_mm(&mut lp, &mut enc_meta, &self.conv1_w, self.i_enc_big2, self.i_enc_big1, t_mel32)?;
        let p_bg1 = push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_BIAS_GELU_F16, 256, &self.keep[self.i_enc_big1], &self.keep[self.i_conv1_b], d, d, d, d, d)?);
        enc_meta.push((p_bg1, whisp_push(d32, 0, 0, 0, 0, 0, 0.0, 0.0), (d32 / 4).div_ceil(256), t_mel32, 1, true));

        let p_im2 = push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_IM2COL_F16, 256, &self.keep[self.i_enc_big1], &self.keep[self.i_enc_big2], d, d, d, d, d)?);
        enc_meta.push((p_im2, whisp_push(t_mel32, d32, 2, 1, 0, 0, 0.0, 0.0), d32.div_ceil(256), t_enc32, 1, true));
        push_mm(&mut lp, &mut enc_meta, &self.conv2_w, self.i_enc_big2, self.i_enc_norm, t_enc32)?;
        let p_c2p = push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_CONV2_POS_INIT, 256, &self.keep[self.i_enc_norm], &self.keep[self.i_conv2_b], &self.keep[self.i_enc_pos], &self.keep[self.i_enc_h], d, d, d)?);
        enc_meta.push((p_c2p, whisp_push(d32, 0, 0, 0, 0, 0, 0.0, 0.0), d32.div_ceil(256), t_enc32, 1, true));

        let p_enc_attn = push_p(&mut lp, pipe_whisp_op(
            gpu, WHISP_OP_ENC_ATTN_D64, ATTN_WG,
            &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], &self.keep[self.i_enc_attn_o], d, d, d,
        )?);

        for l in 0..self.cfg.enc_layers {
            let el = &self.enc_layers[l];
            let (p_ln1, add_prev) = if l == 0 {
                (push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_ENC_LAYERNORM_F16, 256, &self.keep[self.i_enc_h], &self.keep[el.ln1_w], &self.keep[el.ln1_b], &self.keep[self.i_enc_norm], d, d, d)?), 0u32)
            } else {
                let prev = &self.enc_layers[l - 1];
                (push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_ENC_LAYERNORM_F16, 256, &self.keep[self.i_enc_h], &self.keep[el.ln1_w], &self.keep[el.ln1_b], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_big2], &self.keep[prev.fc2_b], d)?), 1u32)
            };
            enc_meta.push((p_ln1, whisp_push(d32, add_prev, 0, 0, 0, 0, ln_eps, 0.0), t_enc32, 1, 1, true));
            push_mm(&mut lp, &mut enc_meta, &el.qkv, self.i_enc_norm, self.i_enc_big1, t_enc32)?;
            let p_qkv = push_p(&mut lp, pipe_whisp_op(
                gpu, WHISP_OP_ENC_QKV_BIAS_SPLIT, 256,
                &self.keep[self.i_enc_big1], &self.keep[el.q_b], &self.keep[el.v_b], &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], d,
            )?);
            enc_meta.push((p_qkv, whisp_push(t_enc32, n_h, dh, 0, 0, 0, 0.0, 0.0), t_enc32, 1, 1, true));
            enc_meta.push((p_enc_attn, whisp_push(t_enc32, n_h, 0, 0, 0, 0, attn_scale, 0.0), t_enc32.div_ceil(ATTN_ROWS), n_h, 1, true));
            push_mm(&mut lp, &mut enc_meta, &el.o_proj, self.i_enc_attn_o, self.i_enc_big2, t_enc32)?;

            let p_ln2 = push_p(&mut lp, pipe_whisp_op(
                gpu, WHISP_OP_ENC_LAYERNORM_F16, 256,
                &self.keep[self.i_enc_h], &self.keep[el.ln2_w], &self.keep[el.ln2_b], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_big2], &self.keep[el.o_b], d,
            )?);
            enc_meta.push((p_ln2, whisp_push(d32, 1, 0, 0, 0, 0, ln_eps, 0.0), t_enc32, 1, 1, true));
            push_mm(&mut lp, &mut enc_meta, &el.fc1, self.i_enc_norm, self.i_enc_big1, t_enc32)?;
            let p_gelu = push_p(&mut lp, pipe_whisp_op(gpu, WHISP_OP_BIAS_GELU_F16, 256, &self.keep[self.i_enc_big1], &self.keep[el.fc1_b], d, d, d, d, d)?);
            enc_meta.push((p_gelu, whisp_push(ffn32, 0, 0, 0, 0, 0, 0.0, 0.0), (ffn32 / 4).div_ceil(256), t_enc32, 1, true));
            push_mm(&mut lp, &mut enc_meta, &el.fc2, self.i_enc_big1, self.i_enc_big2, t_enc32)?;
        }

        let last_enc = self.enc_layers.last().unwrap();
        let p_eln = push_p(&mut lp, pipe_whisp_op(
            gpu, WHISP_OP_ENC_LAYERNORM_F16, 256,
            &self.keep[self.i_enc_h], &self.keep[self.i_enc_ln_w], &self.keep[self.i_enc_ln_b], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_big2], &self.keep[last_enc.fc2_b], d,
        )?);
        enc_meta.push((p_eln, whisp_push(d32, 1, 0, 0, 0, 0, ln_eps, 0.0), t_enc32, 1, 1, true));

        for l in 0..self.cfg.dec_layers {
            let dl = &self.dec_layers[l];
            push_mm(&mut lp, &mut enc_meta, &dl.cross_kv, self.i_enc_norm, self.i_enc_big2, t_enc32)?;
            let p_ckv = push_p(&mut lp, pipe_whisp_op(
                gpu, WHISP_OP_CROSS_KV_SPLIT, dh,
                &self.keep[self.i_enc_big2], &self.keep[dl.cross_v_b], &self.keep[dl.cross_k_cache], &self.keep[dl.cross_v_cache], d, d, d,
            )?);
            enc_meta.push((p_ckv, whisp_push(t_enc32, n_h, dh, 0, 0, 0, 0.0, 0.0), t_enc32, n_h, 1, true));
        }

        let items: Vec<Item> = enc_meta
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
        task: &str,
        max_tokens: usize,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        self.transcribe_chunk_with_filter(gpu, pcm, lang, task, max_tokens, &WhisperFilterOptions::default())
    }

    pub fn transcribe_chunk_with_filter(
        &mut self,
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
        filter: &WhisperFilterOptions,
    ) -> Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / WHISPER_SAMPLE_RATE as f64;

        // Classic 30-second (1500-frame) Whisper window by default for exact OpenAI/HF parity across all quants.
        // Set WHISPER_DYNAMIC=1 (recommended with `f16` / `hybrid_q4`) to trim trailing silence to a multiple of 64 frames (~3x faster on 10s clips).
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
        gpu.write_buf(&self.keep[self.i_mel_in], bytemuck::cast_slice(&mel_data))?;
        if !self.enc_cmds.contains_key(&t_enc) {
            if self.enc_cmds.len() >= 8 {
                if let Some(old_k) = self.enc_cmds.keys().next().copied() {
                    self.enc_cmds.remove(&old_k);
                }
            }
            let entry = self.build_encoder_cmd(gpu, t_enc)?;
            self.enc_cmds.insert(t_enc, entry);
        }
        let (enc_cmd, _) = self.enc_cmds.get(&t_enc).unwrap();
        let _ = gpu.submit_recorded(enc_cmd)?;
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1e3;
        if std::env::var("WHISP_PROFILE").ok().as_deref() == Some("1") {
            self.profile_encoder(gpu, t_enc)?;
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
        gpu.write_buf(&self.keep[self.i_prompt_buf], bytemuck::cast_slice(&p_arr))?;
        let st_init: [u32; 4] = [prompt[0], 0, t_enc32, 0];
        gpu.write_buf(&self.keep[self.i_state], bytemuck::cast_slice(&st_init))?;
        let _ = gpu.submit_recorded(&self.dec_prompt_cmd)?;
        let has_ns = self.tok.no_speech_token_id().is_some_and(|id| (id as usize) < self.cfg.vocab_size);
        let mut out_words = [0u32; DEC_BATCH_K * 2 + 1];
        let no_speech_prob = if has_ns {
            gpu.read_buf(&self.keep[self.i_out_toks], bytemuck::cast_slice_mut(&mut out_words))?;
            Some(f32::from_bits(out_words[2 * DEC_BATCH_K]))
        } else {
            None
        };

        let st_gen: [u32; 4] = [prompt[PROMPT_LEN_FIXED - 1], (PROMPT_LEN_FIXED - 1) as u32, t_enc32, 0];
        gpu.write_buf(&self.keep[self.i_state], bytemuck::cast_slice(&st_gen))?;

        let mut out_ids = Vec::with_capacity(max_gen.min(128));
        let mut sum_logprob = 0.0f64;
        let mut lp_count = 0usize;
        let mut loop_detected = false;
        'r#gen: while out_ids.len() < max_gen {
            let _ = gpu.submit_recorded(&self.dec_batch_cmd)?;
            gpu.read_buf(&self.keep[self.i_out_toks], bytemuck::cast_slice_mut(&mut out_words[..DEC_BATCH_K * 2]))?;
            for s in 0..DEC_BATCH_K {
                if out_ids.len() >= max_gen {
                    break 'r#gen;
                }
                let next_tok = out_words[s];
                let next_lp = f32::from_bits(out_words[DEC_BATCH_K + s]);
                sum_logprob += next_lp as f64;
                lp_count += 1;
                if next_tok == self.cfg.eos_token_id {
                    break 'r#gen;
                }
                out_ids.push(next_tok);
                if filter.is_active() && has_token_repeat_loop(&out_ids) {
                    loop_detected = true;
                    break 'r#gen;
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
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
    ) -> Result<(String, CohereTiming)> {
        self.transcribe_with_filter(gpu, pcm, lang, task, max_tokens, &WhisperFilterOptions::default())
    }

    pub fn transcribe_with_filter(
        &mut self,
        gpu: &Gpu,
        pcm: &[f32],
        lang: Option<&str>,
        task: &str,
        max_tokens: usize,
        filter: &WhisperFilterOptions,
    ) -> Result<(String, CohereTiming)> {
        if pcm.len() <= WHISPER_CHUNK_SAMPLES {
            let (txt, _, tm) = self.transcribe_chunk_with_filter(gpu, pcm, lang, task, max_tokens, filter)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::new();
        let mut total = CohereTiming { audio_s: pcm.len() as f64 / WHISPER_SAMPLE_RATE as f64, ..Default::default() };
        let mut stats = WhisperChunkStats::new();
        for ch in pcm.chunks(WHISPER_CHUNK_SAMPLES) {
            let (txt, _, tm) = self.transcribe_chunk_with_filter(gpu, ch, lang, task, max_tokens, filter)?;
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

    fn profile_encoder(&self, gpu: &Gpu, t_enc: usize) -> Result<()> {
        let d = &self.keep[self.i_dummy];
        let el = &self.enc_layers[0];
        let t32 = t_enc as u32;
        let d32 = self.cfg.d_model as u32;
        let n_h = self.cfg.enc_heads as u32;
        let dh = self.cfg.head_dim as u32;
        let ffn32 = self.cfg.enc_ffn_dim as u32;
        let n_l = self.cfg.enc_layers as f64;

        let time_op = |p: &Pipe, pc: &[u8], gx: u32, gy: u32| -> Result<f64> {
            let cmd = gpu.record_items(&[Item::Dispatch3(p, pc, gx, gy, 1, false)])?;
            let _ = gpu.submit_recorded(&cmd)?;
            let t0 = Instant::now();
            for _ in 0..5 { let _ = gpu.submit_recorded(&cmd)?; }
            Ok(t0.elapsed().as_secs_f64() * 1e3 / 5.0)
        };
        let bn = self.encoder_bn(gpu, t_enc);
        let time_mm = |w: &EncW, xb: usize, yb: usize| -> Result<f64> {
            let p = pipe_q4_mm_acc(gpu, w.fmt, true, 1, MM_TILE, bn, false, &self.keep[w.ci], &self.keep[w.pi], &self.keep[xb], &self.keep[yb], d, d)?;
            let pc_s = PcQ4Mm { m: w.rows, n: t32, k: w.k, split_k: 1, hc: 1 };
            time_op(&p, bytemuck::bytes_of(&pc_s), w.rows.div_ceil(MM_TILE), t32.div_ceil(bn))
        };

        let t_qkv = time_mm(&el.qkv, self.i_enc_norm, self.i_enc_big1)?;
        let t_o = time_mm(&el.o_proj, self.i_enc_attn_o, self.i_enc_big2)?;
        let t_fc1 = time_mm(&el.fc1, self.i_enc_norm, self.i_enc_big1)?;
        let t_fc2 = time_mm(&el.fc2, self.i_enc_big1, self.i_enc_big2)?;
        let p_att = pipe_whisp_op(gpu, WHISP_OP_ENC_ATTN_D64, ATTN_WG, &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], &self.keep[self.i_enc_attn_o], d, d, d)?;
        let t_att = time_op(&p_att, &whisp_push(t32, n_h, 0, 0, 0, 0, 1.0 / (dh as f32).sqrt(), 0.0), t32.div_ceil(ATTN_ROWS), n_h)?;
        let p_sp = pipe_whisp_op(gpu, WHISP_OP_ENC_QKV_BIAS_SPLIT, 256, &self.keep[self.i_enc_big1], &self.keep[el.q_b], &self.keep[el.v_b], &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], d)?;
        let t_sp = time_op(&p_sp, &whisp_push(t32, n_h, dh, 0, 0, 0, 0.0, 0.0), t32, 1)?;
        let p_ln = pipe_whisp_op(gpu, WHISP_OP_ENC_LAYERNORM_F16, 256, &self.keep[self.i_enc_h], &self.keep[el.ln2_w], &self.keep[el.ln2_b], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_big2], &self.keep[el.o_b], d)?;
        let t_ln = time_op(&p_ln, &whisp_push(d32, 1, 0, 0, 0, 0, 1e-5, 0.0), t32, 1)?;
        let p_ge = pipe_whisp_op(gpu, WHISP_OP_BIAS_GELU_F16, 256, &self.keep[self.i_enc_big1], &self.keep[el.fc1_b], d, d, d, d, d)?;
        let t_ge = time_op(&p_ge, &whisp_push(ffn32, 0, 0, 0, 0, 0, 0.0, 0.0), (ffn32 / 4).div_ceil(256), t32)?;

        let gemm = n_l * (t_qkv + t_o + t_fc1 + t_fc2);
        let non_g = n_l * (t_att + t_sp + 2.0 * t_ln + t_ge);
        eprintln!(
            "WHISP_PROFILE (T={t_enc}, {n_l}L): GEMM~{gemm:.1}ms (qkv={t_qkv:.2} o={t_o:.2} fc1={t_fc1:.2} fc2={t_fc2:.2}) | non-GEMM~{non_g:.1}ms (attn={t_att:.2} split={t_sp:.2} ln={t_ln:.2} gelu={t_ge:.2})"
        );
        Ok(())
    }
}
