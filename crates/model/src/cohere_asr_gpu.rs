//! Vulkan / Metal inference engine for Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B).
//!
//! - Reuses `qwen4_mm` for Conformer encoder & cross-attention KV projections.
//! - Uses Q8, low-bit or floating-point GEMV for the autoregressive decoder.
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
use crate::cohere_audio::{split_audio_chunks, MelFrontend, N_MELS, SAMPLE_RATE};
pub use crate::cohere_asr::{
    quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows, quantize_q8_0_rows, CohereQuant, CohereTiming,
    WeightFmt,
};
use crate::safetensors::Safetensors;
use crate::asr_cache::Cache;
use std::borrow::Cow;

/// Use the same matrix and subgroup requirements as the hardware probe.
#[cfg(not(target_os = "macos"))]
pub(crate) fn check_asr_device(gpu: &Gpu) -> Result<()> {
    anyhow::ensure!(
        gpu.supports_asr(),
        "Vulkan ASR requires SIMD32 plus Xe SIMD16 XMX or RDNA Wave32 WMMA with FP32 accumulation"
    );
    Ok(())
}

const MAX_MEL_FRAMES: usize = 3600; // >35s @ 100 Hz
const MAX_ENC_FRAMES: usize = 512;  // 35s @ 12.5 Hz = 438 <= 512
const MAX_DEC_TOKENS: usize = 512;
const DEC_BATCH_K: usize = 4;
const PROMPT_LEN_FIXED: usize = 6;
// Both kernels process 32 queries per group. RDNA uses two Wave32 WMMA tiles.
const ATTN_WG: u32 = if cfg!(target_os = "macos") { 128 } else { 64 };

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

pub(crate) struct EncW {
    pub ci: usize,
    pub pi: usize,
    pub fmt: u32,
    pub rows: u32,
    pub k: u32,
}

impl EncW {
    fn decoder(self) -> DecW {
        DecW { ci: self.ci, pi: self.pi, rows: self.rows, k: self.k }
    }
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
    i_state: usize,        // [4] u32: [tok_id, pos, t_enc, pad]
    i_prompt_buf: usize,   // [16] u32
    i_out_toks: usize,     // [DEC_BATCH_K] u32
    i_cross_attn_w: usize, // [MAX_DEC_TOKENS, dec_heads, MAX_ENC_FRAMES] F32 (layer-summed cross-attn weights for DTW)

    // Reusable GPU pipelines & recorded graphs
    _dec_pipes: Vec<Pipe>,
    enc_cmds: HashMap<(usize, usize), (RecordedCmd, Vec<Pipe>)>, // keyed by (mel_frames, t_enc)
    dec_batch_cmd: RecordedCmd,                                   // runs DEC_BATCH_K decode steps in 1 GPU submission!
    dec_prompt_cmd: RecordedCmd,                                  // runs all 5 prompt prefill tokens in 1 GPU submission!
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

fn q41_scalar(src: &[f32], codes: &mut [u8], params: &mut [u16]) {
    for ((x, c), p) in src.chunks_exact(32).zip(codes.chunks_exact_mut(16)).zip(params.chunks_exact_mut(2)) {
        let min = x.iter().copied().fold(f32::INFINITY, f32::min);
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let d = f16::from_f32((max - min) * (1.0 / 15.0));
        let m = f16::from_f32(min);
        p.copy_from_slice(&[d.to_bits(), m.to_bits()]);
        let inv = if d.to_f32() > 0.0 { 1.0 / d.to_f32() } else { 0.0 };
        let q = |v: f32| ((v - m.to_f32()) * inv).round().clamp(0.0, 15.0) as u8;
        for j in 0..16 { c[j] = q(x[j]) | (q(x[j + 16]) << 4); }
    }
}

// Zen 5: load the two nibble planes as a pair of 16-lane vectors. Keep
// the same half-rounded scale and minimum as the portable quantizer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn q41_avx512(src: &[f32], codes: &mut [u8], params: &mut [u16], tile_k: usize) {
    use std::arch::x86_64::*;
    for (i, x) in src.chunks_exact(32).enumerate() {
        let block = if tile_k == 0 { i } else {
            let row = i / tile_k;
            (row & !31) * tile_k + (i % tile_k) * 32 + row % 32
        };
        let c = &mut codes[block*16..block*16+16];
        let p = &mut params[block*2..block*2+2];
        // SAFETY: the chunks above contain exactly 32 floats and 16 output bytes.
        let lo = unsafe { _mm512_loadu_ps(x.as_ptr()) };
        let hi = unsafe { _mm512_loadu_ps(x.as_ptr().add(16)) };
        let min = _mm512_reduce_min_ps(_mm512_min_ps(lo, hi));
        let max = _mm512_reduce_max_ps(_mm512_max_ps(lo, hi));
        let d = f16::from_f32((max - min) * (1.0 / 15.0));
        let m = f16::from_f32(min);
        p.copy_from_slice(&[d.to_bits(), m.to_bits()]);
        let inv = _mm512_set1_ps(if d.to_f32() > 0.0 { 1.0 / d.to_f32() } else { 0.0 });
        let offset = _mm512_set1_ps(m.to_f32());
        let q = |v| {
            let y = _mm512_mul_ps(_mm512_sub_ps(v, offset), inv);
            let y = _mm512_min_ps(_mm512_max_ps(y, _mm512_setzero_ps()), _mm512_set1_ps(15.0));
            // Match Rust round() at half-integers, including the float just below 0.5.
            let i = _mm512_cvttps_epi32(y);
            let cutoff = _mm512_add_ps(_mm512_cvtepi32_ps(i), _mm512_set1_ps(0.5));
            let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(y, cutoff);
            _mm512_mask_add_epi32(i, up, i, _mm512_set1_epi32(1))
        };
        let packed = _mm512_or_si512(q(lo), _mm512_slli_epi32::<4>(q(hi)));
        unsafe { _mm_storeu_si128(c.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(packed)) };
    }
}

#[test]
fn asr_q41_matches_scalar() {
    let (rows, k) = (288usize, 1024usize);
    let mut data: Vec<_> = (0..rows * k).map(|i| ((i.wrapping_mul(31337usize) % 65537) as f32 - 32000.0) / 8192.0).collect();
    data[..32].fill(-0.125);
    data[32..64].fill(0.5);
    data[32] = 0.0;
    data[33] = 15.0;
    data[34] = 0.5f32.next_down();
    let mut c = vec![0; data.len() / 2];
    let mut p = vec![0; data.len() / 16];
    q41_scalar(&data, &mut c, &mut p);
    let (codes, params) = pack_q41(&data, rows, k, false);
    assert_eq!(codes, c);
    assert_eq!(params, p);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        let (codes, params) = pack_q41(&data, rows, k, true);
        for r in 0..rows {
            for b in 0..k/32 {
                let i = r * (k/32) + b;
                let j = (r/32) * k + b * 32 + r%32;
                assert_eq!(codes[j*16..j*16+16], c[i*16..i*16+16]);
                assert_eq!(params[j*2..j*2+2], p[i*2..i*2+2]);
            }
        }
    }
}

/// Quantize F32 matrices into separate Q4_1 codes and half2(d, m) streams.
fn pack_q41(data: &[f32], rows: usize, k: usize, tiled: bool) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(data.len(), rows * k);
    assert_eq!(k % 32, 0);
    let mut codes = vec![0u8; data.len() / 2];
    let mut params = vec![0u16; data.len() / 16];
    let quant = |x: &[f32], c: &mut [u8], p: &mut [u16]| {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: checked the only additional CPU feature above.
            return unsafe { q41_avx512(x, c, p, if tiled { k/32 } else { 0 }) };
        }
        q41_scalar(x, c, p);
    };
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(12);
    // Don't launch a dozen threads for small projections. Run the first
    // chunk on the calling thread while the other chunks are in flight.
    let alignment = if tiled { 32*k } else { 32 };
    let chunk = data.len().div_ceil(threads).max(256 * 1024).next_multiple_of(alignment);
    std::thread::scope(|s| {
        let mut parts = data.chunks(chunk).zip(codes.chunks_mut(chunk/2)).zip(params.chunks_mut(chunk/16));
        let first = parts.next();
        for ((x, c), p) in parts { s.spawn(move || quant(x, c, p)); }
        if let Some(((x, c), p)) = first { quant(x, c, p); }
    });
    (codes, params)
}

fn tiled_q41(rows: usize, k: usize) -> bool {
    #[cfg(all(target_arch = "x86_64", not(target_os = "macos")))]
    let tiled = k >= 1024 && rows % 32 == 0 && is_x86_feature_detected!("avx512f");
    #[cfg(not(all(target_arch = "x86_64", not(target_os = "macos"))))]
    let tiled = false;
    tiled
}

impl Cache {
    pub(crate) fn half(&mut self, keep: &mut Vec<Buf>, gpu: &Gpu, dummy: usize,
        st: &Safetensors, name: &str, rows: usize, k: usize) -> Result<EncW> {
        self.matrix(keep, gpu, dummy, name, rows, k, WeightFmt::F16, false,
            || st.f32_weights(name))
    }

    pub(crate) fn matrix<'a>(
        &mut self, keep: &mut Vec<Buf>, gpu: &Gpu, dummy: usize, name: &str,
        rows: usize, k: usize, mode: WeightFmt, encoder: bool,
        load: impl FnOnce() -> Result<Cow<'a, [f32]>>,
    ) -> Result<EncW> {
        let tiled = encoder && mode == WeightFmt::Q4_1 && tiled_q41(rows, k);
        let fmt = if tiled { kernels::qwen4::Q4_MM_Q4_1_TILE } else { mode.mm_fmt() };
        let n = rows.checked_mul(k).filter(|&n| n <= usize::MAX/2)
            .ok_or_else(|| anyhow::anyhow!("invalid ASR matrix size: {name}"))?;
        let (nc, np) = match mode {
            WeightFmt::Bf16 | WeightFmt::F16 => (2*n, 0),
            WeightFmt::Q4_0 => (n/2, n/16),
            WeightFmt::Q4_1 => (n/2, n/8),
            WeightFmt::Q5_0 => (n/2, n/32*6),
            WeightFmt::Q8_0 => (n, n/16),
        };
        anyhow::ensure!(n > 0 && (np == 0 || k % 32 == 0), "invalid ASR dimensions: {name}");
        let key = format!("{name}:{rows}:{k}:{fmt}\0");
        if let Some(result) = self.get_gpu(key.as_bytes(), nc, np, gpu, keep, dummy) {
            let (ci, pi) = result?;
            return Ok(EncW { ci, pi, fmt, rows: rows as u32, k: k as u32 });
        }
        let mut upload = |codes: &[u8], params: &[u8]| -> Result<EncW> {
            let ci = alloc_bytes(keep, gpu, nc as u64)?;
            gpu.write_buf(&keep[ci], codes)?;
            let pi = if np == 0 { dummy } else {
                let pi = alloc_bytes(keep, gpu, np as u64)?;
                gpu.write_buf(&keep[pi], params)?;
                pi
            };
            Ok(EncW { ci, pi, fmt, rows: rows as u32, k: k as u32 })
        };
        let x = load()?;
        anyhow::ensure!(x.len() == n, "wrong tensor size for {name}: {} != {n}", x.len());
        let (codes, params) = match mode {
            WeightFmt::Q4_0 => quantize_q4_0_rows(&x, rows, k),
            WeightFmt::Q4_1 => pack_q41(&x, rows, k, tiled),
            WeightFmt::Q5_0 => quantize_q5_0_rows(&x, rows, k),
            WeightFmt::Q8_0 => quantize_q8_0_rows(&x, rows, k),
            WeightFmt::F16 | WeightFmt::Bf16 => {
                let bits: Vec<u16> = x.iter().map(|&v| if mode == WeightFmt::F16 {
                    f16::from_f32(v).to_bits()
                } else { bf16::from_f32(v).to_bits() }).collect();
                let bytes = bytemuck::cast_slice(&bits);
                self.put(key.as_bytes(), bytes, &[]);
                return upload(bytes, &[]);
            }
        };
        let params = bytemuck::cast_slice(&params);
        self.put(key.as_bytes(), &codes, params);
        upload(&codes, params)
    }
}

#[cfg(test)]
fn upload_dec_w(
    keep: &mut Vec<Buf>,
    gpu: &Gpu,
    i_dummy: usize,
    data_f32: &[f32],
    rows: usize,
    k: usize,
    fmt: WeightFmt,
) -> Result<DecW> {
    Ok(Cache::default().matrix(keep, gpu, i_dummy, "test", rows, k, fmt, false,
        || Ok(Cow::Borrowed(data_f32)))?.decoder())
}

impl CohereAsrGpu {
    pub fn load(gpu: &Gpu, dir: &Path, quant: CohereQuant) -> Result<Self> {
        let t0 = Instant::now();
        #[cfg(not(target_os = "macos"))]
        check_asr_device(gpu)?;
        let cfg = CohereAsrConfig::from_dir(dir)?;
        anyhow::ensure!(
            matches!((cfg.enc_dim, cfg.enc_head_dim), (768, 96) | (1280, 160))
                && cfg.enc_heads == 8 && cfg.enc_conv_kernel == 9 && cfg.enc_layers > 0
                && cfg.enc_sub_channels == 256 && cfg.enc_sub_factor == 8 && cfg.num_mel_bins == N_MELS
                && (cfg.dec_dim, cfg.dec_heads, cfg.dec_kv_heads, cfg.dec_head_dim) == (1024, 8, 4, 128),
            "unsupported Cohere ASR dimensions (expected Transcribe 2.0 Nano or Full)"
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
        let mut cache = Cache::open_gpu(dir, &st, &format!("cohere-{enc_mode:?}-{dec_mode:?}"));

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
            c3_w: cache.half(&mut keep, gpu, i_dummy, &st, "encoder.pre_encode.conv.3.weight", 256, 256)?,
            c3_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.3.bias")?)?,
            c5_w: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.5.weight")?)?,
            c5_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.5.bias")?)?,
            c6_w: cache.half(&mut keep, gpu, i_dummy, &st, "encoder.pre_encode.conv.6.weight", 256, 256)?,
            c6_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.conv.6.bias")?)?,
            out_w: cache.half(&mut keep, gpu, i_dummy, &st, "encoder.pre_encode.out.weight",
                cfg.enc_dim, cfg.enc_sub_channels * (cfg.num_mel_bins / cfg.enc_sub_factor))?,
            out_b: upload_f32(&mut keep, gpu, &st.read_f32("encoder.pre_encode.out.bias")?)?,
        };

        // 2. Encoder Conformer layers (24 Nano / 48 Full)
        let mut scratch = Vec::new();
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

            let mut matrix = |keep: &mut Vec<Buf>, names: &[&str], rows, k| {
                let names: Vec<_> = names.iter().map(|n| format!("{p}.{n}.weight")).collect();
                cache.matrix(keep, gpu, i_dummy, &names.join("+"), rows, k, enc_mode, true, || {
                    st.concat_f32_into(&names, &mut scratch)?;
                    Ok(Cow::Borrowed(scratch.as_slice()))
                })
            };
            let ff1_gu = matrix(&mut keep, &["feed_forward1.gate_proj", "feed_forward1.up_proj"],
                2 * cfg.enc_inter, cfg.enc_dim)?;
            let ff1_gu_b = upload_f32(
                &mut keep, gpu,
                &st.concat_f32(&[format!("{p}.feed_forward1.gate_proj.bias"), format!("{p}.feed_forward1.up_proj.bias")])?,
            )?;
            let ff1_dn = matrix(&mut keep, &["feed_forward1.down_proj"], cfg.enc_dim, cfg.enc_inter)?;
            let ff1_dn_b = upload_f32(&mut keep, gpu, &st.read_f32(&format!("{p}.feed_forward1.down_proj.bias"))?)?;

            let qkv = matrix(&mut keep, &["self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v"],
                3 * cfg.enc_dim, cfg.enc_dim)?;
            let o_proj = matrix(&mut keep, &["self_attn.linear_out"], cfg.enc_dim, cfg.enc_dim)?;
            let pw1 = matrix(&mut keep, &["conv.pointwise_conv1"], 2 * cfg.enc_dim, cfg.enc_dim)?;
            let pw2 = matrix(&mut keep, &["conv.pointwise_conv2"], cfg.enc_dim, cfg.enc_dim)?;
            let ff2_gu = matrix(&mut keep, &["feed_forward2.gate_proj", "feed_forward2.up_proj"],
                2 * cfg.enc_inter, cfg.enc_dim)?;
            let ff2_gu_b = upload_f32(
                &mut keep, gpu,
                &st.concat_f32(&[format!("{p}.feed_forward2.gate_proj.bias"), format!("{p}.feed_forward2.up_proj.bias")])?,
            )?;
            let ff2_dn = matrix(&mut keep, &["feed_forward2.down_proj"], cfg.enc_dim, cfg.enc_inter)?;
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
        drop(scratch);
        let enc_bridge = cache.matrix(&mut keep, gpu, i_dummy, "encoder_bridge", cfg.dec_dim,
            cfg.enc_dim, WeightFmt::F16, true, || st.f32_weights("transf_decoder._decoder.encoder_bridge.weight"))?;

        // 3. Decoder layers (4 Nano / 8 Full)
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        let q_dim = cfg.dec_heads * cfg.dec_head_dim;
        let kv_dim = cfg.dec_kv_heads * cfg.dec_head_dim;
        for l in 0..cfg.dec_layers {
            let p = format!("transf_decoder._decoder.layers.{l}");
            let mut matrix = |names: &[&str], rows, k, mode| {
                let names: Vec<_> = names.iter().map(|n| format!("{p}.{n}.weight")).collect();
                cache.matrix(&mut keep, gpu, i_dummy, &names.join("+"), rows, k, mode, false,
                    || Ok(Cow::Owned(st.concat_f32(&names)?)))
            };
            let self_qkv = matrix(&["self_attention.q_proj", "self_attention.k_proj", "self_attention.v_proj"],
                q_dim + 2 * kv_dim, cfg.dec_dim, dec_mode)?.decoder();
            let self_o = matrix(&["self_attention.o_proj"], cfg.dec_dim, q_dim, dec_mode)?.decoder();
            let cross_q = matrix(&["cross_attention.q_proj"], q_dim, cfg.dec_dim, dec_mode)?.decoder();
            let cross_kv = matrix(&["cross_attention.k_proj", "cross_attention.v_proj"],
                2 * q_dim, cfg.dec_dim, WeightFmt::F16)?;
            let cross_o = matrix(&["cross_attention.o_proj"], cfg.dec_dim, q_dim, dec_mode)?.decoder();
            let ffn_gu = matrix(&["ffn.gate_proj", "ffn.up_proj"], 2 * cfg.dec_inter, cfg.dec_dim, dec_mode)?.decoder();
            let ffn_dn = matrix(&["ffn.down_proj"], cfg.dec_dim, cfg.dec_inter, dec_mode)?.decoder();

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
        let embedding = || st.f32_weights("transf_decoder._decoder.embedding.token_embedding.weight");
        let embed = cache.matrix(&mut keep, gpu, i_dummy, "embedding", cfg.vocab_size,
            cfg.dec_dim, WeightFmt::F16, false, embedding)?;
        let i_embed_f16 = embed.ci;
        let lm_head = if dec_mode == WeightFmt::F16 { embed.decoder() } else {
            cache.matrix(&mut keep, gpu, i_dummy, "lm_head", cfg.vocab_size,
                cfg.dec_dim, dec_mode, false, embedding)?.decoder()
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
        let i_cross_attn_w = keep.len();
        keep.push(gpu.alloc_readback((MAX_DEC_TOKENS * cfg.dec_heads * MAX_ENC_FRAMES * 4) as u64)?);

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
                &keep[dl.cross_k_cache], &keep[dl.cross_v_cache], &keep[i_state], &keep[i_dec_attn], &keep[i_cross_attn_w],
            )?);
            let ca_rec_mode = if l == 0 { 1u32 } else { 2u32 };
            layer_body.push((p_ca, cohere_push(MAX_ENC_FRAMES as u32, 0, ca_rec_mode, 0, 0, 0, cfg.dec_rms_eps, 0.0), cfg.dec_heads as u32, 1, 1, true));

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
        #[cfg(target_os = "macos")]
        gpu.ensure_imports_resident("Cohere ASR weights")?;

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.size).sum();
        eprintln!(
            "CohereAsrGpu loaded: {}L enc (d={}) + {}L dec (d={}) [{:?}] {:.1} MiB GPU in {:.0} ms",
            cfg.enc_layers, cfg.enc_dim, cfg.dec_layers, cfg.dec_dim, quant,
            gpu_mem_bytes as f64 / (1024.0 * 1024.0), t0.elapsed().as_secs_f64() * 1e3
        );

        #[cfg(target_os = "macos")]
        let packed_weights = cache.finish_mapped();
        #[cfg(not(target_os = "macos"))]
        cache.finish();

        Ok(Self {
            cfg, tok, mel, quant, gpu_mem_bytes, keep, i_dummy, i_enc_rope_cs, sub, enc_layers, i_enc_final_norm, enc_bridge,
            dec_layers,
            i_mel_in, i_sub0, i_sub1, i_sub_dw, i_sub_pw, i_sub_flat, i_enc_h, i_enc_norm, i_enc_gu, i_enc_act,
            i_enc_tmp, i_enc_qkv, i_enc_q, i_enc_k, i_enc_v, i_enc_attn_o, i_enc_bridge_out, i_cross_kv_tmp,
            i_state, i_prompt_buf, i_out_toks, i_cross_attn_w,
            _dec_pipes: pipes, enc_cmds: HashMap::new(), dec_batch_cmd, dec_prompt_cmd,
            #[cfg(target_os = "macos")]
            _packed_weights: packed_weights,
        })
    }

    fn encoder_tile(&self, gpu: &Gpu, t_enc: usize) -> (u32, u32) {
        // RDNA rereads the entire weight matrix for each frame tile. Avoid
        // doubling that traffic just to save padding on the final tile.
        let (bm, bn) = if cfg!(target_os = "macos") {
            (64, if (1..=32).contains(&(t_enc % 64)) { 32 } else { 64 })
        } else if t_enc <= 32 {
            (64, 32)
        } else if gpu.coopmat.f16_m == 8 && (129..=192).contains(&t_enc) {
            // Three Xe tiles instead of padding the second 128-frame tile to 256.
            (64, 64)
        } else if self.cfg.enc_dim == 1280 && t_enc >= 96 {
            (128, 128)
        } else {
            (64, 64)
        };
        let bm = std::env::var("COHERE_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(bm);
        let bn = std::env::var("COHERE_BN").ok().and_then(|v| v.parse().ok()).unwrap_or(bn);
        (bm, bn)
    }

    fn build_encoder_cmd(&self, gpu: &Gpu, mel_frames: usize, t_enc: usize) -> Result<(RecordedCmd, Vec<Pipe>)> {
        let (bm, bn) = self.encoder_tile(gpu, t_enc);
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
            gpu, COHERE_OP_ENC_ATTN, attn_d_max, ATTN_WG,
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

        // 3. Decoder prompt prefill followed by fixed-size recorded decode batches.
        let t_dec_start = Instant::now();
        let prompt = self.tok.build_prompt(lang, mode, pnc)?;
        anyhow::ensure!(prompt.len() == PROMPT_LEN_FIXED, "expected {PROMPT_LEN_FIXED} prompt tokens, got {}", prompt.len());
        // Even a partial final batch executes all four KV writes. The first
        // step replays the last prompt position.
        let capacity = MAX_DEC_TOKENS - (prompt.len() - 1);
        let max_gen = max_tokens.min(capacity / DEC_BATCH_K * DEC_BATCH_K);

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
        let text = self.tok.decode(&out_ids);

        // Extract frame-accurate word timestamps via cross-attention DTW.
        let words = if !out_ids.is_empty() && t_enc > 0 {
            let n_heads = self.cfg.dec_heads;
            let row_floats = n_heads * MAX_ENC_FRAMES;
            let start_row = PROMPT_LEN_FIXED - 1;
            let total_floats = out_ids.len() * row_floats;
            let mut attn_w = vec![0.0f32; total_floats];
            let byte_off = (start_row * row_floats * 4) as u64;
            if gpu
                .read_buf_at(&self.keep[self.i_cross_attn_w], byte_off, bytemuck::cast_slice_mut(&mut attn_w))
                .is_ok()
            {
                crate::cohere_asr::align_word_timestamps_dtw(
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
        let mut total = CohereTiming {
            audio_s: pcm.len() as f64 / SAMPLE_RATE as f64,
            timestamps_exact: true,
            ..Default::default()
        };
        let mut offset_samples = 0usize;
        for ch in chunks {
            let offset_s = offset_samples as f64 / SAMPLE_RATE as f64;
            let (txt, _, tm) = self.transcribe_chunk(gpu, ch, lang, mode, pnc, max_tokens)?;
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

    #[allow(dead_code)]
    fn profile_encoder_breakdown(&self, gpu: &Gpu, mel_frames: usize, t_enc: usize) -> Result<()> {
        let fmt = self.enc_layers[0].ff1_gu.fmt;
        let (bm, bn) = self.encoder_tile(gpu, t_enc);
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
        let p_dn = pipe_q4_mm_acc(gpu, el.ff1_dn.fmt, true, 1, bm, bn, false, &self.keep[el.ff1_dn.ci], &self.keep[el.ff1_dn.pi], &self.keep[self.i_enc_act], &self.keep[self.i_enc_tmp], d, d)?;
        let t_dn = time_op(&p_dn, bytemuck::bytes_of(&PcQ4Mm { m: el.ff1_dn.rows, n: t32, k: el.ff1_dn.k, split_k: 1, hc: 1 }), el.ff1_dn.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_qkv = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.qkv.ci], &self.keep[el.qkv.pi], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_qkv], d, d)?;
        let t_qkv = time_op(&p_qkv, bytemuck::bytes_of(&PcQ4Mm { m: el.qkv.rows, n: t32, k: el.qkv.k, split_k: 1, hc: 1 }), el.qkv.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_op = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.o_proj.ci], &self.keep[el.o_proj.pi], &self.keep[self.i_enc_attn_o], &self.keep[self.i_enc_tmp], d, d)?;
        let t_op = time_op(&p_op, bytemuck::bytes_of(&PcQ4Mm { m: el.o_proj.rows, n: t32, k: el.o_proj.k, split_k: 1, hc: 1 }), el.o_proj.rows.div_ceil(bm), t32.div_ceil(bn))?;
        let p_pw1 = pipe_q4_mm_acc(gpu, fmt, true, 1, bm, bn, false, &self.keep[el.pw1.ci], &self.keep[el.pw1.pi], &self.keep[self.i_enc_norm], &self.keep[self.i_enc_qkv], d, d)?;
        let t_pw1 = time_op(&p_pw1, bytemuck::bytes_of(&PcQ4Mm { m: el.pw1.rows, n: t32, k: el.pw1.k, split_k: 1, hc: 1 }), el.pw1.rows.div_ceil(bm), t32.div_ceil(bn))?;

        let attn_d_max = if dh <= 96 { 96u32 } else { 160u32 };
        let p_att = pipe_cohere_op_spec(gpu, COHERE_OP_ENC_ATTN, attn_d_max, ATTN_WG, &self.keep[self.i_enc_q], &self.keep[self.i_enc_k], &self.keep[self.i_enc_v], &self.keep[self.i_enc_attn_o], d, d, d)?;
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
    fn cross_attn_records_softmax_weights_across_layers() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
            Err(_) => return Ok(()),
        };
        #[cfg(not(target_os = "macos"))]
        if let Err(e) = check_asr_device(&gpu) {
            if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() { return Err(e); }
            return Ok(());
        }
        let t_enc = 16usize;
        let stride = 32usize;
        let n_heads = 8usize;
        let target_frame = 11usize;
        let pos = 5usize;

        let q = vec![1.0f32; n_heads * 128];
        let q_norm = vec![1.0f32; 128];
        let mut cross_k = vec![f16::from_f32(0.0).to_bits(); n_heads * t_enc * 128];
        let cross_v = vec![f16::from_f32(1.0).to_bits(); n_heads * t_enc * 128];
        for h in 0..n_heads {
            for d in 0..128 {
                cross_k[(h * t_enc + target_frame) * 128 + d] = f16::from_f32(4.0).to_bits();
            }
        }
        let state: [u32; 4] = [0, pos as u32, t_enc as u32, 0];

        let mut keep = Vec::new();
        let b_q = upload_f32(&mut keep, &gpu, &q)?;
        let b_qn = upload_f32(&mut keep, &gpu, &q_norm)?;
        let b_ck = alloc_bytes(&mut keep, &gpu, (cross_k.len() * 2) as u64)?;
        gpu.write_buf(&keep[b_ck], bytemuck::cast_slice(&cross_k))?;
        let b_cv = alloc_bytes(&mut keep, &gpu, (cross_v.len() * 2) as u64)?;
        gpu.write_buf(&keep[b_cv], bytemuck::cast_slice(&cross_v))?;
        let b_st = alloc_bytes(&mut keep, &gpu, 16)?;
        gpu.write_buf(&keep[b_st], bytemuck::cast_slice(&state))?;
        let b_out = alloc_bytes(&mut keep, &gpu, (n_heads * 128 * 4) as u64)?;
        let b_w = alloc_bytes(&mut keep, &gpu, ((pos + 1) * n_heads * stride * 4) as u64)?;

        let pipe = pipe_cohere_op(
            &gpu,
            COHERE_OP_DEC_CROSS_ATTN,
            128,
            &keep[b_q],
            &keep[b_qn],
            &keep[b_ck],
            &keep[b_cv],
            &keep[b_st],
            &keep[b_out],
            &keep[b_w],
        )?;

        // Layer 0 (a2=1: overwrite) + Layer 1 (a2=2: accumulate)
        let pc1 = cohere_push(stride as u32, 0, 1, 0, 0, 0, 1e-6, 0.0);
        let pc2 = cohere_push(stride as u32, 0, 2, 0, 0, 0, 1e-6, 0.0);
        let cmd = gpu.record_items(&[
            Item::Dispatch3(&pipe, &pc1, n_heads as u32, 1, 1, true),
            Item::Dispatch3(&pipe, &pc2, n_heads as u32, 1, 1, true),
        ])?;
        gpu.submit_recorded(&cmd)?;

        let mut got = vec![0.0f32; n_heads * stride];
        let off = (pos * n_heads * stride * 4) as u64;
        gpu.read_buf_at(&keep[b_w], off, bytemuck::cast_slice_mut(&mut got))?;

        for h in 0..n_heads {
            let row = &got[h * stride..h * stride + t_enc];
            let sum: f32 = row.iter().sum();
            assert!((sum - 2.0).abs() < 1e-3, "head {h} sum={sum}, expected ~2.0");
            let peak = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(peak, target_frame, "head {h} peak={peak}, expected {target_frame}");
            assert!(row[target_frame] > 1.8, "head {h} peak weight={}", row[target_frame]);
        }
        Ok(())
    }

    #[test]
    fn decoder_gemv_quant_formats_match_cpu() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
            Err(_) => return Ok(()),
        };
        #[cfg(not(target_os = "macos"))]
        if let Err(e) = check_asr_device(&gpu) {
            if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() { return Err(e); }
            return Ok(());
        }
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
